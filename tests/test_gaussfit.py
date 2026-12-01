#!/usr/bin/env python3
"""Gaussian peak fitting on synthetic profiles (no data needed).

    python -m unittest tests.test_gaussfit -v
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import numpy as np

from meridional.gaussfit import FWHM, ROOT_2PI, clusters, fit_cluster, fit_frame, plan_clusters, rest_lines

DQ = 0.000256                 # nm^-1 per px, as in the test recordings
Q = np.arange(100, 1600) * DQ
NOISE = 2.0
SIGMA = np.full(Q.size, NOISE)
TRUTH = [(100.0, 14.34, 0.0015), (60.0, 14.05, 0.0015), (80.0, 7.17, 0.002)]  # height, d, FWHM


def gaussian(height, d, fwhm):
    return height * np.exp(-0.5 * ((Q - 1.0 / d) / (fwhm / FWHM)) ** 2)


def profile(peaks, seed=0, offset=5.0, slope=20.0):
    """A sloping line, the Gaussians [(height, d, fwhm)] and noise."""
    y = offset + slope * (Q - 0.1) + sum(gaussian(*p) for p in peaks)
    return y + np.random.default_rng(seed).normal(0.0, NOISE, Q.size)


def setup(group_pct=3.0):
    """The plan and the resting lines of TRUTH's peaks (tracks 7, 8, 9)."""
    tracks, qs = [7, 8, 9], [1 / 14.34, 1 / 14.05, 1 / 7.17]
    plan = plan_clusters(tracks, qs, group_pct, 3.0, DQ)
    lines = rest_lines(Q, profile(TRUTH), SIGMA, plan, dict(zip(tracks, qs)))
    return plan, lines, dict(zip(tracks, qs))


class Clusters(unittest.TestCase):
    def test_close_peaks_together(self):
        self.assertEqual(clusters([1 / 14.34, 1 / 14.05], 3.0), [[0, 1]])

    def test_far_peaks_apart(self):
        self.assertEqual(clusters([1 / 13.6, 1 / 14.34], 3.0), [[1], [0]])  # 5 % apart; ascending q

    def test_chained(self):
        """A-B and B-C within 3 %: one cluster, although A-C is not."""
        self.assertEqual(clusters([1 / 14.0, 1 / 14.35, 1 / 14.7], 3.0), [[2, 1, 0]])

    def test_c21_c22(self):
        """C21 and C22 (3.6 % apart): together at 4 %, apart at 3 %."""
        qs = [1 / 23.04, 1 / 22.21]
        self.assertEqual([c.tracks for c in plan_clusters([21, 22], qs, 4.0, 3.0, DQ)], [(21, 22)])
        self.assertEqual(len(plan_clusters([21, 22], qs, 3.0, 3.0, DQ)), 2)


class Fits(unittest.TestCase):
    def check(self, fit, i, height, fwhm, tol=0.1):
        self.assertAlmostEqual(fit.amp[i] / height, 1.0, delta=tol)
        self.assertAlmostEqual(fit.fwhm[i] / fwhm, 1.0, delta=tol)
        self.assertAlmostEqual(fit.area[i] / (height * fwhm / FWHM * ROOT_2PI), 1.0, delta=tol + 0.02)

    def test_doublet_and_single(self):
        plan, lines, qs = setup()
        self.assertEqual([c.tracks for c in plan], [(7, 8), (9,)])
        self.assertTrue(all(fitted for *_, fitted in lines))
        peaks = {7: qs[7] + 0.0002, 8: qs[8] - 0.0002, 9: qs[9]}  # tracked a little off
        fits, warm = fit_frame(Q, profile(TRUTH, seed=1), SIGMA, peaks, plan, lines)
        self.assertEqual([f.tracks for f in fits], [(7, 8), (9,)])
        self.assertTrue(all(f.ok for f in fits))
        self.check(fits[0], 0, 100.0, 0.0015)
        self.check(fits[0], 1, 60.0, 0.0015)
        self.check(fits[1], 0, 80.0, 0.002)
        self.assertEqual(set(warm), {(7, 8), (9,)})
        fits2, _ = fit_frame(Q, profile(TRUTH, seed=2), SIGMA, peaks, plan, lines, warm)  # warm-started
        self.check(fits2[0], 0, 100.0, 0.0015)

    def test_line_is_fixed(self):
        """Every frame keeps the resting line; a peak missing in a frame is left out of its cluster."""
        plan, lines, qs = setup()
        fits, _ = fit_frame(Q, profile(TRUTH, seed=3), SIGMA, {7: qs[7], 9: qs[9]}, plan, lines)
        self.assertEqual([f.tracks for f in fits], [(7,), (9,)])
        for fit, (a, b, _) in zip(fits, lines):
            self.assertEqual((fit.a, fit.b), (a, b))
        self.assertAlmostEqual(float(fits[0].line(fits[0].qc)), 5.0 + 20.0 * (fits[0].qc - 0.1), delta=1.5)

    def test_background_change_goes_into_peaks(self):
        """The background rises by 10 under constant peaks: on the fixed resting line the areas grow;
        with the line fitted per frame they stay."""
        plan, lines, qs = setup()
        raised = profile(TRUTH, seed=4, offset=15.0)
        (fixed, _), _ = fit_frame(Q, raised, SIGMA, qs, plan, lines)
        cl = plan[0]
        free = fit_cluster(Q, raised, SIGMA, cl.tracks, [qs[t] for t in cl.tracks], cl.q_lo, cl.q_hi, cl.qc)
        truth = sum(h * w / FWHM * ROOT_2PI for h, _, w in TRUTH[:2])  # the doublet's total area
        self.assertAlmostEqual(free.area.sum() / truth, 1.0, delta=0.1)
        self.assertGreater(fixed.area.sum(), 1.15 * truth)

    def test_too_few_points(self):
        q = Q[:6]  # a line and one Gaussian: 5 parameters, 8 points needed
        fit = fit_cluster(q, np.ones(6), np.ones(6), (0,), [q[3]], q[0], q[-1], q[3])
        self.assertFalse(fit.ok)
        self.assertTrue(np.isnan(fit.amp).all())

    def test_rest_fallback(self):
        """A resting profile that cannot be fitted gives the line through the window's ends."""
        plan = plan_clusters([0], [Q[700]], 3.0, 0.01, DQ)  # the minimum window: 11 points
        # a straight line on 7 points only: too few for a line and a Gaussian
        y_ends = np.where(np.abs(Q - plan[0].qc) <= 3.5 * DQ, 2.0 + 30.0 * (Q - plan[0].qc), np.nan)
        (a, b, fitted), = rest_lines(Q, y_ends, SIGMA, plan, {0: Q[700]})
        self.assertFalse(fitted)
        self.assertAlmostEqual(a, 2.0, delta=1e-6)
        self.assertAlmostEqual(b, 30.0, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
