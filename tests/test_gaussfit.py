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

from meridional.gaussfit import (FWHM, ROOT_2PI, clusters, fit_cluster, fit_frame, plan_clusters, rest_lines,
                                 rest_widths)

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
            self.assertEqual(b, 0.0)  # flat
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

    def test_line_per_frame(self):
        """lines None (gauss_bg_line = per frame): fit_frame fits each cluster's flat line with its
        Gaussians, so the raised background goes into the line, warm-started too; bg_max caps it."""
        plan, lines, qs = setup()
        raised = profile(TRUTH, seed=4, offset=15.0)
        truth = sum(h * w / FWHM * ROOT_2PI for h, _, w in TRUTH[:2])
        fits, warm = fit_frame(Q, raised, SIGMA, qs, plan, [None] * len(plan))
        self.assertTrue(all(f.ok and f.b == 0.0 for f in fits))
        self.assertGreater(fits[0].a, lines[0][0] + 5.0)  # above the resting line
        self.assertAlmostEqual(fits[0].area.sum() / truth, 1.0, delta=0.1)
        fits2, _ = fit_frame(Q, profile(TRUTH, seed=5, offset=15.0), SIGMA, qs, plan, [None] * len(plan), warm)
        self.assertAlmostEqual(fits2[0].area.sum() / truth, 1.0, delta=0.1)
        capped, _ = fit_frame(Q, raised, SIGMA, qs, plan, [None] * len(plan), bg_max=1e-6)
        cl = plan[0]
        inside = (Q >= cl.q_lo) & (Q <= cl.q_hi)
        self.assertLessEqual(capped[0].a, 1e-6 * np.median(raised[inside]) + 1e-12)

    def test_empty_peak_does_not_stall_the_others(self):
        """A tracked peak with nothing above the line (passive 0039, M6H-45.5 beside M6 and X17):
        its zero start height used to send its centre and width off to |p| ~ 1e19 and stop the fit
        after a few steps, M6 and X17 left well under the data.  Fresh and warm-started."""
        peaks = [(100.0, 7.19, 0.0008), (50.0, 7.134, 0.0006)]
        q0 = 0.1406
        line = (5.0, 20.0)
        y = line[0] + line[1] * (Q - q0) + sum(gaussian(*p) for p in peaks)
        y = y + np.random.default_rng(5).normal(0.0, NOISE, Q.size)
        y[np.abs(Q - 1 / 7.57) < 0.0015] -= 3.0  # a dip under the line at the empty peak
        centres = [1 / 7.57, 1 / 7.19, 1 / 7.134]
        args = (Q, y, SIGMA, (0, 1, 2), centres, 0.1283, 0.1556, q0)
        fresh = fit_cluster(*args, line=line)
        warm = fresh.params()
        warm[3::3] -= q0
        warm[2] = 0.0  # the empty peak at zero height, as a previous frame would leave it
        for fit in (fresh, fit_cluster(*args, init=warm, line=line)):
            self.assertTrue(fit.ok)
            self.check(fit, 1, 100.0, 0.0008)
            self.check(fit, 2, 50.0, 0.0006, tol=0.15)
            self.assertLess(fit.amp[0], 3 * NOISE)

    def test_fixed_line_keeps_negative_slope(self):
        """A fixed line sloping down is fitted on as given (it was clipped flat by the >= 0 bounds)."""
        q0, qc, line = 0.15, 0.144, (40.0, -2000.0)  # the peak off the line's centre: 12 lower there
        y = line[0] + line[1] * (Q - qc) + gaussian(80.0, 1 / q0, 0.002)
        y = y + np.random.default_rng(6).normal(0.0, NOISE, Q.size)
        fit = fit_cluster(Q, y, SIGMA, (0,), [q0], qc - 0.002, q0 + 0.008, qc, line=line)
        self.assertEqual((fit.a, fit.b), line)
        self.check(fit, 0, 80.0, 0.002)

    def test_fwhm_bounds(self):
        """A weak peak on a low, wide hump: unbounded, its Gaussian takes the hump; with a maximum
        FWHM it stays at most that wide; a minimum FWHM keeps a narrow peak at least that wide."""
        q0, qc, line = 0.14, 0.14, (0.0, 0.0)
        y = gaussian(20.0, 1 / q0, 0.0008) + 15.0 * np.exp(-0.5 * ((Q - q0) / 0.003) ** 2)
        y = y + np.random.default_rng(7).normal(0.0, NOISE, Q.size)
        args = (Q, y, SIGMA, (0,), [q0], q0 - 0.008, q0 + 0.008, qc)
        free = fit_cluster(*args, line=line)
        self.assertGreater(free.fwhm[0], 0.004)
        for f_max in (0.004, 0.002):
            bounded = fit_cluster(*args, line=line, fwhm=(0.0, f_max))
            self.assertTrue(bounded.ok)
            self.assertLessEqual(bounded.fwhm[0], f_max * (1 + 1e-9))
        narrow = fit_cluster(*args, line=line, fwhm=(0.0015, 0.004))
        self.assertGreaterEqual(narrow.fwhm[0], 0.0015 * (1 - 1e-9))

    def test_too_few_points(self):
        q = Q[:6]  # a line and one Gaussian: 5 parameters, 8 points needed
        fit = fit_cluster(q, np.ones(6), np.ones(6), (0,), [q[3]], q[0], q[-1], q[3])
        self.assertFalse(fit.ok)
        self.assertTrue(np.isnan(fit.amp).all())

    def test_free_line_flat_and_capped(self):
        """A free line is flat; it is never above bg_max x the window's median, also under a strong
        slope and offset that would pull it higher."""
        q0, qc = 0.14, 0.14
        y = 30.0 + 4000.0 * (Q - qc) + gaussian(80.0, 1 / q0, 0.0015)
        y = y + np.random.default_rng(8).normal(0.0, NOISE, Q.size)
        q_lo, q_hi = q0 - 0.006, q0 + 0.006
        args = (Q, y, SIGMA, (0,), [q0], q_lo, q_hi, qc)
        median = float(np.median(y[(Q >= q_lo) & (Q <= q_hi)]))
        free = fit_cluster(*args, bg_max=0.0)
        self.assertTrue(free.ok)
        self.assertEqual(free.b, 0.0)
        self.assertGreater(free.a, 0.5 * median)
        for bg_max in (0.5, 0.2):
            capped = fit_cluster(*args, bg_max=bg_max)
            self.assertTrue(capped.ok)
            self.assertEqual(capped.b, 0.0)
            self.assertLessEqual(capped.a, bg_max * median * (1 + 1e-9))

    def test_zero_line(self):
        """zero=True: every resting line is (0, 0), and the frames are fitted on it."""
        tracks, qs = [7, 8, 9], [1 / 14.34, 1 / 14.05, 1 / 7.17]
        plan = plan_clusters(tracks, qs, 3.0, 3.0, DQ)
        lines = rest_lines(Q, profile(TRUTH), SIGMA, plan, dict(zip(tracks, qs)), zero=True)
        self.assertEqual(lines, [(0.0, 0.0, True)] * len(plan))
        fits, _ = fit_frame(Q, profile(TRUTH, seed=9, offset=0.0, slope=0.0), SIGMA, dict(zip(tracks, qs)),
                            plan, lines)
        for fit in fits:
            self.assertTrue(fit.ok)
            self.assertEqual((fit.a, fit.b), (0.0, 0.0))
        self.check(fits[1], 0, 80.0, 0.002)

    def test_fixed_widths(self):
        """rest_widths fits the chosen clusters' widths at rest; fit_frame then keeps them exactly in
        every frame (here a frame whose peaks are twice as wide), the other clusters' widths free."""
        plan, lines, rest_q = setup()
        m3 = next(j for j, cl in enumerate(plan) if 7 in cl.tracks)
        widths = rest_widths(Q, profile(TRUTH), SIGMA, plan, rest_q, {m3})
        self.assertEqual(set(widths), set(plan[m3].tracks))
        for t, (_, _, fwhm) in zip((7, 8), TRUTH[:2]):
            self.assertAlmostEqual(widths[t] * FWHM, fwhm, delta=0.15 * fwhm)
        wide = [(h, d, 2 * f) for h, d, f in TRUTH]
        fits, _ = fit_frame(Q, profile(wide, seed=3), SIGMA, rest_q, plan, lines, widths=widths)
        for fit in fits:
            self.assertTrue(fit.ok)
            if fit.tracks == plan[m3].tracks:
                self.assertEqual(list(fit.s), [widths[t] for t in fit.tracks])
            else:
                self.assertAlmostEqual(fit.fwhm[0], 0.004, delta=0.0006)  # M6: free, follows the frame
        free, _ = fit_frame(Q, profile(wide, seed=3), SIGMA, rest_q, plan, lines)
        held = next(f for f in fits if f.tracks == plan[m3].tracks)
        self.assertGreater(next(f for f in free if f.tracks == held.tracks).fwhm[0], 1.5 * held.fwhm[0])

    def test_tied_widths(self):
        """tie: one sigma shared by a cluster's peaks, fitted per frame (between their true widths);
        the other clusters' widths stay free, and a fixed width wins over the tie."""
        plan, lines, rest_q = setup()
        m3 = next(j for j, cl in enumerate(plan) if 7 in cl.tracks)
        peaks = [(100.0, 14.34, 0.0012), (60.0, 14.05, 0.0018), (80.0, 7.17, 0.002)]
        y = profile(peaks, seed=4)
        fits, _ = fit_frame(Q, y, SIGMA, rest_q, plan, lines, tied={m3})
        held = next(f for f in fits if f.tracks == plan[m3].tracks)
        self.assertTrue(held.ok)
        self.assertEqual(held.s[0], held.s[1])
        self.assertTrue(0.0012 < held.fwhm[0] < 0.0018)
        self.check(next(f for f in fits if f.tracks != plan[m3].tracks), 0, 80.0, 0.002)
        free, _ = fit_frame(Q, y, SIGMA, rest_q, plan, lines)
        self.assertNotAlmostEqual(*next(f for f in free if f.tracks == held.tracks).s, places=6)
        fixed, _ = fit_frame(Q, y, SIGMA, rest_q, plan, lines, widths={7: 0.0005, 8: 0.0007}, tied={m3})
        self.assertEqual(list(next(f for f in fixed if f.tracks == held.tracks).s), [0.0005, 0.0007])
        # fixed and tied: one sigma fitted at rest, then the same in every frame
        widths = rest_widths(Q, y, SIGMA, plan, rest_q, {m3}, tied={m3})
        self.assertEqual(widths[7], widths[8])
        both, _ = fit_frame(Q, profile(peaks, seed=5), SIGMA, rest_q, plan, lines, widths=widths, tied={m3})
        self.assertEqual(list(next(f for f in both if f.tracks == held.tracks).s), [widths[7], widths[8]])

    def test_rest_fallback(self):
        """A resting profile that cannot be fitted gives the flat line at the window's ends' mean."""
        plan = plan_clusters([0], [Q[700]], 3.0, 0.01, DQ)  # the minimum window: 11 points
        # a sloping line on 5 points only: too few for a flat line and a Gaussian (7 needed)
        y_ends = np.where(np.abs(Q - plan[0].qc) <= 2.5 * DQ, 2.0 + 30.0 * (Q - plan[0].qc), np.nan)
        (a, b, fitted), = rest_lines(Q, y_ends, SIGMA, plan, {0: Q[700]})
        self.assertFalse(fitted)
        self.assertAlmostEqual(a, 2.0, delta=1e-6)  # symmetric about qc
        self.assertEqual(b, 0.0)


if __name__ == "__main__":
    unittest.main()
