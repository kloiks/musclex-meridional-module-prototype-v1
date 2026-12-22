"""calibrate_ring.py: ellipse fits, automatic and point-based ring calibration, MuscleX caches and the
choice between M3 and calibrant (load_calibration)."""
import json
import os
import pickle
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import numpy as np
from PIL import Image

from meridional import calibrate_ring as cr
from meridional.params import DEFAULTS

CX, CY, A, B, ANGLE = 251.3, 238.7, 150.6, 149.4, 30.0  # the synthetic ring


def ring_image(seed=0, shape=(500, 520)):
    """A calibrant-like image: bright scatter round the beam, the first ring (CX, CY, A, B, ANGLE) and its
    second order, Poisson noise and two masked detector gaps (NaN)."""
    yy, xx = np.indices(shape, dtype=float)
    t = np.deg2rad(ANGLE)
    u, v = (xx - CX) * np.cos(t) + (yy - CY) * np.sin(t), -(xx - CX) * np.sin(t) + (yy - CY) * np.cos(t)
    rho = np.hypot(u / A, v / B)  # 1 on the ring
    r = np.hypot(xx - CX, yy - CY)
    img = 5e4 * np.exp(-r / 8.0) + 20.0 + 400 * np.exp(-0.5 * ((rho - 1) * 150 / 2.5) ** 2) \
        + 60 * np.exp(-0.5 * ((rho - 2) * 150 / 3.0) ** 2)
    img = np.random.default_rng(seed).poisson(img).astype(float)
    img[200:208, :] = np.nan
    img[:, 330:334] = np.nan
    return img


def ring_point(phi):
    t = np.deg2rad(ANGLE)
    u, v = A * np.cos(phi), B * np.sin(phi)
    return CX + u * np.cos(t) - v * np.sin(t), CY + u * np.sin(t) + v * np.cos(t)


class TestFits(unittest.TestCase):
    def test_ellipse_through_exact_points(self):
        pts = np.array([ring_point(p) for p in np.linspace(0, 2 * np.pi, 40, endpoint=False)])
        cx, cy, a, b, ang = cr._ellipse(pts)
        np.testing.assert_allclose([cx, cy, a, b], [CX, CY, A, B], atol=1e-6)
        self.assertAlmostEqual(ang % 180, ANGLE, places=4)

    def test_auto(self):
        e, rays = cr.fit_auto(ring_image())
        self.assertGreater(len(rays), 100)
        np.testing.assert_allclose(e[:2], [CX, CY], atol=0.3)
        self.assertAlmostEqual(cr.radius_of(e), (A + B) / 2, delta=0.3)

    def test_points(self):
        rng = np.random.default_rng(1)
        clicks = [np.add(ring_point(p), rng.normal(0, 4, 2)) for p in (0.2, 1.3, 2.1, 3.0, 4.2, 5.4)]
        e, moved, rays = cr.fit_points(ring_image(), clicks)
        np.testing.assert_allclose(e[:2], [CX, CY], atol=0.3)
        self.assertAlmostEqual(cr.radius_of(e), (A + B) / 2, delta=0.3)
        with self.assertRaises(ValueError):
            cr.fit_points(ring_image(), clicks[:4])

    def test_from_ring_has_the_keys_downstream_reads(self):
        cal = cr.from_ring(670.0, cr.D_AGBE_NM, d_m3=14.34)
        self.assertAlmostEqual(cal["lambda_sdd"], 670.0 * 5.83803)
        self.assertAlmostEqual(cal["inv_nm_per_pixel"], 1 / cal["lambda_sdd"])
        self.assertAlmostEqual(cal["predicted_m3_pixels"], cal["lambda_sdd"] / 14.34)
        self.assertNotIn("n_m3_pixels", cal)


class TestMuscleXCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def write(self, obj, *parts):
        path = os.path.join(self.tmp, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(obj, f)
        return path

    def test_image_calibration(self):
        path = self.write({"path": "/x/AgBe_master.h5", "settings": {
            "center": [1384.46, 1824.08], "radius": 670.0531, "silverB": 5.83803, "type": "img"}}, "calibration.info")
        cal = cr.read_musclex_cache(path, d_m3=14.34)
        self.assertAlmostEqual(cal["lambda_sdd"], 3911.79010, places=4)
        self.assertEqual(cal["calibrant_image"], "/x/AgBe_master.h5")

    def test_parameter_calibration(self):
        path = self.write({"settings": {"lambda": 0.1033, "sdd": 2500.0, "pixel_size": 0.075, "type": "cont"}},
                          "calibration.info")
        self.assertAlmostEqual(cr.read_musclex_cache(path)["lambda_sdd"], 0.1033 * 2500 / 0.075)

    def test_only_values_are_unpickled(self):
        path = self.write({"settings": {"radius": np.float64(670.0), "silverB": 5.83803, "type": "img",
                                        "center": np.array([1.0, 2.0])}}, "calibration.info")
        self.assertAlmostEqual(cr.read_musclex_cache(path)["lambda_sdd"], 670.0 * 5.83803)

        class Evil:
            def __reduce__(self):
                return os.system, ("true",)
        path = self.write({"settings": Evil()}, "evil.info")
        with self.assertRaises(pickle.UnpicklingError):
            cr.read_musclex_cache(path)

    def test_found_in_the_recording_or_above(self):
        qf = os.path.join(self.tmp, "exp", "rec", "qf_results")
        os.makedirs(qf)
        self.assertIsNone(cr.find_musclex_cache(qf))
        upper = self.write({}, "exp", "settings", "calibration.info")
        self.assertEqual(cr.find_musclex_cache(qf), upper)
        own = self.write({}, "exp", "rec", "settings", "calibration.info")
        self.assertEqual(cr.find_musclex_cache(qf), own)


class TestLoadCalibration(unittest.TestCase):
    """Which calibration a run uses, and what it writes."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.qf = os.path.join(self.tmp, "rec", "qf_results")
        os.makedirs(self.qf)
        r = np.abs(np.arange(201) - 100)
        profile = 200.0 - r + 50 * np.exp(-0.5 * ((r - 60) / 2.0) ** 2)  # M3 at 60 px
        Image.fromarray(np.repeat(profile[:, None], 201, axis=1).astype(np.float32)).save(
            os.path.join(self.qf, "f_1.tif"))
        self.out = os.path.join(self.tmp, "out")
        self.p = dict(DEFAULTS, m3_rmin=30)

    def load(self, **p):
        return cr.load_calibration(self.qf, self.out, 20, dict(self.p, **p))

    def info(self, radius=670.0):
        os.makedirs(os.path.join(self.tmp, "rec", "settings"), exist_ok=True)
        path = os.path.join(self.tmp, "rec", "settings", "calibration.info")
        with open(path, "wb") as f:
            pickle.dump({"settings": {"radius": radius, "silverB": 5.83803, "type": "img"}}, f)
        return path

    def test_m3_by_default(self):
        cal, how = self.load()
        self.assertEqual((cal["method"], cal["n_m3_pixels"]), ("m3", 60))

    def test_calibrant_from_the_recordings_settings(self):
        self.info()
        cal, how = self.load(calibration="calibrant")
        self.assertEqual((cal["method"], how), ("calibrant", "calibrant"))
        self.assertAlmostEqual(cal["lambda_sdd"], 670.0 * 5.83803)
        self.assertEqual(self.load(calibration="calibrant")[1], "calibrant (cached)")
        with open(os.path.join(self.out, "calibration.json")) as f:
            self.assertAlmostEqual(json.load(f)["inv_nm_per_pixel"], 1 / (670.0 * 5.83803))

    def test_calibrant_missing_falls_back_to_m3(self):
        cal, how = self.load(calibration="calibrant")
        self.assertEqual(cal["method"], "m3")
        self.assertIn("using M3", how)

    def test_manual_calibrant_wins(self):
        os.makedirs(self.out)
        with open(os.path.join(self.out, "calibration.json"), "w") as f:
            json.dump(dict(cr.from_ring(600.0, 5.83803), manual=True), f)
        cal, how = self.load(calibration="m3", d_m3=14.0)
        self.assertEqual((cal["method"], how), ("calibrant", "manual calibrant"))
        self.assertAlmostEqual(cal["predicted_m3_pixels"], 600 * 5.83803 / 14.0)


if __name__ == "__main__":
    unittest.main()


class TestCalibrationDialogCalibrant(unittest.TestCase):
    """The Calibration window with a MuscleX calibration.info next to the recording."""

    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        self.app = QApplication.instance() or QApplication([])
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        qf = os.path.join(self.tmp, "rec", "qf_results")
        os.makedirs(qf)
        os.makedirs(os.path.join(self.tmp, "rec", "settings"))
        with open(os.path.join(self.tmp, "rec", "settings", "calibration.info"), "wb") as f:
            pickle.dump({"settings": {"radius": 250.0, "silverB": 5.83803, "type": "img"}}, f)
        r = np.abs(np.arange(201) - 100)
        profile = 200.0 - r + 50 * np.exp(-0.5 * ((r - 60) / 2.0) ** 2)
        Image.fromarray(np.repeat(profile[:, None], 201, axis=1).astype(np.float32)).save(os.path.join(qf, "f_1.tif"))
        from meridional.recording import Job
        self.job = Job(qf, "", os.path.join(self.tmp, "out"))
        self.path = os.path.join(self.job.out, "calibration.json")

    def dialog(self, method="m3"):
        from meridional.dialogs import CalibrationDialog
        d = CalibrationDialog(None, [self.job], 20, 30, 14.34, method=method)
        self.addCleanup(d.deleteLater)
        return d, d.recs[0]

    def test_opened_shows_both_and_writes_nothing(self):
        d, r = self.dialog(method="calibrant")
        self.assertAlmostEqual(r["cal"]["lambda_sdd"], 250.0 * 5.83803)
        self.assertIn("M3 expected at", r["info"].text())
        d.save()
        self.assertFalse(os.path.exists(self.path))

    def test_choosing_calibrant_writes_it_as_manual(self):
        d, r = self.dialog()
        r["method_box"].setCurrentIndex(1)
        d.save()
        with open(self.path) as f:
            cal = json.load(f)
        self.assertEqual((cal["method"], cal["manual"]), ("calibrant", True))
        self.assertAlmostEqual(cal["inv_nm_per_pixel"], 1 / (250.0 * 5.83803))
        d, r = self.dialog()  # opened again: Calibrant, as saved
        self.assertEqual(r["method"], "calibrant")
        r["method_box"].setCurrentIndex(0)  # and back to M3
        d.save()
        with open(self.path) as f:
            self.assertEqual(json.load(f)["method"], "m3")


class TestM3Position(unittest.TestCase):
    """calibrate_m3: M3 on the mean of a few frames, by Gaussian centre, centroid or brightest pixel."""

    @staticmethod
    def profile(centres, heights, sigma=1.2, seed=0):
        radii = np.arange(400, dtype=float)
        y = sum(h * np.exp(-0.5 * ((radii - c) / sigma) ** 2) for c, h in zip(centres, heights))
        return radii, y + np.random.default_rng(seed).normal(0, 0.3, radii.size)

    def test_single_peak_to_a_fraction_of_a_pixel(self):
        from meridional.calibrate_m3 import m3_fit
        radii, y = self.profile([271.37], [100.0])
        fit = m3_fit(radii, y, 250, "gaussian")
        self.assertEqual(fit["method"], "gaussian")
        self.assertAlmostEqual(fit["position"], 271.37, delta=0.03)
        self.assertEqual(m3_fit(radii, y, 250, "max")["position"], 271.0)
        self.assertAlmostEqual(m3_fit(radii, y, 250, "centroid")["position"], 271.37, delta=0.1)

    def test_split_peak_gives_its_middle_not_a_side(self):
        from meridional.calibrate_m3 import m3_fit
        radii, y = self.profile([270.0, 273.0], [20.0, 22.0], sigma=1.0)
        self.assertEqual(m3_fit(radii, y, 250, "max")["position"], 273.0)
        self.assertAlmostEqual(m3_fit(radii, y, 250, "gaussian")["position"], 271.55, delta=0.25)

    def test_profile_is_the_kymograph_column(self):
        from meridional import kymograph
        from meridional.background import convex_hull_subtract
        from meridional.calibrate_m3 import mean_profile
        with tempfile.TemporaryDirectory() as tmp:
            img = np.random.default_rng(0).random((61, 60)).astype(np.float32)
            path = os.path.join(tmp, "f_1.tif")
            Image.fromarray(img).save(path)
            kymo, _ = kymograph.build_kymograph([path], 20)
            radii, prof, _ = mean_profile([path], 20, 5)
            np.testing.assert_allclose(prof, convex_hull_subtract(kymo[:, 0], 5), rtol=1e-5)

    def test_changing_frames_or_method_recalibrates(self):
        from meridional.calibrate_m3 import load_or_calibrate
        with tempfile.TemporaryDirectory() as tmp:
            qf, out = os.path.join(tmp, "qf"), os.path.join(tmp, "out")
            os.makedirs(qf)
            r = np.abs(np.arange(201) - 100)
            for i, peak in enumerate((60, 70, 70, 70), 1):
                profile = 200.0 - r + 50 * np.exp(-0.5 * ((r - peak) / 2.0) ** 2)
                Image.fromarray(np.repeat(profile[:, None], 201, axis=1).astype(np.float32)).save(
                    os.path.join(qf, f"f_{i}.tif"))
            from meridional.kymograph import find_frames
            frames = find_frames(qf)
            cal, cached = load_or_calibrate(frames, out, 20, 30, 14.34, "1-3", "gaussian")
            self.assertEqual((round(cal["n_m3_pixels"], 2), cal["m3_frames"], cached), (70.0, [1, 2, 3], False))
            self.assertTrue(load_or_calibrate(frames, out, 20, 30, 14.34, "1-3", "gaussian")[1])
            self.assertFalse(load_or_calibrate(frames, out, 20, 30, 14.34, "1-3", "centroid")[1])
            cal, cached = load_or_calibrate(frames, out, 20, 30, 14.34, "0", "max")
            self.assertEqual((cal["n_m3_pixels"], cached), (60.0, False))
            cal, _ = load_or_calibrate(frames, out, 20, 30, 14.34, "0-3", "gaussian", exclude=[0])
            self.assertEqual(cal["m3_frames"], [1, 2, 3])


class TestKymographRadius(unittest.TestCase):
    """The kymograph's radius axis is the true distance from the centre of the folded image."""

    def test_peak_at_its_true_radius(self):
        from meridional import kymograph
        from meridional.calibrate_m3 import m3_fit
        for height in (200, 201):  # even: centre between rows 99 and 100; odd: on row 100
            with self.subTest(height=height), tempfile.TemporaryDirectory() as tmp:
                rows = np.arange(height) - (height - 1) / 2  # signed true distance of each row
                img = 10 + 100 * np.exp(-0.5 * ((np.abs(rows) - 60.0) / 1.5) ** 2)
                path = os.path.join(tmp, "f_00001.tif")
                Image.fromarray(np.repeat(img[:, None], 40, axis=1).astype(np.float32)).save(path)
                kymo, pos = kymograph.build_kymograph([path], 20)
                self.assertEqual(pos[0], 0.5 if height % 2 == 0 else 0.0)
                fit = m3_fit(pos, kymo[:, 0] - kymo[:, 0].min(), 30, "gaussian")
                self.assertAlmostEqual(fit["position"], 60.0, delta=0.01)
                npy, _ = kymograph.make_kymograph(tmp, os.path.join(tmp, "kymo"), 20)
                np.testing.assert_array_equal(kymograph.load_kymograph(npy)[1], pos)
