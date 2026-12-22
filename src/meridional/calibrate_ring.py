#!/usr/bin/env python3
"""Calibrant-ring calibration: px -> nm^-1 from a calibrant image (silver behenate by default).

The first calibrant ring (d = 5.83803 nm for AgBe) at radius r px fixes the same small-angle scale
as the M3 calibration (calibrate_m3.py):  C = d * r  [nm * px]  (MuscleX lambda_sdd = silverB * radius),
so q = n / C  [nm^-1] for a reflection n px from the centre, as long as the folded images keep the
detector's pixel size (MuscleX quadrant folding does not rescale).

As in MuscleX (CalibrationSettings.calibrate):
  * automatic: MuscleX thresholds the brightest 15 % and fits cv2 contours, which fails on the Eiger
    calibrant images here (the scatter round the beam takes that 15 %).  Here instead: beam centre from
    the bright central blob, first ring = innermost strong peak of the azimuthal profile;
  * from points: fit an ellipse to >= 5 points clicked on the ring, move each to the intensity maximum
    along its ray from the centre, fit again.
Here both then refine on ~180 rays: each ray's ring maximum is located to sub-pixel precision
(parabola through the peak, on a profile with its linear background removed), rays whose profile
crosses masked pixels or whose peak lies off the median ring are dropped, and the ellipse is
refitted (twice).  The radius is the mean of the semi-axes (MuscleX: (a + b) / 4 of the full axes).

A MuscleX calibration cache (<recording>/settings/calibration.info, a pickle) can be read instead;
only plain Python values and numpy scalars/arrays are unpickled.

Example:
    python -m meridional.calibrate_ring WT4_CalibrationTrue_0067_master.h5 -o cal.json --debug
"""
import argparse
import json
import os
import pickle

import numpy as np

D_AGBE_NM = 5.83803  # silver behenate (001)


# ---------------------------------------------------------------- images

def load_image(path):
    """The calibrant image as float, masked (detector gaps, dead or saturated pixels) as NaN.
    An Eiger/NeXus master .h5 is summed over all its frames (entry/data/data_*)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".h5", ".hdf5", ".nxs"):
        return _load_h5(path)
    try:
        import fabio
        img = np.asarray(fabio.open(path).data, dtype=float)
    except ImportError:
        from PIL import Image
        img = np.asarray(Image.open(path), dtype=float)
    img[img < 0] = np.nan  # Pilatus-style gaps (-1, -2)
    return img


def _load_h5(path):
    import h5py
    try:
        import hdf5plugin  # noqa: F401  (registers the Eiger bitshuffle/LZ4 filter)
    except ImportError:
        pass
    with h5py.File(path, "r") as f:
        if "entry/data" not in f:
            raise ValueError(f"{path}: no entry/data group")
        group, total, bad = f["entry/data"], None, None
        for name in sorted(group):
            try:
                ds = group[name]
            except KeyError as e:  # external link whose data file is missing
                raise FileNotFoundError(f"{path}: cannot open {name} (missing data file?)") from e
            top = np.iinfo(ds.dtype).max if np.issubdtype(ds.dtype, np.integer) else np.inf
            frames = ds.shape[0] if ds.ndim == 3 else 1
            for i in range(frames):
                a = ds[i] if ds.ndim == 3 else ds[()]
                sat = a >= top
                a = a.astype(np.float64)
                total = a if total is None else total + a
                bad = sat if bad is None else bad | sat
        if total is None:
            raise ValueError(f"{path}: no frames in entry/data")
        mask_key = "entry/instrument/detector/detectorSpecific/pixel_mask"
        if mask_key in f:
            bad |= f[mask_key][()] != 0
    total[bad] = np.nan
    return total


# ---------------------------------------------------------------- fitting

def _ellipse(points):
    """(cx, cy, a, b, angle_deg) of the direct least-squares ellipse through (x, y) points
    (Fitzgibbon et al. 1999, in the stable form of Halir & Flusser 1998); a is the semi-axis
    along ``angle_deg`` (from +x towards +y, image coordinates), b the other."""
    p = np.asarray(points, dtype=float)
    if len(p) < 5:
        raise ValueError("an ellipse needs at least 5 points")
    m = p.mean(axis=0)
    scale = p.std() or 1.0
    x, y = (p[:, 0] - m[0]) / scale, (p[:, 1] - m[1]) / scale  # conditioning
    d1 = np.column_stack([x * x, x * y, y * y])
    d2 = np.column_stack([x, y, np.ones_like(x)])
    s1, s2, s3 = d1.T @ d1, d1.T @ d2, d2.T @ d2
    t = -np.linalg.solve(s3, s2.T)
    mm = s1 + s2 @ t
    mm = np.vstack([mm[2] / 2.0, -mm[1], mm[0] / 2.0])
    _, vecs = np.linalg.eig(mm)
    vecs = vecs.real
    cond = 4 * vecs[0] * vecs[2] - vecs[1] ** 2
    if not (cond > 0).any():
        raise ValueError("the points do not lie on an ellipse")
    a1 = vecs[:, np.argmax(cond > 0)]
    A, B, C = a1
    D, E, F = t @ a1
    x0, y0 = np.linalg.solve([[2 * A, B], [B, 2 * C]], [-D, -E])
    f0 = A * x0 * x0 + B * x0 * y0 + C * y0 * y0 + D * x0 + E * y0 + F
    lam, ev = np.linalg.eigh([[A, B / 2.0], [B / 2.0, C]])
    axes = np.sqrt(-f0 / lam)
    if not np.all(np.isfinite(axes)):
        raise ValueError("the points do not lie on an ellipse")
    k = int(np.argmax(axes))  # a = the major semi-axis
    angle = np.degrees(np.arctan2(ev[1, k], ev[0, k])) % 180.0
    return (float(x0 * scale + m[0]), float(y0 * scale + m[1]),
            float(axes[k] * scale), float(axes[1 - k] * scale), float(angle))


def _binned(img, f):
    """Mean of the unmasked pixels in f x f blocks (NaN where all are masked)."""
    h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
    a = img[:h, :w].reshape(h // f, f, w // f, f)
    ok = np.isfinite(a)
    n = ok.sum(axis=(1, 3))
    total = np.where(ok, a, 0).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, total / n, np.nan)


def beam_centre(img):
    """Rough beam centre: centroid of the largest bright blob (the scatter around the beam stop) in the
    smoothed image binned to ~500 px.  Full-image (x, y)."""
    from scipy import ndimage as ndi
    f = max(1, max(img.shape) // 500)
    small = np.nan_to_num(_binned(img, f), nan=0.0)
    small = ndi.gaussian_filter(small, 2)
    blob = small >= np.percentile(small, 99.5)
    labels, n = ndi.label(blob)
    if not n:
        raise ValueError("no beam centre found")
    big = 1 + int(np.argmax(ndi.sum(blob, labels, range(1, n + 1))))
    cy, cx = ndi.center_of_mass(small, labels, big)
    return (cx + 0.5) * f - 0.5, (cy + 0.5) * f - 0.5


def radial_profile(img, cx, cy, f=1):
    """(radii, mean intensity) of the unmasked pixels around (cx, cy), on the image binned by f;
    radii in full-image pixels."""
    small = _binned(img, f) if f > 1 else img
    yy, xx = np.indices(small.shape)
    r = np.hypot((xx + 0.5) * f - 0.5 - cx, (yy + 0.5) * f - 0.5 - cy) / f
    ok = np.isfinite(small)
    k = np.round(r[ok]).astype(np.int64)
    n = np.bincount(k)
    total = np.bincount(k, weights=small[ok])
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = total / n
    return np.arange(len(prof)) * f, np.where(n > 0, prof, np.nan)


def initial_auto(img, centre=None, rmin=None):
    """First calibrant ring as a circle (cx, cy, r, r, 0): around the beam centre (``centre`` or
    beam_centre), the log of the azimuthal profile minus its lower convex hull beyond ``rmin`` (default: past
    the bright central scatter); its most prominent peak, or the strong peak at 1/3 or 1/2 of its
    radius if there is one (the strongest peak can be a higher order).  (MuscleX's threshold/contour search fails on these images: the
    scatter around the beam has the brightest 15 % of the pixels to itself.)"""
    from scipy.signal import find_peaks
    from .background import convex_hull_subtract
    cx, cy = beam_centre(img) if centre is None else centre
    f = max(1, max(img.shape) // 1500)
    radii, prof = radial_profile(img, cx, cy, f)
    good = np.isfinite(prof)
    prof = np.interp(np.arange(len(prof)), np.flatnonzero(good), prof[good])
    if rmin is None:  # past the central scatter: where the profile first drops below 5 % of its max
        top = int(np.argmax(prof))
        below = np.flatnonzero(prof[top:] < prof[top] * 0.05)
        start = top + (int(below[0]) if below.size else len(prof) // 10)
    else:
        start = int(rmin // f)
    flat = convex_hull_subtract(np.log10(np.clip(prof, prof[prof > 0].min(), None)), start)  # log: the scatter
    peaks, props = find_peaks(flat, prominence=0)  # near the beam would outweigh the ring in linear units
    if not peaks.size:
        raise ValueError("no ring found; select points on the ring instead")
    prom = props["prominences"]
    best = float(radii[peaks[int(np.argmax(prom))]])
    strong = radii[peaks[prom >= 0.25 * prom.max()]]
    for order in (3, 2):  # the strongest peak may be a higher order: take the first if it is there too
        near = strong[np.abs(strong - best / order) <= 0.02 * best / order]
        if near.size:
            best = float(near[0])
            break
    return (cx, cy, best, best, 0.0)


def _sample(img, x, y):
    """Bilinear samples of ``img`` at (x, y); NaN outside or next to a masked pixel."""
    h, w = img.shape
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    ok = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < w) & (y0 + 1 < h)
    out = np.full(x.shape, np.nan)
    x0, y0, fx, fy = x0[ok], y0[ok], x[ok] - x0[ok], y[ok] - y0[ok]
    out[ok] = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
               + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    return out


def ray_peaks(img, cx, cy, angles, radii_guess, search):
    """Sub-pixel ring maximum along each ray from (cx, cy) at ``angles`` (rad), searched within
    ``radii_guess`` +- ``search`` px: (x, y, radius) arrays, NaN where a ray has masked pixels or no
    interior maximum.  The profile's straight line between its ends is subtracted first."""
    offsets = np.arange(-search, search + 0.5, 0.5)
    r = np.asarray(radii_guess, dtype=float)[:, None] + offsets[None, :]
    c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
    prof = _sample(img, cx + r * c, cy + r * s)
    n = prof.shape[1]
    line = prof[:, :1] + (prof[:, -1:] - prof[:, :1]) * np.arange(n)[None, :] / (n - 1)
    prof = prof - line
    good = np.isfinite(prof).all(axis=1)
    k = np.argmax(np.where(np.isfinite(prof), prof, -np.inf), axis=1)
    good &= (k > 0) & (k < n - 1)
    rows = np.arange(len(k))
    kk = np.clip(k, 1, n - 2)
    lo, mid, hi = prof[rows, kk - 1], prof[rows, kk], prof[rows, kk + 1]
    den = lo - 2 * mid + hi
    good &= (den < 0) & (mid > 0)
    shift = np.where(den < 0, 0.5 * (lo - hi) / np.where(den == 0, -1, den), 0.0)
    peak_r = r[rows, kk] + 0.5 * np.clip(shift, -1, 1)  # 0.5 px steps
    peak_r[~good] = np.nan
    return cx + peak_r * c[:, 0], cy + peak_r * s[:, 0], peak_r


def _radius_on(e, angles):
    """Distance from the centre to the ellipse ``e`` along each angle."""
    cx, cy, a, b, ang = e
    t = angles - np.deg2rad(ang)
    return a * b / np.sqrt((b * np.cos(t)) ** 2 + (a * np.sin(t)) ** 2)


def refine(img, e, search=15, n_rays=180, passes=2):
    """Refit the ellipse ``e`` to the rays' ring maxima ``passes`` times: (ellipse, (x, y) points used)."""
    angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    pts = np.empty((0, 2))
    for _ in range(passes):
        x, y, r = ray_peaks(img, e[0], e[1], angles, _radius_on(e, angles), search)
        dev = r - _radius_on(e, angles)
        ok = np.isfinite(dev)
        if ok.sum() < 5:
            break
        med = np.median(dev[ok])
        mad = 1.4826 * np.median(np.abs(dev[ok] - med)) + 0.25
        ok &= np.abs(dev - med) <= 3 * mad
        if ok.sum() < 5:
            break
        pts = np.column_stack([x[ok], y[ok]])
        e = _ellipse(pts)
        search = max(5, search // 2)
    return e, pts


def fit_points(img, points, search=30):
    """MuscleX's fit from clicked points (fit, move each point to the ray maximum, fit again),
    then the ray refinement: (ellipse, refined clicked points, ray points)."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 5:
        raise ValueError("select at least 5 points on the ring")
    e = _ellipse(pts)
    ang = np.arctan2(pts[:, 1] - e[1], pts[:, 0] - e[0])
    dist = np.hypot(pts[:, 0] - e[0], pts[:, 1] - e[1])
    x, y, _ = ray_peaks(img, e[0], e[1], ang, dist, search)
    moved = np.column_stack([np.where(np.isfinite(x), x, pts[:, 0]), np.where(np.isfinite(y), y, pts[:, 1])])
    e = _ellipse(moved)
    e, rays = refine(img, e)
    return e, moved, rays


def fit_auto(img, centre=None, rmin=None):
    """Automatic first ring (initial_auto) refined on rays: (ellipse, ray points)."""
    return refine(img, initial_auto(img, centre, rmin), search=40, passes=4)


# ---------------------------------------------------------------- calibration dicts

def from_ring(radius, d_cal=D_AGBE_NM, ellipse=None, source=None, d_m3=None):
    """Calibration keys for the calibrant ring at ``radius`` px (same keys as calibrate_m3.from_m3,
    except n_m3_pixels: ``predicted_m3_pixels`` = where M3 = ``d_m3`` would be)."""
    c = float(radius) * float(d_cal)
    out = {"method": "calibrant", "ring_radius_pixels": float(radius), "d_calibrant_nm": float(d_cal),
           "lambda_sdd": c, "inv_nm_per_pixel": 1.0 / c if c else None}
    if ellipse is not None:
        cx, cy, a, b, ang = ellipse
        out.update(ring_center=[cx, cy], ring_semi_axes=[a, b], ring_angle_deg=ang)
    if source:
        out["calibrant_source"] = os.path.abspath(source)
    if d_m3:
        out["predicted_m3_pixels"] = c / d_m3
    return out


def radius_of(e):
    return (e[2] + e[3]) / 2.0


_NUMPY_OK = {("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"), ("numpy", "dtype"),
             ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
             ("numpy", "ndarray")}  # rebuild numpy values from their bytes, nothing else


class _PlainUnpickler(pickle.Unpickler):
    """Loads plain values and numpy scalars/arrays only (MuscleX stores np.float64 radii); every other
    global is refused, so a calibration.info cannot run code."""

    def find_class(self, module, name):
        if (module, name) in _NUMPY_OK:
            import importlib
            return getattr(importlib.import_module(module), name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def read_musclex_cache(path, d_m3=None):
    """Calibration keys from a MuscleX calibration.info: lambda_sdd = silverB * radius for a calibrant
    image ("img"), lambda * sdd / pixel_size for entered parameters."""
    with open(path, "rb") as f:
        cache_ = _PlainUnpickler(f).load()
    s = cache_.get("settings") if isinstance(cache_, dict) else None
    if not s:
        raise ValueError(f"{path}: no calibration settings")
    if s.get("type") == "img" and "radius" in s and "silverB" in s:
        out = from_ring(s["radius"], s["silverB"], d_m3=d_m3)
        if "center" in s:
            out["ring_center"] = list(s["center"])
    elif all(s.get(k) for k in ("lambda", "sdd", "pixel_size")):
        c = s["lambda"] * s["sdd"] / s["pixel_size"]
        out = {"method": "calibrant", "lambda_sdd": c, "inv_nm_per_pixel": 1.0 / c}
        if d_m3:
            out["predicted_m3_pixels"] = c / d_m3
    else:
        raise ValueError(f"{path}: calibration settings without a scale")
    out["calibrant_source"] = os.path.abspath(path)
    if cache_.get("path"):
        out["calibrant_image"] = cache_["path"]
    return out


def find_musclex_cache(qf):
    """A MuscleX calibration.info for the qf folder: in <qf>/settings, its parent's settings or the
    grandparent's (an experiment folder over several recordings); None if there is none."""
    d = os.path.abspath(qf)
    for _ in range(3):
        path = os.path.join(d, "settings", "calibration.info")
        if os.path.isfile(path):
            return path
        d = os.path.dirname(d)
    return None


def calibrate_source(path, d_cal=D_AGBE_NM, d_m3=None, points=None):
    """Calibration from a calibration.info or a calibrant image (automatic, or from ``points``)."""
    if path.endswith(".info"):
        return read_musclex_cache(path, d_m3)
    img = load_image(path)
    if points is not None:
        e, _, rays = fit_points(img, points)
    else:
        e, rays = fit_auto(img)
    out = from_ring(radius_of(e), d_cal, e, path, d_m3)
    out["ring_points_used"] = int(len(rays))
    return out


def source_key(path):
    """What identifies a calibrant source for the cache: its path and modification time."""
    path = os.path.abspath(path)
    return {"calibrant_source": path, "calibrant_mtime": os.stat(path).st_mtime_ns}


_FITS = {}  # (source key, d) -> calibration: one calibrant image often serves every recording of a run


def calibrant_calibration(source, d_cal, d_m3):
    """calibrate_source, remembered for the session by the source's path and modification time."""
    key = (tuple(source_key(source).items()), d_cal)
    if key not in _FITS:
        _FITS[key] = calibrate_source(source, d_cal)
    out = dict(_FITS[key])
    if d_m3 and out.get("lambda_sdd"):
        out["predicted_m3_pixels"] = out["lambda_sdd"] / d_m3
    return out


def load_calibration(qf, out_dir, width, p):
    """(calibration, note) for a recording, written to <out_dir>/calibration.json:
      * a calibration set by hand in the Calibration window (``manual``; M3 for this strip width,
        or a calibrant) is kept, whatever p["calibration"] says;
      * p["calibration"] == "calibrant": p["calibrant_file"] (an image or a calibration.info), else the
        MuscleX calibration.info found by find_musclex_cache; with neither, M3 (the note says so);
      * else M3 (calibrate_m3.load_or_calibrate).
    The note says where the calibration came from, for the log."""
    from . import cache
    from .calibrate_m3 import load_or_calibrate
    from .kymograph import find_frames
    os.makedirs(out_dir, exist_ok=True)
    path, d_m3 = os.path.join(out_dir, "calibration.json"), p["d_m3"]
    saved = cache.read_json(path)
    if saved.get("manual") and saved.get("method") == "calibrant" and saved.get("lambda_sdd"):
        if saved.get("ring_radius_pixels") and not str(saved.get("calibrant_source", "")).endswith(".info"):
            saved.update(from_ring(saved["ring_radius_pixels"], saved["d_calibrant_nm"]))
        saved["predicted_m3_pixels"] = saved["lambda_sdd"] / d_m3
        return saved, "manual calibrant"
    note = ""
    if p.get("calibration") == "calibrant":
        source = p.get("calibrant_file") or find_musclex_cache(qf)
        if source and os.path.isfile(source):
            key = dict(source_key(source), method="calibrant")
            if not source.endswith(".info"):  # a calibration.info brings its own d
                key["d_calibrant_nm"] = p["d_calibrant"]
            if cache.matches(saved, key):
                saved["predicted_m3_pixels"] = saved["lambda_sdd"] / d_m3
                return saved, "calibrant (cached)"
            cal = dict(calibrant_calibration(source, p["d_calibrant"], d_m3), **key)
            with open(path, "w") as f:
                json.dump(cal, f, indent=2)
            return cal, "calibrant"
        note = (f"calibrant file {source} not found" if source else
                "no calibrant file set and no MuscleX settings/calibration.info found") + "; using M3"
    from .frames import load_excluded
    cal, cached = load_or_calibrate(find_frames(qf), out_dir, width, p["m3_rmin"], d_m3, p["m3_frames"],
                                    p["m3_method"], p["m3_window"], load_excluded(out_dir), p["dark_fraction"])
    cal = dict(cal, method="m3")
    return cal, note or ("manual M3" if cal.get("manual") else "M3 (cached)" if cached else "M3")


def describe(cal):
    """One line for the log."""
    if cal.get("method") == "calibrant":
        ring = f"ring r = {cal['ring_radius_pixels']:.2f} px, " if cal.get("ring_radius_pixels") else ""
        src = os.path.basename(cal.get("calibrant_source", ""))
        return (f"calibrant {ring}lambda_sdd = {cal['lambda_sdd']:.1f} (from {src}); "
                f"M3 expected at {cal.get('predicted_m3_pixels', float('nan')):.1f} px")
    how = ""
    if cal.get("m3_frames") and not cal.get("manual"):
        from .frames import format_frames
        how = f" ({cal.get('m3_method', 'max')}, frames {format_frames(cal['m3_frames'])})"
    return f"M3 at {cal['n_m3_pixels']:.2f} px{how}, lambda_sdd = {cal['lambda_sdd']:.1f}"


def save_fit_png(img, e, rays, path, clicked=None):
    from matplotlib.figure import Figure
    from matplotlib.patches import Ellipse
    fig = Figure(figsize=(7, 7))
    ax = fig.subplots()
    cx, cy, a, b, ang = e
    shown = np.log1p(np.clip(np.nan_to_num(img), 0, None))
    lo, hi = np.percentile(shown, [1, 99.8])
    ax.imshow(shown, cmap="gray", vmin=lo, vmax=hi)
    ax.add_patch(Ellipse((cx, cy), 2 * a, 2 * b, angle=ang, fill=False, color="red", lw=0.8))
    if len(rays):
        ax.plot(rays[:, 0], rays[:, 1], ".", color="cyan", ms=2)
    if clicked is not None:
        ax.plot(clicked[:, 0], clicked[:, 1], "o", mfc="none", color="yellow", ms=7)
    ax.plot([cx], [cy], "r+")
    m = 1.3 * max(a, b)
    ax.set_xlim(cx - m, cx + m)
    ax.set_ylim(cy + m, cy - m)
    ax.set_title(f"centre ({cx:.2f}, {cy:.2f})  r = {(a + b) / 2:.3f} px  (a {a:.2f}, b {b:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="calibrant image (.h5 master, .tif, ...) or MuscleX calibration.info")
    p.add_argument("--d", type=float, default=D_AGBE_NM, help=f"calibrant ring d-spacing, nm (default {D_AGBE_NM})")
    p.add_argument("--d-m3", type=float, default=14.34, help="M3 spacing for the predicted M3 radius")
    p.add_argument("--points", nargs="+", metavar="X,Y", help="points on the ring instead of the automatic search")
    p.add_argument("-o", "--output", help="calibration JSON (default: print only)")
    p.add_argument("--debug", action="store_true", help="also save <output or source>_ring.png")
    args = p.parse_args()

    points = np.array([[float(v) for v in s.split(",")] for s in args.points]) if args.points else None
    if args.source.endswith(".info"):
        data = read_musclex_cache(args.source, args.d_m3)
    else:
        img = load_image(args.source)
        if points is not None:
            e, clicked, rays = fit_points(img, points)
        else:
            (e, rays), clicked = fit_auto(img), None
        data = from_ring(radius_of(e), args.d, e, args.source, args.d_m3)
        data["ring_points_used"] = int(len(rays))
        if args.debug:
            stem = os.path.splitext(args.output or args.source)[0]
            save_fit_png(img, e, rays, stem + "_ring.png", clicked)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(data, f, indent=2)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
