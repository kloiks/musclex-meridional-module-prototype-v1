#!/usr/bin/env python3
"""M3 internal calibration from a centred, rotated (quadrant-folded) TIF.

The M3 meridional reflection is the 3rd order of the ~42.9 nm myosin repeat,
d_M3 = 14.34 nm.  Its pixel radius n_M3 from the centre fixes the
small-angle scale  C = n_M3 * d_M3  [nm * px]  (MuscleX lambda_sdd),
so q = n / C  [nm^-1].

The run (load_or_calibrate) averages the profile over a few resting frames (default 1-5, numbered
from 0; frame 0 is often only partly exposed) and takes M3 at the centre of a Gaussian fitted round
the strongest peak beyond rmin (``method`` "gaussian"; falls back to the intensity centroid if the fit
fails), to a fraction of a pixel.  "centroid" and "max" (the brightest whole pixel, as before) are
the other methods.

Examples:
    python calibrate_m3.py frame_00001_folded_compressed.tif --gap 20 --rmin 250 --debug
    python calibrate_m3.py qf_results --frames 1-5 --method gaussian -o cal.json
"""
import argparse
import json
import os

import numpy as np
from PIL import Image
from matplotlib.figure import Figure

from . import cache
from .background import convex_hull_subtract

D_M3_NM = 14.34  # 42.9 / 3
METHODS = ("gaussian", "centroid", "max")  # how M3 is placed on the (averaged) profile


def meridional_profile(img, gap):
    """Meridian strip of width ``gap`` summed across, folded about the centre by radius."""
    cy, cx = img.shape[0] // 2, img.shape[1] // 2
    left = cx - gap // 2  # the same columns as kymograph.build_kymograph, odd widths too
    mer = img[:, left:left + gap].sum(axis=1)
    radii = np.arange(min(cy, len(mer) - 1 - cy) + 1)
    return radii, mer[cy - radii] + mer[cy + radii]


def calibrate(img, gap, rmin, d_m3=D_M3_NM):
    """Return (calibration dict, radii, background-subtracted profile)."""
    radii, folded = meridional_profile(img, gap)
    folded = convex_hull_subtract(folded, rmin)
    n_m3 = int(radii[np.argmax(np.where(radii >= rmin, folded, 0))])
    data = dict(from_m3(n_m3, d_m3), rmin_pixels=rmin, gap_pixels=gap)
    return data, radii, folded


def m3_fit(radii, folded, rmin, method="gaussian", window=6):
    """M3 on a background-subtracted profile, as a dict: ``position`` (px), ``method`` (the one actually
    used), ``window`` and ``gauss`` ((amplitude, centre, sigma, constant) of the fit, else None).
    "max": the strongest point at radius >= rmin; "centroid": the intensity centroid within +- ``window``
    px of it (recentred three times); "gaussian": the centre of a Gaussian plus constant fitted over that
    window (the centroid if the fit fails or its centre leaves the window)."""
    radii = np.asarray(radii, dtype=float)
    y = np.where(radii >= rmin, folded, 0.0)
    peak = float(radii[int(np.argmax(y))])
    out = dict(position=peak, method="max", window=window, gauss=None)
    if method == "max":
        return out
    c = peak
    for _ in range(3):
        sel = np.abs(radii - c) <= window
        w = np.clip(y[sel], 0, None)
        if w.sum() <= 0:
            return out
        c = float((radii[sel] * w).sum() / w.sum())
    out.update(position=c, method="centroid")
    if method == "centroid":
        return out
    from scipy.optimize import curve_fit
    sel = np.abs(radii - c) <= window
    x, v = radii[sel], y[sel]
    try:
        (amp, mu, sigma, base), _ = curve_fit(gaussian, x, v, p0=[v.max(), c, max(1.0, window / 3), 0.0], maxfev=5000)
    except (RuntimeError, ValueError):
        return out
    if amp > 0 and abs(mu - c) <= window and 0.3 <= abs(sigma) <= 2 * window:
        out.update(position=float(mu), method="gaussian",
                   gauss=(float(amp), float(mu), float(abs(sigma)), float(base)))
    return out


def gaussian(t, amp, mu, sigma, base):
    return amp * np.exp(-0.5 * ((t - mu) / sigma) ** 2) + base


def m3_position(radii, folded, rmin, method="gaussian", window=6):
    """(position in px, method used) of m3_fit."""
    fit = m3_fit(radii, folded, rmin, method, window)
    return fit["position"], fit["method"]


def mean_profile(paths, gap, rmin, dark_fraction=0.05):
    """(radii, profile minus its convex hull from rmin, frames used) averaged over the images
    ``paths`` that are not blank (strip total < ``dark_fraction`` of the median of the others).
    The profile is the kymograph's (kymograph.strip_profile, one half of the axial axis) on its radius
    axis (kymograph.radii: the true radius, row cy at 0.5 px), the scale of the tracked peaks."""
    from .kymograph import radii as row_radii, row0_radius, strip_profile
    profiles, row0 = [], 0.5
    for path in paths:
        img = np.asarray(Image.open(path), dtype=float)
        profiles.append(strip_profile(img, gap))
        row0 = row0_radius(img.shape[0])
    n = min(len(p) for p in profiles)
    stack = np.array([p[:n] for p in profiles])
    totals = stack.sum(axis=1)
    used = totals >= dark_fraction * np.median(totals) if len(totals) > 1 else np.ones(1, bool)
    r = row_radii(n, row0)
    return r, convex_hull_subtract(stack[used].mean(axis=0), int(np.searchsorted(r, rmin))), used


def chosen_frames(n_frames, frames_text, exclude=None):
    """Frame numbers (from 0) of ``frames_text`` that exist and are not excluded; frame 0 if none is left."""
    from .frames import parse_frames
    chosen = [f for f in parse_frames(frames_text or "0") if f < n_frames and f not in set(exclude or ())]
    return chosen or [0]


def calibrate_frames(paths, gap, rmin, d_m3=D_M3_NM, method="gaussian", window=6, dark_fraction=0.05):
    """Calibration from the profile averaged over the images ``paths``: (calibration dict, radii,
    profile).  The dict records the method used (the centroid if a Gaussian fit failed)."""
    radii, folded, used = mean_profile(paths, gap, rmin, dark_fraction)
    n_m3, used_method = m3_position(radii, folded, rmin, method, window)
    data = dict(from_m3(n_m3, d_m3), rmin_pixels=rmin, gap_pixels=gap, m3_method=used_method,
                m3_window_pixels=window)
    data["blank_frames_skipped"] = int((~used).sum())
    return data, radii, folded


def from_m3(n_m3, d_m3=D_M3_NM):
    """Calibration keys for an M3 at ``n_m3`` px."""
    c = n_m3 * d_m3
    return {"n_m3_pixels": n_m3, "d_m3_nm": d_m3, "lambda_sdd": c,
            "inv_nm_per_pixel": 1.0 / c if c else None}


def save_projection_png(radii, folded, n_m3, rmin, path, label="meridional projection (hull subtracted)"):
    fig = Figure(figsize=(10, 4))
    ax = fig.subplots()
    ax.plot(radii, folded, lw=1.0, color="black", label=label)
    ax.axvspan(0, rmin, color="grey", alpha=0.2, label=f"rmin = {rmin}")
    ax.axvline(n_m3, color="red", ls="--", label=f"M3 @ {n_m3:.2f} px")
    ax.set_xlabel("radius from centre [pixels]")
    ax.set_ylabel("summed intensity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def calibrate_file(image, gap, rmin, out_json, debug_png=None, d_m3=D_M3_NM):
    img = np.asarray(Image.open(image), dtype=float)
    data, radii, folded = calibrate(img, gap, rmin, d_m3)
    data["image"] = os.path.abspath(image)
    with open(out_json, "w") as f:
        json.dump(data, f, indent=2)
    if debug_png:
        save_projection_png(radii, folded, data["n_m3_pixels"], rmin, debug_png)
    return data


def load_or_calibrate(frames, out_dir, width, rmin, d_m3, m3_frames="1-5", method="gaussian", window=6,
                      exclude=None, dark_fraction=0.05):
    """(calibration, cached) for a recording whose images are ``frames`` (find_frames order):
    M3 on the profile averaged over ``m3_frames`` (numbered from 0, less ``exclude``), placed by
    ``method``.  <out_dir>/calibration.json is reused if made from the same images (names, sizes, times),
    width, rmin, d_M3, frames, method and window; one set by hand in the Calibration window is reused
    for the same recording and width, with the current d_M3."""
    path = os.path.join(out_dir, "calibration.json")
    cal = cache.read_json(path)
    used = chosen_frames(len(frames), m3_frames, exclude)
    paths = [frames[i] for i in used]
    first = os.path.abspath(frames[0])
    if cal.get("manual") and "n_m3_pixels" in cal and cal.get("gap_pixels") == width and (
            cal.get("qf") == os.path.dirname(first) or cal.get("image") == first):
        return dict(cal, **from_m3(cal["n_m3_pixels"], d_m3)), True
    key = m3_key(frames, used, width, rmin, d_m3, method, window)
    if "n_m3_pixels" in cal and cache.matches(cal, key):
        return cal, True
    data, radii, folded = calibrate_frames(paths, width, rmin, d_m3, method, window, dark_fraction)
    data.update(key, image=first)
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    save_projection_png(radii, folded, data["n_m3_pixels"], rmin, os.path.join(out_dir, "calibration_projection.png"),
                        f"mean of frames {format_used(used)} (hull subtracted); M3 by {data['m3_method']}")
    return data, False


def m3_key(frames, used, width, rmin, d_m3, method, window):
    """What an automatic M3 calibration of the images ``frames`` (all of them, find_frames order) over the
    frame numbers ``used`` depends on; a saved calibration holding all of it is reused."""
    return dict(radius_axis="true radius (row cy at its distance from the centre)",  # made before: recalibrate
                qf=os.path.dirname(os.path.abspath(frames[0])), gap_pixels=width, rmin_pixels=rmin, d_m3_nm=d_m3,
                m3_frames=list(used), m3_method_requested=method, m3_window_pixels=window,
                frames_hash=cache.frames_hash([frames[i] for i in used]))


def format_used(frames):
    from .frames import format_frames
    return format_frames(frames)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", help="a folded image, or a qf folder (then --frames are averaged)")
    p.add_argument("--gap", type=int, default=20, help="meridian strip width in px (default 20)")
    p.add_argument("--rmin", type=int, default=250, help="min radius in px for M3 (default 250)")
    p.add_argument("--frames", default="1-5", help="qf folder: frames to average, from 0 (default 1-5)")
    p.add_argument("--method", choices=METHODS, default=None,
                   help="M3 position: gaussian, centroid or max (default: gaussian for a folder, max for one image)")
    p.add_argument("--window", type=int, default=6, help="half-width of the centroid/Gaussian window, px")
    p.add_argument("-o", "--output", help="calibration JSON (default <image>_calibration.json)")
    p.add_argument("--debug", action="store_true", help="also save the projection PNG")
    args = p.parse_args()

    if os.path.isdir(args.image):
        from .kymograph import find_frames
        frames = find_frames(args.image)
        used = chosen_frames(len(frames), args.frames)
        data, radii, folded = calibrate_frames([frames[i] for i in used], args.gap, args.rmin,
                                               method=args.method or "gaussian", window=args.window)
        data.update(qf=os.path.abspath(args.image), m3_frames=used)
        out = args.output or os.path.join(args.image, "calibration.json")
        with open(out, "w") as f:
            json.dump(data, f, indent=2)
        if args.debug:
            save_projection_png(radii, folded, data["n_m3_pixels"], args.rmin, os.path.splitext(out)[0] + "_projection.png")
        print(json.dumps(data, indent=2))
        return
    stem = os.path.splitext(args.image)[0]
    if args.method and args.method != "max":
        img = np.asarray(Image.open(args.image), dtype=float)
        radii, folded = meridional_profile(img, args.gap)
        folded = convex_hull_subtract(folded, args.rmin)
        n, used_method = m3_position(radii, folded, args.rmin, args.method, args.window)
        data = dict(from_m3(n), rmin_pixels=args.rmin, gap_pixels=args.gap, m3_method=used_method,
                    image=os.path.abspath(args.image))
        with open(args.output or stem + "_calibration.json", "w") as f:
            json.dump(data, f, indent=2)
        print(json.dumps(data, indent=2))
        return
    data = calibrate_file(args.image, args.gap, args.rmin,
                          args.output or stem + "_calibration.json",
                          stem + "_projection.png" if args.debug else None)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
