"""The app's parameters (config/parameters.json) and the paths of its config files."""
import json
import os

from . import ROOT, cache
from . import maxflow
from . import multiscale
from . import unet
from .calibrate_m3 import D_M3_NM
from .calibrate_ring import D_AGBE_NM

CONFIG = os.path.join(ROOT, "config")
PARAMS_JSON = os.path.join(CONFIG, "parameters.json")
PEAKS_CSV = os.path.join(CONFIG, "expected_peaks.csv")

DEFAULTS = dict(multiscale.DEFAULTS, **unet.DEFAULTS, **maxflow.DEFAULTS,
                width=20, grouping=4, m3_rmin=250, d_m3=D_M3_NM, m3_frames="1-5", m3_method="gaussian", m3_window=6, pos_lo=0, pos_hi=1200, stretch=1.4,
                calibration="m3", calibrant_file="", d_calibrant=D_AGBE_NM,  # px -> nm: M3 or calibrant ring
                norm_i0=False, norm_between="none", norm_frames="2-20",  # Normalization dialog
                gauss_group_pct=6.0, gauss_pad_pct=3.0, gauss_rest_frames="2-20",
                gauss_fwhm_min=0.0, gauss_fwhm_max=0.004, gauss_bg_max=2.0, gauss_bg_zero=False,
                gauss_bg_hull="resting", gauss_bg_line="resting",
                gauss_fix_width_all=False, gauss_fix_width_m2=False, gauss_fix_width_m3=False,
                gauss_fix_width_m6=False, gauss_tie_width_all=True, gauss_tie_width_m2=False,
                gauss_tie_width_m3=False, gauss_tie_width_m6=False)  # Gaussian peak fitting (viewer)


def load_params():
    """The saved parameters; missing keys use the defaults, unknown ones are dropped."""
    saved = cache.read_json(PARAMS_JSON)
    if "smooth" in saved:  # before smooth_b / smooth_p: one smoothing for both
        saved = dict({"smooth_b": saved["smooth"], "smooth_p": saved["smooth"]}, **saved)
    return {k: saved.get(k, default) for k, default in DEFAULTS.items()}


def save_params(values):
    """Update config/parameters.json with ``values``, keeping the other keys."""
    merged = dict(load_params(), **values)  # read before opening: "w" empties the file
    os.makedirs(CONFIG, exist_ok=True)
    with open(PARAMS_JSON, "w") as f:
        json.dump(merged, f, indent=2)
