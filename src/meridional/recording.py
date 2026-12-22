"""One tracked recording as the viewer shows it: its kymograph, tracks and, per grouping, backgrounds."""
import csv
import os
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from . import cache
from . import gaussfit
from . import multiscale
from .background import column_backgrounds, profile_noise, shared_background, smoothed
from .ddf import column_time, from_trigger, load_traces
from .frames import format_frames, parse_frames
from .kymograph import load_kymograph, recording_name
from .labels import unmatched_names
from .params import load_params

GROUPS = (1, 2, 4, 8, 16)  # frame groupings always on offer, whatever the tracker and its scales


class Job(NamedTuple):
    """What to run for one recording."""
    qf: str
    ddf: str  # "" if none
    out: str

    @property
    def label(self):
        return recording_name(self.qf)


class Grouping(NamedTuple):
    """Position x frame arrays at one grouping."""
    grouped: np.ndarray      # sliding mean, as the tracker saw it
    profiles: np.ndarray     # ... smoothed along r (smooth_p)
    backgrounds: np.ndarray  # each column's own hull or fit
    flats: np.ndarray        # profiles minus the background the tracker subtracted


class Column(NamedTuple):
    """One frame at one grouping, along r."""
    profile: np.ndarray
    background: np.ndarray  # the one subtracted
    flat: np.ndarray
    sigma: np.ndarray


class RestBackground(NamedTuple):
    """The background fixed for the Gaussian fits, from the average of the resting frames."""
    hull: np.ndarray     # subtracted from every frame (as the Background... settings find it)
    flat: np.ndarray     # the resting average minus the hull
    sigma: np.ndarray
    cols: np.ndarray     # the kept frames averaged (indices)
    note: str            # "" or why other frames were used


class GaussSettings(NamedTuple):
    """The Gaussian peak fitting parameters (also the cache key of the fits, with the grouping)."""
    group_pct: float
    pad_pct: float
    rest_frames: str
    fwhm_min: float
    fwhm_max: float
    bg_max: float
    bg_zero: bool
    hull_per_frame: bool  # the background curve (hull or fit) of each frame, else of the resting average
    line_per_frame: bool  # each cluster's flat line fitted in each frame, else fixed from the resting average
    fix_width_all: bool   # every cluster's widths fixed from the resting average
    fix_width_names: tuple  # else the clusters holding a peak of these names (e.g. ("M3",)) fixed
    tie_width_all: bool   # every cluster's widths one shared sigma, fitted per frame
    tie_width_names: tuple  # else the clusters holding a peak of these names tied

    @property
    def fwhm(self):
        return self.fwhm_min, self.fwhm_max

    @property
    def fixes_widths(self):
        return self.fix_width_all or bool(self.fix_width_names)

    @property
    def uses_rest(self):
        """Whether anything is taken from the resting frames."""
        return (not self.hull_per_frame or not (self.line_per_frame or self.bg_zero)) or self.fixes_widths

    def describe_widths(self):
        def which(every, names):
            return "all clusters" if every else f"{', '.join(names)} cluster{'s' * (len(names) > 1)}"
        parts = []
        if self.fix_width_all or self.fix_width_names:
            parts.append(f"widths fixed from resting frames ({which(self.fix_width_all, self.fix_width_names)})")
        if self.tie_width_all or self.tie_width_names:
            parts.append(f"one width per cluster ({which(self.tie_width_all, self.tie_width_names)})")
        return ", ".join(parts) or "widths free"

    def chosen(self, every, names, plan, labels):
        """Indices of the Clusters of ``plan`` that ``every`` / ``names`` select (labels: {track: name})."""
        return {j for j, cl in enumerate(plan) if every or any(labels.get(a) in names for a in cl.tracks)}

    def describe(self, rest):
        """The background, in words, for titles and the CSV header; ``rest``: the resting frames."""
        hull = "per frame" if self.hull_per_frame else f"from resting frames {rest}"
        line = ("fixed at 0" if self.bg_zero else "per frame" if self.line_per_frame
                else f"from resting frames {rest}")
        return f"background curve {hull}, flat line {line}, {self.describe_widths()}"


class GaussFits(NamedTuple):
    """The Gaussian fits of every tracked peak at one grouping (gaussfit)."""
    area: np.ndarray     # track x kept frame; NaN: not tracked there, or the fit failed
    fwhm: np.ndarray
    height: np.ndarray
    centre: np.ndarray   # q
    clusters: list       # per kept frame: [ClusterFit]
    plan: list           # [gaussfit.Cluster], fixed for the sequence
    lines: list          # per Cluster: (a, b, fitted to the resting profile), or None: fitted per frame
    widths: dict         # {track: sigma (q)} kept fixed in every frame (from the resting profile)
    tied: set            # indices of the Clusters with one shared width per frame
    rest: RestBackground


class Peak(NamedTuple):
    x: float       # background-subtracted intensity at the peak
    q: float
    name: str
    height: float  # as tracked


@dataclass
class Recording:
    label: str
    color: str
    traces: list          # force and length, time from the trigger; [] without a .ddf
    dt: float             # s per frame
    inv: float            # nm^-1 per px
    detector: str         # "multiscale", "unet" or "maxflow"
    params: dict
    n_source: int         # frames, the excluded ones included
    frames: np.ndarray    # the frames kept
    pos: np.ndarray       # radius (px) of each row
    base: np.ndarray      # kymograph, position x kept frame
    scales: np.ndarray    # the tracker's
    r: np.ndarray         # scale x track x kept frame
    height: np.ndarray
    labels: dict          # track -> name
    unmatched: dict       # track -> X1, X2, ... (U-Net, max-flow)
    npy: str = ""         # the kymograph file (its folder is the output folder)
    qf: str = ""          # the quadrant-folded images
    track_dir: str = ""   # the tracker's output folder (gaussian_fits_s*.csv go there)
    s: int = 1            # frames grouped in the current view
    k: int = 0            # index of the tracker scale whose tracks it shows
    _groupings: dict = field(default_factory=dict)

    def __post_init__(self):
        self.q = self.pos * self.inv
        self.raw_base, self.raw_height = self.base, self.height  # before normalisation
        self.norm_note = ""                                       # for the kymograph title
        self.beam = None                                          # BeamLog while normalised, else None
        self.factors = np.ones(len(self.frames))                  # per kept frame, applied
        self.times = (self.frames + 0.5) * self.dt
        self.t_end = self.n_source * self.dt
        self.shared = shared_background(self.base, self.pos, self.params)  # None: one per column
        self._column = {int(f): i for i, f in enumerate(self.frames)}
        self._gauss = {}  # (grouping, *GaussSettings) -> GaussFits
        self._rest = {}   # rest frames -> RestBackground

    # ---------------------------------------------------------------- normalisation

    def normalize(self, factors):
        """Multiply each kept frame of the kymograph (and the tracked heights) by its factor;
        ones = as measured."""
        self.factors = np.asarray(factors, dtype=float)
        self.base = self.raw_base * self.factors
        self.height = self.raw_height * self.factors
        self.shared = shared_background(self.base, self.pos, self.params)
        self._groupings, self._gauss, self._rest = {}, {}, {}

    # ---------------------------------------------------------------- grouping

    def scale_for(self, want):
        """(s, k) when ``want`` is selected: s frames grouped and the tracker scale nearest to that
        (U-Net has only the per-frame one)."""
        s = want if want in GROUPS else int(self.scales[np.argmin(np.abs(self.scales - want))])
        s = min(s, len(self.frames))
        return s, int(np.argmin(np.abs(self.scales - s)))

    def group_by(self, want):
        self.s, self.k = self.scale_for(want)

    @property
    def view(self):
        """The arrays at the current grouping, computed once."""
        if self.s not in self._groupings:
            grouped = multiscale.bin_time(self.base, self.s)
            profiles = np.column_stack([smoothed(col, self.params["smooth_p"]) for col in grouped.T])
            backgrounds = column_backgrounds(grouped, self.pos, self.params)
            subtracted = backgrounds if self.shared is None else self.shared[:, None]
            self._groupings[self.s] = Grouping(grouped, profiles, backgrounds, profiles - subtracted)
        return self._groupings[self.s]

    @staticmethod
    def gauss_settings():
        p = load_params()
        return GaussSettings(float(p["gauss_group_pct"]), float(p["gauss_pad_pct"]), str(p["gauss_rest_frames"]),
                             float(p["gauss_fwhm_min"]), float(p["gauss_fwhm_max"]), float(p["gauss_bg_max"]),
                             bool(p["gauss_bg_zero"]), p["gauss_bg_hull"] == "per frame",
                             p["gauss_bg_line"] == "per frame", bool(p["gauss_fix_width_all"]),
                             tuple(name for name in ("M2", "M3", "M6") if p[f"gauss_fix_width_{name.lower()}"]),
                             bool(p["gauss_tie_width_all"]),
                             tuple(name for name in ("M2", "M3", "M6") if p[f"gauss_tie_width_{name.lower()}"]))

    def has_gauss(self):
        """Whether the Gaussian fits at the current grouping and settings are computed already."""
        return (self.s, *self.gauss_settings()) in self._gauss

    def rest_background(self, rest_text):
        """RestBackground of the kept frames listed in ``rest_text`` (e.g. "2-20"); all kept frames if
        none of them is kept or the list cannot be read."""
        if rest_text not in self._rest:
            note = ""
            try:
                cols = np.flatnonzero(np.isin(self.frames, parse_frames(rest_text)))
            except ValueError as e:
                cols, note = np.empty(0, int), f"resting frames: {e}"
            if not cols.size:
                cols = np.arange(len(self.frames))
                note = note or f"no resting frame {rest_text} kept"
                note += ": all frames averaged"
            mean = self.base[:, cols].mean(axis=1)
            hull = column_backgrounds(mean[:, None], self.pos, self.params)[:, 0]
            flat, sigma = profile_noise(mean, self.params, hull)
            self._rest[rest_text] = RestBackground(hull, flat, sigma, cols, note)
        return self._rest[rest_text]

    def gauss_hull(self, col=None):
        """The background curve subtracted before the Gaussian fits, at the current grouping: the
        resting hull, or each frame's own (gauss_bg_hull); of the frame ``col``, or as columns
        (broadcastable against view.profiles) for None."""
        settings = self.gauss_settings()
        if settings.hull_per_frame:
            return self.view.backgrounds[:, col] if col is not None else self.view.backgrounds
        hull = self.rest_background(settings.rest_frames).hull
        return hull if col is not None else hull[:, None]

    def gauss_column(self, col):
        """(flat, sigma) of a frame at the current grouping minus the background curve, as fitted."""
        return profile_noise(self.view.grouped[:, col], self.params, self.gauss_hull(col))

    @property
    def gauss(self):
        """GaussFits at the current grouping: every peak tracked (at scale k) in each kept frame,
        fitted on the profile minus the background curve (the resting hull or the frame's own), on
        its cluster's line (fixed from the resting average, at 0, or fitted per frame); computed
        once, then written to <tracking folder>/gaussian_fits_s<s>.csv."""
        st = self.gauss_settings()
        key = (self.s, *st)
        if key not in self._gauss:
            r = self.r[self.k] * self.inv  # q
            rest = self.rest_background(st.rest_frames)
            tracks = np.flatnonzero(np.isfinite(r).any(axis=1))
            dq = float(np.median(np.diff(self.q)))
            plan = gaussfit.plan_clusters(tracks, np.nanmedian(r[tracks], axis=1), st.group_pct, st.pad_pct, dq)
            rest_q = {}
            for a in tracks:
                at_rest = r[a, rest.cols]
                rest_q[a] = float(np.nanmedian(at_rest if np.isfinite(at_rest).any() else r[a]))
            if st.line_per_frame and not st.bg_zero:
                lines = [None] * len(plan)
            else:
                lines = gaussfit.rest_lines(self.q, rest.flat, rest.sigma, plan, rest_q, st.fwhm, st.bg_max,
                                            st.bg_zero)
            which = st.chosen(st.fix_width_all, st.fix_width_names, plan, self.labels)
            tied = st.chosen(st.tie_width_all, st.tie_width_names, plan, self.labels)
            widths = gaussfit.rest_widths(self.q, rest.flat, rest.sigma, plan, rest_q, which, st.fwhm,
                                          st.bg_max, st.bg_zero, tied) if which else {}

            arrays = {name: np.full(r.shape, np.nan) for name in ("area", "fwhm", "height", "centre")}
            per_frame, prev = [], {}
            for col in range(len(self.frames)):
                flat, sigma = profile_noise(self.view.grouped[:, col], self.params,
                                            self.view.backgrounds[:, col] if st.hull_per_frame else rest.hull)
                peaks = {int(a): float(r[a, col]) for a in np.flatnonzero(np.isfinite(r[:, col]))}
                fits, prev = gaussfit.fit_frame(self.q, flat, sigma, peaks, plan, lines, prev, st.fwhm, st.bg_max,
                                                widths, tied)
                for fit in fits:
                    for i, a in enumerate(fit.tracks):
                        if fit.ok:
                            for name, v in (("area", fit.area), ("fwhm", fit.fwhm), ("height", fit.amp),
                                            ("centre", fit.mu)):
                                arrays[name][a, col] = v[i]
                per_frame.append(fits)
            self._gauss[key] = GaussFits(clusters=per_frame, plan=plan, lines=lines, widths=widths, tied=tied,
                                         rest=rest, **arrays)
            self.write_gauss(self._gauss[key])
        return self._gauss[key]

    def name_of(self, a):
        return self.labels.get(a) or self.unmatched.get(a) or ""

    def write_gauss(self, fits):
        """<tracking folder>/gaussian_fits_s<s>.csv; skipped if the folder cannot be written."""
        if not self.track_dir:
            return
        path = os.path.join(self.track_dir, f"gaussian_fits_s{self.s}.csv")
        st = self.gauss_settings()
        try:
            with open(path, "w", newline="") as f:
                rest = format_frames(self.frames[fits.rest.cols])
                line = ("fixed at 0" if st.bg_zero
                        else f"at most {st.bg_max:g} x the window's median (0: no bound)")
                fitted = ("bg_line_fitted = 0: the fit failed" if fits.lines[0:1] == [None] else
                          "bg_line_fitted = 0: the resting fit failed, the line is at the window's ends' mean")
                f.write(f"# Gaussian fits on a flat background {line}, grouping {self.s}, tracker scale "
                        f"{int(self.scales[self.k])}; FWHM bounds {st.fwhm_min:g}-{st.fwhm_max:g} nm^-1 (0: none); "
                        f"intensities {'normalised' if self.norm_note else 'as measured'}"
                        f"{self.norm_note}; q, fwhm in nm^-1, area in I nm^-1\n"
                        f"# {st.describe(rest)}{'; ' + fits.rest.note if fits.rest.note else ''}; {fitted}; "
                        f"fwhm_fixed = 1: the FWHM is held at the resting fit's in every frame; "
                        f"fwhm_tied = 1: one FWHM shared by the cluster's peaks (fitted in each frame, or at rest "
                        f"if also fixed)\n")
                w = csv.writer(f)
                w.writerow(["frame", "time_s", "track", "name", "cluster", "d_nm", "q", "height", "fwhm_q", "area",
                            "bg_intercept", "bg_slope", "bg_q_centre", "bg_line_fitted", "window_q_lo", "window_q_hi",
                            "ok", "fwhm_fixed", "fwhm_tied"])
                cluster_of = {a: j for j, cl in enumerate(fits.plan) for a in cl.tracks}
                for col, clusters in enumerate(fits.clusters):
                    for fit in clusters:
                        j = cluster_of[fit.tracks[0]]
                        for i, a in enumerate(fit.tracks):
                            w.writerow([int(self.frames[col]), f"{self.times[col]:.6g}", a, self.name_of(a), j,
                                        f"{1.0 / fit.mu[i]:.6g}", f"{fit.mu[i]:.6g}", f"{fit.amp[i]:.6g}",
                                        f"{fit.fwhm[i]:.6g}", f"{fit.area[i]:.6g}", f"{fit.a:.6g}", f"{fit.b:.6g}",
                                        f"{fit.qc:.6g}",
                                        int(fit.ok if fits.lines[j] is None else fits.lines[j][2]), f"{fit.q_lo:.6g}", f"{fit.q_hi:.6g}",
                                        int(fit.ok), int(a in fits.widths),
                                        int(j in fits.tied)])
        except OSError:
            pass

    # ---------------------------------------------------------------- at one time

    def column_at(self, t):
        """Index of the kept frame at time t, or None (excluded, or outside)."""
        return self._column.get(int(np.floor(t / self.dt)))

    def column(self, col):
        own = self.view.backgrounds[:, col]
        subtracted = own if self.shared is None else self.shared
        per_column_hull = self.shared is None and self.params["bg_method"] != "fit"
        flat, sigma = profile_noise(self.view.grouped[:, col], self.params,
                                    None if per_column_hull else subtracted)
        return Column(self.view.profiles[:, col], subtracted, flat, sigma)

    def peaks_at(self, col, flat, tracks, q_range):
        """The Peaks of ``tracks`` in that frame whose q is in range."""
        out = []
        for a, name in tracks:
            r = self.r[self.k, a, col]
            if np.isfinite(r) and q_range[0] <= r * self.inv <= q_range[1]:
                out.append(Peak(float(np.interp(r, self.pos, flat)), r * self.inv, name,
                                float(self.height[self.k, a, col])))
        return out

    # ---------------------------------------------------------------- tracks

    def tracks(self, q_range, wanted=None, unmatched=True):
        """[(track, name)] with the median q in range and the name matching the pattern ``wanted``."""
        names = {**self.labels, **(self.unmatched if unmatched else {})}
        out = []
        for a, name in sorted(names.items()):
            r = self.r[self.k, a]
            if (wanted and not wanted.match(name)) or not np.isfinite(r).any():
                continue
            if q_range[0] <= np.nanmedian(r) * self.inv <= q_range[1]:
                out.append((a, name))
        return out

    @property
    def threshold(self):
        """Acceptance SNR of multiscale at the current scale."""
        return multiscale.accept_snr(self.params, self.k, len(self.scales))

    @property
    def background_mode(self):
        p = self.params
        return f"{'fit, ' + p['bg_comp2'] if p['bg_method'] == 'fit' else 'hull'}, {p['background']}"


def load_recording(label, npy, ddf_path, track_dir, color):
    """From the kymograph, the .ddf ("" if none) and the tracker's output folder."""
    run = cache.read_json(os.path.join(track_dir, "run.json"))
    detector = run.get("detector", "multiscale")
    with open(os.path.join(track_dir, "labels.csv")) as f:
        labels = {int(r["anchor"]): r["label"] for r in csv.DictReader(f)}
    with np.load(os.path.join(track_dir, f"{detector}.npz")) as data:
        scales, frames, r, height = (data[k] for k in ("scales", "frames", "r", "height"))
    kymo, pos, meta = load_kymograph(npy)
    # the settings the tracking used; those it did not record: the current ones (not the code defaults)
    params = dict({k: v for k, v in load_params().items() if k in multiscale.DEFAULTS},
                  **{k: run[k] for k in multiscale.TRACK_KEYS if k in run})
    keep = (pos >= params["rmin"]) & (pos <= params["rmax"])

    ddf, traces = load_traces(ddf_path) if ddf_path else (None, [])
    time = column_time(meta, ddf)
    return Recording(label=label, color=color, traces=from_trigger(time.trigger, traces, [])[0], dt=time.dt,
                     inv=meta["inv_nm_per_pixel"], detector=detector, params=params, n_source=kymo.shape[1],
                     frames=frames, pos=pos[keep], base=kymo[keep][:, frames], scales=scales, r=r, height=height,
                     labels=labels, unmatched=unmatched_names(r[0], labels) if detector != "multiscale" else {},
                     npy=npy, qf=images_folder(npy, meta), track_dir=track_dir)


def images_folder(npy, meta):
    """The quadrant-folded images of a kymograph: as saved in its sidecar, or, if that folder is gone
    (data moved), the folder holding the output folder (the default output is <qf folder>/kymo)."""
    source = meta.get("source", "")
    return source if os.path.isdir(source) else os.path.dirname(os.path.dirname(os.path.abspath(npy)))


def group_options(recs):
    """Groupings offered: GROUPS (as far as the longest recording goes) and the tracker's scales."""
    longest = max(len(r.frames) for r in recs)
    return sorted({g for g in GROUPS if g <= longest} | {int(s) for r in recs for s in r.scales})
