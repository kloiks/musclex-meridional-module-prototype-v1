"""Plotting helpers of the viewer (matplotlib only, no Qt)."""
import warnings

import numpy as np
from matplotlib.ticker import MaxNLocator, NullFormatter
from mpl_toolkits.axes_grid1 import Divider, Size

from .gaussfit import curves
from .recording import Peak

TIME_COLOR = "#d93025"
LABEL_PT = 7  # font size of the peak labels on the projections
# Columns of every figure with a time panel (inches; the time panel and the projections share the rest
# 3.2 : 1 : 1 ...), the same in all of them so their time axes, and the time sliders, line up.
LEFT, GAP, PROJ_GAP, RIGHT = 1.0, 0.6, 0.12, 0.7  # RIGHT: room for the d labels right of the tracks' projections
TIME_WEIGHT = 3.2
BOTTOM, TOP = 0.5, 0.5  # room for the time axis labels and the projections' two-line titles
TIME_ROOM = 0.12        # the time axes reach this fraction of the duration beyond both ends (for labels)
NM_TICKS = (200, 100, 70, 50, 40, 30, 25, 20, 15, 14.5, 12, 10, 8, 7, 6,
            5.9, 5.1, 5, 4, 3.5, 3, 2.7, 2.5, 2, 1.5, 1)


def d_ticks(ax, q_lo, q_hi, min_gap=0.05):
    """Ticks on a vertical q (nm^-1) axis labelled with d = 1/q in nm, thinned so labels do not overlap."""
    d_lo, d_hi = 1.0 / q_hi, 1.0 / q_lo
    cands = sorted({d for d in NM_TICKS} | {float(d) for d in MaxNLocator(6).tick_values(d_lo, d_hi)},
                   reverse=True)  # descending d = ascending q
    ticks, gap = [], min_gap * (q_hi - q_lo)
    for d in cands:
        if d > 0 and q_lo <= 1.0 / d <= q_hi and (not ticks or 1.0 / d - ticks[-1] >= gap):
            ticks.append(1.0 / d)
    ax.set_yticks(ticks, [f"{1.0 / q:.4g}" for q in ticks])


def broken(frames, x, y):
    """Insert NaNs where the frames jump, so a line is not drawn across a gap."""
    cut = np.flatnonzero(np.diff(frames) > 1) + 1
    return np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)


def smooth_series(h, frames, window):
    """Moving mean of one value per kept frame over ``window`` frames, centred (an even window reaches
    one frame further back), NaNs (not detected) skipped and kept; never averaged across excluded frames."""
    out = h.copy()
    before = window // 2
    for seg in np.split(np.arange(len(h)), np.flatnonzero(np.diff(frames) > 1) + 1):
        y = h[seg]
        for i in np.flatnonzero(np.isfinite(y)) if window > 1 else ():
            out[seg[i]] = np.nanmean(y[max(i - before, 0):i - before + window])
    return out


def time_line(ax):
    """The line that follows the time slider."""
    return ax.axvline(0.0, color=TIME_COLOR, lw=1)


def time_xlim(t_max):
    """The x range of every time panel (and of the time sliders): the duration and some room each side."""
    room = TIME_ROOM * t_max
    return -room, t_max + room


def style_time_axis(ax, t_max):
    ax.set_xlabel("time (s)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_xlim(*time_xlim(t_max))
    ax.grid(axis="y", lw=0.6, color="#e9e9e9")


def columns(n):
    """Horizontal sizes: margin, time panel, gap, n projections, margin (time panel = index 1, projection
    i = index 3 + 2 i)."""
    sizes = [Size.Fixed(LEFT), Size.Scaled(TIME_WEIGHT), Size.Fixed(GAP)]
    for i in range(n):
        sizes += [Size.Scaled(1.0)] + ([Size.Fixed(PROJ_GAP)] if i < n - 1 else [])
    return sizes + [Size.Fixed(RIGHT)]


def time_span(n, width, ppi):
    """(x0, x1) of the time panel in a figure ``width`` wide with n projections (same unit as width;
    ``ppi``: width units per inch), as ``columns`` lays it out."""
    fixed = (LEFT + GAP + PROJ_GAP * max(n - 1, 0) + RIGHT) * ppi
    unit = max(width - fixed, 0.0) / (TIME_WEIGHT + n)
    x0 = LEFT * ppi
    return x0, x0 + TIME_WEIGHT * unit


def time_axes(fig, n, rows=1, top=TOP):
    """``rows`` time panels stacked (top first, sharing x) in the time column of ``columns(n)``; returns
    (the axes, a function placing a further axes in column i, row j counted from the bottom)."""
    vert = [Size.Fixed(BOTTOM)]
    for j in range(rows):
        vert += [Size.Scaled(1.0)] + ([Size.Fixed(0.12)] if j < rows - 1 else [])
    divider = Divider(fig, (0.0, 0.0, 1.0, 1.0), columns(n), vert + [Size.Fixed(top)], aspect=False)

    def add(nx, ny, **share):
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0), **share)
        ax.set_axes_locator(divider.new_locator(nx=nx, ny=ny))
        return ax

    axes = []
    for j in reversed(range(rows)):  # top first
        axes.append(add(1, 1 + 2 * j, **({"sharex": axes[0]} if axes else {})))
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    return axes, add


def panel_row(fig, n, q_range, share_q):
    """(left, right): a wide time panel beside n narrow vertical (q up) panels that share q, with the
    time panel too if ``share_q``."""
    with warnings.catch_warnings():  # tearing down a shared log axis warns harmlessly
        warnings.simplefilter("ignore", UserWarning)
        fig.clear()
    (left,), add = time_axes(fig, n)
    first = add(3, 1, sharey=left if share_q else None)
    right = [first] + [add(3 + 2 * i, 1, sharey=first) for i in range(1, n)]
    if not share_q:  # the left panel has no q axis: label the first projection
        first.set_ylim(*q_range)
        d_ticks(first, *q_range)
        first.set_ylabel("d (nm)", fontsize=8)
    return left, right


def spread_labels(ys, min_gap, lo=0.0, hi=1.0):
    """Label positions at least ``min_gap`` apart inside [lo, hi], in the order of ``ys`` and moved
    as little as possible (least squares); a gap that cannot fit is shrunk until the labels do."""
    ys = np.asarray(ys, float)
    n = len(ys)
    if n == 0:
        return ys
    gap = min(min_gap, (hi - lo) / max(n - 1, 1))
    order = np.argsort(ys, kind="stable")
    blocks = []  # isotonic regression of y - i * gap: overlapping labels merge into evenly spaced runs
    for z in ys[order] - gap * np.arange(n):
        blocks.append([z, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            z2, w2 = blocks.pop()
            blocks[-1] = [(blocks[-1][0] * blocks[-1][1] + z2 * w2) / (blocks[-1][1] + w2), blocks[-1][1] + w2]
    z = np.repeat([b[0] for b in blocks], [b[1] for b in blocks])
    out = np.empty(n)
    out[order] = np.clip(z, lo, max(hi - gap * (n - 1), lo)) + gap * np.arange(n)
    return out


class Projection:
    """A recording's profile at the slider time (intensity across, q up).  ``what``: "d" or "height"
    (background-subtracted, its peaks labelled with that), "bg" (with its background) or "gauss"
    (GaussProjection)."""

    def __init__(self, ax, rec, what, values, log, xlim):
        """x is log or linear, from ``xlim`` or (None) fitted to ``values``."""
        self.ax, self.what, self.notes = ax, what, []
        self.fmt = "{:.3g}"  # of the values in the peak labels (not "d")
        self.auto = self.fitted_xlim(values[np.isfinite(values)].ravel(), log)
        if log:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())  # minor labels crowd a narrow panel
        lo, hi = xlim or self.auto
        self.floor = lo if log else None  # log: clip to the left edge
        ax.set_xlim(lo, hi)
        ax.set_title(f"{rec.label}\n(s = {rec.s})", color=rec.color, fontsize=8)
        ax.set_xlabel("I" if what == "bg" else "I − baseline", fontsize=8)
        ax.tick_params(labelsize=7, labelleft=ax.get_ylabel() != "")
        self.line = ax.plot([], [], lw=1, color=rec.color)[0]
        self.extra = ax.plot([], [], lw=1, color="grey", ls="--" if what == "bg" else ":")[0]
        self.marks = ax.scatter([], [], s=28, color=rec.color, edgecolors="black", linewidths=0.6, zorder=5)
        self.message = ax.text(0.5, 0.5, "", transform=ax.transAxes, ha="center", color="grey", fontsize=9)

    def fitted_xlim(self, values, log):
        bg = self.what == "bg"
        top = float(np.percentile(values, 99.9)) if values.size else 1.0  # ignore the odd hot pixel
        if not log:
            low = min(0.0, float(np.percentile(values, 0.1))) if values.size else 0.0
            return low, max(top, 1e-9) * (1.05 if bg else 1.5)  # room for the peak labels
        positive = values[values > 0]
        floor = float(np.percentile(positive, 1)) * (0.8 if bg else 1.0) if positive.size else 1e-3
        return floor, max(top * (1.5 if bg else 8.0), floor * 10)

    def clip(self, x):
        return x if self.floor is None else np.clip(x, self.floor, None)

    def clear(self, message=""):
        for note in self.notes:
            note.remove()
        self.notes = []
        for line in (self.line, self.extra):
            line.set_data([], [])
        self.marks.set_offsets(np.empty((0, 2)))
        self.message.set_text(message)

    def show(self, q, x, extra=None, peaks=()):
        """The profile x(q), a second line (the threshold or the background) and the labelled peaks."""
        self.clear()
        self.line.set_data(self.clip(x), q)
        if extra is not None:
            self.extra.set_data(self.clip(extra), q)
        peaks = [p._replace(x=self.clip(p.x)) for p in peaks]
        self.marks.set_offsets(np.array([(p.x, p.q) for p in peaks]).reshape(-1, 2))
        self.label_peaks(peaks)

    def label_peaks(self, peaks):
        """Label every peak in view; a label pushed away from its dot by its neighbours gets a leader
        line back to it."""
        ax = self.ax
        (x_lo, x_hi), (y_lo, y_hi) = sorted(ax.get_xlim()), ax.get_ylim()
        peaks = [p for p in peaks if x_lo <= p.x <= x_hi and y_lo <= p.q <= y_hi]
        point = ax.figure.dpi / 72 / max(ax.bbox.width, 1.0)  # one point, in axes widths
        line = min(LABEL_PT * 1.25 * ax.figure.dpi / 72 / max(ax.bbox.height, 1.0), 0.5)  # in axes heights
        to_axes = ax.transScale + ax.transLimits
        home = to_axes.transform([(p.x, p.q) for p in peaks]).reshape(-1, 2)  # dots in axes fractions (log x too)
        rows = spread_labels(home[:, 1], line, line / 2, 1 - line / 2)
        for p, (x0, y0), y1 in zip(peaks, home, rows):
            clear = home[np.abs(home[:, 1] - y1) < line, 0].max(initial=x0)  # start right of any dot in this row
            moved = abs(y1 - y0) > 0.25 * line or clear > x0
            value = f"{1.0 / p.q:.2f}" if self.what == "d" else self.fmt.format(p.height)
            text = f"{p.name} {value}"
            leader = dict(arrowstyle="-", lw=0.5, color="grey", relpos=(0, 0.5), shrinkA=1, shrinkB=2)
            self.notes.append(ax.annotate(
                text, (p.x, p.q), xytext=(max(clear, x0) + (14 if moved else 5) * point, y1),
                textcoords="axes fraction", va="center", fontsize=LABEL_PT, arrowprops=leader if moved else None))


GAUSS_MODES = {  # dropdown text -> (GaussFits field, left axis label, label format, log y)
    "Integrated intensity": ("area", "integrated intensity (I·nm⁻¹)", "{:.3g}", True),
    "Width (FWHM)": ("fwhm", "FWHM (nm⁻¹)", "{:.2e}", False),
    "Height": ("height", "height above the fixed flat background", "{:.3g}", True),
}
FIT_COLOR = "#222222"


class GaussProjection(Projection):
    """The profile at the slider time minus the background curve (resting or its own), with the Gaussian
    fits: each cluster's flat background (dashed; fixed from the resting frames, at 0 or per frame), the sum of its Gaussians (dark), each Gaussian (faint) and, for the
    shown peaks, the quantity measured: the height (horizontal line), the FWHM (vertical line at half
    height) or the area (filled)."""

    def __init__(self, ax, rec, values, log, xlim):
        super().__init__(ax, rec, "gauss", values, log, xlim)
        self.color, self.artists = rec.color, []
        self.extra.set_linestyle("--")  # unused; stands for the flat backgrounds in the legend

    def clear(self, message=""):
        for a in self.artists:
            a.remove()
        self.artists = []
        super().clear(message)

    def show_fits(self, q, flat, clusters, mode, names, q_range):
        """``clusters``: the ClusterFits of this frame; ``names``: {track: name} of the shown peaks;
        ``mode``: a GAUSS_MODES key."""
        self.clear()
        self.line.set_data(self.clip(flat), q)
        key, _, fmt, _ = GAUSS_MODES[mode]
        ax, peaks = self.ax, []
        for fit in clusters:
            qq, line, comps, total = curves(fit, q)
            if line is None:
                continue
            self.artists += ax.plot(self.clip(line), qq, color="grey", ls="--", lw=0.9)
            self.artists += ax.plot(self.clip(total), qq, color=FIT_COLOR, lw=0.9)
            for i, (a, comp) in enumerate(zip(fit.tracks, comps)):
                if len(comps) > 1:
                    self.artists += ax.plot(self.clip(comp), qq, color=FIT_COLOR, lw=0.6, alpha=0.35)
                if a not in names or not q_range[0] <= fit.mu[i] <= q_range[1]:
                    continue
                mu, amp, half = fit.mu[i], fit.amp[i], fit.fwhm[i] / 2.0
                base = float(fit.line(mu))
                self.highlight(key, qq, line, comp, mu, base, amp, half)
                value = {"area": fit.area, "fwhm": fit.fwhm, "height": fit.amp}[key][i]
                peaks.append(Peak(float(self.clip(base + amp)), float(mu), names[a], float(value)))
        self.marks.set_offsets(np.array([(p.x, p.q) for p in peaks]).reshape(-1, 2))
        self.fmt = fmt
        self.label_peaks(peaks)

    def highlight(self, key, qq, line, comp, mu, base, amp, half):
        ax, style = self.ax, dict(color=self.color, lw=1.6, solid_capstyle="butt")
        if key == "height":
            self.artists += ax.plot(self.clip(np.array([base, base + amp])), [mu, mu], **style)
        elif key == "fwhm":
            x = float(self.clip(base + amp / 2.0))
            self.artists += ax.plot([x, x], [mu - half, mu + half], **style)
        else:
            self.artists.append(ax.fill_betweenx(qq, self.clip(line), self.clip(comp), color=self.color,
                                                 alpha=0.25, lw=0))
