"""The viewer: force/length traces with a time slider, kymographs, tracked peaks, peak heights and backgrounds."""
import re

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QToolButton,
                               QVBoxLayout, QWidget)

from .controls import (ContrastRow, GroupingBoxes, RangeRows, SmoothingRow, TimeSliders, busy, canvas,
                       make_button, make_combo, make_edit, make_row, number)
from .plots import (GAUSS_MODES, TIME_ROOM, GaussProjection, Projection, broken, d_ticks, panel_row, smooth_series,
                    style_time_axis, time_axes, time_line, time_span)
from .normalization import find_beamlog, plan
from .params import load_params, save_params
from .recording import group_options, load_recording

COLORS = ("#2b7fff", "#e8590c", "#2f9e44", "#ae3ec9")
UNMATCHED_COLOR = "#7a3fb5"
NO_FRAME = "frame dropped\nor outside"  # shown on the projections
SMOOTH_FRAMES = 10  # default window of the plotted peak heights and background
BG_D_NM = ("3", "80")  # default d range (nm) of the background section
GAUSS_TITLE = "Gaussian peak fitting: integrated intensity, width, height"
trapezoid = getattr(np, "trapezoid", None) or np.trapz  # np.trapezoid is NumPy >= 2.0


class Viewer(QWidget):
    """Force/length overlay with a time slider; kymographs; tracked peaks (d and height) beside each
    recording's grouped projection at the slider time.  Every position axis is q = r * inv,
    labelled in d (nm), so recordings with different calibrations line up.  The background section has
    its own range and projection controls; it shares the time and the grouping."""

    def __init__(self):
        super().__init__()
        self.recs = []          # Recordings
        self.shown = []         # per recording: the [(track, name)] drawn
        self.projections = []   # per recording: its Projections of the tracks and the heights
        self.bg_projections = []  # per recording: its Projection of the background section
        self.gauss_projections = []  # per recording: its GaussProjection
        self.force_lines, self.kymo_lines, self.track_lines, self.bg_lines = [], [], [], []  # at the slider time
        self.gauss_lines = []
        self.t_cur, self.t_max, self.dt = 0.0, 1.0, 1.0
        p = load_params()  # the Normalization dialog's settings; logs: kymograph .npy -> log chosen
        self.norm = dict(logs={}, use_i0=bool(p["norm_i0"]), method=p["norm_between"], frames=p["norm_frames"])
        self.norm_error = ""  # why the between-sequence normalisation could not be applied
        self.make_controls()
        self.make_layout()
        for c in (self.track_canvas, self.gauss_canvas):
            c.mpl_connect("resize_event", self.respace_labels)
        self.hide()

    # ---------------------------------------------------------------- controls and layout

    def make_controls(self):
        self.force_canvas, self.kymo_canvas = canvas(320, constrained=False), canvas(420)
        self.track_canvas, self.height_canvas = canvas(620, constrained=False), canvas(620, constrained=False)
        self.background_canvas = canvas(520, constrained=False)
        self.gauss_canvas = canvas(620, constrained=False)
        self.gauss_mode = make_combo(list(GAUSS_MODES))
        self.gauss_mode.setToolTip("What the time panel shows; the projections show the fits and mark it")
        self.gauss_mode.currentTextChanged.connect(lambda _: self.set_gauss_ylim(None))  # other units
        self.gauss_ylim = None  # (lo, hi) of the time panel's y axis typed in; None: fitted
        self.gauss_yscale = make_combo(["auto", "log", "linear"])
        self.gauss_yscale.setToolTip("auto: log for integrated intensity and height, linear for width")
        self.gauss_yscale.currentTextChanged.connect(lambda _: self.set_gauss_ylim(None))
        self.gauss_ylo, self.gauss_yhi = (make_edit(text, self.apply_gauss_ylim) for text in ("y from", "y to"))
        self.peaks_edits, self.unmatched_boxes = [], []  # linked copies: the one above the kymographs first
        self.peaks_edit = self.new_peaks_edit()
        self.scales = GroupingBoxes("Frames averaged (sliding mean) in the kymographs, projections and background. "
                                    "U-Net and max-flow tracks and heights stay per frame.")
        self.scales.changed.connect(self.regroup)
        self.scales.changed.connect(lambda: save_params({"grouping": self.grouping()}))  # kept for the next run
        self.scale_box = self.scales.new_box()  # the one above the kymographs; each section has a copy
        self.unmatched_box = self.new_unmatched_box()

        self.time, self.contrast = TimeSliders(self.slider_span), ContrastRow()
        self.range, self.bg_range = RangeRows(), RangeRows(BG_D_NM)
        self.height_smooth = SmoothingRow("Smooth peak heights",
                                          "tracks.csv and the projection labels keep the measured heights",
                                          SMOOTH_FRAMES)
        self.background_smooth = SmoothingRow("Smooth background", "the subtracted background stays the same",
                                              SMOOTH_FRAMES)
        self.gauss_smooth = SmoothingRow("Smooth fitted values",
                                         "gaussian_fits_s*.csv and the projection labels keep the fitted values",
                                         SMOOTH_FRAMES)
        self.gauss_smooth.changed.connect(self.redraw_gauss)
        self.time.moved.connect(lambda frame: self.set_time((frame + 0.5) * self.dt))
        self.time.stepped.connect(lambda n: self.time.move(n * self.grouping()))
        self.contrast.changed.connect(self.redraw_kymos)
        for control in (self.range, self.height_smooth):
            control.changed.connect(self.redraw_tracks)
        for control in (self.bg_range, self.background_smooth):
            control.changed.connect(self.redraw_background)

    def new_peaks_edit(self):
        """A copy of the peaks field; Enter (or leaving it) in one puts its text in all and redraws."""
        edit = QLineEdit(placeholderText="all peaks")
        edit.setToolTip("Comma-separated names or prefixes (M2 = M2, M2L, M2-H-21.2 ...; M1 is not M10; "
                        "Tn = every Tn). Capitals matter.")
        edit.editingFinished.connect(lambda: self.set_peaks(edit.text()))
        self.peaks_edits.append(edit)
        return edit

    def set_peaks(self, text):
        for e in self.peaks_edits:
            e.setText(text)
        self.redraw_tracks()

    def new_unmatched_box(self):
        """A copy of the unmatched-tracks box; toggling one toggles all."""
        box = QCheckBox("Show unmatched tracks", checked=True)
        box.setToolTip("U-Net and max-flow tracks that match no expected peak, named X1, X2, ... from the "
                       "centre out in each recording (dashed)")
        box.toggled.connect(self.set_unmatched)
        self.unmatched_boxes.append(box)
        return box

    def set_unmatched(self, checked):
        for box in self.unmatched_boxes:
            with QSignalBlocker(box):
                box.setChecked(checked)
        self.redraw_tracks()

    def section_controls(self, row):
        """Peaks, unmatched tracks and grouping scale, at the right of a section's top row."""
        edit = self.new_peaks_edit()
        edit.setFixedWidth(220)
        for w in (QLabel("   Peaks"), edit, QLabel(" "), self.new_unmatched_box(), QLabel("   Grouping scale"),
                  self.scales.new_box()):
            row.addWidget(w)
        return row

    @staticmethod
    def add_section(layout, title, divider=True, collapsed=False):
        """A section's start: a line (not above the first) and its title, which folds the section away
        when clicked.  Returns the layout the section's contents go in."""
        if divider:
            layout.addSpacing(12)
            layout.addWidget(QFrame(frameShape=QFrame.HLine, frameShadow=QFrame.Sunken))
        header = QToolButton(text=title, checkable=True, checked=not collapsed)
        header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        header.setStyleSheet("QToolButton { font-weight: bold; font-size: 13pt; border: none }")
        header.setToolTip("Click to show or hide this section")
        body = QWidget(visible=not collapsed)
        inner = QVBoxLayout(body)
        inner.setContentsMargins(0, 0, 0, 0)

        def toggle(shown):
            header.setArrowType(Qt.DownArrow if shown else Qt.RightArrow)
            body.setVisible(shown)

        toggle(not collapsed)
        header.toggled.connect(toggle)
        layout.addWidget(header)
        layout.addWidget(body)
        return inner

    def make_layout(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        controls = QHBoxLayout()
        for label, w in (("Peaks", self.peaks_edit), ("Grouping scale", self.scale_box)):
            controls.addWidget(QLabel(label))
            controls.addWidget(w)
        controls.addWidget(self.unmatched_box)

        section = self.add_section(layout, "Force, length traces", divider=False)
        section.addWidget(self.force_canvas)
        section.addWidget(self.time.new_row())
        section = self.add_section(layout, "Kymographs")
        section.addLayout(controls)
        section.addWidget(self.kymo_canvas)
        kymo_row = QHBoxLayout()  # intensity cutoffs, then the d range on the right
        kymo_row.addLayout(self.contrast.row)
        kymo_row.addLayout(self.range.new_row(projection=False))
        section.addLayout(kymo_row)
        section.addWidget(self.time.new_row())
        for title, c, top, collapsed in (("Identified tracks", self.track_canvas, make_row(None), False),
                                         ("Peak heights", self.height_canvas, self.height_smooth.row, True)):
            section = self.add_section(layout, title, collapsed=collapsed)
            section.addLayout(self.section_controls(top))
            section.addWidget(c)
            section.addWidget(self.time.new_row())
            section.addLayout(self.range.new_row(projection=True))
        self.add_gauss_section(layout)
        self.add_background_section(layout)

    def add_gauss_section(self, layout):
        """Its range is the tracks' and heights'."""
        layout = self.add_section(layout, GAUSS_TITLE)
        top = self.gauss_smooth.row
        top.insertWidget(0, self.gauss_mode)
        top.insertWidget(0, QLabel("Show"))
        layout.addLayout(self.section_controls(top))
        layout.addWidget(self.gauss_canvas)
        layout.addWidget(self.time.new_row())
        layout.addLayout(self.range.new_row(projection=True))
        layout.addLayout(make_row("Time panel y", self.gauss_yscale, "from", self.gauss_ylo, "to", self.gauss_yhi,
                                  make_button("Apply", self.apply_gauss_ylim),
                                  make_button("Auto", lambda: self.set_gauss_ylim(None)), None))

    def apply_gauss_ylim(self):
        """The typed y range of the Gaussian time panel, or fitted if it is unusable on its scale."""
        a, b = number(self.gauss_ylo), number(self.gauss_yhi)
        usable = a is not None and b is not None and a < b and (a > 0 or not self.gauss_log())
        self.set_gauss_ylim((a, b) if usable else None)

    def set_gauss_ylim(self, lim):
        self.gauss_ylim = lim
        self.redraw_gauss()

    def gauss_log(self):
        scale = self.gauss_yscale.currentText()
        return GAUSS_MODES[self.gauss_mode.currentText()][3] if scale == "auto" else scale == "log"

    def add_background_section(self, layout):
        """Its range, at the top, is not linked to the others."""
        layout = self.add_section(layout, "Background intensity", collapsed=True)
        layout.addLayout(self.bg_range.new_row(projection=True))
        self.background_smooth.row.addWidget(QLabel("Grouping scale"))
        self.background_smooth.row.addWidget(self.scales.new_box())
        layout.addLayout(self.background_smooth.row)
        layout.addWidget(self.background_canvas)
        layout.addWidget(self.time.new_row())

    # ---------------------------------------------------------------- recordings

    def load(self, results):
        """``results``: (label, kymograph .npy, .ddf or "", tracking folder) of each recording."""
        self.recs = [load_recording(*result, color) for result, color in zip(results, COLORS)]
        self.t_cur = 0.0
        self.renormalize()
        self.refresh(keep_grouping=False)

    def remove(self, i):
        """Drop recording ``i``, keeping the time and grouping scale; the others are not reloaded
        (but renormalised: the between-sequence scales depend on which recordings there are)."""
        del self.recs[i]
        self.renormalize()
        self.refresh(keep_grouping=True)

    # ---------------------------------------------------------------- normalisation

    def renormalize(self):
        """Apply the normalisation settings to the recordings (logs not chosen: found next to the images)."""
        if not self.recs:
            return
        s = self.norm
        if not s["use_i0"] and s["method"] == "none":
            result = None
        else:
            logs = [s["logs"].get(r.npy) or find_beamlog(r.qf) for r in self.recs]
            result = plan(self.recs, logs, s["use_i0"], s["method"], s["frames"], load_params())
        self.apply_plan(result)

    def set_normalization(self, settings, result):
        """From the Normalization dialog: its settings and the plan it computed; redraws."""
        self.norm = dict(settings, logs={**self.norm["logs"], **settings["logs"]})
        self.apply_plan(result)
        if self.recs:
            self.refresh(keep_grouping=True)

    def apply_plan(self, result):
        self.norm_error = result.between if result is not None and isinstance(result.between, str) else ""
        for i, r in enumerate(self.recs):
            r.normalize(np.ones(len(r.frames)) if result is None else result.factors[i])
            r.norm_note = "" if result is None else self.norm_note(result, i)
            r.beam = None if result is None else result.within[i].beam

    def norm_note(self, result, i):
        """Short description of what was applied to recording i, for the kymograph title."""
        parts = []
        if self.norm["use_i0"] and result.within[i].i0 is not None:
            parts.append("÷ I0")
        if not isinstance(result.between, (str, type(None))):
            parts.append(f"× {result.between.scales[i]:.3f}")
        return f", {' '.join(parts)}" if parts else ""

    def refresh(self, keep_grouping):
        """Fit the sliders and grouping scales to the recordings and redraw.  No recordings: hide."""
        if not self.recs:
            self.hide()
            return
        self.projections, self.bg_projections, self.gauss_projections = [], [], []  # the old ones, until the redraw
        for box in self.unmatched_boxes:
            box.setEnabled(self.any_per_frame())
        self.t_max = max(r.t_end for r in self.recs)
        self.dt = min(r.dt for r in self.recs)
        last = max(0, round(self.t_max / self.dt) - 1)
        frame = min(max(int(self.t_cur / self.dt), 0), last)
        self.time.set(frame, last, round(TIME_ROOM * self.t_max / self.dt))
        self.time.place()
        self.t_cur = (frame + 0.5) * self.dt

        self.scales.set_options([str(s) for s in group_options(self.recs)], keep_grouping,
                                str(load_params()["grouping"]))  # the grouping last chosen
        self.draw_force()
        self.show()
        self.redraw()

    def any_per_frame(self):
        """Whether a recording was tracked per frame (U-Net or max-flow) rather than by multiscale."""
        return any(r.detector != "multiscale" for r in self.recs)

    def per_frame_name(self):
        names = {"unet": "U-Net", "maxflow": "max-flow"}
        return " / ".join(sorted({names[r.detector] for r in self.recs if r.detector in names}))

    def grouping(self):
        return self.scales.value

    def slider_span(self, width):
        """(x0, x1) of the time panels in a row ``width`` wide (the canvases are as wide as the viewer)."""
        if not self.recs:
            return None
        c = self.track_canvas
        return time_span(len(self.recs), width, c.figure.dpi / c.device_pixel_ratio)

    def q_range(self, rows):
        """(q_lo, q_hi) of the range applied in ``rows`` (RangeRows), else every recording's radius from/to."""
        whole = (min(r.params["rmin"] * r.inv for r in self.recs), max(r.params["rmax"] * r.inv for r in self.recs))
        if rows.range is None:
            return whole
        a, b, unit = rows.range
        if unit == "px":
            qs = [v * r.inv for r in self.recs for v in (a, b)]
        else:
            qs = [1.0 / v for v in (a, b) if v > 0]
        return (min(qs), max(qs)) if len(qs) > 1 and min(qs) < max(qs) else whole

    def wanted_names(self):
        """Pattern of the names in the peaks field, or None (all).  A name matches if it starts with one
        of them; after a final digit no other digit may follow (M1 is not M10, but M is every M)."""
        tokens = [t.strip() for t in self.peaks_edit.text().split(",") if t.strip()]
        patterns = [re.escape(t) + (r"(?!\d)" if t[-1].isdigit() else "") for t in tokens]
        return re.compile("|".join(patterns)) if patterns else None

    # ---------------------------------------------------------------- drawing

    def regroup(self):
        """Redraw at a new grouping scale, with a window saying so (it can take a while)."""
        with busy(self, f"Recalculating at grouping scale {self.grouping()}:\n"
                        "averaging frames, refitting peaks and redrawing all plots..."):
            self.redraw()

    def redraw(self):
        """Everything, at the grouping scale."""
        for r in self.recs:
            r.group_by(self.grouping())
        self.redraw_background()
        self.redraw_tracks()

    def redraw_tracks(self):
        """The kymographs, tracks and heights."""
        if not self.recs:
            return
        self.q_shown = self.q_range(self.range)
        wanted, unmatched = self.wanted_names(), self.unmatched_box.isChecked()
        self.shown = [r.tracks(self.q_shown, wanted, unmatched) for r in self.recs]
        self.draw_kymos()
        self.draw_tracks()
        self.draw_gauss()
        self.show_fitted_x(self.range, [p for ps in self.projections for p in ps] + self.gauss_projections)
        self.set_time(self.t_cur)

    def redraw_gauss(self):
        """The Gaussian fit section only (its view or smoothing changed)."""
        if not self.recs or len(self.shown) != len(self.recs):
            return
        self.draw_gauss()
        self.set_time(self.t_cur)

    def redraw_background(self):
        """The background section."""
        if not self.recs:
            return
        self.draw_background()
        self.show_fitted_x(self.bg_range, self.bg_projections)
        self.set_time(self.t_cur)

    @staticmethod
    def show_fitted_x(rows, projections):
        """Without an x range set, show the fitted one (union over the projections)."""
        if rows.xlim is None:
            rows.show_xlim((min(p.auto[0] for p in projections), max(p.auto[1] for p in projections)))

    def redraw_kymos(self):
        if self.recs:
            self.draw_kymos()
            self.set_time(self.t_cur)

    def draw_force(self):
        """Force and length from the .ddf and, while a normalisation is applied, I0 and I1 from the
        beamline log (frame k at the middle of its exposure, from the trigger)."""
        fig = self.force_canvas.figure
        fig.clear()
        traces = [(r, tr) for r in self.recs for tr in r.traces]
        keys = [k for k in ("force", "length") if any(tr["key"] == k for _, tr in traces)]
        beams = [r for r in self.recs if r.beam is not None]
        keys += ["I0", "I1"] if beams else []
        self.force_canvas.setMinimumHeight(320 if len(keys) <= 2 else 150 * len(keys))
        self.force_lines = []
        if not keys:
            fig.text(0.5, 0.5, "no .ddf loaded", ha="center", va="center", color="grey")
            return
        axes, _ = time_axes(fig, len(self.recs), rows=len(keys), top=0.15)  # lined up with the panels below
        for ax, key in zip(axes, keys):
            if key in ("I0", "I1"):
                for r in beams:
                    y = (r.beam.i0 if key == "I0" else r.beam.i1)[:r.n_source]
                    ax.plot((np.arange(len(y)) + 0.5) * r.dt, y, lw=1.2, color=r.color, label=r.label)
                ax.set_ylabel(f"{key} ({'incident' if key == 'I0' else 'transmitted'}, counts)", fontsize=8)
            for r, tr in traces:
                if tr["key"] == key:
                    ax.plot(tr["t"], tr["y"], lw=1.2, color=r.color, label=r.label)
                    ax.set_ylabel(f"{key} ({tr['units']})", fontsize=9)
            style_time_axis(ax, self.t_max)
            self.force_lines.append(time_line(ax))
        for ax in axes[:-1]:
            ax.set_xlabel("")
        axes[0].legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))  # where the projections are below
        axes[-1].set_xlabel("time from trigger (s)", fontsize=9)

    def draw_kymos(self):
        fig = self.kymo_canvas.figure
        fig.clear()
        axes = fig.subplots(1, len(self.recs), sharey=True, squeeze=False)[0]
        for ax, r, shown in zip(axes, self.recs, self.shown):
            self.draw_kymo(fig, ax, r, shown)
        self.kymo_lines = [time_line(ax) for ax in axes]
        d_ticks(axes[0], *self.q_shown)
        axes[0].set_ylabel("d (nm)   [right: px]")

    def draw_kymo(self, fig, ax, r, shown):
        counts = self.contrast.counts
        raw = np.clip(r.view.grouped, 0, None)
        disp = np.full((len(r.pos), r.n_source), np.nan)  # dropped frames stay blank
        disp[:, r.frames] = raw if counts else np.log1p(raw)
        inside = (r.q >= self.q_shown[0]) & (r.q <= self.q_shown[1])
        lo, hi = self.contrast.limits(np.nanpercentile(disp[inside] if inside.any() else disp, (1.0, 99.5)))
        im = ax.imshow(disp, origin="lower", aspect="auto", cmap="gray_r", vmin=lo, vmax=hi,
                       interpolation="nearest", extent=(0.0, r.t_end, r.q[0], r.q[-1]))
        for a, _ in shown:  # the tracks, faint so the kymograph stays readable
            unmatched = a in r.unmatched
            self.plot_track(ax, r, r.r[r.k, a], r.r[r.k, a] * r.inv, lw=0.8, alpha=0.45,
                            color=UNMATCHED_COLOR if unmatched else r.color, ls="--" if unmatched else "-")
        bar = fig.colorbar(im, ax=ax, pad=0.13, fraction=0.05)  # own scale, clear of the px axis
        bar.set_label("I (counts)" if counts else "log(1+I)", fontsize=8)
        bar.ax.tick_params(labelsize=7)
        ax.set_title(f"{r.label}  (s = {r.s}{r.norm_note})", color=r.color, fontsize=9)
        ax.set_xlabel("time (s)")
        ax.set_xlim(0.0, self.t_max)
        ax.set_ylim(*self.q_shown)
        ax.secondary_yaxis("right", functions=(lambda q: q / r.inv, lambda px: px * r.inv)).tick_params(labelsize=7)

    @staticmethod
    def plot_track(ax, r, rr, y, **style):
        """y where the track rr is detected, broken at excluded frames."""
        ok = np.isfinite(rr)
        ax.plot(*broken(r.frames[ok], r.times[ok], y[ok]), **style)

    def make_projections(self, axes, what, rows, q_range, values):
        """One projection per recording with the x settings of ``rows``; x is fitted to ``values(r)``
        in the q range."""
        return [Projection(ax, r, what, values(r)[(r.q >= q_range[0]) & (r.q <= q_range[1])], rows.log, rows.xlim)
                for r, ax in zip(self.recs, axes)]

    def draw_tracks(self):
        """Tracks (q, labelled in d) and, equally sized below, their heights; each beside one grouped
        projection per recording (background removed as the tracker did, q up), the detected peaks
        marked with their d above and their height below; dotted: the acceptance threshold."""
        n, per_frame = len(self.recs), self.any_per_frame()
        ax_t, right_t = panel_row(self.track_canvas.figure, n, self.q_shown, share_q=True)
        ax_h, right_h = panel_row(self.height_canvas.figure, n, self.q_shown, share_q=False)
        heights = np.concatenate([np.empty(0)] + [self.draw_track(ax_t, ax_h, r, a, name)
                                                  for r, shown in zip(self.recs, self.shown) for a, name in shown])
        self.projections = list(zip(*(
            self.make_projections(axes, what, self.range, self.q_shown, lambda r: r.view.flats)
            for axes, what in ((right_t, "d"), (right_h, "height")))))
        last = right_t[-1]  # the d labels again, right of the last projection
        last.tick_params(axis="y", right=True, labelright=True, labelsize=7)
        last.yaxis.set_label_position("right")
        last.set_ylabel("d (nm)", fontsize=8)
        for pr in [] if per_frame else self.projections[0]:
            pr.ax.legend([pr.extra], ["noise × SNR threshold"], fontsize=6, loc="lower right", frameon=False)

        ax_t.set_ylim(*self.q_shown)
        d_ticks(ax_t, *self.q_shown)
        ax_t.set_ylabel("d (nm)", fontsize=9)
        ax_h.set_yscale("log")
        if heights.size:
            ax_h.set_ylim(heights.min() / 2.0, heights.max() * 2.0)
        ax_h.set_ylabel("peak height above baseline", fontsize=9)
        at = f"at grouping scale {self.grouping()}"
        method = f". Method used: {self.per_frame_name()}"
        ax_t.set_title(f"Detected tracks (per frame){method}" if per_frame else f"tracked peaks {at}", fontsize=9)
        ax_h.set_title((f"Peak heights (per frame){method}" if per_frame else f"peak heights {at}") + self.height_smooth.note,
                       fontsize=9)
        for ax in (ax_t, ax_h):
            style_time_axis(ax, self.t_max)
            if not any(self.shown):
                ax.text(0.5, 0.5, "no tracks to show in range", transform=ax.transAxes, ha="center", color="grey")
        self.track_lines = [time_line(ax) for ax in (ax_t, ax_h)]

    def draw_track(self, ax_t, ax_h, r, a, name):
        """One track's position and height, named at both ends; returns the plotted heights."""
        rr = r.r[r.k, a]
        h = smooth_series(r.height[r.k, a], r.frames, self.height_smooth.window)
        h = np.where(np.isfinite(rr) & (h > 0), h, np.nan)
        for ax, y in ((ax_t, rr * r.inv), (ax_h, h)):
            self.plot_named(ax, r, a, name, rr, y)
        return h[np.isfinite(h)]

    def plot_named(self, ax, r, a, name, rr, y):
        """Track a's values y (where rr is detected), named at both ends."""
        self.plot_track(ax, r, rr, y, lw=1.3, color=r.color, ls="--" if a in r.unmatched else "-")
        seen = np.flatnonzero(np.isfinite(y))
        for i, text, side in ((seen[0], f"{name} ", "right"), (seen[-1], f" {name}", "left")) if len(seen) else ():
            ax.text(r.times[i], y[i], text, ha=side, va="center", fontsize=7, color=r.color, clip_on=True)

    def fit_all(self):
        """Fit the recordings not yet fitted at this grouping (seconds each), with a busy cursor."""
        todo = [r for r in self.recs if not r.has_gauss()]
        if not todo:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for r in todo:
                r.gauss
        finally:
            QApplication.restoreOverrideCursor()

    def draw_gauss(self):
        """The chosen fitted quantity of the shown tracks over time beside each recording's
        background-subtracted profile at the slider time with its fits."""
        self.fit_all()
        mode = self.gauss_mode.currentText()
        key, label, _, _ = GAUSS_MODES[mode]
        log = self.gauss_log()
        ax_g, right = panel_row(self.gauss_canvas.figure, len(self.recs), self.q_shown, share_q=False)
        values = []
        for r, shown in zip(self.recs, self.shown):
            series = getattr(r.gauss, key)
            for a, name in shown:
                v = smooth_series(series[a], r.frames, self.gauss_smooth.window)
                v = np.where(np.isfinite(v) & (v > 0), v, np.nan)
                self.plot_named(ax_g, r, a, name, series[a], v)
                values.append(v[np.isfinite(v)])
        values = np.concatenate([np.empty(0)] + values)
        inside = [(r.q >= self.q_shown[0]) & (r.q <= self.q_shown[1]) for r in self.recs]
        self.gauss_projections = [GaussProjection(ax, r, (r.view.profiles - r.gauss_hull())[band],
                                                  self.range.log, self.range.xlim)
                                  for r, ax, band in zip(self.recs, right, inside)]
        pr, st = self.gauss_projections[0], self.recs[0].gauss_settings()
        line = ("flat background at 0" if st.bg_zero else "flat background\n(fitted per frame)" if st.line_per_frame
                else "fixed flat background\n(resting frames)")
        pr.ax.legend([pr.extra], [line], fontsize=6, loc="lower right", frameon=False)
        if log:
            ax_g.set_yscale("log")
        if self.gauss_ylim is not None:
            ax_g.set_ylim(*self.gauss_ylim)
        elif values.size:
            lo, hi = np.percentile(values, (1.0, 100.0))  # a near-zero fit would squash a log axis
            ax_g.set_ylim(*((lo / 2.0, hi * 2.0) if log else (0.0, hi * 1.15)))
        for edit, v in zip((self.gauss_ylo, self.gauss_yhi), ax_g.get_ylim()):  # show the range in use
            edit.setText(f"{v:.4g}")
        ax_g.set_ylabel(label, fontsize=9)
        uses_rest = not st.hull_per_frame or not (st.line_per_frame or st.bg_zero)
        notes = "; ".join(f"{r.label}: {r.gauss.rest.note}" for r in self.recs if uses_rest and r.gauss.rest.note)
        ax_g.set_title(f"Gaussian fits at grouping scale {self.grouping()}: {mode.lower()}{self.gauss_smooth.note}\n"
                       f"{st.describe(st.rest_frames)}" + (f" ({notes})" if notes else ""),
                       fontsize=9)
        style_time_axis(ax_g, self.t_max)
        if not any(self.shown):
            ax_g.text(0.5, 0.5, "no tracks to show in range", transform=ax_g.transAxes, ha="center", color="grey")
        self.gauss_lines = [time_line(ax_g)]

    def draw_background(self):
        """The background over time (integrated over the section's range, from each grouped profile's
        own hull or fit) beside each recording's grouped profile at the slider time with the
        background the tracker subtracted from it (dashed)."""
        q_lo, q_hi = q_range = self.q_range(self.bg_range)
        ax_b, right = panel_row(self.background_canvas.figure, len(self.recs), q_range, share_q=False)
        for r in self.recs:
            band = (r.q >= q_lo) & (r.q <= q_hi)  # area under the background
            area = trapezoid(r.view.backgrounds[band], r.q[band], axis=0)
            area = smooth_series(area, r.frames, self.background_smooth.window)
            ax_b.plot(*broken(r.frames, r.times, area), lw=1.3, color=r.color, label=r.label)
            if r.shared is not None:
                ax_b.axhline(trapezoid(r.shared[band], r.q[band]), color=r.color, ls="--", lw=1,
                             label=f"{r.label}: averaged profile's (subtracted)")
        self.bg_projections = self.make_projections(right, "bg", self.bg_range, q_range, lambda r: r.view.profiles)
        pr = self.bg_projections[0]
        pr.ax.legend([pr.extra], ["subtracted background"], fontsize=6, loc="lower right", frameon=False)
        modes = ", ".join(sorted({r.background_mode for r in self.recs}))
        note = self.background_smooth.note
        ax_b.set_ylabel(f"background area, d {1 / q_hi:.4g}–{1 / q_lo:.4g} nm (I·nm⁻¹)", fontsize=9)
        ax_b.set_title(f"background at grouping scale {self.grouping()}  (tracker subtracts: {modes})"
                       + (f" {note}" if note else ""), fontsize=9)
        style_time_axis(ax_b, self.t_max)
        ax_b.legend(fontsize=7, frameon=False)
        self.bg_lines = [time_line(ax_b)]

    # ---------------------------------------------------------------- time

    def respace_labels(self, _event):
        """The label spacing depends on the panel height; a resize can come before the first draw."""
        if self.recs and len(self.projections) == len(self.recs):
            self.set_time(self.t_cur)

    def set_time(self, t):
        if not self.recs:
            return
        self.t_cur = t
        for line in self.force_lines + self.kymo_lines + self.track_lines + self.bg_lines + self.gauss_lines:
            line.set_xdata([t, t])
        for r, shown, projections in zip(self.recs, self.shown, self.projections):
            self.show_projections(r, shown, projections, r.column_at(t))
        for r, pr in zip(self.recs, self.bg_projections):
            self.show_background(r, pr, r.column_at(t))
        for r, shown, pr in zip(self.recs, self.shown, self.gauss_projections):
            self.show_gauss(r, dict(shown), pr, r.column_at(t))
        self.time.set_text(f"{t:.4f} s")
        for c in (self.force_canvas, self.kymo_canvas, self.track_canvas, self.height_canvas,
                  self.gauss_canvas, self.background_canvas):
            c.draw_idle()

    def show_projections(self, r, shown, projections, col):
        if col is None:
            for pr in projections:
                pr.clear(NO_FRAME)
            return
        c = r.column(col)
        peaks = r.peaks_at(col, c.flat, shown, self.q_shown)
        threshold = r.threshold * c.sigma if r.detector == "multiscale" else None  # the multiscale acceptance SNR
        for pr in projections:
            pr.show(r.q, c.flat, threshold, peaks)

    def show_gauss(self, r, names, pr, col):
        if col is None:
            pr.clear(NO_FRAME)
            return
        pr.show_fits(r.q, r.gauss_column(col)[0], r.gauss.clusters[col], self.gauss_mode.currentText(), names,
                     self.q_shown)

    @staticmethod
    def show_background(r, pr, col):
        if col is None:
            pr.clear(NO_FRAME)
            return
        c = r.column(col)
        pr.show(r.q, c.profile, c.background)
