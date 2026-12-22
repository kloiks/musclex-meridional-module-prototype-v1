"""The dialogs: expected peaks, parameters, background, calibration and normalization."""
import csv
import json
import os

import numpy as np
from PIL import Image
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QRadioButton, QScrollArea, QSpinBox, QTableWidget,
                               QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from . import cache
from .calibrate_m3 import METHODS as M3_METHODS, chosen_frames, from_m3, gaussian, m3_fit, m3_key, mean_profile
from .calibrate_ring import (D_AGBE_NM, calibrant_calibration, find_musclex_cache, fit_auto, fit_points,
                              from_ring, load_image, radius_of, source_key)
from .controls import canvas
from .frames import blank_frames, format_frames, load_excluded, parse_frames, save_excluded
from .kymograph import cached_kymograph, find_frames
from .normalization import BETWEEN, find_beamlog, plan
from .params import DEFAULTS, PEAKS_CSV, load_params, save_params

CALIBRATION_FROM = ("m3", "calibrant")  # the M3 position in frame 1, or a calibrant ring (calibrate_ring.py)
BG_FROM = ("resting", "per frame")  # Gaussian fits: background fixed from the resting frames or fitted to each
# (group, [(key, label, choices or None)]); the widget type follows the default's type
PARAM_GROUPS = [
    ("Kymograph", [("width", "Meridional strip width (px)", None)]),
    ("Calibration (px → nm⁻¹)", [("calibration", "Calibrate from", CALIBRATION_FROM),
                                ("m3_rmin", "M3 search from radius (px)", None),
                                ("d_m3", "M3 spacing (nm)", None),
                                ("m3_frames", "M3: frames averaged (resting)", None),
                                ("m3_method", "M3 position from", M3_METHODS),
                                ("m3_window", "M3: centroid / Gaussian window ± (px)", None),
                                ("calibrant_file", "Calibrant image or calibration.info (empty: find "
                                                   "settings/calibration.info)", None),
                                ("d_calibrant", "Calibrant ring spacing (nm)", None)]),
    ("Blank frames (automatic detection)", [("dark_fraction", "Blank if column sum < fraction of median", None),
                                            ("drop_pad", "Extra frames excluded either side", None)]),
    ("U-Net detection", [("unet_threshold", "Score threshold (0-1)", None),
                         ("unet_gate", "Max step between linked peaks (px)", None),
                         ("unet_memory", "Missing frames a track may bridge", None),
                         ("unet_min_length", "Min detected frames of a track", None)]),
    # hidden for now with its option in kymo_gui.DETECTORS
    # ("Max-flow detection (guided by multiscale anchors)", [
    #     ("maxflow_min_snr", "Detection SNR in single frames", None),
    #     ("maxflow_smooth", "Profile smoothing (px)", None),
    #     ("maxflow_guide_max_res", "Guide anchors: max resolution scale", None),
    #     ("maxflow_guide_scale", "Guide anchors: r(t) read at scale", None),
    #     ("maxflow_corridor", "Corridor half-width around anchors (px)", None),
    #     ("maxflow_det_half", "Detection reward: log SNR where it changes sign", None),
    #     ("maxflow_max_shift", "Max step per frame (px)", None),
    #     ("maxflow_shift_scale", "Step costing one unit (px)", None),
    #     ("maxflow_max_gap", "Missing frames a link may bridge", None),
    #     ("maxflow_c_miss", "Cost per missing frame", None),
    #     ("maxflow_c_enter", "Cost of starting a track", None),
    #     ("maxflow_c_exit", "Cost of ending a track", None),
    #     ("maxflow_min_length", "Min detected frames of a track", None)]),
    ("Multiscale detection", [("rmin", "Radius from (px)", None),
                              ("rmax", "Radius to (px)", None),
                              ("smooth_p", "Profile smoothing (px)", None),
                              ("snr_floor", "Detection SNR floor", None),
                              ("noise_win", "Noise window (px)", None),
                              ("noise_pct", "Noise percentile", None),
                              ("min_sep", "Min peak separation (px)", None)]),
    ("Multiscale corridor", [("snr_coarse", "SNR at the coarsest scale (anchors)", None),
                             ("snr_fine", "SNR at the finest scale", None),
                             ("corridor", "Corridor half-width (px)", None),
                             ("base", "Scale ratio", None),
                             ("min_cov", "Coverage that counts as resolved", None),
                             ("seed_anchors", "Seed anchors at expected peaks", ("yes", "no"))]),
    ("Labelling", [("tol_pct", "Default tolerance (% of d)", None),
                   ("min_frames", "Min frames of a labelled track", None)]),
    ("Gaussian peak fitting", [("gauss_group_pct", "Fit together within (% of d)", None),
                               ("gauss_pad_pct", "Window padding (% of d)", None),
                               ("gauss_rest_frames", "Resting frames (for a fixed background or widths)", None),
                               ("gauss_bg_hull", "Background curve (hull/fit) from", BG_FROM),
                               ("gauss_bg_line", "Flat background line from", BG_FROM),
                               ("gauss_fwhm_min", "Min FWHM (nm⁻¹, 0: none)", None),
                               ("gauss_fwhm_max", "Max FWHM (nm⁻¹, 0: none)", None),
                               ("gauss_bg_max", "Max flat background (× window median, 0: none)", None),
                               ("gauss_bg_zero", "Flat background fixed at 0", None),
                               ("gauss_fix_width_all", "Widths fixed from resting frames: all clusters", None),
                               ("gauss_fix_width_m2", "Widths fixed from resting frames: M2 cluster", None),
                               ("gauss_fix_width_m3", "Widths fixed from resting frames: M3 cluster", None),
                               ("gauss_fix_width_m6", "Widths fixed from resting frames: M6 cluster", None),
                               ("gauss_tie_width_all", "One shared width per cluster, fitted per frame: all clusters", None),
                               ("gauss_tie_width_m2", "One shared width per cluster, fitted per frame: M2 cluster", None),
                               ("gauss_tie_width_m3", "One shared width per cluster, fitted per frame: M3 cluster", None),
                               ("gauss_tie_width_m6", "One shared width per cluster, fitted per frame: M6 cluster", None)]),
]
FIX_WIDTH_CLUSTERS = ("M2", "M3", "M6")  # peak names with "widths fixed / tied" checkboxes for their cluster
MINIMUMS = {"base": 2, "m3_window": 1}  # the other numbers start at 0
DECIMALS = {"gauss_fwhm_min": (5, 0.0005), "gauss_fwhm_max": (5, 0.0005),
            "d_calibrant": (5, 0.001)}  # (decimals, step); default (3, 0.1)
PATH_KEYS = {"calibrant_file": "Calibrant image or MuscleX calibration (*.h5 *.hdf5 *.nxs *.tif *.tiff *.edf "
                               "*.cbf *.info);;All files (*)"}  # file parameters (the other strings are frames)


def note(text):
    label = QLabel(text)
    label.setStyleSheet("color: grey")
    return label


def save_cancel(dialog, *more):
    """The Save and Cancel (and ``more``) buttons of a dialog."""
    flags = QDialogButtonBox.Save | QDialogButtonBox.Cancel
    for button in more:
        flags |= button
    buttons = QDialogButtonBox(flags)
    buttons.accepted.connect(dialog.save)
    buttons.rejected.connect(dialog.reject)
    return buttons


def radio_group(title, choices, current):
    """(box, {key: radio button}) of (key, text) choices; an unknown ``current`` selects the first."""
    box = QGroupBox(title)
    layout = QVBoxLayout(box)
    buttons = {}
    for key, text in choices:
        buttons[key] = QRadioButton(text)
        layout.addWidget(buttons[key])
    buttons.get(current, buttons[choices[0][0]]).setChecked(True)
    return box, buttons


def foldable(box):
    """(widget, fold): ``box`` under a clickable title that shows or hides it; fold(True) hides it."""
    header = QToolButton(text=box.title(), checkable=True, checked=True)
    header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    header.setStyleSheet("QToolButton { font-weight: bold; border: none }")
    header.setToolTip("Click to show or hide this section")
    box.setTitle("")
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    layout.addWidget(header)
    layout.addWidget(box)

    def show(shown):
        header.setArrowType(Qt.DownArrow if shown else Qt.RightArrow)
        box.setVisible(shown)

    show(True)
    header.toggled.connect(show)
    return widget, lambda folded: header.setChecked(not folded)


def checked(buttons):
    return next(key for key, b in buttons.items() if b.isChecked())


class ExpectedPeaksDialog(QDialog):
    """Edit config/expected_peaks.csv: name, d (nm), tolerance (% of d, blank = tol_pct)."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Expected peaks")
        with open(PEAKS_CSV) as f:
            lines = f.readlines()
        self.header = [line for line in lines if line.startswith("#")]
        rows = list(csv.DictReader(line for line in lines if not line.startswith("#")))
        self.default_tol = f"{load_params()['tol_pct']:g}"
        self.table = QTableWidget(len(rows), 3)
        self.table.setHorizontalHeaderLabels(["name", "d (nm)", "tolerance (%)"])
        for i, r in enumerate(rows):
            for j, key in enumerate(("name", "d_nm")):
                self.table.setItem(i, j, QTableWidgetItem(r.get(key) or ""))
            self.set_tol(i, (r.get("tol_pct") or "").strip())
        self.table.itemChanged.connect(self.tol_edited)
        self.table.horizontalHeader().setStretchLastSection(True)

        add, remove = QPushButton("Add peak"), QPushButton("Remove selected")
        add.clicked.connect(self.add_row)
        remove.clicked.connect(self.remove_selected)
        edit_row = QHBoxLayout()
        edit_row.addWidget(add)
        edit_row.addWidget(remove)
        edit_row.addStretch()
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"Tolerance is a percentage of d. Grey = the 'Default tolerance (% of d)' "
                                f"parameter ({self.default_tol} %);\ntype a value to override it. "
                                "Windows are capped at half the gap to the neighbouring peak."))
        layout.addWidget(self.table)
        layout.addLayout(edit_row)
        layout.addWidget(save_cancel(self))
        self.resize(480, 640)

    def set_tol(self, i, text):
        """Tolerance cell: ``text``, or the default in grey (saved blank) when empty."""
        item = QTableWidgetItem(text or self.default_tol)
        if not text:
            item.setData(Qt.UserRole, True)
            item.setForeground(Qt.gray)
        self.table.setItem(i, 2, item)

    def tol_edited(self, item):
        """An edited tolerance is an override: no longer grey."""
        if item.column() == 2 and item.data(Qt.UserRole) and item.text().strip() != self.default_tol:
            item.setData(Qt.UserRole, False)
            item.setForeground(self.table.palette().text())

    def add_row(self):
        i = self.table.rowCount()
        self.table.insertRow(i)
        self.table.setItem(i, 0, QTableWidgetItem())
        self.set_tol(i, "")
        self.table.scrollToBottom()
        self.table.editItem(self.table.item(i, 0))

    def remove_selected(self):
        for i in sorted({ix.row() for ix in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(i)

    def cell(self, i, j):
        item = self.table.item(i, j)
        return item.text().strip() if item else ""

    def read_row(self, i):
        """(name, d, tolerance or None) of a row, None if it is empty; ValueError if it is incomplete."""
        name, d, tol = (self.cell(i, j) for j in range(3))
        if not name and not d:
            return None
        if not name:
            raise ValueError("no name")
        if self.table.item(i, 2).data(Qt.UserRole) and tol == self.default_tol:
            tol = ""  # still the default: keep following the parameter
        return name, float(d), float(tol) if tol else None

    def save(self):
        rows = []
        for i in range(self.table.rowCount()):
            try:
                rows.append(self.read_row(i))
            except ValueError:
                QMessageBox.warning(self, "Expected peaks", f"Row {i + 1}: needs a name, a number for d "
                                                            "and an empty or numeric tolerance.")
                return
        with open(PEAKS_CSV, "w") as f:
            f.writelines(self.header)
            f.write("name,d_nm,tol_pct\n")
            for name, d, tol in sorted((r for r in rows if r), key=lambda r: -r[1]):
                f.write(f"{name},{d:g},{'' if tol is None else f'{tol:g}'}\n")
        self.accept()


class ParametersDialog(QDialog):
    """Edit config/parameters.json (missing keys use the defaults) and, per selected recording,
    the frames to exclude: filled in with the blank frames found; an edited list is kept in
    <output>/excluded_frames.json."""

    def __init__(self, parent, jobs=()):
        super().__init__(parent)
        self.setWindowTitle("Parameters")
        self.widgets = {}  # parameter -> its widget
        self.recs = []     # per recording; r["auto"] = the list follows the detection
        content = QWidget()
        columns = QHBoxLayout(content)
        sides = [QVBoxLayout(), QVBoxLayout()]
        for side in sides:
            columns.addLayout(side)
        sides[0].addWidget(foldable(self.exclude_box(jobs, load_params()["width"]))[0])
        folds = []  # the sections that start folded: all but the frames to exclude and the kymograph
        for title, items in PARAM_GROUPS:
            widget, fold = foldable(self.param_box(title, items))
            sides[title.startswith(("Multiscale", "Labelling"))].addWidget(widget)
            if title != "Kymograph":
                folds.append(fold)
        for side in sides:
            side.addStretch()

        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(content)
        buttons = save_cancel(self, QDialogButtonBox.RestoreDefaults)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.restore_defaults)
        layout = QVBoxLayout(self)
        layout.addWidget(scroll)
        layout.addWidget(buttons)
        self.set_values(load_params())
        self.fill_auto()
        for kind in ("fix", "tie"):  # "all clusters" on: the single ones are implied
            every = self.widgets[f"gauss_{kind}_width_all"]
            every.toggled.connect(lambda on, kind=kind: self.all_clusters_toggled(kind, on))
            self.all_clusters_toggled(kind, every.isChecked())
        for key in ("dark_fraction", "drop_pad"):  # the automatic lists follow these settings
            self.widgets[key].valueChanged.connect(self.fill_auto)
        for side in sides:  # the scroll area has no size of its own: fit the dialog to its content
            side.activate()
        columns.activate()
        width = columns.sizeHint().width()  # wide enough for every section unfolded
        for fold in folds:
            fold(True)
        for item in (side.itemAt(i) for side in sides for i in range(side.count())):
            if item.widget():  # a section keeps its unfolded minimum size until its layout runs again
                item.widget().layout().activate()
        for side in sides:
            side.invalidate()
        self.resize(width + 60, min(columns.sizeHint().height() + 100, 900))

    def param_box(self, title, items):
        box = QGroupBox(title)
        form = QFormLayout(box)
        for key, label, choices in items:
            self.widgets[key] = self.widget(key, choices)
            form.addRow(label, self.path_row(key) if key in PATH_KEYS else self.widgets[key])
        return box

    def path_row(self, key):
        """The file field ``key`` and its browse button."""
        edit, row = self.widgets[key], QHBoxLayout()
        browse = QToolButton(text="…")
        browse.clicked.connect(lambda: self.browse(key))
        row.addWidget(edit)
        row.addWidget(browse)
        return row

    def browse(self, key):
        edit = self.widgets[key]
        path, _ = QFileDialog.getOpenFileName(self, "Calibrant file", os.path.dirname(edit.text()), PATH_KEYS[key])
        if path:
            edit.setText(path)

    def exclude_box(self, jobs, width):
        """One "frames to exclude" field per recording."""
        box = QGroupBox("Frames to exclude (all detectors)")
        form = QFormLayout(box)
        QApplication.setOverrideCursor(Qt.WaitCursor)  # without a cached kymograph the images are read
        try:
            for job in jobs:
                try:
                    kymo = cached_kymograph(find_frames(job.qf), job.out, width)[0]
                    saved = load_excluded(job.out)
                except Exception as e:
                    form.addRow(job.label, QLabel(f"cannot read: {e}"))
                else:
                    form.addRow(job.label, self.exclude_row(job, kymo.sum(axis=0), saved))
        finally:
            QApplication.restoreOverrideCursor()
        form.addRow(note("Frames from 0, e.g. 0-1, 40-60. Filled in with the blank frames found."
                         if jobs else "Select a QF folder first."))
        return box

    def exclude_row(self, job, totals, saved):
        """The field, filled with the ``saved`` frames (None = automatic), and its Auto button."""
        r = dict(out=job.out, label=job.label, totals=totals, auto=saved is None,
                 edit=QLineEdit(format_frames(saved or [])), info=QLabel())
        self.recs.append(r)
        r["edit"].setPlaceholderText("none")
        r["edit"].setMinimumWidth(180)
        r["edit"].textEdited.connect(lambda _: self.set_auto(r, False))
        auto = QPushButton("Auto")
        auto.setToolTip("Use the blank frames found in this recording")
        auto.clicked.connect(lambda: self.set_auto(r, True))
        row = QHBoxLayout()
        for w in (r["edit"], auto, r["info"]):
            row.addWidget(w)
        return row

    def set_auto(self, r, auto):
        r["auto"] = auto
        self.fill_auto()

    def fill_auto(self, *_):
        for r in self.recs:
            if r["auto"]:
                blank = blank_frames(r["totals"], self.widgets["dark_fraction"].value(),
                                     self.widgets["drop_pad"].value())
                r["edit"].setText(format_frames(np.flatnonzero(blank)))
            r["info"].setText(f"of {len(r['totals'])} frames, " + ("automatic" if r["auto"] else "edited"))

    def all_clusters_toggled(self, kind, on):
        for name in FIX_WIDTH_CLUSTERS:
            self.widgets[f"gauss_{kind}_width_{name.lower()}"].setEnabled(not on)

    def restore_defaults(self):
        self.set_values(DEFAULTS)
        for r in self.recs:
            self.set_auto(r, True)

    @staticmethod
    def widget(key, choices):
        if choices:
            w = QComboBox()
            w.addItems(choices)
        elif isinstance(DEFAULTS[key], bool):
            w = QCheckBox()
        elif key in PATH_KEYS:
            w = QLineEdit()
            w.setMinimumWidth(260)
            w.setPlaceholderText("settings/calibration.info of the recording")
        elif isinstance(DEFAULTS[key], str):  # a frame list
            w = QLineEdit()
            w.setToolTip("Frames from 0, e.g. 2-20")
        elif isinstance(DEFAULTS[key], int):
            w = QSpinBox(minimum=MINIMUMS.get(key, 0), maximum=100000)
        else:
            decimals, step = DECIMALS.get(key, (3, 0.1))
            w = QDoubleSpinBox(minimum=0.0, maximum=1e6, decimals=decimals, singleStep=step)
        return w

    def set_values(self, values):
        for key, w in self.widgets.items():
            if isinstance(w, QComboBox):
                w.setCurrentText(str(values[key]))
            elif isinstance(w, QLineEdit):
                w.setText(str(values[key]))
            elif isinstance(w, QCheckBox):
                w.setChecked(bool(values[key]))
            else:
                w.setValue(values[key])

    @staticmethod
    def excluded(r):
        """The frames typed for a recording, None if automatic; ValueError if they cannot be used."""
        if r["auto"]:
            return None
        frames, n = parse_frames(r["edit"].text()), len(r["totals"])
        if frames and frames[-1] >= n:
            raise ValueError(f"frame {frames[-1]} is past the last frame ({n - 1})")
        if len(frames) == n:
            raise ValueError("every frame is excluded")
        return frames

    def save(self):
        lists = []
        for r in self.recs:
            try:
                lists.append((r["out"], self.excluded(r)))
            except ValueError as e:
                QMessageBox.warning(self, "Frames to exclude", f"{r['label']}: {e}")
                return
        for key, w in self.widgets.items():
            if key in PATH_KEYS:
                if w.text().strip() and not os.path.isfile(w.text().strip()):
                    QMessageBox.warning(self, "Parameters", f"No such file: {w.text().strip()}")
                    return
            elif isinstance(w, QLineEdit):
                try:
                    if not parse_frames(w.text()):
                        raise ValueError("no frames given")
                except ValueError as e:
                    QMessageBox.warning(self, "Parameters", f"Resting frames: {e}")
                    return
        for out, frames in lists:
            save_excluded(out, frames)
        save_params({key: w.currentText() if isinstance(w, QComboBox) else
                     w.text().strip() if isinstance(w, QLineEdit) else
                     w.isChecked() if isinstance(w, QCheckBox) else w.value()
                     for key, w in self.widgets.items()})
        self.accept()


class BackgroundDialog(QDialog):
    """Choose the background the tracker (and the viewer) subtracts: the convex hull, or a fitted
    smooth background (MuscleX bg_fitting's general background: baseline + exponential + a second
    component), of every grouped projection or once from the record's averaged profile."""

    METHODS = (("hull", "Convex hull"),
               ("fit", "Fit: baseline + exponential + component 2 (MuscleX general background)"))
    COMP2 = (("lorentzian", "Lorentzian  1 / (1 + (r/D)²)"),
             ("powerlaw", "Power law  (1 + r/D)^−n"),
             ("stretched", "Stretched exponential  exp(−(r/D)^β)"))
    CHOICES = (("grouped", "Each grouped projection (background changes with time)"),
               ("averaged", "The averaged profile, the same background removed everywhere"))

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Background subtraction")
        params = load_params()
        method_box, self.methods = radio_group("Background", self.METHODS, params["bg_method"])
        choice_box, self.choices = radio_group("Computed from", self.CHOICES, params["background"])
        fit_box = self.fit_box(params)
        method_box.layout().addWidget(fit_box)
        self.smooth_b = QSpinBox(minimum=1, maximum=999, value=int(params["smooth_b"]))
        self.smooth_b.setToolTip("Box smoothing (px) of the profile the background is estimated from; "
                                 "1 = the raw profile. The background is subtracted from the profile "
                                 "smoothed by 'Profile smoothing' (Parameters).")
        smooth_row = QFormLayout()
        smooth_row.addRow("Smoothing before estimating (px)", self.smooth_b)
        method_box.layout().addLayout(smooth_row)
        self.methods["fit"].toggled.connect(fit_box.setEnabled)
        fit_box.setEnabled(self.methods["fit"].isChecked())
        layout = QVBoxLayout(self)
        for w in (method_box, choice_box,
                  note("Applies on the next run (tracking is recomputed; the kymographs are reused)."),
                  save_cancel(self)):
            layout.addWidget(w)

    def fit_box(self, params):
        self.comp2 = QComboBox()
        for key, text in self.COMP2:
            self.comp2.addItem(text, key)
        self.comp2.setCurrentIndex(max(self.comp2.findData(params["bg_comp2"]), 0))
        self.neg_weight = QDoubleSpinBox(minimum=1.0, maximum=1000.0, decimals=1, singleStep=1.0)
        self.neg_weight.setValue(params["bg_neg_weight"])
        box = QGroupBox("Fit")
        form = QFormLayout(box)
        form.addRow("Component 2", self.comp2)
        form.addRow("Oversubtraction penalty (× weight)", self.neg_weight)
        return box

    def save(self):
        save_params({"background": checked(self.choices), "bg_method": checked(self.methods),
                     "bg_comp2": self.comp2.currentData(), "bg_neg_weight": self.neg_weight.value(), "smooth_b": self.smooth_b.value()})
        self.accept()


class CalibrationDialog(QDialog):
    """Set px -> nm per recording, from M3 or from a calibrant ring, and compare the two.

    M3 (tab "M3 projections"): the profile averaged over "Frames" (numbered from 0; blank and excluded
    frames are left out), M3 placed on it by "Position from" (Gaussian centre, centroid or brightest
    pixel; the fitted Gaussian is drawn).  "Auto" takes that position: with the frames, method and
    window of the parameters it is the automatic calibration, otherwise it counts as set by hand, as
    does clicking a plot (with the toolbar's zoom/pan off) or typing the radius.
    Calibrant (tab "Calibrant image"): choose a calibrant image or a MuscleX calibration.info for the
    recording ("…"; empty = the recording's settings/calibration.info), then "Auto fit", or "Pick
    points" and click >= 5 points on the first ring and "Fit points".  "Apply to all" gives the shown
    recording's calibrant result to every recording.
    The info column shows both scales and where M3 should be by the calibrant.  Save writes
    <output>/calibration.json for the recordings changed here, marked manual (later runs keep it,
    whatever the Calibrate-from parameter); the others are not written.
    """

    def __init__(self, parent, jobs, width, rmin, d_m3, d_calibrant=D_AGBE_NM, method="m3", calibrant_file="",
                 m3_frames=DEFAULTS["m3_frames"], m3_method=DEFAULTS["m3_method"], m3_window=DEFAULTS["m3_window"]):
        super().__init__(parent)
        self.setWindowTitle("Pixel to nm calibration (M3 or calibrant)")
        self.width, self.rmin, self.d_m3, self.d_cal = width, rmin, d_m3, d_calibrant
        self.default_method, self.default_source = method, calibrant_file
        self.default_m3 = (m3_frames, m3_method, m3_window)  # the run's automatic M3 calibration
        self.images = {}  # calibrant image path -> array (they are large: read once)
        self.profiles = {}  # (recording, frames) -> (radii, profile): the images are read once
        self.recs = [self.read_job(job) for job in jobs]
        self.frames_edit = QLineEdit(m3_frames)
        self.frames_edit.setToolTip("Frames averaged for M3, numbered from 0 (e.g. 1-5); blank and excluded "
                                    "frames are left out")
        self.frames_edit.setMaximumWidth(120)
        self.frames_edit.editingFinished.connect(self.draw)
        self.m3_method_box = QComboBox()
        self.m3_method_box.addItems(M3_METHODS)
        self.m3_method_box.setCurrentText(m3_method)
        self.m3_method_box.setToolTip("gaussian: centre of a Gaussian fitted round the peak; centroid: intensity "
                                      "centre; max: brightest whole pixel")
        self.m3_method_box.currentIndexChanged.connect(lambda _: self.draw())
        self.window_box = QSpinBox(minimum=1, maximum=50, value=int(m3_window), suffix=" px")
        self.window_box.setToolTip("Half-width of the centroid / Gaussian window round the peak")
        self.window_box.valueChanged.connect(lambda _: self.draw())
        self.canvas = canvas(220 * len(self.recs))
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.canvas.mpl_connect("button_press_event", self.click)

        form = QGridLayout()
        m3_row = QHBoxLayout()
        for w in (QLabel("M3: frames"), self.frames_edit, QLabel("position from"), self.m3_method_box,
                  QLabel("window ±"), self.window_box):
            m3_row.addWidget(w)
        m3_row.addStretch()
        for i, r in enumerate(self.recs, 1):
            self.add_row(form, i, r)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"M3 = {d_m3:g} nm; strip width {width} px, auto search from rmin {rmin} px. "
                                f"Calibrant ring d = {d_calibrant:g} nm."))
        layout.addLayout(m3_row)
        layout.addLayout(form)
        scroll = QScrollArea(widgetResizable=True)  # the plots scroll; the rows above stay in view
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        scroll.setWidget(self.canvas)
        m3_tab = QWidget()
        m3_layout = QVBoxLayout(m3_tab)
        for w in (note("Click a plot to place M3."), self.toolbar, scroll):
            m3_layout.addWidget(w)
        self.tabs = QTabWidget()
        self.tabs.addTab(m3_tab, "M3 projections")
        self.tabs.addTab(self.calibrant_tab(), "Calibrant image")
        self.tabs.currentChanged.connect(lambda i: i == 1 and self.draw_calibrant())
        layout.addWidget(self.tabs)
        layout.addWidget(save_cancel(self))
        screen = self.screen().availableGeometry()
        self.resize(min(1150, int(0.9 * screen.width())),
                    min(560 + 60 * len(self.recs), int(0.85 * screen.height())))
        for r in self.recs:  # a MuscleX calibration.info is read at once (an image is fitted on demand)
            if r["cal"] is None and r["source"].endswith(".info") and os.path.isfile(r["source"]):
                try:
                    self.load_source(r, chosen=False)
                except Exception as e:
                    r["info"].setText(f"cannot read {r['source']}: {e}")
        self.draw()

    # ---------------------------------------------------------------- recordings

    def read_job(self, job):
        """A recording: r["n_m3"] and r["manual"] as saved for this width (None = not saved);
        r["frame"] = the M3 settings (frames, method, window) the radius was set with in this window
        (None = not set here);
        r["method"], r["source"] and r["cal"] (the calibrant result, None until fitted or loaded);
        r["cal_set"]: the calibrant result was set in this window."""
        path = os.path.join(job.out, "calibration.json")
        cal = cache.read_json(path)
        saved = cal.get("gap_pixels") == self.width and "n_m3_pixels" in cal
        manual_cal = bool(cal.get("manual") and cal.get("method") == "calibrant")
        r = dict(label=job.label, qf=job.qf, out=job.out, frames=find_frames(job.qf), path=path, frame=None,
                 n_m3=float(cal["n_m3_pixels"]) if saved else None, manual=bool(saved and cal.get("manual")),
                 method="calibrant" if manual_cal else "m3" if cal.get("manual") else self.default_method,
                 source=cal.get("calibrant_source") if manual_cal else
                 (self.default_source or find_musclex_cache(job.qf) or ""),
                 cal=cal if manual_cal else None, cal_set=False, points=[], rays=None, method_set=False)
        return r

    def add_row(self, form, i, r):
        r["method_box"] = QComboBox()
        r["method_box"].addItems(["M3", "Calibrant"])
        r["method_box"].setCurrentIndex(int(r["method"] == "calibrant"))
        r["method_box"].currentIndexChanged.connect(lambda k: self.set_method(r, ("m3", "calibrant")[k]))
        r["box"] = QDoubleSpinBox(minimum=1.0, maximum=1e5, decimals=2, singleStep=0.1, suffix=" px")
        r["box"].setValue(self.profile(r)[2]["position"] if r["n_m3"] is None else r["n_m3"])
        r["box"].valueChanged.connect(lambda _: self.mark_set(r, manual=True))
        r["info"] = QLabel()
        r["info"].setTextInteractionFlags(Qt.TextSelectableByMouse)
        auto = QPushButton("Auto")
        auto.setToolTip("The M3 position found on the averaged frames by the chosen method")
        auto.clicked.connect(lambda: self.set_auto(r))
        r["source_label"] = QLabel()
        pick = QToolButton(text="…")
        pick.setToolTip("Calibrant image or MuscleX calibration.info for this recording")
        pick.clicked.connect(lambda: self.choose_source(r))
        self.show_source(r)
        for j, w in enumerate((QLabel(r["label"]), r["method_box"], r["box"], auto, r["source_label"], pick,
                               r["info"])):
            form.addWidget(w, i, j)

    def set_method(self, r, method):
        r["method"], r["method_set"] = method, True
        if method == "m3" and r["frame"] is None:  # saving M3 again: as automatic if it is
            self.mark_set(r, manual=not self.is_default() or abs(r["box"].value() - r.get("auto", -1)) > 0.005)
        if method == "calibrant" and r["cal"] is None:
            self.attempt(lambda: self.load_source(r))
        self.update_info(r)

    def show_source(self, r):
        name = os.path.basename(r["source"]) if r["source"] else "(no calibrant)"
        r["source_label"].setText(name)
        r["source_label"].setToolTip(r["source"] or "")

    def choose_source(self, r):
        path, _ = QFileDialog.getOpenFileName(self, "Calibrant file", os.path.dirname(r["source"] or r["qf"]),
                                              PATH_KEYS["calibrant_file"])
        if not path:
            return
        r["source"], r["cal"], r["points"], r["rays"] = path, None, [], None
        self.show_source(r)
        self.cal_rec.setCurrentIndex(self.recs.index(r))
        r["method_box"].setCurrentIndex(1)  # -> set_method -> load_source
        if r["cal"] is None:
            self.attempt(lambda: self.load_source(r))
        self.draw_calibrant()

    def load_source(self, r, chosen=True):
        """The calibrant result of r's source: read from a calibration.info, or fitted automatically.
        chosen=False (opening the window): not counted as set here, so Save does not write it."""
        if not r["source"]:
            raise ValueError(f"{r['label']}: no calibrant file (and no settings/calibration.info found)")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            r["cal"] = calibrant_calibration(r["source"], self.d_cal, self.d_m3)
            r["cal_set"], r["rays"] = chosen, None
        finally:
            QApplication.restoreOverrideCursor()
        self.update_info(r)
        if hasattr(self, "tabs") and self.tabs.currentIndex() == 1 and self.recs.index(r) == self.cal_rec.currentIndex():
            self.draw_calibrant()

    def attempt(self, action):
        try:
            action()
        except Exception as e:
            QMessageBox.warning(self, "Calibrant", f"{type(e).__name__}: {e}")

    # ---------------------------------------------------------------- M3

    def m3_settings(self):
        """(frames text, method, window) chosen above the plots; frames "0" if the text cannot be read."""
        text = self.frames_edit.text().strip()
        try:
            parse_frames(text)
        except ValueError:
            text = "0"
        return text or "0", self.m3_method_box.currentText(), self.window_box.value()

    def is_default(self):
        """Whether the M3 settings are the parameters' (then Auto is the automatic calibration)."""
        text, method, window = self.m3_settings()
        frames, d_method, d_window = self.default_m3
        try:
            same = parse_frames(text) == parse_frames(frames)
        except ValueError:
            same = False
        return same and method == d_method and window == int(d_window)

    def profile(self, r):
        """(radii, background-subtracted profile averaged over the chosen frames, m3_fit dict, frames used)."""
        text, method, window = self.m3_settings()
        used = tuple(chosen_frames(len(r["frames"]), text, load_excluded(r["out"])))
        key = (r["path"], used)
        if key not in self.profiles:
            radii, folded, ok = mean_profile([r["frames"][i] for i in used], self.width, self.rmin)
            self.profiles[key] = (radii, folded, [f for f, keep in zip(used, ok) if keep])
        radii, folded, kept = self.profiles[key]
        return radii, folded, m3_fit(radii, folded, self.rmin, method, window), kept

    def draw(self):
        fig = self.canvas.figure
        fig.clear()
        axes = fig.subplots(len(self.recs), 1, squeeze=False)[:, 0]
        for ax, r in zip(axes, self.recs):
            radii, folded, fit, kept = self.profile(r)
            r["auto"], r["fit"] = fit["position"], fit
            n = r["box"].value()
            ax.plot(radii, folded, lw=1, color="black")
            ax.axvspan(0, self.rmin, color="grey", alpha=0.15, lw=0)
            ax.axvline(r["auto"], color="grey", ls=":", lw=1)
            r["line"] = ax.axvline(n, color="#d93025", ls="--", lw=1.2)
            r["pred_line"] = ax.axvline(np.nan, color="#1971c2", ls="-.", lw=1.0)
            ax.set_xlim(0, min(radii[-1], 2.5 * max(n, r["auto"])))
            ax.set_title(f"{r['label']}: mean of frames {format_frames(kept)}  (grey dotted: M3 by {fit['method']}"
                         f" = {r['auto']:.2f} px; red: in use; blue: by the calibrant)", fontsize=9)
            ax.set_ylabel("I − convex hull", fontsize=8)
            ax.tick_params(labelsize=8)
            r["ax"] = ax
            self.draw_zoom(ax, radii, folded, fit, r)
            self.update_marker(r)
        axes[-1].set_xlabel("radius from centre (px)")

    def draw_zoom(self, ax, radii, folded, fit, r):
        """Inset: the profile round M3 as points, the window, and the fitted Gaussian (if any)."""
        c, w = fit["position"], fit["window"]
        inset = ax.inset_axes([0.6, 0.3, 0.38, 0.62])
        sel = np.abs(radii - c) <= 3 * w
        inset.plot(radii[sel], folded[sel], ".-", color="black", lw=0.7, ms=3)
        inset.axvspan(c - w, c + w, color="#fab005", alpha=0.15, lw=0)
        if fit["gauss"]:
            amp, mu, sigma, base = fit["gauss"]
            x = np.linspace(c - w, c + w, 200)
            inset.plot(x, gaussian(x, amp, mu, sigma, base), color="#e8590c", lw=1.3,
                       label=f"Gaussian: {mu:.2f} px, σ {sigma:.2f}")
            inset.legend(fontsize=6, loc="upper right", frameon=False)
        inset.axvline(c, color="grey", ls=":", lw=1)
        r["zoom_line"] = inset.axvline(r["box"].value(), color="#d93025", ls="--", lw=1)
        inset.set_xlim(c - 3 * w, c + 3 * w)
        inset.tick_params(labelsize=6)
        r["zoom"] = inset

    def mark_set(self, r, manual):
        r["manual"], r["frame"] = manual, self.m3_settings()
        self.update_marker(r)

    def set_auto(self, r):
        r["box"].setValue(r["auto"])
        self.mark_set(r, manual=not self.is_default())

    def update_marker(self, r):
        if "line" not in r:
            return
        n = r["box"].value()
        r["line"].set_xdata([n, n])
        if "zoom_line" in r:
            r["zoom_line"].set_xdata([n, n])
        pred = (r["cal"] or {}).get("predicted_m3_pixels", np.nan)
        r["pred_line"].set_xdata([pred, pred])
        self.update_info(r)
        self.canvas.draw_idle()

    def update_info(self, r):
        if "info" not in r:
            return
        m3 = from_m3(r["box"].value(), self.d_m3)
        parts = [f"M3: {m3['lambda_sdd']:.1f} nm·px ({'manual' if r['manual'] else 'automatic'})"]
        cal = r["cal"]
        if cal and cal.get("lambda_sdd"):
            c, pred = cal["lambda_sdd"], cal["lambda_sdd"] / self.d_m3
            ring = f"r {cal['ring_radius_pixels']:.2f} px, " if cal.get("ring_radius_pixels") else ""
            parts.append(f"calibrant: {ring}{c:.1f} nm·px  →  M3 expected at {pred:.1f} px, "
                         f"Δ scale {100 * (m3['lambda_sdd'] - c) / c:+.2f} %, "
                         f"d(M3) by calibrant {c / r['box'].value():.3f} nm")
        used = "calibrant" if r["method"] == "calibrant" else "M3"
        r["info"].setText(f"<b>uses {used}</b> · " + " · ".join(parts))
        if "pred_line" in r:
            pred = cal["lambda_sdd"] / self.d_m3 if cal and cal.get("lambda_sdd") else np.nan
            r["pred_line"].set_xdata([pred, pred])
            self.canvas.draw_idle()

    def click(self, event):
        if self.toolbar.mode or event.xdata is None:
            return
        for r in self.recs:
            if event.inaxes is r["ax"] or event.inaxes is r.get("zoom"):
                r["box"].setValue(round(event.xdata, 2))

    # ---------------------------------------------------------------- calibrant

    def calibrant_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.cal_rec = QComboBox()
        self.cal_rec.addItems([r["label"] for r in self.recs])
        self.cal_rec.currentIndexChanged.connect(lambda _: self.draw_calibrant())  # (made before the tabs)
        auto = QPushButton("Auto fit")
        auto.setToolTip("Beam centre and first ring from the azimuthal profile, refined on 180 rays")
        auto.clicked.connect(lambda: self.attempt(self.auto_fit))
        self.pick = QPushButton("Pick points", checkable=True)
        self.pick.setToolTip("Click points on the first ring (at least 5; right-click removes the last)")
        fit = QPushButton("Fit points")
        fit.clicked.connect(lambda: self.attempt(self.fit_picked))
        clear = QPushButton("Clear points")
        clear.clicked.connect(self.clear_points)
        to_all = QPushButton("Apply to all")
        to_all.setToolTip("Give this calibrant result to every recording (and select Calibrant for them)")
        to_all.clicked.connect(self.apply_to_all)
        self.vmax = QDoubleSpinBox(minimum=0.1, maximum=100.0, value=99.8, decimals=1, suffix=" %")
        self.vmax.setToolTip("Upper display limit: percentile of the (log) intensities")
        self.vmax.valueChanged.connect(lambda _: self.draw_calibrant())
        self.cal_status = note("")
        row = QHBoxLayout()
        for w in (QLabel("Recording"), self.cal_rec, auto, self.pick, fit, clear, to_all, QLabel("Display max"),
                  self.vmax):
            row.addWidget(w)
        row.addStretch()
        self.cal_canvas = canvas(420)
        self.cal_toolbar = NavigationToolbar2QT(self.cal_canvas, self)
        self.cal_canvas.mpl_connect("button_press_event", self.calibrant_click)
        for w in (self.cal_status, self.cal_toolbar):
            layout.addWidget(w)
        layout.addLayout(row)
        layout.addWidget(self.cal_canvas, 1)
        return tab

    def current(self):
        return self.recs[self.cal_rec.currentIndex()]

    def image_of(self, r):
        """The calibrant image to show for r (None if r has none): its source, or the image a
        calibration.info was made from if that is still there."""
        path = r["source"]
        if path and path.endswith(".info"):
            path = (r["cal"] or {}).get("calibrant_image")
        if not path or not os.path.isfile(path):
            return None, path
        if path not in self.images:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self.images = {path: load_image(path)}  # keep one: they are ~80 MB
            finally:
                QApplication.restoreOverrideCursor()
        return self.images[path], path

    def draw_calibrant(self):
        r, fig = self.current(), self.cal_canvas.figure
        fig.clear()
        ax = fig.subplots()
        self.cal_ax = ax
        try:
            img, path = self.image_of(r)
        except Exception as e:
            img, path = None, f"cannot read: {e}"
        if img is None:
            ax.text(0.5, 0.5, "no calibrant image" + (f"\n{path}" if path else ""), ha="center", va="center",
                    transform=ax.transAxes, fontsize=9)
            ax.set_axis_off()
            self.cal_status.setText(self.status_text(r))
            self.cal_canvas.draw_idle()
            return
        shown = np.log1p(np.clip(np.nan_to_num(img), 0, None))
        lo, hi = np.percentile(shown[::4, ::4], [1, self.vmax.value()])
        ax.imshow(shown, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        cal = r["cal"] or {}
        if cal.get("ring_center") and cal.get("ring_radius_pixels"):
            from matplotlib.patches import Ellipse
            cx, cy = cal["ring_center"]
            a, b = cal.get("ring_semi_axes", [cal["ring_radius_pixels"]] * 2)
            ax.add_patch(Ellipse((cx, cy), 2 * a, 2 * b, angle=cal.get("ring_angle_deg", 0.0), fill=False,
                                 color="#d93025", lw=0.9))
            ax.plot([cx], [cy], "+", color="#d93025")
            m = 1.3 * max(a, b)
            ax.set_xlim(cx - m, cx + m)
            ax.set_ylim(cy + m, cy - m)
        if r["rays"] is not None and len(r["rays"]):
            ax.plot(r["rays"][:, 0], r["rays"][:, 1], ".", color="#3bc9db", ms=2)
        if r["points"]:
            p = np.asarray(r["points"])
            ax.plot(p[:, 0], p[:, 1], "o", mfc="none", color="#fcc419", ms=7)
        ax.set_title(os.path.basename(path), fontsize=9)
        ax.tick_params(labelsize=7)
        self.cal_status.setText(self.status_text(r))
        self.cal_canvas.draw_idle()

    @staticmethod
    def status_text(r):
        cal = r["cal"]
        if not cal:
            return f"{r['label']}: no calibrant result yet."
        ring = (f"ring r = {cal['ring_radius_pixels']:.3f} px, centre ({cal['ring_center'][0]:.2f}, "
                f"{cal['ring_center'][1]:.2f}), " if cal.get("ring_center") and cal.get("ring_radius_pixels") else "")
        return (f"{r['label']}: {ring}lambda_sdd = {cal['lambda_sdd']:.2f} nm·px, "
                f"{cal['inv_nm_per_pixel']:.5g} nm⁻¹/px  (from {os.path.basename(cal.get('calibrant_source', ''))})")

    def calibrant_click(self, event):
        if not self.pick.isChecked() or self.cal_toolbar.mode or event.inaxes is not getattr(self, "cal_ax", None):
            return
        r = self.current()
        if event.button == 3:
            if r["points"]:
                r["points"].pop()
        elif event.xdata is not None:
            r["points"].append((float(event.xdata), float(event.ydata)))
        self.draw_calibrant()

    def clear_points(self):
        self.current()["points"] = []
        self.draw_calibrant()

    def auto_fit(self):
        r = self.current()
        img, path = self.image_of(r)
        if img is None:
            if r["source"]:
                return self.load_source(r)
            raise ValueError("no calibrant image for this recording")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            e, rays = fit_auto(img)
        finally:
            QApplication.restoreOverrideCursor()
        self.set_fit(r, e, rays, path)

    def fit_picked(self):
        r = self.current()
        img, path = self.image_of(r)
        if img is None:
            raise ValueError("no calibrant image for this recording")
        e, moved, rays = fit_points(img, r["points"])
        self.set_fit(r, e, rays, path)

    def set_fit(self, r, e, rays, path):
        r["cal"] = from_ring(radius_of(e), self.d_cal, e, path, self.d_m3)
        r["cal"]["ring_points_used"] = int(len(rays))
        r["source"], r["rays"], r["cal_set"] = path, rays, True
        self.show_source(r)
        r["method_box"].setCurrentIndex(1)
        self.update_info(r)
        self.draw_calibrant()

    def apply_to_all(self):
        src = self.current()
        if not src["cal"]:
            QMessageBox.information(self, "Calibrant", "Fit or load a calibrant for this recording first.")
            return
        for r in self.recs:
            if r is not src:
                r.update(cal=dict(src["cal"]), source=src["source"], rays=src["rays"], cal_set=True)
                self.show_source(r)
            r["method_box"].setCurrentIndex(1)
            self.update_info(r)

    # ---------------------------------------------------------------- save

    def save(self):
        for r in self.recs:
            if r["method"] == "calibrant":
                if not r["cal"]:
                    QMessageBox.warning(self, "Calibrant", f"{r['label']}: Calibrant is selected but there is no "
                                                           "calibrant result.")
                    return
                if not (r["cal_set"] or r["method_set"]):
                    continue
                cal = dict(r["cal"], method="calibrant", manual=True)
                if cal.get("calibrant_source") and os.path.isfile(cal["calibrant_source"]):
                    cal.update(source_key(cal["calibrant_source"]))
            else:
                if r["frame"] is None:
                    continue
                text, method, window = r["frame"]
                used = chosen_frames(len(r["frames"]), text, load_excluded(r["out"]))
                cal = dict(from_m3(r["box"].value(), self.d_m3), method="m3", rmin_pixels=self.rmin,
                           gap_pixels=self.width, image=os.path.abspath(r["frames"][0]),
                           qf=os.path.dirname(os.path.abspath(r["frames"][0])), manual=r["manual"],
                           set_on_frames=used, m3_method=r["fit"]["method"] if not r["manual"] else method)
                if not r["manual"]:  # automatic: what the run would write, so the run reuses it
                    cal.update(m3_key(r["frames"], used, self.width, self.rmin, self.d_m3, method, window))
            os.makedirs(os.path.dirname(r["path"]), exist_ok=True)
            with open(r["path"], "w") as f:
                json.dump(cal, f, indent=2, default=float)
        self.accept()


GOOD, BAD, OFF = "#2f9e44", "#d93025", "grey"


def change_text(before, after, what):
    """'<what> reduced by x %' (green) or 'increased' (red), as HTML; '' if either is missing."""
    if not (np.isfinite(before) and np.isfinite(after) and before > 0):
        return ""
    change = 100.0 * (after - before) / before
    color = GOOD if change <= 0 else BAD
    word = "reduced" if change <= 0 else "increased"
    return (f"<span style='color:{color}'>{what} {word} by {abs(change):.1f}%</span> "
            f"<span style='color:grey'>({before:.2f}% → {after:.2f}%)</span>")


class NormalizationDialog(QDialog):
    """Normalisation of the loaded recordings (normalization.py): per frame by I0 from the beamline log,
    and one scale factor per recording.  The information is recomputed on every change; OK puts the
    settings on the viewer (unless they are the ones it already has) and closes, Cancel leaves the
    viewer as it was."""

    def __init__(self, parent, viewer):
        super().__init__(parent)
        self.setWindowTitle("Normalization")
        self.viewer, self.recs = viewer, viewer.recs
        settings = viewer.norm
        self.logs, self.status, self.flicker = [], [], []
        layout = QVBoxLayout(self)
        layout.addWidget(self.within_box(settings))
        layout.addWidget(self.between_box(settings))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(1100, 560)
        self.update_info()

    # ---------------------------------------------------------------- sections

    def within_box(self, settings):
        box = QGroupBox("Within sequence alignment")
        grid = QGridLayout()
        for j, title in enumerate(("Recording", "Beamline log (I0, I1 per frame)", "", "", "")):
            grid.addWidget(QLabel(f"<b>{title}</b>"), 0, j)
        for i, r in enumerate(self.recs, 1):
            edit = QLineEdit(settings["logs"].get(r.npy) or find_beamlog(r.qf))
            edit.setPlaceholderText("no log found next to the images")
            edit.setMinimumWidth(380)
            edit.editingFinished.connect(self.update_info)
            browse = QPushButton("Browse…")
            browse.clicked.connect(lambda _=False, r=r, e=edit: self.pick_log(r, e))
            status, info = note(""), QLabel()
            info.setMinimumWidth(330)
            name = QLabel(r.label)
            name.setStyleSheet(f"color: {r.color}")
            for j, w in enumerate((name, edit, browse, status, info)):
                grid.addWidget(w, i, j)
            self.logs.append(edit)
            self.status.append(status)
            self.flicker.append(info)
        self.i0_box = QCheckBox("Normalize by I0 incident intensity")
        self.i0_box.setChecked(settings["use_i0"])
        self.i0_box.setToolTip("Each frame (kymograph column, tracked heights) × mean(I0) / I0 of that frame, "
                               "to reduce frame-to-frame flicker from the incident beam")
        self.i0_box.toggled.connect(lambda _: self.update_info())
        layout = QVBoxLayout(box)
        layout.addLayout(grid)
        layout.addWidget(self.i0_box)
        layout.addWidget(note("The log is found in the recording folder (<run>/<run>.log) or the image folder. "
                              "Flicker = frame-to-frame jitter of the kymograph column totals:\nRMS of the "
                              "differences of log(total) between consecutive kept frames / √2. Slow changes "
                              "(contraction, stretch) hardly count."))
        return box

    def between_box(self, settings):
        box = QGroupBox("Between sequence alignment")
        self.method = QComboBox()
        for key, text in BETWEEN:
            self.method.addItem(text, key)
        self.method.setCurrentIndex(max(self.method.findData(settings["method"]), 0))
        self.method.currentIndexChanged.connect(lambda _: self.update_info())
        self.frames_edit = QLineEdit(settings["frames"])
        self.frames_edit.setPlaceholderText("empty = all frames except the dropped ones")
        self.frames_edit.setToolTip("Frames (from 0) whose mean profiles set the scale factors; 2-20 (default) = "
                                    "the frames before the stimulus; empty = all frames except the dropped ones "
                                    "(dropped frames are always skipped)")
        self.frames_edit.editingFinished.connect(self.update_info)
        self.between_info = QLabel()
        self.between_info.setTextFormat(Qt.RichText)
        self.between_info.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.between_info.setMinimumWidth(480)
        form = QFormLayout()
        form.addRow("Align by", self.method)
        form.addRow("Frames used", self.frames_edit)
        form.addRow(note("Least squares: log10 of the mean 20 px meridional (r 50–599 px) and equatorial\n"
                         "(r 50–329 px) profiles, each projection weighs half, peak weights at M3, M6, I1,0,\n"
                         "I1,1. Backgrounds: hull or fit as set in Background…, of the mean profile.\n"
                         "Scale factors have geometric mean 1. The equatorial strip is read from the images\n"
                         "once (equator_w<W>_g1.npy beside the kymograph)."))
        row = QHBoxLayout(box)
        row.addLayout(form, 1)
        row.addWidget(self.between_info, 1)
        return box

    def pick_log(self, r, edit):
        start = edit.text() or os.path.dirname(os.path.normpath(r.qf))
        path, _ = QFileDialog.getOpenFileName(self, f"Beamline log of {r.label}", start,
                                              "Log files (*.log);;All files (*)")
        if path:
            edit.setText(path)
            self.update_info()

    # ---------------------------------------------------------------- information

    def settings(self):
        return dict(logs={r.npy: e.text().strip() for r, e in zip(self.recs, self.logs)},
                    use_i0=self.i0_box.isChecked(), method=self.method.currentData(),
                    frames=self.frames_edit.text().strip())

    def compute(self):
        s = self.settings()
        QApplication.setOverrideCursor(Qt.WaitCursor)  # the first between-sequence run reads the images
        try:
            return s, plan(self.recs, [s["logs"][r.npy] for r in self.recs], s["use_i0"], s["method"],
                           s["frames"], load_params())
        finally:
            QApplication.restoreOverrideCursor()

    def update_info(self):
        s, self.plan = self.compute()
        self.planned = s  # the settings self.plan is for
        for w, status, info in zip(self.plan.within, self.status, self.flicker):
            status.setText(w.status)
            text = change_text(w.before, w.after, "Flicker")
            if not text:
                info.setText(f"<span style='color:grey'>flicker {w.before:.2f}%</span>")
            elif s["use_i0"]:
                info.setText(text)
            else:
                info.setText(f"<span style='color:{OFF}'>if on: </span>" + text)
        self.between_info.setText(self.between_text(self.plan.between))

    def between_text(self, b):
        if b is None:
            return "<span style='color:grey'>No between-sequence normalization.</span>"
        if isinstance(b, str):
            return f"<span style='color:{BAD}'>Cannot align: {b}</span>"
        rows = "".join(
            f"<tr><td style='color:{r.color}'>{r.label}</td><td align='right'>&nbsp;× {s:.3f}</td>"
            + (f"<td align='right' style='color:grey'>&nbsp;bg {m:,.0f}</td>" if b.metric is not None else "")
            + "</tr>" for r, s, m in zip(self.recs, b.scales, b.metric if b.metric is not None else b.scales))
        spread = "".join(f"<br>{name}: " + change_text(b.before[key], b.after[key], "spread")
                         for key, name in (("mer", "Meridian (r 50–599 px)"), ("eq", "Equator (r 50–329 px)")))
        return (f"<b>Scale factors</b><table>{rows}</table>"
                f"<br><b>Spread of the mean log level between sequences</b>{spread}")

    # ---------------------------------------------------------------- apply

    def applied(self, s):
        """Whether the viewer already has the settings ``s`` (a log not chosen there: the one found)."""
        v = self.viewer.norm
        logs = all(s["logs"][r.npy] == (v["logs"].get(r.npy) or find_beamlog(r.qf) or "") for r in self.recs)
        return logs and all(s[key] == v[key] for key in ("use_i0", "method", "frames"))

    def save(self):
        """OK: apply the settings shown, if the viewer does not have them yet, and close."""
        s = self.settings()
        if not self.applied(s):
            if s != self.planned:  # a field changed without updating the information
                self.update_info()
            self.viewer.set_normalization(s, self.plan)
            save_params({"norm_i0": s["use_i0"], "norm_between": s["method"], "norm_frames": s["frames"]})
        self.accept()
