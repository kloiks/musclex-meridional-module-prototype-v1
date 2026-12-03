"""The viewer's controls.  Rows that appear under several panels are linked copies, made by one object."""
from contextlib import contextmanager

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QSlider, QSpinBox, QStyle, QStyleOptionSlider, QToolButton, QVBoxLayout, QWidget)

HANDLE = 10  # slider handle width (px)
SLIDER_STYLE = """
QSlider { max-height: 14px; }
QSlider::groove:horizontal { height: 4px; background: #d5d9de; border-radius: 2px; }
QSlider::sub-page:horizontal { height: 4px; background: #8ab4f8; border-radius: 2px; }
QSlider::handle:horizontal { width: %dpx; margin: -4px 0; border-radius: 5px; background: #1a73e8; }
""" % HANDLE
STEPS = (("<<", -2), ("<", -1), (">", 1), (">>", 2))  # button, groups moved


@contextmanager
def busy(parent, text):
    """A small window showing ``text`` (and a busy cursor) while the block runs."""
    window = QDialog(parent, Qt.Dialog | Qt.CustomizeWindowHint | Qt.WindowTitleHint)
    window.setWindowTitle("Please wait")
    window.setModal(True)
    label = QLabel(text)
    label.setMargin(16)
    QVBoxLayout(window).addWidget(label)
    window.show()
    QApplication.setOverrideCursor(Qt.WaitCursor)
    for _ in range(3):  # let the window paint before the work blocks the event loop
        QApplication.processEvents()
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()
        window.close()
        window.deleteLater()


def canvas(height, constrained=True):
    """constrained=False: the figure places its axes itself (plots.time_axes)."""
    c = FigureCanvasQTAgg(Figure(layout="constrained" if constrained else None))
    c.setMinimumHeight(height)
    return c


def make_row(*items):
    """A row of widgets; a string becomes a label and None a stretch."""
    row = QHBoxLayout()
    row.setContentsMargins(6, 0, 6, 0)
    for item in items:
        if item is None:
            row.addStretch()
        else:
            row.addWidget(QLabel(item) if isinstance(item, str) else item)
    return row


def make_button(text, slot):
    b = QPushButton(text)
    b.clicked.connect(lambda: slot())
    return b


def make_edit(placeholder, entered):
    """A narrow field; ``entered`` is called on Enter."""
    edit = QLineEdit(placeholderText=placeholder)
    edit.setMaximumWidth(90)
    edit.returnPressed.connect(lambda: entered())
    return edit


def make_combo(items):
    combo = QComboBox()
    combo.addItems(items)
    return combo


def number(edit):
    """The number typed in a field, or None."""
    try:
        return float(edit.text())
    except ValueError:
        return None


class ClickSlider(QSlider):
    """Horizontal slider that jumps to the clicked point (then drags) instead of paging."""

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            opt = QStyleOptionSlider()
            self.initStyleOption(opt)
            groove = self.style().subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self)
            handle = self.style().subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, self)
            x = event.position().toPoint().x()
            if not handle.contains(event.position().toPoint()):
                self.setValue(QStyle.sliderValueFromPosition(
                    self.minimum(), self.maximum(), x - groove.x() - handle.width() // 2,
                    max(1, groove.width() - handle.width())))
        super().mousePressEvent(event)


class TimeRow(QWidget):
    """A time slider whose groove lies under the time panels above it (``span(width)``: its (x0, x1)
    in this row, or None: a plain row), with the step buttons left of it and the time right of it."""

    def __init__(self, slider, before, after, span):
        super().__init__()
        self.slider, self.before, self.after, self.span = slider, before, after, span
        for w in [slider] + before + after:
            w.setParent(self)
        self.setFixedHeight(max(w.sizeHint().height() for w in before + after) + 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.place()

    def place(self):
        w, h = self.width(), self.height()
        left = sum(b.sizeHint().width() + 2 for b in self.before)
        span = self.span(w)
        x0, x1 = (int(round(x)) for x in span) if span else (left + 8, w - 90)
        x0, x1 = max(x0, left + HANDLE // 2), max(x1, x0 + 20)
        sh = min(self.slider.sizeHint().height(), h)
        self.slider.setGeometry(x0 - HANDLE // 2, (h - sh) // 2, x1 - x0 + HANDLE, sh)
        x = x0 - HANDLE // 2 - 2
        for b in reversed(self.before):
            bw, bh = b.sizeHint().width(), b.sizeHint().height()
            x -= bw
            b.setGeometry(x, (h - bh) // 2, bw, bh)
            x -= 2
        x = x1 + HANDLE // 2 + 2
        for b in self.after:
            bw, bh = max(b.sizeHint().width(), 80 if isinstance(b, QLabel) else 0), b.sizeHint().height()
            b.setGeometry(x, (h - bh) // 2, bw, bh)
            x += bw + 2


class TimeSliders(QObject):
    """Time sliders (value = frame); moving one moves the others.  Each slider reaches as far beyond
    the first and last frames as the time panels do (plots.time_xlim), so its handle sits under the
    time line; it stops at the first and last frames."""
    moved = Signal(int)    # new value
    stepped = Signal(int)  # groups to move

    def __init__(self, span=lambda width: None):
        """span: (x0, x1) of the time panels in a row ``width`` wide, or None."""
        super().__init__()
        self.span, self.last = span, 0
        self.sliders, self.labels, self.rows = [], [], []

    def new_row(self):
        slider, label = ClickSlider(Qt.Horizontal), QLabel()
        slider.setStyleSheet(SLIDER_STYLE)
        slider.valueChanged.connect(self.slide)
        self.sliders.append(slider)
        self.labels.append(label)
        buttons = [self.step_button(text, n) for text, n in STEPS]
        row = TimeRow(slider, [QLabel("time")] + buttons[:2], buttons[2:] + [label], self.span)
        self.rows.append(row)
        return row

    def place(self):
        """Put the sliders under the time panels again (after the layout of the panels changed)."""
        for row in self.rows:
            row.place()

    def step_button(self, text, n):
        b = QToolButton(text=text, autoRaise=True)
        b.setToolTip(f"{'back' if n < 0 else 'forward'} {abs(n)} group{'s' * (abs(n) > 1)} at the grouping scale")
        b.clicked.connect(lambda: self.stepped.emit(n))
        return b

    def slide(self, value):
        value = min(max(value, 0), self.last)
        self.set(value)
        self.moved.emit(value)

    def set(self, value, last=None, pad=0):
        """Move every slider without a signal; ``last``: the last frame, ``pad``: frames of room each side."""
        if last is not None:
            self.last = last
        for s in self.sliders:
            with QSignalBlocker(s):
                if last is not None:
                    s.setRange(-pad, last + pad)
                s.setValue(value)

    def move(self, frames):
        self.slide(self.sliders[0].value() + frames)

    def set_text(self, text):
        for label in self.labels:
            label.setText(text)


class GroupingBoxes(QObject):
    """Linked copies of the grouping scale box: choosing in one chooses in all."""
    changed = Signal()

    def __init__(self, tip):
        super().__init__()
        self.tip, self.boxes = tip, []

    def new_box(self):
        box = QComboBox()
        box.setToolTip(self.tip)
        if self.boxes:
            box.addItems([self.boxes[0].itemText(i) for i in range(self.boxes[0].count())])
            box.setCurrentText(self.boxes[0].currentText())
        box.currentTextChanged.connect(self.pick)
        self.boxes.append(box)
        return box

    def items(self):
        """A label and a new linked box, for a row."""
        return QLabel("Grouping scale"), self.new_box()

    def pick(self, text):
        for box in self.boxes:
            with QSignalBlocker(box):
                box.setCurrentText(text)
        self.changed.emit()

    def set_options(self, options, keep, preferred=None):
        """Offer ``options`` (texts); keep the current one if asked and offered, else ``preferred``
        if offered, else the first."""
        current = self.boxes[0].currentText()
        choice = (current if keep and current in options else
                  preferred if preferred in options else options[0])
        for box in self.boxes:
            with QSignalBlocker(box):
                box.clear()
                box.addItems(options)
                box.setCurrentText(choice)

    @property
    def value(self):
        return int(self.boxes[0].currentText() or 1)


class RangeRows(QObject):
    """The d range of some panels (Enter or "Apply range"; "Show whole" clears it) and the scale and
    range of their projections' x axis (Enter or "Apply" fixes it; "Auto", or changing the scale, fits
    it again and shows the fitted range)."""
    changed = Signal()

    def __init__(self, default=("", "")):
        """``default``: the texts of the d range (nm) at the start; empty = whole."""
        super().__init__()
        self.ranges, self.units, self.scales, self.xranges = [], [], [], []
        self.default = default
        self.range = None  # (from, to, unit) applied; None: whole
        self.xlim = None   # None: fitted

    def new_row(self, projection):
        items = self.range_items()
        return make_row(*items, None, *self.x_items()) if projection else make_row(*items)

    def range_items(self):
        unit = make_combo(["d (nm)", "px"])
        unit.currentTextChanged.connect(lambda text: [u.setCurrentText(text) for u in self.units])
        lo = make_edit("radius from", lambda: self.apply_range(lo, hi))
        hi = make_edit("radius to", lambda: self.apply_range(lo, hi))
        self.ranges.append((lo, hi))
        self.units.append(unit)
        self.fill_range(*self.default)
        return ("Range", lo, "to", hi, unit, make_button("Apply range", lambda: self.apply_range(lo, hi)),
                make_button("Show whole", self.clear_range))

    def x_items(self):
        scale = make_combo(["linear", "log"])
        scale.currentTextChanged.connect(self.set_scale)
        lo = make_edit("x from", lambda: self.apply_x(lo, hi))
        hi = make_edit("x to", lambda: self.apply_x(lo, hi))
        self.scales.append(scale)
        self.xranges.append((lo, hi))
        return ("projections x", scale, "from", lo, "to", hi, make_button("Apply", lambda: self.apply_x(lo, hi)),
                make_button("Auto", lambda: self.set_xlim(None)))

    def apply_range(self, lo, hi):
        """Copy one row's d range to every row."""
        self.set_range(lo.text(), hi.text())

    def clear_range(self):
        self.set_range("", "")

    def set_range(self, a, b):
        self.fill_range(a, b)
        self.changed.emit()

    def fill_range(self, a, b):
        """Put the texts in every row and apply them (whole, if one is not a number)."""
        for edits in self.ranges:
            for edit, text in zip(edits, (a, b)):
                edit.setText(text)
        lo, hi = (number(edit) for edit in self.ranges[0])
        self.range = None if lo is None or hi is None else (lo, hi, self.units[0].currentText())

    @property
    def log(self):
        return self.scales[0].currentText() == "log"

    def set_scale(self, text):
        for scale in self.scales:
            with QSignalBlocker(scale):
                scale.setCurrentText(text)
        self.set_xlim(None)

    def apply_x(self, lo, hi):
        """The typed x range, or auto if it is unusable on the current scale."""
        a, b = number(lo), number(hi)
        usable = a is not None and b is not None and a < b and (a > 0 or not self.log)
        self.set_xlim((a, b) if usable else None)

    def set_xlim(self, lim):
        self.xlim = lim
        if lim is not None:
            self.show_xlim(lim)
        self.changed.emit()

    def show_xlim(self, lim):
        for lo, hi in self.xranges:
            lo.setText(f"{lim[0]:.4g}")
            hi.setText(f"{lim[1]:.4g}")


class ContrastRow(QObject):
    """Kymograph intensity scale (log(1+I) or counts) and cutoffs in that scale, as on the
    colorbar: values at or below "min" are white, at or above "max" black.  An empty field is
    automatic (per-recording percentile)."""
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.scale = make_combo(["log(1+I)", "counts"])
        self.scale.currentTextChanged.connect(self.convert)
        self.lo, self.hi = (make_edit("auto", self.changed.emit) for _ in range(2))
        self.row = make_row("Kymograph intensity", self.scale, "min", self.lo, "to max", self.hi,
                            make_button("Apply", self.changed.emit), make_button("Auto", self.clear), None)

    @property
    def counts(self):
        return self.scale.currentText() == "counts"

    def clear(self):
        self.lo.clear()
        self.hi.clear()
        self.changed.emit()

    def convert(self, _text):
        """Convert any typed cutoffs to the new scale."""
        for edit in (self.lo, self.hi):
            v = number(edit)
            if v is not None:
                edit.setText(f"{np.expm1(v) if self.counts else np.log1p(max(v, 0.0)):.4g}")
        self.changed.emit()

    def limits(self, auto):
        """(vmin, vmax): the typed cutoffs, each falling back to its automatic value."""
        lo, hi = (a if number(edit) is None else number(edit) for edit, a in zip((self.lo, self.hi), auto))
        return (lo, hi) if lo < hi else tuple(auto)


class SmoothingRow(QObject):
    """A window (frames) that smooths one panel's lines over time; 1 = off."""
    changed = Signal()

    def __init__(self, label, note, value):
        super().__init__()
        self.box = QSpinBox(minimum=1, maximum=101, value=value, suffix=" frames")
        self.box.setSpecialValueText("off")
        self.box.setKeyboardTracking(False)
        self.box.setToolTip("Moving mean over this many frames, separately on each side of "
                            f"excluded frames.\nOnly the plotted lines change; {note}.")
        self.box.valueChanged.connect(lambda _: self.changed.emit())
        self.row = make_row(label, self.box, None)

    @property
    def window(self):
        return self.box.value()

    @property
    def note(self):
        """For the panel's title."""
        return f" (mean of {self.window} frames)" if self.window > 1 else ""
