"""Gaussian fits of the tracked peaks, on a linear background fixed for the whole sequence.

Tracks whose median d lie within ``gauss_group_pct`` % of a neighbour's (chained: A-B-C is one
cluster even if A and C are further apart) are fitted together, as a sum of Gaussians on one
shared line:

    y(q) = a + b (q - q_c) + sum_i A_i exp(-(q - mu_i)^2 / (2 s_i^2))

over the cluster's d range padded by ``gauss_pad_pct`` % of d each side.  The clusters, their
windows and their lines (a, b) are set once: the line is fitted, with the Gaussians, to the
average of the resting frames, then kept while each frame's Gaussians are fitted.  The residuals
are weighted by the profile's local noise.  Each FWHM is kept within ``fwhm`` = (lo, hi) nm^-1 (0: no
bound; never below half a profile step, never above the window's span), so that a peak cannot
spread into the background under it.  Positions are q (nm^-1), so the FWHM is in nm^-1 and the
area (A s sqrt(2 pi)) in I nm^-1.
"""
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import peak_widths

FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))  # FWHM / sigma
ROOT_2PI = np.sqrt(2.0 * np.pi)


@dataclass
class ClusterFit:
    """One cluster's fit; per-peak arrays in the order of ``tracks`` (ascending q)."""
    tracks: tuple       # track indices
    a: float            # line: a + b (q - qc)
    b: float
    qc: float
    q_lo: float         # the window
    q_hi: float
    mu: np.ndarray      # centres (q)
    amp: np.ndarray     # heights above the line
    s: np.ndarray       # Gaussian sigma (q)
    ok: bool

    @property
    def fwhm(self):
        return FWHM * self.s

    @property
    def area(self):
        return self.amp * self.s * ROOT_2PI

    def line(self, q):
        return self.a + self.b * (np.asarray(q) - self.qc)

    def params(self):
        return np.concatenate([[self.a, self.b], np.column_stack([self.amp, self.mu, self.s]).ravel()])


def clusters(qs, group_pct):
    """Lists of indices into ``qs``, each in ascending q: neighbours (in d) whose d differ by at most
    ``group_pct`` % of the larger d are chained into one cluster."""
    qs = np.asarray(qs, dtype=float)
    order = np.argsort(qs)
    out = []
    for i in order:
        if out and (1.0 / qs[out[-1][-1]] - 1.0 / qs[i]) <= group_pct / 100.0 * (1.0 / qs[out[-1][-1]]):
            out[-1].append(int(i))
        else:
            out.append([int(i)])
    return out


def model(x, q):
    """a + b q + sum of the Gaussians, for the parameters [a, b, (A, mu, s) ...] (q relative to qc)."""
    g = x[2:].reshape(-1, 3)
    z = (q[None, :] - g[:, 1:2]) / g[:, 2:3]
    return x[0] + x[1] * q + (g[:, 0:1] * np.exp(-0.5 * z * z)).sum(axis=0)


def jacobian(x, q, w):
    """d model / d params, each row weighted by w (1 / sigma)."""
    g = x[2:].reshape(-1, 3)
    amp, s = g[:, 0:1], g[:, 2:3]
    z = (q[None, :] - g[:, 1:2]) / s
    e = np.exp(-0.5 * z * z)
    out = np.empty((len(q), len(x)))
    out[:, 0], out[:, 1] = 1.0, q
    out[:, 2::3] = e.T
    out[:, 3::3] = (amp * e * z / s).T
    out[:, 4::3] = (amp * e * z * z / s).T
    return out * w[:, None]


MIN_PAD_PX = 5  # the padding is never less than this many profile points (large d: few px per %)


class Bounded:
    """Change of variables keeping lo <= x <= hi for an unbounded solver: free (both bounds
    infinite), x = lo + p^2 (lower bound only) or x = lo + (hi - lo)(1 + sin p) / 2 (both)."""

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi
        self.free = ~np.isfinite(lo) & ~np.isfinite(hi)
        self.both = np.isfinite(lo) & np.isfinite(hi)
        self.low = np.isfinite(lo) & ~np.isfinite(hi)
        self.half = np.where(self.both, (hi - lo) / 2.0, 0.0)

    def x(self, p):
        return np.where(self.free, p, np.where(self.low, self.lo + p * p, self.lo + self.half * (1.0 + np.sin(p))))

    def dx(self, p):
        return np.where(self.free, 1.0, np.where(self.low, 2.0 * p, self.half * np.cos(p)))

    def p(self, x):
        x = np.clip(x, self.lo, self.hi)
        ratio = np.clip(np.divide(x - self.lo, self.half, out=np.ones_like(x), where=self.half > 0) - 1.0, -1, 1)
        p = np.where(self.free, x, np.where(self.low, np.sqrt(np.maximum(x - self.lo, 0.0)), np.arcsin(ratio)))
        return np.where(self.low & (p == 0.0), 1e-6, p)  # p = 0 is a flat direction of p^2


def window(centres, pad_pct, dq=0.0):
    """(q_lo, q_hi) of a cluster: its d range padded by pad_pct % of d each side, and by at least
    MIN_PAD_PX steps ``dq`` of the profile."""
    d = 1.0 / np.asarray(centres, dtype=float)
    pad = pad_pct / 100.0
    q_lo, q_hi = 1.0 / (d.max() * (1.0 + pad)), 1.0 / (d.min() * (1.0 - pad))
    return min(q_lo, 1.0 / d.max() - MIN_PAD_PX * dq), max(q_hi, 1.0 / d.min() + MIN_PAD_PX * dq)


def initial_sigma(y, i, dq, cap):
    """sigma estimated from the half-maximum width of the local maximum near index i (a few points
    either side), at most ``cap``."""
    near = slice(max(i - 3, 1), min(i + 4, len(y) - 1))
    j = near.start + int(np.argmax(y[near])) if near.stop > near.start else i
    width = 0.0
    if 0 < j < len(y) - 1 and y[j] > max(y[j - 1], y[j + 1], 0.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            width = float(peak_widths(y, [j], rel_height=0.5)[0][0]) * dq / FWHM
    return min(width, cap) if np.isfinite(width) and width > 0 else cap / 4.0


@dataclass
class Cluster:
    """Peaks fitted together, with their window; fixed for the whole sequence."""
    tracks: tuple  # ascending median q
    q_lo: float
    q_hi: float
    qc: float      # the line is a + b (q - qc)


def plan_clusters(tracks, median_q, group_pct, pad_pct, dq):
    """[Cluster] of the tracks from their median q over the sequence: neighbours within
    ``group_pct`` % of d chained together; each window their d range padded by ``pad_pct`` %."""
    median_q = np.asarray(median_q, dtype=float)
    out = []
    for idx in clusters(median_q, group_pct):
        c = median_q[idx]
        out.append(Cluster(tuple(int(tracks[i]) for i in idx), *window(c, pad_pct, dq), float(c.mean())))
    return out


def sigma_bounds(fwhm, dq, span):
    """(lo, hi) of a Gaussian's sigma: ``fwhm`` = (lo, hi) of its FWHM, 0 or None for no bound;
    at least half a profile step ``dq``, at most the window's ``span`` (and above lo)."""
    f_lo, f_hi = fwhm or (0.0, 0.0)
    lo = max(0.5 * dq, (f_lo or 0.0) / FWHM)
    hi = max(span, dq)
    if f_hi and f_hi > 0:
        hi = min(hi, f_hi / FWHM)
    return lo, max(hi, 1.5 * lo)


def fit_cluster(q, y, sigma, tracks, centres, q_lo, q_hi, qc, init=None, line=None, fwhm=None):
    """ClusterFit of the peaks at ``centres`` (ascending q) in the profile y(q) over the window
    [q_lo, q_hi].  ``line``: (a, b) of a fixed background line a + b (q - qc), or None to fit it too.
    ``init``: the params [a, b, (A, mu - qc, s) ...] of a previous fit (warm start), or None.
    ``fwhm``: (lo, hi) bounds of each FWHM in q (0 or None: unbounded; see sigma_bounds)."""
    centres = np.asarray(centres, dtype=float)
    inside = (q >= q_lo) & (q <= q_hi) & np.isfinite(y)
    n = len(centres)
    fixed = line is not None
    a0, b0 = line if fixed else (np.nan, np.nan)
    failed = ClusterFit(tuple(tracks), a0, b0, qc, q_lo, q_hi, centres.copy(),
                        np.full(n, np.nan), np.full(n, np.nan), False)
    if inside.sum() < (0 if fixed else 2) + 3 * n + 3:  # more points than parameters
        return failed
    qw, yw = q[inside] - qc, y[inside]
    w = 1.0 / np.maximum(sigma[inside], 1e-12)
    dq = float(np.median(np.diff(qw)))
    span = qw[-1] - qw[0]

    # bounds of the centres: half way to the neighbours, the window outside
    mu = centres - qc
    edges = np.concatenate([[q_lo - qc], (mu[1:] + mu[:-1]) / 2.0, [q_hi - qc]])
    mu_lo = np.clip(edges[:-1], qw[0], qw[-1])
    mu_hi = np.maximum(np.clip(edges[1:], qw[0], qw[-1]), mu_lo + 1e-9 * max(span, 1e-12))
    gaps = np.diff(mu)
    s_lo, s_hi = sigma_bounds(fwhm, dq, span)

    # the line is fitted as its values at the window's ends, both >= 0 (the profile is already
    # hull-subtracted: a negative line only lets a too-wide Gaussian stand on it)
    lo = [0.0, 0.0]
    hi = [np.inf, np.inf]
    for i in range(n):
        lo += [0.0, mu_lo[i], s_lo]
        hi += [np.inf, mu_hi[i], s_hi]
    lo, hi = np.array(lo), np.array(hi)

    if init is not None and len(init) == len(lo):
        x0 = np.array(init, dtype=float)
    else:
        if fixed:
            slope, base = b0, a0 + b0 * qw
        else:
            slope = (yw[-1] - yw[0]) / span if span > 0 else 0.0
            base = yw[0] + slope * (qw - qw[0])
        above = yw - base
        x0 = [float(np.interp(0.0, qw, base)), slope]
        for i in range(n):
            j = int(np.argmin(np.abs(qw - mu[i])))
            cap = min(span / 4.0, gaps[i - 1] if i > 0 else np.inf, gaps[i] if i < n - 1 else np.inf)
            x0 += [max(above[j], 0.0), mu[i], initial_sigma(above, j, dq, cap)]
        x0 = np.array(x0)
    if not fixed:  # (a, b) -> the line at the window's ends
        x0[:2] = x0[0] + x0[1] * qw[0], x0[0] + x0[1] * qw[-1]
    # Heights start at least at the local noise (warm starts too): at A = 0 the centre and width
    # do not change the model, the solver's steps along them run away (p ~ 1e19) and MINPACK's
    # relative xtol then stops the whole fit at once, the other peaks barely moved.
    near = np.abs(qw[None, :] - x0[3::3][:, None]).argmin(axis=1)
    x0[2::3] = np.maximum(x0[2::3], 1.0 / w[near])
    # and the doubly bounded parameters start just inside their bounds, where sin p is not flat
    both = np.isfinite(lo) & np.isfinite(hi)
    inner = np.where(both, 1e-3 * (hi - lo), 0.0)
    x0 = np.clip(x0, lo + inner, hi - inner)
    if fixed:  # as given: the bounds >= 0 are on a free line's end values, not on (a, b)
        x0[:2] = a0, b0

    # Fitted in units of order 1 (q in profile steps from qc, y over its range) by MINPACK's
    # Levenberg-Marquardt, the bounds kept by a change of variables: A = p^2, mu and s =
    # lo + (hi - lo)(1 + sin p) / 2.  A fixed line is kept out of the parameters.
    ys = max(float(np.ptp(yw)), 1e-12)
    # parameter = scaled parameter * scale; a free line's two are its end values (in units of ys)
    scale = np.array([ys, ys if not fixed else ys / dq] + [ys, dq, dq] * n)
    u, yu, wu = qw / dq, yw / ys, w * ys
    first = 2 if fixed else 0  # the parameters fitted: all, or the Gaussians'
    to = Bounded(lo[first:] / scale[first:], hi[first:] / scale[first:])
    head = x0[:2] / scale[:2]  # the fixed line, scaled
    # a free line: scaled (a, b) = ends_to_ab @ (value at u[0], value at u[-1])
    u0, du = u[0], max(u[-1] - u[0], 1e-12)
    ends_to_ab = np.array([[1.0 + u0 / du, -u0 / du], [-1.0 / du, 1.0 / du]])

    def full(p):
        x = to.x(p)
        if fixed:
            return np.concatenate([head, x])
        return np.concatenate([ends_to_ab @ x[:2], x[2:]])

    def jac(p):
        j = jacobian(full(p), u, wu)
        if fixed:
            j = j[:, 2:]
        else:
            j = np.column_stack([j[:, :2] @ ends_to_ab, j[:, 2:]])
        return j * to.dx(p)

    try:
        res = least_squares(lambda p: (model(full(p), u) - yu) * wu, to.p(x0[first:] / scale[first:]),
                            jac=jac, method="lm", max_nfev=400)
    except ValueError:
        return failed
    x = full(res.x)
    x[:2] *= (ys, ys / dq)  # scaled (a, b) -> (a, b)
    x[2:] *= scale[2:]
    if fixed:
        x[:2] = a0, b0
    g = x[2:].reshape(-1, 3)
    return ClusterFit(tuple(tracks), float(x[0]), float(x[1]), qc, q_lo, q_hi, g[:, 1] + qc,
                      g[:, 0].copy(), g[:, 2].copy(), bool(res.success))


def end_line(q, y, cl, n_end=3):
    """(a, b) of the straight line through the mean (clipped at 0) of the ``n_end`` outer points at
    each end of the window (the fallback when the resting profile cannot be fitted)."""
    inside = np.flatnonzero((q >= cl.q_lo) & (q <= cl.q_hi) & np.isfinite(y))
    if len(inside) < 2:
        return 0.0, 0.0
    ends = [inside[:n_end], inside[-n_end:]]
    (q1, y1), (q2, y2) = ((q[e].mean() - cl.qc, max(y[e].mean(), 0.0)) for e in ends)
    b = (y2 - y1) / (q2 - q1) if q2 > q1 else 0.0
    return float(y1 - b * q1), float(b)


def rest_lines(q, flat, sigma, plan, rest_q, fwhm=None):
    """[(a, b, fitted)] per Cluster of ``plan``: its line fitted, with its peaks' Gaussians, to the
    resting profile; ``rest_q``: {track: q at rest}.  fitted = False: the fit failed, the line is
    through the window's ends."""
    out = []
    for cl in plan:
        order = sorted(cl.tracks, key=lambda t: rest_q[t])
        fit = fit_cluster(q, flat, sigma, order, [rest_q[t] for t in order], cl.q_lo, cl.q_hi, cl.qc,
                          fwhm=fwhm)
        out.append((fit.a, fit.b, True) if fit.ok else (*end_line(q, flat, cl), False))
    return out


def fit_frame(q, flat, sigma, peaks, plan, lines, prev=None, fwhm=None):
    """[ClusterFit] of one profile: per Cluster of ``plan``, the Gaussians of its tracks found here
    (``peaks``: {track: q}) on its fixed line (``lines``: [(a, b, ...)]).  ``prev``: {tracks: params}
    of the previous frame (warm starts); ``fwhm``: (lo, hi) bounds of the FWHM.  Returns ([ClusterFit], {tracks: params} for the next frame)."""
    prev = prev or {}
    out, nxt = [], {}
    for cl, (a, b, *_) in zip(plan, lines):
        here = sorted((t for t in cl.tracks if t in peaks), key=lambda t: peaks[t])
        if not here:
            continue
        key, centres = tuple(here), [peaks[t] for t in here]
        init = prev.get(key)
        if init is not None:  # centres from this frame
            init = init.copy()
            init[3::3] = np.asarray(centres) - cl.qc
        fit = fit_cluster(q, flat, sigma, key, centres, cl.q_lo, cl.q_hi, cl.qc, init, (a, b), fwhm)
        if not fit.ok and init is not None:  # the warm start went astray: start afresh
            fit = fit_cluster(q, flat, sigma, key, centres, cl.q_lo, cl.q_hi, cl.qc, line=(a, b), fwhm=fwhm)
        out.append(fit)
        if fit.ok:
            x = fit.params()
            x[3::3] -= fit.qc
            nxt[key] = x
    return out, nxt


def curves(fit, q):
    """(q in the window, line, [component + line], sum) of one cluster, for drawing."""
    qq = q[(q >= fit.q_lo) & (q <= fit.q_hi)]
    if not fit.ok or qq.size == 0:
        return qq, None, [], None
    line = fit.line(qq)
    comps = [amp * np.exp(-0.5 * ((qq - mu) / s) ** 2) for amp, mu, s in zip(fit.amp, fit.mu, fit.s)]
    return qq, line, [line + c for c in comps], line + np.sum(comps, axis=0)
