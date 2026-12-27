"""The split-spectrum screen's slow steps, done faster: `split_spectrum`'s `fast=True`.

On the cells of a long strip (10^7 of them and more) the screen's time goes into three things: SNAPHU on the low-passed
residual, a 3 x 3 `nanmedian` cell by cell, and separable filters hundreds of taps long. Here:

- `unwrap_smooth`: SNAPHU works only in windows around the few places where the wrapped steps of a smooth phase do not
  add up. Everywhere else they are added up, which gives SNAPHU's whole cycles. Where that does not work out, SNAPHU
  unwraps the whole grid after all.
- `nanmedian3`: the median over whole arrays, the same values bit for bit.
- `correlate1d`, `convolve1d`, `gaussian_filter`: `scipy.ndimage`'s, through Fourier transforms where the kernel is
  long, the same values to rounding. They take scipy's arguments, so a filter can be handed either module.
"""

import os
import sys
import threading
from contextlib import contextmanager

import numpy as np
from scipy import fft, ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

# Taps up to which scipy's own correlation is as fast.
_SHORT_KERNEL = 24
# Cells that SNAPHU's windows reach beyond a singularity or a cut at first.
_MARGIN = 48
# Every how many cells SNAPHU looks for the way of the long cuts.
_COARSE = 3
# Windows over more than this share of the grid save nothing: SNAPHU then takes the whole grid.
_MAX_SHARE = 0.5


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
def _outside(n, k):
    """The weight of the kernel `k` that falls before the first and after the last of `n` samples, at each of them."""
    r = k.size // 2
    c = np.concatenate([[0.0], np.cumsum(k)])
    i = np.arange(n)
    return c[np.clip(r - i, 0, k.size)], c[-1] - c[np.clip(r + n - i, 0, k.size)]


def correlate1d(a, k, axis=-1, mode="reflect"):
    """`scipy.ndimage.correlate1d` with a kernel of odd length, for the modes `constant` (zeros), `nearest` and
    `reflect`."""
    a, k = np.asarray(a, float), np.asarray(k, float)
    if k.size % 2 == 0 or mode not in ("constant", "nearest", "reflect"):
        raise ValueError(f"an odd kernel and mode constant, nearest or reflect, not {k.size} taps and {mode!r}")
    n, r = a.shape[axis], k.size // 2
    if k.size <= _SHORT_KERNEL or (mode == "reflect" and r > n):
        return ndimage.correlate1d(a, k, axis=axis, mode=mode)
    inner = [slice(None)] * a.ndim
    if mode == "reflect":
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        inner[axis] = slice(r, r + n)
        return correlate1d(np.pad(a, pad, mode="symmetric"), k, axis=axis, mode="constant")[tuple(inner)]
    line = [1] * a.ndim
    line[axis] = -1
    cut = max(r - (n - 1), 0)                                  # taps that no two samples are far enough apart for
    q = k[cut:k.size - cut]
    m = fft.next_fast_len(n + q.size - 1, real=True)
    f = fft.rfft(a, m, axis=axis)
    f *= fft.rfft(q[::-1], m).reshape(line)
    inner[axis] = slice(q.size // 2, q.size // 2 + n)
    out = fft.irfft(f, m, axis=axis)[tuple(inner)]
    if mode == "nearest":
        before, after = _outside(n, k)
        out += np.take(a, [0], axis) * before.reshape(line) + np.take(a, [-1], axis) * after.reshape(line)
    return out


def convolve1d(a, k, axis=-1, mode="reflect"):
    """`scipy.ndimage.convolve1d`, as `correlate1d`."""
    return correlate1d(a, np.asarray(k)[::-1], axis=axis, mode=mode)


def gaussian_filter(a, sigma, mode="reflect"):
    """`scipy.ndimage.gaussian_filter` with one `sigma` for every axis (cut at 4 sigma, as there)."""
    r = int(4.0 * float(sigma) + 0.5)
    k = np.exp(-0.5 / (sigma * sigma) * np.arange(-r, r + 1) ** 2)
    k /= k.sum()
    for axis in range(np.ndim(a)):
        a = correlate1d(a, k, axis=axis, mode=mode)
    return a


def nanmedian3(x, rows=256):
    """The `nanmedian` over 3 x 3 cells, nothing beyond the edges: `generic_filter(x, np.nanmedian, size=3,
    mode="constant", cval=np.nan)`."""
    h, w = x.shape
    p = np.pad(x, 1, constant_values=np.nan)
    out = np.empty((h, w))
    for a in range(0, h, rows):
        b = min(a + rows, h)
        v = np.stack([p[a + i:b + i, j:w + j] for i in range(3) for j in range(3)])
        n = (~np.isnan(v)).sum(axis=0)
        v.sort(axis=0)                                         # NaN goes last
        lo = np.take_along_axis(v, np.maximum((n - 1) // 2, 0)[None], 0)[0]
        hi = np.take_along_axis(v, np.maximum(n // 2, 0)[None], 0)[0]
        out[a:b] = np.where(n == 0, np.nan, np.where(n % 2 == 1, lo, (lo + hi) / 2))
    return out


# ---------------------------------------------------------------------------
# Unwrapping
# ---------------------------------------------------------------------------
_report = threading.Lock()
_dropping = {"calls": 0, "kept": None}


@contextmanager
def _no_report():
    """SNAPHU writes its report to the process's standard output: dropped here, one per window would be dozens. The
    output is the whole process's, so the first thread to come drops it and the last to go gives it back."""
    with _report:
        if _dropping["calls"] == 0:
            sys.stdout.flush()
            _dropping["kept"] = os.dup(1)
            none = os.open(os.devnull, os.O_WRONLY)
            os.dup2(none, 1)
            os.close(none)
        _dropping["calls"] += 1
    try:
        yield
    finally:
        with _report:
            _dropping["calls"] -= 1
            if _dropping["calls"] == 0:
                os.dup2(_dropping["kept"], 1)
                os.close(_dropping["kept"])


def _turns(phase):
    """The whole cycles in the steps of a wrapped phase, to the cell below and to the one on the right: a step less its
    turns is the wrapped step."""
    return [np.rint(np.diff(phase, axis=ax) / (2.0 * np.pi)).astype(np.int8) for ax in (0, 1)]


def _cycles(phase, unwrapped):
    return np.rint((unwrapped - phase) / (2.0 * np.pi)).astype(np.int32)


def _wider(box, margin, shape):
    """A window (first row, end, first column, end, margin) with `margin` cells more on every side, as far as the grid
    goes."""
    y, v, x, w = box[:4]
    return max(y - margin, 0), min(v + margin, shape[0]), max(x - margin, 0), min(w + margin, shape[1]), margin


def _joined(boxes):
    """The windows, those that touch as one."""
    out = []
    for b in boxes:
        while True:
            hit = next((o for o in out if o[0] <= b[1] and b[0] <= o[1] and o[2] <= b[3] and b[2] <= o[3]), None)
            if hit is None:
                break
            out.remove(hit)
            b = min(b[0], hit[0]), max(b[1], hit[1]), min(b[2], hit[2]), max(b[3], hit[3]), max(b[4], hit[4])
        out.append(b)
    return out


def _add_up(steps, on):
    """The whole cycles of the cells of `on` from those of the `steps` between neighbours (to the cell below, to the
    one on the right), 0 at the first cell of each connected piece; None if two ways between two cells give different
    sums."""
    n = int(on.sum())
    at = np.full(on.shape, -1, np.int32)
    at[on] = np.arange(n, dtype=np.int32)
    a, b, k = [], [], []
    for p, q, s in ((at[:-1], at[1:], steps[0]), (at[:, :-1], at[:, 1:], steps[1])):
        both = (p >= 0) & (q >= 0)
        a.append(p[both])
        b.append(q[both])
        k.append(s[both])
    a, b, k = np.concatenate(a), np.concatenate(b), np.concatenate(k).astype(np.int64)

    # Cells joined by steps without a cycle are one patch; the other steps say how the patches differ.
    def pieces(p, q, size):
        return connected_components(coo_matrix((np.ones(p.size, bool), (p, q)), (size, size)), directed=False)

    flat = k == 0
    m, patch = pieces(a[flat], b[flat], n)
    p, q, k = patch[a[~flat]], patch[b[~flat]], k[~flat]
    if (p == q).any():
        return None
    # One walk over all patches, from an extra node beside the first patch of each connected piece.
    first = np.unique(pieces(p, q, m)[1], return_index=True)[1]
    step = dict(zip(zip(p.tolist(), q.tolist()), k.tolist()))
    step.update(zip(zip(q.tolist(), p.tolist()), (-k).tolist()))
    links = coo_matrix((np.ones(p.size + first.size, bool), (np.r_[p, np.full(first.size, m)], np.r_[q, first])),
                       (m + 1, m + 1)).tocsr()
    order, before = breadth_first_order(links, m, directed=False)
    c = [0] * (m + 1)
    for i, j in zip(order[1:].tolist(), before[order[1:]].tolist()):
        c[i] = c[j] + step.get((j, i), 0)
    c = np.array(c, np.int32)
    if (c[q] - c[p] != k).any():
        return None
    out = np.zeros(on.shape, np.int32)
    out[on] = c[patch]
    return out


def unwrap_smooth(phase, snaphu, mask=None):
    """Unwrap a smooth wrapped phase (radians, no NaN) as `snaphu(phase, mask)` does, in a fraction of the time.

    A low-passed phase has a few singularities, loops of 2 x 2 cells whose wrapped steps add up to a cycle. Away from
    them and from the cuts between them the steps are the wrapped ones and SNAPHU has nothing to decide. So it works
    here in windows around the singularities; over a whole grid, or where that is not enough, also along the cuts that a
    run on every third cell finds. A window that a cut runs out of is made wider. Then all steps are added up. Where the
    windows come to cover half of the grid, or two ways between two cells give different sums, SNAPHU unwraps the whole
    grid after all.

    A cut can run a cell to the side of the one SNAPHU makes on the whole grid where both cost the same.

    `mask`: the cells to unwrap, as SNAPHU's (default all). The others keep their wrapped phase, and each connected
    piece of the mask has whole cycles of its own. Without a mask the first cell has SNAPHU's value, 0 to 2 pi.
    """
    on = np.ones(phase.shape, bool) if mask is None else np.asarray(mask, bool)
    turns = _turns(phase)
    loops = turns[1][:-1] + turns[0][:, 1:] - turns[1][1:] - turns[0][:, :-1]
    odd = np.zeros(phase.shape, bool)
    odd[:-1, :-1] = (loops != 0) & on[:-1, :-1] & on[:-1, 1:] & on[1:, :-1] & on[1:, 1:]
    if not on.any() or min(phase.shape) < 2 * _MARGIN and odd.any():            # a window would span the grid
        return snaphu(phase, mask)

    def solve(cells):
        near = ndimage.label(ndimage.binary_dilation(cells, np.ones((3, 3)), _COARSE - 1))[0]
        boxes = _joined([_wider((y.start, y.stop, x.start, x.stop), _MARGIN, phase.shape)
                         for y, x in ndimage.find_objects(near)])
        steps, solved = [-t for t in turns], set()
        while not solved.issuperset(boxes):
            if sum((v - y) * (w - x) for y, v, x, w, _ in boxes) > _MAX_SHARE * phase.size:
                return None
            for i, box in enumerate(boxes):
                if box in solved:
                    continue
                y, v, x, w, margin = box
                p, o = phase[y:v, x:w], on[y:v, x:w]
                if o.any():
                    with _no_report():
                        n = _cycles(p, snaphu(p, None if o.all() else o))
                    down, right = np.diff(n, axis=0), np.diff(n, axis=1)
                    # A cut runs out of the window where it passes between two cells of an edge that is not the grid's.
                    cut_down = (down + turns[0][y:v - 1, x:w]) * (o[1:] & o[:-1])
                    cut_right = (right + turns[1][y:v, x:w - 1]) * (o[:, 1:] & o[:, :-1])
                    if (y > 0 and cut_right[0].any() or v < phase.shape[0] and cut_right[-1].any()
                            or x > 0 and cut_down[:, 0].any() or w < phase.shape[1] and cut_down[:, -1].any()):
                        boxes[i] = _wider(box, margin, phase.shape)[:4] + (2 * margin,)
                        continue
                    steps[0][y:v - 1, x:w], steps[1][y:v, x:w - 1] = down, right
                solved.add(box)
            boxes = _joined(boxes)
        return _add_up(steps, on)

    def along_cuts():
        s = np.s_[_COARSE // 2::_COARSE, _COARSE // 2::_COARSE]
        p, o = phase[s], on[s]
        with _no_report():
            n = _cycles(p, snaphu(p, None if o.all() else o))
        cells = odd.copy()
        for ax, t in enumerate(_turns(p)):
            both = o[1:] & o[:-1] if ax == 0 else o[:, 1:] & o[:, :-1]
            y, x = np.nonzero((np.diff(n, axis=ax) + t != 0) & both)
            for d in (0, 1):
                cells[s[0].start + _COARSE * (y + d * (ax == 0)), s[1].start + _COARSE * (x + d * (ax == 1))] = True
        return cells

    c = solve(odd) if mask is not None or not odd.any() else None
    if c is None:
        c = solve(along_cuts())
    if c is None:
        return snaphu(phase, mask)
    if mask is None and phase.flat[0] < 0:
        c += 1
    return phase + 2.0 * np.pi * c
