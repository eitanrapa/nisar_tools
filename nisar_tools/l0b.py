"""Pulse timing of NISAR L0B (RRSD) granules: the check ISCE3 does not make.

An L0B tags every echo with the UTC transmit time of its pulse (`UTCtime`),
numbers the pulses (`rangeLineIndex`) and carries the commanded
pulse-repetition intervals (`PRISequence`, cycled: the dither table of a
dithered mode). ISCE3 v0.25.16 focuses with `UTCtime` as given and takes the
PRF as `(N - 1) / (t_last - t_first)`, so two defects of delivered L0Bs pass
straight into the RSLC:

- **slips**: a run of echoes tagged with the previous (or next) pulse's transmit
  time. That stretch of the image lands one pulse early (late): about 3.5 m along
  track, and ~3 rad of carrier phase in an interferogram that crosses it;
- **time-scale errors**: a run of tags squeezed or stretched in time. The PRF
  derived from the whole datatake is then wrong, and every frame focused from it
  is defocused and misplaced, even where its own tags are right.

`pulse_timing` fits the dither table to the tags and classifies every echo. Not
one tag has to be right: the echoes say which interval of the table each pulse
used (`tx_leakage_phase`), and a wrong tag is still the time of a real pulse, so
the tags together say when. `timing_report` places what it finds in an RSLC's
zero-Doppler time, and gives the one-pulse azimuth shift that
`geocode_rslc(azimuth_shift=)` corrects a slip with.

ISCE3 v0.25.16 also leaves the first data-window segment of every datatake out
of the RSLC's valid samples, though it focuses its echoes: `masked_segments`
finds such segments, and `TimingReport.repair_mask` restores them.

The L0B processor starts each band's slant-range axis at the file's earliest
receive window, which is not where the band's samples start, so band B's
echoes are placed up to 21.9 m too far. `range_offset` reads the error from
the windows, and `range_report` places it in an RSLC, for
`geocode_rslc(range_shift=)`.
"""

import dataclasses
import warnings
from pathlib import Path

import numpy as np

from . import radar

RRSD = "science/LSAR/RRSD"
#: The radar's clock (Hz): receive windows, pulse intervals and every band's samples are whole counts of it.
CLOCK_HZ = 240e6
#: A band's samples in each line start this many clocks after its receive window opens, less one sample.
WINDOW_LATENCY = 5
#: Where the L0B processor starts each band's slant-range axis after the earliest receive window's opening, modulo the
#: band's sample (clocks), by radar mode: the chirps of bands A and B (clocks). The same in every L0B checked of these
#: modes (processors r05.02 and r05.03); band A's 48 MHz samples fall on every window opening, so it needs none.
AXIS_PHASE = {(7848, 1056): {"B": 10.1351}, (4944, 1056): {"A": 3.135, "B": 34.1351}}
#: A tag this close (s) to its fitted table time counts as consistent.
TOLERANCE = 10e-6
#: Only tags this close (s) to the first fit, then to the second, refine it: a consistent tag can still be microseconds
#: off (the echo before a slip, on delivered L0Bs), where a pulse's true time follows the table to about a nanosecond.
REFIT_TOLERANCES = 1e-6, 1e-7

CONSISTENT, EARLY, LATE, INCONSISTENT, RELABELLED = 0, -1, 1, 2, 3
KIND_NAMES = {CONSISTENT: "consistent", EARLY: "previous pulse's time",
              LATE: "next pulse's time", INCONSISTENT: "inconsistent",
              RELABELLED: "time of another pulse"}


def _decode(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def _open(source):
    """`(h5py.File or group, close_after, name)` for a path, an http(s) URL or an open file."""
    import h5py

    if isinstance(source, (h5py.File, h5py.Group)):
        return source, False, Path(str(source.file.filename)).stem
    text = str(source)
    if text.startswith(("http://", "https://")):
        from ._earthdata import RangeFile

        return h5py.File(RangeFile(text), "r"), True, Path(text.split("?", 1)[0]).stem
    return h5py.File(text, "r"), True, Path(text).stem


def _table_times(k, table, phase):
    """Times of pulses `k` (counted from the first) under the cycled table, starting at its `phase`."""
    reps = int(k.max() // table.size) + 4
    cum = np.concatenate([[0.0], np.cumsum(np.tile(table, reps))])
    return cum[k + phase] - cum[phase]


class UnanchoredTags(ValueError):
    """Nothing gives the phase of an L0B's commanded pulse sequence: no run of its tags follows it long enough.

    Tags alone cannot time such an L0B. With the phase from its echoes (`tx_leakage_phase`) or its sub-swath limits
    (`tx_gap_phase`) they can, even when every one of them is wrong.
    """


def _clock_rate(utc, clock):
    """How fast UTC runs against the radar's clock, less one, from the two times every tag carries.

    A wrong tag is wrong in both, so any two tags give the rate. The clock counts a whole number of MHz; a rate no
    oscillator has (over 10 ppm) means the two do not belong together, and 0 is returned.
    """
    half = utc.size // 2
    ticks = (clock[half:] - clock[:clock.size - half]).astype(np.float64)
    seconds = utc[half:] - utc[:utc.size - half]
    use = (ticks > 0) & np.isfinite(seconds)
    tick = float(np.median(seconds[use] / ticks[use])) if use.any() else 0.0
    if tick <= 0:
        return 0.0
    rate = tick * 1e6 * round(1e-6 / tick) - 1.0
    return rate if abs(rate) < 1e-5 else 0.0


def _cycle_starts(table, phase):
    """The pulses' times within one cycle of the table from its `phase`, and the next cycle's first."""
    return np.concatenate([[0.0], np.cumsum(np.roll(table, -phase))])


def _on_pulses(t, k, table, phase, limit):
    """Which tags are times of the table's pulses: `(on, lag, pulse)`.

    `t` counts from pulse 0, where the cycled table is at `phase`; echo `k` carries the time, `pulse`, of pulse
    `k - lag`. `on` marks the tags within `limit` of their pulse that have a neighbour with the same lag, which a
    time falling on a pulse by chance does not.
    """
    starts = _cycle_starts(table, phase)
    turn, rest = np.floor(t / starts[-1]), np.mod(t, starts[-1])
    i = np.searchsorted(0.5 * (starts[1:] + starts[:-1]), rest)
    lag, pulse = k - (turn * table.size + i), turn * starts[-1] + starts[i]
    near = np.abs(t - pulse) < limit
    pair = near[1:] & near[:-1] & (lag[1:] == lag[:-1])
    return np.r_[pair, False] | np.r_[False, pair], lag, pulse


def _pulse_grid_origin(utc, k, table, phase, least, limit=1e-6):
    """The time of pulse 0 that puts the tags on the table's pulse times: `(origin, tags on a pulse)`, or None.

    A wrong tag is still the time of a real pulse, so at the right origin the tags fall on pulses, whichever pulse
    each carries, and at any other hardly any do. The tags are folded on the table's cycle and counted on its pulses
    at every origin within one; the best must hold `least` tags, and twice as many as any other.

    Whole cycles are left (about 90 ms each, 600 m along track, for a table of 173 intervals). A tag can carry the
    time of an earlier pulse, not of one still to come, so the earliest origin is taken at which none runs more than
    two pulses ahead of its own (a slip the other way).
    """
    first = utc[np.isfinite(utc)][0]
    t = utc - first
    cycle = float(table.sum())
    bins = int(cycle / limit)

    def place(x):
        return (np.mod(x, cycle) / cycle * bins).astype(np.int64) % bins

    tags = np.bincount(place(t[np.isfinite(t)]), minlength=bins)
    tags = tags + np.roll(tags, 1) + np.roll(tags, -1)                  # within about `limit` of each bin
    count = np.zeros(bins, np.int64)
    for start in place(_cycle_starts(table, phase)[:-1]):
        count += np.roll(tags, -start)
    best = int(np.argmax(count))
    apart = np.abs((np.arange(bins) - best + bins // 2) % bins - bins // 2) * limit
    if count[best] < max(least, 2 * count[apart > 5 * limit].max()):
        return None
    origin = (best + 0.5) / bins * cycle
    on, lag, pulse = _on_pulses(t - origin, k, table, phase, 3 * limit)
    if not on.any():
        return None
    origin += float(np.median((t - origin - pulse)[on]) + np.ceil((-2 - lag[on].min()) / table.size) * cycle)
    return first + origin, int(count[best])


def _fit_table(utc, line_index, table, tolerance=TOLERANCE, anchor="latest", min_anchor=1.0, gap_phase=None,
               rate=0.0):
    """The commanded table's times that the tags fit: `(model, phase, drift, anchored)`.

    Every defect seen in delivered L0Bs puts tags behind their pulses (slips
    carry an earlier pulse's time, in squeezed spans one ever further back);
    none runs ahead. The candidate models are a phase (`gap_phase`, from the
    radar's transmissions; else the tags' most common phase and two pulses
    either side) and a stretch of tags at least `min_anchor` seconds long on
    one level, which slipped runs of a dithered table never are. Where the
    phase is the radar's, the origin that puts the tags on pulse times
    (`_pulse_grid_origin`) is one more, and needs no right tag. With
    `anchor="latest"` the latest model is taken, with `"majority"` the one most
    tags support. Without any (`anchored` False) the constant comes from the
    latest pair of neighbouring tags, so a lone stray tag cannot set it. The
    origin and the clock drift, `rate` to begin with, are then fitted on the
    tags that are pulse times, when there are `min_anchor` seconds of them, and
    refitted on those ever closer to the fit (`REFIT_TOLERANCES`).
    """
    if anchor not in ("latest", "majority"):
        raise ValueError(f"anchor must be 'latest' or 'majority', not {anchor!r}")
    if np.isfinite(utc).sum() < 2:
        raise UnanchoredTags(f"{int(np.isfinite(utc).sum())} finite tag(s): no step to check against the "
                             "commanded pulse sequence")
    k = (line_index - line_index[0]).astype(np.int64)
    table = table * (1.0 + rate)                                        # the radar's seconds to UTC's
    need = min_anchor / table.mean()
    if gap_phase is not None:
        phases = [int(gap_phase) % table.size]
    else:
        steps = np.diff(utc)
        errors = [np.nanmedian(np.abs(steps - np.diff(_table_times(k, table, p)))) for p in range(table.size)]
        phase = int(np.argmin(errors))
        # the tags must follow the table (at this phase or a slip or two away) for min_anchor seconds, or mostly
        agree = [np.abs(steps - np.diff(_table_times(k, table, (phase + j) % table.size))) < tolerance
                 for j in (-2, -1, 0, 1, 2)]
        longest = max(_longest_run(a) for a in agree)
        share = float(np.mean(np.any(agree, axis=0)))
        if longest < need and share < 0.5:
            raise UnanchoredTags(
                f"no run of the tags follows the commanded pulse sequence for {min_anchor:g} s (longest "
                f"{longest * table.mean():.2f} s; {100 * share:.1f}% of steps agree within two pulses of one "
                f"phase); the tags span {utc[-1] - utc[0]:.2f} s where the sequence takes "
                f"{_table_times(k, table, phase)[-1]:.2f} s")
        phases = [(phase + j) % table.size for j in (0, 1, -1, 2, -2)]
    candidates = []                          # (level, seconds, phase): the model's time of the first echo is `level`
    for phase in phases:
        seq = _table_times(k, table, phase)
        lag = utc - seq
        flat = np.abs(np.diff(lag)) < tolerance
        edges = np.flatnonzero(np.diff(np.r_[0, flat.astype(np.int8), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if seq[b] - seq[a] >= min_anchor:
                candidates.append((float(np.median(lag[a:b + 1])), float(seq[b] - seq[a]), phase))
    if gap_phase is not None:
        grid = _pulse_grid_origin(utc, k, table, phases[0], need)
        if grid is not None:
            candidates.append((grid[0], float(grid[1] * table.mean()), phases[0]))
    if candidates:
        level, _, phase = max(candidates, key=(lambda x: x[0]) if anchor == "latest" else (lambda x: x[1]))
    else:
        phase = phases[0]
        lag = utc - _table_times(k, table, phase)
        level = float(np.nanmax(np.fmin(lag[:-1], lag[1:])))
    shift, drift = 0.0, 0.0
    for limit in np.minimum(tolerance, (tolerance, *REFIT_TOLERANCES)):
        on, _, pulse = _on_pulses((utc - level - shift) / (1.0 + drift), k, table, phase, limit)
        if on.sum() < need:
            break
        drift, shift = (float(x) for x in np.polyfit(pulse[on], (utc - level - pulse)[on], 1))
    model = level + shift + _table_times(k, table, phase) * (1.0 + drift)
    return model, phase, (1.0 + rate) * (1.0 + drift) - 1.0, bool(candidates)


def _longest_run(mask):
    if not mask.any():
        return 0
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return int(np.max(edges[1::2] - edges[::2]))


@dataclasses.dataclass
class PulseTiming:
    """The echo times of one L0B band, checked against its dither table (`pulse_timing`).

    Times are seconds since `epoch`. `utc` is `UTCtime` as stored; `model` the
    commanded table fitted to it; `kind` one of `CONSISTENT`, `EARLY` (tagged
    with the previous pulse's time), `LATE` (the next pulse's) or
    `INCONSISTENT` per echo, or `RELABELLED` where the tags follow the table
    `tag_shift` pulses off the transmit gaps (`tx_gap_phase`), whose phase the
    model then takes. `anchored` is False when no second of tags confirms the
    model: too few are times of its pulses (it then rests on the latest pair),
    or its phase is the sub-swath limits' and none follow it.
    """

    granule: str
    frequency: str
    epoch: np.datetime64
    utc: np.ndarray
    line_index: np.ndarray
    model: np.ndarray
    kind: np.ndarray
    table: np.ndarray
    table_phase: int
    drift: float
    gap_phase: int = None
    gap_match: float = None
    tag_shift: int = 0
    anchored: bool = True
    phase_source: str = "tags"
    limits_phase: int = None
    tx: str = "txH"

    @property
    def residual(self):
        """`utc - model` (s)."""
        return self.utc - self.model

    @property
    def prf_commanded(self):
        """The mean PRF of the commanded table (Hz)."""
        return self.table.size / float(self.table.sum())

    @property
    def prf_from_tags(self):
        """ISCE3's `getNominalPRF`: `(N - 1) / (t_last - t_first)` of the tags (Hz)."""
        return (self.utc.size - 1) / float(self.utc[-1] - self.utc[0])

    @property
    def prf_from_model(self):
        """The same formula on the table times: what ISCE3 would have found from correct tags.

        It differs from `prf_commanded` by up to a few hundred ppm when the
        datatake holds a partial cycle of a dithered table.
        """
        return (self.model.size - 1) / float(self.model[-1] - self.model[0])

    @property
    def corrected(self):
        """The tags, with every one that is not consistent replaced by its table time.

        A consistent tag is kept as stored, even microseconds off; `model` re-times every echo.
        """
        return np.where(self.kind == CONSISTENT, self.utc, self.model)

    @property
    def ok(self):
        """No echo departs from the table."""
        return bool(np.all(self.kind == CONSISTENT))

    def segments(self):
        """The runs of echoes that are not consistent, as dicts.

        Each has `kind` (a `KIND_NAMES` value; a run mixing kinds is
        inconsistent), `code`, `first` and `last` echo index, `count`, and
        `start` / `end`: the run's first and last table time, the echoes' true
        transmit times (seconds since `epoch`).
        """
        # runs of consistent, relabelled and other echoes (a run mixing the others is inconsistent)
        group = np.where(self.kind == CONSISTENT, 0, np.where(self.kind == RELABELLED, 1, 2))
        change = np.flatnonzero(np.diff(group)) + 1
        out = []
        for a, b in zip(np.r_[0, change], np.r_[change, group.size]):
            if group[a] == 0:
                continue
            kinds = np.unique(self.kind[a:b])
            code = int(kinds[0]) if kinds.size == 1 else INCONSISTENT
            out.append(dict(kind=KIND_NAMES[code], code=code, first=int(a), last=int(b - 1), count=int(b - a),
                            start=float(self.model[a]), end=float(self.model[b - 1])))
        return out

    def summary(self):
        """One line per finding, for logs."""
        head = (f"{self.granule} {self.frequency}: {self.utc.size} echoes, commanded PRF "
                f"{self.prf_commanded:.4f} Hz, from the tags {self.prf_from_tags:.4f} Hz")
        lines = [head] + [f"  {s['count']} echoes tagged with the {s['kind']}" if s["code"] in (EARLY, LATE, RELABELLED)
                          else f"  {s['count']} echoes {s['kind']}" for s in self.segments()]
        if self.phase_source != "tags":
            source = "transmit loopback in the echoes" if self.phase_source == "leakage" else "sub-swath limits"
            lines.append(f"  the table's phase, {self.table_phase}, from the {source}")
        if self.phase_source == "leakage" and self.limits_phase is not None and self.limits_phase != self.table_phase:
            lines.append(f"  the sub-swath limits say phase {self.limits_phase}: they are not the radar's record")
        if self.tag_shift:
            lines.append(f"  the tags follow the table {self.tag_shift} pulses off the radar's sequence")
        behind = float(np.max(self.model - self.utc))
        if behind > 1e-3:
            lines.append(f"  the tags fall up to {behind:.3f} s behind the sequence")
        if not self.anchored:
            echoes = "" if self.phase_source == "leakage" else "read the echoes (`echoes=True`), and "
            lines.append(f"  no second of tags agrees with the sequence: {echoes}check the image's along-track "
                         "position against another date")
        return "\n".join(lines + ([] if not self.ok else ["  every echo matches the table"]))


def _mid_lines(tx, count):
    """The `count` lines in a row nearest the middle of a transmit group that hold the most echoes, as a slice.

    An L0B keeps the lines it lost as empty ones (`calType` 255), and they can fill the middle of a datatake.
    """
    n = tx["rangeLineIndex"].shape[0]
    middle = max(0, n // 2 - count // 2)
    if n <= count or "calType" not in tx:
        return slice(middle, min(n, middle + count))
    echoes = np.cumsum(np.r_[0, tx["calType"][()] != 255])
    held = echoes[count:] - echoes[:-count]                 # by the lines from each one on
    fullest = np.flatnonzero(held == held.max())
    first = int(fullest[np.argmin(np.abs(fullest - middle))])
    return slice(first, first + count)


@dataclasses.dataclass
class GapPhase:
    """`tx_gap_phase`'s answer: the PRI table's phase the radar flew, and how well it predicts the gaps."""

    granule: str
    phase: int
    match: float
    pulses: int
    first_line: int

    def summary(self):
        """One line, for logs."""
        return (f"{self.granule}: the transmit gaps of {self.pulses} pulses follow the PRI table at phase "
                f"{self.phase} ({100 * self.match:.1f}% predicted to 3 samples), counted from line {self.first_line}")


def tx_gap_phase(source, frequency="A", count=519, tolerance=3.0, tx=None):
    """Which phase of the commanded PRI table the radar flew, read from its transmit gaps, not its tags.

    In SweepSAR the radar transmits later pulses while it still receives, and
    each transmit blanks the earlier pulses' receive windows where it falls:
    pulse k + M's transmit lands `(t[k + M] - t[k] - 2 r0 / c) fs` samples into
    pulse k's window, `r0` being the slant range of sample 0. Those gaps (the
    ends of all but the last valid sub-swath) depend on the PRI sequence
    alone, so they time the echoes when the tags cannot (`UnanchoredTags`):
    every echo's time follows from the table, up to one constant.

    Parameters
    ----------
    source : str, Path or h5py.File
        An L0B, as for `pulse_timing`.
    count : int
        Pulses read, nearest the middle of the datatake where it holds echoes.
    tolerance : float
        Samples within which a gap counts as predicted.

    Returns
    -------
    GapPhase
        Its `phase` is `pulse_timing`'s: pulse k, counted from the L0B's first
        line, has interval `PRISequence[(k + phase) % n]`.
    """
    f, close, name = _open(source)
    try:
        band = f[f"science/LSAR/RRSD/swaths/frequency{frequency}"]
        tx = band[tx or sorted(k for k in band if k.startswith("tx"))[0]]
        table = np.atleast_1d(np.asarray(tx["PRISequence"][()], float))
        lines = tx["rangeLineIndex"]
        sel = _mid_lines(tx, count)
        line0 = int(lines[0])
        k = np.asarray(lines[sel], np.int64) - line0
        ns = int(np.asarray(tx["numberOfSubSwaths"][()]).ravel()[0])
        sub = np.stack([tx[f"validSamplesSubSwath{i + 1}"][sel] for i in range(ns)]).astype(np.int64)
        r = tx["slantRange"]
        r0, dr = float(r[0]), float(r[1] - r[0])
    finally:
        if close:
            f.close()
    bad = np.iinfo(np.uint32).max
    gaps = [np.array([sub[i, j, 1] for i in range(ns - 1) if sub[i, j, 1] != bad and sub[i + 1, j, 0] != bad], float)
            for j in range(sub.shape[1])]
    c = radar.SPEED_OF_LIGHT
    fs, tau0 = c / (2 * dr), 2 * r0 / c
    lags = np.arange(1, int(np.ceil(4 * tau0 / table.min())) + 2)
    cum = np.concatenate([[0.0], np.cumsum(np.tile(table, int((k.max() + lags[-1]) // table.size) + 3))])
    best = (0, 0.0)
    for phase in range(table.size):
        resid = []
        for kk, g in zip(k, gaps):
            if g.size:
                pred = (cum[kk + phase + lags] - cum[kk + phase] - tau0) * fs
                resid.extend(g - pred[np.argmin(np.abs(g[:, None] - pred[None, :]), axis=1)])
        if resid:
            resid = np.asarray(resid)
            match = float(np.mean(np.abs(resid - np.median(resid)) <= tolerance))
            if match > best[1]:
                best = (phase, match)
    return GapPhase(granule=name, phase=best[0], match=best[1], pulses=int(sum(g.size > 0 for g in gaps)),
                    first_line=line0)


@dataclasses.dataclass
class LeakagePhase:
    """`tx_leakage_phase`'s answer: the PRI table's phase the radar flew, read from its echoes.

    `ratio` is the mean amplitude in the windows the table predicts at `phase` over the echoes' mean amplitude;
    `runner_up` is the best other phase's.
    """

    granule: str
    phase: int
    ratio: float
    runner_up: float
    offset: float
    pulses: int
    first_line: int

    @property
    def clear(self):
        """The phase stands out: above the echoes' mean (a ratio over 1) and at least 1.3 times any other phase's.

        Echoes with no loopback in them (empty lines, or the wrong data) give every phase the same ratio, 0 or
        about 1, and must not decide the pulse times.
        """
        return self.ratio > 1.0 and self.ratio >= 1.3 * self.runner_up

    def summary(self):
        """One line, for logs."""
        return (f"{self.granule}: the transmit loopback in {self.pulses} echoes follows the PRI table at phase "
                f"{self.phase} (amplitude ratio {self.ratio:.2f}, next {self.runner_up:.2f}; offset {self.offset:+.0f} "
                f"samples), counted from line {self.first_line}")


def _echo_amplitude(dataset, rows, lut=None):
    """|echo| of `rows` of an L0B raw dataset: BFPQ codes through `lut`, or complex samples."""
    raw = dataset[rows]
    if raw.dtype.names and "r" in raw.dtype.names:
        if lut is None:
            return np.hypot(raw["r"].astype(float), raw["i"].astype(float))
        return np.hypot(lut[raw["r"]].astype(float), lut[raw["i"]].astype(float))
    return np.abs(raw).astype(float)


def tx_leakage_phase(source, frequency="A", count=200, tx=None, leak=None, search=41.7e-6):
    """Which phase of the commanded PRI table the radar flew, read from the transmit loopback in its echoes.

    While an echo is received the radar transmits later pulses, and couples
    each back into its receivers for calibration: the transmitted
    polarization's window holds it, several times brighter than the echo, while
    the other polarization's is blanked. Pulse k + M's transmission lands
    `(t[k + M] - t[k] - 2 r0 / c) fs` samples into pulse k's window, up to an
    offset fixed by the hardware. For each phase (and offset), the mean
    amplitude in the predicted windows over the mean of all samples picks the
    radar's phase: on the datatakes checked the ratio is above 4 there, and at
    least 1.7 times any other phase's. Unlike `tx_gap_phase` it reads the
    echoes, `count` of them mid-datatake (about 40 MB), but the L0B's sub-swath
    limits can be bookkeeping: on one datatake they follow the table 44 pulses
    off, with no transmission inside them.

    Parameters
    ----------
    source : str, Path or h5py.File
        An L0B, as for `pulse_timing`.
    count : int
        Echoes read, nearest the middle of the datatake where it holds any.
    tx : str, optional
        The transmit group, such as `"txH"` (default: the band's first). Its
        own polarization is read, or its first receive channel if that is
        missing.
    leak, search : float
        How long a transmission lasts in the window (default: the chirp,
        `chirpDuration`), and how far either side the hardware offset is
        searched (s).

    Returns
    -------
    LeakagePhase
        Its `phase` is `pulse_timing`'s, counted from the L0B's first line.
    """
    f, close, name = _open(source)
    try:
        band = f[f"science/LSAR/RRSD/swaths/frequency{frequency}"]
        tx = band[tx or sorted(k for k in band if k.startswith("tx"))[0]]
        table = np.atleast_1d(np.asarray(tx["PRISequence"][()], float))
        lines = tx["rangeLineIndex"]
        sel = _mid_lines(tx, count)
        line0 = int(lines[0])
        k = np.asarray(lines[sel], np.int64) - line0
        leak = float(tx["chirpDuration"][()]) if leak is None else leak
        pol = tx.name.rsplit("/", 1)[-1][2:]
        channels = sorted(key[2:] for key in tx if key.startswith("rx"))
        own = pol if pol in channels else channels[0]
        # the echoes are named by the transmit and receive polarisations; the group holds other two-letter tables
        rx = tx[f"rx{own}"]
        data = rx[pol + own]
        a = _echo_amplitude(data, sel, rx["BFPQLUT"][()] if "BFPQLUT" in rx else None)
        r = tx["slantRange"]
        r0, dr = float(r[0]), float(r[1] - r[0])
    finally:
        if close:
            f.close()
    ns = a.shape[1]
    cs = np.concatenate([np.zeros((a.shape[0], 1)), np.cumsum(a, axis=1)], axis=1)
    base = a.mean()
    c = radar.SPEED_OF_LIGHT
    fs, tau0 = c / (2 * dr), 2 * r0 / c
    width = max(1, int(round(leak * fs)))
    step = max(1, int(round(search * fs / 50)))
    offsets = np.arange(-50 * step, 50 * step + 1, step)
    lags = np.arange(1, int(np.ceil(4 * tau0 / table.min())) + 2)
    cum = np.concatenate([[0.0], np.cumsum(np.tile(table, int((k.max() + lags[-1]) // table.size) + 3))])
    rows = np.broadcast_to(np.arange(a.shape[0])[:, None], (a.shape[0], lags.size))
    ratios, best_off = np.zeros(table.size), np.zeros(table.size)
    for phase in range(table.size):
        pred = (cum[k[:, None] + phase + lags[None, :]] - cum[k[:, None] + phase] - tau0) * fs
        for off in offsets:
            start = np.round(pred + off).astype(np.int64)
            ok = (start >= 0) & (start + width <= ns)
            if ok.any():
                ratio = (cs[rows[ok], start[ok] + width] - cs[rows[ok], start[ok]]).mean() / width / base
                if ratio > ratios[phase]:
                    ratios[phase], best_off[phase] = ratio, off
    order = np.argsort(ratios)[::-1]
    return LeakagePhase(granule=name, phase=int(order[0]), ratio=float(ratios[order[0]]),
                        runner_up=float(ratios[order[1]]), offset=float(best_off[order[0]]), pulses=int(a.shape[0]),
                        first_line=line0)


def pulse_timing(source, frequency="A", tolerance=TOLERANCE, anchor="latest", min_anchor=1.0, echoes="auto",
                 tx=None):
    """Check an L0B's echo times against its commanded pulse sequence.

    Parameters
    ----------
    source : str, Path or h5py.File
        A local L0B, an `https://` URL of one (read remotely, a few MB of
        metadata; see `nisar_tools.download.l0b_url`), or an open file.
    frequency : str
        The band (`"A"` or `"B"`); both share the pulses.
    tx : str, optional
        The transmit group, such as `"txH"` (default: the band's first).
    tolerance : float
        Seconds within which a tag matches a table time.
    echoes : {"auto", True, False}
        Read the table's phase from the transmit loopback in the echoes
        (`tx_leakage_phase`, about 40 MB of them), the radar's own record:
        `"auto"` does for local files and not for URLs, which fall back on the
        sub-swath limits (`tx_gap_phase`), then on the tags.
    anchor : {"latest", "majority"}
        Which run of tags is taken as right when runs disagree by whole pulses.
        `"latest"`: the run whose tags are latest, among runs of at least
        `min_anchor` seconds. Every slip measured on corner reflectors so far
        put the image early (tags carrying the previous pulse's time), and on
        one of them the slipped part was the larger, so the latest run is the
        right one. `"majority"`: the most common. Where the echoes or the
        sub-swath limits give the table's phase, no run is needed: the tags
        that are times of some pulse, right or wrong, place the sequence, up to
        whole cycles of the table (about 90 ms), of which the earliest that
        leaves no tag ahead of its own pulse is taken.

    Returns
    -------
    PulseTiming
        `radarTime` is no independent check: it carries the same slips. The
        transmit gaps are (`tx_gap_phase`): where they read the table at another
        phase than the tags, the echoes are re-timed to them (`RELABELLED`).

    Raises
    ------
    UnanchoredTags
        If no run of the tags follows the table for `min_anchor` seconds and
        neither the echoes nor the sub-swath limits give its phase.
    """
    f, close, name = _open(source)
    try:
        ident = f.get("science/LSAR/identification")
        if ident is not None and "granuleId" in ident:
            name = _decode(ident["granuleId"][()])
        band = f[f"{RRSD}/swaths/frequency{frequency}"]
        tx_name = tx or sorted(k for k in band if k.startswith("tx"))[0]
        tx = band[tx_name]
        times = tx["UTCtime"]
        epoch = radar.parse_epoch(times.attrs["units"])
        utc = times[()].astype(np.float64)
        line_index = tx["rangeLineIndex"][()].astype(np.int64)
        rate = _clock_rate(utc, tx["radarTime"][()].astype(np.int64)) if "radarTime" in tx else 0.0
        if "PRISequence" in tx:
            table = tx["PRISequence"][()].astype(np.float64)
        else:
            table = np.array([1.0 / float(tx["nominalAcquisitionPRF"][()])])
        try:
            gaps = tx_gap_phase(f, frequency, tx=tx_name) if table.size > 1 else None
        except (KeyError, ValueError, IndexError):
            gaps = None                              # no sub-swaths to read the transmit gaps from
        leak = None
        if table.size > 1 and (echoes is True or (echoes == "auto" and not str(source).startswith("http"))):
            try:
                leak = tx_leakage_phase(f, frequency, tx=tx_name)
            except (KeyError, ValueError, IndexError):
                leak = None                          # no echoes to read the loopback from
    finally:
        if close:
            f.close()
    limits_phase = gaps.phase if gaps is not None and gaps.match >= 0.98 else None
    if leak is not None and leak.clear:
        phase_source = "leakage"
        gaps = GapPhase(granule=name, phase=leak.phase, match=1.0, pulses=leak.pulses, first_line=leak.first_line)
    elif gaps is not None and gaps.match >= 0.98:
        phase_source = "sub-swaths"
    else:
        phase_source, gaps = "tags", None
    model, phase, drift, anchored = _fit_table(utc, line_index, table, tolerance, anchor, min_anchor,
                                               gap_phase=None if gaps is None else gaps.phase, rate=rate)
    k = line_index - line_index[0]
    d = utc - model
    # the intervals before and after each echo's pulse, from the table: the first echo can be early and the last
    # late too, as a slip continued from the datatake before or into the next
    pri_before = table[(phase + k - 1) % table.size] * (1.0 + drift)
    pri_after = table[(phase + k) % table.size] * (1.0 + drift)
    kind = np.full(utc.size, INCONSISTENT, np.int8)
    kind[np.abs(d + pri_before) < tolerance] = EARLY          # tagged with the previous pulse's time
    kind[np.abs(d - pri_after) < tolerance] = LATE            # the next pulse's
    kind[np.abs(d) < tolerance] = CONSISTENT
    if phase_source == "sub-swaths" and _longest_run(kind == CONSISTENT) * table.mean() < min_anchor:
        anchored = False                             # the limits can follow a phase the radar did not fly
    tag_shift = 0
    if gaps is not None and utc.size > 2:
        # tags that follow the table at another phase than their transmits: relabelled
        steps = np.diff(utc)
        errors = [np.nanmedian(np.abs(steps - np.diff(_table_times(k, table, p)))) for p in range(table.size)]
        own = int(np.argmin(errors))
        if own != phase:
            follows = np.r_[False, np.abs(steps - np.diff(_table_times(k, table, own))) < tolerance]
            need = min_anchor * table.size / table.sum()          # a second of them, not a chance match
            edges = np.flatnonzero(np.diff(np.r_[0, follows.astype(np.int8), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                run = kind[a:b]
                relabelled = run == INCONSISTENT
                # a run explained already (a slip that covers most of the L0B follows the table a pulse off) is
                # not relabelled, and gives no tag_shift
                if b - a >= need and relabelled.any():
                    run[relabelled] = RELABELLED
                    tag_shift = (phase - own) % table.size
                    tag_shift -= table.size if tag_shift > table.size // 2 else 0
    return PulseTiming(granule=name, frequency=frequency, epoch=epoch, utc=utc, line_index=line_index, model=model,
                       kind=kind, table=table, table_phase=int(phase), drift=drift,
                       gap_phase=None if gaps is None else gaps.phase, gap_match=None if gaps is None else gaps.match,
                       tag_shift=int(tag_shift), anchored=anchored, phase_source=phase_source,
                       limits_phase=limits_phase, tx=tx_name)


def pulse_timings(source, **kwargs):
    """`pulse_timing` for every band and transmit group of an L0B: `{(frequency, tx): PulseTiming}`.

    The bands share their pulses: where band B's tags and line indices are
    band A's, it gets A's timing rather than a second reading of its echoes.
    `kwargs` go to `pulse_timing`.
    """

    f, close, _ = _open(source)
    try:
        swaths = f[f"{RRSD}/swaths"]
        groups = [(k[-1], t) for k in sorted(swaths) if k.startswith("frequency")
                  for t in sorted(swaths[k]) if t.startswith("tx")]
        tags = {key: (swaths[f"frequency{key[0]}/{key[1]}/UTCtime"][()],
                      swaths[f"frequency{key[0]}/{key[1]}/rangeLineIndex"][()]) for key in groups}
    finally:
        if close:
            f.close()
    out = {}
    for frequency, tx in groups:
        same = next((key for key in out if key[1] == tx and np.array_equal(tags[key][0], tags[(frequency, tx)][0])
                     and np.array_equal(tags[key][1], tags[(frequency, tx)][1])), None)
        if same is not None:
            out[(frequency, tx)] = dataclasses.replace(out[same], frequency=frequency)
        else:
            out[(frequency, tx)] = pulse_timing(source, frequency, tx=tx, **kwargs)
    return out


@dataclasses.dataclass
class MaskedSegment:
    """A data-window segment of an L0B whose echoes ISCE3 v0.25.16 focuses but
    leaves out of the RSLC's valid samples (`masked_segments`).

    Times are seconds since `epoch`. `start` is the segment's first pulse and
    `end` the next segment's (the last pulse, for the last segment);
    `first_valid` its first pulse with echo, None if it has none; `empty` the
    number of empty pulses it starts with; `leading` whether it is the L0B's
    first segment, where a datatake's first L0B has its empty pulses.
    """

    granule: str
    frequency: str
    epoch: np.datetime64
    start: float
    end: float
    first_valid: float
    empty: int
    leading: bool

    @property
    def lost(self):
        """Seconds of echo the mask leaves out, `end - first_valid` (0 without echo)."""
        return 0.0 if self.first_valid is None else self.end - self.first_valid


def masked_segments(source, frequency="A", tx=None):
    """The data-window segments of an L0B that ISCE3 v0.25.16 leaves out of an RSLC's valid samples.

    The data window updates about every 10 s. ISCE3 v0.25.16 sizes each segment
    of constant data window from the sub-swaths of its first pulse
    (`Raw.getSubSwathBboxes`), and a segment whose first pulse carries no echo
    gets no valid region at all, though its echoes are focused like the rest.
    A datatake's first L0B starts with a few hundred empty pulses, so every
    datatake loses its first segment: `validSamplesSubSwath` marks the image
    fully focused only from half a synthetic aperture after the second segment
    starts. ISCE3's develop branch finds the runs of pulses with echo first.

    Parameters
    ----------
    source : str, Path or h5py.File
        A local L0B, an `https://` URL of one, or an open file. A remote one
        costs a few MB (the sub-swath limits), and about 10 MB more (the
        data-window settings) when some pulse has no echo.
    frequency : str
        The band.
    tx : str, optional
        The transmit group (default: the band's first).

    Returns
    -------
    list of MaskedSegment
        Empty when every segment starts with echo, or the L0B has no sub-swath
        limits.
    """
    f, close, name = _open(source)
    try:
        ident = f.get("science/LSAR/identification")
        if ident is not None and "granuleId" in ident:
            name = _decode(ident["granuleId"][()])
        band = f[f"{RRSD}/swaths/frequency{frequency}"]
        tx_name = tx or sorted(k for k in band if k.startswith("tx"))[0]
        g = band[tx_name]
        if "numberOfSubSwaths" not in g:
            return []                                # no sub-swath limits: nothing for ISCE3 to size
        epoch = radar.parse_epoch(g["UTCtime"].attrs["units"])
        utc = g["UTCtime"][()].astype(np.float64)
        n = int(g["numberOfSubSwaths"][()])
        limits = np.stack([g[f"validSamplesSubSwath{i + 1}"][()] for i in range(n)]).astype(np.int64)
        if "slantRange" in g:                        # ISCE3 clips the fill value to the samples in a line
            limits = np.minimum(limits, g["slantRange"].shape[0])
        empty = ~np.any(limits[..., 1] > limits[..., 0], axis=0)
        if not empty.any():
            return []
        rx = sorted(k for k in g if k.startswith("rx"))[0]
        rd, wd, wl = (g[f"{rx}/{k}"][()].astype(np.int64) for k in ("RD", "WD", "WL"))
    finally:
        if close:
            f.close()
    # ISCE3's get_dwp_change_indices: where the earliest window start or latest end over the channels changes
    lo, hi = np.min(rd + wd, axis=1), np.max(rd + wd + wl, axis=1)
    changes = np.flatnonzero((np.diff(lo) != 0) | (np.diff(hi) != 0)) + 1
    out = []
    for k, (a, b) in enumerate(zip(np.r_[0, changes], np.r_[changes, utc.size - 1])):
        if not empty[a]:
            continue
        echo = np.flatnonzero(~empty[a:max(b, a + 1)])
        out.append(MaskedSegment(granule=name, frequency=frequency, epoch=epoch, start=float(utc[a]),
                                 end=float(utc[b]), first_valid=float(utc[a + echo[0]]) if echo.size else None,
                                 empty=int(echo[0]) if echo.size else int(b - a), leading=k == 0))
    return out


@dataclasses.dataclass
class RangeOffset:
    """How far an L0B's slant-range axis puts a band's echoes beyond where they are (`range_offset`).

    `openings` are the distinct times its receive windows open after the
    transmission (clocks of 240 MHz), `sample` the band's sample spacing and
    `lag` how far past the earliest opening the others fall at most, modulo a
    sample (clocks). `clocks` is the error: `sample - 5 - lag`, or 0 where the
    axis already starts at the samples (`corrected`). `start` and `end` are the
    first and last pulses' times (s since `epoch`).
    """

    granule: str
    frequency: str
    epoch: np.datetime64
    start: float
    end: float
    sample: int
    openings: np.ndarray
    lag: int
    clocks: int
    corrected: bool = False

    @property
    def offset(self):
        """Metres the band lies too far: take them off the L0B's `slantRange`, add them to a target's range to find
        its samples."""
        return self.clocks * radar.SPEED_OF_LIGHT / (2.0 * CLOCK_HZ)

    @property
    def k(self):
        """The error in whole periods of the 48 MHz clock (3.1228 m each)."""
        return round(self.clocks / 5)

    def summary(self):
        """One line, for logs."""
        if self.corrected:
            return f"{self.granule}: band {self.frequency}'s slant range already starts at its samples"
        return (f"{self.granule}: band {self.frequency} placed {self.offset:.2f} m too far (k = {self.k}); "
                f"{self.openings.size} receive window(s), lag {self.lag} of {self.sample} clocks")


def range_offset(source, frequency="B", tx=None):
    """How far an L0B's slant-range axis is off for a band, from its receive windows alone.

    The radar's receive window opens a few hundred clocks (of 240 MHz) earlier
    or later every ~10 s. In each line a band's samples start 5 clocks after
    the opening, less one sample: 35 clocks before it for band B (6 MHz, 40
    clocks a sample). The L0B processor puts all of a file's lines on one sample
    grid, that of the window whose opening falls furthest past the earliest one
    modulo a sample (`lag`), resampling the rest, and starts the axis at the
    earliest opening all the same. The band is then placed `sample - 5 - lag`
    clocks too far: up to 35 clocks, 21.9 m, for band B, always that in an L0B
    with one receive window, and 0 where a window opens 35 clocks past the
    earliest, as in most long L0Bs. Band A is right in NISAR's 40 MHz modes
    (48 MHz samples, 5 clocks), and 3.1 m too far in an L0B of a 20 MHz mode
    (24 MHz, 10 clocks) whose windows all open a whole sample apart.

    Found with the calibration loopback and RSLCs in L0Bs of processors r05.02
    and r05.03 (P05023 and P05036), in the radar modes of `AXIS_PHASE`.

    Parameters
    ----------
    source : str, Path or h5py.File
        A local L0B, an `https://` URL of one, or an open file. Reads every
        line's window settings: about 50-150 MB of a remote L0B.
    frequency : str
        The band.
    tx : str, optional
        The transmit group (default: the band's first).

    Returns
    -------
    RangeOffset
        With `corrected` set, and no offset, where the axis already starts at
        the band's samples, as after a fix of the processor.

    Raises
    ------
    ValueError
        Where the axis starts neither there nor where those processors put it,
        or the radar mode is not one of `AXIS_PHASE`: its error is not known.
    """
    f, close, name = _open(source)
    try:
        ident = f.get("science/LSAR/identification")
        if ident is not None and "granuleId" in ident:
            name = _decode(ident["granuleId"][()])
        swaths = f[f"{RRSD}/swaths"]
        if f"frequency{frequency}" not in swaths:
            raise ValueError(f"{name} has no band {frequency}")
        band = swaths[f"frequency{frequency}"]
        g = band[tx or sorted(k for k in band if k.startswith("tx"))[0]]
        rx = next((k for k in sorted(g) if k.startswith("rx")), None)
        if rx is None or "RD" not in g[rx] or "slantRange" not in g or "slantRangeSpacing" not in g:
            raise ValueError(f"{name} holds no receive windows for band {frequency}")
        spacing = 2.0 * float(g["slantRangeSpacing"][()]) / radar.SPEED_OF_LIGHT * CLOCK_HZ
        sample = int(round(spacing))
        if abs(spacing - sample) > 1e-3:
            raise ValueError(f"{name}: band {frequency}'s samples are {spacing:.3f} clocks apart, not a whole number")
        rd, wd = (g[f"{rx}/{k}"][()].astype(np.int64) for k in ("RD", "WD"))
        start_clocks = 2.0 * float(g["slantRange"][0]) / radar.SPEED_OF_LIGHT * CLOCK_HZ
        epoch = radar.parse_epoch(g["UTCtime"].attrs["units"])
        first, last = float(g["UTCtime"][0]), float(g["UTCtime"][-1])
        chirps = []
        for other in "AB":
            if f"frequency{other}" in swaths:
                group = swaths[f"frequency{other}"]
                group = group[sorted(k for k in group if k.startswith("tx"))[0]]
                if "chirpDuration" in group:
                    chirps.append(int(round(float(group["chirpDuration"][()]) * CLOCK_HZ)))
    finally:
        if close:
            f.close()
    empty = np.iinfo(np.uint32).max
    used = np.all((rd > 0) & (rd < empty) & (wd < empty), axis=1)
    openings = np.unique((rd + wd)[used].min(axis=1))
    if not openings.size or np.any(openings % WINDOW_LATENCY):
        raise ValueError(f"{name} has no receive windows on the radar's 48 MHz samples")
    lag = int(((openings - openings[0]) % sample).max())
    clocks = sample - WINDOW_LATENCY - lag
    corrected = False
    if sample > WINDOW_LATENCY:
        phase = AXIS_PHASE.get(tuple(chirps), {}).get(frequency)
        if phase is None:
            raise ValueError(f"{name}: band {frequency}'s slant range has not been checked in this radar mode "
                             f"(chirps of {' and '.join(f'{c / CLOCK_HZ * 1e6:.1f}' for c in chirps)} us)")

        def at(p):
            return abs((start_clocks - openings[0] - p + sample / 2) % sample - sample / 2) < 0.5

        if not at(phase):
            if not at(phase - clocks):
                raise ValueError(f"{name}: band {frequency}'s slant range starts neither where the L0B processors "
                                 "r05.02 and r05.03 put it nor at its samples; its offset is not known")
            clocks, corrected = 0, True
    return RangeOffset(granule=name, frequency=frequency, epoch=epoch, start=first, end=last, sample=sample,
                       openings=openings, lag=lag, clocks=clocks, corrected=corrected)


@dataclasses.dataclass
class TimingReport:
    """The pulse timing behind one RSLC, placed in its zero-Doppler time (`timing_report`).

    Times are seconds since the RSLC's epoch. `problems` lists each run of bad
    echoes as a dict with its `kind`, `start` / `end` transmit times, `count`,
    the zero-Doppler span it fully decides (`full`, or None) and the spans where
    the synthetic aperture mixes it with good echoes (`transitions`). `masked`
    lists the L0Bs' `masked_segments` as dicts with the same times, and whether
    the span ISCE3 masks wrongly `reaches` into the frame.
    """

    granule: str
    timings: list
    problems: list
    prf_product: float
    prf_expected: float
    prf_commanded: float
    span: tuple
    lead: tuple
    aperture: float
    masked: list = dataclasses.field(default_factory=list)

    @property
    def prf_error(self):
        """Relative error of the PRF the RSLC was focused with, against the same
        formula on correct times (`PulseTiming.prf_from_model`)."""
        return self.prf_product / self.prf_expected - 1.0

    @property
    def verdict(self):
        """`"ok"`, `"correctable"` (whole-pulse slips over parts of the frame, see
        `azimuth_shift`) or `"refocus"` (a wrong PRF, an inconsistent run, or a slip's
        transition inside the frame)."""
        if abs(self.prf_error) > 1e-4:
            return "refocus"
        inside = [p for p in self.problems if _overlaps(p, self.span)]
        if not inside:
            return "ok"
        if any(p["code"] in (INCONSISTENT, RELABELLED) for p in inside):
            return "refocus"
        if any(_overlap(t, self.span) for p in inside for t in p["transitions"]):
            return "refocus"
        return "correctable"

    def azimuth_shift(self, t):
        """Seconds to add to zero-Doppler time `t` to find its content in this RSLC.

        `-PRI` (the table's mean) where a run of echoes tagged with the previous
        pulse's time fully decides the pixel, `+PRI` for the next pulse's, 0
        elsewhere. The table's dither is not undone: a slipped echo's error is
        the interval before it, which varies by about +-0.1 ms around the mean.
        """
        t = np.asarray(t, float)
        out = np.zeros(t.shape)
        for p in self.problems:
            if p["code"] in (EARLY, LATE) and p["full"] is not None:
                a, b = p["full"]
                out[(t >= a) & (t <= b)] = p["code"] / self.prf_commanded
        return out

    def transition(self, t):
        """Whether zero-Doppler time `t` lies where a bad run mixes with good echoes,
        or anywhere an inconsistent run decides."""
        t = np.asarray(t, float)
        out = np.zeros(t.shape, bool)
        for p in self.problems:
            spans = list(p["transitions"]) + ([p["full"]] if p["code"] == INCONSISTENT and p["full"] else [])
            for a, b in spans:
                out |= (t >= a) & (t <= b)
        return out

    def _leading_masked(self):
        hits = [m for m in self.masked if m["leading"] and m["first_valid"] is not None and m["reaches"]]
        return min(hits, key=lambda m: m["start"]) if hits else None

    @property
    def masked_start(self):
        """Seconds of focused echo at the start of the frame's datatake that ISCE3
        v0.25.16 left out of `validSamplesSubSwath` (`masked_segments`): from the
        first pulse with echo to the next data-window segment. 0 when that does
        not reach into the frame."""
        m = self._leading_masked()
        return 0.0 if m is None else float(m["end"] - m["first_valid"])

    def repair_mask(self, valid_samples):
        """`valid_samples` (`RSLC.valid_samples` of one band) with the masked
        datatake start restored: each range sample's first valid line moves
        `masked_start` earlier (`nisar_tools.qa.restore_start`).

        Unchanged, with a warning, when the mask does not start where the lost
        segment puts it (half an aperture after the next segment, give or take
        a second), or when no line of the frame is valid to take the extent from.
        """
        from .qa import restore_start

        m = self._leading_masked()
        out = [np.asarray(v, np.int64).copy() for v in valid_samples]
        if m is None or not out:
            return out
        dt = (self.span[1] - self.span[0]) / max(out[0].shape[0] - 1, 1)
        width = sum(np.clip(v[:, 1] - v[:, 0], 0, None) for v in out)
        valid = np.flatnonzero(width > 0)
        if valid.size == 0:
            warnings.warn(f"{self.granule}: no valid line to restore the masked datatake start from")
            return out
        if valid[0] > 0:
            expected = m["end"] + self.lead[0] + 0.5 * self.aperture
            seen = self.span[0] + valid[0] * dt
            if abs(seen - expected) > 1.0:
                warnings.warn(f"{self.granule}: the mask starts at {seen:.3f} s, not near {expected:.3f} s where "
                              "the masked data-window segment puts it; left as it is")
                return out
        return restore_start(out, int(round(self.masked_start / dt)))

    def summary(self):
        """Readable lines, for logs."""
        lines = [f"{self.granule}: {self.verdict}; PRF {self.prf_product:.4f} Hz as focused, "
                 f"{self.prf_expected:.4f} Hz from correct times ({1e6 * self.prf_error:+.0f} ppm); "
                 f"table mean {self.prf_commanded:.4f} Hz"]
        for p in self.problems:
            where = "inside the frame" if _overlaps(p, self.span) else "outside the frame"
            lines.append(f"  {p['count']} echoes {p['kind']} at {p['start']:.3f}..{p['end']:.3f} s, {where}")
        for m in self.masked:
            lost = 0.0 if m["first_valid"] is None else m["end"] - m["first_valid"]
            where = "reaches the frame" if m["reaches"] else "outside the frame"
            fix = "; repair_mask restores it" if m["reaches"] and m["leading"] and lost > 0 else ""
            lines.append(f"  the data-window segment at {m['start']:.3f}..{m['end']:.3f} s starts with {m['empty']} "
                         f"empty pulses: ISCE3 v0.25.16 masks its {lost:.3f} s of echo ({where}{fix})")
        return "\n".join(lines)


def _overlap(interval, span):
    return interval is not None and interval[0] <= span[1] and interval[1] >= span[0]


def _overlaps(problem, span):
    return _overlap(problem["full"], span) or any(_overlap(t, span) for t in problem["transitions"])


def _beam_geometry(rslc, frequency):
    """`((lead_min, lead_max), aperture)`: how long before its zero-Doppler time
    the beam centre crosses a target, across the swath, and the synthetic aperture (s)."""
    grid = rslc.radar_grid(frequency)
    orbit = rslc.orbit
    ranges = grid.starting_range + np.array([0.02, 0.5, 0.98]) * (grid.width - 1) * grid.range_pixel_spacing
    t_mid = np.full(ranges.size, grid.sensing_mid)
    llh, _ = radar.rdr2geo(t_mid, ranges, orbit, height=0.0, wavelength=grid.wavelength,
                           look_side=grid.look_side, threshold=1e-5)
    t_beam, _, ok = radar.geo2rdr(llh, orbit, rslc.doppler_centroid(frequency), grid.wavelength,
                                  grid.look_side, t0=t_mid)
    lead = (t_mid - t_beam)[ok]
    # The azimuth FM rate is 2 V_s V_g / (lambda R), so a processed bandwidth B takes B lambda R / (2 V_s V_g):
    # the platform's speed times the ground track's (ISCE3's get_sar_duration), at far range where it is longest.
    sat, vel = orbit.interpolate(t_mid)
    target = radar.lonlat_to_xyz(llh[:, 0], llh[:, 1], llh[:, 2])
    rt, rp = np.linalg.norm(target, axis=1), np.linalg.norm(sat, axis=1)
    cos_a = (rt * rt + rp * rp - np.linalg.norm(target - sat, axis=1) ** 2) / (2.0 * rt * rp)
    speed = np.linalg.norm(vel, axis=1)
    ground = cos_a * rt * speed / rp
    far = int(np.argmax(ranges))
    sw = rslc.swath(frequency)
    bandwidth = float(sw["processedAzimuthBandwidth"][()]) if "processedAzimuthBandwidth" in sw else grid.prf
    aperture = bandwidth * grid.wavelength * float(ranges[far]) / (2.0 * float(speed[far]) * float(ground[far]))
    return (float(lead.min()), float(lead.max())), aperture


def timing_report(rslc, l0b=None, frequency="A", tolerance=TOLERANCE):
    """Check the pulse timing behind an RSLC and place each defect in its zero-Doppler time.

    Parameters
    ----------
    rslc : str, Path or `nisar_tools.rslc.RSLC`
    l0b : list, optional
        The L0Bs it was focused from: local paths, URLs or `PulseTiming`s.
        Default: the RSLC's `l0bGranules`, looked up on ASF and read remotely.
    frequency : str
        The band whose geometry places the problems.

    Returns
    -------
    TimingReport
        A pixel whose beam-centre crossing is within half an aperture of a run's
        edge mixes good and bad echoes (`transitions`); one wholly inside a run
        of slipped echoes is just shifted by a pulse (`full`). The L0Bs'
        `masked_segments` are in `masked` (not for `PulseTiming`s given as `l0b`).
    """
    from .rslc import RSLC

    own = not isinstance(rslc, RSLC)
    r = RSLC(rslc) if own else rslc
    try:
        if l0b is None:
            from .download import l0b_url

            names = r._root["metadata/processingInformation/inputs/l0bGranules"][()]
            l0b = [l0b_url(Path(_decode(n)).stem) for n in np.atleast_1d(names)]
        timings = [x if isinstance(x, PulseTiming) else pulse_timing(x, frequency, tolerance) for x in l0b]
        (lead_min, lead_max), aperture = _beam_geometry(r, frequency)
        half = 0.5 * aperture
        span = (float(r.zero_doppler_time[0]), float(r.zero_doppler_time[-1]))
        problems = []
        for pt in timings:
            shift = (pt.epoch - r.ref_epoch) / np.timedelta64(1, "s")
            for s in pt.segments():
                a, b = s["start"] + shift, s["end"] + shift
                full = (a + lead_max + half, b + lead_min - half)
                edges = [(x + lead_min - half, x + lead_max + half) for x in (a, b)]
                problems.append(dict(s, granule=pt.granule, start=a, end=b,
                                     full=full if full[0] < full[1] else None, transitions=edges))
        masked = []
        for x in l0b:
            if isinstance(x, PulseTiming):
                continue                             # its file is not at hand
            for m in masked_segments(x, frequency):
                shift = (m.epoch - r.ref_epoch) / np.timedelta64(1, "s")
                first = None if m.first_valid is None else m.first_valid + shift
                wrong = ((m.start + shift if first is None else first) + lead_min, m.end + shift + lead_max + half)
                masked.append(dict(granule=m.granule, start=m.start + shift, end=m.end + shift, first_valid=first,
                                   empty=m.empty, leading=m.leading, reaches=_overlap(wrong, span)))
        prf_product = float(r.swath(frequency)["nominalAcquisitionPRF"][()])
        if timings:
            # the L0B ISCE3 took the PRF from is the one whose tags give the product's value
            used = min(timings, key=lambda pt: abs(pt.prf_from_tags - prf_product))
            expected, commanded = used.prf_from_model, used.prf_commanded
        else:
            expected = commanded = prf_product
        return TimingReport(granule=r.granule_id or Path(r.path).stem, timings=timings, problems=problems,
                            prf_product=prf_product, prf_expected=expected, prf_commanded=commanded, span=span,
                            lead=(lead_min, lead_max), aperture=aperture, masked=masked)
    finally:
        if own:
            r.close()


#: Attribute of an RSLC's `science/LSAR/RSLC` group naming the L0B bands (`granule__band`) whose slant-range axis was
#: moved to their samples before focusing (`nisar_tools.focus.run_focus`), as JSON: metres by name.
RANGE_MARK = "nisar_tools_range_offsets_removed"


def _ranges_corrected(rslc):
    """The `granule__band` names of `RANGE_MARK`, empty for an RSLC focused as the L0Bs say."""
    import json

    mark = rslc._root.attrs.get(RANGE_MARK)
    return set() if mark is None else set(json.loads(_decode(mark)))


@dataclasses.dataclass
class RangeReport:
    """A band's slant-range error over an RSLC, from the L0Bs it was focused from (`range_report`).

    Pass it as `geocode_rslc(range_shift={"B": report})`. `offsets` are the L0Bs'
    `RangeOffset`s and `times` their first and last pulses (s since the RSLC's
    epoch), in order. `calibration` (m) is added everywhere: band B's own
    measured delay, which the L0B's windows do not show. Within half an aperture
    of an edge between L0Bs whose offsets differ, the image mixes echoes placed
    by both (`transition`).
    """

    granule: str
    frequency: str
    offsets: list
    times: np.ndarray
    lead: tuple
    aperture: float
    calibration: float

    def __call__(self, t, r=None):
        return self.shift(t, r)

    def shift(self, t, r=None):
        """Metres to add to the band's slant range at zero-Doppler time `t` (and any range `r`): its L0B's offset and
        the calibration."""
        pulse = np.asarray(t, float) - 0.5 * sum(self.lead)           # when the beam centre crossed the target
        edges = 0.5 * (self.times[:-1, 1] + self.times[1:, 0])
        metres = np.array([o.offset for o in self.offsets])
        return metres[np.searchsorted(edges, pulse)] + self.calibration

    def transition(self, t):
        """Where the aperture takes in echoes of two L0Bs with different offsets."""
        t = np.asarray(t, float)
        half, out = 0.5 * self.aperture, np.zeros(np.shape(t), bool)
        for i in range(len(self.offsets) - 1):
            if self.offsets[i].clocks != self.offsets[i + 1].clocks:
                out |= ((t >= self.times[i + 1, 0] + self.lead[0] - half)
                        & (t <= self.times[i, 1] + self.lead[1] + half))
        return out

    def summary(self):
        """One line per L0B, for logs."""
        rows = [f"{self.granule}: band {self.frequency}'s slant range by L0B (plus {self.calibration} m calibration)"]
        return "\n".join(rows + [f"  {a:9.1f}..{b:9.1f} s  {o.summary()}"
                                 for o, (a, b) in zip(self.offsets, self.times)])


def range_report(rslc, frequency="B", l0b=None, calibration=None):
    """A band's slant-range error over an RSLC, from the receive windows of the L0Bs it was focused from.

    Parameters
    ----------
    rslc : str, Path or `nisar_tools.rslc.RSLC`
    frequency : str
        The band. Band A is right in NISAR's 40 MHz modes (see `range_offset`).
    l0b : list, optional
        The L0Bs: local paths, URLs or `RangeOffset`s. Default: the RSLC's
        `l0bGranules`, looked up on ASF and read remotely (their window
        settings, about 50-150 MB each).
    calibration : float, optional
        Metres added to every offset. Default: `nisar_tools.qa.B_CALIBRATION_M`
        for band B, 0 for band A.

    Returns
    -------
    RangeReport
        An L0B whose axis was corrected before focusing (`nisar_tools.focus.refocus`)
        counts as right.
    """
    from .qa import B_CALIBRATION_M
    from .rslc import RSLC

    own = not isinstance(rslc, RSLC)
    r = RSLC(rslc) if own else rslc
    try:
        if frequency not in r.frequencies:
            raise ValueError(f"{r.granule_id or Path(r.path).stem} has no band {frequency}")
        if l0b is None:
            from .download import l0b_url

            names = r._root["metadata/processingInformation/inputs/l0bGranules"][()]
            l0b = [l0b_url(Path(_decode(n)).stem) for n in np.atleast_1d(names)]
        done = _ranges_corrected(r)
        offsets = []
        for x in l0b:
            o = x if isinstance(x, RangeOffset) else range_offset(x, frequency)
            if f"{o.granule}__{frequency}" in done:
                o = dataclasses.replace(o, clocks=0, corrected=True)
            offsets.append(o)
        lead, aperture = _beam_geometry(r, frequency)
        epoch = [(o.epoch - r.ref_epoch) / np.timedelta64(1, "s") for o in offsets]
        order = np.argsort([e + o.start for e, o in zip(epoch, offsets)])
        times = np.array([[epoch[i] + offsets[i].start, epoch[i] + offsets[i].end] for i in order]).reshape(-1, 2)
        return RangeReport(granule=r.granule_id or Path(r.path).stem, frequency=frequency,
                           offsets=[offsets[i] for i in order], times=times, lead=lead, aperture=aperture,
                           calibration=(B_CALIBRATION_M if frequency == "B" else 0.0) if calibration is None
                           else float(calibration))
    finally:
        if own:
            r.close()
