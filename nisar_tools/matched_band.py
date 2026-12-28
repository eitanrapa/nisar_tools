"""NISAR's band A at band B's range resolution, for ionospheric screens.

A split spectrum compares two bands of one acquisition, and in NISAR's modes they do not see the ground equally
sharply: the main band A has 40 MHz of range bandwidth and samples of about 3 m in slant range, the side band B 5 MHz
and 25 m. On flat ground that does not matter. On a slope each pixel holds a piece of hillside, which it is flattened
as if it all lay at the pixel's own height, and what both bands have wrong alike there (an elevation model that is not
where the echo comes from, an image a few metres off in range) enters a 25 m pixel's phase and a 3 m pixel's in
different amounts. The difference follows the slopes and grows with the distance between the two orbits, like a height
error, and the split spectrum multiplies it by 12: on two NISAR pairs over northern California whose orbits lay 190 and
125 m apart, forested mountains carried up to 14 mm of false ionosphere after a 10 km low-pass.

With band A cut to band B's range spectrum both bands hold the same piece of ground, whatever they have wrong alike
falls out of their difference: on those two pairs 6 % and 1 % of the slopes' part was left. The interferogram that is
corrected keeps the whole band A: the narrow one is for the screen only.

Both bands should be geocoded with `delay_at_ground=True` as well (`nisar_tools.dry_delay`): ISCE3 takes the
troposphere's delay out pixel by pixel, each for the ground at its own range, which jumps between band B's 25 m pixels on
slopes that face the radar. Geocoded with this package, the first pair's screen lay 5.9 mm rms from the best one in
forested mountains with the whole band A, 2.6 mm with the cut one, and 0.3 mm with the delay moved to the ground too
(0.3 mm in forested hills, after 3.7 and 1.6).

`MatchedRSLC` is an RSLC whose band A is cut that way. `geocode_rslc(rslc, out, dem, match_bandwidth="B")` geocodes it,
onto band B's posting, into a GSLC that both screens take (`nisar_tools.ionosphere.dual_frequency_screen(matched=)`,
`nisar_tools.split_spectrum.gslc_cells`).

The cut has to come before the geocoding. A GSLC is flattened pixel by pixel, and over rough ground that leaves band
A's spectrum white along the look: a filter on the map changes nothing of what is wrong. So it needs the RSLCs, and
two GSLCs as ASF ships them cannot be matched.
"""

import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
from scipy import fft

from .geometry import SPEED_OF_LIGHT
from .rslc import RSLC

#: Two bandwidths further apart than this factor do not match (`warn_unmatched`).
MATCH_TOLERANCE = 1.25


def _nesting(rslc, band, to):
    """Samples of `band` per sample of `to`: a whole number, with both range grids starting at one range."""
    if band not in rslc.frequencies or to not in rslc.frequencies:
        raise ValueError(f"{rslc.granule_id} has bands {rslc.frequencies}: band {band} cannot be matched to band {to}")
    fine, coarse = rslc.radar_grid(band), rslc.radar_grid(to)
    ratio = coarse.range_pixel_spacing / fine.range_pixel_spacing
    factor = int(round(ratio))
    if factor < 2 or abs(ratio - factor) > 1e-6 or abs(fine.starting_range - coarse.starting_range) > 1e-3:
        raise NotImplementedError(
            f"band {to}'s range grid ({coarse.range_pixel_spacing:.4f} m from {coarse.starting_range:.3f} m) is not "
            f"nested in band {band}'s ({fine.range_pixel_spacing:.4f} m from {fine.starting_range:.3f} m)")
    return factor


def _extents(rslc, band, factor=1):
    """`(lines, 2)`: each line's first valid sample and the end of its last sub-swath, in samples `factor` times as
    long (whole ones only)."""
    valid = [v for v in rslc.valid_samples(band)]
    if not valid:
        grid = rslc.radar_grid(band)
        valid = [np.tile(np.array([0, grid.width]), (grid.length, 1))]
    first = np.min([np.where(v[:, 1] > v[:, 0], v[:, 0], np.iinfo(np.int64).max) for v in valid], axis=0)
    end = np.max([np.where(v[:, 1] > v[:, 0], v[:, 1], 0) for v in valid], axis=0)
    empty = end <= 0
    out = np.stack([-(-np.where(empty, 0, first) // factor), np.where(empty, 0, end) // factor], axis=1)
    return out


def matching_window(rslc, band="A", to="B", polarization=None, blocks=48, lines=64, samples=512, windows=4):
    """What `band`'s range spectrum has to be multiplied by to take `to`'s shape: `(offsets, amplitude)`.

    `offsets` are range frequencies from the band's own centre (Hz), over `to`'s sampling rate. The amplitude is the
    root of the ratio of the two bands' mean range power spectra, read on the same ground in this image: `blocks`
    pieces of `lines` lines along it, each with up to `windows` stretches of `samples` samples of `to`, and the median
    of the blocks, so that one with interference does not count. Band B's spectrum is neither flat nor centred (half
    its power lies between -2.2 and +1.8 MHz in the 40 + 5 MHz mode), so a plain band-pass would not match it.
    It is scaled to 1 in the middle eighth of the band.
    """
    from .qa import _shared_polarization

    factor = _nesting(rslc, band, to)
    pol = _shared_polarization(rslc, polarization)
    fine, coarse = rslc.reader(band, pol), rslc.reader(to, pol)
    length = min(rslc.radar_grid(band).length, rslc.radar_grid(to).length)
    width = min(rslc.radar_grid(band).width // factor, rslc.radar_grid(to).width)
    inside = np.stack([np.maximum(_extents(rslc, band, factor)[:, 0], _extents(rslc, to)[:, 0]),
                       np.minimum(_extents(rslc, band, factor)[:, 1], _extents(rslc, to)[:, 1])], axis=1)
    lines = min(int(lines), length)
    wide = inside[:, 1] - inside[:, 0]
    samples = min(int(samples), width, int(np.median(wide[wide > 0])) if (wide > 0).any() else width)
    samples -= samples % 2
    half, n_fine = samples // 2, samples * factor
    taper = np.hanning(samples + 1)[:-1].astype(np.float32)
    taper_fine = np.hanning(n_fine + 1)[:-1].astype(np.float32)
    ratios = []
    for l0 in np.unique(np.linspace(0, length - lines, min(int(blocks), length // lines) + 2).astype(int)[1:-1]):
        lo, hi = int(inside[l0:l0 + lines, 0].max()), int(inside[l0:l0 + lines, 1].min())
        room = hi - lo - samples
        if room < 0:
            continue
        p_fine, p_coarse, n = np.zeros(samples), np.zeros(samples), 0
        for s0 in np.unique(np.linspace(lo, lo + room, min(int(windows), room // samples + 1)).astype(int)):
            a = np.asarray(fine[l0:l0 + lines, s0 * factor:(s0 + samples) * factor], np.complex64)
            b = np.asarray(coarse[l0:l0 + lines, s0:s0 + samples], np.complex64)
            whole = (np.isfinite(a).all(1) & np.isfinite(b).all(1) & (np.mean(a == 0, axis=1) < 0.01)
                     & (np.mean(b == 0, axis=1) < 0.01))
            if not whole.any():
                continue
            za = fft.fft(a[whole] * taper_fine, axis=1)
            p_fine += (np.abs(np.concatenate([za[:, :half], za[:, n_fine - half:]], axis=1)) ** 2).sum(0)
            p_coarse += (np.abs(fft.fft(b[whole] * taper, axis=1)) ** 2).sum(0)
            n += int(whole.sum())
        if n:
            ratios.append((p_coarse / p_coarse.mean(), p_fine / p_fine.mean()))
    if not ratios:
        raise ValueError(f"{rslc.granule_id}: no place where both bands are valid over {samples} samples of band {to}")
    power = np.median([r[0] for r in ratios], axis=0) / np.median([r[1] for r in ratios], axis=0)
    rate = SPEED_OF_LIGHT / (2.0 * rslc.radar_grid(to).range_pixel_spacing)
    offsets = np.fft.fftshift(np.fft.fftfreq(samples, 1.0 / rate))
    power = np.fft.fftshift(power)
    padded = np.concatenate([power[-1:], power, power[:1]])
    power = (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0
    middle = np.abs(offsets) <= float(rslc.swath(to)["processedRangeBandwidth"][()]) / 8.0
    return offsets, np.sqrt(power / np.median(power[middle]))


class MatchedRSLC(RSLC):
    """An `RSLC` whose band `band` has the range spectrum of band `to`, on `to`'s range sampling.

    It reads like the RSLC it is made from, on the same open file, except for that band's image, range grid and valid
    samples: band A's centre frequency, Doppler and range, with samples 8 times as long in the 40 + 5 MHz mode.
    `geocode_rslc(match_bandwidth="B")` makes one by itself.

    `window` is `matching_window`'s `(offsets, amplitude)` (default: read from this image). The cut image is made when
    it is first read and kept in memory (3 GB per polarization for a frame of the 40 + 5 MHz mode); `workers` threads
    make it.
    """

    def __init__(self, rslc, band="A", to="B", window=None, workers=None):
        self.source = rslc if isinstance(rslc, RSLC) else RSLC(rslc)
        self.__dict__.update({k: v for k, v in self.source.__dict__.items() if k != "source"})
        self.band, self.to, self.workers = band, to, workers
        self.factor = _nesting(self.source, band, to)
        fine = self.source.radar_grid(band)
        self._matched_grid = replace(fine, range_pixel_spacing=fine.range_pixel_spacing * self.factor,
                                     width=fine.width // self.factor)
        self.window = (matching_window(getattr(self.source, "source", self.source), band, to) if window is None
                       else tuple(np.asarray(w, float) for w in window))
        self._images, self._lock = {}, threading.Lock()

    @property
    def range_bandwidth(self):
        """The matched band's range bandwidth (Hz): `to`'s."""
        return float(self.source.swath(self.to)["processedRangeBandwidth"][()])

    @property
    def description(self):
        """What the matched band is, in words, for a product's metadata."""
        return (f"band {self.band} cut to band {self.to}'s range spectrum and sampling "
                "(nisar_tools.matched_band), for ionospheric screens")

    def radar_grid(self, frequency):
        """The band's radar grid; the matched band's has `to`'s range spacing."""
        return self._matched_grid if frequency == self.band else self.source.radar_grid(frequency)

    def valid_samples(self, frequency):
        """Per-subswath `[first, end)` valid samples; the matched band's in its own, longer samples."""
        valid = self.source.valid_samples(frequency)
        if frequency != self.band:
            return valid
        out = []
        for v in valid:
            some = v[:, 1] > v[:, 0]
            first = np.where(some, -(-v[:, 0] // self.factor), 0)
            end = np.where(some, np.minimum(v[:, 1] // self.factor, self._matched_grid.width), 0)
            out.append(np.stack([first, np.maximum(end, first)], axis=1))
        return out

    def default_posting(self, frequency):
        """The band's GSLC posting; the matched band's is `to`'s."""
        return self.source.default_posting(self.to if frequency == self.band else frequency)

    def reader(self, frequency, polarization):
        """The band's image; the matched band's as an array in memory."""
        if frequency != self.band:
            return self.source.reader(frequency, polarization)
        with self._lock:
            if polarization not in self._images:
                self._images[polarization] = self._cut(polarization)
            return self._images[polarization]

    def _cut(self, polarization):
        import os

        reader = self.source.reader(self.band, polarization)
        fine, grid, k = self.source.radar_grid(self.band), self._matched_grid, self.factor
        n, m, width = fine.length, fine.width, grid.width
        size = fft.next_fast_len(width + 64)                      # zeros behind the line: nothing wraps around
        while size % 2:
            size = fft.next_fast_len(size + 1)
        long, half = size * k, size // 2
        at = np.fft.fftfreq(size, 2.0 * grid.range_pixel_spacing / SPEED_OF_LIGHT)
        weight = (np.interp(at, *self.window, left=0.0, right=0.0) / k).astype(np.float32)
        out = np.zeros((n, width), np.complex64)
        chunks = getattr(self.source.image(self.band, polarization), "chunks", None)
        step = chunks[0] if chunks else 256

        def lines(first):
            rows = np.asarray(reader[first:min(first + step, n), 0:m])
            for a in range(0, rows.shape[0], 64):
                z = np.where(np.isfinite(rows[a:a + 64]), rows[a:a + 64], 0).astype(np.complex64)
                there = np.zeros((z.shape[0], width * k), bool)   # a sample is blank where the fine ones around it are
                there[:, k // 2:] = z[:, :width * k - k // 2] != 0
                Z = fft.fft(z, long, axis=1)
                Z = np.concatenate([Z[:, :half], Z[:, long - half:]], axis=1) * weight
                z = fft.ifft(Z, axis=1)[:, :width]
                out[first + a:first + a + z.shape[0]] = np.where(there.reshape(-1, width, k).any(2), z, 0)

        with ThreadPoolExecutor(self.workers or os.cpu_count() or 1) as pool:
            list(pool.map(lines, range(0, n, step)))
        if hasattr(self.source, "forget"):                  # a `DelayedRSLC`: band A's delays are not needed any more
            self.source.forget(self.band)
        return out

    def close(self):
        """Close the HDF5 file, the source RSLC's too."""
        self._images.clear()
        self.source.close()
        self._file = None


class SampleScaled:
    """A registration given in a band's own samples, for the same band on samples `factor` times as long."""

    def __init__(self, registration, factor):
        self.registration, self.factor = registration, float(factor)

    def __call__(self, x, y):
        lines, samples = self.registration(x, y)
        return lines, np.asarray(samples, float) / self.factor

    @property
    def carrier_lines(self):
        """The registration's own `carrier_lines`, None if it has none."""
        return getattr(self.registration, "carrier_lines", None)


def warn_unmatched(bandwidth_a, bandwidth_b, stacklevel=3):
    """Warn where an ionospheric screen is about to be made from two bands of different range resolution."""
    if not bandwidth_a or not bandwidth_b:
        return
    a, b = float(bandwidth_a), float(bandwidth_b)
    if max(a, b) / min(a, b) <= MATCH_TOLERANCE:
        return
    warnings.warn(
        f"The two bands have {a / 1e6:g} and {b / 1e6:g} MHz of range bandwidth, so on slopes they do not see the same "
        "ground, and the screen takes up a false ionosphere that follows the relief and grows with the distance "
        "between the orbits. Geocode band A at band B's resolution for the screen: "
        "geocode_rslc(..., match_bandwidth=\"B\") (see nisar_tools.matched_band; it needs the RSLCs).",
        RuntimeWarning, stacklevel=stacklevel)
