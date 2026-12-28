"""The dry troposphere delay of ISCE3's focusing: off an RSLC's pixels, on at a map's ground points.

ISCE3 focuses each pixel for the ground point that lies at the pixel's own range, and allows for the dry delay there
(`dryTropoDelayTSX`): 2.3 m x exp(-height / 6000 m) / cos(incidence), one way. An RSLC therefore carries, pixel by pixel,
the phase `4 pi delay / wavelength` of *that pixel's* ground: 2.5 rad for every 100 m of height. On gentle ground this is
a smooth phase. Where a slope faces the radar several ground points lie at one range, ISCE3's search ends on one of them,
and the next pixel's may end on another, hundreds of metres higher or lower. An interpolation across such pixels mixes
phases that do not belong together. The two bands sample the slope differently (3 m and 25 m in the 40 + 5 MHz mode), so
their errors differ, and a split spectrum multiplies the difference by 12.

The cure is to give the image the delay back at its pixels, with the same ground points that ISCE3 took: what is left is
the echoes' own signal, which is smooth. It is interpolated, and the delay is taken out again at each map pixel's own
ground point. `geocode_rslc(delay_at_ground=True)` does this. No weather enters: the formula depends on height and
incidence only, so it is all but the same on every date. For an ionospheric screen use it together with
`match_bandwidth="B"` (`nisar_tools.matched_band`): the errors that the two take out partly cancel.

`DelayedRSLC` is the image with the delay back in; `PixelDelay` finds ISCE3's ground points and their delay;
`delay_at` is the delay of a given ground point. The height enters ISCE3's range history too, about 5 % as strongly; that
is left as it is.
"""

import threading
import warnings
from collections import OrderedDict
from concurrent.futures import Future

import numpy as np

from . import radar
from .dem import DEMInterpolator, interpolate_dem_window
from .rslc import RSLC

#: `dryTropoDelayTSX`: the delay at sea level, looking straight down (m), and the height over which it falls by e (m).
ZENITH_DELAY = 2.3
SCALE_HEIGHT = 6000.0


def dry_delay(height, cos_incidence):
    """ISCE3's dry troposphere delay (`dryTropoDelayTSX`), one way in metres."""
    return ZENITH_DELAY * np.exp(-np.asarray(height, float) / SCALE_HEIGHT) / cos_incidence


def _up(lon, lat):
    """The ellipsoid's normal at `lon`, `lat` (rad)."""
    cl = np.cos(lat)
    return np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)], axis=-1)


def delay_at(orbit, t, lon, lat, height):
    """`dry_delay` (m) of ground points (`lon`, `lat` in rad, `height` in m) seen at their zero-Doppler times `t` (s)."""
    sight = orbit.interpolate(t)[0] - radar.lonlat_to_xyz(lon, lat, height)
    return dry_delay(height, radar._dot(sight, _up(lon, lat)) / radar._norm(sight))


def _zero_brent(f, n, lo, hi, tol):
    """ISCE3's `find_zero_brent`, step by step, for `n` functions at once: which of several zeros it ends on is part of
    the answer. `f(x, which)` evaluates functions `which` at `x`; `tol` is one number per function. NaN: none found."""
    a, b, live = np.full(n, float(lo)), np.full(n, float(hi)), np.arange(n)
    fa, fb = f(a, live), f(b, live)
    root = np.where(fa == 0, a, np.where(fb == 0, b, np.nan))
    go = (fa != 0) & (fb != 0) & np.isfinite(fa) & np.isfinite(fb) & (np.signbit(fa) != np.signbit(fb))
    live, a, b, fa, fb, tol = (v[go] for v in (live, a, b, fa, fb, np.broadcast_to(np.asarray(tol, float), (n,))))
    c, fc, d = a.copy(), fa.copy(), b - a
    e, most = d.copy(), 3 * np.ceil(np.log2(np.abs(a - b) / tol))
    step = 0
    while live.size:
        swap = np.abs(fc) < np.abs(fb)
        a, b, c = np.where(swap, b, a), np.where(swap, c, b), np.where(swap, b, c)
        fa, fb, fc = np.where(swap, fb, fa), np.where(swap, fc, fb), np.where(swap, fb, fc)
        near, half = 2 * np.finfo(float).eps * np.abs(b) + 0.5 * tol, 0.5 * (c - b)
        done = (np.abs(half) <= near) | (fb == 0)
        root[live[done]] = b[done]
        go = ~done & (step < most)
        if not go.all():
            live, a, b, c, d, e, fa, fb, fc, tol, most, near, half = (
                v[go] for v in (live, a, b, c, d, e, fa, fb, fc, tol, most, near, half))
            if not live.size:
                break
        with np.errstate(divide="ignore", invalid="ignore"):
            s, q, r = fb / fa, fa / fc, fb / fc
            secant = a == c
            p = np.where(secant, 2 * half * s, s * (2 * half * q * (q - r) - (b - a) * (r - 1.0)))
            q = np.where(secant, 1.0 - s, (q - 1.0) * (r - 1.0) * (s - 1.0))
            q, p = np.where(p > 0, -q, q), np.abs(p)
            halve = ((np.abs(e) < near) | (np.abs(fa) <= np.abs(fb)) | (2 * p >= 3 * half * q - np.abs(near * q))
                     | (p >= np.abs(0.5 * e * q)))
            d, e = np.where(halve, half, p / q), np.where(halve, half, d)
        a, fa = b, fb
        b = np.where(np.abs(d) <= near, np.where(half <= 0, b - near, b + near), b + d)
        fb = f(b, live)
        same = np.signbit(fb) == np.signbit(fc)
        c, fc, d, e = np.where(same, a, c), np.where(same, fa, fc), np.where(same, b - a, d), np.where(same, b - a, e)
        step += 1
    return root


class PixelDelay:
    """`dry_delay` at the ground point that ISCE3's focusing took for each pixel of a radar grid.

    `delay(first, last)` gives whole lines, `(lines, width)` in metres. ISCE3 looks for the zero of a point's height
    above the elevation model between look angles 0 and 90 degrees (`rdr2geo_bracket`). Where only one ground point lies
    at a pixel's range any search ends on it, so there the delay is read off a profile of the ground across the swath, a
    point every `spacing` metres on lines at most `apart` metres from each other. Every other pixel (one or two in a
    hundred in steep mountains) goes through ISCE3's own search (`_zero_brent`).

    Against a C++ copy of ISCE3's search, itself checked on ISCE3's output, seven blocks of three NISAR images agree to
    0.06 to 0.14 mm rms. Of the pixels with several ground points 1 in 500 ends on another one, of the others less than
    1 in 30,000.

    `dem` must be the elevation model the image was focused with (NISAR's; `nisar_tools.dem.stage_nisar_dem`), and
    `orbit` the RSLC's own. The model is read once, over the image. Threads may share an instance.
    """

    #: How far from a pixel's range (m) the ground must rise steadily for the pixel to have one ground point only, and
    #: how fast the range must grow along the ground there for that (m per m).
    MARGIN = 15.0
    STEADY = (0.1, 3.0)
    #: The search's tolerance in height (m). ISCE3's is 1e-5; this one takes the same steps and stops one or two earlier.
    TOLERANCE = 0.01

    def __init__(self, grid, orbit, dem, spacing=10.0, apart=20.0):
        self.grid, self.orbit, self.spacing = grid, orbit, float(spacing)
        self.dem = dem if isinstance(dem, DEMInterpolator) else DEMInterpolator(dem)
        speed = float(radar._norm(orbit.interpolate(np.array([grid.sensing_mid]))[1])[0])
        self.every = max(1, int(apart * grid.prf / speed))
        self.range = grid.slant_range(np.arange(grid.width))
        self._lock, self._loaded = threading.Lock(), None

    # -- the elevation model, as ISCE3 reads it while focusing ------------------
    def _model(self):
        with self._lock:
            if self._loaded is None:
                lon, lat = np.concatenate([radar.geo_perimeter(self.grid, self.orbit, h, 11)[:, :2]
                                           for h in (-500.0, 9000.0)]).T
                x, y = self.dem.to_dem_xy(lon, lat)
                more = 0.1 * max(np.ptp(x), np.ptp(y))
                z, x0, y0 = self.dem.load(np.min(x) - more, np.max(x) + more, np.min(y) - more, np.max(y) + more)
                if z is None:
                    raise ValueError(f"{self.dem.path}: the elevation model does not reach the image")
                self._loaded = z, x0, y0, float(np.nanmin(z)), float(np.nanmax(z))
            return self._loaded

    def heights(self, lon, lat):
        """Heights at `lon`, `lat` (rad), as ISCE3's focusing interpolates them."""
        z, x0, y0 = self._model()[:3]
        x, y = self.dem.to_dem_xy(lon, lat)
        return interpolate_dem_window(z, x0, y0, self.dem.dx, self.dem.dy, x, y, self.dem.ref_height)

    def _nearest(self, lon, lat):
        z, x0, y0 = self._model()[:3]
        x, y = self.dem.to_dem_xy(lon, lat)
        i, j = np.rint((y - y0) / self.dem.dy).astype(np.int64), np.rint((x - x0) / self.dem.dx).astype(np.int64)
        inside = (i >= 0) & (i < z.shape[0]) & (j >= 0) & (j < z.shape[1])
        return np.where(inside, z[np.where(inside, i, 0), np.where(inside, j, 0)], self.dem.ref_height)

    # -- geometry of the zero-Doppler plane -------------------------------------
    def _plane(self, t):
        """The platform at times `t` and, across the track, the directions towards the swath and down (ISCE3's)."""
        position, velocity = self.orbit.interpolate(t)
        along = radar._normalized(velocity)
        across = radar._normalized(np.cross(along, position))
        down = np.cross(along, across)
        return position, across if str(self.grid.look_side).lower() == "right" else -across, down

    @staticmethod
    def _points(plane, a, b):
        """`(lon, lat, height)` of the points `a` m across and `b` m down from the platforms."""
        position, across, down = (v[:, None, :] if a.ndim == 2 else v for v in plane)
        llh = radar.xyz_to_lonlat(position + a[..., None] * across + b[..., None] * down)
        return llh[..., 0], llh[..., 1], llh[..., 2]

    # -- one ground point per range ---------------------------------------------
    def _profiles(self, t):
        """Ranges and delays of the ground every `spacing` m across the swath, `(lines, points)`."""
        grid, plane = self.grid, self._plane(t)
        low, high = self._model()[3:]
        above = -radar._dot(plane[0], plane[2])                          # the platform over the Earth's centre
        first = tuple(v[:1] for v in plane)

        def angle(r, radius):
            return np.arccos(np.clip((above[0] ** 2 + radius ** 2 - r ** 2) / (2 * above[0] * radius), -1, 1))

        radius = 6371000.0
        for _ in range(3):                                               # so that the profile starts near sea level
            f = np.array([angle(grid.mid_range, radius)])
            radius -= self._points(first, radius * np.sin(f), above[:1] - radius * np.cos(f))[2][0]
        reach = self.MARGIN + 200.0
        f0 = angle(grid.starting_range - reach + min(low, 0.0), radius)
        f1 = angle(grid.end_range + reach + max(high, 0.0), radius)
        f = f0 + np.arange(int((f1 - f0) * radius / self.spacing) + 2) * self.spacing / radius
        sine, cosine = np.sin(f)[None], np.cos(f)[None]
        a, b = np.broadcast_to(radius * sine, (t.size, f.size)), above[:, None] - radius * cosine
        lon, lat, h = self._points(plane, a, b)
        out = radius + (self._nearest(lon, lat) - h)                     # near the ground, then onto it along the normal
        a, b = out * sine, above[:, None] - out * cosine
        lon, lat, h = self._points(plane, a, b)
        ground, up = self.heights(lon, lat), _up(lon, lat)
        towards, downwards = (np.einsum("lpk,lk->lp", up, v) for v in plane[1:])
        a, b = a + (ground - h) * towards, b + (ground - h) * downwards
        r = np.hypot(a, b)
        return r, dry_delay(ground, -(a * towards + b * downwards) / r)

    def _read(self, r, delay):
        """The delay at the pixels' ranges on one profile, and where more than one ground point may lie at the range."""
        x, n = self.range, r.size
        growth = np.diff(r)
        odd = np.zeros(n, np.int64)
        np.cumsum(~((growth > self.STEADY[0] * self.spacing) & (growth < self.STEADY[1] * self.spacing)), out=odd[1:])
        farthest, nearest = np.maximum.accumulate(r), np.minimum.accumulate(r[::-1])[::-1]
        i = np.searchsorted(farthest, x - self.MARGIN, side="right")     # the first point beyond the margin's near end
        k = np.searchsorted(nearest, x + self.MARGIN, side="left") - 1   # the last point before its far end
        many = (i == 0) | (i >= n) | (k >= n - 1)
        first, last = np.minimum(np.maximum(i - 1, 0), n - 1), np.clip(k + 1, 0, n - 1)
        many |= (last <= first) | (odd[last] > odd[first])
        c = np.clip(np.searchsorted(farthest, x, side="right") - 1, 0, n - 2)
        w = (x - r[c]) / np.where(growth[c] == 0, 1.0, growth[c])
        many |= ~((w >= 0) & (w <= 1))
        return delay[c] + w * (delay[c + 1] - delay[c]), many

    # -- several: ISCE3's own search ----------------------------------------------
    def search(self, line, sample):
        """`(delay, height)` of single pixels' ground points by ISCE3's own search; NaN where it finds none."""
        times, which = np.unique(np.asarray(line), return_inverse=True)
        plane = self._plane(self.grid.sensing_time(times))
        r = self.range[np.asarray(sample)]

        def points(look, i):
            return self._points(tuple(v[which[i]] for v in plane), r[i] * np.sin(look), r[i] * np.cos(look))

        def above(look, i):
            lon, lat, h = points(look, i)
            return h - self.heights(lon, lat)

        look = _zero_brent(above, r.size, 0.0, np.pi / 2, self.TOLERANCE / r)
        delay, height = np.full(r.size, np.nan), np.full(r.size, np.nan)
        i = np.flatnonzero(np.isfinite(look))
        if i.size:
            lon, lat, height[i] = points(look[i], i)
            up, across, down = _up(lon, lat), plane[1][which[i]], plane[2][which[i]]
            cosine = -(np.sin(look[i]) * radar._dot(up, across) + np.cos(look[i]) * radar._dot(up, down))
            delay[i] = dry_delay(height[i], cosine)
        return delay, height

    def delay(self, first, last):
        """The delay (m, one way) at every pixel of lines `first` to `last` (exclusive), 32-bit."""
        n, width = last - first, self.grid.width
        at = np.unique(np.append(np.arange(0, n, self.every), n - 1))
        r, delay = self._profiles(self.grid.sensing_time(first + at))
        values, many = np.empty((at.size, width), np.float32), np.empty((at.size, width), bool)
        for k in range(at.size):
            values[k], many[k] = self._read(r[k], delay[k])
        out, several = np.empty((n, width), np.float32), np.empty((n, width), bool)
        after = np.minimum(np.searchsorted(at, np.arange(n), side="left"), at.size - 1)
        for i, k in enumerate(after):                                    # between two profiles, at the same range
            j = k if at[k] == i else k - 1
            w = np.float32(0.0 if j == k else (i - at[j]) / (at[k] - at[j]))
            np.multiply(values[j], 1 - w, out=out[i])
            out[i] += w * values[k]
            np.logical_or(many[j], many[k], out=several[i])
        line, sample = np.nonzero(several)
        if line.size:
            out[line, sample] = self.search(first + line, sample)[0]
            for i in np.unique(line[~np.isfinite(out[line, sample])]):   # no ground found: as the pixels beside it
                bad = ~np.isfinite(out[i])
                out[i, bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), out[i, ~bad]) if not bad.all() else 0.0
        return out


class _DelayedReader:
    """One image layer with the delay back in its phase, read like the layer itself: `reader[l0:l1, s0:s1]`."""

    def __init__(self, reader, blocks, wavelength):
        self.reader, self.blocks, self.factor = reader, blocks, np.float32(4 * np.pi / wavelength)
        self.shape, self.dtype, self.ndim = blocks.shape, np.dtype(np.complex64), 2

    def __getitem__(self, key):
        lines, samples = (slice(*k.indices(n)) for k, n in zip(key, self.shape))
        z = np.array(self.reader[lines, samples], np.complex64)
        size = self.blocks.lines
        for i in range(lines.start // size, (lines.stop - 1) // size + 1) if z.size else ():
            l0, l1 = max(lines.start, i * size), min(lines.stop, (i + 1) * size)
            phase = self.factor * self.blocks[i][l0 - i * size:l1 - i * size, samples]
            turn = np.empty(phase.shape, np.complex64)
            np.cos(phase, out=turn.real)
            np.negative(np.sin(phase, out=turn.imag), out=turn.imag)
            z[l0 - lines.start:l1 - lines.start] *= turn
        return z


class _Blocks:
    """A band's `PixelDelay` in blocks of lines, the last ones kept: made once, whichever thread asks first."""

    def __init__(self, pixels, lines=256, memory=4e9):
        self.pixels, self.lines, self.shape = pixels, lines, (pixels.grid.length, pixels.grid.width)
        self.keep = max(8, int(memory / (4.0 * lines * pixels.grid.width)))
        self._made, self._lock = OrderedDict(), threading.Lock()

    def __getitem__(self, i):
        with self._lock:
            block = self._made.get(i)
            mine = block is None
            if mine:
                block = self._made[i] = Future()
                while len(self._made) > self.keep:
                    self._made.popitem(last=False)
            else:
                self._made.move_to_end(i)
        if mine:
            try:
                block.set_result(self.pixels.delay(i * self.lines, min((i + 1) * self.lines, self.shape[0])))
            except BaseException as error:
                with self._lock:
                    self._made.pop(i, None)
                block.set_exception(error)
        return block.result()


class DelayedRSLC(RSLC):
    """An `RSLC` whose images have the dry delay back in their phase that ISCE3 took out while focusing.

    It reads like the RSLC it is made from, on the same open file, except for its images: each pixel is multiplied by
    `exp(-4 pi i delay / wavelength)`, with the delay of the ground point ISCE3 took for it (`PixelDelay`). The images
    are made while they are read, a block of lines at a time, and up to 4 GB of delays per band are kept.
    `geocode_rslc(delay_at_ground=True)` makes one by itself and takes the delay out again at the ground.

    `dem` must be the elevation model the image was focused with.
    """

    def __init__(self, rslc, dem):
        self.source = rslc if isinstance(rslc, RSLC) else RSLC(rslc)
        model = _input_model(self.source._file)
        if model == "nodelay":
            raise ValueError(f"{self.source.path} was focused without a dry troposphere delay (dry_troposphere_model: "
                             "nodelay): there is none to move to the ground")
        self.__dict__.update({k: v for k, v in self.source.__dict__.items() if k != "source"})
        self._dem = dem if isinstance(dem, DEMInterpolator) else DEMInterpolator(dem)
        self._blocks, self._blocks_lock = {}, threading.Lock()

    def reader(self, frequency, polarization):
        """The band's image with the delay in its phase."""
        with self._blocks_lock:
            if frequency not in self._blocks:
                pixels = PixelDelay(self.source.radar_grid(frequency), self.source.orbit, self._dem)
                self._blocks[frequency] = _Blocks(pixels)
            blocks = self._blocks[frequency]
        return _DelayedReader(self.source.reader(frequency, polarization), blocks,
                              self.source.radar_grid(frequency).wavelength)

    def forget(self, frequency):
        """Free the delays kept for a band; they are made again if its images are read again."""
        with self._blocks_lock:
            self._blocks.pop(frequency, None)

    def close(self):
        """Close the HDF5 file, the source RSLC's too."""
        self._blocks.clear()
        self.source.close()
        self._file = None


def warn_mixed(first, second, stacklevel=3):
    """Warn where a screen is about to be made from two bands of which only one has the delay taken out at the ground."""
    if bool(first) != bool(second):
        warnings.warn("Only one of the two bands was geocoded with delay_at_ground=True. On slopes they carry the "
                      "dry troposphere delay in different ways, and the screen takes up the difference twelvefold: "
                      "geocode both bands the same way (nisar_tools.dry_delay).", RuntimeWarning, stacklevel=stacklevel)


def _input_model(file):
    """`dry_troposphere_model` of the run that focused the image; None if the product does not say."""
    from ._gslc_metadata import _input_runconfig_value

    return _input_runconfig_value(file, "dry_troposphere_model")
