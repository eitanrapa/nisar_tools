"""ISCE3's dry delay off the pixels and on at the ground (`nisar_tools.dry_delay`)."""

import math
import shutil
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pytest
from test_gslc_registration import _two_band_rslc
from test_matched_band import _band, _box, _cells, _grids, _noise, _rewrite, _shaped, _stack, bare_product  # noqa: F401

from nisar_tools import GSLC, GSLCStack, geocode_rslc, radar
from nisar_tools.dry_delay import DelayedRSLC, PixelDelay, _Blocks, _zero_brent, delay_at, dry_delay
from nisar_tools.ionosphere import dual_frequency_screen
from nisar_tools.matched_band import MatchedRSLC
from nisar_tools.rslc import RSLC
from nisar_tools.split_spectrum import gslc_cells, split_spectrum_screen

F_A, F_B = 1239.0e6, 1293.5e6
LINES, WIDTH = 120, 128                                         # band B's image; band A's samples are 8 times as many
QUIET = dict(solid_earth_tides=False, log=lambda *a: None)


def _mountains(path, x, y):
    """Ridges of 700 to 900 m from foot to top, 1.8 km apart: their western and eastern flanks reach 50 degrees."""
    return 500.0 + 350.0 * np.sin(2 * np.pi * x / 1800.0) * (1 + 0.3 * np.sin(2 * np.pi * y / 1400.0))


@pytest.fixture(scope="module")
def ground(tmp_path_factory):
    """A two-band RSLC over steep mountains, its elevation model and the smooth signals of both bands."""
    import rasterio
    from rasterio.transform import from_origin

    folder = tmp_path_factory.mktemp("mountains")
    path, _ = _two_band_rslc(folder, centres={"A": F_A, "B": F_B})
    rough = _noise((LINES, WIDTH * 8), 5)
    a, b = _band(rough, lambda f: np.abs(f) < 0.45), _band(rough, _shaped, 8)
    _rewrite(path, a, b)
    with RSLC(path) as r:
        lon, lat = np.degrees(radar.geo_perimeter(r.radar_grid("A"), r.orbit, 0.0, 5)[:, :2]).T
    step = 0.0003
    west, north = lon.min() - 0.06, lat.max() + 0.06
    nx, ny = int((lon.max() + 0.06 - west) / step), int((north - lat.min() + 0.06) / step)
    X = (np.arange(nx) + 0.5) * step * 111_320.0 * math.cos(math.radians(lat.mean()))
    Y = (np.arange(ny) + 0.5) * step * 110_570.0
    dem = folder / "dem.tif"
    with rasterio.open(dem, "w", driver="GTiff", width=nx, height=ny, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(west, north, step, step)) as dst:
        dst.write(_mountains(None, X[None], Y[:, None]).astype(np.float32)[None])
    return path, dem, a, b


def _pixels(path, dem, band):
    with RSLC(path) as r:
        return PixelDelay(r.radar_grid(band), r.orbit, dem), r.orbit


def _as_isce3(f, a, b, tol):
    """`find_zero_brent` for one function, branch by branch."""
    fa, fb = f(a), f(b)
    assert fa * fb < 0
    c, fc = a, fa
    d = e = b - a
    for _ in range(3 * math.ceil(math.log2(abs(a - b) / tol))):
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        near, half = 2 * np.finfo(float).eps * abs(b) + 0.5 * tol, 0.5 * (c - b)
        if abs(half) <= near or fb == 0:
            return b
        if abs(e) < near or abs(fa) <= abs(fb):
            d = e = half
        else:
            s = fb / fa
            if a == c:
                p, q = 2 * half * s, 1 - s
            else:
                q, r = fa / fc, fb / fc
                p = s * (2 * half * q * (q - r) - (b - a) * (r - 1))
                q = (q - 1) * (r - 1) * (s - 1)
            if p > 0:
                q = -q
            else:
                p = -p
            if 2 * p >= 3 * half * q - abs(near * q) or p >= abs(0.5 * e * q):
                d = e = half
            else:
                e, d = d, p / q
        a, fa = b, fb
        if abs(d) > near:
            b += d
        else:
            b += -near if half <= 0 else near
        fb = f(b)
        if (fb < 0) == (fc < 0):
            c, fc = a, fa
            d = e = b - a
    raise AssertionError("no zero")


def test_the_root_search_takes_isce3s_steps():
    """Of several zeros it ends on the one that ISCE3's ends on."""
    rng = np.random.default_rng(3)
    k, phase, slope = rng.uniform(3, 40, 300), rng.uniform(0, 6.28, 300), rng.uniform(0.3, 3, 300)
    f = lambda x, i: slope[i] * (x - 0.6) + np.sin(k[i] * x + phase[i]) * 0.35                          # noqa: E731
    ends = f(np.zeros(300), np.arange(300)), f(np.full(300, 1.5), np.arange(300))
    use = np.flatnonzero(ends[0] * ends[1] < 0)
    assert use.size > 100
    root = _zero_brent(lambda x, i: f(x, use[i]), use.size, 0.0, 1.5, np.full(use.size, 1e-9))
    alone = [_as_isce3(lambda x: float(f(np.float64(x), j)), 0.0, 1.5, 1e-9) for j in use]
    np.testing.assert_allclose(root, alone, atol=1e-12)
    zeros = [np.count_nonzero(np.diff(np.sign(f(np.linspace(0, 1.5, 4000), j)))) for j in use]
    assert np.mean(np.array(zeros) > 1) > 0.5                                  # most had more than one to choose from
    same = _zero_brent(lambda x, i: x + 1.0, 2, 0.0, 1.0, np.full(2, 1e-6))   # no change of sign: none found
    assert np.isnan(same).all()


def test_every_pixel_gets_isce3s_ground_point(ground):
    path, dem, *_ = ground
    pixels, orbit = _pixels(path, dem, "B")
    lines = np.array([17, 60, 101])
    plane = pixels._plane(pixels.grid.sensing_time(lines))
    want, heights = np.empty((3, WIDTH)), np.empty((3, WIDTH))
    for i in range(3):
        p, across, down = (v[i] for v in plane)
        for j, r in enumerate(pixels.range):
            def above(look):
                lon, lat, h = radar.xyz_to_lonlat(p + r * math.sin(look) * across + r * math.cos(look) * down)
                return float(h - pixels.heights(np.array([lon]), np.array([lat]))[0])
            look = _as_isce3(above, 0.0, math.pi / 2, pixels.TOLERANCE / r)
            x = p + r * math.sin(look) * across + r * math.cos(look) * down
            lon, lat, h = radar.xyz_to_lonlat(x)
            up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
            heights[i, j] = h
            want[i, j] = 2.3 * math.exp(-h / 6000.0) / float((p - x) @ up / np.linalg.norm(p - x))
    assert np.ptp(heights) > 500 and np.abs(np.diff(heights, axis=1)).max() > 200             # the ground does jump
    line, sample = np.meshgrid(lines, np.arange(WIDTH), indexing="ij")
    found, h = pixels.search(line.ravel(), sample.ravel())
    np.testing.assert_allclose(h.reshape(want.shape), heights, atol=1e-4)
    np.testing.assert_allclose(found.reshape(want.shape), want, atol=1e-7)
    every = pixels.delay(0, LINES)
    assert every.dtype == np.float32 and every.shape == (LINES, WIDTH)
    error = np.abs(every[lines] - want)                                                       # 0.4 mm of delay per metre of height
    assert np.median(error) < 2e-5 and np.mean(error > 1e-3) < 0.01


def test_the_delay_of_a_ground_point():
    """2.3 m x exp(-h / 6000 m) / cos(incidence), from the angle between the line of sight and the ellipsoid's normal."""
    import radar_synthetic as rs

    orbit, t = rs.orbit(), np.array([rs.T0 + 100.0])
    p = rs.truth(t)[0][0]
    lon, lat, _ = radar.xyz_to_lonlat(p)
    assert delay_at(orbit, t, np.array([lon]), np.array([lat]), np.array([1200.0]))[0] == pytest.approx(2.3 * math.exp(-0.2))
    where = lon - 0.08, lat, 0.0                                                              # 500 km to the west
    x = radar.lonlat_to_xyz(*where)
    east, north, up = radar.xyz_to_enu_matrix(where[1], where[0]) @ (p - x)
    incidence = math.atan2(math.hypot(east, north), up)
    assert 0.5 < incidence < 0.8
    assert delay_at(orbit, t, *(np.array([v]) for v in where))[0] == pytest.approx(2.3 / math.cos(incidence))
    assert dry_delay(6000.0, 0.5) == pytest.approx(4.6 / math.e)


@pytest.fixture(scope="module")
def focused(ground, tmp_path_factory):
    """The same scene as ISCE3 focuses it: each pixel with the phase of its own ground's delay."""
    path, dem, a, b = ground
    copy = tmp_path_factory.mktemp("focused") / path.name
    shutil.copy(path, copy)
    phase = {}
    for band, f in (("A", F_A), ("B", F_B)):
        pixels, _ = _pixels(path, dem, band)
        phase[band] = 4 * np.pi * f / 299792458.0 * pixels.delay(0, LINES).astype(float)
    _rewrite(copy, a * np.exp(1j * phase["A"]), b * np.exp(1j * phase["B"]))
    assert np.abs(np.angle(np.exp(1j * np.diff(phase["B"], axis=1)))).max() > 1.5
    return copy, dem, a, b


def test_the_image_becomes_the_echoes_own_signal(focused):
    path, dem, a, b = focused
    with DelayedRSLC(path, dem) as r:
        for band, truth in (("A", a), ("B", b)):
            reader = r.reader(band, "HH")
            assert reader.shape == truth.shape
            np.testing.assert_allclose(reader[0:LINES, 0:truth.shape[1]], truth, atol=2e-3)
            np.testing.assert_allclose(reader[37:91, 11:57], truth[37:91, 11:57], atol=2e-3)
        assert r.radar_grid("B") == r.source.radar_grid("B")
        r.forget("B")
        np.testing.assert_allclose(r.reader("B", "HH")[3:4, 5:6], b[3:4, 5:6], atol=2e-3)


def _read(file, band):
    with h5py.File(file) as f:
        g = f[f"science/LSAR/GSLC/grids/frequency{band}"]
        return g["HH"][()], g["xCoordinates"][()], g["yCoordinates"][()], dict(g.attrs)


@pytest.mark.parametrize("match", [None, "B"])
def test_geocoding_takes_the_delay_out_at_the_ground(ground, focused, tmp_path, bare_product, monkeypatch, match):  # noqa: F811
    """As if the smooth signal had been geocoded and each map pixel given the delay of its own ground point."""
    from pyproj import Transformer

    from nisar_tools import matched_band
    from nisar_tools.dem import DEMInterpolator

    (smooth, dem, *_), (image, *_) = ground, focused
    with RSLC(smooth) as r:                                    # one window for all: these images are steep slopes from edge to edge
        window = matched_band.matching_window(r)
    monkeypatch.setattr(matched_band, "matching_window", lambda *args, **kwargs: window)
    band = "B" if match is None else "A"
    kw = dict(_box(smooth), posting=(40.0, 5.0), **QUIET, **(dict(frequencies=["B"]) if match is None else dict(match_bandwidth="B")))
    truth, x, y, attrs = _read(geocode_rslc(smooth, tmp_path / "smooth.h5", dem, **kw), band)
    assert "dry_troposphere_delay" not in attrs
    before = _read(geocode_rslc(image, tmp_path / "before.h5", dem, **kw), band)[0]
    after, _, _, attrs = _read(geocode_rslc(image, tmp_path / "after.h5", dem, delay_at_ground=True, **kw), band)
    assert b"own ground point" in attrs["dry_troposphere_delay"]
    X, Y = np.meshgrid(x, y)
    lon, lat = np.radians(Transformer.from_crs(32617, 4326, always_xy=True).transform(X.ravel(), Y.ravel()))
    h = DEMInterpolator(dem).heights(lon, lat)
    with RSLC(image) as r:
        grid, orbit = r.radar_grid(band), r.orbit
    t, _, ok = radar.geo2rdr(np.stack([lon, lat, h], 1), orbit, None, grid.wavelength, grid.look_side, t0=grid.sensing_mid)
    delay = np.where(ok, delay_at(orbit, np.where(ok, t, grid.sensing_mid), lon, lat, h), np.nan).reshape(X.shape)
    truth = truth * np.exp(4j * np.pi / grid.wavelength * delay)
    use = np.isfinite(truth) & np.isfinite(after) & np.isfinite(before) & (np.abs(truth) > 0.3 * np.nanmedian(np.abs(truth)))
    assert use.sum() > 2000
    now, then = (np.angle(z[use] * np.conj(truth[use])) for z in (after, before))
    assert np.sqrt(np.mean(now ** 2)) < 0.02
    assert np.sqrt(np.mean(then ** 2)) > 0.2


def test_the_cut_band_is_made_from_the_echoes_own_signal(ground, focused):
    (smooth, dem, *_), (image, *_) = ground, focused
    with MatchedRSLC(smooth) as r:
        window, want = r.window, r.reader("A", "HH")
    source = DelayedRSLC(image, dem)
    with MatchedRSLC(source, window=window) as r:
        np.testing.assert_allclose(r.reader("A", "HH"), want, atol=3e-3)
        assert not source._blocks                                              # its delays are freed after the cut
    with MatchedRSLC(image, window=window) as r:
        assert np.abs(r.reader("A", "HH") - want).max() > 0.1


def test_two_ways_of_geocoding_are_not_mixed_without_a_word(gslc_factory):
    files = [gslc_factory(datetime_str=f"2025-{day}T02:32:50.000000000") for day in ("11-28", "12-10", "12-22")]
    for f in files[:2]:
        with h5py.File(f, "r+") as h:
            h["science/LSAR/GSLC/grids/frequencyA"].attrs["dry_troposphere_delay"] = np.bytes_("at the ground")
    images = [GSLC(f) for f in files]
    assert [g.delay_at_ground for g in images] == [True, True, False]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        both = GSLCStack.from_gslcs(images[:2])
    assert both.ds.attrs["delay_at_ground"]
    assert gslc_cells(files[0], files[1], "A", cell=100.0).attrs["delay_at_ground"]
    with pytest.warns(RuntimeWarning, match="Only some of the GSLCs"):
        mixed = GSLCStack.from_gslcs(images)
    assert "delay_at_ground" not in mixed.ds.attrs
    assert "delay_at_ground" not in gslc_cells(files[0], files[2], "A", cell=100.0).attrs
    for g in images:
        g.close()


def test_the_screens_say_when_only_one_band_has_it():
    fine, coarse = _grids()
    a, b = _stack(np.zeros((120, 160)), fine, F_A, 5e6), _stack(np.zeros((60, 80)), coarse, F_B, 5e6)
    cells = [_cells(np.zeros((40, 40)), 288, f, 5e6) for f in (F_A, F_B)]
    kinds = lambda said: [w for w in said if "Only one of the two bands" in str(w.message)]                  # noqa: E731
    for alone in (True, False):
        a.ds.attrs["delay_at_ground"] = cells[0].attrs["delay_at_ground"] = True
        if not alone:
            b.ds.attrs["delay_at_ground"] = cells[1].attrs["delay_at_ground"] = True
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            dual_frequency_screen(a, b, scale=4.0)
            split_spectrum_screen(*cells, np.zeros((40, 40)), sigma_m=(2000.0, 2000.0))
        assert len(kinds(said)) == (2 if alone else 0)
        assert all(w.filename == __file__ for w in kinds(said))


def test_blocks_are_made_once_and_errors_reach_the_reader():
    class _Pixels:
        class grid:
            length, width = 1000, 10

        made, fail, lock = [], False, threading.Lock()

        def delay(self, first, last):
            if self.fail:
                raise OSError("the model cannot be read")
            with self.lock:
                self.made.append(first)
            return np.full((last - first, 10), first, np.float32)

    pixels = _Pixels()
    blocks = _Blocks(pixels, lines=100)
    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(lambda i: blocks[i % 10][0, 0], range(200)))
    assert out == [100 * (i % 10) for i in range(200)] and sorted(pixels.made) == list(range(0, 1000, 100))
    small = _Blocks(pixels, lines=100, memory=0)
    for i in range(10):
        small[i]
    assert len(small._made) == small.keep == 8
    failing = _Pixels()
    failing.fail, blocks = True, _Blocks(failing, lines=100)
    with pytest.raises(OSError, match="cannot be read"):
        blocks[0]
    failing.fail = False
    assert blocks[0].shape == (100, 10)


def test_what_cannot_be_moved_is_refused(ground, tmp_path):
    path, dem, *_ = ground
    with pytest.raises(ValueError, match="leave flatten=True"):
        geocode_rslc(path, tmp_path / "o.h5", dem, delay_at_ground=True, flatten=False, **QUIET)
    copy = tmp_path / path.name
    shutil.copy(path, copy)
    with h5py.File(copy, "r+") as f:
        f["science/LSAR/RSLC/metadata/processingInformation/parameters/runConfigurationContents"] = (
            "processing:\n    dry_troposphere_model: nodelay\n")
    with pytest.raises(ValueError, match="without a dry troposphere delay"):
        DelayedRSLC(copy, dem)
