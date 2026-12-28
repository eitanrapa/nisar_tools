"""Band A at band B's range resolution (`nisar_tools.matched_band`) and the ionospheric screens made from it."""

import warnings

import h5py
import numpy as np
import pytest
import radar_synthetic as rs
import xarray as xr
from test_gslc_registration import _two_band_rslc

from nisar_tools import geocode_rslc, radar
from nisar_tools.gslc_geocode import RegistrationField
from nisar_tools.ionosphere import dual_frequency_screen
from nisar_tools.matched_band import MatchedRSLC, matching_window, warn_unmatched
from nisar_tools.rslc import RSLC
from nisar_tools.split_spectrum import dispersive_factor, gslc_cells, split_spectrum_screen

F_A, F_B = 1239.0e6, 1293.5e6
C0 = 299792458.0


@pytest.fixture
def bare_product(monkeypatch):
    """The synthetic RSLC has no attitude, calibration or orbit number: a file with the images and their bands'
    parameters, without the rest of a product's metadata."""
    from nisar_tools import _gslc_metadata

    monkeypatch.setattr(_gslc_metadata, "populate_metadata", lambda f, rslc, freq_pols, *args, **kwargs:
                        _gslc_metadata._data_parameters(f, rslc._file, freq_pols))


def _rewrite(path, a, b, valid=None):
    """Give the two-band RSLC other images (and band A other valid samples)."""
    with h5py.File(path, "r+") as f:
        for band, z in (("A", a), ("B", b)):
            g = f[f"science/LSAR/RSLC/swaths/frequency{band}"]
            spacing = g["slantRange"][1] - g["slantRange"][0]
            first = g["slantRange"][0]
            for name, v in (("HH", z.astype(np.complex64)), ("slantRange", first + spacing * np.arange(z.shape[1]))):
                del g[name]
                g[name] = v
            if "slantRangeSpacing" not in g:
                g["slantRangeSpacing"], g["processedAzimuthBandwidth"] = spacing, 1200.0
            v = np.column_stack([np.zeros(z.shape[0]), np.full(z.shape[0], z.shape[1])]).astype(np.uint32)
            del g["validSamplesSubSwath1"]
            g["validSamplesSubSwath1"] = v if valid is None or band == "B" else np.asarray(valid, np.uint32)


def _noise(shape, seed):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def _band(z, keep, factor=1):
    """`z` limited in range to a spectrum `keep(cycles per sample of the output)`, every `factor`-th sample."""
    n = z.shape[1]
    f = np.fft.fftfreq(n) * factor
    return np.fft.ifft(np.fft.fft(z, axis=1) * keep(f), axis=1)[:, ::factor]


def _shaped(f):
    """A band as uneven as NISAR's band B: 0.7 of its sampling rate wide, off centre, with a ripple."""
    return np.where((f > -0.40) & (f < 0.33), 1.0 + 0.3 * np.cos(2 * np.pi * 3 * f), 0.0)


def _nested(tmp_path, lines=120, width=512, seed=0, **kwargs):
    """The two-band RSLC over one rough ground: band A sees it whole, band B through its own narrow window."""
    path, dem = _two_band_rslc(tmp_path, centres={"A": F_A, "B": F_B})
    ground = _noise((lines, width * 8), seed)
    a = _band(ground, lambda f: np.abs(f) < 0.45)
    b = _band(ground, _shaped, 8)
    _rewrite(path, a, b, **kwargs)
    return path, dem, a, b


def test_the_window_is_the_ratio_of_the_two_bands_spectra(tmp_path):
    path, *_ = _nested(tmp_path)
    rslc = RSLC(path)
    offsets, amplitude = matching_window(rslc, lines=40, samples=128, blocks=3)
    f = offsets / (C0 / 2 / rslc.radar_grid("B").range_pixel_spacing)
    wanted = _shaped(f) / np.median(_shaped(f)[np.abs(f) < 0.1])
    inside = np.abs(f + 0.035) < 0.33                          # away from the two edges
    assert np.abs(amplitude[inside] / np.median(amplitude[inside]) - wanted[inside] / np.median(wanted[inside])).max() < 0.12
    assert amplitude[(f < -0.44) | (f > 0.37)].max() < 0.1
    rslc.close()


def test_the_cut_band_is_what_band_b_would_see(tmp_path):
    """With the same ground under both, band A cut to band B's spectrum is band B, sample for sample."""
    path, _, _, b = _nested(tmp_path)
    m = MatchedRSLC(path)
    z = m.reader("A", "HH")
    assert z.shape == b.shape and z.dtype == np.complex64
    inner = np.s_[:, 32:-32]
    gamma = np.abs(np.vdot(b[inner], z[inner])) / np.linalg.norm(b[inner]) / np.linalg.norm(z[inner])
    assert gamma > 0.99
    assert abs(np.angle(np.vdot(b[inner], z[inner]))) < 0.01   # and no phase of its own
    m.close()


def test_a_point_stays_where_it_is(tmp_path):
    """A scatterer at sample 8 i + 3 of band A stands at i + 3/8 of the cut band, with its own phase."""
    path, _ = _two_band_rslc(tmp_path)
    a = np.zeros((120, 512), complex)
    k = np.arange(512)
    at, phase = 8 * 30 + 3, 1.1
    a[50] = np.sinc((k - at) * 0.8) * np.exp(1j * phase)
    _rewrite(path, a + 1e-6 * _noise(a.shape, 1), _noise((120, 64), 2))
    rate = C0 / 2 / 25.0
    flat = (np.array([-0.35, 0.35]) * rate, np.ones(2))
    with MatchedRSLC(path, window=flat) as m:
        line = m.reader("A", "HH")[50]
        grid = m.radar_grid("A")
        assert grid.range_pixel_spacing == pytest.approx(8 * m.source.radar_grid("A").range_pixel_spacing)
        assert grid.starting_range == m.source.radar_grid("A").starting_range
    fine = np.linspace(20, 40, 2001)
    f = np.fft.fftfreq(64)
    value = np.exp(2j * np.pi * fine[:, None] * f) @ np.fft.fft(line) / 64
    peak = np.argmax(np.abs(value))
    assert fine[peak] == pytest.approx(30 + 3 / 8, abs=0.011)
    assert np.angle(value[peak]) == pytest.approx(phase, abs=0.01)


def test_empty_ground_and_valid_samples(tmp_path):
    """Where band A has nothing the cut band has nothing, and only whole samples count as valid."""
    valid = np.column_stack([np.full(120, 13), np.full(120, 499)])
    valid[7] = (0, 0)
    path, *_ = _nested(tmp_path, valid=valid)
    with h5py.File(path, "r+") as f:
        z = f["science/LSAR/RSLC/swaths/frequencyA/HH"]
        z[60:80] = 0
        z[90, 200:300] = 0
        z[95, 100] = np.nan
    with MatchedRSLC(path) as m:
        v = m.valid_samples("A")[0]
        assert v[0].tolist() == [2, 62] and v[7].tolist() == [0, 0]     # 13 -> 16, 499 -> 496
        z = m.reader("A", "HH")
        assert (z[60:80] == 0).all()
        assert (z[90, 26:36] == 0).all() and (z[90, :24] != 0).all() and (z[90, 39:] != 0).all()
        assert np.isfinite(z).all() and (z[95] != 0).all()
        assert m.default_posting("A") == (40.0, 5.0)
        assert m.valid_samples("B")[0].tolist() == m.source.valid_samples("B")[0].tolist()
        assert m.reader("B", "HH").shape == m.source.reader("B", "HH").shape
        assert m.center_frequency("A") == F_A


def test_bands_that_are_not_nested_are_refused(tmp_path):
    path, _ = _two_band_rslc(tmp_path)
    with h5py.File(path, "r+") as f:
        f["science/LSAR/RSLC/swaths/frequencyB/slantRange"][...] += 3.0
    with pytest.raises(NotImplementedError, match="not nested"):
        MatchedRSLC(path)
    with pytest.raises(ValueError, match="cannot be matched"):
        MatchedRSLC(path, band="A", to="C")


def _box(path):
    """A map box (EPSG:32617) just around the image."""
    from pyproj import Transformer

    with RSLC(path) as r:
        grid, orbit = r.radar_grid("A"), r.orbit
    t = grid.sensing_start + np.array([0.0, 0.0, 1.0, 1.0]) * (grid.length - 1) / grid.prf
    s = grid.starting_range + np.array([0.0, 1.0, 0.0, 1.0]) * (grid.width - 1) * grid.range_pixel_spacing
    llh, _ = radar.rdr2geo(t, s, orbit, height=0.0, wavelength=grid.wavelength, look_side=grid.look_side, threshold=1e-9)
    x, y = Transformer.from_crs(4326, 32617, always_xy=True).transform(*np.degrees(llh[:, :2]).T)
    return dict(epsg=32617, bounds=(x.min() - 100, y.max() + 100, x.max() + 100, y.min() - 100))


def _geocoded(tmp_path, **kwargs):
    path, dem, *_ = _nested(tmp_path)
    kwargs = {**_box(path), **kwargs}
    out = geocode_rslc(path, tmp_path / kwargs.pop("name", "m.h5"), dem, solid_earth_tides=False, log=lambda *a: None,
                       **{"match_bandwidth": "B", **kwargs})
    return path, dem, out


def test_a_matched_gslc_is_band_a_on_band_bs_posting(tmp_path, bare_product):
    path, dem, out = _geocoded(tmp_path)
    full = geocode_rslc(path, tmp_path / "full.h5", dem, solid_earth_tides=False, log=lambda *a: None, **_box(path))
    with h5py.File(out) as m, h5py.File(full) as f:
        g = m["science/LSAR/GSLC/grids"]
        assert list(g) == ["frequencyA"]
        a, whole, b = g["frequencyA"], f["science/LSAR/GSLC/grids/frequencyA"], f["science/LSAR/GSLC/grids/frequencyB"]
        assert a["xCoordinateSpacing"][()] == b["xCoordinateSpacing"][()] == 40.0
        assert a["centerFrequency"][()] == F_A
        assert a["rangeBandwidth"][()] == 5e6 and whole["rangeBandwidth"][()] == 40e6
        assert a["slantRangeSpacing"][()] == pytest.approx(8 * whole["slantRangeSpacing"][()])
        assert b"cut to band B" in a.attrs["matched_bandwidth"]
        # the same ground, the same speckle and the same phase as band B: band B's carrier aside, they are one image
        za, zb = a["HH"][()], b["HH"][()]
        ya, yb = a["yCoordinates"][()], b["yCoordinates"][()]
        xa, xb = a["xCoordinates"][()], b["xCoordinates"][()]
        y, ia, ib = np.intersect1d(ya, yb, return_indices=True)
        x, ja, jb = np.intersect1d(xa, xb, return_indices=True)
        za, zb = za[np.ix_(ia, ja)], zb[np.ix_(ib, jb)]
        ok = np.isfinite(za) & np.isfinite(zb) & (za != 0) & (zb != 0)
        assert ok.sum() > 300
        gamma = abs(np.corrcoef(np.abs(za[ok]) ** 2, np.abs(zb[ok]) ** 2)[0, 1])
        assert gamma > 0.95


def test_the_default_name_tells_the_two_files_apart(tmp_path, bare_product):
    path, dem, *_ = _nested(tmp_path)
    folder = tmp_path / "gslc"
    folder.mkdir()
    out = geocode_rslc(path, folder, dem, match_bandwidth="B", solid_earth_tides=False, log=lambda *a: None, **_box(path))
    assert out.name.endswith("_AmatchedB.h5") and "_GSLC_" in out.name


def test_band_as_own_shifts_are_converted(tmp_path, monkeypatch):
    """`registration` stays in band A's samples: 8 of them are one of the cut band's."""
    from nisar_tools import gslc_geocode

    path, dem, *_ = _nested(tmp_path)
    field = RegistrationField(np.array([-1e7, 1e7]), np.array([1e7, -1e7]), np.full((2, 2), 0.25), np.full((2, 2), 4.0))
    seen = {}

    class _Stop(Exception):
        pass

    def _record(f, rslc, freq, *args, registration=None, **kwargs):
        seen[freq] = registration
        raise _Stop

    monkeypatch.setattr(gslc_geocode, "_geocode_frequency", _record)
    with pytest.raises(_Stop):
        geocode_rslc(path, tmp_path / "o.h5", dem, match_bandwidth="B", registration=field, solid_earth_tides=False)
    lines, samples = seen["A"](np.array([0.0]), np.array([0.0]))
    assert lines[0] == pytest.approx(0.25) and samples[0] == pytest.approx(0.5)
    assert seen["A"].carrier_lines == field.carrier_lines


def test_two_bands_at_once_are_refused(tmp_path):
    path, dem, *_ = _nested(tmp_path)
    for frequencies in (["A", "B"], ["B"]):
        with pytest.raises(ValueError, match="geocodes one other band by itself"):
            geocode_rslc(path, tmp_path / "o.h5", dem, match_bandwidth="B", frequencies=frequencies)


# ---------------------------------------------------------------------------
# The two screens
# ---------------------------------------------------------------------------
def test_the_warning_is_for_bands_that_do_not_match(recwarn):
    warn_unmatched(5e6, 5e6)
    warn_unmatched(None, 5e6)
    warn_unmatched(40e6, 0.0)
    assert not recwarn.list
    with pytest.warns(RuntimeWarning, match="40 and 5 MHz"):
        warn_unmatched(40e6, 5e6)


def _ridges(baseline_m, offset_m, seed, lines=96, near=880_000.0, dr=3.75, look=np.radians(37.0)):
    """Two orbits over 5 km of flat ground followed by 5 km of ridges, both images `offset_m` farther out than the
    elevation model says (an error the two bands share): scatterers spread evenly over the surface, so that slopes facing
    the radar are bright and short in range. There is no ionosphere. Returns each date's bands `(A, B)` in range, and
    where the map's 5 m posts lie in them with their heights."""
    x = np.arange(0.0, 10_000.0, 1.25)
    height = np.where(x > 5_000.0, 28.0 * (1.0 - np.cos(2 * np.pi * (x - 5_000.0) / 250.0)), 0.0)
    r = 1_000.0 + x * np.sin(look) - height * np.cos(look)
    step = dr / 8
    n = int(np.ceil(r.max() / dr / 64) + 5) * 64 * 8
    at = np.rint(r / step).astype(int)
    echo = _noise((lines, x.size), seed)
    k_h = baseline_m / near / np.sin(look)                        # m of path difference per m of height
    images = []
    for second in (False, True):
        bands = []
        for f0, keep, factor in ((F_A, lambda f: np.abs(f) < 0.42, 8), (F_B, _shaped, 64)):
            z = echo * np.exp(-1j * (4 * np.pi * f0 / C0) * k_h * height) if second else echo
            fine = np.zeros((lines, n), complex)
            np.add.at(fine.T, at, z.T)
            bands.append(_band(fine, keep, factor))
        images.append(bands)
    post = slice(None, None, 4)
    return images, (r[post] + offset_m) / dr, height[post], x[post], k_h


def _sampled(z, at, factor):
    """`z` at the fractional samples `at` of band A, band-limited: 16 times oversampled, then linear."""
    n = z.shape[1]
    Z = np.fft.fft(z, axis=1)
    fine = np.fft.ifft(np.concatenate([Z[:, : n // 2], np.zeros((z.shape[0], 15 * n)), Z[:, n // 2:]], axis=1), axis=1) * 16
    p = at / factor * 16
    i = np.floor(p).astype(int)
    return fine[:, i] * (1 - (p - i)) + fine[:, i + 1] * (p - i)


def test_only_the_cut_band_keeps_slopes_out_of_the_ionosphere(tmp_path):
    """The reason for all this: a range error that both bands share cancels only between bands of one resolution."""
    raw = {"full": [], "cut": []}
    for seed in range(3):
        images, at, height, x, k_h = _ridges(baseline_m=70.0, offset_m=3.4, seed=2 * seed)
        seen = {}
        for date, (a, b) in enumerate(images):
            folder = tmp_path / f"{seed}_{date}"
            folder.mkdir()
            path, _ = _two_band_rslc(folder, centres={"A": F_A, "B": F_B})
            _rewrite(path, np.tile(a, (2, 1))[:120], np.tile(b, (2, 1))[:120])
            with MatchedRSLC(path) as m:
                seen[date] = {"full": _sampled(m.source.reader("A", "HH")[:96], at, 1),
                              "cut": _sampled(m.reader("A", "HH")[:96], at, 8), "b": _sampled(m.reader("B", "HH")[:96], at, 8)}
        hills, flat = x > 5_240.0, (x > 240.0) & (x < 4_760.0)
        mm = {}
        for name, f0 in (("full", F_A), ("cut", F_A), ("b", F_B)):
            k = 4 * np.pi * f0 / C0
            pair = seen[0][name] * np.conj(seen[1][name]) * np.exp(-1j * k * k_h * height)     # flattened at each post
            mm[name] = [np.angle(pair[:, w].sum()) / k * 1000.0 for w in (hills, flat)]
        for name in raw:
            hill, ground = (F_B ** 2 / (F_B ** 2 - F_A ** 2) * (u - v) for u, v in zip(mm[name], mm["b"]))
            raw[name].append(hill - ground)
    full, cut = np.mean(raw["full"]), np.mean(raw["cut"])
    assert full > 10.0                                             # mm of ionosphere that is not there
    assert abs(cut) < 0.05 * full


def _cells(phase, n, freq, width, coherence=0.9):
    y, x = np.arange(phase.shape[0])[::-1] * 240.0, np.arange(phase.shape[1]) * 240.0
    return xr.Dataset({"ifg": (("y", "x"), coherence * np.exp(1j * phase)),
                       "coherence": (("y", "x"), np.full(phase.shape, coherence)),
                       "n": (("y", "x"), np.full(phase.shape, n))}, coords={"y": y, "x": x},
                      attrs={"cell": 240.0, "center_frequency": freq, "range_bandwidth": width, "pixels_per_cell": n})


def test_split_spectrum_screen_takes_the_cut_bands_cells():
    y, x = np.mgrid[0:60, 0:60]
    ground = 0.4 * np.sin(x / 9.0)
    screen = 0.05 * (y - 30) / 30                                  # rad of band A
    a = _cells(ground + screen, 2304, F_A, 40e6)
    cut = _cells(ground + screen + 0.02, 288, F_A, 5e6)
    b = _cells(F_B / F_A * ground + F_A / F_B * screen, 288, F_B, 5e6)
    with pytest.warns(RuntimeWarning, match="40 and 5 MHz"):
        full = split_spectrum_screen(a, b, ground + screen, sigma_m=(2000.0, 2000.0))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        out = split_spectrum_screen(cut, b, ground + screen, sigma_m=(2000.0, 2000.0))
        explicit = split_spectrum_screen(cut, b, ground + screen, sigma_m=(2000.0, 2000.0), resolution_a=(50.0, 5.3))
    assert not [w for w in said if "range bandwidth" in str(w.message)]
    assert out.attrs["range_bandwidths"] == (5e6, 5e6)
    np.testing.assert_array_equal(out.sigma, explicit.sigma)       # its looks are band B's
    assert float(out.sigma.median()) > float(full.sigma.median())
    # the cut cells' own phase (here 0.02 rad more) is what counts, 12-fold; phase_a gives the whole cycles only
    k = abs(dispersive_factor(F_A, F_B))
    more = (out.dispersive - full.dispersive).values[10:-10, 10:-10] - F_B / F_A * 0.02 / k
    whole = 2 * np.pi / k                                          # one cycle of the difference, SNAPHU's to choose
    np.testing.assert_allclose(more - whole * np.round(more / whole), 0.0, atol=0.01)


def _stack(phase, coords, freq, width, pairs=2, igram=False):
    y, x = coords
    from nisar_tools.interferogram import InterferogramStack
    from nisar_tools.unwrap import UnwrappedStack
    t = np.datetime64("2026-01-01") + 12 * np.arange(pairs + 1) * np.timedelta64(1, "D")
    data = np.stack([phase * (p + 1) for p in range(pairs)])
    attrs = {"epsg": 32610, "center_frequency": freq, "wavelength": C0 / freq, "range_bandwidth": width, "looks": 1}
    coords = {"pair": np.arange(pairs), "y": y, "x": x, "ref_time": ("pair", t[:-1].astype("datetime64[ns]")),
              "sec_time": ("pair", t[1:].astype("datetime64[ns]"))}
    ones = np.full(data.shape, 0.9, np.float32)
    if igram:
        ds = xr.Dataset({"igram": (("pair", "y", "x"), np.exp(1j * data).astype(np.complex64)),
                         "coherence": (("pair", "y", "x"), ones)}, coords=coords, attrs=attrs)
        return InterferogramStack(ds)
    ds = xr.Dataset({"unw": (("pair", "y", "x"), data.astype(np.float32)), "coherence": (("pair", "y", "x"), ones)},
                    coords=coords, attrs=attrs)
    return UnwrappedStack(ds)


def _grids():
    fine = np.arange(120)[::-1] * 100.0, np.arange(160) * 100.0
    coarse = np.arange(60)[::-1] * 200.0 + 50.0, np.arange(80) * 200.0 + 50.0
    return fine, coarse


def test_dual_frequency_screen_with_the_cut_band():
    """The full band's false signal on a slope stays out of the screen, and its whole cycles go in."""
    fine, coarse = _grids()

    def ground(y, x):                                              # rad of band A: several cycles
        return 9.0 * np.sin(x[None] / 5000.0) + y[:, None] / 2000.0

    def sharp(y, x):                                               # what only the sharp band has wrong
        return 0.03 * np.sign(np.sin(x[None] / 1500.0)) + 0.0 * y[:, None]

    a = _stack(ground(*fine) + sharp(*fine) + 0.02, fine, F_A, 40e6)
    b = _stack(F_B / F_A * ground(*coarse) + F_A / F_B * 0.02, coarse, F_B, 5e6)
    cut = _stack(np.angle(np.exp(1j * (ground(*coarse) + 0.02))), coarse, F_A, 5e6, pairs=2, igram=True)
    cut.ds["igram"][1] = np.exp(1j * 2 * (ground(*coarse) + 0.02)).astype(np.complex64)
    with pytest.warns(RuntimeWarning, match="match_bandwidth"):
        full = dual_frequency_screen(a, b, scale=4.0, remove_offset=False)
    assert "matched_bandwidth" not in full.attrs
    out = dual_frequency_screen(a, b, scale=4.0, remove_offset=False, matched=cut)
    assert out.shape == a.ds["unw"].shape and out.attrs["matched_bandwidth"] == 5e6
    inner = np.s_[:, 12:-12, 12:-12]
    true = np.array([0.02, 0.04])[:, None, None]
    assert np.abs(full.values[inner] - true).max() > 0.2
    assert np.nanmax(np.abs(out.values[inner] - true)) < 0.05
    # through the stack's own method, which keeps the full band's phase apart from the screen
    fixed = a.correct_ionosphere(b, scale=4.0, remove_offset=False, matched=cut)
    np.testing.assert_allclose((a.ds["unw"] - fixed.ds["unw"]).values[inner], out.values[inner], atol=2e-3)
    # a constant taken off the full band before does not move the whole cycles about
    plain = dual_frequency_screen(a, b, scale=4.0, matched=cut)
    a.ds["unw"] = a.ds["unw"] - np.float32(np.pi)
    np.testing.assert_allclose(dual_frequency_screen(a, b, scale=4.0, matched=cut).values[inner], plain.values[inner], atol=1e-3)


def test_a_cut_band_of_another_band_or_other_pairs_is_refused():
    fine, coarse = _grids()
    a, b = _stack(np.zeros((120, 160)), fine, F_A, 40e6), _stack(np.zeros((60, 80)), coarse, F_B, 5e6)
    with pytest.raises(ValueError, match="same band"):
        dual_frequency_screen(a, b, scale=4.0, matched=_stack(np.zeros((60, 80)), coarse, F_B, 5e6))
    with pytest.raises(ValueError, match="different pair counts"):
        dual_frequency_screen(a, b, scale=4.0, matched=_stack(np.zeros((60, 80)), coarse, F_A, 5e6, pairs=3))


def test_gslc_cells_know_their_bandwidth(tmp_path, bare_product):
    path, dem, out = _geocoded(tmp_path)
    cells = gslc_cells(out, out, "A", cell=80.0)
    assert cells.attrs["range_bandwidth"] == 5e6 and cells.attrs["center_frequency"] == F_A
    assert radar.SPEED_OF_LIGHT == C0 and rs.EPOCH is not None
