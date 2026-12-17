"""Ionospheric timing corrections from NISAR TEC files, and finding those files.

The LUTs are checked against the physics they encode on a synthetic orbit: a
constant sub-orbital TEC delays range by ``40.31 TEC / f^2 / cos(inc)`` and
shifts nothing in azimuth; a TEC changing along track shifts azimuth by
``40.31 dTEC/dt r / (v^2 f^2)``. The CMR search and the download are faked --
live Earthdata access belongs in a gated test, not the unit suite.
"""

import io
import json
import sys
import types
import urllib.request

import numpy as np
import pytest

import radar_synthetic as rs
from nisar_tools import download, radar
from nisar_tools.corrections import K_IONO, TECU, tec_luts

FREQ = radar.SPEED_OF_LIGHT / 0.242


def _tec_file(tmp_path, sub_tec, start=82_300.0, n=41, spacing=10.0):
    """An IMAGEN-style TEC JSON with ``tot - top == sub_tec(sample_index)``."""
    t = start + spacing * np.arange(n)
    utc = [str(rs.EPOCH + np.timedelta64(int(s), "s")) for s in t]
    sub = np.array([sub_tec(k) for k in range(n)], float)
    top = np.full(n, 3.0)
    doc = {"utc": utc, "totTecNr": (sub + top).tolist(), "topTecNr": top.tolist(),
           "totTecFr": (sub + top + 0.5).tolist(), "topTecFr": (top + 0.5).tolist()}
    path = tmp_path / "NISAR_ANC_TEC_test.json"
    path.write_text(json.dumps(doc))
    return path


def _incidence(t, r, grid, orbit):
    llh, ok = radar.rdr2geo([t], [r], orbit, height=0.0, wavelength=grid.wavelength,
                            look_side=grid.look_side)
    lon, lat = llh[0, 0], llh[0, 1]
    target = radar.lonlat_to_xyz(lon, lat, 0.0)
    sat, _ = orbit.interpolate(np.array([t]))
    normal = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    los = sat[0] - target
    return np.arccos(abs(normal @ los) / np.linalg.norm(los))


def test_constant_tec_delays_range_and_leaves_azimuth(tmp_path):
    orbit, grid = rs.orbit(), rs.radar_grid()
    az, srg = tec_luts(_tec_file(tmp_path, lambda k: 10.0), FREQ, orbit, grid)
    times = srg.y_start + srg.dy * np.arange(srg.length)
    assert times[0] < grid.sensing_start and grid.sensing_stop < times[-1]
    for i in (0, srg.length - 1):
        for j, r in enumerate((grid.starting_range, grid.end_range)):
            expected = K_IONO * 10.0 * TECU / FREQ ** 2 / np.cos(_incidence(times[i], r, grid, orbit))
            assert srg.data[i, j] == pytest.approx(expected, rel=1e-9)
    assert np.all(az.data == 0.0)
    assert 2.0 < srg.data.mean() < 5.0            # metres: ASF's products carry 2.6-3.2


def test_along_track_tec_gradient_shifts_azimuth(tmp_path):
    orbit, grid = rs.orbit(), rs.radar_grid()
    per_sample = 0.3                                # TECU per 10 s sample
    az, _ = tec_luts(_tec_file(tmp_path, lambda k: 15.0 + per_sample * k), FREQ, orbit, grid)
    times = az.y_start + az.dy * np.arange(az.length)
    _, vel = orbit.interpolate(times)
    speed2 = np.sum(vel ** 2, axis=1)
    for j, r in enumerate((grid.starting_range, grid.end_range)):
        expected = K_IONO * (per_sample / 10.0) * TECU * r / (speed2 * FREQ ** 2)
        assert np.allclose(az.data[:, j], expected, rtol=1e-9)
    assert (az.data > 0).all()


def test_tec_file_that_misses_the_acquisition_is_refused(tmp_path):
    orbit, grid = rs.orbit(), rs.radar_grid()
    early = _tec_file(tmp_path, lambda k: 10.0, start=81_000.0, n=20)
    with pytest.raises(ValueError, match="does not"):
        tec_luts(early, FREQ, orbit, grid)


def test_a_flagged_topside_sample_over_the_frame_leaves_the_total_tec(tmp_path):
    from nisar_tools.corrections import compute_timing_corrections, topside_flagged

    orbit, grid = rs.orbit(), rs.radar_grid(length=20 * 1520)          # a frame spans TEC samples (10 s apart)
    path = _tec_file(tmp_path, lambda k: 10.0)
    doc = json.loads(path.read_text())
    t = np.array([radar.seconds_since(grid.ref_epoch, np.datetime64(u)) for u in doc["utc"]])
    inside = int(np.searchsorted(t, 0.5 * (grid.sensing_start + grid.sensing_stop)))
    assert not topside_flagged(doc, grid.ref_epoch, grid.sensing_start, grid.sensing_stop)   # no flags at all
    doc["topTecNrDataFlag"] = [0] * len(t)
    doc["topTecFrDataFlag"] = [0] * len(t)
    doc["topTecFrDataFlag"][0] = 1                                    # before the frame: no matter
    assert not topside_flagged(doc, grid.ref_epoch, grid.sensing_start, grid.sensing_stop)
    doc["topTecNrDataFlag"][inside] = 1
    assert topside_flagged(doc, grid.ref_epoch, grid.sensing_start, grid.sensing_stop)
    path.write_text(json.dumps(doc))
    plain = compute_timing_corrections(grid, orbit, FREQ, tec_file=path, solid_earth_tides=False)
    checked = compute_timing_corrections(grid, orbit, FREQ, tec_file=path, solid_earth_tides=False,
                                         check_topside=True)
    assert not plain.total_tec_only and checked.total_tec_only
    _, total = tec_luts(path, FREQ, orbit, grid, total_only=True)
    np.testing.assert_allclose(checked.slant_range.data, total.data, rtol=1e-12)
    assert np.all(checked.slant_range.data > plain.slant_range.data)    # the topside's 3 TECU back in



def test_tec_below_the_satellite_is_floored_at_zero_when_checked(tmp_path):
    """Where the topside TEC exceeds the total, ISCE3 delays the range by a negative amount; the checked corrections
    (`isce3_compatible=False`) take no delay there, and leave the rest alone."""
    from nisar_tools.corrections import compute_timing_corrections

    orbit, grid = rs.orbit(), rs.radar_grid()
    path = _tec_file(tmp_path, lambda k: -1.5)
    az, plain = tec_luts(path, FREQ, orbit, grid)
    az_floored, floored = tec_luts(path, FREQ, orbit, grid, floor=True)
    assert (plain.data < 0).all()
    assert (floored.data == 0.0).all() and (az_floored.data == 0.0).all()
    checked = compute_timing_corrections(grid, orbit, FREQ, tec_file=path, solid_earth_tides=False, check_topside=True)
    assert (checked.slant_range.data == 0.0).all()
    unchecked = compute_timing_corrections(grid, orbit, FREQ, tec_file=path, solid_earth_tides=False)
    assert (unchecked.slant_range.data < 0).all()                    # ISCE3's pixels, negative delay and all

    path = _tec_file(tmp_path, lambda k: 12.0 + 0.2 * k)                # positive everywhere: the floor changes nothing
    for a, b in zip(tec_luts(path, FREQ, orbit, grid), tec_luts(path, FREQ, orbit, grid, floor=True)):
        np.testing.assert_array_equal(a.data, b.data)


# -- finding and fetching the file --------------------------------------------------
def _entry(name, start, end, private_too=True):
    base = "https://nisar.asf.earthdatacloud.nasa.gov"
    links = [{"href": f"{base}/NISAR/TEC/{name}/{name}.json"}]
    if private_too:
        links.insert(0, {"href": f"{base}/NISAR-JPL-PRIVATE-DATA/TEC/{name}/{name}.json"})
        links.append({"href": f"{base}/NISAR-JPL-PRIVATE-DATA/TEC/{name}/{name}.context.json"})
    return {"title": name, "time_start": start, "time_end": end, "links": links}


@pytest.fixture
def fake_cmr(monkeypatch):
    calls = []
    feed = {"feed": {"entry": [
        _entry("NISAR_ANC_TEC_20260623T212027_20260621T230002_20260622T235952_s015",
               "2026-06-21T23:00:02.000Z", "2026-06-22T23:59:52.000Z"),
        _entry("NISAR_ANC_TEC_20260624T211956_20260622T230002_20260623T235952_s015",
               "2026-06-22T23:00:02.000Z", "2026-06-23T23:59:52.000Z"),
    ]}}

    def urlopen(url, timeout=None):
        calls.append(url)
        return io.BytesIO(json.dumps(feed).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return calls


def test_search_tec_keeps_files_covering_the_whole_acquisition(fake_cmr):
    hits = download.search_tec("2026-06-22T22:54:16", "2026-06-22T22:54:51")
    assert [h["name"][14:29] for h in hits] == ["20260623T212027"]
    assert hits[0]["url"].endswith(".json") and "PRIVATE" not in hits[0]["url"]
    assert "C3622219145-ASF" in fake_cmr[0] and "temporal" in fake_cmr[0]
    # After 23:00 both days' files cover it: the newest production comes first.
    late = download.search_tec(np.datetime64("2026-06-22T23:30:00"))
    assert [h["produced"] for h in late] == ["20260624T211956", "20260623T212027"]


def test_download_tec_writes_the_json(tmp_path, monkeypatch, fake_cmr):
    got = {}

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, url, timeout=None):
            got["url"] = url
            return types.SimpleNamespace(content=b'{"utc": []}', raise_for_status=lambda: None)

    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(Session=Session))
    path = download.download_tec(tmp_path, "2026-06-22T22:54:16", "2026-06-22T22:54:51")
    assert path.name == "NISAR_ANC_TEC_20260623T212027_20260621T230002_20260622T235952_s015.json"
    assert path.read_bytes() == b'{"utc": []}' and got["url"].endswith(path.name)
    assert download.download_tec(tmp_path, "2026-06-22T22:54:16") == path    # cached
    with pytest.raises(ValueError):
        download.download_tec(tmp_path, "2026-06-22T22:54:16", rslc="x.h5")


def test_download_tec_refuses_a_login_page(tmp_path, monkeypatch, fake_cmr):
    class Session:
        __enter__ = lambda self: self                        # noqa: E731
        __exit__ = lambda self, *exc: False                  # noqa: E731

        def get(self, url, timeout=None):
            return types.SimpleNamespace(content=b"<html>login</html>", raise_for_status=lambda: None)

    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(Session=Session))
    with pytest.raises(IOError, match="did not return JSON"):
        download.download_tec(tmp_path / "tec.json", "2026-06-22T22:54:16")


def test_the_ionospheric_part_of_the_range_correction_is_kept_apart(tmp_path):
    """`ionosphere_range` is the TEC part of `slant_range` alone, with or without the tides added to it."""
    from nisar_tools.corrections import compute_timing_corrections

    orbit, grid = rs.orbit(), rs.radar_grid()
    path = _tec_file(tmp_path, lambda k: 10.0)
    assert compute_timing_corrections(grid, orbit, FREQ, solid_earth_tides=False).ionosphere_range is None
    plain = compute_timing_corrections(grid, orbit, FREQ, tec_file=path, solid_earth_tides=False)
    assert plain.ionosphere_range is plain.slant_range
    pytest.importorskip("pysolid")
    tides = compute_timing_corrections(grid, orbit, FREQ, tec_file=path, solid_earth_tides=True)
    np.testing.assert_allclose(tides.ionosphere_range.data,
                               tides.slant_range.data - tides.arrays["slantRangeSolidEarthTides"], atol=1e-12)
    t, r = grid.sensing_mid, 0.5 * (grid.starting_range + grid.end_range)
    assert tides.ionosphere_range.eval(t, r) == pytest.approx(plain.slant_range.eval(t, r), rel=1e-4)


# ---------------------------------------------------------------------------
# The azimuth shift against a focused simulation
# ---------------------------------------------------------------------------
WGS84_A, WGS84_B = 6378137.0, 6356752.314245
GM = 3.986004418e14


class _Pass:
    """A NISAR-like L-band pass, simulated independently of the code under test: a circular orbit (no Earth
    rotation) in the frame the code takes as ECEF, zero-Doppler targets on the WGS84 ellipsoid, and a thin
    ionospheric shell whose vertical TEC grows linearly along the orbit."""

    fc = 1.2575e9

    def __init__(self, shell_height, gradient):
        self.radius = WGS84_A + 747e3
        self.omega = np.sqrt(GM / self.radius ** 3)
        inc = np.radians(98.0)
        self.e1, self.e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, np.cos(inc), np.sin(inc)])
        self.shell, self.gradient = shell_height, gradient    # m; TECU per m along the orbit at the shell
        self.t0 = 300.0                                        # s since the epoch: the scene centre
        self.epoch = np.datetime64("2026-06-22T00:00:00", "ns")

    def state(self, t):
        a = self.omega * np.asarray(t, dtype=float)[..., None]
        pos = self.radius * (np.cos(a) * self.e1 + np.sin(a) * self.e2)
        vel = self.radius * self.omega * (-np.sin(a) * self.e1 + np.cos(a) * self.e2)
        return pos, vel

    def target(self, t, srange):
        """The zero-Doppler point at `srange` on the ellipsoid, left of the track."""
        from scipy.optimize import brentq
        s, v = self.state(t)
        vhat = v / np.linalg.norm(v)
        down = -(s - (s @ vhat) * vhat)
        down /= np.linalg.norm(down)
        left = np.cross(vhat, down)

        def x(alpha):
            return s + srange * (np.cos(alpha) * down + np.sin(alpha) * left)

        def f(alpha):
            p = x(alpha)
            return (p[0] ** 2 + p[1] ** 2) / WGS84_A ** 2 + p[2] ** 2 / WGS84_B ** 2 - 1.0

        return x(brentq(f, 1e-3, np.pi / 2 - 1e-3, xtol=1e-14))

    def pierce(self, sat, tgt):
        d = sat - tgt
        r = np.linalg.norm(tgt) + self.shell
        td, dd = tgt @ d, d @ d
        u = (-td + np.sqrt(td ** 2 - dd * (tgt @ tgt - r ** 2))) / dd
        return tgt + u * d

    def vtec(self, p):
        return 10.0 + self.gradient * (WGS84_A + self.shell) * np.arctan2(p @ self.e2, p @ self.e1)

    def cos_incidence(self, sat, tgt):
        normal = np.array([tgt[0] / WGS84_A ** 2, tgt[1] / WGS84_A ** 2, tgt[2] / WGS84_B ** 2])
        los = sat - tgt
        return normal @ los / (np.linalg.norm(normal) * np.linalg.norm(los))

    def orbit(self):
        times = np.arange(self.t0 - 250.0, self.t0 + 250.5, 1.0)
        pos, vel = self.state(times)
        return radar.Orbit(times, pos, vel, self.epoch)

    def grid(self, near, far, spacing=10.0, prf=1000.0):
        width = int(round((far - near) / spacing)) + 1
        return radar.RadarGrid(self.t0 - 5.0, radar.SPEED_OF_LIGHT / self.fc, prf, near, spacing, "left",
                               int(10 * prf), width, self.epoch)

    def tec_file(self, path, near, far):
        """IMAGEN-like TEC samples every 10 s at the swath-following pierce points of `near` and `far` range."""
        times = np.arange(self.t0 - 240.0, self.t0 + 240.5, 10.0)
        content = {"utc": [str(self.epoch + np.timedelta64(int(round(t * 1e9)), "ns")) for t in times]}
        for key, srange in (("Nr", near), ("Fr", far)):
            ipps = np.array([self.pierce(self.state(t)[0], self.target(t, srange)) for t in times])
            content[f"totTec{key}"] = [float(self.vtec(p)) for p in ipps]
            content[f"topTec{key}"] = [0.0] * len(times)
            for i, c in enumerate("xyz"):
                content[f"{c}Ipp{key}"] = list(map(float, ipps[:, i]))
        path.write_text(json.dumps(content))
        return path

    def focused_shift(self, srange, aperture=2.5, prf=2000.0):
        """Azimuth shift (s) of the target at (t0, srange): its echoes through the ionosphere, focused with the
        ionosphere-free reference of the same target displaced in time, peak located."""
        from scipy.optimize import minimize_scalar
        c = radar.SPEED_OF_LIGHT
        tgt = self.target(self.t0, srange)
        eta = self.t0 + np.arange(-aperture / 2, aperture / 2, 1.0 / prf)
        sats, _ = self.state(eta)
        ranges = np.linalg.norm(sats - tgt, axis=1)
        mapping = 1.0 / self.cos_incidence(self.state(self.t0)[0], tgt)
        stec = np.array([self.vtec(self.pierce(s, tgt)) for s in sats]) * mapping
        echo = np.hanning(eta.size) * np.exp(-4j * np.pi * self.fc / c * (ranges - K_IONO * TECU * stec / self.fc ** 2))

        def response(tau):
            shifted = np.linalg.norm(self.state(eta - tau)[0] - tgt, axis=1)
            return -abs(np.sum(echo * np.exp(4j * np.pi * self.fc / c * shifted)))

        coarse = np.arange(-5e-3, 5e-3, 2e-5)
        tau0 = coarse[np.argmin([response(t) for t in coarse])]
        return minimize_scalar(response, bounds=(tau0 - 4e-5, tau0 + 4e-5), method="bounded",
                               options={"xatol": 1e-10}).x


def test_the_aperture_azimuth_shift_matches_a_focused_simulation(tmp_path):
    """The "aperture" model is the shift a focused target shows; v0.25.16's ("isce3") overstates it (the
    swath-following TEC rate for the rate within an aperture, no slant mapping, |v_sat|^2 for v_eff^2)."""
    near, far = 880e3, 1000e3
    sim = _Pass(shell_height=400e3, gradient=4e-5)
    path = sim.tec_file(tmp_path / "tec.json", near, far)
    orbit, grid = sim.orbit(), sim.grid(near, far)
    luts = {m: tec_luts(path, sim.fc, orbit, grid, tec_azimuth=m)[0] for m in ("aperture", "isce3")}
    for srange in (near, far):
        expected = sim.focused_shift(srange)
        assert abs(expected) > 3e-4                  # several pulses at NISAR's PRF
        assert luts["aperture"].eval(sim.t0, srange) / expected == pytest.approx(1.0, abs=0.01), srange
        assert luts["isce3"].eval(sim.t0, srange) / expected > 1.05, srange


def test_an_unknown_azimuth_model_is_refused(tmp_path):
    orbit, grid = rs.orbit(), rs.radar_grid()
    with pytest.raises(ValueError, match="tec_azimuth"):
        tec_luts(_tec_file(tmp_path, lambda k: 10.0), FREQ, orbit, grid, tec_azimuth="swath")
