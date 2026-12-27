"""`nisar_tools._fast_screen`: the split-spectrum screen's `fast=True` against the slow way it stands in for."""

import os

import numpy as np
import pytest
import xarray as xr
from scipy import ndimage

from nisar_tools import _fast_screen as fs
from nisar_tools import split_spectrum as ss

F_A, F_B = 1.239e9, 1.2935e9


def _with_gaps(shape=(300, 210), seed=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape).cumsum(0).cumsum(1) / 50
    x[rng.random(shape) < 0.3] = np.nan
    x[120:200, 40:150] = np.nan
    return x


@pytest.mark.parametrize("mode", ["constant", "nearest", "reflect"])
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("reach", [5, 12, 60, 290, 700])        # shorter than the array, about as long, and longer
def test_long_kernels_are_scipys(mode, axis, reach):
    x = np.nan_to_num(_with_gaps())
    t = np.arange(-reach, reach + 1)
    k = np.exp(-0.5 * (t / (reach / 3)) ** 2) * (1 + 0.3 * t)    # not symmetric: the two must not be swapped
    for name in ("correlate1d", "convolve1d"):
        a, b = (getattr(m, name)(x, k, axis=axis, mode=mode) for m in (fs, ndimage))
        assert np.abs(a - b).max() < 1e-12 * np.abs(b).max()


@pytest.mark.parametrize("mode", ["nearest", "reflect"])
@pytest.mark.parametrize("sigma", [2.0, 11.0, 96.0])
def test_gaussian_filter_is_scipys(mode, sigma):
    x = np.nan_to_num(_with_gaps())
    b = ndimage.gaussian_filter(x, sigma, mode=mode)
    assert np.abs(fs.gaussian_filter(x, sigma, mode=mode) - b).max() < 1e-12 * np.abs(b).max()


def test_other_kernels_and_modes_are_refused():
    with pytest.raises(ValueError):
        fs.correlate1d(np.zeros((9, 9)), np.ones(4))
    with pytest.raises(ValueError):
        fs.correlate1d(np.zeros((9, 9)), np.ones(5), mode="wrap")


@pytest.mark.filterwarnings("ignore:All-NaN slice")
def test_nanmedian3_is_scipys_bit_for_bit():
    x = _with_gaps()                                             # more rows than one strip of nanmedian3
    b = ndimage.generic_filter(x, np.nanmedian, size=3, mode="constant", cval=np.nan)
    assert np.array_equal(fs.nanmedian3(x), b, equal_nan=True)


def _residual(noise, seed, shape=(420, 330)):
    """A smooth residual of a few cycles with noise: patches of cells, a gap across the grid with a few lone cells."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    truth = (2 * np.pi * (1.5 * np.sin(yy / 130) + xx / 150)
             + 20 * ndimage.gaussian_filter(rng.standard_normal(shape), 6))
    valid = (ndimage.gaussian_filter(rng.standard_normal(shape), 9) > 0.005) | (rng.random(shape) < 2e-4)
    valid[190:230] = rng.random((40, shape[1])) < 1e-3
    return ss.wrap(truth + noise * rng.standard_normal(shape)), valid


@pytest.mark.filterwarnings("ignore:unwrap_smooth_phase")
@pytest.mark.parametrize("noise, seed", [(0.8, 1), (1.6, 2), (2.0, 3), (2.2, 4)])
def test_the_whole_cycles_are_snaphus(noise, seed):
    r, valid = _residual(noise, seed)
    slow, _ = ss.unwrap_smooth_phase(r, valid)
    fast, _ = ss.unwrap_smooth_phase(r, valid, fast=True)
    assert np.array_equal(np.isfinite(slow), np.isfinite(fast))
    cycles = np.rint((fast - slow)[valid] / (2 * np.pi))
    assert not cycles.any()                                      # the constant of the whole grid included
    assert np.abs((fast - slow)[valid]).max() < 1e-4             # SNAPHU stores single precision


def _with_singularities(shape=(600, 700)):
    """A smooth phase with two pairs of singularities, each pair joined by a cut."""
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    phase = 0.02 * xx + np.sin(yy / 60)
    for (y, x), (v, w) in (((150.5, 200.5), (170.5, 215.5)), ((400.5, 500.5), (395.5, 540.5))):
        phase = phase + np.arctan2(yy - y, xx - x) - np.arctan2(yy - v, xx - w)
    return ss.wrap(phase), xx


@pytest.mark.parametrize("masked", [False, True])
def test_snaphu_works_in_windows_only(masked):
    """The point of it: around a few singularities SNAPHU sees small windows and every third cell, never the grid."""
    phase, xx = _with_singularities()
    mask = xx > 40 if masked else None
    seen = []

    def snaphu(p, m=None):
        seen.append(p.size)
        return ss._snaphu_smooth(p, m)

    fast = fs.unwrap_smooth(phase, snaphu, mask)
    assert seen and max(seen) < 0.15 * phase.size
    slow = ss._snaphu_smooth(phase, mask)
    if masked:
        fast, slow = (np.where(mask, u, np.nan) for u in (fast, slow))
    n = np.rint((fast - slow) / (2 * np.pi))
    beside = np.abs(n - np.nanmedian(n)) > 0                     # ways of equal cost: a cut may run a cell to the side
    assert np.count_nonzero(beside & np.isfinite(n)) < 150
    for y, x in ((160, 207), (398, 520)):
        beside[y - 25:y + 25, x - 35:x + 35] = False
    assert not (beside & np.isfinite(n)).any() and (masked or np.nanmedian(n) == 0)

    def length(u):
        return sum(int((np.abs(np.diff(u, axis=ax)) > np.pi).sum()) for ax in (0, 1))

    assert length(fast) == length(slow)


def test_where_windows_save_nothing_snaphu_takes_the_whole_grid(monkeypatch):
    phase, xx = _with_singularities((260, 300))
    monkeypatch.setattr(fs, "_MAX_SHARE", 0.0)
    for mask in (None, xx > 40):
        assert np.array_equal(fs.unwrap_smooth(phase, ss._snaphu_smooth, mask), ss._snaphu_smooth(phase, mask))


def test_without_a_singularity_nothing_is_left_to_snaphu():
    yy, xx = np.mgrid[:200, :260]
    truth = 2 * np.pi * (xx / 60 + 1.3 * np.sin(yy / 50)) + 1.0

    def snaphu(phase, mask=None):
        raise AssertionError("nothing to decide here")

    out = fs.unwrap_smooth(ss.wrap(truth), snaphu)
    np.testing.assert_allclose(out - out[0, 0], truth - truth[0, 0], atol=1e-9)
    assert 0 <= out[0, 0] < 2 * np.pi
    # two pieces that do not touch: each its own whole cycles
    mask = (xx < 100) | (xx > 140)
    out = fs.unwrap_smooth(ss.wrap(truth), snaphu, mask)
    for piece in (xx < 100, xx > 140):
        n = (out - truth)[piece] / (2 * np.pi)
        assert np.ptp(n) < 1e-9


def test_a_singularity_in_a_hole_of_the_mask():
    """No loop of cells shows it, but the way around the hole gains a cycle: a cut leads from the hole outward."""
    yy, xx = np.mgrid[:220, :240]
    phase = ss.wrap(np.arctan2(yy - 110.5, xx - 120.5) + 0.02 * xx)
    mask = np.hypot(yy - 110.5, xx - 120.5) > 20
    out = fs.unwrap_smooth(phase, ss._snaphu_smooth, mask)
    n = np.rint((out - ss._snaphu_smooth(phase, mask))[mask] / (2 * np.pi))
    assert np.ptp(n) == 0


@pytest.mark.parametrize("shape", [(12, 90), (90, 10), (60, 300)])
def test_narrow_grids(shape):
    rng = np.random.default_rng(5)
    phase = rng.uniform(-np.pi, np.pi, shape)                    # singularities all over
    assert np.array_equal(fs.unwrap_smooth(phase, ss._snaphu_smooth), ss._snaphu_smooth(phase))


def test_the_standard_output_comes_back(capfd):
    with fs._no_report():
        with fs._no_report():                                    # as a second thread would
            os.write(1, b"dropped")
        os.write(1, b"dropped")
    os.write(1, b"kept")
    assert capfd.readouterr().out == "kept"


def _bands(shape=(260, 220), seed=0):
    rng = np.random.default_rng(seed)
    y, x = 240.0 * (np.arange(shape[0])[::-1] + 0.5), 240.0 * (np.arange(shape[1]) + 0.5)
    X, Y = np.meshgrid(x, y)
    psi = 40.0 * np.arctan((Y - 31e3) / 3000.0)                          # deformation, rad of band A
    d = 25.0 * np.sin(2 * np.pi * X / 60e3) + 0.4 * Y / 1e3
    coherence = np.clip(0.55 + 0.4 * ndimage.gaussian_filter(rng.standard_normal(shape), 8) * 20, 0.05, 0.95)
    phi_a = psi + d + 0.05 * rng.standard_normal(shape)
    phi_b = F_B / F_A * psi + F_A / F_B * d + 0.25 * rng.standard_normal(shape)

    def cells(phase, f_c, kx):
        n = np.full(shape, kx * 48)
        return xr.Dataset({"ifg": (("y", "x"), coherence * np.exp(1j * phase) * n), "n": (("y", "x"), n),
                           "coherence": (("y", "x"), coherence)}, coords={"y": y, "x": x},
                          attrs={"center_frequency": f_c, "cell": 240.0, "pixels_per_cell": kx * 48})

    land = X + 0.3 * Y > 12e3
    return cells(phi_a, F_A, 48), cells(phi_b, F_B, 6), phi_a, land, np.abs(Y - 31e3) < 1500.0


@pytest.mark.filterwarnings("ignore:All-NaN slice", "ignore:unwrap_smooth_phase")
@pytest.mark.parametrize("options", [
    {},
    {"fill": "plane", "fill_m": 10000.0, "fill_reach_m": 12000.0},
    {"fill": "plane", "fill_m": (2600.0, 5000.0, 10000.0)},
    {"fill": "plane", "sigma_m": (10000.0, 10000.0), "fill_m": 10000.0, "order": 0, "smooth_m": None},
])
def test_the_fast_screen_is_the_screen(options):
    a, b, phi_a, land, fault = _bands()
    slow = ss.split_spectrum_screen(a, b, phi_a, valid=land, exclude=fault, **options)
    fast = ss.split_spectrum_screen(a, b, phi_a, valid=land, exclude=fault, fast=True, **options)
    assert slow.attrs["fast"] == 0 and fast.attrs["fast"] == 1
    assert np.array_equal(slow.mask, fast.mask) and 0.3 < float(slow.mask.mean()) < 0.95
    for name in ("screen", "sigma", "dispersive", "nondispersive"):
        p, q = slow[name].values, fast[name].values
        assert np.array_equal(np.isfinite(p), np.isfinite(q)), name
        assert np.nanmax(np.abs(p - q)) < 1e-4, name                     # rad of band A: 0.002 mm
