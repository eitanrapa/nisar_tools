"""Equivalence tests: dask kernels vs verbatim numpy vs the legacy module.

These are load-bearing: if the lazy `map_overlap` multilook matches the
original global-filter result across chunk layouts, the rest of the pipeline
can rely on the kernels being correct.
"""

import dask.array as da
import numpy as np
import pytest

import legacy_reference as legacy  # the original procedural module, as oracle
from nisar_tools import _kernels


CONVOLUTIONS = ["Uniform", "Gaussian"]
DOWNSAMPLE = [False, True]
# Include a non-square, non-multiple-of-looks shape to exercise truncation.
SHAPES = [(64, 64), (70, 53)]


def _max_xy(ny, nx, looks):
    return nx // looks * looks, ny // looks * looks


@pytest.mark.parametrize("convolution", CONVOLUTIONS)
@pytest.mark.parametrize("downsample", DOWNSAMPLE)
@pytest.mark.parametrize("shape", SHAPES)
def test_multilook_numpy_matches_legacy(convolution, downsample, shape):
    rng = np.random.default_rng(0)
    ny, nx = shape
    arr = rng.standard_normal(shape).astype(np.float64)
    max_x, max_y = _max_xy(ny, nx, 5)

    out = _kernels.multilook(arr, max_x, max_y, 5, downsample, convolution)
    ref = legacy._multilook_array(arr, max_x, max_y, 5, downsample, convolution)

    np.testing.assert_allclose(out, ref)


@pytest.mark.parametrize("convolution", CONVOLUTIONS)
@pytest.mark.parametrize("downsample", DOWNSAMPLE)
@pytest.mark.parametrize("shape", SHAPES)
def test_multilook_dask_matches_numpy_real(convolution, downsample, shape):
    rng = np.random.default_rng(1)
    ny, nx = shape
    arr = rng.standard_normal(shape).astype(np.float64)
    max_x, max_y = _max_xy(ny, nx, 5)

    # Deliberately tiny chunks so many chunk seams fall inside the filter reach.
    darr = da.from_array(arr, chunks=(16, 16))

    out = _kernels.multilook_dask(darr, max_x, max_y, 5, downsample, convolution).compute()
    ref = _kernels.multilook(arr, max_x, max_y, 5, downsample, convolution)

    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("convolution", CONVOLUTIONS)
@pytest.mark.parametrize("downsample", DOWNSAMPLE)
@pytest.mark.parametrize("shape", SHAPES)
def test_igram_coherence_dask_matches_legacy(convolution, downsample, shape):
    rng = np.random.default_rng(2)
    ny, nx = shape
    c1 = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    c2 = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    max_x, max_y = _max_xy(ny, nx, 5)

    igram_ref, corr_ref = legacy._calculate_multilooked_interferograms(
        c1, c2, max_x, max_y, 5, downsample, convolution
    )

    d1 = da.from_array(c1, chunks=(16, 16))
    d2 = da.from_array(c2, chunks=(16, 16))
    # nan_aware=False is the legacy formula; the NaN-aware default deliberately
    # differs from it in the interferogram amplitude near the raster border
    # (see tests/test_nan_aware.py).
    igram_d, corr_d = _kernels.igram_coherence(
        d1, d2, max_x, max_y, 5, downsample, convolution, nan_aware=False
    )
    igram_d = np.asarray(igram_d)
    corr_d = np.asarray(corr_d)

    np.testing.assert_allclose(igram_d, igram_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(corr_d, corr_ref, rtol=1e-4, atol=1e-4)
    assert corr_d.dtype == np.float32


@pytest.mark.parametrize("convolution", CONVOLUTIONS)
@pytest.mark.parametrize("downsample", DOWNSAMPLE)
def test_multilook_dask_3d_filters_only_spatial(convolution, downsample):
    # A stacked (pair, y, x) array must be filtered slice-by-slice: each slice
    # must match the 2D result, with no mixing across the leading axis.
    rng = np.random.default_rng(7)
    npair, ny, nx = 3, 40, 32
    arr = rng.standard_normal((npair, ny, nx))
    max_x, max_y = _max_xy(ny, nx, 5)

    darr = da.from_array(arr, chunks=(npair, 16, 16))  # whole stack in one chunk
    out = _kernels.multilook_dask(darr, max_x, max_y, 5, downsample, convolution).compute()

    for k in range(npair):
        ref = _kernels.multilook(arr[k], max_x, max_y, 5, downsample, convolution)
        np.testing.assert_allclose(out[k], ref, rtol=1e-6, atol=1e-6)


# NOTE: `snaphu_params` deliberately does not match
# `legacy._calculate_snaphu_params`, so it has no equivalence test. The legacy
# formula derives the tile grid from `nproc`, but the tiling decides where
# SNAPHU's 2*pi seams fall, so it is part of the *answer*, while `nproc` is only
# how many tiles may be solved at once. Deriving one from the other makes the
# unwrapped phase change with `nproc` while the params hash does not, and lets a
# small `nproc` produce tiles past SNAPHU's per-tile region ceiling. The sizing
# rules are pinned by the `test_snaphu_params_*` tests in tests/test_unwrap.py.


def test_snaphu_nlooks_matches_legacy():
    assert _kernels.snaphu_nlooks(5, 5, 10.0, 10.0, 8, 3) == legacy._calculate_snaphu_nlooks(
        5, 5, 10.0, 10.0, 8, 3
    )


def test_gaussian_sigma_option_defaults_to_looks_and_narrows_the_filter():
    """`sigma=None` is the legacy `sigma=looks`; a smaller sigma keeps more of a steep phase ramp."""
    import numpy as np
    from nisar_tools import _kernels as K
    ny, nx, looks = 120, 120, 10
    yy, xx = np.mgrid[0:ny, 0:nx]
    ramp = np.exp(1j * 2 * np.pi * xx / 25.0).astype(np.complex64)   # 25-sample fringes (half the output Nyquist rate)
    a = K.multilook(ramp, nx, ny, looks, True, "Gaussian")
    b = K.multilook(ramp, nx, ny, looks, True, "Gaussian", sigma=looks)
    np.testing.assert_array_equal(a, b)
    c = K.multilook(ramp, nx, ny, looks, True, "Gaussian", sigma=looks / 2)
    inner = (slice(3, -3), slice(3, -3))
    assert np.abs(c[inner]).mean() > 2 * np.abs(a[inner]).mean()
    assert K._overlap_depth(looks, "Gaussian", looks / 2) == int(4.0 * looks / 2 + 0.5) + 1   # even: half a sample early


@pytest.mark.parametrize("looks", [4, 5, 10])
@pytest.mark.parametrize("sigma", [None, 2.5])
def test_a_downsampled_gaussian_sits_on_its_blocks_coordinates(looks, sigma):
    """A linear field multilooked is the field at the block's mean coordinate, even looks included."""
    reach = _kernels._overlap_depth(looks, "Gaussian", sigma)
    margin = reach // looks + 2                             # output pixels clear of the zero padding
    ny, nx = (2 * margin + 4) * looks + 3, (2 * margin + 6) * looks + 1
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    ramp = 0.3 * xx - 0.2 * yy
    max_x, max_y = _max_xy(ny, nx, looks)
    x = _kernels.downsampled_coords(np.arange(nx, dtype=float), looks, max_x)
    y = _kernels.downsampled_coords(np.arange(ny, dtype=float), looks, max_y)
    want = 0.3 * x[None, :] - 0.2 * y[:, None]
    weight = _kernels.boundary_response(ny, nx, max_x, max_y, looks, True, "Gaussian", sigma=sigma)
    inner = (slice(margin, -margin), slice(margin, -margin))
    for out in (_kernels.multilook(ramp, max_x, max_y, looks, True, "Gaussian", sigma=sigma),
                _kernels.multilook_dask(da.from_array(ramp, chunks=(7, 9)), max_x, max_y, looks, True, "Gaussian",
                                        sigma=sigma).compute()):
        np.testing.assert_allclose((out / weight)[inner], want[inner], atol=1e-9)


def test_looks_and_sigma_per_axis_parse():
    """`looks` is one count for both axes or a `(y, x)` pair; a scalar is recorded as the int it always was."""
    assert _kernels.look_pair(10) == (10, 10) and _kernels.look_pair((10, 5)) == (10, 5)
    assert _kernels.look_pair([4.0, 2]) == (4, 2) and _kernels.look_pair(np.int64(3)) == (3, 3)
    assert _kernels.looks_attr(10) == 10 and _kernels.looks_attr((5, 5)) == 5 and _kernels.looks_attr((10, 5)) == [10, 5]
    for bad in (0, 2.5, (1, 2, 3), (4, 0), "10"):
        with pytest.raises(ValueError):
            _kernels.look_pair(bad)
    assert _kernels.sigma_pair((10, 5)) == (10.0, 5.0) and _kernels.sigma_pair(10, 5) == (5.0, 5.0)
    assert _kernels.sigma_pair((10, 5), (5, 2.5)) == (5.0, 2.5)
    with pytest.raises(ValueError, match="per axis"):
        _kernels.sigma_pair((10, 5), 5)
    assert _kernels.sigma_attr(10, 5) == 5.0 and _kernels.sigma_attr((10, 5), (5, 2.5)) == [5.0, 2.5]


@pytest.mark.parametrize("convolution", CONVOLUTIONS)
@pytest.mark.parametrize("looks, sigma", [((4, 5), None), ((5, 4), None), ((10, 5), None), ((3, 6), (2.5, 1.5))])
def test_looks_per_axis_sit_on_their_blocks_coordinates(convolution, looks, sigma):
    """Looks that differ per axis (20 MHz GSLCs post at 10 m in x, 5 m in y): a linear field multilooked is the field
    at each block's mean coordinate along both axes, numpy and dask (across chunk seams) alike, and each axis's
    boundary response is the scalar kernel's for that axis's looks."""
    sigma = sigma if convolution == "Gaussian" else None
    (ly, lx), (dy, dx) = looks, _kernels._overlap_depths(looks, convolution, sigma)
    my, mx = dy // ly + 2, dx // lx + 2                     # output pixels clear of the zero padding
    ny, nx = (2 * my + 4) * ly + 3, (2 * mx + 6) * lx + 1
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    ramp = 0.3 * xx - 0.2 * yy
    max_x, max_y = nx // lx * lx, ny // ly * ly
    x = _kernels.downsampled_coords(np.arange(nx, dtype=float), lx, max_x)
    y = _kernels.downsampled_coords(np.arange(ny, dtype=float), ly, max_y)
    want = 0.3 * x[None, :] - 0.2 * y[:, None]
    weight = _kernels.boundary_response(ny, nx, max_x, max_y, looks, True, convolution, sigma=sigma)
    out = _kernels.multilook(ramp, max_x, max_y, looks, True, convolution, sigma=sigma)
    lazy = _kernels.multilook_dask(da.from_array(ramp, chunks=(7, 9)), max_x, max_y, looks, True, convolution,
                                   sigma=sigma).compute()
    assert out.shape == weight.shape == (max_y // ly, max_x // lx)
    np.testing.assert_allclose(lazy, out, rtol=0, atol=1e-12)
    inner = (slice(my, -my), slice(mx, -mx))
    np.testing.assert_allclose((out / weight)[inner], want[inner], atol=1e-9)
    sy, sx = (None, None) if sigma is None else sigma
    py, px = _kernels.boundary_response_profiles(ny, nx, max_x, max_y, looks, True, convolution, sigma=sigma)
    np.testing.assert_array_equal(py, _kernels.boundary_response_profiles(ny, 1, 1, max_y, ly, True, convolution,
                                                                          sigma=sy)[0])
    np.testing.assert_array_equal(px, _kernels.boundary_response_profiles(1, nx, max_x, 1, lx, True, convolution,
                                                                          sigma=sx)[1])
