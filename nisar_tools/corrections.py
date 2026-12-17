"""Geolocation timing corrections for geocoding an RSLC.

A port of ISCE3 v0.25.16's `nisar.workflows.geocode_corrections.AzSrgCorrections`
with its two model-driven sources:

- **Solid Earth tides** (`isce3.solid_earth_tides`): pysolid's tidal
  displacement on a 0.23 deg grid, projected into radar range and azimuth by a
  `geo2rdr` of each point with and without the displacement. A few centimetres
  of slant range; needs the optional `pysolid` package.
- **Ionosphere** (`isce3.atmosphere.tec_product`): from a NISAR IMAGEN TEC
  file (`NISAR_ANC_TEC_*.json`). Range delay `40.31 * TEC_sub / f^2 / cos(inc)`
  at near and far range; azimuth shift from the along-track TEC
  gradient. **Metres** of slant range (a few metres for a dawn pass, up to
  about 10 m for an evening one) and 0.1-0.2 ms of azimuth time.
  The azimuth shift has two models (`tec_azimuth`). `"isce3"` is v0.25.16's:
  the vertical TEC rate along the swath-following pierce-point track taken
  as the rate within a target's aperture, no slant mapping, and |v_sat|^2 for
  the FM rate's v_eff^2 -- 11-31 % too large in a focused simulation.
  `"aperture"` takes the rate over the target's own aperture: its pierce
  point moves at u |v| (u, the share of the line of sight below the shell),
  the slant mapping is the range correction's, and v_eff^2 comes from the
  range acceleration. A focused simulation agrees with it to 0.1 %.

Both only move *where* a map pixel samples the RSLC: ISCE3 flattens with the
uncorrected range, so neither enters the GSLC phase through the flattening.

The ionospheric correction is applied only when a TEC file is supplied --
exactly what ISCE3 does -- and the product records whether it was. The data
guide does not list TEC among the supporting products, but ASF distributes the
files as the `NISAR_TEC` collection; `nisar_tools.download.download_tec`
finds and fetches the one covering an RSLC. The release P05023 GSLCs and GUNWs
we have checked were all made with one.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from . import radar

#: Ionospheric range-delay constant (m^3 / s^2) and the TECU scale.
K_IONO = 40.31
TECU = 1e16


# ---------------------------------------------------------------------------
# Decimated radar grid
# ---------------------------------------------------------------------------
def nominal_ground_spacing(grid, orbit):
    """`get_radar_grid_nominal_ground_spacing`: (azimuth, ground range) metres."""
    pos, vel = orbit.interpolate(np.array(grid.sensing_mid))
    llh, _ = radar.rdr2geo([grid.sensing_mid], [grid.mid_range], orbit, height=0.0,
                           wavelength=grid.wavelength, look_side=grid.look_side)
    target = radar.lonlat_to_xyz(llh[0, 0], llh[0, 1], llh[0, 2])
    azimuth_spacing = (np.linalg.norm(vel) / grid.prf * np.linalg.norm(target)
                       / np.linalg.norm(pos))
    enu = radar.xyz_to_enu_matrix(llh[0, 1], llh[0, 0]) @ (target - pos)
    cos_inc = -(enu[2] / np.linalg.norm(enu))
    sin_inc = np.sqrt(1.0 - cos_inc ** 2)
    return float(azimuth_spacing), float(grid.range_pixel_spacing / sin_inc)


def decimated_radar_grid(grid, orbit, posting=5000.0):
    """`_get_decimated_radar_grid`: the same corners at ~`posting` metres."""
    az_spacing, gr_spacing = nominal_ground_spacing(grid, orbit)
    length = max(int(az_spacing / posting * grid.length), 2)
    width = max(int(gr_spacing / posting * grid.width), 2)
    return grid.resize_keep_start_stop(length, width)


# ---------------------------------------------------------------------------
# Solid Earth tides
# ---------------------------------------------------------------------------
def _enu_vectors(lon_deg, lat_deg):
    """`get_enu_vec_from_lat_lon`: unit E, N, U in ECEF, each `(3, ...)`."""
    lon, lat = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    vec_u = np.array([np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)])
    vec_n = np.array([-np.cos(lon) * np.sin(lat), -np.sin(lon) * np.sin(lat), np.cos(lat)])
    vec_e = np.cross(vec_n, vec_u, axis=0)
    return vec_e, vec_n, vec_u


def solid_earth_tides(grid, lon_deg, lat_deg, hgt, orbit):
    """`isce3.solid_earth_tides.solid_earth_tides`: `(set_rg [m], set_az [s])`.

    `lon_deg`/`lat_deg`/`hgt` locate the decimated radar grid's pixels on
    the ground (degrees, metres).
    """
    try:
        import pysolid
    except ImportError as exc:
        raise ImportError(
            "solid Earth tide corrections need the optional 'pysolid' package "
            "(pip install pysolid), or pass solid_earth_tides=False"
        ) from exc
    from scipy.interpolate import RegularGridInterpolator

    step = 0.23
    x_min, x_max, y_min, y_max = radar.geo_bounding_box(grid, orbit, 4326, margin=step)
    width = int(np.ceil((x_max - x_min) / step))
    length = int(np.ceil((y_max - y_min) / step))
    attrs = {"LENGTH": length, "WIDTH": width, "X_FIRST": x_min, "Y_FIRST": y_max,
             "X_STEP": step, "Y_STEP": -step}
    mid = grid.ref_epoch + np.timedelta64(int(round(grid.sensing_mid * 1e6)), "us")
    when = datetime.fromisoformat(np.datetime_as_string(mid, unit="us"))
    set_e, set_n, set_u = pysolid.calc_solid_earth_tides_grid(when, attrs, display=False,
                                                              verbose=False)
    lat_vec = attrs["Y_FIRST"] + np.arange(length) * attrs["Y_STEP"]
    lon_vec = attrs["X_FIRST"] + np.arange(width) * attrs["X_STEP"]
    pts_src = (np.flipud(lat_vec), lon_vec)
    pts_dst = (np.ravel(lat_deg), np.ravel(lon_deg))
    shape = np.shape(lat_deg)
    rdr = [
        RegularGridInterpolator(pts_src, np.flipud(c), method="linear",
                                bounds_error=False, fill_value=0)(pts_dst).reshape(shape)
        for c in (set_e, set_n, set_u)
    ]

    vec_e, vec_n, vec_u = _enu_vectors(np.ravel(lon_deg), np.ravel(lat_deg))
    llh0 = np.stack([np.deg2rad(np.ravel(lon_deg)), np.deg2rad(np.ravel(lat_deg)),
                     np.ravel(hgt)], axis=1)
    xyz0 = radar.lonlat_to_xyz(llh0[:, 0], llh0[:, 1], llh0[:, 2])
    xyz1 = (xyz0 + vec_e.T * rdr[0].ravel()[:, None] + vec_n.T * rdr[1].ravel()[:, None]
            + vec_u.T * rdr[2].ravel()[:, None])
    kw = dict(orbit=orbit, doppler=None, wavelength=grid.wavelength,
              look_side=grid.look_side, threshold=1e-9, maxiter=25)
    t0, r0, _ = radar.geo2rdr_xyz(xyz0, **kw)
    t1, r1, _ = radar.geo2rdr_xyz(xyz1, **kw)
    return (r1 - r0).reshape(shape), (t1 - t0).reshape(shape)


# ---------------------------------------------------------------------------
# Ionosphere from an IMAGEN TEC file
# ---------------------------------------------------------------------------
def _tec_times(tec, grid, orbit, margin, staggered):
    """`_get_tec_time`: TEC sample times (s since epoch) and the kept mask."""
    utc = np.array([np.datetime64(t.replace("Z", ""), "ns") for t in tec["utc"]])
    t = np.array([radar.seconds_since(grid.ref_epoch, u) for u in utc])
    stagger = 0.0
    if staggered:
        spacing = (t[-1] - t[0]) / (len(t) - 1)
        stagger = spacing / 2.0
        margin = max(margin, stagger)
    start = max(orbit.start_time - stagger, grid.sensing_start - margin)
    stop = min(orbit.end_time + stagger, grid.sensing_stop + margin)
    keep = (t >= start) & (t <= stop)
    kept = t[keep]
    if kept.size < 2:
        raise ValueError("TEC file does not cover the radar grid")
    spacing = (kept[-1] - kept[0]) / (kept.size - 1)
    lo, hi = grid.sensing_start, grid.sensing_stop
    if staggered:
        lo, hi = lo - spacing / 2, hi + spacing / 2
    if not (kept[0] < lo and hi < kept[-1]):
        raise ValueError("cropped TEC grid does not contain the radar grid")
    return t, keep


def _incidence(t, r, grid, orbit):
    """`compute_incidence_angle` on the zero-height ellipsoid, radians."""
    sat, _ = orbit.interpolate(np.array(t))
    llh, _ = radar.rdr2geo([t], [r], orbit, height=0.0, wavelength=grid.wavelength,
                           look_side=grid.look_side)
    target = radar.lonlat_to_xyz(llh[0, 0], llh[0, 1], llh[0, 2])
    enu = radar.xyz_to_enu_matrix(llh[0, 1], llh[0, 0]) @ (target - sat)
    return float(np.arccos(abs(enu[2]) / np.linalg.norm(enu)))


def topside_flagged(tec, ref_epoch, start, stop):
    """Whether a topside TEC sample flagged low quality falls within `[start, stop]` (s since `ref_epoch`).

    `tec` is an IMAGEN TEC file's contents. ISCE3's develop branch
    (`should_use_only_total_tec`) then takes the total TEC alone, not the
    sub-orbital TEC (total minus topside). False for a file without the flags.
    """
    keys = ("topTecNrDataFlag", "topTecFrDataFlag")
    if not all(k in tec for k in keys):
        return False
    utc = np.array([np.datetime64(t.replace("Z", ""), "ns") for t in tec["utc"]])
    t = np.array([radar.seconds_since(ref_epoch, u) for u in utc])
    a, b = np.searchsorted(t, start, side="left"), np.searchsorted(t, stop, side="right")
    return bool(np.any(np.concatenate([np.asarray(tec[k])[a:b] for k in keys])))


#: Height of the thin shell on which IMAGEN places its pierce points (452-456 km above WGS84 in the 2026 TEC
#: files), used when a file carries no pierce-point coordinates.
IPP_SHELL_HEIGHT = 450e3
#: `tec_luts`' azimuth models.
TEC_AZIMUTH = ("isce3", "aperture")


def _ipp_shell_height(tec, keep):
    """Median ellipsoidal height (m) of the file's pierce points over the kept samples, else `IPP_SHELL_HEIGHT`."""
    keys = [f"{c}Ipp{s}" for s in ("Nr", "Fr") for c in "xyz"]
    if not all(k in tec for k in keys):
        return IPP_SHELL_HEIGHT
    heights = []
    for s in ("Nr", "Fr"):
        xyz = np.column_stack([np.asarray(tec[f"{c}Ipp{s}"], float) for c in "xyz"])[keep]
        good = np.linalg.norm(xyz, axis=1) > radar.WGS84_A / 2       # invalidCoordinates (0) and other non-positions
        if good.any():
            heights.append(radar.xyz_to_lonlat(xyz[good])[:, 2])
    return float(np.median(np.concatenate(heights))) if heights else IPP_SHELL_HEIGHT


def _aperture_geometry(t, srange, orbit, grid, center_frequency, shell_height, dt=0.5):
    """`(rate factor, azimuth FM rate [Hz/s])` of the zero-Doppler target at `(t, srange)` on the ellipsoid.

    The rate factor turns the vertical TEC rate along the swath-following pierce-point track (what the TEC file's
    samples follow) into the slant TEC rate over the target's own aperture: `1 / cos(incidence)` (the range
    correction's slant mapping) times the along-track speed of the target's pierce point (`u |v|`, u the share of
    the line of sight below the shell) over that of the swath-following one (~0.96 |v|). The FM rate is
    `-2 fc v_eff^2 / (c R)` with `v_eff^2 = |v|^2 + (s - T) . a`, the target's range acceleration times R
    (`v_sat v_ground` on a sphere).
    """
    def target(ti):
        llh, _ = radar.rdr2geo([ti], [srange], orbit, height=0.0, wavelength=grid.wavelength,
                               look_side=grid.look_side)
        return radar.lonlat_to_xyz(llh[0, 0], llh[0, 1], llh[0, 2])

    def pierce(sat, tgt):
        d = sat - tgt
        r_shell = np.linalg.norm(tgt) + shell_height
        td, dd = tgt @ d, d @ d
        u = (-td + np.sqrt(td ** 2 - dd * (tgt @ tgt - r_shell ** 2))) / dd
        return tgt + u * d, u

    t0, t1 = max(t - dt, orbit.start_time), min(t + dt, orbit.end_time)
    sat, vel = orbit.interpolate(np.array(t))
    sat0, vel0 = orbit.interpolate(np.array(t0))
    sat1, vel1 = orbit.interpolate(np.array(t1))
    acc = (vel1 - vel0) / (t1 - t0)
    tgt = target(t)
    los = sat - tgt
    v_eff2 = vel @ vel + los @ acc
    fm_rate = -2.0 * v_eff2 * center_frequency / (radar.SPEED_OF_LIGHT * np.linalg.norm(los))
    along = vel / np.linalg.norm(vel)
    _, u = pierce(sat, tgt)
    p0, _ = pierce(sat0, target(t0))
    p1, _ = pierce(sat1, target(t1))
    swath_speed = (p1 - p0) @ along / (t1 - t0)
    rate_factor = u * (vel @ along) / swath_speed / np.cos(_incidence(t, srange, grid, orbit))
    return float(rate_factor), float(fm_rate)


def tec_luts(json_path, center_frequency, orbit, grid, margin=40.0, total_only=False, tec_azimuth="isce3",
             floor=False):
    """`tec_lut2d_from_json_{az,srg}`: `(azimuth LUT [s], range LUT [m])`.

    `total_only` takes the total TEC rather than total minus topside. `tec_azimuth` is the azimuth model
    (`TEC_AZIMUTH`; module docstring): `"isce3"` (v0.25.16's) or `"aperture"` (the target's own aperture).
    `floor` sets the TEC below the satellite to zero where the topside TEC exceeds the total. NISAR's TEC files
    hold such samples, mostly unflagged, and ISCE3 turns them into a negative delay.
    """
    if tec_azimuth not in TEC_AZIMUTH:
        raise ValueError(f"tec_azimuth must be one of {TEC_AZIMUTH}, not {tec_azimuth!r}")
    with open(json_path) as fh:
        tec = json.load(fh)

    def tec_of(key):
        total = np.array(tec[f"totTec{key}"], float)
        below = total if total_only else total - np.array(tec[f"topTec{key}"], float)
        return np.maximum(below, 0.0) if floor else below
    rg_vec = [grid.starting_range, grid.end_range]

    # Slant range: delay at near and far range for each TEC sample.
    t_all, keep = _tec_times(tec, grid, orbit, margin, staggered=False)
    t_keep = t_all[keep]
    delta = []
    for key, rg in zip(("Nr", "Fr"), rg_vec):
        sub = tec_of(key)[keep]
        inc = np.array([_incidence(t, rg, grid, orbit) for t in t_keep])
        delta.append(K_IONO * sub * TECU / center_frequency ** 2 / np.cos(inc))
    srg = radar.LUT2d.from_coords(rg_vec, t_keep, np.vstack(delta).T)

    # Azimuth: from the along-track TEC gradient, on a half-sample-staggered grid.
    t_all, keep = _tec_times(tec, grid, orbit, margin, staggered=True)
    t_keep = t_all[keep]
    sub = np.vstack([tec_of(k)[keep] for k in ("Nr", "Fr")]).T
    spacing = (t_keep[-1] - t_keep[0]) / (t_keep.size - 1)
    t_stag = t_keep[1:] - spacing / 2
    gradient = np.diff(sub, axis=0) / spacing
    if tec_azimuth == "aperture":
        shell = _ipp_shell_height(tec, keep)
        geo = np.array([[_aperture_geometry(t, rg, orbit, grid, center_frequency, shell) for rg in rg_vec]
                        for t in t_stag])
        rate, fm_rate = geo[..., 0], geo[..., 1]
    else:
        _, vel = orbit.interpolate(t_stag)
        speed = np.linalg.norm(vel, axis=1)
        fm_rate = np.outer(-2.0 * speed ** 2 * (center_frequency / radar.SPEED_OF_LIGHT),
                           1.0 / np.array(rg_vec))
        rate = 1.0
    delay = (-2.0 * K_IONO / (radar.SPEED_OF_LIGHT * fm_rate * center_frequency)
             * gradient * rate * TECU)
    az = radar.LUT2d.from_coords(rg_vec, t_stag, delay)
    return az, srg


# ---------------------------------------------------------------------------
# The combined corrections (AzSrgCorrections)
# ---------------------------------------------------------------------------
@dataclass
class TimingCorrections:
    """Correction LUTs on the decimated radar grid, plus what to record.

    `azimuth` (seconds) and `slant_range` (metres) are `None` when no
    correction of that kind was computed -- ISCE3's empty LUT.
    `ionosphere_range` is the TEC part of `slant_range` alone, over the same
    table (`None` without a TEC file): the band's own dispersive delay, which
    a band offset measured on the RSLC also holds.
    """

    grid: radar.RadarGrid
    azimuth: radar.LUT2d = None
    slant_range: radar.LUT2d = None
    arrays: dict = field(default_factory=dict)
    tec_file: str = None
    solid_earth_tides: bool = False
    total_tec_only: bool = False
    ionosphere_range: radar.LUT2d = None
    tec_azimuth: str = None

    @property
    def az_vec(self):
        """Azimuth time of each line of the decimated grid, in seconds."""
        return self.grid.sensing_start + np.arange(self.grid.length) / self.grid.prf

    @property
    def rg_vec(self):
        """Slant range of each sample of the decimated grid, in metres."""
        return self.grid.starting_range + np.arange(self.grid.width) * self.grid.range_pixel_spacing


def compute_timing_corrections(radar_grid, orbit, center_frequency, dem=None,
                               tec_file=None, solid_earth_tides=True, check_topside=False, tec_azimuth="isce3"):
    """`AzSrgCorrections` for one frequency's radar grid.

    `dem` is a `nisar_tools.dem.DEMInterpolator` for the SET
    ground positions (`None` = ellipsoid). `check_topside` takes the total TEC
    alone where a topside sample over the grid is flagged low quality
    (`topside_flagged`, ISCE3's develop branch; v0.25.16 subtracts it
    unchecked), and floors the TEC below the satellite at zero where the
    topside exceeds the total (`tec_luts(floor=)`; both ISCE3 versions keep the
    negative delay). `tec_azimuth` is the azimuth ionospheric model (`tec_luts`):
    `"isce3"` (v0.25.16's, the default, as ASF's GSLCs) or `"aperture"`.
    Returns `TimingCorrections`.
    """
    scaled = decimated_radar_grid(radar_grid, orbit)
    out = TimingCorrections(grid=scaled, tec_file=str(tec_file) if tec_file else None,
                            solid_earth_tides=bool(solid_earth_tides))
    if not solid_earth_tides and tec_file is None:
        return out

    def _lut(data):
        return radar.LUT2d(scaled.starting_range, scaled.sensing_start,
                           scaled.range_pixel_spacing, 1.0 / scaled.prf, data)

    set_rg = None
    if solid_earth_tides:
        tt, rr = np.meshgrid(out.az_vec, out.rg_vec, indexing="ij")
        # The box in the DEM's own CRS: a projected DEM (the polar EPSG:3031/3413 ones) would otherwise be read at
        # the lon/lat numbers taken as metres.
        dem_fn = None if dem is None else dem.coarse_sampler(
            radar.geo_bounding_box(scaled, orbit, dem.epsg, margin=0.1))
        llh, _ = radar.rdr2geo(tt.ravel(), rr.ravel(), orbit, height=0.0,
                               wavelength=scaled.wavelength, look_side=scaled.look_side,
                               threshold=1e-7, maxiter=25, extraiter=10, dem=dem_fn)
        lon = np.degrees(llh[:, 0]).reshape(tt.shape)
        lat = np.degrees(llh[:, 1]).reshape(tt.shape)
        hgt = llh[:, 2].reshape(tt.shape)
        set_rg, _ = solid_earth_tides_fn(scaled, lon, lat, hgt, orbit)

    if tec_file is not None:
        if check_topside:
            with open(tec_file) as fh:
                out.total_tec_only = topside_flagged(json.load(fh), radar_grid.ref_epoch,
                                                     out.az_vec[0], out.az_vec[-1])
        out.tec_azimuth = tec_azimuth
        az_tec, rg_tec = tec_luts(tec_file, center_frequency, orbit, radar_grid, total_only=out.total_tec_only,
                                  tec_azimuth=tec_azimuth, floor=check_topside)
        if set_rg is None:
            out.azimuth, out.slant_range = az_tec, rg_tec
            out.ionosphere_range = rg_tec
            out.arrays["azimuthIonosphere"] = az_tec.data
            out.arrays["slantRangeIonosphere"] = rg_tec.data
            return out
        tt, rr = np.meshgrid(out.az_vec, out.rg_vec, indexing="ij")
        tec_az = az_tec.eval(tt, rr)
        tec_rg = rg_tec.eval(tt, rr)
        out.arrays["azimuthIonosphere"] = tec_az
        out.arrays["slantRangeIonosphere"] = tec_rg
        out.arrays["slantRangeSolidEarthTides"] = set_rg
        out.azimuth = _lut(tec_az)
        out.slant_range = _lut(set_rg + tec_rg)
        out.ionosphere_range = _lut(tec_rg)
        return out

    out.arrays["slantRangeSolidEarthTides"] = set_rg
    out.slant_range = _lut(set_rg)
    return out


# The public name stays importable; the module-level alias avoids the
# parameter of the same name shadowing it inside compute_timing_corrections.
solid_earth_tides_fn = solid_earth_tides
