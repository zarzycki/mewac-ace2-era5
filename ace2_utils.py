"""
Shared functions for deriving fields from ACE2-ERA5 output: hybrid-level
pressures, interpolation to pressure levels, geopotential height, sea-level
pressure, precipitable water, SST masking and variable passthrough.

ACE2-ERA5 has 8 hybrid sigma-pressure levels, index 0 = TOA-most,
index 7 = near-surface. Every level-indexed array here is stacked level-first
in that order.

Used by postprocess_pressure_levels.py. Import-safe: defines functions and
constants only.
"""
import numpy as np

G = 9.80665       # m/s^2
RD = 287.05       # J/(kg K), dry air gas constant
LAPSE_RATE = 0.0065  # K/m, standard atmosphere lapse rate, used for the PSL reduction
LAND_FRACTION_THRESHOLD = 0.5      # gridpoints at/above this are masked out of SST

# Global/annual-mean ERA5 temperature profile (8 years from 1981-1996), the "first guess"
# for interpolating T in interp_layer_means(). Pressures in hPa, temperatures in K.
T_CLIM_PLEV = np.array([
    1., 2., 3., 5., 7., 10., 20., 30., 50., 70.,
    100., 125., 150., 175., 200., 225., 250., 300., 350., 400.,
    450., 500., 550., 600., 650., 700., 750., 775., 800., 825.,
    850., 875., 900., 925., 950., 975., 1000.,
])
T_CLIM = np.array([
    262.1, 260.2, 253.2, 240.4, 233.2, 228.8, 222.0, 217.6, 212.0, 207.4,
    205.1, 207.8, 211.5, 215.1, 218.4, 221.9, 225.5, 233.2, 240.6, 247.4,
    253.3, 258.4, 262.8, 266.7, 270.3, 273.5, 276.4, 277.7, 278.9, 280.0,
    281.0, 282.0, 283.0, 284.0, 285.2, 286.6, 288.2,
])

# Written into ak/bk/PRESsfc/T/Q's netCDF attrs so the formula travels with the
# file -- layer_pressures() below has the same formula in code.
LEVEL_PRESSURE_FORMULA = (
    "Hybrid sigma-pressure interface pressure (Pa), k=0..8, 0=TOA, 8=surface: "
    "p_int[k] = ak[k] + bk[k] * PRESsfc. Level pressure (Pa) for lev=0..7 "
    "(T/Q's lev axis, 0=TOA-most, matching ACE2's native level order): "
    "p_lev[k] = 0.5 * (p_int[k] + p_int[k+1]). ak is already in Pa, not hPa -- "
    "do not multiply by 1000."
)


def layer_pressures(presfc, ak, bk):
    """Per-gridpoint interface and midpoint pressures (Pa) for all 8 levels.

    presfc: (..., lat, lon)
    ak, bk: (9,) hybrid coefficients, interface 0 = TOA, interface 8 = surface
    Returns p_int (..., 9, lat, lon), p_mid (..., 8, lat, lon)
    """
    ak = ak.reshape((9,) + (1,) * presfc.ndim)
    bk = bk.reshape((9,) + (1,) * presfc.ndim)
    p_int = ak + bk * presfc[np.newaxis, ...]  # (9, ..., lat, lon)
    p_mid = 0.5 * (p_int[:-1] + p_int[1:])  # (8, ..., lat, lon)
    return p_int, p_mid


# ====================================================================================
# Interpolation from layer means to pressure levels
# ====================================================================================

def clim_layer_means(p_int):
    """Average the T_CLIM profile over each model layer.

    INPUTS:
    p_int = (nlev+1, ...) interface pressures (Pa), interface 0 = TOA

    RETURNS:
    (nlev, ...) mass-weighted layer means of T_CLIM (K)
    """
    # integrate T_CLIM dp downward from p = 0 on a fine (0.5 hPa) grid
    p_fine = np.arange(0.0, 110001.0, 50.0)
    t_fine = np.interp(p_fine, T_CLIM_PLEV * 100.0, T_CLIM)
    dp = p_fine[1] - p_fine[0]
    t_cum = np.concatenate([[0.0], np.cumsum(0.5 * (t_fine[:-1] + t_fine[1:]) * dp)])

    # layer mean = (integral at bottom - integral at top) / layer thickness
    t_cum_int = np.interp(p_int, p_fine, t_cum)
    return np.diff(t_cum_int, axis=0) / np.diff(p_int, axis=0)


def layer_edge_values(field_levels, p_int):
    """Field values at the layer interfaces, given only the layer means.

    Each layer gets a parabola whose mean equals the layer mean. Requiring the
    value and slope to match across every interface gives one equation per
    interface, i.e., a tridiagonal system, solved here with the Thomas algorithm.

    INPUTS:
    field_levels = (nlev, ...) layer means
    p_int = (nlev+1, ...) interface pressures (Pa)

    RETURNS:
    edge = (nlev+1, ...) field values at the interfaces
    """
    nlev = field_levels.shape[0]
    nlevp1 = nlev + 1
    rdp = 1.0 / np.diff(p_int, axis=0)   # 1/thickness of each layer

    # Build the matrix. Each layer contributes to the interface above and below it.
    # (the profile is assumed to have zero slope at the TOA and surface)
    diag = np.zeros(p_int.shape)
    edge = np.zeros(p_int.shape)         # starts as the right-hand side
    for kk in range(nlev):
        diag[kk] += 2.0 * rdp[kk]
        diag[kk + 1] += 2.0 * rdp[kk]
        edge[kk] += 3.0 * field_levels[kk] * rdp[kk]
        edge[kk + 1] += 3.0 * field_levels[kk] * rdp[kk]

    # forward sweep, TOA -> surface
    for kk in range(1, nlevp1):
        fac = rdp[kk - 1] / diag[kk - 1]
        diag[kk] -= fac * rdp[kk - 1]
        edge[kk] -= fac * edge[kk - 1]

    # back substitution, surface -> TOA
    edge[nlev] /= diag[nlev]
    for kk in range(nlev - 1, -1, -1):
        edge[kk] = (edge[kk] - rdp[kk] * edge[kk + 1]) / diag[kk]

    return edge


def interp_layer_means(field_levels, p_int, target_hpa, use_t_clim=False):
    """Interpolate a field on the model layers to a target pressure.

    ACE2's level fields are mass-weighted means over each layer, NOT values at the
    layer midpoint. Drawing straight lines between them cuts off any curvature, e.g.,
    weakens the jet and moistens Q600. Here we fit a smooth profile that gives back
    the layer means exactly, then read it at the target.

    INPUTS:
    field_levels = (nlev, ..., lat, lon) layer means, level 0 = TOA
    p_int = (nlev+1, ..., lat, lon) interface pressures (Pa) from layer_pressures
    target_hpa = scalar target pressure (hPa)
    use_t_clim = True -> fit the departure from T_CLIM instead of the full field.
                 Use for temperature ONLY (T bends too sharply for 8 layers)

    RETURNS:
    out = (..., lat, lon) field at target_hpa, NaN where the target is below ground
    """
    target_pa = target_hpa * 100.0
    nlev = field_levels.shape[0]
    out = np.full(field_levels.shape[1:], np.nan, dtype=field_levels.dtype)

    # Loop over everything but lev/lat/lon (i.e., sample, time) to keep memory small
    for ii in np.ndindex(field_levels.shape[1:-2]):
        pint = p_int[(slice(None),) + ii]
        lev_mean = field_levels[(slice(None),) + ii]
        if use_t_clim:
            lev_mean = lev_mean - clim_layer_means(pint)

        edge = layer_edge_values(lev_mean, pint)

        for kk in range(nlev):
            # frac = 0 at the top of layer kk, 1 at the bottom
            frac = (target_pa - pint[kk]) / (pint[kk + 1] - pint[kk])
            in_layer = (frac >= 0.0) & (frac <= 1.0)
            curv = 6.0 * lev_mean[kk] - 3.0 * (edge[kk] + edge[kk + 1])
            val = edge[kk] + frac * (edge[kk + 1] - edge[kk] + curv * (1.0 - frac))
            out[ii] = np.where(in_layer, val, out[ii])

    if use_t_clim:
        # add the first guess back in at the target level
        out += np.interp(target_hpa, T_CLIM_PLEV, T_CLIM).astype(out.dtype)

    return out


def geopotential_height_at_pressure(t_levels, q_levels, p_int, h500, target_hpa):
    """Hydrostatic integration anchored at the model's native 500hPa height (h500).

    Integrating upward from the terrain-following surface (as an earlier version
    of this function did) bakes topographic grid noise into the result -- over
    land, Z300's grid-scale roughness came out ~10x its ocean value and correlated
    0.6 with terrain roughness. h500 is itself a native, dynamically-smooth model
    output (not terrain-following), so anchoring there and integrating only the
    thin hypsometric slice up to target_hpa avoids dragging surface noise through
    the whole column. Only valid for target_hpa <= 500 (integrating upward from
    the anchor); for targets below 500hPa a surface-anchored integration would be
    needed instead.
    """
    assert target_hpa <= 500, "anchor is 500hPa; targets must be at or above it"
    tv_levels = t_levels * (1.0 + 0.608 * q_levels)  # virtual temperature, level 0..7
    log_p_int = np.log(np.maximum(p_int, 1e-3))
    log_500 = np.log(50000.0)
    log_target = np.log(target_hpa * 100.0)

    out = np.broadcast_to(h500, p_int.shape[1:]).astype(p_int.dtype).copy()
    for k in range(8):
        # overlap, in log-p, of layer k's [top, bottom] interfaces with [target, 500hPa]
        lo = np.maximum(log_p_int[k], log_target)
        hi = np.minimum(log_p_int[k + 1], log_500)
        dlnp = np.maximum(hi - lo, 0.0)
        out += (RD * tv_levels[k] / G) * dlnp
    return out


def total_precipitable_water(q_levels, p_int):
    """Vertical integral of specific total water: TPW = (1/g) * sum_k q_k * dp_k.

    q_levels: (8, ..., lat, lon) specific total water on levels 0..7 (kg/kg)
    p_int: (9, ..., lat, lon) interface pressures (Pa), interface 0 = TOA
    Returns TPW in kg/m^2 (equivalently mm of liquid water).
    """
    dp = p_int[1:] - p_int[:-1]  # (8, ..., lat, lon), layer pressure thickness
    return np.sum(q_levels * dp, axis=0) / G


def sea_level_pressure(presfc, t_lowest_level, p_lowest_level, hgtsfc):
    """Reduce surface pressure to sea level, Trenberth et al. (1993) method.

    Same algorithm as CESM/CAM's cpslec and (in spirit) ECMWF's MSL, so PSL is
    comparable to ERA5's:
      1. Surface temperature T* is extrapolated from the lowest model level
         (not TMP2m) with the standard lapse rate. TMP2m's diurnal skin
         heating and winter surface inversions otherwise put a spurious
         diurnal cycle and a +20-40 hPa bias into PSL over high terrain.
      2. T* and the sea-level temperature T0 = T* + lapse*z are capped
         (290.5 K / 255 K), so very warm or very cold columns aren't
         extrapolated through kilometres of fictitious atmosphere.
    Where the surface is at sea level, PSL == PRESsfc exactly.

    presfc, t_lowest_level, p_lowest_level: (..., lat, lon); p in Pa, T in K
    hgtsfc: (lat, lon) surface height (m)
    """
    alpha_std = RD * LAPSE_RATE / G
    phis = G * hgtsfc
    at_sea_level = np.abs(hgtsfc) < 1e-4
    safe_phis = np.where(at_sea_level, 1.0, phis)  # only used where masked out below

    t_star = t_lowest_level * (1.0 + alpha_std * (presfc / p_lowest_level - 1.0))
    t0 = t_star + LAPSE_RATE * hgtsfc

    warm_t0 = (t_star <= 290.5) & (t0 > 290.5)  # cap T0 at 290.5 K
    hot = (t_star > 290.5) & (t0 > 290.5)       # isothermal, T* pulled toward 290.5 K
    cold = ~warm_t0 & ~hot & (t_star < 255.0)   # T* pulled toward 255 K
    alpha = np.where(warm_t0, RD * (290.5 - t_star) / safe_phis, alpha_std)
    alpha = np.where(hot, 0.0, alpha)
    t_star = np.where(hot, 0.5 * (290.5 + t_star), t_star)
    t_star = np.where(cold, 0.5 * (255.0 + t_star), t_star)

    beta = phis / (RD * t_star)
    ab = alpha * beta
    psl = presfc * np.exp(beta * (1.0 - ab / 2.0 + ab ** 2 / 3.0))
    return np.where(at_sea_level, presfc, psl)


def smooth_121_over_land(field, land_fraction, threshold=LAND_FRACTION_THRESHOLD):
    """One pass of a 1-2-1 filter in lon then lat, kept only at land points.

    Takes the edge off the grid-scale terrain imprint left by reducing 1-degree
    surface pressure to sea level (present in ERA5 itself, not a model
    artifact). Ocean values are returned unchanged. Lon wraps around; lat
    edges reuse the edge row.
    """
    f = 0.25 * np.roll(field, 1, axis=-1) + 0.5 * field + 0.25 * np.roll(field, -1, axis=-1)
    padded = np.concatenate([f[..., :1, :], f, f[..., -1:, :]], axis=-2)
    f = 0.25 * padded[..., :-2, :] + 0.5 * padded[..., 1:-1, :] + 0.25 * padded[..., 2:, :]
    return np.where(land_fraction >= threshold, f, field)


def sea_surface_temperature(surface_temperature, land_fraction, threshold=LAND_FRACTION_THRESHOLD):
    """Mask surface_temperature to ocean(+sea-ice) gridpoints, as an SST proxy.

    ACE2 has no dedicated SST output: surface_temperature is one skin
    temperature shared by land, ocean and sea ice. Land values are nothing
    like SST, so this masks them out using land_fraction (static, from the
    forcing files). It does NOT mask sea ice separately -- land_fraction
    alone can't distinguish open ocean from ice-covered ocean, and
    sea_ice_fraction varies in time across (and within) forcing files, which
    this function doesn't have aligned here. Over sea ice, the result is the
    model's ice/snow surface temperature, not real SST; if that matters for
    your analysis, additionally mask by sea_ice_fraction from the matching
    forcing_data/forcing_<year>.nc timesteps.
    """
    return np.where(land_fraction < threshold, surface_temperature, np.nan)


def build_passthrough_vars(ds, passthrough_map):
    """Copy variables straight from the predictions file, no derivation.

    passthrough_map: {output_name: source_name_in_predictions_nc}
    Returns a dict of {output_name: (dims, data)}, ready to merge into an
    xr.Dataset constructor alongside the derived variables.
    """
    result = {}
    for out_name, src_name in passthrough_map.items():
        if src_name not in ds.data_vars:
            raise KeyError(
                f"Passthrough var '{out_name}' wants source '{src_name}', but "
                f"it's not in the predictions file. Add '{src_name}' to "
                f"data_writer.names in the inference config and re-run. "
                f"Available vars in this file: {sorted(ds.data_vars)}"
            )
        result[out_name] = (ds[src_name].dims, ds[src_name].data)
    return result
