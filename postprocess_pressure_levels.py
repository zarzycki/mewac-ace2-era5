"""
Derive fixed-pressure-level variables (PSL, U/V at 850/500/250, Z300, T400,
Q600, SST, TPW) from an ACE2-ERA5 prediction file, using the raw hybrid
sigma-pressure level fields requested via pressure_level_vars_config.yaml (or
pressure_levels_<span>_config.yaml for multi-year runs).

Also passes through the full-column level fields (T, Q), PRESsfc, and the
hybrid coefficients (ak, bk) unchanged, so anyone with the output file can
derive T/Q at a pressure not in this script's fixed list themselves, via the
same p_level[k] = 0.5*(ak[k]+bk[k]*PRESsfc + ak[k+1]+bk[k+1]*PRESsfc) and
log-pressure interpolation this script uses internally (see README.md).

ACE2-ERA5 predicts on 8 hybrid sigma-pressure levels (index 0 = TOA-most,
index 7 = near-surface), not fixed pressure levels, so anything at a named
pressure (850hPa, 300hPa, etc.) has to be interpolated/derived after the run.

Not everything needs that treatment, though: plenty of ACE2's 50 native
outputs (see OUTPUT_VARIABLES.md) are already exactly what you want with no
math involved -- e.g. ULWRFtoa is a native 2D flux field, and h500 already
*is* 500hPa geopotential height. PASSTHROUGH_VARS below is for those: list
{output_name: source_name_in_predictions_nc} and it's copied straight
through, only renamed if you want. The source variable must have been
requested in the inference config's data_writer.names -- if it wasn't
saved, this raises a clear error rather than a cryptic KeyError.

Note: SLP is not a separate variable here -- it's the same quantity as PSL
(both are surface pressure reduced to sea level), so there's no second
derivation to add.

Usage:
    python3 postprocess_pressure_levels.py <predictions.nc> <forcing_dir> <output.nc>
"""
import sys
import numpy as np
import xarray as xr

G = 9.80665       # m/s^2
RD = 287.05       # J/(kg K), dry air gas constant
LAPSE_RATE = 0.0065  # K/m, standard atmosphere lapse rate, used for the PSL reduction
LAND_FRACTION_THRESHOLD = 0.5      # gridpoints at/above this are masked out of SST

# Written into ak/bk/PRESsfc/T/Q's netCDF attrs so the formula travels with the
# file -- see layer_pressures() below for the same formula in code.
LEVEL_PRESSURE_FORMULA = (
    "Hybrid sigma-pressure interface pressure (Pa), k=0..8, 0=TOA, 8=surface: "
    "p_int[k] = ak[k] + bk[k] * PRESsfc. Level pressure (Pa) for lev=0..7 "
    "(T/Q's lev axis, 0=TOA-most, matching ACE2's native level order): "
    "p_lev[k] = 0.5 * (p_int[k] + p_int[k+1]). ak is already in Pa, not hPa -- "
    "do not multiply by 1000."
)

# Native ACE2 outputs to copy straight into the derived-variable file, no
# interpolation/derivation. {output_name: source_name_in_predictions_nc}.
# Add more names here as needed -- anything from OUTPUT_VARIABLES.md's list
# works, as long as it's also listed in the inference config's
# data_writer.names so it actually got saved.
PASSTHROUGH_VARS = {
    "Z500": "h500",       # h500 already *is* 500hPa geopotential height
    "PRATEsfc": "PRATEsfc",
    "ULWRFtoa": "ULWRFtoa",  # native 2D output, no derivation needed
}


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


def interp_to_pressure(field_levels, p_mid, target_hpa):
    """Linear-in-log-p interpolation of a level-indexed field to a target pressure.

    field_levels: (8, ..., lat, lon) stacked level 0..7 (TOA -> surface)
    p_mid: (8, ..., lat, lon) matching midpoint pressures (Pa)
    target_hpa: scalar target pressure in hPa
    """
    target_pa = target_hpa * 100.0
    log_p = np.log(p_mid)
    log_target = np.log(target_pa)

    n_levels = field_levels.shape[0]
    out = np.full(field_levels.shape[1:], np.nan, dtype=field_levels.dtype)
    for i in range(n_levels - 1):
        lo, hi = log_p[i], log_p[i + 1]
        w = (log_target - lo) / (hi - lo)
        bracket = (log_target >= lo) & (log_target <= hi)
        interp = field_levels[i] + w * (field_levels[i + 1] - field_levels[i])
        out = np.where(bracket, interp, out)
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


def main(pred_path, forcing_dir, out_path):
    import glob
    ds = xr.open_dataset(pred_path)
    # ak/bk/HGTsfc are static (time-invariant), so any single forcing file covers them
    force = xr.open_dataset(sorted(glob.glob(f"{forcing_dir}/*.nc"))[0])

    ak = np.array([float(force[f"ak_{i}"].values) for i in range(9)])
    bk = np.array([float(force[f"bk_{i}"].values) for i in range(9)])
    hgtsfc = force["HGTsfc"].values  # (lat, lon), static
    land_fraction = force["land_fraction"].values  # (lat, lon), static

    presfc = ds["PRESsfc"].values  # (sample, time, lat, lon)
    h500 = ds["h500"].values  # (sample, time, lat, lon), native model output
    t_levels = np.stack([ds[f"air_temperature_{i}"].values for i in range(8)], axis=0)
    q_levels = np.stack([ds[f"specific_total_water_{i}"].values for i in range(8)], axis=0)
    u_levels = np.stack([ds[f"eastward_wind_{i}"].values for i in range(8)], axis=0)
    v_levels = np.stack([ds[f"northward_wind_{i}"].values for i in range(8)], axis=0)

    p_int, p_mid = layer_pressures(presfc, ak, bk)

    print("Deriving T400...")
    t400 = interp_to_pressure(t_levels, p_mid, 400)
    print("Deriving Q600...")
    q600 = interp_to_pressure(q_levels, p_mid, 600)
    print("Deriving U850, V850...")
    u850 = interp_to_pressure(u_levels, p_mid, 850)
    v850 = interp_to_pressure(v_levels, p_mid, 850)
    print("Deriving U500, V500...")
    u500 = interp_to_pressure(u_levels, p_mid, 500)
    v500 = interp_to_pressure(v_levels, p_mid, 500)
    print("Deriving U250, V250...")
    u250 = interp_to_pressure(u_levels, p_mid, 250)
    v250 = interp_to_pressure(v_levels, p_mid, 250)
    print("Deriving Z300 (hydrostatic integration anchored at h500)...")
    z300 = geopotential_height_at_pressure(t_levels, q_levels, p_int, h500, 300)
    print("Deriving PSL (Trenberth et al. 1993 reduction from the lowest level, 1-2-1 smoothed over land)...")
    psl = sea_level_pressure(presfc, t_levels[7], p_mid[7], hgtsfc)
    psl = smooth_121_over_land(psl, land_fraction)
    print("Deriving TPW (vertical integral of Q)...")
    tpw = total_precipitable_water(q_levels, p_int)
    print("Deriving SST (surface_temperature masked to ocean)...")
    if "surface_temperature" not in ds.data_vars:
        raise KeyError(
            "SST wants source 'surface_temperature', but it's not in the "
            "predictions file. Add 'surface_temperature' to data_writer.names "
            f"in the inference config and re-run. Available vars in this file: "
            f"{sorted(ds.data_vars)}"
        )
    sst = sea_surface_temperature(ds["surface_temperature"].values, land_fraction)

    print(f"Passing through: {list(PASSTHROUGH_VARS.keys())}...")
    passthrough = build_passthrough_vars(ds, PASSTHROUGH_VARS)

    # Full-column T and Q, plus PRESsfc and the hybrid coefficients, so anyone
    # with this output file can derive T/Q at a pressure not covered above
    # (p_level[k] = 0.5*(p_interface[k] + p_interface[k+1]), p_interface[k] =
    # ak[k] + bk[k]*PRESsfc -- see README.md). t_levels/q_levels are
    # stacked level-first (lev, sample, time, lat, lon) for the math above;
    # moveaxis puts lev in the time x lev x lat x lon order requested here.
    level_dims = ds["PRESsfc"].dims[:2] + ("lev",) + ds["PRESsfc"].dims[2:]
    t_out = np.moveaxis(t_levels, 0, 2)
    q_out = np.moveaxis(q_levels, 0, 2)

    derived = {
        "PSL": (ds["PRESsfc"].dims, psl),
        "Z300": (ds["PRESsfc"].dims, z300),
        "T400": (ds["PRESsfc"].dims, t400),
        "Q600": (ds["PRESsfc"].dims, q600),
        "U850": (ds["PRESsfc"].dims, u850),
        "V850": (ds["PRESsfc"].dims, v850),
        "U500": (ds["PRESsfc"].dims, u500),
        "V500": (ds["PRESsfc"].dims, v500),
        "U250": (ds["PRESsfc"].dims, u250),
        "V250": (ds["PRESsfc"].dims, v250),
        "SST": (ds["PRESsfc"].dims, sst),
        "TPW": (ds["PRESsfc"].dims, tpw),
        "PRESsfc": (ds["PRESsfc"].dims, presfc, {
            "units": "Pa", "long_name": "Surface pressure",
            "formula": LEVEL_PRESSURE_FORMULA,
        }),
        "T": (level_dims, t_out, {
            "units": "K", "long_name": "Air temperature on the 8 hybrid sigma-pressure levels",
            "formula": LEVEL_PRESSURE_FORMULA,
        }),
        "Q": (level_dims, q_out, {
            "units": "kg kg**-1", "long_name": "Specific total water on the 8 hybrid sigma-pressure levels",
            "formula": LEVEL_PRESSURE_FORMULA,
        }),
        "ak": (("lev_interface",), ak, {
            "units": "Pa", "long_name": "Hybrid sigma-pressure coefficient a (additive term)",
            "formula": LEVEL_PRESSURE_FORMULA,
        }),
        "bk": (("lev_interface",), bk, {
            "units": "1", "long_name": "Hybrid sigma-pressure coefficient b (multiplicative term)",
            "formula": LEVEL_PRESSURE_FORMULA,
        }),
    }

    out = xr.Dataset({**derived, **passthrough}, coords=ds.coords)
    out.to_netcdf(out_path)
    print(f"Wrote {out_path}")

    for name in list(derived.keys()) + list(passthrough.keys()):
        v = out[name].isel(time=0) if "time" in out[name].dims else out[name]
        print(f"  {name}: min={float(v.min()):.4g} mean={float(v.mean()):.4g} max={float(v.max()):.4g} nan={int(np.isnan(v.values).sum())}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
