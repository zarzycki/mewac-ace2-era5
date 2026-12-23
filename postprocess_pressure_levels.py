"""
Derive fixed-pressure-level variables (PSL, U/V at 850/500/250, Z300, T400,
Q600, SST, TPW) from an ACE2-ERA5 prediction file, using the raw hybrid
sigma-pressure level fields requested via pressure_level_vars_config.yaml (or
pressure_levels_<span>_config.yaml for multi-year runs).

Also passes through the full-column level fields (T, Q), PRESsfc, and the
hybrid coefficients (ak, bk) unchanged, so anyone with the output file can
derive T/Q at a pressure not in this script's fixed list themselves, via
layer_pressures() and interp_layer_means() in ace2_utils.py (see README.md).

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

The output file is written ready for concatenation and TempestExtremes (this
used to be a chain of NCO calls in the run scripts):
  - the length-1 "sample" dimension is dropped (one ensemble member per run)
  - "time" is replaced by valid_time as double "seconds since 1970-01-01"
    (proleptic_gregorian). fme writes time as lead-time offsets with no
    reference epoch (units="microseconds"), which tempestextremes rejects.
  - time is the record (unlimited) dimension, so years can be ncrcat'ed
  - init_time / valid_time are kept as plain variables, so no "coordinates"
    attributes are written

Usage:
    python3 postprocess_pressure_levels.py <predictions.nc> <forcing_dir> <output.nc>
"""
import glob
import sys
import numpy as np
import xarray as xr

# Derivation functions and constants (G, RD, LEVEL_PRESSURE_FORMULA, ...)
from ace2_utils import (
    LEVEL_PRESSURE_FORMULA,
    build_passthrough_vars,
    geopotential_height_at_pressure,
    interp_layer_means,
    layer_pressures,
    sea_level_pressure,
    sea_surface_temperature,
    smooth_121_over_land,
    total_precipitable_water,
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


# ====================================================================================
# Driver: everything below runs top to bottom when the script is called
# ====================================================================================

# Read arguments
if len(sys.argv) != 4:
    print("Usage: python3 postprocess_pressure_levels.py <predictions.nc> <forcing_dir> <output.nc>",
          file=sys.stderr)
    sys.exit(1)
pred_path = sys.argv[1]
forcing_dir = sys.argv[2]
out_path = sys.argv[3]

# ====================================================================================
# Load predictions and static fields
# ====================================================================================

# Times are left as raw integers (microseconds) so the CF time fix below is exact
ds = xr.open_dataset(pred_path, decode_times=False)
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

# ====================================================================================
# Derive fixed-pressure-level and column variables
# ====================================================================================

print("Deriving T400...")
t400 = interp_layer_means(t_levels, p_int, 400, use_t_clim=True)
print("Deriving Q600...")
q600 = interp_layer_means(q_levels, p_int, 600)
q600 = np.maximum(q600, 0.0)   # fit can dip just below zero in very dry air
print("Deriving U850, V850...")
u850 = interp_layer_means(u_levels, p_int, 850)
v850 = interp_layer_means(v_levels, p_int, 850)
print("Deriving U500, V500...")
u500 = interp_layer_means(u_levels, p_int, 500)
v500 = interp_layer_means(v_levels, p_int, 500)
print("Deriving U250, V250...")
u250 = interp_layer_means(u_levels, p_int, 250)
v250 = interp_layer_means(v_levels, p_int, 250)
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

# ====================================================================================
# Assemble and write the output file
# ====================================================================================

# Full-column T and Q, plus PRESsfc and the hybrid coefficients, so anyone
# with this output file can derive T/Q at a pressure not covered above
# (interp_layer_means, with p_interface[k] = ak[k] + bk[k]*PRESsfc -- see
# README.md). t_levels/q_levels are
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

# Drop the length-1 sample dimension (one ensemble member per run)
out = out.isel(sample=0)

# init_time / valid_time become plain variables, so xarray writes no
# "coordinates" attributes pointing at them
out = out.reset_coords(["init_time", "valid_time"])

# CF-compliant time: fme's "time" is a lead-time offset in microseconds with
# no epoch. Replace it with the absolute valid_time, microseconds -> seconds.
out["time"] = ("time", out["valid_time"].values / 1000000.0, {
    "units": "seconds since 1970-01-01",
    "calendar": "proleptic_gregorian",
})
out["time"].encoding["_FillValue"] = None   # coordinate variable: no fill value

# Write all gridded fields as floats. The derivations run in double (ak/bk are
# double), but coordinates and ak/bk are the only things that need to stay that way
for name in out.data_vars:
    if "lat" in out[name].dims:
        out[name] = out[name].astype("float32")

# time as the record dimension, so per-year files can be concatenated
out.to_netcdf(out_path, unlimited_dims=["time"])
print(f"Wrote {out_path}")

# Summary of each output variable at the first time step, for the log
for name in list(derived.keys()) + list(passthrough.keys()):
    v = out[name].isel(time=0) if "time" in out[name].dims else out[name]
    print(f"  {name}: min={float(v.min()):.4g} mean={float(v.mean()):.4g} max={float(v.max()):.4g} nan={int(np.isnan(v.values).sum())}")
