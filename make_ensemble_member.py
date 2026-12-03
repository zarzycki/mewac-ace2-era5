"""
Perturb an ACE2-ERA5 initial-conditions file into an ensemble member by
sprinkling white noise onto the level-resolved temperature and moisture
fields (air_temperature_N, specific_total_water_N; N = 0..7). Surface/2m
fields (surface_temperature, TMP2m, Q2m) are left untouched.

Noise is relative: at each pixel, perturbed = value + pct/100 * value * N(0,1).

Edits in place if -o/--output is omitted or equals the input; otherwise
writes the perturbed copy there and leaves the input untouched.

Usage:
    python3 make_ensemble_member.py <input.nc> [-o output.nc] [--pct 1.0] [--seed N]
"""
import argparse
import numpy as np
import xarray as xr

N_LEVELS = 8

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="input .nc file")
    parser.add_argument("-o", "--output", default=None, help="output .nc file (default: edit input in place)")
    parser.add_argument("--pct", type=float, default=1.0, help="perturbation size as %% of local value (default: 1.0)")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed, for reproducible ensemble members")
    args = parser.parse_args()
    out_path = args.output or args.input

    rng = np.random.default_rng(args.seed)
    ds = xr.open_dataset(args.input).load()

    for prefix in ("air_temperature", "specific_total_water"):
        for level in range(N_LEVELS):
            name = f"{prefix}_{level}"
            field = ds[name]
            noise = rng.standard_normal(field.shape).astype(field.dtype)
            ds[name] = field + (args.pct / 100.0) * field * noise

    ds.close()
    ds.to_netcdf(out_path)
