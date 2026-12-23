# mewac-ace2-era5

## Layout

| Path | What it is |
|---|---|
| `smoke_test_config.yaml` | 4-step (1 day) inference config, for checking an install |
| `year_2020_config.yaml` | 1460-step (1 year) free run from `ic_2020.nc` |
| `pressure_level_vars_config.yaml` | single-year config that saves the raw ingredients for `postprocess_pressure_levels.py` (used by `run-ace2-single-year.sh`) |
| `pressure_level_segment_template_config.yaml` | per-year template used by `run-ace2-multi-year.sh` |
| `pressure_levels_1979_2022_config.yaml` | single-call 1979-2022 config; superseded by the segmented multi-year script, kept for reference |
| `postprocess_pressure_levels.py` | derives `PSL`, `U850`, `V850`, `Z300`, `T400`, `TPW`, etc. from a predictions file |
| `ace2_utils.py` | the derivation functions and constants `postprocess_pressure_levels.py` uses (importable) |
| `resolve_config.py` | writes a throwaway copy of a config template with `ACE2_DATA` paths and per-run `key=value` overrides filled in (used by both run scripts) |
| `make_ensemble_member.py` | perturbs an IC file into an ensemble member |
| `run-ace2-single-year.sh` | one ensemble member, one year (2020): perturb IC -> infer -> postprocess -> track |
| `run-ace2-multi-year.sh` | one ensemble member, 1980-2022, a year at a time, archived to `EXTERNAL_DIR` |
| `batch.sh` | loops `run-ace2-multi-year.sh` over a range of ensemble member IDs, one after another |
| `batch-pm-gpu.sh` | SLURM job for Perlmutter GPU: several members at once, one per GPU |
| `machines/<machine>.sh` | per-machine paths and settings (`mac-studio`, `pm-gpu`), selected with `ACE2_MACHINE` |
| `README-mac.md`, `README-pm-gpu.md` | per-machine notes |
| `tempest.sh` | TempestExtremes `DetectNodes` + `StitchNodes` TC tracking |
| `download_forcing_1980_2022.sh` | resumable download of the 1980-2022 forcing files |
| `diagnostics_logger.sh` | per-run resource/GPU logger (platform-specific, see the system README) |
| `analysis/` | track filtering and plotting scripts |
| `OUTPUT_VARIABLES.md` | the full list of 50 variables the checkpoint can output |

## Setup

Everything should be in [`environment.yml`](environment.yml), pinned to versions known to work:

```bash
mamba env create -f environment.yml      # or: conda env create -f environment.yml
conda activate ace2
```

After editing `environment.yml`, update an existing env with
`mamba env update -n ace2 -f environment.yml --prune`.

Verify:

```bash
python3 -c "
import torch, fme
print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
print('mps available:', torch.backends.mps.is_available())
"
```

Check the system README for platform-specific install workarounds and
environment variables. The Mac, for example, needs `KMP_DUPLICATE_LIB_OK=TRUE`
and `FME_USE_MPS=1`.

## Download pretrained weights and data

Source: [huggingface.co/allenai/ACE2-ERA5](https://huggingface.co/allenai/ACE2-ERA5)
(109 files: a checkpoint, per-year forcing files 1940-2022, initial-condition
files, normalization stats, and training/validation data). For inference you
only need the checkpoint, an initial-condition file, and forcing files that
cover the run.

Plain `curl` works (no `git-lfs`/`huggingface-cli` needed; HF resolves LFS
pointers over HTTPS):

```bash
cd "$ACE2_DATA"   # starter-data directory, see machines/<machine>.sh
mkdir -p checkpoint initial_conditions forcing_data
HF=https://huggingface.co/allenai/ACE2-ERA5/resolve/main

curl -L -o checkpoint/ace2_era5_ckpt.tar       "$HF/ace2_era5_ckpt.tar"
curl -L -o initial_conditions/ic_2020.nc       "$HF/initial_conditions/ic_2020.nc"
curl -L -o initial_conditions/ic_1979.nc       "$HF/initial_conditions/ic_1979.nc"
curl -L -o forcing_data/forcing_2020.nc        "$HF/forcing_data/forcing_2020.nc"
```

For multi-year runs, `download_forcing_1980_2022.sh` fetches every
`forcing_<year>.nc` from 1980 to 2022 (~22.6 GB for 41 files). It resumes
partial downloads and skips files that already match the remote size. It
writes to `${ACE2_DATA}/forcing_data` (from `machines/<machine>.sh`).

On Perlmutter, skip all downloads: the checkpoint, every
`forcing_<year>.nc` (1979-2022), `ic_1979.nc` and `ic_2020.nc` are already in
the shared directory `/global/cfs/cdirs/m2637/ace2_forcing/ace2-era5/data` (see
[`README-pm-gpu.md`](README-pm-gpu.md)).

Available ICs: `ic_1940`, `ic_1950`, `ic_1979`, `ic_2001`, `ic_2020`. Each
holds 12 monthly timesteps (one per month of that year), not a single
snapshot.

## Running inference

### Config

Configs follow the `inference_config.yaml` template shipped in the HF repo.
The run scripts fill in paths from `machines/<machine>.sh` (see "Porting to
a new system"). To run a config by hand, note that
`fme` needs absolute paths, so **every `*_config.yaml` in this repo must be
edited to point at your checkout**. For example,
`smoke_test_config.yaml`:

```yaml
experiment_dir: /path/to/ace2-era5/output/smoke_test
n_forward_steps: 4
forward_steps_in_memory: 4
checkpoint_path: /path/to/ace2-era5/checkpoint/ace2_era5_ckpt.tar
logging:
  log_to_screen: true
  log_to_wandb: false
  log_to_file: true
  project: ace
initial_condition:
  path: /path/to/ace2-era5/data/initial_conditions/ic_2020.nc
  start_indices:
    times:
      - "2020-01-01T00:00:00"
forcing_loader:
  dataset:
    data_path: /path/to/ace2-era5/data/forcing_data
  num_data_workers: 4
data_writer:
  save_prediction_files: true
  save_monthly_files: false
  names: ["TMP2m", "VGRD10m", "PRATEsfc"]
```

The model timestep is 6h, so 4 steps = 1 forecast day and 1460 steps ~ 1
year.

### Validate and run

```bash
python3 -m fme.ace.validate_config smoke_test_config.yaml --config_type inference
python3 -m fme.ace.inference smoke_test_config.yaml
```

Prefix both with whatever environment variables your system README calls
for.

### Output files

`experiment_dir` ends up containing:

| File | What it is |
|---|---|
| `autoregressive_predictions.nc` | **the result**: the `data_writer.names` variables at every step, dims `(sample=1, time, lat=180, lon=360)` |
| `restart.nc` | full prognostic state at the final step; use it as the IC of a continuation run |
| `initial_condition.nc` | the state the run started from |
| `autoregressive_target.nc` | verification/target alignment (mostly empty: no ERA5 truth loaded, just forcing) |
| `time_mean_diagnostics.nc` | time-averaged maps |
| `annual_diagnostics.nc` | annual-aggregated diagnostics |
| `mean_diagnostics.nc` | global-mean time series |
| `power_spectrum_diagnostics.nc` | spectral diagnostics |
| `config.yaml`, `inference_out.log` | run provenance |

Open with `xr.open_dataset(...)` and `.isel(time=t)` for a given step.

### Scaling up

`year_2020_config.yaml` is the smoke-test config with
`n_forward_steps: 1460` (Jan 1 2020 00Z -> Dec 30 2020 18Z, leaving a 4-step
buffer inside the 1464-step 2020 forcing file) and
`forward_steps_in_memory: 50`. `forward_steps_in_memory` controls log
granularity and how much RAM is held between flushes. It does not limit the
total run length. Runs longer than a year need forcing files covering the
whole span.

A full free-running year from `ic_2020.nc` is physically stable:

- No NaN or Inf in `TMP2m` across all 1460 steps.
- Global-mean 2m temperature 277.69 K (day 0) -> 278.32 K (day 365), i.e.
  **+0.62 K drift** over a year with no data assimilation. This matches
  ACE2's published long-horizon stability.
- The seasonal cycle looks right: the coldest global minimum (~200 K) falls
  around days 182-250 (Southern Hemisphere winter).

## Controlling what the model outputs

`data_writer.names` is a subset filter over a fixed, checkpoint-defined list
of **50 variables** (the checkpoint's `out_names`). The full flat list, a
paste-ready YAML block, and the 6 forcing variables that are inputs only
(never requestable) are in [`OUTPUT_VARIABLES.md`](OUTPUT_VARIABLES.md).
Grouped summary:

**Near-surface:** `TMP2m`, `Q2m`, `UGRD10m`, `VGRD10m`, `PRESsfc`,
`surface_temperature`

**8 vertical hybrid sigma-pressure levels each** (`_0`..`_7`; **index 0 is
TOA-most, index 7 is nearest the surface**, confirmed from the checkpoint's
`ak`/`bk` coefficients): `air_temperature_N`, `specific_total_water_N`,
`eastward_wind_N`, `northward_wind_N`

**Fluxes:** `PRATEsfc` (precip), `LHTFLsfc`, `SHTFLsfc` (latent/sensible
heat), `ULWRFsfc`/`ULWRFtoa`/`DLWRFsfc`/`DSWRFsfc`/`USWRFsfc`/`USWRFtoa`
(long/shortwave radiation, surface & TOA),
`tendency_of_total_water_path_due_to_advection`

**Pressure-level diagnostics computed natively:** `TMP850`, `h500`

Leave `names` unset (`None`) to save all 50. That is the hard ceiling: getting
a variable outside this list requires retraining.

Other `data_writer` controls:

| Field | Default | What it does |
|---|---|---|
| `save_prediction_files` | `true` | `false` skips `autoregressive_predictions.nc` and keeps only aggregated diagnostics |
| `save_monthly_files` | `true` | one file per month vs. one for the whole run (`false` in every config here) |
| `time_coarsen` | off | block-average in time before writing, e.g. `{coarsen_factor: 4, method: block_mean}` turns 6-hourly into daily means (~4x smaller) |

### Hybrid sigma-pressure vertical levels

Pressure at each level varies by gridpoint and timestep as
`p = ak + bk * PRESsfc(x, y, t)`. `ak`/`bk` are 9 static interface
coefficients, stored in the checkpoint (`ckpt['stepper']['config']`) and also
as `ak_0..ak_8`/`bk_0..bk_8` in every `forcing_*.nc` file:

| Interface *k* | `ak` (Pa) | `bk` | Interface pressure (hPa)* |
|---|---|---|---|
| 0 (TOA) | 0 | 0 | 0.0 |
| 1 | 5119.9 | 0 | 51.2 |
| 2 | 13881.3 | 0.00538 | 144.0 |
| 3 | 19343.5 | 0.05973 | 251.2 |
| 4 | 20087.1 | 0.20349 | 397.5 |
| 5 | 15596.7 | 0.43839 | 579.7 |
| 6 | 8880.5 | 0.68064 | 746.7 |
| 7 | 3057.3 | 0.87393 | 875.2 |
| 8 (surface) | 0 | 1.0 | 966.5 |

\* Interface pressure is just an example column!!

Layer midpoints at that same reference pressure (`air_temperature_N` etc. are
means over the whole layer, not values at the midpoint):

| Level index | Midpoint pressure (hPa)* | Roughly |
|---|---|---|
| 0 | 25.6 | lower stratosphere |
| 1 | 97.6 | tropopause region |
| 2 | 197.6 | upper troposphere |
| 3 | 324.4 | near 300 hPa |
| 4 | 488.6 | near 500 hPa |
| 5 | 663.2 | mid-troposphere |
| 6 | 810.9 | closest native level to 850 hPa |
| 7 | 920.9 | near-surface |

\* Midpoint pressure is just an example column!!

## Pressure-level variables for TempestExtremes

CyMeP-style TC tracking wants `PSL`, `U850`, `V850`, `Z300`, `Z500`, `T400`,
`PRATEsfc`. ACE2-ERA5 outputs none of these by name except `PRATEsfc`:

| Wanted | Status | How |
|---|---|---|
| `PRATEsfc` | direct | native output |
| `Z500` | direct (renamed) | native `h500` *is* 500 hPa geopotential height |
| `T400`, `U850`, `V850` | derived | smooth profile fit to the 8 layer means, evaluated at the target pressure |
| `Z300` | derived | hypsometric integration from `h500` up to 300 hPa |
| `PSL` | derived | surface pressure reduced to sea level (Trenberth et al. 1993), smoothed over land |

The derivation needs per-gridpoint layer pressures (from `ak`/`bk` and
`PRESsfc`) and surface elevation `HGTsfc`. Both static fields are read from
the forcing files.

**`pressure_level_vars_config.yaml`** (and the segment template) requests the
raw ingredients via `data_writer.names`: `PRESsfc`, `surface_temperature`, all
8 levels of `air_temperature`, `specific_total_water`, `eastward_wind`,
`northward_wind`, plus `h500`, `TMP2m`, `ULWRFtoa`, and `PRATEsfc`.

**`postprocess_pressure_levels.py`** runs after inference:

```bash
python3 postprocess_pressure_levels.py <predictions.nc> <forcing_data_dir> <output.nc>
```

The module docstring has the current variable list. Native variables can
be copied straight through with no derivation code via `PASSTHROUGH_VARS`.
Implementation notes:

- `T400`/`Q600`/`U`/`V` (`interp_layer_means`): ACE2's level fields are
  mass-weighted layer means, not midpoint values, so a smooth profile that
  preserves each layer mean is fit and read at the target pressure. For `T400`
  the fit is done in `p^(R*lapse/g)`, where temperature is a straight line if the
  lapse rate is constant (0.0065 K/m, as for `PSL`). Points are NaN only where
  the target is below ground. Output made before this change used
  log-pressure linear interpolation between midpoints; don't mix the two in one
  analysis or set of TC tracks.
  Layer-mean reference: `_vertical_coarsen` in ai2cm/ace's
  [ERA5 pipeline](https://github.com/ai2cm/ace/blob/main/scripts/era5/pipeline/xr-beam-pipeline.py)
  (pressure-weighted mean of ERA5's 137 model levels; its layer boundaries match
  our `ak`/`bk`). See also Section 4.2 of the
  [ACE2 paper](https://arxiv.org/html/2411.11268v1).
- `Z300`: anchored at `h500` and integrated only over 500 -> 300 hPa. An
  earlier version integrated upward from `Z=HGTsfc` at the surface, which
  baked terrain grid noise into the result (over land, `Z300` grid-scale
  roughness was ~10x its ocean value and correlated 0.6 with terrain
  roughness). The `h500` anchor is only valid for targets <= 500 hPa.
- `PSL` (`sea_level_pressure`): Trenberth et al. (1993) reduction, as in CESM's
  `cpslec`. Surface temperature is extrapolated from the lowest model level (not
  `TMP2m`) at 0.0065 K/m, with limits for very warm and very cold columns. One
  1-2-1 smoothing pass is then applied over land only.
- `TPW`: total precipitable water, `(1/g) * sum_k q_k * dp_k` over the 8
  levels, in kg/m^2 (= mm).

Sanity check from a 4-step smoke test (original 5-variable version; the
`Z300` numbers are stale since the `h500`-anchored fix):

| Var | min | mean | max | notes |
|---|---|---|---|---|
| `PSL` | 942.9 hPa | 1008.7 hPa | 1091.1 hPa | mean matches climatology; the 1091 hPa max is at `HGTsfc~2748m`, the known high-terrain reduction artifact |
| `U850` | -29.6 m/s | 2.2 m/s | 31.8 m/s | plausible |
| `V850` | -35.3 m/s | -0.1 m/s | 38.0 m/s | plausible |
| `Z500` (=`h500`) | 4657 m | 5496 m | 5958 m | climatological range |
| `T400` | 217.5 K | 241.9 K | 260.6 K | climatological range |
| `PRATEsfc` | 0 | 2.6e-5 kg/m^2/s | 2.1e-3 kg/m^2/s | small-magnitude SI unit, not all-zero |

## Running a multi-decade span (e.g. 1980-2022)

`forcing_loader.dataset.data_path` is a plain directory. At load time `fme`
globs `*.nc`, sorts the filenames, and concatenates their time coordinates
into one timeline. That timeline must be uniformly 6-hourly end to end: any
gap raises `ValueError: Time coordinate does not have a uniform timestep`
and fails the whole run. The lookup isn't filename- or calendar-aware.

- Put every `forcing_<year>.nc` for the span in one directory
  (`download_forcing_1980_2022.sh`). Extra years outside the range are
  harmless.
- There is no `ic_1980.nc`. `ic_1979.nc` holds 12 monthly timesteps, so
  start from `1979-12-01T00:00:00` and treat December 1979 as spin-up (124
  steps to `1980-01-01T00:00:00`).
- Forcing ends with 2022, so a run can't step into 2023.
- 1980-01-01 -> 2020-12-31 is 59,904 steps. 1979-12-01 -> 2022-12-30T18 is
  62,943 steps.

A single `fme` call over decades produces one enormous
`autoregressive_predictions.nc` (~600 GB for the pressure-level variable
set), and `postprocess_pressure_levels.py` loads whole arrays. Use
`run-ace2-multi-year.sh` instead, which runs one calendar year per call.

## Initial-condition file requirements (for building your own)

Reverse-engineered from `ic_2020.nc`:

- **Grid: 180 x 360, with Gaussian latitudes, not uniform 1 deg.** Longitude
  has 360 points, uniform 1 deg (`0.5` -> `359.5`). Latitude has 180 points on
  an N90 regular Gaussian grid (ERA5's native GRIB grid), so spacing narrows
  toward the poles. Regrid to exactly these latitudes. Dim order:
  `(time, latitude, longitude)`.
- **`time`**: CF-decodable, e.g. `units: "hours since 1940-01-01T12:00:00"`,
  `calendar: "proleptic_gregorian"`. `start_indices.times` is matched by
  **exact** string->cftime lookup (`CFTimeIndex.get_loc`) with no
  nearest-neighbor fallback. One correctly encoded timestamp is enough.
- **38 required variables, `float32`, no NaNs:**

  | Var | Units |
  |---|---|
  | `PRESsfc` | Pa |
  | `surface_temperature` | K |
  | `TMP2m` | K |
  | `Q2m` | kg/kg |
  | `UGRD10m`, `VGRD10m` | m/s |
  | `air_temperature_0`..`_7` | K |
  | `specific_total_water_0`..`_7` | kg/kg |
  | `eastward_wind_0`..`_7` | m/s |
  | `northward_wind_0`..`_7` | m/s |

  Level 0 = TOA-most, 7 = near-surface. `specific_total_water` includes
  condensate, not vapor-only `q`.
- **Not needed in the IC:** the 6 forcing variables (`DSWRFtoa`, `HGTsfc`,
  `global_mean_co2`, `land_fraction`, `ocean_fraction`, `sea_ice_fraction`).
  They come from the forcing dataset every step.
- No required global attributes.

### Mapping a pressure-level dataset onto the 8 model levels

```
p_interface[k](x,y) = ak[k] + bk[k] * PRESsfc(x,y)                 # k = 0..8
X_layer[k](x,y)     = integral of X dp from p_interface[k] to p_interface[k+1]
                      / (p_interface[k+1] - p_interface[k])        # k = 0..7
```

Each model level is a mass-weighted mean over a layer, not a value at one
pressure. The layer bounds move with local surface pressure, most of all over
high terrain. Procedure:

1. Get `ak`/`bk` from the checkpoint or any `forcing_*.nc`.
2. Have (or derive) `PRESsfc(x,y)` on your source grid.
3. Compute `p_interface[k](x,y)` per gridpoint.
4. Average each variable over each layer, weighted by pressure thickness. Do
   not interpolate to the layer midpoint. `interp_layer_means` in
   `ace2_utils.py` goes the other way (layer means to a pressure level).
5. Regrid horizontally to the Gaussian 180x360 grid if needed.

## Ensemble runs and run scripts

### Ensemble members: `make_ensemble_member.py`

```bash
python3 make_ensemble_member.py <input.nc> [-o output.nc] [--pct 1.0] [--seed N]
```

Adds relative white noise (`value + pct/100 * value * N(0,1)`) to
`air_temperature_N` and `specific_total_water_N` on all 8 levels. Surface and
2m fields are left alone. The run scripts seed it with `date +%s` and record
the seed.

### `run-ace2-single-year.sh <ID>`

One member, 2020, using `pressure_level_vars_config.yaml` (resolved by
`resolve_config.py` into a throwaway copy with the member's `experiment_dir`
and IC path; the committed file is never modified):

1. perturb `ic_2020.nc` -> `ic_2020_v<ID>.nc`
2. run inference
3. `postprocess_pressure_levels.py`, which also drops the `sample` dim and
   rebuilds `time` as CF-compliant absolute time from `valid_time`; then
   drop January as spin-up
4. `tempest.sh <ID>` -> `${ACE2_OUTPUT}/saved_tracks/trajectories.txt.<ID>.ACE2`
5. save a compressed `PSL,U850,V850,Z500,PRATEsfc` subset to
   `${ACE2_OUTPUT}/saved_output/output_<ID>.nc`
6. delete the perturbed IC and the raw experiment directory

### `run-ace2-multi-year.sh <ID>` (and `batch.sh`)

One member, `START_YEAR`-`END_YEAR` (default 1980-2022). The header comment
in the script documents it fully. In outline:

- **Phase 1:** perturb `ic_1979.nc` -> `ic_1979_v<ID>.nc`, then spin up for
  124 steps from 1979-12-01 to get `restart.nc` at 1980-01-01.
- **Phase 2:** one `fme.ace.inference` call per calendar year, built from
  `pressure_level_segment_template_config.yaml` into a throwaway config.
  Each year runs 1464 steps (leap year) or 1460 and is chained from the
  previous year's `restart.nc`. Each year is postprocessed,
  rsync'd to `EXTERNAL_DIR/run_<ID>/output/output_<year>.nc`, size-verified,
  and the raw ~14 GB file deleted before the next year starts.
- **Then:** `tempest.sh` over the archived per-year files, and archive the
  tracks, IC, seed, and logs under `EXTERNAL_DIR/run_<ID>/`.
- **Resumable:** years with an existing `restart.nc` or flushed output are
  skipped.

`batch.sh` loops this over a range of member IDs, one after another.
`batch-pm-gpu.sh` is the Perlmutter SLURM job that runs several members at
once, one per GPU (see `README-pm-gpu.md`).

## Tropical cyclone tracking: `tempest.sh <ID>`

Runs TempestExtremes over every `*output*.nc` in `PATHTOFILES` (override
with the `PATHTOFILES_OVERRIDE` env var), using a forcing file as the static
topography (`HGTsfc`) source:

- **DetectNodes:** `PSL` minima with a closed contour (+200 Pa within 5.5 deg),
  a warm core on `T400` (-0.4 K within 6.5 deg, max offset 1 deg), merge distance
  6 deg. Outputs `PSL` min, max `|U850,V850|` within 2 deg, and `HGTsfc`.
- **StitchNodes:** range 8 deg, min length 10, max gap 3, requiring >= 10 steps
  of wind >= 10 m/s, |lat| <= 50 deg, and `HGTsfc` <= 15.

It runs in `${ACE2_OUTPUT}/tempest/`, not the repo: the output is
`trajectories.txt.<ID>.ACE2` there, and wall time is appended to
`timing.txt` there. Tracker thresholds are the `DCU_*`/`SN_*`
variables at the top of the script.

## Analysis and plotting (`analysis/`)

| Script | Purpose |
|---|---|
| `getTrajectories.py` | read/write TempestExtremes trajectory files; a `start_<ID>` header suffix is carried through as column 0 |
| `traj/rename_start.sh` | tag each `start` header in `trajectories.*` with the file's member ID, so tracks from many members can be concatenated into one `all_traj` and still traced back |
| `filter-tempest.py` | keep only storms passing within a great-circle distance of a target point (default Philadelphia), optionally filtered by intensity and approach bearing (`traj/all_traj` -> `traj/all_traj_subset`) |
| `plot_traj.py` | lat-lon track map colored by Saffir-Simpson intensity (Python port of `plot_traj.ncl`) |
| `plot_storm_fields.py` | per-fix frames for one storm: accumulated precip, 850 hPa wind, Z500, and the track so far, reading `saved_output/output_<ID>.nc` |
| `mask_tc.py` | basin mask by lat/lon |
| `plot_utils.py` | shared colormaps and track smoothing |

Inputs and outputs are set by variables at the top of each script.

## Porting to a new system

Supported machines each have a settings file in `machines/` and a
`README-<machine>.md`:

| `ACE2_MACHINE` | Machine | Notes |
|---|---|---|
| `mac-studio` | Mac Studio, Apple Silicon (MPS) | [`README-mac.md`](README-mac.md) |
| `pm-gpu` | NERSC Perlmutter GPU (A100) | [`README-pm-gpu.md`](README-pm-gpu.md) |

The run scripts, `tempest.sh` and `download_forcing_1980_2022.sh` source
`machines/${ACE2_MACHINE}.sh` and stop if `ACE2_MACHINE` is unset. Run them
from the repo root, e.g.
`ACE2_MACHINE=pm-gpu bash run-ace2-multi-year.sh 80001`.

To add a machine, copy one of the files in `machines/` and set:

- `ACE2_DATA`: starter data, only read: `checkpoint/`, `forcing_data/` and
  `initial_conditions/`. Can be shared between users.
- `ACE2_OUTPUT`: scratch for everything a run writes: `output/` (raw
  experiment dirs and restarts), `logs/`, `tempest/` (tracker work files and
  trajectories), `saved_tracks/` and `saved_output/`
  (`run-ace2-single-year.sh`). Perturbed member ICs go to
  `EXTERNAL_DIR/run_<ID>/ic/` (`run-ace2-multi-year.sh`) or
  `${ACE2_OUTPUT}/output/` (`run-ace2-single-year.sh`).
  The run scripts write these paths into the fme configs they generate, so
  the repo itself only holds code and configs.
- `EXTERNAL_MOUNT` / `EXTERNAL_DIR`: where `run-ace2-multi-year.sh` archives
  each member. Leave `EXTERNAL_MOUNT` empty if there is no drive to check.
- `TEMPESTEXTREMESDIR`: directory whose `bin/` holds `DetectNodes` and
  `StitchNodes`.
- `FME_ENV`: environment variables for `fme.ace.inference`
  (`KMP_DUPLICATE_LIB_OK=TRUE FME_USE_MPS=1` on Mac/MPS, empty on CUDA).
- `USE_DIAGNOSTICS_LOGGER`: `1` only on macOS (`diagnostics_logger.sh` uses
  `macmon` and `ps -M`).
- `POSTPROCESS_LOCK`: a node-local lock file held (with `flock`) for the
  whole postprocess step of each year, so members sharing a node's
  memory take turns. Empty = no lock. A lock needs `flock`, which is not
  built into macOS (Homebrew has it).
- `ace2_activate`: a function that activates the conda env.

Machine-specific values that are still hardcoded outside `machines/`:

- **Absolute paths** in the standalone configs (`smoke_test_config.yaml`,
  `year_2020_config.yaml`, `pressure_levels_1979_2022_config.yaml`) are the
  Mac's; edit them or pass `--override` to `fme`.
