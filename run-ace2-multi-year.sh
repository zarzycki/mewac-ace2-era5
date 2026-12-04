#!/bin/bash
set -e

# Multi-decade ACE2-ERA5 run, flexible start/end year, one calendar year of
# fme inference at a time, flushed to an external drive immediately so local
# disk never holds more than one year's raw output. Tracking (tempest.sh)
# runs once, at the end, over the full externally-archived timeline.
#
# To change the span, edit START_YEAR/END_YEAR below - e.g. 1980/1982 for a
# 3-year run or 1980/2022 for 43 years. Both need forcing_<year>.nc for every
# year in range (checked up front) - see README.md to download
# more. START_YEAR is anchored at 1980 by the spin-up IC (ic_1979.nc); moving
# it earlier/later needs a different IC file and SPINUP_STEPS (see README.md
# for which ICs exist).
#
#   Phase 1: December-1979 spin-up from ic_1979_v<ITERATION>.nc (a perturbed
#            ensemble member of ic_1979.nc) -> restart.nc @ 1980-01-01.
#   Phase 2: one `fme.ace.inference` call per calendar year, START_YEAR to
#            END_YEAR inclusive, each with n_forward_steps set to that year's
#            actual length (1464 steps if it's a leap year, 1460 otherwise) -
#            so the run lands exactly on real calendar-year boundaries for
#            any span, not just ones that happen to be a multiple of 4 years.
#            Each year's initial_condition is the previous year's restart.nc
#            (the spin-up's restart.nc for the first year). As soon as a
#            year's autoregressive_predictions.nc exists, it's postprocessed
#            locally, rsync'd to EXTERNAL_DIR, verified, and the local raw +
#            local postprocessed copy are deleted before the next year starts.
#            One year's raw file is ~14 GB, so there's no disk-budget math
#            needed here the way a bigger batch would require.
#
#            restart.nc is NOT deleted - it's tiny (one timestep, ~10s of MB)
#            and is how this script knows a year is already done (skip
#            re-running fme for it) versus how the next year gets its
#            initial condition. Deleting it would lose the chain.
#
#   Then:    concatenate the externally-archived per-year files into one
#            output.nc (also on the external drive), track with tempest.sh
#            (pointed at the external directory), archive the final output +
#            trajectories externally too.
#
# Resumable: a re-run skips a year whose restart.nc already exists, or whose
# postprocessed file is already flushed to the external drive.
#
# Usage: ACE2_MACHINE=<machine> run-ace2-multi-year.sh <ITERATION>
#   (e.g. 80001; batch.sh / batch-pm-gpu.sh loop over these). Run from the
#   repo root. Paths and machine quirks come from machines/<machine>.sh.
#
# Everything a run archives lives under one folder per ITERATION:
#
#   ${EXTERNAL_DIR}/run_<ITERATION>/
#     output/   output_<year>.nc, one per year (tempest.sh reads these)
#     ic/       ic_1979_v<ITERATION>.nc + seed.txt (the ensemble member)
#     tracks/   trajectories.txt.<ITERATION>.*
#     logs/     diagnostics/segment_XXXX/ (diagnostics_logger.sh) and
#               fme/{spinup,segment_XXXX}/*.log (fme's own logs)
#
# While running, diagnostics are written locally to logs/run_<ITERATION>/
# and moved to the external drive at the end.

# Read iteration
if [[ -z "${1:-}" ]]; then
  echo "Usage: $0 <ITERATION>" >&2
  exit 1
fi
ITERATION="$1"

# Hardcoded things that could get eventually moved to namelists?
CONFIG=pressure_level_segment_template_config.yaml
START_YEAR=1980
END_YEAR=2022
SPINUP_STEPS=124       # 1979-12-01T00:00:00 -> 1980-01-01T00:00:00 (31 days of December)

# Machine-specific paths and settings (ACE2_ROOT, EXTERNAL_DIR, FME_ENV, ...).
if [[ -z "${ACE2_MACHINE:-}" ]]; then
  echo "ERROR: Set ACE2_MACHINE to a machine name, e.g. pm-gpu" >&2
  exit 1
fi

# Construct the path to the machine configuration file
SCRIPT_DIR="$(dirname "$0")"
MACHINE_CONFIG="${SCRIPT_DIR}/machines/${ACE2_MACHINE}.sh"

# Load the machine configuration
source "$MACHINE_CONFIG"
if [ -n "$EXTERNAL_MOUNT" ] && [ ! -d "$EXTERNAL_MOUNT" ]; then
  echo "ERROR: external drive not mounted at $EXTERNAL_MOUNT" >&2
  exit 1
fi

# Comes from machine file
ace2_activate

# fme makes summary plots; with an X-forwarded DISPLAY (e.g. inherited by a
# batch job from the login node) matplotlib picks an X backend and hangs.
export MPLBACKEND=Agg

# Build directories
EXPERIMENT_DIR="${ACE2_ROOT}/output/pressure_level_${ITERATION}"
SPINUP_DIR="${EXPERIMENT_DIR}/spinup"
EXTERNAL_RUN_DIR="${EXTERNAL_DIR}/run_${ITERATION}"
EXTERNAL_OUTPUT_DIR="${EXTERNAL_RUN_DIR}/output"
EXTERNAL_IC_DIR="${EXTERNAL_RUN_DIR}/ic"
EXTERNAL_TRACKS_DIR="${EXTERNAL_RUN_DIR}/tracks"
EXTERNAL_LOG_DIR="${EXTERNAL_RUN_DIR}/logs"
LOCAL_LOG_DIR="logs/run_${ITERATION}"
mkdir -p "$EXTERNAL_OUTPUT_DIR" "$EXTERNAL_IC_DIR" "$EXTERNAL_TRACKS_DIR" \
  "${EXTERNAL_LOG_DIR}/diagnostics" "${EXTERNAL_LOG_DIR}/fme"

# Check and make sure we can write to the output directory
if ! { touch "${EXTERNAL_RUN_DIR}/.write_test" && rm -f "${EXTERNAL_RUN_DIR}/.write_test"; }; then
  echo "ERROR: cannot write to ${EXTERNAL_RUN_DIR} (drive mounted read-only?)" >&2
  exit 1
fi

# --- Make sure forcing data covers the whole requested span before starting ---
FORCING_DIR="${ACE2_ROOT}/data/forcing_data"
missing_forcing=""
for year in $(seq "$START_YEAR" "$END_YEAR"); do
  [ -f "${FORCING_DIR}/forcing_${year}.nc" ] || missing_forcing="${missing_forcing} ${year}"
done
if [ -n "$missing_forcing" ]; then
  echo "ERROR: missing forcing_<year>.nc for:${missing_forcing}" >&2
  exit 1
fi

# --- Make an ensemble member: perturbed copy of ic_1979.nc for the spin-up ---
# Only generated once per ITERATION, so a resumed run keeps the same member.
IC_DIR="${ACE2_ROOT}/data/initial_conditions"
IC_PATH="${IC_DIR}/ic_1979_v${ITERATION}.nc"

if [ -f "$IC_PATH" ]; then
  echo "=== Ensemble member IC already exists: ${IC_PATH} ==="
else
  # + checksum of the member ID: members launched in the same second
  # (batch-pm-gpu.sh) must not get the same seed, or they are identical
  # ensemble members. cksum works for any ID string, numeric or not.
  SEED=$(( $(date +%s) + $(printf '%s' "$ITERATION" | cksum | cut -d' ' -f1) ))
  echo "=== Making ensemble member IC ${IC_PATH} (seed ${SEED}) ==="
  python3 make_ensemble_member.py "${IC_DIR}/ic_1979.nc" --output "$IC_PATH" --seed "$SEED"
  printf "source: ic_1979.nc\nseed: %s\n" "$SEED" > "${EXTERNAL_IC_DIR}/seed.txt"
fi
# Archive the member's IC so an interrupted first run still gets it copied.
rsync -a "$IC_PATH" "${EXTERNAL_IC_DIR}/"

# --- Throwaway spin-up config (never mutate the committed CONFIG file) ---
RESOLVED_CONFIG_DIR=$(mktemp -d)
trap 'rm -rf "$RESOLVED_CONFIG_DIR"' EXIT
SPINUP_CONFIG="${RESOLVED_CONFIG_DIR}/spinup.yaml"

python3 - "$CONFIG" "$SPINUP_CONFIG" "$SPINUP_DIR" "$SPINUP_STEPS" "$IC_PATH" "$ACE2_ROOT" <<'PY'
import copy, sys, yaml
src, spinup_out, spinup_dir, spinup_steps, ic_path, root = sys.argv[1:7]
base = yaml.safe_load(open(src))
base['checkpoint_path'] = f"{root}/checkpoint/ace2_era5_ckpt.tar"
base['forcing_loader']['dataset']['data_path'] = f"{root}/data/forcing_data"

# December-1979 spin-up, starting from the perturbed ic_1979_v<ITERATION>.nc,
# its own folder. We only need its restart.nc, so don't bother writing
# prediction/monthly files.
spinup = copy.deepcopy(base)
spinup['experiment_dir'] = spinup_dir
spinup['initial_condition']['path'] = ic_path
spinup['n_forward_steps'] = int(spinup_steps)
spinup['forward_steps_in_memory'] = min(base['forward_steps_in_memory'], int(spinup_steps))
spinup['data_writer'] = {'save_prediction_files': False, 'save_monthly_files': False}
yaml.safe_dump(spinup, open(spinup_out, 'w'), sort_keys=False)
PY

N_YEARS=$((END_YEAR - START_YEAR + 1))
echo "EXPERIMENT_DIR:   ${EXPERIMENT_DIR}"
echo "EXTERNAL_RUN_DIR: ${EXTERNAL_RUN_DIR}"
echo "YEARS:            ${START_YEAR}-${END_YEAR} (${N_YEARS} years), one at a time"

# --- Phase 1: spin-up (fast, not worth logging) ---
if [ -f "${SPINUP_DIR}/restart.nc" ]; then
  echo "=== Phase 1: spin-up already done, skipping ==="
else
  echo "=== Phase 1: December 1979 spin-up (${SPINUP_STEPS} steps) ==="
  env $FME_ENV python3 -m fme.ace.inference "$SPINUP_CONFIG"
fi

# --- Phase 2: one calendar year at a time, postprocessed and flushed before the next ---
TIME_FIX='time=valid_time/1000000; time@units="seconds since 1970-01-01"; time@calendar="proleptic_gregorian"'
for idx in $(seq 0 $((N_YEARS - 1))); do
  year=$((START_YEAR + idx))
  seg_name=$(printf "segment_%04d" "$idx")
  year_string=$(printf "%04d" "$year")
  seg="${EXPERIMENT_DIR}/${seg_name}"
  flushed="${EXTERNAL_OUTPUT_DIR}/output_${year_string}.nc"

  if [ -f "$flushed" ]; then
    echo "=== ${seg_name} (${year}) already flushed, skipping ==="
    continue
  fi

  if [ "$idx" -eq 0 ]; then
    prev_restart="${SPINUP_DIR}/restart.nc"
  else
    prev_restart="${EXPERIMENT_DIR}/$(printf "segment_%04d" $((idx - 1)))/restart.nc"
  fi

  # Leap years get 1464 six-hourly steps (366 days), others get 1460 (365
  # days) - this is what makes an arbitrary-length span land exactly on
  # calendar-year boundaries instead of drifting.
  if (( year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) )); then
    year_steps=1464
  else
    year_steps=1460
  fi
  # A year's last step lands on Jan 1 00Z of the following year, which needs
  # that year's forcing file. When it doesn't exist (2022 is the end of the
  # ERA5 forcing), stop one step early, at Dec 31 18Z.
  if [ ! -f "${FORCING_DIR}/forcing_$((year + 1)).nc" ]; then
    year_steps=$((year_steps - 1))
  fi

  if [ ! -f "$seg/restart.nc" ]; then
    echo "=== Phase 2 year ${year} (${idx}/${N_YEARS}, ${year_steps} steps): running ${seg_name} ==="
    year_config="${RESOLVED_CONFIG_DIR}/${seg_name}.yaml"
    python3 - "$CONFIG" "$year_config" "$seg" "$prev_restart" "$year_steps" "$ACE2_ROOT" <<'PY'
import sys, yaml
src, out, exp_dir, restart_path, steps, root = sys.argv[1:7]
cfg = yaml.safe_load(open(src))
cfg['checkpoint_path'] = f"{root}/checkpoint/ace2_era5_ckpt.tar"
cfg['forcing_loader']['dataset']['data_path'] = f"{root}/data/forcing_data"
cfg['experiment_dir'] = exp_dir
cfg['n_forward_steps'] = int(steps)
# restart.nc has a single timestep, so start_indices must be dropped (it
# would try to match the template's 1979-12-01 start time and fail).
cfg['initial_condition'] = {'path': restart_path, 'engine': 'netcdf4'}
yaml.safe_dump(cfg, open(out, 'w'), sort_keys=False)
PY
    if [ "$USE_DIAGNOSTICS_LOGGER" = 1 ]; then
      mkdir -p "${LOCAL_LOG_DIR}/diagnostics/${seg_name}"
      ./diagnostics_logger.sh 5 "${LOCAL_LOG_DIR}/diagnostics/${seg_name}" &
    fi
    env $FME_ENV python3 -m fme.ace.inference "$year_config"
  fi

  echo "=== Postprocessing ${seg_name} ==="
  # If POSTPROCESS_LOCK is set (machines/<machine>.sh), hold that lock for the
  # whole postprocess + NCO block, so members sharing a node take turns at
  # this memory-heavy step. Empty = no lock.
  (
  if [ -n "$POSTPROCESS_LOCK" ]; then flock 9; fi
  python3 postprocess_pressure_levels.py \
    "$seg/autoregressive_predictions.nc" \
    "$FORCING_DIR/" \
    "$seg/output.nc"
  ncwa -O -a sample "$seg/output.nc" "$seg/output.nc"            # drop length-1 sample dim
  ncap2 -O -s "$TIME_FIX" "$seg/output.nc" "$seg/output.nc"      # CF-compliant time coord
  ncap2 -O -s 'time=double(time)' "$seg/output.nc" "$seg/output.nc" # Convert to double
  ncks -O --mk_rec_dmn time "$seg/output.nc" "$seg/output.nc"    # make time concatenable
  ncatted -O -a coordinates,,d,, "$seg/output.nc"                # remove some aux coordinates
  # Compress
  # ncks -O -4 -L 1 --qnt_alg=btr --ppc dfl=4 "$seg/output.nc" "$seg/output.nc"
  ) 9>"${POSTPROCESS_LOCK:-/dev/null}"

  echo "=== Flushing ${seg_name} -> ${flushed} ==="
  rsync -a "$seg/output.nc" "$flushed"
  local_sz=$(wc -c < "$seg/output.nc" | tr -d ' ')   # portable (BSD/GNU) file size
  remote_sz=$(wc -c < "$flushed" | tr -d ' ')
  if [ "$local_sz" != "$remote_sz" ]; then
    echo "ERROR: flush size mismatch for ${seg_name} (local $local_sz != external $remote_sz)" >&2
    rm -f "$flushed"   # don't leave a half-trusted copy marked as done
    exit 1
  fi
  # Only delete the raw/local files once the flush is verified - otherwise a
  # crash in between would leave this year's restart.nc (marking it "done")
  # with neither a raw nor a flushed copy to recover.
  rm -vf "$seg/autoregressive_predictions.nc" "$seg/autoregressive_target.nc" "$seg/output.nc"
done

# --- Track (tempest.sh globs output*.nc; point it at the external directory) ---
export PATHTOFILES_OVERRIDE="${EXTERNAL_OUTPUT_DIR}/"
time bash tempest.sh "$ITERATION"
unset PATHTOFILES_OVERRIDE

mv -v trajectories.txt."${ITERATION}".* "$EXTERNAL_TRACKS_DIR"   # only this member's (others may run concurrently)

# --- Archive logs: diagnostics_logger output, plus fme's own *.log files from
# EXPERIMENT_DIR (which is about to be deleted). Guarded so a resumed run whose
# logs were already archived and removed doesn't fail here.
if [ -d "$LOCAL_LOG_DIR" ]; then
  rsync -a "${LOCAL_LOG_DIR}/" "${EXTERNAL_LOG_DIR}/"
  rm -rf "$LOCAL_LOG_DIR"
fi
if [ -d "$EXPERIMENT_DIR" ]; then
  rsync -am --include '*/' --include '*.log' --exclude '*' "${EXPERIMENT_DIR}/" "${EXTERNAL_LOG_DIR}/fme/"
fi

# Clean up (everything of value is on the external drive now)
rm -vrf "$EXPERIMENT_DIR"
