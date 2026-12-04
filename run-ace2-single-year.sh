#!/bin/bash
set -e

CONFIG=pressure_level_vars_config.yaml
ITERATION=$1

# Machine-specific paths and settings (ACE2_OUTPUT, ACE2_DATA, FME_ENV, ...).
source "$(dirname "$0")/machines/${ACE2_MACHINE:?set ACE2_MACHINE to a file in machines/, e.g. pm-gpu}.sh"
ace2_activate
export MPLBACKEND=Agg   # headless plotting (an X-forwarded DISPLAY makes fme hang)




# Make an ensemble member
SEED=$(date +%s)
# Written to output/, not ACE2_DATA (which may be shared and read-only)
mkdir -p "${ACE2_OUTPUT}/output"
IC_PATH="${ACE2_OUTPUT}/output/ic_2020_v${ITERATION}.nc"
python make_ensemble_member.py "${ACE2_DATA}/initial_conditions/ic_2020.nc" --output "$IC_PATH" --seed "$SEED"

# Write a throwaway resolved config with EXPERIMENT_DIR and IC_PATH filled in
# (never mutate the committed CONFIG file)
EXPERIMENT_DIR="${ACE2_OUTPUT}/output/pressure_level_${ITERATION}"
FORCING_DIR="${ACE2_DATA}/forcing_data"
RESOLVED_CONFIG_DIR=$(mktemp -d)
trap 'rm -rf "$RESOLVED_CONFIG_DIR"' EXIT
RESOLVED_CONFIG="${RESOLVED_CONFIG_DIR}/$(basename "$CONFIG")"
python3 resolve_config.py "$CONFIG" "$RESOLVED_CONFIG" --ace2-data "$ACE2_DATA" \
  experiment_dir="$EXPERIMENT_DIR" \
  initial_condition.path="$IC_PATH"

echo "EXPERIMENT_DIR: ${EXPERIMENT_DIR}"
echo "IC_PATH: ${IC_PATH}"
echo "FORCING_DIR: ${FORCING_DIR}"

# Set up logging
if [ "$USE_DIAGNOSTICS_LOGGER" = 1 ]; then
  mkdir -p "${ACE2_OUTPUT}/logs"
  ./diagnostics_logger.sh 5 "${ACE2_OUTPUT}/logs" &
fi

# Run inference
env $FME_ENV python3 -m fme.ace.inference "$RESOLVED_CONFIG"

# Postprocess to pressure surfaces. The output is already tracker-ready (no
# sample dim, CF time as the record dim); see postprocess_pressure_levels.py.
python3 postprocess_pressure_levels.py \
  "$EXPERIMENT_DIR/autoregressive_predictions.nc" \
  "$FORCING_DIR/" \
  "$EXPERIMENT_DIR/output.nc"

# Remove the month of January (the initial condition now starts 2020-01-01,
# so January is the first month of output; just drop it and keep Feb-onward).
echo "Removing January"
ncks -O -d time,"2020-02-01 00:00:00", "$EXPERIMENT_DIR/output.nc" "$EXPERIMENT_DIR/output.nc"

# Run tempest extremes
bash tempest.sh "$ITERATION"

mkdir -p "${ACE2_OUTPUT}/saved_tracks"
mv -v "${ACE2_OUTPUT}"/tempest/trajectories.txt.* "${ACE2_OUTPUT}/saved_tracks"

SAVED_OUTPUT="${ACE2_OUTPUT}/saved_output/output_$ITERATION.nc"
mkdir -p "${ACE2_OUTPUT}/saved_output"
ncks -v PSL,U850,V850,Z500,PRATEsfc "$EXPERIMENT_DIR/output.nc" "$SAVED_OUTPUT"
ncks -O -4 -L 1 --qnt_alg=btr --ppc dfl=4 "$SAVED_OUTPUT" "$SAVED_OUTPUT"

# Clean up
rm -v "$IC_PATH"
rm -vrf "$EXPERIMENT_DIR"