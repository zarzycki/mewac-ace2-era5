#!/bin/bash
set -e

CONFIG=pressure_level_vars_config.yaml
ITERATION=$1

# Machine-specific paths and settings (ACE2_ROOT, FME_ENV, ...).
source "$(dirname "$0")/machines/${ACE2_MACHINE:?set ACE2_MACHINE to a file in machines/, e.g. pm-gpu}.sh"
ace2_activate
export MPLBACKEND=Agg   # headless plotting (an X-forwarded DISPLAY makes fme hang)




# Make an ensemble member
SEED=$(date +%s)
python make_ensemble_member.py "${ACE2_ROOT}/data/initial_conditions/ic_2020.nc" --output "${ACE2_ROOT}/data/initial_conditions/ic_2020_v${ITERATION}.nc" --seed "$SEED"

# Write a throwaway resolved config with EXPERIMENT_DIR and IC_PATH filled in
# (never mutate the committed CONFIG file)
EXPERIMENT_DIR="${ACE2_ROOT}/output/pressure_level_${ITERATION}"
IC_PATH="${ACE2_ROOT}/data/initial_conditions/ic_2020_v${ITERATION}.nc"
FORCING_DIR="${ACE2_ROOT}/data/forcing_data"
RESOLVED_CONFIG_DIR=$(mktemp -d)
trap 'rm -rf "$RESOLVED_CONFIG_DIR"' EXIT
RESOLVED_CONFIG="${RESOLVED_CONFIG_DIR}/$(basename "$CONFIG")"
python3 resolve_config.py "$CONFIG" "$RESOLVED_CONFIG" --ace2-root "$ACE2_ROOT" \
  experiment_dir="$EXPERIMENT_DIR" \
  initial_condition.path="$IC_PATH"

echo "EXPERIMENT_DIR: ${EXPERIMENT_DIR}"
echo "IC_PATH: ${IC_PATH}"
echo "FORCING_DIR: ${FORCING_DIR}"

# Set up logging
if [ "$USE_DIAGNOSTICS_LOGGER" = 1 ]; then
  mkdir -p logs
  ./diagnostics_logger.sh 5 logs &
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

mkdir -p saved_tracks
mv -v trajectories.txt.* saved_tracks

mkdir -p saved_output
ncks -v PSL,U850,V850,Z500,PRATEsfc "$EXPERIMENT_DIR/output.nc" "saved_output/output_$ITERATION.nc"
ncks -O -4 -L 1 --qnt_alg=btr --ppc dfl=4 "saved_output/output_$ITERATION.nc" "saved_output/output_$ITERATION.nc"

# Clean up
rm -v "${ACE2_ROOT}/data/initial_conditions/ic_2020_v${ITERATION}.nc"
rm -vrf "$EXPERIMENT_DIR"