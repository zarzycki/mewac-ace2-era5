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

# Set EXPERIMENT_DIR and IC_PATH and write them into the YAML config
EXPERIMENT_DIR="${ACE2_ROOT}/output/pressure_level_${ITERATION}"
IC_PATH="${ACE2_ROOT}/data/initial_conditions/ic_2020_v${ITERATION}.nc"
python3 -c "
import yaml, sys
config_path, experiment_dir, ic_path, root = sys.argv[1:5]
config = yaml.safe_load(open(config_path))
config['checkpoint_path'] = root + '/checkpoint/ace2_era5_ckpt.tar'
config['forcing_loader']['dataset']['data_path'] = root + '/data/forcing_data'
config['experiment_dir'] = experiment_dir
config['initial_condition']['path'] = ic_path
yaml.safe_dump(config, open(config_path, 'w'), sort_keys=False)
" "$CONFIG" "$EXPERIMENT_DIR" "$IC_PATH" "$ACE2_ROOT"

# Read FORCING_DIR from the YAML config
FORCING_DIR=$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['forcing_loader']['dataset']['data_path'])" "$CONFIG")

echo "EXPERIMENT_DIR: ${EXPERIMENT_DIR}"
echo "IC_PATH: ${IC_PATH}"
echo "FORCING_DIR: ${FORCING_DIR}"

# Set up logging
if [ "$USE_DIAGNOSTICS_LOGGER" = 1 ]; then
  mkdir -p logs
  ./diagnostics_logger.sh 5 logs &
fi

# Run inference
env $FME_ENV python3 -m fme.ace.inference "$CONFIG"

# Postprocess to pressure surfaces
python3 postprocess_pressure_levels.py \
  "$EXPERIMENT_DIR/autoregressive_predictions.nc" \
  "$FORCING_DIR/" \
  "$EXPERIMENT_DIR/output.nc"

# remove "samples" dimension
echo "Removing samples dimension"
ncwa -O -a sample "$EXPERIMENT_DIR/output.nc" "$EXPERIMENT_DIR/output.nc"

# make the "time" coord CF-compliant: it currently holds lead-time offsets
# with no reference epoch (units="microseconds"), which tempestextremes
# rejects. Replace it with the absolute values already in valid_time,
# convert microseconds -> seconds, and give it proper units/calendar.
echo "Making time coordinate CF-compliant"
ncap2 -O -s 'time=valid_time/1000000; time@units="seconds since 1970-01-01"; time@calendar="proleptic_gregorian"' \
  "$EXPERIMENT_DIR/output.nc" "$EXPERIMENT_DIR/output.nc"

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