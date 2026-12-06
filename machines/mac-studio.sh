# Machine settings: Mac Studio (Apple M1 Ultra, MPS). See README-mac.md.

# Scratch for everything a run writes: output/ (raw experiment dirs and
# restarts), logs/, tempest/, saved_*/.
ACE2_OUTPUT=/Users/cmz5202/Software/HyperFORMANCE/ace2-era5

# Starter data, only read: checkpoint/, forcing_data/, initial_conditions/.
ACE2_DATA="/Users/cmz5202/NetCDF/ace2-era5/data"

# Per-member archive (run-ace2-multi-year.sh). EXTERNAL_MOUNT, if set, must exist.
EXTERNAL_MOUNT=/Volumes/ACE2-ERA5
EXTERNAL_DIR="${EXTERNAL_MOUNT}/ace2-era5"
#EXTERNAL_DIR="/Users/cmz5202/ACE2"

# DetectNodes/StitchNodes live in ${TEMPESTEXTREMESDIR}/bin.
TEMPESTEXTREMESDIR=/Users/cmz5202/miniconda3/envs/ace2/

# Environment variables put in front of every `python3 -m fme.ace.inference`.
FME_ENV="KMP_DUPLICATE_LIB_OK=TRUE FME_USE_MPS=1"

# diagnostics_logger.sh uses macmon / ps -M (macOS only).
USE_DIAGNOSTICS_LOGGER=1

# Lock file held during postprocessing (empty = no lock). Not needed here:
# batch.sh runs members one after another. flock is not built into macOS
# (this Studio has it from Homebrew).
POSTPROCESS_LOCK=""

# Function to activate ACE2 environment
ace2_activate() {
  source /Users/cmz5202/miniconda3/etc/profile.d/conda.sh
  conda activate ace2
}
