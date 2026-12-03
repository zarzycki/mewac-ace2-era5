# Machine settings: Mac Studio (Apple M1 Ultra, MPS). See README-mac.md.
# Sourced by run-ace2-*.sh, tempest.sh and download_forcing_1980_2022.sh
# when ACE2_MACHINE=mac-studio.

# Holds checkpoint/, data/ (forcing + ICs) and output/ (raw experiment dirs).
ACE2_ROOT=/Users/cmz5202/Software/HyperFORMANCE/ace2-era5

# Per-member archive (run-ace2-multi-year.sh). EXTERNAL_MOUNT, if set, must exist.
EXTERNAL_MOUNT=/Volumes/ACE2-ERA5
EXTERNAL_DIR="${EXTERNAL_MOUNT}/ace2-era5"

# DetectNodes/StitchNodes live in ${TEMPESTEXTREMESDIR}/bin.
TEMPESTEXTREMESDIR=/Users/cmz5202/miniconda3/envs/ace2/

# Environment variables put in front of every `python3 -m fme.ace.inference`.
FME_ENV="KMP_DUPLICATE_LIB_OK=TRUE FME_USE_MPS=1"

# diagnostics_logger.sh uses macmon / ps -M (macOS only).
USE_DIAGNOSTICS_LOGGER=1

# Lock file held during postprocessing (empty = no lock; flock is not on macOS).
POSTPROCESS_LOCK=""

ace2_activate() {
  source /Users/cmz5202/miniconda3/etc/profile.d/conda.sh
  conda activate ace2
}
