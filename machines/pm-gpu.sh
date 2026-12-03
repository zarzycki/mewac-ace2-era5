# Machine settings: NERSC Perlmutter GPU nodes (A100). See README-pm-gpu.md.
# Sourced by run-ace2-*.sh, tempest.sh and download_forcing_1980_2022.sh
# when ACE2_MACHINE=pm-gpu.

# Holds checkpoint/, data/ (forcing + ICs) and output/ (raw experiment dirs).
ACE2_ROOT=/pscratch/sd/c/czarzyck/ace2-era5

# Per-member archive (run-ace2-multi-year.sh). No external drive here.
EXTERNAL_MOUNT=""
EXTERNAL_DIR="${ACE2_ROOT}/archive"

# DetectNodes/StitchNodes live in ${TEMPESTEXTREMESDIR}/bin (Cray-MPICH build).
TEMPESTEXTREMESDIR=/global/homes/c/czarzyck/sw/tempestextremes/

# Environment variables put in front of every `python3 -m fme.ace.inference`.
FME_ENV=""

# diagnostics_logger.sh is macOS-only.
USE_DIAGNOSTICS_LOGGER=0

# postprocess_pressure_levels.py peaks at ~59 GiB, and the NCO steps after it
# also load whole files; two members sharing a 2-GPU shared-QOS allocation
# (~112 GiB) must not postprocess at once. Node-local lock file serializes them.
POSTPROCESS_LOCK="/tmp/ace2-postprocess-${USER}.lock"

ace2_activate() {
  module load conda
  conda activate /global/cfs/cdirs/m5426/conda-env/ace2
}
