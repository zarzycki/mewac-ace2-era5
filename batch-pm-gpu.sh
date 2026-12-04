#!/bin/bash
#SBATCH -A m5426
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --gpus 2
#SBATCH -t 24:00:00
#SBATCH -J ace2-era5

# Perlmutter GPU: run ensemble members with run-ace2-multi-year.sh, one member
# per GPU, concurrently. Submit from the repo root: `sbatch batch-pm-gpu.sh`.
#
# Shared QOS: 2 GPUs come with 32 cores + ~112 GiB. Postprocessing is
# serialized across members (POSTPROCESS_LOCK in machines/pm-gpu.sh) to fit
# memory. --gpus must equal the number of members below. See README-pm-gpu.md.

export ACE2_MACHINE=pm-gpu
cd "$SLURM_SUBMIT_DIR"
source machines/pm-gpu.sh   # ACE2_OUTPUT, for the member logs
LOG_DIR="${ACE2_OUTPUT}/logs"
mkdir -p "$LOG_DIR"

gpu=0
pids=()
for i in {80003..80004}; do
  printf -v padded '%05d' "$i"
  echo "$padded -> GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu bash run-ace2-multi-year.sh "$padded" \
    > "${LOG_DIR}/member_${padded}.${SLURM_JOB_ID}.out" 2>&1 &
  pids+=($!)
  gpu=$((gpu + 1))
done

status=0
for pid in "${pids[@]}"; do
  # Check and follow this pid and if it exits non-zero, log it
  if ! wait "$pid"; then
    echo "member process $pid failed (see ${LOG_DIR}/member_*.${SLURM_JOB_ID}.out)"
    status=1
  fi
done
exit "$status"
