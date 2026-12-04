# ACE2-ERA5 on NERSC Perlmutter GPU (`pm-gpu`)

Machine-specific notes for running this repo on Perlmutter GPU nodes. The
system-agnostic setup and workflow are in [`README.md`](README.md); this file
covers only what is different or particular to this machine. Its settings
live in [`machines/pm-gpu.sh`](machines/pm-gpu.sh); select it with
`ACE2_MACHINE=pm-gpu`.

## Hardware / environment

- Perlmutter GPU node: 4x NVIDIA A100, 64 cores, 256 GB host memory
- Conda env: the existing `/global/cfs/cdirs/m5426/conda-env/ace2`
  (`module load conda`), not built from `environment.yml`. It has Python 3.12,
  `fme==2026.10.0`, `torch 2.10.0+cu128`, and NCO. It differs from the pinned
  Mac versions in `environment.yml` (`fme==2026.5.1`); the configs in this
  repo validate and run with it.
- TempestExtremes: the conda env has none; `DetectNodes`/`StitchNodes` come
  from a Cray-MPICH build at `~czarzyck/sw/tempestextremes` (commit
  `b8bd831`, Jan 2024), set as `TEMPESTEXTREMESDIR`.
- Three separate places, so the checkout itself stays small:
  - Starter data (`checkpoint/`, `forcing_data/`, `initial_conditions/`) is
    in a shared CFS directory every Perlmutter user can read, and nothing
    writes to it:
    `ACE2_DATA=/global/cfs/cdirs/m2637/ace2_forcing/ace2-era5/data`.
  - Everything a run writes goes to scratch,
    `ACE2_OUTPUT=/pscratch/sd/c/czarzyck/ace2-era5`: raw output and restarts
    (`output/`), the per-member archive (`archive/run_<ID>/`, including each
    member's perturbed IC), logs (`logs/`), and tracker work files
    (`tempest/`). `$SCRATCH` is purged after 8 weeks without access.
  - The repo holds only code and configs (plus `slurm-<jobid>.out` from
    `sbatch`).
- Another user changes `ACE2_OUTPUT` in `machines/pm-gpu.sh` to their own
  scratch directory and keeps `ACE2_DATA` as is.

## Differences from the Mac

| | Mac Studio | pm-gpu |
|---|---|---|
| Inference env vars (`FME_ENV`) | `KMP_DUPLICATE_LIB_OK=TRUE FME_USE_MPS=1` | none (CUDA is the default) |
| Archive (`EXTERNAL_DIR`) | external drive | `${ACE2_OUTPUT}/archive` |
| `diagnostics_logger.sh` | on | off (needs `macmon`) |
| Postprocessing (`POSTPROCESS_LOCK`) | no lock | one member at a time, via `flock` (see Memory) |
| Batch driver | `batch.sh` (members in series) | `batch-pm-gpu.sh` (SLURM, members in parallel, one per GPU) |

### Gotcha: matplotlib hangs under an X-forwarded `DISPLAY`

A batch job inherits `DISPLAY` from an `ssh -X/-Y` login shell. fme's summary
plots then pick an X backend and hang indefinitely after "Getting summary logs
for power_spectrum aggregator" (0% GPU, process blocked on a socket to the
login node's X port). The run scripts set `MPLBACKEND=Agg` to prevent this.
For a standalone `fme` run in a batch job, export it yourself.

## Running

Submit from the repo root:

```bash
sbatch batch-pm-gpu.sh
```

- Shared QOS, 2 GPUs (32 cores, ~112 GiB), 24 h, account `m5426`. Edit the
  `#SBATCH` lines and the member range at the top. `--gpus` must equal the
  number of members (one member per GPU, `CUDA_VISIBLE_DEVICES` 0, 1, ...).
- The shared QOS allows at most 2 GPUs. For 4 members at once use the
  `regular` QOS with a full node and `--gpus 4`, but see Memory.
- Logs: `slurm-<jobid>.out` in the submit directory (which member is on
  which GPU, failures) and `${ACE2_OUTPUT}/logs/member_<ID>.<jobid>.out` (each
  member's full output).
- Resumable: resubmitting skips finished years (see `run-ace2-multi-year.sh`).

The standalone configs (`smoke_test_config.yaml`, `year_2020_config.yaml`,
...) still hold Mac paths. To run one directly here, override the paths on
the command line, e.g.

```bash
python3 -m fme.ace.inference smoke_test_config.yaml --override \
  experiment_dir=/pscratch/sd/c/czarzyck/ace2-era5/output/smoke_test \
  checkpoint_path=/global/cfs/cdirs/m2637/ace2_forcing/ace2-era5/data/checkpoint/ace2_era5_ckpt.tar \
  initial_condition.path=/global/cfs/cdirs/m2637/ace2_forcing/ace2-era5/data/initial_conditions/ic_2020.nc \
  forcing_loader.dataset.data_path=/global/cfs/cdirs/m2637/ace2_forcing/ace2-era5/data/forcing_data
```

### Quick test before a long run

Copy the multi-year script with `END_YEAR=1980` and the batch script with a
throwaway member range, `-q debug -t 00:30:00`, and submit. Two members x one
year take ~15 min on a debug node. Delete `archive/run_<ID>/` afterwards
(it also holds the member's IC).

## Throughput and memory (Dec 2026)

| | |
|---|---|
| Inference, one A100 | 7.7 steps/s (Mac: ~2.1); one year (1464 steps) ~3.2 min |
| Postprocessing, per year | ~2 min (CPU; was ~5 min when the NCO clean-up was separate steps) |
| One member, 1980-2022 | ~6.5 h |
| 2 members, `batch-pm-gpu.sh` | 7 h 31 min wall, ~3.75 node-hours |

The GPU is idle ~60% of the time: postprocessing dominates. More GPUs per
member would not help, since fme runs a trajectory on one GPU (its spatial
parallelism refuses the netCDF writer and the power-spectrum aggregator this
repo uses).

**Memory:** `postprocess_pressure_levels.py` peaks at ~59 GiB per year. A 2-GPU shared allocation has
~112 GiB, so two members postprocessing at once would run out.
`POSTPROCESS_LOCK` in `machines/pm-gpu.sh` makes members hold
`/tmp/ace2-postprocess-$USER.lock` (via `flock`) for each year's whole
postprocess step, so they take turns. (An earlier version locked only
the Python step: the 2-member run then peaked at the 112 GiB limit, and a
test on an uncapped node at 132 GiB. With the whole step locked, the same
2-member test peaked at 99 GiB.) A full node (256 GB) with 4 members is
serialized by the same lock.
