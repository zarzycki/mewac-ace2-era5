# ACE2-ERA5 on Mac Studio (Apple Silicon)

Machine-specific notes for running this repo on a Mac Studio. The
system-agnostic setup and workflow are in [`README.md`](README.md); this file
covers only what is different or particular to this machine.

## Hardware / environment

- Mac Studio, Apple M1 Ultra, 128 GB unified memory
- macOS (Darwin 25.6.0)
- `conda`/`mamba` via miniconda (`~/miniconda3`), env name `ace2`
- PyTorch Metal (MPS) backend
- Homebrew for command-line tools (`gnu-sed`, `macmon`)

## Why ACE2-ERA5 on this machine

Of the Tier-1 (single-GPU-class) emulators considered, ACE2-ERA5 was the only
one with official Apple Silicon support:

- **ACE2-ERA5**: PyTorch, `fme` package, supports the Metal (MPS) backend.
- Pangu-Weather (ONNX) and GraphCast-small (JAX/CPU) are viable side options.
- NeuralGCM: `jax-metal` is effectively dead, so it's CPU-only on Mac.
- FourCastNet/SFNO via Earth2Studio: the installer targets CUDA, so skip it
  on Mac.

## Install notes

Follow the Setup section of README.md, plus:

```bash
brew install gnu-sed macmon
```

- `gnu-sed` (`gsed`) is used by `analysis/traj/rename_start.sh` for `\b`
  word boundaries, which BSD `sed` lacks.
- `macmon` is used by `diagnostics_logger.sh`.

TempestExtremes and NCO come from conda-forge into the `ace2` env, so
`DetectNodes`/`StitchNodes` and `ncks` etc. live in
`~/miniconda3/envs/ace2/bin`. NCO was originally installed with Homebrew on
this machine (`/opt/homebrew/bin`). Either works, but with the env active the
conda copy comes first on `PATH`.

Getting cartopy from conda-forge rather than pip matters more on Mac than
elsewhere: it avoids building GEOS/PROJ from source.

### Gotcha: OpenMP duplicate-library crash

Importing `torch` after the conda-forge cartopy install crashed with:

```
OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
```

This is the standard conda + pip-wheel-PyTorch conflict on macOS: conda-forge
ships its own `libomp`, and the pip `torch` wheel bundles another. The
workaround:

```bash
export KMP_DUPLICATE_LIB_OK=TRUE
```

Set it in every shell that runs `fme`/`torch` from this env. The run scripts
prefix every inference call with it. No correctness issues observed.

### Verify MPS

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 -c "
import torch, fme
print('torch:', torch.__version__)
print('mps available:', torch.backends.mps.is_available())
print('mps built:', torch.backends.mps.is_built())
"
```

Confirmed: `torch 2.13.0`, `mps available: True`, `mps built: True`.

## Running on MPS

`fme` only uses MPS when asked:

```bash
conda activate ace2
KMP_DUPLICATE_LIB_OK=TRUE python3 -m fme.ace.validate_config <config.yaml> --config_type inference
KMP_DUPLICATE_LIB_OK=TRUE FME_USE_MPS=1 python3 -m fme.ace.inference <config.yaml>
```

Smoke test (`smoke_test_config.yaml`, 4 steps) ran on `mps:0`:

```
Current device is mps:0
inference duration: 25.67s
inference/initialization duration: 10.19s
inference/forward_prediction duration: 3.40s   <- the 4 model steps themselves
```

That 0.85 s/step is almost entirely first-call MPS kernel compilation.
Sustained throughput is ~2.5x faster (below).

## Machine-specific values in the repo

These are the values currently hardcoded for this machine (see "Porting to a new system" in README.md
for the full list of places to change when porting):

| Setting | Value on this Mac | Where |
|---|---|---|
| Repo root | `/Users/cmz5202/Software/HyperFORMANCE/ace2-era5` | all `*_config.yaml`, run scripts, `tempest.sh`, `download_forcing_1980_2022.sh` |
| Conda init | `/Users/cmz5202/miniconda3/etc/profile.d/conda.sh` | run scripts, `tempest.sh` |
| TempestExtremes | `/Users/cmz5202/miniconda3/envs/ace2/` (`TEMPESTEXTREMESDIR`) | `tempest.sh` |
| External archive drive | `/Volumes/ACE2-ERA5` (`EXTERNAL_MOUNT`), runs under `/Volumes/ACE2-ERA5/ace2-era5/run_<ID>/` | `run-ace2-multi-year.sh` |
| Inference env vars | `KMP_DUPLICATE_LIB_OK=TRUE FME_USE_MPS=1` | run scripts |

macOS/BSD-specific commands in the scripts:

- `stat -f%z` (file size) in `run-ace2-multi-year.sh` and
  `download_forcing_1980_2022.sh`
- `sed -i ''` in `tempest.sh` (a commented-out GNU form sits next to it)
- `WHICHSED="gsed"` in `analysis/traj/rename_start.sh`
- `macmon` and `ps -M` in `diagnostics_logger.sh`

`run-ace2-multi-year.sh` writes each year's ~14 GB raw output locally and
flushes it to the external drive before starting the next year, so the
internal disk never holds more than one year of raw output. A full
1980-2022 member's postprocessed output lives on the external drive.

## Full-year (2020) benchmark

`year_2020_config.yaml`: 1460 six-hourly steps, Jan 1 2020 00Z -> Dec 30
2020 18Z, `forward_steps_in_memory: 50` (30 windows, so ~30 timestamped log
checkpoints). At 128 GB, `forward_steps_in_memory` is about log granularity,
not memory pressure.

```bash
KMP_DUPLICATE_LIB_OK=TRUE FME_USE_MPS=1 python3 -m fme.ace.inference year_2020_config.yaml
```

### Instrumentation

Three logs were collected in parallel into `benchmark/`. The raw logs are not
committed; the results below summarize them.

- `year_run.log`: fme's own timestamped stdout, with per-window progress
  lines giving wall-clock per 50-step chunk.
- `resource_log.csv`: a `ps` loop sampling the inference process's CPU%,
  RSS, and thread count every 5s (no elevated privileges needed).
- `macmon_log.jsonl`: GPU/CPU/ANE power, utilization, and temperature at 2s
  intervals via [`macmon`](https://github.com/vladkens/macmon). Unlike
  `powermetrics`, which backs most other Mac GPU monitors (`asitop`,
  `stats.app`, etc.), macmon reads the same IOReport telemetry **without
  root**. It covered only the run's tail (~last 104s), enough to
  characterize steady-state GPU behavior.

### Results

**Throughput** (from `year_run.log`, 1460 steps):

| Metric | Value |
|---|---|
| Total inference duration | 696.8s (11.6 min) |
| Forward-prediction compute only | 644.1s (10.7 min) |
| Steady-state throughput | **2.10-2.21 steps/sec** (fme-reported: 2.10 steps/s) |
| First window (incl. MPS warmup) | 23.2s / 50 steps |
| Steady-state window | 22.6s / 50 steps (std 3.3s) |

**CPU / process memory** (`resource_log.csv`, 138 samples over 698s):

| Metric | Value |
|---|---|
| CPU usage (ps `%CPU`, 1 core = 100%) | mean 29.9%, max 98.1% |
| Process RSS | mean 4.9 GB, max 5.2 GB |
| Threads | 19-24 |

`ps` reports CPU% relative to one core, so this is ~0.3 cores of accounted
CPU time, not 30% of the machine. Most of the work happens on the GPU.

**GPU / power / thermal** (`macmon_log.jsonl`, 52 samples over the run's tail):

| Metric | Value |
|---|---|
| GPU active ratio during compute windows | up to 1.00 (100%) |
| GPU active ratio incl. diagnostics-writing gaps | mean 0.49 (drops between windows while the CPU does I/O/aggregation) |
| GPU power | mean 16.3W, peak 40.0W |
| CPU power | mean 1.7W, peak 9.6W |
| ANE (Neural Engine) power | 0.0W (unused; this is plain PyTorch/MPS, not CoreML) |
| System total power | mean 53.9W, peak 104.8W |
| GPU temp | mean 48.3 C, max 53.5 C |
| CPU temp | mean 49.1 C, max 51.7 C |
| System RAM in use | mean 26.0 GB, max 33.7 GB (whole machine) |

The workload is GPU-bound with plenty of thermal headroom (peak GPU 53.5 C,
peak system ~105W). Forward passes pin the GPU near 100%. Utilization dips
between windows during CPU-side forcing I/O and diagnostic aggregation,
which a longer `forward_steps_in_memory` or async prefetching could reclaim.

### Extrapolation

At 2.10 steps/s:

- 10-year free run (14,600 steps): ~1.9 h
- 1980-01-01 -> 2020-12-31 (59,904 steps): ~7.9 h
- 1979-12-01 -> 2022-12-30 (62,943 steps): ~8.3 h

These are inference-only figures. `run-ace2-multi-year.sh` adds per-year
postprocessing, the external-drive flush, and tracking on top.

## Monitoring a run

### Watch live (three terminals)

- **Terminal 1**: the run in the foreground. fme's timestamped
  `window N of M` progress lines (`logging.log_to_screen: true`) are the
  timing diagnostic.
- **Terminal 2**: `macmon` with no arguments, a live GPU/CPU/ANE power,
  temperature, and utilization dashboard. No sudo needed.
- **Terminal 3** (optional): `macmon` is system-wide. For the inference
  process's own CPU%/RSS:
  ```bash
  while true; do ps aux | grep "fme.ace.inference" | grep -v grep; sleep 5; done
  ```

### Log to disk: `diagnostics_logger.sh`

Combines `macmon pipe` (GPU/power) and a `ps` polling loop (per-process
CPU/RSS) in one script. It waits for an `fme.ace.inference` process to
appear, so start it before or after inference, and it stops when that
process exits. The run scripts launch it automatically for each segment.

```bash
./diagnostics_logger.sh [interval_seconds] [output_dir]   # defaults: 5, benchmark
nohup ./diagnostics_logger.sh 5 benchmark > benchmark/logger.out 2>&1 &
```

| File | Contents |
|---|---|
| `<output_dir>/process_resource_log.csv` | `elapsed_s,cpu_pct,mem_pct,rss_mb,threads` every `interval_seconds` |
| `<output_dir>/gpu_power_log.jsonl` | full `macmon` output (GPU/CPU/ANE power, temp, active ratios, system RAM) at the same interval |
