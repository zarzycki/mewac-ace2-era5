#!/bin/bash
# One logger, two data sources, written to disk on an interval:
#   - macmon pipe   -> system-wide GPU/CPU/ANE power, temp, active ratios
#   - ps loop       -> the fme inference process's own CPU% / RSS / threads
#
# Auto-detects the running `fme.ace.inference` process (waits for it if not
# started yet), and stops itself automatically once that process exits.
#
# Usage:
#   ./diagnostics_logger.sh [interval_seconds] [output_dir]
#
# Run it in a second terminal (foreground), or nohup it:
#   nohup ./diagnostics_logger.sh 5 benchmark > benchmark/logger.out 2>&1 &

set -u

INTERVAL="${1:-5}"
OUTDIR="${2:-benchmark}"
MACMON_MS=$((INTERVAL * 1000))

mkdir -p "$OUTDIR"
CSV="$OUTDIR/process_resource_log.csv"
MACMON_LOG="$OUTDIR/gpu_power_log.jsonl"

echo "Waiting for fme.ace.inference process to start..."
PID=""
while [ -z "$PID" ]; do
  PID=$(pgrep -f "fme\.ace\.inference" | head -1)
  [ -z "$PID" ] && sleep 2
done
echo "Found PID $PID. Logging every ${INTERVAL}s to $OUTDIR/"

# background macmon logger (system-wide GPU/CPU/power/temp), killed on exit
macmon pipe -i "$MACMON_MS" > "$MACMON_LOG" 2>"$OUTDIR/macmon_stderr.log" &
MACMON_PID=$!
trap 'kill "$MACMON_PID" 2>/dev/null' EXIT

echo "elapsed_s,cpu_pct,mem_pct,rss_mb,threads" > "$CSV"
START=$(date +%s)

while kill -0 "$PID" 2>/dev/null; do
  ELAPSED=$(( $(date +%s) - START ))
  LINE=$(ps -p "$PID" -o %cpu=,%mem=,rss= 2>/dev/null)
  if [ -n "$LINE" ]; then
    CPU=$(echo "$LINE" | awk '{print $1}')
    MEM=$(echo "$LINE" | awk '{print $2}')
    RSS_KB=$(echo "$LINE" | awk '{print $3}')
    RSS_MB=$(echo "scale=1; $RSS_KB/1024" | bc)
    THREADS=$(ps -M -p "$PID" 2>/dev/null | tail -n +2 | wc -l | tr -d ' ')
    echo "$ELAPSED,$CPU,$MEM,$RSS_MB,$THREADS" >> "$CSV"
  fi
  sleep "$INTERVAL"
done

echo "Process $PID exited. Stopped logging at ${ELAPSED}s."
echo "  CPU/mem: $CSV"
echo "  GPU/power: $MACMON_LOG"
