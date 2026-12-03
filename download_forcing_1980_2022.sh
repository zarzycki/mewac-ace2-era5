#!/bin/bash
# Download ACE2-ERA5 forcing files for 1980-2022 inclusive (see README.md).
# Resumable (curl -C -), skips files that already match the remote size.
set -u

DEST="/Users/cmz5202/Software/HyperFORMANCE/ace2-era5/data/forcing_data"
BASE="https://huggingface.co/allenai/ACE2-ERA5/resolve/main/forcing_data"
mkdir -p "$DEST"
cd "$DEST" || exit 1

for year in $(seq 1980 2022); do
  f="forcing_${year}.nc"
  url="${BASE}/${f}"

  remote_size=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="x-linked-size:"{print $2}' | tail -1)
  [ -z "$remote_size" ] && remote_size=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}' | tail -1)

  if [ -f "$f" ]; then
    local_size=$(stat -f%z "$f")
    if [ -n "$remote_size" ] && [ "$local_size" = "$remote_size" ]; then
      echo "[$(date '+%H:%M:%S')] $f already complete ($local_size bytes), skipping"
      continue
    fi
    echo "[$(date '+%H:%M:%S')] $f incomplete ($local_size / ${remote_size:-?}), resuming"
  else
    echo "[$(date '+%H:%M:%S')] $f downloading (${remote_size:-?} bytes)"
  fi

  for attempt in 1 2 3 4 5; do
    curl -L -C - --fail --retry 5 --retry-delay 10 -o "$f" "$url" && break
    echo "[$(date '+%H:%M:%S')] $f attempt $attempt failed, retrying in 15s"
    sleep 15
  done

  final_size=$(stat -f%z "$f" 2>/dev/null || echo 0)
  if [ -n "$remote_size" ] && [ "$final_size" != "$remote_size" ]; then
    echo "[$(date '+%H:%M:%S')] WARNING: $f size mismatch ($final_size != $remote_size)"
  else
    echo "[$(date '+%H:%M:%S')] $f done ($final_size bytes)"
  fi
done

echo "[$(date '+%H:%M:%S')] ALL DONE"
ls -la "$DEST"
