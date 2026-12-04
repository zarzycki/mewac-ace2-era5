#!/usr/bin/env bash
set -euo pipefail

# GNU sed is needed (\b word boundaries, in-place -i): "gsed" on a mac
# (brew install gnu-sed), plain "sed" on a GNU/Linux box.
if command -v gsed >/dev/null 2>&1; then
    WHICHSED="gsed"
else
    WHICHSED="sed"
fi
if ! "$WHICHSED" --version >/dev/null 2>&1; then
    echo "ERROR: GNU sed not found (on macOS: brew install gnu-sed), exiting..." >&2
    exit 1
fi

for f in trajectories.*; do
    [ -e "$f" ] || continue

    # pull the first run of digits out of the filename (e.g. 00758)
    num=$(echo "$f" | grep -oE '[0-9]+' | head -n1)
    if [ -z "$num" ]; then
        echo "skip (no number): $f" >&2
        continue
    fi

    # replace whole-word "start" with "start_<num>", leaving already-suffixed ones alone
    "$WHICHSED" -i -E "s/\bstart\b/start_${num}/g" "$f"
    echo "updated $f -> start_${num}"
done
