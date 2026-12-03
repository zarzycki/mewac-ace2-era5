#!/usr/bin/env bash
set -euo pipefail

# which sed to use: "gsed" on this mac (brew install gnu-sed),
# plain "sed" on a GNU/Linux box.
WHICHSED="gsed"

for f in trajectories.*; do
    [ -e "$f" ] || continue

    # pull the first run of digits out of the filename (e.g. 00758)
    num=$(echo "$f" | grep -oE '[0-9]+' | head -n1)
    if [ -z "$num" ]; then
        echo "skip (no number): $f" >&2
        continue
    fi

    # replace whole-word "start" with "start_<num>", leaving already-suffixed ones alone
    "$WHICHSED" -E "s/\bstart\b/start_${num}/g" "$f"
    echo "updated $f -> start_${num}"
done
