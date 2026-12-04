#!/bin/bash

# Run ensemble members with run-ace2-multi-year.sh, one after another.
# Defaults to the Mac Studio (machines/mac-studio.sh); override with e.g.
# `ACE2_MACHINE=<machine> bash batch.sh`. See README-mac.md.

export ACE2_MACHINE="${ACE2_MACHINE:-mac-studio}"
cd "$(dirname "$0")" || exit 1   # the run scripts use repo-relative paths

for i in {80003..80004}; do
  printf -v padded '%05d' "$i"
  echo "$padded"
  bash run-ace2-multi-year.sh "$padded"
done
