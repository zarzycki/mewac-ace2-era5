#!/bin/bash

for i in {80003..80004}; do
  printf -v padded '%05d' "$i"
  echo "$padded"
  bash run-ace2-multi-year.sh "$padded"
done
