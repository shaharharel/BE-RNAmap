#!/bin/bash
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
for n in BE4max_660112 BE4max-A3A_660112 BE3_498063; do
  echo "=== v1 $n $(date +%H:%M:%S)"
  $PY -I score_cuda2.py win_$n.parquet sc_v1_$n.parquet 1024 v1
done
echo "=== ALL DONE $(date +%H:%M:%S)"
