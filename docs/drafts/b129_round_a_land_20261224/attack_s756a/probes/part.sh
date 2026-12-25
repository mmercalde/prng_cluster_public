#!/bin/bash
# part.sh K N : part K of N of the mutants of the loop-back file, one process
S=$(cat /tmp/s756a_path); HERE=$(cd "$(dirname "$0")" && pwd)
P=$(cd $S/new && source ~/venvs/torch/bin/activate && PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python3 -m pytest -q --collect-only -p no:cacheprovider tests/test_watcher_b109_loopback.py -k mutant 2>/dev/null | grep "::" | awk -v k=$1 -v n=$2 'NR%n==k%n')
mapfile -t A <<< "$P"
$HERE/run.sh suite_new_loopback_mut$1 new GIT_DIR=$3 -- python3 -m pytest -q -p no:cacheprovider --basetemp=$S/tmp/pt "${A[@]}"
grep -aE "^FAILED|^[0-9]+ (passed|failed)" $HERE/../logs/suite_new_loopback_mut$1.txt
