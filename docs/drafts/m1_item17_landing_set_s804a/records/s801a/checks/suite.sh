#!/bin/bash
# usage: suite.sh <base|pkg> <name> <test file> [pytest args]; one file, foreground
set -o pipefail
S=/var/tmp/s801a_scratch; R=/home/michael/.local/state/api-agents/worktrees/20261224-141808-s801a
D=$R/docs/drafts/m1_item17_behind_s801a; t=$1; n=$2; f=$3; shift 3
exec 9>$S/lock; flock 9
source /home/michael/venvs/torch/bin/activate
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=$S/tmp U3_TEST_TMP=$S/tmp WL_SELFTEST_DIR=$S/wl_$t
unset TFM_WATCHER_HALT_PATH TFM_WATCHER_HALT_LEGACY
[ $n = lane_a ] && export GIT_DIR=/home/michael/distributed_prng_analysis/.git/worktrees/20261224-141808-s801a GIT_OPTIONAL_LOCKS=0
cd $S/$t
if [ $n = lane_a ]; then /usr/bin/time -f "peak %M KB, %e s" timeout 570 python -u $f > $S/log_${t}_$n.txt 2>&1
else /usr/bin/time -f "peak %M KB, %e s" timeout 570 python -m pytest -p no:cacheprovider -q --tb=short -rfE $f "$@" > $S/log_${t}_$n.txt 2>&1; fi
rc=$?
{ echo "== $t $n rc=$rc"; grep -E "^(FAILED|ERROR|FAIL|SUBFAILED)|passed|failed|peak" $S/log_${t}_$n.txt | grep -v RESULT_JSON | cut -c1-240 | tail -12; } | tee $D/logs/${t}_$n.txt
