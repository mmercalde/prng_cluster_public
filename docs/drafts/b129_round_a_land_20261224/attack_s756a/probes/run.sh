#!/bin/bash
# run.sh LOG TREE [VAR=VALUE ...] -- command...   one process in the foreground, peak memory noted
set +u
S=$(cat /tmp/s756a_path); HERE=$(cd "$(dirname "$0")" && pwd); L=$1; T=$2; shift 2
source ~/venvs/torch/bin/activate
V=(); while [ "$1" != "--" ]; do V+=("$1"); shift; done; shift
export TREE=$S/$T TMPDIR=$S/tmp CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 PYTHONPATH=$HERE
cd "$S/$T" || exit 9
env "${V[@]}" /usr/bin/time -f "maxrss_kb=%M wall=%es" timeout 580 "$@" > "$HERE/../logs/$L.txt" 2>&1
echo "$L rc=$? $(tail -n 1 "$HERE/../logs/$L.txt")"
