#!/bin/bash
# suites_s691a.sh SCRATCH OUT : one test file at a time, one process at a time, inside the job's 4 GB limit
T=$1; O=$2; PY=~/venvs/torch/bin/python3; export TMPDIR=$T/tmp; : > $O/SUMMARY
one() { cd $T/$1; s=$SECONDS; $PY -B -m pytest -q -p no:cacheprovider --tb=line --basetemp=$T/bt/x tests/$2.py > $O/$1__$2.log 2>&1; r=$?; echo "$1 | $2 | rc $r | $(tail -1 $O/$1__$2.log) | $((SECONDS-s))s" >> $O/SUMMARY; rm -rf $T/bt/x; }
scr() { cd $T/$1; s=$SECONDS; $PY -B tests/$2.py > $O/$1__$2.log 2>&1; echo "$1 | $2 | rc $? | $(tail -1 $O/$1__$2.log) | $((SECONDS-s))s" >> $O/SUMMARY; }
for t in plain pkg; do scr $t test_step2_recheck_inputs_s109f; done
for f in r4c r4b r4; do one plain test_b137_fix_$f; done
for f in r4c r4b; do one r4b test_b137_fix_$f; done
for f in r4c r4b r4; do one pkg test_b137_fix_$f; done
one r4b test_b137_fix_r4
echo ALLDONE >> $O/SUMMARY
