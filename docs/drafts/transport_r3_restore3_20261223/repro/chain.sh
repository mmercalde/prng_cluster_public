#!/bin/bash
# one process after another inside this job's own 4 GB cap, loopback guard on. argv: SCRATCH OUT
S=$1; D=$2; P=~/venvs/torch/bin/python; export S665_NETLOG=$S/net.txt PYTHONPATH=$S/guard PYTHONDONTWRITEBYTECODE=1
go(){ l=$D/logs/$1.txt; shift; t=$SECONDS; echo "\$ python $*" > $l; $P "$@" >> $l 2>&1; r=$?; echo "rc=$r secs=$((SECONDS-t))" >> $l; echo "$(basename $l) rc=$r secs=$((SECONDS-t))"; }
cd $S/new; T=tests/test_scraper_fetch_transport
go main $T.py; go s536a ${T}_attack_s536a.py; go s545a ${T}_attack_s545a.py; go s553a ${T}_attack_s553a.py
go rec_s579a_r5 docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py; go rec_s597a docs/drafts/fetch_transport_20261222/tests_s597a.py; go rec_s587a docs/drafts/fetch_transport_attack6_20261222/tests_s587a.py
go runner_all ${T}_mutants.py
go s565a ${T}_attack_s565a.py
go cases $D/repro/cases.py $S
echo chain done
