#!/bin/bash
# Two lanes side by side; each lane: pytest list then script list; whole part under a 9 h hang guard (owner 13:07).
R=/home/michael/tfm_worktrees/d2proof-20261214; E=$R/logs/events.txt
lane(){ c=$1; t0=$(date +%s); echo "$(date '+%F %T') START lanes@$c" >> $E
  timeout -k 60 32400 bash -c "bash $R/logs/lane.sh $c $R/logs/suite_list.txt; bash $R/logs/lane.sh ${c} $R/logs/suite_list_scripts.txt" > $R/logs/chain_$c.out 2>&1
  echo "$(date '+%F %T') END lanes@$c rc=$? secs=$(( $(date +%s)-t0 ))" >> $E; }
echo "$(date '+%F %T') D2 PROOF START (BASE 624ebf8; NEW +package_d2.diff $(sha256sum < $R/logs/package_d2.diff | cut -c1-16))" >> $E
lane BASE & lane NEW & wait
echo "$(date '+%F %T') D2 LANES DONE" >> $E
