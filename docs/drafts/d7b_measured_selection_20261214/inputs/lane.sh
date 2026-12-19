#!/bin/bash
# d2proof lane runner (s325a v4 adapted) (git clean of the clone before each suite; basetemp outside the clone; defer when the token budget is full). Usage: lane.sh <BASE|NEW> <listfile>
# list lines: "<weight> <kind> <path> [args...]"  kind = py (pytest, one file per process) | sc (script)
set -u
C="$1"; LIST="$2"
ROOT=/home/michael/tfm_worktrees/d2proof-20261214
CL="$ROOT/$C"; LOG="$ROOT/logs/$C"; mkdir -p "$LOG"
source ~/venvs/torch/bin/activate
export PATH="$ROOT/shim:$PATH"     # refusing ssh/scp/rsync; tests that stub them prepend their own
cd "$CL"
echo "$(date '+%F %T') LANE START pid=$$" >> "$LOG/lane_events.txt"
DEF="$LOG/deferred.txt"; : > "$DEF"; PASS=main
run_list() {
while read -r w kind path args; do
  [ -z "${w:-}" ] && continue
  case "$w" in \#*) continue;; esac
  name=$(echo "$path" | sed 's#^tests/##; s#^scripts/diagnostics/##; s#\.py$##; s#/#__#g')
  [ -n "${args:-}" ] && name="${name}__$(echo "$args" | tr -c 'A-Za-z0-9' '_' | sed 's/_*$//')"
  if [ ! -e "$path" ]; then echo "$name ABSENT" >> "$LOG/summary.txt"; continue; fi
  if [ "$PASS" = main ]; then
    python3 "$ROOT/logs/tok.py" try "$C" "$w"; trc=$?
    if [ $trc -eq 3 ]; then echo "$w $kind $path $args" >> "$DEF"; echo "$(date '+%F %T') DEFER $name w=$w" >> "$LOG/lane_events.txt"; continue; fi
  else
    python3 "$ROOT/logs/tok.py" acquire "$C" "$w"
  fi
  while :; do
    av=$(free -g | awk '/^Mem:/{print $7}')
    [ "$av" -ge 6 ] && break
    echo "$(date '+%F %T') WAIT mem avail=${av}G before $name" >> "$LOG/lane_events.txt"; sleep 20
  done
  chmod -R u+w "$CL/data" "$CL/logs" 2>/dev/null
  git -C "$CL" clean -fdxq -e 'daily3*.json' -e 'schemas/field_mappings.json' >> "$LOG/git_clean.txt" 2>&1; git -C "$CL" checkout -q -- . 2>>"$LOG/git_clean.txt"
  if [ "${C#NEW}" != "$C" ]; then
    git -C "$CL" apply "$ROOT/logs/package_d2.diff" 2>>"$LOG/git_clean.txt" || { echo "$name PKG_APPLY_FAILED" >> "$LOG/summary.txt"; python3 "$ROOT/logs/tok.py" release "$C" "$w"; continue; }
    (cd "$CL" && sha256sum --quiet -c "$ROOT/logs/SHA256SUMS_intree.txt") >> "$LOG/git_clean.txt" 2>&1 || { echo "$name PKG_HASH_FAILED" >> "$LOG/summary.txt"; python3 "$ROOT/logs/tok.py" release "$C" "$w"; continue; }
  fi
  PT="$ROOT/pt/$C/$name"; TM="$ROOT/tmpd/$C/$name"; rm -rf "$PT" "$TM"; mkdir -p "$TM" "$ROOT/pt/$C"
  echo "$name" > "$LOG/current"
  t0=$(date +%s); echo "$(date '+%F %T') START $name w=$w (avail ${av}G)" >> "$LOG/lane_events.txt"
  if [ "$kind" = py ]; then
    TMPDIR="$TM" CUDA_VISIBLE_DEVICES="" timeout 7200 python3 -B -m pytest -q -p no:cacheprovider \
      --basetemp="$PT" "$path" $args > "$LOG/$name.log" 2>&1 < /dev/null
  else
    TMPDIR="$TM" CUDA_VISIBLE_DEVICES="" timeout 7200 python3 -B -u "$path" $args \
      > "$LOG/$name.log" 2>&1 < /dev/null
  fi
  rc=$?; t1=$(date +%s)
  if [ $rc -eq 0 ]; then chmod -R u+w "$PT" "$TM" 2>/dev/null; rm -rf "$PT" "$TM"; fi
  echo "" > "$LOG/current"
  python3 "$ROOT/logs/tok.py" release "$C" "$w"
  tl=$(tail -n 1 "$LOG/$name.log" | cut -c1-160)
  echo "$name rc=$rc secs=$((t1-t0)) | $tl" >> "$LOG/summary.txt"
  echo "$(date '+%F %T') END $name rc=$rc secs=$((t1-t0))" >> "$LOG/lane_events.txt"
done < "$1"
}
run_list "$LIST"
PASS=deferred; cp "$DEF" "$LOG/deferred_run.txt"
echo "$(date '+%F %T') DEFERRED PASS ($(grep -c . "$DEF") suites)" >> "$LOG/lane_events.txt"
run_list "$LOG/deferred_run.txt"
echo "$(date '+%F %T') LANE DONE" >> "$LOG/lane_events.txt"
