#!/bin/bash
# run_nw_proof.sh - owner-notice writer landing targeted proof, NEW only (s602a, 2026-12-23). Adapted from
# docs/drafts/u0_label_fix_20261222/run_u0label_proof.sh (s539a); the job table, guards and summary are this package's.
# Starts only on the owner's yes. The list and each line's run form: PROOF_LIST_NW.md (same folder).
# BASE results come from the main-sha cache (proof routine item 2).
#
# Usage: run_nw_proof.sh NEW_ROOT OUT BASE_SHA
#   NEW_ROOT  a clone of main with the landing tree in it (package_nw_land.diff and todo_edit.diff applied,
#             uncommitted, or as one local never-pushed commit on BASE_SHA). Never the main checkout.
#   OUT       logs, exit codes, basetemps, TMPDIRs, self-test folders and the network shim. Not under /tmp, /var/tmp
#             or /dev/shm; not inside any git work tree (test_switch_check refuses a fixture root there).
#             At most 47 characters: two package tests bind a Unix socket under TMPDIR, and a socket path ends at 107.
#   BASE_SHA  the full sha of main the landing set was made for (aafa0c09e7b9eacc56762ff55225ef9f1540bbb7). It must be an
#             ancestor of NEW_ROOT's HEAD. It is the --base of todo_landing_check.
# Each file runs in its own process, in its checked form, one at a time. Files that read the clone's git status, start
# many children or run LightGBM run last (phase 2). One log and one exit code per file;
# OUT/SUMMARY.md holds the table. Optional: PROOF_GROUPS="A B C" (default all three), GUARD=7200 (seconds per file).
# Memory (CLAUDE.md section 3a): state free memory first. Do not put this runner under a memory scope of its own: it puts
# each file in its own scope (systemd-run --user --scope, MemoryMax=4G, no swap) and waits for 6144 MB available before
# each file. On SER8 ~/tfm_proofs/capjob.sh applies.
# STOPPED-MEMORY = the scope's memory.events counted an oom_kill. Not a pass, not a red, not retried here. Tell the owner at
# once (file name and peak); that file may be rerun on VM101 alone, never on the Kamrui with a higher limit.
# NO-RECORD = the scope left no memory record (it did not start, had no 4G limit, or was lost). Not a pass either.
set -u
NEW_ROOT=${1:?NEW_ROOT}; OUT=${2:?OUT}; BASE_SHA=${3:?BASE_SHA}
GROUPS_SEL=${PROOF_GROUPS:-A B C}; GUARD=${GUARD:-7200}
BRIEF_BASE=aafa0c09e7b9eacc56762ff55225ef9f1540bbb7
MAIN=$HOME/distributed_prng_analysis
VENV=$HOME/venvs/torch
ab() { echo "ABORT $*" >&2; exit 1; }

# --- guards, all before anything is created ----------------------------------------------------------------------
[ "$BASE_SHA" = "$BRIEF_BASE" ] || ab "BASE_SHA $BASE_SHA is not the landing set's base $BRIEF_BASE"
MAINR=$(realpath -e "$MAIN" 2>/dev/null || echo "$MAIN")
NEW_ROOT=$(realpath -e "$NEW_ROOT") || ab "NEW_ROOT does not exist"
case "$NEW_ROOT/" in "$MAINR"/*) ab "NEW_ROOT is the main checkout or inside it: $NEW_ROOT";; esac
[ "$(git -C "$NEW_ROOT" rev-parse --show-toplevel 2>/dev/null)" = "$NEW_ROOT" ] || ab "not the top of a git work tree: $NEW_ROOT"
git -C "$NEW_ROOT" cat-file -e "${BASE_SHA}^{commit}" 2>/dev/null || ab "BASE_SHA not in NEW_ROOT"
git -C "$NEW_ROOT" merge-base --is-ancestor "$BASE_SHA" HEAD || ab "BASE_SHA is not an ancestor of NEW_ROOT HEAD"
# The landing files, by hash (READY_nw_land.md, "The package"). staged_label.py is main's, unchanged since e461323.
chk() { [ "$(sha256sum < "$NEW_ROOT/$1" 2>/dev/null | cut -d' ' -f1)" = "$2" ] || ab "$1 absent or not the landing file (want $2)"; }
chk utils/owner_notice.py 368aff6c87d3cb435d9d29e7344d3254b100a3e30c8d40a8a985af8ff158f4b3
chk tests/test_owner_notice.py b7733c3f5ebdef700fcb1696a1a5a8e01621ed02b9ff0831b3a9955488bcb84a
chk tests/test_owner_notice_attack_s572a.py 8dbaf6471662de50b76a4a8a9208caf0c7f130775572d0ee58677c1d825e9b3a
chk tests/test_owner_notice_attack_s581a.py d23a5024892823f098580459174b3b601cff063ea4df74606800b29f5d29a9dc
chk utils/staged_label.py 96e9c1d0589e0764dbc01bd4ef5f5f9df9f87ee1a0818105aa81a682a78690f3
# The to-do edit is todo_edit.diff. Without it todo_landing_check fails on a code landing: say so, do not stop.
TODO_NOTE="docs/TODO_CONSOLIDATED.md changed against BASE in NEW_ROOT"
git -C "$NEW_ROOT" diff --quiet "$BASE_SHA" -- docs/TODO_CONSOLIDATED.md 2>/dev/null && \
  TODO_NOTE="WARNING: docs/TODO_CONSOLIDATED.md is unchanged against BASE in NEW_ROOT (todo_edit.diff not applied)"
echo "$TODO_NOTE" >&2
OUT=$(realpath -m "$OUT")
case "$OUT/" in /tmp/*|/var/tmp/*|/dev/shm/*) ab "OUT is under a tmp root: $OUT";; esac
case "$OUT/" in "$MAINR"/*|"$NEW_ROOT"/*) ab "OUT is inside a work tree: $OUT";; esac
ANC=$OUT; while [ ! -e "$ANC" ]; do ANC=$(dirname "$ANC"); done
git -C "$ANC" rev-parse --show-toplevel >/dev/null 2>&1 && ab "OUT is inside a git work tree: $OUT"
[ "${#OUT}" -le 47 ] || ab "OUT is ${#OUT} characters, 47 at most (Unix socket paths in the package's tests): $OUT"
[ -e "$OUT/SUMMARY.md" ] && ab "OUT already holds a run; use a new OUT"
[ -x "$VENV/bin/python3" ] || ab "no venv at $VENV"

mkdir -p "$OUT/logs" "$OUT/rc" "$OUT/pt" "$OUT/t" "$OUT/st" "$OUT/shim" "$OUT/fixtures" "$OUT/mem" || ab "mkdir OUT"
for t in ssh scp rsync; do printf '#!/bin/sh\necho "proof shim: %s refused" >&2\nexit 126\n' "$t" > "$OUT/shim/$t"; chmod +x "$OUT/shim/$t"; done
git -C "$NEW_ROOT" rev-parse HEAD > "$OUT/NEW_HEAD.txt"
git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_before.txt"
sha256sum "$0" > "$OUT/runner.sha256"

# --- the job table: group|form|solo|file|args  (form: py = pytest, sc = script) ----------------------------------
# solo=1: phase 2, run last. @OUTF@ = this file's own folder under OUT; @BASE@ = BASE_SHA; @NEW@ = NEW_ROOT.
JOBS=$(cat <<'EOF'
A|py|0|tests/test_owner_notice.py|
A|py|0|tests/test_owner_notice_attack_s572a.py|
A|py|0|tests/test_owner_notice_attack_s581a.py|
A|py|0|tests/test_staged_label_u0.py|
A|py|0|tests/test_staged_label_attack_s526a.py|
B|sc|0|scripts/todo_landing_check.py|--base @BASE@ --include-untracked
B|py|0|tests/test_why_report_flags.py|
B|py|0|tests/test_switch_check.py|
B|py|0|tests/test_registry_repair.py|
B|py|0|tests/test_registry_ll_register.py|
B|py|0|tests/test_b39_s149_no_alias_write.py|
B|py|0|tests/test_b106_finalizer_alias_guard.py|
B|py|0|tests/test_b107_trial_end_flush.py|
B|py|0|tests/test_step23_auto_proof.py|
B|py|0|tests/test_watcher_dispatch_nollm_notify.py|
B|py|0|tests/test_watcher_retries_zero_r18.py|
B|py|1|tests/test_benching_switch.py|
B|py|0|tests/test_r19_score_carryover.py|
B|py|0|tests/test_walk_forward_gate_core.py|
C|py|0|tests/test_b136_step5_all_families_failed.py|
C|py|0|tests/test_proof_select.py|
C|py|0|tests/test_proof_select_measured.py|
C|sc|1|tests/test_s81b_stale_chunk_off.py|--out @NEW@/logs/proof_nw/s81b
C|sc|0|tests/test_selfplay_trend_record.py|
C|sc|1|tests/test_step3_stale_chunk_repro.py|--out logs/proof_nw/step3_stale_chunk_repro
C|py|1|tests/test_step6_open_items_h2_s5_a6.py|
C|py|0|tests/test_todo_landing_check.py|
EOF
)

# Runs inside the file's scope: checks the limit, runs the command, then reads the scope's counters before the scope ends.
in_scope() {   # $1 = record file; the rest = the command
  local rec=$1 cg rc ok pk; shift
  cg=/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup)
  if [ "$(cat "$cg/memory.max" 2>/dev/null)" != 4294967296 ]; then
    echo "in_scope: no 4G limit on $cg; the file was not run"; return 97; fi
  "$@"; rc=$?
  ok=$(awk '$1 == "oom_kill" {print $2}' "$cg/memory.events")
  pk=$(cat "$cg/memory.peak" 2>/dev/null)
  echo "${ok:-unknown} ${pk:-unknown}" > "$rec"
  return "$rc"
}
export -f in_scope

wait_mem() {   # $1 = file; returns when at least 6144 MB is available
  local mb said=0
  while :; do
    mb=$(awk '$1 == "MemAvailable:" {print int($2 / 1024)}' /proc/meminfo)
    [ "${mb:-0}" -ge 6144 ] && break
    [ "$said" = 0 ] && echo "$(date '+%F %T') WAIT $1: ${mb:-?} MB available, 6144 needed" | tee -a "$OUT/events.txt" >&2
    said=1; sleep 10
  done
  echo "$(date '+%F %T') MEM $1: $mb MB available before the start" >> "$OUT/events.txt"
}
export -f wait_mem

run_one() {   # $1 = one job line
  local line=$1 grp form solo file args nm lg rc t0 s st ok pk td
  local scope=(systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 bash -c 'in_scope "$@"' _)
  IFS='|' read -r grp form solo file args <<< "$line"
  nm=$(echo "$file" | sed -E 's#^(tests|scripts)/##; s#\.py$##; s#/#__#g')
  [ "$form" = sc ] && nm="${nm}__sc"
  lg="$OUT/logs/$nm.log"; st="$OUT/st/$nm"
  td="$OUT/t/$(printf '%s' "$nm" | cksum | cut -d' ' -f1)"   # this file's TMPDIR: at most 10 characters, not the file name
  args=${args//@BASE@/$BASE_SHA}; args=${args//@NEW@/$NEW_ROOT}; args=${args//@OUTF@/$st}
  if [ ! -f "$NEW_ROOT/$file" ]; then echo ABSENT > "$OUT/rc/$nm.rc"; echo "ABSENT $file" > "$lg"
    printf '%s|%s|%s|%s|%s|%s|%s|%s\n' "$grp" "$form" "$file" ABSENT 0 "$nm" - "file absent" >> "$OUT/results.txt"; return 0; fi
  rm -rf "$OUT/pt/$nm" "$td" "$st"; mkdir -p "$td" "$st"
  wait_mem "$file"
  t0=$(date +%s)
  (
    cd "$NEW_ROOT" || exit 98
    # shellcheck disable=SC1091
    set +u; . "$VENV/bin/activate"
    export PATH="$OUT/shim:$PATH" TMPDIR="$td"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
    export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
    unset OWNER_NOTICE_ROOT TFM_REPO S572A_FULL S526A_UNIT_ROOT
    [ "$file" = tests/test_switch_check.py ] && export E2E_SELFTEST_DIR="$OUT/fixtures/switch_check_run"
    if [ "$form" = py ]; then
      # shellcheck disable=SC2086
      exec "${scope[@]}" "$OUT/mem/$nm.txt" timeout -k 30 "$GUARD" python3 -B -m pytest -q -p no:cacheprovider --basetemp="$OUT/pt/$nm" "$file" $args
    else
      # shellcheck disable=SC2086
      exec "${scope[@]}" "$OUT/mem/$nm.txt" timeout -k 30 "$GUARD" python3 -B -u "$file" $args
    fi
  ) > "$lg" 2>&1 < /dev/null
  rc=$?
  s=$(( $(date +%s) - t0 ))
  ok=unknown; pk=unknown
  [ -f "$OUT/mem/$nm.txt" ] && read -r ok pk < "$OUT/mem/$nm.txt"
  if [ "$ok" = unknown ]; then
    echo "NO-RECORD $file: no memory record from the scope (rc $rc)" >&2; rc="NO-RECORD(rc $rc)"
  elif [ "$ok" != 0 ]; then
    echo "STOPPED-MEMORY $file: peak $pk bytes, oom_kill $ok (rc $rc). Tell the owner; not retried." >&2; rc=STOPPED-MEMORY
  fi
  echo "$rc" > "$OUT/rc/$nm.rc"
  printf '%s|%s|%s|%s|%s|%s|%s|%s\n' "$grp" "$form" "$file" "$rc" "$s" "$nm" "$pk" \
    "$(tail -n 1 "$lg" 2>/dev/null | tr '|' '/' | cut -c1-150)" >> "$OUT/results.txt"
  echo "$(date '+%F %T') END $nm rc=$rc secs=$s oom_kill=$ok peak=$pk" >> "$OUT/events.txt"
}
export -f run_one
export OUT NEW_ROOT BASE_SHA GUARD VENV

sel() {   # $1 = solo flag; prints the selected job lines
  local line g
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    g=${line%%|*}
    case " $GROUPS_SEL " in *" $g "*) ;; *) continue;; esac
    [ "$(echo "$line" | cut -d'|' -f3)" = "$1" ] && echo "$line"
  done <<< "$JOBS"
}

echo "$(date '+%F %T') START new=$(cut -c1-12 "$OUT/NEW_HEAD.txt") base=$BASE_SHA groups='$GROUPS_SEL' guard=$GUARD" >> "$OUT/events.txt"
# Phase 1: one at a time.
sel 0 | tr '\n' '\0' | xargs -0 -P 1 -I{} bash -c 'run_one "$1"' _ {}
# Phase 2: one at a time, last.
sel 1 | while IFS= read -r line; do run_one "$line"; done

git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_after.txt"
{
  echo "# Owner-notice writer landing proof, NEW only (run_nw_proof.sh)"
  echo
  echo "NEW_ROOT \`$NEW_ROOT\`, HEAD \`$(cat "$OUT/NEW_HEAD.txt")\`; base \`$BASE_SHA\`; groups $GROUPS_SEL."
  echo "NEW git status before/after: $(cmp -s "$OUT/new_status_before.txt" "$OUT/new_status_after.txt" && echo same || echo DIFFERENT)."
  echo "$TODO_NOTE."
  echo
  echo "| Group | Form | File | rc | Seconds | Peak bytes | Last log line |"
  echo "|---|---|---|---|---|---|---|"
  sort -t'|' -k1,1 -k3,3 "$OUT/results.txt" | while IFS='|' read -r g f p rc s nm pk last; do
    echo "| $g | $f | \`$p\` | $rc | $s | $pk | $last |"
  done
  echo
  echo "STOPPED-MEMORY (not a pass, not a red, not retried): $(awk -F'|' '$4 == "STOPPED-MEMORY" {printf "%s(peak %s bytes) ", $3, $7}' "$OUT/results.txt")"
  echo "Not zero: $(awk -F'|' '$4 != 0 && $4 != "STOPPED-MEMORY" {printf "%s(rc %s) ", $3, $4}' "$OUT/results.txt")"
  echo "Known reds on main (compare with the BASE cache): tests/test_registry_ll_register.py::test_ll_argv_behaviour;"
  echo "tests/test_step23_auto_proof.py is host-dependent (red off VM101: the committed rig map names VM101's host name)."
  echo "Package files, as measured by s602a on VM101: test_owner_notice 23 passed; s572a 18 passed, 1 xfailed (F9);"
  echo "s581a 19 passed, 2 xfailed (A2, A4)."
} > "$OUT/SUMMARY.md"
echo "$(date '+%F %T') DONE" >> "$OUT/events.txt"
cat "$OUT/SUMMARY.md"
