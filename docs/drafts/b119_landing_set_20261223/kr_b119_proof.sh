#!/bin/bash
# kr_b119_proof.sh - builds the proof clones for B119, one per lane, and starts run_b119_proof.sh in them (s693a, 2026-12-23).
# Adapted from kr_b179_proof.sh. Run by the lead only.
# Usage: kr_b119_proof.sh [lane ...]     lanes on the Kamrui: L1 L2 L3 L4 S (default: all five); on VM101: V (default).
#   L1 to L4 run side by side, S starts when they have all ended. At most four test jobs at a time on the Kamrui, agents' jobs counted:
#   if others are running, name fewer lanes, and the rest in a second call. A lane's folders must not exist yet.
# Needs: the landing set in ~/b119_set_in (flat, with its SHA256SUMS), run_b119_proof.sh beside this script, and B35's package r3 as
# ~/b119_b35/package_b35_land.diff. B35 goes on first, unless the base commit already holds it.
#   APPLY_B35_PROPOSAL=1  also applies proposal_b35_manifest_test.diff (only after a yes: READY, FOR THE OWNER 1).
# Each clone's HEAD and branch main are put on the set's base commit, whatever main is now. Uses no git config command.
# If the base changes: BASE here, SET_BASE and the to-do hash in run_b119_proof.sh, then RUNNER_SHA here.
set -eu
R=$HOME/proofs/b119-20261223
S=$HOME/b119_set_in
M=$HOME/distributed_prng_analysis
BASE=a682fa7813b356e59945366c622e8768c6f8889a
RUNNER_SHA=30d41f4e42001a7ef2a38b70c4d213ef663e1e705a52de66417b6be28978d5c3
B35_DIFF=$HOME/b119_b35/package_b35_land.diff
B35_SHA=5761d73470317c4a3311153bca9168f663f149d87f35c83125baf3bdf3bb23f7
B35_WATCHER_SHA=fa4e92573137b0e2174efe738562457cca27b9a2e9f2bc1a245dfdd52e2edcbf
PROPOSAL=${APPLY_B35_PROPOSAL:-0}
D=docs/drafts/b119_landing_set_20261223
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
die() { echo "REFUSED $*" >&2; exit 2; }
cfg() { sha256sum < "$M/.git/config" | cut -c1-16; }
sha() { sha256sum < "$1" | cut -d' ' -f1; }

# checks, before anything is made
case "$(hostname)" in
  kamrui) PSET=kr; OK=" L1 L2 L3 L4 S "; [ $# -gt 0 ] || set -- L1 L2 L3 L4 S;;
  zeus-ubuntu*) PSET=vm; OK=" V "; [ $# -gt 0 ] || set -- V;;
  *) die "this script is for the Kamrui or VM101, this is $(hostname)";;
esac
SEEN=" "
for l in "$@"; do
  case "$OK" in *" $l "*) ;; *) die "lane $l does not belong on $(hostname)";; esac
  case "$SEEN" in *" $l "*) die "lane $l is named twice";; esac
  SEEN="$SEEN$l "
  for p in "$R/NEW_$l" "$R/OUT_$l"; do [ ! -e "$p" ] && [ ! -L "$p" ] || die "$p exists"; done
done
[ -f "$S/SHA256SUMS" ] || die "no landing set in $S"
(cd "$S" && sha256sum -c --quiet SHA256SUMS) || die "the staged set does not match its sums"
[ "$(sha "$HERE/run_b119_proof.sh")" = "$RUNNER_SHA" ] || die "run_b119_proof.sh beside this script is not the expected one"
[ -d "$M/.git" ] || die "$M/.git is not a folder"
CFG0=$(cfg)

mkdir -p "$R"
build_lane() {   # $1 = lane
  local N=$R/NEW_$1 r p missing
  git clone -q --no-hardlinks "$M" "$N"
  cd "$N"
  # remotes go only once the git folder is known to be the clone's own, not the main checkout's
  [ "$(git rev-parse --absolute-git-dir)" = "$(realpath "$N")/.git" ] || die "the git folder is not the clone's own"
  [ "$(realpath "$(git rev-parse --git-common-dir)")" = "$(realpath "$N")/.git" ] || die "the clone shares a git folder"
  for r in $(git remote); do git remote remove "$r"; done
  [ -z "$(git remote)" ] || die "a remote is left"
  git checkout -q -B main "$BASE"
  [ "$(git rev-parse HEAD)" = "$BASE" ] || die "HEAD is not the base"
  if [ -e agents/watcher_step2_pin.py ]; then echo "$1: B35 is in the base commit"
  else
    [ -f "$B35_DIFF" ] && [ "$(sha "$B35_DIFF")" = "$B35_SHA" ] || die "$B35_DIFF is absent or not B35's package r3"
    git apply "$B35_DIFF"; echo "$1: B35's package r3 applied first"
  fi
  [ "$(sha agents/watcher_agent.py)" = "$B35_WATCHER_SHA" ] || die "agents/watcher_agent.py is not B35's file"
  git apply "$S/package_b119_land.diff"
  git apply "$S/manifest_edit.diff"
  git apply "$S/tests_only_s467a.diff"
  if [ "$PROPOSAL" = 1 ]; then git apply "$S/proposal_b35_manifest_test.diff"; echo "$1: the proposed B35 test correction applied"; fi
  git apply "$S/todo_edit.diff"
  mkdir -p "$D"
  while IFS= read -r p; do
    case "$p" in "$D"/*) cp -p "$S/${p#"$D"/}" "$p";; esac
  done < "$S/landing_paths.txt"
  (cd "$D" && sha256sum -c --quiet SHA256SUMS) || die "the copied record files do not match their sums"
  missing=$(while IFS= read -r p; do [ -f "$p" ] || echo "$p"; done < "$S/landing_paths.txt")
  [ -z "$missing" ] || die "landing paths missing: $missing"
  echo "$1: status lines $(git status --short -uall | wc -l); landing paths $(wc -l < "$S/landing_paths.txt"), all present; HEAD $(git rev-parse --short HEAD); remotes [$(git remote)]"
}
for l in "$@"; do build_lane "$l"; done
[ "$(cfg)" = "$CFG0" ] || die "the main checkout's config file changed: $CFG0 -> $(cfg)"
cp -p "$HERE/run_b119_proof.sh" "$R/run_b119_proof.sh"
echo "main checkout config $CFG0 (same before and after); available MB $(awk '$1 == "MemAvailable:" {print int($2 / 1024)}' /proc/meminfo)"

cd "$R"
drive() {   # the lanes but S side by side, then S alone
  local l solo=0 pids=()
  for l in "$@"; do
    [ "$l" = S ] && { solo=1; continue; }
    PROOF_SET=$PSET PROOF_GROUPS=$l bash "$R/run_b119_proof.sh" "$R/NEW_$l" "$R/OUT_$l" "$BASE" > "$R/run_$l.out" 2>&1 < /dev/null & pids+=($!)
    sleep 15    # so that two lanes do not read the same free memory at the start
  done
  [ "${#pids[@]}" -eq 0 ] || wait "${pids[@]}" || true
  [ "$solo" = 0 ] || PROOF_SET=$PSET PROOF_GROUPS=S bash "$R/run_b119_proof.sh" "$R/NEW_S" "$R/OUT_S" "$BASE" > "$R/run_S.out" 2>&1 < /dev/null || true
  echo "DRIVER DONE $(date '+%F %T') lanes $*"
}
export -f drive
export R BASE PSET
TAGL=$(echo "$*" | tr ' ' '_')
nohup bash -c 'drive "$@"' _ "$@" > "$R/driver_$TAGL.out" 2>&1 < /dev/null &
echo $! > "$R/driver_$TAGL.pid"
sleep 80
echo "driver pid $(cat "$R/driver_$TAGL.pid") alive $(kill -0 "$(cat "$R/driver_$TAGL.pid")" 2>/dev/null && echo yes || echo no)"
for l in "$@"; do [ ! -f "$R/OUT_$l/results.txt" ] || { echo "$l:"; tail -n 2 "$R/OUT_$l/results.txt" | cut -c1-160; }; done
