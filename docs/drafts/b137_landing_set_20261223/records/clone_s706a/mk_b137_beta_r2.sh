#!/usr/bin/env bash
# mk_b137_beta_r2.sh (s706a, 2026-12-23): build the Beta review clone for X-B137-DEAD-RIG R2:
#   ~/tfm_worktrees/b137-beta-r2-20261223 on VM101, HEAD d1ec02e (detached; the request's
#   "Base: built on d1ec02e..."), no remote, package_b137_r4c.diff applied and not committed, and
#   the folder docs/drafts/b137_r4c_20261223/ the request sends Beta to.
# The request as delivered names no review clone; fix_request_X-B137-DEAD-RIG.py adds the
# sentence that names this one. Run by the lead, as michael, on VM101. It commits nothing,
# pushes nothing, starts no pipeline step and uses no network (clone from the local main).
#
#   bash mk_b137_beta_r2.sh                  build the clone
#   bash mk_b137_beta_r2.sh --dry-tree DIR   the same layout in DIR from `git archive` (no clone;
#                                            DIR must not exist; for checking this script only)
#
# Source: ~/tfm_inbox/kr/s672a/docs/drafts/b137_r4c_20261223/, copied whole (59 files and its
# SHA256SUMS; equal, file for file, to the lead's inputs b137/r4c/). It includes s672a's unsent
# draft request X-B137-DEAD-RIG_R2_ALPHA_REVIEW_REQUEST_DRAFT_r4c.md; set DROP_DRAFT=1 to leave
# that one file out (the folder's SHA256SUMS then reports it missing, and this script allows that).
# Files git ignores: the folder's logs/ (54 files, `logs/` at any depth) are copied as plain files,
# as the R2 transport clone held its ignored round*_gate.log files: present on disk, hidden from
# `git status`. The B137 R1 clone had no ignored files.
set -euo pipefail
export LC_ALL=C

MAIN=${TFM_MAIN:-$HOME/distributed_prng_analysis}
C=$HOME/tfm_worktrees/b137-beta-r2-20261223
BASE=d1ec02ecf90452ad57f00c345e705af469f375f8
SRC=$HOME/tfm_inbox/kr/s672a/docs/drafts/b137_r4c_20261223
DST=docs/drafts/b137_r4c_20261223
SUMS_SHA=99b9b036fc450a5383762eb86dd8e1a32f2cf8638c997f0cb37797bcfbfbc781
PKG_SHA=cc710ad8cab50877f1cca5b5f62d83a2c7a1f650d3fd5ae97431e30795e88df1
DRAFT=X-B137-DEAD-RIG_R2_ALPHA_REVIEW_REQUEST_DRAFT_r4c.md
DROP_DRAFT=${DROP_DRAFT:-0}

# path | sha256 | lines | where the request names it
CHECKS="$DST/package_b137_r4c.diff|$PKG_SHA|5784|request:68-70 (sha256 given at :70)
$DST/r4c_only.diff|3e675aacb01334c346bab612b8778088d8cb27beb14071e84ca8b57326c72552|314|request:68, :70
$DST/READY_b137_r4c.md|32f83e01eb382256ca6dca9c80292a2e3818b6ab3ba6e1aa52f43ebd87e8d6a4|159|request:68, :298, :299"
# The package's code and test files with the sums s672a recorded (logs/code_under_test.sha256),
# and the line counts the request states for the two scripts (request :81, :134).
CODE="run_step3_full_scoring.sh|bfd4823800e2d947020753bcea723efabf74f14dfe26653c1ae04f946723fe48|1650|request:134; code_under_test.sha256
run_scorer_meta_optimizer.sh|94a804e0d1432f283470a6b765131eb1fff4db06fe042ab33b7a40724794328e|639|request:81; code_under_test.sha256
tests/test_b137_fix_r4.py|76961e371b660ea301279e0662d42ca20d21286192f00a5f51fbc966d8380480|-|code_under_test.sha256
tests/test_b137_fix_r4b.py|504468e69fabeb9320bc09fdbc5a00e4af3f5a03796d676d7a5f3754f30a5f5d|-|code_under_test.sha256
tests/test_b137_fix_r4c.py|65853ce2c085b84e413c7f03e1c3fb0a17eb569d42b40fa3aa8ec14f71c4b457|-|code_under_test.sha256"

die() { echo "REFUSED: $*"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
lines() { wc -l < "$1" | tr -d ' '; }

DRY=""
if [ "${1:-}" = "--dry-tree" ]; then DRY=${2:?--dry-tree needs a folder}; C=$DRY; fi
[ "$(id -un)" = michael ] || die "run as michael, not $(id -un)"
[ ! -e "$C" ] && [ ! -L "$C" ] || die "$C exists; nothing done"

# ---- 0. sources, before anything is made ----
[ "$(sha "$SRC/SHA256SUMS")" = "$SUMS_SHA" ] || die "sha256 of $SRC/SHA256SUMS"
( cd "$SRC" && sha256sum -c --quiet SHA256SUMS ) || die "$SRC does not match its SHA256SUMS"
[ "$(sha "$SRC/package_b137_r4c.diff")" = "$PKG_SHA" ] || die "package sha256 is not the request's"
git -C "$MAIN" cat-file -e "$BASE^{commit}" || die "$BASE is not in $MAIN"
[ "$(git -C "$MAIN" show "$BASE:run_step3_full_scoring.sh" | wc -l)" -eq 1566 ] || die "run_step3_full_scoring.sh on $BASE is not 1566 lines (request :134)"
echo "sources: folder, its SHA256SUMS and the package checked by sha256"

# ---- 1. the clone ----
if [ -z "$DRY" ]; then
  git clone -q --no-hardlinks "$MAIN" "$C"
  git -C "$C" checkout -q --detach "$BASE"
  git -C "$C" remote remove origin
else
  mkdir -p "$C"; git -C "$MAIN" archive "$BASE" | tar -x -C "$C"
fi

# ---- 2. the package (not committed) ----
( cd "$C" && git apply "$SRC/package_b137_r4c.diff" )

# ---- 3. the folder ----
[ ! -e "$C/$DST" ] || die "$DST exists on $BASE"
mkdir -p "$C/docs/drafts"; cp -r "$SRC" "$C/$DST"
if [ "$DROP_DRAFT" = 1 ]; then rm -f "$C/$DST/$DRAFT"; fi
if [ "$DROP_DRAFT" = 1 ]; then
  ( cd "$C/$DST" && grep -v " ./$DRAFT\$" SHA256SUMS | sha256sum -c --quiet - ) || die "$DST does not match its SHA256SUMS"
else
  ( cd "$C/$DST" && sha256sum -c --quiet SHA256SUMS ) || die "$DST does not match its SHA256SUMS"
fi

# ---- 4. the check ----
bad=0; n=0
while IFS='|' read -r p s want where; do
  n=$((n+1))
  if [ ! -f "$C/$p" ]; then echo "MISSING  $p  ($where)"; bad=$((bad+1)); continue; fi
  got=$(sha "$C/$p"); gl=$(lines "$C/$p")
  if [ "$got" = "$s" ] && { [ "$want" = - ] || [ "$gl" = "$want" ]; }; then echo "ok       $p  $gl lines  ${s:0:16}  ($where)"
  else echo "WRONG    $p  sha256 ${got:0:16} want ${s:0:16}, lines $gl want $want  ($where)"; bad=$((bad+1)); fi
done <<< "$CHECKS
$CODE"
if [ -z "$DRY" ]; then
  h=$(git -C "$C" rev-parse HEAD); r=$(git -C "$C" remote | wc -l)
  [ "$h" = "$BASE" ] && echo "ok       HEAD $h (detached)" || { echo "WRONG    HEAD $h, want $BASE"; bad=$((bad+1)); }
  [ "$r" -eq 0 ] && echo "ok       no remote" || { echo "WRONG    $r remote(s)"; bad=$((bad+1)); }
  m=$(git -C "$C" diff --name-only | wc -l)
  [ "$m" -eq 10 ] && echo "ok       10 tracked files changed by the package (and 10 new), not committed" || { echo "WRONG    $m tracked files changed, want 10"; bad=$((bad+1)); }
  ig=$(git -C "$C" check-ignore "$DST/logs/SUMMARY" || true)
  echo "info     $DST/logs/ is git-ignored (${ig:+yes}${ig:-no}); its $(find "$C/$DST/logs" -type f | wc -l) files are present on disk"
fi
echo "checked $n files; $bad wrong or missing"
if [ "$bad" -eq 0 ]; then echo "CLONE OK"; else echo "CLONE NOT OK"; exit 2; fi
