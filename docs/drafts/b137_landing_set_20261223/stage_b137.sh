#!/usr/bin/env bash
# stage_b137.sh (s723a, 2026-12-23). The finisher reads it and runs it on VM101 as michael, from the folder it sits in
# (docs/drafts/b137_landing_set_20261223/ of s723a's worktree, or a byte-equal copy). Not run by s723a: `bash -n` only.
#
# Stages B137's landing set (READY_b137_land.md, in this folder) on main's HEAD, read at run time:
#   ~/tfm_worktrees/b137-land-20261223/ = main at HEAD + package_b137_land.diff (20 files, 10 new) + todo_edit.diff
#   + the six tracked files of docs/drafts/b137_r4c_20261223/ (from ~/tfm_inbox/kr, by sha256) + this whole folder.
#
#   bash stage_b137.sh                      stage and check
#   bash stage_b137.sh --dry-tree DIR REPO  build the same layout in DIR from REPO's HEAD (DIR must not exist), to check
#                                           this script: no clone, no pid check, kr records missing here are counted and
#                                           not fatal, no landing command
#
# It never commits, pushes, lands, starts a run or runs a test suite. For the dry run it makes a `git clone --shared` of main
# in a scratch folder and removes that clone's remote at once; it changes nothing in main and removes nothing it staged.
# Exit 0: every check passed. Exit 3: refused, or a check failed (the reason is printed).
#
# Two landings, in this order (READY_b137_land.md, "Landing"): (1) owner_land.py --worktree with the paths of
# landing_paths.txt; (2) agent_manifests/full_scoring.json by the owner by hand (owner_land.py refuses agent_manifests/,
# scripts/owner_land.py:87). Between (1) and (2) one test is red on main: tests/test_b137_fix_r2.py::test_margin_is_registered
# reads the manifest key (:92-93). Land (2) right after (1).
set -euo pipefail
export LC_ALL=C
umask 022

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MAIN=/home/michael/distributed_prng_analysis
NAME=b137-land-20261223
STAGE=/home/michael/tfm_worktrees/$NAME
DRY=/home/michael/s723a_dry/b137
KR=/home/michael/tfm_inbox/kr
LS=docs/drafts/b137_landing_set_20261223
TODO=docs/TODO_CONSOLIDATED.md
HAND=agent_manifests/full_scoring.json
REPLY=docs/exchange/from_beta/X-B137-DEAD-RIG_R2_BETA_REVIEW.md
REPLY_SHA=d9d75f60c5acf661406b877a14863978ec7fa4bf5afa15bc6f79a788c86da3ef
PKG_SHA=cc710ad8cab50877f1cca5b5f62d83a2c7a1f650d3fd5ae97431e30795e88df1
TODO_BASE_SHA=604638f762ccbaca321777acc2c4c891d7840a59bb614d32717b1ea8c1272c04   # docs/TODO_CONSOLIDATED.md at ea7e1b2
NPATHS=133
MSG="B137 (the dead-rig re-score, Steps 2 and 3): 19 of the 20 files of docs/drafts/b137_r4c_20261223/package_b137_r4c.diff, as Beta read it in X-B137-DEAD-RIG R2 (no LIVE objection); agent_manifests/full_scoring.json follows by hand; records and limits in docs/drafts/b137_landing_set_20261223; rows B137 and B135 DONE; new rows B208, B219, B220 and B221; row B145 noted (item 36 question 0: (a), nothing built)"
HAND_MSG="B137: agent_manifests/full_scoring.json, the rescore_margin_s key (null), landed by hand after the B137 landing (owner_land.py refuses agent_manifests/)"

die() { echo "REFUSED: $*" >&2; exit 3; }
FAIL=0
bad() { echo "CHECK FAILED: $*"; FAIL=1; }
sha() { sha256sum < "$1" | cut -c1-64; }
# inlist WORD LIST: LIST is newline-separated; no pipe into grep -q (pipefail can turn a match into a failure)
inlist() { case $'\n'"$2"$'\n' in *$'\n'"$1"$'\n'*) return 0;; esac; return 1; }

DT=0
if [ "${1:-}" = "--dry-tree" ]; then
  [ $# -eq 3 ] || die "--dry-tree needs DIR and REPO"
  DT=1; STAGE=$2; MAIN=$3
elif [ $# -ne 0 ]; then die "unknown argument $1"; fi

# ---- 0. refusals before anything is made ----------------------------------------------------------------------
[ "$(id -un)" = michael ] || die "run as michael"
(cd "$HERE" && sha256sum -c --quiet SHA256SUMS) || die "this folder ($HERE) does not match its SHA256SUMS"
[ "$(sha "$HERE/package_b137_land.diff")" = "$PKG_SHA" ] || die "package_b137_land.diff is not the package Beta read (sha256 $PKG_SHA)"
BASE=$(git -C "$MAIN" rev-parse HEAD)
if [ $DT -eq 0 ]; then
  [ "$(git -C "$MAIN" symbolic-ref -q --short HEAD || true)" = main ] || die "main checkout is not on branch main"
  [ -z "$(git -C "$MAIN" status --porcelain --untracked-files=all)" ] || die "main is not clean (git status --porcelain is not empty)"
  [ ! -e "$DRY" ] || die "$DRY already exists; look at it and remove it by hand first"
fi
[ ! -e "$STAGE" ] || die "$STAGE already exists; look at it and remove it by hand first"
mapfile -t PATHS < "$HERE/landing_paths.txt"
[ "${#PATHS[@]}" -eq $NPATHS ] || die "landing_paths.txt has ${#PATHS[@]} paths, not $NPATHS"
[ "$(printf '%s\n' "${PATHS[@]}" | sort -u | wc -l)" -eq $NPATHS ] || die "landing_paths.txt names a path twice"
inlist "$HAND" "$(printf '%s\n' "${PATHS[@]}")" && die "landing_paths.txt names $HAND; the owner lands it by hand"
git -C "$MAIN" cat-file -e "$BASE:$HAND" || die "$HAND is not on main"
# a path the package modifies must be on main; a new one must not be
NEWP=$(grep -A1 '^diff --git ' "$HERE/package_b137_land.diff" | grep -B1 '^new file mode' | sed -n 's#^diff --git a/\([^ ]*\) b/.*#\1#p')
for p in "${PATHS[@]}" "$HAND"; do
  if inlist "$p" "$NEWP"; then
    git -C "$MAIN" cat-file -e "$BASE:$p" 2>/dev/null && die "$p (new in the package) is already on main"
  elif grep -qxF -- "diff --git a/$p b/$p" "$HERE/package_b137_land.diff" || [ "$p" = "$TODO" ]; then
    git -C "$MAIN" cat-file -e "$BASE:$p" || die "$p is not on main"
  elif git -C "$MAIN" cat-file -e "$BASE:$p" 2>/dev/null; then die "$p is already on main"; fi
done
# the to-do edit is a diff made on ea7e1b2's list; it applies only to those bytes
TODO_NOW=$(git -C "$MAIN" show "$BASE:$TODO" | sha256sum | cut -c1-64)
[ "$TODO_NOW" = "$TODO_BASE_SHA" ] || die "$TODO on $BASE is not the list todo_edit.diff was made on (sha256 $TODO_NOW, want $TODO_BASE_SHA). Something changed the list since ea7e1b2 (the transport set, if it landed first, does). Refit todo_edit.diff by hand on this HEAD and update TODO_BASE_SHA, SHA256SUMS and READY"
# the new rows' numbers must still be free on main
for r in B208 B219 B220 B221; do
  [ -z "$(git -C "$MAIN" grep -n -E "^\| $r " "$BASE" -- "$TODO" || true)" ] || die "row $r already exists in $TODO"
done
echo "base: $BASE"
echo "the last six commits on main:"
git -C "$MAIN" log -6 --format='  %h %s' "$BASE" | cut -c1-170
# Beta's round 2 reply and the relay's deferred line must be on main: the rows and the record cite them
if [ "$(git -C "$MAIN" show "$BASE:$REPLY" 2>/dev/null | sha256sum | cut -c1-64)" != "$REPLY_SHA" ]; then
  die "$REPLY is not on main with the bytes s723a read (sha256 $REPLY_SHA)"
fi
[ "$(git -C "$MAIN" show "$BASE:docs/exchange/DEFERRED.md" | grep -cE '^\| X-B137-DEAD-RIG \| R2 \| Additional finding 2')" -eq 1 ] \
  || bad "docs/exchange/DEFERRED.md does not hold the R2 line for additional finding 2 (row B221 cites :73)"

TMPD=$(mktemp -d)
trap 'rm -rf "$TMPD"' EXIT

# ---- 1. the records: each one's source, checked by sha256 before anything is staged ------------------------------
: > "$TMPD/plan"      # path on main <TAB> source file
MISS=0
while IFS=$'\t' read -r orig path want src; do
  case "$orig" in '#'*) continue;; esac
  if [ "$src" = "in this set" ]; then
    case "$path" in "$LS"/*) f=$HERE/${path#"$LS"/};; *) die "RECORDS.tsv: $path is 'in this set' but not under $LS";; esac
  else f=$KR/$src; fi
  if [ ! -f "$f" ]; then
    [ $DT -eq 1 ] || die "record source missing: $f"
    MISS=$((MISS+1)); echo "dry tree, record only on VM101: $path"; continue
  fi
  [ "$(sha "$f")" = "$want" ] || die "record source has another sha256: $f"
  case "$path" in "$LS"/*) ;; *) printf '%s\t%s\n' "$path" "$f" >> "$TMPD/plan";; esac
done < "$HERE/RECORDS.tsv"
# this whole folder lands as it is (its SHA256SUMS was checked in step 0)
( cd "$HERE" && find . -type f | sed 's#^\./##' | sort ) | while IFS= read -r f; do printf '%s\t%s\n' "$LS/$f" "$HERE/$f"; done >> "$TMPD/plan"
echo "files to place: $(wc -l < "$TMPD/plan"); kr records missing: $MISS"

# ---- 2. the staging folder ------------------------------------------------------------------------------------
mkdir -p "$STAGE"
git -C "$MAIN" archive "$BASE" | tar -x -C "$STAGE"
# git apply needs its own .git here, or it can skip every hunk and still exit 0
( cd "$STAGE" && git init -q . && git apply --whitespace=nowarn "$HERE/package_b137_land.diff" \
  && git apply --whitespace=nowarn "$HERE/todo_edit.diff" && rm -rf .git ) \
  || die "the package or the to-do edit did not apply in $STAGE"
while IFS=$'\t' read -r p f; do
  [ ! -e "$STAGE/$p" ] || die "$p is already in the staging folder"
  mkdir -p "$(dirname "$STAGE/$p")"; cp "$f" "$STAGE/$p"; chmod 0644 "$STAGE/$p"
done < "$TMPD/plan"
echo "staged: $STAGE (every placed file 0644; this script runs as 'bash stage_b137.sh')"

# ---- 3. every package file by hash, as Beta read it (the review clone ~/tfm_worktrees/b137-beta-r2-20261223) -------
( cd "$STAGE" && sha256sum -c --quiet - ) <<'EOF' || bad "a staged package file is not the one Beta read"
c2ddc1803b954cdc6f556586f81413409555aecddb7a331e622c4c635abdab2a  agent_manifests/full_scoring.json
312ccec2ccaea5d3fcc7a78155bf275f067807b2b1406d1a4e678171cb3892ba  agents/registry/parameter_registry.py
9f7d2c7f64b41917c9c7066c69d92ae802458fc66c6416c1b8ee3823cb75dc58  agents/watcher_applied_types.py
94a804e0d1432f283470a6b765131eb1fff4db06fe042ab33b7a40724794328e  run_scorer_meta_optimizer.sh
bfd4823800e2d947020753bcea723efabf74f14dfe26653c1ae04f946723fe48  run_step3_full_scoring.sh
3c866ddd00860d9785e6b87f5395cc87a0ce8816b009148836036c978a42bbba  scripts_coordinator.py
bde15673eaa189737f95a9c976c04bb6bea640029300fa0a0d5913aa4e44a6e7  tests/_b137_r2_driver.py
87d72584cd57f158c1ca2e361e5a11c97f5baa2c8f8d8a7f3626e54fa83d6946  tests/attack_s438a/_driver.py
e2391633af1e7317aa59e9a0ea51936c2a4ccf42953a7aafc074cacd6fb9a37c  tests/attack_s438a/test_attack_s438a.py
31e645642ec949a721564702423b75976811b15be7523d0b73e7b2505b713156  tests/test_b137_dead_rig.py
7452219c47a288a53fdb88d0a3924b7bf2c4d2beed7b4d9b4a46633ae34c16a0  tests/test_b137_fix_r2.py
0a86c55a251df008e59657009304d5140835ce5c2519e61fa7930e7fa3d68c12  tests/test_b137_fix_r3.py
76961e371b660ea301279e0662d42ca20d21286192f00a5f51fbc966d8380480  tests/test_b137_fix_r4.py
504468e69fabeb9320bc09fdbc5a00e4af3f5a03796d676d7a5f3754f30a5f5d  tests/test_b137_fix_r4b.py
65853ce2c085b84e413c7f03e1c3fb0a17eb569d42b40fa3aa8ec14f71c4b457  tests/test_b137_fix_r4c.py
2832f2066c231c6652a114722d4ab5bd689cef693f375e27e55ffc7aa2a50a2b  tests/test_item4b_input_binding.py
4ff7b01c797ed2a1ded797440e7e0286e28ca286c0f31b38accfa503ef75a9d2  tests/test_s50c_c5_c1.py
ef79dd863631fc16c466252ad932cc53ffd30d5652d3c6ee328c6a526a18cc65  tests/test_step3_history_guard.py
f6e24650e7976ba71e18005ad7ce992ff65a10b470d690afd53465026832abad  tests/test_step3_stale_chunk_repro.py
fb13bb945e266fe5687b70cb0e53e11de92a78cd24cc4dc49cd6d70093a847d0  utils/step3_results.py
EOF
[ $DT -eq 1 ] || ( cd "$STAGE/docs/drafts/b137_r4c_20261223" && grep -v ' \./logs/' SHA256SUMS | sha256sum -c --quiet - ) \
  || bad "the staged docs/drafts/b137_r4c_20261223/ does not match its own SHA256SUMS (its logs/ are git-ignored and left out)"
GONE=0
for p in "${PATHS[@]}" "$HAND"; do [ -f "$STAGE/$p" ] || { GONE=$((GONE+1)); [ $DT -eq 1 ] || bad "landing path missing in the staging folder: $p"; }; done
[ "$GONE" -eq "$MISS" ] || bad "$GONE landing paths are missing, $MISS records were"
# nothing in the staging folder outside the landing paths may differ from main
EXTRA=$(cd "$STAGE" && find . -type f | sed 's#^\./##' | sort | comm -23 - <(git -C "$MAIN" ls-tree -r --name-only "$BASE" | sort) \
        | comm -23 - <(printf '%s\n' "${PATHS[@]}" "$HAND" | sort))
[ -z "$EXTRA" ] || bad "files in the staging folder that are neither on main nor landing paths: $(echo "$EXTRA" | tr '\n' ' ')"

# ---- 4. checks that go with the landing command -------------------------------------------------------------------
if [ $DT -eq 0 ]; then
  echo; echo "== check A: process state from pid files (main tree and the staging folder; .git and data/ not searched)"
  ALIVE=0
  while IFS= read -r -d '' pf; do
    pid=$(head -c 64 "$pf" | tr -dc '0-9' || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      echo "ALIVE  $pf  pid $pid  $(ps -o args= -p "$pid" | cut -c1-160)"; ALIVE=$((ALIVE+1))
    else echo "dead   $pf  pid ${pid:-none}"; fi
  done < <(find "$MAIN" "$STAGE" \( -path '*/.git' -o -path "$MAIN/data" -o -path "$STAGE/data" \) -prune -o -name '*.pid' -type f -print0 2>/dev/null)
  [ "$ALIVE" -eq 0 ] || bad "$ALIVE pid file(s) name a live process; ask the owner before landing"
  echo "pid files alive: $ALIVE"
fi

echo; echo "== check B: git check-ignore --no-index -v for every landing path (must print nothing)"
# $HAND is left out: it is tracked, and .gitignore:41 (*.json) matches it without the index; git add of a tracked path works
IGN=$(cd "$MAIN" && git check-ignore --no-index -v "${PATHS[@]}" || true)
if [ -n "$IGN" ]; then echo "$IGN"; bad "a landing path is ignored"; else echo "none ignored (${#PATHS[@]} paths)"; fi
[ -n "$(git -C "$MAIN" ls-files -- "$HAND")" ] || bad "$HAND is not tracked on main"

echo; echo "== check C: conflict markers in the landing files (must print nothing)"
CM=$(cd "$STAGE" && grep -s -n -E '^(<<<<<<< |>>>>>>> |=======$)' -- "${PATHS[@]}" "$HAND" || true)
if [ -n "$CM" ]; then echo "$CM"; bad "conflict-marker lines found"; else echo "none"; fi

echo; echo "== check D: hand-landed and governed paths (landing_paths.txt must hold none; $HAND is the one hand-landed path)"
HL=$(printf '%s\n' "${PATHS[@]}" | grep -E '^(agents/watcher_agent\.py|gate12_launch\.sh|scripts/gate12_parity_gate\.py|miner/|agent_manifests/)' || true)
GOV=$(cd "$MAIN" && python3 -I -c 'import ast
t=ast.parse(open("scripts/gate12_parity_gate.py").read())
g=[n for n in t.body if isinstance(n,ast.Assign) and any(getattr(x,"id","")=="GOVERNED_FILES" for x in n.targets)]
print("\n".join(ast.literal_eval(g[0].value)))')
[ -n "$GOV" ] || bad "GOVERNED_FILES could not be read"
for p in "${PATHS[@]}" "$HAND"; do if inlist "$p" "$GOV"; then HL="$HL $p"; fi; done
grep -qE '^HAND_LANDED_DIRS = \("miner/", "agent_manifests/"\)' "$MAIN/scripts/owner_land.py" \
  || bad "scripts/owner_land.py no longer lists agent_manifests/ as hand-landed; read it before landing"
if [ -n "${HL// /}" ]; then echo "$HL"; bad "a landing path is hand-landed or governed"; else echo "none in landing_paths.txt; by hand: $HAND"; fi

if [ $DT -eq 1 ]; then
  echo; echo "dry tree: check A, the scratch clone (check E) and the to-do landing check are not run; $MISS kr records are missing here"
  if [ "$FAIL" -ne 0 ]; then echo "RESULT (dry tree): a check failed"; exit 3; fi
  echo "RESULT (dry tree): the checks that ran passed"; exit 0
fi

echo; echo "== check E: dry run in a scratch clone: staged tree = main + package + to-do edit + records + landing-set folder"
mkdir -p "$(dirname "$DRY")"
git clone -q --shared --no-checkout "$MAIN" "$DRY"
[ -d "$DRY/.git" ] || die "the scratch clone was not made"      # never touch a remote outside the clone
git -C "$DRY" remote remove origin                              # no push route from the dry run
git -C "$DRY" checkout -q --detach "$BASE"
# expected tree, built in a temporary index from the base tree, the two diffs and the checked sources
EXP_IDX=$TMPD/expected.idx
( cd "$DRY" && export GIT_INDEX_FILE="$EXP_IDX" && git read-tree "$BASE" \
  && git apply --cached --whitespace=nowarn "$HERE/package_b137_land.diff" \
  && git apply --cached --whitespace=nowarn "$HERE/todo_edit.diff" \
  && while IFS=$'\t' read -r p f; do
       git update-index --add --cacheinfo "100644,$(git hash-object -w --no-filters "$f"),$p" || exit 1
     done < "$TMPD/plan" ) \
  || die "the expected tree could not be built"
T_EXP=$(cd "$DRY" && GIT_INDEX_FILE="$EXP_IDX" git write-tree)
# landing 1, what owner_land.py will do: copy each landing path, git add each one
for p in "${PATHS[@]}"; do mkdir -p "$DRY/$(dirname "$p")"; cp -p "$STAGE/$p" "$DRY/$p"; git -C "$DRY" add -- "$p"; done
T_ONE=$(git -C "$DRY" write-tree)
CHANGED=$(git -C "$DRY" diff --cached --name-only | sort)
WANT=$(printf '%s\n' "${PATHS[@]}" | sort)
[ "$CHANGED" = "$WANT" ] || bad "landing 1 changes other paths than the $NPATHS: $(diff <(echo "$WANT") <(echo "$CHANGED") | tr '\n' ' ')"
echo "after landing 1 (owner_land.py): tree $T_ONE, paths changed: $(echo "$CHANGED" | wc -l) (want $NPATHS)"
( cd "$DRY" && python3 scripts/todo_landing_check.py --base "$BASE" --include-untracked ) || bad "todo_landing_check.py did not pass in the dry run"
# landing 2, the owner's hand step
cp -p "$STAGE/$HAND" "$DRY/$HAND"; git -C "$DRY" add -- "$HAND"
T_LAND=$(git -C "$DRY" write-tree)
[ "$T_LAND" = "$T_EXP" ] || bad "dry-run tree after both landings $T_LAND is not the expected tree $T_EXP"
echo "expected tree $T_EXP; after both landings $T_LAND"
# the whole staging folder, not only the landing paths, must equal the same tree
git -C "$DRY" reset -q --hard "$BASE"
rsync -a --delete --exclude=/.git "$STAGE"/ "$DRY"/
git -C "$DRY" add -A
T_ALL=$(git -C "$DRY" write-tree)
[ "$T_ALL" = "$T_EXP" ] || bad "the whole staging folder ($T_ALL) is not the expected tree ($T_EXP)"
echo "whole staging folder $T_ALL"
git -C "$DRY" reset -q --hard "$BASE"

# ---- 5. the landing commands ---------------------------------------------------------------------------------------
echo
if [ "$FAIL" -ne 0 ]; then echo "RESULT: NOT READY (a check failed, see above); no landing command printed"; exit 3; fi
echo "== landing 1, the owner's command (the owner runs it; nobody else; only after the proof of PROOF_LIST_b137_land.md):"
printf 'cd %s && python3 %s/scripts/owner_land.py --worktree %s' "$MAIN" "$MAIN" "$NAME"
printf ' %s' "${PATHS[@]}"
printf ' -m "%s"\n' "$MSG"
echo
echo "== landing 2, right after landing 1, by the owner by hand (owner_land.py refuses $HAND):"
echo "cd $MAIN && cmp $STAGE/$HAND $HAND >/dev/null && echo 'not changed yet' ; cp $STAGE/$HAND $HAND && sha256sum $HAND"
echo "   (want c2ddc1803b954cdc6f556586f81413409555aecddb7a331e622c4c635abdab2a), then git add -- $HAND, git commit -m \"$HAND_MSG\","
echo "   then git push origin main && git push public main"
echo
echo "Base: $BASE"
echo "staging folder: $STAGE ; dry-run clone: $DRY (remove both after landing: byte-check, chmod -R u+w, then rm -rf)"
echo "still owed before landing: the proof of PROOF_LIST_b137_land.md on this staged tree (BASE and NEW for Beta's six Step 2 suites)"
echo "RESULT: all checks passed"
