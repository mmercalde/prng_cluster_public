# M1 item 59: landing by the owner's hand (one commit)

Set made for: main **after** B196, item 50 and item 25 part b have landed (and any of items 6, 24, 27, 43 and 47 that land before it; sha not known when this was written: `B=` is left for the lead). Made by s820a, 2026-12-24, on `7569cf9` plus part b. No agent ran any line of sections 1 to 5.

**One hand commit for everything**, as round A's (`docs/drafts/b129_round_a_refit_s798a/HAND_LANDING.md`). `scripts/owner_land.py:86` refuses `agents/watcher_agent.py` (`HAND_LANDED_FILES`; `check_governed`, `:536-551`), and it refuses a whole plan on any failed check, changing nothing (its "ORDER, IN EVERY MODE", step 2). So the package cannot be split: the other paths must not land apart from `agents/watcher_agent.py`, because the dispatcher's new entry (`--retrain-request`, `agents/watcher_agent.py:5579`) and the dispatcher module land together. No other path of `landing_paths.txt` is in `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`) or under `miner/` or `agent_manifests/` (`:87`); only that one would be refused by the governed check. The Gemini files are outside `owner_land.py`'s `--exchange` mode (Beta's files only, `:26-29`, `:89-92`).

Only Michael runs sections 1 to 5, on VM101, after the proof has passed. **No WATCHER run may be going while the files are copied.** Nothing in this landing switches anything on: `retrain_histories.mode` ships `"off"` (`watcher_policies.json:19`).

## For the lead and the finisher, before the owner starts

1. **The marks** are filled (lead, 2026-12-24), except the three `<LEAD: part b sha>` in `todo_edit.diff`: part b's landing sha.
2. **Remake `todo_edit.diff` and `ledger_edit.diff` on main at `B`** if they no longer apply (READY, "Landing order", steps 3 and 4). Record the two files' new sums in the table below.
3. **Check the code files on main at `B`**: `git diff --stat 7569cf9 B -- <the eleven files>` shows part b's five files only, at part b's sums (READY, "Landing order", step 1). If not, the package is refitted first and this list's sums change.
4. **Build the landing tree** on VM101 at `/home/michael/tfm_worktrees/i59-land-20261224` (a fresh clone of main at `B`; remove an older tree of that name first, after its in-use check): then `git apply --whitespace=error-all package_i59_land.diff`, `todo_edit.diff`, `ledger_edit.diff`, then this folder's top-level files to `docs/drafts/m1_item59_landing_set_s820a/`, `exchange/` to `docs/exchange/`, `records/item59_gemini_r2_20261224/` to `docs/drafts/item59_gemini_r2_20261224/` and `records/m1_item59_test_20261224/` to `docs/drafts/m1_item59_test_20261224/`.
5. **Run the proof** (`PROOF_LIST_i59.md`) and add `PROOF_RECORD.md` to this folder (then it is a 31st path; add it to `landing_paths.txt`, `landing_list.txt` and `SHA256SUMS`).
6. **The expected tree:** in a throwaway index of the landing tree, `git add` the paths of `landing_paths.txt` and run `git write-tree`; write it here: `TREE=` ________.
7. Proof and scratch folders of the landing are removed after the byte check (proof routine item 5); name them in the proof record.

## 1. Nothing may have changed on main

```
B=________________________________________
git -C /home/michael/distributed_prng_analysis status --porcelain -uall
git -C /home/michael/distributed_prng_analysis rev-parse HEAD
sha256sum /home/michael/distributed_prng_analysis/agents/watcher_agent.py /home/michael/distributed_prng_analysis/agents/watcher_dispatch.py /home/michael/distributed_prng_analysis/agents/watcher_trigger_approval.py /home/michael/distributed_prng_analysis/chapter_13_orchestrator.py /home/michael/distributed_prng_analysis/chapter_13_triggers.py /home/michael/distributed_prng_analysis/watcher_policies.json
pgrep -af agents/watcher_agent.py
```

**Stop unless:** the first and last lines print nothing; the second prints `B`; the sums are those of main at `B` that the lead wrote in step 3 (on `7569cf9` plus part b only: `6b97418a…`, `6340a8e5…`, `283d2a1a…`, `0e66480f…`, `a4b7ae86…`, `b987dc62…`; a landing of item 47 or 27 changes the first and last).

## 2. The landing tree is the one that was proved

```
W=/home/michael/tfm_worktrees/i59-land-20261224
(cd /home/michael/tfm_worktrees/i59-land-20261224 && git status --porcelain -uall | wc -l)
(cd /home/michael/tfm_worktrees/i59-land-20261224/docs/drafts/m1_item59_landing_set_s820a && sha256sum -c --quiet SHA256SUMS && echo SUMS-OK)
(cd /home/michael/tfm_worktrees/i59-land-20261224 && sha256sum agents/watcher_agent.py agents/watcher_dispatch.py agents/watcher_trigger_approval.py chapter_13_orchestrator.py chapter_13_triggers.py tests/test_attack_s467a_b143_b144.py tests/test_retrain_histories.py tests/test_watcher_safety_repairs.py tests/test_why_report_flags.py watcher_policies.json)
```

**Stop unless:** the count equals the number of lines of `landing_list.txt` (30, or 31 with `PROOF_RECORD.md`); `SUMS-OK`; the ten sums are those of `landing_paths.txt` (or of the refit, if step 3 made one).

## 3. Copy

Every path of `landing_paths.txt`, from the landing tree to the same path in the main tree; the list and its size are read first, the size and the sums are checked after.

The list is `landing_list.txt` (one repository path per line, the 30 paths of `landing_paths.txt`; the finisher adds `PROOF_RECORD.md` to both).

```
set -euo pipefail
SRC=/home/michael/tfm_worktrees/i59-land-20261224
DST=/home/michael/distributed_prng_analysis
for d in "$SRC" "$DST"; do [ -n "$d" ] && [ "$d" != / ] && [ "$d" != /home/michael ] || { echo STOP; exit 1; }; done
cp /home/michael/tfm_worktrees/i59-land-20261224/docs/drafts/m1_item59_landing_set_s820a/landing_list.txt /home/michael/i59_paths.txt
# read the list before going on: every line a repository path, 30 lines (31 with PROOF_RECORD.md)
cat /home/michael/i59_paths.txt; wc -l < /home/michael/i59_paths.txt
(cd /home/michael/tfm_worktrees/i59-land-20261224 && du -cb $(cat /home/michael/i59_paths.txt) | tail -1)
```

Then the copy:

```
set -euo pipefail
while read -r p; do mkdir -p "/home/michael/distributed_prng_analysis/$(dirname "$p")"; cp -p "/home/michael/tfm_worktrees/i59-land-20261224/$p" "/home/michael/distributed_prng_analysis/$p"; done < /home/michael/i59_paths.txt
(cd /home/michael/distributed_prng_analysis && du -cb $(cat /home/michael/i59_paths.txt) | tail -1)
(cd /home/michael/tfm_worktrees/i59-land-20261224 && sha256sum $(cat /home/michael/i59_paths.txt)) > /home/michael/i59_sums.txt
(cd /home/michael/distributed_prng_analysis && sha256sum -c --quiet /home/michael/i59_sums.txt && echo COPY-OK)
```

**Stop unless** the two sizes are equal and `COPY-OK` is printed.

## 4. Check the copy

```
(cd /home/michael/distributed_prng_analysis/docs/drafts/m1_item59_landing_set_s820a && sha256sum -c --quiet SHA256SUMS && echo SUMS-OK)
(cd /home/michael/distributed_prng_analysis && python3 scripts/todo_landing_check.py)
git -C /home/michael/distributed_prng_analysis status --porcelain -uall
```

**Stop unless:** `SUMS-OK`; the landing check ends `todo landing check: pass against base HEAD`; `git status` shows exactly ` M` for the nine changed package files, `docs/TODO_CONSOLIDATED.md` and `docs/exchange/GEMINI_LEDGER.md`, and `??` for `tests/test_retrain_histories.py` and the new documents, nothing else.

## 5. Add, check the tree, commit, push

```
git -C /home/michael/distributed_prng_analysis add --pathspec-from-file=/home/michael/i59_paths.txt
git -C /home/michael/distributed_prng_analysis status --porcelain -uall
git -C /home/michael/distributed_prng_analysis diff --cached --name-only | wc -l
git -C /home/michael/distributed_prng_analysis write-tree
```

**Stop unless:** `git add` printed no error (`watcher_policies.json` is tracked, so `*.json` in `.gitignore` does not refuse it; an ignored new path would be refused, not skipped); every path staged, nothing unstaged or untracked; the count equals the line count of `/home/michael/i59_paths.txt`; `write-tree` prints the `TREE=` above. Then:

```
git -C /home/michael/distributed_prng_analysis commit -m "M1 item 59: a retrain that WATCHER or a person approves trains on the histories of the version it was graded on, behind retrain_histories.mode, shipped off; the R3-SCAN count corrected to 7, hand-landed (Codex cx-lg59, cx-lr43, cx-ly59, cx-lz59, cx-la59, cx-lo59; Claude attacks l046a, l114a, l123a; Gemini X-M1-ITEM59 R1 and R2 in the place of Beta; new row B233, row B225 points 8 to 10 for item 26; record docs/drafts/m1_item59_landing_set_s820a)"
git -C /home/michael/distributed_prng_analysis push origin main
git -C /home/michael/distributed_prng_analysis push public main
```

## After the landing (lead)

- `rm /home/michael/i59_paths.txt /home/michael/i59_sums.txt`; the landing tree and the proof folders are removed after their in-use check (proof routine item 5, `chmod -R u+w` on the exact path first if guarded).
- The next landing fills "at this commit" of this set's top line and "DONE this commit" of row B233, and "M1 item 59 LANDED this commit" in row B225, with this commit's sha.
- Gate 22 (`tests/test_s172_phase4_coordinator.py`) and the other clean-tree files run on the landed commit (`PROOF_LIST_i59.md`, "Machines").

Nothing here measures hit rate.
