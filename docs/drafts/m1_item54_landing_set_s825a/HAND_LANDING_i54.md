# M1 item 54: landing by the owner's hand (one commit)

**Lead, 2026-12-24: nineteen package paths, 40 in all** (`agent_manifests/reinforcement.json`, `tests/test_b35_step2_pin_default.py` and `tests/test_item41_watcher_step2_argv.py` came in after Gemini R2; `scripts/owner_land.py:87` refuses the first one too). The marks are filled.

Set made for: main at `1b618e0`, or main after item 59 (and any of items 50 and 6) has landed, with the refit of `REFIT_BEHIND_59.md` (sha not known when this was written: `B=` is left for the lead). Made by s825a, 2026-12-24, on `1b618e0`. No agent ran any line of sections 1 to 5.

**One hand commit for everything**, in the way of item 59's set and round A's (`docs/drafts/b129_round_a_refit_s798a/HAND_LANDING.md`). `scripts/owner_land.py:86` refuses `agents/watcher_agent.py` (`HAND_LANDED_FILES`; `check_governed`, `:536`), and it refuses a whole plan on any failed check, changing nothing. So the package cannot be split: the other paths must not land apart from `agents/watcher_agent.py`, because WATCHER's practice branch of `--approve-loop` (`agents/watcher_agent.py:5671-5692`) imports `scripts.practice.run_practice_loop` and calls `agents/watcher_loop.py`'s new practice functions, and its preflight call needs `preflight_check.named_step_inputs` (`:89`). No other path of `landing_paths.txt` is in `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`) or under `miner/` or `agent_manifests/` (`scripts/owner_land.py:87`). The Gemini files are outside `owner_land.py`'s `--exchange` mode (Beta's files only, `:89-92`).

Only Michael runs sections 1 to 5, on VM101, after the proof has passed. **No WATCHER run and no practice run may be going while the files are copied.** Nothing in this landing switches anything on: item 54 has no switch; it acts only in a practice workspace that somebody sets up, and the first practice run waits for his yes.

## For the lead and the finisher, before the owner starts

1. **The marks** are filled (lead): `<LEAD: Gemini R2>` (in `READY_i54_land.md` and twice in `todo_edit.diff`), `<LEAD: limits from R2 or delete>` (`READY_i54_land.md`), `<LEAD: R2 ledger line>` (`ledger_edit.diff`); and Gemini's R2 review is put in `exchange/from_gemini/` of the landing tree, byte for byte the relay's file. Record the review's sha256 in `landing_paths.txt`.
2. **Remake `todo_edit.diff` and `ledger_edit.diff` on main at `B`** if they no longer apply (READY, "Landing order", steps 3 and 4). Record the two files' new sums in `SHA256SUMS`.
3. **Check the code files on main at `B`**: `git diff --stat 1b618e0 B -- <the nineteen package paths>` prints nothing, or only item 59's three shared files (READY, "Landing order", step 1). If it shows those three, refit first (`REFIT_BEHIND_59.md`); the three sums in `landing_paths.txt` then change and `PLUS_MINUS_PROOF.txt` joins this folder.
4. **Build the landing tree** on VM101 at `/home/michael/tfm_worktrees/i54-land-20261224` (a fresh clone of main at `B`; remove an older tree of that name first, after its in-use check): then `git apply --whitespace=error-all package_i54_land.diff`, `todo_edit.diff`, `ledger_edit.diff`, then this folder's top-level files to `docs/drafts/m1_item54_landing_set_s825a/`, `exchange/to_gemini/` and `exchange/from_gemini/` to `docs/exchange/to_gemini/` and `docs/exchange/from_gemini/`, and `records/item54_gemini_r2_20261224/` to `docs/drafts/item54_gemini_r2_20261224/`.
5. **Run the proof** (`PROOF_LIST_i54.md`, its "Needed first" list first) and add `PROOF_RECORD.md` to this folder (then it is a 41st path; add it to `landing_paths.txt`, `landing_list.txt` and `SHA256SUMS`).
6. **The expected tree:** in a throwaway index of the landing tree, `git add` the paths of `landing_paths.txt` and run `git write-tree`; write it here: `TREE=` ________.
7. Proof and scratch folders of the landing are removed after the byte check (proof routine item 5); name them in the proof record.

## 1. Nothing may have changed on main

```
B=________________________________________
git -C /home/michael/distributed_prng_analysis status --porcelain -uall
git -C /home/michael/distributed_prng_analysis rev-parse HEAD
sha256sum /home/michael/distributed_prng_analysis/agents/watcher_agent.py /home/michael/distributed_prng_analysis/agents/watcher_loop.py /home/michael/distributed_prng_analysis/preflight_check.py /home/michael/distributed_prng_analysis/scripts/make_loop_workspace.py /home/michael/distributed_prng_analysis/step23_endpoints.py
pgrep -af 'agents/watcher_agent.py|run_practice_loop.py'
```

**Stop unless:** the first and last lines print nothing; the second prints `B`; the sums are those of main at `B` that the lead wrote in step 3 (on `1b618e0`: `6b97418a…`, `247a886c…`, `0376fd13…`, `cd2e5199…`, `08c77703…`; a landing of item 59 or 47 changes the first).

## 2. The landing tree is the one that was proved

```
(cd /home/michael/tfm_worktrees/i54-land-20261224 && git status --porcelain -uall | wc -l)
(cd /home/michael/tfm_worktrees/i54-land-20261224/docs/drafts/m1_item54_landing_set_s825a && sha256sum -c --quiet SHA256SUMS && echo SUMS-OK)
(cd /home/michael/tfm_worktrees/i54-land-20261224 && sha256sum agents/watcher_agent.py agents/watcher_loop.py preflight_check.py scripts/make_loop_workspace.py step23_endpoints.py scripts/practice/run_practice_loop.py tests/test_attack_s467a_b143_b144.py tests/test_b140_loop_staged_name.py agent_manifests/reinforcement.json tests/test_b35_step2_pin_default.py tests/test_item41_watcher_step2_argv.py tests/test_item54_inputs.py tests/test_practice_loop_item54.py tests/test_practice_streams.py tests/test_watcher_applied_record.py tests/test_watcher_b143_b144.py tests/test_watcher_b143_b144_proposal.py tests/test_watcher_loop_lane_a.py tests/test_why_report_flags.py)
```

**Stop unless:** the count equals the number of lines of `landing_list.txt` (40, or 41 with `PROOF_RECORD.md`, 42 with `PLUS_MINUS_PROOF.txt` too); `SUMS-OK`; the nineteen sums are those of `landing_paths.txt` (or of the refit, if step 3 made one).

## 3. Copy

Every path of `landing_paths.txt`, from the landing tree to the same path in the main tree; the list and its size are read first, the size and the sums are checked after.

The list is `landing_list.txt` (one repository path per line, the 40 paths of `landing_paths.txt`; the finisher adds `PROOF_RECORD.md`, and `PLUS_MINUS_PROOF.txt` after a refit, to both).

```
set -euo pipefail
SRC=/home/michael/tfm_worktrees/i54-land-20261224
DST=/home/michael/distributed_prng_analysis
for d in "$SRC" "$DST"; do [ -n "$d" ] && [ "$d" != / ] && [ "$d" != /home/michael ] || { echo STOP; exit 1; }; done
cp /home/michael/tfm_worktrees/i54-land-20261224/docs/drafts/m1_item54_landing_set_s825a/landing_list.txt /home/michael/i54_paths.txt
# read the list before going on: every line a repository path, 40 lines (more with the files above)
cat /home/michael/i54_paths.txt; wc -l < /home/michael/i54_paths.txt
(cd /home/michael/tfm_worktrees/i54-land-20261224 && du -cb $(cat /home/michael/i54_paths.txt) | tail -1)
```

Then the copy:

```
set -euo pipefail
while read -r p; do mkdir -p "/home/michael/distributed_prng_analysis/$(dirname "$p")"; cp -p "/home/michael/tfm_worktrees/i54-land-20261224/$p" "/home/michael/distributed_prng_analysis/$p"; done < /home/michael/i54_paths.txt
(cd /home/michael/distributed_prng_analysis && du -cb $(cat /home/michael/i54_paths.txt) | tail -1)
(cd /home/michael/tfm_worktrees/i54-land-20261224 && sha256sum $(cat /home/michael/i54_paths.txt)) > /home/michael/i54_sums.txt
(cd /home/michael/distributed_prng_analysis && sha256sum -c --quiet /home/michael/i54_sums.txt && echo COPY-OK)
```

**Stop unless** the two sizes are equal and `COPY-OK` is printed.

## 4. Check the copy

```
(cd /home/michael/distributed_prng_analysis/docs/drafts/m1_item54_landing_set_s825a && sha256sum -c --quiet SHA256SUMS && echo SUMS-OK)
(cd /home/michael/distributed_prng_analysis && python3 scripts/todo_landing_check.py)
git -C /home/michael/distributed_prng_analysis status --porcelain -uall
```

**Stop unless:** `SUMS-OK`; the landing check ends `todo landing check: pass against base HEAD`; `git status` shows exactly ` M` for the sixteen changed package files, `docs/TODO_CONSOLIDATED.md` and `docs/exchange/GEMINI_LEDGER.md`, and `??` for `scripts/practice/run_practice_loop.py`, `tests/test_item54_inputs.py`, `tests/test_practice_loop_item54.py` and the new documents, nothing else.

## 5. Add, check the tree, commit, push

```
git -C /home/michael/distributed_prng_analysis add --pathspec-from-file=/home/michael/i54_paths.txt
git -C /home/michael/distributed_prng_analysis status --porcelain -uall
git -C /home/michael/distributed_prng_analysis diff --cached --name-only | wc -l
git -C /home/michael/distributed_prng_analysis write-tree
```

**Stop unless:** `git add` printed no error (no path of the list is ignored: `git check-ignore` printed nothing for the new paths, s825a); every path staged, nothing unstaged or untracked; the count equals the line count of `/home/michael/i54_paths.txt`; `write-tree` prints the `TREE=` above. Then:

```
git -C /home/michael/distributed_prng_analysis commit -m "M1 item 54: the test lottery is connected to TFM's learning loop: scripts/practice/run_practice_loop.py makes made-up draws with main's generator, builds a practice workspace with main's builder and takes the draws one at a time through main's stage tool, Chapter 13's grade and WATCHER's loop; the input check before Steps 3 and 5 checks the files it is given; no switch of its own, it acts only in a practice workspace, hand-landed (Codex cx-lh54, cx-lx54 with cx-lp54, cx-lm54, cx-lo54, cx-lr54; Claude attacks l080a, l089a, l102a, l115a, reads l135a, l148a BREAK 0; Gemini X-M1-ITEM54 R1 and R2 in the place of Beta; new row B234, row 8 noted; record docs/drafts/m1_item54_landing_set_s825a)"
git -C /home/michael/distributed_prng_analysis push origin main
git -C /home/michael/distributed_prng_analysis push public main
```

## After the landing (lead)

- `rm /home/michael/i54_paths.txt /home/michael/i54_sums.txt`; the landing tree and the proof folders are removed after their in-use check (proof routine item 5, `chmod -R u+w` on the exact path first if guarded).
- The next landing fills "at this commit" of this set's top line, "DONE this commit" of row B234 and "M1 item 54 LANDED this commit" in row 8 with this commit's sha.
- Gate 22 (`tests/test_s172_phase4_coordinator.py`) and the other clean-tree files run on the landed commit (`PROOF_LIST_i54.md`, "Machines").
- The first practice run waits for the owner's yes; its commands are READY_lr54's "First practice run" with the corrections of `READY_i54_land.md` (l148a GAP 2 and NIT 1).

Nothing here measures hit rate.
