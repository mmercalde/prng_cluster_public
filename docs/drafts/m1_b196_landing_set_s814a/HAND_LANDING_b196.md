# B196: landing by the owner's hand

Set made for: a2341e6004914333243b09fef00fc235d71d78e9 (main, the X-M1-ITEM6 R1 exchange). Made by s814a, 2026-12-24. No agent ran any line of sections 1 to 5. Form: round A's record on main, `docs/drafts/b129_round_a_land_20261224/HAND_LANDING.md`.

**One hand commit for everything**, as with B119 and round A. `scripts/owner_land.py` refuses `agent_manifests/reinforcement.json` (`HAND_LANDED_DIRS = ("miner/", "agent_manifests/")`, `:87`; `check_governed`, `:547-550`: "GOVERNED: … is under agent_manifests/; the owner lands it by hand"). No other path of the set is in `HAND_LANDED_FILES` (`:86`), under `miner/`, or in `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`). The Gemini exchange is outside `owner_land.py`'s `--exchange` mode, which takes only Beta's `LEDGER.md`, `DEFERRED.md`, `to_beta/` and `from_beta/` (`:24-27`, `:89-92`). The other 28 paths must not land apart from the manifest: the tests pin it and the to-do row describes it.

Only Michael runs sections 1 to 5, on VM101, after the proof has passed. **No WATCHER run may be going while the files are copied**: the manifest is read by WATCHER at every Step 5.

## For the lead and the finisher, before the owner starts

1. If anything lands on main before this set (items 9, 50, 25 part b, 24, 54, 27 and 6 are named to come first), run the checks of `REPORT_s814a.md`, point 8, on that commit; remake `todo_edit.diff` (its top hunk always moves), and `exchange/gemini_ledger_b196.diff` if a Gemini line was added; renew their hashes in `landing_sha256.txt` and in the table below, then `SHA256SUMS`; and change `B=` in section 1 and the three hashes there.
2. Build the landing tree on VM101 at `/home/michael/tfm_worktrees/b196-land-20261224`: main at `B`, then `git apply` `package_b196_land.diff`, `todo_edit.diff`, `chapter6_edit.diff`, `exchange/gemini_ledger_b196.diff` (each with `--check -v` first: no offset, no fuzz); copy `exchange/to_gemini/*` and `exchange/from_gemini/*` (the four `X-B196-HOLDOUT_*` files only, not `FINDINGS_TABLE.md`) to `docs/exchange/to_gemini/` and `docs/exchange/from_gemini/`; copy `records/b196_gemini_r1_20261224/` and `records/b196_gemini_r2_20261224/` to `docs/drafts/`; copy this folder's top-level files to `docs/drafts/m1_b196_landing_set_s814a/` (not its `exchange/` or `records/`). Then `sha256sum -c` `landing_sha256.txt` in the tree: 17 lines `OK`. With another path, change `SRC` and `LIST` in `land_copy_b196.sh` and `W=` below.
3. Run the proof (`PROOF_LIST_b196.md`). Add `PROOF_RECORD.md` to this folder (it is already the last line of `landing_paths.txt`; the copy stops while it is missing), then renew `SHA256SUMS`.
4. **The expected tree is left open for the finisher:** after step 3, in a throwaway index of the landing tree, `git add` the paths of `landing_paths.txt` and run `git write-tree`; write the result here: `TREE=` ________. Section 5 checks it.
5. Proof and scratch folders of the landing are removed after the byte check (proof routine item 5); name them in the proof record.

## 1. Nothing may have changed on main

```
B=a2341e6004914333243b09fef00fc235d71d78e9
git -C /home/michael/distributed_prng_analysis status --porcelain
git -C /home/michael/distributed_prng_analysis rev-parse HEAD
sha256sum /home/michael/distributed_prng_analysis/agent_manifests/reinforcement.json /home/michael/distributed_prng_analysis/meta_prediction_optimizer_anti_overfit.py /home/michael/distributed_prng_analysis/docs/TODO_CONSOLIDATED.md
pgrep -af agents/watcher_agent.py
```

**Stop unless:** the first and last lines print nothing; the second prints `a2341e6004914333243b09fef00fc235d71d78e9`; the hashes are `0b2df6fc7b3c59487f50bbd1f00c25e4dcfca889c7f430693c07ca5e3e5ba21a` (`agent_manifests/reinforcement.json`), `781be2e57aa598c77865a4df79bae0337adfe56e215bb44d318eac19b64c2bfd` (`meta_prediction_optimizer_anti_overfit.py`) and `b7934d0b892088331849414932273f7c56434b9ce94111d397421845e4a4ce17` (`docs/TODO_CONSOLIDATED.md`). Anything else: stop and tell the lead.

## 2. The landing tree is the one that was proved

```
W=/home/michael/tfm_worktrees/b196-land-20261224
(cd /home/michael/tfm_worktrees/b196-land-20261224 && sha256sum -c docs/drafts/m1_b196_landing_set_s814a/landing_sha256.txt)
(cd /home/michael/tfm_worktrees/b196-land-20261224/docs/drafts/m1_b196_landing_set_s814a && /bin/grep -vE '  (exchange|records)/' SHA256SUMS | sha256sum -c --quiet - && echo SUMS-OK)
bash /home/michael/tfm_worktrees/b196-land-20261224/docs/drafts/m1_b196_landing_set_s814a/land_copy_b196.sh --list
```

**Stop unless:** every line of the first check ends in `OK` (17 lines); the second prints `SUMS-OK`; the list ends with `files: 29`, the number of lines of `landing_paths.txt`, and no `STOP` line. Read the list and its size before section 3.

## 3. Copy

```
bash /home/michael/tfm_worktrees/b196-land-20261224/docs/drafts/m1_b196_landing_set_s814a/land_copy_b196.sh --copy
```

**Stop unless** the last line is `size check: OK`.

## 4. Check the copy

```
(cd /home/michael/distributed_prng_analysis && sha256sum -c docs/drafts/m1_b196_landing_set_s814a/landing_sha256.txt)
(cd /home/michael/distributed_prng_analysis/docs/drafts/m1_b196_landing_set_s814a && /bin/grep -vE '  (exchange|records)/' SHA256SUMS | sha256sum -c --quiet - && echo SUMS-OK)
(cd /home/michael/distributed_prng_analysis && python3 scripts/todo_landing_check.py)
git -C /home/michael/distributed_prng_analysis status --porcelain
```

**Stop unless:** 17 lines `OK`; `SUMS-OK`; the landing check ends `todo landing check: pass against base HEAD` (`NOTE ... C2` lines for the top line and rows B119 and B196, which say "this commit", are expected); and `git status` shows exactly ` M` for `agent_manifests/reinforcement.json`, `meta_prediction_optimizer_anti_overfit.py`, `tests/test_b136_step5_all_families_failed.py`, `tests/test_b35_step2_pin_default.py`, `tests/test_step5_old_vmap_guard.py`, `docs/TODO_CONSOLIDATED.md`, `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md`, `docs/exchange/GEMINI_LEDGER.md`, and `??` for `tests/test_b196_compare_test_holdout.py`, the four `docs/exchange/*/X-B196-HOLDOUT_*` files, `docs/drafts/b196_gemini_r1_20261224/`, `docs/drafts/b196_gemini_r2_20261224/` and `docs/drafts/m1_b196_landing_set_s814a/`. Anything else: stop.

## 5. Add, check the tree, commit, push

```
git -C /home/michael/distributed_prng_analysis add --pathspec-from-file=/home/michael/distributed_prng_analysis/docs/drafts/m1_b196_landing_set_s814a/landing_paths.txt
git -C /home/michael/distributed_prng_analysis status --porcelain
git -C /home/michael/distributed_prng_analysis diff --cached --name-only | wc -l
git -C /home/michael/distributed_prng_analysis write-tree
```

**Stop unless:** `git add` printed no error; `git status` shows every path staged and nothing unstaged or untracked; the count is 29; `write-tree` prints the `TREE=` of step 4 of the lead's list. Then:

```
git -C /home/michael/distributed_prng_analysis commit -m "B196: Step 5 compare mode passes a requested --test-holdout to every child and records it, refuses a share that leaves an empty final split before any family starts, warns once on one-row folds; switch apply_compare_k_folds on, so WATCHER's compare children train at k_folds 20 (owner 2026-12-24 9:48 AM), hand-landed (Codex cx-lb196, cx-lc196, cx-ld196; Claude attacks l066a, l075a, read l106a BREAK 0; Gemini X-B196-HOLDOUT R1 and R2 in the place of Beta, R2 no objection; rows B196, B119; record docs/drafts/m1_b196_landing_set_s814a)"
git -C /home/michael/distributed_prng_analysis push origin main
git -C /home/michael/distributed_prng_analysis push public main
```

## The repository paths after the landing

| File | | Landing | sha256 | Lines |
|---|---|---|---|---:|
| `agent_manifests/reinforcement.json` | changed | **by hand only** (`owner_land.py:87`) | `10f5159baadc2f0b7b910be80014d44cd78c8ab64a31ea5bf8942894b811316e` | 213 |
| `meta_prediction_optimizer_anti_overfit.py` | changed | in the same commit | `be2d2490cf4e1b05ba2621ee038aa1f5daea1fd86b9549a107d5bcb7f444234a` | 5278 |
| `tests/test_b136_step5_all_families_failed.py` | changed | in the same commit | `d9c702a701ab0b86d0ce3239fa6207e7f6597a102c8fdd697f4a537ba04f7fdb` | 1292 |
| `tests/test_b35_step2_pin_default.py` | changed | in the same commit | `58150a980b93e4a5e4c28e4dbc5f274faa6e302b325302488979e2b5d97d270c` | 489 |
| `tests/test_step5_old_vmap_guard.py` | changed | in the same commit | `a3f3e5ec27d497d6cfd34f94cf75b7a07a9e7963a7d76c3cbd7ddbfa8466fca3` | 1324 |
| `tests/test_b196_compare_test_holdout.py` | new | in the same commit | `d33065dc6a091a62b495da7c0da102c6d268e12f890c2c69981103d35451c7f9` | 440 |
| `docs/TODO_CONSOLIDATED.md` | changed | in the same commit | `f7fbb2c0bcef4760c7191c5b6aac7e4a73fd1460c776946767e95641e7bfcf00` (changes with step 1 of the lead's list) | 1168 |
| `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md` | changed | in the same commit | `c3d2840d9782c8778a0ebdb968949495d68cca9c8405f8cf1a2ed1c524b75db4` | 1442 |
| `docs/exchange/GEMINI_LEDGER.md` | changed | in the same commit | `de43b2a646d7589c93d0dce82031949c5f06adcd0597f0ad767ca185556eda42` (valid while the X-M1-ITEM41 line is the last) | 15 |
| `docs/exchange/to_gemini/X-B196-HOLDOUT_R1_ALPHA_REVIEW_REQUEST_compare_holdout.md` | new | in the same commit | `ca980c8750f8ee0c967fe3c6d65f812896c178112b32efd7642073594d1ffd69` | |
| `docs/exchange/from_gemini/X-B196-HOLDOUT_R1_GEMINI_REVIEW.md` | new | in the same commit | `f0b49c6df78cd8f7fe3172871a88e97fb5da469f66d879a4922dd84ad70b014a` | |
| `docs/exchange/to_gemini/X-B196-HOLDOUT_R2_ALPHA_REVIEW_REQUEST_upper_end_and_warning.md` | new | in the same commit | `116d792fef6cde86b10570fb94f77f3b8237828409142cf82efb7fc9125a002d` | |
| `docs/exchange/from_gemini/X-B196-HOLDOUT_R2_GEMINI_REVIEW.md` | new | in the same commit | `569997a75094d8125087d19f302ed5403964916a5a2cca2892c2db402fd3deb8` | |
| `docs/drafts/b196_gemini_r1_20261224/READY_lc196.md` | new | in the same commit | `cecd7cd3d04bff2440fbf4c1a38a436ad46de076f99821290423ddf1052cde62` | |
| `docs/drafts/b196_gemini_r1_20261224/ATTACK_l075a.md` | new | in the same commit | `8360917c7c8dd99fb5a664bb2b49f324f4d46986a3f00995f0c8408176d84895` | |
| `docs/drafts/b196_gemini_r2_20261224/READY_ld196.md` | new | in the same commit | `3238f9505d9b1c0b99956eafe7c0085c328b964777b7c949b7b769ae1e639b05` | |
| `docs/drafts/b196_gemini_r2_20261224/ATTACK_l106a.md` | new | in the same commit | `98053514e2b324b836d9fc0466fee65fb3493eb4a86c26a610288880326b1ace` | |

The twelve files of this folder are checked by its own `SHA256SUMS`, which cannot list itself (`PROOF_RECORD.md` joins it at step 3). `SHA256SUMS` also lists the folder's `exchange/` and `records/` byte sources, which do not land under this folder; sections 2 and 4 leave those lines out (`/bin/grep -vE '  (exchange|records)/'`), and their landed copies are checked by `landing_sha256.txt`.

## After the landing (lead)

- The top "Brought current" line and rows B119 and B196 say "this commit". Put the landing hash there in the next commit, or `scripts/todo_landing_check.py` fails (C2).
- Run `tests/test_s172_phase4_coordinator.py` on the landed commit (Gate 22 is red while files are uncommitted).
- After the byte check, remove the landing tree, the proof clones and scratch named in the proof record, on every machine (proof routine item 5), and this folder's `exchange/` and `records/` copies wherever they were staged.
