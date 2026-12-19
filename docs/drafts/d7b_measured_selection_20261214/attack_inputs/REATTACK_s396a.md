# s396a: re-attack of d7b after Codex fix round 2 (CPU only, report only)

## Prior record

Searches run (worktree root, package applied at b1dee15):

```
/bin/grep -rlE -i 'undo-interrupted|STEP0_GATE|continuation line|improvement.*listed|d7b|measured selection' \
  docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* \
  docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/      # 25 files; d7b hit only TODO:381
/bin/grep -n -i 'd7b' docs/TODO_CONSOLIDATED.md docs/LEADS.md docs/BACKLOG.md docs/exchange/LEDGER.md docs/PROJECT_FILE_CATALOG.md
/bin/grep -n -i 'continuation|first line|multi-line|vanish|wrong run|<TMP>|git show|at HEAD|improvement|GAP-2|eligible' \
  docs/drafts/d7b_measured_selection_20261214/{attack_inputs/ATTACK_s387a.md,attack_inputs/REATTACK_s389a.md,READY_cx_d7b*.md,DESIGN_d7b.md}
```

- Records that decide the subject: `docs/TODO_CONSOLIDATED.md:381` (B153); `READY_cx_d7b_fix2.md` (Fixes rows 1-6); `cx_d7b_fix2_brief.md` (owner 16:46, 17:15);
  `attack_inputs/REATTACK_s389a.md:25,54,80-81,179` (GAP-2, GAP-T); `attack_inputs/D7B_CORE_REDS_FROM_D2.txt:30-39` (B164; tail rule "to be tightened");
  `DESIGN_d7b.md:52` (Git object reads give no dependency).
- Labels: F1, F2, F3 and M1-M5 below are **NEW** (no hit in the searches). Two items are **ALREADY RECORDED** and reported only as status. (a) Git-object reads
  leave no dependency (`DESIGN_d7b.md:52`). Live, `tests/test_registry_ll_register.py` reads `agent_manifests/reinforcement.json` "at HEAD", and its traced
  dependency set does not contain that path. (b) The L-kill tail accepts any text before the tail (`D7B_CORE_REDS_FROM_D2.txt:30`). Nothing here **CHANGES A RULING**.
- Not searched: the host beyond this worktree, ser8 archives, the private repository, project files outside the repository, and d2 log lines 46+ (not supplied).

## Setup

`git checkout --detach b1dee15`; `git apply --index package_cx_d7b_fix2.diff` exit 0 (3 whitespace warnings). The brief's path
`docs/drafts/.../SHA256SUMS_cx_d7b_fix2` does not exist in the worktree because the package does not carry the manifest or the diff. Run from the worktree root,
`sha256sum -c ~/tfm_inbox/d7b_fix2_20261216/SHA256SUMS_cx_d7b_fix2` gave **28 OK**. The 29th line (the diff) cannot be opened at that path. The inbox diff hashes to
`b6cb8925…6bc1`, which equals its manifest line. READY sha256 = `3e6628ee…08e3` as briefed. No mismatch.

Evidence: worktree `data/s396a/` (logs, `evidence/`, `SHA256SUMS_s396a` with 21 lines). Scratch under /tmp and /mnt/scratch was removed.

## A. Fix-round-2 items (tests: `tests/attack_s396a/test_s396a_attacks.py`, sha256 `55c6cddf…3536`; 3 failed, 5 passed)

| Item | Verdict | Evidence |
|---|---|---|
| A1 GAP-2 | **HELD, with BREAK F3** | Live G3 pair (B below): a listed BASE red plus NEW pass becomes an improvement (`proof_select_measured.py:376-377`). **F3:** the improvement branch only asks whether NEW is `pass`. It never checks that the listed check ran and passed in NEW. If NEW deletes the failing L-kill gate and adds another passing gate, the count stays 2 and the result is an improvement with no full reason. Test: `test_break_a1_listed_red_that_vanishes_…` (:64). Script outcomes keep no pass names (`proof_record.py:451-458`), so the check cannot be made with today's Outcome. |
| A2 B4b | HELD | `proof_main_reds.json:58-62` carries `Fail: `. `attack_s389a` 2/2 passed (C). My mutant M-B4b, which switches this entry to `tail`, was caught by `attack_s387a::test_break_b4…`. |
| A3 B6b | HELD (code), test gap M3 | `proof_select_measured.py:287-292,317-319` covers module stems and directory names. A mutant that drops the directory names (`:292`) is **missed**: nothing tests a package-name collision, although READY row 3 claims "module or package". |
| A4 GAP-T | HELD (code), test gap M4 | `proof_record.py:680-682` makes a timeout `ineligible`. `select()` falls to FULL when `get_map` raises (`proof_select_measured.py:341-342`). The `eligible is not True` check in `load_map` (`:253`) has no test: a mutant that deletes it is **missed**. |
| A5 masking | **BREAK F1, BREAK F2**; rest HELD | **F1:** the `<TMP>` rule (`proof_record.py:534-537`) replaces *any* path under the invocation TMPDIR, so a hint that names a different run folder (`…_T2` for `…_T1`) still matches the listed L-kill red. Undoing the wrong run is a different behaviour from the one listed. Test :45. **F2:** `STEP0_GATE` (`proof_record.py:39`, `(.*)$`) keeps only the first line of a gate detail, so text on later lines is never compared. Test :54 adds a NEW-only error line after the L-kill row, and the result is still a listed main red. This is the real shape: the gate's detail is `str(e)[:900]` of `so2[-900:]` (`tests/test_step0_trse_repair.py:76,2276`), while the d2 first line is 269 of the 900 chars (`D7B_CORE_REDS_FROM_D2.txt:37,39`). So about 631 chars of the listed red's detail are on dropped lines (inference; d2 lines 46+ were not supplied). The same drop applies to every exact-listed Step 0 gate. HELD: ANSI codes in the tail, before the path, or after the end all escalate (:73). The same gate and tail with a different count escalate (:81). Two reds with one listed escalate in both directions (:87). A listed red that turns into a different red in NEW escalates (:98). Benching mount: HELD live (B). |
| A6 similar reds | HELD (code), test gap M6 | (a) and (b) escalate (`test_proof_select_measured.py:178-193`); mutants 49-51 caught (C). **M6:** deleting `len(signature) == len(outcome.failures)` (`proof_record.py:556`) is **missed**. `zip` then truncates, so a NEW red added after a listed one could match the listed signature. The code is correct today, but no test holds the line. |

## B. Live runs SER8 could not do (this host: strace present, ptrace_scope 1, commits present)

- **B1d live ptrace:** `tests/attack_s387a` gave **11 passed, 0 skipped** (`C_tests_attack_s387a.log`). The test that skipped on SER8 (`test_s387a_attacks.py:79`) ran and passed. HELD.
- **G3 landing pair, for real**, through d7b's own `invoke` and `compare` (`data/s396a/g3_pair.py`). BASE was b1dee15 and NEW was b1dee15 plus cbcfb00's `tests/test_step0_trse_repair.py`, both under /mnt/scratch with the torch venv. BASE was **red**, 44 rows, with the only failure `G3 trse.json: exactly three keys removed` / "Step 1 manifest changed (Beta: do not remove trse_context from Step 1)". NEW was **pass**, 44/44. As shipped, G3 is not on `proof_main_reds.json`, so the verdict is FULL ("BASE/NEW failures differ"), as READY says ("test-only"). With the BASE signature listed, the verdict is `improvements` with no full reasons. HELD. `B_g3_pair2.log`.
- **Observation (no verdict):** L-kill **passed** in both copies here (`evidence/g3_BASE_command.log:45`). B164 was red in both d2 copies on `/mnt/scratch/tfm_worktrees/…`. The listed red therefore depends on the host or path. This goes to the B164 investigation.
- **Traced recording** (`invoke`, `recording=True` vs `False`, b1dee15, own clone each, venv; `B_traced2.log`):

| Suite | Outcome (both modes) | traced s | untraced s | Recorder | Deps / processes |
|---|---|---:|---:|---|---|
| `tests/test_switch_check.py` | pass 15 | 6.85 | 1.77 | complete | 3 / 144 |
| `tests/test_registry_ll_register.py` | red 9, only `test_ll_argv_behaviour` | 6.19 | 3.28 | complete | 54 / 56 |

  The registry red matched its listed entry (main_reds, no full reasons). Run 1 of both suites (system python, clones under /tmp) was red on a missing `pydantic` and on the suite's /tmp box rule 7. That is a harness error, not d7b, and run 2 is the one reported. Timings were taken with all four jobs running in parallel.
- **Mounted benching** (`tests/test_benching_switch.py`, clone under the `/mnt/scratch` ext4 mount, via `invoke`): red 30, one failure, `…(or any parent up to mount point <mount>)…`. It matched the listed mount entry for both the `-k test_snapshot_detects_a_write` and the whole-file invocation. HELD. `B_bench.log`.

## C. Counts against READY

| Target | READY | s396a |
|---|---|---|
| `tests/test_proof_select.py` | 287 | 287 passed |
| `tests/test_proof_record.py` | 18 | 18 passed |
| `tests/test_proof_select_measured.py` | 26 | 26 passed |
| `tests/attack_s387a` | 10 passed, 1 skipped | **11 passed** (B1d live; see B) |
| `tests/attack_s389a` | 2 | 2 passed |
| `python3 tests/d7b_mutants_driver.py` | 51/51 | **51/51** (run 2, `C_mutants2.log`). Run 1 showed 49/51 because I set TMPDIR inside the worktree. In #27 and #32 the restored run failed on "materialized package differs", which is the known nested-git apply trap. My setup was at fault, not the package. |

## D. Own mutants (`data/s396a/my_mutants.py`, all five d7b suites, s387a B2 deselected because it needs git; control 343 passed)

| Item | Mutant | Result |
|---|---|---|
| 1 GAP-2 | drop the Step 0 sentinel agreement (`proof_record.py:455`) | **missed** (M1) |
| 2 B4b | admission-stall entry `exact`→`tail` (`proof_main_reds.json:58`) | caught (`attack_s387a::test_break_b4…`) |
| 3 B6b | drop directory names from `old_modules` (`proof_select_measured.py:292`) | **missed** (M3) |
| 4 GAP-T | drop `model["eligible"] is not True` (`proof_select_measured.py:253`) | **missed** (M4) |
| 5 mask | tail rule loses its leading space (`proof_record.py:559`) | **missed** (M5) |
| 6 similar | drop the signature length equality (`proof_record.py:556`) | **missed** (M6) |

## Owner list (every open finding; this was attack round 3, so no further fix round is assumed)

1. **F1** `<TMP>` absorbs any path under TMPDIR, so a hint that names the wrong run folder matches B164. **fix:** mask only the TMPDIR root and its one random `step0_trse_repair_*` component, and keep the rest. One regex.
2. **F2** Step 0 parsing compares only the first line of a gate detail, and about 631 of the 900 chars of the L-kill detail go unread. **fix:** capture the continuation lines up to the next row or summary. Until then, a new error printed after the hint matches as listed.
3. **F3** "improvement" does not prove that the listed check passed in NEW, because a deleted gate counts as an improvement. **fix** if the improvements list is used without a person reading it. Otherwise **state as a limit**: it is visible in `improvements`, and Outcome would need pass names to close it.
4. **M6** no test pins the signature length check. **fix:** one test. This is the one guard against a NEW-only red riding along with a listed one.
5. **M4** no test pins `load_map`'s `eligible` check. **fix:** one test. It backs GAP-T.
6. **M3** no test covers the package-name shadow that READY row 3 claims. **fix:** one test.
7. **M1** the sentinel check is untested. **state as a limit:** the counts and rc checks already catch the disagreement cases I tried.
8. **M5** the tail's leading space is untested. **state as a limit:** the tail starts with a quote, so a looser match only accepts a different character before it.
9. Setup note: the package does not carry `SHA256SUMS_cx_d7b_fix2` or the diff at the paths the manifest lists. **state as a limit**, or ship them in the folder next time.

NOT CLEAN
