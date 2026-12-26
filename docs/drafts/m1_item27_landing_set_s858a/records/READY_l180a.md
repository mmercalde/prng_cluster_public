# M1 item 27 with item 54 (l180a, 2026-12-25)

Base: `534cc49830e7b9c5d0c2c2f75f3557e34f4b3d46` plus `package_i59_land.diff`. `package_s841a.diff` was not applied: `534cc49` already holds it (`git apply --check -R` passes).
Proof and scratch folders: none left (`/tmp/l180a_scratch` and `/var/tmp/l180a_gate` were this job's own and are removed).

## Prior record

**Searches run** (this worktree, base above). "The record set" = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`.

- `grep -rn -F -- "<word>" <the record set>` for `CYCLE_RECORD_UNREADABLE`, `PRACTICE_GRADE_INTERRUPTED`, `PRACTICE_GRADE_RECOVERY`, `STEPS_NOT_ALLOWED_V1`, `run_practice_loop`, `Start a new practice workspace`, `X-M1-ITEM27`. The first 8 hits of each word were looked at, as single lines. Hits: item 27's request and review (`docs/exchange/to_beta/X-M1-ITEM27_R1_ALPHA_REVIEW_REQUEST_regime_day.md:13`, `:75`, `:219`; `docs/exchange/from_beta/X-M1-ITEM27_R1_BETA_REVIEW.md:55`; `docs/exchange/LEDGER.md:194`) and item 54's Gemini papers (`docs/exchange/from_gemini/X-M1-ITEM54_R2_GEMINI_REVIEW.md:74-75`). None names the four cases.
- `grep -n "B235\|item 27" docs/TODO_CONSOLIDATED.md`: no hit.
- `grep -rn "run_steps\b" --include=*.py .`: who hands over a step list.
- Read whole: item 27's READY and `item54_base.log`/`item54_new.log` at their summary and error lines.

| Item | Label |
|---|---|
| The four red cases | ALREADY RECORDED (`item54_new.log`, SER8) |
| What item 27 does; its 49 limits | ALREADY RECORDED (`READY_i27_land.md`) |
| Item 27's texts name a command that a practice workspace refuses | NEW |
| Changes a ruling | none |

**Not searched:** the hosts, the Kamrui, SER8, the private repository, `logs/`, and the records that `READY_i27_land.md` names but this job was not given.

## The four cases: program or test

| Case | Verdict | Why |
|---|---|---|
| 1. stop between steps, `[workspace]` | only the test | see below |
| 1. stop between steps, `[main]` | only the test | see below |
| 2. Step 3's row stamps | only the test | see below |
| 3. advice after a broken-off grade | the red itself: only the test. Beside it the **program** had a real fault, corrected | see below |

**1 and 2.** Nothing in the program hands `run_steps` a list like `[3, 5]` or `[3, 5, 4, 6]`. It has two callers:

- `_advance` (`agents/watcher_loop.py:2846`) gives `[6]` or the saved decision's list, after `_decision_refused` (`:2843`) has checked it with the same `validate_steps` (`:1298`).
- `approve` (`:2944`) gives the saved decision's list, checked in `_approval_preamble` (`:2864`).

Decisions come only from `decide`: `[6]`, a fixture's checked list, the gate's fixed `[3, 5, 6]`, or the full list `[1..6]`, which is not started. WATCHER, the practice loop and the gate all go through these.

- `test_F01_practice_stop_between_steps` (`tests/test_practice_loop_item54.py:1127`) now hands over `[3, 5, 6]`. It still asks that only Step 3 ran and that the refusal names the stop file.
- `test_practice_step5_accepts_step3_row_stamps` (`:1184`) now runs `[3, 5, 6]` under the real rule. It then runs `[3, 4, 5, 6]` with the list rule widened inside the test only, so that every earlier check on Step 4 stays.

**3.** I broke off real practice workspaces (made-up draws, Chapter 13 as its own process) on main's `agents/watcher_loop.py` and on item 27's, seven kinds of break, three starts each.

- An ordinary broken-off grade gives the same code and advice on both, both times. The red came from the test's stand-in: it had no ledger, no receipts and an empty `context.json`, which item 27's new check before sealing reads. The stand-in now has them (`:1236`), and both old checks stand.
- Where a record cannot be read or is damaged, item 27 said "start --loop again". A practice workspace refuses `--loop` (`PRACTICE_REQUEST_REQUIRED`, `:1563`). For a cycle stopped while sealing it named `scripts/make_loop_workspace.py`, the wrong tool for practice. If a half-written seal was found during the practice grade, the advice was only "operator decides", where main gave the recovery advice.

## What TFM can do now that it could not do before

Item 27 can land without taking anything from the practice loop. In a practice run:

1. A record that cannot be read names the file, says to run `scripts/practice/run_practice_loop.py run` again with the same options, and says what to do if the file cannot be put right (`:1870-1885`). Every start repeats it and writes nothing.
2. The recovery advice carries its command, `python3 scripts/practice/run_practice_loop.py setup` (`:380-384`). `run_practice_loop.py:362` prints the same text.
3. A cycle stopped with `partial_seal` or `readback_mismatch` gives that advice too, the first and the second time (`:385`, `:1677`, `:2191`, `:1860`).

Test for all three: `test_practice_interrupted_grade_advice_repeats`. `partial_seal` is tested; `readback_mismatch` shares its line and has no test of its own. With item 27's old program file this test is red (1 failed, 3 passed of the four cases). Outside practice every text is as item 27 had it. No step, state, code or file record changed: the correction is 17 lines added and 7 removed, all advice text and the choice of it.

## What I ran

Final files, CPU only, two threads, one test process at a time, no process killed for memory.

| File | Result | Highest memory |
|---|---|---|
| `tests/test_practice_loop_item54.py` | **46 passed** | 557 MB |
| `tests/test_watcher_loop_lane_a.py` (script) | 40 passed, 0 failed | 558 MB |
| `tests/test_b140_loop_staged_name.py` | 38 passed | 99 MB |
| `tests/test_why_report_flags.py` | 32 passed | 103 MB |
| `tests/test_watcher_b109_round_a.py` | 139 passed | 206 MB |
| `tests/test_walk_forward_gate_loop_hook.py` | 17 passed | 504 MB |

- The gate file was first 10 failed, 7 passed, because I had put its scratch under `/tmp`, and the gate refuses its state there (`STATE_ROOT_REFUSED`, all ten). On `/var/tmp`, the file's own default, it is 17 of 17. Use `/var/tmp` in the proof.
- Fixed paths, by grep before the runs: `/home/michael` stands in these files only in two comments (Lane A `:1578`, `:1793`). Pointers and ledgers are made in the test's own folder: item 54 under `tmp_path`, Lane A under `WL_SELFTEST_DIR` (`:51`), b140 by its own `point` (`:78`), the gate file under `U3_TEST_TMP` (`:30-31`).
- Lane A's planted faults: all 80 texts occur as often as before the correction. The faults themselves were not run.

**Not run:** `tests/test_loop_entry_replay.py` (VM101 only), Lane A's `--mutants`, the rest of item 27's proof list, any training, real Step 1 to 6, rig or GPU job, and items 45 and 47.

## The package

- `package_l180a.diff`: the whole of item 27. It **replaces `package_i27_land.diff`** and has one path more, `tests/test_practice_loop_item54.py`. On the base above it applies with no offset and no fuzz and gives these files byte for byte. On `534cc49` without item 59 it passes the check with an offset of 4 lines in `watcher_policies.json`.
- `delta_since_i27_land.diff`: only this correction, two files, for the reader.
- After landing (sha256): `agents/watcher_loop.py` `291534bd…`, `tests/test_practice_loop_item54.py` `9fbcb7a1…`; all in `SHA256SUMS`. The landing papers of item 27 (`landing_paths.txt`, `landing_list.txt`) must take these two values and the added path; the other four files are unchanged.

## Limits

1. Item 27's own limits stand as written, except that in a practice run limits 43 and 45 now come with the practice command.
2. With `loop_regime_search` at `replay`, the regime day's texts (`:2284-2292`, and `reject`) still say "start --loop again". It ships `off`. I read this and did not run a practice workspace with it on. It belongs to the regime route, which cannot be switched on usefully before item 16's second round.
3. The seven breaks were run by a probe that is not in the package; the kept test covers three of the kinds.
4. No independent attack has read this correction.

## What forbids "on"

The corrected advice has no switch: it acts from the landing on, in practice runs only. For item 27's switch nothing changes: it waits for item 16's second round, and the first loop run after that, with the owner's yes, in a replay workspace with pinned histories, turns it on.

Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw. Nothing was staged or committed.
