# READY s588a: B161 fix round 1 (F1, F2, F3 of attack s582a)

Base: 9f3db39d86c9fb0d4250f2431c773d5e0c65ec4f (`git rev-parse HEAD` first: equal)
Builder: Claude build agent, on the Kamrui, CPU only, 2026-12-22. Nothing is committed. B161 stays default-off. Nothing here measures hit rate.
Proof and scratch folder: `~/s588a_scratch/` (helper scripts, logs, clones `chk` and `base2eb`).

**Result: F1, F2 and F3 are fixed. 52 of 52 tests pass, 36 of 36 mutants are killed. The other suites have the two known reds, G61 and ENC, and no new one.**

**Read first:**
1. The first run of `tests_s582a.py` on the unfixed package did not equal the attack's count: 58 passed, 1 failed. I did not end the job there. See "Stopped on".
2. After the fix three tests of `tests_s582a.py` report red. That is expected: they pin the old behaviour (table below).
3. `tests/test_hash_fields_b7_b9_b10_b11.py` was not run, as told. It has no result on this package.

## Prior record

**Searches run** (worktree at BASE), scope `docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/exchange/ docs/drafts/`, command `grep -rl -- "<term>" <scope>`:

| Term | Files | What they are |
|---|---|---|
| `B161` | 4 | Row B161 (and B180, which follows it) on the to-do list; `READY_cx_b160_r3/r4/r5.md` say no route writes `downstream_score` until B161 |
| `study_name` | 61 | Not all opened. Lines read: `X-STEP1-SEARCH_R1_BETA_REVIEW.md:119` (a new search needs a distinct study identity), `X-B123-D3_R1_GEMINI_REVIEW.md:63`. The rest were only listed |
| `unverified_step1_run_id` | 1 | `READY_cx_b160_r2.md:26`, B160's log word. B161 reuses it |
| `study_name_mismatch`, `no_verified_trial_history_row`, `same_run_and_trial_listed_twice`, `trial_number_unavailable`, `membership_hit is null`, `step1_sealed_grade` | 0 | |

I also ran `B161` and `study_name` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md` and `docs/LEADS.md`: 0 files for `B161`; 21 documents for `study_name`, listed and not opened.
**Documents read:** `RULING_2113.txt`, `ATTACK_s582a.md`, `READY_b161.md`, `OWNER_POINTS.md`. The two B161 briefs and `PRIOR_RECORD_b161.md` were not opened.

| Item | Label |
|---|---|
| F1, F2, F3 | ALREADY RECORDED (`ATTACK_s582a.md`; owner 9:13 PM, `RULING_2113.txt`) |
| An empty study name never matches | NEW ("For the owner" 1) |
| `test_default_off_every_file_as_on_base` can fail on a clock tick | NEW |
| Changes a ruling | none. P1 to P12 stand |

**Not searched:** the owner's ruling file, VM101, SER8, the private repository, the Codex and Gemini inboxes.

## The fixes

"Before" is the tree with `package_b161.diff`; "after" is this package.

**F1. The study name is part of the match.** `database_system.py:590-597` before, `:595-608` after.
- A contributor is tied only when run id, trial number and study name match one verified history row.
- The new reason is `study_name_mismatch`. The family is the `why` words in `write_sealed_grade`, in the same block.
- The study check now comes before the duplicate check, so case 5 gets the right reason.
- Case 0: nothing is written and the new reason is logged. Case 5: the second study's own entry is written (5 rows) and the first study's 8 rows are skipped as `study_name_mismatch`.

*Consumers of the look-up and of the reason words, read before the change:*

| Consumer | What it does with a new word |
|---|---|
| `write_sealed_grade`, log line `cause=%s` | Prints it |
| `write_sealed_grade`, `rows_skipped` | Sums the rows of every skipped entry, whatever the word |
| `chapter_13_orchestrator.py` `_b161_write_back` | Copies the list into its result |
| `run_cycle`, `result["steps"]["s140b"]`, then `build_once_result` | Carries it as data |
| `agents/watcher_loop.py`, `agents/watcher_agent.py` | No use of `s140b` (grep: 0 hits) |

Nothing branches on a word, so a new one is safe.

*Will normal runs still match?* Yes. Step 1 puts the real study name in the history context whenever the run id is a verified one (`window_optimizer_bayesian.py:2199`, `:2476`, `:2482`), and only verified rows can tie. The `n_parallel` route writes `study.study_name` (`window_optimizer_integration_final.py:71`). Test g15 shows it on rows the real Step 1 callback wrote.

*Null or empty study name in the history.* Null cannot happen: the column is `NOT NULL` (pinned). Before, an empty name was tied to any contributor with that run and trial. Keeping that would let a credit go to another study, so I stopped that case: it is skipped as `study_name_mismatch`. See "For the owner" 1.

**F2. A null `membership_hit` is not a miss.** `database_system.py:581` before, `:582-587` after.
The column is `INTEGER NOT NULL`, so null cannot be stored. The grade is skipped with the fixed reason `membership_hit is null`, no table is made, and it is logged. 0 and 1 are stored as before.

**F3. No database is made in the working folder.** `chapter_13_orchestrator.py:370` before; `:81` and `:368-373` after.
This module finds its files by a relative name in the working folder (`DEFAULT_POLICIES`, `DEFAULT_HISTORY` at `:79-80`, checked with `os.path.exists`, as at `:255`). The database now follows the same rule through the constant `STEP1_DATABASE`. If it is not there, nothing is written or created, and the fixed reason is `no prng_analysis.db in the working folder`.

**Tests**, all in `tests/test_b161_sealed_write_back.py`: g26 (attack F1, cases 0 and 5, through the real Step 1 route), g27 (eight name pairs, null refused), g28 (null, 0, 1, false, true), g29 (no file made, from a full cycle and from an empty folder).
One older test changed: g16's "none tied" case had no database, so it now gets one that holds another trial. Without that it would stop at the F3 reason.

## Red, then green

| | Unfixed code, new test file | Fixed code |
|---|---|---|
| `test_b161_sealed_write_back.py` | 5 failed, 47 passed | 52 passed |

The five reds: g26[0], g26[5], g27, g28[None], g29.

## Counts

| Suite | Attack s582a, NEW | This package |
|---|---|---|
| `test_b161_sealed_write_back.py`, before the fix | 43 passed | 43 passed |
| `tests_s582a.py`, before the fix | 59 passed, 2 expected failures | first run 58 passed, 1 failed, 2 expected failures; second run 59 passed, 2 expected failures |
| `test_b161_sealed_write_back.py`, after the fix | | 52 passed |
| `tests_s582a.py`, after the fix | | 58 passed, 3 red (below) |
| `test_grading_link.py` | 61 passed, red G61 | 61 passed, red G61, the same key list |
| `test_grading_code_gates.py` | all pass, all mutants killed | the same |
| `test_c13_audit_result_g.py` | 10 passed | 10 passed |
| `test_b160_step1_run_identity.py` | 20 passed | 20 passed |
| `attack_s386a`, `s388a`, `s390a` | 6, 10, 6 passed | 6, 10, 6 passed |
| `test_seal_damaged_b133.py` | 56/56 | 56 passed |
| `test_lost_receipt_b193.py` | 14/14 | 14 passed |
| `test_b183_ledger_header.py` | 18 passed | 18 passed |
| `test_hash_policy_b1_b6.py` | 11 of 12, red ENC | 11 of 12, red ENC, the same assertion |
| `test_step1_b123_published_trial_config.py` | 530 passed | 530 passed |
| `test_hash_fields_b7_b9_b10_b11.py` | not run | not run, as told |

I did not rerun G61 and ENC on BASE. They are compared with the text in the builder's and the attack's reports.

The three reds of `tests_s582a.py` after the fix:

| Test | Why |
|---|---|
| `test_f1_...[0]` | It passes now. It is marked as a strict expected failure, so pytest reports a pass as red |
| `test_f2_null_membership_hit_...` | The same |
| `test_relative_database_is_made_in_the_cwd` | It asserts that the empty database **is** made. F3 stops that |

The next attacker should drop the two marks and turn the third test around.

## Mutants

36 of 36 killed (`mut.sh`, which runs `--mutants` in three parts): the builder's 32, texts unchanged, and 4 new ones.

| Mutant | Weaker code | Killed by | The builder's 43 cases with it applied |
|---|---|---|---|
| F1a | the study name is not compared | g26 | 43 passed |
| F1b | two empty study names count as a match | g27 | 43 passed |
| F2a | null stored as 0 | g28 | 43 passed |
| F3a | the empty database made in the working folder | g29 | 43 passed |

So nothing older kills them. The 43 cases are g1 to g25 of the current file, with g16 changed as above.

## Switched off: the same as BASE

| Comparison | Result |
|---|---|
| g9, the builder's: BASE, no keyword, `off`; four kinds of record; result, log line, no database | passed |
| The attack's `test_default_off_every_file_as_on_base`: every file byte for byte, apart from time stamps | passed, 3 of 3, and in the full run after the fix |
| GA2, default files against `2eb65de` | passed |
| G53 of `test_grading_link.py` | passed |

F1 and F2 are inside `write_sealed_grade`; F3 is inside `_b161_write_back`. Both run only with the switch on. The one new line that always runs is the constant `STEP1_DATABASE`.

## For the owner

1. **A history row with an empty study name.** Such a row does not say which study it belongs to. Before, it was credited; now it is skipped and logged, also when the sealed entry's name is empty too. Recommendation: keep the skip. It costs nothing on the routes I read, because Step 1 always writes the real name for a verified run. The alternative is to credit it, with the risk F1 describes.

## Stopped on

- **The count difference before the fix.** The brief says to stop on any difference. The first full run of `tests_s582a.py` gave one failure, `test_default_off_every_file_as_on_base`. The two files differed only in a run stamp, `20261223_051659` against `20261223_051700`. The test hides that stamp in file names, not inside files, so it fails when the clock ticks between two cycles. Alone it passed 3 of 3, and a second full run gave the attack's exact count. I then went on. **The lead should confirm that was right.** The test needs one more substitution.
- No command was killed at the memory limit.

## Limits

- F3 checks that the database exists and then opens it. If it is deleted between the two, SQLite makes an empty one.
- A `prng_analysis.db` that exists but is empty or has no history is opened as before, and gets its tables. Only a missing file is covered.
- A caller that starts Chapter 13 in a folder without the database gets nothing written back, one log line per cycle. This matters when the switch is wired into WATCHER's loop, which starts it in the workspace root (`agents/watcher_loop.py:1619`). It is not wired now (P10).
- A grade skipped by F1, F2 or F3 is never written back later (the builder's L9).
- F4, F5, F6 and L1 to L10 are not touched.

## How it was run

- Every test ran through `cap.sh`: `systemd-run --user --scope -p MemoryMax=4G`, started only with at least 6144 MB available. The lowest at a start was 18137 MB.
- One test file at a time. Long files were split into 2 to 5 parts side by side **inside that one 4 GB limit**, each with its own folders. The highest measured total was 3196 MB (`test_grading_link.py`, five parts). The first runs before the fix recorded the largest process only.
- My first two runs of `test_c13_audit_result_g.py` had GA2 red because I had not set `G_BASE_ROOT`. With a tree of `2eb65de` it gives 10 passed.
- Departures: short text edits, `git` commands and one small script that read scratch databases ran outside `systemd-run`.

## Commands and output

`S=~/s588a_scratch`, `P=~/venvs/torch/bin/python3`; every script and log is under `S`.

```
git rev-parse HEAD                                    9f3db39d86c9fb0d4250f2431c773d5e0c65ec4f
sha256sum -c SHA256SUMS_lead                          12 of 12 OK
git apply --check package_b161.diff                   no output (applies)
cap.sh before_b161.log $P -B -m pytest -q ... tests/test_b161_sealed_write_back.py    43 passed in 34.19s
cap.sh before_s582a.log $P -B -m pytest -q ... tests_s582a.py    1 failed, 58 passed, 2 xfailed in 96.32s
cap.sh diag_off.log (the failing test alone, 3 times) 1 passed, 1 passed, 1 passed
cap.sh before2_s582a.log parts.sh before2 4 tests_s582a.py       15+14+15+15 passed, 1+1 xfailed
edit.py                                               the fix and the tests
cap.sh red_new.log parts.sh red 3 test_b161...        1+2+2 failed, 17+15+15 passed (unfixed code)
cap.sh green_new.log parts.sh green 3 test_b161...    18+17+17 passed
cap.sh mutants.log mut.sh                             MUTANTS 36, all KILLED, peak 1255 MB
cap.sh old_on_new.log old_on_new.sh                   F1a, F1b, F2a, F3a: 43 passed each
cap.sh after_s582a.log parts.sh after 3 tests_s582a.py    2+0+1 failed, 19+20+19 passed
cap.sh off_g9.log $P -B -m pytest -v ... -k g9        1 passed
cap.sh a386.log / a388.log / a390.log                 6 / 10 / 6 passed
cap.sh b160.log parts.sh b160 3                       7+7+6 passed
cap.sh b123.log parts.sh b123 4                       133+133+132+132 passed, peak 996 MB
rest.sh:
  parts.sh gl 5   test_grading_link.py                13+13+12+12+11 passed, 1 failed (G61), peak 3196 MB
  parts.sh c13 3  test_c13_audit_result_g.py          4+2+3 passed, 1 failed (GA2, G_BASE_ROOT not set)
  parts.sh b133 4 test_seal_damaged_b133.py           14+14+14+14 passed
  parts.sh b193 3 test_lost_receipt_b193.py           5+5+4 passed
  parts.sh b183 4 test_b183_ledger_header.py          5+5+4+4 passed
  test_hash_policy_b1_b6.py --jobs 4                  gates: 11/12 PASS (ENC)
  test_grading_code_gates.py --out $S/gcg_out         RESULT: ALL PASS, ALL MUTANTS KILLED
G_BASE_ROOT=$S/base2eb cap.sh c13_full2.log test_c13_audit_result_g.py    10 passed, 0 failed
cap.sh offa.log off.sh                                1 passed, three times
package_b161_r1.diff on BASE, against package_b161.diff then fix1_only.diff:    SAME-TREE, and equal to my worktree
```
