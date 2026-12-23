# ATTACK s595a on B179: no final grade before the target exists (build s584a)

**CONDITION MET.** With the new hold alone removed (every call of `_hold_until_target` a no-op), B179's own test file fails 8 of 12 tests: P01, P02, P03, P04, P07, P08, P09, P12. Each fails at an assertion about behaviour, with its own tag.
**No BREAK found.** One test GAP, three NITs. The known red has the cause the builder gave. The package is ready for Gemini's reading and for the lead's proof, with the runs in section 10 still to do on VM101.

**STOPPED-MEMORY: `tests/test_b183_ledger_header.py --mutants` (NEW), peak 4,096 MB, one process killed at the 4 GB limit, 10:37 PM.** I had split it into four parts side by side; that split is the likely cause. I did not retry it and ran no test after it. What was left unrun is in section 10.

Base: 9f3db39d86c9fb0d4250f2431c773d5e0c65ec4f
Scratch folder: `/home/michael/s595a_scratch` (all clones, `logs/`, `out/`, `bin/`). Nothing else was left on the machine.
I wrote none of the package. No commit, push, pipeline run, GPU, rig, ssh or network. Synthetic roots only.

## Prior record

**Searches run**
- `grep -rlE "B179|before the target (row )?exists|graded before staging"` over the catalog, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`.
- `grep -rnE "grade_record\(|grade_ledger\(|grade_sealed_ledger\("` and the state names over every `.py` file outside `docs`.
- The lead's inputs. `SHA256SUMS_lead`: all OK. The package has no `SHA256SUMS` of its own.

**Documents found:** row B179 (`docs/TODO_CONSOLIDATED.md:443`); ten B133, B193 and X-DESIGN-1219 papers in `docs/exchange/` that name B179 as its own row; `PRIOR_RECORD_B179.md`; the three ruling files.

| Item | Label |
|---|---|
| The defect; option (a) for every state with a target; no switch; bad-target lines stay as they are | ALREADY RECORDED (owner 2026-12-19 11:08 PM; 2026-12-22 6:58 PM and 8:29 PM) |
| Mutant "pending graded as miss" survives | ALREADY RECORDED (READY section 6; owner 2026-12-22 9:28 PM) |
| An old early final line still waits (P10) | ALREADY RECORDED. Which states wait and which do not: NEW, section 5 |
| `ERROR_NOT_FROZEN`, `ERROR_TARGET_MISMATCH`, `GRADED_*` cannot be made early | NEW, section 4 |
| No shipped test pins "target-level grades are not held" | NEW, G1 |

Nothing here CHANGES A RULING.
**Not searched:** VM101, SER8, the private repository, Drive, project files outside the repository. I read the Beta papers by grep hit only.

## 1. The package

- `git apply --check` and apply: clean. Changed: `pool_contract.py` (26 added, 3 removed) and the new test file (451 lines). Nothing else.
- Every hunk ties to section 3: the helper (`:1316-1328`, item 1); `grade_record` (`:1357-1360`, item 2); one call in `grade_ledger` (`:1528`, item 3), after the B133 conversion and before the three fields; docstring and comment (`:20-22`, `:137-139`, item 5). Target-level grades are not touched (item 4).
- No setting, flag or environment read. `FINAL_STATES`, the grade key and the line format are unchanged.
- "Stopped on" in READY names only the known red. It did not block the attack.
- **Owner ruling 8:29 PM (bad-target lines): kept.** P11 is green, and in 4,000 random ledgers every line without a valid target is equal to BASE in every field.

## 2. P01 to P12

New file, script and pytest form alike: BASE 4 of 12, NEW 12 of 12. Same red names as READY.
My tests are in `tests_s595a.py`: 25 passed. BASE there is the real `pool_contract.py` of `9f3db39`, loaded from git.

| Id | Verdict | What I ran |
|---|---|---|
| P01 | HOLDS | NEW exits 0, `not_counted`. BASE exits 3, twice in a row (`test_P01_release_on_base_waits`); the builder's P01 stops on BASE before the release |
| P02 | HOLDS | Both paths: a value of 1000, and an empty pool not marked abstain. Both release |
| P03 | HOLDS | `PENDING` early, `ERROR_MALFORMED` with the target |
| P04 | HOLDS | Also with line 1 a held abstention and line 2 a hit: line 1 keeps the slot, nothing is counted, exit 0 |
| P05 | HOLDS | `ERROR_SEAL_DAMAGED` early, equal to BASE in every field in the random ledgers; one notice (P05) |
| P06 | HOLDS | See below |
| P07 | HOLDS | A second run adds nothing. Fact: 3 ledger lines over 3 versions without the target give 3, 6, 9 grade lines |
| P08 | HOLDS | Counts and streak as stated. Fact: two early lines for one key count as two `PENDING` |
| P09 | HOLDS | The loop's real `check_grade`, hand-built cycle context (as READY says). BASE: `grade_not_counted` |
| P10 | HOLDS as a limit | Shown on files the real BASE code wrote, section 5 |
| P11 | HOLDS | Bad dates, lists, `None`, no target object |
| P12 | HOLDS | Live and replay, `grade_record` and `grade_ledger` |

**P06, two ways.**
1. 4,000 random ledgers, graded by BASE and by NEW (mixed kinds, two arms, lost receipts, damaged pins, live and replay). With the target present, every grade is equal in every field; all eight final states were reached. Without it, a grade differs only where BASE was final on a valid target. Then NEW is `PENDING` and keeps the line, its sha, the arm, the target and the first slot.
2. The existing suites run on a scratch copy that repeats every `grade_ledger` and `grade_record` call on BASE code and compares: 7,815 grades compared, 0 unexpected differences. 25 of them were held, as designed. Eleven suites and the B179 file count here. `test_grading_link.py` counts only in part: 16 of its 62 tests stopped in set-up on a folder left by a run I had stopped.

This compares grades, not grade files: the files carry the time of the run.

## 3. Mutants

Clean control first: B179 12/12, B133 56/56, B193 14/14, K3 13/13 (its control KX0 crashes on BASE too).

| Mutant | B179 file | B133, B193, K3 |
|---|---|---|
| **Hold removed everywhere (owner's condition)** | **KILLED**: P01-P04, P07-P09, P12 | survives all three |
| Half: removed in `grade_record` only (= MP2) | KILLED: P12 | survives |
| Half: removed in `grade_ledger` only (= MP3) | KILLED: P01-P04, P07-P09, P12 | survives |
| MP1 hold only `ABSTAINED` | KILLED: P02, P03, P04, P07, P08, P12 | survives |
| MP4 hold when the target exists | KILLED: P01-P04, P06, P09, P12 (P08 stops in its set-up) | KILLED: 31 of 56, 14 of 14 (in set-up), 6 of 13 |
| MP5 hold `ERROR_SEAL_DAMAGED` | KILLED: P05 | survives |
| MP6 `first_for_key` true on a held `SUPERSEDED` | KILLED: P04, P07, P12 | survives |
| Mine: hold after the three fields are set | KILLED at assertions by P07, P08. P01-P04 and P12 crash (`KeyError`), which I do not count | survives |
| Mine: target-level grades held as `PENDING` too | **SURVIVED**, see G1 | survives |
| Mine: the same helper called on target-level grades | survives, and changes nothing: those two states are not final | survives |

The builder's `--mutants`: `MUTANTS 6/6 KILLED`, as in READY. Only the B179 file guards the hold.

**G1 (GAP, tests only).** Section 3 item 4 says target-level grades are not held. The code obeys. No shipped test notices if it stops obeying. Chapter 13 asks only for the latest draw of its version, so the target is always there and this cannot happen in the real path today. `test_E3_target_level_grades_are_not_held` kills the mutant.

## 4. The eight final states

| State | BASE, target absent | NEW, target absent | Target present, both |
|---|---|---|---|
| `ABSTAINED` | final | `PENDING` | same |
| `ERROR_VALUE` | final | `PENDING` | same |
| `ERROR_MALFORMED` (valid target, no receipt) | final | `PENDING` | same |
| `SUPERSEDED` | final | `PENDING` | same |
| `GRADED_HIT`, `GRADED_MISS` | `PENDING` | `PENDING` | same |
| `ERROR_NOT_FROZEN` | `PENDING` | `PENDING` | same |
| `ERROR_TARGET_MISMATCH` | `PENDING` | `PENDING` | same |

Live and replay agree. Replay does not make `ERROR_NOT_FROZEN` or `ERROR_TARGET_MISMATCH` at all.
The last three rows are only made after the grader has found the target's row (`pool_contract.py:1239` in BASE returns `PENDING` first). So the hold never acts on them, and the comment that `ERROR_TARGET_MISMATCH` stays true on later versions is untouched. `GRADED_*` cannot be reached without the row; the hold is now a second guard for it.

## 5. Grades made before this change

A grade file written by BASE, then graded by NEW on a version with the target. NEW never writes a new line for the old final line.

| Old early final line | Alone | With a newer good line for the same arm and target |
|---|---|---|
| `ABSTAINED` (first record) | release exit 3, no line on the candidate | exit 3: the newer line is `SUPERSEDED`, no governing grade |
| `ERROR_VALUE` (first record) | exit 3 | exit 3, the same |
| `SUPERSEDED` (second record) | exit 0: the first record governs | exit 0 |
| `ERROR_MALFORMED` (no receipt) | exit 0: `ERROR_SEAL_DAMAGED`, with notice | exit 0: the newer line is graded and counted |

What the owner needs to know: if a real grade file already holds an early `ABSTAINED` or `ERROR_VALUE` on a first record, that draw's release still waits after this lands, and a new seal does not free it. I did not open the real files. Repair is out of scope.

**Damage after an early grade (READY limit 3, there "by reading").** Run: receipts lost, bytes changed, ledger gone, each after an early `ABSTAINED` or `ERROR_VALUE`. The due grade is `ERROR_SEAL_DAMAGED`, exit 0, one notice, on BASE and on NEW alike. So this is not a change made by B179.

## 6. The known red, and the change for the fix round

`tests/test_grading_code_gates.py`: BASE all gates pass, 13 of 13 mutants killed. NEW all gates pass, 12 of 13; "pending graded as miss" SURVIVED. Cause confirmed, one edit at a time on U1:

| Edit to NEW | U1 |
|---|---|
| none | passes |
| the mutant alone | passes (survived) |
| the hold lets `GRADED_*` through, alone | passes |
| both | fails at `pending` |
| the mutant, and no hold in `grade_record` | fails at `pending` |

**For the fix round** (`fix_i_for_the_fix_round.diff`, not applied to anything but scratch):
- `load_mutant` accepts several edits for one mutant.
- That one mutant also changes the hold's state test to `if g["state"] not in FINAL_STATES or g["state"] in IN_HIT_RATE or not isinstance(record, dict):`.
- Result in scratch: `ALL PASS, ALL MUTANTS KILLED`, 13 of 13.
- Add `test_E3_target_level_grades_are_not_held` to the B179 file (G1).

## 7. Section 5 suites

Each file alone, in both trees. "Same" means the same counts and the same red names.

| Suite | BASE | NEW | READY (NEW) |
|---|---|---|---|
| `test_grading_code_gates.py` | gates pass, 13/13 killed | gates pass, 12/13 killed | same as mine: the known red |
| `test_watcher_loop_lane_a.py` | 30/30 | 29/30, then G03 alone 6/6 | 30/30. See below |
| `test_grading_link.py` | 61 of 62, red G61 | same | same |
| `test_stage_release_k3.py` | 13/13, control KX0 crashes | same | same |
| `test_c13_audit_result_g.py`, `G_BASE_ROOT` set | 10/10 | same | 9/10 without it, passes with it |
| `attack_s439a` | 172 passed, 6 skipped | same | same |
| `attack_s445a` | 238 passed, 2 xfailed | same | same |
| `attack_s450a` | 46 passed, 4 xfailed | same | same |
| `test_attack_s474a.py` | 13/13 | same | same |
| `test_b183_ledger_header.py` | 18 | same | same |
| `test_b183_reader_survey.py` | 11 passed, 3 xfailed | same | same |
| `test_b189_attack_s529a.py` | 57 passed, 2 xfailed | same | same |
| `test_k4_outcome_known_backfill.py` | 75 | same | same |
| `test_lost_receipt_b193.py` | 14/14 | same | same |
| `test_outcome_known_k125.py` | 11 | same | same |
| `test_proof_select.py` | 287 | same | same |
| `test_seal_damaged_b133.py` | 56/56 | same | same |
| `test_u1_attack_s483a.py` | 29 | same | same |
| `test_u1_attack_s489a.py` | 71 | same | same |
| `test_u2_walk.py` | 17 | same | same |
| `test_walk_forward_gate_core.py` | 28 | same | 27 of 27: READY counts functions, pytest counts cases |
| `test_walk_forward_gate_loop_hook.py` | 17 | same | 12 of 12, the same reason |
| `test_switch_check.py` | 15/15 | same | same |

**One red in NEW that did not stay: `test_watcher_loop_lane_a.py` G03.** It failed once, `IndexError` at `:769`, in the split run. Reruns: alone 6 of 6 in NEW and 6 of 6 in BASE; BASE also 24 of 24 with six at a time; and it passed in my comparison copy, which has the same NEW code.
Likely cause, by reading: the gate waits for any Chapter 13 stub process (`:764`). The loop first starts a short `--help` one (`agents/watcher_loop.py:903`). If the gate sees that one, it is gone 0.3 s later. The real stub sleeps 40 s before it grades, so no grade is made before the failing line. I had a run ready to show the race on both trees; the memory stop came first. So the cause is not proved.

**INCOMPLETE on this machine: `tests/test_loop_wiring.py`, `tests/test_loop_entry_replay.py`.** I ran only their shared set-up step, in both trees, because the second file starts `watcher_agent.py --loop`. It stops with: `OFFLINE_CHECK_FAILED: node 'localhost' declares worker_hostname 'zeus-ubuntu-vm' but this machine reports 'kamrui'`. The lead runs them on VM101.
`tests/test_hash_fields_b7_b9_b10_b11.py` was not run, as ordered.
`tests/test_switch_check.py` checks the switch checker on a small repository of its own. It made its commit there, in my scratch folder, and was not refused. The package adds no switch.
**No existing test turned red because it expected an early final grade.**

**The other suites' own mutants, in NEW** (the check READY left as `@@MUT@@`):

| Suite | Mutants in NEW | Changed from KILLED to SURVIVED |
|---|---|---|
| `test_grading_code_gates.py` | 12 of 13 killed | "pending graded as miss" (known) |
| `test_stage_release_k3.py` | 22 of 22 | none |
| `test_seal_damaged_b133.py` | 87 of 87 | none |
| `test_outcome_known_k125.py` | 15 of 15 | none |
| `test_c13_audit_result_g.py` | 17 of 17 | none |
| `test_walk_forward_gate_loop_hook.py` | its mutant tests pass inside the 17 | none |
| `test_b183_ledger_header.py` | 13 of 14 killed, MB3 has no verdict | none seen. STOPPED-MEMORY |
| `test_grading_link.py` (85), `test_watcher_loop_lane_a.py` (51) | **not run** | not known |

BASE was not rerun for a mutant that NEW kills: it cannot have changed to SURVIVED.

## 8. B161

`package_b161.diff` and B179 apply together. `tests/test_b161_sealed_write_back.py`: 43 passed with B161 alone, 43 passed with both. B179's file is 12 of 12 there. No B161 gate changes its state.

## 9. READY against the code

- Every line number in READY section 1 is right. The section 5 counts I reran match, apart from the two rows explained in the table.
- READY's logs are in `~/s584a_scratch/logs`, not `/tmp`. That folder is deleted at landing, so they do not last. I relied on my own runs.
- **N1 (NIT).** READY has the unfilled `@@MUT@@`, and the package has no `SHA256SUMS`. Section 7 has the missing result.
- **N2 (NIT).** The new docstring (`:20-22`) and comment (`:137-139`) say such a record "is PENDING" until the target exists. It can also be `ERROR_STALE` (producer dataset not found) or `ERROR_SEAL_DAMAGED`, as on BASE. "Never final" would be exact.
- **N3 (NIT).** READY limit 3 reads like a new effect. It is the same on BASE (section 5).
- The 12 core-list rows of READY outside section 5 (`test_why_report_flags.py` to `test_r19_score_carryover.py`, and `scripts/todo_landing_check.py`) were **not rerun**: my queue reached them after the memory stop. They do not count until the lead's proof runs them.

## 10. Limits of this attack

- Files ran one at a time. Long files were split into 3 to 6 parts of the same file, side by side, under one 4 GB limit.
- With six parts, `test_grading_link.py` peaked at 3,662 MB. I stopped the next such job myself at 3,128 MB and reran it in three parts. My runner first logged that stop as a memory stop; it was not one.
- **Still to run, on VM101:** `test_loop_wiring.py`, `test_loop_entry_replay.py`; the mutants of `test_b183_ledger_header.py` (killed here), `test_grading_link.py` and `test_watcher_loop_lane_a.py`; the core list.
- Available memory at every start was between 19,757 and 20,779 MB; each number is in `~/s595a_scratch/results.txt` and in the log. The solar agent and the recorder were still running after the memory stop.
- B161's own mutants were not run.
- P09 is `check_grade` on a hand-built context, not a whole loop run. That proof is the two suites on VM101.
- Nothing here measures hit rate. No count in a hit rate changes: held lines were never counted.

## For the owner

1. **Your condition is met.** Eight B179 tests fail, each at a behaviour assertion, when the hold alone is removed. Option (i) can go into the fix round as in section 6.
2. **G1:** recommend adding the one small test in the same fix round. No production change.
3. **Old early lines:** recommend the lead checks the real grade file, read-only, for an early `ABSTAINED` or `ERROR_VALUE` before landing. Only those two still block a release.
4. No existing test changed meaning, apart from the known mutant.
5. **Ready for Gemini's reading: yes.** Ready for the lead's proof: yes, after the fix round of section 6, with the VM101 runs of section 10.
6. **Memory:** one job of mine was killed at 4 GB: `tests/test_b183_ledger_header.py --mutants`, peak 4,096 MB. Recommend it runs on VM101 unsplit.
