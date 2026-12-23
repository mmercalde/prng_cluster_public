# READY: B179 fix round 1 of 2 (s609a)

Task s609a, 2026-12-23. Team Alpha build agent (Claude), on the Kamrui, CPU only. No commit, push, branch, pipeline run, GPU, rig, ssh or network.
**State: done. Nothing is stopped on.** No production code changed. One docstring entry and one comment in `pool_contract.py` changed (N2).

Base: eb11b1b902b2fcd89317cd3c74960e6df0755d99

Proof and scratch folder: `/home/michael/s609a_scratch` (one folder: clones `base` and `pkg`, `logs/`, `out/`, `tmp/`, `run.sh`, `reasons.py`). Nothing else was left on the machine.

## Prior record

**Searches run, at BASE_SHA**
- `grep -lE "B179|_hold_until_target"` over the catalog, `docs/TB_RULING*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`; `B179` in `docs/exchange` and `docs/drafts`.
- `M62`, `M65`, `MA57` as words in every `.md` and `.txt` under `docs`, and in the `~/*_inputs` folders of this machine; their gates `G45`, `G50`, `G53`; `NOT APPLIED`; `surviv`.
- The attack `ATTACK_s595a.md` (in full), the first `READY_B179.md`, the lead's `S10_RESULT.txt`. All checksums OK; the package sha256 starts c364ab78ba31ee88.

**Documents found**
- Row B179, `docs/TODO_CONSOLIDATED.md:445`. It still says "OPEN, not built" and does not hold the option (a) ruling. The lead updates it at landing.
- Owner rulings, read in the lead's copies in `~/b179_attack_inputs`: option (a), 2026-12-19 11:08 PM (as quoted in `PRIOR_RECORD_B179.md`); "B179: no switch.", 2026-12-22 6:58 PM; bad-target lines stay as they are, 8:29 PM; option (i) in the fix round, on a condition, 9:28 PM.
- The attack met the condition: B179's own tests fail when the hold alone is removed.
- In `docs/exchange`: ten B133, B193 and X-DESIGN-1219 papers name B179. Found by grep, not read again.

| Item | Label |
|---|---|
| Option (i) for the mutant "pending graded as miss" | ALREADY RECORDED (owner 2026-12-22 9:28 PM; attack section 6) |
| G1, the test for target-level grades | ALREADY RECORDED (attack section 3) |
| N1 to N3 | ALREADY RECORDED (attack section 9) |
| Mutants M62 and M65 survive | ALREADY RECORDED, but only in untracked B133 papers (section 5) |
| Mutant MA57 is not applied | NEW as a record: I found none that names it (section 5) |

Nothing here CHANGES A RULING.
**Not searched:** VM101, SER8, the private repository, Drive, project files outside the repository, the original ruling file.

## 1. Refit

`git apply --check` and apply on HEAD: clean. `git diff 9f3db39 HEAD` is empty for `pool_contract.py` and for `tests/test_grading_code_gates.py`. This agrees with the lead.

## 2. What this round did

| Item | Done | Result |
|---|---|---|
| Option (i) | Yes, the attack's diff unchanged; it applied clean | The mutant is KILLED. U1 fails with `GateFail: pending`, the check on a target that is not there yet. It is the same reason as on BASE |
| G1 | Yes: `test_E3_target_level_grades_are_not_held`, and mutants MP7 and MP8 | Green in NEW. Both mutants are KILLED by E3 |
| N1 | Partly. This folder has a `SHA256SUMS`. The first READY is a read-only input, so its `@@MUT@@` stays | The missing result is in the attack's section 7. The lead's VM101 run adds the three suites the attack did not finish |
| N2 | Yes, text only, in `pool_contract.py` | It now says "never given a final state", and names `ERROR_STALE` and `ERROR_SEAL_DAMAGED` as still possible |
| N3 | Not edited, for the same reason as N1. Corrected here | Limit 3 of the first READY is not a new effect. Damage after an early abstention gives `ERROR_SEAL_DAMAGED` on BASE too (attack section 5) |

**Option (i), each edit alone** (`logs/reasons_new.log`):

| Edit to NEW | U1 |
|---|---|
| the miss edit alone | passes |
| the hold edit alone | passes |
| both (the mutant now) | fails at `pending` |

`load_mutant` still stops if any one of the texts is not found. No mutant died from that.
The other 12 mutants have the same result as on BASE, and each dies with the same message (`logs/reasons_new.log`, `logs/reasons_base.log`; the full lines are equal).

**E3, what it checks.** One arm sealed an abstention. A second arm sealed nothing. The target is not in the version. Three cases: nothing sealed, live; nothing sealed, replay; receipts lost.
- The second arm must get `ERROR_MISSING`, `ERROR_MISSING` and `ERROR_SEAL_DAMAGED`.
- The first arm must be `PENDING` in the same call, so the hold is seen at work next to a grade it must leave alone.
- That second point is mine; the attack's test did not have it. It is also why E3 is red on BASE: there the abstention is final early. The target-level grade is the same on BASE.

**The new mutants** (in the file's list, in memory only):
- MP7 turns both target-level grades into `PENDING` when the target is absent. E3 fails: `nothing sealed: [(1, 'PENDING'), (None, 'PENDING')]`.
- MP8 does this only for `ERROR_SEAL_DAMAGED`. E3 fails: `receipts lost: [(1, 'PENDING'), (None, 'PENDING')]`.

**N2 changes the hash of `pool_contract.py`, not its code.** The syntax tree without the module docstring is equal to the package's. The file is 2 lines longer, so line numbers after the docstring in the first READY are 2 too low. The lead's VM101 results were made on the file before this text change (sha256 starts 6c539c30dae76252; now 5bd23b9077f021f5).

## 3. Runs, NEW and BASE

NEW is this worktree. BASE is a clean clone of eb11b1b. The B179 test file does not exist on BASE, so it was copied in after the other BASE runs. venv `~/venvs/torch`.

| File and form | NEW | BASE |
|---|---|---|
| `tests/test_b179_no_final_before_target.py`, script | 13 of 13 | 4 of 13. Red: E3, P01, P02, P03, P04, P07, P08, P09, P12 |
| same, pytest | 13 passed | 9 failed, 4 passed; the same names |
| same, `--mutants` | 8 of 8 KILLED | not run: the mutants change text that BASE does not have |
| `tests/test_grading_code_gates.py --out <scratch>`, gates | 13 of 13 | 13 of 13 |
| same run, its mutants | 13 of 13 KILLED | 13 of 13 KILLED |

Red in NEW: none. The BASE reds are the defect this package fixes. P01 to P12 are as in the first READY.

`test_loop_wiring` and `test_loop_entry_replay` were not run here, as ordered.
No other suite was rerun after the N2 text change. The lead's targeted proof covers them.

**STOPPED-MEMORY: none.** Every run had its own 4 GB limit and ran alone. The highest peak was 608 MB. Available memory at each start was at least 19,555 MB.

## 4. The diffs

- `package_b179_r1.diff`: everything against HEAD.
- `round1_only.diff`: this round alone, on top of `package_b179.diff`.

Checked in a clone: the first alone, and the old package plus the second, both give the three files of this worktree byte for byte.

## 5. The three mutants in the lead's rerun that did not die (status only, not fixed)

| Mutant | Already named? | Cause |
|---|---|---|
| `test_grading_link` M62 (G50) | Yes: `READY_s423a.md:167-173`, `ATTACK_s430a.md:184-205`, `READY_s437a.md:369` | B133 (`34caccf`) made G50 blind to it. The same change is mutant MB18 of `tests/test_seal_damaged_b133.py:152`, credited to SD13; the attack s595a had that suite at 87 of 87 killed |
| `test_grading_link` M65 (G53) | Yes: `READY_s423a.md:168,219`, `ATTACK_s430a.md` F11 and `:207-216` | Since B160 (`59256bd`) neither branch writes the score, so the mutant changes only a reason text and a log line. That attack calls it equivalent and its label stale |
| `test_watcher_loop_lane_a` MA57 (G45) | No record found that it is stale. Older records have it KILLED (`docs/drafts/item6_v1/READY_ITEM6_FIX_R1_NA_NC_20261130.md:69`) | By reading: `c265d3c` (walk-forward gate) added `and not gate_rebuild_bound(ctx, dec)` to that line (`agents/watcher_loop.py:390-391`). The mutant's text (`tests/test_watcher_loop_lane_a.py:227-228`) was not updated |

- The papers on M62 and M65 are in `~/b133_attack2_inputs` on this machine. They are not in the repository.
- **None of the three has a row on the master list.** In the tracked records I found M62 and M65 only as KILLED, or as survivors of an early run that was then fixed.
- What this leaves open: with MA57 not applied, no mutant shows that G45 guards the "[6] only" rule. I did not check whether another suite does.
- Recommendation for the lead: one row for all three.

## 6. Stopped on

Nothing.

## 7. Limits

1. The stated limits of the first READY stand, with limit 3 read as in N3 above.
2. E3 reaches the target-level grade through `grade_ledger` only. Chapter 13 asks only for a due target its version holds, so the real path does not get there today (attack G1).
3. Nothing here measures hit rate.
