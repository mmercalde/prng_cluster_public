# READY: B179's landing set on `b11ce2f` (s656a)

Code fault found: **none**. Gemini's three suggestions are all confirmed (`VERIFY_GEMINI_s656a.md`). One test-only line was added (Q6).

## Prior record

**Searches run** at `b11ce2f`:
- `/bin/grep -rlE 'B179|_hold_until_target|load_mutant'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`: no hit.
- `B179` in `docs/TODO_CONSOLIDATED.md`: its own row only. In `docs/exchange/`: 11 B133, B193, X-DESIGN-1219 and X-DECLARED-TEST papers; the lines in two of them were read, the rest are grep hits only. In `docs/drafts/`: none.
- The ten input files; `SHA256SUMS_lead` all OK.

**Documents that decide this:** the owner's rulings in `RF_CITED.txt` (option (a), RF:3074; "B179: no switch.", RF:4983; bad-target lines stay, RF:5054; option (i), RF:5093; "the two text lines in `pool_contract.py` stay", RF:5263); the attack `ATTACK_s595a.md` (no BREAK); fix round 1 `READY_B179_r1.md`; `S10_RESULT.txt`; Gemini's review; the brief's ruling of 2026-12-23 12:41 PM (verify the three; the Q6 assert is not a round).

| Item | Label |
|---|---|
| The defect, the fix, option (i), gate E3 | ALREADY RECORDED (row B179, attack, READY r1) |
| Q6, Q7, Q9 | ALREADY RECORDED (Gemini's review). Their check by runs: NEW |
| An old receipted `ERROR_MALFORMED` first line also blocks its release | ALREADY RECORDED (Gemini, Q5). Shown by a run: NEW |
| Six helper-importing attack tests missing from the earlier B179 suite lists | NEW |
| CHANGES A RULING | none |

**Not searched:** the ruling file itself (git-ignored; its lines are copied from the inputs), VM101, SER8, the private repository, Drive, project files outside the repository.

Base: b11ce2fe94b8600aea210cd11ca3e2908b751b8a (checked by the first command)
Scratch folder: `/home/michael/s656a_scratch/` on the Kamrui (501 MB). Proof folder: none. Remove at landing.
STOPPED-MEMORY: none. 34 logged jobs and one unlogged collect-only run, all under the 4 GB limit, one at a time; highest peak 605 MB; at least 20,407 MB available before each.
Stopped on: nothing.

## The package (`package_b179_land.diff`)

- The reviewed package (`package_b179_r1.diff`) passes `git apply --check` on `b11ce2f`.
- The notice writer's landing touched **none** of its files. It added `utils/owner_notice.py` and three tests, and edited the to-do. Its test `tests/test_owner_notice_attack_s572a.py` imports `pool_contract.py`, so it is on the proof list.
- **What differs from what Gemini read: one added line**, `tests/test_grading_code_gates.py:61`:

```
    assert isinstance(old, str) or len(old) == len(new), f"mutant {name}: {len(old)} old texts, {len(new)} new"
```

| File | sha256 with the landing package | Same as Gemini read |
|---|---|---|
| `pool_contract.py` | `5bd23b9077f021f58d606f9c765e06de9fd58e63e169eac449e07367092ae9e6` | yes |
| `tests/test_b179_no_final_before_target.py` | `5803e3cf01ac125dc1f355e3eb8e6041ba1f1bcc4ef7d5d590e81fd33c5a0b9c` | yes |
| `tests/test_grading_code_gates.py` | `07e54467ae026776f2ccb0c0ec398640a5c2140740f71eb25ddc194ca2aca47f` | no, the line above (was `8e23b6b3...`) |

Both diffs applied to a fresh export of `b11ce2f` give these hashes and the to-do of this set.

## Runs

Each file alone, 4 GB limit, `~/venvs/torch`, no GPU. "Reviewed" is the package as Gemini read it.

| File and form | `b11ce2f` | Reviewed | Landing package |
|---|---|---|---|
| `test_b179_no_final_before_target.py`, script | 4 of 13. Red: E3, P01, P02, P03, P04, P07, P08, P09, P12 | not run (same bytes) | 13 of 13 |
| same, pytest | 9 failed, 4 passed | not run | 13 passed |
| same, `--mutants` | not run: they edit text the base does not have | not run | 8 of 8 killed |
| `test_grading_code_gates.py --out` | 13 of 13 gates, 13 of 13 mutants killed | the same | the same |

- On `b11ce2f` the B179 test file was copied in. Its reds there are the defect this package fixes; the names equal READY r1's.
- `test_grading_code_gates.py` reads two old files with `git show HEAD:`. My trees are exports with no git, so `GIT_DIR` pointed at this worktree, for that file only.
- Extra, not in the brief: six attack tests that no earlier B179 record names, and the notice writer's s572a test, on both trees. Same counts, no red: s490a 4 passed and 4 xfailed; s495a 6; s503a 7 and 1 xfailed; s514a 15; s519a 7; s534a 3; s572a 18 and 1 xfailed.
- Scratch tests for Q7: 16 of 16 green (VERIFY, Q7).

## The to-do edit (`todo_edit.diff`)

- Row B179 rewritten, four cells, "DONE this commit".
- Row B205 and the last "Brought current" line said "this commit"; both now say `b11ce2f`. A new line stands above.
- Now only row B179 and the new line say it as a mark. Lines 135 and 1093 use the words in ordinary text and were left.
- `python3 scripts/todo_landing_check.py --base HEAD --include-untracked` was run in this git worktree, with the package, the to-do edit and this folder laid down and uncommitted (an export has no git). Exit 0:

```
NOTE C2 line 451: row says 'this commit': hash to fill in after landing
todo landing check: pass against base HEAD
```

The package and the to-do edit were then taken out of the worktree again; only this folder is left in it.

## Proof list and landing

- `PROOF_LIST_B179.md`: 53 lines. **Not run.** VM101 only: `test_loop_wiring.py`, `test_loop_entry_replay.py`, `test_step23_auto_proof.py`.
- `landing_paths.txt`: 11 paths. `git check-ignore --no-index` prints nothing for them. None is in `GOVERNED_FILES`, on the hand-landed list, or under `miner/` or `agent_manifests/`.
- `test_output/` (logs and scratch tests, as `.txt`) is not on the landing list and has its own `SHA256SUMS`.

## Stated limits

1. A final line already written early by the old code is not repaired. An early `ABSTAINED` or `ERROR_VALUE` on a first record still blocks its release, and a newer seal does not free it. So does a receipted `ERROR_MALFORMED` first line from before B133. An early `SUPERSEDED`, or an `ERROR_MALFORMED` without a receipt, does not.
2. A line made final on a third version that does hold the target still leaves the candidate without a grade, so that release waits.
3. Each new version without the target adds one `PENDING` line per held record.
4. No shipped test changes the bytes of a pinned line before the target arrives. The code is right there today (4 scratch tests), but two deliberate mistakes in that branch pass all 13 shipped tests.
5. No shipped test drives these either, all right today in scratch: an abstention then a hit, to the release; the real Chapter 13 cycle; a target row with an unusable or missing draw; a version with a bad or repeated row; P02's empty pool; P03 and P05 to the release; a record with no target.
6. No test drives a whole loop cycle with an abstention graded before staging. P09 and my scratch test use a cycle context built by hand.
7. The docstring of `_hold_until_target` says every final line made early leaves the release waiting. That is true only of a line that holds the first slot. Text only, not changed.
8. After fix round 1 only the B179 file and `test_grading_code_gates.py` were rerun, and here the seven extra files. Every other suite last ran on the first build. The code of `pool_contract.py` has not changed since, only text; the lead's proof reruns them.
9. `load_mutant` still accepts a string as the new texts when its length equals the number of old texts. No call does this.
10. Each run of the B179 test file leaves a `b179_*` folder in the temporary folder; a `--mutants` run leaves nine.
11. Gate E3 reaches the target-level grades through `grade_ledger` only.
12. Nothing here measures hit rate.

## For the lead

1. **Before landing:** the attack advised a read-only look at the real grade file for an early `ABSTAINED` or `ERROR_VALUE`. I found no record here that it was done. Limit 1 adds a third state to look for: `ERROR_MALFORMED` with `first_for_key` true.
2. **Gemini's review and its request are not on main** at `b11ce2f`. Row B179 names the review without a path. Land them with the exchange, or add the path later.
3. **Limits 4 and 7** can be closed by a small test and one docstring sentence. Neither is ruled, so neither is made. I advise doing both the next time these files change, not now.
4. Mutants M62, M65 and MA57 still have no row (READY r1, section 5). Not added here.

## Finisher addendum: the proof on the landing base (2026-12-23, VM101)

The text above was written on `b11ce2f`. This is what changed since and what was run again.

- **Landing base:** `56515f30759a9bc398cfed7923cc916233be817c` (B161). The package diff is unchanged and applies there. No code or test byte differs from the set (`pool_contract.py` `5bd23b90...`, `tests/test_b179_no_final_before_target.py` `5803e3cf...`, `tests/test_grading_code_gates.py` `07e54467...`).
- **The to-do edit was remade on the new to-do file.** Row B179 is as the set had it. The set's change to row B205 is dropped, because B156's landing already made it. Row B161 gets its landing hash.
- **First proof, `b11ce2f` plus the package, 54 jobs:** 51 on the Kamrui, run and read by the launcher; 3 on VM101: `test_step23_auto_proof` 21 passed, `test_loop_wiring` 10 passed, `test_loop_entry_replay` 2 failed, 10 passed (E09 and E28, both red on main without the package).
- **Commits since `b11ce2f`:** documents, B156 (`665e8b4`: the proof-lane tool and its tests, which no file on this list imports) and B161 (`56515f3`: five programs and two test files).
- **Rerun on the landing base, NEW only, 22 runs, one at a time, 8 GB cap, no GPU:** every file on the list that imports or names a path B161 changed, and the ones that read `docs/` or `HEAD` live. Tree `71dd095cdf9fa260a4bd985e5030806a2623f744`; the landing tree differs from it in this record and its sums only.

| Result | Files |
|---|---|
| green | `test_b179_no_final_before_target`, `test_b179_no_final_before_target --mutants`, `test_grading_code_gates`, `test_c13_audit_result_g`, `test_outcome_known_k125`, `test_seal_damaged_b133`, `test_stage_release_k3`, `test_b39_s149_no_alias_write`, `test_b107_trial_end_flush`, `test_walk_forward_gate_core`, `test_step6_open_items_h2_s5_a6`, `test_why_report_flags`, `test_registry_repair`, `test_proof_select_measured`, `test_switch_check`, `test_walk_forward_gate_loop_hook`, `test_watcher_loop_lane_a`, `test_loop_wiring`, `test_ll6_inference_bundle` |
| red, and red on main with the same test names | `test_registry_ll_register` (`test_ll_argv_behaviour`); `test_loop_entry_replay` (E09, E28); `test_grading_link` (`test_G61_default_sidecar_equals_main`) |

  "Red on main" rests on earlier runs without this package: `test_loop_entry_replay` and `test_grading_link` on `665e8b4`, `test_registry_ll_register` on `5bf9877`. They were not run again on `56515f3` without the package.
- **The real grade file (above, "For the lead", point 1):** the owner ran a count on 2026-12-23, 9:34 PM: "no grade file there: 0 lines, nothing can block a release". No session opened that file. Limit 1 has no case today.
- Nothing here measures hit rate.
