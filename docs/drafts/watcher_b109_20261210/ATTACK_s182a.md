# ATTACK s182a on the B109 build s180c (2026-12-10, base dcbd478)

## Prior record

**Searches run**
- `grep -n B109 docs/TODO_CONSOLIDATED.md` (row at `:303`, and B94 at `:288`)
- `grep -l "B109|loop-back|loopback"` over `docs/PROJECT_FILE_CATALOG.md`, `BACKLOG.md`, `LEADS.md`, `CHAPTER_*`, `PROPOSAL_*`, `TB_RULING*`, `*_AUDIT.md`, `docs/exchange`. File names only; I did not read those hits
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md` §2.5-2.6 and records 6-18; `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:222-246`; `docs/TB_RULING_S176_WATCHER_KPI.md:700-727`
- Main tree, read only: `logs/e2e_session/OWNER_RULING_lead_list_20261208.txt`

| Item | Label | Record |
|---|---|---|
| Loop-back, own count, all-families-failed trigger | ALREADY RECORDED | B109, B94 Q4 |
| WATCHER opens a Step 1 search itself | CHANGES A RULING (owner) | `PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md` §2.5; READY says so |
| **Reruns become autonomous only after a walk-forward baseline** | **May CHANGE A RULING (owner). READY did not read the S176/S179 texts** | Same proposal, record 12, citing S176 `:456, :692-727` and S179 `:225-300, :513-546` |
| Restart resets the count; Step 1 exiting non-zero halts | ALREADY RECORDED | READY "Limits" |
| BREAKs 1, 2, 4 and the gate gaps below | NEW | |

**Not searched:** the host, ser8, the private repository, `docs/TFM_SESSION_HANDOFF_*`, the S176/S179 rulings beyond the lines above.

## Verdict

**Switch off: safe, with one extra log line in one corner case. Switch on: not ready.** Fix BREAK 1 and decide BREAK 3 first.

The build applied cleanly and all four file hashes match READY. Its suite: 37 passed. The eight existing WATCHER suites: 44 / 35 / 33 / 13 / 32 passed, and 17/17, 21/21, 30/30.

My attack file: 58 passed, 9 failed. Of the 9, seven show BREAKs 1-5, one is the switch-off log line, and one is a case the real Step 3 script prevents (section b).

## BREAKs

| # | Break | Severity | Test in `attack_s182a.py` |
|---|---|---|---|
| 1 | **A stop during the failing step still closes the operator's search and opens a new one** | High | `test_f_stop_during_failing_step_leaves_search_alone` (2) |
| 2 | **The Step 3 trigger cannot fire with the real Step 3 script, and its count is wrong if it ever does** | Medium | trigger: by reading; count: `test_b_step3_overlapping_old_rows_not_charged` |
| 3 | The limit N is per process run, not per chain of failing windows | Medium, disclosed | `test_c_restart_does_not_reset` |
| 4 | Rule 9: decisions recorded without file hashes | Medium | `test_b_pass_decision_records_hashes`, `test_b_step5_record_names_evidence` |
| 5 | A Step 1 that exits non-zero because no trial completed halts instead of looping | Low, disclosed | `test_step1_nonzero_no_survivor_run_loops` |

**1. Stop during the failing step.** The halt file appears, or SIGTERM clears `_pipeline_running` (`agents/watcher_agent.py:4216`), while Step 1 runs.
- No new child starts: the loop top stops it.
- `_try_loopback` (called at `:3910`) checks neither flag. It closes the operator's search, opens an unpinned one and sends the LOOP-BACK text.
- On main the same stop leaves the search open.
- By reading: after the halt is cleared, the operator's pinned command no longer matches the open search, so Step 1 refuses it (`STEP1_SEARCH_MISMATCH`).

**2. Step 3 trigger.** Step 3 exits 1 unless every seed is scored:
- Off arm: the scored seed set must equal the NPZ's (`run_step3_full_scoring.sh:946-968`).
- On arm: every job's result must be present and match its chunk (`utils/step2_config.py:592`).

So when Step 3 passes, its own count equals Step 1's, which already met the same minimum. When Step 3 loses rows it exits 1, and WATCHER halts with no loop-back. A run like 2b (1 survivor) would be caught at Step 1. The build's Step 3 gates use a stub that drops rows and exits 0, which the real script does not do. UNVERIFIED: whether the job generator can leave seeds out of the chunks with `step2_apply on`.

The Step 3 count also charges this run for unscored rows of *earlier* runs in the same interval. In my test, 60 own survivors, all scored, were counted as 30. A loop-back sweeps the same interval again, so that overlap is normal.

**3. Bound.** Two loop-backs, process killed, restarted: two more, 4 in total with `max_loopbacks` 2. The ledger already holds the chain (`repeat_of` plus `opened_reason`), so a durable count is possible.

**4. Hashes.** When the own count is high enough, the count goes to the log only; the decision record names no file and no sha256. The Step 5 loop-back record has `evidence: []`, although its `seed_start` comes from a generation sidecar.

**5. No completed trial.** Pruning on zero forward survivors exists only on the original path (`window_optimizer_integration_final.py:2508`). The default RANGE-MINER path returns before it, so by reading a zero-survivor miner trial is credited and does loop. Run 3 is consistent: runs 2 and 3 had 0 candidates and still published.

## Results by question

**a. Switch off: HOLDS, one exception.** I ran main's WATCHER and the build through 10 scenarios with 4 policy files each (section absent, off, shipped, no file).
- Scenarios: pass, zero own, Step 3 file too short, Step 5 codes 1/2/3/-9, unpinned, start at Step 2, halt mid-run.
- Compared: child commands, decision records, texts, halt text, retry counts, search state, log lines, stdout, files written. Timestamps, temp paths and the random Step 5 run id were masked.
- All 40 are equal. Controls: main equals main, and the switch ON is seen as different.
- Exception: if `watcher_policies.json` is not valid JSON, the build logs one extra ERROR line. Nothing else changes.
- The CLI's process exit code was not compared. The build does not touch the CLI code.

**b. Own-survivor count**

| Case | Result |
|---|---|
| Source of the number | `l2_winner_count` in the published generation's `provenance.json`: this run's winners, counted without the earlier rows (`utils/run_finalizer.py:1697`) |
| Cumulative rows counted as own | HOLDS |
| Step 1 publishes nothing; an older generation is current | HOLDS (halts) |
| Sidecar edited after publication | HOLDS (halts) |
| First generation ever, zero rows | HOLDS (0, loops). The real finalizer also gives 0 for an empty first and second run |
| Main's real current generation | Reads correctly: own 0 of 0 rows, seeds [2^31, 2^32) |
| Old `survivors_with_scores.json` when Step 3 writes nothing | WATCHER accepts it. HOLDS only because Step 3 deletes the old file first (`run_step3_full_scoring.sh:793-796`) |
| Every file hashed | BREAK 4 |

**c. Loop bound.** Within one run it HOLDS: Step 1 and Step 5 triggers share one counter, then WATCHER halts. Across a restart: BREAK 3. By reading, not run: a second WATCHER process gets its own N; the ledger allows one open search; and the parent check refuses a generation another process slipped in between.

**d. Pins off: HOLDS.**
- Between the two Step 1 commands only the seven `--warm-start-*` flags and `--step1-search-id` differ.
- A named study is dropped, so the new search gets a fresh one. The TPE sampler has no fixed seed (`window_optimizer.py:468`), so it is not tied to the same first window.
- The new search has its own ledger id. Step 2's command is unchanged.
- **Without the companion diff:** the loop-back refuses before closing anything. The failed search stays open and WATCHER halts. So with the switch on, a low own count halts where main would continue on the cumulative file. The diff applies cleanly (dry run).

**f. Kill switch: the launch is stopped (HOLDS); the search is not protected (BREAK 1).**

**g. Step 5 codes: HOLDS.** 3 loops. 1, 2, 137, -9, -15, -3 and a timeout halt. I found no exit 3 in `meta_prediction_optimizer_anti_overfit.py` today, so the trigger is silent until B94 adopts the code. A 3 from any other cause would be read as "every family failed".

## e. Launch safety: facts for the owner

**Yes. With the switch on and the companion landed, WATCHER starts a full GPU Step 1 with nobody present.**

- **Conditions, all needed:**
  - a run whose range includes Step 1 is already under way;
  - its own survivors are below the minimum (50), or Step 5 exits 3;
  - fewer than N loop-backs are used (shipped placeholder 3);
  - no halt file at the loop top, and the preflight and dataset checks pass.
- **What it launches:** `window_optimizer.py` with the run's own settings and no pins. With default settings: RANGE-MINER, both modes, at least 24 workers, 3 trials over up to 2^30 seeds. It then runs the later steps in the range.
- **How often:** up to N more times, about 1 second after the failing step. Step 1's timeout is 1440 minutes each time.
- **Who can start such a run:**
  - the operator's `--run-pipeline`;
  - `--approve` on a Chapter 13 full-pipeline request (steps 1-6);
  - the daemon's automatic approval, which needs `test_mode` and `auto_approve_in_test_mode`. Both are false today (`watcher_policies.json:7, :102`).
- **So one approval of a 1-6 request would cover up to 1 + N searches.**
- The 8-hour runtime limit does not stop this: `check_safety()` builds a fresh timer on each call (`agents/safety/kill_switch.py:361`).

## Mutation check

Five of the 23 picked at random (seed 182): numbers 7, 9, 10, 11, 14. All five were applied once, executed, and red; the unmutated gates are green.
- Number 9 (wrong evidence hash) is red for another reason: the sidecar-name check trips first and the test ends in an IndexError. Its hash assertion is never reached.

Seven mutants of my own: 1 red (changed range end), **6 survive all 11 gates**. So no gate covers:
- the sidecar hash check, or the NPZ hash check
- the same-generation check
- the list of dropped parameters
- the interval filter in the Step 3 count
- the "already halting" branch

My attack file covers the sidecar check and the dropped study name.

## Questions for the owner

1. May WATCHER rerun Step 1 unattended before the walk-forward baseline that S176/S179 ask for?
2. Is N per run, or per chain of failed searches (BREAK 3)?
3. Should a Step 3 that loses rows loop back or halt (BREAK 2)? Today it halts.

## Limits

Child processes, fleet checks and dataset checks were stubbed, as in the build's own tests. No GPU, no rig and no real pipeline step was run. Nothing here measures hit rate. I changed no build code.

## Files (sha256)

- `attack_s182a.py` `1a781348ac56f13040cdf47ce433150c596c6cc6472243eee83fe1bce8e519d3`
- `mutcheck_s182a.py` `cac3beaf936d44dc5d31156e799846214bef4bd40116f1e4b360f8313862ee79`
- `logs/s182a/attack.log` `2c9c476e7f1ba94ee26c82fb0b6f3ddf90870f82e959a22728aa3cd2662dbb75` (git-ignored)
- `logs/s182a/mut.log` `a25aa3c235e72f0beb242a2acfbf07fc93c04cc60342b9e78b43211ecedcd6de` (git-ignored)

Run: `python3 -m pytest -q -p no:cacheprovider docs/drafts/watcher_b109_20261210/attack_s182a.py` (9 red expected on this build).
