**BREAK 1 · GAP 4 · NIT 8. The package can go on once BREAK-1 is corrected (a 3-line change, tried: `proposed_s927a.diff`). The GAPs are rare cases or need the owner; none of them loses a draw.**

# ATTACK s927a: the one attack on s922a's package (approved rerun after a regime day, practice only; sealed write-back)

Base `9691f25` (first command, checked). Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s927a_inputs`: OK (exit code 0, no output). Package `work_s922a.diff`: `git apply --check` clean on a `git archive HEAD` tree.
Trees (outside every repository, removed at the end): NEW `/tmp/s927a_new` (HEAD + package), BASE `/tmp/s927a_base` (HEAD), FIX `/tmp/s927a_fix` (NEW + `proposed_s927a.diff`), fault trees `/tmp/s927a_F1..F3`. Git for the tests: a `.git` file pointing at this worktree's gitdir, a private index and object folder under `/tmp/s927a_git`. No commit, no clone, no `git config`, no `git remote`.
I wrote none of the package. Nothing here measures hit rate. No seed or survivor is used as a test.

## Prior record

**Searches run** (`grep -rlEi`, read only, over the BASE tree): scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, with the patterns
`regime_shift|full rerun|_regime_back|_regime_close`, `sealed.write.back`, `db-wal|journal_mode=WAL|-wal`, `cooldown.*(undo|put back|rerun)|recorded_by_recovery`, `held.back draws|holdback_draws`. Also `grep -rn recorded_by_recovery docs/*.md`, and `grep -n` of rows B203, B204, B213, B214, B236 in `docs/TODO_CONSOLIDATED.md`. The map `~/s927a_inputs/in/MAP_s892a.md` and the order `s922a_body.md` were read whole. Hits read at the cited lines.

**Documents found that decide or record the subject:** B236 (`docs/TODO_CONSOLIDATED.md:635`); B161 with its switched-off register, "Before it is turned on: rows B203 and B204 … and rows B213 and B214" (`:562`); B203 OPEN, "B161's sealed write-back waits on this row and on B204" (`:604`); B204 DONE (`:605`); B213 and B214 OPEN before this package (`:615-616`); the cooldown on recovery `recorded_by_recovery` "after a finished Step 5" for `[3,5,6]` (`docs/drafts/item6_v1/READY_ITEM6_LANE_A_20261130.md:128`, gate G05); the held-back-draws limit of item 26 for a new window (map A4, "only if the search did not read them"; `agents/retrain_check.py:444-450`); WAL hazards recorded for the miner's ledger only (`docs/exchange/to_beta/X-STEP1-CREDIT-WAL_R1_ALPHA_REVIEW_REQUEST_credit_on_nonempty_wal.md`); Step 4's output read by no later step (B123, `docs/TODO_CONSOLIDATED.md:524`).

| Item raised here | Label |
|---|---|
| BREAK-1: the recovery of an undone rerun records a retrain cooldown | NEW (the `[3,5,6]` rule it reuses is ALREADY RECORDED, G05) |
| GAP-1: a kill between the copies beside and the journal line leaves 14 files beside the live ones for good | NEW |
| GAP-2: a leftover `prng_analysis.db-wal` hides the rerun's database after the rename | NEW (WAL hazards ALREADY RECORDED for the miner ledger only) |
| GAP-3: the write-back is on in every practice cycle while B203 is OPEN; a practice with the switch off no longer writes the same bytes | CHANGES A RULING? B161's register names B203 as a precondition (`:562`, `:604`); the owner's yes of 2026-12-27 2:16 PM says "preserve … recorded dependencies". Needs the owner |
| GAP-4: Steps 1 and 2 (and 4) of the rerun see the held-back draws | ALREADY RECORDED for Step 1 (map A4); Step 2 is NEW |
| NIT-1 to NIT-8 | NEW |

**Not searched:** the ruling files under `logs/` (git-ignored), the host, SER8, the Kamrui, the private repository, project files outside the repository, any practice run of the owner's, any real dataset, pointer, draw or ledger file.

## My list of the package's new stops and limits (made from the diff before looking for faults)

| # | Where (NEW tree) | Who meets it | What |
|---|---|---|---|
| S1 | `agents/watcher_loop.py:3512-3517` `run_steps` | a person's approve of a regime request in practice | any exception in `_regime_clone` gives `(False, 1, "regime_not_started")`, then `A_FAILED`; `[6]` with the old model at the next start |
| S2 | `:3585-3589` | the same | `OSError/ValueError/KeyError/LoopRefusal` in `_regime_back` gives `(False, 5, "regime_not_copied")` |
| S3 | `:3136-3139` `grade` | every practice cycle whose `prng_analysis.db` is a link, a hard link or lies outside | answer `c13_database_outside`; `_advance` stops the cycle STOPPED |
| S4 | `:3280` `_regime_prev_tag` | replay or practice regime cycles behind an earlier one | an earlier regime cycle in APPROVED_COMPLETE, FAILED or INTERRUPTED now counts as "no earlier rejection" (was `unknown`) |
| S5 | `:2416-2421` `_reconcile_approval` | a practice regime cycle in INTERRUPTED or FAILED | unsealed: put back, then `run6_after_reject`; sealed: clean up, then the ordinary branches |
| S6 | `:4279` `approve` | practice | `REGIME_DISPATCH_UNAVAILABLE` is no longer reached in practice |
| S7 | `:4306-4307` | a practice regime approve that sealed | `_regime_close(undo=False)` before APPROVED_COMPLETE |
| S8 | `chapter_13_orchestrator.py:153-159` | write-back on | six required keys, integers below 2**63, `generation_id` text, `generation_artifact_sha256` a sha |
| S9 | `chapter_13_orchestrator.py:518-525` | write-back on, a counted grade, the save fails | one `[B213]` warning, then the same raise |
| S10 | `scripts/practice/run_practice_loop.py:438` | the practice runner's `cycle_for` | `decision_unbound(..., allow_full=bool(ctx.regime_policy))` |
| S11 | `agents/watcher_loop.py:1521-1523`, `:1538-1539` | every practice cycle made after the package | `--sealed-write-back on` whenever Chapter 13 knows the flag, with or without a rerun, with the regime switch off |

Limits read from the diff: the old files stay beside the live ones as `.<name>.before` and `.promote` until `_regime_close`; the regime journal `swap-regime-<cycle>.jsonl` lies in the cycle folder, so item 26's `recover` and `unfinished` never see it; Step 4's output is not copied back; Step 1 sees every draw, while Steps 3 and 5 leave out the held-back ones only when the retrain approver is `watcher` and `retrain_histories` is on; the search range is `[seed_start, seed_start + chunk_seeds)` with `seed_start` the manifest default (0).

## Findings

### BREAK-1: a rerun that is put back after a kill still records a retrain cooldown, and the next retrain is held back
- **Where:** `agents/watcher_loop.py:2398-2406` (`_reconcile_approval`, the `A_RUNNING` block) runs `_cooldown_disposition` before the new branch at `:2416` puts the old model back.
- **Inputs:** a practice regime cycle, approved; the process is killed after the copy's Step 5 ended with code 0 and before the seal (in the copying back, or right after the checkpoint). Item 54's own kill cases "copying back" and "before the seal" take this road.
- **What happens:** at the next start the recovery sees a Step 5 that ended with code 0 in `children.jsonl` and calls `record_cooldown` (`last_retrain_at` now, `runs_since_retrain` 0; approval record `cooldown: recorded_by_recovery`). Then it puts the old model back and the old model seals the draw. The record says a retrain happened, but no new model went live. Chapter 13 then holds its retrain trigger for the cooldown (`cooldown_runs`, 50 in the shipped practice).
- **Shown by a run:** `test_a6_cooldown_after_an_undone_rerun[copying back]` and `[before the seal]` in `tests_s927a/test_s927a_attack.py`, both red on NEW (`logs/attack_a6.log`). Same case, before-the-seal kill, three draws (`logs/a6_s927a_new.log`, `logs/a6_s927a_fix.log`):
  - NEW: `cooldown: recorded_by_recovery`; retrain records `[cyc_00001 none, cyc_00002 none, cyc_00003 none]`; the old model seals all three draws (`a7de5a51` ×3).
  - FIX: `cooldown: not_due (the rerun is put back)`; cycle 3 retrains (`completed`) and seals with its new model (`a8aa8a22, a8aa8a22, 2e6f61e5`).
  The in-process failures at the same point (A4: Step 6 refused for time; A5: a full disk at the third rename) record no cooldown, because `approve` records one only `if ok` (`:4291-4293`). So a kill and a failure at the same point leave different records.
- **Correction (tried):** in the `A_RUNNING` block, do not run the cooldown disposition when this is a practice regime cycle and the seal class is UNSEALED (the rerun will be put back). 3 lines; `proposed_s927a.diff` hunk 2.

### GAP-1: a kill between the copies beside and the journal line leaves the copies beside the live files for good
- **Where:** `agents/watcher_loop.py:3653-3654` (`_regime_back`): `C._copy_beside(...)` runs before `append_jsonl(... "COPIES" ...)`. `_remove_clone` (`agents/retrain_check.py:83-94`) removes only the files that a COPIES line names.
- **Shown by a run:** `test_a1_kill_after_the_copies_beside_before_the_journal_line` (red on NEW, `logs/attack_a.log`). The old model seals correctly, but 14 files stay: `.bidirectional_survivors_binary.npz.{before,promote}`, `.optimal_scorer_config.pin.json.{before,promote}`, `.optimal_window_config.json.promote`, `.prng_analysis.db.promote` (a whole database), `.survivors_with_scores.json.{before,promote}`, `.survivors_with_scores.step2_binding.json.{before,promote}`, `models/reinforcement/.best_model.cbm.{before,promote}`, `models/reinforcement/.best_model.meta.json.{before,promote}`. A later rerun of another cycle cleans up only its own names.
- **Can item 26 meet them?** By reading, they do no harm: item 26's `_copy_beside` overwrites a `.promote` or `.before` whose sum differs (`retrain_check.py:134-136`), and its `_put_back` uses a `.before` only when its sum is the old one (`:172`). The cost is disk space, and a full disk later. The same files are left when the readback after the seal fails (`approve`, `:4300-4304`), because that road ends STOPPED without `_regime_close` (NIT-5).
- **Correction (tried):** write the COPIES line before `_copy_beside`. `_put_back` skips files that were never promoted (`now == was`), and `_remove_clone` then removes the copies. `proposed_s927a.diff` hunk 5. A1 is green on FIX.

### GAP-2: a leftover `prng_analysis.db-wal` hides the rerun's database after the rename
- **Where:** `_regime_clone` copies `prng_analysis.db` alone (`:3615-3617`). `_regime_back` renames the copy's main file over the live one (`_promote`). The database runs in WAL mode (`database_system.py:56`).
- **Shown by a probe** (`tests_s927a/wal_probe.py`, made-up files only): a writer commits a row and is killed before it closes, so the row lives only in `live.db-wal`. (1) A copy of the main file sees only `['old-1']`, so the committed row is lost. (2) Another database is renamed over `live.db` with the old `-wal` beside it. The live file then reads `['old-1', 'old-2 committed, in wal only']`: the rerun's row is gone and the old row is back, and `integrity_check` says `ok`, so nothing warns. In the loop this would remove the rerun's search and trial rows from the live database, while its window, model and seal stay new.
- **How rare:** it needs a `-wal` with bytes beside the live database, which only a writer killed before its last close leaves (for example Chapter 13's write-back killed after its commit). Any later open of the database folds the `-wal` back in, so it needs no other open between that kill and the rerun. Not seen in the package's runs.
- **Correction (tried):** refuse the rerun (`regime_not_started`, then `[6]` with the old model) when `prng_analysis.db-wal` beside the live database has bytes, and refuse the copying back (`regime_not_copied`) when the copy's `-wal` has bytes. `proposed_s927a.diff` hunks 4 and 5.

### GAP-3: the write-back is on in every practice cycle while B203 is OPEN, and a practice with the switch off no longer writes the same bytes
- **Where:** `agents/watcher_loop.py:1521-1523`, `:1538-1539`.
- **Shown by a run:** `tests_s927a/test_s927a_off.py`, a practice loop of three draws with `loop_regime_search` off, run in BASE and in NEW (`logs/off_base.json`, `logs/off_new.json`, compared with `diff`). The set of files is the same (only time stamps and ids differ). Three contents differ in every cycle:
  - `grade_call.json` argv gains `--sealed-write-back on`;
  - Chapter 13's `steps.s140b` changes from the fixed sentence "sealed cycle: the S140b rank score is a legacy measure … is not written back" to the write-back's own record (`rows_written 0`, a reason such as "no counted grade of the primary arm written this cycle" or "the record was sealed before B161");
  - the diagnostics' `sealed_grading` gains `due_record_ledger_line`, `due_record_line_sha256`, `due_record_sha256` and `due_record_step1_generation`.
  Nothing in the loop, the runner or Step 6 reads `s140b` (`grep -rn s140b agents scripts/practice` gives no hit). A practice without a database gets one `[B161] … skipped … reason=no prng_analysis.db in the working folder` warning per counted grade, and nothing is written. Chapter 13's outcome and the regime binding do not change: the binding rebuilds the command from the same `ctx` (`:1827-1838`). A practice run set up before the package keeps its open cycle's command, because `c13_interface` is stored in `context.json`; its later cycles carry the flag.
- **Why it matters:** B161's switched-off register says the write-back is turned on only after B203 and B204 (and B213 and B214). B203 is OPEN (`docs/TODO_CONSOLIDATED.md:604`). The owner's yes covers practice, with "Preserve their existing acceptance requirements and recorded dependencies". The order also says "With the switch off and outside practice: the same files as on 9691f25", which a practice with the switch off no longer meets.
- **For the owner:** keep it on in every practice cycle, or pass it only in a cycle behind an approved rerun (one condition in `grade_argv`: `ctx.get("regime_policy")`). Not changed in my diff.

### GAP-4: Steps 1, 2 and 4 of the rerun see the held-back draws; only Steps 3 and 5 leave them out
- **Where:** `:3555-3556` updates `held` for steps 3 and 5 only. Step 1 reads the frozen dataset in full (P0.5, `agents/watcher_agent.py:3272-3285`). Step 2 (`agent_manifests/scorer_meta.json`: `train_history`, `holdout_history`) gets the cycle's own pinned histories, which hold every draw.
- **What follows for item 26's next check:** Steps 3 and 5 leave out the same cut that item 26 will hold back (the same `held_back(rows, holdback_draws)`). A later check of a longer file holds back draws that the rerun's model never saw, so `_live_seen` does not refuse, and the builder's `test_retrain_behind_a_rerun_is_compared` shows that. But the window (Step 1) and the scorer settings pinned by Step 2, which are both part of the recipe, were chosen by looking at those same draws. Item 26 then compares the rerun's model with a retrain made on the same window and the same pin, so neither side gains over the other from this. Its floor, though (75 hits at 300 numbers on the held-back draws), is judged on draws that the window and the pin have seen, so it is easier to pass than on unseen draws. Item 26's record (`_search_sentence`) says what the last search read in draws, but not that the search saw the held-back draws. This is a prediction about hit rate, not a measurement. The measurement that would settle it: the same rerun with Step 1 and Step 2 given histories without the held-back draws, and the floor on those draws compared between the two. Map A4 already records this as a limit for Step 1; Step 2 is new.

### NITs
1. **The record of an undo.** The journal has CLONE, COPIES and REMOVED, but no line saying the old files were put back. Also, the live database after an undo is the old one, so the search opened for the approval (`regime_shift`) is gone from it; its id stays only in the journal's CLONE line and on the console.
2. **Step 4's output is not copied back** (`reinforcement_engine_config.json`, `optimization_results/`). Steps 5 and 6 do not read it (B123), so nothing changes in the seal, but Step 4 runs for nothing.
3. **Every rerun searches the same seeds** `[seed_start, seed_start + chunk_seeds)` with `seed_start` from the manifest (0). In practice the data differ, so this is a stated limit.
4. **Step 0's `trse_context.json` is not copied into the copy**, so a real Step 1 there writes no TRSE history line (`window_optimizer.py:1466-1467`, passive).
5. **The readback fails after the seal:** `approve` writes A_FAILED and STOPPED without `_regime_close`, so the `.before` and `.promote` files stay (`:4300-4304`).
6. **`_regime_prev_tag`** (`:3280`) counts a failed or interrupted rerun as "no earlier rejection". The next request therefore says nothing about the earlier rerun that failed, although that rerun took a rejection's road to its seal.
7. **The interface check refuses a Chapter 13 without `--sealed-write-back`:** `grade_practice_candidate` checks `all(self.c13_iface.values())` (`:3238`), which now includes the optional `write_back`. Probe (`tests_s927a/iface_probe.py`, a made-up Chapter 13 whose `--help` lacks the flag): BASE `all() -> True`; NEW `{'write_back': False} -> PRACTICE_AUDIT_REQUIRED` "Chapter 13 must support results and audit-only requests", which are the wrong words. It is rare: every practice workspace post-dates B161 (`56515f3` is before the runner's first commit `e08f9ba`). Correction: `proposed_s927a.diff` hunk 3.
8. **Question 8, the two hard-to-read lines** (`from contextlib import nullcontext as _same`; `with _same() if … else __import__("agents.retrain_check", fromlist=["_working_in"])._working_in(...)`). Plain form, in `proposed_s927a.diff` hunks 1 and 4:
   ```python
   from agents.retrain_check import _working_in
   place = nullcontext() if here == Path(self.ws.root) else _working_in(self.watcher, self.ws.root, here)
   with place:
       res = self.watcher.run_step(step, step_params, _loop=hook)
   ```

## The questions, one by one

1. **Outside practice nothing changes. Mostly true; a practice with the switch off is not byte-identical.** Replay and real mode: `c13_interface` adds `write_back` only when `"practice" in ws.marker`, `grade_argv` passes it only with `practice_request`, `run_steps` and `approve` keep `REGIME_DISPATCH_UNAVAILABLE` without `practice_request`, `_reconcile_approval`'s new branch needs `practice_request`, and the `_regime_prev_tag` change matters only behind a regime cycle with an approval record, which replay never writes (its refusal comes before `approval.json`). Shown by the builder's `test_outside_practice_…` (green) and lane A, 40 of 40 (`logs/lane_new.log`). Practice with the switch off: see GAP-3; the files are the same, three contents change, Chapter 13's outcome does not. In the regime binding there is no change. NIT-7 covers a Chapter 13 without the flag.
2. **The copying back.**

   | Cut | Result | How shown |
   |---|---|---|
   | in the search | old model seals; files as before | builder's kill `[search]`, green |
   | between steps | the same | builder's kill `[between steps]`, green |
   | after the copies beside, before the COPIES line | old model seals; **14 files left beside** | A1, red (GAP-1) |
   | fault at a rename (full disk at the 3rd) | A_FAILED `regime_not_copied`; put back byte for byte; old model seals | A5, green |
   | between the last rename and the checkpoint | put back from `.before`; old checkpoint | builder's kill `[copying back]` (cut after 2 renames), green; by reading for the full set |
   | between the checkpoint and the seal | put back; the checkpoint rewritten to its old bytes; old model seals | builder's kill `[before the seal]`, green; A4 (Step 6 refused), green |
   | after the seal, before `_regime_close` | the new model stays | A3, green (question 3) |
   | a second kill in the recovery (in `_put_back` after one file) | the next start finishes the put-back; old model seals; nothing left | A2, green |

   In every undo, one whole model seals with its own survivors, window, Step 2 pin and database. Files that were not there before (no database, no window) are removed by `_put_back` (`was is None`); in the fixture the live workspace has neither, and `files_of(...) == before` holds. The record: approval `A_INTERRUPTED` or `A_FAILED`, the console line, the journal (NIT-1). But in every case where the copy's Step 5 had ended, the record also says a retrain happened: BREAK-1. Later promotions of item 26 and the old files beside: see GAP-1, no harm by reading.
3. **The seal is out, then the kill.** The next start keeps the new model: the seal class is sealed, so `_regime_close(undo=False)` runs, then the readback and COMPLETE. All later draws are sealed with the new model, and the old one never comes back under a seal of the new (A3, green, `logs/attack_a.log`).
4. **The real Steps 1 to 5 in the copy** (by reading; the real programs were not started, since that needs a search or a training):
   - **The search record:** opened in the copy's `prng_analysis.db`. `DistributedPRNGDatabase()` resolves against the folder it runs in, and both `_regime_clone` and `run_step` (`watcher_agent.py:3399-3405`) run inside `_working_in`. The configuration and the dataset are computed by the same `_step1_cli_final_params` and the same frozen version that `run_step` compares (`:3473-3496`), so they match.
   - **The dataset:** P0.5 resolves `lottery_file` to the cycle's frozen version.
   - **The finalizer:** the copy holds no survivors, so map A5's `PublicationError` (an imported survivors file that is an ordinary file) cannot occur. The links it leaves stay in the copy; `_copy_beside` copies the bytes they point to.
   - **`prng_analysis.db` and `-wal`/`-shm`:** GAP-2.
   - **Step 2's study:** `optuna_studies/` is made; `sqlite:///optuna_studies/scorer_meta.db` is relative to the copy.
   - **Step 3:** survivors file, config and pin in the copy; histories as in GAP-4.
   - **Step 4:** NIT-2.
   - **Step 5:** `step2_config` points to the copy; `survivors_scored` and `models_dir` (absolute, the old model's) are not declared by Step 5's manifest and are dropped.
   - **The sequence alignment:** the copy's name `<root>_retrain_regime-<cycle>` keeps `_alignment_root` pointing at the workspace (`watcher_loop.py:684-692`).
   - **The execution set:** `execution_set._repo_root()` is the module's folder (the workspace), not the copy.
   - **What would stop a real rerun, or make it read old files:** none found for the old window. Not tried: the real `_make_clone` (`make_loop_workspace.py create --shared`) on a practice workspace; the real Steps 1 to 5 (no search or training allowed here); the child `window_optimizer.py` reading the copy's committed `distributed_config.json`; Step 1 without `trse_context.json` (NIT-4).
5. **The held-back draws:** GAP-4. Steps 3 and 5 leave out exactly item 26's cut (when the retrain approver is `watcher` and `retrain_histories` is on; otherwise they use the cycle's histories, and a later item 26 check would refuse with "has seen"). Step 1 sees them, and so does Step 2.
6. **The approvals.**
   - A second yes after a failed rerun: refused, exit code 2, approval stays `APPROVAL_FAILED`, files as before, no second search (A4).
   - A stale request: the same road as before (`A_STALE` comes before the regime branch, `:4273-4278`).
   - Two starts at once: the workspace claim, unchanged; not tried.
   - A rerun and `_watcher_retrain` in one cycle: they cannot both run. `run_steps` calls it only with `not approval and steps == [6]`, and inside it `dec["steps"] != [6]` returns `{}` for the rerun's `[6]` (`:3693-3694`). The builder's tests assert no `retrain.json` in the rerun's cycle.
   - WATCHER as approver: not possible. The regime intent names `approver: "person"` (`:3424`), only the person's `--approve-loop` reaches `approve`, and WATCHER's approver allows only `[3,5,6]`. The practice fixture only feeds requests and still refuses `[1..6]` (`validate_steps` without `allow_full`, `:1738`, `:1754`).
7. **The write-back.**
   - A trial of another study: no credit (existing `test_g26`, green).
   - A row twice: "already on record" (`database_system.py`, write path).
   - A grade counted, then a failure: B213's warning in Beta's own case (a file where `diagnostics_history/` goes, the real `save_diagnostics`): one `[B213]` line naming the record, no row (`tests_s927a/test_s927a_b213.py`, green, `logs/b213_beta.log`). Not tried: Beta R1 Q6's fresh grade file that adds a missing credit.
   - A database that is a link: refused (builder's tests, green).
   - B214: every contributor that Step 6's `_b161_contributors` writes (`prediction_generator.py:1779-1807`) has all six keys, a nonempty `generation_id`, a sha and `rows > 0`, so B214 refuses no record that Step 6 really writes. `rows_total` is checked as a sum but not against 2**63; it cannot be reached with Step 6's values.
8. **The two lines:** NIT-8.
9. **Three planted faults of my own**, each caught:

   | Fault | Planted | Caught by |
   |---|---|---|
   | F1 | `_regime_close` never puts the old checkpoint back (`if False:`) | item 54 kill `[before the seal]`: the next run answers 2 (`logs/fault_F1.log`) |
   | F2 | `_reconcile_approval` never undoes (`undo=False`) | item 54 kills `[copying back]` and `[before the seal]`; A4; A5 (`logs/fault_F2b.log`, `logs/fault_F2c.log`). The Step 3 case does not catch it (nothing promoted; `logs/fault_F2.log`) |
   | F3 | Steps 3 and 5 of the rerun see all draws (`leave_out_last=0`) | `test_retrain_behind_a_rerun_is_compared`: "RETRAIN_REFUSED: No comparison at 100 numbers was possible" (`logs/fault_F3.log`) |

## What I tried and found right
- Builder's item 54 rerun cases, 13 of 13 green on NEW (`logs/i54_rerun_a.log` 6 passed, `logs/i54_rerun_b.log` 7 passed).
- `tests/test_b161_sealed_write_back.py`: 59 passed (`logs/b161_new.log`).
- `tests/test_watcher_loop_lane_a.py` (script form): 40 passed, 0 failed (`logs/lane_new.log`).
- `tests/test_retrain_histories.py`: 257 passed (`logs/rh_new.log`).
- A2, A3, A4, A5 green on NEW.
- Final form of my attack file: NEW 3 failed (A1, A6 ×2), 4 passed (`logs/new_attack_final.log`); FIX 7 of 7 (`logs/fix_attack_final.log`). On FIX also: item 54 rerun cases, 13 of 13 (`logs/fix_i54_rerun.log`); item 54 kill, retrain, interrupt and approve cases, 24 of 24 (`logs/fix_i54_reg.log`); lane A, 40 of 40 (`logs/fix_lane.log`).
- No red was met on NEW in a builder's file, so no comparison with BASE was needed for one. The only BASE run is the switch-off comparison.

## What I did not try
- The whole of `test_practice_loop_item54` on NEW (the builder ran 87); I ran its 13 rerun cases.
- `test_b140_loop_staged_name`, `test_retrain_swap`, `test_practice_random_control`, `test_loop_attribution`, `test_sequence_alignment_s909a`, `test_practice_streams` (not asked of me).
- Two starts at once; the real `_make_clone`; any real step; Gemini or Beta.
- Every test file was grepped for absolute paths into `/home/michael/distributed_prng_analysis` and for real dataset, pointer, ledger and seal files before it ran. The only hits were inside `tmp_path`, folders the tests make themselves (`real` in item 54 is `tmp_path / …`), or comments (lane A `:1578`, `:1793`). Lane A ran with `WL_SELFTEST_DIR=/tmp/s927a_wl_<tree>`. Every test command was started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, under `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0`, one at a time, in the foreground. Peak memory was at most 771 MB (b161). Nothing was killed for memory.
- No read or command was refused.

## The correction tried: `proposed_s927a.diff`
It applies on top of the package (`patch --dry-run -p1` on NEW: clean) and touches one file, `agents/watcher_loop.py`: program lines +14 −6. Hunks:
1. `nullcontext` named plainly.
2. BREAK-1.
3. NIT-7.
4. Question 8, and GAP-2 at the start of the rerun.
5. GAP-1 and GAP-2 at the copying back.

The package itself is not changed.

## Files here
- `ATTACK_s927a.md`, this report.
- `proposed_s927a.diff`, the correction tried.
- `tests_s927a/`: my scratch tests and probes (`test_s927a_attack.py` A1 to A6, `test_s927a_off.py`, `test_s927a_b213.py`, `wal_probe.py`, `iface_probe.py`, `plant.py`, `fix.py`, `run.sh`, `script.sh`, `env.sh`). They are not part of the package.
- `logs/`: every log cited above.
- `SHA256SUMS`, covering every other file in this folder.
