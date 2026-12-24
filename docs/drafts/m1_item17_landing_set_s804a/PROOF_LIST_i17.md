# M1 item 17 landing: targeted proof list (s804a, renewing s793a's)

Base: `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`, then items 25, 7 and 45 (`package_i25_on_item20.diff`, `package_i7_on_item25.diff`, `package_i45_land.diff`, `package_lw45.diff`, in that order), then `package_i17_land.diff`.

**49 lines: s793a's 46 and three more. Not run here**: s804a runs no test and no program of the repository. The proof is the finisher's. Rule: `CLAUDE.md` proof routine item 1, NEW only, one form per file (pytest where pytest collects something, else the script form). BASE is the main on which item 17 lands, after item 45, cached for that sha (proof routine item 2).

**Six lines have no result on this package with items 25, 7 and 45 under it, and must run again:** 1, 14, 16, 17, 48, 49 (column "Again"). The landing proof runs all 49 in NEW in any case.

Results so far, in the Notes column:
- **s801a**, on this exact tree (HEAD `ebb6f68` + 25 + 7 + 45 + lw45 + this package), one file at a time, highest peak 518 MB: lines 1 (35 pass), 2 (13), 3 (46), 4 (60), 5 (30, with read-only git data), 6 (17), 47 (59). Its logs are in `records/s801a/run_logs/`.
- **s796a**, on `e221909` with the s796a package (same code as now, older test file, no items 25, 7, 45), highest peak 703 MB: lines 1 to 13. Its REPORT is `records/REPORT_s796a.md`.
- **s800a** (the last read, on `ebb6f68` with the s796a package): lines 1, 2, 5, 6. **s791a** (the attack, on `4128f4f` with the s788a package): the same files as s796a.
- **s788a** (on `4128f4f`): as in s793a's list.

Changed paths: `agents/watcher_loop.py`, `utils/dataset_release.py`, `tests/test_dataset_release.py`, `tests/test_release_status.py` (new), `tests/test_b140_loop_staged_name.py` (new), `docs/TODO_CONSOLIDATED.md`, and new documents under `docs/drafts/m1_item17_landing_set_s804a/` and `docs/drafts/m1_item17_behind_s801a/`.

## How the list was made (on that tree, `git archive ebb6f68` with the five patches, `/var/tmp/s804a_t/tree`, removed at the end)

- **A**, every test file that imports or names a changed code or test path, the same grep as s793a's (`/bin/grep -rlE 'watcher_loop|dataset_release|test_release_status|test_b140_loop_staged_name' --include='*.py' --include='*.sh' --include='*.json' --include='*.toml' --include='*.ini' --include='*.cfg' tests test_*.py`): 22 hits. Two are helpers (`tests/fixtures/loop_replay/loop_harness.py`, `tests/fixtures/loop_replay/observer/sitecustomize.py`). **Two are new against s793a's list:** `tests/test_watcher_halt_persistence.py` (item 45; `from agents.watcher_loop import LoopRunner`, `:262`) and `tests/test_watcher_trigger_approval.py` (item 25; `from agents import watcher_loop`, `:24`, `:724`, `:824`). They are lines 47 and 48.
- **R**, every test file that reaches a changed path through a program it starts. Outside the tests, two modules import the loop on this tree: `agents/watcher_agent.py` inside `main()` (`:5389`, was `:5338` on `4128f4f`) and, **new with item 25**, `agents/watcher_trigger_approval.py` at module level (`:13`, `from agents.watcher_loop import ChildJournal, StepHook, ...`). That module is imported by `agents/watcher_dispatch.py:498` (`_trigger_approval`, reached from `_scan_watcher_requests` when not a dry run, `:683`, and from `process_chapter_13_request` for `learning_loop` and `pipeline_rerun`, `:570`), and by `chapter_13_triggers.py:537` and `chapter_13_orchestrator.py:601` only when `trigger_approver.retrain` is `watcher` (`watcher_policies.json:201-203` holds `person`; only line 48 sets `watcher`, by `/bin/grep -rlE 'trigger_approver' tests`). The test files that call the scan or `process_chapter_13_request` (`/bin/grep -rlE '_scan_watcher_requests|process_chapter_13_request|scan_watcher_requests|--daemon' tests test_*.py`): lines 18, 20, 26, 35, 47, 48, and `tests/test_u5_grading_output.py`, whose only hit is `--daemon` in a parametrized list (`:233`), read at that line only. The `main()` grep of s793a, run again over the 91 files that name `watcher_agent` here: no new caller of WATCHER's `main()`; the extra hits call another program's `main()` (`S3R`, `G`, `window_optimizer`, `s23`, `pytest`).
- **`tests/test_loop_wiring.py`** (line 49), left out by s793a, is on the list now: it uses `loop_harness`, which names the loop; it starts `chapter_13_orchestrator.py` as a program (`:336`), which item 25 changes; its mutant `M_Q3_PENDING` wraps `request_approval` (`:592`), where item 25 puts the import of the module that imports the loop; and WATCHER's `run_step(6)` in a child (`:88-95`). By reading, on the default policy it does not load the loop. It has never run with this package.
- **B**, `docs/PROOF_CORE_LIST.md`: the same bytes as on `4128f4f` (`diff` empty), 14 entries.
- **C**, every test file that names `TODO_CONSOLIDATED` or `todo_landing_check`: the same 9 files as s793a's.
- Forms: `grep -cE '^\s*def test_'`; fixed paths and git as in s793a's list. Columns git and fixed paths of lines 1 to 46 are carried from s793a's list (made on `4128f4f`); the line numbers in Notes are too, except where a new one is given.
- `land_defaults`: not run. Step 5 and the landing path do not change.

## Files the base packages change that are on this list

| Line | File | Changed by |
|---|---|---|
| 12 | `tests/test_why_report_flags.py` | item 45 |
| 18 | `tests/test_watcher_b109_loopback.py` | item 45 |
| 26 | `tests/test_watcher_safety_repairs.py` | item 25 |
| 47 | `tests/test_watcher_halt_persistence.py` | item 45 |
| 48 | `tests/test_watcher_trigger_approval.py` | item 25 |

Their BASE results must be those of the main after item 45, not of `ebb6f68`.

## Machines (`CLAUDE.md` section 3a, unchanged on `ebb6f68`)

- **VM101 only:** line 33, `tests/test_step23_auto_proof.py` (host name).
- **VM101, alone, by this job's judgement, not a rule:** lines 14, 16, 17 and 49 start the real loop, Step 6, the Step 3 launcher, Step 5 training or Chapter 13 as programs; no peak is measured for them. On the Kamrui they would need 8 GB free at start and may hit 4 GB; a kill there is told to the owner at once and the file goes to VM101 alone.
- **Line 3, `tests/test_dataset_release.py`: only in a scratch clone with made-up files.** Its streams are built under its own temporary folders.
- Every other line: VM101, the Kamrui (`MemoryMax=4G`, `MemorySwapMax=0`, at most six jobs, 8 GB available at start) or SER8 (fresh clone under `~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs, never two training suites together).
- No line needs a GPU. Run with `CUDA_VISIBLE_DEVICES=`. Unset `TFM_WATCHER_HALT_PATH` and `TFM_WATCHER_HALT_LEGACY` (s801a's runner did; line 47 sets its own).

| # | Group | File | Form | git | Fixed paths found | Again | Notes |
|---|---|---|---|---|---|---|---|
| 1 | A | `tests/test_b140_loop_staged_name.py` | pytest | 0 | none | **yes** | NEW, 35 tests. s801a on this tree: 35 passed. Its file changed in s801a (51 lines in, 5 out), so it runs again in the proof. Red on BASE by design |
| 2 | A | `tests/test_release_status.py` | pytest | 0 | none | | NEW. s801a: 13 passed. Imports `test_dataset_release` as a library (`:19`) |
| 3 | A | `tests/test_dataset_release.py` | pytest | 0 | none | | **Scratch clone with made-up files only.** s801a: 46 passed (main's file: 40) |
| 4 | A | `tests/test_dataset_histories.py` | pytest | 0 | none | | s801a: 60 passed |
| 5 | A | `tests/test_watcher_loop_lane_a.py` | script | 1 | `/tmp/cluster_progress.json` `:171`, `:1256`, `:1303`; `/tmp/cluster_progress_loop.json` `:171` | | s801a: 30 passed with read-only git data. G21 red with no git data in the tree, same on main. Run in a clone with history |
| 6 | A | `tests/test_walk_forward_gate_loop_hook.py` | pytest | 0 | `/var/tmp` `:14`, `:30` | | s801a: 17 passed |
| 7 | A | `tests/test_walk_forward_gate_apply.py` | pytest | 0 | `/var/tmp` `:9`, `:41`; `/dev/shm` `:9`; `~/venvs/torch/bin/python` `:13` | | s796a: 77 passed, 1 skipped, same as main. State on disk, not in `/dev/shm` (s796a "Runs that did not count") |
| 8 | A, R | `tests/test_walk_forward_gate_blind.py` | pytest | 1 | `~/.cache/tfm_wf_gate_blind` `:22`; `/dev/shm` `:23`, `:641`; `/tmp/tfm_wf_gate_blind_state` `:641` | | s796a: 225 passed with `test_io_state_root_refused_main_tree` left out (it makes its own git repository); in a proof clone it can run. Set its `~/.cache` folder to scratch. Starts `watcher_agent.py --help` |
| 9 | A | `tests/test_b183_ledger_header.py` | pytest | 2 | none | | s796a: 15 passed with H10, H11, H16 left out (they load `tests/test_grading_link.py` as a library). **The lead decides** whether they run here (s793a's point 6, still open) |
| 10 | A | `tests/test_b179_no_final_before_target.py` | pytest | 0 | none | | s796a: 13 passed |
| 11 | A | `tests/test_attack_s519a.py` | pytest | 0 | none | | s796a: 7 passed |
| 12 | A, B | `tests/test_why_report_flags.py` | pytest | 7 | none | | s796a: 32 passed with read-only git data. Needs a clone with history. **Item 45 changes it** |
| 13 | A | `tests/attack2_item7/test_io_apply.py` | pytest | 0 | none | | s796a: 16 passed, 1 red on main and with the package: `test_X3_2_reconcile_open_try_trusts_unverified_gate_result_pass` |
| 14 | A, R | `tests/test_loop_entry_replay.py` | pytest | 2 | `/tmp/cluster_progress.json` `:42`, `:152`, `:166` | **yes** | **Never run on any form of the package.** Starts the real loop (`watcher_agent.py --loop`) and Step 6 as programs, in git clones it makes. Known reds on main: E09, E28. VM101 alone |
| 15 | A, C | `tests/test_proof_select.py` | pytest | 1 | none | | Names the loop only as a string; runs git writes in its own folders |
| 16 | A | `tests/test_step3_history_guard.py` | pytest | 1 | `/dev/shm/prng/step3` `:5`, `:62`, `:676`; `/dev/shm` `:13` | **yes** | **Never run on any form of the package.** Runs the real Step 3 launcher. Names the loop at `:1027`. Read it before it runs; VM101 alone |
| 17 | A, C | `tests/test_b136_step5_all_families_failed.py` | pytest | 2 | none | **yes** | **Never run on any form of the package.** Its one case with the loop's file name (`:1228`) trains with the real Step 5. VM101 alone |
| 18 | R | `tests/test_watcher_b109_loopback.py` | pytest | 0 | none | | Calls `W.main()`; names the request scan or `process_chapter_13_request`. **Item 45 changes it** |
| 19 | R | `tests/test_attack_s451a_b143_b144.py` | pytest | 0 | `/tmp/agent_halt` `:107` | | `main()` with `--approve`, `--run-pipeline` argv, stubbed |
| 20 | R | `tests/test_attack_s467a_b143_b144.py` | pytest | 1 | `/tmp/agent_halt` `:122` | | `wa.main()`; names the request scan or `process_chapter_13_request` |
| 21 | R | `tests/test_attack_s478a_b143_b144.py` | pytest | 0 | none | | `wa.main()` |
| 22 | R | `tests/test_attack_s488a_b143_b144.py` | pytest | 0 | none | | `main()` with `--approve` |
| 23 | R | `tests/test_watcher_applied_record.py` | pytest | 1 | none | | `W.main()` |
| 24 | R | `tests/test_watcher_b143_b144_proposal.py` | pytest | 0 | none | | `wa.main()` |
| 25 | R | `tests/test_watcher_b143_b144.py` | pytest | 0 | none | | `wa.main()` |
| 26 | R | `tests/test_watcher_safety_repairs.py` | script | 1 | `/tmp/agent_halt` `:17`, `:50`, `:643`, `:664` | | `run_main(W.main, ...)` with WATCHER's agent class stubbed; names the request scan or `process_chapter_13_request`. **Item 25 changes it** |
| 27 | B | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | — | — | | Always NEW |
| 28 | B | `tests/test_switch_check.py` | pytest | 10 | `~/tfm_test_fixtures/switch_check` `:11`, `:34`; `/dev/shm` `:13`; `~/distributed_prng_analysis` `:36` | | `E2E_SELFTEST_DIR` under the NEW copy |
| 29 | B | `tests/test_registry_repair.py` | pytest | 2 | `~/distributed_prng_analysis` `:33` | | |
| 30 | B | `tests/test_registry_ll_register.py` | pytest | 3 | none | | Red on main: `test_ll_argv_behaviour` |
| 31 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | 2 | none | | |
| 32 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | 0 | none | | |
| 33 | B | `tests/test_step23_auto_proof.py` | pytest | 1 | `/dev/shm` `:24`, `:108`, `:218`, `:553` | | **VM101 only** (host name); red off VM101 |
| 34 | B | `tests/test_b107_trial_end_flush.py` | pytest | 0 | none | | |
| 35 | B, R | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | 0 | none | | Names the request scan or `process_chapter_13_request`; when either reaches `_trigger_approval`, item 25's module loads the loop on this tree |
| 36 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | 0 | none | | |
| 37 | B | `tests/test_benching_switch.py` | pytest | 7 | none | | Alone; needs a clone with history |
| 38 | B | `tests/test_r19_score_carryover.py` | pytest | 1 | none | | |
| 39 | B | `tests/test_walk_forward_gate_core.py` | pytest | 0 | `/tmp/gate_STOP` `:64` | | |
| 40 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | 1 | `~/d` `:24`; `/tmp/x` `:60`, `:61` | | |
| 41 | C | `tests/test_proof_select_measured.py` | pytest | 2 | `/tmp/input` `:124`, `:236` | | |
| 42 | C | `tests/test_s81b_stale_chunk_off.py` | script | 2 | `/dev/shm` `:36` | | `--out <NEW>/logs/...`. Alone |
| 43 | C | `tests/test_selfplay_trend_record.py` | script | 1 | none | | |
| 44 | C | `tests/test_step3_stale_chunk_repro.py` | script | 2 | `/dev/shm/prng/step3` `:44-48`; `/dev/shm` `:17` | | `--out logs/...` (relative). Alone |
| 45 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | 2 | none | | Alone (LightGBM) |
| 46 | C | `tests/test_todo_landing_check.py` | pytest | 2 | none | | Always NEW |
| 47 | A, R | `tests/test_watcher_halt_persistence.py` | pytest | 0 | `/tmp/agent_halt` `:598`; `/dev/shm` `:736` | | **New on the list.** Item 45's file; imports `LoopRunner` (`:262`). s801a on this tree: 59 passed |
| 48 | A, R | `tests/test_watcher_trigger_approval.py` | pytest | 0 | none | **yes** | **New on the list.** Item 25's file, 48 tests; imports the loop and item 25's module, which imports it; the only file that sets the approver to `watcher`. No result with this package on top |
| 49 | R | `tests/test_loop_wiring.py` | pytest | 6 | none | **yes** | **New on the list** (s793a left it out). 10 tests; uses `loop_harness`, starts `chapter_13_orchestrator.py` and WATCHER's `run_step(6)` in children. Needs a clone with history. VM101 alone. Never run with this package |

## Files that are not run

- `scripts/diagnostics/e2e_walk_forward_selftest.py`: never run (s793a's brief). It names neither changed module.
- `tests/test_grading_link.py`: never run (s788a's order). Line 9's H10, H11, H16 load it as a library.
- `tests/test_walk_forward_gate_e2e.py`, `tests/test_b35_step2_pin_default.py`, `tests/test_c13_audit_result_g.py`: name no changed path. `tests/test_c13_audit_result_g.py` calls the real `request_approval` (`:557`, `:640`); on the default policy that does not import item 25's module.
- `tests/test_u5_grading_output.py` (item 7): its `--daemon` hit is a parametrized mode list (`:233`), read at that line only.
- `tests/test_why_report_auto.py` (lw45 changes it): loads `watcher_agent.py` without calling `main()` (s793a's reading, not repeated).
- `tests/test_step0_trse_repair.py`, `tests/test_s172_phase6_p05_dataset_authority.py`, `tests/test_watcher_llm_integration.py` and the other files of the 91 that name `watcher_agent`: they import it, use it as a stand-in's argv or call another program's `main()`; read by grep line, not each file in full.
- Not in the repository: s788a's `checks/take_fix_out.py` and its logs; the attack probes `probe_replay.py` and `replay_equal.py`; s796a's logs and `checks/`; s791a's `logs/fault_effects.txt`.

**What a grep cannot see:** a test that loads the loop through a variable path, or that sets the approver to `watcher` in a file it writes at run time, would be missed. The R group rests on the four import sites above.

## Known reds, to compare with BASE

- From records: `test_registry_ll_register.py::test_ll_argv_behaviour` (line 30); `test_step23_auto_proof.py` off VM101 (line 33); `attack2_item7/test_io_apply.py::test_X3_2_reconcile_open_try_trusts_unverified_gate_result_pass` (line 13, main's own); `test_watcher_loop_lane_a.py` G21 without git data (line 5); `test_loop_entry_replay.py` E09, E28 (line 14).
- Lines 1 and 2 are new: compare with the package's own results (35 and 13 passed), not with BASE.
- Lines 14, 16, 17, 48 and 49 have no result with this package. A red there that is not in the BASE cache is rerun alone in both copies (proof routine item 2).

Nothing here measures hit rate.
