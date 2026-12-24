# M1 item 45 landing: targeted proof list (s777a, brought up to date by s799a)

Base: `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`, with items 25 and 7 landed first (s777a's base was `d563a51064f0a79ba02ec68036d72ff247b42652`). **121 test files, one job each** (s777a's 119, and two that items 25 and 7 add; section "Added by s799a"). **Not run here**: neither s777a nor s799a runs a test. The proof and its results are the finisher's. BASE for this proof is the main on which items 25 and 7 have landed, or a docs-only commit after it, such as this set's exchange commit (proof routine item 2); the sentence below that names `d563a51` as BASE is s777a's and is replaced by this one.

**Original text of s777a follows** (with rows 81 and 118 changed and rows 120 and 121 added by s799a).

s777a: Base: `d563a51064f0a79ba02ec68036d72ff247b42652`. **119 test files, one job each. Not run here**: s777a runs no test. The proof is the finisher's. Rule: `CLAUDE.md` proof routine item 1, NEW only, one form per file (pytest where pytest collects something, else the script form). BASE results must be those of `d563a51`, or of a docs-only commit after it, such as this set's exchange commit (proof routine item 2).

**No test has ever run on `d563a51`, `36c0a3b` or `16b1e35` with this package.** The builder ran on `c7f34e3`, the last attack (l056a) on `684a012`; Gemini ran nothing. Since then `6f70b93` (B119) changed `agents/watcher_agent.py` and `tests/test_why_report_flags.py`, and `496fa25` (item 20) changed `chapter_13_orchestrator.py`. This proof is the answer to Gemini's Q6, above all `tests/test_why_report_flags.py::test_argv_builders_unchanged` with B119's step before `_b97_undo` (`:1345-1360`), which nobody has run.

Changed paths: `agents/safety/kill_switch.py`, `agents/walk_forward_gate_io.py`, `agents/watcher_agent.py`, `agents/watcher_dispatch.py`, `agents/watcher_loop.py`, `chapter_13_orchestrator.py`, `gate12_launch.sh`, `tests/test_gate12_cleantree_admission.py`, `tests/test_watcher_b109_loopback.py`, `tests/test_why_report_flags.py`, `docs/WATCHER_HALT_RUNBOOK.md` (new), `tests/test_watcher_halt_persistence.py` (new), and `docs/TODO_CONSOLIDATED.md`. The exchange commit changes `docs/exchange/GEMINI_LEDGER.md` and adds documents only.

## Added by s799a (lw45; items 25 and 7 under item 45)

Made on a `git archive ebb6f68` tree with item 25's, item 7's, item 45's and lw45's packages applied, in that order.

- **The test files lw45 adds or changes:** `tests/test_stage4_miner_launch.py` (row 81) and `tests/test_why_report_auto.py` (row 118). Both were already on the list by search A; their rows now carry lw45's numbers. lw45 adds no test file. Its third path, `docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff`, is named by no other test file (`/bin/grep -rlE 'stage4_miner_launch|test_why_report_auto|test_stage4_miner_launch' --include='*.py' --include='*.sh' .`: the two tests and four proof scripts under `docs/drafts/`, which are not test files).
- **Because items 25 and 7 stand under item 45:** search A run again with lw45's names added finds two test files that are not on `ebb6f68` and that name item 45's changed paths: `tests/test_watcher_trigger_approval.py` (item 25; row 120) and `tests/test_u5_grading_output.py` (item 7; row 121). The other new matches were helpers, fixtures, mutant runners and draft copies, which this list leaves out as s777a did. Forms by `def test_` (†), not collected here.
- `tests/test_watcher_safety_repairs.py` (row 117) is changed by item 25 and runs as item 25 left it.
- Items 25's and 7's other test files (`tests/test_u5_verifier_chain.py`, `tests/test_u5_verifier_release_output.py`) name none of item 45's paths; they belong to those items' own proofs.

## How the list was made (on a `git archive d563a51` tree with the package applied)

- **A**, every test file that imports or names a changed path, and the files the package adds or changes: `/bin/grep -rlE 'kill_switch|watcher_agent|watcher_dispatch|watcher_loop|walk_forward_gate_io|chapter_13_orchestrator|gate12_launch|WATCHER_HALT_RUNBOOK|test_watcher_halt_persistence|test_why_report_flags|test_watcher_b109_loopback|test_gate12_cleantree_admission|agents\.safety|agents/safety' --include='*.py' --include='*.sh' .`, kept to `tests/` and root `test_*.py`: 126 files; 22 of them are helpers, fixtures, mutant runners or Run 4 capture scripts (list under "Files that are not run"), so 104 test files. The search reads names. Every file that imports any `agents.*` module also loads `agents/watcher_agent.py` through `agents/__init__.py:32`; that is so on main too, and such files are not added unless they name a changed path.
- **B**, `docs/PROOF_CORE_LIST.md`: 14 entries, 7 already in A.
- **C**, because the to-do changes, every test file that names `TODO_CONSOLIDATED` or `todo_landing_check`: 9 files, 2 already in A.
- **D**, because the ledger changes, every test file that names `GEMINI_LEDGER`, `to_gemini` or `from_gemini`: 1 file, the Gemini relay's own test.
- **Form:** where the file is on B119's list (`docs/drafts/b119_landing_set_20261223/PROOF_LIST_B119.md`, made with `pytest --collect-only` on `b6f5e60`), its form is kept. Otherwise (marked †) a file with a `def test_` line is pytest and one without is a script; not collected here.
- **git** counts lines that call git (`git log|show|rev-parse|diff|cat-file|ls-files|status` or a `"git"` argv). A file with a count may need a clone with history, not an archive tree.
- **Fixed paths:** `/home/michael...`, `~/...`, `/tmp/...`, `/dev/shm...`, `Path.home()`, `expanduser(...)` by grep on each file, first five hits with line numbers; `+n` means more. A hit may sit in a docstring or a default; most were not read further.
- **HALT:** every file that names a halt path, `create_halt`, `clear_halt`, `probe_halt`, `halt_file`, `LEGACY_HALT_PATH` or the two settings was read at those lines. Its note says whether it writes, deletes or reads the real `/tmp/agent_halt` and how it keeps away. **HOME:** the file names a path in the home folder (lines given).
- B119's known-red notes are copied as "B119 list:"; they are from that list's records and bases, not results on `d563a51`.
- `land_defaults`: not run. Step 5 and the landing path do not change.

## Keeping away from the real halt file and the home folder

- **No file on this list writes or deletes the real `/tmp/agent_halt`**, by reading the lines below. Three read it: `test_walk_forward_gate_attack_failopen.py` (skips a case if it stands), the two `test_watcher_*_repairs.py` files (compare it before and after, and go red if it changed), and the files that build WATCHER or `KillSwitch` with the default path (`test_watcher_agent.py`, `test_subphase2.py`, `test_attack_s451a/s467a`, `test_loop_wiring.py`, `test_watcher_llm_integration.py`). A standing real stop can therefore change their result, in BASE and NEW alike.
- `test_watcher_agent.py` writes and deletes `/tmp/test_watcher_halt` (`:214-231`), a fixed name beside the real flag.
- **Run every job with `TFM_WATCHER_HALT_PATH` and `TFM_WATCHER_HALT_LEGACY` unset** (`env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY ...`), in BASE and NEW. With the package, the default halt path follows that setting (`kill_switch.py:36-37`), so a value in the runner's environment would send the default-path files to a real lasting flag. `test_watcher_halt_persistence.py` and `test_gate12_cleantree_admission.py` set or drop them themselves.
- **Run the 117 files (s777a: 115) that are not VM101-only on the Kamrui**, where no WATCHER runs, so its `/tmp/agent_halt` is not a live stop. On VM101, before and after each of the four VM101 files, record whether `/tmp/agent_halt` exists and its sha256 (`ls -l /tmp/agent_halt; sha256sum /tmp/agent_halt`); the two must agree. l056a ran every probe with a private `/tmp` and the live repository folder covered (its "How this was run"); that is one way to do the same.
- **Home folder:** the notes name each file's home paths. Several scripts `cd ~/distributed_prng_analysis` or source `~/venvs/torch/bin/activate` (as in earlier lists); the clone's runner sets `HOME` or the working folder as before. `test_gate12_cleantree_admission.py` sets a fake `HOME` (`:470`) but reads `~/gate12_attempt3_20260810_200824/` (VM101 only). `test_walk_forward_gate_apply.py`, `_attack_apply.py` and `_loop_hook.py` write under `/var/tmp` unless `U3_TEST_TMP` is set: set it under NEW.

## Machines (`CLAUDE.md` section 3a)

- **VM101 only (4):** `tests/test_gate12_cleantree_admission.py` (its folder in the home folder), `tests/test_loop_entry_replay.py`, `tests/test_loop_wiring.py`, `tests/test_step23_auto_proof.py` (host name; B119 list). VM101 rules: one proof job and one agent; free memory stated first, peak plus 4 GB must fit.
- **Every other file:** the Kamrui (`systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0`, at most six jobs, 8 GB available at each start) or VM101. A job killed at the limit on the Kamrui is told to the owner at once, with file and peak, and may be rerun on VM101 alone.
- No line needs a GPU. Run with `CUDA_VISIBLE_DEVICES=`. l056a's highest peak was 994 MB.
- Not run by l056a, for reasons in its second attack: `test_stage4_miner_launch.py`, `test_beta_relay.py` (not on this list), `test_s172_run4_routing_patch.py`, `test_why_report_auto.py`, `test_step1_search_record_stage1.py`, `attack2_item7/test_io_apply.py`.

## The list

| # | Group | File | Form | Where | git | Fixed paths found | Notes |
|---|---|---|---|---|---|---|---|
| 1 | B | `scripts/todo_landing_check.py` | script | Kamrui or VM101 | 1 | none | B119 list: **red on main: row B205 still says "this commit"** (run here; READY, FOR THE OWNER 3) |
| 2 | A | `test_phase_8_soak.py` | pytest † | Kamrui or VM101 | 0 | none |  |
| 3 | A | `test_subphase2.py` | pytest † | Kamrui or VM101 | 0 | `~/distributed_prng_analysis:8` | HALT: `KillSwitch()` with the default path (`:117`, `:190`): reads the real `/tmp/agent_halt` (read only, by reading `:110-205`); HOME: names a home path (8) |
| 4 | A | `test_task_8_4.py` | script † | Kamrui or VM101 | 0 | `~/distributed_prng_analysis:8` | HOME: names a home path (8) |
| 5 | A | `test_watcher_agent.py` | pytest | Kamrui or VM101 | 0 | `~/distributed_prng_analysis:8` `/tmp/test_watcher_halt:214` | HALT: writes and deletes `/tmp/test_watcher_halt` (`:214-231`), a fixed path next to the real one, not the real one; `check_safety()` and `WatcherConfig()` at `:44`, `:72` read the real `/tmp/agent_halt` (read only); HOME: names a home path (8); B119 list: red on main: 2 (lead, BASE `b11ce2f`) |
| 6 | A | `tests/attack2_item7/test_gate_core.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 7 | A | `tests/attack2_item7/test_io_apply.py` | pytest † | Kamrui or VM101 | 0 | none | HALT: `stop_present(..., agent_halt="")` turns the WATCHER flag off (`:243`, `:387-391`) |
| 8 | A | `tests/attack4_item7/test_attack4.py` | pytest † | Kamrui or VM101 | 0 | `/tmp/blind:7` `/tmp/tt:7` `/tmp/r:8` `/tmp/pt:9` |  |
| 9 | A | `tests/attack_s299a/test_s299a_attacks.py` | pytest | Kamrui or VM101 | 0 | none | B119 list: red on main: 7 (lead, BASE `b11ce2f`) |
| 10 | A | `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 11 | A | `tests/attack_s386a/test_attack_s386a_b160.py` | pytest † | Kamrui or VM101 | 1 | none |  |
| 12 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest † | Kamrui or VM101 | 1 | `~/d:24` `/tmp/x:60` `/tmp/x/:61` | HOME: names a home path (24) |
| 13 | A | `tests/attack_s388a/test_attack_s388a_b160.py` | pytest † | Kamrui or VM101 | 0 | none |  |
| 14 | A | `tests/attack_s404a/test_attack_s404a.py` | pytest | Kamrui or VM101 | 2 | none |  |
| 15 | A | `tests/attack_s433a/test_s433a_f2_attack.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 16 | A | `tests/attack_s438a/test_attack_s438a.py` | pytest † | Kamrui or VM101 | 0 | none |  |
| 17 | A | `tests/test_1b_step6_nn_refusal.py` | script | Kamrui or VM101 | 0 | none | B119 list: red in the B150 proof in both trees (`S6NN.cli_exit_codes`), green in the B35 proof |
| 18 | A | `tests/test_attack_s451a_b143_b144.py` | pytest | Kamrui or VM101 | 0 | `/tmp/agent_halt:107` | HALT: patches `open` for `/tmp/agent_halt` (`:105-107`) and stubs `check_safety`; existence of the real file may still be read |
| 19 | A | `tests/test_attack_s467a_b143_b144.py` | pytest | Kamrui or VM101 | 1 | `/tmp/agent_halt:122` | HALT: patches `open` for `/tmp/agent_halt` (`:121-123`) and stubs `check_safety`; `WatcherConfig()` at `:36`, `:91`, `:125` keeps the default path (read only, not traced further); B119 list: green with `tests_only_s467a.diff`; 1 red without it |
| 20 | A | `tests/test_attack_s478a_b143_b144.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 21 | A | `tests/test_attack_s488a_b143_b144.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 22 | A | `tests/test_attack_s519a.py` | pytest † | Kamrui or VM101 | 0 | none |  |
| 23 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 24 | B | `tests/test_b107_trial_end_flush.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 25 | A+C | `tests/test_b136_step5_all_families_failed.py` | pytest | Kamrui or VM101 | 2 | none |  |
| 26 | A | `tests/test_b137_dead_rig.py` | pytest † | Kamrui or VM101 | 1 | `/dev/shm.:14` `/dev/shm/prng/step3/:73` `/home/michael/distributed_prng_analysis/:73` `/home/michael/distributed_prng_analysis/}:185` `/home/michael/distributed_prng_analysis/}:193` +2 | HOME: names a home path (73,185,193,241) |
| 27 | A | `tests/test_b137_fix_r2.py` | pytest † | Kamrui or VM101 | 0 | none |  |
| 28 | A | `tests/test_b160_step1_run_identity.py` | pytest † | Kamrui or VM101 | 0 | none |  |
| 29 | A | `tests/test_b161_sealed_write_back.py` | pytest † | Kamrui or VM101 | 2 | none |  |
| 30 | A | `tests/test_b179_no_final_before_target.py` | pytest † | Kamrui or VM101 | 0 | none |  |
| 31 | A | `tests/test_b183_ledger_header.py` | pytest † | Kamrui or VM101 | 3 | none |  |
| 32 | A | `tests/test_b35_attack_s566a.py` | pytest | Kamrui or VM101 | 1 | none |  |
| 33 | A | `tests/test_b35_step2_pin_default.py` | pytest | Kamrui or VM101 | 2 | none | B119 list: **NEW RED with this set: 1 of 87** (`test_keep_other_manifests_have_no_bool_flag_args_and_apply_off`); READY, FOR THE OWNER 1 |
| 34 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | Kamrui or VM101 | 2 | none |  |
| 35 | A | `tests/test_b94_held_sidecar.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 36 | B | `tests/test_benching_switch.py` | pytest | Kamrui or VM101 | 10 | none |  |
| 37 | A | `tests/test_c13_audit_result_g.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 38 | A | `tests/test_cache_policy_v7.py` | script † | Kamrui or VM101 | 6 | `/tmp/checkout/tests/:37` `/home/michael/run4_launch.sh:85` `/tmp/cache.root:109` `/tmp/cacheYroot:147` `/tmp/cache.root:147` +12 | HOME: names a home path (85) |
| 39 | A | `tests/test_chapter13_previous_result.py` | pytest † | Kamrui or VM101 | 0 | none |  |
| 40 | A | `tests/test_dataset_histories.py` | pytest † | Kamrui or VM101 | 0 | none |  |
| 41 | A | `tests/test_e2e_vote_ll5.py` | script † | Kamrui or VM101 | 0 | none |  |
| 42 | A | `tests/test_f2_r1_beside_pointer.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 43 | A | `tests/test_flag_model_binding.py` | pytest | Kamrui or VM101 | 1 | none | HALT: `halt_file` under its root (`:1218`) |
| 44 | A | `tests/test_gate12_cleantree_admission.py` | script | VM101 | 9 | `/home/michael/gate12_attempt3_20260810_200824/git_status_porcelain.txt`::17` `~/venvs/torch/bin/activate:60` `/home/michael/gate12_attempt3_20260810_200824:92` `~/distributed_prng_analysis:417` `~/distributed_prng_analysis.:1114` | HALT and HOME: the sandbox remaps `LEGACY_HALT_PATH` through a `sitecustomize.py` (`:462-467`), drops both settings (`:468-469`) and sets a fake `HOME` (`:470`). CHANGED by the package. Reads `~/gate12_attempt3_20260810_200824/` (B119 list): VM101 only; HOME: names a home path (17,60,92,417,1114); B119 list: reads `~/gate12_attempt3_20260810_200824/`, not on the Kamrui |
| 45 | A | `tests/test_gate12_concurrency_sampler.py` | script † | Kamrui or VM101 | 0 | `~/venvs/torch/bin/activate:64` | HOME: names a home path (64) |
| 46 | A | `tests/test_gate12_gpu_gate.py` | script | Kamrui or VM101 | 0 | `~/venvs/torch/bin/activate:22` | HOME: names a home path (22); B119 list: red on the Kamrui: stops at the host name, tests nothing there |
| 47 | D | `tests/test_gemini_relay.py` | script † | Kamrui or VM101 | 0 | none |  |
| 48 | A | `tests/test_grading_link.py` | pytest | Kamrui or VM101 | 3 | `/dev/shm,:1137` | B119 list: red on main: G61 (B150 record, B161 BASE) |
| 49 | A | `tests/test_ll6_inference_bundle.py` | script | Kamrui or VM101 | 7 | `/tmp/matplotlib-:23` `Path.home():99` `Path.home():99` `/tmp/matplotlib-:104` `/tmp/matplotlib-:117` +2 | HOME: names a home path (99) |
| 50 | A | `tests/test_ll7_signed_attribution.py` | script † | Kamrui or VM101 | 1 | none |  |
| 51 | A | `tests/test_loop_entry_replay.py` | pytest | VM101 | 2 | `/tmp/cluster_progress.json:42` `/tmp/cluster_progress.json:152` `/tmp/cluster_progress.json:166` | B119 list: red on main: E09, E28 on VM101. Fresh clone, first |
| 52 | A | `tests/test_loop_wiring.py` | pytest | VM101 | 6 | none | HALT: builds WATCHER with the default path (`:94`) and runs `run_step(6)` in a child; not traced whether that child reads `/tmp/agent_halt`. VM101 only; B119 list: 10 passed on VM101. Fresh clone, second |
| 53 | A | `tests/test_miner_skip_switch.py` | script | Kamrui or VM101 | 4 | none |  |
| 54 | A | `tests/test_outcome_known_k125.py` | pytest † | Kamrui or VM101 | 1 | none |  |
| 55 | A | `tests/test_owner_land.py` | script | Kamrui or VM101 | 1 | `~/venvs/torch/bin/activate:9` `/home/michael:114` `/home/michael/venvs/torch/bin/python3:353` | HOME: names a home path (9,114,353) |
| 56 | A | `tests/test_owner_land_cwd_guard.py` | pytest | Kamrui or VM101 | 2 | none |  |
| 57 | A | `tests/test_preflight_cleanup_r1_fixes.py` | script | Kamrui or VM101 | 2 | `/dev/shm/prng/step2:23` `~/venvs/torch/bin/activate:40` `/dev/shm/prng:179` | HOME: names a home path (40); B119 list: red in the B35 proof (with B35); no BASE read by me |
| 58 | A+C | `tests/test_proof_select.py` | pytest | Kamrui or VM101 | 1 | none |  |
| 59 | C | `tests/test_proof_select_measured.py` | pytest | Kamrui or VM101 | 2 | `/tmp/input:124` `/tmp/input:236` |  |
| 60 | A | `tests/test_pwc_backup_stage3.py` | script | Kamrui or VM101 | 1 | none | B119 list: red on main (B161 BASE) |
| 61 | B | `tests/test_r19_score_carryover.py` | pytest | Kamrui or VM101 | 1 | none |  |
| 62 | A+B | `tests/test_registry_ll_register.py` | pytest | Kamrui or VM101 | 3 | none | B119 list: red without B119 too: `test_ll_argv_behaviour`, same assertion text (run here) |
| 63 | B | `tests/test_registry_repair.py` | pytest | Kamrui or VM101 | 2 | `~/distributed_prng_analysis:33` `expanduser():33` | HOME: names a home path (33) |
| 64 | A | `tests/test_s172_admission_binding.py` | script | Kamrui or VM101 | 1 | `~/distributed_prng_analysis:51` `~/venvs/torch/bin/activate:52` | HOME: names a home path (51,52); B119 list: red on main: 9 (B143 record) |
| 65 | A | `tests/test_s172_d6_2_checkpoint_reconciliation.py` | script | Kamrui or VM101 | 0 | none | B119 list: red on main (B161 BASE) |
| 66 | A | `tests/test_s172_d6_liveness_gate.py` | script | Kamrui or VM101 | 1 | `/tmp/gate:187` `/tmp/gate:488` `/tmp/gate:624` `/tmp/minerlogs/gpu:727` `/tmp/minerlogs/gpu:741` +3 | HOME: names a home path (1055); B119 list: red in the B35 proof (needs `~/d6_dryrun2_riglogs_20260814`, not on the Kamrui) |
| 67 | A | `tests/test_s172_f1_lease_origin.py` | script † | Kamrui or VM101 | 2 | `~/venvs/torch/bin/activate:72` `/tmp/f:73` | HOME: names a home path (72) |
| 68 | A | `tests/test_s172_phase4_coordinator.py` | script | Kamrui or VM101 | 3 | `~/distributed_prng_analysis:34` `~/venvs/torch/bin/activate:35` `/home/michael/secret:492` | HOME: names a home path (34,35,492); B119 list: red in the B35 proof (with B35); no BASE read by me |
| 69 | A | `tests/test_s172_phase6_p05_dataset_authority.py` | script | Kamrui or VM101 | 1 | `~/distributed_prng_analysis:22` `~/venvs/torch/bin/activate:23` | HOME: names a home path (22,23); B119 list: red on main (B161 BASE); reads the clone's dataset files: INCOMPLETE unless the lead copies them in |
| 70 | A | `tests/test_s172_resolved_execution_set.py` | script | Kamrui or VM101 | 0 | `~/venvs/torch/bin/activate:28` | HOME: names a home path (28); B119 list: red in the B35 proof: host name (s548a: 21 in BASE and NEW) |
| 71 | A | `tests/test_s172_run4_routing_patch.py` | script | Kamrui or VM101 | 1 | `/home/michael/distributed_prng_analysis/daily3.json:221` `/home/michael/distributed_prng_analysis/daily3.json:225` | HOME: names a home path (221,225); B119 list: red on main: 25/26 (B161 BASE) |
| 72 | A | `tests/test_s172_staging_backpressure.py` | script | Kamrui or VM101 | 2 | `~/distributed_prng_analysis:28` `~/venvs/torch/bin/activate:29` `/tmp/s:31` `/home/michael/miner_staging/miner_ledger.db`:116` | HOME: names a home path (28,29,116) |
| 73 | A | `tests/test_s172_staging_partb.py` | script | Kamrui or VM101 | 0 | `~/distributed_prng_analysis:26` `~/venvs/torch/bin/activate:27` `/dev/shm:174` `/dev/shm:176` `/dev/shm:184` +8 | HOME: names a home path (26,27) |
| 74 | A | `tests/test_s295a_lock_and_trap.py` | pytest | Kamrui or VM101 | 0 | `/dev/shm.:6` |  |
| 75 | A | `tests/test_s453a_b119_attack.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 76 | A | `tests/test_s477a_b119_attack.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 77 | C | `tests/test_s81b_stale_chunk_off.py` | script | Kamrui or VM101 | 3 | `/dev/shm.:36` |  |
| 78 | A | `tests/test_seed_domain_cursor_amendment.py` | script | Kamrui or VM101 | 0 | `~/distributed_prng_analysis:34` `~/venvs/torch/bin/activate:35` `/tmp/seed_domain_cursor.log:37` `/tmp/s:185` `/tmp/s:186` +2 | HOME: names a home path (34,35); B119 list: red on main (B161 BASE) |
| 79 | A | `tests/test_selfplay_nn.py` | pytest | Kamrui or VM101 | 9 | none |  |
| 80 | C | `tests/test_selfplay_trend_record.py` | script | Kamrui or VM101 | 1 | none |  |
| 81 | A | `tests/test_stage4_miner_launch.py` | script † | Kamrui or VM101 | 0 | `~/venvs/torch/bin/activate:183` (text it looks for in the launcher) | HALT: P10 uses a stand-in `agent_halt_standin` in its scratch tree (`:135`, `:176`); P11 sets `TFM_WATCHER_HALT_PATH` to a scratch lasting flag in the child's environment only and points a copied kill switch's `LEGACY_HALT_PATH` at a scratch file (`:190-198`); the real `/tmp/agent_halt` is no longer named. CHANGED by lw45: the builder's run gave 25 of 25 with items 25 and 45 (`READY_lw45.md`). Not run by l056a |
| 82 | A | `tests/test_step0_switches_item6c.py` | script | Kamrui or VM101 | 6 | `~/venvs/torch:8` | HALT: `halt_file` under its root (`:720`); HOME: names a home path (8) |
| 83 | A | `tests/test_step0_trse_repair.py` | script | Kamrui or VM101 | 7 | `~/tfm_worktrees/_review/step:4` `~/venvs/torch:8` `/home/michael/distributed_prng_analysis:51` `expanduser("~"):1996` `/dev/shm:2086` +3 | HALT: `halt_file` under its root (`:459`); HOME: names a home path (4,8,51,1996) |
| 84 | A | `tests/test_step1_b123_d4_s409a_lock.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 85 | A | `tests/test_step1_b123_published_trial_config.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 86 | A | `tests/test_step1_random_screen.py` | script | Kamrui or VM101 | 9 | `~/venvs/torch:4` `/home/michael/distributed_prng_analysis/:1361` `/home/michael/distributed_prng_analysis/\:2605` | HOME: names a home path (4,1361,2605) |
| 87 | A | `tests/test_step1_search_record_stage1.py` | script | Kamrui or VM101 | 0 | `~/venvs/torch/bin/activate:25` | HALT: `halt_file` under its folder (`:493`, `:1616`); HOME: names a home path (25); B119 list: red in the B35 proof: reads the clone's `daily3.json`; INCOMPLETE unless the lead copies it in |
| 88 | A+B | `tests/test_step23_auto_proof.py` | pytest | VM101 | 1 | `/dev/shm:24` `/dev/shm,:108` `/dev/shm:218` `/dev/shm:553` `/dev/shm:567` +1 | HALT: `halt_file` under its tree (`:255`). VM101 only (host name); B119 list: 21 passed on VM101; 13 red on the Kamrui (host name) |
| 89 | A | `tests/test_step23_runtree_endpoints_build.py` | pytest | Kamrui or VM101 | 1 | `/home/michael/distributed_prng_analysis:37` `/home/michael/rocm_env/bin/python:86` `/home/michael/rocm_env/bin/python:87` `/dev/shm/prng/step3/train_history.json:135` `/dev/shm:429` | HOME: names a home path (37,86,87) |
| 90 | A | `tests/test_step2_recheck_inputs_s109f.py` | script | Kamrui or VM101 | 3 | `~/venvs/torch/bin/activate:63` `/home/michael/run06r1b_20261205:89` | HOME: names a home path (63,89); B119 list: red in the B35 proof (needs `~/run06r1b_20261205`) |
| 91 | A | `tests/test_step3_history_guard.py` | pytest | Kamrui or VM101 | 2 | `/dev/shm/prng/step3/<file:5` `/dev/shm.:13` `/dev/shm/prng:62` `/dev/shm/prng/step3\nR3_ERRORS=\n_r3_names(:676` `/dev/shm/prng/step3\nR3_ERRORS=\n_r3_names(:820` +1 |  |
| 92 | C | `tests/test_step3_stale_chunk_repro.py` | script | Kamrui or VM101 | 3 | `/dev/shm.:17` `/dev/shm/prng,:44` `/dev/shm/prng/step3:47` `/dev/shm/prng/step3/:48` `/home/michael/distributed_prng_analysis:81` +7 | HOME: names a home path (81,227,234) |
| 93 | A | `tests/test_step5_old_vmap_guard.py` | pytest | Kamrui or VM101 | 1 | none | HALT: `halt_file` under its root (`:480`) |
| 94 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | Kamrui or VM101 | 2 | none |  |
| 95 | A+B | `tests/test_switch_check.py` | pytest | Kamrui or VM101 | 1 | `~/tfm_test_fixtures/switch_check/sc_run_:11` `/dev/shm:13` `~/tfm_test_fixtures/switch_check:34` `expanduser():34` `~/distributed_prng_analysis:36` +7 | HOME: names a home path (11,34,36,45) |
| 96 | C | `tests/test_todo_landing_check.py` | pytest | Kamrui or VM101 | 2 | none |  |
| 97 | A | `tests/test_walk_forward_gate_apply.py` | pytest | Kamrui or VM101 | 0 | `/dev/shm:9` `~/venvs/torch/bin/python:13` `/tmp/agent_halt:48` `/dev/shm.:176` `/tmp/gate_state_x:177` +6 | HALT: private flag under `mkdtemp(dir=BASE_TMP)` (`:48-49`); `:401` compares the constant only. `BASE_TMP` = `$U3_TEST_TMP` or `/var/tmp` (`:41`); HOME: names a home path (13) |
| 98 | A | `tests/test_walk_forward_gate_attack_apply.py` | pytest † | Kamrui or VM101 | 1 | `~/venvs/torch/bin/python:7` `/tmp/x:647` | HALT: private flag under `BASE_TMP` (`:47`); `BASE_TMP` = `$U3_TEST_TMP` or `/var/tmp` (`:41`); HOME: names a home path (7) |
| 99 | A | `tests/test_walk_forward_gate_attack_failopen.py` | pytest † | Kamrui or VM101 | 0 | `/tmp/agent_halt:235` | HALT: `:235` reads the real `/tmp/agent_halt` and SKIPS if present (read only); `:86` passes `agent_halt=""` |
| 100 | A | `tests/test_walk_forward_gate_attack_res.py` | pytest † | Kamrui or VM101 | 1 | none |  |
| 101 | A | `tests/test_walk_forward_gate_blind.py` | pytest | Kamrui or VM101 | 1 | `~/.cache/tfm_wf_gate_blind:22` `/dev/shm:23` `Path.home():52` `/tmp/tfm_wf_gate_blind_state:641` `/dev/shm/tfm_wf_gate_blind_state:641` +1 | HALT: `AGENT_HALT_PATH` set to `<root>/agent_halt` (`:1964`); HOME: names a home path (22,52) |
| 102 | A+B | `tests/test_walk_forward_gate_core.py` | pytest | Kamrui or VM101 | 0 | `/tmp/gate_STOP:64` |  |
| 103 | A | `tests/test_walk_forward_gate_e2e.py` | pytest † | Kamrui or VM101 | 1 | none |  |
| 104 | A | `tests/test_walk_forward_gate_loop_hook.py` | pytest | Kamrui or VM101 | 0 | none | HALT: private flag under `BASE_TMP` (`:58`); leaves `/var/tmp/s38u3_wl_*` folders (l056a cleaned seven): set `U3_TEST_TMP` under NEW |
| 105 | A | `tests/test_walk_forward_gate_s99f3.py` | pytest † | Kamrui or VM101 | 0 | none |  |
| 106 | A | `tests/test_watcher_applied_record.py` | pytest | Kamrui or VM101 | 1 | none | HALT: `halt_file` under its root (`:106`) |
| 107 | A | `tests/test_watcher_b109_loopback.py` | pytest | Kamrui or VM101 | 0 | none | HALT: WATCHER is built with `halt_file=<tmp>/halt` (`:97-98`); the halt lines are mutant text. CHANGED by the package |
| 108 | A | `tests/test_watcher_b143_b144.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 109 | A | `tests/test_watcher_b143_b144_proposal.py` | pytest | Kamrui or VM101 | 0 | none |  |
| 110 | A+B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | Kamrui or VM101 | 0 | none | HALT: `halt_file` under `tmp_path` (`:54`, `:110`, `:278`) |
| 111 | A | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | pytest | Kamrui or VM101 | 0 | none | HALT: `halt_file` under `tmp_path`, written there by an escalation (`:217`, `:423`) |
| 112 | A | `tests/test_watcher_followup_repairs.py` | script | Kamrui or VM101 | 3 | `/tmp/agent_halt:20` `/tmp/agent_halt:53` `/tmp/agent_halt:535` `/tmp/agent_halt:550` | HALT: real `/tmp/agent_halt` observed only, never created (`:20`, `:53`); fixture `TMP_HALT` (`:166`); its HYG gate compares the real flag before and after (`:535`, `:550`): a live halt standing on the machine is read, not changed |
| 113 | A | `tests/test_watcher_halt_persistence.py` | pytest † | Kamrui or VM101 | 0 | `/tmp/agent_halt:598` `/dev/shm:736` | **HALT: writes, reads and deletes halt flags, all private.** Its `paths` fixture (`:15-28`) points the setting at `tmp_path/state/halt`, `LEGACY_HALT_PATH` at `tmp_path/volatile/halt` and stubs the alert; every child process gets the same remap in its first line (`:38`, `:103`, `:198`, `:332`, `:490`, `:568`). `:598` sets `AGENT_HALT_PATH` to the real `/tmp/agent_halt` but with the setting empty, so the lookup stops at the path check and the file is not read. NEW, added by the package |
| 114 | A | `tests/test_watcher_llm_integration.py` | pytest | Kamrui or VM101 | 0 | none | HALT: `WatcherConfig()` default path (`:259`), not traced |
| 115 | A | `tests/test_watcher_loop_lane_a.py` | script | Kamrui or VM101 | 1 | `/tmp/cluster_progress.json:171` `/tmp/cluster_progress_loop.json:171` `/tmp/cluster_progress.json:1256` `/tmp/cluster_progress.json:1303` `/tmp/cluster_progress.json:1334` +2 | HALT: its stub uses `<root>/HALT` (`:433`); `WatcherConfig()` at `:1303`, `:1321` keeps the default path for a progress-file check (read of the field only); HOME: names a home path (1451,1666) |
| 116 | A+B | `tests/test_watcher_retries_zero_r18.py` | pytest | Kamrui or VM101 | 0 | none | HALT: `halt_file` under `tmp_path` (`:117`, `:160`) |
| 117 | A | `tests/test_watcher_safety_repairs.py` | script | Kamrui or VM101 | 3 | `/tmp/agent_halt:17` `/tmp/agent_halt:50` `/tmp/agent_halt:643` `/tmp/agent_halt:664` | HALT: same as the follow-up file: real flag observed only (`:17`, `:50`), fixture `TMP_HALT` (`:161`), before/after check (`:643`, `:664`) |
| 118 | A | `tests/test_why_report_auto.py` | script | Kamrui or VM101 | 6 | none | HALT: `halt_file` under its root (`:1153`, `:1360`); its driver removes `TFM_WATCHER_HALT_PATH` and `TFM_WATCHER_HALT_LEGACY` from its own environment (`:1130-1131`). Sends no real message (row B108, gate `W2.no_real_sender`). CHANGED by lw45: the builder's run gave exit 1, 20 of 24, 17 of 21 faults killed, `W2.installed_hook` green; three model-runner checks and `W2.owner_patch` red before and after (`optuna` missing in its children). Not run by l056a |
| 119 | A+B | `tests/test_why_report_flags.py` | pytest | Kamrui or VM101 | 7 | `/tmp/agent_halt:1075` `/tmp/agent_halt:1209` | HALT: names `/tmp/agent_halt` only inside source text it compares (`B97_HUNKS`, `:1075`, `:1209`); no file is touched. CHANGED by the package |
| 120 | A (item 25) | `tests/test_watcher_trigger_approval.py` | pytest † | Kamrui or VM101 | 0 | none | NEW with item 25, not on `ebb6f68`; imports `agents.watcher_dispatch` and `agents.watcher_loop` (`:10`, `:24`). HALT: `halt_file="custom.halt"` in a stand-in config (`:29`); not read further. Added by s799a |
| 121 | A (item 7) | `tests/test_u5_grading_output.py` | pytest † | Kamrui or VM101 | 0 | none | NEW with item 7, not on `ebb6f68`; imports `chapter_13_orchestrator` (`:235`, `:349`, `:360`). Names no halt path. Added by s799a |

## Files that are not run

- Helpers, fixtures, mutant runners and Run 4 capture or pre-launch scripts found by search A, not test files (B119's list leaves the same ones out): `tests/fixtures/l5_fresh_process_probe.py`, `tests/fixtures/loop_replay/loop_harness.py`, `tests/fixtures/loop_replay/observer/sitecustomize.py`, `tests/fixtures/run4_launch.sh` (its `:466` passes `--clear-halt --run-pipeline`; it is a copy of a Run 4 launcher, never run), `tests/fixtures/run4_pin_harness.py`, `tests/fixtures/run4_search_fixture.py`, `tests/fixtures/wf_gate/blind/selfcheck/ref_io.py` (its `stop_present` reads the real `/tmp/agent_halt`, `:203`; loaded by the blind self-check only), `tests/fixtures/wf_gate/blind/selfcheck/selfcheck_plugin.py`, `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_apply.py`, `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_io.py` (names `/tmp/agent_halt` as a constant, `:22`), `tests/fixtures/wf_gate/u2/harness.py`, `tests/fixtures/wf_gate/u2/unit_isolation.py`, `tests/fixtures/wf_gate/u4/u4_fixtures.py`, `tests/attack_s418a/s418a_writes.py`, `tests/b123_d4_lock_probe.py`, `tests/capture_run4_clean_control.py`, `tests/capture_run4_search_control.py`, `tests/mutate_e2e_grader.py`, `tests/run4_prelaunch_provenance_check.py`, `tests/s109b_watcher_fixes_mutants.py`, `tests/s109h_dispatch_nollm_notify_mutants.py`, `tests/why_flags_mutants.py`.
- The attacks' probes (`box.py`, `r3_when.py`, `q3_full.sh` and the rest) and l039a's: not in the repository.
- The hand-run scripts whose clear lines `tests/test_watcher_halt_persistence.py` executes one line at a time (`sweep_test.sh`, `sweep_run1.sh`, `sweep_preprod.sh`, `s145r1_smoke_tests.sh`): never run whole.
- `gate12_launch.sh` itself: never run. Only its stop-check block, cut out up to `STAMP=`, runs inside `test_gate12_barrier_refuses_before_stub_launch` with private paths.
- GPU scripts and `land_defaults`: Step 5 and the landing path do not change.

## Known reds, to compare with BASE

- From B119's records (bases before `d563a51`): `test_watcher_agent.py` (2), `tests/attack_s299a/test_s299a_attacks.py` (7), `tests/test_registry_ll_register.py::test_ll_argv_behaviour`, `tests/test_grading_link.py` G61, the `test_s172_*` script reds, `tests/test_gate12_gpu_gate.py` off its host, `tests/test_step23_auto_proof.py` off VM101, `tests/test_s172_phase4_coordinator.py` Gate 22 while files sit uncommitted. B119's own `tests/test_b35_step2_pin_default.py` note was a new red in that set; compare with BASE here.
- From l056a: `tests/test_loop_wiring.py` (5, host name) and `tests/test_gate12_cleantree_admission.py` (11 cases need `/home/michael/gate12_attempt3_20260810_200824`) red on both trees off VM101.
- `scripts/todo_landing_check.py` and `tests/test_todo_landing_check.py` always run in NEW; they read the to-do and git history.
- **Changed by the package, compare with the package's own numbers, not with BASE:** `tests/test_watcher_halt_persistence.py` (new: 59 passed for the builder and for l056a), `tests/test_why_report_flags.py` (`-k argv_builders_unchanged`: 1 passed before B119; not run since), `tests/test_watcher_b109_loopback.py` (219 green for l056a), `tests/test_gate12_cleantree_admission.py` (W-ADMISSION-FIRST green for l056a).
- **Changed by lw45, compare with the builder's numbers, not with BASE** (added by s799a; `READY_lw45.md`, "Whole-file runs", on `4128f4f` with items 25 and 45, not item 7): `tests/test_stage4_miner_launch.py` exit 0, 25 of 25 (BASE runs the old file against the launcher before item 45, so its numbers do not compare; the new file on item 25 alone gave the builder 12 of 25); `tests/test_why_report_auto.py` exit 1, 20 of 24, 17 of 21 faults killed, `W2.installed_hook` green, the three model-runner checks and `W2.owner_patch` red as before (`optuna`). A red there outside those four, or `W2.installed_hook` red, is new.
- `tests/test_gemini_relay.py` is on the list by rule D. In this session a read of its first lines was refused by the permission check and not retried; only the uniform grep above covered it. Whether it runs in a proof session is for the finisher.

Nothing here measures hit rate.
