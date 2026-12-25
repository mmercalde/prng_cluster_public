# M1 item 9 landing: targeted proof list (s803a)

Base: `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`.

**70 lines. Not run here**: s803a runs no test and no program of the repository. The proof is the finisher's. Rule: `CLAUDE.md` proof routine item 1: every test file that imports or names a changed path, every test file the package adds or changes, and `docs/PROOF_CORE_LIST.md`, in NEW only, one form per file (pytest where pytest collects something, else the script form). NEW reds are compared with the BASE cache of `ebb6f68`; a red not in the cache is rerun alone in both trees. `land_defaults`: not run (Step 5 and the landing path do not change).

Changed paths in the one commit: `miner/dataset_authority.py`, `tests/attack_s440a/test_s440a_f2_attack2.py`, `tests/test_f2_r3_lookup.py`, `tests/test_b181_dataset_single_read.py` (new), `docs/TODO_CONSOLIDATED.md`, `docs/exchange/GEMINI_LEDGER.md`, and new documents only (`landing_paths.txt`).

## How the list was made (on a `git archive ebb6f68` tree with the package applied)

- **P**, the package's three test files.
- **D**, every test file that names `dataset_authority`: `/bin/grep -rlE 'dataset_authority' --include='*.py' --include='*.sh' .`, kept to `tests/**/test*.py` and outside `tests/fixtures/` and `tests/phase6/`: 48 files, the three P files among them. The other 11 hits under `tests/` are helpers, probes and fixtures, not test files (`tests/attack_s332a/*`, `tests/attack_s418a/s418a_writes.py`, `tests/b123_d4_*`, `tests/capture_run4_clean_control.py`, `tests/fixtures/run4_routing_*`, `tests/phase6/*`, `tests/run4_prelaunch_provenance_check.py`). No root-level `test_*.py` names it.
- Files that name the three changed test files: `/bin/grep -rlE 'test_s440a_f2_attack2|test_f2_r3_lookup|test_b181' --include='*.py' --include='*.sh' --include='*.json' --include='*.toml' --include='*.ini' --include='*.cfg' .`: none.
- **C**, `docs/PROOF_CORE_LIST.md` (`:15-28`): 14 entries; `tests/test_why_report_flags.py` and `tests/test_registry_ll_register.py` are already in D, and `scripts/todo_landing_check.py` is line 69.
- **T**, because the to-do changes: `/bin/grep -rlE 'TODO_CONSOLIDATED|todo_landing_check' --include='*.py' --include='*.sh' .`, kept to `tests/`: 9 files (the same 9 as item 41's list).
- **L**, because the Gemini ledger changes: `/bin/grep -rlE 'GEMINI_LEDGER' --include='*.py' --include='*.sh' .`: `scripts/gemini_relay.py` and `tests/test_gemini_relay.py` (line 70). Not opened here.
- Form: a file with no `def test_` and a `__main__` block is a script; every other is pytest. Where READY_lx09 found pytest collecting nothing it ran the script form, and those are the same files.
- `git`: lines that name `"git"` or `'git'` (a rough count of git calls). Fixed paths: `/bin/grep -noE "/home/michael[^\"' ]*|~/[A-Za-z_./-]+|/tmp/[A-Za-z_./-]*|/dev/shm[^\"' ]*|/var/tmp[^\"' ]*"`, with their lines. A hit may be text in a comment or a message; it is not read further here.
- Results: **READY** = READY_lx09, SER8, package only, on `ebb6f68`; **l013a** = attack on `b6f5e60`, HEAD / package; **l099a** = last read on `ebb6f68`, HEAD / package. "both" means the same result in both trees. "—" means no item 9 run.
- **§6** marks the 22 files of l099a section 6: not shown green by any run of this item.

## Machines (`CLAUDE.md` section 3a)

- "any" = VM101; the Kamrui (`MemoryMax=4G`, `MemorySwapMax=0`, at most six jobs, 8 GB available at start); or SER8 (a fresh clone under `~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs, never two training suites together). Peaks were not measured for most files; l099a's highest for its seven files was 94 MB.
- CuPy is missing on SER8 (READY_lx09), so the five CuPy files run on VM101. `tests/test_discovery_boundary.py` peaked at 3,783 MB in l013a and does not fit the Kamrui cap.
- No line needs a GPU. Run with `CUDA_VISIBLE_DEVICES=` (the builder also hid HIP and ROCr devices).

| # | Group | File | Form | Machine | git | Fixed paths found | READY | l013a | l099a | §6 | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | P | `tests/test_b181_dataset_single_read.py` | pytest | any | 0 | none | 14 passed | old version: 10 failed / 10 passed | 11 failed, 3 passed / 14 passed |  | package file |
| 2 | P | `tests/attack_s440a/test_s440a_f2_attack2.py` | pytest | any | 1 | none | 27 passed, 1 xfailed | 26 passed, 2 xfailed / 27 passed, 1 xfailed | 26 passed, 2 xfailed / 27 passed, 1 xfailed |  | package file |
| 3 | P | `tests/test_f2_r3_lookup.py` | pytest | any | 0 | none | 39 passed | 39 passed / 39 passed | 39 passed / 39 passed |  | package file |
| 4 | D | `tests/attack_s433a/test_s433a_f2_attack.py` | pytest | any | 0 | none | 25 passed | 25 / 25 passed | not run |  |  |
| 5 | D | `tests/test_b35_step2_pin_default.py` | pytest | any | 2 | none | not run | not run (after b6f5e60) | 87 passed / 87 passed |  |  |
| 6 | D | `tests/test_b94_held_sidecar.py` | pytest | any | 0 | none | not run | 86 / 86 passed | not run |  |  |
| 7 | D | `tests/test_chapter1_p0_corrections.py` | script | VM101 (CuPy) | 0 | none | script: stopped at missing CuPy | FAIL, both | not run | **yes** |  |
| 8 | D | `tests/test_dataset_histories.py` | pytest | any | 0 | none | 5 failed, 55 passed | 60 / 60 passed | not run |  |  |
| 9 | D | `tests/test_dataset_release.py` | pytest | any | 0 | none | 40 passed | not run (after b6f5e60) | not run |  |  |
| 10 | D | `tests/test_discovery_boundary.py` | script | VM101 (CuPy; peak about 3.8 GB, over the Kamrui 4 GB cap) | 3 | `~/venvs/torch` :4 | script: 13 PASS lines, then missing CuPy | STOPPED-MEMORY at 3 GB, both (peaks 3,783 / 3,421 MB) | not run | **yes** |  |
| 11 | D | `tests/test_f2_pointer_read_once.py` | pytest | any | 0 | none | 14 passed | 14 passed / 14 passed | first run 1 failed, 13 passed / 1 failed, 13 passed (other cases, NIT-1); second run 14 / 14 passed |  | a red of `test_e_real_writer_process_never_mixed` is rerun alone in both trees (NIT-1) |
| 12 | D | `tests/test_f2_r1_beside_pointer.py` | pytest | any | 0 | none | 55 passed | 55 passed / 55 passed | 55 passed / 55 passed |  |  |
| 13 | D | `tests/test_f2_r2_check_error.py` | pytest | any | 0 | none | 1 failed (socket `bind` EPERM, the same on BASE), 54 passed | 55 passed / 55 passed | 55 passed / 55 passed |  | the socket case needs a folder where `bind` is allowed |
| 14 | D | `tests/test_flag_model_binding.py` | pytest | any | 1 | none | 16 failed, 44 passed | 6 failed, 54 passed, both | not run | **yes** |  |
| 15 | D | `tests/test_grading_link.py` | pytest | VM101 (killed at 4 GB in l013a's setting) | 2 | `/dev/shm,` :1137; `/var/tmp).` :1137 | not run | left out by order | not run | **yes** |  |
| 16 | D | `tests/test_hash_policy_b1_b6.py` | pytest | any | 1 | none | 12 failed | time limit; one by one 3 passed, 2 failed, both | not run | **yes** |  |
| 17 | D | `tests/test_loop_entry_replay.py` | pytest | any | 2 | `/tmp/cluster_progress.json` :42,152,166 | 12 failed (scratch on a read-only path) | 12 failed, both | not run | **yes** |  |
| 18 | D | `tests/test_loop_wiring.py` | pytest | any | 6 | none | 10 failed (same) | 6 failed, 4 passed, both | not run | **yes** |  |
| 19 | D | `tests/test_make_run_cut.py` | pytest | any | 0 | none | 2 passed | 2 / 2 passed | not run |  |  |
| 20 | D | `tests/test_practice_streams.py` | pytest | any | 3 | none | not run | 2 failed, 31 passed, both | not run | **yes** |  |
| 21 | D | `tests/test_preflight_cleanup_r1_fixes.py` | script | VM101 (host name) | 1 | `/dev/shm/prng` :179; `/dev/shm/prng/step2` :23; `~/venvs/torch/bin/activate` :40 | script: 21/29, host name mismatch | FAIL, both | not run | **yes** |  |
| 22 | D | `tests/test_pwc_backup_stage3.py` | script | VM101 (CuPy) | 1 | none | script: stale source anchor, missing CuPy | COMPLETE, both | not run |  |  |
| 23 | D | `tests/test_registry_ll_register.py` | pytest | any | 2 | none | 1 failed, 8 passed | 1 failed, 8 passed, both | not run | **yes** | also core list; `test_ll_argv_behaviour` red on main |
| 24 | D | `tests/test_s172_phase4_coordinator.py` | script | any | 1 | `/home/michael/secret` :492; `~/venvs/torch/bin/activate` :35; `~/distributed_prng_analysis` :34 | not run | exit 1, both | not run | **yes** |  |
| 25 | D | `tests/test_s172_phase6_p05_dataset_authority.py` | script | **owner, VM101** (live dataset) | 1 | `~/venvs/torch/bin/activate` :23; `~/distributed_prng_analysis` :22 | excluded (live) | left out (live dataset) | not run | **yes** | nobody runs it plainly: opens the live dataset and alias; the owner's harness |
| 26 | D | `tests/test_s172_resolved_execution_set.py` | script | VM101 (host name) | 0 | `~/venvs/torch/bin/activate` :28 | script: RESULT: FAIL, 13/34, host name mismatch | RESULT: FAIL, both | not run | **yes** |  |
| 27 | D | `tests/test_s172_threshold_propagation.py` | script | any | 2 | none | not run | exit 1, both | not run | **yes** |  |
| 28 | D | `tests/test_seal_damaged_b133.py` | pytest | any | 1 | none | 56 passed | 2 failed, 54 passed, both | not run |  |  |
| 29 | D | `tests/test_seed_domain_cursor_amendment.py` | script | VM101 (CuPy) | 0 | `~/venvs/torch/bin/activate` :35; `/tmp/s` :185,186,187,188; `/tmp/seed_domain_cursor.log` :37; `~/distributed_prng_analysis` :34 | script: stopped at missing CuPy | FAIL, both | not run | **yes** |  |
| 30 | D | `tests/test_stage_release_k3.py` | pytest | any | 1 | none | 13 passed | 13 / 13 passed | not run |  |  |
| 31 | D | `tests/test_stage_release_u3.py` | pytest | any | 0 | none | 41 passed | not run (after b6f5e60) | not run |  |  |
| 32 | D | `tests/test_staged_label_attack_s526a.py` | pytest | any | 0 | none | 17 passed, 3 xfailed | 17 passed, 3 xfailed, both | not run |  |  |
| 33 | D | `tests/test_step0_switches_item6c.py` | script | any | 2 | `~/venvs/torch` :8 | script: 12/16 | FAIL, both | not run | **yes** |  |
| 34 | D | `tests/test_step0_trse_repair.py` | script | **VM101, main tree** (`:51`) | 2 | `/home/michael/distributed_prng_analysis` :51; `/dev/shm),` :2086; `~/tfm_worktrees/_review/step` :4; `/dev/shm` :2088,2090,2093; `~/venvs/torch` :8 | NOT CHECKED (main tree) | left out (live tree) | not run | **yes** | nobody runs it plainly: reads the main tree at `:51` |
| 35 | D | `tests/test_step1_b123_d4_s424a_ofd.py` | pytest | any | 0 | none | not run | 33 / 33 passed | not run |  |  |
| 36 | D | `tests/test_step1_b123_published_trial_config.py` | pytest | VM101 (Optuna) | 0 | none | collection error, no Optuna | time limit, not finished, both | not run | **yes** |  |
| 37 | D | `tests/test_step1_search_record_stage1.py` | script | VM101 (CuPy) | 0 | `~/venvs/torch/bin/activate` :25 | script: stopped at missing CuPy | FAIL, both | not run | **yes** |  |
| 38 | D | `tests/test_step5_old_vmap_guard.py` | pytest | any | 1 | none | 31 failed, 2 passed | 2 failed, 31 passed, both | not run | **yes** |  |
| 39 | D | `tests/test_u1_attack_s476a.py` | pytest | any | 0 | none | 113 passed, 2 xfailed | 113 passed, 2 xfailed, both | not run |  |  |
| 40 | D | `tests/test_u1_attack_s483a.py` | pytest | any | 0 | none | 29 passed | 29 / 29 passed | not run |  |  |
| 41 | D | `tests/test_u1_attack_s489a.py` | pytest | any | 0 | none | 71 passed | 71 / 71 passed | not run |  |  |
| 42 | D | `tests/test_u1_dataset_publication.py` | pytest | any | 0 | none | 52 passed | 52 / 52 passed | not run |  |  |
| 43 | D | `tests/test_u5a_attack_s520a.py` | pytest | any | 1 | none | not run | 18 passed, 3 skipped, both | not run |  |  |
| 44 | D | `tests/test_watcher_applied_record.py` | pytest | any | 1 | none | 45 passed | 2 failed, 29 passed, 13 skipped, both | not run |  |  |
| 45 | D | `tests/test_watcher_b109_loopback.py` | pytest | any | 0 | none | no final count (90 s limit) | 219 / 219 passed | not run |  |  |
| 46 | D | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | pytest | any | 0 | none | 33 passed | 33 / 33 passed | not run |  |  |
| 47 | D | `tests/test_why_report_auto.py` | script | any | 5 | none | script: FAIL 20/24 gates, 17/21 mutants | FAIL 15/24 gates, 13/21 mutants, both | not run | **yes** |  |
| 48 | D | `tests/test_why_report_flags.py` | pytest | any | 7 | none | not run | 1 failed, 27 passed, 4 errors, both | not run | **yes** | also core list |
| 49 | C | `tests/test_switch_check.py` | pytest | any | 10 | `~/tfm_test_fixtures/switch_check` :34; `/var/tmp` :13,37,42; `/dev/shm;` :42; `/var/tmp/sc_fixture_x` :559; `~/distributed_prng_analysis` :36; `/dev/shm` :13,37; `~/tfm_test_fixtures/switch_check/sc_run_` :11; `/dev/shm/sc_fixture_x` :559; `/tmp/sc_fixture_x` :559 | — | — | — |  | core list |
| 50 | C | `tests/test_registry_repair.py` | pytest | any | 1 | `~/distributed_prng_analysis` :33 | — | — | — |  | core list |
| 51 | C | `tests/test_b39_s149_no_alias_write.py` | pytest | any | 1 | none | — | — | — |  | core list |
| 52 | C | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | 0 | none | — | — | — |  | core list |
| 53 | C | `tests/test_b107_trial_end_flush.py` | pytest | any | 0 | none | — | — | — |  | core list |
| 54 | C | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** (host name) | 1 | `/dev/shm),` :553; `/dev/shm,` :108; `/dev/shm` :24,218,567,568 | — | — | — |  | core list; red off VM101 |
| 55 | C | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | 0 | none | — | — | — |  | core list |
| 56 | C | `tests/test_watcher_retries_zero_r18.py` | pytest | any | 0 | none | — | — | — |  | core list |
| 57 | C | `tests/test_benching_switch.py` | pytest | any | 6 | none | — | — | — |  | core list; alone; needs a clone with history |
| 58 | C | `tests/test_r19_score_carryover.py` | pytest | any | 1 | none | — | — | — |  | core list |
| 59 | C | `tests/test_walk_forward_gate_core.py` | pytest | any | 0 | `/tmp/gate_STOP` :64 | — | — | — |  | core list |
| 60 | T | `tests/attack_s387a/test_s387a_attacks.py` | pytest | any | 1 | `/tmp/x/` :61; `/tmp/x` :60; `~/d` :24 | — | — | — |  | names the to-do |
| 61 | T | `tests/test_b136_step5_all_families_failed.py` | pytest | any | 2 | none | — | — | — |  | names the to-do |
| 62 | T | `tests/test_proof_select_measured.py` | pytest | any | 2 | `/tmp/input` :124,236 | — | — | — |  | names the to-do |
| 63 | T | `tests/test_proof_select.py` | pytest | any | 1 | none | — | — | — |  | names the to-do |
| 64 | T | `tests/test_s81b_stale_chunk_off.py` | script | any | 2 | `/dev/shm.` :36 | — | — | — |  | names the to-do; `--out` under the NEW copy's `logs/`; alone |
| 65 | T | `tests/test_selfplay_trend_record.py` | script | any | 1 | none | — | — | — |  | names the to-do |
| 66 | T | `tests/test_step3_stale_chunk_repro.py` | script | any | 2 | `/dev/shm/prng` :589,623; `/dev/shm/prng/step3).` :47; `/home/michael/distributed_prng_analysis` :81; `/dev/shm/prng\n` :96; `/dev/shm.` :17; `/home/michael/distributed_prng_analysis/}` :227,234; `/dev/shm/prng/step3/` :48,82; `/dev/shm/prng,` :44,92 | — | — | — |  | names the to-do; `--out` under the NEW copy's `logs/`; alone |
| 67 | T | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | any | 1 | none | — | — | — |  | names the to-do; alone (LightGBM) |
| 68 | T | `tests/test_todo_landing_check.py` | pytest | any | 2 | none | — | — | — |  | names the to-do; always NEW |
| 69 | C | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | any | — | — | — | — | — |  | core list; always NEW; reads the to-do and git history |
| 70 | L | `tests/test_gemini_relay.py` | not read | — | — | not read | — | — | — |  | **The lead decides.** It names `GEMINI_LEDGER`; the commit adds one ledger line, documents only. Not opened here; item 41's list left the same file open |

## Notes by line

- **Line 1** (`test_b181_dataset_single_read.py`) is new: compare with the package's own result (14 passed: READY and l099a), not with BASE.
- **Line 2** (`test_s440a_f2_attack2.py`) needs commit `f7546c4` in git history (`:60-65`; l013a and l099a gave the tree a read-only pointer to a git folder). Run it in a clone with history.
- **Line 11** (`test_f2_pointer_read_once.py`, NIT-1): `test_e_real_writer_process_never_mixed` can go red by timing alone. l099a saw one red in each tree on the first run (different cases, "never saw the second pointer in 300 tries", no mixed record), then 6 of 6 green repeats each. A red there is rerun alone in both trees.
- **Line 13** (`test_f2_r2_check_error.py`): the socket case failed at `bind` with EPERM on SER8 in both trees, and passed in l099a's setting.
- **Lines 17, 18** (`test_loop_entry_replay.py`, `test_loop_wiring.py`): on SER8 they made scratch at a read-only default path (`tests/fixtures/loop_replay/loop_harness.py:34`), so those reds say nothing about the reader. They need a writable scratch.
- **Lines 24, 27** (`test_s172_phase4_coordinator.py`, `test_s172_threshold_propagation.py`): they read `git status` / `git diff` (Gemini Q6 point 1), so the package must be committed in the NEW clone before they run.
- **Line 45** (`test_watcher_b109_loopback.py`): 219 passed in l013a; SER8's 90 s limit cut it short. No short limit.
- **Line 47** (`test_why_report_auto.py`): `--out` under the copy's `data/` (READY_lx09: a scratch path is refused at `:1562`).
- **Line 64, 66** (`test_s81b_stale_chunk_off.py`, `test_step3_stale_chunk_repro.py`): `--out` under the NEW copy's `logs/`; alone.

## Files that nobody runs plainly, and why

- **`tests/test_s172_phase6_p05_dataset_authority.py`** (line 25): it opens the live pointer and alias (`:22-27`, `:695-705` as Gemini cites them). Agents may not read the dataset. It is the owner's harness, on VM101, optionally `--fleet` with the rigs on (Gemini Q6 point 4). Its result goes in the landing record.
- **`tests/test_step0_trse_repair.py`** (line 34): it reads the main tree at `/home/michael/distributed_prng_analysis` (`:51`). On VM101 only, against main; not run by READY, l013a or l099a.
- **`tests/test_gemini_relay.py`** (line 70): the relay's own test; the lead decides.

## Known reds, to compare with BASE

- Red in both trees in l013a's runs (line 36: not finished in either), so they say nothing about this package: lines 14, 16, 17, 18, 20, 21, 23, 24, 26, 27, 28, 29, 33, 36, 37, 38, 44, 47, 48 and line 7; line 10 was stopped for memory in both.
- From earlier records on main: `test_registry_ll_register.py::test_ll_argv_behaviour` (line 23); `test_step23_auto_proof.py` red off VM101 (line 54).
- READY_lx09's SER8 counts differ from l013a's on several of those (for example line 14: 16 failed there, 6 failed in l013a); the machines and bases differ and READY_lx09 ran the package tree only, so the cause is not known here. BASE on the same machine is the comparison.
- l099a section 6 says plainly: these 22 are "not shown green by READY's SER8 runs, by l013a's runs on this machine … or here". The landing proof is the first chance to show them.

Nothing here measures hit rate.
