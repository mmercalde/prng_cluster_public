# B196 landing: targeted proof list on `a2341e6` (s814a)

Base: `a2341e6004914333243b09fef00fc235d71d78e9`, then `package_b196_land.diff`, `todo_edit.diff`,
`chapter6_edit.diff` and `exchange/gemini_ledger_b196.diff` (the landing tree of `HAND_LANDING_b196.md`, step 3).

**80 files on the list: 78 to run (79 jobs; `test_ch14_diag_land_defaults.py` is two), 2 not run.** 71 files for the
Kamrui (72 jobs), 7 for VM101. NEW only, one form per file, one test process at a time per memory scope. **Nothing here
was run by s814a**: it runs no test and no program of the repository. Two more files name a changed path and need a GPU
(below). For the lead, before anything runs.

## How the list was made

Rule: `CLAUDE.md:425-428`, proof routine item 1: "every test file that imports or names a changed path, and every test
file the package adds or changes, plus `docs/PROOF_CORE_LIST.md`".

Search, on a `git archive a2341e6` tree with the package applied, over every `.py` and `.sh` file outside `docs/`,
`logs/` and `data/`:

```
/bin/grep -rlE --include=*.py --include=*.sh 'meta_prediction_optimizer_anti_overfit|reinforcement\.json|TODO_CONSOLIDATED|test_b136_step5_all_families_failed|test_b35_step2_pin_default|test_step5_old_vmap_guard|test_b196_compare_test_holdout|CHAPTER_6_ANTI_OVERFIT_TRAINING|GEMINI_LEDGER|to_gemini|from_gemini' .
```

123 files; 74 of them are under `tests/` or named `test_*`. Names in the table: `MPO` the Step 5 script, `MAN`
`agent_manifests/reinforcement.json`, `TODO` the to-do, `~b136` `~b35` `~vmap` `~b196` the package's test files, `GL`
`GEMINI_LEDGER`, `GX` the `to_gemini`/`from_gemini` folders, `core` `docs/PROOF_CORE_LIST.md`. `CH6` (Chapter 6) is
named by no test file. The search reads text: a test that reads every manifest by a folder pattern, with no name, is not
caught.

- Five helper modules under `tests/` name `MPO` and are not test files; the test files that import them are on the list:
  `bench_switch_mutants.py` (`test_benching_switch`, `test_why_report_auto`), `ch14_wave1_mutants.py` and
  `ch14_wave2_mutants.py` (`test_ch14_diag_wave1`, `test_ch14_diag_wave2`), `s115_step5_tree.py` (`test_s115_*`),
  `fixtures/loop_replay/loop_harness.py` (`test_loop_wiring`, `test_loop_entry_replay`, added by import).
- `scripts/proof_select.py` names `TODO`; it is a selector, not a test (its tests, `test_proof_select*`, are on the list).
  s814a did not run it.
- **Form** comes from B119's list (`docs/drafts/b119_landing_set_20261223/PROOF_LIST_B119.md`, made with
  `pytest --collect-only`): `py` = pytest, `sc` = script. For the two files B119's list does not have,
  `test_b196_compare_test_holdout.py` and `test_item41_watcher_step2_argv.py`, `py` by reading (11 and 6 `def test_`,
  no `__main__`) and by their records (pytest runs in READY_ld196 and item 41's proof). `?` = not read (the file is
  not run).
- **Where** and **Seconds** come from B119's list (Kamrui, 12-22 and 12-23, under load: upper bounds). VM101 for the
  seven files B119's proof ran there (`docs/drafts/b119_landing_set_20261223/PROOF_RECORD.md:5-8`).
- **Fixed paths (grep)**: `/bin/grep -nE` in each file for `/home/michael` (HM), `~/` (TILDE), `expanduser|Path.home()`
  (HOME), `daily3` (DS), `/dev/shm` (SHM), `192.168.` (IP); first three line numbers. A hit is text, not a finding:
  most are stubs or a test's own scratch.
- **Peak**: the scope peak in `docs/drafts/b119_landing_set_20261223/test_results.txt` (Kamrui, 4 GB scope, no swap),
  or READY_ld196 for the new file. No record read gives a peak for the other files. The largest single process l106a
  saw was 0.62 GB.
- **Last result**: the newest record s814a read. "Green in B119's proof" means the file ran in B119's proof on
  `a682fa7` + B35 + B119 (Kamrui, ended 2026-12-24 8:58 AM) and is not among the 21 reds it names. **No result is on
  `a2341e6`.**

## Step 5 changed: `land_defaults`

`CLAUDE.md:425-428`, word for word: "every test file that imports or names a changed path, and every test file the
package adds or changes, plus `docs/PROOF_CORE_LIST.md`, run in NEW only, using every core. Each test file runs in one
form; a file keeps its script form whenever its pytest form collects nothing. land_defaults runs only when Step 5 or the
landing path changes."

This package changes Step 5 (`meta_prediction_optimizer_anti_overfit.py`), so `tests/test_ch14_diag_land_defaults.py`
runs, script form, both parts: `--out <NEW>/data/proof_b196/ld_single --part single` and
`--out <NEW>/data/proof_b196/ld_compare --part compare` (`tests/test_ch14_diag_land_defaults.py:1522`, `--part`
`single` or `compare`; `--out` must be a new folder under `<worktree>/data/`, `:16-17`). Gemini R1 (Q6, finding 6) said
the same.

**Who has run it on this package: nobody.** READY_ld196, ATTACK_l106a and READY_lc196 hold no run of it; ATTACK_l075a
names it once, in its table of files with home or main-checkout paths (`:130`, its `:420`), not as a run. Its last run in a record read is B119's proof (lane S, Kamrui, on `a682fa7` + B35 + B119),
where it is not among the named reds; B119's list gives 547 s for the single part and 354 s for the compare part.
**Still owed:** both parts, in NEW, on the landing tree, alone on the Kamrui (lane S of B119's list: it uses every core).

## Not run, with the reason

| File | On the list by the search? | Reason |
|---|---|---|
| `tests/test_ll_feature_settings.py` | yes (`MPO`) | Its docstring (`:11-13`) reads the run H dataset by path (`--runh-dataset`, checked against a fixture's sha256); this job may read no dataset. In B119's proof it ran with one gate of 51 (`LL2.leak.runH_window_inside_train`) red on the Kamrui in both trees because the data file is not there, and 51/51 on VM101 (B150 record, as B119's list cites). If the lead runs it, VM101 with the dataset path, by the lead. |
| `tests/test_gemini_relay.py` | yes (`GL`, `GX`) | It tests the Gemini relay program, which no agent runs without the owner's yes (`CLAUDE.md`, "Gemini reviews"); commands that name the relay are refused in this session. It names the ledger and the exchange folders this landing adds to, not a changed code path. |
| `tests/test_dataset_release.py` | **no** (names no changed path) | Its subject is the dataset release and pointer identity (`:1-7`), which this job may not read; not needed by the rule. |
| `tests/test_preflight_cleanup_r1_fixes.py` | **no** (names no changed path) | A fake `ssh` runs the remote command through a real local shell (`:5-6`); a prior session record says this deletes the local `~/.cache/hip_*` and `/tmp/rocm_*`. In B119's proof it was red in both trees ("names VM101 as the host"). Not needed by the rule. |

## Names a changed path, needs a GPU (for the lead)

| File | Names | Note |
|---|---|---|
| `test_s95_gpu_detection.py` (repository top) | `MPO` (a docstring: "Exact copy of the detection function from meta_prediction_optimizer_anti_overfit.py") | "Run this on Zeus to verify dual-GPU detection" (`:3-4`); its copy is its own, not an import. Not on B119's list. |
| `test_subprocess_isolation_gpu.py` (repository top) | `MPO` | GPU words 96 times; no `def test_`. Not on B119's list. |

The proof is CPU only; s814a starts no GPU job. Whether these two run is the lead's call.

## Known reds on main that matter here

- `tests/test_registry_ll_register.py::test_ll_argv_behaviour`, text in `scripts/proof_main_reds.json:5-19`. It reads
  the manifest from `HEAD`, so before the commit it shows main's manifest; it stays red after the landing by l075a's
  reading (D2).
- `tests/test_benching_switch.py::test_snapshot_detects_a_write` (`scripts/proof_main_reds.json`): "git status failed
  in <pytest-tmp>/test_snapshot_detects_a_write0/fake_repo (rc=128)".
- `tests/test_item4c_history_binding.py`: `G0.step5_off_identical`, `G2.compare_children_get_step3_binding` red on
  main. **Compare by gate name**: G2 reads the compare children's commands, which change with a share other than 0.2.
- `tests/test_s172_phase4_coordinator.py` Gate 22 is red while files are uncommitted: run it on the landed commit.
- `scripts/todo_landing_check.py` after this set: NOTE lines for "this commit" (top line, rows B119, B196) are expected;
  it must end in pass.

## The list

| # | File | Form | Where | Names | Fixed paths (grep) | Seconds (B119 list) | Peak | Last result | Known red on main / note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `scripts/todo_landing_check.py` | sc | Kamrui | core | none | <3 | - | green in B119's proof (not among its named reds) | after this set: expect NOTE lines for "this commit" in rows B119 and B196 and the top line; must end in pass |
| 2 | `tests/attack_s331a/test_attack_s331a_b136.py` | py | Kamrui | MPO | none | <3 | - | 33 passed, 2 skipped (READY_ld196) | - |
| 3 | `tests/test_b106_finalizer_alias_guard.py` | py | Kamrui | core | none | <3 | - | green in B119's proof (not among its named reds) | - |
| 4 | `tests/test_b107_trial_end_flush.py` | py | Kamrui | core | DS:75,76,360 | 23 | - | green in B119's proof (not among its named reds) | - |
| 5 | `tests/test_b119_compare_k_folds.py` | py | Kamrui | MPO | none | <3 | 113 MB | 7 passed (READY_ld196; l106a) | - |
| 6 | `tests/test_b136_step5_all_families_failed.py` | py | Kamrui | MPO,MAN,TODO | none | 190 | - | 210 passed (l106a, main and package); READY_ld196: 8 failed in its clone, same before and after | package edits it; READY_ld196 deselected six C cases in its clone, l106a ran all 210 |
| 7 | `tests/test_b149_attack_s472a.py` | py | Kamrui | MPO | none | 5 | - | 20 passed, 2 xfailed (l106a, both trees); READY_ld196: 1 failed, same before and after | - |
| 8 | `tests/test_b149_long_int_guard.py` | py | Kamrui | MPO | none | 44 | - | green in B119's proof (not among its named reds) | - |
| 9 | `tests/test_b150_attack_s518a.py` | py | Kamrui | MPO | TILDE:11 | 56 | - | green in B119's proof (not among its named reds) | - |
| 10 | `tests/test_b150_fill_module_pin.py` | py | Kamrui | MPO | none | <3 | - | green in B119's proof (not among its named reds) | - |
| 11 | `tests/test_b150_fix_s512a.py` | py | Kamrui | MPO | none | 73 | - | green in B119's proof (not among its named reds) | - |
| 12 | `tests/test_b150_nn_nan_fill.py` | py | Kamrui | MPO | none | 85 | - | green in B119's proof (not among its named reds) | - |
| 13 | `tests/test_b150_r2c_s481a.py` | py | Kamrui | MPO | none | 43 | - | green in B119's proof (not among its named reds) | - |
| 14 | `tests/test_b150_r3_attack_s496a.py` | py | Kamrui | MPO,~b136 | none | 11 | - | green in B119's proof (not among its named reds) | - |
| 15 | `tests/test_b150_r3b_s499a.py` | py | Kamrui | MPO,~b136 | none | 5 | - | green in B119's proof (not among its named reds) | - |
| 16 | `tests/test_b150_trainer_fill_fixed_numbers.py` | py | Kamrui | MPO | none | 3 | - | green in B119's proof (not among its named reds) | - |
| 17 | `tests/test_b196_compare_test_holdout.py` | py | Kamrui | MPO | none | - | 694 MB (710,648 KiB, READY_ld196) | 26 passed (READY_ld196; l106a) | - |
| 18 | `tests/test_b35_step2_pin_default.py` | py | Kamrui | MAN,~b35 | none | <3 | 76 MB | 87 passed (READY_ld196; l106a, package) | - |
| 19 | `tests/test_b39_s149_no_alias_write.py` | py | Kamrui | core | none | <3 | - | green in B119's proof (not among its named reds) | - |
| 20 | `tests/test_b94_compare_failure_paths.py` | py | Kamrui | MPO | none | <3 | - | green in B119's proof (not among its named reds) | - |
| 21 | `tests/test_b94_held_sidecar.py` | py | Kamrui | MAN | none | 8 | - | green in B119's proof (not among its named reds) | - |
| 22 | `tests/test_b94_pair_restore.py` | py | Kamrui | MPO | none | <3 | - | green in B119's proof (not among its named reds) | - |
| 23 | `tests/test_benching_switch.py` | py | Kamrui | MPO, core | none | 17 | - | green in B119's proof (not among its named reds) | red on main: `test_snapshot_detects_a_write`, "git status failed in <pytest-tmp>/.../fake_repo (rc=128): fatal: not a git repository" (`scripts/proof_main_reds.json`) |
| 24 | `tests/test_ch14_diag_land_defaults.py` | sc | Kamrui | MPO | TILDE:747 HOME:157,420,446 | 547 | - | ran in B119's proof (lane S, Kamrui), not named red; **not run by anyone with this package** | two jobs: `--part single` and `--part compare` (B119 list args) |
| 25 | `tests/test_ch14_diag_wave1.py` | py | Kamrui | MPO | none | 28 | - | green in B119's proof (not among its named reds) | - |
| 26 | `tests/test_ch14_diag_wave2.py` | py | Kamrui | MPO | none | 6 | - | green in B119's proof (not among its named reds) | - |
| 27 | `tests/test_e2e_vote_harness.py` | sc | Kamrui | MPO | TILDE:25 HOME:1098 | 138 | - | green in B119's proof (not among its named reds) | - |
| 28 | `tests/test_flag_model_binding.py` | py | Kamrui | MPO,MAN | DS:1234 | 44 | 460 MB | green in B119's proof (not among its named reds) | - |
| 29 | `tests/test_gemini_relay.py` | ? | Kamrui | GL,GX | none | - | - | NOT RUN (see below) | - |
| 30 | `tests/test_grading_code_gates.py` | sc | Kamrui | MPO | DS:116,524,545 SHM:619 | 21 | - | green in B119's proof (not among its named reds) | - |
| 31 | `tests/test_grading_link.py` | py | VM101 | MPO | DS:24,286,287 SHM:1137 | 168 | - | green in B119's proof (not among its named reds) | red on main: G61, same message (B119 PROOF_RECORD) |
| 32 | `tests/test_hash_policy_b1_b6.py` | py | Kamrui | MPO | DS:616 | 191 | - | green in B119's proof (not among its named reds) | red on main: ENC (B119 list; same text in B119's BASE); last in its lane, leaves FIFO files under `logs/` |
| 33 | `tests/test_item41_watcher_step2_argv.py` | py | Kamrui | MPO,MAN | none | - | - | 14 passed on 8b4c015 with items 17, 19, 41 (item 41 PROOF_RECORD); not run with this package | - |
| 34 | `tests/test_item4_step2_reach.py` | sc | VM101 | MPO | SHM:52,54,55 | <3 | - | green in B119's proof (not among its named reds) | red on main: `G1.step5_off_log_identical` (79 of 80, B119 PROOF_RECORD); needs `~/skipsw_run_thr3030` |
| 35 | `tests/test_item4b_input_binding.py` | sc | Kamrui | MPO | SHM:6,47,80 | 238 | - | green in B119's proof (not among its named reds) | 34/34 only in a clone with no `.py` under `data/`: first in its lane (B119 list) |
| 36 | `tests/test_item4c_history_binding.py` | sc | Kamrui | MPO | SHM:10,59,97 | 854 | - | green in B119's proof (not among its named reds) | red on main: `G0.step5_off_identical`, `G2.compare_children_get_step3_binding` (B119 PROOF_RECORD); **compare by gate name: G2 reads compare children, whose command this package changes** |
| 37 | `tests/test_ll6_inference_bundle.py` | sc | VM101 | MPO | HOME:99 | 145 | - | green in B119's proof (not among its named reds) | - |
| 38 | `tests/test_ll8_attribution_cycle.py` | sc | Kamrui | MPO | HOME:146 | 90 | - | green in B119's proof (not among its named reds) | - |
| 39 | `tests/test_ll_feature_settings.py` | sc | Kamrui | MPO | TILDE:575 HOME:47,658,660 DS:47 | 41 | - | NOT RUN (see below) | - |
| 40 | `tests/test_loop_entry_replay.py` | py | VM101 | imports `loop_harness` (names MPO) | DS:547,569,612 | <3 | - | green in B119's proof (not among its named reds) | red on main: E09, E28 (B119 PROOF_RECORD) |
| 41 | `tests/test_loop_wiring.py` | py | VM101 | imports `loop_harness` (names MPO) | DS:219,276,329 | <3 | - | 10 passed on VM101 (B119 PROOF_RECORD) | - |
| 42 | `tests/test_proof_select.py` | py | Kamrui | TODO | none | 17 | - | green in B119's proof (not among its named reds) | - |
| 43 | `tests/test_proof_select_measured.py` | py | Kamrui | TODO | none | 4 | - | green in B119's proof (not among its named reds) | - |
| 44 | `tests/test_r16_holdout_window.py` | py | Kamrui | MPO | none | 3 | - | green in B119's proof (not among its named reds) | - |
| 45 | `tests/test_r19_score_carryover.py` | py | Kamrui | MPO, core | none | <3 | 99 MB | green in B119's proof (not among its named reds) | - |
| 46 | `tests/test_r22_catboost_final_fit_settings.py` | py | Kamrui | MPO | none | 81 | - | green in B119's proof (not among its named reds) | - |
| 47 | `tests/test_r22_lightgbm_final_fit_settings.py` | py | Kamrui | MPO | none | 411 | - | green in B119's proof (not among its named reds) | - |
| 48 | `tests/test_r22_nn_final_fit_settings.py` | py | Kamrui | MPO | none | 28 | - | green in B119's proof (not among its named reds) | - |
| 49 | `tests/test_registry_diaglevel.py` | sc | Kamrui | MPO,MAN | none | <3 | 35 MB | green in B119's proof (not among its named reds) | - |
| 50 | `tests/test_registry_ll_register.py` | py | Kamrui | MPO,MAN, core | DS:361 | <3 | 66 MB | green in B119's proof (not among its named reds) | red on main: `test_ll_argv_behaviour`, "[A-LL-ARGV] agent_manifests/reinforcement.json at HEAD differs from the owner command's output plus the W3 (2b03fe8) additions" (`scripts/proof_main_reds.json:5-19`); reads the manifest from HEAD, so it shows main's file, not the package's (l075a D2) |
| 51 | `tests/test_registry_repair.py` | py | Kamrui | core | TILDE:33 HOME:33 | <3 | 39 MB | green in B119's proof (not among its named reds) | - |
| 52 | `tests/test_s115_step5_split_seed.py` | py | Kamrui | MPO | none | 24 | - | green in B119's proof (not among its named reds) | - |
| 53 | `tests/test_s115_study_reuse.py` | py | Kamrui | MPO | none | 127 | - | green in B119's proof (not among its named reds) | - |
| 54 | `tests/test_s172_phase4_coordinator.py` | sc | Kamrui | MAN | HM:492 TILDE:34,35 DS:2039,2047,2051 | 41 | - | green in B119's proof (not among its named reds) | Gate 22 red while any file is uncommitted (B119 PROOF_RECORD); run it on the landed commit |
| 55 | `tests/test_s453a_b119_attack.py` | py | Kamrui | MPO,MAN | none | <3 | 109 MB | 10 passed (READY_ld196) | - |
| 56 | `tests/test_s463a_b119_attack.py` | py | Kamrui | MPO,MAN | none | <3 | 109 MB | 9 passed (READY_ld196) | - |
| 57 | `tests/test_s468a_b119_attack.py` | py | Kamrui | MPO,MAN | none | 6 | 175 MB | 17 passed, 1 xfailed (READY_ld196) | - |
| 58 | `tests/test_s477a_b119_attack.py` | py | Kamrui | MPO,MAN | none | 10 | 172 MB | 25 passed, 3 xfailed (READY_ld196) | - |
| 59 | `tests/test_s484a_b119_attack.py` | py | Kamrui | MPO | none | 12 | 157 MB | 17 passed (READY_ld196) | - |
| 60 | `tests/test_s81b_stale_chunk_off.py` | sc | Kamrui | TODO | SHM:36 | 126 | - | green in B119's proof (not among its named reds) | - |
| 61 | `tests/test_selfplay_nn.py` | py | Kamrui | MPO | DS:1081 | 546 | - | green in B119's proof (not among its named reds) | - |
| 62 | `tests/test_selfplay_trend_record.py` | sc | Kamrui | TODO | none | 6 | - | green in B119's proof (not among its named reds) | - |
| 63 | `tests/test_step23_auto_proof.py` | py | VM101 | core | SHM:24,108,218 | <3 | - | green in B119's proof (not among its named reds) | 21 passed on VM101; red on the Kamrui (host name), B119 list |
| 64 | `tests/test_step2_recheck_inputs_s109f.py` | sc | VM101 | MAN | HM:89 TILDE:63 IP:88 | <3 | - | green in B119's proof (not among its named reds) | needs a VM101 folder (`~/run06r1b_20261205`); red on the Kamrui in B119's BASE and NEW alike, green on VM101 |
| 65 | `tests/test_step3_stale_chunk_repro.py` | sc | Kamrui | TODO | HM:81,227,234 SHM:17,44,47 | 8 | - | green in B119's proof (not among its named reds) | - |
| 66 | `tests/test_step5_old_vmap_guard.py` | py | Kamrui | MPO,~vmap | DS:495 | 104 | 289 MB | 33 passed (l106a, both trees); READY_ld196: 29 failed in its clone, same before and after | - |
| 67 | `tests/test_step6_open_items_h2_s5_a6.py` | py | Kamrui | TODO | none | 89 | - | green in B119's proof (not among its named reds) | - |
| 68 | `tests/test_switch_check.py` | py | Kamrui | core | TILDE:11,34,36 HOME:34,36,45 SHM:13,37,42 | <3 | 48 MB | green in B119's proof (not among its named reds) | - |
| 69 | `tests/test_todo_landing_check.py` | py | Kamrui | TODO | none | 11 | - | green in B119's proof (not among its named reds) | - |
| 70 | `tests/test_walk_forward_gate_apply.py` | py | Kamrui | MPO | TILDE:13 SHM:9,176,177 | 41 | - | green in B119's proof (not among its named reds) | - |
| 71 | `tests/test_walk_forward_gate_core.py` | py | Kamrui | core | none | 31 | 222 MB | green in B119's proof (not among its named reds) | - |
| 72 | `tests/test_watcher_applied_record.py` | py | Kamrui | MPO,MAN | DS:79 | 48 | 151 MB | green in B119's proof (not among its named reds) | - |
| 73 | `tests/test_watcher_b109_loopback.py` | py | Kamrui | MPO,~b136 | none | 332 | - | green in B119's proof (not among its named reds) | - |
| 74 | `tests/test_watcher_dispatch_nollm_notify.py` | py | Kamrui | core | none | <3 | - | green in B119's proof (not among its named reds) | - |
| 75 | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | py | Kamrui | MAN | DS:339 | <3 | 72 MB | green in B119's proof (not among its named reds) | - |
| 76 | `tests/test_watcher_loop_lane_a.py` | sc | Kamrui | MPO,MAN | HM:1451,1666 DS:333,343,385 | 57 | 605 MB | green in B119's proof (not among its named reds) | - |
| 77 | `tests/test_watcher_retries_zero_r18.py` | py | Kamrui | core | none | <3 | - | green in B119's proof (not among its named reds) | - |
| 78 | `tests/test_why_report_auto.py` | sc | Kamrui | MAN | DS:1377 | 49 | 416 MB | green in B119's proof (not among its named reds) | - |
| 79 | `tests/test_why_report_flags.py` | py | Kamrui | core | none | <3 | 73 MB | 32 passed (READY_ld196; l106a) | - |
| 80 | `tests/test_why_report_runner.py` | sc | Kamrui | MPO | none | 146 | - | green in B119's proof (not among its named reds) | - |

Nothing here measures hit rate.
