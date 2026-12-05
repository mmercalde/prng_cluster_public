# PROOF: fresh-copy proof of the Step 2-3 batch V2 + WATCHER V2 + hash policy combined (s60p, 2026-12-02)

## Prior record

**1. Searches run** (this worktree, HEAD `d6b4235`). Scope
`SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md"`,
plus `docs/exchange` searched separately with `-r`:

```
for P in "fresh-copy proof" "standing list" "STEP23_BATCH|step23_endpoints|TFM_STEP23_VERIFIED_NODES" \
         "hash polic|HASH_POLICY|Step1DatasetHashMismatch" "negative_control_has_a_sibling_file" \
         "test_prediction_generator" "seed_domain_cursor_amendment"; do
  /bin/grep -l -i -E -- "$P" $SC; /bin/grep -rl -i -E -- "$P" docs/exchange; done
/bin/grep -rln -E "A-LL-ARGV|test_registry_ll_register|test_ll_argv_behaviour" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange docs/drafts/item6_v1
/bin/grep -rn "M_E43G_JOURNAL" docs
/bin/grep -rln "skip-switch hunk\|G-MINER-SUBTREE" docs ;  /bin/grep -rln test_pwc_backup_stage3 docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange docs/drafts
/bin/grep -rln -i "fresh-copy proof\|standing list" docs scripts tests ;  grep -l -i "standing list" /mnt/scratch/tfm_worktrees/sub/*.prompt.txt
```

Also read: `CLAUDE.md` (in full), `AGENTS.md` lines 100-202, both READY reports named in the task, s47h
`READY_HASH_B1_B6_20261202.md` §ch14 (lines 196-224), the lead's earlier proof runners
`~/tfm_worktrees/_proof/{mk_i6p,i6p_proof_run,i6p_wf_run,i6p_4b_run,i6p_4c_run}.sh` (read only), and the owner ruling
`~/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt` (read only).

**2. Documents that decide, authorise, schedule or record the subject**

| Subject | Where |
|---|---|
| Fresh-copy proof: "The full list runs once, in the lead's fresh-copy proof"; lanes each in their own clone; every core | `CLAUDE.md` "API-credit agents" (`CLAUDE.md:355`, and the two bullets after it) |
| What the "full list" is in practice: the item 6 combined proof i6p (phases A = patched, B = baseline, each lane in its own clone; walk-forward, 4b, 4c in separate clones) | `~/tfm_worktrees/_proof/i6p_proof_run.sh`, `i6p_wf_run.sh`, `i6p_4b_run.sh`, `i6p_4c_run.sh` (outside the repo); recorded as run in `docs/TODO_CONSOLIDATED.md:57` ("Combined fresh-copy proof i6p (A = `883f39d` + v5, B = `883f39d`): walk-forward 108/108 both") |
| Step 2-3 faults first (B16, O-6) | `OWNER_RULING_step23_faults_first_20261201.txt` ("lets fix the two known step 2-3 faults- first."); `docs/TODO_CONSOLIDATED.md:60` |
| Suites owed to this proof | s58h `READY_HASH_POLICY_COMBINED_20261202.md` §3 "Owed to the fresh-copy proof"; s57f `READY_STEP23_BATCH_V2_20261202.md` §8 and "Landing list" |
| ch14 negative control needs one old file under `data/` | s47h `READY_HASH_B1_B6_20261202.md:212-216` |
| Root `test_prediction_generator.py`: 12 failures, pre-existing | `docs/TODO_CONSOLIDATED.md:48` |
| `M_E43G_JOURNAL` survives (equivalent mutant) | `docs/drafts/item6_v1/READY_ITEM6_FIX_B1_N4_N5_20261130.md:60`, `:66` |
| `test_loop_entry_replay.py` E09/E28 `NOT_BUILT` until item 7 | owner 2026-11-30, as the suite states (`tests/test_loop_entry_replay.py:522`) |
| Fresh clones lack the git-ignored `daily3*.json` files, so dataset-authority arms go red | memory note (optuna-storage leak note, 2026-11-14); not found in the searched scope |

**3. Labels for what this report raises**

| Item | Label |
|---|---|
| Apply result (clean, no conflict, no resolution patch) | NEW (measurement) |
| R1 `test_ll6_inference_bundle.py` red from hash item B6 (the appended Step 6 `agent_metadata.inputs` entries are not set aside) | NEW |
| R2 `test_why_report_flags.py::test_argv_builders_unchanged` red from the WATCHER V2 hand-down's 44 added lines | NEW |
| `test_registry_ll_register.py::test_ll_argv_behaviour` red on clean `d6b4235` (green at `883f39d` in i6p) | NEW to the record (pre-existing at `d6b4235`; not caused by these patches) |
| `test_pwc_backup_stage3.py` 9/14 gates, 12/28 mutants, red on clean `d6b4235` (source anchors stale) | NEW to the record (pre-existing; not caused by these patches) |
| Root `test_prediction_generator.py` 12 failures | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:48`) |
| `M_E43G_JOURNAL` survives | ALREADY RECORDED (`READY_ITEM6_FIX_B1_N4_N5_20261130.md:66`) |
| `test_loop_entry_replay.py` 10/12 (E09, E28 `NOT_BUILT`) | ALREADY RECORDED (owner 2026-11-30, item 7) |
| Dataset-authority suites red in a fresh clone without `daily3*.json` | ALREADY RECORDED in memory only; not in a tracked document (NEW to the tracked record) |
| Changes a ruling | none |

**4. Not searched:** the host beyond the reads named here; ser8 archives; the private repository; project files outside
the repository; `docs/drafts/` beyond the folders named above. **CLAUDE.md does not enumerate a "standing list".** I took
the lead's last combined proof runner (i6p) as the standing list, plus every suite added since (`tests/test_todo_landing_check.py`)
and every suite the two READY reports and the task name. If the owner or lead keeps a different list, it was not found.

---

## 0. Scope and rules kept

- Agent s60p (proof), 2026-12-02. Worktree `/mnt/scratch/tfm_worktrees/sub/20261202-141227-s60p_freshproof`, HEAD `d6b4235`.
- No product or test code written. Nothing committed or pushed. No pipeline, no GPU job, no ssh to a rig, no relay.
  Nothing written in `~/distributed_prng_analysis`, any `~/skipsw_run_*`, `/dev/shm/prng` or `~/miner_staging`
  (guards in §5). `distributed_config.json` and `agents/watcher_agent.py` not edited by me.
- These are plumbing results. They say nothing about TFM's hit rate.

## 1. The tree and the apply result

Proof tree: `git clone ~/distributed_prng_analysis /mnt/scratch/s60p_proof/tree`, `git checkout --detach d6b4235`, then
`git apply -v`, in this order (sha256 matched the READY reports):

| # | Patch | sha256 | Result |
|---|---|---|---|
| 1 | `.../s57f_step23fix/docs/drafts/step06_v1/STEP23_BATCH_V2_20261202.patch` | `22523545…4c20` | applied, rc 0. One whitespace warning: patch line 2658, "new blank line at EOF" (in `docs/drafts/step06_v1/READY_STEP23_FIXUP_20261201.md`, a copied doc; the warning s57f reported) |
| 2 | `.../step06_v1/WATCHER_HANDDOWN_V2_20261202.patch` | `17da80f2…3acc` | applied clean, rc 0 (`agents/watcher_agent.py`, +44) |
| 3 | `.../s58h_hashcombine/docs/drafts/hash_policy_v1/HASH_POLICY_COMBINED_20261202.patch` | `3c9dacca…edcf` | applied, rc 0. **No reject, no fuzz.** Two hunks at an offset, both in the overlap files: `tests/test_item4_step2_reach.py` Hunk #1 at 674 (offset 3 lines); `tests/test_item4c_history_binding.py` Hunk #1 at 1722 (offset 264 lines) |

- **Overlap:** the only files both patch sets touch are `tests/test_item4_step2_reach.py` and
  `tests/test_item4c_history_binding.py`. The WATCHER patch overlaps neither. Check: every `+` line of each patch for each of the
  two files is present in the result (`item4_reach`: 4/4 and 3/3; `item4c`: 301/301 and 3/3, 0 missing).
- **No test-only resolution patch was needed**, so none is delivered.
- Result: 24 tracked files changed (+1836 −192) and 11 new files. Every lane clone was rebuilt from the three patches and
  `cmp`-checked against the proof tree, file by file (`lane.sh`: a `SETUP_DIFF` stops the lane; none did).

## 2. How it ran

- **Lanes.** One suite = one `git clone --shared` of the proof tree under `/mnt/scratch/s60p_proof/lanes/<phase>_<suite>`.
  Phase **A** = `d6b4235` + the three patches; phase **B** = clean `d6b4235`. B was run for every suite red on A (the task's rule).
- **Environment.** The user's normal environment plus `~/venvs/torch/bin/activate` (not `env -i`). The runner sets only
  `CUDA_VISIBLE_DEVICES=""` (CPU only) and a per-lane `TMPDIR` on `/mnt/scratch`. No `TFM_*` or `_RAMDISK_*` variable was set
  (checked: none in the environment). Per-suite output variables (`GRADING_SELFTEST_DIR`, `LOOP_TEST_DIR`, `WL_SELFTEST_DIR`,
  `K3_SELFTEST_DIR`, `G_SELFTEST_DIR`, `G_BASE_ROOT`, `BENCH_RUN_LOG`, `PYTHONPATH=.`) are given on each suite's command line,
  as the i6p runner does. `G_BASE_ROOT` = a fresh clone at `2eb65de` (`/mnt/scratch/s60p_proof/base_2eb65de`). SIGINT is reset
  to default before each suite (memory: background launches ignore SIGINT).
- **Order.**
  - **Group 1, the suites that start `scripts_coordinator.py`** (`grep -l scripts_coordinator tests/*.py`): item 4, 4b, 4c, c1,
    step23 build, step23 auto, b17, s57f. **Start 14:16:57, end 14:41:03** (item 4c, the last), driver mark `G1_END 14:41:18`.
    No `scripts_coordinator` process was left after group 1 (`evidence_s60p/coordinator_after_g1_A.txt` is empty).
  - **Group 2** (62 suites, 9 side by side) **14:41:18 to 16:24:09**. Next to it, the **S172 chain** (6 suites, **one at a time**:
    `s172_miner_seed_start`, `s172_p05`, `miner_skip_switch`, `pwc_backup_stage3`, `step1_search_record_stage1`,
    `seed_domain_cursor_amendment`).
- **Deviations, all listed:**
  1. Item 4, 4b and 4c were first launched with `--out` outside `logs/`. Each refused at its argument check in 0 s
     (`--out must lie under <worktree>/logs/`), and no gate ran. I relaunched them at 14:17:28 with `--out logs/s60p_out`, inside the
     group-1 window. The 0-s rows stay in `CHAIN.txt` and `TIMES.txt`, and their logs are in `logs/argerr_run0/`.
  2. `benching_switch`: I gave pytest a `--basetemp` outside any git repository. Its fake repo then cannot find a parent repo
     (`tests/test_benching_switch.py:115`, `git status` rc 128). I reran it once in A and once in B in the standing runner's form
     (`--basetemp` inside the clone). Both: 30 passed.
  3. **Data-file pass (AD/BD).** Five suites stop at Step 1's dataset authority in a fresh clone, because the git-ignored
     `daily3*.json` files and pointer manifest are absent. Those suites are `s172_miner_seed_start`, `s172_p05`, `pwc_backup_stage3`,
     `step1_search_record_stage1` and `seed_domain_cursor_amendment`. So they never reached the code the hash patch changed, which is
     why they were owed. I ran each once more, A (AD) and B (BD), with the main tree's five `daily3*.json` files copied read-only
     into the clone (`lane_d.sh`; sha256 in `evidence_s60p/datafiles_sha256.txt`; `daily3.json` = `513648…68f6`, the published
     version the pointer names).
  4. **One extra run at lower load (AQ).** `s172_miner_seed_start` G-E2E was red in AD and BD, both while the box load was about
     115 (§4, P1). I ran AD once more at load about 19.
  5. The driver was replaced after deviation 1 (`drive.sh` stopped, `drive2.sh` waits for every group-1 `.rc` before group 2).
     `g1.jobs.txt` in the evidence shows the corrected `--out`.
- **Load.** Group 2 drove load to about 136 (22 cores). Two timing results below are discussed with that in mind.

## 3. Results (phase A = the three patches; B only where A was red)

Logs: `/mnt/scratch/s60p_proof/logs/<phase>_<suite>.log`; all sha256 in `evidence_s60p/LOG_SHA256SUMS.txt`. The column
gives the first 16 hex digits.

**Group 1 (coordinator suites)**

| Suite | Result (A) | Wall | Log sha256 |
|---|---|---|---|
| `test_item4_step2_reach.py --out logs/s60p_out` | **80/80 gates** | 282 s | `477b7af08bb85cc7` |
| `test_item4b_input_binding.py --out logs/s60p_out` | **gates 34/34, mutants 30/30** | 399 s | see LOG_SHA256SUMS |
| `test_item4c_history_binding.py --out logs/s60p_out --baseline-rev d1dfa3f` | **gates 68/68, red-on-base 41/41, mutants 61/61** | 1415 s | see LOG_SHA256SUMS |
| `test_step2_launcher_c1.py` | **22/22 cases, 18/18 mutants killed** | 107 s | `8982c0a7f782baa1` |
| `test_step23_runtree_endpoints_build.py` (new) | **73 passed** | 15 s | `830000946aadb28e` |
| `test_step23_auto_proof.py` (new) | **21 passed** | 10 s | `36e0738ecec82c88` |
| `test_step2_b17_results_tree.py` (new) | **16 passed** | 22 s | `fb91fd44e940a562` |
| `test_s57f_step23_fixup.py` (new) | **25 passed** | 11 s | `186180451dfbf526` |

**Group 2 and the S172 chain**

| Suite | Result (A) | Wall | Log sha256 | B (clean `d6b4235`) |
|---|---|---|---|---|
| `test_ch14_diag_land_defaults.py --part single` (old file under `data/` first) | **87/87 gates, mutants 9/9** (BOUNDARY negative control green) | 5739 s | see LOG_SHA256SUMS | — |
| `test_ch14_diag_land_defaults.py --part compare` (same) | **30/30 gates, mutants 2/2** | 6170 s | see LOG_SHA256SUMS | — |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | **108/108 gates** | 4777 s | see LOG_SHA256SUMS | — |
| `test_hash_policy_b1_b6.py --jobs 6` (new) | **gates 11/11, mutants red 38/38** | 820 s | `f096968d38a963e0` | — |
| `test_hash_fields_b7_b9_b10_b11.py --out` (new) | **7/7 gates, 39/39 mutants killed** | 344 s | `9cf2349735e0389d` | — |
| `test_step23_runtree_endpoints_proof.py` (new) | **19 passed** | 8 s | `add6743ef6130238` | — |
| `test_s43r_ramdisk_dispatch_profile.py` (new) | **2 passed** | 2 s | `159f188b87f52a33` | — |
| `test_s50c_c5_c1.py` (new) | **8 passed** | 3 s | `60dac9cd4248cdf9` | — |
| `test_step2_worker_c2.py` | **RESULT: PASS** (10/10, 10/10) | 1 s | `9961e581680304f9` | — |
| `scripts/diagnostics/e2e_step3_selftest.py` | **18/18 gates**, W "no writes outside" PASS | 128 s | see LOG_SHA256SUMS | — |
| `test_grading_link.py` | **62 passed, 0 failed** | 1053 s | see LOG_SHA256SUMS | — |
| `test_grading_link.py --mutants` | **85/85 killed** | 4686 s | `093861a91218d144` | — |
| `test_grading_code_gates.py --out` | **13/13 gates, 13/13 killed** | 49 s | `19530e6ef65dfd58` | — |
| `test_selfplay_nn.py all --parallel 2` | **46/46 gates, 59 mutants killed** | 2002 s | see LOG_SHA256SUMS | — |
| `test_1b_step6_nn_refusal.py` | **8/8 gates, 9/9 killed** | 113 s | `a4aee098918b2e74` | — |
| `test_e2e_vote_harness.py` | **15/15 gates, 17/17 killed** | 227 s | `3f203c08ba3a447b` | — |
| `test_e2e_vote_ll5.py` / `test_e2e_vote_ordering.py` | **3/3, 3/3** / **6/6, 3/3** | 108 / 109 s | `7a0245e8…` / `ca1db57b…` | — |
| `test_flag_model_binding.py` (pytest) | **60 passed** | 87 s | `00e831e1d7943889` | — |
| `test_step5_old_vmap_guard.py` (pytest) | **33 passed** | 216 s | `8d25cb247763e294` | — |
| `test_step0_trse_repair.py` | **44/44** | 755 s | `29723b60a4d2b653` | — |
| `test_step0_switches_item6c.py` | **16/16** | 222 s | `7a164a526bef71bc` | — |
| `test_watcher_safety_repairs.py` | **21/21** | 3 s | `2f71142f02fea208` | — |
| `test_chapter1_p0_corrections.py` | **12/12** | 28 s | `e6b93ad4363c3e4c` | — |
| `test_step1_screen.py` | **PASS, mutants 15/15** | 109 s | `6631afcd509c10c9` | — |
| `test_window_anchor_brief2.py` | **PASS, mutants 12/12** | 134 s | `cc40e132be5fd57f` | — |
| `test_miner_skip_switch.py` (S172 chain) | **32/32 gates, 48/48 killed** | 102 s | `a450c88889e864ea` | — |
| `test_prove_unchanged_outside.py` | **49/49** | 3 s | `dde8f4e57ea9f658` | — |
| `test_todo_landing_check.py` | **22/22 gates** | 17 s | `1950784de9901261` | — |
| **`test_ll6_inference_bundle.py`** | **RED: 13/14 gates, mutants 9/13** | 530 s | `391e84f72993fdda` | **GREEN: 14/14, 13/13** (379 s) → **caused by the patches (R1)** |
| `test_ll8_attribution_cycle.py` | **30/30 gates, 23/23 killed** | 1907 s | `2d466413edecc9ed` | — |
| `test_ll7_signed_attribution.py` | **16/16 gates, 10/10 killed** | 1365 s | `6e640018d3fae0ea` | — |
| `test_ll_feature_settings.py` | **51/51, 15/15** | 225 s | `20d4772238442ee9` | — |
| `test_why_report_auto.py` | **23/23, 21/21** | 666 s | `a9dbea21b3446511` | — |
| `test_why_report_runner.py` | **35/35, 11/11** | 1002 s | see LOG_SHA256SUMS | — |
| **`test_why_report_flags.py`** (pytest) | **RED: 1 failed, 31 passed** | 4 s | `23fcf32345c0bfb1` | **GREEN: 32 passed** → **caused by the patches (R2)** |
| `test_benching_switch.py` (standing form, basetemp in the clone) | **30 passed** (first run red on my basetemp, deviation 2) | 32 s | `63548c328bd7b17f` | 30 passed |
| `why_flags_mutants.py` / `bench_switch_mutants.py` | **25/25** / **21/21** | 36 / 64 s | see LOG_SHA256SUMS | — |
| `test_g2_grade_scope_fix.py` | **23 passed** | 9 s | `8cb96e96b25b1082` | — |
| `test_ch14_diag_wave1.py` / `ch14_wave1_mutants.py` | **37 passed** / **25/25 killed** | 1290 / 483 s | `27f386b9…` / `c45a51b1…` | — |
| `test_ch14_diag_wave2.py` / `ch14_wave2_mutants.py` | **37 passed** / **36/36 killed** | 214 / 97 s | `d94b54e8…` / `13d18c8d…` | — |
| `test_switch_check.py` + `_units` | **20 passed** | 3 s | `e2dfcfe87b49e492` | — |
| **`test_registry_repair.py` + `test_registry_ll_register.py`** | **RED: 1 failed, 13 passed** | 7 s | `974daa4f1b81eb84` | **RED, same failure** → pre-existing (P3) |
| `test_prng_encoding.py` | **8/8** | 0 s | `5638f11507ae27b3` | — |
| `test_outcome_known_k125.py` / `--mutants` | **11 passed** / **15/15 killed** | 7 / 21 s | see LOG_SHA256SUMS | — |
| **root `test_prediction_generator.py`** | **RED: 12 failed** | 5 s | `97ae151aa631e68c` | **RED, same 12** → pre-existing, ALREADY RECORDED (P4) |
| `test_watcher_loop_lane_a.py` / `--mutants` | **30 passed** / **51/51 killed** | 77 / 704 s | see LOG_SHA256SUMS | — |
| `test_loop_wiring.py` / `--mutants` | **10/10** / **13/13 killed** | 125 / 120 s | `4cad68e5…` / `bc0db4d8…` | — |
| **`test_loop_entry_replay.py`** | **10/12** (E09, E28 `NOT_BUILT`) | 373 s | `a1ff39a0a23d5dec` | **10/12, same two** → pre-existing, ALREADY RECORDED (P5) |
| **`test_loop_entry_replay.py --mutants`** | **11/12** (M_E43G_JOURNAL survives) | 888 s | `6441d7526be32002` | **11/12, same survivor** → ALREADY RECORDED (P5) |
| `test_watcher_applied_record.py` | **44 passed** | 120 s | `d50bac0c425a539f` | — |
| `test_c13_audit_result_g.py` / `--mutants` | **10 passed** / **17/17 killed** | 20 / 51 s | `fa9fa3d2…` (mut) | — |
| `test_stage_release_k3.py` / `--mutants` | **13/13** / **22/22 killed** | 5 / 15 s | `959ee15b…` / `ab9be10a…` | — |
| `test_registry_diaglevel.py` / `--mutants` | **PASS** / **3/3** | 0 / 0 s | `2013dff1…` (mut) | — |
| **`test_s172_miner_seed_start.py`** (fresh clone) | RED: gates 6/10, mutants 10/10 | 96 s | `b5703e5d0f34734c` | RED, same (P1) |
| … with `daily3*.json` (AD / BD) | 9/10, G-E2E red | 393 s | `50f6877c70fce20e` | BD 9/10, same G-E2E red (P1) |
| … AD at lower load (AQ) | **GATES 10/10, MUTANTS 10/10, PASS** | 407 s | see LOG_SHA256SUMS | — |
| **`test_s172_phase6_p05_dataset_authority.py`** (fresh clone) | RED: 25/37 | 10 s | `17a9e82a7aa152e9` | RED, same (P2) |
| … with `daily3*.json` (AD / BD) | **37/37 PASS** | 14 s | `7afe5c2a66fe4b18` | BD 37/37 PASS |
| **`test_step1_search_record_stage1.py`** (fresh clone) | RED: gates 4/39, mutants 32/33 | 11 s | `da5f7fbeeb164e1d` | RED, same (P2) |
| … with `daily3*.json` (AD / BD) | **39/39, 33/33 PASS** | 41 s | `ca520adc592d6073` | BD 39/39, 33/33 PASS |
| **`test_seed_domain_cursor_amendment.py`** (fresh clone) | RED: 37/41 | 33 s | `83bab2802bc56ca7` | RED, same (P2) |
| … with `daily3*.json` (AD / BD) | **41/41 PASS** | 11 s | `5741370a51778fc3` | BD 41/41 PASS |
| **`test_pwc_backup_stage3.py`** (fresh clone and with data) | RED: gates 9/14, mutants 12/28 | 8 s | `c7f586f22b7e39ca` | **RED, same 21 failing lines** (with data too) → pre-existing (P6) |

"Same" means the list of failing gate lines is identical once the lane path and timestamps are removed (checked with `diff`).

## 4. Reds and their causes

### Caused by the patches (2)

**R1. `tests/test_ll6_inference_bundle.py`, gate `LL6.step6_cli_default_output_identical_to_base` (plus 4 mutants not credited).**
- Failing assertion (`A_ll6_inference_bundle.log:7`):
  `[FAIL] LL6.step6_cli_default_output_identical_to_base {'neural_net': {'ok': False, 'keys_compared': 35, 'differ': ['/agent_metadata/inputs[2]/file', '/agent_metadata/inputs[2]/hash', '/agent_metadata/inputs[2]/required', '/agent_metadata/inputs[2]/role', '/agent_metadata/inputs[3]/file', '/agent_metadata/inputs[3]/hash'], …`
- Then 4 mutants (`LL6.scaler_log_changed`, `scaler_flag_dropped`, `clamp_threshold_changed`, `step6_flag_not_set`) get
  "a target gate is not green in the unmutated run: no credit" (`:179-185`).
- Cause: hash item B6 appends `{file, hash, required, role}` entries to Step 6's `agent_metadata.inputs`
  (`prediction_generator.py:1051`, in the patched tree). This suite compares the Step 6 CLI default output key by key with a base
  run (`tests/test_ll6_inference_bundle.py:545-571`). It has no set-aside for those entries. Every difference is in those entries.
  G19, `s1_defaults` and G-STEP6-SAME got a checked set-aside in s53f/s58h; this suite did not. It is not in s58h's run list or
  owed list.
- On clean `d6b4235`: **14/14 gates, 13/13 mutants** (`B_ll6_inference_bundle.log`).
- Fix owed to the build (not done here; a proof agent writes no code): the same checked set-aside as `drop_hash_policy_inputs`
  in this suite's comparison, then a rerun. That is a change to a Beta-reviewed test, for the FOR BETA list.

**R2. `tests/test_why_report_flags.py::test_argv_builders_unchanged`.**
- Failing assertion (`A_why_report_flags.log:70-72`):
  `assert len(rest) == 9, rest  # 7-line import block (with comment, blank line) + 2 calls` →
  `AssertionError: ['+# [BENCHING 2026-11-26] WATCHER looks out for why-report flags …', …]` / `assert 53 == 9`.
- Cause: the test diffs `agents/watcher_agent.py` against `BASE_REV = "7f28109"` (`tests/test_why_report_flags.py:45`, `:544-576`).
  It removes the added lines of each recorded owner patch (W2, W3, N1, item 6 lane A, Step 0 repair) and requires exactly 9 left.
  `WATCHER_HANDDOWN_V2_20261202.patch` adds 44 lines to `agents/watcher_agent.py` (`git diff --stat d6b4235`: +44). The test
  does not know them, so 9 + 44 = 53.
- On clean `d6b4235`: **32 passed** (`B_why_report_flags.log`).
- Fix owed to the build: register the WATCHER V2 lines in this test's allowance, as for the earlier owner patches. That is a
  change to a Beta-reviewed test and to an owner-by-hand file's guard; it goes on the FOR BETA list.

### Not caused by the patches (red on clean `d6b4235` too, or environment)

**P1. `test_s172_miner_seed_start.py` G-E2E: load.**
- In a fresh clone it is red like P2 (G-HOP and 3 more gates: `PointerResolutionError … no pointer manifest`), in A and B.
- With the data files: 9/10 in both AD and BD. The failing gate is
  `[FAIL] G-E2E WATCHER -> coordinator -> credit -> history COMPLETE: Fail: coordinator did not commit: aborted`, after
  `[F1/F2] TRIAL TERMINAL … class=serve_trial_timeout reason=serve_trial exceeded its configured serve_timeout of 300.0s`
  (`AD_s172_miner_seed_start.log:841`, `:871`; `BD_…:866`, `:896`). Both runs had load about 115.
- At load about 19, the same patched tree with data gave **10/10 gates, 10/10 mutants, PASS** (AQ).
- Not a code fault of these patches. Prediction: G-E2E passes whenever the box is not oversubscribed.

**P2. Dataset-authority suites in a fresh clone.** `s172_p05`, `step1_search_record_stage1` and `seed_domain_cursor_amendment`
(and P1's first four gates) stop with `PointerResolutionError: refusing to dispatch the bare compatibility alias
'<clone>/daily3.json': no pointer manifest at …` (for example `A_step1_search_record_stage1.log:4`), identically in A and B.
With the main tree's `daily3*.json` copied in, all three are green in both A and B: 37/37, 39/39 + 33/33, and 41/41.
**These are the runs that answer s58h's owed question:** by these runs, the Step 1 precheck (`_step1_dataset_precheck`) changes
nothing for these suites.

**P3. `tests/test_registry_ll_register.py::test_ll_argv_behaviour`.**
- Assertion (`tests/test_registry_ll_register.py:93`, raised from the gate):
  `AssertionError: [A-LL-ARGV] agent_manifests/reinforcement.json at HEAD differs from the owner command's output plus the W3 (2b03fe8) additions (the code commit descends from W3)`.
- Same on clean `d6b4235`. It passed 14/14 in i6p at `883f39d` (`~/tfm_worktrees/_proof/i6p_*_logs`, `DONE A_registry rc=0`).
  `reinforcement.json` last changed in `62b3ad7` (item 6, `diagnostics_level`), so the likely start is `62b3ad7` (UNVERIFIED: not
  bisected).
- Neither patch touches `agent_manifests/`. Not found in the record (§Prior record 3).

**P4. Root `test_prediction_generator.py`: 12 failed.** For example `AttributeError: 'SurvivorScorer' object has no attribute
'build_prediction_pool'`. The same 12 fail on clean. ALREADY RECORDED, `docs/TODO_CONSOLIDATED.md:48`.

**P5. `test_loop_entry_replay.py`:**
- Plain run 10/12. E09 and E28 report `"status": "NOT_BUILT", "msg": "regime plumbing not built (['--regime-step0']); owner
  2026-11-30: regime route waits for item 7"` (raised at `tests/test_loop_entry_replay.py:522`).
- `--mutants` 11/12: `M_E43G_JOURNAL … "verdict": "SURVIVED"`.
- Identical on clean. ALREADY RECORDED.

**P6. `tests/test_pwc_backup_stage3.py`: gates 9/14, mutants 12/28.**
- First assertion (`tests/test_pwc_backup_stage3.py:109`, from `d_miner_subtree` `:125`):
  `AssertionError: integration: a skip-switch hunk occurs 0 times at its anchored place (it must occur exactly once, verbatim, between its context lines): '            "interval": (int(seed_start), int(seed_start) + int(seed_count))}\n\n\nSKIP_DELIVERY_SEARCH_KEY = "constant_ski'`
- The red set is G-MINER-SUBTREE, G-MINER-DEFS, G-WO-FUNCS, G-MANIFEST, G-WATCHER-FLEET and 16 mutants. It is identical on
  clean `d6b4235`, and identical again with the data files present (AD = BD).
- The suite strips text anchored to `window_optimizer_integration_final.py`, `window_optimizer.py`, the manifest and
  `watcher_agent.py`. Those files changed after it was written (`bd5eb56`, `435a46b`, `62b3ad7`; `git log -- …`). It was not in
  i6p's list. Not found in the record.

**Benching switch (deviation 2):** red only in my non-standard invocation; 30 passed in A and B in the standing form.

## 5. Guards

- `evidence_s60p/guard_A_before.txt` (14:16:56) and `guard_A_after.txt` (16:24) hold `ls -la` of the main tree's
  `optuna_studies/`, `full_scoring_results/` and `scorer_trial_results/`, of `/dev/shm/prng` and of `~/miner_staging`, plus the main
  tree's `git status --porcelain` and HEAD.
- The only difference is the link count and mtime of `/home/michael` (`..` in the `~/miner_staging` listing). It comes from
  `~/tfm_state_backup` (created 16:17 by the owner's backup job, `~/tfm_state_backup.status`), not from these lanes. All lane
  output is under `/mnt/scratch/s60p_proof/`.
- `/dev/shm/prng` was absent before and after. The main tree's `git status` was empty before and after. No `scripts_coordinator`,
  lane or driver process is left. This worktree holds only this folder.

## 6. Not run, and why

- `s54x_repro.py` (s57f's reproducer): a script, not a suite, and not on the standing list or in the task.
- `test_s172_phase6_p05_dataset_authority.py --fleet`: it uses ssh to the CT100 workers, which this task forbids.
- `test_item4c_history_binding.py` with `--prefix-src/--fix1-src/--fix2-src/--fix3-src`, as in the i4c4/i6p runners: the task
  names `--baseline-rev d1dfa3f` only, and so did s57f.
- Other S172 suites (for example `test_s172_staging_partb.py`): on neither READY list nor the i6p list.
- B (clean) for suites green on A: not run, by the task's rule (B only for reds).
- The ll6 and why-report fixes (R1, R2): not written. A proof agent writes no code; those are for the builders.

## 7. Evidence (`docs/drafts/proof_20261202/evidence_s60p/`, with `SHA256SUMS`)

- Runners: `lane.sh`, `lane_d.sh`, `drive.sh`, `drive2.sh`, `summarize.sh`, and every job list (`*.jobs.txt`).
- Apply logs: `apply_*.txt`. The file list of each patch: `s60p_*.files.txt`.
- Run record: `CHAIN.txt` (every start and end), `TIMES.txt`, `summary_rows.txt` (one row per run: rc, start, end, wall, result line,
  log sha256), `LOG_SHA256SUMS.txt` (all 101 logs).
- Guards: `guard_A_before.txt`, `guard_A_after.txt`, `coordinator_after_g1_A.txt`. Data-file hashes: `datafiles_sha256.txt`.
- `tails/`: the last 60 lines of every red log, A and B, with miner telemetry lines filtered out.
- Full logs and clones stay under `/mnt/scratch/s60p_proof/` (deletable after review; 18 GB measured with `du -sh`).

PROOF NOT GREEN — 2 reds caused by the patches (R1 `test_ll6_inference_bundle.py`, hash patch B6; R2 `test_why_report_flags.py`, WATCHER V2 hand-down)
