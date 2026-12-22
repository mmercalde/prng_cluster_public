# B143 + B144 landing: targeted proof list (s527a)

Base: 92813f9b289a66af9bc6af0e1b5e89a3ac9b8858

For the owner, before anything runs (owner 2026-12-21, RF:4265: "staging prep only, with no Step 3 worker tests on
VM101. No proof starts until the runner and list have been shown to the owner"). Runner: `run_b143_proof.sh` (same
folder). Not run by s527a. Rule: CLAUDE.md proof routine item 1 (owner 2026-12-15): every test file that imports or
names a changed path, every test file the package adds or changes, and `docs/PROOF_CORE_LIST.md`, run in NEW only.

What lands: `package_s527a.diff` (whole package against BASE: 3 code paths, 5 changed tests, 6 new tests, and
`docs/TODO_CONSOLIDATED.md`; `landing_paths.txt` lists the 15 paths).

## How each run form was checked

In a scratch clone of BASE with the whole package applied (`~/s527a_scratch/todo/NEW`), per file:
`~/venvs/torch/bin/python3 -m pytest --collect-only -q -p no:cacheprovider <file>` with `OMP_NUM_THREADS=2
MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1`,
`TMPDIR=~/s527a_scratch/plist/ctmp`, two at a time. rc 0 with at least one test: **py**. rc 5 (none collected):
**sc** (script form). 55 py, 33 sc, no other exit code. Logs: `~/s527a_scratch/plist/collect/`. Arguments and
environment: read in each file (`add_argument`, `os.environ.get`/`getenv`, `--out` checks, home paths); the scan
is `~/s527a_scratch/plist/scan.tsv`, and each mark below was read at the cited lines.

## The greps per changed path

Run in that clone, whole `tests/` tree, `.py` and `.sh` files:
`/bin/grep -rlI --include='*.py' --include='*.sh' -e <pattern> tests/`.

| Changed path | Pattern | Files |
|---|---|---|
| `agents/watcher_agent.py` | `watcher_agent` | 78 |
| `chapter_13_triggers.py` | `chapter_13_triggers` | 9 |
| `run_step3_full_scoring.sh` | `run_step3_full_scoring` | 25 |
| `docs/TODO_CONSOLIDATED.md` (to-do edit) | `TODO_CONSOLIDATED` | 8 |
| `tests/test_step3_history_guard.py` (changed) | its name | 3: s293a attacks, s295a, s297a |
| `tests/test_watcher_b109_loopback.py` (changed) | its name | 2: s467a, b136 |
| `tests/test_why_report_flags.py` (changed) | its name | 4: s467a, r14_r15_r17_b21, why_report_auto, `why_flags_mutants.py` |
| `tests/test_watcher_b143_b144.py` (new) | its name | 1: s467a |
| `test_watcher_followup_repairs`, `test_why_report_auto`, the other new test files | their names | 0 |

Union: 95 files (lists `~/s527a_scratch/plist/g_*.txt`, `union.txt`). 82 are test files (`test_*.py`); they are on
the list. **Left out, not test files** (helpers, fixtures, one-shot capture tools and mutant runners; none is a
suite the proof runs): `tests/capture_run4_clean_control.py`, `tests/capture_run4_search_control.py`,
`tests/fixtures/l5_fresh_process_probe.py`, `tests/fixtures/loop_replay/loop_harness.py`,
`tests/fixtures/loop_replay/observer/sitecustomize.py`, `tests/fixtures/run4_launch.sh`,
`tests/fixtures/run4_pin_harness.py`, `tests/fixtures/run4_search_fixture.py`, `tests/mutate_e2e_grader.py`,
`tests/run4_prelaunch_provenance_check.py`, `tests/s109b_watcher_fixes_mutants.py`,
`tests/s109h_dispatch_nollm_notify_mutants.py`, `tests/why_flags_mutants.py`. The fixtures run inside the suites that
use them. A static check (`~/s527a_scratch/bin/mutcheck.py` and an inline variant) found no text mutant in the
listed files whose target text in the three changed code paths differs in count between BASE and NEW; it reads only
the `("path", [(old, new)])` and `_mut("path", old, new)` forms, so it is partial.

Core list (`docs/PROOF_CORE_LIST.md`): 14 entries. 7 also name a changed path; 6 are core only; plus
`scripts/todo_landing_check.py`.

## Marks

- **W3**: launches the real Step 3 worker (`full_scoring_worker.py`) on CPU with synthetic data.
- **D**: runs the WATCHER daemon loop (`run_daemon`) in process.
- **L**: starts a WATCHER `--loop` or `--approve-loop` process in a temp workspace (stubbed children).
- **R**: reads a real file (named in the row).

The runner does not run W3 or D by default (`PROOF_SKIP="W3 D"`): RF:4265 forbids Step 3 worker tests on VM101, and
the s527a brief treats a WATCHER daemon the same way. A whole-file mark skips the file; a case mark deselects only
the named cases. `PROOF_SKIP=""` runs everything, only where the owner allows it. No suite on the list starts a real
pipeline, touches a GPU (no `--gpu` is ever passed) or reaches the network (ssh, scp, rsync and sshpass are shimmed).

## Groups

A: test files the package adds (6) or changes (5). B: `docs/PROOF_CORE_LIST.md` (13 rows here; the 14th core
entry, `tests/test_why_report_flags.py`, is in A). C: other test files that import or name a changed code or test
path (61). D: test files that name only `docs/TODO_CONSOLIDATED.md` (4), as U2's group C. The owner may drop D:
`PROOF_GROUPS="A B C"`.

## The list (89 entries)

| # | Grp | File | Form | Collected | Names | Arguments / environment (set by the runner) | Mark | Solo | In 74878fb cache |
|---|---|---|---|---|---|---|---|---|---|
| 1 | B | `scripts/todo_landing_check.py` | sc (not a test file) | — | core | `--base <BASE_SHA> --include-untracked`; always NEW | — | 0 | n/a |
| 2 | A | `tests/test_attack_s451a_b143_b144.py` | py | 15 | adds; WA,S3 | none | — | 0 | no |
| 3 | A | `tests/test_attack_s467a_b143_b144.py` | py | 26 | adds; WA,t:watcher_b109_loopback,t:why_report_flags,t:watcher_b143_b144 | none | **D** (cases): `test_f2_f3_daemon_continues_after_failed_auto_approval[returned,raised]` call `run_daemon` in process (`:74`) | 0 | no |
| 4 | A | `tests/test_attack_s478a_b143_b144.py` | py | 28 | adds; WA,S3 | none | — | 0 | no |
| 5 | A | `tests/test_attack_s488a_b143_b144.py` | py | 5 | adds; WA,S3 | none | — | 0 | no |
| 6 | A | `tests/test_step3_history_guard.py` | py | 140 | changes; WA,S3 | none | **W3** (whole file): real `full_scoring_worker.py` main() via the Step 3 shell on CPU, synthetic (`:9-10`); 136 of 140 cases | 1 | no |
| 7 | A | `tests/test_watcher_b109_loopback.py` | py | 219 | changes; WA | none (needs `optuna` in the venv for 3 compare-runner cases: s488a Suites table) | **D** (cases): `g_switch_works_in_a_daemon` gate and mutant (2 cases) | 0 | yes |
| 8 | A | `tests/test_watcher_b143_b144.py` | py | 60 | adds; WA,C13,S3 | none | — | 0 | no |
| 9 | A | `tests/test_watcher_b143_b144_proposal.py` | py | 3 | adds; WA,C13 | none | — | 0 | no |
| 10 | A | `tests/test_watcher_followup_repairs.py` | sc | 0 | changes; WA | none; `tempfile.mkdtemp` at import (`:165`), TMPDIR set by the runner | — | 0 | no |
| 11 | A | `tests/test_why_report_auto.py` | sc | 0 | changes; WA,t:why_report_flags | `--out` required, under the clone's `data/`, must not exist (`:1556-1564`) | **W3** (whole file): W2.runner_* gates reach real scoring (`tests/ll_step3_runner.py:102`) and training (Codex READY, excluded table) | 0 | no |
| 12 | A | `tests/test_why_report_flags.py` | py | 32 | changes; WA; core; core | none | — | 0 | yes |
| 13 | B | `tests/test_b106_finalizer_alias_guard.py` | py | 20 | core | none | — | 0 | yes |
| 14 | B | `tests/test_b107_trial_end_flush.py` | py | 26 | core | none | — | 0 | yes |
| 15 | B | `tests/test_b39_s149_no_alias_write.py` | py | 4 | core | none | — | 0 | yes |
| 16 | B | `tests/test_benching_switch.py` | py | 30 | core | none | — | 1 | yes |
| 17 | B | `tests/test_r19_score_carryover.py` | py | 17 | core | none | — | 0 | yes |
| 18 | B | `tests/test_registry_ll_register.py` | py | 9 | WA | none | — | 0 | yes |
| 19 | B | `tests/test_registry_repair.py` | py | 5 | core | none; reads main's git objects read only (`:33`) | — | 0 | yes |
| 20 | B | `tests/test_step23_auto_proof.py` | py | 21 | WA,S3 | none | — | 0 | yes |
| 21 | B | `tests/test_switch_check.py` | py | 15 | WA | `E2E_SELFTEST_DIR=<OUT>/fixtures/switch_check_run` (default `~/tfm_test_fixtures/`, `:34`); reads main's git objects read only (`:36`) | — | 0 | yes |
| 22 | B | `tests/test_walk_forward_gate_core.py` | py | 28 | WA | none | — | 0 | yes |
| 23 | B | `tests/test_watcher_dispatch_nollm_notify.py` | py | 35 | WA | none | — | 0 | yes |
| 24 | B | `tests/test_watcher_retries_zero_r18.py` | py | 32 | WA | none | — | 0 | yes |
| 25 | C | `tests/attack2_item7/test_gate_core.py` | py | 40 | WA | none | — | 0 | no |
| 26 | C | `tests/attack_s293a/test_s293a_attacks.py` | py | 5 | S3,t:step3_history_guard | none | — | 0 | no |
| 27 | C | `tests/attack_s299a/test_s299a_attacks.py` | py | 11 | WA,S3 | none | — | 0 | no |
| 28 | C | `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | py | 11 | WA,S3 | none | — | 0 | no |
| 29 | C | `tests/attack_s404a/test_attack_s404a.py` | py | 47 | WA | none | — | 0 | no |
| 30 | C | `tests/attack_s433a/test_s433a_f2_attack.py` | py | 25 | WA | none | — | 0 | yes |
| 31 | C | `tests/test_1b_step6_nn_refusal.py` | sc | 0 | WA | none (`--out` optional, `:520`) | — | 0 | no |
| 32 | C | `tests/test_b136_step5_all_families_failed.py` | py | 210 | WA,TODO,t:watcher_b109_loopback | none | — | 0 | no |
| 33 | C | `tests/test_b94_held_sidecar.py` | py | 86 | WA | none | — | 0 | no |
| 34 | C | `tests/test_c13_audit_result_g.py` | py | 10 | WA,C13 | none | — | 0 | no |
| 35 | C | `tests/test_e2e_vote_harness.py` | sc | 0 | S3 | none: `--out-root` defaults to `<clone>/data/e2e_vote_selftest/<stamp>` (`:1525-1538`); no `--gpu` | **W3** (whole file): `full_scoring_worker.score_survivors` on CPU (`:8`, `:82`); never pass `--gpu` | 0 | no |
| 36 | C | `tests/test_f2_r1_beside_pointer.py` | py | 55 | WA | none | — | 0 | yes |
| 37 | C | `tests/test_flag_model_binding.py` | py | 60 | WA | none | — | 0 | yes |
| 38 | C | `tests/test_gate12_cleantree_admission.py` | sc | 0 | WA | none | **R** (whole file): reads `~/gate12_attempt3_20260810_200824/` (Gate 12 evidence, outside the clone) (`:92-94`) | 0 | no |
| 39 | C | `tests/test_gate12_gpu_gate.py` | sc | 0 | WA | none | — | 0 | no |
| 40 | C | `tests/test_grading_link.py` | py | 62 | C13 | none | — | 0 | yes |
| 41 | C | `tests/test_item4_step2_reach.py` | sc | 0 | S3 | none: `--out` defaults to `<clone>/logs/test_item4_step2_reach/run` (`:896`) | **W3** (whole file): `full_scoring_worker.main()` in a child (`:17`, `:161`) | 1 | no |
| 42 | C | `tests/test_item4b_input_binding.py` | sc | 0 | S3 | none: `--out` defaults under `<clone>/logs/` (`:1236`, `:1243`) | **W3** (whole file): real worker under a run-stub coordinator (`:149-152`) | 1 | no |
| 43 | C | `tests/test_item4c_history_binding.py` | sc | 0 | S3 | none: `--out` defaults under `<clone>/logs/` (`:1867`) | **W3** (whole file): real shell, real `ramdisk_preload.sh`, coordinator stub running the real worker (`:94-95`) | 1 | no |
| 44 | C | `tests/test_loop_entry_replay.py` | py | 12 | WA | none | **L** (whole file): starts `watcher_agent.py --approve-loop` in a temp workspace (`:536`) | 0 | yes |
| 45 | C | `tests/test_loop_wiring.py` | py | 10 | WA | none | **L** (whole file): loop harness starts `watcher_agent.py --loop` in a temp workspace (`tests/fixtures/loop_replay/loop_harness.py:594`) | 0 | yes |
| 46 | C | `tests/test_miner_skip_switch.py` | sc | 0 | WA | none | — | 0 | no |
| 47 | C | `tests/test_outcome_known_k125.py` | py | 11 | C13 | none | — | 0 | no |
| 48 | C | `tests/test_owner_land.py` | sc | 0 | WA | none | — | 0 | no |
| 49 | C | `tests/test_owner_land_cwd_guard.py` | py | 20 | WA | none | — | 0 | no |
| 50 | C | `tests/test_preflight_cleanup_r1_fixes.py` | sc | 0 | WA | none | — | 0 | yes |
| 51 | C | `tests/test_proof_select.py` | py | 287 | WA,S3,TODO | none | — | 0 | no |
| 52 | C | `tests/test_pwc_backup_stage3.py` | sc | 0 | WA | none | — | 0 | yes |
| 53 | C | `tests/test_s172_admission_binding.py` | sc | 0 | WA | none | — | 0 | no |
| 54 | C | `tests/test_s172_d6_2_checkpoint_reconciliation.py` | sc | 0 | WA | none | — | 0 | no |
| 55 | C | `tests/test_s172_d6_liveness_gate.py` | sc | 0 | WA | none | **R** (whole file): reads `~/d6_dryrun2_riglogs_20260814/.../gpu0.log` if present, else UNAVAILABLE (`:1055-1058`) | 0 | no |
| 56 | C | `tests/test_s172_phase4_coordinator.py` | sc | 0 | WA | none | — | 0 | yes |
| 57 | C | `tests/test_s172_phase6_p05_dataset_authority.py` | sc | 0 | WA | none | **R** (whole file): reads the clone's real `daily3.json`, version file and pointer manifest, read only (`:17`, `:54-55`, `:128`) | 0 | yes |
| 58 | C | `tests/test_s172_resolved_execution_set.py` | sc | 0 | WA | none | — | 0 | yes |
| 59 | C | `tests/test_s172_run4_routing_patch.py` | sc | 0 | WA,C13 | none | — | 0 | no |
| 60 | C | `tests/test_s172_staging_backpressure.py` | sc | 0 | WA | none | — | 0 | no |
| 61 | C | `tests/test_s172_staging_partb.py` | sc | 0 | WA | none | — | 0 | no |
| 62 | C | `tests/test_s295a_lock_and_trap.py` | py | 3 | WA,S3,t:step3_history_guard | none | **W3** (cases): lock and trap cases reach the real worker through the shared chain; `test_dry_run_keeps_the_file_when_it_stops` does not | 0 | no |
| 63 | C | `tests/test_s297a_run_dir.py` | py | 8 | S3,t:step3_history_guard | none | **W3** (cases): `test_step3_second_start_with_the_same_name_is_refused_by_the_coordinator`, `test_step3_reused_folder_message_after_the_coordinator_change` | 0 | no |
| 64 | C | `tests/test_s50c_c5_c1.py` | py | 8 | S3 | none | — | 0 | no |
| 65 | C | `tests/test_s57f_step23_fixup.py` | py | 25 | S3 | none | — | 0 | yes |
| 66 | C | `tests/test_s81b_stale_chunk_off.py` | sc | 0 | S3,TODO | `--out` must be under the clone's `logs/` (`:750-754`) | **W3** (whole file): run-stub coordinator executes jobs with the real worker (`:31-33`) | 1 | no |
| 67 | C | `tests/test_seed_domain_cursor_amendment.py` | sc | 0 | WA | none | — | 0 | yes |
| 68 | C | `tests/test_step0_switches_item6c.py` | sc | 0 | WA,C13 | none | — | 0 | yes |
| 69 | C | `tests/test_step0_trse_repair.py` | sc | 0 | WA | none | **R** (whole file): observes the main tree read only (`:51`) | 0 | yes |
| 70 | C | `tests/test_step1_b123_published_trial_config.py` | py | 530 | WA | none | — | 0 | yes |
| 71 | C | `tests/test_step1_random_screen.py` | sc | 0 | WA | none | — | 0 | no |
| 72 | C | `tests/test_step1_search_record_stage1.py` | sc | 0 | WA | none | **R** (whole file): freezes the clone's `daily3.json` (`:152`) | 0 | yes |
| 73 | C | `tests/test_step23_runtree_endpoints_build.py` | py | 73 | WA,S3 | none | — | 0 | no |
| 74 | C | `tests/test_step23_runtree_endpoints_proof.py` | py | 19 | S3 | none | — | 0 | no |
| 75 | C | `tests/test_step2_recheck_inputs_s109f.py` | sc | 0 | WA,S3 | none | **R** (whole file): reads `~/run06r1b_20261205` if present, else UNAVAILABLE (`:89`, `:729-730`) | 0 | no |
| 76 | C | `tests/test_step3_stale_chunk_repro.py` | sc | 0 | S3,TODO | `--out` relative to the clone, must be under `logs/` (`:564-569`) | **W3** (whole file): real worker chain, gates A and C (`:39`) | 1 | no |
| 77 | C | `tests/test_step5_old_vmap_guard.py` | py | 33 | WA | none | — | 0 | yes |
| 78 | C | `tests/test_walk_forward_gate_apply.py` | py | 78 | WA,S3 | none | — | 0 | no |
| 79 | C | `tests/test_walk_forward_gate_blind.py` | py | 226 | WA,C13 | none | — | 0 | no |
| 80 | C | `tests/test_walk_forward_gate_loop_hook.py` | py | 17 | WA | none | — | 0 | no |
| 81 | C | `tests/test_watcher_applied_record.py` | py | 44 | WA | none | — | 0 | yes |
| 82 | C | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | py | 33 | WA,t:why_report_flags | none | **R** (cases): `test_b21_cd06_*` (3 cases named in Codex READY) read a real run's compare pointer, kept as a tracked fixture `tests/fixtures/run06r1b_20261205/diagnostics_outputs/` (`:31-32`, `:116`); not a live file | 0 | yes |
| 83 | C | `tests/test_watcher_llm_integration.py` | py | 13 | WA | none | — | 0 | no |
| 84 | C | `tests/test_watcher_loop_lane_a.py` | sc | 0 | WA | none | — | 0 | no |
| 85 | C | `tests/test_watcher_safety_repairs.py` | sc | 0 | WA | none; `tempfile.mkdtemp` (`:160`), TMPDIR set by the runner | — | 0 | no |
| 86 | D | `tests/test_proof_select_measured.py` | py | 34 | TODO | none | — | 0 | yes |
| 87 | D | `tests/test_selfplay_trend_record.py` | sc | 0 | TODO | none | — | 0 | no |
| 88 | D | `tests/test_step6_open_items_h2_s5_a6.py` | py | 7 | TODO | none | — | 1 | no |
| 89 | D | `tests/test_todo_landing_check.py` | py | 23 | TODO | none | — | 0 | no |

## With the default `PROOF_SKIP="W3 D"`

Skipped whole (8): `test_step3_history_guard.py`, `test_step3_stale_chunk_repro.py`, `test_e2e_vote_harness.py`,
`test_item4_step2_reach.py`, `test_item4b_input_binding.py`, `test_item4c_history_binding.py`,
`test_s81b_stale_chunk_off.py`, `test_why_report_auto.py`. Cases deselected (4 files): s467a's two daemon cases,
b109's two `switch_works_in_a_daemon` cases, s295a's lock and trap cases (only the dry-run case runs), s297a's two
coordinator cases. Of these, the package's own W3 and D cases ran on the Kamrui in s488a (all of them, three trees:
`ATTACK_s488a.md`, "Suites run here"), on round 3 without E2. E2 changes only `_pipeline_failure_exit_code`, which no
W3 suite reaches through a child exit 2; that is a reading, not a run.

## BASE cache

`~/tfm_proof_cache/` holds `0d55b28`, `53e19fc`, `59256bd`, `74878fb`, `bad7b4d`, `cbcfb00`, `e170f9b`. **There is
no cache for `92813f9`.** The newest, `74878fb`, is **not valid for `92813f9`** under proof routine item 2: the
commits `74878fb..92813f9` change code outside `docs/` and `*.md` (`pool_contract.py`, `chapter_13_diagnostics.py`,
`utils/dataset_publication.py`, `utils/draw_source_decide.py`, `scripts/stage_release.py` and 31 test files:
`git diff --name-only 74878fb 92813f9`). 35 of the 89 entries have a `74878fb` entry (column "In 74878fb cache");
`scripts/todo_landing_check.py` and suites that read docs or git history always run in NEW anyway. So either BASE is
run once on `92813f9` and cached, or each NEW red is rerun alone in both trees (item 2).

## Measured by s527a (only what the brief allows)

`scripts/todo_landing_check.py --base 92813f9`: BASE rc 1 (C2 on lines 328, 442, 476: B78, B192, C25 still say "this
commit" after the U2 landing); NEW (package with the to-do edit) rc 0, two C2 notes "hash to fill in after landing"
on lines 393 and 394 (B143, B144). Same with `--include-untracked`. Ten suites BASE against NEW: `READY_s527a.md`,
Tests. Nothing else on this list was run.

## The runner

`run_b143_proof.sh NEW_ROOT OUT [BASE_SHA]`, in the form of `run_u2_proof.sh`. Refuses before creating anything:
NEW_ROOT the main checkout or inside it; NEW_ROOT not a git top folder; the package absent from NEW_ROOT (E2 line,
s488a tests, row B143 DONE); BASE_SHA unknown there; OUT under /tmp, /var/tmp, /dev/shm, inside NEW_ROOT or main, or
inside any git work tree; OUT already holding a SUMMARY; an unknown mark in `PROOF_SKIP`. Then: a refusing
ssh/scp/rsync/sshpass shim first on PATH; the venv; per file `TMPDIR` and `--basetemp` under OUT; the thread limits,
`CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`, `python3 -B`; `timeout -k 30 $GUARD` (default 7200 s). Phase
1: the non-solo files, `PAR` at once (default 2). Phase 2: 8 solo files one at a time (git-status or /dev/shm
checks, or long CPU-heavy worker suites). Output: `OUT/logs/<name>.log` (first line: excluded cases),
`OUT/rc/<name>.rc`, `OUT/results.txt`, `OUT/events.txt`, `OUT/SUMMARY.md` (table, NEW's git status before against
after, not-zero list, skipped list). `bash -n`: clean. Not run.

The lead prepares NEW_ROOT as for U2 (`_briefs/20261221/u2p_proof.sh`): a clone of main with the landing tree as one
local commit, and the input files the suites need copied by the lead. s527a did not copy or open any of them.
