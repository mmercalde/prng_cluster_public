# Proof list, M1 item 10 (ignore rules), task s640a

Base: `aafa0c09e7b9` (full sha in `READY_item10.md`). The package changes two files: `.gitignore` and
`docs/TODO_CONSOLIDATED.md` (one row).

Rule used: the project's targeted proof (CLAUDE.md, "API-credit agents", proof routine 1). It covers every
test file that imports or names a changed path, plus `docs/PROOF_CORE_LIST.md`. The advisor's ruling also
asked for every test file that reads ignore rules. Each file runs in one form. Where pytest collects nothing
from a file, the file runs as a script.

## How the list was found

Searches were run from the worktree root at base, with `/bin/grep`. The shell's own `grep` skips ignored
files, and `/bin/grep` does not.

| # | Search | Hits |
|---|---|---|
| S1 | `/bin/grep -rlI -- "\.gitignore\|gitignore" tests/ scripts/` | 16 |
| S2 | `/bin/grep -rlIE -- "check-ignore\|exclude-standard\|--ignored\|ls-files.*-i\b\|status.*--ignored\|is_ignored\|ignored=" tests/ scripts/` | 31 (24 not in S1) |
| S3 | `/bin/grep -rlI "TODO_CONSOLIDATED" tests/ scripts/` (the second changed path) | 10 |
| S4 | `docs/PROOF_CORE_LIST.md` | 14 |

Every hit was read at the matching line before it was kept or dropped.

## The list (41 files run)

"From" gives the search that found the file. "Form": `pytest` means `python3 -B -m pytest -q -p no:cacheprovider
--basetemp=~/s640a_scratch/pt_<tag>/<file>`. `script` means `PYTHONPATH=. python3 -B -u <file>`, with the
arguments shown where the file needs them.

| # | File | From | Form |
|---|---|---|---|
| 1 | `tests/attack_s387a/test_s387a_attacks.py` | S1 | pytest |
| 2 | `tests/test_gate12_cleantree_admission.py` | S1, S2 | script |
| 3 | `tests/test_observation_console_o1.py` | S1 | pytest |
| 4 | `tests/test_proof_select_measured.py` | S1, S2, S3 | pytest |
| 5 | `tests/test_proof_select.py` | S1, S2, S3 | pytest |
| 6 | `tests/test_s172_d6_1_flush_durability.py` | S1, S2 | script |
| 7 | `tests/test_s172_phase4_coordinator.py` | S1, S2 | script |
| 8 | `tests/test_s172_staging_backpressure.py` | S1, S2 | script |
| 9 | `tests/test_s172_staging_partb.py` | S1, S2 | script |
| 10 | `tests/test_window_anchor_brief2.py` | S1, S2 | script |
| 11 | `tests/why_flags_mutants.py` | S1, S2 | script, `--out ~/s640a_scratch/out_<tag>/…` |
| 12 | `tests/attack_s95x/probe_s95x.py` | S2 | script, `S95A_SCRATCH=~/s640a_scratch/s95x_<tag>` |
| 13 | `tests/test_benching_switch.py` | S2, S4 | pytest |
| 14 | `tests/test_ll6_inference_bundle.py` | S2 | script, `--out <tree>/data/s640a_<tag>_…` (it refuses an `--out` outside `<tree>/data/`) |
| 15 | `tests/test_ll8_attribution_cycle.py` | S2 | script, `--out <tree>/data/s640a_<tag>_…` (same) |
| 16 | `tests/test_practice_streams.py` | S2 | pytest |
| 17 | `tests/test_s172_window_anchor_brief_i_mutants.py` | S2 | script |
| 18 | `tests/test_step0_switches_item6c.py` | S2 | script |
| 19 | `tests/test_step0_trse_repair.py` | S2 | script |
| 20 | `tests/test_step23_auto_proof.py` | S2, S4 | pytest |
| 21 | `tests/test_step23_runtree_endpoints_proof.py` | S2 | pytest |
| 22 | `tests/test_step2_b17_results_tree.py` | S2 | pytest |
| 23 | `tests/test_why_report_flags.py` | S2, S4 | pytest |
| 24 | `scripts/diagnostics/e2e_walk_forward_selftest.py` | S2 (a self-test script) | script, `--g-workers 4` |
| 25 | `tests/test_b136_step5_all_families_failed.py` | S3 | pytest |
| 26 | `tests/test_s81b_stale_chunk_off.py` | S3 | script, default `--out` (it must be under `<tree>/logs/`) |
| 27 | `tests/test_selfplay_trend_record.py` | S3 | script |
| 28 | `tests/test_step3_stale_chunk_repro.py` | S3 | script, default `--out` (same) |
| 29 | `tests/test_step6_open_items_h2_s5_a6.py` | S3 | pytest |
| 30 | `tests/test_todo_landing_check.py` | S3 | pytest |
| 31 | `scripts/todo_landing_check.py` | S3, S4 | script (no arguments, `--base HEAD`) |
| 32 | `tests/test_switch_check.py` | S4 | pytest |
| 33 | `tests/test_registry_repair.py` | S4 | pytest |
| 34 | `tests/test_registry_ll_register.py` | S4 | pytest |
| 35 | `tests/test_b39_s149_no_alias_write.py` | S4 | pytest |
| 36 | `tests/test_b106_finalizer_alias_guard.py` | S4 | pytest |
| 37 | `tests/test_b107_trial_end_flush.py` | S4 | pytest |
| 38 | `tests/test_watcher_dispatch_nollm_notify.py` | S4 | pytest |
| 39 | `tests/test_watcher_retries_zero_r18.py` | S4 | pytest |
| 40 | `tests/test_r19_score_carryover.py` | S4 | pytest |
| 41 | `tests/test_walk_forward_gate_core.py` | S4 | pytest |

S1 gives 13 test files that name `.gitignore` (rows 1-11, plus the two relay tests below), which meets the advisor's "13 or more".
S2 adds 16 test files that read ignore rules: rows 12-24 here, and three below that were not run.

## Found but not run, each with its reason

| File | Why not run |
|---|---|
| `tests/test_beta_relay.py` (S1, S2) | **Blocked.** Auto mode refuses any shell command that contains `beta_relay`, so this session cannot start it. It writes its own fixture `.gitignore` (`:84`) and never reads the repository's. The lead or owner should run it before landing: `python3 -B -m pytest -q -p no:cacheprovider tests/test_beta_relay.py` |
| `tests/test_gemini_relay.py` (S1, S2) | **Blocked**, the same way (`*gemini_relay*`). It also writes its own fixture `.gitignore` (`:103`). Command: `python3 -B -m pytest -q -p no:cacheprovider tests/test_gemini_relay.py` |
| `tests/smoke_s172_phase5_d6_zeus_single_gpu.py` (S2) | **Needs the GPU.** Its header says it runs the real 3080 Ti through cupy. The brief allows no GPU (`CUDA_VISIBLE_DEVICES=''`) |
| `tests/phase6/wall_ab_gate.py` (S2) | **Needs the GPU.** Its header says it runs `full_scoring_worker.py` on a real chunk on a real GPU |
| `tests/test_ch14_diag_land_defaults.py` (S2) | **Excluded by the project rule.** land_defaults runs only when Step 5 or the landing path changes (CLAUDE.md proof routine 1), and this package changes neither. It is also a long run of the real Step 5 command line |
| `tests/fixtures/run4_launch.sh` (S1) | A fixture, not a test file |
| `scripts/beta_relay.py`, `scripts/gemini_relay.py`, `scripts/proof_select.py`, `scripts/diagnostics/switch_check.py`, `scripts/survivor_volume_gate.py` (S1/S2) | Not test files. `proof_select.py` and `switch_check.py` are covered by rows 4, 5 and 32 |
| `scripts/proof_main_reds.json` (S3) | A data file, not a test |
| `tests/test_owner_land_cwd_guard.py`, `tests/test_seed_domain_cursor_amendment.py`, `tests/test_u2_attack_s491a.py`, `tests/test_u2_attack_s497a.py`, `tests/test_u2_attack_s501a.py` (S2) | False hits. Only a test name contains "ignored" (for example `test_negative_draw_number_is_ignored`). None of them reads ignore rules |
