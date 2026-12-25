# M1 item 54 landing: targeted proof list (s825a)

## Prior record

- Searches (s825a, on a `git archive 1b618e0` tree with `package_i54_land.diff` applied): the four greps of "How the list was made" below; `/bin/grep -rlE 'ITEM54|item 54|run_practice_loop|B234'` over the record set (only item 47's request, `:113`, `:130`); the model `i54/model/PROOF_LIST_i59.md` read for the form and for the last results of the files both lists hold.
- Labels: the package's own files and their last results: ALREADY RECORDED (`READY_lr54.md`, "Tests and limits"; `ATTACK_l115a.md` section 8; `ATTACK_l102a.md` sections 2 and 3). The list itself: NEW. Changes a ruling: none.
- Not searched: the BASE cache of `1b618e0` (not given), the builders' `/tmp/lr54` logs, VM101 beyond this worktree, the Kamrui, SER8, the private repository. One search was refused (below, "Not run plainly").

Base: `1b618e0bde8a5a4752203b67549a982239a3d367`; NEW = that plus `package_i54_land.diff`, `todo_edit.diff`, `ledger_edit.diff` and the documents. The BASE cache is main's commit at the landing (proof routine item 2).

**131 lines. Not run here**: s825a runs no test and no program of the repository. The proof is the finisher's. Rule: `CLAUDE.md` proof routine item 1, NEW only, one form per file (pytest where pytest collects something, else the script form).

## Needed first: green before the landing, because this package changes what they test

Run these first, each alone, on NEW. A red here stops the landing; it is not compared away against BASE.

1. The package's ten test files (lines 1 to 10): `tests/test_practice_loop_item54.py` (46), `tests/test_item54_inputs.py` (67), `tests/test_b140_loop_staged_name.py` (35), `tests/test_why_report_flags.py` (32), `tests/test_attack_s467a_b143_b144.py` (26; needs git history), `tests/test_practice_streams.py`, `tests/test_watcher_applied_record.py` (45), `tests/test_watcher_b143_b144.py` (61), `tests/test_watcher_b143_b144_proposal.py` (3), `tests/test_watcher_loop_lane_a.py` (30).
2. `tests/test_watcher_halt_persistence.py` (line 95, 59): the loop's stop look changed; it was red 2 of 59 in round 3 (l115a GAP 1).
3. `tests/test_watcher_b109_loopback.py` (line 90, 219, VM101 with Optuna): the loop and WATCHER's step path changed.
4. `tests/test_step23_auto_proof.py` (line 79, VM101 only): `step23_endpoints.py` changed.
5. The five files of WATCHER's preflight block that l102a ran because the builder could not (lines 35, 36, 37, 41, 83): `tests/test_b35_attack_s566a.py` (28), `tests/test_b35_step2_pin_default.py` (87), `tests/test_b94_held_sidecar.py` (86), `tests/test_flag_model_binding.py` (60), `tests/test_step5_old_vmap_guard.py` (whole file; only its WATCHER case has run).

6. Lead, 2026-12-24, after Gemini R2 (`agent_manifests/reinforcement.json` got one line): `tests/test_item41_watcher_step2_argv.py` (14), `tests/test_flag_model_binding.py`, `tests/test_registry_diaglevel.py` (script), `tests/test_registry_ll_register.py` (red on main), `tests/test_watcher_fixes_r14_r15_r17_b21.py`, `tests/test_b94_held_sidecar.py`, `tests/test_b136_step5_all_families_failed.py`, the four `tests/test_s453a`, `_s463a`, `_s468a`, `_s477a_b119_attack.py`. Their results on VM101: `LEAD_TESTS.txt` in the lead's folder `i54_final/final`.

18 files and point 6. Counts in brackets are the last whole-file results with item 54 (table, "Last result").

If item 59 or item 6 lands first, add to this list as `REFIT_BEHIND_59.md` says: after 59, `tests/test_why_report_flags.py`, `tests/test_attack_s467a_b143_b144.py` and `tests/test_b140_loop_staged_name.py` on the refit tree; after 6, `tests/test_practice_loop_item54.py`, `tests/test_practice_streams.py` and `tests/test_item54_inputs.py` on the tree with both.

## How the list was made (on a `git archive 1b618e0` tree with the package applied)

Changed paths: `agents/watcher_agent.py`, `agents/watcher_loop.py`, `preflight_check.py`, `scripts/make_loop_workspace.py`, `step23_endpoints.py`, `scripts/practice/run_practice_loop.py` (new): the six programs; the ten test files of the package; `docs/TODO_CONSOLIDATED.md`, `docs/exchange/GEMINI_LEDGER.md` and new documents.

- **P** (10 lines), the package's test files.
- `scripts/todo_landing_check.py` is the last line (B and C).
- **A**, every test file that imports or names a changed path: `/bin/grep -rlE 'watcher_agent|watcher_loop|preflight_check|make_loop_workspace|run_practice_loop|step23_endpoints|test_attack_s467a_b143_b144|test_b140_loop_staged_name|test_item54_inputs|test_practice_loop_item54|test_practice_streams|test_watcher_applied_record|test_watcher_b143_b144|test_watcher_loop_lane_a|test_why_report_flags' tests/` (115 hits) kept to `test_*.py` (97), plus the top-level `test_watcher_agent.py` (as in item 59's list; the grep was then run over the top-level `test_*.py` files too), plus the four mutant runners among the hits (`tests/mutate_e2e_grader.py`, `tests/s109b_watcher_fixes_mutants.py`, `tests/s109h_dispatch_nollm_notify_mutants.py`, `tests/why_flags_mutants.py`; script form, in a throwaway tree only). `tests/test_preflight_cleanup_r1_fixes.py` is a hit and is under "Not run plainly".
- **B**, `docs/PROOF_CORE_LIST.md`: 14 entries (13 test files and `scripts/todo_landing_check.py`).
- **C**, because the to-do changes, every test file under `tests/` that names `TODO_CONSOLIDATED` or `todo_landing_check`: 9.
- **D** (16 lines), every test file that imports the `agents` package (`^\s*(from agents(\.| import)|import agents)`), not already in A (12 under `tests/`, and `test_subphase1.py` to `test_subphase4.py` at the top level): `agents/__init__.py:32` imports `agents.watcher_agent`, which this package changes, so these import a changed path through the package. The import chain was followed this one step only.
- Group column: the first group decides the order; a file in several groups is one line.
- Forms by reading (my own text script): the form in item 59's list where the file is there, else a file with `def test_` is pytest and otherwise the script form; not checked with `--collect-only`. **git** = lines that call `git` as a program (`["git"` or `("git"`). **Fixed paths** = `/home/michael…`, `~/…`, `/tmp…`, `/dev/shm…`, `/var/tmp…` with line numbers (first five paths, four lines each).
- **Last result**: with item 54 where a builder or attacker ran it (cx-lr54, l115a on round 3, l102a on round 2; named in the cell); else item 59's list, marked "[59's list; without item 54]".
- `land_defaults`: not run. Step 5 and the landing path do not change.

## Machines (`CLAUDE.md` section 3a)

- **VM101 only** (column "Machine"), as item 59's list records them (host name, CuPy, Optuna, the main tree or the live dataset), and the files that import `optuna` or `cupy`. `tests/test_watcher_b109_loopback.py`: VM101 with Optuna (l115a); two of its parts did not end after their last test, on both trees (l102a).
- **On the landed commit**, a clean tree: line 58 (`tests/test_s172_phase4_coordinator.py`, Gate 22, reds on any untracked `.py`; this set adds `scripts/practice/run_practice_loop.py` and two test files, which are untracked in the landing tree until the commit).
- **Need git history** (a clone, not an archive tree): line 1 (`tests/test_attack_s467a_b143_b144.py`, `git show 53e19fc…`), the files with a non-zero "git" column, and `scripts/todo_landing_check.py`.
- Every other line: VM101, the Kamrui (`MemoryMax=4G`, `MemorySwapMax=0`, at most five jobs, 8 GB available at start) or SER8 (`~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs). No line needs a GPU; run with `CUDA_VISIBLE_DEVICES=`. The builder ran each file under a 5,859,375 KiB address-space cap and none hit it (READY_lr54).
- `tests/test_practice_loop_item54.py`: its setup fixture copies tracked program and configuration files into throwaway folders and uses made-up datasets and checkpoints (READY_lr54); its search-space stand-in is there because Optuna was absent on the builder's machine.

| # | Group | File | Form | Machine | git | Fixed paths found | Last result | Notes and known red on main |
|---|---|---|---|---|---|---|---|---|
| 1 | P,A | `tests/test_attack_s467a_b143_b144.py` | pytest | any | 1 | `/tmp/agent_halt` `:122` | `-k undo`: 1 passed, 25 deselected (cx-lr54); whole file 26 passed (l115a, round 3) | **NEEDED FIRST.** CHANGED by the package (one undo line, `:238`); item 59 changes this file too (its undo step); 59's last results are with item 59, not item 54 |
| 2 | P,A | `tests/test_b140_loop_staged_name.py` | pytest | any | 0 | none | 35 passed (cx-lr54) | **NEEDED FIRST.** CHANGED by the package (message inventory). l148a R3: alone after items 54 and 59 both land |
| 3 | P,A | `tests/test_item54_inputs.py` | pytest | any | 1 | none | 67 passed (cx-lr54) | **NEEDED FIRST.** NEW, the package's |
| 4 | P,A | `tests/test_practice_loop_item54.py` | pytest | any | 1 | `/dev/shm/prng` `:976`, `:977` | 46 passed (cx-lr54, final files; one file at a time, 5,859,375 KiB cap) | **NEEDED FIRST.** NEW, the package's. Needs Optuna absent or a synthetic search space (READY_lr54); the 12-draw, four-kill replay is in it |
| 5 | P,A | `tests/test_practice_streams.py` | pytest | any | 3 | `/tmp` `:624` | `--only test_opt_in_no_importer`: 1 of 1 (cx-lr54); whole file 33 passed (l115a, round 3) | **NEEDED FIRST.** CHANGED by the package. Script form (`--only`); `PRACTICE_SELFTEST_DIR` under NEW. `test_format_and_loader` needs CuPy (l115a) |
| 6 | P,A | `tests/test_watcher_applied_record.py` | pytest | any | 1 | none | 45 passed (l115a, round 3) | **NEEDED FIRST.** CHANGED by the package (one line) |
| 7 | P,A | `tests/test_watcher_b143_b144.py` | pytest | any | 0 | none | 61 passed (l115a, round 3) | **NEEDED FIRST.** CHANGED by the package (one line) |
| 8 | P,A | `tests/test_watcher_b143_b144_proposal.py` | pytest | any | 0 | none | 3 passed (l115a, round 3) | **NEEDED FIRST.** CHANGED by the package (one line) |
| 9 | P,A | `tests/test_watcher_loop_lane_a.py` | script | any | 1 | `/tmp/cluster_progress.json\` `:171`; `/tmp/cluster_progress_loop.json\` `:171`; `/tmp/cluster_progress.json` `:1256`, `:1303`, `:1334`; `/home/michael/tfm_worktrees/_read/ATTACK_ITEM6_V2_20261130.md` `:1451`; `/home/michael/tfm_worktrees/_read/ATTACK_ITEM6_V3_20261130.md` `:1666` | 30 passed (l115a, round 3) | **NEEDED FIRST.** CHANGED by the package (one line); [59's list] Its two home paths are cited attack files |
| 10 | P,A,B | `tests/test_why_report_flags.py` | pytest | any | 7 | `/tmp/agent_halt` `:1607`, `:1741` | 32 passed (cx-lr54) | **NEEDED FIRST.** CHANGED by the package (`LP54_HUNKS`, `_lp54_undo`). Core list. l148a R3: alone after items 54 and 59 both land; REFIT_BEHIND_59.md; item 59 changes this file too (its undo step); 59's last results are with item 59, not item 54 |
| 11 | A | `test_watcher_agent.py` | pytest | any | 0 | `~/distributed_prng_analysis` `:8`; `/tmp/test_watcher_halt` `:214` | RA [59's list; without item 54] | [59's list] round A list: B119: red on main: 2 (lead, BASE `b11ce2f`) |
| 12 | A | `tests/attack2_item7/test_gate_core.py` | pytest | any | 0 | `/tmp` `:7` | RA [59's list; without item 54] |  |
| 13 | A | `tests/attack2_item7/test_io_apply.py` | pytest | any | 0 | `/tmp` `:7` | no run found in the inputs or the model list |  |
| 14 | A | `tests/attack_s299a/test_s299a_attacks.py` | pytest | any | 0 | none | RA [59's list; without item 54] | [59's list] round A list: B119: red on main: 7 (lead, BASE `b11ce2f`) |
| 15 | A | `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | pytest | any | 0 | none | RA [59's list; without item 54] |  |
| 16 | A | `tests/attack_s404a/test_attack_s404a.py` | pytest | any | 2 | none | RA [59's list; without item 54] |  |
| 17 | A | `tests/attack_s433a/test_s433a_f2_attack.py` | pytest | any | 0 | none | RA [59's list; without item 54] |  |
| 18 | A | `tests/attack_s438a/test_attack_s438a.py` | pytest | any | 0 | none | RA [59's list; without item 54] | [59's list] round A list: on main since after `6f70b93`; names `watcher_agent` (`:45`) |
| 19 | A | `tests/mutate_e2e_grader.py` | script (mutant runner) | any | 0 | `/tmp` `:361`, `:427`; `~/tfm_test_fixtures/switch_check` `:415` | no run found in the inputs or the model list |  |
| 20 | A | `tests/s109b_watcher_fixes_mutants.py` | script (mutant runner) | any | 0 | none | no run found in the inputs or the model list |  |
| 21 | A | `tests/s109h_dispatch_nollm_notify_mutants.py` | script (mutant runner) | any | 0 | none | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] |  |
| 22 | A | `tests/test_1b_step6_nn_refusal.py` | script | any | 0 | none | RA [59's list; without item 54] | [59's list] round A list: B119: red in the B150 proof in both trees (`S6NN.cli_exit_codes`), green in the B35 proof |
| 23 | A | `tests/test_attack_s451a_b143_b144.py` | pytest | any | 0 | `/tmp/agent_halt` `:107` | RA [59's list; without item 54] |  |
| 24 | A | `tests/test_attack_s478a_b143_b144.py` | pytest | any | 0 | none | RA [59's list; without item 54] | [59's list] round A list: s749a, s756a: 27 passed, 1 expected failure |
| 25 | A | `tests/test_attack_s488a_b143_b144.py` | pytest | any | 0 | none | RA [59's list; without item 54] |  |
| 26 | A | `tests/test_attack_s519a.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |
| 27 | A | `tests/test_b119_attack_s548a.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |
| 28 | A,C | `tests/test_b136_step5_all_families_failed.py` | pytest | any | 2 | none | 210 passed (item 17, VM101) [part b's list; without item 59] [59's list; without item 54] |  |
| 29 | A | `tests/test_b137_dead_rig.py` | pytest | any | 1 | `/dev/shm.` `:14`; `/dev/shm/prng/step3/` `:73`; `/home/michael/distributed_prng_analysis/` `:73`; `/home/michael/distributed_prng_analysis/}` `:185`, `:193`; `/dev/shm/prng` `:218`; and 1 more | RA [59's list; without item 54] | [59's list] round A list: on main since after `6f70b93`; names `watcher_agent` (`:497`) |
| 30 | A | `tests/test_b137_fix_r2.py` | pytest | any | 0 | none | RA [59's list; without item 54] | [59's list] round A list: on main since after `6f70b93`; names `watcher_agent` (`:329`) |
| 31 | A | `tests/test_b179_no_final_before_target.py` | pytest | any | 0 | none | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] |  |
| 32 | A | `tests/test_b183_ledger_header.py` | pytest | any | 2 | none | no run found in the inputs or the model list |  |
| 33 | A | `tests/test_b183_reader_survey.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |
| 34 | A | `tests/test_b189_attack_s529a.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |
| 35 | A | `tests/test_b35_attack_s566a.py` | pytest | any | 1 | none | 28 passed (l102a, round 2) | **NEEDED FIRST** (WATCHER's preflight block changed; 28 passed (l102a)).  |
| 36 | A | `tests/test_b35_step2_pin_default.py` | pytest | any | 2 | none | 87 passed (l102a, round 2) | **NEEDED FIRST** (WATCHER's preflight block changed; 87 passed (l102a, round 2)). [59's list] round A list: the package changes no manifest (see the report); B119: **NEW RED with this set: 1 of 87** (`test_keep_other_manifests_have_no_bool_flag_args_and_apply_off`); READY, FOR THE OWNER 1 |
| 37 | A | `tests/test_b94_held_sidecar.py` | pytest | any | 0 | none | 86 passed (l102a, round 2) | **NEEDED FIRST** (WATCHER's preflight block changed; 86 passed (l102a)).  |
| 38 | A | `tests/test_c13_audit_result_g.py` | pytest | any | 0 | none | 10/10 with a tree of `2eb65de` (l109a, part b) [part b's list; without item 59] [59's list; without item 54] | [59's list] `G_BASE_ROOT` = a tree of `2eb65de`, else GA2 is red (9/10); `G_SELFTEST_DIR` under NEW |
| 39 | A | `tests/test_dataset_histories.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |
| 40 | A | `tests/test_f2_r1_beside_pointer.py` | pytest | any | 0 | none | RA [59's list; without item 54] |  |
| 41 | A | `tests/test_flag_model_binding.py` | pytest | any | 1 | none | 60 passed (l102a, round 2) | **NEEDED FIRST** (WATCHER's preflight block changed; 60 passed (l102a)).  |
| 42 | A | `tests/test_gate12_cleantree_admission.py` | script | VM101 only | 4 | `/home/michael/gate12_attempt3_20260810_200824/git_status_porcelain.txt` `:17`; `~/venvs/torch/bin/activate` `:60`; `/home/michael/gate12_attempt3_20260810_200824` `:92`; `~/distributed_prng_analysis` `:417`; `~/distributed_prng_analysis.` `:1114` | RA [59's list; without item 54] | [59's list] round A list: reads `~/gate12_attempt3_20260810_200824/` (B119); READY r3: needs VM101; item 45 changed it; names `gate12_launch.sh` |
| 43 | A | `tests/test_gate12_gpu_gate.py` | script | VM101 only | 0 | `~/venvs/torch/bin/activate` `:22` | RA [59's list; without item 54] | [59's list] round A list: READY r3: needs VM101; on the Kamrui it stops at the host name (B119) |
| 44 | A | `tests/test_item41_watcher_step2_argv.py` | pytest | any | 0 | none | 14 passed (l123a; with item 59) [59's list; without item 54] |  |
| 45 | A | `tests/test_loop_entry_replay.py` | pytest | VM101 only | 2 | `/tmp/cluster_progress.json` `:42`, `:152`, `:166` | red on main: E09, E28; 10 passed, 2 failed (item 17, VM101) [part b's list; without item 59] [59's list; without item 54] | [59's list] **VM101 only**, alone (timing); round A list: OWED (brief). B119: red on main E09, E28 on VM101; fresh clone, first |
| 46 | A | `tests/test_loop_wiring.py` | pytest | VM101 only | 6 | `/tmp` `:11`, `:93` | 10 passed (item 17, VM101) [part b's list; without item 59] [59's list; without item 54] | [59's list] **VM101 only** (host-name check); round A list: OWED (brief). B119: 10 passed on VM101; fresh clone, second |
| 47 | A | `tests/test_miner_skip_switch.py` | script | VM101 (imports optuna or cupy) | 2 | none | RA [59's list; without item 54] |  |
| 48 | A | `tests/test_owner_land.py` | script | any | 1 | `~/venvs/torch/bin/activate` `:9`; `/home/michael` `:114`; `/home/michael/venvs/torch/bin/python3` `:353` | RA [59's list; without item 54] |  |
| 49 | A | `tests/test_owner_land_cwd_guard.py` | pytest | any | 2 | `/tmp` `:26` | RA [59's list; without item 54] |  |
| 50 | A | `tests/test_preflight_gpu_probe.py` | script | any | 1 | `~/venvs/torch/bin/activate` `:26`; `/dev/shm/prng` `:137` | no run found in the inputs or the model list |  |
| 51 | A,C | `tests/test_proof_select.py` | pytest | any | 1 | none | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] | [59's list] Also in C |
| 52 | A | `tests/test_pwc_backup_stage3.py` | script | VM101 only | 1 | none | RA [59's list; without item 54] | [59's list] round A list: B119: red on main (B161 BASE) |
| 53 | A | `tests/test_registry_diaglevel.py` | script | any | 0 | none | no run found in the inputs or the model list |  |
| 54 | A,B | `tests/test_registry_ll_register.py` | pytest | any | 2 | none | red on main: `test_ll_argv_behaviour` (part a; item 41) [part b's list; without item 59] [59's list; without item 54] | [59's list] round A list: B119: red without B119 too: `test_ll_argv_behaviour`, same assertion text (run here) |
| 55 | A | `tests/test_s172_admission_binding.py` | script | any | 1 | `~/distributed_prng_analysis` `:51`; `~/venvs/torch/bin/activate` `:52` | RA [59's list; without item 54] | [59's list] round A list: B119: red on main: 9 (B143 record) |
| 56 | A | `tests/test_s172_d6_2_checkpoint_reconciliation.py` | script | VM101 (imports optuna or cupy) | 0 | none | RA [59's list; without item 54] | [59's list] round A list: B119: red on main (B161 BASE) |
| 57 | A | `tests/test_s172_d6_liveness_gate.py` | script | VM101 only | 1 | `/tmp/gate12_release_<nonce>` `:187`; `/tmp/gate12_release_{OLD_NONCE}` `:488`; `/tmp/gate12_release_{NONCE}` `:624`; `/tmp/minerlogs/gpu3.log` `:727`, `:741`, `:748`; `/tmp/x.log` `:958` | RA [59's list; without item 54] | [59's list] round A list: READY r3: needs VM101 (`~/d6_dryrun2_riglogs_20260814`, B35 proof) |
| 58 | A | `tests/test_s172_phase4_coordinator.py` | script | any | 1 | `~/distributed_prng_analysis` `:34`; `~/venvs/torch/bin/activate` `:35`; `/home/michael/secret` `:492` | RA [59's list; without item 54] | [59's list] round A list: Gate 22 is red while any `.py` is untracked; this landing adds `.py` files under the record folder: **run on the landed commit**; B119: red in the B35 proof (with B35); no BASE read by me |
| 59 | A | `tests/test_s172_phase6_p05_dataset_authority.py` | script | VM101 only | 1 | `~/distributed_prng_analysis` `:22`; `~/venvs/torch/bin/activate` `:23` | RA [59's list; without item 54] | [59's list] round A list: B119: red on main (B161 BASE); reads the clone's dataset files: INCOMPLETE unless the lead copies them in |
| 60 | A | `tests/test_s172_resolved_execution_set.py` | script | VM101 only | 0 | `~/venvs/torch/bin/activate` `:28` | RA [59's list; without item 54] | [59's list] round A list: B119: red in the B35 proof: host name (s548a: 21 in BASE and NEW) |
| 61 | A | `tests/test_s172_run4_routing_patch.py` | script | any | 1 | `/tmp` `:16`, `:870`, `:871`, `:1206`; `/home/michael/distributed_prng_analysis/daily3.json` `:221`, `:225` | red on main: 25/26 (its fixture's `_StubDB` has no `select_step1_search`; part a SER8, same text on main) [part b's list; without item 59] [59's list; without item 54] | [59's list] Names the home tree's dataset file; not read here; round A list: B119: red on main: 25/26 (B161 BASE) |
| 62 | A | `tests/test_s172_staging_backpressure.py` | script | any | 1 | `~/distributed_prng_analysis` `:28`; `~/venvs/torch/bin/activate` `:29`; `/tmp/s172_backpressure.log` `:31`; `/home/michael/miner_staging/miner_ledger.db` `:116` | RA [59's list; without item 54] |  |
| 63 | A | `tests/test_s172_staging_partb.py` | script | any | 0 | `~/distributed_prng_analysis` `:26`; `~/venvs/torch/bin/activate` `:27`; `/dev/shm` `:174`, `:176`, `:184`, `:191` …; `/dev/shm/.s172_partb_probe` `:257` | RA [59's list; without item 54] |  |
| 64 | A | `tests/test_s295a_lock_and_trap.py` | pytest | any | 0 | `/dev/shm.` `:6` | RA [59's list; without item 54] |  |
| 65 | A | `tests/test_s43r_ramdisk_dispatch_profile.py` | pytest | any | 0 | `/dev/shm` `:13`; `/dev/shm/prng` `:30` | no run found in the inputs or the model list |  |
| 66 | A | `tests/test_s453a_b119_attack.py` | pytest | any | 0 | none | RA [59's list; without item 54] |  |
| 67 | A | `tests/test_s468a_b119_attack.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |
| 68 | A | `tests/test_s477a_b119_attack.py` | pytest | any | 0 | none | RA [59's list; without item 54] |  |
| 69 | A | `tests/test_s484a_b119_attack.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |
| 70 | A | `tests/test_s50c_c5_c1.py` | pytest | any | 0 | `/dev/shm/prng` `:154` | no run found in the inputs or the model list |  |
| 71 | A | `tests/test_s57f_step23_fixup.py` | pytest | any | 0 | `/dev/shm` `:16`, `:57`; `/dev/shm:` `:17`; `/dev/shm/prng` `:323`; `/home/michael/venvs/torch/bin/activate` `:412`, `:424`, `:430`, `:433` … | no run found in the inputs or the model list |  |
| 72 | A | `tests/test_seed_domain_cursor_amendment.py` | script | VM101 only | 0 | `~/distributed_prng_analysis` `:34`; `~/venvs/torch/bin/activate` `:35`; `/tmp/seed_domain_cursor.log` `:37`; `/tmp/s145/gen` `:185`; `/tmp/s145/all.npz` `:186`; and 2 more | RA [59's list; without item 54] | [59's list] round A list: B119: red on main (B161 BASE) |
| 73 | A | `tests/test_step0_switches_item6c.py` | script | any | 2 | `~/venvs/torch` `:8` | 16/16 (l123a; with item 59) [59's list; without item 54] |  |
| 74 | A | `tests/test_step0_trse_repair.py` | script | VM101 only | 2 | `~/tfm_worktrees/_review/step0_design_v1.md` `:4`; `~/venvs/torch` `:8`; `/home/michael/distributed_prng_analysis` `:51`; `/tmp` `:1121`; `/dev/shm` `:2086`, `:2088`, `:2090`, `:2093` | RA [59's list; without item 54] |  |
| 75 | A | `tests/test_step1_b123_d4_s409a_lock.py` | pytest | any | 0 | none | RA [59's list; without item 54] |  |
| 76 | A | `tests/test_step1_b123_published_trial_config.py` | pytest | VM101 only | 0 | none | RA [59's list; without item 54] |  |
| 77 | A | `tests/test_step1_random_screen.py` | script | VM101 (imports optuna or cupy) | 9 | `~/venvs/torch` `:4`; `/home/michael/distributed_prng_analysis/` `:1361`; `/home/michael/distributed_prng_analysis/\` `:2605` | RA [59's list; without item 54] |  |
| 78 | A | `tests/test_step1_search_record_stage1.py` | script | VM101 only | 0 | `~/venvs/torch/bin/activate` `:25` | RA [59's list; without item 54] | [59's list] round A list: B119: red in the B35 proof: reads the clone's `daily3.json`; INCOMPLETE unless the lead copies it in |
| 79 | A,B | `tests/test_step23_auto_proof.py` | pytest | VM101 only | 1 | `/dev/shm` `:24`, `:108`, `:218`, `:553` … | 21 passed (item 41, VM101, `8b4c015`) [part b's list; without item 59] [59's list; without item 54] | **NEEDED FIRST** (`step23_endpoints.py` changed (the partial set's node names); core list). [59's list] **VM101 only** (host name); red elsewhere; round A list: B119: 21 passed on VM101; 13 red on the Kamrui (host name) |
| 80 | A | `tests/test_step23_runtree_endpoints_build.py` | pytest | any | 1 | `/home/michael/distributed_prng_analysis` `:37`; `/home/michael/rocm_env/bin/python` `:86`, `:87`; `/dev/shm/prng/step3/train_history.json` `:135`; `/dev/shm` `:429` | RA [59's list; without item 54] |  |
| 81 | A | `tests/test_step2_recheck_inputs_s109f.py` | script | any | 1 | `~/venvs/torch/bin/activate` `:63`; `/tmp` `:64`; `/home/michael/run06r1b_20261205` `:89` | RA [59's list; without item 54] | [59's list] round A list: B119: red in the B35 proof (needs `~/run06r1b_20261205`) |
| 82 | A | `tests/test_step3_history_guard.py` | pytest | any | 1 | `/dev/shm/prng/step3/<file` `:5`; `/dev/shm.` `:13`; `/dev/shm/prng` `:62`; `/dev/shm/prng/step3\nR3_ERRORS=\n_r3_names(` `:676`, `:820`; `/tmp/tmp\w+|/dev/fd/\d+` `:927` | RA [59's list; without item 54] |  |
| 83 | A | `tests/test_step5_old_vmap_guard.py` | pytest | VM101 (imports optuna or cupy) | 1 | none | WATCHER gate case only: 1 passed (l102a, round 2) | **NEEDED FIRST** (WATCHER's preflight block changed; only the WATCHER gate case run, 1 passed (l102a)).  |
| 84 | A,B | `tests/test_switch_check.py` | pytest | any | 1 | `~/tfm_test_fixtures/switch_check/sc_run_<stamp>/.` `:11`; `/tmp` `:12`, `:13`, `:37`, `:42`; `/var/tmp` `:13`, `:37`, `:42`; `/dev/shm` `:13`, `:37`, `:42`; `~/tfm_test_fixtures/switch_check` `:34`; and 4 more | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] | [59's list] `E2E_SELFTEST_DIR` under the NEW copy |
| 85 | A | `tests/test_u1_attack_s476a.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |
| 86 | A | `tests/test_walk_forward_gate_apply.py` | pytest | any | 0 | `/var/tmp` `:9`, `:41`; `/tmp` `:9`, `:176`; `/dev/shm` `:9`; `~/venvs/torch/bin/python` `:13`; `/tmp/agent_halt` `:48`, `:402`, `:404`, `:406`; and 5 more | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] | [59's list] Loads `agents/watcher_dispatch.py` through the program only |
| 87 | A | `tests/test_walk_forward_gate_blind.py` | pytest | any | 1 | `~/.cache/tfm_wf_gate_blind` `:22`; `/tmp` `:23`, `:23`, `:449`, `:661` …; `/dev/shm` `:23`; `/tmp/tfm_wf_gate_blind_state` `:641`; `/dev/shm/tfm_wf_gate_blind_state` `:641`; and 1 more | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] |  |
| 88 | A,B | `tests/test_walk_forward_gate_core.py` | pytest | any | 0 | `/tmp` `:7`; `/tmp/gate_STOP` `:64` | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] |  |
| 89 | A | `tests/test_walk_forward_gate_loop_hook.py` | pytest | any | 0 | `/var/tmp.` `:14`; `/var/tmp` `:30` | RA [59's list; without item 54] |  |
| 90 | A | `tests/test_watcher_b109_loopback.py` | pytest | VM101 (Optuna) | 0 | none | 219 passed (l115a, round 3, with Optuna) | **NEEDED FIRST** (the loop and WATCHER's step path changed; 219 passed (l115a, with Optuna)). VM101 (Optuna). Two parts did not end after their last test on both trees (l102a); [59's list] round A list: s749a: 219 passed; s756a ran it in four parts, one after the other; item 45 changed it too; round A's hunks applied with offset only |
| 91 | A | `tests/test_watcher_b109_round_a.py` | pytest | any | 0 | none | RA [59's list; without item 54] | [59's list] round A list: s749a, s756a: 139 passed |
| 92 | A,B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | 0 | none | 35 passed (cx-la59, cx-lo59, l123a; with item 59) [59's list; without item 54] | [59's list] Also in B |
| 93 | A | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | pytest | any | 0 | none | RA [59's list; without item 54] |  |
| 94 | A | `tests/test_watcher_followup_repairs.py` | script | any | 1 | `/tmp/agent_halt` `:20`, `:53`, `:535`, `:550` | 17/17 (l123a; with item 59) [59's list; without item 54] | [59's list] Needs git history: a clone |
| 95 | A | `tests/test_watcher_halt_persistence.py` | pytest | any | 0 | `/tmp/agent_halt` `:598`; `/tmp` `:736`; `/dev/shm` `:736` | 59 passed (cx-lr54) | **NEEDED FIRST** (the loop's stop look changed; red 2 of 59 in round 3 (l115a GAP 1), 59 passed after the fix (cx-lr54)). Red 2 of 59 with round 3 (l115a GAP 1), closed; [59's list] Not on part a's list (landed after it, `8b4c015`); round A list: item 45's new file; names `gate12_launch.sh` (`:153`) and `watcher_agent` (`:157`); host needs not read |
| 96 | A | `tests/test_watcher_llm_integration.py` | pytest | any | 0 | `/tmp` `:79`, `:85`, `:107`, `:278` | RA [59's list; without item 54] |  |
| 97 | A,B | `tests/test_watcher_retries_zero_r18.py` | pytest | any | 0 | none | 32 passed (l109a, part b) [part b's list; without item 59] [59's list; without item 54] |  |
| 98 | A | `tests/test_watcher_safety_repairs.py` | script | any | 1 | `/tmp/agent_halt` `:17`, `:50`, `:644`, `:665` | **21 passed** with the correction (cx-lo59; with item 59); 20/21 without it (l123a GAP 1) [59's list; without item 54] | [59's list] CHANGED by the package (R3-SCAN 4 -> 7). Compare with 21/21. Needs git history: a clone. Not changed by part b |
| 99 | A | `tests/test_watcher_trigger_approval.py` | pytest | any | 0 | none | **232 passed** (cx-la59, cx-lo59, l123a; with item 59) [59's list; without item 54] | [59's list] Part b's file, not changed by item 59. Compare with 232 passed; CHANGED by the package. Compare with 232 passed, not with BASE (BASE has part a's file, 88 passed in item 17's VM101 run). Files under `tmp_path`; round A list: item 25's new file; names `watcher_agent` (`:355`) |
| 100 | A | `tests/test_why_report_auto.py` | script | any | 5 | none | RA [59's list; without item 54] |  |
| 101 | A | `tests/why_flags_mutants.py` | script (mutant runner) | any | 2 | none | no run found in the inputs or the model list |  |
| 102 | B,C | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | any (needs git history: a clone) | - | - | passes on the staged tree (item 41) [59's list; without item 54] | Always NEW; the cache never stands in (proof routine item 2) |
| 103 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | 0 | none | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] |  |
| 104 | B | `tests/test_b107_trial_end_flush.py` | pytest | any | 0 | none | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] |  |
| 105 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | any | 1 | none | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] |  |
| 106 | B | `tests/test_benching_switch.py` | pytest | any | 5 | none | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] | [59's list] Alone; needs a clone with history |
| 107 | B | `tests/test_r19_score_carryover.py` | pytest | any | 1 | none | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] |  |
| 108 | B | `tests/test_registry_repair.py` | pytest | any | 1 | `~/distributed_prng_analysis` `:33` | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] |  |
| 109 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | any | 1 | `~/d7b_attack_inputs/ADMISSION_STALL_MAIN_RED.txt` `:24`; `/tmp/x` `:60`; `/tmp/x/#10382778` `:61` | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] |  |
| 110 | C | `tests/test_proof_select_measured.py` | pytest | any | 1 | `/tmp/input\n` `:124`, `:236` | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] |  |
| 111 | C | `tests/test_s81b_stale_chunk_off.py` | script | any | 2 | `/dev/shm.` `:36` | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] | [59's list] `--out <NEW>/logs/...`. Alone |
| 112 | C | `tests/test_selfplay_trend_record.py` | script | any | 1 | none | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] |  |
| 113 | C | `tests/test_step3_stale_chunk_repro.py` | script | any | 2 | `/dev/shm.` `:17`; `/dev/shm/prng` `:44`, `:92`, `:589`, `:623`; `/dev/shm/prng/step3` `:47`; `/dev/shm/prng/step3/` `:48`, `:82`; `/home/michael/distributed_prng_analysis` `:81`; and 2 more | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] | [59's list] `--out logs/...` (relative). Alone |
| 114 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | any | 1 | none | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] | [59's list] Alone (LightGBM) |
| 115 | C | `tests/test_todo_landing_check.py` | pytest | any | 2 | none | 23 passed (item 41, VM101) [part b's list; without item 59] [59's list; without item 54] | [59's list] Always NEW |
| 116 | D | `test_subphase1.py` | pytest | any | 0 | `~/prng_cluster_project` `:8` | no run found in the inputs or the model list |  |
| 117 | D | `test_subphase2.py` | pytest | any | 0 | `~/distributed_prng_analysis` `:8` | no run found in the inputs or the model list |  |
| 118 | D | `test_subphase3.py` | pytest | any | 0 | `~/distributed_prng_analysis` `:8` | no run found in the inputs or the model list |  |
| 119 | D | `test_subphase4.py` | pytest | any | 0 | `~/distributed_prng_analysis` `:8` | no run found in the inputs or the model list |  |
| 120 | D | `tests/attack2_item7/test_res_leak.py` | pytest | any | 0 | `/home/michael/distributed_prng_analysis/daily3.json` `:429` | no run found in the inputs or the model list |  |
| 121 | D | `tests/test_b119_compare_k_folds.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |
| 122 | D | `tests/test_b150_r2c_s481a.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |
| 123 | D | `tests/test_ch14_diag_wave2.py` | pytest | any | 1 | none | RA [59's list; without item 54] |  |
| 124 | D | `tests/test_s463a_b119_attack.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |
| 125 | D | `tests/test_walk_forward_gate_attack_apply.py` | pytest | any | 1 | `/var/tmp` `:6`, `:8`, `:41`; `/tmp` `:6`; `~/venvs/torch/bin/python` `:7`; `/tmp/x` `:647` | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] | [59's list] Same |
| 126 | D | `tests/test_walk_forward_gate_attack_failopen.py` | pytest | any | 0 | `/tmp` `:6`, `:23`; `/tmp/agent_halt` `:235` | no run found in the inputs or the model list |  |
| 127 | D | `tests/test_walk_forward_gate_attack_res.py` | pytest | any | 1 | `/tmp` `:59` | no run found in the inputs or the model list |  |
| 128 | D | `tests/test_walk_forward_gate_attack_stats.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |
| 129 | D | `tests/test_walk_forward_gate_e2e.py` | pytest | any | 1 | `/tmp` `:19` | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] | [59's list] Same |
| 130 | D | `tests/test_walk_forward_gate_s99f3.py` | pytest | any | 0 | `/var/tmp` `:29` | no run found in the inputs or the model list |  |
| 131 | D | `tests/test_wf_arm_pools_s284a.py` | pytest | any | 0 | none | no run found in the inputs or the model list |  |

## Not run plainly (the brief's five), with the reason

- `tests/test_preflight_cleanup_r1_fixes.py` (a hit of A: names `watcher_agent` and `preflight_check`): its fake `ssh` runs `rm -rf ~/.cache/hip_* /tmp/rocm_*` on the machine that runs it, and it reads the host name (item 59's list; item 9's list: "script: 21/29, host name mismatch", red on BASE too). Only with a HOME and `/tmp` of its own, on VM101, if the lead wants it.
- `tests/test_gemini_relay.py`: the relay's own test. Not opened by s825a. **A grep that named it (and `tests/test_beta_relay.py`) was refused by the automated check**; it was not retried. This set changes `docs/exchange/GEMINI_LEDGER.md` by two lines, documents only. The lead decides, as for items 41, 45, 59 and part b.
- `tests/test_beta_relay.py`: Beta's relay; this landing does not change `docs/exchange/LEDGER.md`. Not opened, not run (same refusal).
- `tests/test_ll_feature_settings.py`: names no changed path and does not import the `agents` package (`/bin/grep -c`: 0); a fixture module of the ll6 and ll8 suites, host-dependent, and it left 2,928 files in its clone before (`docs/drafts/b150_landing_prep_20261222/PROOF_RECORD.md:65`, as item 59's list cites it). Not on this list.
- `scripts/diagnostics/e2e_walk_forward_selftest.py`: names no changed path (`/bin/grep -c`: 0); a self-test that loads every core with LightGBM and leaves `data/` behind (earlier proofs). Not on this list.

## Files that are not run

- Helpers that are hits of A but are not tests: `tests/attack_s418a/s418a_writes.py`, `tests/b123_d4_lock_probe.py`, `tests/fixtures/l5_fresh_process_probe.py`, `tests/fixtures/loop_replay/loop_harness.py`, `tests/fixtures/loop_replay/observer/sitecustomize.py`, `tests/fixtures/run4_pin_harness.py`, `tests/fixtures/run4_search_fixture.py`, `tests/fixtures/run4_routing_clean_control.py`, `tests/fixtures/run4_routing_search_control.py`, `tests/fixtures/run4_clean_control_69ca910.txt`, `tests/fixtures/run4_launch.sh` (started by other lines, or data).
- `tests/capture_run4_clean_control.py`, `tests/capture_run4_search_control.py` (capture a control from a named old commit, "run ONCE"), `tests/run4_prelaunch_provenance_check.py` (a dry-run provenance check of Run 4, not a test).
- The builders' and attackers' probes (`/tmp/lr54/…`, `/tmp/lo54-work`, l102a's, l115a's, l135a's and l148a's files): not in the repository.

## Known reds, to compare with BASE

- **The package's own files:** compare with the counts of "Needed first". `tests/test_practice_streams.py`: its `test_format_and_loader` needs CuPy (l115a: the builder's red there was the missing CuPy); run it on VM101. `tests/test_attack_s467a_b143_b144.py` needs git history (`53e19fc`).
- **Red on main by earlier records** (same text expected in BASE and NEW; from item 59's list, without item 54): `tests/test_loop_entry_replay.py` E09 and E28 (round A, VM101); `tests/test_registry_ll_register.py::test_ll_argv_behaviour` (item 9's SER8 proof); `tests/test_s172_run4_routing_patch.py` 25/26 (its fixture's `_StubDB` has no `select_step1_search`); `tests/attack_s299a/test_s299a_attacks.py` 7 (round A's list); `test_watcher_agent.py` (top level) 2 (round A's list); `tests/test_s172_admission_binding.py` 9 (round A's list); red in item 9's SER8 proof on BASE too: `tests/test_pwc_backup_stage3.py`, `tests/test_s172_resolved_execution_set.py` (host name), `tests/test_seed_domain_cursor_amendment.py`, `tests/test_step1_search_record_stage1.py` (CuPy; the clone's `daily3.json`); `tests/test_s172_d6_2_checkpoint_reconciliation.py` (round A's list, B161 BASE). Any of these not on the table above names no changed path and is not run for this landing.
- **Red only where the setting or machine in the notes is missing:** `tests/test_c13_audit_result_g.py` GA2 without `G_BASE_ROOT`; `tests/test_step23_auto_proof.py` off VM101; `tests/test_s172_phase6_p05_dataset_authority.py` (live dataset; the owner's harness).
- **What item 54 changes in ordinary runs, where a red would show it** (l148a point 5): a pinned or named-file Step 3 or 5 preflight now checks the named files (l135a NIT 1; the preflight files of "Needed first" 5), and a partial frozen set now reaches Steps 2-3 (l148a NIT 3; `tests/test_step23_auto_proof.py` and the `step23_endpoints` hits of A). A red there that is not in the BASE cache is item 54's.

Nothing here measures hit rate.
