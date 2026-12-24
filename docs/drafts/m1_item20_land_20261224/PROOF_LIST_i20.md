# Proof list, M1 item 20 landing set (s752a)

Rule (`CLAUDE.md`, "API-credit agents", proof routine 1): every test file that imports or names a changed path, and every test file the package adds or changes, plus `docs/PROOF_CORE_LIST.md`, run in NEW only, using every core; NEW reds are compared against the cached BASE for the main commit, and a red not in the cache is rerun alone in both. `scripts/todo_landing_check.py` always runs in NEW, in a tree with real history. land_defaults does not run: neither Step 5 nor the landing path changes.

s752a ran none of these. Base: `c7f34e3`.

## How the list was made

Changed paths: `.gitignore`, `chapter_13_diagnostics.py`, `chapter_13_orchestrator.py`, `tests/test_c13_audit_result_g.py`, `tests/test_chapter13_previous_result.py` (new), `docs/TODO_CONSOLIDATED.md`, and the new record folder `docs/drafts/m1_item20_land_20261224/` (no test names it).

Command, at `c7f34e3`: `git ls-files | /bin/grep -E '(^|/)test_[^/]*\.(py|sh)$|_test\.py$'` (531 files), then `/bin/grep -lE <name>` over them for `chapter_13_diagnostics`, `chapter_13_orchestrator`, `\.gitignore`, `TODO_CONSOLIDATED`, `test_c13_audit_result_g`, `test_chapter13_previous_result`. **Limit:** a file that tests a changed path without such a name, or builds the name at run time, or is not named `test_*`, is not found by this.

## Machines (`CLAUDE.md` §3a)

- **VM101:** free memory stated before each job; a job starts only if its measured peak fits with 4 GB to spare; while a proof runs there, one agent (a read-only one may stay).
- **Kamrui:** `systemd-run --user --scope -p MemoryMax=4G`; at most four test jobs at a time across proof and agents; a new job only with 6 GB available; a job killed at the limit is told to the owner at once (file name and peak) and may be rerun on VM101 alone, never on the Kamrui with a higher limit.
- **SER8:** only in a fresh clone under `~/tfm_proofs/`, through `~/tfm_proofs/capjob.sh` (6 GB per job), at most two jobs, never two training suites together.

No peak was measured for any file below except the two package test files (s743a: highest 91 MB, Kamrui). For the others "any" means: Kamrui or SER8 under its cap, or VM101; a file that is killed at the cap goes to VM101 alone.

## A. Owed on VM101 (named by the item's record; Beta R1 Q10)

| File | Why | Machine |
|---|---|---|
| `tests/test_loop_entry_replay.py` | names `chapter_13_orchestrator` | **VM101** |
| `tests/test_loop_wiring.py` | names `chapter_13_orchestrator` | **VM101** |
| `tests/test_hash_fields_b7_b9_b10_b11.py` | names `chapter_13_diagnostics` | **VM101, alone** |

Beta asks that these show the comparisons were really reached on both sides, not only that they pass.

## B. Added or changed by the package

| File | Machine |
|---|---|
| `tests/test_chapter13_previous_result.py` (new; 89 passed, s743a and s748a) | Kamrui (peak 91 MB) or VM101 |
| `tests/test_c13_audit_result_g.py` (changed; 10 passed) | Kamrui or VM101 |

## C. Import or name a changed path

| File | Names | Machine |
|---|---|---|
| `tests/test_b161_sealed_write_back.py` | diagnostics, orchestrator, `test_c13_audit_result_g` | any |
| `tests/test_grading_link.py` | diagnostics, orchestrator | any |
| `tests/test_grading_code_gates.py` | diagnostics | any |
| `tests/test_outcome_known_k125.py` | diagnostics, orchestrator | any |
| `tests/test_practice_streams.py` | diagnostics | any |
| `tests/test_seal_damaged_b133.py` | diagnostics | any |
| `tests/test_stage_release_k3.py` | diagnostics | any |
| `tests/test_watcher_loop_lane_a.py` | diagnostics, orchestrator | any |
| `tests/test_b160_step1_run_identity.py` | orchestrator | any |
| `tests/test_b179_no_final_before_target.py` | orchestrator | any |
| `tests/test_e2e_vote_ll5.py` | orchestrator | any |
| `tests/test_ll6_inference_bundle.py` | orchestrator | any |
| `tests/test_ll7_signed_attribution.py` | orchestrator | any |
| `tests/attack_s386a/test_attack_s386a_b160.py` | orchestrator | any |
| `tests/attack_s388a/test_attack_s388a_b160.py` | orchestrator | any |
| `test_phase_8_soak.py` (repository root) | orchestrator | read it before running; s752a did not read it |
| `test_task_8_4.py` (repository root) | orchestrator | read it before running; s752a did not read it |
| `tests/test_s172_phase4_coordinator.py` | `.gitignore` | any; **gate 22 red in NEW while uncommitted (L16)** |
| `tests/test_gate12_cleantree_admission.py` | `.gitignore` | any; **`W-NO-WEAKENING` red in NEW while uncommitted (L16)** |
| `tests/test_s172_d6_1_flush_durability.py` | `.gitignore` | any |
| `tests/test_b156_proof_lane.py` | `.gitignore` | any |
| `tests/test_b156_proof_lane_attack_s480a.py` | `.gitignore` | any |
| `tests/test_observation_console_o1.py` | `.gitignore` | any |
| `tests/test_proof_select.py` | `.gitignore`, `TODO_CONSOLIDATED` | any |
| `tests/test_proof_select_measured.py` | `.gitignore`, `TODO_CONSOLIDATED` | any |
| `tests/attack_s387a/test_s387a_attacks.py` | `.gitignore` | any |
| `docs/drafts/d7b_measured_selection_20261214/attack_inputs/test_s387a_attacks.py` | `.gitignore` | a tracked copy under `docs/drafts/`; whether it runs is the finisher's call |
| `tests/test_beta_relay.py` | `.gitignore` | **an agent session under auto mode is refused commands that name the relay scripts** (s752a's own search was refused for that); run outside such a session |
| `tests/test_gemini_relay.py` | `.gitignore` | the same |
| `tests/test_b136_step5_all_families_failed.py` | `TODO_CONSOLIDATED` | any |
| `tests/test_s81b_stale_chunk_off.py` | `TODO_CONSOLIDATED` | any |
| `tests/test_selfplay_trend_record.py` | `TODO_CONSOLIDATED` | any |
| `tests/test_step3_stale_chunk_repro.py` | `TODO_CONSOLIDATED` | any |
| `tests/test_step6_open_items_h2_s5_a6.py` | `TODO_CONSOLIDATED` | any |
| `tests/test_todo_landing_check.py` | `TODO_CONSOLIDATED` | any |

## D. `docs/PROOF_CORE_LIST.md` (14 entries, as listed there on `c7f34e3`)

| Suite | Machine |
|---|---|
| `scripts/todo_landing_check.py` (`--base HEAD --include-untracked`) | NEW only, in a tree with real history (a `git archive` tree fails C3 on every hash) |
| `tests/test_why_report_flags.py` | any |
| `tests/test_switch_check.py` | any |
| `tests/test_registry_repair.py` | any |
| `tests/test_registry_ll_register.py` | any |
| `tests/test_b39_s149_no_alias_write.py` | any |
| `tests/test_b106_finalizer_alias_guard.py` | any |
| `tests/test_b107_trial_end_flush.py` | any |
| `tests/test_step23_auto_proof.py` | any |
| `tests/test_watcher_dispatch_nollm_notify.py` | any |
| `tests/test_watcher_retries_zero_r18.py` | any |
| `tests/test_benching_switch.py` | any |
| `tests/test_r19_score_carryover.py` | any |
| `tests/test_walk_forward_gate_core.py` | any |

Totals: A 3, B 2, C 35, D 14; 54 entries.
