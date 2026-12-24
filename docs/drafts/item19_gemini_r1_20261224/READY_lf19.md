BUILT: partly

## Prior record

The following search returned 30 matching paths (exit 0).

```sh
git grep -l -i -E '\b(B176|B183|B129|B193)\b|outcome-known-setup|seal-file setup|setup header' -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/
```

- **ALREADY RECORDED.** B176 specifies fresh setup and the header, B183 defines the exact header and records the K4 and O1 gaps, and B129 carries activation. See `docs/TODO_CONSOLIDATED.md:411,458,465` and the B183 Beta review Q1, Q5 and Q6.
- **ALREADY RECORDED.** The publisher's preflight dependency, O1, and four unbuilt parts were recorded in `inputs_launcher/pkg/READY_lh19.md`, “READY,” and measured in `inputs_launcher/attack/ATTACK_l023a_item19.md`, §§2 and 5.
- **NEW.** Fix-round implementation and replay of BREAK 1, GAP 1 and NITs 1–4, plus the standalone Package A proof. The report changes no ruling.
- **NOT CHECKED, outside the clone** — REV9, the exact upstream designs and owner records referenced by B176 and the prior READY, the older build inputs cited there, the host helper `~/tfm_proofs/capjob.sh`, the private repository and SER8 archives.

## Fix-round evidence

Base: `b7c5e937406c26d4aa9eed63fa8958b56e7a4204`. The first command `git rev-parse --short=7 HEAD` returned `b7c5e93` (exit 0). `git apply inputs_launcher/pkg/package_lh19.diff` exited 0. No hand refits were required.

| Point | Change and location | Proof |
| --- | --- | --- |
| 1 · BREAK 1 | Restored both arguments at the definition and caller in `scripts/outcome_known_backfill.py:149–159`. | Six-file comparison below and l023a A01–A02. |
| 2 · GAP 1 | `utils/outcome_known_setup_state.py:11–29` imports the header contract from `pool_contract` and defines the two layout inputs it needs locally. Importing it leaves the environment intact. | `test_import_preserves_unset_cuda_visibility` in a fresh interpreter (`tests/test_outcome_known_setup.py:245`) and l023a C15 after WATCHER import. |
| 3 · GAP 2 and 3 | The setup module docstring (:1–9) records the production call restriction and the WATCHER damage-detection gap. | l023a probe record and existing validator tests for damage and total loss. |
| 4 · NITs 1–4 | Missing `predictions/` says nothing was written. Invalid arguments and an unrepresentable UTC conversion raise one-line `SetupError` messages (`utils/outcome_known_setup_state.py:45–48,157–169,205–206`). The report starts with `BUILT: partly`. | `test_missing_predictions_reports_no_write`, `test_invalid_setup_inputs_write_nothing` (`tests/test_outcome_known_setup.py:261–282`) and l023a C02, C04 and C14. |
| 5 · Four unbuilt parts | See the cut table for locations, dependencies and safety. | Base K4 seams and WATCHER binder cited there, with l023a §2 as prior evidence. |
| 6 · Package A | The restored two-argument K4 readers and their two test files apply alone. | Standalone Package A red and green commands below. |

Synthetic source check, performed before execution. The three older attacks create files in `tmp_path` through `make` or `stream`, and pass those fixture paths to K4 (s439a :113–137,245–250, s445a :139–174,244–246, s450a :61–85,248–257). The K4 suite builds its root and arguments from `tmp_path` (:71–89 in the package), and the survey constructs its ledger and receipts and appends only under `tmp_path` (:45–66,71–96,136–150). The setup suite creates its practice root under `tmp_path` and calls the binder and append code directly (:30–39,172–218 in lh19). The l023a test creates its roots under `tmp_path` (:28–38,194–201,287–294) and its SIGKILL cases target only standalone synthetic publisher children (:178–201).

Each table entry invokes the named file with the following prefix. Log output is under `/tmp/lf19.rt1niU`. `P` is passed, `F` failed, `X` expected failure and `S` skipped.

```sh
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 19 \
  prlimit --as=6000000000:6000000000 -- python3 -B -m pytest \
  -p no:cacheprovider --tb=line -q -r fExX
```

| Test file | Main exit · counts | Main failing names | Fixed package exit · counts | Fixed package failing names |
| --- | --- | --- | --- | --- |
| `tests/attack_s439a/test_attack_s439a.py` | 0 · 172 P, 6 S | — | 0 · 172 P, 6 S | — |
| `tests/attack_s445a/test_attack_s445a.py` | 0 · 238 P, 2 X | — | 0 · 238 P, 2 X | — |
| `tests/attack_s450a/test_attack_s450a.py` | 1 · 1 F, 45 P, 4 X | `test_known_empty_seam_is_patched_only_by_tests` | 1 · 1 F, 45 P, 4 X | `test_known_empty_seam_is_patched_only_by_tests` |
| `tests/test_k4_outcome_known_backfill.py` | 0 · 75 P | — | 0 · 98 P | — |
| `tests/test_b183_reader_survey.py` | 0 · 11 P, 3 X | — | 0 · 16 P | — |
| `tests/test_outcome_known_setup.py` | 4 · 0 collected (file absent) | — | 0 · 88 P | — |

The s450a source scan walks the clone's Python files at :337–345. The untracked supplied l023a test contains `_is_known_empty` calls and replacements at :54–62, so the source scan fails on main and the fixed package. Its actual two-argument behavior probe at :348–357 passes after the fix. The main setup suite has no tracked file. With only that test file overlaid on main, collection failed for the absent module, as recorded below.

| Additional run | File | Exit · counts | Failure or scope |
| --- | --- | --- | --- |
| `main-overlay` | `tests/test_outcome_known_setup.py` | 2 · 1 error | Test-only overlay on main. `ImportError` importing the absent setup helper. |
| `a-red` | `tests/test_b183_reader_survey.py` | 1 · 6 F, 10 P | `test_S06_k4_header_only_is_known_empty[ledger]`, `test_S06_k4_header_only_is_known_empty[receipts]`, `test_S06_k4_header_only_is_known_empty[floor]`, `test_S07_k4_ledger_header_plus_records`, `test_S08_k4_receipts_header_plus_receipts`, `test_S09_k4_floor_log_header_plus_lines` |
| `red` | `tests/test_outcome_known_setup.py` | 1 · 8 F, 80 P | `test_import_preserves_unset_cuda_visibility`, `test_missing_predictions_reports_no_write`, `test_invalid_setup_inputs_write_nothing[root]`, `test_invalid_setup_inputs_write_nothing[stream]`, `test_invalid_setup_inputs_write_nothing[revision]`, `test_invalid_setup_inputs_write_nothing[owner]`, `test_invalid_setup_inputs_write_nothing[clock]`, `test_invalid_setup_inputs_write_nothing[utc-underflow]` |
| `attack-red` | `inputs_launcher/attack/test_l023a_built.py` | 1 · 9 F, 83 P, 10 S | `test_A01_known_empty_hook_keeps_its_two_argument_call`, `test_A02_existing_two_argument_replacement_still_works`, `test_C02_missing_argument_is_a_setup_refusal[stream]`, `test_C02_missing_argument_is_a_setup_refusal[revision]`, `test_C02_missing_argument_is_a_setup_refusal[owner]`, `test_C02_missing_argument_is_a_setup_refusal[now]`, `test_C04_no_draw_or_header_time_before_1000`, `test_C14_refusal_before_any_write_does_not_say_incomplete`, `test_C15_import_leaves_gpu_visibility_alone` |
| `a-green` | `tests/test_b183_reader_survey.py` | 0 · 16 P | Standalone Package A. |
| `a-green` | `tests/test_k4_outcome_known_backfill.py` | 0 · 98 P | Standalone Package A. |
| `attack-green` | `inputs_launcher/attack/test_l023a_built.py` | 0 · 92 P, 10 S | Fixed full package. Ten fault-injection parameters skip because the operation occurs once. |

For comparison, the imported lh19 package produced these counts before any edits.

| Test file | lh19 exit · counts | Failing test functions |
| --- | --- | --- |
| `test_attack_s439a.py` | 1 · 120 F, 52 P, 6 S | `test_unknown_input_refuses_and_changes_nothing`, `test_zero_byte_state_refuses`, `test_floor_log_lock_preflight`, `test_floor_log_lock_symlink_does_not_create_target`, `test_writers_own_torn_tail_closer`, `test_frontier_and_floor_lines`, `test_future_frontier_refuses`, `test_pointer_schema_is_validated`, `test_pointer_duplicate_keys_refuse`, `test_pacific_today_yesterday_tomorrow`, `test_sealer_blocks_until_k4_ends_and_floor_stays_before_its_target`, `test_seal_in_flight_before_k4_takes_lock`, `test_sigkill_between_dates_then_rerun_completes_without_duplicates`, `test_read_only_lock_excludes_append_sealed_same_inode`, `test_any_receipt_refuses`, `test_end_vs_unreceipted_seal_target`, `test_no_values_in_output_or_new_lines`, `test_cli_run_id_is_written_verbatim`, `test_second_run_writes_nothing_and_existing_line_kept`, `test_floor_log_line_checks`, `test_second_k4_blocks_while_first_holds_the_lock`, `test_unknown_state_refusal_carries_notice_preview_tag` |
| `test_attack_s445a.py` | 1 · 150 F, 88 P, 2 X | `test_break1_closer_only_file_is_not_known_empty`, `test_break2b_writer_closed_torn_record_hides_its_target`, `test_break2b_intact_target_refuses`, `test_gap1_non_writer_prefix_before_closer_refuses`, `test_gap1_writer_made_closer_shapes`, `test_closer_positions_held`, `test_zero_byte_every_combination_refuses_and_changes_nothing`, `test_gap2_decoy_ledger_inside_root_refuses`, `test_pointer_rewritten_between_reads`, `test_frontier_after_today_at_pacific_boundary_and_dst`, `test_sigkill_after_each_batch_then_seal_then_rerun`, `test_gap4_torn_floor_batch_blocks_k4_until_another_writer_closes_it`, `test_gap5_seam_refusal_after_writes_exits_2_with_lines_written`, `test_nit3_k4_waits_without_limit_on_a_held_ledger_lock`, `test_nit4_k4_runs_while_stage_release_lock_is_held`, `test_nit2_run_id_with_control_characters_is_written`, `test_skip_reason_holds_lock_content_is_not_read`, `test_round1_refusals_carry_no_values`, `test_path_spellings`, `test_valid_raw_utf8_ledger_record_is_accepted`, `test_non_ascii_utf8_line_in_receipts_or_log_refuses` |
| `test_attack_s450a.py` | 1 · 37 F, 9 P, 4 X | `test_gap_a_control_symlinked_dir_without_swap_is_closed`, `test_bad_registered_setting_refuses`, `test_nit_settings_symlink_is_followed`, `test_registered_setting_is_read_from_the_checkout_not_the_cwd`, `test_known_empty_seam_is_patched_only_by_tests`, `test_known_empty_default_is_false_in_a_fresh_interpreter` |
| `test_k4_outcome_known_backfill.py` | 0 · 98 P | — |
| `test_b183_reader_survey.py` | 0 · 16 P | — |
| `test_outcome_known_setup.py` | 0 · 80 P | — |

Parameterized lh19 case names are in the `original.*.log` files. The table groups them by test function.

| Planted fault or regression replay | Exercised by | Outcome |
| --- | --- | --- |
| Restore the main reader stub while keeping the new test expectations | Survey red replay S06–S09 | The six new or un-xfailed expectations fail on main readers and pass on Package A. |
| One-argument K4 hook and import-time visibility change | l023a A01–A02 and C15; new fresh-interpreter test | Fail on lh19 and pass after the fix. |
| Missing directory, missing metadata and UTC underflow | New setup tests and l023a C02, C04, C14 | Fail on lh19 and pass with a one-line `SetupError`; the fixtures confirm no bytes written. |
| Duplicate, malformed, misplaced, unclosed or torn-only header cases | K4 suite and l023a B02 | Rejected by readers. The closed approved header alone is the known-empty state. |
| Exclusive-create, link, unlink and sync failures, abrupt exits and concurrent writes | l023a C06–C08 and setup suite's sync/race cases | The tests verify that interrupted or modified sets fail validation and competing bytes survive. |

`git diff --check HEAD` scoped to the tracked implementation/test paths exited 0. In a clean export of the affected `b7c5e93` paths, `git apply --check --whitespace=error` exited 0 for the full patch and Package A alone. Applying lh19 and checking and applying the delta there also exited 0. Five `cmp` calls matched the delta result against the workspace. The standalone Package A tests ran with the two setup files absent. After applying the full patch in the clone, five more byte comparisons matched the verified export.

Tests ran one file at a time within the address-space cap. No memory kill was observed. These runs cover synthetic filesystem state only. They exercised no pipeline step, GPU, production data or network. The production call and activation limits are in READY.

## READY

Package A has no upstream dependency. Drafting the B129 activation handoff can start now. Executing that handoff depends on the command, the setup-required checks and their acceptance evidence.

Production code must not call `publish_initial_files` before the setup command and its evidence checks exist. After setup, the WATCHER route can miss damage until the setup-required check is built. A zero-byte ledger beside header-only receipts can bind fresh. The K4 readers can also accept intact headers alongside a missing completion record or a zero-byte lock. See the module docstring, `agents/watcher_loop.py:494–514` and l023a §5 GAP 2–3.

| Part | Out or kept | Exactly what and why | Location on today's base | Waits on | Safety while missing |
| --- | --- | --- | --- | --- | --- |
| K4 reader compatibility | Kept | Exact approved closed header on physical line 1; all later records go through the strict checks. | `scripts/outcome_known_backfill.py:149–172` | Nothing | Package A is independently usable. |
| Publication and durable records | Kept | Exclusive writes of four headed files and the intent and completion records. | New `utils/outcome_known_setup_state.py`; path conventions in `scripts/stage_release.py:84–92,113–118`. | Nothing for the helper itself | Production use requires preflight and writer exclusion. |
| Initial integrity validator | Kept | Local validation of paired records and intact initial headers. | New `utils/outcome_known_setup_state.py`; B183 matcher at `pool_contract.py:829`. | Nothing for the helper itself | Enforcement remains out. |
| Component tests | Kept | Synthetic integrity, interruption, first append, binder compatibility and K4 behavior, plus the fix-round cases. | Existing `tests/test_b183_reader_survey.py:164` and `tests/test_k4_outcome_known_backfill.py:68`; new `tests/test_outcome_known_setup.py`. | Nothing | Component coverage only. |
| Setup command and preflight | Out | Check-only default and explicit write, stream/root eligibility, full retained-evidence and open-cycle checks, writer exclusion and locked recheck, creation and parent sync for a missing `predictions/`. | New `scripts/outcome_known_setup.py`; base reference points `scripts/stage_release.py:113–135`, `agents/watcher_loop.py:677,1129`, `scripts/outcome_known_backfill.py:86–107`. | U7 closing line, U8 retained evidence / children state. U4 covers intake/floor integration in the prior READY. | Safe to carry the helper while production has no caller. |
| Setup-required check in loop binding and K4 | Out | Source of the setup requirement must survive total local loss. Use it under writer exclusion to enforce the validated layout and reject missing completion or any missing or truncated member, including O1. Cover existing and fresh bindings. | `agents/watcher_loop.py:494–514`; `scripts/outcome_known_backfill.py:307–325,375–378`. | U8 retained evidence; U4/U8 integration and layout seams identified in prior READY. | Unsafe to activate setup without it. |
| Command acceptance and practice | Out | Check-only/write, existing evidence and open cycles, locked recheck and writer races, interruption and recovery, O1 and total loss through binding and K4. | New command test file beside `tests/test_k4_outcome_known_backfill.py:308` (base CLI dry-run test at :280). | Setup command and guards, with U4 floor/intake, U7 closing and U8 evidence fixtures. | Acceptance remains unproved until exercised. |
| Activation handoff | Out | Record the registered root and stream, invocation, evidence inventory and writer exclusion, then one-time setup, K4 floor write and first intake or stage. | New `docs/drafts/m1_item19_setup_runbook/ACTIVATION.md`; checklist anchor `docs/TODO_CONSOLIDATED.md:411,458`, stage entry `scripts/stage_release.py:311`. | Nothing to draft. Execution follows the command, guards and practice above. | Existing streams continue. The handoff is needed before owner activation. |

The dependency column records the local seams and the prior READY's open integration questions. Item 45 could not be tied to a dependency in the supplied material or the checked documents. The exact U4/U7/U8 interfaces are **NOT CHECKED, outside the clone**.

Hand-landed paths: none. Proof files and logs are in `/tmp/lf19.rt1niU` and pytest temporary roots.

| Changed file | SHA-256 |
| --- | --- |
| `scripts/outcome_known_backfill.py` | `cdb2a4477b45be98b35fca0531bfa6b0ac07e76f40df121ce22aa9bad099aa48` |
| `tests/test_b183_reader_survey.py` | `33069b88921bc0a1654fdbdf59bf74fb7b9a716f5b8e453d89b7814cfea0648e` |
| `tests/test_k4_outcome_known_backfill.py` | `6c891689d38fba002564be500f1023f88c9706fa103670e938480c4d40be4cc2` |
| `tests/test_outcome_known_setup.py` | `7d7dc328990b45bb447dbd731305cc128c4f141dad1936a3a7756331b7c3a32c` |
| `utils/outcome_known_setup_state.py` | `9b3039ed3d53f3e04e69968ae8c9900dc73175a8d2d347b9cb56680a9dc3778f` |
| `docs/drafts/m1_item19_fix1_20261224/package_lf19.diff` | `b79a24c8fe6b499622b1e79fd04c9dfa45c0c67510a730272a567215a64f44b9` |
| `docs/drafts/m1_item19_fix1_20261224/delta_since_lh19.diff` | `2ae4f28ec57bcf041c5c4b791efa36f89feab61fc43e727c31957103aaef5726` |
| `docs/drafts/m1_item19_fix1_20261224/package_a_lf19.diff` | `28497a68185c0c57736021953627835a685960977281e565d441c5da067fd603` |

`SHA256SUMS` also records the report hash. Verify from the clone root with `sha256sum -c docs/drafts/m1_item19_fix1_20261224/SHA256SUMS`.
