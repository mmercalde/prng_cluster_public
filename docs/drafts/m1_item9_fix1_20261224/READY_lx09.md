BUILT: partly
## Prior record

Base: `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`. First command `git rev-parse --short=7 HEAD` exited 0 and printed `ebb6f68`.

- **ALREADY RECORDED**. B181 owns the mixed-read identity. B182 records case 1's raw errors under the owner's 2026-12-19 6:46 PM ruling. B184 records the F2 landing and limits. See `docs/TODO_CONSOLIDATED.md:486`, `:487`, `:489` and F2 limits L6–L8 at `docs/exchange/to_beta/X-F2-POINTER-READ_R1_ALPHA_REVIEW_REQUEST_pointer_read_once.md:64`.
- **ALREADY RECORDED**. The earlier build supplied the package and logged a launcher failure before pytest. The attack reported BREAK 0 and GAP-1. Gemini named the test gaps in Q5, requested the limit in Q3, and asked for execution evidence in Q6. See `inputs_launcher/pkg/READY_lb09.md:214`, `inputs_launcher/attack/ATTACK_l013a_item9.md:5` and `inputs_launcher/attack/X-M1-ITEM9_R1_GEMINI_REVIEW.md:54`, `:73`, `:88`.
- **ALREADY RECORDED**. The freeze binds size, digest and count to the version at run start. See `docs/DATASET_PUBLICATION_SCHEMA_v1.md:74`, `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:47` and `:82`, and `docs/CLAUDE_CODE_INSTRUCTIONS_PHASE_6_P0_5_IMPLEMENTATION.md:42`. The broader landing proof is recorded in `CLAUDE.md:425` and `docs/PROOF_CORE_LIST.md:17`.
- **NEW**. Round 1 adds focused tests and records the observed B182 boundary below.

Prior search exited 0 with 48 matches. Scope included the catalog, ruling requests, proposals, chapters, audits, consolidated list, backlog, leads and exchange.

```sh
rg -n 'B181|case 1.s raising|L7 |L8 ' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/{TODO_CONSOLIDATED,BACKLOG,LEADS}.md docs/exchange
```

NOT CHECKED, outside the clone: host and rig state, SER8 archives, private repository, original owner log, host memory wrapper and the attack's `compare_records_item9.py`. Proof and scratch folder: `/tmp/lx09-ebb6f68`. Pytest fixtures used temporary directories unless the existing suite set its own scratch root.

## Brief points

| Point | Result | Location and evidence |
| --- | --- | --- |
| 1. Size and digest | The same-inode test now has different-length and equal-length variants. A separate pointer test rejects the old length before reading, and a same-length altered target isolates digest refusal. | `tests/test_b181_dataset_single_read.py:123`, `:226`, `:248`. Faults 1, 2, 4 and 6 below. |
| 2. Exact messages | All three messages are reachable with separate fixtures. In the original after-open fixture the descriptor size matches before the hook, and the captured bytes match the manifest digest and count. The early size and count messages therefore cannot occur in that fixture, even when the post-read check is removed. | `miner/dataset_authority.py:658`, `:667`, `:684`; `tests/test_b181_dataset_single_read.py:202`, `:226`, `:264`. |
| 3. Limit | The two caller refusal blocks were exercised with the real resolver in both trees, using an unreadable synthetic file. | `window_optimizer.py:2641`, `agents/watcher_agent.py:2844`; eight asserted outcomes below. |
| 4. Pytest evidence | Whole-file pytest collected 81 cases across the three package test files. Additional reader outcomes and exclusions are below. | `run_suites` in the scratch folder and the test table. |
| 5. Faults | Seven single faults failed at the named test. The unmodified package passed the whole corrected file. | `mutate.py` in scratch and the fault table. |

## Cut table

| Part | Out or kept | Why |
| --- | --- | --- |
| lb09 authority and F2 test retargets | Kept | Applied by `git apply inputs_launcher/pkg/package_lb09.diff`, exit 0. No hand refits. |
| Same-inode equal size | Kept | The digest mutant fails on bytes of the same length. |
| Same-inode different size and specific pointer refusals | Kept | The post-read path-size fault and each removed pointer guard fail independently. |
| Unreadable pointer target | Kept as a limit | B182 ruling at `docs/TODO_CONSOLIDATED.md:487`. |
| Runtime edits in fix round 1, consolidated-list edit, FIFO rule changes | Out | This round is limited to the B181 test and its record. The prior FIFO limitation is recorded at `inputs_launcher/pkg/READY_lb09.md:27`. |
| Live and outside-clone proof | Out | The exclusions below cite their required inputs. |

## Planted faults

Each red ran in a fresh process with exactly one source replacement loaded into the real authority module in memory. The candidate test file was exercised from scratch before installing the correction in the clone. Each case collected one test. The full restored run collected 14 and passed all 14, exit 0. The original lb09 file passed 10 of 10, exit 0.

| # | Fault in `miner/dataset_authority.py` | Test | Red (exit, counts) |
| --- | --- | --- | --- |
| 1 | Use a new path size at line 951 | `test_same_inode_rewritten_after_read[different_size]` | 1, 1 failed |
| 2 | Hash from a reopened path at line 267 | `test_same_inode_rewritten_after_read[same_size]` | 1, 1 failed |
| 3 | Count from a reopened path at line 952 | `test_same_inode_rewritten_after_read[different_size]` | 1, 1 failed |
| 4 | Disable descriptor-size refusal at line 658 | `test_pointer_refuses_size_mismatch_before_read` | 1, 1 failed at read guard |
| 5 | Disable captured-size refusal at line 667 | `test_pointer_refuses_size_mismatch_after_open` | 1, 1 failed, did not raise |
| 6 | Disable digest refusal at line 673 | `test_pointer_refuses_digest_mismatch_at_equal_size` | 1, 1 failed, did not raise |
| 7 | Disable record-count refusal at line 684 | `test_pointer_refuses_record_count_mismatch` | 1, 1 failed, did not raise |

Fault 3's first setup attempt matched two sites and stopped at the single-site assertion before pytest. The corrected template matched only the explicit-path result field. Logs `red-*.log` contain the test results.

## Limit probe

`PYTHONPATH="$PWD" bash /tmp/lx09-ebb6f68/run /tmp/lx09-ebb6f68/limit.py /tmp/lx09-ebb6f68/base_authority.py` exited 0 with eight asserted outcomes. The probe executed the source statements of the two caller try/except blocks, using the real optimizer authority entry point and WATCHER freeze helper and synthetic caller state. It ran as uid 1000 and confirmed EACCES against a mode-000 fixture. Full application startup was outside the probe.

| Tree | Manifest size | Optimizer | WATCHER |
| --- | --- | --- | --- |
| BASE | Matching | Escaped `PermissionError` | Escaped `PermissionError` |
| BASE | Wrong | Parser refusal, exit 2 | `blocked_by=dataset_authority_p0_5` |
| Package | Matching | Escaped `PermissionError` | Escaped `PermissionError` |
| Package | Wrong | Escaped `PermissionError` | Escaped `PermissionError` |

## Tests

`bash /tmp/lx09-ebb6f68/run_suites <list>` executed `python3 -m pytest -o addopts= -p no:cacheprovider --tb=short -ra <file>` one file at a time, with GPU visibility disabled, bytecode and plugin autoload disabled, and a per-process virtual-memory limit of 5,859,375 KiB (6 GB). The table reports individual exits. The inherited limit is per process, so aggregate memory for subprocess suites was not measured. Logs are in the scratch folder.

| File under `tests/` | Exit | Collected | Outcome |
| --- | ---: | ---: | --- |
| `test_b181_dataset_single_read.py` | 0 | 14 | 14 passed |
| `attack_s440a/test_s440a_f2_attack2.py` | 0 | 28 | 27 passed, 1 xfailed |
| `test_f2_r3_lookup.py` | 0 | 39 | 39 passed |
| `test_f2_pointer_read_once.py` | 0 | 14 | 14 passed |
| `test_f2_r1_beside_pointer.py` | 0 | 55 | 55 passed |
| `test_f2_r2_check_error.py` | 1 | 55 | 1 failed, 54 passed |
| `test_u1_dataset_publication.py` | 0 | 52 | 52 passed |
| `test_dataset_release.py` | 0 | 40 | 40 passed |
| `test_make_run_cut.py` | 0 | 2 | 2 passed |
| `attack_s433a/test_s433a_f2_attack.py` | 0 | 25 | 25 passed |
| `test_u1_attack_s476a.py` | 0 | 115 | 113 passed, 2 xfailed |
| `test_u1_attack_s483a.py` | 0 | 29 | 29 passed |
| `test_u1_attack_s489a.py` | 0 | 71 | 71 passed |
| `test_dataset_histories.py` | 1 | 60 | 5 failed, 55 passed, 4 warnings |
| `test_chapter1_p0_corrections.py` | 5 | 0 | no tests ran |
| `test_seal_damaged_b133.py` | 0 | 56 | 56 passed |
| `test_stage_release_k3.py` | 0 | 13 | 13 passed |
| `test_preflight_cleanup_r1_fixes.py` | 5 | 0 | no tests ran |
| `test_flag_model_binding.py` | 1 | 60 | 16 failed, 44 passed |
| `test_watcher_applied_record.py` | 0 | 45 | 45 passed, 4 warnings |
| `test_watcher_fixes_r14_r15_r17_b21.py` | 0 | 33 | 33 passed, 4 warnings |
| `test_s172_resolved_execution_set.py` | 5 | 0 | no tests ran |
| `test_seed_domain_cursor_amendment.py` | 5 | 0 | no tests ran |
| `test_registry_ll_register.py` | 1 | 9 | 1 failed, 8 passed, 4 warnings |
| `test_staged_label_attack_s526a.py` | 0 | 20 | 17 passed, 3 xfailed |
| `test_step0_switches_item6c.py` | 5 | 0 | no tests ran |
| `test_step1_b123_published_trial_config.py` | 2 | 0 / 1 error | 1 error |
| `test_step1_search_record_stage1.py` | 5 | 0 | no tests ran |
| `test_pwc_backup_stage3.py` | 5 | 0 | no tests ran |
| `test_step5_old_vmap_guard.py` | 1 | 33 | 31 failed, 2 passed |
| `test_why_report_auto.py` | 5 | 0 | no tests ran |
| `test_loop_entry_replay.py` | 1 | 12 | 12 failed |
| `test_loop_wiring.py` | 1 | 10 | 10 failed |
| `test_discovery_boundary.py` | 5 | 0 | no tests ran |
| `test_hash_policy_b1_b6.py` | 1 | 12 | 12 failed |
| `test_stage_release_u3.py` | 0 | 41 | 41 passed |
| `test_watcher_b109_loopback.py` | 124 | 219 | No final pytest count (90 s timeout) |

The Unix-socket case in `test_f2_r2_check_error.py:100` failed at `bind` with EPERM. The same selection against the BASE authority module (`baseline.py <base_authority.py> 'tests/test_f2_r2_check_error.py::test_non_regular_named_file_refused_in_both_cases[socket]'`) collected 1 and failed at the same line, exit 1. `test_step1_b123_published_trial_config.py:26` failed collection on missing Optuna. See the individual logs for all other failures. The loop files attempted to create scratch at the default outside-clone path and hit a read-only filesystem (`tests/fixtures/loop_replay/loop_harness.py:34`), so those outcomes do not exercise the reader.

### Standalone runs after zero pytest collection

`PYTHONPATH="$PWD" bash /tmp/lx09-ebb6f68/run -u tests/<file>` used the same cap and CPU settings, with the timeout and any extra arguments noted below. Individual logs are named `script-<file>.log` or `final-<file>.log`.

| File | Exit | Reported outcome |
| --- | ---: | --- |
| `test_chapter1_p0_corrections.py` | 1 | Exited before summary at the missing CuPy import |
| `test_preflight_cleanup_r1_fixes.py` | 1 | 21/29. Hostname mismatch in execution-set checks |
| `test_s172_resolved_execution_set.py` | 1 | RESULT: FAIL. 13/34 green. Hostname mismatch appears in the failure log |
| `test_seed_domain_cursor_amendment.py` | 1 | Exited before summary at the missing CuPy import |
| `test_step0_switches_item6c.py` | 1 | 12/16 |
| `test_step1_search_record_stage1.py` | 1 | Exited before summary at the missing CuPy import |
| `test_pwc_backup_stage3.py` | 1 | Exited before summary. Stale source anchor and missing CuPy |
| `test_discovery_boundary.py` (S95A_SCRATCH set to scratch/discovery) | 1 | 13 PASS lines before the missing CuPy import stopped the run |
| `test_why_report_auto.py` (`--out <scratch>/why-out`) | 1 | Output path rejected at line 1562 before gates |
| `test_why_report_auto.py` retry (`--out data/lx09-why-report-fixture`) | 1 | FAIL (20/24 gates, 0 skipped, 17/21 mutants killed) |

### Reader inventory and exclusions

`rg -l '(^|[[:space:]])(import|from) .*dataset_authority' tests -g 'test*.py'` was used to identify direct importers and imports in embedded drivers. `test_stage_release_u3.py:84` was also run for its indirect authority reference.

- `tests/test_s172_phase6_p05_dataset_authority.py:143` follows the real alias. The live harness was excluded.
- `tests/test_step0_trse_repair.py:51` and `:2425` read the main tree. NOT CHECKED, outside the clone.
- The other test files found only by the broader text search were outside the direct-import set: `test_b35_step2_pin_default.py`, `test_b94_held_sidecar.py`, `test_grading_link.py`, `test_practice_streams.py`, `test_s172_phase4_coordinator.py`, `test_s172_threshold_propagation.py`, `test_step1_b123_d4_s424a_ofd.py`, `test_u5a_attack_s520a.py`, and `test_why_report_flags.py`. The broad search also found non-suite helpers, probes and fixtures under `tests/attack_s332a/`, `tests/attack_s418a/`, `tests/fixtures/`, `tests/phase6/` and `tests/{b123_d4_lock_probe,b123_d4_s434a_launch_helper,capture_run4_clean_control,run4_prelaunch_provenance_check}.py`.

## READY

- **B182 limit.** A case-1 pointer to an unreadable regular file with a wrong declared size raises a bare `PermissionError` past the refusal handlers in `window_optimizer.py:2641` and `agents/watcher_agent.py:2844`, a result already present with a matching size on the unpatched commit.
- **Patch verification.** `git apply --check` and `git apply` each succeeded against HEAD bytes for all affected paths. All four post-apply `cmp` commands exited 0. Reversing, checking and reapplying the delta also reproduced the corrected test byte for byte, exit 0.
- **Scope.** Fix round 1 changes only `tests/test_b181_dataset_single_read.py` in the package. No hand refits. Pre-existing `AGENTS.md` and launcher inputs are excluded from both patches. `BUILT: partly` records incomplete broader proof, including environment failures documented above.

### Hand-landed path

| File | HEAD SHA-256 | Package SHA-256 |
| --- | --- | --- |
| `miner/dataset_authority.py` | `3c2d853c2cb31e70aa87f9be837f6a8f54327b78542c19c7bdae63ad0c32e0fa` | `28f63220982db2d0d3ff2fec4c359be75ad73caba61800273de332d69ab3fc80` |

See `scripts/owner_land.py:85` and `scripts/gate12_parity_gate.py:179`.

### Changed file SHA-256

```text
28f63220982db2d0d3ff2fec4c359be75ad73caba61800273de332d69ab3fc80  miner/dataset_authority.py
933543ab713de07058ad9a5eba6b5ca6fb36d3593200c2894a9e0d9aeab80482  tests/attack_s440a/test_s440a_f2_attack2.py
0c8c808c7b21b63b2587ea57836babba6524efd3606e6dc390798593b3613f0e  tests/test_f2_r3_lookup.py
ad5e3c50f4f1eca8ab8cc72ad26b22162edb890409429e2e20de27bd5bd98374  tests/test_b181_dataset_single_read.py
0a8132a12ce5c318f07c65ce5298534afe8eea3d8ec5735810db65fc30f329d5  docs/drafts/m1_item9_fix1_20261224/package_lx09.diff
7881550eb2ddb04b3c3d3242491ab7bd3821bbb74ce7994e80d7baca3df43e5d  docs/drafts/m1_item9_fix1_20261224/delta_since_lb09.diff
```

The report hash is in `SHA256SUMS`. The checksum manifest does not hash itself.
