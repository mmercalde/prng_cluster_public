## Prior record

- B153 parked d7 and kept the fresh-copy and periodic full-proof rules. The checkout started at `b1dee158aa6b6729bf29e903028b273fc0d0cd87` (`git rev-parse HEAD`, exit 0). The clone-only `AGENTS.md` was already modified at startup (`git status --short`, exit 0). The d7 selector and test file were already present as untracked carry-ins. The B153 record is `docs/TODO_CONSOLIDATED.md:379`. The proof and hub rules are in `CLAUDE.md:332-368` and `docs/PROOF_CORE_LIST.md:3-28`.
- From the design directory, `sha256sum -c SHA256SUMS_d7b` exited 0 with one verified file. The full design SHA-256 is `f346409f8c4393de15d8369bd0ed455611d6b93e6432b1ba302fef2d3fbd9b80`. A Python check parsed the table at `DESIGN_d7b.md:101-110`, compared each SHA-256, and checked that the table and input directory had the same membership. It exited 0 with 6 of 6 matches.

| Verified input | SHA-256 |
| --- | --- |
| `inputs/lane.sh` | `e78cc06d04ccd34ba4b955993d1e7293e6ec290bdd9b5d8800693f4a8e484837` |
| `inputs/run_lanes.sh` | `41c69141b2a023ae3f6698190c793c7338df43b79e00b786b9e5202deedc1f9e` |
| `inputs/suite_list.txt` | `bfb33f980b3a8596b59419929e60335eecd1bad42b5832dad336042669f7dbed` |
| `inputs/suite_list_scripts.txt` | `a915f0251ccb021b903c671988ef106f87951975105805e29a65b240f005f465` |
| `inputs/summary_BASE.txt` | `b740e2dc2ff4a4867d2806829106ddda7569cb5d83cff34f2ba419373e7c49ae` |
| `inputs/summary_NEW.txt` | `40a6bd7ec1fad3e0a53d282e2a14676f595a4ec33725f51342f5f94846ab225a` |

## Implementation and coverage

| Design or owner rule | Code and fixture evidence |
| --- | --- |
| Recorder and startup, design lines 10–25 | `scripts/proof_recorder/sitecustomize.py:18-91` streams startup, audit hints and completion per Python image, re-registers after fork, and chains an existing site customization. `scripts/proof_record.py:207-404,487-518,546-605` follows and reconciles process/file syscalls, corroborates paths in the proof copy, and rejects incomplete evidence. `tests/test_proof_record.py:48-204` checks live Python startup, direct/delayed/cached imports, Python opens and mmap, CPU shared-library/native I/O and SQLite WAL/SHM creation. Synthetic kernel fixtures check cwd/dirfd, file-backed mappings, SQLite access paths, fork and exec through a shell, sanitized Python, unknown inherited descriptors, retargeting and missing frames. |
| Map and proof records, design lines 27–33 | `scripts/proof_record.py:67-91,121-205,608-679` keys by mode/path/args, normalizes targets and links, hashes raw artifacts and publishes only an unchanged qualifying main BASE proof. The manifest pin, ancestry, latest full proof, code-landing count and identity checks are at `scripts/proof_select_measured.py:231-266`. Timeouts, copy identity and partial inventory tests are at `tests/test_proof_record.py:207-259`. Artifact tampering and stale maps are tested at `tests/test_proof_select_measured.py:241-269`. |
| Snapshot and hub/shared overrides, selection steps 1–2 | `scripts/proof_select_measured.py:34-153,277-312` checks the committed BASE blobs/modes and clean index, applies the pinned package, checks exact changed paths and compares original and resolved names on both sides. Renames preserve separate old and new entries and can carry explicit pairing. At-depth, case-insensitive hub names and the recorded PATCH rules come from `scripts/proof_select.py:25-46,103-143`. Fixtures at `tests/test_proof_select_measured.py:160-192,202-228` cover overrides, a rename away from a hub name, symlink retarget/deletion/escape, an ignored addition, a mode edit and a hidden index flag. |
| Docs rule and largest answer, selection steps 3–4 | `scripts/proof_select_measured.py:277-335` selects the core for docs Markdown and the master list after hub/shared checks. Other non-Python paths get FULL. `tests/test_proof_select_measured.py:144-157` checks docs with a mapped reader, no reader, missing or stale map, and mixed packages that choose mapped suites and FULL respectively. |
| New-test exception, owner change 2 | `scripts/proof_select_measured.py:269-274,303-310,338-351,370-393` schedules a new ordinary or attack-directory Python test as a pytest invocation on each side and records the expected BASE absence. Both copies also run the mapped suites for the other changed paths. A conftest, tests initializer, pytest configuration or new non-test Python module gets FULL. `tests/test_proof_select_measured.py:106-141` verifies actual invocation receipts and the overrides, including a `[tool.pytest.ini_options]` change. |
| Measured lookup and core union, selection step 5 | `scripts/proof_select_measured.py:156-211,231-266,313-335` validates the invocation and core lists, links suites to recorded paths and refuses stale, uncovered and untrustworthy map inputs. `tests/test_proof_select_measured.py:175-199,231-269` covers aliases, missing entries, invalid core rows and map validation. Docs can use core-only even when lookup cannot use the map. |
| Paired verdicts and escalation, owner change 1 | `scripts/proof_record.py:407-475` captures structured counts and exact failure names and messages. `scripts/proof_select_measured.py:338-367,497-544` compares both copies and the recorded counts, records identical listed reds, emits an owner notice on an unlisted identical red, and schedules a full pair after a selected pair escalates. `tests/test_proof_select_measured.py:55-104` exercises NEW-only red, listed identical red, different NEW name or message, unlisted identical red and notice, map count drift, pair count drift and timeout. |
| Runner, shadow and calibration, build plan items 1–2 | `scripts/proof_select_measured.py:370-565` is the standalone runner entry point. It consumes the two reference formats (`inputs/lane.sh:13-60`), creates independent suite copies and runs BASE and NEW concurrently. Full execution with a shadow selection is the default. Calibration times ordinary, audit-only and repeated kernel-traced runs and compares outcomes and dependencies. Fixture wiring is checked at `tests/test_proof_select_measured.py:272-293`. The runner uses two copy lanes and fresh per-invocation copies. The reference lane scheduler's weighted token and memory deferrals are not integrated. |
| Residual risks, timing and independent attack, design lines 44–97 | Dependency lookup concerns file accesses exercised by the pinned inventory. A later change can add an unseen dependency to an already mapped file. A metadata-only consumer or an unread branch can remain invisible. See `DESIGN_d7b.md:44-53` and the lookup at `scripts/proof_select_measured.py:313-326`. The d2 timing remains the historical estimate at `DESIGN_d7b.md:55-79`. Live main timing, coverage rates, selected-vs-full comparisons and the independent Claude attack are pending. |

### Main-red data

`scripts/proof_main_reds.json:1-19` seeds one exact historical failure for `test_registry_ll_register.py::test_ll_argv_behaviour`, with file/line provenance from `docs/drafts/hash_policy_v1/land71/PROOF_HASH_LAND_71fc169_20261202.md:297-299`. Matching is by invocation and the whole set of failed checks and messages. A changed message leaves the historical entry inapplicable even when the suite name matches (`scripts/proof_select_measured.py:214-228,338-367`).

The search `git grep -in -E 'G-SCOPE.*(FAIL|RED)|(FAIL|RED).*G-SCOPE' HEAD -- docs tests` exited 0 with three text matches and zero records of the requested red with its exact message. The November admission-stall report records G-SCOPE PASS (`docs/CLAUDE_CODE_REPORT_MINER_ADMISSION_STALL.md:222-230`). The December input summaries stop before the script's inventory position and show pytest collection with zero tests (`inputs/summary_BASE.txt:113`, `inputs/summary_NEW.txt:116`, `inputs/suite_list_scripts.txt:46`, `DESIGN_d7b.md:59`). The admission-stall signature remains absent pending the December log. The benching report attributes its captured red to a different basetemp layout and records 30 passing in the standing invocation (`docs/drafts/hash_policy_v1/land71/PROOF_HASH_LAND_71fc169_20261202.md:336-338`).

### Pilot invocation

`python3 scripts/proof_select_measured.py CONFIG.json LOG_DIR` reads the two trusted lane inventories from `inventory`, with each input hash pinned in `inventory_sha256`. Set `base` to a standalone clean repository, `commit` to the exact HEAD object, `proof` to the proof ID, and `timeout` to the per-invocation seconds. `preserved` can name verified SHA-256s for files carried by clean exceptions. `expected` is keyed by the serialized JSON array `[mode,path,args]` and records any agreed count, skips, explicitly empty pytest companion, or script result contract. A script contract matches a total with named groups `count`, `failed` and optionally `skipped`, then matches each red's `check` and `message`. Unsupported or incomplete script output blocks map promotion. See `scripts/proof_select_measured.py:156-190,419-440` and `scripts/proof_record.py:407-475,651-679`.

Use `kind: main-full` for an unchanged main proof and `calibrate: true` for the calibration variants. The result returns a manifest pin for a qualifying BASE. For `kind: package`, specify `package.patch`, `package.sha256`, and the exact `package.paths` operation map (`A`, `D`, `M`, `T`), plus optional old/new `package.renames` pairs. To exercise Python selection after calibration, pass `--enable-narrow` and supply `measured_map` and the externally trusted `trusted_record`. That record pins `head`, `commit`, `proof`, `latest_full`, `code_landings`, `manifest_sha256` and the calibrated proof identity digest in `calibrated_identity`. The runner keeps raw per-suite artifacts and `proof.json` in the new log directory. See `scripts/proof_select_measured.py:136-153,231-266,395-565`. This build exercised the CLI help and a docs-only package on fixture copies. Main proof, calibrated shadow execution and enabling Python lookup on the live inventory are pending.

## Prior attack findings

| Attack | Disposition |
| --- | --- |
| s371a 2–4, 6, 8, 11–12 and s374a A | A covered import, dynamic loader, source read or child/native open is accounted for through its observed file path. This removes the static call-spelling and alias failures for exercised accesses. Replays of every loader form on a traced main proof remain pending. Native children and missing Python registration are checked in `scripts/proof_record.py:231-404,510-518`. Attack references `ATTACK_s371a.md:41-89,98-124` and `REATTACK_s374a.md:126-156` under `docs/drafts/d7_selector_20261214/`. |
| s371a 1, 5, 7, 13–15 and s374a B–F | The snapshot and policy code cover exact paths, non-Python rules, nested/case-folded hubs, ignored package inputs, index flags, invalid or empty packages and core-list rows. The legacy static-selector exit codes, its coverage gaps and hub separator variants are retained in the parked implementation. See `scripts/proof_select_measured.py:34-211,277-335,547-565`, `ATTACK_s371a.md:35-39,74-96,126-141` and `REATTACK_s374a.md:158-197`. |
| s371a 9–10 and s378a G6–G7 | A real collected invocation defines observed coverage and exact mode/path/args define its identity. Collection options and out-of-pattern cases are covered when the pinned inventory exercises them. A missing invocation remains invisible. Actual FULL rate and live collection parity are open. See `scripts/proof_select_measured.py:156-211,313-326`, `scripts/proof_record.py:453-475,651-679`, `ATTACK_s371a.md:103-116` and `REATTACK_s378a.md:149-160`. |
| s378a G1–G5 | The static `help` and re-export misses, test initializers and shadowed imports are closed for observed opens. G3 alias evidence covers target and link changes in the fixtures, with ambiguous or changing targets refusing eligibility. Startup replay of the exact attack probes remains pending. See `scripts/proof_record.py:121-205,487-518`, `tests/test_proof_select_measured.py:175-199` and `REATTACK_s378a.md:104-147`. |
| s378a N1–N3 | N1 and N2 concern the parked static allow-list and do not control d7b lookup. N3's separator variants still need an owner ruling. See `scripts/proof_select.py:111-143`, `scripts/proof_select_measured.py:277-335` and `REATTACK_s378a.md:162-176`. |

## Fixture and mutant results

Commands ran with `PYTHONDONTWRITEBYTECODE=1` and `CUDA_VISIBLE_DEVICES=''` in the clone. The kernel trace probe ran only `/bin/true`. Its exact flags were `strace -f -ttt -yy -x -s 65536 -o /tmp/d7b-ptrace-check -e trace=%file,%process,mmap,fchdir,recvmsg,recvmmsg,io_uring_setup,pivot_root,mount,setns,unshare -- /bin/true`. It returned exit 1 with a denied `PTRACE_TRACEME` and zero trace lines. Kernel reconciliation results below are fixture-based.

| Command | Exit | Final counts |
| --- | ---: | --- |
| `python3 -m pytest -q -p no:cacheprovider tests/test_proof_select.py` | 0 | 287 passed |
| `python3 -m pytest -q -p no:cacheprovider tests/test_proof_record.py` | 0 | 13 passed |
| `python3 -m pytest -q -p no:cacheprovider tests/test_proof_select_measured.py` | 0 | 19 passed |
| `python3 scripts/proof_select_measured.py --help` | 0 | 1 usage page |

One production mutation was applied per new test in an isolated copy under `/tmp`. Each row used `python3 -m pytest -q -p no:cacheprovider FILE::TEST`, first with the mutation and then with the original code restored. The name-or-message test checks the reason and rejects an owner notice in that case. An initial cardinality-only mutant still escalated through the unlisted-red fallback, so an assertion of FULL alone was insufficient (`tests/test_proof_select_measured.py:69-77`).

| Test | Production mutation | Red exit and count | Green exit and count |
| --- | --- | --- | --- |
| `tests/test_proof_record.py::test_live_bootstrap_direct_delayed_cached_and_data` | drop compile hints | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_record.py::test_kernel_native_and_descriptor_io` | discard mapped descriptor paths | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_record.py::test_live_cpu_native_and_sqlite_workload` | drop SQLite audit hints | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_record.py::test_traces_fork_nested_shell_and_exec` | omit exec image count | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_record.py::test_kernel_detects_sanitized_python_child` | allow Python without handshake | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_record.py::test_partial_kernel_log_blocks_recorder` | ignore fork children absent from trace | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_record.py::test_lost_event_blocks_recorder` | ignore audit event tally | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_record.py::test_unknown_inherited_mmap_blocks_recorder` | accept unknown mmap descriptors | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_record.py::test_alias_retarget_during_trace_blocks_recorder` | drop kernel and snapshot cross-check | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_record.py::test_timeout_is_explicit_and_kills_session` | misclassify timeout | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_record.py::test_concurrent_spools_are_identity_bound` | ignore audit copy identity | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_record.py::test_publish_is_all_or_nothing_and_invocation_keyed` | allow partial inventory | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_new_only_red_escalates` | ignore failures added to green BASE | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_listed_identical_red_is_main_red` | ignore known reds | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_listed_red_with_different_new_name_or_message_escalates` | compare failure cardinality only | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_unlisted_identical_red_escalates_and_notifies_owner` | omit owner notice | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_map_count_mismatch_escalates` | ignore map count | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_pair_count_mismatch_escalates_without_map_count` | ignore paired count drift | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_hang_escalates` | accept timeout without comparison | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_new_test_runs_in_both_and_base_missing_is_recorded` | remove added-test exception | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_new_config_initializer_and_non_test_modules_are_full` | allow new module without policy result | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_docs_master_and_mixed_packages_use_largest_policy` | send Markdown through the map | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_all_shared_and_hub_cases_and_rename_old_side` | omit hub and shared path policy | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_symlink_target_retarget_and_old_deletion_lookup` | discard resolved alias information | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_escaping_alias_cannot_get_narrow` | ignore unresolved snapshot aliases | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_missing_map_entry_independently_forces_full` | treat map miss as empty selection | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_package_exact_paths_keep_ignored_mode_and_bad_inventory` | ignore declared package paths | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_hidden_index_flags_block_snapshot` | ignore hidden index flags | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_invalid_core_rows_are_rejected` | ignore malformed core entries | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_map_provenance_rejects_stale_partial_or_altered_artifacts` | ignore periodic refresh | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_record.py::test_script_contract_requires_all_named_failures` | allow incomplete failure rows | 1, 1 failed | 0, 1 passed |
| `tests/test_proof_select_measured.py::test_runner_materializes_docs_and_executes_clean_copies` | run the full inventory for a narrow proof | 1, 1 failed | 0, 1 passed |

The mutation driver `PYTHONDONTWRITEBYTECODE=1 python3 /tmp/d7b_mutants.py` exited 0 with 32 of 32 targeted red/green pairs. The temporary directory and driver are local verification material.

## Open owner questions

1. Which repository record or saved log contains the 2026-12-14 admission-stall G-SCOPE check and verbatim failure text? The only tracked December evidence available here is the empty pytest invocation and the script inventory row referenced above.
2. Should the naming rule extend to the additional hub and PATCH separator variants in `docs/drafts/d7_selector_20261214/REATTACK_s378a.md:170-176`?
3. Which inventory and script result contracts should qualify the first main proof? The supplied d2 inventory has historical empty pytest rows, script entries with operand requirements, and partial script logs (`DESIGN_d7b.md:59`, `inputs/summary_BASE.txt:232-255`). Confirmation is needed on the maintained runner host and scheduler integration before a real calibration proof.

## READY

Fixture build ready for Team Alpha's independent attack. Live kernel coverage, a qualifying main map and timing are pending (`strace` probe exit 1, zero trace rows). No real full proof, pipeline, fleet or worker run was used for the 319 test passes above.

`package_cx_d7b.diff` is against `b1dee158aa6b6729bf29e903028b273fc0d0cd87`. It contains the 16 payload files below and this report. `package_cx_d7b.diff.sha256` records the SHA-256 of both the patch and complete report outside their own content so the digests are independently verifiable.

| File | SHA-256 |
| --- | --- |
| `scripts/proof_main_reds.json` | `524a7ec4dd78f755ee1138472d1a944c924586825fcf5d64e980cbaaa12f6cdc` |
| `scripts/proof_record.py` | `1b3eb5d2bfec2a39da3bd48de998a7e36b7ba5f268eeacacb6c04b8d54be2821` |
| `scripts/proof_recorder/sitecustomize.py` | `880e162cf388f60576e0a5077b6f3584025807f88a0f191d91a9876023f2dc1d` |
| `scripts/proof_select.py` | `01f834ea636920db36d8fe2c588fcb3d9e547f03f1b7d79f89315f53d42e1e56` |
| `scripts/proof_select_measured.py` | `7dbae5f19c572627fe0de431ea430dc638d6a9dd81dfe62c6658bd3178385a49` |
| `tests/test_proof_record.py` | `412be5d56491b3f6be3b31368fc6bf06d7594a6db723c3b77b5e1897da92dace` |
| `tests/test_proof_select.py` | `a35c1d5e05488710eb9436e16a28ec3f1a4a4dd3d280a412a517c70cb82ddf05` |
| `tests/test_proof_select_measured.py` | `051ad7dc8361829010835b47ccedc9e00facf7c1c16bf3a44acac610e5c5680e` |
| `docs/drafts/d7b_measured_selection_20261214/DESIGN_d7b.md` | `f346409f8c4393de15d8369bd0ed455611d6b93e6432b1ba302fef2d3fbd9b80` |
| `docs/drafts/d7b_measured_selection_20261214/SHA256SUMS_d7b` | `4728826f6425775959747dbe29c21c053a75d873a093266aed76a6db030c06fd` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/lane.sh` | `e78cc06d04ccd34ba4b955993d1e7293e6ec290bdd9b5d8800693f4a8e484837` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/run_lanes.sh` | `41c69141b2a023ae3f6698190c793c7338df43b79e00b786b9e5202deedc1f9e` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/suite_list.txt` | `bfb33f980b3a8596b59419929e60335eecd1bad42b5832dad336042669f7dbed` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/suite_list_scripts.txt` | `a915f0251ccb021b903c671988ef106f87951975105805e29a65b240f005f465` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/summary_BASE.txt` | `b740e2dc2ff4a4867d2806829106ddda7569cb5d83cff34f2ba419373e7c49ae` |
| `docs/drafts/d7b_measured_selection_20261214/inputs/summary_NEW.txt` | `40a6bd7ec1fad3e0a53d282e2a14676f595a4ec33725f51342f5f94846ab225a` |
