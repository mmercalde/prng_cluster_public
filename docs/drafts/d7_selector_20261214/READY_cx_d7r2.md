## Prior record

- `rg -n -i 'B153\b|proof.select|narrow proof|narrow-proof|s371a' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*.md docs/PROPOSAL_*.md docs/CHAPTER_*.md docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` exited 0 with one hit, B153. The ruling glob includes the ruling requests.
- **ALREADY RECORDED**. `docs/TODO_CONSOLIDATED.md:379` authorizes B153, defines the short proof and calls for an independent attack. `CLAUDE.md:337-359` supplies the shared paths, and `docs/PROOF_CORE_LIST.md:15-28` supplies the core suites. Round one's build and verification are at `docs/drafts/d7_selector_20261214/READY_cx_d7.md:1-94`. The seven BREAKs, six GAPs and two NITs are at `docs/drafts/d7_selector_20261214/ATTACK_s371a.md:35-143`.
- **CHANGES A RULING**. The owner's 2026-12-14 14:15 brief makes uncertainty a reason for FULL and replaces the round-one non-Python text match. **NEW**. The selector changes and regressions below implement that brief.
- The search covered this clone. The host, SER8 archives, private repository, outside project records and s371a's separate probe logs were outside the search.

## BREAKs and NITs

| Finding | Fix | Tests |
|---|---|---|
| 1 | `--from-git` includes non-ignored untracked files using `git ls-files --others --exclude-standard -z`. Tracked changes still come from the working tree against the supplied revision. `scripts/proof_select.py:260-276` | `test_git_includes_untracked_and_excludes_ignored`, `test_from_git_uses_working_tree_and_nul_delimited_paths`, `test_git_accepts_a_deleted_path` |
| 2 | The selector screens whole loader namespaces and process families, including OS exec and spawn, asyncio and zipimport. Every launch for which the executable or its behavior is unresolved gives FULL, even with literal arguments. `scripts/proof_select.py:68-77,296-308,377-406` | `test_attack_dynamic_reference` D07, D08, D09, D10, D13, D14, D15, D16, D34, D40, D41. `test_attack_dynamic_reference_in_dependency` D07m, D08m, D10m, D13m, D16m. `test_unknown_process_program` D19–D21. |
| 3 | The selector checks references and import bindings as well as direct calls. This catches module re-exports, indirect references, reflective lookups, tuple and default-argument bindings, and launchers passed to other functions. The reason names a source file and line. `scripts/proof_select.py:279-350,409-435,698-747` | `test_attack_dynamic_reference` D22, D23, D24, D25, D26, D32, D33. `test_attack_dynamic_reference_in_dependency` D32m. `test_attack_reexported_module_object` D39 and D39m. |
| 4 | String-target APIs report FULL with a source location. That includes pytest importorskip, mock patch and patch.object, and setattr/delattr string targets. `scripts/proof_select.py:438-461,715-721` | `test_attack_dynamic_reference` D29–D31, `test_attack_dynamic_reference_in_dependency` D29m and D30m, `test_unresolved_string_api_targets` |
| 5 | Markdown under `docs/`, including the master list, uses only the core suites for a docs-only package. Other non-Python files give FULL. This replaces round one's text matching. `scripts/proof_select.py:109-134,763-812` | `test_attack_non_python_files_require_full` N01–N03, `test_non_python_uses_owner_rule_and_core`, `test_master_list_uses_core_only` |
| 6 | Test closures include ancestor conftests and the dependencies of pytest plugins. Plugin declarations, `-p` options in pytest configuration or `PYTEST_ADDOPTS`, `PYTEST_PLUGINS` and the selector's repeatable `-p PLUGIN` all feed the closure. A session plugin can affect every test. Touching a conftest or registered plugin gives FULL. An unreadable declaration or configuration also gives FULL, including pytest TOML configuration on Python 3.10. `scripts/proof_select.py:132-134,595-695,733-744,773-806,839-840` | `test_attack_conftest_is_in_test_closure` I14, `test_attack_pytest_plugin_closure` I15 and four option sources, `test_attack_touched_conftest_requires_full` I17, `test_unresolved_pytest_plugins_require_full` |
| 7 | Diff paths handle CRLF, Git mnemonic prefixes and `diff -ru old/ new/`. The parser records deletions and rename sources. The selector returns rc 3 for any other missing touched path, including direct path arguments. `scripts/proof_select.py:137-257,267-276,849-870` | `test_attack_diff_path_normalization` F01–F03 and c/o, `test_attack_missing_paths_are_refused` N07 and three missing-path variants, `test_mnemonic_binary_and_combined_diff_paths`, `test_recursive_diff_reports_directory_entries`, `test_plain_diff_counts_old_path_on_delete` |
| 14 | A malformed or missing suite entry produces rc 3 with the table row number. The existing standalone landing diagnostic is explicitly accepted and its file must exist. `docs/PROOF_CORE_LIST.md:15`, `scripts/proof_select.py:47,481-508,763-767` | `test_core_list_rejects_invalid_row`, `test_invalid_core_row_is_refused_for_full_proof` |
| 15 | Basename globs work at any depth and a `PATCH_*` file naming a hub or shared file gives FULL. Both original lists stay intact. `scripts/proof_select.py:25-45,109-128` | `test_deep_hub_basename_and_named_patch_are_full`, `test_hub_patterns_are_anchored`, `test_hub_and_shared_forms` |

### Files newly matched by finding 15

A scan of `git ls-files -z` applied the revised path rules, excluded matches of the original path rules, and checked the rule tuples against the round-one snapshot. It exited 0 with 7 owner hub entries and 33 shared entries preserved, and the following seven newly matched files. The rule comparison is against `scripts/proof_select.py:25-45,101-128`. This reports policy matches. A file could already get FULL for a separate reason in its Python closure.

- `PATCH_incremental_output_window_optimizer.py`
- `PATCH_watcher_agent_file_validation_v1_1.py`
- `docs/window_optimizer_integration_final.py`
- `modules/window_optimizer.py`
- `scripts/walk_forward_gate.py`
- `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_apply.py`
- `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_io.py`

## Recorded GAPs

- **8** (`ATTACK_s371a.md:98`). Static imports after `sys.path` edits can resolve to the wrong file. BREAK fixes leave static search roots at the repository and importing directory. `scripts/proof_select.py:565-593`
- **9** (`ATTACK_s371a.md:103`). The attack counted 230 of 233 tests forcing FULL. This round made no cleanup or recount. BREAK 5 restricts core-only non-Python selection to Markdown under `docs/`. The Python example below still gives FULL. `scripts/proof_select.py:109-134,773-806`
- **10** (`ATTACK_s371a.md:111`). Discovery still covers `test_*.py` and `*_test.py` under `tests/`. BREAK 6 includes support files in those tests' closures. `scripts/proof_select.py:464-465,511-530,683-696`
- **11** (`ATTACK_s371a.md:118`). BREAK 2 covers unknown programs, including extensionless commands, `make` and `pytest`, in a recognized launcher. `scripts/proof_select.py:377-398`, `tests/test_proof_select.py:481-491`
- **12** (`ATTACK_s371a.md:122`). Reading Python as text and loading Python objects from pickle remain outside the dependency rule. BREAK 5 covers touched non-Python inputs except the Markdown rule. `scripts/proof_select.py:109-134,698-748`
- **13** (`ATTACK_s371a.md:126`). An empty input still produces a core-only NARROW result. BREAK 7 refuses missing paths in a nonempty touched set. `scripts/proof_select.py:255-257,849-870`

## Verification

- Before edits, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/d7-proof-20261214/r2-before tests/test_proof_select.py` exited 0 with **66 passed**.
- With this package, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/d7-proof-20261214/r2/suite tests/test_proof_select.py` exited 0 with **150 passed**, including the 66 cases carried forward. Two prior expectations follow the owner's changed policy. `test_non_python_uses_text_match_and_core` became `test_non_python_uses_owner_rule_and_core`, with JSON reporting FULL and Markdown reporting core only. The two former nested-glob NARROW assertions from `test_hub_patterns_are_anchored` now assert FULL in `test_deep_hub_basename_and_named_patch_are_full`. Path fixtures now create each touched path or explicitly show its deletion. The core fixture uses the real diagnostic path. `tests/test_proof_select.py:15-37,67-89,236-251,267-343,377-385,652-671,709-722`
- `python3 -I -B scripts/proof_select.py --json docs/TODO_CONSOLIDATED.md` exited 0 with NARROW, zero selected tests and 14 core suites in `run`. `python3 -I -B scripts/proof_select.py utils/__init__.py` exited 0 with FULL and one reason, `prng_registry.py:78: unresolved use of dynamic loader importlib.util`.

### Mutants

Counts are failed, passed and deselected. Each mutation ran the indicated test filter against one temporary selector copy. The runner used `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -q -p no:cacheprovider --basetemp=<mutant>/fixture tests/test_proof_select.py -k '<filter>'`.

The original Round 1 selector and suite were saved before edits. From that copy, `python3 -I -B /tmp/d7-proof-20261214/r2/run_round1_mutants.py` exited 0 with **16/16 caught**. Only the runner's scratch output directory changed.

| Original mutation | Test filter | Rc | Counts | Result |
|---|---|---:|---|---|
| Disable owner hubs | `hub_and_shared_forms` | 1 | 7/4/55 | Caught |
| Disable shared paths | `hub_and_shared_forms` | 1 | 4/7/55 | Caught |
| Skip function-local imports | `broad_rule_and_reverse` | 1 | 1/0/65 | Caught |
| Skip relative imports | `relative_parent` | 1 | 1/0/65 | Caught |
| Skip from-import submodule lookup | `dotted_and_from_imports` | 1 | 1/0/65 | Caught |
| Limit tests to direct dependencies | `broad_rule_and_reverse` | 1 | 1/0/65 | Caught |
| Empty the loader set | `dynamic_in_test_dependency` | 1 | 1/0/65 | Caught |
| Skip subprocess checks | `dynamic_or_shell_construct and subprocess` | 1 | 5/0/61 | Caught |
| Skip shell paths and references | `unshared_touched_shell or (dynamic_or_shell_construct and pathlib)` | 1 | 2/0/64 | Caught |
| Accept unmapped imports | `unmapped_import` | 1 | 4/2/60 | Caught |
| Drop non-Python text hits | `non_python_uses_text_match` | 1 | 1/0/65 | Caught |
| Drop old paths from unified headers | `from_diff_reads_add_delete` | 1 | 1/0/65 | Caught |
| Use Git's staged index for changes | `from_git_uses_working_tree` | 1 | 1/0/65 | Caught |
| Drop core suites from the run list | `non_python_uses_text_match` | 1 | 1/0/65 | Caught |
| Reverse touched path order | `stable_order_and_touched` | 1 | 1/0/65 | Caught |
| Return success on unreadable inputs | `cannot_read_tree` | 1 | 3/0/63 | Caught |

On the revised selector, `python3 -I -B /tmp/d7-proof-20261214/r2/run_mutants.py` exited 0 with **30/30 caught**. Fifteen mutations carry forward the round-one checks. The text-hit mutation applies only to the original selector because BREAK 5 removes that behavior. In the first revised run, the old-path mutation survived (rc 0, 0/1/148) because Git's deletion metadata still provided the old path. The added plain-diff regression exercises a deletion with only unified file headers. `tests/test_proof_select.py:639-643`

| Revised mutation | Test filter | Rc | Counts | Result |
|---|---|---:|---|---|
| Disable owner hubs | `hub_and_shared_forms` | 1 | 7/4/139 | Caught |
| Disable shared paths | `hub_and_shared_forms` | 1 | 4/7/139 | Caught |
| Skip function-local imports | `broad_rule_and_reverse` | 1 | 1/0/149 | Caught |
| Skip relative imports | `relative_parent` | 1 | 1/0/149 | Caught |
| Skip from-import submodule lookup | `dotted_and_from_imports` | 1 | 1/0/149 | Caught |
| Limit tests to direct dependencies | `broad_rule_and_reverse` | 1 | 1/0/149 | Caught |
| Disable the original dynamic loader check | `dynamic_in_test_dependency` | 1 | 1/0/149 | Caught |
| Skip subprocess checks | `dynamic_or_shell_construct and subprocess` | 1 | 5/0/145 | Caught |
| Skip shell paths and references | `unshared_touched_shell or (dynamic_or_shell_construct and pathlib)` | 1 | 2/0/148 | Caught |
| Accept unmapped imports | `unmapped_import` | 1 | 4/2/144 | Caught |
| Drop old paths from unified headers | `from_diff_reads_add_delete or plain_diff_counts_old_path` | 1 | 1/1/148 | Caught |
| Use Git's staged index for changes | `from_git_uses_working_tree` | 1 | 1/0/149 | Caught |
| Drop core suites from the run list | `non_python_uses_owner_rule_and_core` | 1 | 1/0/149 | Caught |
| Reverse touched path order | `stable_order_and_touched` | 1 | 1/0/149 | Caught |
| Return success on unreadable inputs | `cannot_read_tree` | 1 | 3/0/147 | Caught |
| 1. Omit non-ignored untracked files | `git_includes_untracked` | 1 | 1/0/149 | Caught |
| 2. Ignore the OS exec family | `attack_dynamic_reference and D13` | 1 | 2/0/148 | Caught |
| 2. Accept unknown programs | `unknown_process_program` | 1 | 3/0/147 | Caught |
| 3. Ignore a re-exported module object | `attack_reexported_module_object` | 1 | 2/0/148 | Caught |
| 4. Ignore string targets on monkeypatch | `attack_dynamic_reference and D31` | 1 | 1/0/149 | Caught |
| 5. Use narrow proof for data and config files | `attack_non_python_files` | 1 | 5/0/145 | Caught |
| 6. Omit ancestor conftests | `attack_conftest_is_in_test_closure` | 1 | 3/0/147 | Caught |
| 6. Ignore pytest_plugins declarations | `attack_pytest_plugin_closure and I15` | 1 | 1/0/149 | Caught |
| 6. Ignore pytest config plugin options | `attack_pytest_plugin_closure and ini` | 1 | 1/0/149 | Caught |
| 7. Retain CRLF carriage returns in paths | `attack_diff_path_normalization and F01` | 1 | 1/0/149 | Caught |
| 7. Retain mnemonic and recursive prefixes | `attack_diff_path_normalization and (F02 or F03)` | 1 | 2/0/148 | Caught |
| 7. Accept missing paths without a deletion | `attack_missing_paths` | 1 | 4/0/146 | Caught |
| 14. Accept missing core suite files | `core_list_rejects_invalid_row or invalid_core_row_is_refused` | 1 | 3/4/143 | Caught |
| 15. Restrict globs to their original directories | `deep_hub_basename_and_named_patch` | 1 | 5/2/143 | Caught |
| 15. Ignore PATCH files naming hubs | `deep_hub_basename_and_named_patch` | 1 | 2/5/143 | Caught |

### Package proof and scope

- `python3 -I -B scripts/proof_select.py scripts/proof_select.py tests/test_proof_select.py docs/drafts/d7_selector_20261214/READY_cx_d7r2.md` exited 0 with **FULL** and one reason, `scripts/proof_select.py:19: unmapped import tomllib`. This clone runs Python 3.10.12. The optional import is the Python 3.11+ TOML reader. `scripts/proof_select.py:18-21,657-662`
- `python3 -I -B scripts/proof_select.py --json --from-git 624ebf8` exited 0 with FULL, 10 touched paths and five path reasons. This included the untracked selector and test files and the untracked packaging artifacts in this clone. The packaging artifacts and the clone's local `AGENTS.md` drive that result. `scripts/proof_select.py:129-133,267-276`
- With a temporary index, `git read-tree 624ebf8` and `git apply --cached --check --whitespace=error-all package_cx_d7r2.diff` exited 0. `git apply --numstat` exited 0 with three paths. Applying the patch in an empty directory under `/tmp` exited 0, all three payload files matched by `cmp`, and the selector suite there exited 0 with 150 passed. `sha256sum -c docs/drafts/d7_selector_20261214/SHA256SUMS_cx_d7r2` exited 0 with four verified files.
- Verification ran the selector suite and selector commands. Core suite execution, full proof, VM101 timing and the independent attack on this revision remain for the lead. The round-one attack's fixture sources were unavailable in this clone. The new tests reconstruct the named probes from the written findings at `ATTACK_s371a.md:35-95`.
- All package files are additions to `624ebf872cb84714c2142b3e65655eab797e6e1a`. `git rev-parse HEAD` exited 0 with that one revision, and `git ls-tree --name-only 624ebf8 -- scripts/proof_select.py tests/test_proof_select.py docs/drafts/d7_selector_20261214/READY_cx_d7r2.md` exited 0 with zero paths.

## READY

| File | SHA-256 |
|---|---|
| `scripts/proof_select.py` | `20493c2ddbcd79597ff7860eaa498a28adda4094ae254a02bab26ae3bd31c046` |
| `tests/test_proof_select.py` | `6877a612074ab46452923656f5eb6c30e333252cb02446f726aec6b39ce2e299` |
| `docs/drafts/d7_selector_20261214/READY_cx_d7r2.md` | Recorded in `SHA256SUMS_cx_d7r2` |
| `docs/drafts/d7_selector_20261214/package_cx_d7r2.diff` | Recorded in `SHA256SUMS_cx_d7r2` |
| `docs/drafts/d7_selector_20261214/SHA256SUMS_cx_d7r2` | Manifest for the four files above |

The patch payload contains the selector, tests and this report. The report and patch digests are in the external manifest to avoid self-reference.
