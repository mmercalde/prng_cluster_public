## Prior record

- `rg -n -i 'B153\b|proof.select|narrow proof|narrow-proof|s371a|s374a|cx_d7r[23]' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*.md docs/TB_RULING_REQUEST_*.md docs/PROPOSAL_*.md docs/CHAPTER_*.md docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` exited 0 with one hit, B153.
- **ALREADY RECORDED**. B153 calls for the selector and an independent attack with a planted dynamic call (`docs/TODO_CONSOLIDATED.md:379`). The shared paths and core proof come from `CLAUDE.md:337` and `docs/PROOF_CORE_LIST.md:15`. The first build and attack are in `READY_cx_d7.md:9` and `ATTACK_s371a.md:30`. The second build and re-attack are in `READY_cx_d7r2.md:8` and `REATTACK_s374a.md:82` in this directory.
- **ALREADY RECORDED**. Findings A–F are in `REATTACK_s374a.md:126`. The owner's 2026-12-14 15:37 build brief authorizes the allow-list, path and Git changes, the six regressions and the diff exit-code fix. The 14:15 and 14:23 standing rulings remain the basis for the non-Python rule and uncertain analysis.
- **NEW**. This package implements the 15:37 ruling and records the suite, mutation and GAP 9 results. Searches covered this clone and the prior Codex scratch copies under `/tmp/d7-proof-20261214`. The host, SER8 archives, private repository and outside project records were outside the search.

## Findings A–F

| Finding | Change | Regression tests |
|---|---|---|
| A | External imports must match the short allow-list and its permitted members. Repo modules still follow the import graph. A same-named repo file alone cannot establish which copy of an unapproved standard-library module Python will use. Calls whose targets cannot be resolved, opaque attribute access, and access to builtins, loaders or globals give FULL with a source location. `scripts/proof_select.py:52`, `:320`, `:383`, `:415`, `:570`, `:715` | `test_reattack_code_loading_forms` covers E01–E10, E13–E18, E24, E26, E27, E31, E34 and E35. E22 is a held exec control. `test_reattack_code_loading_in_dependency` covers E02m, E09m, E13m, E14m and E26m. `test_external_import_outside_allow_list_requires_full`, `test_unresolved_calls_and_access_require_full`, `test_unsafe_stdlib_import_cannot_be_proven_by_same_named_repo_file`, `test_type_checking_guard_keeps_static_import` exercise imports without calls, indirect calls and access, and a static control. |
| B | All seven hub patterns are matched against the basename at any depth, including the shell hub. `scripts/proof_select.py:25`, `:111` | `test_hub_basenames_at_any_depth` covers H01–H05 and H09–H11 with their named paths. It also covers nested shell, glob and watcher-loop paths. |
| C | `--from-git` reads NUL-delimited `git ls-files -v -z` output. Lowercase tags mean assume-unchanged and `S` or `s` means skip-worktree. Any flagged entry gives FULL, rc 0, and names the file and its flags. `scripts/proof_select.py:269`, `:278`, `:912` | `test_git_hidden_index_flags_require_full` recreates C with a changed `lib/a.py`, tests each flag and both together, and first verifies that the unflagged change selects `tests/test_a.py`. `test_git_flags_alone_require_full_and_preserve_filename` covers an empty visible diff and a filename with a newline. |
| D | Hub names and the PATCH prefix are case-insensitive. The prefix accepts a hyphen or underscore. The PATCH target matcher also accepts omitted or hyphenated separators and the shortened miner and Step 3 stems from the finding. `scripts/proof_select.py:111` | `test_patch_prefix_and_hub_names_are_normalized` covers all named PATCH cases and the two lowercase watcher-dispatch examples. `test_hub_basenames_at_any_depth` covers `Scripts_Coordinator.py` and a case-varied glob. |
| E | Six focused tests exercise the separate guards for bare module references, `.get` and subscript lookups, unavailable TOML support, OS wildcard imports and opaque pytest options. The previous claim about TOML coverage was incorrect. `test_unresolved_pytest_plugins_require_full` covers a computed plugin declaration at `tests/test_proof_select.py:611`. The dedicated TOML test models the missing reader and ran on Python 3.10.12. `scripts/proof_select.py:415`, `:445`, `:603`, `:645`, `:661` | `test_bare_opaque_module_reference_requires_full`, `test_import_lookup_requires_full` (two cases), `test_unreadable_pytest_toml_requires_full`, `test_wildcard_os_import_requires_full`, `test_opaque_pytest_options_require_full`. |
| F | Malformed diff input reports the diff file and exits rc 3 with empty stdout. Direct argument errors still exit rc 2. `scripts/proof_select.py:182`, `:902`, `:921` | `test_invalid_diff_is_input_error` covers a non-diff file, a truncated hunk and a path that escapes the repo. `test_usage_error` covers direct argument errors. |

### External allow-list

Each entry below describes the surface the selector accepts. Unlisted Python modules, third-party packages, dynamic builtins and reflective lookups require FULL when the selector cannot resolve them from the repo. `scripts/proof_select.py:52`, `:320`, `:415`, `:596`

- `__future__` supplies compiler directives. Its admitted members request language features.
- `json` supplies data encoding and decoding. The admitted exports provide JSON codecs and errors, with no object construction by import name. Callback expressions are checked as source.
- `json.decoder` supplies the JSON decoder and its error type. Its implementation imports and loader metadata are excluded from the admitted surface.
- `math` supplies compiled numeric functions and constants. Only public names are accepted.
- `typing` is admitted only for `TYPE_CHECKING`, a boolean flag. Typing APIs that evaluate annotations are outside the admitted surface.

### GAP 9 recount and held cases

- `python3 -I -B /tmp/d7-proof-20261214/r3/recount.py /tmp/d7-proof-20261214/r3/baseline/scripts/proof_select.py scripts/proof_select.py` exited 0. It called each revision's discovery and checked each discovered test's closure separately from the clone root, with `PYTEST_ADDOPTS` and `PYTEST_PLUGINS` cleared. The same 233 test paths, including the selector suite, gave **232/233 FULL in round two** and **233/233 FULL in round three**. The former clean file, `tests/test_chapter2_content_gate.py`, now reports line 80, a call through the unapproved `os` import. This was a static count. `scripts/proof_select.py:516`, `:700`, `:803`
- `python3 -I -B scripts/proof_select.py --json docs/TODO_CONSOLIDATED.md` exited 0 with NARROW, zero selected tests and 14 core suites. The same command with `utils/__init__.py` or `apply_caps.py` exited 0 with FULL and one reason each. The reasons were `utils/survivor_loader.py:38` and `apply_caps.py:31`. No tests were executed by those selector calls.
- The round-two replay covers the held Git, dynamic reference, shell, path, config, core-list and non-Python fixtures. The planted exec check runs in `test_attack_dynamic_reference` and `test_attack_dynamic_reference_in_dependency` (D13/D13m), and in the direct E22 control. `tests/test_proof_select.py:467`, `:475`, `:831`
- The two GAP 8 `sys.path` collision forms now give FULL. The GAP 11 opaque command fixtures still give FULL. The GAP 12 reported source-reading and pickle forms give FULL under the new policy. `tests/test_proof_select.py:517`, `:903`, `:939`
- Discovery and empty input still follow their existing rules (GAPs 10 and 13). `scripts/proof_select.py:516`, `:267`, `:816`

## Verification

| Run | Exit | Count |
|---|---:|---|
| `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/d7-proof-20261214/r3/before tests/test_proof_select.py` on the incoming round-two files | 0 | 150 passed |
| Same command with `--basetemp=/tmp/d7-proof-20261214/r3/verified` on round three | 0 | 287 passed |

Two carried cases changed expectations under the new owner ruling. The former known-external test now expects FULL for its NumPy and pathlib fixture and also checks a separate allowed import and repo-package case. The former invalid-diff usage test now expects rc 3 and covers the truncated-hunk probe. Other carried expectations passed. `tests/test_proof_select.py:156`, `:374`

- With an index under `/tmp`, `git read-tree 624ebf8` and `git apply --cached --check --whitespace=error-all package_cx_d7r3.diff` exited 0. `git apply --numstat` exited 0 with three payload files. In a fresh directory under `/tmp`, `git apply --whitespace=error-all` and all three `cmp` checks exited 0, and the same selector suite there exited 0 with 287 passed. `sha256sum -c docs/drafts/d7_selector_20261214/SHA256SUMS_cx_d7r3` exited 0 with four verified files.
- `python3 -I -B scripts/proof_select.py --json --from-diff docs/drafts/d7_selector_20261214/package_cx_d7r3.diff` exited 0 with FULL, three touched paths and one reason at `scripts/proof_select.py:26`.

### Mutants

The historical runners used the original source and test snapshots with their scratch output redirected. The round-two source and test snapshots match the prior manifest. `sha256sum` exited 0 with two digests.

| Runner | Exit | Caught | Survived |
|---|---:|---:|---:|
| `python3 -I -B ../run_r1.py` in `/tmp/d7-proof-20261214/r3/r1` | 0 | 16 | 0 |
| `python3 -I -B ../run_r2.py` in `/tmp/d7-proof-20261214/r3/baseline` | 0 | 30 | 0 |
| `python3 -I -B /tmp/d7-proof-20261214/r3/run_r3.py` from the clone | 0 | 46 | 0 |

The round-three runner used isolated copies of the selector and its suite. It carried forward the 30 round-two mutations, including 15 carried from round one, and added 16. The round-one non-Python text-match mutation was rerun on its original snapshot because the owner removed that behavior in round two. The first port run exited 1 with 45/46 caught. Removing the monkeypatch string check still gave FULL under the unresolved-call guard. The focused test at `tests/test_proof_select.py:504` now checks the specific reason.

Every row below was caught with pytest rc 1. Counts are failed/passed/deselected. The runner used `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -q -p no:cacheprovider --basetemp=<scratch> tests/test_proof_select.py -k '<filter>'`.

| Mutation | Test filter | Counts |
|---|---|---|
| Disable hubs | `hub_and_shared_forms` | 7/4/276 |
| Disable shared paths | `hub_and_shared_forms` | 4/7/276 |
| Skip function-local imports | `broad_rule_and_reverse` | 1/0/286 |
| Skip relative imports | `relative_parent` | 1/0/286 |
| Skip from-import submodule lookup | `dotted_and_from_imports` | 1/0/286 |
| Limit reverse selection to direct dependencies | `broad_rule_and_reverse` | 1/0/286 |
| Admit importlib's dynamic import | `dynamic_in_test_dependency` | 1/0/286 |
| Admit subprocess launch calls | `dynamic_or_shell_construct and subprocess` | 5/0/282 |
| Skip shell paths and references | `unshared_touched_shell or (dynamic_or_shell_construct and pathlib)` | 2/0/285 |
| Accept unmapped imports | `unmapped_import` | 4/2/281 |
| Drop old diff paths | `from_diff_reads_add_delete or plain_diff_counts_old_path` | 1/1/285 |
| Use Git's staged index for touched paths | `from_git_uses_working_tree` | 1/0/286 |
| Drop the core suites from the run list | `non_python_uses_owner_rule_and_core` | 1/0/286 |
| Reverse touched-path order | `stable_order_and_touched` | 1/0/286 |
| Return success for unreadable input | `cannot_read_tree` | 3/0/284 |
| Omit non-ignored untracked files | `git_includes_untracked` | 1/0/286 |
| Admit OS exec and its interpreter binding | `attack_dynamic_reference and D13` | 2/0/285 |
| Drop the unresolved-program explanation | `unknown_process_program` | 3/0/284 |
| Admit a re-exported importlib module | `attack_reexported_module_object` | 2/0/285 |
| Drop the monkeypatch string-target check | `attack_dynamic_reference and D31 or monkeypatch_string_target` | 1/1/285 |
| Allow narrow proof for data and config | `attack_non_python_files` | 5/0/282 |
| Omit ancestor conftests | `attack_conftest_is_in_test_closure` | 3/0/284 |
| Omit plugin declarations | `attack_pytest_plugin_closure and I15` | 1/0/286 |
| Omit plugin config options | `attack_pytest_plugin_closure and ini` | 1/0/286 |
| Retain CRLF carriage returns | `attack_diff_path_normalization and F01` | 1/0/286 |
| Retain mnemonic and recursive prefixes | `attack_diff_path_normalization and (F02 or F03)` | 2/0/285 |
| Accept an unexplained missing path | `attack_missing_paths` | 4/0/283 |
| Accept missing core suites | `core_list_rejects_invalid_row or invalid_core_row_is_refused` | 3/4/280 |
| Anchor basename globs | `deep_hub_basename_and_named_patch` | 5/2/280 |
| Ignore PATCH files | `deep_hub_basename_and_named_patch` | 2/5/280 |
| A. Admit all standard-library modules | `external_import_outside_allow_list` | 32/1/254 |
| A. Ignore a reference to compile | `unresolved_calls_and_access` | 1/25/261 |
| A. Allow unresolved calls | `unresolved_calls_and_access` | 2/24/261 |
| A. Allow unresolved attributes | `unresolved_calls_and_access` | 1/25/261 |
| B. Restrict basename matching to globs | `hub_basenames_at_any_depth` | 11/2/274 |
| C. Ignore assume-unchanged | `git_hidden_index_flags` | 2/1/284 |
| C. Ignore skip-worktree | `git_hidden_index_flags or git_flags_alone` | 3/1/283 |
| D. Match hub and PATCH case literally | `hub_basenames_at_any_depth or patch_prefix_and_hub_names` | 8/16/263 |
| D. Require an underscore in the PATCH prefix | `patch_prefix_and_hub_names` | 2/9/276 |
| E. Drop the bare-module check | `bare_opaque_module_reference` | 4/0/283 |
| E. Drop the lookup via get | `import_lookup_requires_full` | 1/1/285 |
| E. Drop the lookup via subscript | `import_lookup_requires_full` | 1/1/285 |
| E. Skip unreadable TOML | `unreadable_pytest_toml` | 1/0/286 |
| E. Drop the wildcard check | `wildcard_os_import` | 1/0/286 |
| E. Drop pytest option refusal | `opaque_pytest_options` | 6/0/281 |
| F. Return usage status for malformed diffs | `invalid_diff_is_input_error` | 3/0/284 |

## Not done

- The s374a report names eight BREAK paths from H01–H11. It omits the inputs for H06–H08. The clone lacks the referenced s374a fixture log. This build covers the eight named paths and has separate controls covering all seven hub entries at depth. It cannot establish an exact replay of H06–H08. `REATTACK_s374a.md:158`, `:214`, `tests/test_proof_select.py:948`
- The independent Claude re-attack on Kamrui, pilot verdict, core or full proof, and narrow-proof timing are pending. This run executed the selector suite and its mutants. `AGENTS.md:21`, `docs/TODO_CONSOLIDATED.md:379`

## READY

`git rev-parse HEAD` exited 0 with one baseline, `624ebf872cb84714c2142b3e65655eab797e6e1a`. `git ls-tree --name-only 624ebf8 -- scripts/proof_select.py tests/test_proof_select.py docs/drafts/d7_selector_20261214/READY_cx_d7r3.md` exited 0 with zero paths. The patch adds exactly those three files.

| File | SHA-256 |
|---|---|
| `scripts/proof_select.py` | `01f834ea636920db36d8fe2c588fcb3d9e547f03f1b7d79f89315f53d42e1e56` |
| `tests/test_proof_select.py` | `a35c1d5e05488710eb9436e16a28ec3f1a4a4dd3d280a412a517c70cb82ddf05` |
| `docs/drafts/d7_selector_20261214/READY_cx_d7r3.md` | Recorded in `SHA256SUMS_cx_d7r3` |
| `docs/drafts/d7_selector_20261214/package_cx_d7r3.diff` | Recorded in `SHA256SUMS_cx_d7r3` |
| `docs/drafts/d7_selector_20261214/SHA256SUMS_cx_d7r3` | Manifest for the four files above |

The manifest holds the report and patch digests outside the payload to avoid self-reference.
