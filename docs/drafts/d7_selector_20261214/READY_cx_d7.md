## Prior record

- `rg -n -i 'B153\b|proof.select|narrow proof|narrow-proof|planted dynamic|s368a' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*.md docs/PROPOSAL_*.md docs/CHAPTER_*.md docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` exited 0 with one matching line. The scope includes ruling requests under `docs/TB_RULING_*.md`.
- `rg -n -i 'proof.select|narrow proof|narrow-proof|planted dynamic|s368a' docs --glob '*.md' --glob '!exchange/**'` exited 0 with two matching lines. The second, `docs/drafts/step06_v1/ATTACK_STEP23_FAULTS_20261201.md:98`, discusses the Step 2/3 profile selector.
- **ALREADY RECORDED**. `docs/TODO_CONSOLIDATED.md:379` records B153 and the owner's 2026-12-12 and 2026-12-14 decisions. It cites the read-only s368a overlap check for its status of no selector code built anywhere. The hub and shared-path definitions are in that row and `CLAUDE.md:337-359`. The existing fresh-copy policy and core table are in `CLAUDE.md:334-364` and `docs/PROOF_CORE_LIST.md:3-28`.
- **NEW**. This package implements the selector and adds fixture-tree verification for B153.
- Search scope was the clone. The host, SER8 archives, private repository, separate s368a worktree, and out-of-repository project files were outside that scope.

## Owner rulings and scope

1. **Broad selector and READY suite list.** `scripts/proof_select.py:381-463` resolves local imports and walks imports in function and method bodies, branches and exception handlers. `scripts/proof_select.py:466-494` intersects the touched files' import closure with each test's closure, then combines the selected tests with the core table read at `scripts/proof_select.py:311-328`. The command in “Package proof” records the recommendation for this package. On a `NARROW` result, the `Suites to run` section or JSON `run` array is the suite list to put in READY (`scripts/proof_select.py:489-513`).
2. **Full proof for hub/shared paths.** The owner's seven entries and the paths from `CLAUDE.md:337-359` are encoded at `scripts/proof_select.py:18-37`. The selector applies them before opening Python sources and reports every matching rule (`scripts/proof_select.py:90-105,466-469`). The live optimizer output below records both matches.
3. **Periodic full proof on main.** The landing rule is one full proof after every third code-changing landing. Document-only and master-list-only landings do not count. The rule is recorded at `docs/TODO_CONSOLIDATED.md:379` and awaits the lead's workflow update.
4. **Planted dynamic call before use.** `tests/test_proof_select.py:149-191` plants loader calls in tests and their imports, including function-local, aliased and indirect calls. The dynamic mutant below demonstrates the suite rejects a selector that silently accepts a planted loader. The independent Claude attack is a separate pre-use check assigned to the lead by B153.

### Reading of the brief

- A Python change requires screening all candidate test closures for dependencies. If any of these closures contains an unresolved load, it could reach the touched code. The implementation uses the first deterministic unresolved witness for `FULL`. Test discovery uses `test_*.py` and `*_test.py` recursively under `tests/` (`scripts/proof_select.py:330-346,411-487)).
- A non-hub, non-shell, non-Python-only package uses the requested literal path search and the core table. Its result labels test hits as text matches. A mixed package applies both rules (`scripts/proof_select.py:466-513`).
- A process launch with an opaque command is treated as unresolved, since it could run Python or a shell script. A shell filename in a Python string is treated as a possible reference. Both choices can trigger full proof for code that has a harmless runtime target (`scripts/proof_select.py:248-297,427-434)). The external-module allow-list is based on the running Python's stdlib names and an explicit set of repository dependencies, independent of site packages (`scripts/proof_select.py:42-48`).
- The selector runs from the repository root. The diff readers retain the old path on deletions and both paths on moves for the policy check (`scripts/proof_select.py:117-193,516-548`). The brief assigns VM101 timing and the policy landing to the lead. That assignment sets this clone's scope where the older owner quote or B153 describe the overall build and landing.

## Verification

```text
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/d7-proof-20261214/base tests/test_proof_select.py
```

Exit 0. **66 passed in 2.57s**. The CLI tests use fixture trees inside pytest's temporary root. The Git fixture uses staged index and working-tree contents against tree objects (`tests/test_proof_select.py:308-328`). The no-execution fixture places raising statements in both analyzed files and verifies dependency selection still succeeds (`tests/test_proof_select.py:373-377`).

### Mutants

The command `python3 -I -B /tmp/d7-proof-20261214/run_mutants.py` exited 0 with **16/16 caught**. Each row ran an unchanged copy of `tests/test_proof_select.py` against a temporary selector with the indicated mutation. The per-mutant command was `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -q -p no:cacheprovider --basetemp=<mutant>/fixture tests/test_proof_select.py -k '<filter>'` from that mutant's temporary directory. Counts are failed/passed/deselected.

| Mutant | Test filter | Exit | Counts |
|---|---|---:|---:|
| Disable owner hub matching | `hub_and_shared_forms` | 1 | 7/4/55 |
| Disable shared-path matching | `hub_and_shared_forms` | 1 | 4/7/55 |
| Discard imports nested inside functions and methods | `broad_rule_and_reverse` | 1 | 1/0/65 |
| Skip relative from-imports | `relative_parent` | 1 | 1/0/65 |
| Skip submodule lookup for a from-import member | `dotted_and_from_imports` | 1 | 1/0/65 |
| Match only tests' direct dependencies | `broad_rule_and_reverse` | 1 | 1/0/65 |
| Empty the dynamic-loader set, allowing the planted importlib call | `dynamic_in_test_dependency` | 1 | 1/0/65 |
| Ignore subprocess execution checks | `dynamic_or_shell_construct and subprocess` | 1 | 5/0/61 |
| Ignore touched shell scripts and shell filename references | `unshared_touched_shell or (dynamic_or_shell_construct and pathlib)` | 1 | 2/0/64 |
| Accept unmapped absolute imports in the final lookup | `unmapped_import` | 1 | 4/2/60 |
| Discard non-Python text hits | `non_python_uses_text_match` | 1 | 1/0/65 |
| Drop old file paths from unified file headers | `from_diff_reads_add_delete` | 1 | 1/0/65 |
| Use the staged index instead of the working tree for `--from-git` | `from_git_uses_working_tree` | 1 | 1/0/65 |
| Drop the core suites from the run union | `non_python_uses_text_match` | 1 | 1/0/65 |
| Reverse the sorted touched-path order | `stable_order_and_touched` | 1 | 1/0/65 |
| Return success for tree-read errors | `cannot_read_tree` | 1 | 3/0/63 |

### Live selections

`python3 -I -B scripts/proof_select.py tests/test_ch14_diag_land_defaults.py` exited 0 with one reason.

```text
FULL
  tests/test_ch14_diag_land_defaults.py:85: subprocess.run with an unresolved command
```

`python3 -I -B scripts/proof_select.py scripts/beta_relay.py` exited 0 with one reason.

```text
FULL
  scripts/beta_relay.py:128: subprocess.Popen with an unresolved command
```

`python3 -I -B scripts/proof_select.py window_optimizer.py` exited 0 with two reasons.

```text
FULL
  window_optimizer.py: hub window_optimizer*.py
  window_optimizer.py: shared path window_optimizer.py
```

### Package proof

`python3 -I -B scripts/proof_select.py scripts/proof_select.py tests/test_proof_select.py docs/drafts/d7_selector_20261214/READY_cx_d7.md` exited 0 with one reason. Its conservative shell check sees a shell filename in the hub table. This package's proof recommendation is **FULL** (`scripts/proof_select.py:20,431-434)).

```text
FULL
  scripts/proof_select.py:20: shell script reference run_step3_full_scoring.sh
```

## Not done

- The independent Claude attack with a planted dynamic call and the lead's VM101 proof and timing remain pending. The reported live commands only ran the selector. None of those suites ran in this clone (`AGENTS.md:21-23`, `docs/TODO_CONSOLIDATED.md:379`).
- The lead and owner retain the `CLAUDE.md` Proof scope change, the project-instructions sentence, the B153 landing update, the third-code-landing cadence and the coordinated landing. The clone contract prohibits edits to `CLAUDE.md`, the master list and `AGENTS.md`, and prohibits commits and pushes (`AGENTS.md:17-23`).

## READY

Package baseline is `624ebf872cb84714c2142b3e65655eab797e6e1a` (`git rev-parse HEAD`, exit 0, one revision).

| Changed file | SHA-256 |
|---|---|
| `scripts/proof_select.py` | `9eac21e358e1f53f220ecfdefe85ebbe621df88e91901bec42249952444b814a` |
| `tests/test_proof_select.py` | `8a89c152e49de5a288a32310895944a675c3086ddf2e8f5cd8f4207452be9277` |
| `docs/drafts/d7_selector_20261214/READY_cx_d7.md` | Recorded in `SHA256SUMS_cx_d7` |
| `docs/drafts/d7_selector_20261214/package_cx_d7.diff` | Recorded in `SHA256SUMS_cx_d7` |
| `docs/drafts/d7_selector_20261214/SHA256SUMS_cx_d7` | Checksum manifest for the four files above |

The patch contains the selector, tests and this report against the starting commit. The package diff and checksum manifest are packaging artifacts. Including them in their own hashed payload would be self-referential. The clone-only `AGENTS.md` already differed in the initial `git status --short` (exit 0, one entry) and is outside the package under `AGENTS.md:3-4,19`.
