# ATTACK s371a: the d7 proof selector (`scripts/proof_select.py`, Codex-built)

Attacker: a Claude agent that wrote none of the package. Worktree on main `624ebf8` with
`package_cx_d7.diff` applied. Nothing committed or pushed. No pipeline, GPU or ssh. CPU only, `nice -n 10`,
TMPDIR and basetemp under `/home/michael/s371a_scratch` (outside the worktree, not /tmp).

## Prior record

1. Searches run, from the worktree root:
   - `rg -n -i 'proof_select|proof.select|narrow proof|B153|s371a' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*.md docs/PROPOSAL_*.md docs/CHAPTER_*.md docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (exit 0, 2 lines).
   - `sed -n 330,365p CLAUDE.md` (the shared-path list), `docs/PROOF_CORE_LIST.md` (whole file, 37 lines).
2. Documents that already decide or record the subject:
   - `docs/TODO_CONSOLIDATED.md:379`, row B153: the owner's 2026-12-12 16:54 and 2026-12-14 09:28 and 10:11 rulings; the attack "including a planted dynamic call" is required before use.
   - `CLAUDE.md:337-359`: the shared-path list. `docs/PROOF_CORE_LIST.md`: the core table.
   - The other hit (`docs/exchange/to_beta/X-STEP23-BATCH_R1_ALPHA_REVIEW_REQUEST_code.md:181`) is a hash that contains `b153`. It is not related.
3. Labels: this attack is the check that B153 requires. It is **ALREADY RECORDED** as required, at `docs/TODO_CONSOLIDATED.md:379`. Every finding below is **NEW**. No finding **CHANGES A RULING**. The non-Python text match (finding 5) follows Codex's build brief. Whether it meets the owner's 10:11 definition is for the owner to decide.
4. Not searched: the host outside this worktree, the ser8 archives, the private repository, and project files that are not in the repository. I read `/home/michael/d7_inputs/` (READY, brief, diff, SHA256SUMS) only as inputs.

## Inputs and hashes

- `sha256sum /home/michael/d7_inputs/package_cx_d7.diff` = `b1ff36dedeaf6228dc31c1a19464a030a9834622b9a78a15db39410b1d93e326`. This matches `SHA256SUMS_cx_d7`.
- After `git apply`: `scripts/proof_select.py` `9eac21e3…4814a`, `tests/test_proof_select.py` `8a89c152…77`, `READY_cx_d7.md` `76b289f4…3300`. All three match `SHA256SUMS_cx_d7`.
- **Clone-only build contract:** `AGENTS.md` is not in the package. The diff has three `diff --git` sections: the selector, the tests and READY. The word `AGENTS.md` appears only in READY's prose (`package_cx_d7.diff:1038,1039,1053`), where it cites the clone contract's line numbers. Those citations point at a clone-only file, so they do not resolve on main.
- Package suite: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -q -p no:cacheprovider --basetemp=<scratch>/bt tests/test_proof_select.py` → rc 0, **66 passed**, the same count as READY (`logs/s371a_probes/pytest_base.log`).

## Verdict in one paragraph

The hub/shared list is complete and its globs work. Import resolution is sound for every static form I tried (16/16 SAFE). Exit codes follow the contract. **The selector can still answer NARROW with a set that misses a test that runs the touched file.** In fixture trees, 49 of 86 probes did this (`logs/s371a_probes/fixtures.log`). In a copy of the live tree, a planted `os.execv` of the touched script did it too. And on the live tree today, `--from-git HEAD` answers NARROW with only the core list for this very package, because the package's files are untracked. On the live tree as it stands, every **Python** package gets FULL: 230 of the 233 tests under `tests/` raise FULL on their own (finding 9). So the dynamic-form BREAKs are hidden today. They will show once those tests are cleaned up, and they already apply to every non-Python package and to `--from-git`.

## Findings

Ratings: **BREAK** = the selector answers NARROW and the set misses a test that exercises a touched file, or it misses a hub. **GAP** = unsafe in principle, or a contract hole that today needs an unusual tree or input. **NIT** = minor.
"Probe" = an id in `logs/s371a_probes/fixtures.py` (fixture trees, results in `fixtures.log`), or a named script.

### 1. BREAK: `--from-git` misses untracked files, so a new-file package gets NARROW with only the core list
- `scripts/proof_select.py:183-193` runs `git diff --name-only REV`, which never lists untracked files.
- Live, in this worktree after `git apply` (3 untracked entries): `--from-git HEAD` → rc 0, **NARROW**, empty selection, core list only (`logs/s371a_probes/live.log`). Run on its own paths, the same package answers FULL (READY "Package proof").
- Exit-code fixture: an untracked `lib/new_untracked.py` gives NARROW (`exitcodes.sh`).
- Fix direction: add `git ls-files --others --exclude-standard`, or refuse (rc 3) while untracked files exist.

### 2. BREAK: dynamic loaders and process launchers the screen does not know
- `DYNAMIC_CALLS`/`PROCESS_CALLS` at `scripts/proof_select.py:50-59` are a closed allow-list. Anything outside it passes as static.
- Each of the following, planted in the test, gives NARROW without the test:
  - `pkgutil.resolve_name` (D07)
  - `importlib.util.find_spec`+`module_from_spec` (D08)
  - `importlib.machinery.PathFinder` (D09)
  - `importlib.__import__` (D10)
  - `os.execv` (D13), `os.spawnv` (D14), `os.posix_spawn` (D15)
  - `asyncio.create_subprocess_exec` (D16)
  - `code.InteractiveInterpreter().runsource` (D34)
  - `zipimport` (D41)
  - `importlib.resources.files(pkg)` with the package `__init__` touched (D40)
- The same plants one module removed (test → `lib/mid.py` → plant) also miss: D07m, D08m, D10m, D13m, D16m.
- **Live-tree copy** (`logs/s371a_probes/livecopy.sh`, case B6): main + package, with the 230 FULL-raising tests removed as a stand-in for a cleaned-up tree. I planted `os.execv(sys.executable, [sys.executable, "convert_survivors_to_binary.py"])` in `tests/test_chapter2_content_gate.py` and touched `convert_survivors_to_binary.py`. Result: **NARROW**, selected `[test_prng_encoding.py, test_s172_phase5_d3_0_encoding_contract.py]`, and `test_chapter2_content_gate.py` is not in `run`.
- Case B3 planted `importlib.__import__` in `utils/survivor_loader.py`, a file reached from the touched file. It answered NARROW; the control `import_module` (B4) answered FULL. Nothing was missed there only because the closure intersection is broad.

### 3. BREAK: the name-binding analysis loses an alias
- `call_bindings` (`scripts/proof_select.py:210-245`) tracks only `Name = value` targets and import bindings. Each of these gives NARROW and misses the test:
  - tuple unpack `L, _ = importlib, 0; L.import_module(n)` (D22)
  - a default argument `def load(n, m=importlib)` (D23)
  - `sys.modules['importlib'].import_module` (D24)
  - `vars(builtins)['__import__']` (D25)
  - `builtins.__dict__.get('__import__')` (D26)
  - a local helper that only does `import importlib`, used as `helpers.importlib.import_module(n)` (D39, D39m)
  - `functools.partial(subprocess.run, …)` (D32, D32m)
  - `subprocess.run` passed as an argument (D33)
- Cause: the end-of-file "loader reference" sweep (`:446-452`) covers only `DYNAMIC_CALLS`, not `PROCESS_CALLS`, and never fires on a bare module name.
- Fix direction: treat any Load of a tracked *module* object (`importlib`, `builtins`, `subprocess`, `runpy`, `pkgutil`, `os` exec/spawn) that is not a direct attribute call as FULL.

### 4. BREAK: pytest and mock string loaders
- `pytest.importorskip('lib.target')` (D29, D29m), `mock.patch('lib.target.f')` (D30, D30m) and `monkeypatch.setattr('lib.target.f', …)` (D31) all import by string. Each gives NARROW and misses the test.
- A rough live grep finds 7 test files using one of these forms. They are grep hits; I did not verify each one.

### 5. BREAK (against the owner's definition; built as Codex's brief asked): non-Python touched files
- `scripts/proof_select.py:470-484`: a non-Python file is matched only by its full repo path, as a substring of a test file's text. No dynamic screen runs.
- Misses:
  - data read by imported code through `Path(__file__).parent / 'conf.json'` (N01)
  - a test that builds the path from parts (N02)
  - `pytest.ini` (N03)
  - `tests/conftest.py`, see finding 6
- READY states the text match as designed. The owner's 10:11 definition has no rule for non-Python files. Decision for the owner: keep the text match, or answer FULL for non-Python files that are neither docs nor the master list.

### 6. BREAK: `conftest.py` and pytest plugins are invisible
- Test closures never include `conftest.py` (`scripts/proof_select.py:330-346,456-463`).
- Misses:
  - a conftest that imports the touched code for a fixture (I14)
  - `pytest_plugins = ['lib.target']` (I15)
  - a touched `tests/conftest.py` with an autouse fixture: NARROW, core only (I17)
- Live today: no `conftest.py` in the tree, so this is latent. `tests/fixtures/wf_gate/blind/selfcheck/selfcheck_plugin.py` is run with `-p selfcheck_plugin`. It sits on a shared path (wf_gate), so it is FULL anyway.

### 7. BREAK: diff and path input forms that dodge the hub list
- **CRLF diff** (F01): the touched path becomes `watcher_policies.json\r` → NARROW, core only. `decode_diff_path` (`:108-114`) does not strip `\r`.
- **Mnemonic prefixes** `i/` `w/` (`diff.mnemonicPrefix=true`, F02) and **`diff -ru old/ new/`** (F03): the paths keep their prefix (`:117-124`) → a shared JSON or `agent_manifests/` gets NARROW.
- A path that does not exist is never checked: `w/watcher_policies.json` (N07) and `does/not/exist.json` (`exitcodes.sh`) both answer NARROW with rc 0.
- Python paths are protected by the missing-source FullProof (`:417-418`). Non-Python paths are not.
- Fix direction: refuse any touched path that is neither present in the tree nor deleted in the diff (rc 3), and strip `\r`.

### 8. GAP: `sys.path` edits followed by a plain import that resolves to the wrong file
- Imports are resolved only against the root and the importing file's directory (`:385-389`).
- `sys.path.insert(0,'lib'); import calendar` with `lib/calendar.py` touched is taken as stdlib (D37). `import target` resolves to a root `target.py` while `lib/target.py` is the one loaded (D38). Both give NARROW and miss the test.
- Needs a name collision. An unresolved name fails safe, as FULL.

### 9. GAP: on the live tree, every Python package answers FULL, so the narrow proof is never chosen
- `logs/s371a_probes/live2.log`: 230 of 233 tests raise FULL from their own closure. Typical causes:
  - `tests/attack2_item7/test_gate_core.py:22: unmapped import harness`
  - subprocess calls whose command is a variable
- The first such test is reported as the reason even when it is unrelated to the touched file. Example: `utils/__init__.py` → `FULL tests/attack2_item7/test_gate_core.py:22`.
- Under this selector, the "gate's narrow-proof time" the owner asked for (12-12 16:54) is the full-proof time for any Python package, until those tests are made resolvable. Only non-Python packages get NARROW today, and finding 5 applies to them.
- Not a safety break, but it decides whether the selector does anything.

### 10. GAP: test files outside the discovery rule
- Discovery is `tests/**/test_*.py|*_test.py` only (`:330-346`). Not seen:
  - `scripts/diagnostics/e2e_{step3,walk_forward,wf_retrain}_selftest.py`
  - 140 root-level `test_*.py` files
  - `tests/dry_run_s115.py`, `tests/run4_prelaunch_provenance_check.py`
- Whether those count as "tests" for the narrow proof is the owner's call. If any is run by a proof, the selector cannot pick it.

### 11. GAP: opaque process commands that pass the screen
- A list argv with no `.py`/`.sh` token and no interpreter name passes: an extensionless script (D19), `make check` (D20), `pytest -k …` (D21).
- `INTERPRETER` at `:68-71` does not include `pytest`, `make`, `env -S`, `coverage`, `torchrun` or `nohup ./x`. Same fix direction as finding 3: an unknown program name should mean FULL.

### 12. GAP: source-reading and pickle
- A test that `ast.parse`s or reads the touched `.py` as text (D35) gets NARROW without it. A live grep finds 56 test files that read or open a `.py` path; these are grep hits, not individually verified.
- `pickle.load` of an object whose class lives in the touched module (D36) also passes.

### 13. GAP: empty input answers NARROW with rc 0
- An empty `--from-diff` file (F07), or `--from-git` with no changes, gives NARROW with only the core list. This is an answer, but a wrong or empty diff file is indistinguishable from "nothing touched".
- Fix direction: rc 3 or an explicit `EMPTY`.

### 14. NIT: core-list rows are not validated
- `Repository.core` (`:311-328`) accepts any backticked first cell as a suite path. For example, `` `python3 scripts/x.py --self-test` `` comes out as a "suite" (`exitcodes.sh`). A renamed or deleted suite is listed silently.
- Format changes fail safe (rc 3): a bullet list, a missing file.

### 15. NIT: the hub globs cover what CLAUDE.md names, and nothing more
- These are not matched, as the text says:
  - `modules/window_optimizer.py`
  - `docs/window_optimizer_integration_final.py`
  - `PATCH_incremental_output_window_optimizer.py`
  - `scripts/walk_forward_gate.py`
  - `agent_manifests/window_optimizer.json` (matched by `agent_manifests/`)
- `window_optimizer*.py` also matches `window_optimizer_integration_final_INTEGRATED.py` (more FULL, safe). Whether `scripts/walk_forward_gate.py` belongs on the list is the owner's call.

## What held (SAFE)

- **Hub/shared list, entry by entry** (`live2.log`): all 33 entries in `CLAUDE.md:337-359` are present, with none missing and none extra. All 7 of the owner's entries are in `HUBS`. The rules match these live files:
  - `window_optimizer*.py`: 4 files
  - `agents/walk_forward_gate*.py`: 4 files
  - `miner/`: 9 files
  - `agent_manifests/`: 7 files
- Path forms: `./x`, `a//b` and `a/./b` normalise and match. A bare `miner` and `agent_manifests` match. Absolute paths and `..` get rc 2. Case variants do not match, which is correct on Linux.
- **Diff inputs that held:** binary-only header (F04), rename with spaces into `miner/` (F05), deletion (F06), combined diff (F08), and a header-like content line inside a counted hunk (F09, correct NARROW).
- **Dynamic forms caught:**
  - `import_module`, computed or aliased (D01, D02)
  - `getattr(builtins,'__import__')` (D03)
  - `spec_from_file_location` (D04), `runpy` (D05), `exec(open().read())` (D06)
  - subprocess with `sys.executable` + `.py` (D11), `python -m` (D12)
  - `os.popen` (D17), `os.system sh` (D18)
  - a lambda (D27) or decorator (D28)
  - a command held in a variable (D42), `bash -c` (D43)
- **Import forms:** all 16 SAFE. They cover relative imports two levels deep, from-package-submodule, a star import from a module, `try/except ImportError`, `TYPE_CHECKING`, class-body and function-local imports, an `__init__` chain, a namespace package, a circular import, a relative helper inside a tests package, and attribute access after a package import. A syntax error or non-UTF-8 source gives FULL (I12, I13).
- **Exit codes** (`exitcodes.sh`):
  - no arguments, `/abs`, `../`: 2
  - `--help`: 2 (READY treats help as a usage exit)
  - missing diff file, bad revision, missing or empty core list: 3
  - no case printed nothing with rc 0

## Live-tree cases from READY, checked by hand

1. `tests/test_ch14_diag_land_defaults.py` → FULL, `:85: subprocess.run with an unresolved command`. Matches READY. Line 85 is `subprocess.run(["git", "-C", str(REPO), *a], …)`, a git helper. The starred, non-constant items make the argv unresolved, so FULL is safe but overly conservative. A launch of `git` cannot run the touched code. This is one source of finding 9.
2. `scripts/beta_relay.py` → FULL, `:128: subprocess.Popen with an unresolved command`. Matches READY. Line 128 is `spawn(argv, …)`, whose argv is a parameter, so FULL is correct. Even without that line, finding 9 would make it FULL.
3. `window_optimizer.py` → FULL, hub `window_optimizer*.py` + shared `window_optimizer.py`. Matches READY.
4. Extra case: `convert_survivors_to_binary.py`. Its static edges are `utils/__init__.py`, `utils/prng_encoding.py` and `utils/run_finalizer.py` (`livecopy.log`). In the cleaned copy, the closure intersection selected `test_prng_encoding.py` and `test_s172_phase5_d3_0_encoding_contract.py`. I checked this by hand: the first shares `utils/prng_encoding.py`, and the second imports the file directly.

## Probes (git-ignored, `logs/s371a_probes/`)

`fixtures.py` + `fixtures.log` + `fixtures_results.json` (86 probes: 34 SAFE, 49 BREAK, 3 INFO), `live.sh`/`live.log`, `live2.py`/`live2.log`, `clean_tests.py`, `livecopy.sh`/`livecopy.log`, `exitcodes.sh`/`exitcodes.log`, `live_distcfg.json`, `pytest_base.log`.

Last run, after the report was written: `tests/test_proof_select.py` again, basetemp `<scratch>/bt2` → rc 0, **66 passed in 2.65s** (`logs/s371a_probes/pytest_final.log`).

## Not done

- No selector fixes. The attack only reports.
- No live example found for finding 5. `distributed_config.json` selected 34 tests by text. The one candidate I checked, `test_s50c_c5_c1.py`, uses a fake fleet config, so I did not count it.
- I did not run the core or full-proof suites. I did not time anything on VM101.
- Not measured: hit rate (this is proof tooling, not TFM output).
