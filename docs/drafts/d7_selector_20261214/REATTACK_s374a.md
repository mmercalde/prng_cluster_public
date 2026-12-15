# REATTACK s374a: Codex's d7 fix round (cx-d7r2) on the proof selector

Attacker: a Claude agent that wrote none of the package. Worktree on main `624ebf8` (Kamrui) with
`package_cx_d7r2.diff` applied. Nothing committed, pushed, stashed or changed in refs. No GPU, ssh,
network or pipeline. CPU only, `nice -n 10`, `CUDA_VISIBLE_DEVICES=""`, TMPDIR and basetemp under
`/home/michael/tmp_s374a`. Probe scripts and logs are in `logs/s374a_probes/`, which is git-ignored
(`.gitignore:92`).

## Prior record

1. Searches run, from the worktree root:
   - `rg -n -i 'proof_select|proof.select|narrow proof|B153\b|s371a|s374a|cx_d7r2' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*.md docs/PROPOSAL_*.md docs/CHAPTER_*.md docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (rc 0, one hit).
   - `sed -n 330,362p CLAUDE.md` and `docs/PROOF_CORE_LIST.md` (whole file, 37 lines).
   - `ls logs/e2e_session/OWNER_RULING_*` filtered for d7. No file was found. The rulings quoted here come from the brief.
2. Documents that already decide or record the subject:
   - `docs/TODO_CONSOLIDATED.md:379`, row B153. It defines the selector and requires an attack, including a planted dynamic call, before use.
   - `CLAUDE.md:337-359` holds the shared-path list. `docs/PROOF_CORE_LIST.md:15-28` holds the core table.
   - Inputs, which are not in the repository: `~/d7r2_inputs/ATTACK_s371a.md`, `READY_cx_d7r2.md` and `cx_d7r2_brief.md`.
   - The owner rulings of 2026-12-14 14:15 and 14:23 are quoted in the brief.
3. Labels:
   - The re-attack itself is **ALREADY RECORDED** as required (B153; owner 14:15).
   - s371a findings 1-15 are **ALREADY RECORDED** (`ATTACK_s371a.md`). This report gives their status, not new findings.
   - Findings A-F below are **NEW**.
   - Finding B concerns the owner's 14:23 wording. Codex's brief narrowed that wording to hub globs (`cx_d7r2_brief.md` item 3). The report does **not** change a ruling. Which reading stands is for the owner to decide.
4. Not searched: the host outside this worktree, the SER8 archives, the private repository, and project files outside the repository. I read the s371a probe scripts in that agent's worktree (`20261214-133416-s371a/logs/s371a_probes/`) and copied them here.

## Inputs

- `sha256sum` of every file in `~/d7r2_inputs/` matches `SHA256SUMS_cx_d7r2` (diff `51cf082f…f81a`, READY `f123abdc…0681`).
- `d7proof_cx.tgz` is `07a10f9b…2ae2c`, which matches the brief.
- After `git apply`, `scripts/proof_select.py` is `20493c2d…c046` and `tests/test_proof_select.py` is `6877a612…e299`. Both match the manifest.
- Codex's saved round-1 selector, `r2/round1_selector.py`, is `9eac21e3…`. This is the file s371a attacked.

## Codex's numbers

- **Suite reproduced:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/venvs/torch/bin/python3 -B -m pytest -q -p no:cacheprovider --basetemp=… tests/test_proof_select.py` gave rc 0 and **150 passed** (`pytest_base.log`). This is the same count as READY. The system `python3` has no pytest, so I used the torch venv, which runs Python 3.10.12.
- **"Survived" in READY:** one place, the mutants section. "In the first revised run, the old-path mutation survived (rc 0, 0/1/148) because Git's deletion metadata still provided the old path." Codex then added `test_plain_diff_counts_old_path_on_delete`, and in my rerun the mutation is caught (`r1-diff`, 1/1/148). No mutant in Codex's final tables survives.

### Mutants (all logs in `logs/s374a_probes/mutants_*.log`; counts are failed/passed/deselected)

**Codex's 16 round-1 mutants:**

| Mutant | On the round-1 selector, as Codex ran it | Verbatim on the round-2 selector | Codex's round-2 port |
|---|---|---|---|
| hub | caught 7/4/55 | caught 7/4/139 | caught 7/4/139 |
| shared | caught 4/7/55 | caught 4/7/139 | caught 4/7/139 |
| local | caught 1/0/65 | caught 1/0/149 | caught 1/0/149 |
| relative | caught 1/0/65 | caught 1/0/149 | caught 1/0/149 |
| module_member | caught 1/0/65 | caught 1/0/149 | caught 1/0/149 |
| reverse | caught 1/0/65 | anchor gone | caught 1/0/149 |
| dynamic | caught 1/0/65 | caught 1/0/149 | caught 1/0/149 |
| process | caught 5/0/61 | anchor gone | caught 5/0/145 |
| shell | caught 2/0/64 | caught 2/0/148 | caught 2/0/148 |
| unmapped | caught 4/2/60 | caught 4/2/144 | caught 4/2/144 |
| text | caught 1/0/65 | anchor gone (behaviour removed by BREAK 5) | not ported, correctly |
| diff | caught 1/0/65 | anchor gone | caught 1/1/148 |
| git | caught 1/0/65 | anchor gone | caught 1/0/149 |
| core | caught 1/0/65 | rc 5, test name gone (0/0/150) | caught 1/0/149 |
| order | caught 1/0/65 | caught 1/0/149 | caught 1/0/149 |
| exit | caught 3/0/63 | caught 3/0/147 | caught 3/0/147 |

What the three columns show:
- **First column:** 16/16 caught on round 1 (`mutants_r1on1.log`).
- **Second column:** the same 16 text edits applied verbatim to round 2. 10 were caught. 5 could not be applied because the code they edit no longer exists. 1 ran no test because its test was renamed (`mutants_r1on2.log`). None of these 6 survived; they could not run.
- **Third column:** Codex's ports of the 15 that still apply. All are caught on round 2.

**Codex's round-2 mutants:** 30/30 caught, matching READY row for row (`mutants_r2on2.log`).

**My own mutants on round 2** (`own_mutants.py`, full suite each, `own_mutants.log`): 14 of 20 were caught. A 21st was an equivalent no-op and is not counted. These six survived:

| Surviving mutant (code removed) | Does the code work? (`survivor_behaviour.log`) |
|---|---|
| bare `os`/`posix`/`asyncio`/`sys` reference check (`reference_reason`, `scripts/proof_select.py:409`) | yes: `go(os)` → FULL |
| `.get('__import__')` check (`string_loader_reason`) | yes: FULL |
| `x['__import__']` subscript check (`reference_reason`) | yes: FULL |
| TOML on Python 3.10 → FULL (`scripts/proof_select.py:658`) | yes: FULL |
| `from os import *` → FULL | yes: FULL |
| pytest `-c`/`-o`/`@file` option → FULL | yes: FULL |

In each case the behaviour is right, but no test protects it. See finding E.

## The s371a findings, one by one

Fixture probes: `fixtures.py` (s371a's 86 probes, unchanged) gave 79 SAFE, 4 BREAK, 1 refused (rc 3) and 2 INFO (`fixtures.log`).

| s371a finding | Status | Evidence |
|---|---|---|
| 1 untracked files with `--from-git` | **HELD** | Fixture: an untracked `lib/new_untracked.py` is touched. An ignored file is not (`exitcodes2.log`). Live `--from-git 624ebf8` → FULL, with the 3 package files touched (`live.log`). See GAP C for flags that still hide changes. |
| 2 D07-D10, D13-D16, D34, D40, D41 and D07m/D08m/D10m/D13m/D16m | **HELD**, all FULL with file:line | `fixtures.log`. D13 is caught by `os.fork`. A direct `os.execv` with no fork (E22) is also FULL. |
| 3 aliases D22-D26, D32, D33, D39, D22m, D32m, D39m | **HELD** | `fixtures.log` |
| 4 D29-D31, D29m, D30m | **HELD** | `fixtures.log` |
| 5 N01-N03 and the owner's rule | **HELD** | N01-N06 → FULL. The owner-rule probes R01-R21 all answered as the rule says (`new_probes.log`): `.json`, `.sh`, `.cu`, `.yaml`, `.txt`, `docs/x.json`, `docs/x.txt`, `docs/x.MD`, `README.md`, `tests/README.md`, `CLAUDE.md`, `AGENTS.md`, `.pyi` and `Makefile` → FULL. `docs/x/y.md`, `docs/exchange/to_beta/r.md`, `docs/TODO_CONSOLIDATED.md` and `docs/PROOF_CORE_LIST.md` → core only. Live `docs/TODO_CONSOLIDATED.md` → NARROW, 0 tests, 14 core suites. |
| 6 I14/I15/I17 | **HELD** | I14 → NARROW with the test selected. I15 → FULL (touched plugin). I17 → FULL (touched conftest). |
| 7 F01-F03, N07 | **HELD** | F01-F03 → FULL (shared path). N07 `w/watcher_policies.json` → rc 3. A path that does not exist → rc 3 (`exitcodes2.log`). |
| 8 sys.path collisions (D37, D38) | still NARROW, recorded GAP | `fixtures.log`. Without a collision, `sys.path.append('lib'); import target` → FULL (E21). |
| 9 tests that force FULL | recorded GAP; **now 232 of 233** | `livecopy2.log`: only `tests/test_chapter2_content_gate.py` is clean. The round-2 screen is stricter than round 1's 230/233. No clean-up was done here. |
| 10 discovery | recorded GAP, unchanged | |
| 11 unknown programs D19-D21 | covered: FULL | `fixtures.log` |
| 12 source reading, pickle (D35, D36) | still NARROW, recorded GAP | `fixtures.log` |
| 13 empty input | still NARROW core-only, recorded GAP | F07. Also `--from-git` with no change (`exitcodes2.log`). |
| 14 NIT core-list rows | **HELD** | rc 3 naming the row for: renamed suite, non-test path, empty cell, extra text after the path, a directory named `test_dir.py`, an absolute path, a second table later in the file, an empty table. Hub packages are refused too. A symlinked test file and duplicate rows are accepted (`exitcodes2.log`). |
| 15 NIT hub globs, PATCH | **HELD for globs; partly open**, see B and D | `x/window_optimizer_foo.py`, `x/agents/walk_forward_gate_x.py` and the 7 live files READY lists → FULL. |

**The planted `os.execv` (case B6), live copy** (`livecopy2.log`, `livecopy3.log`):
- Setup: main + package. The 232 FULL-raising tests were replaced by one-line stubs instead of deleted, so the core-list rows still name real files. The stand-in for a cleaned tree is otherwise the same as s371a's.
- Touched `convert_survivors_to_binary.py`. Every case answers FULL, but from that file's own closure (`prng_registry.py:78: … importlib.util`), not from the plant. That run does not test the plant.
- Touched `apply_caps.py`, whose own closure is clean. With no plant: NARROW. With `os.execv(sys.executable, [sys.executable, "apply_caps.py"])` planted in `tests/test_chapter2_content_gate.py`: **FULL, reason `tests/test_chapter2_content_gate.py:834: os.execv names a Python or shell interpreter`**. The fork+execv form is also FULL. **HELD.**

**Hub list and shared list, entry by entry** (`lists.log`): `SHARED_PATHS` holds the 33 entries of `CLAUDE.md:337-359` in the same order, with none missing and none extra. `HUBS` equals the owner's 7 entries in the same order. Every entry matches itself.

**Package hygiene:**
- The diff has three `diff --git` sections: the selector, its test file and READY. All are new files.
- No `AGENTS.md`, `CLAUDE.md` or master-list change. No test outside `tests/test_proof_select.py` was touched, so no clean-up of the 230/233 was started.
- Exit codes match the contract: no args, `--help`, absolute path and `..` give 2. A missing diff file, a bad revision, a missing path, a bad core row and an empty core table give 3. See NIT F for malformed diffs.

**READY's "Recorded GAPs":**
- It names all six, s371a 8-13, one line each.
- What it says each fix covers is true as measured above. 11 is covered. 8, 10, 12 and 13 are not, and READY says so.
- For 9, READY says "no cleanup or recount". The recount is now 232/233.
- One coverage claim elsewhere in READY is not true; see finding E.

## New findings

Ratings follow s371a. **BREAK**: NARROW with a set that misses a test exercising a touched file, or a hub the owner's rule names. **GAP**: unsafe in principle, or needs an unusual input. **NIT**: minor.

### A. BREAK: code-loading and process APIs outside the screen still answer NARROW

- **Where:** `OPAQUE_MODULES`, `DYNAMIC_CALLS` and `PROCESS_PREFIXES` (`scripts/proof_select.py:58-77`) are still closed lists. `EXTERNAL` (`:56`) treats any other standard-library module as harmless.
- **Fixtures:** each form below, in `tests/test_x.py`, with `lib/target.py` touched, gave **NARROW, run = core only** (`new_probes.log`). I then ran each test for real under pytest with a marker in `lib/target.py`. **The touched file executed in every one** (`runtime_check.log`).
  - E01 `imp.load_source`
  - E02 `pydoc.locate`
  - E03 `unittest.defaultTestLoader.loadTestsFromName`
  - E04 `doctest.DocTestSuite('lib.target')`
  - E05 `timeit.timeit('import lib.target')`
  - E06 `cProfile.run('import …')`
  - E07 `trace.Trace().run('import …')`
  - E08 `types.FunctionType(compile(src))()`
  - E09 `globals()['__builtins__']['__imp'+'ort__']`
  - E10 `operator.itemgetter('__import__')(globals()['__builtins__'])`
  - E13 `type(json.__loader__)('t', path).load_module()`
  - E14 `asyncio` `loop.subprocess_exec`
  - E15 `distutils.spawn.spawn`
  - E16 `ctypes.CDLL(None).system`
  - E17 `ctypes.pythonapi.PyRun_SimpleString`
  - E18 `logging.config.dictConfig` with a `'()'` factory string
  - E24 `ProcessPoolExecutor().submit(pydoc.locate, …)`
  - E26 `os.environ['PYTHONBREAKPOINT']='lib.target.f'; breakpoint()`
  - E27 `test_x.__globals__['__builtins__'].get('__imp'+'ort__')`
  - E31 a `sys.meta_path` hook plus a loader class
  - E35 a `marshal` code object run through `FunctionType`
  - E34 `pdb.run('import …')` is also NARROW. It was not run, because it is interactive.
- **One module removed:** E02m, E09m, E13m, E14m and E26m, planted in `lib/mid.py`, also answer NARROW and miss the test, and the touched file executed (`runtime_check.log`).
- **Live copy** (stubbed, `apply_caps.py` touched, plant in `tests/test_chapter2_content_gate.py`): pydoc, imp, breakpoint, timeit, the globals string build, asyncio loop, unittest loader, compile+FunctionType, ctypes and ProcessPoolExecutor+pydoc all answer **NARROW and miss `tests/test_chapter2_content_gate.py`** (`livecopy3.log`). The plain `os.execv` is caught.
- **Why:** the owner's 14:15 rule is "when the selector cannot fully read something, the answer is FULL". The selector reads these files without trouble, but it does not know these calls load or run code. A list of known loaders will always miss one.
- **Fix direction** (for Codex; I did not fix it): invert the default. Allow a short list of standard-library modules known not to load code or start processes, and treat any other standard-library module, plus `compile`, `breakpoint`, `globals`/`__globals__` subscripts and `ctypes`, as FULL. Then re-measure GAP 9.
- **Exposure today:** the live tree hides this. 232 of 233 tests already force FULL, so every Python package gets FULL. It applies after any clean-up of those tests, and to any test that stays clean.

### B. BREAK (owner 14:23 as worded): a hub-named file outside the hub's folder answers NARROW unless the hub is a glob

- **Where:** `path_reasons` (`scripts/proof_select.py:120`) matches by basename only when the rule has a `*`.
- **Fixtures** (`new_probes.log` H01-H05, H09-H11): each of these answers NARROW, core only.
  - `tools/scripts_coordinator.py`
  - `backups/old/watcher_agent.py`
  - root `watcher_agent.py`
  - `x/utils/dataset_histories.py`
  - `archive/miner/range_miner_coordinator.py`
  - root `watcher_loop.py`, `dataset_histories.py`, `range_miner_coordinator.py`
- **Live tree:** two such files exist, `watcher_agent.py` and `backups/phase1_patch_20260127_194227/watcher_agent.py`. Both answer FULL today, but only from an unrelated line, `:316`/`:315` "shell script reference run_scorer_meta_optimizer.sh" (`live.log`, `livecopy2.log`). No hub rule is involved.
- **Reading of the rule:** the owner wrote "A hub-named file at any depth … gets FULL". Codex's brief gave glob examples only. Whether non-glob hub names count is for the owner to decide. The words cover them, and "when in doubt, full proof" points the same way.

### C. GAP: `--from-git` misses a change hidden by an index flag

- In a fixture repository (tree from `git write-tree`, no commit), `lib/a.py` was modified and then flagged `git update-index --assume-unchanged` or `--skip-worktree`.
- Result: `--from-git <tree>` → NARROW, core only, and `tests/test_a.py` is missed (`exitcodes2.log`). Without the flag, the same change selects `tests/test_a.py`.
- This needs a flag set on purpose. A refusal (rc 3) whenever `git ls-files -v` shows such flags would close it.

### D. GAP (owner to decide): PATCH and hub matching is exact in case and separator

These answer NARROW (`new_probes.log`):
- `PATCH_Watcher_Agent.py`, `PATCH_WINDOW_OPTIMIZER.py`
- lowercase `patch_watcher_agent.py`
- `PATCH-watcher_agent.py`, `PATCH_watcheragent.py`, `PATCH_scriptscoordinator.py`
- `PATCH_miner_coordinator.py`, `PATCH_step3_full_scoring.py`
- `Scripts_Coordinator.py`

On the live tree, lowercase `patch_watcher_dispatch.py` and `patch_watcher_dispatch_v1_1.py` exist. They name a shared path, not a hub. In the stubbed copy they answer NARROW (`livecopy2.log`); on the live tree they get FULL from GAP 9. Whether lowercase `patch_` and case variants count as "a PATCH_* file naming a hub" is the owner's call. "When in doubt, full proof" suggests matching case-insensitively.

### E. NIT: six fail-safe checks have no test; one READY claim is not met

- The six surviving mutants above are each a correct check with no test. Removing any of them leaves 150/150 passing.
- READY's row for finding 6 says unreadable pytest TOML on Python 3.10 is covered by `test_unresolved_pytest_plugins_require_full` (`tests/test_proof_select.py:578-584`). That test covers only a computed `pytest_plugins` declaration, and no test in the file mentions TOML.
- Removing the TOML refusal (`scripts/proof_select.py:658`) survives. The behaviour itself is right: FULL on Python 3.10.

### F. NIT: a malformed diff exits 2 (usage), not 3

- `--from-diff` on a non-diff file, or on a diff whose hunk is cut short, gives rc 2 with a usage message (`exitcodes2.log`).
- The input cannot be read, so rc 3 fits the contract better. Either way it is safe: no answer is printed.

## What held (summary)

- All seven s371a BREAKs, as probed, and both NITs.
- The owner's non-Python rule, all 21 forms tried.
- Globs at any depth, and PATCH names in the exact form.
- The CLAUDE.md list and the 7 hubs, unchanged.
- The planted `os.execv`, in the fixtures and in the live copy.
- Direct `os.execv`, `pty.fork`+execv, `multiprocessing`, `ProcessPoolExecutor` with `os.system`, `operator.attrgetter`/`methodcaller` on `importlib`/`sys.modules`, `getattr` chains with string building on `sys`, `__builtins__.get`, `types.ModuleType`+`exec`, `exec` of a code object, and shell scripts run by tests, including a script path built from parts. All FULL.
- Exit codes, core-row refusals, and the untracked-file fix.

## Not done

- No fixes. No core-suite or full-proof run. No VM101 timing. No hit-rate claim: this is proof tooling.
- E30 (`object.__subclasses__` loader) was a faulty probe; its test failed before loading anything. It is not counted.

## Probes (`logs/s374a_probes/`, git-ignored)

`fixtures.py`/`.log` (s371a's 86 probes); `new_probes.py`/`.log`/`_results.json` (91 new); `runtime_check.sh`/`.log`; `livecopy2.sh`/`.log`; `livecopy3.sh`/`.log`; `clean_r2.py`; `show.py`; `exitcodes2.sh`/`.log`; `live.log`; `lists.log`; `run_round1_mutants_r1on1.py`, `run_round1_mutants_r1on2.py`, `run_mutants_r2on2.py` (Codex's runners with only the scratch path changed, plus the soft-fail anchor check) and `mutants_*.log`; `own_mutants.py`/`.log`; `survivor_behaviour.py`/`.log`; `pytest_base.log`.

sha256 of this report above this line: `30ade63742cccbca61275540c254eae7823ecafbde9458164d873c3055483bea`
