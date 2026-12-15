# REATTACK s378a: Codex's last d7 round (cx-d7r3, allow-list) on the proof selector

Attacker: a Claude agent that wrote none of the package. Worktree on main `624ebf8` (Kamrui) with
`package_cx_d7r3.diff` applied. Nothing committed, pushed, stashed or changed in refs. No GPU, ssh,
network or pipeline. CPU only, `nice -n 10`, `CUDA_VISIBLE_DEVICES=""`, TMPDIR and basetemp under
`/home/michael/tmp_s378a`. Probes and logs are in `logs/s378a_probes/` (git-ignored, `.gitignore:92`).

## Prior record

1. Searches run, from the worktree root:
   - `rg -n -i 'proof_select|proof.select|narrow proof|B153\b|s371a|s374a|s378a|cx_d7r3' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*.md docs/TB_RULING_REQUEST_*.md docs/PROPOSAL_*.md docs/CHAPTER_*.md docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (rc 0, one hit: `docs/TODO_CONSOLIDATED.md:379`).
   - `ls logs/e2e_session/OWNER_RULING_*` filtered for d7: no file. The rulings quoted here come from the brief.
2. Documents that already decide or record the subject:
   - `docs/TODO_CONSOLIDATED.md:379`, row B153: the selector, and an attack with a planted dynamic call before it is used.
   - `CLAUDE.md:337-359` (shared list); `docs/PROOF_CORE_LIST.md` (core table).
   - Not in the repository: `~/d7r3_inputs/ATTACK_s371a.md` (findings 1-15), `REATTACK_s374a.md` (findings A-F), `READY_cx_d7r3.md`, `cx_d7r3_brief.md`. Owner rulings 2026-12-14 14:15, 14:23, 15:37 and 15:54 as quoted in the brief.
3. Labels:
   - This re-attack is **ALREADY RECORDED** as required (B153; owner 15:37/15:54).
   - s371a 1-15 and s374a A-F are **ALREADY RECORDED**; this report gives their status only.
   - Findings G1-G4 (BREAK), G5 (GAP) and N1-N3 (NIT) are **NEW**.
   - G6 is **ALREADY RECORDED** (s371a GAP 10) with two new forms. G7 is **ALREADY RECORDED** (s371a GAP 9) with a recount.
   - Nothing here **CHANGES A RULING**. N3 asks the owner how far "hub names" reaches (hyphen variants).
4. Not searched: the host outside this worktree, the SER8 archives, the private repository, project files outside the repository.

## Inputs

- `sha256sum` of every file in `~/d7r3_inputs/` matches `SHA256SUMS_cx_d7r3`: diff `ba4ca034f9f028c1…`, READY `c2ce311b…`, brief `511763ae…`, tgz `263485cb…`.
- After `git apply`: `scripts/proof_select.py` = `01f834ea…6e1a56`, `tests/test_proof_select.py` = `a35c1d5e…f82a05`. Both match the manifest.
- Codex's scratch `d7proof_cx_r3.tgz` unpacked under `/home/michael/tmp_s378a/cx/`. Snapshots: `r3/r1` selector `9eac21e3…` (round 1), `r3/baseline` selector `20493c2d…` (round 2), matching s374a.

## Codex's numbers reproduced?

**Yes.**
- Suite: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/venvs/torch/bin/python3 -B -m pytest -q -p no:cacheprovider --basetemp=… tests/test_proof_select.py` → **rc 0, 287 passed** (`pytest_base.log`). Python 3.10.12 (the system `python3` has no pytest).
- GAP 9: **233 of 233** tests force FULL (`recount3.log`), as READY says. See G7.
- READY's "survived" mention: `READY_cx_d7r3.md:59`, "The first port run exited 1 with 45/46 caught. Removing the monkeypatch string check still gave FULL under the unresolved-call guard." Codex then widened the filter to `tests/test_proof_select.py:504`. My verbatim run reproduces that survival with the old filter, and Codex's port is caught (table below). The table header at `READY:53` lists 0 survived in the final runs; that is true.

### Mutants (counts are failed/passed/deselected)

| Set | How run | Result | Log |
|---|---|---|---|
| Codex round 1 (16) | `run_r1.py` on the round-1 snapshot, scratch path changed only | **16/16 caught** | `mutants_cx_r1.log` |
| Codex round 2 (30) | `run_r2.py` on the round-2 snapshot | **30/30 caught** | `mutants_cx_r2.log` |
| Codex round 3 (46: 15 round-1 ports, 15 round-2, 16 new) | `run_r3.py` on round 3 | **46/46 caught** | `mutants_cx_r3.log` |
| Round 1, verbatim on round 3 | anchors checked softly | 7 caught; 8 anchors gone; 1 (`core`) ran no test (its test renamed, rc 5) | `mutants_verbatim_r1_on_r3.log` |
| Round 2, verbatim on round 3 | anchors checked softly | 22 applied: 21 caught, **1 survived** (`b4-ignore-monkeypatch-string`, `-k "attack_dynamic_reference and D31"`, 0/1/286); 8 anchors gone | `mutants_verbatim_r2_on_r3.log` |
| My own, full suite each | `own_mutants3.py` | 12 tried: 9 caught, **2 survived**, 1 invalid (indentation error, all 287 failed; not counted) | `own_mutants3.log` |

The verbatim `b4` survivor is the same one READY:59 describes; Codex's port with the wider filter is caught (1/1/285). The round-3 rows for every fix are caught: A (4 rows), B (11/2/274), C (2/1/284, 3/1/283), D (8/16/263, 2/9/276), E (six rows), F (3/0/284).

My two survivors (both full suite, 287 passed):
- Removing the reflective-attribute check (`scripts/proof_select.py:419-420`). The check is load-bearing: with it, `type(mid.json.__loader__)` → FULL; without it, `mid.json.__loader__` → NARROW. See N1.
- Adding `getattr` and `open` to `SAFE_BUILTIN_CALLS` (`:63`). The other guards still stop the forms I tried, so the impact is low. See N2.

## The allow-list, line by line (`scripts/proof_select.py:52-62`)

| Module (admitted members) | Safe by itself? | Safe through a repo re-export? | Evidence |
|---|---|---|---|
| `__future__` (9 feature names) | yes | yes: the module defines `_Feature` objects and imports nothing | reading of the module; no probe reached code |
| `json` (`decoder, dump, dumps, load, loads, JSONDecodeError, JSONDecoder, JSONEncoder`) | yes for direct use: `json.decoder.scanner`, `decoder.re…` and `import json.tool` all → FULL (A03-A05) | **no**: `json` imports `codecs`, which exposes `builtins`. `mid.json.codecs.builtins.exec('import lib.target')` → NARROW, and the touched file ran (R01, R03, R04) | `s378a_new.log` |
| `json.decoder` (`JSONDecodeError, JSONDecoder`) | yes (A04) | the chain I tried (`mid.decoder.re.enum.sys…`) needs an attribute on a call result, which is FULL (A02); not shown unsafe | `s378a_more.log` |
| `math` (any public name) | yes: compiled functions; `math.__loader__` → FULL (A06) | yes: no submodules | `s378a_more.log` |
| `typing` (`TYPE_CHECKING` only) | yes: `typing.get_type_hints` → FULL (A12). Note that a bare `import typing` is admitted (members are empty) | **no**: `max([mid.typing.sys.modules.get('importlib')], key=mid.typing.operator.methodcaller('import_module', 'lib.target'))` → NARROW, and the touched file ran (A01) | `s378a_more.log` |
| Callbacks into allowed modules (`json.loads(…, parse_constant=help)`) | **no**: the callback is not checked when it is a bare builtin name. A11 imports a repo module named `NaN` | n/a | `s378a_more.log` A11 |
| Stdlib not on the list (`string`) | FULL (A09) | | |
| Third-party (`numpy`, `torch`, `optuna`) | FULL, "unmapped import" (A07, A08). Third-party names are not admitted at all. A repo file with the same name is taken as the module (A10). None exists in the live tree: the only overlap between the venv's site-packages names and repo top-level names is `tests` (already known, B110). This is safe today. | | `s378a_more.log` |
| `pytest` | FULL, "unmapped import pytest" (fixture I14). This is the main reason for G7. | | `fixtures.log` |

## s371a and s374a findings, again

Fixture probes: `fixtures.py` (s371a's 86) → 83 SAFE, 0 BREAK, 1 refused (N07, rc 3, as before), 2 INFO (F07, F09) (`fixtures.log`). `new_probes.py` (s374a's 91) → **91 SAFE, 0 BREAK** (`new_probes.log`).

| Finding | Status | Evidence |
|---|---|---|
| s371a 1 untracked files | **HELD** | Live `--from-git 624ebf8` → FULL with the package files touched. |
| s371a 2, 3, 4 dynamic loaders, aliases, string loaders | **HELD** | `fixtures.log` (D-series all FULL with file:line) |
| s371a 5 non-Python owner rule | **HELD** | R01-R21 as the rule says (`new_probes.log`) |
| s371a 6 conftest and plugins | **HELD** | I15, I17 → FULL. I14 is now FULL ("unmapped import pytest"), the safe direction. Configured `-p` in `pytest.ini`, `setup.cfg`, `tox.ini`, `tests/pytest.ini` → FULL (Q01-Q03, Q05). `pyproject.toml` on 3.10 → FULL (Q04). |
| s371a 7 diff and path forms | **HELD** | F01-F03 FULL; N07 rc 3 |
| s371a GAP 8 `sys.path` collisions D37/D38 | now **FULL** ("call through unapproved import sys.path.insert") | `fixtures.log`. See G5 for collisions that need no `sys` call. |
| s371a GAP 9 | 233/233 FULL | G7 |
| s371a GAP 10 discovery | unchanged | G6 |
| s371a GAP 11 D19-D21 | FULL | `fixtures.log` |
| s371a GAP 12 D35/D36 | now **FULL** (`ast.parse`, `pickle.load` not allowed) | `fixtures.log` |
| s371a GAP 13 empty input | still NARROW, core only (F07; empty `--from-diff` rc 0) | `bdf.log` |
| s371a NIT 14, 15 | **HELD** | `fixtures.log`, `bdf.log` |
| s374a A E01-E35 (fixtures) | **HELD**: all FULL, including E02m/E09m/E13m/E14m/E26m | `new_probes.log` |
| s374a A, live copy | **HELD**: every E01-E35 form and the s374a L-forms planted in the stubbed `tests/test_chapter2_content_gate.py` → FULL | `livecopy4.log` |
| Planted `os.execv`, live copy | **HELD**: FULL, `tests/test_chapter2_content_gate.py:6: call through unapproved import os.execv`; fork+execv also FULL | `livecopy4.log` |
| s374a B hub names at depth | **HELD**: H01-H11 and 13 more paths → FULL | `bdf.log` |
| s374a C index flags | **HELD**: assume-unchanged, skip-worktree, both, or a flag on an unrelated file → FULL naming the file; the unflagged control → NARROW | `cflags.log` |
| s374a D case | **HELD** as worded: `Scripts_Coordinator.py`, `WATCHER_AGENT.py`, `Dataset_Histories.PY`, lowercase and hyphenated `patch-`/`PATCH-` and all s374a PATCH names → FULL. Separator variants: see N3. | `bdf.log` |
| s374a E six checks | **HELD**: the six tests exist (`test_bare_opaque_module_reference_requires_full`, `test_import_lookup_requires_full`, `test_unreadable_pytest_toml_requires_full`, `test_wildcard_os_import_requires_full`, `test_opaque_pytest_options_require_full`, plus the F test). Removing each check is caught (`mutants_cx_r3.log` E rows). READY's TOML claim is now true: a dedicated test exists and its removal mutant is caught (1/0/286). | |
| s374a F malformed diff | **HELD**: non-diff, truncated hunk, binary garbage, headers only, bad hunk header, and a `..` path all → rc 3. A missing file → rc 3. No arguments → rc 2. Empty diff → rc 0 NARROW (GAP 13). | `bdf.log` |

**Live copy setup** (`livecopy4.py`): main + package, with all 233 FULL-raising tests replaced by one-line stubs. The brief's touched file, `apply_caps.py`, is FULL by its own closure (`apply_caps.py:31: call through unapproved import os.path.expanduser`), so it cannot test a plant. I used `reverse_kernels_addition.py` instead. It is one of only 6 non-test files whose own closure is clean, and the copy appends `import json; json.dumps = None` (still clean). Control with no plant → NARROW, 0 tests.

## New findings

Ratings follow s371a and s374a. **BREAK**: NARROW with a run list that misses a test exercising a touched file. **GAP**: unsafe in principle, or needs an unusual input such as a name collision. **NIT**: minor.

Method for every BREAK below: the touched file is clean by the selector's own rules (it imports only `json` and sets `json.dumps = None`). The test asserts `json.dumps([1]) == '[1]'`. I asked the selector, then ran the test for real under pytest. In each BREAK the selector said NARROW with run list `['tests/test_core.py']`, and **the test failed with `TypeError: 'NoneType' object is not callable`**, which shows the touched file ran and changed the result (`s378a_new.log`, per-probe `runtime.log` under `/home/michael/tmp_s378a/k*/`). Control C01 (static import) is selected. Control C02 (no reach) passes.

### G1. BREAK: `help` is a code loader, and it is on no list

- `help('lib.target')` makes pydoc import the named module. `help` is in neither `SAFE_BUILTIN_CALLS` (`:63`) nor `DYNAMIC_BUILTINS` (`:76`). A direct `help(...)` call is FULL as an unknown call target. Passing `help` as a value is not checked (`reference_reason`, `:415`), and the calls that use it are allowed (`sorted`, `max`, `min`, `print`, class calls, imported names).
- Fixture forms, all NARROW, with the test missed and the touched file run:
  - K01 `sorted(['lib.target'], key=help)`
  - K02 `max(…, key=help)`
  - K03 `class X: __getitem__ = help` then `X()['lib.target']`
  - K04 `lib/mid.py: h = help`, then the test calls `h('lib.target')`
  - K05 the K01 call inside `lib/mid.py`, one module removed
  - K07 `print('lib.target', end='', file=W())` with `W.write = help`
  - K08 a PEP 562 module `__getattr__` in a repo module returning `help`
  - A11 `json.loads('[NaN]', parse_constant=help)` imports a repo module `NaN`
- Selector-only: `__init_subclass__` calling the K01 form (N07), the form inside a dict comprehension (N16), and `help` as a default argument (N17) → NARROW, test missed (`item4.log`).
- **Live copy:** K01, K02 and K03 planted in the stubbed `tests/test_chapter2_content_gate.py` → **NARROW, tests=[]**. Running that test under pytest failed with the `NoneType` error, so `reverse_kernels_addition.py` executed (`livecopy4.log`). The owner's 15:37 words were "any other … call or loader gets FULL". `help` is such a loader.

### G2. BREAK: the allow-list's member limits are bypassed through a repo module that re-exports an allowed module

- Member limits are only checked when an attribute chain starts at the allowed module's own name (`:426`). A chain that starts at any imported repo name counts as resolved (`:765-766`). A clean helper `lib/mid.py` containing only `import json` or `import typing` therefore opens the whole module graph behind it.
- Forms, all NARROW with the test missed and the touched file run:
  - R01 `mid.json.codecs.builtins.exec('import lib.target')`
  - R03 `from lib.mid import json as j; j.codecs.builtins.eval("__imp" + "ort__('lib.target')")`
  - R04 `lib/__init__.py: import json`, then `lib.json.codecs.builtins.exec(…)`
  - A01 `typing` → `operator.methodcaller('import_module', …)` → `importlib`, with no builtin named
- Stopped: chains that need an attribute on a call result (R05, A02, R06) and reflective names (R02, R07).
- **Answer to brief item 2:** `json` and `typing` each give access to code loading through attribute chains. By the brief's test that is a BREAK. It needs one clean repo module that imports either of them. Today no such clean module exists in the live tree (G7), but one would appear in any clean-up.

### G3. BREAK: symlinks

- `Repository.path` checks only that the resolved path stays inside the repo (`:482`). The import graph keys on unresolved paths.
- S01 `lib/alias.py -> target.py`: the test imports `lib.alias`, `lib/target.py` is touched → NARROW, test missed, the touched content ran. S02, a directory link `lib2 -> lib` → the same. Touching the link itself selects the test (S03).
- The live tree has 0 symlinks (`git ls-files -s`, mode 120000), so there is no exposure today.

### G4. BREAK: a test package's own `__init__.py` is not in the test's closure

- `test_roots` (`:700`) adds the test, its conftests and plugin files, but not the `__init__.py` chain of the package that pytest imports before the test.
- P02: `tests/sub/__init__.py: import lib.target`, with a test in `tests/sub/` that imports nothing from lib → NARROW, test missed, the touched file ran. P03 (with a conftest beside it) and P06 (`tests/` also a package) → the same.
- P07: touching `tests/__init__.py` itself → NARROW and misses the test. The live tree has `tests/__init__.py` (docstring only) and `tests/fixtures/__init__.py` (empty). I rate P07 alone as a GAP: the core suites live in `tests/` and import the same `__init__.py`, so a core run would run it anyway.

### G5. GAP: pytest's own `sys.path` changes resolve a name to a different file than the selector picks

- No `sys` call is needed, so the round-3 fix for D37/D38 does not cover this. Imports are resolved against the root and the test's own folder only (`:578`). The `pythonpath` value is read only for plugins (`:687`).
- P01: `tests/sub/` is a package and `tests/` is not, so pytest puts `tests/` first on `sys.path`. `import util` loads `tests/util.py`, while the selector maps it to the root `util.py`. Touching `tests/util.py` → NARROW, test missed, the file ran.
- P09: `pytest.ini` `pythonpath = lib` plus a root `target.py`. `import target` loads `lib/target.py` → the same result.
- Both need a name collision. That is why this is a GAP, as s371a rated GAP 8.

### G6. GAP (ALREADY RECORDED, s371a GAP 10): collection options in pytest configs are ignored

- P04: `python_files = check_*.py` collects `tests/check_x.py`, which imports the touched file → NARROW, missed, and the file ran.
- P10: `addopts = --doctest-modules` makes pytest collect the touched `lib/target.py` itself (1 doctest passed) → NARROW, not in the run list.
- Neither option is in the live tree's configs: the root has no `pytest.ini`, `pyproject.toml`, `tox.ini` or `setup.cfg`.

### G7. GAP (ALREADY RECORDED, s371a GAP 9): the narrow proof cannot be chosen for any Python package on the live tree

- **233 of 233** tests force FULL (READY says the same). 201 of them fail on "call through unapproved import", 25 on a shell-script reference, and 7 on subprocess or importlib calls.
- **887 of 893** tracked non-test `.py` files force FULL from their own closure. Only 6 are clean (`recount3.log`).
- A bare `import pytest` forces FULL, so any test or conftest that imports pytest does too (I14).
- Today every Python package gets FULL. That is safe, and it also hides G1-G4, as s374a noted for its finding A.

### N1. NIT: the reflective-attribute check has no test

Removing `:419-420` leaves 287 passing (`own_mutants3.log`). The check is the one that stops `mid.json.__loader__`: with it the answer is FULL, without it NARROW.

### N2. NIT: no test keeps `getattr` and `open` off `SAFE_BUILTIN_CALLS`

Adding them survives the suite. I found no form that the other guards then miss.

### N3. NIT (owner's call): separator variants of hub names

These answer NARROW (`bdf.log`):
- hub names with a hyphen or no separator: `watcher-agent.py`, `scripts-coordinator.py`, `watcheragent.py`
- PATCH names with a dot, a space or no separator after the prefix: `patch.watcher_agent.py`, `PATCH watcher_agent.py`, `PATCHwatcher_agent.py`, `PATCH_watcher.agent.py`

The 15:37 ruling asks for case-insensitive matching. The brief extended `-`/`_` to the PATCH prefix only, and that part holds.

## What held

- Codex's suite and all 92 of his mutants.
- Every s371a BREAK 1-7 and every s374a finding A-F, in fixtures and in the live copy. That includes the planted `os.execv` → FULL.
- The tighter default now also closes s371a GAPs 8 and 12 as probed.
- The brief's item 4 forms all give FULL: `__class__.__mro__` and `object.__subclasses__()`, `getattr(__builtins__, …)`, `vars()`, a decorator that imports, a metaclass `__new__` with `__import__`, `importlib.metadata`, and `PYTHONSTARTUP` with a subprocess (`item4.log`).
- `metaclass=help`, `@help` and a string annotation give NARROW but load nothing.
- A repo-root `sitecustomize.py` was not loaded by `python -m pytest` (P05).
- Third-party imports give FULL.
- Hygiene: the diff holds exactly three new files (selector, its test file, READY). There is no AGENTS.md, CLAUDE.md or master-list change, and no other test is touched (`git apply --stat`, `git status`).

## Not done

No fixes. No core or full proof. No VM101 timing. No hit-rate claims; this is proof tooling. Entry-point plugin autoload from installed packages was not probed: all runs used `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, as Codex's did. Git's fsmonitor-valid bit was not probed.

## Probes (`logs/s378a_probes/`, git-ignored)

`pytest_base.log`; `cx_run_r{1,2,3}.py` + `mutants_cx_r{1,2,3}.log`; `verbatim_r{1,2}_on_r3.py` + logs; `own_mutants3.py`/`.log`; `fixtures.py`/`.log`, `new_probes.py`/`.log` (s371a/s374a probes, copied unchanged); `s378a_new.py` + `s378a_new.log`, `s378a_new_p07.log`, `s378a_more.log` (new forms with runtime check); `item4.py`/`.log`; `bdf.sh`/`.log`; `cflags.sh`/`.log`; `recount3.py`/`.log`; `livecopy4.py`/`.log`.

## Verdict

**NOT CLEAN.** There are four new BREAK classes. G1, the `help` loader, is confirmed in the live copy. G2 (re-export chains through `json` and `typing`), G3 (symlinks) and G4 (test-package `__init__.py`) are confirmed in fixtures, with the touched file shown to run.

sha256 of this report above this line: `9492c37c352ee0aa26bc60cc5951e6ea4646fb5692bc91e8eb2e9c8cf133fd4b`
