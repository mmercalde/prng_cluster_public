# ATTACK s387a: d7b measured suite selection (Codex build, under row B153)

Attack agent s387a (Team Alpha) on the Kamrui, 2026-12-15. I wrote none of the d7b code. Nothing was committed or pushed. No ssh, no GPU, no other machine touched, no real full proof run.

## Prior record

1. **Searches run** (worktree at `b1dee15` plus the package):
   - `grep -n -i -E 'd7b|proof_main_reds|main-red list|measured selection|s387a'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md` and `docs/LEADS.md`. One hit, `PROPOSAL_LLM_Infrastructure_Optimization_v1_1.md:387`, is a commit hash substring and not a record.
   - `grep -rln` of the same terms over `docs/exchange/`. Every hit is a hash substring (LEDGER and to_beta requests), not a record.
   - `grep -n B153 docs/TODO_CONSOLIDATED.md` finds `:381`.
   - `git grep` for `validate_skip_delivery` together with `G-SCOPE`/added/removed over `docs`.
   - `PROOF_s325a.md` at `docs/drafts/one_dataset_b2_20261210/`.
2. **Documents found that already decide or record the subject:**
   - `docs/TODO_CONSOLIDATED.md:381` (B153 row).
   - `docs/drafts/d7_selector_20261214/` (s371a, s374a, s378a).
   - `docs/drafts/d7b_measured_selection_20261214/DESIGN_d7b.md` and `READY_cx_d7b.md`.
   - `docs/drafts/one_dataset_b2_20261210/PROOF_s325a.md:310-313`. It lists admission_stall as a same-both-sides pre-existing red, with no check name or message.
   - `docs/drafts/hash_policy_v1/land71/PROOF_HASH_LAND_71fc169_20261202.md:297-299` (the registry red).
   - The owner record `~/d7b_attack_inputs/ADMISSION_STALL_MAIN_RED.txt`. It is not in the repository.
3. **Labels:**
   - B1, B2, B3, B5, B6, G1, G2, G3: **NEW**.
   - B4 (admission_stall absent): **ALREADY RECORDED** as READY open question 1. It is now answerable from the owner's 13:48 record.
   - Hub separator variants: **ALREADY RECORDED**, s378a N3, an open owner question. It is a status, not a finding.
   - G4 (main-red coverage): **NEW** as a measured consequence. The underlying reds are already recorded in the d2 summaries.
4. **Not searched:** VM101, SER8 (including Codex's clone and its `/tmp` mutant driver), the private repository, and project files outside the repository. That includes `claude/TFM_SESSION_HANDOFF_20261211_ADDENDUM_1.md`, the owner's cited source for the admission_stall message.

## Hash check

| File | Expected | Measured | Result |
|---|---|---|---|
| `package_cx_d7b.diff` | `9270b44f…` (`package_cx_d7b.diff.sha256`) | `9270b44fd124d2f984d2f9f4cf44e91bebde694e97fc8caa769222be1d3a9f62` | match |
| `READY_cx_d7b.md` | `8550bc18…` | `8550bc18e5f8b9dced9e98f9565852cf06c393e99660b81cf6ceb6876bebd514` | match |
| `DESIGN_d7b.md` | `f346409f…` (`SHA256SUMS_d7b`) | `f346409f8c4393de15d8369bd0ed455611d6b93e6432b1ba302fef2d3fbd9b80` | match |
| `inputs/*` (6 files) | READY table | all 6 identical to READY's table | match |
| 8 payload files after apply | READY table | `proof_main_reds.json` `524a7ec4…`, `proof_record.py` `1b3eb5d2…`, `proof_select_measured.py` `7dbae5f1…`, `proof_select.py` `01f834ea…`, `sitecustomize.py` `880e162c…`, 3 test files `412be5d5…`/`051ad7dc…`/`a35c1d5e…` | all match |

- **Tree:** detached at `b1dee15`, then `git apply --check` and `git apply`, both exit 0. Git warned about one trailing whitespace at diff line 944, inside `inputs/summary_*.txt`.
- **`SHA256SUMS_d7b`** covers DESIGN only.

## Results in one paragraph

**The d7b recorder cannot produce a single complete kernel recording of any real pytest suite on a host where ptrace works.** On the Kamrui (strace 5.16, `yama/ptrace_scope` 1, `strace -f /bin/true` exit 0), every traced suite came back `ineligible`. Three parser defects cause this (B1a–c). With those three fixed in a harness-only monkeypatch, recording completed on four real suites:

- Two kernel traces of each suite gave identical dependency sets.
- Every loader form from s371a/s374a/s378a was captured live.

The selection policy holds against owner rules 1 and 2 and the docs rule in every case I built, with one exception: a non-test helper module under `tests/attack_*/` gets NARROW (B6, measured to break an existing suite). The main-red data is the weakest part:

- The data file is git-ignored (B2).
- Its one entry no longer matches the red it describes (B3).
- The owner-recorded admission_stall red is absent (B4).
- Once admission_stall is listed, no map can ever publish (B5).
- Two core-list suites are red on main, so in today's state every narrow proof escalates to FULL (G4).

Codex's 319 tests reproduce 319/319, and 32/32 reconstructed mutants are detected.

## Owner rules, clause by clause

Code reading plus Codex's tests (re-run green here) plus my probes (`s387a/probe_select.py.txt`, 47 cases).

| Clause | Probe | Verdict | Where |
|---|---|---|---|
| 1 FULL on a NEW-only red | Codex `test_new_only_red_escalates` re-run | HELD | `proof_select_measured.py:353-354` |
| 1 FULL on a BASE/NEW count difference | `test_pair_count_mismatch…` | HELD | `:347-348` |
| 1 FULL on a count different from the map's count | `test_map_count_mismatch…`; map counts applied when a map loads (`:497-499`) | HELD | `:349-352` |
| 1 FULL on a hang | `test_hang_escalates`; timeout gives status `timeout`, which is an unexpected status | HELD | `:344-346`, `proof_record.py:577-584` |
| 1 identical listed red is a main red, not escalated | logic: `test_listed_identical_red_is_main_red` | HELD in logic, BREAK in data | logic `:355-357`. Data: B2, B3, B4, G2 |
| 1 "identical" = same names and messages; a different message in NEW → FULL | `test_listed_red_with_different…` re-run | HELD | `:353` (exact tuple compare) |
| 1 identical red on no list → escalate and tell owner | `test_unlisted_identical_red…`; notice goes to `proof.json` and stderr | HELD | `:358-361`, `:537-539` |
| 2 new `tests/test_*.py` runs in both, BASE missing recorded, no FULL | probe; Codex test; `outcome.json` status `missing` | HELD | `:303-307`, `:334-338` |
| 2 new `tests/attack_*/` **test** file | probe `tests/attack_new/test_y.py` → NARROW, missing recorded | HELD | `:269-274` |
| 2 FULL for a new **non-test** module (attack dir) | `tests/attack_old/utils.py` → NARROW | **BREAK B6** | `:269-274` |
| 2 FULL for a new conftest.py (root, `tests/`, `tests/attack_old/`) | probe | HELD | `proof_select.py:136-137` |
| 2 FULL for a new or modified `__init__.py` under tests | probe | HELD | `:297-300` |
| 2 FULL for pytest config (`pytest.ini`, `tests/pytest.ini`, `setup.cfg`, `tox.ini`, pyproject) | probe; Codex test | HELD | `proof_select.py:132-135` |
| 2 FULL for a new non-test module elsewhere (`pkg/new.py`, `tests/helpers.py`, `sitecustomize.py`, `tests/sub/test_z.py`, symlinked new test) | probe | HELD | `:308-309` |
| Docs: `docs/**.md` and master list → core only (new, edit, delete, deep) | probe | HELD | `:295-296` |
| Docs: other non-Python (`docs/x.txt`, `README.md`, `file.json`, `x.pth`) → FULL | probe | HELD | `proof_select.py:132-135` |
| Largest answer, mixed packages | docs+py → mapped; docs+new test+py → NARROW (3 suites); new test+json → FULL; new test+unmapped py → FULL | HELD | `:313-326` |
| Malformed or empty package | empty → FULL; inventory mismatch → `EvidenceError`, rc 2 (Codex test re-run) | HELD | `:136-153`, `:282-283` |

**NITs from the probes** (none unsafe):

- `docs/X.MD` (upper-case extension) → FULL as non-Python. This is conservative.
- `docs/x.md` re-pointed as a symlink at a Python file → core only. Re-pointed at a hub → FULL. The live tree has 0 symlinks.
- Any local branch named `main` satisfies the publication check (`:449-451`). Ancestry is checked at load time (`:257`).

## Main-red list check (owner 13:48)

| Check | Result |
|---|---|
| admission_stall entry present? | **Absent.** `scripts/proof_main_reds.json` holds one entry, `test_registry_ll_register.py`. **B4.** Codex's reason (READY "Main-red data"): the repository record `PROOF_s325a.md:310-313` has no check name or message. The owner's sources are outside the repository. Adding the entry needs the owner to accept a provenance that is not in the repository, or a repository record of the 12-14 log. |
| Would a correct entry match? | Yes. d7b's default script parser reads the battery's format (`tests/test_s172_admission_stall.py:549-576`) and gives exactly `("G-SCOPE", "added ['validate_skip_delivery'] removed []")` (control test passes). Inventory key `["sc","tests/test_s172_admission_stall.py",[]]` matches `suite_list_scripts.txt:46`. |
| Different message in NEW escalates? | Yes (HELD, see table). |
| Identical red on no list escalates with notice? | Yes (HELD). |
| Seeded entry exact? | **No. B3.** The entry text, from a 14-test run on 12-02, ends at "…the W3 (2b03fe8) additions". Since then the test source appends " (the code commit descends from W3)" (`tests/test_registry_ll_register.py:308-310`). Live on the Kamrui, d7b's own `invoke` captures the suffixed text with 9 tests. That count matches d2 2026-12-14 (`summary_BASE.txt:15`, `summary_NEW.txt:16`: 1 failed, 8 passed). This listed red is therefore escalated as an unlisted red with a false owner notice. |
| Provenance correct? | The citation lines exist and say what is quoted, but they describe a different suite state (14 tests, 12-02). The entry has no date and no count. |

## Live tracing on the Kamrui

ptrace works: strace 5.16, `ptrace_scope` 1, child tracing allowed, `strace -f … /bin/true` rc 0. I ran the d7b recorder (`proof_record.invoke`, `recording=True`, the exact flags of `proof_record.py:571-572`) live in a standalone clone of `b1dee15`, in scratch under `$HOME`. Under `/tmp`, `test_switch_check` is red by box rule 7. Three findings:

1. **B1a.** `openat(..., "/dev/null") = 5</dev/null<char 1:3>>`: `FD_PATH` (`proof_record.py:30`) forbids nested `<>`, so this raises "missing kernel descriptor path" (`:332-335`). Hit by every pytest run.
2. **B1b.** pytest's capture uses `O_TMPFILE`, rendered `= 7</…/tmp/#10382778 (deleted)>`. `fd_path` rejects ` (deleted)` (`:107`), so it raises the same error. Hit by every pytest run.
3. **B1c.** A script opening its own cwd, `openat(AT_FDCWD<root>, ".")`, makes `resolve_access` return `None` while the kernel target is `.`. That raises "kernel path disagrees with snapshot" (`:170-175`). Hit by `scripts/todo_landing_check.py`.

**As delivered:** `test_switch_check`, `test_registry_ll_register` and `test_why_report_flags` are all `ineligible` (B1a), and `todo_landing_check` is `ineligible` (B1c). No map can be published, so every Python package would be FULL forever.

**With the three monkeypatched in my harness only** (`s387a/live.py.txt`, `S387A_PATCH_FD=1`, results in `s387a/live_kamrui_patched.json`):

| Suite | Outcome (ordinary/audit/kernel×2) | Kernel status | Deps | Repeat identical | Kernel-only vs audit |
|---|---|---|---|---|---|
| `py tests/test_switch_check.py` | pass 15 ×4 | complete ×2 | 3 | yes | none |
| `py tests/test_registry_ll_register.py` | red 9 ×4 (same failure) | complete ×2 | 54 | yes | none |
| `py tests/test_why_report_flags.py` | pass 32 ×4 | complete ×2 | 62 | yes | `.gitignore` |
| `sc scripts/todo_landing_check.py` | pass 1 ×4 | complete ×2 | 4066 | yes | 4064 (git reads the whole tree) |

**Comparison with the fixtures:**

- Fixture results (Codex 13/13 recorder tests, re-run 13/13 here) do not include `-yy` device rendering, `O_TMPFILE` or a root-directory open. That is why they pass while live recording fails.
- With the three fixes, the outcome was the same in ordinary, audit and kernel modes, and the two kernel traces gave identical dependency sets.
- The audit hook alone missed `.gitignore` and the git-subprocess reads. That supports kernel tracing over audit-only.

**Loader-form replay**, patched recorder live (`s387a/loaders.py.txt`). One pytest test loads a separate `lib/` file through each form:

- `sorted(..., key=help)` (s378a G1 K01)
- `mid.json.codecs.builtins.exec` (G2 R01)
- symlink alias (G3 S01)
- `tests/sub/__init__.py` import (G4 P02)
- `tests/util.py` against a root `util.py` collision (G5 P01)
- `runpy.run_path`
- a child Python `-c import`
- `sh -c cat`
- `exec(open().read())`
- a computed `importlib.import_module`
- sqlite

All 12 loaded files were recorded, including the link and its target. The two never-loaded controls (`lib/t_util_root.py`, root `util.py`) were correctly absent. As delivered, the same run is `ineligible` on `/dev/null`.

## Findings

### BREAKs (each has a failing test in `tests/attack_s387a/test_s387a_attacks.py`)

| ID | Finding | Concrete input → wrong result | Test |
|---|---|---|---|
| B1a | `fd_path` rejects strace `-yy` device rendering | `5</dev/null<char 1:3>>` → `None` → every pytest trace `ineligible`. `proof_record.py:30,105-109,332-335` | `test_break_b1a_…` |
| B1b | `O_TMPFILE` open blocks the recorder | `openat(…O_TMPFILE…) = 7</tmp/x/#n (deleted)>` → EvidenceError. `:107` | `test_break_b1b_…` |
| B1c | Opening the copy root blocks the recorder | `access_set(root, …, [(root/".", root)])` → "kernel path disagrees". `:170-175` | `test_break_b1c_…` |
| B1d | End to end: a live trace of a one-test pytest suite is not complete | `invoke(recording=True)` → `ineligible` (skips where ptrace is unavailable) | `test_break_b1d_…` |
| B2 | `scripts/proof_main_reds.json` is git-ignored (`.gitignore:41` `*.json`) | `git apply` then `git add -A` leaves the file out → runner `FileNotFoundError` at `proof_select_measured.py:436` and `proof_record.py:628`, rc 2 on every proof | `test_break_b2_…` |
| B3 | The seeded registry entry does not match today's failure text | Identical red in both copies → "identical unlisted red; notify owner" → FULL with a false notice | `test_break_b3_…` |
| B4 | The owner-recorded admission_stall G-SCOPE red is absent | A selected admission_stall script run → escalated as unlisted | `test_break_b4_…` (control `test_control_b4_…` passes) |
| B5 | A listed script red blocks map publication | admission_stall runs as pytest (rc 5 empty, `suite_list.txt:119`) and as a script. `publish` accepts the empty pytest row only if its script twin **passes** (`proof_record.py:657-660`). With the twin a listed red, `publish` returns `None`; with it passing, it returns a pin (checked both ways). Once B4 is fixed, no main proof can qualify a map. | `test_break_b5_…` |
| B6 | A non-test module under `tests/attack_*/` gets the new-test exception | `new_test()` accepts any `.py` under `tests/attack_*/` (`proof_select_measured.py:269-274`). Measured: adding `tests/attack_old/utils.py` (containing one passing test) makes an existing `tests/attack_old/test_old.py` (`import utils`) go from 1 passed to 1 failed, because pytest prepends `tests/attack_old` to `sys.path`. The helper's explicit run passes, the plan is NARROW, and `test_old.py` is not selected. Owner 13:21 item 2: "FULL still applies to … any new non-test Python module". | `test_break_b6_…` (control `test_control_b6_…` passes) |

Run: `python3 -m pytest -q -p no:cacheprovider tests/attack_s387a/test_s387a_attacks.py` gives **9 failed, 2 passed**. Every failure is the stated defect; the assertion lines were checked one by one.

### GAPs (no code fix implied without an owner decision)

- **G1. Proof identity covers the whole environment.** `proof_identity` hashes all of `os.environ` (`proof_record.py:606-610`). Changing only `OLDPWD` changes the identity (`s387a/ident.py.txt`: same = False). `load_map` requires an exact identity match (`proof_select_measured.py:249-252`). A package proof started from a different shell, ssh session or nohup wrapper than the main proof therefore finds the map stale and runs FULL.
- **G2. Reds whose message carries a per-copy path can never be "identical".**
  - Measured: `test_benching_switch` fails with `git status failed in …/<suite digest>/pytest-tmp/…`. Each copy's log directory differs (`work/BASE/…` and `work/NEW/…`), and every invocation also gets a fresh random `copy-XXXX` root.
  - Such reds always escalate. They cannot be put on the list.
  - Calibration's `outcome != pair[0]` (`:422`) flags them as "outcome changed".
  - The reference `lane.sh:39-41` also uses a per-copy basetemp (`$ROOT/pt/$C/$name`), so this is not a d7b-only divergence.
  - Owner question: should copy-root and log paths be masked before comparing? The owner's rule says "same … messages".
- **G3. Staleness counters are hand-supplied.** `code_landings`, `latest_full` and `proof` come from an external JSON (`:233-237`). Nothing in the build computes landings since the map commit. Periodic-refresh enforcement depends on whoever writes that file.
- **G4. Main-red coverage.**
  - d2 BASE (`summary_BASE.txt`) shows about 29 red or errored rows. The list holds one, and it does not match (B3).
  - Two **core-list** suites are red on main in both copies: `test_registry_ll_register` (d2 and the Kamrui) and `test_benching_switch` (d2: 1 failed, 29 passed; the Kamrui: the same test).
  - Core suites run on every narrow proof. In today's state, every narrow proof therefore escalates to FULL with owner notices.
  - On the Kamrui `test_step23_auto_proof` is also red (13 failures). Cause: hostname `kamrui` against the expected `zeus-ubuntu-vm`. This is specific to this host and was green in d2.
- **G5. Mutant driver not supplied.** Codex's `/tmp/d7b_mutants.py` was not supplied, so its 32/32 cannot be re-run byte for byte. My reconstruction is below.
- **Hub separator variants (status, s378a N3, open owner question).**
  - `patch.watcher_loop.py`, `patchwatcher_loop.py`, `watcher loop.py`, `scripts-coordinator.py` and `scripts_coordinator_v2.py` each go to map lookup (NARROW if mapped).
  - `patch_…`, `PATCH-…` and at-depth hub names → FULL (HELD).

### DESIGN_d7b sections

| Section | Verdict |
|---|---|
| Recorder (lines 10-25) | **BREAK as delivered** (B1). HELD in substance once the three parser fixes are made: complete, repeatable, catches every loader form tried. |
| Map and proof records (27-33) | HELD: keyed by mode, path and args; manifest and hash pin; partial inventory refused (Codex tests re-run). B5 blocks qualification when the listed red is a script twin. |
| Map staleness (step 5) | HELD in checks (ancestry, latest full, harness/recorder/inventory/core/identity hashes). G1 (too strict on env) and G3 (counter supplied by hand). |
| Publication only from a main proof | HELD: `kind main-full`, no package, branch `main`, BASE only (`:449-451`; `publish` `:664-665`). NIT: any local branch named `main`. |
| NEW never authorizes | HELD: `load_map` requires `copy == BASE`, `kind == main-full`, `package is None` (`:249-252`); a NEW map is published `eligible: false`. |

### Earlier findings READY says are closed by measurement

| Claim (READY "Prior attack findings") | Verdict |
|---|---|
| s371a 2-4, 6, 8, 11-12; s374a A (loader spellings, aliases, child and native opens) | **BREAK as delivered** (no live recording completes, B1). **HELD after the B1 fixes**: live replay of help, re-export exec, runpy, child Python, shell child, exec of source, computed import and sqlite all recorded. |
| s371a 1, 5, 7, 13-15; s374a B-F (snapshot, non-Python, hubs, ignored inputs, index flags, invalid or empty packages, core rows) | HELD (probes plus Codex tests re-run). Separator variants remain N3. |
| s371a 9-10; s378a G6-G7 (collection identity, missing invocation) | HELD as stated: exact mode/path/args keys. A missing invocation stays invisible, as READY says. |
| s378a G1-G5 (help, re-export, symlink, test-package `__init__`, pytest sys.path) | **BREAK as delivered** (B1). **HELD after the fixes**: K01, R01, S01 (link and target), P02 and P01 were all recorded live, and P01 resolved to the file actually loaded. |
| s378a N1-N3 | N1/N2 concern the parked static list (not used by d7b lookup). N3 is open (above). |

## Reproduction counts

| Run | Codex (SER8 sandbox) | s387a (Kamrui, `~/venvs/torch`, Python 3.10.12, pytest 9.1.1) |
|---|---|---|
| `tests/test_proof_select.py` | 287 passed | 287 passed, rc 0 |
| `tests/test_proof_record.py` | 13 passed | 13 passed, rc 0 |
| `tests/test_proof_select_measured.py` | 19 passed | 19 passed, rc 0 |
| Total | 319 | **319** (three suites side by side) |
| Mutants | 32/32 (driver not supplied) | **32/32 detected**, reconstructed. One mutation per READY row, each in its own copy, 8 in parallel, red rc 1 then green rc 0 (`s387a/mutants_result.md`, driver `s387a/mutants.py.txt`) |

Mutant note: the row-21 test (`test_new_config_initializer_and_non_test_modules_are_full`) would probably not catch new modules being re-routed into the map lookup. Its fixture map has no entry for `pkg/new.py`, so the result stays FULL through "absent from measured map". This is reasoned, not run.

## Owner questions

1. Admission_stall entry: accept the provenance in `ADMISSION_STALL_MAIN_RED.txt` (project doc plus VM101 log, not in the repository) for `proof_main_reds.json`, or record it in the repository first? Either way B5 must be fixed first, or the entry blocks every map.
2. G2: mask per-copy paths (copy root, log/basetemp directory) before the "identical" comparison, or keep exact text and accept that such reds always escalate?
3. G1: which environment variables define the proof environment, instead of all of them?
4. B6: should the attack-dir exception cover only pytest test modules (`test_*.py`/`*_test.py`) under `tests/attack_*/`?

## Files written by s387a (sha256)

| File | sha256 |
|---|---|
| `tests/attack_s387a/test_s387a_attacks.py` | see `s387a/SHA256SUMS_s387a` |
| `docs/drafts/d7b_measured_selection_20261214/s387a/*` (`live.py.txt`, `loaders.py.txt`, `probe_select.py.txt`, `core_run.py.txt`, `ident.py.txt`, `mutants.py.txt`, `mutants_result.md`, `live_kamrui_patched.json`) | see `s387a/SHA256SUMS_s387a` |
| this report | in `s387a/SHA256SUMS_s387a` (it cannot hold its own hash) |

Scratch outside the worktree: `/tmp/s387a_work/`, `/tmp/s387a_live/`, `~/s387a_scratch/`. Left in place, nothing in the repository. Never committed or pushed.
