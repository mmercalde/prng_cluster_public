# READY: scraper U5a, fix round 2 of 2 (tests and text only) and landing preparation (s537a)

## Prior record

**Searches** (2026-12-22, worktree at BASE, package applied). Scope
`S="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_[!R]* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/"`,
each as `grep -rlE "<pattern>" $S`; the to-do file also as `git show HEAD:docs/TODO_CONSOLIDATED.md | grep -nE`.

| Pattern | Hits (read) |
|---|---|
| `U5a` | to-do (main: only B177 `:427`, the Gemini run; no U5a row), Beta R1 review, Alpha R1 request |
| `verify_dataset_publication` | catalog `:808` (pre-existing list), to-do, X-6P2-SCRAPER R1/R2/R3, X-E2E-GRADER-LANDED R1, X-LANDING-STALL R1/R2, the U5a request and review |
| `X-U5A` | `docs/exchange/LEDGER.md:170`, `docs/exchange/DEFERRED.md:62` (Q2 THEORETICAL), request, review |
| `surrogateescape\|PYTHONIOENCODING` | Beta R1 review only |
| `RecursionError\|recursion limit` | review, DEFERRED `:62`; to-do B182/B184 and X-F2-POINTER-READ R1 (the dataset-authority reader, another file) |
| `relative alias\|alias target` | review, request; X-STEP1-RESUME R1 (another subject) |
| `B200` | none on main (my row only) |

**Documents that decide the subject.** REV9 §5.3 items 1, 2 and 5 and §9.1 (cited through the request `:13-20`; REV9 is
not on main, row C25). Beta `docs/exchange/from_beta/X-U5A-VERIFIER-OUTPUT_R1_BETA_REVIEW.md` (read in full). Owner
rulings, `RULINGS_u5a.txt` copy of `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`: RF:4181, RF:4210,
RF:4279, RF:4333 (`RULING_1055.txt` item 1). Prior READYs: `READY_s522a.md`, `READY_s530a.md`; attack `ATTACK_s520a.md`.

**Labels.** The A5 test change, the two new tests and the three text corrections: ALREADY RECORDED (Beta R1 findings 2
and 3, Q2, Q5; RF:4333). `record_count: false` on an empty file as a third stricter check: ALREADY RECORDED (RF:4333).
The nesting depth and the alias-folder rule as limits: ALREADY RECORDED (RF:4333). Row B200: NEW (a row number). No
item CHANGES A RULING.

**Not searched:** other machines, the ser8 archives, the private repository, project files outside the repository, the
full ruling file (only the `RULINGS_u5a.txt` excerpt).

Base: e0b341cfb5d28e7e57e324cd11d1ced1704525ef (my worktree's `git rev-parse HEAD` matched). Inputs
`~/u5a_fix2_inputs/`: `sha256sum -c SHA256SUMS_lead`, 9 of 9 OK. Host `zeus-ubuntu-vm` (VM101).

Nothing here measures hit rate. No real dataset, pointer, alias or version file was opened. The verifier is not changed.

## What

U5a makes `scripts/verify_dataset_publication.py` print fixed output only (REV9 §5.3 items 1 and 2). This round
changes only `tests/test_u5a_attack_s520a.py` and adds row B200. `package_s530a.diff` applied clean on BASE.

| File | sha256 | Changed in s537a |
|---|---|---|
| `scripts/verify_dataset_publication.py` | `4ad750fc1a0390998f12d613e58630d2d184b036e56f7c421a01030b7bf91e3a` | no (the one Beta read) |
| `tests/test_u5a_verifier_fixed_output.py` | `3deaf02f06fc00ad8a80cea584b52939e0d4b60c07db54768669fc8a52dc3a0e` | no |
| `tests/test_u5a_attack_s520a.py` | `287c0164f987496cdc0a53712c4703865f31249a6c13d2bb178de57f22f02862` | yes (was `a04559c5...`) |
| `docs/TODO_CONSOLIDATED.md` | `b0e4d3147a6efe26915ca71266a01b666509999123b723173109e8950f1f56ae` | yes (B200, one Brought-current line) |

## Rulings

- RF:4181: the Claude attack, then Beta, then the landing proof.
- RF:4210 (12-21 5:23 PM, item 3): fix round 1; A1 is a stated change.
- RF:4279 (12-22 9:35 AM, item 3): "U5a's two stricter checks: keep both" (A1 rows 3 and 8).
- RF:4333 (12-22 10:55 AM block, item 1): fix round 2 of 2, tests and text only, no verifier change; reproduce A5
  first; the third stricter check; nesting depth and alias-folder rule as limits; no Beta R2.

## Step 2: Beta's A5 result, reproduced

Usual environment of this machine (`source ~/venvs/torch/bin/activate`, no encoding variable):
`LANG=en_US.UTF-8`, `LC_ALL`, `LC_CTYPE`, `PYTHONUTF8`, `PYTHONIOENCODING` unset. Python 3.10.12. A child process
with piped stdout reports `sys.stdout.encoding=utf-8`, errors `strict`, UTF-8 mode 0 (`evidence/env_probe.log`).

| Parent environment | Attack suite (as received, a04559c5) | Child stdout handler |
|---|---|---|
| usual (`LANG=en_US.UTF-8`) | **19 of 19**, rc 0 | strict |
| `PYTHONIOENCODING=utf-8:strict` | 19 of 19 | strict |
| `LC_ALL=C` | **18 of 19**: `test_nit_non_utf8_cli_path_crashes_banner`, `2 != 1` | surrogateescape |
| `LANG` unset | not run as a suite | surrogateescape (measured) |
| `PYTHONIOENCODING=utf-8:surrogateescape` | 18 of 19, the same test | surrogateescape |

So with my usual environment I got 19 of 19, not Beta's 18. Beta's result reproduces exactly whenever the child's
stdout uses `surrogateescape`, which CPython 3.10 picks under the C or POSIX locale or with `LANG` unset. Beta's own
environment was not inspected; its review says only that the handler was `surrogateescape` (review `:49`). s530a saw
19 of 19 for the same reason I did: its host (Kamrui) ran with a strict handler. I did not inspect that host.
The test was wrong, not the verifier: it inherited the encoding it was testing.

## Tests (s537a changes, `tests/test_u5a_attack_s520a.py`)

- `:399` `test_nit_non_utf8_cli_path_crashes_banner`: sets `PYTHONIOENCODING` in the child per case, drops
  `PYTHONUTF8`. strict full: exit 1, `UnicodeEncodeError` on stderr. surrogateescape full: exit 2, `[M0] FAIL`,
  `TERMINAL STATE: UNAVAILABLE`, empty stderr. Both quiet: exit 2, empty stderr, no `0xff` byte on stdout.
- `:430` `test_limit_relative_alias_target_is_a_text_check` (Beta Q5): `--alias cases/link`, link text
  `cases/<valid name>`, cwd one level up. Pinned today, full and quiet: exit 0, empty stderr, `TERMINAL STATE: PASS`,
  A0 prints `cases/link -> cases/<valid name>`, no `MALFORMED`, the real `cases/cases/` folder never printed.
- `:531` `test_gap_empty_version_file_boolean_record_count` (Beta Q2): version bytes `[]`, endpoints present.
  `record_count: false`: NEW FAIL on V5 only, exit 1 full and quiet; BASE PASS. `record_count: 0`: PASS on both, exit 0.
- `:8-10` the docstring says what s537a changed and that `SWEEP_VALUES` holds 34 entries.

Test count 19 → 21. `tests_only_s537a.diff` is the change against the reviewed tree (BASE `92813f9` + `package_s530a.diff`);
checked by applying it to a fresh reviewed clone and `cmp` against NEW.

**Suites, NEW** (venv, thread caps, one process at a time; `evidence/attack_suite_env_runs.txt`):

| Parent environment | attack (script) | fixed_output (script) |
|---|---|---|
| none set (usual) | 21 OK | 13 OK |
| `PYTHONIOENCODING=utf-8:strict` | 21 OK | 13 OK |
| `PYTHONIOENCODING=utf-8:surrogateescape` | 21 OK | 13 OK |
| `LC_ALL=C` | 21 OK | 13 OK |

Pytest form (the proof's form), NEW: 21 passed (1,324 subtests), 13 passed (483 subtests). Group A of the proof list,
measured: `tests/test_chapter1_p0_corrections.py` SENTINEL PASS on BASE and NEW; `tests/test_s172_phase4_coordinator.py`
green on BASE, NEW red only on Gate 22 (the two untracked U5a files; expected).

## Mutants

`mutants_s522a.py` run through a scratch copy, `evidence/mutants_s537a_run.py.txt` (its diff against the input:
`evidence/mutants_s537a_run.vs_s522a.diff`). Three changes: the before-demo is not run (Gemini's build is not in my
inputs); the two suites run one after the other; N1 to N3 added. Log: `evidence/mutants_s537a.log`.

- PRE and POST: both suites green (13, 21). File restored byte-identical.
- **27 of 27 killed:** the 24 of s522a (M89, M90, M19, S1 to S16, S16c, W1, W1b, W2, W3) and:
  - N1, V5 counts a bool as an int: killed by `test_gap_empty_version_file_boolean_record_count` (and the old `test_gap_pass_fail_changes`).
  - N2, the alias-folder rule drops the text match on the alias argument's folder: killed by `test_limit_relative_alias_target_is_a_text_check` only.
  - N3, the verifier sets stdout errors to `replace`: killed by `test_nit_non_utf8_cli_path_crashes_banner` only.

## Beta R1, point by point

- **Q1, Q3, Q4, Q6, Q7:** NO OBJECTION. Nothing to do. Q7's later label proof (byte size, digest prefixes,
  candidate pointer digest, banner and path diagnostics) is for the label rule, §5.3 item 5 (L6).
- **Q2 (OBJECTION, THEORETICAL; DEFERRED `:62`):** both of Beta's gaps are now pinned or stated. The empty file with a
  boolean count is a test (`:531`) and the third stricter check, kept by the owner. The nesting depth is a stated limit
  (below), measured again by me. The 1,183-input differential claim covers only the inputs it ran (s522a); it does not
  show equal results at every nesting depth.
- **Q5 (SUGGESTION):** the alias-folder rule is a text check; stated as a limit and pinned by a test (`:430`). Not
  changed: the verifier stays as Beta read it.
- **Finding 2 (OBJECTION, LIVE):** fixed in the test only (`:399`). Reproduced above.
- **Finding 3 (evidence corrections), corrected here:**
  1. Every A1 row 1 to 8 goes from exit 0 to exit 1, full and quiet (rows 9 to 14 were exit 1 on both sides already).
     Request `:139` and `READY_s522a.md:171-175` said exit codes change on no row where BASE did not crash. That was
     wrong; their own tables show `0/0 → 1/1` on rows 1 to 8.
  2. The sweep has **34** entries (`SWEEP_VALUES`, `:81`, by AST count), not 35 (request `:154`, `ATTACK_s520a.md:52`).
  3. The relative alias: `--alias cases/link` with link text `cases/<valid name>` passes and prints the target
     (A0), though the file it reaches is `cases/cases/<name>`. The request's "its folder is empty or the alias's own"
     (`:167`) holds only as text.
  The old READYs and the request are left as they are. No test comment said otherwise (`grep` for 35, exit wording).

## Stricter than BASE, each kept by the owner

1. **A1 row 3**, `predecessor_sha256` = 64 hex + newline: PASS → FAIL (M6). Kept by the owner, 2026-12-22 9:35 AM (RF:4279).
2. **A1 row 8**, coherent `version_id`/`filename` with non-ASCII digits in the stamp: PASS → FAIL (F2). Kept by the
   owner, 2026-12-22 9:35 AM (RF:4279).
3. **`record_count: false` on an empty version file** (`[]`, endpoints present): PASS → FAIL (V5 only). Kept by the
   owner, 2026-12-22 10:50 AM approval of the 10:55 AM block, item 1 (RF:4327, RF:4333), on the same ground as the
   two above: the three real files pass.

No written rule orders rows 3 and 8; the schema types `record_count` as int (`docs/DATASET_PUBLICATION_SCHEMA_v1.md:77`, per Beta).

## Limits

- **L1.** Content that passes a grammar prints; the grammars allow digits and words.
- **L2.** An exception's type name prints as it is; file input cannot choose the type.
- **L3** (row B191). The verifier's regexes are stricter than `miner/dataset_authority.py:80`.
- **A4.** The ch1p0 fixture lineage prints `MALFORMED:dataset_lineage_id` on a PASS row.
- **A5.** A non-UTF-8 command-line path: with a strict stdout the banner raises `UnicodeEncodeError` (exit 1); with
  `surrogateescape` the path bytes print and the run ends UNAVAILABLE (exit 2). Quiet: exit 2. Same on BASE. Pinned `:399`.
- **L6.** §5.3 item 5, the staged label, is not built (Q7). Row B200 names it as still to come.
- **Nesting depth.** At recursion limit 1000 (this CLI, Python 3.10.12), arrays nested around `0` in manifest `notes`
  or in a record's `draw`: 988 passes on BASE and NEW; 989 and 990 pass only on BASE (NEW: FAIL M1, or V3, exit 1,
  full mode prints `RecursionError` as the only detail); 991 fails on both. Measured by s537a, both modes
  (`evidence/depth_probe.py.txt`, `evidence/depth_probe.log`); matches Beta Q2.
- **Alias-folder rule** (Beta Q5). It compares folder strings (`scripts/verify_dataset_publication.py:280-291`), so a
  relative target whose folder text equals the alias argument's folder passes, wherever it resolves. Content is still
  checked by digest. Pinned `:430`.
- **`_CLI_PATHS`** is module state (`:205-218`), shared by threads; nothing calls `verify()` from two threads today.
- A call site can pass a declared integer as a `_Count`; today none does (Beta Q4).
- **argparse's own error text** holds what was typed and is outside the wall.

## Landing

Folder `docs/drafts/u5a_fix2_20261222/`:
- `package_s537a.diff`: `git diff --full-index e0b341c` with the two test files intent-to-add (then reset). Checked in a
  fresh `git clone --shared` at BASE: `git apply --check`, `git apply`, all four files `cmp`-equal to the worktree; the
  verifier hashed `4ad750fc...b7bf91e3a`.
- `tests_only_s537a.diff`: against the reviewed tree; only the attack file changes.
- `todo_edit.diff`: the to-do part. `grep -n "U5a\|verify_dataset_publication" docs/TODO_CONSOLIDATED.md` on main finds
  only B177 (`:427`, the Gemini run) and section-0 history, so U5a had no row: **B200** added after B194, closed "DONE this
  commit", with the label rule still to come. B195 to B199 reserved, not added. One "Brought current" line. No other row.
- `scripts/todo_landing_check.py --base HEAD --include-untracked` in scratch clones: BASE rc 1, C2 on B78, B192, C25
  (lines 328, 442, 476); NEW rc 1, the same three (330, 444, 479) plus the note "hash to fill in after landing" for B200
  (447). No NEW-only finding (`evidence/todo_check_*.log`).
- `PROOF_LIST_U5a.md`, `run_u5a_proof.sh` (26 files, NEW only, one at a time; base is the third argument; `bash -n`
  clean; not run). The lead copies `daily3*.json` and `schemas/field_mappings.json` into NEW_ROOT for the core suites.
- `landing_paths.txt`, `SHA256SUMS` (not listing itself), `evidence/` (its two scripts are stored as `.py.txt`, so no new `.py` reaches phase4 Gate 22).

## Scratch folders

`~/s537a_scratch/`: `clones/` (`base`, `new`, `mut`, `reviewed`, `reviewed2`: all `git clone --shared`), `tmp/`
(runners, probes, scratch roots), `logs/`, `collect/`, `meas/`. No other proof folder. Remove at landing
(`chmod -R u+w` first if needed). The worktree itself holds only the package, this folder and nothing else.

## Stopped on

Nothing. The folder is written. For the lead: the proof needs the owner's yes; Gate 22 in phase4 goes red while the two
test files are untracked in NEW_ROOT (expected, brief).
