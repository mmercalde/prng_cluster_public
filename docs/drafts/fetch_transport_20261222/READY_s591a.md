# READY s591a: two small edits ruled at 9:42 PM (Claude build)

## Prior record

**Searches run** (in the worktree at base `9f3db39`, `/bin/grep -rniF`):

```
for t in 'known equivalent' 'row 55' 'read_owner_notices' 'equivalent mutant' '#55'; do
  /bin/grep -rniF -- "$t" docs/TODO_CONSOLIDATED.md docs/exchange/ docs/drafts/; done
for t in 'known equivalent' 'row 55' 'read_owner_notices'; do
  /bin/grep -rliF -- "$t" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* \
    docs/*_AUDIT.md docs/BACKLOG.md docs/LEADS.md; done
git grep -n 'read_owner_notices'                      # whole worktree at base
git grep -n --untracked 'read_owner_notices'          # Part B scratch tree, packages laid down
```

**What was found:**

- `known equivalent`, `row 55`, `read_owner_notices`: no hit in `docs/TODO_CONSOLIDATED.md`, `docs/exchange/`, `docs/drafts/`,
  or in the CLAUDE.md minimum set. `read_owner_notices` has no hit anywhere in the worktree at base (the module is not on main yet).
- `#55`: `docs/exchange/to_beta/X-FETCH-TRANSPORT_R1_ALPHA_REVIEW_REQUEST_fetch_transport.md:172` (round 3: row 55 killed) and
  `docs/exchange/from_beta/X-FETCH-TRANSPORT_R1_BETA_REVIEW.md:100`. Both predate the round-5 rule that made row 55 equivalent.
- `equivalent mutant`: earlier rows declared equivalent in records, not in a runner: `docs/drafts/item6_v1/ATTACK_ITEM6_V2_20261130.md:64`,
  `docs/drafts/proof_20261202/PROOF_STEP23_AND_HASH_20261202.md:35`, `docs/drafts/u2_draw_source_20261221/READY_U2.md:258`.
- Inputs (not in the repository): READY round 5 "Stopped on" (`ft/g917a_package/docs/drafts/fetch_transport_20261222/READY_fetch_transport_r5.md:275`);
  attack s587a finding B4 and "For the owner" (`ft/fetch_transport_attack6_20261222/ATTACK_s587a.md:182-184,218-224`);
  READY notice round 2 "For the owner" item 1 and "Stopped on" (`nw/g918a_package/docs/drafts/notice_writer_20261222/READY_owner_notice_r2.md:73-77,89-92`);
  the ruling (`RULING_2142.txt`).

**Labels:**

| Item | Label |
|---|---|
| Row 55 survives as an equivalent mutant | ALREADY RECORDED (READY r5:275; ATTACK_s587a B4) |
| Declaring row 55 a known equivalent in the runner | NEW, ruled by the owner 9:42 PM (`RULING_2142.txt`) |
| Reader skips a good line on MemoryError or RecursionError | ALREADY RECORDED (READY notice r2, For the owner 1, Stopped on) |
| Reader raises `NOTICE_WRITE_FAILED` on that case | NEW, ruled by the owner 9:42 PM. It departs from round-1 brief Public API item 4 (no `NoticeWriteError` from the reader), which the ruling decides |
| Brief count "21 pass" for `tests/test_owner_notice.py` | ALREADY RECORDED as the round-1 figure (READY notice r2:38); round 2's final is 23 (r2:45) |

**Not searched:** the host, ser8 archives, the private repository, project files outside the repository, the round-1 brief
`BRIEF_round1_g916a.txt` (not in the inputs; cited from READY r2 only).

## Part A. Transport: mutant row 55 is a known equivalent

**Set-up.** `~/s591a_scratch/partA`, `git clone --no-hardlinks` of this worktree's repository, detached at `9f3db39`.
`git apply round3_package_ft.diff`, then `install -m 644` of every file under `utils/ tests/ docs/` of `g915a_package`, then of `g917a_package`.
All eight g917a files then compared equal by sha256 to the package (`MATCH` for each). `sha256sum -c SHA256SUMS_lead`: 0 lines not OK, inputs and both packages.

**Change** (only `tests/test_scraper_fetch_transport_mutants.py`):

- `:63-74` new `_DECLARED_EQUIVALENTS = {55: (row name, one-line reason with the pointer to ATTACK_s587a.md B4)}`, placed before `MUTANTS`.
  Row 55 itself (`:667-682`) is unchanged: same id, name, mutation. `MUTANTS` keeps its 4-tuple rows (s587a reads them so), and
  the anchor `"\n)\n\n\ndef _load_test_module"` that s565a's runner test patches still occurs once.
- `:1174-1188` in `main()`: for a declared row, after its suites have run:
  - name in the declaration differs from the row name: `PROBLEM` (guards a row renumbering; not asked for, one branch, proved below);
  - any child problem (TIMEOUT, TEST_ERROR, COUNT_MISMATCH, and so on): `PROBLEM`, as before;
  - KILLED: `PROBLEM (declared equivalent but KILLED by ...; remove the declaration)`, red;
  - SURVIVED: `SURVIVED, declared equivalent (<reason>)`, not red.
  NOT-APPLIED is the runner's `BAD_PATTERN`, and `SYNTAX_ERROR`; both are caught before the suites run (`:1144-1155`), unchanged, red for any row.
- No other row declared. Clean control, `_EXPECTED_EXECUTED`, `_EXPECTED_XFAIL_IDS`, the child runner: unchanged.

**Commands and output** (`OMP_NUM_THREADS=2`, `~/venvs/torch/bin/python3`, one at a time, cwd the scratch tree; READY r5 used
`/opt/tfm-gemini/venv/bin/python`, same ranges and `timeout 80s`). Logs: `logs_partA/`.

| Command | rc | Result |
|---|---|---|
| `timeout 80s $PY tests/test_scraper_fetch_transport_mutants.py --clean-only` | 0 | `clean control: GREEN (main=65, s536a=26, s545a=41, s553a=46)`, 12 s |
| `... --mutants 1 15` | 0 | 15 killed, 44 s |
| `... --mutants 16 25` | 0 | 10 killed, 18 s |
| `... --mutants 26 35` | 0 | 10 killed, 15 s |
| `... --mutants 36 45` | 0 | 10 killed, 19 s |
| `... --mutants 46 55` | 0 | 9 killed; `#55 r3 G2: malformed listed path '//' accepted: SURVIVED, declared equivalent (_robotparser_step1 refuses every '//', scheme and host path by itself; no answer differs on 2.6M paths (docs/drafts/fetch_transport_attack6_20261222/ATTACK_s587a.md, B4))`, 32 s |
| `... --mutants 56 66` | 0 | 11 killed, 34 s |
| `timeout 450s ... ` (full run, no range; over the 80 s limit, run once to show B4's point) | 0 | 65 killed, #55 declared equivalent, 100 s |

Total over 1 to 66: 65 killed, 1 declared equivalent, 0 problems. Round 5 had rc 1 on 46-55.

**Proofs that the declaration cannot hide a fault** (minimal copies `~/s591a_scratch/proof1..3`: `utils/scraper_fetch_transport.py` and the six transport test files):

| Proof | Planted change | Command | rc | Output |
|---|---|---|---|---|
| 1 | row 54 declared too | `--mutants 54 55` | 1 | `#54 r3 G1: lookup wait omits deadline bound: PROBLEM (declared equivalent but KILLED by main:TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup; remove the declaration)`; #55 declared equivalent |
| 2 | row 55's old text begins `PROOF 2 NO-OP TEXT THAT MATCHES NOTHING` | `--mutants 55 55` | 1 | `#55 r3 G2: malformed listed path '//' accepted: BAD_PATTERN (matched 0 times, expected 1)` |
| 3 | declaration names `r3 G2: some other row name` | `--mutants 55 55` | 1 | `#55 ...: PROBLEM (declared equivalent names 'r3 G2: some other row name', row differs)` |

**Other suites** (script form, `PYTHONDONTWRITEBYTECODE=1`):

| Command | rc | Counts |
|---|---|---|
| `timeout 300s $PY tests/test_scraper_fetch_transport.py` | 0 | 65 run, 65 pass, 4 s |
| `timeout 300s $PY tests/test_scraper_fetch_transport_attack_s553a.py` (names the runner) | 0 | 47 run, 42 pass, 5 expected failures, 20 s |
| `timeout 300s $PY tests/test_scraper_fetch_transport_attack_s565a.py` (runs the runner; its no-op row still prints SURVIVED and rc 1) | 0 | 14 run, 13 pass, 1 expected failure, 56 s |
| `FETCH_TRANSPORT_ROOT=$PWD timeout 300s $PY ~/s591a_inputs/ft/fetch_transport_attack6_20261222/tests_s587a.py` | 0 | 16 run, 16 pass, 37 s |

`tests_s587a.py`'s B4 pin (`test_pin_row_55_cannot_be_killed`) compares `_is_valid_path` with and without row 55's mutation
directly; it does not run the runner. It still passes and needs no change. File left alone, read in place (inputs hash check after: 0 not OK).

**For the owner.** None.

**Stopped on.**
- The runner's pointer names `docs/drafts/fetch_transport_attack6_20261222/ATTACK_s587a.md`. That folder is not in the repository nor in
  either package; it is only in the lead's inputs. It must land at that path, or the pointer dangles. Landing prep, not a choice.

## Part B. Notice writer: the read function reports the fixed write failure

**Set-up.** `~/s591a_scratch/partB`, `git clone --no-hardlinks`, detached at `9f3db39`. `install -m 644` of every file under
`utils/ tests/ docs/` of `g916a_package`, then of `g918a_package`; the five g918a files compared equal by sha256 (`MATCH`). numpy fallback blocks untouched.

**Change.**
- `utils/owner_notice.py:1625`: `_parse_closed_lines(raw)` became `_parse_closed_lines(raw, fail_on_resource_error=True)`.
  Round 2 passed no argument, so the default `False` applied. `_parse_closed_lines` (`:1376-1434`) sets a flag inside the
  `except (RecursionError, MemoryError)` and calls `_fail_write()` (`:355-356`, `raise NoticeWriteError(NOTICE_WRITE_FAILED) from None`)
  after the handler, so the error has no cause and no context. The depth check (`:1394`) still skips a line over the cap before any parse.
- **Docstring:** no sentence in the module says the read function raises no write failure. The module docstring (`:2`) and
  `read_owner_notices`'s docstring (`:1620`, "Return well-formed closed v1 and v2 notices from path, unchanged.") say nothing on failures. Nothing changed there.
- `tests/test_owner_notice_attack_s581a.py:371-410`, new class `ReaderResourceError` (three tests). In s581a because the round-2 reader
  A1 tests (`Round2Checks.test_A1_depth_128_read_129_...`, `:298`) and the MemoryError keep test (`:259`) live there, and A1 is this file's finding.
  - `test_s591a_good_line_resource_error_is_the_fixed_write_failure`: three good stored lines; `json.loads` raises MemoryError, then
    RecursionError, only on the second line. Each: `NoticeWriteError`, `code` and `args` `NOTICE_WRITE_FAILED`, `__cause__` and `__context__` None,
    and the read returns nothing (the would-be partial list of one is not handed back).
  - `test_s591a_line_over_the_depth_cap_is_still_skipped`: three good lines, a 129-level line, a fourth good line: 5 lines stored, the 4 good ones read back equal.
  - `test_s591a_clean_file_reads_as_before`: three good lines read back equal; a missing file reads `[]`.

**Commands and output** (`OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, `timeout 300s ~/venvs/torch/bin/python3 tests/<file>.py`, script form, one at a time). Logs: `logs_partB/`.

| Stage | test_owner_notice | test_owner_notice_attack_s572a | test_owner_notice_attack_s581a |
|---|---|---|---|
| Before (round 2 as delivered) | rc 0; 23 run, 23 pass | rc 0; 19 run, 18 pass, 1 expected failure | rc 0; 17 run, 15 pass, 2 expected failures |
| Red (new tests, round-2 module) | not run | not run | rc 1; 20 run, 1 fail (`test_s591a_good_line_resource_error_is_the_fixed_write_failure`: `NoticeWriteError not raised`), 2 expected failures |
| After (fix) | rc 0; 23 run, 23 pass | rc 0; 19 run, 18 pass, 1 expected failure | rc 0; 20 run, 18 pass, 2 expected failures |
| Mutant: `fail_on_resource_error=False` at `:1625` | rc 0; 23 pass | rc 0; 18 pass, 1 expected failure | rc 1; 1 fail, the same new test only |

The brief's "21 pass" for `test_owner_notice` is round 1's count (READY r2:38). Round 2 added two tests: 23 (READY r2:45), as measured here.
The mutant was planted with `sed` in the scratch module, run, and the module copied back; sha256 equal to the fixed file after (`RESTORED_SAME_HASH`).

**Callers of `read_owner_notices`.**
- At base, `git grep` finds none: the module is not on main.
- With the packages laid down, `git grep --untracked` outside the test files and docs finds only the module itself (`:60` export, `:289` message, `:1619` definition).
  No production caller exists, so no caller can crash where it used to continue.
- Test callers: `tests/test_owner_notice.py` (`:706, 1245, 1301, 1388-1481, 1786, 1849, 1936, 1998, 2042, 2094, 2114, 2171`),
  `tests/test_owner_notice_attack_s572a.py` (`:133, 140, 198, 275, 309, 320, 328, 346`), s581a (`:78, 102, 176, 257, 262, 304, 312, 314, 321`).
  None injects a resource error except s581a `:262` (`test_KEEP_no_raw_memory_error_from_a_line`): it now gets `NOTICE_WRITE_FAILED`
  where round 2 returned `[]`; it goes through `self.code` and asserts only that no raw MemoryError escapes, so it passes unchanged.
- Main's v1 reader (`pool_contract.py:557-569`, READY r2 limits) is a different function, untouched.

**For the owner.** None. No caller would now crash.

**Stopped on.**
- Round-1 brief Public API item 4 (no `NoticeWriteError` from the reader, per READY r2:75) is not in the module and not in the inputs. It now differs from the code. The ruling decides it; I did not edit any brief.

## Files in this folder

- `partA_row55.diff`: on top of the round-5 runner (`g917a_package`). `test_scraper_fetch_transport_mutants.py`: the whole changed runner.
- `partB_reader.diff`: on top of round-2 `utils/owner_notice.py` and `tests/test_owner_notice_attack_s581a.py` (`g918a_package`).
  `owner_notice.py` and `test_owner_notice_attack_s581a.py`: the whole changed files (land at `utils/` and `tests/`).
- Both diffs checked: applied with `git apply` onto copies of the round-5 and round-2 files in a fresh `git init` folder; result equal to the new files.
- `logs_partA/`, `logs_partB/`: every run cited above. `SHA256SUMS`: every file here except itself.

Nothing here measures hit rate.

Base: 9f3db39d86c9fb0d4250f2431c773d5e0c65ec4f (base 9f3db39, main 9f3db39 at start)

Proof and scratch folders: `~/s591a_scratch/` (partA, partB, proof1, proof2, proof3, dA, dB, chkA, chkB, logsA, logsB). No proof folder elsewhere.
