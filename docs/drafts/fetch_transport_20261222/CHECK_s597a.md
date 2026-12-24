## Prior record

**Result, Part A (transport runner, row 55): HOLDS** on Python 3.10.12. One gap (A1): under the newer URL rule of Python 3.11.17 row 55 is not an equivalent, and the runner would still print it as one, exit 0.
**Result, Part B (notice reader): HOLDS** for the ruled change: no shortened list came back in any case tried. One gap (B1): in four other steps of the same read a raw MemoryError or RecursionError still comes out, not the fixed failure.
**Ready for Beta: yes, both,** with A1 and B1 written in the request as limits, or fixed first (see "For the owner"). No BREAK.

**Searches run** (tracked files at base): `git grep -liF -e "<term>" -- docs CLAUDE.md AGENTS.md`, which covers `PROJECT_FILE_CATALOG`, `TB_RULING_*`, `TB_RULING_REQUEST_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT`, `TODO_CONSOLIDATED`, `BACKLOG`, `LEADS` and `exchange/`. Terms: `known equivalent`, `row 55`, `read_owner_notices`, `owner_notice.py`, `urlunparse`, `urlunsplit`, `67693`: no hit. `#55`: the X-FETCH-TRANSPORT R1 request and review (both older than the round-5 rule), and `CHAPTER_3_ALIGNMENT_AUDIT.md` (not opened).
Also read or searched in the inputs: `RULING_2142.txt`, the s591a brief and READY, `ATTACK_s587a.md` (B4), `ATTACK_s581a.md` (A1), `READY_owner_notice_r2.md`, READY round 5 (Python version lines).

| Item | Label |
|---|---|
| Row 55 survives as an equivalent; declaring it | ALREADY RECORDED (ATTACK_s587a B4; owner 9:42 PM) |
| The reader gives the fixed write failure | ALREADY RECORDED (owner 9:42 PM) |
| A1: the equivalence depends on the Python version | NEW |
| A2: an empty reason passes; "only row 55" is a comment | NEW |
| B1: raw error from four other steps of the reader | NEW as a finding. The raw re-raise at the file read is open in the code (`utils/owner_notice.py:1366-1370`) |
| Raw RecursionError with a nearly empty stack | ALREADY RECORDED for the append path (READY r2, Limits) |

**Not searched:** VM101, SER8 archives, the private repository, project files outside the repository.

Base: 9f3db39d86c9fb0d4250f2431c773d5e0c65ec4f (HEAD checked first, equal)
Scratch folder: `~/s597a_scratch/` on the Kamrui (partA, partB, r2tree, fa, base, site, logs, and the probe scripts). No proof folder.
Python 3.10.12, `OMP_NUM_THREADS=2`. The 4 GB limit was read from the job's own memory group. Peak 1.4 GB, no memory kill, nothing STOPPED-MEMORY. Test suites ran one at a time, each started with 11 GB or more available. Small probes (path comparison, reader stubs) sometimes ran beside a suite.

## 1. Packages and counts

`sha256sum -c`: all lines OK for the lead's inputs, the four packages and s591a's folder. Both diffs apply with `git apply`, and the results equal the delivered whole files (`cmp`).

| Run | rc | Count | READY says | Same |
|---|---|---|---|---|
| runner `--clean-only` | 0 | 65, 26, 41, 46 | same | yes |
| runner 1-15, 16-25, 26-35, 36-45, 56-66 | 0 each | 15, 10, 10, 10, 11 killed | same | yes |
| runner 46-55 | 0 | 9 killed, #55 declared | same | yes |
| runner, full | 0 | 65 killed, #55 declared, 106 s | same (100 s) | yes |
| `test_scraper_fetch_transport` | 0 | 65 pass | same | yes |
| `..._attack_s553a` | 0 | 47 run, 5 expected failures | same | yes |
| `..._attack_s565a` | 0 | 14 run, 1 expected failure | same | yes |
| `tests_s587a.py` | 0 | 16 pass | same | yes |
| notice suites before (main, s572a, s581a) | 0, 0, 0 | 23; 19 with 1 xf; 17 with 2 xf | same | yes |
| red: new tests, round-2 module (s581a) | 1 | 20 run, 1 fail | same | yes |
| notice suites after | 0, 0, 0 | 23; 19 with 1 xf; 20 with 2 xf | same | yes |
| flag back to `False` (`utils/owner_notice.py:1625`) | 0, 0, 1 | only `test_s591a_good_line_resource_error_...` fails | same | yes |

xf = expected failure. The runner's 66 mutant lines are equal, line by line, to those in s591a's logs.

## 2. Part A: can the declaration hide a fault?

Command: `python tests/test_scraper_fetch_transport_mutants.py --mutants N N`, in a small copy per case (`faults.py`). The clean control was green in each. Log: `logs/A_faults_*.log`.

| Planted | rc | Printed |
|---|---|---|
| rows 1, 20, 40, 54, 66 declared, one at a time | 1 each | `PROBLEM (declared equivalent but KILLED by ...; remove the declaration)` |
| row 55's pattern broken | 1 | `BAD_PATTERN (matched 0 times, expected 1)`. This is the runner's word for NOT-APPLIED |
| row 55's mutation accepts `//` paths | 1 | `PROBLEM (declared equivalent but KILLED by ...test_r3_g2_malformed_listed_path_refused; ...)` |
| row 55's mutation refuses every path | 1 | `PROBLEM (main:TEST_ERROR:...)` |
| child for row 55 sleeps (limit cut from 75 s to 20 s in the copy) | 1 | `PROBLEM (main:TIMEOUT:child timed out)` |
| reason text deleted | 1 | the runner stops with a raw `IndexError` at line 1186, after the suites. Red, but not a clear message |
| reason text set to `""` | **0** | `SURVIVED, declared equivalent ()` (A2) |
| declaration removed, variables `DECLARED_EQUIVALENTS` and `_DECLARED_EQUIVALENTS` set to 55 | 1 | `SURVIVED (none)` |
| argument `--declared 54` | 2 | `unrecognized arguments` |

- **From outside the file: no.** The dictionary is a literal (`:68`) with one reader (`:1174`). The runner reads no environment variable; it only passes the environment on to its children (`:1040`).
- **Clean control and expected counts: no dependence.** `_run_clean_control`, `_run_child_suite`, `_EXPECTED_EXECUTED` and `_EXPECTED_XFAIL_IDS` never read the declaration. The control and counts were the same with every planted declaration.
- **Equivalence at a tenth of the size:** 246,874 paths, 41,962 of them starting with `//`, 135,585 accepted. **0 answers differ** on Python 3.10.12 (`paths.py`).

### A1 (GAP). The equivalence is true for this Python, not for every Python

The reason text says `_robotparser_step1` "refuses every '//'". That rests on `urllib.parse.urlunsplit`, which drops an empty authority in 3.10.12: `////a` becomes `//a`, so the path is refused. Newer versions keep `////a` as it is.

- Measured on this machine's `/usr/bin/python3.11` (3.11.17): `urlunparse(urlparse("////a"))` gives `////a`. The same 246,874 paths give **251 differences**, such as `//////` and `/////a`. The older check refuses them; with row 55's mutation they are accepted.
- **The transport itself is right on both.** The older `//` check (`utils/scraper_fetch_transport.py:915`) still refuses them. On the newer rule that check is needed.
- **The runner does not notice.** With only `urlunsplit` swapped for the newer rule on 3.10.12, row 55 prints `SURVIVED, declared equivalent`, rc 0. No suite in the runner lists a path with four slashes.
- What limits it: on real 3.11.17 the runner stops earlier, rc 1, because its clean control is red there (`test_r2_c02_wire_bytes_counted_with_overhead_allowance`; cause not looked into). READY round 5 and the R1 request name 3.10.12, and that is where the declaration is true. A system update that brings the newer rule into 3.10 would make it false in silence.
- `tests_s587a.py`'s own row 55 pin does catch it: red on 3.11.17. That file is not in the runner or the package.

Cheapest repair: put `////a` in `bad_paths` of `test_r3_g2_malformed_listed_path_refused` (`tests/test_scraper_fetch_transport.py:3273`). By reading, row 55 would then still survive on 3.10.12, and be killed, so red, under the newer rule. Not built. Adding "on Python 3.10.12" to the reason would make the text true.

### A2 (NIT). Two small holes in the declaration's form

An empty reason passes. "Only row 55 may be listed" is a comment (`:67`), not a check: a killed row goes red if declared, but a second row that really survives could be declared and turn green. It takes an edit that a reviewer would see. `tests_s597a.py` has a small test for both.

## 3. Part B: the reader

`reader.py` raises each error on the second of three good lines, at each step. Every case: files byte-identical, no file made, lock free after.

| Step | Round 2 | Now, MemoryError and RecursionError alike |
|---|---|---|
| split into lines | returned 0 lines | `NOTICE_WRITE_FAILED`, no cause, no context |
| `line.decode`, `json.loads`, depth check of the parsed line, `obj.get` | returned 2 of 3 lines | `NOTICE_WRITE_FAILED`, no cause, no context |
| path check (`lstat`), `open` | raw error | **raw error** (stubbed only) |
| reading the bytes (`:1366-1370`) | raw error | **raw error** (B1) |
| bracket scan (`:1394`) | raw error | **raw error** (B1) |
| copy into the result (`:1626`) | raw error | **raw error** (B1) |

- **Lock:** the reader never takes it. When another holder had it, it was still held after the failure. With no lock file before, there was none after.
- **Levels** (envelope included), with one good line after: 127 and 128 read, both lines returned; 129 skipped, the good line returned.
- **Empty file:** `[]`. **Missing file:** `[]`, nothing made. **One bad and one good line** (5 kinds of bad): the good line returned.
- **Mutant** (flag back to `False`): killed by the new test only.
- **Real low stack, no stub:** a stored line 20 deep with 16 to 30 frames left, or 100 deep with 16 to 110 left, now gives the fixed failure. Round 2 silently returned 1 of 2 lines there. With 15 or fewer frames left the error is raw, as before.
- **Real memory shortage, no stub** (`mem.py`: 4.9 MB file, 12 good lines, address space cut in 4 MB steps): with 8 to 36 MB to spare, the fixed failure. Round 2 returned a short list there, for example 2 of 12 lines at 12 MB. With 0 and 4 MB the error is raw, from reading the bytes. At 40 MB and more, all 12 lines. So the ruled change does its work under real shortage.
- **The 16 buildable notices:** stored lines and outputs in all six modes (112 lines, s581a's `p6_same_output.py`, fixed clock) are byte-identical before and after (`9bca3186...`).

### B1 (GAP). A raw error can still leave the reader

The four steps are reading the bytes, the bracket scan, the copy, and path check with open. It never gives a short list, so the harm the owner ruled on is gone. But a caller that catches `NoticeWriteError` would not catch this one. Only the byte read was seen under real shortage; the others are stubs. Round 2 had the same, so s591a did not cause it. The branch at `:1366-1370` re-raises only for the reader. READY's "Stopped on" does not mention it.

### Callers

`git grep --untracked` for `read_owner_notices`, for `NOTICE_WRITE_FAILED` and for the module name: **no caller outside the module and its three test files.** So none changes from continue to crash. `pool_contract.py`, `scripts/stage_release.py`, `test_lost_receipt_b193.py` and `test_seal_damaged_b133.py` match only on main's older v1 names.

| Test file | Lines that call it | Now |
|---|---|---|
| `tests/test_owner_notice.py` | 706, 1245, 1301, 1388-1481, 1786, 1849, 1936, 1998, 2042, 2094, 2114, 2171, 2174, 2256, 2290, 2362-2377, 2402 | unchanged, 23 pass |
| `..._attack_s572a.py` | 133, 140, 198, 275, 309, 320, 328, 346 | unchanged, 18 pass, 1 expected failure |
| `..._attack_s581a.py` | 78, 102, 176, 257, 304, 312, 314, 321, 391, 404, 409 | unchanged, or new and green |
| `..._attack_s581a.py:262` | reads with `json.loads` raising MemoryError | gets the fixed failure where it got `[]`; still passes, it only refuses a raw error |

READY's list for the first file leaves out 2174, 2256, 2290, 2362-2377 and 2402. Nothing follows from it.

## 4. The diffs, hunk by hunk

| Hunk | Asked for |
|---|---|
| A, `:63-74` the dictionary with row 55 | yes. The reason is one sentence with the pointer |
| A, `:1174-1177` the declared name must equal the row's name | **not asked for**; READY says so. It only adds a red case. Keep |
| A, `:1178-1188` killed is a problem, survived is accepted | yes |
| B, `utils/owner_notice.py:1625` the flag | yes |
| B, `tests/test_owner_notice_attack_s581a.py:371-410` three tests | yes |

No other line changed. Row 55's id, name and mutation are the same. READY is right that no sentence in the module said the reader raises no write failure, so no docstring had to change.

**For landing prep:** the runner points to `docs/drafts/fetch_transport_attack6_20261222/ATTACK_s587a.md`, which is not in the repository or the packages. READY says this too. It must land at that path.

## For the owner

| | Choice | Recommendation |
|---|---|---|
| A1 | (a) add `////a` to the one test list and "on Python 3.10.12" to the reason, or (b) state as a limit | **(a)**, a two-line edit. Without it, a Python update could make the declaration false with the runner still green |
| B1 | (a) give the fixed failure from the whole read, or (b) state as a limit | **(b) now, (a) before any caller is wired.** Nothing calls the reader yet, and it gives a loud error, not a short list |
| A2 | take the small test, or leave it | Leave it, or take it with A1 |

## Files here

- `tests_s597a.py`: 5 tests. On 3.10.12: 3 pass, 2 expected failures (B1, copy and byte read). On 3.11.17 the A1 test fails, as it should. Set `S597A_FT_ROOT` and `S597A_NOTICE_ROOT` to trees with the packages.
- `SHA256SUMS`.

## Limits

One machine. VM101's Python was not checked here; the R1 request says 3.10.12. The low-memory run cut address space, which is not the same as a full machine. The packages were not edited.

Nothing here measures hit rate.
