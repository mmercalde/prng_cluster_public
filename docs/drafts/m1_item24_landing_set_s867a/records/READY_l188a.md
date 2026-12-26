# READY l188a: item 24 refitted, told after 24 hours, released as not counted after 48 (M1 item 24)

## Prior record

**Searches run** (worktree at `7e81968` plus `main_7e81968_to_53f2404.diff`):
- `grep -nEi "24 ?h|48 ?h|item 24|release_wait|WAIT_TIMEOUT" docs/TODO_CONSOLIDATED.md`: no row of item 24 itself.
- `grep -rnl "release_wait\|item24\|item 24\|m1_item24" docs --include=*.md` (covers the catalog, `TB_RULING_*`, `TB_RULING_REQUEST_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, the to-do list, backlog, leads and `docs/exchange/`): the landing records of items 6, 41, 45 and 50 and `X-M1-ITEM6_R1` mention it.
- `grep -rnE "stage_release|RealStager|--real"` over all `*.py`, `*.sh`, `*.json`, `*.service`, `*.timer`: the callers (section 3).

| Subject | Label | Where |
|---|---|---|
| 24 and 48 hours, first publication, not counted | ALREADY RECORDED | `docs/exchange/to_beta/X-DESIGN-1219_R1_ALPHA_REVIEW_REQUEST_two_design_questions.md`, `docs/exchange/from_beta/X-DESIGN-1219_R1_BETA_REVIEW.md` |
| Findings A to E, GAP 1 to 20 | ALREADY RECORDED | `ATTACK_l064a.md` (input) |
| Item 24 on the real stream | NEW | section 3 |
| One test of `tests/test_dataset_release.py` goes red | NEW | section 5 |

CHANGES A RULING: none. **Not searched:** the ruling file (`logs/` is not here), other hosts, SER8, the private repository.

Base: `53f2404`, given as worktree HEAD `7e81968ead690082fd795445575d18b742b8c588` plus the lead's diff (I had no full sha of `53f2404`). Input sums: all right.
Proof and scratch folders: none left. All were under `/tmp/l188a_s` and `/dev/shm/l188a_t` and are removed.

## 1. What TFM can now do

All of it only with the switch on (`configs/release_wait.json`, shipped `"enabled": false`), and only when `--release` is called.

| What | Where in `scripts/stage_release.py` | Test |
|---|---|---|
| A **real** draw that waits for its grade is told after 24 h and released as not counted after 48 h; the next stage goes on | stage `:1123-1135`, release `:1958-1988` | `test_i24_a_real_draw_is_told_and_then_released_as_not_counted` |
| A real draw graded in time is counted, with no notice | `_release_checks` | `test_i24_a_real_grade_in_time_is_counted` |
| A real candidate that cannot be read is told at once and after 24 h | `tell_damage` `:1730` | `test_i24_a_real_candidate_that_cannot_be_read_is_told` (3 cases) |
| A killed real stage or timeout release is finished by the next call, once | `_pending_timeout`, `_start_clock` | the two `test_i24_..._crash_after_every_write` |
| The owner's first release and `--backlog` are not timed; no option changes the times of the real stream | `:1123`, `:1984`, `:2143` | the first test above and `test_i24_a_backlog_release_...` |
| The same on a practice stream, as in the package | as before | `tests/test_item24_release_wait.py`, 65 of 65 |

No version name, digest or draw value of a waiting draw is in any output or notice (checked in these tests).

## 2. The refit

- `pool_contract.py` and `tests/test_stage_release_k3.py` merged without a conflict. One planted fault of K3 (MS15) needed a new anchor.
- `utils/release_publication.py`, `configs/release_wait.json` and `tests/test_item24_release_wait.py` are the package's, byte for byte.
- In `scripts/stage_release.py`, 17 places had to be placed anew:

| Place | Main | Package | Result |
|---|---|---|---|
| Imports, constants | item 6's; the card setting only on the command line | `monotonic`, two helpers; card setting at import | main's, plus the package's names. The card setting stays main's |
| `build_parser` | before the project imports, with `--real` and `--re` | `--release-wait-config` | main's, plus that option |
| Fault classes | `_LastCheck`, bindings | `EvidenceFault`, `ClockFault` | both |
| `stream_paths` | 8 paths | plus publication record and ledger | both. The real guard also looks at the publication record; the ledger is left out of it, as on main (`:437`) |
| `read_pointer` | lineage before the target file | file roles, lineage after | main's order with the package's roles |
| Dry run | `_release_checks` directly | policy and clock first | package's |
| `do_stage` | `_version_of`, `_write_candidate` split out | policy, clock, reuse of a written file | main's two functions, package's steps. `_open_publication`, `_wait_marks`, `_start_clock` hold what the real stage shares |
| `RealStager`, real status | item 6 | not there | main's, plus section 3 |
| `_load_delay` | `Refused` | role and stage text | package's |
| `_require_known` | one function for both roads | the same inline, with the lost-receipt case | main's function with that case |
| `_release_checks`, successor check | inline | `_candidate_keys` | package's |
| `_release_checks`, grades | `to_grade` for the backlog road | waiting, hard, timeouts | both |
| `_reconcile_release_record` | never copies a line with a `kind` | without that | main's |
| `do_release` | one road, `real` | split in three functions | package's split, carrying `real` |
| After the grade lock | config, successor and approval asked again | known and ledger locks | main's first, then the package's |
| Releasing line | bootstrap line; a standing line is not written twice | timeout decision | both; a timeout has its own way back |
| `main`, last lines | `_run`, `_run_real` | old `main` | main's |

## 3. The real road

- **As the package stood, 24 and 48 hours acted on practice streams only.** Item 6's real stage opened no clock and its release knew no policy. About 45 program lines in `scripts/stage_release.py` were missing, so I built them (section 1, first five rows).
- **No program asks for the release again and again.** The scraper calls the real stage (`daily3_scraper.py:678`). `--real --release` has no caller; nothing under `agents/` makes that call (`watcher_loop.py:413` and `:1444` only read). On practice streams `scripts/practice/run_practice_loop.py:605` asks once, after a settled grade.
- **What is missing, named and not built:** one repeated call of `stage_release.main(["--root", R, "--stream-id", S, "--real", "--release"])`, for example from WATCHER's `run_daemon` (`agents/watcher_agent.py:5115`). Without it a real draw still waits without end and nobody is told, switch on or off. I did not trace who grades a real candidate.
- The real stream itself is off while `configs/real_stream.json` is absent.

## 4. The tests that follow, and off

- **Guard test:** `test_i6_fix1_any_other_second_name_is_refused` gets a ninth case, a second name on the publication record. Two stand-ins (`:1111`, `:1466`) take the new arguments; what they check is unchanged. The planted faults for these three are caught (`plants.txt`: G1, S1, S2).
- G2 plants a fault in main's own line in `_own_part`. It is not caught, because the pointer read refuses the file anyway. This package does not change that line.
- **My ten faults in the real road:** all caught (R1 to R10).
- **The six anchors** in `tests/test_seal_damaged_b133.py` follow the new text; the faults are the same.
- **Off is off:** `off_l045a.py`, unchanged: **0 of 6,649** steps differ. `real_off_l188a.py`, new, for the real road: **0 of 2,928**. I did not run the five odd kinds of l064a's finding E again; for a practice stream they stand.

## 5. What was run

One test process at a time, two threads. Largest memory measured: 562 MB. No memory stop.

| Test | Result |
|---|---|
| `test_item24_release_wait.py` (as a script) | 65 of 65 |
| `test_stage_release_k3.py`, plain and `--mutants` | 15 of 15; 22 of 22 |
| `test_stage_release_u3.py` | 316 passed |
| `test_seal_damaged_b133.py`, plain and `--mutants` | 56 of 56; 87 of 87 (MB69: see below) |
| `test_b179_...`; `test_lost_receipt_b193.py`; `test_scraper_u4.py` | 13; 14; 161 passed |
| `test_item54_inputs.py`; `test_practice_loop_item54.py`; `test_practice_streams.py` | 67; 46; 33 passed |
| 24 more files that name the changed code | 23 green, one red (next line) |
| **`test_dataset_release.py`** | **1 failed, 45 passed; main: 46 passed** |

- **The red one:** `test_a_bootstrap_line_copied_by_the_repair_step_stops_no_read` forbids every read outside its folder, and the stage step now reads its switch file. The cause is the test's set-up. The file is not on my list, so I did not change it. `beside_test_dataset_release.diff` makes it 46 of 46. **It must land with the package.**
- K3's control needs `K3_BASELINE_REV=b7c5e93`. With the file's default revision the control fails, because that old revision lacks a function.
- B133's planted fault MB69 is missed most times when the scratch folder is in memory, on main too (4 of 5). On disk it is caught, 5 of 5.
- **Fixed paths:** none of the files run holds `/home/michael/distributed_prng_analysis`. Folders: item 24 `:19`; K3 `:73`; B133 `:104-105`; B179 `:44`; B193 uses B133's; u4 `:191`; practice streams `:59`, its own folder below this tree's `data/`; the others pytest's `tmp_path`, a temporary folder, or a folder variable that I set to scratch.
- **Not run:** `test_grading_link.py` beyond its nine `G0` gates (over 100 s, and it fits small models); the WATCHER, walk-forward and loop files that name `pool_contract`; `test_c13_audit_result_g.py`; anything of items 45 and 47.

## 6. What stands in the way of landing it switched on

Real road, switch on, `--release` asked every six hours for 20 days (`ab_l188a.txt`). Line counts are estimates; nothing here is built. The practice column is l064a's finding, not run again.

| Finding | In an ordinary week? | What he sees | Lines to close |
|---|---|---|---|
| A, candidate pointer lost | No, a file must be lost | Real: told; the next stage heals it, a waiting draw leaves at 48 h, a graded one is counted. **If the next stage also brings a new day's draws (GAP 15): told, then held for good.** Practice: a graded draw is held | about 5 real, 10 practice |
| B, first version file lost | No, a file must be lost | Told at once and at 24 h; staging again is refused; held | about 3 |
| C, intake log lost | No, a file must be lost | Told at once and at 24 h; held, graded or not | about 5 |
| D, version file cannot be opened | No, rights or disk must fail | Real: now told at once and at 24 h; held until it can be opened. Practice: told to nobody | 0 real, 6 practice |
| GAP 13, switched on while a draw waits | Once, on the day of switching | Nothing: no notice, no timeout for that one draw; a grade still releases it | about 3 |

- None of the five loses or changes a result.
- **The state backup waits as long as a draw waits.** Off, a draw without a grade holds it without end. On, with a caller, it is held for about 48 hours. In A (new day), B, C and D it stays held until a person acts, but he is told.
- **GAP 13 cannot happen on the real stream if the switch is on before its first stage.** That stream is off, so no real draw waits today.
- **What forbids "on" in this landing is in the tests, not in the program.** With the file set to `true`, shared test set-ups stage without a delay file and are refused: K3 7 of 15 gates red, B133 56 of 56, B193 14, B179 7, s474a 11, s519a 6, item 24 3 and the practice loop 1.
- One shared line in K3's `base_args` that names an "off" settings file turned K3, B193, B179, s474a, s519a and item 24 green in a scratch tree, and B133 but for two tests that need git history the tree lacked. The practice loop's one test needs `delay_config` in its stand-in.

**My word: on, before the first real stage, with those test lines in the same landing; an endless silent wait is worse than any of the five, and A to D need damage first.**

## 7. What turns it on

1. Set `"enabled": true` in `configs/release_wait.json`, with the test lines above.
2. Run the named suites again with it on.
3. For real draws: the repeated release call of section 3, and the owner's `configs/real_stream.json`.

## 8. Limits

- l064a's limits stand for practice streams (its section 8). On the real road A and D are better, as section 6 says.
- On the real road, a config that changes while the release waits for the grader is told as a "release record" fault.
- A real draw staged while the switch was off is timed only if the stream had a publication record already (read from the code, not run).
- The publication record lies in the stream root as `release_publication.json`. Git ignores it there. I did not check whether the state backup copies it.
- Made-up draws, one process, a set clock; a crash is an exception that nothing catches. Nothing here measures hit rate: TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## 9. Landing

- `package_l188a.diff` applies on `53f2404` with `--check --whitespace=error-all`. Eight files: the package's six, `tests/test_stage_release_u3.py`, `tests/test_seal_damaged_b133.py`.
- **Git ignores `configs/release_wait.json` (`.gitignore:41`): it needs `git add -f`.** Without the file the switch is off.
- Land `beside_test_dataset_release.diff` with it.
- No other agent has attacked this refit yet.
