# READY l193a: item 24 with the findings of its read closed (M1 item 24)

This is the whole READY. The READY of l188a is not needed.

## Prior record

**Searches run** (worktree at `53f2404`):
- `grep -rlni "item 24"`, `"release_wait"` and `"left behind\|left by a crash"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. On item 24: `X-M1-ITEM6_R1` (request) and `X-DESIGN-1219_R1` (request and review). No row in the to-do list.
- `grep -rln "release_wait\|item24" docs/drafts`: item 6's landing files name it. I read the file names only.
- `READY_l188a.md` and `ATTACK_l190a.md`, read in full.

| Subject | Label | Where |
|---|---|---|
| 24 and 48 hours, not counted | ALREADY RECORDED | `X-DESIGN-1219_R1`, request and review |
| BREAK 1, GAP 1 to 5, F1 to F8 | ALREADY RECORDED | `ATTACK_l190a.md` |
| Findings A to D, GAP 13, GAP 15 | ALREADY RECORDED | `READY_l188a.md` section 6 |
| The four corrections and `switch_on_l193a.diff` | NEW | sections 2 and 5 |

CHANGES A RULING: none. **Not searched:** the ruling file (`logs/` is not here), other hosts, SER8, the private repository.

Base: `53f2404354a358b7b78569401072b2d4d0920838`. Input sums: all right.
Proof and scratch folders: none. `/tmp/l193a_s` held them all and is removed.

## 1. What TFM can now do

Only with the switch on (`configs/release_wait.json`, shipped `"enabled": false`), and only when `--release` is called. S = `scripts/stage_release.py`, U = `tests/test_stage_release_u3.py`.

| What | Where | Test |
|---|---|---|
| A real draw without a grade is told after 24 h, leaves as not counted after 48 h, and the next stage goes on | S:1011, S:1972, S:2029 on | U:2046 |
| A real draw graded in time is counted, with no notice | S:1526 | U:2087 |
| **New:** after a stage that was killed, the 48 hours start when the candidate pointer is written | S:1129-1131, S:1353-1358, S:1397-1398 | U:2191, U:2227 |
| **New:** a cut last line in the grade file holds only a candidate with a draw that still lacks a settled grade | S:1631 | U:2240 |
| **New:** a refused real release that was told to the owner prints one fixed word | S:184, S:1236, S:2175 | U:2260 |
| A real candidate that cannot be read is told at once and after 24 h | S:1744 | U:2107, U:2288 |
| A killed stage or timeout release is finished by the next call, once | S:1873 | U:2128, U:2151 |
| The owner's first release and `--backlog` are not timed; no option changes the times of the real stream | S:1972 | U:2046, U:2179 |
| The same on a practice stream | as before | `tests/test_item24_release_wait.py` |

## 2. The findings

**BREAK 1: closed.** When the stage takes over a version file that a kill left, the candidate pointer now carries `release_wait_from`, the time at which it is written. The clock starts there.
- This also holds when the stage is killed again before the receipt is saved, and when the publication record is lost later.
- A start that is no time, or lies before the version file, is refused with `CANDIDATE_PUBLICATION_TIME_INVALID` and told.
- Receipts know one more source word for this: `pointer` (`utils/release_publication.py:59`).
- P1 again, unchanged:

| Candidate appears after the kill | Left after the pointer, before | Now |
|---|---|---|
| 0.5 h | 47.5 h | 48.0 h |
| 6 h | 42 h | 48.0 h |
| 23 h | 25 h | 48.0 h |
| 30 h | 18 h | 48.0 h |
| 49 h | 0 h | 48.0 h |

**GAP 2: closed.** Both draws graded and a cut last line: on releases and counts at the first call, as off does (P9). With one draw ungraded it is held and told, as before. A whole line that is no record still holds.

**F3 and F5: caught**, one test each (U:2278, U:2288). The nine faults I planted in my own lines are caught too (11 of 11).

**GAP 3: closed for the release, three lines.** The five cases of the read now print `GRADE_FILE_INVALID`, `INTAKE_RECEIPT_MISSING`, `RELEASE_DELAY_INVALID`, `RELEASE_DELAY_EXCEEDS_TIMEOUT` and `TIMEOUT_POLICY_DISABLED`.
- With the switch off the sentences stay as on main, because off must equal main. The last word above is the exception: it needs a timeout decision that main cannot have.
- The real stage still prints sentences.

**Not touched, as ordered:** GAP 1, GAP 5, the nits.

## 3. Off is off

`real_off_l188a.py`, unchanged, on main and on this package: **0 of 2,928 steps differ.** I did not run the practice-stream comparison (`off_l045a.py`) again; it was not among the inputs. l188a had 0 of 6,649.

## 4. What was run

One test process at a time, two threads. Largest peak 558 MB. No memory stop, nothing refused.

| Test | Switch off | Switch on |
|---|---|---|
| `test_item24_release_wait.py` | 65 of 65 | 65 of 65 |
| `test_stage_release_u3.py` | 335 passed | 335 passed |
| `test_stage_release_k3.py` (`K3_BASELINE_REV=b7c5e93`), plain; `--mutants` | 15 of 15; 22 of 22 | the same |
| `test_dataset_release.py` | 46 passed | 46 passed |
| `test_seal_damaged_b133.py`, plain; `--mutants` | 56 of 56; 87 of 87 | the same |
| `test_b179_no_final_before_target.py` | 13 of 13 | 13 of 13 |
| `test_practice_streams.py` | 33 passed | 33 passed |
| `test_practice_loop_item54.py` | 46 passed | 46 passed |
| `test_lost_receipt_b193.py`; `test_attack_s474a.py`, `s490a`, `s495a`, `s519a` | not run | 14; 13, 8, 6, 7: all pass |

Probes (`probes_l193a.txt`):
- P2, a real kill after each file call: 63 kills, none early, stuck, double or changed.
- P7, 23 kinds of damage: no early release, no leak, only fixed words.
- P4, P5 and P6 end as in the read, apart from the fixed word in P4.

**Fixed paths.** None of the files run holds `/home/michael/distributed_prng_analysis`. Their pointer, ledger and seal names lie under:
- item 24 `:19`, dataset release `:105`: a temporary folder; U: pytest's `tmp_path`.
- K3 `:73`, B133 `:104-105`, B179 `:44`: a folder variable that I set to scratch. B193 and the four attack files use the same variables.
- Practice streams `:59`: its own folder below this tree's `data/`, removed by the test. It names `daily3` files of the tree at `:597` for a path check only.
- Practice loop `:51-59`: `tmp_path`.

**Not run:** `test_scraper_u4.py`, `test_item54_inputs.py`, `test_grading_link.py`, the WATCHER and walk-forward files, P3 and P8 of the read, anything of items 16, 45 or 47, training.

## 5. The switch: both answers are ready

- **Off:** land `package_l193a.diff` alone.
- **On:** land `switch_on_l193a.diff` on top. It holds the switch, one shared set-up in K3 (`base_args` names an "off" settings file, because those gates check the ordinary release), and two arguments in one practice loop stand-in that the real loop already passes.

Which one lands is the owner's decision.

**What forbids "on" now:** I know of nothing in the program or in the tests named above. These stand and are not closed by either answer:
- **No program on main asks for the real release again and again.** That is item 16. Until it lands, a real draw still waits without end, on or off.
- The real stream is off while `configs/real_stream.json` is absent. That file is the owner's.
- When the grader fails, item 16's loop stops before it asks for the release (GAP 5, item 16).
- A lost first version file, a lost intake log, or a lost candidate pointer together with a new day's draws hold a draw until a person acts. He is told. Five kinds of damage by hand are not told by this package (GAP 1); by the read, item 16's loop tells him.
- Switched on while a draw waits, that one draw may not be timed (GAP 13). On before the first real stage, this cannot happen.

**Which run turns it on:** no run. The setting does, at the first real stage after it.

## 6. Limits

- A version file taken over while the switch was **off** gets no start mark, because off must write the same bytes as main. If the switch is then turned on while that draw waits, and the stream already has a publication record, its 48 hours count from the old file time. I read this in the code and did not run it.
- If a candidate pointer is lost after its receipt was saved, the 48 hours still count from the first publication, as designed.
- The release delay setting still counts from the version file's time.
- Made-up draws and a set clock; no two processes raced; a power cut was not tried.
- Nothing here measures hit rate: TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## 7. Landing

- `package_l193a.diff` applies on `53f2404` with `--check --whitespace=error-all`. Nine files; `tests/test_dataset_release.py` is in it, so no diff beside it is needed.
- `switch_on_l193a.diff` applies on top with the same check. `delta_since_l188a.diff` is for reading only.
- **Git ignores `configs/release_wait.json` (`.gitignore:41`): it needs `git add -f`.** Without the file the switch is off.
- Program lines new or changed since l188a: 21 (20 in S, 1 in `utils/release_publication.py`).
- No other agent has attacked this round yet.
