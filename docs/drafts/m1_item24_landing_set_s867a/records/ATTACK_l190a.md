# l190a: the one read of item 24's refit (M1 item 24)

**Verdict: it can land as shipped, with the switch off.** Off, the real road is the same as main. On, the 24 hours and the 48 hours work on real draws, and no checked result was lost, changed or counted twice. One thing should be corrected before the switch goes on: after a stage that was killed at one exact point, the 48 hours start too early (BREAK 1).

**BREAK 1, GAP 5, NIT 2.** Four of the five gaps are in this package; GAP 5 is in item 16.

## Prior record

Searches, in this worktree at `53f2404`:

- `grep -rnlE "release_wait|item24|item 24|left_by_a_crash|published_utc.*crash" docs --include=*.md` (covers the catalog, `TB_RULING_*`, `TB_RULING_REQUEST_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, to-do list, backlog, leads, `docs/exchange/`, `docs/drafts/`). It gave ten files: landing records of items 6, 41, 45 and 50, two item 6 files, and `X-M1-ITEM6_R1`. I counted them and did not read them in full.
- `grep -n "item 24" docs/TODO_CONSOLIDATED.md`: no row.
- `grep -niE "left by a crash|own time stamp|taken over"` over `docs/drafts/m1_item6*/*.md`: a file left by a kill is taken over with its old time stamp (recorded for item 6, without the effect on item 24).
- `ATTACK_l064a.md`: its first 140 lines and its sections from line 262; the rest only by `grep` for "torn", "stage report" and "GRADE_FILE".

| Subject | Label |
|---|---|
| 24 and 48 hours, not counted | ALREADY RECORDED (`docs/exchange/from_beta/X-DESIGN-1219_R1_BETA_REVIEW.md`, named in the READY; not opened) |
| l064a's findings A to E and its gaps, GAP 13 and GAP 15 | ALREADY RECORDED (`ATTACK_l064a.md`, READY section 6); not counted again |
| No program asks for the release on main | ALREADY RECORDED (READY section 3) |
| BREAK 1, GAP 1 to 5 | NEW, as far as the files above show |

CHANGES A RULING: none. **Not searched:** the ruling file (`logs/` is not here), other hosts, SER8, the private repository.

Set-up: HEAD `53f2404`. `sha256sum -c --quiet SHA256SUMS_lead`: no error. Both diffs apply with `--check --whitespace=error-all`.

## What TFM can do now that it could not do before

Only with the switch on, and only when somebody calls `--release`. S = `scripts/stage_release.py` of the package, U = `tests/test_stage_release_u3.py`.

| What | Where | Test |
|---|---|---|
| A real draw without a grade is told after 24 h, leaves as not counted after 48 h, and the next stage goes on | S:1123-1135, S:1958-2110 | `test_i24_a_real_draw_is_told_and_then_released_as_not_counted` |
| Of two draws in one version, the graded one is counted and only the other is not | S:2100-2110 | my probe P3, eight grade states |
| A killed stage or release is finished by the next call, once | S:1859, S:1009 | the two `..._crash_after_every_write`; my P2 |
| A candidate that cannot be read is told | S:1730 | `test_i24_a_real_candidate_that_cannot_be_read_is_told` |

## Findings

### BREAK 1: after one kind of kill, a real draw can leave before it has waited 48 hours

- **What happens:** the stage is killed after it wrote the version file and before it wrote the candidate pointer. The next stage takes that file over with its old time (S:1113-1114, S:1139). The 48 hours are then counted from the old time, although nobody could grade the draw before the pointer was there.
- **Run (P1):** the candidate appears 6 h after the kill: released as not counted after 42 h. After 23 h: 25 h. After 49 h: at the first call, with the notice in the same call.
- **How far in real life:** the old file is taken over only while the new draws are exactly the same. The next evening's draw makes other bytes and a new time (by reading). So about a day is the most that is lost, and normally only the time to the next scraper run.
- **In an ordinary week:** practically never. The kill must fall between two file writes.
- **Correction:** when a left-over file is taken over, start the clock when the candidate pointer is written. The receipt already allows a later time with a named source. I did not build or try this.

### GAP 1: five kinds of damage hold a real draw without any notice from this package

These checks belong to the real road only. With the switch on, `--release` was asked until 200 h: exit 2 every time, and no notice was written (P7).

| Damage | Answer |
|---|---|
| Stage report gone, or changed by one byte | `STAGE_REPORT_MISMATCH` |
| Release record gone | `RELEASE_NOT_AUTHORISED` |
| A version file has a second name | `STREAM_ISOLATION` |
| The released version file cannot be opened | `REAL_STATUS_INVALID` |

- **Why:** `tell_damage` (S:1730) speaks only when the candidate itself cannot be read, and `real.successor` (S:1979) refuses before the settings are read.
- **In an ordinary week:** no. A file must be lost or touched. The stage reports lie under `data/dataset_staging/runs`, which a clean-up by hand could hit; I found no line in the scraper that deletes them.
- With item 16's loop he is told at once by the loop, which then ends (by reading).
- **Correction:** let `tell_damage` also tell a refusal of the candidate's report, its place after the release, or the stream's own files.

### GAP 2: with the switch on, a torn last line in the grade file holds a graded draw

- S:1538. Both draws graded, then half a line at the end. On: refused until 200 h, told at once and at 24 h. Off, as on main: released and counted at the first call (P9). The result is not lost.
- **In an ordinary week:** no. The grader must be killed inside one write. Its next write closes the torn line.
- **Correction:** refuse for a torn line only when a draw of this candidate still lacks a settled grade.

### GAP 3: some refusals are sentences, and item 16 reads a sentence as "the program died"

- Item 16 looks for one fixed word after `REFUSED:` (`package_l171a.diff:829-849`). These give a sentence instead: torn grade file, no intake line, bad delay file, delay above 48 h, a timeout decision with the switch turned off (P4, P7).
- The loop then asks once more, ends, and tells him "the release program failed" instead of the cause. Item 24's own notice does name the cause.
- Main has such sentences too (delay and intake). This package adds some.
- **In an ordinary week:** no. **Correction:** in real mode, print the reason code that the fault already carries.

### GAP 4: four of my eight planted faults are not caught

| Fault in the new lines | Result |
|---|---|
| F1 the opened publication record is not saved | missed; from the code, the clock's own write saves it a moment later |
| F2 the arm is left out of the wait mark | caught |
| **F3 a clock fault at the stage is told to nobody** | **missed** |
| F4 `tell_damage` without the 24-hour line | caught |
| **F5 `tell_damage` does not ask the config again** | **missed** |
| F6 a timeout decision takes the ordinary retry road | missed; from the code I see no case where it differs |
| F7 a recovered timeout moves without the real reader | caught |
| F8 the real checks are not repeated behind the grade lock | caught, by item 6's tests |

Correction: one test line each for F3 and F5.

### GAP 5 (item 16, not this package): when the grader fails, the loop stops before it asks for the release

See the next section. A failed grader is the likeliest reason for a missing grade, so this is the case in which the 48 hours are needed most.

### Nits

- **NIT 1:** when nobody asks between 24 h and 48 h, the 24-hour notice and the release come in the same call (P1, last row).
- **NIT 2:** a waiting draw brings him two kinds of notice, `RELEASE_WAITING` from here and `LOOP_RELEASE_WAITS` from item 16.

## Main's behaviour after the refit

I read the 17 places of the READY's table against main, through the list of every line that main loses. Nothing of item 6, the card setting or B179 is gone or weaker.

- **Item 6:** config, successor and approval are asked again behind the grade lock (S:2022); the first release stays the owner's. A plain `--release` of a first candidate was refused at 1, 25, 49 and 200 h with no notice and no clock (P5). A `--backlog` release at 60 h was not timed.
- **Card setting:** set for the command line only, as on main.
- **B179:** the pointer is read back after the move, and now its own digest is compared too. I did not run B179's test file; it was not on my list.
- **One change of order:** a practice stage now finishes the released version's record before it says that a candidate waits. I see no harm in it.
- **Off:** I ran the builder's `real_off_l188a.py` again on both trees: **0 of 2,928 steps differ.**

## The loop of item 16 (by reading only)

A = `package_l171a.diff`, by its own line numbers. `package_l174a.diff` changes none of these answers.

| Question | Answer |
|---|---|
| Does it ask again while a draw waits? | **Yes, once the grade step has ended well.** Exit 3 becomes `Waiting` (A:841, A:877), the loop sleeps and looks again (A:1160-1167), and an open cycle with a result goes back to the release (`agents/watcher_loop.py:1584-1586`, A:1197). It needs `--loop-poll-seconds` above 0; the default 0 ends the loop at the first wait |
| Not ready, `STAGE_AT_WORK` | Both are exit 3: it asks again at the next look |
| Timed out | Exit 0. The pointer names the graded version, so the loop goes on (A:982-996). The next draw's time has passed by then, so no pool is sealed for it (A:1210), and the next version follows |
| A fault with a fixed word | He is told and the loop ends |
| A fault with a sentence | Asked once more, then as above (GAP 3) |
| **The grader failed twice** | **`STOPPED` (A:1190-1191). The release is not asked** |
| **No grade line for the sealed draw** | **`STOPPED`, `grade_not_counted` (A:426, A:966-967). The release is not asked** |

In the last two rows he is told at once, but the draw does not leave after 48 hours until a person acts.

**What is missing in item 16:**

- For "no grade line": about two lines in `_judge`, so that this one answer goes on to `_release_version` and does not stop the cycle.
- For a grader that failed: more than two lines, because the steps after the release read the grader's result file, which is then missing.
- The loop does not grade again while it waits, except after an unreadable outcome-known log. A draw that a second grading could settle therefore leaves as not counted.

## The switch

The builder's word is right: on, before the first real stage, with the test lines in the same landing. An on switch cannot act on a real draw today, because that stream is off, and a stream that starts with it on never meets GAP 13. Against it speak BREAK 1, which should be corrected first, GAP 2, where "on" holds a draw that "off" releases, and the fact that nothing asks for the release until item 16 is on main.

The practice coordinator already hands over the delay file and the arm (`scripts/practice/run_practice_loop.py:512-513`). With the file set to `true` I saw K3 at 8 of 15, item 24's file with 3 red and U at 316 passed, as the READY says for K3 and item 24. I did not try its corrected test lines.

## What was run

One test process at a time, two threads. Largest peak 82 MB. No memory stop, nothing refused.

| Run | Result |
|---|---|
| `test_item24_release_wait.py` | 65 of 65 |
| `test_stage_release_u3.py` | 316 passed |
| `test_stage_release_k3.py`, `K3_BASELINE_REV=b7c5e93` | 15 of 15, control passes |
| `test_dataset_release.py` | 46 passed |
| P2: a real kill (child process ended with `os._exit`) after each file call | 63 kills in five kinds of run: none early, stuck, double or changed |
| P7: 23 kinds of damage while a draw waits | no early release; no name, digest or draw value in an output or notice |
| P8: a pool sealed, no grade | leaves at 48 h; with the receipts file gone it is held and told; a clock set back is refused |

**Fixed paths:** none of the four test files holds `/home/michael/distributed_prng_analysis`. Their pointer, ledger and seal names lie under pytest's `tmp_path` (U, `world`), `TemporaryDirectory` (item 24 `:19`; dataset release `:105`) and `K3_SELFTEST_DIR` (K3 `:73`), all set to my scratch folder. K3 needed `GIT_DIR` to read the old revision; it only runs `git show` (`:201`) and makes no repository.

**Not run:** B133, B179, B193, the scraper and practice loop files, `--mutants` of K3, anything of items 16, 45 or 47, training.

## Limits

- Made-up draws and a set clock. No two processes were raced. A kill was a child that ended at once; a power cut was not tried.
- Item 16 was read, not run. How often things happen is my judgement, not a count.
- For a few minutes a third tree stood beside my two, for the test with the switch on. That is one more than allowed.
- Nothing here measures hit rate: TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

Files: `probe_l190a.py` and `.txt`, `plant_l190a.py` and `.txt`, `run_l190a.sh`, `SHA256SUMS`. My scratch folder `/tmp/l190a_s` with all trees was removed. Nothing was staged or committed.
