# l196a: the last read of item 24's fix round (M1 item 24)

**Verdict: it can land with the switch on.** BREAK 1 is closed: no kill I tried lets a real draw leave before 48 hours after its candidate pointer was written. The torn-line correction holds only what it should.

**BREAK 0, GAP 2, NIT 2.** One gap is a hold that the new clock mark brings in: it needs a killed stage and a clock set back, and it is told. Its correction is one word in one line. I advise making it, but the landing need not wait for it.

## Prior record

Searches, in this worktree at `53f2404`:

- `grep -rnlE "release_wait|item24|item 24" docs --include=*.md` (covers the catalog, `TB_RULING_*`, `TB_RULING_REQUEST_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, to-do list, backlog, leads, `docs/exchange/`, `docs/drafts/`): nine files, the landing records of items 6, 41, 45 and 50 and `X-M1-ITEM6_R1`. I read the names only.
- `grep -n "item 24"` over the to-do list, backlog, leads and catalog: no row.
- `grep -rln "release_wait_from\|clock.*set back\|left by a crash\|taken over" docs --include=*.md`: hits in session handoffs and the to-do list. I read the names only.
- `ATTACK_l190a.md` and `READY_l193a.md`: read in full.

| Subject | Label |
|---|---|
| 24 and 48 hours, then released as not counted | ALREADY RECORDED (`X-DESIGN-1219_R1`, named in the READY; not opened) |
| BREAK 1, GAP 1 to 5 of the read before | ALREADY RECORDED (`ATTACK_l190a.md`) |
| A cut line that may hide the missing grade holds the draw, beyond 48 hours | ALREADY RECORDED (`ATTACK_l190a.md` GAP 2; READY section 2) |
| No program on main asks for the release again | ALREADY RECORDED (READY section 5; item 16) |
| GAP 1, GAP 2, NIT 1 and NIT 2 below | NEW, as far as the two pages show |

CHANGES A RULING: none. **Not searched:** the ruling file (`logs/` is not here), other hosts, SER8, the private repository.

Set-up: HEAD `53f2404`; `sha256sum -c --quiet SHA256SUMS_lead`: no error; both diffs apply.

## What TFM can do now that it could not do before

With the switch on, and only when somebody calls `--release`. S = `scripts/stage_release.py`, U = `tests/test_stage_release_u3.py`, both with the package.

| What | Where | Test |
|---|---|---|
| After a killed stage, a real draw waits the full 48 hours from its pointer | S:1129-1131, S:1353-1360, S:1397-1408 | U, `test_i24_a_version_a_kill_left_waits_from_its_pointer`; my Q1, Q2 |
| Graded draws are released and counted although the last grade line is cut | S:1549, S:1631 | U, `test_i24_a_torn_last_grade_line_holds_only_a_draw_without_a_grade`; my Q5 |
| A real refusal that was told prints one fixed word | S:1236, S:2174-2175 | U, `test_i24_a_real_refusal_that_was_told_prints_its_reason_code` |

## 1. BREAK 1: the new key `release_wait_from`

**Who writes it:** only the real stage, S:1131, and only when it takes over a version file that a kill left. **Who reads it:** only S:1355.

**Every other reader of the pointer** (by reading):

| Reader | With the new key |
|---|---|
| Pointer checks (S:457, S:490; `utils/dataset_publication.py` through S:509) | look at named fields; `notes` may hold more keys |
| Item 6's real release (S:1778-1789) | reads three other `notes` keys by name; keeps the pointer's bytes in the record |
| `utils/dataset_release.py:646` | reads file name and digest only |
| `daily3_scraper.py`, `pool_contract.py`, `agents/watcher_loop.py` | never open `notes` of this pointer; the loop compares its digest |
| The state backup's check | its program is not in the repository; I could not read it |

**Can a draw leave early?** No case found. Q1: the stage that takes over was killed after each of its 8 file calls, then looked again every hour. Every time the draw left 48.0 h after the pointer was first there.

**Does the mark move with each stage?** No. Once the pointer is there, the next stage answers `NO_CHANGE` and writes nothing; Q1 saw one mark in all 8 runs. Before the pointer is there nothing can be graded, so no time is lost: 60 kills in a row (Q2), then 48.0 h.

**Pointer lost and staged again (Q3):** the first receipt keeps the clock, 48.0 h in all. If the publication record is lost too, the clock starts again each time. That needs two lost files each time, and it is told.

### GAP 1: a clock set back between the kill and the next stage holds the draw until a person acts

- **What happens:** S:1131 writes the time of now, without asking whether it lies before the version file's own time. S:1358-1360 then refuses such a pointer for good. The next stage says `NO_CHANGE`, so nothing repairs it.
- **Run (Q4, Q7):** clock set back half an hour. `--release` was refused with `CANDIDATE_PUBLICATION_TIME_INVALID` at 1, 25, 49, 200 and 1000 h. **A draw that is graded is held too** (Q7); with the switch off it is released and counted at the first call.
- **Not silent:** he is told once, at once. There is no second notice after 24 h, because no receipt exists.
- **In an ordinary week:** practically never. It needs a kill between two file writes, and a clock that then goes back past the version file's time but not before the time the draws were known.
- **Correction:** write the later of the two times, now or the version file's own time. I tried exactly that in Q7: the graded draw was released at the first call.

## 2. GAP 2 of the read before: the cut last line

Closed. Eight cases, on and off (Q5), two draws in one version:

| Grade file | On | Off, as on main |
|---|---|---|
| Both graded, the cut line is a repeat | released, counted | the same |
| One graded, the other's line cut | held and told | held, not told |
| None graded, or one still `PENDING`, its grade cut | held and told | held, not told |
| One settled as `ERROR_MISSING` or `ABSTAINED`, a better grade cut | released, that draw not counted | the same |

- **Counted although the cut line held the grade?** No: a draw without a settled grade is always held.
- **Not counted although the cut line held a grade?** Only in the last row, and main does the same.
- A held draw stays held past 48 hours until the grader writes again (recorded before).

## 3. The five fixed words

Four of the five say what is wrong (Q5, Q6, and the test of the package for the delay above 48 hours).

- **NIT 1, `TIMEOUT_POLICY_DISABLED` is wrong when the settings file is damaged or gone** (Q8, S:1929-1932). The switch was not turned off then. For a damaged file a second notice, `RELEASE_WAIT_SETTINGS_INVALID`, names the cause; for a missing file nothing does. It needs a killed timeout release first. With the file put right, the release ended properly. Correction: a word of its own for "settings missing or not readable".
- **NIT 2, the owner's first release and `--backlog` print the word too** (Q6). With the intake log gone he reads `INTAKE_RECEIPT_MISSING` and no longer which draws; with a bad delay file, `RELEASE_DELAY_INVALID` and no longer which file and what it needs. The owner notice names the draws and the kind of file, but not the path or the form. Likely only after a mistake in the delay file. Correction: on a `--backlog` call, print the sentence behind the word.

## 4. On

- **All five test files are green with the switch on** (table below), `test_practice_loop_item54.py` with `PYTHONPATH=.:tests`.
- **The scraper:** nothing differs (by reading). It is not in the package, and without `configs/real_stream.json` it makes no stager.
- **The practice loop does differ, in what it writes.** Same four made-up draws on main and on this package: same grades, same releases, no notice. New are the file `release_publication.json` and two `notes` keys, `release_wait` and `release_wait_arm`.
- **The practice stage** now also asks for the arm and the delay file. The practice loop already passes both; a call by hand must too.

**The 300-draw run started again with this code: it goes on.** I began a workspace with main's code, cut it in the second draw at four places, and went on with this package, switch on:

| Cut | Result |
|---|---|
| Before the stage; behind the stage; behind the grade; behind the pointer move | each ran to the end: four draws graded and released once, no notice |

A draw staged before the change is simply not timed. The other way round works too: main's code finished a workspace that this package began. The learner was the test's stand-in, not the real one, and I did not look at the real run's folder.

## 5. Off

`real_off_l188a.py`, once, main against this package with the shipped "off" file: **0 of 2,928 steps differ.** It has no case of a version file left by a kill; there the new key is not written when off, by reading S:1129-1131.

## Planted faults

### GAP 2: the tests catch 1 of my 5

Each ran against all of U and `test_item24_release_wait.py`.

| Fault | Tests | What it would do |
|---|---|---|
| A1 the new key is written with the switch off too | **missed** | off no longer equals main after a kill; `real_off_l188a.py` misses it too |
| A2 a recovered receipt takes the old intake time | caught, 6 tests | BREAK 1 again |
| A3 a cut line does not hold a draw that is `PENDING` | **missed** | the draw leaves as not counted at 48 h although the cut line held its grade |
| A4 words instead of sentences with the switch off | **missed** | off differs from main; `real_off_l188a.py` sees it (68 differences) |
| A5 a grade line that is no record is not refused by name | **missed** | still held, but he is not told |

The program is right in all five places today. **Correction:** one test line for A3 first, as it alone can lose a result; then one each for A1, A4 and A5.

## What was run

One test process at a time, two threads. Largest peak 557 MB. No memory stop, nothing refused.

| Test, switch on | Result |
|---|---|
| `test_item24_release_wait.py` | 65 of 65 |
| `test_stage_release_u3.py` | 335 passed |
| `test_stage_release_k3.py`, `K3_BASELINE_REV=b7c5e93` | 15 of 15, control passes |
| `test_dataset_release.py` | 46 passed |
| `test_practice_loop_item54.py` | 46 passed |

**Fixed paths:** none of the five holds `/home/michael/distributed_prng_analysis`. Pointer, ledger and seal names lie under `TemporaryDirectory` (item 24 `:19`; dataset release `:105`), pytest's `tmp_path` (U `:522`; practice loop `:29`, `:160`) and `K3_SELFTEST_DIR` (K3 `:73`), all in my scratch folder.

**Not run:** `test_scraper_u4.py`, B133, B179, B193 and the attack files, K3's `--mutants`, the real learner, anything of items 16, 45 or 47, training.

## Limits

- Made-up draws. The real-road probes used a set clock. A kill was an exception right after a file call, so clean-up code still ran; no process was ended from outside, and no two were raced. A power cut was not tried.
- How often things happen is my judgement, not a count.
- Until item 16 lands nobody asks for the release again, so a real draw can still wait without end, on or off.
- Nothing here measures hit rate: TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

Files: `probe_l196a.py` and `.txt` (Q1 to Q8), `loop_l196a.py` and `.txt`, `plant_l196a.py` and `.txt`, `real_off_l196a.txt`, `run_l196a.sh`, `SHA256SUMS`. I used two trees: this worktree and a copy of main in `/tmp/l196a_s`. The package is taken out of the worktree again and `/tmp/l196a_s` is removed. Nothing was staged or committed.
