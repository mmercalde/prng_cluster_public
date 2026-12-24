READY TO RELAY: no, because no attack agent has read part (f) yet (CLAUDE.md asks for one before any Beta round); the build, the tests and the request are done
Base: aafa0c09e7b9eacc56762ff55225ef9f1540bbb7

# READY: fetch transport, round 3 delta: the runner checks which tests ran (s639a)

STOPPED-MEMORY: none. Nothing here measures hit rate.

## Prior record

**Searches** at `aafa0c0`, `/bin/grep -rliE`, over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (includes the requests), `docs/PROPOSAL_*`,
`docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`:

| Term | Files | What the hits are |
|---|---|---|
| `FETCH-TRANSPORT` | 6 | The R1 and R2 pairs, the ledger, the deferred list |
| `scraper_fetch_transport`; `robotparser` | 4 each | The R1 and R2 pairs |
| `known equivalent` | 2 | The R2 pair |
| `NAME_MISMATCH` | 0 | |
| `mutation runner`; `test names`; `UNCONFIRMED` | 6; 4; 11 | The R2 review, and other subjects by file name (not read) |

| Record | What it holds |
|---|---|
| X-FETCH-TRANSPORT R1 pair (`docs/exchange/`), `LEDGER.md:176-177` | One run UNAVAILABLE, then the R1 review |
| R2 pair, `LEDGER.md:178`; `DEFERRED.md:65` | Nine positions, Q5 and Q6 LIVE; Q4 deferred. Q5's last paragraph is Beta's swapped test. Both files here equal my inputs by hash |
| `docs/TODO_CONSOLIDATED.md:501` | Row C25, the scraper track |
| Advisor ruling, 2026-12-23 10:18 AM, as quoted in my task | R3 is on the delta only and is the last round; Q4 stays deferred; Q3, Q7, Q9: text taken or declined |
| Advisor ruling, 2026-12-23 10:56 AM, as quoted in my task | (a) the runner checks which tests ran, in this change; (b) the module is left alone and its too-wide sentence is stated in the request |
| s627a's reading of R2, s630a's READY | The work list; parts (a) to (e) |

| Item | Label |
|---|---|
| Part (f), the swapped test | ALREADY RECORDED (Beta R2 Q5; ruling 10:56 AM) |
| Parts (a) to (e), the texts | ALREADY RECORDED (Beta R2; ruling 10:18 AM; s630a) |
| s553a's handshake check is looser than it was; the runner takes about 5.5 minutes in one piece | NEW, small |
| CHANGES A RULING | none |

**Not searched:** the owner ruling file (not on this machine), REV9, SER8, VM101, the private repository, any real page list.

## What part (f) does

- **The list.** `tests/test_scraper_fetch_transport_mutants.py:43` holds the name of every test each suite must run: main 65, s536a 26, s545a 41, s553a 46.
  I took the names from the source of the R2 package, not from a run; s630a's fixes changed none of them.
- **The check.** The runner notes each test as it starts and compares the names with the list (`:1115`, `:1238`). One missing, extra or renamed test
  gives `NAME_MISMATCH`, prints the names, and is never `PASS`. It holds in the clean control and in every mutant run that would otherwise pass.
- **Two new tests** in the s565a file, so it now has 22.

| Change planted | s630a's runner | This runner |
|---|---|---|
| **Beta's case:** `test_no_request_after_refused_location` swapped for an empty test of another name | **GREEN, rc 0** | **red, rc 1, both names printed** |
| The same kind of swap in main, s545a, s553a | not run | red |
| One test removed; one added; two swapped for empty ones; one moved to another class | not run | red, names printed |
| Two tests in different classes trade names | not run | red |
| One name deleted from the list | does not apply | red |

I read "two swapped" as two real tests replaced by two empty ones, and also tried two tests trading names.
With the check switched off, or made to look only for missing or only for extra tests, the new test is red.

## Results

Python 3.10.12, `~/venvs/torch`, one test file at a time, each under a 4 GB cap. The s565a file ran as 12 parts side by side under one cap.

| File | rc | Result |
|---|---|---|
| Main | 0 | 65 run |
| s536a | 0 | 26 run |
| s545a | 0 | 41 run |
| s553a | 0 | 47 run, 5 expected failures |
| s565a | 0 | 22 run, 1 expected failure |
| `tests_s579a.py` (round-5 form) | 0 | 25 run |
| `tests_s587a.py` | 0 | 16 run |
| `tests_s597a.py` | 0 | 5 run, 3 skipped, as in s630a's run |
| `tests_s579a.py` (round-4 form, a record) | 1 | 18 failures, 12 unexpected successes, the same counts s630a reports for the untouched package |
| **Runner, all 67 rows, one unsplit command** | 0 | control green, **66 killed, row 55 declared, 0 problems, 334 s** |

- **The 65 kills are still 65.** Row 67 is s630a's new row and makes 66. All 67 row lines equal s630a's, letter for letter.
- **The module is byte-identical:** `c20c8d18eb0e1744ccfb46280aa2c09d399180f7736556ecfe5ce94e51ed6d82`.
- Both diffs were applied to fresh copies and rebuild the tested tree exactly.

## s630a's work, checked by reading and by its logs

**(a) The two A1 lines: does what it says.** `////a` is in the list and the reason names Python 3.10.12. With either one undone, the row 55 test is red in
its logs. Later Pythons are imitated, not run; its READY says so.

**(b) A delay is not a kill: does what it says, with one loosening not fully stated.** The rerun rule asks for a clean pass and a second failure at the same
test, and its table test covers nine cases. With a piece undone, Beta's pause prints `killed` again. The loosening: the old clock limits also caught overruns.
Its READY says so for the lookup and adds a test, but not for the drip and the handshake. I measured a 2 s overrun in each:

| 2 s too long | s553a, R2 form | s553a now | Main, both forms |
|---|---|---|---|
| Handshake time limit | red | **green** | red |
| Read deadline | red | red, by another test | red |

So the runner loses no detection here; the main suite alone carries the handshake case. Listed, not changed; it is in the limits text.

**(c) The F2 pair: does what it says.** Both tests watch the entry to the connect step and prove arrival in `setUp`, with a 30 s control. Its logs show the
old pair green with F2 gone and sockets refused, and the new pair red. The skip that became a failure is stated in its READY and is stricter.

**(d) The Q2 text: right.** It matches Beta's table and s627a's rerun. Text only.

**(e) The other texts and the declined list: right.** The Q3 and Q6 texts match the review. The Q9 text matches ruling (b). Nothing Beta asked is left unanswered.

## Limits of part (f)

- **It checks names, not bodies.** A test emptied under its own name keeps the control green (measured). A reader of the diff has to see that.
- Two tests of one class that trade names stay green; both still run.
- `test_GAP3_` in s553a stays outside the runner. The older shortcut B5 (a test-file change asked of another suite prints `PASS` unrun) stands.
- Adding or renaming a test now means editing the list and the count.

## For the lead

0. **Attack part (f) first**, or rule that my own mutants are enough. s630a's parts were checked by me, who did not write them; nobody else has read part (f).
1. **Check RF:111-124 and RF:145-154** before sending. The request lists them on Beta's word; the ruling file is not on this machine.
2. **Make the review clone:** `~/tfm_worktrees/ft-beta-r3-20261223` on VM101, `aafa0c0`, no remote, `clone_files.tar` laid over it, not committed. It does not exist yet.
3. **At landing, add to the transport's row (C25), not as a new row:** "When `utils/scraper_fetch_transport.py` is next opened: correct docstring point 11
   (lines 69-74), which says outside text never reaches an exception; it holds only for errors the transport itself makes, in a clean calling context (Beta R2 Q9, Q4)."
4. **Time for the full runner:** about 5.5 minutes in one piece, because each kill is now confirmed by two more runs. s630a's 11 ranges side by side took 60 s.

## Files

The request; `package_test_fixes_r3.diff` (against the R2 package tree) and `partf_only.diff` (on top of s630a), both `patch -p1`; `files/tests/` (the four
changed test files); `LIMITS_TEXT_for_R3.md` (s630a's text plus the last three paragraphs and list); `clone_files.tar`, `CLONE_MANIFEST.txt`; `run_logs/`, `scripts/`; `SHA256SUMS`.

Scratch folder: `~/s639a_scratch/` (Kamrui). Proof folder: none.
Stopped on: nothing; all five steps are done.
