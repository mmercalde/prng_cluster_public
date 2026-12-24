# READY: test-only fixes for the fetch transport (s630a)

## Prior record

**Searches** (`grep -rliE`, over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (includes the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`,
`docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`): `FETCH-TRANSPORT` 3 files (the R1 pair and the
ledger), `fetch_transport` 2 and `robotparser` 2 (the R1 pair), `false kill` 0, `UNCONFIRMED` 10 (other subjects by file name; not read).

**Found**

| Record | What it holds |
|---|---|
| `docs/exchange/to_beta/` and `from_beta/`, X-FETCH-TRANSPORT R1 | Finding Q5 (`from_beta` file, `### Q5`): a timing assertion can become a FAIL. |
| `docs/exchange/LEDGER.md:176-177` | R1: one run UNAVAILABLE, then the review received. |
| `docs/TODO_CONSOLIDATED.md:499` | Row C25, the scraper track. |
| `docs/drafts/fetch_transport_20261222/READY_fetch_transport_r4.md:47,57,179` and `_r5.md:254,262` | F2 is a stated limit; how its two tests were built. |
| s627a: `REVIEW_READ_s627a.md`, `BRIEF_DRAFT_transport_test_fixes.md` | Beta R2 checked against the code; the work list used here. |
| Advisor ruling, 2026-12-23 10:18 AM, as quoted in my task | Q5, Q6 and the A1 lines now, test-only; Q2 as text; Q4 deferred. |

| Item | Label |
|---|---|
| Q5, Q6, the A1 lines, the texts for Q2, Q3, Q6, Q9 | ALREADY RECORDED (Beta R2; s627a; the 10:18 AM ruling) |
| The order check misses a wait that is only a few seconds too long; a new test covers it | NEW |
| The F2 tests now fail, not skip, where 1e10 s is no overflow | NEW (follows "must fail loudly" in my task) |
| CHANGES A RULING | none |

**Not searched or not available here:** the R2 request and review themselves (not in the inputs or at this base; I used s627a's reading of them), the
owner ruling file, REV9, SER8, VM101, the private repository.

## Status

Base: eb11b1b902b2fcd89317cd3c74960e6df0755d99 (checked first), plus the 26 package files (all 26 hashes equal the manifest)
Stopped on: nothing. No fix needed a module change.
STOPPED-MEMORY: none.
Scratch: `~/s630a_scratch/` on the Kamrui. No proof folder elsewhere. No commit, push, network, real lookup or real fetch.
`utils/scraper_fetch_transport.py`: sha256 `c20c8d18eb0e1744ccfb46280aa2c09d399180f7736556ecfe5ce94e51ed6d82` before and after.

**Parts (a) to (e) are built. Part (f) is not.** Nothing here measures hit rate.

## What each part changed

Main, M, A553 and A565 are the main test file, the mutation runner, and the s553a and s565a attack tests.

| Part | Change |
|---|---|
| (a) A1 | Main: `"////a"` added to `bad_paths`. M: row 55's reason now starts "on Python 3.10.12". |
| (b) Q5, runner | M: a failure is a kill only if the clean source then passes and the mutant fails again at the same test. Anything else is a PROBLEM that prints both results. This holds for row 55 too. |
| (b) Q5, tests | Main and A553: every spot in the brief's table. The one-second limits became order checks ("the sender returned while the resolver was still held"). The "timely" and failing lookups have a 30 s deadline. The lookup count waits for the note. The drip and handshake checks ask whether the server was still busy. |
| (b) Q5, row 67 | M: new mutant, only the wait loses its bound. |
| (c) Q6 | A565: both F2 tests now watch the entry to the module's connect step, before any socket exists. `setUp` proves arrival twice: a 30 s control that must reach that step, and the timed wait entered once at 1e10. No sleep is left in the pair. |
| (d), (e) | `LIMITS_TEXT_for_R3.md`: the texts for Q2 (B1), Q3 (B2), Q6 ("every page"), Q9, and the runner's remaining limit. |

For the lead, from (e): add `IFACE_fetch_transport.md`, RF:111-124 and RF:145-154 to the R3 request's governing list. I could not check the RF lines.
Declined, as in the brief: longer drawn paths (Q3), guarding an empty reason or a second declared row (Q7), the module sentence (Q9).

## Results

Python 3.10.12, `~/venvs/torch`, on fresh trees made from the base, the package and `package_test_fixes.diff`. One test file at a time, each under one 4 GB cap;
A565 and the runner were split into parts that ran side by side under that one cap.

| File | rc | Result |
|---|---|---|
| Main | 0 | 65 run |
| s536a | 0 | 26 run |
| s545a | 0 | 41 run |
| s553a | 0 | 47 run, 5 expected failures (46 inside the runner, as before) |
| s565a | 0 | **20 run** (was 14), 1 expected failure |
| `tests_s579a.py` (round-5 form) | 0 | 25 run |
| `tests_s587a.py` | 0 | 16 run |
| `tests_s597a.py` | 0 | 5 run, 3 skipped (the notice package is not in this tree) |
| `tests_s579a.py` (round-4 form, a record) | 1 | 18 failures, 12 unexpected successes. **The same reds on the untouched package**, so not from this change |
| Runner, all 67 rows | 0 in all 11 ranges | clean control green (65/26/41/46), **66 killed, row 55 declared, 0 problems**, 59.5 s |

- **The 65 kills are still 65**, each by the same test as in s627a's base run. The only changed line among rows 1 to 66 is row 55's reason text.
- The runner was run as 11 ranges covering rows 1 to 67 once, not as one unsplit command.

## What goes red without each fix

Each line is one piece undone in its own copy (`run_logs/undo/`), or a changed module copy (`run_logs/demo.txt`).

| Undone | Result |
|---|---|
| The rerun rule | The table test fails: unconfirmed failures print `killed`. |
| Main's order check (back to one second) | **Beta's example, the pause on every mutant run, prints `killed` again.** With the fix it is SURVIVED, rc 1. |
| Main's "timely" deadline; its wait for the note | `killed` on an unchanged transport |
| A553's order check, wait for the note, drip check, handshake check (one at a time) | `killed` on an unchanged transport |
| Main's failing-lookup deadline; A553's "timely" deadline | A false PROBLEM. The delay there raises an error, so it never gave a false kill. The test still goes red. |
| `"////a"` | The row 55 test fails: with the later Python's `urlunsplit` rule imitated, row 55 stays green. With the entry it is a PROBLEM, rc 1. |
| "Python 3.10.12" in the reason | The same test fails. |
| The order check deleted from Main | Row 67 SURVIVES. With it, row 67 is killed; A553 alone also kills it. |

**The F2 pair** (same child script, old and new tests):

| Module | Sockets | Old pair | New pair |
|---|---|---|---|
| submitted | allowed or refused | green | green |
| F2 gone | allowed | both red | both red |
| F2 gone | **refused** | **both green** | **both red** |

A565 now runs the new pair on five module copies, each with sockets allowed and refused. An `OSError` before the lookup, always or only for huge deadlines,
is red in `setUp` for both tests.

## Two things beyond the letter of the brief

1. **One more test, `test_lookup_wait_is_never_longer_than_the_time_left` (A565).** The old one-second check also caught a wait that was some seconds too long.
   The order checks do not: with the wait 2 s too long, all four runner suites pass. The new test reads the timeout handed to the wait and uses no clock.
   A565 is not in the runner, so such a mutant would still survive there.
2. **The F2 skip became a failure.** Where 1e10 s does not overflow, the pair is now red instead of skipped.

## How part (f) can be added

Nothing in (a) to (e) needs reworking. In M: a table of test names per suite beside `_EXPECTED_EXECUTED`, a new status in `_STATUS_EXIT_CODES`, and one comparison in
`_run_child_suite` after the count check, with the names taken from the suite that `_run_suite` loads. Its test goes in A565 beside the others. Until then, an
empty test of another name still keeps the control green.

## Limits

- A slowdown that hits both mutant runs of a test that still depends on a clock, and misses the clean run between them, can still give a kill.
- The order checks have a margin, not infinity: about 4.5 s for the lookup, 3.5 s for the drip, 4 s for the handshake. A longer pause exactly there, on every
  mutant run, would still print `killed`.
- Covered by the rerun rule only, as the brief says: Main:501 and 521-530, s536a:287-294, s545a:635-641 (thread join and wait limits), the server joins, and
  A553's handshake test when the lookup pauses over 0.5 s. The same holds for the short 0.25 to 0.5 s deadlines of the cut-off lookups: a pause that long
  before the lookup starts means it is never called.
- A565's `test_late_result_...` still reads a clock (0.5 s). It is not in the runner, so a delay there is a false red, never a kill.
- Later Pythons were imitated for row 55, not run. The refused sockets were made by the test, not by the machine.

## Files

`package_test_fixes.diff` (against the package tree, `patch -p1`), `files/tests/` (the four changed test files whole), `LIMITS_TEXT_for_R3.md`, `run_logs/`,
`scripts/`, `SHA256SUMS`.
