BREAK: 0, GAP: 5, NIT: 2
READY FOR BETA R3: no, because the request's limits leave out GAP 1: two faults that R2's tests caught and that neither the runner nor s565a's module tests catch now. The request asks Beta exactly this (its Q2).

Base: aafa0c0 (worktree HEAD checked first). STOPPED-MEMORY: none. Nothing here measures hit rate.

## Prior record

**Searches** at `aafa0c0`, `/bin/grep -rliE`, over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (includes the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`,
`docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. Files found: `FETCH-TRANSPORT` 6, `scraper_fetch_transport` 4,
`robotparser` 4, `known equivalent` 2, `NAME_MISMATCH` 0, `mutation runner` 6, `test names` 4, `UNCONFIRMED` 11. These equal the counts in the request.

**What already decides or records this:** the X-FETCH-TRANSPORT R1 and R2 pairs in `docs/exchange/`; `LEDGER.md:176-178`; `DEFERRED.md:65` (Q4); `docs/TODO_CONSOLIDATED.md:501` (C25);
the two advisor rulings of 2026-12-23, as quoted in the request; `READY_transport_r3.md` and `LIMITS_TEXT_for_R3.md` in my inputs.

| Item | Label |
|---|---|
| GAP 1, late-return faults the runner no longer catches | NEW. The request records only the changed handshake *limit* and the longer lookup wait |
| GAP 2, a class of the same name from another file | NEW |
| GAP 3, the test starts but its body does not run | NEW forms of a recorded limit ("names, not bodies") |
| GAP 4, a planted pause still gives a kill | ALREADY RECORDED (request, "Covered by the confirmation rule only"); measured here |
| GAP 5, the expected-failure test stays green with F2 gone | NEW |
| NIT 1, NIT 2 | NEW |
| CHANGES A RULING | none |

**Not searched:** the owner ruling file, REV9, VM101, SER8, the private repository, any real page list.

## Findings

### GAP 1. Two faults R2 caught now survive the runner and s565a

I added each fault as a row and ran it through each package's own runner (`repro/late_return.py`, `logs/late_return.txt`).

| The transport stops correctly but returns 2 s late | R2 runner | R3 runner | s565a, G1 and G2 classes |
|---|---|---|---|
| After a TLS handshake timeout | killed, by A553's handshake test | **SURVIVED** | green |
| After the body deadline | killed, by A553's slow-drip test | **SURVIVED** | green |
| After any deadline stop, lookup included | killed, by main's lookup test | SURVIVED | red, two older tests |

- **Cause:** the clock limits at the end of the two A553 tests are gone (`el < 2.8` and `el < 2.2`). The order checks at A553:688 and A553:705 allow about 3.5 s and 4 s.
- **What the request says:** a handshake *limit* 2 s too long is red in main. That is true, but main checks the number handed over, not when the call returns.
- **Not covered in the request:** the body case is not named at all as a lost detection. The third row is the same kind as the stated lookup limit.
- The other s565a classes run the runner itself or the F2 pair; I did not run them, or the s579a, s587a and s597a records, on these faults.

### GAP 2. A class of the same name from another file passes the name check

The runner keeps only the last two parts of a test's id (`_test_id`), so the file is lost. I imported `TestRedirectFormsHeld`, with three empty tests, from another file into s536a.
I also made the real test fail if run. **Result: GREEN, 26, rc 0** (`repro/names.py`, case 10).

### GAP 3. "Started" is not "ran"

The name is noted at the start of a test, not when its body has run. In all three cases the real test was set to fail if it ran:

| Change to s536a | Runner |
|---|---|
| The same method defined again, empty, further down the class (the diff only adds lines) | GREEN, rc 0 (case 03) |
| The class's `run` replaced: starts and stops each test, runs nothing | GREEN, rc 0 (case 13) |
| One line at the end of the file that does this for **all 26 tests** | GREEN, rc 0 (case 14) |

The stated limit speaks of "a test emptied under its own name". One line can empty a whole suite, and that is wider than a reader would take from it.

### GAP 4. A pause on every mutant run still gives a kill on an unchanged transport (stated in the request)

`#68 no-op: killed`, rc 0, in s553a (`logs/delay.txt`, `logs/delay2.txt`):

- **Handshake test:** the lookup thread starts 0.55 s late. A late event wait or a longer sleep, both tried at 0.65 s and 1.5 s, do the same.
- **Cut-off lookup test:** the certificate store takes 0.55 s to load.

Both tests have a 0.5 s deadline. The request states both places, so this is a wrong result inside a stated limit. But A565:772 is named "a delay in s553a on an unchanged
transport is never a kill" and says "all spots in one run". That is too wide.

**No false kill from anything else tried:** 24 of the 30 planted-pause runs over the four suites (the other 6 are the handshake kills above), 10 more in s553a with the handshake test emptied so it could not hide later ones,
and 8 runs under real load (each on one core shared with 1 to 5 busy processes). The load runs all had a green control and `SURVIVED`.

### GAP 5. The expected-failure F2 test can stay green when F2 is gone

| F2 taken out by | Expected-failure test | Pin test |
|---|---|---|
| Capping the wait (two ways), no bound when too large, slices of 1 s | red (unexpected success) | red |
| Catching the overflow and waiting again; `join` in place of the wait | red in `setUp` | red in `setUp` |
| **Refusing 1e10 at the settings** | **green** | red |
| **Capping the wait, with another fault after it** (two forms) | **green** | red |

Sockets allowed or refused made no difference in the 11 copies where I tried both, the untouched one included; the message check for the settings case ran with sockets allowed only.
**The pair together was red in every case where F2 was gone.** Beta's own case is closed. The request's Q4 asks about "either test", so the honest answer there is yes, for this one
(`repro/f2.py`, `repro/f2_settings.py`).

### NIT 1. A kill can be credited to a test that is not on the list

Names are compared only when a run would otherwise pass. A test that exists only in mutant runs and fails gives `killed (s536a:TestLate.test_late)`, rc 0 (case 20). The READY says when the check holds; the request does not.

### NIT 2. The READY inside the review clone will be out of date when Beta reads it

It opens with "READY TO RELAY: no", says nobody has attacked part (f), and says the clone "does not exist yet".

## What held

1. **Module:** byte-identical, `c20c8d18eb0e1744ccfb46280aa2c09d399180f7736556ecfe5ce94e51ed6d82`.
2. **Control:** three plain runs green, 9 to 10 s each. **All 67 rows** (12 ranges side by side): 66 killed, row 55 declared, every line equal to the shipped log.
3. **Part (f), all red or the body still ran:** missing, renamed, `@unittest.skip` on a test or class, `skipTest` in a subtest, a pytest skip mark, a conftest with `-k`,
   `load_tests` that drops or doubles a test, an expected-failure mark, a rename into `test_GAP3_`. Green as the request states: emptied under its own name, `test_GAP3_` removed.
   Green when the name list and the count are both edited, which is a visible edit.
4. **Suites:** main 65, s536a 26, s545a 41, s553a 47 with 5 expected failures, s565a 22 with 1. The records equal the request too: s579a round 5 25, s587a 16, s597a 5 with 3 skipped, s579a round 4 red with 18 and 12.

## Every changed hunk against R2

| File | Change | Weaker? |
|---|---|---|
| Main | Resolver held 5 s, not 1.5 s; `el < 1.0` replaced by the order check | Yes: late returns up to about 4.5 s. Stated for a longer wait |
| Main | Two lookups' deadline 1 s to 30 s; wait for the lookup note; `////a` added | No loss found; the last is stricter |
| A553 | The same lookup changes | As main |
| A553 | Drip: `el < 2.2` removed, read timeout 1 s to 10 s, order check | **Yes, GAP 1** |
| A553 | Handshake: `el < 2.8` removed, server holds 6 s not 3 s, order check; `el >= 1.8` kept | **Yes, GAP 1** |
| A565 | F2 pair rebuilt on the connect step; two skips became failures; three attempts kept | Stricter, except GAP 5 |
| A565 | New tests: wait never above the deadline, five F2 copies, confirmation table, planted pauses, names, row 55 | Added |
| M | Name list and check, confirmation rule, row 67, row 55's reason | Stricter |

No test was turned into a skip. s536a and s545a are unchanged.

## The request draft

- **True against the files:** all 32 manifest hashes, line counts and "same / changed / new" marks; the tables of hashes and line counts; the R2 line counts; every Main, M, A536, A545, A553 and A565 line number;
  the ledger, deferred-list and C25 lines; the search counts.
- **All nine R2 positions and the additional finding** have a row. The too-wide module sentence is stated, with both of Beta's cases.
- **Incomplete:** the "overruns" limit (GAP 1). The "names" limit is narrower than what I measured (GAP 2, GAP 3).
- **Not checkable here:** the RF lines, the wording of the two rulings, the clone on VM101, and the "before" results credited to s627a and s630a.

## What was not attacked

- Pythons other than 3.10.12; the runner on VM101 or in Beta's sandbox.
- Pauses were planted by kind of place, not at every line. The load test was one run per lane and shows no false kill in 8 runs, not that none can happen.
- s587a, s597a and s579a were run, not attacked. Q4 and the module itself are outside this delta.

## How it was run

Python 3.10.12, `~/venvs/torch`, on copies made with `git archive` and `clone_files.tar`. Each script ran under one 4 GB cap, with 8 GB or more available, one script after another. **Inside a script, parts ran side by side,**
up to 16 at once, so "one test file at a time" was kept as "one capped job at a time". In the first script the name cases and the F2 copies ran together.
In `logs/overrun.txt` the last fault is badly built (it gives `TEST_ERROR`); `logs/late_return.txt` replaces it.

To repeat: set `S645_TREE` (R3 tree), `S645_R2` (the same with `package_test_fixes_r3.diff` reversed) and `S645_WORK` (an empty folder), then run a script in `repro/`. `rows.py` also needs the path of the shipped `runner_all.txt`.

Scratch folder: `~/s645a_scratch/` (Kamrui). Proof folder: none.
