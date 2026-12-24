BREAK: 0, GAP: 1, NIT: 1
READY FOR BETA R3: no, because a third fault that R2's runner killed is caught by nothing in the package now (GAP 1), and the request's Q2 says only one such fault is known. The two ruled catches are restored and hold.

Base: b11ce2f (worktree HEAD checked first). STOPPED-MEMORY: none. Nothing here measures hit rate.

## FOR THE LEAD: one decision

GAP 1 is the same kind of loss the 12:41 PM ruling was about, but it is not one of the two faults the ruling names. Either it is restored too (test-only), or the request states it as a limit and Q2 is corrected.
I would state it and correct Q2: the fault is one planted wait, and the ruling allowed stated limits for the other gaps. That is the advisor's call.

## Prior record

**Searches** at `b11ce2f`, `/bin/grep -rliE`, over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (includes the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. Files found: `FETCH-TRANSPORT` 6, `scraper_fetch_transport` 4, `robotparser` 4, `known equivalent` 2, `NAME_MISMATCH` 0,
`mutation runner` 6, `test names` 4, `UNCONFIRMED` 11, `late return|returns late|late_return` 2, `setprofile` 0 (all as in the READY); `wait before the handshake|before the TLS handshake` 0.

**What already decides or records this:** the X-FETCH-TRANSPORT R1 and R2 pairs in `docs/exchange/`; `LEDGER.md:176-178`; `DEFERRED.md:65`; the advisor rulings of 2026-12-23, 10:18 AM, 10:56 AM and
12:41 PM, as quoted in my inputs; `ATTACK_s645a.md`, GAP 1; `ATTACK_s664a.md`; `READY_s655a.md` and the R3 request draft.

| Item | Label |
|---|---|
| The two lost catches and their restoration | ALREADY RECORDED (s645a GAP 1; ruling 12:41 PM) |
| GAP 1, a wait before the handshake | ALREADY RECORDED (s664a GAP 1, one test, partly by reading). NEW: the whole package misses it, and R2's runner killed it |
| NIT 1, the check passes when it recorded nothing | ALREADY RECORDED (s664a NIT 1, on a stand-in). NEW: measured on the real tests |
| CHANGES A RULING | none |

**Not searched:** the owner ruling file, REV9, VM101, SER8, the private repository.

## Findings

### GAP 1. A 2 s wait between the TCP connect and the TLS handshake: R2 killed it, nothing catches it now

Fault: the transport sleeps 2 s right after `sock.connect(sa)`.

| Where | Result (all run) |
|---|---|
| R2's runner | **killed**, first by main's `test_r3_g1_bounded_name_lookup`; A553's R2 handshake test is red too |
| The new runner, fault added as row 70 | **SURVIVED**, rc 1 |
| New main, s536a, s545a, s553a, each whole | green: 65, 26, 41, 47 |
| New s565a, whole | green |
| The three record files (`tests_s579a.py` round-5 form, `tests_s587a.py`, `tests_s597a.py`) | green: 25, 16, 5 |

- **Why the restored check misses it:** `late()` looks only at waits after the stop, and this wait comes before it.
- **Why main misses it (by reading):** main's prompt-lookup check had a 1.0 s deadline in R2 and has 30 s now (Main:3180). That change is s639a's delta, not the restoration.
- **What is not true in the request as written:** Q2, "We know of one such fault that the runner no longer catches". There are two, and s565a does not catch this one. The limits do not name it either.
- **Correction to s664a:** R2's handshake test is not red on its clock (`el < 2.8`). R2's server lets go after 3 s, so the error is `SendConnectionError`, not `SendTimeout`.

Not a BREAK: it is not one of the two ruled faults, and the restoration did not cause it.
Reproducers: `repro/prewait.py`, `repro/faults.py` (set `variants`). Logs: `prewait.txt`, `f_variants.txt`, `p_s565a_prewait.txt`, `rec_*_newpre.txt`.

### NIT 1. If the check records no TLS call, both restored tests pass with their fault planted

I changed the type name it looks for (`_SSLSocket`) to one that does not exist, as a later Python could. Both tests were green on both faults. Neither test asserts that a TLS call was seen.
Rows 68 and 69 would show it as SURVIVED; the test file alone would not. The request states the drip test's case only.
Reproducer: `repro/faults.py` (set `blind`). Log: `f_blind.txt`.

## The six tasks

**1. Module: untouched.** `c20c8d18...` in the restored package, in the package before the restoration, and in the R2 request's table. Reversing the two diffs gives exactly the hashes Beta was sent
in R2, all seven files. The restoration changes two test files and nothing else.

**2. The two faults: both caught again.** Fault texts copied from s645a's `late_return.py`.

| Fault | R2 | Before the restoration | Now: the test that goes red | Without the fault |
|---|---|---|---|---|
| After the handshake timeout | red, `4.007 not less than 2.8` | green | `test_GAP1_tls_handshake_is_not_bounded_by_the_deadline`, `['sleep'] != []` | green |
| After the body deadline | red, `3.502 not less than 2.2` | green | `test_slow_drip_body_over_tls_stops_at_the_deadline`, `['sleep'] != []` | green |

- In the whole s553a file `test_GAP3_shipped_mutant_runner_passes_clean_control` goes red as well, because it runs the runner. Main, s536a, s545a and s565a's G1 and G2 classes stay green on both faults.
- The runner kills rows 68 and 69, each by its own test.
- **Repeated 24 times each, up to 32 at once:** the right test red 24 of 24, the other test green 24 of 24, and both green 24 of 24 on the unchanged transport.

**3. Real catches, not look-alikes.** I read every added line: no skip, no `xfail`, no new stub, no swallowed error. The assertion can fail, as shown. It is a different check from R2's, which used a clock.

| Other forms of a late stop | R2's two tests | Restored tests |
|---|---|---|
| Keeps reading the body for 2 s after the deadline | red | red |
| Waits 2.5 s after the headers | red | red |
| Waits 2 s in the body loop near the deadline | red | red |
| Body deadline 2 s too long | red | green, but main, s545a and other s553a tests are red |
| Wait before the handshake | red | **green, and nothing else catches it** (GAP 1) |
| Busy loop; `with lock:` alone (stated limits) | not run | green |

**4. Nothing else weakened.** Three hunks in s553a (two removed lines, the `self.call(...)` lines, now indented with the same arguments) and one in the runner (nothing removed). Pinned names,
counts and rows 1 to 67 are untouched, and the clean control, which compares the names, is green.

**5. Test files, each alone.** None of them exists on `b11ce2f`, so there is no base result.

| File | With the restoration |
|---|---|
| Main | 65 run, no red |
| s536a | 26 run, no red |
| s545a | 41 run, no red |
| s553a | 47 run, 5 expected failures, no red |
| s565a, as 12 parts | 22 run, 1 expected failure, no red |
| Whole runner, as 16 ranges | rc 0; 69 rows, 68 killed, row 55 declared; control green 16 times; row lines identical to the builder's |

**6. READY's statements: none false.** Checked: the base and what changed since `aafa0c0`; the module hash; two files changed; the search counts; the manifest (96 of 96 hashes and line counts); the "two faults" table;
the runs above and the three record files (25, 16, 5); rows 1 to 67 equal to s639a's; the attack's three scripts giving the same lines; busy loop and `with lock:` not seen; the cut-off lookup 2 s late, missed by
the runner, killed by R2's, caught by two s565a tests. Its list of what the check does not see is true but leaves out GAP 1.
Not repeated: its 14 pause runs (I read the log). Not checkable here: the 12:41 PM ruling beyond my brief, and the VM101 clone.

## What was not attacked

- The rest of the round 3 delta (s645a's work), and waits at other points before the stop, such as before the lookup.
- Python versions other than 3.10.12, and garbage-collector timing (stated in the request).
- Two variant faults on whole main and s553a were stopped at 50 s, because the planted wait is real time in every fetch. The restored test had already caught both.

## How it was run

- Work trees from `git archive HEAD` plus `clone_files.tar`. One capped job at a time (4 GB), each started with about 19 GB or more available. Parts of a file, or copies of the tree, ran side by side inside a job, as s655a did.
- **Network:** `repro/sitecustomize.py` noted every bind, connect and lookup that Python made, and would have refused any address but 127.0.0.1. It saw only 127.0.0.1 and no lookup (`logs/network_all_runs.txt`).
- `f_variants.txt` ends in a timeout of my own script; `f_variants2.txt` is the rerun. `p_*.txt` were made with s655a's `parts.py`.
- `.gitignore` may hide `logs/` when this folder is added.

Scratch folder: `~/s665a_scratch/` (Kamrui). Proof folder: none.
