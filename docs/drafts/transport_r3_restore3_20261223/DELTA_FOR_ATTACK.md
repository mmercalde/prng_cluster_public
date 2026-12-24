# What changed from the second restoration (s695a, for the attacker)

Base: `b6f5e60f`. Compare against `restore2/` (s673a). Attack only what is listed here. The module is unchanged: `c20c8d18eb0e1744ccfb46280aa2c09d399180f7736556ecfe5ce94e51ed6d82`.

**1. Code: `RESTORATION3.diff`, two test files.** `package_tests_r3_restored3.diff` is the whole set against round 2.

| File | Change | sha256, was | sha256, now |
|---|---|---|---|
| `tests/test_scraper_fetch_transport.py` | One assertion and its comment, lines 3186-3187, in `test_r3_g1_bounded_name_lookup` | `5380d9ee...` | `286166a68332b5e6683ff20d9c042b88f0dd641a67eecdc82f128af7d120bde7` |
| `tests/test_scraper_fetch_transport_mutants.py` | Rows 74 and 75, the two planted faults (lines 1073-1087) | `992b6421...` | `2defb0864f818e12559a9422722db32a397b94cdf0498aab4c519d10da31b8d8` |

No test name or count changed. s536a, s545a, s553a and s565a are the second restoration's files, byte for byte.

**2. The assertion is not s684a's exact line.** s684a proposed `self.assertEqual(max(timely_timeouts), 2.0)`. I used
`self.assertEqual({t for t in timely_timeouts if t is None or t >= 2.0}, {2.0})`. For a list of numbers the two pass and fail alike. With a limit of `None` (wait for ever), `max` raises a `TypeError`;
the runner reports an error in a test as a PROBLEM, not as a kill, and round 2's runner did kill that fault. The form used fails as an assertion.

**3. `KILL_LIST.md`.**
- Part 2 has 9 more rows, all killed: the two time-limit faults, the two `None` forms, s684a's thread join, and s579a's four own faults (s684a NIT 1).
- Part 4 has 6 more rows, all **not killed**: `with lock:`, a loop that reads no clock, and `os.system`, each before the TLS handshake and after a cut-off lookup. s684a measured the two `os.system` cases (NIT 2);
  the other four are mine. 12 in all.
- The totals, the reasons under part 4, and who ran what are rewritten. The rows of part 1 and the old rows of parts 2 to 4 are untouched.

**4. The request.**
- Q2 is rewritten; the sentence about "only three constructed forms" is gone.
- Limits: "overruns" and "the check on waits" are rewritten (s684a GAP 1, NIT 2, NIT 3).
- Q6: two more table rows, one bullet on the socket's time limit, and three small wording changes.
- `## Prior record`: searches repeated at `b6f5e60`, one row of new terms, two label rows, row C25 at line 507 (NIT 4). The "Searches run" block is kept.
- "What was run" is my runs. "Who checked whom", the attack table, base, hashes and the record list are brought up to date.
- Line numbers: Main after line 3185 moved by 2, M after line 1072 by 15.

**Worth trying:** a time limit that is wrong in a way the fake socket in main's lookup test does not see (not set with `settimeout`, or only on a real socket); the new assertion red on the unchanged transport;
any sentence in Q2 or the limits that a measurement contradicts.
