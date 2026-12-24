CATCH RESTORED: yes; module untouched: yes; not-killed lines left: 12 (each a named limit: yes)

# s695a: the lost time-limit catch is back in the round 3 delta

## Prior record

**Searches** at `b6f5e60`, `/bin/grep -rliE -- "<term>"`, over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (includes the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. Files found: `FETCH-TRANSPORT` 6, `scraper_fetch_transport` 4, `robotparser` 4, `known equivalent` 2, `NAME_MISMATCH` 4
(all on `study_name_mismatch`, another subject), `mutation runner` 6, `test names` 4, `UNCONFIRMED` 11, `late return|returns late|late_return` 2; and 0 each for `setprofile`, `settimeout`,
`socket.{0,20}time limit|time limit.{0,20}socket`, `timely_timeouts`, `handshake limit`, `KILL_LIST`.

**What already decides or records this:** the X-FETCH-TRANSPORT R1 and R2 pairs in `docs/exchange/`; `docs/exchange/LEDGER.md:176-178`; `docs/exchange/DEFERRED.md:65`; `docs/TODO_CONSOLIDATED.md:507` (row C25);
the advisor rulings of 2026-12-23, 12:41 PM and 2:22 PM, as quoted in my brief; and, in my inputs, `ATTACK_s684a.md`, `READY_s673a.md` and `KILL_LIST.md`.

| Item | Label |
|---|---|
| The socket time limit 2 s too long, and restoring it | ALREADY RECORDED (s684a GAP 1; the two rulings) |
| The same fault with no limit at all (`None`) | NEW |
| `os.system` before the handshake and after a cut-off lookup: not killed | ALREADY RECORDED (s684a NIT 2) |
| `with lock:` and a loop that reads no clock at the same two places: not killed | NEW as measurements; the kinds are ALREADY RECORDED (`KILL_LIST.md`, part 4) |
| s579a's four own faults added to the list | ALREADY RECORDED (s684a NIT 1) |
| CHANGES A RULING | none |

**Not searched:** the owner ruling file, REV9, VM101, SER8, the private repository.

## Status

Base: b6f5e60f32ebf1e0a4fb5e0bbe83dd460153a2a5 (checked first). STOPPED-MEMORY: none. Inputs: `sha256sum -c --quiet SHA256SUMS_lead`, no error, rc 0. Nothing here measures hit rate.
Module: `c20c8d18eb0e1744ccfb46280aa2c09d399180f7736556ecfe5ce94e51ed6d82` before and after, the hash in the R2 request. The patches touch only `tests/`.

**Not ready to relay yet, in my view:** nobody but me has read this change. `DELTA_FOR_ATTACK.md` lists it for an attacker.

## The catch

One assertion in main's `test_r3_g1_bounded_name_lookup`, and two rows in the runner (74, 75). That test alone, `logs/lost_catch.txt`:

| Transport | Second restoration's test | Now |
|---|---|---|
| Unchanged | green | green |
| +2 s in `_connect_with_timeout` | green | **red** |
| +2 s just before the handshake | green | **red** |
| No limit (`None`), at either place | green | **red** |

**It is not s684a's exact line.** `max(timely_timeouts)` raises an error on `None`, and the runner calls an error in a test a PROBLEM, not a kill. Round 2's runner killed that fault too, so I wrote the check
to fail as an assertion there. For a list of numbers the two forms agree.

## What is still not killed

12 cases, up from 6. Nothing got worse: I tried the same three kinds of wait at two more places, and the list now says so. The kinds are a `with lock:`, a loop that reads no clock, and a C function that is not on the check's
list. Round 2's runner killed all 12. Each is named in the request as a limit, with its reason.

## What was run

One test process at a time inside my 4 GB cap; the kernel's counter shows no kill. A guard refused every address but 127.0.0.1, and only that one was seen (`logs/network.txt`).

| Run, final files | Result |
|---|---|
| Main; s536a; s545a, each alone | 65, 26, 41 run; no red |
| s553a; s565a, each alone | 47 run, 5 expected failures; 22 run, 1 expected failure; no red |
| Whole runner, unsplit | rc 0, 75 rows: 74 killed, row 55 declared. Rows 1 to 73 print the same lines as in s684a's log |
| `tests_s579a.py` round-5 form, `tests_s587a.py`, `tests_s597a.py` | 25, 16, 5 run; no red |
| Every listed kill, only the named test (`logs/direct.txt`) | 105 of 105 red with a failed assertion (rows 1 to 75 but 55, and the 31 faults of part 2); the 41 named tests are green without a fault |
| The 12 cases and the added faults through the runners (`logs/cases.txt`) | as the list says |

Not repeated: s673a's sleep search, its planted-pause runs on the unchanged transport, and the faults of the list's part 3. The check on waits has not changed since those runs.

**Base of the trees.** The transport package is not on main and not in my inputs. I took it from `~/s673a_inputs/restore/clone_files.tar` (read only), put it on a `git archive HEAD` tree and reversed
`package_tests_r3_restored.diff`, as s684a did. That gave the seven hashes of the R2 request; the second restoration on top gave the hashes in its request.

## For the lead, before the request is sent

1. The sentence under "Who checked whom" that no second person has read the third restoration needs an edit after an attack.
2. The review clone must be at `b6f5e60` with the final test files, this folder as `docs/drafts/transport_r3_restore3_20261223/`, and s684a's report as `docs/drafts/transport_r3_attack3_20261223/ATTACK_s684a.md`, where the
   request points. I did not build it.
3. `.gitignore` hides `logs/` when this folder is added.

Scratch folder: `~/s695a_scratch/` (Kamrui, removed). Proof folder: none.
