RESTORED: 4, MODULE UNTOUCHED: yes

# s673a: the third lost catch is back in the round 3 delta, with three others of the same kind

Base: d1ec02ecf90452ad57f00c345e705af469f375f8 (checked first; `git diff --stat b11ce2f d1ec02e` shows `docs/` only). STOPPED-MEMORY: none. Nothing here measures hit rate.
Module: `c20c8d18eb0e1744ccfb46280aa2c09d399180f7736556ecfe5ce94e51ed6d82`, the same as in `READY_s655a.md`.

**Not ready to relay yet:** the attacker still has to check `RESTORATION2.diff` and `KILL_LIST.md` (ruling 2:22 PM). Nobody but me has read them.

## For the lead: one decision

Every fault on record that round 2's runner killed is killed now. **Three kinds of late stop that I built myself still get past the runner,** and round 2's clock limits caught them:
a `with lock:` on a lock that something else holds, a loop that reads no clock, and a C function that is not on the check's list. Catching the first two needs a clock limit again, which is what Beta
objected to in R2 Q5. I named all three as limits in the request, which the ruling allows. `KILL_LIST.md` counts them (6 cases, each kind at two places).

## Prior record

**Searches** at `d1ec02e`, `/bin/grep -rliE`, over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (includes the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. Files found: `FETCH-TRANSPORT` 6, `scraper_fetch_transport` 4, `robotparser` 4, `known equivalent` 2, `NAME_MISMATCH` 0,
`mutation runner` 6, `test names` 4, `UNCONFIRMED` 11, `late return|returns late|late_return` 2, `setprofile` 0 (all as before); `before the handshake|before the TLS handshake` 0; `busy loop` 0.

**What already decides or records this:** the X-FETCH-TRANSPORT R1 and R2 pairs in `docs/exchange/`; `LEDGER.md:176-178`; `DEFERRED.md:65`; `docs/TODO_CONSOLIDATED.md:507` (row C25); the advisor rulings of
2026-12-23, 10:18 AM, 10:56 AM, 12:41 PM and 2:22 PM, as quoted in my inputs and brief; `ATTACK_s645a.md`; `READY_s655a.md`; `ATTACK_s665a.md`.

| Item | Label |
|---|---|
| The wait before the TLS handshake, and restoring it | ALREADY RECORDED (s665a GAP 1; ruling 2:22 PM) |
| Cut-off lookup 2 s late; lookup wait 2 s too long: missed by the runner, caught by s565a | ALREADY RECORDED (request, limits). Restoring them: ruling 2:22 PM |
| A failed lookup handed over 2 s late | NEW |
| A TLS type name that is not recognised | ALREADY RECORDED (s665a NIT 1) |
| CHANGES A RULING | none |

**Not searched:** the owner ruling file, REV9, VM101, SER8, the private repository.

## What was lost and is back

| Row | Fault | Round 2's runner | Before this step | Now |
|---|---|---|---|---|
| 70 | 2 s wait between the TCP connect and the TLS handshake (GAP 1) | killed | SURVIVED | killed |
| 71 | Cut-off lookup handed back 2 s late | killed | SURVIVED (s565a red) | killed |
| 72 | Lookup wait 2 s longer than the time left | killed | SURVIVED (s565a red) | killed |
| 73 | Failed lookup handed over 2 s late by its own thread | red as `TEST_ERROR`, so a PROBLEM, not a kill | SURVIVED | killed |

All four are killed by s553a's `test_GAP1_lookup_phase_is_bounded_by_the_deadline`. Rows 70 to 72 before this step: `logs/before_row70.txt` to `before_row72.txt`. Row 73 before this step:
`logs/sweep_stage2.txt`, line 601. That one was not a round 2 kill in the strict sense; I restored it because round 2 went red on it and the package did not.

## The change (`RESTORATION2.diff`, two test files)

- **s553a tests:** the check on waits now judges the whole call and the lookup's thread, not only what follows the stop. Two waits are planned: the TLS object's own calls, and one lookup wait that asks
  for no more than the deadline. Anything else is red, and so is a loop that reads the clock over 10,000 times. It still takes no time measurement. It is used in the two TLS tests and in the lookup test,
  which also gets a short fourth part for a failed lookup.
- **Runner:** rows 70 to 73. No test name or count changed.
- **s665a's NIT 1** is covered as well: with the TLS type name not recognised, both late stops are still red (`logs/blind.txt`).

## What was run

One capped job at a time (4 GB, 8 GB or more available at each start), with one slip: the end of my first sweep overlapped a clean s553a run and the start of the whole runner. All were green or as expected.
Inside a job, parts ran side by side, as s655a did. A guard refused every address but 127.0.0.1; it saw only that one.

| Run, final files | Result |
|---|---|
| Main; s536a; s545a, each alone | 65, 26, 41 run; no red |
| s553a alone, twice | 47 run, 5 expected failures; no red |
| s565a, 12 parts | 22 run, 1 expected failure; no red |
| Whole runner, 14 ranges | rc 0, 73 rows: 72 killed, row 55 declared. Rows 1 to 69 print the same lines as s655a's log |
| `tests_s579a.py` round-5 form, `tests_s587a.py`, `tests_s597a.py` | 25, 16, 5 run; no red |
| Round 2's own runner on round 2's files | 65 killed, row 55 declared |
| The 28 recorded faults | 22 were round 2 kills, all killed now; 6 are a PROBLEM in both runners |
| A 2 s sleep before each of 245 statements of the sender | none red in round 2 and green now |
| False kills: 14 planted-pause runs on the unchanged transport | all green |
| False kills: the attack's three scripts | same lines as before; the kills already stated in the limits are still there |

In `logs/checks.txt` the label `r3` is round 2's files as well; I had no use for the state between.

## The request

Q2 is corrected. Q6 has the new rows, the search and the wider check. The limits, line numbers, hashes, base and run table are brought up to date, and `KILL_LIST.md` is named as the attached list.
The other four gaps stand as stated limits, as before.

## For the lead, after the attacker

1. The sentence in the request under "Who checked whom" that nobody has read the second restoration needs an edit then.
2. s655a's `clone_files.tar` and `CLONE_MANIFEST.txt` are out of date. The review clone needs HEAD `d1ec02e`, the two changed test files, this folder, and s665a's report in `docs/drafts/transport_r3_attack2_20261223/`,
   where the request points. I did not build it.
3. `.gitignore` hides `logs/` when this folder is added.

Scratch folder: `~/s673a_scratch/` (Kamrui). Proof folder: none.

Stopped on: nothing.
