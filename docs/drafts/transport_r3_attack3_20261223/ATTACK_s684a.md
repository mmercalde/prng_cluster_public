BREAK: 0, GAP: 1, NIT: 4; KILL LIST: 87 of 87 verified, not killed: 0; READY FOR BETA: no

# s684a: attack on the second restoration and the kill list (transport tests, round 3)

Base: `d1ec02e` (worktree HEAD checked first). STOPPED-MEMORY: none. Nothing here measures hit rate.

**Why not ready:** every fault on the list is killed, but the list misses one kind that round 2's runner killed: a socket time limit that is 2 s too long. Nothing in the runner catches it now, and no limit names it.
The request also says that what is still lost is three constructed forms of a late stop. That is not true.

**For the lead, one decision:** add one line to a test (tried, below), or state the fault as a limit. I recommend the line. Either way Q2, the "overruns" limit and `KILL_LIST.md` need an edit.

## Prior record

**Searches** at `d1ec02e`, `/bin/grep -rliE -- "<term>"`, over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (includes the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. Files found: `FETCH-TRANSPORT` 6, `scraper_fetch_transport` 4, `robotparser` 4, `known equivalent` 2, `NAME_MISMATCH` 0,
`mutation runner` 6, `test names` 4, `UNCONFIRMED` 11, `late return|returns late|late_return` 2, `setprofile` 0, `before the handshake|before the TLS handshake` 0, `settimeout` 0, `handshake limit` 0, `KILL_LIST` 0.

**What already decides or records this:** the X-FETCH-TRANSPORT R1 and R2 pairs in `docs/exchange/`; `docs/exchange/LEDGER.md:176-178`; `docs/exchange/DEFERRED.md:65`; `docs/TODO_CONSOLIDATED.md:507` (row C25);
the advisor ruling of 2026-12-23 2:22 PM, as quoted in my brief; and, in my inputs, `ATTACK_s645a.md`, `ATTACK_s665a.md`, `READY_s655a.md`, `READY_s673a.md`, `KILL_LIST.md`, `ATTACK_s579a.md`.

| Item | Label |
|---|---|
| Rows 70 to 73, the 87 faults, the 6 constructed cases | ALREADY RECORDED (`READY_s673a.md`, `KILL_LIST.md`) |
| GAP 1: a longer socket time limit is lost | NEW as a loss. A longer limit in the number handed to the connection is ALREADY RECORDED (request, limits); that one is killed |
| NIT 1: four faults of s579a are not on the list | The faults are ALREADY RECORDED (`ATTACK_s579a.md:150-159`); the omission is NEW |
| NIT 2 to 4 | NEW, wording |
| CHANGES A RULING | none |

**Not searched:** the owner ruling file, REV9, VM101, SER8, the private repository, s664a's own report (I have it only as quoted by others).

## Findings

### GAP 1. A socket time limit 2 s too long: round 2 killed it, nothing in the runner catches it now

Two places in the transport, same effect: with a 2 s limit, a TLS handshake that never answers is given up after about 4 s, not 2 s.

| Fault | Round 2's runner | This runner |
|---|---|---|
| `sock.settimeout(timeout + 2.0)` in `_connect_with_timeout` | killed by A553's handshake test | **SURVIVED** |
| `settimeout(timeout_seconds + 2.0)` on the socket just before the handshake | killed by A553's handshake test | **SURVIVED** |

- s565a's lookup and path classes are green on both as well. I did not run its other classes or the three record files on them.
- **Why round 2 caught it:** its test server let go after 3 s, so the wrong error came back. Now the server holds for 6 s, and the test has no upper time limit.
- **Why the new check misses it:** the wait is inside the TLS handshake call, which is a planned wait. Its length is not judged.
- **Why main misses it:** main's lookup test records the socket's time limits (`timely_timeouts`) but never checks them.
- **What the request says:** a handshake limit 2 s too long is red in main "because it checks the number handed over". True only when the wrong number is given to the connection object, not when it is set on the socket.
- **A cheap repair, tried on a copy:** in main's `test_r3_g1_bounded_name_lookup`, after `timely_connects` is checked, add `self.assertEqual(max(timely_timeouts), 2.0)`. Green on the unchanged transport, red on both
  faults (`4.0 != 2.0`). It uses no clock, so it does not bring back Beta's R2 Q5 objection. I tried it on that one test only.

Logs: `extras.txt` (first fault), `extras_fixed.txt` (second), `survivors.txt`, `fixcheck.txt`.

### NIT 1. The list leaves out four recorded faults; all four are killed

s579a planted four faults of its own ("own a" to "own d"). I rebuilt them in the round 5 code. Both runners kill all four, by the same tests. They should be on the list, since it says it covers every fault on record.

### NIT 2. The limit on unlisted C functions is wider than "late stops"

`os.system('sleep 2')` between the TCP connect and the handshake, and after a cut-off lookup, was killed in round 2 and survives now. The reason is the stated one, but the request and list speak only of late stops after the
handshake and the body. Say "a wait anywhere in the call".

### NIT 3. "Catching the first two needs a clock limit" is too strong

By reasoning, not tried: a loop that reads no clock could be caught by counting executed lines with a trace hook. "We know of no simple check without a clock" would be true.

### NIT 4. Wrong line number

The request puts row C25 at line 501 of `docs/TODO_CONSOLIDATED.md`. At `d1ec02e` it is line 507; line 501 is row C19.

## The five tasks

**1. Inputs.** `sha256sum -c --quiet SHA256SUMS_lead`: no error, rc 0. I read the second restoration, the kill list, and what they needed.

**2. The patch is test-only.** The transport package is not on main, so there is no HEAD version of the module to compare with, and the patch does not apply to a bare `git archive HEAD` tree. The request says the package is not on main.
I built round 2's state instead (last section).

| Check | Result |
|---|---|
| `git apply --check`, then apply | rc 0, rc 0 |
| Module before and after | `c20c8d18eb0e1744ccfb46280aa2c09d399180f7736556ecfe5ce94e51ed6d82`, the hash in the R2 request |
| Files changed | main, s553a, s565a and the runner; all under `tests/` |
| Hashes and line counts of the changed test files | as in the request |
| First restoration plus `RESTORATION2.diff` | the same six test files, byte for byte |

**3. The kill list: 87 of 87 verified, none not killed.**

- I planted each of the 87 faults, and rows 67 to 73, in a copy and ran only the named test: 94 of 94 red, each with a failed assertion. The 40 named tests are all green without a fault (`direct.txt`).
- I ran the package's whole runner: rc 0, 72 killed, row 55 declared. All 73 row lines equal the builder's log (`runner_all.txt`).
- The 22 faults of the list's part 2 I checked by the named test only, not through the runner. For the "round 2 killed it" column I compared the list with the builder's logs: no mismatch.

| Row | Named test | Message |
|---|---|---|
| 70, 71, 73 | s553a's lookup test | `['sleep'] != []` |
| 72 | s553a's lookup test | `lookup wait of 2.499 s, deadline 0.5 s` |

**4. The builder's 6 cases.** Round 2's runner killed all six and this one lets all six through (run by me). So something was lost in each.

| Case (after the handshake, and after the body) | Is the reason true? |
|---|---|
| `with lock:` on a lock not taken with `acquire()` | Yes, the check sees no call. See NIT 3 on "needs a clock limit" |
| A loop that reads no clock | Yes, it makes no call. NIT 3 again |
| `os.system('sleep 2')` | Yes, the name is not on the check's list. Adding a name fixes one function, not the kind |

All six are named in the request as limits. That meets the ruling for these six.

**5. The request.** It opens with `## Prior record`, after a short "Read first" note, and has a "Searches run" block. I repeated its searches at `d1ec02e` and got the same counts. All file hashes in its tables match the files I have or built.
The limits I tested are true, except for GAP 1, NIT 2 and NIT 3. Not repeated: its limits on names, on planted pauses and on the F2 pair. Two things the builder also lists: the sentence that nobody has read the second
restoration needs an edit now, and the review clone must hold s665a's report at the path the request names.

## How it was run

- **Base of the trees.** The transport package is not on main, so `git archive HEAD` alone has none of its files and the patch does not apply there (`No such file or directory`). I put the seven files of
  `restore1/.../clone_files.tar` on the archive and reversed `package_tests_r3_restored.diff`. That gives exactly the seven hashes of the R2 request; the patch was checked and applied on that.
- One test process at a time, inside my 4 GB cap.
- **Network:** s665a's guard, read first, refused every address but 127.0.0.1.
- My first form of the second GAP 1 probe called `gettimeout`, which the fake sockets lack, so both runners killed it for the wrong reason (`extras.txt`, #78 and #85). `extras_fixed.txt` has the sound form.
- The scripts in `repro/` need `recorded.py`, `extra2.py` and `sitecustomize.py` from `restore2/logs/scripts/`. `.gitignore` may hide `logs/` when this folder is added.
- **Not attacked:** the rest of the round 3 delta, false kills by the new check on a slow machine (I read the builder's logs only), Python versions other than the venv's.

Scratch folder: `~/s684a_scratch/` (removed). Proof folder: none.
