REQUEST READY FOR BETA AS IT IS: no; sentences to add or correct: 12; new not-killed faults found: 1

# s699a: last re-read of the third restoration (transport tests, round 3)

## Prior record

**Searches** at `b6f5e60`, `/bin/grep -rliE -- "<term>"`, over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (includes the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. Files found: `FETCH-TRANSPORT` 6, `scraper_fetch_transport` 4, `robotparser` 4, `known equivalent` 2, `NAME_MISMATCH` 4,
`mutation runner` 6, `test names` 4, `UNCONFIRMED` 11, `late return|returns late|late_return` 2; 0 each for `setprofile`, `settimeout`, `socket.{0,20}time limit|time limit.{0,20}socket`, `timely_timeouts`,
`handshake limit`, `KILL_LIST`, `setdefaulttimeout`, `setblocking`. The request's own counts are the same.

**What already decides or records this:** the X-FETCH-TRANSPORT R1 and R2 pairs in `docs/exchange/`; `docs/exchange/LEDGER.md:176-178`; `docs/exchange/DEFERRED.md:65`; `docs/TODO_CONSOLIDATED.md:507` (row C25);
the advisor ruling of 2026-12-23, about 4:07 PM, as quoted in my brief; in my inputs, `ATTACK_s684a.md`, `READY_s695a.md`, `KILL_LIST.md`.

| Item | Label |
|---|---|
| Rows 74 and 75; the 12 not-killed cases | ALREADY RECORDED (`READY_s695a.md`, `KILL_LIST.md` part 4) |
| A 4 s limit given by `socket.setdefaulttimeout` is not killed | NEW as a measurement; the request says such a route "was not tried" |
| The new assertion does not see the limit line being removed (another test does) | NEW |
| A simple change to the check sees the `with lock:` cases | NEW; the request says no such check is known |
| CHANGES A RULING | none |

**Not searched:** the owner ruling file, REV9, VM101, SER8, the private repository.

## Status

- Base: `b6f5e60` (first command). `sha256sum -c --quiet SHA256SUMS_lead`: no error, rc 0. STOPPED-MEMORY: none; the kernel counter shows no kill.
- Nothing here measures hit rate. The restoration does what it says. What is wrong is wording in the request, plus one more limit to state. No code change is asked for.

## 1. The delta

| Check | Result |
|---|---|
| Module before and after the package | `c20c8d18eb0e1744ccfb46280aa2c09d399180f7736556ecfe5ce94e51ed6d82`, unchanged, as in the R2 request |
| Package on round 2's tree | applies, rc 0; changes four files, all under `tests/`; their hashes are the request's |
| Changed test file, unchanged transport | 65 run, OK (`logs/main.txt`) |
| Rows 74 and 75 (limit 2 s too long, both places) | both killed, by main's lookup test; control green (`logs/rows_74_75.txt`) |
| The `settimeout` line removed altogether | killed, by A553's handshake test (`logs/probe_new_mine.txt`). **Main's new assertion alone stays green** (`logs/single.txt`, A) |

Why the assertion misses the removal: after the connect, the transport sets the read limit on the same socket, also 2 s. So `2.0` is in the list either way. The builder's "no limit" fault was `None`, which it does see.
The runner catches both, so nothing is lost. The request's sentence is too strong (correction 1).

I saw no way for the assertion to be red on the unchanged transport: it reads no clock, and the first limit set is always the 2 s asked for.

## 2. The 12 not-killed cases

I ran all 12 through both runners. **Round 2 killed 12 of 12; this one lets 12 of 12 through** (`logs/probe_r2_twelve.txt`, `logs/probe_new_twelve.txt`), by the tests the kill list names. Each reason was checked with a bare profile hook (`logs/reasons.txt`).

| Kind (4 places each) | Round 2 killed it | Is the reason true? |
|---|---|---|
| `with lock:` | 4 of 4 | **Half.** Python reports no call for taking the lock, but it does report the release (`__exit__`). The check misses it because that name is not on its list |
| Loop that reads no clock | 4 of 4 | Yes. The hook reports nothing |
| `os.system('sleep 2')` | 4 of 4 | Yes. The call is reported; the name is not on the list |

**"We know of no simple check for the first two" is not true for the lock.** On a copy, I let the hook also note a lock's `__exit__` when it is called straight from the transport's code: two changed lines. A553's three wait tests stayed
green on the unchanged transport (one run), and all four lock cases went red (`logs/single.txt`, B). Under the ruling this is stated, not built. I did not test it for false kills on a slow machine or on other Pythons.

## 3. Other time-limit faults I tried

| Fault | Round 2's runner | This runner |
|---|---|---|
| **The limit line replaced by a default limit of 4 s (`socket.setdefaulttimeout`)** | killed, A553's handshake test | **SURVIVED** |
| The limit switched off by `setblocking(True)`, guarded so that the fake socket does not object | killed | killed, A553's handshake test |
| The connection tried a second time after a handshake timeout | killed | killed, A553's handshake test |
| The read limit 2 s too long, set after the connect | killed | killed, a different main test |

The survivor gives up a dead handshake after about 4 s, not 2 s. Main's fake socket never sees the default, and A553's server holds for 6 s with no upper time limit in the test.

## 4. The request, read whole

- It has the "Searches run" block; its counts repeat. All 33 file hashes and line counts in its tables match the files I have or built. The line numbers I checked point where they say. The commit descriptions are true.
- A "Read first" note stands before `## Prior record`. The project rule wants that section before anything else, and the R2 request had no such note (correction 8).

### Corrections (line numbers of the request)

1. **Lines 258-259.** Replace "It now requires that the 2 s asked for was set and that nothing longer, or no limit at all (`None`), was." with:
   > It now requires that 2 s is among the limits set and that nothing longer, and no `None`, is. If the line that sets the limit before the connect is removed altogether, this test stays green, because the read limit set later is also 2 s; A553's handshake test kills that one.
2. **Line 301.** Replace "a longer limit reached in another way was not tried." with:
   > A longer limit reached in another way can pass: with that line replaced by a default limit of 4 s (`socket.setdefaulttimeout`), your R2 runner killed the fault, by A553's handshake test, and this one lets it through (`REREAD_s699a.md`, `logs/probe_new_mine.txt`). It is a stated limit.

   In the same point, change "The main suite is what kills it:" to "For a limit given to the connection object or set with `settimeout`, the main suite is what kills it:".
3. **Line 305.** Replace "Python reports no call for it;" with:
   > Python reports no call for taking it. It does report the release (`__exit__`), and that name is not on the check's list;
4. **Line 309.** Replace the sentence "We know of no simple check for the first two without a clock limit, which is what your R2 Q5 objected to." with:
   > We know of no simple check for the loop without a clock limit, which is what your R2 Q5 objected to. For the lock there is one: a trial on a copy that also notes a lock's `__exit__` called from the transport's own code was red on all four lock cases and green on the unchanged transport (one run; `REREAD_s699a.md`). It is not in this package: the third restoration is the last, and the trial was not tested for false kills. `KILL_LIST.md`, part 4, still has the older wording.
5. **Q2, lines 223-226.** After "all 12 pass this runner." add:
   > One more is known since that list was written, and is not on it: a 4 s limit given by `socket.setdefaulttimeout`. That makes 13 cases known to be lost.
6. **Line 8.** After "all of them stated limits." add:
   > A thirteenth, found after the list was written, is in the limits under "overruns".
7. **Line 198.** Replace "No second person had read the third one when this text was written." with:
   > s699a, who wrote none of it, read the third one: it holds, and one more lost fault was found, which is stated as a limit and not fixed (advisor ruling, 2026-12-23, about 4:07 PM).
8. **Lines 6-10.** Move the "Read first" note to below the `## Prior record` section, as the first paragraph of "Where to read it".

### Additions

9. Governing table, after line 26:
   > | Advisor ruling, 2026-12-23, about 4:07 PM, under the owner's delegation | The third restoration is right and is the last; anything a further read finds is stated here as a limit with its evidence |
10. Label table, after line 63:
    > | A 4 s limit given by `socket.setdefaulttimeout` is lost; a lock's release can be seen by the hook | NEW: Limits, `REREAD_s699a.md` |
11. "Who checked whom" table, after line 208:
    > | s699a | A longer limit given by `socket.setdefaulttimeout` passed | Limits, overruns | No: R2's runner killed it |
12. Record table, after line 120: a row for `docs/drafts/transport_r3_reread_20261223/REREAD_s699a.md`, with its line count and its sha256 from `SHA256SUMS` in this folder.

## How it was run

- **Base of the trees.** The transport package is not on main. As s695a did, I put `~/s673a_inputs/restore/clone_files.tar` (read only) on a `git archive HEAD` tree and reversed `package_tests_r3_restored.diff`. That gave the seven R2 hashes.
- One test process at a time in this job's 4 GB cap, Python 3.10.12. A guard refused every address but 127.0.0.1, and only that one was seen (`logs/network.txt`).
- `repro/probe.py` and `repro/single.py` need `recorded.py` and `extra2.py`, in s673a's `logs/scripts/` (I had s695a's `recorded_more.py` appended to the first; neither script uses it).
- **Not repeated:** the whole 75-row runner, the other suites alone, the 105 named kills. I compared the builder's log for rows 1 to 73 with s684a's: the same lines.
- `.gitignore` may hide `logs/` when this folder is added.

Scratch folder: `~/s699a_scratch/` (removed). Proof folder: none.
