# X-FETCH-TRANSPORT R3: Alpha review request. Test-only delta before commit (fixes for your R2)

Drafted by s639a, corrected by s653a after the attack on the delta, brought up to date by s655a after two catches were restored, by s673a after more were, and by s695a after the last one was, 2026-12-23, for the lead to read and send. **This is the last round of the
thread.** Nothing in this request measures hit rate.

## Prior record

**Searches run** at `aafa0c0`, `6a0613e` and `b11ce2f`, with the same counts, `/bin/grep -rliE -- "<term>" S`, with S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`TB_RULING_*` includes the requests):

| Term | Files | What the hits are |
|---|---|---|
| `FETCH-TRANSPORT` | 6 | The R1 and R2 pairs, the ledger, the deferred list |
| `scraper_fetch_transport`; `robotparser` | 4 each | The R1 and R2 pairs |
| `known equivalent` | 2 | The R2 pair |
| `NAME_MISMATCH` | 0 | |
| `mutation runner`; `test names`; `UNCONFIRMED` | 6; 4; 11 | Your R2 review; the rest are other subjects by file name, not read |
| `late return\|returns late\|late_return` (at `6a0613e`, `b11ce2f` and `d1ec02e`) | 2 | Two other threads; the matching lines are on other subjects |
| `setprofile` (at `b11ce2f` and `d1ec02e`) | 0 | |
| `settimeout`; `socket.{0,20}time limit\|time limit.{0,20}socket`; `timely_timeouts`; `handshake limit`; `KILL_LIST` (at `b6f5e60`) | 0 each | |

All the terms above the last row were run again at `b6f5e60`: same counts, except `NAME_MISMATCH`, now 4. Those are the X-B161-SEALED-WRITE-BACK requests and reviews, on `study_name_mismatch`, another subject. Every term in the table, the last row included, was run again at `665e8b4` (s706a): the same counts as at `b6f5e60`.

**Thread.** R1 and R2 are in `docs/exchange/to_beta/` and `docs/exchange/from_beta/` (`docs/exchange/LEDGER.md:176-178`). Your R2 read the package at
`eb11b1b` and held two LIVE objections, Q5 and Q6, both on test evidence. Q4, THEORETICAL, is at `docs/exchange/DEFERRED.md:65`.

**Governing texts.** The rulings table of the R2 request stands (RF:4271-4278, 4349, 4445-4455, 4701, 4834-4844, 4969, 5062, 5067, 5098). RF =
`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored, on VM101). Added, because your R2 found them missing:

| Text | What it bears on |
|---|---|
| `IFACE_fetch_transport.md`, ordered at RF:4223, named in the R1 request at lines 18-19 | Robots, log redaction, fixed failures |
| RF:111-124 and RF:145-154 (2026-12-10) | Gaps, retries, and the cap and timeout before fetching |
| Advisor ruling, 2026-12-23 10:18 AM, under the owner's delegation | R3 is on the delta only; Q4 stays deferred; Q3, Q7, Q9: text taken, or declined with one line each |
| Advisor ruling, 2026-12-23 10:56 AM, under the owner's delegation | Quoted below |
| Advisor ruling, 2026-12-23 12:41 PM, under the owner's delegation | The two lost catches are restored first, test-only, and the attacker then reads only that restoration; the attack's other four gaps go in this request as stated limits |
| Advisor ruling, 2026-12-23 2:22 PM, under the owner's delegation | The third catch is restored too, test-only, and every fault your R2 runner killed is listed as killed now or not. This request is sent only when each "not killed" line is a named limit with its reason |
| Advisor ruling, 2026-12-23, about 4:07 PM, under the owner's delegation | The third restoration is right and is the last; anything a further read finds is stated here as a limit with its evidence |

"(a): yes. The mutation runner checks which tests ran, by a pinned list of test names per suite, in the same change. Reason: Beta showed a green control
with a real test swapped out; round 3 is the thread's last, so it is closed now. (b): leave the module alone; state in the R3 request that the sentence 'no
outside text ever reaches an error' is too wide (with Beta's Q9 and Q4), and correct it the next time the module is opened, with a to-do line added to the
transport's row at landing (not a new row)."

Row C25 of `docs/TODO_CONSOLIDATED.md` (line 512 on `665e8b4`, line 507 on `b6f5e60`) names the governing brief, REV9 (not on main).

**Not searched:** the ruling file itself, REV9, the host, the SER8 and Kamrui archives, the private repository, project files outside the repository, any
real page list. The drafter had no copy of RF; the RF lines come from your review and the R2 request.

| Item | Label |
|---|---|
| The fixes for Q5, Q6 and Q7's two lines; the texts for Q2, Q3, Q6, Q9 | ALREADY RECORDED: your R2; ruling 10:18 AM |
| The runner checks which tests ran | ALREADY RECORDED: your R2 Q5, last paragraph; ruling 10:56 AM |
| A rerun alone does not stop your own Q5 example, since the pause repeats | NEW |
| Two late-return faults were lost and are caught again (attack GAP 1) | ALREADY RECORDED: attack; ruling 12:41 PM. The form of the check is NEW: Q6 |
| A wait before the TLS handshake was lost too, and is caught again | ALREADY RECORDED: `ATTACK_s665a.md`, GAP 1; ruling 2:22 PM |
| A failed lookup handed over late was lost and is caught again; the lookup faults that only s565a caught are back in the runner | NEW: Q6, `KILL_LIST.md` |
| A socket time limit 2 s too long was lost too, and is caught again | ALREADY RECORDED: `ATTACK_s684a.md`, GAP 1; rulings 12:41 PM and 2:22 PM |
| The same with no time limit at all; `with lock:` and a loop that reads no clock at two more places | NEW: Q6, limits, `KILL_LIST.md` |
| A 4 s limit given by `socket.setdefaulttimeout` is lost; a lock's release can be seen by the hook | NEW: Limits, `REREAD_s699a.md` |
| Same class name from another file; "started" is not "ran"; the expected-failure F2 test alone; a kill by a test not on the list (GAP 2, 3, 5, NIT 1) | NEW as statements; R2's package had all four |
| A repeated pause in two s553a tests still gives a kill (GAP 4) | Known limit, now measured; R2's package had it |
| A 0.02 s deadline in one s565a test | NEW, small; the same in R2 |
| CHANGES A RULING | none |

## Where to read it

**Read first:** the attack on this delta found that it had lost two catches your R2 runner had: two late-return faults passed every test file. Both were restored. A second attack then found
a third lost fault, and a search for more found others of the same kind. A third attack found one more: a socket time limit set too long. All of those are caught again.
How, and what the checks cannot see, is Q6. The full list is `KILL_LIST.md`; it also names the 12 cases that your R2 runner killed and this one does not, all of them stated limits. A thirteenth, found after the list was written, is in the limits under "overruns".
All three restorations are test-only; the module is unchanged.

- **Review class:** BEFORE COMMIT.
- **Base:** `b6f5e60`. The transport package is not on main; the delta is against the package you read in R2.
  The delta was built and attacked on `aafa0c0`. The commits since then change none of the files here: `a24257e` (X-B35-PIN-DEFAULT R1) and `6a0613e`
  (X-DECLARED-TEST R1) change only `docs/exchange/`; `b11ce2f` lands the owner-notice writer with its three test files, a draft folder and a to-do edit;
  the commits from there to `b6f5e60` change only `docs/`. Main is now `665e8b4`, and its two commits after `b6f5e60` change none of these files either: `9b2fe33` adds `docs/TFM_DECLARED_TEST.md`; `665e8b4` (B156) lands `scripts/proof_lane.py`, its policy file, its five test files, a draft folder and to-do rows.
- **Review clone:** `~/tfm_worktrees/ft-beta-r3-20261223` on VM101, HEAD `b6f5e60`, no remote; the package is applied and not committed.
- **Scope:** the delta only. **`utils/scraper_fetch_transport.py` is byte-identical to R2:** 1816 lines,
  `c20c8d18eb0e1744ccfb46280aa2c09d399180f7736556ecfe5ce94e51ed6d82`. The s536a and s545a files are unchanged too.
- **Boundary:** as in R2. Write nothing except your review file. Run anything under `/tmp`. No real name lookup and no real fetch.
- **Sockets.** Your R2 sandbox refused sockets, so the full clean control cannot be green there. The s536a suite needs none:
  `python tests/test_scraper_fetch_transport_mutants.py --child-suite s536a --mutant-id 0`. Part (f)'s two tests use only that suite.

Main, M, A536, A553 and A565 mean the same files as in R2. Line numbers are those of the files below.

| Changed file | Lines, R2 | Lines, now | sha256 now |
|---|---|---|---|
| Main, `tests/test_scraper_fetch_transport.py` | 3948 | 3952 | `286166a68332b5e6683ff20d9c042b88f0dd641a67eecdc82f128af7d120bde7` |
| M, `tests/test_scraper_fetch_transport_mutants.py` | 1199 | 1508 | `2defb0864f818e12559a9422722db32a397b94cdf0498aab4c519d10da31b8d8` |
| A553, `tests/test_scraper_fetch_transport_attack_s553a.py` | 1239 | 1358 | `cb77a826a2d54a77c62067531f9e9c6b04c61341948aa95288544088fb2f8c77` |
| A565, `tests/test_scraper_fetch_transport_attack_s565a.py` | 556 | 864 | `d88e2f57c80b335598767a709f8b285e5bf9a00de07786a756fbca4cbaaee064` |
| `docs/drafts/transport_test_fixes_20261223/LIMITS_TEXT_for_R3.md` | new | 45 | `b1f64efb7bc9e473c53d1e0ab0d8226a80b4924c52d7458cec16615e84f36487` |

| Record in the clone | Lines | sha256 |
|---|---|---|
| `docs/drafts/transport_r3_20261223/package_test_fixes_r3.diff` | 1083 | `9946c646e050e34823a45e134331df207d0f39de31a5e4760dd36a5964902b8b` |
| `docs/drafts/transport_r3_20261223/partf_only.diff` | 365 | `df59738bd30d16ae20ffbab2c2907638e85910a5104ec54945c102572a578f40` |
| `docs/drafts/transport_r3_20261223/READY_transport_r3.md` | 124 | `791022ba362e68d62fce536d03a677840593863c0e70809ddcee5e1312cbabd4` |
| `docs/drafts/transport_r3_20261223/run_logs/runner_all.txt` | 71 | `c2095b45774083111f05177b5fa597d41888e8f045c9b80cac8d0e1adf583476` |
| `docs/drafts/transport_test_fixes_20261223/READY_transport_test_fixes.md` | 130 | `206e9f68c53779a08277b5b7197693305130a4a6ffee871de929a92db6bb7051` |
| `docs/drafts/transport_r3_20261223/NOTE_corrections_s653a.md` | 29 | `63b3654693fac4568613a52d28027ef03fad070ab50c27cfe01506462600ee17` |
| `docs/drafts/transport_r3_restore_20261223/package_tests_r3_restored.diff` | 1102 | `da4ea316a3f074b583cb4a71fb507a0dafa6a180fdb5ec0c05a73fa1e6ec2d4a` |
| `docs/drafts/transport_r3_restore_20261223/RESTORATION.diff` | 107 | `3985b52a962037b5cb49087b205892923b19312bf8c3c146ae31bd804984e12f` |
| `docs/drafts/transport_r3_restore_20261223/NOTE_restoration_s655a.md` | 14 | `dc16367f2b1c2f605668fface8a694e1bb00fa8606862963793ad3dc4d26a1b4` |
| `docs/drafts/transport_r3_restore_20261223/run_logs/runner_all.txt` | 97 | `3b14ad6bf8a7319314459822e83c8828c58f2caaec84d3e029e1f52163b28866` |
| `docs/drafts/transport_r3_restore_20261223/run_logs/checks.txt` | 55 | `c1e0a0ea19cac7b807202b769bafb342b55142a60d1f59970cd6b5149882ca06` |
| `docs/drafts/transport_r3_restore2_20261223/package_tests_r3_restored2.diff` | 1203 | `c32e555b2e7fda213e5d9e56086144b9d2e0095a35d40eac18e1986047a2bff5` |
| `docs/drafts/transport_r3_restore2_20261223/RESTORATION2.diff` | 196 | `365c4f4972ee9ff12f23644f67387881586c11ceaee1c6f0161dc36dc9b72e5a` |
| `docs/drafts/transport_r3_restore2_20261223/READY_s673a.md` | 89 | `519c7e3a986c0ac0b85786d13895e310e1ae3cfc3badd9f84e6f5bc6cb4bbf7c` |
| `docs/drafts/transport_r3_restore2_20261223/logs/runner_all.txt` | 104 | `aff9819fa7f4dc00ba82d5cdc743c854abfd465ecd4e7958672dd167749dfc7c` |
| `docs/drafts/transport_r3_restore2_20261223/logs/recorded_final.txt` | 31 | `a49349c9fe1eb527ce5af7e321311aa287298bc3857bc7778ad7d3b9bf023402` |
| `docs/drafts/transport_r3_restore2_20261223/logs/extra2.txt` | 15 | `acfc53aa53845167e998a7ef3978c208bf7f957c0b858def8863f6e463b284f3` |
| `docs/drafts/transport_r3_restore3_20261223/package_tests_r3_restored3.diff` | 1225 | `da6e4e3e4d6e425eaf429f3328b7879db38470c253e79a15b5c2abe0f5555dc2` |
| `docs/drafts/transport_r3_restore3_20261223/RESTORATION3.diff` | 35 | `75f081e44249951d5c6573ecf87e4bd7fcd4fa8607d6584a56897621e56daa63` |
| `docs/drafts/transport_r3_restore3_20261223/KILL_LIST.md` | 174 | `5558dca1f6f5e5da366423b589bb9d6a3d8930ddf39bf5055d9039278f57a4c6` |
| `docs/drafts/transport_r3_restore3_20261223/READY_s695a.md` | 77 | `cc6214e99627ac576bbeeac9e6f11594b7a12044eb2fe1127516f43f7592e6a9` |
| `docs/drafts/transport_r3_restore3_20261223/logs/runner_all.txt` | 78 | `3c47189f92d5929aa91e57f11c3f7d83e05f9a6e130946cbcd39ace21a9148b4` |
| `docs/drafts/transport_r3_restore3_20261223/logs/lost_catch.txt` | 10 | `9d2c806b3c225f3e9b0941b6d949e1469d04c283b90d1f7a35094f0dd1abb62c` |
| `docs/drafts/transport_r3_restore3_20261223/logs/cases.txt` | 37 | `9559bc5fc07432e78539e47dcddd47364f319a201e4a9962192b7795f9a73887` |
| `docs/drafts/transport_r3_restore3_20261223/logs/direct.txt` | 155 | `f03a7f56f9c944c4f747cfed6ae6a4d6fe74470adf048a7e85277e939ee0a590` |
| `docs/drafts/transport_r3_attack3_20261223/ATTACK_s684a.md` | 119 | `2772e01269e56f8ff7f74b64fd5d17d787ba94b38837b4e143f4e4b16981b8eb` |
| `docs/drafts/transport_r3_reread_20261223/REREAD_s699a.md` | 112 | `581ab75672b4d55cb1953a75487594e0313482470da55266825c8cebb30d72f2` |
| `docs/drafts/transport_r3_attack2_20261223/ATTACK_s665a.md` | 116 | `2619079af3e63c7a2d6626c009b5e80ef880a265b14762128a42ac3570d68a18` |
| `docs/drafts/transport_r3_attack_20261223/ATTACK_s645a.md` | 141 | `8af347b3624a129c701affecbd876bbfde07f8bf84bf1b4b03bbf4d58212cb89` |

**`package_tests_r3_restored3.diff` is all test changes against R2. `RESTORATION.diff`, then `RESTORATION2.diff`, then `RESTORATION3.diff` are the parts added after the three attacks.**
`package_tests_r3_restored.diff` and `package_tests_r3_restored2.diff` are the states between them. `package_test_fixes_r3.diff` is the delta
as attacked, before the restoration, and `partf_only.diff` is part (f) alone. The attack's scripts and logs are beside it, in `repro/` and `logs/`; s653a's runs are in
`check_s653a/`; s655a's are in `transport_r3_restore_20261223/run_logs/`; s673a's are in `transport_r3_restore2_20261223/logs/`; s695a's are in `transport_r3_restore3_20261223/logs/`. **The older records are kept as written and are out of date in places:** the two READY files,
`LIMITS_TEXT_for_R3.md`, the attack report, s653a's note, s655a's note and READY, and s673a's READY and kill list. The two notes say where for the state before the second restoration. Where any of them differs from this request, this request is right.

## What was done for each of your nine R2 positions

| R2 | Your position | What was done |
|---|---|---|
| Q1 listed paths | NO OBJECTION | Nothing to do |
| Q2 B1 and Disallow | SUGGESTION | **Text taken**, under B1 below |
| Q3 property test | SUGGESTION | **Text taken**, under B2 below. **Declined:** drawing longer paths and adjacent escapes in the permanent test; it was outside the ruled work, and `tests_s587a.py` covers those shapes |
| Q4 error chains | OBJECTION, THEORETICAL | **Deferred** (10:18 AM). It needs a module change |
| Q5 runner | OBJECTION, LIVE | **Fixed**, in three parts, next section |
| Q6 expected failures | OBJECTION, LIVE | **Fixed**, next section. **Text taken** for "every page", under F2 below |
| Q7 row 55 | SUGGESTION | **Fixed:** `////a` is in the list (Main:3277) and the reason says "on Python 3.10.12" (M:265). **Declined:** a guard against an empty reason or a second declared row; either takes a visible edit to the runner, and `tests_s597a.py` checks both |
| Q8 refused paths | NO OBJECTION | Nothing to do |
| Q9 wording | SUGGESTION | **Text taken**, stated below. **Declined for now:** the module line itself (10:56 AM, b) |
| Additional finding, missing texts | | **Fixed:** both are in the governing list above |

## The delta

**Q5, part 1: a failure is confirmed before it is a kill** (M:1368, used at M:1470). The clean source must pass and the mutant must fail again at the same
test, with the same options. Anything else is a PROBLEM that prints both results. Test by table: A565:695.

**Q5, part 2: the tight tests read the order of events, not a clock.** Your 650 ms pause repeats on every mutant run, so part 1 alone still printed
`killed`. The one-second checks became "the sender returned while the resolver was still held" (Main:3142, A553:659). The lookups meant to succeed or fail
at once have a 30 s deadline (Main:3180, Main:3202, A553:748). The lookup count waits for the note (Main:3250, A553:716). The drip and handshake checks ask
whether the server was still busy (A553:789, A553:809), and that the transport did not wait again after its stop (A553:791, A553:813) nor
anywhere else it should not (A553:661, A553:750, A553:765, A553:792, A553:814; Q6). Tests with planted pauses: A565:759, A565:772. Main's lookup test also checks the time limits set on the
socket itself (Main:3187; Q6). New row 67 removes only the bound of the wait (M:1016); new rows 68 to 75 are the lost faults (M:1022 to M:1080).

**Q5, part 3: which tests ran.** M:43 pins the name of every test for each suite. The runner notes each test as it starts and compares (M:1123, M:1182,
M:1305). One missing, extra or renamed is `NAME_MISMATCH`, never `PASS`,
within the limits on names below. Tests: A565:787, A565:821.

**Q6: both F2 tests prove they got there** (A565:131, A565:193, A565:302, A565:309). They watch the entry to `_connect_with_timeout`, before any socket is
made. `setUp` first runs a 30 s control that must reach that step, then proves that the wait was entered once at 1e10. The three-attempt assertion is kept.
A565:403 runs the pair on five module copies, with sockets allowed and refused. Where 1e10 s does not overflow, the pair now fails and is not skipped.

**One more test:** the timeout handed to the wait is never above the deadline (A565:225). It uses no clock.

## What was run

Python 3.10.12, on the Kamrui, one test process at a time under a 4 GB cap, all on the final files, all by s695a. Logs: `transport_r3_restore3_20261223/logs/`.

| Command | Result |
|---|---|
| Main; s536a; s545a, each alone | rc 0: 65, 26 and 41 run |
| s553a alone, unchanged transport | rc 0, 47 run, 5 expected failures |
| s565a alone | rc 0, 22 run, 1 expected failure |
| `tests_s579a.py` (round-5 form); `tests_s587a.py`; `tests_s597a.py` | rc 0: 25 run; 16 run; 5 run with 2 expected failures |
| **The whole runner, once** | rc 0, control green (65, 26, 41, 46), **75 rows: 74 killed, row 55 declared, 0 problems**, 550 s |

The 65 kills you read in R2 are still kills, and rows 1 to 73 print the same lines as before this restoration; rows 67 to 75 are new since R2. `tests_s579a.py` in its
round-4 form is a record and stays red (18 failures, 12 unexpected successes), as on the untouched package; it was not run again.

**Your examples, before and after.**

| Example | Before | Now | Run by |
|---|---|---|---|
| Q5: 650 ms pause on every mutant run, unchanged transport | killed, rc 0 | SURVIVED, rc 1 | s627a before; s630a and s639a now |
| Q5: `test_no_request_after_refused_location` swapped for an empty test of another name | GREEN at 26 | red, rc 1, both names printed | s639a |
| Q6: F2 removed, sockets refused | both tests green | both red | s630a before and now; s639a now |

For part 3, s639a also planted: a test removed, a test added, two swapped for empty ones, one moved to another class, the same swap in each of the other
three suites, and one name deleted from the list. All red. With the comparison switched off, or limited to missing or to extra names, A565:787 is red.

**Who checked whom.** s630a built everything except part 3. s639a, who wrote none of that, read it and ran it, and built part 3. s645a, who wrote none of
the delta, attacked all of it on `aafa0c0`: **BREAK 0, GAP 5, NIT 2.** It got the same 67 row lines. s653a repeated the five
gaps and NIT 1, ran them on R2's package too, and wrote them into this request. s655a then restored the two catches of GAP 1. s665a attacked that
restoration: **BREAK 0, GAP 1, NIT 1;** the two hold, and a third fault was lost. s673a restored it and the others named in Q6. s684a attacked that second
restoration and the kill list: **BREAK 0, GAP 1, NIT 4;** all 87 listed faults were killed, and the list missed one, the socket time limit. s695a restored that one: one assertion in main's lookup test and
two rows in the runner. **Those three restorations are the only code changes after the first attack.** s699a, who wrote none of it, read the third one: it holds, and one more lost fault was found, which is stated as a limit and not fixed (advisor ruling, 2026-12-23, about 4:07 PM).
Where each one is:

| Attack | What | Where it is stated | In R2's package too? |
|---|---|---|---|
| GAP 1 | Two late-return faults passed | **Restored:** Q6 | No: R2's runner killed both |
| s665a GAP 1 | A wait before the TLS handshake passed | **Restored:** Q6 | No: R2's runner killed it |
| s665a NIT 1 | The check passes if it recognises no TLS call | Limits, the check on waits | Does not apply |
| s684a GAP 1 | A socket time limit 2 s too long passed | **Restored:** Q6 | No: R2's runner killed it |
| s684a NIT 1 | Four older faults were not on the kill list; all killed | `KILL_LIST.md`, part 2 | Does not apply |
| s684a NIT 2, 3 | Two limits were worded too narrowly or too strongly | Reworded: Limits, the check on waits | Does not apply |
| s699a | A longer limit given by `socket.setdefaulttimeout` passed | Limits, overruns | No: R2's runner killed it |
| GAP 2 | Same class name from another file | Limits, names | Yes, measured |
| GAP 3 | A test can start without its body running | Limits, names | Yes, measured |
| GAP 4 | A repeated pause still gives a kill | Limits, delays | Yes, measured |
| GAP 5 | The expected-failure F2 test alone can stay green with F2 gone | Limits, F2 pair; Q4 | Yes; there the pin test missed two of the three cases as well |
| NIT 1 | A kill credited to a test that is not on the list | Limits, names | Yes, measured |
| NIT 2 | s639a's READY is out of date | The notes named above | Does not apply |

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. Confirmed kills (your R2 Q5).** Can a row still print `killed` on an unchanged transport, outside the limits stated below?

**Q2. The rewritten checks (your R2 Q5).** Two earlier drafts of this question were wrong: one said that only one lost fault was known, the next that only three constructed forms of a late stop were
still lost. A third attack then found a lost fault that is no late stop at all: a socket time limit 2 s too long. It is killed again (Q6). `KILL_LIST.md` lists every fault we know of that
your R2 runner killed, and what kills it now. Known to be still lost: an extra wait made in one of three ways that the check cannot see. We tried each at four places, 12 cases, and all 12 pass this runner. One more is known since that list was written, and is not on it: a 4 s limit given by `socket.setdefaulttimeout`. That makes 13 cases known to be lost. They are
named in the limits, with the reason. We do not claim that the list is complete. Does any rewritten check miss a further fault that its R2 form caught and that no other runner suite catches?

**Q3. Which tests ran (your R2 Q5).** Can the clean control be green when a pinned test did not run, or when an unpinned one did, outside the limits stated below?

**Q4. The F2 pair (your R2 Q6).** The expected-failure test alone can be green with F2 gone (in the limits). Can both tests be green with F2 gone, or either be
red with F2 present, sockets allowed or refused?

**Q5. The text.** Are the limits below, and the statement on the module's sentence, accurate?

**Q6. The catches lost and restored.** Each fault below was added to the transport as a row and run through the runners. In all but the last two the transport gives the right answer
but waits 2 s where it should not. In the last two the socket's own time limit is wrong, so a server that never answers the TLS handshake is given up after about 4 s and not 2 s.

| Fault | R2 runner | Delta as attacked | This runner |
|---|---|---|---|
| After a TLS handshake timeout | killed, by A553's handshake test (R2 A553:695, `el < 2.8`) | SURVIVED | **killed,** by the same test (A553:813); row 68 |
| After the body deadline | killed, by A553's slow-drip test (R2 A553:683, `el < 2.2`) | SURVIVED | **killed,** by the same test (A553:791); row 69 |
| Between the TCP connect and the TLS handshake | killed, by main's lookup test | SURVIVED | **killed,** by A553's lookup test (A553:750); row 70 |
| After a cut-off lookup | killed, by main's lookup test | SURVIVED; s565a red | **killed,** by A553's lookup test (A553:661); row 71 |
| The lookup wait itself 2 s too long | killed, by main's lookup test | SURVIVED; s565a red | **killed,** by A553's lookup test (A553:661); row 72 |
| A failed lookup, handed over late by its thread | red, but as `TEST_ERROR` in main's lookup test, so a PROBLEM and not a kill | SURVIVED | **killed,** by A553's lookup test (A553:765); row 73 |
| The socket's time limit 2 s too long, set before the connect | killed, by A553's handshake test | SURVIVED | **killed,** by main's lookup test (Main:3187); row 74 |
| The same limit raised by 2 s just before the handshake | killed, by A553's handshake test | SURVIVED | **killed,** by main's lookup test (Main:3187); row 75 |

- **What was lost, and why.** The clock limits in those tests (and the 1 s deadlines in main's and A553's lookup tests) were removed because a slow machine could turn them into a false kill, your own R2 Q5. The order checks
  that replaced them accept a return about 3.5 s late (body), 4 s late (handshake) or 4.5 s late (lookup).
- **How they are caught now.** The clock limits are not back. During the call, a Python profile hook notes each call that can wait (sleep, lock acquire,
  select, poll, receive and the like), if it is made in the calling thread and under the transport's own code (`_WaitsAfterStop`, A553:248). The stop is the first
  TLS handshake or read that raised, or the last one if none raised. After it the list must be empty. The hook reads no time, so a slow machine changes when the calls
  happen, not which ones are made.
- **The whole call is judged too** (`unplanned()`, A553:319). Two kinds of wait are planned: the TLS object's own calls, and one wait for the lookup that asks for no more
  than the deadline. The hook reads the time asked for, not the time taken. Any other wait, anywhere in the call or in the lookup's thread, is red. So is a loop that reads the
  clock over 10,000 times. A wait made by the test file's own stubs is not counted.
- **The socket's time limit** (last two rows). A wait inside the TLS handshake call is a planned one, so the check on waits does not judge its length, and A553's handshake test has no upper time
  limit any more. R2 caught this because its test server let go after 3 s. Main's lookup test already noted every time limit set on its fake socket and never looked at them. It now requires that 2 s is among the limits set and that nothing longer, and no `None`, is. If the line that sets the limit before the connect is removed altogether, this test stays green, because the read limit set later is also 2 s; A553's handshake test kills that one. It compares numbers and reads no clock. With no limit at all the runner is red too (`lost_catch.txt`, `cases.txt`).
- **How we looked for more** (s673a, before the third restoration). A 2 s sleep was put before each of the 245 statements of the sender part of the module (lines 408 to 815), one at a time. For each one that
  A553's three wait tests let through, the four runner suites were run, and R2's where they let it through as well. One more loss was found, the failed lookup in the table; the final
  check catches it. No other place was red in R2 and green now (first pass `sweep_stage1.txt`, `sweep_stage2.txt`; final files `sweep1_final.txt`, `sweep2_final.txt`). This covers sleeps in that part of the module, not every possible fault; it could not find the time-limit fault, which is not a sleep.
- **Each of the first two faults is caught by its own test only.** With the handshake fault the drip test is green, and the other way round (`checks.txt`, part 1).
- **Other forms of the same lateness.** Red at both places when the 2 s are spent in an event wait, a select, a thread join, a lock or a child process. Red as well when they
  are spent in a loop that reads the clock, which the first form of the check missed (`checks.txt`, part 2).
- **No false kill found** (s673a's runs; the check on waits has not changed since). On the unchanged transport, 14 runs with planted pauses were all green: 2.5 s before the sender, in the certificate and connect stubs, just after
  the sender and in the helper's cleanup; 1.7 s in the lookup and in the server; 0.2 ms at every C call (`checks.txt`, part 3). The attack's three false-kill scripts, planted
  pauses and real load, gave the same lines as before both restorations, the kills stated in the limits included (`delay.txt`, `delay2.txt`, `contention.txt`).

Can this check be red on an unchanged transport, outside the stated limits? Is a late return it misses, other than those in the limits, a realistic change?

## The module's sentence that is too wide

`utils/scraper_fetch_transport.py:69-74` says in effect that no outside text ever reaches an error. **That is too wide.** It holds for errors the
transport itself makes, in a clean calling context. A sleep callback that raises its own chained transport error passes through with its context (your R2
Q4), and a fetch called inside a caller's own active exception carries that outer context. The module is left alone in this change. The sentence is corrected
the next time the module is opened; a line saying so is added to the transport's to-do row (C25) at landing.

## Stated limits (added to those in the R2 request, which stand)

- **B1, lost Disallow lines.** Two more ways, with no Allow line needed. For the listed page `/p`, after `User-agent: *`: (1) an empty line and then
  `Disallow: /p`: the empty line ends the group, the rule belongs to nobody, and the page is fetched; (2) an empty `Disallow:` and then `Disallow: /p`: the
  empty rule allows everything and is met first, and the page is fetched. Also, `Allow: /?` opens the site only for the group that applies to us, and only
  for paths that no earlier rule matches: with `Disallow: /p` placed first, `/p` stays blocked.
- **B2, the property test.** It draws no path longer than 58 characters. A rule applied only up to 58 characters passes it; `/`, then 56 `a`, then `%41`
  shows the difference. The submitted rule has no length limit and refuses that path.
- **F2.** "Every page" means every page whose lookup has not already answered when the wait begins. If the answer is there, Python skips the timed wait and
  the page gets through.
- **The runner, delays.** A slowdown that hits both mutant runs of a test that still depends on a clock, and misses the clean run between them, can still
  give a kill. The order checks have a margin: about 4.5 s for the lookup, 3.5 s for the drip, 4 s for the handshake. A longer pause exactly there, on
  every mutant run, would still print `killed`.
- **The runner, delays: measured.** On an unchanged transport, a 0.55 s pause on every mutant run still prints `killed`, rc 0, in two s553a tests whose
  deadline is 0.5 s: the handshake test (A553:808), when the lookup thread starts late, and the cut-off lookup test (A553:655), when the certificate store is
  slow to load. Both are places named in the next point. A repeated pause of that size there is therefore not told apart from a fault. The name and docstring of
  A565:772 ("never a kill", "all spots in one run") are too wide: it plants five pauses and not these two. R2's runner printed `killed` for both pauses
  too, each time by the cut-off lookup test.
- **Covered by the confirmation rule only** (they still have time limits): the thread tests at Main:501 and Main:521-530, A536:287-294 and s545a:635-641; the
  server joins; A553's handshake test when the lookup pauses over 0.5 s; the cut-off lookups, if a pause as long as their 0.25 to 0.5 s deadline comes before the lookup.
- **The runner, overruns.** A lookup wait 2 s too long, and a cut-off lookup reported 2 s late, are killed by the runner again (Q6). A handshake
  *limit* 2 s too long is green in A553 now, where the R2 form was red, wherever the wrong number is set. For a limit given to the connection object or set with `settimeout`, the main suite is what kills it: its sender test checks the number given to the connection object, and its
  lookup test the numbers set on the socket (Main:3187). The second check works on a fake socket, so it sees limits set with `settimeout`; A longer limit reached in another way can pass: with that line replaced by a default limit of 4 s (`socket.setdefaulttimeout`), your R2 runner killed the fault, by A553's handshake test, and this one lets it through (`REREAD_s699a.md`, `logs/probe_new_mine.txt`). It is a stated limit.
- **The check on waits (Q6).** It sees calls made from Python code, by name, in the calling thread and the lookup's. **An extra wait made in one of three ways gets past it, and past the
  runner; R2's clock limits caught it.** The reason is the kind of wait and not the place, so expect the same anywhere in the call. Tried with 2 s at four places: between the TCP connect and the TLS handshake, after a cut-off lookup, after the handshake stop, after the body stop. All 12 cases were
  killed by R2's runner and pass this one (`cases.txt`, `extra2.txt`; `KILL_LIST.md`, part 4):
  - a `with lock:` on a lock that is held and was not taken with `acquire()`: Python reports no call for taking it. It does report the release (`__exit__`), and that name is not on the check's list;
  - a loop that reads no clock: it makes no call;
  - a C function that is not on the check's list, tried with `os.system('sleep 2')`: a name can be added, but the list is never complete.

  We know of no simple check for the loop without a clock limit, which is what your R2 Q5 objected to. For the lock there is one: a trial on a copy that also notes a lock's `__exit__` called from the transport's own code was red on all four lock cases and green on the unchanged transport (one run; `REREAD_s699a.md`). It is not in this package: the third restoration is the last, and the trial was not tested for false kills. `KILL_LIST.md`, part 4, still has the older wording. Counting executed lines might catch the loop; it was not tried.
  The part that looks only after the stop (`late()`) has nothing to judge if no TLS call is recognised or the deadline runs out before the handshake;
  the part that judges the whole call still works then. If the last TLS call did not raise, a further TLS read counts as the stop itself. A finaliser that Python happens to run under the
  transport's code, and that takes a lock, would be noted; this was not seen in any run.
- **The runner, names.** It checks the names of tests that started, not that their bodies ran, and not which file they came from. All of these keep the control
  green at rc 0 (all measured on this package, the last three on R2's too):
  - a test emptied under its own name;
  - two tests of one class that trade names; both still run;
  - the same method defined a second time, empty, further down the class; the diff then only adds lines;
  - a `run` method on the class that starts and stops each test and runs nothing. **One line at the end of a file does this for all 26 tests of s536a**;
  - a class of the same name, with empty tests, imported from another file: the name kept is only `Class.test` (M:1153).

  So a green control shows that tests of these names started. That the bodies are intact has to be seen in the diff.
- **The runner, a test not on the list.** Names are compared only when a run would otherwise pass (M:1305 comes after the failure exit at M:1303). A test that
  exists only in mutant runs and fails there is credited with a kill, rc 0 (measured). R2's runner did the same.
- **The F2 pair.** The expected-failure test (A565:302) alone stays green with F2 gone in three measured cases: 1e10 refused at the settings, and the wait capped
  with another fault planted after it (two forms). In the first, the test calls the sender directly, past the settings; in the other
  two, an expected failure accepts any failed assertion. The pin test (A565:309) was red in all three, and at least one of the pair was red in all nine cases
  tried with F2 gone. The two have to be read together.
- **s565a, one tight deadline.** A565:281 uses a 0.02 s deadline. If setting up a request takes longer than that, no lookup starts and the test is red on an
  unchanged transport. Seen under load, and every time with a planted 0.03 s pause. The test is the same in R2. It is outside the runner, so it cannot make a kill.
  One of s653a's runs shows it red under both faults of Q6 (`check_s653a/late_return.txt`). We put that down to this deadline, not to the faults: the message was
  not kept, but it was red in none of 144 further runs under those faults (`hang.txt`, `hang2.txt`).
- **The runner, left out.** `test_GAP3_` in A553 is outside the runner. R2's B5 shortcut stands:
  asked to run a test-file change on a suite other than main, the runner prints `PASS` without running it; its own loop never asks.
- **Later Pythons** were imitated for row 55, not run.

## Not asked

The owner's rulings; Q4; the module; anything you had no objection to in R1 or R2. If a LIVE objection is left after this round, both positions go to the
owner. Your review is independent and not binding; the owner decides.
