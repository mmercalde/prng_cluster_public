# ATTACK l103a: item 6 (M1), delta attack on fix round 1 (package l100a)

## Prior record

Base `ebb6f68` (checked first). `sha256sum -c --quiet SHA256SUMS_lead`: no error. No memory stop.

**Searches.** `grep -rlE Q` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/drafts/m1_item6_land_20261224`:
- `STAGE_AT_WORK|_own_part|stage_code`, `STAGE_REPORT_MISMATCH|CANDIDATE_NOT_RELEASED`, `BACKLOG_CLOSED|classify_first_seal`: no hit.
- `lock order|LOCK_NB|deadlock`: 7 files; `second link|hard link|two names`: 8 or more (I listed the first 8). I did not open them.
- `BACKLOG_CLOSED|classify_first_seal` over all of `docs`, `scripts`, `utils`, `agents`: `scripts/outcome_known_backfill.py` and one attack report of item 19.

Read whole: the delta, `scripts/stage_release.py` as patched (but for lines 1-77), READY l100a, `ATTACK_l094a.md` and its probes. Read in part: rows B139, B201, B206, B222, B226.

| Item | Label |
|---|---|
| G1, G2, G4, G6 | NEW |
| G3, faults no test catches | NEW (the attack before had other faults) |
| G5, the lost stage report | ALREADY RECORDED (`ATTACK_l094a.md` G5, READY); NEW: the way out by hand |
| N1 to N3 | NEW |
| Changes a ruling | none |

**Not searched:** `logs/`, REV9 (not in the repository), other machines, archives, the private repository. The packages of items 8 A, 18, 20 part b, 24 and `s801a` were not among my inputs.

## Result

**BREAK 0, GAP 6, NIT 3. The old break is closed.** Three READY sentences are not true as worded (G1, G2, G5) and should be corrected before the text goes to Beta. I found no wrong or unsafe act in the code.

### GAP

- **G1. "Wait" can hide real damage.** Status stops at a left-over second name before it reads the pointers (`scripts/stage_release.py:574`). If a kill left one and the released pointer, the candidate pointer or the released version file is damaged too, status says `NOT READY: STAGE_AT_WORK`, exit 3, while `--release` says `REFUSED`, exit 2. With a damaged released pointer or version file neither command gets as far as clearing up, so status says "wait" for good. READY says it lasts "until the next stage or release has cleared up", and tells item 16 that exit 3 is "not a fault". A caller that asks status only would wait for ever.
- **G2. Limit 15 is not true for a version that a pointer names.** A `.part` name of our form on the released version is not removed. Release and stage answer `STREAM_ISOLATION`, and status says "wait", until a person deletes it. No kill made this state in my runs; it takes a person or a copying program.
- **G3. 12 of my 25 planted faults are caught by no test** (table under point 14). The heaviest: M16, the release tidies up before it reads the config again; M22, a stage's word with a name behind it would pass into the run report; M13, a changed reservation is not noticed under the lock.
- **G4. A look can still be refused when the stream is only busy.** If a whole release **and** the next whole stage fall between two reads of one look, status and `--release` answer `REFUSED`, exit 2 (`REAL_LINEAGE_UNPROVEN` or `REAL_STATUS_INVALID`). It happened once in 8,640 looks at a stream that staged without pause. The code before this round does the same. READY does not state it. A look lasts milliseconds, and real stages lie hours apart.
- **G5. READY says a candidate whose stage report is lost "can never leave". It can, by one step by hand.** See point 6.
- **G6. The place kept for item 18 fits its answer, not its lock.** See point 10.

### NIT

- **N1.** `_stage_at_work` takes the lock for an instant. By reading: two releases that look at the same left-over at once can see each other and one says "wait"; the scraper's image look can answer `CANNOT_TELL` in that instant. Both pass by themselves.
- **N2.** READY says that a config gone under the lock leaves the left-over untouched. That holds for the stage lock. If the config goes only while the release waits for the grade lock, the left-over is already gone.
- **N3.** `stage_code` is missing when the stage says `STAGED` and the scraper then does not find the candidate, or when the stage raises. The report then says `REFUSED` without a word.

## The points, one by one

**1. The findings of l094a**

| Finding | Now | By |
|---|---|---|
| B1 kill between link and unlink | **fixed** | `out/p1_kill.txt`: 950 kills, this point leaves nothing shut |
| G1 look during a stage refused | **fixed** for one stage; a rest is G4 | `out/p10_window.txt`, `out/q2b_moments.txt` |
| G2 damaged `released` line | not fixed, now stated truly | `out/p4_bounds_approval.txt` |
| G3 config taken away while waiting | **fixed** | the same; `out/q3_config.txt` |
| G4 missing day, future day | not fixed, stated | `out/p4_bounds_approval.txt`; it is the reason for the 27 "stuck" results left in `p1_kill` |
| G5 lost stage report | not fixed; stated too strongly (G5 here) | `out/p7_races.txt`, `out/q5_lost_report.txt` |
| G6 who wrote the approval | not fixed, stated | `out/p4_bounds_approval.txt` |
| G7 13 uncaught faults | tests added; I did not plant those 13 again | the new tests pass; 32 new checks fail on the old code |
| G8 reason for a refused stage lost | **fixed**, but for N3 | `out/q4_scraper.txt` |
| N1 "off" differs in more cases | stated truly | `out/p5_off.txt` |
| N2 delay file read late; N3 config a link or writable; N4 image mark; N5 changed version file | not fixed, stated | N3 `p4`, N4 and N5 `p7`; N2 by reading |

**2. The break again.** Nothing stayed shut, no draw was lost or released twice, no file of a person was touched.
- 1,588 double kills: a kill at every durable step of six kinds of stage and release, then one at every step of the next command (`out/q1_second_kill.txt`). Bad: 0. Seven look-alike files stood in every run (another version's name, no number, no dot, another folder, a pair of links): all unchanged.
- Through the scraper command: 125 kills over its 60 durable steps, and 180 runs with a second kill. Each ended staged and released, with every draw once.
- Another name, a third name, another folder, a link on another file: refused, nothing removed (the package's own tests, which I ran).
- 360 races of the attack before: 0 bad.

**3. The word "wait".**
- 8,640 looks beside a process that staged and released without pause: one "wait", one false refusal (G4), the rest right. Looks by status, `--release`, the scraper's reader and its image look.
- Held at each of 7 durable steps of a live stage, status and release say "wait" at exactly one, and never refuse. Before this round they refused there.
- Said when something is really wrong: yes, G1 and G2.
- After a kill, status says it without end. The next `--release` or stage ends it, also a release that has nothing to release. If only status is asked, nobody ends it.
- WATCHER's loop on this base calls neither command, so its way of asking could not be run.

**4. The config under the lock.** 6,680 runs: gone, damaged, one letter changed, or one space added, at the first pass over each line of the program that five kinds of stage and release run. No run went through with a config gone or damaged before the last re-read, and none that ended in a refusal had written anything after the change. After the last re-read the run finishes on the old config, as limit 13 says.

**5. The scraper's run report.** 200 runs, 20 kinds of trouble. No version name, digest, draw or path was printed, stood in a run report or lay outside the root. Inside the root the staged name and digest stand in the version file and `daily3_candidate.json` only. I searched whole digests, their first 12 digits and upper case. A made-up stage that answers with a name or digest gets no word written.

**6. The lost stage report.** Run with the scraper command (`out/q5_lost_report.txt`):

| Step | Who refuses today |
|---|---|
| `--release` | the program: `STAGE_REPORT_MISMATCH` |
| the next scraper run | the program: `CANDIDATE_NOT_RELEASED`, before any request |
| put back the same bytes from a copy | nobody; the release then goes. The run made no second copy under the root |
| move `daily3_candidate.json` away by hand, with no stage or release running | no program does it, none refuses it |
| the next scraper run | goes: takes the **same** version file over and writes a new report |
| the old approval, if it is the first release | the program: `RELEASE_NOT_AUTHORISED`; a new approval file is needed |
| the release | goes |

By reading, grades already made stay good, since version id and digest are the same. The probe's pages still showed the draws. If the sources no longer show them, or more draws have come, another version is staged and needs its own grades.

**Sentence for READY:** "If the stage report is lost or changed, no program lets the candidate go; a person must put the same bytes back, or move `daily3_candidate.json` away while nothing runs, after which the next scraper run stages the draws again with a new report, and a first release needs a new approval file."

**7. The two questions for Beta.** Both are stated truly. The line counts:
- A future day: about 2 lines for the test itself. `_append_bounds` is not given `known_utc`, so its three calls (`:907`, `:961`, `successor`) change too: about 5 in all.
- A missing day: about 10 is fair. The list exists (`never_drawn`, `utils/scraper_evidence.py:284`).
- The approval: about 5, and about 10 with git, are fair.

Further questions the request must ask: (a) may status say "wait" without looking at the pointers (G1)? (b) is a step by hand enough for a lost report (G5)? (c) where does item 18's lock go (G6)?

**8. For the next package (a finding, not a fault).** Yes: the repair step takes only lines without a `kind` whose phase is `releasing` or `released` (`:1127-1128`), and so do `standing` and the test for the first release (`:1193`). A root's own lines are therefore never copied, and the repair never writes a root's `completed` line; the next package must do that itself. For the repair the order does not matter. For the record it does: the root's `intent` should stand before the ordinary `releasing` line. Otherwise a kill between the two leaves a `releasing` line that the repair turns into an ordinary `released`, with nothing that says it was a root. `utils/dataset_release.py` grants nothing for a root on `main`, so that version still needs the ordinary pair of lines.

**9 and 12. Practice and off.**
- Practice: 260 runs with crashes, the same output and the same bytes on all three trees.
- Off: 76 command calls, 46 differ in text only, with the same exit code; this matches READY. That probe compares file names, so I added one with a fixed clock: 94 cases, among them 6 scraper calls, with every byte compared. Files and exit codes are equal in all; 56 differ in text (new options, `--o`, help and usage text). The package before this round gives the same 94 answers.
- The three behaviours READY names as changed while off were read, not run again.

**10. The two places kept open.**
- **Item 24, `:1044`:** the line `if missing:`. There must stand the decision whether a missing grade still waits or may pass. It runs under the stage lock and the grade lock, so the grades cannot change meanwhile. The place fits. It is skipped for `--backlog`, as it should be.
- **Item 18, `:1206`:** there must stand one call that reads the ledger and raises `BACKLOG_CLOSED`. It is reached by the first release and by later ones, before any write. **The lock does not fit.** At this line only the stage lock is held. The answer must still hold when the `releasing` line is on disk, so the ledger lock must be kept until then. Kept from here, it would be held while the release waits for the grade lock (`:1282`). The grader takes them the other way round: grade lock (`pool_contract.py:1804`), then ledger lock (`:1904`). Each could wait for the other for ever. Let go early, a first seal could land in between. After `:1284`, with the grade lock held, the order is the grader's. The ledger's path is not in `stream_paths` either.

**11. Neighbours, by reading.** I had only item 17's package, which applies first without a clash.

| Item | Where it would meet this package |
|---|---|
| 17 (`s801a`) | not seen. The version I have changes `agents/watcher_loop.py`, `utils/dataset_release.py` and three test files; the one shared file is `tests/test_dataset_release.py` |
| 18 | `authorise`, `:1206`, and after point 10 also `do_release` near `:1282` |
| 24 | `_release_checks`, `:1026-1049`: this package changed the lines around `missing` |
| 8 A, 20 part b | not judged |

**13. Withdrawn test.** No line of the package or of READY holds any of the four phrases.

**14. Planted faults: 13 of 25 caught** (`out/q14_faults.txt`; M14 is caught by the scraper's tests, see its second line).

| Fault | Caught by |
|---|---|
| M1 three names pass; M3 the name alone is enough; M19 no version-name rule | `any_other_second_name_is_refused` |
| M7 the version file is removed, not the left-over; M10 status refuses; M11 release always says wait | `a_kill_between_the_two_names_shuts_nothing` |
| M9 the probe keeps the lock | a test never ends |
| M14 the stage reads another repository's config | scraper: `test_the_real_stage_from_end_to_end` |
| M15 stage tidies up before the config | `nothing_is_taken_away_when_the_config_is_gone` |
| M18 root not verified | `test_binding_admission` |
| M20 a binding from Python needs the file | `a_binding_handed_in_by_python_has_no_file` |
| M23 word equal to the status; M25 word kept only after a good stage | the two run-report tests |
| M2 name without its first dot; M5 name matched at the start only | not caught |
| M4 a name that vanishes during the look | not caught |
| M6 only the first of two left-overs removed | not caught; kills alone left one at a time |
| M8 no lock file counts as "at work" | not caught; a real left-over always has a lock file |
| M12 any held lock makes the release say "wait" | not caught |
| M13 config compared by its own digest only | not caught |
| M16 release tidies up before the config | not caught |
| M17 config read at the grades after the checks | not caught; nothing is written in between |
| M21 word up to 400 letters; M22 matched at the start only; M24 other text types | not caught |

The 8 faults of the scraper's own list around the image look: 8 of 8 caught.

**15. READY's sentences.** Not true as worded: status "until the next stage or release has cleared up" and "not a fault" (G1), limit 15 (G2), "can never leave" (G5), and the left-over sentence of point 3 in one case (N2). The 16 line references I looked up are right. Its test counts were met.

What is left, on this base:
- `scripts/stage_release.py:574`: G1, G2. `:1146-1153`: G4. `:1206`: G6.
- `scripts/stage_release.py:549` with `daily3_scraper.py`: G5.
- `daily3_scraper.py:688`: N3.
- READY's list "Still missing" stands.

**16. The smallest part** (this round's hunks; the rest was judged by l094a, and I found nothing against that table)

| Hunk | Needed | Why |
|---|---|---|
| `_own_part`, `parts` in `_check_stream_files`, `_real_paths` | yes | tells our left-over from any other second name |
| `_settle_real_paths` and its two calls | yes | without it a kill shuts the stream |
| Status answers "wait" | yes | a healthy stage must not look like a fault; its reach is G1 |
| `_stage_at_work` in `admit` | yes | else a look during a stage is refused or goes on to a refusal |
| `_same_config`, stage lock | yes | the switch must work while a run waits |
| `_same_config`, grade lock | yes for a graded release | that wait has no end either; the brief of that round named the stage lock only |
| `config_was_read` | yes | a binding from Python has no file |
| `stage_code` | no for the release itself | without it nobody can read why a stage was refused |
| Tests | yes | |

## Runs

One test file at a time. My own probes split their work over forked workers inside one foreground command. **Highest memory of a test file:** 205 MB; I did not measure the probes' sum.

| File | Result |
|---|---|
| `test_stage_release_u3.py`, `test_scraper_u4.py` | 176, 161 pass; on the code before this round 30 and 3 failures, 2 of the 3 being parts of one test |
| `test_owner_notice.py`, `_b209`, `_attack_s572a`, `_attack_s581a` | 23; 12; 17 pass, 1 skipped, 1 expected failure; 19 pass, 2 expected failures |
| `test_dataset_release.py`, `test_release_status.py`, `test_b140_loop_staged_name.py`, `test_dataset_histories.py` | 46, 13, 34, 60 pass |
| `test_stage_release_k3.py` | 13 of 13, its control fails (READY: needs git history) |
| `test_seal_damaged_b133.py` | 54 of 56; SD13 and SD15 need git history |
| `test_practice_streams.py` | 31 of 33 on both trees; the two need git history |

- **Not run:** the other 165 faults of the scraper's list, the K3 and B133 faults, `test_attack_s4*`, `s5*`, `test_lost_receipt_b193`, `test_b179…`, `test_walk_forward_gate_core.py`, `test_discovery_boundary.py`, `test_grading_link.py`, `test_ll6_inference_bundle.py`.
- **Fixed paths:** no file I ran holds `/home/michael/distributed_prng_analysis`. Pointer, ledger and seal names sit under temporary folders: `tmp_path` in U3 (class `World`); `test_scraper_u4.py:191`; `test_owner_notice.py:406`; `_b209:231`; `_s572a:93`; `_s581a:45`; `test_dataset_release.py:105`; `test_b140_loop_staged_name.py:68`; `test_dataset_histories.py:6`; `test_seal_damaged_b133.py:104`; K3 through `K3_SELFTEST_DIR`; `test_practice_streams.py:58` (in the scratch tree's own `data/`). For `test_release_status.py` I rely on the line the attack before names (`:48`).
- **One failed try:** the first run of `q4_scraper.py` hung, because my made-up image mark never went away; I stopped it and corrected the probe.
- **Trees:** two `git archive` trees (without `docs/exchange`) in `/tmp/l103a_s`, item 17's package first; every package applied cleanly. The first tree later took the package before this round. Scratch files were in `/dev/shm/l103a`. Both folders are removed.
- Nothing here measures hit rate.
