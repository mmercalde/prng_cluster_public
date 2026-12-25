# ATTACK l127a: item 6 (M1), attack on fix round 2 (package l120a)

## Prior record

Base `35531b1` (checked first). `sha256sum -c --quiet SHA256SUMS_lead`: no error. No memory stop.

**Searches.** `grep -rlE Q` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`:
- `DRAW_NOT_ACCEPTED|SLOT_NOT_WRITTEN_DOWN|SCRAPER_CONFIG_INVALID|dataset_staging/approvals`: Beta's X-M1-ITEM6 R1 review only.
- `any_other_second_name|owner notice lock|notice lock`: three exchange files (X-M1-ITEM6 R1 request, B193 R1, B133 R2). I did not open them.

Read: the lead's points, Beta's review, `ATTACK_l103a.md` and its probes, the rulings excerpt, READY, all of `scripts/stage_release.py` that the package changes, and the test difference of this round for points 1 to 5. I did not read the older test hunks of the package line by line.

| Item | Label |
|---|---|
| Q1, Q2, finding 2 | ALREADY RECORDED: Beta X-M1-ITEM6 R1 |
| G1, G3, G4, G5, N1 to N4 | NEW |
| G2, the wait for the notice file | the wait is ALREADY RECORDED (Beta Q6, READY limit 9); that evidence can change during it is NEW |
| Changes a ruling | none |

**Not searched:** `logs/`, the full REV9 and REV10b, other machines, archives, the private repository.

## Result

**BREAK 0, GAP 5, NIT 4. Q1 and Q2 are closed. No good day was refused. Nothing unreleased got out. Land it.**
None of the gaps is a wrong or unsafe act in the code as it stands. G1 is the one I would settle first.

`S` is `scripts/stage_release.py` with the package; `U3` is `tests/test_stage_release_u3.py`.

### GAP

- **G1. A guard test lost its force in this round.** Two faults of l103a that were caught before are caught by nothing now: M1 (a file with three names counts as our left-over) and M3 (a look-alike name on another file counts as ours). With M1 the next release removes one of the three names. With M3 it **removes a person's file** (`out/g6_second_names.txt`). The code is right: it refuses both and touches nothing. The reason is that `U3:1247` puts every case on the *released* version. Since the status and the release now read on when nobody is at work, the pointer reader refuses there anyway. The cases need a version file that no pointer names.
- **G2. Evidence can still change during one more wait.** When a draw has a damaged seal, the release waits for the owner-notice file (`S:1383`) after its last re-read. I held that lock and took away the report, changed its decision, or removed the owner's config. All four releases went through. READY limit 9 names this wait and limit 13 speaks of "the few writes that follow", but nobody can read from them that the two meet. The wait for the grade lock itself is closed (point 6).
- **G3. The release refuses for settings that have nothing to do with the draw times.** A slip in a host name, a limit of 0, one wrong entry in `floor_log_changes_handled` or an unknown field gives `SCRAPER_CONFIG_INVALID` (`S:557`). READY says "the draw times cannot be read", and limit 18 speaks of changed times only. The file as it is on main, with open hosts and limits, passes. Once the file is right again, the same candidate is released.
- **G4. The owner's first yes gives him no hint when it fails.** Every mistake gives `RELEASE_NOT_AUTHORISED`: wrong sum, wrong folder, curly quote, accent, comma, missing words. READY does not say three things he needs: the folder `approvals/` does not exist after a stage and he must make it; the command also needs `--root` and `--stream-id`; `sha256` is the field in `daily3_candidate.json`, not the sum of that file.
- **G5. 8 of my 27 new faults are caught by no test** (point 11).

### NIT

- **N1.** READY says a field "of the wrong kind" is refused. `waiting` as one text that names the added draw passes, and so does a `request_time` of `NaN` or `Infinity`. The scraper writes neither.
- **N2.** The report's `mode`, `base_records` and `frontier` are not compared: a report marked `dry_run`, or made on another base, passes if its draws and holes fit. The run id and the sum are compared.
- **N3.** The status says "pending", exit 0, also when the release would refuse (report gone, settings damaged). It never says "ready", so no caller is told something false.
- **N4.** The comment at `S:1287` says item 18's question has "one place, one call". `authorise` now runs twice, first without the grade lock. READY says it rightly; the comment does not.

## The points

**1. The findings of l103a, all its probes run again**

| Finding | Now | By |
|---|---|---|
| G1 "wait" hides damage | **fixed**: `REFUSED`, exit 2 | `out/q2b_moments.txt` (c), `out/g4_status_kills.txt` |
| G2 left name on a pointed version | not cleaned, now `REFUSED` in the status and stated truly | `out/q2b_moments.txt` |
| G3 uncaught faults | M13, M16, M22 **fixed**; M2, M4, M5, M6, M8, M12, M21, M24 still uncaught; M1 and M3 newly uncaught (G1 here) | `out/q14_faults.txt`, `out/g5_faults.txt` |
| G4 look refused when two commands fall into it | not fixed, stated (limit 21); 0 in 2,160 looks beside a busy stream | `out/q2_looks.txt`, `out/q2b_moments.txt` (b) |
| G5 lost report | not fixed, stated truly now | `out/q5_lost_report.txt` |
| G6 item 18's lock | stated truly | reading |
| N1 look takes the lock an instant | unchanged: 32 of 432 image looks said `CANNOT_TELL` | `out/q2_looks.txt` |
| N2 left-over gone before a refusal at the grade lock | unchanged | reading |
| N3 no word in the run report in two cases | unchanged, not in READY | reading; `out/q4_scraper.txt` |

**2. Q1, at the stage, at the adoption and at the release** (`out/g2_bad_reports.txt`). 44 contradictions, among them Beta's: all refused, the same word at all three places, no file changed (the lock file aside), and the good report went through afterwards. Eight odd cases pass. Three are N1 and two are N2. The others: a wait line although only 2 hours passed, and a skip after 1 day (both limit 17), and an accepted later draw that the report does not add.

**3. Good days** (`out/g1_good_days.txt`). 15 made-up seasons of 60 to 72 days through the real scraper command, the real stage and the real release:

| Kind of season | Result |
|---|---|
| ordinary; official late up to 40 h; official never or failed, backups only; 16 days without a run; short official page | every draw in |
| evening only; days never drawn | every draw in, skips written down |
| mixed: late, failed, cut and odd pages, sites that differ, skips | no refusal; two of three seasons ended while the scraper still waited at a slot nobody showed |

- Both clock changes and the end of the year lie inside. The largest batch was 34 draws.
- **0 refusals** by stage or release in 863 releases. 124 stages were killed after the version file was written.
- No draw had a wrong value, and none was passed over.
- The two waiting seasons come from my made-up page failures (12% of pages) meeting the scraper's own skip rule, which is on main already. I followed one of them run by run.

**4. The settings file** (`out/g3_settings_approval_wait.txt`): 17 states. G3 above. Gone, half written, not readable or a folder: refused, and the same candidate goes when the file is back. Practice does not need it: 260 practice runs without that file give the same output as main.

**5. The approval** (same file). Refused: identifiers alone, blank words, a number, a list, `null`, elsewhere, `..` in the path, a link at the file or at any folder above it, a second name, a folder, a pipe, a byte order mark, an accent. It passes with `no`, `x`, an invisible character or 1 MB of words: limit 20 says so. Windows line ends and a relative path work. For his stumbling places see G4.

**6. Finding 2.** 45 combinations of report, decision, approval, settings and config, changed while the release really waited for the grade lock: the unchanged one went through, 44 were refused, nothing moved, no line written. Six more on the graded route: refused. The notice lock is G2.

**7. The status.** A stage stopped alive between the two names, then killed for real, three starting states, 50 looks each: "at work" while it lives, then the left-over and the command that clears it. No byte and no time of change differs. That command did clear it each time. A damaged pointer gives `REFUSED`. "At work" lasts as long as a hung stage lives (limit 9).

**8. Kills and races.** 1,588 double kills: 0 bad. 950 single kills: the same 27 "stuck" results as before, all in the order in which my probe itself names the earlier day as never drawn. 360 races: 0 bad. Through the scraper: 125 kills and 180 with a second kill, all staged and released. 3,742 runs with the config gone or changed at each line: none went through while a re-read was still to come.

**9. Item 18's place.** Right as written: the grade lock is let go before the pointer moves, so the ledger lock must be held on its own through the move. See N4 for the comment.

**10 and 12. Off.** 94 cases, every byte compared: files and exit codes equal to main, 56 differ in text (new options, help and usage, `--real` with a new option), as before this round. The scraper's, the grader's and item 17's tests pass (table below).

**11 and 14. Planted faults.** M13, M16, M22: caught, 3 of 3. **New: 19 of 27 caught** (A14 changes nothing and is not counted).

| Fault | Caught by |
|---|---|
| A1 to A4: never drawn, deferred, held, waiting not asked; A17 wrong kind raises; A26 official "differs" counts; A28 left-over taken before the report is read | `a_report_that_does_not_carry_the_draws` |
| A7 reach from every site; A9 failed official page; A15 one slot further; A16 settings from the repository | `a_good_day_goes_through` |
| A11 the page's last day does not count | the scraper's `test_the_real_stage_from_end_to_end` |
| A13 one site in time is enough | `a_backup_page_asked_for_too_early` |
| A18 config not read at the grade lock | `the_config_is_read_again_under_the_lock` |
| A20 any kind of words; A23 report sum not asked | the two approval tests |
| A24, A25 status | `the_status_tells_work_from_what_was_left` |
| A27 wrong word for the settings | `the_draw_times_cannot_be_read` |
| **A5** any log line counts as the wait | not caught; my probe refuses it |
| **A6** the latest official page sets the reach; **A8** its first day counts as before it; **A10** the page's first day not asked; **A12** the earliest of two pages decides the time | not caught |
| **A19** a relative path refused; **A21** a name twice in the approval; **A22** approval in UTF-8 | not caught |

Older faults, run again: 22 of the 23 of the list `p9_faults.py` that still fit are caught (not N25, any lock error counts as busy). Four lines have changed since and were not planted (M17, N4, N5, N6). M14 is caught by the scraper's test, by l103a's record.

**13. Withdrawn test.** None of the four phrases stands in the package or in READY.

**15. READY's sentences.** True where I checked them: 305, 129, 90 red and 39 green, 93 red in all, +106 −16, and the 14 line references I looked up. Not true or not complete as worded: "one of the wrong kind" (N1), "the draw times cannot be read" (G3), limit 13 (G2). READY's base is `a2341e6`. The package applies on `35531b1` without a clash, and the tests pass with item 9's new reader.

What is left, on this base:
- `U3:1247`: G1. `S:1383`: G2. `S:557`: G3. `S:1292`: G4. `S:565`, `:566`, `:580`, `:585`, `:591`, `:1298`, `:1303`: tests for G5.
- `S:1287`: N4. READY's list "Still missing" stands.

**16. The smallest part** (this round's hunks)

| Hunk | Needed | Why |
|---|---|---|
| `_check_source_decision`, its call in `_check_stage_report` | yes | the accepted decision and the written-down skip are his rule |
| Settings file for the draw times | yes | no draw before its time; no second copy of the times |
| The call at the stage | yes | a bad report never becomes a candidate |
| The calls at the release, before and under the stage lock | yes | the report can change while the candidate waits |
| Report, approval, config after the grade lock | yes | Beta's finding 2 |
| `_approved`: folder, one name, words | yes | his own yes in words |
| Status: lock look, second look, left-over text | no for the release; yes for a caller | without it "wait" has no end |
| Tests | yes | but see G1 |

## Runs

One test file at a time; highest memory of a test file 204 MB. I did not measure the probes' memory.

| File | Result |
|---|---|
| `test_stage_release_u3.py`, `test_scraper_u4.py` | 305, 161 pass |
| `test_owner_notice.py`, `_b209`, `_attack_s572a`, `_attack_s581a` | 23; 12; 17 pass, 1 skipped, 1 expected failure; 19 pass, 2 expected failures |
| `test_dataset_release.py`, `test_release_status.py`, `test_b140_loop_staged_name.py`, `test_dataset_histories.py` | 46, 13, 35, 60 pass |
| `test_stage_release_k3.py` | 13 of 13; its control fails (needs git history) |
| `test_seal_damaged_b133.py` | 54 of 56; SD13 and SD15 need git history |

- **Changed in the old probes:** the made-up report fits the new checks; the approval lies in its folder with words; work runs in one process, one job after the other. The config probe ran two of its four changes (gone, one letter), the look probe 2,160 looks in place of 8,640. The races, kills and lock waits need a second short process or thread; the rest does not.
- **Fixed paths:** no file I ran holds `/home/michael/distributed_prng_analysis`. Pointer, ledger and seal names sit under temporary folders: `tmp_path` in U3; `test_scraper_u4.py:191`, `:2320`; `test_owner_notice.py:406`; `_b209:231`; `_s572a:93`; `_s581a:45`; `test_dataset_release.py:105`, whose box `test_release_status.py` also uses in its `setUp`; `test_b140…:69`; `test_dataset_histories.py:6`; `test_seal_damaged_b133.py:104`; K3 through `K3_SELFTEST_DIR` (`:71`).
- **Not run:** `test_practice_streams.py`, `test_attack_s4*` and `s5*`, `test_lost_receipt_b193.py`, `test_b179…`, `test_b183…`, `test_b189…`, `test_k3_lineage…`, `test_staged_label…`, `test_u1…`, `test_walk_forward_gate_core.py`, `test_proof_select_measured.py`, the scraper's own list of 173 faults. The landing proof owes them.
- **Slips of mine, corrected:** two checks in `g2` first reported wrongly because of my probe, and `common.py` first broke on main's tree. The files here are the corrected ones.
- **Trees:** two `git archive` trees in `/tmp/l127a` (without `docs/exchange`), scratch in `/dev/shm/l127a`. For the red count, main's tree took the package before this round, with two constants added so that the new test file loads. Both folders are removed; I left the folders of other jobs alone.
- Nothing here measures hit rate.
