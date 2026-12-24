# X-U4-SCRAPER R1: Alpha review request. CODE review before commit (scraper 6-P2, unit U4: `daily3_scraper.py` and its four helper modules, after fix round 2 of 2 and the attack l025a)

Drafted by s732a, checked by s734a and refitted to main at `53e23ae` by s737a, 2026-12-23. Nothing in this request measures hit rate, and nothing here is judged by whether a seed is found.

## Prior record

**Searches run** (s732a at `a682fa7`; run again by s737a at `53e23ae`, whose counts are given). Command: `git grep -lEi -- "<term>" HEAD -- S`, with S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. `TB_RULING_*` also covers `TB_RULING_REQUEST_*`.

| Term | Files | What the hits are |
|---|---|---|
| `daily3_scraper\|scraper_6p2\|6-P2` | 22 | the scraper track: rows B78, B139, B192 and C25 of the to-do list, the threads X-6P2-SCRAPER R1 to R3, X-U2-DRAW-SOURCE, X-FETCH-TRANSPORT, X-U0-LABEL and others. Counted; the rows named were read at their start |
| `X-U4-SCRAPER\|U4-SCRAPER` | 0 | this thread is new |
| `notices_owed\|scraper_errors\|OWED_NOTICE` | 0 | |
| `words_now\|recorded_keys` | 0 | |
| `s707a\|s715a\|s718a\|s720a\|s722a\|l025a\|s732a\|s734a\|s737a` | 0 | the U4 rounds are not on main |
| `no row` | 20 | counted only; not read |
| `dataset_staging` | 2 | the to-do list (M1 item 10, the ignore lines) and the X-M1-ITEM5 R1 request |

Also `git ls-files`: `utils/draw_source_decide.py` (U2), `utils/owner_notice.py` (the notice writer) and `utils/staged_label.py` (U0) are on main; no fetch transport is on main. The REV9 brief is not on main (row C25 says so); neither is REV10.

**What already records the subject**

- `docs/TODO_CONSOLIDATED.md:358`, row B78: "scraper 6-P2 not built".
- `docs/TODO_CONSOLIDATED.md:419`, row B139: the state backup, images and Drive copies, "before the first real stage".
- `docs/TODO_CONSOLIDATED.md:189`: M1 item 10, the ignore lines, DONE; it names `data/dataset_staging/` and `!/configs/scraper_6p2.json`.
- `docs/TODO_CONSOLIDATED.md:522`, row C25: the current brief is REV9, sha256 `d249f7ed…`, not on main. That file is in the records here (`R/rev9/`), with the same sha256.
- `docs/exchange/to_beta/X-6P2-SCRAPER_R2_ALPHA_REVIEW_REQUEST_rev7.md:99`: the brief was a DESIGN review; units come back before commit.
- `docs/exchange/to_beta/X-U2-DRAW-SOURCE_R1_ALPHA_REVIEW_REQUEST_draw_source_decide.md:68`: "U4 will call it".
- `docs/exchange/to_beta/X-FETCH-TRANSPORT_R1_ALPHA_REVIEW_REQUEST_fetch_transport.md:46`: the transport U4 will use, not on main.

**Rulings.** The owner's scraper rulings of 2026-12-10 and 2026-12-11 are quoted in the brief texts: REV9 (`R/rev9/`) and the 10b crosswalk (`R/rev10b/`); where they differ, 10b wins. I did not see the ruling file.

- Advisor, 2026-12-23 10:06 PM (under the owner's 1:57 PM delegation), word for word: "no third round. The BREAK and the GAPs are stated as limits, in words only. The READY's sentence that says it cannot happen is corrected. The BREAK (a false "no row" line in a released draw's private record) and the worst GAP (one damaged line stops every run over that draw with code 4) go to Beta as two named questions: "fix before landing, or limit?" If Beta calls one LIVE, that fix is the answer to its review, by a Claude agent. Reason: neither changes a draw, a notice or a stage, and the GAP fails closed. The notice-lock limit stays in the request."
- Advisor, 2026-12-23 (quoted in the READY, Q3 below): "the draw's processing goes on, the failure is recorded in the loop's own log with an error code, and it is put to Beta as a question."

| Item | Label |
|---|---|
| The scraper, its units and the brief | ALREADY RECORDED (rows B78, B139, C25; X-6P2-SCRAPER R1 to R3) |
| U4's package, its rounds and its limits 1 to 19 | ALREADY RECORDED in the records of the clone (`R/fix2/READY_s722a.md`), not on main. NEW to Beta |
| A1, G1 to G8, N1 to N4 of the attack l025a, now limits 20 to 25 and corrections | ALREADY RECORDED in `R/attack3/ATTACK_l025a.md`, not on main. NEW to Beta. Open: Q1, Q2 |
| The READY's two questions | ALREADY RECORDED in `R/fix2/READY_s722a.md`. Open: Q3, Q4 |
| CHANGES A RULING | none |

**Not searched:** `logs/` and the owner's ruling file, VM101, SER8, the private repository, project files that are not in the repository, and the full REV10 brief (not in the records and not on main). No real dataset, pointer, draw, ledger or key file was opened.

## Request

- **Review class: BEFORE COMMIT.** U4 is the program that will fetch the draws and hand them to the stage. It is the caller of U2 and of the transport, both reviewed before commit.
- **Allowed answers:** `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence why) · `SUGGESTION` · `NEEDS EVIDENCE`.
- **Base commit:** the head of main when the lead makes the clone; the clone script takes it as its argument and refuses unless it is main's head. This request was checked at `53e23ae6ef0d7b1228d9c65637e6bc8055102b7e`. The package was built and attacked at `ea7e1b2747ce2eff98e9a336b73ea8d9e6a7b38c` (attack l025a at `56515f3`); `git diff --name-only ea7e1b2 53e23ae` touches none of the package's ten files, and `package_s722a.diff` alone passes `git apply --check` at `53e23ae`. M1 item 10 put both of U4's ignore lines on main (`53e23ae`: `data/dataset_staging/` and `!/configs/scraper_6p2.json`), so the package no longer has a second diff; the old one, `R/fix2/hand_landed_s722a.diff`, is in the records only.
- **Where to read:** `~/tfm_worktrees/u4-beta-r1-20261223` on VM101. HEAD is the base, there is no remote, and the package is applied and not committed. Records are under `docs/drafts/u4_scraper_beta_r1_20261223/`, written `R/` below.
- **Boundary:** write nothing except your review file. Run tests only in a scratch tree under `/tmp`, made with `git archive HEAD` plus the package, holding only made-up files. Open no real dataset, pointer, draw, ledger or record file. No network. Start no pipeline step and no timer; do not install the unit or timer texts.

**Who built and who attacked.** Claude agents built and fixed U4 (s707a build; s718a fix round 1; s722a fix round 2, the last). Other Claude agents, which wrote none of it, attacked it (s715a, s720a, l025a). This request and the corrected READY (r3) are by s732a, text only; s734a, which wrote none of it, checked them; s737a refitted both to `53e23ae` (READY r4), text only.

## What is built

U4 is built **in part**. It is complete for made-up pages and cannot fetch or stage anything real: the transport and U3's writer are not on main, and the page addresses, layouts and limits are not decided. As shipped, a dry run fetches nothing and `--stage` is refused before any request. **Nothing real can run until the owner's points 1, 2 and 7 are answered** (which exact pages and how their layouts are learned; the limits, and GET only or POST; seconds between looks for a running image).

| File | Work |
|---|---|
| `daily3_scraper.py` | rewritten in place: dry run (default), `--stage`, `--compare`, `--withhold`; `--json` and `--recent` refused |
| `utils/scraper_config.py`, `scraper_sources.py`, `scraper_guards.py`, `scraper_evidence.py` | settings; page plan and parsers (made-up layouts); checks before a request; what a run writes down |
| `configs/scraper_6p2.json` | the settings; undecided values are `null` |
| `docs/scraper_6p2/*.txt` | unit and timer text, not installed; the timer has no valid time on purpose |
| `tests/test_scraper_u4.py`, `tests/scraper_u4_mutants.py` | 145 tests; 172 mutants |

## What is NOT built

From `R/r4/READY_U4_r4.md`, "NOT BUILT", A (18 items) in short: the real transport (`TRANSPORT_NOT_LANDED`); U3's writer (`STAGER_NOT_LANDED`); real page addresses and layouts; the limits (`null`); POST; what happens after a page goes over the size or time limit; the first robots read; how often the timer tries; lasting evidence for a private record that could not be saved; seconds between two looks for a running image (`null`, so `--stage` is refused); the image wait for dry runs and the wider image rule (on hold); how long raw pages are kept; a warning when the skip wait is shorter than the backup wait; sha256 values in the `FLOOR_LOG_CHANGED` and `RESOLVED` notices; the WATCHER loop's own floor-log trial (item 6); `WRITE_FAILED` from Step 6 (U7); the two figures for the image rule; a wait limit for the notice file's lock.

**17 cells of the 10b brief are cut off in the records** (READY, NOT BUILT B: 3.3; 3.6; 5.5:1978; 7; 7.1:2419; 8:2432; 8:2462; 9.2:2516; 9.6:2650; 9.6:2930; 9.6:2950; 12:3065; 12:3070; 15.1; `G-O-LATE-WAITS`; `G-FLOOR-LOG-NOTICE`; `G-POLITE`). The `rev10b/` folder the lead holds was searched for them: it has the crosswalk `CHANGES.md`, whose rows for these cells end in "…" at the same places, and not the REV10 brief itself. So the build is checked against what can be read; what may follow in those cells is not known to Alpha, and is not in this clone.

## The proof

| Run on the package | Result | Who, base |
|---|---|---|
| `tests/test_scraper_u4.py`, fresh tree, `package_s722a.diff` alone | 145 of 145 pass (`R/r4/test_output_u4.txt`) | s737a at `53e23ae` |
| the same, with the two ignore lines of that round | 145 of 145 pass | s722a at `ea7e1b2`; l025a at `56515f3` |
| The 21 new tests on the code before the delta | 9 red, among them those for both BREAKs of s720a, P2 and N4 | s722a; l025a |
| The package's mutants | 172 of 172 killed | s722a (171 in the full run, `R-owed-d` after one added test); l025a, whole list once |
| The 13 faults of s720a that no test saw | 13 of 13 caught | s722a; l025a |
| l025a's 19 new faults in the lines of round 2 | 5 caught, 14 not (limit 25) | l025a |
| `safety_shipped.py`, as shipped | 128 runs: no connection, no process started, no file written or changed. Six runs read this machine's own name | s722a; l025a |

**Run at `53e23ae`:** the package's 145 tests and the probe of question 2. The run includes the change to `pool_contract.py`, which the package imports, made after the attack l025a (B179: 28 lines added, 3 removed, in the grading functions). **Not run again at `53e23ae`:** the mutants, the planted faults and `safety_shipped.py`. Not run in any round: the seven neighbouring suites of s707a after the build round, and the older probes of s715a.

## Stated limits

The wording is copied by script from `R/r4/READY_U4_r4.md`, "Stated limits". Limits 1, 6, 9 and 10 were corrected by r3 after l025a; limits 20 to 25 are l025a's findings, not fixed (advisor, 2026-12-23 10:06 PM). **Limit 1, the notice file's lock, is stated as a limit (owner point 11); no number is proposed here.** Every change from s722a's text, old and new: `R/r4/CHANGES_r3.md`, then `R/r4/CHANGES_r4.md` (no limit changed in r4). One wording differs here from the READY: limit 1 names the READY as the place of owner point 11.

From the attack s720a:

1. **P4, the notice file's lock:** while another program holds it, a run with a notice due waits without end and logs nothing (q09: after 4 seconds
   nothing was staged and no error line written). When no notice is due, the run finishes while the lock is held: rc 0, 4 draws
   staged (l025a r08; l025a N2). The brief texts name no wait limit, so none was invented; owner point 11 in the READY's list.
2. **P1, the fetch window (G2):** if ledger and receipts are both lost, there is no grade line, and no `--stage` run passed
   its file checks between the first seal and the loss, the window opens although the marks exist (q02: 5 requests).
   It also opens if the marks are lost too. U4 does not look at the release record or the loop's cycle records.
3. **P3, the approval (G6):** if the mark file is lost or damaged between a failed run and the next good one, the approval's
   sha256 is in no file and the owner's entry is reported as `HANDLED_ENTRY_NOT_VALID`, `NO_OPEN_FINDING` (q06).
4. **T1:** if a site changes its row while a notice is owed, the notice tells only the latest state; the private record keeps both (q03).
5. **T2:** every run adds one error line per owed notice, and nothing limits the file (8, 12, 16 lines after runs 2, 3, 4).

New in this round (`limits_s722a.py`, except 7, which is read from the code):

6. **A false "no row" line before the release:** when the lotterycorner page of one session fails and the page of the other session is
   read, the record of a draw still being decided says "no row" for that site, because U2 judges by date only. The same happens
   when the official page begins with the evening of the draw's day, or when a backup's page shows only later rows (l025a G4).
   U2 is not changed here; for released draws U4 checks the session itself, and whether the page reaches back to the draw only
   for a page whose settings have no first date, that is the official page (limit 20).
7. **After the release (G7),** a changed row is seen only in a run that reads a page covering that draw; no page is asked for that
   purpose. Each such run reads all records whose draws the pages cover.
8. **A site that first differs after the release** starts no record and no notice; U2 no longer compares stored draws.
9. **Damaged mark files** (corrected by l025a G2): a waiting notice in a `--stage` mark file stops every `--stage` run with 4 if the
   writer's call cannot take it, and a changed floor log is then not told; if the writer only refuses it, runs go on and end with 5.
   A damaged `after_stage.json` ends with 2, 4 or 5, or is taken as empty. Dry runs use their own marks.
10. **An owed `RECORD_WRITTEN` line** whose first notice is gone from the notice file is tried in every run and not accepted until a new
    first notice for that draw is written; after the release none comes (exit code 5 each time until then; corrected by l025a G3).
11. **A killed run (G4)** leaves no report about a changed floor log; the next run still names the change. If the disk refuses the report too, `REPORT_NOT_WRITTEN` is only on the screen.

Corrected sentences from s718a:

12. **G11, lotteryextreme:** it is read only past the 24-hour wait. So a draw older than the official page reaches can wait up to 24 hours if
    **either lotterycorner or lottery.net** fails (q11). The owner's words as 10b quotes them go on: "and for the anchor". That half is **not built**.
13. **G12, the two figures (REV9 3.6):** no run computes them. The time from the first request to the last held or accepted draw,
    and the number of catch-up draws, come from **the scenario 2 dry run**, not from a real catch-up. Only the estimate of how
    many days the real catch-up holds VM101 is about the real one.
14. **G13, links:** if someone makes the staging folder, `runs` or `dry_runs` a link to another place, raw pages are written there. If the
    **staging folder itself** is the link, the private records go there too (q11: 4 of 4). A link at `disagreements` is refused.

Kept from s718a:

15. **G1:** a read that shows some draws closes the older intent also for draws it does not show. REV9 7.1 accepts this.
16. **G8:** if a run dies between the private record and its step record, the sha256 is missing unless a later run reads a page that covers the draw.
17. **N2:** `--compare` prints whatever a report file holds in place of a draw key.
18. **N3:** when U3 refuses, the run ends with 2 but its report says code `OK`, result `REFUSED`.
19. The notice file has mode 0664 here. The landed notice writer sets it; the file holds no value.

From the attack l025a (`ATTACK_l025a.md`; its probe ids in brackets). Not fixed: the advisor ruled no third round (2026-12-23 10:06 PM).

20. **l025a A1, the BREAK: a false "no row" line in a released draw's private record** (r03). For the three backup sites "no row"
    means only that a page whose dates in the settings include the draw did not list it; the page may no longer reach back that
    far, also after the release. The code checks the oldest row only for a page whose settings have no first date
    (`f.page.first is not None` skips the check); only the official page may have none (`utils/scraper_config.py:120`). In r03,
    lottery.net's page showed only rows from 03-04 evening on, and the records of 03-04 midday and 03-03 midday both got
    `lottery_net`, `no row`; a lotterycorner page that showed only 03-05 did the same. If a real page lists only recent draws,
    each recorded draw would get such a line as it drops off; the real pages are not chosen yet, so how likely that is is not
    known. Before the delta no line was written. No draw, notice or stage is affected; the record is private, and its lines
    are never changed. Question 1 of the request to Beta.
21. **l025a G1, a damaged record line** (r05): a damaged record of a released draw can end every run that covers the draw with 4
    (a `source` that is no text) and nothing is staged; a record that cannot be read ends it with 5. Before this round only
    undecided draws had this effect. The 4 comes after the requests, with no run report; before the delta the same file gave
    rc 0. A record that cannot be read at all (a folder in its place) gives rc 5 every time, and the draws go on. It takes a
    hand edit or another program. Question 2 of the request to Beta.
22. **l025a G5, the `.damaged` copy** (r06): only the newest damaged list is kept. If it cannot be kept and a good entry is sent in
    the same run, the bad entry is gone without a copy. The code comment there says "it stays, and is skipped again".
23. **l025a G6, the emptied outbox** (r07): if the emptied list of waiting notices in a mark file cannot be saved, the run says
    nothing about it (rc 0, no problem named, no error line); the next run repeats the save. No notice was lost or doubled in
    that run or the two after it.
24. **l025a G7, a report that hides a staged version** (r09): a report with `UNEXPECTED_ERROR` and no `stage_result` does not show
    that nothing was staged; the candidate pointer does. With a changed log, if the run report cannot be written once after the
    hand-over, a version is staged but the report says `UNEXPECTED_ERROR`, failed, with no `stage_result`. Before the delta
    there was no report at all.
25. **l025a G8, faults no test sees:** 14 faults planted by l025a in the lines of this round are seen by no test
    (`faults_new19.txt`): L01 to L04, L07 to L15 and L19. L03 (no early report once any file of the run is written) undoes half
    of B1. For L07 and L08 l025a expects no wrong line.

## The package

The ten files of `R/fix2/package_s722a.diff`, as they are in the clone after it is applied.

| File | Lines | sha256 |
|---|---|---|
| `configs/scraper_6p2.json` | 28 | `35395bf7cccd4bb7ac9b71f95ff3b37168a5cccd946d21113c3652e18c3a2e0f` |
| `daily3_scraper.py` | 767 | `ff7a87ca29658f8b3ceef62ea0d810d50e0478330c1d957d8023130fd8be8b5a` |
| `docs/scraper_6p2/daily3scraper.service.txt` | 17 | `8dd8c2fbb7b60faf45a92193d51bcfdabd194ab43099121248ea7cb27c94e4c5` |
| `docs/scraper_6p2/daily3scraper.timer.txt` | 14 | `d8d08e7eb51a52e755717a3ad1479cfcbba03c18f0194cfb73814fc85e39d0e8` |
| `tests/scraper_u4_mutants.py` | 629 | `8cbf95a910eed01072e400506621eb09f4c3ef3273bbd59aba80e53ba6f470c1` |
| `tests/test_scraper_u4.py` | 2298 | `2b28cbf3c66659c0213ad9cef628f6c048e85ffdc497b4f2bf03dcefe5a9b8d0` |
| `utils/scraper_config.py` | 225 | `f500676f67dd17fae38f3fadee6c5bda362706848848355892109839f601d9a0` |
| `utils/scraper_evidence.py` | 312 | `4c1d73ca9e2f95076091f214f241b4a394ac1ca9a8bb1c2053e94c37c1f1e103` |
| `utils/scraper_guards.py` | 592 | `8510826a32f9760081e54626db9b8a53cf7e28527b64cc0e68700a42e62a02af` |
| `utils/scraper_sources.py` | 307 | `97a692ebe834071b273258f54d479646a0dd4dfa18606affe8fb82e79f4700a6` |

## The records

These are the ones to read first. Every record in the clone (58 files) is checked by the clone script; each folder's `SHA256SUMS` covers its other files, except `R/r4/`, which has none and whose six files are all in the table below. `R/rev10b/SHA256SUMS` is the 10b author's own list: it names repository paths and the REV10 brief, which is not supplied, so `sha256sum -c` there reports those as missing; the four files that are here match it. `git status` does not list `R/build/`, because main's ignore file has `build/`; the five files are there. `R/fix2/hand_landed_s722a.diff` is a record of the old second diff: do not apply it.

| File | Lines | sha256 |
|---|---|---|
| `R/r4/READY_U4_r4.md` | 248 | `03a88a763681bd982e71c3d382290defe87dd79c7be34a26a8e60b51b71119f5` |
| `R/r4/CHANGES_r4.md` | 51 | `7a89a863ff791dc671990bacfc97ae52c82b89aca90c6acae481af01120a758d` |
| `R/r4/CHANGES_r3.md` | 126 | `30cee63cb15ac7d483bed2a5f3c99bf929dafcaf7798a5855178d13c2d6d9fa6` |
| `R/r4/test_output_u4.txt` | 179 | `716987399eb98ec0d86f686c7b7470bd7e989156937d61550fea4ebb18dec5b3` |
| `R/r4/probe_q2_s737a.txt` | 21 | `32ccc9e86d708cf823dc8f214258969bd93eff698f88b5d82a2cc815fdcf49aa` |
| `R/r4/probe_q2_s737a.py` | 51 | `7cef8fc44ae93e3a4748b74992320332c8bafc3427a439adf2db0b141a8c25c6` |
| `R/fix2/package_s722a.diff` | 5351 | `9ff24e02640607acbc7c5be16b4b38c0ea600e9743c761e920cd2049a490dee2` |
| `R/fix2/hand_landed_s722a.diff` | 12 | `47dd5c54f4bee1fdcef81931044e372a3e78fb629760176794a0895056292f14` |
| `R/fix2/READY_s722a.md` | 199 | `a3823ce3f5791076363c09afd6d0f7b60fb1a8acb741f547ebdfff7b622bcfa9` |
| `R/fix2/DELTA_FOR_ATTACK.md` | 28 | `792eb378c7cac4ddaa158e24d5f1dab0a7a861738cc76ff0414a8dcdc175797e` |
| `R/fix2/delta_since_s718a.diff` | 738 | `c5c1b5b6734695b0ededd05d2069e7e10c38f4b71d9f1bd13758dc365fd0391d` |
| `R/fix2/test_results.txt` | 642 | `bb5d1bc451b16bb36e397981ece0cdbec8fc68badb713cb933fbe8bb0171405a` |
| `R/attack3/ATTACK_l025a.md` | 109 | `bcd96a7262788c261c2c8aaa727e9ff6cd3fcf57809fc970b7beed500a978c87` |
| `R/attack3/probes_l025a.txt` | 86 | `9a8059a9ec671014c46281e488c1ce5e6d85581a9709e9df27981cfb69e97240` |
| `R/attack3/faults_new19.txt` | 21 | `3e95aae8511d17f997eb92ce0c6c6df7029747b54b3934e1d406319e167124e9` |
| `R/attack3/package_mutants_full_run.txt` | 180 | `7041671909ed6a07fccf4fbd5b1716006a420b9a51889f800e9435d1e2a0501c` |
| `R/attack2/ATTACK_s720a.md` | 150 | `17bc16fd2f45c9d16b970d5b53583de3c02a1b7725e6de30c7f76224fb10b967` |
| `R/build/READY_s707a.md` | 168 | `41d15f1a9b11dbc17c2e4464bb8af652980d7e50a454aa95aed80f4588c76e0d` |
| `R/rev9/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV9.md` | 3287 | `d249f7ed897e326c630fb77f87d9a0b549b611bc498350b82ae8a4bdf775a39a` |
| `R/rev10b/CHANGES.md` | 101 | `8ecf107b83cc1bc6484b225ab385e1b492aaae98bd6b96b3abb0277fdf843a77` |
| `R/rev10b/OPEN_POINTS.md` | 27 | `6046511ac8a988f5c241161b747b32e85ea19d8dbbd34d623b18a6a64fae115e` |
| `R/rev10b/U4_READINESS.md` | 38 | `ee4d4a381627cb54828b4e66715f18d0b100b333472edf77d5ccd6cf5a778126` |

## Questions

Q1 and Q2 are the advisor's (2026-12-23 10:06 PM). Q3 and Q4 are the READY's own. Alpha has not settled any of them. If you call Q1 or Q2 `LIVE`, that fix is the answer to your review, made by a Claude agent.

**Q1. A1, the false "no row" line (limit 20): fix before landing, or limit?**
For the three backup sites, "no row" in a released draw's private record means only that a page whose dates in the settings include the draw did not list it; the page may no longer reach back that far. Before round 2 no such line was written. If a real page lists only recent draws, each recorded draw would get such a line as it drops off; the real pages are not chosen yet, so how likely that is is not known. The record is private, its lines are never changed, and no draw, notice or stage is affected. Evidence: `R/attack3/ATTACK_l025a.md`, "BREAK"; `R/attack3/probes_l025a.txt`, r03.

**Q2. G1, one damaged record line stops every run over that draw with code 4 (limit 21): fix before landing, or limit?**
A line in a released draw's record that is valid JSON but has a list or an object as `source` ends every run that reads a page covering that draw with 4, after the requests, with nothing staged and no run report. Before round 2 the same file gave 0. Measured at `53e23ae`, counting that run alone: with a new draw ready to stage, the run ended with 4 after its 4 requests, handed 0 draws to the stager, wrote no candidate pointer and no version, and left no run report; a second run did the same, and with the record undamaged the same run handed over 2 draws and ended with 0 (`R/r4/probe_q2_s737a.txt`). It takes a hand edit or another program. Evidence: `R/attack3/ATTACK_l025a.md`, "GAPs", G1; `R/attack3/probes_l025a.txt`, r05.

**Q3. A notice that cannot be written (owner point 11 in s707a's numbering, not the lock, which is point 11 of the READY's list; the READY's question 1).** The advisor's ruling of 2026-12-23: "the draw's processing goes on, the failure is recorded in the loop's own log with an error code, and it is put to Beta as a question." Built: the draws go on, the run ends with exit code 5, and `NOTICE_NOT_WRITTEN` with the notice's code and the draw's date and session goes into `data/dataset_staging/scraper_errors.jsonl` (a dry run: its own folder). "The loop's own log" was read as U4's own log, because a timer starts U4 and the WATCHER loop has no part in it. Is it right that the draw goes on, and is this the right log? The one case where the draw does not go on is limit 1.

**Q4. An intent left open in a run without a page (the READY's question 2).** REV9 7.1 gives the open intent's time to "every key the next successful read shows"; 10b says a failed page does not abort the intake. Built: such a run goes on and makes its reports, but closes no intent if an older one is open. The cost is an earlier known time, never a later one. Is that reading right?

## Not asked

The owner's open points 1 to 11 (READY, "Owner points still open"), the transport, U3, B139 and the 17 cells cut off in the records: all outside this package or the owner's. Your review is independent and not binding; the owner decides.

