# X-U2-DRAW-SOURCE R2: Alpha review request. CODE review before commit (scraper unit U2, draw-source decide, rounds 3 to 3d)

## Prior record

**Thread.** Round 2 of X-U2-DRAW-SOURCE. R1 is `docs/exchange/to_beta/X-U2-DRAW-SOURCE_R1_ALPHA_REVIEW_REQUEST_draw_source_decide.md` and `docs/exchange/from_beta/X-U2-DRAW-SOURCE_R1_BETA_REVIEW.md` (ledger `docs/exchange/LEDGER.md:164`, REVIEW RECEIVED). The design thread X-6P2-SCRAPER R1-R3 is unchanged since R1 (`LEDGER.md:73`, `:137`, `:141`).

**Where the governing rules are.** The owner's rulings of 2026-12-21 are in the git-ignored ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`. That file is not in the review clone. The records folder holds the lead's word-for-word copies, and this request cites those copies: `RULES_u2_r3.txt` (11:48 AM rules 1-8, 12:05 PM answers U1-U6, the keep/change/remove table, the 12-10 line), `RULES_u2_r3b.txt` (1:12 PM), `RULES_u2_r3c.txt` (2:28 PM), `RULES_u2_r3d.txt` (3:37 PM) and `RULING_1610.txt` (4:10 PM, approved 4:16 PM). **Rows B78 and C25 do not carry these rules yet.** The 11:48 AM block orders that at the next master-list edit (`RULES_u2_r3.txt:36`). Read on main `34caccf`: row B78 (`docs/TODO_CONSOLIDATED.md:328`) and row C25 (`:474`) contain no "2026-12-21" and no "append only". Row B192 is not on main (no hit).

**Search 1: the item's own words.** Main `34caccf`, pattern `P='draw_source_decide|draw-source|X-U2-DRAW-SOURCE|\bU2\b|6-P2|6P2|X-6P2|scraper'` (R1's pattern plus the thread id).

| Command | Hits | What the hits are |
|---|---|---|
| `grep -lE "$P" docs/PROJECT_FILE_CATALOG.md` | 1 | The old `daily3_scraper.py`, as in R1. Nothing decides U2. |
| `grep -lE "$P" docs/TB_RULING_*` (rulings and requests) | 0 | — |
| `grep -lE "$P" docs/PROPOSAL_*` | 2 | The same two as R1 (the old scraper's scheduler). Not U2. |
| `grep -lE "$P" docs/CHAPTER_*`, `docs/*_AUDIT.md` | 16, 9 | The audits' `U2` UNVERIFIED-claim labels and the disabled scraper service, as in R1. Not U2. |
| `grep -lE "$P" docs/TODO_CONSOLIDATED.md` | 1 | Rows A1, B48, B54, B78, B94, B104, B105, B129-B133, B137, B139, B140, B175, B176, B183, B184, B188, B193, C22, C25. B78 and C25 are the scraper rules rows (not yet updated, above). B193 (`:442`) is the B133 lost-receipt row; it names the scraper lane, not U2's rules. |
| `grep -lE "$P" docs/BACKLOG.md`, `docs/LEADS.md` | 1, 0 | BACKLOG lines naming 6-P2 as separate work, as in R1. |
| `grep -rlE "$P" docs/exchange/` | 34 | R1's 31 plus the R1 request, the R1 review and X-B133-SEAL-DAMAGE R3. That B133 request names X-U2-DRAW-SOURCE only as a place B133 is mentioned (`to_beta/X-B133-SEAL-DAMAGE_R3_ALPHA_REVIEW_REQUEST_round5.md:15`). |
| `grep -rlE 'draw_source_decide\|X-U2-DRAW-SOURCE' docs/` | 4 | The R1 pair, `LEDGER.md`, the B133 R3 request above. |
| `git grep -lE 'draw_source_decide\|test_u2_'` | 2 | The R1 pair only. No tracked code imports or names U2. |

**Search 2: the mechanisms the code touches.** Same surfaces (catalog, TB rulings, proposals, chapters and audits, TODO, BACKLOG, LEADS, `docs/exchange/`), `grep -lF` per pattern.

| Pattern | Hits | What the hits are |
|---|---|---|
| `SLOT_NEVER_DRAWN`, `never_drawn_wait`, `never drawn` / `never-drawn` / `not drawn` (`-i`) | 0 | The skip is recorded only in the ruling file (`RULES_u2_r3c.txt:16-17`, `RULES_u2_r3d.txt:11-13`). |
| `official_late_notice`, `stall_notice` | 0 | The waits are named only in the module and the U2 tests. No config or registry holds them (`READY_s515a.md:101-104`). |
| `NOTHING_ADDED`, `SLOT_NOT_SHOWN`, `BACKUPS_AFTER_WAIT`, `SOURCE_UNREAD`, `read_for` | 0 | New codes and names of rounds 3-3d. |
| `next draw number` | 0 | Rule 6's old words are only in `RULES_u2_r3.txt:23`. |
| `draw number` | 5 (exchange) | X-6P2-SCRAPER R1 Beta `:52` (numbering order), R2 request `:128` (REV9 §4.5: numbers prove a single-session date), R3 Beta `:51`, `:75` (R3 LIVE point 3, numbers in adjudication), the U2 R1 request, X-E2E-GRADER-LANDED R1 Beta `:38` (grader, not U2). The REV9 §4.5 number proofs and the adjudication are what 2:28 PM and 11:48 AM removed (below). |
| `new lineage` (anchor, U1) | 1 + 2 | Row C25 (`TODO:474`: "a 2026-02-26 evening draw, if it exists, is a new lineage with that one record"); X-6P2-SCRAPER R1 request `:83` and R1 Beta `:98`. ALREADY RECORDED (owner 2026-12-10). |
| `dataset_publication` (U1 the publication check) | 2 + 8 | Row B188 (`TODO:438`, U1 landed `590a7cb`), the catalog, the X-6P2-SCRAPER and X-LANDING-STALL threads. U1 is landed and outside this package. |

**Searched by the lead on VM101, 2026-12-21 4:39 PM:** the ruling file itself (4,171 lines) for `never drawn`, `never_drawn`, `SLOT_NEVER_DRAWN`, `NOTHING_ADDED`, `BACKUPS_AFTER_WAIT`, `read for its date`, `skip wait`, `next draw number`, `official_late_notice` and `stall_notice`. Every hit (lines 3915, 4017, 4020-4021, 4097-4104) is inside the 2026-12-21 blocks that the RULES copies hold. The project's handoff documents (project search for the same subjects): they carry the 2026-12-11 source rules, which rows B78 and C25 record, and nothing on the 2026-12-21 rules.

**Not searched:** the host beyond these paths, the ser8 archives, the private repository, and project files that are not in the repository. REV9 was not reopened; the rules above govern where they differ from it (`RULES_u2_r3.txt:36`).

**Labels**

| Item | Label |
|---|---|
| Rules 1-8 (append only; O alone; quiet wait then backups; catch-up; N + one U; rule 6 checks; order; two notices) | **CHANGES A RULING** (owner 11:48 AM, `RULES_u2_r3.txt:18-27`). It changes the 2026-12-11 7:49, 7:52 and 8:20 AM rulings and row C25's F1, F3-F8 and F10: a disagreement no longer stops the release, no cross-check is required, backups are used after the wait, the late-draw notice goes. |
| **Rule 6 as changed at 2:28 PM** | **CHANGES A RULING** (owner 2:28 PM, `RULES_u2_r3c.txt:13-15`). It removes "the next draw number in sequence" from rule 6 (`RULES_u2_r3.txt:23`). Rule 6 keeps four checks: a valid date, midday or evening, a whole number 0-999, not already stored. Quoted: "Draw numbers never place, block, skip or reject anything." "The anchor is the last stored draw, read from the dataset. No site is asked about it." It also changes the table rows "§4.2 anchor number read live", "§4.5 numbers prove a session never drawn" and `NUMBER_CONFLICT` (`RULES_u2_r3.txt:64-66`), the 12:05 PM answer on numbers ("O's number, else lotteryextreme's, else the next slot on the draw calendar", `:50`), U4's "and for the anchor" (`:52`), and the 1:12 PM F1/F2/F3/F5 (`RULES_u2_r3b.txt:9`; batch items at `:24-29`). |
| **The skip itself** (2:28 PM): "A slot is skipped as never drawn only when the wait has passed, no read source shows a row for it, and a read source shows a later slot." It is a rule 8 notice. | **CHANGES A RULING** (owner 2:28 PM, `RULES_u2_r3c.txt:16-17`). Before, numbers proved a session never drawn (REV9 §4.5, table row KEEP, `RULES_u2_r3.txt:64`). |
| **The two guards** (s509a's own: some source was read for the date; every page covering the date was read this run) | **CHANGES A RULING** (owner 3:37 PM ruling 1, `RULES_u2_r3d.txt:11`: "Both of s509a's guards stay. They only delay a skip, and without them a real draw was lost."). They add two conditions to the 2:28 PM skip. |
| **Ruling 2, G3: which sources must be read for the date** | **CHANGES A RULING** (owner 3:37 PM ruling 2, `RULES_u2_r3d.txt:12`: "a slot is skipped only when the official site was read for its date, or lottery.net plus one of lotterycorner and lotteryextreme were. One site's silence is not enough."). Under 2:28 PM any one read source's silence could pass a slot (ATTACK_s510a G3). **Ruled at 4:10 PM, (a), keep as built** (`RULING_1610.txt:9`): "The official site, read and silent, may pass a slot after the 7-day wait. ... 'One site's silence is not enough' meant a backup site's." |
| **Ruling 3, the skip's own wait `never_drawn_wait_seconds`** | **CHANGES A RULING** (owner 3:37 PM ruling 3, `RULES_u2_r3d.txt:13`: "The skip gets its own wait setting, starting at 7 days. It is separate from the 24-hour wait before the backups"). Under 2:28 PM the skip used rule 3's wait, `official_late_notice_seconds`, 24 h (`RULES_u2_r3.txt:20`, `:84`). The setting name is NEW. |
| U1: the 2026-02-26 evening, no halt, a new lineage with the later draws | ALREADY RECORDED (owner 2026-12-10, `RULES_u2_r3.txt:4`, `:48`; row C25) |
| Stall clock from the later of last add and first run (1:12 PM item 2); `BAD_UNIT_ID` kept (item 4) | ALREADY RECORDED (`RULES_u2_r3b.txt:14`, `:16`) |
| `page_failed_notice` removed; B192 closes "removed by owner rule 12-21" | ALREADY RECORDED (`RULES_u2_r3.txt:34`, `:56`); not yet on the master list |
| Beta R1 F2 and F3 "settled by these rules"; F4 and Q11 fixed | ALREADY RECORDED (`RULES_u2_r3.txt:32`) |
| Attack findings and limits listed under Evidence and Stated limits | ALREADY RECORDED (the READY and ATTACK files named there) |
| The code of rounds 3, 3b, 3c, 3d | NEW (code) |

## Request

- **Review class:** BEFORE COMMIT. U2 is new code with no caller yet (U4 will call it). It decides which draws are appended to the dataset. The owner lands it.
- **Base commit:** `34caccf5f44b980b4e59a5b2e695005a85db8f00` (main).
- **Where the work is:** `/home/michael/tfm_worktrees/u2-beta-r2-20261221`, a clone of `34caccf` made by the lead, with `package_s515a.diff` applied and uncommitted. All 17 files are new; no tracked file changes.
  - Records: `docs/drafts/u2_beta_r2_20261221/` (read-only): this request's inputs with the lead's `SHA256SUMS_lead` (the RULES files, `RULING_1610.txt`, READY_s504a, s506a, s509a, s510a, s515a, ATTACK_s505a, s507a, s510a, `package_s515a.diff` `6023e32b…`) and `READY_s517a.md`. The folder is not under review.
  - **Boundary:** write nothing in the clone or in the main checkout except your review file. Run anything under `/tmp`. Every fixture is synthetic; open no real dataset, pointer, ledger, receipt or notices file.
- **Files under review** (sha256 taken from `git archive 34caccf` + `package_s515a.diff`):

| File | Lines | sha256 |
|---|---|---|
| `utils/draw_source_decide.py` | 823 | `70427063e32b2479f4f0d037ceccd9701f60df3abb724b0a1dfdd4878cccaabd` |
| `tests/u2_draw_source_helpers.py` | 203 | `10d9604475124aee64606438a382813b52ec35992d3f1e1e03b85de94bcaa899` |
| `tests/test_u2_walk.py` | 286 | `f4b95c5b68a1b217b3f4ddfc878f245f27b77961a3e1234f975d63273c42d816` |
| `tests/test_u2_sources.py` | 146 | `ecc59737cfa9aba2a60d7fc34b748533bfb39e796ba9af2337046f1c67116a53` |
| `tests/test_u2_coverage.py` | 279 | `fb6b2aa7d807bffa6150435e47764ee4e3d81b83c33292cf37b128cc9b262780` |
| `tests/test_u2_attack_s491a.py` | 193 | `271db97ed8c3c507b5c549e7427009ec4d60df6008540e3ba59f3846646b5f7d` |
| `tests/test_u2_round1_s494a.py` | 251 | `5992d96e98aaa8dea369431023aa68540c981a805f33c8c6f5db3833b7729416` |
| `tests/test_u2_attack_s497a.py` | 257 | `e196e235182f304699e78d50a905aa5aeefdfc39e94c3a92ba4617ec747e3f92` |
| `tests/test_u2_round2_s500a.py` | 243 | `777775542dda470bc916242f3aab82465cd3516ce05737141fb3fb44e82807c8` |
| `tests/test_u2_attack_s501a.py` | 192 | `98ce620ea56c3d097bc28c81070ac5d20919ea0e9511bae7e0d03f490baac007` |
| `tests/test_u2_rules_r3.py` | 446 | `9d642ade37414517faeafa019105a01c130a7abdb80dc165f3cb46eec01ccf8f` |
| `tests/test_u2_attack_s505a.py` | 375 | `b49b26d6d01a2dc4ac993242274e51c07699fb7415d17068d9478769b1ee8d95` |
| `tests/test_u2_round3b_s506a.py` | 188 | `dd7e3db46ae128c98d4137c14e27a4651008cb654e64a6bdc573dda5dc532904` |
| `tests/test_u2_attack_s507a.py` | 324 | `b0c7edaadd4ab571e0b324b49a0877066f6cf67321d250b494198d217b99e75a` |
| `tests/test_u2_round3c_s509a.py` | 343 | `065853a9a8ee69769fab230a00e32fa68179c8761748e0344b6edd1177fbae54` |
| `tests/test_u2_attack_s510a.py` | 526 | `49f311ed61eb6f5423abc24a180b6c23146c5ffa9e8515e5c8afeb89e52e962a` |
| `tests/test_u2_round3d_s515a.py` | 226 | `2fb13d7c120e9db6405a495918d9e46f7b550da576edf85cf0d656e1e8e71b4f` |

## What changed since R1: close to a first review

R1 reviewed rounds 0-2 (`package_s500a` + `package_s501a_tests`). Round 3 rebuilt the module under the owner's new rules; 3b, 3c and 3d changed it further. Measured on the two trees:

- **Module:** 1,599 lines at R1 (sha `339c56f7…`, as in the R1 request) → 823 now. `diff` gives 1,197 lines out and 421 in.
- **Package:** 11 files, 4,521 lines → 17 files, 5,301 lines. Every one of the 10 R1 files that remain changed. `tests/test_u2_halts.py` is gone (round 3 removed 85 tests, READY_s504a "Removed tests"). Seven test files are new.
- **Gone** (no switch): the two source modes and the switch key, the second evaluation, owner entries (adjudication, set-aside, catch-up), the fallback and coverage pass, `OFFICIAL_DISAGREE` and every halt, `page_failed_notice`, draw numbers as evidence.
- **The decision now** (`utils/draw_source_decide.py`, D below): read the units (U6, D:487-528); per new draw, rule 2 on O's row (D:647-653), else the quiet wait inside O's reach (D:654-657), else N + one U member (D:658-676); walk the calendar from the anchor, the last stored draw (D:571, D:781-807), with the skip in `slot_state` (D:687-702); cut to whole dates (D:810-823); the U1 lineage (D:709-716); notices `BACKUP_DIFFERS`, `SLOT_NEVER_DRAWN`, `NOTHING_ADDED` (D:730-746). The only stopped return is a settings refusal with no notices (D:546-552); bad input raises `DecisionInputError`.

Please treat the module as new code.

## Beta's R1 points, one by one

| R1 point | What rounds 3-3d did | Anchors |
|---|---|---|
| **F2 LIVE**, join disagreement erased by the second evaluation | The rule it concerned no longer exists: there is no join, no second evaluation, and no halt on a disagreement (`RULES_u2_r3.txt:19`; table rows `:68`, `:74`). A backup that differs from O stops nothing; O's value goes in, `BACKUP_DIFFERS` is asked. Beta's input runs as a test: both sessions, both cross-checks, with and without the earlier gap. | D:647-653, D:731-735; `test_u2_rules_r3.py:86-108` |
| **F3 LIVE**, catch-up fallback credits O as a history vote | The fallback and coverage pass no longer exist (`RULES_u2_r3.txt:81`). A draw older than O's reach needs N + one U member (D:663); O is never a history vote. Beta's case: E4 older than O's reach, lotteryextreme alone → `SINGLE_SOURCE`, held, run OK. Beta's exact deletion (`s[NET][E(5)]`, a date O covers) now appends E5 on O alone, which rule 2 orders. | `test_u2_rules_r3.py:426-446`; `test_u2_attack_s505a.py:164-174` |
| F1, prior record missed contract §9 MUST 5 and the proof ruling | Process. `value_shape_ok` names the contract (D:365-369). This request lists both searches and the ruling copies. | D:365-369 |
| F4, five exception cases hit the clock first | Fixed. Each case's clock is after its pages' request time and asserts its own code (13 cases). The cases for removed inputs (owner and catch-up entries) are gone with them. | `test_u2_coverage.py:240-279` |
| F5, the records manifest listed itself | Process. The lead's `SHA256SUMS_lead` in the records folder does not list itself (14 lines, 14 other files). | — |
| Q4 SUGGESTION, failure codes | Partly. `""` and free text are refused; `None` on a failed unit means `SOURCE_FETCH_FAILED` (D:455-457, D:495). **Not addressed:** a listed failure code on an `ok` or `not_fetched` unit is still accepted and ignored, pinned as built. | `test_u2_attack_s501a.py:177-184` |
| Q6 SUGGESTION, a stopped run returned notices | Moot. The only stopped return carries `notices=()` (D:546-552). | — |
| Q8 SUGGESTION, one bad non-voting row stops every append | Changed by rule 6: a bad value makes that source unread for that draw only (D:594-603), logged `SOURCE_UNREAD`; set-aside rows no longer exist. | `test_u2_rules_r3.py:210-245` |
| Q9 SUGGESTION, K4 and K14 | Moot. The entry lists (K4) and the not-fetched stop (K14) are removed (READY_s504a removed-codes table). | — |
| Q10 SUGGESTION, B192 clock checks | Moot. `page_failed_notice` is removed (no match in D); B192 closes by owner rule (`RULES_u2_r3.txt:34`, `:56`). | — |
| **Q11 NEEDS EVIDENCE**, leak checks were empty | Seven paired runs on valid ints, each shifted by 337 mod 1000; each asserts its intended path (append, `BACKUP_DIFFERS`, third site, stall, late take, lineage, bad value) and equal outputs; a positive control shows the pair detects a shown value. | `test_u2_coverage.py:214-237` |
| Limits qualification 1: a `failed` page with an interior M(2) allowed an append | The interior halt is gone (rule 1: stored draws are never rechecked; a key before the anchor is never added, only counted). Your point that U4 must tell "a parsed page that lost its vote" from "a page with no usable rows" now bears on guard 2 (D:698): a failed page covering a date blocks that slot's skip. | D:753-754; `test_u2_rules_r3.py:40`; `test_u2_round3c_s509a.py:184` |
| Limits qualification 2: unit IDs `72` and `None` returned OK; an open-notice code reached the report | IDs fixed: `BAD_UNIT_ID` for any non-text or empty ID (D:438-439), owner ruling to keep it (`RULES_u2_r3b.txt:16`). The open-notice input no longer exists (`DecisionInput`, D:196-205). | `test_u2_attack_s497a.py:176-180` |

## The skip, as ruled (not a question)

A slot no source shows is passed as never drawn only when all hold (D:697-701): its own wait `never_drawn_wait_seconds` has passed since its draw time (D:565-567; start value 7 days, ruling 3); a read source shows a later slot (D:683-685, D:690-691); guard 1, some source was read for its date (D:697); guard 2, every page covering its date was read this run (D:698); ruling 2, O was read for its date, or lottery.net plus one of lotterycorner and lotteryextreme were (D:699-700). Otherwise the walk waits there (`SLOT_NOT_SHOWN`) and `NOTHING_ADDED` tells the owner at 48 h, every 24 h after (D:741-746). Rule 3's 24-h wait before the backups is unchanged (D:561-563, D:654).

**Ruled 4:10 PM, (a):** the official site, read and silent, may pass a slot after the 7-day wait (`RULING_1610.txt:9`; `test_u2_round3d_s515a.py:74-81`).

**The simulation behind it** (READY_s515a "Loop simulation"; the script and its results are copied read-only into the records folder, `docs/drafts/u2_beta_r2_20261221/hunt/`). 150 worlds per setting, 20 slots after the anchor, 93% drawn; each site shows a drawn slot with a per-world chance of 0.90-0.95 after 0 to dmax hours; 3% of shown values wrong; each page fails in 5% of runs; phantom rows at 0 or 5%; a run every 4 h for 26 days. Results at the 7-day skip wait, six settings (dmax 6, 20, 40 h; phantom 0, 5%; rule 3 wait 24 or 48 h): **1 drawn slot lost for good in 16,748**, a slot no site ever showed (all four sites missed it; passed 175.5 h after its draw). Passed while a read page showed it: 0. A stall of 48 h or more with no `NOTHING_ADDED`: 0. Slots passed 170-222 h after their draw. **Comparison at the old 24-h skip** (dmax 40 h): 19 lost (phantom 0) and 14 lost (phantom 5%), every one first shown 28-38 h after its draw.

Its limits: one page per source covering every date, so rule 4 (older than O's reach) never runs; never-drawn slots at 7%, far more than the owner expects; a site never removes a row once shown; page failures are independent per run (no outage of days); the harness, not U2, picks each stored value (O's, else lottery.net's), and does not report wrong values stored.

## Evidence

- **Suites, NEW, each file alone** (READY_s515a table; the lead reran all 15 on a clean `34caccf` copy with the package at 4:03 PM today: 459 passed; s517a reran them again: 459 passed): s491a 18, s497a 31, s501a 32, s505a 36, s507a 26, s510a 53, coverage 18, s494a 72, s500a 44, s506a 25, s509a 32, s515a 28, rules_r3 19, sources 8, walk 17. No xfail. R1 had 332 passed, 5 xfailed.
- **Mutants, round 3d** (READY_s515a "Mutants"; each in a fresh tree, `__pycache__` removed, `PYTHONDONTWRITEBYTECODE=1`): 17 mutants, 16 killed by the shipped tests. **`G1_removed` survives as equivalent:** ruling 2 needs O, or lottery.net plus a U member, read for the date (D:699-700), which already implies guard 1's "some source read for the date" (D:697). `G1_and_R2_removed` is killed by the guard 1 tests. Round 3c (ATTACK_s510a §7): 18 mutants, 2 survived the shipped tests: `I4_notice_after_cut_ignored`, killed by s510a's file, which now ships; `G1_any_unit_not_read`, equivalent given guard 2.
- **Attacks.** s505a on round 3: F1-F4 BREAK, F5-F7 GAP, F8-F9 NIT; the owner ordered round 3b for them (`RULES_u2_r3b.txt:9-13`). s507a on 3b: B1-B4 BREAK, all from draw numbers deciding placement; the owner took numbers out of placement (`RULES_u2_r3c.txt:11-16`). s510a on 3c: **no BREAK**; B1-B4 and limit 1 rebuilt and gone; G3 (GAP, one source's silence can pass a slot) → ruling 2; N3 (NIT) → stated limit; N4 (NIT, a false test name) → fixed in 3d (`test_u2_attack_s505a.py:77`); limit 1 measured (lost only when every site is later than the wait). **No attack ran on round 3d**, by owner order (`RULES_u2_r3d.txt:17`).

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1. "Read for the date."** Is `read_for` (D:605-611) the right meaning in ruling 2? It is true when a page of that source lists the date in its `dates`, was fetched and passed the page checks this run, the source's row for that draw (if any) has a good value, and, for lotteryextreme, the draw is past rule 3's wait or older than O's reach. Find an input where `slot_state` passes a slot that ruling 2's words hold, or holds one they pass.

**Q2. Two waits.** `past_skip_wait` replaces `past_wait` only in `slot_state` (D:697). "A read source shows a later slot" (`last_shown`, D:683-685) and lotteryextreme's use (`ext_usable`, D:583-584) still use rule 3's 24 h. Find an input where this split loses a drawn slot or passes one early.

**Q3. Setting bounds.** `never_drawn_wait_seconds` is checked as a plain int > 0, like the other three waits (D:374-375, D:395-398). A value below rule 3's wait is accepted and honoured (2 h, `test_u2_round3d_s515a.py:159-166`). Ruling 3 calls the two waits separate. Should U2 refuse a skip wait shorter than rule 3's wait?

**Q4. The guards only delay.** The owner kept both guards because they only delay a skip (`RULES_u2_r3d.txt:11`). Find an input where guard 1 or guard 2 (D:697-698) causes a pass, a loss, or a hold with no `NOTHING_ADDED` at 48 h.

**Q5. Numbers out of placement.** Is there any path where a draw number places, blocks, skips or rejects a draw, or where a site is asked about the anchor? The only reader of numbers should be `carried_number` (D:613-622); the anchor should be `max(published)` (D:571).

**Q6. Stall told.** Find an input where the walk has added nothing for 48 h since the later of `last_added_at` and `first_run_at`, and the run asks for no `NOTHING_ADDED` (D:741-746).

**Q7. `SLOT_NEVER_DRAWN` timing.** It is asked only in the run whose append passes the slot (D:723, D:737), and U4 keeps one per key. Is that a correct build of "it is one of rule 8's notices" (`RULES_u2_r3c.txt:16`)?

**Q8. R1 findings 2 and 3.** Are they closed, or moot under the new rules? If either still produces a wrong append under rules 1-8, show the input.

**Q9. The simulation.** Do the assumptions under "The skip, as ruled" support "1 drawn slot lost in 16,748, a draw no site ever showed" and the 24-h comparison rows? Name an assumption whose realistic change gives a loss at 7 days. (`hunt.py`, `trace.py` and the eight result sets `r/` are in the records folder under `hunt/`. They are read-only evidence, not under review.)

**Q10. The first real run.** The anchor is 2026-02-26 midday. Its evening is far past every wait, and O's history does not reach it. With ruling 2 it can be passed only if lottery.net and a U member are read for 2026-02-26 (D:699-700); if U4 fetches no page listing that date, the walk holds for good, told every 24 h. Is hold-and-tell the right outcome under the rules, or must U2 say more to U4?

## Stated limits (not asked to fix; say if any is wrong)

1. **N3** (ATTACK_s510a §4): a row filed on a page whose dates do not include it fails that page (`ROW_OUTSIDE_DATES`, D:504-505) but does not hold that slot under guard 2, which looks only at pages that list the date. A loss needs every other source that could add the slot to be read and lack the row. Pinned at `test_u2_attack_s510a.py:308`. Owner: a stated limit (`RULES_u2_r3d.txt:15`).
2. **Limit 1, moved to 7 days.** A drawn slot that every site shows only after the skip wait, once a later draw is in, is lost for good (rule 1 then protects the hole). Pinned at `test_u2_round3c_s509a.py:332`. A later row for it is only counted in `ignored_before_anchor` (D:753-754), with no notice. The "row behind the anchor" notice is not built (`RULES_u2_r3d.txt:15`).
3. **What the 7-day wait costs.** A slot truly never drawn holds every later draw for 7 days plus up to one run (measured 170-222 h), with about five or six `NOTHING_ADDED` notices (READY_s515a limit 2; from the code, not counted per slot).
4. **A drawn slot no site ever shows** is passed after the skip wait. No rule can add it. The simulation's one loss is this case.
5. **O alone, read and silent, passes a slot** after 7 days. Ruled (a), above.
6. **READY_s509a limits still open:** 2 (a phantom row on one backup holds the walk, told at 48 h; a phantom on O's page is stored under rule 2), 4 (s507a G1: one row outside its dates makes the whole O page unread), 5 (s507a G2: a `BACKUP_DIFFERS` request can name a draw never added; no value in it), 6 (s507a N1: a stall clock 1 s ahead of `now` refuses the run), 7 (`SLOT_NEVER_DRAWN` timing, Q7).
7. Q4 of R1 (a listed failure code on an `ok` unit is ignored), above.
8. **"A new registered setting"** (`RULES_u2_r3d.txt:15`). No registry, manifest or config file names any of U2's waits today; the new one is declared in `Settings` with no code default (D:185-192) and validated (D:374-375). U4, not built, must pass it with the other three (READY_s515a "For the owner" item 2).

## Not asked

U4 (the caller and how it chooses pages, which decides G3 and both guards' hold time), the fetchers, the release, sealing and grading (rule set "Not changed", `RULES_u2_r3.txt:27`), B193 (its own row), and U1 (landed `590a7cb`). Nothing here touches the sieve, the pipeline steps or the rigs.
