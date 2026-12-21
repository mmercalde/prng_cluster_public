# X-U2-DRAW-SOURCE R1: Alpha review request. CODE review before commit (scraper unit U2, draw-source decide, rounds 0-2)

## Prior record

**Thread check.** X-U2-DRAW-SOURCE is a new thread: this is the first review of U2's code. **The design thread exists: X-6P2-SCRAPER** R1, R2 and R3 (`docs/exchange/LEDGER.md:73`, `:137`, `:141`; requests `to_beta/X-6P2-SCRAPER_R1_ALPHA_REVIEW_REQUEST_rev5_design.md`, `_R2_ALPHA_REVIEW_REQUEST_rev7.md`, `_R3_ALPHA_REPLY_rev8.md`; reviews `from_beta/X-6P2-SCRAPER_R1/R2/R3_BETA_REVIEW.md`). They review the design of the scraper that U2 is a unit of. R3 (`from_beta/X-6P2-SCRAPER_R3_BETA_REVIEW.md:45-58`) left these LIVE objections that concern U2, each answered in the brief REV9 (written after R3, 2026-12-11):

| R3 point (LIVE) | What it says | Where REV9 answers it | U2 gate (REV9 §9.6) |
|---|---|---|---|
| 3. Adjudication | A re-fetch can change a dismissed row's draw number while its value and key stay the same, so changed continuity evidence is dismissed as the same sighting. | §3.3 (the owner's entry points to a local evidence record; what must match) | `G-ADJUDICATION-BOUND` (REV9 line 2719) |
| 6. Mixed fetches and fallback | A required request that crosses entry close before failing can have a fallback that omits a now-due session still marked future. | §7, §7.1 ("future" is provisional; request time of a fallback; the fetch window) | `G-FALLBACK-COVERS` (line 2720) |
| 9. Odd days, damage, fetch timing and order (fetch-timing part) | Late sightings and the fetch window. | §7, §7.1 (Q9 c); the odd-day and damage parts (Q9 a, b) are answered in §5.4.5 and §5.4.7, release and grading, not U2's decisions | — |

R3's other LIVE points (4 release boundary, 7 completed publication, 8 a skipped publication predicate, 10 approval and the first-seal handoff) concern the release boundary, publication and the handoff (REV9 §5.2, §5.5, §8, §9.4, §9.6), not U2's decisions. R3 Q5 is deferred (`docs/exchange/DEFERRED.md:46`).

**Governing brief: REV9** — `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV9.md`, sha256 `d249f7ed897e326c630fb77f87d9a0b549b611bc498350b82ae8a4bdf775a39a`, 3,287 lines, in the VM101 agent worktree `20261211-124203-s288a`, **not on main**; named as the current brief by `docs/TODO_CONSOLIDATED.md` row C25 (corrected 2026-12-19, owner 11:02 AM). A read-only copy is in the review records (`governing/`). U2 implements REV9 §9.1 unit U2 (line 2490): "merge and decide: the two source modes and the switch key (sections 3.1, 3.2), section 3.3 with the waits, the halt and the late clock, the two kinds of owner entry (F7 in section 3.3, F8 in section 3.2), the section 4 walk". Sections: §3.1 sources and their parts, §3.2 acceptance in two modes, §3.3 disagreement rules, §4 draw numbers and the publishable prefix (§4.1-§4.5), §7 and §7.1 fetching, plan categories and the fallback quorum. U2's gates are listed in REV9 §9.6 (lines 2716-2763) and the unit table (line 2948).

**Master-list rows that decide U2's rules.**
- **B78** (scraper track): the owner's source rules of 2026-12-11. The catch-up since 2026-02-26 comes from lotterycorner, and a second history site must agree on each draw ("A wrong catch-up draw would sit in the dataset for good, so slower is fine", owner 07:49-07:55); backlog draws the official site covers need it plus one cross-check (owner 08:20 item C).
- **C25** (scraper, separate track): REV9 as the current brief, and the owner's ten answers of 2026-12-11 08:20 ("Yes to all ten of your recommendations, with two additions"), including: two cross-checks differ and one agrees with the official site → stop and notify (F1); backlog draws the official site covers: it plus one cross-check (F3); the 24-hour clock and the repeated notice (F4, F5); after a disagreement, carry on once the sites agree again, notice marked resolved, and the notice keeps what each site showed (F6 plus the addition); stop reading lotteryextreme once current (F9); the owner may set aside one wrong cross-check row by a written entry, **never the official site's row** (F7); the owner may open catch-up by hand for one named draw the official page no longer shows (F8 plus the addition); in catch-up, lotterycorner and lottery.net agree and lotteryextreme differs → hold the draw (F10).
- Other scraper rows (B48, B139, B140, B155, B176, B183, B188-B191) concern other units, the backup, the WATCHER loop or landed work; none sets U2's decision rules. B192 (staged, not on main) records G1 below.

**N1 to N7.** They are **not in the brief**: REV9 is unchanged since 2026-12-11 (`d249f7ed`), and the owner's 2026-12-19 11:02 AM instruction ("the seven decisions made since go into the brief before any unit beyond F2 is built") has not been carried out. Their text and sources are in `STATUS_s419a.md` (sha256 `e7b4f91b75139c0c…`, VM101 worktree `20261219-102004-s419a`), copied read-only into the review records (`governing/`). In short: N1 the M1/M2 goals and slot order; N2 to N4 the state backup; N5 the targeted-proof landing gate (replaces REV9 §9.7's fresh-copy proof); N6 relays that run suites wait for or move off a timed VM101 proof; N7 Gemini as a builder. **None changes U2's decision rules.** The 12-19 scraper map (cx-scr) found that N1, N5, N6 and N7 touch the U1, U2 and K4 briefs (process: goals, landing gate, relay timing, builder), N2 to N4 touch none, and the owner's 2026-12-19 ruling on raw fetched pages (point 4, held at 11:18 AM) touches U2's report interface only.

**Searches run** (main `590a7cb`, in `/home/michael/distributed_prng_analysis`; pattern `P='draw_source_decide|draw-source|\bU2\b|6-P2|6P2|X-6P2|scraper'`):

| Command | Hits | What the hits are |
|---|---|---|
| `grep -lE "$P" docs/PROJECT_FILE_CATALOG.md` | 1 | Lines 236-249, 734, 944, 1030, 1048: the old `daily3_scraper.py` and its `--recent` hazard; `TEAM_ALPHA_6P2_TRANSITION_RULING_REQUEST.md` (the 2026-02-26 midday transition, answered in REV9 §4.5). None decides U2's rules. |
| `grep -lE "$P" docs/TB_RULING_*` | 0 | — |
| `grep -lE "$P" docs/TB_RULING_REQUEST_*` | 0 | — |
| `grep -lE "$P" docs/PROPOSAL_*` | 2 | `PROPOSAL_EPISTEMIC_AUTONOMY_UNIFIED_v1_3.md:663,668` and `PROPOSAL_Unified_Agent_Context_Framework_v3_2_10.md:328`: the old scraper's scheduler and duplicates. Not U2. |
| `grep -lE "$P" docs/CHAPTER_*` | 16 | Every `U2` hit is an audit's UNVERIFIED-claim label (Chapters 4, 6, 8-10, 12-14); the scraper hits are the disabled `daily3scraper.service` (Chapter 13 audit, Chapter 7 audit). Not U2. |
| `grep -lE "$P" docs/*_AUDIT.md` | 9 | The same audit labels. Not U2. |
| `grep -lE "$P" docs/TODO_CONSOLIDATED.md` | 1 | Rows B48, B78, B139, B140, B155, B176, B183, B188, B189, B191, C25; B78 and C25 decide U2's rules (above). |
| `grep -lE "$P" docs/BACKLOG.md` | 1 | Lines 11, 218, 284, 310: 6-P2 named as separate work. Not U2. |
| `grep -lE "$P" docs/LEADS.md` | 0 | — |
| `grep -rlE "$P" docs/exchange/` | 31 | X-6P2-SCRAPER R1-R3 (above); `DEFERRED.md:46` (R3 Q5); `LEDGER.md`; reviews and requests of other threads that name the scraper (X-B133-SEAL-DAMAGE, X-DESIGN-1219, X-F2-POINTER-READ, X-E2E-GRADER-LANDED, X-ITEM7-PLAN, X-LOOP-OVERVIEW, X-PWC-STAGE2B, X-STEP0-TRSE-REPAIR, X-B109-LIMITS): their ledger summaries concern publication, release, seal damage and the loop; they were not read in full for this request. |
| `git grep -l -E 'draw_source_decide\|test_u2_'` | 0 | No tracked file imports or names U2. |

**Owner rulings that decide this package** (git-ignored ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, quoted):
- **2026-12-11 07:49-08:20** (via rows B78 and C25, above): the source rules.
- **2026-12-19 11:02 AM:** "Row C25 cites the older brief: correct it to the current copy at the next master-list edit, and the seven decisions made since go into the brief before any unit beyond F2 is built."
- **2026-12-20 3:48 PM block, item 3:** points 1-13 of READY_U2 accepted as built; points 3, 4 and 9 revisited after the dry runs.
- **2026-12-20 4:55 PM block, item 3:** "Q2, U2: one fix round (round 1 of 2), Claude-built, as recommended. It carries A1, A2, A3, A5, A6 and the A7/A8 validation pass. Ship s491a's 15 strict-xfail tests. A4: U2 checks the shape. U2 is the step that appends, so the last check sits where the write happens. U4's parser may check too, but U2 does not rely on it. Failed-page reading: a limit. Point 4: after the dry runs. Then a Claude attack, then Beta."
- **2026-12-21 9:58 AM block, item 2:** "U2 round 2, the last round: yes. Claude-built on Kamrui 1, carrying R1-A1, R1-A4b, N1 and N2's `failure_code`. R1-A4c, N3 and the rest of N2 are limits, named in READY. Then a Claude attack, then Beta. Anything found after round 2 becomes a limit or its own row." (Here N1 and N2 are s497a's NIT labels, not the N1-N7 decisions above.)
- **2026-12-21 10:55 AM block, items 1-3:** G1 is its own row (B192), landed before U4 calls `page_failed_notice`, not built until U2 lands. G2: ship `tests/test_u2_attack_s501a.py` with the package, tests only. NIT-1 to NIT-4 are limits, named here. K4 and K14 (surviving mutants) are carried here.

**Labels**

| Item | Label |
|---|---|
| U2 round 0 (s486a), round 1 (s494a), round 2 (s500a) | NEW (code) |
| The source rules U2 implements (REV9 §3, §4, §7; rows B78, C25) | ALREADY RECORDED (owner 2026-12-11) |
| R3 LIVE points 3, 6 and 9 (fetch timing) | ALREADY RECORDED; answered in REV9 (table above) |
| s491a A1-A8, s497a R1-A1/R1-A4b and its NITs N1/N2 | ALREADY RECORDED (owner 4:55 PM, 9:58 AM); fixed |
| R1-A4c, s497a's N3, the rest of its N2, failed-page reading, points 3/4/9 | ALREADY RECORDED limits |
| N1-N7 not yet in REV9 | ALREADY RECORDED (owner 2026-12-19 11:02 AM; row C25); none changes U2's rules |
| s501a G1 | ALREADY RECORDED as row B192 (owner 10:55 AM) |
| s501a G2 (test file ships) | ALREADY RECORDED (owner 10:55 AM) |
| s501a NIT-1 to NIT-4 | ALREADY RECORDED limits (owner 10:55 AM) |

No CHANGES A RULING item.

**Not searched:** the host beyond the paths named here, the ser8 archives, the private repository, and project files that are not in the repository. REV9 and STATUS_s419a were read from VM101 agent worktrees, not from main.

## Request

- **Review class:** BEFORE COMMIT. U2 is new code with no caller yet (U4 will call it); it decides which draws are appended to the dataset. The owner lands it.
- **Base commit:** `590a7cb6a73610d19606d907b051caacc911f8b6` (current main).
- **Where the work is:** `/home/michael/tfm_worktrees/u2-beta-r1-20261221`.
  - A clone of `590a7cb` with no remote. Its commit hook refuses.
  - `package_s500a.diff` (rounds 0-2 plus all shipped tests) and `package_s501a_tests.diff` are applied and uncommitted. All files are new; no tracked file changes.
  - Records are in `docs/drafts/u2_beta_r1_20261221/` (read-only), with `SHA256SUMS_lead` (`e727a259…`): READY_s500a, ATTACK_s501a; in `inputs/` READY_s494a and ATTACK_s497a; in `governing/` REV9 (`d249f7ed…`) and STATUS_s419a (`e7b4f91b…`). This records folder is the twelfth untracked entry in `git status`; it is not under review.
  - **Boundary:** write nothing in that clone or in the main checkout except your review file. Run anything under `/tmp`.
  - That tree holds no real draw, dataset, pointer, sealed ledger, receipt or notices file. Every fixture is synthetic. Do not open any real one in the main tree.
- **Files under review** (11 new files, all untracked; no tracked file changes):

| File | sha256 |
|---|---|
| `utils/draw_source_decide.py` | `339c56f77ed840d532abb32c37f0f8a00b84bacbe79390027665fa6ca13f7ec3` |
| `tests/test_u2_walk.py` | `4b1ea5897d129777b47cc1388b26b6162b3f3678ab1c17096d41aa507e1efbcb` |
| `tests/test_u2_sources.py` | `1cfc6d237fbc5b1f8e808da15bfc2939b37314be5c8389a6eb5f1c8d285fb456` |
| `tests/test_u2_halts.py` | `d80a9d88051c956afc625212ac0e0086bda4be69b1faed3386350a42726e1a55` |
| `tests/test_u2_coverage.py` | `226b2bc76ee16312af934012d8749baa9c262158b30d70919e33bd622a6fc092` |
| `tests/test_u2_attack_s491a.py` | `ba160a0dd52904ee522a4dfa55e6102ddc95b3d9865a179aa49204405ca84503` |
| `tests/test_u2_round1_s494a.py` | `bacd28e2c13682e84a66a42981b4dc31a9f501d3c64375fdbe21b51f85fa23b8` |
| `tests/test_u2_attack_s497a.py` | `4627df079a38c9b0fdd693e32811498fd12d09129a9c0512d266872582bf1793` |
| `tests/test_u2_round2_s500a.py` | `618b3a1f211e3bac696522c98df4884a4ce477c683e53f65a92da9e7fce8c57f` |
| `tests/test_u2_attack_s501a.py` | `320a2c7f87dd460e3341995042d8ad29cd2f7a636c47d2f894bd4ee0c7906290` |
| `tests/u2_draw_source_helpers.py` | `216819436200698d43d1f892f5e55e2d244b08e8674bf305483f8f35bf66d7b0` |

## What U2 does (one paragraph)

U2 takes the fetched pages of each draw source (O, the official page, and the cross-check sources), the owner's adjudication and catch-up entries, and the run clock. It decides, key by key, which draws may be appended to the published dataset, which wait, and which notices U4 must write. It appends nothing itself; it returns a decision. Round 1 added a validation pass, duplicate-entry refusals, a coverage stop for unread required pages, and a shape check on every value about to be appended. Round 2 refuses a fetched page whose request time is later than `now`, shape-checks every live page (not only the first per source), turns huge numbers into named refusals, and checks `failure_code`.

## Evidence

- Suites (NEW, each alone): 21, 25, 20, 14, 36, 97, 37 (+2 xfailed), 43, and s501a's file 39 (+3 strict xfail, the B192 reproducers). READY_s500a has BASE and NEW per file; s501a re-ran every count and they matched.
- Differential: s500a ran 6,000 well-formed inputs through rounds 1 and 2 (all identical). s501a ran 8,000 from its own generator (7,353 identical; 646 late-clock refusals and 1 twin stop, both by design; 0 unexpected).
- Mutants: READY_U2's 73 (72 killed; R161 no longer matches its line). s500a's 17 on round 2 (all killed). s501a's 13 on round-2 lines (12 killed with its file; S8 equivalent).

## Questions

**Q1. No decision change on well-formed input.** Does round 2 add three validations and one wider shape check only, with no decision change on well-formed input with a valid clock? Is the evidence above enough?

**Q2. R1-A1, the clock bound.** Is `request_time <= now` the right bound, or should U2 receive a separate "fetch finished" time? One fixture (`tests/test_u2_sources.py::test_g_catchup_by_entry`) had a request time after `now`; its clock was changed to the request time. Is that change sound? (s501a: forced; the late-notice boundary is pinned elsewhere, `test_u2_sources.py:153-156` and two more.)

**Q3. R1-A4b, the shape check.** It is a shape check over every live page. Would a type-strict self-conflict check (the unit fails `SOURCE_CONFLICT`) be better? Is `type(v) is int and 0 <= v <= 999` (contract §9 MUST 5) the right shape for U2's input?

**Q4. N2, `failure_code`.** Is `UNIT_FAILURE_CODES` the right set? It leaves out `NOT_FETCHED` on purpose and is checked on every status. Should the check apply only to failed units, and should a not-fetched unit be allowed `NOT_FETCHED`? Is refusing `""` right (round 1 used it as the default)? (This is NIT-2, a stated limit.)

**Q5. N1.** A huge int is refused as "not finite" under the existing codes, not a code of its own. Acceptable?

**Q6. The stops.** Should a stop that keeps the report (A4 `MALFORMED_VALUE`, which still sends late notices, N3) take the short `stopped()` form instead, as `REQUIRED_UNIT_NOT_FETCHED` does?

**Q7. A6 and A5.** Should a required `not_fetched` unit exist at all in U2's input (built: it stops the run)? Is a row outside its unit's declared dates a refusal of the whole input (built), or a unit failure?

**Q8. Set-aside and non-voting rows (R1-A4c, NIT-1).** The A4 check covers sources that did not vote (owner set-aside rows, lotteryextreme in current mode), and round 2 widens that to every page of such a source. One bad row there stops every append (fail closed). Is that right, or should the check cover only sources whose value took part in the decision?

**Q9. Surviving mutants.**
- **K4:** one seen-set for both entry lists. It changes behaviour only when one (key, source) is in both `adjudicated_keys` and `set_aside_rows`: the mutant refuses it, the built code allows it. Which is right?
- **K14:** a not-fetched stop drops `sighted_keys`, a report-only field. Near-equivalent. Should a test pin it?

**Q10. `page_failed_notice` (row B192, not built in this package).** Should it carry the same clock checks as `decide()` (finite `now`; last good request time finite and not later than `now`)? Is a refusal the right answer there, or should a late last good request time still send the notice? (This shapes B192 before it is built.)

**Q11. The leak gate.** The fixture change from tuple values to ints left two `"SYN"` checks empty. Is the coverage marker test enough for the leak gate?

## Stated limits (not asked to fix; listed so the review can say if any is wrong)

- R1-A4c and NIT-1 (Q8); N3 (Q6); the rest of N2 (`unit_id` not checked as text; `None` entry lists raise `TypeError`; a `dates` list refuses with a misleading code); all fail closed.
- The failed-page reading (owner 4:55 PM); points 3, 4 and 9 after the dry runs (owner 3:48 PM).
- NIT-2 (Q4). NIT-3: `r2_only_s500a.diff` cannot add `tests/test_u2_round2_s500a.py` although READY says so; the full package is complete, a record-only error. NIT-4: `run.live` is set in `coverage()`, not `__init__`; a changed call order would crash, not append.

## Not asked

U4 (the caller) and the fetchers are not built. The dataset publication check U1 is landed (`590a7cb`). Nothing here touches the sieve, the pipeline steps or the rigs.
