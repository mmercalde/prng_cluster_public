# X-6P2-SCRAPER · R2 · REVIEW_REQUEST · 6-P2 safe dataset scraper, brief REV7 (design)


## Prior record

**Searches run** (2026-12-10; tasks s180e and s186a at `dcbd478`, task s195b at `9d17f3a`, task s202a at `da96766`, task
s213a at `3f1d274`. `git diff --stat dcbd478 3f1d274` shows 17 documents and no code file):

- `/bin/grep -cE -i "6-P2|6P2|daily3_scraper|stage_release|outcome_known|1992"` over
  `docs/PROJECT_FILE_CATALOG.md` (5), `docs/TB_RULING_*` (0), `docs/TB_RULING_REQUEST_*` (0),
  `docs/PROPOSAL_*` (1 file, unrelated), `docs/CHAPTER_*` and `docs/*_AUDIT.md` (Chapter 13 files),
  `docs/BACKLOG.md` (3), `docs/LEADS.md` (0).
- `/bin/grep -nE 'outcome_known|K3|K4|K6|1992|reserv|4402' docs/TODO_CONSOLIDATED.md`; the rows read are named
  in REV7's prior record.
- `/bin/grep -rlE -i "6P2|6-P2|REV6" docs/exchange`: no thread after R1 reviews this brief.
- `git diff --stat 95fa8fa HEAD --` over the files REV6 cites (REV7 prior record, search 4).
- Alpha's own check of REV7 (s183b, searches listed in its prior record), over `docs/TODO_CONSOLIDATED.md`,
  `docs/CHAPTER_13_AUDIT.md`, `docs/BACKLOG.md`, `docs/exchange/`, `docs/drafts/grading_v1/`, `item6_v1`, `item7_v1` and
  `scraper_6p2`: evening draws, late seals, release delay, `ERROR_MISSING`, lineage re-bind.
- `/bin/grep -nE 'REV5_DRAFT' docs/drafts/scratch_records_v1/MANIFEST.txt`: 2 lines (REV5's sha256 `77953d06…`).
- `git cat-file blob 9ff3e617196f5a1dd9e98eba89fff9c6b5e5fa61` in the state backup: REV5, sha256 checked. Its §6 and §7 were read for the
  correction keys and the fetch limits.
- `/bin/grep -rlE 'politeness|Retry-After|2011-06-01 evening' docs`: outside this thread's own files, nothing records either one.
- Owner rulings in `logs/e2e_session/` (git-ignored; stated in REV7 §5.0 and its prior record):
  `/bin/grep -ilE "midday|evening draw" logs/e2e_session/OWNER_*.txt` (run by s183b; widened to seal, 1992 and scraper by s195b).
- The owner's answers of 2026-12-10, read by s202a in `OWNER_RULING_four_track_lanes_20261209.txt:111-124`, and rows B7, B48, B78, B131
  and C25 of `docs/TODO_CONSOLIDATED.md` at `da96766`.
- Read by s213a: the same ruling file, `:125-132` (11:03) and `:145-165` (13:43); `OWNER_RULING_owner_questions_batch1_20261207.txt`
  item 15; rows B130, B131, B132 and C25 of `docs/TODO_CONSOLIDATED.md` at `3f1d274`. All line numbers into that list below are at
  `3f1d274`.
- Read by s215a at `3f1d274`: the same ruling file, `:178-187` (18:28).

**Documents that already decide this subject:**

| Document | What it settles |
|---|---|
| `docs/exchange/from_beta/X-6P2-SCRAPER_R1_BETA_REVIEW.md` (sha256 `324047c9…`) | Your R1 positions; this round answers them |
| `docs/DATASET_PUBLICATION_SCHEMA_v1.md` | FROZEN layout, manifest, lineage and correction protocol |
| `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER.md` (REV4) | Transition option (a), deferral, durable writer, gates |
| `docs/TODO_CONSOLIDATED.md` rows B48 (`:256`), B78 (`:286`), C25 (`:372`) | Owner rulings 2026-11-26 and 2026-12-08: option C going forward; the backlog is development data until the first real sealed draw; the 1992-1999 draws are a separate rebuild after the catch-up; full public history; no ball/computer tag |
| `docs/TODO_CONSOLIDATED.md:372` (row C25), `:339` (row B131) | Owner, 2026-12-10 10:57: the scraper batch and the three small points; midday-only for the first form; evening grading is the next scraper item. REV7 §14 lists each one with his words |
| `docs/TODO_CONSOLIDATED.md:340` (row B132); `OWNER_RULING_four_track_lanes_20261209.txt:125-132`, `:155-157` | Owner, 2026-12-10 11:03 and 13:43: the 1992-1999 version stands beside; the walk-forward compares the two; he says yes before the main-dataset pointer moves (REV7 §6.1) |
| `OWNER_RULING_four_track_lanes_20261209.txt:147-150`; `docs/TODO_CONSOLIDATED.md:338` (row B130) | Owner, 2026-12-10 13:43: "Yes. Live grading only from sealed pools plus the pointer. This replaces my 12-07 19:33 answer." (REV7 §5.4.1) "Yes. One process acts on a new draw: the WATCHER loop in real mode." (§5.4.2, §9.1, §10) |
| The same file, `:178-186` | Owner, 2026-12-10 18:28: "Candidate pointer. The grade comes before the release, so grading reads the candidate. What I meant is: a pool sealed before the draw, graded against the draw before it is released." (REV7 §5.4.1) "The scraper's timer only fetches and stages. The WATCHER loop runs the release. One process acts on a new draw." (§5.4.2, §8, §9.1, §10) Both points are decided; no question below asks about them as open |
| The same file, `:153-154`, `:158-159` | Owner, 2026-12-10 13:43: "Yes. The dry run prints its plan and page count and fetches nothing until the request cap and timeout are set." (REV7 §15.1) "Yes. The 2026-02-26 evening draw, if it exists, goes in one version with the later new draws." (§5.5) |
| `docs/TODO_CONSOLIDATED.md:114`, `:115`, `:125` | Grading link `d1dfa3f`, outcome-known log `2eb65de`, K3 stage/release `62b3ad7` are on main, practice and replay only |
| `OWNER_RULING_next_work_20261126.txt:12` | Option C, as recorded: "each new draw graded against sealed pools first, then released after a fixed delay" |
| `OWNER_RULING_next_work_20261126.txt:14`, `:16`; `OWNER_RULING_lead_list_20261208.txt:6` | Owner: "I thought the whole point of the database was to have all the draws to lean from." Recorded reading: all draws from 1992-04-13 onward go into the dataset. 2026-12-08: 1992-1999 is "a separate rebuild after catch-up" |
| `OWNER_RULING_e2e_Q1_20261123.txt:2`; `OWNER_DIRECTION_full_history_rank_evening_20261123.txt:4`; `docs/TODO_CONSOLIDATED.md:214` (row B7, Q6) | Evening draws: reported, not counted, in the grade block (2026-11-23 08:08); the same day at 17:42 the owner wrote "'Count evening draws too.' i dont recall a ruling about not using evening draws."; counted as a separate stream for setting comparisons only (2026-12-07). REV7 §5.4.3 cites all three |
| `OWNER_RULING_open_questions_20261209.txt:10` | The seal-before-draw check is "a switch, off by default, added after the first practice runs; decided before the counted test". Decided 2026-12-10 10:57: on before the first counted draw (REV7 §14 item 18) |
| `docs/drafts/grading_v1/READY_GRADING_CODE_20261128.md:188-193` | A seal made after the draw but before its publication counts; `ERROR_MISSING` is checked for the latest draw only |
| `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md` §5 | K3 grows into U3: one writer, not two |

**Labels.** Questions 1-8 are your R1 points Q3-Q10: ALREADY RECORDED; the REV7 answers are NEW. Question 9
(real use of the landed path, and its limits) is NEW. Question 10 (catch-up and rebuild) is ALREADY RECORDED as
a ruling; how REV7 meets it is NEW. Question 11 (R1 Q2) is ALREADY RECORDED; its evidence does not exist yet. The fetch limits and
correction keys now in REV7 §15.1-§15.2 are ALREADY RECORDED (REV5 §6, §7).

The owner's answers of 2026-12-10 are ALREADY RECORDED. Four rules written with them are NEW: a file whose keys cannot be read is
refused (§5.2); Step 1's two key-less history files are admitted by hash (§5.2); the verifier's redaction lands before the first real
staging (§5.2, §9.1); the count of lone-source mismatches is shown at release (§8, §9.6).

**Two items narrowed a recorded ruling or reading. The owner has decided both. They are not questions for this review:**

1. The first form counts midday targets only, so evening draws are released without ever having had a pool (REV7 §5.4.3, §14 item 17).
   Owner, 2026-12-10 10:57: "Evening question: yes, for the first form only. Midday draws are counted; evening draws go into the
   dataset the same day but are not graded. This is a staging step, not a change to my intent: evening draws are meant to be counted.
   Make evening grading the next scraper item, with its own design for sealing a pool between midday and evening, and record it on the
   master list now so it is not forgotten." It is row B131.
2. The 1992-1999 rebuild stands beside the main dataset (REV7 §6.1, §14 item 19). Owner, 2026-12-10 11:03:
   "1992-1999: beside, as a second released version, named and hashed. The walk-forward compares the two, and the hit rate
   decides which becomes the main dataset. Put that comparison on the master list with a place in the queue, so "beside" does not become
   permanent by default." The comparison is row B132, queued directly after the rebuild is released. The
   pointer move is a separate owner decision. Owner, 13:43: "No. For the 1992-1999 comparison, the walk-forward result comes to me and I
   say yes before the main-dataset pointer moves. That is a one-time structural change, not a loop decision. Put the line back."

**Known loosening of REV4 §5.** REV4 halts on any scraped record that conflicts with a published key. REV7 §3.3 lists, and does not halt,
when one U sub-source alone differs. REV7 §9.6 now says so. Question 3 asks you about it.

**Known gaps, stated in REV7:**

- §5.4.6: the seal-before-draw switch must be on before the first counted draw. No unit in §9.1 builds that check yet and no gate covers it.
- §5.2: Step 1's two history files hold no keys. U0 must admit them by the sha256 in Step 1's own record, or the new check stops every
  governed run at Step 3.
- §6.1: no release mode publishes a version beside the main one without moving the pointer. The rebuild brief must add one.

**Not searched:** the live dataset, pointer and service; ser8; the private repository, except the one REV5 blob named above; chat-only
Beta rulings; the source websites; any file named `CONTAINS_UNSEEN`; Beta's R1 relay log; the agent reports REV5 cites. REV5 itself is not
in this repository, so you cannot open it here; REV7 §15 restates the REV5 rules it uses. REV5 names a request cap and a timeout but gives
no number for either. The owner decided on 2026-12-10 that both are set after the dry run shows the page count, and that nothing is fetched until both are set (§14 item 8, §15.1).

---

```
id / round      X-6P2-SCRAPER / R2
type            REVIEW_REQUEST
from / to       Team Alpha (Claude Code)  ->  Team Beta (Codex)
date            2026-12-10
review class    DESIGN (brief, no code). U0 (route A), U3 and U5 come back before commit.
base_commit     3f1d2748a0747296f07635f5e5be679921f1149b (main) plus the new docs files below
answers         X-6P2-SCRAPER_R1_BETA_REVIEW.md
```

REV7 was written at `dcbd478`. No code file differs at `3f1d274`, so its code anchors hold. Its line numbers into
`docs/TODO_CONSOLIDATED.md` are those of `dcbd478` unless it names `da96766` or `3f1d274`. At `3f1d274`, its `:110` is `:124`, its `:200`
and `:210` are `:214`, `:252` is `:256`, `:282` is `:286`, `:335` is `:339` and `:367` is `:372`.

This replaces the unsent REV6 draft request of 2026-12-08.

| File | Status |
|---|---|
| `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV7.md` | new; **read first**; sha256 `ee8a21adf69735d449d5907630f5f7ed9391e6e9d1c13088076c677901eea25e`; the tables at its top list every section that differs from REV6 and what each later pass changed |
| `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV6.md` | unchanged; sha256 `54d8802f036758ab857b721b46e0691ef30aed3f29b19e522ce5cf112e7e25ae`; you have not reviewed it |
| `docs/drafts/scraper_6p2/PROBE_s180e_synthetic_20261210.txt` | new; synthetic keys only; sha256 `59894acc35c97911dd37aaf1c246c2cd7853755588b9bf12101ab21ea5ccae22` |
| `docs/drafts/scraper_6p2/CHECK_s183b_REV7_20261210.md`, `PROBE_s183b_synthetic_20261210.txt` | new; Alpha's check of the earlier REV7 draft (sha256 `e353e00a…`) and its probe. Its §7 fixes are applied in REV7. sha256, in order: `56d7a383506afdb7a1d4487d2732cb511ed15dfdb70c98fe554651fdf6103279`, `88fd80cce63fe1a8253a0404d4f3a61cba390dd8adb82777604047057e4daeec` |
| `docs/exchange/from_beta/X-6P2-SCRAPER_R1_BETA_REVIEW.md` | unchanged; your R1 review |
| `scripts/stage_release.py`, `pool_contract.py`, `chapter_13_diagnostics.py`, `utils/gate_reservation.py`, `miner/dataset_authority.py`, `scripts/verify_dataset_publication.py`, `backtest_pools.py`, `agents/watcher_loop.py`, `configs/walk_forward_gate.json` | unchanged; anchors |

**Do not open any file whose name contains `CONTAINS_UNSEEN`, and do not print any draw value dated after
`2026-02-26 midday`.**

## 1. Where REV7 answers each R1 question

| R1 | Answer in REV7 |
|---|---|
| Q1 (no objection) | §2: your additions to the write transaction |
| Q2 (needs evidence) | §3.6: the four dry-run scenarios and what each report gives. **No such report exists yet:** it needs the scraper. §14 item 4 keeps the independence decision with the owner until the reports are read. Question 11 |
| Q3 | §4.3-§4.4: publish only what the physical walk reaches. §4.5: draw numbers prove a single-session date. Gates `G-ABSENT-EVERYWHERE`, `G-SAME-DATE-QUARANTINE`, `G-SINGLE-SESSION-PROVED`, `G-SINGLE-SESSION-HELD`, `G-TRANSITION-BY-NUMBER` |
| Q4 | §4.1-§4.2: check in physical order, store in canonical order, anchor on the physically-latest key |
| Q5 | §3.3: one rule per case, a collision table, interior keys resolved by the owner only. One U sub-source alone never halts on a published key; it is listed. §9.2: order. §9.6: REV5's global U gate is not in force |
| Q6 | §5.2: `check_released` inside the resolver (route A, decided by the owner 2026-12-10), which root gives the frontier, which files the content rule covers (Daily 3 real-stream data; other games and practice files are scoped out), a reader table with `backtest_pools.py:166-189` and the command-line readers, person-made roots, files whose keys cannot be read. Gates `G-RELEASE-BOUNDARY`, `G-RELEASE-PHYSICAL`, `G-RELEASE-ROOT`, `G-CANDIDATE-ROLE`, `G-READER-INVENTORY` |
| Q7 | §5.3: no values on any output path. §5.4.5: the same for sealed Chapter 13 |
| Q8 | §7: any failed required page stops the write. §7.1: named plan categories and fallback quorum |
| Q9 | §9.3: shared predicates, `G-AUTH-PARITY`, `G-AUTH-STRICTER`. §9.4: direct link and recorded chain claimed apart, manifest bytes recorded on real streams only, A1 bound to the bootstrap digest, person-made roots, wrong-lineage predecessor |
| Q10 | §9.6: every gate and mutant in force is in REV4, in §9.6, or in K3's suite; mutants 40-56 cover the gates that had none. §9.7: per-unit proof |
| Q11 (no objection) | §6, §15.2: REV5's key list, keys only, none decided |
| Q12 and Finding 1 | §10 (the runner question); the prior record |
| Findings 2, 3 | §11 (pointer snapshot mixing); §12 (staging formats and the clean tree) |

## 2. Questions

The numbers are unchanged from the earlier draft of this request. No question is withdrawn. One part of question 4 is moot and is marked
there.

Allowed answers: `NO OBJECTION` · `OBJECTION` (with Severity `LIVE` or `THEORETICAL`) · `SUGGESTION` ·
`NEEDS EVIDENCE`. **For every OBJECTION, name the realistic case on this system that goes wrong.** Nothing here
is built, so please say whether an objection must change the design or can be met by a gate at build time.

1. **R1 Q3 (§4.3-§4.5).** Do the walk, the whole-date hold and the number rule for single-session dates close
   the absent-from-every-source hole? Are §4.5's three transition cases complete?
2. **R1 Q4 (§4.1-§4.2).** Are the physical anchor and the O/lotteryextreme overlap rule sound?
3. **R1 Q5 (§3.3, §9.2).** Is any pair of conditions missing from the collision table? Can an owner-adjudicated
   interior row hide a real correction or insertion? Is listing, not halting, right when one U sub-source alone
   differs from a published record?
4. **R1 Q6 (§5.2).** (Moot: whether route B closes your explicit-staged-path case without a `miner/` edit. The owner chose route A on
   2026-12-10.) Does route A close that case? Is a reader
   missing from the table (it is a search result, not a full audit)? Can the content rule's scope let unseen Daily 3
   draws through? Does rule 2 plus the `root` line cover a person-made lineage root?
5. **R1 Q7 (§5.3, §5.4.5).** With sealed Chapter 13 added, is an output path still open? R1 says failure details
   are printed after quiet verification. Alpha reads `scripts/verify_dataset_publication.py:85` and `:274-276` as
   printing check id and description only. Which route did you see?
6. **R1 Q8 (§7, §7.1, §15.1).** Do the plan categories and the quorum rule decide every mixed-success case? Does `G-POLITE` need more
   cases for §15.1 (no retry on other 4xx, robots.txt, TLS checks, GET only)?
7. **R1 Q9 (§9.3-§9.4).** Is the release record, with the manifest bytes added, enough retained evidence for the
   recorded-chain claim? Are the root checks sufficient?
8. **R1 Q10 (§9.6-§9.7).** Is any REV7 rule without a gate, or any gate without a mutant that kills it?
9. **The landed path (§5.4, §7.1).** (a) Is it right that whole-date releases allow only the midday target to be
   sealed and counted (§5.4.3, probes A and B)? (b) Is `ERROR_MISSING` for every unsealed new key the right
   state? (c) Is treating every fetch, dry runs included, as an intake correct, and is the adoption cost stated
   correctly? (d) What else must change before `scripts/stage_release.py` may run on the real stream?
10. **Catch-up and rebuild (§5.5, §6.1).** (a) Can the catch-up, as bounded, write anything it must not? (b) Is
    the first real seal receipt a safe end for the backlog branch, with the floor lines stopping before it?
    (c) Is anything tied to row positions missing from §6.1's re-bind table?
11. **R1 Q2 (§3.6, §14 item 4).** Your position was `NEEDS EVIDENCE`. The evidence can only come from a dry run of the built scraper. Is it
    enough that §3.6 requires it before the first publication, or must something be shown before the build starts?
12. Any governing record this request missed.
