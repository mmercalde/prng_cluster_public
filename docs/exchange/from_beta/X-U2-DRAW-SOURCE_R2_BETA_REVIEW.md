# X-U2-DRAW-SOURCE · R2 · Team Beta · 2026-12-21 · Before commit

## Prior record

**1. NEW omission in the request’s prior record.** The request names REV9 but expressly did not reopen it (request:37). Its still-governing §12, lines 3058–3066 and 3070–3072, matters to stated limit 8. The source settings belong in committed scraper configuration, required before requests, with the config SHA-256 recorded locally and in the stage report. This requirement is **ALREADY RECORDED**. The override at RF:3928 concerns §§3, 4 and 7. I verified the R1 records copy of `CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV9.md` against the SHA-256 at `docs/TODO_CONSOLIDATED.md:474` (`d249f7ed…`). The absence of an existing config entry is accurate. The claim “Nothing to add elsewhere” in `READY_s515a.md:292-293` is too broad. Carry registration and prefetch validation into the caller’s checklist. This review covers the U2 interface only.

- **ALREADY RECORDED** — I repeated request:9’s search across the catalog, TB rulings, proposals, chapters, audits, TODO, BACKLOG, LEADS and exchange. Counts matched after excluding this request. I also searched tracked files for U2 callers and wait names, and docs, the owner record and supplied evidence for skip codes, earlier sightings, rows disappearing, changes in reach, failed pages and stall timing. I checked `docs/exchange/LEDGER.md:73,137,141,164`, the R1 review (especially lines 5, 61–75, 99–107), `docs/TODO_CONSOLIDATED.md:328,474`, `docs/DAILY3_CONSUMER_CONTRACT_v1.md:433-451`, REV9:767,880–882,1051–1065,1340–1345,2392–2399,2514–2515 and the proof rules at RF:2708–2713,3660. F8 already covered a missed row aging out of the official history. I found no record of the two-run loss below under the new skip rule.
- **CHANGES A RULING** — I checked the governing blocks in main’s `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF), including RF:3910–3917,3927–3928,3941–3947,3962–3965,4017–4022,4098–4104,4152–4153, against the supplied rulings. The latest reading permits O alone. Both guards and the independent wait stand. The B78/C25 update is pending as stated.
- **NEW** — R2 code, independent probes and evidence corrections below. No new ruling proposed as a condition of landing. I did not search private handoffs outside the supplied records, other machines, archives or live state.

## Snapshot and positions

Both checkouts were at `34caccf5f44b980b4e59a5b2e695005a85db8f00`. Main at first read, 16:46 PST, `git status --porcelain`

```text
?? docs/exchange/to_beta/X-U2-DRAW-SOURCE_R2_ALPHA_REVIEW_REQUEST_draw_source_round3.md
```

Review clone `/home/michael/tfm_worktrees/u2-beta-r2-20261221`, same command

```text
?? docs/drafts/u2_beta_r2_20261221/
?? tests/test_u2_attack_s491a.py
?? tests/test_u2_attack_s497a.py
?? tests/test_u2_attack_s501a.py
?? tests/test_u2_attack_s505a.py
?? tests/test_u2_attack_s507a.py
?? tests/test_u2_attack_s510a.py
?? tests/test_u2_coverage.py
?? tests/test_u2_round1_s494a.py
?? tests/test_u2_round2_s500a.py
?? tests/test_u2_round3b_s506a.py
?? tests/test_u2_round3c_s509a.py
?? tests/test_u2_round3d_s515a.py
?? tests/test_u2_rules_r3.py
?? tests/test_u2_sources.py
?? tests/test_u2_walk.py
?? tests/u2_draw_source_helpers.py
?? utils/draw_source_decide.py
```

| Question | Position | Severity |
|---|---|---|
| Q1. Read for the date | NO OBJECTION | — |
| Q2. Two waits | SUGGESTION | — |
| Q3. Setting bounds | SUGGESTION | — |
| Q4. Guards only delay | SUGGESTION | — |
| Q5. Draw numbers and anchor | NO OBJECTION | — |
| Q6. Stall notice | NO OBJECTION | — |
| Q7. Skip notice timing | NO OBJECTION | — |
| Q8. R1 findings 2 and 3 | NO OBJECTION | — |
| Q9. Simulation | SUGGESTION | — |
| Q10. First run | NO OBJECTION | — |

**No LIVE objection.** The important limit for Michael’s fix-or-limit list is a draw accepted in one run and skipped as never drawn in the next. The guards only delay within a fixed run. The delay can cost a real draw when coverage changes. I would keep both guards and test for this loss in the dry run. The actual feed’s reach is unmeasured (`RULES_u2_r3.txt:40`).

D means `utils/draw_source_decide.py` in the review clone. Test names below are relative to `tests/`. Evidence names are relative to `docs/drafts/u2_beta_r2_20261221/`. O is official, N is lottery.net, C is lotterycorner and X is lotteryextreme (D:82–88).

## Answers

**Q1.** I found no ruling 2 mismatch on an absent slot. A covering page must be live, X must be eligible and the source cannot have failed the value check for that key (D:487–528,583–611). An existing row goes to the per-key decision before the absence test, including a bad integer on a live page (D:624–625,642–643,670–676,687–701). I checked all 625 combinations of omitted, read, failed, not fetched and incomplete pages across the four sources, one second before, at and one second after 168 h. With later official rows on a separate date, all 1,875 provisional midday decisions matched the wait, all-listed-pages guard and O or N plus C/X rule. This assumes the supplied date lists describe the pages correctly.

**Q2 and Q4. A previously accepted evening can be lost.** I ran both examples below with synthetic April 2030 dates, Pacific 13:00 and 18:30, elapsed hours from April 4 midday, and an April 3 evening anchor. April 4 midday was never drawn. April 4 evening was drawn and shown only by O. O also shows both April 5 draws once due. N and C cover April 4–5 and have no April 4 rows. X is omitted. All pages are complete and read unless noted. Both stall clocks start at April 4 midday. Rule 3 stays at 24 h.

| Probe | What I measured |
|---|---|
| Q2, O’s history loses April 4 before hour 168 | At +24 h a 24 h skip appended April 4 evening. The 168 h skip held it behind midday. With O now starting April 5, at +168 h the walk reached the missing evening and waited. At +176 h it passed **both** April 4 slots, requested two skip notices and appended April 5. No page failed. |
| Q4, O’s history loses April 4 between runs | At +176 h O still showed the evening. N failed. Guard 2 held midday, the evening was `ACCEPTED`, nothing appended and `NOTHING_ADDED` period 5 was requested. Changing only N to read and silent appended the evening and both April 5 draws. On the held path at +180 h, O started April 5 and N recovered. N and C were silent for April 4. Both slots were skipped and April 5 appended. Showing the evening on N at +184 h gave `ignored_before_anchor = 1`. |

There is no early pass here. The skip clock is local to the missing slot. X and later evidence still have their own eligibility checks (D:561–567,583–584,683–701). Guard 1 follows from ruling 2. Guard 2 only vetoes a skip in the current input. The loss occurs because the next input carries stored keys and clocks but no earlier accepted, unpublished keys (D:195–205,569–589,624–625,647–653,688–705,753–755,787–805). Both runs follow the current rules. This qualifies `ATTACK_s510a.md:151-164,202-204` and is distinct from a draw first shown too late.

**Recommendation for Q2/Q4/Q9.** Include a shrinking official history in the dry-run replay. Count the intersection of earlier accepted but unpublished keys with later committed skips, keeping only keys and source coverage in the comparison. If this occurs, Michael can decide whether prior acceptance should prevent a skip. The example supplies no frequency estimate. It gives no reason to drop guard 2 or shorten the seven days.

**Q3.** I would allow independent settings and flag a shorter skip wait in configuration review. RF:4100 gives two starting values and no ordering constraint. With O showing only the evening at +6 h, a 2 h skip passed midday before the 24 h backup window opened. A first midday posting at +12 h would then be too late. The shipped 2 h test runs at +25 h relative to the missing evening (`test_u2_round3d_s515a.py:159-167`). Add the +6 h case and its twin with only X showing midday. In the twin X is marked `not read` but the key enters `dec` and holds as `OFFICIAL_NOT_YET` (D:598–599,605–607,624–625,654–657,687–689). This conservative hold matters only when skip eligibility precedes X eligibility. Also, D:395–398 rejects booleans but accepts positive `int` subclasses. I verified that distinction from “plain int” in the request. Ordinary JSON integers are unaffected.

**Q5.** The anchor is the physically latest stored key. Page validity and same-source conflicts are checked separately, with no comparison to the stored value (D:480–528,569–571,624–625). Number reads at D:613–622 feed metadata at D:263–266,644–652,676,757. Ten synthetic number variants, including invalid types, with wrong labels on the anchor and new rows, left the anchor, append and notices unchanged. U2 cannot establish what a future fetcher requests.

**Q6.** No silent empty walk found at the stipulated settings. The final prefix controls the request after cut and lineage deferral (D:704–717,738–746). With each clock taking its turn as the later one, I got no request at 48 h minus one second, then periods 0, 0, 1, 2 at 48 h, 72 h minus one second, 72 h and 96 h (D:402–408). A difference notice can coexist with the stall request. Invalid settings are a separate stopped return with no walk or notices, reproduced with zero skip wait (D:545–552). Invalid clocks raise before the walk (D:426–431). Actual delivery and deduplication remain untested.

**Q7.** Yes. A provisional skip can disappear on the next run. A later midday alone gave provisional skips but no append and no skip notice. An appended evening beyond a gap triggers one log entry and one request for that gap (D:719–737,810–823, `test_u2_attack_s510a.py:361-383`). Use the skips in the final append decision for notification. Keep deduplication separate by notice kind and key, and by period for stalls, so a prior stall cannot suppress the skip.

**Q8.** Both R1 mechanisms are moot and their replacement cases pass. O’s disagreement survives even behind a gap (D:647–653,731–735, `test_u2_rules_r3.py:86-108`). Outside O’s reach X alone held the evening, while O alone sufficed on a covered date (D:576–584,658–676, `test_u2_rules_r3.py:426-446`). R1 F4 and Q11 now exercise the named exception codes and paired integer paths with a positive control (`test_u2_coverage.py:174-237,240-279`).

**Q9.** The counts reproduce. I inferred seeds 1–8 from the result indices and replayed `hunt/hunt.py:27-127` with each saved setting. Every world matched the corresponding parsed JSON record, including the pending lists. Across the six seven-day settings, 16,748 drawn slots comprise 14,903 stored real draws, 1,844 still pending and one behind the anchor. Four stored phantoms are separate. The loss was `hunt/r/res_1.json[119]`, April 11 midday, 175.5 h, zero sites ever showing it. Both checks at `hunt/hunt.py:74-87` had zero violations. The two 24 h settings lost 19 of 2,789 and 14 of 2,780. All 33 appeared after the pass, first shown at 27.53–38.06 h rounded to hundredths.

These are end-of-simulation counts across different worlds. Pending draws have no final outcome. The settings are unpaired, so the table does not isolate a causal loss rate. Every site retains each posted row, coverage grows and failed pages are explicitly listed (`hunt/hunt.py:32-43,55-69`). That excludes the Q2/Q4 histories. The harness selects O if the row exists anywhere in the generated history, even if unavailable this run, and otherwise N. The raw results include `wrong_stored`, omitted from the printed summary (`hunt/hunt.py:88-95,117-138`, `READY_s517a.md:72-77`). The counts support a claim about keys only.

**Q10.** Hold and tell. With the synthetic February 26, 2026 midday anchor and both next-day rows on O, no page for February 26 produced a stop on that evening and all four source statuses `not read`. N alone changed its status to `no row` and still held. At 48 h and 72 h the held cases requested periods 0 and 1. Silent N+C coverage of February 26 passed the evening and appended February 27 without a new lineage (D:605–611,628–638,697–716,740–746,795–799). The stop key and source statuses already tell U4 where to look. Include the inherited date in coverage for the missing evening. No anchor-row lookup or new notice is needed.

## Other findings and recorded limits

**2. NEW evidence correction — the seven-day wait is a minimum.** Of 1,055 skips crossed by simulated appends in `hunt/r/res_1.json` through `res_6.json`, 285 took longer than 172 h, with a maximum of 222 h. The “plus up to one run” bound in request:158 and `READY_s515a.md:266-272` applies only if all other tests and the cut permit progress at the next run. A failed covering page or absent quorum can hold indefinitely. The five or six notices are an estimate. The harness counts requests on each poll, including repeats within one period (`hunt/hunt.py:79-85,120`). It does not count distinct delivered notices per gap.

**3. NEW evidence correction — earliest comparison loss.** `READY_s515a.md:218-219` gives 27.5 h as the earliest pass among losses. `hunt/r/res_7.json[35].lost[0]` gives 26 h for April 9 evening, first shown about 32.77 h later than the draw. The counts and rounded first-show range stand.

**ALREADY RECORDED — remaining limits.** N3 needs silence only from the qualifying sources and no visible row on any other live page. I passed a missing midday with O alone covering it, N’s row misfiled on the following date and C/X absent (D:504–505,527–528,697–701). “Every other source” in request:156 overstates the requirement. Limits 2, 4 and 5 require an actual append past the gap and all guards. A late row counts only if it survives page checks (D:723–725,753–754). The phantom, page failure, difference, clock and timing limits in `READY_s509a.md:337-349` stand. A listed failure code on an otherwise OK or unfetched unit is still ignored (D:455–457,493–498, `test_u2_attack_s501a.py:179-184`). Limit 8 is covered in finding 1. D:185–192,374–398 supplies a required field and validation. No caller-level registration was demonstrated.

## Checks and boundaries

All 17 file hashes matched request:67–83. All 14 entries in `SHA256SUMS_lead` verified, with no self-entry. The hunt files are outside that manifest. I rechecked the hashes of both scripts and all eight result files after replay. The request SHA-256 was `e5ae7d444ff1feb9aba95fb0d74535b09908c63e916848da6ea21f2c8b6b0877`.

I activated `~/venvs/torch` and ran the 15 files separately from an isolated copy in `/tmp`, with bytecode, plugin autoload and pytest caching disabled. Early collection attempts lacked transitive imports in my temporary copy. After adding the unchanged dependencies, **459 passed, no xfails**, matching all 15 counts at request:126. I also ran the synthetic probes above, aggregated all eight result sets and replayed 1,200 worlds. I read the mutant table and checked the guard 1 implication by inspection. Independent replay using the original mutant runner was **UNAVAILABLE** in the supplied records. No live data, external fetch, pipeline, worker, ledger, notice file or remote host was used. These checks do not replace the owner’s landing proof.
