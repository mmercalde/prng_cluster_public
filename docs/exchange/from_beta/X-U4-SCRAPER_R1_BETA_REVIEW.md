# X-U4-SCRAPER · R1 · Beta before-commit review · 2026-12-24

## Prior record

**Finding 1 — NEW conflict with the December 21 append-only ruling.** The request cites the December 10–11 rules and the 10b crosswalk but misses the controlling instruction for Q1 and Q2. Michael approved the replacement source rules at 11:49 AM on December 21 (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:3897–3904,3910–3911,3928`, below **RF**). Rule 1 says “Stored draws are never rechecked against any site and never rewritten.” The supplied copy says the same (`R/rev9/RULES_u2_r3.txt:18–19,77–78`). The crosswalk supersedes the old source rules and requires keeping a record after release (`R/rev10b/CHANGES.md:7,56,83`). U4 compares fresh sightings with stored values even on ordinary overlapping pages. The comparison is documented at `R/r4/READY_U4_r4.md:186`. Its conflict with rule 1 is the new finding.

- **Searches run.** Repeated the request’s seven `git grep -ilE` searches at HEAD over its catalog, rulings, proposals, chapters, audits, TODO, backlog, leads and exchange paths. Counts in request order matched 22, 0, 0, 0, 0, 20, 2. Also searched tracked `docs/`, RF and the supplied rules, crosswalk, READY and attacks for stored draws, rechecks, release, disagreement records, notice failures, B209 and open intents. Checked the learning-loop section of `CLAUDE.md:43–78`.
- **ALREADY RECORDED.** A1 and G1 are limits 20–21 (`R/r4/READY_U4_r4.md:142–155`). The December 21 rule also appears in `docs/exchange/to_beta/X-U2-DRAW-SOURCE_R2_ALPHA_REVIEW_REQUEST_draw_source_round3.md:111`. B205 and B209 are at `docs/TODO_CONSOLIDATED.md:482,485`. **CHANGES A RULING** — none proposed.
- **Not searched.** Other hosts, private repos, live operational files and original pages. Full REV10 and the missing cell endings were **UNAVAILABLE**. I used the supplied 10b text where it changes REV9.

## Review snapshot

Main and `~/tfm_worktrees/u4-beta-r1-20261223` both read `53e23ae6ef0d7b1228d9c65637e6bc8055102b7e`. Code anchors refer to the applied clone. `R/` is its `docs/drafts/u4_scraper_beta_r1_20261223/`. Initial `git status --porcelain` on main and then in the clone was

```text
?? docs/exchange/to_beta/X-U4-SCRAPER_R1_ALPHA_REVIEW_REQUEST_draw_scraper.md
```

```text
 M daily3_scraper.py
?? configs/scraper_6p2.json
?? docs/drafts/u4_scraper_beta_r1_20261223/
?? docs/scraper_6p2/
?? tests/scraper_u4_mutants.py
?? tests/test_scraper_u4.py
?? utils/scraper_config.py
?? utils/scraper_evidence.py
?? utils/scraper_guards.py
?? utils/scraper_sources.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Released draw marked “no row” | OBJECTION | LIVE — An ordinary overlapping fetch rechecks stored draws against sites in violation of rule 1 and can append an unsupported absence to the retained record. |
| Q2 · Damaged source field | SUGGESTION | — |
| Q3 · Continue and log locally | NO OBJECTION | — |
| Q4 · Older intent through an empty read | NO OBJECTION | — |

### Q1 — Fix before landing

Alpha’s earlier attack applied REV9’s changed-row rule across release (`R/attack2/ATTACK_s720a.md:48–51`, REV9:831–833,2750). I read the later rule as requiring retention without reverification. U2 restricts decisions to keys beyond the anchor (`utils/draw_source_decide.py:624–625`). U4 then selects records outside those decisions, passes the released value to `words_now` and classifies site values against it (`daily3_scraper.py:122–128,150–163,384–394,628`, `utils/scraper_evidence.py:137–153`). No extra request or dataset rewrite is needed to trigger this.

I staged and released four synthetic disagreements, then offered two new draws. A spy saw four calls with the corresponding stored values even with unchanged old rows. When the backup corrected its row, March 4 midday gained an “agrees” line. When the backup started at March 4 evening, or ended on March 3, it gained “no row”. Each run handed over two new draws. The backup’s configured start bypasses the oldest-sighting check (`utils/scraper_config.py:117–120`, `utils/scraper_sources.py:241–244,284–290`, `utils/scraper_evidence.py:148–152,172–191`). Real page behavior remains unknown. The comparison itself needs no shrinking page.

**Smallest change.** Exclude keys in `stored` before the old-record comparison at `daily3_scraper.py:386–394`. Preserve the files, pending notice retries and processing of undecided draws. No page setting disables this comparison. Change the post-release test at `tests/test_scraper_u4.py:1860–1900` to check unchanged record bytes and zero stored-key comparisons even when a row changes, disappears or returns. Keep the pre-release case at `tests/test_scraper_u4.py:735–749`. In a paired in-memory check I filtered only stored keys from `recorded_keys`. All three changed-page cases then had zero comparisons, unchanged old bytes, four requests, four total notices and two new draws handed over. No source file was edited.

### Q2 — Limit on its own, covered for released draws by Q1

I reproduced both list and object cases twice each. Every damaged run made four requests, exited 4 and produced no hand-over, candidate, version or run report. Both controls exited 0 and handed over two draws each. A stage report precedes the fault. The run report is separate (`daily3_scraper.py:526–538,623–632,758–763`).

`_last_shown` uses the decoded source as a dictionary key outside its exception handler (`utils/scraper_evidence.py:107–119,165–171`). U4 writes fixed string sources (`utils/draw_source_decide.py:82–86`, `utils/scraper_evidence.py:172–175`). I found no normal writer path to the injected shape. With the Q1 filter alone the damaged-list case exited 0, handed over two draws and wrote its run report. No separate pre-landing repair for this trigger. For records still in use, I suggest checking the source against the known strings before lookup and routing malformed evidence through the existing `RECORD_NOT_WRITTEN` path (`daily3_scraper.py:353–361`). Preserve the original bytes.

### Q3 — Continue the draw and use U4’s log

The service invokes U4 directly (`docs/scraper_6p2/daily3scraper.service.txt:9–15`). U4 owns the failed operation and the retry. Its mode-specific `scraper_errors.jsonl` is the appropriate log under the advisor’s instruction. The failure carries a fixed code, notice identity and target. An otherwise successful run returns 5. Refusal and wait retain their own codes (`daily3_scraper.py:50–58,172–176,226–235,271–290,340–351,649–653,694–698`).

I made the notice destination a directory in each mode. Each returned 5 with four local errors and zero in the other mode. Stage handed over all four draws. After recovery, two runs left exactly four notices in each respective test. The suite also covers failure of the error log itself (`tests/test_scraper_u4.py:1510–1538,1577–1584`). The blocking lock remains limit 1 (`utils/owner_notice.py:1505–1514`). A blocked call has yet to report a write failure.

**Existing landing dependency omitted from the request.** RF:5641 and `docs/TODO_CONSOLIDATED.md:485` put B209 before U4 wiring. This diff already calls that writer (`daily3_scraper.py:274–276`, `utils/scraper_guards.py:162–164,506–509`). B209 is recorded open at this base and absent from the ten-file package. Carry that order into landing. Review of B209 itself was **UNAVAILABLE** here.

### Q4 — Preserve the earlier time when no eligible key was seen

REV9:2392–2397,2401–2406 and `R/rev10b/CHANGES.md:40,75–76` distinguish a failed page from an aborted intake. Returning an empty list normally would resolve every adopted intent (`pool_contract.py:815–824`). U4 keeps them open when a prior one exists, completes reporting, and closes a lone empty run’s own intent (`daily3_scraper.py:424–432,457–472`, `utils/scraper_sources.py:294–302`, `tests/test_scraper_u4.py:1412–1435`).

In my abort → two all-timeout runs → recovery check, open counts were 1 → 2 → 3 → 0. Both empty runs reported OK with the older intent retained. All eight keys inherited the first time. This can conservatively exclude a seal at or after that cutoff (`pool_contract.py:1288–1296`). “Never later” applies to keys shown on recovery. A partial read can still resolve the intent without showing a particular key, as recorded in limit 15 (`R/r4/READY_U4_r4.md:134`).

## Verification boundary

Matched SHA-256 for all ten files, all 22 listed evidence files and the supplied rule copy. Activated `~/venvs/torch`, used a code-only `git archive HEAD` under `/tmp` plus `package_s722a.diff`, and rechecked the ten hashes. After including the archive’s import dependencies, `python tests/test_scraper_u4.py` passed 145/145. Ran `R/r4/probe_q2_s737a.py` and the paired synthetic checks above using the fixture transport and stand-in stager (`tests/test_scraper_u4.py:157–175,182–199,222–252`). Read the attack results without rerunning the mutant campaigns or shipped-safety sweep. No network, real operational data, pipeline or timer was used. This is a nonbinding review of the partial package.
