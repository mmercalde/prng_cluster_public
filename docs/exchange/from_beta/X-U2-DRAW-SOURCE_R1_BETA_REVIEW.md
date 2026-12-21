# X-U2-DRAW-SOURCE · R1 · Team Beta · 2026-12-21 · Before commit

## Prior record

**Finding 1 — governing references missing from the prior-record list.** Q3 mentions “contract §9 MUST 5” but the list never identifies `docs/DAILY3_CONSUMER_CONTRACT_v1.md:433-443`. It governs the integer shape, including zero. The list also omits the specific proof ruling in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:2708-2713,3660` (RF below). Targeted proof remains the landing gate and READY must carry the unit's gate run and mutant table. Both rules are **ALREADY RECORDED**. The omission is **NEW** and changes neither rule.

I repeated the request's pattern at lines 24–38 across the catalog, TB rulings and requests, proposals, chapters, audits, TODO, backlog, leads and exchange. Counts matched with the request itself as the extra exchange hit. Tracked-name search for `draw_source_decide|test_u2_` found no caller. I also searched docs and the supplied records for join disagreements, fallback quorum, failed-page sightings, notice codes, masked refusals and manifest self-hashes.

- **ALREADY RECORDED** — `docs/TODO_CONSOLIDATED.md:328,473` (B78, C25), `docs/exchange/LEDGER.md:73,137,141`, `from_beta/X-6P2-SCRAPER_R3_BETA_REVIEW.md:51-57`, `DEFERRED.md:46`. I checked the supplied REV9 sections on source decisions, numbering, output, coverage, precedence and gates. `governing/STATUS_s419a.md:87-93` records N1–N7. Their incorporation remains outstanding under RF:2474. I found no change there to U2's voting rules.
- **ALREADY RECORDED** — RF:2521,3660,3714-3716,3806,3851-3853 and the supplied READY and ATTACK records. Keep B192 before U4 calls the helper, ship s501a's tests, retain the named limits and revisit points 3, 4 and 9 after dry runs. B192's number comes from the request, not the checked-out master list.
- **NEW** — the code review, two decision failures below, five masked exception cases and the manifest discrepancy. **CHANGES A RULING** — none. Under RF:3806 I recommend separate rows for the two LIVE findings. Michael decides their disposition.
- I did not search other machines, private archives or live data. The original `READY_U2.md`, round-1 implementation, round-only diff, differential generators and mutant runners were **UNAVAILABLE** in the supplied records. I could not independently check the full text of the numbered round-0 choices or replay those comparisons.

## Snapshot and positions

Both checkouts were at `590a7cb6a73610d19606d907b051caacc911f8b6`. Main at first read, 11:16 PST, `git status --porcelain` gave

```text
?? docs/exchange/to_beta/X-U2-DRAW-SOURCE_R1_ALPHA_REVIEW_REQUEST_draw_source_decide.md
```

Review clone `/home/michael/tfm_worktrees/u2-beta-r1-20261221`, same command

```text
?? docs/drafts/u2_beta_r1_20261221/
?? tests/test_u2_attack_s491a.py
?? tests/test_u2_attack_s497a.py
?? tests/test_u2_attack_s501a.py
?? tests/test_u2_coverage.py
?? tests/test_u2_halts.py
?? tests/test_u2_round1_s494a.py
?? tests/test_u2_round2_s500a.py
?? tests/test_u2_sources.py
?? tests/test_u2_walk.py
?? tests/u2_draw_source_helpers.py
?? utils/draw_source_decide.py
```

**Two LIVE objections hold the package in Beta's review.** Both concern the full U2 decision, irrespective of which round introduced them. I saw wrong return values on synthetic inputs. No dataset was written.

| Question | Position | Severity |
|---|---|---|
| Q1. Round-2 delta on valid inputs | NO OBJECTION | — |
| Q2. Clock and fixture | NO OBJECTION | — |
| Q3. Shape and self-conflict | NO OBJECTION | — |
| Q4. Failure codes | SUGGESTION | — |
| Q5. Huge integers | NO OBJECTION | — |
| Q6. Stop reports and notices | SUGGESTION | — |
| Q7. Unfetched units and dates | NO OBJECTION | — |
| Q8. Non-voting rows | SUGGESTION | — |
| Q9. K4 and K14 | SUGGESTION | — |
| Q10. B192 | SUGGESTION | — |
| Q11. Leak gate | NEEDS EVIDENCE | — |
| Additional finding 2. Join disagreement | OBJECTION | LIVE — A disagreement on the first whole official date disappears, so an ordinary catch-up can offer an earlier date for append without the required halt or notice. |
| Additional finding 3. Catch-up fallback | OBJECTION | LIVE — When one history page fails and the other lacks a join session, U2 credits the official site as the missing history vote and returns a successful run. |

In the anchors below, D means `utils/draw_source_decide.py` in the clone, test filenames are under `tests/`, and REV9 means `docs/drafts/u2_beta_r1_20261221/governing/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV9.md`.

## Decision findings

### 2. The second evaluation erases an official disagreement

REV9:761-762,805-806,898,2521,2745 requires a halt, no staging and a notice even with an earlier hole. D:1089-1095 identifies the difference. A rejected join key triggers another evaluation at D:1258-1274. D:1019-1023,1041-1043 now returns `MODE_JOIN_UNPROVEN` before comparing values. D:1333-1357,1373-1377 builds the halt and notices from only the replacement decisions.

**Reproduced.** Use `_join_specs([M(5), E(5), M(6), E(6)])` from `test_u2_sources.py:330-341` with `make(s, mode=NULL_MODE)`. The unchanged control proves the join and returns six keys. Change only `s[NET][M(5)] = (val(M(5), "other"), None)`. Result was `OK`, no primary code, no notice, join unproven and both March 4 keys in `append_stored`. Changing only lotterycorner at E(5) did the same. With an earlier missing NET row at M(4) and dissent at E(5), the append was empty but the halt and notice were still missing. The fixed-mode catch-up test at `test_u2_sources.py:220-224` does not exercise that second pass (`u2_draw_source_helpers.py:66-73,111-113`).

Preserve the actual disagreement and source words independently of the join hold. Test both sessions and both cross-checks with and without an earlier gap. Require `HALTED`, `OFFICIAL_DISAGREE`, an empty append, no resolution and one record-required notice per affected key. Keep the agreed join and the explicit U-split exception at `test_u2_sources.py:344-353` as controls.

### 3. The catch-up fallback can pass without two history votes

REV9:731-743,2335-2338,2364-2374 requires the original quorum for each fallback key. O may confirm a catch-up key but cannot replace a history site. D:751-774 counts O in a generic two-vote total. D:789-794,820-823 then records successful replacement. The later key decision still holds the deficient key (D:1104-1112). Coverage success and key acceptance are different decisions here.

**Reproduced.** Use the same helper with O covering only M(5) and E(5). Remove both March 6 keys from every source, empty CORNER, mark it failed, name `"u_" + EXT` as its fallback, and pass March 4–5 as `dates` with `NULL_MODE`. With NET complete the four keys pass. Delete just `s[NET][E(5)]`. U2 still returns `OK`, `replaced_by:u_lotteryextreme` and both March 4 keys. The disputed point is the successful intake and earlier append, not an append of E(5). The existing negative case removes O too (`test_u2_coverage.py:49-57`).

Require NET and one eligible U vote in catch-up, with no dissent. Expect `STOPPED`, `FALLBACK_QUORUM` and an empty append for the missing-NET case. Preserve the owner's current-mode O-late exception (REV9:2357-2362,2371-2372). U4's handling of an open intent is outside this test.

## Answers

**Q1.** The evidence supports the narrow regression claim for the tested domain. D:416-424,557-572,798-799,1364-1370 matches the four described changes. Use finite representable clocks, valid draw integers and absent or recognized failure codes. In particular `""` is outside that comparison. I read the 6,000 equal reports and the second comparison of 7,353 equal, 646 clock refusals and one twin stop in `READY_s500a.md:84` and `ATTACK_s501a.md:107-118`. This gives useful regression evidence. The exact historical diff remains unverified. Agreement between versions cannot establish compliance with REV9.

**Q2.** Keep `request_time <= now` for each `ok` page. Sample the same clock after the final fetch. A separate finish time adds no decision here. Future rows still use their own page time (D:23-24,557-567,680-687), and the intake start has a separate purpose (REV9:2343-2346). The F8 correction preserves an overdue case, and the exact threshold and repeat remain tested separately (`test_u2_sources.py:153-157,302-315`, `test_u2_round2_s500a.py:39-49`).

**Q3.** Keep the exact plain-int test, inclusive of 0 and 999 (D:427-432,1364-1367 and finding 1). Type-strict self-conflict alone misses a lone invalid row and two identically malformed rows. Reserve `SOURCE_CONFLICT` for contradictory values. Early malformed-row classification can complement the last check (D:637-643,688-701, REV9:2514-2516).

**Q4.** Keep the six codes for failed units, with `None` defaulting to `SOURCE_FETCH_FAILED`. Reject empty and free text. Validate all statuses, preferably requiring `None` on both `ok` and `not_fetched`. Derive `NOT_FETCHED` from status. The current check also admits irrelevant failure codes on both statuses (D:520-524,568-572,673-677,806-808, `test_u2_attack_s501a.py:199-215`). This is recorded NIT-2.

**Q5.** The existing field-specific refusal codes suffice. Describe an enormous integer as outside the supported clock range. It is mathematically finite. D:416-424,540-541,559-562 catches the conversion overflow.

**Q6.** Keep the affected keys and report for diagnosis. Clear actionable notices on a stopped decision or make U4 explicitly ignore them. D:1368-1405,1463-1488 suppresses append and resolutions but returns late requests, as pinned at `test_u2_attack_s497a.py:210-218`. REV9:2313-2318,2419-2422 permits no notice write from a failed run. The separate pre-intent check remains available. No U4 write was observed.

**Q7.** Keep a required unread unit representable and stop even with a named fallback. An omitted unit would conceal missing work. Keep whole-input refusal when a valid key contradicts the caller's declared coverage. Such dates drive both fallback and absence reporting (D:580-591,779-790,804-808,829-834,919-925). A malformed page discovered during parsing is a unit failure under REV9:2514-2516. Finding 3 concerns a fetched unit that failed.

**Q8.** Retain the conservative limit for this package. It can block an otherwise accepted F7 key and a current key with an unused EXT row (`test_u2_attack_s497a.py:187-207`, D:1044-1069,1364-1370). For a later change, validate malformed rows per unit before coverage and keep the final check across every live page that can supply the appended value. Narrowing to a single representative per source would reopen the twin gap. Any exclusion needs a test proving the excluded row cannot supply the append.

**Q9.** Keep separate seen sets. The two permissions have different predicates (REV9:850-859,901-918, D:594-612,1044-1052,1222-1229,1312-1325). I put the same NET entry for E(4) in both lists. The current-mode F7 result and two-key append matched F7 alone. Pin that and the converse where adjudication alone cannot set aside dissent. Pin K14 too. With required NET unread, O and CORNER supplied E(3), M(4), E(4). The stop retained exactly those keys and appended nothing (D:898-904,913-925). They are diagnostic only on this path (REV9:2401-2404).

**Q10.** For B192, validate finite `now` and either `None` or a finite last good request no later than `now`, before any early return. Refuse invalid evidence with the existing clock codes. A valid successful request after the scheduled draw suppresses `PAGE_FAILED`. A future request cannot establish success or failure. Keep equality with the scheduled time distinct from a request after it (REV9:811-814, D:497-515). I reproduced the three expected failures at `test_u2_attack_s501a.py:100-119`. This remains the separate owner-ordered row.

**Q11.** The marker is useful but insufficient. `u2_draw_source_helpers.py:36-43` generates integers, so both `SYN` checks are vacuous (`test_u2_walk.py:132-134`, `test_u2_sources.py:214-217`). All six marker runs at `test_u2_coverage.py:161-210` returned zero append keys, three stopped and three halted. I independently changed all synthetic values by 337 modulo 1000 while preserving equality relations. Reports, decision repr and notice repr matched for a six-key append, a join-number failure and a disagreement. Keep paired valid-integer tests and assert the intended path. The wider surface captures and positive controls at REV9:1342-1351,2681,2953 remain for the units that print.

## Other findings and status

**4. NEW — five exception checks hit the clock first.** In `test_u2_coverage.py:213-219,230,240-254` the normal unit uses a 2030 request with `now=1.0`. Cases 8 and 15–18 all gave `BAD_REQUEST_TIME` at D:563-567. Changing only their clock to `sched(E(4)) + 600` yielded `DUPLICATE_UNIT`, `BAD_OWNER_ENTRY` twice, `BAD_CATCHUP_ENTRY` and `BAD_PROVENANCE`. Assert the expected code alongside marker absence. This is a coverage gap. I did not observe a draw value leaking.

**5. NEW — record manifest.** All 11 package hashes and all six record payloads matched. `SHA256SUMS_lead:7` lists itself. The request's `e727a259…` hashes lines 1–6. The delivered file hashes to `50ffea252f3bb4a50d67f11b91ad0cb974e9cd912c7976887e3c584b102a0dda`. Only the self-entry fails `sha256sum -c`. Keep the manifest's digest separately. This concerns the record, outside the package.

**Recorded limits need two qualifications.** D:25-28 and `READY_s500a.md:134` overstate interior coverage. With the same optional incomplete page and a valid interior M(2), status `ok` gave the insertion halt, but explicit `failed` skipped the row, omitted M(2) from sightings and allowed two append keys (D:673-687,942-943,1312-1319). `test_u2_attack_s491a.py:322-328` covers the former. U4 needs to distinguish a parsed page losing its vote from a page with no usable sightings. Also, “all fail closed” at request:130 holds for the cited list error, not every non-text ID. Optional IDs `72` and `None` both returned `OK` with two append keys (D:546-548,658,800-803). Constrain caller-generated IDs and notice codes. A synthetic arbitrary open-notice code also reached the report through D:624-629,1399-1405,342. That probe used metadata, not a draw field.

## Checks run

I activated `~/venvs/torch`, ran all nine suites separately from a temporary directory with Python bytecode, pytest cache, plugin autoload and conftest discovery disabled, and ran the synthetic probes above there. **332 passed, 5 xfailed**. Walk 21, sources 25, halts 20, coverage 14, s491a 36, s494a 97, s497a 37 plus 2 xfailed, s500a 43, s501a 39 plus 3 xfailed. The two s497a cases are the recorded ID and entry-list limits. No pipeline, fetcher, live file, ledger or remote machine was used. These checks do not constitute the landing proof.
