## Prior record

1. **ALREADY RECORDED · Finding 1, governing record omitted from the R3 search.** The owner explicitly covers missing files **when another record shows a seal**. See `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_54.md:9` and RF:393–396. This matters to Q2–Q4. R1's no-evidence exception (`docs/exchange/from_beta/X-B133-SEAL-DAMAGE_R1_BETA_REVIEW.md:48`) describes the first read in the example below. By the second loss there is a checked grade. RF:212–215,2699–2704 require notice and distinguish a standing grade from an exclusion. RF means main's `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`.
2. **ALREADY RECORDED.** Repeated the request's six searches in scope S, excluding the incoming request. Counts in order were 12, 7, 3, 6, 3 and 0. Checked `docs/TODO_CONSOLIDATED.md:383,429`, both earlier reviews, `docs/exchange/LEDGER.md:162–163`, `docs/exchange/DEFERRED.md:58`, RF:3615–3626,3711–3713,3774–3778 and the package's READY and ATTACK sections. The refused ledger entry, R2 acceptance, deferred bounds and malformed records, F1, F3, notice retries and B179 are status.
3. **NEW.** Searched wider docs including rulings, proposals, chapter audits, TODO, exchange and the package for missing alongside a standing grade, second loss, unreadable releases, suppressed or stale notices and other versions. Searched Python callers for `grade_sealed_ledger`. New measurements cover two silent losses, two ways into F1, the later V3 decision and surviving test mutations. **CHANGES A RULING** — none.

I did not search rigs, archives, remotes, private repositories or real run data.

# X-B133-SEAL-DAMAGE · R3 · Beta review · 2026-12-21 PST

Before commit, rounds 5, 5b and 5c only. Both checkouts were at `d3380fb9b0de64cd3b1e32812701b5c2033a8462`. Main's `git status --porcelain` at first read was

```text
?? docs/exchange/to_beta/X-B133-SEAL-DAMAGE_R3_ALPHA_REVIEW_REQUEST_round5.md
```

Review clone `/home/michael/tfm_worktrees/b133-beta-r3-20261221` at first read

```text
 M chapter_13_diagnostics.py
 M pool_contract.py
 M scripts/stage_release.py
 M tests/test_c13_audit_result_g.py
 M tests/test_grading_code_gates.py
 M tests/test_stage_release_k3.py
?? docs/drafts/b133_beta_r3_20261221/
?? tests/test_attack_s474a.py
?? tests/test_attack_s490a.py
?? tests/test_attack_s495a.py
?? tests/test_attack_s503a.py
?? tests/test_seal_damaged_b133.py
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Counts during read errors | NO OBJECTION | — |
| Q2 · Accuracy and delivery of notices | OBJECTION | LIVE — A lost receipt can go unreported through a successful release even when the grade file proves the seal was checked and the notice file is writable. |
| Q3 · Cross-version rule and MW2 | SUGGESTION | — |
| Q4 · Target-level guard | NO OBJECTION | — |
| Q5 · Missing identity | NO OBJECTION | — |
| Q6 · F1 | NO OBJECTION | — |
| Q7 · Tests | SUGGESTION | — |
| Q8 · Other holds | NO OBJECTION | — |

**Q2 is my only LIVE objection.** I recommend a separate row for Michael's decision under RF:3777. There is no request for round 5d. I found no count after a confirmed exclusion in the tested sequences.

Code references below are in the review clone. PC is `pool_contract.py`, C13 is `chapter_13_diagnostics.py`, K3 is `scripts/stage_release.py`, SD is `tests/test_seal_damaged_b133.py`. A, X, Y and Z are `tests/test_attack_s474a.py`, `tests/test_attack_s490a.py`, `tests/test_attack_s495a.py` and `tests/test_attack_s503a.py` respectively.

## Q2 · Two ways to lose the only notice

**1. A missing decision survives new evidence.** I combined SD47's missing seal pair with SD48's alternate version, moving release to the end (SD:2308–2324,2378–2400). I also reproduced it with both files present throughout.

1. Grade and release a first hit. Seal the next draw as in A:329–340. Temporarily leave just the first line in each synthetic file, stage and grade the candidate V2. It gets `ERROR_MISSING`.
2. Put both second lines back. Grade the same rows on V3 (SD:1564–1575). V3 gets a checked `GRADED_HIT`. Remove only receipt 2. Grade V2 again.
3. V2 still reports `ERROR_MISSING`. Both due flags are false. The history shows two graded, two hits, zero damaged. The grader returned empty lists for new grades, file damage, after-final entries and notice failures. It wrote zero notices.
4. K3 returned 0. Both phases listed the second draw under `not_counted` as `ERROR_MISSING`. After receipt 2 returned, both pointer reads counted just the first draw. **No notice ever named the second draw.** No grade, identity, timestamp or release line was edited.

The grader detects the missing receipt and damaged pin (PC:1370–1388,1441–1450). A standing hit sends that evidence to the after-final list and skips the damage grade. V2's old missing decision then removes the entry (PC:1817–1820,2174–2182). K3 accepts missing without writing a notice (K3:390–392,448–459,512–536). Unlike SD48's damaged V2, missing has no earlier damage notice to rely on.

**2. A temporary read failure can also hide the loss on one version.** I kept the first release intact, graded the second hit normally, removed only receipt 2 and made the release file mode 000 for one regrade. C13 reported the release read error. The grader returned no damage, notice or notice failure in the fields above. I restored read permission, released successfully, then put receipt 2 back. Both hits stood on reread with zero notices. With permission throughout, or a readable regrade while receipt 2 was still gone, I got exactly one after-final notice.

Round 5 extends the error hold to ordinary checked hits (PC:1763–1776). The filter at PC:1795–1799 discards the observation before delivery. Only damage grades feed the durable retry path (PC:1862–1888). This differs from the recorded failed-write case in R2:89. Here no write was attempted. SD44(b) starts with an earlier damage grade and checks suppression during the fault (SD:2145–2166).

**Recommendation.** Preserve the observed loss separately from any claim about counting. Report the affected key and evidence even when the count is unsettled. For the missing case, require a damage disposition and notice before release once the checked grade proves the seal existed. Keep both sequences as end-to-end checks, including recovery before another grade call. Neither case warrants saying a held hit counts.

## Q1 · Read failures and recovery

SD46–47 and X03–05 passed for permission denial, an undecodable closed line, a directory, a retryable grade and the legacy report (SD:2254–2339, X:133–233). SD43's later draw counted normally (SD:2080–2110). I also injected an I/O error on the release file's byte read with an existing **miss**. The excluded miss and an ordinary miss in a separate control both gave zero across the three summaries and streak, both flags false, grade bytes unchanged. After recovery only the ordinary miss returned, with one consecutive miss and no new count.

PC:1720–1731,1763–1776,1821–1830,1900–1917 mask existing grades in both lists and withhold new line grades. C13:277–324,376–384 uses those lists for the due answer, predictions, totals and streak. This conclusion assumes retained grade evidence and the recorded clock bounds. Absence, skipped tails, unrecognized schema or phase, and a misleading time bound are distinct from a reported read failure (PC:457–467,1972–1996,2014–2045). The tests do not exhaust those cases. The earlier deferrals stand.

## Q3 and Q4 · What the guard proves

**Q3.** Keep the distinction between retryable and final lines. I found no way for another final line to govern beside the standing grade in an intact history produced by this writer. The lock spans the history read and append. The first slot is pinned across versions, a final line and hash are skipped, and replacement bytes or a second line for that key cannot take the slot (PC:1691–1713,1787–1794,1855–1856,1347–1373,1403–1419,2099–2110). Z02 returned `ERROR_SEAL_UNPROVEN` on line 1 in all three cases. Z01's constructed final line on line 2 correctly suppressed the notice (Z:89–108,131–163). The test for permission to claim a standing grade is insufficient as a test of whether the loss was reported. Separate those decisions as in Q2.

**Q4.** Yes. Both target outcomes have a null ledger line (PC:1451–1463). When either governs, it fails PC:2180–2182. Z01 directly checks both. Q2 reaches missing through the grader as well. The guard works exactly as written. Its consequence for delivery is the Q2 objection.

## Q5 · Identity

I found no live writer of either null. C13:238–253 passes a resolved pointer. `miner/dataset_authority.py:507–528,571–593,629–635,654–663` checks the name and digest and returns the verified identity. PC:1058–1059 writes both fields. SD50 edits the version id by hand. Z03 edits both digest copies so the equality at PC:2074–2079 still holds (SD:2469–2484, Z:168–189). I reproduced the stated limits of no notice for a null id and a null digest on both outputs for Z03.

## Q6 and the accuracy part of Q2 · When a notice goes stale

SD48 gave one ordinary V2 damage notice for loss before release and ordinary V2 and V3 notices for loss after release (SD:2393–2418). I found no false claim **when issued** or contrary release of that same version with intact identities. PC:2147–2156,2174–2182 checks the standing version and PC:1880–1888,1918–1924 uses its identity.

**Two additional F1 sequences work today.** Start X:86–101 with V2 damaged. Use a fourth pointer V4 (Y:44–55). After the second loss, grade only V4, then release V2. In the 5b case V4 has no grade. In the 5c case give V4 a retryable grade with an empty outcome log before V3 earns its hit, as in Y:172–184. Both produce the V3 notice and K3 exits 0 on V2. The latter also worked with a V3 miss. No future change to B179 is needed because V2 already has a damage decision. MB86 and MB89 respectively removed the notice in these probes (SD:352–355,367–369).

**The answer changes on the next V3 read.** In both variants and X01/X02, SD's disagreement checker returned an empty list immediately after release. With the receipt still gone, rereading V3 wrote V3's own `ERROR_SEAL_DAMAGED`. The checker then flagged the old V3 notice against that same version (SD:2343–2366). The hold removes the hit from standing and the later damage governs (PC:1728–1744,2132–2140). The earlier notice remains. Both due flags, all three totals and the streak stayed at zero on V3, the released pointer and the next draw. This extends the recorded F1 limit, without a separate hold.

## Q7 · What the tests miss

- **Two additional mutations each survived all five suites.** Mask only hits at PC:1773–1776 and an excluded miss enters all three denominators and the streak during my I/O probe. Force C13's after-final entry at PC:1919 to say hit and Y02's disk notice correctly says miss while the returned entry says hit. Y:123–132 only logs that entry and Z:214–217 checks its identity. Removing the governing check at PC:2175 also survived, confirming MY1. These are test gaps. The submitted code passed the miss probe.
- X01 computes the post-release counts but never asserts them. X02 takes no post-release grade at all (X:104–130). Check counts separately from the expected failure and rerun the disagreement check **after** the V3 read. The request's attribution of zero on every view to both tests is too strong.
- X04 returns successfully if setup gives a hit and never requires the error or unsettled key (X:184–199). X05 describes `UNSETTLED` but only rejects a hit. I measured `ERROR_SEAL_DAMAGED` in both phases, consistent with C13:1113–1125 preserving history (X:203–206,222–232). Check the unsettled reason separately. SD's zero helper also accepts missing fields as zero (SD:2221–2232).
- Y05 logs K3's exit and accepts any new notice except an after-final one signed by V2. Y06 accepts a nonempty list (Y:187–213). Z02 does not require V3 still to stand or V2 to have any decision (Z:140–162). Assert those preconditions. SD50 excludes null signatures without requiring silence (SD:2477–2484). The requested SD45, SD49, A07 and replacement lock checks are present (SD:2209–2212,2437–2450,1933–1951, A:290–295).

## Q8 · Verification and other findings

No additional hold. Finding 1 is in the prior record. I read the three incremental diffs and the relevant surrounding code and evidence. I verified all 11 requested hashes and all 29 manifest entries twice. The manifest digest starts `91156991`. The change from `590a7cb` to the review base was exchange documents only. The clone's `git diff --check` was clean.

I activated `~/venvs/torch` and ran the five synthetic scripts, pytest, the package mutants and the additional probes and mutations under `/tmp`. Script expectations were 56/56, 13/13, 6/6, 6/6 and 8/8. Pytest reported 84 passed and five expected failures (A02, A12, X01, X02, Z03), with 84 warnings about test return values. All 87 package mutants were caught. Independent wider-suite reruns, live integration and the later landing proof are **UNAVAILABLE** in this review. These checks measure grading and notice behavior only.
