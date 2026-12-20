## Prior record

- **ALREADY RECORDED — Finding 1, governing sources missing from the request.** In `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF), the owner accepted release of an unsealed draw as **not counted** (RF:111–124). Read that together with “never counted later” (RF:2702). This matters to Q2 even when the grade was `ERROR_MISSING`. Also, `logs/e2e_session/OWNER_RULING_grading_link_20261128.txt:1` selects the earliest of two sealed pools. The no-receipt and repair cases are in `docs/drafts/grading_v1/READY_GRADING_FIX4_20261129.md:102–119` and `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md:42–44`. RF:2790–2792,2904 and `docs/TODO_CONSOLIDATED.md:426,433` put zero-length file handling for K4 and the header work in B176/B183. RF:3133–3146 confirms the timeout decision after X-DESIGN-1219. None of those separate builds is required here.
- **ALREADY RECORDED.** Repeated Alpha's five grep searches in scope S at the requested base. Counts in request order were 5, 2, 0, 12 and 35. Checked B133 and B179 (`docs/TODO_CONSOLIDATED.md:383,429`), scraper R3 Q9(b), X-ITEM6 R1 Finding 3, RF:212–215,230–231,393–396,2699–2705,2987–3006,3164 and `LEAD_RULINGS_b133_r2.md:11–17,38–42,54–71`. The older missing-files limit, G50 retry, same-candidate regrade, B179, and stated limits in `READY_s452a.md:365–391` are status.
- **NEW.** Searched S, grading and item 6 drafts, the B133 READY and ATTACK records, wider docs and local owner rulings for first slot, torn seal, restored receipt, released/not counted, later count, other version, second damage, grade/release locks, unreadable record and null. New evidence below covers the draw after SD33, restoration after a missing release, a grade written during release, the empty version selection, repeated ledger loss and gate omissions. **CHANGES A RULING** — none.
- Did not search remote repositories, rigs, archives or real run data. I read the owner rulings in the main checkout. All code anchors below refer to the review clone unless marked BASE. Record filenames are relative to `docs/drafts/b133_fix_r2_20261219/`.

# X-B133-SEAL-DAMAGE · R1 · Beta review · 2026-12-20 PST

**Before commit.** Read `/home/michael/tfm_worktrees/b133-beta-20261220` at `b8a6dd4e7520ac2e87a2aa65045ba6b0d33afdeb`. All seven request hashes and all 17 entries of `SHA256SUMS_lead` matched before and after testing. The diff from `8c9d917` to the base touched only documents. Initial `git status --porcelain` in that clone was unchanged on recheck.

```text
 M chapter_13_diagnostics.py
 M pool_contract.py
 M scripts/stage_release.py
 M tests/test_c13_audit_result_g.py
 M tests/test_grading_code_gates.py
 M tests/test_stage_release_k3.py
?? docs/drafts/b133_fix_r2_20261219/
?? tests/test_seal_damaged_b133.py
```

The reply checkout was at `53e19fc774968e7b22d2963c0729bf22d156ee5a`. Its initial status was

```text
?? docs/exchange/to_beta/X-B133-SEAL-DAMAGE_R1_ALPHA_REVIEW_REQUEST_seal_damaged_outcome.md
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Damage matrix | NO OBJECTION | — |
| Q2 · Count once, never later | OBJECTION | LIVE — A released exclusion can become a counted hit on the next draw with both release lines intact. |
| Q3 · Same answer | OBJECTION | LIVE — Chapter 13 can report a counted hit from another version while K3 waits for a grade on this candidate. |
| Q4 · K03 | SUGGESTION | — |
| Q5 · Newest grade per line | OBJECTION | LIVE — A second ledger loss leaves an older retryable grade governing and K3 waiting despite current damage. |
| Q6 · Pin | NO OBJECTION | — |
| Q7 · Unreadable release record | OBJECTION | THEORETICAL — A null exclusion list can allow a later hit but requires a malformed record that the current K3 writer does not produce. |
| Q8 · Undamaged parity | SUGGESTION | — |
| Q9 · Gates | SUGGESTION | — |
| Q10 · Other hold | OBJECTION | LIVE — An overlapping regrade can write a counted hit between K3's grade read and its durable release decision. |

**Beta recommends holding for Q2, Q3, Q5 and Q10.** These are one fix-or-limit list for Michael under RF:3164. Q2 and Q10 share a remedy. The reproducible cases below use only synthetic practice files.

## Q1 and Q6 · Damage and pins

I reproduced all 56 rows in `evidence/p_rules.py.txt:23–78` and matched the supplied output ignoring whitespace. The eleven single damages behaved as reported across all four prior states. A checked hit stood with its notice. Without the durable time, damage governed. For a receipted same-key replacement, the pending pin gave damage and a checked final stood. Without a prior pin the replacement counted. See `READY_s452a.md:171–182`, `pool_contract.py:1366–1368,1400–1414,1432–1455,1674–1692,1894–1899`.

**The literal exception is already recorded.** With both files gone before any grade, the synthetic pool disappeared without notice. The result was `ERROR_MISSING`, K3 exit 0, **zero** counted. There is no evidence in those inputs to distinguish SD7 from total loss. Cycle evidence remains outside this reader (`READY_s423a.md:103–107,117–119`, `pool_contract.py:1586–1616`, `tests/test_seal_damaged_b133.py:450–460`). The later restoration in Q2 is a separate failure.

I also inserted a line above a pending pin and moved its receipt, truncated and appended a fresh same-key seal, and replaced the line with a receipted different arm. All three produced `GRADED_LINE_CHANGED` and `PINNED_LINE_LOST` for the original key. K3 released it uncounted. The other arm could earn its own hit. The pin protects the original key. It does not reserve that physical line for every arm (`pool_contract.py:1342–1355,1365–1368,1398–1415,1603–1615`). I found no edit escaping both checks with an intact pin. Before any pin, removing only receipt 1 of two sealed pools let line 2 count with no notice. This is indistinguishable here from an incomplete first append followed by a valid retry. Keep the G50 distinction (`tests/test_grading_link.py:2474–2500`).

## Q2 · Two sequential ways back into the count

1. **Extend SD33 by one draw.** Follow `tests/test_seal_damaged_b133.py:1391–1425` through the successful V2 release. V2 is damaged, the receipt comes back, V3 earns a hit, V2 still reports (graded 0, damaged 1) and K3 records the exclusion. Now call `stage(root, vault)` and `grade(root)` as in SD36. The new draw has no pool. Current, by-arm and arm-draw summaries each returned **graded 1, hits 1, damaged 0**. The streak counted one and named the excluded draw. The reader still returned that exact locked key with no error. Re-reading V3 after release also reported a counted hit.
2. **Extend the no-grade, both-files-gone row.** Save the synthetic seal pair, remove both, stage, grade and release. Both phases reference `ERROR_MISSING`. Put the same synthetic bytes back and grade the released pointer. I got a new counted hit and it remained counted on the next draw. K3 includes missing in its releasable states but writes the exclusion list only for the notice cases (`scripts/stage_release.py:380–386,430–446,497–517`). The hold reads only that list (`pool_contract.py:1847–1865`). RF:111–124,2702 govern this case.

I saw no double hit from two newly generated final grades for one key. I found no bypass in the three summary paths or streak (`chapter_13_diagnostics.py:281–295,347–356`, `pool_contract.py:2012–2017,2024–2037,2052–2054`). The flaw is **which grades enter the view**. The hold marks only newly computed line grades. An existing final is skipped, the due override moves to the next draw and the existing V3 hit wins by position (`pool_contract.py:1669–1670,1697–1707,1718–1735,1800–1809,1975–2003`). SD36 covers a hit first written *after* release (`tests/test_seal_damaged_b133.py:1480–1500`).

Record the governing disposition per released key, including missing, separately from notice eligibility. Apply durable exclusions to existing and new decisions across versions, including due flags, all summaries and streak. Preserve original grades as evidence. Test both sequences through another draw and a reread. Do not infer the disposition from any one historical grade reference.

## Q3 · Empty selection

On an unchanged snapshot with a governing grade, both callers use the same ordered selection (`pool_contract.py:1902–1912,1952–1960`). The exception occurs **before** that answer exists. Seal, stage, create SD33's alternate version, grade only that version, then grade the candidate. Chapter 13 wrote zero lines and reported `GRADED_HIT`, `counted_due=true`. K3 returned 3, “no grade line made against candidate”. No damaged files or abstention were needed.

The final line suppresses another version's grade (`pool_contract.py:1669–1670,1718–1725`). Chapter 13 initializes from all versions and replaces that fallback only for a nonempty governing result (`chapter_13_diagnostics.py:260–277,291–295`). K3 requires the exact candidate (`scripts/stage_release.py:419–446`). Keep historical totals separate from the version-specific due answer. With no decision on this version, report it unsettled and leave counted-due flags false until there is valid evidence for this version. B179's pre-target abstention remains separate.

## Q4 and Q9 · What the gates establish

Items 3 and 8 support the later valid regrade before release even at equal or older timestamps (`LEAD_RULINGS_b133_r2.md:58,64`). Keep K03's expected result. It killed MB50. **It passed MB51** in my direct run with one mutation applied. SD29 killed MB51 in the full run, as assigned in `tests/test_seal_damaged_b133.py:207–214`. Correct the claim at lines 1626–1631.

In two independent in-memory checks I skipped K03's first grade in each case and SD35's restored grade respectively. Both gates still passed. K03 should assert the initial damage, the two persisted positions and actual stamps. SD35 should assert the restored first-slot state. It actually returned `ERROR_SEAL_UNPROVEN`, not the `PENDING` described in the gate (`tests/test_seal_damaged_b133.py:1448–1471,1634–1649`). SD31 describes a damaged-key case but runs only a healthy key (`tests/test_seal_damaged_b133.py:1313–1336`). SD27 removes the torn tail before recovery (lines 1199–1202). I left it in place and K3 recovered successfully (`scripts/stage_release.py:208–232,464–475`). Add the Q2, Q3, Q5, Q7 and Q10 sequences as gates. The passing mutant total does not cover them.

## Q5 · A repeat can need a new position

Keep newest-per-line selection, but it requires a fresh decision when **which side governs** changes. Pin on V1 with `PENDING`, stage V2, remove the ledger, grade damage, restore the ledger and grade with SD35's absent known-log argument. This wrote a first-slot `ERROR_SEAL_UNPROVEN`. Remove the ledger again and grade twice with the normal known log. Both runs added zero grades, reported unproven and showed zero damaged. K3 returned 3. I reproduced it with both files gone, a cut ledger and repeated F7 replacement. Receipt deletion alone passed as in SD35.

The absent line cannot write a newer grade losing its slot. The equal state/reason check suppresses the repeated target damage, leaving the intervening line later than the only damage entry (`pool_contract.py:1432–1451,1739–1749,1919–1930,1952–1958`). Conversely, when the same unproven grade preceded the first ledger loss, restoring that ledger with the same retry reason left damage governing. Compare against the last governing decision before suppressing a repeat. Persist each genuine transition once, then verify unchanged retries append nothing and notices stay deduplicated.

## Q7 · Partial reads

With a reported error, SD32 held the uncertain key and allowed a later decision. I paired one valid phase with an integer exclusion field in the other, in both orders. The known key stayed excluded and its later hit was evidence only. An integer alone held the key without a line. I found no over-hold in those cases (`pool_contract.py:1699–1707,1726–1735`).

A **present null** falls through as absent before the non-list check. With only a `releasing` line left, changing its exclusion value to null and returning the receipt gave a counted hit without an error. An invalid list member or undecodable closed line also lost protection when no good copy remained (`pool_contract.py:1842–1865`). Distinguish omission from null, report unusable exclusions and retain good keys. Preserve the intentional open-tail handling. The current writer omits the field or writes a list (`scripts/stage_release.py:497–505,515–522`), hence the severity.

## Q8 · Narrow the parity statement

At a fixed grading clock, with identical synthetic inputs and separate output paths, BASE and NEW produced identical bytes and normalized summaries for a clean hit and a rerun. With intact seals, grade once with the outcome-known entry unavailable and again with it available on the same candidate. BASE retained one line and zero counted. NEW had two lines and one counted. This is the intended SD5 change (`tests/test_seal_damaged_b133.py:395–414`, BASE `pool_contract.py:1408–1410,1440–1447`, NEW `pool_contract.py:1739–1750`). Limit `READY_s452a.md:159–162` to ordinary runs without a changed retryable decision. Keep the behavior.

## Q10 · Grade and release can disagree on one version

I scheduled a real Chapter 13 grade immediately after the real K3 checks returned, before K3 wrote `releasing`. Starting from a damage grade, the receipt was back before K3 began. The interleaved grade wrote a hit. K3 then returned 0, moved the pointer and recorded that key as damaged and not counted. A fresh grade of the released pointer still counted the hit. This is a deterministic ordering test, not a measurement of overlap frequency.

K3 holds the stage lock, while the grader holds the grade-file lock (`scripts/stage_release.py:75–78,105–106,419,482–494,515–522`, `pool_contract.py:355–368,1662–1665,1699,1758–1759`). Serialize the final grade read through the durable `releasing` append with grade writers. Test both orderings. If grading finishes first K3 must see the hit. If the hold lands first the regrade must be evidence only. This concerns grade writes even with unchanged seal files.

## Verification boundary

I activated `~/venvs/torch` and ran `python -B tests/test_seal_damaged_b133.py` (42/42), its `--mutants` mode (55/55 killed), the direct MB51/K03 check, the 56-row probe, temporary synthetic extensions and BASE comparisons under `/tmp`, plus `git diff --check`. I read the 240-lane and 30-suite evidence in `READY_s452a.md:251–365`. Independent reruns of those batches and the landing proof are **UNAVAILABLE** in this review. No live files or services were used. These checks measure accounting and release behavior. They provide no estimate of hit-rate lift.
