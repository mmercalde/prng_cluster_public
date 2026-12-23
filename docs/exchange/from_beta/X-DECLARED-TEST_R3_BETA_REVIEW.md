## Prior record

1. **Finding 1 — ALREADY RECORDED.** The search counts in D:7–24 check out, but the four search phrases miss the governing distinction between a source skip and proof that a draw never happened. The owner permits a skip after the wait and source checks, even when the official site alone was read and silent (RF:4020,4097–4100,4152). An evening accepted on one poll was skipped on a later poll in a synthetic example (`docs/exchange/from_beta/X-U2-DRAW-SOURCE_R2_BETA_REVIEW.md:63–72`). The owner accepted that limit and ordered a dry-run count (RF:4194–4196, `docs/TODO_CONSOLIDATED.md:507`). This affects D:55,60. The frequency on real draws is **UNAVAILABLE**.

- **ALREADY RECORDED.** WP-3 and its addendum also govern eligibility, one membership hit per draw, errors and duplicate targets (`docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:36–42,78–86`, `docs/CLAUDE_CODE_INSTRUCTIONS_BINDING_ADDENDUM_BETA_R1_20261113.md:123–135`). R1:11–17 already identified them. R2 stopped for missing searches (`docs/exchange/from_beta/X-DECLARED-TEST_R2_BETA_REVIEW.md:15–24`). RF:5591,5650,5662,5704 requested the unchanged draft with the searches added. The embedded R2 labels at D:37,79 refer to that same text. This is the substantive **R3** answer.
- **Searches run.** I repeated `git grep -niE 'declared test|counted test|counted draw|X-DECLARED-TEST' HEAD -- <scope>` separately for D:11–21 and `grep -icE` on RF. All counts match, including 45 exchange lines and 22 RF lines. I searched docs, including TB rulings, proposals, chapter audits, TODO and exchanges, for primary pool size, eligibility, abstention, duplicate seals, conditional uniformity, commitments and selective loss. I searched RF for skip, backlog, seal, final grade, publication clock and start rules. I read the relevant passages and `CLAUDE.md:43–74`.
- **NEW.** The draft's application of R1 to one joint decision and the boundary example below. **CHANGES A RULING** — none. I compared the two draft bodies with `cmp`, checked length and SHA-256, and ran Python integer binomial sums after activating `~/venvs/torch`. I did not search implementation code, inspect draws or live state, contact other machines, or run suites or the loop. Practice evidence, U7 proof and actual hit rates are **UNAVAILABLE** here.

# X-DECLARED-TEST · R3 · Team Beta design review · 2026-12-23 PST

Base read on main was `a2a697f62672a66b99c118763e53522a4b810919`. Initial `git status --porcelain` output was

```
?? docs/exchange/to_beta/X-DECLARED-TEST_R3_ALPHA_REVIEW_REQUEST_declared_test_draft2.md
```

D denotes that request, SHA-256 `6312a97706745686f9ccad5bcc3801410703bf91061f556e057b2e2de97c3259`. D:35–88 and R2 from line 16 are identical, 7,815 bytes, SHA-256 `cc3c7fbaab25c6dda3ffd3f88c02928b1cb050ac24157074ce39f721ff5e14d2`. R1 denotes `docs/exchange/from_beta/X-DECLARED-TEST_R1_BETA_REVIEW.md`. RF denotes `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 | SUGGESTION | — |
| Q2 | NO OBJECTION | — |
| Q3 | SUGGESTION | — |
| Q4 | NO OBJECTION | — |

**Both R1 LIVE objections are closed at design level.** The advisor still rules on the answers. The start conditions and advance notice in RF:5394–5396 stand. This review starts nothing.

## Q1 · Every scheduled slot remains visible

Yes. D:41–43,49–62 cover the crash that leaves no seal of any kind. Pending blocks later slots from advancing a look. For a draw known to have taken place, a lost forecast remains in E even when it contributes to neither C nor A. It therefore affects C/E and H/E. A lost full commitment also keeps its place in the independent check. No adjudicated slot can simply vanish under those rules (R1:61–69).

I suggest publishing the reconciliation at each endpoint. Through the target of the nth counted draw, scheduled slots equal C + A + no timely seal + invalid evidence + ruled exclusions + never drawn, with zero pending there. Use the governing release for the single final disposition. Keep a pre-draw abstention followed by a ruled exclusion in the exclusion count alone, retaining the earlier decision separately. Preserve a proven governing final grade with notice, keep a released exclusion final, and leave temporary read failures unsettled (RF:2700–2702,3141–3145,3621,4136).

For finding 1, distinguish **skipped under the source rule** from **confirmed never drawn** in the report. Show the skip count and H divided by all scheduled slots through the endpoint alongside H/E. That keeps even a misclassified real draw visible in a rate. Label E as based on the evidence available. A skip cannot remove an existing commitment. This leaves the owner's source decision and official grades intact.

## Q2 · Two decisions, with the error split fixed

Yes. D:69–77 close R1:77–81. Read “crossing” jointly with D:62. At 365 continue unless **both** counts reach 53. At 730 require **both** to reach 88. No other look decides. An unverifiable list bars confirmation. The hashed declaration fixes the choices before the first target, and a successor cannot inherit draws or silently get another error budget for the same claim.

I summed the two independent 365-draw binomial halves as in R1:53–59. At 10% the tails at 52 and 53 are 0.006165 and 0.003911. At 87 and 88 of 730 they are 0.050597 and 0.039529. Thus 53 and 88 are the first passing integers. With complete retention the chance of either crossing is **4.0643%** under the null, **79.26%** at a steady 13% and **50.16%** at 12%.

Carry R1:59,67 into the report. The exact 10% calculation assumes a 10% hit probability conditional on prior information and pre-draw selection. Marginal uniformity alone is insufficient. The power figures assume independent, constant-rate hits and no losses. If retention could depend on outcomes, mark the counted-only tail and lower bound descriptive too. The joint rule protects the verdict without repairing bias in H/C.

## Q3 · One commitment per target

Yes to the safeguard and to withholding confirmation if the list cannot be verified (D:62,66–67, R1:67,73–75). I suggest spelling out “every full pool” as **one timely, governing full primary pool per scheduled target for the declared arm, in target order**. Keep duplicate receipts for audit. They add no trials. Verify completeness as well as integrity against the independent schedule and pre-draw decisions. A missing entry of unknown identity cannot safely be replaced by the next surviving record.

For example, suppose the first 365 commitments contain 52 credited hits, 312 misses and one lost result. Commitment 366 hits. The first 365 counted draws now have 53 hits, but the fixed first 365 commitments still have 52. **Continue to 730.** The lost result gets no credit and keeps its place. It remains an error or exclusion in the official record. The same example with an unverifiable list cannot establish success. Report both hit counts and their respective last target keys so this difference is auditable.

## Q4 · Pool, learning and changes

No material departure from R1:38–40,71–81. D:45–47 keep the 100 distinct values decisive even when 300 is unavailable. D:64–67 bind the selected forecast to its target, cutoff, released history and hashes. Read “released history” as applying to every predictive choice, including training, tuning and WATCHER decisions. The grader alone may see the staged result before release (RF:5593–5594). D:75–77 allow declared automatic changes and end the test for an outside intervention affecting selection. A restart must preserve both the governing seal and its single commitment position.
