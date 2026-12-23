# X-DECLARED-TEST · R1 · Team Beta design review · 2026-12-23

## Prior record

Read on main at `a24257e3b237eef47a4da562bcab9b35d895ba3b`. D denotes `docs/exchange/to_beta/X-DECLARED-TEST_R1_ALPHA_REVIEW_REQUEST_declared_test.md`, SHA-256 `5989db77b3bab3d751bb8d7ac7de0e0de861d530841d57a0613cc16abddacab0`. RF denotes `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`. Initial `git status --porcelain` output was

```
?? docs/exchange/to_beta/X-DECLARED-TEST_R1_ALPHA_REVIEW_REQUEST_declared_test.md
```

1. **Finding 1 — ALREADY RECORDED, governing records omitted from D:7–17.** The 10:48 AM delegated ruling supersedes the earlier account at RF:5340–5344. Item 51 takes effect after Beta answers **and the advisor rules on the answers**. Item 56 starts on the first draw after practice passes, the declaration is in force and items 50 and 52 have landed. The advisor names the date and tells Michael beforehand. Item 53 turns on the seal check after clean U7 proof (RF:5383–5385,5394–5396). Correct D:8,15,20 before freezing. This review starts nothing.

   WP-3 already requires advance declaration, one membership hit per draw, distinct values, uncertainty, per-draw records and separate errors. Its addendum requires binding target, cutoff and configuration and resolving duplicates independently of outcomes (`docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:36–42,78–86`, `docs/CLAUDE_CODE_INSTRUCTIONS_BINDING_ADDENDUM_BETA_R1_20261113.md:123–135`). The obligation is old. The numerical choices for this live test are new.

- **ALREADY RECORDED.** Repeated D:7's tracked searches with `git grep -li` (5, 13, 0). Searched `docs/`, including TB rulings, proposals, chapter audits, TODO and exchanges, plus local owner rulings for primary size, distinct counts, abstention, early looks, binomial tests, seal damage, timeouts, start and U7. Read `CLAUDE.md:43–76`. “Initially 100” and counting shortfalls concern the item 7 walk-forward gate (`logs/e2e_session/OWNER_RULING_item7_q3_primary_k_20261201.txt:1–2`, `logs/e2e_session/OWNER_RULING_item7_19q_20261205.txt:9`). They do not decide item 51.
- **NEW.** The test design below. **CHANGES A RULING** if D:22 excludes even a proven governing final grade after later damage, as explained under Q3. B133, B179 and B193 are existing records (`docs/TODO_CONSOLIDATED.md:401,447,461`).
- **Ran** local searches and Python arithmetic after activating `~/venvs/torch`. I inverted binomial tails with SciPy and independently checked the cutoffs and crossing probabilities with integer binomial sums. **Read only** the draft and relevant record excerpts. I did not search implementation code, inspect draw data or run suites or the loop. Live fill rates, effect sizes and end-to-end U7 proof are **UNAVAILABLE** in this review.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 | SUGGESTION | — |
| Q2 | SUGGESTION | — |
| Q3 | OBJECTION | LIVE — A failed seal can leave no abstention record, and both proposed rates can omit the same lost forecasts. |
| Q4 | NO OBJECTION | — |
| Q5 | OBJECTION | LIVE — D:40–41 leaves the early decision open, so a reader could claim success at either of two unadjusted looks. |

## Q1 · Use 100 distinct values and keep 50 and 300 descriptive

At equal coverage, 100 is more sensitive to a fixed **percentage-point** gain. The null standard error at 730 is `sqrt(p₀(1−p₀)/730)`, or 1.11 points versus 1.70. Under Q2's two-look rule the comparison reverses for equal **relative** gain.

| Assumed improvement | True rate at 100 | Power by 730 | True rate at 300 | Power by 730 |
|---|---:|---:|---:|---:|
| +3 percentage points | 13% | 79.26% | 33% | 51.43% |
| +10% relative | 11% | 19.85% | 33% | 51.43% |

No measured effect profile selects a winner. I favour 100 for sensitivity to a small absolute excess and the lower fill requirement. In one frozen F1/A1 record, taking 100 votes gave 100 distinct values only 9 times in 1,807. Taking 300 gave a mean of 259.431 distinct values and never 300 (`docs/drafts/e2e_v1/READY_H6_VOTE_HARNESS_20261123.md:452–457`). That measures those vote caps only. Measure coverage in practice using the proposed distinct-value rule.

Freeze one ordering, aggregation, tie-break and depth limit. Take successive distinct integers in 0–999, with no padding. Seal nested prefixes. With 150 distinct values, count the 100, report the 50 and mark 300 unavailable. Never let secondary availability select primary draws. Give each secondary its own denominator through the same endpoint.

## Q2 · One early success decision and one final decision

Use the first **365 and 730 counted draws** in target order, midday and evening combined. Allocate one-sided error 0.005 and 0.045. At each look use the smallest integer h with `P(Bin(n,0.10) ≥ h) ≤ allocation`.

| Look | Success threshold | Null tail at this look alone | True rate giving 80% power by this look | Excess over chance |
|---|---:|---:|---:|---:|
| 365 | ≥53 hits | 0.003911 | 16.008% | +6.008 points |
| 730 if still open | ≥88 cumulative hits | 0.039529 | 13.033% | +3.033 points |

Stop the verdict at the first crossing. Otherwise continue after 365 regardless of performance. Below 88 at the end means **edge not demonstrated**. No extension for a near miss. At two scheduled draws per day, 730 counted draws take about a year only at full coverage. Report annual progress as incomplete if short.

For independent halves X and Y each distributed as Bin(365,p), power by 730 is

`P(X ≥ a) + sum over x = 0…a−1 of P(X = x) P(Y ≥ b−x)`.

With (a,b) = (53,88), the overall type I error is **4.0643%**. At a steady 13%, early power is 21.38%, cumulative power 79.26% and final type II error 20.74%. At 12%, cumulative power is only 50.16%. For 300 the same allocations give (133,241) and 80% cumulative power at 34.415%. These are planning alternatives, not estimates of loop performance.

The exact null requires that conditional on prior information and selection, each next included forecast hits with probability 0.10. Conditional uniformity with pre-draw selection suffices. Marginal uniformity alone does not. The fixed-p power model need not describe an evolving loop. Report hits, denominator, excess, exact tail and one-sided Clopper–Pearson lower bounds at 99.5% and 95.5% respectively (joint coverage at least 95% under constant independent p). Label secondary intervals descriptive.

## Q3 · Account for every scheduled target

D:20–23,28–33 cannot cover an outage that prevents even an abstention seal. Start a schedule independent of the producer. Reconcile each slot to one terminal disposition, retaining pending slots separately until settled. Distinguish counted hit/miss, timely sealed abstention with a fixed reason, no timely seal, invalid evidence, ruled exclusions and confirmed never-drawn slots. Keep the pre-draw decision and later disposition separately. A failed step qualifies as an abstention only with timely proof. Freeze the model gate so confidence cannot silently become “no model.”

Report H/C and H/(C+A) for hits H, counted draws C and timely abstentions A on otherwise eligible draws. The second is a service measure. Also publish counts by reason, C/E and H/E for all in-period actual draws E, including outages and exclusions. Preserve errors as errors. Show unknowns explicitly and never skip an unsettled earlier slot to reach a look.

**Protect against selective loss after sealing.** Even automatic exclusions can bias H/C if misses disappear more often. For example, retaining all hits and 90% of misses turns 10% into 10.99%. Keep an independent pre-draw list of full primary commitments. At each look also require the same hit threshold among the **first n commitments**, giving no hit credit to any subsequently lost result and never replacing it in this check. This conservative safeguard leaves official grades intact. Loss can only lower the hit count on that fixed list. If the list cannot be verified, withhold a confirmatory claim. If retention may depend on outcomes, label the counted-only tail and interval descriptive. Q2's power assumes no such losses.

Apply RF:2700–2702,3141–3145 in order. A governing final hit/miss proven made under an intact seal stands with notice. Otherwise apply the damage disposition where required. An older checked grade alone cannot override a governing exclusion (RF:4136). Start 24/48 hours at first verified publication for the same stream, lineage and key, across replacements. A released exclusion stays excluded. Freeze the rules before outcomes and finalize once under those rules. D:23 cannot make a provisional grade irrevocable before release.

## Q4 · Learning between draws is permissible

Retraining on earlier released draws creates no route back into an immutable earlier forecast (D:21,35–37). This judgment assumes the actual membership and choice of forecast are fixed before the target. A timestamp on several competing seals would still allow someone to choose the winning one afterward.

Bind stream, lineage, scheduled target and time zone, arm, first governing seal, ordered values, input cutoff, released history, configuration and model hashes. Require U7 before the scheduled cutoff and before any earlier known result. Bind grading to the exact candidate hash and release disposition. No staged outcomes, same-target feedback, retries replacing the chosen pool or later reconstruction from current settings. Verify in practice that a duplicate seal, delayed release and restart preserve the same selection.

## Q5 · Freeze the remaining choices

For example, at nominal 5% twice the boundaries would be 47 and 88. Q2's sum gives a **6.75%** chance of a false positive. Freeze the adjusted boundaries, first eligible target key, schedule, ranking, allowed automatic changes, exclusions and report format in a timestamped, hashed declaration before that target. Use scheduled target order regardless of release lag. Keep all other looks, sessions, windows and sizes descriptive.

Log each human change with its effective target, commit and configuration hashes. A change to ranking, predictive inputs, gates or selection outside the declared loop ends that protocol even if called a bug fix. Publish the old record and reason, including incomplete and unsuccessful tests. A successor uses fresh future draws. If repeated starts can establish one overall claim, allocate error across them in advance or reserve one separate confirmation. A fresh 5% for each restart cannot support that overall claim.
