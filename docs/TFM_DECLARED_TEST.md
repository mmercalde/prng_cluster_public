> **Historical. Withdrawn 2026-12-23; see `docs/TFM_SCORE.md`.**

# TFM declared test, in force 2026-12-23 (ADVISOR RULING under the owner's delegation, after Beta's X-DECLARED-TEST R3)

M1 list item 51: which draws count, which pool size decides, when the loop may abstain, and when the test is judged. **In force as the declared test from 2026-12-23** by ADVISOR RULING under the owner's delegation of 9:52 AM and 1:57 PM; the owner can overturn it. Beta read it three times (R1: two live objections; R2: stopped at the request's header; R3: "Both R1 LIVE objections are closed at design level", two suggestions, both taken below, no threshold changed). The reviews are on main at `6a0613e`, `2326a2d`, `b6f5e60`. **It starts nothing.** The first counted draw is the first draw after the practice run passes and M1 items 50 and 52 have landed; the advisor names the date and tells the owner before it. The seal check (item 53) is on once U7 has landed with a clean proof. The hashed declaration file of section 7 is written before that first target.

## 1. The schedule
- A list of every scheduled draw of the stream from the start date, midday and evening, in target order, made **independently of the loop** (from the calendar, not from what the loop produced).
- Every slot on it ends in exactly one outcome from section 3. A slot not yet settled is shown as pending; no later slot is used to reach a look while an earlier one is pending.
- At each look a reconciliation is published: through the target of the nth counted draw, scheduled slots = counted + timely abstentions + no timely seal + invalid evidence + ruled exclusions + never drawn, with zero pending.

## 2. Pool size
- **Deciding: the first 100 distinct numbers (0 to 999)** of one frozen ordering (one aggregation, one tie-break, one depth limit, written in the declaration). Chance is exactly 100 in 1,000.
- Sealed with it as nested prefixes and reported, never deciding: the first 50 and the first 300. No padding. If the ordering yields 150 distinct numbers, the 100 counts, the 50 is reported, the 300 is "unavailable" for that draw. Whether a secondary pool exists never decides whether the draw counts. Each secondary has its own denominator.

## 3. Outcomes: each scheduled draw gets exactly one
1. **Counted hit** or **counted miss**: a full pool of 100 sealed before the draw (seal proof, U7), graded against the candidate before release.
2. **Timely abstention**: the loop sealed, before the draw and with proof, the statement that it has no full valid pool, with one fixed reason (no model that passed its gate; fewer than 100 distinct numbers; a failed step). A failed step counts as an abstention only with that timely proof.
3. **No timely seal**: nothing was sealed in time (an outage, a crash). This is an outcome of its own, not an abstention.
4. **Invalid evidence**: a seal exists but cannot be proved (damaged, lost receipt), under the owner's B133 and B193 rulings.
5. **Ruled exclusion**: catch-up draws; first-seal-unknown and backlog-unknown cases; a draw released as not counted at 48 hours (clock from the first verified publication for the same stream, lineage and key). A released exclusion stays excluded.
6. **Never drawn**: confirmed that the scheduled draw did not take place. A slot **skipped under the owner's source rule** (the wait and source checks passed and the source was silent) is reported separately from one confirmed never drawn, with its count; a skip cannot remove an existing commitment.
- One final disposition per slot, taken from the governing release. A pre-draw abstention followed by a ruled exclusion counts as the exclusion only; the earlier decision is kept on record. A temporary read failure leaves the slot unsettled, not excluded.
- The decision made before the draw and the disposition made after it are recorded separately. The model gate is frozen in the declaration, so "low confidence" cannot become "no model". No confidence-based abstaining in this test.
- A final hit or miss proved to have been made under an intact seal stands, with a notice, if the seal is damaged later; otherwise the damage rule applies. A provisional grade is not final before release.

## 4. What is reported, and the guard against lost misses
- H = hits, C = counted draws, A = timely abstentions, E = all scheduled draws that took place in the period.
- Reported at each look and at the end: **H/C** (the test statistic), H/(C+A), C/E, H/E, H divided by all scheduled slots through the endpoint, and the count of every outcome by reason. E is labelled as based on the evidence available. Errors are shown as errors; unknowns are shown.
- **Commitments check.** An independent list, written before each draw, of the commitments: **one timely, governing full pool of 100 per scheduled target for the declared arm, in target order** (duplicate receipts are kept for audit and add no trials). The list is checked for completeness as well as integrity against the schedule and the pre-draw decisions; a missing entry of unknown identity is never replaced by the next surviving record. At each look the same hit threshold must also be met among the **first n commitments on that list**, where a commitment whose result was later lost or excluded gets no hit credit and is not replaced. Loss can then only lower the count. If the list cannot be verified, no confirmatory claim is made. If keeping or losing a result could depend on the result, the counted-only figure and its lower bound are labelled descriptive. Both hit counts (counted draws; first n commitments) are reported with their last target keys. Example: the first 365 commitments hold 52 credited hits, 312 misses and one lost result, and commitment 366 hits; the first 365 counted draws then show 53 hits but the first 365 commitments show 52: the test continues to 730.

## 5. What is under test
- The whole loop as it runs unattended: its retrains, its new window searches after a regime change, WATCHER's decisions. A change of window or model by the loop does not restart the test.
- For each draw the seal binds: stream, lineage, scheduled target and time zone, arm, the first governing seal, the ordered numbers, the input cutoff, the released history used, configuration and model hashes. "Released history" covers every predictive choice: training, tuning and WATCHER's decisions; only the grader may see a staged result before release. The seal is made before the scheduled cutoff and before any earlier-known result. Grading is bound to the exact candidate hash and release disposition. No second seal may replace the chosen pool; no pool is rebuilt later from current settings.
- The practice run must show that a duplicate seal, a delayed release and a restart all keep the same selection.

## 6. When it is judged
- Two looks only, at the first **365** and the first **730 counted draws**, in target order, midday and evening together. One-sided error split 0.005 and 0.045.
- **At 365: success if 53 or more hits. At 730 (if still open): success if 88 or more cumulative hits.** **Both counts must reach the threshold** (counted draws and the commitments check of section 4): at 365 the test continues unless both reach 53; at 730 both must reach 88. The verdict stops at the first crossing. Fewer than 88 at 730: "edge not demonstrated". No extension for a near miss. (Beta's arithmetic: overall false-positive chance 4.06 %; 80 % power by 730 at a steady 13 % hit rate, about 50 % at 12 %. These are planning figures, not estimates of the loop. The 10 % calculation assumes a 10 % hit chance given everything known before each draw and the pre-draw selection; the power figures assume independent hits at a constant rate and no losses.)
- Reported with each look: hits, denominator, excess over chance, the exact tail, and the one-sided Clopper-Pearson lower bound (99.5 % at 365, 95.5 % at 730). Every other look, session, window and pool size is descriptive.
- At two draws a day, 730 counted draws take a year only at full coverage; a year that ends short is reported as incomplete.

## 7. The declaration
- Before the first counted target, one file is written and hashed with a timestamp: the first eligible target key, the schedule, the ordering rule of section 2, the model gate, the thresholds of section 6, the list of automatic changes the loop may make, the exclusions of section 3, and the report format.
- Every change by a person is logged with its effective target, commit and configuration hashes. A change to ranking, predictive inputs, gates or selection outside what the declaration lets the loop do **ends this test**, even if it is called a bug fix. The old record is published with the reason, complete or not, successful or not. A successor test uses fresh future draws; if several starts are to support one overall claim, the error is allocated across them in advance.
