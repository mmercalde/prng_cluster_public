# How TFM is scored (replaces the declared test of 2026-12-23)

Written by the advisor on the owner's order of 2026-12-23 6:01 PM ("design this 'test' so it fits our TFM- not the other way around") and his 6:02 PM point that a separate test is redundant: "we already grade the pools and there are at least TWO mechanisms for learning". In force since 2026-12-23 6:19 PM, on his 6:18 PM words ("which ever gets us back on track to complete M1"). It supersedes `docs/TFM_DECLARED_TEST.md` (landed `9b2fe33`), which is withdrawn: its two looks at 365 and 730 counted draws, its independent schedule and commitments list, its frozen declaration and its rule that a person's change "ends the test" no longer apply.

## The principle

TFM already scores itself. Chapter 13 grades every pool against every draw, the walk-forward gate judges every change on back draws, and the loop learns from both. **The score is a read-out of that grading. It is not a second machine, it starts nothing, and nothing waits for it.**

## 1. The score on history (fast, thousands of draws)

- The loop is replayed over back draws in date order with no look-ahead: at each draw it may use only draws before it, exactly as the gate already requires.
- Every replayed draw gets a pool and a grade. The read-out is hits out of draws against chance, for the first 50, 100 and 300 numbers of the pool (chance 5 %, 10 %, 30 %).
- It runs whenever the loop or selfplay has something to judge, on as many back draws as the run covers. Hours on the cluster, not months.
- Honest limit, stated once: history that selfplay has tuned on flatters the score. That is why the gate judges on draws the candidate did not score itself on, and why live draws (below) are the check that cannot be tuned.

## 2. The score on live draws (every draw, from the first one)

- Every live draw the loop predicts is graded the same day by Chapter 13, midday and evening alike, from the first live prediction. There is no start date and no waiting period.
- The read-out, available any day: hits and draws since the first live prediction; the same for the last 30 and 90 draws; chance for each; and one plain figure, **the odds that a result this good is luck**.
- A draw the loop did not predict is shown as "no prediction" and counted as a miss in the all-draws figure, so a gap can never raise the score. The hits-out-of-predicted figure is shown beside it.
- A prediction sealed before the draw with proof (U7) is marked sealed; one without is still scored and marked unsealed. Sealing makes the record provable to someone else; the loop does not wait for it.

## 3. What the numbers can tell, by size (pool of 100, chance 10 %)

Hits needed for "less than 1 chance in 100 that this is luck", and how often a real edge would reach it:

| Draws | Chance gives | Hits needed | A true 12 % rate reaches it | A true 13 % | A true 15 % |
|---|---|---|---|---|---|
| 60 (one month live) | 6 | 13 | 2 % of the time | 4 % | 11 % |
| 180 (three months) | 18 | 29 | 6 % | 13 % | 37 % |
| 365 | 36 | 51 | 14 % | 31 % | 73 % |
| 730 (one year live) | 73 | 93 | 29 % | 60 % | 96 % |
| 1,000 | 100 | 124 | 36 % | 73 % | 99 % |
| 2,000 | 200 | 233 | 69 % | 97 % | 100 % |
| 5,000 | 500 | 551 | 99 % | 100 % | 100 % |

Read it this way: a large edge shows in weeks of live draws; a small one needs thousands of draws, which history gives in a day and live draws give slowly. That is arithmetic, not a rule anyone has to wait on. (Exact binomial figures, computed 2026-12-23.)

## 4. What changes the score's meaning, and what does not

- The loop's own changes (retrains, new window searches after a regime change, WATCHER's decisions) are the thing being scored. They never reset anything.
- A change made by a person to ranking, inputs, gates or selection is logged with its date and shown as a mark on the live read-out. It ends nothing.
- No look-ahead holds everywhere: nothing that predicts may see a draw before it is graded.

## 5. What this removes from the M1 list, and what it leaves

- Removed: the start date of a counted test (item 56) and the independent schedule, commitments list and report (item 60). Evening sealing (B131) holds nothing up.
- Left: the seal and its proof (items 52, 53), because sealing is part of M1 itself; and one small thing, **the read-out of sections 1 and 2**, built only if Chapter 13 and the gate do not already print these figures (a read-only check first).
- Item 51 becomes "how TFM is scored: this page".
