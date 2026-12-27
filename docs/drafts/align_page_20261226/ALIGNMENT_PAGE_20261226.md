# Training-data alignment: causes, smallest corrections, decisions (lead, 2026-12-26)

Base `1238a39`. Nothing is built. Four agents: s893a and s894a looked, s896a (wrote neither) attacked both, s898a followed the chosen way through the whole loop. Shown with made-up draws through the real functions; line counts are estimates. Full pages: `~/tfm_inbox/kr/` s893a, s894a, s896a, s898a. The 300-draw records stay as they are.

## The one cause behind points 1 to 3

The sieve lays a survivor's outputs on the draws like this: it starts at the first draw of the SEARCH WINDOW, takes only the trial's session, and goes skip + 1 outputs from draw to draw. Every later step counts differently: it starts at the first draw of the whole FILE, takes both sessions, and goes one output per draw. So a survivor is found by one part of its sequence, and scored, labelled and asked for its vote by another part.

| Point | What happens today | Where |
|---|---|---|
| 1. The 19 inputs | output i against file row i, skip 0. 19 is right; 34 more inputs do not compare with draws but are made from the same outputs, so 53 of 89 change | `survivor_scorer.py:665-666`, `:891` |
| 2. The target | the holdout is compared with the survivor's FIRST outputs, never with the later ones; the same draw gets another output after each retrain | `full_scoring_worker.py:448-452`, `:506-510` |
| 3. Chapter 4's advance | the skip that the sieve found is thrown away; the later steps get the lower end of the search range and use it once at the start | `miner/range_miner_npz_writer.py:370-378`; `prediction_generator.py:1307-1317` |
| 4. The walk-forward check | vote t is made for draw t in TIME and counted against row t of the FILE. On dates stored evening first it is always the other session's draw: 80 of 80 in one trial, 60 of 60 in the attack's own | `e2e_vote_harness.py:796`; `e2e_grader.py:526`, `:1223` |

- **Draw order alone repairs nothing in points 1 to 3** (tried twice, stands). They agree with the sieve only when skip is 0, the window starts at the first draw and the trial uses all sessions.
- **The live loop's own grading is right** (by date and session), so is item 26's check. What is wrong is which output votes.
- **Run H** (`docs/LEADS.md`): its counted figures compared almost every pool with the other session's draw, and voted the wrong outputs too. They say little about Step 6 in either direction. I advise no re-count.

## Correction 1: point 4 alone. Can go first

Both programs put the draw names in time order after loading, with the function that item 26 uses (`pool_contract.time_order_key`), and refuse a block edge inside a date. Files: `e2e_vote_harness.py`, `e2e_grader.py`, `agents/retrain_check.py`; about 18 lines, two pinned sums in tests; all three in one landing. No stored model and no recipe changes. Check: s894a's five cases, 0 draws counted wrongly, the split date refused. Beta reads it before it lands. The gate's first real test (item 29) waits for it.

## Correction 2: points 1 to 3 together. They cannot be split

Steps 3 and 6 lay the outputs on the draws exactly as the sieve did. A target counted one way over inputs counted the other way would be a new mismatch.

| Way | What it is | Size |
|---|---|---|
| **B, my choice** | One run works on ONE session: its window, histories, training, votes. A practice run gets a made-up file with one session | practice 10 files, about 89 lines; real draws later 7 more files, about 60 |
| A | Both sessions in one run; a survivor votes only for draws of its own session | 11 files, about 135 lines |

- **Why B:** it is what the ruling on separate sessions says, needs no order rule at all, and is smaller. The window setting "both sessions" is refused in Steps 3 and 6. No change to the miner, the kernels or the 22 arrays.
- **The lost skip** is worked out again in Step 3 from the window (about 3 seconds for a million survivors) and compared with the saved match count; a survivor that does not agree is refused. Exact where the searched range is known, as in practice; real draws need that range saved (4 lines, in the count).
- **Survivors found with a VARIABLE skip** have no single skip. They abstain, counted and named, until their own list is kept.
- **A window that reaches into the holdout is refused,** or the target would count draws the sieve was fitted on.
- **Stored models** were trained the old way: a new first model is needed. Item 26 refuses to compare across the change, as it should; in practice the new first model settles that.
- **Check:** one made-up survivor in seven settings must meet its own outputs on every row in the inputs, the target and the vote (today: only in one). Then one short practice loop with stand-ins. No new test framework.
- **Switch:** on in practice at the landing, off for real draws until his word.

## Rulings touched

Separate sessions: kept, for the first time through the whole loop. No re-sort of the history: kept. 22 arrays: kept. S111 (use the skip the sieve found): its reason holds, its way of building it changes. **"offset = train_history_len": replaced; Beta's ruling says that needs a ruling of its own.** Row B131, his word "evening draws are meant to be counted": NOT closed by this. In practice the evening gets its own run. On real draws a date is published whole, so an evening pool still needs the design of B131; item 16 seals for the next midday only.

## Decisions for him, each with my advice

1. Build correction 1 now, Beta reads it before the landing? **Yes.**
2. One session for each run (way B), practice first, with a one-session made-up file? **Yes.**
3. The old rule "offset = train_history_len" gives way to "count the session's draws from the window's first draw, skip + 1 outputs for each"? **Yes.**
4. Survivors with a variable skip abstain, counted and named, for now? **Yes.**
5. On in practice, off for real draws until his separate word? **Yes.**

Later, with real draws: item 26 should then hold back the last 300 draws of that session (300 days).

**With a yes to 1 to 5:** correction 1 and correction 2 are built side by side on the Kamrui by two Claude agents, each attacked by another, then Beta. The third practice run waits for both and for his own word.
