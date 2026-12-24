# RF:2485, the scraper's 14 points (s723a, 2026-12-23)

Not about B137. Answer to point 8 of brief s723a. Nothing here measures hit rate.

## Prior record

- Read: `ruling/OWNER_RULING_four_track_lanes_20261209.txt` (the brief's copy of `logs/e2e_session/`, sha256 checked by `SHA256SUMS_lead`), lines 2440-2525.
- Searched: `grep -n -iE '14 (open )?points|fourteen|15.minute|15 min|ask interval|interval'` over that file; `/bin/grep -rln -iE '14 (open )?points|the 14 points'`
  and `/bin/grep -rn -iE 'asking interval|starting at 15 minutes|15 minutes'` over `docs/`; `/bin/grep -rn 'STATUS_s419a' docs/`.
- Found: `docs/TFM_SESSION_HANDOFF_20261211_COMBINED.md:58` (nine open points of 2026-12-11, point 7 the interval); `STATUS_s419a.md`, named by
  `docs/exchange/to_beta/X-U2-DRAW-SOURCE_R1_ALPHA_REVIEW_REQUEST_draw_source_decide.md:22` (sha256 `e7b4f91b75139c0c…`), not on main. I read its section A2
  (lines 99-120) at `~/tfm_inbox/s419a_20261219/STATUS_s419a.md`; four copies on this machine have the same sha256 prefix `e7b4f91b75139c0c586a`.
- Labels: every point below is ALREADY RECORDED (`STATUS_s419a.md` A2; items 1-9 also REV9 §14 and `READY_s288a.md`). CHANGES A RULING: none.
- Not searched: the host, ser8 archives, the private repository, the lead's chat. **The lead's message that RF:2485 answers is not in the ruling file**:
  the file goes from the owner's 11:02 AM request (RF:2474, "Scraper: send me the 14 open points as one message with your recommendation on each.")
  to his 11:18 AM answer (RF:2478, RF:2485) with nothing between.

## What RF:2485 says

> "2. Scraper, the 14 points: accepted as you recommend, except point 4, which I hold. Tell me in one line: can a raw fetched page that contains an unseen
> draw be copied to the Zeus backup, the private GitHub repo or Drive before that draw is released? Point 8 (last image) is mine. Point 15: B140 goes to
> Beta before commit, so it is built by Claude or Gemini." (owner, 2026-12-19 11:18 AM, RF:2478 header, RF:2485)

Point 4 was ruled later: "Scraper point 4: ruled YES. Raw fetched pages count as unreleased and start a hold." (RF:2521)

## The points, as numbered in `STATUS_s419a.md` A2 (written 2026-12-19, before 11:02 AM)

The numbers match what RF:2485 names: point 4 is the hold question it asks about, point 8 is the last image, point 15 is B140. A2 has 16 items. Item 2 is
"listed here and not asked now" and item 16 is "lead only (not the owner)", which leaves 14 for the owner: 1 and 3-15. That this is the list the lead
sent is my reading of those three matches; the message itself is not in the file.

| # | Point (one line) | Alpha's recommendation | RF:2485 |
|---|---|---|---|
| 1 | What the whole-machine image waits for until the wider rule is decided | the 09:52 rule (waits while a draw is staged) | accepted |
| 2 | The wider image rule (item 49), ways A and C | not asked: his decision after the dry-run reports (12:30 ruling) | not among the 14 |
| 3 | How he sees `IMAGE_WAITS` when VM101 does not answer | the step's log on the Zeus host, plus the line written to VM101's notice file at the first answer | accepted |
| 4 | Whether the §5.7 raw files start a hold for the archive rule | no | **held**; ruled YES at RF:2521 |
| 5 | A withdrawn version or quarantine file at or before the frontier | it holds no unreleased draw | accepted |
| 6 | The Drive copy's archive rule: the backup's "changed since the hold began" test? | yes, one shared check | accepted |
| 7 | **The image step's asking interval** | "a setting on the host, starting value 15 minutes (Alpha's number)" | **accepted** |
| 8 | A last image before the step is installed | make it | "mine" (a host action, his) |
| 9 | The carried mechanism readings (`READY_s276a.md` items 6-14) | take REV9's text as written | accepted |
| 10 | Who builds U4's per-site page parsers, and from what pages | options (a) synthetic fixtures, (b) an approved layout-only fetch, (c) other; no single recommendation in A2's text as read | accepted "as you recommend" |
| 11 | The minimum page size for an adjudication entry | keep it as written; decide after the dry-run page counts | accepted |
| 12 | No unit adds the ledger's target-order refusal | options: add it to U7, or a stated limit | accepted "as you recommend" |
| 13 | Which proof a scraper unit lands on | the targeted proof, with REV9 §9.7's network block and porcelain check in each unit's own gate | accepted |
| 14 | The state backup is a different script; B139 from `c53161dc`, `_briefs/` in rule 4? | yes to both | accepted |
| 15 | B140 and Beta | none ("the lead's or owner's class call") | ruled: goes to Beta before commit, built by Claude or Gemini |
| 16 | Three pieces to build first (lead only) | lead's call | not an owner point |

For rows 10 and 12, A2 lists options; whether the lead's message added a recommendation is not in the file.

## The 15-minute interval

**Yes, among the accepted points, as point 7**, if the lead's message kept A2's numbering (the three matches above say it did). A2's line, word for word
(`STATUS_s419a.md:110`): "7. **The image step's asking interval.** Recommendation: a setting on the host, starting value 15 minutes (Alpha's number).
*Blocks:* the image step." The same point on 2026-12-11 (`docs/TFM_SESSION_HANDOFF_20261211_COMBINED.md:58`): "(7) the image step's asking interval, a
host setting starting at 15 minutes (the agent's number, not his)". RF:2485 accepts all points as recommended except 4 (held) and 8 (his); 7 is neither.
