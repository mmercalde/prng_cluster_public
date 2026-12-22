# READY_s515a corrections (s523a)

Base: 13a9023c5e0429ea478d85597e8829dbb420aef1

Source READY: `~/tfm_inbox/kr/s515a/u2_r3d_20261221/READY_s515a.md` (SHA256SUMS in that folder checked OK).
Corrected copy: `READY_s515a_corrected.md` in this folder. Line numbers below are the OLD READY's.
R2 = `docs/exchange/from_beta/X-U2-DRAW-SOURCE_R2_BETA_REVIEW.md`. Order: owner 2026-12-21 5:08 PM block,
items 2 and 4 (`blk1708.txt`; RF:4195, RF:4197).

Nothing else in READY was changed. Six text replacements, each matched exactly once (script
`~/s523a_scratch/make_ready.py`; `diff` of old against new is `~/s523a_scratch/ready.diff`).

| # | Old line(s) | New text (summary; exact words in the corrected READY) | Beta R2 sentence that orders it |
|---|---|---|---|
| a | none; added after old :280 (Limits, after item 6) | New limit 7: "A draw accepted in one run can be skipped as never drawn in a later run when the official page's history no longer reaches its date (Beta R2 Q2, Q4). Owner 2026-12-21 5:08 PM: a stated limit, measured in the dry runs. U2 keeps no memory of keys it accepted but could not yet append." | R2:55 "a draw accepted in one run and skipped as never drawn in the next." |
| b | :266-268 (limit 2: "until 7 days after its own draw time, plus up to one run interval (measured: passed 170-222 h ...)") | "for at least 7 days after its own draw time. The 7 days is a minimum, not a fixed time": "plus up to one run" holds only when every other test and the cut let the walk move; a failed covering page or missing ruling 2 sources can hold it with no end. Beta's figures: of 1,055 skips crossed by simulated appends (`res_1` to `res_6`), 285 took longer than 172 h, the longest 222 h. | R2:92 "the seven-day wait is a minimum." and "285 took longer than 172 h, with a maximum of 222 h." |
| c | :219 ("passed at 27.5-35.5 h") | "passed at 26-35.5 h (the earliest, 26 h: `hunt/r/res_7.json[35].lost[0]`, the April 9 evening; Beta R2 finding 3)" | R2:94 "`hunt/r/res_7.json[35].lost[0]` gives 26 h for April 9 evening" |
| d | :198 (simulation description) | Added: "Sites never drop a row once shown and coverage only grows, so the simulation cannot show limit 7 (a draw accepted, then skipped; Beta R2 Q9)." | R2:86 "Every site retains each posted row, coverage grows" and "That excludes the Q2/Q4 histories." |
| e | :269-270 ("about five or six notices ... (from the code; not counted per slot in the simulation)") | "That count is an estimate from the code; the simulation counts requests on each poll, repeats within one period included, not distinct notices per gap (Beta R2 finding 2)." | R2:92 "The five or six notices are an estimate." |
| f | :265 (limit 1, N3: "A loss needs every other source that could add the slot to be read and lack the row too.") | "A loss needs only the sources that qualify under ruling 2 to be read and silent for the date, with no visible row on any other live page; not every other source (Beta R2, remaining limits)." | R2:96 "N3 needs silence only from the qualifying sources" and "“Every other source” in request:156 overstates the requirement." |
| g | :292-294 ("For the owner" item 2, "Nothing to add elsewhere") | "No registry, manifest or config file names U2's waits today. That is not "nothing to add" (Beta R2 finding 1): REV9 section 12 requires each source setting in the committed scraper configuration, required before any request, with the config's sha256 in the local step record and the stage report. Registering `never_drawn_wait_seconds = 604800` there, with the other three, goes on U4's checklist (owner 5:08 PM item 3)." | R2:5 "The claim “Nothing to add elsewhere” in `READY_s515a.md:292-293` is too broad." |

## Where the review and the task differ

- **f.** Beta's N3 sentence points at the R2 request (request:156), not at READY. READY :265 holds the same words, so
  the correction is made there. Beta's wording is followed: "silence only from the qualifying sources and no visible
  row on any other live page" (R2:96).
- **b.** The task says the 7 days is a minimum and to use Beta's figures. The old "measured: passed 170-222 h" bracket
  was replaced by Beta's own figures (1,055, 285, 172 h, 222 h, R2:92). The 170-222 h figures in the simulation table
  (old :204-209) are unchanged; Beta does not dispute them.
- **c.** Beta corrects only the earliest pass (26 h) and says "The counts and rounded first-show range stand" (R2:94).
  The upper end, 35.5 h, was not checked by Beta and is kept.
- **g.** Old :101-104 ("Registered elsewhere: nowhere ... Nothing for the lead to add") was left as it is. It is about
  what the lead adds at this landing, which is still nothing, and it points to "For the owner" item 2, which now
  carries the correction. The task names only item 2. The lead may want to change :103 too; that is the lead's call.
- Old :216 ("Every other drawn slot that some site showed ... was stored or is still held") is about the simulation's
  worlds and is left; correction d states why those worlds cannot show limit 7.
