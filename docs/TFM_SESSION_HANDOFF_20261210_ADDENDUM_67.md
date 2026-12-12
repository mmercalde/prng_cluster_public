# TFM session handoff 2026-12-10, addendum 67

Written 2026-12-11 at 09:18 PST (`date` on VM101 read 09:17:52 one step before). Follows addendum 66; where they differ, this governs. Main `336063b`, clean.

## Owner 09:17 (verbatim in the ruling file)

REV9, three points (the "open for the owner" items of s270a):
1. "Yes. The reopened-shorter or changed floor-log notice repeats every 24 hours and ends only when I mark it handled."
2. "Yes. A staged file's name counts as holding an unreleased draw value. Keep it out of backed-up logs until the draw is released."
3. "Yes, same row. Whole-machine images and Drive copies are covered. Since an image cannot skip one folder, write it as timing: no image or Drive copy is taken while a draw is staged and unreleased."

"Interim: not now. Size B137 first." "B137 five design questions: hold them, I will answer separately."

Lead note: B137 is already sized (s269a, addendum 64; reported to him 09:05). Told to him at 09:18 so that "size first" is not read as still owed. The interim stays not built. The five questions are held until he answers.

## Done

- **s274a launched 09:17** (documents only, 90 turns): enters the three points in REV9 on top of s270a's file (sha `5bac6fbb...`); lists every place a staged version's name is printed or logged before release; states the timing rule for images and Drive copies and what takes them today; updates the proposed backup row text to hold points 2 and 3.
- Point 2 may need a change to landed code (`scripts/stage_release.py` prints the version name when staging); the agent is told to say so plainly, not to change it.
- Point 3 meets the daily loop: with a 1-hour wait between grading and release each day, a draw is staged and unreleased for part of every day; who enforces the timing is left for the lead and owner if his words do not settle it.

## Running at 09:17 (from `ps`)

s268a (one-dataset attack), s271a (console attack), s272a (B94 attack), s273a (B123 attack), s274a (REV9).
