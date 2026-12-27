# Every new stop of the package (s915a, point 3)

The question for each: **who meets it when nothing of this setting is there?** "Nothing" means a folder without a marker, an old practice, a real workspace, or a retrain's clone of one of them, and rows without a place. Counted: every `raise`, exit and refusal that the package adds to the 19 program files: **37**. How: the added lines of `diff base new`, searched for `raise`, `sys.exit`, `return _checkpoint_boundary_refusal`.

**Answer: 1 of 37 can be met without the setting, stop 1.** By reading, and run where a test is named.

SA = `utils/sequence_alignment.py`.

| # | Stop | Who, without the setting | Why |
|---|---|---|---|
| 1 | SA:161 `_marker`: the marker is there and cannot be read (cut off, no JSON object, its `practice` part is no object) | **A folder with a damaged `loop_workspace.json`, also a real one, and a retrain's clone of it. Programs: Step 3's job maker, Step 5, Step 6, the vote harness, the attribution** | Intended (Beta, 5:24 PM). A folder without a marker does not meet it. No program writes such a marker; the loop refuses the first two kinds itself |
| 2 | SA:82 `outputs`: row not behind the last hit | nobody | called with placed rows only |
| 3 | SA:129 some rows with a place, some without | nobody | returns before it when no row has the key |
| 4 | SA:139 a place is damaged (nine wordings of `_fault`) | nobody | as 3 |
| 5, 6 | SA:142 another split; SA:146 another session | nobody | as 3 |
| 7 | SA:179 the setting asked for in a folder that is no synthetic practice | nobody | the line before returns "off" when the marker does not ask |
| 8 | SA:193 rows without a place, model or folder with the setting | nobody | needs the key in the model's record or the folder's setting |
| 9 | SA:196 placed rows, model's record without the rule | nobody | needs placed rows |
| 10 | SA:210 vote for a draw before the split | nobody | `votes_at` returns None first when no row has a place |
| 11 to 18 | SA:303, 320, 336, 339, 341, 343, 346, 359: shared seed, other draws, other generator, other session, a window that reaches into the holdout, too few draws behind it, skip range, other hit counts | nobody | all in `attach`, which only the job maker calls, behind `if aligned:` |
| 19 | job maker `:46`, passes on 1 and 7 | as 1 | a folder without a marker returns "off" before it |
| 20 | job maker `:230`, placed rows in a folder without the setting | nobody | only `attach` writes a place |
| 21, 22 | worker: no holdout; the target could not be made | nobody | behind `any(... "sequence_alignment" in row ...)` and `if places:` |
| 23 | worker: a failed batch does not go on one by one | nobody | behind `if places:`; without places the old way (0 different in the clone of an unmarked folder, one by one included) |
| 24, 25 | Step 5: rows without a place; the exit that passes on 1, 7 and 24 | nobody; the exit: as 1 | asked only where a marker is, and 24 only where it says practice |
| 26, 27 | Step 6 `_places_here`: rows and folder do not agree | nobody | both need the setting or placed rows |
| 28, 29 | Step 6: the two refusals that pass on 1 to 9, 26 and 27 | nobody; the first: as 1 | |
| 30 | retrain check `:491`: one model with the setting, the other without | nobody | asked only when the recipe differs already, so there was a stop here before; it says why |
| 31 | harness, arm `per_skip` | nobody | needs placed rows |
| 32 | harness, passes on 1, 3 to 6, 8, 9 | nobody; as 1 | |
| 33, 34, 35 | miss report, ranker, screen | nobody | need placed rows |
| 36 | set-up `run_practice_loop.py`: the slots | nobody new | without the option the condition is main's; the sentence is longer |
| 37 | set-up: first model and set-up differ in the setting | nobody | needs one of the two to have it |

**Taken out by this round:** "its source has no marker". Everybody without the setting met it: the live folder's clone, in the job maker, Step 5 and the harness. This was BREAK 4.

**Stops that are no new line:**
- `loop_attribution.py:68` calls the check and lets 1, 3 to 6, 8 and 9 through: as there.
- `agents/retrain_check.py`, "the recipe has changed since the live model was made" (on main already). The recipe holds the sums of the program files, and the package changes four of them. **So the first retrain check against a live model that was made before the landing is refused once more, on real draws too: "Nothing was trained; the live model stays"** (`logs/q2_safeguard.log`, first case). Every landing that changes these files does the same. It stays so until a model is made with the new programs.
- `attribution_cycle.py`: the fixed sum of the miss report, on main already; it now holds the new file's sum.
