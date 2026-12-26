# The join of the learning loop and WATCHER's approver (M1 items 25 and 31): landing set (s859a, 2026-12-25; brought up to date by s886a, 2026-12-26; test assertions added by s888a and one test line by s890a, the same day)

Base: main `c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1` (item 20 part b is on it), then item 26 (as of l225a), which lands before. The console's practice view (l220a) shares only the to-do list and may land before or after item 26. Proof and scratch folders: the finisher's on VM101, named on his board with the byte check
Beta, thread `X-M1-JOIN`, R1, 2026-12-26, is back: Q1, Q2 and Q5 no objection; Q3, Q4 and Q6 objections, called LIVE, corrected by s881a (`records/READY_s881a.md`) and read by s883a (`records/READ_s883a.md`: BREAK 0, GAP 1, NIT 4, can land); Q7 and finding 1, the wording as Beta asked. No second round.
**The owner's two approvals:** 2026-12-25, 1:21 PM and 1:44 PM, `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:7297-7328` (not in git) and, tracked, `docs/drafts/practice_run_20261225/CONVERSATIONS_20261225.md:155-169`. The separate start word (the log, line 7443) covers one workspace. **The package ships at `person`.**

## Prior record

- Searches: those of s859a in `REPORT_s859a.md`; those of the correction and of its read in the two records named above. Again on `c6ed5ce` (s886a), `/bin/grep -rlE` over the catalog, `TB_RULING_*` (takes in the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, the to-do list, backlog, leads and `docs/exchange`: `M1-JOIN`, `loop_trigger`, `retrain_swap`, `nothing acts on it`, `s881a`, `1:44 PM`: 0 files each.
- ALREADY RECORDED: the package, its attack, its correction, the read and the limits (`records/`); the approver (row B225), the practice loop (B234), item 26 (B235).
- CHANGES A RULING, by the owner's own words below: "loop requests are record-only" (2026-11-30, `docs/TODO_CONSOLIDATED.md`, the item 6 row "Loop wiring"), and, in practice only, that a language model's check must accept a request first.
- NEW: this set. No new row. Not searched: the ruling files in `logs/` (their line numbers are Beta's), git history, hosts, the private repository.

## What TFM can do now

In a practice run on made-up draws TFM retrains itself, without a person. Chapter 13 asks. WATCHER's approver decides. Item 26 trains once in a clone and compares the new model with the live one on the same 300 draws. The same draw is then sealed with whichever model is live. After a refusal, a failure or a cut, the old model seals and the run goes on. Once a new model is live, no draw is sealed with the old one, except one draw, if the promotion's own line in the journal could not be written; the next draw seals with the new model, without a second training.

Shown with stand-ins for Steps 3, 5 and 6, the votes and the clone maker. Nothing here measures hit rate.

**The owner, 1:21 PM:** "The November 30 record-only restriction is amended to allow the learning loop to pass retraining requests to the existing approval system. Land with approval set to "person"." And: "Authorize autonomous approval separately for the 300-draw practice run. Real-draw autonomous approval requires separate owner authorization."
**1:44 PM:** "Permit WATCHER to act directly on Chapter 13 retraining requests without LLM approval in synthetic practice runs only. Preserve the agreed 50-draw cooldown, three-approval limit and existing model acceptance safeguards." (In full: `records/OWNER_WORDS_121PM.txt`, `OWNER_WORDS_144PM.txt`.)

## How it works

`loop` = `agents/watcher_loop.py`, `approval` = `agents/watcher_trigger_approval.py`, `runner` = `scripts/practice/run_practice_loop.py`, `check` = `agents/retrain_check.py`, `dispatch` = `agents/watcher_dispatch.py`. Lines are those after this landing. Tests are in `tests/test_practice_loop_item54.py`.

| Step | Where | Test |
|---|---|---|
| Just before the cycle's own Step 6, the loop hands Chapter 13's request over, in practice only | `loop:2051-2052`, `:2121` | `:1628` |
| One bound request per cycle, with the word `loop_trigger` | `loop:2166-2187` | `:1792` (five kills) |
| That word counts in a practice workspace and for its own stream only | `approval:707-710`, `loop:396` | `:2012` |
| The loop takes over what went live, checks each sum and seals from its own copy; if it cannot, the cycle stays unsealed | `loop:2189-2243`, `:2153-2159` | `:1717` (every answer once), `:1882`, `:2088` |
| Both stops of a practice run are asked by the approver too, also right before going live | `dispatch:942-948` | `:1837` |
| No retrain when the model that seals does not stand in the live folder | `loop:2202-2223`, `dispatch:951-954` | `:1916` |
| Refused or failed: the old model seals | `loop:2149-2164` | `:1698` |
| At `person` a cycle is what it was | `loop:2130-2133` | `:1985` |

No second approver, queue, training or switch.

## It lands off

`trigger_approver.retrain` is `person` (`watcher_policies.json:215-217`). **What forbids on:** the first model it compares with must be made after item 26 has landed and without the last 300 draws, and the owner asked for a separate yes. **The 300-draw practice run turns it on**, in its own workspace only, with that yes.

**Real draws are unchanged but for one text:** the reason in Chapter 13's audit-only record has Beta's new words, and `record_only: true` stays (`chapter_13_triggers.py:700-703`). `loop_trigger` is refused there as `UNVERIFIED_PROPOSAL`. s883a compared a run at `person` with the tree without the join: no file more or less; different were the changed programs, that text, a process number and folder names.

## How to turn it on, for that run

After `setup` and before the first `run`, in the workspace's own `watcher_policies.json`: `trigger_approver.retrain` `watcher`, `retrain_histories.mode` `on`, `acceptance_rules.cooldown_runs` 50, `trigger_approval_limits.cooldown_graded_draws` 50 and `max_streak` 3. All commands: `records/READY_l178a.md`, "The practice run's file", with these three conditions, which go before its text:

1. **The switch is set before the first draw.** Set later, every retrain is refused with the reason and the present model goes on (limit 1), as `READY_l178a.md` says.
2. **The first model's Step 5 gets `--binding-run-id`** (`meta_prediction_optimizer_anti_overfit.py:4903`). The command in `READY_l178a.md`, point 2, leaves it out; the run then stops before the first draw and names it.
3. **`retrain_histories.mode` is `on`.** If it is `off`, nothing stops the run, and every retrain is refused (limit 2).

After the second draw, read `loop_runs/<cycle>/retrain.json`; stop the run if it says "prevented" or `INVALID_LIMITS`.

## Limits that hold

Limits 2 to 10 are, shortened, in the words of `records/ATTACK_l185a.md`; 12 to 17 are from s881a and s883a. The line places are those of the corrected package on item 26 as of l223a.

1. **The late switch:** closed by s881a. A switch set after the first seal is refused at each request, with the reason; the first model is not laid in the live folder. It does not heal by itself in that workspace.
2. **GAP 1:** "the check before the first draw does not name everything that refuses every retrain" (`runner:192-209`). The run started, sealed and refused every retrain with: `retrain_histories.mode` `off` (`dispatch:624-625`), a limit of 0 (`approval:1145-1146`), `broken_floor` missing (`dispatch:617-619`), a program of Step 3 or 5 that differs from the committed one (`check:563-565`). "It is loud, with one notice and one `[LOOP]` line at each draw."
3. **GAP 2:** "after a cut, the record can say "the old model seals" when the new one does" (`loop:2160-2163`). "No wrong model. Anyone who counts accepted retrains from `retrain.json` counts one too few."
4. **NIT 1:** "Five planted faults pass the package's tests" (2, 6, 9, 10, 11 of its table). Fault 6 matters most: "an error in the hand-over could be swallowed without a word and no test would notice" (`loop:2149-2150`).
5. **NIT 2:** "A notice at nearly every draw after a refused retrain." The pause of Chapter 13 starts only when a model goes live (`loop:2240`; the notice, `approval:865-867`). 198 notices in 199 draws, 4 of them refusals.
6. **NIT 3:** closed by s881a. A first model that has seen some of the 300 draws stops no start; the check at each request refuses until they have moved on.
7. **NIT 4:** "A refused write of `retrain.json` ends the run" (`loop:2161`, outside the `try`). "The same command went on and nothing was lost."
8. **NIT 5:** "A request for Steps 1 to 6 is dropped without a word" (`loop:2178-2179`). Chapter 13's own record of it stays in the cycle folder.
9. **NIT 6:** "The approver reads every old request again at each draw" (`approval:1155-1163`). Estimated for 300 draws: 18 minutes beside the real steps, about 8 of them in the approver.
10. **NIT 7:** "An approval can stand as "interrupted" although its model is live", after a cut before the approver's own record (`approval:671-673`). "The model, the seals and the count towards the cap were right."
11. From the builders: a kill between the approver's "intent" and "started" lines makes later retrains wait for a person while the seals go on; Chapter 14's health check does not run on this way.

12. **A main stop or the workspace's STOP during a retrain uses it up:** after the stop is lifted it is not tried again, and it counts for the pause and the cap. NIT 3 of s883a corrects limit 1 of `READY_s881a.md` here: a stop at the start of Step 3 uses only the pause.
13. **Live files changed or removed by someone** after a model went live and before the loop copied them: the run stays unsealed at every start until the right files are back (s881a).
14. **GAP 1 of s883a:** the one draw named under "What TFM can do now": the write of the `PROMOTED` line is refused once, or the machine goes down in the middle of it (`loop:2189-2195`). s883a's tried code change is not put in, because it would stop the run where Beta wants the last good model kept.
15. **NIT 1 of s883a, closed but for one:** the package's own cases caught 4 of its 9 planted faults (`READ_s883a.md`); with the test lines of s888a they catch 8. New: the scored rows or the model file no longer compared (`:1916`), a replaced live record taken for "nothing to copy" (`:1882`), copies of earlier cycles forgotten (`:2088`). Not caught: the recovery after a kill asks only the workspace's STOP. That question does not decide what goes live (see 16); it only holds back the Step 6 after it, which seals nothing. No program line changed.
16. **NIT 2 of s883a:** a main stop after the `PROMOTING` line does not hold the going live back; the model is then live and whole, and the seal waits.
17. **NIT 4 of s883a:** the package's own `person` test compares this build with itself, the hand-over taken out; s883a's comparison with the tree without the join stands above.

**Who checked what.** Built by Claude agents: route s848a, l178a, fitted to item 26 by l181a. Attack l185a, before item 26's later corrections (l186a, l223a): BREAK 0, GAP 2, NIT 7; its NIT 3 is closed, the others are stated here. Beta R1: three objections, corrected by s881a on item 26 as of l225a. s883a, who built none of it, read the correction: BREAK 0, GAP 1, NIT 4.

**Statements of older records that are overtaken** (the records stay as they were written):

- `REPORT_s859a.md`: "ready but for Beta's answer"; "never been tested with item 20 part b" (s881a and s883a tested with it); five package files (now nine); its point 2 on the late switch; its point 3, the policies reference not changed (now it is).
- `records/REPORT_s857a.md` and `records/ATTACK_l185a.md`: a late switch puts the new model live without a comparison; the check before the first draw stops a run for one draw too many (NIT 3).
- `records/READY_l178a.md`: the Step 5 command without `--binding-run-id`; "nothing acts on it".
- `records/READY_s881a.md`: limit 1 (see 12); limit 5, "nobody but me has read this change"; "two paths more" and, in its table, 25 paths (it is three more, with `agents/watcher_dispatch.py`, and since s890a `tests/test_watcher_safety_repairs.py`; 29 paths in all).

**Not run:** real Steps 3, 5 and 6, the real clone maker or vote program through the loop, a card, 300 draws, and the test files of `PROOF_LIST_join.md` whose "passed so far" says none, among them the 11 added ones, when the package was written; `ijoinb` below has since run 50 files.

**The proof on SER8 (`ijoinb`): 50 files, 46 green, 4 red.** Three are red in BASE too, with the same failure: `tests/attack2_item7/test_io_apply.py`, `tests/test_registry_ll_register.py`, `tests/test_s172_run4_routing_patch.py`. The fourth was the package's own: `tests/test_watcher_safety_repairs.py`, gate R3-SCAN, counts the calls of the main stop's helper in `agents/watcher_dispatch.py`. Item 26 leaves 8, the join 7, because the approver's `halted` and the recovery's now share one function (`dispatch:942-948`, handed over at `:960` and `:964`). Every place still asks. s890a corrected the number, with a comment, and no program line: 20 of 21 before, 21 of 21 after. `ijoinb` ran on the package without that line (`a548071b...`).
