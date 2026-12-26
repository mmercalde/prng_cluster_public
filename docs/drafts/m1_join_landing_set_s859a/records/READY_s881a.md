# READY s881a: the join, corrected after Beta's review (X-M1-JOIN R1)

## Prior record

- **Searches** on `c6ed5ce`: `grep -rlE` for `loop_trigger`, `X-M1-JOIN`, `PROMOTED`, `_watcher_retrain|prepare_retrains|_adopt_live_model`, `live counterpart`, `record_only_reason|nothing acts on it`, `TFM_WATCHER_HALT_PATH` and `[Rr]ecord-only` over the catalog, `TB_RULING_*` (takes in the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, the to-do list, backlog, leads and `docs/exchange`. Hits only for `PROMOTED` (3 files), the halt setting (4) and record-only (6 or more); seen as names or single lines. Read whole: Beta's review. Read in part: the landing set s859a.
- **ALREADY RECORDED:** Q3, Q4, Q6, Q7 and finding 1 (Beta's review); the late switch and the early refusal (`ATTACK_l185a.md`, `REPORT_s857a.md`); rows B225, B234, B235. **NEW:** the corrections. **CHANGES A RULING:** none.
- **Not searched:** `logs/` (not in git: the ruling log's line numbers are Beta's), git history, hosts, the private repository. The tracked place was checked: the approvals stand in lines 155 and 161 of the conversations file.

Base: c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1, with item 26 (`m1_item26_read_l225a`) beneath
Input sums: no fault. Proof and scratch folders: none (`/tmp/s881a_scratch`, removed)

`package_s881a.diff` is the whole join and replaces `package_l181a.diff`; `delta_s881a.diff` is what is new against it. Both rebuild the tested files byte for byte.

**The owner's approvals:** 2026-12-25, 1:21 PM and 1:44 PM: `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:7297-7328` and, tracked, `docs/drafts/practice_run_20261225/CONVERSATIONS_20261225.md:155-169`. The start word (log, line 7443) covers one workspace. **The package ships at `person`.**

## What TFM does now, in a practice run

| Case | Before (made to happen) | Now |
|---|---|---|
| **Q3.** The main stop is set while the new model votes; the workspace has no STOP | The new model went live behind the stop | The approver asks both stops, also right before going live. Nothing goes live; the present model stays |
| **Q4.** The new model is live and one read of its files fails | That draw was sealed with the old model and the run went on; one `[LOOP]` line named the fault | The draw is not sealed. The same command copies again from the journal, trains nothing, and seals once with the new model |
| **Q6.** The approver is switched on after the first seal | The new model went live on 75 hits, compared with nothing | Each request is refused with the reason, and the present model goes on sealing. The first model is not laid in the live folder |

- **What a person sees in Q4:** `[practice] REFUSED PROMOTED_MODEL_NOT_COPIED: a new model went live, but the loop could not take it over (<the fault>). <cycle> is not sealed. Repair what is named here and start the same command again: it copies again and trains nothing`. One try for each start; the run ends with code 2.
- **In Q6** he gets a `RETRAIN_REFUSED` notice and one `[LOOP]` line at each request. It uses up neither the pause nor the cap of three.
- **Also Q6:** whether the first model has seen some of the 300 draws no longer stops the start. The existing check at each request refuses until the window has moved on. Recipe, pin and file identity are still checked before the first draw.
- **Q7:** Beta's words stand in Chapter 13's record; `record_only: true` stays. **Finding 1:** the one sentence is in `docs/WATCHER_POLICIES_REFERENCE.md:137-140`.

**Real workspaces and the daemon** ask what they asked before: the new questions come only with a word that the practice loop alone gives (`agents/watcher_dispatch.py:930-955`), and a test shows it. One thing changes there too: the wording of Chapter 13's audit-only record. At `person` a run leaves the same files, commands and environments with the hand-over as without it. No new setting, wait, start condition or file kind.

**Size:** 63 program lines added, 19 removed (your mark was about 60). About 15 of the added lines are old ones that moved.

## What I ran

One process at a time, 4 GB, no swap, no card, no training. Highest memory 581 MB; nothing killed.

| File | Passed |
|---|---|
| `test_practice_loop_item54.py`, in seven parts, the three retrains last and alone | 70 (65 and 5 new cases) |
| `test_b140_loop_staged_name.py` | 35 |
| `test_watcher_trigger_approval.py` | 248 |
| `test_retrain_histories.py -k "not real_vote"` | 236 |
| `test_watcher_loop_lane_a.py`, as a script | 30 |
| `test_chapter13_storage_errors.py`, in three parts | 180 |
| `test_why_report_flags.py` | 32 |

- **The five new cases** are red on the join as it was and green now. Before and after in plain words: `probes/`.
- **Two tests changed:** the case "all draws" of the check before the first draw is now "other draws" (a file identity), and the list of messages in `test_b140...` has the new one.
- **Fixed paths:** the pointer, ledger and seal names in the seven files lie in made-up temporary folders. Two comments in `test_watcher_loop_lane_a.py` name old work folders.
- **One slip:** a call with the storage test passed the tool's 120 seconds, and the tool moved it to the background. No other test ran beside it. I edited the loop meanwhile, so I ran that file again on the final code; the table counts that run.

**Later packages:** 10 of 10 apply, no conflict, four with shifts (`refits/TABLE.md`, with the new sums).

## Limits

1. **A stop during the vote uses the retrain up,** as the workspace's STOP does today: after the stop is lifted it is not tried again, and it counts for the pause and the cap.
2. **Q4 has one way that a repeat cannot mend:** if someone changes or removes the live files after the model went live and before the loop copied them. The run then stays unsealed at every start until the right files are back.
3. **A late switch never heals by itself** in that workspace: every retrain is refused. A run that shall retrain itself needs the switch before the first draw.
4. **Stand-ins:** Steps 3, 5, 6, the votes and the clone maker. No real step, no card, not 300 draws. Nothing here measures hit rate.
5. **Nobody but me has read this change.** The other limits of `READY_join_land.md` stay.

## For the lead

- `refits/landing_texts_s881a.diff` corrects the set's READY (approvals, line places, limits 1 and 6 closed) and its proof list (the test command with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`). The request to Beta has the same gap in its test command; it is sent and answered, so I left it, and the records too.
- Two paths more land: `chapter_13_triggers.py` and `docs/WATCHER_POLICIES_REFERENCE.md`. So `landing_paths.txt`, the commit message, `todo_edit_join.py` (its list of files) and `SHA256SUMS` are to be made again.
- The proof list grows by 11 test files, named in that diff. I did not run them.
- **What forbids "on":** as before, the landing at `person`, then the owner's separate yes for the one practice workspace.
