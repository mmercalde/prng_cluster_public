# READY: the full training history, on in practice, off for real draws (row B128, part c)

Base: c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1, with the console's set (l216a), 26, the join, 27, 19, 4, 43 + 35, 8, M2, 24 and the attribution landed before it, in this order. Item 16 comes behind it.
Proof and scratch folders: none left (`/var/tmp/s889a_scratch`, removed). The folder of SER8's run `ihistc` is not known here.
**By the owner's hand:** the package changes `agent_manifests/reinforcement.json`, and `scripts/owner_land.py:87` refuses that folder. The steps are in `HAND_LANDING_history.md`.

## Prior record

- **Searches** on `c6ed5ce`, `grep -rlE` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange`: `training_curves`, `live_reports`, `X-B128C-CURVES`, `left no such reports`, `\.before-`: 0 files each; `B128`: 4.
- **ALREADY RECORDED:** the design (`docs/exchange/from_beta/X-DESIGN-1219_R1_BETA_REVIEW.md`, Q2), Beta's objections and their corrections, GAP 1 and its correction (`records/READ_s885a.md`). **NEW:** the one test, the hand landing, the log line under Limits. **CHANGES A RULING:** none.
- **Not searched:** `logs/`, hosts, SER8, the private repository, the rest of `docs/drafts`.

## What TFM can do now

When WATCHER retrains in a practice workspace, the training keeps its whole history: every round's training and validation loss for all four families and, for the neural net, each layer's gradients, activations, norms and weight counts for each epoch. Before, only the last ten rounds were kept. The console's import carries it into the records of the first training and of each retrain. The page does not draw it yet.

If a report cannot be copied, the new model still goes live, and Chapter 14 never reads an earlier training's report as the new model's.

**On in practice.** WATCHER adds the switch itself, on both roads (`agents/watcher_dispatch.py:483-484`, `agents/watcher_loop.py:2548-2549`). The first training of a practice workspace is started by hand and needs `--enable-diagnostics --diagnostics-level full --training-curves`. A workspace that exists keeps its older programs.
**Off for real draws, and what forbids it there:** the shipped setting is `false` (`agent_manifests/reinforcement.json:210`), and WATCHER adds the switch only when the workspace carries the practice marker and the graded draws are its own made-up stream's (`is_practice_workspace`, `agents/watcher_loop.py:412-420`). A person who types the switch or changes the manifest turns it on; that needs the owner's separate yes.

## The owner's approvals (`RULING_LINES.txt`)

- **2026-12-19**, the design "with all of Beta's conditions" (approved 11:14 PM, 11:15 PM block, item 6): "separate train-only accumulator, gaps and terminal/restored states marked, 2 MiB cap favouring Q1, the three-way parity test. Built only after O2 lands."
- **2026-12-25, 9:46 PM:** "Yes. When I post betas recommendations here it's with MY implied consent", to Beta's words of 9:37 PM: "Enable full recording by default for initial practice training and all subsequent practice retrains. [...] Keep the production default unchanged until separately authorized."

**One condition is not yet shown:** the three-way parity test is written, but no run of it on the real trainer is known here (line 1 of the proof list, `-k fit`). It must be green before the landing.

## Beta and the readers

Thread `X-B128C-CURVES`, R1, 2026-12-26: hold for Q1 and Q3 (both LIVE), Q4 needs evidence, Q5 a suggestion, Q2 and Q6 no objection. There is no second Beta round.

| Point | Corrected | Read by |
|---|---|---|
| Q1: the practice import lost the history; output gradients thinned too early | s884a | s885a: closed |
| Q3: an old report graded as today's | s884a | s885a: closed; it found GAP 1, the next row |
| GAP 1: every copy worked, but the training left no report of that name, and the earlier one was read | s889a, with s885a's own lines | its test, red before and green after; no further reader, by the advisor's word (2026-12-26, 2:52 AM) |
| Q4: three-way comparison | s884a wrote it; Beta and s884a ran it on small loops only | owed, see above |
| Q5, point 2: false reasons | s884a | s885a |
| Q5, point 1: stricter checks on altered records | **parked** | |

## What s889a changed (`delta_s889a.diff`, beside this folder)

- `agents/retrain_check.py`: 7 lines in, 5 out, as s885a wrote them. The look for earlier reports now follows every copy. When the copy was whole, `live_reports_error` says "this training left no such reports".
- `.gitignore`: 1 line, for the renamed files. Chapter 14: 1 sentence.
- One test beside its neighbour: a family without a report; the pointer's winner without one; a compare summary alone; and a control where nothing is missing.

## Limits

| Limit | From |
|---|---|
| About 111 retrain records with full histories fill the console's 100 MiB. The import still ends with code 0 but says `OVER THE LIMIT`, and the copy to SER8 stops | s885a |
| When no report is there, the health check says "Diagnostics not enabled for this run"; the true reason is in the PROMOTED record | s884a |
| A kill or a failed write just before PROMOTED can leave `live_reports_set_aside` incomplete; the renamed files are still there | s884a, s885a |
| If a rename fails, the old name can still be read; the record says `STILL THERE` | s884a |
| This training's own report can be set aside, only behind two disk errors; its bytes stay | s885a, NIT 1 |
| Someone else's training between two looks at one promotion can overwrite the first file set aside | s885a, NIT 2 |
| A first training's record that is too large has no test | s885a, NIT 4 |
| When the copy was whole, the log line (not the record) still reads "these reports of its training are not in the live folder: all" | s889a; not changed, the order allowed no other program line |
| The weights themselves are not kept for each epoch, only norms and 32-bin counts | row B128 |

## Landing

34 paths (`landing_paths.txt`), 35 with `PROOF_RECORD.md`; by force none. The package applies without a shift; item 16's package applies without a shift behind it, and its sums hold.
`landing_list.txt` holds the sum of `tests/test_practice_loop_item54.py` behind the whole row, with the test lines that s888a added to the join: `bdff7eccaaf2...`, 2,182 lines (s888a; worked out again by s890a).

**Tests on this tree** (one process at a time, no card, highest peak 583 MB): `test_retrain_histories.py -k "not real_vote"` 253; `test_training_curves.py -k "not fit"` 23; `test_console_o2_practice.py` 16, 4 skipped; the two history cases of `test_practice_loop_item54.py` 2; `test_todo_landing_check.py` 23. What is owed stands in `PROOF_LIST_history.md`.

Nothing here measures hit rate.
