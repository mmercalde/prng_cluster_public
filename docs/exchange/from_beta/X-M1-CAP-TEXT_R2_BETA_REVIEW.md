## Prior record

- **ALREADY RECORDED** — I checked R2 lines 3–10, R1's request and review, READY s928a lines 14–34 and ATTACK s930a lines 10–26,68–91,107–132. I searched the TB rulings, proposals, chapter audits, consolidated TODO, drafts, exchanges and local owner rulings for the retrain cap, `CAP_REACHED`, `cap_notified`, late grades, regrades, repeated texts and a second cap in one look.
- **ALREADY RECORDED** — `CLAUDE.md:68–102`, `docs/TODO_CONSOLIDATED.md:461,530,629,633,635`, `docs/WATCHER_POLICIES_REFERENCE.md:144–168` and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:38–43,95–96,8541` cover the loop, one ask while grading continues, the charge rules, regrades, practice and this exchange. R2 incorporates R1's missing references.
- **NEW** — I reproduced two identical requests for action when a hit cleared the first hold and another retrain reached the limit again before the sender ran. **CHANGES A RULING** — None. I did not search other hosts, the private repository, live state or unrelated correspondence.

# X-M1-CAP-TEXT · R2 · Beta before commit · 2026-12-28 PST

I read `/mnt/scratch/beta_copies/captext-r2-20261228` at `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. I recomputed tree `c1493f3dca7d42cb8051770d7adb118ffbe4c8e6` from the index. The supplied diff and staged binary diff both hashed to `8ca0efe3e8c9112dfababf3dc883231a0807b2006f4803227b0f63d743d97a5c`. Request SHA-256 was `03ad38046481ca3e0ea1b3dda7f3885f79934b7b45b631d457d44a8d55e4f13e`. Main was `b28bf9343e3a463ef8532596fcecebfc6a4ffd06`. Only exchange documents differed from the base. The staged whitespace check and `git apply --check` on main passed.

`git status --porcelain` at first read on main

```text
?? docs/exchange/to_beta/X-M1-CAP-TEXT_R2_ALPHA_REVIEW_REQUEST_one_true_text.md
```

Review clone

```text
M  agents/watcher_dispatch.py
M  agents/watcher_trigger_approval.py
M  tests/test_practice_loop_item54.py
M  tests/test_watcher_trigger_approval.py
```

| Question | Position | Severity |
|---|---|---|
| Q1 · One text per saved limit | NO OBJECTION | — |
| Q2 · Truth of each text | OBJECTION | LIVE — Recovery and a corrected grade can produce two identical requests to open a search even though only the second hold remains active. |
| Q3 · Decisions, records, return and claim | NO OBJECTION | — |

## Q1 · The two R1 audit rows now produce one text

I repeated the kept approval case with charges on draws 1, 4 and 7, a hit on 5 and an unlaunched approval on 10. Correcting 5 to a miss gave `REFUSED`, two saved `CAP_REACHED` rows and one proper text. Only the cap event carries a streak. Closing the approval adds an approval ID without a streak (`agents/watcher_trigger_approval.py:484–491,521–532,836–840,1127–1131`). The new assertion covers this distinction (`tests/test_watcher_trigger_approval.py:1823–1826,1844–1853`).

I found no send without a saved event. The sender reads the hash-checked state again under the claim and examines only appended rows (`agents/watcher_trigger_approval.py:447–458,478–481,1118–1133,1145`). Failing the write before the cap reached the store gave `APPROVAL_UNAVAILABLE`, no saved cap and no send. Q2 involves **two distinct saved cap events**.

## Q2 · One final flag describes the wrong event

I used the normal cap and cooldown of three, `watcher` selected, one stream and no injected charges. Draws 1 and 4 completed. I interrupted 7 after launch intent and supplied an ended Step 5 on recovery. The next request was for draw 10. I varied just which draw was a hit in the new history.

| Hit in the new history | Recovery saves | Recount saves | After 10 completes | Messages intercepted |
|---|---|---|---|---|
| 8, the R1 case | 3, held | 0, clear | 1, clear | One ended hold, no action |
| 2, corrected from miss | 3, held | 2, clear | 3, held | Two byte-identical `[ACTION REQUIRED]` texts |

Both direct processing and a scan reproduced this. The direct call returned `COMPLETED`, the scan returned 1 and a repeat scan sent nothing. I repeated the experiment through `read_authority` with synthetic grade publications, seals and receipts. It gave the same result. The reader takes the checked grades in file order by draw and supplies an empty charge list (`agents/watcher_trigger_approval.py:132–177`, `pool_contract.py:2737–2757,2997–3014,3032–3041`).

1. Reconciliation charges 7 against the old history and publishes the first cap before processing the request (`agents/watcher_trigger_approval.py:668–675,1165–1186`).
2. The corrected hit on 2 removes draw 1 from the streak. Draws 4 and 7 still count. The flag clears and that state is saved. Three more graded draws allow 10 to proceed (`agents/watcher_trigger_approval.py:550–571,589–590,637–640,760–773,1066–1077`).
3. Completing 10 publishes a new cap for 4, 7 and 10. The sender copies the **final** global flag onto **both** events. Each asks for a new search (`agents/watcher_trigger_approval.py:529–532,623–628,1010–1013,1127–1131`, `agents/watcher_dispatch.py:969–980`). The earlier hold ended before WATCHER approved 10. Its request for action is obsolete.

Keep both records. Of the new streak-bearing cap rows, only the last can still be active, and only if the final flag is true. Describe an earlier hold as ended. If a later hold is active, scope the earlier wording to that hold so “Nothing to do” cannot contradict the current request. Extend the same-look case at `tests/test_watcher_trigger_approval.py:1044–1060` to check two events, one ended and exactly one actionable, with no repeat on rescan.

**Other wording.** The ordinary real text names the working directory and points to the search command. The ellipsis stands for required range and reason arguments (`agents/watcher_agent.py:182–196,952–958`). The streak counts charged retrains, including interrupted training. The cap blocks approval and the practice cycle can continue on the old model (`agents/watcher_trigger_approval.py:668–675,760–761`, `agents/watcher_loop.py:3564–3568,3583–3602`). My practice call produced the practice label without a command or action request, as checked at `tests/test_practice_loop_item54.py:1874–1889`. The caller distinction in R2 limit 4 remains (`agents/watcher_dispatch.py:930–931,1049–1052,1165`, `agents/watcher_loop.py:3586`).

## Q3 · Outcome and claim

With fixed IDs and time I compared the saved bytes and direct return against the same call without a callback. Normal, practice, raising sender, false return, failed entry read and failed exit read all matched and returned `COMPLETED`. Each fault logged one error. Entry and exit read failures sent nothing. The active sender ran while my claim stand-in was held. The real lock remains nonblocking and a competing caller can still get `CLAIM_BUSY` or zero during handoff. This is R2 limit 2, unchanged since R1 (`agents/watcher_trigger_approval.py:337–344,1118–1146,1194–1196`, `agents/watcher_agent.py:150–159`). The shipped setting remains `person` (`watcher_policies.json:229–235`).

## Additional finding

1. **A raising callback skips later events.** In the two-event case I made the first callback raise. I saw one attempt, two saved events and no attempt on rescan. The exception handler surrounds the entire loop (`agents/watcher_trigger_approval.py:1126–1133`). The installed helper returns `False` on a start failure (`agents/watcher_agent.py:150–159`), so I would treat this as a suggestion only. Catch callback exceptions per event when adjusting Q2.

## Evidence boundary

I activated `~/venvs/torch` and ran in-memory probes with both halt variables unset and bytecode disabled. I used the staged function bodies for dispatch, processing, state checks, reconciliation, decisions, launch bookkeeping, formatting and the grade reader. I substituted storage, clock, IDs, locking, external data sources, person checks, child status, execution and Telegram. I checked all seven supplied log hashes and result tails against R2 lines 37–55. I did not rerun the disk-writing suites. Live delivery is **UNAVAILABLE**. No real alert, daemon, pipeline step, training, GPU or rig was used. This review measures no hit rate.
