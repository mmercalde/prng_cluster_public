## Prior record

- **ALREADY RECORDED** — I checked the R3 searches, the R1 and R2 exchanges, the R2-to-R3 delta and s953a's attack, especially lines 98–130. I searched the catalog, TB rulings, proposals, chapter audits, TODO, backlog, leads, drafts, exchanges and local owner rulings for `cap_notified`, `max_streak`, `CAP_REACHED`, retrain limits, repeated or out-of-order messages and a newer hold. I also searched the WATCHER and Chapter 13 sources for another cap sender.
- **ALREADY RECORDED** — `CLAUDE.md:68–102`, `docs/WATCHER_POLICIES_REFERENCE.md:144–168` and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:38–43,95–96,8590–8594` cover the loop, charge rules, one ask while grading continues, this correction and the owner's implementation review. The request's B60, B129 and B225 anchors match the review base. On current main they are `docs/TODO_CONSOLIDATED.md:476,545,644`. The R2 objection and sender finding are at `docs/exchange/from_beta/X-M1-CAP-TEXT_R2_BETA_REVIEW.md:38–55,61–63`.
- **NEW** — I checked what the recipient can read if only the earlier handoff succeeds. See Q2. **CHANGES A RULING** — None. I did not search other hosts, the private repository, live state or unrelated correspondence.

# X-M1-CAP-TEXT · R3 · Beta before commit · 2026-12-28 PST

I read `/mnt/scratch/beta_copies/captext-r3-20261228` at `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. I recomputed staged tree `ec96322771b526ac8e9c18659c533539e815ff29` in memory. The supplied package and staged binary diff both hashed to `f13378ed16665781fb19abbbba07b3fc86827946ca126e0af7c1f19cbfe2d752`. The staged whitespace check passed. Request SHA-256 was `c9d738eec65a274b86ebdda3f66681ea81e40fba3735869c74dd057730bdf880`.

`git status --porcelain` at first read on main `ee8dfd413e671a0a739aa02b7d0a491e074ab5df`

```text
?? docs/exchange/to_beta/X-M1-CAP-TEXT_R3_ALPHA_REVIEW_REQUEST_one_text_asks.md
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
| Q1 · Which hold still stands | NO OBJECTION | — |
| Q2 · Truth of the four messages | SUGGESTION | — |
| Q3 · Decisions, records, return and claim | NO OBJECTION | — |
| Q4 · Temporary limits, duplicate work and performance | NO OBJECTION | — |

**R2 Q2 and the skipped-send finding are closed.** I found no LIVE objection. In the two-hold replay only the current hold asked for action. An exception on the first send left the second attempt intact.

## Q1 · Hold status at the end of the look

I replayed completed retrains on 1 and 4, interrupted 7 after intent, supplied an ended Step 5 on recovery and requested 10. I used the default cap and cooldown of three with WATCHER selected in memory. Direct processing and a scan agreed.

| Counted hit in the updated history | Saved streak after recount | After 10 | Real-mode messages attempted |
|---|---|---|---|
| 8 | 0 | 1, clear | One ended, no ask |
| 2, corrected from miss | 2 | 3, held | One ended with a newer hold, one ask |

Recovery charges 7 before the request is read. The recount moves the last hit forward and clears the flag only if the streak drops below the cap. A later cap row requires that flag to have cleared. Completing 10 can then set it again (`agents/watcher_trigger_approval.py:529–532,550–571,589–590,623–640,668–675,1010–1013,1066–1075,1169–1190`).

The sender selects only newly saved, streak-bearing rows. A kept approval closed with the same reason adds no streak. Only the final selected row can inherit a true flag (`agents/watcher_trigger_approval.py:484–491,521–532,836–840,1118–1135`). This answers Q1 for the saved state of that look. A subsequent change of settings or grades can change the answer. The raised-cap case remains R3 limit 5.

## Q2 · One wording suggestion

The real message identifies the run, describes the charged streak and points to the search command. The ellipsis leaves the range and reason to the operator. A charge can include interrupted training. The cap refuses retraining and the practice loop can continue with the existing model (`agents/watcher_agent.py:182–196,952–958`, `agents/watcher_trigger_approval.py:668–675,760–761`, `agents/watcher_loop.py:3564–3568,3583–3603`). Practice carried the made-up-draw label and no action or command. The label depends on the caller as disclosed in limit 4 (`agents/watcher_dispatch.py:930–931,969–981,1050–1053,1166`).

Both ended forms correctly scope “Nothing to do” to the earlier hold. The newer-hold sentence works in either arrival order. There is one ambiguity if the later handoff fails. I accepted the first text and returned `False` on the second. I saw two attempts, one error, one accepted text and no retry on rescan. The only accepted text said the newer hold “has its own text.” A separate text was built, but the recipient may look for one that never arrives. The helper observes process start only (`agents/watcher_dispatch.py:972–981`, `agents/watcher_trigger_approval.py:1127–1137`, `agents/watcher_agent.py:150–159`).

I suggest **“WATCHER recorded a newer hold during this same check.”** That fact is known before either send. This is a wording suggestion only. No retry or delivery mechanism is needed for this correction.

## Q3 · Comparison with the base

With fixed IDs and time, I compared the sequence of serialized state writes and returns against the base in the isolated clone. Ordinary cap, ended hold and two holds matched in real and practice modes. The direct call returned `COMPLETED`, the scan returned 1 and the repeat scan returned 0 with no further attempt. Raising an ordinary exception or returning `False` on either handoff left the writes and results unchanged. Entry and exit notification-read faults each logged once and sent nothing.

The callback ran inside my claim stand-in. The real claim is still nonblocking and exits after the sender. I confirmed that sender `KeyboardInterrupt` and `SystemExit` propagate after the same writes and release the stand-in, as disclosed in limit 6 (`agents/watcher_trigger_approval.py:337–344,447–458,1114–1149,1191–1203`). The new regression covers the first sender raising and a repeat scan (`tests/test_watcher_trigger_approval.py:1064–1102`).

## Q4 · Operational effect

I found no new temporary switch, duplicate approval or transport, or unnecessary performance restriction. The package uses existing notices, claim, formatter and sender. It adds two state reads with digest checks on the normal notification path and holds the claim through **one process start per attempted text**, two in this replay. It does not wait for delivery. I did not benchmark contention (`agents/watcher_trigger_approval.py:447–458,1118–1137,1149`, `agents/watcher_dispatch.py:969–988`, `agents/watcher_agent.py:150–159,172–179`).

The package can report the current hold correctly when WATCHER is selected. It leaves the shipped approver at `person` and the existing activation requirements in place (`watcher_policies.json:229–235`, `agents/watcher_dispatch.py:940–947`, `docs/WATCHER_POLICIES_REFERENCE.md:165–168`). This review establishes no real-workspace activation or hit-rate result.

## Additional findings and evidence boundary

No additional findings. I verified all six log hashes and result tails against R3 lines 41–59. I read the added tests, including `tests/test_practice_loop_item54.py:1874–1889`. I did not rerun the disk-writing suites.

I activated `~/venvs/torch` and ran isolated, in-memory checks from the review clone with both halt variables and `PYTHONPATH` unset and bytecode disabled. I used the base and staged function bodies for dispatch, processing, state verification, recovery, counting, decisions, launch bookkeeping and formatting. I substituted storage, locking, IDs, time, policy and evidence inputs, person checks, child status, execution and Telegram. Live delivery is **UNAVAILABLE**. No real text, daemon, training, pipeline step, card or rig was used.
