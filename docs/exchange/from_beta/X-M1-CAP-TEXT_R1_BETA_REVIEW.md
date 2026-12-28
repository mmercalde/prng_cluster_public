## Prior record

- **ALREADY RECORDED** — I checked the request and the searches in READY s928a lines 14–34 and ATTACK s930a lines 10–26. I searched the TB rulings, proposals, chapter audits, TODO, drafts, exchanges and local owner rulings for `CAP_REACHED`, `cap_notified`, retrain limits, counted hits, kept approvals, recovery, stale or duplicate Telegram texts and regime dispatch. See finding 1 for governing material missing from the request.
- **ALREADY RECORDED** — `CLAUDE.md:68–102` and `docs/TODO_CONSOLIDATED.md:530,629,633,635` cover the loop, B129, the approver, practice and the held regime rerun. ATTACK s930a lines 68–91,107–118 cover interruption, claim duration, extra reads, command wording and changing the cap. The kept decision closing at the cap is recorded in `docs/exchange/from_gemini/X-M1-ITEM59_R2_GEMINI_REVIEW.md:52–55`.
- **NEW** — I reproduced two sends for one limit, an obsolete action request after recovery, and silent notification failures. **CHANGES A RULING** — None. I did not search other hosts, the private repository, live state or unrelated correspondence.

# X-M1-CAP-TEXT · R1 · Beta before commit · 2026-12-28 PST

I read `/mnt/scratch/beta_copies/captext-r1-20261227` at `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. I recomputed staged tree `546fdac1e793729faf75a60800c545f3db511bd6` from the index. Both the supplied diff and `git diff --cached --binary` hashed to `70bf6d3d7c23e981b888bd9342bfb94bc021ba162c15b456c744b62efc399ba3`. The request SHA-256 was `aed713e46a630c5c0dad7d6b8c605baaa143c1c71d4e118e6ceb86c90807a7e1`. Main was `99976d33445a1c77bbaf69ef8cc4718ceef01cad`. Only exchange documents differed from the base on main. Both `git apply --check` on main and the clone's staged whitespace check passed.

`git status --porcelain` at first read on main

```text
?? docs/exchange/to_beta/X-M1-CAP-TEXT_R1_ALPHA_REVIEW_REQUEST_retrain_limit_text.md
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
| Q1 · One text per saved limit | OBJECTION | LIVE — Revalidating a kept approval after a grade correction sent both the cap text and a build-error text for the same limit. |
| Q2 · Decisions, records, return and claim | SUGGESTION | — |
| Q3 · Person and other notices | NO OBJECTION | — |
| Q4 · Truth at send time | OBJECTION | LIVE — In recovery the saved streak was already zero and a new request was approved when the sender asked for action on the old cap. |

## Q1 · Two saved rows can describe the same limit

I charged cycles on draws 1, 4 and 7 with a counted hit on 5. I left draw 10's eligible approval unlaunched. On retry I corrected 5 to a miss, keeping draw 10, the request and the policy unchanged. The authority fixture supplied **no extra charges**. The retry returned `REFUSED`. The sender saw two calls, first the expected text, then “a notification text could not be built (KeyError: 'streak')”. A later look sent neither again.

1. Recounting restores three charges. The first saved row carries `stream_id` and `streak` (`agents/watcher_trigger_approval.py:551–571,589–590,637–640,529–532,1066–1077`).
2. The same request still matches. Resuming it closes the kept approval with a second `CAP_REACHED` row carrying `approval_id` alone. The ordinary refusal's exclusion does not cover this path (`agents/watcher_trigger_approval.py:484–491,521–526,755–761,815–818,836–840,865–868`).
3. The new loop selects both by code. Reading the second row's missing streak produces a fallback that still goes to Telegram (`agents/watcher_trigger_approval.py:1123–1129`, `agents/watcher_dispatch.py:969–978`, `agents/watcher_agent.py:172–179`).

I found no send from an unsaved row. The exit read checks the payload hash and slices the saved list under the claim (`agents/watcher_trigger_approval.py:447–458,478–481,1115–1129,1141`). Keep both audit rows. Send only for the streak-bearing cap event. The existing kept-cap case checks the closure but never counts texts (`tests/test_watcher_trigger_approval.py:1760–1785,1803–1811`). Assert one proper text there. Lines 736–748 separately exercise the correction that restores charges.

## Q2 · The sender extends the claim

Ordinary sender exceptions are caught after publication. I saw one attempt, one error and no retry for a raising stand-in. The original decision and return survive that failure. The supplied test also checks `COMPLETED` and reads the saved notice in its sender (`tests/test_watcher_trigger_approval.py:1019–1040`).

The inner context exits first. A competing direct request got `CLAIM_BUSY` in my simulated claim while the sender ran. A scan would return zero. The actual lock is nonblocking (`agents/watcher_trigger_approval.py:337–344,1121–1129,1141,1190–1192`). This is ATTACK NIT 2. The helper waits for process creation only (`agents/watcher_agent.py:150–159`). To remove that extra contention, capture the new rows and final status under the claim and send after release. I saw no need to change approval rules or introduce retries.

## Q3 · No new person-mode action

The ordinary person path returns before the claim. Kept work or unfinished recovery can enter it. With a stable person policy the return precedes reconciliation. Recovery records refusal or unfinished promotion, and policy changes close kept approvals (`agents/watcher_dispatch.py:940–947,980–985`, `agents/watcher_trigger_approval.py:1101–1111,1141–1165`). With a callback and readable state there are two extra reads. Without a callback there are none. My unrelated notice produced zero attempts (`agents/watcher_trigger_approval.py:1117–1129`). Q1 concerns a second use of the **same** code.

## Q4 · What the operator can rely on

**Recovery.** After charges on 1 and 4, I supplied an interrupted third launch on 7 with an ended Step 5. Reconciliation saved a cap at three. The same call then read a request on 10 with a counted hit on 8. The streak fell to zero, `cap_notified` cleared and the new approval was saved before the sender ran. I intercepted launch. The text still said “ACTION REQUIRED” and “WATCHER approves no more retrains until a counted hit.”

That order follows `agents/watcher_trigger_approval.py:668–675,1162–1184,1066–1077,563–571,760–773,871–881,1123–1127`. Preserve the historical event. If the cap cleared in the same look, describe it as cleared and omit the outstanding action. For an active cap, qualify the hold by the current settings as in ATTACK NIT 6 (`agents/watcher_trigger_approval.py:373–379,760–761`).

**Common wording.** The run is the working directory's basename. Practice is identified by the caller, with the daemon limitation already declared. The number is the charged streak, which can include interrupted training. The cap itself permits continued prediction and grading. It cannot guarantee progress through an independent stop or a failed model copy (`agents/watcher_agent.py:182–196`, `agents/watcher_dispatch.py:969–978`, `agents/watcher_trigger_approval.py:581–590,668–675`, `agents/watcher_loop.py:3490–3496,3564–3568,3583–3602`).

**Search wording.** The real command is a valid pointer. The ellipsis covers the required range and reason (`agents/watcher_agent.py:952–958`). Practice correctly omits it. A person's yes is necessary for regime replay, but this base cannot start it even with approval. The switch ships off and both dispatch paths refuse it (`watcher_policies.json:215–218`, `agents/watcher_loop.py:1677–1686,1766–1773,3474–3478,4161–4165`). Say “This cap doesn't stop prediction or grading. Practice can't start a new window search in this build.” The practice test checks for the phrase “own regime search” without demonstrating availability (`tests/test_practice_loop_item54.py:1874–1889`).

## Additional findings

1. **Omitted governing record.** `docs/TODO_CONSOLIDATED.md:461` (B60) requires context and next action in WATCHER texts. `docs/WATCHER_POLICIES_REFERENCE.md:144–168` covers restart, charges, one notice, regrades and activation. The original owner direction in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:38–43,95–96` confirms one ask while grading continues and the charge rules. These support B129. No change to authority or activation follows.
2. **A known send failure can be silent.** A failure to start the script returns `False`. The callback discards it. My false-return stand-in produced zero failure logs. This is distinct from an unobservable failure after the script starts (`agents/watcher_agent.py:150–159`, `agents/watcher_dispatch.py:969–978`, `agents/watcher_trigger_approval.py:1123–1129`). Log an explicit `False` once. Preserve the saved notice and result.
3. **One transient read error can lose the text.** Failing only the entry read gave zero attempts and zero errors even though the cap was then saved. Failing only the exit read gave zero attempts and one error. Neither retried on a clean look (`agents/watcher_trigger_approval.py:1117–1129`). Report the entry failure or reuse the successful state read. Never guess a starting offset of zero.

## Evidence boundary

I activated `~/venvs/torch` and ran read-only in-memory Python probes using function bodies extracted from the staged files, including `process`, request validation, reconciliation, tracking, decision, the notification context, formatter and fallback. I substituted storage, grade input, child status, claim, launch and Telegram. These are handler results and attempted sends. I did not reproduce a live delivery or run a daemon, pipeline, training or worker. I verified all six supplied log hashes and result tails against request lines 44–61. I did not rerun those suites under the review-only write boundary. Independent end-to-end delivery is **UNAVAILABLE**. The package makes no policy change and ships at `person` (`watcher_policies.json:229–235`).
