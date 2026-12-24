# Attack l020a on fix round 2 (the last) of M1 item 25 (Codex fix cx-lg25)

## Prior record

**Base.** `git rev-parse --short=7 HEAD` = `494a78e`. `sha256sum -c --quiet SHA256SUMS_lead` in `~/l020a_inputs`: exit 0, nothing printed. Test trees are `git archive b6f5e60`.

**Searches run.**
- `git grep -lE 'trigger_approver|B129|watcher_retrain_grade' HEAD -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`: one proposal, the to-do and twelve exchange files. I read only the start of the B129 lines in the to-do (row B129 is `docs/TODO_CONSOLIDATED.md:401`), not the other files.
- `git grep -niE 'withdrawn draw|withdraw|no longer counted|not_counted' HEAD -- docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md 'docs/*_AUDIT.md'`: three hits, none about the approver's draw history.
- Read: the round 2 READY and delta, l016a's report and tests, the whole approval module, the changed part of `agents/watcher_dispatch.py`, the approver section of the policy reference, the child journal in `agents/watcher_loop.py`, and parts of `pool_contract.py`.

| Item | Label |
| --- | --- |
| l016a's BREAK 1, GAP 1 to 5, NIT 1 to 5 | ALREADY RECORDED: `ATTACK_l016a_item25_fix.md` |
| GAP 2 below (a missing draw holds approval with no way out) | ALREADY RECORDED: round 2 READY, "FOR THE OWNER" |
| GAP 3 below (block after a reboot) | ALREADY RECORDED: l016a GAP 4 and round 2 READY. NEW: the stated reason is only partly true |
| GAP 1 and NIT 1 to 4 below | NEW |
| CHANGES A RULING | none |

**Not searched:** VM101, SER8, the rigs, the private repository, `logs/`, the original ruling files, Beta's review texts, `docs/TB_RULING_REQUEST_*`, unlanded packages of other items.

## Result

**BREAK 0, GAP 3, NIT 4. Ready for Gemini: yes**, with the three GAPs stated. All three fail safe: a retrain does not start when it could have. The switch ships at `person`, so none of them acts on landing day.

## 1. The patches

- `package_lg25.diff` passes `git apply --check` on a `git archive HEAD` (`494a78e`) tree.
- On `b6f5e60` it checks and applies with exit 0. The eight file hashes in READY match.
- Round 1's package plus `delta_lg25.diff` gives the same tree as the package. No file differs.
- The delta touches four files, all in the item: `agents/watcher_dispatch.py`, `agents/watcher_trigger_approval.py`, `docs/WATCHER_POLICIES_REFERENCE.md`, `tests/test_watcher_trigger_approval.py`.

## 2. The BREAK

"Module" is `agents/watcher_trigger_approval.py` in the package tree. The new check is at module `:263`: if a draw the state already knows is missing from the list, nothing is approved.

| Case (`tests/test_attack_l020a.py`) | Round 1 | Round 2 |
| --- | --- | --- |
| l016a's case: cap reached, draw 8 a hit, draw 8 withdrawn, new request | 4 retrains | **3 retrains**; the request is pending, `AUTHORITY_UNAVAILABLE` |
| My variation 1: the fourth request already waits (runner busy) while the hit counts; the hit is withdrawn before the retry | 4 | **3** |
| My variation 2: hits at draws 8 and 9, one withdrawn (run for each) | 4 | **3**, held. The other hit still counts, so the cap was open; the hold is stricter than needed |
| My variation 3: withdrawn hit and a new stream together | 4 | **3** |
| The hit is regraded to a miss, not withdrawn | 3, `CAP_REACHED` | 3, `CAP_REACHED` |
| The withdrawn draw comes back | (already 4) | the hold ends and the fourth retrain runs |

The package's own tests `test_withdrawn_hit_holds_approval` and `test_shortened_history_holds_approval` are red on round 1's code and green on the package.

## 3. l016a's GAPs and NITs

| Point | Verdict | Case run |
| --- | --- | --- |
| GAP 1, older draws of a new stream | Fixed | l016a's two cases with real dates; two late draws cannot end the cooldown |
| GAP 2, a draw counted late | Fixed | l016a's case; a late hit inside the streak leaves two retrains after it, so exactly one more is allowed |
| GAP 3, a bad request file or receipt | Fixed, but see GAP 1 below | Six variants of l016a; a named pipe; a bad entry gives one notice over four scans |
| GAP 4, unknown child after a reboot | Not fixed, stated as a limit | See GAP 3 below |
| GAP 5, a failed first save | Fixed | Each of the first three writes made to fail in turn: no launch, and the next scan works. A deleted state still holds |
| NIT 1, missing log line | Fixed | l016a's test |
| NIT 2, audit-only file of unknown type | Fixed | l016a's test; a real Chapter 13 audit file still waits (person) or is refused (watcher) |
| NIT 3, overwritten decision | Fixed, but see NIT 2 below | l016a's test, adapted to the new place |
| NIT 4, import at the top of the test file | Fixed | On a plain tree the file now gives 88 separate results |
| NIT 5, `--no-llm` | Fixed: written in READY and in the reference | Read; l016a's test is green |

l016a's file on the package: 28 passed, 3 failed as delivered. With the test set-up adapted to the new rules: 30 passed, 1 failed. The one left is the stated limit.

## 4. New findings

### GAP

**GAP 1. One passing read error on a receipt loses a good request for good.** If the receipt cannot be read during one scan (my case: "too many open files"), the request is refused as `REQUEST_RECEIPT_INVALID`, and later scans never look at it again (`test_passing_read_error_does_not_lose_a_good_request[receipt]`, red). Round 1 launched it on the next scan. The same error on the request file itself does recover. Cause: module `:414` treats every read error like damaged content, and that reason is not in `RETRYABLE` (`:27`). It leaves a notice, and a later cycle can write a new request. Fix direction: treat a read error on the receipt as a pending reason.

**GAP 2. A counted draw that disappears for good stops WATCHER's approvals for good** (`test_observe_hold_is_permanent_even_after_a_new_real_hit`). Draw 2, a plain miss, is withdrawn after one retrain. Twelve draws and a new hit later, still nothing is approved. Deleting the state does not help; that holds too. This is the price of the BREAK's fix. READY tells the owner, but its first line counts only one limit. How often it can happen: `pool_contract.py:1391-1395` says a final counted grade with a checked seal stands even when its line is damaged later, so by reading it should be rare. I did not run the real grader.

**GAP 3 (the stated limit). The reason given is only partly true.** READY says that after a reboot the journal may not show whether Step 5 ran. That holds only when the last record is an intent for Step 5. The intent is written to disk before the child starts (`agents/watcher_agent.py:3737`, before the start at `:3750`; `agents/watcher_loop.py:185-194`). So with no Step 5 intent, Step 5 did not start. I ran three cases after a reboot: no intent, an intent for Step 3, an intent for Step 5. All three block (`test_limit_unknown_child_after_reboot`), although the first two could clear without a charge. **It is safe to carry to the reviewer as a question:** nothing launches, and selfplay still runs (`test_limit_block_does_not_stop_selfplay`). Suggested wording: "After a reboot, may an unresolved launch clear itself when the journal holds no Step 5 intent, and count as one charge when it does?"

### NIT

- **NIT 1.** The notice for a withdrawn draw reads `AUTHORITY_UNAVAILABLE`, the same as when item 26 is not there. Neither the notice nor the log line names the missing draw (`test_observe_hold_notice_does_not_name_the_missing_draw`). With GAP 2, the owner could not see why approvals stopped.
- **NIT 2.** The kept earlier decisions have no upper bound, and the whole state file is rewritten each time. A request that flipped 40 times between two waiting reasons gave 68 KB, against 10 KB in round 1.
- **NIT 3.** A request file that is gone when its turn comes is now `REFUSED` with a `REQUEST_INVALID` notice. Round 1 said `ALREADY_DECIDED` and recorded nothing (`test_observe_request_file_gone_before_the_claim`). It can only come from two callers racing for one queue file.
- **NIT 4.** The same draw listed twice with different details, for example under two streams, now holds approval. Round 1 took the later row. READY's handoff says so, but no package test covers it, and item 26 must list each draw once.

## 5. Did round 2 change or weaken anything else?

**Behaviour, before and after:**

| Change | Round 1 | Round 2 | Asked for? |
| --- | --- | --- | --- |
| A known draw missing from the list | ignored | holds approval | Yes, BREAK 1 |
| Draws out of date order | error, no decision written | request pending, notice written | Yes, GAP 1 and 2 |
| Draw name that is not `date:session` | accepted | holds approval | Follows from GAP 1. The orchestrator writes this form |
| Same draw twice with different details | later row used | holds approval | No: NIT 4 |
| Receipt that cannot be read | scan stops, tried again | refused for good | Partly: GAP 1 above |
| Request file gone | `ALREADY_DECIDED` | `REFUSED` and a notice | No: NIT 3 |
| Request file that is a link | followed | refused as invalid | Partly, GAP 3 (by reading; only a dead link was run) |
| Late hit older than the whole streak | could reopen the cap notice | does not | Yes, GAP 1 |

**Guards.** None removed. The old order check moved to `_verified_snapshot`. The first build's missing-history check is back.

**Tests and assertions.** None removed or weakened in round 2.
- Two stream-change tests now list the full history, and each gained an assertion on the reason.
- One helper sets the grade source only under `watcher`. This belongs to NIT 4 of l016a.
- Round 1's version of the test file, with only its draw names changed to dates, passes on the package: 75 of 75.
- The first build's version, changed the same way: 43 passed, 7 failed. Six are assertion or set-up changes that l016a already judged as ruled. The seventh, `test_real_dispatch_step_order_and_child_journal`, writes its request as `trigger_only`, and ruling G3 needs `accepted`. Round 1 made that change, not round 2.
- `tests/test_watcher_safety_repairs.py` is not touched by the delta.

## 6. Test runs

CPU only, one test process at a time, all in the foreground. No process was killed for memory; the peak was about 82 MB. After the runs the package tree equalled a fresh one.

| File | Plain `b6f5e60` | Round 1 code | Package |
| --- | --- | --- | --- |
| `tests/test_watcher_trigger_approval.py` (package version) | 6 passed, 82 failed | 75 passed, 13 failed | **88 passed, 0 failed** |
| `tests/test_watcher_safety_repairs.py` (script, each tree's own version) | 21 of 21, exit 0 | not run | **21 of 21, exit 0** |
| the same file, package version | 20 of 21, exit 1 (R3-SCAN: 3 call sites, 4 expected) | not run | as above |
| my `tests/test_attack_l020a.py` | not run | 14 passed, 15 failed | 28 passed, 1 failed (GAP 1) |

- The 82 failures on the plain tree are expected: the approver does not exist there.
- READY's counts (13 red on round 1, 88 green, 21 of 21) are confirmed.
- Tests named `observe_` or `limit_` in my file record behaviour; green there does not mean "wanted".
- Under a Python without pydantic, person approve and reject still work (`logs/plain_python_pkg.log`).
- The safety file needs git history, so each scratch tree got an empty `git init` folder pointing at this repository's objects.

**Left out:** `tests/test_grading_link.py` and `tests/test_ll6_inference_bundle.py`, on instruction. I did not run the other files that import a changed module; the landing proof must cover them.

Nothing here measures hit rate.
