## Prior record

- **ALREADY RECORDED.** I checked Alpha’s searches against the current checkout. I searched the catalog, TB rulings, proposals, chapter audits, TODO, backlog, leads, drafts and exchanges for item 27, the policy and recovery names, double seals, staged-name tests and the restart states. I broadened the search across `docs/`, the supplied reports and relevant owner entries to include regime authority, approval precedence, loss of receipts, second reads, audit permissions, rejection during a halt and late sealing. The item 17 landing added matches since Alpha’s search. I found no earlier item 27 Beta review.
- **ALREADY RECORDED.** Finding 1 lists the governing material missing from the request. The earlier double seal, the late rejection, the older folder and the residual losses are statuses from `attack/ATTACK_s776a.md:28–54`, `attack/READ_s802a.md:28–37` and `i27/READY_i27_s807a.md:123–156` (READY below).
- **NEW.** I reproduced two permanent stops outside the stated cases and an uncaught error reading the current audit. See findings 2–4.
- **CHANGES A RULING.** None proposed. I found the December 24 12:14 PM assent in `i27/READY_i27_s797a.md:14` as reported by Alpha. Independent confirmation of its original wording was **UNAVAILABLE**.
- **Not searched.** Other hosts, private archives, live state, unrelated owner logs and the omitted raw attack outputs. No hit-rate inference.

# X-M1-ITEM27 · R1 · Beta review before commit · 2026-12-24 PST

Base and review clone HEAD both `c72540e3bd1280c4d78203f8b63880cf7452d542`. I read the uncommitted package in `~/tfm_worktrees/i27-beta-r1-s807a-20261224`. Below, W means that clone’s `agents/watcher_loop.py`, A means its `tests/test_watcher_loop_lane_a.py`. Record paths are relative to `docs/drafts/m1_item27_beta_r1_20261224/`.

`git status --porcelain` in main at first read

```text
?? docs/exchange/to_beta/X-M1-ITEM27_R1_ALPHA_REVIEW_REQUEST_regime_day.md
```

Same command in the review clone

```text
 M agents/watcher_loop.py
 M tests/test_b140_loop_staged_name.py
 M tests/test_loop_entry_replay.py
 M tests/test_watcher_loop_lane_a.py
 M watcher_policies.json
?? docs/drafts/m1_item27_beta_r1_20261224/
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Both records lost | SUGGESTION | — |
| Q2 · Cut ledger and excess receipts | SUGGESTION | — |
| Q3 · Older folder | SUGGESTION | — |
| Q4 · Editable records | NO OBJECTION | — |
| Q5 · Lost or unreadable decision | OBJECTION | LIVE — One failed read of an intact decision permanently stops a recoverable workspace with the switch off. |
| Q6 · Operator instructions | OBJECTION | LIVE — Following both before-draw instructions during a halt can leave a rejected request that seals too late and permanently stops replay. |
| Q7 · Off | NO OBJECTION | — |

## Findings

### 1. Governing records omitted from the request

The owner’s `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:34,38–40,5392` distinguishes opening a search from applying its result, specifies asking once and continuing to grade after the **self-started retrain streak**, and places automatic full reruns after loop-back acceptance. That streak rule does not establish a new rule for a direct replay trigger. `docs/TODO_CONSOLIDATED.md:446` (B129) and `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:64,122` place item 27 in the larger integration. A waiting replay request demonstrates only part of that work. `CLAUDE.md:54–56` describes the response to a regime change without specifying a human approver.

For restart precedence see `docs/exchange/from_beta/X-ITEM6-PLAN_R3_BETA_REVIEW.md:55,87` and `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:443–458,469–482`. For the current halt procedure see B97 at `docs/TODO_CONSOLIDATED.md:414` and `docs/WATCHER_HALT_RUNBOOK.md:17,27–33,49–51`. These affect Q2, Q5 and Q6.

### 2. Q5 · A second decision read can turn a temporary error into a permanent stop

After the fixture sealed and exited before writing `cycle.json` (A:565–569), I left every file intact. In separate runs I raised one `OSError(EIO)` on the first or second `Path.read_bytes` for that cycle’s decision. I then restarted without the fault.

| Fault with mode off | First restart | Clean restart | Ledger rows |
|---|---|---|---|
| None | COMPLETE_RECOVERED | Wait | 1 |
| First read only | CYCLE_RECORD_UNREADABLE | COMPLETE_RECOVERED | 1 |
| Second read only | STOPPED / grade_without_decision | LATEST_CYCLE_STOPPED | 1 |

W:1562–1567 discards the successfully read bytes. W:1572 reads again through W:210–218, discards the error and reaches W:1594–1596,1703–1706. Main reads once here and recovered in the second-read control. Failing main’s first read instead produced two rows and `partial_seal` (base `agents/watcher_loop.py:1450–1468,1508–1519`). The package fixes that case.

Read and parse the same bytes once in reconciliation. Preserve a distinct I/O error through the approval path too (W:1727–1731). A temporary failure should leave the cycle retryable with no new terminal record. Keep the existing missing and malformed cases separate. Exercise both the error and the clean retry in G50.

### 3. Q6 · Starting on time does not establish that the seal finished on time

I followed the printed rejection and restart instructions **before** publication. With a fixture halt present, rejection succeeded and the restart printed `[LOOP] halt`, returned 0 and ran no step. I published the next synthetic draw, then removed only that fixture halt. Approval returned `NOT_WAITING_APPROVAL`. Three starts yielded `COMPLETE sealed` with one late Step 6, `STOPPED grade_not_counted` with `ERROR_NOT_FROZEN`, then `LATEST_CYCLE_STOPPED`. In the control I left the request pending through publication. Approval marked it stale and the successor completed with `ERROR_MISSING`.

G48 lifts its fixture halt before publication (A:2169–2182). Insert A:463–476’s publication before that lift and follow the next two cycles. The loop returns before reconciliation while halted (W:2513–2518). Rejection has already consumed the pending choice (W:2683–2692,2593–2600). Resumption selects Step 6 on the frozen context (W:1755–1758,2546–2567). The late grade cannot pass W:1173–1178. This extends READY limit 15 to an on-time restart.

The smallest change for this review is to correct the advice at W:2063–2077,2691. Leave the request pending if halted or if the seal cannot finish before the draw. Verify `COMPLETE` before publication. If already rejected and the deadline passed, stop and show the cycle to the operator. The stale command only works while pending. Refer halt resolution to the lead under the runbook. A blocked probe can also indicate a path error (`agents/safety/kill_switch.py:138–156`). Do not tell a reader to remove a stop to dispose of a request.

### 4. Q5 · An unreadable current audit escapes the refusal

On day two with mode off and an audit, I simulated a kill after the seal, removed the decision and denied read access to the audit alone. Restart raised `PermissionError` without a terminal record or another Step 6. W:1705–1706 calls W:1613–1615,155–160 outside W:1684–1698’s handler. Include that read in the named-file refusal. This is separate from the historical folder in Q3.

## Remaining answers and scope

**Q1.** Retain limits 27–28 for evidence that has completely disappeared. An exact rollback of both files can look identical to a pre-dispatch state. I would narrow the claim that every visible seal is protected. With both records gone I reproduced a receipt-backed foreign row for the same target followed by a second readable row and `COMPLETE`. I also reproduced one ledger row and two distinct receipt keys after emptying the ledger alone in that setup with an ordinary seal. W:936–975 only classifies foreign rows after a known boundary. In the no-decision, no-boundary path, surface a same-target foreign row before retrying. These combined losses were already disclosed and require additional damage beyond losing the decision. The reported 16/52 reruns and 2/52 duplicates are Alpha’s case counts (`i27/REPORT_s805a.md:82–91`), not measured frequencies.

**Q2.** Keep the existing stop for unexplained partial writes and open tails. A cut below the saved prefix also produced `partial_seal` in my check (W:939–947,1699–1712). Replacing that terminal disposition with a repairable refusal would change the existing partial-seal policy. I would flag surviving receipts when the boundary is lost. Compare physical line number and line digest, allowing for the setup header, instead of comparing lengths or record counts (`pool_contract.py:503–521,858–877`). W:1690–1695 currently skips the check without a boundary. Never infer permission to append from a mismatched receipt.

**Q3.** The stated limit is sufficient for default-off landing. I reproduced two permission failures followed by successful fallback to Step 6 after switching off. The optional history lookup should return the existing `unknown` link on a local read error. No new refusal is needed. Scope the catch to W:2010–2036, where W:213 can raise before the handler. Keep current-cycle evidence mandatory. READY limit 8 needs the exception in limit 17.

**Q4.** The saved hold reason and previous rejection are new trust decisions. W:2131–2139,2166–2170 accepts those historical values from the record being checked. A recomputed self-digest establishes internal consistency only (W:395–397,1636–1650). This can suppress a replay proposal or misstate its history. It cannot start the full list (W:2242–2243,2650–2654). Main already accepts a present non-approval decision on sealed recovery and acts on approval state first (base `agents/watcher_loop.py:1450–1465,1508–1517,1522–1525,1550–1558`). Item 27 exposes that existing weakness to the new requests. Keep limits 12, 13, 21 and 23 distinct. No new authentication mechanism is necessary for this package.

**Q5.** For genuinely lost decisions with no approval or pending record, the finished, abstained, partial and foreign outcomes are appropriate when identified. A pending mismatch has its own stop (W:1573–1581). For a rejected sealed cycle I reproduced `COMPLETE_RECOVERED` with one seal and a null decision hash. The seal is verified, the decision provenance is missing (W:1755–1759,1819–1831). Record that gap explicitly. The plan gives rejected-seal recovery precedence. Limit 29 describes a continuing refusal. Narrow “damaged” to detected damage. An empty object was refused, while a boundary containing only zero ledger bytes and lines with no receipts section reached a permanent finished-seal stop (W:1685–1695).

**Q6.** The pending commands distinguish the two times correctly for an unblocked request. Staleness actually depends on the watched pointer digest (W:2644–2654). Say to resume with the original flags after stale disposition. Put the irreversible-stop warning before any retry instruction and condition restoration on files that existed. Repeat the preserve-workspace and new-workspace guidance on later starts (W:1553–1554,1707–1725). A replay passes text through unchanged (W:613–621,1407,2789–2790). Limits 32–33 are outside the admitted mode (W:298–299).

**Q7.** I found no additional change to the outcome of a valid fresh off cycle. My off control with a synthetic regime report graded and sealed once. Policy reads still occur at start and pin (W:1276–1283,1944–1946,2509–2511). Saved contexts retain their policy and earlier requests can still wait. The conflict note requires that context (W:2122–2127,2172–2185). Legacy lists retain their validation and the full list is blocked even at dispatch (W:1223–1233,2242–2245). The recovery changes, including finding 2, operate with the switch off. This is a scoped comparison, not byte parity across all restarts.

## Evidence

I verified all 21 SHA-256 entries in the request at lines 93–111, including before and after files and all supplied records. The clone’s `git diff --full-index` matched the package SHA-256 `8fb183de307307895b3f57d91fcb7af5c6506ec8e8a4d3007030975cd16a8852`. Forward and reverse application checks passed. Request SHA-256 `f4934897059bd41cb936f2bdf56fbfc54e1e553d93370454294969d38706bbf6`.

I activated the torch environment and ran isolated synthetic checks in temporary storage. Lane A G12, G45, G48, G49 and G50 passed individually. All 38 staged-name tests passed, including `tests/test_b140_loop_staged_name.py:484–485,517–518,960–966`. The separate probes above used A:429–460,560–569,619–642,736–757 with a fake watcher and the fixture grader. I used the baseline loop for the read-fault controls. No pipeline, worker or fleet run.

**UNAVAILABLE** for this review was the normal E09 command. Its harness refused the temporary output location (`tests/fixtures/loop_replay/loop_harness.py:34–43`). I read the E09 cases at `tests/test_loop_entry_replay.py:586–655,700–781`. The full entry suite and remaining landing proofs were not run. The stale comment at `tests/test_b140_loop_staged_name.py:872` is already recorded. Michael decides the disposition.
