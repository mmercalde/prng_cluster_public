# X-M1-ITEM21 · R1 · Team Beta · 2026-12-23 · Before commit

## Prior record

I repeated Alpha's four positive searches with `git grep -lE` on the named set at `665e8b4`. The counts match in order (26, 14, 10, 5). I also searched the rulings, proposals, chapter audits, master list, exchange, drafts and relevant owner records for the new options, writer, pending and result paths, link aliases, flag collisions, repeat reads, crash and proof rules. I read the learning loop in `CLAUDE.md:43–76`. I did not search other machines, private project material, live state or every historical exchange.

1. **ALREADY RECORDED — governing records missing from the request's prior record.** The standing accident rule includes crashes, storage failures during a write and two concurrent processes (`docs/TODO_CONSOLIDATED.md:224` at base). The landing proof is governed by `CLAUDE.md:367–378` and `docs/PROOF_CORE_LIST.md:3–10`. For counted use, main's `docs/TFM_DECLARED_TEST.md:3,22–23,31–33,42–43` is in force and postdates the base. These affect Q1, Q6 and Q7. The authority amendment in `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–21` preserves walk-forward and retires the old stage rules. The owner distinguishes starting work from applying a change in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:34–46`.
2. **ALREADY RECORDED** — the open row (`docs/TODO_CONSOLIDATED.md:174` at base, `:176` on main), the first miss (`docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md:60`), separation of the loop and P2 (`docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:354–364,765`), independent entry points (`docs/exchange/from_beta/X-ITEM7-PLAN_R1_BETA_REVIEW.md:95`), G2, G5 and L1–L17. Their status follows below.
3. **NEW** — the confirmed post-trigger kill point, output and input path collisions, linked cycle directory, failure after publication and diagnostics read race below. **CHANGES A RULING** — none.

## Trees read

Review clone `~/tfm_worktrees/i21-beta-r1-20261223`, base `d1ec02ecf90452ad57f00c345e705af469f375f8`. All four file hashes and nine record hashes matched the request at lines 80–95. I rechecked the four files after testing. Code anchors below refer to this clone unless marked main. Record paths start at `docs/drafts/m1_item21_beta_r1_20261223/`.

`git status --porcelain` in the review clone at first read

```text
 M chapter_13_orchestrator.py
 M chapter_13_triggers.py
 M docs/COMPLETE_OPERATING_GUIDE_v2_0.md
?? docs/drafts/m1_item21_beta_r1_20261223/
?? tests/test_m1_item21_record_only.py
```

Main `5bf9877e67197e62c5991f2bdf5ee6ff6daee5ca` had no committed delta from the base on the four paths. Its status at first read was

```text
?? docs/exchange/to_beta/X-M1-ITEM21_R1_ALPHA_REVIEW_REQUEST_record_only_requests.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Lost fire | NO OBJECTION | — |
| Q2 · Approval file | SUGGESTION | — |
| Q3 · Whole record | NO OBJECTION | — |
| Q4 · Reader paths | OBJECTION | THEORETICAL — A linked cycle directory exposes a hand-run record to intake, and I found no such layout in the current loop. |
| Q5 · Early checks and clearing | NO OBJECTION | — |
| Q6 · Failed write and flag | SUGGESTION | — |
| Q7 · Evidence | NEEDS EVIDENCE | — |
| Q8 · Once path | SUGGESTION | — |
| Q9 · Limits | SUGGESTION | — |

**No LIVE objection to landing the opt-in change. The landing proof is outstanding. Keep the master row open and the independent counted route out of use.**

### Q1 and Q6 · Preserve the decision across restart

G2 can travel as an explicit limit for this landing. Close it before relying on this route for counted decisions. Alpha's kill condition observes nonempty grade bytes (`fixattack/repro/probe21_paths_changed.py:78–84`). It does not establish that evaluation already fired. I used the synthetic sealed fixture (`tests/test_c13_audit_result_g.py:393–430`), asserted `should_trigger` at entry to the audit writer and killed the child there. It reached `confidence_drift`, exited −9 and left the flag. On restart I stopped the daemon after its first flag removal. It returned `no_counted_grade`, cleared the flag and left zero records, no pending file and byte-identical grades. The plain-tree loss is independently recorded in `fixattack/logs/kill2.log:1–3`.

The second pass skips evaluation when `counted_due_new` is false. A caught write error can return normally to the daemon, which clears the flag regardless of outcome (`chapter_13_orchestrator.py:434–455,528–564,611–627`). Simply retaining the flag cannot repair this. For counted use, stop acknowledging that event as complete until the decision is durable or recoverably queued. Keep grading independent draws if that separation is safe. Otherwise stop this consumer with a visible unresolved error.

Use a stable key for the governing grade, including stream, target, arm and seal/grade identity. Bind the exact inputs and decision by hash. Reconcile every due grade to a recorded disposition, including no request. Recover without grading twice, advancing counters twice or dispatching work. Check for an already published record before retrying. Test interruption before evaluation, after fire, after link and before acknowledgement, plus concurrent restart. The existing result carries useful identity fields (`chapter_13_orchestrator.py:1131–1136`). Neither second-resolution ID suffices (`chapter_13_orchestrator.py:325–326`, `chapter_13_triggers.py:602–610`).

The observed loss changes no stored hit or miss. A missed regime signal could affect later selections if a consumer relies on it. Measure missing and duplicate decisions by grade in restart replay. Only subsequent unseen-draw comparisons measure a hit-rate effect.

### Q2 · Scope of the approval guarantee

I found no fallback to an actionable request on any of the four request branches, including write failure. Audit mode returns before the pending writer. A pre-existing pending request remains separate (`chapter_13_orchestrator.py:502–537`, `chapter_13_triggers.py:569–590,607–625,687–692`, `tests/test_m1_item21_record_only.py:319–368`).

The literal claim that the whole invocation never touches the slot is too broad. I reproduced all three cases in scratch directories.

- With a fresh `--result-json …/pending_approval.json`, `--once` published a result there. With a regular file as the audit path's parent, both main and package exited 0 with outcome `error` and no approval request in that result. There was no top-level pending status. This is a hard link into the slot, not an open for writing at that name (`chapter_13_orchestrator.py:1333–1343,1417–1434`, main `:1293–1303,1375–1392`, `chapter_13_triggers.py:139–155`).
- The hand command accepted `…/pending_approval.json/audit.json`, created the slot as a directory and made `check_approval()` raise `IsADirectoryError` (`chapter_13_triggers.py:75–87,101–112,140–143,687–690`).
- Explicitly giving `--diagnostics pending_approval.json` opened an existing synthetic pending file for reading. The watch used in the tests observes writes and creation, not read opens (`chapter_13_triggers.py:311–316,1071–1074,1144–1147`, `tests/test_c13_audit_result_g.py:226–246`).

Reserve the approval slot for all outputs, including parent components. Scope the promise to request creation unless input aliases are also refused. None of these choices is required by the normal commands.

### Q3 · Writer

Short writes advance by the bytes accepted. Zero progress and exceptions fail before publication. Both consumers use the same writer (`chapter_13_triggers.py:134–166,622–625`, `chapter_13_orchestrator.py:1193–1196`). I found no short-record success. The partial, zero and file-limit cases passed (`tests/test_m1_item21_record_only.py:456–504`).

The converse needs care. I injected a directory fsync error after the link. The writer raised, `last_request` was unset and a complete, readable audit record remained. Durability was unconfirmed. L5 should distinguish that case from failure before publication. Even history can fail if its own append fails (`chapter_13_orchestrator.py:555–564,615–627`).

### Q4 and Q8 · Reader paths

I created `loop_runs/cycle -> ../elsewhere` and gave the hand command the absolute path to `elsewhere/c13_request_audit_only.json`. It exited 0. I read the same audit JSON through the gate's exact cycle path. The check resolves the two roots but does not enumerate linked children (`chapter_13_triggers.py:90–112`). Intake follows directory links (`agents/walk_forward_gate.py:2976–3006,3088–3089`). I did not run intake or demonstrate admission. Missing context would fail the workspace check, and main has intake off and no workspace (`agents/walk_forward_gate.py:2923–2929`, `configs/walk_forward_gate.json:52–54,66–67`). Narrow L4. Reserve that exact basename for loop use in the hand command.

Add L13 now if the package is revised. I simulated a separate program root with a linked queue and both validators refused its target. Removing that check survived all 31 tests in `fixattack/logs/m21.txt:1`. L14 can wait, though refusing both reserved leaf names is cheap. For `--once`, reject the WATCHER queue for both outputs. Its scanner reads every matching JSON and can archive an unknown type (`agents/watcher_dispatch.py:613–617,641–662`). Preserve the loop's intentional audit and result paths (`agents/watcher_loop.py:912–925`).

### Q5 · Caller behavior

Keep the existing-directory requirement and the recheck at fire. They catch missing or inaccessible destinations early, without promising future capacity or detecting an unintended but writable directory (`chapter_13_triggers.py:115–131,286–300,600–606`, `chapter_13_orchestrator.py:1199–1227`). Clearing before diagnostics protects early returns and errors. I found no caller depending on stale state. The repeated-cycle test passed (`chapter_13_orchestrator.py:338–346,545–547,1159`, `tests/test_m1_item21_record_only.py:263–277`). Build a cycle's result before reusing its manager. The helper reads mutable current state.

### Q7 · Evidence still needed

L10 and L16 alone are insufficient. Run the targeted set including new and changed tests, consumers and core list on the final integrated hashes. Compare reds with the applicable BASE and isolate new ones. Include E25 and E20A (`tests/test_loop_entry_replay.py:270–310,504–513`). Refit and rehash if the other package lands first. The combined scratch results at `fixattack/logs/both.txt:1–3` do not identify that final tree. The memory rerun used the earlier diff (`mem/RERUN_s688a.md:35,58–63`).

Before counted use, demonstrate that every admitted independent invocation enforces the intended mode and bound inputs, handles an old pending request safely, and verifies the decision, file hash and outcome even on exit 0. Prove recovery under Q1/Q6 and isolation from both readers. The declared practice, restart, release, selection and pre-target declaration requirements still apply. This review changes no start authority.

### Q9 · Additional limits

- **L7** describes the usual request branch. Escalation stays `escalated`. Rejection and some accepted-policy branches make no request at all. Promise one record per request attempted successfully, not one per trigger evaluation (`chapter_13_orchestrator.py:490–533`).
- **L6** also applies to the cycle ID. File names include a UUID, but the UUID is outside the hashed record. Distinct hashes are observed, not a uniqueness guarantee (`chapter_13_triggers.py:602–622`). The two-record restart example was legacy (`fixattack/logs/p21_p21_crash_after.log:1–5`).
- **Hand-run draw identity.** I forced diagnostics to appear just after the first lookup returned `None`. Evaluation loaded them again, fired on draw `syn` and wrote `draw_id: null` from the first lookup. Use one snapshot for evaluation and context, including the missing case (`chapter_13_triggers.py:311–316,351–363,1144–1147`). This requires the narrow first-publication interval. I measured no wrong grade or action.
- **Control files.** A hand record named `new_draw.flag` was accepted by the real flag reader as a truthy event. I tested the reader only. Reserve that name in the working directory (`chapter_13_triggers.py:101–112`, `chapter_13_orchestrator.py:74,275–289,609–618`). L3 remains separate and unwired in the Python callers searched (`chapter_13_triggers.py:943–949,965–985`). I found no further correction to the stated limits.

## Checks and availability

I activated `~/venvs/torch` and ran synthetic checks under `/tmp/beta-i21.qx3CgU3k`. Item 21 passed 31/31, lane G passed 10/10 with unchanged main as the GA2 control, and grading-link G18 and G53 passed individually. The additional probes above were mine. I read the supplied attack and memory evidence and did not rerun their mutant sets.

**UNAVAILABLE** in this review — full L10, L16 and landing proof. The loop harness refuses temporary roots (`tests/fixtures/loop_replay/loop_harness.py:33–43`). LL6 requires output inside the source tree (`tests/test_ll6_inference_bundle.py:506–509`). The request confines checks to temporary space. The two grading checks are partial coverage. No pipeline, worker, fleet, live data or hit-rate test was used.
