# X-M1-JOIN · R1 · Team Beta · 2026-12-26 · Before commit

## Prior record

I searched the ruling log, `docs/` including drafts, the exchange, `TB_RULING_*`, `PROPOSAL_*`, chapter audits and the consolidated list with `rg` for the two approval times, incumbent retention, `loop_trigger`, `_watcher_retrain`, `prepare_retrains`, promotion and checkpoint, vault and candidate, both stops, cooldown and streak. I searched the applied Python tree for marker writers, provenance, launch and halt callbacks. I read the learning loop in `CLAUDE.md:68–87`. I did not search other hosts, private runs, unrelated history or other worktrees.

1. **Finding 1 · CHANGES A RULING.** The request quotes the amendment but misses its governing record. `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:7297–7328` and tracked `docs/drafts/practice_run_20261225/CONVERSATIONS_20261225.md:155–169` give both approvals. Ship at `person`. Direct approval without an LLM applies only to synthetic practice. Compare the actual incumbent, keep it if comparison fails, and use the floor alone only if there is no incumbent. The separate start authorization in the log at line 7443 covers one workspace. The older no-LLM wording in `docs/WATCHER_POLICIES_REFERENCE.md:133–138` needs that exception. The existing streak and cooldown definitions at lines 148–161 still apply.
2. **ALREADY RECORDED.** `docs/TODO_CONSOLIDATED.md:257,264,484,578,583,587` covers the audit path, first run, cooldown, approver and practice assumptions. B234 explicitly covers both stops between steps, trusted writers and the unbound vault. The late switch is request limit 1. The early overlap refusal, failed note write and misleading restart message are in `att/ATTACK_l185a.md:59–72`.
3. **NEW.** The automatic handoff misses the main stop before promotion (Q3). A completed promotion can be followed by a successful seal from the previous checkpoint (Q4). Both are code traces. The late switch in Q6 is a disposition of Alpha's evidence.

## Review identity

Both checkouts were at `c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1`. I reviewed only `pkg/package_l181a.diff` over the supplied item 26 in `join-beta-r1-20261225`. Record paths below are relative to `docs/drafts/m1_join_beta_r1_20261225/` in that clone. I verified both package SHA-256 values, the attack and late-switch output, the five before and after hashes against request lines 125–129, and the five applied files against the temporary test copy.

Main, `git status --porcelain` at first read

```text
?? docs/exchange/to_beta/X-M1-JOIN_R1_ALPHA_REVIEW_REQUEST_loop_to_approver.md
```

Review clone, same command

```text
 M agents/watcher_dispatch.py
 M agents/watcher_loop.py
 M agents/watcher_trigger_approval.py
 M chapter_13_triggers.py
 M meta_prediction_optimizer_anti_overfit.py
 M scripts/practice/run_practice_loop.py
 M tests/test_b140_loop_staged_name.py
 M tests/test_practice_loop_item54.py
 M tests/test_retrain_histories.py
 M tests/test_watcher_safety_repairs.py
 M tests/test_watcher_trigger_approval.py
 M tests/test_why_report_flags.py
 M watcher_policies.json
?? agents/retrain_check.py
?? agents/retrain_swap.py
?? docs/drafts/m1_join_beta_r1_20261225/
?? tests/test_retrain_swap.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Default person mode | NO OBJECTION | — |
| Q2 · Practice boundary | NO OBJECTION | — |
| Q3 · Refusal, interruption and one seal | OBJECTION | LIVE — A main stop set during the candidate vote can leave WATCHER free to promote before the loop notices the stop. |
| Q4 · Promoted model and seal | OBJECTION | LIVE — A transient copy failure after promotion lets the old checkpoint seal and pass readback. |
| Q5 · Cooldown and cap | NO OBJECTION | — |
| Q6 · First draw and late activation | OBJECTION | LIVE — Turning approval on after the first seal can replace an existing incumbent without comparing it. |
| Q7 · Audit wording | SUGGESTION | — |

Line keys follow the request. L = `agents/watcher_loop.py`, A = `agents/watcher_trigger_approval.py`, D = `agents/watcher_dispatch.py`, C = `agents/retrain_check.py`, R = `scripts/practice/run_practice_loop.py`, T = `chapter_13_triggers.py`, P = `tests/test_practice_loop_item54.py`.

### Q1 · Default behavior

On a fresh `person` workspace, preparation returns before installation, the handoff returns empty and omitting `--seal-k` preserves the primary arm (R:181–184,366–367,397–399,550–553, L:2051–2052,2125–2132). I would claim equivalent ordinary learner behavior. Literal byte identity is too strong. Setup reads and keeps the extra private files even at `person` and can reject an aliased binding (R:36–55,245–248). P:1836–1885 masks hashes and times and compares two modes of this build. With an existing store, recovery can finish an earlier swap before the person-mode return (L:2139–2147, D:928–935, A:1122–1141). No fresh loop request is created then.

### Q2 · What establishes practice

I found one production writer of the practice marker and one producer of `loop_trigger`. Setup generates the stream and rejects a file calendar (R:136–154,224–227,268–278,300–308). Even the generator's file calendar takes only dates and sessions (`scripts/practice/practice_streams.py:306–325`). The loop checks the workspace, lineage and pointer hash, then binds the audit and grade. The approver checks the receipt, current grade and seal (L:280–301,396–404,1462–1474,2164–2179, A:92–107,121–158,707–735). Ordinary real workspaces have no such route.

This conclusion assumes B234's trusted writers. A separate stage operation can supply a different vault for a matching successor while the phase is `sealed`. Recovery checks the predecessor, target and count without comparing the row to the private vault (`scripts/stage_release.py:778–807,862–880,896–902`, R:618–637). The marker establishes where the stream was set up. It cannot prove the origin of each later row. This is the recorded input-trust limit, with no evidence of such a second writer in the approved run.

### Q3 · Stop before promotion

The practice watcher sets its halt path to the workspace `STOP` (R:395–399, L:377–393, `agents/watcher_agent.py:1693–1699`). The approver's callback checks that path and `watcher_halt.flag` (D:136–150,944–949). An explicit nondefault path checks only itself, including when the main halt is configured (`agents/safety/kill_switch.py:32–56,134–146`).

Let the main halt arrive during the candidate vote with the workspace stop absent. The pre-promotion check routes back through that callback (C:597,633–651, A:891–900). A passing model can go live. The outer loop checks both stops only after the handoff returns (L:1505–1507,2051–2057). Reuse the two practice stop checks in the approver's halt callback for practice, including before promotion. Exercise a main-only stop during the stand-in vote and check that the incumbent remains. P:1129–1146 covers the outer step list.

Ordinary refusal and training failure leave the incumbent. Item 26's extra Step 6 gets history only (D:472–476, C:673–682). The loop supplies the seal ledger (L:1900–1909). On restart it resumes an empty boundary, accepts one receipted line per arm and stops on partial or foreign output (L:1034–1046,1643–1662). A failed `retrain.json` write still interrupts progress (L:2152–2156, recorded above).

### Q4 · Successful promotion followed by a failed copy

Once C:225–233 has written `PROMOTED`, suppose a single read of the new rows fails at L:2193. The exception at L:2147–2156 becomes a note. No checkpoint was written at L:2201. The old private copy still passes L:1063–1092, so L:1900–1909 selects it and L:2403–2413 accepts its own hashes. The cycle can complete with the previous model even though the new model is live. A kill would have allowed a retry before sealing. This differs from the known wrong message after a successful checkpoint.

The per-file hashes reject mixed bytes (L:2184–2199). An unfinished promotion lacks a new committed journal entry and is recoverable on a later scan (C:213–233,246–263, A:1122–1124). Keep the last good checkpoint for refusals and incomplete swaps. Once promotion is committed, let adoption failures leave the cycle unsealed and resumable. Retry adoption from the journal before sealing, without training again. A single failed copy followed by restart should produce one seal with the promoted model.

### Q5 · Two counters

The approver reuses the cycle's request, counts distinct graded draws, saves the start position at intent and charges by cycle across normal completion and recovery (L:2161–2163, A:535–569,623–640,674–675,760–772,940–943,982–987,1010–1011, C:295–300). Three means a streak since the latest counted hit, including a charge on that hit's ordinal. A failure confined to Step 3 does not charge it. A refusal before any child restores the previous cooldown position.

Chapter 13 finishes before adoption (L:1944–1949,2200–2202). Repeating L:2642–2649 may move the timestamp, but resets the count to zero again. The next cycle reloads it and checks again before incrementing (`chapter_13_orchestrator.py:486–490`, T:287–303,1046–1062). The 50-draw setting belongs to this exercise. The shipped settings are `person`, histories off and both cooldowns 3 (`watcher_policies.json:17–20,49,215–222`). Changing only the approver cannot run the comparison (D:608–626). The practice settings are in `pkg/READY_l178a.md:106–109` and P:1534–1537.

### Q6 · Keep the incumbent and avoid a new start condition

**Refuse the automatic retrain when the current checkpoint has no verifiable live counterpart.** Keep sealing from the checkpoint and say why. Check at handoff, since a policy change can occur inside the running command (L:2129–2141). A startup check alone misses that case. Avoid reinstalling the original model over an advanced checkpoint.

At `person`, R:181–184 skips installation. Once the phase exists R:692–696 skips preparation. C:397–407,542–544,573–579 therefore sees no incumbent if both live files are absent. The floor can then suffice (`agents/retrain_swap.py:398–407`). Alpha's earlier `pkg/probe_late_switch.py:6–22` and `pkg/probe_late_switch.out:4–10` show an actual seal change at 75/300 with no comparison. I traced that path on this base. Written instructions alone cannot preserve the owner's safeguard.

Checking the recipe, pin and file identity early reuses necessary inputs (R:185–209, C:535–546, `agents/retrain_swap.py:147–161`). Requiring today's comparison window to be disjoint **before any draw** adds a start condition. The window moves (C:373–381,429–431). The one-draw counterexample is already recorded in `att/ATTACK_l185a.md:71`. Leave temporary overlap to the existing check at each actual request. Retain the incumbent until comparison is possible. No new wait is needed (`AGENTS.md:126`).

### Q7 · Audit record

Keep `record_only: true` and the existing refusal of that artifact (T:645–647,695–710, A:691–710). Change “nothing acts on it” in this package. Suggested text — “Chapter 13 records this request only. In authorized synthetic practice the loop may submit a separate bound retrain request to WATCHER.” That matches L:11–18,1265–1269,2166–2179 and avoids implying that WATCHER granted approval.

## Independent evidence

I ran the following serially in a temporary copy with the torch environment activated, GPU visibility empty, bytecode and pytest cache disabled, and the requested scratch paths.

| Suite | Result |
|---|---|
| `tests/test_practice_loop_item54.py`, all nine test functions at P:1627–1961 | 19 passed, 46 deselected |
| `tests/test_b140_loop_staged_name.py` | 35 passed |
| `tests/test_watcher_trigger_approval.py` | 72 passed and 176 failed with the inherited halt setting. All 248 passed in the isolated rerun described below. |

I read the resulting temporary `watcher_trigger_approvals/state.json` and cycle files. There were 108 completed cycles and three replacements after graded draws 3, 54 and 105. Each had a different seal sidecar (P:1654–1666). Each of the five kill cases completed four cycles with one launch. The saved charge counts in test order were 0, 1, 1, 1, 1 (P:1790–1833). The first cut was during the incumbent check, before training.

**Test environment · ALREADY RECORDED.** The request's test command omits the isolation note in `docs/drafts/m1_item45_landing_set_s799a/PROOF_LIST_i45.md:39,173`. The inherited `TFM_WATCHER_HALT_PATH` made the relative `custom.halt` fixture invalid (`tests/test_watcher_trigger_approval.py:21–35`, D:136–143). I saw the resulting halt error. It invokes the installed notification helper (`agents/safety/kill_switch.py:40–44,59–65,126–145`). Delivery is UNAVAILABLE. I unset that variable for the rerun process only. `TFM_WATCHER_HALT_LEGACY` was already unset. No live flag or configuration was changed.

The practice tests substitute step programs, votes, clone creation and the Step 6 reader probe (P:1540–1563,1591–1616). I did not run the older late-switch probe, inject the two new faults, run the storage suite or exercise real training, a pipeline, hardware or real draws. The results establish the tested handoff and restart behavior only. They measure no hit-rate advantage.
