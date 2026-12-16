# X-PROOF-ROUTINE · R1 · Beta design review · 2026-12-15 PST

Read main at `e170f9b55806d4547ea85280cab6645d36c58689`. Non-binding, as requested. No hold on d3. Initial `git status --porcelain` at 19:50 PST was

```text
?? docs/drafts/proof_routine_20261215/
?? docs/exchange/to_beta/X-PROOF-ROUTINE_R1_ALPHA_REVIEW_REQUEST_proof_routine.md
```

## Prior record

### Searches run

- Repeated the exchange, ledger and CLAUDE searches in request lines 59–63. No earlier thread on this routine found. S2's case-insensitive grep returned 16 from_beta and 38 to_beta files here, including this request in the latter, so I could not reproduce the count of four requests. **CHANGES A RULING** applies to my earlier advice at `docs/exchange/from_beta/X-WF-GATE-RETRAIN_R1_BETA_REVIEW.md:51`. The owner's targeted gate supersedes that advice.
- Searched `docs/`, including `TB_RULING_*`, `PROPOSAL_*`, chapter audits and the master list, for proof routine, targeted proof, BASE cache, selector, d7b, harness, rc 5, discovery boundary, to-do check and load. Checked the local owner rulings for the times cited, docs, selection, matching and shared state. **ALREADY RECORDED** at `CLAUDE.md:338–354`, `docs/PROOF_CORE_LIST.md:3–10,14–32` and `docs/TODO_CONSOLIDATED.md:196–198,363,393,396`. See finding 1 for omitted authority. **NEW** are the d3 coverage reconciliations in findings 2–3. The known discovery pin and d2 harness failures remain statuses (`docs/TODO_CONSOLIDATED.md:170,396`).
- I did not search other hosts, the private repository or unrelated worktrees. No calibration, live run, suite execution or code review of an unlanded design. I used the local proof records named below.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · List rule | OBJECTION | LIVE — Five new d3 pytest files had no job of their own under the four-path selection used that night. |
| Q2 · Docs-only reuse | OBJECTION | LIVE — The validity rule includes files that current suites read and Git history that the core currency check measures. |
| Q3 · Same red | NO OBJECTION | — |
| Q4 · Nightly lag | SUGGESTION | — |
| Q5 · Load | SUGGESTION | — |
| Q6 · Other changes | OBJECTION | LIVE — Dropping all rc 5 rows without checking coverage loses the only d3 targeted invocations of two scripts, including a required core check. |

**Bottom line.** The comparison supports zero NEW-only reds among the jobs compared. It does not establish that all 70 files ran. Keep targeted proof and nightly full proof. Reconcile selected paths to completed checks before interpreting the comparison.

## Findings

1. **Omitted governing record.** The request cites the new paragraph but misses the standing relay/load rule, B153's parked selector and B156's harness requirements (`docs/TODO_CONSOLIDATED.md:196,393,396`). In `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (R below), lines 1327–1333, 1491, 1846–1864, 1905, 1921–1925 and 2036–2042 cover d7b's docs exception, new tests, count drift, calibration with owner authorization, helpers and matching controls. These are design precedents. The old FULL triggers do not override R:2089–2094. B156's committed candidate, clean reset and shared-state isolation still matter. The cited file ended at R:2116 after the 18:08 block. The claimed 18:21 block and independent verbatim confirmation of 18:58 were **UNAVAILABLE** there. Docs-only validity is independently tracked at `CLAUDE.md:346`. I used the one-form instruction as supplied at request line 35.

2. **The estimate and execution have different denominators.** Let A and B denote the attachments, D3 denote `~/tfm_worktrees/d3proof-20261215/`, T denote its `tproof/` directory and C denote `~/tfm_proof_cache/cbcfb00/base_results.json`. A:24–32 gives 70 paths, 107 estimated entries and six paths without d2 times. T/`targeted_list.txt:1–110` has **67 unique paths**. Of the six, only the three pytest files at lines 108–110 got jobs. Two other paths are subprocess probes invoked by those tests (`tests/test_step1_b123_s363a_round.py:155,177`, `tests/test_step1_b123_s367a_round.py:20,47`). The third has a standalone command (`tests/attack_s95x/probe_s95x.py:2–4`). Its execution is **UNAVAILABLE** from this list. Do not count a helper as an independent pass.

   Of 45 paired rc 5 entries, 43 paths also had a script job. The two exceptions were `tests/test_discovery_boundary.py` and `scripts/todo_landing_check.py` (T/`targeted_list.txt:100,102`, T/`tp.py:30–32,52–53`, T/`logs/NEW/summary.txt:99,107`, T/`logs/BASE/summary.txt:99,109`, C:16–23). Both require script entry points (`tests/test_discovery_boundary.py:4,2231,2272`, `scripts/todo_landing_check.py:289–291,346–347`). That leaves **65 distinct NEW paths with a non-5 result**, including 13 of 14 core paths. The earlier stopped proof recorded a separate to-do pass against HEAD in both copies (D3/`logs/{BASE,NEW}/summary.txt:1`), and D3/`logs/check_d3.sh:15` calls the script at landing. This finding is limited to the targeted jobs and cache.

3. **New suites missed by direct selection.** I compared the added test paths in `git diff --diff-filter=A cbcfb00 e170f9b -- tests` with T/`targeted_list.txt:1–110`. Besides the two probes, five files with their own tests lack jobs. See `tests/attack_s332a/test_s332a_attack.py:23,96` and `tests/test_step1_b123_s359a_round.py:22–23,40`, `tests/test_step1_b123_s370a_round.py:25–26,108`, `tests/test_step1_b123_s375a_round.py:22–24,58`, `tests/test_step1_b123_s379a_round.py:24–27,85`. They reach the optimizer through `tests/test_step1_b123_published_trial_config.py:34–36`. Importing the attack module as a helper (`tests/test_step1_b123_s363a_round.py:25–26`) does not demonstrate collection of its tests. R:2098 specified four production paths for d3. This is a limit of that selection, with no inference that those tests failed or were never run elsewhere.

## Reasoning and proposed checks

**Q1.** Add every changed or new runnable suite first. Take the union with direct matches, core and a reverse lookup from an input to the suites that consume it. Include both sides of renames, deleted paths, transitive imports, test helpers, fixtures, child processes, sourced shell files and runtime configs. For example, a literal full-path search misses a path assembled in parts (`tests/test_watcher_loop_lane_a.py:1266–1268,1790–1807`). A basename search can catch those and the explicitly named shell files at `tests/test_step3_history_guard.py:39,61,88,96–98`. It cannot generally see through a wrapper. Core has neither of these suites (`docs/PROOF_CORE_LIST.md:14–27`).

Use declared mappings now. A calibrated d7b map could add observed reads later, subject to R:1905. An unvisited branch or new shadowing helper can be absent from an old trace. For an unmapped change, record the gap and add the affected subsystem checks. Exercise the selector against the five cases in finding 3 and a helper-only change.

**Q2.** Keep a docs-only cache alias for unaffected entries. Always run the to-do script in NEW against the actual landing parent with the candidate master list present. On a clean committed candidate the default HEAD can give C1 an empty diff. C4 depends on ancestry and distance even with identical file bytes (`scripts/todo_landing_check.py:75–76,153–160,217–223,291,316–331`). Recheck it on the actual BASE if needed for a red comparison.

Invalidate other entries when a read input changes. With unknown dependencies, rerun the readers conservatively. This includes Markdown (`tests/test_chapter1_p0_corrections.py:64,800`) **and JSON under docs/** (`tests/test_registry_ll_register.py:67,126`). The latter suite is already red in B:18–20. A stale identical-looking red could conceal a fix followed by a regression. Keep the original cache SHA and identify the current parent separately. This per-entry exception would refine the owner's blanket rule. The old d7b core-only selection exception is a separate decision from BASE equivalence.

**Q3.** Adopt the 16:46 rule with a recorded stable part per listed failure (R:1996,2010,2037–2042). Compare the same invocation and complete multiset of gate or node IDs, failure types and stable reasons, including counts and completion. Normalize only declared volatile fields. Preserve differing keys, error classes and values being tested. For example, sort the set in T/`logs/NEW/test_s172_run4_routing_patch__sc.log:336` while preserving its members. Capture text before truncation where possible. If truncation removes the distinguishing evidence, classify as unmatched.

I compared the nine nameless scripts' FAIL-containing lines in both logs. Six pairs were byte-identical on those lines. The other three showed timestamp, path, run ID, ordering or capacity differences (T/`logs/{BASE,NEW}/test_s172_admission_binding__sc.log:32,71`, `test_s172_run4_routing_patch__sc.log:11,336`, `test_s172_staging_partb__sc.log:19`). Empty lists alone prove no match. The adapter actually prints gate names after terminal color codes (T/`logs/NEW/test_s172_phase5_d6_production_adapter__sc.log:4–7`, C:549–556). Strip those codes before parsing. A final line can even say “All gates green” with rc 1 (T/`logs/NEW/summary.txt:11`). Test both near misses in R:2042, extra failures and missing completion. Rerun ambiguous reds alone in both and escalate unresolved cases. A listed BASE red now passing is an improvement if coverage is intact.

**Q4.** A day is too late for effects that can escape before the next nightly. Add targeted CPU checks when the change can switch the authoritative dataset, permit a WATCHER launch or retry, or accept or publish coordinator work. Require a wrong-input refusal with no dispatch, a refused action with no child, and rejection or reconciliation of mismatched results plus a valid control. Existing starting points are `tests/test_step3_history_guard.py:992–1001`, `tests/test_watcher_loop_lane_a.py:1790–1807`, `tests/test_watcher_retries_zero_r18.py:232–255` and `tests/test_s172_phase4_coordinator.py:3416,3451,3526`. Include their manifest and shell dependencies. Keep the Step 5/landing restriction on land_defaults. Pin each nightly to one main SHA and report incomplete runs, last completed SHA and intervening landings. A missed nightly extends the lag beyond a day.

**Q5.** The strongest timing candidates in A:2–21 are admission stall (20 s forced-order wait and 60 s service bound), rig seam controller (10 s deadline and 2 s silence case) and Step 0 repair (1.5 s start assumption and 120 s child wait). See `tests/test_s172_admission_stall.py:298–315`, `tests/test_rig_seam_probe_controller.py:257–261,364` and `tests/test_step0_trse_repair.py:1864–1871`. The actual d2 admission red was G-SCOPE, with ordered cases passing (`~/tfm_worktrees/d2proof-20261214/logs/BASE/test_s172_admission_stall.log:7–14`). Do not excuse it as load.

Watch the child timeouts in `tests/test_step1_search_record_stage1.py:1197`, `tests/test_item4c_history_binding.py:225,326`, `tests/test_step3_history_guard.py:98` and `tests/test_r22_lightgbm_final_fit_settings.py:69`. Whole-suite seconds cannot establish proximity to a child timeout. Stage 1 took 4751/4445 s versus 46/48 s (A:2, T/`logs/BASE/summary.txt:1`, T/`logs/NEW/summary.txt:2`). Both BASE logs show 46/46 gates and 45/45 mutants (`~/tfm_worktrees/d2proof-20261214/logs/BASE/test_step1_search_record_stage1.log:567–568`, T/`logs/BASE/test_step1_search_record_stage1__sc.log:567–568`). Cause is unisolated. Even the timing boundaries differ (d2 `logs/lane.sh:32–48` versus T/`tp.py:47–59`). D2 also had leftover data (`docs/drafts/step5_b136_20261211/PROOF_REPORT_d2_20261215.md:16–24,31–41`).

Preserve the loaded failure, exact command, resources, deadline and last completed check. Rerun sequentially in clean equivalent clones of both SHAs with the same limits and isolated shared state (B156, R:2098). Repeated NEW-only failure is a regression candidate. Two quiet passes leave an intermittent failure. Replay the original concurrency on both before attributing it to load. A NEW-only failure under contention still matters. A timeout or missing completion is incomplete even if both sides time out.

**Q6.** Give every selected path a recorded disposition and every runnable case a canonical command, arguments, expected checks and completion marker. Remove redundant forms only after confirming coverage. Preserve distinct sections such as W and G (A:5,7, `scripts/diagnostics/e2e_walk_forward_selftest.py:1888–1899`). Schedule long cases first and verify split check sets against the unsplit run. Reconcile the nightly inventory independently so it can catch the same omissions.

Treat C:2–5 as a partial example. Store full commit identity, invocation, environment and input hashes, log hash, parser version and coverage alongside the outcome. Publish complete entries atomically. Missing, expected absent, no collection, interrupted and pass need distinct states. Keep two attack/fix rounds and send unresolved items together with evidence and consequences. Owner decides on core changes (`docs/PROOF_CORE_LIST.md:32`).

## Verification limits

Ran read-only Git, grep, SHA-256 and Python comparisons with the torch environment activated for Python. Both attachment checksums passed. B matched T/`logs/COMPARE.txt` byte for byte. All 107 present BASE log hashes matched C. I reconciled both 110-entry summaries to B:1–5,42–43 and the three new passes to T/`logs/NEW/summary.txt:108–110`. T/`logs/events.txt:1,436` gives 53 min 10 s. I did not independently certify every historical red's cause or rerun the proofs. The 18:58 one-form implementation and a controlled load experiment remain **UNAVAILABLE** from this evidence.
