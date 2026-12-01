## Prior record

- **Searches run.** Checked Alpha’s inventory with `rg` across Beta rulings, proposals, chapter audits, `docs/TODO_CONSOLIDATED.md`, the exchange and the item 6 and grading drafts. Searched for publisher order and `last_draw`, known-time intake, release recovery, offline execution sets, selected grades, request binding and N1. Read plan v4, the R3 review, the November 30 rulings, the November 26 release ruling, the publication and consumer contracts, the learning-loop section of `CLAUDE.md`, the architecture overview, the amended Selfplay contract, and the relevant READY reports and attack notes.
- **ALREADY RECORDED.** The four R3 gates, replay-only scope, routine `[6]`, record-only requests, the deferred regime route and BOOTSTRAP exit, N1, full WATCHER diagnostics and the one combined proof. The requirement to demonstrate seal → K1 → publication → grade is recorded in plan v4 L15. The known absence of that evidence produces `ERROR_SEAL_UNPROVEN`. Attack v2 N9/N12 and v4 N-1 through N-3 are existing statuses. `docs/TODO_CONSOLIDATED.md:48–54`, `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:332–346,703`, `logs/e2e_session/OWNER_RULING_no_manual_approval_20261130.txt:1–6`, `logs/e2e_session/OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt:2–4`.
- **NEW.** The replay publisher stops a normal two-session progression and its standalone path omits the known-time handoff. K3 can strand a release record when staging resumes before release recovery. **CHANGES A RULING.** None.
- **Not searched.** Live run state, rigs, other hosts, SER8, private remotes and external archives.

# X-ITEM6 · Round 1 · Team Beta pre-commit review

2026-12-01 PST. Base read `883f39d7d4114280fee9753acc47e1b2fb63a98b`. Candidate `/home/michael/tfm_worktrees/_land_item6_v4`. All 36 request hashes and all 152 candidate checksums match. The package has 153 `FILES.txt` lines and 152 `SHA256SUMS` lines, one more each than the request states. The item 4c list overlaps only at `./FILES.txt`. `git status --porcelain` at initial read:

```text
?? docs/exchange/to_beta/X-ITEM6_R1_ALPHA_REVIEW_REQUEST_code.md
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Four R3 gates | NO OBJECTION | — |
| Q2 · Steps 0 and 1 | NO OBJECTION | — |
| Q3 · N1 rollback and crash coverage | SUGGESTION | — |
| Q4 · Attack v4 notes | SUGGESTION | — |
| Q5 · Step 5 diagnostics | NO OBJECTION | — |
| Q6 · Atomic landing | NO OBJECTION | — |
| Q7 · Landing v4 after the combined proof | OBJECTION | LIVE — The supplied publisher can stop an ordinary replay at the same-day evening transition, and K3 can leave a completed release without its completion record after an interruption. |

## Finding 1 · Governing material omitted from Alpha’s prior record

**ALREADY RECORDED.** Carry forward the resolved execution-set contract and the K2 stream-binding condition cited in plan R3 Finding 1. For K3 and replay, cite the owner’s November 26 grade-before-release ruling directly, the publication schema’s manifest bounds and lineage, and the consumer contract’s file order. The amended Selfplay contract governs audit-only triggers and the walk-forward gate. The consumer contract and plan v4 §3.4 use different orders for different purposes. File rows retain the canonical order, and the loop advances by the draw that became available next. `docs/exchange/from_beta/X-ITEM6-PLAN_R3_BETA_REVIEW.md:43–45`, `docs/exchange/from_beta/X-OUTCOME-K125_R1_BETA_REVIEW.md:41–43,57–59`, `docs/CLAUDE_CODE_INSTRUCTIONS_RESOLVED_EXECUTION_SET.md:38–54`, `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:9–12`, `docs/DATASET_PUBLICATION_SCHEMA_v1.md:74–82,93–109`, `docs/DAILY3_CONSUMER_CONTRACT_v1.md:435–451`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`, `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:332–346`.

## Answers

### Q1 · Four R3 gates

1. The canonical workspace lock is shared across all three entry points. Chapter 13 now journals intent before spawn, then PID and start time, then exit. A restart checks for a live or unknown child before even invoking the grader’s `--help`. G03 passed independently. Alpha’s E43G and E44 passed. The journal-removal mutant that survives E43G leaves the `/proc` backstop active on that path. `agents/watcher_loop.py:412–453,516–539,637–671,1512–1535,1655–1661,1735–1747`, `tests/test_watcher_loop_lane_a.py:764–780`, `tests/test_loop_entry_replay.py:331–373,389–402`, `docs/drafts/item6_v1/fix_r1_na_nc/Dentry.txt:29–30`, `docs/drafts/item6_v1/fix_r1_na_nc/Dentrymut.txt:5–7`.
2. Chapter 13 writes a dedicated invocation result with the selected sealed grade. WATCHER verifies the payload digest, cycle, grading version and digest, due target, primary arm and paths. It admits the freshly written primary-arm `ERROR_MISSING` with no ledger line for genesis and checks the expected line and record digest for a prior seal. G09, G10, GA7 and GA8 passed independently. Alpha’s E42 and E25 passed on their fixtures. `chapter_13_orchestrator.py:1123–1159,1383–1387`, `agents/watcher_loop.py:937–1002`, `tests/test_watcher_loop_lane_a.py:932–981`, `docs/drafts/item6_v1/fix_r1_na_nc/Dentry.txt:26–28`.
3. The paired Chapter 13 takes `audit_only` at creation and writes the separate record. G15 and Lane G’s audit tests passed independently. E20A independently refused a pre-existing actionable request, and Alpha’s E25 watched the write boundary when a trigger fired. G15’s simulated old interface can still leave an actionable file and then stop. The reviewed pair includes the audit interface, so that fallback provides no basis for mixing versions. `agents/watcher_loop.py:889–902,1003–1012,1645–1665`, `chapter_13_triggers.py:488–547`, `tests/test_watcher_loop_lane_a.py:1111–1134`, `tests/test_loop_entry_replay.py:298–305,440–450`.
4. The maker verifies the explicit local set and declares the Step 1 manifest key before writing the marker. WATCHER refuses if either declaration is absent. G14 exercised crossed paths at the runner boundary. G43, G46 and E41S passed independently. Alpha’s E41 checked local P0.5 records and observed no remote transport. Q4 covers the remaining manifest reread. `scripts/make_loop_workspace.py:133–148,263–285`, `agents/watcher_loop.py:295–309,332–347,457–495,1132–1144`, `tests/test_watcher_loop_lane_a.py:1084–1108,1808–1819`, `tests/test_loop_entry_replay.py:143–195`, `tests/fixtures/loop_replay/loop_harness.py:525–545`, `docs/drafts/item6_v1/fix_r1_na_nc/Dentry.txt:24–25`.

### Q2 · Steps 0 and 1

I found no loop dispatch route to Step 0 or 1. Routine decisions and rejected requests dispatch `[6]`. Fixture and approval routes validate an increasing list drawn from `{3,5,6}` that ends in 6. G41, G42 and G45 passed. WATCHER’s use of the Step 1 manifest to freeze the execution set is a configuration read. The Step 0 helper is available for the deferred regime route. `agents/watcher_loop.py:362–401,1016–1055,1247–1258,1715–1723,1751–1764,1774–1797`, `agents/watcher_agent.py:1894–1917,2112–2117`, `agents/watcher_regime_step0.py:82–113`.

### Q3 · N1

Record both attack v2 N9 limits for item 7 safeguard (c). A path hash identifies the path without recovering it, and unknown provenance can leave `old_value` empty. The launch journal and N1 are separate writes after `Popen`, so a parent kill can leave a child with no N1 row. The 44 N1 tests passed and do not close that interval. Item 7 needs a durable rollback reference and a way to reconcile launch intent with the applied record before using it to undo changes. N1 is opt-in in v4. `agents/watcher_applied_record.py:181–185,627–650,722–754`, `agents/watcher_agent.py:3124–3141,4166–4168,4213–4216`, `logs/e2e_session/OWNER_RULING_no_manual_approval_20261130.txt:6`.

### Q4 · Attack v4 notes

Record N-1 through N-3 as follow-ups. N-1 requires editing and rehashing the decision, then using the explicit approval hook. Bind the request back to its pinned fixture before expanding that hook’s use. N-2 requires a changed manifest that emits a second or abbreviated level flag or drops `--enable-diagnostics`. Check the effective arguments before relying on full diagnostic coverage in customized workspaces. N-3 requires a Step 1 manifest change after start and before the first dispatch. Any additional check belongs at execution-set resolution, since the preflight runs before the child-launch hook. These assessments come from reading the code and attack probes. `agents/watcher_loop.py:350–359,362–401,1132–1141,1563–1575,1751–1764`, `agents/watcher_agent.py:1903–1917,1954–1975,2112–2118,3116–3118`, `meta_prediction_optimizer_anti_overfit.py:2903–2905,3374–3378,3390–3392`.

### Q5 · Diagnostics

The parser default remains `legacy`. The reviewed reinforcement manifest already enables diagnostics, the hand fragment sets the WATCHER default to `full`, and loop params also carry `full`. The startup and launch checks guard against an undeclared level. G40, G44, G47 and registry R01–R03 passed. Q4 describes the limit of the argv check. `agent_manifests/reinforcement.json:179`, `docs/drafts/item6_v1/manifest_fragments/reinforcement.default_params.json:10–32`, `agents/registry/parameter_registry.py:432–438`, `agents/watcher_loop.py:312–325,556–570,1488–1497,1645–1651,1782–1785`, `meta_prediction_optimizer_anti_overfit.py:3374–3378`.

### Q6 · Landing order

The WATCHER CLI imports the loop before parsing any command. Land the paired modules and the owner-applied manifest keys together. The combined proof should use the actual assembled landing bytes, including the owner’s manifest edits. If code changes, the owner’s sequence puts the revised bytes back through review before that proof. `agents/watcher_agent.py:4163–4170,4222–4224`, `docs/drafts/item6_v1/READY_ITEM6_SYNC_20261130.md:215–234`, `OWNER_BY_HAND.txt:1–11,23–28`, `logs/e2e_session/OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt:4`.

### Q7 · Landing after proof

Findings 2 and 3 are live on the reviewed package. The supplied passing gates cover other fixtures and cut points. Put the corrected publisher and release recovery through the corresponding gates before using the combined proof as landing evidence. Item 7’s regime and walk-forward work remains governed by the owner’s build order. `docs/TODO_CONSOLIDATED.md:53–54`, `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:332–346,703`, `tests/test_stage_release_k3.py:861–911`.

## Additional findings

### 2. LIVE · The replay publisher fails the normal draw sequence and leaves out known-time evidence

`publish --upto` takes a prefix in input order and sets `last_draw` from its last stored row. WATCHER compares that manifest field to the previous cycle’s target before it reads the dataset’s actual latest key. On a synthetic canonical history, advancing an ordinary prefix from a complete day published the following evening ahead of its midday. `pin()` returned `STOPPED version_gap` for the expected midday. I also published two correctly prepared canonical prefixes, one through midday and the next through that date’s evening. The second manifest still reported midday while the grading code’s latest key was evening. This hits the same pre-grade refusal on a valid chronological successor. E25 ends its first fixture at an evening and only adds the next midday. `scripts/make_loop_workspace.py:373–415`, `agents/watcher_loop.py:1393–1436`, `pool_contract.py:192–216`, `tests/test_loop_entry_replay.py:41,60–72,278–288`, `tests/fixtures/loop_replay/loop_harness.py:310–327,401–425`.

The standalone `publish` command also writes no outcome-known line. A separate scratch run with a valid one-draw successor and an earlier receipt-backed seal produced `ERROR_SEAL_UNPROVEN` from the real sealed grader because the known log was absent. The E25 test helper calls K1 before it invokes the publisher. This is the recorded L15 negative control occurring on the supplied standalone path. `scripts/make_loop_workspace.py:373–418`, `tests/fixtures/loop_replay/loop_harness.py:401–425`, `pool_contract.py:1092–1115`, `agents/watcher_loop.py:983–1002`, `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:703`.

Select the replay prefix in physical release order, serialize it in canonical file order, and derive the manifest bounds from chronological keys. Make the supported publishing flow establish K1 before publishing a successor. Exercise it from a single canonical source through an evening → midday → evening sequence, using the real grader and a receipt-backed prior seal for each successor. Check both coverage and due-grade selection. The present failures reduce grading coverage. Their effect on held-out hit rate remains unmeasured.

### 3. LIVE · K3 can lose a release completion record after the next stage

K3 moves the released pointer after writing `releasing`, then appends `released`. A same-version retry can reconstruct the end record, but stage sees equal candidate and current digests and is free to replace the candidate before that retry. I injected an `OSError` on the `released` append after the first pointer move. Release returned 2. The next stage returned 0, release before grading correctly returned 3, and release after grading returned 0. A further release retry returned 0 while the first candidate still had only its `releasing` row. KE6 tests immediate retry with both pointers still at the interrupted version. The extra stage is an ordinary supported operation and permanently removes the first release from the recovery branch. `scripts/stage_release.py:280–295,330–337,403–443`, `tests/test_stage_release_k3.py:861–911`.

Reconcile the released pointer’s outstanding release record under the stage lock before the next stage replaces the candidate, or require that reconciliation before allowing the next stage. Extend KE6 with the next stage between the interrupted release and its retry. Verify one completed record per moved pointer and the preserved grade references. The probe showed missing release evidence. It showed no change to the recorded grade.

## Evidence run and read

Activated `~/venvs/torch` and ran the candidate over a scratch clone of `883f39d`. Lane A passed 30/30, the Step 0 switches suite passed 16/16, K3 passed 13/13 plus its parity control, N1 passed 44/44, and diagnostics registry passed 3/3. Lane G passed nine tests on the first invocation and GA2 passed after supplying its required `2eb65de` base clone. On a separate scratch copy, removed only the harness’s `/tmp` output restriction to run E41S and E20A. Both passed. Their fixture called CPU scoring directly in-process, and both entry subprocesses refused before a grader or Step 6 started. The publisher and K3 findings came from separate synthetic probes under `/tmp`. Alpha’s other entry legs, mutants and combined-lane results were read from its reports. The owner-applied manifest assembly, the combined fresh-copy proof, and hit rate over unseen draws are **UNAVAILABLE** in this review. `tests/test_step0_switches_item6c.py:866–903`, `tests/fixtures/loop_replay/loop_harness.py:34–43,432–447`, `tests/test_e2e_vote_harness.py:80–100`, `tests/test_c13_audit_result_g.py:508–516`, `docs/drafts/item6_v1/READY_ITEM6_FIX_R1_NA_NC_20261130.md:78–90`.
