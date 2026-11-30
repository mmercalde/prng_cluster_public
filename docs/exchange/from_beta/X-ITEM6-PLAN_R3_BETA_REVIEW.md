# X-ITEM6-PLAN · Round 3 · Team Beta plan review

2026-11-30, 12:40 PST read started. Base `d1dfa3fac9b670df1b976cb0667efebbb6c8e1ae`.
PLAN4 is `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md`. Its SHA-256 is `505edbd767d77697506ad370a683fbe9967dace237a6eed957044604aa8a8fd8`, matching the request.

`git status --porcelain` at the initial read

```text
 M docs/exchange/DEFERRED.md
 M docs/exchange/LEDGER.md
?? docs/drafts/item6_v1/
?? docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-ITEM6-PLAN_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-ITEM6-PLAN_R2_BETA_REVIEW.md
?? docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-OUTCOME-K125_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md
?? docs/exchange/to_beta/X-ITEM6-PLAN_R1_ALPHA_REVIEW_REQUEST_plan.md
?? docs/exchange/to_beta/X-ITEM6-PLAN_R2_ALPHA_REVIEW_REQUEST_plan.md
?? docs/exchange/to_beta/X-ITEM6-PLAN_R3_ALPHA_REVIEW_REQUEST_plan.md
?? docs/exchange/to_beta/X-LOOP-OVERVIEW_R1_ALPHA_REVIEW_REQUEST_reference_doc.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
?? docs/exchange/to_beta/X-OUTCOME-K125_R1_ALPHA_REVIEW_REQUEST_code.md
```

## Prior record

- **Searches run.** `rg -n -i` across the project catalog, Beta rulings and requests, proposals, chapter and audit files, consolidated TODO, backlog, leads and exchange records. Queries covered workspace claims, child liveness, torn seals, decision recovery, stream binding, execution sets, Step 1 search authority, the Chapter 13 JSON result, and N1 provenance and retry. Read PLAN4, Beta R2, the owner rulings for item 6 and build order, `CLAUDE.md`’s learning-loop section, the architecture overview and the owner-amended Selfplay authority contract.
- **ALREADY RECORDED.** R3 supplies searches and cites the governing material from R2 Finding 1. Michael adopted owner Q1–Q11 at 12:23 PST, including `APPROVAL_STALE`, pinned histories and stop on grade without a stored decision. Q12 remains open. The R3 closing line “Open: 12” and PLAN4’s carried-forward open labels are stale. The opening of the request and PLAN4 §9 correctly state the disposition. `docs/exchange/to_beta/X-ITEM6-PLAN_R3_ALPHA_REVIEW_REQUEST_plan.md:3,24–56,134–138`, `PLAN4:797–839`, `logs/e2e_session/OWNER_RULING_item6_questions_20261130.txt:1–3`.
- **NEW.** Findings about the proposed recovery rules and the landed interfaces they call are detailed below. **CHANGES A RULING.** None.
- **Not searched.** The host beyond the named repository records and test environment, ser8 archives, the private repository, rigs, live state and the 4c and K landing worktrees.

| Question | Position | Severity |
|---|---|---|
| Q1 · Approval and restart | OBJECTION | LIVE — A restart can launch a second grader while the separately launched Chapter 13 child is still running. |
| Q2 · Identity | OBJECTION | LIVE — The landed JSON result omits the selected grade payload, and a fresh ledger produces a genesis result that §3.3 refuses. |
| Q3 · BOOTSTRAP | OBJECTION | LIVE — The cwd fallback creates a pending request the existing approval readers can consume. |
| Q4 · Gates | OBJECTION | LIVE — The proposed zero-node manifest leaves three real remote targets in the resolved set before the replay can reach Step 1. |
| Q5 · N1 | SUGGESTION | — |
| Q6 · Step 1 version | NO OBJECTION | — |

## Finding 1 · Governing material omitted from the prior record

**ALREADY RECORDED.** Add the resolved execution-set contract to §3.11 and L41. WATCHER and the CLI use the same resolver, a partial set must be explicit, and a local-only run still verifies its local target. Add Step 1 search proposal §2.5 alongside §2.4. It specifies who can open a search and why a BOOTSTRAP trigger or new publication cannot open one. Carry forward the recorded K1/K2/K5 replay condition from Beta’s earlier review. Before grading or writing, bind the resolved dataset, known log, seal ledger and receipts, and grade output to the declared stream. L18 and L29 exercise correctly paired paths. Include the partial and fully specified crossed-stream refusals in the real entry gate. `docs/CLAUDE_CODE_INSTRUCTIONS_RESOLVED_EXECUTION_SET.md:38–54,64–73,79–89`, `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:203–237`, `docs/exchange/from_beta/X-OUTCOME-K125_R1_BETA_REVIEW.md:57–59`, `PLAN4:217,603–623,706,718`.

## Answers

### Q1 · Approval and restart

The durable decision and request hash binding, the receipt classes, and the `APPROVAL_STALE` handoff address the corresponding R2 points. Put the claim at a fixed canonical workspace path, or validate all three entry points against the same configured root before they take a claim. §3.7a uses `loop_runs/.workspace.claim` while §4 exposes `--loop-runs-dir`, and §3.6 accepts it on the approval commands. If the claim follows that option, two invocations in the same clone can acquire different locks while sharing Step 6 and Chapter 13 output. Extend L44 to try differing runs directories in the same workspace. `PLAN4:386–404,406–412,421–428,443–458,603–605,628–632,733`.

Journal the Chapter 13 subprocess with the same durable intent and child identity as step children. §3.2 invokes it separately from `run_step`, while §3.7b only specifies the `_loop` hook. After the parent dies, the grade-call row can see no grade and start a second grader. A scan for processes whose cwd equals the workspace misses a child in `c13_home`. Extend L43 to kill the parent during grading and attempt a restart while that grade child is alive. In the grade-call rows, match a newly durable grade by the pinned grading version, due target and primary arm when `expected_seal.kind` is `none`. Genesis and the stale-approval successor can write a missing-grade row with no seal line to match. `PLAN4:247–274,365–368,430–441,462–471,720,732`, `agents/watcher_agent.py:3084–3094`, `pool_contract.py:1047–1065,1233–1256`.

Make terminal records and approval-specific recovery take precedence for their cycle over the generic `DECIDED` rows. The table says first matching row, yet an interrupted approval with a sealed batch can also match `DECIDED/SEALED`. Specify the durable `INTERRUPTED` and cooldown disposition if Step 6 sealed before the cooldown write. Preserve `COMPLETE_ABSTAINED_RECOVERED` and the abstain refs on both the interrupted and rejected routes. Make the disposition for a durable `STOPPED` explicit. Pin the fixture contents or its bound request inputs before grading so the cut after `c13_result.json` can reproduce the same decision without reading a changed fixture. Exercise these states in L31 and L45. `PLAN4:264–274,321–330,397–412,460–483,720,734`.

### Q2 · Identity

The loop-only encoding and pre-grade range and membership checks address the argv concern. The intended selected-grade comparison is the right check. At `d1dfa3f` the selected grade lives in diagnostics as `sealed_grading`. `run_cycle()` reads it but exposes only a diagnostics summary and trigger fields in its returned result. `--json` prints that result after diagnostics has printed progress to stdout. Define the machine-readable handoff explicitly on the landing base, including how the selected grade and grading identity reach `c13_result.json` and how the loop obtains framed JSON. An output dedicated to the current invocation, bound to its cycle and pinned dataset, would let L35 verify the actual success path as well as malformed output. Keep the normal-entry L17 and L33. `PLAN4:230–242,257–263,298–317,705,721–724,845–847`, `chapter_13_diagnostics.py:275–302,943–962,1086–1087,1108–1115`, `chapter_13_orchestrator.py:307–332,407–419,515–525,1202–1205`.

With an empty seal ledger and declared `step6_k20`, a synthetic fixture using the landed grading function and the landed Chapter 13 selection statements selected `ERROR_MISSING`, arm `step6_k20`, `ledger_line=None`, `counted_due=False`. §3.3(a) accepts only `null` at genesis, so L42’s intended first `[6]` leg would stop. Admit the exact expected absence for genesis, with the pinned grading identity, due target and primary arm checked. Keep other errors terminal and preserve the actual state and reason. Run L42 on a genuinely fresh ledger through the real Chapter 13 grading path. `PLAN4:298–315,713,731,735`, `pool_contract.py:1047–1065,1233–1246`, `chapter_13_diagnostics.py:223–251,275–302`.

For L17, label the one-token parser refusal as a control with the `seal_k` manifest key installed, or leave that proof to the reached encoder mutant. The landed Step 6 manifest has no `seal_k` key, §4 adds it in item 6, and WATCHER filters undeclared inputs before encoding. An unmodified base that lacks the key drops the offer before the parser can reject it. `PLAN4:638–639,679–683,705`, `agent_manifests/prediction.json:172–198`, `agents/watcher_agent.py:2180–2201,2598–2617`.

### Q3 · BOOTSTRAP

If Michael answers Q12 yes, the audit-only-at-creation design addresses R2. Keep `--no-llm`, the `escalated` unit case and the bound fixture as the sole authority for `--approve-loop`. L36 should record file creation from before the subprocess starts through its exit or interruption. Use a filesystem event watch or a write-boundary check for the “never created” assertion. Polls can miss a short-lived file. `PLAN4:354–364,369–382,724–726`, `chapter_13_orchestrator.py:438–506`, `docs/CHAPTER_13_AUDIT.md:188–192`, `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:79–101,513–547`.

If Michael answers Q12 no, the cwd fallback as written leaves the request actionable. From `c13_home`, Chapter 13’s own `--approve` reads the relative `pending_approval.json` and calls the learning loop. WATCHER also reads a pending file at its configured path. Moving the cwd gives the request a different location while preserving its `pending` status and executable name. It also leaves §3.5’s allowed-outcome check expecting an `audit_only` file the fallback does not produce. Use a creation-time route that meets BOOTSTRAP or wait for the general P2 gate before invoking the trigger-producing path. `PLAN4:365–375,765,832–836`, `chapter_13_triggers.py:57,431–448,502–537`, `chapter_13_orchestrator.py:1194–1196`, `agents/watcher_agent.py:4312–4345`.

### Q4 · Gates

The local resolver probe with copied checkout configs and an empty provisioning manifest returned four verification targets, three remote. Supplying an explicit empty set was refused. Normal `run_step` freezes the resolved set before both the SSH/GPU preflight and the dataset gate. The provisioning fallback in §3.11 therefore cannot provide the proposed isolation at this base. An explicit local-only execution set can preserve real P0.5 verification. In that case L41 should assert local verification and zero remote transport. If lane D uses transport doubles, install them before both preflight paths and retain the real resolver, selection and fail-before-dispatch decision. Make the offline assertion a precondition of L09, L25 and L28. A zero shim-call count by itself also occurs when WATCHER exits before either gate. Require the preflight records and the intended dispatch or refusal from each leg. `PLAN4:614–623,670–677,697,714,717,730,782`, `execution_set.py:252–267,570–609,648–650`, `agents/watcher_agent.py:1952–1975,2094–2114,2297–2344`, `preflight_check.py:316–356`.

With those preconditions, L09 names the real selector and its matching-version, absent-search and wrong-version branches. L25 now exercises those branches and L28 through the normal entry. For L28, assert the Step 0 stub started despite a fresh prior artifact and the Step 1 child got the refreshed context and effective bounds along with the search ID from the real selector. That demonstrates dispatch and handoff. The owner’s real recomputation requirement still needs evidence from the real Step 0 path. `PLAN4:697,714,717,851`, `agents/watcher_agent.py:2135–2172,2400–2429,2446–2499`, `docs/TODO_CONSOLIDATED.md:172–173`.

### Q5 · N1

Yes on recording effective changes, fixed IDs across write retries, and full references for resubmission. Tighten N04 to distinguish the same in-range integer from two sources. Put the outcome sentinel in an unapplied LLM offer, then use the identical integer as an independently supplied setting and verify it remains visible there. Say which provenance is required for each of `value`, `old_value` and `manifest_default` when the origin is unknown or a value came from outcome data. Type and bounds alone cannot distinguish those cases. Include resubmission after a failed file or directory sync, with all rows already readable and no IDs missing, and require a successful sync before returning refs. N05/N13 currently name a byte cut and a lost acknowledgement, while N07 checks that a sync failure surfaces. `PLAN4:555–598,743–747,752–753`, `logs/e2e_session/OWNER_RULING_watcher_applied_record_20261130.txt:1–2`, `docs/exchange/from_beta/X-OUTCOME-K125_R1_BETA_REVIEW.md:77–79`.

### Q6 · Step 1 version

Yes, §3.2a reads the current version rule correctly. WATCHER uses the dataset already frozen by P0.5 and compares both version ID and SHA-256 with the open search record before dispatch. Effective configuration must also agree. For an operator-pinned search, use the explicit pin input and compare it at selection. §2.5 permits an operator-opened search for this replay, and §3.5 makes a bound fixture the source of the regime dispatch. Opening the search supplies a prerequisite for that dispatch. Report the version refusal and absence of a seal for that cycle. Its effect on coverage can be counted in replay, and its effect on hit rate needs item 7’s walk-forward comparison against the current configuration and `k/1000` on unseen draws. `PLAN4:247–275,281–294,376–382,697`, `agents/watcher_agent.py:2400–2429,2446–2499`, `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:203–237`, `docs/TODO_CONSOLIDATED.md:46–47`.

## Additional findings

2. **NEW in item 6 · The receipt recovery gate misses a cut inside the first seal row.** Torn-ledger grading and the same-version retry limit are already recorded in the grading reviews. Here the gap is in the proposed restart decision. `read_ledger()` reports a final row without a newline as `OPEN_TAIL` with no parsed record, even if its JSON is complete. The writer closes that tail on a later append. Counting only parsed records for the cycle can turn this state into `UNSEALED` and retry it. With a complete JSON row cut before its newline, the old row then becomes a closed row without a receipt and can take the first slot in non-live grading. Record a pre-seal boundary or otherwise classify an unexplained open tail in this stream before retry. Add L31 cuts inside the first row and before its final newline, and verify whether the expected first slot and pool survive recovery. Effects on hit rate remain to be measured. `PLAN4:443–458,720`, `pool_contract.py:381–413,505–531,1005–1022`, `docs/exchange/from_beta/X-GRADING-LINK_R1_BETA_REVIEW.md:56`, `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md:42–44`.

## Evidence

Ran read-only searches, line-numbered source reads, status and checksum checks. With `~/venvs/torch` active, ran the resolver on copied configuration files and the sealed-ledger grader on a synthetic one-draw fixture under `/tmp`. Ran the exact Chapter 13 selection statements against the grader’s return value. The probes used no WATCHER, Chapter 13 process, Step 6 process, worker, pipeline or remote connection. The proposed implementation, BASE6 and L/N gate results are **UNAVAILABLE** in this plan round. Hit rate on unseen draws is **UNAVAILABLE** here.
