# X-STEP0-TRSE-REPAIR R2 — Beta review

Round 2 · 2026-11-28 · Code before commit · Base read `5c0e8d21c33448c81a66a73b086f0683e2426193`

Landing set read from `/home/michael/tfm_worktrees/_land_step0_v1/FILES.txt`.

`git status --porcelain` at intake

```text
 M docs/exchange/DEFERRED.md
 M docs/exchange/LEDGER.md
?? docs/drafts/step5_vmap_guard_v1/
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP0-TRSE-REPAIR_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R2_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R3_BETA_REVIEW.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
?? docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R2_ALPHA_REPLY.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R1_ALPHA_REVIEW_REQUEST_design.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R2_ALPHA_REVIEW_REQUEST_design_rev2.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R3_ALPHA_REVIEW_REQUEST_code_before_commit.md
```

| Question | Position | Severity |
| --- | --- | --- |
| Q1. F1 and six conditions | NO OBJECTION | — |
| Q2. Freshness and refusal | OBJECTION | LIVE — WATCHER can skip Step 0 on a fresh default context even when a supported parameter override requests a different input or output. |
| Q3. History | NO OBJECTION | — |
| Q4. Landing script | OBJECTION | THEORETICAL — the observed history race requires a concurrent Step 0 writer during the one-time, quiescent landing. |
| Q5. Tests | SUGGESTION | — |

## Prior record

- R2 supplies searches, scope, labels and exclusions. I repeated S1 and S2 with `git log --oneline f0d99df..HEAD -- <listed paths>` and `git grep -l -E 'trse_context|confirmed_windows' -- '*.py' '*.json' '*.sh'`, then used `rg -ni` for Step 0, TRSE, confirmed windows, overrides, force, pointer and publication across the exchange, owner logs, rulings, proposals, audits, consolidated TODO, contracts and landing reports. I read the base, the landing set and the design. Scope excluded rigs, Proxmox hosts, archives, outside repositories and chat. `docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R2_ALPHA_REPLY.md:8-21`.
- **ALREADY RECORDED** — F1–F3, the undefined logger, the four-field landing and 50-entry cap, the WATCHER-only force bypass, and Attack 3 N1–N5. Earlier F1 conditions are recorded in `logs/e2e_session/BETA_POSITION_step0_F1_supplement_20261128.txt:2-4`. Michael's subsequent schema and history decision governs. `docs/TRSE_STEP0_AUDIT_v1.md:285`, `docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md:75`, `docs/TODO_CONSOLIDATED.md:70,132-133`, `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt:1-6`, landing `ATTACK_STEP0_REPAIR_20261128.md:237` and `ATTACK3_STEP0_REPAIR_20261128.md:124-148`.
- **NEW** — The observed override mismatch, the rollback gap that survives the proposed N1 checksum check, and the landing outcome after a synthetic pointer advance. **CHANGES A RULING** — none proposed.

### Finding 1. Governing dataset contract omitted from the prior record

**ALREADY RECORDED authority.** The runtime dataset contract supplies the freeze-at-run-start, absolute version path, immutable digest and fail-before-dispatch rules. The publication schema specifies atomic pointer replacement and immutable version files. Both directly govern the inputs to Q2 and Q4 and belong in the prior record. The P0.5 implementation brief also calls out divergence between freshness and dispatch. The conditional use of cut-off in the context loader is a comparison of context metadata against the run's identity. The frozen digest remains the dataset authority. `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:45-79`, `docs/DATASET_PUBLICATION_SCHEMA_v1.md:23-31,98-115`, `docs/CLAUDE_CODE_INSTRUCTIONS_PHASE_6_P0_5_IMPLEMENTATION.md:40-60,80-92`, landing `trse_context_io.py:107-136,168-196`.

## Q1. F1 and the six conditions

1. Step 1 still declares `trse_context`. G3 compared both manifests with base and confirmed Step 0 drops exactly the three unsupported keys, retains the four accepted defaults and retains `skip_on_fail`. `agent_manifests/window_optimizer.json:262`, landing `agent_manifests/trse.json:12-22`, `tests/test_step0_trse_repair.py:659-673`.
2. The artifact changes as Michael directed. Step 0 adds the identity block and migrates the old `confirmed_windows` list before writing. The existing analytical fields remain available to both readers. I have no objection to the owner's decision. `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt:1-5`, landing `trse_step0.py:895-915`, `window_optimizer_bayesian.py:645-664`, `window_optimizer_integration_final.py:3010-3032`.
3. The retirement note is drafted in the landing materials. The S121 plan still shows the old keys, and the plan edit is outside this landing file list. Apply the prepared note before closing F1. The current parser takes neither control and the analysis gets its sizes and strides from `SCALES`. `docs/TRSE_INTEGRATION_PLAN_S121.md:63-69`, landing `FILES.txt`, `docs/drafts/step0_repair_v1/DOC_UPDATES_STEP0_20261128.md:50-69`, `trse_step0.py:110-114,638-646,815-825`.
4. G1 captured the real WATCHER command at a stubbed dispatch seam and parsed the exact arguments successfully. G2 ran the Step 0 script on synthetic input and verified the output. The shared loader is wired into both Step 1 paths, and the parity gates exercise acceptance and the resulting bounds. `tests/test_step0_trse_repair.py:429-470,608-650,1132-1184`, landing `window_optimizer_bayesian.py:36-48,645`, `window_optimizer_integration_final.py:3002-3016`.
5. F1 travels with both lifecycle repairs. The ordinary refresh carries history before replacing the context, and Step 1 writes history to the sidecar. Landing rollback has a separate concurrency issue in finding 4. Landing `trse_step0.py:901-915`, `window_optimizer.py:1252-1259`.
6. The checks measure command acceptance, artifact identity, preservation and bounds. No hit-rate test was requested or run. A bounds change alone gives no direction for prediction-pool hit rate. That comparison belongs in the learning loop on unseen draws at the same pool size, against the current settings and `k/1000`. `CLAUDE.md:43-66`, `docs/PITFALL_STATE_RECOVERY_YARDSTICK.md:9-16`.

## Q2. Freshness and refusal

**Finding 2. WATCHER freshness uses a different input or output from the command it would dispatch.** The freshness check reads `primary_output`, resolves the default input and incorporates caller overrides only in the two analysis parameter comparisons. The dispatch path accepts overrides for all four manifest defaults and passes an explicit dataset path through. In the stubbed WATCHER harness, with pointer dataset A and an A context, requesting explicit dataset B produced a success skip with zero dispatches. With a B context and the same request, WATCHER dispatched but the child reported the B context fresh. With an A context and a requested output file that did not exist, WATCHER also skipped. These use the same declared keys the normal `--params` interface accepts. The base's mtime check already took its paths from the manifest. The new identity check still takes those paths while incorporating analysis-parameter overrides. Resolve the effective Step 0 input, output and analysis parameters once for freshness and dispatch. Enforce the P0.5 frozen-input requirement before a freshness skip for any invocation where it applies. Base `agents/watcher_agent.py:930-979,1981-1988`. Landing `agents/watcher_agent.py:914-927,930-966,1014-1046,2035-2070,2078-2099,2155-2169,2490-2509,3950-3955,4268-4291`, `agent_manifests/trse.json:14-19`.

On the default path, the Step 0 stamp and draw array come from the same byte buffer. The Step 1 CLI freezes before dispatch, and the partition path forks. The explicit-version child freeze initially has `last_draw=None`. The loader recovers the date and session when it can reread bytes matching the frozen SHA-256. If either cut-off is unavailable, the digest and count still decide dataset match. For both frozen readers, a mismatched digest or absent stamp gives default bounds. A direct API caller without a freeze retains the documented unchecked path. An old-version context can pass freshness and still fail the reader's version check, as Attack 1 N3 already recorded. Landing `trse_step0.py:839-878,895-899`, `window_optimizer.py:2088-2143`, `window_optimizer_integration_final.py:3275`, `trse_context_io.py:107-136,168-196,221-273`, base `miner/dataset_authority.py:532-564`, landing `ATTACK_STEP0_REPAIR_20261128.md:231-233`.

G8 verified that a nonzero Step 0 child return still follows `skip_on_fail`. `--force-step 0` bypasses WATCHER's check only, as already recorded in Attack 1 N5. I passed the captured forced argv to the script with a matching context. It returned success and left the context byte-identical. Direct Step 0 `--force` bypasses the script check. Landing `agent_manifests/trse.json:12-19`, `agents/watcher_agent.py:1225-1255,2035-2045,2493-2509`, `trse_step0.py:819-858`, `tests/test_step0_trse_repair.py:831-837`, landing `ATTACK_STEP0_REPAIR_20261128.md:237-238`.

## Q3. History

For ordinary Step 0 and Step 1 writers targeting the same sidecar, the stable lock serializes both history updates. Carry keys identify the entire legacy JSON value and its occurrence count. The keys survive cap eviction, so a retry cannot reintroduce evicted legacy entries. Distinct completed Step 1 writes append once per call and retain the last 50 entries. The Step 0 error branch returns before replacement if carry raises. If carry succeeds and context replacement fails, the old context and migrated history remain available and a retry carries idempotently. The write-back warning uses a flushed print. The only history removal in the reviewed landing flow is the stop path discussed in Q4. Landing `trse_context_io.py:286-312,331-368,430-493`, `trse_step0.py:901-915`, `window_optimizer.py:1214-1259`, `tests/test_step0_trse_repair.py:1716-1744,1821-1835`.

## Q4. Landing script

The script compares presence, type and value of all four fields before carrying history or swapping. It stages and fsyncs the checked candidate before a single replace. A caught stop before replacement attempts history undo, preserving the lock inode. A stop after replacement exits 3 and preserves the installed files. A hard kill can leave the carry in place, so N2's log and runbook should cover interrupted verification and incomplete landing explicitly. N4's process scan is a point-in-time observation. Landing `scripts/step0_landing_refresh.py:123-175,227-268,394-451,470-520`, `docs/drafts/step0_repair_v1/ATTACK3_STEP0_REPAIR_20261128.md:78-95,131-145`.

**Finding 3. N3 starts at required-input resolution.** In a fresh WATCHER test process with a missing pointer, the exception was a `PointerResolutionError` from `get_step_io_from_manifest`. That helper resolves the required alias and calls `p05_freeze_dataset` before the later call named in N3. The helper's caller catches `ValueError`, and dataset-authority errors derive directly from `Exception`. Base's generic freshness path shares this behavior. Put the clean P0.5 refusal around the freshness entry path as well as any later freeze, and verify the actual no-prefreeze path returns the block before dispatch. Landing `agents/watcher_agent.py:896-927,957-979,1013-1017,1044-1046,2228-2236`, base `miner/dataset_authority.py:129-134,509-525`.

**Finding 4. The proposed N1 checksum guard leaves a carry-to-replace gap.** I scheduled the actual carry, undo and write helpers in a scratch tree. Landing carried 20 entries. A second Step 0 then found all 20 already carried and released the history lock. At that point the live SHA still equalled its original value. Landing undo moved the sidecar to evidence, and the second Step 0 replaced the legacy context. The tree then had no history file and no inline entries. All 20 were in evidence. A checksum recheck alone, even under the history lock, cannot see a writer that has finished carry and has yet to replace the context. If the script is to cover concurrent writers, serialize Step 0's carry through context replacement against the rollback using a shared lock. This interleaving requires a writer during the scheduled quiescent landing. Landing `trse_context_io.py:454-483`, `trse_step0.py:904-916`, `scripts/step0_landing_refresh.py:227-268,493-509`, `docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.md:3-9,29-34`.

**Finding 5. A pointer advance during candidate analysis is detected after the swap.** In a scratch landing tree I atomically advanced the pointer from A to B after the Step 0 child returned. All four fields matched the old context, the script installed A, the post-swap Step 1 check refused it against B, and the script exited 3 with all 20 history entries intact. The script compares with the original pointer until it refreezes the alias after replacement. Recheck the pointer's dataset identity before replacement so a publication already observed at that boundary stops before the swap. A later advance still needs the explicit after-swap outcome. This was a synthetic timing test. The repo still lists scraper integration as open. Landing `scripts/step0_landing_refresh.py:344-390,429-464`, `docs/DATASET_PUBLICATION_SCHEMA_v1.md:23-31,98-101`, `docs/PHASE6_PREREQS.md:15-22`.

## Q5. Tests

G9 checks both Rule A blocks against the base, including raw indentation for the partition source. It exercises bounds for an absent context, an old version, matching contexts that do or do not activate Rule A, and each existing empty-path behavior. The Bayesian harness calls the search with a stub objective and the partition harness executes the extracted production block in a fork child. These are source and behavior gates for the loaders and rule, with production fleet dispatch outside their scope. The fork and write-back coverage is useful for the identity and history changes. Landing `tests/test_step0_trse_repair.py:261-381,1132-1253,1330-1404,2043-2082`.

Add the effective dataset and output override arms to G5 and a missing or malformed pointer arm that starts before the freeze. The existing WATCHER child prefreezes an explicit version and its override arm covers only `k_clusters`. G5's force arm asserts dispatch, which is appropriate for the current scope. For the landing follow-up, drive a pointer move before swap and the N1 carry/undo/replace ordering. The current landing guards cover candidate edits, a changed live context and a loader refusing after swap. Landing `tests/test_step0_trse_repair.py:429-470,785-837,1897-1922,1977-1992`.

## Verification

**38/38 passed**, including the hygiene check. The run ended with `COMPLETION SENTINEL: PASS`. Matching contexts took the Rule A bound `[6, 32]` and foreign contexts took default bounds `[6, 50]` for the synthetic fixtures in both reader paths. The additional findings above required targeted checks outside those gates. Landing `tests/test_step0_trse_repair.py:1361-1379,2043-2106`.

I ran the suite with the torch environment active and CUDA disabled on a temporary checkout of the requested base with the landing set overlaid. I also ran targeted synthetic checks for the dataset and output overrides, the forced argv, the missing-pointer route, the carry/undo/replace ordering and the pointer advance. The suite used synthetic fixtures and stubbed production dispatch. I read Alpha's reported 27/27 mutation result. The owner's live refresh and fleet behavior remain unverified in this review. Michael retains the landing decision. Landing `docs/drafts/step0_repair_v1/READY_STEP0_FIX2_20261128.md:212-231`.
