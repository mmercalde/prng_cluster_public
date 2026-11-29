# X-STEP0-TRSE-REPAIR R3 — Beta review

Round 3 · 2026-11-28 · Code before commit · Base read `fcd2aeb80c4799ebe4f1df011e36fa65d6112acc`.

Landing set `/home/michael/tfm_worktrees/_land_step0_v2/FILES.txt`.

`git status --porcelain` at intake, 16:37 PST

```text
?? docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP0-TRSE-REPAIR_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP0-TRSE-REPAIR_R2_BETA_REVIEW.md
?? docs/exchange/to_beta/X-LOOP-OVERVIEW_R1_ALPHA_REVIEW_REQUEST_reference_doc.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
?? docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R2_ALPHA_REPLY.md
?? docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R3_ALPHA_REPLY.md
```

## Prior record

- **Searches.** Checked the R3 prior record and its inherited R2 searches. Ran `git diff --name-only 5c0e8d2 fcd2aeb`, compared the R2 and R3 landing sets with `git diff --no-index`, and searched `docs/` and the landing reports with `rg -ni` for freshness versus dispatch, output overrides, pointer movement, history locks, interrupted undo, and evidence-write failures. The search included the Beta rulings, proposals, chapter audits, consolidated TODO and exchange. The main Git change between the two bases touches no R3 landing file. `docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R3_ALPHA_REPLY.md:3`, `docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R2_ALPHA_REPLY.md:8`.
- **ALREADY RECORDED.** The owner requires a single landing refresh with exact parity on four fields. The runtime contract, publication schema and P0.5 brief govern run-start freeze, verified immutable input and absolute dispatch. R2 recorded the four defects retested here. Attack 4 A1–A6 and FIX3's default-file success check are recorded statuses. `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt:2`, `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:3`, `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:45`, `docs/DATASET_PUBLICATION_SCHEMA_v1.md:23`, `docs/CLAUDE_CODE_INSTRUCTIONS_PHASE_6_P0_5_IMPLEMENTATION.md:40`, `docs/exchange/from_beta/X-STEP0-TRSE-REPAIR_R2_BETA_REVIEW.md:53`, landing `docs/drafts/step0_repair_v1/ATTACK4_STEP0_REPAIR_20261128.md:140` and `READY_STEP0_FIX3_20261128.md:260`.
- **NEW.** The R3 repairs, their gates and Finding 1 below. **CHANGES A RULING.** None. **Not searched.** Rigs, Proxmox hosts, remote repositories, ser8 archives or chat outside the available record.

| Question | Position | Severity |
| --- | --- | --- |
| Q1. WATCHER freshness and P0.5 | OBJECTION | THEORETICAL — the recorded path divergence requires an explicit blank or null output override and a launch outside the repository root with the relative Step 0 script available. |
| Q2. Refusal, history and landing | OBJECTION | THEORETICAL — recovery can fail with a traceback if a hard interruption leaves a partial undo or an I/O error strikes while the script finalizes evidence. |
| Q3. Anything that should stop landing now | NO OBJECTION | — |

## Q1. WATCHER freshness and P0.5

The R2 **LIVE** objection is resolved. WATCHER freezes the P0.5 dataset before the freshness decision and before the force bypass. The same merged invocation supplies the freshness check and the named command arguments for the default and nonblank overrides. An A context with explicit dataset B dispatches B. A B context with dataset B skips. A missing output override dispatches to the override's absolute path, and a fresh relative override is read at that path. The generic P0.5 dispatch block calls the same freeze helper, which returns the frozen object. Landing `agents/watcher_agent.py:896`, `agents/watcher_agent.py:1053`, `agents/watcher_agent.py:1103`, `agents/watcher_agent.py:2120`, `agents/watcher_agent.py:2237`, `agents/watcher_agent.py:2269`, `tests/test_step0_trse_repair.py:2088`.

**Recorded limit, Attack 4 A4.** I captured argv for each blank value with dispatch stubbed. Both omitted `--output` while WATCHER checked the repository path. I passed the captured arguments to standalone Step 0 in a separate synthetic working directory. It wrote the relative default there. The normal manifest supplies a nonblank output, and WATCHER's script itself is relative. Landing `agents/watcher_agent.py:412`, `agents/watcher_agent.py:1068`, `agents/watcher_agent.py:2613`, `agents/watcher_agent.py:3085`, `agent_manifests/trse.json:14`, `trse_step0.py:134`, `trse_step0.py:819`, `docs/drafts/step0_repair_v1/ATTACK4_STEP0_REPAIR_20261128.md:152`.

## Q2. Refusal, history and landing

- **R2 Finding 3 resolved.** In a fresh process, a missing pointer, malformed JSON, absent required fields or missing version file gives `blocked_by=dataset_authority_p0_5` and zero dispatches, with or without WATCHER force. A good pointer freezes and skips a matching context. Landing `agents/watcher_agent.py:1059`, `agents/watcher_agent.py:2120`, `tests/test_step0_trse_repair.py:2156`.
- **R2 Finding 4 resolved.** Landing holds the context lock from before the live reads and history precondition through swap or undo. Step 0 holds the same lock across carry and replace. The scheduled R2 interleaving now leaves all 20 entries in the tree. Step 1's history write still uses the separate history lock, and undo leaves a sidecar containing a Step 1 entry in place. Landing `scripts/step0_landing_refresh.py:465`, `scripts/step0_landing_refresh.py:694`, `scripts/step0_landing_refresh.py:382`, `trse_step0.py:904`, `trse_context_io.py:513`, `tests/test_step0_trse_repair.py:2208`, `tests/test_step0_trse_repair.py:2328`.
- **R2 Finding 5 resolved.** A pointer move visible at the pre-swap read exits 1 with the original context byte-identical and all 20 carried entries in evidence. A different dataset published after the swap and visible at the after-check exits 3 with the installed candidate and all 20 entries in the tree. The reads bracket the swap. Landing `scripts/step0_landing_refresh.py:602`, `scripts/step0_landing_refresh.py:628`, `scripts/step0_landing_refresh.py:688`, `tests/test_step0_trse_repair.py:2183`.
- **Recorded recovery limit, Attack 4 A1.** I staged the state left when undo has copied the history and has yet to unlink the tree copy. `--undo-interrupted` exited 1 with a `FileExistsError` traceback. The original context was unchanged and both sidecar copies held all 20 entries. The ordinary interrupted-carry case is covered by L-kill, including a retry that lands all 20 and a refusal to undo an already replaced context. Landing `scripts/step0_landing_refresh.py:200`, `scripts/step0_landing_refresh.py:349`, `scripts/step0_landing_refresh.py:397`, `tests/test_step0_trse_repair.py:2242`, `docs/drafts/step0_repair_v1/ATTACK4_STEP0_REPAIR_20261128.md:142`.

## Q3. Landing decision

I found no LIVE objection. The documented landing order supplies the one-time four-field check before ordinary Step 0 runs. The script compares presence, type and value of all four fields before carry and replacement. The S121 retirement note now accompanies the code. The recorded post-run success evaluator still uses the manifest's default file. This is distinct from the corrected freshness decision and predates R3. Michael owns the landing decision. `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt:5`, `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:3`, base `agents/watcher_agent.py:1151`, landing `agent_manifests/trse.json:21`, `agents/watcher_agent.py:1286`, `scripts/step0_landing_refresh.py:555`, `docs/TRSE_INTEGRATION_PLAN_S121.md:75`, `docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.md:3`.

## Additional finding

**1. THEORETICAL — A late evidence-write error can obscure a completed swap.** On a synthetic fixture I injected `ENOSPC` opening `EVIDENCE.sha256`. The candidate had already replaced the old context, the after-checks succeeded and all 20 history entries were present. The error escaped the script before it wrote a `RESULT` line. On the default evidence path, the next run would interpret the absent line as a hard interruption. The before-hash guard in `--undo-interrupted` protects the installed context in that state. The script can report the evidence I/O problem alongside the observed swap state. This requires an I/O failure at the final evidence write. Landing `scripts/step0_landing_refresh.py:285`, `scripts/step0_landing_refresh.py:334`, `scripts/step0_landing_refresh.py:628`, `scripts/step0_landing_refresh.py:682`.

## Verification

I overlaid all 47 listed files on a temporary checkout of `fcd2aeb`, activated `~/venvs/torch` and ran `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -u tests/test_step0_trse_repair.py`. **44/44 passed**, including hygiene, with `COMPLETION SENTINEL: PASS`. The suite uses synthetic inputs and stubbed WATCHER dispatch. Both Rule A paths retained the control bounds for matching fixtures. I also ran the blank-output, partial-undo and evidence-write probes described above. The landing set hashes matched the intake snapshot. Landing `tests/test_step0_trse_repair.py:8`, `tests/test_step0_trse_repair.py:2390`, `tests/test_step0_trse_repair.py:2440`.

I read Alpha's mutation and copied-live-input reports. My read-only check of the main tree showed 20 inline history entries, an absent history sidecar and a present pointer target. **UNAVAILABLE** in this review are the owner's live refresh and production fleet behavior. The checks measured artifact integrity, freshness and Rule A parity. They supply no hit-rate estimate. Landing `docs/drafts/step0_repair_v1/fix3_mutants_result.txt:1`, `docs/drafts/step0_repair_v1/ATTACK4_STEP0_REPAIR_20261128.md:80`, main `CLAUDE.md:43`.
