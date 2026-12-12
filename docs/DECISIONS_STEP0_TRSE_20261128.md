# Step 0 (TRSE): decisions of 2026-11-28

Team Alpha lead record. Nothing here is code. Nothing is committed except the prior record (commit `f0d99df`).
Times are PST. Base `33f21ea`.

## Prior record

- The full prior-record search is `docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md` (commit `f0d99df`).
  One correction to it, found by Beta and checked by the lead: the Chapter 13 regime trigger needs window decay
  AND survivor churn over their thresholds (`chapter_13_triggers.py`, step 5 of the trigger list), not OR.
  It was also written before Beta's proposal v2.0 arrived, so its "no Beta finding after 2026-07-31" line does not count v2.0.
- Labels: F1 to F6 ALREADY RECORDED (`docs/TRSE_STEP0_AUDIT_v1.md` section 8; `docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md`).
  The two switches NEW. Turning the Rule A cap off CHANGES A RECORDED POLICY when used (S122) and needs the owner.
- Not searched: ser8 archives, the private repository.

## Trail (in order)

| Time | Who | What |
|---|---|---|
| 08:32 | Beta | Proposal v2.0 "TRSE, RANGE-MINER and the continuous learning loop" (packages A to E). Pasted by the owner. |
| 08:33 | Owner | Step 0 must be settled before item 6. Verbatim: "yes-- that is the point i wanted addressed." Record: `logs/e2e_session/OWNER_DIRECTION_step0_before_item6_20261128.txt` |
| 08:40 | Alpha | Prior-record search and as-built route (the record above). |
| 08:55 | Owner | Step 0 gets no hit-rate test of its own. Verbatim: "the learning code does this at a later step so why make step 0 do it also." |
| 08:56 | Alpha | Plan sent to Beta (four points, four questions). |
| 09:52 | Beta | Updated response: all four NEEDS EVIDENCE (the record was not public yet). Agrees with the owner; withdraws its packages C and D. |
| 09:58 | Owner | Committed and pushed the record, `f0d99df`. |
| 10:34 | Beta | Formal design review R1: Q1 NO OBJECTION, Q2 SUGGESTION, Q3 NO OBJECTION, Q4 SUGGESTION. No LIVE objection. |
| 10:42 | Beta | F1: NO OBJECTION to removing the three parameters from the manifest; script unchanged. Record: `logs/e2e_session/BETA_POSITION_step0_F1_20261128.txt` |
| 10:45 | Beta | F1 supplemental dependency review (below). NO OBJECTION, with conditions. Record: `logs/e2e_session/BETA_POSITION_step0_F1_supplement_20261128.txt` |
| 10:42 | Alpha | Design agent started (design only): `docs/drafts/step0_repair_v1/DESIGN_STEP0_REPAIR_20261128.md` when done. |

## Facts measured on VM101 today

1. Step 0 does not run in a default WATCHER run (start step is 1: `agents/watcher_agent.py:3036`, `:3846`).
2. Run under WATCHER it fails: the manifest passes `window_size`, `stride`, `trse_context`; `trse_step0.py:811-816`
   accepts none. Reproduced: exit 2, no file. `skip_on_fail` then lets Step 1 read the old file.
3. The live `trse_context.json` was computed 2026-03-13 (file date 2026-07-31, from Step 1's write-back). It was built
   on the same 18,068 draws Step 1 uses now: old by calendar, not by data. It holds 20 `confirmed_windows`.
4. That context turns Rule A on, so every window search is capped at 32 (literal, `window_optimizer_bayesian.py:671`).
   Owner direction 2026-11-23: "The sieve and /or ml / watcher needs to be able to choose any window."
5. A regime trigger re-runs Steps 1 to 6, not Step 0 (`chapter_13_triggers.py:455`).

## What is decided

1. **Step 0 supplies regime information. The learning loop judges its value.** No separate Step 0 experiment, no Step 0
   hit-rate test, no Step 0 promotion gate. Selfplay tries settings, the walk-forward on reserved back draws is the
   gate, WATCHER applies what passes, the owner has the final say. (Owner 08:55; Beta agrees 09:52 and 10:34.)
2. **The repair, behaviour unchanged, is the first piece of item 6.** It lands after item 3 and the Step 5 guard.
   - F1: remove `window_size`, `stride`, `trse_context` from `agent_manifests/trse.json`. `trse_step0.py` unchanged.
     (Owner-landed file. Beta NO OBJECTION 10:42.)
   - F2: Step 0 freshness separate from Step 1's write-back; decided by input identity (dataset and cut-off), not by
     calendar age. A failed refresh must never let a context from another dataset or cut-off pass as current.
   - F3: `confirmed_windows` survives a refresh. F1 does not land without F3 (the first good refresh would erase the
     20 entries). The entries are successful sieve searches, not validated predictions; the artifact keeps that distinction.
   - Context identity: dataset identity, historical cut-off, time made.
   - The undefined `logger` in the write-back handler (`window_optimizer.py:1237`; TODO lines 70 and 209).
   - `skip_on_fail` stays. Rules B and C stay logged only.
3. **Two switches, built inside item 6**, both defaulting to today's behaviour and independent of each other:
   (a) run Step 0 in front of an approved regime re-run; (b) Rule A cap off. Beta's conditions: explicit names and
   polarity; (b) honoured in both Rule A code paths (`window_optimizer_bayesian.py:665-679`,
   `window_optimizer_integration_final.py:3002-3046`); a refresh must really recompute; neither switch may start a
   run or promote anything by itself. Using (b) needs the owner's ruling on Rule A.
4. **Provenance to record with each search** (Beta, not a performance metric): the Step 0 settings used, the context
   identity and cut-off, the window bounds that actually applied, the search identity.

## Beta's F1 supplemental review (10:45), conditions the build must meet

Beta traced the downstream dependencies at the owner's request and confirmed:
- `trse_step0.py:110-114` and `:638-646` define and use the multi-scale window sizes and strides themselves.
- WATCHER loads and filters manifest parameters per step (`agents/watcher_agent.py:2020-2043`).
- Step 0 keeps its `output` parameter. Step 1 declares `trse_context` itself in `agent_manifests/window_optimizer.json:262`.
- The producer-to-consumer link (Step 0 writes, Step 1 reads) stays intact.

Conditions:
1. Remove `window_size`, `stride`, `trse_context` from **Step 0's manifest only**.
2. Do **not** remove `trse_context` from Step 1's manifest. Do not change the TRSE output artifact.
3. Document the retirement of the two analytical controls (`window_size`, `stride`): they were listed in the S121 integration plan.
4. Before F1 is marked closed, show three things: WATCHER builds a valid Step 0 command; Step 0 writes the existing
   artifact schema; Step 1 reads it successfully.
5. Coordinate with F2 and F3 so existing history is kept.
6. No separate predictive-performance test.

## Still open

- F6 (`recommended_window_size` read but unused). Not closed by switch (b).
- F4 (skip-consistency limit). Recorded, not in this scope.
- Two documents Beta asks to add to the record's authority table: `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`
  (24 Nov amendment) and `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md` sections 2.5 to 2.6.
- The owner's ruling on using switch (b).
- Beta's gates for the repair (its review section 7) become the test list in the design.

## Where Beta's three documents are

They were pasted by the owner, not sent through the relay. Copies are in the claude.ai project "TFM":
`claude/BETA_PROPOSAL_TRSE_RANGE_MINER_v2_0_20261128.md`, `claude/BETA_STEP0_UPDATED_RESPONSE_20261128.md`,
`claude/BETA_STEP0_DESIGN_REVIEW_R1_20261128.md`.
