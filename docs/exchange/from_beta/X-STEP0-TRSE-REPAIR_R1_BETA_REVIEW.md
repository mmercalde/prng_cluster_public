# X-STEP0-TRSE-REPAIR R1 — Beta review

## Prior record

- **ALREADY RECORDED** — `AGENTS.md` §1 requires `NEEDS EVIDENCE` on every question when the request lists no searches. `CLAUDE.md` §“Prior record first” specifies search commands and scope.
- **NEW** — I read the request’s prior record, enumerated Step 0 and TRSE records with `rg --files --hidden docs logs/e2e_session`, and searched the ruling, proposal, chapter audit, consolidated TODO and contract documents under `docs/` with `rg -il 'Step 0|trse_context|confirmed_windows|TRSE'`. These were Beta’s checks. The landing code, tests, live state, rigs, hosts, archives and other repositories were outside this review.

Round 1 · 2026-11-28 · Requested base and observed HEAD `5c0e8d21c33448c81a66a73b086f0683e2426193`

`git status --porcelain` at intake

```text
 M docs/exchange/DEFERRED.md
 M docs/exchange/LEDGER.md
?? docs/drafts/step5_vmap_guard_v1/
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R2_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R3_BETA_REVIEW.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
?? docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R1_ALPHA_REVIEW_REQUEST_design.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R2_ALPHA_REVIEW_REQUEST_design_rev2.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R3_ALPHA_REVIEW_REQUEST_code_before_commit.md
```

| Question | Position | Severity |
| --- | --- | --- |
| Q1. F1 and six conditions | NEEDS EVIDENCE | — |
| Q2. Freshness and refusal | NEEDS EVIDENCE | — |
| Q3. History | NEEDS EVIDENCE | — |
| Q4. Landing script | NEEDS EVIDENCE | — |
| Q5. Tests | NEEDS EVIDENCE | — |

The request’s `## Prior record` lists references but omits Alpha’s search commands and scope, which `AGENTS.md` §1 requires before substantive review. `docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md:3-10`.
