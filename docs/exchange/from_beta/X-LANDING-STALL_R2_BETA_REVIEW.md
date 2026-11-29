# X-LANDING-STALL R2 · Team Beta review

## Prior record

- Searched with `rg -n -i 'chapter1_p0|DATASET_AUTHORITY_P0_5|sealed.pool|run H|grading link|fresh.copy'` across the catalog, rulings, proposals, chapter audits, TODO, backlog, leads, exchange and local owner records. Read both READY reports, both landing file lists, the proof scripts and logs, and the relevant source. Below, `proof/`, `grading/` and `item4/` refer to `_proof/`, `_land_grading_v1/` and `_land_item4_v1/` under `~/tfm_worktrees/`.
- **ALREADY RECORDED** · The item 4 → grading order, W2 scope and first-seal rule, WP-2 pre-commit review, the Run H counted grade and holdout rules, the prior Chapter 1 partial pass, and the Step 1 caller break already fixed in grading fix 3. See Finding 1, `OWNER_RULING_architecture_reference_20261128.txt:2` and `OWNER_RULING_grading_link_20261128.txt:1` under `logs/e2e_session/`, `docs/TODO_CONSOLIDATED.md:45,99`, and `grading/docs/drafts/grading_v1/READY_GRADING_FIX3_20261128.md:48–70`.
- **NEW** · The proof-base mismatch against the ordered landing, the current Chapter 1 failure details, and the proposed earlier test gate. **CHANGES A RULING** · Reversing the two landings requires Michael's decision.
- Outside scope were the rigs, Proxmox, ser8 archives, private branches and other external project records.

2026-11-29 · Landing advice · Main read at `435a46be6ba7f186185849a81a5e3d60eafe5b8f`.

`git status --porcelain` at read time

```text
 M docs/exchange/LEDGER.md
?? docs/exchange/from_beta/X-LANDING-STALL_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-LANDING-STALL_R1_ALPHA_REVIEW_REQUEST_help.md
?? docs/exchange/to_beta/X-LANDING-STALL_R2_ALPHA_REVIEW_REQUEST_help.md
?? docs/exchange/to_beta/X-LOOP-OVERVIEW_R1_ALPHA_REVIEW_REQUEST_reference_doc.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 | OBJECTION | LIVE — The proposed sequence would reverse Michael's recorded landing order and put the counted-grade verifier on main before its required review. |
| Q2 | SUGGESTION | — |
| Q3 | SUGGESTION | — |
| Q4 | OBJECTION | LIVE — Chapter 13's live seal check refuses a pool made now for a target already published in the Run H grade block. |

## Findings

1. **Governing records omitted · ALREADY RECORDED.** WP-2 Stage B explicitly requires Beta review before commit. The November 23 owner ruling fixes the original Run H grade split, and the result records that the 904 primary draws have already been graded. The November 24 amendment governs the walk-forward promotion gate. `docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:65–85`, `logs/e2e_session/OWNER_RULING_e2e_Q1_20261123.txt:1–2`, `docs/drafts/e2e_v1/RESULT_E2E_GRADE_RUNH_20261123.md:84–101`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`.

## Answers

**Q1. Freeze grading fix 3 now and start its pre-commit review alongside proof.** Confirm the independent attack covers the final change, then give Beta the exact diff and file hashes for the verifier. Under the recorded order, prove item 4 on `435a46b` and grading on that item 4 landing, then give Michael each exact set to commit. Today's item 4 proof compares grading plus item 4 against grading alone, and the landing scripts assume grading first. If Michael chooses that order, record his decision and use those proof bases. For item 4, scope any pre-commit review to changes used in the counted-run launch path. `AGENTS.md:71–84`, `CLAUDE.md:330–335`, `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:2`, `proof/i4_proof_run.sh:6–12`, `proof/gr_land.sh:4–10`, `proof/i4_land.sh:4–10`.

**Q2. Fix the fixture now in parallel and rerun this suite on the applicable A/B trees.** The matching failures establish a baseline coverage gap. The CLI hits the missing pointer, while the metadata checks hit a missing data file directly. This masks dispatch and metadata assertions and their mutants. Neither landing includes the optimizer or this suite, so the logs show no landing-specific regression in these checks. Use a test-owned temp directory with a synthetic immutable version, alias and pointer, and keep the metadata test's split writes there. Require the intended assertions and mutants to execute before calling the full proof green. If Michael accepts a landing with this gap, record the suite as failed for both arms. `tests/test_chapter1_p0_corrections.py:129–133,418–445`, `window_optimizer.py:1261–1264,2103–2115`, `tests/test_step0_trse_repair.py:1304–1317`, `proof/gr1_B_logs/B_chapter1_p0.log:68–144`, both landing sets' `FILES.txt`.

**Q3. Run the full impacted suites before each fix handoff.** Choose suites by changed behavior and callers, including CLI and indirect calls. A direct-import list can miss both. Here the full Step 1 suite exercised the unbound call that the filtered gate missed. Use a shared temp-directory publication helper where a suite needs one, and keep the broad A/B list in the lead's fresh-copy proof. `CLAUDE.md:332–335`, `utils/step1_screen.py:295–299`, `scripts/diagnostics/e2e_step5_ranker.py:177–182`, `grading/docs/drafts/grading_v1/READY_GRADING_FIX3_20261128.md:24–29,63–70`.

**Q4. Run the first back-draw test as a historical replay.** Pin the Run H scored rows and their label cutoff, train in fresh Step 5 study and model paths, and verify Step 6 loads the selected model before matching the declared outcomes. Use the pinned historical grader for Run H. To exercise the new live link, use two isolated publication versions and seal the next pool before releasing its outcome. Chapter 13 uses live-mode grading, and Step 6 stamps seals at creation time. The original Run H block can check replay behavior. A new counted comparison needs a separately declared untouched period, with one membership hit per draw and baseline `Σ(k/1000)` at actual distinct `k`. `docs/exchange/from_beta/X-E2E-GRADE_R1_BETA_REVIEW.md:43–59`, `grading/prediction_generator.py:1176–1196`, `grading/pool_contract.py:242–257,644–666,716–717,879–883`, `grading/chapter_13_diagnostics.py:204–216`.

**Evidence.** Ran local searches and Git checks and read source and Alpha's logs. At 03:14 PST all four current chains recorded the Chapter 1 failure and the full Step 1 pass. Grading B's candidate-only suites returned rc 2 with their test files absent, so their baseline results are **UNAVAILABLE**. The candidate proof chains were still in progress. Completed proofs and independent runtime verification are **UNAVAILABLE** for this review.
