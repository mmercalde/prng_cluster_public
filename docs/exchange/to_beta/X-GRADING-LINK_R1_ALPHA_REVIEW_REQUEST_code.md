# X-GRADING-LINK R1 - pre-commit code review: grading link + W2 (verifier path of a counted grade)

Requested per Beta X-LANDING-STALL R2 Q1 (WP-2 Stage B: Beta review before commit; docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:65-85). Owner order: item 4 lands first, then this (logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:2). Owner told Alpha 2026-11-29 03:30 to work this out with Beta as lead. Landing set: ~/tfm_worktrees/_land_grading_v1 (FILES.txt). Base for the proof: 435a46b + the item 4 landing set. Not binding.

## Prior record

### Searches run
- S1 `grep -rlniE 'pool_grades|sealed_pools|grading link' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` (main tree) -> no hits
- S2 `ls logs/e2e_session/ | grep -i grading` -> OWNER_RULING_grading_link_20261128.txt
- S3 read: the plan, both attack reports, the four READY reports listed below, docs/DATASET_PUBLICATION_SCHEMA_v1.md section 4

### Documents that decide or record the subject
- logs/e2e_session/OWNER_RULING_grading_link_20261128.txt: W2 built here; if one draw has two sealed pools, the earliest counts, later ones SUPERSEDED.
- Plan: ~/tfm_worktrees/sub/20261128-163255-s10b_grading/docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md
- Beta X-LOOP-OVERVIEW R1 Q3 (docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:58-64): grading needs W2; keep abstain, pending, missing, stale distinct from misses.
- Beta X-E2E-GRADE R1 (docs/exchange/from_beta/X-E2E-GRADE_R1_BETA_REVIEW.md:43-59); Beta X-LANDING-STALL R2 Q4: Run H back draws are replayed with the pinned historical grader; the live link is exercised with isolated publication versions, seal before release.
- Attacks: ~/tfm_worktrees/sub/*s11d_gradeattack/docs/drafts/grading_v1/ATTACK_GRADING_20261128.md (B1-B3), ~/tfm_worktrees/sub/*s11f_gradeattack2/docs/drafts/grading_v1/ATTACK2_GRADING_20261128.md (B4, B5).
- Reports in the landing set, docs/drafts/grading_v1/: READY_GRADING_CODE, READY_GRADING_TESTS, READY_GRADING_SYNC, READY_GRADING_FIX1, READY_GRADING_FIX2, READY_GRADING_FIX3.

### Labels
| Item | Label |
|---|---|
| grading link + W2 code and tests | NEW (this review) |
| B1-B5 | ALREADY RECORDED, fixed (FIX1, FIX2) |
| Step 1 screen break (unbound _get_survivor_skip) found by proof run 1 | ALREADY RECORDED, fixed (FIX3); no separate attack on the one-line guard, the full suites and the proof are its check |
| R1 crash between grade write and diagnostics save loses one miss-counter move; R2; R3; N1; n3-n6 | ALREADY RECORDED, not fixed |
| Anything that changes a ruling | None |

### Not searched
The Proxmox host, ser8 archives, private branches, project files outside the repository, the rigs.

## What to review
- pool_contract.py (seal, publication records, grade states, earliest rule, torn-line handling)
- chapter_13_diagnostics.py (--pool-source sealed, --dry-run writes nothing), chapter_13_orchestrator.py
- prediction_generator.py (sealed pool append, --survivor-source scored, the fix-3 guard at :617-618)
Evidence: test_grading_link 46/46 gates, 55/55 mutants; code gates 13/13; full step1_screen 16/16 (FIX3). Fresh-copy proof running now: A = 435a46b + item 4 + grading, B = 435a46b + item 4 (logs ~/tfm_worktrees/_proof/gr2_{A,B}_logs).

## Questions
Q1. Can any path count a draw as a hit or a miss when it should not (abstain, pending, missing, stale, superseded, wrong target, sealed after the draw was known, built on a dataset that already held the target), or grade one draw twice?
Q2. With every switch off, are today's Step 6 and Chapter 13 outputs unchanged?
Q3. Is R1 (miss counter) acceptable to land as recorded, or must it be fixed first?
Q4. Anything that blocks committing this once its proof is green and item 4 is on main?

## File hashes (sha256, landing set)
3edbfcd5e6c912ac43532cd3aba0efb59aad5d0f8fdd38498fcd42198ec79fb7  chapter_13_diagnostics.py
369af5830d1a7ff7e19e6bc1afaf486917d27c9190d87ac1877cd00d9a3ae3cd  chapter_13_orchestrator.py
5e9cfa64fdccd1e35b397979bcd8b485251259f42d317938615004996a76b01f  prediction_generator.py
c9eb0bc3840b124aa812225a4c029283903e1cdf6e151447815c9c3606419174  pool_contract.py
24a4c74775166e43b8ecd3a2befe458a2a5154569ee19a5cd2cc891592dd70fd  tests/test_grading_code_gates.py
8a7143eeff29f37aa704968e9ec6298d3fc84dfa49e396500980c75801e2f1a0  tests/test_grading_link.py
