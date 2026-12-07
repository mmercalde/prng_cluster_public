# X-ITEM7-LANE1 R2 - Alpha reply: the prior record for the R1 request (v3)

Date 2026-12-06. Team Alpha (lead). Beta's R1 review (`docs/exchange/from_beta/X-ITEM7-LANE1_R1_BETA_REVIEW.md`) gave NEEDS EVIDENCE on all five questions because the request had no `## Prior record` section. This reply supplies it. The request, the tree, the base commit `1637ebe`, the file list (`docs/drafts/item7_v1/fixt_s109t/landing_sha256.txt`, 158 paths) and the five questions are unchanged. Please answer the five questions of `docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v3.md`.

Owner's yes for this relay (2026-12-06 07:20, chat): "Beta for review before it lands- but keep it short and focused".

## Prior record

**Searches run** (in this tree, `/home/michael/tfm_worktrees/s109t`, 2026-12-06 09:07):
- `grep -rlI <term>` over `docs/TODO_CONSOLIDATED.md docs/LEADS.md docs/CHAPTER_* docs/TB_RULING_* docs/PROPOSAL_* docs/exchange`, leaving out this thread's own request. The terms were `governed_config`, `DICT_FREE_KEYS`, `CONFIG_NOT_COMMITTED`, `STATE_FOLDER_NOT_CONFIGURED`, `gate_journal_view`, `reconcile_open_tries` and `seed shop`. Every term gave **0 files**: the root fix and its refusal codes are new in this build.
- `walk-forward gate` gave `docs/TODO_CONSOLIDATED.md` (item 7 row, Section 0 notes `:9`, `:19`, `:52`, `:58`, `:65`), `docs/exchange/to_beta/X-ITEM7-PLAN_R2_ALPHA_REVIEW_REQUEST_plan.md` and `docs/exchange/to_beta/X-LOOP-OVERVIEW_R1_ALPHA_REVIEW_REQ…`.
- `ls docs/exchange/from_beta | grep ITEM7` gave `X-ITEM7-PLAN_R1_BETA_REVIEW.md`, `X-ITEM7-PLAN_R2_BETA_REVIEW.md` and this thread's R1. **No earlier Lane 1 code round exists.**

**Documents that decide or record the subject:**

| Record | What it says | Label |
|---|---|---|
| `docs/TODO_CONSOLIDATED.md`, item 7 row and Section 0 | Item 7 = walk-forward gate; Lane 1 built, not landed; owner order: runs 1-3 of Steps 0-6, rig code sync, selfplay, then the item 7 gate | ALREADY RECORDED |
| `docs/exchange/from_beta/X-ITEM7-PLAN_R1_BETA_REVIEW.md`, `_R2_BETA_REVIEW.md` | Beta's plan reviews (R2: Q1, Q2, Q3, Q5, Q6, Q8 OBJECTION LIVE; Q4 NO OBJECTION; Q9, Q10 NEEDS EVIDENCE). The build follows the owner's answers to them. | ALREADY RECORDED |
| `/home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_item7_19q_20261205.txt` | The owner's 19 rulings (P1 shape (a); R7 first calibration counts, reruns with a new seed do not; R12 builder stops at the origin; F1-F7) | ALREADY RECORDED (owner) |
| `…/OWNER_RULING_item7_3q_20261205.txt`, `…/OWNER_RULING_item7_s105a_3q_20261205.txt` | Pass test block_signflip; exact cross-check; skip counter hidden in the masked shape; backup keeps declaration.json and arms_file.json only | ALREADY RECORDED (owner) |
| `…/OWNER_RULING_A42d_20261206.txt` | A4-2d option (a): one seed per state folder, plus one state folder per committed config | ALREADY RECORDED (owner) |
| READY reports in `docs/drafts/item7_v1/`: FIX, FIX2, OWNER_ANSWERS (s104a), FINAL3 (s105a), CROSSCHECK (s106a), FIXPASS (s109e), FIXPASS2 (s109n), FIXPASS3 (s109p), A42D (s109r), A6FIX (s109t) | Build and fix record, each with file:line and before/after counts | ALREADY RECORDED |
| Attack reports: `ATTACK3_…` (s106x, in its own folder), `ATTACK4_ITEM7_FIXPASS_20261205.md` (s109y), `ATTACK5_ITEM7_FIXPASS2_20261206.md` (s109z), `ATTACK6_ITEM7_FIXPASS3_20261206.md` (s109s); test files in `tests/attack{2,3,4,5,6}_item7/` | Each finding has a failing test; all are fixed except attack4 `test_A4_2d` (question 5) and its control `test_C4_3a` | ALREADY RECORDED |

**Labels for what this request raises:** the code review of the built gate is NEW, since no Lane 1 code round exists. Each question checks a fix that is already recorded above. CHANGES A RULING: none.

**Not searched:** hosts other than VM101, the private backup repository, SER8 archives, and agent folders other than those named above.
