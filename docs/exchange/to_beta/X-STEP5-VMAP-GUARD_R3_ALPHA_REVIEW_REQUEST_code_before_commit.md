# X-STEP5-VMAP-GUARD R3 - Alpha review request: CODE review before commit (Step 5 old persistent-worker/vmap guard)

## Prior record

As in R1 and R2 (`docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R1_ALPHA_REVIEW_REQUEST_design.md`, `..._R2_ALPHA_REVIEW_REQUEST_design_rev2.md`) and your R1 and R2 reviews (`docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md`, `..._R2_BETA_REVIEW.md`).
Added since R2, all in the landing set unless named:
- Code built to REV2 plus your R2 Q2 suggestion (a flag check at the private Optuna entry) and your R2 Q3 test points: `docs/drafts/step5_vmap_guard_v1/READY_GUARD_CODE_20261128.md`, `READY_GUARD_TESTS_20261128.md`.
- Attack by an agent that wrote none of the code: `/home/michael/tfm_worktrees/sub/20261128-113915-s5b_guardattack/docs/drafts/step5_vmap_guard_v1/ATTACK_STEP5_GUARD_20261128.md`. Breaks: NONE. Findings T1, T2, B1, A1, A2, N1, N2 (listed under Q3 and Q4).
- Owner direction and rulings: `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt`; owner yes to this round: `logs/e2e_session/OWNER_RULING_guard_beta_code_round_20261128.txt` (11:19, "two yes's").
Labels: the code and tests NEW; your R2 points ALREADY RECORDED (addressed in the code); attack findings NEW except A1 (your R2 Q1, ALREADY RECORDED) and B1 (exists at base).
Not searched: the host, the rigs, ser8 archives, other repositories.

## Request

- Date 2026-11-28. From Team Alpha to Team Beta. **Review class: CODE review before commit.** Round 3, approved by the owner. Nothing is committed.
- **Base commit:** `5c0e8d2`.
- **Landing set (read-only for you):** `/home/michael/tfm_worktrees/_land_step5guard_v1/` (list `FILES.txt`). Code: `meta_prediction_optimizer_anti_overfit.py`, `nn_gpu_worker.py`; tests: `tests/test_step5_old_vmap_guard.py`.
- **Fresh-copy proof:** `/home/michael/tfm_worktrees/_proof/g5v1_A_logs/` (base plus landing; MANIFEST sha_match yes; 18 of 18 suites pass, the guard suite 26 passed) and `g5v1_B_logs/` (base alone, the control; 17 of 17 existing suites pass; the guard test file does not exist at base, so that run exits 4, as expected). Per-suite lines in `CHAIN.txt`.
- Plan: every Beta finding and the attack findings T1, T2, N1 (and N2 as a draft note) are fixed in one pass, then one more fresh-copy proof, then the owner lands. No Beta R4 is planned unless you raise a LIVE objection.

No hit rate is measured or claimed anywhere in this item.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (four)

Q1. **Coverage, on the code.** With the code as built, is the old trainer unreachable from every route in your R1 and R2 lists (WATCHER, compare, direct method call, restarts, standalone worker, direct import, private Optuna entry)? Any route left?

Q2. **Order, on the code.** Does any refusal run after a CUDA or device step, a study or directory creation, or a Step 5 artifact write? Every refusal must exit 1, never 0 or 2.

Q3. **Tests.** Do the tests bind each guard and the unchanged default? The attack found two gaps we plan to close: T1, no gate covers the guard at the private Optuna entry (`meta_prediction_optimizer_anti_overfit.py:1847`); T2, the `run()` entry test uses only the neural-net model. Any other gap?

Q4. **Remaining attack findings.** Plan: N1, the refusal message cites a git-ignored log file, so it will point at a tracked doc instead; N2, a loop_v1 draft registry calls the flag result-neutral, so it gets a note; A2, unused vmap helpers in `nn_gpu_worker.py` (`_functional_adam_step`, `_init_cuda`, the Adam self-test) stay callable by import and are recorded only; B1 (base behaviour), `--persistent-workers true` is an argparse error with exit 2, recorded only, since WATCHER records it as failed and `step_executor.py:119` (exit 2 as success) has no importer found outside its package. Do you object to this plan?
