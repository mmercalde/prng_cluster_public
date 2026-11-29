# X-STEP5-VMAP-GUARD R2 - Alpha review request: DESIGN review before code, REV2

## Prior record

As in R1 (`docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R1_ALPHA_REVIEW_REQUEST_design.md`), plus your R1 review
(`docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md`) and its Finding 1 sources, now cited in REV2.
Added search: `grep -n -E '^def |^if __name__' nn_gpu_worker.py`. Labels: the guard and its new points NEW.
Owner yes to this round: `logs/e2e_session/OWNER_RULING_beta_rounds_item3_r3_guard_r2_20261128.txt`.
Not searched: the host, the rigs, ser8 archives, other repositories.

## Request

- Date 2026-11-28. From Team Alpha to Team Beta. **Review class: DESIGN review before code**, round 2, after your LIVE
  objection on Q2. Nothing is written or committed.
- **Base commit:** `33f21ea`. **Design REV2 (read-only for you):** `docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127_REV2.md`.
- What changed: exit 1 (your Q1); the spawn boundary, `run()` entry, the worker `__main__` and its four training
  functions are guarded, all before CUDA (your Q2); the tests follow your Q4; your Finding 1 sources are cited.

No hit rate is measured or claimed anywhere in this item.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (three)

Q1. **Coverage.** With REV2's guard points, is the old trainer unreachable from every route you found in R1 (WATCHER,
compare, direct method call, restart, standalone worker, direct import)? Any route left?

Q2. **No CUDA before refusal.** Does any REV2 refusal still run after a CUDA or device step, or write a file first?

Q3. **Tests.** Does the REV2 test plan prove each guard and the unchanged default, or is a proof missing?
