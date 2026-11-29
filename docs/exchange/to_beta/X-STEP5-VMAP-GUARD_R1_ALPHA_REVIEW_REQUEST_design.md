# X-STEP5-VMAP-GUARD R1 - Alpha review request: DESIGN review before code (refuse Step 5's old persistent-worker and vmap path)

## Prior record

Searches run (main `33f21ea`): `grep -n -E 'persistent.workers|_use_persistent|enable_vmap|--persistent-workers|--enable-vmap'`
over `meta_prediction_optimizer_anti_overfit.py` and `agents/watcher_agent.py`; `grep -rln '_spawn_persistent_workers|nn_gpu_worker'
--include=*.py` (non-test: `nn_gpu_worker.py`, `apply_s96b_patch.py`, `meta_prediction_optimizer_anti_overfit.py`); manifest and
parameter registry for `persistent_workers` and `enable_vmap`. Your X-NN-CARD-PACK R1 review (Q3, Finding 1) is the source of the
facts in the design's status section.
Governing: owner direction `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt`; your X-NN-CARD-PACK R1 Q3;
`docs/SESSION_CHANGELOG_20260219_S97.md:25-53`; `docs/CHAPTER_6_AUDIT.md:179-190` (B2); `docs/DESIGN_INVARIANT_GPU_ISOLATION.md`.
Labels: the mismatch ALREADY RECORDED (your R1 Q3); the guard NEW.
Not searched: the host, the rigs, ser8 archives, other repositories.

## Request

- Date 2026-11-27. From Team Alpha to Team Beta. **Review class: DESIGN review before code** (Step 5; the owner's rule is a
  design round first for Step 5 or WATCHER work). Nothing is written or committed.
- **Base commit:** `33f21ea`. **Design (read-only for you):** `docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127.md`.
- Owner's words: the old path must not be turned on; it is not to be repaired; a new path is built on today's trainer under
  Phase 3A and the old one is retired then, by his decision.

No hit rate is measured or claimed anywhere in this item.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (four)

Q1. **Refuse, not fall back.** The design exits with code 2 (CLI) or raises (attribute) when the old path is asked for, rather than
ignoring the flag and training serially. Lead position: refusal, because a silent fallback hides the request. Your view?

Q2. **Coverage.** Are the two guard points (after `parse_args` at `:3375`; before spawning at `:1902`) enough to make the old path
unreachable from every caller today, including WATCHER, compare mode, `apply_s96b_patch.py` and any direct import?

Q3. **Default unchanged.** With no flag, is there any way the guard changes today's Step 5 behaviour or output?

Q4. **Tests.** Is the planned test file with one mutant per guard, plus the existing Step 5 suites in the fresh-copy proof, enough?
