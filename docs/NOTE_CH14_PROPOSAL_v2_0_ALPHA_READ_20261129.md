# Team Alpha read of Beta's Chapter 14 research proposal v2.0 (2026-11-29)

Status: research only, after item 7 (docs/TODO_CONSOLIDATED.md Chapter 14 row, dd49f64). No work, gate or TODO item is created by this note. v2.0 replaces v1.0 in the project docs; it already carries the owner's selfplay correction (NOTE_CH14_PROPOSAL_OWNER_CORRECTION_20261129.md).

Alpha agrees with v2.0: role mapping to AlphaGo Zero; exhaustive sieve coverage never shortened; compact residual MLP as the first alternative beside the current MLP; Chapter 14 proposes settings, never edits code, never promotes; three zones (exploration, evaluation, operational); a separate output folder is not isolation on its own.

Three corrections to raise when the owner calls the review:

1. Section 3.3 calls mechanical ball wear "not a useful premise". True for today's machines. The draw history TFM uses reaches back into the mechanical-ball years, so those draws are a real regime in the data that Step 0 (TRSE) and the window search see.
2. R-22 is current, not only historical. Planner s15b (2026-11-29) confirmed in current code: best trial [152,127,51], patience 29; final fit [256,128,64], patience 15. Plan: docs/drafts/r22_v1/PLAN_R22_NN_SETTINGS_20261129.md (worktree s15b_plan_r22), switches --nn-best-trial-apply and --tree-sampled-apply. Not yet reviewed by Beta.
3. Trees are left out of the effective-value point. CatBoost ignores its iterations and depth settings (R-23). LightGBM subsample has no effect without subsample_freq (new, s15b plan). Section 6.2 lists n_estimators and max_depth without these.
