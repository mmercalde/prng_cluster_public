# READY · LL-7: signed attribution, the Beta Q3 tier fix and Finding 2(a) (2026-11-26)

> **R2 fix pass, 2026-11-26 (after Beta X-LL7-LL8 R1).** Beta had no objection to LL-7 (Q1, Q2). The LL-7 **code** files
> are unchanged: `per_survivor_attribution.py` `925cd3e4…` and `chapter_13_orchestrator.py` `a2ff232c…`, byte-identical to
> R1. One change is in the LL-7 **test** file, for Beta Q6. `tests/test_ll7_signed_attribution.py:510-511`: the Step 6
> comparator now requires both baseline runs to succeed (rc 0 and a result) before their differences define the volatile
> fields, and records `both_base_runs_ok` per family. The suite is 566 lines, sha256 `104e5b2a…`
> (`MANIFEST_LL7_20261126.txt`). **R2 run:** 16/16 gates, 10/10 mutants, once, in the fix worktree
> `~/.local/state/api-agents/worktrees/20261126-153649-fix-ll8-beta-r1` at main `95fa8fa`
> (`data/ll78_fix/runs/ll7_1.log` `5f6ec6ce…`). The R1 figures below (20 of 20) are for the R1 test file. Closing note draft:
> `docs/drafts/loop_v1/X-LL7-LL8_R2_ALPHA_CLOSING_NOTE_DRAFT.md`.

Worktree `~/.local/state/api-agents/worktrees/20261126-104153-build-ll7-ll8-087bc36`, detached at main `087bc36`
(full `087bc366fb199dbbe26c1fe918a911158618d358`). **Prepared, not landed.** Nothing was committed or pushed, and no
pipeline was launched. CPU only: no GPU, no rig, no ssh. Plan: `~/tfm_worktrees/_staging/ll78/PLAN_LAND_LL7_LL8_20261126.md`
§3. Owner decisions D1-D3 are decided (`logs/e2e_session/OWNER_RULING_ll78_plan_20261126.txt:2-4`). This unit lands
separately from LL-8. LL-8 needs LL-7.

**Defaults and pool output are unchanged.** The new code runs only under `--c13-model-loader canonical`. The default
is `legacy`, at `chapter_13_orchestrator.py:132` and the CLI. Step 6 imports neither changed file. A gate runs the Step 6
CLI on the 087bc36 copies and on this tree, and the output is the same (§Tests).

## Prior record

**Searches run** (this worktree at `087bc36`, 2026-11-26), following `CLAUDE.md` "Prior record first" and `AGENTS.md:56-67`:
```
S = docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md'
    docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ CLAUDE.md AGENTS.md 'docs/TFM_SYSTEM_MAP*'
git grep -lE 'LL-7|LL-8|attribution_cycle|signed attribution|per_survivor_attribution_signed|G-Q4|scaler_source|Finding 2\(a\)|compare_pool_tiers' -- $S
git grep -nE <same> -- <each hit>            (11 files; hits read in context)
git diff --stat 933a4a0 087bc36 [-- every file LL-7 touches or calls]   (rebase check)
git diff HEAD ch14-learn -- per_survivor_attribution.py                (branch source)
sed -n 46-66p docs/exchange/from_beta/X-LL6-BUNDLE_R1_BETA_REVIEW.md; scripts/owner_land.py:86-87; scripts/gate12_parity_gate.py:174-200
```
`TB_RULING_REQUEST_*` is covered by the `TB_RULING_*` glob. `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md` and
`docs/BACKLOG.md` had no hit.

**Documents that already decide, order or record the subject:**
- The plan this note follows: `PLAN_LAND_LL7_LL8_20261126.md` §1-§3, §7-§8. It cites the order LL-6 → LL-7 → LL-8
  (`logs/e2e_session/TASK_LOOP_ADDENDUM_3.txt:14`; not re-read here).
- Owner decisions D1 (Q3 fix folded into LL-7), D2 (Finding 2(b) deferred to B15 / LL-9; `canonical` stays off real
  artifacts) and D3 (`OWNER_RULING_ll78_plan_20261126.txt:2-4`).
- Beta `X-LL6-BUNDLE_R1_BETA_REVIEW.md`: Q3 `:48-50`, Q5 handoff mutant `:60`, Finding 2 `:65`. Alpha recorded Q3 as
  an LL-7/LL-8 follow-up in `docs/exchange/to_beta/X-LL6-BUNDLE_R2_ALPHA_CLOSING_NOTE.md:49`, `:123-125`.
- Tier comparison averages survivor identity away: `docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md:101`.
  `compare_pool_tiers` blindness is also in `docs/CHAPTER_14_AUDIT.md:141`. LL-7 adds signed attribution beside it and
  does not change it at default.
- `docs/LEADS.md` L-10 (`:843-902`) was found with branch LL-7/LL-8 code. Its status is unchanged by this note (see LL-8 READY).

**Labels:**

| Item | Label |
|---|---|
| Signed attribution by name (branch `5353a658`, +253 lines) | ALREADY RECORDED (plan §3; order `TASK_LOOP_ADDENDUM_3.txt:14`) |
| Q3: tiers use the bundle input under `canonical` | ALREADY RECORDED (Beta `:48-50`); decided D1 |
| Finding 2(a): a positional list is refused under `canonical` | ALREADY RECORDED (Beta `:65`; plan §3.2) |
| Finding 2(b) and the diagnostics part (`chapter_13_diagnostics.py:599-667`, `:862-879`) | ALREADY RECORDED; deferred by D2; **not in this unit** |
| `compare_pool_tiers(..., model_input=None)` instead of the plan's `bundle=None` | NEW (an implementation detail; reason below) |
| Rebase from `933a4a0` to `087bc36` | NEW (fact, below) |

**Not searched:** the host and Proxmox, ser8 archives, the private repository, the rigs, `ch14-learn`'s untracked
`data/`, and project files outside the repository other than the plan and the owner-ruling log.

## Rebase: anchors re-checked on 087bc36

`git diff --stat 933a4a0 087bc36 -- per_survivor_attribution.py chapter_13_orchestrator.py chapter_13_diagnostics.py models/
scripts/diagnostics/e2e_miss_report.py scripts/diagnostics/e2e_vote_npz.py scripts/diagnostics/e2e_vote_harness.py
tests/test_ll6_inference_bundle.py scripts/owner_land.py prediction_generator.py` is empty. Main's 27 changed files since
`933a4a0` (Gemini relay, exchange records, the benching package) do not touch LL-7 code. **No anchor moved.** The LL-6
mutant anchors in `chapter_13_orchestrator.py` still have the counts that `tests/test_ll6_inference_bundle.py` needs. LL-6
ran 14/14 gates and 13/13 mutants on this tree. The baseline pin is `087bc366fb19…` (full sha), not `933a4a0` as in plan §1.

## What changed (file:line in this tree)

| File | Lines | Change |
|---|---|---|
| `per_survivor_attribution.py` | `:319-571` (+253) | Branch `ch14-learn` block verbatim: `SIGNED_VERSION` `:337`, `_names_sha` `:344`, `AttributionInputError`, `_check_names`, `_nn_signed`, `per_survivor_attribution_signed` `:409`, `attribute_row` `:472`, `per_survivor_attribution_signed_matrix` `:486`. `diff ch14-learn:per_survivor_attribution.py` against this tree shows only the Q3 lines below |
| `per_survivor_attribution.py` | `:583`, `:602-606`, `:646-649` | Q3: `compare_pool_tiers(..., model_input=None)`. When it is None, `features_arr = np.array(s["features"], dtype=np.float32)` as today. Otherwise `model_input(s["features"])` |
| `chapter_13_orchestrator.py` | `:89-99` | Finding 2(a): `_c13_model_input` raises `ValueError` for any non-dict input, even one at the sidecar's width (it used to accept a width-matched list, old `:94-97`). Only the canonical path calls it |
| `chapter_13_orchestrator.py` | `:847-848` | The root cause passes `bundle=bundle` to `_run_regime_shift_analysis` |
| `chapter_13_orchestrator.py` | `:868`, `:874-882` | `_run_regime_shift_analysis(..., bundle=None)`. With a bundle it passes `model_input=lambda f: _c13_model_input(bundle, f)`. With no bundle the `compare_pool_tiers` call has the same arguments as today |
| `tests/test_ll7_signed_attribution.py` | new, 566 lines (R2; R1 565) | The suite |

**Why `model_input` and not the plan's `bundle=None`:** `per_survivor_attribution.py` cannot import the orchestrator
(the orchestrator imports it, `chapter_13_orchestrator.py:57`). Passing the orchestrator's own `_c13_model_input` keeps
**one** input rule for the tiers and the root-cause attributions, instead of a second copy that could drift. The
`handoff_dropped` and `tier_unscaled` mutants test exactly this.

## What is unchanged
- Step 1-6, the vote harness, the grader, WATCHER and every setting file. Step 6 imports neither changed file. Gate
  `LL7.step6_does_not_import_changed_files` checks the import, and `LL7.step6_cli_pool_output_identical_to_base` compares the
  Step 6 CLI output with 087bc36 for NN and XGBoost. The only keys that differ are the two time stamps, which also differ
  between two base runs.
- The four absolute attribution functions (`old_absolute_output_unchanged_vs_base`, 4 families × 5 rows, identical dicts).
- Legacy Chapter 13: root-cause result, tier file and a direct `compare_pool_tiers` call are identical to 087bc36, apart
  from time stamps (NN and LightGBM, forced regime shift).
- The constructor and CLI default stay `legacy`.

## Hit rate: prediction and the measurement that settles it
- **At defaults: no change in pools or hits.** The code is only reached under `canonical`, which is observe-only root cause.
  Measurement: the Step 6 CLI identity gate (done, on synthetic fixtures), and on landing the post-landing checks (plan §7).
- **Under `canonical`:** tiers and root cause now explain the ranking Step 6 made (scaled NN input, by name). Before the fix,
  a name-keyed tier call failed (no tier file, Beta Q3), and an NN tier on unscaled vectors differed by up to `3.8e-1` from
  the scaled tier on the fixture (gate detail). This changes **which features a report points to**. It does not change pools.
  Whether a variant a report points to raises hits over `k/1000` is settled only by a graded LL-3 variant comparison on the
  walk-forward (LL-4). Per D2, `canonical` is not used on real artifacts until LL-9.

## Tests

Run as: `PYTHONDONTWRITEBYTECODE=1 python3 -u -B tests/test_ll7_signed_attribution.py --out <run>/out --boundary <run>`
(`data/ll78_build/run_repeat.sh`). The baseline is `git show 087bc366fb19…:<file>`, never HEAD. Fixtures come from
`test_ll6_inference_bundle.build_fixtures`, imported. That file is not edited.

- **16/16 gates, 10/10 source mutants killed. 20 of 20 consecutive runs green**
  (`data/ll78_build/runs/ll7_x20.results`, sha256 `1fccf65a…`; 127-364 s, RSS 572-575 MB, largest child ≤603 MB).
  The code sha256 was checked before and after the chain (`code unchanged rc=0`).
- **Gates:** baseline precondition; tree completeness recomputed from S (≤1e-4; measured ≤2.4e-7) with the prediction
  equal to an independent forward; row completeness recomputed from the returned signed map; NN integrated-gradients
  residual falls with steps (8: 2.9e-4, 64: 2.8e-5, 512: 4.3e-6); batch equals row (1e-6, measured 3.2e-9) and shares sum
  to 1; absolute output unchanged against base; five name/count refusals and a control; by-name invariance to key order
  (12/12 rows reordered); **Q3** through `post_draw_root_cause_analysis` on canonical NN and LightGBM with a forced regime
  shift: the tier file equals the tiers on bundle inputs; **Q3 legacy identity**; **Finding 2(a)**: sidecar-order,
  reordered and ndarray lists are all refused, the base accepts the reordered list (non-vacuity), the root cause on
  positional rows returns None while name-keyed rows run; default still legacy; Step 6 import and CLI identity; no write
  outside the run dir, with a sibling-write negative control.
- **Mutants:** `drop_sign`, `positional_zip`, `name_check_skipped`, `batch_ig_target_units_dropped`,
  `absolute_output_changed`, `legacy_tier_changed`, `tier_raw_features`, `tier_unscaled`, `handoff_dropped` (Beta Q5
  pattern), `positional_accepted_at_width`. A first draft mutant (`batch_ig_scaled`, ×1.001) **survived**: a 0.1% error in
  target units falls under the 1e-6 absolute tolerance. It was replaced by the units-dropped mutant. **Limit:** batch-vs-row
  agreement is checked only in absolute target units.
- Plan §3.3 named three more mutants for LL-7 (`nested_bands`, `global_counted_as_seed_evidence`, `abstention_ignored`).
  They test LL-8 code and live in the LL-8 suite.
- **One aborted repeat (stated):** the first 20× attempt was stopped after run 1. Its no-write gate went red because I
  created `scripts/diagnostics/attribution_cycle.py` during the run (`data/ll78_build/runs/aborted/`). The gate caught a real
  write, and the 20× was rerun after all files existed.
- **Regression suites on this tree, one at a time** (`data/ll78_build/regress2/results.txt` `f6d771cf…`,
  `regress3/results.txt` `675d8c62…`):
  - LL-6: 14/14 gates and 13/13 mutants.
  - ch14 wave1: 37 passed. wave2: 37 passed.
  - `test_benching_switch.py`: 30 passed. `test_why_report_flags.py`: 32 passed.
  - `switch_check.py`: rc 0. `test_ll_feature_settings.py`: rc 0. `test_registry_repair.py` and `test_registry_ll_register.py`: rc 0.
  - **Not green:** `test_ch14_diag_land_defaults.py`, 83/87. Four gates are red: `LAND.lightgbm.{base,new_default,new_legacy}_child_call_count`
    ("1 child call(s), expected 0") and `nonvacuity_full_changes_child_argv`. The same four are red on a clean `git archive 087bc36`
    export (`regress3/land_clean087.log` `27bce6cd…`, 59/66) and on the suite's own base-rev run. So they are **not caused by
    LL-7**. The export has three more reds of its own: NN child exit 1, worker runs, and the negative control has no sibling.
    An archive lacks the tree's untracked files, so the export is good for comparing these four gates only.
    The cause is not investigated [UNVERIFIED].
  - My first chain had three harness errors: pytest `--basetemp` parents were not created, and logs were written outside
    the suites' boundaries. The reruns above fixed the harness, not the code.

## Not handled
- Finding 2(b): record ↔ checkpoint/schema binding, the diagnostics fingerprint and `SCHEMA_MISMATCH`. Deferred to
  B15 / LL-9 by D2, with plan §4's four requirements.
- Three name-hash conventions still exist (plan §4 item 2). LL-7 adds the comma-join one (`:344`). LL-9 declares one.
- The NN integrated-gradients residual is reported, not bounded (completeness is exact only for trees).
- Registration of `--c13-model-loader` (not in this unit; registration order ruling).
