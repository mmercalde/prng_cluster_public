# DESIGN: guard Step 5's old persistent-worker and vmap path (2026-11-27)

Team Alpha (lead). Design only; no code written. Base `33f21ea`.

## Why

Owner, 23:38 (verbatim, `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt`): "that needs addressed so
that we don't turn it on." Cause: Beta X-NN-CARD-PACK R1 Q3 (`docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md`)
found that the persistent-worker fold paths train on raw `y`, while today's `train_single_trial.py` standardises `y` from
the training fold; the S98 vmap path also evaluates with BatchNorm batch statistics, truncates unequal splits, buckets
epoch caps and reports the final state. Owner, 23:40: the old path is not to be repaired; a new path is built on today's
trainer under Phase 3A, and the old one is retired then, by his decision.

## Status today (ALREADY RECORDED)

- Off by default: `agent_manifests/reinforcement.json:181` `persistent_workers: false` (S97 `4e340de`); `:182`
  `enable_vmap: true` (S99), reachable only inside the workers (`meta_prediction_optimizer_anti_overfit.py:2155-2167`).
- Turned on only by `--persistent-workers` (`:3349-3351`), threaded at `:3491`, used at `:1902` when `model_type ==
  "neural_net"`. Compare mode does not forward it to the NN child (Chapter 6 audit B2). Not in the parameter registry,
  so WATCHER's model cannot propose it.
- Other code naming the workers: `nn_gpu_worker.py`, `apply_s96b_patch.py` (old patch script).
- `agents/watcher_agent.py:1820` `use_persistent_workers` is Step 1's PWC, a different switch; out of scope.

## Design

1. **CLI refusal.** Right after `args = parser.parse_args()` (`:3375`): if `args.persistent_workers` is true, print one
   error line naming the reason and the owner direction file, and exit with code 2 before any input is read or any
   file is written.
2. **Second guard.** At `:1902`, if `_s96b_use_persistent_workers` is true (a caller that sets the attribute without the
   CLI), raise `RuntimeError` with the same reason before any worker is spawned.
3. **Kept, not removed:** `nn_gpu_worker.py`, the dispatch methods, the flags and the manifest keys stay as they are.
   `--no-persistent-workers` still parses. No owner-landed file changes.
4. **Tests** (new `tests/test_step5_old_vmap_guard.py`): `--persistent-workers` exits 2 with the reason and creates no
   file in a scratch cwd; the attribute guard raises; the default command line (no flag) reaches past the guard; a mutant
   for each guard (removed) turns its test red. The full Step 5 default behaviour is covered by the existing suites in
   the fresh-copy proof (`test_flag_model_binding.py`, `test_ch14_diag_land_defaults.py`).
5. **Retire later:** when Phase 3A's new path lands, the owner decides whether the old path is deleted.
