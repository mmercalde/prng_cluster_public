# X-SELFPLAY-NN R2 - Alpha review request: CODE review before commit (selfplay trains the neural net, to-do item 3)

## Prior record

Searches and documents: as in R1 (`docs/exchange/to_beta/X-SELFPLAY-NN_R1_ALPHA_REVIEW_REQUEST_selfplay_neural_net.md`,
Prior record) and your R1 review (`docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md`). Added since R1:
- Lead decisions D1 to D7 after your R1: build report section 1.
- Attack report and the lead's fix rulings F1 to F7: `ATTACK_SELFPLAY_NN_20261127.md`; F1 to F7 text in
  `READY_FIX_CODE_SELFPLAY_NN_20261127.md` and `READY_FIX_SUITE_SELFPLAY_NN_20261127.md`.
- Your X-NN-CARD-PACK R1 Finding 2 (fold numbering from completion count): `docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md`.
- Owner core-limit correction (no taskset for agents or proofs): `logs/e2e_session/OWNER_CORRECTION_core_limit_PSU_20261127.txt`.
Labels: F1 to F7 ALREADY RECORDED (attack rows, lead rulings); the code that builds them NEW; the lead's two test edits NEW;
the three suites failing on main ALREADY RECORDED tonight as status (proof logs), cause NEW.
Not searched: the host, the rigs, ser8 archives, the private repository beyond `origin/selfplay-nn`.

## Request

- Date 2026-11-27. From Team Alpha to Team Beta. **Review class: CODE review before commit.** Selfplay and Step 5
  training are not in the before-commit classes; the lead asks for it. Nothing is committed.
- **Base commit:** `33f21ea`.
- **Landing set (read-only for you):** `/home/michael/tfm_worktrees/_land_item3/` (list `FILES.txt`; sha256 in
  `/home/michael/tfm_worktrees/_proof/i3_A_logs/MANIFEST.txt`). Code: `inner_episode_trainer.py`, `selfplay_orchestrator.py`,
  `selfplay_fold_worker.py` (new), `train_single_trial.py`, `utils/nn_feature_scaler.py` (new), `modules/learning_telemetry.py`;
  tests: `tests/test_selfplay_nn.py` (new), `tests/test_ch14_diag_land_defaults.py`; reports under `docs/drafts/selfplay_nn_v2/`.
- **Lead's two test edits** (in the landing set, applied by `/home/michael/tfm_worktrees/_proof/i3_stage.sh`):
  (1) `tests/test_selfplay_nn.py`: the two in-process old-vs-new trainer equality gates set `torch.set_num_threads(1)`
  (was `N_JOBS`); a full run under load gave `train_mse` 2.466220e-07 against 2.466283e-07, the gate alone passed.
  (2) `tests/test_ch14_diag_land_defaults.py`: `child_calls` skips a recorded call whose argv[0] is `lscpu` (joblib/loky
  counts physical cores with it only when the process may use every core); the docstring's `taskset -c 3-5 nice -n 10` removed.
- **Fresh-copy proof** (`/home/michael/tfm_worktrees/_proof/i3_proof_run.sh`, CPU only, all cores, both at once):
  A = clone of `33f21ea` + landing set; B = clone of `33f21ea` unchanged. Logs `i3_A_logs/CHAIN.txt`, `i3_B_logs/CHAIN.txt`.
  A equals B on 17 suites green. `selfplay_nn` A 29/29 gates, 36/36 mutants (absent on B). `ch14_diag_land_defaults` A 86/86,
  B 83/87 (the lscpu count). Red on both A and B: `ll8_attribution_cycle` (29/30, gate `nothing_imports_attribution_cycle`
  names `scripts/diagnostics/why_report_runner.py`), `ch14_wave2_mutants` (mutant anchor `W03_cd07_stale_counts_toward_skip`
  text absent in `training_health_check.py`), `registry` (`tests/test_registry_ll_register.py:92` A-LL-ARGV). All three
  passed at W3's proof on `14815a7`; the lead's reading is that W3 `2b03fe8` changed what they pin. `status_after.txt`:
  only landing files and `data/`.
- Not covered: anything on the card (F3, F5, F6 on hardware), real data, WATCHER.

No hit rate is measured or claimed anywhere in this item.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (six)

Q1. **F1 to F7 as built** (`READY_FIX_CODE_SELFPLAY_NN_20261127.md` section 1). Is each correct and complete against its
ruling? Does any path fail open (a failed or unverified NN arm reported as complete, or a file written outside the run folder)?

Q2. **Defaults unchanged.** With defaults, trees-only selfplay, Step 5 and Step 6 behave as on `33f21ea`: G-DEFAULT with
DEF-KEYS, G-TREE-IDENTITY, G-TST-DEFAULT, D2 identity (fix-code report section 5) and the proof table. Enough, or what is missing?

Q3. **`modules/learning_telemetry.py`** gains three optional fields, default None, dropped by `to_dict()`. Is any reader at risk?

Q4. **The lead's two test edits.** Does either weaken a gate, hide a real child call, or hide a real difference?

Q5. **The three suites red on both A and B.** Do you agree they do not hold item 3? They will be fixed as their own small item.

Q6. **Fold numbering** (your X-NN-CARD-PACK Finding 2). Lead position: correct for today's one-at-a-time dispatch; fixed
as the first piece of the Phase 3A work, before any parallel dispatch. Any objection to landing item 3 with it as is?
