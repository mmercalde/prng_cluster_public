# READY · Chapter 6 B3 refit switch (`nn_refit_mode`) and the Stage 3 follow-ups · 2026-11-24

Agent 3, worktree `/home/michael/tfm_worktrees/step2-repair` (branch `step2-repair`, WIP `8b18486` over `41ad509`).
Carries out `~/distributed_prng_analysis/logs/e2e_session/LEAD_ANSWERS_STEP2_STAGE3_20261124.txt` (lead 14:25).
Nothing committed, pushed or sent. No run on run H, a rig or the card; the main tree is unchanged (`git status` empty).

## Plain summary

1. **B3 has its own switch** (lead Q1), set by `--nn-refit-mode` (`off` default | `best_trial`) in Step 5.
   - **What it does:** with `best_trial`, the final NN is fitted with the configuration the best Optuna trial was scored with. Today it is fitted with the trainer default `[256, 128, 64]` (Chapter 6 B3).
   - **Independent of the Step 2 switches:** it needs neither pin nor strict nor apply.
   - **Scope:** it acts only on `neural_net`, on the Optuna path. Tree models are unchanged and record that.
2. **Off is byte-identical to `41ad509`:** the compare-models child commands, the NN and tree final-fit calls, `optuna_info` and `data_context`.
3. **Proof that it works:** a real CPU refit through `train_single_trial.py` under `best_trial` saved a checkpoint whose `hidden_layers` equal the best trial's scored configuration and the sidecar record. With `off`, the checkpoint is `[256, 128, 64]`, as today.
4. **Q2 and Q3 are now named, documented choices with TODOs. No behaviour changed.**
   - **Q2:** a CLI `--dropout` override under apply is recorded, not refused (TODO #16).
   - **Q3:** the candidate keeps the trainer-default `epochs` and patience (TODO #17), and it must score strictly higher to win (TODO #18).
5. **Q4:** Stage 3 and the B3 switch are frozen as Beta bundle 2, `data/step2_wiring/review_bundle_stage3_b3/`. They are added to the same draft as questions 21–26. **NOT SENT.**
6. **The label is untouched.** W1 goes to the owner as one item, with the lead's label facts.
7. **Tests:**
   - **New suite:** 6 of 6 checks pass and all 12 deliberately broken copies of the code are caught, in 56 s. RSS peaked at 195 MB in the test process and 547 MB in the largest torch child.
   - **Earlier suites, rerun one at a time, all PASS:**
     - Stage 3: 16 checks, 24 broken copies caught.
     - Stage 2: 16 checks, 20 broken copies caught.
     - Stage 1: 16 checks, 17 broken copies caught.
     - C1: 17 checks pass.
     - C2: 10 checks, 10 broken copies caught.
     - `test_prng_encoding.py`: 8 of 8.
8. **Stopped here.** Stage 4 (applied settings measured against the baseline on unseen draws) needs the card and the walk-forward, and is the lead's to schedule.

## Prior record

**Searches run** (this worktree, 2026-11-24; the hits read):
- `grep -rn "B3" docs/CHAPTER_6_AUDIT.md docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md`
- `grep -rln "B3" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange docs/TB_RULING_* docs/PROPOSAL_*`
- `/bin/grep -n -i "best_trial.params|hidden_layers.*refit|refit.*architecture|nn_refit"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/TB_RULING_*`
- The Stage 1–3 prior records (`READY_STEP2_WIRING_*_20261124.md`) cover the rest of the subject.

**Found:**

| Document | What it records |
|---|---|
| `docs/CHAPTER_6_AUDIT.md` B3 `:195-207` | The defect, with host evidence: the sidecar says 84-45-35-32 and the checkpoint is 256-128-64. The repair it names: "re-run `_sample_hyperparameters` on a `FixedTrial`" and "show the checkpoint's `hidden_layers` equals the sidecar's" |
| `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:792`, `:1191`, `:1258` | The same, as BROKEN B3 |
| Lead answers 2026-11-24 14:25, Q1 | Its own switch, default off, independent of apply, with its own checks and broken copies |

**Other hits, read, not this subject:**
- `B3` in `docs/TODO_CONSOLIDATED.md:110` (Part B task B3);
- `PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md:27`, `:229` (TB §3-B3);
- `exchange/from_beta/X-0001_R1_BETA_REVIEW.md:144`, `:191`;
- `X-PWC-STAGE2B…:46` (Stage 1 scope B3);
- the "TB360-BTC" board name in two proposals and one exchange file.

**Labels:**

| Item | Label |
|---|---|
| The B3 repair | ALREADY RECORDED (audit B3). The switch is NEW (lead Q1) |
| Q2 and Q3 named choices and TODOs #16–#18 | NEW; behaviour unchanged |
| Bundle 2 | NEW, as asked (lead Q4) |
| Changes a ruling | None. No objective, search space, survivor or label change |

**Not searched:** the host, the ser8 archives, the private repository, and project files outside the repository.

## What was built

**`utils/nn_refit.py` (new, sha256 `7847c433…ad46`):**
- `MODES` and `DEFAULT_MODE` (`:32-33`).
- `rebuild(sample, params)` (`:46`) runs `sample(FixedTrial(params))`.
- `record(...)` (`:53`) writes `data_context.nn_refit`.
- `check_mode` is there for callers; Step 5 validates through argparse `choices`.

**`meta_prediction_optimizer_anti_overfit.py` (sha256 `1388f04d…d250`):**
- **The CLI option:** `--nn-refit-mode` (`:3239`).
- **Passed on:** in the compare-models arguments (`:3331`), on each child command (`:250-252`), and to the optimizer (`:3399-3400`).
- **Where it acts:** at `:1875-1885`, right after `best_config = dict(study.best_trial.params)`.
  - `neural_net` without a Step 2 candidate: rebuild.
  - Tree models: the record says not applied.
  - With Stage 3's candidate: apply decides, and the record says `superseded_by: step2_apply`.

**`utils/step2_apply.py` (sha256 `de3834cd…1ccf`):**
- `refit_config` now calls `nn_refit.rebuild`, so both switches use the same rebuild.
- **The three named choices:**
  - `CANDIDATE_WINS_ON_TIE`, TODO #18 (`:65-67`);
  - `CANDIDATE_LEAVES_TO_TRAINER`, TODO #17 (`:71-73`);
  - `CLI_DROPOUT_OVERRIDE = "record"`, TODO #16 (`:77-78`); the Step 5 record site is anchored at `meta_prediction_optimizer_anti_overfit.py:1904`.

**Not touched:**
- the single-shot path and the in-process comparison path (they run no study, so there is nothing to rebuild);
- CatBoost's B4 (a different defect);
- the label;
- `train_single_trial.py`.

## Tests (`tests/test_step2_b3_switch.py`, sha256 `f50c45bf…b3ac8`)

**Log:** `data/step2_wiring/logs/test_step2_b3_switch_run1.log`.

**Checks:**

| Check | What it shows |
|---|---|
| GB-OFF | Off = `41ad509`: child commands; NN final-fit call (flat params), `optuna_info`, `data_context`; tree final fit; `main()` passes `off` |
| GB-NN | `best_trial`: the refit equals `_sample_hyperparameters(FixedTrial(best))`, which equals the config the best trial was scored with. The study and `optuna_info` are unchanged, and it is recorded |
| GB-TREE | xgboost: the final-fit call is the same as off; the record says not applied |
| GB-APPLY | With apply: the candidate wins → the candidate is refit; native wins → the rebuilt native trial. Both equal apply alone, and the record says superseded |
| GB-MAIN | Default `off`; `on` is refused (rc 2); `best_trial` without Step 2 reaches the optimizer; compare-models arguments and every child carry it exactly once, and none when off |
| GB-CKPT | Real CPU `train_single_trial.py`. Checkpoint `hidden_layers` = the best trial's = the record, first weight `[layer_0, 4]`; off → `[256, 128, 64]` |

**Broken copies:** Z1–Z12, one source change each, all caught by their named check.

**Also rerun, all PASS:** Stage 3, Stage 2, Stage 1, C1, C2 and `test_prng_encoding.py`. Logs: `data/step2_wiring/logs/*_b3pass.log`.

## Drafts and bundle

- **Hand-landed drafts:** `docs/drafts/step2_repair_v1/step2_wiring_stage1_2_3_b3_drafts/` (`DRAFT_STAGE=3b`). They add `nn_refit_mode` to the registry entry for `meta_prediction_optimizer_anti_overfit.py` and to `agent_manifests/reinforcement.json`, and validate with the repo's own models. The Stage 3 drafts rebuild byte-identical (`SHA256SUMS` `ef8756d3…c0ec`).
- **Bundle 2:** `data/step2_wiring/review_bundle_stage3_b3/` (`SHA256SUMS` `b2e54083…ef12`), with `diff_vs_review_bundle_c1_c2_stage1_2.patch` (2,663 lines). Bundle 1 is unchanged (`1bed2435…41b9`).
- **Beta draft:** `docs/exchange/to_beta/X-STEP2-REPAIR_R1_ALPHA_REVIEW_REQUEST_c1_c2.md` (sha256 `04043286…edaf`). It now has the bundle 2 header, labels, "what changed", files and questions 21–26. **NOT SENT.**
- **Landing order:**
  1. The code, with every default off.
  2. Then the drafts. Once the manifest carries `nn_refit_mode: off`, WATCHER passes `--nn-refit-mode off`, which the code must already accept.
  3. Then the owner turns each switch on separately.

## For the lead

1. With both on, Stage 3 apply decides the refit; it also rebuilds a native winner. Should apply instead require `nn_refit_mode best_trial`, so that B3 is repaired only by its own switch? Today they are independent, as asked.
2. The W1 facts for the owner, as one item:
   - an applied label would move by up to 0.094, because the recipe reads `residue_8/125/1000_*` by name;
   - `holdout_quality` has rank correlation −0.002 with label-block hits on walk-forward block 0;
   - train-on-hits (`02_target_hits`) gave a cross-validated R² of about 0 for all four families.
