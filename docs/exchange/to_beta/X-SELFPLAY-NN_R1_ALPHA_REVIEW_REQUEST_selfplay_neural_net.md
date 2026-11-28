# X-SELFPLAY-NN R1 - Alpha review request: DESIGN review before code (selfplay trains the neural net, to-do item 3)

## Prior record

Searches run (worktree at main `33f21ea`; full table with scopes in section 0.1 of the design note):
- `git grep -l -i -E 'NN-Q|NN-A\b|selfplay.{0,40}(nn|neural)|(nn|neural).{0,40}selfplay|scale_guard|value_constant|1e-12|zero.scale|nn_feature_scaler|selfplay_fold_worker|SELFPLAY-NN'`
  over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`,
  `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`,
  `docs/drafts/` (28 files; the governing ones read in context).
- `/bin/grep -l -i -E 'selfplay|neural|scale|NN-Q|item 3'` over the main tree's `logs/e2e_session/OWNER_RULING*.txt`,
  `OWNER_DIRECTION*.txt`, `OWNER_GO*.txt`; hits read.
- The branch `origin/selfplay-nn` (tip `1338194`, base `41ad509`): its READY notes, its unsent request, the worker, the
  scaler helper, the suite, and the diff of the four shared files.

Governing documents found:
- Scope and gates: `logs/e2e_session/OWNER_RULING_item3_scope_20261127.txt` items 1 and 2.
- Device: `logs/e2e_session/OWNER_DIRECTION_ml_device_20261123.txt`.
- Order of work: `logs/e2e_session/OWNER_RULING_next_work_20261126.txt` (items 3, 6, 7).
- Selfplay reports and never changes the main pipeline: `OWNER_RULINGS_pending_list_20261124.txt:14`.
- To-do rows: `docs/TODO_CONSOLIDATED.md:117-118`. Order inside the change: `docs/TFM_SELFPLAY_NN_STATUS_20261119.md:64`.
- Your NN-Q and NN-A position: `docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md:237`.
- Inputs differ from Step 5: `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:339`.
- Constant columns and the near-constant request: `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md:3746-3747`, `:3837`.
- Step 6 refuses a damaged scale: your `docs/exchange/from_beta/X-1B-STEP6-NN_R1_BETA_REVIEW.md:53`; commit `8128dcb`.
- GPU isolation: `docs/DESIGN_INVARIANT_GPU_ISOLATION.md:9`.

Labels (full table: design note 0.3):
- Neural net in selfplay via Step 5's `train_neural_net` in a fold subprocess, guard narrowed: ALREADY RECORDED (to-do `:117-118`).
- NN-VERIFY: ALREADY RECORDED as branch work, not reviewed.
- Lane 3 to item 6; NN-Q and NN-A not gates: ALREADY RECORDED (ruling file). The second sets aside your `:237` position.
- Training `== 0` against Step 6 `< 1e-12`: ALREADY RECORDED (branch run H note). Its link to the `8128dcb` refusal: NEW.
- Options A and B for the scale fix: NEW. Option B changes Step 5's default output.
- Today's check, Step 6 loaded the Step 5 net's scaler: NEW.
- Input setting: ALREADY RECORDED as map Q4; the setting design NEW.
- Run-scoped fold folder; identity gate pinned to `33f21ea`: NEW.

Not searched: the host, the rigs, ser8 archives, the private repository beyond the named branch files, project files
outside the repository, live `models/` and `diagnostics_outputs/` on VM101.

## Request

- Date 2026-11-27. From Team Alpha to Team Beta.
- **Review class: DESIGN review before code.** Selfplay and Step 5 training are not in the before-commit classes
  (`CLAUDE.md` "Beta reviews"); the lead asks for this review, and the owner asked that you see the two lead decisions
  in Q1. No code is written for this item. Nothing is committed or landed.
- **Base commit:** `33f21ea`.
- **Design note (read-only for you):** `docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md`.
- **Earlier work it builds from:** branch `origin/selfplay-nn`, tip `1338194` (`git show origin/selfplay-nn:<path>`).

What the note holds: section 1, as built on `33f21ea`; section 2, each branch piece carried, changed or dropped, and the
three `train_single_trial.py` conflicts; section 3, the scale-guard question and options A and B; section 4, inputs;
section 5, change table; section 6, paths for item 6; section 7, gates and mutants; sections 8 to 10.

No hit rate is measured or claimed anywhere in this item.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (seven)

Q1. **The two lead decisions.** The owner delegated item 3's scope to the lead and asked that you see the decisions
(`/home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_item3_scope_20261127.txt`): (1) lane 3 of the
branch (proposer, hit validation, `transforms`, `promote_lineage`, `record_event`; LL-12, LL-13, LL-14, CD-17) moves to
item 6, loop wiring; (2) NN-Q and NN-A (system map `:237`) are not used as gates, because they were never defined, and
the neural net is judged like the trees, by the walk-forward on unseen draws (item 7). What is your view of each? If you
hold that a gate is still needed before the net may be named in selfplay, say what it measures.

Q2. **Scale guard, options A and B (design note section 3).** Training replaces a scale only when it is exactly 0
(`train_single_trial.py:534`); Step 6 refuses a stored scale below `1e-12` (`prediction_generator.py:482-490`). (A) Keep
Step 5 and Step 6 defaults as on `33f21ea` and use `value_constant` on the selfplay path only. (B) Make `value_constant`
the default for both. Which do you favour, and why? Is any Step 6, inference bundle or Chapter 13 reader at risk from the
two new checkpoint keys under B? Lead position: A for this item, so nothing that runs today changes; B, if wanted, comes later as its own item with a measurement of what it does to Step 5.

Q3. **Parity and NN-VERIFY.** Each fold calls main's `train_single_trial.train_neural_net` in a subprocess with
`normalize_features` and `use_leaky_relu` on, no `diagnostics_options` and no `binding`; predictions are read back
through `models.inference_bundle.load_nn_scaler` and `NeuralNetWrapper`. NN-VERIFY requires: fold `y_mean`/`y_std`
equal the training fold's; one scaler entry per column; clamp count 0; parent metrics equal `train_single_trial`'s within
rtol 1e-3. Is that enough to say the selfplay fold is Step 5's training on that fold? Is any argument missing?

Q4. **Device and isolation.** When `neural_net` is named, its folds go to the card first, and to the processor with
torch threads = `n_jobs` only when no card is visible (recorded); trees stay on today's processor path; the parent never
imports torch. Does this meet the owner's device direction and `DESIGN_INVARIANT_GPU_ISOLATION.md`? Should "no card"
fall back or refuse?

Q5. **Inputs (section 4).** `input_profile` defaults to today's `selfplay` (91 columns, target `holdout_hits`); `step5`
gives Step 5's 89 columns and `holdout_quality`. The neural net always uses the episode's X and y, the same as the trees.
Is that the right shape, or should the net be allowed its own column set?

Q6. **Absent-is-today gates and mutants (section 7).** With defaults, are G-DEFAULT, G-TREE-IDENTITY (pinned to the
`33f21ea` blob, not `HEAD`), G-XY-DEFAULT, G-TST-DEFAULT, G-STEP6-SAME and G-NO-SIDE-WRITES enough to show selfplay,
Step 5 and Step 6 behave as on `33f21ea`? Which behaviour is missing a gate or a mutant?

Q7. **Conflicts and paths (sections 2.1 and 6).** The three `train_single_trial.py` conflicts with W3 `2b03fe8` and
Chapter 14 `ba1d73e` resolve by keeping both sides, the branch's two arguments appended after `binding`. All neural-net
fold files go under `<fold_work_root>/<selfplay_run_id>/`, root a setting. Does either resolution put W3 identity or
Chapter 14 output at risk, and is any fixed path left?
