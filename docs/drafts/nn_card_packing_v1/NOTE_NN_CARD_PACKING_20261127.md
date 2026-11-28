# NOTE: training many neural nets at once on one card (plan only, 2026-11-27)

Team Alpha (lead). Plan only. Nothing is designed in detail and nothing is built. Base: main `33f21ea` plus the item 3
landing set (selfplay trains the neural net), which is in its fresh-copy proof and not landed.

## Owner's words (verbatim, by chat; also `logs/e2e_session/OWNER_DIRECTION_nn_card_packing_20261127.txt`)

- 23:02 "So if we are only using 1 gb per model doesn't it make sense to have more than one model training ?"
- 23:03 "Before planning anything please check the project history and todo list. We discussed this previously"
- 23:06 "Yes don't build anything new. S98 and s99 are from a while back. What we have currently developed is our focus.
  Certainly we can read and take ideas from those older sessions but we would need to research how to implement."
- 23:08 "...our current development and implementation would accommodate this multi model training ( all the same family
  I.e NN)"
- 23:13 asked that this be put in front of Beta.

## Prior record (ALREADY RECORDED)

- S96B persistent card workers: `nn_gpu_worker.py`; `docs/PROPOSAL_S96B_PERSISTENT_GPU_WORKERS_v1_0.md`.
- S98 Phase 3A: vmap-batched NN folds inside the persistent worker (`nn_gpu_worker.py` `_train_batch`;
  `meta_prediction_optimizer_anti_overfit.py` `_s96b_dispatch_batch`). Beta approved v6 (S98 changelog). Its scope
  section deferred packing several trials into one CUDA context as a separate proposal.
- S99: `batch_size_nn` renamed `enable_vmap` (bool); WATCHER end to end certified (S99 changelog).
- To-do, open: `docs/TODO_CONSOLIDATED.md:119` (vmap batching for selfplay, deferred until NN is stable, from
  TODO_MASTER_S150:64) and `:169` (Phase 3A vmap k_folds scaling test and benchmark on real data).
- GPU isolation: `docs/DESIGN_INVARIANT_GPU_ISOLATION.md:9`.

## Status found, not changed

- `agent_manifests/reinforcement.json:181-182` at `33f21ea`: `persistent_workers` false, `enable_vmap` true. vmap runs
  only inside persistent workers, so on a default Step 5 run it is likely off. Deliberate or not: UNVERIFIED.
- Item 3 trains NN folds one at a time, each in its own child process (`selfplay_fold_worker.py`; parent waits with
  `subprocess.run` in `inner_episode_trainer.py`, fold loop then model loop; numbering of the item 3 landing set). It
  does not use `nn_gpu_worker.py`.
- Estimate from code, not measured: one fold of run H size (12,156 survivors x about 90 columns; network 256/128/64,
  about 64k weights; `train_single_trial.py:559-566`) uses about 0.5 GB of the 12 GB card, almost all CUDA and PyTorch
  start-up. The card is mostly idle while one small net trains.

## Item 3 accommodates it (by reading, not tested)

Each NN fold has its own folder, spec, result file and CUDA cache path (item 3 fix F6). The scaler and input-hash check
(F2), card-mask rules (F3, F5) and clean-up (F7) are per fold. Results are keyed by fold number.

## Plan, in order (position on the to-do list is the owner's decision)

1. Land item 3 first.
2. Research, read-only: how the S96B/S98 ideas fit today's code (scale guard and `value_constant`, W3 binding,
   diagnostics, NN-VERIFY, the item 3 fold worker). Two shapes to compare: (a) several fold processes at once on one
   card; (b) one process training many networks (vmap or similar).
3. Design from the research; a Beta design round if Step 5 or WATCHER is touched.
4. Build with a test agent and an attack agent; fresh-copy proof.
5. Measure on VM101's card with about 3 short runs, with the owner's go before any card run.
