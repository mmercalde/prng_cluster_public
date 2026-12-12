# NOTE: training many neural nets at once on one card (plan, 2026-11-27)

Written by Team Alpha (lead) at Michael's request, 23:09 PST. Plan only. Nothing is built.

## Owner's words (verbatim, by chat)

- 23:02 "So if we are only using 1 gb per model doesn't it make sense to have more than one model training ?"
- 23:03 "Before planning anything please check the project history and todo list. We discussed this previously"
- 23:06 "Yes don't build anything new. S98 and s99 are from a while back. What we have currently developed is our focus. Certainly we can read and take ideas from those older sessions but we would need to research how to implement."
- 23:08 "...our current development and implementation would accommodate this multi model training ( all the same family I.e NN)"

**Decides:** no new build now. The current code is the base. Older sessions are a source of ideas, and their ideas reach the code only after research against today's code.

## Prior record (ALREADY RECORDED)

- S96B persistent GPU workers: `nn_gpu_worker.py`; `docs/PROPOSAL_S96B_PERSISTENT_GPU_WORKERS_v1_0.md`; `SESSION_CHANGELOG_20260219_S96B_FINAL.md`.
- S98 Phase 3A vmap batching: all K folds of a trial trained together in one worker, Beta approved (`SESSION_CHANGELOG_20260219_S98.md`). Its scope section deferred "packing multiple models into one CUDA context" as a separate proposal.
- S99: `batch_size_nn` renamed `enable_vmap` (bool); WATCHER certified end to end (`SESSION_CHANGELOG_20260220_S99.md`).
- To-do, open: `docs/TODO_CONSOLIDATED.md:119` "vmap batching for selfplay (deferred until NN is stable)" (from TODO_MASTER_S150:64); `:169` "Phase 3A vmap: k_folds scaling test and benchmark on real data".
- Feb 2026 chat ("Phase 2.2 production validation with multi-model testing"): Michael's direction to use all card resources; the estimate that hundreds of these small networks fit on a 12 GB card.

## Status found (not changed)

- `agent_manifests/reinforcement.json:181-182` at `33f21ea`: `persistent_workers` false, `enable_vmap` true. vmap runs only inside persistent workers, so on a default Step 5 run it is likely off. Whether that was a deliberate choice: UNVERIFIED.
- Item 3 (neural net in selfplay) trains its NN folds one at a time, each in its own child process (`inner_episode_trainer.py:1046`, `subprocess.run`; fold loop `:1231`; model loop `:1484`, numbering of the item 3 landing set). It does not use `nn_gpu_worker.py`.
- Estimate (from code, not measured): one fold of run H size uses about 0.5 GB of card memory, almost all of it the CUDA and PyTorch start-up cost. The network (256/128/64, about 64k weights) and the data (12,156 x about 90 features) are a few MB.

## Item 3 accommodates it (by reading, not tested)

Each NN fold has its own folder, spec, result file and CUDA cache path (F6). The scaler and input-hash check (F2), card-mask rules (F3, F5) and clean-up (F7) are per fold. Results are keyed by fold number. Nothing found that blocks running several NN folds at once, or a later worker that takes a list of folds.

## Plan, in order, when the owner places it on the list

1. Land item 3 first (proof running, then one Beta round, then the owner's yes).
2. Research, read-only (agents): how the S96B/S98 ideas fit today's code, meaning the scale guard and `value_constant`, the W3 binding, diagnostics, NN-VERIFY and the item 3 fold worker. Answer two questions: several fold processes at once, or one process training many networks (vmap); and why Step 5 has persistent workers off.
3. Design from the research. If it touches Step 5 or WATCHER, a Beta design round comes first.
4. Build with a test agent and an attack agent, then a fresh-copy proof.
5. Measure on VM101's card with about 3 short runs (1, 4 and 8 at once, or the design's equivalent), with the owner's go before any card run.

Position on the to-do list: the owner's decision.
