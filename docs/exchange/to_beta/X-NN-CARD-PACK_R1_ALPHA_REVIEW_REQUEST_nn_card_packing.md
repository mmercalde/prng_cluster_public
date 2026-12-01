# X-NN-CARD-PACK R1 - Alpha review request: PLAN review before research (several neural nets at once on one card)

## Prior record

Searches run (main tree at `33f21ea`):
- `git grep -n -i -E 'batch_size_nn|persistent.workers|S96B|Phase 3A|vmap' -- 'docs/TODO*' docs/BACKLOG.md docs/LEADS.md`
- `git grep -n -i -E 'vmap|persistent.worker|nn_gpu_worker' -- docs/TODO_CONSOLIDATED.md docs/drafts/selfplay_nn_v2/ 'docs/*HANDOFF*'`
- `grep -n -E 'batch_size_nn|persistent_workers|enable_vmap' agent_manifests/reinforcement.json`;
  `git log --oneline -S batch_size_nn -- agent_manifests/reinforcement.json` (`ad3cfe7` Phase 3A, `6dc780d` S99).
- Project docs searched: S96B proposal and changelog, S98 changelog, S99 changelog, TODO_MASTER_S114 completed table.
- Past chats (Feb 2026, "Phase 2.2 production validation", "Phase 3 workflow"): the owner's direction to use all card
  resources.

Governing documents found:
- `docs/TODO_CONSOLIDATED.md:119` (vmap batching for selfplay, deferred until NN is stable) and `:169` (k_folds scaling
  benchmark on real data).
- `docs/PROPOSAL_S96B_PERSISTENT_GPU_WORKERS_v1_0.md` section 9 (packing several models into one CUDA context deferred).
- `docs/DESIGN_INVARIANT_GPU_ISOLATION.md:9`.
- Owner direction tonight: `logs/e2e_session/OWNER_DIRECTION_nn_card_packing_20261127.txt` (verbatim in the note).

Labels:
- vmap NN folds and persistent workers in Step 5: ALREADY RECORDED (S96B, S98, S99).
- vmap for selfplay: ALREADY RECORDED (to-do `:119`), open.
- Step 5 manifest has `persistent_workers` false and `enable_vmap` true: status found tonight, NEW as a finding,
  intent UNVERIFIED.
- Item 3 accommodates several NN folds at once: NEW, by reading only.

Not searched: `docs/TB_RULING_*` beyond file names, `docs/PROPOSAL_*` other than S96B, the private repository,
the host, the rigs, ser8 archives.

## Request

- Date 2026-11-27. From Team Alpha to Team Beta.
- **Review class: PLAN review before research.** No design detail and no code exist. The owner asked that you see the
  plan now. Nothing is committed or landed.
- **Base commit:** `33f21ea`. Item 3 (selfplay trains the neural net) is in its fresh-copy proof, not landed; its
  design is `docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md` (read-only for you).
- **Note under review (read-only for you):** `docs/drafts/nn_card_packing_v1/NOTE_NN_CARD_PACKING_20261127.md`.
- The owner's rule for this work: build on the current code; older sessions (S96B, S98, S99) are ideas, used only after
  research against today's code.

No hit rate is measured or claimed anywhere in this item.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (five)

Q1. **Order.** Lead position: land item 3 first, then a read-only research step, then design, build and proof. Selfplay
first (to-do `:119`); Step 5 only if the research shows it is needed, as its own item. Any objection to that order?

Q2. **The two shapes.** (a) Several fold child processes at once on one card, each with its own CUDA context (about
0.5 GB each), using item 3's per-fold isolation. (b) One process training many networks together (the S98 vmap idea, or
another way). Which risks should the research test for each against TFM's needs: per-fold results equal to one-at-a-time
training (item 3's NN-VERIFY and parity), dropout and early stopping per network, scaler per fold, diagnostics per fold?
Is either shape unfit on what you can see today?

Q3. **Step 5 status.** At `33f21ea`, `agent_manifests/reinforcement.json:181-182` has `persistent_workers` false and
`enable_vmap` true, and vmap runs only inside the persistent workers. Do you know of a recorded decision that turned
persistent workers off for Step 5? Is the S98 vmap path still consistent with today's `train_single_trial.py` (scale
guard, W3 binding, Chapter 14 diagnostics)? `NEEDS EVIDENCE` is a fair answer if it needs a run.

Q4. **GPU isolation.** Does either shape conflict with `docs/DESIGN_INVARIANT_GPU_ISOLATION.md:9` (the parent never
starts CUDA) or with item 3's card-mask rules (F3, F5)?

Q5. **Measurement.** Lead plan: about 3 short runs on VM101's card (1, 4 and 8 at once, or the design's equivalent),
recording wall time, peak card memory, card use, and whether each fold's result equals the one-at-a-time result
(exact for shape (a); a stated tolerance for (b)). Is that the right acceptance, or is something missing?
