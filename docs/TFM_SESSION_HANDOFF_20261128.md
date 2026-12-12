# TFM session handoff, 2026-11-28 (Team Alpha lead)

Session record (CLAUDE.md rule 8). Main is at `5c0e8d2` on both repos. Nothing else landed in TFM today; two commits landed in rx6600-llm-inference-public.

## 1. Owner rulings today (logged in `logs/e2e_session/` on VM101)

- **Item 3:** fix all R3 findings in one pass, with no Beta R4. Landed as `5c0e8d2`.
- **Step 0:**
  - Settle Step 0 before item 6. Its repair is the first piece of item 6, and the two switches are built inside item 6.
  - No Step 0 hit-rate test; the learning loop judges.
  - Build the design as written:
    - an identity block added to `trse_context.json`;
    - `confirmed_windows` moved to a separate history file;
    - the history keeps the 50 cap;
    - old run trees are left as they are;
    - one landing refresh, written to a temporary file and swapped in only if four fields match;
    - Beta reviews after the build.

  Logged in `OWNER_RULING_step0_build_20261128.txt`.
- **Guard:** one Beta code-review round, and the proof started after the worktree move ("two yes's", 11:19). Logged in `OWNER_RULING_guard_beta_code_round_20261128.txt`.
- **Stopping rule for attack rounds (14:21):**
  - A fix pass is triggered only by a finding that reopens a disabled path, could touch live files or data, or changes behaviour.
  - Test gaps are fixed once, in a batch. Theoretical items are recorded, not fixed.
  - Build briefs carry the test standard from the start: every gate gets a mutant it must kill.
- **Architecture reference (16:05):** Beta's "TFM Continuous Learning Loop overview v1.0" is the current vision for the code. The 28 July system map is out of date and would cause confusion. Logged in `OWNER_RULING_architecture_reference_20261128.txt`.
- **Order to a running program (16:14)**, logged in the same file:
  1. Step 5 guard
  2. Step 0 repair
  3. item 4: Step 2's settings reach Steps 3 and 5
  4. **new:** Step 6 writes the pool and Chapter 13 grades it
  5. item 6: loop wiring
  6. item 7, widened into the standing walk-forward gate on back draws

  Item 5 (trees in parallel) comes after.

## 2. Work in flight (VM101)

**Step 5 old-path guard**
- Build history:
  - built;
  - attack 1 found no break;
  - Beta R3: Q1 no objection, Q2 objection THEORETICAL (deferred), Q3 suggestions, Q4 no objection, plus a help-text finding;
  - fix pass;
  - attack 2 found no break, only test gaps;
  - tests-only fix pass `s7c`: write check by audit hook, 33/33, 15 mutants killed.
- Landing set: `~/tfm_worktrees/_land_step5guard_v2`.
  - `meta_prediction_optimizer_anti_overfit.py` e454e11ea786
  - `nn_gpu_worker.py` 2736f7c65f92
  - `tests/test_step5_old_vmap_guard.py` adfb189836be
- Proof v2 (`~/tfm_worktrees/_proof/g5v2_*`): 18 of 18 suites pass in A. In B, only the guard test is missing (exit 4), which is expected. It was finishing at 16:18.
- **Next:** the landing commands to the owner. The landing must take the main tree's modified `docs/exchange/DEFERRED.md` and `LEDGER.md`.

**Step 0 (TRSE) repair**
- Build history:
  - code `s6a`, tests `s6b`;
  - attack 1: 5 breaks, the worst a runbook that could replace the live context; fix 1;
  - sync `s6e`: WATCHER's freeze has no `last_draw`, so the loader compares sha256 and count;
  - attack 2: 5 breaks; fix 2;
  - attack 3: no breaks.
- Beta:
  - R1 came back NEEDS EVIDENCE on all questions, because the request listed no search commands.
  - R2: Q1 and Q3 no objection. Q2 objection LIVE: WATCHER's freshness check used a different input or output from the one it dispatched. Q4 objection THEORETICAL. Q5 suggestions.
- Fix 3 `s6i`:
  - WATCHER resolves the effective input, output and params once, for both freshness and dispatch;
  - a bad pointer gives the clean P0.5 block;
  - a shared context lock covers carry through replace;
  - the pointer is rechecked before the swap;
  - `--undo-interrupted`;
  - S121 retirement note.
  - 44/44, 20 mutants killed. WATCHER now passes Step 0 the absolute output path.
- Attack 4 `s6j` is running.
- **Next:** under the stopping rule, Beta R3 (because R2's objection was LIVE), then a fresh-copy proof, then the landing commands and the owner's one refresh (`scripts/step0_landing_refresh.py`).
- Recorded, not changed: with an output override, WATCHER still judges success on the default file (`agents/watcher_agent.py:1286`), as before.

**Architecture doc**
- Two reviews done: `s8a` (the July map) and `s8b` (the overview's claims and the doc structure).
- Summary in the project: `claude/LEARNING_LOOP_OVERVIEW_REVIEW_20261128.md`.
- Agent `s9a` is preparing the landing set:
  - `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_1.md`: Beta's design, status wording corrected, an appendix of what is built and what isn't;
  - the July map marked superseded without changing its line count;
  - a catalog entry;
  - drafts of the `AGENTS.md`/`CLAUDE.md` pointers and the to-do additions.
- **Not yet sent to Beta.** A short reply is drafted in chat; v1.1 goes to Beta for a check before landing.

## 3. Facts found today (status, with anchors)

- **No pool has been graded against a real draw.** Chapter 13 reads `prediction_pool.json`, and no code writes it (`chapter_13_diagnostics.py:50`). No recorded hit-rate measurement on unseen draws was found.
- **There is no walk-forward gate in code.** `e2e_walk_forward.py` is a non-certifying driver that nothing calls. Candidates are judged on fitness, `val_r2` and survivor count (`chapter_13_acceptance.py:716-813`).
- **Selfplay runs a fixed number of episodes** (`selfplay_orchestrator.py:728`), and nothing calls `request_selfplay`.
- **The routine Chapter 13 action `[3,5,6]` runs Steps 3 through 6**, because `run_pipeline` runs every step between the first and the last (`agents/watcher_agent.py:3701-3702`). The regime trigger runs Steps 1–6.
- **`chapter_13_orchestrator.py --approve` cannot run anything:** it is built with `watcher_agent=None`.
- **Today, under WATCHER, the live Step 0 context reads stale.** F1 alone would wipe the 20 `confirmed_windows`.

## 4. Infrastructure (details in `claude/INFRA_STORAGE_AND_BOOT_20261128.md`)

- **Boot:** all four machines boot Proxmox first. The NIC is named `lan0` by MAC on the rigs. The SATA drives are repurposed.
- **Storage:** the Crucial drive is split into `crucial-thin` (VM101 `/mnt/scratch`) and `crucial-bk` (backups and the model library). `~/tfm_worktrees` now lives on `/mnt/scratch`.
- **Backup:** VM101 weekly backup on Sunday at 02:17. Check its size after the first run.
- **Model library:** NFS from Zeus to VM101 (rw) and the rigs (ro), with `model-sync`.
- **Containers:** all are privileged. `/mnt/sata/models` is root-owned on rigs A and B, and `tfm` is root-owned on all three. The owner has not said yes to `chown 1000:1000`.
- **rx6600-llm-inference-public:** `docs/STORAGE.md` committed (`53f1c07`, `b068686`, `09c2a2d`).

## 5. Open questions for the owner

1. **Rule A cap switch:** may selfplay try cap-off on back draws, with production use through the gate? Needed at item 6.
2. **Six intent questions from the overview review** (`claude/LEARNING_LOOP_OVERVIEW_REVIEW_20261128.md`). The first: the routine re-run also runs Step 4 today; is that intended?
3. **`chown` of the rig model and tfm folders** to uid 1000.
4. **Later:**
   - a backup job for the rigs' CT100;
   - pin VM101's IP (`.177` is named in the NFS export);
   - update `NETWORK.md` and the install runbook;
   - the stale skill file (v27.x).

## 6. Agents and cost

- All agents today ran as subscription agents through `~/tfm_inbox/sub-agent.sh`; the API budget had about $6 left.
- Their reported notional costs were about $2–7 each.
- Worktrees are under `~/tfm_worktrees/sub/` (on `/mnt/scratch`). The `s6*_scratch` and `s6b_*` scratch clones can be deleted.
