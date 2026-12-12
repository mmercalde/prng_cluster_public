# TFM session handoff 2026-11-22 — addendum (15:40 PST)

Read after `claude/TFM_SESSION_HANDOFF_20261122.md`. Both of agent 2's notes are finished and were read in full by the lead. They are uncommitted in `~/tfm_worktrees/pwc-offset` on VM101:

- `docs/drafts/NOTE_LEAD_BIDIRECTIONAL_EXCESS_20261122.md` (264 lines)
- `docs/drafts/NOTE_STEP2_READINESS_ON_RUNH_20261122.md` (172 lines)
- `docs/LEADS.md` entry L-8
- scripts and outputs: `logs/lead_bidir_20261122/` (git-ignored; sha256s listed in the lead note)

## Correction to the handoff's run H row

Run H per-phase counts, from the bundle: phase 1 = 1, phase 2 = 2, phase 3 = 2,368,585, phase 4 = 595,773. (The handoff said 4/4/2,368,586/595,775: the 4s were volume-gate projections, and the log's fwd/rev totals add the constant-mode rows.) Bidirectional 12,156, all variable-skip. Independence figure 5,256.9; ratio 2.31.

## Lead L-8: two-way overlap above the independence figure — what was measured

- **Prior record:** that the two passes may not be independent was ALREADY RECORDED as an open question (Chapter 2 item F-7 / PIPELINE_BEHAVIOUR_MODEL §16 D10, `CHAPTER_2_BIDIRECTIONAL_SIEVE.md:318-330`; Beta 2026-11-13, `exchange/from_beta/TFM_Reverse_Sieve_Proposal_2026-11-13.md:100`). The measurement is new.
- **Instrument:** a CPU port of the repo's reference sieve; it reproduces runs E, F, G, H exactly (counts and the 30 E+F seeds).
- **Real window, full intervals:** the two-way count is 1.8× to 3.0× the independence figure at every threshold pair (e.g. F≥4,R≥4: 24,414 vs 10,515, ratio 2.32 [2.29, 2.35]).
- **Controls (2^24 seeds per window, ratio at F≥4,R≥4):** 100 other real midday windows 2.40; 100 shuffles of the run window 2.35; 100 windows of random values 2.37; **forward and reverse given unrelated windows ("cross", 50): 1.05.**
- **Measured reading:** the excess appears whenever both passes compare against the same 12 values, whatever they are, and goes away when they are given different values. Mechanism read from the kernels: both passes walk one output stream from the same seed with wide skip windows, so one output can count as a hit for the same draw in both passes (seen in 26 of the 30 E+F rows).
- **The run window is not above the controls** at the run thresholds (observed 30 vs 41.4 [34.5, 49.1] from the iid ratio; the transfer of that ratio to F≥6,R≥5 is an assumption).
- **Assumed vs measured:** the independence figure is an assumption, now measured to be false for same-window passes. Control figures are measured on CPU.
- **For hit rate:** predicts nothing either way. The excess cannot be read as evidence for or against structure in the draws. Population size is load, not quality.
- **Status: OPEN.** Follow-ups run: recurrence over 100 other anchors (CPU), shuffled/iid/cross controls, neighbourhood description (no shared residue class, no stream overlap within 2^20 steps, density at slice average). Not run: recurrence as rig runs over other slices/sessions/window sizes; evening session; a shuffled-draw rig control (scoped in the note §5, about 100 s per run, needs the owner's go). Downgrading is the owner's decision.
- **Only settling measurement:** pools built from a real-window population through Steps 2–6, scored on unseen draws against k/1000, optionally alongside pools from a shuffled-draw population.

## Step 2 readiness on run H's 12,156 rows — what the note found

1. Run H's tree `~/skipsw_run_thr3030` holds every file Step 2 names.
2. **Unmodified, the launcher stops before any trial.** `run_scorer_meta_optimizer.sh:140-150` reaches the legacy converter through a "newer than" test (the summary JSON is 59 ms newer than the NPZ); the converter cannot read the summary and exits 1. GOVERNED (Chapter 3 audit F1; `TODO_CONSOLIDATED.md:157`).
3. **Unmodified, it cannot be isolated.** The local job runs in the main tree; the worker writes to `~/distributed_prng_analysis/scorer_trial_results` (`scorer_trial_worker.py:498-516`); collection reads and deletes there (`coordinator.py:2599-2614`); the launcher copies three code files into each rig's live tree (`:257-261`, F9); `/dev/shm/prng/step2` is shared and its "already loaded" check is existence-only.
4. **Trials do no GPU work** (numpy on NPZ arrays; draws accepted and ignored, `scorer_trial_worker.py:524-526`). GPUs serve only as job slots.
5. A stale `optimal_scorer_config.json` (identical to the main tree's 2026-03-11 file) sits in run H's tree, so WATCHER's file-exists verdict would pass Step 2 whatever happened (GOVERNED, Chapter 12 B1; `TODO_CONSOLIDATED.md:91`).
6. **Thresholds do not reach Step 2 as tunables.** They are Step 1 search dimensions with bounds [0.30, 0.75] (`distributed_config.json:92-101`); Step 2's search space has no threshold dimension (`generate_scorer_jobs.py:52-69`). No code path from Steps 2–6, selfplay or Chapter 13 back to the Step 1 thresholds was found (Chapter 13's step range not re-traced). Today the only mover is Step 1's own Optuna search, and 0.30 sits on its lower bound.
7. Step 2's objective reads no unseen draws; its output is a parameter set, not a hit-rate result.
8. Sample-size trap: with 12,156 rows, `--sample-size` ≥ 12,156 raises `UnboundLocalError` in every trial (F5/N1, `scorer_trial_worker.py:368-375` vs `:421`); the default 5,000 is fine. WATCHER's 450 never reaches the shell (F13).
9. Duration and memory: UNVERIFIED — nothing has run Step 2 since 2026-03-11.
10. The live ledger `~/miner_staging` is not touched by any Step 2 file (grep, 0 hits).

**Open questions for the owner (from the note):**
- Q1 route: (a) a run-scoped harness that drives the existing worker functions in-process inside the isolated tree, as a non-certifying diagnostic; or (b) a code change making Step 2's paths run-root-relative and the converter unreachable (Beta review before commit). Neither exists today.
- Q2 hosts: VM101 only (trials are CPU-bound) or the fleet (the fleet path writes into the rigs' live trees).
- Q3 sample size: shell default 5,000 of 12,156, or another value.
- Q4 threshold range: widen Step 1's range below 0.30 so a later mechanism can move the baseline down as well as up.

Agent 2's own suggested next prompt, not sent: "Q1 harness route, VM101 only, sample 5000; draft it". Nothing was started. No GPU, no rig, no commit.
