# TFM session handoff — 2026-11-22 (written 15:08 PST)

Read this first in the next chat. Next topic: **Step 2 on real RANGE-MINER survivors.**

## 1. Where we are

- **Step 1 works on RANGE-MINER and on PWC** (owner, 15:07). RANGE-MINER published its first non-empty bidirectional files today.
- **main HEAD `41ad509`**, tree clean (origin + public). Today's commits: `7125511` handoff addendum, `d58e120` rig-6600 cause, `f916532` skip-range switch, `00e2ee7` owner hand-landed `miner/range_miner_coordinator.py` + `agent_manifests/window_optimizer.json`, `41ad509` result record `docs/RESULT_SKIP_SWITCH_RIG_RUNS_20261122.md` (runs A–D).
- **rig-6600 resets: closed.** Cause = failed PSU breakout board (owner found it). Rig is on a spare PSU; replacement is an Apevia SPIRIT600W ATX supply. `docs/RIG6600_RESET_CAUSE_20261122.md`.
- **Skip-range switch `deliver_skip_range`**: landed, redeployed to the three CT100s, inert when off, delivers [0,16], [0,32], [0,250] when on.
- **Baseline for Step 2 input: forward 0.30 / reverse 0.30.** This is the existing recorded baseline (`baselines/baseline_window_thresholds.json`; `distributed_config.json:84-101` tunable 0.30–0.75, default 0.3; `:78` bounds kept for the optimizer). Owner 14:42: approved "WITH the understanding that is a moveable parameter-by ml,self play or some other mechanism in the code". It is a status, not a new ruling.

## 2. Today's rig runs (all: java_lcg, both modes, window 12, anchor/offset 25, midday, 1 trial, pool 25, skip [0,16], slice [2147483648, 2415919104) = 1/16 of 2^32 unless noted)

| Run | Thresholds fwd/rev | Phase 1/2/3/4 | Bidirectional rows | Independence figure* |
|---|---|---|---|---|
| A–D | 0.71 / 0.47 (switch off, on [0,16], [0,32], [0,250]) | 0/0/13/2,995 | 0 | — |
| E | 0.47 / 0.38 | 0/0/34,454/48,791 | 17 | ≈6.3 |
| F | 0.47 / 0.38, neighbouring slice [2415919104, 2684354560) | 0/0/34,419/48,449 | 13 | ≈6.2 |
| G | 0.38 / 0.38 (past cap, owner one-off) | 0/0/326,627/48,791 | 167 | ≈59 |
| H | 0.30 / 0.30 (past cap, owner one-off 14:30) | 4/4/2,368,586/595,775 | **12,156** | ≈5,257 |

*n3 × n4 / seeds searched. Counts measured; independence ASSUMED.

Run H detail: launched 14:32:52, published by 14:38 (~5.5 min). No lease expiries; 17 SLOW_MSG warnings, inbound queue max 8; VM101 ~4.5 GB of 16 GB used; window_optimizer RSS ~745 MB. Rigs after: 8 cards each, 0 fault lines, no workers. Live ledger unchanged. All 12,156 rows variable-skip; forward matches of 12: 4→10,234, 5→1,692, 6→209, 7→20, 8→1; reverse: 4→11,084, 5→1,011, 6→59, 7→2. Generation `gen-20261122T223747461976Z-step1_java_lcg_2147483648`, artifact `3f6a884d6536cbbd`, coverage_id `841b5ba865075c50`.

Evidence (git-ignored, VM101): `~/distributed_prng_analysis/logs/skipsw_session/` — `bundle_thr4738`, `bundle_thr4738n`, `bundle_thr3838`, `bundle_thr3030/survivors.npz`, `receipt_thr3030.json`, `OWNER_OVERRIDE_runG_thr3838.txt`, `OWNER_OVERRIDE_runH_thr3030.txt`, `OWNER_RULING_baseline_3030_20261122.txt`. Run trees `~/skipsw_run_*`, staging `~/skipsw_staging_*`, run blocks `~/skipsw_blocks/{e,f,g,h}/bNN.sh`, threshold ladder `~/skipsw_survey/`.

## 3. Open lead (not a verdict)

Bidirectional overlap is 2–3× the independence figure in four runs (2.7, 2.1, 2.8, 2.3). Agent 2's CPU check on the real window: 2.4× [1.6, 3.4]; also present in 100 other real midday windows. Shuffled/iid/cross control windows were still running at handoff (pid 8917, log `~/tfm_worktrees/pwc-offset/logs/lead_bidir_20261122/controls.log`). Lead stays OPEN; a background model may not close it. Owner 14:08: **"do not fall back into the reversing state mentality"** — seeds are vehicles; only pools scored on unseen draws against k/1000 settle value.

## 4. Next steps, in order

1. **Step 2 readiness** — agent 2 (tmux `tfm:inv`, Opus, works in `~/tfm_worktrees/pwc-offset`) was asked to write `docs/drafts/NOTE_STEP2_READINESS_ON_RUNH_20261122.md` after its controls finish: inputs, command, hosts/GPUs, duration, outputs, governed defects (WATCHER file-exists authority `TODO_CONSOLIDATED.md:91`; Step 2 prints SUCCESS on empty input, `scorer_trial_worker.py:338` MIN_KEEP_COUNT = 10; DIVERGENT-2 survivor JSON; how thresholds reach Step 2 as tunables). The lead reads it in full, then brings the owner a plan.
2. **Owner decision on the cap**: `config_manifests/survivor_volume.cap` is 50,000 per phase; the 0.30/0.30 baseline exceeds it (phase 3 ≈ 2.37M, phase 4 ≈ 596k on 1/16). Currently each run needs his one-off word. Cap file unchanged.
3. **First Step 2 run on run H's 12,156 rows** — only with the owner's go before any GPU use.
4. **Landing, with the owner's yes** (all uncommitted in `~/tfm_worktrees/pwc-offset`): result record for runs E–H + threshold ladder (not yet written), `docs/LEADS.md` entry + `docs/drafts/NOTE_LEAD_BIDIRECTIONAL_EXCESS_20261122.md`, `docs/drafts/NOTE_STEP2_INPUT_AND_ZERO_BIDIRECTIONAL_20261122.md`, `docs/RESULT_SKIP_SWITCH_RIG_RUNS_20261122_ADDENDUM.md` (the landed record cites /tmp paths wiped by the 12:26 Zeus crash), re-saved runbooks `docs/drafts/miner_skip_switch_v1/RUNBOOK_RIG_RUNS_A_B.md` and `RUNBOOK_RIG_RUN_C.md`.
5. Formal Step 1 close-out (G-PROD-SHAPE acceptance, coverage ledger check).

Parked by the owner: multi-trial switched-on search (`PLAN_MULTITRIAL_SWITCHED_SEARCH.md`), per-trial volume gating, AlphaGo/pruning research, parallel trials. Clean-up of run trees/staging is his call.

## 5. Things the next session must know

- VM101 terminal is reached through the Chrome browser on device `337d9ee9-34bf-4c11-b6a3-c487c96374e1` at `http://127.0.0.1:7681`. The other two connected browsers are not VM101 — never act in them.
- Tell the owner before using VM101's graphics card: Zeus crashed at 12:26 when a volume-gate run overlapped with him gaming on VM100.
- Never keep evidence a record cites under `/tmp`.
- `dmesg -n 7` on the rigs is the verbose console level; left as is unless he asks.
- A `Preflight BLOCKED: Missing inputs: ['synthetic_lottery.json']` line appears in the watcher logs of runs G and H; both runs completed. Not investigated.
- Standing rules unchanged: nothing landed without his yes; governed files landed by him by hand; no kill of a live coordinator; single reads only on the rigs; live ledger `/home/michael/miner_staging/` off-limits; agents use Opus, never commit, never touch rigs.
