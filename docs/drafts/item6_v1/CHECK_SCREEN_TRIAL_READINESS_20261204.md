# CHECK · first cheap-screen selfplay trial: readiness, read-only (2026-12-04)

**Status: DRAFT for the lead and the owner. Read-only. No code changed, nothing committed, launched or run on a GPU
or rig. No relay.** Task s95b-screenready (lead brief, 2026-12-04). Base: main `549b73a`, worktree
`/mnt/scratch/tfm_worktrees/s95b`. The main tree `/home/michael/distributed_prng_analysis` is also at `549b73a`
(`git rev-parse`, this session).

Owner words behind this task (verbatim):
- 2026-12-04 11:01: "Lets do what needs to be done to run the self play trial" (task brief).
- 2026-12-03 21:12: "Bayesian for the first run, and wire random in alongside it."
  (`logs/e2e_session/OWNER_RECORD_selfplay_evening_20261203.txt`).
- 2026-12-04 04:02: "# 2 ye #3 yes #4 i agree". #4 is the discovery boundary: discovery reads `[0, 4402)` only
  (`logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:3-13`).
- 2026-12-04 07:03, on the build order: screen trial is in place (3), after runs 1-3 and the rig sync
  ("I want to make 100% certain NOTHING gets ommitted", same file; `docs/TODO_CONSOLIDATED.md:47`).

---

## Prior record

### Searches run (2026-12-04, worktree at `549b73a`, read-only)

```
P='cheap screen\|screen_hits\|screen-config\|screen_config\|step1-objective\|optuna_random_control\|selection_end_max\|4402\|U-34\|second trial'
grep -c "$P" docs/PROJECT_FILE_CATALOG.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md   -> 0, 5, 0, 3
grep -l  "$P" docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
     -> docs/CHAPTER_1_WINDOW_OPTIMIZER.md (:976, sampler table); PROPOSAL_S96B (:13, "second trial" wording, unrelated)
grep -rl "$P" docs/exchange/   -> X-SELFPLAY-DESIGN R2 (request, review), X-RANDOM-SCREEN R1 (request, review),
     X-ITEM7-PLAN R1 request, X-W1-RUNNER R1, X-MINER-SKIP-SWITCH R3 (4402 / skip-switch context)
grep -rl "screen trial\|screen_trial" docs/   -> TODO_CONSOLIDATED.md (:47, :164), ATTACK_s90dx (:26)
grep -n "order (3)" docs/TODO_CONSOLIDATED.md   -> :116 A3, :120 A7, :146 B7, :150 B11, :151 B12, :154 B15, :164 B25, :194 C12
grep -rn "execution-set-nodes localhost" docs/   -> NOTE_SINGLE_CARD_SIEVE_20261124.md and five others (read: the NOTE, STEP1_SEARCH_RECORD_STAGE1 :195-215)
grep -n "U-34\|second trial" docs/drafts/item7_v1/*  -> U34_MINER_SECOND_TRIAL_20261203.md (read in full)
grep -rln "within-day" docs/ ; grep -n "Sort ascending" docs/DAILY3_CONSUMER_CONTRACT_v1.md
```

Also read, as the brief named: `DESIGN_CHEAP_SCREEN_20261123.md` (all), `READY_SCREEN_DUP_DRAW_20261125.md`,
`READY_SCREEN_TEST_BASE_PIN_20261124.md` (heads), `READY_S90D_RANDOM_SCREEN_20261204.md` (open points),
X-SELFPLAY-DESIGN R1 and R2, X-RANDOM-SCREEN R1 and R2 (all), `RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` (page one,
§5, §6.1-6.5, §9), `utils/step1_screen.py`, `utils/step1_sampler.py`, the screen, sampler and CLI parts of
`window_optimizer.py`, `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`, the P0.5 gate in
`miner/dataset_authority.py`, the worker's `main` in `miner/range_miner_worker.py`, `scripts/launch_fleet_manual.sh`
(local-worker lines), `~/skipsw_launch_i.sh` (read only), run I's `params.json` and `volume_gate.log` (read only), the
two owner log files named in the brief.

### Documents that decide, authorise, schedule or record the subject

| Document | What it says | Label |
|---|---|---|
| `docs/TODO_CONSOLIDATED.md:93` (cheap screen row) | Landed `bd5eb56`, default off; no real-draw screen run verified; WATCHER cannot pass `step1_objective`/`screen_config`; GPU launch go not ruled | ALREADY RECORDED |
| `:96` (random sampler row) | Landed `07e018b`; random study never resumed; no GPU or real-draw run | ALREADY RECORDED |
| `:97` (sampler label row) | `step1_trial_history` loses a second arm's rows; compare arms from study files; fresh root and own db per arm | ALREADY RECORDED |
| `:98` (discovery boundary) | Discovery reads `[0, 4402)`; `[3808, 4402)` is development data; "Not enforced in code yet: no discovery play reads real history until a refusal exists" | ALREADY RECORDED; see §2 B-2 |
| `:164` B25 | TODO-SCREEN-2..7 open; "check each before the first screen trial" | ALREADY RECORDED; this file is that check |
| `:47` build order | Screen trial is in order (3), after runs 1-3 and the rig sync | ALREADY RECORDED |
| `DESIGN_CHEAP_SCREEN_20261123.md` §10.2 | TODO-SCREEN-1..7 | ALREADY RECORDED |
| `docs/drafts/item7_v1/U34_MINER_SECOND_TRIAL_20261203.md` | Within one Step 1 run, miner workers do not serve trial 2 without a relaunch | ALREADY RECORDED; its consequence for the screen (§2 B-1) is NEW |
| `docs/drafts/anchor_v1/NOTE_SINGLE_CARD_SIEVE_20261124.md` | A direct `window_optimizer.py` run can use VM101's 3080 Ti alone (`--execution-set-nodes localhost`); estimated one-card cost per window | ALREADY RECORDED (estimates, not measured) |
| Beta X-SELFPLAY-DESIGN R1 Q4 (`:54-57`), R2 Q3 (`:43-45`) | Before discovery reads real history: a verified bounded input; "use a verified eligible contiguous prefix"; the screen loader parses the whole supplied dataset; whole-date cutoffs | ALREADY RECORDED; binds §2 B-2 |
| Beta X-RANDOM-SCREEN R1 Q5 | Fresh checkout, output root and database per arm; leave the warm-start pin absent in both arms | ALREADY RECORDED |
| `docs/DAILY3_CONSUMER_CONTRACT_v1.md:443-447` | Rows sorted by `(date, session)`, so evening is stored **before** midday within a date | ALREADY RECORDED; consequence for `selection_gap` in §2 B-5 |
| `docs/drafts/item7_v1/PLAN_ITEM7_v2_20261201.md:160-184` | Slices A `[4402, 9428)`, B `[9428, 14453)`; WF block 0 `[3808, 4402)` graded three times | ALREADY RECORDED |
| `docs/LEADS.md:863`, `:923`, `:1089` | Leads found on WF block 0 `[3808, 4402)` | ALREADY RECORDED (why the draft keeps the screen off those rows) |

**Labels for what this file raises:** TODO-SCREEN-2..7 statuses: ALREADY RECORDED (status, re-checked on `549b73a`).
B-1 (U-34 applied to the screen; the random arm cannot be chunked): NEW as a consequence of a recorded fact. B-2:
ALREADY RECORDED (TODO :98, Beta). B-3 (GPU go, order): ALREADY RECORDED. B-4 (cap cannot gate sampled trials):
ALREADY RECORDED as U-37 (three-run runbook §9.2). B-5 (`selection_gap 0` lets a block start with a draw made
earlier the same day than the window's last draw): NEW as applied to the screen; the general rule is Beta
X-SELFPLAY-DESIGN R1 Q4 point 1. B-6 (`--deliver-skip-range` unavailable to both arms): NEW. **CHANGES A RULING:
none.**

### Not searched

The host outside the files named, ser8 archives, the private repository, project files outside the repository,
`logs/` beyond the two owner files and run I's stage-4 files, and live study or ledger databases.

---

## Plain summary

**Can the first screen trial run today? Not as the brief imagines it (N windows per arm in one run).**

- **Blocks it (B-1):** the screen needs the RANGE-MINER route, and miner workers exit after every trial (U-34).
  - A Bayesian arm of N windows can still run as N one-trial launches. Each launch resumes the same study, with a
    worker started by hand.
  - **A random arm of N windows cannot run as one study.** A random study is never resumed. So it becomes N separate
    one-trial random studies with N seeds. That is the owner's call (runbook Q2).
- **Blocks it as the record stands (B-2):** TODO :98 says no discovery play reads real history until a refusal
  exists, and no refusal exists in code.
  - The draft proposes two things instead: a verified prefix file of rows `[0, 4402)`, and screen settings that stop
    every selection block at 3808. The owner decides whether that counts as the refusal (runbook Q1).
  - A run on the full dataset would write train/holdout files holding slices A and B
    (`window_optimizer.py:1305-1313`).
- **Not given (B-3):** the GPU go. In the agreed order the trial comes after runs 1-3 and the rig sync.
- **Owner's call (B-4):** the survivor-volume cap cannot gate sampled trials.
- **TODO-SCREEN-2..7:** none blocks a first trial. Each has a stated reason below; -5 is verified only by the first
  trial itself.
- **Hardware:** VM101's 3080 Ti alone, by reading (`--execution-set-nodes localhost`; one local worker). No rig is
  needed. A full direct `window_optimizer.py` miner run with a localhost-only set is not recorded (UNVERIFIED).
- **What it measures:** for each sampled window, its own unlearned top-20 pools' hits on a 600-draw selection block
  after it, against the exact `k_t/1000` null. These are development screen scores on rows the screen picks windows
  by. They are not a counted result and not a measurement of the learning loop.

**UNVERIFIED items: 14** (§8).

---

## 1. TODO-SCREEN-2 to -7 on main `549b73a`

| ID | Item (quoted, `DESIGN_CHEAP_SCREEN_20261123.md:373-378`) | What main does today | Label |
|---|---|---|---|
| **-2** | "The objective is bound to the Optuna study (tag) but not yet to the Step 1 search ledger's search space (Brief II added `window_anchor_domain` there; `utils/step1_search_ledger.py`)" | The study tag is checked at each trial's start (`window_optimizer_integration_final.py:1988-1990`; `utils/step1_screen.py:491-509`). The ledger has no objective or screen field (`grep objective\|screen utils/step1_search_ledger.py`: no hit). A run without `--step1-search-id` runs outside any search (`window_optimizer_integration_final.py:1683-1684`). The random arm refuses `--step1-search-id` anyway (`utils/step1_sampler.py:81-83`) | **DOES NOT BLOCK.** The draft runs both arms with no search id, so no ledger record is made that could misstate the objective. Cost: no ledger coverage credit for these seeds, which a development screen does not need |
| **-3** | "The WF driver has no check that its grade range starts at or after a screen study's `selection_end_max`; the operator passes `--range-start` and `--previously-inspected` (§3)" | Still none: `scripts/diagnostics/e2e_walk_forward.py` has no `selection_end_max` or screen reference; `--range-start` defaults to `auto` (`:414`, `:682`); `--previously-inspected` is operator-supplied (`:439`, `:696-713`) | **DOES NOT BLOCK** the screen trial, because no walk-forward is part of it. It binds the later confirmation step: whoever runs the WF on a screen winner must pass the range and the inspected blocks by hand |
| **-4** | "Variable-mode survivors vote with the base `prng_type`, as Step 6 does; counted per kind in the trial record" | Unchanged: `_hybrid` records vote as `java_lcg` (`utils/step1_screen.py:308-317`), counted in `record_prng_types` (`:353`) | **DOES NOT BLOCK.** This is Step 6's own rule, so the screen measures what Step 6 would vote. Recorded per trial |
| **-5** | "The real miner ingress (`keep_screen_records=True` on a live assembly) has not run: no rig, no GPU. Proven by AST (G-DEFAULT-WIRING) and by reading `miner/step1_ingress.py:219-220` only" | Wiring by reading: `optimize_window` sets `self._step1_screen_on` (`:3772`); with `n_parallel` 1 the trial's coordinator is `self` (`:3676-3677`, `:3680-3681`); the miner branch passes `keep_screen_records=True` when that flag is set (`:2250-2255`); the records are the assembly's constant + variable lists (`:1373-1376`). `ScreenScorer` refuses survivors without records rather than scoring 0 (`window_optimizer.py:334-340`) | **DOES NOT BLOCK; verified only by running.** The first trial is the first live test. If ingress fails, the trial stops with a named error, not a silent 0. The runbook's launch 1 of each arm is a one-trial smoke, read before launch 2 |
| **-6** | "`selection_sessions` default `all` grades both sessions; the counted-session rule for confirmation (midday) is unchanged and lives in the grader declaration" | Default `"all"` (`utils/step1_screen.py:69`); `graded_targets` (`:263-267`) | **DOES NOT BLOCK.** It is a setting. The draft keeps `all`, so 600 graded draws per block. Runbook Q6 |
| **-7** | "`vote_matrix` with `workers` > 1 uses a spawn pool; not run inside a live Step 1 process" | Default `workers` 1 (`:84`); with 1 the pool is never built (`:414-415`) | **DOES NOT BLOCK** with `workers` 1. `screen_hits` votes only the top 20 survivors per trial; the measured cost is about 0.3 s per trial (design §4) |

(-1, the grader pin: the landed grader is sha256 `3ab8ce2a5330fe36…` in this worktree and in the main tree, this
session; `tests/test_step1_screen.py:55-56` pins the same.)

## 2. What else blocks or bears on the first trial

| # | Fact (anchors) | Label |
|---|---|---|
| **B-1** | The screen needs the miner route: `--derived-anchor-domain` refuses any other route (`window_optimizer.py:2113-2128`), and the screen needs it (`:2129-2136`). Each Step 1 miner trial builds a new coordinator. The teardown sends every worker a shutdown frame, and the worker exits on it with no reconnect (U-34 note, items 1-3: `miner/range_miner_coordinator.py:10706-10729`; `miner/range_miner_worker.py:2634-2667`). Nothing in Step 1 relaunches workers (U-34 item 4). The first connect has no retry (`range_miner_worker.py:2279-2280`), so a worker must start after the coordinator listens. **So trial 2 of a run has no worker, and fails at admission after 180 s.** The Bayesian arm can be run as one-trial launches with `--resume-study --study-name` (`window_optimizer_bayesian.py:775-836`). The random arm cannot: `--resume-study` is refused (`utils/step1_sampler.py:79-80`), and a fresh study is always named `window_opt_<unix time>` (`window_optimizer_bayesian.py:772-773`, `:876-879`) | **BLOCKS** an N-window study per arm. Workaround in the runbook: the Bayesian arm as N chained launches; the random arm as N one-trial studies, seeds 1..N (owner Q2). A worker that serves many trials is a launch-path change, Beta before commit |
| **B-2** | No code refuses a read past 4402 (TODO :98). The screen parses every row of the dataset it is given (`utils/step1_screen.py:438-448`). Step 1 writes `train_history.json` and `holdout_history.json` from the whole file (`window_optimizer.py:1305-1313`); on the 18,068-row dataset that is `[0, 14454)` and `[14454, 18068)`, so slices A and B land in the arm's tree. Beta: use "a verified eligible contiguous prefix" (X-SELFPLAY-DESIGN R2 Q3 point 2; R1 Q4 point 1; X-RANDOM-SCREEN R1 Q4) | **BLOCKS as the record stands.** The runbook's prefix file `[0, 4402)` (case 3 of the P0.5 gate, `miner/dataset_authority.py:566-581`) plus `selection_end_max` 3808 and confirmation block `[3808, 4402)` keeps every read inside the boundary. Whether that is the "refusal" TODO :98 asks for is the owner's call (Q1) |
| **B-3** | No GPU go for a screen run (TODO :93, :96). The agreed order puts the trial after runs 1-3 and the rig sync (`:47`). VM101's one card (`distributed_config.json` localhost `gpu_count` 1) is also Steps 1-3 and 5's card in runs 1-3 | **BLOCKS until the owner's go.** The runs must not overlap |
| **B-4** | The survivor-volume gate (cap 50,000 per phase) is an operator script, not code in Step 1 (`grep survivor_volume` outside the gate and tests: no caller). It takes exact values, so it cannot gate sampled trials (U-37, three-run runbook §9.2). Run I's window on the 3080 Ti projected 2,370,136 phase-3 survivors per 2²⁸ (`~/skipsw_run_i/logs/stage4/volume_gate.log`) | **Owner's call** (Q5). Not a code blocker |
| **B-5** | Rows are stored evening before midday within a date (contract `:443-447`; rows 3806-3809, 4400-4403 read this session: evening, midday, evening, midday). With `selection_gap` 0, a window ending on an evening row has its block start at that date's midday row, which was drawn earlier in real time (`utils/step1_screen.py:238`). Beta asked for whole-date cutoffs where stored order allows within-day lookahead (X-SELFPLAY-DESIGN R1 Q4 point 1) | **DOES NOT BLOCK.** `selection_gap` 1 removes it (draft value; Q4). It costs one row when the window ends on midday |
| **B-6** | `--deliver-skip-range` needs a Step 1 search id (`window_optimizer_integration_final.py:1791-1794`), which the random arm refuses. So in both arms the sieve's constant phases use the baseline skip `[0, 16]`, and the sampled `skip_min`/`skip_max` are recorded but not delivered (`window_optimizer.py:1888-1892` help) | **DOES NOT BLOCK.** Same in both arms. Stated so nobody reads a skip effect into the results |

## 3. Every flag and file a screen run needs, CLI to screen code

| Flag / file | Needed because | Path through the code |
|---|---|---|
| `--strategy bayesian` | the only study route; random rides inside it | CLI `window_optimizer.py:1740`; strategy gate `:2067-2071`; Brief II edge `:2121-2122` |
| `--use-range-miner` | Brief II needs it | `:1886`; edge `:2119-2120` |
| `--derived-anchor-domain --anchor-holdout-guard` | the screen needs both | `:1893`, `:1901`; CLI check `:2129-2134`; child check `window_optimizer_integration_final.py:2887-2890`; domain resolved `:3745-3757` |
| `--step1-objective screen_hits` | the objective | `window_optimizer.py:1906`; hop 2 `:2347`; validated `window_optimizer_integration_final.py:2886`; scorer `:3825-3826` (`ScreenScorer`, `window_optimizer.py:319-345`) |
| `--screen-config <file>` | settings and the grader pin | `window_optimizer.py:1921`, `:2135-2136`; loaded `window_optimizer_integration_final.py:2891` (`load_screen_config`, `utils/step1_screen.py:481-489`); plan built `:3763-3774` (`build_screen_plan`, `step1_screen.py:426-471`); the domain is narrowed by `anchor_max` (`:3769-3770`) |
| grader file | named in the settings, sha256-pinned | `load_grader`, `step1_screen.py:118-136` |
| `--lottery-file <prefix file>` | the dataset; frozen by P0.5 | `window_optimizer.py:1749`; `run_start_dataset_gate` `:2286-2298`; the frozen path replaces the argument `:2304` |
| `--n-parallel 1` (default) | Brief II refuses other values | `:2123-2124` |
| `--trials 1` per launch (B-1) | one trial per process | hop 2 `:2316`. With `--resume-study`, `--trials` is the **study total**: a resumed study with `done >= trials` is refused before dispatch (`window_optimizer_integration_final.py:1662-1675`) |
| `--resume-study --study-name window_opt_<t>` | Bayesian arm, launch 2 on | `window_optimizer.py:1787`, `:1791`; `window_optimizer_bayesian.py:775-836`. It resumes only a study with a COMPLETE trial (`:826`); otherwise it starts fresh |
| `--optuna-sampler optuna_random_control --optuna-sampler-seed <s>` | random arm | `window_optimizer.py:1928`, `:1936`; checks `:2140-2159`; swap `window_optimizer_integration_final.py:3790-3801`; seed record checked `:3846` |
| `--execution-set-nodes localhost --worker-pool-size 1` | one local worker (§6) | `window_optimizer.py:1873`, `:2216-2232`; admission clamp in the comment at `:2196-2215` |
| `--staging-dir <abs dir>` | the miner fails closed without it | `:1963`; help text |
| `--max-seeds`, `--seed-start`, `--prng-type java_lcg`, `--test-both-modes` | sieve size and modes, same in both arms | `:1759`, `:1844`, `:1771`, `:1811` |
| not passed: `--step1-search-id`, `--deliver-skip-range`, `--resume-checkpoint`, `--config-file`, warm-start pins, `--enable-pruning` | refused, unusable (B-6) or kept off for symmetry. Without `--enable-pruning` an empty trial scores 0 and is COMPLETE (`window_optimizer.py:335-340`), so the Bayesian chain stays resumable | — |
| `trse_context.json` | absent in a fresh tree, so Step 1 uses default bounds (`window_optimizer_bayesian.py:36-50`). Step 0's file is built from full history; do not copy it in (Beta R2 Q3 point 1) | — |

## 4. Running without WATCHER

WATCHER cannot pass `step1_objective`, `screen_config`, `step1_sampler` or `execution_set_nodes` (TODO :93, :96;
NOTE_SINGLE_CARD §1). The screen is run as a **direct `window_optimizer.py` call**, the form the design assumed
(design §6, "operator-launched"). How:

1. Make one fresh detached git worktree per arm at the landed commit. The Optuna store is under the checkout that
   runs (`window_optimizer_bayesian.py:23`), and the finalizer needs a clean tree (STEP1_SEARCH_RECORD_STAGE1
   :207-208).
2. In it, run `window_optimizer.py` under `nohup` with the flags in §3.
3. Wait for port 5700 (the coordinator binds `0.0.0.0`, `window_optimizer_integration_final.py:2180`). Then start
   one local `miner/range_miner_worker.py` under `nohup`, with `CUDA_VISIBLE_DEVICES=0`. This is the local-worker
   shape of `scripts/launch_fleet_manual.sh:344-351`, without the release barrier: no `--run-nonce`
   (`range_miner_worker.py:3062-3074`).
4. Both exit after the trial. Then the next launch.

The gate12 launcher (`~/skipsw_launch_i.sh`) is not used: its GPU, parity and sentinel gates are about the three
rigs (NOTE_SINGLE_CARD §1). Running without them means no parity or sentinel evidence. That is acceptable for a
development screen and is stated in the runbook.

## 5. What a run reads and writes

**Reads:**
- the prefix file;
- the settings file and the grader;
- `distributed_config.json`, `rig_profiles_config.json`, `dataset_provisioning.json` (if present; used for
  verification targets only, `miner/dataset_authority.py:1307-1321`);
- the Optuna store, on a resume.

**Writes** (all under the arm's tree, staging dir and the worker's output dir):

| File | Writer | Note |
|---|---|---|
| `optuna_studies/window_opt_<t>.db` | `window_optimizer_bayesian.py:772-773`, `:876-879` | **The measurement source**: every trial's value and user attr `step1_screen`; the study attr `step1_objective` (tag) |
| `optimal_window_config.json` | per-trial progress `:306-311`; final hop 2 `window_optimizer.py:1344-1345` | Rewritten each launch. Under random it carries `step1_sampler`; it says complete only after the final write (`:1348-1356`) |
| `window_optimization_results.json` | `optimizer.save_results` `window_optimizer_integration_final.py:3860`; name `window_optimizer.py:1111` | Carries `step1_screen` run record (`:3851`) and the anchor-domain record; rewritten each launch |
| `train_history.json`, `holdout_history.json` | `window_optimizer.py:1305-1313` | From the prefix: `[0, 3521)` and `[3521, 4402)` |
| `prng_analysis.db` `step1_trial_history` | `window_optimizer_bayesian.py:316-337` | Run id `step1_java_lcg_<seed_start>`, `INSERT OR IGNORE`: rows from later launches with the same trial number are dropped (TODO :97). **Not a comparison source** |
| `results/window_opt_*_t<n>.json` | `window_optimizer_integration_final.py:2428-2592` (CWD-relative) | Random arm: every launch is trial 0, so each overwrites the last; copied out per launch |
| D3.5 generation and NPZ symlinks; run provenance | finalizer; `write_run_provenance` | One generation per launch, chained to the last in the same tree (Beta X-RANDOM-SCREEN R1 Q5). Disk use per generation UNVERIFIED |
| staging dir, worker output `/dev/shm/prng/miner` | coordinator; `range_miner_worker.py:1497-1507` | Fresh staging dir per arm |

## 6. Cost and hardware

- **Sieve work per window:** one Step 1 miner trial over `max_seeds` seeds. In both modes that is four phases:
  forward and reverse, constant and hybrid. The screen adds about 0.3 s (`screen_hits`, design §4, measured on
  synthetic draws).
- **3080 Ti kernel times**, run I's window, from its volume gate (measured):
  - phase 1, 2²⁶ seeds: 3.3 s;
  - phase 3 (hybrid forward), 2²⁶ seeds: 9.4 s;
  - phase 4, 2²⁸ seeds: 14.4 s.
- **Per-window estimate on that one card** (NOTE_SINGLE_CARD, not measured):
  - 2²⁶ seeds: about 65 s;
  - 2²⁸ seeds: about 200-240 s.
- **Per-launch overhead** (process start, P0.5 gate, kernel compile, worker admission, finalizer): UNVERIFIED. B-1
  makes every window pay it.
- **So N windows per arm** cost N × (65 s + overhead) at 2²⁶, and the trial costs twice that. For N = 30 that is
  roughly 1-2 hours per arm (UNVERIFIED).
- **Hardware: Zeus VM101's 3080 Ti only.**
  - The localhost set clamps admission to 1 (NOTE_SINGLE_CARD §1).
  - The P0.5 gate verifies the local node only (`miner/dataset_authority.py:1309-1316`).
  - The engine has run on this card alone (D6 smoke, `b08c2c5`, NOTE_SINGLE_CARD prior record).
  - A full direct run of this form is not on record (UNVERIFIED).
- **Rigs are not recommended.** B-1 would mean relaunching and releasing 24 rig workers for every window. The rigs
  are powered down (three-run runbook page one).

## 7. Result files and the measurement they give

From each arm's study file(s), per COMPLETE trial, `user_attrs["step1_screen"]` (`utils/step1_screen.py:349-356`):
- `selection_block` `[s0, s1)`, `graded_draws`, `survivors`, `voters`, `pool_size` 20;
- `hits`, `expected_hits` = Σ `k_t`/1000 (with `k_t` distinct), `p_hits_exact`, `screen_hits` = −log10 p;
- `record_prng_types`, `seconds`, `tag`, `mode: development`.

The window comes from the trial params and the anchor-domain attrs.

**The measurement:** for each sampled window, whether its own unlearned top-20 pools hit its 600-draw selection block
more often than `k_t/1000`. Per arm this gives:
- the distribution of `screen_hits`;
- the best value against the null for the best of N (design §7: N = 30 gives a median best of about 1.6 and a 95th
  percentile of about 2.8; interpolated from that table, UNVERIFIED);
- the pooled hits over expected hits. This is not independent across trials, because blocks overlap.

The arm comparison asks whether TPE finds higher-screen windows than uniform sampling on the same budget. It is
development evidence about the search. The blocks are inspected rows: they are spent for independent confirmation
of whatever this search picks (Beta X-SELFPLAY-DESIGN R1 Q4, "every block that feeds reward ... is spent").

## 8. UNVERIFIED (14)

1. A full direct `window_optimizer.py` miner run with `--execution-set-nodes localhost` on VM101 (none on record).
2. Per-launch overhead (§6).
3. Per-window time on one card (the NOTE's 65 s and 200-240 s are estimates).
4. That launch k+1 with `--resume-study --study-name` and the derived domain and screen accepts the study (by
   reading: yes, `window_optimizer_bayesian.py:826-836` and `step1_screen.py:503-509`; not run).
5. That a worker started with no `--run-nonce` registers inside the 180 s admission window when started after the bind.
6. That `keep_screen_records` delivers records on a live assembly (TODO-SCREEN-5).
7. Survivor counts and staging bytes per sampled trial in both modes (U-36).
8. Disk use of one D3.5 generation per launch.
9. Whether the sieve's empty-survivor trial on the miner route finishes COMPLETE with value 0 (by reading,
   `window_optimizer.py:335-340`; not run).
10. Whether VM101's card is free when the trial runs (it is shared with runs 1-3).
11. That Rule A with no `trse_context.json` leaves the window-size bounds at 6-50 (by reading,
    `window_optimizer_bayesian.py:36-50`; not traced into Rule A).
12. Peak RSS of the screen's ranking on a large hybrid survivor list (the design measured 578 MiB at 12,156 survivors).
13. Best-of-N null values for N = 30 (interpolated from design §7).
14. That the prefix file's date/session map passes R26 and the P0.5 count. By reading yes (no duplicates in the
    source; `count_records`), and a masked copy passed `build_screen_plan` this session. Not run through the gate.
