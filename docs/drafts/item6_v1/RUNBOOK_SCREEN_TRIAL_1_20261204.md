# RUNBOOK - cheap-screen selfplay trial 1: a Bayesian arm, then a random control arm - 2026-12-04 (final, for the owner's go)

**Status: RUN 2026-12-04 (both arms, 30 of 30 launches each; development data, not a counted result, no verdict). Corrected after the run in section 0a.** The status line before the run read: "FINAL FOR THE OWNER'S GO. PREPARED, NOT LAUNCHED. Nothing here has been run." Finalised by the lead (section 0) from the draft written read-only by agent s95b in worktree
`/mnt/scratch/tfm_worktrees/s95b` at main `549b73a`. The settings file next to it,
`screen_cfg_trial1_DRAFT.json`, is a draft too. Its values wait for the owner's answers in §10.

Companion check: `CHECK_SCREEN_TRIAL_READINESS_20261204.md` (same folder). It has the flag trace, what the run
reads and writes, the TODO-SCREEN statuses and 14 UNVERIFIED points. This runbook does not repeat them; it cites them
as "check §n".

**Every launch is the owner's own act** (CLAUDE.md §1 rule 3). Every GPU step is marked `[GPU]`; tell the owner
before it. Commands use `nohup`, never `tmux`. Read logs; never `tail -f`.

## 0. Finalised by the lead, 2026-12-04 afternoon

The draft's text stands except where this section or a line marked `[final]` says otherwise.

- **Order.** This trial goes before run 1 (owner 12:05, item 1 of the lead's numbered list: "#1 yes").
  It uses VM101's card, which run 1 also uses, so the two never overlap.
- **Arms.** Bayesian first, then the random control (owner 11:58: "I meant to write both Bayesian and
  random as both were coded. But we can run anyway you want."). Section 10 Q2 and Q9 are settled by that.
- **Boundary.** It is now code, not a procedure: `utils/discovery_boundary.py` refuses any screen run on
  a history the committed `configs/discovery_boundary.json` does not name, and any history longer than
  4402 rows. Section 10 Q1 is settled by it. The trial cannot start until that code has landed (P01).
- **P03** uses the landed tool `scripts/make_discovery_prefix.py`. Its output must have sha256
  `a682d322e6f01864b3dd1502d3ee914aa22c7005d0938316d908d0f6e83f77d6` (4402 rows); the tool refuses
  otherwise.
- **Settings.** The lead fixes the draft's values (owner 11:58, "we can run anyway you want"): N 30 per
  arm, pool size 20, 600-row blocks, `selection_gap` 1, both sessions graded, selection ends by 3808,
  `[3808, 4402)` held back, `max_seeds` 2^26, both modes, VM101's card only, objective `screen_hits`,
  results reported only. The settings file lands as `screen_cfg_trial1.json.txt` (a `.json` name is
  git-ignored); P02 copies it.
- **Still the owner's, before any launch:** (1) his word on the survivor-cap one-off for this development
  trial (section 10 Q5: sampled trials cannot be gated by the 50,000 cap); (2) his GPU go, once per arm.
- **Resume under the boundary.** The Bayesian arm resumes one study across 30 launches. The study tag now
  carries the dataset and boundary-file sha256, the same in every launch, so the resume check passes; a
  study made on another file is refused.

## 0a. Corrections after the run, 2026-12-04 evening (documents task s97d)

The trial ran on 2026-12-04 (to-do row B38; evidence `screen_trial1_evidence/arm1_final.txt`,
`arm2_final.txt`, copied from VM101 `/home/michael/tfm_worktrees/_read/s91/`). Four things in this runbook
were wrong or missing. They are corrected in place below, each marked `[corrected 2026-12-04]`.

1. **Two git-ignored files a fresh worktree lacks (P04).** `git worktree add` does not create
   `optuna_studies/` (git-ignored, `.gitignore:116-117`, `:153`) or `schemas/field_mappings.json`
   (git-ignored, `.gitignore:41`). Without `optuna_studies/` the Optuna store cannot open its database
   ("unable to open database file"; `READY_S90D_RANDOM_SCREEN_20261204.md:135-137`). Without
   `schemas/field_mappings.json`, launch 1 of the Bayesian arm printed a traceback from
   `core/results_manager.py` `_load_schema` and skipped the new-format results file; that launch still
   finished (`~/screen1_bayes_20261204/logs/screen/launch_001/optimizer.out`, the "New results format
   failed" lines). P04 now makes both. To-do row B40.
2. **`PRNG_FLUSH_EVERY=1` (P06).** Launch 6 of the Bayesian arm (4 survivors) stopped in the D3.5
   finalizer with `PublicationError`: the `[S149]` per-trial checkpoint (`window_optimizer_bayesian.py:232-300`)
   had written `bidirectional_survivors_all.npz` as a regular file where the finalizer expects its
   compatibility symlink (`utils/run_finalizer.py:1406-1412`). Launches 7-30 and the whole random arm ran
   with `PRNG_FLUSH_EVERY=1` and did not stop that way (`screen1_bayes_rest2.sh:2`, `screen1_random.sh:2`,
   in `/home/michael/tfm_worktrees/_read/s91/`). Why the setting avoids it was not traced by this task
   (UNVERIFIED). The setting is a work-around for this trial only; the fix is code (to-do row B39,
   Beta before commit).
3. **Measured time per launch.** 23 to 178 s per launch, median 33 s, mostly about 30 s (Bayesian arm 23-178 s,
   random arm 23-93 s; `t_end` minus `t_start` of each launch, the "secs" lines of the two evidence files).
4. **The staging-empty check never printed (P04).** `ls -A $SB $SR` on two folders prints a `folder:`
   header for each, so its output is never empty and `test -z` never passes. P04 now counts each folder
   with `wc -l`.

Not changed here: the operator scripts that ran the arms used a `one_launch` from
`/home/michael/tfm_worktrees/_read/s91/screen1_funcs.sh` (sha256 5b69b3ec) that differs from P06 by four
lines: it writes `t_start` and `t_end`, prints the seconds, and stops waiting for the coordinator if the
optimizer process has already exited. Section 11's "that `one_launch` works as written (never run)" stays:
P06 as written here was not run byte for byte.

---

## Prior record

**Searches run:** the searches in the check's Prior record (same session, same commit), plus
`git check-ignore -v` on the output paths and on the settings file, and a CPU-only `build_screen_plan` call on a
copy of rows `[0, 4402)` with every draw value replaced by 0 (no outcome read; the file was deleted after).

**Documents that decide, authorise, schedule or record this subject:**
- TODO rows `docs/TODO_CONSOLIDATED.md:93` (screen), `:96` (random sampler), `:97` (trial-history label),
  `:98` (discovery boundary), `:164` B25, `:47` (order).
- `DESIGN_CHEAP_SCREEN_20261123.md` §1-§7.
- Beta X-SELFPLAY-DESIGN R1 Q4 and R2 Q3; Beta X-RANDOM-SCREEN R1 Q5 and R2.
- `U34_MINER_SECOND_TRIAL_20261203.md`; `NOTE_SINGLE_CARD_SIEVE_20261124.md`.
- `PLAN_ITEM7_v2_20261201.md:160-184`.
- Owner rulings: 2026-12-03 21:12; 2026-12-04 04:02, 07:03, 11:01.
- Labels for each item: check, Prior record.

**What this runbook adds, labelled:**
- The two-arm launch form under U-34 (N chained Bayesian launches; N one-trial random studies): **NEW**.
- The prefix file `[0, 4402)` as the boundary for this trial: **NEW** as a procedure. It applies a Beta suggestion
  and a recorded owner ruling.
- The selection region `[0, 3808)` with `[3808, 4402)` held back: **NEW** values inside a recorded boundary.
- `selection_gap` 1: **NEW**, from Beta R1 Q4 point 1.

**CHANGES A RULING: none.** Where a choice is the owner's, it is in §10.

**Not searched:** the host outside the named files, ser8 archives, the private repository, project files outside
the repository, live databases.

---

## Before you launch (one page)

### What this trial measures

- For each window the search samples, the trial measures how its **own unlearned top-20 pools** score on a 600-draw
  **selection block** right after the window:
  - hits against the exact `k_t/1000` null, as −log10 p;
  - `k_t` is the number of distinct values in the pool.
- Each arm gives a set of these screen scores. The comparison asks whether TPE finds higher-screen windows than
  uniform random sampling on the same budget.
- **It is development data on rows the search itself chose windows by.** It is not a counted result. It is not a
  measurement of the learning loop. It makes no claim about hit rate on draws the search never saw.
- **It is not judged by whether a "true seed" is found.**
- Confirming a winner is a later, separate step on held-back rows, with its own declaration and go. It is not
  in this runbook.

### The two arms (one after the other, never at the same time)

| Arm | Sampler | Form under U-34 (check §2 B-1) | Tree, database, study |
|---|---|---|---|
| 1, first | `optuna_bayesian` (TPE, default; first 3 trials random startup [final: n_initial=3, Beta X-DISCOVERY-BOUNDARY R1 Finding 2], `window_optimizer.py:457`, `:468`) | N one-trial launches. Launch 1 makes the study; launches 2..N resume it by name with `--trials k` | `$TB`; its own `prng_analysis.db`; one study `window_opt_<t>` |
| 2, second | `--optuna-sampler optuna_random_control --optuna-sampler-seed <s>` | N one-trial launches, **each a fresh random study**, seed `S0 + k` (a random study is never resumed) | `$TR`; its own `prng_analysis.db`; N studies |

Everything else is identical in both arms:
- the prefix dataset, the settings file and its sha256, the grader;
- `max_seeds`, `seed_start`, modes and N.

### Stop before launch if any holds

- `[final]` No owner GPU go for the arm about to start.
- `[final]` The owner's word on the survivor-cap one-off (section 10 Q5) is not given.
- VM101 card busy: a compute process other than the display allowlist.
- Port 5700 in use, or a miner worker already running.
- `$X`, `$TB` or `$TR` already present.
- The prefix check (P03) or the plan check (P05) fails.
- The tree is not clean after P04.
- `[final]` `$MAIN` does not hold the discovery-boundary landing (P01 checks it).

### The owner's choices (all in §10, each with a recommendation)

1. The boundary form.
2. The random-arm form.
3. N.
4. The selection settings.
5. Seeds, modes and the cap.
6. Graded sessions.
7. Hardware.
8. The objective.
9. Which comparison is "the first run".
10. The GPU go.
11. Where results go.

---

## 1. Data: the boundary, the regions, the window bounds

| Region (combined row index of the canonical dataset) | Role | Why |
|---|---|---|
| `[0, 4402)` | **The only rows the run is given**: a prefix file of these rows | Owner 04:02 "#4 i agree" (discovery reads `[0, 4402)` only); Beta R2 Q3 point 2 ("a verified eligible contiguous prefix"). 4401 = 2007-06-12 midday, 4402 = 2007-06-13 evening: a whole-date cut (read this session) |
| `[0, 3207)` | **Sieve windows.** With the settings below, the latest window ends at combined row 3206 for every session option and window size (plan check this session: both sessions w 6/12/50 → anchor max 3201/3195/3157; midday → 1078/1072/1034 filtered; evening → 2117/2111/2073 filtered) | The anchor domain is narrowed so each window's block fits (`utils/step1_screen.py:226-233`); never clamped |
| `[7, 3808)` | **Selection blocks.** Each trial's own block: `[last + 2, last + 602)`, 600 rows, both sessions graded | `selection_draws` 600 (the WF block length, design §1), `selection_gap` 1 (§10 Q4) |
| `[3808, 4402)` | **Held back** (declared as the confirmation block; the screen refuses to read it) | WF block 0, already graded three times and holding recorded leads (`docs/LEADS.md:863`, `:923`, `:1089`; PLAN_ITEM7_v2 :169). Keeping it out of selection keeps the screen off rows already used for leads |
| `[4402, 18068)` | **Not given to the run at all** | Slices A and B of the item 7 gate and the old holdout |

The Step 1 train/holdout split on the prefix is `int(4402 × 0.8)` = 3521 (`window_optimizer.py:721-723`). The
holdout guard caps windows to end before 3521. The screen's own limit, 3206, is tighter, so the guard does not bind.
Step 1 writes `train_history.json` `[0, 3521)` and `holdout_history.json` `[3521, 4402)`, both inside the boundary.

## 2. The settings file (`screen_cfg_trial1_DRAFT.json`)

```json
{"schema": "tfm.step1_screen.v1",
 "grader_path": "/home/michael/screen1_inputs/e2e_grader.py",
 "grader_sha256": "3ab8ce2a5330fe36ae638e8bf2915e23bdce08bcefc0221eb47e21177fc8f341",
 "pool_size": 20, "selection_draws": 600, "selection_gap": 1, "selection_sessions": "all",
 "selection_end_max": 3808, "confirmation_blocks": [[3808, 4402]], "mode": "development"}
```

- **Name.** The code takes any path through `--screen-config` (`window_optimizer.py:1921`). Unknown keys are refused
  (`utils/step1_screen.py:141-142`), so a JSON comment or a `"_status"` key would be refused. The file name carries
  DRAFT instead. The run uses a copy named `screen_cfg_trial1.json` in `$X`.
- **Not tracked by default.** `.gitignore:41` (`*.json`) matches the file, so landing it needs `git add -f`
  (checked: `git check-ignore -v`).
- **Keys left at their defaults** (`SCREEN_DEFAULTS`, `utils/step1_screen.py:62-86`):
  - run H's A0 ranking (`forward_match_rate + reverse_match_rate`, ties `seed_asc`);
  - `prng_type` `java_lcg`, `mod` and `draw_space` 1000, `default_skip` 0;
  - `workers` 1;
  - the rank-test keys, which `screen_hits` does not use.
- **Checked this session (CPU):**
  - `resolve_settings` accepts it. The resolved-settings sha256 starts `81ee49e620b5c7af`. It becomes the study tag
    `screen_hits:<sha>` (`:185-186`). File sha256 starts `3a272a60f2c9061c`.
  - With these values and the repo's grader path, `build_screen_plan` on the masked prefix gave `selection_end_max`
    3808, confirmation `[(3808, 4402)]` and the anchor limits in §1.
  - `selection_end_max` 4402 on the prefix is impossible: a confirmation block must lie inside the file, and
    `[4402, 4402)` is refused (`:458-461`).
- **The grader path** points to a copy in `$X`, so both arms resolve the same settings sha256, even if the main tree
  moves. The sha256 pin refuses any other file (`:118-136`).

## 3. Names

```bash
D="<YYYYMMDD of the trial>"     # the owner types the date
MAIN=/home/michael/distributed_prng_analysis
COMMIT=$(git -C $MAIN rev-parse HEAD); echo "$COMMIT"    # must contain 07e018b: git -C $MAIN merge-base --is-ancestor 07e018b $COMMIT && echo ok
X=/home/michael/screen1_inputs                            # prefix, settings, grader copy (new; fixed name, the settings file names it)
TB=/home/michael/screen1_bayes_${D};  SB=/home/michael/screen1_bayes_staging_${D}
TR=/home/michael/screen1_random_${D}; SR=/home/michael/screen1_random_staging_${D}
PREFIX=$X/tfm_discovery_prefix_0_4402.json
CFG=$X/screen_cfg_trial1.json
N=30                       # §10 Q3
MAXSEEDS=67108864          # 2^26, §10 Q5
SEEDSTART=0                # §10 Q5
MODES=--test-both-modes    # §10 Q5; empty string for constant only
S0=1000                    # random arm seeds S0+1 .. S0+N, §10 Q2
```

The prefix name deliberately matches neither `daily3.json` nor the version grammar
`daily3-<stamp>Z-<digest12>.json` (`miner/dataset_authority.py:77-79`). So P0.5 freezes it as "any other dataset", on
its own path and digest (`:566-581`).

## 4. Common blocks

### P01 Preconditions (read-only)

```bash
source ~/venvs/torch/bin/activate
git -C $MAIN merge-base --is-ancestor 07e018b $COMMIT && echo "commit has the random sampler" || echo "STOP"
git -C $MAIN ls-files --error-unmatch utils/discovery_boundary.py configs/discovery_boundary.json scripts/make_discovery_prefix.py >/dev/null && echo "boundary code is on main" || echo "STOP: boundary not landed"   # [final]
test ! -e $X && test ! -e $TB && test ! -e $TR && echo "names free" || echo "STOP: a name exists"
ss -ltn | grep -q ':5700 ' && echo "STOP: port 5700 in use" || echo "5700 free"
pgrep -af "[r]ange_miner_worker|[w]indow_optimizer|[w]atcher_agent" || echo "no TFM process"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv    # only the display allowlist; anything else: STOP
ls /dev/shm/prng/miner 2>/dev/null | head    # leftovers from earlier runs: list them and tell the owner; do not delete unasked
(cd $MAIN && python3 -c "from agents.safety.kill_switch import KillSwitch as K; p=K().halt_file_path; import os; print(p, 'PRESENT: STOP' if os.path.exists(p) else 'absent')") || echo "halt check did not run"
```

### P02 Inputs: grader copy and settings (writes only `$X`)

```bash
mkdir -p $X
cp -p $MAIN/scripts/diagnostics/e2e_grader.py $X/e2e_grader.py
echo "3ab8ce2a5330fe36ae638e8bf2915e23bdce08bcefc0221eb47e21177fc8f341  $X/e2e_grader.py" | sha256sum -c -
cp -p $MAIN/docs/drafts/item6_v1/screen_cfg_trial1.json.txt $CFG   # [final] the landed copy; values fixed in section 0
sha256sum $CFG | tee $X/screen_cfg_trial1.sha256
chmod 444 $X/e2e_grader.py $CFG
```

### P03 The prefix file (writes only `$PREFIX`; prints no draw value) `[final]`

```bash
cd $MAIN && python3 scripts/make_discovery_prefix.py "$PREFIX"
sha256sum $PREFIX | tee $X/prefix.sha256   # must start a682d322e6f01864
```

The tool cuts rows `[0, 4402)` of the current canonical history, checks the boundary rows by date and
session, and refuses unless the bytes are the ones `configs/discovery_boundary.json` names. It never
overwrites and refuses an output folder inside a git work tree (`$X` is not one). This replaces the draft's
inline script; the bytes and the sha256 are the same.

### P04 The two arm trees (writes `$TB`, `$TR`, `$SB`, `$SR` and git's worktree record)

```bash
for T in $TB $TR; do
  git -C $MAIN worktree add --detach $T $COMMIT
  mkdir -p $T/logs/screen
  # [corrected 2026-12-04] two git-ignored items a fresh worktree lacks (section 0a item 1)
  mkdir -p $T/optuna_studies
  mkdir -p $T/schemas && cp -p $MAIN/schemas/field_mappings.json $T/schemas/
  cmp $MAIN/schemas/field_mappings.json $T/schemas/field_mappings.json && echo "$T field_mappings ok" || echo "STOP: $T field_mappings"
  test ! -e $T/trse_context.json && echo "$T: no trse_context.json (default bounds; do not copy Step 0's)"
  (cd $T && test -z "$(git status --porcelain)" && echo "$T CLEAN") || echo "STOP: $T not clean"
done
# [corrected 2026-12-04] count each folder; `ls -A` on two folders prints headers and was never empty (section 0a item 4)
mkdir -p $SB $SR
for S in $SB $SR; do
  test "$(ls -A $S | wc -l)" -eq 0 && echo "$S staging empty" || echo "STOP: $S not empty"
done
```

Why a git worktree per arm:
- The Optuna store is under the checkout that runs (`window_optimizer_bayesian.py:23`).
- `prng_analysis.db`, `results/` and the outputs are relative to the working folder.
- The finalizer refuses a dirty tree.
- Beta X-RANDOM-SCREEN R1 Q5 asks for a fresh root and database per arm.

The prefix, settings and grader stay in `$X`, outside both trees.

### P05 Plan check, CPU only (no GPU, no study, no sieve)

```bash
cd $TB && python3 - "$PREFIX" "$CFG" <<'EOF'
import json, sys
from utils.step1_screen import build_screen_plan
from window_optimizer import step1_holdout_split_point
pre, cfg = sys.argv[1], json.load(open(sys.argv[2]))
opts = [["midday", "evening"], ["midday"], ["evening"]]
p = build_screen_plan("screen_hits", cfg, pre, opts, split_point_fn=step1_holdout_split_point)
r = p.run_record(); print("tag", r["tag"]); print("end_max", r["selection_end_max"], "conf", r["confirmation_blocks"])
assert r["selection_end_max"] == 3808 and r["confirmation_blocks"] == [[3808, 4402]]
for o in opts:
    for w in (6, 12, 50):
        a = p.anchor_max(w, o); s0, s1 = p.selection_block(a, w, o)
        assert s1 <= 3808, (o, w, s1); print(o, w, "anchor_max", a, "block", (s0, s1))
print("P05 PASS")
EOF
```

Expected: the tag is `screen_hits:81ee49e620b5c7af…`, provided the settings were not changed. The anchor limits are
those in §1. The plan holds the prefix's draw values in memory but grades nothing.

### P06 The launch function (defined once per shell; running it is the owner's act)

```bash
# one_launch <tree> <staging> <k> <extra flags...>   [GPU]
one_launch () {
  local T=$1 S=$2 K=$3; shift 3
  local L=$T/logs/screen/launch_$(printf %03d $K)
  mkdir -p $L
  ss -ltn | grep -q ':5700 ' && { echo "STOP: 5700 busy before launch $K"; return 1; }
  # [corrected 2026-12-04] PRNG_FLUSH_EVERY=1: without it launch 6 of the Bayesian arm stopped with
  # PublicationError (S149 checkpoint over the finalizer's symlink; section 0a item 2, to-do row B39)
  ( cd $T && nohup env PYTHONPATH=. PRNG_FLUSH_EVERY=1 python3 -u window_optimizer.py \
      --strategy bayesian --lottery-file $PREFIX --trials $K \
      --max-seeds $MAXSEEDS --seed-start $SEEDSTART --prng-type java_lcg $MODES \
      --use-range-miner --execution-set-nodes localhost --worker-pool-size 1 \
      --staging-dir $S \
      --derived-anchor-domain --anchor-holdout-guard \
      --step1-objective screen_hits --screen-config $CFG \
      "$@" > $L/optimizer.out 2>&1 & echo $! > $L/optimizer.pid )
  for i in $(seq 1 300); do ss -ltn | grep -q ':5700 ' && break; sleep 1; done
  ss -ltn | grep -q ':5700 ' || { echo "STOP: coordinator never bound (launch $K); read $L/optimizer.out"; return 1; }
  ( cd $T && CUDA_VISIBLE_DEVICES=0 CUPY_CACHE_DIR=/tmp/cupy_cache_screen1_gpu0 PYTHONPATH=$T \
      nohup python3 $T/miner/range_miner_worker.py --host 127.0.0.1 --port 5700 --gpu-id 0 --device-index 0 \
      > $L/worker.log 2>&1 < /dev/null & echo $! > $L/worker.pid )
  wait_pid $(cat $L/optimizer.pid); echo "optimizer exit: see $L/optimizer.out"
  for f in optimal_window_config.json window_optimization_results.json train_history.json holdout_history.json; do
    cp -p $T/$f $L/ 2>/dev/null; done
  cp -rp $T/results $L/results 2>/dev/null
  /bin/grep -n "Optuna study:\|RESUMING study\|Completed:\|starting fresh\|STEP1 SCREEN\|STEP1 SAMPLER\|Traceback\|Error" $L/optimizer.out | tail -20
}
wait_pid () { while kill -0 "$1" 2>/dev/null; do sleep 5; done; }
```

Why each part:
- **`--trials $K`.** Under `--resume-study`, `--trials` is the study's total, and a study that already has `K`
  COMPLETE trials is refused before dispatch (`window_optimizer_integration_final.py:1662-1675`). Launch K therefore
  runs exactly one trial.
- **The worker is started after the bind.** Its first connect does not retry (`range_miner_worker.py:2279-2280`).
  With no `--run-nonce` there is no release barrier (`:3062-3074`). The flags are the local-worker shape of
  `scripts/launch_fleet_manual.sh:344-351`. Identity `zeus-ubuntu-vm:gpu0` must match the set
  (`rig_profiles_config.json`).
- **The worker exits after the trial's shutdown frame** (U-34), so each launch starts its own worker.
- **Not passed:**
  - `--enable-pruning`, so an empty trial scores 0 and stays COMPLETE (check §3);
  - `--step1-search-id` and `--deliver-skip-range` (check §2 B-6);
  - warm-start pins (Beta X-RANDOM-SCREEN R1 Q5: absent in both arms).
- **Copied per launch.** `optimal_window_config.json`, `window_optimization_results.json` and `results/` are
  rewritten each launch. The study file is the measurement source and is not copied.
- **This function is a draft operator script for a development run.** It is not repo code and not a counted launch
  path. It has not been run (UNVERIFIED, check §8 items 1, 2, 5).

## 5. Arm 1: Bayesian `[GPU]`

**A1.1 Launch 1, the smoke.** The owner's go first.
```bash
one_launch $TB $SB 1
STUDY=$(sed -n 's#.*Optuna study: optuna_studies/\(window_opt_[0-9]*\)\.db.*#\1#p' $TB/logs/screen/launch_001/optimizer.out | tail -1); echo "STUDY=$STUDY"
```

**Read before launch 2** (stop if any fails):
- `[STEP1 SCREEN] objective screen_hits ON (DEVELOPMENT)` is printed. Its `selection_end_max` is 3808, its
- `[final]` `[DISCOVERY BOUNDARY] screen run inside [0, 4402)` is printed, with `end_exclusive` 4402 and
  the prefix's `dataset_sha256`. If the run is refused here instead, stop: do not work around it.
  confirmation blocks are `[[3808, 4402]]` and its `dataset_sha256` equals `$X/prefix.sha256`.
- `[P0.5] dataset FROZEN` names `$PREFIX`. `[EXEC-SET]` names one local node.
- The study has 1 COMPLETE trial with user attr `step1_screen` (R1 below). Its `survivors` is above 0, or the trial
  shows 0 survivors with value 0.
- No `screen: trial … has N survivors but no records reached the scorer`. That line would mean TODO-SCREEN-5 failed.
- The worker log ends with an explicit shutdown and exit, not an admission timeout.
- Wall time of the launch, and peak RSS of the optimizer if logged. Tell the owner the time per launch before going
  on (check §6). [corrected 2026-12-04] Measured in trial 1: 23 to 178 s per launch, median 33 s, mostly about 30 s
  (section 0a item 3).

**A1.2 Launches 2..N** (one after the other):
```bash
for K in $(seq 2 $N); do
  one_launch $TB $SB $K --resume-study --study-name $STUDY || break
  /bin/grep -q "RESUMING study: $STUDY" $TB/logs/screen/launch_$(printf %03d $K)/optimizer.out \
    || { echo "STOP: launch $K did not resume $STUDY"; break; }
done
```

A named resume needs at least one COMPLETE trial. Otherwise it starts a fresh study (`window_optimizer_bayesian.py:826`,
`:844`), and the loop stops on the grep.

## 6. Arm 2: random control `[GPU]` (after arm 1 has ended)

```bash
for K in $(seq 1 $N); do
  one_launch $TR $SR 1 --optuna-sampler optuna_random_control --optuna-sampler-seed $((S0 + K)) || break
  mv $TR/logs/screen/launch_001 $TR/logs/screen/rand_$(printf %03d $K)
  /bin/grep -q "STEP1 SAMPLER\] optuna_random_control ON (seed $((S0 + K)))" $TR/logs/screen/rand_$(printf %03d $K)/optimizer.out \
    || { echo "STOP: random launch $K did not run the random sampler"; break; }
done
```

- Every launch is `--trials 1` in a fresh study `window_opt_<t>`. A random study cannot be resumed
  (`utils/step1_sampler.py:79-80`), and the store refuses to resume a tagged random study by name
  (`window_optimizer_bayesian.py:800-813`).
- Launch 1 is the smoke: apply A1.1's read before going on.
- `--optuna-sampler` defaults to off, so a slip that drops the flag runs TPE. The grep catches it.

## 7. Reading the result (CPU, read-only)

**R1. Per-trial table from each arm's study files.** The SQL reads Optuna's own tables (Optuna 4.4.0 schema,
UNVERIFIED by this draft) in read-only, immutable mode:
```bash
for T in $TB $TR; do
python3 - "$T" <<'EOF'
import glob, json, sqlite3, sys, statistics
T = sys.argv[1]; rows = []
for db in sorted(glob.glob(f"{T}/optuna_studies/window_opt_*.db")):
    con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    for tid, num, state in con.execute("SELECT trial_id, number, state FROM trials"):
        ua = dict(con.execute("SELECT key, value_json FROM trial_user_attributes WHERE trial_id=?", (tid,)).fetchall())
        pr = dict(con.execute("SELECT param_name, param_value FROM trial_params WHERE trial_id=?", (tid,)).fetchall())
        s = json.loads(ua["step1_screen"]) if "step1_screen" in ua else None
        rows.append((db.split("/")[-1], num, state, pr, s))
    con.close()
done = [r for r in rows if r[4] is not None]
print(T, "trials", len(rows), "with screen record", len(done), "states", sorted({r[2] for r in rows}))
for db, num, st, pr, s in done:
    print(db, num, s["selection_block"], "surv", s["survivors"], "hits", s["hits"],
          "exp", round(s["expected_hits"], 2), "p", f'{s["p_hits_exact"]:.3g}', "screen_hits", round(s["screen_hits"], 3))
v = [s["screen_hits"] for *_, s in done]
if v:
    H = sum(s["hits"] for *_, s in done); E = sum(s["expected_hits"] for *_, s in done); G = sum(s["graded_draws"] for *_, s in done)
    print("median", round(statistics.median(v), 3), "max", round(max(v), 3),
          "pooled hits", H, "expected", round(E, 1), "graded", G, "hit rate", round(H / G, 5), "null rate", round(E / G, 5))
EOF
done
```

**R2. How to read it.**
- **Per trial:** hits against expected on the trial's own block. `screen_hits` is −log10 of the exact tail p.
- **Per arm:**
  - the median and best `screen_hits`;
  - pooled hits against pooled expected, i.e. the hit rate against `k_t/1000`. Blocks overlap between trials, so
    the pooled figure is not a sum of independent tests.
- **The best of N under the null** (design §7):
  - median about log10 N + 0.16;
  - 95th percentile about log10 N + 1.3;
  - for N = 30, about 1.6 and 2.8 (interpolated, UNVERIFIED).
  - A best value below these is what chance alone gives. That is a statement about this search, not about TFM.
- **Between arms:** the two distributions on the same budget. With N = 30 per arm this is a small sample. It
  steers; it does not settle.
- **Never compare arms from `step1_trial_history`** (TODO `:97`).
- **Anything unexpected** (a best window far above the reference, or a whole arm far from its null) is
  investigated as a lead under `docs/LEADS.md` rules. It is neither closed as chance nor declared a finding.

**R3. Record.** For each arm, write the following to `logs/screen/RESULT_<arm>.txt` in the arm tree:
- the study names; the settings, prefix and grader sha256s;
- the commit; N; the seeds (random arm);
- the R1 table; the wall time per launch.

Then a short report for the owner, labelled DEVELOPMENT.

## 8. Stop conditions

**Stop the arm** (do not start the next launch) on any of these:
- a Traceback;
- a screen refusal (`Step1ScreenError`);
- `TC_WORKER_ADMISSION_TIMEOUT`;
- the coordinator never binds;
- the resume check fails;
- the random-sampler grep fails;
- a trial with survivors but no records;
- the dataset digest is not the prefix's;
- the card is taken by another job;
- staging or `/dev/shm` near full;
- the owner's word.

**After a stop:**
- `pkill -f "[r]ange_miner_worker"` on VM101, only for the worker this runbook started (its pid is in
  `worker.pid`).
- Read the logs, and tell the owner.

A Bayesian arm can be continued with the next `K` after a fix, because the study keeps its COMPLETE trials. A random
arm continues with the next seed.

## 9. What this trial is not

- It is not a counted result.
- It is not a walk-forward and not a gate try.
- It is not a measurement of the loop.
- No window it finds goes to Steps 2-6, a walk-forward, a gate or WATCHER without a new owner decision (Q11).
- It reads nothing at or after row 4402.
- It changes no code, manifest, registry or repo default.

## 10. Owner questions (each with a recommendation)

`[final]` Status of each: Q1 settled by the boundary code. Q2 and Q9 settled (owner 11:58). Q3, Q4, Q6, Q7,
Q8 and Q11 fixed by the lead as recommended (section 0). **Q5: the owner's word on the cap one-off is still
needed.** Q10: before run 1 (owner 12:05); **the GPU go per arm is still needed.**

1. **Boundary form.** TODO `:98` says no discovery play reads real history until a refusal exists; none exists in
   code. *Recommend:* accept, for this trial only, the prefix file `[0, 4402)` (P03, digest recorded) plus the screen
   settings (selection ends by 3808; `[3808, 4402)` declared and refused to the screen) as the boundary. A code
   refusal stays an open item for continuous discovery.
2. **Random-arm form under U-34.** *Recommend:*
   - the Bayesian arm as N chained one-trial launches of one study;
   - the random arm as N one-trial random studies, seeds `S0+1..S0+N` (S0 = 1000), because a random study cannot be
     resumed and a worker cannot serve a second trial.
   A worker that serves many trials is launch-path code (Beta before commit) and is not needed for trial 1.
3. **N per arm.** *Recommend 30.* TPE's first 3 trials are random startup [final: n_initial=3] (`window_optimizer.py:457`, `:468`), so up to 27
   are adaptive. At the NOTE's estimate this is about 1-2 hours per arm on one card plus per-launch overhead
   (UNVERIFIED; launch 1 measures it).
4. **Selection settings.** *Recommend as drafted:*
   - k 20, 600-row blocks;
   - `selection_gap` 1, so no block starts with a draw made earlier the same day than the window's last draw;
   - selection region `[0, 3808)`, holding back `[3808, 4402)`.
   Alternatives: `selection_gap` 0, the design default; or selection up to a smaller bound to hold back more rows
   for a later development check of the winner.
5. **Seeds, modes and the cap.** *Recommend:*
   - `max_seeds` 2²⁶, `seed_start` 0, both modes (`--test-both-modes`).
   - Measured for one window only (run I's, on the 3080 Ti, 2²⁶ seeds):
     - constant forward: 0 hits;
     - hybrid forward: 592,534 hits.
     So constant-only trials may mostly score 0. Both modes exceed the 50,000 cap at that window.
   - The cap gate cannot gate sampled trials (U-37). The owner's one-off for this development trial is needed, with
     the §8 stop on staging pressure.
6. **Graded sessions.** *Recommend `all`* (600 graded draws per block; TODO-SCREEN-6). Alternative: `trial`
   (only the window's own sessions).
7. **Hardware.** *Recommend VM101's 3080 Ti only* (`--execution-set-nodes localhost`). No rig is needed. Rigs would
   need 24 workers relaunched and released per window (U-34).
8. **Objective.** *Recommend `screen_hits`* (answered within the 2026-11-24 scope; Beta X-SELFPLAY-DESIGN R2 Q1).
   `screen_rank` as a selection objective is not ruled.
9. **Which comparison is "the first run".**
   - The lead's note under the 21:12 ruling reads: "the first screen comparison uses the Bayesian route in both
     arms, differing only in objective".
   - This task's brief asks for Bayesian vs random.
   - *Recommend:* run this runbook's Bayesian arm first. It is "Bayesian for the first run".
   - Add a survivor-count-objective Bayesian arm (`--step1-objective` default) as arm 3 later, if the owner wants the
     objective comparison too. The screen refuses an untagged study, so arm 3 needs its own tree.
10. **GPU go and timing.** After runs 1-3 (order (3)), when the card is free. The owner's go is per arm.
11. **Where results go.** *Recommend:* report only. No screen winner enters Steps 2-6, a walk-forward or the gate
    without a new decision. A later development check of a frozen winner, on held-back rows with a declared `k`,
    is its own runbook.

## 11. UNVERIFIED

Check §8 lists 14 items. In addition:
- that `one_launch` works as written (never run);
- that the Optuna 4.4.0 table names in R1 hold;
- the best-of-30 reference values;
- that the halt-file check in P01 imports from `$MAIN` without side effects.
