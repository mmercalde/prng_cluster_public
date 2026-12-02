# Report: how selfplay scores its ideas today

Team Alpha agent, read-only, 2026-12-01. Tree: worktree at `62b3ad7` (HEAD). No GPU, ssh, network,
commit or push. No draw value is printed here. Line numbers are against `62b3ad7`.

## Prior record

### 1. Searches run

All run from the worktree root at `62b3ad7`.

- `for p in docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/; do /bin/grep -rliE "selfplay|self-play|tempest" $p; done`
  Hits per scope: catalog 1, TB_RULING 2, TB_RULING_REQUEST 0, PROPOSAL 8, CHAPTER 27, `*_AUDIT.md` 6,
  TODO_CONSOLIDATED 1, BACKLOG 1, LEADS 0, exchange 46.
- `/bin/grep -nE -i "selfplay|self-play" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/PROJECT_FILE_CATALOG.md` (hits read).
- `git grep -n "selfplay_window" HEAD` (whole tracked tree) and `git grep -il tempest HEAD` (whole tracked tree).
- `/bin/grep -rn "learned_policy_candidate\|learned_policy_active" --include=*.py .` and
  `/bin/grep -rn "validate_selfplay_candidate\|promote_candidate\|request_selfplay\|should_request_selfplay\|evaluate_triggers" --include=*.py --include=*.sh .`
- Read: `selfplay_orchestrator.py`, `inner_episode_trainer.py` (fitness and k-fold), `configs/selfplay_config.json`,
  `policy_conditioned_episode.py:365-400`, `chapter_13_acceptance.py:55-70,221-262,716-860`,
  `chapter_13_triggers.py`, `chapter_13_diagnostics.py:660-745,750-835`, `chapter_13_orchestrator.py:440-535`,
  `agents/watcher_dispatch.py:113-260,455-575,650-675`, `watcher_policies.json:17-47,94-101,198`,
  `scripts/diagnostics/e2e_walk_forward.py:800-835`, `full_scoring_worker.py:240-320,395-466`.

### 2. Documents that already decide or record this subject

- `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10-29` — owner amendment 2026-11-24: the promotion gate is
  walk-forward on back draws; selfplay meant to run continuously; selfplay may be rewarded by hits on back draws it is
  allowed to use, never the ones reserved for the gate.
- `docs/CHAPTER_13_AUDIT.md` B10 (line 123 area): "Nothing in Chapter 13 ever requests selfplay." Also B5, B6, S1, S2
  (`:185-192`) on approval paths and audit-only KPI triggers.
- `docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:45` (Q1 item 1): `selfplay_window()` has only the
  self-test caller; Chapter 13's candidate decision checks source, status, fitness, val R², gap and survivor count;
  the candidate-versus-active comparison on reserved back draws is unwired. `:47` (item 3): selfplay request writer
  has no caller. `:48` (item 4): candidate parser drops transforms and lineage. `:64`: the standing gate belongs to item 7.
- `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:336,339` — same two facts carried as status.
- `docs/TODO_CONSOLIDATED.md:36` (item 3: "the NN is judged by item 7"), `:46` (audit-only triggers still reach the
  approval call), `:158` (no post-Step-6 trigger calls `dispatch_selfplay`), `:163` (`propose_transform_update` returns
  transforms unchanged), `:164` (ACCEPT does not change Step-1 parameters; candidate lacks `transforms`), `:171`.
- `docs/drafts/loop_v1/READY_LOOP_WF_20261123.md:356,373` — the `selfplay_window` interface and the kept leak rule
  "a candidate is never judged on the draws it is later tested on" (from
  `OWNER_RULING_selfplay_contract_not_binding_20261123.txt`, cited there; not read by me, `logs/` not in this worktree).
- `docs/PROJECT_FILE_CATALOG.md:139,350,549` — selfplay reframing, the contract, the selfplay architecture proposal.

### 3. Labels for the items this report raises

| Item | Label |
|---|---|
| Selfplay's fitness is k-fold R² on survivor rows; it reads no draw file | ALREADY RECORDED in substance (Beta X-LOOP-OVERVIEW R1 Q1 item 1); the formula detail here is a status read |
| Selfplay has no walk-forward or back-draw holdout of its own | ALREADY RECORDED (contract amendment §1; Beta R1 Q1 item 1, `:64`) |
| `selfplay_window` has only the self-test caller | ALREADY RECORDED (Beta R1 `:45`; sync answer `:336`) |
| Chapter 13 candidate check is threshold-only, CLI-only, no automatic caller | ALREADY RECORDED (Beta R1 `:45,:48`; TODO `:164`) |
| Nothing calls `request_selfplay` / `should_request_selfplay` | ALREADY RECORDED (`CHAPTER_13_AUDIT.md` B10) |
| `CHAPTER_13_AUDIT.md` B10 cites `chapter_13_triggers.py:762` and `:819`; at `62b3ad7` they sit at `:863` and `:920` | NEW (line drift only, no change of fact) |
| `configs/selfplay_config.json` sets `min_fitness_threshold: -1.0`, so every non-error, non-mock episode emits a candidate | NEW as a written observation (UNVERIFIED whether recorded elsewhere; not found in the searched scopes) |
| Chapter 13 trigger rules quoted below | ALREADY RECORDED (code; audit B3/B4/S2) — quoted as status |

Nothing here changes a ruling.

### 4. Not searched for the prior record

The host outside this worktree, ser8 archives, the private repository, `logs/e2e_session/` owner-ruling files
(git-ignored, not present here), and project documents not in the repository (including
`claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`).

---

## 1. Where selfplay lives

- `selfplay_orchestrator.py` (v1.2.0 header, `:1-100`) — runs episodes, writes the candidate file.
- `inner_episode_trainer.py` — trains the models and computes fitness.
- `selfplay_fold_worker.py` — subprocess fold runner (not read in detail).
- `policy_conditioned_episode.py`, `policy_transform.py` — apply the active policy's filter/weight/mask/window
  transforms to survivors before training.
- `configs/selfplay_config.json` — 3 episodes, trees, `k_folds 3`, `use_coordinator false`, `policy_conditioned true`,
  `min_fitness_threshold -1.0`.
- "Tempest": no hit anywhere in the tracked tree (`git grep -il tempest HEAD` is empty).

## 2. What selfplay trains, validates and reports on

**It trains on survivor rows, not on draws.** Facts:

1. **Input is a survivors file.** Default `survivors_input = "survivors_with_scores.json"`
   (`selfplay_orchestrator.py:240`). The outer GPU episode that would make a fresh survivor set is off by default
   (`use_coordinator: bool = False`, `:233`; config file `"use_coordinator": false`), so `_run_episode` uses the
   existing file (`:823-828`). WATCHER's dispatch passes `--survivors survivors_with_scores.json` unless the request
   names another file (`agents/watcher_dispatch.py:140,170-175`).
2. **No draw file is opened.** A grep of the five selfplay files for `draw`, `history.json`, `daily3`,
   `walk_forward` finds one hit, the docstring line "Access live draw outcomes (Chapter 13 only)"
   (`selfplay_orchestrator.py:40`).
3. **Each row is one survivor.** X = its feature values; y = its label.
   - Default profile `selfplay`: y = `holdout_hits`, else `score`, else `label`, else 0
     (`selfplay_orchestrator.py:1495-1496`).
   - Profile `step5`: y = `holdout_quality` (`:432-468`), matching Step 5's loader.
4. **Where the label comes from.** `holdout_hits` and `holdout_quality` are written by Step 3's
   `full_scoring_worker.py` from `holdout_history`, described as "holdout lottery draws (NOT used in sieving)"
   (`full_scoring_worker.py:243-255,395-406,442-466`). So the draws behind the y-label are Step 3's holdout draws of
   whatever run produced the survivors file. Selfplay does not choose, cut or check those draws.
5. **Validation is k-fold over survivor rows, shuffled.**
   `KFold(n_splits=config.k_folds, shuffle=True, random_state=config.random_state)` (`inner_episode_trainer.py:1217`),
   split over `X` (`:1231`). No draw time order enters the split.
6. **The score ("fitness")** (`inner_episode_trainer.py:329-352`):
   `fitness = max(0, val_r2 - 0.05) - 0.2 * min(1, fold_std*10) - 0.3 * max(0, (train_val_gap - 1)*0.5)`,
   with `val_r2` the mean fold R², `fold_std` the fold-to-fold R² spread, `train_val_gap` = mean val MSE / mean train
   MSE capped at 5 (`:1268-1284`).
7. **What it reports.** Per episode: fitness, `val_r2`, `val_mae`, `fold_std`, `train_val_gap`, survivor and feature
   counts, to telemetry (`selfplay_orchestrator.py:832-858`). A candidate is written when
   `fitness >= min_fitness_threshold` and emission is on (`:774-775`); never from an `error` or `mock` result
   (`:767-773`). With the config's `-1.0` threshold, every other episode qualifies; each emission overwrites
   `learned_policy_candidate.json` (atomic replace, `:1650-1656`) and archives to `policy_history/` (`:1663-1680`).
   `fitness_delta` is candidate fitness minus the active policy's recorded fitness (`:1594-1598`), i.e. two in-sample
   R²-based numbers, possibly from different survivor files.
8. **Selfplay proposes no new settings.** The candidate's `parameters` are `model_type`, `k_folds`, `n_jobs`
   (`:1626-1630`); `transforms` are copied from the active policy (`:1601-1604`).
   `propose_transform_update` "Currently just returns the current transforms unchanged"
   (`policy_conditioned_episode.py:373-400`).

**Measured fact, no verdict:** today's selfplay score is a cross-validated fit of a per-survivor label inside one
survivors file. No number selfplay produces is a pool hit count against `k/1000` on a draw. Whether higher fitness
goes with a higher pool hit rate on unseen draws is a hit-rate prediction that has not been measured; the measurement
that would settle it is the item-7 gate: replay candidate and active settings on the same reserved back draws and
compare pool hits (contract amendment §1, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:15-21`).

## 3. Does selfplay have its own walk-forward or holdout check?

No, not inside selfplay. Facts:

- Its only held-out data are the k-fold validation rows (§2 item 5). These are other survivors from the same file
  and the same label draws, not later draws.
- It never reads back draws by time and never compares against the active policy on draws. The active policy's fitness
  is read only to compute `fitness_delta` (`selfplay_orchestrator.py:676-695,1594-1598`).
- The intended gate (walk-forward on back draws, owner 2026-11-24) is recorded as not wired
  (Beta X-LOOP-OVERVIEW R1 `:45,:64`). This matches what I read.

## 4. Who calls `selfplay_window` in `scripts/diagnostics/e2e_walk_forward.py`

- Defined at `scripts/diagnostics/e2e_walk_forward.py:812-834`, interface string `"e2e_walk_forward.selfplay_window v1"`
  (`:809`). For origin block i ≥ 1 it returns `validate_block` [b_{i-1}, b_i), `validate_labels` and `validate_train`
  before it, `use_block` [b_i, b_{i+1}) and `seal` = b_i (`:816-822,829-834`). It is a pure index calculator over
  `frame["block_table"]`; it reads no draws itself.
- **Only caller in tracked code:** the self-test, `scripts/diagnostics/e2e_walk_forward_selftest.py:730` and `:736`,
  gate "W9 selfplay_window interface" (`:740`).
- Not called inside `e2e_walk_forward.py` itself (its other functions: `:132-1494`; grep finds only `:809,812,826`).
- Not called by any selfplay file, Chapter 13 file or WATCHER file (`git grep -n selfplay_window HEAD`: the rest of
  the hits are docs and suite logs).

## 5. How a selfplay result reaches Chapter 13 or WATCHER today

**Path that exists in code:**

1. **Request into WATCHER.** WATCHER scans `watcher_requests/*.json`; a `selfplay_retrain` request goes to
   `dispatch_selfplay()` (`agents/watcher_dispatch.py:463-470,529-573`), after an optional LLM pre-check and Strategy
   Advisor overrides (`:497-550`). The file must name an existing survivors file and 1–50 episodes (`:654-672`).
   WATCHER CLI flags also exist: `--dispatch-selfplay` and request scanning (`watcher_agent.py:1758,1838-1850`;
   `agents/watcher_agent.py:4133,4469-4481`).
2. **Who writes that request.** `ChapterThirteenTriggerManager.request_selfplay()` writes
   `watcher_requests/selfplay_*.json` (`chapter_13_triggers.py:863-918`). It has no caller in tracked Python;
   `should_request_selfplay` (`:920-944`) has none either, and the diagnostics do not emit `SELFPLAY_RECOMMENDED`
   (flag list `chapter_13_diagnostics.py:774-832`). Recorded as audit B10. The enum says
   "enum only, no auto-dispatch" (`chapter_13_triggers.py:125`).
3. **Selfplay runs** as a subprocess `selfplay_orchestrator.py --survivors … --episodes … --policy-conditioned`
   (`agents/watcher_dispatch.py:170-205`) and writes `learned_policy_candidate.json`.
4. **After the run** WATCHER builds an LLM context for step 13 on the candidate; with `use_llm` on it logs an advisory,
   otherwise it logs "candidate awaits manual Chapter 13 review" (`agents/watcher_dispatch.py:235-255`). Nothing is
   promoted here; the contract text says WATCHER "must NOT trust selfplay output without Chapter 13 validation" (`:30`).
5. **Chapter 13's candidate check** is `ChapterThirteenAcceptance.validate_selfplay_candidate`
   (`chapter_13_acceptance.py:716-816`). Its rules: source `selfplay`, status `candidate`,
   `fitness >= min_fitness` (0.5), `val_r2 >= min_val_r2` (0.8), `train_val_gap <= 5.0`, `survivor_count >= 1000`
   (`:735-765`; values `watcher_policies.json:94-101`, defaults `chapter_13_acceptance.py:64-67`); two or more
   warnings (fold_std > 0.01, training > 60 s) escalate (`:769-797`). No rule reads a draw or a hit count.
   `promote_candidate` writes `learned_policy_active.json` (`:818-861`).
6. **Who calls the check.** Only the CLI: `chapter_13_acceptance.py --validate-selfplay FILE` and `--promote FILE`
   (`:945-1007`). No tracked Python calls `validate_selfplay_candidate` or `promote_candidate` (the other hits are in
   the installer script `install_phase9a_acceptance.sh`). `watcher_policies.json:99-100` sets
   `auto_promote: false`, `require_human_approval: true`.
7. **What promotion carries.** The parser keeps 12 fields and drops `transforms`, `parent_policy_id`, `fingerprint`
   and `fitness_delta` (`chapter_13_acceptance.py:221-255`); the active file written at `:829-845` has no transforms.
   Recorded as TODO `:164` and Beta R1 `:48`.

**Summary of today's state:** a selfplay result reaches Chapter 13 only when a person runs the acceptance CLI on the
candidate file. It reaches WATCHER only as the output of a WATCHER-dispatched selfplay run, and the request that
would start that run has no automatic writer. No step on this path scores the candidate on draws.

## 6. Chapter 13 trigger rules that raise a retrain or regime request

Source: `chapter_13_triggers.py`, `evaluate_triggers()` `:270-439`. Thresholds come from `watcher_policies.json`
`retrain_triggers` (`:17-29`) and `regime_shift_triggers` (`:30-38`); values shown are the file's, which equal the
code defaults. A cooldown check runs first (`:298-300`, `_check_cooldown` `:441-472`, `cooldown_runs` 3 from
`watcher_policies.json:45`).

Quoted, with lines:

1. Consecutive misses → learning loop (Steps 3→5→6), confidence 0.9 — `:316-324`
   ```
   consecutive_misses = pipeline_health.get("consecutive_misses", 0)
   max_misses = triggers.get("max_consecutive_misses", 5)
   if consecutive_misses >= max_misses:
   ```
2. Confidence drift → learning loop, 0.85 — `:327-335`
   ```
   correlation = confidence_cal.get("predicted_vs_actual_correlation", 1.0)
   drift_threshold = triggers.get("confidence_drift_threshold", 0.2)
   if correlation < drift_threshold:
   ```
3. Hit-rate collapse → learning loop, 0.95 — `:338-346`
   ```
   hit_rate = pipeline_health.get("current_hit_rate", 1.0)
   collapse_threshold = triggers.get("hit_rate_collapse_threshold", 0.01)
   if hit_rate < collapse_threshold:
   ```
   (`current_hit_rate` = `exact_hits / max(pool_size, 1)` or the sealed counted rate, `chapter_13_diagnostics.py:670,683-684`.)
4. N draws accumulated → learning loop, 0.7 — `:348-357`
   ```
   draws_since_retrain = self.cooldown.runs_since_retrain
   n_draws_threshold = triggers.get("retrain_after_n_draws", 10)
   if draws_since_retrain >= n_draws_threshold:
   ```
5. Regime shift → full pipeline (Steps 1→6), 0.8 — `:359-371`
   ```
   window_decay = pipeline_health.get("window_decay", 0)
   survivor_churn = pipeline_health.get("survivor_churn", 0)
   decay_threshold = regime_triggers.get("window_decay_threshold", 0.5)
   churn_threshold = regime_triggers.get("survivor_churn_threshold", 0.4)
   if window_decay > decay_threshold and survivor_churn > churn_threshold:
   ```
   (`window_decay` = fall in hit rate since the previous cycle, as a fraction; `survivor_churn` = change in survivor
   *count* as a fraction — the code comment says "Simplified: would need survivor ID tracking for proper churn",
   `chapter_13_diagnostics.py:717-726`.)
6. Summary flags — `:373-387`
   ```
   if "RETRAIN_RECOMMENDED" in summary_flags:      -> LLM_PROPOSED, LEARNING_LOOP, 0.75
   if "REGIME_SHIFT_POSSIBLE" in summary_flags:    -> REGIME_SHIFT, FULL_PIPELINE, 0.7
   ```
   The flags are set in `chapter_13_diagnostics.py:827-832`: `RETRAIN_RECOMMENDED` when `CONSECUTIVE_MISS_LIMIT` or
   `CONFIDENCE_DRIFT` is set; `REGIME_SHIFT_POSSIBLE` when both `HIGH_WINDOW_DECAY` and `HIGH_SURVIVOR_CHURN` are set
   (those at `:821-825`, same thresholds as rule 5).

Priority when several fire: `REGIME_SHIFT > HIT_RATE_COLLAPSE > CONSECUTIVE_MISSES > CONFIDENCE_DRIFT > N_DRAWS >
LLM_PROPOSED` (`:407-422`). Every fired result has `requires_approval=True` (`:438`). Steps per action:
learning loop `[3, 5, 6]`, full pipeline `[1..6]` (`:551-559`).

**What the request is:** `request_approval()` writes `pending_approval.json` (`:488-522`, file name `:57`), or, under
`--approval-requests audit_only` (owner Q12, 2026-11-30), an audit-only record nothing acts on (`:500-549`). The
Chapter 13 orchestrator calls `evaluate_triggers` once per cycle with a counted sealed grade and then
`request_approval` on any fired trigger (`chapter_13_orchestrator.py:448-529`; `approval_route` is `"orchestrator"`,
`watcher_policies.json:198`). **None of these rules writes a `selfplay_retrain` request**; that type is written only by
the uncalled `request_selfplay` (§5 item 2). Item 6's audit-only path and TODO `:46` already record that counted
misses can still reach the approval call.

## 7. Facts that bear on item 7 (no verdicts)

- The selfplay score and the Chapter 13 candidate check are both functions of survivor-row R² inside one file. The
  quantity the yardstick uses (pool hits on unseen draws versus `k/1000`) is not computed anywhere on the selfplay →
  Chapter 13 → WATCHER path today.
- The pieces that exist for the gate: `selfplay_window` (index cutter, self-tested), the walk-forward driver that
  replays back draws (`e2e_walk_forward.py`), and the Chapter 13 grader. They are not connected to selfplay's output.
- Hit-rate prediction to test: "a candidate with higher selfplay fitness gives a pool with more hits on reserved back
  draws than the active settings." Measurement: the item-7 replay of candidate and active on the same draws.

## Not searched

- The host outside this worktree, ser8 archives, the private repository.
- `logs/e2e_session/` owner-ruling files (git-ignored, absent here), including
  `OWNER_RULING_selfplay_contract_not_binding_20261123.txt` and `OWNER_RULING_architecture_reference_20261128.txt`.
- Project documents outside the repository, including `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`.
- Live state files on VM 101 (`learned_policy_active.json`, `watcher_requests/`, telemetry): whether any candidate was
  ever emitted, validated or promoted is UNVERIFIED.
- `selfplay_fold_worker.py`, `policy_transform.py` and `modules/learning_telemetry.py` beyond the greps above; which
  of the two `watcher_agent.py` files (repo root or `agents/`) is the live one was not settled.
- Untracked shell scripts and cron/systemd entries that might call selfplay or the acceptance CLI.
