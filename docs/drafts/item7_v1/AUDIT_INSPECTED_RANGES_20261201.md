# AUDIT · Real Daily 3 ranges already graded, validated or held out · item 7 lane E · 2026-12-01

Team Alpha agent, read-only, worktree at `62b3ad7`. No GPU, no ssh, no network, no commit, no push. Nothing was
run except reads, `find`, `grep`, `sha256sum` and small Python reads of dates, sessions and row counts. **No draw
value was read into output or printed.** Index = combined row index of the real dataset
`/home/michael/skipsw_run_thr3030/daily3.json` (sha256 `513648160d35…`, 18,068 rows, 2000-01-01 to 2026-02-26).
The main-tree `daily3.json` has the same row count and dates (read for this audit).

**Yardstick.** This audit measures nothing about hit rate. It lists which back draws have already been looked at,
so the item 7 gate can be graded on draws that no selection step has seen. No verdict on TFM.

---

## Prior record

### Searches run (2026-12-01, this worktree at `62b3ad7` unless named)

| # | Command and scope | Found |
|---|---|---|
| S1 | `/bin/grep -rlniE 'range-start\|range_start\|previously_inspected\|selection block\|walk-forward run\|e2e_walk_forward\|selfplay_window\|holdout_split\|\[14454\|16261' docs CLAUDE.md AGENTS.md` | 80+ files; read: run H result, run H follow-up, WF smoke READY, WF first-table guide, READY_LOOP_WF, READY_LAND_WF_VOTE, cheap-screen design |
| S2 | `find ~ /mnt/scratch -maxdepth 6 -type d` named `e2e_runH*`, `selfplay*`, `*screen*run*` | `~/tfm_worktrees/e2e-map/data/`, `~/tfm_worktrees/e2e-vote/data/`, `/mnt/scratch/tfm_worktrees/selfplay-nn/data/` (same tree as `~/tfm_worktrees/selfplay-nn`) |
| S3 | `ls` of `data/` in main tree, e2e-map, e2e-vote, ch14-learn, anchor-brief2, screen-dupdraw, selfplay-nn, practice-streams | result dirs in §1 |
| S4 | `/bin/grep -rlE 'screen_hits\|screen_rank'` over anchor-brief2 `data/`, screen-dupdraw, main-tree `logs/` | only cost probes and suites (§1 row 7) |
| S5 | `ls ~/skipsw_run_*`; row counts of each `train_history.json`/`holdout_history.json`; `optimal_window_config.json` window keys; sha of each `daily3.json` | 9 Step 1 run dirs, all real dataset, all split at 14454, no Step 3 output in them |
| S6 | `ls ~/distributed_prng_analysis/logs/e2e_session/ \| grep -iE 'wf\|walk\|selfplay\|screen\|grade\|stride'`; read the three `OWNER_GO_wf_*`, `OWNER_GO_cheap_screen`, `TASK_LOOP_SELFPLAY`, `TASK_SELFPLAY_NN` | WF scope = block 0 only, three variants (§1) |
| S7 | `find … -name loop_runs` under `~/agent_lanes_20261130` and `/mnt/scratch`; `grep` those for the real dataset sha or path | 10 item 6 test dirs; none names the real dataset |
| S8 | main-tree `chapter13_cycle_history.jsonl`: count of `draw_id` prefixes | 228 `SYNTHETIC…`, 3 `draw_5000` |
| S9 | `/bin/grep -rnE 'stride ?4\|blocks? (4\|8\|12\|16\|20)\|03_rankers'` over `docs/TFM_SESSION_HANDOFF_202611*.md`, `docs/TODO_CONSOLIDATED.md`, `docs/LEADS.md` | no hit |
| S10 | doc grep for other dataset sizes (`1[0-8],?[0-9]{3} (draws\|rows\|records)`) | only 18,068 (real), 18,003 (PA data, another game), 16,000 (synthetic) |

The full prior-record sweep the CLAUDE.md rule names (`docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`,
`docs/*_AUDIT.md`, TODO, BACKLOG, LEADS, `docs/exchange/`) was done for item 7 by PR and carried into the plan
(`~/tfm_worktrees/sub/20261130-185427-s25a_item7plan/docs/drafts/item7_v1/PLAN_ITEM7_v1_20261130.md:20-121`).
This audit did not re-run it; S1 and S9 above cover `docs/` for the range question only.

### Documents found that already record the subject

| Doc | What it records |
|---|---|
| Plan `PLAN_ITEM7_v1_20261130.md:172-175` (F29, F32), `:243-254` (§3.4), `:368-373`, `:403` | Step 1 holdout `[14454, 18068)` is DEVELOPMENT; earlier screen, selfplay and WF use UNVERIFIED, left to lane E |
| `docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md:18-20`, `:126`, `:245` | screen design keeps selection blocks below 14454; Step 1 holdout is DEVELOPMENT |
| `docs/drafts/e2e_v1/RESULT_E2E_GRADE_RUNH_20261123.md:52-59` | run H counted grade `[16261, 18068)` midday; A0 upstream 14454 |
| `docs/drafts/e2e_v1/RESULT_E2E_FOLLOWUP_RUNH_20261123.md:81-82`, `:106` | follow-up grades on F1 `[16261, 18068)` and F2 `[14454, 16261)`; frequency control from `[0, 14454)` |
| `docs/drafts/loop_v1/READY_WF_SMOKE_20261124.md:17-18` | WF smoke graded `[3808, 4402)`, labels `[2001, 3808)`, train `[0, 2001)` |
| `docs/drafts/loop_v1/WF_FIRST_TABLE_GUIDE_20261123.md:54` | blocks 0-16 never graded before 2026-11-24; block 20 overlaps run H |

### Labels

| # | Item | Label |
|---|---|---|
| E1 | `[14454, 18068)` looked at (Step 1 holdout) | ALREADY RECORDED (plan F29; screen design `:245`) |
| E2 | `[16261, 18068)` counted grade, run H | ALREADY RECORDED (run H result `:52-59`) |
| E3 | `[14454, 16261)` run H labels, follow-up F2 grade | ALREADY RECORDED (follow-up `:82`) |
| E4 | `[3808, 4402)` graded three times (variants 00, 01, 02), labels `[2001, 3808)` | ALREADY RECORDED for 00 (WF smoke `:17-18`); the 01 and 02 re-grades of the same block are NEW in a single list (records in RUL go files and result dirs only) |
| E5 | Run H selfplay target = `holdout_hits` from `[14454, 16261)` | NEW as a range statement (run record names the input file, not the range) |
| E6 | No real-data cheap-screen run; cost probe used synthetic values | NEW |
| E7 | Index 14453 shares a date with 14454 and is drawn after it in real time | NEW |
| E8 | Proposed slice and two date halves (§3) | NEW, a proposal for the owner (plan OQ1) |

### What was not searched

See the closing section **Not searched**.

---

## 1. Every real-data range found that a run graded, validated on, or held out

"Graded" = pools scored against the drawn number. "Label / holdout" = draws whose hits made a training target or a
held-out score. "Read, not graded" = draw values used as input (sieve window, train history, frequency counts).

| # | Run (date) | Range (index) | Dates | Use | Mode | Anchor |
|---|---|---|---|---|---|---|
| 1 | Step 1, all nine `~/skipsw_run_*` (runs off/on/on32/on250/thr3030/thr3838/thr4738/thr4738n, run I) | train `[0, 14454)`, holdout `[14454, 18068)` | holdout 2021-03-17 midday to 2026-02-26 | Holdout written for Steps 2-3. Step 1's own trial objective does not read it (`window_optimizer.py:1287-1295` writes it; the search scores survivor count) | DEVELOPMENT (looked at) | each dir: `train_history.json` 14,454 rows, `holdout_history.json` 3,614 rows (read for this audit); plan F29 |
| 2 | Run H Step 3 + Step 5 (2026-11-22/23) | labels `[14454, 16261)`; train history `[0, 14454)` | 2021-03-17 to 2023-09-06 | Step 3 `holdout_hits` / `holdout_quality` computed on the label block; Step 5's holdout is a 0.2 split of survivors carrying those labels (`test_holdout 0.2`) | NON-CERTIFYING | `~/tfm_worktrees/e2e-map/data/e2e_runH/copy/run_record.json` `.blocks.label_block`; `step3_full/run_record.json` `.inputs.holdout`; `step45/run_record_step45.json` `.declared_parameters.test_holdout` |
| 3 | Run H counted grade, A1 (2026-11-23) | `[16261, 18068)` midday, 904 draws | 2023-09-07 to 2026-02-26 | Graded, counted, m = 1 | COUNTED (only counted grade on record) | run H result `:52-58`, `:95` |
| 4 | Run H descriptive D1-D3 (same day) | `[16261, 18068)` midday and evening | same | Graded, A0 and A1, k ≤ 20 | descriptive | run H result `:127-165` |
| 5 | Run H follow-up (2026-11-23) | F1 `[16261, 18068)`, pools 100/300; F2 `[14454, 16261)`, A0 pools 20/100/300 | 2021-03-17 to 2026-02-26 | Graded | descriptive | follow-up `:81-92`, `:111-115`; dir `~/tfm_worktrees/e2e-vote/data/e2e_runH_vote_followup/` |
| 5a | Same grades, frequency control | value counts per session over `[0, 14454)` | 2000-01-01 to 2021-03-17 | Read, not graded: the top-k most frequent values become a control pool graded on F1/F2 | descriptive control | follow-up `:106`; run H result `:56-57`, `:120` |
| 6 | Run H selfplay, arms T, TN, TN_scalefix (2026-11-23) | target `holdout_hits` from `[14454, 16261)` | 2021-03-17 to 2023-09-06 | Validated: 3-fold CV on survivors with that target | inner episode, `--no-emit-candidate` | `/mnt/scratch/tfm_worktrees/selfplay-nn/data/selfplay_runH/run_record.json` `.input.path` (= run H `step3_full/survivors_with_scores.json`), `.features_and_target` ("y = holdout_hits"); row 2 for the range |
| 7 | WF smoke, variant `00_base`, origin 0 (2026-11-24 09:50-11:07) | graded `[3808, 4402)`; labels `[2001, 3808)`; train `[0, 2001)` | grade 2006-08-20 to 2007-06-12, 594 draws (297 + 297) | Graded midday, evening, pooled; pools 20/100/300; learned, unlearned and per-family arms; 30 rows | DEVELOPMENT | `~/tfm_worktrees/e2e-map/data/e2e_runH_wf_00_base_smoke/origin_0/origin_summary.json` `.block`; `run_record.json` `.frame.range [3808, 18068]`; READY_WF_SMOKE `:17-18`; go `OWNER_GO_wf_smoke_20261124.txt` |
| 8 | WF `01_sieve_on`, origin 0 (2026-11-24, done 12:29) | same as row 7 | same | Graded, 30 rows | DEVELOPMENT | `…/e2e_runH_wf_01_sieve_on_block0/origin_0/origin_summary.json`; go `OWNER_GO_wf_sieve_on_block0_20261124.txt` |
| 9 | WF `02_target_hits`, origin 0 (2026-11-24, done 13:45) | same as row 7 | same | Graded, 30 rows | DEVELOPMENT | `…/e2e_runH_wf_02_target_hits_block0/origin_0/origin_summary.json`; go `OWNER_GO_wf_target_hits_block0_20261124.txt` |
| 10 | Sieve windows (Step 1) | run H and the eight skip-switch runs: midday anchor 25, 12 draws = combined `[1089, 1111]`; run I: midday anchor 6695 = combined `[14430, 14452]` | 2002-11-29 to 2002-12-10; 2021-03-05 to 2021-03-16 | Read, not graded (the sieve input) | — | `optimal_window_config.json` `offset` in each `~/skipsw_run_*` (read for this audit); one-card timing runs also anchor 25 (`~/tfm_worktrees/anchor-brief2/data/anchor_v1_logs/onecard_timing/run_onecard.sh:51`) |

**Things checked and found not to touch the real draws:**

| Source | Finding | Anchor |
|---|---|---|
| Cheap screen | No screen run on real values found. The cost probe used the live dates and sessions with **random values** (seeded `random.Random(20261123)`), on blocks `[1112, 1712)` and `[13853, 14453)` | `~/tfm_worktrees/anchor-brief2/data/anchor_v1_logs/screen_cost_probe.py:1-2`, `:12-15`; `screen_cost_probe_run2.log:1-4`; design `:24` ("synthetic draws") |
| WF variant `03_rankers`, stride-4 and "rest" runs | Plan-only. `e2e_runH_wf_planchk/` holds `PLAN.md` and `run_record.json` per variant and no `origin_*` dir | `find ~/tfm_worktrees/e2e-map/data/e2e_runH_wf_planchk -maxdepth 2 -name 'origin_*'` → none; stride-4 needed a further go (`OWNER_GO_wf_smoke_20261124.txt`, "Scope of this go"); none found in RUL (S6) |
| `READY_LOOP_WF` runs | Fixture only; on run H, `--plan-only` read dates and sessions | `docs/drafts/loop_v1/READY_LOOP_WF_20261123.md:6`, `:32` |
| WF-vote landing variant runs | Fixture only | `docs/drafts/loop_v1/READY_LAND_WF_VOTE_20261125.md:251-252`, `:315` |
| `selfplay_window` (validate i−1, use i) | Only caller is the self-test | plan F10 (wf `:812-835`) |
| Selfplay loop self-tests | Input `wf_interface_snapshot/daily3.json` is a 360-row file, sha `0c4a627a…`, not the real dataset | `/mnt/scratch/tfm_worktrees/selfplay-nn/data/selfplay_loop/` (sha and length read for this audit); its origin: UNVERIFIED |
| Item 6 loop test lanes | No `loop_runs/` under `~/agent_lanes_20261130` names the real dataset path or sha | S7 |
| Item 4 proof `A_WF_run1` | WF self-test, not a real-data run | `docs/drafts/item4_v1/i4b_proof_logs/A_WF_run1_CHAIN.txt:1-2` |
| Chapter 13 cycle history | 228 of 231 cycles carry `SYNTHETIC…` draw ids; 3 carry `draw_5000`; whether that is a real row, and which one: UNVERIFIED | main-tree `chapter13_cycle_history.jsonl` (2026-01-15 to 2026-02-15) |

## 2. The question: did any run read hits inside `[earliest origin, 14454)`?

**Earliest origin.** Under run H's walk-forward frame (sieve end 1112, fixed labels 1,807, min train 2,000,
labels after sieve on), `earliest_origin` = max(2000 + 1807, 1112 + 1807, 1112) = **3807**
(`scripts/diagnostics/e2e_walk_forward.py:539-547`). The run records show the first block starting at **3808**
(`.frame.earliest_workable_origin 3807`, `.frame.range [3808, 18068]`), because index 3807 (2006-08-19 midday) shares
its date with 3806 and block cuts are by date (`:187-201`). A gate with a different frame has a different earliest
origin; the formula is the same.

**Answer: yes, one block.** Inside `[3808, 14454)`:

- **Graded:** `[3808, 4402)` (2006-08-20 to 2007-06-12, 594 draws), three times, by the WF development runs
  `00_base`, `01_sieve_on` and `02_target_hits` (§1 rows 7-9). Every session view (midday, evening, pooled), pools
  20/100/300, learned, unlearned and per-family arms. The outcomes were reported to the owner and used to choose the
  next variant (`OWNER_GO_wf_sieve_on_block0_20261124.txt` gives pooled pool-300 hit counts per family;
  `OWNER_GO_wf_target_hits_block0_20261124.txt` cites a label-block correlation from the same run). So this block
  has steered a choice. It must be treated as inspected.
- **No other grade, label, holdout or validation block found inside `[3808, 14454)`.** Labels of the three WF runs
  are `[2001, 3808)`, wholly before the earliest origin. Run H's labels, selfplay targets and all grades are at or
  after 14454.
- **Read as values, not as hits (not inspection in the plan's sense, plan §3.4 note):**
  - the frequency-control counts over `[0, 14454)` per session (§1 row 5a): the whole range's value counts were
    computed, and their top-k pools were graded **outside** it;
  - Step 3 train histories (`[0, 14454)` in run H; `[0, 2001)` in the WF runs) and the sieve windows (§1 row 10),
    including run I's window at `[14430, 14452]`;
  - The gate's own walk-forward trains on `[0, T_i)` too; that is the causal design, the same for both arms.

  The frequency control is the one place where an aggregate of `[0, 14454)` outcomes was looked at. It is a single
  per-session count table, not a per-block hit rate. Whether it should disqualify draws from a gate slice is an
  owner call (Q2 below). This audit does not count it as a graded range.

**Limits of this answer.** It covers runs whose results sit in the places searched (Prior record, Not searched).
Pipeline runs before the dataset reached 18,068 rows (main-tree `daily3.json` last modified 2026-03-04) would have
split at a lower index (`int(n * 0.8)`, `window_optimizer.py:720-722`), so their Step 1 holdout and any Step 3/5 or
selfplay on it would fall inside `[3808, 14454)`. Whether such runs graded or validated anything, and on which rows:
**UNVERIFIED** (no record of an earlier dataset size was found in `docs/`, S10).

## 3. Proposed slice and two date halves

**Proposed gate slice: `[4402, 14453)`**, 10,051 rows, 2007-06-13 to 2021-03-16, both sessions (5,025 midday).

- **Start 4402** drops the graded block `[3808, 4402)`. 4401 (2007-06-12 midday) and 4402 (2007-06-13 evening) are
  different dates, so the cut is date-clean.
- **End 14453, not 14454.** Index 14453 is 2021-03-17 **evening** and 14454 is 2021-03-17 **midday**: the same date.
  The combined order puts evening before midday from row 1039 (run H result `:216-217`), so in real time 14453 was
  drawn **after** 14454, which sits in the looked-at holdout. Ending at 14453 keeps the slice wholly before every
  inspected draw in real time and date-clean. The cost is one row. If the owner prefers the plan's `14454`, half B
  below becomes `[9428, 14454)`, 5,026 rows.

**Two date halves** (cut by the driver's own rule: midpoint, moved forward to the next date change,
`e2e_walk_forward.py:193-197`):

| Half | Index | Dates | Rows | Midday | Evening |
|---|---|---|---|---|---|
| A | `[4402, 9428)` | 2007-06-13 to 2014-04-29 | 5,026 | 2,513 | 2,513 |
| B | `[9428, 14453)` | 2014-04-30 to 2021-03-16 | 5,025 | 2,512 | 2,513 |

Index 9427 is 2014-04-29 midday and 9428 is 2014-04-30 evening: different dates, so no date straddles the cut.

If the gate's frame differs from run H's, its earliest origin may move above 4402; the slice then starts at the
first block boundary at or after both 4402 and that origin, and the halves are recut by the same rule.

**Seed for `gate_state/inspected_ranges.jsonl`** (plan §3.4), from §1:

| Range | Reason |
|---|---|
| `[3808, 4402)` | WF block 0 graded ×3 (rows 7-9) |
| `[14454, 16261)` | run H labels, Step 5 holdout labels, selfplay target, follow-up F2 grade (rows 2, 5, 6) |
| `[16261, 18068)` | run H counted grade and all descriptive grades (rows 3-5) |
| `[14454, 18068)` | Step 1 holdout, looked at (row 1); covers the two above |
| `[14453, 14454)` | optional: same date as 14454, drawn after it in real time (§3) |

## 4. Owner questions

- **Q1.** Slice end 14453 (date-clean, real-time-clean) or 14454 (the plan's)?
- **Q2.** Does the frequency control's per-session value count over `[0, 14454)` (§1 row 5a) disqualify any part of
  the slice? This audit says no, because no pool was graded inside the range.
- **Q3.** Should the three re-grades of block 0 be logged as three tries on `[3808, 4402)` in the try ledger, or the
  block simply listed as inspected (this audit's proposal)?

## Not searched

- The host (Proxmox), the rigs and CT100s, ser8 and its archives, the private repository, and project files outside
  the repository, including session handoffs after 2026-11-21 (`TFM_SESSION_HANDOFF_202611xx` in the project
  documents) and `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`.
- Main-tree `logs/` other than the `logs/e2e_session/` file names in S6 and the files read there; `logs/beta_relay/`
  was matched by name only.
- Worktrees other than e2e-map, e2e-vote, selfplay-nn, anchor-brief2, screen-dupdraw, ch14-learn and
  practice-streams `data/`; the ~90 other directories under `~/tfm_worktrees/` and most of `~/agent_lanes_20261130`
  beyond the `loop_runs/` grep; `/mnt/scratch` beyond the `find` in S2.
- Main-tree result directories from pipeline runs before November 2026 (`models/`, `results/`, `results_archive/`,
  `diagnostics_outputs/`, `predictions/`, Optuna studies): earlier Steps 3-6, Chapter 13 and Phase 3A selfplay
  runs, and the dataset size each used. Their ranges are UNVERIFIED (§2 limits).
- `~/miner_*`, `~/skipsw_run_*` beyond the files listed in S5, and any Step 1 Optuna study contents.
- `docs/archive/`; the full prior-record sweep (carried from the plan, not re-run).
- The three `draw_5000` cycles in `chapter13_cycle_history.jsonl` were not traced.
- No draw value was read; no hit count was recomputed. Every range above comes from run records and dataset dates.
