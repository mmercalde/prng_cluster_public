# s896a: an independent attack on s893a and s894a

Base `1238a39` (first command, matched). Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s896a_inputs`, exit 0, no output. No program changed. My script is `attack_check_s896a.py` and its output is `attack_check_s896a_output.txt`; both are in this folder. Its method differs from s893a's: there is no spy. Each real function is judged by the values it gives on draws planted in the kernel's frame, with another seed, skip 5 and 2, anchors 0 and 6, and one or two sessions. It ran in a `git archive HEAD` tree under `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0`, exit 0. No test file was run, so the path grep for test files did not apply. The grader refuses output under `/tmp` (R21), so the tree and the work folder were in `~/s896a_scratch/` and `/tmp/s896a_tree.*`, outside every repository. Both were removed at the end. Nothing here measures hit rate, and nothing is judged by whether a seed is found. Nothing was blocked or refused.

## Prior record

- **Searches** (worktree at `1238a39`): `grep -l -- TERM docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/DAILY3_CONSUMER_CONTRACT_v1.md docs/S111_IMPLEMENTATION_PLAN_FINAL.md` and `grep -rl -- TERM docs/exchange/`. The terms were: `combined-container order`, `deliver_skip_range`, `skip_best`, `anchor_holdout_guard`, `residual_mean`, `offset = train_history_len`, `separate session|combined.*prohibited`, `Uniform 4000`, `run H`.
- **ALREADY RECORDED:**
  - Session separation (Beta rulings, 2026-07-30/31): "combined-container order carries **no PRNG-advance meaning**", and combined-session sieving is "prohibited by default" (`docs/BACKLOG.md:105-116`; `docs/CHAPTER_1_WINDOW_OPTIMIZER.md` §8.3.1). The combined option is still sampled (`docs/TODO_CONSOLIDATED.md:977`; `window_optimizer.py:216-220`).
  - With the switch off, the miner sieves skip [0, 16], while the NPZ skip columns keep the trial's requested pair (Beta `X-MINER-SKIP-SWITCH_R1`:54).
  - The locked D5 projection: the miner validates the skips and then discards them (`miner/range_miner_npz_writer.py:370-378`).
  - S111's reason for the per-survivor skip (`holdout_quality.py:30-33`; S110 changelog :30-45).
  - O1 in `docs/CHAPTER_6_AUDIT.md:70-80`.
  - Everything the two pages list as recorded.
- **NEW:** the 19/34 split (s893a says 20/33). Eight places s893a missed (Part 1.3, and the anchor guard in row 19). The link between the miner's off road and Step 3's `skip_min`. The session-gated vote (Part 2).
- **CHANGES A RULING:** the "offset = train_history_len" law (`TB_RULING_WINDOW_ANCHOR_SEQUENCING.md:53-55`), as s893a says. Carrying the skip through the miner changes the locked D5 projection.
- **Not searched:** the hosts, ser8, the private repository, `logs/`, git history, and every dataset, pointer, draw and ledger file.

## 1. Each claim

| # | Claim | Verdict |
|---|---|---|
| 1 | (a): output `g+s+i(s+1)` on place i of the trial's filtered rows (miner) | STANDS. The kernel has a rate of 1.00 at s=5, A=6 and at s=2 with two sessions. |
| 2 | The same on the PWC road | STANDS on the new-key routes (`persistent_worker_coordinator.py:449-460`; `sieve_filter.py:595-626`, g=0). WRONG for a legacy job carrying `offset`, where the key does both jobs, so g = A (`sieve_filter.py:595`, `:628`, `:311`). The legacy road gives a rate of 0.04 at A=6. I did not trace which live route still sends it. |
| 3 | Best skip by strict `>`, so a tie keeps the lowest | STANDS (`prng_registry.py:985-990`) |
| 4 | (b) is the reverse frame; the forward skip is the one that continues | STANDS. The reverse frame lays output j on window row W−1−j, so its skip is a stride read backwards and cannot be continued into the holdout. A bidirectional survivor passes each frame at its own best skip, and nothing requires the two skips to be equal (in my run: forward 5, reverse 3). |
| 5 | (c) hybrid: `skip_sequences` dropped at `extract_survivor_records` | WRONG in place. On the miner road it is dropped earlier, inside the miner's assembly (`range_miner_npz_writer.py:370-378`, merge `:942`). |
| 6-9 | (d), (e) and (g) agree only when s=0, A=0 and the trial has all sessions; (f) never agrees | STANDS. 96/96, 1.000 and "equal True" only in that case; (f) gives 0.000 even then; every other case 0 or 1. |
| 10 | (h) the practice generator works in time order | OPEN (not rerun) |
| 11 | 20 inputs pair output i with draw i | WRONG: **19**. `residual_mean` = mean(outputs) − mean(draws) does not change under any exchange of draws (by run). Shuffles change exactly 19 trained inputs (plus the excluded `score` and `confidence`). |
| 12 | 33 more depend on which outputs are made | WRONG: **34** (the 33 plus `residual_mean`); the total of 53 STANDS. 20 of the 23 `batt_*` also depend on the order of the outputs. |
| 13 | Step 3's s is the trial's `skip_min` | STANDS, and it is worse than stated. On the default road (`use_range_miner: true`, `deliver_skip_range: false`, `agent_manifests/window_optimizer.json:275-276`) the kernel searched [0, 16] whatever `skip_min` says (`range_miner_worker.py:1294`). There, `skip_min` = `skip_max` does not give s. |
| 14 | Stepped constants reproduce the kernel | STANDS. My own stepped generator equals the processor form at (s, g) = (0,0), (5,0), (2,7). |
| 15 | Draw order alone repairs nothing | STANDS. Positions counted on the trial's rows in file order agree on 100% of rows in every case. |
| 16 | C3(i): about 15 lines in 2 files plus a 23rd array | WRONG. The miner discards the skip under a locked Beta projection, so carrying it needs `miner/range_miner_npz_writer.py` and that ruling as well. |
| 17 | C3 Step 6: about 8 lines | WRONG. Step 6 reduces the history to bare draws (`prediction_generator.py:2161`). The harness passes ints, padded with `None` past the seal (`e2e_vote_harness.py:306-316`). Counting trial-session rows needs session labels in both. |
| 18 | C1: group by (s, A, sessions) | OPEN as written. Sessions are not in the NPZ, and Step 3's histories are bare draws (`utils/dataset_histories.py:145`). |
| 19 | C2 must land with C1 and C3 | STANDS. Missed: with `anchor_holdout_guard: false` (`window_optimizer.json:278`), a window that reaches into the holdout makes the corrected target count the sieve's own fitted rows. |
| 20 | `prediction_generator.py` is not in `PROGRAMS`; item 26 refuses after a recipe change | STANDS (`agents/retrain_swap.py:42-49`; `retrain_check.py:474-482`) |
| 21 | Rulings touched | WRONG (incomplete): it misses the Beta session ruling of 07-30/31 and the D5 projection. |
| 22 | Owner question 3 (file order or time order) | WRONG as an open question. The Beta ruling already says combined order has no PRNG meaning. For one-session trials file order is time order. |
| 23 | s894a: every vote of a two-session date is counted against the other session | STANDS. With my own draws through the real harness and grader, case 1 gives 60/60 and case 5 gives 58/58, every one the other session of the same date. |
| 24 | Case 5: an edge inside a date grades a draw from before the seal | STANDS (05-16 midday) |
| 25-27 | "Yes" rows: the live loop's grading (`pool_contract.py:1001-1015`, `time_order_key` `:268`); `retrain_check` (`:554-562`); the sealed target (`prediction_generator.py:2180-2190`) | STANDS for the join only. The vote's content still carries s893a's position fault. |
| 28 | Run H: almost every counted pool was compared with the other session's draw | STANDS, from main alone. The block holds 904 midday and 903 evening draws (`docs/LEADS.md:795-806`), and every dual date is stored evening first (contract 4.1), so at least 1,806 of the 1,807. Also, by LEADS.md:775-779, run H's survivors came from a **midday-only** trial at offset 25, while Step 6 voted on the combined index at skip 0. A re-count joined by time would still not lay the survivors' own outputs on the draws. |
| 29 | The correction is complete at about 18 lines | STANDS for the join. The frequency control is one fixed pool, so it is not affected. The per-session views follow each row's own session once sorted. `prev_block_*` follows from the grader. Pinned sums in two tests, as stated. |
| 30 | Step 1 screen: the same join fault, off | STANDS. It also has s893a's position fault (`utils/step1_screen.py:407-414`: `seq[t]`, skip as burn-in, combined index). |

**Places in Part 1.3** (s893a left out the ones marked *missed*):

| Place | Finding |
|---|---|
| Step 2 (`scorer_trial_worker.py` v4.0+) | Not touched: it reads no draws (header :20-23; history arguments ignored, :170). |
| `reinforcement_engine.py:585-601` | Same fault, but only for bare-seed survivors; with Step 3 rows it takes Step 3's inputs. |
| `utils/step1_screen.py:407-414` | Same fault (*missed*) |
| `models/global_state_tracker.py` | Draws only, no outputs. By reading, 9 of the 14 depend on row order: `suspicious_gap_percentage`, the regime pair, the three marker variances, `high_variance_count`, `reseed_probability`, `temporal_stability`; 4 moved on my example. They are one value per run, so they change no ranking within a run. |
| `utils/dataset_histories.py:145` | Drops the sessions (*missed*) |
| Item 59 | Another fault (*missed*). The split is 0.8 of all rows, so it moves with every retrain. Under (f), row r gets output `skip_min + r − split`, so the same draw gets a different output number after each retrain. C2 cures this, because its positions depend on k only. |
| `agents/retrain_check.py` | The join is right; it takes Step 6's positions. |
| Attribution (`loop_attribution.py`, `attribution_cycle.py`) and selfplay | Take Step 3's inputs (by grep, not traced). |
| The miner's skip discard and its [0, 16] default | Both *missed* (rows 5 and 13) |
| Legacy PWC road, g = A | *missed* (row 2) |
| `anchor_holdout_guard` off | *missed* (row 19) |
| Step 6 and harness histories without sessions | *missed* (row 17) |

**Part 1.4.** The best skip is lost before the NPZ on every road and in both modes:
- PWC: `sieve_filter.py:332-340` writes it, and `extract_survivor_records` drops it.
- Miner: the worker emits it (`range_miner_worker.py:1418-1422`), and the assembly drops it.
- Hybrid: the same on both roads.

Nothing saved gives s:
- `skip_min` = `skip_max` gives it only where the kernel searched that pair, which is not the default miner road.
- `trial_number` and the trial record give the sessions and the requested pair, not s.
- `optimal_window_config.json` holds one configuration, not one per survivor.

s can be **recomputed exactly** from what the NPZ keeps (`window_size`, `offset`) and the run's searched range. With a fixed window size, a rate is a monotone function of the match count, so the kernel's choice (first strict best) is reproduced. **No 23rd array is needed.**

## 2. Answers to Part 2

1. **Order.** "Order alone repairs nothing" survives my attempt to refute it. The lead's thought is **true**: on one session, the filtered rows stand in time order, so with positions counted on the trial's own rows the question of which session comes first falls away for Steps 3 and 6. What is left of question 3:
   - **A both-session trial:** the Beta ruling of 07-30/31 says such a sequence has no PRNG meaning. It also cannot be continued live: after a whole date, the next row in file order is the next evening, but the next draw is the next midday. The honest answer is to refuse such trials in Steps 3 and 6, not to define an order for them.
   - **Practice stream:** use one session, or `consumption_order: file_order`.
2. **Sessions.** Under s893a's sketch, every survivor still votes for every target. A midday-only survivor would vote its next *midday* output for an evening draw: a forecast for another draw.
   - **Pools of several trials:** these need per-survivor s, A and sessions. Only A is in the NPZ.
   - **Training target, holdout with both sessions:** C2 judges each survivor on its own session's rows, so the labels of different survivors measure different draws.
   - **Walk-forward vote t (by time):** a midday survivor has no vote when draw t is an evening. Under today's abstention rule (`empty_pool: error`), a pool made only of such survivors stops the grader.
   - **The two smallest honest ways:**
     - (A) A session-gated vote: Step 6 lets a survivor vote only for a target in its trial's sessions, and abstains with a stated reason otherwise. This needs per-survivor sessions (a 24th array, or the trial record by `trial_number`).
     - (B) **One session per run**, which is what the Beta ruling makes production. The whole loop runs on one session's rows, and the session is one value per run.
   - **Recommendation: (B).** It needs no per-survivor session and no order rule.
3. **The two pages together.**
   - They do not contradict each other. s894a fixes **which draw** a vote is for, and s893a fixes **which output** is voted. Each is needed. s894a can land first and alone: it matches the live loop and changes no model.
   - C3 then needs the harness to hand Step 6 the history's sessions, which neither page lists.
   - Under way (B), with a one-session dataset, file row t is time place t, so s894a's fault cannot occur in those runs. It stays needed for the pooled walk-forward and the gate (`configs/walk_forward_gate.json:29`, `"sessions": "pooled"`).
   - `retrain_check.py:562` must change with s894a, as s894a says.
4. **Smaller corrections, and the switch.**
   - Cut C3(i) (the 23rd array and the miner change) and recompute s in Step 3.
   - Cut the session bookkeeping of C1 to C3 by taking way (B).
   - Keep the anchor-guard check (row 19).
   - **The switch.** For: the yardstick rule, point 4, keeps today's way as a measurable baseline, and stored models and item 26 keep meaning. Against: today's way is not a design choice but a mismatch with the sieve, and a switch shipped off leaves a known fault on in every real run (owner directive, principles 1 and 6). **Recommendation:** ship the switch, on in practice workspaces at landing, as with recent items; turning it on for real draws is the owner's call.
   - **Effects:**
     - Stored models are trained on today's positions, so they need a retrain.
     - Item 26 refuses the first comparison after the change (the recipe changes).
     - The 300-draw records are unchanged.
     - The training history records the setting.
     - s894a touches no model and no recipe.
5. **Rulings missed:**
   - Beta session separation, 07-30/31 (`docs/BACKLOG.md:105-116`).
   - The D5 locked projection (`range_miner_npz_writer.py:370-378`).
   - **S111:** its reason was that the target "MUST use the same skip the sieve found" (`holdout_quality.py:30-33`), replacing a uniform hard-coded 4000. That reason **still holds**, and it calls for the skip as a stride. The way it was built (a one-time burn-in from output 0) does not meet its own reason. Dropping the offset was not argued; it came with the replacement.

## 3. Smallest set, in landing order

1. **s894a as written:**
   - Files: `scripts/diagnostics/e2e_vote_harness.py`, `scripts/diagnostics/e2e_grader.py`, `agents/retrain_check.py`; about 18 lines, plus the pinned sums in 2 tests.
   - Beta review, because the grader serves runs that count.
   - The B203 gate test waits for it.
2. **Positions for one-session runs** (C1 to C3, cut), behind `sequence_alignment` (on in practice). About 75 lines in all:
   - `survivor_scorer.py`: strided generation at trial positions (about 25 lines).
   - `full_scoring_worker.py`: per-survivor A and recomputed s; holdout continuation `s+(k−A)(s+1)`; refuse a window that overlaps the holdout and a both-session trial (about 30 lines).
   - `utils/dataset_histories.py`: histories built from the run's session (about 6 lines).
   - `prediction_generator.py`: count the history's session rows and vote for the next draw of that session (about 10 lines).
   - `e2e_vote_harness.py`: pass the session labels of the history (about 4 lines).
3. Later, outside this set: correct `utils/step1_screen.py` before it is switched on, and remove the both-session option from `session_options` (row TODO:977).

**Questions for the owner:**
1. Should Steps 1 to 6 run on one session at a time, as Beta's ruling of 2026-07-30/31 makes production, so that no survivor votes for another session's draw? Recommendation: yes.
2. Should Step 3 recompute each survivor's skip from its window, rather than add a 23rd NPZ array and change the miner's locked projection? Recommendation: recompute.
3. Does a ruling replace "offset = train_history_len" with "the continuation is the trial's own row count from the window's first draw, times the stride"? Recommendation: yes.
4. Should the new positions ship on in practice and off for real draws, with the first real retrain put live once by your hand, since item 26 cannot compare it? Recommendation: yes.
5. Should run H's pools be counted again by time? Recommendation: no. Its pools were voted at the wrong outputs as well, so a re-count would describe neither frame.

ATTACK: claims 30, stands 20, wrong 8, open 2; places missed 8; 23rd array needed no; smallest set 7 files, about 93 lines; questions for the owner 5
