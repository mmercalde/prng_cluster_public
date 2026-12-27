# s893a: which of a survivor's output numbers belongs to which draw

Base `1238a39` (checked first; `git rev-parse --short=7 HEAD` = `1238a39`). Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s893a_inputs`, exit 0, no output (one file, Beta's text of 11:12 AM; it is about Chat/Code communication and says "Training-data alignment remains our primary technical development priority"; nothing in it is used here). Investigation only: no program changed. Proof and scratch folders: one temporary `git archive` tree `/tmp/s893a_tree.GPwIy2`, removed. Nothing here measures hit rate. Nothing is judged by whether a seed is found.

## Prior record

**Searches run** (worktree at `1238a39`):
`grep -il -- "<term>" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` and `grep -ril -- "<term>" docs/exchange/`, with the terms `skip_best`, `between every draw`, `best_skips`, `train_history_len`, `evening.*before.*midday|evening precedes|evening stored`, `stepped|jump-ahead`. I also ran `grep -n` on the named rows and sections of `docs/TODO_CONSOLIDATED.md` and on `docs/drafts/practice_run_20261225/`.

**Documents that already record this subject, and what each one covers:**

| Item | Label | Where |
|---|---|---|
| CPU reference burns the skip once; the kernel burns it between draws; they agree only at skip 0 | ALREADY RECORDED | `docs/BACKLOG.md` 8.1 (`:157-170`); `docs/KNOWN_ANSWER_VALIDATION_INVENTORY.md` §5 (`:297-337`); `docs/CHAPTER_4_AUDIT.md` S1 (`:136-140`) |
| `holdout_features` uses `skip_min` as a burn-in with no train-length offset | ALREADY RECORDED | `docs/CHAPTER_4_AUDIT.md` S1; `docs/CHAPTER_6_AUDIT.md:70-76` |
| `skip_best` has no producer, so the value used is the trial's `skip_min` | ALREADY RECORDED | `docs/CHAPTER_6_AUDIT.md:73`, `:336` |
| Per-seed sieve rates are not Step 3 inputs | ALREADY RECORDED | `docs/CHAPTER_4_AUDIT.md` S2 |
| The file is stored evening before midday; the reverse pass is the window reversed; consumers assume "index = output position" | ALREADY RECORDED | `docs/DAILY3_CONSUMER_CONTRACT_v1.md` 4.1, 4.2, 4.4, 4.5 |
| The target and the inputs that compare with draws are computed in file order, not time order | ALREADY RECORDED | `docs/TODO_CONSOLIDATED.md:892` (parked, s880a) |
| A separate initial generator phase from the gap between draws; trace Step 6 too | ALREADY RECORDED | Beta `docs/exchange/from_beta/X-REVERSE-SIEVE_R2_BETA_REALIGNMENT.md` §2 (`:55-72`) |
| `offset = train_history_len` is a "consumer continuation law"; "Any change there needs its own ruling" | ALREADY RECORDED; a change here CHANGES A RULING | `docs/TB_RULING_WINDOW_ANCHOR_SEQUENCING.md:19`, `:53-55`; `docs/TB_RULING_WINDOW_ANCHOR_V1_1_DESIGN_GATE_CLOSED.md:26` |
| Per-survivor skip in place of the uniform offset (S111) | ALREADY RECORDED | `docs/S111_IMPLEMENTATION_PLAN_FINAL.md` (approved `:6`; table `:474-482`) |
| B203 (Step 2 off/on, first gate case) and B235 (item 26 retrain check) | ALREADY RECORDED, not changed | `docs/TODO_CONSOLIDATED.md:588`, `:618` |
| One formula for all eight places (table below); the window's place and the trial's sessions put into that formula; the 2025-12-25 practice run had this shape (skip 3, offset 25, midday only, `CONVERSATIONS_20261225.md:24`) | NEW | this page |
| The order inputs number 20 among the 89 trained inputs, not 19, and 33 more depend on which outputs are made | NEW (s880a took "19" from its brief unchecked, `docs/drafts/docs_set3_s880a/REPORT_s880a.md:36`) | this page, Part 1 (d) |
| Draw order alone repairs nothing | NEW | Part 3 |
| Stepped constants reproduce the kernel's outputs exactly through the existing `java_lcg_cpu` | NEW (an untested sketch, checked on made-up numbers) | Part 3, check output |

**Not searched:** the host and the rigs, ser8 archives, the private repository, project files outside the repository, `logs/e2e_session/` (owner ruling files), git history, and every dataset, pointer, draw and ledger file (forbidden to read).

## Part 1. The table

Notation. `s` is the skip. `g` is `generator_phase`, the kernel's `offset` argument, pinned to 0 (`miner/range_miner_worker.py:600-622`). `A` is `window_anchor` (the NPZ `offset` array). `W` is the window size. `F` is the trial's list of rows after the session filter, in file order. `k` is a row's place in `F`. `r` is a row's place in the whole file. `split = int(0.8·N)` over all N rows of the file (`window_optimizer.py:759-761`). Output number 0 is the first output after the seed state; this is how `java_lcg_cpu(skip=0)` counts.

| Row | Draws read, and in what order | Its draw number 0 | Output number laid on draw i | Skip used, and where it comes from | file:line |
|---|---|---|---|---|---|
| (a) constant kernel, forward | `F[A:A+W]`; the session filter, then file order (evening before midday) | the window's first row, `F[A]` | **`g + s + i(s+1)`**, i = k − A | loops over `skip_min..skip_max`; best skip by strict `>`, so a tie keeps the lowest; written to `best_skips` | `prng_registry.py:974-989`, `:1001`; `miner/range_miner_worker.py:908`, `:932` |
| (b) the same, reverse | the same window, reversed | the window's **last** row | `g + s + (W−1−j)(s+1)` on window row j | the same loop; its own best skip | `miner/range_miner_worker.py:1331`; `prng_registry.py:3134-3166` |
| (c) hybrid forward and hybrid reverse | as (a) and (b) | as (a) and (b); forward has **no phase argument** | on a hit, `Σ_{j≤i} gap_j + i`. A miss advances the forward kernel by `search_max` with no output and leaves the reverse kernel where it was | per draw: forward starts at `expected_skip = 5` and searches ±tolerance; reverse searches 0..tolerance. `skip_sequences` is **dropped** at `extract_survivor_records` | `prng_registry.py:1027`; `window_optimizer_integration_final.py:185`; `tests/phase6/known_answer_reference.py:244-258` |
| (d) Step 3 inputs, `extract_ml_features_batch` | `train_history` = rows `0..split−1` of the **whole file**; all sessions, file order, **no anchor** | file row 0 | **`i`** (consecutive) | **always 0**: `skip=0` is hard-wired, and `_cpu_batch_generate` uses 0 | `survivor_scorer.py:665-666`, `:891`; `full_scoring_worker.py:405-412` |
| (e) `holdout_hits` | `holdout_history` = rows `split..N−1`; all sessions | holdout row 0 = file row `split` | **`split + h`** (consecutive) | none: `skip=offset=train_history_len` is used as a start, not as a gap | `full_scoring_worker.py:310`, `:315`, `:402` |
| (f) target: `holdout_features` → `holdout_quality` | the same rows as (e) | holdout row 0 | **`s_meta + h`** (consecutive; no train offset) | `get_survivor_skip`: `skip_best` (never written), then `skip_min` **of the trial**, then 0. The kernel's best skip **does not reach here** | `full_scoring_worker.py:448-452`, `:506-510`; `holdout_quality.py:47`; `survivor_scorer.py:210`, `:441` |
| (g) Step 6 vote | `lottery_history` = the **whole** `daily3.json`, N rows | file row 0 | next draw ← **`s_meta + N`** | `scored` mode: the same `get_survivor_skip` on the row's features (= `skip_min`); otherwise `skip`/`metadata.skip`/`skip_hypothesis`/`default_skip` | `prediction_generator.py:950-985`, `:1307`, `:1314`; `agent_manifests/prediction.json:180` |
| (h) the practice stream's own generator | builds the dates and sessions in time order (midday, then evening); then **re-sorts** to file order (evening first) | the first draw **in time** | the default spec gives draw t (in time) = `burn_in + Σ(pre+anomaly+post of earlier draws) + pre_t`; for a constant `pre = s` that is `s + t(s+1)`, the kernel's formula **in time order** | `pre`/`post` per session in the spec | `scripts/practice/practice_streams.py:512-514`, `:547`, `:571`, `:329-371` |

**Which rows disagree with the kernel (a):**
- (d) agrees only when s = 0, A = 0 and the trial uses every session in the file.
- (e) agrees under those three conditions as well.
- (f) never agrees, not even at s = 0, because it starts at output 0 instead of output `split`.
- (g) agrees under the conditions of (d).
- (b) is a different frame by design (ALREADY RECORDED, contract 4.4).
- (h) differs from (a) on every two-session file. The generator works in time order and the kernel reads file order, so on each date the two rows exchange outputs. With one session, or with `consumption_order: file_order` (which already exists, `:512-513`), it agrees.

**(d), the inputs, counted on `models/feature_manifest.json` (v1, 89 trained):**
- **20 inputs pair output i with draw i:** `exact_matches`; `residue_{8,125,1000}_match_rate`; `lane_agreement_8`, `lane_agreement_125`, `lane_consistency`; `hundreds_`, `tens_`, `ones_digit_agreement`, `expected_digit_match_count`; `temporal_stability_{mean,std,min,max,trend}`; `residual_{mean,std,abs_mean,max_abs}`.
- **33 more do not pair, but depend on which outputs are made:** 23 `batt_*`, 4 `pred_*`, and `residue_*_{coherence,kl_divergence}` (6). A position correction changes all 53.
- `actual_mean` and `actual_std` depend on the draws only.

## Part 2. Shown by run

`align_check_s893a.py`; its output is `align_check_s893a_output.txt`. It ran in a `git archive HEAD` tree under `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0`, exit 0, with CUDA hidden.
- **The kernel:** the existing processor form, `tests/phase6/known_answer_reference.py` (`constant_sieve`, `generate_constant_stream`, `hybrid_forward_sieve`, transcribed by hand from the CUDA text).
- **The real functions:** `full_scoring_worker.score_survivors` (which gives (d), (e) and (f)) and `PredictionGenerator._build_prediction_pool`, called unbound on a stub with no model (g).
- **How the positions are seen:** a spy on the two `java_lcg` registry references writes down `(n, skip)` for every call and changes no value.
- **The survivor:** one made-up seed, `0x2B3C4D5E`, with draws made by the kernel's own convention.

What it printed, per function: how many rows got the same output number as the kernel.

| Case | (d) | (e) | (f) | (g) vote output number / kernel's |
|---|---|---|---|---|
| one session, A=0, s=0 | 40/40 | 10/10 | 0/10 | 50 / 50 |
| one session, A=0, s=3 | 0/40 | 0/10 | 0/10 | 50 / 203 |
| one session, A=0, s=7 | 0/40 | 0/10 | 0/10 | 50 / 407 |
| one session, A=10, s=3 | 0/40 | 0/10 | 0/10 | 50 / 163 |
| two sessions (evening stored first), both, A=10, s=0 | 0/80 | 0/20 | 0/20 | 100 / 90 |
| two sessions, both, A=10, s=3 | 0/80 | 0/20 | 0/20 | 100 / 363 |
| two sessions, midday only, A=10, s=3 | 1/80 | 0/20 | 0/20 | 100 / 163 |

In every case the kernel forward (a) found its draws at rate 1.000 with best skip = s. Passing `skip_best = s` (f′) changes only (f)'s burn-in, to `s + h`; it still meets 0 rows.

- **(h)**, two sessions, `pre = 0`: file row 0 (evening) used output 1 and file row 1 (midday) used output 0, while the kernel lays 0 and 1 on them. With `pre = 3`: 7/3 against 3/7.
- **(c)**, made-up gaps `[2,3,2,4,3,2,…]`: the hybrid found the sequence, and draw i met outputs `2, 6, 9, 14, 18, 21, …`. Step 3 receives none of it.

## Part 3. The corrections, in words (nothing is built)

**Common root cause.** Step 3 and Step 6 treat a row's place in the whole file as the generator's output number. They use the skip as a one-time burn-in, if they use it at all. The kernel lays output `g + s + (k−A)(s+1)` on place k of the trial's filtered list. The survivor's best skip is lost after the sieve: `window_optimizer_integration_final.py:185` keeps only seed and rate, and the record at `:3022-3029` has no skip. The trial's sessions are not in the NPZ either; of the window it keeps `offset` and `window_size` only.

**One shared piece (untested sketch; its arithmetic is checked in the output, 12 of 12 equal).** For a constant skip s the kernel's outputs form a java_lcg with stepped constants `A_s = a^(s+1)` and `C_s = c(1+a+…+a^s)` mod 2^48. So `java_lcg_cpu(seed, n, skip=j, a=A_s, c=C_s)` gives kernel outputs j..j+n−1 at g = 0. The skip argument keeps its meaning as a starting position (Beta's distinction, X-REVERSE-SIEVE R2 §2), and the same holds for the existing torch reference, which takes `a` and `c`. This is one helper of about 10 lines, next to `_generate_sequence`. It works for java_lcg only; other families would generate `(s+1)·n` outputs and slice them. TFM sieves java_lcg only (CLAUDE.md §7).

**C1, the 53 inputs (20 pairing, 33 position).**
1. Cause: as above, through (d).
2. Correction:
   - `extract_ml_features_batch` takes, per survivor, `(s, A, sessions)`. It groups survivors by that triple, keeps the train rows of `F` from place A to the split, and generates them by the helper starting at 0.
   - Changes: `survivor_scorer.py` (about 30 lines: batch, `_cpu_batch_generate`, `_generate_sequence`) and `full_scoring_worker.score_survivors` (about 10 lines, passing the metadata).
   - Rows before the anchor, two ways. (A) Leave them out: the kernel puts nothing there. (B) Run the generator backwards (the LCG can be inverted). **Choice: (A).** (B) extrapolates beyond anything the sieve tested.
3. Together or alone: it needs C3's s and the sessions. On its own it fixes only survivors whose trial had s = skip_min.
4. Every stored model was trained on today's positions.
5. The check: `align_check_s893a.py` gives (d) = N/N in all seven cases.

**C2, the target (`holdout_hits`, `holdout_features` → `holdout_quality`).**
1. Cause: (e) starts at output `split` and never strides; (f) starts at output `skip_min` and never strides.
2. Correction:
   - The holdout row of place k in `F` uses output `s + (k−A)(s+1)`; holdout rows of other sessions are left out.
   - Changes: `compute_holdout_hits_batch` (about 6 lines), and a start and stride argument through `extract_ml_features` (about 8 lines), applied on both of its calls (`full_scoring_worker.py:448`, `:506`; about 6 lines).
   - `holdout_quality.py` stays as it is.
3. Together or alone: it must land with C1 and C3. A target in kernel positions over inputs in file positions trains on a mismatch.
4. Effect: it changes `offset = train_history_len`. That law becomes "the continuation equals the number of trial rows from the window's first draw to the holdout's first", which equals `train_history_len` only when A = 0, s = 0 and the trial uses all sessions. It completes S111's per-survivor skip and does not replace it.
5. The check: (e) and (f) = N/N in all seven cases.

**C3, the survivors' advance (S1) and the skip that reaches it.**
1. Cause: the kernel's best skip, written in `best_skips` (`prng_registry.py:1001`) and handed on by the miner worker (`miner/range_miner_worker.py:1421`, `:2689`), is gone by `extract_survivor_records` at the latest. Step 3 gets the trial's `skip_min` instead. I did not trace the coordinator merge in between.
2. Correction, two ways.
   - (i) Carry the forward best skip through `extract_survivor_records`, the accumulator record and `convert_survivors_to_binary` as `skip_best`, which `get_survivor_skip` already reads first. About 15 lines in 2 files, plus **a 23rd NPZ array**.
   - (ii) Leave the NPZ alone and have Step 3 work out the best skip again from the window (`load_residue_window`, with the kernel's strict-`>` tie rule).
   - **Choice: (i).** The value already exists, and (ii) would be a second copy of the kernel's selection rule. If the owner refuses the 23rd array, take (ii).
3. For a bidirectional survivor use the forward skip. The forward frame is the one that continues into the holdout.
4. **Step 6, (g):** the same helper is used at `prediction_generator.py:1307-1314` (about 8 lines). The next draw of the trial's session uses output `s + (|F_all| − A)(s+1)`. `prediction_generator.py` is not in item 26's `PROGRAMS` list (`agents/retrain_swap.py:42-49`), so changing it does not change the recipe.
5. The check: (g) gives the kernel's number in all seven cases.

**Does draw order alone repair anything?** No.
- The kernel itself reads file order (`miner/range_miner_worker.py:908`, `:932`), so in the kernel's own frame file order *is* the sequence. Every disagreement in Part 2 is about position, not order.
- Reordering Step 3 alone into time order would break the one case that agrees today (s = 0, A = 0, all sessions). It would leave s and A wrong.
- Order matters only where the generator's order is not the file's order, as in (h). That question belongs at the kernel's reader (`load_residue_window`) and at Steps 3 and 6 together, or in the practice spec (`consumption_order: file_order`, a setting that already exists).
- No re-sort of the dataset is proposed.

**What this does to stored models, item 26 and finished runs.**
- Records of finished runs stay as they are.
- Following the yardstick rule (CLAUDE.md, point 4), the correction would sit behind a setting with today's behaviour as the default: for example `sequence_alignment: file_row | kernel` in `agent_manifests/full_scoring.json`. Rows scored with `kernel` would be stamped, as LL-1/LL-2 stamps them (`full_scoring_worker.py` end of `score_survivors`).
- Because `survivor_scorer.py`, `full_scoring_worker.py` and `holdout_quality.py` are in `PROGRAMS`, and the setting would be in the manifest defaults, `data_context.retrain_recipe` changes. `agents/retrain_check.py:478-479` then refuses the comparison ("the recipe has changed since the live model was made"), and by item 26's rule the live model stays.

**Rulings it touches:**
- S111: completed, not replaced.
- "offset = train_history_len": changed; Beta's ruling says it needs its own ruling.
- No re-sort of the dataset: kept.
- Separate sessions: kept; the filter stays in `load_residue_window` alone (D6). Step 3 needs the trial's sessions.
- The frozen 22-array NPZ: touched only by C3 (i).
- B203 and B235: their first real cases would run on new positions.

**Questions only the owner can answer:**
1. May the NPZ gain a 23rd array (`skip_best`), and how should Step 3 learn each survivor's sessions: a 24th array, or the trial record through `trial_number`?
2. Does a ruling replace "offset = train_history_len" with the formula above?
3. Is the sequence the file order (what the kernel reads today) or time order? This decides (h) and the parked note of `TODO_CONSOLIDATED.md:892`.
4. After the correction, the first retrain cannot be compared by item 26 (the recipe changes). Is it put live by your hand once, or judged another way?
5. Variable-skip (hybrid) survivors: which gap continues into the holdout and the vote? Today they vote with `skip_min` as a constant ("S2.7 shortcut, TODO #6", `prediction_generator.py:958`).

ALIGNMENT 1-3: rows of the table 8, disagreeing with the kernel: d (unless s=0, A=0, all sessions), e (the same), f (always), g (unless s=0, A=0, all sessions), h (two-session files); b and c are other frames; order alone repairs no; corrections 5 files (survivor_scorer.py, full_scoring_worker.py, prediction_generator.py, window_optimizer_integration_final.py, convert_survivors_to_binary.py), about 95 lines; rulings touched: S111 (completed), offset = train_history_len (changed), frozen 22-array NPZ (C3 i), separate sessions and no re-sort (kept); questions for the owner 5
