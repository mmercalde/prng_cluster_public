# DESIGN + STAGE 2 REPORT: practice streams, measured switches, and a scout model (2026-11-23)

> **Note added on the main landing (2026-12-04, task s90a).** This note is the branch record of
> `f2c3b1e`, kept as written. One part is superseded: the single `out_dir` of section 2.3. On main,
> `write_practice` takes a learner's workspace (published draws only) and a separate truth folder
> (full stream, truth, seeds, controls, manifest), refused before anything is written if it sits in
> the workspace or on a real-stream path (Beta `X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md` Q4). The CLI
> flags are `--workspace`, `--truth-dir`, `--holdout`, `--controls-seed`. Line numbers below cite the
> branch file. Record: `docs/drafts/item6_v1/READY_s90a-practice-lib_20261204.md`.

Window `prac`, worktree `practice-streams` at `41ad509`, branch `practice-streams`, uncommitted.
Task: `logs/e2e_session/TASK_MASK_PRACTICE.txt` and `TASK_MASK_COMMON.txt`, under
`OWNER_GO_piece_matcher_practice_streams_20261123.txt` (18:03).

**Basis and order.** `OWNER_DIRECTION_mask_plan_and_switches_20261123.txt`, last paragraph (owner 18:46,
"Sounds solid"):
- the ML is the scout and PIECE-MATCHER's exact search is the judge;
- a found mask becomes a switch;
- the proof stays pool hits above `k/1000` on unseen draws;
- first come practice streams carrying the one candidate mask on record;
- then the two anomaly windows, with pools graded on the draws that follow.

**Applied since the previous version:**
- **`LEAD_CORRECTION_mapping_prior_record_20261123.txt` (19:05).** The one-output-versus-three-digits question
  is ALREADY RECORDED and was VOIDED as an objection in 2026-08 (§0 below). The rung that emits the same seeds
  both ways is a **measurement** of pool hits and rank, nothing more. Any alternative is a flag-selectable
  configuration with today's algorithm as the baseline, and only if a measurement asks for it. Earlier wording
  in this note that read as an objection to the sieve's mapping has been removed. Also from the correction: the
  repo's synthetic generators were read in full and are surveyed in §2.4.
- **`OWNER_RULING_selfplay_contract_not_binding_20261123.txt` (18:57).** `CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`
  is a Beta rule, not binding. One rule is kept on its merits, as a leak control and a declared setting: **a
  candidate is never judged on the draws it is later tested on.** It is applied in §1, §5 and §6.

## Plain summary

1. **No hit rate was measured, on practice or real draws (0 pools graded).** No pipeline step ran, and no GPU or
   rig was used. The real `daily3.json` was opened only for its date and session skeleton, in the benchmark
   (`practice_streams.py:294-314`). The tracked `synthetic_lottery.json` was read for item 6.
2. **The mapping question is a measurement, and nothing else.** TFM already handles digit structure in two
   places:
   - the sieve admits candidates that emit the published three-digit value (`prng_registry.py:984`; Chapter 2
     lane table, "full published value");
   - the scorer measures digit agreement per position (S119, `survivor_scorer.py:426-436`, `:616-621`).

   The 2026-08-08 re-evaluation voided the H-B objection and withdrew D.4
   (`CLAUDE_CODE_REPORT_ATTACK_PLAN_BLACKBOX_REEVAL.md:168-237`, `:392-404`). Stage A therefore measures the
   **current** loop (sieve, S119 features, ranking, pools) on practice streams carrying the candidate mask, by
   pool hits and rank against `k/1000` and the controls.
3. **Stage 2 library, built and self-tested** (CPU, `taskset -c 6,7`):
   - `scripts/practice/practice_streams.py`, 708 lines;
   - **21 of 21 gates pass** (1.3 s, peak RSS 93 MB);
   - **37 of 37 mutants** are killed by their credited assertion (19.0 s, 92 MB). Report:
     `data/practice_selftest/mutants_20261123T190301/report.json`.

   No generator is re-implemented: all outputs come from `prng_registry.get_cpu_reference` at `skip=0`, with
   striding on the host. The output matches the kernel-semantics values in `KNOWN_ANSWER_VALIDATION_INVENTORY.md`
   §5 exactly.
4. **Built on the existing generators.** `java_nextint`, a new construction, reproduces `java.util.Random.nextInt(1000)`.
   That is the call the repo's own `synthetic_pattern_generator_enhanced.py:31-42` makes. The gate checks it
   draw for draw against that file's `JavaLCG` class (50 of 50 draws, 3 seeds).
5. **Two defects found in my own code and fixed during the mutation runs** (§8):
   - the rejection loops could spin forever; they are now bounded by a declared `max_rejections`;
   - the mutant runner crashed on a hung gate; a timeout is now recorded and never credited as a kill.
6. **NEW fact about the pre-S112 testbed.** The tracked `synthetic_lottery.json` (5,000 records, sha256
   `9727f24233cab790…`) equals the output of `synthetic_pattern_generator_enhanced.py` at seed 42 on **5,000 of
   5,000 draws** (regenerated in memory, no file written). It is **not** the unmasked java_lcg seed-12345 stream
   that `synthetic_lottery_metadata.json` describes; that file is written by the separate
   `generate_synthetic_lottery_CORRECT_FORMAT.py`. The enhanced generator mixes three things:
   - 70% Java `nextInt` LCG draws, with skip modes switching every 500 draws (constant {3, 5, 7}, and a skip set
     by the previous output);
   - 30% numpy uniform draws;
   - statistical biases and a drift, applied on top.

   So the S112 baseline "CatBoost R² = 0.0046 on synthetic Java LCG" (`SESSION_CHANGELOG_20260226_S112.md:11`)
   was measured on that mixed stream. This is stated as a fact about provenance. It is no verdict on S112.
7. **Absent:**
   - the 2026-11-14 "masking reference requests" (searches S9–S10);
   - the `sbi` package.

## 0. The mapping question, as already recorded (lead correction)

| Record | What it says |
|---|---|
| `CLAUDE_CODE_REPORT_ATTACK_PLAN_FROM_PROCEDURES.md:373-374`, `:576` (2026-08-08) | raised H-A (one value per draw, formatted into digits) against H-B (one selection per digit) |
| `CLAUDE_CODE_REPORT_ATTACK_PLAN_BLACKBOX_REEVAL.md` Item 2, `:168-237` (same day) | **VOID on both grounds.** (1) Under mimicry the predicate asks whether a candidate *emits the published number*, which is well-posed however the machine assembled it (`:177-199`). (2) The repo had already engaged H-B in the scorer (`:201-227`) |
| `survivor_scorer.py:426-436` (and the vectorised twin `:616-621`), S119 | `hundreds_digit_agreement`, `tens_digit_agreement`, `ones_digit_agreement`, `expected_digit_match_count`, "additive alongside CRT lanes — do not remove CRT until ablation confirms redundancy" |
| BLACKBOX_REEVAL D.4, `:392-404` | the per-selection kernel was **withdrawn**. Sieve strategy is reserved human authority (skill §2.13) |
| `PITFALL_STATE_RECOVERY_YARDSTICK.md` | this is one of the recorded instances of the state-recovery pitfall |

**What this design does with it.** Rung 0 and stage A are measurements of the current loop on practice streams:
- pool hits and rank against `k/1000`;
- shuffled, uniform and reseed-every-session controls.

No sieve change is proposed. If a measurement ever asks for an alternative, it enters as a flag-selectable
configuration, default off, with today's algorithm as the baseline, under the switch register of §4. Changing
the sieve predicate is your decision (skill §2.13).

## Prior record

**Searches run** (worktree at `41ad509`; `/bin/grep`):

| # | Command | Scope | Hits read |
|---|---|---|---|
| S1 | `/bin/grep -rlniE 'synthetic\|test_known\|practice stream\|known generator\|mask(ing\|ed)'` | `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/` | file list (72); the "mask" hits are code masks |
| S2 | `/bin/grep -niE 'synthetic\|practice\|known[- ]answer\|planted'` | LEADS, BACKLOG, TODO, `TB_RULING_*`, WP-3 proposal, pitfall doc | `TODO_CONSOLIDATED.md:130`, `:164`, `:219`; `BACKLOG.md:167-170`; `TB_RULING_S176_WATCHER_KPI.md:188-199`, `:562`; pitfall §4–§6 |
| S3 | read **in full** (lead correction) plus `git log --format='%h %ad %s' --` each | the 7 named synthetic generators | §2.4. History: six from the initial commit `0101306` (2025-11-29); `synthetic_draw_injector.py` from `a7c13f7` (2026-01-12, Chapter 13 Phases 1–6) |
| S4 | `find … -iname '*test_known*'`; `ls synthetic*.json` | main tree | no `test_known*`. `synthetic_lottery.json`, `_v2`, `_simple`, `_fullstate`, `synthetic_holdout*.json`, `synthetic_lottery_metadata.json` (untracked, Nov–Dec 2025) |
| S5 | `/bin/grep -rnE 'synthetic_pattern_generator_enhanced\|synthetic_lottery_metadata'` | `docs/` | **none** outside this note, so item 6 of the summary is **NEW** |
| S6 | read | `CLAUDE_CODE_REPORT_ATTACK_PLAN_FROM_PROCEDURES.md` A.1–A.8, B.0–B.7, C.1, C.5; `CLAUDE_CODE_REPORT_ATTACK_PLAN_BLACKBOX_REEVAL.md:1-30`, `:168-260`, `:392-404`; `survivor_scorer.py:405-445`, `:612-622` | §0 |
| S7 | read | contract §0–§4.3; inventory §0, §5; `prng_registry.py:150-400`, `:958-1084`, `:4185-4197`; `SKIP_SEMANTICS_SEARCH_v1.md` §0.1, §1, §2; fact file `:155-175`, `:1208-1232` | as cited |
| S8 | read | e2e map (in full); grader READY note; run-H RESULT head | as cited |
| S9 | `/bin/grep -rlsiE 'mask'`, and a `reference\|paper\|literature` co-occurrence | main `logs/*/`, every worktree's drafts, memory dir | only `TASK_MASK_*` and unrelated hits |
| S10 | `/bin/grep -c -iE 'masking\|masked output'` | the newest 200 session transcripts, 2026-11-12…14 | code wording only; no masking reference request |
| S11 | read | `PM_RECORD_INDEX_20261123.md` §summary, §2, §4, §5, §6; `PM/extract/policy.py:1-160` (read-only); `PM/kernels/build.py:291-295` | M1–M19, O1–O7, L08 and L03; tight bands are start-to-start offsets |
| S12 | `/bin/grep -rn deliver_skip_range` | `*.py`, `*.json` | `miner/range_miner_coordinator.py:2770-2790`; `agent_manifests/window_optimizer.json:273`; `utils/step1_search_ledger.py:228`; `scripts/extract_miner_bundle.py:532-534` |
| S13 | read | `OWNER_RULING_selfplay_contract_not_binding_20261123.txt`; `LEAD_CORRECTION_mapping_prior_record_20261123.txt` | applied above |
| S14 | read | `RESULT_SKIP_SWITCH_RIG_RUNS_20261122.md:217-262` | rig timing |
| S15 | web, one query (no project detail sent) | arXiv | 2502.10390; 2510.26792 |

**Labels:**

| Item raised here | Label |
|---|---|
| One output `% 1000` against three outputs, one digit each | **ALREADY RECORDED** (§0); VOIDED as an objection. Here it is only a measurement |
| Per-digit sieve kernel (D.4) | **ALREADY RECORDED**, withdrawn (`BLACKBOX_REEVAL.md:392-404`). **Not proposed** |
| Registry references at skip 0; no `full_state` | **ALREADY RECORDED** (inventory §5; contract §2) |
| Candidate mask and leads L08/L03 | **ALREADY RECORDED** (PM index) |
| Practice library, `pm_tight_spec`, `rung0_arms`, `java_nextint`, controls, rejection cap | **NEW** |
| `synthetic_lottery.json` = the enhanced generator at seed 42, not the metadata's stream | **NEW** (S5) |
| Switch register (§4), on the `deliver_skip_range` pattern | **NEW**; the pattern is **ALREADY RECORDED** |
| Leak rule "never judged on the draws it is later tested on" as a setting | **ALREADY RECORDED** as an owner-accepted rule (18:57). Its use here is **NEW** |
| Scout model (§5); graded run around the anomaly dates (stage C) | **NEW** (owner direction 18:46). Stage C is a real-data run and needs your go |
| **CHANGES A RULING** | **none.** Q3 option (c) touches TASK_COMMON rule 4 and goes to you |

**Not searched:**
- the host outside the repo and worktrees (except the memory dir and the S10 transcripts);
- ser8, the private repository, project files outside the repository;
- rig trees;
- `docs/exchange/` bodies;
- `CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md` itself (the ruling and the lead's position were applied as
  written);
- PIECE-MATCHER beyond S11.

## 1. The agreed order, as stages

| Stage | What | Data | Gate | Status |
|---|---|---|---|---|
| **A** | Practice streams carrying the candidate mask: `pm_tight_spec` × digit rule {mod10, hi} × φ {0,1,2} × generator {`lcg32` (as L08), `java_lcg` (as L03)} × R seeds, plus the rung-0 twins `rung0_arms` (same seeds, `a_mod1000`). Each has shuffled, uniform and reseed-every-session controls | practice | none for the data | **built** (§2) |
| **A-run** | The **current** TFM loop on stage A streams, with today's settings and no switch: Step 1 sieve, Step 3 (including the S119 digit features), Step 5 ranking, Step 6 pools. Graded by pool hits and rank against `k/1000` and the controls, on held-out practice draws | practice | your go (GPU sieve) | designed |
| **B** | Only if the A-run's measurement asks for one: a flag-selectable alternative configuration, default off, with today's algorithm as the baseline, registered in §4. Candidates are drawn from existing parameters first: session filter, window offset, per-session `skip_min`/`skip_max` (stride 6 midday, 36 evening), and the Step 5 feature set. Any sieve-predicate change is your decision (skill §2.13; D.4 is withdrawn) | practice | your go | **not proposed** until a measurement asks |
| **C** | Windows around midday 2019-04-29…05-03 and evening 2010-08-24…28, with today's configuration as the baseline arm, plus any registered configuration from B. Pools are graded on the draws that follow each window | **real** | **your go**; arms, windows and follow-on block declared first | designed |
| **S** | Scout model trained on practice streams (§5). It proposes; PM's exact search judges; a confirmed configuration enters the §4 register | practice; real only on your go | after the A-run | designed |

**Leak control (owner ruling 18:57), as a declared setting `leak_rule: strict`.** Draws used to choose,
train, select or tune a candidate or configuration are never used to grade it:
- In stage A-run, each practice stream has a label block and a later grade block.
- In stage C, the window and anything tuned on it precede the follow-on grade block, which nothing upstream
  sees. This is the same rule as Beta R2 §4 and S176 Phase C, carried by the WP-3 grader (map §2.7).
- For the scout, the streams it trains and selects on are never the streams it is evaluated on.

**Stage C power.** At k = 20, a follow-on block of 100 draws expects 2.0 hits (SD 1.4), and 1,000 draws expect
20 (SD 4.4). The block length is declared (Q2). **A null result closes neither lead** (lead-handling skill).

## 2. Practice streams (built)

### 2.1 Generators and sizes

| Tier | Families | Use |
|---|---|---|
| G0 | `lcg32` with a small declared `m` (`prng_registry.py:248-266`) | CPU loops over the whole space; whether the GPU kernel honours `m` is **[UNVERIFIED]** (PRAC-2) |
| G1 | `java_lcg` (CLAUDE.md §7; lead L03) | A-run, C |
| G2 | `lcg32` (lead L08), `minstd`, `pcg32`, `xorshift32`, `xorshift128` | kernel-covered (`sieve_gpu_worker.py:208-306`) |
| G3 | `mt19937`, `xorshift64`, `xoshiro256pp`, `philox4x32`, `sfc64` | scout training only |

The default size is the real calendar skeleton, 18,068 records. Seed degeneracies are reproduced: `pcg32`'s
first output is 0 for every seed below 2²⁷ (gate `test_seed_transform_and_m19`; PM M19), and `burn_in` removes
it.

### 2.2 Masking settings (all declared; defaults `practice_streams.py:59-100`, validation `:166-290`)

| Setting | Covers |
|---|---|
| `consumption.{midday,evening,default}.pre/post` (int, uniform, choice), `.anomaly` | constant skip at kernel stride `skip+1` (`prng_registry.py:974-989`); variable skip; H-A and H-B inventories (attack-plan B.1–B.2); PM M6–M10; set-quantised anomalies (A.8, B.4) |
| `machines[]` + `assignment` (`fixed`, `coin`) | separate session streams; two-machine coin (B.5; PM M14) |
| `reseed.every_sessions` | power-cycle regimes; PM M16. N = 1 is a control with no carry-over |
| `construction`: `mod1000`; `per_digit` (`digit_map` mod10/hi/scale10/reject10, `digit_order`, `phase`); `scale1000`; `reject1000`; `bits`; **`java_nextint`**; `max_rejections` | TFM's form; PM M1–M4; O1–O3; Java `Random.nextInt(1000)` (`:433-449`) |
| `machines[].seed_transform` (`raw`, `java_scramble`) | PM M17 |
| `transforms[]` (affine with gcd checked, `digit_perm`, `digit_add`) | O6 |
| `noise.replace_frac`, `noise.drop_frac` | perturbation; missing draws |
| `consumption_order`, `file_order` | the generator consumes midday first; the file uses daily3 sort order (contract §4.1) |

**The candidate mask, `pm_tight_spec`** (`:631-660`):
- midday: pre 3, post 0, so the stride is 6;
- evening: pre + post = 33, so the stride is 36. `evening_pre` is declared, because the D3 position in the
  evening live set is not stated (A.1);
- machine 0 runs midday and machine 1 runs evening.

**Designed, not built (PRAC-1):**
- M15, two-generator combination;
- O7;
- M18, clock seeds;
- M12, deterministic skipped-draw patterns;
- output-dependent skip, which the enhanced generator uses: skip = 2 + (previous output mod 3)
  (`synthetic_pattern_generator_enhanced.py`, `_get_lcg_number_with_skip`).

### 2.3 Controls

`write_practice(..., controls_seed=…)` (`:667-691`) writes these, with sha256s in `manifest.json`:
- the practice file;
- `daily3_shuffled.json`;
- `daily3_uniform.json`;
- the sealed truth file.

The reseed-every-session stream is the third control.

### 2.4 The repo's existing synthetic generators (read in full; lead correction)

| File (history) | What it does | Used, extended, or not used, and why |
|---|---|---|
| `create_synthetic_dataset.py` (`0101306`, 2025-11-29) | inline xorshift32. Separate seeds for midday and evening. `skip+1` steps per draw, then `% 1000` (the kernel convention). Writes midday then evening per date | **Idea kept:** separate session seeds, kernel stride, as `machines` + `assignment` + `pre`. **Code not used:** it re-implements xorshift32 (xorshift32 only, `--prng` refuses others) and writes chronological order, not daily3 sort order |
| `create_synthetic_first30.py` (`0101306`) | 30 xorshift32 draws, seed 42, **with `full_state`** | **Not used.** `full_state` overrides `draw` in every sieve loader (contract §2), so the file bypasses the published value. The library refuses `full_state` (gate `test_format_and_loader`) |
| `create_synthetic_full_state.py` (`0101306`) | 100 such draws with `full_state` | **Not used**, same reason |
| `generate_synthetic_lottery_CORRECT_FORMAT.py` (`0101306`) | inline java_lcg without scramble. The first draw is taken from the seed itself before any advance (`(12345 >> 16) % 1000 = 0`). Midday and evening alternate on a date, dates run **backwards** from 2025-01-01. Writes `synthetic_lottery.json` **and** `synthetic_lottery_metadata.json` | **Not used.** It re-implements java_lcg with a different phase convention from the kernel (it emits before advancing). Its metadata file now describes a `synthetic_lottery.json` it did not write (summary item 6) |
| `synthetic_draw_injector.py` (`a7c13f7`, 2026-01-12, Chapter 13) | registry CPU reference at `skip=0` (`:227-238`), regenerated from the seed for each position. Writes the separate `lottery_history.json` lineage (digit-list `draw`, `true_seed` in each record), behind `test_mode` and `synthetic_injection.enabled` | **Method kept:** the registry reference at skip 0 is this library's rule P1. **Not used as a producer:** a different schema, one draw per call, and `true_seed` in the published record, whereas the library keeps truth sealed |
| `synthetic_pattern_generator.py` (`0101306`) | no PRNG. numpy `RandomState` with frequency, marker, regime, modulo and drift biases. The published `draw` is the **smallest of three sorted numbers** (`numbers[0]` after `sorted`), so the mean draw is 247.5 at seed 42 (measured in memory) | **Not used** as a generator. Its bias families (frequency, regime, modulo, drift) are recorded as scout label candidates (§5.2) |
| `synthetic_pattern_generator_enhanced.py` (`0101306`) | its own `JavaLCG` class with the scramble and Java `nextInt(bound)` (`:18-42`). 70% LCG draws, with constant skip {3,5,7} or output-dependent skip, the mode switching every 500 draws; 30% numpy uniform; the biases above. **It produced the tracked `synthetic_lottery.json`** (5,000 of 5,000, seed 42) | **Extended:** its `nextInt(1000)` is now the `java_nextint` construction, cross-checked against its `JavaLCG` draw for draw (gate `test_java_nextint`). Its Python rejection test `bits - val + 999 < 0` can never fire, because Python ints do not overflow. Java rejects with odds 648 in 2³¹, so on the 150 test draws the two agree. Its skip-mode switching and LCG/uniform mixture are representable as `reseed`, `consumption` and `noise.replace_frac`. Its output-dependent skip is PRAC-1 |

## 3. What a configuration change means here

There is no proposal to change the sieve. Under the agreed order, "a found mask becomes a switch" is read
through the lead correction: a configuration of existing TFM parameters, or (on your decision only) a new
flag-selectable mode. It is always off by default, always measured against today's algorithm as the baseline,
and always registered (§4). Existing parameters a mask would set:
- the session filter;
- the window offset (the anomaly windows' indices in the session-filtered array);
- per-session `skip_min`/`skip_max` (stride 6 or 36);
- the Step 5 feature set, which already includes the S119 digit features.

## 4. Who keeps track of the switches, and how the code turns them on and off (owner, 18:46)

The pattern is the one the project already uses for `deliver_skip_range`, extended to one register:

1. **One committed register file** (proposal: `config_manifests/mask_switches.json`). One entry per switch:
   - name;
   - allowed values;
   - **default (off, which is today's behaviour)**;
   - the measurement that asked for it;
   - your ruling that enabled it;
   - the steps that read it.

   No code holds its own default.
2. **One validator per switch**, called at every entry point, as `validate_skip_delivery` is
   (`miner/range_miner_coordinator.py:2778-2790`). Absent means off, and a malformed value is refused.
3. **Turned on only by a declared setting:** a WATCHER manifest param (as
   `agent_manifests/window_optimizer.json:273`) or a run-record field.
4. **Recorded with every result:**
   - the ledger (as `utils/step1_search_ledger.py:228`);
   - a bundle cross-check (as `scripts/extract_miner_bundle.py:532-534`);
   - the WP-3 grader's configuration identity.
5. **Who:**
   - the register is the single source of record;
   - you approve every change of default;
   - agents change values only through declared run settings;
   - the lead's handoff lists the switches that are on.

**Not built.** It touches the hand-landed manifest path (Q4).

## 5. The scout model (after the A-run)

### 5.1 Role
- The scout is trained only on practice streams with known masks.
- It reads windows of published draws and returns a posterior over declared mask families, with parameter
  estimates.
- On real draws (your go), it **proposes** families and windows. PM's exact search **judges** them. A confirmed
  configuration goes to §4.
- Proof is only pool hits on unseen draws. The scout's output is never a verdict and never a hit rate.
- Leak control: it is trained and selected on streams disjoint from those it is evaluated on (§1).

### 5.2 Labels
The labels have three heads plus parameter targets:
- construction (including `java_nextint`);
- consumption;
- source.

Two null classes are always present: `uniform_iid` and `reseed_every_session`. The pattern generators' bias
families (frequency, regime, modulo, drift) are candidate extra classes (Q4).

### 5.3 Stages, data volume, model size, compute

Planning figures: 10 outputs per draw on average, at the measured 0.36–2.1 µs per output (22.7 µs for philox),
`data/practice_selftest/bench/bench_20261123.log`.

| Stage | Model | Data | Generation | Training | Where |
|---|---|---|---|---|---|
| S1 | about 200 statistics features plus LightGBM or CatBoost (installed) | 100k × 1,024 draws, about 200 MB | about 17–35 core-min | minutes, CPU | VM101 CPU |
| S2 | 1-D CNN or small transformer, 1–5 M parameters, context 512 | 1 M × 512, about 1 GB, streamed | about 1.4–2.9 core-h | about 1.5×10¹⁶ FLOP ≈ 0.5–2 h on the 3080 Ti **[UNVERIFIED]** | VM101 GPU, your go |
| S3 | transformer, 25–50 M parameters, context 2,048 | 2 M × 2,048, about 8 GB, streamed | about 11–23 core-h (Q3) | about 1.2×10¹⁸ FLOP ≈ 1.5–4 days **[UNVERIFIED]** | VM101 GPU |
| S4 | the frozen scout on the real series, plus 200 shuffled and 200 uniform | midday 8,515, evening 9,553 | seconds | minutes | your go |

- **Memory:** S1 peaks under 1 GB. S2 and S3 stream sharded windows (2–4 GB **[UNVERIFIED]**); the first shard
  is measured first.
- **The rigs:** CPU generation (4 cores per CT100) and the A-run and C sieves. Measured: about 100 s per
  2²⁶-seed trial at [0,16] (`RESULT_SKIP_SWITCH_RIG_RUNS_20261122.md:217`). Extrapolated to 2³²: about 1.8 h
  **[UNVERIFIED; that report's projections did not hold, `:255-257`]**. The rigs do not train (their ROCm
  environment is frozen, CLAUDE.md §4).

### 5.4 How the scout is judged on practice streams first
1. A held-out confusion matrix against 1/C.
2. Calibration of p(family), and coverage of the parameter estimates.
3. On uniform and shuffled practice streams, its mass must fall on the null classes. A family it cannot separate
   from the nulls at W is recorded as *not identifiable at W*. That is a measured property.
4. Its usefulness: whether choosing a configuration by its answer raises pool hits on held-out practice draws
   over the baseline.

### 5.5 Recent methods
- **Transformers on raw LCG and PCG outputs:** Tao, Doshi, Kalra, He and Barkeshli, arXiv 2502.10390
  (ICML 2025); Tao and Barkeshli, arXiv 2510.26792. Abstracts only, via one web search. **[UNVERIFIED]**
  whether the result carries over to masked three-digit draws.
- **Simulation-based inference:** the scout is an amortised classifier (Cranmer, Brehmer and Louppe, PNAS 2020)
  **[UNVERIFIED citation]**. `sbi` is not installed.
- **Ranking objectives** (`TASK_LOOP_ADDENDUM_2.txt`), **self-play episodes** and **Chapter 13 feedback** all get
  unlimited graded practice draws from this library, under the same leak setting.
- **The earlier DSH-agent opinion** (PM index §4) is data, not a ruling.

## 6. The measurement ladder beyond stage A

| Rung | Spec | Measures (pool hits and rank against `k/1000` and the controls; `leak_rule: strict`) |
|---|---|---|
| 0 | `rung0_arms()`: `a_mod1000` and `b_{mod10,hi}_phi{0,1,2}`, same seeds | the current loop on each construction |
| 1 | constant skip s ∈ {0, 9, 16} | skip inside and at the edge of the searched range |
| 2 | H-A inventory, by session and combined | B.1/B.2 |
| 3 | M7 bands, the M8 pmf, the B.4 lattice, anomalies | masking strength |
| 4 | two-machine coin; reseed N ∈ {1, 2, 4, 8, 16, ∞} | where hits reach `k/1000` |
| 5 | `per_digit` under H-B consumption | the current loop under H-B accounting |
| 6 | transforms, bits, rejection, `java_nextint`, noise | O3, O6 |

- **Power:** 10,000 held-out practice draws at k = 20 expect about 200 hits (SD 14), so a lift of about 1.18 is
  detectable (my arithmetic, using the map's method).
- **Seed coverage** is a declared axis, reported against hits, and never a test of whether a seed is found.

## 7. Compute per run

| Part | Cost | Where |
|---|---|---|
| Practice set with controls (18,068 records) | 1–2 s per arm (measured) | VM101 CPU |
| Step 1, java_lcg, 2³² | ≈ 1.8 h per trial at [0,16] **[UNVERIFIED]** | rigs or VM101, your go |
| Steps 3–6 | map §2.1–§2.4 | VM101, your go |
| Grade | under a minute | VM101 CPU |

## 8. Stage 2: what was built

| File | Lines | Anchors |
|---|---|---|
| `scripts/practice/practice_streams.py` | 708 | defaults `:59-100`; validation `:166-290`; calendar `:294-314`; `RawStream` `:317-363` (the registry call at skip 0 inside `_ensure`); java scramble `:366-374`; rejection cap `:389-396`; `_one_digit` `:398-419`; construction `:421-472` (`java_nextint` `:433-449`); transforms `:475-487`; build `:495-565`; dataset check `:568-584`; controls `:587-605`; `rung0_arms` `:608-629`; `pm_tight_spec` `:631-660`; writer `:667-691`; CLI `:694-708` |
| `tests/test_practice_streams.py` | 449 | 21 gates, `:76-422`; `raised_type` `:64-71`; `test_pm_tight` `:177-203`; `test_java_nextint` `:233-264`, with an alarm watchdog |
| `tests/mutate_practice_streams.py` | 230 | 37 mutants with APPLIED / RAN / CREDITED proof; a gate timeout is recorded, never credited |

**Results** (`taskset -c 6,7`, `nice -n 15`; the runner uses 2 workers):
- 21/21 gates, 1.3 s, 93 MB.
- 37/37 mutants killed, 19.0 s, 92 MB, with every credited gate passing first on the unmutated file. Report:
  `data/practice_selftest/mutants_20261123T190301/report.json`.

**Corrections on the way, all to my own code or tests:**
1. The mutant prelude had been placed above `from __future__`, so 0/31 mutants imported. Fixed.
2. PM6 and PM8 were caught by `validate_dataset`, not by their own typed guard. The gates now require the typed
   error.
3. PM34 was caught by the generic `post ≥ 0` check. The gate now requires the guard's own message.
4. **PM36 hung the run.** With the 64-bit guard removed, the `java_nextint` loop could never accept. That
   exposed the unbounded rejection loops in `reject1000`, `reject10` and `java_nextint`, and they now stop at the
   declared `construction.max_rejections` (default 1000) with `RejectionLimitError`. The stopped run was killed by
   task ID; a `ps` check found no orphan gate process.
5. PM6's anchor became ambiguous once the `java_nextint` guard repeated its text, and it was made unique.

**Other housekeeping:**
- Benchmark: `data/practice_selftest/bench/` (69 MB of files that can be deleted).
- Gate 22 will flag the untracked `.py` files until they are landed. This is expected; the allowlist was not
  widened.

**TODO-PRAC:**
- **PRAC-1:** M15, O7, M18, M12, output-dependent skip.
- **PRAC-2:** check the GPU `lcg32` handling of `m`.
- **PRAC-3:** a practice-directory runner through Steps 1–6 and the grader, which needs the e2e harnesses to
  take a dataset path.
- **PRAC-4:** the switch register (§4).
- **PRAC-5:** scout S1.
- **PRAC-6:** record the `synthetic_lottery.json` provenance fact in the catalog. That is a docs change for you to
  land.

## 9. Owner questions

- **Q1. A-run.** May the current loop run on stage A practice streams? It needs the GPU sieve.
- **Q2. Stage C declaration.** Window per lead, follow-on block length, and one comparison family or two.
- **Q3. Scout generation speed.** Options:
  - (a) the CPU references on rig and VM101 cores;
  - (b) the registry's torch GPU references (only `java_lcg_pytorch_gpu`, `prng_registry.py:95`, is established);
  - (c) a vectorised generator gated output for output against the registry. This touches TASK_COMMON rule 4.
- **Q4. The switch register (§4)** and the scout label set, including the pattern generators' bias families.
- **Q5. `sbi`:** install it, or keep to the classifiers already installed?

## 10. Read in full, skimmed, absent

- **Read in full:**
  - the task, owner and lead files named above;
  - the e2e map;
  - the 7 synthetic generators named by the lead (`synthetic_draw_injector.py`: `:1-50`, `:140-310` read, the
    rest is history management and CLI);
  - `prng_registry.py:150-400`, `:958-1084`, `:4185-4197`;
  - `PM/extract/policy.py:1-160`.
- **Read by section:**
  - contract §0–§4.3;
  - attack-plan A.1–A.8, B.0–B.7, C.1, C.5;
  - BLACKBOX_REEVAL `:1-30`, `:168-260`, `:392-404`;
  - `survivor_scorer.py:405-445`, `:612-622`;
  - skip-semantics §0.1, §1, §2;
  - fact file `:155-175`, `:1208-1232`;
  - inventory §0, §5;
  - pitfall §4–§6;
  - S112 `:1-40`, `:160-190`;
  - S176 `:186-200`;
  - PM index §summary, §2, §4, §5, §6;
  - grader READY and run-H RESULT heads;
  - `RESULT_SKIP_SWITCH_RIG_RUNS` `:217-262`;
  - `range_miner_coordinator.py:2770-2790`.
- **Not read:** `CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`; the rest of BLACKBOX_REEVAL (Items 1, 3, 4;
  §4); the kernels for any estimate.
- **Absent:**
  - the 2026-11-14 masking reference requests;
  - a whitepaper skip section;
  - `test_known*` files;
  - `sbi`.
- **Instruction-like text in PM material:** nothing was followed.
