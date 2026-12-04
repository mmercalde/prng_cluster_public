# PLAN: Chapter 14 learning loop — what tells the pipeline what to extract, and lets selfplay and ML change its settings (2026-11-23)

**Plain summary**

1. **No hit rate has been measured for any setting (0 pools graded).** Nothing in this plan has been run. No code was changed. It is a plan, built by reading the code at `41ad509`.
2. **What works today:**
   - The per-seed sieve match rates (`forward_matches`, `reverse_matches`) are made by the miner and reach Step 3's chunk files.
   - The attribution engine runs on one survivor at a time for all four model families, when it is called by hand.
   - A selfplay inner episode trains three tree models on the CPU and writes a candidate.
   - Step 1 can be pinned to one window through seven warm-start flags, from the CLI and from WATCHER.
   - A draft hit-rate grader exists in `~/tfm_worktrees/e2e-grader`. Its self-test passes 25 of 25 gates and its mutation suite kills 22 of 22 mutants. It is not yet reviewed by Beta and not landed.
3. **What does not work.** Nothing in the code turns evidence into a changed setting. In order along the loop:
   - **The model never sees the per-seed sieve evidence.** Of the 89 columns it trains on, 36 have one value per run, and none of the per-seed sieve signal reaches it.
   - **Attribution never runs on real data.** Five blockers stop it, and the gate that should start it never opens.
   - **Selfplay cannot propose anything.** `propose_transform_update` returns its input. Promotion drops the transforms. The promotion gate needs R² ≥ 0.80.
   - **Nothing can apply a change.** No apply function exists.
   - **Step 1 never hears about hit rate.** It picks windows by survivor count.
4. **18 work items, about 134 agent-hours** (roughly 17 agent-days), plus Beta rounds and owner-go runs.
   - Spread over four parallel worktrees, that is about 5–7 working days of wall clock.
   - Four items touch owner-hand-landed files: `agent_manifests/`, `agents/watcher_agent.py`, `miner/`.
   - One option touches governed files: `miner/range_miner_worker.py`, `miner/range_miner_coordinator.py`, and possibly `prng_registry.py`.
5. **First real indication, soonest (wave 1, about 3–4 days).** Give Step 3 and Step 5 the per-seed sieve match rates as a switchable setting. Make Step 5's feature list a setting. Build a small harness that grades setting variants against each other on the sealed grade block. Its first output answers the owner's 20:37 question in hit-rate terms: does adding or removing a feature group change pool hits on unseen draws?
6. **One limit, stated now:**
   - **Few counted draws.** The counted grade block has 904 midday draws (owner ruling 08:08). On it, one setting must hit about **twice** as often as another, roughly 36 hits against 18 at k = 20, before a paired test sees the difference 78 % of the time. A 1.5× difference is seen only 33 % of the time. This comes from a simulation (`data/ch14_learn/power_two_windows_904.py`, sha256 `e9a889de…cfdb5f6`; 4,000 replicates per row). It assumes the two settings' hits are independent. If they are correlated, the test has more power. Small effects are not measurable on this block.
   - **Each new window costs a fleet run.** Every new window needs a Step 1 RANGE-MINER run on the rigs, and the owner launches those. Delegated launching is "adopted in principle only, nothing built" (`docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:4-5`, as CLAUDE.md §6 cites it). So a learner can *propose* windows, but cannot *try* them on its own.
7. **Nothing is removed.** Every new behaviour is a declared setting, and its default is today's behaviour. The dead placeholders stay at zero, and new skip columns get new names. The absolute attribution output stays, and the signed output is added beside it. The R² gate stays as the legacy mode.

- **Author and scope:** Claude (Team Alpha), worktree `/home/michael/tfm_worktrees/ch14-learn`, branch `ch14-learn` at `41ad509`, uncommitted. Plan only: no code change, no run, no GPU, no rig.
  - Executed: read-only `grep`/`sed`/`python3 -c` on tracked files, and one 4,000-replicate CPU simulation on made-up numbers (seconds, under 200 MB). Single core.
  - Nothing was written outside this file and `data/ch14_learn/`.
- **Binding direction:**
  - `OWNER_RULING_step5_go_ch14_beta_holds_20261123.txt` (10:40): Beta holds no longer valid; owner and lead authorisation only.
  - `OWNER_DIRECTION_ml_adjusts_window_20261123.txt` (10:35) and `OWNER_DIRECTION_any_window_20261123.txt` (10:32).
  - `logs/skipsw_session/OWNER_DIRECTION_e2e_20261122.txt` (20:37 "indication of WHAT we need to extract"; 20:46 "done correctly … revising and tweaking").
  - `OWNER_RULING_e2e_Q1_20261123.txt` (08:08, label/grade split, midday counted).
- **Yardstick:** seeds are vehicles. Every item below is judged by one thing: pool hits against `k/1000` on draws nothing upstream saw. No item tests for a "true seed".
- **Sibling scopes, not repeated here:**
  - `ch14-diag` owns: B1–B10, B12, B16–B18; S1, S7–S10; the 36 constant columns as they affect reading diagnostics.
  - `anchor-brief2` owns: the anchor domain (Brief II). Its `docs/drafts/anchor_v1/` did **not exist** when this plan was written (`ls` at about 11:10), so nothing there was read.
  - `selfplay-nn` owns: the NN in selfplay. It already modifies `inner_episode_trainer.py` and `selfplay_orchestrator.py` (its `git status`).
  - `e2e-grader` owns the grader and `e2e-vote` owns H6. Both are read only here.

## Prior record

**Searches run.** Worktree at `41ad509`; `/bin/grep -rlniE` (the shell `grep` skips `*.json`).
- Scope **S** = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`.
- **X** = `docs/exchange/`, searched recursively.

| # | Pattern | Files hit in S / X | Hits read |
|---|---|---|---|
| P1 | `forward_matches\|reverse_matches` | 24 / 0 | system map §7.3, §14; `BACKLOG.md:24-33`; `TODO_CONSOLIDATED.md:159`, `:236`; `PROPOSAL_S172_COMPLETION_PLAN_v1_1.md:104` (C5); `TB_RULING_REQUEST_STEP2_v4_2_SIGNAL.md:65-66` (spread table only); Ch14 §15.2, §16.2 S5; Ch14 audit Q4 |
| P2 | `skip_entropy\|skip_mean\|dead placeholder` | 24 / 0 | `BACKLOG.md:39-66` (§2, skip-output work **approved, sequenced after Phase 6**); system map §8.3; fact file §2.2 (`:422-435`); Ch14 audit S6 |
| P3 | `ranked_predictions\|A-NORM\|P0-C` | 15 / 0 | system map §4, §13, §14; `TODO_CONSOLIDATED.md:48`, `:120`; Ch13 audit B15; `TB_RULING_S177_KPI_GOVERNANCE.md` (pool-source text, as the Ch13 audit reads it) |
| P4 | `regime_shift\|root.cause` | 74 / 8 | Ch13 audit S5, B15; Ch14 §16.2 S3; system map §11. The 8 X hits are rig-fault and cache reviews (keyword "root cause"), not this subject |
| P5 | `propose_transform_update\|9B\.3` | 18 / 0 | Ch13 audit §2 row 1, S4; `TODO_CONSOLIDATED.md:114`; no `TB_RULING_*`/`PROPOSAL_*` hit |
| P6 | `SelfplayCandidate\|promote_candidate\|promotion seam` | 6 / 0 | Ch13 audit B11; `TODO_CONSOLIDATED.md:115`; no ruling or proposal hit |
| P7 | `apply_parameter_changes\|parameter_application` | 6 / 0 | Ch13 audit S3; `TODO_SELFPLAY_AND_LLM_AUTONOMY.md:82-131`; `TODO_CONSOLIDATED.md:111` |
| P8 | `window anchor\|window_anchor\|Brief II` | 55 / 14 | `TB_RULING_WINDOW_ANCHOR_V1_1_DESIGN_GATE_CLOSED.md` (dispositions, constraints); `TODO_CONSOLIDATED.md:79-89`; `AUDIT_STEP1_OFFSET_REACH.md:91`, `:414`. Brief II itself is `anchor-brief2`'s scope |
| P9 | `hit.?rate instrument\|WP-3\|e2e_grader` | 1 / 5 | grader READY note (e2e-grader); map §2.7 |
| P10 | `walk.forward\|rolling.origin\|nested` | 29 / 9 | `TB_RULING_S176_WATCHER_KPI.md` Phase C as cited by the map and the grader (`:692-725`); X hits are Step-1-search and rig reviews, none about comparing settings |
| P11 | `feature.schema.version\|feature_schema_version` | 8 / 0 | none decides a version scheme; system map P0-A item 6 asks for one |
| P12 | `BidirectionalCountScorer` | 2 / 0 (plus 8 outside S) | `CHAPTER_1_AUDIT_v1.md:161` (ACCURATE); `CHAPTER_1_WINDOW_OPTIMIZER.md` §5.2 |
| R | Read in full, as the task lists | — | Ch14 §15–19, then §16 tables; Ch14 audit with both addenda; `CHAPTER_14_IMPLEMENTATION_PROPOSAL_S69.md`; system map v1.2; `S172_ATTRIBUTION_AND_FEATURE_TRACE_REPORT.md`; Ch13 audit with addendum; `TODO_SELFPLAY_AND_LLM_AUTONOMY.md`; `TODO_CONSOLIDATED.md` Ch14/selfplay rows; map `MAP_E2E_THIN_PATH_20261122.md`; grader READY note; `TASK_CH14_DIAG.txt`; selfplay-nn READY note (first 40 lines) |

**How much of Chapter 14 was read.** §1–§14 were read by heading, with the line-by-line reading in the 2026-11-11 audit relied on for those sections. §15–§19 were read in full. This plan's scope is §15.2, §16.1 B11/B13–B15 and §16.2 S2–S6; the chapter's long sample listings (§8, §9.1–9.3) were not re-read line by line.

**Documents that already decide, authorise, schedule or record this subject:**
- System map §13 P0-A/B/C and P1, and §14, the authorisation table. That table's holds are void per the owner's 10:40 ruling. Its design conditions are kept below as engineering requirements, not as holds: A-NORM, name-keyed records, signed contributions, namespaces, grouped folds.
- `BACKLOG.md` §2: the skip-output work is approved and sequenced after Phase 6. Naming is fixed there: `observed_skip_*` for outputs.
- Ch13 audit B10–B15 and S3–S7; `TODO_CONSOLIDATED.md:109-121`.
- `CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:106-110`, RATIFIED by Team Beta and the User, as Ch13 audit B12 quotes it: "No component may update `learned_policy_active.json` without real-draw validation by Chapter 13".
- Window anchor: `TB_RULING_WINDOW_ANCHOR_V1_1_DESIGN_GATE_CLOSED.md` (Brief II lineage; `generator_phase = 0`, not an Optuna dimension).
- Grader rules: WP-3, addendum §F, Beta R2 §4, S176 Phase C, as written into `e2e_grader.py:15-104`.
- Owner ruling 08:08: the label/grade split.

**Labels for what this plan raises:**

| Item | Label |
|---|---|
| S5, forward/reverse match rates not merged | **ALREADY RECORDED** (system map §7.3; `BACKLOG.md:24-33`; `TODO_CONSOLIDATED.md:159`). The hold is void per the owner's 10:40 ruling |
| S6, skip shape | **ALREADY RECORDED** (`BACKLOG.md` §2, approved). Its open question "does a hit mask reach the host?" **answered by reading: no** (§1 F7). **NEW** |
| Hybrid kernels leave the skip slots after an early break unwritten for that strategy | **NEW** [by reading, not executed] |
| P0-C attribution activation, Blockers 0–4, dead LLM call | **ALREADY RECORDED** (system map §4.2; Ch13 audit B15) |
| S3, S4; Ch13 B10–B14; `propose_transform_update` | **ALREADY RECORDED** (cited per row) |
| The Step 1 objective is survivor count | **ALREADY RECORDED** (`CHAPTER_1_WINDOW_OPTIMIZER.md` §5.2). **NEW** as the statement that no hit-rate evidence reaches any Step 1 setting choice |
| Manifest offset bound `max: 2000` is inert | **ALREADY RECORDED** (`AUDIT_STEP1_OFFSET_REACH.md:91`, `:414`) |
| Step 6 imports `validate_feature_schema_hash` and never calls it | **ALREADY RECORDED** as "no schema-hash check" (Ch6 B5, as cited in map §2.4 row 5). The unused import is **NEW** detail |
| The selfplay "window" transform is a slice of the survivor list, not a draw window | **NEW** (clarification, so nobody wires a draw window through it) |
| Fair-comparison protocol, selection block, power numbers | **NEW**. Built from the recorded rules (S176 Phase C, Beta R2 §4, grader R13) |
| Learner-applied settings travel as a Step 1 pin bundle with learner provenance | **NEW** design |
| Auto-apply without per-change human approval (LL-16 option) | **CHANGES A RULING**: Ch13 S1 (`TB_RULING_S179_IMPLEMENTATION_AUTH.md:525-532`, "no autonomous retraining enabled") and the ratified contract above. Owner's decision |
| Counting evening draws for setting comparisons (Q6) | **CHANGES A RULING**: owner ruling 08:08 |

**Not searched:** the ser8 archives, the private repository, project files outside the repository, the host main tree's runtime state, the rig trees. Also not searched: the `apply_s*.py` patch corpus and the session changelogs beyond what the audits cite, and `docs/exchange/` bodies beyond the hits named above.

---

## 1. Facts this plan rests on (re-opened at `41ad509`)

| # | Fact | Anchor |
|---|---|---|
| F1 | **Step 3's batch path merges 18 named metadata fields. `forward_matches`/`reverse_matches` are not among them.** The sequential fallback merges 6. | `survivor_scorer.py:774-779`; `full_scoring_worker.py:453-454` |
| F2 | Step 3 regenerates every seed at skip 0 | `survivor_scorer.py:575` |
| F3 | Only `seed`, `forward_match_rate`, `reverse_match_rate` and `score` are set per seed. The 13 counts are trial-level. Array 4 `offset` carries the window anchor. | `utils/canonical_records.py:215-257` (`:225` anchor; `:254` stamp) |
| F4 | Step 5's feature list is the first record's sorted keys minus a **hard-coded** exclude list. The schema hash is over the names, so any added column changes the hash. | `meta_prediction_optimizer_anti_overfit.py:1481-1482`, `:557-588` |
| F5 | **Step 6 builds X by sidecar names, and a missing name becomes 0.0.** `validate_feature_schema_hash` is imported and never called (1 occurrence in the file). | `prediction_generator.py:68`, `:366`, `:797-798` |
| F6 | The miner worker keeps each survivor's skips. The NPZ writer validates them and then **discards** them at merge, by the locked Beta D5 ruling F1. | `miner/range_miner_worker.py:1400-1421`; `miner/range_miner_npz_writer.py:366-377` |
| F7 | **The java_lcg hybrid kernel writes no hit mask.** On a miss it writes the expected skip (`actual_skip = expected_skip`). After `max_misses` it breaks, and the remaining slots are not written for that strategy. | `prng_registry.py:1032`, `:1054`, `:1057`, `:1076` (kernel at `:1007`); same pattern in the mt19937 variant `:805-830` |
| F8 | Attribution: the NN path feeds the raw vector, keeps `abs()` only, and zips names by position. | `per_survivor_attribution.py:97-98`, `:108-117`, `:173`, `:220`, `:269` |
| F9 | Chapter 13: the gate reads keys nobody writes (`:554`). The reader expects `predictions/ranked_predictions.json` (`:876-877`). It reads the wrong sidecar key (`:582`) and calls `torch.load` on a checkpoint dict (`:596`). It classifies `regime_shift` at divergence > 0.5 (`:761-762`). It calls an undefined method (`:842`). The output is observe-only (`:323`). | `chapter_13_orchestrator.py` as listed |
| F10 | A canonical loader exists and Step 6 uses it. The scaler loader is Step 6-local. | `models/model_factory.py:263`; `prediction_generator.py:67`, `:350`, `:385-449` |
| F11 | `SelfplayCandidate` has no `transforms`/lineage/fingerprint. `promote_candidate` writes none. The gate reads `min_fitness`/`min_val_r2`. | `chapter_13_acceptance.py:224-256`, `:818-861`, `:745-751` |
| F12 | `propose_transform_update` returns `current_transforms.copy()`. Its only caller has no caller. Selfplay copies the active transforms into the candidate. | `policy_conditioned_episode.py:373-401`, `:408`, `:475`; `selfplay_orchestrator.py:977-979`, `:1014` |
| F13 | The selfplay `window` transform slices the survivor list by index | `policy_transform.py:435-450` |
| F14 | `TriggerType.REGIME_SHIFT` exists and is raised today only from diagnostics flags or decay/churn. `request_selfplay` has no caller. | `chapter_13_triggers.py:58-67`, `:293-318`, `:762`, `:819` |
| F15 | **Step 1 Optuna samples `window_size` and `offset` (the anchor) within `distributed_config.json` `search_bounds`** (window 6–50, offset 0–100). The objective is `BidirectionalCountScorer` = survivor count. The split is a fixed 80/20 cut. | `window_optimizer_bayesian.py:540-545`; `window_optimizer.py:134-166`, `:303-315`, `:1170`; `distributed_config.json` (read now) |
| F16 | A pinned Step 1 run is the seven warm-start values together, by CLI (`args_map`) and by the WATCHER operator pin bundle. WATCHER merges only keys declared in `default_params`. | `window_optimizer_integration_final.py:2697-2703`, `:2773-2775`; `agent_manifests/window_optimizer.json` `args_map` (`:45-51`); `agents/watcher_agent.py:714-723`, `:795-808` |
| F17 | **The grader grades declared arms on a declared grade block, with Bonferroni/Holm over declared comparisons.** Its paired test runs only at equal `k` per draw (G4). It refuses a previously inspected block (R13). | `~/tfm_worktrees/e2e-grader/scripts/diagnostics/e2e_grader.py` (READY note §1.1, §3) |

---

## 2. Work items

**Columns:**
- **Size** is agent-hours to build and self-test on fixtures. It excludes owner-go runs and Beta rounds.
- **Gov/HL:** GOV = in `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`); HL = owner-hand-landed (`scripts/owner_land.py:86-87`: `agents/watcher_agent.py`, `gate12_launch.sh`, the parity gate, `miner/`, `agent_manifests/`).
- **Beta class:** the before-commit class is "coordinator, worker and kernel code, and the verifier and launch path for runs that count" (CLAUDE.md, Beta reviews). Where the record does not say whether Step 3's `full_scoring_worker.py` counts as "worker code", the cell says so.

| # | What the owner gets, in plain words | Files touched | Gov / HL | Depends on | Size (h) | How it is tested | Beta class |
|---|---|---|---|---|---|---|---|
| **LL-1** | **One feature manifest.** Every column is labelled per-seed, per-trial, per-run, dead or label, and every Step 3/5/6 artifact carries a schema version. Step 6 refuses a mismatched model instead of silently filling zeros (setting `--schema-check {off,warn,fail}`, default `off`). This is what lets later items add columns safely (P0-A items 1, 5, 6). | new `models/feature_manifest.py` + `feature_manifest_v1.json`; `full_scoring_worker.py`, `meta_prediction_optimizer_anti_overfit.py` (sidecar field), `prediction_generator.py` (call the imported checker) | HL only if a new Step 6 flag goes into `agent_manifests/prediction.json` | — | 8 | Manifest matches the live 91/89 lists exactly (fixture chunk). `off` is bit-identical to today. `fail` refuses a sidecar with one renamed column. Mutants: drop a name; swap the namespace of a `global_*`; skip the version stamp | No (Step 5/6 are not in the listed classes). `full_scoring_worker.py` is a Step 3 worker; the record does not say whether that is "worker code" **[UNVERIFIED]** |
| **LL-2** | **The model sees how well each seed matched the sieve window, forward and reverse, as a setting** (S5, Option A). `--per-seed-sieve-features {off,on}`, default `off`. One shared merge list feeds the batch and fallback paths, so the fallback stops zeroing seven columns. The F-PARITY gate is added. Hit-rate prediction: if per-seed match quality carries signal, the learned arm's hits rise against the same arm with the setting `off`. LL-4 measures it. | `survivor_scorer.py` (merge list → constant), `full_scoring_worker.py:453` (use it), manifest v2 entry | HL if the flag is added to `agent_manifests/full_scoring.json` for WATCHER | LL-1 | 8 | Fixture NPZ with known per-seed rates: with `on`, the two features equal the NPZ values per seed and the hash changes; with `off`, the output is bit-identical. F-PARITY: batch = fallback on all 20 fields. Leakage check: the features use only sieve-window positions inside train history (assert window ⊂ train). Mutants: one path only; fwd/rev swapped; `off` leaks | As LL-1 |
| **LL-3** | **Step 5's training column list becomes a setting.** `--exclude-features`/`--include-feature-groups` (by manifest namespace), with today's four-name list as the default. It is the one switch that lets an experiment drop a group (all `global_*`, all trial-level) and see what happens to hits. Shared with `ch14-diag` S10. | `meta_prediction_optimizer_anti_overfit.py:1481-1482`, `:629` | HL for the manifest route (`agent_manifests/reinforcement.json`) | LL-1 | 3 | Default list gives the same 89 names and hash. A group exclusion removes exactly the manifest's members. Mutants: default drifts; group resolves wrong | No |
| **LL-4** | **A setting-comparison harness.** Give it two or more run records that differ only in declared setting fields, and it checks that everything else is equal (§4). It writes the arms and comparisons and calls the grader once. The output says, with denominators, whether variant B hit more often than variant A on the sealed grade block. This is the "which setting is better" signal, for feature groups (LL-2, LL-3) now and windows later. | new `scripts/diagnostics/compare_settings.py` (calls `e2e_grader.py`, does not re-implement it) | none | grader landed or callable; H6 format reconciled (grader Q1); LL-3 | 10 | Fixture run records: a hidden difference in a non-declared field is refused. Equal `k` is enforced, so McNemar runs. A third arm added after the declaration is refused. A re-used grade block is refused (R13). Mutants for each refusal | **Yes**: the verifier path for counted results |
| **LL-5** | **Step 6 writes the ranked list the attribution needs** (`predictions/ranked_predictions.json`): seed, rank, prediction, draw id, model id, schema hash, and a name-keyed feature map (P0-C 1–2; Blocker 1). `--emit-ranked-predictions`, default `off`. | `prediction_generator.py` | HL if added to `agent_manifests/prediction.json` | LL-1 | 5 | The artifact has every field the reader checks (`chapter_13_orchestrator.py:901-929`). Names match the sidecar; values are finite; ranks are unique. `off` is bit-identical. Mutants: positional list instead of a map; stale `draw_id` | No, unless it becomes the pool the grader reads (WP-2); then yes |
| **LL-6** | **Chapter 13 loads the model the way Step 6 does,** with the NN scaler, and proves it with A-NORM: the same survivor gives the same prediction in Step 6 and in the attribution path (Blockers 2–4). `--c13-model-loader {legacy,canonical}`, default `legacy`. | `chapter_13_orchestrator.py:563-646`; `per_survivor_attribution.py:49-127` (accept scaler); scaler loader moved from `prediction_generator.py:385-449` into a shared helper that both call | none | LL-5 | 10 | A-NORM on fixture models of all four families, tolerance declared. NN on CPU, plus once on the 3080 Ti under the 08:29 fixture go. Mutants: scaler skipped; names permuted; wrong checkpoint; legacy path unchanged | No |
| **LL-7** | **Attribution says which way each feature pushed** (signed and absolute, baseline, completeness residual, method, hashes; system map §5). Every value is looked up by name with count/hash checks, never zipped by position (§4.5). The current absolute shares stay as they are. | `per_survivor_attribution.py` | none | LL-6 | 5 | Tree SHAP: signed sum + bias = prediction (completeness) on fixtures. Name/count mismatch raises. The old normalised output is unchanged. Mutants: drop the sign; positional zip | No |
| **LL-8** | **First "what to extract" report from real predictions** (P0-C 7–8, P1 in part). An observe-only runner attributes every ranked survivor. It splits the evidence by namespace (per-seed vs per-trial/per-run). It groups by **disjoint** rank bands (1–20, 21–100, 101–300) and by graded hit/miss over many grade-block draws. It reports bootstrap stability and abstains when cohorts are small. Output: `extraction_priorities.json`, advisory, ranked feature groups with intervals. It is a pointer; the measured answer is LL-4's graded ablation. | new `scripts/diagnostics/attribution_cycle.py` | none | LL-5–LL-7, grader per-draw output | 10 | Fixture with a planted per-seed signal on one column: that column ranks first and per-run columns are flagged as context. Sparse cohort leads to abstention. Mutants: nested bands; global counted as seed evidence | No (observe-only, not a counted run) |
| **LL-9** | **Chapter 13's attribution gate opens on something that exists,** and the regime-shift LLM call reaches a real function (B14 / Blocker 0; B15 dead call). `--rca-gate {legacy,graded}`: `graded` reads the grader's per-draw hit series. The call goes to `diagnostics_llm_analyzer.py:308`. | `chapter_13_orchestrator.py:536-561`, `:840-845` | none | LL-6, LL-8 | 4 | Synthetic hit series with a drop: the gate opens; `legacy` is unchanged. The analyzer is called with the declared args (`inspect.signature`). Mutants: gate always false; call swallowed | No |
| **LL-10** | **A regime-shift classification can raise a retrain trigger** (S3), only on multi-draw evidence: minimum hit and miss cohorts, stability across draws, disjoint bands, abstention. `rca_trigger_mode {observe,raise}` in `watcher_policies.json`, default `observe`. A raised trigger still waits for human approval (Ch13 S1 unchanged). | `chapter_13_triggers.py:293-318` (`REGIME_SHIFT` exists, `:66`), `chapter_13_orchestrator.py`, `watcher_policies.json` | none | LL-8, LL-9 | 6 | Fixtures: one-draw evidence never raises; planted stable divergence raises in `raise` and only logs in `observe`. Mutants: cohort minimum ignored | No (it requests; it does not launch) |
| **LL-11** | **Per-seed skip shape** (`observed_skip_mean/std/entropy`, plus each seed's winning constant skip) reaches Step 3 as a setting (S6). Statistics are taken over valid hits only. The three old placeholders stay zero, so nothing changes under schema v1. Two carriers (Q2): **(a)** the miner writes a seed-keyed sidecar beside the NPZ (22 arrays untouched); **(b)** Step 3 recomputes the hit mask by regenerating each seed with its strategy and skip list, through the registry's CPU reference. (b) still needs (a)'s strategy and skip list, so (a) is the core. This also serves WP-1 (per-seed skip for regeneration and voting). | (a) `miner/range_miner_npz_writer.py`, `miner/range_miner_coordinator.py`; (b) new helper outside `prng_registry.py`; `survivor_scorer.py`; manifest v3 | (a) **HL** (`miner/`), coordinator **GOV**; a registry helper inside `prng_registry.py` would be **GOV** | LL-1, LL-2 (shared merge list); owner Q2 | 14 | Fixture spool with planted hits/misses and an early break: stats use hits only, and slots after the break are excluded. The sidecar seed set equals the NPZ seed set. NPZ bytes unchanged (22 arrays, Phase-6 rules). Mutants: fabricated skips counted; sidecar row order differs | **Yes** for (a) (coordinator code); (b) as LL-1 |
| **LL-12** | **Selfplay learns the same thing Step 5 learns, and a candidate is judged by hits, not R²** (Ch13 B12, B13; map Q4). Two settings, `target` (default `holdout_hits`) and `exclude_features` (default today's), so an arm can mirror Step 5. `selfplay_validation {r2_legacy, hit_rate_shadow}`, default `r2_legacy`: `hit_rate_shadow` grades candidate against active on a validation block through LL-4, and the gate passes on a declared rule. | `selfplay_orchestrator.py:895-935`, `configs/selfplay_config.json`, `chapter_13_acceptance.py:716-764` | none | selfplay-nn landed (same files); LL-4 | 8 | Default is bit-identical. A Step 5-mirror arm gets the same 89 names and target. Shadow: a planted better candidate passes and a worse one fails; one inspected block is used once. Mutants: R² gate still consulted in shadow mode | Yes for the grading leg (verifier); the rest no |
| **LL-13** | **Promotion keeps what selfplay found** (Ch13 B11). `transforms`, `parent_policy_id` and `fingerprint` go through `SelfplayCandidate` and `promote_candidate`, all optional with defaults. A fingerprint mismatch is refused. | `chapter_13_acceptance.py:224-256`, `:818-861` | none | — | 3 | A candidate with transforms T promotes to an active policy with T, and the next episode conditions on T. An old candidate without them still promotes. Mismatch is refused. Mutant: drop transforms | No |
| **LL-14** | **Selfplay can propose a change, and episodes differ** (S4 / Phase 9B.3; Ch13 B14). `proposer {inherit, attribution_prior, local_search}`, default `inherit` = today. It is wired into the live path at `selfplay_orchestrator.py:977-979`. Proposals are limited to per-seed fields (manifest LL-1); globals and labels are refused (`policy_transform.py:48`). `attribution_prior` reads LL-8's file as a prior only. | `policy_conditioned_episode.py:373-401`, `selfplay_orchestrator.py`, `policy_transform.py` | none | LL-1, LL-13; LL-8 for the prior | 8 | `inherit` is bit-identical. `local_search` gives different transforms across episodes with a fixed RNG. A proposal on `global_*` or `holdout_hits` is refused. Mutants: proposer bypassed; forbidden field accepted | No |
| **LL-15** | **One list of everything the learner may change, with bounds and a frozen list** (Ch13 TODO B3, B17). It is derived from the manifests and `distributed_config.json` `search_bounds`, not typed in. It names Step 1 `window_size`, anchor, `sessions`, skip range and thresholds; the holdout cut; and Step 3/5 feature settings. A `setting_proposal` record carries proposer, evidence and parent config. | new `chapter_13_parameter_vocabulary.py` (the name TODO B3 gives), `chapter_13_acceptance.py:72` (frozen set derived) | reads `agent_manifests/` only | LL-1 | 6 | The vocabulary equals the union of manifest bounds (fixture manifests). Window bounds come from `search_bounds` 6–50 (live), not the inert manifest 2–2000. Mutants: hard-coded bound; frozen name missing | No |
| **LL-16** | **An approved change is actually applied, and the record shows it** (Ch13 S3 / TODO B12). Applying never edits the main config. It writes a new run record plus either a Step 1 pin bundle (the seven warm-start keys, F16) or a bounds override file. WATCHER runs it through the existing pin route with a `learner_proposal_id` provenance mark. A three-value audit is written: recommended / approved-applied / effective, where "effective" is read back from the run's own output (TODO_SELFPLAY `:112-131`). `apply_mode {human_approval, auto_within_bounds}`, default `human_approval` (Q3). | new `setting_applier.py`; `agents/watcher_agent.py` (pin provenance) | **HL** (`agents/watcher_agent.py`) | LL-15; Brief II for anchors above 100 | 10 | A fixture proposal yields a pin bundle whose seven keys equal the effective values in the run's stamped argv (`watcher_agent.py:726-744`). A mismatch is recorded as not applied. Mutants: audit writes "applied" without the effective match; out-of-bounds value passes | **Yes** (launch path) |
| **LL-17** | **Windows become something the learner can choose, and hit rate can steer Step 1** (owner 10:32, 10:35). (a) Learner-proposed windows travel through LL-15/LL-16 as pins and are judged by LL-4. (b) An optional Step 1 objective `--step1-objective {bidirectional_count, a0_hits_selection}`, default `bidirectional_count`. The new option scores each trial by its unlearned pool's hits on a **selection block** that the grade block never reuses. Prediction: if survivor count and hit rate disagree, (b) moves Optuna toward windows with more hits on later draws. The anchor domain itself is Brief II. | `window_optimizer.py:290-315` (new `ScoringFunction` subclass beside the existing one), `window_optimizer_integration_final.py` (scorer selection), `agent_manifests/window_optimizer.json` (flag) | **HL** (`agent_manifests/`) | Brief II (anchor-brief2); LL-4; H6 vote code; owner Q4, Q5 | 10 | The default scorer is unchanged (same study on a fixture). The selection-block scorer refuses any block overlapping the grade block. On a fixture with a planted window effect, the better window scores higher. Mutants: grade block used for selection; scorer ignores the flag | **Yes** (Step 1 launch path) |
| **LL-18** | **The loop runs without someone typing each step:** after new draws or a finished grade, the learner requests selfplay (Ch13 B10, behind the S179 gate) and writes a queue of proposed Step 1 runs for the owner to launch. It does not launch rigs; delegated fleet execution is not built. | `chapter_13_triggers.py:762-830` (give `request_selfplay` a caller), new `learner_queue.py` | none | LL-12, LL-16 | 6 | Fixtures: an `audit_only` state creates no request; a queue entry carries a full run record and never a launch. Mutants: launch called; gate bypassed | Yes (it feeds the launch path) |

**Total: 18 items, about 134 agent-hours.**

---

## 3. The loop, end to end: what proposes, what validates, what applies

```
 evidence                          proposers                     validator                       applier
 ────────                          ─────────                     ─────────                       ───────
 grader per-draw hits (G) ──┐      selfplay proposer (LL-14) ─┐                                 run record +
 extraction_priorities (LL-8)├──▶  attribution prior (LL-8)   ├─▶ setting_proposal (LL-15) ─▶   pin bundle / bounds file (LL-16)
 regime-shift RCA (LL-10) ──┘      Ch13 LLM advisor (exists)   │   checked against vocabulary      │  apply_mode: human_approval (default)
                                   Strategy Advisor (exists) ──┘   and frozen list                 ▼
                                                                    ▼                              WATCHER pin route (F16)
                                                              compare_settings (LL-4):             │
                                                              candidate vs current on a            ▼
                                                              selection block, then confirmed      Step 1 (rigs: owner launch)
                                                              once on the sealed grade block       → Steps 3–6 → grader → evidence
                                                              (promotion: LL-12/LL-13)
```

- **Proposers today:**
  - The Chapter 13 LLM advisor. It proposes free-string parameters (B17).
  - The Strategy Advisor. Its `search_strategy` override is read and never used (S9).
  - Selfplay. It proposes nothing today (F12).
  - LL-8 and LL-14 add evidence-based proposers. LL-15 gives all proposers one vocabulary.
- **Validator:** the hit-rate grader, through LL-4. No proposal is "better" because of R², survivor count or attribution share. Those are only reasons to try it.
- **Applier:** none exists today. LL-16 adds one. It writes new files only, and it records the effective value it read back.
- **Promotion seam:** LL-13 keeps the transforms and LL-12 gates on hits. Chapter 13 stays the only writer of `learned_policy_active.json`, as the ratified contract requires.

---

## 4. How a learner compares two windows fairly on unseen draws

Two windows A and B are two different Step 1 configurations. Each produces its own survivors and its own learned model. The comparison is fair only if **the window is the only thing that differs** and **no draw used to choose between them is used to confirm the choice**.

1. **One sealed grade block, untouched by both pipelines.**
   - The counted block is holdout [1807, 3614), midday (owner ruling 08:08). Neither window may overlap it.
   - It must also lie after every draw either pipeline used: each sieve window, the Step 3 train history, the Step 3 label block, and every Optuna selection.
   - The grader enforces this per arm with `upstream_unseen_from_index` and `data_cutoff_index` (F17). Both windows therefore sit inside train history.
   - A window "near the present" means a high anchor, because the anchor counts from the oldest draw (`AUDIT_STEP1_OFFSET_REACH.md`, DAILY3 contract). That needs Brief II's domain above 100.
2. **Everything else identical, and checked.** LL-4 refuses the pair unless these are byte-equal or recorded-equal:
   - dataset sha256 and session filter;
   - Steps 2–6 configuration and feature schema;
   - Step 5 trials and seeds;
   - vote rule, `k` per draw and grade-block definition.
   - The run-record diff must be exactly the declared window fields (`window_size`, anchor, `sessions` if declared).
3. **Same pool size on every draw, then a paired test.**
   - With equal `k_t` the grader runs exact McNemar on the common draws. With unequal `k_t` it reports and does not test (G4).
   - Each window is also graded against chance on its own.
   - An unlearned arm per window (A0: Step 1 survivors voting with Step 6's rule) is included. It separates a window effect from a learning effect.
   - A uniform-random arm R is included too.
4. **Declared before grading, corrected for how many.**
   - All arms and comparisons go into the arm file before the run. The grader corrects over the family (Bonferroni by default, Holm selectable).
   - Adding a window after seeing results needs a new block.
5. **Choosing and confirming use different draws.**
   - If the learner looks at more than the declared pair (a search over windows), it chooses on a **selection block** and confirms the winner once on the grade block. The grade block is never part of the search. Re-grading an inspected block is refused (grader R13).
   - Where the selection block comes from is owner Q4.
6. **Run-to-run noise.**
   - The Step 1 sieve is deterministic for a window.
   - Step 5 training is not. Either fix its seeds in both run records, or run R replicates per window and compare across replicates. The run record says which.
7. **Power, said plainly.**
   - On 904 counted draws at k = 20, about 18 hits are expected by chance.
   - Window A must reach about 36 hits (2×) for the paired test to see it 78 % of the time. At 1.5× (27 hits) it is seen 33 % of the time.
   - Source: simulation `data/ch14_learn/power_two_windows_904.py` (sha256 `e9a889de…cfdb5f6`; it assumes independent hits between arms, the worst case for a paired test).
   - More grade draws come only from new real draws, from counting evening (owner Q6), or from several walk-forward origins. Each origin needs its own Step 1 fleet run per window.
8. **A null closes nothing.** "A and B not distinguishable on 904 draws" is a measured null for those two declared windows, reported first with its denominator. Per the lead-handling skill, it does not show the window does not matter.

---

## 5. Order of work, in waves (separate worktrees can run in parallel)

**Wave 1: first real indication of what to extract (about 3–4 days).** Three worktrees.
- **W1-a:** LL-1, then LL-2, then LL-3. These change Step 3 and Step 5 only; the default is today's behaviour.
- **W1-b:** LL-4, the comparison harness, against the grader as it stands. It waits for the H6/grader format choice (grader Q1).
- **W1-c:** LL-13 (3 h, no dependencies) and LL-15, the vocabulary.
- **Owner-go runs, VM101 only:** Step 3 on run H with `--per-seed-sieve-features on` (Step 3 on all 12,156 rows took the owner's 10:30 go; its measured run time is the lead's record, **[UNVERIFIED]** here). Then Step 5 for the variants: S5 off/on, and globals in/out through LL-3. Then H6 and the grader through LL-4.
- **What the owner gets:** the first graded answer to "does the per-seed sieve match quality, or does dropping the per-run columns, change pool hits on 904 unseen draws?" It comes with its denominators and the power caveat from §4.7.

**Wave 2: attribution on real predictions (about 3 days).** Two worktrees.
- **W2-a:** LL-5, then LL-6, then LL-7. These are sequential: the artifact, then the loader with A-NORM, then signed values.
- **W2-b:** LL-12. It starts after `selfplay-nn` lands, because it uses the same files.
- **Then LL-8, the first "what to extract" report**, from the wave-1 models. It is advisory, pointing at which groups LL-4 should ablate next.

**Wave 3: the learner can act (about 4 days).** Three worktrees.
- **W3-a:** LL-14 (selfplay proposer). Then LL-16 (applier; hand-landed WATCHER part).
- **W3-b:** LL-17 (window as target, Step 1 objective option). It starts after `anchor-brief2` delivers Brief II.
- **W3-c:** LL-11 (skip shape). The carrier choice is owner Q2; part (a) is hand-landed miner code.
- **LL-9 and LL-10** go in whichever worktree finishes first.

**Wave 4: closing the loop (about 1 day).**
- LL-18: the selfplay request and the queue of proposed Step 1 runs.
- `auto_within_bounds` only if the owner chooses it (Q3).

---

## 6. Owner questions (only where a real choice exists)

- **Q1.** If per-seed sieve match rates (LL-2) win on the grade block, should they become the default straight away, or stay a setting until a second grade block (new draws) agrees?
- **Q2.** For the skip-shape carrier (LL-11), which do you want? (a) a seed-keyed sidecar written by the miner, which is a hand-landed miner change, or (b) a smaller Step 3-only version that carries just each seed's winning constant skip, leaving hybrid skip shape for later.
- **Q3.** Should an approved setting change always wait for your yes (today's rule), or may the learner apply it by itself inside declared bounds after a graded win on a selection block? The second changes the Ch13 S1 ruling.
- **Q4.** Where should the learner's selection block come from? Options:
  - the end of train history, which moves the train end earlier;
  - the later part of the label block, which gives Step 3 fewer labels;
  - only new real draws as they arrive.
- **Q5.** Should Step 1 gain the optional "unlearned hits on the selection block" objective (LL-17b) next to survivor count? Or should the learner only choose among finished runs, with Optuna's objective left alone?
- **Q6.** With 904 counted midday draws, two settings must differ by about 2× in hits before a test can reliably tell them apart. For comparing settings only, should evening draws also be counted (1,807 draws)? This changes the 08:08 ruling for that use.
- **Q7.** Each new window needs a rig run that you launch. Would you approve windows in batches (one go for a queued list of N pinned windows) until delegated launching is built?

---

## 7. Marked UNVERIFIED or not done

- Whether CLAUDE.md's "worker code" Beta class covers Step 3's `full_scoring_worker.py` **[UNVERIFIED]**. Affects LL-1, LL-2, LL-11(b).
- F7 is a reading of the kernel source, not an executed check. Also by reading: on an early break, the slots after it are left uninitialised or stale.
- The size estimates are judgement, not measurement. Run times for owner-go runs are not estimated here, beyond the lead's recorded Step 3 go.
- The power figures come from a simulation with independent arms. With correlated arms the power is higher. They are not a property of run H.
- The `anchor-brief2` plan did not exist when this was written. LL-16 and LL-17 assume Brief II delivers a derived anchor domain, as the task anchor file describes. If it does not, the items still work inside 0–100.
- `TODO_TFM_FEATURE_CONTRACT_AND_ATTRIBUTION_ACTIVATION_v1_0.md` and the two companion proposals named by system map §15 do not exist (`TODO_CONSOLIDATED.md:139`). This plan does not write them. If the owner wants the formal document set, it is about 4 h of drafting from §2.
- No session changelog was written. The task asks for one plan file and no commit.
