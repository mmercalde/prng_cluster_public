# PLAN · Item 4 · Step 2 tuned settings reach Steps 3 and 5 · 2026-11-28

Team Alpha task agent. Prior record and the smallest plan. No code was written. Worktree on main
`5c0e8d2`; main tree read only. No run, no rig, no GPU, no relay. No draw values appear here.

## Prior record

### 1. Searches run

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rln -i -E "step2-repair\|step2_repair\|STEP2-WIRING\|STEP2-REPAIR\|step2_config_mode\|step2_apply\|optimal_scorer_config"` | `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` |
| S2 | `/bin/grep -n -i -E "step ?2\|step2\|scorer.meta\|optimal_scorer_config"` and `"tuned\|S108\|scorer settings\|steps 3 and 5"` | `docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` |
| S3 | `/bin/grep -n "X-STEP2-REPAIR\|X-STEP2-WIRING"` | `docs/exchange/LEDGER.md` (main tree) |
| S4 | `ls logs/e2e_session/ \| grep -i ruling`, then read the Step 2, defaults, order, W2 and architecture rulings; `logs/skipsw_session/OWNER_RULING_step2_O{1,2}_20261122.txt` | main tree |
| S5 | `git log`, `git show --stat 930fa8b`, `git diff --stat 41ad509 930fa8b`, `git diff --stat 41ad509 5c0e8d2 -- <code files>`, `git merge-tree 41ad509 5c0e8d2 930fa8b` (read-only preview, old mode) | main tree repo |
| S6 | Read: `docs/exchange/from_beta/X-STEP2-WIRING_R1_BETA_REVIEW.md` (all), `X-LOOP-OVERVIEW_R1_BETA_REVIEW.md` (all, Q3 in full), the four READY files inside 930fa8b, `docs/CHAPTER_3_ALIGNMENT_AUDIT.md` F1–F2 | main tree, branch blob |
| S7 | Live code reads at `5c0e8d2` (cited below) | this worktree |

### 2. Documents that already decide or record the subject

- **Owner O1, 2026-11-22 18:22:** "yes , we should fix step 2 so that the remaing steps can utilie the data" — wire the tuned settings into Steps 3 and 5, nothing removed (`logs/skipsw_session/OWNER_RULING_step2_O1_20261122.txt:1-2`).
- **Owner O2, 18:28:** the v4.3 Step 2 objective stays; `max_offset` (S107) stays parked (`OWNER_RULING_step2_O2_20261122.txt:1-2`).
- **Order of work:** item 4 = "Step 2 repair" (`logs/e2e_session/OWNER_RULING_next_work_20261126.txt:23`); third in the 2026-11-28 order, "item 4 (Step 2 settings reach Steps 3 and 5)" (`OWNER_RULING_architecture_reference_20261128.txt:2`); smallest version of each link (`:3`).
- **Defaults rule:** each default flips only when that work is landed, with the owner's yes at the time (`OWNER_RULING_defaults_20261123.txt:10`).
- **Switch landing order:** registry, then registrations, then manifest lines hand-landed by the owner (`OWNER_RULING_switch_registration_order_20261125.txt:4-6`).
- **W2 = yes:** Step 6 ranks Step 3's scored rows; built under item 6 (`OWNER_RULING_W2_step6_survivor_source_20261127.txt:4-6`).
- **W1 (label recipe) is open; "do not touch the label"** (`logs/e2e_session/LEAD_ANSWERS_STEP2_STAGE2_20261124.txt:6`, `LEAD_ANSWERS_STEP2_STAGE3_20261124.txt:6`).
- **Beta X-STEP2-WIRING R1** (opinion, not binding): one validated JSON argument per Step 3 job, pinned identity, label kept at today's recipe, NN settings as one starting candidate, fix Chapter 6 B3 first (`docs/exchange/from_beta/X-STEP2-WIRING_R1_BETA_REVIEW.md:73-77,82,90-100,104-107`). Ledger row: `docs/exchange/LEDGER.md:58`.
- **Beta X-LOOP-OVERVIEW R1:** marks the Step 2 transfer **PARTIAL** and links it to item 4 (`X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:52`). Q3: grading needs W2 for a normal-path pool (`:62`); the loop's rerun must carry one pinned context (`:63`); the gate must carry the candidate's effective settings (`:64`).
- **Chapter 3 audit F1/F2:** Step 2 runs the prohibited legacy converter and `mv`s a regular file over the finalizer's symlink (`docs/CHAPTER_3_ALIGNMENT_AUDIT.md:36-85`). TODO row: `docs/TODO_CONSOLIDATED.md:159`.
- **Chapter 6 B3:** the NN refit ignores the best trial's architecture (`docs/CHAPTER_6_AUDIT.md:195-207`, as cited by 930fa8b's READY B3; not re-read here).
- **Prior build:** private branch `step2-repair`, WIP snapshots `8b18486` and `930fa8b` ("uncommitted agent work, not reviewed, not landed"), base `41ad509`.
- **Never sent to Beta:** no `X-STEP2-REPAIR` row in `docs/exchange/LEDGER.md` (S3).

### 3. Labels for what this plan raises

| Item | Label |
|---|---|
| Wire the seven scorer settings into Step 3 | ALREADY RECORDED (O1; Beta R1 §1) |
| Keep the label (`holdout_quality`) on today's default scorer | ALREADY RECORDED (lead answers 2026-11-24; Beta R1 §2) |
| Pin the config to the NPZ it was tuned on; refuse a stale or foreign config | ALREADY RECORDED (Beta R1 §1; 930fa8b Stage 1) |
| Fix F1/F2 in the Step 2 shell | ALREADY RECORDED (audit F1/F2; TODO :159; 930fa8b C1) |
| Step 5 records the config identity and refuses mixed rows | ALREADY RECORDED (Beta R1 §2 "Step 5 inputs") |
| NN settings as one starting candidate + B3 refit fix | ALREADY RECORDED (Beta R1 §3; 930fa8b Stage 3 and B3 switch) |
| **Split: Step 5 NN candidate moves to a second piece, after the first run** | NEW (a sizing choice; see Q1) |
| **Item 4 does not touch Step 6; it relies on LL-1 `schema_check fail` until W2** | NEW (a scoping choice, no ruling changed) |
| **930fa8b is ported, not rebased** | NEW (finding of this plan, §4) |
| No TODO row tracks the item-4 wiring itself; only owner logs and Beta do | NEW (a status gap, for the lead) |
| Anything that CHANGES A RULING | None |

### 4. Not searched

The host outside this VM, ser8 archives, the private repository's other branches beyond
`step2-repair`, project files not in the repository, the rigs. The 930fa8b test suites were not run.
`docs/CHAPTER_6_AUDIT.md` B3 and `CHAPTER_4_AUDIT.md` were cited second-hand, not re-read.

---

## 1. What exists today (main `5c0e8d2`)

**Step 2 makes the settings.** It samples 11 values (`generate_scorer_jobs.py:52-66`) and writes
the flat `best.params` to `optimal_scorer_config.json` (`run_scorer_meta_optimizer.sh:304-309`).
No producer identity is written. A copy is tracked at the repo root (`git ls-files` lists
`optimal_scorer_config.json`; its keys are the 11 settings).

**Step 2 still has F1/F2.** The converter call and the `mv` are at
`run_scorer_meta_optimizer.sh:87,97`. This file has not changed since `41ad509`
(`git diff --stat 41ad509 5c0e8d2` is empty for it).

**Step 3 drops 9 of the 11.** WATCHER runs `run_step3_full_scoring.sh` (`agents/watcher_agent.py:416`).
The shell's config defaults to `optimal_scorer_config.json` (`run_step3_full_scoring.sh:69`) and
is passed only if the file exists (`:167-169`). The generator reads only `prng_type` and `mod`
(`generate_step3_scoring_jobs.py:201-209`); neither is in Step 2's output. Job args carry only
those two (`:241-249`). The worker builds the scorer with them alone
(`full_scoring_worker.py:358`), although the scorer takes a `config_dict` for all seven
(`survivor_scorer.py:176-198`).

**The label is tied to today's names.** The holdout label is computed with the same scorer
(`full_scoring_worker.py:423-438`) and reads `residue_1000_*`, `residue_8_*`, `residue_125_*` by
name (`holdout_quality.py:101-111`). A failure writes 0.0 (`full_scoring_worker.py:440-445`).

**Step 5 reads none of the 11.** No Python file outside Step 2/3 and the diagnostics reads
`optimal_scorer_config.json` (S7 grep: only `preflight_check.py:285`,
`run_scorer_meta_optimizer.py`, `generate_full_scoring_jobs.py:25`, and diagnostics scripts).
Its NN sampler has its own space (`meta_prediction_optimizer_anti_overfit.py:2578-2594`); the
refit default is `[256,128,64]` (`:974`, `:2850`).

**Step 6 guard already landed.** LL-1 `schema_check` (`off|warn|fail`) refuses rows that lack a
sidecar feature (`prediction_generator.py:843-854`; `models/feature_manifest.py:297-305`).
Step 6 still builds a default scorer on its intersection path (`prediction_generator.py:280-283`).

**LL-2 already landed the shared metadata merge** (`survivor_scorer.py:95-117`), which 930fa8b's
Stage 2 also built (`BATCH_METADATA_FIELDS` in its `survivor_scorer.py` diff).

**The walk-forward driver feeds Step 3 a config** (`scripts/diagnostics/e2e_walk_forward.py:408,925-947`).

## 2. What is missing

1. Step 2 fails on a real WATCHER run from F1/F2 (audit F1; TODO :159).
2. Step 2's file carries no identity, so Step 3 cannot tell a fresh config from the tracked copy.
3. Step 3 does not pass the seven scorer settings to the worker.
4. Step 5 does not know which config its rows came from, and does not use the four NN settings.
5. Nothing refuses rows scored under two different configs.

## 3. 930fa8b: reuse, rebase, or redo

**Verdict: redo on current main, porting pieces. Take C1 and C2 nearly as they are.**

Facts:

- **It is 54 commits behind.** Base `41ad509`; `git log 41ad509..5c0e8d2` has 54 commits.
- **It conflicts.** `git merge-tree 41ad509 5c0e8d2 930fa8b` shows 13 conflict blocks in 4 code
  files changed on both sides: `full_scoring_worker.py`, `meta_prediction_optimizer_anti_overfit.py`,
  `prediction_generator.py`, `survivor_scorer.py`. Main touched these with LL-1/2/3 (`7cac105`,
  `3216bc4`), LL-6 (`2384024`), Chapter 14 (`ba1d73e`), benching (`32e49f6`), 1b (`8128dcb`),
  W3 (`2b03fe8`).
- **Parts of it are now duplicated by landed work.**
  - Stage 2's fallback metadata merge = LL-2 `fallback_metadata_merge shared` (`survivor_scorer.py:95-117`).
  - Stage 2's Step 6 missing-feature refusal = LL-1 `schema_check fail` (`prediction_generator.py:843-854`).
  - Stage 2's NN scaler-width refusal overlaps 1b (`8128dcb`).
  - Stage 2's `utils/feature_contract.py` overlaps `models/feature_manifest.py`.
- **It is big and unreviewed.** 48 files, +9,110/−203; four stacked switches (pin, strict,
  apply, nn_refit_mode). The commit message says "not reviewed, not landed". No Beta round (S3).
- **C1 and C2 sit on files main has not touched.** `run_scorer_meta_optimizer.sh` and
  `scorer_trial_worker.py` are unchanged since `41ad509` and not in the conflict list. Their
  suites (`tests/test_step2_launcher_c1.py`, `tests/test_step2_worker_c2.py`) are new files.

What to carry over, as source to copy and trim, not as a rebase:

| From 930fa8b | Use |
|---|---|
| C1 shell repair (F1/F2/F10) + its 15-case suite | Take whole; rerun on main |
| C2 worker repair (F5/F14) + its suite | Take whole; rerun on main |
| Stage 1 pin writer in the shell, `utils/step2_config.py` (SCORER_KEYS, NN_KEYS, validator) | Trim to pin + validate + digest |
| Stage 3: second default-settings scorer for the label | Re-type on main's worker |
| Stage 3 Step 5 candidate + B3 `nn_refit_mode`, `utils/nn_refit.py` | Second piece (§4 piece C) |
| Stage 2 feature contract | Drop; LL-1/LL-2 cover it |

## 4. The smallest change that makes the link work

One switch, **`step2_apply`** `off|on`, default `off` (today, byte for byte). The run that
tests it sets it on. Three pieces, in order.

**Piece A0 — Step 2 can run (C1, C2).** Bring in 930fa8b's `run_scorer_meta_optimizer.sh` and
`scorer_trial_worker.py` with their two suites. C1 replaces the converter block with a fail-closed
NPZ check and refuses an incomplete study. Pin writing stays behind its own flag as built there.

**Piece A — Step 3 uses the seven settings.**
1. *Step 2 shell:* when pinning, write `optimal_scorer_config.pin.json` beside the unchanged flat
   file: config sha256, study name, best trial number, survivor NPZ sha256 (930fa8b Stage 1).
2. *Step 3 shell → generator:* pass `--step2-apply on`. The generator then
   - refuses if the pin is missing, its config sha256 does not match the file, or its NPZ sha256
     does not match the NPZ being scored;
   - checks the seven scorer keys: present, integer or finite float, three distinct positive moduli;
   - adds one argument per job, `--scorer-config-json '<7 keys + config_sha256>'`.
3. *Worker:* builds the scorer with `config_dict=` those seven. A second scorer with defaults
   computes `holdout_features` and `holdout_quality`, so the label stays today's (W1 open). Each
   row gets `metadata.step2 = {config_sha256, applied: true}`.
4. `max_offset` is delivered but changes nothing: `best_offset` is a constant 0 (Beta R1 §2
   "Effective Step 3 settings"). Record it as inactive; do not fix it here (O2).

**Piece B — Step 5 knows its rows' config.** With `--step2-apply on`, Step 5 reads the pin,
refuses before fitting if any row's `metadata.step2.config_sha256` differs from it or is absent,
and writes the pin digest and the 11 values into `data_context`, so they reach the sidecar.
Trees and NN train on the new features through the names Step 5 already infers from the rows.

**Piece C — Step 5 uses the four NN settings (next, after the first run).** Port 930fa8b's
`nn_refit_mode best_trial` (the B3 fix, own switch) and the one starting candidate (decode
`512_256_128` → `[512,256,128]`, scored on the same folds outside the study, winner refit).
Beta R1 §3 prefers this route. Step 2's objective gives these four values no training signal
(Beta R1 §3, `:92`), so they cannot move the first run's ranking much. That is why C waits.

**Step 6: no change in item 4.** Any run with `step2_apply on` must also set
`schema_check fail` until W2 lands under item 6. Then a renamed feature makes Step 6 refuse
loudly instead of filling zeros (`prediction_generator.py:843-854`).

**Manifests and registry:** `step2_apply` goes into `agent_manifests/full_scoring.json` and
`reinforcement.json` and the registry, owner hand-landed, code first
(`OWNER_RULING_switch_registration_order_20261125.txt:4`). Until then the switch is set on the
CLI for the test run.

Size guess (UNVERIFIED, from 930fa8b's diff sizes): pieces A and B add about 150–250 lines of
code over C1/C2, against 930fa8b's 9,110.

## 5. How to prove it on CPU with synthetic data

All CPU, `CUDA_VISIBLE_DEVICES=""`, one suite at a time.

1. **Off is today.** `step2_apply off`: generator jobs and chunks, worker output and Step 5
   compare-models argv and `data_context` byte-identical to `5c0e8d2` on a synthetic fixture.
2. **Settings arrive.** Fixture config with distinct non-default values (for example moduli 7, 97,
   997). Run generator → worker on 20 synthetic survivors. Assert columns are
   `residue_7_*`, `residue_97_*`, `residue_997_*` and `temporal_stability_*` values differ from off.
3. **Label unchanged.** The same rows' `holdout_quality` and `holdout_features` equal the off run's exactly.
4. **The JSON argument survives transport.** Pass a job through the coordinator's job-file
   heredoc (`scripts_coordinator.py:993`) and the worker's argparse on localhost; assert equal
   dicts. (930fa8b checked this by reading only.)
5. **Refusals.** Missing pin; pin config sha256 wrong; pin NPZ sha256 wrong; a missing key; two
   equal moduli; Step 5 given rows with two different digests; Step 5 given rows without a digest.
   Each stops before work with a clear message.
6. **Step 5 records it.** Run Step 5 single-model catboost on the scored fixture; the sidecar
   `data_context` holds the pin digest and 11 values.
7. **Step 6 refuses a mismatch.** A model trained on renamed columns, Step 6 on the intersection
   path with `schema_check fail`: refuses.
8. **Mutants.** Drop the config arg in the generator; build the worker scorer without
   `config_dict`; compute the label with the applied scorer; skip the Step 5 digest check. Each
   must turn a test red.
9. C1 and C2 suites rerun on main unchanged.

None of this is a hit-rate result. The settling measurement is the walk-forward on back draws:
`step2_apply off` against `on`, same unseen draws, same `k`, hits against the current pool and
`k/1000` (Beta R1 §4 item 4). That belongs to the item-7 gate.

## 6. What this touches that other items also touch

| File or record | Also touched by |
|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | Item 1 Step 5 guard (`docs/drafts/step5_vmap_guard_v1/`); item 5 trees in parallel; piece C |
| `train_single_trial.py` | Item 5; piece C (B3) |
| `full_scoring_worker.py`, `survivor_scorer.py` | LL-2 (landed); item 6 if Step 3 gets a rerun context |
| `prediction_generator.py` | Item 6 W2 and the grading link (item "4 NEW"); item 4 does not edit it |
| `agent_manifests/full_scoring.json`, `reinforcement.json`, `agents/registry/parameter_registry.py` | Every switch; owner hand-lands |
| `run_step3_full_scoring.sh`, `generate_step3_scoring_jobs.py` | Item 6 (Chapter 13 3→5→6 rerun must pass the same pinned config, Beta X-LOOP Q3 `:63`) |
| `scripts/diagnostics/e2e_walk_forward.py` | Item 7 gate: it must pass `--step2-apply` and the pin to Step 3 so a candidate's settings replay (Beta X-LOOP Q3 `:64`) |
| tracked `optimal_scorer_config.json` | Every Step 3 run reads it if no fresh one exists; with `on` it is refused without a pin |

## 7. Open questions for the owner

1. **Is item 4 done for the first run with Step 3 using the seven scorer settings and Step 5
   recording them, with the four NN settings (piece C) coming next?** Recommendation: yes. The
   NN values get no signal from Step 2's objective, and the scorer settings change the features
   every model trains on.

Status, not new questions: W1 (the label recipe) stays open and untouched; `max_offset` stays
inactive under O2; the first publication and any default flip still need the owner's yes.
