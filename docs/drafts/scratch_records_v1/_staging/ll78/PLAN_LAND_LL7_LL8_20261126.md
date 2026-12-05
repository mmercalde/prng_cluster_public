# PLAN · landing LL-7, LL-8 and the WATCHER why-report automation onto main `933a4a0` (revised 2026-11-26)

- **Replaces, does not edit:** `~/tfm_worktrees/ll6-land/docs/drafts/loop_v1/PLAN_LAND_LL7_LL8_20261125.md` (the "old plan"). The old plan is left untouched.
- **Inputs:** the old plan; this morning's check `~/tfm_worktrees/_review/agents_20261126/ll78.txt`; owner rulings `logs/e2e_session/OWNER_RULING_ll78_plan_20261126.txt` and `OWNER_RULING_benching_switch_20261126.txt`; Beta `docs/exchange/from_beta/X-LL6-BUNDLE_R1_BETA_REVIEW.md`.
- **Base (pinned):** main = `933a4a08ac38fa1800f025905019793eca7c9022`. Branch: `ch14-learn` = `7368f34d72eddd90f0173fd9c456229bb7245f04` (WIP snapshot; merge base with main `41ad5091ee182a072b6c3610fb0c05196b8e6d23`).
- **Documents only.** No commit, no push, no suite run, no pipeline launch, no file edited in any git tree. Nothing lands without the owner's yes (`OWNER_RULING_ll78_plan_20261126.txt:4`).

## Prior record

Owner rule 2026-11-13 (`CLAUDE.md` "Prior record first"; `AGENTS.md:56-67`).

**1. Searches run** (all on main `933a4a0` unless stated):

| # | Command | Scope |
|---|---|---|
| S1 | `git grep -lE "LL-7\|LL-8\|attribution_cycle\|TODO-WHY\|why-report\|why_report\|benching"` | `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/TFM_SYSTEM_MAP*`, `CLAUDE.md`, `AGENTS.md` (`docs/TB_RULING_REQUEST_*` is covered by the `TB_RULING_*` glob) |
| S2 | `grep -nE` of the same pattern inside each S1 hit, and the hits read in context | the 12 files S1 returned |
| S3 | `ls docs/exchange/from_beta \| grep -iE "ll6\|ch14\|bench\|switch\|registry"` | Beta's reviews on the neighbouring landings |
| S4 | read in full: `X-LL6-BUNDLE_R1_BETA_REVIEW.md`; read in part: `X-CH14-DIAG_R1` and `_R3`, `X-LL6-BUNDLE_R2_ALPHA_CLOSING_NOTE.md` | Q3, Q4, Finding 2; benching precedent |
| S5 | `sed -n` of `chapter_13_diagnostics.py:438-510,590-670,733-760,850-885` | Beta Finding 2's diagnostics anchors |
| S6 | `git rev-parse`, `git diff --stat 2384024 933a4a0 -- <every file the units touch or call>` | rebase check (§1) |
| S7 | `git show ch14-learn:<file>` and `git diff 933a4a0 ch14-learn -- per_survivor_attribution.py` | the branch sources |
| S8 | `scripts/owner_land.py:80-95`, `scripts/gate12_parity_gate.py:174`, `scripts/diagnostics/switch_check.py:1-40,137,519,568` | hand-landed list, governed files, switch rules |
| S9 | read `logs/e2e_session/OWNER_RULINGS_pending_list_20261124.txt:20-33` and the two 2026-11-26 owner rulings | TODO-WHY-1 and today's decisions |
| S10 | `ls tests/` and the run lines of `tests/test_ch14_diag_*.py`, `tests/test_registry_*.py`; `docs/drafts/loop_v1/NOTE_REGISTRY_SUITES_FAILING_ON_MAIN_20261125.md:1-25` | post-landing suites and their known reds |

**2. Documents that already decide, order or record the subject:**
- **Order LL-6 → LL-7 → LL-8:** `logs/e2e_session/TASK_LOOP_ADDENDUM_3.txt:14` (cited by the old plan; not re-read this session).
- **Signed attribution and the positional ban:** system map §5 and §4.5 (`docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md:121`, `:113`; cited by the old plan, not re-read).
- **Chapter 13 cannot run attribution yet (no producer for its reader, no trigger inputs):** `docs/CHAPTER_13_AUDIT.md:149` (B15).
- **TODO-WHY-1:** `OWNER_RULINGS_pending_list_20261124.txt:27-28`: build the automatic trigger **and** the automatic queue "once real reports have shown they are useful"; until then the lead runs LL-8 by hand. Repeated at `docs/LEADS.md:891-897`.
- **Never drop a model; poor health → why-report, researched by the system:** `OWNER_RULINGS_pending_list_20261124.txt:23-24` (ruling at `:24`); `CLAUDE.md` learning loop §3; `AGENTS.md:54`.
- **Benching switch and stage 1 / stage 2 WATCHER:** `OWNER_RULING_benching_switch_20261126.txt:3-6` (07:07 build the switch, Beta first; 07:10 stage 1 WATCHER lists open flags and notifies; stage 2 WATCHER starts the why-report itself).
- **Stage 2 added to this plan as a named step, and the three decisions:** `OWNER_RULING_ll78_plan_20261126.txt:2-3` (07:17 proposal; 07:22 owner "yes … autonomy is the end goal").
- **Beta X-LL6-BUNDLE R1:** Q3 `:48-50`, Q4 `:52-54`, Finding 2 `:65`. Alpha recorded Q3 as an LL-7/LL-8 follow-up: `docs/exchange/to_beta/X-LL6-BUNDLE_R2_ALPHA_CLOSING_NOTE.md:49`, `:123-125`.
- **Ch14-diag landing** (`ba1d73e`) and **registry parts 2-3** (`b61cc06`, `7e9c5ff`, `3216bc4`): their suites now exist on main (§7).
- **Known reds on clean main** in the registry-importing suites: `docs/drafts/loop_v1/NOTE_REGISTRY_SUITES_FAILING_ON_MAIN_20261125.md:9-16`.
- **Switch rules:** `scripts/diagnostics/switch_check.py:7-20` (KNOW = `agents/registry/parameter_registry.py`; REACH = `agent_manifests/<step>.json`; `watcher_policies.json` leaves walked, `:34`, `:519`, `:568`).

**3. Labels:**

| Item | Label |
|---|---|
| LL-7 / LL-8 design and order | ALREADY RECORDED (`TASK_LOOP_ADDENDUM_3.txt:14`) |
| Q3 tier fix inside LL-7 | ALREADY RECORDED; **decided** by the owner today (`OWNER_RULING_ll78_plan_20261126.txt:2-3`, decision 1) |
| Finding 2(a), refuse positional input under `canonical` | ALREADY RECORDED (Beta `:65`); assigned to LL-7 by the old plan |
| Finding 2(b), record ↔ checkpoint and schema binding, deferred to B15 / LL-9 | ALREADY RECORDED; **decided** today (decision 2) |
| Finding 2, the `chapter_13_diagnostics.py:599-667`, `:862-879` part | NEW in this plan (the old plan did not address it); placed inside the decided deferral (§4) |
| LL-8 checkpoint pin required | **decided** today (decision 3) |
| Beta Q4 A-NORM limit, gate in LL-8 | NEW in this plan (Beta's Q4 is ALREADY RECORDED at `:52-54`) |
| Rebase to `933a4a0`; `owner_land.py` anchor; ch14-diag and registry suites in the post-landing checks | NEW (from this morning's check `ll78.txt` §2-§3) |
| WATCHER why-report automation (unit W) | ALREADY RECORDED as TODO-WHY-1; its timing condition ("once real reports have shown they are useful") is **changed by the owner** at 07:22 today, so it is scheduled now. Not a ruling change by Alpha |
| TODO-WHY-1's *queue* half (WATCHER queues the suggested test) | ALREADY RECORDED; **not** in unit W (§6.8, question Q-A) |

**4. Not searched:** the host and Proxmox, ser8 archives, the private repository, the rigs, `ch14-learn`'s untracked `data/`, project files outside the repository, the system map and audit lines the old plan cites (taken from the old plan; this morning's check read three and they matched, `ll78.txt` "Unverified"), and the benching-switch work in progress (not landed; no file to read).

## Plain summary

1. **Four units, in order, each separately landable and default-off:** LL-7 (signed attribution + Beta Q3 tier fix + Finding 2(a)), LL-8 (the attribution-cycle script, with a required checkpoint pin and a new Q4 gate), U4 (notes, any time after LL-8 or with it), and **W** (WATCHER why-report automation, after LL-8 *and* after the benching switch lands). W is split into W1 (a runner script, agent-landable) and W2 (the WATCHER hook, which the owner lands by hand).
2. **Rebase:** nothing that LL-7 or LL-8 touches or calls changed between `2384024` and `933a4a0` (S6, empty diff). Every code anchor re-checked holds (§1).
3. **Pools and hit measurement are unchanged at defaults by every unit.** W's report is advisory and changes no setting.
4. **Three owner decisions are recorded as decided** (§2).

## 1. Rebase: anchors re-verified on `933a4a0`

`git diff --stat 2384024 933a4a0 -- per_survivor_attribution.py chapter_13_orchestrator.py chapter_13_diagnostics.py models/ scripts/diagnostics/e2e_miss_report.py scripts/diagnostics/e2e_vote_npz.py scripts/diagnostics/e2e_vote_harness.py tests/test_ll6_inference_bundle.py scripts/owner_land.py` is empty. The 10 commits since `2384024` do not touch these files.

| Anchor (old plan) | On `933a4a0` | Status |
|---|---|---|
| `per_survivor_attribution.py` blob `71481787` | `7148178719653719…` | holds |
| branch `per_survivor_attribution.py` `5353a658`, +253 −0 | `5353a6588d10…`; `git diff --stat 933a4a0 ch14-learn` = 253 insertions | holds |
| `chapter_13_orchestrator.py` blob `3b8c725b` | `3b8c725bf424…` (same as `2384024`) | holds |
| branch `attribution_cycle.py` `f4a8adbd`, test `128eae07` | `f4a8adbd7056…`, `128eae074083…` | holds |
| `_c13_model_input` `chapter_13_orchestrator.py:89-99` | `:89-99`; positional width check `:94-97` | holds |
| `--c13-model-loader` default `legacy` | `chapter_13_orchestrator.py:86`, `:132` | holds |
| regime-shift call `:845-847` | call opens at `:845`, arguments `:846` | holds (`:845-846`) |
| `_run_regime_shift_analysis` `:859-904`; its `compare_pool_tiers` call | `:859`; call at `:873`; ends before `:906` | holds |
| reader `load_predictions_from_disk` `:922-985`, default `ranked_predictions.json` | `:922-924` | holds |
| `compare_pool_tiers` `per_survivor_attribution.py:323`; `np.array(s["features"])` `:387` | `:323`; `:387` | holds |
| LL-7 `_names_sha` | branch `per_survivor_attribution.py:344` | holds |
| miss-report sha256 `ec7c7ad1…` = pin in branch `attribution_cycle.py:57` | `sha256sum` = `ec7c7ad16b25…6d116d76` | holds |
| branch default miss-report path into another worktree | branch `attribution_cycle.py:56` | holds (still to fix) |
| optional checkpoint pin | branch `attribution_cycle.py:222-224` | holds (to make required) |
| A-NORM inside LL-8 | branch `attribution_cycle.py:269-272` | holds |
| ADVISORY label | branch `attribution_cycle.py:58` | holds |
| `--out-dir` must be under `<worktree>/data/` | branch `attribution_cycle.py:192`, `:206` | holds |
| `e2e_vote_npz.py:10-12`, `:91` | as cited | holds |
| vote-harness name hash `e2e_vote_harness.py:714`; `.jsonl` writer `:83` | as cited | holds |
| **hand-landed list `scripts/owner_land.py:25-28`** | **wrong.** The list is `HAND_LANDED_FILES` `:86` (`agents/watcher_agent.py`, `gate12_launch.sh`, `scripts/gate12_parity_gate.py`) and `HAND_LANDED_DIRS` `:87` (`miner/`, `agent_manifests/`) | **fixed here.** LL-7, LL-8, U4 and W1 are not on it; **W2 is** (`agents/watcher_agent.py`) |
| `GOVERNED_FILES` `scripts/gate12_parity_gate.py:174` | `:174` | holds |
| LL-6 test baseline pin | `tests/test_ll6_inference_bundle.py:60` = `7f4505a…` (LL-6's own; unchanged) | holds |

**The new pinned baselines:**
- LL-7's tests pin `933a4a08ac38fa1800f025905019793eca7c9022` (full sha; `HEAD` refused; precondition: the baseline lacks `per_survivor_attribution_signed`, the tree has it). If main moves before LL-7 lands, re-run S6 and re-pin.
- LL-8's tests pin the LL-7 landing commit (not known yet; full sha filled in at task time).
- W1's tests pin the LL-8 landing commit, or the benching-switch landing commit if that is later.

## 2. Owner decisions, recorded as decided

From `OWNER_RULING_ll78_plan_20261126.txt:2-3` (07:17 proposal, 07:22 "yes- thats the option that makes sense? autonomy is the end goal"):

| # | Decision | Where it acts |
|---|---|---|
| D1 | The Beta LL-6 R1 Q3 tier fix is folded into LL-7 as new work (it is not on the branch). | LL-7 §3.2 |
| D2 | Finding 2(b) is deferred to the Chapter 13 activation work (B15 / LL-9). `canonical` stays off real artifacts until then. | §4 |
| D3 | LL-8's checkpoint pin is required. | LL-8 §5.2 |
| D4 | WATCHER stage 2 (WATCHER calls LL-8 when a flag is raised and attaches the report) is added as a named step right after LL-8. | Unit W, §6 |

Still open from this morning's check (`ll78.txt` §6 items 4-5): whether Beta reviews each unit before commit, and when U4 lands. §8 gives a proposal; the owner decides.

## 3. LL-7: signed attribution, Q3 tier fix, Finding 2(a)

### 3.1 Files

| Path | Change | Class |
|---|---|---|
| `per_survivor_attribution.py` | branch's +253 (signed functions, `_names_sha`, `_check_names`, `_nn_signed`, `per_survivor_attribution_signed`, matrix form); plus `compare_pool_tiers(…, bundle=None)` | additive; existing functions unchanged when `bundle is None` |
| `chapter_13_orchestrator.py` | pass the bundle from `post_draw_root_cause_analysis` (`:695`) through `_run_regime_shift_analysis` (`:845`, `:859`) to `compare_pool_tiers` (`:873`); `_c13_model_input` (`:89-99`) refuses a positional list (Finding 2(a)) | acts only under `canonical` |
| `tests/test_ll7_signed_attribution.py` | new | test |

### 3.2 What changes
- **Q3:** when a bundle is present, every tier input is built by `_c13_model_input` (`bundle.vector`, then `bundle.transform`), the same as the attribution path. With no bundle, the `np.array(s["features"])` path (`per_survivor_attribution.py:387`) is byte-for-byte today's.
- **Finding 2(a):** under `canonical`, a positional list is refused, even at matching width (removes the `:94-97` width-only acceptance; system map §4.5). Legacy is not touched.

### 3.3 Tests (LL-6 standard: full-sha pin, `--out` and `--boundary`, cache and temp roots redirected before imports, sibling-write negative control, source mutants credited only when green unmutated; reuse `build_fixtures`, `redirect_env_roots`, `boundary_snapshot`, `make_mutant_dir` by import from `tests/test_ll6_inference_bundle.py`, without editing it)
- tree completeness ≤ 1e-4; NN integrated-gradients residual shrinks with steps; batch = row at 1e-6 (re-declared after measurement, float32 summation order; stated in the READY note); old absolute output unchanged against `933a4a0`; name and count checks fail closed.
- Q3: named rows in a regime-shift fixture write a tier file equal to the tier comparison on the bundle vectors; legacy tier output equal to the pinned baseline.
- Finding 2(a): a same-width reordered positional vector is refused under `canonical`.
- The real handoff is exercised (Beta Q5 handoff mutant, `X-LL6-BUNDLE_R1:60`): replacing the bundle hand-off with `bundle=None` must turn the Q3 gate red.
- Mutants: the branch's five (`drop_sign`, `positional_zip`, `nested_bands`, `global_counted_as_seed_evidence`, `abstention_ignored`, as source mutants) plus `tier_unscaled`, `tier_raw_features`, `positional_accepted_at_width`, `handoff_dropped`.

### 3.4 Pools and hits
None at defaults. The new code runs only under `--c13-model-loader canonical` (default `legacy`, `chapter_13_orchestrator.py:132`), which is observe-only root cause. Steps 1-6, the vote harness and the grader are untouched.

## 4. Beta Finding 2 and `chapter_13_diagnostics.py:599-667`, `:862-879`

**What those lines do (read on `933a4a0`):**
- `:599-667` is `generate_summary_flags`. Its only schema check is `SCHEMA_MISMATCH` at `:638`, read as `feature_diagnostics.get("schema_hash_match", True)`.
- That value comes from `compute_feature_diagnostics` (`:438-510`). It starts `True` (`:455`) and only compares the model meta's `feature_hash`/`schema_hash` (`:448`) with **the previous run's** stored hash (`:457-463`). If either hash is absent, it stays `True`.
- `:862-879` builds the diagnostics record. Its `data_fingerprint` (`:859`, from `compute_data_fingerprint` `:733-742`) hashes only the draw value, the draw ID and the **count** of predictions. No checkpoint hash, no feature-schema hash, no row content.

**Measured fact, no verdict:** a ranked-prediction record made by a different checkpoint, or with reordered features, produces the same fingerprint and no `SCHEMA_MISMATCH` flag. This is the diagnostics side of Finding 2(b): the record is not bound to the model that is analysed.

**Where it goes:** inside D2. It is record binding, so it is deferred to B15 / LL-9 with the rest of 2(b). It is not in LL-7 or LL-8. **LL-8 does not call `chapter_13_diagnostics.py`** (its imports are `models.inference_bundle`, `models.feature_manifest`, `per_survivor_attribution`; branch `attribution_cycle.py:210-212`), so LL-8's output is not exposed to it.

**What LL-9 must include, written down now so it is not lost:**
1. the diagnostics fingerprint includes the record's `model_id.checkpoint_sha256` and feature-schema hash, and the bundle's;
2. one declared name-hash convention (three exist today: `e2e_vote_harness.py:714` JSON of names; branch `per_survivor_attribution.py:344` comma join; the sidecar's `feature_schema_hash`);
3. under `canonical`, a missing hash is a mismatch (fail closed), not a match;
4. `SCHEMA_MISMATCH` is raised when the record's hash differs from the loaded model's, not only from the previous run's.

**Hit-rate framing:** the risk is a why-report or root cause that describes the wrong ranking. That would point walk-forward tests at the wrong variant. It does not change pools or the grader. Until LL-9, `canonical` is not used on real artifacts (D2); LL-7's READY note says so.

## 5. LL-8: attribution-cycle script

### 5.1 Files
| Path | Change | Class |
|---|---|---|
| `scripts/diagnostics/attribution_cycle.py` | branch `f4a8adbd` plus §5.2 | new, stand-alone |
| `tests/test_ll8_attribution_cycle.py` | new | test |

### 5.2 Changes from the branch
1. **Miss-report default** = `REPO_ROOT / "scripts/diagnostics/e2e_miss_report.py"` (not branch `:56`). The pinned sha256 already equals main's copy.
2. **Checkpoint pin required (D3):** a spec with no `expect_checkpoint_sha256` is refused (today optional, `:222-224`). `run_record.json` also records the bundle's `feature_schema_hash`, `checkpoint_path` and the sidecar's written path.
3. **Beta Q4 gate, new (G-Q4-SCALER).** Facts: for an NN, Step 6 loads its scaler from the path **written** in the sidecar (`prediction_generator.py:349-366`); if that file is missing it runs **without a scaler** (`models/inference_bundle.py:75-78`, best effort), while the model itself loads from `models_dir/<basename>` (`models/model_factory.py:318-330`). The bundle's default `scaler_source="resolved"` (`models/inference_bundle.py:229`, `:253`) scales anyway. LL-8's A-NORM (`:269-272`) compares the bundle's attribution forward with **the bundle's own** prediction, so it passes, while the ranking it explains is not the one Step 6 made (Beta measured a score gap up to 4.55, `X-LL6-BUNDLE_R1:54`).
   - **Gate:** if `model_type == "neural_net"` and the sidecar's written `checkpoint_path` does not exist, LL-8 refuses with a `CycleError` naming Beta X-LL6 Q4, unless the spec sets `scaler_source: "as_written"` (then the bundle reproduces Step 6's unscaled run, and the report header says "reproduces Step 6's run without its scaler").
   - `scaler_source` is recorded in `run_record.json` and in the report.
   - **Stated limit:** A-NORM in LL-8 checks attribution against LL-8's own forward. It is not a check against the Step 6 scores that were written to disk. A spec that names Step 6's prediction file could add that check later; not in this unit.

### 5.3 Tests (same standard as §3.3; baseline = the LL-7 landing commit)
- runs end-to-end with A-NORM inside; a planted per-seed signal ranks first; per-run columns are context only; sparse cohorts abstain; bands are disjoint; priorities carry the advisory label and the LL-3 variants.
- refusals: votes sha, miss-report sha, out-dir outside `data/`, **missing checkpoint pin**, **wrong checkpoint pin** (same family, same width; W2's wrong-checkpoint mutant, Beta `:60`), **NN with the written path missing and no `scaler_source`** (G-Q4-SCALER), and its positive control (`as_written` runs and labels the report).
- no write outside `--out-dir`; `MPLCONFIGDIR` and temp under `--out`.
- Mutants: `pin_optional`, `q4_gate_removed`, `default_path_other_worktree`, `anorm_skipped`, plus the branch's LL-8 set.

### 5.4 Pools and hits
None. Stand-alone, read-only on its inputs, writes only under `--out-dir`, labelled advisory (`:58`). The grader stays the only measurement.

## 6. Unit W: WATCHER why-report automation (closes TODO-WHY-1's trigger half)

### 6.1 What it does
When the training health check raises a **why-report flag** for a model family, WATCHER runs the LL-8 attribution cycle for that family, attaches the report to the flag, and closes the flag. The report is advisory. It changes no setting, benches nothing, retrains nothing.

### 6.2 Dependencies (hard; W does not start until both are landed)
- **LL-8 landed** (§5).
- **The benching-switch landing** (`OWNER_RULING_benching_switch_20261126.txt:3-6`): default off, never skip, flag for a why-report; stage 1 WATCHER lists open flags at the top of its summary and notifies the owner. **The flag's file, format, open/closed states and attach field are taken from that landing, not invented here.** This plan names the fields W needs (§6.4); if the landed format lacks one, that is a change request to the benching-switch work, not a parallel format.

### 6.3 Split into two small units
| Unit | Path | Lands by |
|---|---|---|
| **W1** | `scripts/diagnostics/why_report_runner.py` (new): given one open flag, build an LL-8 spec from the run's artifacts, run LL-8 as a child process with a time limit, write the report under `data/`, attach or fail the flag. Stand-alone; callable by hand. | agent prepares, owner commits; not hand-landed |
| **W1 tests** | `tests/test_why_report_runner.py` | as above |
| **W2** | `agents/watcher_agent.py`: one call to W1 for each open flag, after the health handling (`_handle_training_health`, `agents/watcher_agent.py:2555`; health call `:3188-3190`), gated by the switch | **owner by hand** (`scripts/owner_land.py:86`) |
| **W2 switch** | a key in `watcher_policies.json`, e.g. `training_diagnostics.why_report_auto` = `off` (default) \| `on` | the policy key follows the precedent the benching switch sets; `switch_check.py` must report it registered and reachable |

### 6.4 Fields W needs from the flag (to confirm against the benching-switch landing)
family, run ID, the model's `models_dir` and checkpoint sha256, the Step 3 survivors file, status (`open` / `closed` / `why_report_failed`), and an attach field for the report path, its sha256, and the run record path.

### 6.5 Inputs LL-8 needs that a flag does not carry
LL-8 needs a vote matrix and graded draws (`grade_dirs` with `per_draw.jsonl` + `SHA256SUMS`, branch `attribution_cycle.py:236-255`). A training-health flag is raised after Step 5, before any grading of that model. W1 must locate the latest graded walk-forward block for that run. **If none exists, the run fails with reason `no_graded_block`, and that failure is surfaced (§6.7), not hidden.** Which block to use is question Q-B.

### 6.6 What must be measured to show it works
1. **Trigger coverage:** on synthetic flags (CLAUDE.md §1.7, synthetic triggers for gated paths), every open flag gets exactly one runner attempt per WATCHER run. Reported as attempts / open flags.
2. **Parity with the hand run:** the attached report equals a hand run of LL-8 on the same spec, byte for byte apart from declared timestamp fields.
3. **Binding:** the attached sha256 equals the report file's sha256; the report's checkpoint sha equals the flag's.
4. **Advisory only:** sha256 of `watcher_policies.json`, `agent_manifests/*.json`, `diagnostics_outputs/model_skip_registry.json` and the Step argv WATCHER builds are identical before and after a run with the switch on.
5. **Off is today:** with the switch off, WATCHER's actions, summary and files are the same as main's (pinned baseline); open flags stay open and stage 1 still lists them.
6. **Cost:** wall time and peak RSS of one runner call (LL-8 imports `resource`; record `ru_maxrss`). [UNVERIFIED: LL-8's peak RSS on a 12,156-row block is not recorded in anything read here. Measure on a fixture and on block 0 before W2 lands; VM 101 has 15.5 GiB and no swap (`~/CLAUDE.md` rule 9).]
7. **In use (after landing):** for the first real flags, the counts closed-with-report / failed / still open, each with its denominator. This is the "real reports shown useful" evidence TODO-WHY-1 asked for; the owner reads the first ones.

### 6.7 Failures are surfaced, not swallowed
- Any runner failure (spec build, missing inputs, LL-8 `CycleError` including G-Q4-SCALER, non-zero exit, time limit, out-of-memory kill) sets the flag to `why_report_failed` with the error class, the message, and the log path. **The flag is never closed on a failure.**
- A failed flag stays at the top of WATCHER's stage-1 summary, marked failed, and goes in the owner notification.
- One attempt per flag per WATCHER run; no retry loop inside a run. The attempt count is stored on the flag.
- The runner is a child process. A runner crash cannot stop or change the pipeline run, and WATCHER logs it at `error` level (not `debug`, not a bare `except: pass`). A test checks that no `except` in W1 or W2 drops an error without writing it to the flag.
- The pipeline's own result does not depend on the runner, so a failure cannot turn a pipeline success into a failure, or the other way round.

### 6.8 Not in W
- TODO-WHY-1's **queue half** (WATCHER queues the walk-forward test the report suggests). W closes the trigger half only. See Q-A.
- Any setting change, benching, or retraining driven by the report.
- `canonical` Chapter 13 (D2).

### 6.9 Tests W needs
- **W1 (`tests/test_why_report_runner.py`):** synthetic flag → report attached and flag closed; parity with the hand LL-8 run; each failure (`no_graded_block`, missing survivors, sha mismatch, G-Q4-SCALER, child exit non-zero, time limit) → `why_report_failed` with reason, flag not closed; no write outside its `data/` out root; settings files sha-identical before and after; one attempt per flag. Mutants: `close_on_failure`, `swallow_exception`, `skip_attach_sha`, `write_policy`, `retry_loop`.
- **W2 (with the owner's hand landing):** switch off → WATCHER summary and actions identical to the pinned base on a synthetic flag; switch on → runner called once per open flag, failed flags listed at the top of the summary and in the notification; a runner that raises does not change the pipeline's result. `switch_check.py` reports the new key registered and reachable. Bad switch value → refused the way the ch14-diag settings are (`X-CH14-DIAG_R1:99`).

### 6.10 Pools and hits
None. W reads run outputs and writes a report and a flag status. Any variant a report points to is still judged on the walk-forward by the grader (LL-3, LL-4).

## 7. Post-landing checks (each unit, on a fresh detached worktree of main after it lands)

Run sequentially, never at the same time (S172 lesson, memory "suites must run sequentially"). Compare with the same suites on clean `933a4a0`: a suite red on clean main and red after with the same cause is a known red (`NOTE_REGISTRY_SUITES_FAILING_ON_MAIN_20261125.md:9-16`), not a regression.

| Suite | LL-7 | LL-8 | W1 | W2 |
|---|---|---|---|---|
| the unit's own new test | ✓ | ✓ | ✓ | ✓ |
| `tests/test_ll6_inference_bundle.py` (LL-7 edits `chapter_13_orchestrator.py`) | ✓ | ✓ | | |
| `tests/test_ll7_signed_attribution.py` | | ✓ | ✓ | |
| `tests/test_ll_feature_settings.py` | ✓ | ✓ | | |
| vote suites `test_e2e_vote_harness.py`, `test_e2e_vote_ll5.py`, `test_e2e_vote_ordering.py` | ✓ | ✓ | | |
| walk-forward self-test (`scripts/diagnostics/e2e_walk_forward.py`, mutant env `E2E_WF_MUTANT`, `:107`) | ✓ | ✓ | | |
| **ch14-diag:** `tests/test_ch14_diag_wave1.py`, `test_ch14_diag_wave2.py` (pytest, `--basetemp` under `data/`, `-p no:cacheprovider`; run lines at `:15-16`, `:16-17`), `test_ch14_diag_land_defaults.py --out …` | ✓ | ✓ | ✓ | ✓ |
| **registry:** `tests/test_registry_repair.py`, `tests/test_registry_ll_register.py` (`python3 -B`; `:12`, `:33`) | ✓ | ✓ | ✓ | ✓ |
| `scripts/diagnostics/switch_check.py` at the landed commit | | | | ✓ |
| the benching-switch suite (from that landing) | | | ✓ | ✓ |

CPU only (`CUDA_VISIBLE_DEVICES=` as in the ch14-diag run lines). All output under the worktree's `data/`, never `/tmp`.

## 8. Order, and what goes to Beta

| Step | Unit | Needs before it | To Beta before commit (proposal; the owner decides, §2 open item) |
|---|---|---|---|
| 1 | **LL-7** | owner yes | Yes: it carries Beta's own Q3 and Finding 2(a) fixes, and touches Chapter 13. Ask: Q3 vector parity, 2(a) refusal, handoff mutant, legacy byte identity |
| 2 | **LL-8** | LL-7 landed | Yes: the G-Q4-SCALER gate answers Beta Q4. Ask: is the gate and its stated limit sufficient; required pin |
| 3 | **U4 notes** | none (or with LL-8) | No: docs only, unchanged, kept for the line anchors `docs/LEADS.md` L-10 to L-15 cite |
| 4 | **W1** | LL-8 and the benching switch landed | Yes: it is the first automatic run in this chain. Ask: failure surfacing (§6.7), advisory-only proof (§6.6 item 4) |
| 5 | **W2** | W1 landed; owner lands `agents/watcher_agent.py` by hand | Yes, with W1 or straight after; the default stays `off`. Turning it on needs the owner's explicit yes at landing (same rule as the benching default, `OWNER_RULING_benching_switch_20261126.txt:6`) |

Each step: a fresh proof on a detached worktree of current main, the §7 checks, a READY note with its own Prior record, the owner's yes. No agent commits.

**Not in these units:** Finding 2(b) including the diagnostics part (§4) → B15 / LL-9; the LL-5 reader format; the Chapter 13 regression trigger; TODO-WHY-1's queue half; the block-0 harnesses under `ch14-learn:data/` (unchanged from the old plan §4: why-report harness superseded by LL-8, what-moves harness stays as evidence).

## 9. Questions

- **Q-A (owner):** TODO-WHY-1 names a trigger *and* a queue (`OWNER_RULINGS_pending_list_20261124.txt:27-28`). W closes the trigger half. Is the queue a later unit (W3), or out of scope until reports are read?
- **Q-B (lead):** a training-health flag comes before any grading of that model. Which graded block should W1 use: the latest walk-forward block of the same run, or the next one when it is graded (flag waits)? This decides whether `no_graded_block` is common.
- **Q-C (lead):** does W2 run the runner right after the health check, or at the end of the WATCHER run so it never delays Step 6? This plan assumes the end of the run.
- **Q-D (lead):** a model whose flag comes from failed training may have no usable checkpoint. Should W1 report `no_checkpoint` as a failure (current plan) or as a separate state?
- **Carried over [UNVERIFIED]:** whether `e2e_vote_npz.py` accepts a walk-forward origin's spec (old plan §4). W1 depends on it; check before W1 is tasked.
