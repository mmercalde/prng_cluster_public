# VERIFY · Beta X-ITEM7-PLAN R2 against the code and plan v3 · 2026-12-01 (task s36d)

## Prior record

**Searches run** (worktree `/mnt/scratch/tfm_worktrees/sub/20261201-192621-s36d_verifyR2`, HEAD `75dc413`).
Scope SC = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| # | Command (`/bin/grep -rliE <pat> SC`) | Hits besides Beta R2 itself |
|---|---|---|
| S1 | `X-ITEM7-PLAN_R2\|ITEM7-PLAN R2` | `TODO_CONSOLIDATED.md:59` (item 7 row), `to_beta/X-ITEM7-PLAN_R2_ALPHA_REVIEW_REQUEST_plan.md` |
| S2 | `all_triggers` | `TB_RULING_S177_KPI_GOVERNANCE.md:158` (Blocker 2), `PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md` |
| S3 | `INSERT OR IGNORE` | `PROJECT_FILE_CATALOG.md:209` (Phase 5 D0, another table) |
| S4 | `composite.null\|optional stopping` | `X-ITEM7-PLAN_R1_BETA_REVIEW.md` only |
| S5 | `two.session\|evening frontier\|midday deferred` | `TODO_CONSOLIDATED.md:297` (2019-01-25 hole), `X-6P2-SCRAPER_R1_BETA_REVIEW.md:26,48,52`, `X-ITEM6_R1_BETA_REVIEW.md` |
| S6 | `CONTINUE for\|verdict subtype` | one unrelated hit (`PROPOSAL_ML_Architecture_Remediation_v2_0.md`) |
| S7 | `horizon_source\|search.bounds` | window-anchor and Run 4 rulings, other subject |
| S8 | `PASS_STALE\|closes the slice\|one PASS closes` | `TODO_CONSOLIDATED.md`, the R2 request |
| S9 | Owner files read: `OWNER_RULING_item7_v3_d1_pass_closes_slice`, `_v3_d2_retrain_cadence`, `_q4_alpha`, `_q3_primary_k`, `_step23_faults_first` (all `_20261201.txt`, main tree `logs/e2e_session/`, read-only) | quoted below where used |

**Documents that already decide or record the subject.** Plan v3 (sha256 `b4b8296a…8dcc`, the same bytes Beta reviewed). Owner d1 (one PASS closes the slice) and d2 (one tested cadence; "chagable later"). `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:6` (owner-accepted 2026-11-14), `:269` (trial table = telemetry). `docs/DAILY3_CONSUMER_CONTRACT_v1.md:443-449` (evening before midday in stored order; tail append). `TB_RULING_S177_KPI_GOVERNANCE.md:158` (evaluator returns one primary trigger; others only in `all_triggers`). `X-6P2-SCRAPER_R1_BETA_REVIEW.md:52` (stored order 11,10,13,12). `docs/LEADS.md:683` and `docs/drafts/PLAN_STEP2_REPAIR_20261122.md:18` (all rows `skip_mode` 1).

**Labels.**

| Item | Label |
|---|---|
| Q1 four-valued verdict and grader stdout outside the seal | NEW. Fix touches the release rule, which LN-6 says is still proposed, not ruled (owner) |
| Q2 adaptive-overlap composite null; sign-flip asymmetry | NEW. R1 Q1.2 open status ALREADY RECORDED (plan v3 §V Q1.2) |
| Q3 trial table incomplete; search record is the authority | ALREADY RECORDED (`PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:269`). Its effect on plan v3 §B.2c and G13c: NEW |
| Q5 primary-trigger selection | ALREADY RECORDED (`TB_RULING_S177_KPI_GOVERNANCE.md:158`). Its effect on the d2 cadence entitlement: NEW. Does not change d2 |
| Q6 STOP behind the lock; two-file commit | NEW |
| Q8 stored order evening-first; REV6 whole-date deferral | ALREADY RECORDED (DAILY3 contract `:443-446`; REV6 `:262-268`; X-6P2-SCRAPER R1 `:52`). K3 state and delay origin: ALREADY RECORDED (plan v3 N7). Conflict with Lane 3's one-target handshake: NEW |
| Q9 OQ-2, OQ-4 | ALREADY RECORDED as open owner questions (plan v3 LN-9, §F). D-step dependencies, STOP-epoch classification: NEW |
| Q10 `skip_mode` all 1 | ALREADY RECORDED, status (LEADS `:683`). Pin/history binding for a standing loop: NEW |
| Finding 1 | ALREADY RECORDED (both documents exist; omission from plan §P2 is an edit) |
| Finding 2, Finding 3 | NEW |
| CHANGES A RULING | none of the fixes proposed here. Q1's "publish CONTINUE" would amend the proposed (unruled) release rule: owner |

**Not searched.** The host outside the read-only files named; ser8 archives; private remotes; project files outside the repository; production run state and ledgers; rigs. Live diagnostics (how often the drift trigger fires) were not read.

**Rules kept.** Read-only except this file and scratch scripts in `/mnt/scratch/tfm_scratch/s36d_*`. CPU only. No commit, push, pipeline, GPU, rig, ssh or relay. No draw value printed (one NPZ `skip_mode` array and the main-tree `daily3.json` date/session keys were read). Three read-only fork agents did Q3/Q10/F1, Q5/Q6/Q9 and Q8 in parallel; their file:line reads were made in this session and two were spot-checked by the lead (`chapter_13_triggers.py:407-436`, `scripts/stage_release.py:383-398`, `prediction_generator.py:1535-1545`). No suite was touched, so none was run.

**Yardstick.** Everything here is about plumbing of the instrument. Nothing says anything about TFM's hit rate on unseen draws, which is **UNAVAILABLE**.

## Summary table

| Point | Verdict | Fix type | Real-use likelihood |
|---|---|---|---|
| Q1 reuse transcript | CONFIRMED | Setting (`verdict_release: continue_only`, default) + build-brief line (grader stdout and logs into the sealed dir) | stdout/log leak: every try unless routed; subtype leak: low |
| Q2 dependence | CONFIRMED (synthetic reproduced 1.90-1.92 % vs Beta 1.93 %) | Setting already registered (`pass_test`); add a third value and G19b fixtures | Depends on how far arm overlap moves with earlier outcomes; size UNAVAILABLE |
| Q3 horizon | CONFIRMED | Setting (`horizon_source: search_bounds`, default; refuse unknown) + G13c fixture rewrite | High (any `n_parallel>1` search; generations chain) |
| Q5 retrain | CONFIRMED (Q5d partly) | Setting (`entitlement_due_rule: counter`, default) | High (~59 % of due boundaries at chance, synthetic) |
| Q6 apply path | CONFIRMED | Structural, small (separate instance and journal locks; one generation reference for readers) | Medium (STOP during a staging run) |
| Q8 live route | CONFIRMED | Q8a/f: settings and gate list already in v3. Q8b-e: **structural** (two-session seal/grade/release policy for Lane 3) | Q8b-e certain, every live day |
| Q9 switch-on/intake | CONFIRMED | Plan edit (D-step Needs) + gate/journal line (STOP epochs) | Medium |
| Q10 Step 2 config | CONFIRMED | Setting (`expect_npz` required, search-space mismatch refuse, default) + wording (per-cycle history binding) | Certain (every cycle appends) |
| Finding 1 | CONFIRMED | Prior-record edit | n/a |
| Finding 2 | CONFIRMED | Recompute figures; no design change | n/a (affects the option comparison only) |
| Finding 3 | CONFIRMED | Setting (`slice_close_on: verdict`, default) + one gate mutant | Low-medium (PASS then PASS_STALE/FAILED) |

On the owner's 18:30 instruction ("these are all adjustable parameters- remember we should get the code funtioning THEN find out what is broken"): seven of the eleven points can be met by a registered setting with a default, a gate fixture, or a plan-text edit. Two need structural edits. **Q6** is small and sits in Lane 1. **Q8b-e** is larger and sits in Lane 3, which is built after Lane 1 and switch-on step D6. Neither blocks the owner's current order ("lets fix the two known step 2-3 faults- first", `OWNER_RULING_step23_faults_first_20261201.txt`).

## Details

### Q1 · Reuse (OBJECTION LIVE)

Claim: "The authoritative record has `FAIL`, `INSUFFICIENT`, `ERROR` and `PASS` … The ordinary grader emits headlines on stdout and includes the actual outcome in `per_draw.jsonl`."

- Plan v3 B.7 item 6 lists the verdict as `PASS | FAIL | INSUFFICIENT | ERROR`. The release rule says "Verdicts are shown at once" (`PLAN:414`). Q1.A builds the 10-node bound on "every earlier verdict is a fail, so the chooser has learned only 'not yet'" (`PLAN:390-392`). Three non-PASS kinds give more than one pre-PASS transcript.
- `scripts/diagnostics/e2e_grader.py:1035-1039`: `_row_out` writes `"outcome"` and `"hit"` per draw into `per_draw.jsonl` (`:1100-1102`). `:1351-1352`: every headline is printed to stdout. Plan v3 seals "views, per-draw rows and p-values" (`PLAN:413-415`) but does not name child stdout or logs (grep `stdout` in plan: 0 hits).
- **CONFIRMED.** The gap is in the release scope, not the bound's arithmetic.
- **Fix.** A registered `verdict_release: continue_only | full` with default `continue_only` (non-PASS published as `CONTINUE`), and a build-brief rule that each grader child's stdout/stderr goes under the sealed try folder. G19c gets a mutant that branches on subtype or stdout. The bound then holds as Beta states it. The default changes what the owner was told about views (LN-6), so it goes to him with the release rule.
- **Likelihood.** The stdout leak happens on every try unless routed. A subtype leak needs a chooser that reacts to INSUFFICIENT/ERROR; INSUFFICIENT is set by `n_common`, mostly by geometry, so this is low.

### Q2 · Dependence (OBJECTION LIVE)

Claim: synthetic composite null, 5,026 draws, eight origins, disjoint distinct-100 pools at hit probability 0.20 each; once the running paired tail is ≤ 0.005 at an origin boundary, later origins use identical pools hitting with probability 0.20; "falsely passed 19,311 / 1,000,000 (1.9311 %, 95 % interval 1.9042-1.9583 %)".

- Rerun: `/mnt/scratch/tfm_scratch/s36d_main/q2_composite.py` (CPU; blocks 6×628 + 2×629; chance leg exact binomial at 0.1, crit 559; paired `binom.sf(dc-1, nd, 0.5)` as `e2e_grader.py:873-874`).
  - seed 24601, 1 M: 1.9088 % [1.882, 1.936]; reversed block order: 1.9082 %; seed 99, 2 M: **1.9236 % [1.905, 1.943]**, which overlaps Beta's interval. Seed 13: 1.901 %.
  - Control with no switching: 0.480 % (under 0.5 %). Reading Beta's "with probability 0.20" as a coin flip on switching gives 0.87 %. The reproduced number uses the deterministic switch.
- Sign-flip example: `(60/61)^8 = 0.87614` recomputed. Plan v3 already states the chance-leg sign flip "assumes a symmetric block residual under the null, stated and calibrated" (`PLAN:461`).
- **CONFIRMED.** Under P0 the per-draw paired test becomes anti-conservative (about 4× the node α) when earlier outcomes change later overlap. Plan v3 G19b's scenario list (`PLAN:446-452`) has no such adaptive case.
- **Fix.** `pass_test` is already a registered setting with default `per_draw_exact` (`PLAN:376`). Add a value `test_supermartingale` (Beta's candidate), add Beta's composite fixture and a cross-origin correlation case to G19b, and fix replicate budget and interpretation in advance. No structural change.
- **Likelihood.** It needs an arm whose pool overlap with the incumbent moves with the running result. In the walk-forward, origins 1..7 legitimately retrain on A labels (Q3c), so overlap can move. How much it moves for the real arms is **UNAVAILABLE**. G19b on the real arm path measures it.

### Q3 · Slices and horizon (OBJECTION LIVE)

- **Q3a.** "The legacy trial table uses `INSERT OR IGNORE`, and write failures can leave incomplete telemetry." `database_system.py:123-149` (`UNIQUE(run_id, trial_number)`), `:493` `INSERT OR IGNORE`, `:506-508` exception logs a warning only. `window_optimizer_bayesian.py:313-315` skips the write when `n_parallel>1`; `:338-339` "write failed (non-fatal)". `utils/run_finalizer.py:1662-1667` carries `parent_generation_id`. **CONFIRMED.** Plan v3 §B.2c item 1 takes the horizon from that table.
- **Q3b.** Screen guard (`utils/step1_screen.py:71,221-224,256-262`) and the causal frequency control (`e2e_walk_forward.py:1243`, `e2e_grader.py:801-803`). **CONFIRMED.** Nothing to fix.
- **Q3c.** "Legitimate A labels can change later origins' output." `e2e_walk_forward.py:13-16,49`: origin `i` trains on `[0, T_i)` and seals on `[0, b_i)`, both inside A for `i ≥ 1`. G13c as written requires earlier origins byte-identical under a mutation at slice start. **CONFIRMED.** Note a notation clash: the plan's `T_i` is the origin start, the driver's `T_i` is the label-window start. The cut is per origin: perturb `[b_i, end)`.
- **Q3d.** The search record is owner-accepted (`PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:6`) and calls the trial table "telemetry with no authority" (`:269`). In `database_system.py`, `search_id` appears only in `exhaustive_progress` (`:96`), so the record looks unbuilt (UNVERIFIED beyond that file). **CONFIRMED.**
- **Fix.** A registered `horizon_source: search_record | search_bounds | trial_table` with default `search_bounds` (the declared window and offset bounds of the search), maximum over the parent chain, refuse when unknown. The trial table becomes a cross-check. Rewrite G13c per origin and add Beta's incomplete-ledger and later-parent fixtures. No structural change.
- **Likelihood.** High.

### Q5 · Retrain (OBJECTION LIVE)

- **Q5a.** Threshold 10 first eligible on the 11th counted cycle. `chapter_13_triggers.py:349-351` (`>=`), `watcher_policies.json:19` (10), `chapter_13_orchestrator.py:448-452` (evaluate, then increment). **CONFIRMED.**
- **Q5b.** Gap `max(3, L) + 1` after a reset. `agents/watcher_loop.py:1849-1857` (reset to 0), `chapter_13_triggers.py:441-454`, `watcher_policies.json:45` (`cooldown_runs: 3`). **CONFIRMED by reading.** The 4-6 figures are synthetic (S7); there is no live measurement.
- **Q5c.** One primary trigger; the rest only in `metrics.all_triggers`. `chapter_13_triggers.py:407-436`: priority REGIME_SHIFT > HIT_RATE_COLLAPSE > CONSECUTIVE_MISSES > CONFIDENCE_DRIFT > N_DRAWS; `best = triggered[0]`. Plan LN-8 records the non-N_DRAWS requests as `NOT_ENTITLED`. A fork synthetic (misses rule only, hit rate 0.10) found the primary is CONSECUTIVE_MISSES at 59 % of due boundaries; the rebuild is **delayed** (mean 5.9 draws, p95 24, max ~115), not lost, because the counter keeps rising. If drift fires on every cycle, N_DRAWS would never be primary (drift frequency UNVERIFIED). **CONFIRMED with that correction.**
- **Q5d.** `record_cooldown(ws, cycle_id)` ignores `cycle_id` and resets unconditionally (`watcher_loop.py:1849-1857`); late recovery call at `:1337-1347`. A newer grade between commit and reset needs another Chapter 13 writer (open K2). **Partly CONFIRMED.** Likelihood low.
- **Fix.** A registered `entitlement_due_rule: counter | all_triggers` with default `counter`: the due rule reads `runs_since_retrain` (or `N_DRAWS in all_triggers`), never the primary type. It fits inside d2. Bind the reset to `(d, cycle_id)` in the build brief (G33 idempotency) with one G28 mutant.
- **Likelihood.** High for Q5c.

### Q6 · Apply path (OBJECTION LIVE)

- **Q6a.** Child intent before `Popen`, N1 rows after. `agents/watcher_agent.py:3116-3141`; `agents/watcher_applied_record.py:633-648`. **CONFIRMED.** Plan B.10 already moves N1 intent before dispatch. Beta adds a G23 check of actual dispatch evidence.
- **Q6b.** STOP can wait behind the commit. B.10 says the service, CLI `--stop` and loop hook all take `gate_state/.lock` (`PLAN:327-328`); §D row 10 checks "lock held; idle" (`PLAN:653`); v2 B.12 (kept) has one exclusive instance lock. **CONFIRMED** as unspecified: either the same lock (STOP blocks for the service's life) or two locks the plan never separates.
- **Q6c.** `COMMITTED` then two `os.replace` calls (`PLAN:335`), no reader rule. The loop reads the checkpoint separately (`watcher_loop.py:1437`). Inside the loop's own claim (`:410-442`) the loop cannot see a mixed pair, but `--status`, G34's digest check and the rollback reader can. **CONFIRMED.**
- **Fix.** **Structural, small** (B.10/B.12 text): separate instance lock and short journal critical sections; `--stop` writes a durable STOP file without the journal lock; STOP rechecked under the journal lock before `COMMITTED`; readers take one generation reference (the `COMMITTED` line or one pointer naming both blobs). A timeout setting cannot fix the order.
- **Likelihood.** Medium (Q6b: a STOP during a Steps 3→5 staging run of minutes to hours). Low for the loop, medium for status/G34 readers (Q6c).

### Q8 · Live route (OBJECTION LIVE)

- **Same-date order.** `pool_contract.py:92` physical order midday then evening; `DAILY3_CONSUMER_CONTRACT_v1.md:443-445` stored order evening then midday; main-tree `daily3.json` (keys only) has 18,068 rows with the first same-date pair at rows 1038/1039. Plan B.2c item 4 is right.
- **Q8a.** K3 accepts any matching state. `scripts/stage_release.py:383-397`: filters on date, session, version, dataset sha and arm; `state` is copied, never tested. Delay from `cand.published_utc` (`:400-406`). **CONFIRMED.** K3 does require a grade line for every new key (`:384-396`, `NotReady`), so a full-day candidate waits; it cannot skip the evening grade. Already in v3 as N7 and H12(b)(c). **Setting**: accepted states default `GRADED`, delay origin default draw time.
- **Q8b.** REV6 §4.4 `:262-264` drops a midday-ended date as DEFERRED; `:267-268` an evening on the inherited partial date is `NON_APPEND_INSERTION_REQUIRED`. **CONFIRMED.**
- **Q8c.** Stuck loop. K3 `--stage` refuses while a candidate is unreleased (`stage_release.py:286-290`); a whole-date candidate needs grades for both keys (`:384-396`); the evening has no sealed pool → `NotReady` indefinitely; the loop stops on `version_gap` (`watcher_loop.py:1411-1416`). **CONFIRMED by reading** (no live run).
- **Q8d.** `prediction_generator.py:1535-1545`: the seal target must be `next_draw_key(latest_draw_key(history))`, else `STEP 6 SEAL REFUSED`. With history ending at D evening, D+1 evening cannot be sealed. **CONFIRMED.**
- **Q8e.** `pool_contract.py:776-790` `_target_follows` returns `ERROR_TARGET_MISMATCH` unless `pos == len(prod_keys)` (live mode, `:1059-1063`). A fork synthetic (`_RowIndex`, two-row history ending 03-01 evening): 03-02 midday accepted; 03-02 evening refused; accepted once midday is in history. **CONFIRMED.**
- **Q8f.** `outcome_known_intake` fsyncs the intent before `read_keys()` (`pool_contract.py:655-669`), source restricted (`:593`); public `append_outcome_known` takes caller `known_utc` and free `source`/`run_id` (`:510-530`), already H18. **CONFIRMED.** The fix is extra H18 mutants. "Validated on the same immutable bytes" and "only the bound grader opens truth" concern unbuilt Lane 3 code: **UNVERIFIED**.
- **Fix.** Q8a and Q8f are settings and gate list. **Q8b-e need a structural change to Lane 3**: a governed per-date seal/target policy (for example seal the evening two-ahead with a declared horizon, with a matching grader rule `pos == len+1`), grading in physical order with truth confined to the grader, and a release that checks every new key. Once built, it can sit behind a flag (`live_publication_unit: draw | date`). A default value alone does not meet it. A midday-only released version would change the dataset contract (owner).
- **Likelihood.** Certain, every live day, starting from the 2026-02-26 midday-only frontier.

### Q9 · Switch-on and intake (NEEDS EVIDENCE)

- **Q9a.** "D5-D9 currently have no listed dependency on D4." Needs column (`PLAN:646-654`): D5 "Lane 2 proof", D6 "Lane 3; owner items", D7 "1", D8 "5, 7", D9 "6, 8", D11 "6, 10". No row after D4 lists 3 or 4. **CONFIRMED.** Fix: add "3, 4" to D8 and D11 (plan edit).
- **Q9b.** Request record carries creation time and evaluation. `chapter_13_triggers.py:524-547` writes `created_at`, `evaluation`, `diagnostics_file`, `audit_context`; `audit_context` is only `loop_cycle_id` (`chapter_13_orchestrator.py:177`). **CONFIRMED.** No grade identity, lineage or epoch is bound.
- **Q9c.** A request made during STOP but read after STOP clears. B.8 (`PLAN:292-299`) classifies at discovery; G35 (`PLAN:564`) has no late-discovery case. **CONFIRMED.** Fix: STOP set/clear epochs in the journal; classify by `created_at` and cycle; G35 late-discovery mutant. A small text change, no setting.
- OQ-2 and OQ-4 remain owner questions (`PLAN:717-719`).
- **Likelihood.** Medium (requests arrive on most counted cycles once the counter passes 10).

### Q10 · Step 2 config (NEEDS EVIDENCE)

- **Q10a.** `utils/step2_config.py:345-347` histories "recorded, not checked"; `:348-355` NPZ checked only with `expect_npz`; `:357-361` search-space mismatch "report only". **CONFIRMED.** Fix: settings already in §B.9 item 2: `expect_npz` required and mismatch = refuse, by default.
- **Q10b.** `agents/watcher_loop.py:1431-1432` (`freeze_run_dataset` per cycle), `:1451` `derive_histories`, `:1505-1507` per-cycle paths to children. B.9 item 2's "history identities equal the live pinned histories" has no fixed referent. **CONFIRMED.** Fix: wording. Drop history equality from the pin check (Step 2 does not read histories, `scorer_trial_worker.py:169,661`) and bind Steps 3 and 5 per cycle to the histories they consumed, recorded in seal and journal; add an append-between-qualification-and-apply fixture.
- **Q10c.** `scorer_trial_worker.py:481-485` enrichment `log(p_sub/p_global)` = 0 when every row is 1; guards `:467-472` and coverage/size `:489-503` still separate trials. **CONFIRMED.** Status, ALREADY RECORDED; owner O2 kept the objective.
- **Q10d.** Rerun read-only: sha256 `3f6a884d6536cbbdd6b23b1e8f8c7b85946d001ca1b1de49e0c2fd9dac0882d0`; `skip_mode` shape (12156,), all 1. **CONFIRMED.**
- **Likelihood.** Q10b certain (every cycle appends).

### Finding 1 · Two governing records missing from P2

`grep "SEARCH_RECORD\|DAILY3_CONSUMER"` over plan v3 and v2: no hits. Both documents exist (`PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:6,269`; `DAILY3_CONSUMER_CONTRACT_v1.md:443-449`). **CONFIRMED.** Fix: add the two rows to §P2.

### Finding 2 · Power table prices a different test

`docs/drafts/item7_v1/appendix_v3/stats_item7_v3.py:156-160`: `m = n // L`; `5026 − 8·600 = 5026 − 16·300 = 226` draws dropped; `d = x[...,0] − x[...,1]` tests the paired leg only. Plan Q1.D compares "power 0.25 with 8 blocks … 0.50 with 16 blocks" with "0.66 for the per-draw test" (`PLAN:460-462`), and 0.66 is the AND power (S3). **CONFIRMED.** Fix: relabel as paired-only and recompute the AND on the full 5,026-draw geometry. No design change.

### Finding 3 · Declaration and PASS need separate closure gates

Plan option 1: "The first `PASS` is applied and A closes" (`PLAN:408`). G15 covers budget and crash only (`PLAN:544`). No gate starts another A try after a PASS whose application is deferred, `PASS_STALE`, `FAILED` or interrupted by a restart. B.2b says B "is admitted to nothing until the owner opens it" but has no concurrent-intake mutant. Owner d1: "The first PASS on slice A closes A". **CONFIRMED.** Fix: registered `slice_close_on: verdict` (default; the d1 reading), with the slice state written in the same journal line as the PASS verdict, plus a G15 mutant for each case and a concurrent-intake case. **Likelihood:** low to medium. It happens whenever a PASS is followed by `PASS_STALE` or `FAILED`.

## Scratch used

`/mnt/scratch/tfm_scratch/s36d_main/q2_composite.py`, `q2_composite_rev.py` (lead); `/mnt/scratch/tfm_scratch/s36d_fork_a/q5c.py`; `/mnt/scratch/tfm_scratch/s36d_fork_b/` (Q8e synthetic). Nothing under `docs/exchange/from_beta/` was edited.
