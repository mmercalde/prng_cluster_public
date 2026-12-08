# TODO recount 2026-12-07, part B: `docs/TODO_CONSOLIDATED.md` §3 (a), (b), (c), lines 448-517 at main `f2da380`

Read-only re-check by an API agent (task todoB). No code or other file changed. Every row was read against main
as it is at `f2da380`; the previous full re-check of these groups is
`docs/drafts/item6_v1/RECHECK_SECTION3_ABC_20261204.md` (s98s1/s100r, base before `549b73a`), so the
question here is mainly what landed between `549b73a` (2026-12-04) and `f2da380` (2026-12-07 17:02).

## Prior record

**1. Searches run** (all in this worktree, tree = `f2da380`):

- `sed -n '440,520p' docs/TODO_CONSOLIDATED.md` (the range only; the file was not read whole).
- `git log --oneline --since=2026-11-28`; `git show --stat` of `ccb1d75`, `1af34ab`, `75b4e8c`, `c265d3c`, `d97d26a`,
  `af03612`, `f2da380` (what code landed since the last recheck).
- `git log --oneline 549b73a..f2da380 -- miner/ scripts/env_freeze_gate.py scripts/launch_fleet_manual.sh agents/contexts/
  chapter_13_*.py policy_conditioned_episode.py draw_ingestion_daemon.py daily3_scraper.py web_dashboard.py
  docs/THRESHOLD_GOVERNANCE.md docs/CHAPTER_2* docs/TFM_PROJECT_FACTS_SKILL.md docs/LEADS.md docs/BACKLOG.md README.md`
  → only `04582e3` and `ccb1d75`, both touching `docs/LEADS.md` only (L-4/L-5 status wording, new L-16).
- `git log --oneline 549b73a..f2da380 -- 'docs/TB_RULING_*' docs/PROPOSAL_* docs/BACKLOG.md docs/PROJECT_FILE_CATALOG.md
  'docs/CHAPTER_*' docs/*_AUDIT.md` → `04582e3`, `ccb1d75` (CHAPTER_14 edited in `ccb1d75`, two hunks near :1349, :1699).
- `git diff 549b73a f2da380 -- docs ':!docs/TODO_CONSOLIDATED.md' | grep '^+' | grep -i` for: netconsole, Phase-7 soak,
  Brief I accept, pip freeze, RSS sampler, remote_delete_status, OBSERVABILITY_GAP_1, HARNESS-LEDGER-ORDER,
  launch_fleet_manual, loopback, RC-1, attribution_cycle, draw_ingestion, 24-hour, parameter_vocabulary, bundle_factory,
  propose_transform, Brief II, env_freeze, F1/F2 heartbeat, RXP.
- Code greps (`git grep`/`grep -n`): `selfplay_proposer.py`, `chapter_13_parameter_vocabulary.py` (ls);
  `propose_transform_update` (policy_conditioned_episode.py); `SelfplayCandidate|transforms|promote_lineage`
  (chapter_13_acceptance.py); `unique_rank|hitK_available|evaluation_id|prediction_artifact_fingerprint` (*.py);
  `_record_training_incident` (whole tree); `return []` (agents/contexts/bundle_factory.py); `trial_history|results/`
  (bundle_factory, parameter_advisor); `def chart_` (web_dashboard.py); `SummaryWriter` (*.py); `parameter_application`
  (watcher_policies.json); `run_pipeline|dispatch_selfplay|dispatch_learning_loop` (agents/watcher_agent.py);
  `selfplay_retrain` (agents/watcher_dispatch.py); `C13_SCRIPT|c13_cmd` (agents/watcher_loop.py); `ranked_predictions`
  (*.py); `prng_type` (agent_grammars, watcher_policies.json); checklist rows 3.6/4.x/5.x/8.4-8.7/9.x in
  docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md; fact file currency lines :8-13 and `EXEC-PIN-1|SR-3|_operator_pin_params`;
  `TODO_TFM_FEATURE|REV2_1_ADDENDUM|ATTRIBUTION_DRIVEN_DISCOVERY` (git ls-files); Step 0 chapter (git ls-files docs);
  THRESHOLD_GOVERNANCE.md 1K-10K; `git ls-files agent_manifests`; `ls docs | grep TB_RULING.*(SESSION|DATASET|LIFECYCLE|STREAM)`;
  `ls docs/exchange/{to_beta,from_beta} | grep -i scraper`.
- `git show d1dfa3f` (grading link) filtered for seal/rank/unique/fingerprint, for the S179 row's open question.
- `git show c265d3c -- agents/watcher_loop.py` and `git show 1af34ab -- agents/watcher_agent.py` filtered for
  selfplay/Chapter 13/incident (did Land 1/2 wire selfplay or the incident recorder? No).
- `/bin/grep -rlE "todo_recount|RECHECK_SECTION3_ABC" docs` (earlier rechecks of this range).

**2. Records found that already decide or record these rows:** `docs/drafts/item6_v1/RECHECK_SECTION3_ABC_20261204.md`
(previous recheck of this range); `docs/SESSION_CHANGELOG_20261205_RUN1.md:44-46` (P03 netconsole proof 2026-12-05);
`docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:705-711`, `:1651` (U-19, re-arm per run);
`docs/drafts/item7_v1/RESULT_STEP0_6_RUN1_20261205.md` (run 1 used the PWC path, not the miner);
`c265d3c` (item 7 walk-forward gate landed); `406c889` (LL-13 lineage fields); `d1dfa3f` (grading link, sealed pools);
`docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:320-325` (S179 not implemented);
`TB_RULING_BRIEF_I_PRODUCTION_SHAPE_FAILURE.md` (Brief I not accepted, Brief II blocked); `docs/LEADS.md` L-1..L-3, L-10.

**3. Labels:** every item below is `ALREADY RECORDED` (it is a row of the master list). Two notes are `NEW` evidence
for an existing row: the 2026-12-05 NCPROOF (row :454) and item 7 landing as a precondition of row :488. No item
`CHANGES A RULING`.

**4. Not searched:** the host and the rigs (no SSH, no GPU, by task rule); ser8 archives; the private repository;
project files outside the repository (`claude/…` project docs, `~/dashboard_work`, `~/miner_staging`, `logs/` beyond
paths cited by tracked docs); `origin/selfplay-nn` and other branches; Beta/Gemini exchange beyond the scraper listing.

## Result table

Status vocabulary: OPEN rows that are current are listed as CURRENT. "Anchor drift" means the status is right but a
cited `file:line` has moved; the new line is given.

| Row (line, first words) | Old status | New status | Evidence |
|---|---|---|---|
| :454 Re-arm netconsole on power-on… | OPEN (FLEET) | OPEN (FLEET), add evidence | Re-armed and proven by hand before run 1: P03 NCPROOF on .121/.155/.163, 2026-12-05 18:42 (`docs/SESSION_CHANGELOG_20261205_RUN1.md:44-46`, `run06r1_20261205/logs/run06/p03_ncproof.txt`). Boot persistence still unconfigured (no commit touches it); runbook U-19 makes re-arm a per-run step (`RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:1651`). |
| :455 L-3 cause of the 2026-08-22 freeze | OPEN (FLEET) | CURRENT | `docs/LEADS.md` changed since 12-04 only for L-4/L-5 wording and L-16 (`git diff 549b73a f2da380 -- docs/LEADS.md`). |
| :456 Brief I final acceptance | OPEN (REVIEW) | CURRENT | No acceptance record in the docs diff since `549b73a`; no `miner/` change. |
| :457 B7 `remote_delete_status`… | OPEN (FLEET→REVIEW) | CURRENT | No publishing miner run since; run 1 (12-05) used the PWC path (`RESULT_STEP0_6_RUN1_20261205.md:100`). |
| :458 `OBSERVABILITY_GAP_1` | OPEN (REVIEW) | CURRENT | `git log 549b73a..f2da380 -- miner/` empty. |
| :459 `HARNESS-LEDGER-ORDER-1` | OPEN (REVIEW) | CURRENT | Same; no harness change. |
| :460 Window-anchor Brief II | OPEN (REVIEW) | CURRENT | `ls docs \| grep BRIEF_II` empty; no anchor-domain code in the landed commits. |
| :461 Phase-7 soak | NOT RUN (FLEET) | CURRENT | No soak record in the docs diff; no `miner/` change. |
| :462 No worker-launch mechanism | OPEN (REVIEW) | CURRENT | `scripts/launch_fleet_manual.sh` untouched since `549b73a`. |
| :463 rrig6600c Python 3.10.12 / pip freeze diff | OPEN (FLEET) | CURRENT | `scripts/env_freeze_gate.py` untouched; no `pip freeze` CT diff in the docs diff. |
| :464 F1/F2 heartbeat renewal not certified | OPEN (REVIEW) | CURRENT | No Beta record since. |
| :465 Gate-12 attempt-5 reader-exit cause | OPEN (REVIEW) | CURRENT | No record since. |
| :466 Red S172 suites / RC-1 | OPEN (REVIEW) | CURRENT | No `miner/` or S172 test change since `549b73a`. |
| :467 attempt-6 RXP-1/4 flake | OPEN (REVIEW) | CURRENT | Same. |
| :468 L-2 ingress bounded by count | OPEN (FLEET/REVIEW/OWNER) | CURRENT | No RSS sampler record; LEADS L-2 unchanged. |
| :469 L-1 float32/float64 seam | OPEN (REVIEW) | CURRENT | LEADS L-1 unchanged. |
| :470 WATCHER-MANIFEST-ROUTING-1 / R2 list | OPEN (REVIEW) | CURRENT | Land 1/2 WATCHER edits (`1af34ab`, `d97d26a`, `ccb1d75`) add run-1 fix rows R1-x and the gate; none named as these R2 items (filtered diff of `1af34ab`). Not re-read line by line. |
| :471 Non-terminating multi-stripe loopback | OPEN (REVIEW) | CURRENT | No loopback run recorded; the 80d2bb4 check suggested 12-04 is still unrun. |
| :477 Post-Step-6 autonomy trigger | PARTLY, still OPEN (REVIEW) | CURRENT, anchor drift | `run_pipeline` now `agents/watcher_agent.py:3512` (was :3295), still no selfplay/Ch13 call; CLI dispatch `:4748-4756` (was :4513-4521); `agents/watcher_dispatch.py:545-583` (was :564-574); Chapter 13 child in the loop `agents/watcher_loop.py:896-909`, `:1150` (was :899-901). `c265d3c` adds the walk-forward gate to the loop, no selfplay dispatch. Lane 3 still unlanded (`selfplay_proposer.py` absent). |
| :478 Part B B3 parameter vocabulary | OPEN (REVIEW) | CURRENT | `chapter_13_parameter_vocabulary.py` absent. |
| :479 Part B B12 + preconditions | OPEN (REVIEW) | CURRENT | `watcher_policies.json:63` still `"parameter_application": true`; no chokepoint landed. |
| :480 Bundle Factory Track 2 | OPEN (NONE) | CURRENT | `agents/contexts/bundle_factory.py:466, :481, :496` still `return []`. |
| :481 Feed `results/` trial history | OPEN (NONE) | CURRENT | grep `trial_history\|results/` in bundle_factory/parameter_advisor: no hit. |
| :482 Phase 9B.3 proposal heuristics | OPEN (REVIEW) | CURRENT | `policy_conditioned_episode.py:373-382` still a placeholder returning the input. |
| :483 Selfplay promotion seam | OPEN (REVIEW) | **PARTLY** (the "lacks `transforms`" half is done) | `SelfplayCandidate` (`chapter_13_acceptance.py:242`) has `transforms` at `:258` (+ parent_policy_id, fingerprint, fitness_delta), landed `406c889`; `promote_lineage` default `drop` (`:82-83`); comment `:80-81` "Lineage is record-only: no counted path reads it". Left: ACCEPT changes no Step-1 parameter. The row's own note "still has no `transforms` (chapter_13_acceptance.py:224)" is wrong and should be removed. |
| :484 No opportunity trigger | OPEN (REVIEW) | CURRENT | `chapter_13_*.py` untouched since `549b73a`. |
| :485 vmap batching for selfplay | OPEN (REVIEW) | CURRENT | No change. |
| :486 Attribution activation P0-C | PARTLY, still OPEN (NONE) | CURRENT | No run with the landed `scripts/diagnostics/attribution_cycle.py` in the docs diff since 12-04; `chapter_13_orchestrator.py` unchanged since `62b3ad7`. |
| :487 P1 attribution→discovery | OPEN (REVIEW) | CURRENT | Waits on P0. |
| :488 Chapter 14 diagnostic-guided learning (RESEARCH) | OPEN (REVIEW) | CURRENT, add evidence | One named precondition is now met: item 7 walk-forward gate landed in `c265d3c` (`agents/walk_forward_gate*.py`, `configs/walk_forward_gate.json`). Item 6 lane 3, R-22, D-23/G11, G7-G9 still not landed; no work authorised. |
| :489 Ch14 Phase 8 remainder | OPEN (FLEET) | CURRENT, anchor drift | 8.4 🔧, 8.5-8.7 ⬜ now `CHAPTER_14_TRAINING_DIAGNOSTICS.md:3562-3565` (was :3560-3563); audit note `:3483` (was :3481-3482). |
| :490 Ch14 Phase 9 | OPEN (FLEET) | CURRENT, anchor drift | 9.1-9.6 ⬜ at `:3567-3572` (was :3565-3570). |
| :491 Ch14 Phase 4 dashboard charts | OPEN (NONE) | CURRENT, anchor drift | ⬜ at `:3525-3532` (checklist) / `:3381-3388` (task list); row cites :3034-3041 (stale). `def chart_` count in web_dashboard.py = 0. |
| :492 Ch14 Phase 5 TensorBoard | OPEN (NONE) | CURRENT, anchor drift | ⬜ at `:3534-3539` / `:3396-3401`; row cites :3043-3048. No `SummaryWriter` in any tracked .py. |
| :493 Ch14 task 3.6 catboost | OPEN (FLEET) | CURRENT, anchor drift | ⬜ at `:3522` (was :3520). |
| :494 `_record_training_incident()` never called | OPEN (NONE) | CURRENT, anchor drift | Defined `agents/watcher_agent.py:1843` (was :1753); no caller in the tree except the old `apply_watcher_health_check_patch.py` patch script. Land 1 (`1af34ab`) adds `_health_why`/`_retry_change_summary`, not a call to it. |
| :495 Activate `draw_ingestion_daemon.py` | OPEN (OWNER) | CURRENT | Untouched. |
| :496 Scraper / 6-P2 | OPEN (REVIEW) | CURRENT | Exchange holds only X-6P2-SCRAPER R1 request and review; no R2. |
| :497 24-hour Ch13 soak | OPEN (FLEET) | CURRENT | No record. |
| :498 WATCHER PRNG autonomy policy | OPEN (REVIEW) | CURRENT | Only `agent_grammars/sieve_analysis.gbnf:4` mentions `prng_type`. |
| :499 S179 KPI governance | OPEN (REVIEW) | CURRENT; the row's open question partly answered | The four S179 names still have no hit in any .py. `d1dfa3f` built a sealed-pool ledger (`predictions/sealed_pools.jsonl`, `POOL_SOURCES = ("legacy","sealed")`, ranked pool items, predeclared primary arm) in `chapter_13_diagnostics.py`; whether that meets S179 §2.5 (ranked unique artifact) or §6 (evaluation identity) needs a read of `TB_RULING_S179_IMPLEMENTATION_AUTH.md` §2.5/§6 against it, which this pass did not do. |
| :505 Skill revision owed | PARTLY, still OPEN (NONE/OWNER) | CURRENT | Fact file currency v27.3 (`f090c69`), last commit to the file; `EXEC-PIN-1\|SR-3\|_operator_pin_params` count 0. Row text "v27.1" in the anchor is history, the bracket already says so. |
| :506 Three named documents absent | OPEN (NONE) | CURRENT | `git ls-files` for the three names: none. |
| :507 Step 0 (TRSE) has no chapter | OPEN (NONE) | CURRENT | No CHAPTER file for TRSE/Step 0; `PROJECT_FILE_CATALOG.md:911`, `:1046`. |
| :508 Three binaries in docs/ unread | OPEN (NONE) | CURRENT | No record of a read in the docs diff. Not re-verified by opening the binaries. |
| :509 Chapter doc sync | PARTLY, still OPEN (NONE) | CURRENT | README/Ch12/Ch13/operating guide untouched since `d606eb7`/`dd43c8b`; Ch14 edited in `ccb1d75` (two small hunks), not a sync. |
| :510 THRESHOLD_GOVERNANCE 1K-10K | OPEN (NONE) | CURRENT | `docs/THRESHOLD_GOVERNANCE.md:69`, `:111`; `CHAPTER_1_WINDOW_OPTIMIZER.md:594` unchanged. |
| :511 Ch2 VIR-6 residual | OPEN (NONE) | CURRENT | CHAPTER_2 untouched since `549b73a`. |
| :512 Ch2 F-7 | OPEN (REVIEW) | CURRENT | Same. |
| :513 No TB_RULING for 2026-07-30/31 session-stream rulings | OPEN (OWNER) | CURRENT | `ls docs \| grep -iE` returns only `TB_RULING_REQUEST_BLOCKER6_DATASET_SHA_S172_PHASE4.md`. |
| :514 Gate-12 brief corpus outside repo | OPEN (OWNER) | CURRENT | No change found (host not checked). |
| :515 ser8 archive never inventoried | OPEN (OWNER) | CURRENT | Not searched (ser8 out of scope); no repo record of an inventory. |
| :516 `agent_manifests/definitions.json` untracked | OPEN (OWNER) | CURRENT | `git ls-files agent_manifests` = 7 files, none is definitions.json. |

## Counts for the range (53 rows: (a) 18, (b) 23, (c) 12)

| | Before (`f2da380`) | After (this pass) |
|---|---|---|
| OPEN, waits on FLEET | 10 (:454 :455 :457 :461 :463 :468 :489 :490 :493 :497) | 10 |
| OPEN, waits on OWNER | 5 (:495 :513 :514 :515 :516) | 5 |
| OPEN, waits on REVIEW | 25 | 25 (includes :483, now PARTLY) |
| OPEN, waits on NONE | 13 (:480 :481 :486 :491 :492 :494 :505 :506 :507 :508 :509 :510 :511) | 13 |
| of which PARTLY | 4 (:477 :486 :505 :509) | 5 (+ :483) |
| DONE / LANDED | 0 | 0 |
| SUPERSEDED | 0 | 0 |
| UNKNOWN | 0 | 0 (the :499 partial-overlap question is flagged, not a status) |

Mixed waits-on rows are counted by their first word: :457 FLEET (then REVIEW), :468 FLEET (sampler), :505 NONE (draft),
:456 REVIEW (after Run 4).

**Net:** nothing in §3 (a)-(c) closed between `549b73a` and `f2da380`. The landed work since 12-04 (Land 1-4: run-1
fixes, WATCHER, item 7 gate, B39, B43, Step 6 items) does not reach these rows. Changes proposed: one status
(:483 → PARTLY), two evidence notes (:454, :488), one partial answer (:499), and anchor drift on :477, :489-:494.
