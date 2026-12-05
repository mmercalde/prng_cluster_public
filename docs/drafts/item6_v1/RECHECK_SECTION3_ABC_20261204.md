# Recheck of TODO section 3 (a), (b), (c) at main `56c5ee7` (task s98s1, 2026-12-04)

Read-only. Made in `/mnt/scratch/tfm_worktrees/s98s1` (`/home/michael/tfm_worktrees/s98s1` resolves there), a clone of
main at `56c5ee7a68656bad34c91d50a250dc6d29abbbf7` (`git rev-parse HEAD`). No code was changed, no test was run, no
commit, push, relay, GPU or pipeline. `docs/TODO_CONSOLIDATED.md` was not edited; proposed row text is in §3 and §4.

## Prior record

**1. Searches run** (all in this clone unless a path says otherwise).

- `sed -n 292,374p docs/TODO_CONSOLIDATED.md` (the rows checked); `awk 'NR>=34 && NR<=213'` of the same file (sections 0
  and 0b, used for the coverage column).
- The earlier recheck of the same rows at `62b3ad7`: `docs/drafts/item7_v1/TODO_BRING_CURRENT_REPORT_20261201.md:85-140`.
- What moved since then: `git log --oneline 62b3ad7..56c5ee7` (27 commits) and
  `git diff --stat 62b3ad7..56c5ee7 -- . ':!docs' ':!tests'` (38 files; **no file under `miner/`**, so every RANGE-MINER
  code anchor in group (a) is unchanged since the last recheck).
- The five audit reports in `docs/drafts/item6_v1/` (`AUDIT_UNLANDED_BRANCHES`, `AUDIT_UNLANDED_WORKTREES`,
  `AUDIT_PASS2_FILES`, `AUDIT_PASS2_GIT_OBJECTS`, `BRANCH_FILE_LINEAGE`, all `_20261204`): `grep -c -i` for 44 keywords,
  one or more per row (netconsole, env_freeze, RSS, OBSERVABILITY, soak, heartbeat, vocabulary, bundle_factory,
  TensorBoard, dashboard, scraper, REV6, ingestion, skill, Step 0 chapter, THRESHOLD, VIR-6, F-7, session-stream,
  gate12, ser8, definitions.json, P0-C, opportunity, prng_type, parameter_application, loopback, RC-1, RXP, 3.10.,
  L-1, L-2, L-3, launch_fleet, Brief I, B7, ROUTING-1, k-folds, vmap, Phase 9, propose_transform, trial_history,
  Phase 8); each hit was then read (`grep -n`).
- Branches: for each of the 17 non-main refs (`git for-each-ref refs/heads refs/remotes refs/preserve`),
  `git diff --name-only main...<ref>` filtered for the files behind these rows (policy_conditioned, selfplay_proposer,
  chapter_13_*, bundle_factory, parameter_advisor, watcher_agent, watcher_policies, web_dashboard, range_miner,
  launch_fleet, env_freeze, netconsole, THRESHOLD_GOV, CHAPTER_, TFM_PROJECT_FACTS, daily3_scraper, draw_ingestion,
  definitions.json, LEADS). Hits opened: `origin/ch14-diag` `parameter_advisor.py` (CD-11, already on main),
  `origin/pwc-offset` `miner/range_miner_coordinator.py` (skip-delivery switch, not a section 3 row),
  `origin/selfplay-nn` `chapter_13_acceptance.py`, `selfplay_proposer.py` (rows :333, :334).
- `git grep` across all refs for `chapter_13_parameter_vocabulary`, `SummaryWriter`, `def chart_`, `opportunity`,
  `self._record_training_incident(`, `OBSERVABILITY_GAP`; `git grep` in `origin/ch14-diag` and `origin/ch14-learn` for
  `_record_training_incident` in `*.md`.
- Files outside git: `find` (depth 6-7) under `/mnt/scratch/tfm_worktrees`, `~/tfm_worktrees`,
  `~/.local/state/api-agents/worktrees`, `~`, `/mnt/scratch` for the three SM §15 document names and for `*rev6*`;
  `find ~ /mnt/scratch -maxdepth 4 -iname 'TB_RULING*'` outside the repository copies; `ls ~/dashboard_work`;
  `ls -la ~/distributed_prng_analysis/agent_manifests/definitions.json` (read only);
  `sha256sum docs/TFM_PROJECT_FACTS_SKILL.md ~/.claude/skills/tfm-project-facts/SKILL.md`.
- Required scope sweep: `grep -l -i` for `REV6`, `loopback`, `definitions.json`, `attribution_cycle`,
  `dashboard_work`, `TRSE chapter`, `opportunity` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`,
  `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`,
  `docs/BACKLOG.md`, `docs/LEADS.md`, and `grep -rl` over `docs/exchange/`. Hits read where they bear on a row.

**2. Documents found that decide, schedule or record these rows.**

- `docs/TODO_CONSOLIDATED.md` §0 (build order, owner, `:49` order agreed 2026-12-04; `:102-104` not-numbered items),
  §0b A1-A23, B1-B38, C1-C24.
- `docs/drafts/item7_v1/TODO_BRING_CURRENT_REPORT_20261201.md:85-140`: the last recheck of these rows (at `62b3ad7`).
- `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:139` (OC-8 netconsole), `:64`, `:188` (owner gave no
  ruling on netconsole), `:320` (B6 Brief I "Not a blocker"), `:329` (B15 known reds "Not a launch blocker").
- `docs/LEADS.md:19-21` (L-1 OPEN), `:92-94` (L-2 OPEN), `:177-179` (L-3 OPEN), `:302-304` (L-4), `:843-870` (L-10).
- `docs/BACKLOG.md:124-140` (§6 loopback, "Awaiting ruling").
- `docs/CHAPTER_13_AUDIT.md:43` (no opportunity trigger, confirmed, DESCRIPTION-ONLY).
- `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md:10`, `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:372`
  (scraper REV6 location).
- `docs/drafts/item6_v1/AUDIT_PASS2_FILES_20261204.md:236` (`~/dashboard_work` "NO ROW"), `:155` (F4).
- `docs/drafts/item6_v1/AUDIT_UNLANDED_BRANCHES_20261204.md:263` (CD-21 /training page and CD-22 TensorBoard NOT
  BUILT, recorded by phase), `:307`, `:363` (front-door doc drift, = 0b A11).
- `docs/drafts/item6_v1/AUDIT_UNLANDED_WORKTREES_20261204.md:91` (W3: `selfplay_proposer.py` on `selfplay-nn`).
- `docs/REGISTER_GPU_FAULT_PRIOR_WORK.md:232`, `:2430`, `:2656` (netconsole persistence, CT pip diff, attempt-5 cause:
  all recorded open).

**3. Labels for what this report raises.**

| Item | Label |
|---|---|
| Status of each row (§3 below) | ALREADY RECORDED (the rows themselves); restated at `56c5ee7` |
| Row :339 (P0-C): an observe-only attribution cycle on real draws was run by hand on 2026-11-24 with the branch version of the script | NEW to the row; the run itself is ALREADY RECORDED in `docs/LEADS.md:843-870` (L-10) and its notes in 0b A7, data in C13 |
| Row :322 (loopback): the L-4 admission-stall repair `80d2bb4` (2026-11-14) may bear on it | NEW (a hypothesis for a check, not a finding) |
| `docs/LEADS.md:304` and `:381` say L-4 and L-5 are "NOT YET COMMITTED"; `80d2bb4` landed both | NEW (stale text, outside the rows checked) |
| Scraper REV6 draft and its planning files in `TW/_staging/scraper_check/` | ALREADY RECORDED (row :349 says "outside the repo"; 0b C22 covers `_staging` in general); not named by path in the to-do list |
| `~/dashboard_work` (Gate-12 brief corpus, attempt-4/5/6 forensics) | ALREADY RECORDED (row :370; audit F4 table; 0b C20 cites F4) but not named in any 0b row |
| Anchors that moved (rows :342, :343, :347, :329) | ALREADY RECORDED rows; anchor refresh only |
| Nothing here | CHANGES A RULING: none |

**4. Not searched.** The `.127` host, ser8 (and its archive, row :371), the rigs and their CTs, the Zeus host, the
private repository, project files outside the repository, Google Drive. Home folders beyond those named above. The 13
heavy branch files the lineage report leaves unread (`BRANCH_FILE_LINEAGE_20261204.md`, read record) were not read by
me. No test suite was run: red-suite statuses are from the records, with the code-unchanged check above.

## 1. Method

A row is in scope when its bracket says OPEN, PARTLY or UNKNOWN, or has no bracket (section 3 is the OPEN list). Rows
whose bracket says DONE, CLOSED, LANDED, DROPPED or SUPERSEDED are listed in §4.1 only. For each row: status at
`56c5ee7` with an anchor; work off main (audit reports and lineage first, branch or folder opened only to confirm);
cover by a section 0 or 0b row; proposed status text. "Placed" means a position in the §0 build order or an owner
ruling that sets when the row is done.

## 2. Summary

- 53 rows in scope: (a) 18, (b) 23, (c) 12.
- No row is fully DONE. Two rows have stale text that understates progress: :339 (P0-C real-data cycle) and :353
  (Step 0 switches, only F6 left).
- No row has built-but-unlanded work without some 0b cover. Two off-main holdings are covered only generically and
  should be named: scraper REV6 (C22) and `~/dashboard_work` (C20 via F4).
- 40 of the 53 rows have no owner placement (§4.3).
- The RANGE-MINER code is unchanged since the last recheck (no `miner/` file in `git diff --stat 62b3ad7..56c5ee7`),
  so the (a) code rows stand as rechecked at `62b3ad7`.

## 3. Row by row

Columns: **Row** (line at `56c5ee7`, first words) · **Today** (status and anchor) · **Off main** · **Cover** (§0 / §0b)
· **Proposed status text**.

### (a) RANGE-MINER / S172 Phase 7

| Row | Today | Off main | Cover | Proposed status text |
|---|---|---|---|---|
| :300 Re-arm netconsole | OPEN. Boot-time arming failed when measured (`docs/CLAUDE_CODE_REPORT_RIG_GPU_FAULT.md:79-85`); `.121` still has `netconsole.conf` in modules-load (`docs/drafts/rigs_v1/DIAG_rig-6600_20261201.md:95`), arming state not observed since | none | Not a §0 row. Runs 1-3 runbook OC-8 lists it as a pre-run check the owner may skip (`RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:139`, `:64`) | `[Still OPEN at 56c5ee7. Listed as owner choice OC-8 in the three-run runbook; no owner ruling on it (runbook :64).]` |
| :302 L-3 freeze cause | OPEN (`docs/LEADS.md:179`) | none | none | unchanged: `[Still OPEN at 56c5ee7 (LEADS.md:179).]` |
| :303 Brief I final acceptance | OPEN; no acceptance record (no doc after 11-23 records one; `grep` "Brief I.*accept"); runbook B6 "Not a blocker" (`RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:320`) | none | Owner ruling 11-23 (paperwork after the rigs); no §0 pos | `[Still OPEN at 56c5ee7; waits for the rigs as paperwork (owner 11-23); not a blocker for runs 1-3 (runbook B6).]` |
| :304 B7 / B5, B6, B8 | PARTLY (`b10e1ef`); no publishing run judged B5/B6/B8 since | none | none | unchanged |
| :306 OBSERVABILITY_GAP_1 | OPEN; coordinator unchanged since `62b3ad7` (no `miner/` file in the diff), so `range_miner_coordinator.py:8724-8727` (last recheck) still has no log line; `git grep OBSERVABILITY_GAP` finds nothing on any branch | none | none | `[Still OPEN at 56c5ee7; coordinator unchanged since 62b3ad7.]` |
| :307 HARNESS-LEDGER-ORDER-1 | OPEN; no repair found (hits only in the 2026-08 records and `X-PWC-STAGE4_R2`) | none | none | unchanged |
| :308 Brief II | PARTLY LANDED (`bd5eb56`, `abdf9f7`); rest not built | `origin/anchor-brief2`: lineage shows its code files as earlier main versions, except `utils/step1_screen.py` (1 line); data in `~/tfm_worktrees/anchor-brief2/data/` | §0 :95 (not placed); 0b B26 (Q2-Q7, A12), B28 (R1 unsent), C13 (data) | `[PARTLY LANDED; open questions B26, Beta request B28, data C13. Not placed.]` |
| :309 Phase-7 soak | NOT RUN | none | 0b B37 (U-34: the worker exits after each trial; a 50-trial soak as written stops at trial 2), order (3) | `[NOT RUN at 56c5ee7. As written it would stop at trial 2 (U-34, §0b B37); the soak waits on B37's choice.]` |
| :311 No worker-launch mechanism | OPEN; `scripts/launch_fleet_manual.sh` present; delegated launching adopted in principle only (CLAUDE.md §6 note) | none | none | unchanged |
| :313 rrig6600c Python 3.10.12 vs 3.10.4 | OPEN; the 12-03 rig note says CT Python environments were not compared (`NOTE_RIG_DEPLOY_AND_CODE_COMPARE_20261203.md:63`); `env_freeze_gate.py` used only by `scripts/survivor_volume_gate.py:67` | none | §0 :91 (code sync after the three runs) covers code, not the environment; B36 does not name it | `[Still OPEN at 56c5ee7. The 2026-12-03 rig code comparison did not compare CT Python environments (NOTE_RIG_DEPLOY_AND_CODE_COMPARE :63). Not placed; fits with §0 :91.]` |
| :314 F1/F2 heartbeat renewal not certified | OPEN | `~/worker_log_snapshots` (Zeus heartbeat logs; `AUDIT_PASS2_FILES:229`) is evidence, not a certification | C20 (backup only) | unchanged |
| :315 Gate-12 attempt-5 reader-exit cause | OPEN. Off-main forensic says UNRESOLVED (`~/dashboard_work/ATTEMPT5_FORENSIC_P0_P3.md` §4.5, `:523`, `:602`, sha256 `645636ba…`); main agrees (`docs/REGISTER_GPU_FAULT_PRIOR_WORK.md:2656`) | `~/dashboard_work` (one copy) | row :370; C20 via F4, not named | unchanged; add anchor `~/dashboard_work/ATTEMPT5_FORENSIC_P0_P3.md:523-602` |
| :316 Red S172 suites | OPEN by record; no commit touched those test files since 2026-11-14 (`git log --since=2026-11-14` empty for the four suites); not re-run here | none | §0 :92 (other reds, not placed); runbook B15 (not a launch blocker) | `[Still OPEN at 56c5ee7 by record (not re-run); suites unchanged since 11-14.]` |
| :317 RXP-1/4 flake | OPEN | none | none | unchanged |
| :319 L-2 ingress | OPEN (`docs/LEADS.md:94`); no RSS sampler named in the runs 1-3 runbook (`grep RSS` finds none) | none | none | `[Still OPEN at 56c5ee7. The sampler is not in the three-run runbook; if it should ride run 1, the owner places it.]` |
| :320 L-1 seam | OPEN (`docs/LEADS.md:21`), repair not authorized | none | none | unchanged |
| :321 WATCHER-MANIFEST-ROUTING-1 list | OPEN; no repair found | none | 0b B30 (switch-map gaps) touches WATCHER routing, not these three items | unchanged |
| :322 Multi-stripe loopback | OPEN, awaiting Beta (`docs/BACKLOG.md:124-140`) | none | none | `[Still OPEN. Check suggested: the L-4 stall repair 80d2bb4 (2026-11-14) fixed attempts left deferred with no pump; this row's symptom is shards left 'pending' (BACKLOG :126-127). One CPU loopback run at 2 x miner_stripe_size on main would show whether it still hangs. UNVERIFIED link.]` |

### (b) Self-learning

| Row | Today | Off main | Cover | Proposed status text |
|---|---|---|---|---|
| :328 Post-Step-6 autonomy trigger | PARTLY. `run_pipeline` (`agents/watcher_agent.py:3295`) still has no selfplay or Chapter 13 call (grep of `:3295-3700`); dispatch reachable by CLI only (`:4513-4521`) | `origin/selfplay-nn` lane 3 (W3) | §0 item 6 row, order (3); 0b A3, B11 | unchanged; anchors `agents/watcher_agent.py:3295`, `:4513-4521` |
| :329 B3 parameter vocabulary | OPEN; file absent on main and every ref (`git grep` all refs: 0); `chapter_13_llm_advisor.py` has no manifest, policy or bounds read (grep `manifest\|polic\|bound`: only `:12-31` comments about authority) | none | B29 (registry), B30 (G13, G17) are near, not the same | `[Still OPEN at 56c5ee7; file on no branch.]` (anchor update: the old `:23`, `:100` prompt hits are gone) |
| :330 B12 + three preconditions | OPEN; `watcher_policies.json:63` still `"parameter_application": true`; `diagnostics_analysis_schema.py:72-76` "advisory only" | none | B21 (Ch14 policy flips) is a different flag | unchanged |
| :331 Bundle Factory Track 2 | OPEN; three `return []` at `agents/contexts/bundle_factory.py:466`, `:481`, `:496` | none | none | unchanged; anchor `:466-496` |
| :332 `results/` history to the advisor | OPEN; no `trial_history` or `results/` in `bundle_factory.py` or `parameter_advisor.py` | `origin/ch14-diag` adds CD-11 training-health reading to `parameter_advisor.py`, already on main (`parameter_advisor.py:493-574`); not trial history | none | unchanged |
| :333 Phase 9B.3 proposal heuristics | OPEN on main: `propose_transform_update` still returns input (`policy_conditioned_episode.py:373-382`) | `origin/selfplay-nn` `1338194`: `selfplay_proposer.py` (W3, `AUDIT_UNLANDED_WORKTREES:91`) | §0 item 6 row; A3; B11; order (3) LL-12/LL-14 | unchanged |
| :334 Selfplay promotion seam | PARTLY: `SelfplayCandidate.transforms` exists, optional and inert (`chapter_13_acceptance.py:256-258`, `406c889`); ACCEPT still changes no Step-1 parameter | `selfplay-nn` `chapter_13_acceptance.py` (134 branch-only lines, lineage: NOT_A_MAIN_VERSION, unread) | §0 item 6; A3; order (3) | anchor update: `chapter_13_acceptance.py:256-258` (was `:258-260`) |
| :335 No opportunity trigger | OPEN; `grep -i opportunit` finds nothing in `chapter_13_triggers.py`, orchestrator, selfplay, `watcher_loop.py`; ALREADY RECORDED `docs/CHAPTER_13_AUDIT.md:43` | none | §0 order (3) (discovery boundary, screen trial) is discovery, not a trigger | `[Still OPEN at 56c5ee7 (CHAPTER_13_AUDIT :43). Not placed. Related: the cheap screen and discovery boundary of order (3).]` |
| :338 vmap batching (Phase 3A) | OPEN, research note only | lanes named `vmap_guard` in the worktree audit are the Step 5 guard `fcd2aeb`, not Phase 3A | §0 :102 not numbered ("assignment is the owner's") | `[OPEN, not placed (§0 :102).]` |
| :339 Attribution activation P0-C | PARTLY. Text "No record of a real-data observe-only cycle" is **stale**: LL-8 was run by hand on real draws, walk-forward block 0 (draws [3808, 4402)), run H survivors, per family, on 2026-11-24 (`docs/LEADS.md:862-866`, L-10). The script used was the `ch14-learn` version (sha256 `a30cc50f…`, `= git show origin/ch14-learn:scripts/diagnostics/attribution_cycle.py`), not main's (`bc68c86b…` at `8128dcb`; `678334bf…` at `a85adb1`) | `ch14-learn` notes `READY_WHY_BLOCK0` (A7); data `~/tfm_worktrees/ch14-learn/data/ch14_learn/why_block0/` (C13) | item 1 (LL-7, LL-8 landed); A7; C13; B8 (canonical loader default) | `[PARTLY. One observe-only real-data cycle was run by hand 2026-11-24 with the pre-landing ch14-learn script (LEADS L-10, :862-866); none yet with the landed script a85adb1/8128dcb. Notes A7, data C13. Left: a cycle with the landed script; B8 loader default.]` |
| :340 P1 | OPEN, authorized only after P0 | none | none | unchanged |
| :341 Ch14 diagnostic-guided learning | RESEARCH, after item 7 | none | §0 :104 (after item 7) | unchanged |
| :342 Ch14 Phase 8 remainder | OPEN; checklist `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md:3560-3563` (8.4 🔧, 8.5-8.7 ⬜); audit note `:3481-3482` | none | B19 (CD-16, CD-19), B22 | anchor update: `:3560-3563`, `:3481-3482` (was `:3071-3074`) |
| :343 Ch14 Phase 9 | OPEN; `:3565-3570` | the ch14-learn why/what-moves analyses (L-10..L-15) are real-data diagnostic work, not the 9.x checklist | B23 (order (1): Step 5 `--diagnostics-level full` on run H then `--regrade`) overlaps 9.1 | `[Still OPEN. B23 (order (1)) would serve 9.1; whether it does is UNVERIFIED.]` anchor `:3565-3570` |
| :344 Ch14 Phase 4 dashboard | OPEN; `grep -c "def chart_" web_dashboard.py` = 0; CD-21 NOT BUILT (`AUDIT_UNLANDED_BRANCHES:263`) | none (no branch has `def chart_`) | none | unchanged |
| :345 Ch14 Phase 5 TensorBoard | OPEN; no `SummaryWriter` in any `.py` on any ref | none | B22 (plan Q7: TensorBoard question) | `[Still OPEN; owner question in §0b B22.]` |
| :346 Ch14 task 3.6 | OPEN (`:3520` ⬜) | none | none | anchor `:3520` |
| :347 `_record_training_incident()` never called | OPEN; defined at `agents/watcher_agent.py:1753`, no caller in `agents/`; callers only in the old patch scripts `apply_watcher_health_check_patch.py`, `watcher_integration_snippet.py` | none (branches carry only the same patch scripts) | none | anchor update: `agents/watcher_agent.py:1753` (was `:1402`) |
| :348 Activate `draw_ingestion_daemon.py` | OPEN; file changed only for hash policy B11 (`aa29a31`, `save_history` returns sha256) | none | §0 :103 scraper separate track | unchanged |
| :349 Scraper / 6-P2 | OPEN; not built. REV6 draft is in `/mnt/scratch/tfm_worktrees/_staging/scraper_check/rev6/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV6_DRAFT.md` (sha256 `2d145d85…`, 2026-11-26), with `PLAN_6P2_SAFE_SCRAPER_20261126.md` (`2ae15f47…`) and `rev5/`; cited by main `PLAN_OUTCOME_KNOWN_LOG_20261129.md:10` and `2_ALPHA_ANSWER_SEQUENCE_20261129.md:372`; a second copy exists in `~/tfm_only_copy_20261204/…` (same sha256) | `TW/_staging/scraper_check/` | §0 :103 separate track; C22 (`_staging` in general) | `[Still OPEN; REV6 draft at TW/_staging/scraper_check/rev6/ (sha256 2d145d85), cited by main; land it with the C22 cited files.]` |
| :350 24-hour Chapter-13 soak | OPEN | none | none | unchanged |
| :351 WATCHER PRNG autonomy policy | OPEN; only `agent_grammars/sieve_analysis.gbnf:4` | none | none | unchanged |
| :353 Step 0 two switches | LANDED `62b3ad7`; only "F6 open" remains | none | F6 in §0 :103 (not numbered) | `[LANDED 2026-12-01 62b3ad7. Recount as DONE; F6 is tracked in §0 :103.]` |

### (c) Documentation and chapters

| Row | Today | Off main | Cover | Proposed status text |
|---|---|---|---|---|
| :360 Skill revision | PARTLY. Live skill `~/.claude/skills/tfm-project-facts/SKILL.md` and `docs/TFM_PROJECT_FACTS_SKILL.md` are byte-identical (sha256 `b7bbe865…`), v27.3 of 2026-11-24 (`:8`); neither contains `EXEC-PIN-1` or `SR-3` | none (no newer skill draft found); the skill folder itself is one copy (C19) | C19 (backup) | `[PARTLY: v27.3 (2026-11-24) is the live copy and main's copy, byte-identical; EXEC-PIN-1, SR-3, stale-root still absent; ser8 copy not checked.]` |
| :361 Three named documents absent | OPEN; not on main or any ref (`git ls-tree` all refs), not in the worktree or scratch roots (`find`) | none | none | unchanged |
| :363 Step 0 has no chapter | OPEN; no `CHAPTER_0*`; Step 0 records on main (`docs/TRSE_*`, `docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md`) | `DESIGN_STEP0_REPAIR_20261128.md` (C3) | C3 (record); A11 drift list names `PROJECT_MAP.md` "Fingerprinting ARCHIVED" | `[Still OPEN; sources for a chapter: RECORD_STEP0_TRSE (main), DESIGN_STEP0_REPAIR (C3).]` |
| :364 Three binaries unread | OPEN; files present; `CHAPTER_6_AUDIT.md:376`, `CHAPTER_6_ANTI_OVERFIT_TRAINING.md:1331` still say not opened | none | none | unchanged |
| :365 Chapter doc sync | PARTLY | Loop overview v1.1 (A12); old doc-reconciliation drift list (A11) | A11, A12 | `[PARTLY. Overlaps A11 (front-door drift) and A12 (overview v1.1).]` |
| :366 THRESHOLD_GOVERNANCE 1K-10K | OPEN (`docs/THRESHOLD_GOVERNANCE.md:69`, `:111`; `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:594`) | none | none | unchanged |
| :367 Ch2 VIR-6 | OPEN | none | none | unchanged |
| :368 Ch2 F-7 | OPEN | none | none | unchanged |
| :369 No TB_RULING for 07-30/31 session-stream rulings | OPEN; `ls docs \| grep` gives only `TB_RULING_REQUEST_BLOCKER6_DATASET_SHA_S172_PHASE4.md`; no `TB_RULING*` file outside the repository copies (`find` depth 4) | none | none | unchanged |
| :370 Gate-12 brief corpus in `~/dashboard_work` | OPEN; folder present, 3.1 MB (`du -sh`), only copy; 36 files cite it (`AUDIT_PASS2_FILES:236`, "NO ROW") | `~/dashboard_work` | C20 cites audit F4 but does not name this folder; C24 (backup size) | `[Still OPEN; one copy, not in the state backup; name it in C20 so the backup covers it.]` |
| :371 ser8 archive | OPEN; ser8 not searched by any audit (C16 "Still not searched: ser8") | not searched | C16 | unchanged |
| :372 `definitions.json` untracked | OPEN; present on the host (`ls -la`: 6,635 bytes, 2026-01-01); `git ls-files agent_manifests` lists 7 files, not this one | host main checkout only | C21 (ignored files of the main checkout) | unchanged |

## 4. Lists

### 4.1 Rows marked DONE (or closed) that still sit in the OPEN section

None of the 53 in-scope rows is fully DONE. Two in-scope rows understate progress:

- :353 Step 0 two switches: LANDED `62b3ad7`; F6 is already in §0 :103. Recount as DONE.
- :339 P0-C: one real-data observe-only cycle exists (pre-landing script); the row says none.

Rows outside scope whose own bracket already says DONE, CLOSED, LANDED, DROPPED or SUPERSEDED but which still sit in
section 3 (housekeeping, for whoever owns the file): :298 (Run 4), :299 (power check), :301 (circuit check), :305
(G-PROD-SHAPE scoping), :310 (WATCHER failure authority), :312 (`use_range_miner`), :318 (`chapter1_p0`), :336, :337
(selfplay NN), :352 (Step 0 repair), :359 (chapter audit), :362 (Step 3 script doc), :373 (Chapter-1 gate arms).

### 4.2 Rows with unlanded work and no 0b row (NEW)

None strictly. Two holdings are covered only by a general 0b row and should be named:

- :349 scraper: REV6 draft, the safe-scraper plan and `rev5/` in `TW/_staging/scraper_check/` (one working copy plus
  the 2026-12-04 copy under `~/tfm_only_copy_20261204/`). 0b C22 covers `_staging` in general.
  Proposed 0b text: `| C25 / separate track (scraper) | Scraper 6-P2 REV6 draft
  TW/_staging/scraper_check/rev6/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV6_DRAFT.md (sha256 2d145d85),
  PLAN_6P2_SAFE_SCRAPER_20261126.md (2ae15f47), rev5/; cited by PLAN_OUTCOME_KNOWN_LOG :10, 2_ALPHA_ANSWER_SEQUENCE :372
  | UNLANDED. Next: land docs-only with C22 | §3(b) :349 |`
- :315 and :370 Gate 12: `~/dashboard_work` (Gate-12 briefs; attempt-4, 5, 6 forensics). 0b C20 cites audit F4 but
  names other folders. Proposed: add `~/dashboard_work`, `~/attempt6_riglogs_20260815`, `~/d6_release_grade_20260729`
  to C20's folder list (all three are on the same F4 line, `AUDIT_PASS2_FILES:236`, "NO ROW").

Also NEW, not unlanded work: the possible link between :322 and L-4 (§3(a) :322), and the stale "NOT YET COMMITTED"
status lines for L-4 and L-5 in `docs/LEADS.md:304`, `:381` (`80d2bb4` landed both repairs on 2026-11-14). A lead stays
OPEN until a fleet run, so only the "not committed" words are stale.

### 4.3 Rows that no owner placement covers

"Placed" = a §0 item or order position, or an owner ruling that sets timing. Placed rows: :300 (runbook OC-8 only,
owner choice), :303 (owner 11-23), :309 (B37, order (3)), :328, :333, :334 (item 6, order (3)), :341 (after item 7),
:345 (owner question B22), :343 (in part, through B23 order (1)), :348, :349 (separate track), :353 (F6 in §0 :103, not
numbered), :339 (item 1 for LL-7/LL-8; the rest not).

Not placed (40: (a) 15, (b) 13, (c) 12):

- (a) :302 L-3; :304 B5/B6/B8; :306 OBSERVABILITY_GAP_1; :307 HARNESS-LEDGER-ORDER-1; :308 Brief II (§0 :95 says
  "not placed"); :311 worker launch; :313 CT Python; :314 heartbeat; :315 attempt-5 cause; :316 red S172 suites;
  :317 RXP flake; :319 L-2; :320 L-1; :321 ROUTING-1 list; :322 loopback.
- (b) :329 B3; :330 B12; :331 Bundle Track 2; :332 `results/` history; :335 opportunity trigger; :338 Phase 3A
  ("assignment is the owner's", §0 :102); :340 P1; :342 Phase 8; :344 Phase 4; :346 task 3.6; :347
  `_record_training_incident`; :350 24-hour soak; :351 PRNG autonomy.
- (c) :360 skill; :361 three documents; :363 Step 0 chapter; :364 binaries; :365 chapter sync (its covers A11, A12 are not placed); :366 THRESHOLD_GOVERNANCE; :367 VIR-6;
  :368 F-7; :369 session-stream rulings; :370 Gate-12 corpus; :371 ser8; :372 `definitions.json`.


## 5. Limits

- Statuses of red suites, flakes and fleet items are from the records; nothing was run.
- Branch reading stopped at file-level diffs for the files behind these rows; the 134 branch-only lines of
  `selfplay-nn:chapter_13_acceptance.py` and the other heavy lineage files were not read.
- Worktree and scratch folders were searched by name (`find`), not by content, except where opened above.
