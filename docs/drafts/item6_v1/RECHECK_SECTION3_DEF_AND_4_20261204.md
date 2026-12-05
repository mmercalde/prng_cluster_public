# Recheck: to-do section 3 groups (d), (e), (f) and section 4 UNKNOWN (s98s2, 2026-12-04)

Task s98s2-section3-recheck. Read-only. Base: main `56c5ee7`, folder `/mnt/scratch/tfm_worktrees/s98s2`
(`/home/michael/tfm_worktrees/s98s2` resolves to the same folder). No code changed, no commit, no relay, no GPU, no
pipeline. `docs/TODO_CONSOLIDATED.md` not edited; proposed text is below. Line numbers ("`:NNN`") are lines of
`docs/TODO_CONSOLIDATED.md` at `56c5ee7`. No draw value was read or printed.

Owner context: 2026-12-04 07:03, "I want to make 100% certain NOTHING gets ommitted like self play previously.NOTHING!!!"
(`OWNER_RULING_s90_landing_20261204.txt`, quoted at `:16`).

## Prior record

### 1. Searches run (all on `56c5ee7` in this folder unless stated)

| # | Command (scope) | Purpose |
|---|---|---|
| S1 | `sed -n 34,213p docs/TODO_CONSOLIDATED.md`; `sed -n 375,506p` | sections 0, 0b (A1-A23, B1-B38, C1-C24), 3(d)-(f), 4 |
| S2 | `grep -n '^#'` and section reads of the five audit reports in `docs/drafts/item6_v1/`: AUDIT_UNLANDED_BRANCHES (§3, §4, "No row in the to-do list"), AUDIT_UNLANDED_WORKTREES (§2, §5, appendix by keyword), AUDIT_PASS2_FILES (§2, §3), AUDIT_PASS2_GIT_OBJECTS (Summary, Nowhere-else, Superseded), BRANCH_FILE_LINEAGE (table, read record) | off-main work |
| S3 | keyword count over the five audits for 55 row terms (k_folds, sklearn, D6.3, prune, RETRY, gitignore, Rusage, watchdog, dashboard, telegram, hybrid, skip_min, recommended_window, BoTorch, NP2, GridSampler, Rule B, run_with_config, min_workers, args_map, Tier 1B, heatmap, D3.0-B, ABI, convert_survivors, run_status, throughput, java_lcg_xor, triplet, PA Pick, crash_forensic, rig_crash, syncthing, dpm, doc-generator, S159, validate-selfplay, regression, KPI, 20260819, Display, combined session, dataset authority, skip_learning, phase2_threshold, confirmed_windows, 2019-01-25, legacy-format, SR-1, ROCm prelude, S110, FIFO, post-run) | which rows the audits touch. Hits only: prune (6, none about these rows), RETRY (2, CD-15 text), gitignore (11, `*.log` rule), dashboard (3, `~/dashboard_work`), run_status (1), crash_forensic/rig_crash (1, `~/miner_forensic_*`) |
| S4 | `git grep` over every local, remote and `refs/preserve` ref for `linear_complexity`, `bit_avalanche`, `java_lcg_xor`, `sweep_adapter`, `n_train // 3000`, `filterwarnings`, `run_status.json`, `gpu_ram_part` | branch copies of row fixes. None found except files main already has |
| S5 | `git show origin/step2-repair:generate_step3_scoring_jobs.py` diffed against main; `git show <branch>:run_step3_full_scoring.sh \| grep 'feature_count <'` for step2-repair, ch14-learn, e2e-map, selfplay-nn, ch14-diag; same for `meta_prediction_optimizer_anti_overfit.py` | P0-B guard, Step 3 floor, k_folds clamp on branches |
| S6 | per-row code greps on main, listed with each row below | status today |
| S7 | `grep -n 'S179\|KPI'` and `'Multi-trial'` over `docs/TODO_CONSOLIDATED.md`; `awk 'NR>=324 && NR<=354'` (group (b)) | where the two SETTLED UNKNOWN rows went |
| S8 | `git grep` of `docs/` for `doc-generator`, `--validate-selfplay`, `20260819_S1`, `DESIGN_DASHBOARD_MINER`, `dashboard_work`; `git log --all --find-object` for the two `~/dashboard_work` design files | section 4 rows, dashboard design |
| S9 | read-only on VM101 outside the folder: `ls ~/dashboard_work`, `~/launch_dashboard.sh`, `find ~ -maxdepth 4 -name SESSION_CHANGELOG_20260819_S1.md`, `head` of that file, `sha256sum` | host-side rows |

Not run: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/LEADS.md` and `docs/exchange/` were searched only by the S8 keywords and by the anchors each row names; the
rows under recheck already carry their prior-record anchors, and the task is a status check of those rows.

### 2. Documents found that already decide, schedule or record these rows

- `docs/TODO_CONSOLIDATED.md` §0 (build order, rows `:20-:67`), §0b (`:75-:179`), §2 `:284`, §1 summary `:243`, `:245`.
- The five audit reports (sha256 as cited in §0b `:77`).
- `docs/BACKLOG.md` §5 (`:104-120`), §8.2 (`:179-191`), §9 `:208`, DEP-ABI-V2 (`:453-491`).
- `docs/CHAPTER_1_WINDOW_OPTIMIZER.md` §17.3 (table of the Ch1 rows of group (f)).
- `docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:320-325` (S179 not implemented).
- `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:64`, `:133`, `:136` (Step 2 inside the three runs).
- `docs/drafts/console_v1/O0_RECONCILIATION_20261130.md:55` (R7), `:317` (dashboard design outside the repo).
- `docs/CHAPTER_11_AUDIT.md:267`, `:366` (cites `~/dashboard_work/DESIGN_DASHBOARD_MINER_v1.md`).
- `docs/drafts/rigs_v1/DIAG_rig-6600_20261201.md:49` (boot-notify DNS failure; A15).
- `docs/PROJECT_FILE_CATALOG.md:1043` (gap 1, the 20260819 changelog).

### 3. Labels for what this report raises

| Item | Label |
|---|---|
| Status of each of the 77 rows | ALREADY RECORDED (each row is the record; this report updates its status) |
| KPI row `:493`: says "Recounted as OPEN, group (b)" but no S179/KPI row exists in group (b) or anywhere else in the file | **NEW** (a dropped item) |
| Sampler provenance guard `:425` built by `07e018b` | **NEW** as a status (the row and its BoTorch dependant `:426` do not say so) |
| `--validate-selfplay` exercised by `tests/test_c13_lineage_ll13.py` (`406c889`) | **NEW** as a status for `:497` |
| `SESSION_CHANGELOG_20260819_S1.md` no longer in the TFM docs tree; a PIECE-MATCHER file of that name is in `~/piece_matcher_project/` | ALREADY RECORDED in part (`:492` bracket); "absent from the main tree today" is NEW |
| `~/dashboard_work/DESIGN_DASHBOARD_MINER_v1.md` and its brief: built design, never in git | ALREADY RECORDED as a citation (O0 R7, CHAPTER_11_AUDIT:366); **NEW** as unlanded work with no 0b row |
| Walk-forward row `:447` stale against A1 | ALREADY RECORDED (§0 item 7 row `:42`, A1) |
| Rows to move to DONE (`:386`, `:431`) | ALREADY RECORDED (each row's own bracket) |
| Nothing here changes a ruling | — (no CHANGES A RULING item) |

### 4. Not searched

The host outside VM101 (Zeus, `.127`), ser8 archives, the rigs (powered state not checked), the private repository's
other branches beyond the fetched `origin`/`public` refs, the Claude Project files, `logs/e2e_session/` owner files
(not read; owner answers given there are not reflected here), and git-ignored content of the worktrees beyond what the
audits already measured. Behaviour was not run: statuses come from reading code and docs, not from test runs. No suite
was run (the task is read-only and touches no code).

**Process note (honest record):** while checking `:492` I ran `git -C ~/distributed_prng_analysis status --porcelain docs/`
once against the main tree. `git status` is read-only for the work tree but may refresh `.git/index` if it can take the
lock. No file in the main tree's work tree was written. If the relay running there saw an index-lock clash at that
moment, this is the cause. No other command touched that tree except `ls`.

## 1. Row by row

Columns: **Row** (`:line`, first words) · **Today at `56c5ee7`** (anchor) · **Off-main work** · **§0/§0b row** · **Proposed status text**.

### 3(d) Downstream pipeline, Steps 2 to 6

| Row | Today at `56c5ee7` | Off-main work | §0/§0b | Proposed status text |
|---|---|---|---|---|
| `:379` Run Step 2 on current survivors | OPEN. Repair holds: no converter, no `mv` (`run_scorer_meta_optimizer.sh:1-13`). No WATCHER Step 2 run recorded. Row's anchor `:87, :97` is stale. Step 2 runs inside the three Step 0-6 runs (`RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:64`, `:133`, `:136`) | none new. `step2-repair` launcher files are on main or recorded (B1, B2) | §0 `:43` (three runs, order (1)); B1, B2 | `[2026-12-04 recheck: repair in place (run_scorer_meta_optimizer.sh:1-13); first WATCHER Step 2 run is inside the three Step 0-6 runs (§0 "Step 0-6 test pass" row). Old anchor :87/:97 gone. Still OPEN, waits on the runs]` |
| `:380` D3.0-B converter fabricates `java_lcg` | OPEN. `convert_survivors_to_binary.py:183-186` still defaults `prng_type` to `'java_lcg'` | none (S3, S4) | none | `[2026-12-04 recheck: unchanged (convert_survivors_to_binary.py:184-185); Step 2 no longer calls it. Still OPEN, REVIEW]` |
| `:381` `forward_matches`/`reverse_matches` | PARTLY, unchanged since `7cac105`. Switch is now registered: `agents/registry/parameter_registry.py:477-484` (`7e9c5ff`). No WATCHER manifest or Step 3 shell passes it (grep of `agent_manifests/*.json`, `run_step3_full_scoring.sh`, `generate_step3_scoring_jobs.py`, `agents/watcher_*.py`: 0) | `ch14-learn` / `e2e-map` survivor_scorer: superseded on main (BRANCH_FILE_LINEAGE read record) | §0 `:63` (LL crosswalk, LL-2); no placement | `[PARTLY; 2026-12-04 recheck: registered (parameter_registry.py:477, 7e9c5ff) but no WATCHER Step 3 route passes it; off vs on not measured. Still OPEN]` |
| `:382` P0-A manifests; remove duplicated lists | PARTLY. Four modules import `models/feature_manifest` (`training_diagnostics.py:352`, `meta_prediction_optimizer_anti_overfit.py:1620`, `prediction_generator.py:980`, `scripts/diagnostics/attribution_cycle.py:477`). Own `'actual_mean'` literals remain in `survivor_scorer.py`, `feature_drift_tracker.py`, `feature_importance.py`, `meta_prediction_optimizer.py`, `validate_prediction_system.py` (grep) | **A5**: `utils/feature_contract.py` on `step2-repair 930fa8b` (fails closed on renamed or missing features) | A5 (says "relates to P0-A") | `[PARTLY; 2026-12-04 recheck: 4 importers of models/feature_manifest; at least 5 modules still hold their own lists (grep 'actual_mean'). Branch feature contract: §0b A5. Still OPEN]` |
| `:383` P0-B Step 3 parity | PARTLY. Exact metadata guard still `len(result[0]) < 3` (`generate_step3_scoring_jobs.py:96-100`). F-PARITY now in 5 .py files (row's "no F-PARITY in any .py" stale). Branch generator adds contract flags only, no exact guard (S5) | A5 (strict contract fails closed: the "fail closed" part); B9 (F-PARITY tolerance) | A5, B9 | `[PARTLY; 2026-12-04 recheck: guard unchanged (generate_step3_scoring_jobs.py:96-100); F-PARITY gate exists; tolerance is §0b B9; strict-contract code is §0b A5. Still OPEN]` |
| `:384` Step 3 floor `< 46` | OPEN. Now `run_step3_full_scoring.sh:903-904`; every branch also has `< 46` (S5) | none | none | `[2026-12-04 recheck: now run_step3_full_scoring.sh:903. Still OPEN]` |
| `:385` `full_scoring.json` 26 GPUs | OPEN, `agent_manifests/full_scoring.json:105-109` max/default 26 | none | none | unchanged; still OPEN |
| `:386` `java_lcg_cpu` audit | **DONE** (`29a6cb9`, `docs/CLAUDE_CODE_REPORT_CPU_GPU_GENERATOR_CONTRACT_STAGE_A.md` exists); counted DONE at `:243`, listed DONE at `:284`; still sits in OPEN group (d) | none | none | Move to §6 DONE. The open follow-on is "choose an option" (owner/Beta): add it as its own OPEN row if wanted |
| `:387` Skip-output work | OPEN. Five skip features still default-filled (`survivor_scorer.py:869-875`). Row anchor `window_optimizer_integration_final.py:140-151` now points at survivor dedup code, not skip | none | none (B16 PRAC is a different skip) | `[2026-12-04 recheck: defaults still filled (survivor_scorer.py:869); old anchor :140-151 moved. Still OPEN]` |
| `:388` DEP-ABI-V2 offset consumer audit | OPEN; no audit doc found (`git grep DEP-ABI-V2` → BACKLOG, Brief I docs, TODO only) | none (`pwc-offset` content is on main, branches audit §4) | none | unchanged; still OPEN |
| `:389` k_folds deeper clamp | OPEN. S124 guard now `meta_prediction_optimizer_anti_overfit.py:2184-2187`; no `n_train // 3000` on main or any ref (S4) | none | none | `[2026-12-04 recheck: S124 guard at :2184; deeper clamp absent on every ref. Still OPEN]` |
| `:390` Phase 3B parallel tree trials | NOT STARTED (§0 `:60`) | none | §0 item 5 | unchanged |
| `:391` Phase 3A vmap | Old path refuses (`fcd2aeb`); research continues in selfplay | none | §0 pos 1 row `:24` | unchanged |
| `:392` sklearn warnings in Step 5 | OPEN. No `filterwarnings` in Step 5 files (main list: watcher, inner_episode_trainer, window_optimizer*, reinforcement_engine) | none (S4: same files on every branch) | none | unchanged; still OPEN |
| `:393` Low-variance warning ignores window size | OPEN, `convert_survivors_to_binary.py:189-196` | none | none | unchanged |

### 3(e) Infrastructure and hygiene

| Row | Today at `56c5ee7` | Off-main work | §0/§0b | Proposed status text |
|---|---|---|---|---|
| `:399` Accumulator backup policy | Files are in the 2-hourly state backup (AUDIT_PASS2_FILES F2: 224 manifest lines); the backup itself is recorded nowhere on main | the backup script and units, `~/bin/tfm_state_backup.sh` (F2) | **C18** | `[2026-12-04: in the state backup (§0b C18, pass-2 F2); a written policy is still owed. OPEN, OWNER]` |
| `:400` D6.3 checkpoint pruning | OPEN; no pruning code found (grep `prune\|retention` in `miner/`, `window_optimizer*`, `utils/`) | none | C21 lists `.s172_checkpoint/` as unbacked data | unchanged |
| `:401` `dataset_provenance/*.json` pruning | OPEN, same grep | none | C21 (folder named in F5) | unchanged |
| `:402` `[WATCHER][RETRY]` lines | OPEN, `agents/watcher_agent.py:2888`, `:2892`, `:2896` (bracket already says so) | none | none | unchanged |
| `:403` `.gitignore:42` dead negation | OPEN. `:42` is `!config_*.json        # Keep config JSONs` (an inline comment makes the pattern never match) | none | none | unchanged |
| `:404` `_RusageChildrenSampler` | OPEN, `tests/test_s172_phase5_d5_process_sharded.py:2107` | none | none | unchanged |
| `:405` Stale root `watcher_agent.py` | OPEN; still 72,042 B (`stat`) | none | none | unchanged |
| `:406` Root clutter | OPEN; 843 root entries now (`ls \| wc -l`; row says 836) | none | C21 (182 ignored top-level files) | `[2026-12-04: 843 entries. Still OPEN]` |
| `:407` `results/` FIFO pruning | OPEN | none | C21 names `results/` as only-copy data: a pruning rule now also needs C21's keep decision first | `[2026-12-04: decide with §0b C21 before any pruning]` |
| `:408` Post-run JSON cleanup | OPEN | none | C21 | as `:407` |
| `:409` Fallback parity pass 2 | OPEN. Only `docs/FALLBACK_PARITY_PASS1_20260815.md`; no `requirements*` file in the root (`ls`) | none | none | unchanged |
| `:410` SR-1 analog | OPEN (record only) | none | none | unchanged |
| `:411` ROCm prelude hostname guard | OPEN. `sieve_filter.py:26` still tests `("rig-6600","rig-6600b","rig-6600c")` | the s53d patch drafts a `ROCM_HOSTNAMES` rule change (that one is `scripts_coordinator.py`, a different literal) | **B36** (related, not the same file) | `[2026-12-04: decide with §0b B36 (scripts_coordinator ROCM_HOSTNAMES); same naming question. Still OPEN]` |
| `:412` Node watchdog | OPEN; no watchdog/auto-restart for nodes (grep hits are miner/fault recorders, not a restart layer) | none | none | unchanged |
| `:413` Dashboard auto-start | OPEN. `~/launch_dashboard.sh` starts `web_dashboard.py` by hand; `web_dashboard.py` has 0 miner references | **`~/dashboard_work/DESIGN_DASHBOARD_MINER_v1.md`** (sha256 d01353af, 2026-08-10, Phase A design of `/miner` routes reading the ledger read-only) and `CCODE_BRIEF_DASHBOARD_MINER_INTEGRATION_v1_0.md` (8b3bb6fc); never in git (`git log --all --find-object`: empty) | none names them (pass-2 F4 names the folder; C20's text does not) | `[2026-12-04: a Phase A miner-dashboard design exists off main (~/dashboard_work, see new row N1). Still OPEN, OWNER]` |
| `:414` `run_status.json` endpoint | OPEN; no `run_status.json` in any .py | none | none | unchanged |
| `:415` Telegram quarantine alert | OPEN. `notify_telegram` is called 11 times in `agents/watcher_agent.py`; no notify call in `miner/` or `scripts_coordinator.py` | rig diagnoses (on main since the afternoon landing): host boot notify fails DNS on every boot (`DIAG_rig-6600_20261201.md:49`) | **A15** | `[2026-12-04: boot notify itself fails on .121 (§0b A15). Quarantine alert still absent. OPEN]` |

### 3(f) Other

| Row | Today at `56c5ee7` | Off-main work | §0/§0b | Proposed status text |
|---|---|---|---|---|
| `:421` Hybrid `expected_skip = 5` | OPEN, `prng_registry.py:805`, `:885`, `:1027`, `:1159` | none | none | unchanged |
| `:422` Certifying TPE-vs-random comparison | OPEN. Random sampler landed for the screen only (`07e018b`); screen trial 1 runs both arms as development data, not a counted or certifying result (B38) | none | §0 random-sampler row `:65`, sampler-label row `:66`; **B38** | `[2026-12-04: both samplers now runnable on the cheap screen (07e018b); trial 1 (§0b B38) is development data and does not certify. Hybrid skip semantics still block certification. OPEN]` |
| `:423` `recommended_window_size` unused | OPEN; read at `window_optimizer_bayesian.py:710` into `_rec_ws`, never used after (grep) | none | §0 item 6 (Rule A switch) | `[anchor now :710. Still OPEN]` |
| `:424` `skip_learning_rate` 0.2-0.7 vs 1.0 | OPEN (coordinator passes it, `coordinator.py:2352`) | none | none | unchanged |
| `:425` Sampler provenance guard | **Built, at least in large part**, by `07e018b`: `check_sampler_label` (`utils/step1_sampler.py:126-162`), called before the study (`window_optimizer_bayesian.py:544`), refuses a label whose sampler object is not exactly the named Optuna class, a missing `sampler_class`, a seed the object does not hold, and any recorded class that differs. Not checked: `optuna_version`; labels outside the two known ones are checked only by `sampler_class` | none | §0 random-sampler row `:65` (does not mention BL §8.2) | `[2026-12-04: fail-before-study label check built in 07e018b (utils/step1_sampler.py:126; window_optimizer_bayesian.py:544). Whether it meets BACKLOG §8.2 in full (optuna_version unchecked) is for Beta/owner. PARTLY]` |
| `:426` BoTorch dual-GPU sampler | OPEN; no BoTorch code. Its stated blocker (`:425`) is now largely built | none | none | `[blocker :425 now largely built (07e018b). Still OPEN, REVIEW]` |
| `:427` NP2 checkpoint design | OPEN | none | none | unchanged |
| `:428` Session-separated dataset authority | OPEN. `miner/dataset_authority.py` (`63e627f`) is the fleet authority and has no session handling (grep `session`: 0) | none | none | unchanged |
| `:429` Combined-session offered first | OPEN, `window_optimizer.py:183-187` | none | none | unchanged |
| `:430` `run_with_config` writes `[]` | UNVERIFIED today: the function is now `window_optimizer.py:1450` and the success print was not found in `:1450-1500` by grep; not traced further | none | none | `[2026-12-04: function moved to window_optimizer.py:1450; defect not re-traced. Status UNVERIFIED, re-read before closing]` |
| `:431` TRSE `logger` | **CLOSED** 2026-11-28 (bracket); `grep -n logger window_optimizer.py`: 0 hits | none | §0 pos 2 (`435a46b`) | Move to §6 DONE |
| `:432` `min_workers` 1 vs 24 | OPEN, signature `window_optimizer.py:1463`, CLI `:1840` | none | none | `[anchors now :1463, :1840. Still OPEN]` |
| `:433` `args_map` threshold flags | OPEN, `agent_manifests/window_optimizer.json:30-31` | none | none | unchanged |
| `:434` `parameter_bounds` window_size 2 | OPEN (`min 2, max 50`) | none | none | unchanged |
| `:435` `--rig-profile` / `--execution-set-nodes` | PARTLY (bracket); still absent from manifests and `agents/step_runner` (grep: 0) | none | none | unchanged |
| `:436` GridSampler | OPEN (`window_optimizer.py:569`) | none | none | unchanged |
| `:437` Search-strategy repair | OPEN; `--strategy random` still fails closed (§0 `:65`) | none | none | unchanged |
| `:438` TRSE Rules B and C | OPEN, logged only (`window_optimizer_bayesian.py:733-744`) | none | none | `[anchor now :733-744]` |
| `:439` `confirmed_windows` analysis | OPEN (owner, run artifacts) | none | none | unchanged |
| `:440` `2019-01-25` record | OPEN (source-site check owed). Not re-read: would need the dataset | none | none | unchanged |
| `:441` Battery Tier 1B | OPEN; names absent on main and every ref (S4) | none | none | unchanged |
| `:442` Registry experiments | OPEN; `java_lcg_xor` on no ref (S4) | none | none | unchanged |
| `:443` Digit-triplet probe | OPEN (owner, data) | none | none | unchanged |
| `:444` PA Pick 3 sweep | OPEN (owner) | none | none | unchanged |
| `:445` Threshold calibration follow-ups | OPEN (fleet) | none | none | unchanged |
| `:446` Post-sweep analyses | OPEN (owner) | none | none | unchanged |
| `:447` Walk-forward simulation | **Stale**: bracket says "NOT BUILT". Item 7 Lane 1 (gate v1 on CPU, driver, gate core, apply, hooks, tests) is BUILT, UNLANDED (§0 `:42` correction, A1) | **A1** (six SUB folders on `75dc413`) | §0 item 7; A1 | `[2026-12-04: Lane 1 (gate v1 on CPU) BUILT, UNLANDED, §0b A1; see §0 item 7 row. OPEN until landed]` |
| `:448` Throughput metrics in trial metadata | OPEN; no `throughput` in `window_optimizer_bayesian.py` | none | none | unchanged |
| `:449` Threshold heatmap and plots | OPEN; no `visualization/` | none | none | unchanged |
| `:450` Results-system remainder | OPEN; no `sweep_adapter` on any ref (S4) | none | none | unchanged |

### 4. UNKNOWN items

| Row | Today | Off-main work | §0/§0b | Proposed status text |
|---|---|---|---|---|
| `:492` `SESSION_CHANGELOG_20260819_S1.md` | Not in the main tree's `docs/` today (`ls`). A file of that name is at `~/piece_matcher_project/SESSION_CHANGELOG_20260819_S1.md` (sha256 15b14d33ad3568bc), header: "Subsystem: PIECE-MATCHER (exploratory, separate from TFM). TFM tree untouched." That it is the same file the catalog flagged: UNVERIFIED (no earlier hash recorded) | it is in a PIECE-MATCHER folder, not TFM work | A8 (PIECE-MATCHER separation, owner Q1) | `[2026-12-04: no longer in the TFM docs tree; a PIECE-MATCHER file of that name is in ~/piece_matcher_project (sha256 15b14d33). Propose CLOSED as not a TFM file, on the owner's yes; tie to §0b A8 Q1]` |
| `:493` S179 KPI implementation | SETTLED as "approved, not implemented"; `git grep -nE "unique_rank\|hitK_available\|evaluation_id\|prediction_artifact_fingerprint"` on main: 0. **The row says "Recounted as OPEN, group (b)", but group (b) (`:324-354`) has no S179 or KPI row, and no other row in the file names it (S7).** The open item is in no list | none | none | Add an OPEN row to §3(b): "S179-authorized KPI governance (ranked unique artifact, Hit@K availability, evaluation identity; TB_RULING_S179_IMPLEMENTATION_AUTH.md §2.5, §2.6, §6, §8 step 4): approved, not implemented (CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:322-325; grep empty at 56c5ee7). REVIEW." Then delete `:493` from §4. Whether the grading link `d1dfa3f` covers part of it was not checked |
| `:494` Two doc-generator defects | UNKNOWN. Only mentions: `docs/BACKLOG.md:208`, TODO, `TODO_BRING_CURRENT_REPORT_20261201.md:202` ("original statement was not found"); `TFM_PROJECT_FACTS_SKILL.md:611`, `:624` name them in the same words | none | none | unchanged |
| `:495` Ch2 F-3 lane-parallel CRT | UNKNOWN (ser8) | none | C16 (ser8 unsearched) | unchanged |
| `:496` Regression gate → True | UNKNOWN. `_detect_hit_regression` at `chapter_13_orchestrator.py:632`, called `:398`. Correction to the row: `watcher_policies.json` is tracked (`git ls-files`), not ignored, and has no `regression` key | none | none | `[2026-12-04: watcher_policies.json is tracked and has no regression key; meaning of the S132 line still UNVERIFIED. UNKNOWN]` |
| `:497` A7 `--validate-selfplay` test | **Now exercised**: `tests/test_c13_lineage_ll13.py` gate L1 runs the real CLI with `--validate-selfplay`, `--json`, `--promote` against the pristine file (`:17-21`, `:400-415`), landed `406c889`, CPU fixtures | LL-12 acceptance flags `--selfplay-validation`, `--hit-evidence` on `selfplay-nn` (`chapter_13_acceptance.py:1088-1093` on that branch) | **A3** (LL-12 port checklist) | `[2026-12-04: the CLI is run by tests/test_c13_lineage_ll13.py L1 (406c889, CPU fixtures). Move to §6 DONE as "tested"; the LL-12 validation flags are §0b A3]` |
| `:498` Multi-trial dispatch (Step 5) | SETTLED and placed (§0 item 5, row `:60`); still sitting in §4 | none | §0 item 5 | Delete from §4 (it is the item 5 row). Do not confuse with U-34 (B37, Step 1 miner) |
| `:499` S159 changelog | UNKNOWN (ser8) | none | C16 | unchanged |
| `:500` Claude Project housekeeping | UNKNOWN (outside the repo) | none | none | unchanged |
| `:501` Display Phase 1 items 1.2-1.5 | UNKNOWN for the running dashboard. Off main: the Phase A design `~/dashboard_work/DESIGN_DASHBOARD_MINER_v1.md` (d01353af) answers which surface a live miner view can read (the ledger; the WATCHER log is not live, its §0) | the design and brief (see `:413`) | none (O0 R7 cites it; Console is a separate track, §0 `:73`) | `[2026-12-04: a Phase A miner-dashboard design exists off main, new row N1. Still UNKNOWN for the running dashboard]` |
| `:502` Rig host settings S154 | UNKNOWN (rigs) | rig diagnoses (A15) do not mention syncthing, swap or overcommit (grep) | A15 (rig state check before run 1) | `[2026-12-04: check with §0b A15 before run 1]` |
| `:503` DPM harness | UNKNOWN (fleet) | none | A15 | as `:502` |
| `:504` `crash_forensic_daemon.py` | UNKNOWN; not tracked (`git ls-files`) | `~/miner_forensic_*` payloads (pass-2 §3, C16), not the daemon | C16 | unchanged |
| `:505` rig crash monitors | UNKNOWN; `rig_crash_monitor.sh` not tracked | none | C16 | unchanged |

## 2. Flag lists

### 2.1 DONE or settled, still marked open or unknown

1. `:386` `java_lcg_cpu` audit: DONE (`29a6cb9`), counted DONE at `:243`, still in OPEN group (d). Move to §6.
2. `:431` TRSE `logger` handler: CLOSED 2026-11-28, still in OPEN group (f); `logger` appears 0 times in `window_optimizer.py`. Move to §6.
3. `:425` Sampler provenance guard: built in large part by `07e018b` (`utils/step1_sampler.py:126-162`); row still reads as not built. Mark PARTLY; Beta/owner to say whether BACKLOG §8.2 is met.
4. `:497` A7 `--validate-selfplay`: run by `tests/test_c13_lineage_ll13.py` L1 (`406c889`). Move to §6 as tested.
5. `:498` Multi-trial dispatch: SETTLED and placed as §0 item 5; still in §4. Delete from §4.
6. `:493` S179 KPI: SETTLED as a question, but see 2.3 item 1: the open item it was moved to does not exist.
7. `:492` 20260819 changelog: not in the TFM docs tree today; propose CLOSED on the owner's yes.

### 2.2 Unlanded work with no 0b row (NEW)

| # | What | Where | sha256 | Proposed 0b row (A-group) |
|---|---|---|---|---|
| N1 | Web dashboard RANGE-MINER integration, Phase A design and its brief (2026-08-10): one route pair `/miner` + `/api/miner` reading the miner ledger read-only; finds that the WATCHER log is not a live surface | `~/dashboard_work/DESIGN_DASHBOARD_MINER_v1.md`, `~/dashboard_work/CCODE_BRIEF_DASHBOARD_MINER_INTEGRATION_v1_0.md`; log `ccode_dashboard_phaseA.log` | d01353af; 8b3bb6fc | `\| A24 / not placed (dashboard; rows :413, :501) \| Web dashboard miner integration, Phase A design (sha256 d01353af) and brief (8b3bb6fc), 2026-08-10, in ~/dashboard_work; never in git; cited by CHAPTER_11_AUDIT.md:366 and O0_RECONCILIATION R7 \| UNLANDED, ONE COPY (~/dashboard_work is named by pass-2 F4, not by C20's text). Next: land docs-only into docs/drafts/dashboard_v1/; owner: is Phase B wanted \| AUDIT_PASS2_FILES F4 \|` |

No other unlanded work was found for these 77 rows. The rows that do have off-main work already point to a 0b row:
`:382`/`:383` → A5 (and B9); `:399` → C18; `:411` → B36; `:415` → A15; `:447` → A1; `:497` → A3; `:502`/`:503` → A15;
`:504`/`:505` → C16.

### 2.3 Rows no owner placement covers

"Placed" here means a row of §0 (build order) or a §0b row with an order position. Items 1 and 2 are the urgent ones.

1. **`:493` S179 KPI governance: in no list at all.** The row says it moved to group (b); it is not there (S7). This is the
   kind of omission the owner's 07:03 words forbid. Proposed (b) row text is in the table above.
2. `:386` and `:431`: DONE, but filed under OPEN (fix by moving, no placement needed).
3. Not placed, OPEN, no §0 or §0b link (each needs the owner's placement or an explicit "backlog, not scheduled"):
   - (d): `:380` D3.0-B; `:384` Step 3 floor; `:385` 26 GPUs; `:387` skip outputs; `:388` DEP-ABI-V2 audit;
     `:389` k_folds clamp; `:392` sklearn warnings; `:393` low-variance warning.
     `:381` is in the LL crosswalk (§0 `:63`), which explicitly gives it no place.
     `:382`, `:383` link to A5/B9, which are themselves "not placed".
   - (e): `:400`, `:401`, `:402`, `:403`, `:404`, `:405`, `:406`, `:407`, `:408`, `:409`, `:410`, `:412`, `:413`, `:414`.
     `:399` → C18 (not placed); `:411` → B36 (order (1)-(2)); `:415` → A15 (order (1)).
   - (f): `:421`, `:423`, `:424`, `:425`, `:426`, `:427`, `:428`, `:429`, `:430`, `:432`, `:433`, `:434`, `:435`, `:436`,
     `:437`, `:438`, `:439`, `:440`, `:441`, `:442`, `:443`, `:444`, `:445`, `:446`, `:448`, `:449`, `:450`.
     `:422` → B38 (order (3), development only); `:447` → item 7 / A1 (order (4)).
   - §4: `:494`, `:495`, `:496`, `:499`, `:500`, `:501`; `:502`, `:503` only through A15; `:504`, `:505` only through C16.
4. Placed: `:379` (three Step 0-6 runs, order (1)); `:390` (item 5); `:391` (§0 pos 1, refused); `:447` (item 7);
   `:498` (item 5); `:497` (A3, order (3)).

## 3. Stale anchors found on the way (for the next to-do pass)

`:379` `run_scorer_meta_optimizer.sh:87, :97` (converter gone; header `:1-13`); `:383` "no `F-PARITY` in any .py" (5 files
now); `:384` `:475-478` → `:903-904`; `:387` `window_optimizer_integration_final.py:140-151` (no longer skip code);
`:389` `:2026` → `:2184-2187`; `:406` 836 → 843 entries; `:423` `:656` → `:710`; `:432` `:1147`, `:1501` → `:1463`,
`:1840`; `:438` `:632-641` → `:733-744`; `:496` "config JSON is gitignored" (`watcher_policies.json` is tracked).

## 4. What this report does not settle

- `:430` `run_with_config` writes `[]`: function moved; not re-traced. UNVERIFIED.
- `:425`: whether the `07e018b` check is the full BACKLOG §8.2 guard is a review question, not decided here.
- `:493`: whether the grading link (`d1dfa3f`) built part of S179 (ranked unique artifact) was not checked.
- Host and rig rows (`:409`, `:412`-`:415`, `:500`-`:505`) need the owner or the powered fleet.
