# TODO recount 2026-12-07, slice C1: section 3 (d) and (e) of docs/TODO_CONSOLIDATED.md

Main `f2da380`. Range: `docs/TODO_CONSOLIDATED.md:518-558` (31 item rows: 14 in (d), 17 in (e)).
Read-only recount by task todoC1. No code changed; this file is the only file written.

## Prior record

1. **Searches run** (all on main `f2da380`, from the worktree root):
   - `git log --oneline` / `git log --format='%h %ad %s'` over the 25 newest commits; the last recheck
     of this range is s98s2 (2026-12-04), so the window checked is `e446987..f2da380`.
   - `git diff --stat e446987 f2da380 -- '*.py' '*.sh' '*.json' .gitignore` (which code files changed since
     the last recheck).
   - One `/bin/grep -rl` per subject (30 subject strings: "Step 2 on current", D3.0-B, per_seed_sieve_features,
     P0-A, P0-B, "< 46", "26 GPUs", skip_mean, DEP-ABI-V2, "n_train // 3000", Phase 3B, filterwarnings,
     Low-variance, accumulator/generations, D6.3, dataset_provenance, `[WATCHER][RETRY]`, gitignore:42,
     _RusageChildrenSampler, root-level watcher_agent, S110 root, FIFO, Post-run JSON, parity pass 2,
     SR-1 analog, rig-6600, watchdog, dashboard auto, run_status.json, quarantine) over
     `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
     docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.
   - `/bin/grep -n` of the same subjects inside `docs/TODO_CONSOLIDATED.md`, to find other rows (§0, §0b, §1,
     lists) that already record a subject in this range; each hit line was read.
   - Per row: the anchor's file:line on main, plus `git log -S` / `git log -- <file>` where the row names code.
2. **Records found that decide, schedule or record subjects in this range** (cited per row below):
   - TODO :97 (Step 0-6 test pass row): run06r1b 2026-12-05 and run06r2c 2026-12-06 ran Step 2 under WATCHER;
     `docs/drafts/item7_v1/RESULT_STEP0_6_RUN1_20261205.md` (landed `ccb1d75`), `docs/SESSION_CHANGELOG_20261206.md:100-112`.
   - TODO :114 (build order item 5, trees in parallel, NOT STARTED); TODO :652 (n_jobs history).
   - TODO :307 (C18, 2-hourly state backup; `.s172_accumulator/` added to it by owner rule 2026-12-02).
   - TODO :436-443 (the §-list copies of the (d) rows), :599, :608, :610, :612, :614 (source maps).
   - TODO :226 (B60, Telegram text; landed `ccb1d75`) — a different subject from the quarantine alert row.
3. **Labels:** every row below is `ALREADY RECORDED` (it is a row of the master list); this file only
   proposes status updates. No row here is `NEW` or `CHANGES A RULING`.
4. **Not searched:** the host state (`~/`, `/mnt/scratch`, `~/bin/tfm_state_backup.sh`), ser8 archives,
   the private repository `tfm-state-private`, project files not in the repository (`logs/` is git-ignored
   and was not read), the rigs, `~/dashboard_work`.

## Rows

| Row (line, first words) | Old status | New status | Evidence |
|---|---|---|---|
| :522 "Run Step 2 on current survivors" (REPAIRED 4135951) | OPEN, waits on FLEET | **PARTLY** (DONE for Step 1 sieve survivors under WATCHER; left: Step 2-6 on RANGE-MINER output via WATCHER, the row's "Blocks" cell). Waits on OWNER (launch is owner's, CLAUDE.md §1.3) | Run 1 (run06r1b, 2026-12-05): Step 2 under WATCHER, input bound to NPZ `42b9ef69…`, **100 of 100 trials accepted** (`docs/drafts/item7_v1/RESULT_STEP0_6_RUN1_20261205.md:153`, landed `ccb1d75`); first attempt run06r1 Step 2 exit 4 (`:51`, CT linger, B57). Run 2c (run06r2c, 2026-12-06): Steps 0-6 all PROCEED (`docs/SESSION_CHANGELOG_20261206.md:112`; TODO :97). Both runs used Step 1 window-optimizer survivors, not miner output. Repair still in place: `run_scorer_meta_optimizer.sh:1-13` |
| :523 "D3.0-B: convert_survivors_to_binary.py fabricates java_lcg" | OPEN, REVIEW | CURRENT (OPEN, REVIEW). Note new related row B106 (TODO :272, manual `--config-file` path still runs the converter) | `convert_survivors_to_binary.py:184` still `s.get('prng_type', s.get('prng_base', 'java_lcg'))`; last commit on the file `66f0425` (before 2026-12-04) |
| :524 "forward_matches / reverse_matches … Option A" (PARTLY 7cac105) | PARTLY, REVIEW | CURRENT (PARTLY, REVIEW) | Switch registered for `full_scoring_worker.py` only (`agents/registry/parameter_registry.py:472-483`, `7e9c5ff` 2026-11-25); `run_step3_full_scoring.sh` (WATCHER Step 3 route) has no `per_seed` flag (grep); no commit in `e446987..f2da380` touches the switch except test/draft docs (`c265d3c`, `1637ebe`); no off-vs-on measurement found in docs |
| :525 "P0-A: canonical 91-feature … manifests" (PARTLY 7cac105+7f4505a) | PARTLY, NONE | CURRENT (PARTLY, NONE) | No commit in `e446987..f2da380` touches `models/`, `survivor_scorer.py`, `full_scoring_worker.py` or `generate_step3_scoring_jobs.py`; static default list still at `survivor_scorer.py:869-875`. Duplicated-list removal not re-audited here (row already says UNVERIFIED) |
| :526 "P0-B: Step-3 semantic parity" (PARTLY 7cac105) | PARTLY, NONE | CURRENT (PARTLY, NONE) | Guard still `len(result[0]) < 3` (`generate_step3_scoring_jobs.py:95-100`, not an exact-metadata guard); `F-PARITY` in 5 .py files (grep), unchanged |
| :527 "Step-3 output validation floor is < 46" | OPEN, NONE | CURRENT (OPEN, NONE); **anchor moved** to `run_step3_full_scoring.sh:1082-1083` (ccb1d75 added 179 lines) | `if feature_count < 46:` at `run_step3_full_scoring.sh:1082` |
| :528 "full_scoring.json declares 26 GPUs" | OPEN, NONE | CURRENT (OPEN, NONE) | `agent_manifests/full_scoring.json:105-109` still `"max": 26, "default": 26`, "full cluster (26 GPUs)"; no commit on `agent_manifests/` since `e446987` |
| :529 "Skip-output work: … hit mask" | OPEN, NONE / REVIEW | CURRENT (OPEN) | `survivor_scorer.py:869-875` still default-fills `skip_entropy/mean/std/range/min/max`; `git log -S skip_mean e446987..f2da380` hits only Step 5 diagnostics text in `ccb1d75` |
| :530 "DEP-ABI-V2-NPZ-SEMANTICS: audit every consumer of offset" | OPEN, NONE | CURRENT (OPEN, NONE) | `docs/BACKLOG.md:453-456` unchanged ("RECORDED AS A DEPENDENCY"); 2026-12-05 audit closure `1637ebe` re-found "no audit doc"; no later commit adds one (`git log -S DEP-ABI e446987..f2da380` → `1637ebe` only) |
| :531 "k_folds deeper clamp max(3, n_train // 3000)" | OPEN, REVIEW | CURRENT (OPEN, REVIEW); **anchor moved** to `meta_prediction_optimizer_anti_overfit.py:2232-2234` (`ccb1d75` added 111 lines) | S124 guard `max(2, min(self.k_folds, _n_samples))` at `:2234`; grep `n_train // 3000` in the file returns nothing |
| :532 "Phase 3B: parallel tree trials" (build order item 5) | OPEN, OWNER (build order) | CURRENT (NOT STARTED, OWNER build order); **anchor moved** to `meta_prediction_optimizer_anti_overfit.py:1950-1956` | `n_jobs = 1` unless `self.model_type == "neural_net"` (`:1951-1953`); TODO :114 item 5 still "NOT STARTED" |
| :533 "Phase 3A vmap: k_folds scaling test and benchmark" | OPEN, FLEET | **SUPERSEDED** on the Step 5 side: old path refuses, LANDED `fcd2aeb` (TODO :77); the vmap work lives in the selfplay row TODO :485 (REVIEW). The row's pointer "row 119" is stale: TODO :119 is now the random-sampler row; the selfplay vmap row is :485 | `git log -1 fcd2aeb` ("Step 5: the old persistent-worker/vmap path refuses …, Beta X-STEP5-VMAP-GUARD R1-R3"); `tests/test_step5_old_vmap_guard.py` kept current in `ccb1d75` (R1-6 holdout fixture); TODO :485 |
| :534 "sklearn feature-name warnings in Step 5" | OPEN, NONE | CURRENT (OPEN, NONE) | `meta_prediction_optimizer_anti_overfit.py:52` imports `warnings`, no `warnings.filterwarnings` call in the file (grep). Whether the warning still fires was not run (no Step 5 run here) |
| :535 "Low-variance warning in the legacy converter ignores window size" | OPEN, REVIEW | CURRENT (OPEN, REVIEW); anchor moved to `convert_survivors_to_binary.py:194-195` | `if n > 0 and fwd_unique < max(3, n * 0.10):` (`:194`), no window-size term; file unchanged since `66f0425` |
| :541 "`.s172_accumulator/generations/` has no backup policy" | OPEN, OWNER | **SUPERSEDED** by row C18 (TODO :307): the owner's backup rules of 2026-12-02 add `.s172_accumulator/` to the 2-hourly state backup; what is left (script and units not on main) is C18's open item. Host backup itself not checked here | TODO :307 ("`.s172_accumulator/` added", `OWNER_RULING_state_backup_rules_20261202.txt`, s98p2 P-6); `docs/drafts/item6_v1/AUDIT_PASS2_FILES_20261204.md:41-42`, `:146` (F2: "the accumulator is now in the state backup") |
| :542 "D6.3: `.s172_checkpoint/<run_id>/` never pruned" | OPEN, REVIEW | CURRENT (OPEN, REVIEW) | No pruning code for `s172_checkpoint` in any non-test .py/.sh (grep for prune/rm/unlink/clean next to the name: none); `git diff e446987 f2da380` adds none |
| :543 "`dataset_provenance/*.json` never pruned" | OPEN, REVIEW | CURRENT (OPEN, REVIEW) | Same grep, none; `docs/BACKLOG.md:144-149` unchanged |
| :544 "Three `[WATCHER][RETRY]` lines still announce changes the step filter may drop" | OPEN, REVIEW | CURRENT (OPEN, REVIEW), **anchor and context changed**: lines now `agents/watcher_agent.py:3010`, `:3014`, `:3018`, text unchanged, but gated since land 1 to a neural_net graded model (`_nn_only`, R1-5(c), `:2990-3005`); retries are 0 (`watcher_policies.json:136`, owner 2026-12-05) so the lines do not fire now. The drop itself is row B79 (TODO :245, OPEN: retry settings never reach Step 5). Suggest the owner fold this row into B79 | `agents/watcher_agent.py:2990-3020` read; commits `1af34ab`, `d97d26a` (hand-landed WATCHER); `docs/BACKLOG.md:96-100` |
| :545 "`.gitignore:42` dead negation; stale NPZ negation removable" | OPEN, REVIEW | **PARTLY**: stale NPZ negation already removed in `7b10d2d` (2026-08-17; `.gitignore:75-78` records it). Left: `.gitignore:42` `!config_*.json        # Keep …` still dead | `.gitignore:42` read; `git check-ignore -v --no-index config_foo.json` → `.gitignore:41:*.json` (the negation does not apply); `git log -S` on the removal note → `7b10d2d` |
| :546 "`_RusageChildrenSampler` reads a process-lifetime high-water mark" | OPEN, REVIEW | CURRENT (OPEN, REVIEW) | `tests/test_s172_phase5_d5_process_sharded.py:2107-2119` unchanged (`RUSAGE_CHILDREN).ru_maxrss` at `:2119`); last commit on file `e0513ba` |
| :547 "Stale root-level `watcher_agent.py` (72,042 B)" | OPEN, REVIEW | CURRENT (OPEN, REVIEW; standing ruling: leave alone) | `watcher_agent.py` is 72042 B; last commit `f83dd8e` |
| :548 "Root directory clutter (S110 root cleanup)" | OPEN, REVIEW | CURRENT (OPEN, REVIEW) | `ls \| wc -l` = 843 in a clean worktree of `f2da380` (806 tracked root files by `git ls-files`); same count as the row |
| :549 "`results/` FIFO pruning and post-run hook" | OPEN, REVIEW | CURRENT (OPEN, REVIEW); **anchor moved** to `docs/TODO_MASTER_S145.md:152` (every TODO_MASTER file gained a 2-line SUPERSEDED header in `5fe26c7`) | `TODO_MASTER_S145.md:152` "Results/ FIFO cleanup automation — WATCHER post-run hook"; no results/ retention code in `e446987..f2da380` (the new `rmtree` calls are temp/staging dirs) |
| :550 "Post-run JSON cleanup" | OPEN, REVIEW | CURRENT (OPEN, REVIEW); **anchor moved** to `docs/TODO_MASTER_S170.md:94-95` (`:92-93` is now another item) | `TODO_MASTER_S170.md:94` "### 7. Post-run JSON cleanup" |
| :551 "Fallback parity pass 2 …; pytest 9.1.1 not in a committed env artifact" | OPEN, OWNER | CURRENT (OPEN, OWNER) | Only pass 1 on main (`docs/FALLBACK_PARITY_PASS1_20260815.md`); `git ls-files` has no requirements file; `docs/FALLBACK_PARITY_PASS1_20260815_pipfreeze.txt` has no `pytest` line; no `requirements*` commit since `e446987` |
| :552 "SR-1 analog for the pinned-executable-source vs live-helper coupling hazard" | OPEN, REVIEW | CURRENT (OPEN, REVIEW) | `git log -S SR-1 e446987..f2da380` → only `1637ebe` (audit doc); no SR-1 analog in CLAUDE.md or AGENTS.md (grep) |
| :553 "ROCm prelude hostname guard is dead on every live rig" | OPEN, REVIEW | CURRENT (OPEN, REVIEW) | `sieve_filter.py:26` still `if HOST in ("rig-6600", "rig-6600b", "rig-6600c"):`; last commit on file `390c285` |
| :554 "Node watchdog / auto-restart layer" | OPEN, OWNER | CURRENT (OPEN, OWNER) | No watchdog/auto-restart code added in `e446987..f2da380` (grep of the added lines and of commit subjects) |
| :555 "Web dashboard auto-start with WATCHER" | OPEN, OWNER | CURRENT (OPEN, OWNER); **note text out of date**: the two Phase A documents are now on main (`docs/drafts/dashboard_v1/DESIGN_DASHBOARD_MINER_v1.md`, `CCODE_BRIEF_DASHBOARD_MINER_INTEGRATION_v1_0.md`, landed `1637ebe`; TODO :160 A24). **Anchor moved** to `docs/TODO_MASTER_S163KARG.md:51-52` | `agents/watcher_agent.py` has no `web_dashboard` reference (grep), so auto-start is not built |
| :556 "`run_status.json` push or status endpoint" | OPEN, OWNER | CURRENT (OPEN, OWNER); **anchor moved** to `docs/TODO_MASTER_S163KARG.md:80-82` | No `run_status` code added since `e446987` (grep of added lines) |
| :557 "Telegram alert on worker quarantine / rig reboot" | OPEN, REVIEW | CURRENT (OPEN, REVIEW). Not closed by B60 (TODO :226, WATCHER step texts, LANDED `ccb1d75`) or B108 (TODO :274, test stub): neither sends a quarantine alert | No Telegram call in `persistent_worker_coordinator.py` or `miner/` (grep `telegram`: only `agents/watcher_agent.py`); `agents/watcher_agent.py` has no `quarantin` (grep); `execution_set.py:17` still "boot notify … Telegram-only" |

### Range-wide note

Every `docs/TODO_MASTER_*.md` file gained a two-line SUPERSEDED header in `5fe26c7` (2026-12-04, after the
s98s2 recheck), so every TM anchor in this range is now 2 lines low: :533 (`TODO_MASTER_S145.md:130` → `:132`),
:549 (`:150` → `:152`), :550 (`TODO_MASTER_S170.md:92-93` → `:94-95`), :555 (`TODO_MASTER_S163KARG.md:49-51` →
`:51-52`), :556 (`:78-80` → `:80-82`). Code anchors that moved because land 1 grew the file: :527, :531, :532
(`ccb1d75`), :544 (`1af34ab`, `d97d26a`, hand-landed WATCHER). :535's file is unchanged; the new anchor
`:194-195` only points at the exact condition inside the old `:189-193` block.

## Counts for this range (31 item rows)

Waits-on as written in the row; a row naming two is counted under the first that blocks it (:529 under NONE,
the hit-mask question). :522's cell says REVIEW but its status note says "now waits on FLEET": counted FLEET.

| | Before (main `f2da380`) | After (proposed) |
|---|---|---|
| OPEN or PARTLY, waits on FLEET | 2 (:522, :533) | 0 |
| OPEN or PARTLY, waits on OWNER | 6 (:532, :541, :551, :554, :555, :556) | 6 (:522, :532, :551, :554, :555, :556) |
| OPEN or PARTLY, waits on REVIEW | 16 (:523, :524, :531, :535, :542-:550, :552, :553, :557) | 16 (same rows; :545 now PARTLY) |
| OPEN or PARTLY, waits on NONE | 7 (:525-:530, :534) | 7 (same rows) |
| DONE / LANDED | 0 | 0 (the done parts of :522 and :545 are carried as PARTLY) |
| SUPERSEDED | 0 | 2 (:533 by `fcd2aeb` + TODO :485; :541 by C18, TODO :307) |
| UNKNOWN | 0 | 0 |
| Total | 31 | 31 |

Status changes proposed: 4 (:522 OPEN→PARTLY, :533 →SUPERSEDED, :541 →SUPERSEDED, :545 OPEN→PARTLY).
Text or anchor corrections on rows that stay open: :527, :531, :532, :535, :544, :549, :550, :555, :556, and the
stale "row 119" pointer in :533. CURRENT with no change: :523, :524, :525, :526, :528, :529, :530, :534, :542,
:543, :546, :547, :548, :551, :552, :553, :554, :557.
