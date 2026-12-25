# X-M1-ITEM54 · R1 · GEMINI REVIEW

Filed by `scripts/gemini_relay.py` from Gemini's answer, unedited below the line. Not binding; holds nothing (owner ruling, 2026-11-26).

- Reviewer: Gemini `gemini-4-hydrogen-xhigh`, Antigravity CLI, mode `plan`, read-only on a copy
- Date: 2026-12-24 14:03 PST
- Request: `docs/exchange/to_gemini/X-M1-ITEM54_R1_ALPHA_REVIEW_REQUEST_practice_loop.md` (sha256 `43210c4aff12056285b8700a954c399677c9cc829240aec8c68a3e4b14a414e9`)
- Copy reviewed: working tree at HEAD `e2219096c9e1f5b960b53daab9c188436b73d878` with 9 uncommitted or untracked entries, 4836 files; left out: `docs/exchange/from_beta/`, `docs/exchange/from_gemini/`, `docs/exchange/LEDGER.md`, `docs/exchange/DEFERRED.md`, `docs/exchange/GEMINI_LEDGER.md`
- Owner approval (from the request): Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- Run: conversation `5ac7132d-f42b-459c-9b3e-b2de7fdaed04`, 1212 s, tokens 1581318, commands run 48, denied actions 0
- Copy changed during the run: no

---

| Question | Position | Severity |
|---|---|---|
| Q1 | OBJECTION | LIVE — On `--approve-loop`, `watcher_agent.py` binds `halt_file` and `KillSwitch` to `/tmp/agent_halt` and initializes `LLMRouter` by default before checking the practice marker, and `main_entry` does not constrain `REPO_ROOT`, so running via the main checkout script from `cwd=<workspace>` can write into the main checkout's `dataset_provenance/`. |
| Q2 | SUGGESTION | — |
| Q3 | OBJECTION | LIVE — Pre-writing the durable grade in `grade_candidate` makes Chapter 13 see `counted_due_new=False` on every post-genesis draw, causing `chapter_13_orchestrator.py` to skip trigger evaluation and emit `outcome="no_counted_grade"` for `GRADED_HIT` and `GRADED_MISS` while `check_grade` accepts it via `reused`. |
| Q4 | SUGGESTION | — |
| Q5 | SUGGESTION | — |
| Q6 | NEEDS EVIDENCE | — |

---

### Q1 — Can a practice run read or write a real path?

During `setup`, `run`, `_learn`, and candidate grading (`grade_candidate`), practice data, ledger, stage, and grade paths are isolated to the practice workspace (`out`) and private directory (`private`):
- `scripts/practice/run_practice_loop.py:34-81` (`checked_path`, `protected`, `check_tree`) reject `..` components, path aliases, symlinks, non-regular files, wrong ownership/group-world write bits, and hardlinks (`st_nlink != 1` except two-link files directly in the practice stream directory during recovery).
- `scripts/practice/run_practice_loop.py:124-127` (`private_paths`) keeps `private` disjoint from both `out` and the repository checkout.
- `scripts/practice/run_practice_loop.py:293-322` (`receivers`) and `agents/watcher_loop.py:1273-1296` (`LoopRunner.start`) bind the marker, watch pointer (`<out>/data/practice/<stream_id>/daily3_current.json`), grades ledger, and checkpoint paths inside `out`, rejecting `gate_settings` and `max_cycles != 1`. Note `agents/watcher_loop.py:1309` also redirects `cfg.progress_file` into `<ws.runs_dir>/cluster_progress.json`.
- `scripts/practice/run_practice_loop.py:332-364` (`launch_learner`, `learner`) run `_learn` in `cwd=out` with a stripped environment (`PATH`, `PYTHONDONTWRITEBYTECODE`, `*_VISIBLE_DEVICES` only), using `WatcherConfig(use_llm=False, halt_file=str(out / "STOP"))` (`:361`), and `grade_candidate` (`:501-508`) runs inside `cwd(out)` with all four K2 paths pointing under `<out>/data/practice/<stream_id>/`. Note that during `setup` (`:151, 210-236, 241-247, 286-290`), caller-supplied `--spec`, `--scored`, `--sidecar`, `--model`, `--checkpoint-proof`, and the checkout clone/3-file overlay are intentionally read from caller/repo paths, while `--loop-replay-approval-fixture` (`:336`) is read once and pinned inside the cycle folder (`agents/watcher_loop.py:1636-1639`).

Recorded status (not new findings): `docs/drafts/item54_gemini_r1_20261224/ATTACK_l080a.md:59-62, 270` already records `GAP 4` (learner can read `--private` from its parent process cmdline) and `GAP 6` (practice watches `<workspace>/STOP`, approval watches `/tmp/agent_halt`).

**Defects on the `--approve-loop` path (`agents/watcher_loop.py:2352-2364`, `agents/watcher_agent.py:481`):**

1. **Shared `/tmp/agent_halt` binding and read (`KillSwitch` + `_halted`), extending GAP 6:**
   - **What goes wrong:** `agents/watcher_agent.py:5365-5384` instantiates `WatcherAgent(config)` with default `halt_file="/tmp/agent_halt"` (`:481`) and binds `self.kill_switch = KillSwitch(halt_file_path=self.config.halt_file, ...)` (`:1592`) before `main_entry` checks `"practice" in ws.marker` (`agents/watcher_loop.py:2355`). Unlike `learner()` (`scripts/practice/run_practice_loop.py:361`), `main_entry` (`agents/watcher_loop.py:2355-2364`) never rejects `/tmp/agent_halt` or rebinds `watcher.config.halt_file` / `watcher.kill_switch.halt_file_path` to `<ws>/STOP`. Consequently `run_steps` -> `self._halted()` (`agents/watcher_loop.py:1312-1315, 1797`) reads `/tmp/agent_halt`, turning an approved practice cycle into permanent `STOPPED` `"step_failed"` (`agents/watcher_loop.py:1510`) whenever `/tmp/agent_halt` exists from a real pipeline, while `<ws>/STOP` is ignored.
   - **Concrete input:** Create `/tmp/agent_halt` on the host, then run `python3 -m agents.watcher_agent --approve-loop <cycle_id> --request-id <req_id>` from `cwd=<practice_ws>` on a pending practice approval cycle.
   - **Confidence:** high.
   - **Smallest fix:** In `agents/watcher_loop.py` inside `main_entry` when `"practice" in ws.marker`, require/override both `watcher.config.halt_file` and `watcher.kill_switch.halt_file_path` to `os.path.join(ws.root, "STOP")` (or refuse approval if `cfg.halt_file` points outside `ws.root`).

2. **`LLMRouter` initialized with `use_llm=True` against host config/server before workspace validation (NEW):**
   - **What goes wrong:** `agents/watcher_agent.py:5367` sets `use_llm=not args.no_llm`, so omitting `--no-llm` (the form used in `tests/test_practice_loop_item54.py:553, 742`) constructs `WatcherAgent(config)` at `:5384` with `use_llm=True`. Before `main_entry` (`:5397`) ever loads `loop_workspace.json`, `WatcherAgent.__init__` (`:1608-1610`) calls `get_router()` (`llm_services/llm_router.py:66-85`), opening `llm_services/llm_server_config.json`, configuring `primary_endpoint` against host `http://localhost:8080/completion`, and creating/writing `logs/llm/llm_router.log`.
   - **Concrete input:** Run `python3 -m agents.watcher_agent --approve-loop <cycle_id> --request-id <req_id>` inside `<practice_ws>` without `--no-llm`.
   - **Confidence:** high.
   - **Smallest fix:** When `loop_mode_requested(args)` (or specifically `--approve-loop`/`--reject-loop`) is selected in `agents/watcher_agent.py`, disable LLM initialization before constructing `WatcherAgent`, or construct `WatcherAgent` after `main_entry` checks `ws.marker` and require `use_llm=False` for practice workspaces.

3. **`REPO_ROOT` unchecked against `ws.root` on `--approve-loop` (NEW):**
   - **What goes wrong:** `LoopRunner._approval_preamble` (`agents/watcher_loop.py:2174`) checks only `_real(os.getcwd()) != ctx["workspace"]`. However, `agents/watcher_agent.py:547` sets `REPO_ROOT` from `__file__` (the script's own directory), not `os.getcwd()`. If the operator executes the main repository's `agents/watcher_agent.py` with `cwd=<practice_ws>`, `REPO_ROOT` remains the main checkout, so `run_step` resolves `agent_manifests/`, `daily3.json`, `distributed_config.json`, and `write_run_provenance` (`agents/watcher_agent.py:1318, 1350, 2452, 2838`; `miner/dataset_authority.py:1553`) against the main checkout and writes `<main_repo>/dataset_provenance/watcher_step*.json`.
   - **Concrete input:** From `cwd=<practice_ws>`, run `python3 <main_repo>/agents/watcher_agent.py --approve-loop <cycle_id> --request-id <req_id>` on an approved Step 3/5 practice cycle whose step runs with `run_step`.
   - **Confidence:** high.
   - **Smallest fix:** In `agents/watcher_loop.py` inside `LoopRunner.start` / `_approval_preamble` when `"practice" in self.ws.marker`, verify that `os.path.realpath(watcher_agent.__file__)` (or `REPO_ROOT`) and the loaded `agents.watcher_loop.__file__` resolve inside `self.ws.root`.

---

### Q2 — Can real draws enter a practice workspace?

Raw real draws **cannot** enter the practice draw stream or dataset pointers, because:
- `generate()` (`scripts/practice/run_practice_loop.py:151-155, 180-185`) enforces `cal["source"] == "synthetic"`, `cal["path"] is None`, `set(cal["sessions"]) == {"midday", "evening"}`, contiguous next-draw keys, and `holdout >= 1` (`daily3_file` is refused).
- `cmd_create` (`scripts/practice/run_practice_loop.py:286-290`; `scripts/make_loop_workspace.py:208`) runs `git clone --no-hardlinks` without `--overlay-uncommitted`; real `daily3*.json`, `predictions/`, and `dataset_provisioning.json` are excluded by `.gitignore:36-41, 198-200` (`data/daily3*` / `daily3*.json` are not tracked in the repo).
- `cmd_import_checkpoint` and `cmd_publish` (`scripts/make_loop_workspace.py:316-320, 454-465`) refuse `"practice"` markers once setup completes, and runtime `do_stage` (`scripts/practice/run_practice_loop.py:579`) reads only `vault:<private>/data/practice_vault/<stream_id>_CONTAINS_UNSEEN.json` with successor/prefix checks (`:573-595`).

**What can still enter or drift (SUGGESTION):**
- **Caller-supplied initial checkpoint (`--scored`, `--sidecar`, `--model`, `--checkpoint-proof`):** At `scripts/practice/run_practice_loop.py:210-214`, `proof` checks only that its 4 digests match `prefix` and the 3 caller-supplied files. Neither `setup()` (`:210-236`) nor `cmd_import_checkpoint` (`scripts/make_loop_workspace.py:322-358`) checks that `scored` or `best_model.*` originated from `prefix` or synthetic draws (e.g., `sidecar["data_context"]["training_input"]` carries only `schema`, `file_sha256`, `rows`). Real-run scored survivors, ranking models, and sidecar metadata can therefore be imported into `<out>/loop_runs/checkpoint_import/` as the initial population (contrary to `docs/NOTE_TEST_LOTTERIES_AND_SEPARATION_20261127.md:52`, though raw real draws still do not enter `daily3_current.json`).
- **Vault digest absent from `private/binding.json`:** `setup` (`scripts/practice/run_practice_loop.py:273-274`) records only `workspace` and `marker_sha256` (`total_records`, `genesis_sha256`) in `private/binding.json`, not `vault` sha256, so post-setup replacement of the vault file by the same OS user is checked only for row count / prefix / key continuity at `advance()` (`:573-595`).
- **Concrete input:** Pass `--scored`, `--sidecar`, and `--model` from a real CA Step 5 run together with a `checkpoint-proof` JSON hashing `prefix` and those three real files to `run_practice_loop.py setup`.
- **Confidence:** high.
- **Smallest fix:** Record `vault_sha256` in `private/binding.json` and verify it in `run()`, and either require `sidecar` / `scored` provenance to name synthetic/`prefix` origins (or an explicit config flag acknowledging a seed-population-only external bootstrap while rejecting paths under the main checkout's `models/`, `results/`, `predictions/`).

---

### Q3 — Can a practice result be taken for a real one?

**Readers and identifying fields:**
- `scripts/practice/run_practice_loop.py` and `agents/watcher_loop.py`: read `loop_workspace.json`, `daily3_current.json`, `sealed_pools.jsonl`, receipts, `pool_grades.jsonl`, `release_record.jsonl`, `outcome_known.jsonl`, `training_checkpoint.json`, and `cycle.json`. They tell practice from real/replay via `marker["practice"]["schema"] == "tfm.practice_loop.v1"` (`scripts/practice/run_practice_loop.py:250, 297`), `lineage_id == "practice-<stream_id>-L001"` (`:249, 327`), `watch_pointer` under `<ws>/data/practice/<stream_id>/` (`agents/watcher_loop.py:1286-1290`), `practice_request` binding (`:1277-1296`), and `practice_pregrade` (`:365-400`) matching `release_record.jsonl` (`stream_id`, `sha256`, `version_id`, `lineage_id`, `candidate_pointer_sha256`, `primary_arm`, `keys`, `grade_refs`).
- `scripts/stage_release.py:128, 227-232`: reads pointers and ledgers in `<ws>/data/practice/<stream_id>/`; accepts only `practice-<stream_id>-L<nnn>` lineage (never `REAL_LINEAGE_RE`).
- `chapter_13_orchestrator.py` and `chapter_13_diagnostics.py:216-241`: read explicit K2 paths (`--dataset-pointer`, `--sealed-ledger`, `--pool-grades`, `--outcome-known-log`); `outcome_known.jsonl` carries `"source": "practice:<stream_id>"` (`scripts/stage_release.py:518`).
- `scripts/make_loop_workspace.py:317-320, 456-457`: reads `loop_workspace.json` and refuses `"practice"` outside `setup`.
- `agents/walk_forward_gate_apply.py:602`: reads `training_checkpoint.json` only under `--loop-gate-settings`, refused on practice by `agents/watcher_loop.py:1277`.
- `daily3_scraper.py:51-53`, `scripts/outcome_known_backfill.py:372-374`, `utils/dataset_release.py:58, 404`: read `predictions/...` in their own roots (`REAL_LINEAGE_RE` vs `practice-*`).
- `scripts/diagnostics/e2e_grader.py:88-90`: standalone grader (noted at `:5` as an uncommitted/unreviewed draft) reads `sealed_pools.jsonl` and dataset JSON directly, without reading `loop_workspace.json` or `cycle.json`.

**Two gaps under Q3:**

1. **Grade reuse breaks Chapter 13 trigger evaluation and records `no_counted_grade` on every post-genesis draw (LIVE defect, `agents/watcher_loop.py:365-400, 1066-1075`):**
   - **What goes wrong:** `grade_candidate` (`scripts/practice/run_practice_loop.py:501-508, 611`) calls `load_sealed_grading(..., write_grades=True)` against `daily3_candidate.json` *before* `k3.do_release`. On the next draw cycle, `LoopRunner.grade()` (`agents/watcher_loop.py:1709`) executes `chapter_13_orchestrator.py --once --pool-source sealed ...`. Because the durable grade for that released version already exists in `pool_grades.jsonl`, `chapter_13_diagnostics.py:397, 405` sets `newly_written=False` and `counted_due_new=False`. Then `chapter_13_orchestrator.py:521-532` sees `_sealed_cycle and not _sg.get("counted_due_new")` and exits before Step 2 (`evaluate_triggers`, `increment_run_counter`, `c13_request_audit_only.json`), returning `outcome="no_counted_grade"` and `triggers={"skipped": True, ...}`. `check_grade` (`agents/watcher_loop.py:1066-1075`) accepts this via `reused = pregrade is not None and pregrade.get("state") == dg.get("state")`, bypassing `counted_due_new is True` (`:1074`) and leaving `c13_result.json`, `grade_check.json`, and `decision.json["c13_outcome"]` reporting `"no_counted_grade"` with Chapter 13 triggers permanently suppressed (despite `PRACTICE_AUDIT_REQUIRED` at `agents/watcher_loop.py:2076`).
   - **Concrete input:** Any `run_practice_loop.py run` with `--holdout 2` (or more) where draw 1 seals and releases as `GRADED_HIT` or `GRADED_MISS`: cycle 2 writes `c13_result.json` with `outcome="no_counted_grade"` and `steps.triggers.skipped=True`.
   - **Confidence:** high.
   - **Smallest fix:** Give `chapter_13_orchestrator.py` (when `--approval-requests audit_only` and a verified pre-released practice grade is supplied/detected) an explicit opt-in mode that evaluates Step 2 audit-only triggers once on an already-written due `GRADED_HIT`/`GRADED_MISS` grade without re-writing grades, or do not skip `audit_only` trigger evaluation on a reused practice grade while requiring `check_grade` to reject unexpected `no_counted_grade` outcomes on `GRADED_HIT`/`GRADED_MISS`.

2. **Detached `sealed_pools.jsonl` / `pool_grades.jsonl` / version files and `cycle.json["labels"]` lack an in-record practice marker:**
   - **What goes wrong:** `verify_seal` (`scripts/practice/run_practice_loop.py:423`) checks `PC._check_shape(record, "live")`, `PC.build_pool_record` (`pool_contract.py:345-371`) and `prediction_generator.py:1767-1792` emit `tfm.e2e.pool.v1` with `dataset_version_id` in `daily3-<UTC>Z-<sha12>` format and no `practice` or `dataset_lineage_id` field, and `agents/watcher_loop.py:1641-1645` gives pinned practice cycles `labels = ["DEVELOPMENT_DATA"]` (identical to pinned replay, with no `"PRACTICE_DATA"` label). If a practice `sealed_pools.jsonl` and dataset version file are detached from the workspace and fed directly to `scripts/diagnostics/e2e_grader.py` without `--mode development`, `e2e_grader.py:88` defaults to `--mode counted`.
   - **Concrete input:** Pass a practice `sealed_pools.jsonl` and released `daily3-*.json` file from `<ws>/data/practice/<id>/` to `scripts/diagnostics/e2e_grader.py` without passing `--mode development` or a `"mode": "development"` grade block.
   - **Confidence:** medium (mitigated today because `e2e_grader.py:5` is a draft not wired into the loop and inside `<ws>` all filenames/pointers/markers carry `practice`).
   - **Smallest fix:** Add `"PRACTICE_DATA"` to `cycle.json["labels"]` when `"practice" in self.ws.marker` (and/or teach `e2e_grader.py` or a practice wrapper to refuse `daily3_current.json`/datasets carrying `practice-*` lineage unless `--mode development` is explicitly set).

---

### Q4 — What happens at a kill between two writes?

Across the phase writes and external calls in `advance()` and `recover_stage_link()`:
- **At `scripts/practice/run_practice_loop.py:546` (`phase="learning"`):** atomic `write_json_atomic` leaves either no/old phase or `"learning"`; next start re-enters `advance()` from `"learning"`, re-checks `cycle_for(ws, request, arm)`, and resumes `LoopRunner`. If killed inside `LoopRunner`, main `reconcile` (`agents/watcher_loop.py:1360-1470`) prevents double seals and handles `UNSEALED` (`resume`, `"run"`), `SEALED*` (completes `cycle.json` after `decision_unbound` + `readback(recovering=True)` at `agents/watcher_loop.py:1447-1454, 2033-2046`), or stops on `CHILD_UNKNOWN`/`PARTIAL_SEAL`/`grade_without_decision` (note on genesis `exp["kind"] == "none"`, `practice_pregrade` returns `None`, so a kill after Chapter 13 appends genesis `ERROR_MISSING` and before `c13_result.json` stops at `grade_without_decision` without losing a draw).
- **At `:569` (`phase="sealed"`):** written atomically after `verify_seal`; kill before `:569` resumes at `"learning"` -> `cycle_for` finds the sealed cycle, verifies seal, and writes `"sealed"`.
- **At `:579` (`k3.do_stage(args)`):**
  - Kill before `os.link(tmp, final)` (`scripts/stage_release.py:392`): `outcome_known_intake` adopts any open intent on retry keeping earliest `t_req`; no candidate exists, so retry re-runs `do_stage`.
  - **Kill between `os.link(tmp, final)` and `os.unlink(tmp)` (`scripts/stage_release.py:392-394`):** `receivers()` collects the 2-link pair and calls `recover_stage_link()` (`scripts/practice/run_practice_loop.py:433-498`), which verifies `len(links) == 2`, exact `STRICT_VERSION_FILE_RE` + `.{final.name}.{pid}.part` regex, `checked_path(..., links=2)`, `samefile`, `phase["state"] == "sealed"`, request/predecessor, `final != cur.path`, `cycle_for` + `verify_seal`, `outcome_known` journal PID/timestamps, and exact `vault` next-row JSON bytes + filename sha12 before unlinking `tmp` (`:497`) and calling `PC._fsync_dir_strict(final)`. **It cannot unlink `final` or any foreign/tampered file**; `do_stage` then creates a fresh candidate cleanly (leaving the recovered `daily3-*.json` file unused — already recorded as `NIT 1`).
  - Kill after candidate pointer swap (`_replace_file(p["candidate"], ...)`) before `:602` (`phase="staged"`): retry sees `phase["state"] == "sealed"` and `candidate.sha256 != cur.sha256`, skips `:579` (`do_stage`), re-runs candidate checks (`:583-599`), and writes `"staged"` at `:602`.
- **At `:602` (`phase="staged"`) / `:611` (`grade_candidate`) / `:624` (`phase="graded"`):** kill before durable grade -> `grade_candidate` runs on retry; kill after durable settled grade before `:624` -> `:610-611` sees settled grade (`not None` and `!= ERROR_SEAL_UNPROVEN`), **skips `grade_candidate` (never graded twice)**, writes `"graded"` at `:624`, and proceeds to `:625`.
- **At `:624-625` (`phase="graded"`, `k3.do_release`) / `:638` (`phase="released"` or `"stopped"`):** kill after `k3.do_release` writes `"releasing"` and swaps `daily3_current.json`, before `"released"` (`scripts/stage_release.py:768`) or before `:638` -> `:604` allows `cur.sha256 == candidate.sha256` when `phase["state"] == "graded"`, skips `grade_candidate`, and re-runs `k3.do_release` (`:625`), which calls `_reconcile_release_record(p, cur)` (`scripts/stage_release.py:692-704`) to emit one `"released"` line if absent (or no-ops if present), then writes `"released"` (or `"stopped"`) at `:638`.

**Summary:** No draw is lost, graded twice, or released ungraded, and `recover_stage_link` cannot remove any file it should not. Recorded status: `ATTACK_l080a.md:28-35` (`GAP 1`) already documents that a kill during `chapter_13_triggers.py:102` (`write_json_once`) leaves a 2-link file in `loop_runs/<cyc>/` refusing restarts until manual cleanup.

**Defect in `recover_stage_link()` (`scripts/practice/run_practice_loop.py:468-473`):**
- **What goes wrong:** `closed, tail = PC._jsonl_closed_lines(paths["known"])` followed by `records = [json.loads(line) for _, line in closed[-3:]]` (`:469`) assumes the last 3 closed lines of `outcome_known.jsonl` are valid JSON. However, `pool_contract.py:422` (`close_open_tail`) appends `TORN_CLOSER = b"#TORN-TAIL-CLOSED\n"` (`pool_contract.py:98`), which is intentionally invalid JSON. If an intake crash leaves a torn `DONE` line after cleanly appending the key line, the retry's `_append_meta_line` writes `TORN_CLOSER`, `INTENT`, `append_outcome_known` sees `new = []` (`pool_contract.py:680-683`) so appends no key line, and `_append_meta_line` writes `DONE` — putting only 2 JSON lines after `TORN_CLOSER`. A stage-link kill then permanently fails in `recover_stage_link` with `json.JSONDecodeError` (`ValueError` -> `REFUSED`).
- **Concrete input:** Crash `outcome_known_intake` mid-`DONE` line after writing the key line; retry `k3.do_stage` (which closes the torn tail with `#TORN-TAIL-CLOSED\n`, writes 1 `INTENT` + 1 `DONE`, then links `.part` -> `final`), kill between `os.link` and `os.unlink`, and restart `run_practice_loop.py run`.
- **Confidence:** high.
- **Smallest fix:** In `recover_stage_link()` (`scripts/practice/run_practice_loop.py:468-476`), parse closed lines with a `json.loads` exception handler that skips non-JSON / `TORN_CLOSER` lines (matching `PC.OutcomeKnown` and `PC.open_intake_intents`) and locate the latest matching `DONE` and `INTENT` records among parsed entries.

---

### Q5 — Does anything change for an ordinary or replay run?

**Production behavior for ordinary `--run-pipeline` and ordinary `--loop` replay runs is unchanged:**
- In `agents/watcher_loop.py`, `practice_request` defaults to `None` (`:1196`) and `main_entry` sets it only when `"practice" in ws.marker` (`:2355`). All practice checks in `practice_pregrade` (`:365-400`), `checkpoint_from_step5` (`:925-933`), `check_grade` (`:1066-1075`), `start` (`:1276-1296`), `_freeze` (`:1325-1334`), `reconcile` (`:1404`), `_reconcile_seal` (`:1447-1454`), `_reconcile_approval` (`:1488-1495, 1510`), `pin` (`:1667-1670`), `grade` (`:1710-1712`), `run_steps` (`:1805-1843`), `readback` (`:2019, 2033-2046, 2240`), `run` (`:2076`), `_advance` (`:2141-2145`), and `_approval_preamble` (`:2195-2197`) are gated on `"practice"` or `self.practice_request`, and `labels` (`:1641-1645`) restores main's `step1`/`pinned` behavior. If a corrupted replay marker includes `"practice"`, `start()` refuses with `PRACTICE_REQUEST_REQUIRED`.
- In `scripts/make_loop_workspace.py`, `cmd_create(..., *, prepare_practice=None)` (`:195, 275, 294-297`), `cmd_import_checkpoint(..., *, practice_setup=False)` (`:316-321`), `_workspace_pool_contract(..., *, bootstrap=False)` (`:409-422`), and `cmd_publish(..., *, practice_marker=None)` (`:454-466`) keep identical behavior whenever those practice-only keyword arguments are omitted (all CLI invocations).

**Defect in `tests/test_practice_streams.py:825-852, 923` (SUGGESTION):**
- Recorded status: `ATTACK_l080a.md:72` already records `NIT 6` that `git grep` at `:830` narrowed the scanned paths from `"."` to `*.py *.sh agent_manifests configs`.
- **New defects in that gate:**
  1. Line `:833` leaves a nonexistent path exclusion `:!inputs_launcher/attack/test_attack_l017a_item54.py`.
  2. The AST scan of `run_practice_loop.py` (`:836-851`) checks only `ast.Import`/`ast.ImportFrom` and `ast.Name` (`load_generator`, `generate`); it misses dynamic imports such as `importlib.import_module("scripts.practice.practice_streams")` or `exec(...)`. (Also `MUTANTS` contains no mutant exercising `test_opt_in_no_importer`.)
  3. `test_default_path_unchanged` (`:923`) leaves `PINNED_BASE = "f66b534"` (`:855`) and `EXPECTED_LANDING` at the 4 `s90a` files (`:859-862`) while adding `"scripts/practice/run_practice_loop.py"` to an exclusion filter, so it no longer tests whether files added under `scripts/practice/` belong to `EXPECTED_LANDING`.
- **Concrete input:** Add a caller referencing `practice_streams` in a `.service`/`.toml`/`.yaml` file outside `configs/` and `agent_manifests/`, or call `importlib.import_module("scripts.practice.practice_streams")` outside `generate()`, and run `test_opt_in_no_importer` — both pass `[A-OPTIN]`.
- **Confidence:** high.
- **Smallest fix:** Remove the nonexistent `:!inputs_launcher/...` pathspec at `tests/test_practice_streams.py:833`, restore `-- .` (with explicit exclusions) in `test_opt_in_no_importer`, check `load_generator` AST directly rather than only `ast.Import`/`ast.Name`, and update `EXPECTED_LANDING` / additive checks intentionally when item 54 lands.

---

### Q6 — What must a landing proof run?

No test has been run on `4128f4f` or base `e2219096c9e1f5b960b53daab9c188436b73d878` (`docs/exchange/to_gemini/X-M1-ITEM54_R1_ALPHA_REVIEW_REQUEST_practice_loop.md:36`), and `l080a` (`ATTACK_l080a.md` on `d563a51`) ran only 7 files.

Per `CLAUDE.md:425-434` and `docs/PROOF_CORE_LIST.md:17-30`, the landing gate must run in `NEW` (using all cores, compared against cached `BASE`, with `scripts/todo_landing_check.py` and git/docs-reading suites like `tests/test_practice_streams.py` always run live in `NEW`; `test_ch14_diag_land_defaults.py` is **not** required because neither Step 5 nor the landing defaults path changed). Based on a full search across `tests/` and root `test_*.py` for the 5 changed paths (`watcher_loop`, `make_loop_workspace`, `run_practice_loop`, `test_practice_loop_item54`, `test_practice_streams`), the required set is **32 suites**:

1. **Added / changed test files (2):**
   - `tests/test_practice_loop_item54.py`
   - `tests/test_practice_streams.py` (note: pytest runs its 33 `@gate` functions, whereas script mode `--mutants` exercises its 62 `MUTANTS`)
2. **Existing test files importing or naming a changed path (17, overlapping `docs/PROOF_CORE_LIST.md` at `tests/test_why_report_flags.py`):**
   - `tests/attack2_item7/test_io_apply.py` *(omitted from Q6's informal list)*
   - `tests/test_attack_s519a.py`
   - `tests/test_b179_no_final_before_target.py`
   - `tests/test_b183_ledger_header.py`
   - `tests/test_b183_reader_survey.py`
   - `tests/test_b189_attack_s529a.py`
   - `tests/test_dataset_histories.py`
   - `tests/test_loop_entry_replay.py`
   - `tests/test_loop_wiring.py`
   - `tests/test_proof_select.py` *(omitted from Q6's informal list)*
   - `tests/test_step3_history_guard.py` *(omitted from Q6's informal list)*
   - `tests/test_u1_attack_s476a.py` *(omitted from Q6's informal list)*
   - `tests/test_walk_forward_gate_apply.py`
   - `tests/test_walk_forward_gate_blind.py`
   - `tests/test_walk_forward_gate_loop_hook.py`
   - `tests/test_watcher_loop_lane_a.py`
   - `tests/test_why_report_flags.py`
   *(Corrections to Q6's list: `tests/test_watcher_b109_loopback.py` is **not** required — it mentions only `watcher_loopback` and no changed path; `tests/test_walk_forward_gate_*` expands to 23 files, of which only `apply`, `blind`, `loop_hook` name `watcher_loop`, plus `core` in `PROOF_CORE_LIST.md`.)*
3. **Remaining suites in `docs/PROOF_CORE_LIST.md:17-30` (13 additional beyond `tests/test_why_report_flags.py`):**
   - `scripts/todo_landing_check.py` (always in `NEW`, requires master todo list update)
   - `tests/test_switch_check.py`
   - `tests/test_registry_repair.py`
   - `tests/test_registry_ll_register.py`
   - `tests/test_b39_s149_no_alias_write.py`
   - `tests/test_b106_finalizer_alias_guard.py`
   - `tests/test_b107_trial_end_flush.py`
   - `tests/test_step23_auto_proof.py`
   - `tests/test_watcher_dispatch_nollm_notify.py`
   - `tests/test_watcher_retries_zero_r18.py`
   - `tests/test_benching_switch.py`
   - `tests/test_r19_score_carryover.py`
   - `tests/test_walk_forward_gate_core.py`

---

### Non-vacuity

**1. `tests/test_practice_loop_item54.py` (20 test functions / 23 collected items; Step 6/3/5 stubbed via `FakeWatcher`, Chapter 13 grading real):**
- `test_candidate_handoff` (`:28-122`): **Dead pre-setup check at `:30-33`** (`if not ...exists()` never runs with package applied). Main test compares 4 protected-receiver symlink refusals (`2`), 1 hardlink refusal (`2`), 1 held-claim refusal (`2`, 0 watcher calls), 4 injected stage/grade/release crashes (`2`), and recovery across 3 draws comparing 4 grades (`1` genesis `ERROR_MISSING` + `3 GRADED_HIT/MISS`), 6 release records, idempotent rerun (`watcher.calls == 3`), and 6-file `real` directory `tree_hash` unchanged.
- `test_bound_replay_refuses_crossed_paths` (`:213-236`): compares 1 crossed-pointer refusal (`"STREAM_CROSSED"`, 0 watcher calls) and 1 standalone historical K2 `load_sealed_grading` call (`GRADED_HIT/MISS`, `newly_written is True`, `pool_grades.jsonl` created).
- `test_practice_marker_requires_bound_request` (`:239-248`): 1 forged `practice` marker on replay workspace -> `"PRACTICE_REQUEST_REQUIRED"`, 0 watcher calls.
- `test_damaged_release_stops_next_cycle` (`:251-269`): 1 empty-ledger injection -> `main == 1`, `ERROR_SEAL_DAMAGED`, `current == candidate`, `seal_damaged_not_counted`, `notices` file present, retry `main == 2` (`1` watcher call).
- `test_failed_step_stops_before_vault` (`:272-288`): 1 failed Step 6 (`main == 2`, `known` unchanged, no candidate) + 1 manually staged foreign candidate (`main == 2`, candidate unchanged, `1` watcher call, no release).
- `test_ready_publication_failure_refuses_partial_workspace` (`:291-331`): 3 injected setup faults (`_create`, `sync_tree`, `write_json_atomic` on `READY`) -> `setup == 2`, no `READY`, `run == 2`, no `CLAIM`; plus 1 positive control (`READY` exists).
- `test_missing_known_key_stays_unproven` (`:334-354`): 1 removed `outcome_known` target line -> `main == 2`, `ERROR_SEAL_UNPROVEN`, `current` unchanged, no release.
- `test_marker_does_not_lead_to_private_storage` (`:361-367`): **near-vacuous** — compares only 2 checks: `"source" not in marker` and `runner.REPO not in private.parents` (a test-fixture property); scans no workspace files (e.g., `training_checkpoint.json`) for `str(private)`.
- `test_setup_with_real_directory_check` (`:370-373`): **near-vacuous** — checks 1 boolean (`READY.exists()`, already asserted inside `practice_setup`), while `practice_setup` patches `Path.stat` (`:160-170`) to map `uid 65534 -> 0`; tests no bad-mode/bad-owner refusal case.
- `test_abstained_cycle_releases_and_next_draw_runs` (`:376-394`): 2 holdout draws (abstain then seal) -> compares 3 grade states and `watcher.calls == [6, 6]`.
- `test_learner_killed_mid_cycle_resumes` (`:398-418`, parametrized 2 cases): 2 mid-cycle kills (`"after_seal"`, `"before_dispatch"`) -> checks `not candidate.exists()`, `main == 0`, 1 ledger line, Step 6 called once.
- `test_direct_publisher_and_import_are_refused` (`:421-431`): 2 direct `cmd_publish` / `cmd_import_checkpoint` refusals (`Refused`).
- `test_learner_entry_forwards_device_setting` (`:434-464`): 1 subprocess `_learn` command/env capture (with `WatcherAgent` patched to `FakeWatcher`) -> checks `CUDA_VISIBLE_DEVICES`, absence of `str(private)` in `[cmd, env]` and `watcher.calls`, rc `0`, `phase["learner_isolation"]`.
- `test_unapproved_extra_steps_are_refused` (`:468-473`, parametrized 2 cases): 2 calls to `decision_unbound` (`None` vs practice marker) with unapproved `[1..6]` -> `"step_rule" in bad`.
- `test_b179_holds_abstention_until_candidate_intake` (`:476-503`): 1 cycle comparing `PENDING` before intake vs `ABSTAINED` after candidate release.
- `test_late_seal_is_not_frozen_at_candidate_grade` (`:506-530`): 1 early `outcome_known` timestamp (`2000-01-01T00:00:00Z`) -> `main == 1`, `ERROR_NOT_FROZEN`, retry `main == 2`.
- `test_five_draws_with_replay_approval` (`:533-609`): 5-draw replay-fixture approval (`[3, 5, 6]`, wrong vs right `--request-id`), checking 5 released pointers/grades/seals and `watcher.calls == [6, 3, 5, 6, 6, 6, 6]`.
- `test_step1_dispatch_label_in_practice_and_replay` (`:612-626`): compares 2 `step1` contexts (1 replay vs 1 direct `LoopRunner(histories="step1")`) for `["DEVELOPMENT_DATA", "DISPATCH_DEMONSTRATION"]`.
- `test_restart_after_version_link` (`:630-718`, parametrized 2 cases): forks and `SIGKILL`s at `os.link` on draw 1 and draw 2; on `cut_draw=1`, tests 4 tamper/link refusals (`truncated`, `wrong draw with valid sha12`, `external link`, `3rd link`); verifies final recovery across 3 draws and idempotent rerun.
- `test_approved_retrain_receives_pinned_histories` (`:721-777`): 1 approved `[3, 5, 6]` run (`WatcherAgent` patched to `FakeWatcher`) comparing Steps 3 and 5 `train_history`/`holdout_history`/`lottery_data` against `split_history`, plus `DEVELOPMENT_DATA` across both cycles.
- **Uncompared across the whole suite:** `c13_result["outcome"]` and `c13_result["steps"]["triggers"]` are never asserted (hence the Q3 `LIVE` bug passed unseen), real un-patched `WatcherAgent.__init__`/`run_step` is never invoked, and Steps 3/5/6 subprocesses are stubbed.

**2. `tests/test_practice_streams.py` (33 `@gate` functions, 62 `MUTANTS`):**
- Changed gates:
  - `test_opt_in_no_importer` (`:825-852`): runs `git grep` over `*.py`, `*.sh`, `agent_manifests`, `configs` (6 pathspec exclusions including nonexistent `inputs_launcher/attack/test_attack_l017a_item54.py`), compares `stdout.split() == [runner]`, parses AST checking `Import`/`ImportFrom` against `"practice_streams"` (`2` AST `Name` checks for `load_generator` and `generate`). Weaknesses noted in Q5; covered by `0` mutants.
  - `test_default_path_unchanged` (`:887-925`): compares `LANDING_FILES` (`4`) vs `EXPECTED_LANDING` (`4`), probes `git cat-file -e` at `PINNED_BASE = "f66b534"` (`4`), checks tree presence (`4`), checks `scripts/practice/` extras excluding `*landing` and `run_practice_loop.py` (`1` extra exemption); exercises `4` repo-state mutants (`PR1`–`PR4`).
- Unchanged generator/split gates (31 remaining `@gate` functions): `test_registry_signature` (`11` families), `test_known_answer_skip` (`2` sequences x `5`), `test_identity_matches_registry` (`12` families x `2` burn-ins x `30`), `test_variable_skip` (`60` draws + seed + `200`-draw anomaly), `test_per_digit` (`4` modes x `10` + `2` refusals), `test_rung0` (`7` arms + `1` refusal), `test_pm_tight` (`2` phases x `40` days + `1` refusal), `test_reject_and_range` (`40` draws + `2` refusals), `test_scale_and_bits` (`2` modes x `10`), `test_java_nextint` (`3` seeds x `50` + `1` mocked-stream cap + `1` refusal), `test_transforms` (`1000` affine + `3` transform checks + `1` refusal), `test_sessions_two_machines` (`2` sessions x `30`), `test_coin_assignment` (`300` draws + `2` cursors), `test_reseed` (`3` x `20` draws), `test_noise` (`200` draws), `test_format_and_loader` (`40` days + `3` validator refusals + loader signature/40 draws), `test_chronological_consumption` (`2` x `5` days), `test_controls` (`2` x `300` draws), `test_fail_closed` (`7` refusals), `test_seed_transform_and_m19` (`1` x `5` + `4` pcg32), `test_calendar_file` (`3`-row file), `test_write_split` (`50`+`20`+`4`-day splits + hashes), `test_refuse_truth_in_workspace` (`6` checks), `test_refuse_real_stream` (`1` dict + `9` path flags + `13` refusals), `test_refuse_outside_data` (`6` refusals + `not exists`), `test_no_clobber` (`5` checks), `test_cli` (`6` CLI runs), `test_refuse_links` (`5` link scenarios), `test_refuse_not_a_folder` (`4` refusals), `test_refuse_dataset_named_folder` (`4` paths x `3`), `test_real_stream_names_from_sources` (`7` source constants). Covered by `58` code mutants (`PM1`–`PM23`, `PM25`–`PM37` = `36`; `PW1`–`PW22` = `22`). None of these `31` gates compares nothing.

**3. Runtime comparisons in `scripts/practice/run_practice_loop.py`, `agents/watcher_loop.py` diffs, and `scripts/make_loop_workspace.py` diffs:**
- **Check that effectively drops a comparison (`agents/watcher_loop.py:1066-1075`):** When `reused` is `True`, `check_grade` drops the `counted_due_new is True` requirement on `GRADED_HIT`/`GRADED_MISS` without verifying `outcome` or trigger evaluation (while `chapter_13_orchestrator.py:521-532` forces `outcome="no_counted_grade"`).
- **Identity gap (`scripts/practice/run_practice_loop.py:210-214, 273-274`):** `proof` compares `sha256_file` across `prefix` + the `3` caller files (`4` hashes), comparing nothing about whether `--scored`/`--sidecar`/`--model` originated from synthetic data; `private/binding.json` compares `workspace` and `marker_sha256` (`2` keys), comparing nothing on `vault` sha256.
- **No-op on initial pass / active on resume (`scripts/practice/run_practice_loop.py:598, 620`):** `phase.get("candidate", candidate.sha256) != candidate.sha256` (`:598`) and `phase.get("grade", ref) != ref` (`:620`) trivially pass when the key is absent before the write at `:602`/`624`, and compare against stored state on crash-resume.
- **All other added checks** (`checked_path` `:34-54`, `protected` `:57-65`, `check_tree` `:68-81`, `private_paths` `:124-127`, `generate` `:151-187`, `receivers` `:293-322`, `current_pointer` `:325-329`, `cycle_for`/`verify_seal` `:367-430`, `recover_stage_link` `:433-498`, `advance`/`run` `:511-668`, `practice_pregrade` `agents/watcher_loop.py:365-400`, `checkpoint_from_step5` `:925-933`, `start`/`_freeze`/`reconcile`/`readback` `:1273-2046`, `_workspace_pool_contract(..., bootstrap=True)` `scripts/make_loop_workspace.py:409-422`) perform substantive equality/order/membership checks on >=1 items.

---

### Findings (most serious first)

1. **Missed governing documents in `## Prior record` (`AGENTS.md` prior-record rule):**
   `docs/exchange/to_gemini/X-M1-ITEM54_R1_ALPHA_REVIEW_REQUEST_practice_loop.md:9-23` missed:
   - `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:68` (Workstream 6 pairing item 54 with learner isolation 61 and Stage A completion criteria; request cited only `:95, :121`).
   - `docs/TODO_CONSOLIDATED.md:202, 208, 213` (row `:202` records `OWNER_RULING_open_questions_20261209.txt` on `daily3_candidate.json`, practice delay 0, and K3 practice-only scope; `:208` records K2 `bind_stream`; `:213` records `DEVELOPMENT_DATA` and `replay` bounds; S2's `practice|K6` search matched these rows yet cited only `:243`).
   - `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md:156-162` (K6 practice-stream definition and `practice-<stream_id>-L001` lineage).
   - `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:484-505, 757-777` (§3.8 `pinned` history derivation and §7 P1–P7 counted-route preconditions; request cited only `:224`).
   - `docs/NOTE_TEST_LOTTERIES_AND_SEPARATION_20261127.md:1-64` and `docs/TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md:153` (test-lottery isolation rules).
   - `CLAUDE.md:425-434` and `docs/PROOF_CORE_LIST.md:17-30` omitted from `## Prior record` (referenced only in Q6), and S1's `<the record set>` excluded strategy, note, philosophy, and proof-core docs.

2. **LIVE (`Q3`): Reused pre-release grades suppress Chapter 13 trigger evaluation and emit `no_counted_grade` on every post-genesis draw:**
   `scripts/practice/run_practice_loop.py:501-508, 611` pre-writes the grade at `staged`; `chapter_13_diagnostics.py:397, 405` then reports `counted_due_new=False` to `LoopRunner.grade()`, causing `chapter_13_orchestrator.py:521-532` to skip `evaluate_triggers` / `increment_run_counter` / `c13_request_audit_only.json` and return `outcome="no_counted_grade"` on every `GRADED_HIT` and `GRADED_MISS`, while `agents/watcher_loop.py:1066-1075` accepts it via `reused`.

3. **LIVE (`Q1`): `--approve-loop` fails to isolate LLM initialization, `/tmp/agent_halt` binding, and `REPO_ROOT`:**
   `agents/watcher_agent.py:5367, 5384` runs `WatcherAgent(config)` with `use_llm=True` (`llm_services/llm_router.py:66-85`, `http://localhost:8080/completion`) and `halt_file="/tmp/agent_halt"` (`:481, 1592`) before `main_entry` inspects the practice marker (`agents/watcher_loop.py:2355-2364`), and neither `_approval_preamble` (`:2174`) nor `start` (`:1276-1296`) checks `REPO_ROOT` (`agents/watcher_agent.py:547`) against `ws.root` (allowing `<main_repo>/agents/watcher_agent.py --approve-loop` from `cwd=<ws>` to write `<main_repo>/dataset_provenance/`, `:2838` -> `miner/dataset_authority.py:1553`). Extends recorded `GAP 6`.

4. **Missing landing proof on `4128f4f`/`e221909` and incomplete Q6 suite list (`Q6`):**
   Zero tests ran on the current base (`X-M1-ITEM54_R1_ALPHA_REVIEW_REQUEST_practice_loop.md:36`), and 25 of the 32 required `CLAUDE.md:425-434` + `docs/PROOF_CORE_LIST.md:17-30` suites have not run on any revision of this package; Q6's list omits 4 matching suites (`tests/attack2_item7/test_io_apply.py`, `tests/test_proof_select.py`, `tests/test_step3_history_guard.py`, `tests/test_u1_attack_s476a.py`) and 13 `PROOF_CORE_LIST` suites while mis-including `tests/test_watcher_b109_loopback.py` and using the overly broad `tests/test_walk_forward_gate_*` wildcard.

5. **Non-JSON `TORN_CLOSER` lines break `recover_stage_link()` (`Q4`):**
   `scripts/practice/run_practice_loop.py:468-470` applies `json.loads` across all entries in `closed[-3:]` of `outcome_known.jsonl` without skipping non-JSON lines (`pool_contract.py:98, 422`), causing permanent `JSONDecodeError` refusal when stage-link recovery follows a 2-line intake retry after a torn `DONE` line.

6. **Initial checkpoint proof does not prevent real-derived scores/weights or verify vault binding (`Q2`):**
   `scripts/practice/run_practice_loop.py:210-214` validates only caller-computed file hashes without checking `prefix` / synthetic origin, allowing real-run checkpoint inputs to seed Step 6 predictions, and `private/binding.json` (`:273-274`) omits `vault_sha256`.

7. **Detached practice pool/grade/version files and `cycle.json["labels"]` carry no practice-specific marker (`Q3`):**
   `sealed_pools.jsonl` records (`"live"` shape, `pool_contract.py:345-371, 1141-1189`, `prediction_generator.py:1767-1792`), `pool_grades.jsonl`, and `daily3-*.json` carry no in-record practice marker/lineage; `cycle.json["labels"]` carries `["DEVELOPMENT_DATA"]` identically to pinned replay (`agents/watcher_loop.py:1641-1645`); and standalone `scripts/diagnostics/e2e_grader.py:88` defaults to `--mode counted`.

8. **Weakened opt-in / additive guards and dead exclusion in `tests/test_practice_streams.py` (`Q5`):**
   Beyond recorded `NIT 6` (`:830`), line `:833` leaves nonexistent `:!inputs_launcher/attack/test_attack_l017a_item54.py`, the AST check (`:836-851`) misses dynamic `importlib` imports, `:923` ad-hoc excludes `run_practice_loop.py` from `EXPECTED_LANDING`, and no mutant tests `test_opt_in_no_importer`.

9. **Near-vacuous tests and unverified components in `tests/test_practice_loop_item54.py` (Non-vacuity):**
   `test_marker_does_not_lead_to_private_storage:361-367` checks only `"source" not in marker` and fixture layout; `test_setup_with_real_directory_check:370-373` checks only `READY.exists()` under mocked `Path.stat` with no negative check; and `FakeWatcher` replaces `WatcherAgent` and Steps 3/5/6, leaving `WatcherAgent` initialization and `c13_result` triggers unexercised.

*(Previously recorded items in `ATTACK_l080a.md` — `GAP 1` through `GAP 7` and `NIT 1` through `NIT 6`, except new extensions noted in Findings 3 and 8 — are treated as known status rather than duplicated as new findings.)*

---

### Not handled

- **Running any tests, mutant sweeps, or kill/disk harnesses:** excluded by the read-only, no-execution review rule.
- **External hosts and proof artifacts:** VM101 live state, GPU rigs, SER8, `/tmp/lh54-proof` logs, and git object history (unavailable in this review copy without `.git` and out of scope).
- **Generator internals and unrelated pipelines:** PRNG/masking math in `scripts/practice/practice_streams.py`, Step 0–6 execution scripts/kernels, `walk_forward_gate_*.py` statistics, and P0.5 provisioning internals in `miner/dataset_authority.py` (not changed by the package under review).
