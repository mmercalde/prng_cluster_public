# X-M1-ITEM41 · R1 · GEMINI REVIEW

Filed by `scripts/gemini_relay.py` from Gemini's answer, unedited below the line. Not binding; holds nothing (owner ruling, 2026-11-26).

- Reviewer: Gemini `gemini-4-hydrogen-xhigh`, Antigravity CLI, mode `plan`, read-only on a copy
- Date: 2026-12-24 12:04 PST
- Request: `docs/exchange/to_gemini/X-M1-ITEM41_R1_ALPHA_REVIEW_REQUEST_watcher_argv.md` (sha256 `39c7fd79805e23ad028172529e7fa827a41dbe17785b95d8571d13af9d6a1b11`)
- Copy reviewed: working tree at HEAD `d563a51064f0a79ba02ec68036d72ff247b42652` with 5 uncommitted or untracked entries, 4785 files; left out: `docs/exchange/from_beta/`, `docs/exchange/from_gemini/`, `docs/exchange/LEDGER.md`, `docs/exchange/DEFERRED.md`, `docs/exchange/GEMINI_LEDGER.md`
- Owner approval (from the request): Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- Run: conversation `647f94f5-8e8c-499e-ba18-c8f0d39fc46a`, 442 s, tokens 849477, commands run 17, denied actions 0
- Copy changed during the run: no

---

### 1. Positions

| Question | Position | Severity |
|---|---|---|
| Q1 | NO OBJECTION | — |
| Q2 | OBJECTION | THEORETICAL — On today's WATCHER and manifests `cmd` uses separate tokens and matching interpreters, so the gaps in `separate_only` (Step 3 `off`), unchecked `argv[0]`, cross-step flags, and patched freshness only allow a wrong green result if WATCHER's builder or unforced callers change. |
| Q3 | SUGGESTION | — |
| Q4 | NO OBJECTION | — |
| Q5 | SUGGESTION | — |

---

### 2. Reasoning

#### Q1 — Does the test compare WATCHER's command with something WATCHER did not write itself?
- **From the test (`tests/test_item41_watcher_step2_argv.py`):** All expected comparison targets are written in the test itself, not read from `agents/watcher_agent.py` or `agents/walk_forward_gate_apply.py`.
  - Program names at `tests/test_item41_watcher_step2_argv.py:68` (`"run_step3_full_scoring.sh"` and `"meta_prediction_optimizer_anti_overfit.py"`) are test literals independent of `STEP_SCRIPTS` at `agents/watcher_agent.py:504-512`. (However, `:71` checks `argv[1:2]`, leaving `argv[0]` unchecked.)
  - Option names and expected values at `tests/test_item41_watcher_step2_argv.py:74-81` (`--step2-apply`, `--step2-config`, `--step3-binding`, `--config`, `"off"`, `"on"`, `"optimal_scorer_config.json"`, `config_path`, `str(binding_path)`) are computed in the test from `config_path`, `binding_path`, and `bare_off`.
  - For `bare_off=True` (`:51-52`), `params3` and `params5` are `{}` supplied by the test. For `mode == "on"`, `"step3_binding": str(binding_path)` is injected by hand in the test (`:60-62`) rather than obtained from `gate.step_params_for` (in production, `agents/walk_forward_gate_apply.py:1252-1253` sets `upd["step3_binding"]` after Step 3).
- **From the gate (`agents/walk_forward_gate_apply.py:519-531`):** For `bare_off=False` (`:54-59`), the *input* `params3` and `params5` (excluding `step3_binding`) come from `gate.step_params_for(None, {"step2_apply": mode}, manifests_dir.parent)` with `gate.materialize_settings` patched to return `config_path` (`:55`). `step_params_for` sets `s3 = {"step2_apply": apply_}` and `s5 = {"step2_apply": apply_}`, adding `s3["config"] = cfgp` and `s5["step2_config"] = cfgp` when `cfgp is not None`.
- **From WATCHER (`agents/watcher_agent.py`):** No expected comparison value comes from WATCHER. WATCHER's `run_step` (`agents/watcher_agent.py:2517-3140`) only runs on the repository's copied `agent_manifests/full_scoring.json` and `agent_manifests/reinforcement.json` (`tests/test_item41_watcher_step2_argv.py:105-107`) to produce the `cmd` passed to `Popen`.

#### Q2 — Can the test be green while Step 3 or Step 5 gets the wrong setting on the route it covers?
On today's `agents/watcher_agent.py` and manifests, no defect triggers a wrong result; however, the test can stay green while Step 3 or Step 5 fails or receives the wrong setting under four conditions:
1. **Step 3 `off` accepts joined `--flag=value` tokens (`tests/test_item41_watcher_step2_argv.py:85-90`):**
   - *What goes wrong:* `separate_only = step == 3 and mode == "on"` (`:85`) is `False` for `step == 3` when `mode == "off"`, so `:86-87` merges `joined` into `actual` and skips `(separate_only and joined)` at `:88`. Yet `run_step3_full_scoring.sh:72-97` and `run_step3_full_scoring.sh:342-383` parse only separate two-token flags (`--step2-apply`, `--config`) in all modes and drop `--flag=value` into `*) echo "Note: Ignoring unknown option: $1"` (`:379-382`), falling back to hardcoded script defaults (`STEP2_APPLY="off"`, `CONFIG_FILE="optimal_scorer_config.json"` at `run_step3_full_scoring.sh:308,311`).
   - *Triggering input:* `argv = ["bash", "run_step3_full_scoring.sh", "--step2-apply=off", "--config=optimal_scorer_config.json"]` passes `check_watcher_step2_argv(None, binding, manifests_dir=manifests)` (confidence: **high**).
   - *Smallest fix:* Set `separate_only = step == 3` at `tests/test_item41_watcher_step2_argv.py:85`.
2. **`argv[0]` interpreter is never checked (`tests/test_item41_watcher_step2_argv.py:71`):**
   - *What goes wrong:* `if argv[1:2] != [programs[step]]:` ignores `argv[0]` (`"bash"` vs `"python3"`, decided at `agents/watcher_agent.py:3085-3088`). Running `run_step3_full_scoring.sh` under `python3` or `meta_prediction_optimizer_anti_overfit.py` under `bash` passes `check_watcher_step2_argv` while failing before either script parses Step 2 options.
   - *Triggering input:* `argv = ["python3", "run_step3_full_scoring.sh", "--step2-apply", "on", "--config", config]` passes `check_watcher_step2_argv` (confidence: **high**).
   - *Smallest fix:* Compare `argv[:2]` against `["bash", "run_step3_full_scoring.sh"]` for Step 3 and `["python3", "meta_prediction_optimizer_anti_overfit.py"]` for Step 5 at `tests/test_item41_watcher_step2_argv.py:68-72`.
3. **Unforced freshness skips are masked (`tests/test_item41_watcher_step2_argv.py:41-44,65`):**
   - *What goes wrong:* `agent.config` (`:41-44`) omits `force_steps` and `:65` patches `watcher.check_output_freshness`. On an unforced `run_step` without `_loop`, `agents/watcher_agent.py:2647-2672` (`:1377-1431`) checks output mtimes and `check_step3_history_freshness` without checking `step2_apply`, `config`, `step2_config`, or `step3_binding`, so WATCHER can skip Step 3 or Step 5 (`{"success": True, "skipped": True}`) instead of dispatching with new Step 2 settings. (On the gate's real loop route, `agents/watcher_loop.py:1744` sets `force_steps`, bypassing `check_output_freshness`.)
   - *Triggering input:* Calling `WatcherAgent.run_step(3, {"step2_apply": "on", "config": cfg})` without `force_steps` when `survivors_with_scores.json` is newer than manifest inputs and `survivors_with_scores.history_inputs.json` matches from a prior `off` run returns `skipped: True` before reaching `Popen` (confidence: **high**).
   - *Smallest fix:* Set `force_steps={3, 5}` on `agent.config` at `tests/test_item41_watcher_step2_argv.py:41-44` to exercise `agents/watcher_agent.py:2641-2643`.
4. **Cross-step wrong-flag leakage unchecked (`tests/test_item41_watcher_step2_argv.py:74-81`):**
   - *What goes wrong:* `expected` omits `--step3-binding` on Step 3 and `--config` on Step 5. Today neither `agent_manifests/full_scoring.json:116-129` nor `agent_manifests/reinforcement.json:188-209` declares the other step's key and `agents/watcher_agent.py:2630-2635` filters undeclared keys, so neither leaks today; if added to manifests/params, `check_watcher_step2_argv` would not flag them.
   - *Triggering input:* `argv = ["bash", "run_step3_full_scoring.sh", "--step2-apply", "on", "--config", config, "--step3-binding", str(binding)]` passes `check_watcher_step2_argv` (confidence: **high**).
   - *Smallest fix:* Include `"--step3-binding": None` for Step 3 and `"--config": None` for Step 5 in `expected` at `tests/test_item41_watcher_step2_argv.py:74-81`.
- Note on manifests and `run_paths` (`:97-108`): Today `agent_manifests/full_scoring.json:119,128` (`config: "optimal_scorer_config.json"`, `step2_apply: null`, `arg_style` absent so `"named"` at `agents/watcher_agent.py:3090`, `actions[0].args_map` at `agent_manifests/full_scoring.json:25-30` mapping `"config"` to `"config"`) and `agent_manifests/reinforcement.json:205-207` (`step2_apply: null`, `step2_config: null`, `step3_binding: null`) are accurately tested against `test_main_off` and `test_main_on`. Patching `_P05_DATASET_PARAM_KEYS` to `()` (`:64`) skips the P0.5 block (`agents/watcher_agent.py:2771-2845`) for Step 5's `lottery_data` (`agent_manifests/reinforcement.json:189`), which does not alter Step 2 argv flags (`agents/watcher_agent.py:2780-2786`).

#### Q3 — GAP-1 and GAP-2: fix before landing, or limit?
- **Both can be accepted as stated limits (no blocking fix required before landing), with optional small improvements noted:**
  - **GAP-1 (`tests/test_item41_watcher_step2_argv.py:33` vs `agents/watcher_loop.py:1703,1800`):** In `agents/watcher_agent.py`, passing `_loop=hook` enters the `_loop_ctx` recursion (`:2535-2541`), checks `_loop.list_keys` (`LOOP_LIST_KEYS = frozenset({"seal_k"})` at `agents/watcher_loop.py:57`, Step 6 only) at `agents/watcher_agent.py:3117`, and invokes `StepHook.intent` at `:3793` (`agents/watcher_loop.py:575-587`, which checks `diagnostics_level == "full"` on Step 5 and logs to `children.jsonl` without altering `cmd`). The gate-applied recorder `_n1_record` (`agents/walk_forward_gate_apply.py:1037`, `agents/watcher_loop.py:1740`) enters `_n1.dispatch` at `agents/watcher_agent.py:2542-2544`, `_n1.build_rows` at `:3154`, and `_n1.arm_launch` at `:3797` (`agents/watcher_applied_record.py:664-698`) without mutating `cmd`. Thus neither changes Step 3 or Step 5 Step-2 argv tokens on today's code, and `tests/test_walk_forward_gate_loop_hook.py` covers the `_loop` + `_n1_record` gate flow separately.
  - **GAP-2 (`tests/test_item41_watcher_step2_argv.py:68,74-81,90`):** `:68` and `:74-81` are already independent values and right today; expecting a test file to assert against reverting its own constants is unnecessary. The clause at `:90` (`separate_only and joined`) handles a separate and joined copy together on Step 3 `on`; while Q6 shows `:90` has no dedicated planted-fault case, `separate_only = step == 3` (`:85`) is the one actual gap worth tightening if edited. Keeping GAP-1 and GAP-2 as stated limits aligns with `CLAUDE.md:413-414` (at most two fix rounds, then fix or state as a limit; `package_lm41` is round 2 of 2).

#### Q4 — Can the test write, start or read anything outside its temporary folder?
- **No** (aside from reading the two copied manifest files at `tests/test_item41_watcher_step2_argv.py:105-107` and standard Python module imports from the repository):
  - **Write:** `run_paths` (`:101`) `chdir`s into `tmp_path` and copies manifests only into `tmp_path / "manifests"` (`:103-107`). `WatcherAgent.__new__` (`:40`) bypasses `__init__` (`agents/watcher_agent.py:1576-1620`, so `watcher_history.json`, `KillSwitch`, and LLM routers are never loaded/initialized). `gate.materialize_settings` is stubbed (`:55`). `subprocess.Popen` (`:28-31`) raises `ChildStart(list(cmd))`, a `BaseException` (`:25`) not caught by `except Exception:` at `agents/watcher_agent.py:3816,3900` or `:3238`, unwinding at `:3806` before `_write_progress_atomic` (`:3849`, which would otherwise write `/tmp/cluster_progress.json` at `:3922`). (Standard Python `.pyc` writes on import still occur unless `-B` / `PYTHONDONTWRITEBYTECODE` is set.)
  - **Start:** `_ensure_execution_set`, `_run_preflight_check`, and `_hand_down_rig_profile` are stubbed (`:46-48`), and `subprocess.Popen` raises before any child starts (`:3806`). `test_no_child_command` (`:185-188`) uses an in-memory `SimpleNamespace`.
  - **Read:** `check_output_freshness` is patched (`:65`) so `agents/watcher_agent.py:1346-1409` never reads `REPO_ROOT` files; `_P05_DATASET_PARAM_KEYS` is patched to `()` (`:64`) so `agents/watcher_agent.py:2771-2845` never calls `p05_freeze_dataset` or `load_provisioning_nodes` (with `:102` as a fail-stop backup). Manifests are read from `self.config.manifests_dir` (`tmp_path / "manifests"`, `:2615`). At `:2678-2716` (Step 5), `run_step` only imports `agents/watcher_applied_types.py:153-159` (`spec_for`, pure dict lookup) and `training_diagnostics.py:134-138` (`new_run_id`, UUID + UTC timestamp, no I/O).

#### Q5 — Is a smaller test enough?
- **Yes.** Under `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:100` (row 41: "Retain any narrowly necessary missing assertion, not a new independent gate"), `:24-119` (`_watcher_child_argv`, `check_watcher_step2_argv`, `run_paths`, `test_main_off`, `test_main_on`) provide the complete WATCHER Step 2 argv dispatch coverage across bare-off, gate-off, and gate-on modes on copies of the shipped manifests.
- `:122-225` (4 test functions, 12 of the 14 pytest items) never test WATCHER itself on real dispatch: `test_no_child_command` (`:185-188`) uses a dummy `SimpleNamespace`, and `test_on_argv_planted_faults` (`:122-182`), `test_off_rejects_joined_step5_config` (`:191-206`), and `test_on_rejects_repeated_step5_config` (`:209-225`) monkeypatch `_watcher_child_argv` (`:160,199,217`) to self-test the helper and assert exact `; `-delimited error formatting (introducing NIT-2 at `:174`). Keeping `:24-119` (with `argv[:2]` checked at `:71` and `separate_only = step == 3` at `:85`) is sufficient; `:122-225` can be dropped without losing WATCHER, manifest, or gate coverage.

---

### 3. Non-vacuity

Every check in `tests/test_item41_watcher_step2_argv.py`:

- `_watcher_child_argv` (`:24-36`): Checks 1 condition per call — that `agent.run_step(step, params)` reaches `subprocess.Popen` (`:31,35`). Compares nothing on `**kwargs` passed to `Popen` (`env`, `cwd`, `stdin`, `start_new_session`).
- `check_watcher_step2_argv` (`:39-94`): Loops over 2 steps `(3, 5)` per call:
  - Program token (`:71-72`): Compares `argv[1:2]` (1 token per step, 2 per call) against `programs[step]`. **Compares nothing for `argv[0]`** (the interpreter `"bash"` vs `"python3"`).
  - Flag/value loop (`:74-92`): Compares 3 flags for Step 3 (`--step2-apply`, `--step2-config`, `--config`) and 3 flags for Step 5 (`--step2-apply`, `--step2-config`, `--step3-binding`) — 6 flag checks per call (`actual` count + exact value or absence). For `step == 3 and mode == "on"`, also checks `joined == []` (3 checks). **Compares nothing for joined `--flag=value` rejection when `step == 3 and mode == "off"`** (`separate_only` is `False` at `:85`). **Compares nothing for `--step3-binding` on Step 3 or `--config` on Step 5** (not in `expected` at `:74-81`).
- `run_paths` (`:97-108`): Sets up `tmp_path` manifests and patches `watcher.p05_freeze_dataset` to `prevent_dataset_access` (`:102`). **Catches/compares nothing in normal runs** because `:64` patches `_P05_DATASET_PARAM_KEYS` to `()`, preventing `agents/watcher_agent.py:2771` from ever reaching `p05_freeze_dataset` (it only fires if `:64` is broken).
- `test_main_off` (`:111-114`, 1 pytest item): Makes 2 calls to `check_watcher_step2_argv` (`bare_off=True` and `bare_off=False`, `config_path=None`): compares 4 program tokens (`argv[1:2]`) and 12 flag checks (16 checks total across 4 `run_step` dispatches).
- `test_main_on` (`:117-119`, 1 pytest item): Makes 1 call to `check_watcher_step2_argv`: compares 2 program tokens (`argv[1:2]`), 6 flag checks, and 3 Step 3 `joined == []` checks (11 checks total across 2 `run_step` dispatches).
- `test_on_argv_planted_faults` (`:122-182`, 9 parametrized pytest items): Each item mutates the returned `argv` via monkeypatched `_watcher_child_argv` (`:160`) and checks 4 assertions: error prefix (`:164`), exact `problems` list (`:168,170,172`; 1 string for 8 cases, 2 strings for `wrong_option`), and `starts == [3, 5]` (1 list of 2 ints, `:173`). (Note: `[wrong_program]` at `:167` checks `["bash", ...]` in the error string only because `argv[0]` happened to be `"bash"`, not because `check_watcher_step2_argv` asserts `argv[0]`.)
- `test_no_child_command` (`:185-188`, 1 pytest item): Passes 1 `SimpleNamespace` returning `None` and checks 1 regex match on the raised `WatcherArgvMismatch`.
- `test_off_rejects_joined_step5_config` (`:191-206`, 1 pytest item): Mutates Step 5 `argv` via monkeypatched `_watcher_child_argv` (`:199`) with 1 joined token and checks exact equality of 1 `WatcherArgvMismatch` string (`:203-205`).
- `test_on_rejects_repeated_step5_config` (`:209-225`, 1 pytest item): Mutates Step 5 `argv` via monkeypatched `_watcher_child_argv` (`:217`) with 1 duplicate `["--step2-config", config]` pair and checks exact equality of 1 `WatcherArgvMismatch` string (`:221-224`).
- Note on stubbed gate materialization (`:55-58`): `gate.materialize_settings` is patched to return `config_path` and `settings` omits `"step2_config"`, so `materialize_settings` (`agents/walk_forward_gate_apply.py:496-516`) is not exercised here (covered in `tests/test_walk_forward_gate_apply.py`).

---

### 4. Findings

Already recorded status (not counted as findings): GAP-1 (`:33` vs `agents/watcher_loop.py:1703,1800`, plus `_n1_record`), GAP-2 (`:68,74-81,90`), GAP-5 (nothing past `Popen` checked), NIT-1 (READY base `496fa25` / line shift `498` -> `504`), NIT-2 (`"; "` in `tmp_path` breaks `:174`), NIT-3 (`full_scoring.json:128` `"off"` vs `null`), `ATTACK_l076a.md` N9/N10/N15/N16/Q8/Q14, and `READY_ITEM7_U3_20261201.md:158` Open Point O1 (`agents/watcher_applied_types.py:124,141` typing `step2_apply` as bool).

1. **Prior record missed governing documents (`docs/exchange/to_gemini/X-M1-ITEM41_R1_ALPHA_REVIEW_REQUEST_watcher_argv.md:5-40`).**
   - S1 searched only `'B203|Step 2 off versus on|item 41|item 29'` and omitted governing records on Step 2 dispatch, Step 3/5 flags, item 29, and the Gemini relay approval requirement: `docs/TODO_CONSOLIDATED.md:503` (row B202: ruling 2026-12-22 3:12 PM keeping `step2_apply` off until B203 and naming `tests/test_b35_step2_pin_default.py:433`), `docs/TODO_CONSOLIDATED.md:196` (item 4 row: `OWNER_RULING_item4_scope_20261128.txt` and `OWNER_RULING_item4c_and_offon_20261129.txt`), `docs/exchange/to_beta/X-ITEM4-STEP2_R1_ALPHA_REVIEW_REQUEST_code.md:14,29-37`, `docs/exchange/to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:53-59`, `docs/drafts/item7_v1/READY_ITEM7_U3_20261201.md:54-60,157-164` (`step_params` overlay mapping and Open Points O1/O2), `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:87` (row 29, referenced by row 41 at `:100`), and `docs/exchange/GEMINI_RELAY_PROTOCOL.md:20-23,81-83` / `CLAUDE.md:455-464` (requiring per-item owner approval for Gemini relays, whereas the request `:46-48` cites `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` and notes no owner yes naming item 41 is quoted).
   - Confidence: **high**. Smallest fix: add these documents and search terms (`step2_apply`, `step2_config`, `step3_binding`, `B202`) to `## Prior record`.

2. **THEORETICAL — Step 3 `off` mode accepts `--flag=value` tokens ignored by `run_step3_full_scoring.sh` (`tests/test_item41_watcher_step2_argv.py:85`).**
   - `separate_only = step == 3 and mode == "on"` allows joined `--flag=value` tokens in `mode == "off"`, while `run_step3_full_scoring.sh:72-97,342-383` rejects/ignores all `--flag=value` forms in every mode.
   - Triggering input: `argv = ["bash", "run_step3_full_scoring.sh", "--step2-apply=off", "--config=optimal_scorer_config.json"]` passes `check_watcher_step2_argv`.
   - Confidence: **high**. Smallest fix: change `:85` to `separate_only = step == 3` (and surface `joined` when `actual` is empty at `:89-90`).

3. **THEORETICAL — `argv[0]` interpreter is unchecked (`tests/test_item41_watcher_step2_argv.py:71`).**
   - `if argv[1:2] != [programs[step]]:` ignores `argv[0]`, so launching `run_step3_full_scoring.sh` with `python3` or `meta_prediction_optimizer_anti_overfit.py` with `bash` (`agents/watcher_agent.py:3085-3088`) passes `check_watcher_step2_argv` while failing before flags are parsed.
   - Triggering input: `argv = ["python3", "run_step3_full_scoring.sh", "--step2-apply", "on", "--config", config]` passes `check_watcher_step2_argv`.
   - Confidence: **high**. Smallest fix: assert `argv[:2]` equals `["bash", "run_step3_full_scoring.sh"]` for Step 3 and `["python3", "meta_prediction_optimizer_anti_overfit.py"]` for Step 5 at `:68-72`.

4. **THEORETICAL — Patching `check_output_freshness` without `force_steps` hides unforced freshness skips (`tests/test_item41_watcher_step2_argv.py:41-44,65`).**
   - Leaving `force_steps` off `agent.config` and patching `watcher.check_output_freshness` masks that unforced `WatcherAgent.run_step` (`agents/watcher_agent.py:2647-2672`, `:1377-1431`) does not check `step2_apply`, `config`, `step2_config`, or `step3_binding` and can skip instead of dispatching when outputs appear fresh. (The real loop sets `force_steps` at `agents/watcher_loop.py:1744`.)
   - Triggering input: `WatcherAgent.run_step(3, {"step2_apply": "on", "config": cfg})` without `force_steps` over fresh `off` outputs returns `skipped: True` before reaching `Popen`.
   - Confidence: **high**. Smallest fix: set `force_steps={3, 5}` on `agent.config` at `:41-44` rather than relying on patching `check_output_freshness` at `:65`.

5. **THEORETICAL — Cross-step flag leakage (`--step3-binding` on Step 3, `--config` on Step 5) is unchecked (`tests/test_item41_watcher_step2_argv.py:74-81`).**
   - `expected` does not require `--step3-binding` to be absent on Step 3 or `--config` to be absent on Step 5.
   - Triggering input: `argv = ["bash", "run_step3_full_scoring.sh", "--step2-apply", "on", "--config", config, "--step3-binding", str(binding)]` passes `check_watcher_step2_argv`.
   - Confidence: **high**. Smallest fix: add `"--step3-binding": None` for Step 3 and `"--config": None` for Step 5 in `expected` at `:74-81`.

---

### 5. Not handled

- **Test/code execution:** No pytest suites, Python imports, or shell scripts were run (forbidden by the review boundary; all findings are by reading).
- **Downstream execution past `Popen` (`agents/watcher_agent.py:3806`):** `run_step3_full_scoring.sh`, `generate_step3_scoring_jobs.py`, and `meta_prediction_optimizer_anti_overfit.py` were inspected only for CLI option parsing and defaults; downstream job generation, worker execution, Step 5 compare children, and `materialize_settings` / `step3_binding` production wiring are out of scope (Stated Limit 3).
- **Unrelated gate/B35 internals:** `agents/walk_forward_gate.py`, `configs/walk_forward_gate.json`, and `tests/test_b35_step2_pin_default.py` beyond `:400-480` were not audited as outside the request scope.
- **Git-ignored/external files:** `logs/e2e_session/OWNER_RULING_*.txt` and host files outside this repository copy were not searched or read.
