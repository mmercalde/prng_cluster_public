# X-B39-S149 · R1 · GEMINI REVIEW

Filed by `scripts/gemini_relay.py` from Gemini's answer, unedited below the line. Not binding; holds nothing (owner ruling, 2026-11-26).

- Reviewer: Gemini `gemini-4-hydrogen-xhigh`, Antigravity CLI, mode `plan`, read-only on a copy
- Date: 2026-12-06 16:30 PST
- Request: `docs/exchange/to_gemini/X-B39-S149_R1_ALPHA_DESIGN_s149_checkpoint.md` (sha256 `4bb9cf703d8e3ccacd519a2932a0895209e7b399463b5399d07f805404b76a0c`)
- Copy reviewed: working tree at HEAD `1af34abb23e82822b1141e37c8e4656a8330283b` with 1 uncommitted or untracked entries, 3245 files; left out: `docs/exchange/from_beta/`, `docs/exchange/from_gemini/`, `docs/exchange/LEDGER.md`, `docs/exchange/DEFERRED.md`, `docs/exchange/GEMINI_LEDGER.md`
- Owner approval (from the request): Michael, 2026-12-06 16:20 PST, "Put this fix in front of beta first. But I think my tokens are spent for the 5 hr window. I want this put in front of another model before we begin. Can we relay to.gemini or DeepSeek? They can sub for codex this time"
- Run: conversation `077fa8aa-44a6-40f3-9451-16e9f0dcddfe`, 544 s, tokens 813202, commands run 34, denied actions 0
- Copy changed during the run: no

---

## 1. Positions table

| Question | Position | Severity |
| --- | --- | --- |
| 1 | SUGGESTION | — |
| 2 | NO OBJECTION | — |
| 3 | NO OBJECTION | — |
| 4 | OBJECTION | LIVE — As specified, the callback test can pass vacuously on 1af34ab unless process cwd, a COMPLETE study.best_trial, and record 'seed' keys are constrained, and it omits the flush-below-threshold-to-finalizer seam. |

---

## 2. Reasoning

### Question 1 (SUGGESTION)

- **Why 1 to 9 survivors (and any 1–9 post-flush tail) trigger `PublicationError`:** In `window_optimizer_integration_final.py:307` `_FLUSH_EVERY` defaults to `int(_os_flush.environ.get("PRNG_FLUSH_EVERY", "10"))` (`10`), and `_FLUSH_CLEAR_IN_MEMORY` is `True` at `window_optimizer_integration_final.py:475`. In `_flush_npz_incremental` (`window_optimizer_integration_final.py:765-767`), whenever `len(bidi) - _flush_last_count < _FLUSH_EVERY`, the function returns early without flushing, so `accumulator["bidirectional"] = []` at `window_optimizer_integration_final.py:837` does not run. On the `--strategy bayesian` / `optimize_window` path (`window_optimizer.py:1108`, `window_optimizer.py:482-483`, `window_optimizer_integration_final.py:3721`, `window_optimizer_bayesian.py:983-1003`), `save_best_so_far` enters `if _best_trial_exists:` (`window_optimizer_bayesian.py:200-204`), sees `if _bidi:` (`window_optimizer_bayesian.py:235-236`), and executes `window_optimizer_bayesian.py:244-294`, writing `_accum_npz = 'bidirectional_survivors_all.npz'` and `_binary_npz = 'bidirectional_survivors_binary.npz'` via `_os_ckpt.replace(...)` as regular files in the run root. Any existing D3.5 compatibility symlinks are replaced, so `_bootstrap_root_aliases` (`utils/run_finalizer.py:1400-1418`) sees `not os.path.islink(alias)` at `utils/run_finalizer.py:1406` and raises `PublicationError`. (When `PRNG_FLUSH_EVERY=1`, or when a single-trial run hits `>= 10` survivors and flushes cleanly in one shot, `accumulator['bidirectional']` is cleared to `[]`, so `_bidi` is empty and S149 does not write.)
- **Sufficiency on the optimization path:** Replacing `window_optimizer_bayesian.py:233-300` with a log line **is sufficient** on `run_bayesian_optimization` / `optimize_window` (including `OptunaRandomSearch` via `window_optimizer_bayesian.py:1137-1156` and `OptunaBayesianSearch` via `window_optimizer_bayesian.py:983-1003`) to stop Step 1 from creating regular files at those two names for 1–9 survivors (or any post-flush 1–9 tail), assuming the run root does not already hold a leftover regular file from before the run (`utils/run_finalizer.py:1406-1412`). `_flush_npz_incremental` writes only under `.s172_checkpoint/<run_id>/` (`utils/checkpoint_d6_2.py:182-184`, `window_optimizer_integration_final.py:785-824`) and enforces `_flush_assert_not_alias` (`window_optimizer_integration_final.py:432-433,523-541,792-793`), `_partition_worker` (`n_parallel > 1`, `window_optimizer_integration_final.py:3164`) passes no callbacks, `window_optimizer_bayesian.py:303-310` writes only JSON (`output_survivors_path`), `zmq_sqlite_coordinator.py:190-214` writes `payload_dir/<chunk_id>.npz`, and `--strategy random|grid|evolutionary` (`window_optimizer.py:2411-2470`) fail closed at `require_supported_strategy` (`window_optimizer_integration_final.py:3719`, `window_optimizer.py:1741-1749`).
- **Defect — another Step 1 path CAN write `bidirectional_survivors_binary.npz` directly (contradicting Prior record item 6):**
  - **What goes wrong:** Alpha's literal grep missed dynamic path construction in `run_with_config` (`window_optimizer.py:1450-1733`), reached via `window_optimizer.py --config-file ...` (`window_optimizer.py:2472-2495`). With default `output_survivors='bidirectional_survivors.json'` (`window_optimizer.py:1455`, CLI default at `window_optimizer.py:1768`), `window_optimizer.py:1688-1695` runs `convert_survivors_to_binary.py bidirectional_survivors.json`. `convert_survivors_to_binary.py:288` computes `output_path = input_path.parent / f"{input_path.stem}_binary.npz"` (`bidirectional_survivors_binary.npz`) and writes directly via `np.savez` (`convert_survivors_to_binary.py:104`, when 0 survivors) or `np.savez_compressed` (`convert_survivors_to_binary.py:201`, when >0 survivors) without checking `os.path.islink` or calling `utils/run_finalizer.py`. In a clean run root it leaves a regular `bidirectional_survivors_binary.npz` that makes any later `finalize_run` raise `PublicationError` at `utils/run_finalizer.py:1406-1412`; in a root where D3.5 symlinks already exist, it follows the symlink and mutates `.s172_accumulator/current/bidirectional_survivors_binary.npz` outside `finalize_run`.
  - **Concrete triggering input:** `python3 window_optimizer.py --config-file optimal_window_config.json --lottery-file daily3.json` in a directory without D3.5 symlinks (writes regular `bidirectional_survivors_binary.npz`), followed by any `optimize_window` run in that directory (`PublicationError`).
  - **Confidence:** high.
  - **Smallest change (in words):** Explicitly mark `--config-file` (`run_with_config` / `convert_survivors_to_binary.py`) out of scope for B39 if leaving it for D3.0-B (`docs/TODO_CONSOLIDATED.md:507`), or make `convert_survivors_to_binary.py` / `run_with_config` fail closed when the target path matches or symlinks to a finalizer-owned alias (do not silently overwrite through the symlink). Correct Prior record item 6 accordingly.

### Question 2 (NO OBJECTION)

- Nothing during Step 1 outside the S149 block itself reads `bidirectional_survivors_all.npz` or `bidirectional_survivors_binary.npz`.
- **D6.2 checkpoint and resume:** `_prepare_checkpoint_run_context` (`window_optimizer_integration_final.py:1055-1071`) calls `_recover_checkpoint` (`utils/checkpoint_d6_2.py:1050-1102`), which reads only `.s172_checkpoint/<run_id>/incremental_survivors_all.npz` (`MEMBER_A_NAME`) and `incremental_survivors_binary.npz` (`MEMBER_B_NAME`) defined at `utils/checkpoint_d6_2.py:182-184` (where `MEMBER_B_NAME` is the sole recovery payload at `utils/checkpoint_d6_2.py:1066-1071`).
- **Finalizer & in-run readers:** Prior generation reads in `finalize_run` (`utils/run_finalizer.py:1622-1638`) resolve `.s172_accumulator/current` inside `.s172_accumulator/generations/`, not the root symlinks; `_bootstrap_root_aliases` (`utils/run_finalizer.py:1400-1418`) inspects only link existence and symlink target text (`os.readlink`). Coverage logging in `window_optimizer.py:1160` reads `results['best_result']['bidirectional_survivors']` from memory, and `window_optimizer_bayesian.py:303-310` reads `trial.user_attrs`. Only `window_optimizer_bayesian.py:261-273` itself read `bidirectional_survivors_all.npz` (and doing so dropped 20 of 24 canonical fields into `_from_prior` stubs at `window_optimizer_bayesian.py:270-271`).
- **Post-Step-1 scripts:** `sweep_test.sh:149` and Steps 2–6 consumers read those aliases only after `finalize_run` has published them. Removing S149 breaks no Step 1 or D6.2 resume reader (only retaining the explicit Proposed Change #2 caveat that an unflushed mid-run tail `< PRNG_FLUSH_EVERY` is not persisted if the process crashes before `finalize_run`).

### Question 3 (NO OBJECTION)

- `window_optimizer_bayesian.py:233-300` reads `survivor_accumulator.get('bidirectional', [])` without mutating it, so replacing it with a log line leaves `survivor_accumulator` identical at `window_optimizer_integration_final.py:3933` (`_raw_candidates_d3_5 = _checkpoint_finalizer_input(survivor_accumulator)`) and `window_optimizer_integration_final.py:4048` (`_finalize_run_d3_5`).
- **Flush-on case (`_active_flush_run_context()` returns `_ctx is not None`, installed by `optimize_window` at `window_optimizer_integration_final.py:3604-3615`):**
  - `_build_test_result_from_pw` (`window_optimizer_integration_final.py:1266`, used by both PWC at `:2310` and ZMQ at `:2375`) and `_build_test_result_from_miner` (`window_optimizer_integration_final.py:1364`, used by miner at `:2250`) call `_flush_npz_incremental(accumulator, ...)`. Flushed batches (`>= _FLUSH_EVERY`) are validated pre-compaction (`window_optimizer_integration_final.py:803-808`), reconciled into `_ctx.cumulative` (`window_optimizer_integration_final.py:815`, `utils/checkpoint_d6_2.py:1423`), and cleared from memory (`window_optimizer_integration_final.py:831-838`); failed flushes (`OSError`/`Exception` at `:850-873`) and unflushed tails `< _FLUSH_EVERY` (`:765-767`) stay in `accumulator['bidirectional']`. Legacy `run_bidirectional_test` (`window_optimizer_integration_final.py:2540-2652`) and `n_parallel > 1` partition workers (`window_optimizer_integration_final.py:3089-3170,3445-3446`) never clear memory into checkpoints during search, so all records remain in `survivor_accumulator['bidirectional']` when `_ctx` is installed at `:3615`.
  - At end of run, `_checkpoint_finalizer_input(survivor_accumulator)` (`window_optimizer_integration_final.py:897-910`) validates `_tail` through `_validate_new_raw_records` (`:904-909`) and returns `_reconcile_candidates(_ctx.cumulative, _tail)` (`:910`). Note for precision: `reconcile` (`utils/checkpoint_d6_2.py:818-864`) compacts losing duplicate candidates per seed via `_select_l2_winners` (`:864`), so `finalize_run` receives every canonical **L2-winning** bidirectional record across snapshot + tail (producing identical 22-array certified output and L2 winners at `utils/run_finalizer.py:1613`, while `raw_candidate_count` reflects post-compaction records as documented in `window_optimizer_integration_final.py:892-895`).
- **No-flush-context case (`_ctx is None`):**
  - Whenever `new_since_last >= _FLUSH_EVERY`, `_flush_npz_incremental` (`window_optimizer_integration_final.py:770-783`) logs an error, increments `_flush_failure_count`, returns early, and clears nothing; when `< _FLUSH_EVERY`, it returns at `:766-767` and clears nothing. `_checkpoint_finalizer_input` checks `if _ctx is None: return _tail` (`window_optimizer_integration_final.py:898-900`), handing `finalize_run` the entire uncompacted `accumulator['bidirectional']` list (`utils/run_finalizer.py:1605`).

### Question 4 (OBJECTION — LIVE)

- **Summary:** The proposed test (`docs/exchange/to_gemini/X-B39-S149_R1_ALPHA_DESIGN_s149_checkpoint.md:48-50`) IS a real comparison against `1af34ab` **only if** four unstated runtime details are fixed in the test implementation; as specified, a straightforward test implementation can pass vacuously on `1af34ab` and fail to kill a restored-write mutant.
- **Defect 1 — Unconstrained process CWD:**
  - **What goes wrong:** `window_optimizer_bayesian.py:244-245` hardcodes relative `'bidirectional_survivors_all.npz'` and `'bidirectional_survivors_binary.npz'`, resolving against `os.getcwd()` rather than `Path(output_config_path).parent`. If the test creates symlinks in a temp run root and passes `output_config_path=str(tmp_root / "optimal_window_config.json")` without `os.chdir(tmp_root)`, `1af34ab` writes regular NPZ files into the caller's CWD while leaving `tmp_root`'s symlinks untouched. The test passes vacuously on `1af34ab` and fails to kill the mutant.
  - **Concrete triggering input:** Calling `create_incremental_save_callback(output_config_path=str(tmp_root / "cfg.json"), survivor_accumulator={"bidirectional": [{"seed": 1, "score": 1.0}]})(study, trial)` from the repository root without `os.chdir(tmp_root)`.
  - **Confidence:** high.
  - **Smallest change (in words):** Require `monkeypatch.chdir(tmp_root)` / `os.chdir(tmp_root)` around the callback invocation (and pass relative config/survivor paths matching `OptunaBayesianSearch.run_optimization` at `window_optimizer_bayesian.py:984-986`).
- **Defect 2 — Missing `study.best_trial` precondition (`COMPLETE` trial required):**
  - **What goes wrong:** The S149 block (`window_optimizer_bayesian.py:233-300`) sits inside `if _best_trial_exists:` (`window_optimizer_bayesian.py:200-204`). If the test drives `save_best_so_far` with a stub or empty Optuna `study` whose `study.best_trial` is `None` or raises `ValueError` (e.g., all trials `PRUNED`, or manually calling the callback without committing a `COMPLETE` trial to the study), `:204` is `False` and `1af34ab` takes the `else:` branch (`window_optimizer_bayesian.py:311-319`), never entering the S149 block.
  - **Concrete triggering input:** An Optuna study with 0 `COMPLETE` trials (or only a `PRUNED` trial) passed to `save_best_so_far(study, trial)` while `survivor_accumulator['bidirectional']` has 1 record.
  - **Confidence:** high.
  - **Smallest change (in words):** Drive a real Optuna study that completes at least one trial (`TrialState.COMPLETE`, e.g., `study.optimize(..., n_trials=1, callbacks=[cb])` or `best_trial` populated with `study.best_params`), and assert `PublicationError` or overwritten symlinks explicitly when running the test against the unpatched/mutant write before verifying the post-fix pass.
- **Defect 3 — Missing `'seed'` key silently caught by `try/except`:**
  - **What goes wrong:** `window_optimizer_bayesian.py:251` (`seed = s['seed']`) is wrapped in `try/except Exception` (`window_optimizer_bayesian.py:234,299-300`). Synthetic records missing `'seed'` (e.g., `[{}]` * 9) raise `KeyError`, which `:299-300` catches and logs before any `np.savez_compressed` or `os.replace` runs, leaving the symlinks intact on `1af34ab`.
  - **Concrete triggering input:** `survivor_accumulator = {"bidirectional": [{"id": i} for i in range(9)]}`.
  - **Confidence:** high.
  - **Smallest change (in words):** Populate valid canonical 24-field survivor records (each with `'seed'` and required finalizer fields) in `accumulator["bidirectional"]`.
- **Defect 4 — Over-broad "no regular file appears" assertion & omitted flush-to-finalizer seam:**
  - **What goes wrong:** (a) Inside `if _best_trial_exists:`, `window_optimizer_bayesian.py:225-228` writes `optimal_window_config.json` as a regular file (`window_optimizer_bayesian.py:306-309` can also write `bidirectional_survivors.json`), so asserting no regular file exists anywhere in `tmp_root` fails if `output_config_path` is in `tmp_root`, whereas asserting specifically on the two alias names and `*.ckpt.tmp.npz` avoids false failure while catching leftovers. (b) Driving the callback directly does not exercise `_flush_npz_incremental` (`PRNG_FLUSH_EVERY=10`) skipping at 1 and 9 records (`window_optimizer_integration_final.py:765-767`) nor `_checkpoint_finalizer_input` -> `_finalize_run_d3_5` -> `_bootstrap_root_aliases` (`utils/run_finalizer.py:1400-1418`, `window_optimizer_integration_final.py:3933,4048`) publishing a valid 22-array generation containing all 1 or 9 records without `PublicationError`. (Also note `docs/TODO_CONSOLIDATED.md:204` B43 strict mutant credit: verify the mutant actually executed the restored S149 path and hit the symlink/finalizer assertion.)
  - **Concrete triggering input:** Driving `optimize_window` / `_build_test_result_from_pw` with 1 and 9 canonical survivors at default `PRNG_FLUSH_EVERY=10` and `output_root=tmp_root` vs callback-only harness.
  - **Confidence:** high.
  - **Smallest change (in words):** Narrow the regular-file check to the two NPZ alias paths (plus `.ckpt.tmp.npz`), and add an integration arm that runs `_flush_npz_incremental` (`PRNG_FLUSH_EVERY=10`, 1 and 9 records) -> `save_best_so_far` -> `_checkpoint_finalizer_input` -> `finalize_run` and asserts generation row count, canonical content via symlink, and failure on `1af34ab` / restored-write mutant.

---

## 3. Non-vacuity

Every test, gate, comparison, and guard in the request and reviewed code sections:

1. **Proposed CPU callback test (`docs/exchange/to_gemini/X-B39-S149_R1_ALPHA_DESIGN_s149_checkpoint.md:48-50`):**
   - *Compares:* For **2** boundary record counts (`1` and `9` items in `accumulator["bidirectional"]`), compares filesystem type (`islink`), symlink target (`readlink`), and absence of regular files at **2** root names (`bidirectional_survivors_all.npz`, `bidirectional_survivors_binary.npz`) before vs after callback execution, and compares **1** fixed implementation against **1** restored-write mutant.
   - *Vacuity risk:* As written, **can compare nothing (0 S149 writes executed)** on `1af34ab` if `os.getcwd() != tmp_root`, if `study` has 0 `COMPLETE` trials (`window_optimizer_bayesian.py:200-204`), or if synthetic records lack `'seed'` (`window_optimizer_bayesian.py:251,299-300`). Additionally, "no regular file appears" conflicts with `window_optimizer_bayesian.py:225-228` creating `optimal_window_config.json` in CWD unless scoped to the NPZ/tmp names.
2. **Empirical run comparison in Prior record #7 (`docs/exchange/to_gemini/X-B39-S149_R1_ALPHA_DESIGN_s149_checkpoint.md:28-30`):**
   - *Compares:* **2** live runs (`run06r2_20261206` with `1` bidirectional candidate vs `run06r1b_20261205` with `12,323` rows). Real empirical observation (`1 < 10` skipped `_flush_npz_incremental`; `12,323 >= 10` flushed and cleared `accumulator['bidirectional']`), though note `12,323` only avoided S149 because single-trial flush clears *all* buffered records (`window_optimizer_integration_final.py:765,837`), whereas a multi-trial run leaving a 1–9 post-flush tail still hits S149.
3. **Alpha's repo-wide writer search in Prior record #6 (`docs/exchange/to_gemini/X-B39-S149_R1_ALPHA_DESIGN_s149_checkpoint.md:25-27`):**
   - *Compares:* Static literal grep of active `.py` files against **2** fixed filenames (`bidirectional_survivors_all.npz`, `bidirectional_survivors_binary.npz`). **Compares nothing** on dynamically formed paths (`window_optimizer.py:1692-1695`, `convert_survivors_to_binary.py:288`), which missed `run_with_config` (`--config-file`).
4. **`_best_trial_exists` guard (`window_optimizer_bayesian.py:200-204`):**
   - *Compares:* **1** condition (`study.best_trial is not None`, catching `ValueError`). Guards config/JSON/S149 writes; checks nothing about `survivor_accumulator` or symlink ownership.
5. **`if _bidi:` (`window_optimizer_bayesian.py:235-236`):**
   - *Compares:* Emptiness of **1** list (`len(_bidi) > 0`). Checks nothing about finalizer symlinks (`os.path.islink`) before `os.replace` (`:284,294`).
6. **Flush cadence threshold (`window_optimizer_integration_final.py:765-767`):**
   - *Compares:* `len(bidi) - _flush_last_count` against **1** integer (`_FLUSH_EVERY`, default `10`). Gates D6.2 flush and S166 clear; checks nothing about leaving `< 10` items exposed to `window_optimizer_bayesian.py:235-236`.
7. **`_flush_assert_not_alias` (`window_optimizer_integration_final.py:523-541,792-793`):**
   - *Compares:* **2** checkpoint target paths (`_ACCUM_NPZ`, `_BINARY_NPZ`) by basename and `os.path.realpath` against **2** names in `_FINALIZER_ALIAS_NAMES` (`:432-433`). Non-vacuous for D6.2 checkpoint paths, **compares nothing for S149 or `convert_survivors_to_binary.py`**, which bypass it.
8. **`_checkpoint_finalizer_input` (`window_optimizer_integration_final.py:880-910`):**
   - *Compares:* **1** context presence check (`_ctx is None`): when non-`None`, validates all `len(_tail)` items across the 3 pre-L2 walls (`:904-909`) and reconciles `len(_ctx.cumulative) + len(_tail)` items (`:910`); when `None`, performs **0** validation/reconciliation there (`:899-900`, leaving validation to `finalize_run` at `utils/run_finalizer.py:1605-1610`).
9. **`_bootstrap_root_aliases` (`utils/run_finalizer.py:1400-1418`):**
   - *Compares:* **2** root paths (`ALL_NPZ_NAME`, `BINARY_NPZ_NAME`) against `os.path.lexists`, `os.path.islink`, and `os.readlink == expected` (**2** exact target strings). Non-vacuous, fail-closed on regular files/wrong targets when `finalize_run` runs at Step 1 end, though checks nothing mid-run and does not protect `.s172_accumulator/current/` from tools that follow an existing symlink (`convert_survivors_to_binary.py:201`).
10. **Diagnostics block in Files under review (`window_optimizer_integration_final.py:3944-3965`):**
    - Under `window_optimizer_integration_final.py:3930-3960` listed for review, `:3944-3965` only prints candidate/summary counts and writes `forward_survivors.json` / `reverse_survivors.json` inside a swallowing `try/except`; **it compares nothing** (`window_optimizer_integration_final.py:3936-3942`).

*(No tests or scripts were run in this review per rules; all non-vacuity assessments above are from static inspection.)*

---

## 4. Findings

*(Known recorded items in `docs/` — B38, B39, B43, B104, and D3.0-B at `docs/TODO_CONSOLIDATED.md:199,200,204,265,507` — are treated as statuses rather than new findings.)*

1. **Incomplete `## Prior record` — missed governing documents and missing item labels (`docs/exchange/to_gemini/X-B39-S149_R1_ALPHA_DESIGN_s149_checkpoint.md:8-33`, per `CLAUDE.md:91-113`):**
   - Alpha searched only `docs/TODO_CONSOLIDATED.md` (for `S149`) and active `*.py` files (plus `docs/SESSION_CHANGELOG_20260321_S149.md`), omitting searches of `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING*`, `docs/BACKLOG.md`, and `docs/exchange/` required by `CLAUDE.md:98-101`, and omitting the required per-item labels (`NEW`, `ALREADY RECORDED`, `CHANGES A RULING` per `CLAUDE.md:104-105`).
   - Governing documents directly relevant to this change were missed:
     - `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:14-56` and `docs/SESSION_CHANGELOG_20260729_PHASE5_D6_1.md:15-88` (Team Beta's D6.1 scope-change ruling that established why pre-D3.5 root `.npz` checkpoint writes cause `PublicationError` at `utils/run_finalizer.py:1400-1404` and relocated D6 to `.s172_checkpoint/<run_id>/` while overlooking the duplicate S149 writer in `window_optimizer_bayesian.py`).
     - `docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_1_FLUSH_DURABILITY.md:1-65` and `docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_2_CHECKPOINT_RECONCILIATION.md:280-335` (pre-clear walls, L2 compaction in `reconcile`, and `_checkpoint_finalizer_input` parity contract).
     - `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE5_D3_5.md:276-315` (§7.1/§7.1a specification of the static symlinks and `_bootstrap_root_aliases`).
     - `docs/SESSION_CHANGELOG_20260322_S152.md:16-26` (already cited in `docs/TODO_CONSOLIDATED.md:200`, explaining the wiring/tmp-suffix fixes that first activated `window_optimizer_bayesian.py:232-300`).
     - `docs/TODO_CONSOLIDATED.md:199` (B38: Screen Trial 1 launch 6 failure and `PRNG_FLUSH_EVERY=1` mitigation), `docs/TODO_CONSOLIDATED.md:204` (B43: strict mutant credit rule relevant to Proposed Change #3), `docs/TODO_CONSOLIDATED.md:265` (B104: selfplay sequence placing B39 first), `docs/PROJECT_FILE_CATALOG.md:223-226`, and `docs/exchange/to_beta/X-SELFPLAY-ENGINE_R1_ALPHA_REVIEW_REQUEST_rangeminer_as_selfplay.md:63` (noting B39 affects both foreground Step 1 and selfplay via the shared engine).

2. **Proposed test design has vacuity holes against `1af34ab` and mis-scopes the regular-file check (`docs/exchange/to_gemini/X-B39-S149_R1_ALPHA_DESIGN_s149_checkpoint.md:48-50`, `window_optimizer_bayesian.py:200-300`):**
   - As detailed under Question 4, omitting `os.chdir(tmp_root)`, a `COMPLETE` `study.best_trial`, or `'seed'` keys lets `1af34ab` pass untouched in `tmp_root`; asserting "no regular file appears" generically conflicts with `optimal_window_config.json` (`window_optimizer_bayesian.py:225-228`); and driving only the callback leaves the `_flush_npz_incremental` (<10) -> `_checkpoint_finalizer_input` -> `_finalize_run_d3_5` seam untested.

3. **`run_with_config` (`--config-file`) still writes `bidirectional_survivors_binary.npz` directly (`window_optimizer.py:1688-1695`, `convert_survivors_to_binary.py:104,201,288`):**
   - Refutes Prior record item 6 (`X-B39-S149_R1_ALPHA_DESIGN_s149_checkpoint.md:25-27`). In a clean run root it produces a regular `bidirectional_survivors_binary.npz` (triggering `PublicationError` on a subsequent `optimize_window` finalization); in an already-bootstrapped root it follows the symlink and overwrites `.s172_accumulator/current/bidirectional_survivors_binary.npz` outside `finalize_run`. It also calls `run_bidirectional_test` without installing a D6.2 flush context (`window_optimizer.py:1642-1654`), causing `_flush_npz_incremental` to emit `[S172-D6.2-CHECKPOINT] ERROR` at `window_optimizer_integration_final.py:770-783` if `use_persistent_workers=True` and `>= PRNG_FLUSH_EVERY` survivors accumulate.

4. **Multi-trial post-flush tails of 1 to 9 records also trigger S149, not only trials/runs with 1 to 9 total survivors (`window_optimizer_bayesian.py:235-236`, `window_optimizer_integration_final.py:765-767,831-838`):**
   - Single-trial runs with `>= 10` survivors avoid S149 only because `_flush_npz_incremental` flushes all buffered records on one chunk and resets `accumulator['bidirectional'] = []` (`window_optimizer_integration_final.py:837`). In any multi-trial run where an earlier trial flushed and a later trial adds 1–9 records without reaching `_FLUSH_EVERY`, `if _bidi:` fires and overwrites the D3.5 symlinks — confirming that removing S149 (not just tuning `_FLUSH_EVERY`) is required.

5. **New standalone `.py` test files fail `gate22_coexistence` while uncommitted unless registered (`tests/test_s172_phase4_coordinator.py:1621-1630,2223`):**
   - `window_optimizer_bayesian.py` is already in `gate22_coexistence`'s `allowed` set (`tests/test_s172_phase4_coordinator.py:2223`), whereas creating a new untracked `tests/test_*.py` file for Proposed change #3 will trip `gate22_coexistence` (`git status --porcelain` check on `.py` files) unless added to `allowed` or hosted in an already-allowed module. (Also note `gate32_no_hybrid_skip_wire_in` at `tests/test_s172_phase6_p05_dataset_authority.py:709-721` lists `"window_optimizer_bayesian.py"` in `forbidden`, though its `git diff --stat` pathspec currently inspects only `miner/ window_optimizer.py agents/ utils/ prng_registry.py`.)

6. **Unconditional log replacement in Proposed change #1 adds empty-accumulator log noise (`docs/exchange/to_gemini/X-B39-S149_R1_ALPHA_DESIGN_s149_checkpoint.md:42-44`, `window_optimizer_bayesian.py:233-300`):**
   - Replacing lines `:233-300` with an unconditional `print(...)` inside `if _best_trial_exists:` prints `[S149-CKPT] skipped: ...` on every completed trial even when `survivor_accumulator` is `None` or empty. Logging only when `survivor_accumulator is not None and survivor_accumulator.get('bidirectional')` (or once per run) preserves exact S149 traceability without noisy empty-trial prints.

---

## 5. Not handled

- **Running tests, mutants, or CLI reproductions:** Not executed because repository rules forbid running tests or programs during this review.
- **Git commit history for `1af34ab`:** Not inspected because no `.git` directory is present in this review copy; observations apply to the provided repository working tree.
- **Private state repo and Team Beta's prior exchange replies:** Deliberately absent from this copy and not searched per review instructions.
- **Out-of-scope Step 1 / pipeline topics:** `_FLUSH_EVERY` value selection (`PRNG_FLUSH_EVERY=10`), Optuna pruning/objective thresholds, Steps 2–6 behavior on small survivor counts, and standalone recovery/benchmark scripts (`recover_s165_survivors.py`, `benchmark_step1_stability*.sh`, `apply_*.py`).
