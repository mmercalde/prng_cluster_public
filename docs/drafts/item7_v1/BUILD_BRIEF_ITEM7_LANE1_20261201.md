# BUILD BRIEF · Item 7 Lane 1 (gate v1 on CPU) · four build units + one blind test agent · 2026-12-01 (task s37a)

## Prior record

**Searches run** (worktree `/mnt/scratch/tfm_worktrees/sub/20261201-204511-s37a_lane1brief`, HEAD `75dc413`).
Scope SC = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| # | Command (`/bin/grep -rliE <pat> SC`) | Hits |
|---|---|---|
| S1 | `walk_forward_gate\|gate_state` | `to_beta/X-ITEM7-PLAN_R1_ALPHA_REVIEW_REQUEST_plan.md` only (plan text, no code) |
| S2 | `BUILD_BRIEF\|build brief` | `from_beta/X-ITEM7-PLAN_R2_BETA_REVIEW.md` (Q6: "once these conditions are carried into the build brief") |
| S3 | `journal\.jsonl\|instance lock\|journal lock` | 0 |
| S4 | `verdict_release\|horizon_source\|entitlement_due_rule\|slice_close_on\|test_supermartingale` | 0 (named first in the s36d verification report, outside SC) |
| S5 | `Lane 1` | TODO, item 7 R1/R2 requests and reviews, LEDGER, `sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md`, `X-SELFPLAY-NN_R2` and `CHAPTER_2` (other subjects) |
| S6 | `active_settings\|loop-gate-settings` | `X-ITEM7-PLAN_R1_BETA_REVIEW.md` only |
| S7 | `reservation` | item 7 R1/R2 and other subjects (miner, cache policy, GCVM) |
| S8 | `/bin/grep -n "item 7\|Item 7" docs/TODO_CONSOLIDATED.md` | `:59` item 7 row (NOT BUILT; the open questions) |
| S9 | Owner files in main-tree `logs/e2e_session/`, read-only: `OWNER_GO_lane1_after_reboot_20261201.txt` (sha256 prefix `dce1951dd4d0`), `OWNER_DIRECTION_reboot_then_lane1_20261201.txt` (`6eafdc2107ba`), `OWNER_RULING_step23_faults_first_20261201.txt` (`fcad27ce471d`), `OWNER_RECORD_evening_20261201.txt`, `_item7_v3_d1_…`, `_item7_v3_d2_…`, `_item7_q6_stop_…`, `_item7_q11_launch_…`, `_item7_q12_apply_and_gpu_…` | quoted where used |
| S10 | Code read for this brief: grader, walk-forward driver, `utils/step2_config.py`, `utils/step1_screen.py`, `database_system.py`, `window_optimizer.py`, `selfplay_orchestrator.py`, `agents/watcher_loop.py`, `agents/watcher_agent.py`, `agents/watcher_applied_record.py`, `agents/safety/kill_switch.py`, `chapter_13_triggers.py`, `chapter_13_orchestrator.py`, `prediction_generator.py`, `utils/run_finalizer.py`. Two read-only Explore agents mapped the loop/N1 anchors and the reservation entry points; every anchor below that this brief relies on was re-read by the lead in this session or is marked (AG) for an agent read | §2 |
| S11 | The s37b driver agent's prompt (`/mnt/scratch/tfm_worktrees/sub/20261201-204513-s37b_lane1driver.prompt.txt`) and the s36a fix worktree's changed files (`git status`) | §1 |

**Documents that already decide, authorise or record the subject.**

- Plan v3 `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md` §B, §Q1, §Q4, §C Lane 1, §D, §Q10; plan v2 §B.8-B.13 and the Lane 1 file list (`PLAN_ITEM7_v2_20261201.md:391-402`) and gates G01-G32 (`:404-440`).
- Beta R2 `docs/exchange/from_beta/X-ITEM7-PLAN_R2_BETA_REVIEW.md` and its verification
  `/mnt/scratch/tfm_worktrees/sub/20261201-192621-s36d_verifyR2/docs/drafts/item7_v1/VERIFY_BETA_R2_ITEM7_20261201.md` (the "fix" column this brief implements).
- Owner: d1 one PASS closes the slice (`_v3_d1_…:1-2`); d2 one tested cadence, "chagable later" (`_v3_d2_…:1-4`); q6 one durable stop file (`_q6_stop_…`); q11 service started once (`_q11_launch_…`); q12 apply through an active-settings file (`_q12_…`); 18:30 "these are all adjustable parameters- remember we should get the code funtioning THEN find out what is broken" (`OWNER_RECORD_evening_20261201.txt:2`); 19:55 Lane 1 agents after the reboot (`OWNER_DIRECTION_reboot_then_lane1_…`); 20:42 "ok we are back up- please proceed" (`OWNER_GO_lane1_after_reboot_…`).
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:6`, `:269` (owner-accepted; the trial table is telemetry).
- TODO `:58` (N1 writes after `Popen`; item 7 needs launch-intent reconciliation), `:59` (item 7 row).

**Labels.**

| Item | Label |
|---|---|
| Unit split, file ownership, frozen interfaces (§1-§3) | NEW (build organisation; no design change) |
| Every setting in §4 | ALREADY RECORDED as a fix in the s36d verification; its registration here is NEW |
| Q6 lock and pointer structure (§4.2) | ALREADY RECORDED (verification Q6 fix). Its concrete form (`active.json` as the one generation reference) is NEW |
| N1 needs a new source value `gate` (§3.6) | NEW as a code fact (`agents/watcher_applied_record.py:68`, `:436-437`) |
| Selfplay orchestrator fixes no index range (§3.4) | NEW as a code fact; it changes what "reservation at the selfplay entry point" means (plan v3 §B.2b) |
| wf writes `holdout_history.json = draws[T:]` to the dataset end (`e2e_walk_forward.py:913`) | NEW for item 7 (recorded in-code as "nobody upstream reads") |
| `verdict_release` default `continue_only` | **CHANGES what the owner was told on q3** ("20 and 300 as views"); the release rule is NOT RULED (LN-6; `OWNER_RECORD_evening_…:6`). Built as a setting; owner decides the default |
| `entitlement_due_rule`, `retrain_cadence_draws` | inside d2; no ruling changed |
| Q8b-e (two-session live handshake) | ALREADY RECORDED as Lane 3 (verification Q8). **Not in Lane 1** |
| Finding 1 (prior-record rows), Finding 2 (power table), Q9a (D-step Needs) | plan-text edits for plan v4; not build items |

**Not searched.** The host outside the read-only owner files named; ser8 archives; private remotes; project files outside the repository; production run state, ledgers, Optuna DBs; rigs. The producing Step 1 search of thr3030 (its bounds) was not queried: that is U4's first task.

**Rules kept.** Documents only. Tracked files: none edited. One file written: this brief. No commit, push, pipeline, GPU, rig, ssh or relay. No draw value read.

**Yardstick.** This brief organises the build of an instrument. It says nothing about TFM. The hit rate of any setting the gate will compare, on unseen draws: **UNAVAILABLE**.

---

## 0. Reading order for every builder

1. `CLAUDE.md`, `AGENTS.md`.
2. Plan v3 §B.2b-§B.13, §Q1.D, §C Lane 1 table, §D. Plan v2 §B.8-§B.13 and gate text for every row v3 marks "v2 kept".
3. The s36d verification report (path above), all of it.
4. This brief: §1 your unit, §2 frozen interfaces, §4 settings, §5 your gates.

**Owner's order for this work.** Code functioning first, then measure what is broken (18:30). Every Beta R2 point is built as a registered setting with a default, a fixture or a text rule. Nothing is removed or stubbed. A path that needs a switch or module not yet present **refuses with a named error**; it never passes silently (owner rule 2026-11-25, as quoted in the s37b prompt).

**Collision fence (s36a fix, in flight).** s36a edits `ramdisk_preload.sh`, `run_scorer_meta_optimizer.sh`, `run_step3_full_scoring.sh`, `scripts_coordinator.py`, and adds `step23_endpoints.py` (its `git status`). **No Lane 1 unit edits any of those five files.**

---

## 1. The units and their files (disjoint)

The starting proposal holds, with four changes, each forced by the code:

1. **A fifth, small shared file is needed for state I/O and locks** (`agents/walk_forward_gate_io.py`). Gate core, apply path and CLI all write the journal and read STOP. It belongs to **U3**, because the lock order and commit point (Q6) are U3's subject. U3 delivers it **first** (milestone M0, §2.1 is its full contract), so U2 imports a real module, not a copy.
2. **The CLI file and config file go to U2;** U3's commands (`--rollback`, `--stop`, `--clear-stop`, `--reconcile`) are thin calls from the CLI into U3 functions with frozen names (§2.4). One file, one owner.
3. **The wf-side reservation call sites are in U1's files.** U1 is fixed (s37b). U1 places one named call (`utils.gate_reservation.check_range`, §2.3) that refuses if the module is absent. U4 provides the module. If s37b's report names the call differently, **U1's name governs** and U4 adds the alias.
4. **The selfplay orchestrator has no index range to check.** It reads a survivors file (`selfplay_orchestrator.py:241`, `:824-827`) and passes `sieve_params` as `--key value` to the coordinator (`:897-899`) (AG). Its "reservation" check is therefore on those `sieve_params` (window/offset keys) and on the survivors input's generation horizon. The only index-range selfplay interface is `selfplay_window` in wf (`e2e_walk_forward.py:812-835`), which has no production caller (only the selftest `:730`, AG) — it is a U1 call site.

| Unit | Agent | Files it may create or edit (nobody else touches them) |
|---|---|---|
| **U1 driver** (FIXED, s37b) | s37b | `scripts/diagnostics/e2e_walk_forward.py`, `e2e_step3_harness.py`, `e2e_step5_shim.py`, `e2e_walk_forward_selftest.py`; `tests/fixtures/wf_gate/u1/` |
| **U2 gate core** | new | `agents/walk_forward_gate.py` (new), `agents/walk_forward_gate_stats.py` (new: both legs, recompute, calibration harness), `scripts/walk_forward_gate.py` (new CLI), `configs/walk_forward_gate.json` (new), `.gitignore` (two lines, owner-by-hand), `tests/test_walk_forward_gate_core.py`, `tests/test_walk_forward_gate_stats.py`, `tests/fixtures/wf_gate/u2/` |
| **U3 apply path** | new | `agents/walk_forward_gate_io.py` (new, M0), `agents/walk_forward_gate_apply.py` (new), `agents/watcher_loop.py`, `agents/watcher_agent.py`, `agents/watcher_applied_record.py` (all three owner-by-hand), `tests/test_walk_forward_gate_apply.py`, `tests/test_walk_forward_gate_loop_hook.py`, `tests/fixtures/wf_gate/u3/` |
| **U4 reservation and horizon** | new | `utils/gate_reservation.py` (new), `utils/search_horizon.py` (new), `utils/step2_provenance.py` (new), `scripts/diagnostics/e2e_step2_local.py` (new: local Step 2 route), `utils/step1_screen.py`, `selfplay_orchestrator.py`, `window_optimizer.py` (the split at `:1286-1293` only), `scripts/diagnostics/e2e_build_run_copy.py`, `tests/test_gate_reservation.py`, `tests/test_search_horizon.py`, `tests/test_step2_provenance.py`, `tests/fixtures/wf_gate/u4/` |
| **T blind test agent** | new | `tests/test_walk_forward_gate_blind.py`, `tests/fixtures/wf_gate/blind/`. Reads this brief, plan v3 and the verification report only; **reads no unit's code** until its tests are written |

Files **no unit edits**: the grader, `pool_contract.py`, `prediction_generator.py`, Chapter 13 (`chapter_13_*.py`), `utils/step2_config.py`, `scorer_trial_worker.py`, `generate_scorer_jobs.py`, Step 5, `agent_manifests/` (no manifest change is needed: the new loop option is argparse in `watcher_agent.py`, §3.6), `distributed_config.json`, and the s36a set above.

**A U1 follow-up (U1b) is needed and is not in s37b's prompt.** v2's driver options `--retrain-arms`, `--stale-lag` (`v2:394`) and the reservation call sites are not in s37b's list. The stale-arm half of G28 and wf's call sites for G11/G13c fall to U1b, a second round on U1's files after s37b reports. It does not block U2-U4.

---

## 2. Frozen interfaces

Python ≥ 3.10. Every JSON file is written canonical (`json.dumps(obj, sort_keys=True, separators=(",", ":"))`, ASCII) unless it is a human file. Every sha256 is lowercase hex of the file bytes. Times are UTC ISO-8601 with `Z`. All paths in records are absolute strings. Every error class below subclasses `GateError(Exception)` defined in `agents/walk_forward_gate_io.py`, and carries `.code` (the UPPER_SNAKE name shown).

### 2.1 `agents/walk_forward_gate_io.py` (U3, milestone M0)

```python
class GateError(Exception): code: str            # base; str(e) = f"{code}: {detail}"
class LockBusy(GateError): code = "LOCK_BUSY"
class StopPresent(GateError): code = "STOP_PRESENT"
class JournalCorrupt(GateError): code = "JOURNAL_CORRUPT"
class StateRootRefused(GateError): code = "STATE_ROOT_REFUSED"   # under /tmp, /dev/shm, the main tree

@dataclass(frozen=True)
class GatePaths:
    root: Path                 # config "state_root", default "<repo>/gate_state"
    journal: Path              # root/journal.jsonl
    journal_lock: Path         # root/.journal.lock
    instance_lock: Path        # root/.instance.lock
    stop: Path                 # config "stop_file", default root/STOP
    stop_history: Path         # root/stop_history.jsonl
    active: Path               # root/active.json         (the one generation reference, §4.2)
    blobs: Path                # root/blobs/<sha256>      (write-once, mode 0444)
    checkpoints: Path          # root/checkpoints/<checkpoint_id>/
    staging: Path              # root/staging/<decision_id>/
    tries: Path                # root/tries/<slice>/<try_index>/    (SEALED scope, §4.1)
    exposures: Path            # root/gate_exposures.jsonl
    inspected: Path            # root/inspected_ranges.jsonl        (outside ledger, R13)
    requests: Path             # root/requests.jsonl

def gate_paths(cfg: dict, repo_root: Path) -> GatePaths
def atomic_write_json(path: Path, obj) -> str                # temp, fsync, os.replace, dir fsync; returns sha256
def append_jsonl_fsync(path: Path, obj) -> str               # one line, fsync file; returns line sha256
def put_blob(paths: GatePaths, src_bytes: bytes) -> str      # write-once; existing blob must match; returns sha256
def read_blob(paths: GatePaths, sha: str) -> bytes            # re-hash; mismatch -> GateError("BLOB_MISMATCH")
@contextmanager
def instance_lock(paths, *, role: str, block: bool = False)   # flock LOCK_EX; held for --serve life or one --test
@contextmanager
def journal_lock(paths, *, timeout_s: float)                  # flock LOCK_EX; SHORT sections only; never across a child
def journal_append(paths, rec: dict) -> dict                  # caller MUST hold journal_lock; adds seq, time_utc, prev_sha
def journal_read(paths) -> list[dict]                         # verifies the prev_sha chain; JournalCorrupt on break
def stop_present(paths) -> dict | None                        # gate STOP file OR /tmp/agent_halt (kill_switch.py:60)
def write_stop(paths, *, reason: str, who: str) -> dict       # NO journal lock; atomic write + stop_history line
def clear_stop(paths, *, reason: str, who: str = "owner") -> dict
```

Lock order (Q6): `instance_lock` → loop `WorkspaceClaim` (`agents/watcher_loop.py:412-442`, `<ws>/.loop_workspace.claim`) → `journal_lock`. Nobody acquires a lock earlier in that list while holding a later one. `write_stop` takes **no** lock.

**Journal record** (one per line), common fields: `{"schema":"tfm.gate.journal.v1","seq":int,"time_utc":str,"prev_sha256":str,"type":str,"decision_id":str|null,"slice":str|null,"try_index":int|null, ...type fields}`. Types (each owned by the unit that writes it):

| `type` | Writer | Type fields |
|---|---|---|
| `TRY_DECLARED` | U2 | `declaration_sha256`, `reuse_node_id`, `node_alpha`, `request_id\|null` |
| `TRY_ENDED` | U2 | `verdict` (`PASS\|FAIL\|INSUFFICIENT\|ERROR`), `gate_result_sha256\|null`, `published` (`PASS\|CONTINUE`), `slice_state` (`OPEN\|CLOSED`) — the PASS and the slice closure are **one line** (Finding 3) |
| `SLICE_EXPOSURE_READ` | U2 | `who`, `reason` (an owner read of sealed detail; closes the slice to promotional tries, Q1) |
| `REQUEST_SEEN` | U2 | `request_id`, `request_sha256`, `class` (`ADMITTED\|PRE_INTAKE\|FOREIGN_WORKSPACE\|REPLAY\|STOPPED\|DUPLICATE\|RATE_LIMITED\|NOT_ENTITLED\|REGIME_ROUTE_OFF`) |
| `INTAKE_STATE` | U2 | `state` (`SETUP\|LIVE_INTAKE\|STOPPED`), `intake_epoch`, `workspace_id`, `lineage_id` |
| `ENTITLEMENT` | U2 (via U3 call) | `cadence_draws`, `trigger_policy`, `due_rule`, `checkpoint_lineage`, `state` (`standing\|off`) |
| `INTENT` | U3 | `prev_settings_blob`, `prev_checkpoint_id`, `target_settings_blob`, `child_argv_sha256` (list), `kind` (`settings\|retrain`) |
| `STAGING_CLAIM` | U3 | `staging_dir` (durable claim before any child, Q6) |
| `STAGED` | U3 | `checkpoint_id`, `scored_sha256`, `sidecar_sha256`, `model_sha256`, `histories_sha256` (per Step 3/5, Q10b) |
| `COMMITTED` | U3 | `generation` (int, +1), `active_sha256` — **the single commit point** |
| `CONFIRMED` | U3 | `cycle_id`, `seal_sha256`, `sidecar_sha256`, `scored_file_sha256`, `model_step2_config_sha256` |
| `FAILED` / `PASS_STALE` / `ABORTED` | U3 | `reason`, `stage` |
| `COOLDOWN_RESET` | U3 | `cycle_id` — keyed `(decision_id, cycle_id)`, idempotent (Q5d) |
| `ROLLBACK_INTENT` … `ROLLBACK_CONFIRMED` | U3 | as INTENT…CONFIRMED, `rolls_back` = decision id |

### 2.2 U1 → U2: the driver's result file (s37b defines; these fields are required)

U1's report gives the exact shape. U2 needs at least the following; if U1's names differ, U1's names govern and U2 maps them. U2 must refuse (`WF_RESULT_INCOMPLETE`) if any is missing.

`<wf_out>/ARMS_RESULT.json`, schema name chosen by U1 (proposed `tfm.wf.arms_result.v1`):
`run_record_sha256`, `dataset_sha256`, `gate_declaration_sha256` (the declaration wf was given and re-hashed), `device_declared`, `origins: [{origin, b_i, b_next, arms: [{arm_id, role, config_id, pool_size, pools_path, pools_sha256, step2: {apply, config_blob_sha256|null, consumed_sha256: {step3, step5, vote}}, device_readback: {step3, step5, vote}, history_sha256: {train, labels}}]}]`.

The driver's **own** development grades and logs stay in its out-dir. The gate runs wf with `--out-dir <repo>/data/wf_gate/<slice>/try_<i>/` (wf refuses any out-dir outside `<repo>/data`, `e2e_walk_forward.py:1498-1499`), and **that folder is in the sealed scope** (§4.1) because it holds per-draw development rows and headlines (`e2e_walk_forward.py:1254-1303`).

### 2.3 U4 module interfaces

```python
# utils/gate_reservation.py  -- light import (json, hashlib, pathlib only); no agents/ import
class ReservationError(Exception): code: str   # RESERVATION_MISSING, RESERVATION_OVERLAP, DATASET_MISMATCH,
                                               # KEY_MAP_UNVERIFIED, ACTIVE_SLICE_OUTSIDE_TRY, SIEVE_PARAMS_OVERLAP
def load_reservation(config_path: Path | None = None) -> dict   # default <repo>/configs/walk_forward_gate.json;
                                                                 # reads only "slices" and "reservation"; missing -> RESERVATION_MISSING
def check_range(start: int, end: int, *, purpose: str, dataset_path: Path | None = None,
                dataset_sha256: str | None = None, gate_try: dict | None = None,
                config_path: Path | None = None) -> None        # half-open; refuses overlap with any sealed slice,
                                                                 # or the active slice unless gate_try names it
def check_dataset(dataset_path: Path, *, purpose: str, config_path=None) -> dict   # sha match, else key-prefix
                                                                 # verification against date_session_map (Q3); returns binding
def date_session_map_sha256(rows: list[dict]) -> str              # sha256 of canonical [[date, session], ...]; no draw values
```

`purpose` is one of `wf_frame`, `wf_selfplay_window`, `wf_split`, `step1_screen`, `step1_split`, `step3_label_block`, `selfplay_sieve_params`, `gate_try`. `gate_try` = `{"slice": "A", "try_index": i, "declaration_sha256": ...}`; U4 checks the declaration file exists under the gate's tries folder and its sha matches (no import of U2).

```python
# utils/search_horizon.py
class HorizonError(Exception): code: str       # HORIZON_UNKNOWN, HORIZON_AFTER_SLICE, HORIZON_INSIDE_SLICE, PARENT_CHAIN_BROKEN
def horizon_exclusive(generation_dir: Path, *, source: str, dataset_path: Path,
                      search_bounds: dict | None = None, trial_db: Path | None = None) -> dict
# returns {"horizon_exclusive": int, "source": str, "per_generation": [{generation_id, horizon_exclusive, source}],
#          "cross_check": {"trial_table": int|null, "agrees": bool|null}, "mapping_rule": str, "inputs_sha256": {...}}
# max over the parent chain (utils/run_finalizer.py:1662-1667 parent_generation_id); unknown -> HORIZON_UNKNOWN
def check_against_slice(h: dict, slice_start: int, slice_end: int) -> None   # t >= max(h, slice_start); after-slice refused
```

```python
# utils/step2_provenance.py
class ProvenanceError(Exception): code: str    # NO_PROVENANCE, HORIZON_IN_SLICE, A_DERIVED_SELECTION_INPUT,
                                               # WINNER_MISMATCH, NPZ_MISMATCH, SEARCH_SPACE_MISMATCH, STUDY_SNAPSHOT_MISMATCH
def validate_step2_proposal(config_path: Path, *, expect_npz: Path, provenance_path: Path,
                            slice_start: int, reservation: dict) -> dict
# wraps utils.step2_config.load_pinned(config_path, expect_npz=expect_npz)  (step2_config.py:321) and then:
# expect_npz REQUIRED (Q10a); pinned.search_space_matches_current is not True -> SEARCH_SPACE_MISMATCH (refuse, not report);
# provenance record (schema tfm.step2.provenance.v1, §B.6a) checked; winner recomputed from the study snapshot.
# Returns {"config_sha256", "pin_digest", "provenance_sha256", "npz_sha256", "horizon_exclusive"}.
```

Provenance record `tfm.step2.provenance.v1` (written by `e2e_step2_local.py`, checked by `validate_step2_proposal`): `producer: {worker_sha256, job_generator_sha256, objective_version}`, `study: {name, db_path, db_sha256_at_selection, n_trials, sampler, seed, budget, search_space_sha256}`, `selection_rule: "best_value_ties_lowest_trial"` (fixed before generation), `objective_inputs: {npz_sha256, generation_id, horizon_exclusive}`, `selection_inputs: [{path, sha256, derived_from_ranges: [[s,e]]}]`, `config_sha256`, `pin_digest`. Histories are **not** bound in the pin check (Step 2 does not read them, `scorer_trial_worker.py:590-591`); Steps 3 and 5 are bound per cycle to the histories they consumed (Q10b, U3 `STAGED.histories_sha256`).

`scripts/diagnostics/e2e_step2_local.py` (local Step 2 route, OQ-5 (b)): runs `generate_scorer_jobs.py` and each job's `scorer_trial_worker.py <npz> <train> <holdout> <trial_id> --params-json J` (`:603-607`, AG) **locally, with `cwd` and `HOME` set to its own run folder**, because the worker writes `~/distributed_prng_analysis/scorer_trial_results/` (`scorer_trial_worker.py:559-563`, AG). The route refuses to start unless `os.path.realpath` of that resolved write path is under its run folder (no write to the main tree). It then calls `write_config_and_pin` (`utils/step2_config.py:250`) into its run folder and writes the provenance record. It never calls `run_scorer_meta_optimizer.sh` (s36a fence; that script pushes to rigs, `:188-203`).

### 2.4 U2 module interface (consumed by the CLI, U3, T)

```python
# agents/walk_forward_gate.py
def load_gate_config(path: Path) -> dict          # schema tfm.gate.config.v1; unknown key -> CONFIG_UNKNOWN_KEY
def status(paths, cfg) -> dict                     # PUBLISHED view only: per slice tries_used, state, published verdicts
def declare_try(paths, cfg, challenger: dict, *, request_id=None) -> dict   # validation (§B.9 1-5) BEFORE any journal line
def run_try(paths, cfg, decl: dict) -> dict        # runs wf, per-origin counted grades, aggregate, GATE_RESULT, TRY_ENDED
def intake_poll(paths, cfg, loop_runs_dir: Path) -> list[dict]   # REQUEST_SEEN lines
def serve(paths, cfg, *, poll_seconds: float) -> int             # holds instance_lock for life; never the journal lock across a child
# errors: TRY_REFUSED (with .reason), SLICE_SPENT, SLICE_CLOSED, SLICE_SEALED, ALLOWLIST_REFUSED,
#         WF_RESULT_INCOMPLETE, AGGREGATE_REFUSED, CALIBRATION_MISSING, FLEET_ROUTE_OFF
```

```python
# agents/walk_forward_gate_apply.py  (U3)
def reconcile(paths, cfg) -> dict                          # every start: finish/abort open decisions from the journal
def apply_pass(paths, cfg, try_ended: dict) -> dict        # G34 stale check -> INTENT, or PASS_STALE / refused (apply off, N1 off, STOP)
def rollback(paths, cfg, *, reason: str) -> dict
def loop_cycle_hook(ws, paths, cfg, ctx: dict) -> dict     # called by watcher_loop at cycle start, inside WorkspaceClaim:
                                                           # returns {"params_merge": {...}, "active_sha256", "decision_id",
                                                           #          "rebuild": bool, "n1_source": "gate:<decision_id>"|None}
def loop_after_step(ws, paths, cfg, ctx, step: int, result: dict) -> None   # STAGED / COMMITTED / COOLDOWN_RESET
def loop_readback(ws, paths, cfg, ctx, seal_records: list) -> dict          # CONFIRMED or FAILED
def record_entitlement(paths, cfg, **fields) -> dict
def entitlement_due(ws, paths, cfg, ctx) -> bool          # per entitlement_due_rule (§4); never reads the primary trigger type
# errors: APPLY_OFF, N1_OFF, PASS_STALE, NOT_PASS, CHECKPOINT_MISSING, REBUILD_FAILED, READBACK_MISMATCH, N1_LOCK_TIMEOUT
```

CLI `scripts/walk_forward_gate.py` (U2 file): `--config PATH` (default `configs/walk_forward_gate.json`), `--test CHALLENGER.json`, `--serve`, `--status`, `--rollback --reason`, `--stop --reason --who`, `--clear-stop --reason` (owner), `--reconcile`, `--read-sealed --slice S --reason` (records `SLICE_EXPOSURE_READ` before printing anything). **Every command calls `reconcile()` first**, except `--stop`, which calls only `write_stop()` (Q6). Exit codes: 0 done; 2 refused (nothing written); 3 a try ended `ERROR`; 4 STOP present; 5 lock busy.

### 2.5 Files under `gate_state/` (schemas)

| File | Schema | Writer | Notes |
|---|---|---|---|
| `journal.jsonl` | `tfm.gate.journal.v1` | U2, U3 via `journal_append` | §2.1 |
| `active.json` | `tfm.gate.active.v1` | U3 only | `{generation, decision_id, settings_blob_sha256, settings: {step2_apply, step2_config}, checkpoint_id, checkpoint_sha256, entitlement: {...}\|null}` — **one file names both**; readers use nothing else (Q6c) |
| `blobs/<sha>` | raw bytes | `put_blob` | write-once |
| `checkpoints/<id>/` | copy of the loop checkpoint (`tfm.loop.training_checkpoint.v1`, `agents/watcher_loop.py:41`, fields `:863-868`) plus sidecar, model, scored file | U3 | write-once; `id` = sha256 of the checkpoint JSON |
| `tries/<slice>/<i>/declaration.json` | `tfm.gate.declaration.v1` | U2 | written and fsynced, then `TRY_DECLARED` |
| `tries/<slice>/<i>/grade/<arm>/origin_<j>/` | grader output (`tfm.e2e.grade_summary.v1`, `per_draw.jsonl`) | grader child via U2 | SEALED; child stdout/stderr to `…/grader.log` in the same folder |
| `tries/<slice>/<i>/gate_result.json` | `tfm.gate_result.v1` (plan §B.7 item 6) | U2 | SEALED; `TRY_ENDED` carries its sha only |
| `gate_exposures.jsonl` | `tfm.gate.exposure.v1` `{slice, try_index, span:[s,e], state: OPEN\|CLOSED}` | U2 | whole declared span written before grading (G12) |
| `inspected_ranges.jsonl` | `tfm.gate.inspected.v1` `{span, source, sha256_of_seed_list}` | U2 (seeded from AUD1) | R13 list for counted grades |
| `requests.jsonl` | mirror of `REQUEST_SEEN` | U2 | convenience; journal governs |
| `STOP`, `stop_history.jsonl` | `tfm.gate.stop.v1` `{set_utc, who, reason, epoch}` | U3 `write_stop` | path under `/tmp` refused at config load |

The grader is called exactly as wf calls it (`e2e_walk_forward.py:1254-1265`) but with `--mode counted`, a gate-written grade block **without** `"mode": "development"` (R22 refuses that in counted mode, `e2e_grader.py:105`), `--arms` naming one arm with its origin's `config_id` and `previously_inspected_blocks` = the outside ledger only, and `--per-draw-detail off`. Rows U2 aggregates come from `per_draw.jsonl` (fields `e2e_grader.py:1035-1039`: `arm_id, config_id, combined_index, date, session, data_cutoff_index, pool_sha256, k_raw, k, …, hit, status`). U2 never reads `above_chance` or the headline (G10 mutant d).

---

## 3. What each unit builds (beyond plan v3, which governs)

### 3.1 U1 (fixed; s37b)
As its prompt. Items the lead should pass to s37b (or to U1b) from Beta R2: G07 must check **consumer-side hashes of the effective bytes** (Step 3, Step 5, vote report the sha of the config they loaded), not an argv path or log line (verification Q10; Beta Q10). Device read-back per child, including a declared-`cuda` child that ran on CPU (G29 b). wf writes `holdout_history.json = draws[T:]` to the dataset end (`e2e_walk_forward.py:913`): with the reservation on, that file holds sealed B rows; U1b either truncates it at the active slice end or records it as an input-trace item (G13c).

### 3.2 U2 gate core
Plan v3 §B.3, §B.7, §B.7a, §B.8, §B.9 (items 1-6, calling U4's `validate_step2_proposal` for item 2-3), §B.12, §Q1.B/D, plus §4 settings `verdict_release`, `pass_test`, `calibration_*`, `slice_close_on`, `intake_*`, `c13_request_min_interval_days`. Statistics in `walk_forward_gate_stats.py`: chance leg exact binomial at `k/1000`; paired leg `binom.sf(disc-1, nd, 0.5)` (same formula as `e2e_grader.py:873-874`); `block_signflip`; `test_supermartingale` (Beta Q2: factors `1 + λ_t (h_c − h_i)`, predictable `0 ≤ λ_t ≤ 1`, reject at `1/node_alpha`; λ rule declared in config). Calibration harness G19b runs the gate's own pools→verdict code path.

### 3.3 U3 apply path
Plan v3 §B.10, §B.11, §2.1 above, and §4.2. Loop hook in `watcher_loop.py`: at `LoopRunner.pin` (`:1393`), after `ck = load_checkpoint(self.ws)` (`:1437`) and before `ctx["params"] = self._params(ctx)` (`:1474`), call `loop_cycle_hook` when `--loop-gate-settings <state_root>` is given (absent = today, byte-identical). Merge allowlisted keys into `ctx["params"]` before `context_sha256` (`:1475`). Routine cycles run `[6]` (`:1020`); a gate rebuild cycle runs `(3, 5, 6)`, which `validate_steps` already admits (`:1035`, `:60`), on a new non-approval route that writes Step 5's checkpoint **into staging** (not `checkpoint_from_step5` on the live pointer, `:855`, `:1613-1619`). Readback extends `readback` (`:1622-1641`) with the decision's identities; the seal has no `checkpoint_sha256` (`prediction_generator.py`, none found, AG), so CONFIRMED compares `w2_input.sidecar_sha256`, `training_input_binding.scored_file_sha256` and `model_step2_config_sha256` (`prediction_generator.py:1238-1241`, AG).
N1 (`watcher_applied_record.py`): add `"gate"` handling — today `SETTING_SOURCES` (`:68`) has no gate value and `set_param_sources` silently drops unknown sources (`:436-437`), so `gate:<id>` would be recorded as `operator`. Add source `gate` plus a `source_ref` field (`gate:<decision_id>`), keep schema readers backward compatible. Add a durable **intent row before `Popen`** for gate-applied launches (today `arm_launch` `:627` then rows in `launched` `:633` after `Popen`, `watcher_agent.py:3118-3141`), and make `lock_timeout` **refuse** a gate-applied launch (today it logs and the child runs, `_write` `:773`, `_fail` `:790`). Non-gate launches unchanged.
`record_cooldown` (`watcher_loop.py:1849-1857`) ignores `cycle_id`; the gate retrain path writes `COOLDOWN_RESET (d, cycle_id)` and resets only if that key is not yet in the journal (Q5d).
`watcher_agent.py`: argparse `--loop-gate-settings` next to the loop options (`:4165-4168`), passed to the loop.

### 3.4 U4 reservation and horizon
Entry points, each calling `check_range` / `check_dataset` with no flag and no off switch:

| Entry point | Where | What is checked |
|---|---|---|
| Step 1 screen | `utils/step1_screen.py` `check_block` (`:243-261`) and `build_screen_plan` (`:426-480`) | a selection block overlapping a sealed slice is refused **in `check_block`**, not by merging into `confirmation_blocks` (that would be refused at `:462-465`, since A starts before `selection_end_max`). Dataset bound by `check_dataset` |
| Step 1 split | `window_optimizer.py:1286-1293` | the holdout `[split, N)` and the dataset are checked; train is not a label range |
| Step 3 label block (e2e) | `scripts/diagnostics/e2e_build_run_copy.py` `build` (`:227`, label block `:291-294`, AG) | `[T+ls, T+ls+lc)` |
| selfplay | `selfplay_orchestrator.py:897-899` | `sieve_params` keys that set a window/offset, mapped to combined indices; unknown mapping refuses (`SIEVE_PARAMS_OVERLAP` / `KEY_MAP_UNVERIFIED`) |
| wf frame, wf `selfplay_window`, wf split | U1 files, call sites by U1/U1b | §2.3 `purpose` values |

Horizon (`horizon_source`, §4). First task: find the producing Step 1 search of thr3030 and record its bounds or `HORIZON_UNKNOWN`; report, do not guess. Local Step 2 route and provenance as §2.3.

### 3.5 T blind test agent
Writes, from this brief, plan v3 and the verification report only, one black-box test per gate claim and per §4 setting, through the CLI (§2.4) and the frozen module names. Its tests run red until the units merge; that is expected. It reports which names it could not reach.

### 3.6 Owner-by-hand files (agents edit in their worktree; the lead lands them only with the owner's word)

| File | Unit | Why |
|---|---|---|
| `agents/watcher_loop.py` | U3 | loop hook, rebuild route, readback, cooldown key |
| `agents/watcher_agent.py` | U3 | `--loop-gate-settings`; fail-closed N1 for gate launches |
| `agents/watcher_applied_record.py` | U3 | `gate` source, `source_ref`, intent before `Popen`, refuse on timeout |
| `.gitignore` | U2 | `gate_state/` and `data/wf_gate/` (neither is ignored today: `git check-ignore` returned nothing) |
| `agent_manifests/` | none | no manifest change needed; if a unit finds one, it stops and reports |

---

## 4. Beta R2 points as settings, fixtures or text rules

All new keys live in `configs/walk_forward_gate.json` (U2) unless noted. Every key is read at config load; an unknown value refuses. The verification report's fix column is followed; where it says "owner", the default is marked PENDING OWNER (§6).

### 4.1 Registered settings

| Beta point | Key | Values (default **bold**) | Unit | Gate / fixture |
|---|---|---|---|---|
| Q1 reuse transcript | `verdict_release` | **`continue_only`** \| `full` — every non-PASS is published as `CONTINUE`; subtype, p-values, rows, views and child stdout stay sealed until the slice closes | U2 | G19c (a) views readable; (b) a chooser that branches on subtype; (c) grader stdout outside the seal; (d) wf dev-grade output outside the seal; (e) early owner read not recorded / not closing the slice |
| Q1 | text rule | every grader and wf child's stdout and stderr go to a log file inside the sealed try folder; `--status` and the service log print only `PASS`/`CONTINUE`, try index and timing; `--read-sealed` records `SLICE_EXPOSURE_READ` first and closes the slice to further promotional tries | U2 | G19c |
| Q2 dependence | `pass_test` | **`per_draw_exact`** \| `block_signflip` \| `test_supermartingale` | U2 | G19b |
| Q2 | `supermartingale_lambda` | **`{"rule":"fixed","value":0.5}`** | U2 | G19b |
| Q2 | `calibration_replicates` | **20000** per scenario | U2 | G19b |
| Q2 | `calibration_rule` | **`upper95_le_node_alpha`** (exact one-sided Clopper-Pearson); Beta's caution recorded: a valid near-boundary test can fail it | U2 | G19b |
| Q2 | `calibration_scenarios` | **required:** `N0`, `one_true_leg_paired`, `one_true_leg_chance`, `repeat_rho_0.01`, `repeat_rho_0.05`, `cross_origin_correlation`, `session_heterogeneity`, `real_arm_regenerated`; **report-only (boundary):** `beta_block_case`, `adaptive_overlap_composite` | U2 | G19b; Beta's composite fixture (5,026 draws, 6×628 + 2×629, switch when running paired tail ≤ 0.005) is built and **must reproduce ≈1.9 % for `per_draw_exact`** (s36d: 1.90-1.92 %) and ≤ node α for `test_supermartingale` |
| Q2 | `promotion_requires_calibration` | **true** — no `INTENT` from a PASS unless the selected `pass_test` has a passing calibration record for the try's geometry | U2 (check), U3 (refuse) | G19b mutant: an anti-conservative test (one-sided at 2α) must fail; G21 (c) apply without calibration |
| Q3 horizon | `horizon_source` | `search_record` \| **`search_bounds`** \| `trial_table` — max over the parent chain; unknown refuses; the trial table is a cross-check only (`INSERT OR IGNORE`, `database_system.py:493`; skipped when `n_parallel>1`, `window_optimizer_bayesian.py:316`) | U4 | G13 + fixtures (e) clean-looking incomplete ledger, (f) later parent horizon |
| Q3 | `reservation_dataset_match` | **`sha_or_key_prefix`** \| `sha_only` — a copy or append is admitted only if its `(date, session)` key map verifies against the reserved map; positions are never carried across an unverified lineage change | U4 | G11 (dataset mismatch / append fixture) |
| Q5 retrain | `entitlement_due_rule` | **`counter`** \| `all_triggers` — due when `runs_since_retrain ≥ cadence` (or `N_DRAWS` in `metrics.all_triggers`); never the primary trigger type (`chapter_13_triggers.py:407-436`) | U3 | G28 (c) due rule reads the primary type; fixtures: two periods, a no-grade draw, a simultaneous CONSECUTIVE_MISSES, a crash between checkpoint commit and cooldown persistence |
| Q5 / d2 | `retrain_cadence_draws` | **`null`** → the retrain-policy try refuses (`CADENCE_UNSET`) until the owner sets the measured number | U2 | G27 (c) try with cadence null |
| Q10 Step 2 | `step2_expect_npz` | **`required`** | U4 (U2 calls) | G20 (b) |
| Q10 | `step2_search_space_mismatch` | **`refuse`** \| `report` | U4 | G20 (c) |
| Finding 3 | `slice_close_on` | **`verdict`** — the PASS and `slice_state: CLOSED` are one journal line | U2 | G15 (b)-(f) |
| Q9 / F2 | `intake_requires_try1_declared` | **true** | U2 | G35 |
| OQ-2 | `c13_request_min_interval_days` | **7** | U2 | G30 |

### 4.2 Q6, the small structural fix (U3, with U2 using it)

1. **Two locks.** `instance_lock` (one `--serve` or one `--test`, held for its life) and `journal_lock` (short critical sections: append one record, or read-decide-append). **No child process runs while `journal_lock` is held.** Before Steps 3→5 start, U3 writes `STAGING_CLAIM` and releases the journal lock.
2. **STOP without the journal lock.** `--stop` calls `write_stop()` only: atomic write of `STOP` and one `stop_history.jsonl` line. It never waits on the service.
3. **STOP rechecked before `COMMITTED`.** Under `journal_lock`, immediately before appending `COMMITTED`, `stop_present()` is read; present → `ABORTED` (staging deleted, live untouched). Also rechecked at `INTENT` and at dequeue of any request or retrain order.
4. **One generation reference.** `COMMITTED` is followed by writing the checkpoint copy and then `active.json` (`os.replace`, one file naming both the settings blob and the checkpoint id/sha). The loop's own pointer `loop_runs/training_checkpoint.json` (`agents/watcher_loop.py:49`, `:267`) is updated to the staged checkpoint **before** `active.json`; a reader in gate mode reads `active.json` once, then requires the loop pointer's sha to equal `active.checkpoint_sha256`, else it calls `reconcile()` and does not run. `--status`, G34 and rollback read `active.json` only.
5. **STOP epochs.** Requests are classified by `created_at` and cycle against `stop_history.jsonl` intervals, so a request made during STOP is still `STOPPED` if first read after the clear (Q9c).

Gates (U3): G25 (f) `--stop` during a blocked child completes before the child is released; (g) rollback during STOP; (h) reader paused between the two writes sees a coherent old or new pair (mutant: two-file switch with no reference); (i) lock order violated. G33 covers crash between every pair of writes.

### 4.3 Not in Lane 1
- **Q8b-e** (two-session seal/grade/release policy, `live_publication_unit`) — **Lane 3**. Q8a (K3 accepted states, delay origin) and Q8f (H18 mutants) — Lane 3.
- Finding 1 (two P2 rows), Finding 2 (relabel S5 as paired-only; recompute the AND on 5,026 draws), Q9a (D8 and D11 need D3, D4) — plan v4 text.
- Q7 (2b record contents, two invocations sharing the card lock) — Lane 2.

---

## 5. Gates and mutants, one unit each

"(i)" = integration: the test lives in the named unit but goes green only after the merge; the lead's fresh-copy proof runs it.

| Gate | Unit | Mutants (plan v3 §C, plus Beta R2) |
|---|---|---|
| G01 control | U1 | v3 |
| G02-G06 | U1 | v2 |
| G07 | U1 | v3 (a)-(c); consumer-side hash, not argv (Q10) |
| G07b | U4 | v3 (a)-(c); (d) hand-edited config with a valid pin refused; (e) winner not recomputable from the study snapshot |
| G07c | U4 (i, runs U1) | v3 |
| G08 | U1: (a)-(d) refused before any run. U2: (e) the same four checks at aggregation (B.7 step 5) | |
| G09 | U2: try line and declaration fsynced before wf. U1: wf re-hashes the declaration and refuses a change | v2 |
| G10 | U2: (a)-(d) of v3. U1: per-origin pool files and `ARMS_RESULT.json` | |
| G10b | U2 | v3 |
| G11 | U4: one mutant per U4 entry point (§3.4); U1b (i): wf frame, `selfplay_window`, wf split | |
| G12 | U2 | v3 (a)-(c); (d) closed slice's exposures not moved to the outside ledger |
| G13 | U4 | v3 (a)-(d); (e) incomplete trial ledger; (f) later parent horizon |
| G13b | U4 (function only; case G is Lane 2) | v3 |
| G13c | U4 (i, runs U1) | per origin: perturb `[b_i, end)`, keep the prefix; always perturb B during A; (b) arm inheriting a full-history derivative |
| G14 | U4: no-flag calls on B. U2: (b) `--test` on B | |
| G15 | U2 | (a) crash leaves no line; (b) A try after PASS with apply deferred; (c) after PASS_STALE; (d) after FAILED; (e) after restart; (f) concurrent intake opens B |
| G16-G18 | U2 | v2 |
| G19, G19b, G19c | U2 | §4.1 |
| G20 | U2 (calls U4) | v3 (a)-(e) |
| G21 | U3 | v3 (a)-(b); (c) apply without calibration record |
| G22 | U3 | v3; (b) N1 records `gate` as `operator` (today's drop, `:436-437`) |
| G23 | U3 | v3 (a)-(c); (d) dispatch evidence not compared with the intent row |
| G24 | U3 | v3 |
| G25 | U3 | v3 cases plus §4.2 (f)-(i) |
| G26 | U2 | v2 |
| G27 | U2 | v2/v3; (c) cadence null |
| G28 | U1b: (a) stale arm uses the fresh winner. U3: (b) counter not reset; (c) due rule reads primary; (d) reset not idempotent on `(d, cycle_id)` | |
| G29 | U1 | v3 |
| G30 | U2 | v2 |
| G31 | U2 (argv audit of every gate child) | v2 |
| G32 | U3 (i, runs U1, U2) | v3 (a)-(c) |
| G33 | U3 | v3 |
| G34 | U3 | v3 |
| G35 | U2 | v3; (b) STOP-epoch late discovery; (c) same workspace, stale epoch; (d) wrong lineage; (e) uncounted grade; (f) restart; try-1 slot rechecked at dequeue |

Every gate is red on old code except the controls G01 and G31's route-off part (plan v3 §C). Each builder runs **only its own test files**, side by side in separate folders. The full suite list (incl. `e2e_walk_forward_selftest.py` 108/108 and every suite of a touched file: `test_item4c_history_binding.py` for `watcher_loop.py`, the loop replay fixtures `tests/fixtures/loop_replay/`) runs once, in the lead's fresh-copy proof. Then an attack agent that wrote none of it, then Beta.

---

## 6. PENDING OWNER, and the default used so the build is not blocked

| # | Open item | Default in the build | Where recorded open |
|---|---|---|---|
| P1 | Release rule: what is visible between tries | `verdict_release: continue_only` (more than plan v3's "verdicts shown at once"; per Beta Q1) | LN-6; `OWNER_RECORD_evening_…:6` |
| P2 | Whether WATCHER may change the gate's own settings | no code path writes `configs/walk_forward_gate.json`; WATCHER only reads | `OWNER_RECORD_evening_…:3` |
| P3 | OQ-2 weekly limit | `c13_request_min_interval_days: 7` | plan v3 §F |
| P4 | OQ-4 intake on after try 1 is declared | `intake_requires_try1_declared: true` | plan v3 §F |
| P5 | OQ-5 where the try-1 study runs | the local route is **built**; running it is an owner go | plan v3 §F |
| P6 | The retrain cadence number (d2: "comes back to the owner") | `retrain_cadence_draws: null` → refuses | `_v3_d2_…:2` |
| P7 | Which calibration scenarios must pass before promotion | §4.1 `calibration_scenarios` split; `promotion_requires_calibration: true` | Beta Q2; plan v3 BQ2-2 |
| P8 | `pass_test` if calibration fails | stays `per_draw_exact`; promotion unavailable until a valid test is selected | Beta Q2 |
| P9 | `horizon_source` default and an unknown thr3030 horizon | `search_bounds`; unknown refuses try 1 | Beta Q3 |
| P10 | Automatic stop clearing | none; owner-only `--clear-stop` | `_q6_stop_…:2` |
| P11 | Lead-level: pooled sessions, `n_min` 1,000, finish-line reading | as plan v3 | plan v3 §A |
| P12 | Landing the owner-by-hand files (§3.6) | edited in worktrees only | CLAUDE.md §1; plan v3 §C "Owner must do" |

**Note on authority.** TODO `:59` lists "build Lane 1 with those three as settings, or plan v4 and the last Beta round first" as NOT RULED. The owner's 19:55 direction and 20:42 "ok we are back up- please proceed" start the Lane 1 build agents; the 18:30 words make points 1-3 settings. This brief reads them that way. Plan v4 and the last Beta round are not dropped: Finding 1, Finding 2 and Q9a are plan-text items for v4.

---

## 7. Open facts for builders (UNVERIFIED here)

- The producing Step 1 search of thr3030 and its bounds (U4 first task).
- Whether s37b's call-site and result-file names match §2.2/§2.3 (lead reconciles on its report).
- Whether drift fires on every cycle in live diagnostics (affects how often `entitlement_due_rule: counter` is needed; verification Q5c).
- The loop's `--loop-histories pinned` path (`watcher_loop.py:1452`) under a gate rebuild: which histories Steps 3 and 5 consume is recorded in `STAGED.histories_sha256`; its equality with the cycle's pinned histories is a U3 test, not yet read in detail.
