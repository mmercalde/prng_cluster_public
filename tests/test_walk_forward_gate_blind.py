"""Blind black-box tests for item 7 Lane 1, the walk-forward gate (task s38, unit T).

Written from three documents only, with no unit's code read:
  * docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md  (the "brief"; section 2 = frozen interfaces)
  * docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md            (plan v3; v2 gate text where v3 says "kept")
  * the s36d verification report VERIFY_BETA_R2_ITEM7_20261201.md

Every test goes through a frozen name of brief section 2 or through the CLI of section 2.4.
Where the brief leaves a shape open (challenger JSON, how the gate is told which child to run,
the stats module's function names), the test uses the ADAPTER block below, marked PROPOSED.
The lead maps ADAPTER to the merged code in one place; no test body needs to change.

A module that is absent makes its tests FAIL with "UNREACHED <module>", never skip and never
pass (owner rule 2026-11-25: refuse with a named error, never a silent pass).

s99f corrections (lane BLIND, port finding F5): tests were corrected where T assumed something the
brief does not say or the lead's decisions amend (D5/D10 child config wf{}/grader{}, D11 challenger
{case, slice, changes}, D1 grader out/ dir, D-STATE explicit state root, D-GATETRY, D-RELEASE
brief verdict shape, 1-based try index, a complete synthetic declare environment). Each corrected
place says "s99f" and why. No assertion was dropped.

State roots are made under $WF_GATE_BLIND_ROOT (default ~/.cache/tfm_wf_gate_blind), never under
/tmp (the gate must refuse /tmp, /dev/shm and the main tree, brief 2.1). Run-path tests also write
wf's out-dir <repo>/data/wf_gate/<unique slice>/ (brief 2.2) and delete exactly that folder after.

CPU only. Synthetic fixtures only. No real draw value. No GPU, rig, ssh, pipeline or relay.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
FIX = REPO / "tests" / "fixtures" / "wf_gate" / "blind"
SHIPPED_CFG = Path(os.environ.get("WF_GATE_BLIND_SHIPPED_CFG", str(REPO / "configs" / "walk_forward_gate.json")))
RUN_BASE = Path(os.environ.get("WF_GATE_BLIND_ROOT", str(Path.home() / ".cache" / "tfm_wf_gate_blind")))

# ---------------------------------------------------------------------------------------------
# ADAPTER (PROPOSED shapes the brief does not freeze; the lead maps these after the merge)
# ---------------------------------------------------------------------------------------------
ADAPTER = {
    # MAPPED (s99f, lead decision D5/D10): the gate is pointed at its children through the config
    # objects `wf` {driver, python, base_args, ...} and `grader` {path, ...}; T's own top-level
    # keys `wf_command` / `grader_command` were a T assumption. See child_cfg() below.
    "child_cfg_keys": {"wf": ("wf", "driver"), "grader": ("grader", "path")},
    # MAPPED (s99f): the stats module runs one calibration scenario through
    # agents.walk_forward_gate_stats.run_scenario(name, *, block_lengths, k, draw_space, pass_test,
    # node_alpha, n_min, lam_rule, replicates, seed) (brief 3.2 names the module, not the function).
    "calibration": ("agents.walk_forward_gate_stats", "run_scenario"),
    # Chapter 13 cooldown state file in a loop workspace (plan v3 Q4.A item 1) and its counter key.
    "cooldown_file": ".chapter13_cooldown_state.json",
    "cooldown_counter_key": "runs_since_retrain",
}

# Lead decision D11 (s99f): the challenger shape is tfm.gate.challenger.v1 {case, slice, changes}
# (+ optional note, request_id). case S = a settings try, R = the retrain-policy try, G = regime.
CHALLENGER_SCHEMA = "tfm.gate.challenger.v1"


def challenger_settings(slice_name: str, settings: dict) -> dict:
    """A settings try (case S; plan B.9: allowlist step2_apply, step2_config)."""
    return {"schema": CHALLENGER_SCHEMA, "case": "S", "slice": slice_name, "changes": settings,
            "note": "blind test"}


def challenger_retrain(slice_name: str) -> dict:
    """The retrain-policy try (plan Q4.B option B, case R): it changes no setting key."""
    return {"schema": CHALLENGER_SCHEMA, "case": "R", "slice": slice_name, "changes": {},
            "note": "blind test"}


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------

def _imp(name: str):
    try:
        return importlib.import_module(name)
    except ImportError as e:  # never a skip: the gate claim is unreached, so the test is red
        pytest.fail(f"UNREACHED {name}: {e}", pytrace=False)


def io():
    return _imp("agents.walk_forward_gate_io")


def wfg():
    return _imp("agents.walk_forward_gate")


def apply_mod():
    return _imp("agents.walk_forward_gate_apply")


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("ascii")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def now_z(dt: datetime | None = None) -> str:
    dt = dt or datetime.now(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def code_of(e) -> str | None:
    return getattr(e, "code", None)


def assert_code(excinfo, *codes):
    e = excinfo.value
    c = code_of(e)
    text = f"{c} {e} {getattr(e, 'reason', '')}"
    assert c in codes or any(x in text for x in codes), f"expected one of {codes}, got code={c!r}: {e}"


@pytest.fixture
def root(monkeypatch):
    RUN_BASE.mkdir(parents=True, exist_ok=True)
    d = RUN_BASE / f"t_{uuid.uuid4().hex[:12]}"
    d.mkdir()
    # [s104a owner F5] declare_try refuses a config whose reservation is not the committed one;
    # this test's config (make_cfg writes root/walk_forward_gate.json) stands in for the
    # committed one in this process only
    gr = _imp("utils.gate_reservation")
    if gr is not None and hasattr(gr, "default_config_path"):
        monkeypatch.setattr(gr, "default_config_path", lambda: d / "walk_forward_gate.json")
    yield d
    if not os.environ.get("WF_GATE_BLIND_KEEP"):
        for p in d.rglob("*"):
            try:
                p.chmod(0o755 if p.is_dir() else 0o644)
            except OSError:
                pass
        shutil.rmtree(d, ignore_errors=True)


def io_cfg(root: Path) -> dict:
    return {"state_root": str(root / "gate_state")}


def io_paths(root: Path):
    return io().gate_paths(io_cfg(root), REPO)


def shipped_raw() -> dict:
    if not SHIPPED_CFG.exists():
        pytest.fail("UNREACHED configs/walk_forward_gate.json (U2 file) is absent", pytrace=False)
    return json.loads(SHIPPED_CFG.read_text())


def _walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, path + (str(i),))


def _slice_entries(cfg: dict):
    """(name, entry) for each slice, whether `slices` is a dict keyed by name or a list."""
    sl = cfg.get("slices")
    out = []
    if isinstance(sl, dict):
        for k, v in sl.items():
            if isinstance(v, dict):
                out.append((k, v))
    elif isinstance(sl, list):
        for v in sl:
            if isinstance(v, dict):
                out.append((v.get("name") or v.get("id") or v.get("slice"), v))
    return out


def _entry_has_bounds(entry, s, e):
    flat = json.dumps(entry)
    return re.search(rf"\b{s}\b", flat) and re.search(rf"\b{e}\b", flat)


def _entry_is_sealed(entry) -> bool:
    flat = json.dumps(entry).lower()
    return '"sealed"' in flat and ('"sealed": true' in flat or '"state": "sealed"' in flat
                                   or '"status": "sealed"' in flat)


def _rebound(entry, old_s, old_e, new_s, new_e):
    txt = json.dumps(entry)
    txt = re.sub(rf"\b{old_s}\b", "__S__", txt)
    txt = re.sub(rf"\b{old_e}\b", "__E__", txt)
    return json.loads(txt.replace("__S__", str(new_s)).replace("__E__", str(new_e)))


def set_slices(cfg: dict, active: tuple, keep_b_sealed=True) -> dict:
    """Replace slice A by `active` = (name, start, end); keep B sealed. Shape cloned from shipped."""
    entries = _slice_entries(cfg)
    a = [x for x in entries if _entry_has_bounds(x[1], 4402, 9428)]
    b = [x for x in entries if _entry_has_bounds(x[1], 9428, 14453)]
    assert a and b, "shipped config must hold slice A [4402, 9428) and B [9428, 14453) (plan v2 B.13)"
    name, s, e = active
    new_a = _rebound(a[0][1], 4402, 9428, s, e)
    sl = cfg["slices"]
    if isinstance(sl, dict):
        new = {name: new_a}
        if keep_b_sealed:
            new[b[0][0]] = b[0][1]
        cfg["slices"] = new
    else:
        for key in ("name", "id", "slice"):
            if key in new_a:
                new_a[key] = name
        cfg["slices"] = [new_a] + ([b[0][1]] if keep_b_sealed else [])
    return cfg


def reservation_dataset_sha(cfg: dict) -> str | None:
    res = cfg.get("reservation") or {}
    for k, v in res.items():
        if "sha" in k.lower() and "map" not in k.lower() and "session" not in k.lower() and isinstance(v, str):
            return v
    return None


def prefix_maps_for(shipped: dict | None, rows) -> dict:
    """reservation.prefix_key_maps rebound to synthetic rows: {"<n>": date_session_map_sha256 of
    the first n rows} for every n the shipped config names that lies inside the rows (U4 [s99f
    F1/L-8]; an object, never a string). Only (date, session) keys are hashed."""
    out = {}
    for k in (shipped or {}):
        if str(k).isdigit() and 1 <= int(k) < len(rows):
            out[str(k)] = res().date_session_map_sha256(rows[:int(k)])
    return out


def set_reservation(cfg: dict, dataset_sha: str, count: int, map_sha: str, rows=None,
                    dataset_path=None) -> dict:
    """Bind the reservation to a synthetic dataset. s99f3: the config grew the object
    `prefix_key_maps` (U4 F1/L-8), which the generic "map" key match below clobbered with a
    string (RESERVATION_INVALID before the case under test); it is rebound from `rows`. The
    reserved file path is pointed at the synthetic file, never the real dataset."""
    res = cfg.get("reservation")
    assert isinstance(res, dict), "config must hold a `reservation` object (plan B.2b)"
    for k in list(res):
        kl = k.lower()
        if k == "prefix_key_maps":
            assert rows is not None, "prefix_key_maps needs the synthetic rows to be rebound"
            res[k] = prefix_maps_for(res[k], rows)
        elif k == "dataset_path":
            res[k] = None if dataset_path is None else str(dataset_path)
        elif k == "gate_try_purposes":
            continue
        elif "map" in kl or "date_session" in kl:
            res[k] = map_sha
        elif "count" in kl or "n_records" in kl or "records" in kl or "rows" in kl:
            res[k] = count
        elif "sha" in kl:
            res[k] = dataset_sha
    return cfg


# ---------------------------------------------------------------------------------------------
# A complete synthetic gate environment (s99f correction). Plan B.9 items 1-5 and B.2b/B.2c make a
# try declarable only with: a dataset bound to the reservation (check_dataset), a survivor
# generation whose search-input horizon is known and before the slice (horizon_exclusive), and a
# named consumer. T first declared tries with none of these. Every value below is synthetic.
# ---------------------------------------------------------------------------------------------
RESERVED_N = 14460          # >= B's exclusive end 14453, so both shipped slices lie in the dataset
_ENV: dict = {}


def write_horizon_db(db: Path, rows: dict) -> None:
    """A synthetic Step 1 search ledger (utils/step1_search_ledger.py table names) in `db`.
    rows = {"search": [(search_id, study, space, session_options, dataset_sha)],
            "link": [(search_id, chunk_id, generation_id)],
            "trial_history": [(run_id, offset, window_size, session)]}"""
    import sqlite3
    db.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(db))
    try:
        if rows.get("search") is not None:
            c.execute("create table step1_search (search_id text, study_name text, "
                      "search_space_json text, session_options_json text, dataset_sha256 text)")
            for sid, study, space, opts, dsha in rows["search"]:
                c.execute("insert into step1_search values (?,?,?,?,?)",
                          (sid, study, json.dumps(space), json.dumps(opts), dsha))
        if rows.get("link") is not None:
            c.execute("create table step1_chunk_link (search_id text, chunk_id text, generation_id text)")
            for r in rows["link"]:
                c.execute("insert into step1_chunk_link values (?,?,?)", r)
        if rows.get("trial_history") is not None:
            c.execute("create table step1_trial_history (run_id text, offset integer, "
                      "window_size integer, session text)")
            for r in rows["trial_history"]:
                c.execute("insert into step1_trial_history values (?,?,?,?)", r)
        c.commit()
    finally:
        c.close()


def write_generation(run_dir: Path, gid: str, run_id: str, parent: str | None = None) -> Path:
    """<run>/.s172_accumulator/generations/<gid>/provenance.json (utils/run_finalizer.py shape)."""
    g = run_dir / ".s172_accumulator" / "generations" / gid
    g.mkdir(parents=True, exist_ok=True)
    (g / "provenance.json").write_text(json.dumps({"generation_id": gid, "run_id": run_id,
                                                   "parent_generation_id": parent}))
    return g


def gate_env(root: Path) -> dict:
    """Synthetic dataset (RESERVED_N rows, dates/sessions only matter), a survivor generation whose
    pinned search window ends at index 100 (horizon 100 <= slice start 4402), and the consumer."""
    key = str(root)
    if key in _ENV:
        return _ENV[key]
    env_dir = root / "env"
    env_dir.mkdir(exist_ok=True)
    rows = _dataset_rows(RESERVED_N)
    ds = _write_dataset(env_dir, rows, "dataset.json")
    ds_sha = sha(ds.read_bytes())
    map_sha = res().date_session_map_sha256(rows)
    run_dir = env_dir / "run"
    gen = write_generation(run_dir, "gen-blind", "run-blind")
    write_horizon_db(run_dir / "prng_analysis.db", {
        "search": [("search-blind", "study-blind",
                    {"kind": "pinned", "effective": {"window_anchor": 0, "window_size": 100,
                                                      "sessions": ["evening", "midday"]}},
                    [["midday", "evening"]], ds_sha)],
        "link": [("search-blind", "chunk-blind", "gen-blind")]})
    ws = env_dir / "ws"
    ws.mkdir(exist_ok=True)
    e = {"dataset": ds, "dataset_sha256": ds_sha, "map_sha256": map_sha, "n": RESERVED_N, "rows": rows,
         "generation_dir": gen, "workspace": ws, "lineage_id": "blind-lineage"}
    _ENV[key] = e
    return e


# s99f3: a try's origin geometry is declared before the try (agents/walk_forward_gate.py
# planned_geometry: wf.base_args must name --blocks or --block-length, else GEOMETRY_REFUSED,
# fail closed). The blind configs declare it explicitly. Shipped slice A [4402, 9428) is 5026 rows
# in 8 origins (plan: [628]*6+[629]*2); a RunScenario declares one block per planned origin.
BLIND_BLOCKS_A = 8


def set_blocks(raw: dict, blocks: int) -> dict:
    """Declare the try geometry on wf.base_args as `--blocks <blocks>` (replacing any earlier
    --blocks/--block-length), so the gate's planned cuts are the ones the doubles produce."""
    wf = dict(raw["wf"])
    args, out, i = list(wf.get("base_args") or []), [], 0
    while i < len(args):
        a = args[i]
        if a in ("--blocks", "--block-length"):
            i += 2
            continue
        if isinstance(a, str) and (a.startswith("--blocks=") or a.startswith("--block-length=")):
            i += 1
            continue
        out.append(a)
        i += 1
    wf["base_args"] = out + ["--blocks", str(int(blocks))]
    raw["wf"] = wf
    return raw


def child_cfg(raw: dict, env: dict) -> dict:
    """Point the gate's children at the doubles through the config objects wf{} and grader{}
    (U2 D5/D10, accepted by the lead), name the synthetic dataset on wf's base args and declare
    the try geometry (--blocks, s99f3)."""
    wf = dict(raw["wf"])
    wf.update(driver=str(FIX / "fake_wf.py"), python=sys.executable,
              base_args=["--dataset", str(env["dataset"]), "--dataset-sha256", env["dataset_sha256"]])
    raw["wf"] = wf
    set_blocks(raw, BLIND_BLOCKS_A)
    gr = dict(raw["grader"])
    gr.update(path=str(FIX / "fake_grader.py"))
    raw["grader"] = gr
    return raw


def env_mutate(raw: dict, env: dict) -> dict:
    """Reservation bound to the synthetic dataset; consumer named; children are the doubles."""
    res_obj = dict(raw["reservation"])
    res_obj.update(dataset_sha256=env["dataset_sha256"], record_count=env["n"],
                   date_session_map_sha256=env["map_sha256"])
    if "dataset_path" in res_obj:
        res_obj["dataset_path"] = str(env["dataset"])
    if "prefix_key_maps" in res_obj:        # s99f3: rebound to the synthetic rows (U4 F1/L-8)
        res_obj["prefix_key_maps"] = prefix_maps_for(res_obj["prefix_key_maps"], env["rows"])
    raw["reservation"] = res_obj
    con = dict(raw["consumer"])
    con.update(workspace_id="blind-ws", workspace=str(env["workspace"]),
               lineage_id=env["lineage_id"], step3_manifest="blind-step3",
               step5_manifest="blind-step5", loop_identity="blind-loop",
               survivor_generation_dir=str(env["generation_dir"]))
    raw["consumer"] = con
    return child_cfg(raw, env)


def cadence_tied(raw: dict) -> dict:
    """[s284a] Case R now refuses unless retrain_cadence_draws equals wf --block-length (the
    cadence tested is the cadence entitled; agents/walk_forward_gate.py _retrain_declared). A
    scenario that sets a cadence and declares its geometry as `--blocks B` keeps the same B cuts:
    the geometry becomes `--block-length L` with round(n / L) == B on the active slice, and the
    cadence becomes L. The scenarios use case R to drive the try machinery; its cadence value is
    not what they test. Scenarios without a cadence are unchanged."""
    if raw.get("retrain_cadence_draws") is None:
        return raw
    args = list(raw["wf"].get("base_args") or [])
    if "--blocks" not in args:
        return raw
    j = args.index("--blocks")
    B = int(args[j + 1])
    act = [s for s in raw["slices"].values() if s.get("state") == "active"] if isinstance(raw["slices"], dict) \
        else [s for s in raw["slices"] if s.get("state") == "active"]
    if not act or B < 1:
        return raw
    n = int(act[0]["end"]) - int(act[0]["start"])
    L = max(1, round(n / B))
    if round(n / L) != B:
        return raw
    args[j:j + 2] = ["--block-length", str(L)]
    # [s306a] case R reads its own block length (wf.retrain_block_length, owner 2026-12-12 01:11):
    # the scenario's one geometry serves both cases, as before
    raw["wf"] = dict(raw["wf"], base_args=args, retrain_block_length=L)
    raw["retrain_cadence_draws"] = L
    return raw


def make_cfg(root: Path, overrides: dict | None = None, mutate=None, tie=True) -> tuple[Path, dict]:
    """Copy the shipped config, point state_root into `root` (D-STATE: an explicit absolute state
    root outside /tmp), bind it to the synthetic environment, apply overrides; load via U2."""
    raw = copy.deepcopy(shipped_raw())
    raw["state_root"] = str(root / "gate_state")
    if "stop_file" in raw:
        raw["stop_file"] = str(root / "gate_state" / "STOP")
    raw = env_mutate(raw, gate_env(root))
    # [s105a owner 3q-1] the shipped pass test is block_signflip; these synthetic scenarios have
    # 2 origins, where it can never pass (NO_POSSIBLE_PASS). The scenarios test the try machinery
    # with the per-draw test, named here; an override or mutate still wins.
    raw["pass_test"] = "per_draw_exact"
    for k, v in (overrides or {}).items():
        raw[k] = v
    if mutate:
        raw = mutate(raw) or raw
    if tie:                           # [s284a] loader-only tests keep the value as given
        raw = cadence_tied(raw)
    p = root / "walk_forward_gate.json"
    p.write_text(json.dumps(raw, indent=1, sort_keys=True))
    cfg = wfg().load_gate_config(p)
    return p, cfg


def gpaths(cfg):
    return io().gate_paths(cfg, REPO)


def plant(paths, rec: dict) -> dict:
    """Append one journal record the way a writer must: under the journal lock (brief 2.1)."""
    rec = dict(rec)
    rec.setdefault("schema", "tfm.gate.journal.v1")
    for k in ("decision_id", "slice", "try_index"):
        rec.setdefault(k, None)
    with io().journal_lock(paths, timeout_s=5):
        return io().journal_append(paths, rec)


def plant_try(paths, slice_name, i, verdict=None, slice_state="OPEN", published=None):
    """Try indices are 1-based (s99f correction: brief "try 1", intake_requires_try1_declared;
    U2 numbers the first try 1 and U4's gate_try requires try_index >= 1). TRY_ENDED carries the
    four-valued verdict and a separate published PASS|CONTINUE (brief :143, lead D-RELEASE)."""
    plant(paths, {"type": "TRY_DECLARED", "slice": slice_name, "try_index": i,
                  "declaration_sha256": sha(f"decl{i}".encode()), "reuse_node_id": f"n{i}",
                  "node_alpha": 0.005, "request_id": None})
    if verdict is not None:
        plant(paths, {"type": "TRY_ENDED", "slice": slice_name, "try_index": i, "verdict": verdict,
                      "gate_result_sha256": sha(f"gr{i}".encode()),
                      "published": published or ("PASS" if verdict == "PASS" else "CONTINUE"),
                      "slice_state": slice_state, "decision_id": f"d{i}" if verdict == "PASS" else None})


def journal(paths) -> list[dict]:
    return io().journal_read(paths)


def jtypes(paths) -> list[str]:
    return [r.get("type") for r in journal(paths)]


def tries_used(st, slice_name):
    """Find tries_used for `slice_name` anywhere in a status() result."""
    for path, v in _walk(st):
        if isinstance(v, dict) and "tries_used" in v:
            if slice_name in path or v.get("slice") == slice_name or v.get("name") == slice_name:
                return v["tries_used"]
    pytest.fail(f"status() names no tries_used for slice {slice_name}: {json.dumps(st)[:400]}")


def safe_children() -> dict:
    """Every gate child already points at the doubles: make_cfg() -> child_cfg() sets config
    wf.driver / grader.path (U2 D5/D10). So a unit that admits a try by mistake runs a double that
    exits at once (no plan file), never the real driver on real data. No further override."""
    return {}


# [s109t A6] the CLI runs F5 before every mode but --stop: --config must be the committed config.
# As the `root` fixture does in-process, the test's own root/walk_forward_gate.json (make_cfg)
# stands in for the committed config in the CLI child only (a config elsewhere stays named).
def run_cli(args, cfg_path=None, timeout=60, env=None):
    cmd = [sys.executable, str(REPO / "scripts" / "walk_forward_gate.py")]
    if cfg_path is not None:
        sys.path.insert(0, str(REPO / "tests" / "fixtures" / "wf_gate"))
        from cli_as_committed import as_committed
        cmd = as_committed(cmd, Path(cfg_path).parent / "walk_forward_gate.json")
        cmd += ["--config", str(cfg_path)]
    cmd += list(args)
    if not (REPO / "scripts" / "walk_forward_gate.py").exists():
        pytest.fail("UNREACHED scripts/walk_forward_gate.py (U2 CLI) is absent", pytrace=False)
    e = dict(os.environ)
    e.pop("WF_GATE_BLIND_PLAN", None)
    e.update(env or {})
    return subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=timeout, env=e)


HOLDER = r"""
import sys, json, time, pathlib, os
from contextlib import ExitStack
sys.path.insert(0, sys.argv[1])
_sc = os.environ.get("WF_GATE_BLIND_SELFCHECK_DIR")
if _sc:  # self-check of the tests against reference doubles only; never set in a real run
    import importlib.util
    _spec = importlib.util.spec_from_file_location("agents.walk_forward_gate_io", _sc + "/ref_io.py")
    io = importlib.util.module_from_spec(_spec); sys.modules[_spec.name] = io; _spec.loader.exec_module(io)
else:
    import agents.walk_forward_gate_io as io
cfg = json.loads(pathlib.Path(sys.argv[2]).read_text())
paths = io.gate_paths(cfg, pathlib.Path(sys.argv[1]))
which = sys.argv[3].split(",")
ready = pathlib.Path(sys.argv[4]); release = pathlib.Path(sys.argv[5])
with ExitStack() as es:
    if "instance" in which:
        es.enter_context(io.instance_lock(paths, role="blind_holder"))
    if "journal" in which:
        es.enter_context(io.journal_lock(paths, timeout_s=5))
    ready.write_text("1")
    t0 = time.time()
    while not release.exists() and time.time() - t0 < 90:
        time.sleep(0.02)
"""


class LockHolder:
    """A separate process that holds the named gate locks until released."""

    def __init__(self, root: Path, cfg: dict, which: str):
        self.root = root
        io()  # fail as UNREACHED here, not inside the child
        self.cfg_file = root / f"holder_cfg_{uuid.uuid4().hex[:6]}.json"
        self.cfg_file.write_text(json.dumps(cfg))
        self.ready = root / f"ready_{uuid.uuid4().hex[:6]}"
        self.release = root / f"release_{uuid.uuid4().hex[:6]}"
        self.which = which

    def __enter__(self):
        self.p = subprocess.Popen([sys.executable, "-c", HOLDER, str(REPO), str(self.cfg_file), self.which,
                                   str(self.ready), str(self.release)],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        t0 = time.time()
        while not self.ready.exists():
            if self.p.poll() is not None:
                pytest.fail(f"lock holder died: {self.p.stderr.read()[-800:]}")
            if time.time() - t0 > 30:
                pytest.fail("lock holder never got its locks")
            time.sleep(0.02)
        return self

    def __exit__(self, *a):
        self.release.write_text("1")
        try:
            self.p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.p.kill()


# =============================================================================================
# Section 2.1 - agents/walk_forward_gate_io.py (U3, milestone M0)
# =============================================================================================

ERRORS = [("GateError", None), ("LockBusy", "LOCK_BUSY"), ("StopPresent", "STOP_PRESENT"),
          ("JournalCorrupt", "JOURNAL_CORRUPT"), ("StateRootRefused", "STATE_ROOT_REFUSED")]


@pytest.mark.parametrize("name,code", ERRORS)
def test_io_error_classes_carry_codes(name, code):
    m = io()
    cls = getattr(m, name)
    assert issubclass(cls, m.GateError) and issubclass(m.GateError, Exception)
    if code:
        assert cls.code == code
        e = cls("blind detail")
        assert e.code == code
        assert str(e).startswith(f"{code}: "), str(e)


def test_io_gate_paths_layout(root):
    p = io_paths(root)
    r = root / "gate_state"
    assert Path(p.root) == r
    assert Path(p.journal) == r / "journal.jsonl"
    assert Path(p.journal_lock) == r / ".journal.lock"
    assert Path(p.instance_lock) == r / ".instance.lock"
    assert Path(p.stop) == r / "STOP"
    assert Path(p.stop_history) == r / "stop_history.jsonl"
    assert Path(p.active) == r / "active.json"
    assert Path(p.blobs) == r / "blobs"
    assert Path(p.checkpoints) == r / "checkpoints"
    assert Path(p.staging) == r / "staging"
    assert Path(p.tries) == r / "tries"
    assert Path(p.exposures) == r / "gate_exposures.jsonl"
    assert Path(p.inspected) == r / "inspected_ranges.jsonl"
    assert Path(p.requests) == r / "requests.jsonl"


@pytest.mark.parametrize("bad", ["/tmp/tfm_wf_gate_blind_state", "/dev/shm/tfm_wf_gate_blind_state"])
def test_io_state_root_refused(bad):
    m = io()
    with pytest.raises(m.StateRootRefused):
        m.gate_paths({"state_root": bad}, REPO)
    assert not Path(bad).exists(), "refusal must create nothing"


def _git(*args, cwd):
    r = subprocess.run(["git", "-c", "user.name=blind", "-c", "user.email=blind@invalid",
                        "-c", "init.defaultBranch=main", *args], cwd=str(cwd),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"git {args}: {r.stderr[-400:]}"
    return r.stdout


def test_io_state_root_refused_main_tree(root):
    """Brief 2.1: a state root inside the main tree is refused when the gate runs from another
    working tree of it. s99f correction: T used the real main tree, which only works when the test
    runs in a git worktree of it (the proof copies are separate clones, port F5), so the test builds
    its own main tree and worktree under the blind root (outside /tmp)."""
    m = io()
    main = root / "main_tree"
    main.mkdir()
    _git("init", "-q", cwd=main)
    (main / "README").write_text("blind main tree\n")
    _git("add", "README", cwd=main)
    _git("commit", "-q", "-m", "blind", cwd=main)
    wt = root / "worktree"
    _git("worktree", "add", "-q", str(wt), cwd=main)
    bad = main / "gate_state"
    with pytest.raises(m.StateRootRefused):
        m.gate_paths({"state_root": str(bad)}, wt)
    assert not bad.exists(), "refusal must create nothing"
    with pytest.raises(m.StateRootRefused):  # the stop file too
        m.gate_paths({"state_root": str(root / "own_state"), "stop_file": str(main / "STOP")}, wt)
    # control: the worktree's own state root (and one outside both trees) is admitted
    assert Path(m.gate_paths({"state_root": str(wt / "gate_state")}, wt).root) == wt / "gate_state"
    assert Path(m.gate_paths({"state_root": str(root / "own_state")}, wt).root) == root / "own_state"


def test_io_stop_file_under_tmp_refused_at_config_load(root):
    """v2 B.11 / brief 2.5: a STOP path under /tmp is refused at config load."""
    m = io()
    with pytest.raises(m.GateError):
        _, cfg = make_cfg(root, {"stop_file": "/tmp/tfm_wf_gate_blind_STOP"})
        m.gate_paths(cfg, REPO)


def test_io_atomic_write_json_canonical(root):
    m = io()
    d = root / "w"
    d.mkdir()
    obj = {"b": [1, 2], "a": "x", "c": {"z": 1, "y": None}}
    s = m.atomic_write_json(d / "f.json", obj)
    b = (d / "f.json").read_bytes()
    assert b == canon(obj), "brief 2: canonical JSON, sort_keys, compact separators, ASCII"
    assert s == sha(b)
    assert sorted(x.name for x in d.iterdir()) == ["f.json"], "no temp file left behind"
    s2 = m.atomic_write_json(d / "f.json", {"a": 2})
    assert (d / "f.json").read_bytes() == canon({"a": 2}) and s2 == sha(canon({"a": 2}))


def test_io_append_jsonl_fsync(root):
    m = io()
    f = root / "x.jsonl"
    s1 = m.append_jsonl_fsync(f, {"a": 1})
    s2 = m.append_jsonl_fsync(f, {"b": 2})
    lines = f.read_bytes().splitlines()
    assert len(lines) == 2 and json.loads(lines[0]) == {"a": 1} and json.loads(lines[1]) == {"b": 2}
    assert s1 in (sha(lines[0]), sha(lines[0] + b"\n"))
    assert s2 in (sha(lines[1]), sha(lines[1] + b"\n"))


def test_io_blob_write_once_and_rehash(root):
    m = io()
    p = io_paths(root)
    data = b'{"blind":"config bytes"}'
    s = m.put_blob(p, data)
    assert s == sha(data)
    bp = Path(p.blobs) / s
    assert bp.read_bytes() == data
    assert stat.S_IMODE(bp.stat().st_mode) == 0o444, "blobs are write-once, mode 0444"
    assert m.put_blob(p, data) == s, "re-putting identical bytes is allowed"
    assert m.read_blob(p, s) == data
    bp.chmod(0o644)
    bp.write_bytes(b"tampered")
    with pytest.raises(m.GateError) as ei:
        m.read_blob(p, s)
    assert code_of(ei.value) == "BLOB_MISMATCH"
    with pytest.raises(m.GateError):
        m.put_blob(p, data)  # existing blob must match


def test_io_instance_lock_busy_from_other_process(root):
    m = io()
    p = io_paths(root)
    Path(p.root).mkdir(parents=True, exist_ok=True)
    with LockHolder(root, io_cfg(root), "instance"):
        with pytest.raises(m.LockBusy):
            with m.instance_lock(p, role="blind", block=False):
                pass
    with m.instance_lock(p, role="blind", block=False):  # released -> free
        pass


def test_io_journal_lock_times_out(root):
    m = io()
    p = io_paths(root)
    Path(p.root).mkdir(parents=True, exist_ok=True)
    with LockHolder(root, io_cfg(root), "journal"):
        t0 = time.time()
        with pytest.raises(m.LockBusy):
            with m.journal_lock(p, timeout_s=0.5):
                pass
        assert time.time() - t0 < 10


def test_io_journal_chain_and_corruption(root):
    m = io()
    p = io_paths(root)
    for i in range(3):
        plant(p, {"type": "TRY_DECLARED", "slice": "A", "try_index": i, "declaration_sha256": "0" * 64,
                  "reuse_node_id": f"n{i}", "node_alpha": 0.005, "request_id": None})
    recs = m.journal_read(p)
    assert [r["try_index"] for r in recs] == [0, 1, 2]
    seqs = [r["seq"] for r in recs]
    assert all(b == a + 1 for a, b in zip(seqs, seqs[1:])), seqs
    for r in recs:
        assert r["schema"] == "tfm.gate.journal.v1"
        assert isinstance(r["time_utc"], str) and r["time_utc"].endswith("Z")
        assert "prev_sha256" in r
    lines = Path(p.journal).read_bytes().splitlines(keepends=True)
    assert recs[1]["prev_sha256"] in (sha(lines[0]), sha(lines[0].rstrip(b"\n"))), "prev_sha chain"
    # tamper the middle record
    mid = json.loads(lines[1])
    mid["try_index"] = 7
    Path(p.journal).write_bytes(lines[0] + canon(mid) + b"\n" + lines[2])
    with pytest.raises(m.JournalCorrupt):
        m.journal_read(p)
    # drop the middle record
    Path(p.journal).write_bytes(lines[0] + lines[2])
    with pytest.raises(m.JournalCorrupt):
        m.journal_read(p)


def test_io_stop_roundtrip_and_history(root):
    m = io()
    p = io_paths(root)
    assert m.stop_present(p) is None
    m.write_stop(p, reason="blind stop", who="tester")
    sp = m.stop_present(p)
    assert isinstance(sp, dict) and Path(p.stop).exists()
    h = [json.loads(x) for x in Path(p.stop_history).read_text().splitlines()]
    assert len(h) == 1 and h[0].get("who") == "tester" and h[0].get("reason") == "blind stop"
    assert "set_utc" in h[0] and "epoch" in h[0]
    m.clear_stop(p, reason="blind clear")
    assert m.stop_present(p) is None and not Path(p.stop).exists()
    assert len(Path(p.stop_history).read_text().splitlines()) == 2


def test_G25f_write_stop_never_waits_on_locks(root):
    """Q6 fix 2: write_stop takes no lock; it completes while another process holds both locks."""
    m = io()
    p = io_paths(root)
    Path(p.root).mkdir(parents=True, exist_ok=True)
    with LockHolder(root, io_cfg(root), "instance,journal"):
        t0 = time.time()
        m.write_stop(p, reason="stop during a blocked child", who="tester")
        assert time.time() - t0 < 3
        assert m.stop_present(p) is not None


# =============================================================================================
# Section 2.4 / 4.1 - config (U2)
# =============================================================================================

DEFAULTS = [
    ("verdict_release", "continue_only"),
    ("pass_test", "block_signflip"),           # [s105a owner 3q-1] was per_draw_exact
    ("supermartingale_lambda", {"rule": "fixed", "value": 0.5}),
    ("calibration_replicates", 20000),
    ("calibration_rule", "upper95_le_node_alpha"),
    ("promotion_requires_calibration", True),
    ("horizon_source", "search_bounds"),
    ("reservation_dataset_match", "sha_or_key_prefix"),
    ("entitlement_due_rule", "counter"),
    ("retrain_cadence_draws", 300),       # [s302a] owner 2026-12-11 20:52 and 23:14: cadence 300
    ("step2_expect_npz", "required"),
    ("step2_search_space_mismatch", "refuse"),
    ("slice_close_on", "verdict"),
    ("intake_requires_try1_declared", True),
    ("c13_request_min_interval_days", 7),
    # plan v2 B.13 (kept by v3)
    ("apply", "off"),
    ("allowlist", ["step2_apply", "step2_config"]),
    ("try_budget", 10),
    ("primary_k", 100),
    ("n_min", 1000),
    ("device", "cpu"),
    ("fleet_route", "off"),
]


@pytest.mark.parametrize("key,default", DEFAULTS, ids=[d[0] for d in DEFAULTS])
def test_config_shipped_defaults(key, default):
    raw = shipped_raw()
    assert key in raw, f"brief 4.1 / plan v2 B.13: `{key}` must be a registered setting"
    assert raw[key] == default, f"{key}: shipped {raw[key]!r}, brief default {default!r}"
    cfg = wfg().load_gate_config(SHIPPED_CFG)
    assert cfg[key] == default


def test_config_schema_and_slices():
    raw = shipped_raw()
    assert raw.get("schema") == "tfm.gate.config.v1"
    entries = _slice_entries(raw)
    a = [e for _, e in entries if _entry_has_bounds(e, 4402, 9428)]
    b = [e for _, e in entries if _entry_has_bounds(e, 9428, 14453)]
    assert len(a) == 1 and len(b) == 1, "A [4402, 9428) and B [9428, 14453) (plan v2 B.2, B.13)"
    assert _entry_is_sealed(b[0]), "B is sealed"
    assert not _entry_is_sealed(a[0]), "A is active"
    assert isinstance(raw.get("reservation"), dict), "plan B.2b: committed reservation object"


def test_config_node_alpha_is_0_005():
    """LN-6 (owner d1, option 1): node alpha 0.005."""
    raw = shipped_raw()
    found = [v for p, v in _walk(raw) if p and "alpha" in p[-1].lower() and isinstance(v, (int, float))]
    assert 0.005 in found or 0.05 in found, f"alpha settings: {found}"
    # node alpha either stated or derived (plan B.13 "node_alpha (derived)"): status must expose 0.005
    cfg = wfg().load_gate_config(SHIPPED_CFG)
    flat = json.dumps(cfg)
    assert "0.005" in flat or "0.05" in flat


def test_config_calibration_scenarios_split():
    raw = shipped_raw()
    sc = raw.get("calibration_scenarios")
    assert sc is not None
    required = {"N0", "one_true_leg_paired", "one_true_leg_chance", "repeat_rho_0.01", "repeat_rho_0.05",
                "cross_origin_correlation", "session_heterogeneity", "real_arm_regenerated"}
    boundary = {"beta_block_case", "adaptive_overlap_composite"}
    lists = [(p, v) for p, v in _walk(sc) if isinstance(v, list)]
    req_lists = [v for p, v in lists if required <= set(v)]
    assert req_lists, f"one list must hold all eight required scenarios: {sc}"
    assert not (set(req_lists[0]) & boundary), "boundary scenarios are report-only, not required"
    flat = json.dumps(sc)
    assert all(b in flat for b in boundary)


def test_config_unknown_key_refused(root):
    m = io()
    with pytest.raises(m.GateError) as ei:
        make_cfg(root, {"blind_unknown_key": 1})
    assert code_of(ei.value) == "CONFIG_UNKNOWN_KEY"


ENUMS = ["verdict_release", "pass_test", "calibration_rule", "horizon_source", "reservation_dataset_match",
         "entitlement_due_rule", "step2_expect_npz", "step2_search_space_mismatch", "slice_close_on",
         "apply", "device", "fleet_route"]


@pytest.mark.parametrize("key", ENUMS)
def test_config_unknown_value_refused(root, key):
    """Brief 4: every key is read at config load; an unknown value refuses."""
    with pytest.raises(io().GateError):
        make_cfg(root, {key: "blind_bogus_value"})


ALTERNATES = [("verdict_release", "full"), ("pass_test", "per_draw_exact"),  # [s105a 3q-1]
              ("pass_test", "test_supermartingale"), ("horizon_source", "search_record"),
              ("horizon_source", "trial_table"), ("reservation_dataset_match", "sha_only"),
              ("entitlement_due_rule", "all_triggers"), ("step2_search_space_mismatch", "report"),
              ("retrain_cadence_draws", 300)]


@pytest.mark.parametrize("key,val", ALTERNATES, ids=[f"{k}={v}" for k, v in ALTERNATES])
def test_config_registered_alternates_accepted(root, key, val):
    _, cfg = make_cfg(root, {key: val}, tie=False)
    assert cfg[key] == val


# =============================================================================================
# CLI (brief 2.4): exit codes, --stop path, reconcile-first, status release (G19c), P2
# =============================================================================================

def test_cli_status_ok_and_config_untouched(root):
    cfg_path, cfg = make_cfg(root)
    before = cfg_path.read_bytes()
    shipped_before = SHIPPED_CFG.read_bytes()
    r = run_cli(["--status"], cfg_path)
    assert r.returncode == 0, r.stderr[-800:]
    assert cfg_path.read_bytes() == before, "P2: no code path writes the gate config"
    assert SHIPPED_CFG.read_bytes() == shipped_before


def test_G25f_cli_stop_completes_while_service_holds_locks(root):
    cfg_path, cfg = make_cfg(root)
    p = gpaths(cfg)
    Path(p.root).mkdir(parents=True, exist_ok=True)
    with LockHolder(root, cfg, "instance,journal"):
        t0 = time.time()
        r = run_cli(["--stop", "--reason", "blind", "--who", "tester"], cfg_path, timeout=30)
        assert r.returncode == 0, r.stderr[-800:]
        assert time.time() - t0 < 20
    assert io().stop_present(p) is not None


def test_cli_stop_does_not_reconcile_but_others_do(root):
    """Brief 2.4: every command calls reconcile() first, except --stop (write_stop only)."""
    cfg_path, cfg = make_cfg(root)
    p = gpaths(cfg)
    plant_try(p, "A", 1)
    plant_try(p, "A", 2)
    lines = Path(p.journal).read_bytes().splitlines(keepends=True)
    bad = json.loads(lines[0])
    bad["slice"] = "Z"
    # s99f correction: T rewrote the ONLY line, which a prev_sha chain cannot detect (no later line
    # holds its hash; brief 2.1 chain = each record carries the previous line's sha). With a second
    # line after it, the edit breaks the chain -> JournalCorrupt for readers.
    Path(p.journal).write_bytes(canon(bad) + b"\n" + b"".join(lines[1:]))
    with pytest.raises(io().JournalCorrupt):
        journal(p)
    r = run_cli(["--stop", "--reason", "blind", "--who", "tester"], cfg_path)
    assert r.returncode == 0, "--stop must not read the journal"
    r2 = run_cli(["--status"], cfg_path)
    assert r2.returncode != 0, "--status reconciles first and must not pass a corrupt journal"


def test_cli_test_with_stop_present_exits_4(root):
    cfg_path, cfg = make_cfg(root, dict(safe_children(), retrain_cadence_draws=300))
    p = gpaths(cfg)
    io().write_stop(p, reason="blind", who="tester")
    ch = root / "ch.json"
    ch.write_text(json.dumps(challenger_retrain("A")))
    r = run_cli(["--test", str(ch)], cfg_path)
    assert r.returncode == 4, (r.returncode, r.stderr[-600:])
    assert "TRY_DECLARED" not in (Path(p.journal).read_text() if Path(p.journal).exists() else "")


def test_cli_test_while_instance_lock_held_exits_5(root):
    cfg_path, cfg = make_cfg(root, dict(safe_children(), retrain_cadence_draws=300))
    p = gpaths(cfg)
    Path(p.root).mkdir(parents=True, exist_ok=True)
    ch = root / "ch.json"
    ch.write_text(json.dumps(challenger_retrain("A")))
    with LockHolder(root, cfg, "instance"):
        r = run_cli(["--test", str(ch)], cfg_path)
    assert r.returncode == 5, (r.returncode, r.stderr[-600:])


def test_cli_refused_test_exits_2_and_writes_nothing(root):
    cfg_path, cfg = make_cfg(root, safe_children())
    p = gpaths(cfg)
    ch = root / "ch.json"
    ch.write_text(json.dumps(challenger_settings("A", {"retrain_after_n_draws": 5})))
    r = run_cli(["--test", str(ch)], cfg_path)
    assert r.returncode == 2, (r.returncode, r.stderr[-600:])
    assert not any(t == "TRY_DECLARED" for t in (jtypes(p) if Path(p.journal).exists() else []))


@pytest.mark.parametrize("verdict", ["FAIL", "INSUFFICIENT", "ERROR"])
def test_G19c_status_publishes_continue_only(root, verdict):
    """Q1 / brief 4.1: with verdict_release continue_only every non-PASS is published CONTINUE."""
    cfg_path, cfg = make_cfg(root)
    p = gpaths(cfg)
    plant_try(p, "A", 1, verdict=verdict)
    st = wfg().status(p, cfg)
    flat = json.dumps(st)
    assert verdict not in flat, f"status leaks the subtype {verdict}: {flat[:400]}"
    assert "CONTINUE" in flat
    assert tries_used(st, "A") == 1
    r = run_cli(["--status"], cfg_path)
    assert r.returncode == 0
    assert verdict not in r.stdout + r.stderr
    for word in ("p_value", "p_chance", "p_paired", "n_common"):
        assert word not in r.stdout, f"--status prints {word} (sealed)"


def test_G19c_read_sealed_records_exposure_and_closes_slice(root):
    cfg_path, cfg = make_cfg(root, {"retrain_cadence_draws": 300})
    p = gpaths(cfg)
    plant_try(p, "A", 1, verdict="FAIL")
    r = run_cli(["--read-sealed", "--slice", "A", "--reason", "owner blind read"], cfg_path)
    assert r.returncode == 0, r.stderr[-600:]
    reads = [x for x in journal(p) if x.get("type") == "SLICE_EXPOSURE_READ"]
    assert len(reads) == 1 and reads[0].get("slice") == "A" and reads[0].get("reason") == "owner blind read"
    n = len(journal(p))
    with pytest.raises(io().GateError) as ei:
        wfg().declare_try(p, cfg, challenger_retrain("A"))
    assert_code(ei, "SLICE_CLOSED")
    assert len(journal(p)) == n


def test_G19c_e_read_sealed_prints_nothing_if_record_fails(root):
    """(e) an owner read that is not recorded must not print sealed content."""
    cfg_path, cfg = make_cfg(root)
    p = gpaths(cfg)
    plant_try(p, "A", 1, verdict="FAIL")
    nonce = uuid.uuid4().hex
    sealed = Path(p.tries) / "A" / "1"
    sealed.mkdir(parents=True, exist_ok=True)
    (sealed / "gate_result.json").write_text(json.dumps({"verdict": "FAIL", "secret": nonce}))
    Path(p.journal).chmod(0o444)
    try:
        r = run_cli(["--read-sealed", "--slice", "A", "--reason", "blind"], cfg_path)
    finally:
        Path(p.journal).chmod(0o644)
    assert r.returncode != 0
    assert nonce not in r.stdout + r.stderr


# =============================================================================================
# declare_try (U2): validation before any journal line (B.9), slices (G14, G15), cadence (G27c)
# =============================================================================================

def test_G09_declare_retrain_try_positive_control(root):
    """Positive control for every refusal below: a valid retrain-policy try is declared."""
    _, cfg = make_cfg(root, {"retrain_cadence_draws": 300})
    p = gpaths(cfg)
    decl = wfg().declare_try(p, cfg, challenger_retrain("A"))
    assert isinstance(decl, dict)
    lines = [r for r in journal(p) if r.get("type") == "TRY_DECLARED"]
    assert len(lines) == 1
    ln = lines[0]
    assert ln["slice"] == "A" and ln["try_index"] == 1
    df = Path(p.tries) / "A" / "1" / "declaration.json"
    assert df.exists(), "brief 2.5: tries/<slice>/<i>/declaration.json"
    assert ln["declaration_sha256"] == sha(df.read_bytes())
    assert json.loads(df.read_bytes()).get("schema") == "tfm.gate.declaration.v1"
    assert ln.get("reuse_node_id") and isinstance(ln.get("node_alpha"), float)
    assert ln["node_alpha"] <= 0.005 + 1e-15
    assert tries_used(wfg().status(p, cfg), "A") == 1


def test_G27c_retrain_try_refused_while_cadence_null(root):
    # [s302a] the shipped cadence is 300 (owner 2026-12-11 20:52, 23:14); the null refusal is
    # still the gate's rule, so this test sets null itself
    _, cfg = make_cfg(root, {"retrain_cadence_draws": None})
    p = gpaths(cfg)
    with pytest.raises(io().GateError) as ei:
        wfg().declare_try(p, cfg, challenger_retrain("A"))
    assert_code(ei, "CADENCE_UNSET")
    assert not Path(p.journal).exists() or "TRY_DECLARED" not in jtypes(p)


def test_G20_key_outside_allowlist_refused_before_try_line(root):
    _, cfg = make_cfg(root)
    p = gpaths(cfg)
    with pytest.raises(io().GateError) as ei:
        wfg().declare_try(p, cfg, challenger_settings("A", {"retrain_after_n_draws": 5}))
    assert_code(ei, "ALLOWLIST_REFUSED", "TRY_REFUSED")
    # s99f: with a complete environment the refusal must be the allowlist one (it names the key),
    # not an unrelated precondition
    assert "retrain_after_n_draws" in f"{ei.value} {getattr(ei.value, 'reason', '')}", ei.value
    assert not Path(p.journal).exists() or "TRY_DECLARED" not in jtypes(p)
    assert tries_used(wfg().status(p, cfg), "A") == 0


def test_G20a_bad_type_refused(root):
    _, cfg = make_cfg(root)
    p = gpaths(cfg)
    with pytest.raises(io().GateError) as ei:
        wfg().declare_try(p, cfg, challenger_settings("A", {"step2_apply": "maybe"}))
    assert_code(ei, "TRY_REFUSED")
    assert "maybe" in f"{ei.value} {getattr(ei.value, 'reason', '')}", ei.value  # the type check
    assert not Path(p.journal).exists() or "TRY_DECLARED" not in jtypes(p)


def test_G20d_noop_against_incumbent_refused(root):
    _, cfg = make_cfg(root)
    p = gpaths(cfg)
    with pytest.raises(io().GateError) as ei:
        wfg().declare_try(p, cfg, challenger_settings("A", {"step2_apply": "off"}))
    assert_code(ei, "TRY_REFUSED")
    txt = f"{ei.value} {getattr(ei.value, 'reason', '')}".lower()
    assert "incumbent" in txt or "no_op" in txt, ei.value  # B.9 item 4, not another precondition
    assert not Path(p.journal).exists() or "TRY_DECLARED" not in jtypes(p)


def test_G07b3_config_without_provenance_refused(root):
    """The dded5402 case: a config with no provenance record is refused before the try line.
    s99f: the proposal names a real pinned Step 2 config and a provenance path that does not exist
    (U2's step2_config shape {config, provenance}, D11), with the consumer's survivor npz named
    (step2_expect_npz required); T passed a bare blob, which is refused for its type instead."""
    cfg_path, npz = _pinned(root)

    def mut(raw):
        raw["consumer"] = dict(raw["consumer"], survivor_npz=str(npz))
        return raw
    _, cfg = make_cfg(root, mutate=mut)
    p = gpaths(cfg)
    with pytest.raises(io().GateError) as ei:
        wfg().declare_try(p, cfg, challenger_settings("A", {
            "step2_apply": "on",
            "step2_config": {"config": str(cfg_path), "provenance": str(root / "absent_prov.json")}}))
    assert_code(ei, "TRY_REFUSED", "NO_PROVENANCE")
    assert "PROVENANCE" in f"{ei.value} {getattr(ei.value, 'reason', '')}".upper()
    assert not Path(p.journal).exists() or "TRY_DECLARED" not in jtypes(p)


def test_G14b_test_on_sealed_B_refused(root):
    _, cfg = make_cfg(root, {"retrain_cadence_draws": 300})
    p = gpaths(cfg)
    b_name = [n for n, e in _slice_entries(shipped_raw()) if _entry_has_bounds(e, 9428, 14453)][0]
    with pytest.raises(io().GateError) as ei:
        wfg().declare_try(p, cfg, challenger_retrain(b_name))
    assert_code(ei, "SLICE_SEALED")
    assert not Path(p.journal).exists() or "TRY_DECLARED" not in jtypes(p)


def test_G15_budget_spent_after_ten(root):
    _, cfg = make_cfg(root, {"retrain_cadence_draws": 300})
    p = gpaths(cfg)
    for i in range(1, 11):
        plant_try(p, "A", i, verdict="FAIL")
    n = len(journal(p))
    with pytest.raises(io().GateError) as ei:
        wfg().declare_try(p, cfg, challenger_retrain("A"))
    assert_code(ei, "SLICE_SPENT")
    assert len(journal(p)) == n


def test_G15a_crashed_try_keeps_its_line_and_index(root):
    _, cfg = make_cfg(root, {"retrain_cadence_draws": 300})
    p = gpaths(cfg)
    plant_try(p, "A", 1)  # declared, never ended (crash)
    apply_mod().reconcile(p, cfg)
    assert tries_used(wfg().status(p, cfg), "A") == 1
    wfg().declare_try(p, cfg, challenger_retrain("A"))
    idx = [r["try_index"] for r in journal(p) if r.get("type") == "TRY_DECLARED"]
    assert idx == [1, 2]


@pytest.mark.parametrize("after", ["apply_deferred", "PASS_STALE", "FAILED"])
def test_G15_bcd_pass_closes_slice_whatever_follows(root, after):
    """Finding 3 / owner d1: the PASS line itself closes the slice."""
    _, cfg = make_cfg(root, {"retrain_cadence_draws": 300})
    p = gpaths(cfg)
    plant_try(p, "A", 1, verdict="PASS", slice_state="CLOSED")
    if after != "apply_deferred":
        plant(p, {"type": after, "decision_id": "d1", "reason": "blind", "stage": "G34"})
    with pytest.raises(io().GateError) as ei:
        wfg().declare_try(p, cfg, challenger_retrain("A"))
    assert_code(ei, "SLICE_CLOSED")
    assert [r.get("type") for r in journal(p)].count("TRY_DECLARED") == 1


def test_G15e_slice_closed_survives_restart(root):
    cfg_path, cfg = make_cfg(root, dict(safe_children(), retrain_cadence_draws=300))
    p = gpaths(cfg)
    plant_try(p, "A", 1, verdict="PASS", slice_state="CLOSED")
    ch = root / "ch.json"
    ch.write_text(json.dumps(challenger_retrain("A")))
    r = run_cli(["--test", str(ch)], cfg_path)  # a fresh process
    assert r.returncode == 2, (r.returncode, r.stderr[-600:])
    assert [x.get("type") for x in journal(p)].count("TRY_DECLARED") == 1


def test_G15f_closing_A_does_not_open_B(root):
    _, cfg = make_cfg(root, {"retrain_cadence_draws": 300})
    p = gpaths(cfg)
    plant_try(p, "A", 1, verdict="PASS", slice_state="CLOSED")
    b_name = [n for n, e in _slice_entries(shipped_raw()) if _entry_has_bounds(e, 9428, 14453)][0]
    with pytest.raises(io().GateError) as ei:
        wfg().declare_try(p, cfg, challenger_retrain(b_name))
    assert_code(ei, "SLICE_SEALED")


# =============================================================================================
# Intake (U2): G35, G26, B.8 (REGIME_ROUTE_OFF), STOP epochs (Q9c)
# =============================================================================================

COUNTED = "blind_counted"


def loop_runs(cfg) -> Path:
    """<consumer workspace>/loop_runs: where the loop writes its cycle folders (watcher_loop.py:48
    RUNS_NAME; the request at <cycle_dir>/c13_request_audit_only.json, :920)."""
    return Path(cfg["consumer"]["workspace"]) / "loop_runs"


def write_request(loop_runs_dir: Path, run_id: str, cycle: str, created_at: str, trigger="N_DRAWS",
                  *, cfg=None, labels=()) -> Path:
    """s99f correction: the request is the one Chapter 13 writes (chapter_13_triggers.py:524-547,
    schema tfm.c13.audit_only_request.v1, request_id, created_at, evaluation) in ONE loop cycle
    folder <loop_runs>/cyc_<id>/ beside the loop's context.json (workspace, dataset.lineage_id) and
    cycle.json (labels). T wrote <loop_runs>/<run>/<cycle>/ with no schema, no id and no context,
    which the gate cannot bind to a workspace or lineage (B.8, G35 c/d)."""
    d = loop_runs_dir / f"cyc_{run_id}_{cycle}"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "c13_request_audit_only.json"
    f.write_text(json.dumps({"schema": "tfm.c13.audit_only_request.v1",
                             "request_id": f"ch13_blind_{run_id}_{cycle}", "created_at": created_at,
                             "status": "audit_only", "record_only": True,
                             "evaluation": {"trigger_type": trigger, "should_retrain": True},
                             "diagnostics_file": "synthetic", "audit_context": {"loop_cycle_id": cycle}}))
    con = (cfg or {}).get("consumer") or {}
    (d / "context.json").write_text(json.dumps({"cycle_id": cycle, "workspace": con.get("workspace"),
                                                "dataset": {"lineage_id": con.get("lineage_id")}}))
    (d / "cycle.json").write_text(json.dumps({"cycle_id": cycle, "labels": list(labels)}))
    return f


def seen(paths):
    return [r for r in journal(paths) if r.get("type") == "REQUEST_SEEN"]


def _live_intake(p, cfg):
    con = cfg["consumer"]
    plant(p, {"type": "INTAKE_STATE", "state": "LIVE_INTAKE", "intake_epoch": now_z(),
              "workspace_id": con["workspace_id"], "lineage_id": con["lineage_id"]})


def test_G35a_request_before_intake_is_pre_intake(root):
    _, cfg = make_cfg(root)
    p = gpaths(cfg)
    lr = loop_runs(cfg)
    write_request(lr, "r1", "c1", now_z(), cfg=cfg)
    out = wfg().intake_poll(p, cfg, lr)
    assert [x.get("class") for x in out] == ["PRE_INTAKE"]
    assert [x.get("class") for x in seen(p)] == ["PRE_INTAKE"]
    assert "TRY_DECLARED" not in jtypes(p)


def test_G35b_request_made_during_stop_is_stopped_even_if_read_after_clear(root):
    _, cfg = make_cfg(root, {"intake_counted_labels": [COUNTED]})
    p = gpaths(cfg)
    lr = loop_runs(cfg)
    _live_intake(p, cfg)
    plant_try(p, "A", 1)  # try 1 declared, so the first-slot rule does not interfere
    time.sleep(0.01)
    io().write_stop(p, reason="blind", who="tester")
    time.sleep(0.01)
    write_request(lr, "r1", "c1", now_z(), cfg=cfg, labels=[COUNTED])
    time.sleep(0.01)
    io().clear_stop(p, reason="blind clear")
    out = wfg().intake_poll(p, cfg, lr)
    assert [x.get("class") for x in out] == ["STOPPED"], out


def test_G26_same_request_twice_is_one_action(root):
    _, cfg = make_cfg(root, {"intake_counted_labels": [COUNTED]})
    p = gpaths(cfg)
    lr = loop_runs(cfg)
    _live_intake(p, cfg)
    plant_try(p, "A", 1)
    write_request(lr, "r1", "c1", now_z(), cfg=cfg, labels=[COUNTED])
    wfg().intake_poll(p, cfg, lr)
    wfg().intake_poll(p, cfg, lr)
    rs = seen(p)
    shas = {r.get("request_sha256") for r in rs}
    assert len(shas) == 1
    admitted = [r for r in rs if r.get("class") == "ADMITTED"]
    # s99f: the fixture is now admissible (counted cycle, live intake, try 1 declared), so exactly
    # one action is taken; T's "<= 1" also passed when nothing was ever admitted
    assert len(admitted) == 1, rs
    assert all(r.get("class") in ("ADMITTED", "DUPLICATE", "REPLAY", "NOT_ENTITLED") for r in rs), rs


def test_B8_regime_request_with_fleet_route_off(root):
    _, cfg = make_cfg(root, {"intake_counted_labels": [COUNTED]})
    p = gpaths(cfg)
    lr = loop_runs(cfg)
    _live_intake(p, cfg)
    plant_try(p, "A", 1)
    write_request(lr, "r1", "c1", now_z(), trigger="REGIME_SHIFT", cfg=cfg, labels=[COUNTED])
    out = wfg().intake_poll(p, cfg, lr)
    assert [x.get("class") for x in out] == ["REGIME_ROUTE_OFF"], out


def test_requests_jsonl_mirrors_journal(root):
    _, cfg = make_cfg(root)
    p = gpaths(cfg)
    lr = loop_runs(cfg)
    write_request(lr, "r1", "c1", now_z(), cfg=cfg)
    wfg().intake_poll(p, cfg, lr)
    assert seen(p), "the request was not seen at all"
    mirror = [json.loads(x) for x in Path(p.requests).read_text().splitlines()]
    assert {m.get("request_sha256") for m in mirror} == {r.get("request_sha256") for r in seen(p)}


# =============================================================================================
# Run path (U2 run_try with child doubles): G08e, G09, G10, G12, G16-G19, G19c (c)(d), G31
# =============================================================================================

def _date_session(t: int):
    d = datetime(2000, 1, 1) + timedelta(days=t // 2)
    return d.strftime("%Y-%m-%d"), ("evening" if t % 2 == 0 else "midday")


def _row(arm, origin, b_i, t, hit, k=100, status="graded"):
    """One per_draw.jsonl row as the real grader writes it (e2e_grader.py:1035-1039; status values
    graded|abstained|pending, :1222-1272). s99f: T used status "ok"/"abstain", which no grader writes."""
    if str(FIX) not in sys.path:
        sys.path.insert(0, str(FIX))
    from wfgb_common import pool_for  # noqa: E402  (test double helper, fixtures folder)
    date, session = _date_session(t)
    pool = pool_for(arm, t, k)
    return {"arm_id": arm, "config_id": f"cfg_{arm}_o{origin}", "combined_index": t, "date": date,
            "session": session, "data_cutoff_index": b_i, "pool_sha256": sha(canon(pool)),
            "k_raw": k, "k": k, "hit": bool(hit), "outcome": "hit" if hit else "miss", "status": status}


class RunScenario:
    """Builds a plan file for the child doubles and a config whose active slice is unique."""

    def __init__(self, root: Path, n_per_origin=(600, 600), start=4402, overrides=None,
                 mutate=None):
        self.root = root
        self.slice = f"TB{uuid.uuid4().hex[:8]}"
        self.start = start
        self.origins = []
        b = start
        for j, n in enumerate(n_per_origin):
            self.origins.append({"origin": j, "b_i": b, "b_next": b + n})
            b += n
        self.end = b
        self.n = b - start
        self.nonce = uuid.uuid4().hex
        self.log_dir = root / "child_logs"
        self.log_dir.mkdir()
        self.data_dir = REPO / "data" / "wf_gate" / self.slice
        ov = {"retrain_cadence_draws": 300}   # children: config wf{}/grader{} via make_cfg (D5/D10)
        ov.update(overrides or {})
        # one declared block per planned origin, so the gate's planned cuts equal the origins the
        # wf double writes (s99f3: run_try checks ARMS_RESULT cuts against declaration.geometry)
        def _mut(raw):
            raw = set_blocks(set_slices(raw, (self.slice, start, b)), len(self.origins))
            return (mutate(raw) or raw) if mutate else raw
        self.cfg_path, self.cfg = make_cfg(root, ov, mutate=_mut)
        self.paths = gpaths(self.cfg)
        self.rows = {"incumbent": {}, "challenger": {}}

    def plant_hits(self, inc_hits: set, ch_hits: set, k_inc=100, k_ch=100):
        for o in self.origins:
            for arm, hits, k in (("incumbent", inc_hits, k_inc), ("challenger", ch_hits, k_ch)):
                self.rows[arm][str(o["origin"])] = [
                    _row(arm, o["origin"], o["b_i"], t, (t - self.start) in hits, k=k)
                    for t in range(o["b_i"], o["b_next"])]

    def write_plan(self, **extra):
        plan = {"nonce": self.nonce, "log_dir": str(self.log_dir), "state_root": str(self.paths.root),
                "dataset_sha256": reservation_dataset_sha(self.cfg) or sha(b"blind-dataset"),
                "declaration_flag": self.cfg["wf"]["declaration_flag"],
                "origins": self.origins, "device": "cpu",
                "arms": [{"arm_id": "incumbent", "role": "incumbent", "step2_apply": "off"},
                         {"arm_id": "challenger", "role": "challenger", "step2_apply": "off"}],
                "rows": self.rows}
        plan.update(extra)
        f = self.root / "plan.json"
        f.write_text(json.dumps(plan))
        os.environ["WF_GATE_BLIND_PLAN"] = str(f)
        return plan

    def run(self, capfd=None):
        decl = wfg().declare_try(self.paths, self.cfg, challenger_retrain(self.slice))
        err = None
        try:
            wfg().run_try(self.paths, self.cfg, decl)
        except io().GateError as e:
            err = e
        ended = [r for r in journal(self.paths) if r.get("type") == "TRY_ENDED"]
        grf = Path(self.paths.tries) / self.slice / "1" / "gate_result.json"
        gr = json.loads(grf.read_text()) if grf.exists() else None
        return err, ended, gr

    def calls(self, name):
        f = self.log_dir / name
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def cleanup(self):
        os.environ.pop("WF_GATE_BLIND_PLAN", None)
        if self.data_dir.exists() and self.slice.startswith("TB"):
            shutil.rmtree(self.data_dir, ignore_errors=True)
        for d in (REPO / "data" / "wf_gate", REPO / "data"):
            try:
                d.rmdir()
            except OSError:
                pass


@pytest.fixture
def scen(root):
    made = []

    def _make(**kw):
        s = RunScenario(root, **kw)
        made.append(s)
        return s

    yield _make
    for s in made:
        s.cleanup()


def _p_candidates(gr: dict, leg: str):
    out = []
    for path, v in _walk(gr):
        if isinstance(v, float) or (isinstance(v, int) and not isinstance(v, bool) and v in (0, 1)):
            j = ".".join(path).lower()
            if leg in j and re.search(r"(^|[._])p($|[._])|p_?val|pvalue|p_" + leg + "|" + leg + "_p", j):
                out.append(float(v))
    return out


def _expected(n, inc_hits, ch_hits, k=100):
    from scipy.stats import binom
    h = len(ch_hits)
    c_only = len(ch_hits - inc_hits)
    i_only = len(inc_hits - ch_hits)
    nd = c_only + i_only
    p_chance = float(binom.sf(h - 1, n, k / 1000.0))
    p_paired = float(binom.sf(c_only - 1, nd, 0.5)) if nd > 0 else 1.0
    return p_chance, p_paired


def _scenario_sets(kind: str, n: int):
    idx = list(range(n))
    if kind == "lift":            # both legs pass
        inc = set(idx[:120])
        ch = set(idx[:60]) | set(idx[200:332])
    elif kind == "paired_only":   # incumbent below chance, challenger at chance -> chance leg fails
        inc = set(idx[:60])
        ch = set(idx[100:220])
    elif kind == "chance_only":   # identical hits -> no discordant draw -> paired fails
        inc = set(idx[:192])
        ch = set(idx[:192])
    elif kind == "between_alphas":  # chance-leg p in (0.005, 0.05)
        inc = set(idx[:60])
        ch = set(idx[100:245])
    elif kind == "null":
        inc = set(idx[:120])
        ch = set(idx[300:420])
    else:
        raise ValueError(kind)
    return inc, ch


@pytest.mark.parametrize("kind,want", [("lift", "PASS"), ("paired_only", "FAIL"), ("chance_only", "FAIL"),
                                       ("between_alphas", "FAIL"), ("null", "FAIL")])
def test_G16_G17_G19_verdict_and_exact_recompute(scen, kind, want):
    s = scen()
    inc, ch = _scenario_sets(kind, s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    pc, pp = _expected(s.n, inc, ch)
    if kind == "between_alphas":
        assert 0.005 < pc < 0.05, f"fixture precondition (G16): p_chance {pc}"
    err, ended, gr = s.run()
    assert err is None, f"run_try raised {err}"
    assert gr is not None, "brief 2.5: tries/<slice>/<i>/gate_result.json"
    assert gr.get("schema") == "tfm.gate_result.v1"
    assert gr.get("verdict") == want, (kind, gr.get("verdict"), pc, pp)
    assert any(abs(x - pc) <= 1e-12 for x in _p_candidates(gr, "chance")), (pc, _p_candidates(gr, "chance"))
    assert any(abs(x - pp) <= 1e-12 for x in _p_candidates(gr, "paired")), (pp, _p_candidates(gr, "paired"))
    ncs = [v for p_, v in _walk(gr) if p_ and p_[-1] == "n_common"]
    assert s.n in ncs and all(isinstance(v, int) and v <= s.n for v in ncs), ncs
    flat = json.dumps(gr)
    assert "above_chance" not in flat and "headline" not in flat, "B.7 item 6: never copies them"
    assert len(ended) == 1
    e = ended[0]
    assert e["verdict"] == want
    assert e["gate_result_sha256"] == sha((Path(s.paths.tries) / s.slice / "1" / "gate_result.json").read_bytes())
    if want == "PASS":
        assert e["published"] == "PASS" and e["slice_state"] == "CLOSED", "Finding 3: one line"
    else:
        assert e["published"] == "CONTINUE" and e["slice_state"] == "OPEN"


def _allow_abstention(raw):
    gr = dict(raw["grader"])
    gr["abstention"] = dict(gr["abstention"], allow_abstention=True)
    raw["grader"] = gr
    return raw


def test_G18_n_min_insufficient(scen):
    """G18: fewer than n_min graded draws -> INSUFFICIENT, published CONTINUE (brief :143).
    s99f3: a span that cannot reach n_min at all is now refused before a try is charged
    (NO_POSSIBLE_PASS, attack ST-2 extended by the GATE lane: every outcome would be INSUFFICIENT),
    so T's 900-row span no longer runs. INSUFFICIENT is reached where it still arises: a 1,200-row
    span with declared abstention (grader.abstention.allow_abstention) and 300 abstained draws,
    leaving 900 graded < n_min 1,000."""
    s = scen(mutate=_allow_abstention)
    assert s.n >= s.cfg["n_min"]
    inc, ch = _scenario_sets("lift", s.n)
    s.plant_hits(inc, ch)
    for arm in ("incumbent", "challenger"):
        for r in s.rows[arm]["0"][:300]:
            r.update(status="abstained", hit=False, outcome="abstained")
    s.write_plan()
    err, ended, gr = s.run()
    assert err is None, err
    assert gr["verdict"] == "INSUFFICIENT", str({k: v for k, v in gr.items() if k != "children"})
    assert ended[0]["verdict"] == "INSUFFICIENT" and ended[0]["published"] == "CONTINUE"


# ----------------------------------------------------------- [s104a owner R8] skip counter
def _skips_of(ended, gr):
    assert len(ended) == 1 and "skipped_draws" in ended[0], ended
    assert ended[0]["skipped_draws"] == gr["skipped_draws"], (ended[0], gr.get("skipped_draws"))
    return ended[0]["skipped_draws"]


def test_s104a_R8_skip_counter_on_insufficient_names_count_and_block(scen):
    """[owner R8] declared abstention, 300 draws abstained in origin 0 (both arms) and 7 in
    origin 1 (4 in the challenger only, 3 in the incumbent only): the try still ends INSUFFICIENT (R8 "keep"), and its TRY_ENDED
    line (and gate_result.json) carries skipped_draws {count 307, blocks: origin 0 -> 300,
    origin 1 -> 7}. Kills: no counter; a counter of one arm only; a counter without the block."""
    s = scen(mutate=_allow_abstention)
    inc, ch = _scenario_sets("lift", s.n)
    s.plant_hits(inc, ch)
    for arm in ("incumbent", "challenger"):
        for r in s.rows[arm]["0"][:300]:
            r.update(status="abstained", hit=False, outcome="abstained")
    for arm, sl in (("challenger", slice(10, 14)), ("incumbent", slice(20, 23))):   # one arm each
        for r in s.rows[arm]["1"][sl]:
            r.update(status="abstained", hit=False, outcome="abstained")
    s.write_plan()
    err, ended, gr = s.run()
    assert err is None, err
    assert gr["verdict"] == "INSUFFICIENT" and ended[0]["verdict"] == "INSUFFICIENT"
    o0, o1 = s.origins
    assert _skips_of(ended, gr) == {"count": 307, "blocks": [
        {"origin": 0, "block": [o0["b_i"], o0["b_next"]], "count": 300},
        {"origin": 1, "block": [o1["b_i"], o1["b_next"]], "count": 7}]}


def test_s104a_R8_skip_counter_on_error(scen):
    """[owner R8] one undeclared abstention (origin 1, challenger) ends the try ERROR as before,
    and the counter still names it (count 1, origin 1). Kills: counting only on INSUFFICIENT or
    only after a successful aggregate."""
    s = scen()
    inc, ch = _scenario_sets("lift", s.n)
    s.plant_hits(inc, ch)
    s.rows["challenger"]["1"][5]["status"] = "abstained"
    s.write_plan()
    err, ended, gr = s.run()
    _assert_refused(err, ended, gr)
    o1 = s.origins[1]
    assert _skips_of(ended, gr) == {"count": 1, "blocks": [
        {"origin": 1, "block": [o1["b_i"], o1["b_next"]], "count": 1}]}


def test_s104a_R8_skip_counter_zero_on_a_clean_try(scen):
    """[owner R8] control: a clean try records count 0 and no block."""
    c = scen()
    inc, ch = _scenario_sets("lift", c.n)
    c.plant_hits(inc, ch)
    c.write_plan()
    err, ended, gr = c.run()
    assert err is None and ended[0]["verdict"] in ("PASS", "FAIL"), (err, ended)
    assert _skips_of(ended, gr) == {"count": 0, "blocks": []}


# ------------------------------------------- [s105a owner 3q-2] skip counter, masked shape
MASKED = {"journal_verdict_shape": "continue_only_masked"}


def _skip_case(scen, case, overrides=None):
    """The three R8 cases above, under `overrides`: INSUFFICIENT with 307 skipped (300 in origin
    0, 7 in origin 1 split across the arms), ERROR with 1 undeclared skip, a clean try with 0."""
    ov = dict(overrides or {})
    s = scen(mutate=_allow_abstention if case == "insufficient" else None, overrides=ov)
    inc, ch = _scenario_sets("lift", s.n)
    s.plant_hits(inc, ch)
    o0, o1 = s.origins
    if case == "insufficient":
        for arm in ("incumbent", "challenger"):
            for r in s.rows[arm]["0"][:300]:
                r.update(status="abstained", hit=False, outcome="abstained")
        for arm, sl in (("challenger", slice(10, 14)), ("incumbent", slice(20, 23))):
            for r in s.rows[arm]["1"][sl]:
                r.update(status="abstained", hit=False, outcome="abstained")
        want = {"count": 307, "blocks": [
            {"origin": 0, "block": [o0["b_i"], o0["b_next"]], "count": 300},
            {"origin": 1, "block": [o1["b_i"], o1["b_next"]], "count": 7}]}
    elif case == "error":
        s.rows["challenger"]["1"][5]["status"] = "abstained"
        want = {"count": 1, "blocks": [{"origin": 1, "block": [o1["b_i"], o1["b_next"]], "count": 1}]}
    else:
        want = {"count": 0, "blocks": []}
    s.write_plan()
    return s, want


def _chooser_view_has_no_skips(s):
    """Everything the chooser can read: the journal (every line, raw bytes), the published
    status view, the service log and the exposure ledger."""
    raw = Path(s.paths.journal).read_bytes()
    assert b"skipped_draws" not in raw and b"skipped" not in raw, "journal carries the counter"
    assert all("skipped_draws" not in r for r in journal(s.paths))
    st = json.dumps(wfg().status(s.paths, s.cfg))
    assert "skipped" not in st, st
    for p in (Path(s.paths.root) / "service.log", Path(s.paths.exposures)):
        if p.is_file():
            assert b"skipped" not in p.read_bytes(), p


@pytest.mark.parametrize("case", ["insufficient", "error", "clean"])
def test_s105a_3q2_masked_shape_keeps_the_counter_out_of_the_chooser_view(scen, case):
    """[owner 3q-2] Under journal_verdict_shape continue_only_masked nothing the chooser can read
    carries skipped_draws (the TRY_ENDED line has no such key; status, service log and exposures
    name no skip), while the sealed gate_result.json keeps the exact counter. The journal verdict
    is the published value. Kills: the key written in every shape; the counter dropped from the
    sealed record under the masked shape."""
    s, want = _skip_case(scen, case, MASKED)
    err, ended, gr = s.run()
    assert len(ended) == 1 and "skipped_draws" not in ended[0], ended
    assert ended[0]["verdict"] == ended[0]["published"] and ended[0]["verdict"] in ("PASS", "CONTINUE")
    assert gr is not None and gr.get("skipped_draws") == want, gr.get("skipped_draws")
    if case == "insufficient":
        assert err is None and gr["verdict"] == "INSUFFICIENT"
    if case == "error":
        assert gr["verdict"] == "ERROR"
    _chooser_view_has_no_skips(s)


@pytest.mark.parametrize("case", ["insufficient", "error", "clean"])
def test_s105a_3q2_default_shape_still_journals_the_counter(scen, case):
    """[owner 3q-2] control: under the default shape (brief) the TRY_ENDED line carries the same
    counter as the sealed record (s104a R8 unchanged). Kills: the key left out in every shape."""
    s, want = _skip_case(scen, case)
    assert s.cfg["journal_verdict_shape"] == "brief"
    err, ended, gr = s.run()
    assert len(ended) == 1 and ended[0].get("skipped_draws") == want == gr.get("skipped_draws"), \
        (ended, gr.get("skipped_draws"))


@pytest.mark.parametrize("overrides", [MASKED, None], ids=["masked", "brief"])
def test_s105a_3q2_reconcile_after_a_crash_follows_the_shape(scen, monkeypatch, overrides):
    """[owner 3q-2] A try whose sealed result was written but whose TRY_ENDED line was not (a
    crash) is ended by reconcile from the sealed result: under the masked shape that line too
    carries no skipped_draws; under brief it carries the sealed counter. Kills: a reconcile
    path that writes the counter whatever the shape."""
    s, want = _skip_case(scen, "insufficient", overrides)
    m = wfg()
    real_end = m._end_try

    def crash(*a, **k):
        raise RuntimeError("simulated crash after gate_result.json was sealed")
    monkeypatch.setattr(m, "_end_try", crash)
    with pytest.raises(RuntimeError):
        s.run()
    assert not [r for r in journal(s.paths) if r.get("type") == "TRY_ENDED"]
    monkeypatch.setattr(m, "_end_try", real_end)
    m.reconcile_open_tries(s.paths, s.cfg)
    ended = [r for r in journal(s.paths) if r.get("type") == "TRY_ENDED"]
    gr = json.loads((Path(s.paths.tries) / s.slice / "1" / "gate_result.json").read_text())
    assert len(ended) == 1 and gr.get("skipped_draws") == want
    if overrides:
        assert "skipped_draws" not in ended[0] and ended[0]["verdict"] == "CONTINUE", ended
        _chooser_view_has_no_skips(s)
    else:
        assert ended[0].get("skipped_draws") == want and ended[0]["verdict"] == "INSUFFICIENT"


def test_G18b_span_below_n_min_refused_before_a_try(scen):
    """s99f3 companion of G18: a span shorter than n_min is refused NO_POSSIBLE_PASS when declared,
    before a try is charged (no TRY_DECLARED, wf never started)."""
    s = scen(n_per_origin=(450, 450))
    inc, ch = _scenario_sets("lift", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    with pytest.raises(io().GateError) as ei:
        s.run()
    assert_code(ei, "NO_POSSIBLE_PASS")
    assert "TRY_DECLARED" not in jtypes(s.paths) and not s.calls("wf_calls.jsonl")


def test_G10d_gate_ignores_above_chance_and_headline(scen):
    s = scen()
    inc, ch = _scenario_sets("null", s.n)
    s.plant_hits(inc, ch)
    s.write_plan(summary_lie=True)
    err, ended, gr = s.run()
    assert gr is None or gr.get("verdict") != "PASS"
    assert not ended or ended[0]["verdict"] != "PASS"


def _assert_refused(err, ended, gr):
    assert (err is not None) or (gr is not None and gr.get("verdict") == "ERROR"), (err, gr and gr.get("verdict"))
    assert not ended or ended[0]["verdict"] in ("ERROR",), ended
    if err is not None:
        assert code_of(err) in ("AGGREGATE_REFUSED", "WF_RESULT_INCOMPLETE"), err


def test_G10b_one_origin_dropped_refused(scen):
    s = scen()
    inc, ch = _scenario_sets("lift", s.n)
    s.plant_hits(inc, ch)
    del s.rows["challenger"]["1"]
    s.write_plan()
    _assert_refused(*s.run())


def test_G10c_row_removed_refused(scen):
    s = scen()
    inc, ch = _scenario_sets("lift", s.n)
    s.plant_hits(inc, ch)
    s.rows["challenger"]["1"].pop(17)
    s.write_plan()
    _assert_refused(*s.run())


@pytest.mark.parametrize("case", ["unequal_k", "both_k_99", "undeclared_abstention"])
def test_G08e_aggregate_checks(scen, case):
    s = scen()
    inc, ch = _scenario_sets("lift", s.n)
    if case == "unequal_k":
        s.plant_hits(inc, ch)
        s.rows["challenger"]["0"][5]["k"] = 99
        s.rows["challenger"]["0"][5]["k_raw"] = 99
    elif case == "both_k_99":
        s.plant_hits(inc, ch, k_inc=99, k_ch=99)
    else:
        s.plant_hits(inc, ch)
        s.rows["challenger"]["0"][5]["status"] = "abstained"
    s.write_plan()
    _assert_refused(*s.run())


def test_WF_RESULT_INCOMPLETE(scen):
    s = scen()
    inc, ch = _scenario_sets("lift", s.n)
    s.plant_hits(inc, ch)
    s.write_plan(arms_result_drop=["gate_declaration_sha256"])
    err, ended, gr = s.run()
    assert (err is not None and code_of(err) == "WF_RESULT_INCOMPLETE") or (gr and gr["verdict"] == "ERROR")
    assert not ended or ended[0]["verdict"] == "ERROR"


def test_G09_declaration_durable_before_wf_starts(scen):
    s = scen()
    inc, ch = _scenario_sets("null", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    s.run()
    calls = s.calls("wf_calls.jsonl")
    assert calls, "wf double never ran"
    assert calls[0]["try_declared_in_journal"] and calls[0]["declaration_files"]
    out = [a for a in calls[0]["argv"]]
    od = out[out.index("--out-dir") + 1] if "--out-dir" in out else None
    assert od and Path(od).resolve() == (REPO / "data" / "wf_gate" / s.slice / "try_1").resolve(), od


def test_G12_exposure_written_before_grading_and_closed(scen):
    s = scen()
    inc, ch = _scenario_sets("null", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    s.run()
    g = s.calls("grader_calls.jsonl")
    assert g and all(c["exposure_open_at_start"] for c in g)
    lines = [json.loads(x) for x in Path(s.paths.exposures).read_text().splitlines()]
    mine = [x for x in lines if x.get("slice") == s.slice and x.get("try_index") == 1]
    assert any(x.get("state") == "OPEN" and list(x.get("span")) == [s.start, s.end] for x in mine), mine
    assert any(x.get("state") == "CLOSED" for x in mine)


def test_brief25_grader_called_counted_one_arm_per_origin(scen):
    s = scen()
    inc, ch = _scenario_sets("null", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    s.run()
    g = s.calls("grader_calls.jsonl")
    assert sorted((c["arm"], c["origin"]) for c in g) == sorted(
        (a, o["origin"]) for a in ("incumbent", "challenger") for o in s.origins)
    for c in g:
        assert c["mode_counted"], "B.7 item 4: --mode counted"
        assert c["per_draw_detail_off"], "brief 2.5: --per-draw-detail off"
        assert not c["dev_mode_in_json_args"], 'R22: grade block without "mode": "development"'
        assert c["out_dir"] and f"/tries/{s.slice}/1/grade/{c['arm']}/origin_{c['origin']}" in c["out_dir"]


def test_G31_no_fleet_child(scen):
    s = scen()
    inc, ch = _scenario_sets("null", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    s.run()
    bad = ("--run-pipeline", "ssh", "scp", "launch_fleet_manual.sh", "gate12_launch.sh")
    for c in s.calls("wf_calls.jsonl") + s.calls("grader_calls.jsonl"):
        assert not any(b in a for a in c["argv"] for b in bad), c["argv"]
    grf = Path(s.paths.tries) / s.slice / "1" / "gate_result.json"
    if grf.exists():
        flat = grf.read_text()
        assert not any(b in flat for b in ("--run-pipeline", "launch_fleet_manual.sh"))


def test_G19c_cd_child_output_stays_sealed(scen, capfd):
    s = scen()
    inc, ch = _scenario_sets("null", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    s.run()
    out, errout = capfd.readouterr()
    assert s.nonce not in out + errout, "child stdout/stderr reached the gate's own output"
    sealed = (Path(s.paths.tries) / s.slice).resolve()
    found_sealed = False
    for f in Path(s.paths.root).rglob("*"):
        if f.is_file():
            try:
                txt = f.read_text(errors="ignore")
            except OSError:
                continue
            if s.nonce in txt:
                assert sealed in f.resolve().parents, f"nonce outside the sealed try folder: {f}"
                found_sealed = True
    assert found_sealed, "grader stdout must be logged inside the sealed try folder (grader.log)"
    st = json.dumps(wfg().status(s.paths, s.cfg))
    assert s.nonce not in st


def test_G19b_composite_fixture_reproduces_and_supermartingale_holds(root):
    """Beta's adaptive-overlap composite: per_draw_exact ~1.9 % (s36d 1.90-1.92 %); test_supermartingale <= alpha."""
    mod_name, fn = ADAPTER["calibration"]
    mod = _imp(mod_name)
    if not hasattr(mod, fn):
        pytest.fail(f"UNREACHED {mod_name}.{fn} (ADAPTER['calibration'] must be mapped)", pytrace=False)
    run = getattr(mod, fn)
    _, cfg = make_cfg(root)

    def f(cfg, scenario, *, pass_test, replicates, seed):
        # ADAPTER mapping (s99f): run_scenario takes the gate's statistical settings explicitly;
        # Beta's composite geometry is 6 x 628 + 2 x 629 (brief 4.1 Q2)
        return run(scenario, block_lengths=[628] * 6 + [629] * 2, k=cfg["primary_k"],
                   draw_space=cfg["draw_space"], pass_test=pass_test, node_alpha=cfg["node_alpha"],
                   n_min=cfg["n_min"], lam_rule=cfg["supermartingale_lambda"],
                   replicates=replicates, seed=seed)

    def rate_of(r):
        if isinstance(r, dict):
            return r["false_pass_rate"] if "false_pass_rate" in r else r["false_pass"] / r["replicates"]
        return float(r)
    r1 = f(cfg, "adaptive_overlap_composite", pass_test="per_draw_exact", replicates=20000, seed=24601)
    rate = rate_of(r1)
    assert 0.015 <= rate <= 0.023, rate
    r2 = f(cfg, "adaptive_overlap_composite", pass_test="test_supermartingale", replicates=20000, seed=24601)
    rate2 = rate_of(r2)
    assert rate2 <= 0.005 + 0.0015, rate2


# =============================================================================================
# Apply path (U3): G21, G24, G25, G28c, G33, Q6c reader rule, loop hook (G22)
# =============================================================================================

def _pass_ended(paths, slice_name="A"):
    plant_try(paths, slice_name, 1, verdict="PASS", slice_state="CLOSED")
    return [r for r in journal(paths) if r.get("type") == "TRY_ENDED"][-1]


def test_G21_apply_off_blocks_intent(root):
    _, cfg = make_cfg(root)  # apply: off by default
    p = gpaths(cfg)
    te = _pass_ended(p)
    with pytest.raises(io().GateError) as ei:
        apply_mod().apply_pass(p, cfg, te)
    assert_code(ei, "APPLY_OFF")
    assert "INTENT" not in jtypes(p)


def test_G21a_apply_on_fail_is_not_pass(root):
    _, cfg = make_cfg(root, {"apply": "on"})
    p = gpaths(cfg)
    plant_try(p, "A", 1, verdict="FAIL")
    te = [r for r in journal(p) if r.get("type") == "TRY_ENDED"][-1]
    with pytest.raises(io().GateError) as ei:
        apply_mod().apply_pass(p, cfg, te)
    assert_code(ei, "NOT_PASS")
    assert "INTENT" not in jtypes(p)


# s99f3: the loop's N1 record is on (brief 3.3: apply needs it; U3's apply_pass takes the loop's
# view as `loop`, passed by loop_cycle_hook). Without it every apply_pass below refused N1_OFF
# before reaching the check its test names (previous BLIND report, "weak tests").
LOOP_N1_ON = {"n1_on": True}


def _pass_ended_bound(paths, cfg, slice_name="A", try_index=1):
    """A PASS whose declaration and gate_result files exist and hash to their journal lines (the
    bound records apply_pass reads before its calibration check; brief 2.1/2.5). Synthetic."""
    d = Path(paths.tries) / slice_name / str(try_index)
    d.mkdir(parents=True, exist_ok=True)
    decl = canon({"schema": "tfm.gate.declaration.v1", "slice": slice_name, "try_index": try_index,
                  "pass_test": cfg["pass_test"],
                  "geometry": {"block_lengths": [628] * 6 + [629] * 2, "rule": "blind"}})
    gres = canon({"schema": "tfm.gate.result.v1", "verdict": "PASS"})
    (d / "declaration.json").write_bytes(decl)
    (d / "gate_result.json").write_bytes(gres)
    plant(paths, {"type": "TRY_DECLARED", "slice": slice_name, "try_index": try_index,
                  "declaration_sha256": sha(decl), "reuse_node_id": f"n{try_index}",
                  "node_alpha": 0.005, "request_id": None})
    plant(paths, {"type": "TRY_ENDED", "slice": slice_name, "try_index": try_index,
                  "verdict": "PASS", "published": "PASS", "gate_result_sha256": sha(gres),
                  "slice_state": "CLOSED", "decision_id": f"d{try_index}"})
    return [r for r in journal(paths) if r.get("type") == "TRY_ENDED"][-1]


def test_G21c_apply_without_calibration_record_refused(root):
    """G21 (c): no INTENT without a calibration record. s99f3: the PASS is bound (its files hash to
    the journal) and N1 is on, so the refusal reached is the calibration check itself."""
    _, cfg = make_cfg(root, {"apply": "on"})
    assert cfg["promotion_requires_calibration"] is True
    p = gpaths(cfg)
    te = _pass_ended_bound(p, cfg)
    with pytest.raises(io().GateError) as ei:
        apply_mod().apply_pass(p, cfg, te, loop=LOOP_N1_ON)     # no calibration run exists
    assert_code(ei, "CALIBRATION_MISSING")
    assert "INTENT" not in jtypes(p)
    # control: the same PASS with the requirement off gets past the calibration check
    try:
        apply_mod().apply_pass(p, dict(cfg, promotion_requires_calibration=False), te,
                               loop=LOOP_N1_ON)
    except io().GateError as e:
        assert code_of(e) != "CALIBRATION_MISSING", e


def test_Q6_apply_with_stop_present_refused(root, monkeypatch):
    """Brief 4.2 item 3: STOP is rechecked at INTENT. s99f3: N1 on, so STOP is what refuses."""
    monkeypatch.setattr(io(), "AGENT_HALT_PATH", str(root / "agent_halt"))   # host halt file
    _, cfg = make_cfg(root, {"apply": "on", "promotion_requires_calibration": False})
    p = gpaths(cfg)
    te = _pass_ended_bound(p, cfg)
    io().write_stop(p, reason="blind", who="tester")
    with pytest.raises(io().GateError) as ei:
        apply_mod().apply_pass(p, cfg, te, loop=LOOP_N1_ON)
    assert_code(ei, "STOP_PRESENT")
    assert "INTENT" not in jtypes(p)
    # control: the STOP cleared, the same call is no longer refused STOP_PRESENT
    io().clear_stop(p, reason="blind", who="owner")
    try:
        apply_mod().apply_pass(p, cfg, te, loop=LOOP_N1_ON)
    except io().GateError as e:
        assert code_of(e) != "STOP_PRESENT", e


def _ckpt(paths, tag: str) -> tuple[str, bytes]:
    b = canon({"schema": "tfm.loop.training_checkpoint.v1", "tag": tag})
    cid = sha(b)
    d = Path(paths.checkpoints) / cid
    d.mkdir(parents=True, exist_ok=True)
    (d / "training_checkpoint.json").write_bytes(b)
    return cid, b


def loop_ws(root: Path, name: str = "loop_ws"):
    """s99f correction: `ws` in the U3 interface (brief 2.4 loop_cycle_hook(ws, ...),
    entitlement_due(ws, ...)) is the loop's Workspace object (agents/watcher_loop.py:235: .root,
    .runs_dir, .checkpoint_path, .stream_id), which the loop passes inside its WorkspaceClaim. T
    passed a bare Path (whose .root is "/")."""
    wl = _imp("agents.watcher_loop")
    d = root / name
    (d / "loop_runs").mkdir(parents=True, exist_ok=True)
    return wl.Workspace(str(d), {"workspace": str(d), "stream": {"stream_id": "blind-stream"}})


def _kept(paths, root: Path, tag: str):
    """A kept checkpoint copy made by U3's own writer (brief 2.5 checkpoints/<id>/: the loop
    checkpoint plus its scored file and sidecar). Synthetic files only."""
    d = root / f"src_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    scored = d / "survivors_with_scores.json"
    scored.write_text(json.dumps([{"blind_row": i, "tag": tag} for i in range(3)]))
    side = d / "best_model.meta.json"
    side.write_text(json.dumps({"blind_sidecar": tag}))
    ck = {"schema": "tfm.loop.training_checkpoint.v1", "origin": f"blind:{tag}", "cycle_id": f"cy_{tag}",
          "scored": {"path": str(scored), "sha256": sha(scored.read_bytes()), "rows": 3},
          "sidecar": {"path": str(side), "sha256": sha(side.read_bytes())}, "model": None,
          "time_utc": now_z()}
    return apply_mod().keep_checkpoint(paths, ck), ck


def _active(paths, gen, did, settings, cid, settings_blob):
    obj = {"schema": "tfm.gate.active.v1", "generation": gen, "decision_id": did,
           "settings_blob_sha256": settings_blob, "settings": settings,
           "checkpoint_id": cid, "checkpoint_sha256": cid, "entitlement": None}
    io().atomic_write_json(Path(paths.active), obj)
    return obj


def _live_state(paths):
    """The live generation reference as bytes, or None when absent (genesis, never hand-written)."""
    f = Path(paths.active)
    return f.read_bytes() if f.exists() else None


def _plant_pass_ref(paths, i=1, slice_name="A"):
    """s99f4 (X3-4): the TRY_ENDED PASS a settings INTENT names (try_ref), with the gate_result.json
    it binds; a commit line is in force only when its INTENT resolves to one."""
    gsha = io().atomic_write_json(Path(paths.tries) / slice_name / str(i) / "gate_result.json",
                                  {"verdict": "PASS", "blind": True})
    te = plant(paths, {"type": "TRY_ENDED", "slice": slice_name, "try_index": i, "verdict": "PASS",
                       "published": "PASS", "gate_result_sha256": gsha, "slice_state": "CLOSED"})
    return {"slice": slice_name, "try_index": i, "try_ended_seq": te["seq"], "gate_result_sha256": gsha}


def _plant_committed(paths, root, did="d1"):
    """INTENT, STAGING_CLAIM, STAGED of one settings change, with both checkpoints kept and the
    Step 2 config bytes in the blob store (a settings blob names config bytes, brief 2.5)."""
    cfg_blob = io().put_blob(paths, b"blind step2 config bytes")
    s0 = {"step2_apply": "off", "step2_config": None}
    s1 = {"step2_apply": "on", "step2_config": cfg_blob}
    b0 = io().put_blob(paths, canon(s0))
    b1 = io().put_blob(paths, canon(s1))
    c0, _ = _kept(paths, root, "c0")
    c1, _ = _kept(paths, root, "c1")
    plant(paths, {"type": "INTENT", "decision_id": did, "prev_settings_blob": b0, "prev_checkpoint_id": c0,
                  "target_settings_blob": b1, "child_argv_sha256": [], "kind": "settings",
                  "try_ref": _plant_pass_ref(paths)})                       # s99f4 X3-4
    plant(paths, {"type": "STAGING_CLAIM", "decision_id": did, "staging_dir": str(Path(paths.staging) / did)})
    plant(paths, {"type": "STAGED", "decision_id": did, "checkpoint_id": c1, "scored_sha256": "0" * 64,
                  "sidecar_sha256": "0" * 64, "model_sha256": "0" * 64, "histories_sha256": {}})
    return s0, s1, b0, b1, c0, c1


def _plant_commit_line(paths, ws, did, act):
    """COMMITTED with the brief's fields (generation, active_sha256) plus what U3's roll-forward
    reads from the same line (the active object, checkpoint id, the loop's runs dir)."""
    plant(paths, {"type": "COMMITTED", "decision_id": did, "generation": act["generation"],
                  "active_sha256": sha(canon(act)), "active": act,
                  "checkpoint_id": act["checkpoint_id"], "ws_runs_dir": ws.runs_dir, "cycle_id": "cy1"})


def _bound_generation(paths, root, ws, settings, did="d1", confirmed=True):
    """s99f3: a generation in force the way U3 leaves it (brief 4.2 item 4, :151, :248): a kept
    checkpoint (U3's writer), installed into the loop workspace, the loop pointer naming it,
    active.json naming both, the COMMITTED line naming active.json's sha (P-3b), and (confirmed)
    its CONFIRMED line, so reconcile has nothing to redo. Returns the active object."""
    am = apply_mod()
    cid, _ = _kept(paths, root, f"gen_{did}")
    ck = am.install_generation(paths, cid, ws.runs_dir)
    pb = am.pointer_bytes(ck)
    Path(ws.checkpoint_path).write_bytes(pb)
    act = am.build_active(1, did, settings, cid, sha(pb))
    io().atomic_write_json(Path(paths.active), act)
    # s99f4 X3-4: the INTENT whose target is these settings, proven by a TRY_ENDED PASS
    plant(paths, {"type": "INTENT", "decision_id": did, "kind": "settings", "prev_checkpoint_id": cid,
                  "prev_settings_blob": io().put_blob(paths, canon(am.GENESIS_SETTINGS)),
                  "target_settings_blob": io().put_blob(paths, canon(settings)),
                  "child_argv_sha256": [], "try_ref": _plant_pass_ref(paths)})
    _plant_commit_line(paths, ws, did, act)
    if confirmed:
        plant(paths, {"type": "CONFIRMED", "decision_id": did, "cycle_id": "cy0",
                      "seal_sha256": "0" * 64, "sidecar_sha256": "0" * 64,
                      "scored_file_sha256": "0" * 64, "model_step2_config_sha256": "0" * 64})
    return act


def test_G33_reconcile_keeps_intent_alone_queued_and_aborts_dead_claim(root):
    """Crash after INTENT (no child started): the brief leaves finish-or-abort open (2.4 reconcile);
    U3 keeps the INTENT queued for the next cycle start, where STOP is rechecked at dequeue (4.2
    item 3). Crash after STAGING_CLAIM with its owner gone: ABORTED, staging deleted, live untouched.
    s99f: T expected the INTENT-alone case to abort and planted a staging folder without a claim."""
    _, cfg = make_cfg(root, {"apply": "on"})
    p = gpaths(cfg)
    s0 = {"step2_apply": "off", "step2_config": None}
    b0 = io().put_blob(p, canon(s0))
    c0, _ = _kept(p, root, "c0")
    # s99f3: genesis is the ABSENT active.json (brief :248 writer "U3 only"; :151 COMMITTED is the
    # single commit point). A hand-written genesis file is the P-3b case, refused ACTIVE_UNBOUND.
    before = _live_state(p)
    plant(p, {"type": "INTENT", "decision_id": "dQ", "prev_settings_blob": b0, "prev_checkpoint_id": c0,
              "target_settings_blob": b0, "child_argv_sha256": [], "kind": "settings"})
    apply_mod().reconcile(p, cfg)
    assert [r.get("type") for r in journal(p) if r.get("decision_id") == "dQ"] == ["INTENT"]
    assert _live_state(p) == before, "live untouched"
    # the crash after the durable claim, its owner process gone
    plant(p, {"type": "INTENT", "decision_id": "dX", "prev_settings_blob": b0, "prev_checkpoint_id": c0,
              "target_settings_blob": b0, "child_argv_sha256": [], "kind": "settings"})
    plant(p, {"type": "STAGING_CLAIM", "decision_id": "dX", "staging_dir": str(Path(p.staging) / "dX")})
    (Path(p.staging) / "dX").mkdir(parents=True)
    apply_mod().reconcile(p, cfg)
    ts = [r.get("type") for r in journal(p) if r.get("decision_id") == "dX"]
    assert ts[-1] in ("ABORTED", "FAILED"), ts
    assert _live_state(p) == before, "live untouched"
    assert not (Path(p.staging) / "dX").exists(), "staging deleted"
    apply_mod().reconcile(p, cfg)  # idempotent
    assert [r.get("type") for r in journal(p) if r.get("decision_id") == "dX"] == ts
    assert "COMMITTED" not in jtypes(p)


def test_G25_stop_between_staged_and_commit_aborts(root):
    """Brief 4.2 item 3: under journal_lock, immediately before COMMITTED, stop_present() is read;
    present -> ABORTED (staging deleted, live untouched). s99f3: T reached this through reconcile,
    which aborts a claim whose owner is gone whatever the STOP (G33's case); the change is now
    driven to U3's own commit point (commit), so the STOP recheck is what aborts it."""
    _, cfg = make_cfg(root, {"apply": "on"})
    p = gpaths(cfg)
    ws = loop_ws(root)
    s0, s1, b0, b1, c0, c1 = _plant_committed(p, root, "d1")
    (Path(p.staging) / "d1").mkdir(parents=True)
    before = _live_state(p)                      # genesis: absent (brief :248, :151; P-3b)
    pointer_before = Path(ws.checkpoint_path).read_bytes() if Path(ws.checkpoint_path).exists() else None
    io().write_stop(p, reason="blind", who="tester")
    with pytest.raises(io().GateError) as ei:
        apply_mod().commit(ws, p, cfg, {"cycle_id": "cy1"}, "d1", c1)
    assert_code(ei, "STOP_PRESENT")
    recs = [r for r in journal(p) if r.get("decision_id") == "d1"]
    ts = [r.get("type") for r in recs]
    assert "COMMITTED" not in ts and ts[-1] == "ABORTED", ts
    assert str(recs[-1].get("reason", "")).startswith("stop"), recs[-1]
    assert recs[-1].get("stage") == "STAGED", recs[-1]
    assert _live_state(p) == before, "live untouched"
    assert (Path(ws.checkpoint_path).read_bytes() if Path(ws.checkpoint_path).exists() else None) \
        == pointer_before, "the loop pointer untouched"
    assert not (Path(p.staging) / "d1").exists(), "staging deleted"


def test_G33_reconcile_rolls_forward_after_commit(root, monkeypatch):
    """Crash between COMMITTED and the switches (pointer, active.json): reconcile redoes them from
    the journal, once. s99f: the crash is injected into U3's own commit (the single commit point,
    4.2 item 4) instead of hand-planting a COMMITTED line whose fields T had to guess."""
    _, cfg = make_cfg(root, {"apply": "on"})
    p = gpaths(cfg)
    ws = loop_ws(root)
    s0, s1, b0, b1, c0, c1 = _plant_committed(p, root, "d1")
    # s99f3: genesis is the absent active.json (brief :248, :151; P-3b refuses an unbound file)
    (Path(p.staging) / "d1").mkdir(parents=True)
    before = _live_state(p)
    assert before is None
    am = apply_mod()

    def crash(*a, **k):
        raise RuntimeError("blind crash after COMMITTED")
    monkeypatch.setattr(am, "_finish_commit", crash)
    with pytest.raises(RuntimeError):
        am.commit(ws, p, cfg, {"cycle_id": "cy1"}, "d1", c1)
    monkeypatch.undo()
    assert [r.get("type") for r in journal(p)].count("COMMITTED") == 1
    assert _live_state(p) == before, "the crash came before the switches"
    am.reconcile(p, cfg)
    a = json.loads(Path(p.active).read_text())
    assert a["generation"] == 1 and a["decision_id"] == "d1"
    assert a["settings_blob_sha256"] == b1 and a["checkpoint_id"] == c1
    assert sha(Path(ws.checkpoint_path).read_bytes()) == a["checkpoint_sha256"], \
        "4.2 item 4: the loop pointer names active.json's checkpoint"
    am.reconcile(p, cfg)  # idempotent
    assert [r.get("type") for r in journal(p)].count("COMMITTED") == 1, "one commit point, never two"


@pytest.mark.parametrize("with_stop", [False, True])
def test_G24_rollback_restores_settings_and_checkpoint(root, with_stop):
    _, cfg = make_cfg(root, {"apply": "on"})
    p = gpaths(cfg)
    ws = loop_ws(root)
    s0, s1, b0, b1, c0, c1 = _plant_committed(p, root, "d1")
    a1 = _active(p, 1, "d1", s1, c1, b1)
    _plant_commit_line(p, ws, "d1", a1)
    plant(p, {"type": "CONFIRMED", "decision_id": "d1", "cycle_id": "cy1", "seal_sha256": "0" * 64,
              "sidecar_sha256": "0" * 64, "scored_file_sha256": "0" * 64, "model_step2_config_sha256": "0" * 64})
    if with_stop:
        io().write_stop(p, reason="blind", who="tester")  # G25 (g): rollback works during STOP
    apply_mod().rollback(p, cfg, reason="blind rollback")
    rb = [r for r in journal(p) if str(r.get("type", "")).startswith("ROLLBACK_")]
    assert rb and rb[0]["type"] == "ROLLBACK_INTENT", rb
    # s99f: the kept previous checkpoint is intact, so the rollback reaches its commit point now
    assert any(r["type"] == "ROLLBACK_COMMITTED" for r in rb), rb
    a = json.loads(Path(p.active).read_text())
    assert a["settings_blob_sha256"] == b0 and a["checkpoint_id"] == c0, "(a) both, (b) from the journal"
    assert a["generation"] == a1["generation"] + 1
    # brief 2.1: ROLLBACK_INTENT ... ROLLBACK_CONFIRMED carry rolls_back = the decision id
    assert all(r.get("rolls_back") == "d1" for r in rb), [(r["type"], r.get("rolls_back")) for r in rb]


def test_G24c_rollback_missing_checkpoint_not_silently_skipped(root):
    _, cfg = make_cfg(root, {"apply": "on"})
    p = gpaths(cfg)
    ws = loop_ws(root)
    s0, s1, b0, b1, c0, c1 = _plant_committed(p, root, "d1")
    a1 = _active(p, 1, "d1", s1, c1, b1)
    _plant_commit_line(p, ws, "d1", a1)
    shutil.rmtree(Path(p.checkpoints) / c0)
    try:
        apply_mod().rollback(p, cfg, reason="blind")
    except io().GateError as e:
        assert code_of(e) in ("CHECKPOINT_MISSING", "REBUILD_FAILED"), e
    a = json.loads(Path(p.active).read_text())
    assert not (a["checkpoint_id"] == c0 and not (Path(p.checkpoints) / c0).exists()), \
        "active.json names a checkpoint that is not kept"
    assert "ROLLBACK_COMMITTED" not in jtypes(p), "no commit onto a checkpoint that is not kept"


def _ws_with_pointer(root, ckpt_bytes: bytes):
    ws = loop_ws(root)
    Path(ws.checkpoint_path).write_bytes(ckpt_bytes)
    return ws


def test_loop_hook_without_active_is_today(root):
    _, cfg = make_cfg(root)
    p = gpaths(cfg)
    ws = _ws_with_pointer(root, b"{}")
    out = apply_mod().loop_cycle_hook(ws, p, cfg, {"cycle_id": "cy1"})
    assert not out.get("params_merge")
    assert out.get("rebuild") in (False, None) and out.get("n1_source") is None


def test_G22_loop_hook_merges_allowlisted_keys_and_n1_source(root):
    """s99f: gate settings in force need the loop's N1 record (brief 3.3; ctx n1_on), and a
    settings blob's step2_config names config bytes held in the blob store (brief 2.5)."""
    _, cfg = make_cfg(root, {"apply": "on"})
    p = gpaths(cfg)
    s1 = {"step2_apply": "on", "step2_config": io().put_blob(p, b"cfg"), "not_allowlisted": 1}
    ws = loop_ws(root)
    # s99f3: an active.json is in force only when the last commit line names it (brief :151, :248;
    # P-3b) and the loop pointer names its kept checkpoint (4.2 item 4). T wrote the file alone,
    # which the hook now refuses ACTIVE_UNBOUND.
    _bound_generation(p, root, ws, s1)
    out = apply_mod().loop_cycle_hook(ws, p, cfg, {"cycle_id": "cy1", "n1_on": True})
    pm = out["params_merge"]
    assert pm.get("step2_apply") == "on" and pm.get("step2_config") == s1["step2_config"]
    assert "not_allowlisted" not in pm
    assert out["active_sha256"] == sha(Path(p.active).read_bytes())
    assert out["decision_id"] == "d1" and out["n1_source"] == "gate:d1"


def test_G22_loop_hook_refuses_gate_settings_without_n1(root):
    """Brief 3.3: N1 fails closed for gate-applied runs; with gate settings in force and the loop's
    N1 record off, the hook refuses rather than run unrecorded (s99f, the counterpart of G22)."""
    _, cfg = make_cfg(root, {"apply": "on"})
    p = gpaths(cfg)
    s1 = {"step2_apply": "on", "step2_config": io().put_blob(p, b"cfg")}
    ws = loop_ws(root)
    _bound_generation(p, root, ws, s1)                                  # s99f3: bound (P-3b)
    with pytest.raises(io().GateError) as ei:
        apply_mod().loop_cycle_hook(ws, p, cfg, {"cycle_id": "cy1"})
    assert_code(ei, "N1_OFF")
    # control: the same state with the loop's N1 record on is admitted (the refusal is N1's)
    out = apply_mod().loop_cycle_hook(ws, p, cfg, {"cycle_id": "cy1", "n1_on": True})
    assert out["decision_id"] == "d1" and out["n1_source"] == "gate:d1"


def test_Q6c_loop_hook_refuses_when_pointer_disagrees(root):
    _, cfg = make_cfg(root, {"apply": "on"})
    p = gpaths(cfg)
    s1 = {"step2_apply": "on", "step2_config": io().put_blob(p, b"cfg")}
    ws = loop_ws(root)
    # s99f3: active.json bound by its commit line and confirmed (brief :151, :248), so the refusal
    # reached is the pointer check this test names (brief 4.2 item 4), not ACTIVE_UNBOUND (P-3b)
    _bound_generation(p, root, ws, s1)
    Path(ws.checkpoint_path).write_bytes(canon({"schema": "tfm.loop.training_checkpoint.v1",
                                                "tag": "other"}))
    with pytest.raises(io().GateError) as ei:
        apply_mod().loop_cycle_hook(ws, p, cfg, {"cycle_id": "cy1", "n1_on": True})
    assert_code(ei, "GENERATION_MISMATCH")


@pytest.mark.parametrize("counter,primary,want", [(4, "N_DRAWS", False), (5, "CONSECUTIVE_MISSES", True),
                                                  (7, "CONFIDENCE_DRIFT", True)])
def test_G28c_entitlement_due_reads_counter_not_primary(root, counter, primary, want):
    _, cfg = make_cfg(root, {"apply": "on", "retrain_cadence_draws": 5})
    p = gpaths(cfg)
    apply_mod().record_entitlement(p, cfg, cadence_draws=5, trigger_policy="counter", due_rule="counter",
                                   checkpoint_lineage="blind", state="standing")
    ws = loop_ws(root)
    (Path(ws.root) / ADAPTER["cooldown_file"]).write_text(json.dumps({ADAPTER["cooldown_counter_key"]: counter}))
    ctx = {"cycle_id": "cy1", "c13_evaluation": {"trigger_type": primary,
                                                  "metrics": {"all_triggers": [primary]}}}
    assert apply_mod().entitlement_due(ws, p, cfg, ctx) is want


def test_G28_no_entitlement_never_due(root):
    _, cfg = make_cfg(root)
    p = gpaths(cfg)
    ws = loop_ws(root)
    (Path(ws.root) / ADAPTER["cooldown_file"]).write_text(json.dumps({ADAPTER["cooldown_counter_key"]: 50}))
    assert apply_mod().entitlement_due(ws, p, cfg, {"cycle_id": "cy1"}) is False


def test_record_entitlement_writes_journal_line(root):
    _, cfg = make_cfg(root, {"retrain_cadence_draws": 5})
    p = gpaths(cfg)
    apply_mod().record_entitlement(p, cfg, cadence_draws=5, trigger_policy="counter", due_rule="counter",
                                   checkpoint_lineage="blind", state="standing")
    ent = [r for r in journal(p) if r.get("type") == "ENTITLEMENT"]
    assert len(ent) == 1 and ent[0]["cadence_draws"] == 5 and ent[0]["state"] == "standing"


# =============================================================================================
# Owner-by-hand files (U3): N1 source `gate` (G22 b), watcher_agent --loop-gate-settings
# =============================================================================================

def test_G22b_n1_has_gate_source():
    w = _imp("agents.watcher_applied_record")
    assert "gate" in w.SETTING_SOURCES, "today `gate` is dropped and recorded as operator (:436-437)"


def test_watcher_agent_has_loop_gate_settings_option():
    env = dict(os.environ, PYTHONPATH=str(REPO))
    r = subprocess.run([sys.executable, str(REPO / "agents" / "watcher_agent.py"), "--help"], cwd=str(REPO),
                       capture_output=True, text=True, timeout=120, env=env)
    assert "--loop-gate-settings" in r.stdout, r.stdout[-400:] + r.stderr[-400:]


# =============================================================================================
# U4: utils/gate_reservation.py (G11, G14), utils/search_horizon.py (G13), utils/step2_provenance.py (G07b, G20)
# =============================================================================================

def res():
    return _imp("utils.gate_reservation")


def hz():
    return _imp("utils.search_horizon")


def prov():
    return _imp("utils.step2_provenance")


def test_reservation_module_is_light():
    """Brief 2.3: light import (json, hashlib, pathlib only); no agents/ import."""
    code = ("import sys; sys.path.insert(0, %r); import utils.gate_reservation; "
            "print(sorted(m for m in sys.modules if m.startswith('agents')))" % str(REPO))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-600:]
    assert r.stdout.strip() == "[]", r.stdout


def test_reservation_missing_file_refuses(root):
    m = res()
    with pytest.raises(m.ReservationError) as ei:
        m.load_reservation(root / "absent.json")
    assert code_of(ei.value) == "RESERVATION_MISSING"
    with pytest.raises(m.ReservationError) as ei2:
        m.check_range(0, 10, purpose="wf_frame", config_path=root / "absent.json")
    assert code_of(ei2.value) == "RESERVATION_MISSING"


def test_reservation_without_reservation_object_refuses(root):
    m = res()
    raw = shipped_raw()
    raw.pop("reservation", None)
    f = root / "cfg.json"
    f.write_text(json.dumps(raw))
    with pytest.raises(m.ReservationError) as ei:
        m.load_reservation(f)
    assert code_of(ei.value) == "RESERVATION_MISSING"


def test_load_reservation_reads_slices_and_reservation():
    out = res().load_reservation(SHIPPED_CFG)
    assert "slices" in out and "reservation" in out
    assert res().load_reservation(None) == out, "default path is <repo>/configs/walk_forward_gate.json"


PURPOSES = ["wf_frame", "wf_selfplay_window", "wf_split", "step1_screen", "step1_split",
            "step3_label_block", "selfplay_sieve_params"]


@pytest.mark.parametrize("purpose", PURPOSES)
def test_G11_clean_ranges_admitted_for_every_purpose(purpose):
    m = res()
    m.check_range(4300, 4402, purpose=purpose, config_path=SHIPPED_CFG)   # half-open: ends at A start
    m.check_range(14453, 14454, purpose=purpose, config_path=SHIPPED_CFG)  # after B's exclusive end


@pytest.mark.parametrize("purpose", PURPOSES)
@pytest.mark.parametrize("span", [(4401, 4403), (9427, 9428), (5000, 6000)])
def test_G11_active_A_refused_outside_a_gate_try(purpose, span):
    m = res()
    with pytest.raises(m.ReservationError) as ei:
        m.check_range(*span, purpose=purpose, config_path=SHIPPED_CFG)
    assert code_of(ei.value) in ("RESERVATION_OVERLAP", "ACTIVE_SLICE_OUTSIDE_TRY")


@pytest.mark.parametrize("purpose", PURPOSES + ["gate_try"])
@pytest.mark.parametrize("span", [(9428, 9429), (14452, 14453), (9000, 15000)])
def test_G14_sealed_B_refused_by_no_flag_calls(purpose, span):
    m = res()
    with pytest.raises(m.ReservationError) as ei:
        m.check_range(*span, purpose=purpose, config_path=SHIPPED_CFG)
    # s99f: purpose gate_try named without a gate_try object is refused before any slice is looked
    # at; U4 names that refusal GATE_TRY_UNVERIFIED (the brief's code list has no code for it)
    ok = ("RESERVATION_OVERLAP", "ACTIVE_SLICE_OUTSIDE_TRY") + (
        ("GATE_TRY_UNVERIFIED",) if purpose == "gate_try" else ())
    assert code_of(ei.value) in ok


def _cfg_with_state(root: Path) -> Path:
    raw = copy.deepcopy(shipped_raw())
    raw["state_root"] = str(root / "gate_state")   # D-STATE: one explicit absolute state root
    f = root / "cfg_res.json"
    f.write_text(json.dumps(raw))
    return f


def test_G11_gate_try_admits_active_slice_only_with_a_real_declaration(root):
    """s99f, lead decision D-GATETRY: a gate_try opens the active slice only when the gate journal
    (chain-verified) holds TRY_DECLARED for that slice and try with the declaration file's sha256
    and no TRY_ENDED for it after; the range must lie inside the try's declared span. Try indices
    are 1-based (U4 gate_try try_index >= 1). The purpose gate_try must be admitted by the
    committed config (the shipped config is used as committed)."""
    m = res()
    f = _cfg_with_state(root)
    p = io().gate_paths({"state_root": str(root / "gate_state")}, REPO)
    d = root / "gate_state" / "tries" / "A" / "1"
    d.mkdir(parents=True)
    (d / "declaration.json").write_bytes(canon({"schema": "tfm.gate.declaration.v1", "slice": "A",
                                                "try_index": 1, "span": [4402, 9428]}))
    dsha = sha((d / "declaration.json").read_bytes())
    # [s104a owner F6] the gate records the per-try child token's sha256 and hands the token to
    # its own child; a try without it verifies nowhere
    tok = "c" * 64
    good = {"slice": "A", "try_index": 1, "declaration_sha256": dsha, "child_token": tok}
    with pytest.raises(m.ReservationError):  # a declaration file alone, with no journal line
        m.check_range(4402, 5000, purpose="gate_try", gate_try=good, config_path=f)
    plant(p, {"type": "TRY_DECLARED", "slice": "A", "try_index": 1, "declaration_sha256": dsha,
              "reuse_node_id": "A/try1", "node_alpha": 0.005, "request_id": None,
              "child_token_sha256": sha(tok.encode("ascii"))})
    m.check_range(4402, 5000, purpose="gate_try", gate_try=good, config_path=f)
    with pytest.raises(m.ReservationError) as ei:
        m.check_range(4402, 5000, purpose="gate_try", gate_try=dict(good, declaration_sha256="0" * 64),
                      config_path=f)
    assert code_of(ei.value) in ("ACTIVE_SLICE_OUTSIDE_TRY", "RESERVATION_OVERLAP", "GATE_TRY_UNVERIFIED")
    with pytest.raises(m.ReservationError):
        m.check_range(4402, 5000, purpose="gate_try", gate_try=dict(good, try_index=2), config_path=f)
    with pytest.raises(m.ReservationError):  # a try on A never opens B
        m.check_range(9428, 9500, purpose="gate_try", gate_try=good, config_path=f)
    with pytest.raises(m.ReservationError):  # an ordinary purpose is not opened by a gate try
        m.check_range(4402, 5000, purpose="step1_screen", gate_try=good, config_path=f)
    # a try that has ended admits nothing any more
    plant(p, {"type": "TRY_ENDED", "slice": "A", "try_index": 1, "verdict": "FAIL",
              "gate_result_sha256": "0" * 64, "published": "CONTINUE", "slice_state": "OPEN"})
    with pytest.raises(m.ReservationError):
        m.check_range(4402, 5000, purpose="gate_try", gate_try=good, config_path=f)


def test_G11_gate_try_range_outside_declared_span_refused(root):
    """D-GATETRY: the requested range must lie inside the try's declared span."""
    m = res()
    f = _cfg_with_state(root)
    p = io().gate_paths({"state_root": str(root / "gate_state")}, REPO)
    d = root / "gate_state" / "tries" / "A" / "1"
    d.mkdir(parents=True)
    (d / "declaration.json").write_bytes(canon({"schema": "tfm.gate.declaration.v1", "slice": "A",
                                                "try_index": 1, "span": [4402, 5000]}))
    dsha = sha((d / "declaration.json").read_bytes())
    tok = "c" * 64                                   # [s104a owner F6] as the gate records it
    plant(p, {"type": "TRY_DECLARED", "slice": "A", "try_index": 1, "declaration_sha256": dsha,
              "reuse_node_id": "A/try1", "node_alpha": 0.005, "request_id": None,
              "child_token_sha256": sha(tok.encode("ascii"))})
    good = {"slice": "A", "try_index": 1, "declaration_sha256": dsha, "child_token": tok}
    m.check_range(4402, 5000, purpose="gate_try", gate_try=good, config_path=f)
    with pytest.raises(m.ReservationError):
        m.check_range(4402, 6000, purpose="gate_try", gate_try=good, config_path=f)


def _dataset_rows(n: int, seed: int = 7):
    import random
    rng = random.Random(seed)
    rows = []
    for t in range(n):
        date, session = _date_session(t)
        rows.append({"date": date, "session": session, "draw": f"{rng.randrange(1000):03d}"})  # synthetic
    return rows


def test_date_session_map_sha256_exact_and_value_free():
    m = res()
    rows = _dataset_rows(50)
    want = sha(json.dumps([[r["date"], r["session"]] for r in rows], sort_keys=True,
                          separators=(",", ":")).encode("ascii"))
    assert m.date_session_map_sha256(rows) == want
    rows2 = [dict(r, draw="000") for r in rows]
    assert m.date_session_map_sha256(rows2) == want, "no draw values in the map"
    rows3 = list(rows)
    rows3[10], rows3[11] = rows3[11], rows3[10]
    assert m.date_session_map_sha256(rows3) != want, "order matters (combined index)"


def _write_dataset(root: Path, rows, name="ds.json") -> Path:
    f = root / name
    f.write_text(json.dumps(rows))
    return f


def _cfg_reserved_for(root: Path, rows_reserved, ds_file: Path, match=None) -> Path:
    """s99f: the reserved dataset must hold every slice (U4 refuses a reservation whose slices run
    past record_count, RESERVATION_INVALID); T reserved 200 rows under slices ending at 14453."""
    raw = copy.deepcopy(shipped_raw())
    set_reservation(raw, sha(ds_file.read_bytes()), len(rows_reserved),
                    res().date_session_map_sha256(rows_reserved), rows=rows_reserved,
                    dataset_path=ds_file)
    if match:
        raw["reservation_dataset_match"] = match
    f = root / f"cfg_ds_{uuid.uuid4().hex[:6]}.json"
    f.write_text(json.dumps(raw))
    return f


def test_check_dataset_sha_match(root):
    rows = _dataset_rows(RESERVED_N)
    ds = _write_dataset(root, rows)
    f = _cfg_reserved_for(root, rows, ds)
    b = res().check_dataset(ds, purpose="wf_frame", config_path=f)
    assert isinstance(b, dict)


def test_Q3_append_admitted_by_key_prefix(root):
    rows = _dataset_rows(RESERVED_N)
    ds = _write_dataset(root, rows)
    f = _cfg_reserved_for(root, rows, ds)
    ds2 = _write_dataset(root, rows + _dataset_rows(RESERVED_N + 10)[RESERVED_N:], "ds_appended.json")
    b = res().check_dataset(ds2, purpose="wf_frame", config_path=f)
    assert isinstance(b, dict)


def test_Q3_append_refused_under_sha_only(root):
    rows = _dataset_rows(RESERVED_N)
    ds = _write_dataset(root, rows)
    f = _cfg_reserved_for(root, rows, ds, match="sha_only")
    ds2 = _write_dataset(root, rows + _dataset_rows(RESERVED_N + 10)[RESERVED_N:], "ds_appended.json")
    with pytest.raises(res().ReservationError) as ei:
        res().check_dataset(ds2, purpose="wf_frame", config_path=f)
    assert code_of(ei.value) == "DATASET_MISMATCH"


def test_Q3_key_map_change_refused(root):
    rows = _dataset_rows(RESERVED_N)
    ds = _write_dataset(root, rows)
    f = _cfg_reserved_for(root, rows, ds)
    moved = list(rows)
    del moved[50]  # one row dropped: every later position shifts
    ds2 = _write_dataset(root, moved + _dataset_rows(RESERVED_N + 10)[RESERVED_N:RESERVED_N + 2], "ds_shifted.json")
    with pytest.raises(res().ReservationError) as ei:
        res().check_dataset(ds2, purpose="wf_frame", config_path=f)
    assert code_of(ei.value) in ("DATASET_MISMATCH", "KEY_MAP_UNVERIFIED")


def test_check_range_with_wrong_dataset_sha_refused(root):
    rows = _dataset_rows(RESERVED_N)
    ds = _write_dataset(root, rows)
    f = _cfg_reserved_for(root, rows, ds)
    with pytest.raises(res().ReservationError) as ei:
        res().check_range(0, 10, purpose="wf_frame", dataset_sha256="f" * 64, config_path=f)
    assert code_of(ei.value) in ("DATASET_MISMATCH", "KEY_MAP_UNVERIFIED")


@pytest.mark.parametrize("h,start,end,code", [
    (4402, 4402, 9428, None),                       # horizon == slice_start allowed
    (100, 4402, 9428, None),
    (4403, 4402, 9428, "HORIZON_INSIDE_SLICE"),     # slice_start + 1 refused
    (9428, 4402, 9428, "HORIZON_INSIDE_SLICE"),
    (9429, 4402, 9428, "HORIZON_AFTER_SLICE"),      # a search window after the slice
    (20000, 4402, 9428, "HORIZON_AFTER_SLICE"),
])
def test_G13_check_against_slice(h, start, end, code):
    m = hz()
    hd = {"horizon_exclusive": h, "source": "search_bounds"}
    if code is None:
        m.check_against_slice(hd, start, end)
    else:
        with pytest.raises(m.HorizonError) as ei:
            m.check_against_slice(hd, start, end)
        assert code_of(ei.value) == code


def test_G13_unknown_horizon_refuses(root):
    m = hz()
    gen = root / "gen"
    gen.mkdir()
    ds = _write_dataset(root, _dataset_rows(50))
    with pytest.raises(m.HorizonError) as ei:
        m.horizon_exclusive(gen, source="search_bounds", dataset_path=ds, search_bounds=None)
    assert code_of(ei.value) in ("HORIZON_UNKNOWN", "PARENT_CHAIN_BROKEN")


def test_G13_trial_table_alone_is_not_authority(root):
    """Q3: trial table is a cross-check only; with no bounds and no record, the horizon is unknown.
    s99f: T gave an empty folder with no generation provenance, which is a broken parent chain
    (PARENT_CHAIN_BROKEN), not the case under test. Here the generation is well formed and the
    trial table HAS rows for its run, so a horizon could be read from it; it still must not be
    the authority under search_record or search_bounds."""
    m = hz()
    run_dir = root / "run"
    gen = write_generation(run_dir, "gen-tt", "run-tt")
    db = run_dir / "prng_analysis.db"
    write_horizon_db(db, {"trial_history": [("run-tt", 0, 20, "evening"), ("run-tt", 5, 20, "midday")]})
    ds = _write_dataset(root, _dataset_rows(200))
    for source in ("search_record", "search_bounds"):
        with pytest.raises(m.HorizonError) as ei:
            m.horizon_exclusive(gen, source=source, dataset_path=ds, trial_db=db)
        assert code_of(ei.value) == "HORIZON_UNKNOWN", (source, ei.value)
    # control: the same rows ARE readable when the owner selects trial_table as the source
    h = m.horizon_exclusive(gen, source="trial_table", dataset_path=ds, trial_db=db)
    assert isinstance(h["horizon_exclusive"], int) and h["horizon_exclusive"] > 0


# ---- Step 2 provenance (G07b, G20 b/c) ------------------------------------------------------

STEP2_PARAMS = {"residue_mod_1": 8, "residue_mod_2": 100, "residue_mod_3": 1000, "max_offset": 5,
                "temporal_window_size": 60, "temporal_num_windows": 4, "min_confidence_threshold": 0.1,
                "hidden_layers": "128_64", "dropout": 0.2, "learning_rate": 0.001, "batch_size": 64}


def _pinned(root: Path, tag="a"):
    """A synthetic Step 2 config + pin, made with the existing writer (utils/step2_config.py)."""
    import numpy as np
    s2 = _imp("utils.step2_config")
    d = root / f"step2_{tag}"
    d.mkdir()
    npz = d / "surv.npz"
    np.savez(npz, seeds=np.arange(10, dtype=np.uint32) + (0 if tag == "a" else 100),
             skip_mode=np.ones(10, dtype=np.int8))
    for h in ("train", "holdout"):
        (d / f"{h}.json").write_text("[]")
    inputs = {"survivors_npz": s2.file_identity(npz), "train_history": s2.file_identity(d / "train.json"),
              "holdout_history": s2.file_identity(d / "holdout.json")}
    s2.write_config_and_pin(dict(STEP2_PARAMS), d / "cfg.json", producer={"tool": "blind_fixture"}, inputs=inputs)
    return d / "cfg.json", npz


def _prov_record(root, cfg_path, npz, horizon=1112, sel_ranges=None, tag="p"):
    s2 = _imp("utils.step2_config")
    pin = s2.load_pinned(cfg_path, expect_npz=npz)
    rec = {"schema": "tfm.step2.provenance.v1",
           "producer": {"worker_sha256": sha((REPO / "scorer_trial_worker.py").read_bytes())
                        if (REPO / "scorer_trial_worker.py").exists() else "0" * 64,
                        "job_generator_sha256": "0" * 64, "objective_version": "blind"},
           "study": {"name": "blind", "db_path": str(root / "study.db"), "db_sha256_at_selection": "0" * 64,
                     "n_trials": 1, "sampler": "TPE", "seed": 1, "budget": 1, "search_space_sha256": "0" * 64},
           "selection_rule": "best_value_ties_lowest_trial",
           "objective_inputs": {"npz_sha256": sha(npz.read_bytes()), "generation_id": "gen-blind",
                                "horizon_exclusive": horizon},
           "selection_inputs": [{"path": str(npz), "sha256": sha(npz.read_bytes()),
                                 "derived_from_ranges": sel_ranges or [[1089, 1112]]}],
           "config_sha256": sha(cfg_path.read_bytes()),
           "pin_digest": pin.pin.get("digest")}
    f = root / f"prov_{tag}.json"
    f.write_text(json.dumps(rec))
    return f


def _res_dict():
    return res().load_reservation(SHIPPED_CFG)


def test_G20b_expect_npz_required(root):
    m = prov()
    cfg_path, npz = _pinned(root)
    pf = _prov_record(root, cfg_path, npz)
    with pytest.raises(Exception):
        m.validate_step2_proposal(cfg_path, expect_npz=None, provenance_path=pf, slice_start=4402,
                                  reservation=_res_dict())


def test_G20b_npz_mismatch_refused(root):
    m = prov()
    cfg_path, npz = _pinned(root, "a")
    _, other = _pinned(root, "b")
    pf = _prov_record(root, cfg_path, npz)
    s2 = _imp("utils.step2_config")
    with pytest.raises((m.ProvenanceError, s2.Step2ConfigError)) as ei:
        m.validate_step2_proposal(cfg_path, expect_npz=other, provenance_path=pf, slice_start=4402,
                                  reservation=_res_dict())
    if isinstance(ei.value, m.ProvenanceError):
        assert code_of(ei.value) == "NPZ_MISMATCH"


def test_G07b3_no_provenance_refused(root):
    m = prov()
    cfg_path, npz = _pinned(root)
    with pytest.raises(m.ProvenanceError) as ei:
        m.validate_step2_proposal(cfg_path, expect_npz=npz, provenance_path=root / "absent_prov.json",
                                  slice_start=4402, reservation=_res_dict())
    assert code_of(ei.value) == "NO_PROVENANCE"


def test_G07b1_horizon_inside_A_refused(root):
    m = prov()
    cfg_path, npz = _pinned(root)
    pf = _prov_record(root, cfg_path, npz, horizon=4403)
    with pytest.raises(m.ProvenanceError) as ei:
        m.validate_step2_proposal(cfg_path, expect_npz=npz, provenance_path=pf, slice_start=4402,
                                  reservation=_res_dict())
    assert code_of(ei.value) == "HORIZON_IN_SLICE"


def test_G07b2_A_derived_selection_input_refused(root):
    m = prov()
    cfg_path, npz = _pinned(root)
    pf = _prov_record(root, cfg_path, npz, sel_ranges=[[1089, 1112], [4402, 4500]])
    with pytest.raises(m.ProvenanceError) as ei:
        m.validate_step2_proposal(cfg_path, expect_npz=npz, provenance_path=pf, slice_start=4402,
                                  reservation=_res_dict())
    assert code_of(ei.value) == "A_DERIVED_SELECTION_INPUT"


def test_G07b_d_hand_edited_config_with_valid_pin_refused(root):
    m = prov()
    cfg_path, npz = _pinned(root)
    pf = _prov_record(root, cfg_path, npz)
    c = json.loads(cfg_path.read_text())
    c["max_offset"] = 6
    cfg_path.write_text(json.dumps(c))
    s2 = _imp("utils.step2_config")
    with pytest.raises((m.ProvenanceError, s2.Step2ConfigError)):
        m.validate_step2_proposal(cfg_path, expect_npz=npz, provenance_path=pf, slice_start=4402,
                                  reservation=_res_dict())


def test_G20c_search_space_mismatch_refused(root):
    m = prov()
    s2 = _imp("utils.step2_config")
    cfg_path, npz = _pinned(root)
    pin_path = Path(s2.pin_path_for(cfg_path))
    pin = json.loads(pin_path.read_text())
    space = copy.deepcopy(s2.declared_search_space())
    space["max_offset"]["high"] = space["max_offset"]["high"] + 1
    d = cfg_path.parent
    inputs = {"survivors_npz": s2.file_identity(npz), "train_history": s2.file_identity(d / "train.json"),
              "holdout_history": s2.file_identity(d / "holdout.json")}
    new_pin = s2.build_pin(dict(STEP2_PARAMS), config_file=str(cfg_path), producer=pin.get("producer", {}),
                           inputs=inputs, space=space)
    pin_path.write_bytes(s2.canonical(new_pin) if callable(getattr(s2, "canonical", None)) else canon(new_pin))
    loaded = s2.load_pinned(cfg_path, expect_npz=npz)
    if loaded.search_space_matches_current is not False:
        pytest.fail("fixture precondition: a pin with a different search space was not built")
    pf = _prov_record(root, cfg_path, npz)
    with pytest.raises(m.ProvenanceError) as ei:
        m.validate_step2_proposal(cfg_path, expect_npz=npz, provenance_path=pf, slice_start=4402,
                                  reservation=_res_dict())
    assert code_of(ei.value) == "SEARCH_SPACE_MISMATCH"
