"""Synthetic fixtures for item 7 U4 tests (reservation, horizon, Step 2 provenance).

No real draw value anywhere: datasets are generated (date, session, draw) lists whose draws
are a fixed arithmetic pattern. Stored order puts evening before midday on a shared date
(the real dataset's order from row 1039; DAILY3_CONSUMER_CONTRACT_v1.md:443-446).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SCHEMA_TABLES = """
CREATE TABLE step1_search (search_id TEXT PRIMARY KEY, study_name TEXT, search_space_json TEXT,
  session_options_json TEXT, dataset_sha256 TEXT);
CREATE TABLE step1_chunk_open (chunk_id TEXT PRIMARY KEY, search_id TEXT, study_name TEXT);
CREATE TABLE step1_chunk_link (link_id TEXT PRIMARY KEY, search_id TEXT, chunk_id TEXT,
  generation_id TEXT);
CREATE TABLE step1_trial_history (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT,
  trial_number INTEGER, offset INTEGER, window_size INTEGER, session TEXT,
  UNIQUE(run_id, trial_number));
"""
SESSION_OPTIONS = [["midday", "evening"], ["midday"], ["evening"]]


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_rows(n: int, start=dt.date(2001, 1, 1), first_evening_only: int = 0) -> List[Dict[str, Any]]:
    """n records; the first `first_evening_only` dates carry an evening only, then each date
    carries evening then midday (stored order)."""
    rows, d, i = [], start, 0
    while len(rows) < n:
        sessions = ["evening"] if i < first_evening_only else ["evening", "midday"]
        for s in sessions:
            if len(rows) < n:
                rows.append({"date": d.isoformat(), "session": s, "draw": (len(rows) * 37 + 11) % 1000})
        d += dt.timedelta(days=1)
        i += 1
    return rows


def write_rows(path: Path, rows) -> str:
    path.write_text(json.dumps(rows))
    return sha256_file(path)


def key_map_sha(rows) -> str:
    keys = [[str(r["date"]), str(r["session"])] for r in rows]
    return hashlib.sha256(json.dumps(keys, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def make_config(path: Path, rows, dataset_sha: str, slices: Dict[str, Dict[str, Any]],
                state_root: Optional[Path] = None, gate_try_purposes=None,
                dataset_path: Optional[Path] = None, **extra) -> Path:
    """A reservation config. [s99f] gate_try_purposes: reservation.gate_try_purposes (None =
    key absent = no purpose admitted to the active slice). dataset_path: reservation.dataset_path
    (absolute); None = the file daily3.json beside the config when its sha256 is dataset_sha
    (the reserved file, so a shorter prefix of it can be verified key by key, P-B)."""
    cfg = {"slices": slices,
           "reservation": {"dataset_sha256": dataset_sha, "record_count": len(rows),
                           "date_session_map_sha256": key_map_sha(rows)}}
    if dataset_path is None:
        cand = Path(path).parent / "daily3.json"
        if cand.is_file() and sha256_file(cand) == dataset_sha:
            dataset_path = cand
    if dataset_path is not None:
        cfg["reservation"]["dataset_path"] = str(Path(dataset_path).resolve())
    if gate_try_purposes is not None:
        cfg["reservation"]["gate_try_purposes"] = list(gate_try_purposes)
    if state_root is not None:
        cfg["state_root"] = str(state_root)
    cfg["horizon_source"] = "search_bounds"     # [s99f R-8] as committed; extra may override
    cfg.update(extra)
    path.write_text(json.dumps(cfg, indent=1))
    return path


def default_slices(a=(80, 120), b=(120, 160), rows=None) -> Dict[str, Dict[str, Any]]:
    out = {"A": {"range": list(a), "state": "active"}, "B": {"range": list(b), "state": "sealed"}}
    if rows is not None:
        out["A"]["dates"] = [rows[a[0]]["date"], rows[a[1] - 1]["date"]]
        out["B"]["dates"] = [rows[b[0]]["date"], rows[b[1] - 1]["date"]]
    return out


DEFAULT_TRY_SPANS = {"A": (80, 120), "B": (120, 160)}     # the spans of default_slices()
TREE = Path(__file__).resolve().parents[4]


def gate_io_paths(state_root: Path):
    """[s99f] The real gate I/O module (agents/walk_forward_gate_io.py) and its paths for an
    explicit absolute state root (lead D-STATE: no null default)."""
    import sys
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    from agents import walk_forward_gate_io as io
    return io, io.gate_paths({"state_root": str(Path(state_root).resolve())}, TREE)


def state_root_for(tmp_path: Path) -> Path:
    """[s101x H-2] A gate state root for a test: <tmp_path>/gate_state, unless tmp_path lies under
    a prefix the gate refuses for durable state (agents/walk_forward_gate_io.REFUSED_PREFIXES,
    e.g. pytest's default basetemp under /tmp); then a fresh folder under $U3_TEST_TMP (default
    /var/tmp, as tests/test_walk_forward_gate_s99f3.py). The refusal itself is not changed."""
    import os
    import sys
    import tempfile
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    from agents import walk_forward_gate_io as io
    t = str(Path(tmp_path).resolve())
    if not any(t == p or t.startswith(p + "/") for p in io.REFUSED_PREFIXES):
        return Path(tmp_path) / "gate_state"
    return Path(tempfile.mkdtemp(prefix="gate_state_", dir=os.environ.get("U3_TEST_TMP", "/var/tmp")))


def journal_append(state_root: Path, rec: Dict[str, Any]) -> Dict[str, Any]:
    """[s99f R-1/R-3] One gate journal line written by the gate's own writer (journal_lock +
    journal_append of agents/walk_forward_gate_io.py)."""
    io, paths = gate_io_paths(state_root)
    io.ensure_root(paths)
    with io.journal_lock(paths, timeout_s=5):
        return io.journal_append(paths, dict(rec))


def plant_declaration(state_root: Path, slice_name: str, try_index: int, *,
                      span: Optional[Sequence[int]] = None, journal: bool = False,
                      child_token: Optional[str] = None,
                      legacy_no_token: bool = False,
                      cuts: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """A declaration file under <state_root>/tries/<slice>/<i>/ naming slice, try and span
    (span defaults to the slice's span in default_slices()). journal=True also writes its
    TRY_DECLARED line (s99f: only a journal-declared, not-ended try verifies); journal=False
    plants the file alone, as a forger would. [s101x X1-2] child_token (hex64): TRY_DECLARED
    records its sha256, as the gate does; the returned gate_try names the try only (no token).
    [s104a owner F6] journal=True with no child_token: a token is made and recorded, as the gate
    always does, and the returned gate_try carries it (the gate's own child's view; a try with no
    recorded token is refused everywhere). legacy_no_token=True writes the line with no token
    hash (a try declared before the per-try secret), returning the bare gate_try."""
    if journal and child_token is None and not legacy_no_token:
        tok = hashlib.sha256(f"s104a-fixture-token/{slice_name}/{try_index}".encode()).hexdigest()
        gt = plant_declaration(state_root, slice_name, try_index, span=span, journal=True,
                               child_token=tok, cuts=cuts)
        return dict(gt, child_token=tok)
    d = state_root / "tries" / slice_name / str(try_index)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "declaration.json"
    sp = list(span) if span is not None else list(DEFAULT_TRY_SPANS.get(slice_name, (0, 1)))
    body = {"schema": "tfm.gate.declaration.v1", "slice": slice_name, "try_index": try_index,
            "span": sp}
    if cuts is not None:        # [s104a owner R12] the try's declared origin cuts (geometry.cuts)
        body["geometry"] = {"cuts": list(cuts)}
    p.write_text(json.dumps(body, sort_keys=True))
    gt = {"slice": slice_name, "try_index": try_index, "declaration_sha256": sha256_file(p)}
    if journal:
        journal_append(state_root, {"type": "TRY_DECLARED", "slice": slice_name,
                                    "try_index": try_index,
                                    "declaration_sha256": gt["declaration_sha256"],
                                    "reuse_node_id": f"{slice_name}/try{try_index}",
                                    "node_alpha": 0.005, "request_id": None,
                                    **({"child_token_sha256": hashlib.sha256(
                                        child_token.encode("ascii")).hexdigest()}
                                       if child_token is not None else {})})
    return gt


def end_try(state_root: Path, slice_name: str, try_index: int, *, closes: bool = False):
    """[s99f R-3] The try's TRY_ENDED line (closes=True: a PASS that closes the slice)."""
    return journal_append(state_root, {"type": "TRY_ENDED", "slice": slice_name,
                                       "try_index": try_index,
                                       "verdict": "PASS" if closes else "FAIL",
                                       "gate_result_sha256": None,
                                       "published": "PASS" if closes else "CONTINUE",
                                       "slice_state": "CLOSED" if closes else "OPEN"})


# ------------------------------------------------------------------ generations
def make_run(run_dir: Path, rows) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    ds = run_dir / "daily3.json"
    sha = write_rows(ds, rows)
    db = run_dir / "prng_analysis.db"
    c = sqlite3.connect(db)
    c.executescript(SCHEMA_TABLES)
    c.commit()
    c.close()
    (run_dir / ".s172_accumulator" / "generations").mkdir(parents=True, exist_ok=True)
    (run_dir / "optuna_studies").mkdir(exist_ok=True)
    return {"run_dir": run_dir, "dataset": ds, "dataset_sha256": sha, "db": db}


def add_generation(run: Dict[str, Any], gid: str, *, parent: Optional[str] = None,
                   run_id: Optional[str] = None, npz_bytes: bytes = b"",
                   search_space: Optional[Dict[str, Any]] = None,
                   study_trials: Optional[Sequence[Dict[str, Any]]] = None,
                   trial_rows: Sequence[Dict[str, Any]] = (),
                   session_options=SESSION_OPTIONS, dataset_sha: Optional[str] = None) -> Path:
    """A generation folder (provenance.json, an NPZ stand-in), and optionally its search
    record (search_space), its Optuna study (study_trials: {offset, window_size,
    session_idx, value}) and trial table rows."""
    gdir = run["run_dir"] / ".s172_accumulator" / "generations" / f"{gid}--{hashlib.sha256(gid.encode()).hexdigest()[:16]}"
    gdir.mkdir(parents=True)
    npz = gdir / "bidirectional_survivors_binary.npz"
    npz.write_bytes(npz_bytes or f"npz-stand-in {gid}".encode())
    run_id = run_id or f"run_{gid}"
    prov = {"generation_id": gid, "parent_generation_id": parent, "run_id": run_id,
            "artifact_sha256": sha256_file(npz)}
    (gdir / "provenance.json").write_text(json.dumps(prov, sort_keys=True))
    c = sqlite3.connect(run["db"])
    study_name = None
    if search_space is not None:
        sid, chunk = f"s1s-{gid}", f"chk-{gid}"
        study_name = f"window_opt_{gid}".replace("-", "_")
        c.execute("insert into step1_search values (?,?,?,?,?)",
                  (sid, study_name, json.dumps(search_space), json.dumps(session_options),
                   dataset_sha or run["dataset_sha256"]))
        c.execute("insert into step1_chunk_open values (?,?,?)", (chunk, sid, study_name))
        c.execute("insert into step1_chunk_link values (?,?,?,?)", (f"lnk-{gid}", sid, chunk, gid))
    for i, r in enumerate(trial_rows):
        c.execute("insert into step1_trial_history (run_id, trial_number, offset, window_size, "
                  "session) values (?,?,?,?,?)",
                  (run_id, i, r["offset"], r["window_size"], r.get("session")))
    c.commit()
    c.close()
    if study_trials is not None:
        make_window_study(run["run_dir"] / "optuna_studies" / f"{study_name}.db", study_name,
                          study_trials)
    return gdir


def make_window_study(db: Path, name: str, trials: Sequence[Dict[str, Any]]) -> None:
    import optuna
    from optuna.distributions import IntDistribution
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(study_name=name, storage=f"sqlite:///{db}", direction="maximize")
    for t in trials:
        st.add_trial(optuna.trial.create_trial(
            params={"offset": t["offset"], "window_size": t["window_size"],
                    "session_idx": t["session_idx"]},
            distributions={"offset": IntDistribution(0, 10000),
                           "window_size": IntDistribution(1, 500),
                           "session_idx": IntDistribution(0, 2)},
            value=float(t.get("value", 1.0))))


def pinned_space(anchor: int, size: int, sessions) -> Dict[str, Any]:
    return {"kind": "pinned", "effective": {"window_anchor": anchor, "window_size": size,
                                            "sessions": list(sessions), "generator_phase": 0}}


def bounds_space(omin, omax, wmin, wmax) -> Dict[str, Any]:
    return {"kind": "bounds", "generator_phase": 0,
            "bounds": {"offset": {"min": omin, "max": omax},
                       "window_size": {"min": wmin, "max": wmax}}}


FAKE_WORKER = r'''#!/usr/bin/env python3
"""Test double of scorer_trial_worker.py (item 7 U4 tests only). Same argv and the same
result path, Path.home()/distributed_prng_analysis/scorer_trial_results/trial_NNNN.json.
accuracy is a deterministic function of the params (no data read)."""
import json, sys, socket, time
from pathlib import Path
npz, train, hold, tid = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
p = json.loads(sys.argv[sys.argv.index("--params-json") + 1])
acc = round(p["residue_mod_1"] * 0.01 + p["dropout"] + (p["temporal_num_windows"] % 3) * 0.1, 6)
d = Path.home() / "distributed_prng_analysis" / "scorer_trial_results"
d.mkdir(parents=True, exist_ok=True)
(d / f"trial_{tid:04d}.json").write_text(json.dumps({"trial_id": tid, "params": p,
    "accuracy": acc, "status": "success", "error": None, "hostname": socket.gethostname(),
    "timestamp": time.time()}))
print(json.dumps({"status": "success", "trial_id": tid, "accuracy": acc}))
'''


def write_fake_worker(path: Path) -> Path:
    path.write_text(FAKE_WORKER)
    return path
