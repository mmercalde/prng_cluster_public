"""[ITEM7 Lane 1, U3] Test doubles and synthetic builders for the apply-path suites.

Loaded by path (tests/test_walk_forward_gate_apply.py, tests/test_walk_forward_gate_loop_hook.py).
Never under agents/, utils/ or scripts/ (brief: a double for another unit's module lives here only).

  * fake_gate_core_module()  : stands in for U2's agents.walk_forward_gate (load_gate_config only:
                               reads the JSON, no schema check). Used by the loop-hook suite only.
  * fake_stats_module(passed): stands in for U2's agents.walk_forward_gate_stats.calibration_status.
  * plant_try(...)           : writes what U2 writes for one ended try (declaration.json,
                               gate_result.json, TRY_DECLARED, TRY_ENDED) with the fields U3 reads
                               (agents/walk_forward_gate_apply.DECL). Synthetic; no draw value.
  * make_checkpoint(...)     : a synthetic loop checkpoint (tfm.loop.training_checkpoint.v1).
"""
import hashlib
import json
import os
import types
from pathlib import Path


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fake_gate_core_module():
    m = types.ModuleType("agents.walk_forward_gate")
    m.__file__ = __file__ + "#fake_walk_forward_gate"

    def load_gate_config(path):
        return json.loads(Path(path).read_text())

    m.load_gate_config = load_gate_config
    m.U3_DOUBLE = True
    return m


def fake_stats_module(passed=True, record="c" * 64):
    m = types.ModuleType("agents.walk_forward_gate_stats")
    m.__file__ = __file__ + "#fake_walk_forward_gate_stats"
    m.calls = []

    def calibration_status(cfg, *, pass_test, geometry):
        m.calls.append((pass_test, geometry))
        return {"passed": bool(m.passed), "record_sha256": record if m.passed else None}

    m.passed = passed
    m.calibration_status = calibration_status
    m.U3_DOUBLE = True
    return m


def calibration_ok(cfg, *, pass_test, geometry):
    return {"passed": True, "record_sha256": "c" * 64}


def make_checkpoint(d, tag="a", rows_n=12, step2_config_sha=None):
    d = Path(d)
    (d / "models").mkdir(parents=True, exist_ok=True)
    sp = d / "survivors_with_scores.json"
    sp.write_text(json.dumps([{"seed": 1000 + i, "tag": tag} for i in range(rows_n)]))
    ssha = sha(sp.read_bytes())
    dc = {"training_input": {"file": sp.name, "file_sha256": ssha, "rows": rows_n}}
    if step2_config_sha is not None:
        dc["step2"] = {"config_sha256": step2_config_sha}
    sd = d / "models" / "best_model.meta.json"
    sd.write_text(json.dumps({"data_context": dc}))
    mp = d / "models" / "best_model.cbm"
    mp.write_bytes(b"synthetic-model-" + tag.encode())
    return {"schema": "tfm.loop.training_checkpoint.v1", "origin": "imported", "cycle_id": None,
            "scored": {"path": str(sp), "sha256": ssha, "rows": rows_n},
            "sidecar": {"path": str(sd), "sha256": sha(sd.read_bytes())},
            "model": {"path": str(mp), "sha256": sha(mp.read_bytes())}}


def write_pointer(pointer, ck):
    Path(pointer).parent.mkdir(parents=True, exist_ok=True)
    Path(pointer).write_text(json.dumps(ck, indent=2, sort_keys=True, ensure_ascii=True) + "\n")


def plant_try(GIO, paths, *, slice_="A", try_index=1, verdict="PASS", published=None,
              incumbent_sha, challenger, allowlist, workspace, loop_identity,
              survivor_npz_sha256=None, pass_test="per_draw_exact", geometry=None,
              timeout_s=5.0):
    """What U2 would write for one ended try. Returns the TRY_ENDED record."""
    published = published or ("PASS" if verdict == "PASS" else "CONTINUE")
    base = Path(paths.tries) / slice_ / str(try_index)
    base.mkdir(parents=True, exist_ok=True)
    decl = {"schema": "tfm.gate.declaration.v1", "slice": slice_, "try_index": try_index,
            "incumbent": {"settings_sha256": incumbent_sha},
            "challenger": {"settings": challenger}, "allowlist": list(allowlist),
            "consumer": {"workspace": workspace, "loop_identity": loop_identity,
                         "survivor_npz_sha256": survivor_npz_sha256},
            "pass_test": pass_test, "geometry": geometry or {"origins": 8, "n": 5026}}
    dsha = GIO.atomic_write_json(base / "declaration.json", decl)
    res = {"schema": "tfm.gate_result.v1", "verdict": verdict, "declaration_sha256": dsha}
    rsha = GIO.atomic_write_json(base / "gate_result.json", res)
    with GIO.journal_lock(paths, timeout_s=timeout_s):
        GIO.journal_append(paths, {"type": "TRY_DECLARED", "slice": slice_,
                                   "try_index": try_index, "declaration_sha256": dsha,
                                   "reuse_node_id": f"{slice_}:{try_index}", "node_alpha": 0.005,
                                   "request_id": None})
        te = GIO.journal_append(paths, {"type": "TRY_ENDED", "slice": slice_,
                                        "try_index": try_index, "verdict": verdict,
                                        "gate_result_sha256": rsha, "published": published,
                                        "slice_state": "CLOSED" if verdict == "PASS" else "OPEN"})
    return te


def hold_lock_script(lock_path, seconds, ready_file, kind="flock"):
    """Python source for a child that takes an exclusive flock on lock_path and sleeps."""
    return (
        "import fcntl, os, sys, time\n"
        f"fd = os.open({str(lock_path)!r}, os.O_RDWR | os.O_CREAT, 0o644)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        f"open({str(ready_file)!r}, 'w').write(str(os.getpid()))\n"
        f"time.sleep({float(seconds)})\n"
    )


def wait_file(p, timeout=20.0):
    import time
    t = time.time()
    while time.time() - t < timeout:
        if os.path.exists(p):
            return True
        time.sleep(0.02)
    return False
