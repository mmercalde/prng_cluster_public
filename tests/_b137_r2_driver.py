#!/usr/bin/env python3
"""[s444a] B137 fix round 2 driver (CPU only, no network): the real ScriptsCoordinator.rescore() of rigX's job
(tests/test_b137_dead_rig.py coord_case, chunk_0000 -> rigX, chunk_0001 -> localhost), killed by SIGKILL at a
chosen point of one recorded move (owner 2026-12-19 19:28, point 4).

    _b137_r2_driver.py FOLDER KIND POINT
KIND:  aside    a file is put at chunk_0000's result path first; the move is the set-aside before the re-score
       stopped  the re-score overruns (its job half-writes the file and sleeps); the move is into stopped_rescore/
       none     no kill (POINT ignored)
POINT: before_move  the coordinator dies after the "moving" line, before os.replace
       after_move   the coordinator dies after os.replace, before the "moved" line
B137_R2_MUTANT (JSON {"old": ..., "new": ...}): run on scripts_coordinator.py with that text replaced.
"""
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))
from _pytest.monkeypatch import MonkeyPatch      # noqa: E402
import test_b137_dead_rig as B                   # noqa: E402

if os.environ.get("B137_R2_MUTANT"):
    m = json.loads(os.environ["B137_R2_MUTANT"])
    src = (REPO / "scripts_coordinator.py").read_text()
    assert src.count(m["old"]) == 1, m["old"]
    mod = type(sys)("scripts_coordinator_r2_mutant")
    mod.__file__ = str(REPO / "scripts_coordinator.py")
    sys.modules[mod.__name__] = mod
    exec(compile(src.replace(m["old"], m["new"]), mod.__file__, "exec"), mod.__dict__)
    B.SC = mod
SC = B.SC
tmp, kind, point = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
tmp.mkdir(parents=True, exist_ok=True)
mp = MonkeyPatch()
c, new, mpath, calls = B.coord_case(tmp, mp, n_jobs=2)
(tmp / "mpath").write_text(str(mpath))
target_dir = {"aside": "set_aside_before_rescore", "stopped": "stopped_rescore"}.get(kind)


def die(why):
    (tmp / "killed_at").write_text(why)
    os.kill(os.getpid(), signal.SIGKILL)


real_replace = os.replace


def replace(src, dst, *a, **k):
    if point == "before_move" and Path(dst).parent.name == target_dir:
        die("before_move")
    return real_replace(src, dst, *a, **k)


real_log = SC.ScriptsCoordinator._job_log


def job_log(self, line):
    if point == "after_move" and line.get("event") == "moved" and line.get("kind") == target_dir:
        die("after_move")
    return real_log(self, line)


def job(self, node, job, gpu_id):
    out = Path(job.expected_output) if job.expected_output.startswith("/") else tmp / job.expected_output
    out.parent.mkdir(parents=True, exist_ok=True)
    if kind == "stopped":
        self._run_local(f"echo $$ >> {tmp}/jobpids; printf '[1, 2' > {out}; sleep 30", timeout=60, cwd=str(tmp))
        return SC.JobResult(job.job_id, False, node.hostname, gpu_id, 0.5, error="stopped",
                            failure_mode=SC.FailureMode.TIMEOUT)
    out.write_text('[{"seed": 5}]')
    return SC.JobResult(job.job_id, True, node.hostname, gpu_id, 0.5, output_file=job.expected_output)


mp.setattr(SC.os, "replace", replace)
mp.setattr(SC.ScriptsCoordinator, "_job_log", job_log)
mp.setattr(SC.ScriptsCoordinator, "_execute_job", job)
mp.setattr(SC, "RESCORE_KILL_GRACE_S", 0.5)
k = new()
if kind in ("aside", "none"):
    (mpath.parent / "chunk_0000.json").write_text('[{"seed": 7, "old": true}]')
res = k.rescore(str(mpath), ["rigX"], 1.0 if kind == "stopped" else 3600.0, margin_s=0.0)
print("RESULT", json.dumps(res), flush=True)
