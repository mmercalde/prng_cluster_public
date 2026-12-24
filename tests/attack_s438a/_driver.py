#!/usr/bin/env python3
"""s438a attack driver (CPU only, no network): the real ScriptsCoordinator.rescore() of rigX's job in a folder
of its own (tests/test_b137_dead_rig.py coord_case), with one localhost job command from argv.

    _driver.py FOLDER MODE TIME_LEFT GRACE CMD [MARGIN]
[s444a] MARGIN: --rescore-margin-s (default 0: the stop at the time left, as this driver had it).
TIME_LEFT "W@EPOCH": W less the seconds since EPOCH, taken just before the coordinator is built (as the
      shell passes WATCHER's limit less $SECONDS).
MODE: rescore   -> k.rescore(manifest, ["rigX"], TIME_LEFT)
      firstpass -> the same command through _run_local outside the re-score (f7546c4's subprocess.run)
      +beat     -> a thread prints a line every 0.2 s (the coordinator's progress lines, so WATCHER's readline wakes)
      +preexist -> a file is put at the re-scored job's localhost result path first (set_aside_before_rescore)
      +error    -> [s444a] after an overrun, the shell's one ERROR line (utils/step3_results.py overran)
CMD is formatted with {out} (the job's result path) and {tmp} (FOLDER).
"""
import json, sys, threading, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))
from _pytest.monkeypatch import MonkeyPatch      # noqa: E402
import test_b137_dead_rig as B                   # noqa: E402
import os                                        # noqa: E402
if os.environ.get("B137_R2_MUTANT"):             # [s444a] tests/test_b137_fix_r2.py test_mutant_r2
    _m = json.loads(os.environ["B137_R2_MUTANT"])
    _src = (REPO / "scripts_coordinator.py").read_text()
    assert _src.count(_m["old"]) == 1, _m["old"]
    _mod = type(sys)("scripts_coordinator_r2_mutant")
    _mod.__file__ = str(REPO / "scripts_coordinator.py")
    sys.modules[_mod.__name__] = _mod
    exec(compile(_src.replace(_m["old"], _m["new"]), _mod.__file__, "exec"), _mod.__dict__)
    B.SC = _mod
SC = B.SC
tmp, mode, left_arg, grace, cmd = Path(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
margin = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
tmp.mkdir(parents=True, exist_ok=True)
mp = MonkeyPatch()
c, new, mpath, calls = B.coord_case(tmp, mp, n_jobs=2)          # chunk_0000 -> rigX, chunk_0001 -> localhost
(tmp / "mpath").write_text(str(mpath))


def slow(self, node, job, gpu_id):
    out = Path(job.expected_output) if job.expected_output.startswith("/") else tmp / job.expected_output
    (tmp / "outpath").write_text(str(out))
    t0 = time.time()
    r = self._run_local(cmd.format(out=out, tmp=tmp), timeout=60, cwd=str(tmp))
    ok = r.returncode == 0 and out.is_file()
    if self._rescore_stop is not None and self._rescore_stop.is_set():
        ok = False
    return SC.JobResult(job.job_id, ok, node.hostname, gpu_id, time.time() - t0,
                        output_file=job.expected_output if ok else None, error=None if ok else "stopped",
                        failure_mode=None if ok else SC.FailureMode.TIMEOUT)


mp.setattr(SC.ScriptsCoordinator, "_execute_job", slow)
mp.setattr(SC, "RESCORE_KILL_GRACE_S", grace)
if "@" in left_arg:
    w, epoch = left_arg.split("@")
    left = float(w) - (time.time() - float(epoch))
else:
    left = float(left_arg)
k = new()
if "beat" in mode:
    def beat():
        while True:
            print(f"beat {time.time():.3f}", flush=True)
            time.sleep(0.2)
    threading.Thread(target=beat, daemon=True).start()
if "preexist" in mode:                            # the re-scored job's localhost result path (this run's folder)
    p = Path(mpath).parent / "chunk_0000.json"
    p.write_text('[{"seed": 7, "old": true}]')
    (tmp / "preexist").write_text(str(p))
print(f"DRIVER_START {time.time():.3f}", flush=True)
if mode.startswith("firstpass"):
    out = tmp / "firstpass_out.json"
    (tmp / "outpath").write_text(str(out))
    r = k._run_local(cmd.format(out=out, tmp=tmp), timeout=60, cwd=str(tmp))
    print("RESULT", r.returncode, flush=True)
else:
    res = k.rescore(str(mpath), ["rigX"], left, margin_s=margin)
    print("RESULT", json.dumps(res), flush=True)
    if "error" in mode and res.get("overran"):
        import subprocess
        subprocess.run([sys.executable, str(REPO / "utils" / "step3_results.py"), "overran", "--manifest", str(mpath),
                        "--rigs", "rigX", "--limit-s", left_arg.split("@")[0]])
