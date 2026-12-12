"""[s231a attack 3] Fail or kill Step 5's compare runner at its n-th file operation, for every n.

Every case runs the REAL _s88_run_compare_models in a forked process with stub children. The file operations of the
runner (not of the children) are counted: stat, open, read, write (empty and half-written), unlink, replace, mkdir,
rmdir, utime, chmod. At operation n one fault is applied:
  err      OSError(ENOSPC) once, before the operation (for a write: after half the bytes)
  full     as err, and every later write and open-for-write fails too (a disk that stays full)
  kbd      KeyboardInterrupt once
  kill     os._exit(137) there (no handler runs, as SIGKILL)
After each case the files on disk are judged (judge()). CPU only, no real fit, no hit-rate measurement.

usage: python fault_harness_s253a.py <code file> <work dir> <out.json> [scenario substring]
[s237a] judge() also says whose pair is canonical after a stop (Q4-*) and when a run ends without its sidecar (Q6-LOST).
[s253a] copy of the s237a harness with two changes: HARNESS_SHARD=k/n runs every n-th scenario (a shard is this process and
at most one forked child, which it waits for; merge_faults_s253a.py adds the shards up), and a summary written before any
child has run is no fault when it names the error that stopped the run.
"""
import builtins
import collections
import errno
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CODE, WORK, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
ONLY = sys.argv[4] if len(sys.argv) > 4 else ""
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
spec = importlib.util.spec_from_file_location("s231_mpo", str(CODE))
MPO = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MPO)
MPO._s88_now_utc = lambda: "20260101_000000"
SRC_LINES = CODE.read_text().splitlines()

RIN = Path("models/reinforcement")
SC = "best_model.meta.json"
FAMS = ["neural_net", "lightgbm", "xgboost", "catboost"]
OWN = {"neural_net": "best_model.pth", "lightgbm": "best_model.txt", "xgboost": "best_model.json",
       "catboost": "best_model.cbm"}
MODELS = ["best_model.cbm", "best_model.pt", "best_model.pth", "best_model.txt", "best_model.json"]
SUMMARY = "diagnostics_outputs/compare_models_summary_S88_20260101_000000.json"
R = {"open": builtins.open, "stat": os.stat, "lstat": os.lstat, "unlink": os.unlink, "remove": os.remove,
     "replace": os.replace, "mkdir": os.mkdir, "rmdir": os.rmdir, "utime": os.utime, "chmod": os.chmod}


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Hook:
    on = False
    n = 0
    target = None
    mode = None
    log = None
    fired = None
    disk_full = False


H = Hook()


def where():
    """(line in the runner, helper function it is inside, or '')"""
    f, helper = sys._getframe(2), ""
    while f is not None:
        if f.f_code.co_filename == str(CODE):
            if f.f_code.co_name == "_s88_run_compare_models":
                return f.f_lineno, helper
            helper = f.f_code.co_name
        f = f.f_back
    return 0, helper


def point(kind, path, partial=None):
    """One counted operation; applies the fault when it is the target."""
    i = H.n
    H.n += 1
    if H.log is not None:
        H.log.append((i, kind, str(path), *where()))
    if H.disk_full and kind in ("openw", "half"):
        if partial:
            partial()
        raise OSError(errno.ENOSPC, "No space left on device (still)")
    if i == H.target:
        H.fired = kind
        if partial:
            partial()
        if H.mode == "kill":
            os._exit(137)
        if H.mode == "kbd":
            raise KeyboardInterrupt()
        if H.mode == "full":
            H.disk_full = True
        raise OSError(errno.ENOSPC, "No space left on device (injected)")


class WFile:
    """A file opened for writing: the bytes reach the disk at close, with a point before them and one half way."""

    def __init__(self, f, path):
        self.f, self.path, self.buf, self.done = f, path, [], False

    def write(self, b):
        self.buf.append(b)
        return len(b)

    def flush(self):
        pass

    def __getattr__(self, k):
        return getattr(self.f, k)

    def __enter__(self):
        return self

    def __exit__(self, t, v, tb):
        self.close()
        return False

    def close(self):
        if self.done:
            return
        self.done = True
        data = self.buf[0][:0].join(self.buf) if self.buf else None
        try:
            if data is not None:
                def half():
                    self.f.write(data[:len(data) // 2])
                    self.f.flush()
                point("empty", self.path)
                point("half", self.path, half)
                self.f.write(data)
        finally:
            self.f.close()


def h_open(path, mode="r", *a, **k):
    if not H.on or not isinstance(path, (str, os.PathLike)):
        return R["open"](path, mode, *a, **k)
    if any(c in mode for c in "wax+"):
        point("openw", path)
        return WFile(R["open"](path, mode, *a, **k), path)
    point("openr", path)
    return R["open"](path, mode, *a, **k)


def wrap(name, kind):
    def f(*a, **k):
        if H.on:
            point(kind, a[0] if name != "replace" else f"{a[0]} -> {a[1]}")
        return R[name](*a, **k)
    return f


def install():
    builtins.open = h_open
    for name, kind in [("stat", "stat"), ("lstat", "stat"), ("unlink", "unlink"), ("remove", "unlink"),
                       ("replace", "replace"), ("mkdir", "mkdir"), ("rmdir", "rmdir"), ("utime", "utime"),
                       ("chmod", "chmod")]:
        setattr(os, name, wrap(name, kind))
    shutil._USE_CP_SENDFILE = False  # so that the copy goes through write()


def sidecar(fam, body, r2):
    return json.dumps({"model_type": fam, "checkpoint_path": f"models/reinforcement/{OWN[fam]}",
                       "training_metrics": {"r2": r2},
                       "step5_identity": {"checkpoint_sha256": sha(body)}}).encode()


R2 = {"neural_net": 0.2, "lightgbm": 0.4, "xgboost": 0.3, "catboost": 0.1}


def child(fam, rc, kind, r2, side):
    body = f"new-fit-of:{fam}:".encode() * 8
    if kind in ("pair", "model_only", "partial_sidecar", "partial_model"):
        (RIN / OWN[fam]).write_bytes(body[:20] if kind == "partial_model" else body)
    if kind == "deletes":
        for fn in MODELS:
            if (RIN / fn).exists():
                R["unlink"](RIN / fn)
    sc = sidecar(fam, body, r2)
    if kind == "pair":
        side.write_bytes(sc)
    if kind == "partial_sidecar":
        side.write_bytes(sc[:len(sc) // 2])


def run(scn, target=None, mode=None, log=False):
    """In the forked process: set up, run, leave the outcome in outcome.json."""
    d = Path(os.getcwd())
    RIN.mkdir(parents=True)
    if scn["baseline"]:
        body = b"baseline-fit:" * 9
        (RIN / OWN[scn["baseline"]]).write_bytes(body)
        (RIN / SC).write_bytes(sidecar(scn["baseline"], body, 0.9))
    exits = []

    def fake_run(cmd, **kw):
        H.on = False
        m = cmd[cmd.index("--model-type") + 1]
        rc, kind = scn["children"].get(m, (0, "pair"))
        child(m, rc, kind, scn.get("r2", R2)[m],
              Path((kw.get("env") or {}).get("S88_COMPARE_CHILD_SIDECAR") or RIN / SC))
        exits.append([m, rc])
        with R["open"](d / "exits.json", "w") as f:
            json.dump(exits, f)
        H.on = True
        return subprocess.CompletedProcess(cmd, rc)
    MPO.subprocess = subprocess
    subprocess.run = fake_run
    H.target, H.mode, H.log = target, mode, ([] if log else None)
    install()
    out = {}
    H.on = True
    try:
        out["rc"] = MPO._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1,
                                                 "step2_apply": scn["switch"], "step2_config": "c"})
    except BaseException as e:
        out["raised"] = f"{type(e).__name__}: {e}"[:120]
    H.on = False
    out["fired"] = H.fired
    if log:
        out["log"] = H.log
    with R["open"](d / "outcome.json", "w") as f:
        json.dump(out, f)


def canon():
    return {p.name: p.read_bytes() for p in RIN.glob("best_model*")}


def forked(scn, **kw):
    d = WORK / "case"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    pid = os.fork()
    if pid == 0:
        os.chdir(d)
        dn = os.open("/dev/null", os.O_WRONLY)
        os.dup2(dn, 1)
        if not os.environ.get("S231_ERR"):
            os.dup2(dn, 2)
        sys.stdout = open(1, "w", closefd=False)
        try:
            run(scn, **kw)
        except BaseException as e:
            R["open"]("harness_error", "w").write(repr(e))
            os._exit(99)
        os._exit(0)
    st = os.waitpid(pid, 0)[1]
    os.chdir(d)
    assert not Path("harness_error").exists(), Path("harness_error").read_text()
    out = json.loads(Path("outcome.json").read_text()) if Path("outcome.json").exists() else {"killed": os.WEXITSTATUS(st)}
    out["exits"] = json.loads(Path("exits.json").read_text()) if Path("exits.json").exists() else []
    out["canon"] = canon()
    out["tmp_left"] = Path(SUMMARY + ".tmp").exists()
    try:
        out["summary"] = json.loads(Path(SUMMARY).read_text())
    except FileNotFoundError:
        out["summary"] = None
    except ValueError:
        out["summary"] = "UNREADABLE"
    return out


def judge(scn, o, ref, op):
    """Return the list of problems found on disk after one fault."""
    bad = []
    files = o["canon"]
    ended = "rc" in o  # the runner returned normally in spite of the fault
    if SC in files:
        try:
            s = json.loads(files[SC])
        except ValueError:
            s = None
        if s is not None:
            fn = os.path.basename(s["checkpoint_path"])
            if fn not in files:
                bad.append("PAIR: valid sidecar, its model file is missing")
            elif sha(files[fn]) != s["step5_identity"]["checkpoint_sha256"]:
                bad.append("PAIR: valid sidecar beside a wrong or partial model")
            elif dict(o["exits"]).get(s["model_type"]) not in (None, 0):
                if files[SC] == sidecar(s["model_type"], f"new-fit-of:{s['model_type']}:".encode() * 8,
                                        scn.get("r2", R2)[s["model_type"]]):
                    bad.append("INFO: the failed child's own matching pair is still in place")
    if not ended and SC in files:
        try:
            sx = json.loads(files[SC])
        except ValueError:
            sx = None
            bad.append("Q4-TRUNCATED: stopped run, canonical sidecar is cut off")
        if sx and files[SC] != ref["canon"].get(SC):
            fn = os.path.basename(sx["checkpoint_path"])
            if fn in files and sha(files[fn]) == sx["step5_identity"]["checkpoint_sha256"]:
                fam = sx["model_type"]
                new = files[SC] == sidecar(fam, f"new-fit-of:{fam}:".encode() * 8, scn.get("r2", R2)[fam])
                if new:
                    failed = dict(o["exits"]).get(fam) not in (None, 0)
                    bad.append("Q4-STRANDED: matching pair of a " + ("failed" if failed else "successful, not chosen")
                               + " child is canonical after a stop")
    if ended and SC not in files and SC in ref["canon"]:
        bad.append("Q6-LOST: run ended normally without the canonical sidecar the clean run leaves")
    s = o["summary"]
    if s == "UNREADABLE":
        bad.append("RECORD: summary unreadable")
    elif o["exits"]:
        have = {m: r.get("returncode") for m, r in (s or {}).get("models", {}).items()}
        miss = [m for m, rc in o["exits"] if have.get(m, "x") != rc]
        if miss:
            last_only = miss == [o["exits"][-1][0]]
            in_write = op[4] == "_b94_write_summary"
            bad.append(("INFO: outcome of the child that just exited not on disk (fault inside its own first write)"
                        if last_only and in_write else "RECORD: child outcome missing: " + ",".join(miss)))
        for m, rc in o["exits"]:
            if rc and have.get(m) == rc and not (s["models"][m].get("failure_cause") or "").startswith(f"rc {rc}"):
                bad.append("RECORD: failed child without failure_cause")
        if s and not ended:
            if "incomplete" not in s:
                bad.append("MARK: stopped run whose summary is not marked incomplete")
            if "raised" in o and "restore_error" not in s:
                bad.append("INFO: error not named in the summary (restore_error absent)")
            if "restored_baseline_sha256" in s:
                for fn, h in s["restored_baseline_sha256"].items():
                    if h != (sha(files[fn]) if fn in files else None):
                        bad.append("RECORD: restored_baseline_sha256 does not match the disk")
    elif s is not None and not ("incomplete" in s and "restore_error" in s and not s["models"]):
        bad.append("RECORD: summary before any child")  # [s253a] one that names the error that stopped the run is wanted
    if ended:
        if files != ref["canon"]:
            bad.append("SILENT: run ended normally with other canonical files than without the fault")
        if o["rc"] != ref["rc"]:
            bad.append("SILENT: other exit code")
        if isinstance(s, dict) and s != ref["summary"]:
            bad.append("SILENT: run ended normally with another summary than without the fault")
        if not isinstance(s, dict) or "incomplete" in s or "restore_error" in s:
            bad.append("MARK: finished run whose last summary is not a finished one")
    return bad


def scenarios():
    out = []
    for switch in ("off", "on"):
        for kind in ("pair", "model_only", "partial_sidecar", "partial_model", "deletes"):
            for pos in ("neural_net", "xgboost", "catboost"):
                out.append({"name": f"{switch}/{kind}/{pos}", "switch": switch, "baseline": "neural_net",
                            "children": {pos: (1, kind)}})
        out.append({"name": f"{switch}/all_fail", "switch": switch, "baseline": "lightgbm",
                    "children": {m: (1, "pair") for m in FAMS}})
        out.append({"name": f"{switch}/all_fail_no_baseline", "switch": switch, "baseline": None,
                    "children": {m: (-9, "pair") for m in FAMS}})
        out.append({"name": f"{switch}/two_fail", "switch": switch, "baseline": "catboost",
                    "children": {"lightgbm": (1, "pair"), "xgboost": (1, "pair")}})
        for w in FAMS:
            r2 = {m: (0.9 if m == w else 0.1) for m in FAMS}
            out.append({"name": f"{switch}/all_ok/winner_{w}", "switch": switch, "baseline": "neural_net",
                        "children": {}, "r2": r2})
    return out


def main():
    table, examples, ncase = collections.Counter(), {}, 0
    refs = {}
    k, n = (int(x) for x in os.environ.get("HARNESS_SHARD", "0/1").split("/"))  # [s253a] scenarios k, k+n, k+2n, ...
    for i, scn in enumerate(scenarios()):
        if ONLY not in scn["name"] or i % n != k:
            continue
        ref = forked(scn, log=True)
        ops = ref.pop("log")
        assert "rc" in ref, ref
        again = forked(scn)
        assert again["canon"] == ref["canon"] and again["summary"] == ref["summary"]
        refs[scn["name"]] = {"ops": len(ops), "rc": ref["rc"]}
        for op in ops:
            for mode in ("err", "full", "kbd", "kill"):
                if mode == "full" and op[1] not in ("openw", "half"):
                    continue
                o = forked(scn, target=op[0], mode=mode)
                assert "killed" in o or o["fired"] == op[1], (op, o)
                ncase += 1
                for b in judge(scn, o, ref, op):
                    cls = "stat " + mode if op[1] == "stat" and mode == "err" else mode
                    key = (b, cls, op[1], op[3], op[4])
                    table[key] += 1
                    examples.setdefault(key, {"scenario": scn["name"], "op": op,
                                              "outcome": {k: o[k] for k in ("rc", "raised", "killed") if k in o}})
        print(scn["name"], len(ops), "operations; cases so far", ncase, flush=True)
    rows = [{"problem": k[0], "mode": k[1], "op": k[2], "line": k[3], "helper": k[4],
             "code": SRC_LINES[k[3] - 1].strip()[:110], "n": n, "example": examples[k]}
            for k, n in sorted(table.items(), key=lambda x: (x[0][0], x[0][3]))]
    OUT.write_text(json.dumps({"code_sha256": sha(CODE.read_bytes()), "cases": ncase, "scenarios": refs,
                               "rows": rows}, indent=1))
    per = collections.Counter()
    for r in rows:
        per[(r["problem"], "stat err" if r["mode"] == "stat err" else "other")] += r["n"]
    print(f"TOTAL {ncase} cases")
    for k, n in sorted(per.items()):
        print(f"{n:6d}  {k[0]}  [{k[1]}]")


main()
