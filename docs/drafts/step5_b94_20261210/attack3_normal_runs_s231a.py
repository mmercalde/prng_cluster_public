"""[s231a attack 3] Runs without any injected fault: is every file the same on two versions of Step 5?

usage: python attack3_normal_runs_s231a.py <work dir> <round 1 code> <package code> <main code>
Children are stubs that write a fixed pair; the runner is the real _s88_run_compare_models. Every file under the case
folder is compared byte for byte (and the exit code, the child command lines and stdout). CPU only, no hit-rate measurement.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

WORK = Path(sys.argv[1])
CODES = {"round1": Path(sys.argv[2]).resolve(), "package": Path(sys.argv[3]).resolve(), "main": Path(sys.argv[4]).resolve()}
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
FAMS = ["neural_net", "lightgbm", "xgboost", "catboost"]
OWN = {"neural_net": "best_model.pth", "lightgbm": "best_model.txt", "xgboost": "best_model.json",
       "catboost": "best_model.cbm"}
RIN = Path("models/reinforcement")
SC = RIN / "best_model.meta.json"
W = lambda w: {m: (0.9 if m == w else 0.1) for m in FAMS}


def pair(m, r2, body=None, nosc=False):
    body = body or f"fit:{m}".encode()
    (RIN / OWN[m]).write_bytes(body)
    if not nosc:
        SC.write_text(json.dumps({"model_type": m, "checkpoint_path": f"models/reinforcement/{OWN[m]}",
                                  "training_metrics": {"r2": r2},
                                  "step5_identity": {"checkpoint_sha256": hashlib.sha256(body).hexdigest()}}))


def base(m="neural_net"):
    pair(m, 0.5, b"baseline")


# name -> (setup before the run, {family: r2}, {family: child act}, args, {family: rc})
def link_model():
    base()
    Path("elsewhere.pth").write_bytes(b"baseline")
    (RIN / "best_model.pth").unlink()
    (RIN / "best_model.pth").symlink_to(Path("elsewhere.pth").resolve())


def link_sidecar():
    base()
    shutil.move(SC, "elsewhere.json")
    SC.symlink_to(Path("elsewhere.json").resolve())


def child_links_sidecar(m, r2):
    pair(m, r2)
    shutil.move(SC, f"child_{m}.json")
    SC.symlink_to(Path(f"child_{m}.json").resolve())


def child_readonly_sidecar(m, r2):
    pair(m, r2)
    SC.chmod(0o444)


def child_two_models(m, r2):
    pair(m, r2)
    (RIN / "best_model.pt").write_bytes(b"second file of " + m.encode())


ok = {}
NOFAIL = {
    "01 nn wins (first child)": (base, W("neural_net"), {}, {}, ok),
    "02 lightgbm wins, no baseline": (lambda: None, W("lightgbm"), {}, {}, ok),
    "03 xgboost wins, step2_apply on": (base, W("xgboost"), {}, {"step2_apply": "on", "step2_config": "c"}, ok),
    "04 catboost wins (last child)": (lambda: base("catboost"), W("catboost"), {}, {}, ok),
    "05 all scores tie, all negative": (base, dict.fromkeys(FAMS, -0.25), {}, {}, ok),
    "06 one NaN score": (base, {**W("xgboost"), "lightgbm": float("nan")}, {}, {}, ok),
    "07 no child writes a sidecar": (base, W("xgboost"), {m: lambda f, r: pair(f, r, nosc=True) for m in FAMS}, {}, ok),
    "08 only the last child lacks a sidecar": (base, W("xgboost"), {"catboost": lambda f, r: pair(f, r, nosc=True)}, {}, ok),
    "09 a model file is a symlink": (link_model, W("lightgbm"), {}, {}, ok),
    "10 the baseline sidecar is a symlink": (link_sidecar, W("neural_net"), {}, {}, ok),
    "11 level full, winner pointer": (base, W("lightgbm"), {}, {"enable_diagnostics": True, "diagnostics_level": "full",
                                                                "diagnostics_options": {"level": "full", "run_id": "r1"}}, ok),
    "12 a family writes a second model file": (base, W("lightgbm"), {"xgboost": child_two_models}, {}, ok),
    "13 last child's sidecar is a symlink": (base, W("lightgbm"), {"catboost": child_links_sidecar}, {}, ok),
    "14 last child's sidecar is read-only": (base, W("lightgbm"), {"catboost": child_readonly_sidecar}, {}, ok),
    "15 a family in skip state": (base, W("xgboost"), {}, {"_skip": True}, ok),
}
FAILED = {
    "F1 nn fails, lightgbm wins": (base, W("lightgbm"), {}, {}, {"neural_net": 1}),
    "F2 last child fails, nn wins": (base, W("neural_net"), {}, {}, {"catboost": 1}),
    "F3 all fail": (base, W("neural_net"), {}, {}, dict.fromkeys(FAMS, 1)),
    "F4 all fail, no baseline": (lambda: None, W("neural_net"), {}, {}, dict.fromkeys(FAMS, 1)),
    "F5 step2_apply on, last child fails": (base, W("neural_net"), {}, {"step2_apply": "on", "step2_config": "c"}, {"catboost": 1}),
    "F6 winner without sidecar, last child fails": (base, W("neural_net"), {m: lambda f, r: pair(f, r, nosc=True) for m in FAMS[:3]}, {}, {"catboost": 1}),
}


def one(code, case, d):
    setup, r2, acts, args, rcs = case
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    pid = os.fork()
    if pid == 0:
        os.chdir(d)
        spec = importlib.util.spec_from_file_location("m", str(code))
        M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(M)
        M._s88_now_utc = lambda: "20260101_000000"
        RIN.mkdir(parents=True)
        setup()
        args = dict(args)
        if args.pop("_skip", False):
            Path("diagnostics_outputs").mkdir()
            Path("diagnostics_outputs/model_skip_registry.json").write_text(json.dumps({"neural_net": {"consecutive_critical": 9}}))
        cmds = []

        def fake(cmd, **kw):
            m = cmd[cmd.index("--model-type") + 1]
            cmds.append([c for c in cmd if not c.endswith(".py")])
            acts.get(m, pair)(m, r2[m])
            return subprocess.CompletedProcess(cmd, rcs.get(m, 0))
        subprocess.run = fake
        so = io.StringIO()
        try:
            with contextlib.redirect_stdout(so), contextlib.redirect_stderr(so):
                rc = M._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1, **args})
        except BaseException as e:
            rc = f"{type(e).__name__}: {e}"
        Path("RESULT.json").write_text(json.dumps({"rc": rc, "cmds": cmds, "stdout": so.getvalue()}))
        os._exit(0)
    os.waitpid(pid, 0)
    out = {}
    for p in sorted(d.rglob("*")):
        rel = str(p.relative_to(d))
        if p.is_symlink():
            out[rel + " (link)"] = os.readlink(p).replace(str(d), "D").encode()
        if p.is_file():
            out[rel] = p.read_bytes().replace(str(d).encode(), b"D")
        elif p.is_dir():
            out[rel + "/"] = b""
    return out


def show(a, b):
    return [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def main():
    bad = 0
    for title, cases in (("no fault, no failed family", NOFAIL), ("no fault, a failed family", FAILED)):
        print("==", title)
        for name, case in cases.items():
            t = {c: one(p, case, WORK / c) for c, p in CODES.items()}
            d1, dm = show(t["round1"], t["package"]), show(t["main"], t["package"])
            rc = {c: json.loads(t[c]["RESULT.json"])["rc"] for c in t}
            bad += bool(d1) and title.endswith("no failed family")
            print(f"{'SAME' if not d1 else 'DIFF'} against round 1 | {name} | files {len(t['package'])} | rc {rc}"
                  + (f" | differs from round 1: {d1}" if d1 else ""))
            print(f"       against main: {dm or 'same'}")
    print("cases without a failed family that differ from round 1:", bad)


main()
