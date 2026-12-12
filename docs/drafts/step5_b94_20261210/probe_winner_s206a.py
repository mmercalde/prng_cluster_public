"""Probe: switch off, lightgbm wins, the write of the winner's own model file stops half way. argv: code file, work dir."""
import errno, hashlib, importlib.util, json, os, shutil, subprocess, sys
from pathlib import Path
code, d = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
sys.path.insert(0, str(code.parent))
spec = importlib.util.spec_from_file_location("mpo", code); mpo = importlib.util.module_from_spec(spec); spec.loader.exec_module(mpo)
d.mkdir(parents=True); os.chdir(d)
R = Path("models/reinforcement"); R.mkdir(parents=True)
OWN = {"neural_net": "best_model.pth", "lightgbm": "best_model.txt", "xgboost": "best_model.json", "catboost": "best_model.cbm"}


def run(cmd, **k):
    m = cmd[cmd.index("--model-type") + 1]; b = f"new:{m}".encode()
    (R / OWN[m]).write_bytes(b)
    (R / "best_model.meta.json").write_text(json.dumps({"model_type": m, "training_metrics": {"r2": 0.9 if m == "lightgbm" else 0.1},
                                                        "sha": hashlib.sha256(b).hexdigest()}))
    return subprocess.CompletedProcess(cmd, 0)


real = shutil.copy2


def copy2(s, t, **k):
    if Path(s).parent.name == "lightgbm" and Path(s).name == "best_model.txt":
        Path(t).write_bytes(b"new:"); raise OSError(errno.ENOSPC, "No space left on device")
    return real(s, t, **k)


subprocess.run, shutil.copy2 = run, copy2
try:
    mpo._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1})
except OSError as e:
    print("raised", e)
sc = R / "best_model.meta.json"
side = json.loads(sc.read_text()) if sc.exists() else None
print("canonical sidecar:", side and side["model_type"], "| matches best_model.txt:",
      side and side["sha"] == hashlib.sha256((R / "best_model.txt").read_bytes()).hexdigest())
