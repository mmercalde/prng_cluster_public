"""[s237a] One REAL fault-free compare run (4 families, CPU, 2 trials, synthetic rows). usage: real_compare_probe.py <code> <new dir>"""
import hashlib, json, os, subprocess, sys
from pathlib import Path
REPO = Path('/home/michael/.local/state/api-agents/worktrees/20261211-091513-s272a'); sys.path[:0] = [str(REPO), str(REPO / "tests")]; sys.dont_write_bytecode = True
import test_ch14_diag_land_defaults as L
code, d = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); d.mkdir(parents=True)
s5, lot = L.make_fixture(d); t = d / "tree"; src = {f: (REPO / f).read_bytes() for f in L.CODE_FILES}
src["meta_prediction_optimizer_anti_overfit.py"] = code.read_bytes(); L.build_tree(t, src)
(t / "holdout_history.json").write_text(json.dumps(list(range(60))))
env = dict(os.environ, CUDA_VISIBLE_DEVICES="", S88_FORCE_LGBM_CPU="1", PYTHONPATH=str(t))
p = subprocess.run([sys.executable, "-B", "meta_prediction_optimizer_anti_overfit.py", "--survivors", str(s5), "--lottery-data", str(lot),
    "--compare-models", "--trials", "2", "--binding-run-id", "s5-20260101T000000Z-aaaaaaaa", "--binding-run-started-at", "2026-01-01T00:00:00+00:00", "--enable-diagnostics","--diagnostics-level","full"], cwd=t, env=env, capture_output=True, text=True)
(d / "out.log").write_text(p.stdout + p.stderr); R = t / "models/reinforcement"
s = json.loads(next((t / "diagnostics_outputs").glob("compare_models_summary_S88*")).read_text()); sc = json.loads((R / "best_model.meta.json").read_text())
h = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
print(code.stem, "rc", p.returncode, "winner", s["winner_best_effort"], "exits", {m: r["returncode"] for m, r in s["models"].items()}, "archived", {m: sorted(k for k, v in r["archived_artifacts"].items() if v) for m, r in s["models"].items()})
print("  canonical sidecar", sc["model_type"], sc["checkpoint_path"], "| equals the recorded sha256:", h(R / "best_model.meta.json") == s["models"][sc["model_type"]]["sidecar_sha256"],
      "| checkpoint matches step5_identity:", (sc.get("step5_identity") or {}).get("checkpoint_sha256") == h(t / sc["checkpoint_path"]), "| incomplete:", s.get("incomplete"), "| .tmp left:", [x.name for x in R.glob("*.tmp")])
