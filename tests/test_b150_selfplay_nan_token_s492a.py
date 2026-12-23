"""B150 amendment (s492a), owner ruling 2026-12-20 3:48 PM item 2, j6 condition: "A test must show that selfplay
output is unchanged for an input with a NaN token."

Selfplay reads its survivors file with json (selfplay_orchestrator._load_survivors_raw), not with the Step 5 loader,
and builds X/y in memory (_survivors_to_xy, both input profiles). Its NN arm runs train_single_trial.train_neural_net,
which this package changes (the new keyword nan_fill; selfplay never passes it). This test runs the same probe on two
code trees, BASE_SHA (git archive) and this checkout, on one synthetic file that holds NaN, Infinity and -Infinity
tokens, and compares the probe's output files byte for byte:

- the raw read: row count and the survivors sha256 record;
- X, y and the feature names from _survivors_to_xy for input_profile 'selfplay' and 'step5' (the bytes of X and y);
- the absent feature and the absent target keep selfplay's zero-fill (rows 3 and 4 of the file);
- InnerEpisodeTrainer.train for lightgbm, xgboost, catboost and neural_net on each profile's X/y (CPU). Under 'step5'
  the NaN token sits in an excluded column ('score'), so X is finite and the NN trains through train_neural_net; under
  'selfplay' every column is kept, so X holds NaN and the NN arm refuses as at BASE. Training times, process ids, peak RSS
  and the two code paths are taken out of the record (VOLATILE); every other field, NaN included, is compared.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BASE_SHA = "9b735e28323423e3f2fdfb70f989cf35dbb253f2"

ROWS_TEXT = """[
{"seed": 1, "score": 0.4, "features": {"a": 1.5, "b": 0.5, "c": 3.0, "score": NaN, "holdout_quality": 0.25}},
{"seed": 2, "score": 0.1, "features": {"a": 0.7, "b": 2.0, "c": -1.0, "score": Infinity, "holdout_quality": 0.5}},
{"seed": 3, "score": 0.2, "features": {"a": 0.5, "b": -0.5, "c": 2.0, "score": -Infinity}},
{"seed": 4, "score": 0.3, "features": {"a": 2.5, "b": 1.0, "score": NaN, "holdout_quality": 0.75}}
"""

PROBE = r'''
import hashlib, json, math, os, re, sys
root, src, out, work = sys.argv[1:5]
sys.path.insert(0, root)
os.makedirs(work, exist_ok=True)
os.chdir(work)                              # library side files (catboost_info/) stay in scratch
import numpy as np
import selfplay_orchestrator as so
import inner_episode_trainer as iet

VOLATILE = {'training_time_ms', 'parent_pid', 'worker_pid', 'worker_peak_rss_kb', 'worker_wall_s'}

def clean(v):
    if isinstance(v, float):
        return repr(v)                      # NaN and Infinity compare as text
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items() if k not in VOLATILE}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, str):
        v = v.replace(work, '<WORK>').replace(root, '<ROOT>')
        v = re.sub(r'0x[0-9a-f]+', '0x?', v)                  # library traceback addresses
        return re.sub(r'\[\d\d:\d\d:\d\d\]', '[t]', v)            # xgboost's clock stamp
    return v

rec = {}
for profile in ('selfplay', 'step5'):
    cfg = so.SelfplayConfig(survivors_input=src, input_profile=profile)
    o = so.SelfplayOrchestrator(cfg, run_id='b150nan', dry_run=True)
    rows = o._load_survivors_raw(src)
    X, y, names = o._survivors_to_xy(rows)
    r = {'n_rows': len(rows), 'read_sha256': o._survivors_read[1], 'names': list(names),
         'X_dtype': str(X.dtype), 'X_shape': list(X.shape), 'X_bytes': hashlib.sha256(X.tobytes()).hexdigest(),
         'y_dtype': str(y.dtype), 'y_bytes': hashlib.sha256(y.tobytes()).hexdigest(),
         'X_nan': int(np.isnan(X).sum()), 'X_inf': int(np.isinf(X).sum()), 'train': {}}
    Xb = np.tile(X, (8, 1)) + np.arange(32, dtype=np.float32)[:, None] * np.float32(0.01)
    yb = np.tile(y, 8) + np.arange(32, dtype=np.float32) * np.float32(0.001)
    for m in ('lightgbm', 'xgboost', 'catboost', 'neural_net'):
        tc = iet.TrainerConfig(model_types=[m], n_estimators=5, k_folds=2, n_jobs=1,
                               model_devices={'neural_net': 'cpu', 'xgboost': 'cpu', 'catboost': 'cpu'},
                               nn_options={'params': {'epochs': 3, 'hidden_layers': [4]}, 'batch_mode': 'auto'},
                               subprocess_work_dir=os.path.join(work, profile + '_' + m), run_storage_id='r',
                               code_root=root)
        res = iet.InnerEpisodeTrainer(tc).train(Xb, yb, list(names), model_type=m)
        r['train'][m] = clean(res.to_dict())
    rec[profile] = r
with open(out, 'w') as f:
    json.dump(rec, f, indent=1, sort_keys=True)
'''


def _tree(tmp_path):
    base = tmp_path / "base_tree"
    base.mkdir()
    arch = subprocess.run(["git", "-C", str(REPO), "archive", BASE_SHA], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(base)], input=arch, check=True)
    return base


def _run(root, tmp_path, tag, src):
    probe = tmp_path / "probe.py"
    probe.write_text(PROBE)
    out = tmp_path / f"out_{tag}.json"
    work = "/".join([str(tmp_path), "work"])      # one path for both trees; emptied between them
    if Path(work).exists():
        subprocess.run(["rm", "-rf", work], check=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    before = sorted(x.name for x in Path(root).iterdir())
    p = subprocess.run([sys.executable, str(probe), str(root), str(src), str(out), work], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=1800)
    assert p.returncode == 0, f"{tag}: rc {p.returncode}\n{(p.stdout + p.stderr)[-3000:]}"
    assert sorted(x.name for x in Path(root).iterdir()) == before, f"{tag}: the probe wrote into the code root"
    return out


def test_selfplay_output_unchanged_for_a_nan_token_input(tmp_path):
    src = tmp_path / "survivors_nan.json"
    src.write_text(ROWS_TEXT + "]\n")
    assert "NaN" in src.read_text() and "Infinity" in src.read_text()
    base_out = _run(_tree(tmp_path), tmp_path, "base", src)
    new_out = _run(REPO, tmp_path, "new", src)
    rec = json.loads(new_out.read_text())
    # non-vacuity: the tokens reach selfplay's X as NaN/Infinity (no fill) under 'selfplay'; 'step5' drops them with
    # 'score', so its NN trains through the changed train_neural_net
    assert rec["selfplay"]["X_nan"] >= 2 and rec["selfplay"]["X_inf"] >= 2, rec["selfplay"]
    assert rec["step5"]["X_nan"] == 0 and rec["step5"]["X_inf"] == 0 and "score" not in rec["step5"]["names"]
    assert rec["step5"]["train"]["neural_net"]["success"] is True, rec["step5"]["train"]["neural_net"]
    for m in ("lightgbm", "xgboost", "catboost"):
        assert rec["step5"]["train"][m]["success"] is True, (m, rec["step5"]["train"][m])
    assert rec["selfplay"]["train"]["lightgbm"]["success"] is True   # trains on NaN/Infinity; xgboost refuses Infinity
    assert rec["selfplay"]["train"]["neural_net"]["success"] is False
    assert "Non-finite" in rec["selfplay"]["train"]["neural_net"]["error"], rec["selfplay"]["train"]["neural_net"]
    assert base_out.read_bytes() == new_out.read_bytes(), "selfplay output differs from BASE for a NaN-token input"
