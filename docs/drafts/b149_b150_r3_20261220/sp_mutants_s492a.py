"""s492a: mutants for tests/test_b150_selfplay_nan_token_s492a.py. Farm: real copies of the code files below and the
test file, everything else symlinked to the worktree. One text change per mutant."""
import os, subprocess, sys, shutil
from pathlib import Path
W = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
COPY = ["selfplay_orchestrator.py", "train_single_trial.py", "selfplay_fold_worker.py", "inner_episode_trainer.py"]
TEST = "test_b150_selfplay_nan_token_s492a.py"
MUT = [
 ("P0", None, None, None, "control: unchanged farm (must PASS)"),
 ("P1a", "train_single_trial.py", "    nan_fill_record = None\n    nan_fill_zero_columns = None\n",
  "    nan_fill = nan_fill or 'train_mean'\n    nan_fill_record = None\n    nan_fill_zero_columns = None\n",
  "package code: omitted nan_fill read as train_mean AFTER the check (equivalent on selfplay's value_constant path)"),
 ("P1", "train_single_trial.py", "near_constant_rel_spread: float = None, nan_fill: str = None) -> dict:",
  "near_constant_rel_spread: float = None, nan_fill: str = 'train_mean') -> dict:",
  "package code: train_neural_net's nan_fill default becomes train_mean"),
 ("P2", "train_single_trial.py", "    if nan_fill_record is not None:  # [B150 r2] per-column",
  "    _nn_result['nan_fill'] = nan_fill\n    if nan_fill_record is not None:  # [B150 r2] per-column",
  "package code: the result always carries nan_fill (the fold record carries the result keys)"),
 ("P3", "selfplay_orchestrator.py", "        data = json.loads(_text_mode_str(raw))\n",
  "        data = json.loads(_text_mode_str(raw), parse_constant=lambda c: 0.0)\n",
  "selfplay reads NaN/Infinity tokens as 0.0"),
 ("P4", "selfplay_orchestrator.py", "        X_list.append([feats.get(fn, 0.0) for fn in feature_names])\n",
  "        X_list.append([feats.get(fn, 1.0) for fn in feature_names])\n", "selfplay step5 profile: absent feature 1.0"),
]
res = []
ONLY = set(sys.argv[3:])
for name, rel, old, new, what in MUT:
    if ONLY and name not in ONLY: continue
    d = OUT / name
    if d.exists(): shutil.rmtree(d)
    root = d / "farm"; root.mkdir(parents=True)
    for e in W.iterdir():
        if e.name in COPY + ["tests"]: continue
        (root / e.name).symlink_to(e)
    for f in COPY: shutil.copy2(W / f, root / f)
    (root / "tests").mkdir()
    for e in (W / "tests").iterdir():
        if e.name == TEST: shutil.copy2(e, root / "tests" / e.name)
        else: (root / "tests" / e.name).symlink_to(e)
    if rel:
        s = (root / rel).read_text(); assert s.count(old) == 1, (name, s.count(old)); (root / rel).write_text(s.replace(old, new))
    log = d / "pytest.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/" + TEST,
                             "--basetemp", str(d / "bt")], cwd=str(root), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    tail = [l for l in log.read_text().splitlines() if l.startswith("E ")][:1]
    verdict = ("PASS" if rc == 0 else "FAIL") if rel is None else ("KILLED" if rc != 0 else "SURVIVED")
    res.append(f"{name} {verdict} rc={rc} | {what} | {(tail[0] if tail else '')[:160]}")
    print(res[-1], flush=True)
    shutil.rmtree(d / "bt", ignore_errors=True)
(OUT / "result.log").write_text("\n".join(res) + "\n")
