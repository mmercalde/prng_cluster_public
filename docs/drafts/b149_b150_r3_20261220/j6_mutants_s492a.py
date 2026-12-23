"""s492a: mutants for the amended j6. Each: one text change in a copy of MPO (B136_MPO) or, for selfplay, a farm."""
import os, subprocess, sys, shutil
from pathlib import Path
W = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
MPO = (W / "meta_prediction_optimizer_anti_overfit.py").read_text()
SP = (W / "selfplay_orchestrator.py").read_text()
T = "tests/test_b136_step5_all_families_failed.py::test_j6_selfplay_and_the_loader_keep_their_zero_fill"
# (name, file, old, new, what)  -- old must occur exactly once in the loader body region
MUT = [
 ("J0", "mpo", None, None, "control: unchanged copy (must PASS)"),
 ("J1", "mpo", "    exclude_features = exclude_features or ['score', 'confidence', 'holdout_hits', 'holdout_quality']\n",
               "    exclude_features = exclude_features or ['score', 'holdout_hits', 'holdout_quality']\n",
  "one other body line (the exclusion list) changed"),
 ("J2", "mpo", "        # Fallback to full load\n", "        # Fallback to a full load\n", "a comment line outside the B150 lines"),
 ("J3", "mpo", "                        feature_vector = [features.get(fn, 0.0) for fn in feature_names]\n                        X_list.append(feature_vector)\n                        \n                        # Extract target\n",
               "                        feature_vector = [features.get(fn, 0) for fn in feature_names]\n                        X_list.append(feature_vector)\n                        \n                        # Extract target\n",
  "a line inside the re-indented ijson loop"),
 ("J4", "mpo", "        except (ValueError, ijson.JSONError):\n            # [B150 r2 (ii)]",
               "        except ValueError:\n            # [B150 r2 (ii)]", "a line inside the allowed B150 lines"),
 ("J5", "mpo", "                    y_list.append(features[target_field])\n                elif target_field in item:\n                    y_list.append(item[target_field])\n                else:\n                    y_list.append(0.0)\n",
               "                    y_list.append(features[target_field])\n                elif target_field in item:\n                    y_list.append(item[target_field])\n                else:\n                    y_list.append(1.0)\n",
  "the json-path zero-fill of an absent target (behaviour too)"),
 ("J6", "mpo", "    if data is not None:\n        X_list = []\n", "    if data is not None:\n        # extra\n        X_list = []\n",
  "one line added to the body"),
 ("J7", "sp", "            y_list.append(0.0)\n    return np.array(X_list, dtype=np.float32)",
              "            y_list.append(0.0)  # \n    return np.array(X_list, dtype=np.float32)", "selfplay survivors_to_xy_step5, one line"),
 ("J8", "sp", "        else:\n            y_list.append(0.0)\n    return np.array(X_list",
              "        else:\n            y_list.append(1.0)\n    return np.array(X_list", "selfplay zero-fill -> 1.0 (behaviour)"),
]
env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
res = []
for name, which, old, new, what in MUT:
    d = OUT / name
    if d.exists(): shutil.rmtree(d)
    d.mkdir()
    env = dict(env0)
    root = W
    if which == "mpo":
        src = MPO
        if old is not None:
            assert src.count(old) == 1, (name, src.count(old)); src = src.replace(old, new)
        p = d / "meta_prediction_optimizer_anti_overfit.py"; p.write_text(src); env["B136_MPO"] = str(p)
    else:   # farm: real copies of the test file and selfplay_orchestrator.py, everything else symlinked
        assert SP.count(old) == 1, (name, SP.count(old))
        root = d / "farm"; root.mkdir()
        for e in W.iterdir():
            if e.name in ("tests", "selfplay_orchestrator.py"): continue
            (root / e.name).symlink_to(e)
        (root / "selfplay_orchestrator.py").write_text(SP.replace(old, new))
        (root / "tests").mkdir()
        for e in (W / "tests").iterdir():
            if e.name == "test_b136_step5_all_families_failed.py": shutil.copy2(e, root / "tests" / e.name)
            else: (root / "tests" / e.name).symlink_to(e)
    log = d / "pytest.log"
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", T,
                             "--basetemp", str(d / "bt")], cwd=str(root), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    tail = [l for l in log.read_text().splitlines() if "AssertionError" in l or l.startswith("E ") ][:2]
    verdict = ("PASS" if rc == 0 else "FAIL") if old is None else ("KILLED" if rc != 0 else "SURVIVED")
    res.append(f"{name} {verdict} rc={rc} | {what} | {(tail[0] if tail else '')[:150]}")
    print(res[-1], flush=True)
(OUT / "result.log").write_text("\n".join(res) + "\n")
