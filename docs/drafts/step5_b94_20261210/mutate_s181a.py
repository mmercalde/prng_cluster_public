"""One mutant per part of the A1/A2 fixes: revert it, run tests/test_b94_pair_restore.py on the mutant (B94_MPO).
KILLED = suite goes red. Usage: python mutate_s181a.py <scratch dir>"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(__file__).resolve().parents[3]; SRC = (R / "meta_prediction_optimizer_anti_overfit.py").read_text()
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
LOOP = 'for fn in _b94_model_files + ["best_model.meta.json"]:'
DROP = '                _b94_drop_refused()  # [B94 A2]\n                raise RuntimeError(\n                    '
MOVE = '''            if os.path.exists(trial_path):
                os.replace(trial_path, checkpoint_path)
                self.logger.info(f"[CAT-B 2.1] Renamed {trial_path} → {checkpoint_path}")
'''
DEF = '            def _b94_drop_refused():'
OLD_DEF = '''            _b94_renamed = os.path.exists(trial_path)
            if _b94_renamed:
                os.replace(trial_path, checkpoint_path)

            def _b94_drop_refused():
                if _b94_renamed and os.path.exists(checkpoint_path):
                    os.remove(checkpoint_path)

            def _unused():'''
M = {
 "A1 whole fix reverted (sidecar only)": [(LOOP, 'for fn in ["best_model.meta.json"]:')],
 "A1 another family's file not removed": [('                        os.remove(_c)\n                    _b94_restored', '                        pass\n                    _b94_restored')],
 "A1 sidecar not taken out first": [('            _r19_clear_canonical_sidecar(_r19_canon, _r19_kept)\n            _b94_restored', '            _b94_restored')],
 "A1 sidecar put back first": [(LOOP, 'for fn in ["best_model.meta.json"] + _b94_model_files:')],
 "A1 sha256 not recorded": [('            summary["restored_baseline_sha256"] = _b94_restored', '            pass')],
 "A2 whole fix reverted (rename first, then delete)": [(MOVE, ''), (DEF, OLD_DEF)],
 "A2 refused r2 file left": [('_b94_drop_refused()  # [B94 Q3 F6]', 'pass')],
 "A2 refused Category B file left": [(DROP + '"Subprocess', DROP.replace('_b94_drop_refused()', 'pass') + '"Subprocess')],
 "A2 refused scaler file left": [(DROP + '"normalize', DROP.replace('_b94_drop_refused()', 'pass') + '"normalize')],
 "A2 accepted fit not promoted": [(MOVE, '')],
}
def one(kv):
    i, (name, subs) = kv; s = SRC
    for a, b in subs:
        assert s.count(a) == 1, (name, s.count(a)); s = s.replace(a, b)
    f = OUT / f"m{i}.py"; f.write_text(s); compile(s, str(f), "exec")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=no", "-p", "no:cacheprovider", f"--basetemp={OUT}/t{i}",
                        "tests/test_b94_pair_restore.py"], cwd=R, env={**os.environ, "B94_MPO": str(f)}, capture_output=True, text=True)
    return f"{'KILLED  ' if p.returncode == 1 else 'SURVIVED' if p.returncode == 0 else 'ERROR   '} {name}: {p.stdout.strip().splitlines()[-1]}"
with ThreadPoolExecutor(5) as ex: print("\n".join(ex.map(one, enumerate(M.items()))))
