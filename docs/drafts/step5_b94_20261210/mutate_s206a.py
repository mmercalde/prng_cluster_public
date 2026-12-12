"""s206a: mutants for the two fixes after Team Beta's X-B94-COMPARE R1 (A = Q4, B = Q6 N1), plus the ten mutants of
mutate_s181a.py re-anchored to the changed code. Each runs tests/test_b94_pair_restore.py on the mutant (B94_MPO).
KILLED = the suite goes red. The unmutated control must be green. Usage: python mutate_s206a.py <scratch dir>"""
import os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(__file__).resolve().parents[3]; SRC = (R / "meta_prediction_optimizer_anti_overfit.py").read_text()
OUT = Path(sys.argv[1]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
P16, P20 = " " * 16, " " * 20
CLEAR = P16 + "_r19_clear_canonical_sidecar(_r19_canon, _r19_kept)\n"
CHILD = CLEAR + P16 + "for fn in _b94_model_files:\n"
CHILD_END = '                        _b94_cleared[fn] = "removed (written by this failed child)"\n'
FINAL = CLEAR + P16 + 'for fn in _b94_model_files + ["best_model.meta.json"]:\n'
LOOP = 'for fn in _b94_model_files + ["best_model.meta.json"]:'
W_EXIT = '        _b94_write_summary(out_path, summary, incomplete=f"after the {m} child exited")\n'
W_CHILD = '            _b94_write_summary(out_path, summary, incomplete=f"before the {m} child\'s files are cleared")  # [B94 R1 Q6]\n'
W_BASE = '            _b94_write_summary(out_path, summary, incomplete="before the baseline is put back")  # [B94 R1 Q6]\n'
W_WIN = '    _b94_write_summary(out_path, summary, incomplete="before the winner\'s or the baseline\'s files are put back")  # [B94 R1 Q6]\n'
REC = '        summary["restore_error"] = {"stage": stage, "error": f"{type(err).__name__}: {err}", "source_dir": source_dir}\n'
REC_W = '        _b94_write_summary(path, summary, incomplete=f"stopped in: {stage}")\n'
BODY = '    rec = summary if incomplete is None else {**summary, "incomplete": incomplete}\n'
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


def region(stage):
    """Replace one `with _b94_restoring(...)` by a block that records nothing."""
    m = re.search(r'with _b94_restoring\(out_path, summary, f?"' + re.escape(stage) + r'[^\n]*:\n', SRC)
    assert m, stage
    return [(m.group(0), "if True:\n")]


M = {
 "control (no mutation)": [],
 "A sidecar not cleared before the child rollback": [(CHILD, CHILD.replace(CLEAR, ""))],
 "A sidecar cleared after the rollback, not before": [(CHILD, CHILD.replace(CLEAR, "")), (CHILD_END, CHILD_END + CLEAR)],
 "A sidecar cleared only with step2_apply on": [(CHILD, CHILD.replace(CLEAR, P16 + 'if args_dict.get("step2_apply") == "on":\n    ' + CLEAR))],
 "A sidecar cleared only with step2_apply off": [(CHILD, CHILD.replace(CLEAR, P16 + 'if args_dict.get("step2_apply") != "on":\n    ' + CLEAR))],
 "A sidecar removed without the hash check": [(CHILD, CHILD.replace(CLEAR, P16 + "if os.path.exists(_r19_canon):\n" + P20 + "os.remove(_r19_canon)\n"))],
 "B no early write at all": [(BODY, "    if incomplete is not None:\n        return\n" + BODY)],
 "B no write right after the child exits": [(W_EXIT, "")],
 "B no write before the child rollback": [(W_CHILD, "")],
 "B no write before the baseline restore": [(W_BASE, "")],
 "B no write before the winner restore": [(W_WIN, "")],
 "B early record not marked incomplete": [(BODY, "    rec = summary\n")],
 "B early write error stops the run": [("        if incomplete is None:\n            raise\n        print(", "        raise\n        print(")],
 "B last write error swallowed": [("        if incomplete is None:\n            raise\n        print(", "        print(")],
 "B summary written in place, not through .tmp": [('    tmp = path + ".tmp"\n', "    tmp = path\n")],
 "B .tmp left after a failed write": [("        try:\n            os.remove(tmp)\n", "        try:\n            pass\n")],
 "B restore error not recorded": [(REC, "")],
 "B restore error recorded but not written": [(REC_W, "")],
 "B restore error swallowed": [(REC_W + "        raise\n", REC_W)],
 "B an interruption not recorded, only errors": [("    except BaseException as err:  # an interruption too\n", "    except Exception as err:\n")],
 "B child region unguarded": region("clearing the failed "),
 "B baseline region unguarded": region("putting the baseline back"),
 "B winner region unguarded": region("putting the winner's"),
 "B no-winner region unguarded": region("putting the baseline sidecar back"),
 "A1 whole fix reverted (sidecar only)": [(LOOP, 'for fn in ["best_model.meta.json"]:')],
 "A1 another family's file not removed": [('                            os.remove(_c)\n                        _b94_restored', '                            pass\n                        _b94_restored')],
 "A1 sidecar not taken out first": [(FINAL, FINAL.replace(CLEAR, ""))],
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
    red = sorted({x.split("::")[1].split("[")[0].split(" ")[0] for x in p.stdout.splitlines() if x.startswith("FAILED")})
    last = next((x for x in reversed(p.stdout.splitlines()) if " in " in x), "")
    v = {0: "GREEN   " if not subs else "SURVIVED", 1: "KILLED  "}.get(p.returncode, "ERROR   ")
    return bool(subs) == (p.returncode == 1), f"{v} {name}: {last}" + "".join(f"\n           {t}" for t in red)


with ThreadPoolExecutor(6) as ex:
    res = list(ex.map(one, enumerate(M.items())))
print("\n".join(r[1] for r in res))
print(f"{sum(r[0] for r in res[1:])}/{len(res) - 1} mutants killed; control {'green' if res[0][0] else 'NOT GREEN'}")
sys.exit(0 if all(r[0] for r in res) else 1)
