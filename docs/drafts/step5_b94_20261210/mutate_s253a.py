"""s253a: mutants of option D (Beta X-B94-COMPARE R2 Q4/Q6). Each runs the three B94 suites on the mutant (B94_MPO).

D* = every mutant named in DESIGN_Q4_s237a.md section 5. X* = others of the new code. R* = those of mutate_s206a.py,
mutate_s214a.py and mutate_s231a.py that still mean something, re-anchored (those three files fit the round 2 code only).
KILLED = a suite goes red. The unmutated control must be green. One at a time: a suite starts up to four
processes itself (memory rule of 2026-12-10).
usage: python mutate_s253a.py <scratch dir> [name part]
"""
import os
import re
import subprocess
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
SRC = (R / "meta_prediction_optimizer_anti_overfit.py").read_text()
SUITES = ["tests/test_b94_held_sidecar.py", "tests/test_b94_pair_restore.py", "tests/test_b94_compare_failure_paths.py"]

P12, P16, P20 = " " * 12, " " * 16, " " * 20
W = "        sidecar_path = _b94_sidecar_path(output_path)\n"
WOLD = '        sidecar_path = output_path / "best_model.meta.json"\n'
HELD = 'os.environ.get("S88_COMPARE_CHILD_SIDECAR") if os.environ.get("S88_COMPARE_MODELS_CHILD") else None\n'
THERE = "    try:\n        os.stat(path)\n        return True\n    except FileNotFoundError:\n        return False\n"
HASH = "    if hashlib.sha256(body).hexdigest() != want_sha:\n"
BODY = "    with open(src, \"rb\") as f:\n        body = f.read()\n" + HASH
TMP = '    tmp = canon + ".tmp"\n'
CLEAR = "_r19_clear_canonical_sidecar(_r19_canon, _r19_kept)\n"
FIRST = P12 + CLEAR + P12 + "if _b94_there(_b94_side):"
CHILD = P16 + CLEAR + P16 + "for fn in _b94_model_files:\n"
FINAL = P16 + CLEAR + P16 + 'for fn in _b94_model_files + ["best_model.meta.json"]:\n'
WCLEAR = P12 + "_b94_remove(_r19_canon)\n"
ARCH = '            _b94_arch = summary["models"][winner]["archived_artifacts"]  # what was archived, not a second look-up\n'
WMOD = (P12 + "for fn in _b94_model_files:\n" + P16 + "if _b94_arch[fn]:\n" + P20
        + 'shutil.copy2(os.path.join(winner_dir, fn), os.path.join("models", "reinforcement", fn))\n')
WSIDE = (P12 + 'if _b94_arch["best_model.meta.json"]:\n' + P16
         + '_b94_publish_sidecar(os.path.join(winner_dir, "best_model.meta.json"), _r19_canon,\n' + " " * 37
         + 'summary["models"][winner]["sidecar_sha256"])\n')
NOWIN = P16 + '_b94_publish_sidecar(os.path.join(baseline_backup, "best_model.meta.json"), _r19_canon, _b94_base_sha)\n'
REFUSED = P20 + "    _b94_publish_sidecar(_b, _c, _b94_base_sha)\n"
STRAY_ELSE = P12 + "else:\n" + P16 + 'raise RuntimeError(f"[B94] {_r19_canon} was written'
STRAY = P12 + "try:\n" + P16 + "os.replace(_r19_canon, _b94_stray)\n"
W_EXIT = '        _b94_write_summary(out_path, summary, incomplete=f"after the {m} child exited")\n'
W_CHILD = '            _b94_write_summary(out_path, summary, incomplete=f"before the {m} child\'s files are cleared")  # [B94 R1 Q6]\n'
W_BASE = '            _b94_write_summary(out_path, summary, incomplete="before the baseline is put back")  # [B94 R1 Q6]\n'
W_WIN = '    _b94_write_summary(out_path, summary, incomplete="before the winner\'s or the baseline\'s files are put back")  # [B94 R1 Q6]\n'
REC = '        summary["restore_error"] = {"stage": stage, "error": f"{type(err).__name__}: {err}", "source_dir": source_dir}\n'
REC_W = '        _b94_write_summary(path, summary, incomplete=f"stopped in: {stage}")\n'
RBODY = '    rec = summary if incomplete is None else {**summary, "incomplete": incomplete}\n'
RM_END = P20 + '    _b94_cleared[fn] = "removed (written by this failed child)"\n'
WITHW = "        with _b94_restoring(out_path, summary, f\"putting the winner's ({winner}) files back\", winner_dir):\n"
LOOP = 'for fn in _b94_model_files + ["best_model.meta.json"]:'


def nth(text, i, new):
    """Replace the i-th occurrence of text."""
    def f(s):
        parts = s.split(text)
        assert len(parts) > i + 1, (len(parts), text)
        return text.join(parts[:i + 1]) + new + text.join(parts[i + 1:])
    return f


def region(stage):
    """One `with _b94_restoring(...)` becomes a block that records nothing."""
    m = re.search(r'with _b94_restoring\(out_path, summary, f?"' + re.escape(stage) + r'[^\n]*:\n', SRC)
    assert m, stage
    return [(m.group(0), "if True:\n")]


M = {
    "control (no mutation)": [],
    "D1 the tree-model sidecar writer ignores the variable": nth(W, 0, WOLD),
    "D1 the existing-checkpoint sidecar writer ignores the variable": nth(W, 1, WOLD),
    "D1 the degenerate sidecar writer ignores the variable": nth(W, 2, WOLD),
    "D2 the variable is honoured outside compare mode": [(HELD, 'os.environ.get("S88_COMPARE_CHILD_SIDECAR")\n')],
    "D3 the winner's sidecar is published before the model files": [(WMOD + WSIDE, WSIDE + WMOD)],
    "D3 the baseline's sidecar is published before the model files": [
        (LOOP, 'for fn in ["best_model.meta.json"] + _b94_model_files:')],
    "D4 the hash check is dropped": [(HASH, "    if False:\n")],
    "D5 a plain copy replaces .tmp + replace": [(TMP, TMP + "    shutil.copy2(src, canon)\n    return\n")],
    "D5 the .tmp is the canonical file itself": [(TMP, "    tmp = canon\n")],
    "D6 the look-up goes back to os.path.exists": [(THERE, "    return os.path.exists(path)\n")],
    "D6 the copy's look-up goes back to os.path.exists": [("    if _b94_there(src):\n        shutil", "    if os.path.exists(src):\n        shutil")],
    "D7 no winner: the baseline is put back without the checked publication": [
        (NOWIN, P16 + '_s88_copy_if_exists(os.path.join(baseline_backup, "best_model.meta.json"), _r19_canon)\n')],
    "D7 refusal: the baseline is put back without the checked publication": [(REFUSED, P20 + "    shutil.copy2(_b, _c)\n")],
    "D8 the first clear is dropped": [(FIRST, FIRST.replace(P12 + CLEAR, ""))],

    "X1 the child is not told where to write": [
        ('        env["S88_COMPARE_CHILD_SIDECAR"] = os.path.abspath(_b94_side)\n', "")],
    "X1 the path given is relative": [("= os.path.abspath(_b94_side)\n", "= _b94_side\n")],
    "X2 a canonical sidecar written by a child does not stop the run": [(STRAY_ELSE, P12 + "else:\n" + P16 + 'print(f"[B94] {_r19_canon} was written')],
    "X2 it stops the run but stays there": [(STRAY, P12 + "try:\n" + P16 + "os.stat(_r19_canon)\n")],
    "X2 it is deleted, not kept": [(STRAY, P12 + "try:\n" + P16 + "os.remove(_r19_canon)\n")],
    "X3 an unreadable sidecar of a successful child is only noted": [("        if rc == 0:\n            raise\n        return None, None, f\"cannot", "        return None, None, f\"cannot")],
    "X3 an unreadable sidecar of a failed child stops the run": [("        if rc == 0:\n            raise\n        return None, None, f\"cannot", "        raise\n        return None, None, f\"cannot")],
    "X4 a run folder used before is accepted": [("            if _b94_there(_b94_side):", "            if False:")],
    "X5 a failed child's score is read": [("score = _s88_extract_score(_b94_raw) if rc == 0 and", "score = _s88_extract_score(_b94_raw) if")],
    "X6 the .tmp stays after a failed publication": [("    except BaseException:\n        try:\n            os.remove(tmp)\n", "    except BaseException:\n        try:\n            pass\n")],
    "X7 the published file gets a new time": [("        shutil.copystat(src, tmp)\n", "")],
    "X8 the winner's missing sidecar is looked for again at the end": [
        (P12 + 'if _b94_arch["best_model.meta.json"]:\n', P12 + 'if os.path.exists(os.path.join(winner_dir, "best_model.meta.json")):\n')],
    "X9 the sidecar look-up after the child answers no on an error": [
        ("produced[fn] = _b94_there(dst)\n", "produced[fn] = os.path.exists(dst)\n")],
    "X10 a dangling canonical link stays before the first child": [("        _b94_remove(canon)  # nothing there, or a link to nothing\n", "")],
    "X11 pre-child region unguarded": region("saving the model files"),
    "X11 archive region unguarded": region("archiving the"),
    "X12 a failed child's sidecar is published when nobody wins": [
        (NOWIN, P16 + '_b94_publish_sidecar(_r19_kept, _r19_canon, summary["models"][m]["sidecar_sha256"])\n')],

    "R the rollback's clear is dropped": [(CHILD, CHILD.replace(P16 + CLEAR, ""))],
    "R the rollback's clear comes after it": [(CHILD, CHILD.replace(P16 + CLEAR, "")), (RM_END, RM_END + P16 + CLEAR)],
    "R the rollback's clear removes without the hash check": [(CHILD, CHILD.replace(CLEAR, "_b94_remove(_r19_canon)\n"))],
    "R a clear that fails is ignored and the rollback goes on": [
        (CHILD, CHILD.replace(P16 + CLEAR, P16 + "try:\n" + P20 + CLEAR + P16 + "except Exception:\n" + P20 + "pass\n"))],
    "R rollback stops after the first file it changes": [(RM_END, RM_END + P20 + "if _b94_cleared:\n" + P20 + "    break\n")],
    "R the refusal's clear is dropped": [(FINAL, FINAL.replace(P16 + CLEAR, ""))],
    "R the winner copy does not clear another process's sidecar": [(WCLEAR, "")],
    "R the winner copy clears after the model files": [(WCLEAR, ""), (WMOD, WMOD + WCLEAR)],
    "R the winner copy clears only when the winner has a sidecar": [
        (WCLEAR, ""), (ARCH, ARCH + P12 + 'if _b94_arch["best_model.meta.json"]:\n    ' + WCLEAR)],
    "R the winner copy refuses instead of clearing": [(WCLEAR, P12 + CLEAR)],
    "R an error while clearing in the winner copy is ignored": [
        (WCLEAR, P12 + "try:\n    " + WCLEAR + P12 + "except OSError:\n" + P16 + "pass\n")],
    "R cleared outside the recorded block": [(WCLEAR, ""), (WITHW, "        _b94_remove(_r19_canon)\n" + WITHW)],
    "R the winner's sidecar is never put back": [(WSIDE, "")],
    "R the winner's model files are never put back": [(WMOD, "")],
    "R best_model.pt of the winner is not put back": [(WMOD, WMOD.replace("if _b94_arch[fn]:", 'if _b94_arch[fn] and fn != "best_model.pt":'))],
    "R refusal: only the sidecar is put back": [(LOOP, 'for fn in ["best_model.meta.json"]:')],
    "R refusal: another family's file is not removed": [(P20 + "    _b94_remove(_c)  # a successful", P20 + "    pass  # a successful")],
    "R refusal: sha256 not recorded": [('            summary["restored_baseline_sha256"] = _b94_restored', "            pass")],
    "R no early write at all": [(RBODY, "    if incomplete is not None:\n        return\n" + RBODY)],
    "R no write right after the child exits": [(W_EXIT, "")],
    "R no write before the child rollback": [(W_CHILD, "")],
    "R no write before the baseline restore": [(W_BASE, "")],
    "R no write before the winner restore": [(W_WIN, "")],
    "R early record not marked incomplete": [(RBODY, "    rec = summary\n")],
    "R 'incomplete' stays in the summary itself": [
        (RBODY, "    if incomplete is not None:\n        summary[\"incomplete\"] = incomplete\n    rec = summary\n")],
    "R early write error stops the run": [("        if incomplete is None:\n            raise\n        print(", "        raise\n        print(")],
    "R last write error swallowed": [("        if incomplete is None:\n            raise\n        print(", "        print(")],
    "R summary written in place": [('    tmp = path + ".tmp"\n', "    tmp = path\n")],
    "R summary copied over the old one": [
        ("        os.replace(tmp, path)\n", "        import shutil as _sh; _sh.copyfile(tmp, path); os.remove(tmp)\n")],
    "R restore error not recorded": [(REC, "")],
    "R restore error recorded but not written": [(REC_W, "")],
    "R restore error swallowed": [(REC_W + "        raise\n", REC_W)],
    "R restore error names no folder": [('"source_dir": source_dir}\n', '"source_dir": None}\n')],
    "R an interruption not recorded, only errors": [("    except BaseException as err:  # an interruption too\n", "    except Exception as err:\n")],
    "R child region unguarded": region("clearing the failed "),
    "R baseline region unguarded": region("putting the baseline back"),
    "R winner region unguarded": region("putting the winner's"),
    "R no-winner region unguarded": region("putting the baseline sidecar back"),
}


def one(kv):
    i, (name, subs) = kv
    s = SRC
    if callable(subs):
        s = subs(s)
    else:
        for a, b in subs:
            assert s.count(a) == 1, (name, s.count(a), a)
            s = s.replace(a, b)
    f = OUT / f"m{i}.py"
    f.write_text(s)
    compile(s, str(f), "exec")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "--tb=no", "-p", "no:cacheprovider", f"--basetemp={OUT}/t{i}",
                        *SUITES], cwd=R, env={**os.environ, "B94_MPO": str(f), "PYTHONDONTWRITEBYTECODE": "1"},
                       capture_output=True, text=True)
    last = next((x for x in reversed(p.stdout.splitlines()) if " in " in x), p.stderr[-200:])
    red = [x.split("::")[1].split(" ")[0] for x in p.stdout.splitlines() if x.startswith("FAILED")]
    good = (p.returncode == 1 and red) if subs else p.returncode == 0
    v = "ERROR   " if p.returncode not in (0, 1) else "KILLED  " if red else "SURVIVED" if subs else "GREEN   "
    return bool(good), f"{v} m{i} {name}" + (f" | {red[0]}" if red else f" | {last}")


if __name__ == "__main__":
    todo = [(i, kv) for i, kv in enumerate(M.items()) if len(sys.argv) < 3 or sys.argv[2] in kv[0] or not kv[1]]
    res = []
    for item in todo:
        res.append(one(item))
        print(res[-1][1], flush=True)
    print(f"{sum(r[0] for r in res[1:])}/{len(res) - 1} mutants killed (stopped at the first red case); "
          f"control {'green' if res[0][0] else 'NOT GREEN'}")
    sys.exit(0 if all(r[0] for r in res) else 1)
