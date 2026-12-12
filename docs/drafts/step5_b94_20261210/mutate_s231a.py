"""[s231a attack 3] My own mutants of the three round 2 fixes (none is in mutate_s206a.py or mutate_s214a.py).

usage: python mutate_s231a.py <out dir>
Each mutant is run against the package's two B94 suites (B94_MPO). SURVIVED = the package's tests do not notice it.
At most 2 at a time (memory rule of 2026-12-10).
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
SRC = (R / "meta_prediction_optimizer_anti_overfit.py").read_text()

P16, P20 = " " * 16, " " * 20
CLR = P16 + "_r19_clear_canonical_sidecar(_r19_canon, _r19_kept)\n"
FOR = P16 + "for fn in _b94_model_files:\n" + P20 + '_c, _b = os.path.join("models", "reinforcement", fn), os.path.join(_b94_pre, fn)\n'
CHILD = CLR + FOR
PUT = P20 + "        shutil.copy2(_b, _c)\n"
RM_END = P20 + '    _b94_cleared[fn] = "removed (written by this failed child)"\n'
W1 = '        _b94_write_summary(out_path, summary, incomplete=f"after the {m} child exited")\n'
FC = '            summary["models"][m]["failure_cause"] = f"rc {rc}, no output captured"\n        _b94_write'
RE = '"error": f"{type(err).__name__}: {err}", "source_dir": source_dir}\n'
HW = '        _b94_write_summary(path, summary, incomplete=f"stopped in: {stage}")\n        raise\n'
WC = " " * 12 + "if os.path.lexists(_r19_canon):\n" + P16 + "os.remove(_r19_canon)\n"
WL = '            for fn in [*_b94_model_files, "best_model.meta.json"]:\n'
WB = '    _b94_write_summary(out_path, summary, incomplete="before the winner\'s or the baseline\'s files are put back")  # [B94 R1 Q6]\n'
WBE = '    summary["winner_best_effort"] = {"model_type": best_m, "score": best_v}\n'
REST = '            summary["restored_baseline_sha256"] = _b94_restored  # [B94 A1 / rule 9] a restore that stops: files done so far\n'
WSB = '            _b94_write_summary(out_path, summary)\n            return 1\n'
NOWIN = '            if not _s88_copy_if_exists(os.path.join(baseline_backup, "best_model.meta.json"), _r19_canon):\n'

M = {
 "control (no mutation)": [],
 "Q4-1 sidecar cleared after the first model file instead of before it": [
     (CHILD, FOR), (RM_END, RM_END + P20 + "if fn == _b94_model_files[0]:\n" + P20 + "    _r19_clear_canonical_sidecar(_r19_canon, _r19_kept)\n")],
 "Q4-2 a child killed by a signal (rc < 0) keeps its sidecar": [(CHILD, P16 + "if rc > 0:\n    " + CLR + FOR)],
 "Q4-3 the last child's sidecar is not cleared": [(CHILD, P16 + "if m != model_list[-1]:\n    " + CLR + FOR)],
 "Q4-4 the first child's sidecar is not cleared": [(CHILD, P16 + "if m != model_list[0]:\n    " + CLR + FOR)],
 "Q4-5 a sidecar that cannot be cleared is ignored and the rollback goes on": [
     (CHILD, P16 + "try:\n    " + CLR + P16 + "except Exception:\n" + P20 + "pass\n" + FOR)],
 "Q4-6 rollback stops after the first file it changes": [(RM_END, RM_END + P20 + "if _b94_cleared:\n" + P20 + "    break\n")],
 "Q4-7 sidecar cleared only when this child's archive has one that parses": [
     (CHILD, P16 + "if _b94_had or _s88_extract_score(_r19_kept) is not None:\n    " + CLR.replace("_r19_clear", "(_s88_extract_score(_r19_kept) is not None) and _r19_clear") + FOR)],
 "Q6-1 the first record of a failed child has no failure_cause": [(FC, "            pass\n        _b94_write")],
 "Q6-2 restore error names no folder": [(RE, RE.replace('"source_dir": source_dir', '"source_dir": None'))],
 "Q6-3 the good copies are deleted when the rollback fails": [
     (HW, "        import shutil as _sh; _sh.rmtree(source_dir, ignore_errors=True)\n" + HW)],
 "Q6-4 summary copied over the old one instead of replacing it": [
     ("        os.replace(tmp, path)\n", "        import shutil as _sh; _sh.copyfile(tmp, path); os.remove(tmp)\n")],
 "Q6-5 the stopped run's record is written as a finished one": [(HW, "        _b94_write_summary(path, summary)\n        raise\n")],
 "Q6-6 the list of baseline files put back is added only at the end": [(REST, ""), (WSB, REST + WSB)],
 "Q6-7 the record before the winner copy does not name the winner": [(WBE, ""), (WB, WB + WBE)],
 "Q6-8 'incomplete' stays in the summary itself": [
     ("    rec = summary if incomplete is None else {**summary, \"incomplete\": incomplete}\n",
      "    if incomplete is not None:\n        summary[\"incomplete\"] = incomplete\n    rec = summary\n")],
 "Q6-9 only the last child is in each early record": [
     (W1, '        _b94_write_summary(out_path, {**summary, "models": {m: summary["models"][m]}}, incomplete=f"after the {m} child exited")\n')],
 "WC-1 an error while clearing the sidecar is ignored": [
     (WC, " " * 12 + "try:\n" + P16 + "os.remove(_r19_canon)\n" + " " * 12 + "except OSError:\n" + P16 + "pass\n")],
 "WC-2 cleared with exists, not lexists (a dangling link stays)": [(WC, WC.replace("lexists", "exists"))],
 "WC-3 winner's sidecar put back before the last model file": [
     (WL, '            for fn in [*_b94_model_files[:-1], "best_model.meta.json", _b94_model_files[-1]]:\n')],
 "WC-4 cleared only when the winner has an archived sidecar": [
     (WC, WC.replace("if os.path.lexists(_r19_canon):", 'if os.path.lexists(_r19_canon) and os.path.exists(os.path.join(winner_dir, "best_model.meta.json")):'))],
 "WC-5 best_model.pt of the winner not put back": [(WL, '            for fn in [*[f for f in _b94_model_files if f != "best_model.pt"], "best_model.meta.json"]:\n')],
 "WC-6 an error in the winner copy names the baseline folder": [("files back\", winner_dir):\n", "files back\", baseline_backup):\n")],
 "NW-1 no winner: the baseline sidecar is put back even after a partial rollback error": [
     (NOWIN, NOWIN.replace("if not _s88", "if _s88"))],
}


def one(kv):
    i, (name, subs) = kv
    s = SRC
    for a, b in subs:
        assert s.count(a) == 1, (name, s.count(a), a)
        s = s.replace(a, b)
    f = OUT / f"m{i}.py"
    f.write_text(s)
    compile(s, str(f), "exec")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=no", "-p", "no:cacheprovider", f"--basetemp={OUT}/t{i}",
                        "tests/test_b94_pair_restore.py", "tests/test_b94_compare_failure_paths.py"], cwd=R,
                       env={**os.environ, "B94_MPO": str(f)}, capture_output=True, text=True)
    last = next((x for x in reversed(p.stdout.splitlines()) if " in " in x), p.stderr[-200:])
    v = {0: "GREEN   " if not subs else "SURVIVED", 1: "KILLED  "}.get(p.returncode, "ERROR   ")
    red = sorted({x.split("::")[1].split("[")[0].split(" ")[0] for x in p.stdout.splitlines() if x.startswith("FAILED")})
    return f"{v} m{i} {name}: {last}" + (f" | {red[0]}" if red else "")


with ThreadPoolExecutor(2) as ex:
    res = list(ex.map(one, enumerate(M.items())))
print("\n".join(res))
print(sum(r.startswith("KILLED") for r in res), "of", len(res) - 1, "killed")
