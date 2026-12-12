#!/usr/bin/env python3
"""s187a: mutants for the two gates updated for the B94 U1 field (sidecar_sha256).

Run from a SCRATCH clone holding the package: python3 mutate_s187a.py <clone>
Each mutant rewrites the clone's Step 5 file, runs the two gates, and must turn BOTH red through the compare check
(the detail names it), not through a crash. The unmutated file runs first and must be green. CPU only.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

C = Path(sys.argv[1]).resolve()
F = C / "meta_prediction_optimizer_anti_overfit.py"
LINE = '            "sidecar_sha256": _b94_sc_sha,  # [B94 U1 / rule 9]\n'
AFTER = '        if _b94_sc_sha is None:  # [B94 U1] null with a reason when the family wrote no sidecar\n'
M = {
    "control (no mutation)": [],
    "field missing for every family": [(LINE, "")],
    "field missing for one family": [(AFTER, '        if m == "xgboost":\n'
                                             '            del summary["models"][m]["sidecar_sha256"]\n' + AFTER)],
    "field null": [(LINE, LINE.replace("_b94_sc_sha,", "None,"))],
    "field null for one family": [(LINE, LINE.replace("_b94_sc_sha,", 'None if m == "lightgbm" else _b94_sc_sha,'))],
    "constant wrong hash": [(LINE, LINE.replace("_b94_sc_sha,", '"0" * 64,'))],
    "hash of the summary's family name, not the sidecar": [
        (LINE, LINE.replace("_b94_sc_sha,", '__import__("hashlib").sha256(m.encode()).hexdigest(),'))],
    "hash of the previous family's sidecar": [
        (LINE, LINE.replace("_b94_sc_sha,",
                            '(globals().get("_mut_prev", "none"), globals().__setitem__("_mut_prev", _b94_sc_sha))[0],'))],
    "another new summary field": [(LINE, LINE + '            "mutant_extra_field": 1,\n')],
    "field under another name": [(LINE, LINE.replace('"sidecar_sha256"', '"sidecar_sha"'))],
    "score changed, field right": [('            "score_best_effort": score,\n',
                                    '            "score_best_effort": (score or 0) + 0.001,\n')],
}
GATES = {"vmap": ("tests/test_step5_old_vmap_guard.py::test_gate[G.default_vs_base]", "'rc_new': 0"),
         "flag": ("tests/test_flag_model_binding.py::test_gate[W3.absent_step5]", "compare False")}
src, bad = F.read_text(), 0
try:
    for name, subs in M.items():
        s = src
        for old, new in subs:
            assert s.count(old) == 1, (name, s.count(old))
            s = s.replace(old, new)
        F.write_text(s)
        out = []
        for g, (node, must) in GATES.items():
            p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", node], cwd=C,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"),
                               capture_output=True, text=True)
            clean = must in p.stdout and "gate raised" not in p.stdout
            good = p.returncode == 0 if not subs else (p.returncode == 1 and clean)
            bad += not good
            m = re.search(r"new_sidecar_sha256_ok.: (\w+)|sidecar_sha256 bad: (\[[^\]]*\])", p.stdout)
            out.append(f"{g}: {'green' if p.returncode == 0 else 'red'}{'' if good else ' UNEXPECTED'}"
                       f"{' (' + m.group(0) + ')' if m else ''}")
        print(f"{name}: " + "; ".join(out), flush=True)
finally:
    F.write_text(src)
print("ALL AS EXPECTED" if not bad else f"{bad} UNEXPECTED")
sys.exit(bool(bad))
