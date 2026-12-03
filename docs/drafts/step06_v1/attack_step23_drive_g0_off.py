#!/usr/bin/env python3
"""s37x: run ONLY sc_off (the G0.* gates incl. G0.step5_off_identical) of
tests/test_item4c_history_binding.py in the tree given as argv[1], with the same setup as
that file's main() (fixtures, alt histories, pins, base overrides at 12751d0).
Usage: python3 -B drive_g0_off.py <tree> <out-dir-under-tree/logs>"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

tree = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
spec = importlib.util.spec_from_file_location("t4c", tree / "tests" / "test_item4c_history_binding.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
assert m.REPO == tree, (m.REPO, tree)
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
C = m.Ctx()
m.t4b.C_GLOBAL = C
C.T = out / "t"
C.T.mkdir()
C.fx = out / "fx"
m.t4b.make_fixtures(C.fx)
m.make_alt(C)
C.params = json.loads(m.t4b.FX_CONFIG.read_text())
space = m.t4b.recording_space()
C.pins = {g: m.t4b.make_pin(C.params, m.sha_f(C.fx / f"{g}.npz"), space, f"item4c_{g}") for g in ("A", "B")}
REV = sys.argv[3] if len(sys.argv) > 3 else m.BASELINE_REV
print("baseline rev", REV, flush=True)
C.base4c_ov = m.base_overrides(REV)
C.base_ov = C.base4c_ov
for k, v in m.sc_off(C).items():
    m.gate(k, *v)
(out / "results.json").write_text(json.dumps(m.RESULTS, indent=1))
print("SUMMARY", sum(r["ok"] for r in m.RESULTS), "/", len(m.RESULTS))
