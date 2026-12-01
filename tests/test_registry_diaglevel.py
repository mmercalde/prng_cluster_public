#!/usr/bin/env python3
"""
Registry gates for diagnostics_level (owner ruling 2026-11-30 evening item 1,
logs/e2e_session/OWNER_RULING_evening_diagnostics_frontier_20261130.txt; closes
OWNER_RULING_defaults_20261123.txt item 3). CPU only, no network, no project import by name:
each file under test is executed from its source (mutants are applied in memory, never written).

Gates:
  R01  agents/registry/parameter_registry.py: the Step 5 registry (reached through
       get_registry_for_agent("reinforcement_agent")) lists diagnostics_level once, CHOICE, flag
       --diagnostics-level, choices and default equal to the argparse call in
       meta_prediction_optimizer_anti_overfit.py (read by ast); validate_value accepts legacy, full,
       None and refuses other words
  R02  agents/watcher_applied_types.py: diagnostics_level is allowlisted for Step 5 as an enum
       (legacy, full) that the N1 record's typed_value accepts; refuses other words; not listed for
       Step 6
  R03  the owner fragment applied to agent_manifests/reinforcement.json: every default_params key is
       allowlisted for Step 5 and its value passes (the test_watcher_applied_record.py
       test_registry_covers_manifest_defaults check, ahead of the hand-landing); the fragment's
       parameter_bounds values equal the parser choices

Run:   CUDA_VISIBLE_DEVICES= python3 -B tests/test_registry_diaglevel.py [--only R01]
       ... --mutants        each mutant against its gate (KILLED = applied, executed, gate red on its tag)
"""
import ast
import json
import os
import subprocess
import sys
import traceback
import types
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = Path(__file__).resolve().parents[1]
CODE = Path(os.environ.get("RD_CODE_ROOT", REPO)).resolve()
MUTANT = os.environ.get("RD_MUTANT") or None
HITS = {"n": 0}
REG = "agents/registry/parameter_registry.py"
TYP = "agents/watcher_applied_types.py"
REC = "agents/watcher_applied_record.py"
FRAG = "docs/drafts/item6_v1/manifest_fragments/reinforcement.default_params.json"
STEP5 = "meta_prediction_optimizer_anti_overfit.py"

MUTANTS = {
    "MR01": (REG, None, "", "R01", "parameter_registry entry dropped (whole ParameterSpec block)"),
    "MR02": (TYP, '"enable_diagnostics": B, "diagnostics_level": _e("legacy", "full"),',
             '"enable_diagnostics": B,', "R02", "watcher_applied_types Step 5 entry dropped"),
    "MR03": (TYP, '"enable_diagnostics": B, "diagnostics_level": _e("legacy", "full"),',
             '"enable_diagnostics": B,', "R03", "same drop, seen by the fragment coverage gate"),
}


def _mr01_block():
    src = (CODE / REG).read_text()
    a = src.find("            # [CH14-DIAG level]")
    b = src.find("default='legacy',\n            ),\n", a)
    return src[a:b + len("default='legacy',\n            ),\n")] if a >= 0 and b >= 0 else "\0absent"


MUTANTS["MR01"] = (REG, _mr01_block(), "", "R01", MUTANTS["MR01"][4])


def check(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


def load(rel, name, pre=None):
    src = (CODE / rel).read_text()
    m = MUTANTS.get(MUTANT)
    if m and m[0] == rel and m[1] in src:
        HITS["n"] += 1
        src = src.replace(m[1], m[2], 1)
    mod = types.ModuleType(name)
    mod.__file__ = str(CODE / rel)
    sys.modules[name] = mod
    exec(compile(src, str(CODE / rel) + ("@mutant" if m and m[0] == rel else ""), "exec"), mod.__dict__)
    return mod


def parser_row():
    tree = ast.parse((CODE / STEP5).read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args and \
                isinstance(n.args[0], ast.Constant) and n.args[0].value == "--diagnostics-level":
            kw = {k.arg: ast.literal_eval(k.value) for k in n.keywords if k.arg in ("choices", "default")}
            return kw
    return None


def r01_parameter_registry():
    row = parser_row()
    check(row is not None, "R01", "--diagnostics-level not found in the Step 5 parser")
    R = load(REG, "rd_parameter_registry")
    reg = R.get_registry_for_agent("reinforcement_agent")
    check(reg is not None and reg.script_name == STEP5, "R01", f"Step 5 registry {getattr(reg, 'script_name', None)}")
    specs = [p for p in reg.parameters if p.name == "diagnostics_level"]
    check(len(specs) == 1, "R01", f"diagnostics_level listed {len(specs)} times")
    s = specs[0]
    check(s.cli_flag == "--diagnostics-level" and s.param_type == R.ParamType.CHOICE, "R01",
          f"flag/type {s.cli_flag} {s.param_type}")
    check(list(s.choices) == list(row["choices"]) and s.default == row["default"], "R01",
          f"choices/default {s.choices}/{s.default} vs parser {row['choices']}/{row['default']}")
    for v in ("legacy", "full", None):
        check(s.validate_value(v)[0], "R01", f"refuses legal {v!r}")
    for v in ("verbose", "FULL", ""):
        check(not s.validate_value(v)[0], "R01", f"accepts illegal {v!r}")
    check(reg.get_param("diagnostics_level") is s, "R01", "get_param does not return the spec")
    return "Step 5 spec matches the parser; validate_value right"


def _types_and_rec():
    T = load(TYP, "agents.watcher_applied_types")
    pkg = sys.modules.setdefault("agents", types.ModuleType("agents"))
    pkg.watcher_applied_types = T
    rec = load(REC, "rd_applied_record")
    return T, rec


def r02_applied_types():
    T, rec = _types_and_rec()
    sp = T.spec_for(5, "diagnostics_level")
    check(sp is not None, "R02", "diagnostics_level not allowlisted for Step 5")
    check(sp.get("t") == "enum" and tuple(sp["values"]) == ("legacy", "full"), "R02", f"spec {sp}")
    for v in ("legacy", "full"):
        check(rec.typed_value(sp, v)[0], "R02", f"typed_value refuses {v!r}")
    for v in ("verbose", True, 1):
        check(not rec.typed_value(sp, v)[0], "R02", f"typed_value accepts {v!r}")
    check(T.spec_for(6, "diagnostics_level") is None, "R02", "listed for Step 6")
    return "Step 5 enum (legacy, full); Step 6 not listed"


def r03_fragment_coverage():
    T, rec = _types_and_rec()
    frag = json.loads((CODE / FRAG).read_text())
    check(frag.get("add_keys_value", {}).get("diagnostics_level") == "full", "R03",
          f"fragment value {frag.get('add_keys_value')}")
    man = json.loads((CODE / "agent_manifests" / "reinforcement.json").read_text())
    dp = dict(man.get("default_params", {}))
    dp.update(frag["add_keys_null"])
    dp.update(frag["add_keys_value"])
    bad = []
    for k, v in dp.items():
        sp = T.spec_for(5, k)
        if sp is None:
            bad.append((k, "unlisted"))
            continue
        ok, _r, why = rec.typed_value(sp, v)
        if not ok and why != "opaque":
            bad.append((k, why))
    check(not bad, "R03", f"fragment-applied defaults not covered: {bad}")
    pb = frag.get("add_parameter_bounds", {}).get("diagnostics_level", {})
    row = parser_row()
    check(pb.get("values") == row["choices"] and pb.get("default") == row["default"], "R03",
          f"parameter_bounds {pb} vs parser {row}")
    return f"{len(dp)} Step 5 defaults covered with the fragment applied"


GATES = {"R01": r01_parameter_registry, "R02": r02_applied_types, "R03": r03_fragment_coverage}


def run(sel):
    out = []
    for gid in sel:
        try:
            out.append((gid, "PASS", GATES[gid]()))
        except AssertionError as e:
            out.append((gid, "FAIL", str(e)[:400]))
        except Exception as e:  # noqa: BLE001
            out.append((gid, "CRASH", f"{e!r} {traceback.format_exc(limit=3)[-400:]}"))
    for r in out:
        print(f"{r[1]:5s} {r[0]}  {r[2]}", flush=True)
    print("RESULT_JSON " + json.dumps({"mutant": MUTANT, "hits": HITS["n"], "status": out}), flush=True)
    n = sum(r[1] != "PASS" for r in out)
    print(f"{len(out) - n} passed, {n} failed", flush=True)
    return 1 if n else 0


def run_mutants():
    killed = 0
    for mid, (_f, _o, _n, gid, desc) in MUTANTS.items():
        env = dict(os.environ, RD_MUTANT=mid, CUDA_VISIBLE_DEVICES="")
        p = subprocess.run([sys.executable, "-B", __file__, "--only", gid], capture_output=True, text=True,
                           env=env, timeout=600)
        line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
        if line is None:
            print(f"{mid} {gid} ERROR {p.stderr[-300:]}", flush=True)
            continue
        res = json.loads(line[12:])
        st = res["status"][0]
        if res["hits"] == 0:
            v = "NOT APPLIED"
        elif st[1] == "FAIL" and f"[{gid}]" in st[2]:
            v = "KILLED"
            killed += 1
        elif st[1] == "PASS":
            v = "SURVIVED"
        else:
            v = "FAILED OTHERWISE"
        print(f"{mid} {gid} {v:10s} hits={res['hits']} {desc} | {st[2][:200]}", flush=True)
    print(f"MUTANTS {killed}/{len(MUTANTS)} killed", flush=True)
    return 0 if killed == len(MUTANTS) else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--mutants" in a:
        sys.exit(run_mutants())
    sel = list(GATES)
    if "--only" in a:
        sel = [g for g in GATES if g.startswith(a[a.index("--only") + 1].upper())]
    sys.exit(run(sel))
