#!/usr/bin/env python3
"""Item 6 lane C: the two Step 0 (TRSE) switches. Gates C-B* (switch b, --rule-a-cap) and
C-A* (switch a, --regime-step0 hook).

Plan: docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md sections 4 and 6 (L16, L28 unit side).
Report: docs/drafts/item6_v1/READY_ITEM6_LANE_C_20261130.md.

Run (VM 101, ~/venvs/torch, CPU only, about a minute):
    CUDA_VISIBLE_DEVICES="" python3 -u tests/test_step0_switches_item6c.py [GATE-ID ...]

Safety. No GPU, no fleet, no ssh, no pipeline, no WATCHER run: WatcherAgent.run_step is
driven with its runner, preflight, execution set, fleet lookup and provenance writer stubbed,
so WATCHER launches no subprocess. Real trse_step0.py runs on synthetic draws (random digits,
made here, never printed). Every Optuna child imports copies of the window optimizer modules
from a temp dir, so its study lands there. Every file is written under one temp dir. The
suite checks that `git status --porcelain --ignored` is the same before and after.

Control. CONTROL = main 2eb65de (the code before lane C), loaded with `git show` into a temp
dir and run on the same inputs. No expected value is hand-copied from it.

Output: one line per gate, then `COMPLETION SENTINEL: PASS` only if every gate passed.
A gate that cannot get its observer is ERROR, never PASS.
"""

import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CONTROL = "2eb65de"
PY = sys.executable
RESULTS = []
TMP = tempfile.mkdtemp(prefix="step0_switches_c_")
_N = [0]


class Unavailable(Exception):
    """The gate's observer or input could not be obtained (ERROR, never PASS)."""


def out(msg):
    print(msg, flush=True)


def record(name, verdict, detail=""):
    RESULTS.append((name, verdict, detail))
    out(f"  [{verdict:<5}] {name}  — {detail}")


def run_gate(name, fn):
    try:
        detail = fn()
        record(name, "PASS", detail or "")
    except AssertionError as e:
        record(name, "FAIL", str(e)[:900])
    except Unavailable as e:
        record(name, "ERROR", f"unavailable: {e}")
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc().strip().splitlines()[-1]
        record(name, "FAIL" if isinstance(e, (ImportError, NameError, AttributeError)) else "ERROR",
               f"{type(e).__name__}: {e} [{tb}]"[:900])


def scratch(tag):
    _N[0] += 1
    d = os.path.join(TMP, f"{_N[0]:02d}_{tag}")
    os.makedirs(d)
    return d


def git_show(path):
    r = subprocess.run(["git", "show", f"{CONTROL}:{path}"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise Unavailable(f"git show {CONTROL}:{path}: {r.stderr.strip()[:200]}")
    return r.stdout


def live(path):
    with open(os.path.join(ROOT, path)) as f:
        return f.read()


def write_json(p, obj):
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)


def read_json(p):
    with open(p) as f:
        return json.load(f)


def sha256_path(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


SRC_FILES = ("window_optimizer.py", "window_optimizer_bayesian.py",
             "window_optimizer_integration_final.py", "trse_context_io.py", "trse_step0.py")
_SRC = {}


def src_dir(side):
    """'control' -> CONTROL copies; 'patched' -> live copies. Optuna studies land here."""
    if side in _SRC:
        return _SRC[side]
    d = os.path.join(TMP, f"src_{side}")
    os.makedirs(os.path.join(d, "optuna_studies"))
    for rel in SRC_FILES:
        with open(os.path.join(d, rel), "w") as f:
            f.write(git_show(rel) if side == "control" else live(rel))
    _SRC[side] = d
    return d


def child(code, args, cwd, timeout=240):
    path = os.path.join(TMP, f"child_{hashlib.sha256(code.encode()).hexdigest()[:10]}.py")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(code)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    r = subprocess.run([PY, path, ROOT] + [str(a) for a in args], cwd=cwd, env=env,
                       capture_output=True, text=True, timeout=timeout)
    res = None
    for ln in r.stdout.splitlines():
        if ln.startswith("RESULT "):
            res = json.loads(ln[7:])
    return r.returncode, res, r.stdout, r.stderr


def need(res, rc, so, se, what):
    if res is None:
        tail = (se or so).strip().splitlines()[-4:]
        raise AssertionError(f"{what}: child gave no RESULT (rc={rc}); last lines: {tail}")
    if res.get("exc"):
        raise AssertionError(f"{what}: {res['exc']} {res.get('tb', '')[-600:]}")
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic fixtures (random digits; never printed)
# ─────────────────────────────────────────────────────────────────────────────

def make_draws(seed, n=900):
    import datetime
    import random
    rs = random.Random(seed)
    d0 = datetime.date(2001, 1, 1)
    return [{"date": (d0 + datetime.timedelta(days=i // 2)).isoformat(),
             "session": "midday" if i % 2 == 0 else "evening",
             "draw": rs.randrange(1000)} for i in range(n)]


DATA = os.path.join(TMP, "data")
os.makedirs(DATA)


def write_version_file(records, stamp):
    blob = json.dumps(records).encode()
    sha = hashlib.sha256(blob).hexdigest()
    p = os.path.join(DATA, f"daily3-{stamp}Z-{sha[:12]}.json")
    with open(p, "wb") as f:
        f.write(blob)
    old = time.time() - 86400 * 30
    os.utime(p, (old, old))
    return p


DS_A = write_version_file(make_draws(11), "20261130T000000000000")


def ctx_dict(rtype="short_persistence", conf=0.83, stable=True):
    """A Rule-A-true Step 0 context (v1.15) by default, no identity block (no freeze in the
    Optuna children, so the shared loader accepts it, trse_context_io.py:254-258)."""
    return {"trse_version": "1.15.1", "timestamp": "2026-11-30T00:00:00+00:00",
            "elapsed_seconds": 1.0, "n_draws": 900, "k_clusters": 5, "current_regime": 2,
            "regime_age": 4, "regime_stable": stable, "regime_confidence": 0.7,
            "regime_type": rtype, "regime_type_confidence": conf, "duality_score": 0.5,
            "w3_w8_ratio": 1.1,
            "window_density_profile": {"w3": 0.7, "w8": 0.6, "w31": 0.1, "w64": 0.05},
            "skip_entropy_profile": {"consistent_with_known_skip": True},
            "dominant_offset_lag": {"confident": True, "dominant_lag": 43},
            "recommended_window_size": 8, "window_coherence_ceiling": None,
            "window_confidence": None}


def ctx_file(tag, **kw):
    p = os.path.join(scratch(f"ctx_{tag}"), "trse_context.json")
    write_json(p, ctx_dict(**kw))
    return p


# ─────────────────────────────────────────────────────────────────────────────
# Child: single-process path, through the BayesianOptimization wrapper (the seam)
# argv: ROOT src ctx cap(-|on|off)
# ─────────────────────────────────────────────────────────────────────────────
BAYES_CHILD = r'''
import contextlib, io, json, os, sys
root, src, ctx, cap = sys.argv[1:5]
sys.path.insert(0, src); sys.path.insert(1, root)
res = {}
try:
    import window_optimizer as wo
    import window_optimizer_bayesian as wob
    assert os.path.dirname(os.path.abspath(wob.__file__)) == src, wob.__file__
    b = wo.SearchBounds(); b.min_window_size, b.max_window_size = 6, 50
    s = wo.BayesianOptimization(n_initial=1, enable_pruning=False, n_parallel=1)
    if cap != "-":
        s._rule_a_cap = cap
    def f(config, optuna_trial=None):
        return wob.OptimizationResult(config=config, forward_count=1, reverse_count=1,
                                      bidirectional_count=1)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s.search(f, b, 1, wob.ResultScorer(), trse_context_file=ctx)
    rec = getattr(s.optuna_search, "_rule_a_cap_record", None)
    res = {"min": b.min_window_size, "max": b.max_window_size,
           "lines": [l for l in buf.getvalue().splitlines() if "[TRSE]" in l],
           "record": rec}
except BaseException as e:
    import traceback
    res = {"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
'''


def run_bayes(side, ctx, cap="-"):
    d = scratch(f"bayes_{side}")
    rc, res, so, se = child(BAYES_CHILD, [src_dir(side), ctx, cap], cwd=d)
    return need(res, rc, so, se, f"bayesian child ({side}, cap={cap})")


# ─────────────────────────────────────────────────────────────────────────────
# Child: partition path. The live statements of _partition_worker strictly after
# `_local_bounds = SearchBounds.from_config()` and before `def _local_test`, run in a FORK
# child with `rule_a_cap` bound as optimize_window binds it (the worker is a closure).
# argv: ROOT src ctx block_file cap
# ─────────────────────────────────────────────────────────────────────────────
PART_CHILD = r'''
import contextlib, io, json, os, sys
root, src, ctx, block_file, cap = sys.argv[1:6]
sys.path.insert(0, src); sys.path.insert(1, root)
res = {}
try:
    import window_optimizer_integration_final as integ
    from window_optimizer import SearchBounds
    blk = json.load(open(block_file))
    import multiprocessing as mp
    mpc = mp.get_context("fork")
    rd, wr = mpc.Pipe(duplex=False)
    def worker():
        try:
            b = SearchBounds(); b.min_window_size, b.max_window_size = 6, 50
            ns = dict(integ.__dict__)
            ns.update(trse_context_file=ctx, partition_idx=1, _local_bounds=b,
                      SearchBounds=SearchBounds, rule_a_cap=cap)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(blk, "<partition-block>", "exec"), ns)
            wr.send({"min": b.min_window_size, "max": b.max_window_size,
                     "lines": [l for l in buf.getvalue().splitlines() if "[TRSE]" in l]})
        except BaseException as e:
            import traceback
            wr.send({"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1200:]})
    p = mpc.Process(target=worker); p.start()
    res = rd.recv(); p.join(60)
except BaseException as e:
    import traceback
    res = {"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
'''


def partition_block(side):
    text = git_show("window_optimizer_integration_final.py") if side == "control" \
        else live("window_optimizer_integration_final.py")
    tree = ast.parse(text)
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_partition_worker"]
    if len(fns) != 1:
        raise Unavailable(f"{side}: _partition_worker found {len(fns)} times")
    for n in ast.walk(fns[0]):
        stmts = getattr(n, "body", None)
        if not isinstance(stmts, list):
            continue
        segs = [ast.get_source_segment(text, s) or "" for s in stmts]
        i0 = [i for i, s in enumerate(segs) if s.startswith("_local_bounds = SearchBounds")]
        i1 = [i for i, s in enumerate(stmts) if isinstance(s, ast.FunctionDef) and s.name == "_local_test"]
        if i0 and i1 and i1[0] > i0[0]:
            seg = stmts[i0[0] + 1:i1[0]]
            lines = text.splitlines(keepends=True)
            return textwrap.dedent("".join(lines[seg[0].lineno - 1:seg[-1].end_lineno]))
    raise Unavailable(f"{side}: anchors _local_bounds / def _local_test not found")


def run_part(side, ctx, cap):
    d = scratch(f"part_{side}")
    bf = os.path.join(d, "block.json")
    write_json(bf, partition_block(side))
    rc, res, so, se = child(PART_CHILD, [src_dir(side), ctx, bf, cap], cwd=d)
    return need(res, rc, so, se, f"partition child ({side}, cap={cap})")


# ═════════════════════════════════════════════════════════════════════════════
# Switch b gates
# ═════════════════════════════════════════════════════════════════════════════

def c_b0_validator():
    from utils.rule_a_cap import validate_rule_a_cap, RuleACapError
    assert validate_rule_a_cap(None) == "on" and validate_rule_a_cap("on") == "on"
    assert validate_rule_a_cap("off") == "off"
    for bad in (True, False, "", "OFF", "true", 0, 1, "of"):
        try:
            validate_rule_a_cap(bad)
        except RuleACapError:
            continue
        raise AssertionError(f"validate_rule_a_cap accepted {bad!r}")
    return "None/on -> on, off -> off; 8 other values refused"


def c_b1_bayesian_off():
    rows = []
    ctl = run_bayes("control", ctx_file("b1c"), cap="off")
    assert (ctl["min"], ctl["max"]) == (6, 32), f"control: Rule-A-true context not capped: {ctl}"
    # off: the Rule A text still runs (its ACTIVE line prints), then the ceiling is put back
    q = run_bayes("patched", ctx_file("b1p"), cap="off")
    assert (q["min"], q["max"]) == (6, 50), (f"--rule-a-cap off did not lift the cap in the "
                                             f"single-process path: [{q['min']},{q['max']}] {q['lines']}")
    assert any("Rule A ACTIVE" in l for l in q["lines"]), q["lines"]
    assert any("Rule A cap OFF" in l and "32 -> 50" in l for l in q["lines"]), q["lines"]
    assert q["record"] == {"setting": "off", "rule_a_narrowed": True, "ceiling_by_rule_a": 32,
                           "ceiling_applied": 50}, q["record"]
    rows.append("rule-A-true: 32 -> 50, recorded")
    # off with a context Rule A does not act on: bounds as with no Rule A, recorded not narrowed
    q2 = run_bayes("patched", ctx_file("b1n", rtype="long_persistence"), cap="off")
    assert (q2["min"], q2["max"]) == (6, 50), q2
    assert q2["record"]["rule_a_narrowed"] is False, q2["record"]
    rows.append("rule-A-false: 50, recorded not narrowed")
    return "; ".join(rows) + f"; CONTROL ignores the setting ([6,{ctl['max']}])"


def c_b2_partition_off():
    ctl = run_part("control", ctx_file("b2c"), "off")
    assert (ctl["min"], ctl["max"]) == (6, 32), f"control partition: {ctl}"
    q = run_part("patched", ctx_file("b2p"), "off")
    assert (q["min"], q["max"]) == (6, 50), (f"--rule-a-cap off did not lift the cap in the "
                                             f"partition path: [{q['min']},{q['max']}] {q['lines']}")
    assert any("[TRSE][P1] Rule A ACTIVE" in l for l in q["lines"]), q["lines"]
    assert any("[TRSE][P1] Rule A cap OFF" in l and "32 -> 50" in l for l in q["lines"]), q["lines"]
    q_on = run_part("patched", ctx_file("b2o"), "on")
    assert (q_on["min"], q_on["max"]) == (6, 32), f"partition 'on' not capped: {q_on}"
    return "partition off -> [6,50] with its own OFF line; on -> [6,32]; CONTROL [6,32] under off"


def c_b3_default_parity():
    """Default ('on', and the switch absent) is byte-identical to CONTROL in both paths
    (bounds and every [TRSE] line), and the presented search configuration digest is
    unchanged for absent / null / 'on'."""
    rows = 0
    for tag, kw in (("t", {}), ("f", {"rtype": "long_persistence"}), ("lowconf", {"conf": 0.5})):
        c = run_bayes("control", ctx_file(f"b3c{tag}", **kw))
        q = run_bayes("patched", ctx_file(f"b3p{tag}", **kw))
        assert (q["min"], q["max"], q["lines"]) == (c["min"], c["max"], c["lines"]), \
            f"bayesian default differs from CONTROL ({tag}):\n {q}\n {c}"
        assert q["record"] is None, f"default run recorded a cap setting: {q['record']}"
        cp = run_part("control", ctx_file(f"b3pc{tag}", **kw), "on")
        qp = run_part("patched", ctx_file(f"b3pp{tag}", **kw), "on")
        assert (qp["min"], qp["max"], qp["lines"]) == (cp["min"], cp["max"], cp["lines"]), \
            f"partition default differs from CONTROL ({tag}):\n {qp}\n {cp}"
        rows += 1
    # no context at all
    c = run_bayes("control", os.path.join(TMP, "no_such_ctx.json"))
    q = run_bayes("patched", os.path.join(TMP, "no_such_ctx.json"))
    assert (q["min"], q["max"], q["lines"]) == (c["min"], c["max"], c["lines"]), (q, c)
    # the search configuration digest
    old = load_control_module("utils/step1_search_ledger.py", "s1l_control")
    import utils.step1_search_ledger as new
    import window_optimizer as wo
    bounds = wo.load_search_bounds_from_config(os.path.join(ROOT, "distributed_config.json"))
    sess = wo.SearchBounds().session_options
    base = dict(read_json(os.path.join(ROOT, "agent_manifests", "window_optimizer.json"))["default_params"])
    want = old.presented_configuration(base, None, bounds, sess)
    for v in ("absent", None, "on"):
        fp = dict(base)
        if v != "absent":
            fp["rule_a_cap"] = v
        got = new.presented_configuration(fp, None, bounds, sess)
        assert got == want, f"presented configuration changed for rule_a_cap={v!r}"
    return (f"{rows} contexts + no context: bounds and [TRSE] lines equal CONTROL in both paths; "
            f"search digest {want['search_space_digest'][:12]} unchanged for absent/null/on")


def load_control_module(rel, name):
    d = scratch("ctlmod")
    p = os.path.join(d, os.path.basename(rel))
    with open(p, "w") as f:
        f.write(git_show(rel))
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m                       # dataclasses resolve their module here
    spec.loader.exec_module(m)
    return m


def c_b4_search_arms():
    import utils.step1_search_ledger as s1l
    from utils.rule_a_cap import search_mismatch
    import window_optimizer as wo
    bounds = wo.load_search_bounds_from_config(os.path.join(ROOT, "distributed_config.json"))
    sess = wo.SearchBounds().session_options
    base = dict(read_json(os.path.join(ROOT, "agent_manifests", "window_optimizer.json"))["default_params"])
    on = s1l.presented_configuration(dict(base), None, bounds, sess)
    off = s1l.presented_configuration(dict(base, rule_a_cap="off"), None, bounds, sess)
    assert off["search_space"].get("rule_a_cap") == "off", off["search_space"]
    assert "rule_a_cap" not in on["search_space"]
    assert off["search_space_digest"] != on["search_space_digest"], "cap-off search shares the digest"
    for bad in (True, "", "OFF"):
        try:
            s1l.presented_configuration(dict(base, rule_a_cap=bad), None, bounds, sess)
        except s1l.Step1SearchRefused:
            continue
        raise AssertionError(f"presented_configuration accepted rule_a_cap={bad!r}")
    assert search_mismatch({}, "on") is None and search_mismatch({"rule_a_cap": "off"}, "off") is None
    assert search_mismatch({}, "off") and search_mismatch({"rule_a_cap": "off"}, "on")
    assert search_mismatch({}, None) is None
    return "off opens its own search (key + digest); bad values refused; mismatch both ways refused"


# optimize_window reaches the search check with a stub search context; the next call after the
# check (_step1_skip_delivery_bounds_check) raises a sentinel, so nothing else runs.
OW_CHILD = r'''
import json, os, sys
from types import SimpleNamespace
root, src, space, cap = sys.argv[1:5]
sys.path.insert(0, src); sys.path.insert(1, root)
res = {}
try:
    import window_optimizer_integration_final as integ
    class Sentinel(Exception): pass
    rec = SimpleNamespace(search_space=json.loads(space), search_id="s-test")
    integ._step1_search_preflight = lambda **k: {"record": rec}
    def _stop(*a, **k): raise Sentinel("reached the call after the search check")
    integ._step1_skip_delivery_bounds_check = _stop
    integ.add_window_optimizer_to_coordinator()
    from coordinator import MultiGPUCoordinator
    fake = SimpleNamespace(deliver_skip_range=False)
    kw = {} if cap == "-" else {"rule_a_cap": cap}
    try:
        MultiGPUCoordinator.optimize_window(fake, dataset_path="x.json", step1_search_id="s-test", **kw)
        res = {"outcome": "returned"}
    except Sentinel:
        res = {"outcome": "passed_check"}
    except integ.Step1SearchPreflightError as e:
        res = {"outcome": "refused", "msg": str(e)}
    except TypeError as e:
        res = {"outcome": "typeerror", "msg": str(e)}
    except ValueError as e:                     # utils.rule_a_cap.RuleACapError
        res = {"outcome": "refused_value", "msg": f"{type(e).__name__}: {e}"}
except BaseException as e:
    import traceback
    res = {"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
'''


def c_b5_child_search_check():
    def go(side, space, cap):
        d = scratch(f"ow_{side}")
        rc, res, so, se = child(OW_CHILD, [src_dir(side), json.dumps(space), cap], cwd=d)
        return need(res, rc, so, se, f"optimize_window child ({side})")
    r = go("patched", {}, "off")
    assert r["outcome"] == "refused" and "rule_a_cap" in r["msg"], r
    r = go("patched", {"rule_a_cap": "off"}, "on")
    assert r["outcome"] == "refused" and "cap off" in r["msg"], r
    r = go("patched", {"rule_a_cap": "off"}, "-")
    assert r["outcome"] == "refused", f"default run added trials to a cap-off search: {r}"
    for space, cap in (({"rule_a_cap": "off"}, "off"), ({}, "-"), ({}, "on")):
        r = go("patched", space, cap)
        assert r["outcome"] == "passed_check", (space, cap, r)
    r = go("patched", {}, "bogus")
    assert r["outcome"] == "refused_value" and "RuleACapError" in r["msg"], \
        f"optimize_window accepted rule_a_cap='bogus': {r}"
    c = go("control", {}, "off")
    return (f"optimize_window refuses both mismatches before any study; matches pass; "
            f"CONTROL with rule_a_cap='off': {c['outcome']}")


# window_optimizer.main() up to run_bayesian_optimization, with the execution set, the
# dataset gate and run_bayesian_optimization stubbed (the stub records its kwargs and exits).
CLI_CHILD = r'''
import json, os, sys
from types import SimpleNamespace
root, src, ds, extra = sys.argv[1:5]
sys.path.insert(0, src); sys.path.insert(1, root)
res = {}
try:
    import execution_set as xs
    xs.resolve_execution_set = lambda **k: SimpleNamespace()
    xs.freeze_execution_set = lambda x: SimpleNamespace(remote_execution=False, describe=lambda: "stub")
    from miner import dataset_authority as da
    da.run_start_dataset_gate = lambda p, **k: SimpleNamespace(path=os.path.abspath(p), describe=lambda: "stub")
    import window_optimizer as wo
    seen = {}
    class Done(Exception): pass
    def _rbo(**kw):
        seen.update({k: v for k, v in kw.items() if isinstance(v, (str, int, float, bool, type(None)))})
        raise Done()
    wo.run_bayesian_optimization = _rbo
    sys.argv = ["window_optimizer.py", "--lottery-file", ds, "--strategy", "bayesian",
                "--trials", "1"] + json.loads(extra)
    try:
        wo.main()
        res = {"outcome": "returned"}
    except Done:
        res = {"outcome": "called", "rule_a_cap": seen.get("rule_a_cap", "<absent>")}
    except SystemExit as e:
        res = {"outcome": "exit", "code": e.code}
except BaseException as e:
    import traceback
    res = {"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
'''


def c_b6_cli():
    def go(side, extra):
        d = scratch(f"cli_{side}")
        rc, res, so, se = child(CLI_CHILD, [src_dir(side), DS_A, json.dumps(extra)], cwd=d)
        return need(res, rc, so, se, f"CLI child ({side} {extra})"), se
    r, _ = go("patched", [])
    assert r == {"outcome": "called", "rule_a_cap": "on"}, f"default: {r}"
    r, _ = go("patched", ["--rule-a-cap", "off"])
    assert r == {"outcome": "called", "rule_a_cap": "off"}, f"off: {r}"
    r, se = go("patched", ["--rule-a-cap", "bogus"])
    assert r["outcome"] == "exit" and r["code"] == 2 and "invalid choice" in se, (r, se[-300:])
    r, se = go("patched", ["--rule-a-cap", "off", "--config-file", "x.json"])
    assert r["outcome"] == "exit" and r["code"] == 2 and "--config-file route" in se, (r, se[-300:])
    c, se = go("control", ["--rule-a-cap", "off"])
    assert c["outcome"] == "exit" and "unrecognized arguments" in se, (c, se[-200:])
    return ("default reaches run_bayesian_optimization with 'on', --rule-a-cap off with 'off'; "
            "bad value and --config-file refused rc 2; CONTROL: unrecognized argument")


def _guarded_by_off(fn_node, text, target):
    """Assignments whose target unparses to `target`: how many sit inside an
    `if rule_a_cap == 'off':` body, and how many there are in all."""
    def is_t(s):
        return isinstance(s, ast.Assign) and any(ast.unparse(t) == target for t in s.targets)
    total = sum(1 for s in ast.walk(fn_node) if is_t(s))
    found = 0
    for n in ast.walk(fn_node):
        if isinstance(n, ast.If) and ast.unparse(n.test) == "rule_a_cap == 'off'":
            found += sum(1 for s in ast.walk(n) if is_t(s))
    return found, total


def c_b7_hop_wiring():
    """TEXT gate (weaker than a run; the full optimize_window run needs a fleet). The hops a
    cheap run cannot reach: optimize_window sets the strategy seam and the results record
    ONLY under `rule_a_cap == 'off'`; run_bayesian_optimization passes rule_a_cap to
    optimize_window only through the off-only dict and records optimal_config only when off."""
    text = live("window_optimizer_integration_final.py")
    tree = ast.parse(text)
    ow = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "optimize_window"
          and "screen_config" in [a.arg for a in n.args.args]]   # not the thin wrapper
    assert len(ow) == 1, len(ow)
    assert [a.arg for a in ow[0].args.args][-1] == "rule_a_cap" and \
        ast.literal_eval(ow[0].args.defaults[-1]) == "on", "optimize_window(rule_a_cap='on') missing"
    for tgt, want in (("strategy._rule_a_cap", 1), ("results['rule_a_cap']", 2)):
        g, t = _guarded_by_off(ow[0], text, tgt)
        assert g == t == want, f"{tgt!r}: {g} guarded of {t} (want {want})"
    wtext = live("window_optimizer.py")
    wtree = ast.parse(wtext)
    rbo = [n for n in ast.walk(wtree) if isinstance(n, ast.FunctionDef) and n.name == "run_bayesian_optimization"]
    assert len(rbo) == 1
    g, t = _guarded_by_off(rbo[0], wtext, "optimal_config['rule_a_cap']")
    assert g == t == 1, f"optimal_config record: {g} guarded of {t}"
    calls = [n for n in ast.walk(rbo[0]) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "optimize_window"]
    assert len(calls) == 1
    kws = [ast.unparse(k) for k in calls[0].keywords]
    assert not any(k.startswith("rule_a_cap=") for k in kws), "rule_a_cap passed unconditionally"
    assert "**{'rule_a_cap': 'off'} if rule_a_cap == 'off' else {}" in kws, kws[-3:]
    return "seam, results record (2 paths) and optimal_config record all off-only; hop 2 off-only dict"


# ═════════════════════════════════════════════════════════════════════════════
# Switch a gates
# ═════════════════════════════════════════════════════════════════════════════

FORCE_FRAGMENT = {"force": False}       # the owner-landed trse.json default_params addition


def watcher_root(with_force_key):
    d = scratch("watcher_root")
    os.makedirs(os.path.join(d, "agent_manifests"))
    m = read_json(os.path.join(ROOT, "agent_manifests", "trse.json"))
    if with_force_key:
        m["default_params"].update(FORCE_FRAGMENT)
    else:                                       # today's manifest, before or after landing
        m["default_params"].pop("force", None)
    write_json(os.path.join(d, "agent_manifests", "trse.json"), m)
    return d


def c_a0_validator_and_action():
    from agents.watcher_regime_step0 import (validate_regime_step0, RegimeStep0Error,
                                             FULL_PIPELINE_ACTION, REGIME_STEP0_DEFAULT)
    from chapter_13_triggers import TriggerAction
    assert FULL_PIPELINE_ACTION == TriggerAction.FULL_PIPELINE.value
    assert REGIME_STEP0_DEFAULT == "off" and validate_regime_step0(None) == "off"
    assert validate_regime_step0("on") == "on"
    for bad in (True, "", "ON", 1):
        try:
            validate_regime_step0(bad)
        except RegimeStep0Error:
            continue
        raise AssertionError(f"accepted {bad!r}")
    import argparse
    from agents.watcher_regime_step0 import add_regime_step0_argument
    p = argparse.ArgumentParser()
    add_regime_step0_argument(p)
    assert p.parse_args([]).regime_step0 == "off"
    assert p.parse_args(["--regime-step0", "on"]).regime_step0 == "on"
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            p.parse_args(["--regime-step0", "yes"])
            raise AssertionError("argparse accepted --regime-step0 yes")
        except SystemExit as e:
            assert e.code == 2
    return "action constant = TriggerAction.FULL_PIPELINE.value; default off; bad values refused"


def c_a1_off_identity():
    from agents.watcher_regime_step0 import plan_regime_steps
    from chapter_13_triggers import TriggerAction
    md = os.path.join(watcher_root(True), "agent_manifests")
    for action, steps in ((TriggerAction.FULL_PIPELINE, [1, 2, 3, 4, 5, 6]),
                          (TriggerAction.LEARNING_LOOP, [3, 5, 6]),
                          (TriggerAction.STEP_6_ONLY, [6]), (None, [6])):
        for setting in ("off", None):
            r = plan_regime_steps(steps, action=action, regime_step0=setting, manifests_dir=md)
            assert r["steps"] == steps and r["force_steps"] == set() and r["step_params"] == {}, \
                (action, setting, r)
            assert r["record"]["applied"] is False
    return "off (and absent): every action's steps, force set and params unchanged"


def c_a2_on_regime_only():
    from agents.watcher_regime_step0 import plan_regime_steps
    from chapter_13_triggers import TriggerAction
    md = os.path.join(watcher_root(True), "agent_manifests")
    r = plan_regime_steps([1, 2, 3, 4, 5, 6], action=TriggerAction.FULL_PIPELINE,
                          regime_step0="on", manifests_dir=md)
    assert r["steps"] == [0, 1, 2, 3, 4, 5, 6], r
    assert r["force_steps"] == {0} and r["step_params"] == {0: {"force": True}}, r
    assert r["record"]["applied"] is True
    r = plan_regime_steps([0, 1, 2, 3, 4, 5, 6], action="full_pipeline", regime_step0="on",
                          manifests_dir=md)
    assert r["steps"].count(0) == 1, r
    for action, steps in ((TriggerAction.LEARNING_LOOP, [3, 5, 6]),
                          (TriggerAction.STEP_6_ONLY, [6]), ("learning_loop", [3, 5, 6])):
        r = plan_regime_steps(steps, action=action, regime_step0="on", manifests_dir=md)
        assert r["steps"] == steps and r["force_steps"] == set() and r["step_params"] == {}, (action, r)
    return "on: FULL_PIPELINE -> [0..6], force {0}, Step 0 params {force: True}; 0 not doubled; [6] and [3,5,6] unchanged"


def c_a3_fail_closed_without_key():
    from agents.watcher_regime_step0 import plan_regime_steps, RegimeStep0Error
    md = os.path.join(watcher_root(False), "agent_manifests")
    try:
        plan_regime_steps([1, 2, 3, 4, 5, 6], action="full_pipeline", regime_step0="on",
                          manifests_dir=md)
    except RegimeStep0Error as e:
        assert "force" in str(e)
        # off still works on the same manifest
        plan_regime_steps([1, 2, 3, 4, 5, 6], action="full_pipeline", regime_step0="off",
                          manifests_dir=md)
        return "on refused when trse.json default_params has no 'force' (today's manifest)"
    raise AssertionError("on accepted a Step 0 manifest that cannot pass --force")


WATCH_CHILD = r'''
import contextlib, io, json, os, sys
from types import SimpleNamespace
root, troot, freeze, params, force_steps = sys.argv[1:6]
sys.path.insert(0, root)
res = {}
try:
    import agents.watcher_agent as W
    from miner import dataset_authority as da
    W.REPO_ROOT = troot
    da.freeze_for_run(freeze, run_label="step0_switch_test")
    da.load_provisioning_nodes = lambda *a, **k: None
    da.resolve_absent_fleet_status = lambda *a, **k: "UNAVAILABLE"
    da.write_run_provenance = lambda *a, **k: os.path.join(troot, "prov.json")
    md = os.path.join(troot, "agent_manifests")
    cfg = W.WatcherConfig(use_llm=False, manifests_dir=md,
                          history_file=os.path.join(troot, "wh.json"),
                          log_file=os.path.join(troot, "wd.jsonl"),
                          pid_file=os.path.join(troot, "w.pid"),
                          daemon_state_file=os.path.join(troot, "ds.json"),
                          pending_approval_file=os.path.join(troot, "pa.json"),
                          halt_file=os.path.join(troot, "halt"),
                          force_steps=set(json.loads(force_steps)))
    agent = W.WatcherAgent(cfg)
    agent.llm_lifecycle = None; agent.llm_router = None
    agent._ensure_execution_set = lambda p=None: None
    agent._run_preflight_check = lambda s: (True, "stub preflight")
    agent._run_post_step_cleanup = lambda s: None
    agent._find_results = lambda s: None
    calls = []
    def _stream(cmd, step, timeout_seconds):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    agent._run_step_streaming = _stream
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = agent.run_step(0, json.loads(params) or None)
    res = {"calls": calls, "result": {k: v for k, v in (r or {}).items()
                                      if isinstance(v, (str, int, float, bool, type(None)))}}
except BaseException as e:
    import traceback
    res = {"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-2000:]}
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
'''


def run_step0(argv, cwd):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([PY, os.path.join(ROOT, "trse_step0.py")] + list(argv), cwd=cwd, env=env,
                       capture_output=True, text=True, timeout=240)
    return r.returncode, r.stdout, r.stderr


def fresh_root(with_force_key):
    """A WATCHER root whose trse_context.json was written by the REAL Step 0 on DS_A with
    the manifest's params, then made old (fresh by identity, old by mtime)."""
    t = watcher_root(with_force_key)
    out_p = os.path.join(t, "trse_context.json")
    rc, so, se = run_step0(["--lottery-data", DS_A, "--output", out_p, "--k-clusters", "5",
                            "--recommended-window-size", "8", "--force", "--quiet"], t)
    if rc != 0:
        raise Unavailable(f"real Step 0 could not make the prior context: {se.strip()[-300:]}")
    old = time.time() - 86400 * 9000
    os.utime(out_p, (old, old))
    return t, out_p


def drive(troot, regime_step0):
    """WATCHER run_step(0) the way lane A's route calls it with the hook's output."""
    from agents.watcher_regime_step0 import plan_regime_steps
    plan = plan_regime_steps([1, 2, 3, 4, 5, 6], action="full_pipeline",
                             regime_step0=regime_step0,
                             manifests_dir=os.path.join(troot, "agent_manifests"))
    params = plan["step_params"].get(0, {})
    rc, res, so, se = child(WATCH_CHILD, [troot, DS_A, json.dumps(params),
                                          json.dumps(sorted(plan["force_steps"]))], cwd=troot)
    return plan, need(res, rc, so, se, "WATCHER child")


def listing(d):
    out_ = {}
    for base, _dirs, files in os.walk(d):
        for f in files:
            p = os.path.join(base, f)
            out_[os.path.relpath(p, d)] = (os.stat(p).st_mtime_ns, sha256_path(p))
    return out_


def c_a4_watcher_dispatch_forced():
    t, _ = fresh_root(True)
    plan_off, r_off = drive(t, "off")
    assert 0 not in plan_off["steps"]
    # today's default on a fresh context: WATCHER skips Step 0, nothing dispatched
    assert r_off["calls"] == [] and r_off["result"].get("skipped") is True, r_off
    plan_on, r_on = drive(t, "on")
    assert plan_on["steps"][0] == 0
    assert len(r_on["calls"]) == 1, f"forced Step 0 not dispatched once: {r_on}"
    cmd = r_on["calls"][0]
    assert cmd[1].endswith("trse_step0.py") and "--force" in cmd, cmd
    return "fresh prior context: off -> skipped, no dispatch; on -> one dispatch with --force"


def c_a5_real_recompute():
    """The argv WATCHER builds under `on` runs the REAL trse_step0.py and recomputes; the argv
    of `--force-step 0` alone (WATCHER forced, no --force) is skipped by Step 0's own check."""
    from agents.watcher_regime_step0 import step0_snapshot, step0_handoff
    t, ctxp = fresh_root(True)
    _, r_on = drive(t, "on")
    cmd = r_on["calls"][0]
    # the --force-step-0-only argv: same command without --force (what WATCHER sends with
    # force_steps={0} and no force param; checked equal below)
    rc0, res0, so0, se0 = child(WATCH_CHILD, [t, DS_A, json.dumps({}), json.dumps([0])], cwd=t)
    r_fs = need(res0, rc0, so0, se0, "WATCHER child (force-step only)")
    cmd_fs = r_fs["calls"][0]
    assert cmd_fs == [a for a in cmd if a != "--force"], (cmd_fs, cmd)
    before = step0_snapshot(ctxp)
    time.sleep(1.1)                                      # generated_utc has 1 s resolution or better
    rc, so, se = run_step0(cmd_fs[2:], t)
    h0 = step0_handoff(before, ctxp)
    assert rc == 0 and "Context is fresh" in so, (rc, so[-300:])
    assert h0["recomputed"] is False and h0["after"]["sha256"] == before["sha256"], h0
    rc, so, se = run_step0(cmd[2:], t)
    h1 = step0_handoff(before, ctxp)
    assert rc == 0 and "Context is fresh" not in so, (rc, so[-300:], se[-300:])
    assert h1["recomputed"] is True, h1
    a, b = h1["after"]["context_identity"], before["context_identity"]
    assert a["dataset"] == b["dataset"] and a["params"] == b["params"], "recomputed on other inputs"
    return ("force-step-0-only argv: real Step 0 prints 'Context is fresh', file unchanged, "
            "handoff recomputed=False; switch-a argv (--force): real Step 0 recomputes, new "
            "generated_utc, same dataset and params, handoff recomputed=True")


def c_a6_write_set():
    """What a forced Step 0 writes, against today's default path: on a fresh context the
    default writes nothing; forced writes only what a stale default run writes."""
    t1, _ = fresh_root(True)
    before = listing(t1)
    rc, so, se = run_step0(["--lottery-data", DS_A, "--output", os.path.join(t1, "trse_context.json"),
                            "--k-clusters", "5", "--recommended-window-size", "8"], t1)
    assert rc == 0 and "Context is fresh" in so
    assert listing(t1) == before, "default Step 0 on a fresh context wrote something"
    rc, so, se = run_step0(["--lottery-data", DS_A, "--output", os.path.join(t1, "trse_context.json"),
                            "--k-clusters", "5", "--recommended-window-size", "8", "--force"], t1)
    after = listing(t1)
    forced = sorted(k for k in after if after[k] != before.get(k))
    # today's default path on a STALE context (identity of the same inputs removed)
    t2, ctx2 = fresh_root(True)
    c = read_json(ctx2)
    c.pop("context_identity", None)
    write_json(ctx2, c)
    b2 = listing(t2)
    rc, so, se = run_step0(["--lottery-data", DS_A, "--output", ctx2,
                            "--k-clusters", "5", "--recommended-window-size", "8"], t2)
    a2 = listing(t2)
    stale = sorted(k for k in a2 if a2[k] != b2.get(k))
    assert set(forced) <= set(stale) | {"trse_context.json"}, (forced, stale)
    return f"fresh+default writes nothing; forced writes {forced}; stale+default writes {stale}"


# ═════════════════════════════════════════════════════════════════════════════

def snapshot_repo():
    r = subprocess.run(["git", "status", "--porcelain", "--ignored"], cwd=ROOT,
                       capture_output=True, text=True)
    return set(r.stdout.splitlines())


GATES = [
    ("C-B0 rule_a_cap validator", c_b0_validator),
    ("C-B1 off lifts the cap, single-process path (wrapper seam), recorded", c_b1_bayesian_off),
    ("C-B2 off lifts the cap, partition path (fork child)", c_b2_partition_off),
    ("C-B3 default byte-identical to CONTROL (both paths, search digest)", c_b3_default_parity),
    ("C-B4 off opens its own search; bad values refused", c_b4_search_arms),
    ("C-B5 optimize_window refuses the other arm's search", c_b5_child_search_check),
    ("C-B6 CLI --rule-a-cap reaches run_bayesian_optimization", c_b6_cli),
    ("C-B7 off-only hops (TEXT gate: seam, records, hop 2)", c_b7_hop_wiring),
    ("C-A0 regime_step0 validator, argparse, action constant", c_a0_validator_and_action),
    ("C-A1 off is the identity for every action", c_a1_off_identity),
    ("C-A2 on: Step 0 in front of FULL_PIPELINE only, forced", c_a2_on_regime_only),
    ("C-A3 on refuses without trse.json force key", c_a3_fail_closed_without_key),
    ("C-A4 WATCHER dispatches forced Step 0 with --force", c_a4_watcher_dispatch_forced),
    ("C-A5 real Step 0 recomputes under on; force-step alone does not", c_a5_real_recompute),
    ("C-A6 forced Step 0 write set vs today's default", c_a6_write_set),
]


def main():
    only = set(sys.argv[1:])
    out(f"Step 0 switches (item 6 lane C) — ROOT={ROOT} CONTROL={CONTROL} TMP={TMP}")
    before = snapshot_repo()
    for name, fn in GATES:
        if only and name.split()[0] not in only:
            continue
        run_gate(name, fn)
    leaked = sorted(snapshot_repo() - before)
    if leaked:
        record("HYGIENE repo unchanged", "FAIL", f"new: {leaked[:10]}")
    else:
        record("HYGIENE repo unchanged", "PASS", "git status --porcelain --ignored equal")
    if os.environ.get("KEEP_TMP") != "1":
        shutil.rmtree(TMP, ignore_errors=True)
    ok = RESULTS and all(v == "PASS" for _, v, _ in RESULTS)
    n_fail = sum(v != "PASS" for _, v, _ in RESULTS)
    out(f"{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    out("COMPLETION SENTINEL: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
