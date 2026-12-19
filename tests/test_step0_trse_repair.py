#!/usr/bin/env python3
"""Step 0 (TRSE) repair — F1, F2, F3, identity block, write-back logger. Gates G1..G10 + parity.

Design: ~/tfm_worktrees/_review/step0_design_v1.md sections 3, 4, 5 (owner: design as written,
F2-A + F3-A, history keeps the 50 cap, behaviour unchanged, Rule A byte-identical, no hit-rate
test). Report: docs/drafts/step0_repair_v1/READY_STEP0_TESTS_20261128.md.

Run (VM 101, ~/venvs/torch, CPU only, about one minute):
    CUDA_VISIBLE_DEVICES="" python3 -u tests/test_step0_trse_repair.py

Safety. No GPU, no fleet, no ssh, no pipeline, no WATCHER run: WatcherAgent.run_step is driven
with the step runner, the preflight, the execution-set resolver, the fleet lookup and the
provenance writer stubbed, so no subprocess is launched by WATCHER. Every dataset is synthetic
(random digits, made here, never printed). Every file is written under one temp directory.
Each Step 1 / Optuna child imports copies of the window optimizer modules from a temp source
dir, so its Optuna study lands in that temp dir, not in the repo. The suite checks that the
repo tree (git status --porcelain --ignored) is the same before and after.

Control. The behaviour of the code at BASE (5c0e8d2) is taken by loading the BASE versions of
the files with `git show` into a temp dir and running them on the same inputs. No expected
value is hand-copied.

Output: one line per gate, then `COMPLETION SENTINEL: PASS` only if every gate passed.
A gate that cannot get its observer is ERROR, never PASS.
"""

import ast
import contextlib
import hashlib
import importlib
import inspect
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
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
BASE = "5c0e8d2"
PY = sys.executable
MAIN_TREE = "/home/michael/distributed_prng_analysis"   # observed read-only, never written

RESULTS = []
TMP = os.path.realpath(tempfile.mkdtemp(prefix="step0_trse_repair_"))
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


# ─────────────────────────────────────────────────────────────────────────────
# Sources: BASE (control) and live (patched), each copied into a temp src dir
# ─────────────────────────────────────────────────────────────────────────────

SRC_FILES = ("window_optimizer.py", "window_optimizer_bayesian.py",
             "window_optimizer_integration_final.py", "trse_step0.py")


def git_show(path):
    r = subprocess.run(["git", "show", f"{BASE}:{path}"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise Unavailable(f"git show {BASE}:{path}: {r.stderr.strip()[:200]}")
    return r.stdout


def live(path):
    with open(os.path.join(ROOT, path)) as f:
        return f.read()


_SRC_DIRS = {}


def src_dir(side):
    """'control' -> BASE copies; 'patched' -> live copies (+ trse_context_io.py if present)."""
    if side in _SRC_DIRS:
        return _SRC_DIRS[side]
    d = os.path.join(TMP, f"src_{side}")
    os.makedirs(os.path.join(d, "optuna_studies"))
    for rel in SRC_FILES:
        text = git_show(rel) if side == "control" else live(rel)
        with open(os.path.join(d, rel), "w") as f:
            f.write(text)
    if side == "patched" and os.path.exists(os.path.join(ROOT, "trse_context_io.py")):
        shutil.copy(os.path.join(ROOT, "trse_context_io.py"), d)
    _SRC_DIRS[side] = d
    return d


def tcio():
    """The new shared module (design 3.2). ImportError here is the expected red on BASE."""
    return importlib.import_module("trse_context_io")


# ─────────────────────────────────────────────────────────────────────────────
# Child runner: every Step 0 / Step 1 / WATCHER drive runs in its own process
# ─────────────────────────────────────────────────────────────────────────────

def child(code, args, cwd, timeout=240):
    path = os.path.join(TMP, f"child_{abs(hash(code)) % 10**8}.py")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(code)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               PYTHONHASHSEED="0")
    r = subprocess.run([PY, path, ROOT] + [str(a) for a in args], cwd=cwd, env=env,
                       capture_output=True, text=True, timeout=timeout)
    res = None
    for ln in r.stdout.splitlines():
        if ln.startswith("RESULT "):
            res = json.loads(ln[7:])
    return r.returncode, res, r.stdout, r.stderr


def need(res, rc, stdout, stderr, what):
    if res is None:
        tail = (stderr or stdout).strip().splitlines()[-3:]
        raise AssertionError(f"{what}: child gave no RESULT (rc={rc}); last stderr: {tail}")
    if res.get("exc"):
        raise AssertionError(f"{what}: {res['exc']}")
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic fixtures (random digits; never printed)
# ─────────────────────────────────────────────────────────────────────────────

def make_draws(seed, n=1200):
    import datetime
    import random
    rs = random.Random(seed)
    d0 = datetime.date(2001, 1, 1)
    return [{"date": (d0 + datetime.timedelta(days=i // 2)).isoformat(),
             "session": "midday" if i % 2 == 0 else "evening",
             "draw": rs.randrange(1000)} for i in range(n)]


def sha256_path(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def write_version_file(dirpath, records, stamp):
    blob = json.dumps(records).encode()
    sha = hashlib.sha256(blob).hexdigest()
    p = os.path.join(dirpath, f"daily3-{stamp}Z-{sha[:12]}.json")
    with open(p, "wb") as f:
        f.write(blob)
    return p


DATA = os.path.join(TMP, "data")
os.makedirs(DATA)
REC_A = make_draws(7)
REC_B = make_draws(8)                 # same length, same dates, other digits
DS_A = write_version_file(DATA, REC_A, "20261128T000000000000")
DS_B = write_version_file(DATA, REC_B, "20261128T000000000001")
ALIAS_DIR = os.path.join(DATA, "alias")
os.makedirs(ALIAS_DIR)
ALIAS_A = os.path.join(ALIAS_DIR, "daily3.json")
shutil.copy(DS_A, ALIAS_A)
# make the dataset files old, as the live version file is older than nothing in particular
for _p in (DS_A, DS_B, ALIAS_A):
    os.utime(_p, (time.time() - 86400 * 30, time.time() - 86400 * 30))


def legacy_entries(n, tag="legacy"):
    return [{"window_size": 6 + i % 20, "offset": i, "skip_min": 0, "skip_max": 20 + i,
             "bidirectional_survivors": 100 + i, "optimization_score": float(100 + i),
             "regime_at_time": 0, "regime_type": "short_persistence", "regime_stable": True,
             "timestamp": f"2026-03-{14 + i // 24:02d}T{i % 24:02d}:13:50.{i:06d}",
             "_fixture": tag}
            for i in range(n)]


def ctx_dict(version="1.15.1", rtype="short_persistence", conf=0.83, stable=True, n=1200,
             confirmed=None, identity=None, ts="2026-11-28T00:00:00+00:00"):
    c = {"trse_version": version, "timestamp": ts, "elapsed_seconds": 1.0, "n_draws": n,
         "k_clusters": 5, "current_regime": 2, "regime_age": 4, "regime_stable": stable,
         "regime_confidence": 0.7, "regime_type": rtype, "regime_type_confidence": conf,
         "duality_score": 0.5, "w3_w8_ratio": 1.1,
         "window_density_profile": {"w3": 0.7, "w8": 0.6, "w31": 0.1, "w64": 0.05},
         "skip_entropy_profile": {"consistent_with_known_skip": True},
         "dominant_offset_lag": {"confident": True, "dominant_lag": 43},
         "recommended_window_size": 8, "window_coherence_ceiling": None, "window_confidence": None}
    if confirmed is not None:
        c["confirmed_windows"] = confirmed
    if identity is not None:
        c["context_identity"] = identity
    return c


def identity_for(ds_path, k=5, rws=8, ts="2026-11-28T00:00:00+00:00"):
    m = tcio()
    return m.build_context_identity(m.dataset_identity(ds_path), k, rws, "1.15.1", ts)


def write_json(p, obj):
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)


def read_json(p):
    with open(p) as f:
        return json.load(f)


def ctx_file(dirpath, name="trse_context.json", **kw):
    p = os.path.join(dirpath, name)
    write_json(p, ctx_dict(**kw))
    return p


# ─────────────────────────────────────────────────────────────────────────────
# Child programs
# ─────────────────────────────────────────────────────────────────────────────

# Bayesian Rule A path: OptunaBayesianSearch.search with a stub objective. argv:
# ROOT src_dir ctx_path freeze_path(or '-') wrap_loader(0/1)
BAYES_CHILD = r'''
import contextlib, io, json, os, sys
root, src, ctx, freeze, wrap = sys.argv[1:6]
ctx = "" if ctx == "-empty-" else ctx
sys.path.insert(0, src); sys.path.insert(1, root)
res = {}
try:
    fzinfo = None
    if freeze.startswith("gate:"):
        # the freeze exactly as WATCHER's Step 1 child makes it: window_optimizer.py calls
        # dataset_authority.run_start_dataset_gate on the version path WATCHER handed it
        import inspect as _insp
        from miner import dataset_authority as da
        _sig = _insp.signature(da.run_start_dataset_gate).parameters
        for _k in ("run_label", "remote_execution", "provisioning_manifest", "write_provenance"):
            assert _k in _sig, "run_start_dataset_gate has no " + _k
        _fz = da.run_start_dataset_gate(freeze[5:], run_label="step0_repair_child",
                                        remote_execution=False, write_provenance=False,
                                        provisioning_manifest=os.path.join(os.getcwd(), "no_prov.json"))
        fzinfo = {"resolution_source": _fz.resolution_source, "last_draw": _fz.last_draw,
                  "path": _fz.path, "record_count": _fz.record_count}
    elif freeze != "-":
        from miner import dataset_authority as da
        da.freeze_for_run(freeze, run_label="step0_repair_test")
    calls = []
    if wrap == "1":
        import trse_context_io as T
        _orig = T.load_accepted_context
        def _w(*a, **k):
            calls.append(list(a) + sorted(k)); return _orig(*a, **k)
        T.load_accepted_context = _w
    import window_optimizer_bayesian as wob
    from window_optimizer import SearchBounds
    b = SearchBounds(); b.min_window_size, b.max_window_size = 6, 50
    s = wob.OptunaBayesianSearch(n_startup_trials=1, seed=3)
    def f(config, optuna_trial=None):
        return wob.OptimizationResult(config=config, forward_count=1, reverse_count=1,
                                      bidirectional_count=1)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s.search(f, b, 1, wob.ResultScorer(), trse_context_file=ctx)
    res = {"min": b.min_window_size, "max": b.max_window_size,
           "lines": [l for l in buf.getvalue().splitlines() if "[TRSE]" in l],
           "wob_file": wob.__file__, "loader_calls": len(calls), "freeze": fzinfo}
except BaseException as e:
    import traceback
    res = {"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
'''

# Partition Rule A path: the live block of _partition_worker between
# `_local_bounds = SearchBounds.from_config()` and `_tctr = {'n': 0}`, executed in a FORK
# child of a parent that froze the dataset (as Step 1 does before n_parallel dispatch).
# argv: ROOT src_dir ctx_path freeze_path(or '-') block_file wrap_loader(0/1)
PART_CHILD = r'''
import contextlib, io, json, os, sys
root, src, ctx, freeze, block_file, wrap = sys.argv[1:7]
ctx = "" if ctx == "-empty-" else ctx
sys.path.insert(0, src); sys.path.insert(1, root)
res = {}
try:
    fzinfo = None
    if freeze.startswith("gate:"):
        # the freeze exactly as WATCHER's Step 1 child makes it: window_optimizer.py calls
        # dataset_authority.run_start_dataset_gate on the version path WATCHER handed it
        import inspect as _insp
        from miner import dataset_authority as da
        _sig = _insp.signature(da.run_start_dataset_gate).parameters
        for _k in ("run_label", "remote_execution", "provisioning_manifest", "write_provenance"):
            assert _k in _sig, "run_start_dataset_gate has no " + _k
        _fz = da.run_start_dataset_gate(freeze[5:], run_label="step0_repair_child",
                                        remote_execution=False, write_provenance=False,
                                        provisioning_manifest=os.path.join(os.getcwd(), "no_prov.json"))
        fzinfo = {"resolution_source": _fz.resolution_source, "last_draw": _fz.last_draw,
                  "path": _fz.path, "record_count": _fz.record_count}
    elif freeze != "-":
        from miner import dataset_authority as da
        da.freeze_for_run(freeze, run_label="step0_repair_test")
    calls = []
    if wrap == "1":
        import trse_context_io as T
        _orig = T.load_accepted_context
        def _w(*a, **k):
            calls.append(1); return _orig(*a, **k)
        T.load_accepted_context = _w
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
            for imp in blk["imports"]:
                exec(compile(imp, "<partition-import>", "exec"), ns)
            ns.update(trse_context_file=ctx, partition_idx=1, _local_bounds=b, SearchBounds=SearchBounds)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(blk["block"], "<partition-ruleA>", "exec"), ns)
            try:
                from miner import dataset_authority as da2
                fz = da2.get_frozen_dataset() is not None
            except Exception:
                fz = None
            wr.send({"min": b.min_window_size, "max": b.max_window_size,
                     "lines": [l for l in buf.getvalue().splitlines() if "[TRSE]" in l],
                     "child_pid": os.getpid(), "child_sees_freeze": fz,
                     "loader_calls": len(calls)})
        except BaseException as e:
            wr.send({"exc": f"{type(e).__name__}: {e}"})
    p = mpc.Process(target=worker); p.start()
    res = rd.recv(); p.join(60)
    res["parent_pid"] = os.getpid(); res["freeze"] = fzinfo
except BaseException as e:
    import traceback
    res = {"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
'''

# Step 1 write-back: the LIVE run_bayesian_optimization with only the coordinator faked.
# argv: ROOT src_dir lottery_file ctx_path out_config bidi_count
WB_CHILD = r'''
import contextlib, io, json, os, sys
root, src, lottery, ctx, outcfg, bidi = sys.argv[1:7]
sys.path.insert(0, src); sys.path.insert(1, root)
res = {}
buf = io.StringIO()
try:
    import database_system
    class _NoDB:
        def __init__(self, *a, **k): raise RuntimeError("test: DB disabled")
    database_system.DistributedPRNGDatabase = _NoDB
    import window_optimizer as wo
    import window_optimizer_integration_final as WOIF
    results = {"strategy": "bayesian_optimization",
               "best_config": {"window_size": 7, "offset": 3, "skip_min": 0, "skip_max": 20,
                               "sessions": ["midday", "evening"],
                               "forward_threshold": 0.72, "reverse_threshold": 0.81},
               "best_result": {"forward_count": 10, "reverse_count": 9,
                               "bidirectional_count": int(bidi)},
               "best_score": 5.0, "all_results": [], "iterations": 1}
    class _Fake:
        def __init__(self, *a, **k): pass
        def optimize_window(self, **kw): return results
    wo.MultiGPUCoordinator = _Fake
    wo.COORDINATOR_AVAILABLE = True
    WOIF.add_window_optimizer_to_coordinator = lambda *a, **k: None
    exc = None
    with contextlib.redirect_stdout(buf):
        try:
            wo.run_bayesian_optimization(lottery_file=lottery, trials=1, output_config=outcfg,
                                         seed_count=1000, prng_type="java_lcg",
                                         trse_context_file=ctx)
        except BaseException as e:
            exc = f"{type(e).__name__}: {e}"
    res = {"run_exc": exc,
           "lines": [l for l in buf.getvalue().splitlines() if "TRSE" in l],
           "split_written": os.path.exists("train_history.json") and os.path.exists("holdout_history.json")}
except BaseException as e:
    import traceback
    res = {"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
'''

# WATCHER run_step(0) with every side-effecting seam stubbed; captures the built argv.
# argv: ROOT tmp_root freeze_path rc params_json force_step(0/1) [probe(0/1)]
# [fix pass 3] freeze_path "-": no prefreeze (WATCHER resolves the pointer itself, as in a
# real run); probe "1": also call the generic get_step_io_from_manifest(0) and record what it
# does (base behaviour, recorded, not changed).
WATCH_CHILD = r'''
import contextlib, inspect, io, json, os, sys
from types import SimpleNamespace
root, troot, freeze, rc, params, force = sys.argv[1:7]
probe = sys.argv[7] if len(sys.argv) > 7 else "0"
sys.path.insert(0, root)
res = {}
try:
    import agents.watcher_agent as W
    from miner import dataset_authority as da
    W.REPO_ROOT = troot
    if freeze != "-":
        da.freeze_for_run(freeze, run_label="step0_repair_test")
    da.load_provisioning_nodes = lambda *a, **k: None
    da.resolve_absent_fleet_status = lambda *a, **k: "UNAVAILABLE"
    da.write_run_provenance = lambda *a, **k: os.path.join(troot, "prov.json")
    sig_run_step = str(inspect.signature(W.WatcherAgent.run_step))
    sig_stream = str(inspect.signature(W.WatcherAgent._run_step_streaming))
    md = os.path.join(troot, "agent_manifests")
    cfg = W.WatcherConfig(use_llm=False, manifests_dir=md,
                          history_file=os.path.join(troot, "wh.json"),
                          log_file=os.path.join(troot, "wd.jsonl"),
                          pid_file=os.path.join(troot, "w.pid"),
                          daemon_state_file=os.path.join(troot, "ds.json"),
                          pending_approval_file=os.path.join(troot, "pa.json"),
                          halt_file=os.path.join(troot, "halt"),
                          force_steps={0} if force == "1" else set())
    agent = W.WatcherAgent(cfg)
    agent.llm_lifecycle = None; agent.llm_router = None
    agent._ensure_execution_set = lambda p=None: None
    agent._run_preflight_check = lambda s: (True, "stub preflight")
    agent._run_post_step_cleanup = lambda s: None
    agent._find_results = lambda s: None
    calls = []
    def _stream(cmd, step, timeout_seconds):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=int(rc), stdout="", stderr="stub runner rc=" + rc)
    agent._run_step_streaming = _stream
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = agent.run_step(0, json.loads(params) or None)
        d, _ = agent.evaluate_results(0, dict(r or {}))
    ident = None
    fn = getattr(W, "check_step0_context_identity", None)
    if fn is not None:
        sig = inspect.signature(fn)
        kw = {}
        if "params" in sig.parameters and json.loads(params):
            kw["params"] = json.loads(params)
        ident = list(fn(**kw))
    generic = None
    if probe == "1":
        try:
            W.get_step_io_from_manifest(0)
            generic = "returned"
        except BaseException as _ge:
            generic = type(_ge).__name__
    _fz = da.get_frozen_dataset()
    res = {"generic_get_step_io": generic, "calls": calls, "result": {k: v for k, v in (r or {}).items()
                                     if isinstance(v, (str, int, float, bool, type(None)))},
           "decision": [d.recommended_action, d.parse_method],
           "identity_check": ident, "has_identity_fn": fn is not None,
           "frozen_path": _fz.path if _fz is not None else None,
           "sig_run_step": sig_run_step, "sig_stream": sig_stream}
except BaseException as e:
    import traceback
    res = {"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-2000:]}
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
'''


def run_bayes(side, ctx, freeze=None, wrap=False):
    d = scratch(f"bayes_{side}")
    rc, res, so, se = child(BAYES_CHILD, [src_dir(side), ctx if ctx != "" else "-empty-",
                                          freeze or "-", "1" if wrap else "0"], cwd=d)
    return need(res, rc, so, se, f"bayesian child ({side})")


def _partition_block(side):
    """Statements of _partition_worker strictly between the `_local_bounds = ...from_config()`
    and `_tctr = {'n': 0}` assignments (design 3.6 keeps both), plus any import inside
    _partition_worker that binds a trse_context_io name."""
    text = git_show("window_optimizer_integration_final.py") if side == "control" \
        else live("window_optimizer_integration_final.py")
    tree = ast.parse(text)
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_partition_worker"]
    if len(fns) != 1:
        raise Unavailable(f"{side}: _partition_worker found {len(fns)} times")
    body = None
    for n in ast.walk(fns[0]):
        for field in ("body",):
            stmts = getattr(n, field, None)
            if not isinstance(stmts, list):
                continue
            names = [ast.get_source_segment(text, s) or "" for s in stmts]
            i0 = [i for i, s in enumerate(names) if s.startswith("_local_bounds = SearchBounds")]
            i1 = [i for i, s in enumerate(names) if s.startswith("_tctr = ")]
            if i0 and i1 and i1[0] > i0[0]:
                body = (stmts, i0[0], i1[0])
    if body is None:
        raise Unavailable(f"{side}: anchors _local_bounds/_tctr not found in _partition_worker")
    stmts, a, b = body
    seg = stmts[a + 1:b]
    if not seg:
        raise Unavailable(f"{side}: nothing between the anchors")
    lines = text.splitlines(keepends=True)
    block = textwrap.dedent("".join(lines[seg[0].lineno - 1:seg[-1].end_lineno]))
    imports = []
    for n in ast.walk(fns[0]):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mod = getattr(n, "module", "") or ""
            if "trse_context_io" in mod or any("trse_context_io" in a_.name for a_ in n.names):
                imports.append(ast.unparse(n))
    return {"block": block, "imports": imports}


def run_part(side, ctx, freeze=None, cwd_ctx=None, wrap=False):
    d = scratch(f"part_{side}")
    bf = os.path.join(d, "block.json")
    write_json(bf, _partition_block(side))
    if cwd_ctx is not None:
        shutil.copy(cwd_ctx, os.path.join(d, "trse_context.json"))
    rc, res, so, se = child(PART_CHILD, [src_dir(side), ctx if ctx != "" else "-empty-",
                                         freeze or "-", bf, "1" if wrap else "0"], cwd=d)
    return need(res, rc, so, se, f"partition child ({side})")


def run_wb(side, ctx, lottery=DS_A, bidi=5):
    d = scratch(f"wb_{side}")
    rc, res, so, se = child(WB_CHILD, [src_dir(side), lottery, ctx,
                                       os.path.join(d, "optimal_window_config.json"), bidi], cwd=d)
    return need(res, rc, so, se, f"write-back child ({side})"), d


def watcher_root(manifest_edit=None, ctx=None):
    """Temp REPO_ROOT for WATCHER: a copy of the REAL (live) trse.json, optional context."""
    d = scratch("watcher_root")
    os.makedirs(os.path.join(d, "agent_manifests"))
    m = read_json(os.path.join(ROOT, "agent_manifests", "trse.json"))
    if manifest_edit:
        manifest_edit(m)
    write_json(os.path.join(d, "agent_manifests", "trse.json"), m)
    if ctx is not None:
        write_json(os.path.join(d, "trse_context.json"), ctx)
    return d


def run_watch(troot, rc=0, params=None, force=False, freeze=DS_A, probe=False):
    r, res, so, se = child(WATCH_CHILD, [troot, freeze, rc, json.dumps(params or {}),
                                         "1" if force else "0", "1" if probe else "0"], cwd=troot)
    return need(res, r, so, se, "WATCHER child")


def run_step0(script_side, argv, cwd):
    script = os.path.join(src_dir(script_side), "trse_step0.py") if script_side == "control" \
        else os.path.join(ROOT, "trse_step0.py")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([PY, script] + list(argv), cwd=cwd, env=env, capture_output=True,
                       text=True, timeout=240)
    return r.returncode, r.stdout, r.stderr


def expected_argv(ds, output="trse_context.json"):
    return ["--lottery-data", ds, "--output", output,
            "--k-clusters", "5", "--recommended-window-size", "8"]


def mtime_ns(p):
    return os.stat(p).st_mtime_ns


def set_old(p, days=9000):
    t = time.time() - 86400 * days
    os.utime(p, (t, t))


def set_new(p):
    t = time.time() + 3600
    os.utime(p, (t, t))


# ═════════════════════════════════════════════════════════════════════════════
# G1 — WATCHER builds an accepted Step 0 command (F1)
# Weaker impl that would pass a looser check: drop only one of the three keys, or reorder /
# rename keys so parse_args still accepts. Bound by: exact argv equality AND parse_args.
# ═════════════════════════════════════════════════════════════════════════════

def g1_command():
    troot = watcher_root()
    r = run_watch(troot)
    assert "params" in r["sig_run_step"] and "step" in r["sig_run_step"], r["sig_run_step"]
    assert "cmd" in r["sig_stream"], r["sig_stream"]
    assert len(r["calls"]) == 1, f"Step 0 was not dispatched once: calls={len(r['calls'])} result={r['result']}"
    cmd = r["calls"][0]
    assert cmd[0] == "python3" and cmd[1].endswith("trse_step0.py"), cmd[:2]
    # [fix pass 3] the output is the absolute path the freshness check read
    want = expected_argv(r["frozen_path"], os.path.join(troot, "trse_context.json"))
    assert cmd[2:] == want, f"argv {cmd[2:]} != {want}"
    import trse_step0
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            ns = trse_step0.parse_args(cmd[2:])
    except SystemExit as e:
        raise AssertionError(f"trse_step0.parse_args refused WATCHER's argv (exit {e.code})")
    assert ns.lottery_data == DS_A and ns.k_clusters == 5 and ns.recommended_window_size == 8
    return f"argv exact; parse_args OK; dataset rewritten to the frozen version path"


# ═════════════════════════════════════════════════════════════════════════════
# G2 — the artifact is written (F1) and carries context_identity
# Weaker: write the file but no identity; identity of the wrong file. Bound by G7 checks on
# this same output.
# ═════════════════════════════════════════════════════════════════════════════

G2_OUT = {}


def g2_artifact():
    import agents.watcher_agent as W
    d = scratch("g2")
    rc, so, se = run_step0("patched", expected_argv(DS_A), d)
    assert rc == 0, f"trse_step0 exit {rc}: {se.strip()[-300:]}"
    p = os.path.join(d, "trse_context.json")
    assert os.path.isfile(p), "trse_context.json not written"
    ok, why = W.evaluate_file_exists(p)
    assert ok, f"evaluate_file_exists: {why}"
    c = read_json(p)
    G2_OUT["path"], G2_OUT["ctx"] = p, c
    assert "context_identity" in c, "context has no context_identity block"
    assert c["trse_version"] == "1.15.1", c["trse_version"]
    return "exit 0, file valid, context_identity present"


# ═════════════════════════════════════════════════════════════════════════════
# G3 — trse.json: exactly three keys removed; Step 1 manifest still passes trse_context
# Weaker: remove the keys but also drop/alter a kept param or skip_on_fail; edit Step 1's
# manifest. Bound by: full equality of everything else against BASE.
# ═════════════════════════════════════════════════════════════════════════════

def g3_manifest():
    base = json.loads(git_show("agent_manifests/trse.json"))
    now = read_json(os.path.join(ROOT, "agent_manifests", "trse.json"))
    gone = {"window_size", "stride", "trse_context"}
    exp_dp = {k: v for k, v in base["default_params"].items() if k not in gone}
    # [ITEM 6 LANE C] the owner-landed Step 0 switch-a key may follow, exactly as drafted
    # (docs/drafts/item6_v1/lane_C/manifest_fragments/trse.json.fragment.json.txt), or be absent
    exp_dp_c = list(exp_dp.items()) + [("force", False)]
    assert list(now["default_params"].items()) in (list(exp_dp.items()), exp_dp_c), \
        f"default_params {now['default_params']} != BASE minus {sorted(gone)} {exp_dp} (+ lane C force)"
    assert {k: v for k, v in now.items() if k != "default_params"} == \
        {k: v for k, v in base.items() if k != "default_params"}, "a key outside default_params changed"
    assert now["skip_on_fail"] is True
    b1 = json.loads(git_show("agent_manifests/window_optimizer.json"))
    n1 = read_json(os.path.join(ROOT, "agent_manifests", "window_optimizer.json"))
    # [ITEM 6 LANE C] the owner-landed Step 0 switch-b keys may follow, exactly as drafted
    # (window_optimizer.json.fragment.json.txt), or be absent; nothing else may change
    b1c = json.loads(json.dumps(b1))
    b1c["default_params"]["rule_a_cap"] = None
    b1c["actions"][0]["args_map"]["rule-a-cap"] = "rule_a_cap"
    _frag = os.path.join(ROOT, "docs", "drafts", "item6_v1", "lane_C", "manifest_fragments",
                         "window_optimizer.json.fragment.json.txt")
    if os.path.exists(_frag):
        b1c["param_docs"]["rule_a_cap"] = read_json(_frag)["param_docs_append"]["rule_a_cap"]
    elif str((n1.get("param_docs", {}).get("rule_a_cap") or {}).get("description", "")
             ).startswith("[ITEM 6 LANE C, Step 0 switch b]"):
        b1c["param_docs"]["rule_a_cap"] = n1["param_docs"]["rule_a_cap"]
    # [LAND 8, 50222bb, 2026-12-08] Land 8 (owner hand-landed) rewrote exactly two Step 1
    # description strings; both carry the old (BASE) or both the new wording, verbatim, on top of
    # BASE or BASE + lane C. Constants, not git show 50222bb, so the gate needs no extra commit.
    _l8 = ((("parameter_bounds", "window_trials", "description"),
            "Number of Optuna trials for window parameter optimization.",
            "Number of NEW Optuna trial attempts this run adds, fresh or resumed (a pruned attempt "
            "uses one without completing)."),
           (("param_docs", "study_name", "description"),
            "Optuna study DB name to resume (e.g. 'window_opt_1772507547'). Empty = auto-select "
            "most recent incomplete study.",
            "Optuna study DB name to resume (e.g. window_opt_1772507547). Empty string, serial runs "
            "(--n-parallel 1) = auto-select the most recent eligible study holding a COMPLETE trial "
            "whose recorded dataset / PRNG / seed-range identity matches this run and that no named "
            "resume under another identity has marked mixed; the run refuses (naming each study) "
            "if studies were checked and none matches, and starts fresh if there was none to "
            "check. --n-parallel > 1 auto-selects by sampler record only (no identity check). A "
            "named study is resumed as given. Only used when --resume-study is set."))

    def _land8(m):
        m = json.loads(json.dumps(m))
        for (a, b, c), old, new in _l8:
            assert m[a][b][c] == old, f"BASE {a}.{b}.{c} is not the pre-Land 8 wording"
            m[a][b][c] = new
        return m
    _order = lambda m: [list(m["default_params"]), list(m["actions"][0]["args_map"]),
                        list(m.get("param_docs", {}))]
    assert any(n1 == e and _order(n1) == _order(e)
               for e in (b1, b1c, _land8(b1), _land8(b1c))), \
        "Step 1 manifest changed (Beta: do not remove trse_context from Step 1)"
    assert "trse_context" in json.dumps(n1)
    return "three keys removed, rest equal to BASE, Step 1 manifest unchanged"


# ═════════════════════════════════════════════════════════════════════════════
# G4 — a Step 1 write-back cannot refresh Step 0 (F2) + history entry shape + cap + parity
# Weaker: write history AND still touch the context (sha/mtime catch it); restore mtime with
# os.utime (sha catches it); write history but drop new fields; no cap.
# ═════════════════════════════════════════════════════════════════════════════

TEN = ("window_size", "offset", "skip_min", "skip_max", "bidirectional_survivors",
       "optimization_score", "regime_at_time", "regime_type", "regime_stable", "timestamp")


def hist_rule(ctx):
    """Design 2 F3-A: <context path without .json>_confirmed_windows.json."""
    return ctx[:-len(".json")] + "_confirmed_windows.json"


def g4_writeback():
    # arm 0, no new module needed: a legacy (live-file shape) context is not written either
    d0 = scratch("g4_legacy")
    ctx0 = ctx_file(d0, confirmed=legacy_entries(20))
    sha00, mt00 = sha256_path(ctx0), mtime_ns(ctx0)
    time.sleep(0.02)
    r0, _ = run_wb("patched", ctx0)
    assert r0["run_exc"] is None, f"run raised {r0['run_exc']}"
    assert sha256_path(ctx0) == sha00 and mtime_ns(ctx0) == mt00, \
        "Step 1 write-back rewrote trse_context.json (F2: it refreshes Step 0's artifact)"
    assert os.path.isfile(hist_rule(ctx0)), "no history file beside the context"
    m = tcio()
    d = scratch("g4")
    ident = identity_for(DS_A)
    ctx = ctx_file(d, identity=ident)
    hist = m.history_path_for(ctx)
    assert hist == ctx[:-len(".json")] + "_confirmed_windows.json", hist
    sha0, mt0 = sha256_path(ctx), mtime_ns(ctx)
    time.sleep(0.02)
    r, _ = run_wb("patched", ctx)
    assert r["run_exc"] is None, f"run raised {r['run_exc']}"
    assert sha256_path(ctx) == sha0, "context bytes changed by the Step 1 write-back"
    assert mtime_ns(ctx) == mt0, "context mtime changed by the Step 1 write-back"
    assert os.path.isfile(hist), "history file not written"
    h = read_json(hist)
    assert h.get("schema") == "trse_confirmed_windows.v1", h.get("schema")
    assert "Not a measure of prediction-pool hit rate" in h.get("meaning", ""), h.get("meaning")
    assert len(h["entries"]) == 1, len(h["entries"])
    e = h["entries"][-1]
    assert e["record_kind"] == "step1_sieve_search_configuration", e.get("record_kind")
    assert isinstance(e.get("dataset"), dict) and e["dataset"].get("sha256") == sha256_path(DS_A), \
        f"entry dataset {e.get('dataset')}"
    assert e.get("context_dataset_sha256") == ident["dataset"]["sha256"]
    assert e.get("context_generated_utc") == ident["generated_utc"]
    assert e.get("context_accepted") is True, e.get("context_accepted")
    assert any(hist in ln for ln in r["lines"]), f"printed line does not name the history file: {r['lines']}"
    # parity of the ten fields against BASE's appended entry (same fake run)
    dc = scratch("g4_control")
    ctx_c = ctx_file(dc, identity=ident)
    rc_, _ = run_wb("control", ctx_c)
    ce = read_json(ctx_c)["confirmed_windows"][-1]
    diff = {k: (e.get(k), ce.get(k)) for k in TEN if k != "timestamp" and e.get(k) != ce.get(k)}
    assert not diff, f"ten-field parity vs BASE broken: {diff}"
    assert isinstance(e.get("timestamp"), str) and e["timestamp"][:4] == ce["timestamp"][:4]
    # the context refusal is recorded, not hidden: a B-built context under an A run
    d2 = scratch("g4_refused")
    ctx2 = ctx_file(d2, identity=identity_for(DS_B))
    r2, _ = run_wb("patched", ctx2)
    e2 = read_json(m.history_path_for(ctx2))["entries"][-1]
    assert e2.get("context_accepted") is False, e2.get("context_accepted")
    assert "DATASET_SHA_MISMATCH" in json.dumps(e2), f"refusal reason not recorded: {e2}"
    # trigger unchanged: no survivors -> nothing; no context -> nothing (BASE too)
    d3 = scratch("g4_zero")
    ctx3 = ctx_file(d3, identity=ident)
    run_wb("patched", ctx3, bidi=0)
    assert not os.path.exists(m.history_path_for(ctx3)), "history written with 0 survivors"
    d4 = scratch("g4_absent")
    ctx4 = os.path.join(d4, "trse_context.json")
    run_wb("patched", ctx4)
    assert not os.path.exists(m.history_path_for(ctx4)), "history written with no context file"
    return "context sha+mtime unchanged; 1 entry; ten fields == BASE; refusal recorded; trigger unchanged"


def g4_cap50():
    m = tcio()
    d = scratch("g4_cap")
    ctx = ctx_file(d, identity=identity_for(DS_A))
    hist = m.history_path_for(ctx)
    old = legacy_entries(50, tag="prior_step1")
    for e in old:
        e["record_kind"] = "step1_sieve_search_configuration"
    m.write_json_atomic(hist, {"schema": "trse_confirmed_windows.v1", "meaning": "x", "entries": old})
    r, _ = run_wb("patched", ctx)
    assert r["run_exc"] is None, r["run_exc"]
    ent = read_json(hist)["entries"]
    assert len(ent) == 50, f"cap broken: {len(ent)} entries"
    assert ent[0] == old[1] and ent[-2] == old[-1], "cap must drop the oldest, keep order"
    assert ent[-1]["window_size"] == 7 and ent[-1]["offset"] == 3, "new entry not last"
    # append_history_entry alone also caps at 50
    for i in range(5):
        m.append_history_entry(hist, {"timestamp": f"z{i}", "i": i})
    ent = read_json(hist)["entries"]
    assert len(ent) == 50 and ent[-1].get("i") == 4 and ent[-5].get("i") == 0, \
        f"append_history_entry cap: {len(ent)} entries"
    return "50 kept, oldest dropped, order kept, new entry last"


# ═════════════════════════════════════════════════════════════════════════════
# G5 — freshness by identity, not calendar (WATCHER run_step and the script's own check)
# Weaker: add check_step0_context_identity but leave run_step on mtime (run_step arms catch
# it); compare sha only (params arms catch it); read params from the manifest only (override
# arm catches it); break --force-step (force arm).
# ═════════════════════════════════════════════════════════════════════════════

def g5_watcher_freshness():
    rows = []
    # (e0) no new module needed: live-file shape (no identity), NEW mtime -> must run
    t = watcher_root(ctx=ctx_dict(confirmed=legacy_entries(3)))
    set_new(os.path.join(t, "trse_context.json"))
    r = run_watch(t)
    assert len(r["calls"]) == 1, ("(e0) a context with no identity block and a new mtime was "
                                  f"treated as fresh by mtime: {r['result']}")
    rows.append("e0")
    # (a) matching identity, OLD mtime -> fresh, skipped, no dispatch
    t = watcher_root(ctx=ctx_dict(identity=identity_for(DS_A)))
    set_old(os.path.join(t, "trse_context.json"))
    r = run_watch(t)
    assert r["has_identity_fn"], "agents.watcher_agent has no check_step0_context_identity"
    assert r["calls"] == [] and r["result"].get("skipped") is True, \
        f"(a) identity match + old mtime should skip: calls={len(r['calls'])} {r['result']}"
    assert r["identity_check"][0] is True, r["identity_check"]
    rows.append("a")
    # (b) mismatched sha (built on B), NEW mtime -> stale, dispatched
    t = watcher_root(ctx=ctx_dict(identity=identity_for(DS_B)))
    set_new(os.path.join(t, "trse_context.json"))
    r = run_watch(t)
    assert len(r["calls"]) == 1, f"(b) sha mismatch + new mtime should run: {r['result']}"
    assert r["identity_check"][0] is False and "DATASET_SHA_MISMATCH" in r["identity_check"][1], r["identity_check"]
    rows.append("b")
    # (c) identity match but the manifest's k_clusters changed -> stale
    t = watcher_root(manifest_edit=lambda m: m["default_params"].__setitem__("k_clusters", 6),
                     ctx=ctx_dict(identity=identity_for(DS_A)))
    set_new(os.path.join(t, "trse_context.json"))
    r = run_watch(t)
    assert len(r["calls"]) == 1, f"(c) manifest param change should run: {r['result']}"
    assert "PARAMS_MISMATCH" in r["identity_check"][1], r["identity_check"]
    rows.append("c")
    # (d) caller override of k_clusters (step-scoped merge) -> stale
    t = watcher_root(ctx=ctx_dict(identity=identity_for(DS_A)))
    set_new(os.path.join(t, "trse_context.json"))
    r = run_watch(t, params={"k_clusters": 6})
    assert len(r["calls"]) == 1, f"(d) caller k_clusters override should run: {r['result']}"
    rows.append("d")
    # (e) legacy context, no identity block, NEW mtime -> stale (NO_IDENTITY)
    t = watcher_root(ctx=ctx_dict(confirmed=legacy_entries(3)))
    set_new(os.path.join(t, "trse_context.json"))
    r = run_watch(t)
    assert len(r["calls"]) == 1 and "NO_IDENTITY" in r["identity_check"][1], \
        f"(e) no-identity context should run: {r['identity_check']} {r['result']}"
    rows.append("e")
    # (f) --force-step 0 still bypasses a fresh identity
    t = watcher_root(ctx=ctx_dict(identity=identity_for(DS_A)))
    set_old(os.path.join(t, "trse_context.json"))
    r = run_watch(t, force=True)
    assert len(r["calls"]) == 1, "(f) --force-step 0 did not bypass"
    rows.append("f")
    return "rows " + ",".join(rows) + " as designed"


def g5_script_freshness():
    d = scratch("g5s")
    p = os.path.join(d, "trse_context.json")
    # (g0) no new module needed: no identity block + new mtime, no --force -> recompute
    write_json(p, ctx_dict(confirmed=legacy_entries(3)))
    set_new(p)
    b0 = sha256_path(p)
    rc, so, se = run_step0("patched", expected_argv(DS_A), d)
    assert rc == 0 and "Context is fresh" not in so and sha256_path(p) != b0, \
        "(g0) trse_step0 called a context with no identity 'fresh' by mtime"
    # (g) matching identity + old mtime, no --force -> "fresh", file unchanged
    write_json(p, ctx_dict(identity=identity_for(DS_A)))
    set_old(p)
    b0 = sha256_path(p)
    rc, so, se = run_step0("patched", expected_argv(DS_A), d)
    assert rc == 0 and "Context is fresh" in so, f"(g) rc={rc}; no fresh line"
    assert sha256_path(p) == b0, "(g) fresh context was recomputed"
    # (h) B identity + new mtime -> recompute, now carries A's identity
    write_json(p, ctx_dict(identity=identity_for(DS_B)))
    set_new(p)
    rc, so, se = run_step0("patched", expected_argv(DS_A), d)
    c = read_json(p)
    assert rc == 0 and c.get("context_identity", {}).get("dataset", {}).get("sha256") == sha256_path(DS_A), \
        "(h) mismatched context was not recomputed on the run dataset"
    # (i) A identity but --k-clusters 6 -> recompute
    write_json(p, ctx_dict(identity=identity_for(DS_A)))
    set_new(p)
    b0 = sha256_path(p)
    argv = expected_argv(DS_A)
    argv[argv.index("--k-clusters") + 1] = "6"
    rc, so, se = run_step0("patched", argv, d)
    assert rc == 0 and sha256_path(p) != b0 and read_json(p)["context_identity"]["params"]["k_clusters"] == 6, \
        "(i) param change did not recompute"
    return "script: fresh by identity (old mtime), stale on sha, stale on params"


def g5_context_matches_unit():
    m = tcio()
    di = m.dataset_identity(DS_A)
    ident = identity_for(DS_A)
    ok, why = m.context_matches(ctx_dict(identity=ident), di)
    assert ok is True, why
    ok, why = m.context_matches(ctx_dict(identity=ident), di,
                                params={"k_clusters": 5, "recommended_window_size": 8})
    assert ok is True, why
    ok, why = m.context_matches(ctx_dict(), di)
    assert ok is False and why == "NO_IDENTITY", (ok, why)
    ok, why = m.context_matches(ctx_dict(identity=identity_for(DS_B)), di)
    assert ok is False and why == "DATASET_SHA_MISMATCH", (ok, why)
    bad = json.loads(json.dumps(ident))
    bad["historical_cutoff"] = {"date": "1999-01-01", "session": "midday"}
    ok, why = m.context_matches(ctx_dict(identity=bad), di)
    assert ok is False and why == "CUTOFF_MISMATCH", (ok, why)
    bad = json.loads(json.dumps(ident))
    bad["dataset"]["record_count"] = ident["dataset"]["record_count"] + 1
    ok, why = m.context_matches(ctx_dict(identity=bad), di)
    assert ok is False, "record_count mismatch accepted"
    ok, why = m.context_matches(ctx_dict(identity=ident), di,
                                params={"k_clusters": 5, "recommended_window_size": 9})
    assert ok is False and why == "PARAMS_MISMATCH", (ok, why)
    # same length, same dates, other digits: n_draws alone must not pass (owner Q1 weak option)
    assert m.context_matches(ctx_dict(identity=identity_for(DS_B)), di)[0] is False
    return "match, NO_IDENTITY, DATASET_SHA_MISMATCH, CUTOFF_MISMATCH, count, PARAMS_MISMATCH"


# ═════════════════════════════════════════════════════════════════════════════
# G6 — history survives a refresh (F3), carry idempotent
# Weaker: carry without the tag; carry twice; drop entries from the old context without
# carrying; carry that rewrites the context. All bound below.
# ═════════════════════════════════════════════════════════════════════════════

def g6_refresh_keeps_history():
    d = scratch("g6")
    p = os.path.join(d, "trse_context.json")
    legacy = legacy_entries(20)
    write_json(p, ctx_dict(confirmed=legacy))
    argv = expected_argv(DS_A) + ["--force"]
    rc, so, se = run_step0("patched", argv, d)
    assert rc == 0, f"Step 0 --force exit {rc}: {se.strip()[-300:]}"
    hist = hist_rule(p)
    left = len(read_json(p).get("confirmed_windows", []))
    assert os.path.isfile(hist), (f"no history file after refresh; the refreshed context holds "
                                  f"{left} of the 20 confirmed_windows (F3: erased)")
    m = tcio()
    assert m.history_path_for(p) == hist
    ent = read_json(hist)["entries"]
    # [sync pass] fix pass 1 (B4) puts the carry tags under one key, `carried_from`; the
    # entry's own keys are left as they were.
    tag = getattr(m, "LEGACY_TAG_KEY", "carried_from")
    assert tag == "carried_from", f"tag key {tag!r}"
    carried = [e for e in ent if isinstance(e.get(tag), dict)
               and e[tag].get("source") == "legacy_trse_context"]
    assert len(carried) == 20, f"{len(carried)} of 20 carried"
    for old in legacy:
        hit = [e for e in carried if all(e.get(k) == v for k, v in old.items())]
        assert len(hit) == 1, f"entry {old['timestamp']} not carried exactly once as JSON values"
        # exact: the carried entry is the old entry plus the one tag key, nothing else
        assert {k: v for k, v in hit[0].items() if k != tag} == old, \
            f"entry {old['timestamp']} carried with changed or extra keys"
        for k in ("dataset", "context_dataset_sha256", "context_generated_utc"):
            assert hit[0].get(k) is None, f"carried entry guessed identity field {k}"
            assert k in hit[0][tag] and hit[0][tag][k] is None, \
                f"carried_from.{k} not present-and-null (identity must not be guessed)"
        assert hit[0][tag].get("record_kind"), "carried_from has no record_kind"
    keys = read_json(hist).get("legacy_carried_keys")
    assert isinstance(keys, list) and len(keys) == 20 and len(set(keys)) == 20, \
        f"history file marker legacy_carried_keys: {keys if not isinstance(keys, list) else len(keys)}"
    newc = read_json(p)
    assert "confirmed_windows" not in newc, "refreshed context still holds confirmed_windows"
    assert "context_identity" in newc
    h0 = sha256_path(hist)
    rc, so, se = run_step0("patched", argv, d)
    assert rc == 0 and sha256_path(hist) == h0, "second refresh changed the history"
    return "20 carried, tagged, identity null; refreshed context clean; 2nd refresh adds none"


def g6_carry_idempotent():
    m = tcio()
    d = scratch("g6c")
    p = os.path.join(d, "trse_context.json")
    legacy = legacy_entries(20)
    write_json(p, ctx_dict(confirmed=legacy, identity=identity_for(DS_A)))
    c0 = sha256_path(p)
    hist = m.history_path_for(p)
    r1 = m.carry_legacy_windows(p, hist)
    assert sha256_path(p) == c0, "carry rewrote the context"
    h1 = read_json(hist)
    assert len(h1["entries"]) == 20
    # [sync pass] the return value is the carried entries still in the file after the cap
    assert int(r1) == 20 and r1.kept == 20 and r1.trimmed == 0, f"first carry returned {r1!r}"
    r2 = m.carry_legacy_windows(p, hist)
    assert read_json(hist) == h1, "second carry changed the history"
    assert int(r2) == 0 and r2.already_carried == 20, f"second carry returned {r2!r}"
    # Step 1 write-back on a legacy context also carries once, then appends
    r, _ = run_wb("patched", p)
    ent = read_json(hist)["entries"]
    assert len(ent) == 21 and ent[-1]["window_size"] == 7, len(ent)
    assert sha256_path(p) == c0
    return "carry x2 == carry x1; write-back carries once and appends; context untouched"


def g6_carry_after_cap_eviction():
    """Design point (see report): the cap of 50 can push carried entries out of the history.
    A later carry keyed only on 'timestamp present in history' would put them back and push
    newer Step 1 entries out. Carry must stay a no-op after the first time."""
    m = tcio()
    d = scratch("g6e")
    p = os.path.join(d, "trse_context.json")
    write_json(p, ctx_dict(confirmed=legacy_entries(20), identity=identity_for(DS_A)))
    hist = m.history_path_for(p)
    m.carry_legacy_windows(p, hist)
    for i in range(50):
        m.append_history_entry(hist, {"timestamp": f"2026-12-01T00:00:{i:02d}", "i": i,
                                      "record_kind": "step1_sieve_search_configuration"})
    before = read_json(hist)
    assert len(before["entries"]) == 50 and before["entries"][0].get("i") == 0
    r = m.carry_legacy_windows(p, hist)
    after = read_json(hist)
    assert after == before, ("carry re-added evicted legacy entries and pushed Step 1 entries "
                             f"out: first entry now {after['entries'][0].get('timestamp')}")
    assert int(r) == 0, f"carry after eviction returned {r!r}, expected 0 kept"
    return "carry stays a no-op after cap eviction"


# ═════════════════════════════════════════════════════════════════════════════
# G7 — identity is right
# Weaker: sha of a re-serialised JSON (not file bytes); count from n_draws only; cutoff from
# first record; version_id guessed for the alias. All bound below.
# ═════════════════════════════════════════════════════════════════════════════

def g7_identity():
    m = tcio()
    if G2_OUT:
        c = G2_OUT["ctx"]
    else:                                   # run alone: make the Step 0 output here
        d = scratch("g7")
        rc, so, se = run_step0("patched", expected_argv(DS_A), d)
        if rc != 0:
            raise AssertionError(f"Step 0 exit {rc}: {se.strip()[-300:]}")
        c = read_json(os.path.join(d, "trse_context.json"))
    assert "context_identity" in c, "Step 0 output has no context_identity"
    ci = c["context_identity"]
    assert ci["schema"] == "trse_context_identity.v1", ci.get("schema")
    ds = ci["dataset"]
    assert ds["sha256"] == sha256_path(DS_A), "dataset.sha256 != sha256 of the file bytes"
    assert ds["record_count"] == len(REC_A) == c["n_draws"], (ds["record_count"], c["n_draws"])
    sizes = [v for k, v in ds.items() if "size" in k]
    assert sizes == [os.path.getsize(DS_A)], f"size field {sizes}"
    assert ci["historical_cutoff"] == {"date": REC_A[-1]["date"], "session": REC_A[-1]["session"]}, \
        ci["historical_cutoff"]
    assert ci["generated_utc"] == c["timestamp"], (ci["generated_utc"], c["timestamp"])
    assert ci["params"] == {"k_clusters": 5, "recommended_window_size": 8}, ci["params"]
    assert ci["trse_version"] == c["trse_version"] == "1.15.1"
    flat = json.dumps(ds)
    assert REC_A[0]["date"] in flat, "first record date not in the dataset block"
    assert ds.get("version_id") == os.path.basename(DS_A)[:-5], ds.get("version_id")
    da_ = m.dataset_identity(ALIAS_A)
    dv = m.dataset_identity(DS_A)
    assert da_["sha256"] == dv["sha256"] == ds["sha256"], "alias and version path differ"
    assert da_.get("version_id") is None, f"alias got a guessed version_id {da_.get('version_id')}"
    dB = m.dataset_identity(DS_B)
    assert dB["sha256"] != dv["sha256"] and dB["record_count"] == dv["record_count"]
    return "sha=file bytes, count, size, cutoff=last record, generated_utc=timestamp, alias==version"


# ═════════════════════════════════════════════════════════════════════════════
# G8 — failure keeps the fallback; a refused context gives default bounds in BOTH Rule A paths
# Weaker: refuse only in the bayesian path (partition arm); compare n_draws only (B has the
# same length); read the freeze only in the parent (fork arm checks the child saw it).
# ═════════════════════════════════════════════════════════════════════════════

def g8_failure_skip():
    t = watcher_root()
    r = run_watch(t, rc=1)
    assert len(r["calls"]) == 1 and r["result"].get("success") is False, r["result"]
    assert r["decision"] == ["proceed", "skip_on_fail"], r["decision"]
    # the real script on an unreadable dataset: exit 1, an existing context left as it was
    d = scratch("g8x")
    bad = os.path.join(d, "unreadable.json")
    with open(bad, "w") as f:
        f.write("{not json")
    old = ctx_file(d, confirmed=legacy_entries(2))
    # [sync pass] older than the dataset, so BASE's mtime check (trse_step0.py:831 at BASE,
    # strict >) does not call it fresh and skip the read; without this the BASE arm hung on
    # file-system time granularity (green on /tmp in s6b, red on /mnt/scratch here)
    set_old(old)
    b0 = sha256_path(old)
    rc, so, se = run_step0("patched", ["--lottery-data", bad, "--output", "trse_context.json",
                                       "--k-clusters", "5", "--recommended-window-size", "8"], d)
    assert rc == 1 and "ERROR loading draws" in se, f"unreadable dataset: rc={rc}"
    assert sha256_path(old) == b0, "a failed Step 0 changed the existing context"
    return "runner rc=1 -> proceed/skip_on_fail; real script exit 1 on unreadable data, context kept"


def g8_refused_bayesian():
    d = scratch("g8b")
    # arm 0, no new module needed: a Rule-A-true context with an identity block naming another
    # dataset (hand-built sha, B's real sha) under a run frozen on A
    hand = {"schema": "trse_context_identity.v1",
            "dataset": {"sha256": sha256_path(DS_B), "record_count": len(REC_B)},
            "historical_cutoff": {"date": REC_B[-1]["date"], "session": REC_B[-1]["session"]},
            "params": {"k_clusters": 5, "recommended_window_size": 8},
            "trse_version": "1.15.1", "generated_utc": "2026-11-28T00:00:00+00:00"}
    r0 = run_bayes("patched", ctx_file(d, "hand.json", identity=hand), freeze=DS_A)
    assert r0["max"] == 50, (f"bayesian Rule A applied a context built on another dataset: "
                             f"bounds [{r0['min']},{r0['max']}]")
    p = ctx_file(d, identity=identity_for(DS_B))          # Rule-A-true, other dataset
    r = run_bayes("patched", p, freeze=DS_A)
    assert r["max"] == 50 and r["min"] == 6, f"bounds {r['min']},{r['max']} (Rule A applied a refused context)"
    assert any("context refused" in l and "DATASET_SHA_MISMATCH" in l for l in r["lines"]), r["lines"]
    assert not any("Rule A ACTIVE" in l for l in r["lines"]), r["lines"]
    p2 = ctx_file(scratch("g8b2"), confirmed=legacy_entries(2))   # live-file shape: no identity
    r2 = run_bayes("patched", p2, freeze=DS_A)
    assert r2["max"] == 50 and any("NO_IDENTITY" in l for l in r2["lines"]), r2["lines"]
    r3 = run_bayes("patched", os.path.join(d, "absent.json"), freeze=DS_A)
    assert r3["max"] == 50 and r3["lines"] == ["[TRSE] No context found — running Step 1 with default bounds"], r3["lines"]
    return "B-context and no-identity refused, bounds [6,50]; absent -> today's message"


def g8_refused_partition():
    d = scratch("g8p")
    r0 = run_part("patched", ctx_file(d, "legacy.json", confirmed=legacy_entries(2)), freeze=DS_A)
    assert r0["child_sees_freeze"] is True, r0
    assert r0["max"] == 50, (f"partition Rule A applied a context with no identity under a frozen "
                             f"run: bounds [{r0['min']},{r0['max']}]")
    p = ctx_file(d, identity=identity_for(DS_B))
    r = run_part("patched", p, freeze=DS_A)
    assert r["child_pid"] != r["parent_pid"] and r["child_sees_freeze"] is True, r
    assert r["max"] == 50 and r["min"] == 6, f"partition bounds {r['min']},{r['max']} with a refused context"
    assert not any("Rule A ACTIVE" in l for l in r["lines"]), r["lines"]
    assert any("DATASET_SHA_MISMATCH" in l for l in r["lines"]), r["lines"]
    return "fork child sees the freeze; refused; bounds [6,50]"


# ═════════════════════════════════════════════════════════════════════════════
# G9 — default parity against BASE, both Rule A paths; shared loader; Step 0 fields; diff shape
# Parity rows are green on unchanged code by construction (BASE == today); they guard the
# patch. The shared-loader and diff-shape checks are the ones that bind the new structure.
# ═════════════════════════════════════════════════════════════════════════════

def _cases():
    d = scratch("g9cases")
    ident = identity_for(DS_A)
    return {
        "absent": os.path.join(d, "absent.json"),
        "v1.14": ctx_file(d, "v114.json", version="1.14.0", identity=ident),
        "match_ruleA_true": ctx_file(d, "m_true.json", identity=ident),
        "match_ruleA_false": ctx_file(d, "m_false.json", conf=0.6, identity=ident),
        "match_unstable": ctx_file(d, "m_unst.json", stable=False, identity=ident),
    }


def g9_parity_bayesian():
    cases = _cases()
    cases["empty"] = ""
    seen = []
    for name, p in cases.items():
        c = run_bayes("control", p)
        q = run_bayes("patched", p, freeze=DS_A)
        assert (q["min"], q["max"]) == (c["min"], c["max"]), f"{name}: bounds {q} != control {c}"
        assert q["lines"] == c["lines"], f"{name}: [TRSE] lines differ\n patched {q['lines']}\n control {c['lines']}"
        assert c["wob_file"].startswith(src_dir("control")) and q["wob_file"].startswith(src_dir("patched"))
        seen.append(f"{name}:{c['max']}")
    c = run_bayes("control", cases["match_ruleA_true"])
    assert c["max"] == 32 and any("Rule B" in l for l in c["lines"]) and any("Rule C" in l for l in c["lines"])
    # no freeze in the process (direct API callers): behave as today, say identity not checked
    q = run_bayes("patched", cases["match_ruleA_true"], freeze=None)
    assert (q["min"], q["max"]) == (c["min"], c["max"]), q
    extra = [l for l in q["lines"] if l not in c["lines"]]
    assert [l for l in q["lines"] if l not in extra] == c["lines"] and len(extra) == 1 \
        and "identity" in extra[0].lower(), f"no-freeze lines: extra={extra}"
    return " ".join(seen) + "; no-freeze matches + one identity note"


def g9_parity_partition():
    cases = _cases()
    seen = []
    for name, p in cases.items():
        c = run_part("control", p)
        q = run_part("patched", p, freeze=DS_A)
        assert (q["min"], q["max"]) == (c["min"], c["max"]), f"{name}: bounds {q} != control {c}"
        ra_c = [l for l in c["lines"] if "Rule A" in l or "Context loaded" in l]
        ra_q = [l for l in q["lines"] if "Rule A" in l or "Context loaded" in l]
        assert ra_q == ra_c, f"{name}: Rule A lines differ\n patched {ra_q}\n control {ra_c}"
        seen.append(f"{name}:{c['max']}")
    # empty path falls back to ./trse_context.json in the partition path (kept as is)
    fb = cases["match_ruleA_true"]
    c = run_part("control", "", cwd_ctx=fb)
    q = run_part("patched", "", freeze=DS_A, cwd_ctx=fb)
    assert c["max"] == 32 and q["max"] == 32, f"empty-path fallback: control {c['max']} patched {q['max']}"
    c = run_part("control", "")
    q = run_part("patched", "", freeze=DS_A)
    assert c["max"] == q["max"] == 50
    return " ".join(seen) + "; empty-path fallback kept"


def g9_shared_loader():
    d = scratch("g9sl")
    p = ctx_file(d, identity=identity_for(DS_A))
    rb = run_bayes("patched", p, freeze=DS_A, wrap=True)
    rp = run_part("patched", p, freeze=DS_A, wrap=True)
    assert rb["loader_calls"] >= 1, "bayesian path does not call trse_context_io.load_accepted_context"
    assert rp["loader_calls"] >= 1, "partition path does not call trse_context_io.load_accepted_context"
    assert rb["max"] == rp["max"] == 32
    return "both Rule A paths go through load_accepted_context"


def g9_step0_fields():
    dc, dp = scratch("g9s0c"), scratch("g9s0p")
    argv = expected_argv(DS_A) + ["--force", "--quiet"]
    rc1, _, e1 = run_step0("control", argv, dc)
    rc2, _, e2 = run_step0("patched", argv, dp)
    assert rc1 == 0 and rc2 == 0, (rc1, rc2, e1[-200:], e2[-200:])
    c, q = read_json(os.path.join(dc, "trse_context.json")), read_json(os.path.join(dp, "trse_context.json"))
    assert "context_identity" in q, "patched Step 0 output has no context_identity (same keys as BASE)"
    assert set(q) == set(c) | {"context_identity"}, f"key sets: +{set(q) - set(c)} -{set(c) - set(q)}"
    skip = {"timestamp", "elapsed_seconds", "context_identity"}
    diff = [k for k in c if k not in skip and c[k] != q[k]]
    assert not diff, f"regime fields differ from BASE: {diff}"
    return f"{len(c) - 2} fields equal to BASE; only context_identity added"


def _seg(text, start_marker, end_marker):
    lines = text.splitlines(keepends=True)
    s = [i for i, l in enumerate(lines) if start_marker in l]
    if len(s) != 1:
        raise AssertionError(f"marker {start_marker!r} found {len(s)} times")
    e = [i for i, l in enumerate(lines) if end_marker in l and i > s[0]]
    if not e:
        raise AssertionError(f"end marker {end_marker!r} not found")
    return textwrap.dedent("".join(lines[s[0]:e[0] + 1]))


def g9_diff_shape():
    bm = ("        if trse_ctx:\n", 'print("[TRSE] No context found — running Step 1 with default bounds")')
    b_base = _seg(git_show("window_optimizer_bayesian.py"), *bm)
    b_now = _seg(live("window_optimizer_bayesian.py"), *bm)
    assert b_now == b_base, "bayesian Rule A / B / C block is not byte-identical to BASE"
    assert "trse_ctx = _load_trse_context(trse_context_file)" in live("window_optimizer_bayesian.py")
    pm = ("_regime_type   = _trse_ctx.get('regime_type', 'unknown')", 'f"stable={_regime_stable}")')
    p_base = _seg(git_show("window_optimizer_integration_final.py"), *pm)
    p_now = _seg(live("window_optimizer_integration_final.py"), *pm)
    assert p_now == p_base, "partition Rule A block is not byte-identical to BASE (after dedent)"
    # the inline loader is gone from the partition path (design 3.6: one shared loader)
    blk = _partition_block("patched")["block"]
    assert "_trse_json.load" not in blk and "open(" not in blk and "json.load" not in blk, \
        "partition path still has its own inline loader"
    # [sync pass] Design 3.6 item 1 says the version guard goes too; item 2 says the Rule A
    # block stays byte for byte. The build keeps BASE's guard, unchanged, so Rule A needs no
    # dedent and is byte-identical as raw text (checked next). Held here: the guard may stay
    # only (a) as BASE's exact lines, (b) behind the shared loader, which already refuses
    # < 1.15 (G9-part v1.14 row), so the guard alone can never decide. Open point for the
    # owner, not a weakening of the one-loader rule.
    ver = [l.strip() for l in blk.splitlines() if "split('.')" in l or "_trse_ver" in l]
    pbase = _partition_block("control")["block"]
    ver_base = [l.strip() for l in pbase.splitlines() if "split('.')" in l or "_trse_ver" in l]
    assert ver == ver_base, f"partition version guard is not BASE's: {ver} vs {ver_base}"
    lines = [l.strip() for l in blk.splitlines() if l.strip()]
    i_load = [i for i, l in enumerate(lines) if "load_accepted_context" in l or "_trse_load_ctx(" in l]
    assert i_load, "partition path does not call the shared loader"
    assert lines[i_load[-1] + 1] == "if _trse_ctx is not None:", \
        f"the shared loader does not gate the partition block: next line {lines[i_load[-1] + 1]!r}"
    if ver:
        assert min(i for i, l in enumerate(lines) if "_trse_ver" in l) > i_load[-1], \
            "version guard runs before the shared loader"
    # raw text, no dedent: the partition Rule A block as BASE has it
    raw = lambda t: "".join(l for l in t.splitlines(keepends=True)
                            [[i for i, x in enumerate(t.splitlines()) if pm[0] in x][0]:
                             [i for i, x in enumerate(t.splitlines()) if pm[1] in x][0] + 1])
    assert raw(live("window_optimizer_integration_final.py")) == \
        raw(git_show("window_optimizer_integration_final.py")), \
        "partition Rule A block not byte-identical as raw text (indentation changed)"
    return ("Rule A text byte-identical in both paths (partition raw, no dedent); inline loader "
            f"removed; shared loader gates; version guard {'kept as BASE, behind loader' if ver else 'removed'}")


# ═════════════════════════════════════════════════════════════════════════════
# G10 — undefined logger: a failed write-back is non-fatal and Step 1 reaches the split
# Weaker: define `logger` but keep writing the context (sha arm); swallow silently (message
# arm). Context made read-only so BASE's write fails into the NameError it has today.
# ═════════════════════════════════════════════════════════════════════════════

def g10_logger():
    d = scratch("g10")
    ctx = ctx_file(d, confirmed=legacy_entries(2))
    os.makedirs(hist_rule(ctx))                                # history path is a directory
    os.chmod(ctx, 0o444)
    c0 = sha256_path(ctx)
    try:
        r, wd = run_wb("patched", ctx)
    finally:
        os.chmod(ctx, 0o644)
    assert r["run_exc"] is None, f"Step 1 stopped: {r['run_exc']}"
    assert any("confirmed_windows update failed (non-fatal)" in l for l in r["lines"]), r["lines"]
    assert r["split_written"], "Step 1 did not reach the train/holdout split"
    assert sha256_path(ctx) == c0
    tree = ast.parse(live("window_optimizer.py"))
    uses = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "logger"
            and isinstance(n.ctx, ast.Load)]
    defined = any(isinstance(n, (ast.Assign, ast.AnnAssign)) and any(
        isinstance(t, ast.Name) and t.id == "logger" for t in getattr(n, "targets", [getattr(n, "target", None)]))
        for n in tree.body)
    assert not uses or defined, f"window_optimizer.py reads undefined `logger` at lines {uses}"
    return "failure printed, non-fatal, split written; no undefined logger"


# ═════════════════════════════════════════════════════════════════════════════
# [sync pass 2026-11-28] Test gap 8 and the fix-pass-1 behaviour
# ═════════════════════════════════════════════════════════════════════════════

def make_pub(dirpath, records, stamp="20261128T000000000005"):
    """A synthetic published tree: version file, the alias, and the pointer manifest
    daily3_current.json (schema 1, with first/last draw), read by the real
    dataset_authority code. Returns the version file path."""
    v = write_version_file(dirpath, records, stamp)
    shutil.copy(v, os.path.join(dirpath, "daily3.json"))
    blob = open(v, "rb").read()
    write_json(os.path.join(dirpath, "daily3_current.json"), {
        "manifest_schema_version": 1, "version_id": os.path.basename(v)[:-len(".json")],
        "filename": os.path.basename(v), "sha256": hashlib.sha256(blob).hexdigest(),
        "size_bytes": len(blob), "record_count": len(records),
        "first_draw": {"date": records[0]["date"], "session": records[0]["session"]},
        "last_draw": {"date": records[-1]["date"], "session": records[-1]["session"]}})
    return v


# WATCHER parent: p05_freeze_dataset() on a pointer tree, then check_step0_context_identity()
# on each context in turn. argv: ROOT troot ctx1 [ctx2 ...]
WPTR_CHILD = r'''
import json, os, shutil, sys
root, troot = sys.argv[1:3]
sys.path.insert(0, root)
res = {}
try:
    import agents.watcher_agent as W
    W.REPO_ROOT = troot
    fz = W.p05_freeze_dataset(run_label="step0_repair_watcher")
    res["frozen"] = {"path": fz.path, "resolution_source": fz.resolution_source,
                     "last_draw": fz.last_draw, "record_count": fz.record_count}
    res["checks"] = []
    for c in sys.argv[3:]:
        shutil.copy(c, os.path.join(troot, "trse_context.json"))
        res["checks"].append(list(W.check_step0_context_identity()))
except BaseException as e:
    import traceback
    res = {"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
'''


def g8_watcher_children_frozen():
    """Test gap 8 (READY_STEP0_TESTS point 8). WATCHER freezes through the pointer and hands
    its children the absolute version path; a child's run_start_dataset_gate then resolves it
    as an explicit version (miner/dataset_authority.py case 2), and that FrozenDataset has
    last_draw None. Under that freeze a context built on the same file must be ACCEPTED, with
    Rule A on, and a context built on another file REFUSED. Both Rule A paths."""
    troot = watcher_root()
    v_a = make_pub(troot, REC_A)
    d = scratch("g8w")
    raw = {}
    for name, ds in (("A", v_a), ("B", DS_B)):
        outp = os.path.join(d, f"step0_{name}.json")
        rc, so, se = run_step0("patched", ["--lottery-data", ds, "--output", outp, "--k-clusters", "5",
                                           "--recommended-window-size", "8", "--force"], d)
        assert rc == 0, f"Step 0 on {name}: exit {rc}: {se.strip()[-300:]}"
        got = read_json(outp)
        assert "context_identity" in got, f"Step 0 on {name} wrote no context_identity block"
        raw[name] = got["context_identity"]
        assert raw[name].get("historical_cutoff"), f"Step 0 context {name} has no cut-off"
    # Rule-A-true regime fields, identity block exactly as the real Step 0 wrote it
    ctx_a = ctx_file(d, "ctx_a.json", identity=raw["A"])
    ctx_b = ctx_file(d, "ctx_b.json", identity=raw["B"])
    # (1) WATCHER's own freeze (pointer) and its Step 0 freshness check
    r, res, so, se = child(WPTR_CHILD, [troot, ctx_a, ctx_b], cwd=troot)
    w = need(res, r, so, se, "WATCHER pointer child")
    assert w["frozen"]["resolution_source"] == "pointer" and w["frozen"]["last_draw"], w["frozen"]
    assert os.path.realpath(w["frozen"]["path"]) == os.path.realpath(v_a), w["frozen"]
    assert w["checks"][0][0] is True, f"WATCHER: context on the same file not fresh: {w['checks'][0]}"
    assert w["checks"][1][0] is False and "DATASET_SHA_MISMATCH" in w["checks"][1][1], w["checks"][1]
    handed = w["frozen"]["path"]
    # (2) the children, frozen exactly as WATCHER's Step 1 child freezes
    ctl = run_bayes("control", ctx_a)
    assert ctl["max"] == 32, f"control did not apply Rule A to the Rule-A-true context: {ctl}"
    for path_name, runner in (("bayesian", run_bayes), ("partition", run_part)):
        qa = runner("patched", ctx_a, freeze="gate:" + handed)
        fz = qa["freeze"]
        assert fz and fz["resolution_source"] == "explicit_version", f"{path_name}: child freeze {fz}"
        assert fz["last_draw"] is None, (f"{path_name}: the child's FrozenDataset has last_draw "
                                         f"{fz['last_draw']!r}; gap 8 is about the None case")
        assert fz["record_count"] == len(REC_A), fz
        assert (qa["min"], qa["max"]) == (ctl["min"], ctl["max"]) == (6, 32), \
            (f"{path_name}: same-file context not ACCEPTED under WATCHER's child freeze "
             f"(Rule A off): bounds [{qa['min']},{qa['max']}], lines {qa['lines']}")
        assert not any("refused" in l for l in qa["lines"]), qa["lines"]
        assert any("Rule A ACTIVE" in l for l in qa["lines"]), qa["lines"]
        qb = runner("patched", ctx_b, freeze="gate:" + handed)
        assert (qb["min"], qb["max"]) == (6, 50), f"{path_name}: other-file context applied: {qb}"
        assert any("context refused" in l and "DATASET_SHA_MISMATCH" in l for l in qb["lines"]), qb["lines"]
        if path_name == "partition":
            assert qa["child_sees_freeze"] is True and qa["child_pid"] != qa["parent_pid"], qa
    # (3) the rule, unit level, on the real FrozenDataset: sha256 and record_count always,
    #     cut-off only when both sides have it, never refused only because one side lacks it
    import dataclasses
    from miner import dataset_authority as da
    fz = da.resolve_dataset_path(handed)             # resolve only; no freeze in this process
    assert fz.resolution_source == "explicit_version" and fz.last_draw is None, fz
    m = tcio()
    ca, cb = read_json(ctx_a), read_json(ctx_b)
    want = m.frozen_dataset_identity(fz)
    assert want["last_draw"] == raw["A"]["historical_cutoff"], "cut-off not recovered from the frozen bytes"
    assert m.context_matches(ca, want) == (True, "MATCH")
    assert m.context_matches(cb, want)[1] == "DATASET_SHA_MISMATCH"
    # frozen side cannot supply it (file gone): still accepted on sha + count
    gone = m.frozen_dataset_identity(dataclasses.replace(fz, path=os.path.join(d, "gone.json")))
    assert gone["last_draw"] is None and m.context_matches(ca, gone) == (True, "MATCH"), gone
    # frozen path now holds other bytes with another last draw: they are not used
    short = os.path.join(d, "short.json")
    with open(short, "w") as f:
        json.dump(REC_A[:-1], f)
    alt = m.frozen_dataset_identity(dataclasses.replace(fz, path=short))
    assert alt["last_draw"] is None, f"cut-off taken from bytes that are not the frozen sha: {alt['last_draw']}"
    assert m.context_matches(ca, alt) == (True, "MATCH")
    # context side lacks it: accepted on sha + count
    nocut = json.loads(json.dumps(ca))
    nocut["context_identity"]["historical_cutoff"] = None
    assert m.context_matches(nocut, want) == (True, "MATCH")
    # both have it and differ: refused; count differs: refused; sha differs: refused
    bad = json.loads(json.dumps(ca))
    bad["context_identity"]["historical_cutoff"] = {"date": "1999-01-01", "session": "midday"}
    assert m.context_matches(bad, want)[1] == "CUTOFF_MISMATCH"
    bad = json.loads(json.dumps(ca))
    bad["context_identity"]["dataset"]["record_count"] += 1
    assert m.context_matches(bad, want)[0] is False
    bad = json.loads(json.dumps(ca))
    bad["context_identity"]["dataset"]["sha256"] = "0" * 64
    assert m.context_matches(bad, want)[1] == "DATASET_SHA_MISMATCH"
    return ("WATCHER pointer freeze: fresh on A, stale on B; child freeze explicit_version with "
            "last_draw None: A accepted, Rule A on [6,32] (both paths), B refused [6,50]; "
            "cut-off compared only when both sides have it")


# ── landing script scripts/step0_landing_refresh.py ─────────────────────────────

_LAND = {}

LAND_CHILD = r'''
import importlib.util, json, os, sys
root, tree, ev, mode = sys.argv[1:5]
sys.path.insert(0, tree)
import trse_context_io as T
if mode in ("wrong_carry", "lock_race"):      # the carry runs but writes a changed entry
    _orig = T._tagged
    T._tagged = lambda e: dict(_orig(e), extra_key_added=1)
# [fix pass 2] more modes: hooks around the carry, the Step 0 run and the loader
import signal, time
extra = {}
_hist = T.history_path_for(os.path.join(tree, "trse_context.json"))
_carry = T.carry_legacy_windows
_A = []
def _holder(hp, go):                           # attack 2 N-a: holds the lock across the stop path
    with T._history_lock(hp):
        h = T._read_history(hp); go.set(); time.sleep(1.5)
        h["entries"].append({"who": "holder"}); T.write_json_atomic(hp, h)
def _publish_other():                          # [fix pass 3] atomically move the pointer to B
    import hashlib
    ptr = os.path.join(tree, "daily3_current.json")
    p = json.load(open(ptr))
    recs = json.load(open(os.path.join(tree, p["filename"])))
    recs[-1] = dict(recs[-1], draw=(int(recs[-1]["draw"]) + 1) % 1000)
    blob = json.dumps(recs).encode(); sha = hashlib.sha256(blob).hexdigest()
    name = f"daily3-20261128T000000000009Z-{sha[:12]}.json"
    open(os.path.join(tree, name), "wb").write(blob)
    p.update(version_id=name[:-len(".json")], filename=name, sha256=sha, size_bytes=len(blob))
    tmp = ptr + ".tmp"; json.dump(p, open(tmp, "w")); os.replace(tmp, ptr)
    extra["published"] = name
_GAP = {}
def _outside_step0():                          # [fix pass 3] Beta finding 4: a Step 0 in the gap
    import subprocess
    live = os.path.join(tree, "trse_context.json")
    ptr = json.load(open(os.path.join(tree, "daily3_current.json")))
    lk = os.path.realpath(T.context_lock_path(live)) if hasattr(T, "context_lock_path") else None
    pr = subprocess.Popen([sys.executable, os.path.join(tree, "trse_step0.py"), "--lottery-data",
                           os.path.join(tree, ptr["filename"]), "--output", live, "--k-clusters", "5",
                           "--recommended-window-size", "8", "--force", "--quiet"], cwd=tree,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    _GAP["p"] = pr
    end = time.time() + 180
    while time.time() < end and pr.poll() is None:
        try:
            fds = [os.path.realpath(os.readlink(f"/proc/{pr.pid}/fd/{x}"))
                   for x in os.listdir(f"/proc/{pr.pid}/fd")]
        except OSError:
            fds = []
        if lk and lk in fds:
            time.sleep(0.5)                    # it holds the lock file open: blocked in flock?
            if pr.poll() is None:
                extra["gap_step0"] = "blocked on the context lock"
                break
        time.sleep(0.05)
    else:
        extra["gap_step0"] = f"finished inside the gap (exit {pr.poll()})"
    extra["live_replaced_in_gap"] = json.load(open(live)).get("confirmed_windows") is None
def _carry_then(*a, **k):
    r = _carry(*a, **k)
    extra["lock_ino_after_carry"] = os.stat(T.history_lock_path(_hist)).st_ino
    if mode == "sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    if mode == "ctrlc":
        raise KeyboardInterrupt("test Ctrl-C after the carry")
    if mode == "sigterm":
        os.kill(os.getpid(), signal.SIGTERM); time.sleep(10)
    if mode == "live_change":
        with open(os.path.join(tree, "trse_context.json"), "a") as f:
            f.write("\n")
    if mode == "lock_race":
        import multiprocessing as mp
        go = mp.Event(); p = mp.Process(target=_holder, args=(_hist, go)); p.start(); go.wait(); _A.append(p)
    return r
T.carry_legacy_windows = _carry_then
if mode == "loader_refuses":
    T.load_accepted_context = lambda *a, **k: None
if mode == "ptr_after":                        # [fix pass 3] the pointer moves after the swap
    _cm = T.context_matches
    def _cm_then(*a, **k):
        if "published" not in extra:
            _publish_other()
        return _cm(*a, **k)
    T.context_matches = _cm_then
spec = importlib.util.spec_from_file_location("landing", os.path.join(tree, "scripts", "step0_landing_refresh.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
if mode.startswith("cand_"):                  # Step 0 ran, then its candidate's identity is edited
    _run = mod.subprocess.run
    def _run_then_edit(cmd, *a, **k):
        r = _run(cmd, *a, **k)
        outp = cmd[cmd.index("--output") + 1]
        c = json.load(open(outp)); i = c["context_identity"]
        if mode == "cand_sha":
            i["dataset"]["sha256"] = "0" * 64
        elif mode == "cand_count":
            i["dataset"]["record_count"] += 1
        elif mode == "cand_cutoff":
            i["historical_cutoff"] = {"date": "1999-01-01", "session": "midday"}
        elif mode == "cand_params":
            i["params"]["k_clusters"] = i["params"]["k_clusters"] + 1
        json.dump(c, open(outp, "w"), indent=2)
        return r
    mod.subprocess.run = _run_then_edit
if mode == "step0_in_gap":                     # [fix pass 3] at the swap's temp file: the end of the gap
    _mk = mod.tempfile.mkstemp
    def _mk_then(*a, **k):
        if str(k.get("prefix", "")).startswith(".trse_context.json.landing."):
            _outside_step0()
            raise RuntimeError("test stop just before the swap, with an outside Step 0 started "
                               "after the carry")
        return _mk(*a, **k)
    mod.tempfile.mkstemp = _mk_then
if mode == "ptr_before":                       # [fix pass 3] the pointer moves after Step 0 returned
    _run0 = mod.subprocess.run
    def _run_then_publish(cmd, *a, **k):
        r = _run0(cmd, *a, **k)
        _publish_other()
        return r
    mod.subprocess.run = _run_then_publish
try:
    rc = mod.main(["--root", tree, "--evidence-dir", ev, "--python", sys.executable])
except BaseException as e:
    rc = f"raised {type(e).__name__}: {e}"
if mode == "lock_race":
    import multiprocessing as mp
    b = mp.Process(target=T.append_history_entry, args=(_hist, {"who": "late"})); b.start(); b.join()
    for p in _A:
        p.join()
    found = []
    for p in (_hist, os.path.join(ev, "history.not_landed.json")):
        if os.path.exists(p):
            found += [e.get("who") or ("legacy" if "carried_from" in e else "?") for e in json.load(open(p))["entries"]]
    extra["found"] = found
if mode == "step0_in_gap":
    pr = _GAP.get("p")
    if pr is not None:
        o, _ = pr.communicate(timeout=300)
        extra["gap_step0_rc"] = pr.returncode
        extra["gap_step0_tail"] = o[-600:]
    live = os.path.join(tree, "trse_context.json")
    lc = json.load(open(live))
    extra["live_confirmed_windows"] = len(lc.get("confirmed_windows") or [])
    extra["live_has_identity"] = "context_identity" in lc
    extra["tree_history"] = (len(json.load(open(_hist))["entries"]) if os.path.exists(_hist) else None)
    _evh = os.path.join(ev, "history.not_landed.json")
    extra["evidence_history"] = len(json.load(open(_evh))["entries"]) if os.path.exists(_evh) else None
_lk = T.history_lock_path(_hist)
extra["lock_ino_end"] = os.stat(_lk).st_ino if os.path.lexists(_lk) else None
os.write(1, ("RESULT " + json.dumps({"rc": rc, "tcio": T.__file__, **extra}) + "\n").encode())
'''


def land_tree(tag, live_edit=None):
    """A scratch tree like the main tree at landing: code, miner/, manifest, a published
    synthetic dataset, and a pre-repair trse_context.json (no identity, 20 confirmed_windows)
    whose four fields equal what Step 0 gives on that dataset."""
    t = scratch(f"land_{tag}")
    for rel in ("trse_step0.py", "trse_context_io.py", os.path.join("scripts", "step0_landing_refresh.py")):
        os.makedirs(os.path.dirname(os.path.join(t, rel)) or t, exist_ok=True)
        shutil.copy(os.path.join(ROOT, rel), os.path.join(t, rel))
    shutil.copytree(os.path.join(ROOT, "miner"), os.path.join(t, "miner"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    os.makedirs(os.path.join(t, "agent_manifests"))
    shutil.copy(os.path.join(ROOT, "agent_manifests", "trse.json"), os.path.join(t, "agent_manifests"))
    v = make_pub(t, REC_A)
    if "base_ctx" not in _LAND:
        d = scratch("land_step0")
        outp = os.path.join(d, "c.json")
        rc, so, se = run_step0("patched", ["--lottery-data", v, "--output", outp, "--k-clusters", "5",
                                           "--recommended-window-size", "8", "--force"], d)
        assert rc == 0, f"Step 0 for the landing fixture: exit {rc}: {se.strip()[-300:]}"
        c = read_json(outp)
        c.pop("context_identity")
        c["confirmed_windows"] = legacy_entries(20)
        _LAND["base_ctx"] = c
    c = json.loads(json.dumps(_LAND["base_ctx"]))
    if live_edit:
        live_edit(c)
    write_json(os.path.join(t, "trse_context.json"), c)
    return t


def run_landing(tree, mode="plain"):
    res, so, ev = run_landing_res(tree, mode)
    return res["rc"], so, ev


def run_landing_res(tree, mode="plain", ev=None):
    """[fix pass 2] run_landing, returning the child's whole RESULT dict."""
    ev = ev or os.path.join(os.path.dirname(tree), os.path.basename(tree) + "_evidence")
    r, res, so, se = child(LAND_CHILD, [tree, ev, mode], cwd=tree, timeout=300)
    res = need(res, r, so, se, "landing child")
    assert os.path.realpath(res["tcio"]) == os.path.realpath(os.path.join(tree, "trse_context_io.py")), res
    return res, so, ev


def g_landing_refresh():
    m = tcio()
    rows = []
    # good: swapped, history holds all 20 legacy entries
    t = land_tree("good")
    live = os.path.join(t, "trse_context.json")
    s0 = sha256_path(live)
    legacy = read_json(live)["confirmed_windows"]
    rc, so, ev = run_landing(t)
    assert rc == 0 and "RESULT: DONE" in so, f"good tree: exit {rc}\n{so[-1500:]}"
    assert sha256_path(live) != s0 and sha256_path(live) == sha256_path(
        os.path.join(ev, "trse_context.candidate.json")), "good tree: live context is not the candidate"
    newc = read_json(live)
    assert "context_identity" in newc and "confirmed_windows" not in newc
    hist = m.history_path_for(live)
    ent = read_json(hist)["entries"]
    assert len(ent) == 20, f"good tree: history holds {len(ent)} of 20"
    for e, w in zip(ent, legacy):
        assert {k: v for k, v in e.items() if k != "carried_from"} == w and \
            e["carried_from"]["source"] == "legacy_trse_context", "good tree: entry not carried as is"
    rows.append("good")
    # one field different (value): stop, live byte-identical, no history left in the tree
    for tag, edit in (("conf", lambda c: c.__setitem__("regime_type_confidence",
                                                        c["regime_type_confidence"] + 0.01)),
                      ("ndraws_type", lambda c: c.__setitem__("n_draws", float(c["n_draws"]))),
                      ("rtype", lambda c: c.__setitem__("regime_type", c["regime_type"] + "_x"))):
        t = land_tree(tag, edit)
        live = os.path.join(t, "trse_context.json")
        s0 = sha256_path(live)
        rc, so, ev = run_landing(t)
        assert rc == 1, f"{tag}: exit {rc}, expected 1\n{so[-1200:]}"
        assert sha256_path(live) == s0, f"{tag}: live context changed after a four-field stop"
        assert "all four fields match" in so and "DIFFERENT" in so, f"{tag}: not stopped at the four fields"
        assert not os.path.lexists(m.history_path_for(live)), f"{tag}: history file left in the tree"
        assert "byte-identical to before: True" in so
        rows.append(tag)
    # failed carry (the lock file path is a directory: the carry raises): stop, live identical
    t = land_tree("carry_fail")
    live = os.path.join(t, "trse_context.json")
    os.makedirs(m.history_lock_path(m.history_path_for(live)))
    s0 = sha256_path(live)
    rc, so, ev = run_landing(t)
    assert rc == 1 and sha256_path(live) == s0, f"failed carry: exit {rc}, live changed={sha256_path(live) != s0}"
    assert "ALL FOUR MATCH" in open(os.path.join(ev, "four_field_check.txt")).read(), \
        "failed carry: did not reach the carry (four fields did not match)"
    assert not os.path.lexists(m.history_path_for(live)), "failed carry: history file left"
    rows.append("carry_fail")
    # carry ran but the entries are not the live entries: stop, live identical, history moved out
    t = land_tree("carry_wrong")
    live = os.path.join(t, "trse_context.json")
    s0 = sha256_path(live)
    rc, so, ev = run_landing(t, mode="wrong_carry")
    assert rc == 1 and sha256_path(live) == s0, f"wrong carry: exit {rc}"
    assert "every history entry" in so, f"wrong carry: not stopped at entry equality\n{so[-800:]}"
    assert not os.path.lexists(m.history_path_for(live)) and \
        os.path.isfile(os.path.join(ev, "history.not_landed.json")), "wrong carry: history not moved out"
    rows.append("carry_wrong")
    # a history file already exists: precondition stop, live identical
    t = land_tree("hist_exists")
    live = os.path.join(t, "trse_context.json")
    write_json(m.history_path_for(live), {"entries": []})
    s0 = sha256_path(live)
    rc, so, ev = run_landing(t)
    assert rc == 1 and sha256_path(live) == s0 and "no history file yet" in so, f"hist exists: exit {rc}"
    rows.append("hist_exists")
    return "landing script: " + ", ".join(rows) + " (stops exit 1, live byte-identical)"


# ── fix pass 1 units ────────────────────────────────────────────────────────────

def g_dedup_whole_entry():
    m = tcio()
    d = scratch("dedup")
    p = os.path.join(d, "trse_context.json")
    base = legacy_entries(2)
    same_ts = dict(base[0], window_size=99)                  # shares base[0]'s timestamp
    no_ts1 = {k: v for k, v in base[1].items() if k != "timestamp"}
    no_ts2 = dict(no_ts1, offset=777)
    twin = json.loads(json.dumps(base[1]))                   # exact copy of base[1]
    legacy = [base[0], same_ts, no_ts1, no_ts2, base[1], twin]
    write_json(p, ctx_dict(confirmed=legacy))
    hist = m.history_path_for(p)
    r = m.carry_legacy_windows(p, hist)
    ent = read_json(hist)["entries"]
    plain = [{k: v for k, v in e.items() if k != "carried_from"} for e in ent]
    assert int(r) == 6 and len(ent) == 6, f"carried {int(r)} / {len(ent)} of 6 (dedup dropped entries)"
    for w in legacy:
        assert plain.count(w) == legacy.count(w), f"entry {w.get('timestamp')} count differs"
    r2 = m.carry_legacy_windows(p, hist)
    assert int(r2) == 0 and len(read_json(hist)["entries"]) == 6, "second carry added entries"
    # across carries: the context gains an entry sharing a carried entry's timestamp, one more
    # with no timestamp, and a third copy of the twin; only those three are new
    late = [dict(base[0], window_size=55), dict(no_ts1, offset=888), json.loads(json.dumps(base[1]))]
    write_json(p, ctx_dict(confirmed=legacy + late))
    r3 = m.carry_legacy_windows(p, hist)
    ent = read_json(hist)["entries"]
    plain = [{k: v for k, v in e.items() if k != "carried_from"} for e in ent]
    assert int(r3) == 3 and len(ent) == 9, (f"later carry: {int(r3)} new, {len(ent)} in history "
                                           "(expected 3 new, 9 in all: dedup is not on the whole entry)")
    for w in legacy + late:
        assert plain.count(w) == (legacy + late).count(w), f"entry {w.get('timestamp')} count differs"
    return ("6 of 6 carried (shared timestamp, no timestamp, exact twins); second carry adds 0; "
            "later carry adds exactly the 3 new entries")


def g_carried_from_tag():
    m = tcio()
    d = scratch("tag")
    p = os.path.join(d, "trse_context.json")
    own = dict(legacy_entries(1)[0], dataset="orig", source="orig", carried_from="orig",
               record_kind="orig", context_accepted="orig")
    legacy = [own, 42]
    write_json(p, ctx_dict(confirmed=legacy))
    hist = m.history_path_for(p)
    m.carry_legacy_windows(p, hist)
    ent = read_json(hist)["entries"]
    e = [x for x in ent if isinstance(x, dict) and x.get("_fixture") == "legacy"]
    assert len(e) == 1, ent
    e = e[0]
    for k in ("dataset", "source", "carried_from", "record_kind", "context_accepted"):
        assert e[k] == "orig", f"carry overwrote the entry's own key {k}: {e[k]!r}"
    assert isinstance(e.get("carried_from_1"), dict) and e["carried_from_1"]["source"] == "legacy_trse_context"
    assert set(e) == set(own) | {"carried_from_1"}, f"extra keys {set(e) - set(own)}"
    nv = [x for x in ent if isinstance(x, dict) and "carried_value" in x]
    assert len(nv) == 1 and nv[0]["carried_value"] == 42 and nv[0]["carried_from"]["source"] == "legacy_trse_context", nv
    return "own keys kept; tag under carried_from_1; non-object kept as carried_value"


def g_carry_cap_count():
    m = tcio()
    rows = []
    for tag, ts in (("newer", "2027-01-01T00:00:{i:02d}"), ("older", "2001-01-01T00:00:{i:02d}")):
        d = scratch(f"cap_{tag}")
        p = os.path.join(d, "trse_context.json")
        write_json(p, ctx_dict(confirmed=legacy_entries(20)))
        hist = m.history_path_for(p)
        for i in range(50):
            m.append_history_entry(hist, {"timestamp": ts.format(i=i), "i": i})
        r = m.carry_legacy_windows(p, hist)
        h = read_json(hist)
        ent = h["entries"]
        in_file = sum(1 for e in ent if isinstance(e.get("carried_from"), dict))
        assert len(ent) == 50, len(ent)
        assert int(r) == in_file, f"{tag}: returned {int(r)} but {in_file} carried entries are in the file"
        assert r.kept + r.trimmed == 20 == r.added, f"{tag}: {r!r} kept {r.kept} trimmed {r.trimmed}"
        if tag == "newer":
            assert in_file == 0 and r.trimmed == 20 and h.get("legacy_trimmed_by_cap") == 20, (tag, r.trimmed, h.get("legacy_trimmed_by_cap"))
            assert [e["i"] for e in ent] == list(range(50)), "newer: Step 1 entries cut for older legacy ones"
        else:
            assert in_file == 20 and r.trimmed == 0 and r.trimmed_existing == 20, (tag, in_file, r.trimmed_existing)
            assert [e.get("i") for e in ent if "i" in e] == list(range(20, 50)), "older: wrong entries kept"
        tsl = [str(e.get("timestamp", "")) for e in ent]
        assert tsl == sorted(tsl), f"{tag}: history not in timestamp order after the merge"
        rows.append(f"{tag}:{int(r)} kept")
    return "return value = carried entries left after the cap; " + ", ".join(rows)


_LOCK_WORKER = r'''
import json, os, sys, time
root, ctx, hist, wid, n, mode, go = sys.argv[1:8]
sys.path.insert(0, root)
import trse_context_io as T
while not os.path.exists(go):
    time.sleep(0.001)
if mode == "carry":
    T.carry_legacy_windows(ctx, hist)
else:
    for i in range(int(n)):
        T.append_history_entry(hist, {"timestamp": f"2026-12-0{wid}T00:00:{i:02d}", "w": int(wid), "i": i})
os.write(1, b"RESULT {}\n")
'''


def g_history_lock():
    m = tcio()
    d = scratch("lock")
    p = os.path.join(d, "trse_context.json")
    write_json(p, ctx_dict(confirmed=legacy_entries(20)))
    hist = m.history_path_for(p)
    assert m.history_lock_path(hist) == hist + ".lock"
    wp = os.path.join(TMP, "lock_worker.py")
    with open(wp, "w") as f:
        f.write(_LOCK_WORKER)
    go = os.path.join(d, "go")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    procs = [subprocess.Popen([PY, wp, ROOT, p, hist, str(w), "5", "append", go], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) for w in range(1, 7)]
    procs += [subprocess.Popen([PY, wp, ROOT, p, hist, "0", "0", "carry", go], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(3)]
    time.sleep(1.5)                       # all imported and spinning
    open(go, "w").close()
    for pr in procs:
        o, e = pr.communicate(timeout=120)
        assert pr.returncode == 0, e.decode()[-400:]
    ent = read_json(hist)["entries"]
    legacy = [e for e in ent if isinstance(e.get("carried_from"), dict)]
    app = sorted((e["w"], e["i"]) for e in ent if "w" in e)
    assert len(legacy) == 20, f"{len(legacy)} of 20 legacy entries (lost or doubled by concurrent writers)"
    assert app == [(w, i) for w in range(1, 7) for i in range(5)], f"{len(app)} of 30 appends kept"
    assert len(ent) == 50 and os.path.isfile(m.history_lock_path(hist))
    assert not [f for f in os.listdir(d) if f.endswith(".tmp")], "temp file left"
    return "6 appenders x 5 + 3 concurrent carries: 30 appends + 20 legacy, none lost or doubled"


def g_params_exact():
    m = tcio()
    ident = identity_for(DS_A)
    di = m.dataset_identity(DS_A)
    c = ctx_dict(identity=ident)
    assert m.context_matches(c, di, params={"k_clusters": 5, "recommended_window_size": 8}) == (True, "MATCH")
    for bad in (5.9, 5.0, "5", True):
        ok, why = m.context_matches(c, di, params={"k_clusters": bad, "recommended_window_size": 8})
        assert ok is False and why == "PARAMS_MISMATCH", f"k_clusters {bad!r} matched a stored 5"
    # through WATCHER: a caller k_clusters of 5.0 is not the stored 5 -> Step 0 runs
    t = watcher_root(ctx=ctx_dict(identity=identity_for(DS_A)))
    set_old(os.path.join(t, "trse_context.json"))
    r = run_watch(t, params={"k_clusters": 5.0})
    assert r["identity_check"][0] is False and "PARAMS_MISMATCH" in r["identity_check"][1], r["identity_check"]
    assert len(r["calls"]) == 1, "WATCHER skipped Step 0 with caller k_clusters 5.0"
    return "5 matches; 5.9, 5.0, '5', True -> PARAMS_MISMATCH; WATCHER runs Step 0 for 5.0"


# ═════════════════════════════════════════════════════════════════════════════
# [fix pass 2, 2026-11-28] attack 2 K1-K5 and N-a
# ═════════════════════════════════════════════════════════════════════════════

# Step 0 in a child; a publish lands right after Step 0 first opens the dataset (the open
# file keeps the old bytes, any later open sees the new file). argv: ROOT ds_a ds_b out
ONEREAD_CHILD = r'''
import builtins, json, os, shutil, sys
root, alias, b_src, outp = sys.argv[1:5]
sys.path.insert(0, root)
res = {}
try:
    import trse_step0, trse_context_io as T
    _open = builtins.open; fired = []
    def open_then_publish(file, *a, **k):
        f = _open(file, *a, **k)
        if not fired and os.path.abspath(str(file)) == os.path.abspath(alias):
            fired.append(1)
            shutil.copy(b_src, alias + ".new"); os.replace(alias + ".new", alias)
        return f
    builtins.open = open_then_publish
    rc = trse_step0.main(["--lottery-data", alias, "--output", outp, "--k-clusters", "5",
                          "--recommended-window-size", "8", "--force", "--quiet"])
    builtins.open = _open
    ctx = json.load(open(outp))
    res = {"rc": rc, "fired": bool(fired), "n_draws": ctx["n_draws"],
           "id_count": ctx["context_identity"]["dataset"]["record_count"],
           "id_sha": ctx["context_identity"]["dataset"]["sha256"],
           "matches_b": list(T.context_matches(ctx, T.dataset_identity(alias),
                                               params={"k_clusters": 5, "recommended_window_size": 8}))}
except BaseException as e:
    import traceback
    res = {"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
'''


def g_step0_one_read():
    d = scratch("oneread")
    alias = os.path.join(d, "daily3.json")
    a_recs = make_draws(7, 1200)
    write_json(alias, a_recs)
    a_sha = sha256_path(alias)
    b_src = os.path.join(d, "B.json")
    write_json(b_src, make_draws(8, 1300))
    r, res, so, se = child(ONEREAD_CHILD, [alias, b_src, os.path.join(d, "c.json")], cwd=d)
    res = need(res, r, so, se, "one-read child")
    assert res["rc"] == 0 and res["fired"], res
    assert res["n_draws"] == res["id_count"] == 1200, \
        (f"context built on {res['n_draws']} draws but stamped with {res['id_count']} records "
         f"(Step 0 read the dataset twice; attack 2 K1)")
    assert res["id_sha"] == a_sha, "identity sha256 is not the sha256 of the draws Step 0 used"
    assert res["matches_b"][0] is False, f"context accepted for the file published after the read: {res['matches_b']}"
    return "publish after the first open: n_draws = stamped record_count = 1200, sha256 = A's; refused for B"


def g_step0_carry_failure_keeps_context():
    """Step 0's own F3 promise (trse_step0.py, carry before save): if the carry fails, the
    old context is not overwritten (attack 2 M7)."""
    m = tcio()
    d = scratch("g6fail")
    p = os.path.join(d, "trse_context.json")
    write_json(p, ctx_dict(confirmed=legacy_entries(20)))
    os.makedirs(m.history_lock_path(m.history_path_for(p)))      # the carry raises
    s0 = sha256_path(p)
    rc, so, se = run_step0("patched", expected_argv(DS_A) + ["--force"], d)
    assert rc == 1, f"Step 0 exit {rc} after a failed carry (expected 1)"
    assert sha256_path(p) == s0, "Step 0 overwrote the context after a failed carry (history lost)"
    assert "context NOT overwritten" in se, f"no 'context NOT overwritten' message: {se.strip()[-300:]}"
    assert not os.path.lexists(m.history_path_for(p))
    return "carry fails -> exit 1, context byte-identical, message printed"


def _fake_proc(argv, cwd, env_extra=None, wait_open=None):
    env = dict(os.environ, **(env_extra or {}))
    pr = subprocess.Popen([PY, "-c", argv[0]] + argv[1:], cwd=cwd, env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    end = time.time() + 20
    while time.time() < end:
        try:
            if wait_open is None:
                if os.readlink(f"/proc/{pr.pid}/exe"):
                    time.sleep(0.3)
                    break
            elif any(os.path.realpath(os.readlink(f"/proc/{pr.pid}/fd/{fd}")) == os.path.realpath(wait_open)
                     for fd in os.listdir(f"/proc/{pr.pid}/fd")):
                break
        except OSError:
            pass
        time.sleep(0.05)
    return pr


def g_landing_busy():
    """The busy-process precondition sees a pipeline process whose working directory is
    outside the tree (attack 2 K4): by command line and by open files."""
    home = os.path.expanduser("~")
    sleeper = "import time; time.sleep(120)"
    holder = "import os, time; f = open(os.environ['F']); time.sleep(120)"
    rows = []
    t = land_tree("busy")
    live = os.path.join(t, "trse_context.json")
    s0 = sha256_path(live)
    other = scratch("busy_other")
    cases = (("cwd in tree (-m agents.watcher_agent)", [sleeper, "agents.watcher_agent"], None, None, t),
             ("argv trse_step0", [sleeper, os.path.join(t, "trse_step0.py")], None, None),
             ("argv watcher_agent", [sleeper, os.path.join(t, "agents", "watcher_agent.py")], None, None),
             ("open live context", [holder, "plain"], {"F": live}, live),
             ("open file in tree", [holder, os.path.join(other, "window_optimizer.py")],
              {"F": os.path.join(t, "daily3.json")}, os.path.join(t, "daily3.json")))
    for i, (tag, argv, envx, wo, *cwd) in enumerate(cases):
        where = cwd[0] if cwd else home
        pr = _fake_proc(argv, where, envx, wo)
        try:
            assert os.path.realpath(os.readlink(f"/proc/{pr.pid}/cwd")) == os.path.realpath(where)
            res, so, ev = run_landing_res(t, ev=os.path.join(TMP, f"busy_ev_{i}"))
        finally:
            pr.kill(); pr.wait()
        assert res["rc"] == 1, f"{tag}: process from ~ not seen, exit {res['rc']}"
        assert f"pid {pr.pid} " in so and "check failed: no watcher_agent" in so, f"{tag}: not stopped at the busy check"
        assert sha256_path(live) == s0 and not os.path.lexists(tcio().history_path_for(live)), tag
        rows.append(tag)
    # control: the same kind of process on another tree is not a hit
    pr = _fake_proc([sleeper, os.path.join(other, "trse_step0.py")], home)
    try:
        res, so, ev = run_landing_res(t, ev=os.path.join(TMP, "busy_ev_control"))
    finally:
        pr.kill(); pr.wait()
    assert res["rc"] == 0 and f"pid {pr.pid} " not in so, f"control (other tree) stopped the refresh: exit {res['rc']}"
    return "cwd in tree and from ~: " + ", ".join(rows) + " -> stop; another tree's process -> no stop"


def g_landing_guards():
    """Guards a good run never trips (attack 2 M2, M3, M4, M9): each is made to trip."""
    rows = []
    for mode, msg, want_rc in (
            ("cand_sha", "check failed: candidate identity sha256 = pointer sha256", 1),
            ("cand_count", "check failed: candidate identity record_count = pointer record_count", 1),
            ("cand_cutoff", "check failed: candidate cut-off = pointer last draw", 1),
            ("cand_params", "check failed: candidate identity params = manifest params", 1),
            ("live_change", "check failed: live context still unchanged just before the swap", 1),
            ("loader_refuses", "check failed: Step 1 loader accepts it", 3)):
        t = land_tree(mode)
        live = os.path.join(t, "trse_context.json")
        s0 = sha256_path(live)
        res, so, ev = run_landing_res(t, mode)
        assert res["rc"] == want_rc, f"{mode}: exit {res['rc']}, expected {want_rc}\n{so[-800:]}"
        assert msg in so, f"{mode}: did not stop at '{msg}'\n{so[-800:]}"
        cand = os.path.join(ev, "trse_context.candidate.json")
        if want_rc == 1:
            assert sha256_path(live) != sha256_path(cand), f"{mode}: live replaced"
            if mode != "live_change":
                assert sha256_path(live) == s0, f"{mode}: live changed"
            assert "RESULT: STOPPED" in so
        else:
            assert sha256_path(live) == sha256_path(cand) and "RESULT: REPLACED BUT" in so, mode
        rows.append(mode)
    return "each guard trips its own STOP: " + ", ".join(rows)


def g_landing_interrupt():
    """Ctrl-C and SIGTERM after the carry: undo, RESULT: STOPPED, exit 1, live identical,
    the lock file left as it was, and a plain rerun is not blocked (attack 2 K2)."""
    m = tcio()
    rows = []
    for mode, name in (("ctrlc", "KeyboardInterrupt"), ("sigterm", "SIGTERM")):
        t = land_tree(mode)
        live = os.path.join(t, "trse_context.json")
        hist = m.history_path_for(live)
        s0 = sha256_path(live)
        res, so, ev = run_landing_res(t, mode)
        assert res["rc"] == 1, f"{mode}: {res['rc']!r} (expected exit 1)"
        assert "RESULT: STOPPED" in so and name in so, f"{mode}: no RESULT: STOPPED line naming {name}"
        assert sha256_path(live) == s0, f"{mode}: live changed"
        assert not os.path.lexists(hist), f"{mode}: history file left in the tree"
        assert os.path.isfile(os.path.join(ev, "history.not_landed.json")), f"{mode}: history not in the evidence"
        assert os.path.isfile(os.path.join(ev, "EVIDENCE.sha256")), f"{mode}: no EVIDENCE.sha256"
        assert res.get("lock_ino_end") is not None and res["lock_ino_end"] == res.get("lock_ino_after_carry"), \
            f"{mode}: lock file removed or replaced by the stop path ({res.get('lock_ino_after_carry')} -> {res.get('lock_ino_end')})"
        r2, so2, _ = run_landing_res(t, ev=os.path.join(TMP, f"int_rerun_{mode}"))
        assert r2["rc"] == 0 and "RESULT: DONE" in so2, f"{mode}: rerun exit {r2['rc']}"
        rows.append(mode)
    return ", ".join(rows) + ": exit 1, RESULT: STOPPED, history to evidence, lock kept, rerun exit 0"


def g_landing_xdev():
    """--evidence-dir on another filesystem (tmpfs /dev/shm), a stop after the carry (K3)."""
    m = tcio()
    shm = "/dev/shm"
    if not os.path.isdir(shm) or not os.access(shm, os.W_OK):
        raise Unavailable("/dev/shm not writable")
    t = land_tree("xdev")
    if os.stat(shm).st_dev == os.stat(t).st_dev:
        raise Unavailable("/dev/shm is on the same filesystem as the tree")
    ev = tempfile.mkdtemp(prefix="step0_fix2_xdev_", dir=shm)
    os.rmdir(ev)
    try:
        live = os.path.join(t, "trse_context.json")
        s0 = sha256_path(live)
        res, so, _ = run_landing_res(t, "wrong_carry", ev=ev)
        assert res["rc"] == 1 and "RESULT: STOPPED" in so, f"exit {res['rc']}\n{so[-800:]}"
        assert "every history entry" in so and sha256_path(live) == s0
        assert not os.path.lexists(m.history_path_for(live)), "history file left in the tree"
        assert os.path.isfile(os.path.join(ev, "history.not_landed.json")), "history not moved to the evidence"
        assert "byte-identical to before: True" in so
        r2, so2, _ = run_landing_res(t, ev=os.path.join(TMP, "xdev_rerun"))
        assert r2["rc"] == 0, f"rerun exit {r2['rc']}"
    finally:
        shutil.rmtree(ev, ignore_errors=True)
    return "evidence on tmpfs: stop exit 1, history moved across filesystems, rerun exit 0"


def g_landing_lock_race():
    """Attack 2 N-a through the landing stop path: writer A holds the history lock across
    the stop, writer B appends after it. Every entry is kept and the lock file is never
    removed."""
    t = land_tree("lockrace")
    live = os.path.join(t, "trse_context.json")
    s0 = sha256_path(live)
    res, so, ev = run_landing_res(t, "lock_race")
    assert res["rc"] == 1 and sha256_path(live) == s0, f"exit {res['rc']}"
    f = res.get("found") or []
    assert "holder" in f and "late" in f, f"lost update: entries {sorted(set(f))} (holder, late expected)"
    assert f.count("legacy") == 20, f"{f.count('legacy')} legacy entries kept (20 expected)"
    assert res["lock_ino_end"] == res["lock_ino_after_carry"], "lock file removed or replaced"
    assert "LEFT in the tree" in so, "stop path did not report the other writer's history"
    return "A and B entries both kept, 20 legacy kept, lock file never removed"


# ── fix pass 3 (Beta R2 findings 2-5, Q5; attack 3 N2) ──────────────────────────

def g5_watcher_overrides():
    """Beta R2 finding 2 and Q5: freshness and the command use ONE resolved Step 0 invocation.
    Each arm checks both the decision (skip / dispatch) and the argv dispatched."""
    rows = []
    ctx_default = lambda t: os.path.join(t, "trse_context.json")
    # (o1) Beta case 1: explicit dataset B, an A context -> must dispatch, on B
    t = watcher_root(ctx=ctx_dict(identity=identity_for(DS_A)))
    set_old(ctx_default(t))
    r = run_watch(t, params={"lottery_data": DS_B})
    assert len(r["calls"]) == 1, (f"(o1) explicit dataset B with an A context was not dispatched "
                                  f"(Beta case 1): {r['result']}")
    assert r["calls"][0][2:] == expected_argv(DS_B, ctx_default(t)), r["calls"][0][2:]
    assert r["identity_check"][0] is False and "DATASET_SHA_MISMATCH" in r["identity_check"][1], r["identity_check"]
    rows.append("o1 B-on-A dispatched")
    # (o2) Beta case 2: explicit dataset B, a B context -> fresh, skipped, nothing dispatched
    t = watcher_root(ctx=ctx_dict(identity=identity_for(DS_B)))
    set_new(ctx_default(t))
    r = run_watch(t, params={"lottery_data": DS_B})
    assert r["calls"] == [] and r["result"].get("skipped") is True, \
        f"(o2) explicit dataset B with a B context was not skipped (Beta case 2): {r['result']}"
    assert r["identity_check"][0] is True and DS_B in r["identity_check"][1], r["identity_check"]
    rows.append("o2 B-on-B skipped")
    # (o3) Beta case 3: output override to a missing file, an A context at the default -> dispatch
    t = watcher_root(ctx=ctx_dict(identity=identity_for(DS_A)))
    set_old(ctx_default(t))
    newout = os.path.join(t, "elsewhere", "ctx_new.json")
    r = run_watch(t, params={"output": newout})
    assert len(r["calls"]) == 1, (f"(o3) output override to a missing file was skipped "
                                  f"(Beta case 3): {r['result']}")
    assert r["calls"][0][2:] == expected_argv(r["frozen_path"], newout), r["calls"][0][2:]
    assert "Output missing" in r["identity_check"][1], r["identity_check"]
    rows.append("o3 missing-output dispatched")
    # (o4) relative output override to a fresh A context, nothing at the default -> skipped
    t = watcher_root()
    os.makedirs(os.path.join(t, "sub"))
    write_json(os.path.join(t, "sub", "ctx2.json"), ctx_dict(identity=identity_for(DS_A)))
    r = run_watch(t, params={"output": "sub/ctx2.json"})
    assert r["calls"] == [] and r["result"].get("skipped") is True, \
        f"(o4) a fresh context at the overridden output was not read: {r['result']}"
    rows.append("o4 override read")
    # (o5) forced, relative output override -> the argv carries the absolute output path
    t = watcher_root(ctx=ctx_dict(identity=identity_for(DS_A)))
    r = run_watch(t, params={"output": "sub/forced.json"}, force=True)
    assert len(r["calls"]) == 1 and r["calls"][0][2:] == expected_argv(
        r["frozen_path"], os.path.join(t, "sub", "forced.json")), r["calls"]
    rows.append("o5 forced argv absolute")
    return "; ".join(rows)


def _pointer_root(kind):
    """A WATCHER root holding a published dataset (alias + pointer), then the pointer made
    `kind`: ok, missing, notjson, nofields, novfile."""
    t = watcher_root()
    v = make_pub(t, REC_A)
    write_json(os.path.join(t, "trse_context.json"), ctx_dict(identity=identity_for(v)))
    ptr = os.path.join(t, "daily3_current.json")
    if kind == "missing":
        os.unlink(ptr)
    elif kind == "notjson":
        with open(ptr, "w") as f:
            f.write("{not json")
    elif kind == "nofields":
        write_json(ptr, {"manifest_schema_version": 1})
    elif kind == "novfile":
        os.unlink(v)
    return t, v


def g5_watcher_pointer():
    """Beta R2 finding 3, attack 3 N3, Q5: a missing or malformed pointer, with NO prefreeze
    (WATCHER resolves the pointer itself), gives the clean P0.5 block before any dispatch -
    never a traceback - forced or not. Control: a good pointer freezes and skips."""
    rows, generic = [], {}
    for kind in ("missing", "notjson", "nofields", "novfile"):
        for force in (False, True):
            t, v = _pointer_root(kind)
            r = run_watch(t, freeze="-", force=force, probe=True)    # need(): a traceback FAILS here
            res = r["result"]
            assert r["calls"] == [], f"({kind}, force={force}) dispatched on a bad pointer"
            assert res.get("blocked_by") == "dataset_authority_p0_5" and res.get("success") is False, \
                f"({kind}, force={force}) not the clean P0.5 block: {res}"
            assert str(res.get("error", "")).startswith("DATASET_AUTHORITY_P0_5:"), res
            ic = r["identity_check"]
            assert ic[2] is True and ic[1].startswith("HARD: DATASET_AUTHORITY_P0_5:"), ic
            rows.append(f"{kind}{'/F' if force else ''}")
            generic[kind] = r["generic_get_step_io"]
    t, v = _pointer_root("ok")
    r = run_watch(t, freeze="-")
    assert r["frozen_path"] == v and r["calls"] == [] and r["result"].get("skipped") is True, \
        f"(ok) good pointer: frozen {r['frozen_path']} result {r['result']}"
    rows.append("ok skipped")
    return ("P0.5 block, no dispatch: " + ", ".join(rows) +
            f"; generic get_step_io_from_manifest on a bad pointer (base, unchanged): {generic}")


def g_landing_pointer_move():
    """Beta R2 finding 5, Q5: the pointer moves after Step 0 returned -> stop BEFORE the swap
    (exit 1, live byte-identical, history undone). It moves after the swap -> the explicit
    after-swap outcome (exit 3, history kept)."""
    m = tcio()
    t = land_tree("ptr_before")
    live = os.path.join(t, "trse_context.json")
    s0 = sha256_path(live)
    res, so, ev = run_landing_res(t, "ptr_before")
    assert res.get("published"), "the pointer was not moved"
    assert res["rc"] == 1, f"pointer moved before the swap: exit {res['rc']} (1 expected)\n{so[-900:]}"
    assert "check failed: pointer still names the dataset Step 0 used, just before the swap" in so, so[-900:]
    assert sha256_path(live) == s0 and "byte-identical to before: True" in so, "live changed"
    assert not os.path.lexists(m.history_path_for(live)) and \
        len(read_json(os.path.join(ev, "history.not_landed.json"))["entries"]) == 20, "history not undone"
    t = land_tree("ptr_after")
    live = os.path.join(t, "trse_context.json")
    res, so, ev = run_landing_res(t, "ptr_after")
    assert res.get("published") and res["rc"] == 3, f"pointer moved after the swap: exit {res['rc']}\n{so[-900:]}"
    assert "check failed: Step 1 loader accepts it" in so and "RESULT: REPLACED BUT" in so
    assert sha256_path(live) == sha256_path(os.path.join(ev, "trse_context.candidate.json"))
    assert len(read_json(m.history_path_for(live))["entries"]) == 20, "history not kept after exit 3"
    return "before the swap: exit 1, live identical, 20 to evidence; after the swap: exit 3, 20 kept"


def g_landing_context_lock():
    """Beta R2 finding 4, Q5: Beta's interleaving with a REAL Step 0 started after the landing's
    carry, at the last moment before the swap (so the whole carry-to-replace gap is covered).
    Under the context lock that Step 0 waits; the landing stops and undoes; then that Step 0
    carries and replaces. The 20 entries stay in the tree."""
    m = tcio()
    t = land_tree("ctxlock")
    live = os.path.join(t, "trse_context.json")
    res, so, ev = run_landing_res(t, "step0_in_gap")
    assert res["rc"] == 1 and "RESULT: STOPPED" in so, f"exit {res['rc']}\n{so[-900:]}"
    assert res.get("gap_step0") == "blocked on the context lock", \
        f"the outside Step 0 was not held by the context lock: {res.get('gap_step0')}"
    assert res.get("live_replaced_in_gap") is False, "the outside Step 0 replaced the context in the gap"
    assert res.get("gap_step0_rc") == 0, f"outside Step 0 exit {res.get('gap_step0_rc')}: {res.get('gap_step0_tail')}"
    assert res.get("live_has_identity") and res.get("live_confirmed_windows") == 0, res
    assert res.get("tree_history") == 20, (f"entries in the tree's history file: {res.get('tree_history')} "
                                           f"(20 expected; evidence holds {res.get('evidence_history')})")
    assert os.path.isfile(m.context_lock_path(live)), "context lock file removed"
    return ("outside Step 0 waited on the context lock through the landing's undo, then carried: "
            f"tree history {res['tree_history']}, evidence {res.get('evidence_history')}")


def _land_raw(tree, mode, ev):
    r, res, so, se = child(LAND_CHILD, [tree, ev, mode], cwd=tree, timeout=300)
    return r, res, so


def _undo_cmd(tree, ev):
    r = subprocess.run([PY, os.path.join(tree, "scripts", "step0_landing_refresh.py"), "--root", tree,
                        "--undo-interrupted", ev], cwd=tree, capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"))
    return r.returncode, r.stdout + r.stderr


def g_landing_interrupted_run():
    """Attack 3 N2, Beta Q4: SIGKILL after the carry and exit 3. The rerun names what the last
    run left; --undo-interrupted finishes a killed run's undo, and refuses a finished run or a
    replaced context; a plain rerun then lands all 20."""
    m = tcio()
    t = land_tree("kill")
    live = os.path.join(t, "trse_context.json")
    hist = m.history_path_for(live)
    s0 = sha256_path(live)
    evb = os.path.join(t, "logs", "e2e_session")
    ev1 = os.path.join(evb, "step0_landing_refresh_T1")
    r, res, so = _land_raw(t, "sigkill", ev1)
    assert r == -9 and res is None, f"not killed: rc {r}"
    assert os.path.isfile(hist) and sha256_path(live) == s0, "state after the kill is not carry-only"
    # a plain rerun stops at the precondition and says what the last run left
    res2, so2, _ = run_landing_res(t, ev=os.path.join(evb, "step0_landing_refresh_T2"))
    assert res2["rc"] == 1 and "has no RESULT line" in so2 and f"--undo-interrupted {ev1}" in so2, so2[-900:]
    assert not os.path.exists(os.path.join(evb, "step0_landing_refresh_T2")), "precondition stop made a folder"
    # the killed run's folder: undone
    rc, o = _undo_cmd(t, ev1)
    assert rc == 0 and "UNDONE" in o, o
    assert not os.path.lexists(hist) and len(read_json(os.path.join(ev1, "history.not_landed.json"))["entries"]) == 20
    assert sha256_path(live) == s0
    res3, so3, _ = run_landing_res(t, ev=os.path.join(evb, "step0_landing_refresh_T3"))
    assert res3["rc"] == 0 and len(read_json(hist)["entries"]) == 20, so3[-600:]
    # a finished run (RESULT line): the undo refuses it and changes nothing
    s3 = sha256_path(live)
    rc, o = _undo_cmd(t, os.path.join(evb, "step0_landing_refresh_T3"))
    assert rc == 1 and "has a RESULT line" in o and os.path.isfile(hist) and sha256_path(live) == s3, o
    # killed, then the live context changed: the undo refuses and leaves the history in place
    t = land_tree("kill2")
    live = os.path.join(t, "trse_context.json")
    hist = m.history_path_for(live)
    ev1 = os.path.join(t, "logs", "e2e_session", "step0_landing_refresh_T1")
    r, res, so = _land_raw(t, "sigkill", ev1)
    assert r == -9
    with open(live, "a") as f:
        f.write("\n")
    rc, o = _undo_cmd(t, ev1)
    assert rc == 1 and "is not the killed run's before value" in o and os.path.isfile(hist), o
    # exit 3: the rerun says the landing is done but not verified, and stops
    t = land_tree("exit3")
    evb = os.path.join(t, "logs", "e2e_session")
    res, so, _ = run_landing_res(t, "ptr_after", ev=os.path.join(evb, "step0_landing_refresh_T1"))
    assert res["rc"] == 3 and "do not rerun" in so, so[-600:]
    res2, so2, _ = run_landing_res(t, ev=os.path.join(evb, "step0_landing_refresh_T2"))
    assert res2["rc"] == 1 and "ended with exit 3" in so2 and "landing is done but not" in so2, so2[-900:]
    return ("SIGKILL: rerun names the killed run, --undo-interrupted undoes it (refuses a finished run "
            "and a replaced context), rerun lands 20; exit 3: rerun says done-not-verified and stops")


SPAN_CHILD = r'''
import fcntl, json, os, sys
root, d, ds = sys.argv[1:4]
sys.path.insert(0, root)
res = {}
try:
    import trse_context_io as T, trse_step0 as S
    out = os.path.join(d, "trse_context.json")
    seen = {}
    def probe(tag):                     # another open file description: flock conflicts if held
        fd = os.open(T.context_lock_path(out), os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); seen[tag] = "free"
        except BlockingIOError:
            seen[tag] = "held"
        finally:
            os.close(fd)
    _c = T.carry_legacy_windows
    def c(*a, **k):
        probe("carry"); return _c(*a, **k)
    T.carry_legacy_windows = c
    _s = S.save_context
    def sv(*a, **k):
        probe("replace"); return _s(*a, **k)
    S.save_context = sv
    rc = S.main(["--lottery-data", ds, "--output", out, "--force", "--quiet"])
    probe("after")
    res = {"rc": rc, "seen": seen, "carried": len(json.load(open(T.history_path_for(out)))["entries"])}
except BaseException as e:
    import traceback
    res = {"exc": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
'''


def g_step0_lock_span():
    """Beta R2 finding 4: Step 0 holds the context lock at its carry AND at its replace, and
    releases it after (probed from a second open file description inside the real main())."""
    d = scratch("span")
    write_json(os.path.join(d, "trse_context.json"), ctx_dict(confirmed=legacy_entries(3)))
    r, res, so, se = child(SPAN_CHILD, [d, DS_A], cwd=d)
    res = need(res, r, so, se, "lock-span child")
    assert res["rc"] == 0 and res["carried"] == 3, res
    assert res["seen"] == {"carry": "held", "replace": "held", "after": "free"}, \
        f"context lock at carry / replace / after: {res['seen']}"
    return "context lock held at the carry and at the replace, free after; 3 entries carried"


def g_write_atomic():
    """write_json_atomic replaces the file (a new inode) and never writes in place
    (attack 2 M5): a reader holding the old file still reads the old whole JSON."""
    m = tcio()
    d = scratch("atomic")
    p = os.path.join(d, "h.json")
    m.write_json_atomic(p, {"v": 1, "pad": "x" * 100000})
    ino0 = os.stat(p).st_ino
    with open(p) as old:
        m.write_json_atomic(p, {"v": 2})
        assert os.stat(p).st_ino != ino0, "written in place (same inode): a reader can see a part file"
        assert json.load(old)["v"] == 1, "the old file's bytes changed under a reader"
    assert read_json(p) == {"v": 2}
    assert not [x for x in os.listdir(d) if x.endswith(".tmp")], "temp file left"
    return "new inode per write; an open reader keeps the old whole file"


# ═════════════════════════════════════════════════════════════════════════════
# Harness self-checks (run first): the control really is BASE and reproduces today's faults
# ═════════════════════════════════════════════════════════════════════════════

def h_control_reproduces_base():
    # BASE refuses the manifest argv (audit F1) ...
    base_m = json.loads(git_show("agent_manifests/trse.json"))
    argv = []
    for k, v in base_m["default_params"].items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    rc, so, se = run_step0("control", argv, scratch("h_f1"))
    assert rc == 2 and "unrecognized arguments" in se, f"BASE F1 not reproduced: rc={rc}"
    # ... and BASE's partition and bayesian paths apply Rule A to an other-dataset context
    p = ctx_file(scratch("h_ra"), identity={"note": "ignored by BASE"})
    assert run_bayes("control", p)["max"] == 32
    assert run_part("control", p)["max"] == 32
    return "BASE: F1 exit 2 reproduced; Rule A applies to any v1.15 context in both paths"


def snapshot_repo():
    r = subprocess.run(["git", "status", "--porcelain", "--ignored"], cwd=ROOT,
                       capture_output=True, text=True)
    main = {}
    for rel in ("trse_context.json", "optuna_studies"):
        p = os.path.join(MAIN_TREE, rel)
        if os.path.isdir(p):
            main[rel] = sorted(os.listdir(p))
        elif os.path.exists(p):
            main[rel] = os.stat(p).st_mtime_ns
    return set(r.stdout.splitlines()), main


GATES = [
    ("H0 control is BASE and reproduces today's faults", h_control_reproduces_base),
    ("G1 WATCHER builds an accepted Step 0 command", g1_command),
    ("G2 Step 0 writes the artifact with context_identity", g2_artifact),
    ("G3 trse.json: exactly three keys removed", g3_manifest),
    ("G4 Step 1 write-back leaves the context untouched", g4_writeback),
    ("G4-cap history keeps the last 50", g4_cap50),
    ("G5 WATCHER freshness by identity (run_step)", g5_watcher_freshness),
    ("G5-script trse_step0 freshness by identity", g5_script_freshness),
    ("G5-unit context_matches reasons", g5_context_matches_unit),
    ("G6 history survives a refresh", g6_refresh_keeps_history),
    ("G6-idem carry is idempotent", g6_carry_idempotent),
    ("G6-evict carry stays a no-op after cap eviction", g6_carry_after_cap_eviction),
    ("G7 identity is right", g7_identity),
    ("G8 Step 0 failure takes the skip path", g8_failure_skip),
    ("G8-bayes refused context -> default bounds", g8_refused_bayesian),
    ("G8-part refused context -> default bounds (fork child)", g8_refused_partition),
    ("G9-bayes parity vs BASE", g9_parity_bayesian),
    ("G9-part parity vs BASE (fork child)", g9_parity_partition),
    ("G9-loader both paths use the shared loader", g9_shared_loader),
    ("G9-step0 regime fields equal BASE", g9_step0_fields),
    ("G9-diff Rule A text byte-identical", g9_diff_shape),
    ("G10 failed write-back is non-fatal (logger)", g10_logger),
    # [sync pass 2026-11-28]
    ("G8-gap8 WATCHER child freeze (last_draw None): same file accepted, other refused", g8_watcher_children_frozen),
    ("L1 landing script stops before the swap; good run swaps and carries all", g_landing_refresh),
    ("F1-dedup carry dedups on the whole entry", g_dedup_whole_entry),
    ("F1-tag carry tags under carried_from, own keys kept", g_carried_from_tag),
    ("F1-cap carry return value = entries kept after the cap", g_carry_cap_count),
    ("F1-lock concurrent writers keep every entry", g_history_lock),
    ("F1-params param compare is exact", g_params_exact),
    # [fix pass 2 2026-11-28] attack 2 K1-K5, N-a
    ("K1-oneread Step 0 stamps the draws it read (one read)", g_step0_one_read),
    ("K5-carryfail Step 0 keeps the context when its carry fails", g_step0_carry_failure_keeps_context),
    ("K4-busy landing sees pipeline processes started outside the tree", g_landing_busy),
    ("K5-guards landing guards each trip their own stop", g_landing_guards),
    ("K2-interrupt landing Ctrl-C / SIGTERM: undo, STOPPED, rerun ok", g_landing_interrupt),
    ("K3-xdev landing evidence on another filesystem", g_landing_xdev),
    ("Na-lock landing stop path keeps every entry, never removes the lock", g_landing_lock_race),
    ("K5-atomic write_json_atomic never writes in place", g_write_atomic),
    # [fix pass 3 2026-11-28] Beta R2 findings 2-5 and Q5; attack 3 N2
    ("G5-override WATCHER: dataset and output overrides, one resolved invocation", g5_watcher_overrides),
    ("G5-pointer WATCHER: missing / malformed pointer, no prefreeze -> clean P0.5 block", g5_watcher_pointer),
    ("L-ptr landing: pointer move before the swap stops; after the swap exit 3", g_landing_pointer_move),
    ("L-lock landing: carry/undo/replace ordering under the context lock", g_landing_context_lock),
    ("L-span Step 0 holds the context lock from its carry through its replace", g_step0_lock_span),
    ("L-kill landing: interrupted run (SIGKILL, exit 3) message and --undo-interrupted", g_landing_interrupted_run),
]


def main():
    only = set(sys.argv[1:])
    out(f"Step 0 TRSE repair suite — ROOT={ROOT} BASE={BASE} TMP={TMP}")
    before = snapshot_repo()
    for name, fn in GATES:
        if only and name.split()[0] not in only:
            continue
        run_gate(name, fn)
    after = snapshot_repo()
    leaked = sorted(after[0] - before[0])
    if leaked or after[1] != before[1]:
        record("HYGIENE repo and main tree unchanged", "FAIL", f"new: {leaked[:10]} main: {after[1] != before[1]}")
    else:
        record("HYGIENE repo and main tree unchanged", "PASS", "git status --ignored equal; main tree equal")
    if os.environ.get("KEEP_TMP") != "1":
        shutil.rmtree(TMP, ignore_errors=True)
    ok = RESULTS and all(v == "PASS" for _, v, _ in RESULTS)
    n_fail = sum(v != "PASS" for _, v, _ in RESULTS)
    out(f"{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    out("COMPLETION SENTINEL: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
