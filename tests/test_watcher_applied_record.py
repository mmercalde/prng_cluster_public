#!/usr/bin/env python3
"""
tests/test_watcher_applied_record.py - item 6 lane N: the durable WATCHER-applied-values record (N1).

Owner ruling logs/e2e_session/OWNER_RULING_watcher_applied_record_20261130.txt:1-3. Plan
docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md section 3.10, gates section 6.2. Beta R3 Q5 tightenings in N04, N05.
CPU only, synthetic values only (no draw value is read). Each WATCHER gate runs real WatcherAgent.run_step and the
real _run_step_streaming (a real Popen of a stub child script in a temp dir); fleet, preflight, freshness and P0.5
are stubbed. Run with pytest and a --basetemp on the big disk.

Gates (test_gate), each red on the old code (main 2eb65de, test_red_on_old) and each killing at least one planted
mutant (test_mutant):
  N01 off byte-identical  absent/off: argv, results, files equal to 2eb65de; no record, no .lock, no import; main()
                          builds the recorder only with --applied-record on
  N02 non-default rows    Step 5 with operator, loop_context and WATCHER-internal (W3) keys off default: one applied
                          row each, value/old_value/source/argv_sha256/child_pid right; default keys: no row
  N03 dropped offers      undeclared LLM key, empty value, internal-only key, out-of-bounds LLM value: applied false
                          after the child started; a suppressed true-default flag is applied true
  N04 sentinels           outcome sentinels in value/old_value/manifest_default/key/path/list/dict never appear; the
                          same in-range integer is null in an unapplied LLM offer and visible as an operator setting;
                          typed draw keys appear
  N05 byte-cut retry      a cut at every byte of a 3-row append, then a resubmission of the same batch: every row once,
                          a ref for every row, identical refs for complete rows; after a failed file or dir sync with
                          all rows readable, the resubmission syncs file and dir before returning refs
  N06 retry old_value     attempt 1: old_value = attempt 0's effective value; back-to-default and suppressed flag rows
  N07 failures harmless   held lock, write, fsync, dir fsync, unwritable dir: argv and result as with the record off,
                          applied_record_error with run, step, attempt and a fixed code
  N08 cycle link          rows carry the cycle id; refs_for_cycle lists exactly the cycle's record ids (unit level;
                          the cycle.json copy is lane A's)
  N09 one row per offer   an offer that reaches argv gives one row, with its offer_id
  N10 launch failure      Popen raises: rows launch_failed, applied false, no pid
  N11 blocked step        S6 refusal (real Step 1 path, search lookup stubbed): rows blocked:step1_search_id_not_routed
                          with no argv_sha256 and pin rows sourced step1_pin; a HARD preflight block writes the pending
                          retry offers blocked:preflight_hard_failure
  N12 concurrency, torn   two processes append at once; a kill during tail closure; reader skips and counts torn rows
  N13 write retry vs new  lost acknowledgement -> resubmitted batch adds nothing; a new launch with the same values gets
      launch              new ids and rows; a failed Popen then a relaunch keeps both sets with distinct ids
"""
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import types
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BASE_COMMIT = "2eb65de"
FILES = {"wa": "agents/watcher_agent.py", "rec": "agents/watcher_applied_record.py",
         "types": "agents/watcher_applied_types.py"}
PY = sys.executable

# ── driver (one fresh interpreter per WATCHER scenario) ────────────────────────────────────────────

DRIVER = r'''
import contextlib, errno, fcntl, io, json, os, sys, types
cfg = json.load(open(sys.argv[1]))
sys.path[:0] = [cfg["repo"]]
import importlib.util as u
def load(name, path):
    s = u.spec_from_file_location(name, path); m = u.module_from_spec(s); sys.modules[name] = m
    s.loader.exec_module(m); return m
R = None
if cfg.get("rec"):
    load("agents.watcher_applied_types", cfg["types"]); R = load("agents.watcher_applied_record", cfg["rec"])
W = load("wa_n1", cfg["wa"])
root = cfg["root"]; os.chdir(root)
OUT = {"results": [], "errors": []}

W.check_output_freshness = lambda s: (False, "N1", False)
W.p05_freeze_dataset = lambda run_label="watcher": types.SimpleNamespace(
    path="daily3.json", sha256="0" * 64, size=0, record_count=0, manifest_id="N1", version_id="v-n1")
W.p05_resolve_dataset_path = lambda p: str(p)
import miner.dataset_authority as _ds
for n, v in (("_active_execution_set", lambda: None), ("load_provisioning_nodes", lambda *a, **k: []),
             ("fleet_preflight", lambda *a, **k: []), ("resolve_absent_fleet_status", lambda *a, **k: "NOT_APPLICABLE"),
             ("default_provisioning_manifest_path", lambda *a, **k: "<N1>"),
             ("write_run_provenance", lambda *a, **k: None)):
    setattr(_ds, n, v)

class Prop:
    def __init__(self, p, v):
        self.parameter, self.proposed_value, self.rationale = p, v, "n1 test"
def llm(props):
    W.LLM_DIAGNOSTICS_AVAILABLE = True
    os.makedirs("diagnostics_outputs", exist_ok=True)
    open("diagnostics_outputs/training_diagnostics.json", "w").write("{}")
    W.request_llm_diagnostics_analysis = lambda **k: types.SimpleNamespace(
        parameter_proposals=[Prop(p, v) for p, v in props],
        focus_area=types.SimpleNamespace(value="n1"), root_cause_confidence=0.5)
def suggest(s):
    W.get_retry_params_suggestions = lambda h: dict(s)
W.LLM_DIAGNOSTICS_AVAILABLE = False

def mk_agent(on=True, rec_dir=None, timeout=2.0):
    c = W.WatcherConfig(use_llm=False, manifests_dir=cfg["mdir"],
                        history_file=os.path.join(root, "h.json"), log_file=os.path.join(root, "d.jsonl"),
                        pid_file=os.path.join(root, "p.pid"), daemon_state_file=os.path.join(root, "s.json"),
                        pending_approval_file=os.path.join(root, "pa.json"), halt_file=os.path.join(root, "halt"))
    a = W.WatcherAgent(c)
    a.llm_lifecycle = a.llm_router = None
    a.config.use_llm = True   # [s109b R1-7] the retry LLM runs only with use_llm on; here it is a stub (llm_offers)
    a._ensure_execution_set = lambda p=None: object()
    a._run_preflight_check = lambda s, params=None: (True, "N1")
    a._write_progress_atomic = lambda *x, **k: None
    a._run_post_step_cleanup = lambda *x, **k: None
    a._find_results = lambda *x, **k: None
    if on and R is not None:
        a._n1_record = R.AppliedRecorder(rec_dir or cfg["rec_dir"], timeout, run_id="wr-test")
    return a

def rs(a, step, params, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        r = a.run_step(step, params, **kw)
    OUT["results"].append(r)
    return r

def retry(a, params):
    with contextlib.redirect_stdout(io.StringIO()):
        return a._build_retry_params({"action": "RETRY", "issues": []}, params)

S = cfg["scenario"]
a = None
if S == "n01_run":
    a = mk_agent(on=bool(cfg.get("on")))
    rs(a, 6, {"k": 30})
    suggest({"model_type": "xgboost", "increase_regularization": True}); llm([("n_estimators", 300)])
    rs(a, 5, retry(a, {"k_folds": 7}))
elif S == "n01_main":
    seen = []
    W.step1_search_cli = lambda w, args: (seen.append(w), 0)[1]
    sys.argv = ["watcher_agent.py", "--no-llm", "--step1-search-status"] + cfg["argv"]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            W.main()
    except SystemExit as e:
        OUT["exit"] = e.code
    w = seen[0] if seen else None
    r = getattr(w, "_n1_record", None)
    OUT["main"] = {"has": r is not None, "dir": str(r.path.parent) if r is not None else None,
                   "timeout": getattr(r, "lock_timeout_s", None)}
elif S == "n02":
    a = mk_agent()
    a._n1_record.set_param_sources({"model_type": "loop_context"})
    rs(a, 5, {"trials": 77, "model_type": "xgboost", "k_folds": 7})
elif S == "n03":
    a = mk_agent()
    suggest({}); llm([("n_estimators", 300), ("dropout", 0.8)])
    rs(a, 5, retry(a, {"survivors": None, "warm_start_window": 12, "enable_vmap": False}))
elif S == "n04":
    a = mk_agent()
    a._n1_record.set_param_sources({"target_date": "loop_context", "target_session": "loop_context"})
    rs(a, 5, {"trials": 1733, "k_folds": "7319", "survivors": "sentinel_4821_draws.json",
              "exclude_features": ["S5512"], "compare_models": True, "model_type": {"a": "S5513"}})
    suggest({})
    llm([("n_estimators", 1733), ("learning_rate", 0.0917), ("draw_S6644", 5), ("dropout", "{'x': 'S9157'}")])
    rs(a, 5, retry(a, {"trials": 1733, "k_folds": cfg.get("retry_k_folds", 15)}))
    rs(a, 6, {"target_date": "2026-01-15", "target_session": "evening"})
elif S == "n06":
    a = mk_agent()
    rs(a, 5, {"k_folds": 7, "model_type": "lightgbm"})
    suggest({"model_type": "xgboost"})
    rs(a, 5, retry(a, {"k_folds": 20, "model_type": "lightgbm", "enable_vmap": False}))
elif S == "n07":
    f = cfg.get("fault")
    rec_dir = cfg["rec_dir"]
    hold = None
    if f == "unwritable":
        os.makedirs(cfg["ro_parent"], exist_ok=True); os.chmod(cfg["ro_parent"], 0o500)
        rec_dir = os.path.join(cfg["ro_parent"], "sub")
    a = mk_agent(on=f != "off", rec_dir=rec_dir, timeout=0.3)
    if f == "lock":
        os.makedirs(rec_dir, exist_ok=True)
        hold = os.open(os.path.join(rec_dir, "watcher_applied_params.jsonl.lock"), os.O_RDWR | os.O_CREAT)
        fcntl.flock(hold, fcntl.LOCK_EX)
    def boom(*x, **k):
        raise OSError(errno.EIO, "injected S8086 /secret/S8086")
    if f == "write": R._write_all = boom
    if f == "fsync": R._fsync_file = boom
    if f == "dirfsync":
        os.makedirs(rec_dir, exist_ok=True)      # existing dir: only the record's own dir entry is synced
        R._fsync_dir = boom
    rs(a, 6, {"k": 30})
    if f == "unwritable":
        os.chmod(cfg["ro_parent"], 0o700)
elif S == "n08":
    a = mk_agent()
    a._n1_record.set_cycle("c-0001")
    rs(a, 6, {"k": 30})
    a._n1_record.set_cycle("c-0002")
    rs(a, 6, {"k": 31})
    OUT["cycle_refs"] = {c: a._n1_record.refs_for_cycle(c) for c in ("c-0001", "c-0002")}
elif S == "n09":
    a = mk_agent()
    suggest({"model_type": "xgboost"})
    rs(a, 5, retry(a, {}))
elif S == "n10":
    a = mk_agent()
    def nopopen(*x, **k):
        raise OSError(errno.ENOENT, "no interpreter")
    W.subprocess.Popen = nopopen
    rs(a, 6, {"k": 30})
elif S == "n11":
    a = mk_agent()
    from utils import step1_search_ledger as _s1l
    rec = types.SimpleNamespace(search_id="s1s-" + "a" * 64, dataset_version_id="v-n1", dataset_sha256="0" * 64,
                                chunk_seeds=1 << 20, range_end_exclusive=1 << 32, range_start=0)
    sel = types.SimpleNamespace(state="OPEN", search=rec, next_seed_start=0)
    fake = types.ModuleType("database_system")
    class DB:
        def select_step1_search(self, *x, **k):
            return sel
    fake.DistributedPRNGDatabase = DB
    sys.modules["database_system"] = fake
    _s1l.compare_configuration = lambda *x, **k: []
    W.step1_presented_configuration = lambda *x, **k: {}
    pin = {"warm_start_window": 12, "warm_start_offset": 3, "warm_start_skip_min": 0, "warm_start_skip_max": 9,
           "warm_start_fwd_thresh": 0.5, "warm_start_rev_thresh": 0.5, "warm_start_session_idx": 1}
    rs(a, 1, {"window_trials": 7}, _pin_bundle=pin)
    suggest({"model_type": "xgboost"})
    rp = retry(a, {})
    a._run_preflight_check = lambda s: (False, "HARD n1 block")
    W.classify_preflight_failure = lambda m: "HARD"
    rs(a, 5, rp)
elif S == "n13":
    a = mk_agent()
    real = R._fsync_dir
    calls = {"n": 0}
    def flaky(p):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(errno.EIO, "injected")
        return real(p)
    R._fsync_dir = flaky
    rs(a, 6, {"k": 30})              # full write, dir sync fails: acknowledgement lost
    OUT["after_first"] = R.read_records(a._n1_record.path)[0]
    rs(a, 6, {"k": 30})              # new launch, same values; the lost batch is resubmitted first
    real_popen = W.subprocess.Popen
    st = {"n": 0}
    def once(*x, **k):
        st["n"] += 1
        if st["n"] == 1:
            raise OSError(errno.ENOENT, "no interpreter")
        return real_popen(*x, **k)
    W.subprocess.Popen = once
    rs(a, 6, {"k": 30})              # Popen raises
    rs(a, 6, {"k": 30})              # relaunch
if a is not None and getattr(a, "_n1_record", None) is not None:
    OUT["errors"] = a._n1_record.errors
    OUT["refs"] = [list(x) for x in a._n1_record.refs]
OUT["rec_loaded"] = "agents.watcher_applied_record" in sys.modules and R is None
kids = sorted(p for p in os.listdir(root) if p.startswith("child_") and p.endswith(".json"))
OUT["children"] = [json.load(open(os.path.join(root, p))) for p in kids]
sys.stdout.flush()
print("RESULT " + json.dumps(OUT, default=str), flush=True)
'''

CHILD = r'''
import json, os, sys
n = len([f for f in os.listdir('.') if f.startswith('child_') and f.endswith('.json')])
json.dump({"argv": sys.argv[1:], "pid": os.getpid(), "script": sys.argv[0]}, open('child_%03d.json' % n, 'w'))
sys.exit(0)
'''

STEP_SCRIPTS = ("window_optimizer.py", "meta_prediction_optimizer_anti_overfit.py", "prediction_generator.py")

W3_ID = re.compile(r"s5-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}")
ISO = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.]+(?:\+00:00|Z)")


def paths(over=None):
    p = {k: str(REPO / v) for k, v in FILES.items()}
    p.update({k: (str(v) if v is not None else None) for k, v in (over or {}).items()})
    return p


def manifests(d, edit=None):
    m = Path(d) / "manifests"
    if not m.exists():
        shutil.copytree(REPO / "agent_manifests", m)
        r = json.loads((m / "reinforcement.json").read_text())
        r["default_params"]["warm_start_window"] = None          # an internal-only key Step 5 declares (N03)
        (m / "reinforcement.json").write_text(json.dumps(r, indent=1))
        p = json.loads((m / "prediction.json").read_text())
        p["default_params"].update({"target_date": None, "target_session": None})  # item 6 keys (lane E)
        (m / "prediction.json").write_text(json.dumps(p, indent=1))
        if edit:
            edit(m)
    return str(m)


def drive(d, scenario, p, mdir=None, extra=None, tag=""):
    d = Path(d) / (scenario + tag)
    shutil.rmtree(d, ignore_errors=True)
    root = d / "root"
    root.mkdir(parents=True)
    for s in STEP_SCRIPTS:
        (root / s).write_text(CHILD)
    cfgf = d / "cfg.json"
    cfg = {"repo": str(REPO), "wa": p["wa"], "rec": p.get("rec"), "types": p.get("types"), "root": str(root),
           "mdir": mdir or manifests(d), "rec_dir": str(d / "rec"), "scenario": scenario}
    cfg.update(extra or {})
    cfgf.write_text(json.dumps(cfg))
    drv = d / "drv_n1.py"
    drv.write_text(DRIVER)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([PY, str(drv), str(cfgf)], capture_output=True, text=True, timeout=300, env=env, cwd=str(d))
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    if not line:
        raise RuntimeError(f"driver {scenario} rc={r.returncode}: {r.stderr[-1500:]}")
    out = json.loads(line[-1][7:])
    out["rec_path"] = str(d / "rec" / "watcher_applied_params.jsonl")
    out["root"] = str(root)
    out["dir"] = str(d)
    return out


def load_rec(p):
    """Load the record module (and its types) by path, fresh, under a unique name."""
    import importlib.util as u
    tag = uuid.uuid4().hex[:8]
    s = u.spec_from_file_location("agents.watcher_applied_types", p["types"])
    t = u.module_from_spec(s)
    saved = sys.modules.get("agents.watcher_applied_types")
    sys.modules["agents.watcher_applied_types"] = t
    try:
        s.loader.exec_module(t)
        s2 = u.spec_from_file_location("n1rec_" + tag, p["rec"])
        m = u.module_from_spec(s2)
        s2.loader.exec_module(m)
    finally:
        if saved is not None:
            sys.modules["agents.watcher_applied_types"] = saved
        else:
            sys.modules.pop("agents.watcher_applied_types", None)
    return m


def rows_of(out):
    p = Path(out["rec_path"])
    rows = []
    if p.is_file():
        for line in p.read_bytes().splitlines():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def by_key(rows, key, **kw):
    return [r for r in rows if r.get("key") == key and all(r.get(k) == v for k, v in kw.items())]


def argv_sha(child):
    full = ["python3", child["script"]] + child["argv"]
    return hashlib.sha256(json.dumps([str(t) for t in full], sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def ok_(cond, msg):
    if not cond:
        raise AssertionError(msg)


class Red(Exception):
    pass


def need_rec(p):
    if not p.get("rec") or not Path(p["rec"]).is_file():
        raise Red("record module absent")


# ── gates ─────────────────────────────────────────────────────────────────────────────────────────

def mask(s):
    s = W3_ID.sub("<W3>", s)
    return ISO.sub("<T>", s)


def tree(root):
    out = {}
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(x for x in dn if x != "__pycache__")
        for f in sorted(fn):
            q = Path(dp) / f
            txt = re.sub(r'"pid": [0-9]+', '"pid": 0', mask(q.read_text(errors="replace")))
            out[str(q.relative_to(root))] = hashlib.sha256(txt.encode()).hexdigest()
    return out


def g_n01(p, d):
    base = paths({"wa": base_wa(d), "rec": None, "types": None})
    old = drive(d, "n01_run", base, tag="_old")
    new = drive(d, "n01_run", dict(p, rec=None, types=None), tag="_new_absent")
    ok_(mask(json.dumps(old["results"], sort_keys=True)) == mask(json.dumps(new["results"], sort_keys=True)),
        f"results differ: {old['results']} vs {new['results']}")
    ok_([mask(json.dumps(c["argv"])) for c in old["children"]] == [mask(json.dumps(c["argv"])) for c in new["children"]],
        "argv differs")
    ok_(len(new["children"]) == 2, f"expected 2 launches, got {len(new['children'])}")
    ok_(tree(old["root"]) == tree(new["root"]), "files written differ from 2eb65de")
    ok_(not Path(new["rec_path"]).parent.exists(), "record dir exists with the record off")
    ok_(not new["rec_loaded"], "the record module was imported with the record off")
    # main(): absent and off build nothing; on builds the recorder with the flags' values
    m_abs = drive(d, "n01_main", p, extra={"argv": []}, tag="_abs")
    m_off = drive(d, "n01_main", p, extra={"argv": ["--applied-record", "off"]}, tag="_off")
    rd = str(Path(d) / "n1dir")
    m_on = drive(d, "n01_main", p, extra={"argv": ["--applied-record", "on", "--applied-record-dir", rd,
                                                   "--applied-record-lock-timeout-s", "1.5"]}, tag="_on")
    for m in (m_abs, m_off):
        ok_(m.get("main", {}).get("has") is False, f"recorder built with the record off: {m.get('main')}")
        ok_(not m["rec_loaded"], "main imported the record module with the record off")
    ok_(m_on.get("main") == {"has": True, "dir": rd, "timeout": 1.5}, f"on: {m_on.get('main')}")
    for m in (m_abs, m_off, new):
        ok_(not list(Path(m["dir"]).rglob("watcher_applied_params.jsonl*")), "record file or .lock with off")
    return True, "off: results, argv, files equal to 2eb65de; no file, no lock, no import; on: recorder built"


def g_n02(p, d):
    need_rec(p)
    o = drive(d, "n02", p)
    rows = rows_of(o)
    ok_(len(o["children"]) == 1, "no launch")
    ch = o["children"][0]
    keys = sorted(r["key"] for r in rows)
    ok_(keys == ["binding_run_id", "binding_run_started_at", "k_folds", "model_type", "trials"], f"keys {keys}")
    exp = {"trials": (77, 20, "operator"), "k_folds": (7, 20, "operator"), "model_type": ("xgboost", "catboost",
                                                                                         "loop_context")}
    for k, (v, old, src) in exp.items():
        r = by_key(rows, k)[0]
        ok_((r["value"], r["old_value"], r["manifest_default"], r["source"]) == (v, old, old, src), f"{k}: {r}")
    w3 = by_key(rows, "binding_run_id")[0]
    ok_(w3["source"] == "watcher_internal" and W3_ID.fullmatch(w3["value"] or ""), f"W3 row {w3}")
    for r in rows:
        ok_(r["applied"] is True and r["disposition"] == "in_argv", f"not applied: {r}")
        ok_(r["argv_sha256"] == argv_sha(ch) and r["child_pid"] == ch["pid"], f"argv/pid: {r}")
        ok_(r["step"] == 5 and r["attempt"] == 0 and r["run_id"] == "wr-test" and r["cycle_id"] is None, f"{r}")
    return True, f"{len(rows)} rows, applied, pid {ch['pid']}"


def g_n03(p, d):
    need_rec(p)
    o = drive(d, "n03", p)
    rows = rows_of(o)
    ok_(len(o["children"]) == 1, "no launch")
    argv = o["children"][0]["argv"]
    ks = hashlib.sha256(b"warm_start_window").hexdigest()
    want = [("n_estimators", dict(disposition="validated_not_applied", source="llm_proposal")),
            ("dropout", dict(disposition="bounds", source="llm_proposal")),
            ("survivors", dict(disposition="filtered:empty")),
            ("<unlisted>", dict(disposition="filtered:internal_only", key_sha256=ks))]
    for k, kw in want:
        hit = by_key(rows, k, **kw)
        ok_(len(hit) == 1 and hit[0]["applied"] is False and hit[0]["child_pid"] == o["children"][0]["pid"],
            f"{k} {kw}: {hit} in {rows}")
    ok_("--n-estimators" not in argv and "--warm-start-window" not in argv and "--dropout" not in argv,
        f"dropped value reached argv: {argv}")
    ev = by_key(rows, "enable_vmap")
    ok_(len(ev) == 1 and ev[0]["disposition"] == "suppressed_flag" and ev[0]["applied"] is True
        and ev[0]["value"] is False and ev[0]["old_value"] is True and "--enable-vmap" not in argv, f"vmap {ev}")
    return True, "4 dropped offers applied false after launch; suppressed flag applied true"


SENTINELS = ("7319", "4821", "5512", "5513", "6644", "9157", "0.0917", "S7781", "99999999")
GENERATED = ("record_id", "batch_id", "launch_id", "run_id", "key_sha256", "argv_sha256", "time_utc", "child_pid")


def strip_generated(row):
    def walk(v):
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items() if k not in ("path_sha256", "file_sha256")}
        return v
    return walk({k: v for k, v in row.items() if k not in GENERATED})


def n04_manifest(m):
    r = json.loads((m / "reinforcement.json").read_text())
    r["default_params"]["k_folds"] = 99999999          # out of bounds int sentinel (manifest_default, old_value)
    r["default_params"]["compare_models"] = "S7781 text"  # non-bool sentinel (manifest_default)
    (m / "reinforcement.json").write_text(json.dumps(r, indent=1))


def g_n04(p, d):
    need_rec(p)
    o = drive(d, "n04", p, mdir=manifests(Path(d) / "m4", n04_manifest))
    rows = rows_of(o)
    ok_(len(o["children"]) == 3 and len(rows) >= 10, f"launches {len(o['children'])} rows {len(rows)}")
    text = "\n".join(json.dumps(strip_generated(r), sort_keys=True) for r in rows)
    raw = Path(o["rec_path"]).read_text()
    for s in SENTINELS:
        ok_(s not in text, f"sentinel {s} in the record")
    ok_("S6644" not in raw and "draw_S6644" not in raw and "sentinel_4821" not in raw, "sentinel text in raw file")
    llm = by_key(rows, "n_estimators", source="llm_proposal")
    ok_(len(llm) == 1 and llm[0]["value"] is None and llm[0]["value_redacted"] is True and llm[0]["applied"] is False
        and llm[0]["redactions"].get("value") == "unapplied_llm_value", f"LLM in-range offer: {llm}")
    op = by_key(rows, "trials", source="operator")
    ok_(op and all(r["value"] == 1733 and r["applied"] is True for r in op), f"operator 1733 not visible: {op}")
    hits = [r for r in rows if "1733" in json.dumps(strip_generated(r))]
    ok_(all(r["key"] == "trials" and r["source"] == "operator" for r in hits), f"1733 outside operator rows: {hits}")
    kf = by_key(rows, "k_folds")
    ok_(kf and all(r["manifest_default"] is None for r in kf), f"k_folds manifest_default {kf}")
    kf1 = [r for r in kf if r["attempt"] == 1]
    ok_(kf1 and kf1[0]["old_value"] is None and kf1[0]["value"] == 15, f"old_value sentinel: {kf1}")
    un = by_key(rows, "<unlisted>")
    ok_(un and all(r["reason"] == "not_allowlisted" and r["value"] is None for r in un), f"unlisted {un}")
    sv = by_key(rows, "survivors")
    ok_(sv and isinstance(sv[0]["value"], dict) and set(sv[0]["value"]) == {"path_sha256", "file_sha256"}, f"{sv}")
    td, ts = by_key(rows, "target_date"), by_key(rows, "target_session")
    ok_(td and td[0]["value"] == "2026-01-15" and ts and ts[0]["value"] == "evening"
        and td[0]["source"] == "loop_context", f"draw keys {td} {ts}")
    for r in rows:
        ok_(r["reason"] is None or r["reason"] in ("not_allowlisted", "type_mismatch", "out_of_bounds",
                                                   "unapplied_llm_value", "unknown_provenance", "opaque",
                                                   "not_resolved"), f"reason {r['reason']}")
    return True, f"{len(rows)} rows: no sentinel; 1733 null in the LLM offer, visible as operator; draw keys shown"


def mk_rows(m, n=3, tag="a"):
    rows = []
    for i in range(n):
        rid = hashlib.sha256(f"{tag}{i}".encode()).hexdigest()
        rows.append({"schema": m.SCHEMA, "record_id": rid, "batch_id": "b" * 64, "key": f"k{i}", "value": i})
    return rows


def g_n05(p, d):
    need_rec(p)
    m = load_rec(p)
    rows = mk_rows(m)
    full = b"".join((m._canon(r) + "\n").encode() for r in rows)
    starts = [0]
    for r in rows:
        starts.append(starts[-1] + len((m._canon(r) + "\n").encode()))
    bad = []
    for cut in range(len(full) + 1):
        f = Path(d) / f"cut{cut}" / "x.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(full[:cut])
        res = m.append_batch(f, rows, 1.0)
        got, st = m.read_records(f)
        ids = [g.get("record_id") for g in got]
        complete = [i for i in range(3) if starts[i + 1] <= cut]
        torn = 1 if cut not in starts else 0
        refs = dict(res["refs"])
        cond = (sorted(ids) == sorted(r["record_id"] for r in rows) and len(ids) == 3
                and all(refs.get(rows[i]["record_id"]) == starts[i] for i in complete)
                and all(isinstance(refs.get(r["record_id"]), int) for r in rows)
                and st["closed_torn"] == torn and st["open_tail"] == 0
                and all(f.read_bytes()[o:].startswith((m._canon(next(r for r in rows if r["record_id"] == i))
                                                       ).encode()) for i, o in refs.items()))
        if not cond:
            bad.append((cut, ids, st, res["refs"]))
        shutil.rmtree(f.parent)
    ok_(not bad, f"{len(bad)} bad cuts, first {bad[:2]}")
    # R3 Q5: failed file sync, then failed dir sync, after a full write: all rows readable, no id missing; the
    # resubmission must sync file AND directory before it returns refs.
    for which in ("_fsync_file", "_fsync_dir"):
        f = Path(d) / ("sync_" + which) / "x.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        real = getattr(m, which)

        def boom(*a, **k):
            raise OSError(5, "EIO")
        setattr(m, which, boom)
        try:
            m.append_batch(f, rows, 1.0)
            ok_(False, f"{which} failure was swallowed")
        except m.AppliedRecordError as e:
            ok_(e.code == ("fsync_failed" if which == "_fsync_file" else "dir_fsync_failed"), f"code {e.code}")
        setattr(m, which, real)
        got, _ = m.read_records(f)
        ok_(len(got) == 3, "rows not readable after the failed sync")
        calls = {"file": 0, "dir": 0}
        rf, rd = m._fsync_file, m._fsync_dir
        m._fsync_file = lambda fd: (calls.__setitem__("file", calls["file"] + 1), rf(fd))[1]
        m._fsync_dir = lambda q: (calls.__setitem__("dir", calls["dir"] + 1), rd(q))[1]
        try:
            res = m.append_batch(f, rows, 1.0)
        finally:
            m._fsync_file, m._fsync_dir = rf, rd
        ok_(res["written"] == 0 and calls["file"] >= 1 and calls["dir"] >= 1, f"{which}: resubmit {res} {calls}")
        ok_([o for _, o in res["refs"]] == starts[:3], f"refs {res['refs']}")
        # and a resubmission whose sync fails again must not return refs
        setattr(m, which, boom)
        try:
            m.append_batch(f, rows, 1.0)
            ok_(False, f"{which}: refs returned without a successful sync")
        except m.AppliedRecordError:
            pass
        setattr(m, which, real)
    return True, f"{len(full) + 1} cuts clean; resubmission after a failed file/dir sync syncs before refs"


def g_n06(p, d):
    need_rec(p)
    o = drive(d, "n06", p)
    rows = rows_of(o)
    ok_(len(o["children"]) == 2, "two launches expected")
    a1 = [r for r in rows if r["attempt"] == 1]
    mt = by_key(a1, "model_type")
    ok_(len(mt) == 1 and mt[0]["value"] == "xgboost" and mt[0]["old_value"] == "lightgbm"
        and mt[0]["source"] == "health_retry_rule" and mt[0]["applied"] is True, f"model_type {mt}")
    kf = by_key(a1, "k_folds")
    ok_(len(kf) == 1 and kf[0]["value"] == 20 and kf[0]["old_value"] == 7 and kf[0]["manifest_default"] == 20,
        f"back to default {kf}")
    ev = by_key(a1, "enable_vmap")
    ok_(len(ev) == 1 and ev[0]["disposition"] == "suppressed_flag" and ev[0]["applied"] is True
        and ev[0]["old_value"] is True, f"suppressed {ev}")
    ok_(all(r["launch_id"] != a1[0]["launch_id"] for r in rows if r["attempt"] == 0), "launch ids")
    return True, "attempt 1 old_value = attempt 0's effective values"


def g_n07(p, d):
    need_rec(p)
    base = drive(d, "n07", p, extra={"fault": "off"}, tag="_off")
    ok_(base["results"] and base["children"], "baseline did not launch")
    b_res = json.dumps(base["results"], sort_keys=True)
    b_argv = [c["argv"] for c in base["children"]]
    out = []
    for f, code in (("lock", "lock_timeout"), ("write", "write_failed"), ("fsync", "fsync_failed"),
                    ("dirfsync", "dir_fsync_failed"), ("unwritable", "dir_create_failed")):
        o = drive(d, "n07", p, extra={"fault": f, "ro_parent": str(Path(d) / f"ro_{f}")}, tag="_" + f)
        res = o["results"][0] or {}
        err = res.pop("applied_record_error", None)
        ok_(json.dumps(o["results"], sort_keys=True) == b_res, f"{f}: result changed {o['results']} vs {b_res}")
        ok_([c["argv"] for c in o["children"]] == b_argv, f"{f}: argv changed")
        ok_(isinstance(err, dict) and err.get("code") == code and err.get("run_id") == "wr-test"
            and err.get("step") == 6 and err.get("attempt") == 0 and "cycle_id" in err, f"{f}: error {err}")
        ok_("8086" not in json.dumps(err) and "secret" not in json.dumps(err), f"{f}: exception text leaked {err}")
        out.append(f)
    return True, f"faults {out}: argv and result unchanged, error surfaced"


def g_n08(p, d):
    need_rec(p)
    o = drive(d, "n08", p)
    rows = rows_of(o)
    c1 = sorted(r["record_id"] for r in rows if r["cycle_id"] == "c-0001")
    c2 = sorted(r["record_id"] for r in rows if r["cycle_id"] == "c-0002")
    ok_(c1 and c2 and len(c1) + len(c2) == len(rows), f"cycle ids on rows: {[r['cycle_id'] for r in rows]}")
    ok_(sorted(o["cycle_refs"]["c-0001"]) == c1 and sorted(o["cycle_refs"]["c-0002"]) == c2, f"{o['cycle_refs']}")
    return True, "rows carry cycle_id; refs_for_cycle lists them"


def g_n09(p, d):
    need_rec(p)
    o = drive(d, "n09", p)
    rows = rows_of(o)
    mt = by_key(rows, "model_type")
    ok_(len(mt) == 1 and mt[0]["offer_id"] == "health_retry_rule:0" and mt[0]["disposition"] == "in_argv"
        and mt[0]["applied"] is True, f"model_type rows {mt}")
    return True, "one row for an offer that reached argv"


def g_n10(p, d):
    need_rec(p)
    o = drive(d, "n10", p)
    rows = rows_of(o)
    ok_(not o["children"] and rows, f"children {o['children']} rows {len(rows)}")
    ok_(all(r["disposition"] == "launch_failed" and r["applied"] is False and r["child_pid"] is None for r in rows),
        f"{rows}")
    ok_((o["results"][0] or {}).get("success") is False, "Popen failure did not fail the step")
    return True, f"{len(rows)} rows launch_failed"


def g_n11(p, d):
    need_rec(p)

    def s1_unrouted(m):
        w = json.loads((m / "window_optimizer.json").read_text())
        for a in w.get("actions", []):
            am = a.get("args_map", {})
            if am.pop("step1-search-id", None):
                am["s1-id"] = "step1_search_id"
        if w.get("args_map", {}).pop("step1-search-id", None):
            w["args_map"]["s1-id"] = "step1_search_id"
        (m / "window_optimizer.json").write_text(json.dumps(w, indent=1))
    o = drive(d, "n11", p, mdir=manifests(Path(d) / "m11", s1_unrouted))
    rows = rows_of(o)
    r1, r5 = o["results"][0] or {}, o["results"][1] or {}
    ok_(r1.get("blocked_by") == "step1_search_id_not_routed" and not o["children"], f"step 1: {r1.get('blocked_by')}")
    s1 = [r for r in rows if r["step"] == 1]
    ok_(s1 and all(r["disposition"] == "blocked:step1_search_id_not_routed" and r["argv_sha256"] is None
                   and r["applied"] is False and r["child_pid"] is None for r in s1), f"{s1}")
    pins = [r for r in s1 if r["source"] == "step1_pin"]
    ok_(len(pins) == 7 and by_key(s1, "warm_start_window", value=12), f"pin rows {pins}")
    ok_(by_key(s1, "window_trials", source="operator", value=7), "operator row missing")
    ok_(r5.get("blocked_by") == "preflight_hard_failure", f"step 5 {r5}")
    s5 = [r for r in rows if r["step"] == 5]
    ok_(len(s5) == 1 and s5[0]["key"] == "model_type" and s5[0]["disposition"] == "blocked:preflight_hard_failure"
        and s5[0]["argv_sha256"] is None and s5[0]["source"] == "health_retry_rule", f"{s5}")
    return True, f"S6 block: {len(s1)} rows; preflight block: retry offer recorded"


def g_n12(p, d):
    need_rec(p)
    m = load_rec(p)
    f = Path(d) / "conc" / "x.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    prog = (
        "import sys, json, hashlib, importlib.util as u\n"
        "p = json.loads(sys.argv[1])\n"
        "s = u.spec_from_file_location('agents.watcher_applied_types', p['types']); t = u.module_from_spec(s)\n"
        "sys.modules['agents.watcher_applied_types'] = t; s.loader.exec_module(t)\n"
        "s = u.spec_from_file_location('r', p['rec']); m = u.module_from_spec(s); s.loader.exec_module(m)\n"
        "tag, f = sys.argv[2], sys.argv[3]\n"
        "for b in range(40):\n"
        "    rows = [{'schema': m.SCHEMA, 'record_id': hashlib.sha256(f'{tag if b % 2 else \"x\"}{b}-{i}'.encode())"
        ".hexdigest(), 'pad': 'z' * 300} for i in range(5)]\n"
        "    m.append_batch(f, rows, 10.0)\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    procs = [subprocess.Popen([PY, "-c", prog, json.dumps(p), t, str(f)], env=env) for t in ("A", "B")]
    rcs = [q.wait(timeout=120) for q in procs]
    ok_(rcs == [0, 0], f"appenders rc {rcs}")
    got, st = m.read_records(f)
    ids = [g.get("record_id") for g in got]
    ok_(len(ids) == len(set(ids)) == 20 * 5 * 2 + 20 * 5 and st == {"open_tail": 0, "closed_torn": 0},
        f"concurrent: {len(ids)} rows, {len(set(ids))} unique, {st}")
    # kill during tail closure
    g = Path(d) / "kill" / "x.jsonl"
    g.parent.mkdir(parents=True, exist_ok=True)
    rows = mk_rows(m)
    blob = b"".join((m._canon(r) + "\n").encode() for r in rows)
    first = len((m._canon(rows[0]) + "\n").encode())
    g.write_bytes(blob[:first + 10])
    killer = (
        "import sys, os, signal, json, importlib.util as u\n"
        "p = json.loads(sys.argv[1])\n"
        "s = u.spec_from_file_location('agents.watcher_applied_types', p['types']); t = u.module_from_spec(s)\n"
        "sys.modules['agents.watcher_applied_types'] = t; s.loader.exec_module(t)\n"
        "s = u.spec_from_file_location('r', p['rec']); m = u.module_from_spec(s); s.loader.exec_module(m)\n"
        "real = m._write_all\n"
        "def w(fd, b):\n"
        "    if b == m.TORN_CLOSER:\n"
        "        real(fd, b[:3]); os.kill(os.getpid(), signal.SIGKILL)\n"
        "    real(fd, b)\n"
        "m._write_all = w\n"
        "m.append_batch(sys.argv[2], [{'schema': m.SCHEMA, 'record_id': 'q' * 64}], 5.0)\n")
    k = subprocess.run([PY, "-c", killer, json.dumps(p), str(g)], env=env)
    ok_(k.returncode == -signal.SIGKILL, f"killer rc {k.returncode}")
    got, st = m.read_records(g)
    ok_([x.get("record_id") for x in got] == [rows[0]["record_id"]] and st == {"open_tail": 1, "closed_torn": 0},
        f"after kill: {[x['record_id'][:6] for x in got]} {st}")
    res = m.append_batch(g, rows, 5.0)
    got, st = m.read_records(g)
    ok_(sorted(str(x.get("record_id")) for x in got) == sorted(r["record_id"] for r in rows) and len(got) == 3
        and st == {"open_tail": 0, "closed_torn": 1}, f"after resubmit: {len(got)} {st}")
    ok_(dict(res["refs"])[rows[0]["record_id"]] == 0 and res["torn_seen"] == 1 and res["written"] == 2,
        f"refs {res}")
    ok_(all(set(x) >= {"record_id", "schema"} for x in got), "reader returned a torn row as data")
    return True, f"{len(ids)} concurrent rows once each; kill in tail closure: torn row skipped and counted"


def g_n13(p, d):
    need_rec(p)
    o = drive(d, "n13", p)
    rows = rows_of(o)
    first = o["after_first"]
    ok_(first and o["errors"] and o["errors"][0]["code"] == "dir_fsync_failed", f"first: {o['errors']}")
    ids = [r["record_id"] for r in rows]
    ok_(len(ids) == len(set(ids)), "a row was written twice")
    f_ids = {r["record_id"]: r["_offset"] for r in first}
    refs = {rid: off for rid, off, _c in o["refs"]}
    ok_(all(refs.get(k) == v for k, v in f_ids.items()), f"resubmitted refs differ: {f_ids} {refs}")
    by_launch = {}
    for r in rows:
        by_launch.setdefault(r["launch_id"], []).append(r)
    ok_(len(by_launch) == 4, f"launches {len(by_launch)}")
    groups = list(by_launch.values())
    ok_(all(len(g) == len(groups[0]) for g in groups), "rows per launch differ")
    ok_(sum(1 for g in groups if all(r["disposition"] == "launch_failed" for r in g)) == 1, "launch_failed set")
    ok_(sum(1 for g in groups if all(r["applied"] is True for r in g)) == 3, "applied sets")
    ok_(len(o["children"]) == 3, f"children {len(o['children'])}")
    return True, "lost ack: no duplicate, same refs; new launch -> new ids; failed Popen + relaunch both kept"


GATES = {"N01": g_n01, "N02": g_n02, "N03": g_n03, "N04": g_n04, "N05": g_n05, "N06": g_n06, "N07": g_n07,
         "N08": g_n08, "N09": g_n09, "N10": g_n10, "N11": g_n11, "N12": g_n12, "N13": g_n13}

# gates whose old-code control is "the module does not exist" (pure writer/reader units)
UNIT = {"N05", "N12"}

_BASE_WA = {}


def base_wa(d):
    if "p" not in _BASE_WA:
        q = Path(d).parent / f"base_{BASE_COMMIT}_watcher_agent.py"
        if not q.exists():
            src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:agents/watcher_agent.py"],
                                 capture_output=True, check=True).stdout
            q.write_bytes(src)
        _BASE_WA["p"] = str(q)
    return _BASE_WA["p"]


def run_gate(name, p, d):
    d = Path(d).resolve()
    d.mkdir(parents=True, exist_ok=True)
    try:
        return GATES[name](p, d)
    except (AssertionError, Red) as e:
        return False, str(e)[:1500]
    except Exception as e:
        import traceback
        return False, f"gate raised {e!r}: {traceback.format_exc()[-900:]}"


# ── mutants: (id, file, old, new, gate) ───────────────────────────────────────────────────────────

MUTANTS = [
    ("off_builds_writer", "wa", 'if args.applied_record == "on":  # [N1 item 6 lane N]',
     'if args.applied_record in ("on", "off"):  # [N1 item 6 lane N]', "N01"),
    ("row_per_default_key", "rec", "            if _same(v, d) and _same(v, old):\n                continue\n",
     "", "N02"),
    ("launch_marks_all_applied", "rec", "applied = bool(launched and disp in EFFECTIVE)",
     "applied = bool(launched)", "N03"),
    ("allowlist_off", "rec", "spec = _types.spec_for(ctx.step, key) if isinstance(key, str) else None",
     'spec = {"t": "raw"}', "N04"),
    ("old_value_unchecked", "rec",
     'ov = self._field(spec, it["old"], value_permitted(it["old_src"], True),\n'
     '                                     "unknown_provenance", red, "old_value")',
     'ov = it["old"]', "N04"),
    ("no_provenance_rule", "rec", '    if source == "llm_proposal":\n        return applied is True\n    return False',
     "    return True", "N04"),
    ("retry_writes_whole_batch", "rec", "if rid in have or rid in seen_now:", "if rid in seen_now:", "N05"),
    ("no_sync_when_nothing_missing", "rec", "            try:\n                _fsync_file(fd)\n",
     "            if not blob:\n                return {'refs': [(r['record_id'], have.get(r['record_id'])) for r in "
     "rows], 'written': 0, 'tails_closed': tails, 'torn_seen': torn, 'existed': existed}\n"
     "            try:\n                _fsync_file(fd)\n", "N05"),
    ("old_value_is_manifest_default", "rec", "        if prev is not None and key in prev:\n",
     "        if False:\n", "N06"),
    ("dir_fsync_swallowed", "rec", "            _fsync_dir(d)\n",
     "            try:\n                _fsync_dir(d)\n            except OSError:\n                pass\n", "N07"),
    ("exception_propagates", "rec", "        except AppliedRecordError as e:\n            self._fail(ctx, e.code, e.errno_name)",
     "        except ZeroDivisionError as e:\n            self._fail(ctx, e.code, e.errno_name)", "N07"),
    ("cycle_id_null", "rec", 'self._pending.pop(step, []), self.cycle_id)', 'self._pending.pop(step, []), None)',
     "N08"),
    ("both_points_write", "rec", "                covered.add(o.key)\n", "                pass\n", "N09"),
    ("rows_written_before_popen", "wa",
     "            _n1.arm_launch(step)  # [N1] a Popen that raises leaves the rows launch_failed\n",
     "            _n1.launched(step, 0)\n", "N10"),
    ("blocked_writes_nothing", "rec", "            if not items:\n                return\n            items = [dict(it, "
     "disp=\"blocked:\" + reason)", "            return\n            items = [dict(it, disp=\"blocked:\" + reason)",
     "N11"),
    ("reader_takes_torn_rows", "rec",
     "            row[\"_offset\"] = pos\n            rows.append(row)\n        else:\n            torn += 1\n",
     "            row[\"_offset\"] = pos\n            rows.append(row)\n        else:\n            rows.append({'torn': "
     "True})\n", "N12"),
    ("new_launch_reuses_ids", "rec", '"ln-" + uuid.uuid4().hex', '"ln-%s" % step', "N13"),
]


def _mutant_paths(tmp, key, old, new):
    src = (REPO / FILES[key]).read_text()
    assert src.count(old) == 1, f"anchor found {src.count(old)} times in {FILES[key]}"
    dest = Path(tmp) / "code" / Path(FILES[key]).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src.replace(old, new))
    return paths({key: dest})


@pytest.mark.parametrize("name", list(GATES))
def test_gate(name, tmp_path):
    ok, detail = run_gate(name, paths(), tmp_path)
    assert ok is True, f"{name}: {detail}"


def test_n04_refuses_out_of_bounds_fold_retry_and_default(tmp_path):
    mdir = manifests(tmp_path / "m4", n04_manifest)
    result = drive(tmp_path, "n04", paths(), mdir=mdir, extra={"retry_k_folds": 21})
    assert len(result["children"]) == 3
    assert "--k-folds" not in result["children"][1]["argv"]
    refused, = by_key(rows_of(result), "k_folds", attempt=1)
    assert refused["offer_id"] and refused["disposition"] == "bounds"
    assert refused["applied"] is False and refused["value"] is None
    assert refused["redactions"]["value"] == "out_of_bounds"


@pytest.mark.parametrize("name", list(GATES))
def test_red_on_old(name, tmp_path):
    """Each gate is red on main 2eb65de: the old WATCHER with the new recorder attached (it never calls it), or, for
    the pure writer gates, the old tree where the module does not exist."""
    try:
        wa = base_wa(tmp_path)
    except Exception as e:
        pytest.skip(f"base {BASE_COMMIT} not readable: {e}")
    if name in UNIT:
        p = paths({"wa": wa, "rec": tmp_path / "absent_rec.py", "types": tmp_path / "absent_types.py"})
    elif name == "N01":
        p = paths({"wa": wa})
    else:
        p = paths({"wa": wa})
    ok, detail = run_gate(name, p, tmp_path / "run")
    assert ok is False, f"{name} passed on {BASE_COMMIT}: {detail}"


@pytest.mark.parametrize("mid,key,old,new,gate", MUTANTS, ids=[x[0] for x in MUTANTS])
def test_mutant(mid, key, old, new, gate, tmp_path):
    p = _mutant_paths(tmp_path, key, old, new)
    ok, detail = run_gate(gate, p, tmp_path / "run")
    assert ok is False, f"mutant {mid} NOT killed by {gate}: {detail}"
    assert not str(detail).startswith("gate raised"), f"mutant {mid}: gate crashed, not a clean red: {detail}"


def test_registry_covers_manifest_defaults():
    """Every default_params key of every committed manifest is allowlisted for its step and its default passes."""
    m = load_rec(paths())
    import importlib.util as u
    s = u.spec_from_file_location("n1types_chk", str(REPO / FILES["types"]))
    t = u.module_from_spec(s)
    s.loader.exec_module(t)
    step_of = {"trse.json": 0, "window_optimizer.json": 1, "scorer_meta.json": 2, "full_scoring.json": 3,
               "ml_meta.json": 4, "reinforcement.json": 5, "prediction.json": 6}
    bad = []
    for fn, step in step_of.items():
        dp = json.loads((REPO / "agent_manifests" / fn).read_text()).get("default_params", {})
        for k, v in dp.items():
            spec = t.spec_for(step, k)
            if spec is None:
                bad.append((fn, k, "unlisted"))
                continue
            ok, _rep, why = m.typed_value(spec, v)
            if not ok and why != "opaque":
                bad.append((fn, k, why))
    assert not bad, f"manifest defaults not covered: {bad}"
