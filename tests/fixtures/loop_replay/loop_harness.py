"""Shared harness for the item 6 loop tests (lane D): tests/test_loop_wiring.py and
tests/test_loop_entry_replay.py. CPU only, synthetic draws only, no network, no GPU.

Written BLIND to lanes A, B, C, G, N: it uses only the names of plan v4
(docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md §3-§6) and the owner decisions of 2026-11-30.

Environment:
  LOOP_CODE_ROOT   tree under test (default: this repo). Red-on-old: point it at a clone of 2eb65de.
  LOOP_TEST_DIR    work dir (default ~/tfm_loop_selftest/run_<stamp>; refused under /tmp, /dev/shm,
                   /var/tmp and under <repo>/data, because workspaces are git clones holding .py files).
  LOOP_MUTANT      a mutant id (set by --mutants; see each test file's MUTANTS table)

Gate status words: PASS; FAIL with kind MISSING (file or module under test absent), INTERFACE
(a switch the plan names is not accepted), BEHAVIOUR (ran and did the wrong thing); and
NOT_BUILT (the plan puts this behind a switch the owner deferred; reported, never a pass).
"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CODE = Path(os.environ.get("LOOP_CODE_ROOT", REPO)).resolve()
WORK = Path(os.environ.get("LOOP_TEST_DIR",
                           Path.home() / "tfm_loop_selftest" / time.strftime("run_%Y%m%dT%H%M%S"))).resolve()
OBSERVER = HERE / "observer"
STUB_SRC = HERE / "step_stub.src"
PY = sys.executable
MUTANT = os.environ.get("LOOP_MUTANT") or None
MUT_HITS = {"n": 0}
for _bad in ("/tmp", "/dev/shm", "/var/tmp", str(REPO / "data")):
    if str(WORK) == _bad or str(WORK).startswith(_bad + "/"):
        raise SystemExit(f"LOOP_TEST_DIR {WORK} is under {_bad}; refused (evidence must survive)")


# ------------------------------------------------------------------------------- gates ----
class Missing(Exception):
    pass


class Interface(Exception):
    pass


class NotBuilt(Exception):
    pass


class GateFail(AssertionError):
    def __init__(self, tag, msg):
        super().__init__(f"[{tag}] {msg}")
        self.tag = tag


def check(cond, tag, msg=""):
    if not cond:
        raise GateFail(tag, msg)


def mut(name):
    """Count a reached IN/OUT mutant applied by the harness itself."""
    if MUTANT == name:
        MUT_HITS["n"] += 1
        return True
    return False


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def now_z(offset_s=0.0):
    return (datetime.now(timezone.utc) + timedelta(seconds=offset_s)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def run_gate(name, fn):
    t0 = time.time()
    try:
        info = fn()
        return {"gate": name, "status": "PASS", "info": info, "s": round(time.time() - t0, 1)}
    except GateFail as e:
        return {"gate": name, "status": "FAIL", "kind": "BEHAVIOUR", "tag": e.tag, "msg": str(e)[:1500],
                "s": round(time.time() - t0, 1)}
    except Missing as e:
        return {"gate": name, "status": "FAIL", "kind": "MISSING", "msg": str(e)[:800]}
    except Interface as e:
        return {"gate": name, "status": "FAIL", "kind": "INTERFACE", "msg": str(e)[:800]}
    except NotBuilt as e:
        return {"gate": name, "status": "NOT_BUILT", "msg": str(e)[:800]}
    except Exception as e:                                         # noqa: BLE001
        return {"gate": name, "status": "FAIL", "kind": "ERROR",
                "msg": f"{type(e).__name__}: {e}"[:800], "tb": traceback.format_exc()[-1500:]}


def main(gates, mutants, argv=None, test_file=None):
    """CLI shared by both test files. --only PREFIX, --mutants [ID,ID], --list."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--mutants", nargs="?", const="ALL", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--result-json", default=None)
    a = ap.parse_args(argv)
    if a.list:
        for g, (fn, _r) in gates.items():
            print(g, "-", (fn.__doc__ or "").strip().splitlines()[0])
        for m, (kind, gate, desc) in mutants.items():
            print(m, kind, gate, desc)
        return 0
    WORK.mkdir(parents=True, exist_ok=True)
    if a.mutants:
        return run_mutants(gates, mutants, a.mutants, test_file)
    res = []
    for g, (fn, red_until) in gates.items():
        if a.only and not g.startswith(a.only):
            continue
        r = run_gate(g, fn)
        r["expected_red_until"] = red_until
        if MUTANT:
            r["mutant"] = MUTANT
            r["mutant_hits"] = MUT_HITS["n"] + count_obs_mutant_hits(MUTANT) + src_mutant_hits(MUTANT)
        res.append(r)
        print(json.dumps({k: r[k] for k in r if k not in ("info", "tb")})[:900], flush=True)
    out = Path(a.result_json) if a.result_json else WORK / f"results_{Path(test_file or 'x').stem}.json"
    out.write_text(json.dumps(res, indent=1, default=str))
    bad = [r for r in res if r["status"] != "PASS"]
    print(f"SUMMARY {len(res) - len(bad)}/{len(res)} PASS; results {out}", flush=True)
    return 1 if bad else 0


def count_obs_mutant_hits(mutant):
    n = 0
    for p in WORK.rglob("obs/*.jsonl"):
        for line in p.read_text().splitlines():
            if '"mutant_hit"' in line and f'"{mutant}"' in line:
                n += 1
    return n


def run_mutants(gates, mutants, which, test_file):
    ids = list(mutants) if which == "ALL" else [x for x in which.split(",") if x]
    out = []
    for mid in ids:
        kind, gate, desc = mutants[mid]
        wd = WORK / "mutants" / mid
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir(parents=True)
        rj = wd / "result.json"
        env = dict(os.environ, LOOP_MUTANT=mid, LOOP_TEST_DIR=str(wd), CUDA_VISIBLE_DEVICES="")
        p = subprocess.run([PY, "-u", str(test_file), "--only", gate, "--result-json", str(rj)],
                           env=env, capture_output=True, text=True, timeout=3600)
        rs = json.loads(rj.read_text()) if rj.is_file() else []
        r = next((x for x in rs if x["gate"] == gate), None)
        hits = (r or {}).get("mutant_hits", 0)
        if r is None:
            verdict = "NO_RESULT"
        elif r["status"] == "PASS":
            verdict = "SURVIVED"
        elif r.get("kind") == "BEHAVIOUR" and hits > 0:
            verdict = "KILLED"
        elif hits == 0:
            verdict = "NOT_REACHED"
        else:
            verdict = f"FAILED_{r.get('kind') or r['status']}"   # not a kill: gate not runnable
        row = {"mutant": mid, "kind": kind, "gate": gate, "desc": desc, "verdict": verdict,
               "hits": hits, "gate_status": (r or {}).get("status"), "gate_kind": (r or {}).get("kind"),
               "tag": (r or {}).get("tag"), "msg": ((r or {}).get("msg") or "")[:300]}
        out.append(row)
        print(json.dumps(row), flush=True)
    (WORK / f"mutants_{Path(test_file).stem}.json").write_text(json.dumps(out, indent=1))
    killed = sum(r["verdict"] == "KILLED" for r in out)
    print(f"MUTANTS killed {killed}/{len(out)}", flush=True)
    return 0 if killed == len(out) else 1


# --------------------------------------------------------------------------- processes ----
def shims_dir():
    d = WORK / "shims"
    if not (d / "ssh").exists():
        d.mkdir(parents=True, exist_ok=True)
        for t in ("ssh", "scp", "rsync"):
            (d / t).write_text(f'#!/bin/bash\necho "{t} $*" >> "${{LOOPTEST_SHIM_LOG:-/dev/null}}"\nexit 255\n')
            (d / t).chmod(0o755)
    return d


def case_env(case, extra=None):
    """Environment of one test case: shims first on PATH, observer first on PYTHONPATH."""
    (case / "obs").mkdir(parents=True, exist_ok=True)
    (WORK / "tmp").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(WORK / "tmp"),
               PATH=f"{shims_dir()}:{os.path.dirname(PY)}:{env.get('PATH', '')}",
               # [ITEM6 sync] "." as WATCHER's documented launch (PYTHONPATH=. python3 agents/watcher_agent.py,
               # docs/CANONICAL_PIPELINE_AND_CH13_WITH_STARTUP_COMPLETE.md:236); every loop run has cwd = workspace
               PYTHONPATH=f"{OBSERVER}{os.pathsep}.", LOOPTEST_OBS_DIR=str(case / "obs"),
               LOOPTEST_SHIM_LOG=str(case / "shim.log"))
    env.pop("LOOPTEST_HOLD_C13_S", None)
    env.pop("LOOPTEST_HOLD_ONCE", None)
    if MUTANT and MUTANT.startswith("M_") and MUTANT in OBSERVER_MUTANTS:
        env["LOOPTEST_MUTANT"] = MUTANT
    else:
        env.pop("LOOPTEST_MUTANT", None)
    env.update(extra or {})
    return env


OBSERVER_MUTANTS = {"M_Q3_PENDING", "M_NOFLOCK", "M_OPEN_TAIL_DROP", "M_HIDE_PENDING",
                    "M_E43G_NOLIVE",   # [ITEM6 sync]
                    "M_E41S_NOCHECK"}  # [ITEM6 fix N-a]


def obs_events(case):
    ev = []
    d = case / "obs"
    if d.is_dir():
        for p in sorted(d.glob("*.jsonl")):
            for line in p.read_text().splitlines():
                try:
                    ev.append(json.loads(line))
                except ValueError:
                    pass
    return sorted(ev, key=lambda e: e.get("t", 0))


def starts(case, script):
    return [e for e in obs_events(case) if e["ev"] == "start" and e.get("script") == script]


def graders(case):
    """[ITEM6 sync] Chapter 13 grade calls (argv has --once); lane A's `--help` interface probe
    (agents/watcher_loop.py c13_interface, CLAUDE.md rule 7) grades nothing and is not counted."""
    return [e for e in starts(case, "chapter_13_orchestrator.py") if "--once" in (e.get("argv") or [])]


def shim_calls(case):
    p = case / "shim.log"
    return p.read_text().splitlines() if p.is_file() else []


def net_connects(case):
    return [e for e in obs_events(case) if e["ev"] == "connect" and not e.get("loopback")]


def pending_writes(case):
    return [e for e in obs_events(case) if e["ev"] in ("pw_open", "pw_move")]


def run(cmd, cwd, env, timeout=1800):
    return subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)


def spawn(cmd, cwd, env, log):
    f = open(log, "w")
    return subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=f, stderr=subprocess.STDOUT,
                            start_new_session=True)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


def wait_for(pred, timeout, step=0.2):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(step)
    return False


def kill_tree_wait(pids, timeout=60):
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    wait_for(lambda: not any(pid_alive(p) for p in pids), timeout)


# ------------------------------------------------------------------------- synthetic data ----
D0 = date(2001, 3, 1)


def synthetic_history(n_draws, seed=20261130):
    """n_draws draws in REAL-TIME order (midday then evening), values from a fixed RNG. A test
    never prints a value."""
    import random
    rnd = random.Random(seed)
    keys = []
    d = D0
    while len(keys) < n_draws:
        keys.append((d.isoformat(), "midday"))
        if len(keys) < n_draws:
            keys.append((d.isoformat(), "evening"))
        d += timedelta(days=1)
    return [{"date": k[0], "session": k[1], "draw": rnd.randrange(1000)} for k in keys]


def canonical(rows):
    """File order of a version (DAILY3 contract: per date, evening BEFORE midday)."""
    return sorted(rows, key=lambda r: (r["date"], 0 if r["session"] == "evening" else 1))


def next_key(key):
    d, s = key
    if s == "midday":
        return (d, "evening")
    return ((date.fromisoformat(d) + timedelta(days=1)).isoformat(), "midday")


# ------------------------------------------------------------------------------ workspace ----
def mlw():
    p = CODE / "scripts" / "make_loop_workspace.py"
    if not p.is_file():
        raise Missing(f"{p} does not exist")
    return p


# Source-patch mutants of scripts/make_loop_workspace.py: (old, new). The weakened source is
# written as .src under WORK/mut_src and executed in place of the script (never a .py file).
SRC_PATCHES = {
    "M_W01_NONEMPTY": ("    if os.path.exists(ws) and (not os.path.isdir(ws) or os.listdir(ws)):",
                       "    if False:"),
    "M_W03_SHA": ("    if ti.get(\"file_sha256\") != scored_sha:", "    if False:"),
    "M_W04_PRED": ("           \"dataset_lineage_id\": lineage, \"predecessor_sha256\": predecessor,",
                   "           \"dataset_lineage_id\": lineage, \"predecessor_sha256\": None,"),
    # [ITEM6 fix s27a] Beta X-ITEM6 R1 Finding 2: the three old publisher behaviours
    "M_PUB_ORDER": ("    keys = sorted(hist, key=_release_key)[:a.upto]",
                    "    keys = list(hist)[:a.upto]"),                  # prefix in file order
    "M_PUB_LASTROW": ("    first, last = keys[0], PC.latest_draw_key(rows)",
                      "    first, last = keys[0], (rows[-1][\"date\"], rows[-1][\"session\"])"),
    "M_PUB_NOK1": ("    if a.no_outcome_known:", "    if True:"),     # publish without K1
}
SRC_PATCHES["M_PUB_ORDER_W"] = SRC_PATCHES["M_PUB_ORDER"]           # the same patches, W06 ids
SRC_PATCHES["M_PUB_LASTROW_W"] = SRC_PATCHES["M_PUB_LASTROW"]
SRC_PATCHES["M_PUB_NOK1_W"] = SRC_PATCHES["M_PUB_NOK1"]


def mlw_cmd():
    path = mlw()
    if MUTANT in SRC_PATCHES:
        old, new = SRC_PATCHES[MUTANT]
        src = path.read_text()
        if old in src:
            src = src.replace(old, new)
            msrc = WORK / "mut_src" / f"make_loop_workspace.{MUTANT}.src"
            msrc.parent.mkdir(parents=True, exist_ok=True)
            msrc.write_text(src)
            hit = WORK / "mut_src" / f"{MUTANT}.hits"
            boot = ("import sys; src=open(sys.argv[1]).read(); f=sys.argv[2]; sys.argv=[f]+sys.argv[3:]; "
                    f"open({str(hit)!r},'a').write('x'); "
                    "g={'__name__':'__main__','__file__':f}; exec(compile(src, f+'@mutant', 'exec'), g)")
            return [PY, "-c", boot, str(msrc), str(path)]
    return [PY, str(path)]


def src_mutant_hits(mutant):
    p = WORK / "mut_src" / f"{mutant}.hits"
    return len(p.read_text()) if p.is_file() else 0


def make_ws(case, *, overlay=True, extra=()):
    """A loop workspace from CODE (clone + overlay of CODE's uncommitted files)."""
    ws = case / "ws"
    if ws.exists():
        shutil.rmtree(ws)
    case.mkdir(parents=True, exist_ok=True)
    cmd = [*mlw_cmd(), "create", "--source", str(CODE), "--workspace", str(ws), "--shared"]
    if overlay:
        cmd.append("--overlay-uncommitted")
    frag = CODE / "docs" / "drafts" / "item6_v1" / "manifest_fragments"
    if frag.is_dir() and any(frag.glob("*.json")):
        cmd += ["--manifest-fragments", str(frag)]
    cmd += list(extra)
    p = run(cmd, case, case_env(case))
    check(p.returncode == 0, "SETUP", f"make_loop_workspace create rc={p.returncode}: {p.stderr[-600:]}")
    return ws


def marker(ws):
    return json.loads((ws / "loop_workspace.json").read_text())


def publish(case, ws, rows=None, *, known_log=None, published_utc=None, history=None, upto=None,
            no_k1=False):
    """Publish one version through make_loop_workspace publish (the supported flow).
    rows: the version's draws (any order; written as one canonical-order history file, --upto all);
    or history + upto: one existing history file (any order) and the release-order prefix length.
    [ITEM6 fix s27a, Beta X-ITEM6 R1 Finding 2] The PUBLISHER writes the K1 outcome-known lines
    (pool_contract.outcome_known_intake -> append_outcome_known) before the pointer moves; this
    helper no longer appends them itself. With known_log, it checks afterwards that every draw new
    in this version has a K1 line in that log written no later than the version's published_utc.
    published_utc is passed only when given (default: the publisher's own clock, after K1)."""
    ptr = ws / "loop_pub" / "daily3_current.json"
    old = set()
    if ptr.is_file():
        cur = json.loads(ptr.read_text())
        old = {(r["date"], r["session"]) for r in json.loads((ws / "loop_pub" / cur["filename"]).read_text())}
    if history is None:
        hist = case / f"hist_{len(rows)}.json"
        hist.write_text(json.dumps(canonical(rows)))
        upto = len(rows)
    else:
        hist = Path(history)
    cmd = [*mlw_cmd(), "publish", "--workspace", str(ws), "--history", str(hist), "--upto", str(upto)]
    if published_utc:
        cmd += ["--published-utc", published_utc]
    if no_k1:
        cmd.append("--no-outcome-known")
    p = run(cmd, case, case_env(case))
    check(p.returncode == 0, "SETUP", f"publish rc={p.returncode}: {p.stderr[-400:]}")
    new_ptr = json.loads(ptr.read_text())
    if known_log is not None:
        vrows = json.loads((ws / "loop_pub" / new_ptr["filename"]).read_text())
        new = {(r["date"], r["session"]) for r in vrows} - old
        lines = [json.loads(x) for x in Path(known_log).read_text().splitlines()
                 if x.strip()] if Path(known_log).is_file() else []
        known = {(o.get("date"), o.get("session")): o.get("known_utc") for o in lines
                 if o.get("schema") == "tfm.e2e.outcome_known.v1"}
        miss = [k for k in new if k not in known]
        check(not miss, "K1", f"publisher wrote no outcome-known line for {len(miss)} new draws")
        late = [k for k in new if known[k] > new_ptr["published_utc"]]
        check(not late, "K1", f"{len(late)} known lines are later than the version's published_utc")
    return new_ptr


# ----------------------------------------------------------------- Step 6 model fixture ----
_FX = {}


def step6_fixture():
    """The vote-harness fixture (tests/test_e2e_vote_harness.py build_fixture: Step 3 rows from
    the real worker, LightGBM model + sidecar), plus a Step 5 training_input record in the
    sidecar (utils/training_input.py), built once per run."""
    if "fx" in _FX:
        return _FX["fx"]
    import importlib.util
    sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("tvh_fixture_loop", REPO / "tests" / "test_e2e_vote_harness.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    root = WORK / "step6_fixture"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    F = m.build_fixture(root)
    from utils.training_input import record_for_file
    sv = F["fx"] / "survivors_with_scores.json"
    sc_path = F["models"]["lightgbm"] / "best_model.meta.json"
    sc = json.loads(sc_path.read_text())
    sc.setdefault("data_context", {})["training_input"] = record_for_file(sv, F["n_rows"])
    # [ITEM6 sync] Step 6's seal refuses a sidecar with no label-history end
    # (prediction_generator.py:1221-1230); the fixture model's labels end at synthetic draw 30,
    # before every replay history this suite publishes (N0 >= 60), as tests/test_grading_link.py:1552-1554 does
    dc = sc["data_context"]
    if "holdout_window" not in dc and "training_window" not in dc:
        dc["training_window"] = {"start_draw": 1, "end_draw": 20, "draw_count": 20}
        dc["holdout_window"] = {"start_draw": 21, "end_draw": 30, "draw_count": 10}
    sc_path.write_text(json.dumps(sc, indent=2))
    fx = {"scored": sv, "sidecar": sc_path, "model": F["models"]["lightgbm"] / "best_model.txt",
          "fxdir": F["fx"], "rows": F["n_rows"]}
    _FX["fx"] = fx
    return fx


def import_checkpoint(case, ws, fx=None, *, scored=None, sidecar=None, model=None):
    fx = fx or step6_fixture()
    cmd = [*mlw_cmd(), "--import-checkpoint", "--workspace", str(ws),
           "--scored", str(scored or fx["scored"]), "--sidecar", str(sidecar or fx["sidecar"]),
           "--model", str(model or fx["model"])]
    return run(cmd, case, case_env(case))


def seed_step_outputs(ws, fx=None):
    """Upstream files a workspace holds after Steps 1-3 (fixture outputs, not a claim that those
    steps ran): survivors and window config in the workspace root."""
    fx = fx or step6_fixture()
    for name in ("forward_survivors.json", "reverse_survivors.json"):
        shutil.copy(fx["scored"], ws / name)
    shutil.copy(fx["fxdir"] / "optimal_window_config.json", ws / "optimal_window_config.json")


def install_stubs(ws, steps):
    """Replace the child scripts of `steps` (0-5 only) IN THE CLONE by the recording stub."""
    names = {0: ["trse_step0.py"], 1: ["window_optimizer.py"], 2: ["run_scorer_meta_optimizer.sh"],
             3: ["run_step3_full_scoring.sh"], 4: ["adaptive_meta_optimizer.py"],
             5: ["meta_prediction_optimizer_anti_overfit.py"]}
    done = []
    for s in steps:
        check(s != 6, "SETUP", "Step 6 is never stubbed")
        for n in names[s]:
            dst = ws / n
            if n.endswith(".sh"):
                dst.write_text(f'#!/bin/bash\nexec python3 "{ws}/.loop_stub_step.src" {s} "$@"\n')
                dst.chmod(0o755)
            else:
                shutil.copy(STUB_SRC, dst)
            done.append(n)
    shutil.copy(STUB_SRC, ws / ".loop_stub_step.src")
    return done


def stub_calls(ws):
    p = ws / "loop_stub_calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []


# ------------------------------------------------------------------- offline precondition ----
def p05_records(ws):
    d = ws / "dataset_provenance"
    out = []
    if d.is_dir():
        for p in sorted(d.glob("*.json")):
            doc = json.loads(p.read_text())
            xs = doc.get("execution_set") or {}
            out.append({"file": p.name, "fleet_status": doc.get("fleet_status"),
                        "fleet": [(n.get("node_id"), n.get("status")) for n in doc.get("fleet") or []],
                        "xset_remote_execution": xs.get("remote_execution",
                                                        (xs.get("content") or {}).get("remote_execution")),
                        "xset_raw": json.dumps(xs)[:600]})
    return out


def assert_offline(tag, case, ws, *, need_p05=True, dispatch=None):
    """Beta R3 Q4: a zero shim count alone is not proof. Requires, in order: P0.5 records written
    by WATCHER for dataset-consuming steps, each verified on [localhost] only with PASS and a
    local-only execution set; zero ssh/scp/rsync shim calls; zero non-loopback connects in any
    Python process of the case; and the leg's intended dispatch (`dispatch` = a script name that
    must have started) or refusal recorded by the caller."""
    recs = p05_records(ws)
    if need_p05:
        check(recs, tag, "no P0.5 provenance record: WATCHER never reached the dataset gate")
        for r in recs:
            check(r["fleet_status"] == "PASS" and r["fleet"] == [("localhost", "PASS")], tag,
                  f"P0.5 not verified on localhost only: {r}")
            check(r["xset_remote_execution"] is False or '"remote_execution": false' in r["xset_raw"], tag,
                  f"execution set in the P0.5 record is not local-only: {r['xset_raw'][:300]}")
    sc = shim_calls(case)
    check(not sc, tag, f"remote transport attempted: {sc[:4]}")
    nc = net_connects(case)
    check(not nc, tag, f"non-loopback connects: {nc[:4]}")
    if dispatch:
        check(starts(case, dispatch), tag, f"intended dispatch {dispatch} never started")
    return {"p05": recs, "shim_calls": 0, "connects": 0}


# --------------------------------------------------------------------------- the loop ----
WA = "agents/watcher_agent.py"


def wa_help():
    if "help" not in _FX:
        p = subprocess.run([PY, str(CODE / WA), "--help"], cwd=str(CODE), capture_output=True, text=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH="."), timeout=300)  # [ITEM6 sync]
        _FX["help"] = p.stdout + p.stderr
    return _FX["help"]


def need_flags(*flags):
    h = wa_help()
    miss = [f for f in flags if f not in h]
    if miss:
        raise Interface(f"watcher_agent.py --help lacks {miss} (plan v4 §4)")


def loop_cmd(ws, *, primary_k=20, seal_k=(20,), max_cycles=1, runs_dir=None, extra=()):
    m = marker(ws)
    cmd = [PY, str(ws / WA), "--loop", "--loop-watch-pointer", m["watched_pointer"],
           "--loop-runs-dir", str(runs_dir or (ws / "loop_runs")),
           "--loop-ledger-dir", str(ws / "loop_ledger"),
           "--loop-primary-k", str(primary_k), "--loop-seal-k", *[str(k) for k in seal_k],
           "--loop-max-cycles", str(max_cycles), "--loop-poll-seconds", "1"]
    return cmd + list(extra)


def cycles(ws, runs_dir=None):
    d = Path(runs_dir or (ws / "loop_runs"))
    out = []
    if d.is_dir():
        for c in sorted(p for p in d.iterdir() if p.is_dir() and (p / "context.json").is_file()):
            cj = c / "cycle.json"
            out.append({"dir": c, "context": json.loads((c / "context.json").read_text()),
                        "cycle": json.loads(cj.read_text()) if cj.is_file() else None})
    return sorted(out, key=lambda x: x["context"].get("started_utc", ""))


def ledger_lines(ws, name="sealed_pools.jsonl"):
    p = ws / "loop_ledger" / name
    return p.read_bytes() if p.is_file() else b""


def tree_digest(d, skip=()):
    """sha256 over (relpath, bytes) of every file under d, skipping names in `skip`."""
    h = hashlib.sha256()
    d = Path(d)
    if not d.exists():
        return None
    for p in sorted(x for x in d.rglob("*") if x.is_file()):
        rel = str(p.relative_to(d))
        if any(s in rel for s in skip):
            continue
        h.update(rel.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()
