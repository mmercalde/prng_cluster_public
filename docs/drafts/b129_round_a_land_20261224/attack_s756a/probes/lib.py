"""s756a helpers. TREE=<tree with tests/>, SRC=<watcher_agent.py to run> (default: the tree's own)."""
import json, os, subprocess, sys, tempfile, types
from pathlib import Path
import pytest
TREE = Path(os.environ["TREE"])
sys.path[:0] = [str(TREE), str(TREE / "tests")]
import test_watcher_b109_loopback as T
from test_watcher_b109_loopback import PARAMS, Rig, complete, killed_in, lines, on, resync, switch


def module(path, name):
    mod = types.ModuleType(name)
    mod.__file__, mod.__package__ = str(TREE / "agents/watcher_agent.py"), "agents"
    sys.modules[name] = mod
    exec(compile(Path(path).read_text(), name, "exec"), mod.__dict__)
    # run_pipeline reads the reason from /tmp/agent_halt when it is halted at its start: a stand-in
    import builtins, io
    mod.open = lambda p, *a, **k: io.StringIO("stand-in halt") if str(p) == "/tmp/agent_halt" else builtins.open(p, *a, **k)
    return mod


def cli(W, r, mp, *argv):
    with mp.context() as m:
        m.setattr(W, "WatcherAgent", lambda config: r.agent)
        m.setattr(sys, "argv", ["watcher_agent.py", *argv])
        try:
            W.main()
        except SystemExit as e:
            return e.code
    return 0


def ask(r, steps):
    p = r.tmp / "pending_approval.json"
    p.write_text(json.dumps({"status": "pending", "request_id": "r1", "steps_to_run": list(steps)}))
    r.agent.config.pending_approval_file = str(p)
    return p


def open_search(W, r):
    """the search an approval route (no params) would use"""
    r.ledger.close_search(r.first.search_id, "x")
    final = W._step1_cli_final_params(r.agent, None, None)
    r.first, _ = r.ledger.open_search(
        configuration=W.step1_presented_configuration(final, None), range_start=T.RANGE[0],
        range_end_exclusive=T.RANGE[1], opened_reason="operator", opened_by_ref="t", repository_commit="t",
        dataset={"dataset_version_id": "v1", "dataset_sha256": "d" * 64, "input_manifest_sha256": "m" * 64,
                 "dataset_lineage_id": "lin"})


def policies(r, loop, auto=True):
    d = {"test_mode": auto, "auto_approve_in_test_mode": auto}
    if loop is not None:
        d["step1_loopback"] = loop
    (r.tmp / "watcher_policies.json").write_text(json.dumps(d))


def rig(W, tmp, mp, own=(60, 60, 60), loop=True, auto=True, step5=(0,) * 4):
    r = Rig(W, tmp, mp, own=list(own), policy=on(), pins=None, step5=list(step5))
    policies(r, on() if loop is True else loop, auto)
    open_search(W, r)
    (tmp / "data.json").write_text("synthetic")
    r.fresh, r.on_skip, r.kids = set(), {}, []

    def fresh(step):
        if step in r.fresh:
            if step in r.on_skip:
                r.on_skip.pop(step)()
            return True, "stub: fresh", False
        return False, "stub: stale", False
    mp.setattr(W, "check_output_freshness", fresh)
    mp.setattr(W, "check_step3_history_freshness", lambda p: (True, "stub: fresh"))
    mp.setattr(W, "check_step0_context_identity", lambda params=None, invocation=None: fresh(0))
    base = Rig.child

    def child(cmd, step):
        if step in (0, 6):
            r.argv.append((step, list(cmd)))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return base(r, cmd, step)
    r.plain = child
    r.child = child
    return r


def halt(r, why="a person stopped it"):
    (r.tmp / "halt").write_text(why)


def on_look(W, m, action, nth=1):
    """`action` right after the nth read of the window"""
    real, n = W.unfinished_loopback, []

    def look(*a):
        got = real(*a)
        n.append(1)
        if len(n) == nth:
            action()
        return got
    m.setattr(W, "unfinished_loopback", look)


def archived(r):
    return [json.loads(p.read_text())["status"] for p in sorted(r.tmp.glob("watcher_requests/archive/*.json"))]


def go(W, r, mp, route):
    return r.agent._poll_pending_approval() if route == "poll" else cli(W, r, mp, "--approve")


def state(r, req, code, n=0, t=0, k=0):
    act = lines(r)[k:] if (r.tmp / "watcher_decisions.jsonl").exists() else []
    return (f"children {r.steps[n:]} code {code} request {'PENDING' if req.exists() and json.loads(req.read_text())['status'] == 'pending' else ('left:' + repr(req.read_text()[:60])) if req.exists() else archived(r)}"
            f" halt file {r.halted} log {act} texts {[x.splitlines()[0][:90] for x in r.texts[t:]]}")
