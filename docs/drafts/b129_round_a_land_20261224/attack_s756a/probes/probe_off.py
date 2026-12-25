"""s756a point 5: switch off. HEAD+B119 (SRC_B), s727a (SRC_O) and s749a (SRC_N): the same case, everything compared.
Cases are mine: events inside the run, skipped steps, starts at Step 2, damaged policy files, notes left in the log."""
import contextlib, io, itertools, logging, re, collections
from lib import *
SRC = {k: module(os.environ["SRC_" + k], "agents.w_off_" + k) for k in "BON"}
logging.getLogger().handlers.clear(); logging.getLogger().addHandler(logging.NullHandler())
POL = {"mode off": {"step1_loopback": on(mode="off")}, "no section": {}, "limit 0": {"step1_loopback": on(max_loopbacks=0)},
       "section is a list": {"step1_loopback": ["on"]}, "damaged file": None, "ON (control)": {"step1_loopback": on()}}


def ev(name):
    def f(r, m, W):
        if name in ("halt in Step 1", "halt in Step 2", "shutdown in Step 1", "Step 1 fails", "Step 3 fails", "Step 2 cannot start"):
            at = int(re.search(r"Step (\d)", name).group(1))
            def child(cmd, step):
                if step == at and "cannot" in name: raise OSError(12, "no memory")
                if step == at and "fails" in name: return subprocess.CompletedProcess(cmd, 7, stdout="ERROR x", stderr="")
                out = r.plain(cmd, step)
                if step == at and "halt" in name: halt(r)
                if step == at and "shutdown" in name: r.agent._pipeline_running = False
                return out
            r.child = child
        elif name == "check false at the top":
            it = iter([True]); m.setattr(W, "check_safety", lambda: next(it, False))
        elif name == "check false at start": m.setattr(W, "check_safety", lambda: False)
        elif name == "first step skipped, then halt":
            r.fresh = {0, 2}; r.on_skip = {0: lambda: halt(r), 2: lambda: halt(r)}
        elif name == "complete search": complete(r)
        elif name == "zero survivors": r.own = [0, 0, 0]
    return f
EVENTS = ["plain", "zero survivors", "halt in Step 1", "halt in Step 2", "shutdown in Step 1", "Step 1 fails", "Step 3 fails",
          "Step 2 cannot start", "check false at the top", "check false at start", "first step skipped, then halt", "complete search"]
ROUTES = {"approve 1-3": (1, 2, 3), "poll 1-3": (1, 2, 3), "poll no auto": (1, 2, 3), "approve 0-3": (0, 1, 2, 3),
          "direct 1-3": (1, 3), "direct 2-3": (2, 3), "approve 2-3": (2, 3)}


def facts(W, pol, event, route):
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as d, pytest.MonkeyPatch.context() as mp:
        d, out, log = Path(d) / "run", io.StringIO(), []
        d.mkdir()
        with contextlib.redirect_stdout(out):
            r = rig(W, d, mp)
            (d / "watcher_policies.json").write_text("{damaged" if POL[pol] is None else json.dumps(
                {"test_mode": "no auto" not in route, "auto_approve_in_test_mode": True, **POL[pol]}))
            (d / "watcher_decisions.jsonl").write_text(json.dumps({"step": 1, "action": "window_started", "search_id": r.first.search_id}) + "\n")
            if "2-3" in route: T.earlier_files(r)
            for lv in ("info", "warning", "error", "exception"):
                mp.setattr(W.logger, lv, lambda x, *a, lv=lv, **k: log.append((lv, x % a if a else x)))
            req = ask(r, ROUTES[route])
            with mp.context() as m:
                ev(event)(r, m, W)
                if route.startswith("poll"): code = r.agent._poll_pending_approval()
                elif route.startswith("approve"): code = cli(W, r, m, "--approve")
                else: code = cli(W, r, m, "--run-pipeline", "--start-step", str(ROUTES[route][0]), "--end-step", "3")
        files = {str(p.relative_to(d)): p.read_bytes().decode("utf-8", "replace") for p in sorted(d.rglob("*"))
                 if p.is_file() and ".db" not in p.name and p.suffix != ".npz"}
        got = dict(argv=r.argv, files=files, texts=r.texts, log=log, code=code, out=out.getvalue(),
                   search=r.ledger.search_state(r.first.search_id), req=req.read_text() if req.exists() else None)
        os.chdir(cwd)

        def plain(x):
            x = json.dumps(x, default=str, sort_keys=True).replace(str(d), "<D>").replace(d.parent.name, "<D>")
            x = x.replace(r.first.search_id, "<S>").replace(r.first.search_id[:16], "<S>")
            x = re.sub(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(\.\d+)?|\d{8}_\d{6}", "<T>", x)
            return re.sub(r"rig_\d+|\d+\.\d{4,}|\b[0-9a-f]{40,64}\b|--[0-9a-f]{40,64}", "<N>", x)
        return {k: plain(v) for k, v in got.items()}, r.steps, code


n, bad, seen = 0, [], collections.Counter()
ctl = 0
for pol, event, route in itertools.product(POL, EVENTS, ROUTES):
    b, o, w = (facts(SRC[k], pol, event, route) for k in "BON")
    if "control" in pol:
        ctl += (w[0] != o[0]) ; seen["control: s749a differs from HEAD+B119"] += w[0] != b[0]; continue
    n += 1
    seen[f"children {w[1]} code {w[2]}"] += 1
    for who, x in (("HEAD+B119", b), ("s727a", o)):
        d = [k for k in w[0] if w[0][k] != x[0][k]]
        if d: bad.append((pol, event, route, who, d)); print("DIFFERS", bad[-1], [(x[0][k][-300:], w[0][k][-300:]) for k in d][:1])
print(f"{n} switch-off cases, each against HEAD+B119 and against s727a: {len(bad)} differences")
print("control, switch on: s749a differs from s727a in", ctl, "of", len(EVENTS) * len(ROUTES))
for k, v in seen.items(): print("  ", v, "x", k)
