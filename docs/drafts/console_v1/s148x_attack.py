"""s148x attack proofs for the s142a/s144a/s145a console additions (row B110). Read-only on the worktree.

Every case runs on a private fixture copy (temp dir), the server binds 127.0.0.1 on a free port
(never 7690). Browser proofs use local headless Chrome --dump-dom against that loopback port only.
Run:  python3 docs/drafts/console_v1/s148x_attack.py          (stdlib + local google-chrome)
"""
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "observation_console"))
import serve  # noqa: E402

FIX = os.path.join(ROOT, "observation_console", "fixtures")
Q1, Q4, MAN = "SYNTHETIC_q1_pool_aggregates.json", "SYNTHETIC_q4_walkforward.json", "SYNTHETIC_copy_manifest.json"


class Fixtures:
    def __enter__(self):
        self.tmp = tempfile.mkdtemp(prefix="s148x_")
        self.dir = os.path.join(self.tmp, "fixtures")
        shutil.copytree(FIX, self.dir)
        self.old, serve.FIXTURES_DIR = serve.FIXTURES_DIR, self.dir
        return self

    def __exit__(self, *a):
        serve.FIXTURES_DIR = self.old
        shutil.rmtree(self.tmp)

    def edit(self, name, fn):
        p = os.path.join(self.dir, name)
        doc = json.load(open(p))
        fn(doc)
        open(p, "w").write(json.dumps(doc))  # allow_nan default: writes NaN/Infinity literals
        m = json.load(open(os.path.join(self.dir, MAN)))
        m["copies"][name]["sha256_at_copy"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        open(os.path.join(self.dir, MAN), "w").write(json.dumps(m))


def strict_json_ok(obj):
    """What the browser's JSON.parse sees: the server body is json.dumps(obj); NaN/Infinity are not JSON."""
    try:
        json.dumps(obj, allow_nan=False)
        return True
    except ValueError:
        return False


def show(tag, verdict, detail):
    print("%-5s %-7s %s" % (tag, verdict, detail), flush=True)


def chrome_dom(fixdir):
    """Serve fixdir on a free loopback port, dump the rendered DOM with local headless Chrome."""
    serve.FIXTURES_DIR = fixdir
    srv = serve.make_server(0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        prof = tempfile.mkdtemp(prefix="s148x_chrome_")
        r = subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-first-run",
                            "--user-data-dir=" + prof, "--virtual-time-budget=4000", "--dump-dom",
                            "http://127.0.0.1:%d/" % port], capture_output=True, text=True, timeout=60)
        shutil.rmtree(prof, ignore_errors=True)
        return r.stdout
    finally:
        srv.shutdown()


def card_state(dom, card):
    m = re.search(r'data-card="%s".*?class="state card-state[^"]*">([^<]*)<' % card, dom, re.S)
    return m.group(1) if m else "?"


def main():
    # A1  NaN estimate: the server state is ok, the body is not JSON, the browser loses the whole quadrant.
    with Fixtures() as f:
        f.edit(Q1, lambda d: d["pools"][0].update(pool_hit_probability=float("nan")))
        env = serve.build_panel("q1_candidate_landscape")
        p0 = env["data"]["pools"][0]
        show("A1", "BROKEN", "pool 001 NaN: states=%s pct=%r raw=%r strict-JSON=%s" %
             (env["states"], p0["pool_hit_probability_pct"], p0["pool_hit_probability"], strict_json_ok(env)))
        dom = chrome_dom(f.dir)
        show("A1b", "BROKEN", "browser: Q1 card header=%r; tiles rendered=%d; headline=%r" % (
            card_state(dom, "q1"), dom.count('class="prob-tile"'),
            (re.search(r'id="q1-headline">(.*?)</span>', dom, re.S) or [None, "?"])[1][:60]))
    # A2  Infinity in landscape values passes the number check and breaks the body the same way.
    with Fixtures() as f:
        f.edit(Q1, lambda d: d["synthetic_practice_landscape"]["values"].__setitem__(5, float("inf")))
        env = serve.build_panel("q1_candidate_landscape")
        lg = env["data"]["synthetic_practice_landscape"]["legend"]
        show("A2", "BROKEN", "landscape Infinity: states=%s legend max=%r strict-JSON=%s" %
             (env["states"], lg["max"], strict_json_ok(env)))
    # A3  NaN 'said' in the Q4 history: same failure, whole Q4 card.
    with Fixtures() as f:
        f.edit(Q4, lambda d: d["probability_history"]["entries"][0].update(said=float("nan")))
        env = serve.build_panel("q4_learning_curves")
        show("A3", "BROKEN", "Q4 said NaN: states=%s strict-JSON=%s" % (env["states"], strict_json_ok(env)))
    # A4  Allow-list checks names, not types: a list of numbers rides in through every new allowed field.
    smug = [123, 456, 789, 42]
    with Fixtures() as f:
        def put(d):
            p = d["pools"][0]
            p.update(pool_hit_probability=smug, created=smug, calibration_state=smug, calibration_n=smug)
            p["probability_steps"][0]["step"] = {"pool_members": smug}
            d["synthetic_practice_landscape"]["practice_pool_size_k"] = {"draws": smug}
        f.edit(Q1, put)
        env = serve.build_panel("q1_candidate_landscape")
        body = json.dumps(env)
        p0 = env["data"]["pools"][0]
        show("A4", "BROKEN", "served verbatim: hit_prob=%r created=%r cal_state=%r cal_n=%r step=%r k=%r; "
             "'456' in body=%s; withheld=%s" % (p0["pool_hit_probability"], p0["created"], p0["calibration_state"],
             p0["calibration_n"], p0["probability_steps"][0]["step"],
             env["data"]["synthetic_practice_landscape"]["practice_pool_size_k"], "456" in body,
             env["withheld_fields"]))
    # A5  Q4 probability_history (new in s144a) has no allow-list at all.
    with Fixtures() as f:
        def put5(d):
            h = d["probability_history"]
            h["pool_members"] = smug
            h["entries"][0]["draw_value"] = 456
        f.edit(Q4, put5)
        env = serve.build_panel("q4_learning_curves")
        h = env["data"]["probability_history"]
        show("A5", "BROKEN", "Q4 served: pool_members=%r entries[0].draw_value=%r withheld_fields=%r" %
             (h.get("pool_members"), h["entries"][0].get("draw_value"), env.get("withheld_fields")))
    # A6  Out-of-range 'said': server says 'not available', the raw number is still served and charted.
    with Fixtures() as f:
        f.edit(Q4, lambda d: d["probability_history"]["entries"][3].update(said=7.5))
        env = serve.build_panel("q4_learning_curves")
        e3 = env["data"]["probability_history"]["entries"][3]
        dom = chrome_dom(f.dir)
        lines = re.findall(r'<polyline points="([^"]*)"[^>]*stroke: var\(--series-1\)', dom)
        hist = lines[-1].split() if lines else []
        ys = [float(p.split(",")[1]) for p in hist]
        show("A6", "BROKEN", "said=7.5: pct=%r raw said=%r; history line has %d points (of %d entries), "
             "y range %.0f..%.0f px of 120 (the 750%% point squashes the rest flat)" %
             (e3["pool_hit_probability_pct"], e3["said"], len(hist),
              len(env["data"]["probability_history"]["entries"]), min(ys or [0]), max(ys or [0])))
    # A7  Collapsed-header 'newest' is a string compare: an offset time or a junk string wins.
    with Fixtures() as f:
        def put7(d):
            for i, p in enumerate(d["pools"]):
                p["created"] = "2026-12-08T09:%02d:00Z" % i
            d["pools"][1]["created"] = "2026-12-08T10:00:00+05:00"   # = 05:00Z, the OLDEST
        f.edit(Q1, put7)
        n = serve.build_panel("q1_candidate_landscape")["data"]["newest_pool"]
        show("A7", "BROKEN", "offset time: newest=%s created=%s (actually 05:00Z, oldest)" % (n["pool_id"], n["created"]))
    with Fixtures() as f:
        f.edit(Q1, lambda d: d["pools"][2].update(created="unknown"))
        n = serve.build_panel("q1_candidate_landscape")["data"]["newest_pool"]
        show("A7b", "BROKEN", "junk created='unknown': newest=%s" % n["pool_id"])
    # A8  Calibration label: every non-positive-int n, or another state word, reads UNCALIBRATED.
    res = {repr(n): serve.calibration_label("calibrated", n) for n in (0, -1, None, "40", 40.0, True, [40], 1)}
    res["state 'Calibrated'"] = serve.calibration_label("Calibrated", 40)
    ok = all(v == serve.UNCALIBRATED for k, v in res.items() if k != "1")
    show("A8", "holds" if ok else "BROKEN", res)
    # A9  Estimates outside [0,1], bool, text, NaN, None -> 'not available', never 0%.
    vals = (-0.01, 1.01, True, "0.05", None, float("nan"), [0.05], float("inf"))
    res = {repr(v): serve.probability_view(v, 20, "x")["pool_hit_probability_pct"] for v in vals}
    show("A9", "holds" if set(res.values()) == {serve.NOT_AVAILABLE} else "BROKEN", res)
    # A10 Luck k/1000 and difference for sizes not in the fixture.
    res = {repr(k): (serve.probability_view(0.05, k, "x")["luck_pct"],
                     serve.probability_view(0.05, k, "x")["difference_vs_luck_text"])
           for k in (1, 7, 150, 999, 1000, 1001, 0, -5, 20.0, True)}
    show("A10", "holds*", res)
    # A11 Rounding: the shown percentage, luck and difference do not add up; 10.0% vs 10%.
    v = serve.probability_view(0.0215, 20, "x")
    show("A11", "nit", "p=0.0215 k=20 -> %s, luck %s, %s ; p=0.0999 -> %s ; p=0.1 -> %s" % (
        v["pool_hit_probability_pct"], v["luck_pct"], v["difference_vs_luck_text"],
        serve.pct_text(0.0999), serve.pct_text(0.1)))
    # A12 Legend edge data.
    for name, values in (("constant", [5.0] * 1000), ("one cell", [3.0]), ("negative", [-3.0, -1.0, 2.0, 0.0]),
                         ("NaN", [1.0, float("nan")]), ("bool", [1.0, True]), ("empty", [])):
        with Fixtures() as f:
            f.edit(Q1, lambda d: d["synthetic_practice_landscape"].update(values=values))
            env = serve.build_panel("q1_candidate_landscape")
            L = (env["data"] or {}).get("synthetic_practice_landscape", {})
            lg = L.get("legend", {})
            show("A12", "", "%-8s states=%s min=%r max=%r ticks=%r members[:5]=%r marker=%r" % (
                name, env["states"], lg.get("min"), lg.get("max"), lg.get("ticks"),
                (L.get("practice_pool_members") or [])[:5], (lg.get("pool_marker") or "")[:40]))


if __name__ == "__main__":
    main()
