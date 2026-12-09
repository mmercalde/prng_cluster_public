"""s148x attack, item 6: break one new feature at a time; report which console tests stay green.

Each mutation runs in its own copy (observation_console/ + tests/) under a temp dir, side by side.
Read-only on the worktree. Stdlib only.  Run:  python3 docs/drafts/console_v1/s148x_mutations.py
A mutation whose suite stays OK is a feature no test checks.
"""
import concurrent.futures
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
S, J, C = "observation_console/serve.py", "observation_console/static/app.js", "observation_console/static/style.css"

MUT = [
    ("M01 calibrated label accepts n=0", S,
     "and not isinstance(n, bool) and n > 0:", "and not isinstance(n, bool) and n >= 0:"),
    ("M02 collapsed header picks OLDEST pool", S,
     't >= newest_t', 't <= newest_t'),  # s151a: repointed to s150a A7 code
    ("M03 heat colours reversed (bright = lowest)", J,
     "c.style.background = heatColour(rankOf(v), rgb);", "c.style.background = heatColour(1 - rankOf(v), rgb);"),
    ("M04 pool-member outline never applied", J,
     '"heat-cell" + (members.has(i) ? " pool-member" : "")', '"heat-cell" + (members.has(i) ? "" : "")'),
    ("M05 missing estimate drawn at 0% in Q4 history", J,
     'typeof e.said === "number" ? [x(i), y(e.said)] : null', 'typeof e.said === "number" ? [x(i), y(e.said)] : [x(i), y(0)]'),
    ("M06 collapsed Q1 header never filled", J, "    setQ1Headline(d);\n", "\n"),
    ("M07 stored theme ignored on reload", J, "applyTheme(getPref(THEME_KEY));", "applyTheme(null);"),
    ("M08 stored collapse ignored on reload", J,
     "setCollapsed(card, remembered.has(card.dataset.card));", "setCollapsed(card, false);"),
    ("M09 card header always 'ok'", J, "const ok = all.length > 0 && bad.length === 0;", "const ok = true;"),
    ("M10 colour-bar ticks not reversed (lowest at top)", J,
     "(lg.ticks || []).slice().reverse().forEach(", "(lg.ticks || []).slice().forEach("),
    ("M11 outcome colour never applied", J, 'return k ? k[1] : "outcome-unknown";', 'return "outcome-unknown";'),
    ("M12 light banner text yellow on yellow", C,
     "--banner-bg: #ffd75e; --banner-fg: #2b2100;", "--banner-bg: #ffd75e; --banner-fg: #ffd75e;"),
    ("M13 practice pool = LOWEST support numbers", S,
     "key=lambda i: (-vals[i], i))", "key=lambda i: (vals[i], i))"),
    ("M14 ticks: middle three from unsorted values", S,
     "ticks = [srt[round(i * (len(srt) - 1) / (LEGEND_TICKS - 1))] for i in range(LEGEND_TICKS)]",
     "ticks = [lo] + [vals[round(i * (len(vals) - 1) / (LEGEND_TICKS - 1))] for i in range(1, LEGEND_TICKS - 1)] + [hi]"),
    ("M15 light SYNTHETIC label yellow on yellow", C,
     "--synthetic-bg: #ffd75e; --synthetic-fg: #2b2100;", "--synthetic-bg: #ffd75e; --synthetic-fg: #ffd75e;"),
]


def run(m):
    name, rel, old, new = m
    tmp = tempfile.mkdtemp(prefix="s148x_mut_")
    try:
        shutil.copytree(os.path.join(ROOT, "observation_console"), os.path.join(tmp, "observation_console"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        os.makedirs(os.path.join(tmp, "tests"))
        for f in ("test_observation_console_o1.py", "__init__.py"):
            shutil.copy(os.path.join(ROOT, "tests", f), os.path.join(tmp, "tests", f))
        p = os.path.join(tmp, rel)
        src = open(p, encoding="utf-8").read()
        if src.count(old) != 1:
            return name, "MUTATION NOT APPLIED (anchor count %d)" % src.count(old)
        open(p, "w", encoding="utf-8").write(src.replace(old, new))
        r = subprocess.run([sys.executable, os.path.join(tmp, "tests", "test_observation_console_o1.py")],
                           cwd=tmp, capture_output=True, text=True, timeout=300)
        tail = [ln for ln in r.stderr.splitlines() if ln.startswith(("OK", "FAILED"))]
        failed = [ln.split()[1] for ln in r.stderr.splitlines() if ln.startswith(("FAIL:", "ERROR:"))]
        verdict = "STAYS GREEN (untested)" if r.returncode == 0 else "red: " + ",".join(failed)
        return name, "%s  [%s]" % (verdict, tail[-1] if tail else "rc %d" % r.returncode)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for name, res in ex.map(run, MUT):
            print("%-48s %s" % (name, res), flush=True)
