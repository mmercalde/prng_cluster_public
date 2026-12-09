#!/usr/bin/env python3
"""s145a red-then-green proof for the Q1 legend / palette / outcome-key tests (row B110).

For each mutation: copy observation_console/ and the test files into a throwaway folder, remove one
part of the feature (one exact string in one file, must match once), run the test it belongs to ->
must be RED; run the same test on the unmodified copy -> must be GREEN.

Run from the worktree root: python3 docs/drafts/console_v1/s145a_red_green.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CLS = "LegendS145a."

# (feature removed, test, file under observation_console/, exact string, replacement)
MUTATIONS = [
    ("legend served", "test_s145a_legend_ticks_match_fixture", "serve.py",
     "            parsed = _summarise_q1_landscape(parsed)\n", ""),
    ("ticks min..max", "test_s145a_legend_ticks_match_fixture", "serve.py",
     "    ticks = [srt[round(i * (len(srt) - 1) / (LEGEND_TICKS - 1))] for i in range(LEGEND_TICKS)]",
     "    ticks = [round(i / (LEGEND_TICKS - 1), 4) for i in range(LEGEND_TICKS)]"),
    ("bad values check", "test_s145a_legend_ticks_match_fixture", "serve.py",
     "any(isinstance(v, bool) or not isinstance(v, (int, float)) or v != v for v in vals)", "False"),
    ("bar on page", "test_s145a_legend_ticks_match_fixture", "static/app.js",
     "  wrap.appendChild(heatLegend(lg));\n", ""),
    ("unit text", "test_s145a_unit_and_cell_text", "serve.py",
     '        "unit": LANDSCAPE_UNIT_TEXT,', '        "unit": "support",'),
    ("cell text", "test_s145a_unit_and_cell_text", "serve.py",
     '        "cell": LANDSCAPE_CELL_TEXT,', '        "cell": "",'),
    ("row labels", "test_s145a_unit_and_cell_text", "static/app.js",
     '    if (i % cols === 0) g.appendChild(el("div", "heat-row", String(i).padStart(3, "0")));\n', ""),
    ("tap readout", "test_s145a_unit_and_cell_text", "static/app.js",
     '    c.addEventListener("click", () => show(i, v));\n', ""),
    ("bright stop", "test_s145a_palette_bright_ordered_both_themes", "static/style.css",
     '--heat-9: #fde725;\n}\n[data-theme="light"]', '--heat-9: #808080;\n}\n[data-theme="light"]'),
    ("rank colour", "test_s145a_palette_bright_ordered_both_themes", "static/app.js",
     "    c.style.background = heatColour(rankOf(v), rgb);", "    c.style.background = heatColour(v, rgb);"),
    ("members served", "test_s145a_pool_members_outlined", "serve.py",
     '        L["practice_pool_members"] = sorted(order[:k])', '        L["practice_pool_members"] = []'),
    ("outline css", "test_s145a_pool_members_outlined", "static/style.css",
     "outline: 2px solid var(--pool-mark);", "outline: none;"),
    ("marker in legend", "test_s145a_pool_members_outlined", "static/app.js",
     '  pm.appendChild(el("span", "pool-member-sample"));\n', ""),
    ("outcome key", "test_s145a_outcome_key", "static/app.js",
     "    node.appendChild(outcomeLegend());\n", ""),
    ("sealed colour", "test_s145a_outcome_key", "static/app.js",
     '["sealed, awaiting draw", "outcome-sealed", ', '["sealed", "outcome-sealed", '),
    ("outcome css var", "test_s145a_outcome_key", "static/style.css",
     " --outcome-pending: #666b75;", ""),
]


def run(test, fname=None, old=None, new=None):
    tmp = tempfile.mkdtemp(prefix="s145a_rg_")
    try:
        shutil.copytree(os.path.join(ROOT, "observation_console"), os.path.join(tmp, "observation_console"),
                        symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
        os.makedirs(os.path.join(tmp, "tests"))
        for f in ("test_observation_console_o1.py", "__init__.py"):
            shutil.copy(os.path.join(ROOT, "tests", f), os.path.join(tmp, "tests"))
        if old is not None:
            p = os.path.join(tmp, "observation_console", fname)
            src = open(p, encoding="utf-8").read()
            if src.count(old) != 1:
                return "MUTATION-NOT-FOUND"
            open(p, "w", encoding="utf-8").write(src.replace(old, new))
        r = subprocess.run([sys.executable, "tests/test_observation_console_o1.py", CLS + test],
                           cwd=tmp, capture_output=True, text=True, timeout=120)
        last = [ln for ln in r.stderr.splitlines() if ln.strip()][-1]
        return ("GREEN " if r.returncode == 0 else "RED ") + last
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    bad = 0
    for what, test, fname, old, new in MUTATIONS:
        red, green = run(test, fname, old, new), run(test)
        ok = red.startswith("RED") and green.startswith("GREEN")
        bad += not ok
        print("%-17s %-55s removed: %-24s present: %-10s %s"
              % (what, test, red, green, "PASS" if ok else "PROOF FAILED"), flush=True)
    tests = {m[1] for m in MUTATIONS}
    print("red-then-green: %d of %d proven, covering %d tests" % (len(MUTATIONS) - bad, len(MUTATIONS), len(tests)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
