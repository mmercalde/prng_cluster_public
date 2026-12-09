#!/usr/bin/env python3
"""s150a red-then-green proof for the fixes of attack s148x (row B110).

For each fix: copy observation_console/ and the test files into a throwaway folder, remove the fix
(exact strings in one file, each must match once), run the test that covers it -> must be RED; run the
same test on the unmodified copy -> must be GREEN. Cases run side by side (4 at a time).

Run from the worktree root: python3 docs/drafts/console_v1/s150a_red_green.py
"""
import concurrent.futures
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
F, B = "Fixes150a.", "BrowserS150a."

# (finding, test, file under observation_console/, [(exact string, replacement), ...])
MUTATIONS = [
    ("A1 server", F + "test_s150a_a1_non_finite_q1_is_figure_not_available", "serve.py",
     [('    parsed = _non_finite_to_none(parsed, "", found)\n', "")]),
    ("A1 browser", B + "test_s150a_browser_parse_failure_is_panel_unreadable", "static/app.js",
     [("  try { env = JSON.parse(text); } catch (e) { env = null; }", "  env = JSON.parse(text);")]),
    ("A3", F + "test_s150a_a3_non_finite_q4_and_other_panels", "serve.py",
     [("            ok = all(isinstance(v, int) and not isinstance(v, bool) for v in (n, hits)) and "
       "0 <= hits <= n and n > 0", "            ok = n > 0")]),
    ("A6 server", F + "test_s150a_a6_history_marks_valid_only", "serve.py",
     [('        e["said_valid"] = _probability(e.get("said")) is not None', '        e["said_valid"] = True')]),
    ("A6 browser", B + "test_s150a_browser_bad_values_stay_local", "static/app.js",
     [('e.said_valid === true && typeof e.said === "number" ? [x(i), y(e.said)]',
       'typeof e.said === "number" ? [x(i), y(e.said)]')]),
    ("A7", F + "test_s150a_a7_newest_by_utc_time", "serve.py",
     [('        t = utc_epoch(pool.get("created"))',
       '        t = utc_epoch(pool.get("created")) and pool.get("created")'),
      ("created_utc=_iso(newest_t))", "created_utc=newest_t)")]),
    ("A7 = M02 on new compare", "ProbabilityS144a.test_s144a_collapsed_q1_header_shows_newest", "serve.py",
     [("t >= newest_t", "t <= newest_t")]),
    ("A4", F + "test_s150a_a4_allow_list_checks_types", "serve.py",
     [("if k not in keys or not _kind_ok(FIELD_KIND[k], obj[k]))", "if k not in keys)"),
      ("if k in obj and _kind_ok(FIELD_KIND[k], obj[k])}", "if k in obj}")]),
    ("A5", F + "test_s150a_a5_q4_history_allow_list", "serve.py",
     [('            parsed, env["withheld_fields"] = _allow_q4_history(parsed)\n', "")]),
    ("A13 tab stop", B + "test_s150a_browser_heat_map_keyboard", "static/app.js",
     [("c.tabIndex = i === 0 ? 0 : -1;", "c.tabIndex = -1;")]),
    ("A13 arrows", B + "test_s150a_browser_heat_map_keyboard", "static/app.js",
     [("      move(i, to);\n", "")]),
    ("ties server", F + "test_s150a_ties_ordered_by_number", "serve.py",
     [("    all_tied = distinct == 1 and len(srt) > 1", "    all_tied = False")]),
    ("ties page", F + "test_s150a_ties_ordered_by_number", "static/app.js",
     [('  if (lg.ties) box.appendChild(el("div", "legend-text legend-ties", lg.ties));\n', "")]),
    ("A11", F + "test_s150a_a11_one_percentage_format", "serve.py",
     [('    s = "%.1f" % (p * 100.0)\n    return s + "%"',
       '    s = "%.1f" % (p * 100.0)\n    return (s[:-2] if p >= 0.1 and s.endswith(".0") else s) + "%"')]),
]


def run(test, fname=None, pairs=()):
    tmp = tempfile.mkdtemp(prefix="s150a_rg_")
    try:
        shutil.copytree(os.path.join(ROOT, "observation_console"), os.path.join(tmp, "observation_console"),
                        symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
        os.makedirs(os.path.join(tmp, "tests"))
        for f in ("test_observation_console_o1.py", "__init__.py"):
            shutil.copy(os.path.join(ROOT, "tests", f), os.path.join(tmp, "tests"))
        if pairs:
            p = os.path.join(tmp, "observation_console", fname)
            src = open(p, encoding="utf-8").read()
            for old, new in pairs:
                if src.count(old) != 1:
                    return "MUTATION-NOT-FOUND"
                src = src.replace(old, new)
            open(p, "w", encoding="utf-8").write(src)
        r = subprocess.run([sys.executable, "tests/test_observation_console_o1.py", test],
                           cwd=tmp, capture_output=True, text=True, timeout=180)
        last = [ln for ln in r.stderr.splitlines() if ln.strip()][-1]
        return ("GREEN " if r.returncode == 0 else "RED ") + last
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def case(m):
    what, test, fname, pairs = m
    return m, run(test, fname, pairs), run(test)


def main():
    bad = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for (what, test, _, _), red, green in ex.map(case, MUTATIONS):
            ok = red.startswith("RED") and green.startswith("GREEN")
            bad += not ok
            print("%-24s %-66s removed: %-24s present: %-8s %s"
                  % (what, test, red, green, "PASS" if ok else "PROOF FAILED"), flush=True)
    print("red-then-green: %d of %d proven" % (len(MUTATIONS) - bad, len(MUTATIONS)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
