#!/usr/bin/env python3
"""s144a red-then-green proof for the pool-hit probability tests (row B110).

For each mutation: copy observation_console/ and the test files into a throwaway folder, remove one
part of the feature (one exact string in one file, must match once), run the test it belongs to ->
must be RED; run the same test on the unmodified copy -> must be GREEN.

Run from the worktree root: python3 docs/drafts/console_v1/s144a_red_green.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CLS = "ProbabilityS144a."

# (feature removed, test, file under observation_console/, exact string, replacement)
MUTATIONS = [
    ("pct served", "test_s144a_percentage_luck_difference_per_size", "serve.py",
     '        pool.update(probability_view(pool.get("pool_hit_probability"), k, cal))', "        pass"),
    ("luck k/1000", "test_s144a_percentage_luck_difference_per_size", "serve.py",
     "    return k / 1000.0", "    return k / 100.0"),
    ("missing -> 0%", "test_s144a_missing_estimate_not_available", "serve.py",
     '    if p is None:\n        return NOT_AVAILABLE\n    s = "%.1f"', '    if p is None:\n        p = 0.0\n    s = "%.1f"'),
    ("range check", "test_s144a_missing_estimate_not_available", "serve.py",
     "or v != v or not 0.0 <= v <= 1.0:", "or v != v:"),
    ("page 0% fallback", "test_s144a_missing_estimate_not_available", "static/app.js",
     'view.pool_hit_probability_pct || "not available"', 'view.pool_hit_probability_pct || "0%"'),
    ("calib n check", "test_s144a_calibration_label_always_present", "serve.py",
     '    if state == "calibrated" and isinstance(n, int) and not isinstance(n, bool) and n > 0:',
     '    if state == "calibrated" and n is not None:'),
    ("label on page", "test_s144a_calibration_label_always_present", "static/app.js",
     '  f.appendChild(el("span", "prob-calib" + (cal.startsWith("calibrated on ") ? " prob-calibrated" : ""), cal));\n', ""),
    ("step allow-list", "test_s144a_allow_list_keeps_probability_drops_contents", "serve.py",
     '[pick(s, Q1_STEP, "pools[].probability_steps[]")', '[dict(s) or pick(s, Q1_STEP, "pools[].probability_steps[]")'),
    ("pool allow-list", "test_s144a_allow_list_keeps_probability_drops_contents", "serve.py",
     '           "pool_hit_probability", "calibration_state", "calibration_n")', "           )"),
    ("step trail", "test_s144a_step_trail", "serve.py",
     '            s.update(probability_view(s.get("pool_hit_probability"), k, cal))', "            pass"),
    ("q4 history", "test_s144a_q4_history_line", "serve.py",
     '        _summarise_q4_probability(data["probability_history"])', "        pass"),
    ("newest pool", "test_s144a_collapsed_q1_header_shows_newest", "serve.py",
     '(newest_t is None or t >= newest_t)', "(newest_t is None)"),  # s151a: repointed to s150a A7 code
    ("header slot", "test_s144a_collapsed_q1_header_shows_newest", "static/index.html",
     '      <span class="prob-headline" id="q1-headline">newest pool: not available</span>\n', ""),
]


def run(test, fname=None, old=None, new=None):
    tmp = tempfile.mkdtemp(prefix="s144a_rg_")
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
