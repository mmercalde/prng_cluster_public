#!/usr/bin/env python3
"""Blind-test double for scripts/diagnostics/e2e_grader.py (task s38, unit T). NOT production code.

The gate under test is configured (through the test adapter: config grader.path, U2 D10) to run
this file in place of the grader. It writes into the `--out-dir` it is given, which must lie under
".../grade/<arm>/origin_<j>/" (build brief section 2.5; U2 D1: the grader refuses an existing
out-dir, so the gate names a new `out/` folder inside origin_<j>/). It then:
  * records argv, whether `--mode counted` and `--per-draw-detail off` were passed, whether any
    JSON file named in argv holds "mode": "development" (R22), and whether gate_exposures.jsonl
    already held an OPEN line when it started (G12), to <log_dir>/grader_calls.jsonl;
  * prints a nonce on stdout and stderr (G19c (c): grader output must stay in the sealed try);
  * writes per_draw.jsonl (rows pre-computed by the test) and summary.json, the names and the
    binding the real grader writes (scripts/diagnostics/e2e_grader.py: out_dir/"per_draw.jsonl",
    out_dir/"summary.json" with outputs["per_draw.jsonl"].sha256, mode COUNTED, controls_ok),
    whose `above_chance`/`headline` may be a planted lie (G10 (d)).
"""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wfgb_common import argv_value, canon  # noqa: E402

_GRADE_RE = re.compile(r"/grade/([^/]+)/origin_(\d+)")


def _out_dir(argv):
    od = argv_value(argv, "--out-dir")
    if od is not None:
        m = _GRADE_RE.search(od)
        if m:
            return Path(od), m.group(1), int(m.group(2))
        return None, None, None
    for a in argv:
        v = a.split("=", 1)[1] if a.startswith("--") and "=" in a else a
        m = _GRADE_RE.search(v)
        if m:
            p = Path(v)
            while p.name and not p.name.startswith("origin_"):
                p = p.parent
            return p, m.group(1), int(m.group(2))
    cwd = Path.cwd()
    m = _GRADE_RE.search(str(cwd))
    if m:
        return cwd, m.group(1), int(m.group(2))
    return None, None, None


def _dev_mode_in_args(argv):
    for a in argv:
        v = a.split("=", 1)[1] if a.startswith("--") and "=" in a else a
        p = Path(v)
        try:
            if p.is_file() and p.suffix == ".json" and p.stat().st_size < 5_000_000:
                if '"development"' in p.read_text():
                    return True
        except OSError:
            pass
    return False


def main(argv):
    plan_path = os.environ.get("WF_GATE_BLIND_PLAN")
    if not plan_path:
        print("FAKE_GRADER: WF_GATE_BLIND_PLAN not set", file=sys.stderr)
        return 9
    plan = json.loads(Path(plan_path).read_text())
    log_dir = Path(plan["log_dir"])
    out, arm, origin = _out_dir(argv)
    st = Path(plan["state_root"])
    exp = st / "gate_exposures.jsonl"
    exp_open = False
    if exp.exists():
        for line in exp.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("state") == "OPEN":
                exp_open = True
    rec = {
        "argv": argv,
        "out_dir": str(out) if out else None,
        "arm": arm,
        "origin": origin,
        "mode_counted": argv_value(argv, "--mode") == "counted",
        "per_draw_detail_off": argv_value(argv, "--per-draw-detail") == "off",
        "dev_mode_in_json_args": _dev_mode_in_args(argv),
        "exposure_open_at_start": exp_open,
    }
    with open(log_dir / "grader_calls.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"FAKE_GRADER_HEADLINE above_chance {plan['nonce']}", flush=True)
    print(f"FAKE_GRADER_STDERR {plan['nonce']}", file=sys.stderr, flush=True)
    if out is None:
        print("FAKE_GRADER: no output folder found in argv", file=sys.stderr)
        return 8
    out.mkdir(parents=True, exist_ok=True)
    rows = plan["rows"].get(arm, {}).get(str(origin))
    if rows is None:  # G10 (b): this origin's grade is missing
        return int(plan.get("missing_exit", 0))
    pd = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("ascii")
    (out / "per_draw.jsonl").write_bytes(pd)
    lie = plan.get("summary_lie", False)
    summary = {
        "schema": "tfm.e2e.grade_summary.v1",
        "mode": "COUNTED",
        "controls_ok": True,
        "above_chance": [arm] if lie else [],
        "headline": f"{'ABOVE CHANCE' if lie else 'at chance'} {plan['nonce']}",
        "n_rows": len(rows),
        "outputs": {"per_draw.jsonl": {"sha256": hashlib.sha256(pd).hexdigest()}},
    }
    (out / "summary.json").write_bytes(canon(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
