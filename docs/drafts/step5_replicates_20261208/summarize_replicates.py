#!/usr/bin/env python3
"""summarize_replicates.py - task s147a, 2026-12-08. Step 5 split-seed replicates (to-do B10), one table.

Read-only. Prints values only; no verdicts.
  Rows: one per replicate found under --base (<LANE>_<n>/repo/models/reinforcement/compare_models/S88_*),
        plus each --ref row (today's seed-42 rerun, run06r2c's original Step 5).
  Columns: lane, row, split seed (sidecar step5_split.seed; "-" = no seeded split recorded), n_test, rc (lane STATUS),
        the four families' test score (best_model.meta.json training_metrics.r2, the value the compare summary
        reports as score_best_effort), best family (largest of the four test scores).
  Then per lane and family: n, min, median, max of the test score. --ref rows count in their lane's statistics.
n_test: sidecar step5_split.n_test; when absent (code before R-22) the distinct values of the log's
"Test (HOLDOUT): N survivors" lines (one line per family child).

usage: summarize_replicates.py --base DIR [--ref LANE:NAME:ARCHIVE_DIR:LOG ...]
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys

FAMILIES = ["neural_net", "lightgbm", "xgboost", "catboost"]
NA = "-"
TEST_RE = re.compile(r"Test \(HOLDOUT\): (\d+) survivors")


def get(d, *path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def read_row(lane, name, archive, log, rc=NA):
    row = {"lane": lane, "row": name, "rc": rc, "archive": archive, "seed": NA, "n_test": NA, "scores": {}}
    seeds, ntests = set(), set()
    for fam in FAMILIES:
        p = os.path.join(archive, fam, "best_model.meta.json") if archive else ""
        if not (p and os.path.isfile(p)):
            continue
        with open(p) as f:
            m = json.load(f)
        r2 = get(m, "training_metrics", "r2")
        if isinstance(r2, (int, float)):
            row["scores"][fam] = float(r2)
        if get(m, "step5_split", "seed") is not None:
            seeds.add(str(get(m, "step5_split", "seed")))
        if get(m, "step5_split", "n_test") is not None:
            ntests.add(str(get(m, "step5_split", "n_test")))
    if not ntests and log and os.path.isfile(log):
        with open(log, errors="replace") as f:
            ntests = {mt.group(1) for line in f for mt in [TEST_RE.search(line)] if mt}
    row["seed"] = ",".join(sorted(seeds)) or NA
    row["n_test"] = ",".join(sorted(ntests)) or NA
    return row


def read_status(base):
    rcs = {}
    for st in glob.glob(os.path.join(base, "logs", "STATUS_*")):
        with open(st) as f:
            for line in f:
                mt = re.match(r"(\S+) start=\S+ end=\S+ rc=(\S+)", line)
                if mt:
                    rcs[mt.group(1)] = mt.group(2)
    return rcs


def fmt(v):
    return f"{v:+.6f}" if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ref", action="append", default=[], help="LANE:NAME:ARCHIVE_DIR:LOG")
    a = ap.parse_args()

    rows = []
    for spec in a.ref:
        lane, name, archive, log = spec.split(":", 3)
        rows.append(read_row(lane, name + " (ref)", archive, log))
    rcs = read_status(a.base)
    for rdir in sorted(glob.glob(os.path.join(a.base, "*_*")), key=lambda p: os.path.basename(p)):
        mt = re.fullmatch(r"(POST|PRE)_(\d+)", os.path.basename(rdir))
        if not mt or not os.path.isdir(rdir):
            continue
        arch = sorted(glob.glob(os.path.join(rdir, "repo", "models", "reinforcement", "compare_models", "S88_*")))
        rows.append(read_row(mt.group(1), os.path.basename(rdir), arch[-1] if arch else "",
                             os.path.join(rdir, "logs", "step5.log"), rcs.get(os.path.basename(rdir), NA)))

    print(f"BASE = {a.base}")
    for r in rows:
        print(f"  {r['row']:<22} archive = {r['archive'] or '(none)'}")
    hdr = f"{'lane':<5} {'row':<22} {'seed':<5} {'n_test':<7} {'rc':<3} " + \
          " ".join(f"{f:>10}" for f in FAMILIES) + f"  {'best':<10}"
    print("\ntest score = training_metrics.r2 on the replicate's test rows")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        sc = r["scores"]
        best = max(sc, key=sc.get) if sc else NA
        print(f"{r['lane']:<5} {r['row']:<22} {r['seed']:<5} {r['n_test']:<7} {r['rc']:<3} " +
              " ".join(f"{fmt(sc.get(f, NA)):>10}" for f in FAMILIES) + f"  {best:<10}")

    print("\nper lane and family (ref rows included in their lane)")
    print(f"{'lane':<5} {'family':<11} {'n':>2} {'min':>10} {'median':>10} {'max':>10}")
    for lane in sorted({r["lane"] for r in rows}):
        for fam in FAMILIES:
            v = [r["scores"][fam] for r in rows if r["lane"] == lane and fam in r["scores"]]
            if not v:
                print(f"{lane:<5} {fam:<11} {0:>2} {NA:>10} {NA:>10} {NA:>10}")
                continue
            print(f"{lane:<5} {fam:<11} {len(v):>2} {min(v):>+10.6f} {statistics.median(v):>+10.6f} {max(v):>+10.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
