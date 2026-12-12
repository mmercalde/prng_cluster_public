"""[s231a attack 3] Compare OFF: real Step 5 command line with real CPU fits, main against the package.

usage: python attack3_compare_off_s231a.py <new out dir> <main code file> <package code file>
Each family runs twice on main (to find the fields that change from run to run) and once on the package. Every file a run
writes is compared; only fields that already differ between the two main runs are left out, and they are printed.
Synthetic fixture rows, no hit-rate measurement.
"""
import json
import re
import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_ch14_diag_land_defaults as L  # noqa: E402

OUT, MAIN, PKG = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True)
s5, lot = L.make_fixture(OUT)
SRC = {f: (REPO / f).read_bytes() for f in L.CODE_FILES}
MPO = "meta_prediction_optimizer_anti_overfit.py"


def flat(x, pre=""):
    if isinstance(x, dict):
        return {k2: v2 for k, v in x.items() for k2, v2 in flat(v, f"{pre}/{k}").items()} or {pre: "{}"}
    if isinstance(x, list):
        return {k2: v2 for i, v in enumerate(x) for k2, v2 in flat(v, f"{pre}[{i}]").items()} or {pre: "[]"}
    return {pre: x}


def files(d):
    out = {}
    for p in sorted(d.rglob("*")):
        rel = str(p.relative_to(d))
        if p.is_symlink() or not p.is_file() or rel in L.NOT_OUTPUTS or "__pycache__" in rel:
            continue
        if any((q.is_symlink() for q in p.parents if d in q.parents)):
            continue
        rel = re.sub(r"\d{8}_\d{6}", "<T>", rel)
        b = p.read_bytes().replace(str(d).encode(), b"D")
        if p.suffix == ".db":
            c = sqlite3.connect(p)
            out[rel] = {"trials": str(c.execute("select number, state from trials order by number").fetchall()),
                        "params": str(c.execute("select trial_id, param_name, param_value from trial_params order by 1,2").fetchall()),
                        "values": str(c.execute("select trial_id, value from trial_values order by 1").fetchall())}
            c.close()
            continue
        try:
            out[rel] = flat(json.loads(b))
        except ValueError:
            out[rel] = {"<bytes>": b}
    return out


bad = 0
for fam in ("lightgbm", "xgboost", "neural_net", "catboost"):
    r = {}
    for tag, code in (("main1", MAIN), ("main2", MAIN), ("package", PKG)):
        run = L.run_step5({**SRC, MPO: code.read_bytes()}, OUT / f"{fam}_{tag}", s5, lot, fam, [])
        r[tag] = (run["rc"], files(run["dir"]))
    a, b, n = (r[t][1] for t in ("main1", "main2", "package"))
    vary = {(f, k) for f in set(a) | set(b) for k in set(a.get(f, {})) | set(b.get(f, {}))
            if a.get(f, {}).get(k, "absent") != b.get(f, {}).get(k, "absent")}
    diff = {(f, k) for f in set(a) | set(n) for k in set(a.get(f, {})) | set(n.get(f, {}))
            if a.get(f, {}).get(k, "absent") != n.get(f, {}).get(k, "absent")} - vary
    bad += bool(diff) or r["main1"][0] != r["package"][0]
    print(f"{fam}: rc main {r['main1'][0]}/{r['main2'][0]} package {r['package'][0]}; files {len(a)}/{len(n)}; "
          f"fields compared {sum(map(len, n.values())) - len(vary)}; DIFFERENT {len(diff)} {sorted(diff)[:6]}; "
          f"run-dependent {len(vary)}: {sorted({k.split('/')[-1] for _, k in vary})[:14]}", flush=True)
print("families that differ:", bad)
