"""[s253a] Add up the shards of fault_harness_s253a.py and print the five rows of the table in DESIGN_Q4_s237a.md section 1.
usage: merge_faults_s253a.py <out.json> <shard.json> [<shard.json> ...]"""
import collections
import json
import sys

shards = [json.load(open(p)) for p in sys.argv[2:]]
sha, = {s["code_sha256"] for s in shards}
names = [n for s in shards for n in s["scenarios"]]
assert len(names) == len(set(names)) == 44, len(names)
rows = [r for s in shards for r in s["rows"]]
per = collections.Counter()
for r in rows:
    per[r["problem"], "stat err" if r["mode"] == "stat err" else "other"] += r["n"]
cases = sum(s["cases"] for s in shards)


def n(*starts):
    return sum(v for (p, _), v in per.items() if p.startswith(starts))


table = {
    "Failed child's matching pair": n("Q4-STRANDED: matching pair of a failed"),
    "Successful, not chosen child's matching pair": n("Q4-STRANDED: matching pair of a successful"),
    "Canonical sidecar cut off": n("Q4-TRUNCATED"),
    "Valid sidecar, wrong or missing model": n("PAIR:"),
    "Run ends normally without the sidecar (Q6)": n("Q6-LOST"),
}
json.dump({"code_sha256": sha, "cases": cases, "table": table, "scenarios": {k: v for s in shards for k, v in s["scenarios"].items()},
           "rows": rows}, open(sys.argv[1], "w"), indent=1)
print(f"code sha256 {sha}; {cases} cases, {len(names)} scenarios")
for k, v in table.items():
    print(f"{v:6d}  {k}")
print("every class the judge names:")
for k, v in sorted(per.items()):
    print(f"{v:6d}  {k[0]}  [{k[1]}]")
for r in rows:
    if r["problem"].startswith("SILENT: run ended normally with other canonical"):
        print("   ", r["n"], r["mode"], r["op"], r["line"], r["helper"], r["code"], r["example"]["scenario"])
