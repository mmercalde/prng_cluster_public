"""[s284a] scripts/diagnostics/wf_arm_pools.py: distinct-count and calibration-pools
(PLAN_s193c §6 items 4 and 5). Synthetic arms results only; sandboxes under <repo>/data/.

Run: python -m pytest tests/test_wf_arm_pools_s284a.py
"""
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "scripts" / "diagnostics" / "wf_arm_pools.py"
spec = importlib.util.spec_from_file_location("wf_arm_pools", TOOL)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
GATE_CFG = REPO / "configs" / "walk_forward_gate.json"
REAL = json.loads(GATE_CFG.read_bytes())["reservation"]["dataset_sha256"]


@pytest.fixture
def box(request):
    d = REPO / "data" / f"wf_arm_pools_s284a_{request.node.name}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def synthetic_dataset(d: Path) -> dict:
    """[s296a F6] calibration-pools binds the arms result's dataset file to the reservation: a
    small synthetic dataset (1990 dates, outside every slice) the arms result names by path."""
    rows = [{"date": f"1990-01-{i + 1:02d}", "session": "midday", "draw": [i % 10, 1, 2]} for i in range(20)]
    f = d / "synthetic_dataset.json"
    f.write_text(json.dumps(rows))
    return {"path": str(f), "sha256": P.sha256_file(f)}


def make_result(d: Path, k=5, dataset_sha=None, short=None):
    """Two origins (7, 8), two arms, three targets each; pool of target t holds k distinct numbers
    (fewer for the partition named by `short`, from its second target on)."""
    ds = synthetic_dataset(d) if dataset_sha is None else {"sha256": dataset_sha}
    parts = []
    for o in (7, 8):
        for arm in ("incumbent", "challenger"):
            pf = d / f"pools_{arm}_{o}.jsonl"
            lines = []
            for j, t in enumerate((100 * o + 2, 100 * o, 100 * o + 1)):
                base = (o * 37 + (0 if arm == "incumbent" else 500) + t) % 990
                pool = [base + x for x in range(k)] + [base]           # a repeat: raw size k + 1
                if short == (arm, o) and t != 100 * o:
                    pool = [base] * (k + 1)
                lines.append(json.dumps({"target": {"combined_index": t}, "pool": pool}))
            pf.write_text("\n".join(lines) + "\n")
            parts.append({"arm": arm, "origin": o,
                          "pools": {"path": str(pf), "sha256": P.sha256_file(pf)}})
    R = {"schema": "tfm.wf_arms_result.v1", "primary_k": k, "origins": [7, 8],
         "dataset": ds, "partitions": parts}
    R["result_sha256"] = P._canon_sha(R)
    rp = d / "arms_result.json"
    rp.write_text(json.dumps(R))
    return rp


def run(argv):
    return P.main(argv)


def test_distinct_count(box, capsys):
    rp = make_result(box, short=("challenger", 8))
    assert run(["distinct-count", "--arms-result", str(rp)]) == 0
    out = json.loads(capsys.readouterr().out)
    got = {(r["arm"], r["origin"]): r["at_least_k_distinct"] for r in out["partitions"]}
    assert got == {("incumbent", 7): 3, ("challenger", 7): 3, ("incumbent", 8): 3, ("challenger", 8): 1}
    assert out["total"] == {"pools": 12, "at_least_k_distinct": 10} and out["k"] == 5


def test_calibration_pools_written_with_record(box):
    rp = make_result(box)
    out = box / "cal" / "real_arm_pools.jsonl"
    assert run(["calibration-pools", "--arms-result", str(rp), "--per-block-pool", "first_target",
                "--gate-config", str(GATE_CFG), "--out", str(out)]) == 0
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert [(x["arm"], x["block"]) for x in lines] == [("challenger", 0), ("incumbent", 0),
                                                       ("challenger", 1), ("incumbent", 1)]
    assert all(len(x["pool"]) == 5 == len(set(x["pool"])) for x in lines)
    rec = json.loads(Path(str(out) + ".record.json").read_text())
    assert rec["output"]["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert rec["per_block_pool"] == "first_target" and rec["arms_result"]["sha256"] == P.sha256_file(rp)
    assert {x["chosen_target_combined_index"] for x in rec["inputs"]} == {700, 800}
    # the gate's own reader takes the file as written
    sys.path.insert(0, str(REPO))
    import agents.walk_forward_gate as G
    # [s301a B5] the gate reads it with its record, against this config's reservation
    got = G._real_pools({"calibration_real_arm_pools": str(out), "reservation": {"dataset_sha256": REAL}})
    assert set(got) == {("challenger", 0), ("incumbent", 0), ("challenger", 1), ("incumbent", 1)}


@pytest.mark.parametrize("case", ["real_dataset", "short_pool", "edited_result", "changed_pools",
                                  "exists", "no_rule"])
def test_calibration_pools_refusals(box, case, capsys):
    rp = make_result(box, dataset_sha=REAL if case == "real_dataset" else None,
                     short=("incumbent", 7) if case == "short_pool" else None)
    if case == "short_pool":          # the first target keeps k distinct; make it the short one
        pf = box / "pools_incumbent_7.jsonl"
        rows = [json.loads(x) for x in pf.read_text().splitlines()]
        for r in rows:
            r["pool"] = [r["pool"][0]] * 6
        pf.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        R = json.loads(rp.read_bytes())
        next(p for p in R["partitions"] if p["arm"] == "incumbent" and p["origin"] == 7)["pools"]["sha256"] = \
            P.sha256_file(pf)
        R.pop("result_sha256")
        R["result_sha256"] = P._canon_sha(R)
        rp.write_text(json.dumps(R))
    if case == "edited_result":
        R = json.loads(rp.read_bytes())
        R["primary_k"] = 4
        rp.write_text(json.dumps(R))
    if case == "changed_pools":
        with open(box / "pools_challenger_8.jsonl", "a") as f:
            f.write("\n")
    out = box / "out.jsonl"
    if case == "exists":
        out.write_text("")
    argv = ["calibration-pools", "--arms-result", str(rp), "--gate-config", str(GATE_CFG), "--out", str(out)]
    if case != "no_rule":
        argv += ["--per-block-pool", "first_target"]
        assert run(argv) == 2
        err = capsys.readouterr().err
        want = {"real_dataset": "reserved dataset", "short_pool": "distinct numbers",
                "edited_result": "result_sha256", "changed_pools": "missing or changed",
                "exists": "exists"}[case]
        assert want in err, err
        if case != "exists":
            assert not out.exists()
    else:
        with pytest.raises(SystemExit):
            run(argv)                     # argparse: --per-block-pool is required, no default
