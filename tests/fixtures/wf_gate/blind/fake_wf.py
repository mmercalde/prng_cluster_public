#!/usr/bin/env python3
"""Blind-test double for the walk-forward driver (task s38, unit T). NOT production code.

The gate under test is configured (through the test adapter: config wf.driver, U2 D5/D10) to run
this file in place of scripts/diagnostics/e2e_walk_forward.py. It:
  * reads the scenario from the JSON file named by env WF_GATE_BLIND_PLAN;
  * records its argv, and whether a declaration file and a TRY_DECLARED journal line existed
    when it started (G09), to <log_dir>/wf_calls.jsonl;
  * prints a nonce on stdout and stderr (G19c (d): wf output must stay in the sealed scope);
  * writes <--out-dir>/ARMS_RESULT.json with the fields of build brief section 2.2, and one
    synthetic pool file per (arm, origin).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wfgb_common import argv_value, canon, pool_for, sha  # noqa: E402


def main(argv):
    plan_path = os.environ.get("WF_GATE_BLIND_PLAN")
    if not plan_path:
        print("FAKE_WF: WF_GATE_BLIND_PLAN not set (the gate scrubbed the environment?)", file=sys.stderr)
        return 9
    plan = json.loads(Path(plan_path).read_text())
    log_dir = Path(plan["log_dir"])
    st = Path(plan["state_root"])
    decls = sorted(st.glob("tries/*/*/declaration.json"), key=lambda p: p.stat().st_mtime)
    journal = st / "journal.jsonl"
    jtxt = journal.read_text() if journal.exists() else ""
    rec = {
        "argv": argv,
        "cwd": os.getcwd(),
        "declaration_files": [str(p) for p in decls],
        "try_declared_in_journal": '"TRY_DECLARED"' in jtxt,
    }
    with open(log_dir / "wf_calls.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"FAKE_WF_DEV_HEADLINE {plan['nonce']}", flush=True)
    print(f"FAKE_WF_STDERR {plan['nonce']}", file=sys.stderr, flush=True)
    if plan.get("wf_exit"):
        return int(plan["wf_exit"])
    out = argv_value(argv, "--out-dir")
    if out is None:
        print("FAKE_WF: no --out-dir in argv", file=sys.stderr)
        return 8
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev_headline.txt").write_text(f"development headline {plan['nonce']}\n")
    run_record = canon({"fake": "run_record", "nonce": plan["nonce"]})
    (out / "run_record.json").write_bytes(run_record)
    # the declaration the gate names on argv (config wf.declaration_flag, U2 D5), else the newest
    named = argv_value(argv, plan["declaration_flag"]) if plan.get("declaration_flag") else None
    decl_file = Path(named) if named else (decls[-1] if decls else None)
    decl_sha = sha(decl_file.read_bytes()) if decl_file is not None and decl_file.is_file() else None
    origins = []
    ra = argv_value(argv, "--retrain-arms")
    prev = "warmup"                     # [s296a F3] as the real driver writes model_origin per arm
    for o in plan["origins"]:
        arms = []
        for arm in plan["arms"]:
            k = int(arm.get("pool_size", 100))
            lines = [canon({"combined_index": t, "data_cutoff_index": o["b_i"],
                            "pool": pool_for(arm["arm_id"], t, k)}).decode()
                     for t in range(o["b_i"], o["b_next"])]
            pb = ("\n".join(lines) + "\n").encode("ascii")
            pp = out / f"pools_{arm['arm_id']}_origin{o['origin']}.jsonl"
            pp.write_bytes(pb)
            dev = arm.get("device", plan.get("device", "cpu"))
            arms.append({
                "arm_id": arm["arm_id"],
                "role": arm["role"],
                "config_id": f"cfg_{arm['arm_id']}_o{o['origin']}",
                "pool_size": k,
                "pools_path": str(pp.resolve()),
                "pools_sha256": sha(pb),
                "step2": {"apply": arm.get("step2_apply", "off"), "config_blob_sha256": None,
                          "consumed_sha256": {"step3": None, "step5": None, "vote": None},
                          "ok": True},          # [s104a owner F2] as the real driver writes
                "device_readback": {"step3": dev, "step5": dev, "vote": dev, "ok": True},
                "history_sha256": {"train": sha(b"train"), "labels": sha(b"labels")},
                "model_origin": (prev if ra == "fresh_vs_stale" and arm["arm_id"] == "incumbent"
                                 else o["origin"]),
            })
        prev = o["origin"]
        origins.append({"origin": o["origin"], "b_i": o["b_i"], "b_next": o["b_next"], "arms": arms})
    result = {
        "schema": "tfm.wf.arms_result.v1",
        "run_record_sha256": sha(run_record),
        "dataset_sha256": plan["dataset_sha256"],
        "gate_declaration_sha256": decl_sha,
        "device_declared": plan.get("device", "cpu"),
        "origins": origins,
    }
    # [s284a U1b] as the real driver writes: the older-model arm's mode, from the gate's argv
    if ra:
        result["retrain_arms"] = {"requested": ra, "effective": ra, "lag_origins": 1 if ra != "off" else None}
        # [s301a B1] as the real driver writes: the warm-up block it cut. The double has no keys, so it
        # reports the block the gate declared (plan "warmup_shift" moves it, for the refusal tests)
        wd = None
        if ra == "fresh_vs_stale" and decl_file is not None and decl_file.is_file():
            wd = (json.loads(decl_file.read_bytes()).get("retrain") or {}).get("warmup_block")
        if wd:
            sh = int(plan.get("warmup_shift", 0))
            result["retrain_arms"]["warmup"] = {"start_index": wd["start_index"] + sh, "end_index": wd["end_index"],
                                                "rows": wd["rows"] - sh}
    for drop in plan.get("arms_result_drop", []):
        result.pop(drop, None)
    (out / "ARMS_RESULT.json").write_bytes(canon(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
