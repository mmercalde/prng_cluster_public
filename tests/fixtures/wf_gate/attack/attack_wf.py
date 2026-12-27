#!/usr/bin/env python3
"""ATTACK COPY (s97x, area 2) of U2's fake_wf.py with three extra controls:
--lift-role R (which arm_id gets the lift), --swap-roles (role labels swapped in ARMS_RESULT,
arm_ids and pools unchanged), --step2-honest (each arm reports step2.apply from the gate's arms file
for the arm_id, or for the reported role when --swap-roles).
FAKE walk-forward driver for U2's tests only (stands in for U1's e2e_walk_forward.py
--arms-file route; brief §2.2 result shape). Synthetic draws only; it writes per-origin pools
for two arms and ARMS_RESULT.json. Fixture controls are its own flags (given through the test
config's wf.base_args). It also records evidence the gate cannot fake: whether TRY_DECLARED and
the OPEN exposure line were on disk, fsynced, before it started (G09, G12 a)."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--dataset-sha256")
    ap.add_argument("--arms-file")
    ap.add_argument("--out-dir")
    ap.add_argument("--gate-declaration")
    ap.add_argument("--block-length", type=int, default=600)
    ap.add_argument("--mode", default="null")   # null | lift | chance_only | paired_only
    ap.add_argument("--lift", type=float, default=0.35)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--k-incumbent", type=int, default=None)
    ap.add_argument("--drop-origin", type=int, default=None)
    ap.add_argument("--drop-field", default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fail", action="store_true")
    ap.add_argument("--edit-declaration", action="store_true")
    ap.add_argument("--lift-role", default="challenger")
    ap.add_argument("--swap-roles", action="store_true")
    ap.add_argument("--step2-honest", action="store_true")
    a, _ = ap.parse_known_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True)
    decl_p = Path(a.gate_declaration)
    decl = json.loads(decl_p.read_bytes())
    dsha = sha_file(decl_p)
    root = decl_p.parents[3]                      # <state_root>/tries/<slice>/<i>/declaration.json
    journal = [json.loads(l) for l in (root / "journal.jsonl").read_bytes().splitlines()]
    exposures = [json.loads(l) for l in (root / "gate_exposures.jsonl").read_bytes().splitlines()] \
        if (root / "gate_exposures.jsonl").is_file() else []
    evidence = {
        "try_declared_before_wf": any(r.get("type") == "TRY_DECLARED" and
                                      r.get("declaration_sha256") == dsha for r in journal),
        "exposure_open_before_wf": any(e.get("try_index") == decl["try_index"] and
                                       e.get("slice") == decl["slice"] and e.get("state") == "OPEN"
                                       for e in exposures),
        "arms_file": json.loads(Path(a.arms_file).read_bytes()),
    }
    (out / "EVIDENCE.json").write_text(canon(evidence))
    print("fake wf stdout: per-draw development headline that must stay sealed", flush=True)
    if a.edit_declaration:
        import os
        os.chmod(decl_p, 0o644)
        decl_p.write_text(decl_p.read_text() + " ")
    if a.fail:
        return 4
    rows = sorted(json.loads(Path(a.dataset).read_bytes()), key=lambda r: (r["date"], r["session"] == "evening"))   # vote t: place t in time
    rng = random.Random(a.seed)
    s0, s1 = decl["span"]
    starts = list(range(s0, s1, a.block_length))
    origins = []
    for j, b in enumerate(starts):
        e = min(b + a.block_length, s1)
        arms = []
        for role in ("incumbent", "challenger"):
            k = a.k_incumbent if (role == "incumbent" and a.k_incumbent) else a.k
            pp = out / f"o{j}" / role / "pools.jsonl"
            pp.parent.mkdir(parents=True)
            cid = f"cfg_{role}_o{j}"
            with open(pp, "w") as f:
                for t in range(b, e):
                    y = rows[t]["draw"]
                    edge = 0.0
                    if role == a.lift_role and a.mode in ("lift", "chance_only"):
                        edge = a.lift
                    if a.mode == "chance_only":
                        edge = a.lift          # both arms get the same edge
                    if a.mode == "paired_only" and role == "incumbent":
                        edge = -1.0            # incumbent never hits; challenger at chance
                    others = [v for v in range(1000) if v != y]
                    if edge < 0:
                        pool = rng.sample(others, k)
                    elif rng.random() < edge:
                        pool = [y] + rng.sample(others, k - 1)
                    else:
                        pool = rng.sample(range(1000), k)
                    f.write(canon({"schema": "tfm.e2e.pool.v1", "arm_id": role, "config_id": cid,
                                   "dataset_sha256": a.dataset_sha256, "data_cutoff_index": b,
                                   "target": {"combined_index": t, "date": rows[t]["date"],
                                              "session": rows[t]["session"]},
                                   "pool": pool}) + "\n")
            rep_role = ({"challenger": "incumbent", "incumbent": "challenger"}[role]
                        if a.swap_roles else role)
            af = evidence["arms_file"]["arms"]
            s2 = {"apply": "off", "config_blob_sha256": None,
                  "consumed_sha256": {"step3": None, "step5": None, "vote": None},
                  "ok": True}                    # [s104a owner F2] as the real driver writes
            if a.step2_honest:
                st = [x for x in af if x["role"] == rep_role][0]["settings"]
                s2 = dict(s2, apply=st.get("step2_apply"))
            arms.append({"arm_id": role, "role": rep_role, "config_id": cid, "pool_size": k,
                         "pools_path": str(pp), "pools_sha256": sha_file(pp),
                         "step2": s2,
                         "device_readback": {"step3": "cpu", "step5": "cpu", "vote": "cpu",
                                             "ok": True},
                         "history_sha256": {"train": "0" * 64, "labels": "0" * 64}})
        origins.append({"origin": j, "b_i": b, "b_next": e, "arms": arms})
    if a.drop_origin is not None:
        del origins[a.drop_origin]
    res = {"schema": "tfm.wf.arms_result.v1", "run_record_sha256": "1" * 64,
           "dataset_sha256": a.dataset_sha256, "gate_declaration_sha256": dsha,
           "device_declared": decl["device"], "origins": origins}
    if a.drop_field:
        res.pop(a.drop_field)
    (out / "ARMS_RESULT.json").write_text(canon(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
