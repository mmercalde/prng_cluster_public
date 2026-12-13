#!/usr/bin/env python3
"""
scripts/diagnostics/wf_arm_pools.py -- [s284a] two read-only tools over a walk-forward arms result
(e2e_walk_forward.py arms_result.json, tfm.wf_arms_result.v1). CPU, no network, no GPU.

  distinct-count     How many primary-k pools of each (arm, origin) hold k distinct numbers.
                     The count the owner asked for before the 100-distinct rule is settled
                     (OWNER_RULING_item7_19q_20261205 R3, kept strict; PLAN_s193c §6 item 5).
                     Prints counts only: no pool value and no draw value.
  calibration-pools  Writes the file the gate's required calibration scenario
                     real_arm_regenerated reads (config calibration_real_arm_pools;
                     agents/walk_forward_gate.py _real_pools: JSONL {arm, block, pool}), from the
                     real arms run on a SYNTHETIC dataset (PLAN_ITEM7_v3 :446-448). PLAN_s193c §6
                     item 4: "A producer for the file was not found." Writes OUT and OUT.record.json
                     (sha256 of every input and of OUT). It does not run the calibration and does
                     not set the config.

Fails closed, with a plain reason (exit 2), when: the arms result does not hash to its own
result_sha256, a pools file it names is missing or changed, the dataset is the reserved real
dataset of the committed gate config or binds to it as the gate binds a try's dataset (a copy,
append or prefix; [s296a F6]), or holds any record dated inside a protected slice in any order or
session spelling ([s301a B3]), or --gate-config names another config than the committed one
([s301a B4]), the dataset file is missing or changed, a chosen pool does not hold exactly primary_k distinct numbers, or
OUT exists. Which pool stands for a block is a required setting with no default
(--per-block-pool): the scenario holds one pool per (arm, block), the arms hold one per draw.

    python3 -B scripts/diagnostics/wf_arm_pools.py distinct-count --arms-result R.json
    python3 -B scripts/diagnostics/wf_arm_pools.py calibration-pools --arms-result R.json \
        --per-block-pool first_target --gate-config configs/walk_forward_gate.json --out P.jsonl
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PER_BLOCK_POOL = ("first_target",)      # the pool of the block's first graded draw (lowest index)
SCHEMA_RECORD = "tfm.wf.calibration_real_arm_pools_record.v1"
# [s301a B4] the only gate config the tool binds against: the committed one of this tree
# (utils.gate_reservation.default_config_path); a config the caller names is refused
COMMITTED_GATE_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "walk_forward_gate.json"


class Refused(Exception):
    pass


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _canon_sha(obj) -> str:      # e2e_walk_forward._canon_sha
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_result(path: Path):
    try:
        R = json.loads(path.read_bytes())
    except (OSError, ValueError) as e:
        raise Refused(f"{path}: unreadable: {e}")
    if not isinstance(R, dict) or R.get("schema") != "tfm.wf_arms_result.v1":
        raise Refused(f"{path}: not a tfm.wf_arms_result.v1 file")
    body = {k: v for k, v in R.items() if k != "result_sha256"}
    if _canon_sha(body) != R.get("result_sha256"):
        raise Refused(f"{path}: does not hash to its result_sha256 (edited after writing)")
    return R


def read_partition(p):
    pf = Path(p["pools"]["path"])
    if not pf.is_file() or sha256_file(pf) != p["pools"]["sha256"]:
        raise Refused(f"{p['arm']} origin {p['origin']}: pools file {pf} missing or changed")
    return [json.loads(x) for x in pf.read_bytes().splitlines() if x.strip()]


def distinct_count(R, k=None):
    k = k or R["primary_k"]
    rows, tot = [], {"pools": 0, "at_least_k_distinct": 0}
    for p in sorted(R["partitions"], key=lambda x: (str(x["origin"]), x["arm"])):
        recs = read_partition(p)
        n_ok = sum(1 for x in recs if len(set(x.get("pool") or [])) >= k)
        rows.append({"arm": p["arm"], "origin": p["origin"], "pools": len(recs), "at_least_k_distinct": n_ok})
        tot["pools"] += len(recs)
        tot["at_least_k_distinct"] += n_ok
    return {"k": k, "partitions": rows, "total": tot,
            "note": "counts only; pools with fewer than k distinct numbers end a strict-rule try"}


def _gate_reservation():
    """utils/gate_reservation.py of this tree, loaded from its file under a private name (never a
    stand-in another importer put in sys.modules). Light module: json, hashlib, os, pathlib."""
    import importlib.util
    f = Path(__file__).resolve().parents[2] / "utils" / "gate_reservation.py"
    spec = importlib.util.spec_from_file_location("_wf_arm_pools_gate_reservation", str(f))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def committed_gate_config(named=None) -> Path:
    """[s301a B4] The committed gate config. A --gate-config that is not that file is refused
    (the gate itself binds a try's dataset only under the committed config, governed_config)."""
    c = Path(COMMITTED_GATE_CONFIG).resolve()
    if named is not None and Path(named).resolve() != c:
        raise Refused(f"--gate-config {named} is not the committed gate config {c}; the reserved dataset is "
                      f"checked only against the committed reservation. What to do next: drop --gate-config "
                      f"or name {c}")
    if not c.is_file():
        raise Refused(f"the committed gate config {c} is missing")
    return c


def slice_dates_held(ds_path: Path, gate_config: Path, res=None) -> dict:
    """[s301a B3] Refuses a dataset that holds any draw of a protected slice, in any order or
    spelling: a draw is identified by its (date, session) key, and its date alone is enough to place
    it in a slice (the gate's rule, utils.gate_reservation._bind: dates parsed strictly as ISO
    YYYY-MM-DD, compared as dates). Every record must be an object with an ISO date; a record whose
    date lies in a protected slice's span refuses, whatever its position, its session spelling or
    the rows around it (reordered, swapped, removed). Reads keys only; prints no draw value (the
    refusal names a record number and the slice, never a date or a draw)."""
    res = res or _gate_reservation()
    try:
        R = res.load_reservation(gate_config)
    except res.ReservationError as e:
        raise Refused(f"the reservation of {gate_config} cannot be read: {e}")
    prot = res.protected_slices(R)
    if not prot or not all(s.get("dates") for s in prot):
        raise Refused(f"{gate_config}: a protected slice names no date span, so a dataset cannot be shown "
                      f"to hold none of its draws (refused, not guessed)")
    spans = [(res.iso_date(s["dates"][0]), res.iso_date(s["dates"][1]), s["name"]) for s in prot]
    if any(d0 is None or d1 is None for d0, d1, _ in spans):
        raise Refused(f"{gate_config}: a protected slice's dates are not ISO YYYY-MM-DD")
    try:
        rows = json.loads(Path(ds_path).read_bytes())
    except (OSError, ValueError) as e:
        raise Refused(f"the arms result's dataset {ds_path} is unreadable as JSON ({type(e).__name__})")
    if isinstance(rows, dict) and isinstance(rows.get("draws"), list):
        rows = rows["draws"]
    if not isinstance(rows, list) or not rows:
        raise Refused(f"the arms result's dataset {ds_path} is not a non-empty record list")
    for i, r in enumerate(rows):
        d = res.iso_date(r.get("date")) if isinstance(r, dict) else None
        if d is None:
            raise Refused(f"the arms result's dataset {ds_path}: record {i} has no ISO YYYY-MM-DD date, so it "
                          f"cannot be shown to lie outside the protected slices (refused, not guessed)")
        for d0, d1, nm in spans:
            if d0 <= d <= d1:
                raise Refused(f"the arms result's dataset {ds_path}: record {i} has a date inside protected "
                              f"slice {nm}'s span; a dataset holding slice draws (in any order or session "
                              f"spelling) is refused. What to do next: run the arms on a synthetic dataset "
                              f"whose dates lie outside every protected slice (PLAN_ITEM7_v3 :446)")
    return {"records": len(rows), "protected_slices": [nm for _, _, nm in spans], "slice_dates_held": 0}


def bind_like_gate(R, gate_config: Path) -> dict:
    """[s296a F6] The arms result's dataset is bound to the gate config's reservation the way the
    gate binds a try's dataset (utils.gate_reservation.check_dataset; agents/walk_forward_gate.py
    declare_try): the file the arms result names must exist and hash to the sha256 it records,
    and any binding with offset_valid true (the reserved dataset, or a verified copy, append or
    prefix of it, e.g. daily3.json after one new draw) is refused: those files hold slice draws.
    Only a dataset the reservation refuses as unrelated (DATASET_MISMATCH) or admits as foreign
    with disjoint dates (offset_valid false) is accepted. Any other reservation error refuses."""
    ds = R.get("dataset") or {}
    dp, dsha = ds.get("path"), ds.get("sha256")
    if not dp:
        raise Refused("the arms result names no dataset path, so its dataset cannot be bound to the "
                      "reservation. What to do next: use an arms result written by e2e_walk_forward.py "
                      "(dataset.path and dataset.sha256)")
    q = Path(dp)
    if not q.is_file() or sha256_file(q) != dsha:
        raise Refused(f"the arms result's dataset {q} is missing or does not hash to {str(dsha)[:12]}")
    res = _gate_reservation()
    keys = slice_dates_held(q, gate_config, res)      # [s301a B3] before any binding is accepted
    try:
        b = res.check_dataset(q, purpose="wf_arms", config_path=gate_config)
    except res.ReservationError as e:
        if getattr(e, "code", None) == "DATASET_MISMATCH":
            # [s301a B3] safe only now: no record of the file has a date in a protected slice
            return {"match": "unrelated", "offset_valid": False, "slice_dates_held": keys["slice_dates_held"],
                    "detail": str(e)[:300]}
        raise Refused(f"the arms result's dataset {q} could not be bound to the reservation of {gate_config}: "
                      f"{e}")
    if b.get("offset_valid") is not False:
        raise Refused(f"the arms result's dataset {q} binds to the reserved dataset as {b.get('match')!r} "
                      f"(offset_valid {b.get('offset_valid')}): a copy, append or prefix of the reserved "
                      f"dataset holds slice draws, the gate treats it as the reserved one. What to do next: "
                      f"run the arms on a synthetic dataset (PLAN_ITEM7_v3 :446)")
    return dict({k: b.get(k) for k in ("match", "offset_valid", "record_count", "dataset_sha256")},
                slice_dates_held=keys["slice_dates_held"])


def calibration_pools(R, rpath: Path, rule: str, gate_config, out: Path):
    gate_config = committed_gate_config(gate_config)        # [s301a B4] never a caller's config
    if rule not in PER_BLOCK_POOL:
        raise Refused(f"--per-block-pool {rule!r}: one of {list(PER_BLOCK_POOL)} (no default)")
    if out.exists() or Path(str(out) + ".record.json").exists():
        raise Refused(f"{out} (or its record) exists; nothing is overwritten")
    gc = json.loads(gate_config.read_bytes())
    real = (gc.get("reservation") or {}).get("dataset_sha256")
    dsha = (R.get("dataset") or {}).get("sha256")
    if not dsha or dsha == real:
        raise Refused(f"the arms result's dataset {str(dsha)[:12]} is the gate's reserved dataset (or unnamed); "
                      f"calibration pools come from the real arms on a synthetic dataset (PLAN_ITEM7_v3 :446)")
    binding = bind_like_gate(R, gate_config)          # [s296a F6] copy / append / prefix refused too
    k = R["primary_k"]
    origins = list(R["origins"])
    lines, inputs = [], []
    for p in sorted(R["partitions"], key=lambda x: (origins.index(x["origin"]), x["arm"])):
        if p["arm"] not in ("incumbent", "challenger"):
            raise Refused(f"partition arm {p['arm']!r} is not incumbent or challenger")
        recs = read_partition(p)
        if not recs:
            raise Refused(f"{p['arm']} origin {p['origin']}: no pools")
        first = min(recs, key=lambda x: x["target"]["combined_index"])
        pool = sorted(set(first.get("pool") or []))
        if len(pool) != k:
            raise Refused(f"{p['arm']} origin {p['origin']}: the chosen pool holds {len(pool)} distinct numbers, "
                          f"not primary_k {k}")
        lines.append({"arm": p["arm"], "block": origins.index(p["origin"]), "pool": pool})
        inputs.append({"arm": p["arm"], "origin": p["origin"], "pools_path": p["pools"]["path"],
                       "pools_sha256": p["pools"]["sha256"],
                       "chosen_target_combined_index": first["target"]["combined_index"]})
    data = "".join(json.dumps(x, sort_keys=True, separators=(",", ":")) + "\n" for x in lines).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    rec = {"schema": SCHEMA_RECORD, "made_utc": datetime.now(timezone.utc).isoformat(),
           "made_by": "scripts/diagnostics/wf_arm_pools.py calibration-pools",
           "producer_sha256": sha256_file(__file__),
           "arms_result": {"path": str(rpath), "sha256": sha256_file(rpath), "result_sha256": R["result_sha256"]},
           "dataset_sha256": dsha, "gate_config": {"path": str(gate_config), "sha256": sha256_file(gate_config)},
           "reserved_dataset_sha256": real, "dataset_binding": binding, "primary_k": k, "per_block_pool": rule,
           "blocks": len(origins), "origins": origins, "inputs": inputs,
           "output": {"path": str(out), "sha256": hashlib.sha256(data).hexdigest(), "lines": len(lines)},
           "use": "config calibration_real_arm_pools names OUT; its blocks must match the try's geometry"}
    Path(str(out) + ".record.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    a1 = sp.add_parser("distinct-count")
    a1.add_argument("--arms-result", required=True)
    a1.add_argument("--k", type=int, default=None, help="default: the result's primary_k")
    a2 = sp.add_parser("calibration-pools")
    a2.add_argument("--arms-result", required=True)
    a2.add_argument("--per-block-pool", required=True, choices=PER_BLOCK_POOL,
                    help="which pool stands for a block (required, no default)")
    a2.add_argument("--gate-config", default=None,
                    help="[s301a B4] optional; if given it must be the committed configs/walk_forward_gate.json "
                         "(the only reservation checked)")
    a2.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        rp = Path(a.arms_result).resolve()
        R = load_result(rp)
        if a.cmd == "distinct-count":
            print(json.dumps(distinct_count(R, a.k), indent=1, sort_keys=True))
        else:
            rec = calibration_pools(R, rp, a.per_block_pool, a.gate_config, Path(a.out).resolve())
            print(f"wrote {rec['output']['path']} ({rec['output']['lines']} lines, sha256 {rec['output']['sha256']}) "
                  f"and its record")
        return 0
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
