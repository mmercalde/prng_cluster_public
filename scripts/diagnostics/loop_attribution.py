#!/usr/bin/env python3
"""One finished loop cycle explains its own model: LL-8 on the records the cycle left. Observe-only.

agents/watcher_loop.py starts it after cycle.json is written. It reads the cycle's records, rebuilds the
survivors' votes, checks them against every pool this model sealed, calls LL-8 (attribution_cycle.py)
unchanged and moves the finished record into <cycle>/attribution, once:
  record.json     the model's checkpoint sum, the generator, and the sha256 of every file read and written
  survivors.npz   seed, rank and signed share of each feature (LL-7's signed attribution, divided by the
                  sum of the survivor's absolute attributions), for every survivor
  spec.json, per_draw.jsonl, SHA256SUMS    what LL-8 was given (the votes are rebuilt, not kept)
  report/         LL-8's own files; their paths name the work folder data/attribution_work
"""
import json
import os
import shutil
import signal
import sys
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")   # no card
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
WORK = ROOT / "data" / "attribution_work"


def explain(cycle, out):
    import pool_contract as PC

    ctx, end = (json.loads((cycle / name).read_text()) for name in ("context.json", "cycle.json"))
    ck = json.loads((cycle.parent / "training_checkpoint.json").read_text())
    rows, draws = json.loads(Path(ck["scored"]["path"]).read_text()), PC.load_rows(ctx["dataset"]["path"])

    # The pools this very model sealed from these very rows, this cycle's own among them.
    mine = {o["record_sha256"]: o for _, _, o, _ in PC.read_ledger(ctx["stream"]["sealed_ledger"])
            if o and o["arm_id"] == ctx["primary_arm"] and not o["abstain"]
            and o["settings"].get("survivors_sha256") == ck["scored"]["sha256"]
            and (o.get("w2_input") or {}).get("checkpoint_sha256") == ck["model"]["sha256"]}
    own = mine.get(end["hand_on"].get("record_sha256"))
    if own is None:
        raise SystemExit("this cycle sealed no pool, or one that does not name this model and these rows")
    made_by = {key: own["settings"][key] for key in ("prng_type", "mod")}

    import numpy as np      # the slow imports, once there is something to explain
    from holdout_quality import get_survivor_skip
    from utils.sequence_alignment import places_for, votes_at
    from models.inference_bundle import load_inference_bundle
    from scripts.diagnostics.attribution_cycle import run_attribution_cycle
    from scripts.diagnostics.why_report_runner import ANALYSIS_DEFAULTS
    from survivor_scorer import SurvivorScorer

    if PC.sha256_file(ctx["dataset"]["path"]) != ctx["dataset"]["sha256"]:      # LL-8 checks model and rows
        raise SystemExit("dataset: the file is not the one the cycle used")
    graded = {}
    for g in PC.counted_view(PC._read_grades(ctx["stream"]["pool_grades"])):
        t = g["target"]["combined_index"]
        if g.get("record_sha256") in mine and g["state"] in PC.IN_HIT_RATE and t < len(draws):
            if PC.draw_key(draws[t]) != PC.draw_key(g["target"]):
                raise SystemExit(f"draw {t}: the dataset row is another draw")
            graded[t] = {"combined_index": t, "session": draws[t]["session"], "outcome": int(draws[t]["draw"]),
                         "status": "graded"}

    # Every vote again, from the seeds; each sealed pool must be the rebuilt one.
    ts = sorted(graded)
    needed = sorted({o["target"]["combined_index"] for o in mine.values()} | set(ts))
    scorer = SurvivorScorer(**made_by)
    side = Path(ck["sidecar"]["path"])
    context = json.loads(side.read_text()).get("data_context") if side.exists() else None
    places_for(rows, context, {row["session"] for row in draws}, ROOT)      # refused: rows that do not fit
    votes = votes_at(rows, needed)
    if votes is not None:       # sequence_alignment practice: each survivor's own place; Step 6 seals its gap
        who = [(int(r["seed"]), int(r["sequence_alignment"]["continuation"]["gap"])) for r in rows]
    else:
        who = [(int(r["seed"]), int(get_survivor_skip(r["features"]))) for r in rows]
        votes = np.array([scorer._generate_sequence(seed, needed[-1] + 1, skip=skip)[needed] for seed, skip in who])
    at = {key: i for i, key in enumerate(who)}
    for o in mine.values():
        t = o["target"]["combined_index"]
        pool = [at.get(key, -1) for key in zip(o["pool_seeds"], o["pool_skips"])]
        if -1 in pool or votes[pool, needed.index(t)].tolist() != o["pool"]:
            raise SystemExit(f"draw {t}: the rebuilt votes differ from the sealed pool")

    # Ranks: the sealed order, then the score. A sealed order the model does not give is refused.
    bundle = load_inference_bundle(str(Path(ck["sidecar"]["path"]).parent), device="cpu")
    score = np.asarray(bundle.predict(bundle.matrix([r["features"] for r in rows])), dtype=np.float64)
    top = [at[key] for key in zip(own["pool_seeds"], own["pool_skips"])]
    order = np.array(top + [i for i in np.argsort(score)[::-1].tolist() if i not in set(top)])
    if (np.diff(score[order]) > 1e-5 * np.abs(score).max()).any():      # rounding between card and processor
        raise SystemExit("the model's ranking is not the sealed ranking")

    np.savez_compressed(WORK / "votes.npz", V=votes[:, [needed.index(t) for t in ts]],
                        seeds=np.array([seed for seed, _ in who]), combined_index=np.array(ts, dtype=np.int64))
    (out / "per_draw.jsonl").write_text("".join(json.dumps(graded[t]) + "\n" for t in ts))
    (out / "SHA256SUMS").write_text(PC.sha256_file(out / "per_draw.jsonl") + "  per_draw.jsonl\n")
    spec = dict(ANALYSIS_DEFAULTS, label="DEVELOPMENT", dataset_sha256=ctx["dataset"]["sha256"],
                survivors={key: ck["scored"][key] for key in ("path", "sha256")},
                models_dir=str(Path(ck["sidecar"]["path"]).parent), expect_checkpoint_sha256=ck["model"]["sha256"],
                votes={"path": str(WORK / "votes.npz"), "sha256": PC.sha256_file(WORK / "votes.npz")},
                grade_dirs=[str(out)], blocks={"loop": [ts[0], ts[-1] + 1] if ts else [0, 0]},
                sessions=sorted({row["session"] for row in draws}),
                pool_sizes=[k for k in (20, 100, 300) if k < len(rows)] or [len(rows)])
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    result = run_attribution_cycle(out / "spec.json", out / "report")
    if result["status"] != "ok":
        raise SystemExit(f"LL-8 {result['status']}: {result['message']}")
    shutil.rmtree(out / "report" / "_env")

    with np.load(out / "report" / "signed_attribution.npz") as z:
        signed, names = z["A"].astype(np.float64), z["feature_names"]
    total = np.abs(signed).sum(axis=1, keepdims=True)
    rank = np.empty(len(rows), dtype=np.int32)
    rank[order] = np.arange(1, len(rows) + 1)
    np.savez_compressed(out / "survivors.npz", seed=np.array([seed for seed, _ in who]), rank=rank,
                        signed_share=(signed / np.where(total == 0, 1, total)).astype(np.float32),
                        feature_names=names, checkpoint_sha256=np.array(ck["model"]["sha256"]))
    read = {name: ck[name]["path"] for name in ("scored", "model", "sidecar")}
    read.update(dataset=ctx["dataset"]["path"], context=cycle / "context.json", cycle=cycle / "cycle.json",
                checkpoint=cycle.parent / "training_checkpoint.json", program=__file__,
                sealed_ledger=ctx["stream"]["sealed_ledger"], pool_grades=ctx["stream"]["pool_grades"])
    (out / "record.json").write_text(json.dumps({
        "schema": "tfm.loop.attribution.v1", "cycle_id": ctx["cycle_id"], "graded_draws": len(ts),
        "checkpoint_sha256": ck["model"]["sha256"], "model_type": bundle.model_type, "generator": made_by,
        "inputs": {name: {"path": str(path), "sha256": PC.sha256_file(path)} for name, path in read.items()},
        "outputs": {str(p.relative_to(out)): PC.sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
    }, indent=1))


def main():
    cycle = Path(sys.argv[1]).resolve()
    signal.alarm(int(sys.argv[2]))  # also when the loop that started it is gone
    shutil.rmtree(WORK, ignore_errors=True)         # what a cut report left
    (WORK / "attribution").mkdir(parents=True)
    try:
        explain(cycle, WORK / "attribution")
        os.rename(WORK / "attribution", cycle / "attribution")      # fails if the cycle has its record
    finally:
        shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
