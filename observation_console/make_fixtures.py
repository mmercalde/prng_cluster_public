#!/usr/bin/env python3
"""Write the SYNTHETIC fixtures for Observation Console phase O1 (row B110).

Every value written here is invented by a seeded generator. Nothing is read from
any production path, Optuna database, ledger, rig or GPU. Run it again to rebuild
the fixtures byte for byte; it then rewrites fixtures/SYNTHETIC_copy_manifest.json
with the sha256 of each file, the way a real copy step will record its copies.

Usage: python3 observation_console/make_fixtures.py
"""
import hashlib
import json
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")
# The console checks one exact field: label == "SYNTHETIC" (s141a, attack F-9). The prose goes in label_note.
LABEL = "SYNTHETIC"
NOTE = "SYNTHETIC - invented fixture data for the O1 prototype, not from production"
COPY_TIME = "2026-12-08T08:00:00Z"
COPY_EPOCH = 1796716800  # COPY_TIME as epoch seconds
RNG = random.Random(139)
# s144a: the pool-hit probability figures use their own generator, so adding them leaves every
# value drawn from RNG (landscape, Q2, fleet, Q4 origins) byte for byte as before.
PRNG = random.Random(144)
POOL_SIZES = [20, 50, 100, 300]
STEPS = ["after sieve", "after training", "after vote"]


def _estimate(k, factor):
    return round(min(1.0, k / 1000.0 * factor), 4)


def q1_probability(i, k, outcome_state):
    """SYNTHETIC 'chance this pool holds the next draw' fields for pool i (s144a).

    Invented numbers. A baseline-arm pool is marked calibrated on an invented count of graded
    draws; a challenger-arm pool is UNCALIBRATED. A pending pool has no estimate yet (None)."""
    f_sieve, f_train, f_vote = PRNG.uniform(0.9, 1.2), PRNG.uniform(0.8, 1.5), PRNG.uniform(0.7, 1.7)
    if outcome_state == "pending":
        steps = [{"step": STEPS[0], "pool_hit_probability": _estimate(k, f_sieve)},
                 {"step": STEPS[1], "pool_hit_probability": None},
                 {"step": STEPS[2], "pool_hit_probability": None}]
        p = None
    else:
        steps = [{"step": s, "pool_hit_probability": _estimate(k, f)}
                 for s, f in zip(STEPS, (f_sieve, f_train, f_vote))]
        p = steps[-1]["pool_hit_probability"]
    calibrated = i % 2 == 0
    return {"pool_hit_probability": p,
            "calibration_state": "calibrated" if calibrated else "uncalibrated",
            "calibration_n": 40 + 8 * i if calibrated else None,
            "probability_steps": steps}


def dump_json(name, obj):
    path = os.path.join(FIX, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return name


def dump_jsonl(name, rows):
    path = os.path.join(FIX, name)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n")
    return name


def q1():
    arms = ["baseline", "challenger_a"]
    # s144a: "pending" moved off the last slot so the newest pool (SYN-POOL-010) has an estimate.
    states = ["graded: hit", "graded: miss", "pending", "graded: miss", "sealed, awaiting draw"]
    pools = []
    for i in range(10):
        k = POOL_SIZES[i % len(POOL_SIZES)]
        pool = {
            "pool_id": "SYN-POOL-%03d" % (i + 1),
            "arm": arms[i % 2],
            "pool_size_k": k,
            "identity": {"run_id": "SYN-RUN-%02d" % (i // 2 + 1),
                         "experiment": "SYN-EXP-O1"},
            "outcome_state": states[i % len(states)],
            "created": "2026-12-0%dT0%d:00:00Z" % (1 + i // 4, i % 4 + 1),
        }
        pool.update(q1_probability(i, k, pool["outcome_state"]))
        pools.append(pool)
    # The newest pool (SYN-POOL-010, latest 'created') is the one the collapsed Q1 header shows.
    # Synthetic practice landscape: invented support values over the 000-999 domain.
    # Normalized support, not a probability; calibration is not established.
    raw = [math.exp(RNG.gauss(0, 0.6)) for _ in range(1000)]
    top = max(raw)
    support = [round(v / top, 4) for v in raw]
    return dump_json("SYNTHETIC_q1_pool_aggregates.json", {
        "label": LABEL, "label_note": NOTE,
        "pools": pools,
        "synthetic_practice_landscape": {
            "label": LABEL,
            "label_note": NOTE + "; synthetic practice stream only, never a production pool",
            "quantity": "normalized support (NOT a probability; calibration not established)",
            "domain": "000-999",
            "values": support,
            # s145a: size of the SYNTHETIC practice pool the page outlines (top-k by support).
            "practice_pool_size_k": 20,
        },
    })


def q2():
    epochs = 30
    train, val, grad, lr, dead = [], [], [], [], []
    for e in range(epochs):
        t = 1.0 * math.exp(-e / 9.0) + 0.30 + RNG.uniform(-0.01, 0.01)
        v = 1.0 * math.exp(-e / 11.0) + 0.38 + 0.004 * max(0, e - 20) + RNG.uniform(-0.015, 0.015)
        train.append(round(t, 4))
        val.append(round(v, 4))
        grad.append(round(2.0 * math.exp(-e / 12.0) + RNG.uniform(0, 0.1), 4))
        lr.append(round(1e-3 * (0.5 ** (e // 10)), 6))
        dead.append(round(min(0.4, 0.02 + 0.008 * e + RNG.uniform(0, 0.01)), 4))
    return dump_json("SYNTHETIC_q2_model_diagnostics.json", {
        "label": LABEL, "label_note": NOTE,
        "models": [
            {"model_family": "neural_net", "checkpoint_id": "SYN-CKPT-NN-0007",
             "run_id": "SYN-RUN-05", "training_duration_s": 412.0,
             "train_loss": train, "val_loss": val, "grad_norm": grad,
             "learning_rate": lr, "dead_neuron_fraction": dead,
             "why_report": "SYN-WHY-0007 (synthetic placeholder)",
             "config": {"recommended": {"dropout": 0.3}, "approved": {"dropout": 0.3},
                        "effective": {"dropout": 0.3}}},
            {"model_family": "lightgbm", "checkpoint_id": "SYN-CKPT-LGB-0007",
             "run_id": "SYN-RUN-05", "training_duration_s": 21.0,
             "train_loss": [round(0.9 * math.exp(-i / 40.0) + 0.35, 4) for i in range(0, 200, 10)],
             "val_loss": [round(0.9 * math.exp(-i / 45.0) + 0.41, 4) for i in range(0, 200, 10)],
             "grad_norm": None, "learning_rate": None, "dead_neuron_fraction": None,
             "why_report": None,
             "config": {"recommended": None, "approved": None, "effective": {"num_leaves": 31}}},
        ],
    })


def q3():
    eps = []
    states = ["completed", "completed", "failed", "completed", "running", "queued", "queued"]
    reasons = {"failed": "synthetic failure: fold count below minimum"}
    for i, s in enumerate(states):
        eps.append({
            "episode_id": "SYN-EP-%03d" % (i + 1),
            "mode": "historical replay" if i % 2 == 0 else "synthetic practice",
            "experiment": "SYN-EXP-O1",
            "config_under_test": {"window_size": 200 + 50 * i, "skip": i % 3},
            "parent_episode": "SYN-EP-%03d" % i if i else None,
            "state": s,
            "progress_pct": {"completed": 100, "failed": 64, "running": 41, "queued": 0}[s],
            "challenger_state": {"completed": "evaluated", "failed": "not evaluated",
                                 "running": "training", "queued": "not started"}[s],
            "failure_reason": reasons.get(s),
        })
    return dump_json("SYNTHETIC_q3_selfplay_episodes.json", {"label": LABEL, "label_note": NOTE, "episodes": eps})


def q4():
    origins = []
    k = 20
    for i in range(12):
        n = 30
        inc = RNG.randint(0, 2)
        cha = RNG.randint(0, 3)
        origins.append({"origin": "SYN-ORIGIN-%02d" % (i + 1), "n_draws": n,
                        "incumbent_hits": inc, "challenger_hits": cha})
    return dump_json("SYNTHETIC_q4_walkforward.json", {
        "label": LABEL, "label_note": NOTE,
        "development": True,
        "pool_size_k": k,
        "random_baseline": "k/1000 = %d/1000" % k,
        "incumbent": "SYN-CKPT-NN-0006",
        "challenger": "SYN-CKPT-NN-0007",
        "origins": origins,
        "decision": "inconclusive (synthetic)",
        "probability_history": q4_probability_history(100),
    })


def q4_probability_history(k):
    """SYNTHETIC history (s144a): what the pool-hit percentage said for each graded draw, and
    whether the pool hit. Invented: hits are drawn at the luck rate k/1000 (a pool of 100, so a
    few hits show in 24 draws). Nothing here is evidence of an edge."""
    entries = []
    for i in range(24):
        said = round(k / 1000.0 * PRNG.uniform(0.7, 1.8), 4)
        hit = PRNG.random() < k / 1000.0
        entries.append({"draw_id": "SYN-DRAW-%02d" % (i + 1), "said": said, "hit": hit})
    entries[-1]["hit"] = None  # the newest draw is not graded yet
    return {"label": LABEL, "label_note": NOTE, "pool_size_k": k,
            "calibration_state": "uncalibrated", "calibration_n": None, "entries": entries}


def fleet():
    rows = []
    hosts = [("rrig6600", COPY_EPOCH - 30), ("rrig6600b", COPY_EPOCH - 45),
             ("rrig6600c", COPY_EPOCH - 7200)]  # rrig6600c stopped 2 h before the copy -> stale
    for host, last in hosts:
        for seq in range(1, 6):
            ts = last - (5 - seq) * 10
            cards = []
            for g in range(8):
                cards.append({
                    "gpu_index": g, "bdf": "0000:%02x:00.0" % (3 + g), "drm": "card%d" % g,
                    "busy_pct": RNG.randint(80, 100), "mem_busy_pct": RNG.randint(20, 60),
                    "power_w": round(RNG.uniform(95, 130), 1),
                    "temp_edge_c": round(RNG.uniform(55, 70), 1),
                    "temp_junction_c": round(RNG.uniform(70, 92), 1),
                    "device_present": True, "missing": [],
                })
            rows.append({"label": LABEL, "host": host, "seq": seq,
                         "host_ts": float(ts), "cards": cards, "sample_s": 0.05})
    return dump_jsonl("SYNTHETIC_rig_gpu_recorder.jsonl", rows)


def events():
    kinds = [("experiment", "SYN-EP-005 started (synthetic practice)"),
             ("model_completion", "SYN-CKPT-NN-0007 training finished"),
             ("diagnostic_report", "SYN-WHY-0007 why-report available"),
             ("evaluation", "walk-forward SYN-ORIGIN-12 complete: inconclusive"),
             ("regime", "synthetic regime flag raised on SYN-RUN-05"),
             ("watcher", "WATCHER request SYN-REQ-3 recorded (observation only)"),
             ("operator_decision", "operator decision SYN-DEC-1 recorded by the authoritative system")]
    rows = []
    for i, (kind, text) in enumerate(kinds):
        rows.append({"label": LABEL, "ts": COPY_EPOCH - 3600 + i * 400,
                     "kind": kind, "text": text})
    return dump_jsonl("SYNTHETIC_event_timeline.jsonl", rows)


def corrupt():
    # Deliberately unreadable: demonstrates the 'unreadable' state.
    path = os.path.join(FIX, "SYNTHETIC_chapter13_cycle_history.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write('{"label": "SYNTHETIC", "label_note": "unreadable fixture, truncated on purpose", "cycle": 1, "regi\n')
    return "SYNTHETIC_chapter13_cycle_history.jsonl"


def sha256(name):
    with open(os.path.join(FIX, name), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main():
    os.makedirs(FIX, exist_ok=True)
    names = [q1(), q2(), q3(), q4(), fleet(), events(), corrupt()]
    # SYNTHETIC_pool_grades.jsonl is deliberately NOT written: it demonstrates 'not available'.
    copies = {n: {"copy_time": COPY_TIME, "sha256_at_copy": sha256(n),
                  "copied_from": "make_fixtures.py synthetic generator (no production source)"}
              for n in names}
    dump_json("SYNTHETIC_copy_manifest.json", {"label": LABEL, "label_note": NOTE, "copies": copies})
    for n in names:
        print(n)


if __name__ == "__main__":
    main()
