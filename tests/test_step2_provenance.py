"""Item 7 Lane 1, unit U4: utils/step2_provenance.py and the local Step 2 route
scripts/diagnostics/e2e_step2_local.py (gate G07b with mutants (a), (b), (d), (e); the U4 half
of G20 (b), (c); route containment). The route runs the real generate_scorer_jobs.py and a
test double of scorer_trial_worker.py (tests/fixtures/wf_gate/u4/u4_fixtures.py FAKE_WORKER):
same argv, same result path under $HOME. Synthetic data only; CPU only."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests" / "fixtures" / "wf_gate" / "u4"))

import u4_fixtures as fx  # noqa: E402
import utils.gate_reservation as gr  # noqa: E402
from utils.step2_provenance import ProvenanceError, validate_step2_proposal  # noqa: E402

ROUTE = REPO / "scripts" / "diagnostics" / "e2e_step2_local.py"
N = 300
A, B = (200, 250), (250, 290)


def comb(rows, sessions):
    return [i for i, r in enumerate(rows) if r["session"] in sessions]


@pytest.fixture
def world(tmp_path):
    rows = fx.make_rows(N)
    run = fx.make_run(tmp_path / "run", rows)
    cfg = fx.make_config(tmp_path / "gate.json", rows, run["dataset_sha256"],
                         fx.default_slices(A, B, rows))
    res = gr.load_reservation(cfg)
    draws = [r["draw"] for r in rows]
    (tmp_path / "train.json").write_text(json.dumps(draws[:240]))
    (tmp_path / "hold.json").write_text(json.dumps(draws[240:]))
    worker = fx.write_fake_worker(tmp_path / "fake_worker.py")
    return {"tmp": tmp_path, "rows": rows, "run": run, "cfg": cfg, "res": res, "worker": worker}


def route(w, gdir, run_dir, *extra, trials=6, train=None, hold=None, worker=None):
    cmd = [sys.executable, str(ROUTE), "--npz", str(gdir / "bidirectional_survivors_binary.npz"),
           "--train-history", str(train or w["tmp"] / "train.json"),
           "--holdout-history", str(hold or w["tmp"] / "hold.json"), "--generation-dir", str(gdir),
           "--dataset", str(w["run"]["dataset"]), "--run-dir", str(run_dir),
           "--trials", str(trials), "--jobs", "3", "--worker", str(worker or w["worker"]), *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout, p.stderr


def built(w, name="gen-ok", space=None, *extra, **kw):
    space = space or fx.pinned_space(3, 5, ["midday"])
    g = fx.add_generation(w["run"], name, search_space=space, **kw)
    rd = w["tmp"] / f"route_{name}"
    rc, out, err = route(w, g, rd, *extra)
    assert rc == 0, err
    return g, rd, json.loads(out)


def validate(w, g, rd, **kw):
    args = dict(expect_npz=g / "bidirectional_survivors_binary.npz",
                provenance_path=rd / "step2_provenance.json", slice_start=A[0],
                reservation=w["res"])
    args.update(kw)
    return validate_step2_proposal(rd / "optimal_scorer_config.json", **args)


def code(fn, *a, **k):
    try:
        fn(*a, **k)
    except ProvenanceError as e:
        return e.code
    return None


# ------------------------------------------------------------------ happy path
def test_route_and_validate(world):
    w = world
    before = sorted(p.name for p in w["tmp"].iterdir())
    main_results = Path.home() / "distributed_prng_analysis" / "scorer_trial_results"
    mt = main_results.stat().st_mtime_ns if main_results.exists() else None
    g, rd, out = built(w)
    got = validate(w, g, rd)
    assert got["config_sha256"] == out["config_sha256"] and got["pin_digest"] == out["pin_digest"]
    assert got["horizon_exclusive"] == comb(w["rows"], ["midday"])[7] + 1 <= A[0]
    prov = json.loads((rd / "step2_provenance.json").read_text())
    assert prov["selection_rule"] == "best_value_ties_lowest_trial"
    assert prov["study"]["n_trials"] == 6 and prov["producer"]["worker_sha256"] == fx.sha256_file(w["worker"])
    assert Path(prov["worker_write_path"]).resolve().is_relative_to(rd.resolve())
    # every write under the run folder; the main tree's result folder untouched
    after = sorted(p.name for p in w["tmp"].iterdir())
    assert set(after) - set(before) == {rd.name}
    assert (main_results.stat().st_mtime_ns if main_results.exists() else None) == mt
    assert len(list((rd / "distributed_prng_analysis" / "scorer_trial_results").glob("trial_*.json"))) == 6


# ------------------------------------------------------------------ G07b negatives
def test_g07b_1_horizon_inside_slice(world):
    w = world
    mid = comb(w["rows"], ["midday"])
    a = mid.index(next(i for i in mid if i >= A[0] + 2))
    g, rd, out = built(w, "gen-in-a", fx.pinned_space(a, 3, ["midday"]))
    assert code(validate, w, g, rd) == "HORIZON_IN_SLICE"


def test_g07b_2_a_derived_selection_input(world):
    w = world
    f = w["tmp"] / "a_view.json"
    f.write_text("{}")
    g, rd, _ = built(w, "gen-sel", None, "--selection-input",
                     json.dumps({"path": str(f), "derived_from_ranges": [[A[0] + 5, A[0] + 9]]}))
    assert code(validate, w, g, rd) == "A_DERIVED_SELECTION_INPUT"
    f.write_text("{changed}")                                   # bytes changed after selection
    g2, rd2, _ = built(w, "gen-sel2", None, "--selection-input",
                       json.dumps({"path": str(f), "derived_from_ranges": [[0, 10]]}))
    f.write_text("{changed again}")
    assert code(validate, w, g2, rd2) == "PROVENANCE_INPUT_MISMATCH"


def test_g07b_3_no_provenance_and_mutant_a(world):
    w = world
    g, rd, _ = built(w)
    (rd / "step2_provenance.json").unlink()
    assert code(validate, w, g, rd) == "NO_PROVENANCE"
    # mutant (a) "provenance check skipped": load_pinned alone admits the same pair
    from utils.step2_config import load_pinned
    assert load_pinned(rd / "optimal_scorer_config.json",
                       expect_npz=g / "bidirectional_survivors_binary.npz").config_sha256


def test_g07b_b_horizon_from_winner_only(world):
    """Bounded Step 1 search: the winning window is early, a losing trial reads A. The route
    records the horizon over every trial (search_record) -> refused; winner-only would pass."""
    w = world
    mid = comb(w["rows"], ["midday"])
    late = mid.index(next(i for i in mid if i >= A[0] + 1))
    g, rd, _ = built(w, "gen-b", fx.bounds_space(0, 10**4, 2, 10), "--horizon-source",
                     "search_record",
                     study_trials=[{"offset": 1, "window_size": 4, "session_idx": 1, "value": 5},
                                   {"offset": late, "window_size": 2, "session_idx": 1, "value": 1}])
    assert code(validate, w, g, rd) == "HORIZON_IN_SLICE"
    assert mid[1 + 4 - 1] + 1 <= A[0]                           # the winner-only mutant admits


def test_g07b_d_hand_edited_config_with_valid_pin(world):
    w = world
    g, rd, _ = built(w)
    c = rd / "optimal_scorer_config.json"
    d = json.loads(c.read_text())
    c.write_text(json.dumps(d, indent=4))                        # same values, other bytes
    assert code(validate, w, g, rd) == "PIN_INVALID"
    d["dropout"] = 0.11
    c.write_text(json.dumps(d))
    assert code(validate, w, g, rd) == "PIN_INVALID"


def test_g07b_e_winner_not_recomputable(world):
    w = world
    g, rd, _ = built(w)
    prov_p = rd / "step2_provenance.json"
    prov = json.loads(prov_p.read_text())
    # (e1) snapshot bytes changed
    import sqlite3
    snap = Path(prov["study"]["db_path"])
    keep = snap.read_bytes()
    con = sqlite3.connect(snap)
    con.execute("update trial_values set value = value + 100 where trial_id = "
                "(select min(trial_id) from trials)")
    con.commit()
    con.close()
    assert code(validate, w, g, rd) == "STUDY_SNAPSHOT_MISMATCH"
    snap.write_bytes(keep)
    # (e2) a pin naming a non-winner, re-pinned consistently with its provenance
    from utils.step2_config import write_config_and_pin, file_identity
    from utils.step2_provenance import recompute_winner
    win = recompute_winner(snap, prov["study"]["name"])
    con = sqlite3.connect(f"file:{snap}?mode=ro&immutable=1", uri=True)
    other = con.execute("select t.number from trials t join trial_values v on v.trial_id=t.trial_id "
                        "where t.number != ? order by v.value desc limit 1",
                        (win["trial_number"],)).fetchone()[0]
    con.close()
    import optuna
    st = optuna.load_study(study_name=prov["study"]["name"], storage=f"sqlite:///{snap}")
    params = st.trials[other].params
    snap.write_bytes(keep)                                       # load_study may touch it
    pin = write_config_and_pin(params, rd / "optimal_scorer_config.json",
                               producer={"study_name": prov["study"]["name"],
                                         "best_trial_number": other},
                               inputs={"survivors_npz": file_identity(g / "bidirectional_survivors_binary.npz")})
    prov.update(config_sha256=pin["config_sha256"], pin_digest=pin["digest"])
    prov_p.write_text(json.dumps(prov))
    assert code(validate, w, g, rd) == "WINNER_MISMATCH"


def test_g20_npz_and_search_space(world, monkeypatch):
    w = world
    g, rd, _ = built(w)
    assert code(validate, w, g, rd, expect_npz=None) == "NPZ_MISMATCH"        # G20 (b)
    other = w["tmp"] / "other.npz"
    other.write_bytes(b"other")
    assert code(validate, w, g, rd, expect_npz=other) == "NPZ_MISMATCH"
    import utils.step2_config as s2
    real = s2.declared_search_space()
    changed = dict(real, dropout=dict(real["dropout"], high=0.9))
    monkeypatch.setattr(s2, "declared_search_space", lambda: changed)
    assert code(validate, w, g, rd) == "SEARCH_SPACE_MISMATCH"                  # G20 (c)
    rep = validate(w, g, rd, search_space_mismatch="report")                     # the setting
    assert rep["report"]["search_space_matches_current"] is False


# ------------------------------------------------------------------ G07c (Step 2 part)
HISTORY_READING_WORKER = fx.FAKE_WORKER.replace(
    'acc = round(',
    'h = json.loads(open(hold).read())[0] % 2\n'
    'acc = (p["dropout"] if h == 0 else -p["dropout"]); _unused = round(')


def test_g07c_future_suffix_perturbation_step2(world):
    """Params preregistered and held fixed (--prereg-from); every history value at or after
    slice start A[0] changed (train [200, 240) and the whole holdout); the winner and the
    config bytes stay identical. Mutant: a worker that reads the history to score trials ->
    the winner moves. The Step 3/5/pool half of G07c runs through U1's driver (integration,
    green after the merge)."""
    w = world
    g = fx.add_generation(w["run"], "gen-c", search_space=fx.pinned_space(3, 5, ["midday"]))
    draws = [r["draw"] for r in w["rows"]]
    pert = draws[:A[0]] + [(d + 1) % 1000 for d in draws[A[0]:]]
    (w["tmp"] / "train_p.json").write_text(json.dumps(pert[:240]))
    (w["tmp"] / "hold_p.json").write_text(json.dumps(pert[240:]))
    assert json.loads((w["tmp"] / "train_p.json").read_text())[:A[0]] == draws[:A[0]]

    def pair(worker, tag):
        r1, r2 = w["tmp"] / f"c1_{tag}", w["tmp"] / f"c2_{tag}"
        rc, o1, e = route(w, g, r1, worker=worker)
        assert rc == 0, e
        rc, o2, e = route(w, g, r2, "--prereg-from", str(r1), worker=worker,
                          train=w["tmp"] / "train_p.json", hold=w["tmp"] / "hold_p.json")
        assert rc == 0, e
        o1, o2 = json.loads(o1), json.loads(o2)
        p2 = json.loads((r2 / "step2_provenance.json").read_text())
        assert p2["preregistration"]["reused_from"] == str(r1.resolve())
        return (o1["winner_trial"] == o2["winner_trial"] and o1["config_sha256"] == o2["config_sha256"]
                and (r1 / "optimal_scorer_config.json").read_bytes()
                == (r2 / "optimal_scorer_config.json").read_bytes())

    assert pair(None, "ok") is True
    mut = w["tmp"] / "reading_worker.py"
    mut.write_text(HISTORY_READING_WORKER)
    assert pair(mut, "mut") is False


def test_prereg_from_refuses_changed_preregistration(world):
    w = world
    g, rd, _ = built(w)
    (rd / "scorer_jobs.json").write_text("[]")
    rc, _, err = route(w, g, w["tmp"] / "rd_pre", "--prereg-from", str(rd))
    assert rc == 2 and "changed since its run" in err


# ------------------------------------------------------------------ route containment
def test_route_refusals(world, tmp_path):
    w = world
    g = fx.add_generation(w["run"], "gen-r", search_space=fx.pinned_space(3, 5, ["midday"]))
    fr = tmp_path / "forbidden"
    fr.mkdir()
    rc, _, err = route(w, g, fr / "rd", "--forbid-root", str(fr))
    assert rc == 2 and "forbidden root" in err and not (fr / "rd").exists()
    ex = tmp_path / "exists"
    ex.mkdir()
    rc, _, err = route(w, g, ex)
    assert rc == 2 and "already exists" in err
    # NPZ not the generation's artifact
    (g / "bidirectional_survivors_binary.npz").write_bytes(b"swapped")
    rc, _, err = route(w, g, tmp_path / "rd2")
    assert rc == 2 and "artifact_sha256" in err and not (tmp_path / "rd2").exists()
    # unknown horizon refuses before any write
    g2 = fx.add_generation(w["run"], "gen-nohz")
    rc, _, err = route(w, g2, tmp_path / "rd3")
    assert rc == 2 and "HORIZON_UNKNOWN" in err and not (tmp_path / "rd3").exists()


def test_worker_write_path_must_resolve_under_run(tmp_path):
    sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))
    import e2e_step2_local as r
    rd = tmp_path / "rd"
    rd.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (rd / "distributed_prng_analysis").symlink_to(outside)
    with pytest.raises(SystemExit) as ei:
        r.check_worker_write_path(rd)
    assert "outside the run folder" in ei.value.msg


def test_route_never_calls_the_fleet_shell():
    src = ROUTE.read_text()
    code_lines = [l for l in src.splitlines() if not l.strip().startswith("#")]
    body = "\n".join(code_lines).split('"""', 2)[-1]          # past the module docstring
    for banned in ("run_scorer_meta_optimizer", "ssh", "scp", "--run-pipeline"):
        assert banned not in body, banned


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
