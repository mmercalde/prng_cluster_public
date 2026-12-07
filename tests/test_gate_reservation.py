"""Item 7 Lane 1, unit U4: utils/gate_reservation.py and its entry points (gates G11, G14 for
U4's entry points; brief §3.4, §5). Synthetic data only; CPU only.

Each entry-point gate is run twice: on the code as built (the refusal must happen) and under
its mutant "check skipped when no flag is given" (utils.gate_reservation.check_range or
check_dataset replaced by a no-op): the gate must then FAIL, which proves it is not vacuous.
"""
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
from utils.gate_reservation import ReservationError  # noqa: E402

N = 200
A, B = (80, 120), (120, 160)
# [s99f] the committed config's reservation.gate_try_purposes (configs/walk_forward_gate.json)
TRY_PURPOSES = ["gate_try", "wf_arms", "step3_label_block"]


@pytest.fixture
def env(tmp_path, monkeypatch):
    rows = fx.make_rows(N)
    ds = tmp_path / "daily3.json"
    sha = fx.write_rows(ds, rows)
    state = tmp_path / "gate_state"
    cfg = fx.make_config(tmp_path / "walk_forward_gate.json", rows, sha,
                         fx.default_slices(A, B, rows), state_root=state,
                         gate_try_purposes=TRY_PURPOSES)
    monkeypatch.setattr(gr, "default_config_path", lambda: cfg)
    gr._BINDING_CACHE.clear()
    return {"tmp": tmp_path, "rows": rows, "ds": ds, "sha": sha, "cfg": cfg, "state": state}


def code_of(fn, *a, **k):
    try:
        fn(*a, **k)
    except ReservationError as e:
        return e.code
    return None


# ------------------------------------------------------------------ module rules
def test_missing_config_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(gr, "default_config_path", lambda: tmp_path / "absent.json")
    assert code_of(gr.load_reservation) == "RESERVATION_MISSING"
    assert code_of(gr.check_range, 0, 1, purpose="wf_frame", dataset_sha256="0" * 64) == \
        "RESERVATION_MISSING"
    (tmp_path / "absent.json").write_text(json.dumps({"slices": {}}))
    assert code_of(gr.load_reservation) == "RESERVATION_MISSING"


def test_production_default_is_repo_config():
    assert gr.default_config_path() == REPO / "configs" / "walk_forward_gate.json"


def test_sealed_overlap_refused_half_open(env):
    ck = lambda s, e: code_of(gr.check_range, s, e, purpose="wf_frame", dataset_path=env["ds"])
    assert ck(B[0], B[0] + 1) == "RESERVATION_OVERLAP"
    assert ck(B[1] - 1, B[1] + 5) == "RESERVATION_OVERLAP"
    assert ck(B[1], N) is None                       # half-open: B's end is free
    assert ck(0, A[0]) is None                       # ends where A starts
    assert ck(A[0] - 1, A[0] + 1) == "ACTIVE_SLICE_OUTSIDE_TRY"
    assert ck(5, 5) is None                          # empty range


def test_active_slice_only_for_verified_gate_try(env):
    # [s99f] a verified try = declaration file AND its TRY_DECLARED line in the gate journal
    gt = fx.plant_declaration(env["state"], "A", 1, journal=True)
    ck = lambda **k: code_of(gr.check_range, A[0], A[1], purpose="gate_try",
                             dataset_path=env["ds"], **k)
    assert ck() == "GATE_TRY_UNVERIFIED"             # purpose gate_try with no try
    assert ck(gate_try=gt) is None
    assert ck(gate_try=dict(gt, declaration_sha256="f" * 64)) == "GATE_TRY_UNVERIFIED"
    assert ck(gate_try=dict(gt, try_index=2)) == "GATE_TRY_UNVERIFIED"
    gtb = fx.plant_declaration(env["state"], "B", 1, journal=True)
    assert ck(gate_try=gtb) == "ACTIVE_SLICE_OUTSIDE_TRY"   # names another slice
    # a gate try never opens a sealed slice (G14 (b) at U4's level)
    assert code_of(gr.check_range, B[0], B[1], purpose="gate_try", dataset_path=env["ds"],
                   gate_try=gtb) == "RESERVATION_OVERLAP"
    # a development purpose on A with no try
    assert code_of(gr.check_range, A[0], A[1], purpose="wf_frame",
                   dataset_path=env["ds"]) == "ACTIVE_SLICE_OUTSIDE_TRY"


def test_dataset_binding_sha_append_mismatch(env, monkeypatch):
    # append: same key prefix, extra rows -> positions carry, overlap still refused
    app = env["tmp"] / "appended.json"
    fx.write_rows(app, env["rows"] + fx.make_rows(N + 10)[N:])
    b = gr.check_dataset(app, purpose="wf_frame")
    assert b["match"] == "key_prefix" and b["appended_rows"] == 10
    assert code_of(gr.check_range, B[0], B[0] + 2, purpose="wf_frame", dataset_path=app) == \
        "RESERVATION_OVERLAP"
    # a copy with different draw values but the same keys verifies (no draw value is read)
    rows2 = [dict(r, draw=(r["draw"] + 1) % 1000) for r in env["rows"]]
    cp = env["tmp"] / "copy.json"
    fx.write_rows(cp, rows2)
    assert gr.check_dataset(cp, purpose="wf_frame")["match"] == "key_prefix"
    assert gr.date_session_map_sha256(rows2) == gr.date_session_map_sha256(env["rows"])
    # one key changed inside the prefix -> mismatch (positions not carried)
    rows3 = [dict(r) for r in env["rows"]]
    rows3[5]["session"] = "midday" if rows3[5]["session"] == "evening" else "evening"
    bad = env["tmp"] / "bad.json"
    fx.write_rows(bad, rows3)
    assert code_of(gr.check_dataset, bad, purpose="wf_frame") == "DATASET_MISMATCH"
    # a truncated copy: [s99f F1/L-8, port §6 P-B, lead decision] a shorter file whose keys are
    # the first n reserved keys keeps the reserved positions (verified here against the
    # reserved file named by reservation.dataset_path) and its ranges are still checked
    tr = env["tmp"] / "trunc.json"
    fx.write_rows(tr, env["rows"][:150])
    b = gr.check_dataset(tr, purpose="wf_frame")
    assert b["match"] == "key_prefix_short" and b["offset_valid"] and b["record_count"] == 150
    assert code_of(gr.check_range, B[0], B[0] + 2, purpose="wf_frame", dataset_path=tr) == \
        "RESERVATION_OVERLAP"
    # ... but not when a key inside it differs
    tr2 = env["tmp"] / "trunc_bad.json"
    fx.write_rows(tr2, rows3[:150])
    assert code_of(gr.check_dataset, tr2, purpose="wf_frame") == "DATASET_MISMATCH"
    # no dataset named at all: s99f: corrected, brief §2.3 (dataset_path and dataset_sha256 are
    # optional). The range is read as positions of the reserved dataset and still checked.
    assert code_of(gr.check_range, 0, 5, purpose="wf_frame") is None
    assert code_of(gr.check_range, A[0], A[0] + 5, purpose="wf_frame") == "ACTIVE_SLICE_OUTSIDE_TRY"
    assert code_of(gr.check_range, B[0], B[0] + 5, purpose="wf_frame") == "RESERVATION_OVERLAP"
    assert code_of(gr.check_range, 0, 5, purpose="wf_frame", dataset_sha256="a" * 64) == \
        "DATASET_MISMATCH"
    assert code_of(gr.check_range, 0, 5, purpose="wf_frame", dataset_sha256=env["sha"]) is None


def test_sha_only_refuses_append(env, monkeypatch):
    cfg = json.loads(env["cfg"].read_text())
    cfg["reservation_dataset_match"] = "sha_only"
    env["cfg"].write_text(json.dumps(cfg))
    app = env["tmp"] / "appended.json"
    fx.write_rows(app, env["rows"] + fx.make_rows(N + 4)[N:])
    assert code_of(gr.check_dataset, app, purpose="wf_frame") == "DATASET_MISMATCH"
    cfg["reservation_dataset_match"] = "sha_or_nothing"
    env["cfg"].write_text(json.dumps(cfg))
    assert code_of(gr.load_reservation) == "RESERVATION_INVALID"


def test_foreign_dataset_setting(env):
    import datetime as dt
    far = fx.make_rows(60, start=dt.date(1990, 1, 1))
    p = env["tmp"] / "far.json"
    fx.write_rows(p, far)
    assert code_of(gr.check_dataset, p, purpose="step1_split") == "DATASET_MISMATCH"   # default refuse
    cfg = json.loads(env["cfg"].read_text())
    cfg["reservation_foreign_dataset"] = "admit_disjoint_dates"
    env["cfg"].write_text(json.dumps(cfg))
    assert gr.check_dataset(p, purpose="step1_split")["match"] == "foreign_disjoint_dates"
    assert code_of(gr.check_range, 0, 60, purpose="step1_split", dataset_path=p) is None
    near = fx.make_rows(N + 50, start=dt.date(2001, 1, 2))     # dates overlap A/B spans
    q = env["tmp"] / "near.json"
    fx.write_rows(q, near)
    assert code_of(gr.check_dataset, q, purpose="step1_split") == "DATASET_MISMATCH"
    # without declared dates the setting cannot admit anything
    for s in cfg["slices"].values():
        s.pop("dates")
    env["cfg"].write_text(json.dumps(cfg))
    assert code_of(gr.check_dataset, p, purpose="step1_split") == "DATASET_MISMATCH"


def test_purpose_and_state_rules(env):
    assert code_of(gr.check_range, 0, 1, purpose="whatever", dataset_path=env["ds"]) == "PURPOSE_UNKNOWN"
    cfg = json.loads(env["cfg"].read_text())
    cfg["slices"]["B"]["state"] = "mystery"                 # unknown state fails closed
    env["cfg"].write_text(json.dumps(cfg))
    assert code_of(gr.check_range, B[0], B[0] + 1, purpose="wf_frame",
                   dataset_path=env["ds"]) == "RESERVATION_OVERLAP"
    cfg["slices"]["B"]["state"] = "released"
    env["cfg"].write_text(json.dumps(cfg))
    assert code_of(gr.check_range, B[0], B[0] + 1, purpose="wf_frame", dataset_path=env["ds"]) is None


def test_light_import():
    # utils/__init__.py (not U4's) imports survivor_loader -> numpy; measure what
    # gate_reservation itself adds on top of `import utils`.
    out = subprocess.run([sys.executable, "-c",
                          "import sys; sys.path.insert(0, %r); import utils; b=set(sys.modules); "
                          "import utils.gate_reservation; "
                          "print(sorted(m for m in set(sys.modules)-b if m.split('.')[0] in "
                          "('agents','numpy','optuna','torch','sqlite3','scipy')))" % str(REPO)],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]", out


# ------------------------------------------------------------------ G11 entry points
def _noop(*a, **k):
    return {"match": "sha", "offset_valid": True, "dataset_sha256": "x"}


MUTANTS = {"check_range": lambda mp: mp.setattr(gr, "check_range", _noop),
           "check_dataset": lambda mp: mp.setattr(gr, "check_dataset", _noop)}


def run_gate_and_mutant(monkeypatch, gate, mutant_names=("check_range",)):
    assert gate() is True, "gate red on the built code"
    for m in mutant_names:
        with monkeypatch.context() as mp:
            MUTANTS[m](mp)
            assert gate() is False, f"mutant {m} not detected"


def _screen_plan(env):
    from utils.step1_screen import ScreenPlan
    rows = env["rows"]
    comb = {tuple(sorted(o)): [i for i, r in enumerate(rows) if r["session"] in o]
            for o in fx.SESSION_OPTIONS}
    return ScreenPlan(objective="screen_hits", settings={"selection_draws": 10, "selection_gap": 0},
                      settings_sha256="0" * 64, dataset_path=str(env["ds"]),
                      dataset_sha256=env["sha"], sessions_by_row=[r["session"] for r in rows],
                      combined_by_option=comb, selection_end_max=N, confirmation_blocks=[(190, 200)])


def test_g11_step1_screen_check_block(env, monkeypatch):
    from utils.step1_screen import Step1ScreenError
    plan = _screen_plan(env)

    def gate():
        try:
            plan.check_block(B[0], B[0] + 10, B[0] - 5)      # selection block inside sealed B
        except Step1ScreenError as e:
            ok_b = "RESERVATION_OVERLAP" in str(e)
        else:
            ok_b = False
        try:
            plan.check_block(A[0] + 5, A[0] + 15, A[0])      # inside active A, no try
        except Step1ScreenError as e:
            ok_a = "ACTIVE_SLICE_OUTSIDE_TRY" in str(e)
        else:
            ok_a = False
        plan.check_block(20, 30, 10)                          # clean block still admitted
        return ok_a and ok_b
    run_gate_and_mutant(monkeypatch, gate)


def test_g11_step1_screen_binds_dataset(env, monkeypatch, tmp_path):
    from utils import step1_screen as s1
    from utils.step1_screen import Step1ScreenError
    bad = tmp_path / "other.json"
    rows3 = [dict(r) for r in env["rows"]]
    rows3[0]["date"] = "1999-12-31"
    fx.write_rows(bad, rows3)

    def gate():
        try:
            s1._reservation_bind(str(bad))
        except Step1ScreenError as e:
            return "DATASET_MISMATCH" in str(e)
        return False
    run_gate_and_mutant(monkeypatch, gate, ("check_dataset",))


def _split_block():
    """The statements of window_optimizer.run_bayesian_optimization from the read of
    lottery_file through the train/holdout writes (window_optimizer.py, Step 1 split)."""
    import ast
    src = (REPO / "window_optimizer.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "run_bayesian_optimization")
    body = fn.body
    # [port s97a fix 1] main's hash policy (aa29a31) reads the dataset once before dispatch and
    # parses those bytes at the split: the block now starts at `if _lottery_raw is None:` and
    # ends at the `for` loop that writes the two history files. `_lottery_raw = None` is
    # prepended so the block reads the file itself, as the pre-dispatch read would have.
    i0 = max(i for i, n in enumerate(body) if isinstance(n, ast.If)
             and ast.unparse(n.test) == "_lottery_raw is None")
    i1 = max(i for i, n in enumerate(body) if isinstance(n, ast.For)
             and "holdout_history.json" in ast.unparse(n))
    pre = ast.parse("_lottery_raw = None").body
    mod = ast.Module(body=pre + body[i0:i1 + 1], type_ignores=[])
    return compile(mod, "window_optimizer.py<split>", "exec")


def test_g11_step1_split(env, monkeypatch, tmp_path):
    import window_optimizer as wo
    code = _split_block()
    # a dataset whose holdout [int(0.8 N), N) overlaps sealed B: B = [150, 190) of 200
    cfg = json.loads(env["cfg"].read_text())
    cfg["slices"]["B"]["range"] = [150, 190]
    cfg["slices"]["B"].pop("dates")
    env["cfg"].write_text(json.dumps(cfg))
    gr._BINDING_CACHE.clear()

    def gate():
        wd = tmp_path / f"wd_{os.getpid()}_{len(list(tmp_path.iterdir()))}"
        wd.mkdir()
        g = dict(vars(wo), lottery_file=str(env["ds"]))
        cwd = os.getcwd()
        os.chdir(wd)
        try:
            exec(code, g)
        except ReservationError as e:
            return e.code == "RESERVATION_OVERLAP" and not (wd / "train_history.json").exists()
        finally:
            os.chdir(cwd)
        return False
    run_gate_and_mutant(monkeypatch, gate)
    # clean case: B moved off the holdout -> files written
    cfg["slices"]["B"]["range"] = list(B)
    env["cfg"].write_text(json.dumps(cfg))
    wd = tmp_path / "clean"
    wd.mkdir()
    cwd = os.getcwd()
    os.chdir(wd)
    try:
        exec(code, dict(vars(wo), lottery_file=str(env["ds"])))
    finally:
        os.chdir(cwd)
    assert len(json.loads((wd / "holdout_history.json").read_text())) == N - int(N * 0.8)


def _builder_fixture(env, tmp_path, T, hold_end=None):
    import numpy as np
    sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))
    import e2e_step3_selftest as st3                         # CONTRACT only (read, not edited)
    d = tmp_path / f"bfx_{T}" if hold_end is None else tmp_path / f"bfx_{T}_{hold_end}"
    d.mkdir(exist_ok=True)              # [s104a] the same fixture may be asked for twice
    rng = np.random.default_rng(7)
    rows = 50
    cols = {k: rng.uniform(0, 1, rows) for k, _ in st3.CONTRACT}
    cols["seeds"] = rng.choice(2**32 - 1, size=rows, replace=False)
    arrays = {k: np.asarray(cols[k]).astype(t) for k, t in st3.CONTRACT}
    npz = d / "survivors.npz"
    np.savez(npz, **arrays)
    draws = [r["draw"] for r in env["rows"]]
    (d / "train.json").write_text(json.dumps(draws[:T]))
    (d / "hold.json").write_text(json.dumps(draws[T:hold_end]))
    out = {"npz": npz, "digest": fx.sha256_file(npz), "train": d / "train.json",
           "hold": d / "hold.json"}
    if hold_end is not None:
        # [s109e A3-4] as the gate try's wf now does: the builder's --dataset is the reserved
        # dataset's rows [0, hold_end) (split/dataset_prefix.json), not the whole file
        (d / "dataset_prefix.json").write_text(json.dumps(env["rows"][:hold_end]))
        out["ds"] = d / "dataset_prefix.json"
    return out


def _run_builder(env, b, lc, out, *extra):
    import e2e_build_run_copy as bl
    argv = ["--npz", str(b["npz"]), "--generation-digest", b["digest"], "--train-history",
            str(b["train"]), "--holdout-history", str(b["hold"]), "--dataset", str(b.get("ds", env["ds"])),
            "--label-start", "0", "--label-count", str(lc), "--grade-sessions", "all",
            "--out-dir", str(out), *extra]
    import io
    import contextlib
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = bl.main(argv)
    return rc, err.getvalue()


def test_g11_step3_label_block(env, monkeypatch, tmp_path):
    sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))
    data_root = REPO / "data" / f"u4_test_{os.getpid()}"
    try:
        bB = _builder_fixture(env, tmp_path, B[0])         # labels [120, 140): sealed B
        bA = _builder_fixture(env, tmp_path, A[0])         # labels [80, 100): active A

        def gate():
            rc1, e1 = _run_builder(env, bB, 20, data_root / "o1")
            rc2, e2 = _run_builder(env, bA, 20, data_root / "o2")
            return (rc1 == 2 and "RESERVATION_OVERLAP" in e1 and rc2 == 2
                    and "ACTIVE_SLICE_OUTSIDE_TRY" in e2 and not (data_root / "o1").exists())
        run_gate_and_mutant(monkeypatch, gate)
        import shutil
        shutil.rmtree(data_root, ignore_errors=True)
        # the gate's own try may build on A: [s101x X1-2] inside the gate's wf child only (its
        # hook context carries the per-try child token); the same --gate-try by hand refuses
        tok = "c" * 64
        # [s104a owner R12] the try declares its origin cuts; the gate's wf child gives the
        # builder a holdout that ends at the label block's end (the origin)
        gt = fx.plant_declaration(env["state"], "A", 1, journal=True, child_token=tok,
                                  cuts=[A[0], A[0] + 20, A[1]])
        bA = _builder_fixture(env, tmp_path, A[0], hold_end=A[0] + 20)
        he = ("--holdout-end-index", str(A[0] + 20))
        monkeypatch.delenv("WF_GATE_HOOK_CONTEXT", raising=False)
        rc, e = _run_builder(env, bA, 20, data_root / "o3", "--gate-try", json.dumps(gt), *he)
        assert rc == 2 and "GATE_TRY_UNVERIFIED" in e, e
        monkeypatch.setenv("WF_GATE_HOOK_CONTEXT", json.dumps({"gate_try": dict(gt, child_token="d" * 64)}))
        rc, e = _run_builder(env, bA, 20, data_root / "o3", "--gate-try", json.dumps(gt), *he)
        assert rc == 2 and "GATE_TRY_UNVERIFIED" in e, e                  # wrong token
        rc, e = _run_builder(env, bA, 20, data_root / "o3", "--gate-try",
                             json.dumps(dict(gt, child_token=tok)), *he)
        assert rc == 2 and "never a command-line argument" in e, e       # token on argv
        monkeypatch.setenv("WF_GATE_HOOK_CONTEXT", json.dumps({"gate_try": dict(gt, child_token=tok)}))
        rc, e = _run_builder(env, bA, 20, data_root / "o3", "--gate-try", json.dumps(gt), *he)
        assert rc == 0, e
        rc, e = _run_builder(env, bA, 20, data_root / "o4", "--gate-try",
                             json.dumps(dict(gt, declaration_sha256="0" * 64)), *he)
        assert rc == 2 and "GATE_TRY_UNVERIFIED" in e
        # a clean label block before A
        b0 = _builder_fixture(env, tmp_path, 40)
        rc, e = _run_builder(env, b0, 20, data_root / "o5")
        assert rc == 0, e
    finally:
        import shutil
        shutil.rmtree(data_root, ignore_errors=True)


# ------------------------------------------------------------------ selfplay
def test_g11_selfplay_sieve_params_coordinator_unmapped(env, monkeypatch):
    # coordinator.py's window keys have no verified mapping: always KEY_MAP_UNVERIFIED
    assert code_of(gr.check_sieve_params, {}, coordinator_script="coordinator.py") == "KEY_MAP_UNVERIFIED"
    assert code_of(gr.check_sieve_params, {"window-size": 12}, coordinator_script="coordinator.py") \
        == "KEY_MAP_UNVERIFIED"
    assert code_of(gr.check_sieve_params, {"frobnicate": 1}, coordinator_script="coordinator.py") \
        == "KEY_MAP_UNVERIFIED"
    assert code_of(gr.check_sieve_params, {}, coordinator_script="other.py") == "KEY_MAP_UNVERIFIED"


def test_g11_selfplay_sieve_params_mapped_overlap(env, monkeypatch):
    km = {"anchor_coord.py": {"window_free": ["seeds"], "default_window": False,
                              "window_keys": ["window-anchor", "window-size", "sessions", "dataset"],
                              "window_mapping": "step1_anchor"}}
    mid = [i for i, r in enumerate(env["rows"]) if r["session"] == "midday"]
    a_in_b = mid.index(next(i for i in mid if i >= B[0]))

    def gate():
        c = code_of(gr.check_sieve_params, {"window_anchor": a_in_b, "window_size": 5,
                                            "sessions": ["midday"], "dataset": str(env["ds"])},
                    coordinator_script="anchor_coord.py", key_map=km)
        ok = gr.check_sieve_params({"window-anchor": 2, "window-size": 5, "sessions": "midday",
                                    "dataset": str(env["ds"]), "seeds": 9},
                                   coordinator_script="anchor_coord.py", key_map=km)
        return c == "SIEVE_PARAMS_OVERLAP" and ok["window"][1] <= A[0]
    run_gate_and_mutant(monkeypatch, gate)


def _orchestrator(**cfg):
    import selfplay_orchestrator as so
    o = so.SelfplayOrchestrator.__new__(so.SelfplayOrchestrator)
    o.config = so.SelfplayConfig(**cfg)
    return so, o


def test_g11_selfplay_outer_episode_refuses_before_child(env, monkeypatch):
    so, o = _orchestrator(use_coordinator=True, sieve_params={"window-size": 12})
    calls = []
    monkeypatch.setattr(so.subprocess, "run", lambda *a, **k: calls.append(a) or
                        type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})())

    def gate():
        calls.clear()
        try:
            o._run_outer_episode("ep1")
        except ReservationError as e:
            return e.code == "KEY_MAP_UNVERIFIED" and not calls
        return False
    assert gate() is True
    with monkeypatch.context() as mp:
        mp.setattr(gr, "check_sieve_params", lambda *a, **k: None)
        assert gate() is False                 # mutant: check skipped -> coordinator child runs


def test_g11_selfplay_survivors_horizon(env, monkeypatch, tmp_path):
    from utils.search_horizon import HorizonError
    rows = env["rows"]
    run = fx.make_run(tmp_path / "run_in_b", rows)
    mid = [i for i, r in enumerate(rows) if r["session"] == "midday"]
    anchor_b = mid.index(next(i for i in mid if i >= B[0] + 2))
    g = fx.add_generation(run, "gen-b", search_space=fx.pinned_space(anchor_b, 4, ["midday"]))
    (run["run_dir"] / "bidirectional_survivors_binary.npz").symlink_to(g / "bidirectional_survivors_binary.npz")
    surv = run["run_dir"] / "survivors_with_scores.json"
    surv.write_text("[]")
    so, o = _orchestrator(survivors_input=str(surv))

    def gate():
        o.__dict__.pop("_reservation_checked", None)
        try:
            o._check_survivors_reservation(str(surv))
        except ReservationError as e:
            return e.code == "RESERVATION_OVERLAP"
        return False
    run_gate_and_mutant(monkeypatch, gate)
    # a search before A is admitted; an unknown generation is refused
    run2 = fx.make_run(tmp_path / "run_ok", rows)
    g2 = fx.add_generation(run2, "gen-ok", search_space=fx.pinned_space(3, 4, ["midday"]))
    so2, o2 = _orchestrator(survivors_generation_dir=str(g2))
    h = o2._check_survivors_reservation(str(run2["run_dir"] / "survivors_with_scores.json"))
    assert h["horizon_exclusive"] <= A[0]
    so3, o3 = _orchestrator()
    with pytest.raises(HorizonError) as ei:
        o3._check_survivors_reservation(str(tmp_path / "nowhere" / "s.json"))
    assert ei.value.code == "HORIZON_UNKNOWN"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


# ------------------------------------------------------------------ s99f additions
def test_s99f_prefix_binding_from_config_key_map(env, tmp_path):
    """[F1/L-8, P-B] With no reserved file at check time, a shorter prefix verifies against the
    config's reservation.verified_prefixes.key_maps[n] (key material only); offsets stay valid,
    so its ranges are still range-checked. A prefix of another length, or with one key changed,
    is refused."""
    cfg = json.loads(env["cfg"].read_text())
    cfg["reservation"].pop("dataset_path")
    cfg["reservation"]["verified_prefixes"] = {
        "of_dataset_sha256": cfg["reservation"]["dataset_sha256"],
        "key_maps": {str(A[0]): fx.key_map_sha(env["rows"][:A[0]])}}
    env["cfg"].write_text(json.dumps(cfg))
    pre = tmp_path / "prefix.json"
    fx.write_rows(pre, env["rows"][:A[0]])
    b = gr.check_dataset(pre, purpose="step1_screen")
    assert b["match"] == "key_prefix_short" and b["verified_by"] == "config_prefix_key_map"
    assert code_of(gr.check_range, A[0] - 10, A[0], purpose="step1_screen", dataset_path=pre) is None
    assert code_of(gr.check_range, A[0] - 10, A[0] + 1, purpose="step1_screen",
                   dataset_path=pre) == "ACTIVE_SLICE_OUTSIDE_TRY"
    other = tmp_path / "prefix79.json"
    fx.write_rows(other, env["rows"][:A[0] - 1])
    assert code_of(gr.check_dataset, other, purpose="step1_screen") == "DATASET_MISMATCH"
    bad_rows = [dict(r) for r in env["rows"][:A[0]]]
    bad_rows[3]["date"] = "2001-01-01" if bad_rows[3]["date"] != "2001-01-01" else "2001-01-02"
    bad = tmp_path / "prefix_bad.json"
    fx.write_rows(bad, bad_rows)
    assert code_of(gr.check_dataset, bad, purpose="step1_screen") == "DATASET_MISMATCH"
    cfg["reservation"]["verified_prefixes"]["key_maps"] = {"0": "a" * 64}
    env["cfg"].write_text(json.dumps(cfg))
    assert code_of(gr.load_reservation) == "RESERVATION_INVALID"


def test_s99f_prefix_entries_for_another_dataset_admit_nothing(env, tmp_path):
    """[F1/L-8, s99f3 integration] verified_prefixes describe ONE dataset (of_dataset_sha256).
    A config that rebinds the reservation to another dataset and keeps the entries (the u2 and
    blind fixtures do) loads, but those entries admit nothing: the same prefix that verified
    above is refused. For the reserved dataset itself an n outside [1, record_count) is invalid,
    and a non-object value is invalid."""
    cfg = json.loads(env["cfg"].read_text())
    cfg["reservation"].pop("dataset_path")
    good = {str(A[0]): fx.key_map_sha(env["rows"][:A[0]])}
    cfg["reservation"]["verified_prefixes"] = {"of_dataset_sha256": "e" * 64, "key_maps": good}
    env["cfg"].write_text(json.dumps(cfg))
    r = gr.load_reservation()
    assert r["reservation"]["prefix_key_maps"] == {}
    assert r["reservation"]["verified_prefixes_applicable"] is False
    pre = tmp_path / "prefix.json"
    fx.write_rows(pre, env["rows"][:A[0]])
    assert code_of(gr.check_dataset, pre, purpose="step1_screen") == "DATASET_MISMATCH"
    # another dataset's entry may name an n past this reservation's record_count: still loads
    cfg["reservation"]["verified_prefixes"]["key_maps"] = {str(10 ** 6): "a" * 64}
    env["cfg"].write_text(json.dumps(cfg))
    assert gr.load_reservation()["reservation"]["prefix_key_maps"] == {}
    # for the reserved dataset, such an n is a config error
    cfg["reservation"]["verified_prefixes"]["of_dataset_sha256"] = cfg["reservation"]["dataset_sha256"]
    env["cfg"].write_text(json.dumps(cfg))
    assert code_of(gr.load_reservation) == "RESERVATION_INVALID"
    for bad in ("a" * 64, {"key_maps": good}, {"of_dataset_sha256": "e" * 64, "key_maps": good, "x": 1}):
        cfg["reservation"]["verified_prefixes"] = bad
        env["cfg"].write_text(json.dumps(cfg))
        assert code_of(gr.load_reservation) == "RESERVATION_INVALID"


def test_s99f_foreign_dates_parsed_strictly(env):
    """[F-5] admit_disjoint_dates compares parsed ISO dates; another format refuses."""
    cfg = json.loads(env["cfg"].read_text())
    cfg["reservation_foreign_dataset"] = "admit_disjoint_dates"
    env["cfg"].write_text(json.dumps(cfg))
    iso = [dict(r) for r in env["rows"]][1:] + [{"date": "2099-01-01", "session": "midday", "draw": 1}]
    us = [dict(r, date="{1}/{2}/{0}".format(*r["date"].split("-"))) for r in iso]
    p_us = env["tmp"] / "us.json"
    fx.write_rows(p_us, us)
    assert code_of(gr.check_range, A[0], A[1], purpose="step1_screen",
                   dataset_path=p_us) == "KEY_MAP_UNVERIFIED"
    p_iso = env["tmp"] / "iso.json"
    fx.write_rows(p_iso, iso)
    assert code_of(gr.check_dataset, p_iso, purpose="step1_screen") == "DATASET_MISMATCH"
    cfg["slices"]["A"]["dates"] = ["06/13/2007", "2014-04-29"]
    env["cfg"].write_text(json.dumps(cfg))
    assert code_of(gr.load_reservation) == "RESERVATION_INVALID"


def test_s101x_iso_date_prefilter_pinned(monkeypatch):
    """[s101x T-8] iso_date's own YYYY-MM-DD shape check, not the parser, refuses other forms.
    On Python 3.10 date.fromisoformat refuses them anyway; 3.11+ accepts e.g. 20070612. A
    permissive parser stands in for the wider one, so removing the prefilter fails here."""
    import datetime as real
    import types

    class _Wide:
        @staticmethod
        def fromisoformat(s):
            s = s.replace("-", "")
            return real.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    monkeypatch.setitem(sys.modules, "datetime", types.SimpleNamespace(date=_Wide))
    assert gr.iso_date("2007-06-12") == real.date(2007, 6, 12)          # control: parser used
    for bad in ("20070612", "2007-0612-", "+007-06-12"):
        assert gr.iso_date(bad) is None, bad


def test_s101x_gate_try_needs_reserved_dataset_and_its_child_token(env):
    """[s101x X1-1] a foreign dataset (offset_valid False) is admitted for ordinary use only, never
    under a gate try. [X1-2] a TRY_DECLARED with child_token_sha256 verifies only with that token;
    a token for a try that records none refuses too."""
    import datetime as dt
    cfg = json.loads(env["cfg"].read_text())
    cfg["reservation_foreign_dataset"] = "admit_disjoint_dates"
    env["cfg"].write_text(json.dumps(cfg))
    far = env["tmp"] / "far.json"
    fx.write_rows(far, fx.make_rows(N, start=dt.date(2040, 1, 1)))
    tok = "e" * 64
    gt = fx.plant_declaration(env["state"], "A", 1, journal=True, child_token=tok)
    ok = dict(gt, child_token=tok)
    assert code_of(gr.check_range, A[0], A[1], purpose="step1_split", dataset_path=far) is None
    for p in ("gate_try", "wf_arms"):
        assert code_of(gr.check_range, A[0], A[1], purpose=p, dataset_path=far,
                       gate_try=ok) == "DATASET_MISMATCH", p
    ck = lambda g: code_of(gr.check_range, A[0], A[1], purpose="gate_try", dataset_path=env["ds"], gate_try=g)
    assert ck(ok) is None                                                       # control
    assert ck(gt) == "GATE_TRY_UNVERIFIED"                                      # bearer form
    assert ck(dict(gt, child_token="f" * 64)) == "GATE_TRY_UNVERIFIED"          # wrong token
    gtb = fx.plant_declaration(env["state"], "A", 2, journal=True,
                               legacy_no_token=True)                            # no hash recorded
    assert ck(dict(gtb, child_token=tok)) == "GATE_TRY_UNVERIFIED"
    assert ck(gtb) == "GATE_TRY_UNVERIFIED"         # [s104a owner F6] a pre-token try: refused


def test_s99f_gate_try_rules(env, tmp_path):
    """[R-1/R-2/R-3, D-GATETRY, D-STATE] purposes from config (absent = none), the range inside
    the declared span, an ended try admits nothing, a null state root verifies nothing."""
    gt = fx.plant_declaration(env["state"], "A", 1, span=[A[0], A[0] + 20], journal=True)
    ck = lambda s, e, **k: code_of(gr.check_range, s, e, purpose=k.pop("purpose", "gate_try"),
                                   dataset_path=env["ds"], gate_try=gt, **k)
    assert ck(A[0], A[0] + 20) is None
    assert ck(A[0], A[0] + 21) == "ACTIVE_SLICE_OUTSIDE_TRY"           # outside the declared span
    assert ck(A[0], A[0] + 5, purpose="wf_arms") is None
    assert ck(A[0], A[0] + 5, purpose="step1_screen") == "ACTIVE_SLICE_OUTSIDE_TRY"
    rec = gr.check_range(A[0], A[0] + 5, purpose="gate_try", dataset_path=env["ds"], gate_try=gt)
    assert rec["gate_try"]["span"] == [A[0], A[0] + 20]
    cfg = json.loads(env["cfg"].read_text())
    saved = json.dumps(cfg)
    cfg["reservation"].pop("gate_try_purposes")
    env["cfg"].write_text(json.dumps(cfg))
    assert ck(A[0], A[0] + 5) == "ACTIVE_SLICE_OUTSIDE_TRY"            # key absent: none admitted
    cfg["state_root"] = None
    cfg["reservation"]["gate_try_purposes"] = TRY_PURPOSES
    env["cfg"].write_text(json.dumps(cfg))
    with pytest.raises(ReservationError) as e:
        gr.check_range(A[0], A[0] + 5, purpose="gate_try", dataset_path=env["ds"], gate_try=gt)
    assert e.value.code == "GATE_TRY_UNVERIFIED" and "STATE_ROOT_UNSET" in str(e.value)
    env["cfg"].write_text(saved)
    fx.end_try(env["state"], "A", 1)
    assert ck(A[0], A[0] + 5) == "GATE_TRY_UNVERIFIED"                 # ended: admits nothing


def test_s99f_no_dataset_checks_reserved_geometry_and_says_so(env):
    """[port F5 group 1] brief :174 makes the dataset optional; with none named the range is
    still checked against the slices and the record says what was (not) verified."""
    rec = gr.check_range(0, 5, purpose="wf_frame")
    assert rec["binding"] is None and rec["checked_against"].startswith("reserved_geometry_only")
    assert code_of(gr.check_range, B[0], B[0] + 1, purpose="wf_frame") == "RESERVATION_OVERLAP"
    rec = gr.check_range(0, 5, purpose="wf_frame", dataset_path=env["ds"])
    assert rec["checked_against"] == "reserved_slices" and rec["binding"]["match"] == "sha"


def test_s99f_committed_config_prefix_map_is_key_material_only():
    """The committed config's verified_prefixes entry is for the reserved dataset and is a 64-hex
    key-map digest for an n not past slice A's start (the discovery prefix); it applies."""
    r = gr.load_reservation(gr.default_config_path())
    a_start = min(s["start"] for s in r["slices"])
    maps = r["reservation"]["prefix_key_maps"]
    assert r["reservation"]["verified_prefixes_applicable"] is True
    assert maps and all(n <= a_start for n in maps)
    assert r["settings"]["gate_try_purposes"] and set(r["settings"]["gate_try_purposes"]) <= set(gr.PURPOSES)


# ------------------------------------------------------- [s104a owner R12] label blocks
def test_s104a_R12_label_block_in_a_gate_try_never_reaches_its_origin(env):
    """[owner R12] Step 3 label blocks may read slice A during a gate try only if they never read
    a draw at or after the origin. Reservation level: a step3_label_block range inside the try
    is admitted only when it ends exactly at a declared origin start (cuts[:-1]); any range that
    reaches into an origin's own block, or a declaration with no cuts, is refused
    LABEL_BLOCK_PAST_ORIGIN. Other gate purposes are unchanged (control). Kills: dropping the
    R12 branch in check_range; admitting the span end as an origin."""
    tok = "c" * 64
    cuts = [A[0], A[0] + 20, A[1]]                                       # origins at 80 and 100
    gt = dict(fx.plant_declaration(env["state"], "A", 1, journal=True, child_token=tok, cuts=cuts),
              child_token=tok)
    ck = lambda s, e, p="step3_label_block", g=gt: code_of(  # noqa: E731
        gr.check_range, s, e, purpose=p, dataset_path=env["ds"], gate_try=g)
    for o in cuts[:-1]:
        assert ck(o - 30, o) is None, o                                  # ends at its origin
        for e in range(o + 1, A[1] + 1):                                 # reaches the origin or past
            want = None if e in cuts[:-1] else "LABEL_BLOCK_PAST_ORIGIN"
            assert ck(o - 30, e) == want, (o, e)
    assert ck(A[0] + 5, A[0] + 19) == "LABEL_BLOCK_PAST_ORIGIN"          # inside origin 80's block
    assert ck(A[0] + 5, A[1]) == "LABEL_BLOCK_PAST_ORIGIN"               # the span end is no origin
    assert ck(A[0] + 5, A[1], "wf_arms") is None                          # control: other purposes
    assert ck(A[0], A[1], "gate_try") is None
    tok2 = "e" * 64                                                       # a try with no cuts
    g2 = dict(fx.plant_declaration(env["state"], "A", 2, journal=True, child_token=tok2), child_token=tok2)
    assert ck(A[0] - 10, A[0] + 20, g=g2) == "LABEL_BLOCK_PAST_ORIGIN"
    assert ck(A[0] - 10, A[0] + 20, "wf_arms", g=g2) is None


def test_s104a_R12_builder_in_a_gate_try_holds_nothing_at_or_after_the_origin(env, monkeypatch, tmp_path):
    """[owner R12] Builder level (the Step 3 run copy, e2e_build_run_copy.py): in a gate try the
    holdout must end at the label block's end, and no grade row is read into the run copy.
    (a) holdout running past the label end (one draw past the origin, or to the span end):
    refused LABEL_BLOCK_PAST_ORIGIN, nothing written; (b) a label count one past the origin:
    refused by the reservation; (c) the right shape: rc 0, the label block is [T, origin) and
    grade_block_records.json is empty. Kills: dropping the builder's holdout check; reading the
    grade rows in a gate try; dropping the reservation branch."""
    sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))
    data_root = REPO / "data" / f"u4_r12_{os.getpid()}"
    tok = "c" * 64
    origin = A[0] + 20
    gt = fx.plant_declaration(env["state"], "A", 1, journal=True, child_token=tok,
                              cuts=[A[0], origin, A[1]])
    monkeypatch.setenv("WF_GATE_HOOK_CONTEXT", json.dumps({"gate_try": dict(gt, child_token=tok)}))
    T = A[0] - 10                                                        # labels [70, 100)
    try:
        for hold_end in (origin + 1, A[1]):                               # (a)
            b = _builder_fixture(env, tmp_path, T, hold_end=hold_end)
            out = data_root / f"a_{hold_end}"
            rc, e = _run_builder(env, b, origin - T, out, "--gate-try", json.dumps(gt),
                                 "--holdout-end-index", str(hold_end))
            assert rc == 2 and "LABEL_BLOCK_PAST_ORIGIN" in e and not out.exists(), (hold_end, e)
        b = _builder_fixture(env, tmp_path, T, hold_end=origin + 1)       # (b)
        out = data_root / "b"
        rc, e = _run_builder(env, b, origin + 1 - T, out, "--gate-try", json.dumps(gt),
                             "--holdout-end-index", str(origin + 1))
        assert rc == 2 and "LABEL_BLOCK_PAST_ORIGIN" in e and not out.exists(), e
        b = _builder_fixture(env, tmp_path, T, hold_end=origin)           # (c)
        out = data_root / "c"
        rc, e = _run_builder(env, b, origin - T, out, "--gate-try", json.dumps(gt),
                             "--holdout-end-index", str(origin))
        assert rc == 0, e
        rec = json.loads((out / "run_record.json").read_text())
        assert rec["blocks"]["label_block"]["combined_index"] == [T, origin]
        assert json.loads((out / "grade_block_records.json").read_text()) == []
        lab = json.loads((out / "label_block_history.json").read_text())
        assert lab == [r["draw"] for r in env["rows"][T:origin]]          # compared, never printed
    finally:
        import shutil
        shutil.rmtree(data_root, ignore_errors=True)
