"""tests/test_walk_forward_gate_s99f3.py - s99f3 integration fixes in agents/walk_forward_gate.py
(item 7 Lane 1, READY_ITEM7_FIX_20261204.md):

- P-3b, U2 side: U2's incumbent_settings reads active.json only through U3's checked reader, so a
  hand-written (unbound) active.json is refused before a try is declared and spent.
- R-9 / F-3: the wf hook alias search_input_horizon refuses a horizon whose trial-table
  cross-check disagrees with its authority (it used to return the integer unchecked).

G18 (INSUFFICIENT reachable with declared abstention) is covered by the blind suite's
test_G18_n_min_insufficient.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

from agents import walk_forward_gate as WG            # noqa: E402
from agents import walk_forward_gate_io as GIO        # noqa: E402
from utils import search_horizon as HZ                # noqa: E402

BASE_TMP = os.environ.get("U3_TEST_TMP", "/var/tmp")
DEFAULTS = {"step2_apply": "off", "step2_config": None}


@pytest.fixture()
def base():
    b = Path(tempfile.mkdtemp(prefix="s99f3_", dir=BASE_TMP))
    yield b
    shutil.rmtree(b, ignore_errors=True)


def _paths(base):
    repo = base / "repo"
    repo.mkdir()
    cfg = {"state_root": str(base / "gate_state"), "incumbent_defaults": dict(DEFAULTS)}
    paths = GIO.gate_paths(cfg, repo)
    Path(paths.active).parent.mkdir(parents=True, exist_ok=True)
    return cfg, paths


def test_incumbent_without_active_is_the_config_defaults(base):
    cfg, paths = _paths(base)
    inc = WG.incumbent_settings(paths, cfg)
    assert inc["source"] == "incumbent_defaults" and inc["settings"] == DEFAULTS


def test_hand_written_active_json_is_not_declared_as_incumbent(base):
    cfg, paths = _paths(base)
    GIO.atomic_write_json(paths.active, {"schema": GIO.SCHEMA_ACTIVE, "generation": 3,
                                         "settings": {"step2_apply": "on", "step2_config": None}})
    with pytest.raises(WG.TryRefused) as ei:
        WG.incumbent_settings(paths, cfg)
    assert ei.value.reason == "INCUMBENT_UNREADABLE"
    assert "ACTIVE_UNBOUND" in str(ei.value)


def _horizon_env(base, monkeypatch, agrees):
    npz = base / "survivors.npz"
    npz.write_bytes(b"npz-bytes")
    ds = base / "dataset.json"
    ds.write_bytes(b"[]")
    gen = base / "gen"
    gen.mkdir()
    # [s104a owner F5] the generation is the NPZ's own (artifact_sha256 = the NPZ's sha256)
    (gen / "provenance.json").write_text(json.dumps({"artifact_sha256": GIO.sha256_file(npz)}))
    cfg = {"consumer": {"survivor_generation_dir": str(gen), "survivor_npz": str(npz)},
           "horizon_source": "search_bounds", "wf": {"base_args": ["--dataset", str(ds)]}}
    monkeypatch.setattr(WG, "_hook_context", lambda: {"config_path": str(base / "cfg.json")})
    monkeypatch.setattr(WG, "load_gate_config", lambda p: cfg)
    rec = {"horizon_exclusive": 5, "source": "search_bounds",
           "cross_check": {"agrees": agrees, "trial_table": 9, "disagreeing_generations": ["g1"]}}
    fake = SimpleNamespace(horizon_exclusive=lambda *a, **k: dict(rec),
                           require_agreement=HZ.require_agreement,
                           # [s104a owner F5] the stub config stands in for the committed one
                           require_committed_reservation=lambda p: {})
    monkeypatch.setattr(WG, "_unit", lambda modname, unit: fake)
    return npz, ds


def test_alias_refuses_a_disagreeing_cross_check(base, monkeypatch):
    npz, ds = _horizon_env(base, monkeypatch, agrees=False)
    with pytest.raises(HZ.HorizonError) as ei:
        WG.search_input_horizon(npz, GIO.sha256_file(npz), GIO.sha256_file(ds))
    assert "HORIZON_CROSS_CHECK_DISAGREES" in str(ei.value)


def test_alias_control_agreeing_cross_check_returns_the_horizon(base, monkeypatch):
    npz, ds = _horizon_env(base, monkeypatch, agrees=True)
    assert WG.search_input_horizon(npz, GIO.sha256_file(npz), GIO.sha256_file(ds)) == 5


# ------------------------------------------------------- builder reads the gate's own config
# [s99f3] Inside a gate try the run-copy builder must read the reservation of the gate config the
# gate's hook checked under (--gate-config, passed by the walk-forward driver), not the default.
def _builder_env(tmp_path, monkeypatch):
    import contextlib
    import io
    import json as _json
    sys.path.insert(0, str(TREE / "scripts" / "diagnostics"))
    sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u4"))
    import numpy as np
    import e2e_step3_selftest as st3
    import u4_fixtures as fx
    import utils.gate_reservation as gr
    n = 200
    rows = fx.make_rows(n)
    ds = tmp_path / "daily3.json"
    s = fx.write_rows(ds, rows)
    default = fx.make_config(tmp_path / "default_gate.json", rows, s,
                             fx.default_slices((80, 120), (120, 160), rows),
                             state_root=tmp_path / "gate_state")
    other = fx.make_config(tmp_path / "other_gate.json", rows, s,
                           fx.default_slices((40, 80), (80, 120), rows),
                           state_root=tmp_path / "gate_state")
    monkeypatch.setattr(gr, "default_config_path", lambda: default)
    gr._BINDING_CACHE.clear()
    rng = np.random.default_rng(7)
    cols = {k: rng.uniform(0, 1, 50) for k, _ in st3.CONTRACT}
    cols["seeds"] = rng.choice(2**32 - 1, size=50, replace=False)
    npz = tmp_path / "survivors.npz"
    np.savez(npz, **{k: np.asarray(cols[k]).astype(t) for k, t in st3.CONTRACT})
    draws = [r["draw"] for r in rows]
    (tmp_path / "train.json").write_text(_json.dumps(draws[:40]))
    (tmp_path / "hold.json").write_text(_json.dumps(draws[40:]))
    import e2e_build_run_copy as bl

    def run(extra):
        out = TREE / "data" / f"s99f3_gate_config_{os.getpid()}"
        shutil.rmtree(out, ignore_errors=True)
        argv = ["--npz", str(npz), "--generation-digest", GIO.sha256_file(npz),
                "--train-history", str(tmp_path / "train.json"),
                "--holdout-history", str(tmp_path / "hold.json"), "--dataset", str(ds),
                "--label-start", "0", "--label-count", "40", "--grade-sessions", "all",
                "--out-dir", str(out)] + extra
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                try:
                    rc = bl.main(argv)
                except SystemExit as e:
                    rc = e.code
        finally:
            shutil.rmtree(out, ignore_errors=True)
        return rc, err.getvalue()
    return run, other


def test_builder_reads_reservation_of_gate_config(tmp_path, monkeypatch):
    (TREE / "data").mkdir(exist_ok=True)
    run, other = _builder_env(tmp_path, monkeypatch)
    rc, _ = run([])                                   # control: labels [40, 80) clean by default
    assert rc == 0
    # [s101x X1-3] a named gate config may not change the reservation: one whose slices differ
    # from the committed (default) ones refuses; a copy that changes no reservation field builds
    rc, err = run(["--gate-config", str(other)])      # [40, 80) is the active slice there
    assert rc != 0 and "RESERVATION_INVALID" in err, err[-600:]
    import json as _json
    same = tmp_path / "same_reservation_gate.json"
    same.write_text(_json.dumps(dict(_json.loads(other.with_name("default_gate.json").read_text()),
                                     description="a hook config copy")))
    rc, err = run(["--gate-config", str(same)])
    assert rc == 0, err[-600:]
