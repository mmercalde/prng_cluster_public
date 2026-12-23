"""B149 + B150 round 3b (s499a, 2026-12-20; owner 6:48 PM item 2). Tests only; CPU only; synthetic fixtures under
tmp_path. Each test pins one change of this round so that its mutant has a test that kills it:
  s1  land_defaults structure(b150=True) sets nn_nan_fill aside in the sidecar file only (G2)
  s2  j6's byte freeze names _b150_json_rows when it changes or goes missing (G1)
  s3  j6's new behavioural case alone (byte freeze bypassed) catches a json read that fills an absent target (G1)
  s4  land_defaults b150_additions allows nn_nan_fill in the sidecar file only (G2)
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MPO_FILE = REPO / "meta_prediction_optimizer_anti_overfit.py"
SIDE = "models/reinforcement/best_model.meta.json"
DIAG = "diagnostics_outputs/training_diagnostics.json"
BLOCK = {"policy": "train_mean", "columns": []}


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def t136():
    sys.path.insert(0, str(REPO))
    return _load(REPO / "tests" / "test_b136_step5_all_families_failed.py", "s499a_t136")


@pytest.fixture(scope="module")
def ld():
    return _load(REPO / "tests" / "test_ch14_diag_land_defaults.py", "s499a_land_defaults")


def _run_dir(root, files):
    for rel, obj in files.items():
        p = Path(root) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj))
    return {"dir": Path(root)}


@pytest.mark.parametrize("side_key, diag_key, same", [
    (True, False, True),     # the key in the sidecar: set aside
    (False, True, False),    # the key in another file: counts
    (True, True, False),     # in both: the other file still counts
], ids=["sidecar", "other_file", "both"])
def test_s1_structure_sets_nn_nan_fill_aside_in_the_sidecar_only(ld, tmp_path, side_key, diag_key, same):
    assert ld.B150_SIDECAR_REL == SIDE
    side, diag = {"model_type": "neural_net", "metrics": {"r2": 0.1}}, {"rounds": [1]}
    rb = _run_dir(tmp_path / "b", {SIDE: side, DIAG: diag})
    rn = _run_dir(tmp_path / "n", {SIDE: dict(side, nn_nan_fill=BLOCK) if side_key else side,
                                   DIAG: dict(diag, nn_nan_fill=BLOCK) if diag_key else diag})
    rels = [SIDE, DIAG]
    assert (ld.structure(rb, rels) == ld.structure(rn, rels, b150=True)) is same


_JSON_ROWS_RETURN = "    with open(survivors_file) as f:\n        return json.load(f)\n"


@pytest.mark.parametrize("edit", ["comment", "fill", "removed"])
def test_s2_j6_freeze_names_the_json_rows_helper(t136, edit):
    sp = (REPO / "selfplay_orchestrator.py").read_text()
    mpo = MPO_FILE.read_text()
    assert t136._j6_freeze_problems(sp, mpo) == []
    assert mpo.count(_JSON_ROWS_RETURN) == 1
    if edit == "comment":
        mut = mpo.replace(_JSON_ROWS_RETURN, "    # x\n" + _JSON_ROWS_RETURN)
    elif edit == "fill":
        mut = mpo.replace(_JSON_ROWS_RETURN, "    with open(survivors_file) as f:\n        return json.load(f) or []\n")
    else:
        mut = mpo.replace("def _b150_json_rows(survivors_file):", "def _b150_json_rows_gone(survivors_file):")
    got = t136._j6_freeze_problems(sp, mut)
    assert len(got) == 1 and "_b150_json_rows" in got[0], got
    assert ("(missing)" in got[0]) is (edit == "removed")


def test_s3_j6_behavioural_case_alone_catches_a_json_read_that_fills_the_target(t136, tmp_path, monkeypatch):
    """The files on disk are unchanged (the byte freeze passes); _b150_json_rows is swapped in memory for one that
    fills an absent target with 1.0. Only the new json-path cases of j6 read through it."""
    real = t136.MPO._b150_json_rows

    def filled(path):
        rows = real(path)
        for r in rows:
            if isinstance(r, dict) and isinstance(r.get("features"), dict):
                r["features"].setdefault("holdout_quality", 1.0)
        return rows

    (tmp_path / "ok").mkdir()
    t136.test_j6_selfplay_and_the_loader_keep_their_zero_fill(tmp_path / "ok")   # control
    monkeypatch.setattr(t136.MPO, "_b150_json_rows", filled)
    (tmp_path / "m").mkdir()
    with pytest.raises(AssertionError, match="differ from selfplay"):
        t136.test_j6_selfplay_and_the_loader_keep_their_zero_fill(tmp_path / "m")


@pytest.mark.parametrize("where", ["moved_to_other_file", "also_in_other_file"])
def test_s4_b150_additions_allows_the_key_in_the_sidecar_only(ld, tmp_path, where):
    """b150_additions alone (structure not consulted): the key in another NN JSON file is refused, whether or not
    the sidecar has it too; in the sidecar only, it passes."""
    side, diag = {"model_type": "neural_net", "metrics": {"r2": 0.1}}, {"rounds": [1]}
    rb = _run_dir(tmp_path / "b", {SIDE: side, DIAG: diag})
    good = _run_dir(tmp_path / "g", {SIDE: dict(side, nn_nan_fill=BLOCK), DIAG: diag})
    bad = _run_dir(tmp_path / "n", {SIDE: dict(side, nn_nan_fill=BLOCK) if where.startswith("also") else side,
                                    DIAG: dict(diag, nn_nan_fill=BLOCK)})
    for run in (good, bad):
        (run["dir"] / "shim").mkdir()
        (run["dir"] / "shim" / "calls.jsonl").write_text(json.dumps(
            {"argv": ["python3", "train_single_trial.py", "--model-type", "neural_net", "--nan-fill", "train_mean"]})
            + "\n")
    assert ld.b150_additions("neural_net", rb, good)[0]
    ok, det = ld.b150_additions("neural_net", rb, bad)
    assert not ok and DIAG in det, det
