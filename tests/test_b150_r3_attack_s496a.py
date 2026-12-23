"""B149 + B150 round 3 attack (s496a, 2026-12-20). Tests only; CPU only; synthetic fixtures under tmp_path.

Targets the round-3 amendments (owner 2026-12-20 3:48 PM item 2):
  A  j6's amended byte freeze (tests/test_b136_step5_all_families_failed.py) and its behavioural half
  B  selfplay output unchanged for a NaN-token input (tests/test_b150_selfplay_nan_token_s492a.py), one more input
  C  land_defaults' B150 allowance (tests/test_ch14_diag_land_defaults.py: b150_strip, b150_additions, structure)
  D  B150 (ii) on both read paths, on this tree

Tests marked xfail(strict=True) assert the property the attack found missing (GAP G1, G2 in ATTACK_s496a.md).
They pass (go XPASS -> red) once the gap is closed, so the mark must then be removed.
Round 3b (s499a, owner 2026-12-20 6:48 PM item 2) closed G1 and G2: test_a3 and test_c5 carry no xfail mark now.
"""
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
MPO_FILE = REPO / "meta_prediction_optimizer_anti_overfit.py"
LOADER = "load_survivors_with_features"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def t136():
    sys.path.insert(0, str(REPO))
    return _load(REPO / "tests" / "test_b136_step5_all_families_failed.py", "s496a_t136")


@pytest.fixture(scope="module")
def ld():
    return _load(REPO / "tests" / "test_ch14_diag_land_defaults.py", "s496a_land_defaults")


def _base_body(t136):
    text = subprocess.run(["git", "-C", str(REPO), "show", f"{t136.BASE_REV}:meta_prediction_optimizer_anti_overfit.py"],
                          capture_output=True, check=True, text=True).stdout
    return t136._func_src(text, LOADER)


def _j6_freeze_passes(t136, mpo_text):
    """j6's byte freeze on the given MPO text (selfplay as on disk), exactly as j6 computes it: since round 3b
    (G1) j6's own _j6_freeze_problems, which covers the loader body and _b150_json_rows."""
    return not t136._j6_freeze_problems((REPO / "selfplay_orchestrator.py").read_text(), mpo_text)


def _mutate(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


# ------------------------------------------------------------------------------------------------ A: j6 freeze
def test_a0_j6_freeze_passes_on_this_tree_and_refuses_the_c832b4f_loader(t136):
    here = MPO_FILE.read_text()
    assert _j6_freeze_passes(t136, here)
    # READY_s492a Limits A2: the B150 lines are required, not only allowed
    assert _base_body(t136) != t136._j6_apply_b150_edits(_base_body(t136))


_IN_FALLBACK = "            X_list = y_list = seeds = None   # the partial ijson rows are freed before the second read\n"
_OUT_FALLBACK = "                y_list.append(0.0)\n        \n        X = np.array(X_list, dtype=np.float32)\n"

J6_LINE_EDITS = {
    # one extra line inside the B150 fallback lines
    "extra_in_fallback": (_IN_FALLBACK, _IN_FALLBACK + "            data = None\n"),
    # one line missing inside the B150 fallback lines
    "missing_in_fallback": (_IN_FALLBACK, ""),
    # the fallback catches a wider exception (one token inside an allowed line)
    "wider_except_in_fallback": ("        except (ValueError, ijson.JSONError):\n            # [B150 r2 (ii)]",
                                 "        except Exception:\n            # [B150 r2 (ii)]"),
    # one extra line outside the fallback (json-path rows)
    "extra_outside": (_OUT_FALLBACK, "                y_list.append(0.0)\n        y_list = y_list\n"
                                     "        \n        X = np.array(X_list, dtype=np.float32)\n"),
    # one line missing outside the fallback (y metadata warning)
    "missing_outside": ('        y_metadata["warnings"].append("target_range_narrow")\n', "        pass\n"),
    # the json-path zero-fill of an absent target (outside the fallback)
    "json_zero_fill_outside": (_OUT_FALLBACK, _OUT_FALLBACK.replace("append(0.0)", "append(1.0)")),
}


@pytest.mark.parametrize("edit", sorted(J6_LINE_EDITS))
def test_a1_j6_freeze_catches_one_line_added_missing_or_changed_inside_and_outside_the_fallback(t136, edit):
    old, new = J6_LINE_EDITS[edit]
    mut = _mutate(MPO_FILE.read_text(), old, new)
    assert t136._func_src(mut, LOADER) != t136._func_src(MPO_FILE.read_text(), LOADER)   # the edit hits the body
    assert not _j6_freeze_passes(t136, mut), f"j6 byte freeze missed edit {edit}"


_JSON_ROWS_OLD = "    with open(survivors_file) as f:\n        return json.load(f)\n"
_JSON_ROWS_FILL_1 = ("    with open(survivors_file) as f:\n        _r = json.load(f)\n"
                     "    for _i in _r:\n"
                     "        if isinstance(_i, dict) and isinstance(_i.get('features'), dict):\n"
                     "            _i['features'].setdefault('holdout_quality', 1.0)\n"
                     "    return _r\n")


def _mutant_json_rows_text():
    return _mutate(MPO_FILE.read_text(), _JSON_ROWS_OLD, _JSON_ROWS_FILL_1)


def _no_ijson(monkeypatch):
    monkeypatch.setitem(sys.modules, "ijson", None)


def test_a2_the_json_rows_mutant_is_not_equivalent_it_breaks_the_zero_fill_on_both_paths(t136, tmp_path, monkeypatch):
    """GAP G1, part 1: _b150_json_rows (outside the loader body) fills an absent target with 1.0. On the no-ijson
    path, and on the ijson path for any file with a NaN token, the Step 5 loader then no longer zero-fills, so it
    disagrees with selfplay's survivors_to_xy_step5 (which j6 says it mirrors)."""
    import selfplay_orchestrator as so
    mut_path = tmp_path / "mpo_mut.py"
    mut_path.write_text(_mutant_json_rows_text())
    M = _load(mut_path, "s496a_mpo_json_rows_mut")
    rows = json.loads(t136._rows_j(20, absent={3, 7}))
    f = tmp_path / "s.json"
    f.write_text(json.dumps(rows))
    _, ys, _ = so.survivors_to_xy_step5(rows)
    # ijson path, no NaN token: the mutant is not reached; j6's behavioural half uses only this path
    _, y, _, _ = M.load_survivors_with_features(str(f))
    assert y[3] == 0.0 and np.array_equal(y, ys)
    # ijson path, one NaN token in a feature: the fallback reads through the mutant
    rows_nan = json.loads(json.dumps(rows))
    rows_nan[0]["features"]["f1"] = float("nan")
    fn = tmp_path / "s_nan.json"
    fn.write_text(json.dumps(rows_nan))
    assert "NaN" in fn.read_text()
    _, y2, _, _ = M.load_survivors_with_features(str(fn))
    assert y2[3] == 1.0 and y2[7] == 1.0
    # no-ijson path, no NaN token
    _no_ijson(monkeypatch)
    _, y3, _, _ = M.load_survivors_with_features(str(f))
    assert y3[3] == 1.0 and not np.array_equal(y3, ys)


def test_a3_j6_freeze_refuses_a_changed_json_rows_helper(t136):
    """GAP G1, part 2: the c832b4f loader read the json path inline ('json.load(f)', frozen by j6). B150 moved that
    read into _b150_json_rows, which j6 does not freeze. The desired property: j6's byte check refuses the A2
    mutant. At round 3 it passed it (and the behavioural half passed too: it read through ijson with no NaN token).
    Round 3b: j6 freezes _b150_json_rows (J6_B150_JSON_ROWS_SRC), so this holds."""
    assert not _j6_freeze_passes(t136, _mutant_json_rows_text())


def test_a4_j6_behavioural_half_fails_when_selfplay_or_the_loader_zero_fill_changes(t136, tmp_path, monkeypatch):
    """The byte freeze is bypassed (the files on disk are unchanged; the functions are swapped in memory), so only
    j6's behavioural half can catch these."""
    import selfplay_orchestrator as so
    src = (REPO / "selfplay_orchestrator.py").read_text()
    fsrc = t136._func_src(src, "survivors_to_xy_step5")
    ns = dict(vars(so))
    exec(compile(_mutate(fsrc, "            y_list.append(0.0)\n", "            y_list.append(1.0)\n"), "m", "exec"), ns)
    monkeypatch.setattr(so, "survivors_to_xy_step5", ns["survivors_to_xy_step5"])
    with pytest.raises(AssertionError):
        t136.test_j6_selfplay_and_the_loader_keep_their_zero_fill(tmp_path)
    monkeypatch.undo()
    (tmp_path / "ok").mkdir()
    t136.test_j6_selfplay_and_the_loader_keep_their_zero_fill(tmp_path / "ok")   # control: unmutated, passes
    # the loader's ijson-path fill, swapped in memory
    lsrc = t136._func_src(MPO_FILE.read_text(), LOADER)
    ns2 = dict(vars(t136.MPO))
    exec(compile(_mutate(lsrc, "                            y_list.append(0.0)\n",
                         "                            y_list.append(1.0)\n"), "m2", "exec"), ns2)
    monkeypatch.setattr(t136.MPO, LOADER, ns2[LOADER])
    (tmp_path / "m2").mkdir()
    with pytest.raises(AssertionError):
        t136.test_j6_selfplay_and_the_loader_keep_their_zero_fill(tmp_path / "m2")


# ------------------------------------------------------------------------- B: selfplay, NaN in a column it keeps
ROWS_KEPT_NAN = """[
{"seed": 1, "score": 0.4, "features": {"a": NaN, "b": 0.5, "c": 3.0, "score": 0.1, "holdout_quality": 0.25}},
{"seed": 2, "score": 0.1, "features": {"a": 0.7, "b": Infinity, "c": -1.0, "score": 0.2, "holdout_quality": 0.5}},
{"seed": 3, "score": 0.2, "features": {"a": 0.5, "b": -0.5, "c": -Infinity, "score": 0.3}},
{"seed": 4, "score": 0.3, "features": {"a": 2.5, "b": 1.0, "score": 0.4, "holdout_quality": 0.75}}
]
"""


def test_b1_selfplay_unchanged_when_the_nan_token_is_in_a_column_step5_keeps(tmp_path, monkeypatch):
    """s492a's file puts every NaN/Infinity of the 'step5' profile in the excluded 'score' column, so under 'step5'
    no non-finite cell reaches X. Here they sit in kept columns a, b, c: X holds them under both profiles. BASE is
    this attack's base c88358f (no B150 code), the same probe."""
    sp = _load(REPO / "tests" / "test_b150_selfplay_nan_token_s492a.py", "s496a_sp")
    monkeypatch.setattr(sp, "BASE_SHA", "c88358f52de82ca37f4fb6053cee16519f50e5ee")
    src = tmp_path / "survivors_kept_nan.json"
    src.write_text(ROWS_KEPT_NAN)
    base_out = sp._run(sp._tree(tmp_path), tmp_path, "base", src)
    new_out = sp._run(REPO, tmp_path, "new", src)
    rec = json.loads(new_out.read_text())
    for prof in ("selfplay", "step5"):
        assert rec[prof]["X_nan"] >= 1 and rec[prof]["X_inf"] >= 2, (prof, rec[prof])
        nn = rec[prof]["train"]["neural_net"]
        assert nn["success"] is False and "Non-finite" in nn["error"], (prof, nn)
    assert "a" in rec["step5"]["names"] and "b" in rec["step5"]["names"]
    assert base_out.read_bytes() == new_out.read_bytes(), "selfplay output differs from c88358f, NaN in a kept column"


# ------------------------------------------------------------------------------------- C: land_defaults allowance
NN_CALL = ["python3", "train_single_trial.py", "--model-type", "neural_net", "--params", '{"epochs": 3}']


@pytest.mark.parametrize("call, fam, ok", [
    (NN_CALL + ["--nan-fill", "train_mean"], "neural_net", True),
    (NN_CALL[:2] + ["--nan-fill", "train_mean"] + NN_CALL[2:], "neural_net", True),        # any position
    (NN_CALL + ["--nan-fill", "median"], "neural_net", False),                            # another fill value
    (NN_CALL + ["--nan-fill=train_mean"], "neural_net", False),                           # one-token form
    (NN_CALL + ["--nan-fill", "train_mean"] * 2, "neural_net", False),                    # twice
    (NN_CALL + ["--nan-fill", "--x", "train_mean"], "neural_net", False),                 # not adjacent
    (NN_CALL + ["--nn-nan-fill", "train_mean"], "neural_net", False),                     # renamed flag
    (NN_CALL, "neural_net", False),                                                       # absent
    (["python3", "x.py", "--nan-fill", "train_mean"], "lightgbm", False),                 # on a tree
    (["python3", "x.py", "--fill", "train_mean"], "catboost", False),                     # the value alone, tree
], ids=["pair", "pair_mid", "median", "one_token", "twice", "split", "renamed", "absent", "tree_pair", "tree_value"])
def test_c1_b150_strip_allows_exactly_the_pair(ld, call, fam, ok):
    assert ld.b150_strip(fam, [call])[1] is ok


def test_c2_child_argv_match_b150_refuses_an_added_default_next_to_the_pair(ld):
    cb = [NN_CALL, NN_CALL]
    good = [c + ["--nan-fill", "train_mean"] for c in cb]
    assert ld.child_argv_match_b150("neural_net", cb, good)[0]
    added = [c + ["--nan-fill", "train_mean", "--nn-nan-fill-warn-fraction", "0.5"] for c in cb]
    assert not ld.child_argv_match_b150("neural_net", cb, added)[0]


def _run_dir(root, files):
    d = Path(root)
    for rel, obj in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj))
    return {"dir": d}


SIDE = "models/reinforcement/best_model.meta.json"
DIAG = "diagnostics_outputs/training_diagnostics.json"


def _pair_runs(tmp_path, side_new, diag_new, fam="neural_net"):
    rb = _run_dir(tmp_path / "b", {SIDE: {"model_type": fam, "metrics": {"r2": 0.1}}, DIAG: {"rounds": [1]}})
    rn = _run_dir(tmp_path / "n", {SIDE: side_new, DIAG: diag_new})
    calls = tmp_path / "n" / "shim"
    calls.mkdir()
    (calls / "calls.jsonl").write_text(json.dumps({"argv": NN_CALL + ["--nan-fill", "train_mean"]}) + "\n")
    return rb, rn


BASE_SIDE = {"model_type": "neural_net", "metrics": {"r2": 0.1}}
BLOCK = {"policy": "train_mean", "columns": []}


@pytest.mark.parametrize("side_new, ok", [
    (dict(BASE_SIDE, nn_nan_fill=BLOCK), True),
    (dict(BASE_SIDE, nn_nan_fills=BLOCK), False),                                 # renamed key
    (dict(BASE_SIDE, nn_nan_fill=BLOCK, nn_nan_fill_extra=1), False),             # a third key
    (BASE_SIDE, False),                                                           # key absent
    ({"model_type": "neural_net", "nn_nan_fill": BLOCK}, False),                  # a base key removed
], ids=["exact", "renamed", "extra", "absent", "removed"])
def test_c3_b150_additions_refuses_neighbours(ld, tmp_path, side_new, ok):
    rb, rn = _pair_runs(tmp_path, side_new, {"rounds": [1]})
    assert ld.b150_additions("neural_net", rb, rn)[0] is ok


def test_c4_b150_additions_refuses_the_key_on_a_tree(ld, tmp_path):
    rb, rn = _pair_runs(tmp_path, dict(BASE_SIDE, nn_nan_fill=BLOCK), {"rounds": [1]}, fam="lightgbm")
    (tmp_path / "n" / "shim" / "calls.jsonl").write_text(json.dumps({"argv": ["python3", "x.py"]}) + "\n")
    assert not ld.b150_additions("lightgbm", rb, rn)[0]


@pytest.mark.parametrize("where", ["moved_to_diag", "also_in_diag"])
def test_c5_nn_nan_fill_is_allowed_in_the_sidecar_only(ld, tmp_path, where):
    side = BASE_SIDE if where == "moved_to_diag" else dict(BASE_SIDE, nn_nan_fill=BLOCK)
    rb, rn = _pair_runs(tmp_path, side, {"rounds": [1], "nn_nan_fill": BLOCK})
    rels = [SIDE, DIAG]
    same_structure = ld.structure(rb, rels) == ld.structure(rn, rels, b150=True)
    assert not (ld.b150_additions("neural_net", rb, rn)[0] and same_structure)


def test_c6_structure_b150_sets_aside_only_the_top_level_key(ld, tmp_path):
    rb, _ = _pair_runs(tmp_path, BASE_SIDE, {"rounds": [1]})
    rels = [SIDE]
    for side, same in [(dict(BASE_SIDE, nn_nan_fill={"any": {"thing": 1}}), True),     # subtree content not compared
                       (dict(BASE_SIDE, nn_nan_fill_x=1), False),
                       (dict(BASE_SIDE, metrics={"r2": 0.1, "nn_nan_fill": 1}), False)]:   # nested key not set aside
        rn = _run_dir(tmp_path / ("n_" + str(len(json.dumps(side)))), {SIDE: side})
        assert (ld.structure(rb, rels) == ld.structure(rn, rels, b150=True)) is same, side


# ------------------------------------------------------------------------------------- D: B150 (ii) on this tree
D_ROWS = ('[{"seed": 1, "features": {"f1": NaN, "f2": 0.5, "holdout_quality": 0.3}},'
          ' {"seed": 2, "features": {"f1": 0.2, "f2": Infinity, "holdout_quality": 0.6}},'
          ' {"seed": 3, "features": {"f1": 0.4, "f2": -Infinity, "holdout_quality": 0.1}},'
          ' {"seed": 4, "features": {"f1": 0.9, "f2": 0.1}}]')


def _read_all(M, step2, path):
    X, y, schema, _ = M.load_survivors_with_features(str(path))
    sch = M.get_feature_schema_from_data(str(path))
    rows = list(step2.iter_rows(str(path)))
    return X, y, schema["feature_names"], sch["feature_names"], json.dumps(rows, sort_keys=True)


def test_d1_nan_and_infinity_outside_the_target_read_the_same_on_both_paths(t136, tmp_path, monkeypatch):
    from utils import step2_config as step2
    f = tmp_path / "s.json"
    f.write_text(D_ROWS)
    M = t136.MPO
    a = _read_all(M, step2, f)
    _no_ijson(monkeypatch)
    b = _read_all(M, step2, f)
    assert np.array_equal(a[0], b[0], equal_nan=True) and np.array_equal(a[1], b[1])
    assert a[2:] == b[2:]
    assert np.isnan(a[0]).sum() == 1 and np.isinf(a[0]).sum() == 2 and a[1][3] == 0.0


def _nonvacuity_gate_block():
    """The real non-vacuity gate lines of main() (test_ch14_diag_land_defaults.py), cut from the file, not copied."""
    import textwrap
    src = (REPO / "tests" / "test_ch14_diag_land_defaults.py").read_text().splitlines(True)
    i = next(k for k, l in enumerate(src) if l.strip().startswith('cf, cf_ok, cf_det = b150_strip(fam, child_calls('))
    j = next(k for k in range(i, len(src)) if "(B150 pair removed first: {cf_det})" in src[k])
    return textwrap.dedent("".join(src[i:j + 1]))


@pytest.mark.parametrize("full, ok", [
    ([NN_CALL + ["--nan-fill", "train_mean", "--diagnostics-level", "full"]] * 2, True),   # full adds its own flags
    ([NN_CALL + ["--nan-fill", "train_mean"]] * 2, False),                                 # the target removed
    ([NN_CALL + ["--diagnostics-level", "full"]] * 2, False),                              # the pair missing
    ([NN_CALL + ["--nan-fill", "median", "--diagnostics-level", "full"]] * 2, False),      # another fill value
], ids=["full_adds_flags", "full_adds_only_the_pair", "pair_missing", "median"])
def test_c7_the_real_nonvacuity_gate_fails_when_its_target_is_removed(ld, full, ok):
    seen = []
    ns = dict(vars(ld), fam="neural_net", cb=[NN_CALL, NN_CALL], R={"new_full": "x"},
              child_calls=lambda run: [list(c) for c in full],
              gate=lambda name, ok_, detail="": seen.append((name, bool(ok_))))
    exec(compile(_nonvacuity_gate_block(), "nonvacuity", "exec"), ns)
    assert seen == [("LAND.neural_net.nonvacuity_full_changes_child_argv", ok)], seen
