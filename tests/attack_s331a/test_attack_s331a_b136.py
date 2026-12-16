"""Attack s331a on package_s324a (B136 small round). Function-level only: no family runs, no GPU.

Tests named test_break_* fail on package_s324a on purpose: each is a gap against the owner rulings of 2026-12-12
(09:38 "any row missing the target exits 1 naming field and count"; 10:27 null counts as missing; 13:57 item 6
non-object rows count as missing and exit 1). Tests named test_record_* pin behaviour as found (pass today).
Nothing here measures hit rate.

[s337a, held round d2] The three breaks are built (owner 2026-12-12 16:24 items 4, 5; 2026-12-13 question card) and
are records now: test_record_s337a_break1/2/3 (same inputs, assertions tightened to the exact parts). Two s331a
records pinned behaviour the rulings change, and are updated with a note: a NaN target on the ijson path is now named
as a NaN/Infinity part (was "cannot be read as JSON"), and a non-number target is now refused (was passed).
"""
import json
import os
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import meta_prediction_optimizer_anti_overfit as mpo  # noqa: E402

FIELD = "holdout_quality"


def _row(i, value=0.5, where="features"):
    r = {"seed": i, "features": {"f1": 0.1 * i, "f2": 1.0}}
    if where == "features":
        r["features"][FIELD] = value
    elif where == "top":
        r[FIELD] = value
    return r


def _write(tmp_path, items, name="survivors_with_scores.json"):
    p = tmp_path / name
    p.write_text("[" + ",".join(x if isinstance(x, str) else json.dumps(x) for x in items) + "]")
    return str(p)


@pytest.fixture
def no_ijson(monkeypatch):
    """The check's json.load fallback (taken when ijson is not installed; ijson is in no tracked requirements file)."""
    monkeypatch.setitem(sys.modules, "ijson", None)


# ---------------------------------------------------------------------------------------------------- breaks

def test_record_s337a_break1_missing_count_named_with_later_bad_features_row(tmp_path):
    """10 rows lack the target, then one row has 'features': 5. Exit is 1 (good), but the message names only the
    bad 'features' row: the scan stops there (_b136_input_fault `_see` returns False), so the field and the count of
    rows lacking the target are never reported. Ruling 09:38 asks for field and count."""
    items = [_row(i, where="none") if i < 10 else _row(i) for i in range(60)]
    items.append({"seed": 60, "features": 5})
    msg = mpo._b136_input_fault(_write(tmp_path, items), 0.2)
    assert msg is not None
    assert FIELD in msg and re.search(r"\b10\b", msg), msg
    assert "survivor row 60 has 'features' of type int" in msg and "missing from 10 of the 61 survivor rows (10 absent)" in msg


def test_record_s337a_break2_nan_target_refused_on_the_no_ijson_path(tmp_path, no_ijson):
    """Python's json.load reads a bare NaN; the check then sees a float, not None, so the row counts as 'ok'.
    The loader turns it into a NaN label, the same thing a null becomes. With ijson (yajl2_c on VM101) the file is
    refused as unreadable JSON, exit 1 -- so the two paths differ. Null counts as missing (owner 10:27); NaN does not."""
    items = [_row(i) for i in range(20)] + ['{"seed": 20, "features": {"f1": 1, "f2": 1, "%s": NaN}}' % FIELD]
    msg = mpo._b136_input_fault(_write(tmp_path, items), 0.2)
    assert msg is not None, "a NaN target row passed the B136 check on the json.load path"
    assert "missing from 1 of the 21 survivor rows (0 absent, 1 NaN/Infinity)" in msg, msg


def test_record_s337a_break3_infinity_target_refused_on_the_no_ijson_path(tmp_path, no_ijson):
    items = [_row(i) for i in range(20)] + ['{"seed": 20, "features": {"f1": 1, "f2": 1, "%s": Infinity}}' % FIELD]
    msg = mpo._b136_input_fault(_write(tmp_path, items), 0.2)
    assert msg is not None, "an Infinity target row passed the B136 check on the json.load path"
    assert "missing from 1 of the 21 survivor rows (0 absent, 1 NaN/Infinity)" in msg, msg


# ---------------------------------------------------------------------------------------------------- records

def test_record_nan_target_named_with_ijson(tmp_path):
    """[s337a] was test_record_nan_target_refused_as_unreadable_with_ijson ("cannot be read as JSON"). Owner
    2026-12-13: parse NaN-tolerant, so the message names the field and the count on both read paths."""
    pytest.importorskip("ijson")
    items = [_row(i) for i in range(20)] + ['{"seed": 20, "features": {"f1": 1, "%s": NaN}}' % FIELD]
    msg = mpo._b136_input_fault(_write(tmp_path, items), 0.2)
    assert msg is not None and "cannot be read as JSON" not in msg
    assert "missing from 1 of the 21 survivor rows (0 absent, 1 NaN/Infinity)" in msg, msg


@pytest.mark.parametrize("value", ["0.5", True, False, {}, [0.5]])
def test_record_non_numeric_target_refused(tmp_path, value):
    """[s337a] was test_record_non_numeric_target_passes_the_check. Owner 2026-12-12 16:24 item 5: a target that is
    not a number (string, true/false, list) exits 1; its own part, "N not a number" (owner 2026-12-13)."""
    items = [_row(i) for i in range(20)] + [_row(20, value=value)]
    msg = mpo._b136_input_fault(_write(tmp_path, items), 0.2)
    assert msg is not None and "missing from 1 of the 21 survivor rows (0 absent, 1 not a number)" in msg, msg


@pytest.mark.parametrize("n_absent,n_null,n_nonobj", [(3, 2, 1), (0, 0, 1), (1, 0, 0), (0, 4, 0), (99, 0, 0)])
def test_record_count_and_parts_exact(tmp_path, n_absent, n_null, n_nonobj):
    items = [_row(i) for i in range(100 - n_absent - n_null)]
    items += [_row(i, where="none") for i in range(n_absent)]
    items += [_row(i, value=None) for i in range(n_null)]
    items += ["7"] * n_nonobj
    total = len(items)
    msg = mpo._b136_input_fault(_write(tmp_path, items), 0.2)
    lacking = n_absent + n_null + n_nonobj
    assert f"missing from {lacking} of the {total} survivor rows" in msg, msg
    assert f"{n_absent} absent" in msg
    assert (f"{n_null} null" in msg) == bool(n_null)
    assert (f"{n_nonobj} not a JSON object" in msg) == bool(n_nonobj)


@pytest.mark.parametrize("item", ["null", "[]", "\"x\"", "[{\"features\": {\"%s\": 0.5}}]" % FIELD])
def test_record_non_object_rows_counted(tmp_path, item):
    items = [_row(i) for i in range(10)] + [item]
    msg = mpo._b136_input_fault(_write(tmp_path, items), 0.2)
    assert "missing from 1 of the 11 survivor rows (0 absent, 1 not a JSON object)" in msg, msg


def test_record_null_in_features_beats_top_level_value(tmp_path):
    items = [_row(i) for i in range(10)] + [{"seed": 10, "features": {"f1": 1, FIELD: None}, FIELD: 0.3}]
    assert "1 null" in mpo._b136_input_fault(_write(tmp_path, items), 0.2)


def test_record_duplicate_key_last_wins_as_in_loader(tmp_path):
    items = [_row(i) for i in range(10)] + ['{"seed": 10, "features": {"f1": 1, "%s": null, "%s": 0.4}}' % (FIELD, FIELD)]
    assert mpo._b136_input_fault(_write(tmp_path, items), 0.2) is None


@pytest.mark.parametrize("rows,th,refused", [(5, 0.1, False), (5, 0.19, False), (6, 0.1, True), (6, 0.16, True),
                                            (6, 0.167, False), (4, 0.2, False), (10, 0.09, True), (10, 0.1, False)])
def test_record_empty_split_boundary(tmp_path, rows, th, refused):
    """5 rows, any value under 0.2: an empty test split that is not refused (stated limit L, READY_s324a section 1
    change 3). 6 rows: refused below 1/6."""
    msg = mpo._b136_input_fault(_write(tmp_path, [_row(i) for i in range(rows)]), th)
    assert (msg is not None and "empty test split" in msg) == refused, msg


@pytest.mark.parametrize("th", [float("nan"), float("inf"), "0.2", "abc", None, -0.0])
def test_record_odd_test_holdout_values(tmp_path, th):
    msg = mpo._b136_input_fault(_write(tmp_path, [_row(i) for i in range(20)]), th)
    if th == "0.2":
        assert msg is None
    else:
        assert msg is not None and "outside (0, 1)" in msg


def test_record_both_paths_agree_on_ordinary_mixtures(tmp_path, monkeypatch):
    pytest.importorskip("ijson")
    items = [_row(i) for i in range(30)] + [_row(30, where="none"), _row(31, value=None), "7", _row(32, where="top")]
    p = _write(tmp_path, items)
    a = mpo._b136_input_fault(p, 0.2)
    monkeypatch.setitem(sys.modules, "ijson", None)
    b = mpo._b136_input_fault(p, 0.2)
    assert a == b and "missing from 3 of the 34" in a
