"""Item 7 Lane 1, unit U4: utils/search_horizon.py (gate G13 with mutants (a)-(d), Beta R2 Q3
fixtures (e) incomplete trial ledger and (f) later parent horizon; G13b function only).
Synthetic data only. Each mutant is a stand-in computation the gate must tell apart."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests" / "fixtures" / "wf_gate" / "u4"))

import u4_fixtures as fx  # noqa: E402
from utils.search_horizon import (HorizonError, check_against_slice,  # noqa: E402
                                  horizon_exclusive)

N = 300
SLICE = (200, 260)


@pytest.fixture
def run(tmp_path):
    rows = fx.make_rows(N, first_evening_only=20)      # evening-only dates, then pairs
    return fx.make_run(tmp_path / "run", rows) | {"rows": rows}


def comb(rows, sessions):
    return [i for i, r in enumerate(rows) if r["session"] in sessions]


def code(fn, *a, **k):
    try:
        fn(*a, **k)
    except HorizonError as e:
        return e.code
    return None


# ------------------------------------------------------------------ mapping
def test_pinned_mapping_is_combined_index(run):
    rows = run["rows"]
    mid = comb(rows, ["midday"])
    g = fx.add_generation(run, "gen-p", search_space=fx.pinned_space(10, 5, ["midday"]))
    h = horizon_exclusive(g, source="search_bounds", dataset_path=run["dataset"])
    assert h["horizon_exclusive"] == mid[14] + 1 and h["read_span"] == [mid[10], mid[14] + 1]
    assert h["per_generation"][0]["source"] == "pinned"
    assert h["inputs_sha256"]["dataset"] == run["dataset_sha256"] and "mapping_rule" in h


def test_bounds_worst_case_over_session_options(run):
    rows = run["rows"]
    g = fx.add_generation(run, "gen-b", search_space=fx.bounds_space(0, 40, 2, 10))
    h = horizon_exclusive(g, source="search_bounds", dataset_path=run["dataset"])
    want = max(comb(rows, o)[40 + 10 - 1] + 1 for o in fx.SESSION_OPTIONS)
    assert h["horizon_exclusive"] == want
    assert want == comb(rows, ["midday"])[49] + 1        # midday-only reaches furthest


# ------------------------------------------------------------------ G13
def test_g13a_losing_trial_touching_the_grade_block(run):
    """search_record: every trial of the study counts, not the winner's window."""
    rows = run["rows"]
    mid = comb(rows, ["midday"])
    late = mid.index(next(i for i in mid if i >= SLICE[0] + 3))
    g = fx.add_generation(run, "gen-l", search_space=fx.bounds_space(0, 10**4, 2, 10),
                          study_trials=[{"offset": 2, "window_size": 5, "session_idx": 1, "value": 9},
                                        {"offset": late, "window_size": 3, "session_idx": 1,
                                         "value": 1}])
    h = horizon_exclusive(g, source="search_record", dataset_path=run["dataset"])
    assert code(check_against_slice, h, *SLICE) == "HORIZON_INSIDE_SLICE"
    # mutant (a) winner-only: the best trial's window alone passes -> the gate tells them apart
    winner_only = mid[2 + 5 - 1] + 1
    assert code(check_against_slice, winner_only, *SLICE) is None
    assert h["horizon_exclusive"] != winner_only


def test_g13b_boundary_half_open():
    assert code(check_against_slice, SLICE[0], *SLICE) is None             # == start allowed
    assert code(check_against_slice, SLICE[0] + 1, *SLICE) == "HORIZON_INSIDE_SLICE"
    # mutant (b) closed interval (the horizon read as an inclusive last index): refuses h == start
    closed_mutant = lambda hx, s, e: "REFUSED" if hx >= s else None   # noqa: E731
    assert closed_mutant(SLICE[0], *SLICE) != code(check_against_slice, SLICE[0], *SLICE)


def test_g13c_date_order_not_combined_order(run):
    """Same-date pair stored evening then midday: a midday window's horizon is the midday
    row's combined index + 1, which is one past its evening partner."""
    rows = run["rows"]
    mid = comb(rows, ["midday"])
    g = fx.add_generation(run, "gen-d", search_space=fx.pinned_space(0, 3, ["midday"]))
    h = horizon_exclusive(g, source="search_bounds", dataset_path=run["dataset"])
    last = mid[2]
    assert rows[last - 1]["date"] == rows[last]["date"] and rows[last - 1]["session"] == "evening"
    assert h["horizon_exclusive"] == last + 1
    # mutant (c): (date, session) sort order puts "evening" < "midday" alphabetically too, so
    # use the ordering that differs: midday-first within a date (the physical draw order)
    phys = sorted(range(len(rows)), key=lambda i: (rows[i]["date"], rows[i]["session"] != "midday"))
    mutant = phys.index(last) + 1
    assert mutant != h["horizon_exclusive"]


def test_g13d_after_slice_refused(run):
    rows = run["rows"]
    mid = comb(rows, ["midday"])
    a = mid.index(next(i for i in mid if i > SLICE[1] + 2))
    g = fx.add_generation(run, "gen-a", search_space=fx.pinned_space(a, 3, ["midday"]))
    h = horizon_exclusive(g, source="search_bounds", dataset_path=run["dataset"])
    assert code(check_against_slice, h, *SLICE) == "HORIZON_AFTER_SLICE"
    mutant = lambda hx, s, e: hx <= s or hx > e         # noqa: E731 "after accepted"
    assert mutant(h["horizon_exclusive"], *SLICE) is True   # mutant would admit: detected


def test_e_incomplete_trial_ledger(run):
    """A clean-looking trial table (only the winner row, INSERT OR IGNORE / n_parallel > 1)
    under a bounded search that could read the slice: the default source refuses; the trial
    table alone would admit (the mutant)."""
    rows = run["rows"]
    g = fx.add_generation(run, "gen-e", search_space=fx.bounds_space(0, 200, 2, 30),
                          trial_rows=[{"offset": 3, "window_size": 5, "session": "midday"}])
    h = horizon_exclusive(g, source="search_bounds", dataset_path=run["dataset"])
    assert code(check_against_slice, h, *SLICE) is not None
    assert h["cross_check"]["trial_table"] == comb(rows, ["midday"])[7] + 1
    assert h["cross_check"]["agrees"] is True            # telemetry below the authority
    t = horizon_exclusive(g, source="trial_table", dataset_path=run["dataset"])
    assert code(check_against_slice, t, *SLICE) is None  # the mutant source admits


def test_f_later_parent_horizon(run):
    rows = run["rows"]
    mid = comb(rows, ["midday"])
    a = mid.index(next(i for i in mid if i >= SLICE[0] + 1))
    fx.add_generation(run, "gen-parent", search_space=fx.pinned_space(a, 3, ["midday"]))
    child = fx.add_generation(run, "gen-child", parent="gen-parent",
                              search_space=fx.pinned_space(1, 3, ["midday"]))
    h = horizon_exclusive(child, source="search_bounds", dataset_path=run["dataset"])
    assert [p["generation_id"] for p in h["per_generation"]] == ["gen-child", "gen-parent"]
    assert code(check_against_slice, h, *SLICE) == "HORIZON_INSIDE_SLICE"
    child_only = h["per_generation"][0]["horizon_exclusive"]
    assert code(check_against_slice, child_only, *SLICE) is None   # mutant (child only) admits


def test_unknown_refuses(run, tmp_path):
    g = fx.add_generation(run, "gen-u")                       # no record, no bounds
    assert code(horizon_exclusive, g, source="search_bounds", dataset_path=run["dataset"]) == \
        "HORIZON_UNKNOWN"
    assert code(horizon_exclusive, g, source="search_record", dataset_path=run["dataset"]) == \
        "HORIZON_UNKNOWN"
    assert code(horizon_exclusive, g, source="trial_table", dataset_path=run["dataset"]) == \
        "HORIZON_UNKNOWN"
    assert code(horizon_exclusive, g, source="guess", dataset_path=run["dataset"]) == \
        "HORIZON_UNKNOWN"
    # caller bounds when no record exists (AUD2 row 3a method)
    h = horizon_exclusive(g, source="search_bounds", dataset_path=run["dataset"],
                          search_bounds={"offset": {"min": 0, "max": 10},
                                         "window_size": {"min": 2, "max": 5}})
    assert h["per_generation"][0]["source"] == "caller_bounds"
    # bounded search whose study is not on disk -> search_record unknown
    gb = fx.add_generation(run, "gen-nostudy", search_space=fx.bounds_space(0, 5, 2, 3))
    assert code(horizon_exclusive, gb, source="search_record", dataset_path=run["dataset"]) == \
        "HORIZON_UNKNOWN"
    # the record was made on another dataset
    go = fx.add_generation(run, "gen-other", search_space=fx.pinned_space(0, 3, ["midday"]),
                           dataset_sha="b" * 64)
    assert code(horizon_exclusive, go, source="search_bounds", dataset_path=run["dataset"]) == \
        "HORIZON_UNKNOWN"


def test_parent_chain_broken(run):
    g = fx.add_generation(run, "gen-orphan", parent="gen-missing",
                          search_space=fx.pinned_space(0, 3, ["midday"]))
    assert code(horizon_exclusive, g, source="search_bounds", dataset_path=run["dataset"]) == \
        "PARENT_CHAIN_BROKEN"


def test_g13b_per_origin_function():
    """Case G (Lane 2) uses the same function with T_i in place of slice_start."""
    origins = [200, 215, 230]
    h = 214
    verdicts = [code(check_against_slice, h, t, 260) for t in origins]
    assert verdicts == ["HORIZON_INSIDE_SLICE", None, None]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
