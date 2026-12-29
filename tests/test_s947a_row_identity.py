"""s947a: the fix round on s935a (B1 row numbers, B2 session sets), after the attack s940a.

Point 1 (GAP 1): a trial is its row number AND its window in Step 3, as GROUP_KEYS and the published
record name it; the row number alone is a per-process ordinal. Roads that put two windows under one
row number (a crashed run's checkpoint resumed after another run published, two runs at once, a
checkpoint numbered before s935a, the old 1, 1, 1, 2) pass Step 3's attach and records_of, and what
Steps 5 and 6 ask of the rows (places_for, votes_at), with the same places as with numbers 1 to 4.
Two published trials under one number and window with other settings are told apart by the
survivor's provenance (skip range, skip mode, the run's seed range), or refused by name.
Point 2 (GAP 2): the partition worker's offered range and the GP decode clip.
Point 3 (NIT 1): a session that is not a text.

Stand-ins only: the sieve is the B123 harness stub, the alignment world is the s909a one, every
file lives in pytest's tmp_path. No GPU, rig, network, real dataset, pointer or database. Nothing
here measures hit rate.
"""
import ast
import copy
import json
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_s935a_row_number_sessions as s935a          # noqa: E402
import test_sequence_alignment_s909a as al              # noqa: E402

base, wo, wob, wif = s935a.base, s935a.wo, s935a.wob, s935a.wif
one, base_root = s935a.one, s935a.base_root             # the fixtures
_p, _generation_numbers = s935a._p, s935a._generation_numbers
ROOT = Path(__file__).resolve().parents[1]


# ================================================================ point 1: the roads
def _crash_publish_resume(r):
    """s940a's road: run 1 publishes; run 2 crashes (checkpoint only); run 3 publishes; run 2's
    checkpoint is resumed."""
    r.run([(_p(base.A), 4, {"first_seed": 0})], seed_count=5000)
    s = r.studies[0]
    base._checkpoint_only(r, [(_p(base.B), 3, {"first_seed": 1000})], run_id="ck", resume=s, seed_count=5000)
    r.run([(_p(base.C), 2, {"first_seed": 2000})], resume=s, seed_count=5000)
    r.run([(_p(dict(base.A, window_size=14)), 2, {"first_seed": 3000})], resume=s,
          resume_checkpoint="ck", seed_count=5000)


def _two_at_once(r):
    """READY s935a limit 2: runs 2 and 3 start before either publishes, so both read floor 1."""
    r.run([(_p(base.A), 4)])
    s = r.studies[0]
    r.run([(_p(base.B), 4)], resume=s)
    with r.mp.context() as m:
        m.setattr(wob, "step1_generation_row_floor", lambda *a, **k: 1)
        r.run([(_p(base.C), 4)], resume=s)
    r.run([(_p(dict(base.A, window_size=14)), 4)], resume=s)


def _old_checkpoint(r):
    """A checkpoint written before s935a (numbered from 1) into a root whose generation holds row 1,
    resumed after it."""
    r.run([(_p(base.A), 4, {"first_seed": 0})], seed_count=5000)
    s = r.studies[0]
    with r.mp.context() as m:
        m.setattr(wob, "step1_generation_row_floor", lambda *a, **k: 0)
        base._checkpoint_only(r, [(_p(base.B), 3, {"first_seed": 1000})], run_id="ck", resume=s,
                              seed_count=5000)
    r.run([(_p(base.C), 2, {"first_seed": 2000})], resume=s, resume_checkpoint="ck", seed_count=5000)
    r.run([(_p(dict(base.A, window_size=14)), 2, {"first_seed": 3000})], resume=s, seed_count=5000)


def _before_s935a(r):
    """Rows numbered as before s935a: 1, 1, 1, 2."""
    r.mp.setattr(wob, "step1_generation_row_floor", lambda *a, **k: 0)
    s935a._chain(r)


ROADS = {"crash, publish, checkpoint resume": (_crash_publish_resume, [1, 2, 2, 3]),
         "two runs at once": (_two_at_once, [1, 2, 2, 3]),
         "checkpoint numbered before s935a": (_old_checkpoint, [1, 1, 2, 3]),
         "numbered 1, 1, 1, 2": (_before_s935a, [1, 1, 1, 2])}


def _renumbered(w, numbers):
    """The s909a world (four trials, windows at 5, 20, 34 and 20) with the row numbers a road gave."""
    for row in w.rows:
        row["trial_number"] = numbers[row["trial_number"] - 1]
    path = w.ws / "optimal_window_config.json"
    cfg = json.loads(path.read_text())
    for t in cfg["published_trials"]:
        t["row_trial_number"] = numbers[t["row_trial_number"] - 1]
    path.write_text(json.dumps(cfg))


def _readers(rows):
    """What Steps 3, 5 and 6 take of the rows: the places by seed, places_for and the votes."""
    from utils.sequence_alignment import places_for, records_of, votes_at
    places = {r["seed"]: r["sequence_alignment"] for r in rows}
    assert records_of(rows) == [places[r["seed"]] for r in rows]
    assert places_for(rows, sessions=["midday"]) == records_of(rows)
    return places, votes_at(rows, [al.SPLIT, al.SPLIT + 1, al.SPLIT + 7]).tolist()


@pytest.mark.parametrize("road", list(ROADS))
def test_roads_that_share_a_row_number_pass_step3_with_the_right_places(road, one, tmp_path, monkeypatch):
    make, want = ROADS[road]
    make(one)
    assert one.ordinals == want                             # the road really gives these numbers
    pairs = _generation_numbers(one)
    numbers = [n for n, _w, _o in pairs]
    assert len(set(numbers)) < len(numbers), pairs          # two windows under one row number
    listed = one.cfg()["published_trials"]                  # the published record: one entry each
    assert sorted((t["row_trial_number"], t["window_size"], t["offset"]) for t in listed) == pairs
    right = tmp_path / "right"
    right.mkdir()
    w = al.open_world(right, monkeypatch)
    expected = _readers(al.attach(w))                        # numbers 1 to 4
    shared = tmp_path / "shared"
    shared.mkdir()
    w = al.open_world(shared, monkeypatch)
    _renumbered(w, want)
    assert _readers(al.attach(w)) == expected


# ================================================================ point 1c: one number and window, two runs
def _world_with(tmp_path, monkeypatch, *others, real=None):
    """The s909a world with more published trials put FIRST (so a join that takes the first one is
    wrong), and `real` fields added to the world's own trial 3 (variable, window 12 at 34)."""
    w = al.open_world(tmp_path, monkeypatch)
    path = w.ws / "optimal_window_config.json"
    cfg = json.loads(path.read_text())
    for t in cfg["published_trials"]:
        t["run_id"] = "the-run"
        if t["row_trial_number"] == 3:
            t.update(real or {})
    cfg["published_trials"][:0] = [dict({"row_trial_number": 3, "window_size": 12, "offset": 34,
                                         "sessions": ["midday"], "reverse_threshold": al.THRESHOLD,
                                         "run_id": "another-run"}, **o) for o in others]
    path.write_text(json.dumps(cfg))
    return w


def _right_places(tmp_path, monkeypatch):
    sub = tmp_path / "plain"
    sub.mkdir()
    return al.attach(al.open_world(sub, monkeypatch))


SEED_3 = 555000111          # the world's trial-3 survivor


def test_other_threshold_without_provenance_is_checked_under_each(tmp_path, monkeypatch):
    """[s948a] The threshold only checks the sieve's reverse count; the place does not name it. Under 0.5 the
    survivor's 2 reverse matches are not made again, under its own 0.0 they are: placed, the same place."""
    w = _world_with(tmp_path, monkeypatch, {"reverse_threshold": 0.5})
    assert al.attach(w) == _right_places(tmp_path, monkeypatch)
    sub = tmp_path / "neither"
    sub.mkdir()
    w = _world_with(sub, monkeypatch, {"reverse_threshold": 0.5}, real={"reverse_threshold": 0.6})
    with pytest.raises(ValueError, match="wrong window or wrong draws"):
        al.attach(w)


def test_other_sessions_without_provenance_is_refused_by_name(tmp_path, monkeypatch):
    w = _world_with(tmp_path, monkeypatch, {"sessions": ["midday", "evening"]})
    with pytest.raises(ValueError, match=r"fits 2 published trials of the runs .* with other sessions, and their"):
        al.attach(w)


@pytest.mark.parametrize("told_by", ["seed range", "skip range", "skip mode"])
def test_other_settings_are_told_apart_by_provenance(told_by, tmp_path, monkeypatch):
    """The other run's trial is listed first with another threshold AND other sessions; the
    survivor's provenance rules it out, so its own trial's settings are used."""
    other = {"reverse_threshold": 0.5, "sessions": ["midday", "evening"], "seed_start": 0, "seed_count": 2**32,
             "skip_min": 0, "skip_max": 16, "rows_by_skip_mode": {"variable": 1}}
    real = {"seed_start": 0, "seed_count": 2**32, "skip_min": 0, "skip_max": 16, "rows_by_skip_mode": {"variable": 1}}
    other.update({"seed range": {"seed_start": SEED_3 + 1},
                  "skip range": {"skip_max": 40},
                  "skip mode": {"rows_by_skip_mode": {"constant": 3}}}[told_by])
    rows = al.attach(_world_with(tmp_path, monkeypatch, other, real=real))
    assert rows == _right_places(tmp_path, monkeypatch)


def test_equal_settings_go_through(tmp_path, monkeypatch):
    """Nothing to choose: both trials have every setting attach uses alike (constant trial 1 has
    another reverse threshold too, which a constant walk does not use)."""
    w = _world_with(tmp_path, monkeypatch, {}, {"row_trial_number": 1, "window_size": 12, "offset": 5,
                                                "reverse_threshold": 0.9})
    assert al.attach(w) == _right_places(tmp_path, monkeypatch)


def test_one_survivor_held_by_both_runs_is_refused(tmp_path, monkeypatch):
    """Both seed ranges hold the survivor and the sessions differ: a doubt, refused."""
    rng = {"seed_start": 0, "seed_count": 2**32}
    w = _world_with(tmp_path, monkeypatch, dict(rng, sessions=["midday", "evening"]), real=rng)
    with pytest.raises(ValueError, match="fits 2 published trials"):
        al.attach(w)


def test_a_survivor_of_no_published_trial_is_refused(tmp_path, monkeypatch):
    """1d: a trial (number and window) that the published record does not name: refused as before,
    also when the record names another run's trial under that number and window."""
    w = _world_with(tmp_path, monkeypatch, {"reverse_threshold": 0.5, "seed_start": 0, "seed_count": 10},
                    real={"seed_start": 0, "seed_count": 10})
    with pytest.raises(ValueError, match=r"trial 3 \(window 12 at 34\) searched the sessions not known"):
        al.attach(w)


# ================================================================ point 1d: what records_of still refuses
@pytest.fixture(scope="module")
def placed(tmp_path_factory):
    import miner.dataset_authority as DA
    draws, rows, refs = al.make_world()
    ws, version = al.make_workspace(tmp_path_factory.mktemp("s947a"), draws)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(DA, "resolve_pointer", lambda path, **kw: types.SimpleNamespace(path=str(version)))
        return al.attach(types.SimpleNamespace(draws=draws, rows=rows, refs=refs, ws=ws))


def _bare(rows):
    for r in rows:
        r.pop("window_size"), r.pop("offset")
    return rows


def test_rows_without_window_fields_under_one_number_and_two_windows_are_refused(placed):
    from utils.sequence_alignment import records_of
    rows = copy.deepcopy(placed)
    for r in rows:
        r["trial_number"] = 1
    assert records_of(rows)                                  # with their windows: four trials
    with pytest.raises(ValueError, match="of another window than the other survivors of trial 1"):
        records_of(_bare(rows))


def test_a_whole_trial_shifted_or_one_place_shifted_is_refused(placed):
    from utils.sequence_alignment import records_of
    for which in ([0, 1], [1]):                              # both rows of trial 1, then one of them
        rows = copy.deepcopy(placed)
        for i in which:
            rows[i]["sequence_alignment"]["walk"]["window_first_row"] += 3
        with pytest.raises(ValueError, match="of another window"):
            records_of(rows)
        with pytest.raises(ValueError, match="of another window"):
            records_of(_bare(rows) if which == [1] else rows)


# ================================================================ point 2: GAP 2
def _partition_statements():
    """From _partition_worker: the statements that set _local_bounds' attributes after `def _local_test`,
    and `def _worker_obj`, as optimize_window's closure runs them."""
    text = (ROOT / "window_optimizer_integration_final.py").read_text()
    fn, = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef) and n.name == "_partition_worker"]
    for n in ast.walk(fn):
        body = getattr(n, "body", None)
        if isinstance(body, list) and any(isinstance(s, ast.FunctionDef) and s.name == "_worker_obj" for s in body):
            lines = text.splitlines(keepends=True)
            keep = [s for s in body if isinstance(s, ast.FunctionDef) and s.name == "_worker_obj"
                    or isinstance(s, ast.Assign) and (ast.get_source_segment(text, s) or "").startswith("_local_bounds.")]
            return "".join(textwrap.dedent("".join(lines[s.lineno - 1:s.end_lineno])) for s in keep)
    raise AssertionError("_worker_obj not found in _partition_worker")


@pytest.mark.parametrize("tag,want", [([1, 1], [["midday"]]), ([2, 2], [["evening"]]),
                                      (None, [["midday", "evening"], ["midday"], ["evening"]])])
def test_partition_worker_samples_only_the_offered_sets(tag, want):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    seen = []

    def stand_in(cfg, optuna_trial=None):
        seen.append(list(cfg.sessions))
        return wo.TestResult(config=cfg, forward_count=1, reverse_count=1, bidirectional_count=1, iteration=0)

    ns = dict(wif.__dict__, _local_bounds=wo.SearchBounds(), _s1_chunk=types.SimpleNamespace(session_tag=tag),
              _local_test=stand_in, _step1_run_id="r", prng_base_w="java_lcg", seed_start_w=0, seed_count_w=10,
              partition_idx=1)
    exec(compile(_partition_statements(), "<partition-worker>", "exec"), ns)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=3))
    study.optimize(ns["_worker_obj"], n_trials=30)
    assert sorted(map(list, {tuple(s) for s in seen})) == sorted(want)


@pytest.mark.parametrize("offer,want", [((1, 1), ["midday"]), ((2, 2), ["evening"])])
def test_gp_search_stays_inside_the_offer(offer, want):
    pytest.importorskip("sklearn")
    seen = []

    class Scorer:
        def score(self, r):
            return float(r.bidirectional_count)

    def objective(cfg):
        seen.append(list(cfg.sessions))
        return wo.TestResult(config=cfg, forward_count=1, reverse_count=1,
                             bidirectional_count=(cfg.window_size * 7 + cfg.offset) % 11, iteration=len(seen))

    bounds = wo.SearchBounds()
    bounds.session_index_range = offer
    wob.GaussianProcessBayesianSearch(n_initial_points=5, seed=11).search(objective, bounds, 25, Scorer())
    assert len(seen) == 25 and all(s == want for s in seen), seen


# ================================================================ point 3: NIT 1
def test_a_session_that_is_not_a_text_is_left_out_of_the_offer():
    rows = s935a._lottery(("midday",)) + [{"draw": 5, "date": "2026-02-01", "session": ["midday"]},
                                          {"draw": 6, "date": "2026-02-01", "session": None}]
    assert wo.SearchBounds().offer_sessions_held(rows) == (1, 1)


def test_a_group_walked_in_two_parts_places_every_survivor(tmp_path, monkeypatch):
    """[s948a] Two runs' survivors in one group (trial 3, variable), told apart by seed range, other thresholds:
    each part is walked under its own trial, and every survivor gets its place."""
    from hybrid_strategy import get_all_strategies
    from utils.sequence_alignment import _variable
    w = al.open_world(tmp_path, monkeypatch)
    strategies = [(s.max_consecutive_misses, s.skip_tolerance) for s in get_all_strategies()]
    best, back = _variable(np.array([1007], np.uint64), np.array(w.draws[34:46]), strategies, 0.3)
    row3 = next(r for r in w.rows if r["seed"] == SEED_3)
    w.rows.append(dict(row3, seed=1007, forward_matches=int(best[0][0]) / 12, reverse_matches=int(back[0]) / 12))
    path = w.ws / "optimal_window_config.json"
    cfg = json.loads(path.read_text())
    for t in cfg["published_trials"]:
        t.update(seed_start=SEED_3, seed_count=1, run_id="the-run")
    other = dict(next(t for t in cfg["published_trials"] if t["row_trial_number"] == 3),
                 seed_start=1007, seed_count=1, reverse_threshold=0.3, run_id="another-run")
    path.write_text(json.dumps(dict(cfg, published_trials=[other] + cfg["published_trials"])))
    rows = al.attach(w)
    assert [r["seed"] for r in rows if "sequence_alignment" not in r] == []
