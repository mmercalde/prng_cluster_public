"""s935a: one row number in a cumulative generation (B1), and session sets from the dataset (B2).

B1: Step 1 numbers its rows above the highest row number of the generation it merges into, so
two or three launches chained into one study and one cumulative generation never share a number,
whatever started each launch (fresh, --resume-study, a checkpoint resume).
B2: the sampler is offered only the session sets whose sessions the dataset holds; session_idx
keeps its meaning (the list of sets is unchanged), and the offered range is part of the study's
identity.

Stand-ins only: the sieve is the B123 harness stub (tests/test_step1_b123_published_trial_config.py),
the alignment world is the s909a one (tests/test_sequence_alignment_s909a.py), every file lives in
pytest's tmp_path. No GPU, rig, network, real dataset, pointer or database. Nothing here measures
hit rate.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_step1_b123_published_trial_config as base   # noqa: E402
import test_sequence_alignment_s909a as al              # noqa: E402

wo, wob, wif, rf, da = base.wo, base.wob, base.wif, base.rf, base.da
TODAY = [["midday", "evening"], ["midday"], ["evening"]]
MIDDAY, BOTH, EVENING = 1, 0, 2


def _lottery(sessions):
    return [{"draw": (100 + i * 37) % 1000, "date": f"2026-01-{i // 2 + 1:02d}",
             "session": sessions[i % len(sessions)]} for i in range(24)]


def _use(r, sessions):
    """Write the made-up dataset with these sessions and freeze it, as a run's start does."""
    Path(r.lottery).write_text(json.dumps(_lottery(sessions)))
    da.clear_frozen_dataset()
    da.freeze_for_run(r.lottery, run_label="s935a", allow_unpublished_alias=True)


@pytest.fixture
def one(base_root):
    _use(base_root, ("midday",))
    return base_root


@pytest.fixture
def base_root(tmp_path, monkeypatch):
    """The B123 harness root (base.root), written out: one run root in tmp_path."""
    (tmp_path / "optuna_studies").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRNG_CHECKPOINT_ROOT", str(tmp_path / "ckpt"))
    monkeypatch.setattr(wob, "_OPTUNA_STORAGE_BASE", str(tmp_path))
    monkeypatch.setattr(wif, "_repository_state", lambda *a, **k: ("0" * 40, True))
    base.optuna.logging.set_verbosity(base.optuna.logging.ERROR)
    r = base.Root(tmp_path, monkeypatch)
    _use(r, ("midday", "evening"))
    yield r
    da.clear_frozen_dataset()


def _p(cfg, idx=MIDDAY):
    return dict(cfg, session_idx=idx)


def _generation_numbers(r):
    with np.load(r.current / rf.BINARY_NPZ_NAME) as z:
        pairs = set(zip(z["trial_number"].tolist(), z["window_size"].tolist(), z["offset"].tolist()))
    return sorted(pairs)


# ================================================================ B1
def test_single_trial_numbers_from_one_as_before(one):
    """Control (cannot be red before: with no generation the floor is 0, as before)."""
    one.run([(_p(base.A), 4)])
    assert one.ordinals == [1]
    assert {n for n, _w, _o in _generation_numbers(one)} == {1}


def _chain(r):
    """Three launches into one study and one cumulative generation: fresh, --resume-study,
    --resume-study with two trials."""
    r.run([(_p(base.A), 4)])
    s = r.studies[0]
    r.run([(_p(base.B), 4)], resume=s)
    r.run([(_p(base.C), 4), (_p(dict(base.A, window_size=14)), 4)], resume=s)
    return s


def test_two_and_three_chained_launches_get_different_numbers(one):
    _chain(one)
    assert one.ordinals == [1, 2, 3, 4]                     # before s935a: [1, 1, 1, 2]
    numbers = [n for n, _w, _o in _generation_numbers(one)]
    assert sorted(numbers) == [1, 2, 3, 4]                  # one window per row number
    listed = one.cfg()["published_trials"]
    assert sorted(t["row_trial_number"] for t in listed) == [1, 2, 3, 4]
    assert {tuple(t["sessions"]) for t in listed} == {("midday",)}   # B2: its own session only


def test_chained_numbers_pass_step3_attach_and_records_of(one, tmp_path, monkeypatch):
    """The numbers the chained launches really got, put on the four windows of the s909a world
    (one session, alignment on): Step 3's attach and records_of take them. Before s935a the
    launches give 1, 1, 1, 2 and records_of refuses three windows under trial 1."""
    _chain(one)
    numbers = dict(zip((1, 2, 3, 4), one.ordinals))
    sub = tmp_path / "align"
    sub.mkdir()
    w = al.open_world(sub, monkeypatch)
    for row in w.rows:
        row["trial_number"] = numbers[row["trial_number"]]
    cfg_path = w.ws / "optimal_window_config.json"
    cfg = json.loads(cfg_path.read_text())
    for t in cfg["published_trials"]:
        t["row_trial_number"] = numbers[t["row_trial_number"]]
    cfg_path.write_text(json.dumps(cfg))
    rows = al.attach(w)
    from utils.sequence_alignment import records_of
    assert len(records_of(rows)) == len(w.rows)


def test_collided_numbers_are_still_refused_by_records_of(tmp_path, monkeypatch):
    """The reader's own refusal stays where the rows cannot tell their trials apart. [s947a] A trial is
    its row number AND window (GROUP_KEYS, the published record): rows that carry their windows are
    four trials under one number; rows without window fields under one number are refused."""
    w = al.open_world(tmp_path, monkeypatch)
    rows = al.attach(w)
    from utils.sequence_alignment import records_of
    for row in rows:
        row["trial_number"] = 1
    assert len(records_of(rows)) == len(rows)
    for row in rows:
        del row["window_size"], row["offset"]
    with pytest.raises(ValueError, match="another window"):
        records_of(rows)


def test_checkpoint_resume_continues_above_checkpoint_and_generation(one):
    """A published run (row 1), a crashed run of the same study (checkpoint only), then its
    checkpoint resume: the crashed run numbers above the generation, the resume above both."""
    one.run([(_p(base.A), 4)])
    s = one.studies[0]
    base._checkpoint_only(one, [(_p(base.B), 3)], run_id="ck", resume=s)
    one.run([(_p(base.C), 2)], resume=s, resume_checkpoint="ck")
    assert one.ordinals == [1, 2, 3]                        # before s935a: [1, 1, 2]
    assert sorted(n for n, _w, _o in _generation_numbers(one)) == [1, 2, 3]


def test_checkpoint_resume_without_generation_as_before(one):
    """Control: no published generation, the D6.2 floor alone, as before."""
    base._checkpoint_only(one, [(_p(base.A), 3)], run_id="ck")
    one.run([(_p(base.B), 2)], resume=one.studies[0], resume_checkpoint="ck")
    assert one.ordinals == [1, 2]


def test_unreadable_generation_stops_before_the_first_trial(one):
    one.run([(_p(base.A), 4)])
    (one.current / rf.BINARY_NPZ_NAME).write_bytes(b"damaged")
    with pytest.raises(rf.PriorGenerationError, match="stops before its first trial"):
        one.run([(_p(base.B), 4)], resume=one.studies[0])
    assert one.ordinals == [1]                              # no trial of the second launch ran


def test_a_failed_look_at_the_pointer_is_not_no_generation(one, monkeypatch):
    """One EIO on the look for the current generation: stopped before the first trial, never numbered from 1 again."""
    one.run([(_p(base.A), 4)])
    real, left = os.lstat, [1]

    def lstat(path, *a, **k):
        if os.path.basename(str(path)) == rf.CURRENT_POINTER_NAME and left:
            left.pop()
            raise OSError(5, "Input/output error (made up)", str(path))
        return real(path, *a, **k)
    floor = wob.step1_generation_row_floor

    def looked(*a, **k):
        with monkeypatch.context() as m:
            m.setattr(os, "lstat", lstat)
            return floor(*a, **k)
    with monkeypatch.context() as m:
        m.setattr(wob, "step1_generation_row_floor", looked)
        with pytest.raises(rf.PriorGenerationError, match="stops before its first trial"):
            one.run([(_p(base.B), 4)], resume=one.studies[0])
    assert not left and one.ordinals == [1]
    one.run([(_p(base.B), 4)], resume=one.studies[0])
    assert one.ordinals == [1, 2]


# ================================================================ B2
def test_two_session_dataset_offers_todays_sets_in_todays_order():
    b = wo.SearchBounds()
    assert b.offer_sessions_held(_lottery(("midday", "evening"))) is None
    assert b.session_options == TODAY and b.session_indices() == (0, 2)
    assert [b.offered_session(i) for i in range(3)] == TODAY


@pytest.mark.parametrize("held,idx", [(("midday",), MIDDAY), (("evening",), EVENING)])
def test_one_session_dataset_offers_only_its_own(held, idx):
    b = wo.SearchBounds()
    assert b.offer_sessions_held(_lottery(held)) == (idx, idx)
    assert b.session_options == TODAY                       # session_idx keeps its meaning
    assert b.offered_session(idx) == [held[0]]
    for other in {0, 1, 2} - {idx}:
        with pytest.raises(ValueError, match="is not offered"):
            b.offered_session(other)


def test_dataset_without_any_offered_set_is_refused():
    with pytest.raises(ValueError, match="No study was opened"):
        wo.SearchBounds().offer_sessions_held(_lottery(("morning",)))


def test_rows_without_sessions_keep_every_set():
    b = wo.SearchBounds()
    assert b.offer_sessions_held([1, 2, 3]) is None and b.session_indices() == (0, 2)


def _study(r, name):
    return base.optuna.load_study(study_name=name,
                                  storage=f"sqlite:///{r.tmp}/optuna_studies/{name}.db")


def test_one_session_run_samples_only_its_own_set(one):
    """Sampled, not pinned: every trial draws session_idx from the offered range."""
    one.run([({k: v for k, v in base.A.items() if k != "session_idx"}, 2)] * 5)
    study = _study(one, one.studies[0])
    assert [t.params["session_idx"] for t in study.trials] == [MIDDAY] * 5
    assert study.user_attrs[wif.SESSION_OPTIONS_STUDY_ATTR] == [MIDDAY, MIDDAY]


def test_one_session_pin_of_another_set_is_refused_before_any_study(one):
    pin = dict(warm_start_window=12, warm_start_offset=34, warm_start_skip_min=0,
               warm_start_skip_max=16, warm_start_fwd_thresh=0.5, warm_start_rev_thresh=0.55,
               warm_start_session_idx=BOTH)
    with pytest.raises(wif.Step1SearchPreflightError, match="does not hold"):
        one.run([(_p(base.A, BOTH), 4)], **pin)
    assert one.studies == [] and not list((one.tmp / "optuna_studies").glob("*.db"))


def test_study_resumed_under_another_offer_is_refused(one):
    one.run([(_p(base.A), 4)])
    s = one.studies[0]
    _use(one, ("midday", "evening"))
    with pytest.raises(wif.Step1SearchPreflightError, match="only under the session sets it was"):
        one.run([(_p(base.B, BOTH), 4)], resume=s)


def test_study_made_before_this_package_resumes_on_a_two_session_dataset(base_root):
    """A two-session run writes no tag, exactly like a study made before s935a; it resumes."""
    r = base_root
    _use(r, ("midday", "evening"))
    r.run([(_p(base.A, BOTH), 4)])
    s = r.studies[0]
    study = _study(r, s)
    assert wif.SESSION_OPTIONS_STUDY_ATTR not in study.user_attrs
    r.run([(_p(base.B, EVENING), 4)], resume=s)
    assert r.ordinals == [1, 2]


def test_two_session_study_is_not_continued_on_a_one_session_dataset(base_root):
    r = base_root
    _use(r, ("midday", "evening"))
    r.run([(_p(base.A, BOTH), 4)])
    s = r.studies[0]
    _use(r, ("midday",))
    with pytest.raises(wif.Step1SearchPreflightError, match="only under the session sets it was"):
        r.run([(_p(base.B), 4)], resume=s)
