"""s956a: the second fix round on Step 1's rows, after Beta's X-M1-STEP1-ROWS R1 review.

Point 1 (Q1, Q4): a resume refused for its session sets is refused where the study is SELECTED
(window_optimizer_bayesian.run_optimization), before the resume record (the finished marker, the
provenance), the mixed mark and the first trial. Beta's two probes, each with a matching resume.

Stand-ins only: the sieve is the B123 harness stub, every file lives in pytest's tmp_path. No GPU,
rig, network, real dataset, pointer or database. Nothing here measures hit rate.
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_s935a_row_number_sessions as s935a          # noqa: E402

base, wo, wob, wif = s935a.base, s935a.wo, s935a.wob, s935a.wif
one, base_root, _p, _use, _study = s935a.one, s935a.base_root, s935a._p, s935a._use, s935a._study
MIDDAY, BOTH = s935a.MIDDAY, s935a.BOTH
ROOT = Path(__file__).resolve().parents[1]


def _trials(r, name):
    return [(t.number, t.state.name) for t in _study(r, name).trials]


def _folder(path):
    """The checkpoint folder's files by sha256 (the lock file by inode, never opened)."""
    return {p.name: (("lock", p.stat().st_ino) if p.name == "checkpoint.lock" else base._sha(p))
            for p in sorted(Path(path).iterdir()) if p.is_file()}


# ================================================================ point 1, probe 1 (Q1)
def _finished_labelled_run(r, monkeypatch, *, offer_like_main):
    """One finished run under the label `oldoffer`, modern checkpoint. offer_like_main: its study
    is opened as main opened it (every set offered, so no tag), as a study made before s935a."""
    r.legacy_checkpoint = False
    with monkeypatch.context() as m:
        if offer_like_main:
            m.setattr(wo.SearchBounds, "offer_sessions_held", lambda self, rows: None)
        r.run([(_p(base.A), 4)], resume_checkpoint="oldoffer")
    exact, = [p for p in (r.tmp / "ckpt" / ".s172_checkpoint").glob("oldoffer--step1_*")]
    assert (exact / wif._CHECKPOINT_COMPLETE).exists()
    assert wif._select_checkpoint_run_id("oldoffer") == ""     # finished: the label picks nothing
    return exact


def test_refused_exact_resume_leaves_a_finished_checkpoint_finished(one, monkeypatch):
    """Beta R1 finding 2: before s956a the marker was gone, the provenance written and the label
    selected the finished run, with one FAIL appended."""
    exact = _finished_labelled_run(one, monkeypatch, offer_like_main=True)
    s = one.studies[0]
    trials, attrs, folder = _trials(one, s), dict(_study(one, s).user_attrs), _folder(exact)
    with pytest.raises(wif.Step1SearchPreflightError, match="only under the session sets"):
        one.run([(_p(base.B), 4)], resume=s, resume_checkpoint=exact.name)
    assert (exact / wif._CHECKPOINT_COMPLETE).exists() and not (exact / "resume_provenance.json").exists()
    assert wif._select_checkpoint_run_id("oldoffer") == ""
    assert _folder(exact) == folder
    assert _trials(one, s) == trials
    assert dict(_study(one, s).user_attrs) == attrs
    assert one.ordinals == [1]                                  # no sieve of the refused run


def test_matching_exact_resume_of_a_finished_checkpoint_goes_on(one, monkeypatch):
    exact = _finished_labelled_run(one, monkeypatch, offer_like_main=False)
    s = one.studies[0]
    one.run([(_p(base.B), 4)], resume=s, resume_checkpoint=exact.name)
    assert one.ordinals == [1, 2] and [st for _n, st in _trials(one, s)] == ["COMPLETE"] * 2
    assert (exact / "resume_provenance.json").exists() and (exact / wif._CHECKPOINT_COMPLETE).exists()


# ================================================================ point 1, probe 2 (Q4)
def test_refused_named_resume_leaves_the_study_fit_for_automatic_selection(one):
    """Beta R1 finding 3: before s956a the refusal appended a FAIL and marked the study mixed."""
    one.run([(_p(base.A), 4)])
    s = one.studies[0]
    study = _study(one, s)
    identity, trials, attrs = study.user_attrs[wob._STUDY_IDENTITY_ATTR], _trials(one, s), dict(study.user_attrs)
    _use(one, ("midday", "evening"))
    with pytest.raises(wif.Step1SearchPreflightError, match="only under the session sets"):
        one.run([(_p(base.B, BOTH), 4)], resume=s)
    study = _study(one, s)
    assert wob._STUDY_IDENTITY_MIXED_ATTR not in study.user_attrs
    assert wob._autopick_identity_conflict(study, identity) is None
    assert _trials(one, s) == trials and dict(study.user_attrs) == attrs
    assert one.ordinals == [1]


def test_matching_named_resume_goes_on(one):
    one.run([(_p(base.A), 4)])
    s = one.studies[0]
    one.run([(_p(base.B), 4)], resume=s)
    assert one.ordinals == [1, 2] and [st for _n, st in _trials(one, s)] == ["COMPLETE"] * 2
    assert wob._STUDY_IDENTITY_MIXED_ATTR not in _study(one, s).user_attrs


def test_automatic_selection_skips_a_study_of_other_sets_with_one_line(one, monkeypatch, capsys):
    """An untagged study made as main made it (its identity matches this one-session dataset): the
    automatic pick skips it with one line and opens a fresh study; before s956a it was picked and
    refused at its first trial, with a FAIL appended."""
    with monkeypatch.context() as m:
        m.setattr(wo.SearchBounds, "offer_sessions_held", lambda self, rows: None)
        one.run([(_p(base.A), 4)])
    s = one.studies[0]
    trials = _trials(one, s)
    real = wo.run_bayesian_optimization
    monkeypatch.setattr(wo, "run_bayesian_optimization",          # the harness names a study; AUTO: none
                        lambda **k: real(**dict(k, study_name="" if k["study_name"] == "AUTO" else k["study_name"])))
    time.sleep(1.1)                                   # the fresh study it opens is named by the second
    one.run([(_p(base.B), 4)], resume="AUTO")
    assert f"Study {s}: other session sets" in capsys.readouterr().out
    assert one.studies[-1] != s and _trials(one, s) == trials
    assert one.ordinals == [1, 2]


def test_the_answer_only_form_writes_nothing(one):
    """The rule exists once: the check at the first trial is the answering form plus the tag."""
    import optuna
    study = optuna.create_study(storage=f"sqlite:///{one.tmp}/optuna_studies/q.db", study_name="q")
    assert wif._session_options_conflict(study, (1, 1)) is None
    assert wif.SESSION_OPTIONS_STUDY_ATTR not in study.user_attrs     # answered, not tagged
    wif._session_options_study_check(study, [1, 1], 0)
    assert study.user_attrs[wif.SESSION_OPTIONS_STUDY_ATTR] == [1, 1]
    assert wif._session_options_conflict(study, (1, 1)) is None
    assert "only under the session sets" in wif._session_options_conflict(study, None)


def _fail_only_study(r, name, state):
    """A study as main made it (no session tag) whose only trial did not complete."""
    import optuna
    st = optuna.create_study(storage=f"sqlite:///{r.tmp}/optuna_studies/{name}.db", study_name=name)
    t = st.ask()
    st.tell(t, state=getattr(optuna.trial.TrialState, state))
    return st


@pytest.mark.parametrize("state", ["FAIL", "PRUNED"])
def test_named_study_without_complete_trial_opens_fresh_as_main(one, state):
    """[s966a G1] As on main: a named study with no COMPLETE trial is skipped and the run goes on with a fresh one."""
    name = "window_opt_failonly"
    _fail_only_study(one, name, state)
    one.run([(_p(base.A), 4)], resume=name)                    # main/R1: goes on, fresh study
    assert one.studies and one.studies[-1] != name
    assert [t.state.name for t in _study(one, name).trials] == [state]   # untouched


# ================================================================ Beta X-M1-STEP1-ROWS R2 Q2: a study that cannot be read
def _auto(monkeypatch):
    real = wo.run_bayesian_optimization
    monkeypatch.setattr(wo, "run_bayesian_optimization", # the harness names a study; AUTO: none
                        lambda **k: real(**dict(k, study_name="" if k["study_name"] == "AUTO" else k["study_name"])))


def _locked_while_asked(m, r, name):
    """Beta's probe: the session question is asked while a second connection holds the store."""
    import sqlite3
    real = wif._session_options_conflict

    def asked(study, *a, **k):
        con = sqlite3.connect(r.tmp / "optuna_studies" / f"{name}.db", isolation_level=None)
        con.execute("BEGIN EXCLUSIVE")
        try:
            return real(study, *a, **k)
        finally:
            con.execute("ROLLBACK")
            con.close()
    m.setattr(wif, "_session_options_conflict", asked)


def _look_fails(m, call, path, first=1):
    """os.<call> of exactly `path` fails with EIO from its `first` call on."""
    import os
    real, seen = getattr(os, call), []

    def look(p=".", *a, **k):
        if p == path:
            seen.append(1)
            if len(seen) >= first:
                raise OSError(5, "Input/output error (made up)", p)
        return real(p, *a, **k)
    m.setattr(os, call, look)


@pytest.mark.parametrize("resume", ["named", "AUTO"])
@pytest.mark.parametrize("fault", ["locked store", "failed look at the file", "failed look at the folder"])
def test_a_study_that_cannot_be_read_is_never_replaced(one, monkeypatch, resume, fault):
    """[owner 2026-12-29, 7:56 AM] Stopped before any trial, no study opened in its place, nothing appended; the same
    start on the healthy store goes on in the original study."""
    if fault == "failed look at the folder" and resume == "named":
        pytest.skip("a named study is asked for by its file")
    one.run([(_p(base.A), 4)])
    s = one.studies[0]
    trials, stores = _trials(one, s), sorted(p.name for p in (one.tmp / "optuna_studies").iterdir())
    ordinals = list(one.ordinals)
    _auto(monkeypatch)
    resume = s if resume == "named" else resume
    time.sleep(1.1) # a fresh study would be named by the second
    with monkeypatch.context() as m:
        if fault == "locked store":
            _locked_while_asked(m, one, s)
        elif fault == "failed look at the file": # automatic: the first look sorts by age
            _look_fails(m, "stat", f"optuna_studies/{s}.db", first=1 if resume == s else 2)
        else:
            _look_fails(m, "listdir", "optuna_studies")
        with pytest.raises(wif.Step1SearchPreflightError) as told:
            one.run([(_p(base.B), 4)], resume=resume)
    words = {"locked store": "could not be read (OperationalError: database is locked)",  # [Beta R3 Q4]
             "failed look at the file": f"study file optuna_studies/{s}.db could not be checked (OSError: ",
             "failed look at the folder": "the folder optuna_studies could not be read (OSError: "}[fault]
    assert words in str(told.value) and "commit" not in str(told.value), told.value
    assert _trials(one, s) == trials and one.ordinals == ordinals
    assert sorted(p.name for p in (one.tmp / "optuna_studies").iterdir()) == stores
    one.run([(_p(base.B), 4)], resume=resume)
    assert len(_trials(one, s)) == len(trials) + 1 and one.ordinals == ordinals + [ordinals[-1] + 1]
    assert sorted(p.name for p in (one.tmp / "optuna_studies").iterdir()) == stores


def test_the_folder_is_read_once(one, monkeypatch):
    """[Beta R3 Q1] The listing succeeds and every later scan of the folder fails: the automatic choice uses the names
    it has and goes on in the original study."""
    one.run([(_p(base.A), 4)])
    s, stores = one.studies[0], sorted(p.name for p in (one.tmp / "optuna_studies").iterdir())
    _auto(monkeypatch)
    time.sleep(1.1)  # a fresh study would be named by the second
    with monkeypatch.context() as m:
        _look_fails(m, "scandir", "optuna_studies")
        _look_fails(m, "listdir", "optuna_studies", first=2)
        one.run([(_p(base.B), 4)], resume="AUTO")
    assert len(_trials(one, s)) == 2 and one.ordinals == [1, 2]
    assert sorted(p.name for p in (one.tmp / "optuna_studies").iterdir()) == stores


@pytest.mark.parametrize("damaged", ["{}", '{"name":'])  # the second: Beta R4 Q2
def test_a_damaged_trial_row_is_not_no_study(one, monkeypatch, damaged):
    """[s988a G2] Optuna answers a damaged trial row with a KeyError too, after the study was found: refused, no new
    study; the same start on the repaired row goes on in the original one."""
    import sqlite3
    one.run([(_p(base.A), 4)])
    s, stores = one.studies[0], sorted(p.name for p in (one.tmp / "optuna_studies").iterdir())
    con = sqlite3.connect(one.tmp / "optuna_studies" / f"{s}.db", isolation_level=None)
    rows = con.execute("SELECT param_id, distribution_json FROM trial_params").fetchall()
    assert rows
    con.execute("UPDATE trial_params SET distribution_json=? WHERE param_id=?", (damaged, rows[0][0]))
    _auto(monkeypatch)
    time.sleep(1.1) # a fresh study would be named by the second
    with pytest.raises(wif.Step1SearchPreflightError, match="could not be read") as told:
        one.run([(_p(base.B), 4)], resume="AUTO")
    assert "StopIteration" not in str(told.value) and (damaged == "{}" or "JSONDecodeError: " in str(told.value)), told.value
    assert sorted(p.name for p in (one.tmp / "optuna_studies").iterdir()) == stores and one.ordinals == [1]
    con.execute("UPDATE trial_params SET distribution_json=? WHERE param_id=?", (rows[0][1], rows[0][0]))
    con.close()
    one.run([(_p(base.B), 4)], resume="AUTO")
    assert len(_trials(one, s)) == 2 and one.ordinals == [1, 2]


@pytest.mark.parametrize("case", ["no study yet", "named file not there", "store of another name"])
def test_confirmed_absence_still_opens_a_fresh_study(one, monkeypatch, case):
    """As on main: a first run without any study, a named file that is not there, and (automatic) a store that was read
    and holds no study of its name."""
    import optuna
    _auto(monkeypatch)
    if case == "store of another name":
        (one.tmp / "optuna_studies").mkdir(exist_ok=True)
        optuna.create_study(storage=f"sqlite:///{one.tmp}/optuna_studies/window_opt_8.db", study_name="another")
    one.run([(_p(base.A), 4)], resume="window_opt_7" if case == "named file not there" else "AUTO")
    assert len(one.studies) == 1 and one.studies[0] not in ("window_opt_7", "window_opt_8")
    assert one.ordinals == [1]
