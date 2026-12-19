"""Attack s332a on the B123 fix round s326a (package_s326a.diff, sha256 eb06ea87..., on main e8a4953).

Each test states what SHOULD hold. A red test is a break; tests named `hold_` or `control_` are
expected green. No GPU, no network, no host. Nothing here measures hit rate.

Owner 2026-12-12 09:59: "When the run's own study file or trial row cannot be found, the settings
read "unavailable"; never another run's trial."
Owner 2026-12-12 13:57 item 3: "B123 F5: yes, refuse skip bounds above 2^31-1."
"""
import contextlib
import io
import json
import os
import shutil
import sys
import types
from pathlib import Path

import optuna
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_step1_b123_published_trial_config as base   # noqa: E402

wo, wob, wif, rf = base.wo, base.wob, base.wif, base.rf
A, B, C = base.A, base.B, base.C
A2 = {**A, "forward_threshold": 0.45, "reverse_threshold": 0.47}   # A's window, other thresholds
root = base.root                                          # the package's own fixture, unchanged
INT32_MAX = 2 ** 31 - 1


def _studies(root):
    return root.tmp / "optuna_studies"


def _bind_dir(root, ckpt_root, ck="ck"):
    return ckpt_root / ".s172_checkpoint" / ck / wob.STEP1_ROW_RUNS_DIRNAME


def _by_row(entries, row):
    return [t for t in entries if t["row_trial_number"] == row][0]


def _show(e):
    return (e["settings_source"], e["study_name"], e["trial_number"], e["forward_threshold"],
            e["reverse_threshold"], e["settings_unavailable_reason"])


# ======================================================================= L-H: concurrent runs
def _two_processes_resume_one_checkpoint(root, stray_unreadable):
    """Two Step 1 processes resume checkpoint `ck` at the same time: A (study S0) and B (study
    S1). Both recover the same members, so both give their next trial row number 2. Each binds
    row 2 before its sieve; B's write lands after A's, so the binding names B. A's flush is the
    last one, so the rows of row 2 are A's (window A, A's thresholds). B's trial (window A, the
    same counts, thresholds A2) finished before A publishes.

    Modelled in one test process: P0 makes `ck` (row 1). B resumes a COPY of `ck` under another
    checkpoint root (the same recovered state A sees; no lock exists to stop B,
    utils/checkpoint_d6_2.py has no flock/O_EXCL) and never publishes; its record goes to the
    shared study folder. A then resumes the real `ck`; right after A's own binding of row 2 is
    written, B's binding file is written over it, as B's later write would be.
    Returns (A's study, B's study, B's identity, A's identity, A's published entry of row 2)."""
    # B160 and the owner's 2026-12-15 20:53 ruling refuse the modern
    # cross-study resume. The original interleaving below uses legacy data.
    base._check_modern_refusal_for_legacy_collision(root)
    ck_real = root.tmp / "ckpt"
    base._checkpoint_only(root, [(B, 3)], run_id="ck")                 # P0: row 1, study S0
    s0 = root.studies[-1]
    base._checkpoint_only(root, [(C, 2)], run_id="other")              # a study for B: S1
    s1 = root.studies[-1]
    ck_b = root.tmp / "ckpt_b"
    shutil.copytree(ck_real, ck_b, symlinks=True)
    with root.mp.context() as m:                                       # B, concurrent
        m.setenv("PRNG_CHECKPOINT_ROOT", str(ck_b))
        base._checkpoint_only(root, [(A2, 8, {"first_seed": 700})], run_id="ck",
                              resume=s1, resume_checkpoint="ck")
    b_binding = (_bind_dir(root, ck_b) / "2.json").read_bytes()
    b_id = json.loads(b_binding)["run_identity"]
    assert root.ordinals[-1] == 2

    real_write = wob.write_row_run_binding
    a_ids = []

    def write_then_b_lands(checkpoint_dir, binding):
        real_write(checkpoint_dir, binding)
        if binding["record_trial_number"] == 2 and binding["checkpoint_run_id"] == "ck":
            a_ids.append(binding["run_identity"])
            (Path(checkpoint_dir) / wob.STEP1_ROW_RUNS_DIRNAME / "2.json").write_bytes(b_binding)
    stray = _studies(root) / "stray.db"
    if stray_unreadable:
        stray.write_bytes(b"x")
    with root.mp.context() as m:                                       # A
        m.setattr(wob, "write_row_run_binding", write_then_b_lands)
        c = root.run([(A, 8, {"first_seed": 900})], resume=s0, resume_checkpoint="ck")
    assert root.ordinals[-1] == 2 and a_ids and a_ids[0] != b_id
    return s0, s1, b_id, a_ids[0], _by_row(c["published_trials"], 2)


def test_hold_concurrent_resume_writer_alone_reads_unavailable(root):
    """The writer of A sees its own record (A's identity) beside B's: A's own trial is a doubt
    against the binding, so nothing is taken. SHOULD: unavailable. (Expected green.)"""
    s0, s1, b_id, a_id, e = _two_processes_resume_one_checkpoint(root, stray_unreadable=False)
    assert e["settings_source"] == "unavailable", _show(e)


def test_lh_concurrent_resume_then_retry_after_own_study_removed_takes_other_runs_trial(root):
    """The F3 route of s320a, reached through two concurrent resumes of one checkpoint.
    A's writer refuses (a study is unreadable) and seals a retry naming the run identity the
    binding names at that moment: B's, not A's. Later the stray study is gone and A's own study
    file is removed (the F1 removal that the owner's 09:59 ruling covers: "When the run's own
    study file ... cannot be found, the settings read unavailable"). The reader's retry looks up
    B's identity; A's record, the only doubt, is gone; B's trial (thresholds A2) fits A's rows by
    window, seed range and counts, and is taken.
    SHOULD: unavailable (the rows are A's; B's trial is another run's)."""
    s0, s1, b_id, a_id, e = _two_processes_resume_one_checkpoint(root, stray_unreadable=True)
    # s359a: the measured route had the writer seal a retry with B's identity here
    # (retry_run_identity == b_id, reason "... looked up again ..."). After the fix (owner
    # 2026-12-12 16:24 item 2) the writer refuses with no retry; the SHOULD below is unchanged.
    assert e["settings_source"] == "unavailable" and \
        e["settings_unavailable_reason"].startswith(wob.B123_TWO_RUNS_BOUND_ROW), _show(e)
    gid = e["generation_id"]
    refusal = [r for r in json.loads(base._settings(root, gid)[0].read_text())["unavailable"]
               if r["row_trial_number"] == 2][0]
    assert refusal["retry_checkpoint_run_id"] is None and refusal["retry_run_identity"] is None
    assert a_id != b_id
    (_studies(root) / "stray.db").unlink()
    (_studies(root) / f"{s0}.db").unlink()                      # A's own study file is removed
    later = _by_row(wob.describe_published_generation()["published_trials"], 2)
    assert later["settings_source"] == "unavailable", _show(later)


def test_lh_concurrent_resume_then_retry_with_own_trial_row_gone_takes_other_runs_trial(root):
    """Same route, but A's study file stays and only A's trial row of row number 2 is lost (the
    other half of the 09:59 words: "or trial row cannot be found"; modelled by deleting the
    trial's run-record attribute row, which is what a study put back from a copy taken before
    A's trial lacks). SHOULD: unavailable."""
    import sqlite3
    s0, s1, b_id, a_id, e = _two_processes_resume_one_checkpoint(root, stray_unreadable=True)
    (_studies(root) / "stray.db").unlink()
    con = sqlite3.connect(_studies(root) / f"{s0}.db")
    rows = con.execute("SELECT trial_id, value_json FROM trial_user_attributes WHERE key = ?",
                       (wob.STEP1_RUN_RECORD_ATTR,)).fetchall()
    gone = [tid for tid, v in rows if json.loads(v).get("run_identity") == a_id]
    assert len(gone) == 1
    for table in ("trial_user_attributes", "trial_system_attributes", "trial_params",
                  "trial_values", "trial_intermediate_values", "trial_heartbeats"):
        try:
            con.execute(f"DELETE FROM {table} WHERE trial_id = ?", (gone[0],))
        except sqlite3.OperationalError:
            pass
    con.execute("DELETE FROM trials WHERE trial_id = ?", (gone[0],))
    con.commit()
    con.close()
    later = _by_row(wob.describe_published_generation()["published_trials"], 2)
    assert later["settings_source"] == "unavailable", _show(later)


# =============================================================== identity: random and recorded
def test_hold_each_run_gets_a_fresh_random_identity_recorded_in_record_and_binding(root):
    """Two fresh runs in one process share the checkpoint id (_FLUSH_RUN_ID_DEFAULT is fixed at
    import) but not the run identity; each identity is uuid4 (version nibble 4), sealed in the
    run record and in the binding of its row number."""
    import uuid
    ids = []
    for params in (A, B):
        base._checkpoint_only(root, [(params, 3)], run_id="same")
        trial = [t for t in wob.read_study_snapshot(_studies(root) / f"{root.studies[-1]}.db")[2]
                 if t.number == 0][0]
        rec = trial.user_attrs[wob.STEP1_RUN_RECORD_ATTR]
        bind = json.loads((_bind_dir(root, root.tmp / "ckpt", "same") / "1.json").read_text())
        assert wob._b123_seal_fits(rec) and wob._b123_seal_fits(bind)
        assert rec["run_identity"] == bind["run_identity"]
        assert uuid.UUID(hex=rec["run_identity"]).version == 4
        ids.append(rec["run_identity"])
    assert ids[0] != ids[1]


def test_hold_normal_resume_twice_still_publishes_from_the_settings_file(root):
    """Two crashed runs in a row on one checkpoint, then a run that publishes: every earlier row
    number keeps the trial of the run that wrote it, from the settings file."""
    base._checkpoint_only(root, [(A2, 8)], run_id="ck")
    s = root.studies[0]
    base._checkpoint_only(root, [(B, 3)], run_id="ck", resume=s, resume_checkpoint="ck")
    c = root.run([(C, 2)], resume=s, resume_checkpoint="ck")
    for row, params in ((1, A2), (2, B), (3, C)):
        t = _by_row(c["published_trials"], row)
        base.describes(t, params, settings_source="settings_file", **base.thresholds(params))


def test_hold_a_reused_checkpoint_id_without_resume_does_not_inherit_old_bindings(root):
    """A fresh run that reuses a checkpoint id (same PRNG_CHECKPOINT_RUN_ID) rebinds every row
    number it writes; the older run's trial of row 1 is never taken for the new rows."""
    base._checkpoint_only(root, [(A2, 8)], run_id="ck")
    with root.mp.context() as m:
        m.setattr(wif, "_flush_run_id", lambda: "ck")
        try:
            c = root.run([(A, 8, {"first_seed": 900})])
        except Exception as exc:                      # a refusal of the reused id is also safe
            pytest.skip(f"fresh run with a reused checkpoint id refused: {type(exc).__name__}")
    t = _by_row(c["published_trials"], 1)
    assert t["settings_source"] == "unavailable" or t["forward_threshold"] == A["forward_threshold"], \
        _show(t)


# ======================================================================= F5: bounds and routes
def _cfg(**skip):
    return {**base.NO_SKIP, "forward_threshold": 0.5, **skip}


# [s367a, owner 2026-12-14 08:53] the --config-file edge is now 2^31-2 (KERNEL_MAX); 2^31-1 is refused
@pytest.mark.parametrize("skip", [{"skip_max": INT32_MAX - 1},
                                  {"skip_min": INT32_MAX - 1, "skip_max": INT32_MAX - 1},
                                  {"skip_min": 0, "skip_max": INT32_MAX - 1}],
                         ids=["max_at_edge", "both_at_edge", "zero_to_edge"])
def test_hold_f5_config_file_int32_max_is_dispatched(root, skip):
    seen = base._reuse(root, _cfg(**skip))
    want = (skip.get("skip_min", 0), skip["skip_max"])
    assert (seen["config"].skip_min, seen["config"].skip_max) == want


@pytest.mark.parametrize("skip", [{"skip_max": INT32_MAX}, {"skip_min": INT32_MAX, "skip_max": INT32_MAX},
                                  {"skip_max": 2 ** 31}, {"skip_min": 2 ** 31, "skip_max": 2 ** 31},
                                  {"skip_min": 2 ** 31}, {"skip_min": -1}, {"skip_max": -1},
                                  {"skip_min": -1, "skip_max": INT32_MAX},
                                  {"skip_min": -2 ** 31, "skip_max": 5},
                                  {"skip_max": 2 ** 64}, {"skip_max": True},
                                  {"skip_max": 50.0}, {"skip_max": "50"}, {"skip_max": None}],
                         ids=["max_2^31-1", "both_2^31-1", "max_2^31", "both_2^31", "min_2^31_alone", "min_-1", "max_-1",
                              "min_-1_max_edge", "min_int32_min", "max_2^64", "max_bool",
                              "max_float", "max_str", "max_null"])
def test_hold_f5_config_file_out_of_range_is_refused_before_a_coordinator(root, skip):
    with pytest.raises(wo.IncompletePublishedSettingsError):
        base._reuse(root, _cfg(**skip))
    assert "coordinator" not in root.seen


def _bounds():
    return wo.SearchBounds.from_config(str(Path(base.__file__).resolve().parents[1]
                                           / "distributed_config.json"))


def _study_with(tmp_path, monkeypatch, bounds, ctx):
    """The real study body (run_optimization) with a stub objective; returns the skip pairs the
    objective (the sieve) was given. As s320a's `_warm_start_study`."""
    (tmp_path / "optuna_studies").mkdir()
    monkeypatch.setattr(wob, "_OPTUNA_STORAGE_BASE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    seen = []

    class Res:
        def __init__(self, config):
            self.config, self.iteration = config, 0
            self.bidirectional_survivors, self.bidirectional_count = [], 0
            self.forward_count = self.reverse_count = 0

        def to_dict(self):
            return {"skip_min": self.config.skip_min, "skip_max": self.config.skip_max}

    def objective(config, optuna_trial=None):
        seen.append((config.skip_min, config.skip_max))
        return Res(config)
    err = None
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            wob.OptunaBayesianSearch(n_startup_trials=1, seed=0).run_optimization(
                objective, bounds, 2, types.SimpleNamespace(score=lambda r: 1.0),
                sampler=optuna.samplers.RandomSampler(seed=0), sampler_metadata={"strategy": "t"},
                trse_context_file=str(tmp_path / "no_trse.json"), trial_history_context=ctx)
        except Exception as e:                                    # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
    return seen, err


@pytest.mark.xfail(strict=True, reason="B146 open: warm-start pin above 2^31-1 not yet refused (owner 12-12 13:57 item 3)")
def test_f5_warm_start_pin_above_int32_reaches_the_sieve(tmp_path, monkeypatch):
    """--warm-start-skip-min 10 --warm-start-skip-max 2147483648 (an ordered pair; not s320a F4's
    inverted pair) without --deliver-skip-range: the enqueued value reaches the objective, then
    sieve_gpu_worker.py:214 casts it with cp.int32. SHOULD (owner 13:57 item 3): refused.
    ALREADY RECORDED as part of s326a's proposed F4 row ("refuse an inverted or out-of-int32 pin
    pair"), which the owner gave its own row (13:57 item 4)."""
    ctx = {"warm_start_window": 8, "warm_start_offset": 25, "warm_start_skip_min": 10,
           "warm_start_skip_max": 2 ** 31, "warm_start_fwd_thresh": 0.71,
           "warm_start_rev_thresh": 0.47, "warm_start_session_idx": 1}
    seen, err = _study_with(tmp_path, monkeypatch, _bounds(), ctx)
    assert all(hi <= INT32_MAX for _lo, hi in seen), (seen, err)


def test_f5_sampler_bounds_above_int32_reach_the_sieve(tmp_path, monkeypatch):
    """The sampler's skip bounds come from distributed_config.json (SearchBounds.from_config) with
    no upper check. A skip_max range above 2^31-1 there is sampled and sent to the objective.
    SHOULD (owner 13:57 item 3, "refuse skip bounds above 2^31-1"): refused before any sieve.
    Reaching it needs an edit of distributed_config.json (today 10..250)."""
    b = _bounds()
    b.min_skip_max, b.max_skip_max = 2 ** 31, 2 ** 31 + 100
    seen, err = _study_with(tmp_path, monkeypatch, b, None)
    # s382a (Gemini 6): the refusal itself is required; `all(...)` over an empty `seen` passed
    # on any crash before trial 0 (as tests/test_step1_b123_s359a_round.py:194)
    assert seen == [] and err and err.startswith("SkipBoundsOutOfRangeError"), (seen, err)


def test_control_sampler_bounds_in_range_reach_the_sieve(tmp_path, monkeypatch):
    seen, err = _study_with(tmp_path, monkeypatch, _bounds(), None)
    assert seen and all(10 <= hi <= 250 for _lo, hi in seen) and err is None, (seen, err)
