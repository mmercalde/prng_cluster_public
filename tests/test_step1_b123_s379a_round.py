"""B123 fix round s379a (owner 2026-12-14, R3 option (a); re-attack s376a R3, R9).

R3: the writing run's own trial that has no run record, and that no failed store
(record_failures) accounts for, counts as lost, like another run's (A2): it is no longer hidden
by the lookup's own-run exclusion, and it blocks the retry with a reason of the
B123_LOOKUP_RECORD_LOST family that names "this run's own" trial. An own trial whose store failed
(record_failures) keeps today's behaviour (s313a L-B). record_failures is keyed by row ordinal,
the trials by Optuna number: the failure's Optuna number is kept where the store failed
(Step1ChunkState.record_failure_trials) and handed to the writer.

R9: the WAITING exclusion of the lost-record doubt, pinned.

No GPU, no network, no host. Nothing here measures hit rate.
"""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "attack_s332a"))
import test_step1_b123_published_trial_config as base   # noqa: E402
import test_s332a_attack as atk                          # noqa: E402
import test_step1_b123_s370a_round as r370               # noqa: E402
import test_step1_b123_s375a_round as r375               # noqa: E402

wob, wif = base.wob, base.wif
A, B, C = base.A, base.B, base.C
A2 = atk.A2
root = base.root
OWN = "this run's own"


def _a_writes(root, stray, delete_own_record):
    """s376a R3 route (probe v9): A resumes s0 on checkpoint ck while B's binding of row 2 lands
    over A's (F1), and A publishes. delete_own_record: A's own stored run record is deleted from
    s0 just before A writes its settings file (not a record failure)."""
    # B160 and the owner's 2026-12-15 20:53 ruling refuse the modern
    # cross-study resume. The original interleaving below uses legacy data.
    base._check_modern_refusal_for_legacy_collision(root)
    ck_real = root.tmp / "ckpt"
    base._checkpoint_only(root, [(B, 3)], run_id="ck")
    s0 = root.studies[-1]
    base._checkpoint_only(root, [(C, 2)], run_id="other")
    s1 = root.studies[-1]
    ck_b = root.tmp / "ckpt_b"
    shutil.copytree(ck_real, ck_b, symlinks=True)
    with root.mp.context() as m:
        m.setenv("PRNG_CHECKPOINT_ROOT", str(ck_b))
        base._checkpoint_only(root, [(A2, 8, {"first_seed": 700})], run_id="ck",
                              resume=s1, resume_checkpoint="ck")
    b_binding = (atk._bind_dir(root, ck_b) / "2.json").read_bytes()
    b_id = json.loads(b_binding)["run_identity"]
    real_write = wob.write_row_run_binding
    a_ids = []

    def write_then_b_lands(checkpoint_dir, binding):
        real_write(checkpoint_dir, binding)
        if binding["record_trial_number"] == 2 and binding["checkpoint_run_id"] == "ck":
            a_ids.append(binding["run_identity"])
            (Path(checkpoint_dir) / wob.STEP1_ROW_RUNS_DIRNAME / "2.json").write_bytes(b_binding)
    real_rec = wif._b123_record_published_trials

    def rec(results, artifact, chunk):
        if delete_own_record:
            r375._delete_record_of(atk._studies(root) / f"{s0}.db", a_ids[0])
        if stray:
            (atk._studies(root) / "stray.db").write_bytes(b"x")
        return real_rec(results, artifact, chunk)
    with root.mp.context() as m:
        m.setattr(wob, "write_row_run_binding", write_then_b_lands)
        m.setattr(wif, "_b123_record_published_trials", rec)
        m.setattr(wif, "_flush_run_id", lambda: "ck")
        c = root.run([(A, 8, {"first_seed": 900})], resume=s0, resume_checkpoint="ck")
    assert a_ids and a_ids[0] != b_id
    return {"s0": s0, "s1": s1, "a_id": a_ids[0], "b_id": b_id}, c


def _row2_entries(root, c):
    e = atk._by_row(c["published_trials"], 2)
    data = json.loads(base._settings(root, e["generation_id"])[0].read_text())
    return e, data, [x for x in data["trials"] + data["unavailable"] if x["row_trial_number"] == 2]


# ====================== R3: the writer's own stored record deleted before it writes
def test_r3_own_record_deleted_all_readable_publishes_no_trial(root):
    ctx, c = _a_writes(root, stray=False, delete_own_record=True)
    e, data, ent = _row2_entries(root, c)
    assert data["run_record_failures"] == {}
    assert len(ent) == 1 and ent[0] in data["unavailable"], ent     # not B's trial (s376a R3)
    assert ent[0]["retry_checkpoint_run_id"] is None and ent[0]["retry_run_identity"] is None
    assert f"{ctx['s0']} trial" in ent[0]["reason"] and "has no run record" in ent[0]["reason"]
    assert e["settings_source"] == "unavailable", atk._show(e)


def test_r3_own_record_deleted_stray_blocks_retry(root):
    ctx, c = _a_writes(root, stray=True, delete_own_record=True)
    e, data, ent = _row2_entries(root, c)
    assert len(ent) == 1 and ent[0] in data["unavailable"], ent
    r = ent[0]
    assert r["retry_checkpoint_run_id"] is None and r["retry_run_identity"] is None, r
    assert r["reason"].startswith(f"{wob.B123_LOOKUP_RECORD_LOST}: {OWN} {ctx['s0']} trial "), r
    assert "stray.db unreadable" in r["reason"]
    assert e["settings_source"] == "unavailable"
    assert r370._later(root, ["stray.db"])["settings_source"] == "unavailable"
    # owner 2026-12-12 09:59: never another run's trial, also after A's study is lost
    end = r370._later(root, [f"{ctx['s0']}.db"])
    assert end["settings_source"] == "unavailable", atk._show(end)


@pytest.mark.parametrize("stray", [True, False], ids=["stray", "all_readable"])
def test_r3_control_own_record_kept_is_refused_as_before(root, stray):
    """Unchanged: with A's own record kept, the own clash (s359a) refuses row 2, with no retry."""
    _ctx, c = _a_writes(root, stray=stray, delete_own_record=False)
    _e, data, ent = _row2_entries(root, c)
    assert len(ent) == 1 and ent[0] in data["unavailable"], ent
    assert ent[0]["retry_checkpoint_run_id"] is None
    assert not ent[0]["reason"].startswith(wob.B123_LOOKUP_RECORD_LOST), ent[0]["reason"]


# ====================== R3: the ordinal -> Optuna number mapping
def test_r3_failure_maps_by_optuna_number_not_ordinal(root):
    """s313a L-B route with a failed own store, where the failure's row ordinal is not its Optuna
    number: the failure accounts for that trial, so the resumed checkpoint's rows are still found."""
    base._checkpoint_only(root, [(A2, 8)])
    seen = {}
    real = wob.write_published_trials_record

    def spy(*a, **k):
        seen.update(failures=dict(k.get("record_failures") or {}),
                    numbers=dict(k.get("record_failure_trial_numbers") or {}))
        return real(*a, **k)

    def fail(*a, **k):
        raise OSError("disk full")
    with root.mp.context() as m:
        m.setattr(wob, "step1_run_record", fail)
        m.setattr(wob, "write_published_trials_record", spy)
        c = root.run([(C, 2)], resume=root.studies[-1], resume_checkpoint="crashed")
    (ordinal, number), = seen["numbers"].items()
    assert set(seen["failures"]) == {ordinal} and ordinal != number, seen
    by_window = {t["window_size"]: t for t in c["published_trials"]}
    base.describes(by_window[A2["window_size"]], A2, settings_source="settings_file",
                   **base.thresholds(A2))
    assert by_window[C["window_size"]]["settings_source"] == "unavailable"


def test_r3_own_lost_trials_unit_cases():
    T = base._trial
    trials = [T(0), T(1), T(2, record=True), T(3, "WAITING"), T(4, "FAIL"), T(5)]
    own = [1, 2, 3, 4, 5]
    # nothing accounted for: every own trial without a record that is not only waiting
    assert wob._b123_own_lost_trials(trials, own, {}, {}) == [1, 4, 5]
    # a failure accounts for the trial of its Optuna number, not of its ordinal
    assert wob._b123_own_lost_trials(trials, own, {5: "x"}, {5: 1}) == [4, 5]
    assert wob._b123_own_lost_trials(trials, own, {1: "x"}, {1: 5}) == [1, 4]
    # a failure without a known number accounts for none
    assert wob._b123_own_lost_trials(trials, own, {1: "x"}, None) == [1, 4, 5]
    # a number kept for an ordinal that is not a failure accounts for none
    assert wob._b123_own_lost_trials(trials, own, {}, {1: 1}) == [1, 4, 5]
    # trials of other runs are never this check's
    assert wob._b123_own_lost_trials(trials, [], {}, {}) == []


# ====================== R9: the WAITING exclusion of the lost-record doubt
def test_r9_waiting_trial_is_not_a_lost_record():
    assert wob._B123Studies()._lost_records("s", {}, [base._trial(0, "WAITING")]) == []
