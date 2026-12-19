"""B123 fix round s375a (owner 2026-12-14 14:53; re-attack s373a A2, option (a)).

A lost record (never stored, or deleted) blocks the retry like a damaged one. The lookup's
lost-record doubt (_B123Studies._lost_records) is not tied to the rows asked about, so any lost
record in the lookup blocks it while a study is unreadable; the reason opens with
B123_LOOKUP_RECORD_LOST, not B123_LOOKUP_RECORD_UNREADABLE.
Both s373a A2 routes are here as green tests of the new behaviour, and the owner's 13:32 reading
both ways (an unreadable study on its own keeps the retry; a damaged or lost record blocks it).

No GPU, no network, no host. Nothing here measures hit rate.
"""
import json
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "attack_s332a"))
import test_step1_b123_published_trial_config as base   # noqa: E402
import test_s332a_attack as atk                          # noqa: E402
import test_step1_b123_s370a_round as r370               # noqa: E402

wo, wob = base.wo, base.wob
A, B, C = base.A, base.B, base.C
root = base.root
K = wob.STEP1_RUN_RECORD_ATTR


def _delete_record_of(db, identity):
    """Delete the stored run record whose run_identity is `identity` (the trial stays)."""
    con = sqlite3.connect(db)
    rows = con.execute("SELECT trial_user_attribute_id, value_json FROM trial_user_attributes "
                       "WHERE key = ?", (K,)).fetchall()
    ids = [rid for rid, vj in rows if (json.loads(vj) or {}).get("run_identity") == identity]
    assert len(ids) == 1, ids
    con.execute("DELETE FROM trial_user_attributes WHERE trial_user_attribute_id = ?", (ids[0],))
    con.commit()
    con.close()


def _assert_blocked_by_lost(root, c, ctx):
    e, r = r370._row2(root, c)
    assert r["retry_checkpoint_run_id"] is None and r["retry_run_identity"] is None, r
    assert r["reason"].startswith(wob.B123_LOOKUP_RECORD_LOST + ":"), r["reason"]
    assert not r["reason"].startswith(wob.B123_LOOKUP_RECORD_UNREADABLE), r["reason"]
    assert f"{ctx['s0']} trial" in r["reason"] and "stray.db unreadable" in r["reason"], r["reason"]
    mid = r370._later(root, ["stray.db"])
    assert mid["settings_source"] == "unavailable", atk._show(mid)
    # owner 2026-12-12 09:59: never another run's trial, also after A's study is lost
    end = r370._later(root, [f"{ctx['s0']}.db"])
    assert end["settings_source"] == "unavailable", atk._show(end)


# ====================== A2, route 1: A's record row deleted from s0 before C runs (s373a D1)
def test_a2_lost_record_row_deleted_blocks_retry(root):
    def lose(root, m, ctx):
        _delete_record_of(atk._studies(root) / f"{ctx['s0']}.db", ctx["a_id"])
    ctx, c = r370._scenario(root, before_c=lose)
    _assert_blocked_by_lost(root, c, ctx)


# ======= A2, route 2: A's run record could not be stored (record-store failure; s373a D4)
def _scenario_a_record_fails(root):
    """r370._scenario (s362a's F1 route, stray unreadable), except that in A's run the store of
    the run record fails (Trial.set_user_attr raises for the run-record key). The binding of row 2
    is written first (inside make()), A's rows go into ck, A dies before publishing. Copied from
    s373a's probe (test_s373a_probe.py::_scenario_a_record_fails)."""
    import optuna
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
        base._checkpoint_only(root, [(r370.A2, 8, {"first_seed": 700})], run_id="ck",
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
    real_set = optuna.trial.Trial.set_user_attr

    def set_attr(self, key, value):
        if key == K:
            raise RuntimeError("s375a test: database is locked")
        return real_set(self, key, value)
    with root.mp.context() as m:
        m.setattr(wob, "write_row_run_binding", write_then_b_lands)
        m.setattr(optuna.trial.Trial, "set_user_attr", set_attr)
        base._checkpoint_only(root, [(A, 8, {"first_seed": 900})], run_id="ck",
                              resume=s0, resume_checkpoint="ck")
    assert a_ids and a_ids[0] != b_id
    (atk._studies(root) / "stray.db").write_bytes(b"x")
    c = root.run([(B, 4, {"first_seed": 300})], resume=s0, resume_checkpoint="ck")
    return {"s0": s0, "s1": s1, "a_id": a_ids[0], "b_id": b_id}, c


def test_a2_record_store_failed_blocks_retry(root):
    ctx, c = _scenario_a_record_fails(root)
    _assert_blocked_by_lost(root, c, ctx)


# ============ owner 13:32 reading, both ways (s373a D3 set-up: an own-run resume, row 1)
def _c1(root, unrelated_change=None):
    base._checkpoint_only(root, [(C, 2)], run_id="unrelated")
    unrelated = root.studies[-1]
    base._checkpoint_only(root, [(B, 3)], run_id="ck")
    s0 = root.studies[-1]
    if unrelated_change:
        unrelated_change(atk._studies(root) / f"{unrelated}.db")
    (atk._studies(root) / "stray.db").write_bytes(b"x")
    c = root.run([(A, 5, {"first_seed": 900})], resume=s0, resume_checkpoint="ck")
    e = atk._by_row(c["published_trials"], 1)
    data = json.loads(base._settings(root, e["generation_id"])[0].read_text())
    return unrelated, [x for x in data["unavailable"] if x["row_trial_number"] == 1][0]


def _edit_first_record(db, delete):
    con = sqlite3.connect(db)
    rid, vj = con.execute("SELECT trial_user_attribute_id, value_json FROM trial_user_attributes "
                          "WHERE key = ? ORDER BY trial_user_attribute_id", (K,)).fetchall()[0]
    if delete:
        con.execute("DELETE FROM trial_user_attributes WHERE trial_user_attribute_id = ?", (rid,))
    else:
        r = json.loads(vj)
        con.execute("UPDATE trial_user_attributes SET value_json = ? WHERE "
                    "trial_user_attribute_id = ?", (json.dumps({**r, "seed_count": 1 + r["seed_count"]}), rid))
    con.commit()
    con.close()


def test_1332_unreadable_study_alone_keeps_retry(root):
    _u, r = _c1(root)
    assert r["retry_checkpoint_run_id"] == "ck" and wob._b123_is_run_identity(r["retry_run_identity"]), r


def test_1332_damaged_unrelated_record_blocks_retry(root):
    _u, r = _c1(root, lambda db: _edit_first_record(db, delete=False))
    assert r["retry_checkpoint_run_id"] is None and r["retry_run_identity"] is None, r
    assert r["reason"].startswith(wob.B123_LOOKUP_RECORD_UNREADABLE + ":"), r["reason"]


def test_lost_unrelated_record_blocks_retry(root):
    """Scope (owner 14:53): the lookup's lost-record doubt is not tied to these rows, so a lost
    record in an unrelated run's study blocks the retry too (the F1 cost, s375a)."""
    u, r = _c1(root, lambda db: _edit_first_record(db, delete=True))
    assert r["retry_checkpoint_run_id"] is None and r["retry_run_identity"] is None, r
    assert r["reason"].startswith(wob.B123_LOOKUP_RECORD_LOST + ":"), r["reason"]
    assert f"{u} trial" in r["reason"], r["reason"]


# ============================================================================ unit cases
def test_lost_lookup_record_unit_cases():
    """_b123_lost_lookup_record names the first trial that the lookup's own _lost_records names,
    in any study, and nothing when there is none or nothing was loaded."""
    class St:
        name = "COMPLETE"

    class T:
        def __init__(self, n, attrs):
            self.number, self.user_attrs, self.state = n, attrs, St()
    s = wob._B123Studies(own=("mine", {3}))
    s.studies = None
    assert wob._b123_lost_lookup_record(s) is None
    s.studies = [("a", 0, {}, [T(0, {K: "r"})]), ("mine", 0, {}, [T(3, {})])]
    assert wob._b123_lost_lookup_record(s) is None          # own trial: record_failures route
    s.studies.append(("b", 0, {wob.STEP1_RUN_RECORDS_FROM_ATTR: 2}, [T(1, {}), T(2, {}), T(4, {})]))
    got = wob._b123_lost_lookup_record(s)
    assert got.startswith("b trial 2: it has no run record"), got
