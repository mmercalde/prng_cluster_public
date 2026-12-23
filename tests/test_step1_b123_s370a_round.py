"""B123 fix round s370a (owner 2026-12-14 12:50; re-attack s369a R1, R4, R5).

F1 fix (b): when the writer's lookup read a run record that fails its own seal, whoever it seems to
name, and a study was unreadable, no retry is sealed (both retry fields null), and the reason opens
with B123_LOOKUP_RECORD_UNREADABLE. s369a's probe P1 is carried here (both cases).
P4 (s369a R4): the other run's record sits in a study that does not sort first; kills mutant X1.
Ceiling pin (s369a R5): both skip checks read _B123_SKIP_BOUND_MAX at call time; kills mutant X2.

F2 (s369a P2): a clashing record that is not visible to the writer when its lookup reads the
studies. s372a (owner 2026-12-14 13:32) pinned the open limit in the probe named
test_f2_limit_record_after_lookup_until_d4; d4 (row B166; s384a, ported by s409a; owner 2026-12-14
13:58 item 8) flipped it to test_f2_closed_second_run_on_a_held_folder_is_refused: the second run
is refused, no retry, never another run's trial.

No GPU, no network, no host. Nothing here measures hit rate.
"""
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "attack_s332a"))
import test_step1_b123_published_trial_config as base   # noqa: E402
import test_s332a_attack as atk                          # noqa: E402

wo, wob = base.wo, base.wob
A, B, C = base.A, base.B, base.C
A2 = atk.A2
root = base.root


# ================================================= s362a's F1 route, with a hook before C publishes
def _scenario(root, before_c=None, stray_unreadable=True):
    """As test_step1_b123_s363a_round._a_dies_before_publish_c_publishes (s362a's F1 route; copied
    from s369a's probe test_s369a_f1_probe.py::_scenario, unchanged): A's rows are in `ck`, the
    binding of row 2 names B, A's record (ck, 2, A) is in study s0, which C resumes."""
    # B160 and the owner's 2026-12-15 20:53 ruling refuse the modern
    # cross-study resume. The original interleaving below uses legacy data.
    base._check_modern_refusal_for_legacy_collision(root)
    ck_real = root.tmp / "ckpt"
    base._checkpoint_only(root, [(B, 3)], run_id="ck")                 # P0: row 1, study S0
    s0 = root.studies[-1]
    base._checkpoint_only(root, [(C, 2)], run_id="other")              # S1 for B
    s1 = root.studies[-1]
    ck_b = root.tmp / "ckpt_b"
    shutil.copytree(ck_real, ck_b, symlinks=True)
    with root.mp.context() as m:                                       # B, concurrent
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
    with root.mp.context() as m:                                       # A, dies before publish
        m.setattr(wob, "write_row_run_binding", write_then_b_lands)
        base._checkpoint_only(root, [(A, 8, {"first_seed": 900})], run_id="ck",
                              resume=s0, resume_checkpoint="ck")
    assert a_ids and a_ids[0] != b_id
    if stray_unreadable:
        (atk._studies(root) / "stray.db").write_bytes(b"x")
    ctx = {"s0": s0, "s1": s1, "a_id": a_ids[0], "b_id": b_id}
    with root.mp.context() as m:
        if before_c:
            before_c(root, m, ctx)
        c = root.run([(B, 4, {"first_seed": 300})], resume=s0, resume_checkpoint="ck")   # C
    return ctx, c


def _row2(root, c):
    e = atk._by_row(c["published_trials"], 2)
    data = json.loads(base._settings(root, e["generation_id"])[0].read_text())
    return e, [r for r in data["unavailable"] if r["row_trial_number"] == 2][0]


def _damage_record_of(db, identity):
    """Change seed_count inside the stored run record whose run_identity is `identity`: the
    record still names (ck, 2, identity) but no longer matches its own sha256."""
    con = sqlite3.connect(db)
    rows = con.execute("SELECT trial_user_attribute_id, value_json FROM trial_user_attributes "
                       "WHERE key = ?", (wob.STEP1_RUN_RECORD_ATTR,)).fetchall()
    n = 0
    for rid, vj in rows:
        r = json.loads(vj)
        if r.get("run_identity") == identity:
            r["seed_count"] = r["seed_count"] + 1
            con.execute("UPDATE trial_user_attributes SET value_json = ? WHERE "
                        "trial_user_attribute_id = ?", (json.dumps(r), rid))
            n += 1
    con.commit()
    con.close()
    assert n == 1, n


def _later(root, drop):
    for name in drop:
        (atk._studies(root) / name).unlink(missing_ok=True)
    return atk._by_row(wob.describe_published_generation()["published_trials"], 2)


# ===================================================== F1 fix (b): s369a P1, carried unchanged
@pytest.mark.parametrize("stray", [True, False], ids=["stray_unreadable", "all_readable"])
def test_p1_damaged_other_run_record(root, stray):
    """s369a P1. A's record (ck, 2, A) is damaged on disk before C publishes. No retry naming B's
    identity for A's rows; after the stray and A's study are gone the rows read unavailable
    (owner 2026-12-12 09:59: "never another run's trial")."""
    def damage(root, m, ctx):
        _damage_record_of(atk._studies(root) / f"{ctx['s0']}.db", ctx["a_id"])
    ctx, c = _scenario(root, before_c=damage, stray_unreadable=stray)
    e, r = _row2(root, c)
    assert r["retry_checkpoint_run_id"] is None and r["retry_run_identity"] is None, r
    if stray:
        # s370a: the reason says why no retry was sealed
        assert r["reason"].startswith(wob.B123_LOOKUP_RECORD_UNREADABLE + ":"), r["reason"]
        assert f"{ctx['s0']} trial" in r["reason"] and "stray.db unreadable" in r["reason"]
    later = _later(root, ["stray.db", f"{ctx['s0']}.db"])
    assert later["settings_source"] == "unavailable", atk._show(later)


def test_damaged_record_unit_cases():
    """_b123_damaged_lookup_record names the first record that fails its seal, in any study, and
    nothing for studies with intact records or without any."""
    class T:
        def __init__(self, n, attrs):
            self.number, self.user_attrs = n, attrs

    class S:
        def __init__(self, studies):
            self.studies = studies
    real = wob._b123_record_intact

    def intact(r):
        if r == "bad":
            raise ValueError("it does not match its own sha256")
    k = wob.STEP1_RUN_RECORD_ATTR
    try:
        wob._b123_record_intact = intact
        assert wob._b123_damaged_lookup_record(S(None)) is None
        assert wob._b123_damaged_lookup_record(S([("s", 0, {}, [T(0, {}), T(1, {k: "ok"})])])) is None
        got = wob._b123_damaged_lookup_record(S([("s", 0, {}, [T(0, {k: "ok"})]),
                                                 ("t", 0, {}, [T(4, None), T(5, {k: "bad"})])]))
        assert got.startswith("t trial 5 (") and "own sha256" in got, got
    finally:
        wob._b123_record_intact = real


# ============== F2 closed by d4 (s369a P2; owner 2026-12-14 13:32 pin, 13:58 item 8; s384a/s409a)
def test_f2_closed_second_run_on_a_held_folder_is_refused(root):
    """F2, CLOSED by d4 (owner 2026-12-14 13:58 item 8: "refused, no retry, never another run's
    trial"). Flipped from the s372a limit probe, which pinned the open limit: a second run on the
    checkpoint folder 'ck' while the first was alive sealed the other run's retry identity (B's),
    and the clash was invisible to the writer's lookup.

    Set-up (s369a P2 / s362a's F1 route, with the first run alive): P0 checkpoints rows into
    'ck' (study s0); 'other' makes study s1; A resumes 'ck' as a REAL process that fails its
    publication and stays alive, so it holds 'ck' (held until the process ends, item 3); a stray
    unreadable study is on the tree. Then the second runs, each a REAL process: B (resume of 'ck'
    with s1, the run whose binding replaced A's) and C (resume of 'ck' with s0, the run that
    published). Closed behaviour:
      - each is refused at once, non-zero exit, with the named B148 cause and A's pid
        (items 1, 5), before any trial: no binding, no retry, no record, no study write;
      - it is not retried (the refusal says so; the B148 cause is tested in test_d4_item5_*);
      - no generation is published, so no reader ever publishes another run's trial for these
        rows (owner 2026-12-12 09:59).
    """
    import hashlib
    import subprocess
    import time
    from utils import checkpoint_folder_lock as L
    base._checkpoint_only(root, [(B, 3)], run_id="ck")                 # P0: row 1, study S0
    s0 = root.studies[-1]
    base._checkpoint_only(root, [(C, 2)], run_id="other")              # S1 for B
    s1 = root.studies[-1]
    ck = root.tmp / "ckpt" / ".s172_checkpoint" / "ck"
    probe = Path(__file__).resolve().parent / "b123_d4_lock_probe.py"
    ready, a_log = root.tmp / "a.ready", open(root.tmp / "a.log", "w")
    a = subprocess.Popen([sys.executable, str(probe), "run", "--tmp", str(root.tmp),       # A
                          "--ckpt-root", str(root.tmp / "ckpt"), "--run-id", "ck",
                          "--resume-study", s0, "--resume-checkpoint", "ck", "--params", "A",
                          "--bidi", "8", "--first-seed", "900", "--checkpoint-only",
                          "--hold-after", "300", "--ready", str(ready)],
                         stdout=a_log, stderr=subprocess.STDOUT)
    try:
        end = time.time() + 180
        while not (ready.exists() and ready.stat().st_size):
            assert a.poll() is None and time.time() < end, \
                (root.tmp / "a.log").read_text()[-3000:]
            time.sleep(0.05)
        a_pid = json.loads(ready.read_text())["pid"]
        assert a_pid == a.pid
        (atk._studies(root) / "stray.db").write_bytes(b"x")

        def state():
            # checkpoint.lock by its stat, never opened (closing an fd of a lock file drops a
            # POSIX lock of the process that closes it; owner 2026-12-18 O1)
            out = {}
            for p in sorted(p for p in (*ck.rglob("*"), *atk._studies(root).rglob("*"))
                            if p.is_file()):
                st = p.stat()
                out[str(p)] = (("lock", st.st_ino, st.st_size, st.st_mtime_ns)
                               if p.name == L.CHECKPOINT_LOCK_NAME
                               else hashlib.sha256(p.read_bytes()).hexdigest())
            return out
        before = state()
        acc = root.tmp / base.rf.ACCUMULATOR_DIRNAME
        assert not (acc / base.rf.CURRENT_POINTER_NAME).exists()
        for who, study, params, extra in (("B", s1, "A", ["--checkpoint-only"]),
                                          ("C", s0, "B", [])):
            r = subprocess.run([sys.executable, str(probe), "run", "--tmp", str(root.tmp),
                                "--ckpt-root", str(root.tmp / "ckpt"), "--run-id", "ck",
                                "--resume-study", study, "--resume-checkpoint", "ck",
                                "--params", params, *extra],
                               capture_output=True, text=True, timeout=180)
            assert r.returncode != 0, (who, r.stdout[-2000:])
            assert f"REFUSED B148_CAUSE={L.B148_CAUSE_CHECKPOINT_FOLDER_BUSY}" in r.stderr, \
                (who, r.stderr[-3000:])
            assert f"pid {a_pid} is alive with the recorded start time" in r.stderr, who
            assert "it is not retried" in r.stderr and "RAN " not in r.stdout, who
            assert state() == before, who        # no binding, no retry, no record, no study write
        assert a.poll() is None                  # A was alive and held 'ck' throughout
        assert not (acc / base.rf.CURRENT_POINTER_NAME).exists()      # nothing published
        assert wob.describe_published_generation()["published_trials"] == []
    finally:
        a.kill()
        a.wait()
        a_log.close()


# =========================== P4: A's record in a study that does not sort first (kills mutant X1)
def test_p4_other_record_in_a_later_study(root):
    """s369a P4. s362a's F1 route, plus an empty study 'a_first' that sorts before every
    window_opt_* study and is loaded by the lookup (it says its trials store run records). No
    retry naming B's identity; the reason opens with B123_TWO_RUNS_BOUND_ROW and names A's trial.
    A check that looks only in the first loaded study (mutant X1) seals B's identity here."""
    import optuna

    def add_first(root, m, ctx):
        db = atk._studies(root) / "a_first.db"
        s = optuna.create_study(study_name="a_first", storage=f"sqlite:///{db}")
        s.set_user_attr(wob.STEP1_RUN_RECORDS_FROM_ATTR, 0)
    ctx, c = _scenario(root, before_c=add_first)
    e, r = _row2(root, c)
    assert r["retry_checkpoint_run_id"] is None and r["retry_run_identity"] is None, r
    assert r["reason"].startswith(wob.B123_TWO_RUNS_BOUND_ROW + ":"), r["reason"]
    assert f"run {ctx['a_id']}" in r["reason"], r["reason"]
    later = _later(root, ["stray.db", f"{ctx['s0']}.db"])
    assert later["settings_source"] == "unavailable", atk._show(later)


# ================================== ceiling pin: one constant on both routes (kills mutant X2)
def test_both_skip_checks_read_the_shared_ceiling(monkeypatch):
    """s369a R5 (owner 2026-12-14 08:53: "the same 2^31-2 ceiling"). With _B123_SKIP_BOUND_MAX set
    to 100, check_skip_bounds (sampler bounds) and _b123_check_window_fields (the --config-file
    pair) both refuse 101 and pass 100."""
    monkeypatch.setattr(wo, "_B123_SKIP_BOUND_MAX", 100)
    low = dict.fromkeys(wo._SKIP_BOUND_FIELDS, 5)         # the defaults go up to 250
    for field in wo._SKIP_BOUND_FIELDS:
        sb = wo.SearchBounds(**{**low, field: 100})
        assert sb.check_skip_bounds() is sb
        with pytest.raises(wo.SkipBoundsOutOfRangeError, match=f"{field}=101"):
            wo.SearchBounds(**{**low, field: 101}).check_skip_bounds()
    sessions = [["midday"]]
    assert wo._b123_check_window_fields({"skip_min": 100, "skip_max": 100}, "c.json",
                                        sessions) == (100, 100)
    for pair, named in (({"skip_min": 0, "skip_max": 101}, "skip_max=101"),
                        ({"skip_min": 101, "skip_max": 101}, "skip_min=101")):
        with pytest.raises(wo.IncompletePublishedSettingsError, match=named) as exc:
            wo._b123_check_window_fields(pair, "c.json", sessions)
        assert "from 0 to 100" in str(exc.value)
