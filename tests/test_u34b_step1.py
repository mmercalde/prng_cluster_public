"""U-34 option (b) CPU build, brief s365a (continuation of s356a): the allocation's
Step 1 side, the next-open sweep and the open refusals, on design note v6.

CPU only (CUDA_VISIBLE_DEVICES=""); real coordinator, real loopback sockets, stub
sink, real local processes for the sweep (a dummy whose argv[1] ends in
miner/range_miner_worker.py and sleeps), no GPU, no rig. Each test is named after
the item it covers and FAILS when only that item is reverted (READY_s365a.md).

Run:
    source ~/venvs/torch/bin/activate
    CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_u34b_step1.py \
        --basetemp=<dir outside the worktree>
"""
import hashlib
import itertools
import json
import math
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tests"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import miner.allocation as A                                   # noqa: E402
import miner.range_miner_coordinator as COORD                  # noqa: E402
import miner.range_miner_protocol as P                         # noqa: E402
from test_u34b_allocation import (_alloc, _AllocWorker,        # noqa: E402
                                  _run_trial_async)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
_PROCS = []


@pytest.fixture(autouse=True)
def _kill_dummies():
    yield
    for p in _PROCS:
        try:
            p.kill()
            p.wait(5)
        except Exception:                                      # noqa: BLE001
            pass
    _PROCS.clear()


_DUMMY_SEQ = itertools.count()
# [s403a F5] the next-open sweep scans every process on the box, so two copies of
# this suite running at once would each reap the OTHER copy's dummies when the
# allocation tokens are fixed strings (seen: 8 lanes, test_a12_* red in several).
# Each run's tokens are its own.
_AIDSFX = f"_{os.getpid()}_{os.urandom(3).hex()}"


def _dummy_worker_path(tmp):
    """[s403a F5] ONE dummy file per call (per spawn). Rewriting one shared file
    with open(..., "w") on every spawn could truncate it while an earlier
    interpreter was still reading it; that process then ran an empty script and
    exited 0 (ATTACK_s401a F5: test_a12 red when two copies run at once). The
    path still ends `miner/range_miner_worker.py`, as the sweep's match needs."""
    d = os.path.join(str(tmp), f"fakeroot{next(_DUMMY_SEQ)}", "miner")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "range_miner_worker.py")
    with open(p, "x") as f:
        f.write("import time\nwhile True:\n    time.sleep(0.2)\n")
    return p


def _spawn_dummy(tmp, aid, inc=1, decoy=False):
    path = _dummy_worker_path(tmp)
    if decoy:   # same tokens, path NOT argv[1]: must never match (v6 [v5.1 R2])
        argv = [sys.executable, "-c", "import time\nwhile True: time.sleep(0.2)",
                path, "--allocation-id", aid, "--incarnation", str(inc)]
    else:
        argv = [sys.executable, path, "--allocation-id", aid, "--incarnation", str(inc)]
    p = subprocess.Popen(argv)
    _PROCS.append(p)
    deadline = time.time() + 5
    while time.time() < deadline:            # wait for exec, so cmdline is final
        ident = A.read_proc_identity(p.pid)
        if ident and ident[0][:2] == argv[:2]:
            break
        time.sleep(0.02)
    return p


def _dead_pid():
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def _write_record(d, rec, report=None):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, A.RECORD_FILE), "w") as f:
        json.dump(rec, f)
    if report is not None:
        with open(os.path.join(d, A.CLOSE_REPORT_FILE), "w") as f:
            json.dump(report, f)


def _gone(p, timeout=8.0):
    try:
        p.wait(timeout)
        return True
    except subprocess.TimeoutExpired:
        return False


def _new_alloc(root, name="new", **kw):
    kw.setdefault("reaper_deadline_s", 3.0)
    kw.setdefault("install_sigterm", False)
    kw.setdefault("grace_s", 1.0)
    kw.setdefault("post_kill_check_s", 1.0)
    return A.Allocation(os.path.join(str(root), name), **kw)


def _ledger(tmp, run_id="R1", committed=True, delivery="done", cleanup="done"):
    db = os.path.join(str(tmp), "stg", "miner_ledger.db")
    os.makedirs(os.path.dirname(db), exist_ok=True)
    led = COORD.MinerLedger(db)
    led.create_trial(run_id, 1)
    with sqlite3.connect(db) as c:
        c.execute("UPDATE trials SET state=?, commit_delivery_status=?, "
                  "commit_cleanup_status=? WHERE run_id=?",
                  ("committed" if committed else "aborted", delivery, cleanup, run_id))
    return db


def _hold(db, run_id="Rx"):
    with sqlite3.connect(db) as c:
        c.execute("INSERT INTO reservations (event_id, run_id, stripe_id, attempt, "
                  "sub_index, staging_generation, size_bytes, status, created_at) "
                  "VALUES (?,?,?,?,?,?,?, 'held', ?)",
                  (f"{run_id}:ev", run_id, "s0", 0, 0, 0, 10, time.time()))


class _Between:
    """An allocation after one committed trial R1, everything clean: the seven
    checks pass. Each failure arm spoils exactly one thing."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.db = _ledger(tmp)
        self.a = _alloc(tmp, reaper_deadline_s=3.0)
        self.a.open(workers=[{"worker_id": "h:gpu0"}])
        self.a.set_alive_probe("h:gpu0", lambda: True)
        assert self.a.begin_trial()["boundary_seq"] == 0          # first trial
        self.reserved = self.a.reserve_boundary("R1", 1)
        self.prov = os.path.join(str(tmp), "stg", "threshold_provenance_R1.json")
        with open(self.prov, "wb") as f:
            f.write(b'{"run_id": "R1", "validated": true}')
        self.sha = hashlib.sha256(open(self.prov, "rb").read()).hexdigest()
        dead = threading.Thread(target=lambda: None)
        dead.start()
        dead.join()
        self.a.keep_readers("R1", [("c1", dead)])
        self.result = {"run_id": "R1", "state": "committed", "committed": True,
                       "allocation": {
                           "ledger_db_path": self.db,
                           "teardown": {"executors_shut_down": True,
                                        "orphan_fetch_residual": 0,
                                        "readers_alive_at_teardown": 0},
                           "end_frames": {"h:gpu0": {"frame": "trial_complete",
                                                     "reason": "trial_complete"}},
                           "provenance_path": self.prov,
                           "provenance_sha256": self.sha,
                           "provenance_written_before_end_frame": True,
                           "reserved": self.reserved}}

    def hand_over(self, ok=True, **ingest):
        self.a.note_trial_result(self.result)
        ingest.setdefault("checkpoint_note", "no_accumulator")
        ingest.setdefault("decided_provenance_sha256", self.sha)
        self.a.record_ingest("R1", ok, **ingest)


def _assert_voided(a, check):
    assert a.reserved is None
    voids = [b for b in a.boundary_history if b.get("state") == "void"]
    assert voids and voids[-1]["void_check"].startswith(check), a.boundary_history
    assert a.is_closing()
    assert a.primary_cause["kind"] == "between_trial_check_failed", a.primary_cause
    assert a.admissible_tuple()["boundary_seq"] == 0      # never made admissible


# ===========================================================================
# begin_trial: the seven checks of v6 Q9, promote and void (3.5)
# ===========================================================================
def test_begin_trial_promotes_after_seven_checks(tmp_path):
    b = _Between(tmp_path)
    b.hand_over()
    tup = b.a.begin_trial()
    assert tup == {k: b.reserved[k] for k in tup}                 # no field changes
    assert tup["boundary_seq"] == 1 and tup["run_id"] == "R1"
    assert b.a.admissible_tuple() == tup and b.a.reserved is None
    assert [c["ok"] for c in b.a.between_trial_checks[-1]["checks"]] == [True] * 7
    # a second begin_trial with no new trial result is refused (no blind promote)
    with pytest.raises(A.BetweenTrialCheckFailed) as ei:
        b.a.begin_trial()
    assert ei.value.check == "0_trial_result"
    b.a.close()


def _spoil(b, check):
    if check == "0_reserved_tuple":
        b.a.void_reserved("test")            # the last trial reserved nothing
        b.a.boundary_history[-1]["state"] = "void"
    elif check == "1_commit_read_back":
        with sqlite3.connect(b.db) as c:
            c.execute("UPDATE trials SET commit_delivery_status='failed'")
    elif check == "3_held_reservations_zero":
        _hold(b.db, "R_other")               # another run's: the sum is global
    elif check == "4_old_coordinator_stopped":
        ev = threading.Event()
        th = threading.Thread(target=ev.wait, daemon=True)
        th.start()
        b._release = ev
        b.a.keep_readers("R1", [("c9", th)])
    elif check == "5_listener_same_and_open":
        b.a.listener.close()
    elif check == "6_workers_alive":
        b.a.set_alive_probe("h:gpu0", lambda: "exited 1")
    elif check == "7_per_run_provenance":
        with open(b.prov, "ab") as f:
            f.write(b" ")


@pytest.mark.parametrize("check", ["0_reserved_tuple", "1_commit_read_back",
                                   "2_ingest_and_checkpoint",
                                   "3_held_reservations_zero",
                                   "4_old_coordinator_stopped",
                                   "5_listener_same_and_open", "6_workers_alive",
                                   "7_per_run_provenance"])
def test_begin_trial_voids_and_closes_on_each_check(tmp_path, check):
    b = _Between(tmp_path)
    _spoil(b, check)
    b.hand_over(ok=(check != "2_ingest_and_checkpoint"),
                **({"error": "injected OSError"} if check == "2_ingest_and_checkpoint" else {}))
    with pytest.raises(A.BetweenTrialCheckFailed) as ei:
        b.a.begin_trial()
    assert ei.value.check == check, (ei.value.check, ei.value.detail)
    if check != "0_reserved_tuple":
        _assert_voided(b.a, check)
    out = b.a.close()
    assert out["primary_cause"]["kind"] == "between_trial_check_failed"
    if getattr(b, "_release", None):
        b._release.set()


def test_a26_kept_reader_reobserved_at_begin_trial(tmp_path):
    """A26 rest [v5 G6, v6 Q5]: a reader alive at teardown that ends before
    begin_trial() passes check 4 (re-observed, not the snapshot); an evicted
    handle leaves the list only once observed dead; one still alive fails."""
    b = _Between(tmp_path)
    ev = threading.Event()
    th = threading.Thread(target=ev.wait, daemon=True)
    th.start()
    b.a.keep_readers("R1", [("c1", th)])
    b.result["allocation"]["teardown"]["readers_alive_at_teardown"] = 1   # snapshot
    b.a.note_evicted_reader("c2", th, "eof")
    ev.set()
    th.join(2)
    b.hand_over()
    assert b.a.begin_trial()["boundary_seq"] == 1
    assert b.a.evicted_readers == []
    b.a.close()
    # (i) still alive at the check: fails and names it
    b2 = _Between(tmp_path / "two")
    ev2 = threading.Event()
    th2 = threading.Thread(target=ev2.wait, daemon=True)
    th2.start()
    b2.a.note_evicted_reader("c7", th2, "read_deadline")
    b2.hand_over()
    with pytest.raises(A.BetweenTrialCheckFailed) as ei:
        b2.a.begin_trial()
    assert ei.value.check == "4_old_coordinator_stopped" and "c7" in ei.value.detail
    ev2.set()
    b2.a.close()


def test_a15_record_ingest_ok_read_from_checkpoint_state(tmp_path):
    """A15 [v4 Q5a, v5 N4]: null checkpoint fields need a checkpoint_note; a null
    after an earlier recorded sequence is a failure; ok=False stops trial 2."""
    a = _alloc(tmp_path)
    a.open(workers=[])
    r = a.record_ingest("R1", True, checkpoint_note="no_checkpoint_yet")
    assert r["ok"] is True and r["checkpoint_sequence"] is None
    r = a.record_ingest("R1b", True)                                   # no note
    assert r["ok"] is False and "checkpoint_note" in r["error"]
    a.record_ingest("R2", True, checkpoint_sequence=3, checkpoint_digest="d" * 64,
                    pending=0, member_sha256={"a.npz": "x"})
    r = a.record_ingest("R3", True, checkpoint_note="no_checkpoint_yet")
    assert r["ok"] is False and "disappeared" in r["error"]
    a.close()


def test_a17_worker_killed_between_trials_named(tmp_path):
    """A17 arm 1: a local worker killed between trials: check 6 names it with its
    exit, before any 180 s window; the close report carries the cause."""
    b = _Between(tmp_path)
    b.a._alive_probes.pop("h:gpu0")
    p = _spawn_dummy(tmp_path, b.a.allocation_id)
    _PROCS.remove(p)
    b.a.start_local_worker("h:gpu0", [sys.executable, "-c", "import time; time.sleep(60)"])
    row = next(iter(b.a.starts.values()))
    p.kill()
    os.kill(row.pid, signal.SIGKILL)
    row.popen.wait(5)
    b.hand_over()
    t0 = time.monotonic()
    with pytest.raises(A.BetweenTrialCheckFailed) as ei:
        b.a.begin_trial()
    assert time.monotonic() - t0 < 5.0
    assert ei.value.check == "6_workers_alive"
    assert "h:gpu0" in ei.value.detail and "exit" in ei.value.detail, ei.value.detail
    out = b.a.close()
    assert "6_workers_alive" in out["primary_cause"]["detail"]


def test_quarantine_named_at_begin_trial_not_death(tmp_path):
    """v6 3.3 [v5 G1]: a worker that got `shutdown` because it was quarantined is
    named `worker_quarantined: <reason>` by check 6, not reported as a death."""
    b = _Between(tmp_path)
    b.a.note_quarantine("h:gpu0", "execution set excludes it")
    b.result["allocation"]["end_frames"]["h:gpu0"] = {"frame": "shutdown",
                                                      "reason": "quarantined"}
    b.hand_over()
    with pytest.raises(A.BetweenTrialCheckFailed) as ei:
        b.a.begin_trial()
    assert ei.value.detail.startswith("worker_quarantined: execution set excludes it")
    b.a.close()


def test_a25_unpromoted_at_close_in_record(tmp_path):
    """A25 [v5 N6]: a study whose last trial ends normally: the reserved tuple
    reads `unpromoted_at_close` in the close report, never left `reserved`."""
    a = _alloc(tmp_path)
    a.open(workers=[])
    a.reserve_boundary("R1", 1)
    out = a.close()
    assert out["close_report"] == "written", out
    rep = json.load(open(os.path.join(a.record_dir, A.CLOSE_REPORT_FILE)))
    st = [b["state"] for b in rep["boundary"]]
    assert st == ["admissible", "unpromoted_at_close"], st


def test_a16_hundred_trials_flat(tmp_path):
    """A16: 100 short boundary cycles: the in-memory record list is capped and the
    thread and open-file counts stay flat."""
    b = _Between(tmp_path)
    b.hand_over()
    b.a.begin_trial()
    import gc

    def counts():
        gc.collect()      # the ledger's `with _conn()` leaves sqlite handles to GC
        return threading.active_count(), len(os.listdir("/proc/self/fd"))
    threads0 = fds0 = None
    for i in range(2, 112):
        if i == 12:                                   # after a 10-cycle warm-up
            threads0, fds0 = counts()
        rid = f"R{i}"
        COORD.MinerLedger(b.db).create_trial(rid, i)
        with sqlite3.connect(b.db) as c:
            c.execute("UPDATE trials SET state='committed', commit_delivery_status='done',"
                      " commit_cleanup_status='done' WHERE run_id=?", (rid,))
        b.a.reserve_boundary(rid, i)
        b.a.keep_readers(rid, [])
        res = json.loads(json.dumps(b.result))
        res["run_id"] = rid
        b.a.note_trial_result(res)
        b.a.record_ingest(rid, True, checkpoint_note="no_accumulator",
                          decided_provenance_sha256=b.sha)
        b.a.begin_trial()
    assert b.a.admissible_tuple()["boundary_seq"] == 111
    assert len(b.a.record_versions) <= b.a.max_record_versions
    threads1, fds1 = counts()
    assert threads1 <= threads0 + 1, (threads0, threads1)
    assert fds1 <= fds0 + 2, (fds0, fds1)
    b.a.close()


# ===========================================================================
# open() refusals (v6 3.6 [v5 G7, v5.1 R5]; 8.2; Q9 last paragraph)
# ===========================================================================
def test_n_parallel_refused_at_open(tmp_path):
    a = _alloc(tmp_path)
    with pytest.raises(A.AllocationError, match="n_parallel"):
        a.open(workers=[], n_parallel=2)
    out = a.join_close()
    assert out and out["primary_cause"]["kind"] == "open_failed"
    assert "n_parallel" in out["primary_cause"]["detail"]


def test_open_failed_no_staging_dir_via_resolver(tmp_path):
    a = _alloc(tmp_path)
    with pytest.raises(A.AllocationError, match="no staging_dir"):
        a.open(workers=[], staging_dir=None, miner_output_dir=None)
    assert "OPEN_FAILED: AllocationError: no staging_dir" in a.join_close()["primary_cause"]["detail"]
    # the resolver's rule 2 (only the alias set) is legal and opens
    a2 = _alloc(tmp_path / "b")
    a2.open(workers=[], staging_dir=None, miner_output_dir=str(tmp_path / "stg"))
    assert a2.staging_dir_resolved == str(tmp_path / "stg")
    a2.close()
    # rule 3 (both set and different) refuses, naming the resolver's reason
    a3 = _alloc(tmp_path / "c")
    with pytest.raises(A.AllocationError, match="rule 3"):
        a3.open(workers=[], staging_dir=str(tmp_path / "x"), miner_output_dir=str(tmp_path / "y"))
    a3.join_close()


def test_open_refuses_held_reservations_by_run(tmp_path):
    db = _ledger(tmp_path)
    _hold(db, "R_crashed")
    a = _alloc(tmp_path)
    with pytest.raises(A.AllocationError, match="R_crashed"):
        a.open(workers=[], ledger_db_path=db)
    a.join_close()


# ===========================================================================
# A12: the next-open sweep, addendum and slot disposition (v6 4.2 [v5.1 R3],
# [v6 Q2c]; 2.3; 4.4 crash row)
# ===========================================================================
def test_a12_sweep_reaps_orphan_by_token_and_spares_live_owner(tmp_path):
    root = tmp_path / "allocs"
    orphan = _spawn_dummy(tmp_path, "aid_orphan" + _AIDSFX)
    decoy = _spawn_dummy(tmp_path, "aid_orphan" + _AIDSFX, decoy=True)
    other_inc = _spawn_dummy(tmp_path, "aid_orphan" + _AIDSFX, inc=2)       # not in the record
    live = _spawn_dummy(tmp_path, "aid_live" + _AIDSFX)
    reused = _spawn_dummy(tmp_path, "aid_reused" + _AIDSFX)
    me = A.read_proc_identity(os.getpid())
    _write_record(str(root / "old_orphan"), {
        "allocation_id": "aid_orphan" + _AIDSFX, "owner_pid": _dead_pid(), "owner_start": 1,
        "workers": {"h:gpu0": {"incarnation": 1}}, "starts": {}})
    _write_record(str(root / "old_live"), {
        "allocation_id": "aid_live" + _AIDSFX, "owner_pid": os.getpid(), "owner_start": me[1],
        "workers": {"h:gpu0": {"incarnation": 1}}, "starts": {}})
    _write_record(str(root / "old_reused"), {             # live pid, other start time
        "allocation_id": "aid_reused" + _AIDSFX, "owner_pid": os.getpid(), "owner_start": me[1] + 7,
        "workers": {"h:gpu0": {"incarnation": 1}}, "starts": {}})
    a = _new_alloc(root)
    a.open(workers=[], sweep=True)
    try:
        assert _gone(orphan) and _gone(reused)
        assert live.poll() is None, "a live owner's worker was reaped"
        assert decoy.poll() is None, "decoy with the tokens off argv[1] was matched"
        assert other_inc.poll() is None, "an incarnation the record never had was reaped"
        add = A._read_addenda(str(root / "old_orphan"))
        assert any(r.get("pid") == orphan.pid for x in add for r in x.get("reaped", []))
        rec = a.record_versions[0]["job"]
        rec.done.wait(3)
        snap = json.load(open(os.path.join(a.record_dir, A.RECORD_FILE)))
        shas = [r.get("addendum_sha256") for r in snap["sweep"]["records"]]
        assert all(isinstance(s, str) and len(s) == 64 for s in shas), shas
    finally:
        a.close()


def test_a12_empty_sweep_does_not_resolve_and_slot_refused(tmp_path):
    """[v6 Q2c] (i) and (iii): a start left UNAVAILABLE; the sweep runs before the
    delayed start reaches `nohup`: it finds nothing, the start stays UNAVAILABLE and
    a later open needing that slot refuses, naming it. Once the late worker exists
    the next sweep reaps it (recorded REAPED in the addendum) and the slot clears."""
    root = tmp_path / "allocs"
    old = str(root / "old")
    _write_record(old, {"allocation_id": "aid_late" + _AIDSFX, "owner_pid": _dead_pid(),
                        "owner_start": 1, "workers": {"h:gpu0": {"incarnation": 1}},
                        "starts": {"s1": {"start_id": "s1", "worker_id": "h:gpu0",
                                          "incarnation": 1, "slot": "h:gpu0",
                                          "state": "starting"}}},
                  report={"starts": {"s1": {"resolution": "UNAVAILABLE: start unresolved by 1.0"}}})
    w = [{"worker_id": "h:gpu0", "slot": "h:gpu0"}]
    a = _new_alloc(root, "n1")
    with pytest.raises(A.AllocationError, match=r"slot h:gpu0 has an unresolved start s1 of allocation aid_late" + _AIDSFX):
        a.open(workers=w, sweep=True)
    a.join_close()
    add = A._read_addenda(old)
    assert [s["resolution"] for s in add if s.get("start_id") == "s1"][-1].startswith("UNAVAILABLE")
    # another slot is not blocked
    b = _new_alloc(root, "n2")
    b.open(workers=[{"worker_id": "h:gpu1", "slot": "h:gpu1"}], sweep=True)
    b.close()
    # the delayed remote shell finally reaches nohup: the next sweep reaps it
    late = _spawn_dummy(tmp_path, "aid_late" + _AIDSFX)
    c = _new_alloc(root, "n3")
    c.open(workers=w, sweep=True)
    assert _gone(late)
    assert any(s.get("resolution") == "REAPED" for s in A._read_addenda(old)
               if s.get("start_id") == "s1")
    c.close()


def test_a12_late_start_return_targeted_reap(tmp_path):
    """[v6 Q2c] (ii): a local start still running when the reaper resolves it
    UNAVAILABLE returns with a pid later: that pid is verified by the exact match
    and reaped, recorded in the dated addendum; the close report is not edited."""
    root = tmp_path / "allocs"
    a = _new_alloc(root, "a1", start_resolution_deadline_s=0.3)
    a.open(workers=[{"worker_id": "h:gpu0", "slot": "h:gpu0"}])
    path = _dummy_worker_path(tmp_path)
    gate = threading.Event()
    box = {}

    def slow_spawn(argv, **kw):
        gate.wait(10)
        p = subprocess.Popen(argv, **kw)
        _PROCS.append(p)
        time.sleep(0.3)
        return p

    t = threading.Thread(target=lambda: box.setdefault("row", a.start_local_worker(
        "h:gpu0", [sys.executable, path, "--allocation-id", a.allocation_id,
                   "--incarnation", "1"], slot="h:gpu0", spawn=slow_spawn)))
    t.start()
    time.sleep(0.1)
    out = a.close()
    assert list(out["starts"].values())[0]["resolution"].startswith("UNAVAILABLE")
    report = open(os.path.join(a.record_dir, A.CLOSE_REPORT_FILE), "rb").read()
    gate.set()
    t.join(15)
    row = box["row"]
    assert _gone(row.popen, 10), "late start not reaped"
    assert open(os.path.join(a.record_dir, A.CLOSE_REPORT_FILE), "rb").read() == report
    add = A._read_addenda(a.record_dir)
    assert add and add[-1]["kind"] == "late_start_return" and add[-1]["resolution"] == "REAPED"
    # the slot is cleared by that resolution
    b = _new_alloc(root, "a2")
    b.open(workers=[{"worker_id": "h:gpu0", "slot": "h:gpu0"}], sweep=True)
    b.close()


# ===========================================================================
# A9c: token against no token, both ways (v6 Q3 matrix), real _serve_register_frame
# ===========================================================================
def _register_status(coord, msg):
    s1, s2 = socket.socketpair()
    from miner.range_miner_worker import MinerFramedSocket
    fs_by_sock = {s1: MinerFramedSocket(s1)}
    worker_by_sock, wconn, fs_by_worker, registered = {}, {}, {}, []
    st = coord._serve_register_frame(msg, s1, None, fs_by_sock, worker_by_sock, wconn,
                                     fs_by_worker, registered, {s1: {"registered": False}}, {})
    s1.close()
    s2.close()
    return st, worker_by_sock, registered


def test_a9c_token_against_no_token_both_ways(tmp_path):
    coord = COORD.build_coordinator(staging_dir=str(tmp_path / "stg"))
    # a worker WITH a token at a coordinator with NO allocation: refused, unbound
    st, wbs, reg = _register_status(coord, P.RegisterMessage(
        worker_id="h:gpu0", hostname="h", allocation_id="someid", incarnation=1))
    assert st == "reject_allocation" and not wbs and not reg, st
    # a worker with NO token at a coordinator WITH an allocation: refused
    a = _alloc(tmp_path)
    a.open(workers=[{"worker_id": "h:gpu1"}])
    coord._alloc_gate = a.trial_gate("R1", 1, 180.0)
    st, wbs, reg = _register_status(coord, P.RegisterMessage(worker_id="h:gpu1", hostname="h"))
    assert st == "reject_allocation" and not wbs and not reg, st
    a.close()


# ===========================================================================
# Two trials through the coordinator seam (A13 / A6-TC3 coordinator arm): teardown
# facts, kept readers, begin_trial between, both per-run files kept
# ===========================================================================
class _AckingWorker(_AllocWorker):
    """Acks like the real worker's rule: repeat at seq 0, applied at seq > 0 with
    resets_for_seq 1 and kernel_action_seq = seq."""

    def _loop(self):
        try:
            self.fs.sock.settimeout(0.5)
            while not self._stop.is_set():
                try:
                    msg = self.fs.recv_msg()
                except socket.timeout:
                    continue
                except (ConnectionError, ValueError, OSError):
                    break
                self.frames.append(msg.message_type)
                if msg.message_type == "trial_boundary":
                    self.boundary = msg
                    seq = msg.boundary_seq
                    self.fs.send_msg(P.BoundaryAckMessage(
                        worker_id=self.worker_id, allocation_id=msg.allocation_id,
                        incarnation=self.inc, boundary_seq=seq, run_id=msg.run_id,
                        admitting_run_id=msg.admitting_run_id,
                        outcome="applied" if seq else "repeat",
                        resets_for_seq=1 if seq else 0, kernel_action="keep",
                        kernel_action_seq=seq, state="idle", current_stripe_id="",
                        pid=os.getpid()))
                elif msg.message_type == "stripe_assign":
                    self.assigns_received.append((msg.stripe_id, msg.attempt))
                    self._respond(msg)
                elif msg.message_type in ("shutdown", "trial_complete"):
                    self.end = msg
                    break
        except Exception:                                      # noqa: BLE001
            import traceback
            self.err = traceback.format_exc()


def _one_trial(tmp_path, a, sub):
    holder = _run_trial_async(tmp_path / sub, a)
    w = _AckingWorker(a.listener.getsockname()[1], "fakehost", 0, a)
    w.connect_register()
    w.start_loop()
    holder["thread"].join(30.0)
    w._t.join(5.0)
    w.stop()
    assert "err" not in holder, holder.get("err")
    return holder["result"], w


def test_two_trials_through_coordinator_seam_with_begin_trial(tmp_path):
    (tmp_path / "t1").mkdir()
    (tmp_path / "t2").mkdir()
    a = _alloc(tmp_path, reaper_deadline_s=3.0)
    a.open(workers=[{"worker_id": "fakehost:gpu0"}])
    a.set_alive_probe("fakehost:gpu0", lambda: True)
    try:
        a.begin_trial()
        r1, w1 = _one_trial(tmp_path, a, "t1")
        assert r1["state"] == "committed"
        al1 = r1["allocation"]
        assert al1["teardown"]["executors_shut_down"] is True
        assert al1["teardown"]["orphan_fetch_residual"] == 0
        assert al1["provenance_written_before_end_frame"] is True
        assert r1["run_id"] in a._kept_readers
        a.note_trial_result(r1)
        a.record_ingest(r1["run_id"], True, checkpoint_note="no_accumulator",
                        decided_provenance_sha256=al1["provenance_sha256"])
        tup = a.begin_trial()
        assert tup["boundary_seq"] == 1 and tup["run_id"] == r1["run_id"]
        r2, w2 = _one_trial(tmp_path, a, "t2")
        assert r2["state"] == "committed", r2["state"]
        assert w2.boundary.boundary_seq == 1 and w2.boundary.run_id == r1["run_id"]
        assert w2.boundary.admitting_run_id == r2["run_id"]
        al2 = r2["allocation"]
        assert al2["reserved"]["boundary_seq"] == 2 and al2["reserved"]["prev_run_id"] == r1["run_id"]
        for al in (al1, al2):
            assert hashlib.sha256(open(al["provenance_path"], "rb").read()).hexdigest() \
                == al["provenance_sha256"]
        assert al1["provenance_path"] != al2["provenance_path"]
    finally:
        a.close()


# ===========================================================================
# Step 1 (window_optimizer_integration_final.py): Q13 decide-on-bytes, the ingest
# record, and the switch off by default
# ===========================================================================
import window_optimizer_integration_final as STEP1               # noqa: E402


def _result_with_file(tmp_path, record=None, run_id="R1"):
    record = record if record is not None else {
        "run_id": run_id, "validated": True, "payload": {1: [0.25], 2: [0.5]}}
    path = os.path.join(str(tmp_path), f"threshold_provenance_{run_id}.json")
    data = json.dumps(record, indent=2, sort_keys=True, allow_nan=False).encode()
    with open(path, "wb") as f:
        f.write(data)
    return {"run_id": run_id, "state": "committed", "committed": True,
            "threshold_provenance": record,
            "allocation": {"provenance_path": path,
                           "provenance_sha256": hashlib.sha256(data).hexdigest()}}


def test_step1_q13_decides_on_the_bytes_it_hashed(tmp_path):
    res = _result_with_file(tmp_path)
    parsed, sha = STEP1._u34_decide_provenance(res)
    assert parsed["payload"] == {"1": [0.25], "2": [0.5]}           # int keys in memory
    assert sha == res["allocation"]["provenance_sha256"]

    def refused(r, op):
        with pytest.raises(STEP1.U34AllocationRefused) as ei:
            STEP1._u34_decide_provenance(r)
        msg = str(ei.value)
        assert f"operation {op}" in msg and r["allocation"]["provenance_path"] in msg \
            and repr(r["run_id"]) in msg, msg
    (tmp_path / "a").mkdir()
    r = _result_with_file(tmp_path / "a")
    os.remove(r["allocation"]["provenance_path"])
    refused(r, "read")
    r = _result_with_file(tmp_path)
    r["allocation"]["provenance_sha256"] = "0" * 64
    refused(r, "sha256")
    other = _result_with_file(tmp_path, run_id="R_other")
    r = _result_with_file(tmp_path)
    r["allocation"] = dict(other["allocation"])
    refused(r, "run_id")
    r = _result_with_file(tmp_path)
    r["threshold_provenance"] = dict(r["threshold_provenance"], payload={1: [math.nan]})
    refused(r, "normalize")
    r = _result_with_file(tmp_path)
    r["threshold_provenance"] = dict(r["threshold_provenance"], payload={1: {1, 2}})
    refused(r, "normalize")
    r = _result_with_file(tmp_path)
    r["threshold_provenance"] = dict(r["threshold_provenance"], extra=1)
    refused(r, "compare")
    r = _result_with_file(tmp_path, record={"run_id": "R1", "validated": 1})
    refused(r, "validated")


def test_step1_a22_causes_kept_apart_at_ingress(tmp_path):
    r = _result_with_file(tmp_path)
    r.update(state="aborted", committed=False)
    with pytest.raises(STEP1.U34AllocationRefused, match="not committed: state 'aborted'"):
        STEP1._u34_decide_provenance(r)
    r = _result_with_file(tmp_path)
    r["allocation"]["cause"] = {"kind": "provenance_write_failed",
                                "detail": "ValueError: Out of range float values",
                                "event_id": "R1:commit"}
    with pytest.raises(STEP1.U34AllocationRefused, match="provenance_write_failed"):
        STEP1._u34_decide_provenance(r)


def test_step1_record_ingest_ok_from_checkpoint_state(tmp_path, monkeypatch):
    a = _alloc(tmp_path)
    a.open(workers=[])
    rec = STEP1._u34_record_ingest(a, "R1", None, STEP1._flush_failure_count, "s" * 64)
    assert rec["ok"] and rec["checkpoint_note"] == "no_accumulator"
    acc = {"bidirectional": [1, 2, 3]}
    monkeypatch.setattr(STEP1, "_flush_last_count", 1)               # 2 pending
    rec = STEP1._u34_record_ingest(a, "R2", acc, STEP1._flush_failure_count, "s" * 64)
    assert rec["ok"] is False and rec["pending"] == 2
    monkeypatch.setattr(STEP1, "_flush_last_count", 3)
    f0 = STEP1._flush_failure_count
    monkeypatch.setattr(STEP1, "_flush_failure_count", f0 + 1)       # flush failed
    rec = STEP1._u34_record_ingest(a, "R3", acc, f0, "s" * 64)
    assert rec["ok"] is False and "rose" in rec["error"]
    a.close()


def test_step1_switch_off_by_default(tmp_path):
    class Coord:
        use_range_miner = True
    assert STEP1._u34_open_allocation(Coord(), 1) is None
    assert STEP1._u34_open_allocation(Coord(), 2) is None            # off: no refusal
    c = Coord()
    c.u34_allocation = True
    with pytest.raises(STEP1.U34AllocationRefused, match="settings missing"):
        STEP1._u34_open_allocation(c, 1)
    c.u34_allocation_settings = {"record_root": str(tmp_path / "r"), "reaper_deadline_s": 2,
                                 "idle_limit_s": 5, "workers": [{"gpu_id": 0}]}
    with pytest.raises(A.AllocationError, match="n_parallel"):
        STEP1._u34_open_allocation(c, 2)


# ===========================================================================
# The Step 1 hookup at the entry point (run_bidirectional_test): call order in
# allocation mode; with the switch off, run_trial_miner gets exactly the
# arguments the c55b5bd integration gives it
# ===========================================================================
BASE = "c55b5bd"


def _call_entry(woi, coord, rec, result_fn):
    import contextlib
    import io
    import types
    saved = {k: getattr(woi, k) for k in ("run_trial_miner", "build_assembling_sink",
                                          "resolve_assembly_backend",
                                          "_miner_residues_for_config",
                                          "_build_test_result_from_miner")}
    woi.run_trial_miner = lambda **kw: (rec.append(("run_trial_miner", kw)), result_fn())[1]
    woi.build_assembling_sink = lambda backend: types.SimpleNamespace(backend=backend)
    woi.resolve_assembly_backend = lambda name, **kw: f"backend:{name}"
    woi._miner_residues_for_config = lambda config, path: [1, 2, 3]
    woi._build_test_result_from_miner = (
        lambda mr, *a, **k: (rec.append(("build", mr)), types.SimpleNamespace())[1])
    from window_optimizer import WindowConfig
    cfg = WindowConfig(window_size=8, offset=25, sessions=["evening"], skip_min=6,
                       skip_max=99, forward_threshold=0.71, reverse_threshold=0.47)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            woi.run_bidirectional_test(coord, cfg, "/nonexistent/daily3.json", seed_start=0,
                                       seed_count=1000, prng_base="java_lcg",
                                       test_both_modes=True, forward_threshold=0.71,
                                       reverse_threshold=0.47, trial_number=3,
                                       accumulator=None)
    finally:
        for k, v in saved.items():
            setattr(woi, k, v)


def _base_step1():
    import importlib.util
    src = subprocess.run(["git", "show", f"{BASE}:window_optimizer_integration_final.py"],
                         cwd=_ROOT, capture_output=True, text=True, check=True).stdout
    spec = importlib.util.spec_from_loader("woi_base_u34", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = os.path.join(_ROOT, "window_optimizer_integration_final.py")
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def test_step1_hookup_order_and_off_route_unchanged(tmp_path):
    import types
    # switch off: the same arguments as the base integration, no allocation key
    off_new, off_base = [], []
    pruned = lambda: {"pruned": True}                                  # noqa: E731
    coord = types.SimpleNamespace(use_range_miner=True, staging_dir="/nonexistent/stg")
    _call_entry(STEP1, coord, off_new, pruned)
    _call_entry(_base_step1(), coord, off_base, pruned)
    kn, kb = off_new[0][1], off_base[0][1]
    assert "allocation" not in kn and sorted(kn) == sorted(kb), sorted(set(kn) ^ set(kb))
    assert not hasattr(coord, "_u34_allocation_obj")
    # switch on: begin_trial, run (allocation passed), hand-over, decide, build, ingest
    rec = []

    class Spy:
        def begin_trial(self):
            rec.append(("begin_trial", None))

        def note_trial_result(self, r):
            rec.append(("note_trial_result", r["run_id"]))

        def record_ingest(self, run_id, ok, **kw):
            rec.append(("record_ingest", (run_id, ok, kw.get("decided_provenance_sha256"))))
    spy = Spy()
    coord.u34_allocation = True
    coord._u34_allocation_obj = spy
    res = _result_with_file(tmp_path)
    _call_entry(STEP1, coord, rec, lambda: res)
    order = [r[0] for r in rec]
    assert order == ["begin_trial", "run_trial_miner", "note_trial_result", "build",
                     "record_ingest"], order
    assert rec[1][1]["allocation"] is spy
    built = rec[3][1]
    assert built["threshold_provenance"]["payload"] == {"1": [0.25], "2": [0.5]}   # parsed
    assert rec[4][1] == ("R1", True, res["allocation"]["provenance_sha256"])


# ===========================================================================
# The REAL worker against the REAL coordinator, two trials, begin_trial between
# (A6-TC3 (a) end to end; A13 coordinator seam: one worker start, two trials)
# ===========================================================================
def wait_ok(pred, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_real_worker_two_trials_through_coordinator_seam(tmp_path, monkeypatch):
    import types
    from miner.range_miner_worker import RangeMinerWorker, VramCaps, GpuInfo
    from test_u34b_worker import CountingExecutor
    fake = types.ModuleType("sieve_gpu_worker")
    fake._kernel_cache = {"java_lcg": ("kernel", {})}
    monkeypatch.setitem(sys.modules, "sieve_gpu_worker", fake)
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cupy0"))
    (tmp_path / "t1").mkdir()
    (tmp_path / "t2").mkdir()
    (tmp_path / "spool").mkdir()
    a = _alloc(tmp_path, reaper_deadline_s=3.0)
    a.open(workers=[{"worker_id": "fakehost:gpu0", "kernel_action": "per_trial"}])
    from miner.range_miner_worker import SubStripeOutcome

    class _Ex(CountingExecutor):
        """Reports the payload's threshold as the effective one, as the real
        executor does (D6 provenance), so the coordinator can commit."""

        def __call__(self, assign, seed_start, seed_count):
            super().__call__(assign, seed_start, seed_count)
            return SubStripeOutcome(
                survivors=[(seed_start, 0.9, None, [1])], count=1,
                effective_threshold=float(assign.payload["min_match_threshold"]))
    ex = _Ex()
    w = RangeMinerWorker(
        host="127.0.0.1", port=a.listener.getsockname()[1], gpu_id=0, caps=VramCaps(),
        executor=ex, gpu_info=GpuInfo("cuda", "stub", 12 * 1024 ** 3),
        hostname="fakehost", heartbeat_interval=999.0,
        miner_output_dir=str(tmp_path / "spool"), recovery_budget_s=30.0,
        allocation_id=a.allocation_id, incarnation=1, kernel_action="per_trial",
        idle_limit_s=60.0, kernel_cache_root=str(tmp_path / "kc"))
    (tmp_path / "kc").mkdir()
    a.set_alive_probe("fakehost:gpu0", lambda: True)
    box = {}

    def _run():
        try:
            w.connect()
            w.register()
            w.serve_forever()
        except BaseException as exc:                                  # noqa: BLE001
            box["err"] = repr(exc)
    t = threading.Thread(target=_run, daemon=True)
    try:
        a.begin_trial()
        h1 = _run_trial_async(tmp_path / "t1", a)
        t.start()
        h1["thread"].join(60.0)
        assert "err" not in h1, h1.get("err")
        r1 = h1["result"]
        assert r1["state"] == "committed", (r1["state"], box)
        assert r1["allocation"]["end_frames"]["fakehost:gpu0"]["frame"] == "trial_complete"
        calls1 = ex.calls
        assert calls1 > 0
        a.note_trial_result(r1)
        a.record_ingest(r1["run_id"], True, checkpoint_note="no_accumulator",
                        decided_provenance_sha256=r1["allocation"]["provenance_sha256"])
        assert a.begin_trial()["boundary_seq"] == 1
        h2 = _run_trial_async(tmp_path / "t2", a)
        h2["thread"].join(60.0)
        assert "err" not in h2, h2.get("err")
        r2 = h2["result"]
        assert r2["state"] == "committed", r2["state"]
        assert ex.calls > calls1
        # the same process served both trials: one start, two run ids
        assert t.is_alive() and w.session_generation >= 2
        # trial 2 also ended with trial_complete: the worker holds seq 2 (run r2),
        # chained on r1, and one kernel action ran per applied boundary
        assert wait_ok(lambda: w.applied_tuple["boundary_seq"] == 2)
        assert w.applied_tuple["run_id"] == r2["run_id"]
        assert w.applied_tuple["prev_run_id"] == r1["run_id"]
        assert w.applied_run_ids == [r1["run_id"], r2["run_id"]]
        assert w.admitted_run_id == r2["run_id"]
        assert r1["run_id"] != r2["run_id"]
        m7 = [m["outcome"] for m in r2["allocation"]["m7"]]
        assert m7[-1] == "accepted", m7
        assert w.resets_for_seq == 1 and w.kernel_action_seq == 2
        assert w.kernel_actions_run == 2 and fake._kernel_cache == {}
        assert r2["allocation"]["reserved"]["prev_run_id"] == r1["run_id"]
    finally:
        w.shutdown()
        a.close()
