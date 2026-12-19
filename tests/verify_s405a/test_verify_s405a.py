"""s405a: verification of Team Beta's X-U34B-CODE R1 objections Q2, Q3, Q4
on the U-34 staging tree (5250961 + package_s403a.diff). VERIFICATION ONLY.

Each REAL claim is a test asserting what the design note (v6) or the owner's
rulings require; it FAILS on this tree and is marked xfail(strict=True) with the
claim in the reason. Run with --runxfail to see the failures. A NOT REPRODUCED
claim is a passing test. Companion (control) tests pass.

No GPU, no rig, no worker fleet, no pipeline. Real temporary record files and
real loopback sockets; synthetic messages; a scripted clock for the gate.
"""
import json
import os
import socket
import sys
import threading
import time

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import miner.allocation as A                                   # noqa: E402
import miner.range_miner_coordinator as COORD                  # noqa: E402
import miner.range_miner_protocol as P                         # noqa: E402


# ---------------------------------------------------------------------------
# helpers (copied in shape from tests/test_u34b_allocation.py:46-100)
# ---------------------------------------------------------------------------
class FakeClock:
    def __init__(self, t=1000.0):
        self.t = float(t)

    def __call__(self):
        return self.t

    def at(self, design_s):
        self.t = 1000.0 + design_s
        return self.t


def _alloc(tmp, clock=None, **kw):
    kw.setdefault("reaper_deadline_s", 2.0)
    kw.setdefault("install_sigterm", False)
    kw.setdefault("grace_s", 1.0)
    kw.setdefault("post_kill_check_s", 1.0)
    if clock is not None:
        kw["clock"] = clock
    return A.Allocation(os.path.join(str(tmp), "alloc"), **kw)


def _reg(wid, alloc, inc=1, stamp=None):
    m = P.RegisterMessage(worker_id=wid, hostname=wid.split(":")[0],
                          allocation_id=alloc.allocation_id, incarnation=inc)
    if stamp is not None:
        COORD.RangeMinerCoordinator.stamp_frame_arrival(m, at=stamp)
    return m


def _ack(gate, wid, stamp, **over):
    adm = gate.alloc.admissible_tuple()
    e = gate.alloc.workers[wid]
    f = dict(worker_id=wid, allocation_id=gate.alloc.allocation_id,
             incarnation=e.incarnation, boundary_seq=adm["boundary_seq"],
             run_id=adm["run_id"], admitting_run_id=gate.run_id, outcome="repeat",
             resets_for_seq=0, kernel_action=e.kernel_action, kernel_action_seq=0,
             state="idle", current_stripe_id="", pid=4242)
    f.update(over)
    m = P.BoundaryAckMessage(**f)
    if stamp is not None:
        COORD.RangeMinerCoordinator.stamp_frame_arrival(m, at=stamp)
    return m


def _two_worker_gate(tmp_path, clk):
    a = _alloc(tmp_path, clock=clk)
    a.open(workers=[{"worker_id": "h:gpu0"}, {"worker_id": "h:gpu1"}])
    g = a.trial_gate("R1", 2, 180.0)
    clk.at(0.0)
    assert g.decide(0, False).kind == "wait"
    return a, g


def _listening(port):
    """True if a real TCP connect to 127.0.0.1:port succeeds (a listener is open)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1.0)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def _close_report(a):
    with open(os.path.join(a.record_dir, A.CLOSE_REPORT_FILE), "rb") as f:
        return json.loads(f.read())


# ===========================================================================
# Q2a  an in-time ack still queued is expired by the pass cap
# ===========================================================================
@pytest.mark.xfail(strict=True, reason=(
    "Q2a REAL: an ack stamped 189 (deadline 190) still queued after nine "
    "budget-ended drain passes is expired by the pass cap "
    "(allocation.py:94, 2090-2103) and then 'ignored' on delivery (:1985-1988); "
    "v6:530-532 says an in-time ack still in the queue is not overtaken"))
def test_q2a_queued_in_time_ack_not_overtaken_by_pass_cap(tmp_path):
    clk = FakeClock()
    a, g = _two_worker_gate(tmp_path, clk)
    try:
        # w0 confirmed early; it then streams results on c0 (the load)
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0))) == "accepted"
        # w1 registers and is sent its boundary at 175 -> deadline 190
        clk.at(175.0)
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=1175.0), True)
        assert g.conns["c1"].deadline_mono == 1190.0
        # w1's ack is decoded and stamped at 189 by its reader, and is queued
        # behind w0's backlog: not yet dequeued.
        queued_ack = _ack(g, "h:gpu1", stamp=1189.0)
        # from 191, nine serve passes each end on the drain budget; each dequeues
        # only w0 frames (stamped before 190), never w1's ack.
        outcomes = []
        for i in range(9):
            clk.at(191.0 + 0.25 * i)
            g.note_drain_pass("deadline", {"c0": 1189.5})
            outcomes.append(g.conns["c1"].outcome)
        # the ack is finally dequeued
        clk.at(193.5)
        got = g.note_ack("c1", "h:gpu1", queued_ack)
        d = g.decide(0, False)
        # facts recorded for the report (visible with --runxfail)
        print("Q2a outcomes per pass:", outcomes, "delivery:", got, "decision:", d)
        assert got == "accepted", (got, outcomes)
        assert d.kind == "proceed", d
    finally:
        a.close()


def test_q2a_control_silent_peer_under_same_load_still_expires(tmp_path):
    """The other half of Beta's request: a silent peer under the same sustained
    load must still expire (bounded). Passes on this tree."""
    clk = FakeClock()
    a, g = _two_worker_gate(tmp_path, clk)
    try:
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0)))
        clk.at(175.0)
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=1175.0), True)
        decided = None
        for i in range(200):
            clk.at(191.0 + 0.25 * i)
            g.note_drain_pass("deadline", {"c0": clk.t - 0.05})
            d = g.decide(0, False)
            if d.kind == "fail":
                decided = (d, i)
                break
        assert decided is not None
        d, i = decided
        assert d.terminal_class == A.TC_BOUNDARY_UNCONFIRMED
        assert d.observed_mono == 1190.0
        assert i <= a.expiry_max_deferred_passes
    finally:
        a.close()


# ===========================================================================
# Q2b  REGISTER 179.5, send 182, ack 196 vs admission_bound_s() == 195
# ===========================================================================
def test_q2b_control_window_runs_from_send(tmp_path):
    """The window rule itself (v6:504-505: a window from the send on that
    connection, not cut short by the cutoff) is what the code does. Passes."""
    clk = FakeClock()
    a = _alloc(tmp_path, clock=clk)
    a.open(workers=[{"worker_id": "h:gpu0"}])
    try:
        g = a.trial_gate("R1", 1, 180.0)
        clk.at(0.0)
        g.decide(0, False)
        clk.at(182.0)                                       # serve pass held 179-182
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=1179.5), True)
        assert g.conns["c0"].qualified_mono == 1179.5
        assert g.conns["c0"].deadline_mono == 1197.0
        clk.at(196.0)
        g.note_drain_pass("empty", None)
        assert g.decide(0, False).kind == "wait"
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=1196.0)) == "accepted"
        assert g.decide(0, False).kind == "proceed"
    finally:
        a.close()


# [s407a] strict xfail removed: fixed in U-34 fix round 3. Claim was:
# "Q2b REAL (the stated bound, not the window code): admission_bound_s() "
# "(allocation.py:2138-2142) and v6:505-506, 841 state the admission phase ends "
# "at the latest at cutoff + boundary_ack_timeout (195 s); with REGISTER at "
# "179.5 and the send at 182 the gate still answers 'wait' at 196 and accepts "
# "(window from the send, :1944)"))
def test_q2b_admission_phase_ends_by_stated_bound(tmp_path):
    # [s407a] changed expectation (READY_s407a Q2b). The owner's ruling for Q2b is
    # "text and reported number only": which acks are accepted does not change,
    # so the window from the send (control test above) still accepts at 196 s.
    # The fix is that nothing claims 195 s is a bound any more: the method that
    # did is renamed to what its number is, its text says it is not a bound,
    # and the design note carries a dated correction.
    clk = FakeClock()
    a = _alloc(tmp_path, clock=clk)
    a.open(workers=[{"worker_id": "h:gpu0"}])
    try:
        g = a.trial_gate("R1", 1, 180.0)
        assert not hasattr(g, "admission_bound_s"), "a method still claims a bound"
        end = g.admission_end_if_sent_by_cutoff_s()
        assert end == 195.0
        doc = " ".join(type(g).admission_end_if_sent_by_cutoff_s.__doc__.split())
        assert "NOT a bound" in doc and "from its own send" in doc \
            and "expiry_max_deferred_passes" in doc, doc
        clk.at(0.0)
        g.decide(0, False)
        clk.at(182.0)
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=1179.5), True)
        clk.at(196.0)
        g.note_drain_pass("empty", None)
        d = g.decide(0, False)
        print("Q2b decision at 196 s:", d, "end if sent by cutoff", end)
        # the reported number is not a bound, and nothing says it is
        assert d.kind == "wait" and 196.0 > end, d
        note = open(os.path.join(_ROOT, "docs", "drafts", "selfplay_u34_20261210",
                                 "DESIGN_NOTE_U34B_v6.md"), encoding="utf-8").read()
        assert "[s407a Q2b, 2026-12-16]" in note
    finally:
        a.close()


# ===========================================================================
# Q2c  cause order at the cutoff
# ===========================================================================
def _q2c_setup(tmp_path, clk, with_refusal):
    a, g = _two_worker_gate(tmp_path, clk)
    # w0 registered at 170, accepted at 176
    clk.at(170.0)
    g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=1170.0), True)
    assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=1176.0)) == "accepted"
    # no serve pass runs decide between 180 and 183.5 (a held pass, as in G2)
    clk.at(181.0)
    g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=1181.0), True)   # after the cutoff
    if with_refusal:
        clk.at(182.0)
        assert g.note_ack("c1", "h:gpu1",
                          _ack(g, "h:gpu1", stamp=1182.0, run_id="WRONG")) == "refused"
    clk.at(183.0)
    g.note_drop("c0", "eof")
    clk.at(183.5)
    return a, g, g.decide(0, False)


# [s407a] strict xfail removed: fixed in U-34 fix round 3. Claim was:
# "Q2c REAL: the shortage existed at the cutoff (180 s: one qualified of two), "
# "but allocation.py:2160-2163 moves the cutoff candidate to the LATEST post-"
# "cutoff loss (183 s), so the refusal at 182 s wins (boundary_unconfirmed) "
# "against v6:510-522 (earliest wins; row 4 at the cutoff)"))
def test_q2c_shortage_at_cutoff_wins_over_later_refusal(tmp_path):
    clk = FakeClock()
    a, g, d = _q2c_setup(tmp_path, clk, with_refusal=True)
    try:
        print("Q2c decision:", d.terminal_class, d.observed_mono, d.worker_id)
        assert d.kind == "fail"
        assert d.terminal_class == A.TC_WORKER_ADMISSION_TIMEOUT, d
        assert d.observed_mono == 1180.0, d.observed_mono
    finally:
        a.close()


# [s407a] strict xfail removed: fixed in U-34 fix round 3. Claim was:
# "Q2c supporting (same root cause, allocation.py:2160-2163): with no refusal "
# "the class is right but the cause time is the later drop (183 s), not the "
# "cutoff (180 s) when the shortage began"))
def test_q2c_shortage_time_is_cutoff_not_later_drop(tmp_path):
    clk = FakeClock()
    a, g, d = _q2c_setup(tmp_path, clk, with_refusal=False)
    try:
        print("Q2c' decision:", d.terminal_class, d.observed_mono)
        assert d.terminal_class == A.TC_WORKER_ADMISSION_TIMEOUT, d
        assert d.observed_mono == 1180.0, d.observed_mono
    finally:
        a.close()


# ===========================================================================
# Q3a  procfs read under the allocation lock on the close path
# ===========================================================================
@pytest.mark.xfail(strict=True, reason=(
    "Q3a REAL (injected delay): the reaper's CLOSING snapshot (allocation.py:1590 "
    "-> queue_record :967-974 -> _snapshot_locked :953) reads /proc via "
    "read_proc_identity (:462-469) while holding the allocation lock; a procfs "
    "read delayed past the reaper deadline keeps the lock held, the real "
    "listener open and no close outcome at the deadline (v6:840-841, :971-972 "
    "'no file I/O under the lock, anywhere')"))
def test_q3a_listener_closed_by_reaper_deadline_despite_procfs_stall(tmp_path, monkeypatch):
    deadline_s = 0.4
    stall_s = 0.9
    a = _alloc(tmp_path, reaper_deadline_s=deadline_s)
    a.open(workers=[])
    port = a.listener.getsockname()[1]
    real = A.read_proc_identity
    in_stall = threading.Event()

    def slow_identity(pid):
        if threading.current_thread().name == "alloc-reaper" and pid == os.getpid():
            in_stall.set()
            time.sleep(stall_s)
        return real(pid)

    monkeypatch.setattr(A, "read_proc_identity", slow_identity)
    try:
        t0 = time.perf_counter()
        a.begin_close("verify_q3a")
        assert in_stall.wait(2.0)
        lock_free = a._lock.acquire(blocking=False)
        if lock_free:
            a._lock.release()
        # just past the reaper deadline
        time.sleep(max(0.0, deadline_s + 0.1 - (time.perf_counter() - t0)))
        listener_open = a.listener.fileno() != -1 and _listening(port)
        outcome = a.close_outcome
        print("Q3a at deadline+0.1 s: lock held during stall:", not lock_free,
              "listener open:", listener_open, "outcome:", outcome)
        assert not listener_open, "listener still open after the reaper deadline"
        assert outcome is not None, "no close outcome by the reaper deadline"
    finally:
        a.close()


# ===========================================================================
# Q3b  cancel during the startup sweep
# ===========================================================================
# [s407a] strict xfail removed: fixed in U-34 fix round 3. Claim was:
# "Q3b REAL: a cancel seen during the startup sweep (observer started at "
# "allocation.py:796-799, sweep at :825) runs the only reap before open() "
# "publishes the listener (:835-840, no state check); open() returns in "
# "CLOSING, close() joins the finished reaper (:1542-1544 start only from "
# "NEW/OPEN) and returns with the real listener still open"))
def test_q3b_cancel_during_startup_sweep_listener_closed_after_close(tmp_path):
    a = _alloc(tmp_path, observer_period_s=0.05)
    # a sibling record folder so a real sweep would have work to do
    sib = os.path.join(str(tmp_path), "older")
    os.makedirs(sib)
    with open(os.path.join(sib, A.RECORD_FILE), "w") as f:
        json.dump({"allocation_id": "x", "owner_pid": os.getpid(),
                   "owner_start": None, "workers": {}, "starts": {}}, f)
    real_sweep = a._sweep_siblings
    reap_done_in_sweep = {}

    def sweep_with_cancel():
        a.request_cancel_file(a.allocation_id)       # the main cancel route
        reap_done_in_sweep["v"] = a._reaper_done.wait(5.0)
        return real_sweep()

    a._sweep_siblings = sweep_with_cancel
    # [s407a] changed expectation (READY_s407a Q3b): close won during open(), so
    # open() disposes of the unpublished listener and REFUSES (v6 4.4: no
    # allocation is returned without its listener); the disposed listener's
    # port is kept on the allocation for this check.
    with pytest.raises(A.AllocationError, match="close won during open"):
        a.open(workers=[{"worker_id": "h:gpu0"}], sweep=True)
    assert a.listener is None
    port = a.listener_disposed_at_open["port"]
    state_after_open = a.state
    # Step 1's next call (window_optimizer_integration_final.py:1391) is refused
    with pytest.raises(A.AllocationError):
        a.start_local_worker("h:gpu0", [sys.executable, "-c", "pass"])
    out = a.close("verify_q3b")
    try:
        listener_open = _listening(port)          # [s407a] a real connect only
        print("Q3b reap finished inside the sweep:", reap_done_in_sweep.get("v"),
              "state after open:", state_after_open, "close state:", a.state,
              "listener open after close:", listener_open,
              "close outcome listener_closed_mono:", out.get("listener_closed_mono"))
        assert reap_done_in_sweep.get("v") is True
        assert a.state == A.ALLOC_CLOSED
        assert not listener_open, "listener still open after close() returned CLOSED"
    finally:
        try:
            if a.listener is not None:             # [s407a] None: never published
                a.listener.close()
        except OSError:
            pass


# ===========================================================================
# Q4  close report
# ===========================================================================
class _FaultStore(A.FileRecordStore):
    """Real files; injected faults on chosen calls for the close report or the
    CLOSING record only."""

    def __init__(self):
        self.n = {"read_cr": 0, "commit_cr": 0, "tmp_cr": 0}
        self.read_cr_fail_on = None
        self.commit_cr_sleep_on = None
        self.commit_sleep_s = 0.0
        self.tmp_cr_fail_on = None
        self.fail_closing_record = False
        self.closing_failures = 0

    def write_tmp(self, path, data):
        if path.endswith(A.CLOSE_REPORT_FILE):
            self.n["tmp_cr"] += 1
            if self.n["tmp_cr"] == self.tmp_cr_fail_on:
                raise OSError("injected: corrective close-report temp write")
        elif self.fail_closing_record and path.endswith(A.RECORD_FILE):
            if json.loads(data).get("label") == "CLOSING":
                self.closing_failures += 1
                raise OSError("injected: CLOSING record write")
        return super().write_tmp(path, data)

    def commit(self, tmp, path):
        if path.endswith(A.CLOSE_REPORT_FILE):
            self.n["commit_cr"] += 1
            if self.n["commit_cr"] == self.commit_cr_sleep_on:
                time.sleep(self.commit_sleep_s)
        return super().commit(tmp, path)

    def read(self, path):
        if path.endswith(A.CLOSE_REPORT_FILE):
            self.n["read_cr"] += 1
            if self.n["read_cr"] == self.read_cr_fail_on:
                raise OSError("injected: second readback")
        return super().read(path)


@pytest.mark.xfail(strict=True, reason=(
    "Q4a REAL (injected OSError on the second close-report read-back only): "
    "_land commits before reading (allocation.py:363-369), _settle calls it "
    "(:393), _run catches and signals done (:345-355); the reaper returns "
    "UNAVAILABLE (:1683-1696) while the file on disk reads landed_by_deadline. "
    "No deadline race: not the F1 instant"))
def test_q4a_second_readback_error_file_and_outcome_agree(tmp_path):
    st = _FaultStore()
    st.read_cr_fail_on = 2
    a = _alloc(tmp_path, record_store=st, reaper_deadline_s=3.0)
    a.open(workers=[])
    out = a.close("verify_q4a")
    rep = _close_report(a)
    print("Q4a outcome:", out.get("close_report"), "file keys:",
          sorted(k for k in rep if k in ("landed_by_deadline", "written_after_deadline")),
          "reads:", st.n)
    assert st.n["read_cr"] == 2
    assert out["close_report"].startswith(A.UNAVAILABLE)
    # the requirement: the file and the returned outcome do not contradict
    assert "landed_by_deadline" not in rep, rep.get("landed_by_deadline")


@pytest.mark.xfail(strict=True, reason=(
    "Q4b REAL (two injected faults: the second close-report rename stalled past "
    "the reaper deadline, then the third temp write raises): the corrective "
    "landing at allocation.py:404-414 fails, the second version "
    "(landed_by_deadline) stays on disk while the reaper returned UNAVAILABLE"))
def test_q4b_failed_corrective_write_leaves_no_landed_marker(tmp_path):
    st = _FaultStore()
    st.commit_cr_sleep_on = 2
    st.commit_sleep_s = 1.5
    st.tmp_cr_fail_on = 3
    a = _alloc(tmp_path, record_store=st, reaper_deadline_s=1.0)
    a.open(workers=[])
    out = a.close("verify_q4b")
    # wait for the writer to finish the job (it is a daemon thread)
    a.writer.thread.join(5.0)
    rep = _close_report(a)
    print("Q4b outcome:", out.get("close_report"), "file keys:",
          sorted(k for k in rep if k in ("landed_by_deadline", "written_after_deadline")),
          "calls:", st.n, "late flag:", a._late_close)
    assert out["close_report"].startswith(A.UNAVAILABLE)
    assert st.n["tmp_cr"] == 3, st.n
    assert "landed_by_deadline" not in rep, rep.get("landed_by_deadline")


@pytest.mark.xfail(strict=True, reason=(
    "Q4c REAL (injected failure of the CLOSING write only): queue_record only "
    "submits (allocation.py:1589-1592 catches submission errors), the writer "
    "records the error on the job (:345-355), but rep['reap_errors'] is copied "
    "at :1665 from self.reap_errors, so the report says reap_errors [] and "
    "the outcome is 'written' (v6:900: a write during close that fails is a "
    "reap error)"))
def test_q4c_failed_closing_write_is_a_reap_error_in_report(tmp_path):
    st = _FaultStore()
    st.fail_closing_record = True
    a = _alloc(tmp_path, record_store=st, reaper_deadline_s=3.0)
    a.open(workers=[])
    out = a.close("verify_q4c")
    rep = _close_report(a)
    closing_jobs = [v["job"] for v in a.record_versions if v["label"] == "CLOSING"]
    print("Q4c CLOSING job error:", [j.error for j in closing_jobs],
          "report reap_errors:", rep.get("reap_errors"), "outcome:", out.get("close_report"))
    assert st.closing_failures == 1
    assert closing_jobs and closing_jobs[0].ok is False and closing_jobs[0].error
    assert out["close_report"] == "written"
    assert any("CLOSING" in json.dumps(e) or "closing" in json.dumps(e)
               for e in rep.get("reap_errors", [])), rep.get("reap_errors")
