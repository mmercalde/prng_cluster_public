"""s407a: U-34 option (b), fix round 3. The build agent's own tests, for the
rules of the eight fix-now items that the verify tests (tests/verify_s405a,
tests/verify_s406a) do not cover:

  Q6a  two retried kernel failures across two trials and the close, one entry
       each, on disk after every later version and in the close report;
  Q6b  the gate hands the failure to the allocation at the ack (no result needed);
  F4   the final record version (state CLOSED) agrees with the close report with
       no injected hook; a final-record write that fails is said in the report;
  Q3b  after a cancel during open() the disposed listener's port refuses;
  F2a  refusals other than n_parallel: no staging_dir, a listener bind failure,
       held reservations; each unwinds fully (CLOSED recorded, threads joined,
       handler restored, no listener left);
  F2b  a start that fails after an earlier start succeeded: the earlier worker is
       reaped, the open fails naming the spawn error, no trial is admitted;
  Q2c  losses after the cutoff are applied in time order and never move an
       earlier cause.

Real temporary record files, real loopback sockets, real child processes. No
GPU, no rig, no worker fleet, no pipeline.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import types

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tests"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import miner.allocation as A                                   # noqa: E402
import miner.range_miner_coordinator as COORD                  # noqa: E402
import miner.range_miner_protocol as P                         # noqa: E402
from test_u34b_allocation import FakeClock, _alloc, _reg, _ack  # noqa: E402
import window_optimizer_integration_final as STEP1               # noqa: E402

WHY_A = "[Errno 20] per_trial cache folder not made under '/a': NotADirectoryError"
WHY_B = "[Errno 28] per_trial cache folder not made under '/b': No space left"


def _prior(why, run_id, seq, wall):
    return {"frame": "trial_complete", "worker_id": "h:gpu0", "incarnation": 1,
            "boundary_seq": seq, "run_id": run_id, "why": why, "failed_wall": wall}


def _read(a, name):
    with open(os.path.join(a.record_dir, name), "rb") as f:
        return json.loads(f.read())


def _wait_last(a):
    job = a.record_versions[-1]["job"]
    assert job.done.wait(5) and job.ok, job.error
    return job


def _carrying_ack(a, g, run_id, prior):
    """REGISTER + boundary sent + an accepted ack that carries `prior`."""
    conn = f"c-{run_id}"
    now = a.clock()
    g.note_boundary_sent(conn, _reg("h:gpu0", a, stamp=now), True)
    seq = a.admissible_tuple()["boundary_seq"]
    out = g.note_ack(conn, "h:gpu0",
                     _ack(g, "h:gpu0", stamp=a.clock(), prior_kernel_action_failure=prior,
                          resets_for_seq=(1 if seq > 0 else 0), kernel_action_seq=seq))
    assert out == "accepted", out
    return conn


def _threads():
    return sorted(t.name for t in threading.enumerate() if t.is_alive())


# ===========================================================================
# Q6a / Q6b
# ===========================================================================
def test_q6a_two_failures_two_trials_and_close_one_entry_each(tmp_path):
    a = _alloc(tmp_path, reaper_deadline_s=3.0)
    a.open(workers=[{"worker_id": "h:gpu0"}])
    try:
        # trial R1 retries failure A (of run R0)
        a.reserve_boundary("R1", 1)
        g1 = a.trial_gate("R1", 1, 180.0)
        g1.decide(0, False)
        _carrying_ack(a, g1, "R1", _prior(WHY_A, "R0", 0, 1765000000.0))
        # Step 1's hand-off repeats A from M7: still one entry
        a.note_trial_result({"run_id": "R1", "state": "committed",
                             "allocation": {"m7": list(g1.m7)}})
        _wait_last(a)
        a.record_ingest("R1", True, checkpoint_note="no_accumulator")
        _wait_last(a)
        rec = _read(a, A.RECORD_FILE)
        assert rec["label"] == "INGEST"
        assert [k["why"] for k in rec["kernel_action_failures"]] == [WHY_A], rec
        # trial R2 retries failure B (of run R1)
        a.promote_reserved()
        a.reserve_boundary("R2", 2)
        g2 = a.trial_gate("R2", 1, 180.0)
        g2.decide(0, False)
        _carrying_ack(a, g2, "R2", _prior(WHY_B, "R1", 1, 1765000100.0))
        a.note_trial_result({"run_id": "R2", "state": "committed",
                             "allocation": {"m7": list(g2.m7) + list(g1.m7)}})
        _wait_last(a)
        a.record_ingest("R2", True, checkpoint_note="no_accumulator")
        _wait_last(a)
        rec = _read(a, A.RECORD_FILE)
        assert [k["why"] for k in rec["kernel_action_failures"]] == [WHY_A, WHY_B], rec
    finally:
        out = a.close()
    assert out["close_report"] == "written", out
    rec = _read(a, A.RECORD_FILE)
    rep = _read(a, A.CLOSE_REPORT_FILE)
    assert rec["label"] == "CLOSED" and rec["state"] == A.ALLOC_CLOSED, rec["label"]
    for doc in (rec, rep):
        ks = doc["kernel_action_failures"]
        assert len(ks) == 2, ks                       # one entry per failure
        by_why = {k["why"]: k for k in ks}
        a_, b_ = by_why[WHY_A], by_why[WHY_B]
        # the run, the worker, the original cause and the retry ack's outcome
        assert (a_["failed_run_id"], a_["retried_by_run_id"]) == ("R0", "R1")
        assert (b_["failed_run_id"], b_["retried_by_run_id"]) == ("R1", "R2")
        for k in (a_, b_):
            assert k["worker_id"] == "h:gpu0" and k["failed_worker_id"] == "h:gpu0"
            assert k["retry_ack_outcome"] == "repeat", k
    assert len(a.kernel_action_failures) == 2


def test_q6b_gate_hands_failure_to_allocation_without_a_result(tmp_path):
    """No `note_trial_result` at all (the trial raised): the failure is on the
    allocation from the ack on, with the retrying trial's run id, and in both
    files after close."""
    a = _alloc(tmp_path, reaper_deadline_s=3.0)
    a.open(workers=[{"worker_id": "h:gpu0"}])
    try:
        g = a.trial_gate("R9", 1, 180.0)
        g.decide(0, False)
        _carrying_ack(a, g, "R9", _prior(WHY_A, "R8", 3, 1765000200.0))
        assert [k["retried_by_run_id"] for k in a.kernel_action_failures] == ["R9"]
    finally:
        a.close()
    for name in (A.RECORD_FILE, A.CLOSE_REPORT_FILE):
        ks = _read(a, name)["kernel_action_failures"]
        assert [(k["why"], k["retried_by_run_id"]) for k in ks] == [(WHY_A, "R9")], name


# ===========================================================================
# F4
# ===========================================================================
def test_f4_final_record_agrees_with_report_no_hook(tmp_path):
    a = _alloc(tmp_path)
    a.open(workers=[])
    a.reserve_boundary("R1", 1)
    out = a.close()
    rec, rep = _read(a, A.RECORD_FILE), _read(a, A.CLOSE_REPORT_FILE)
    assert out["close_report"] == "written", out
    assert rec["label"] == "CLOSED" and rec["state"] == A.ALLOC_CLOSED
    assert [b["state"] for b in rec["boundary"]] == [b["state"] for b in rep["boundary"]] \
        == ["admissible", "unpromoted_at_close"]
    assert rep["final_record"]["written"] is True
    assert rep["final_record"]["state"] == A.ALLOC_CLOSED
    assert rep["final_record"]["sha256"] == a.record_versions[-1]["job"].sha256
    assert a.record_versions[-1]["label"] == "CLOSED"


class _FailFinalStore(A.FileRecordStore):
    def write_tmp(self, path, data):
        if path.endswith(A.RECORD_FILE) and b'"label":"CLOSED"' in data:
            raise OSError(5, "s407a injected: final record write")
        return super().write_tmp(path, data)


def test_f4_final_record_failure_is_in_the_close_report(tmp_path):
    a = _alloc(tmp_path, record_store=_FailFinalStore())
    a.open(workers=[])
    a.reserve_boundary("R1", 1)
    out = a.close()
    rep = _read(a, A.CLOSE_REPORT_FILE)
    assert out["close_report"] == "written", out
    fr = rep["final_record"]
    assert fr["written"] is False and "injected: final record write" in fr["detail"], fr
    assert {"final_record": fr["detail"]} in rep["reap_errors"], rep["reap_errors"]


class _StallFinalStore(A.FileRecordStore):
    def __init__(self):
        self.release = threading.Event()

    def write_tmp(self, path, data):
        if path.endswith(A.RECORD_FILE) and b'"label":"CLOSED"' in data:
            self.release.wait(10)
        return super().write_tmp(path, data)


def test_f4_final_record_stalled_reaper_keeps_its_deadline(tmp_path):
    """The final write is waited on with the time left only: a stalled store does
    not hold the reaper past its deadline; the outcome says the report is
    UNAVAILABLE (it is queued behind the stalled write) and, once released, the
    report on disk says the final record had not landed."""
    st = _StallFinalStore()
    a = _alloc(tmp_path, reaper_deadline_s=1.0, record_store=st)
    a.open(workers=[])
    t0 = time.perf_counter()
    a.begin_close("s407a_stall")
    out = a.join_close(5.0)
    took = time.perf_counter() - t0
    assert out is not None and took < 1.0 + 0.5, took
    assert str(out["close_report"]).startswith(A.UNAVAILABLE), out
    st.release.set()
    a.close()
    end = time.time() + 5
    while time.time() < end and not os.path.exists(os.path.join(a.record_dir,
                                                                A.CLOSE_REPORT_FILE)):
        time.sleep(0.05)
    rep = _read(a, A.CLOSE_REPORT_FILE)
    assert rep["final_record"]["written"] is False
    assert "not landed by" in rep["final_record"]["detail"], rep["final_record"]
    assert _read(a, A.RECORD_FILE)["label"] == "CLOSED"     # written in order, later


def test_f4_cancel_seen_after_final_does_not_replace_it(tmp_path):
    a = _alloc(tmp_path)
    a.open(workers=[])
    a.close()
    job = a.queue_record("CANCEL_SEEN", extra={"cancel_route": "late"})
    assert job.done.is_set() and job.ok is False and "after the final" in job.error
    assert _read(a, A.RECORD_FILE)["label"] == "CLOSED"


# ===========================================================================
# Q3b and F2a
# ===========================================================================
def _listening(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1.0)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def _assert_unwound(a, before_handler):
    assert a.state == A.ALLOC_CLOSED
    rec = _read(a, A.RECORD_FILE)
    assert (rec["label"], rec["state"]) == ("CLOSED", A.ALLOC_CLOSED), rec["label"]
    rep = _read(a, A.CLOSE_REPORT_FILE)
    assert rep["final_record"]["written"] is True
    assert signal.getsignal(signal.SIGTERM) == before_handler
    assert not a._observer.is_alive()
    assert not a.writer.thread.is_alive()
    assert a.listener is None or a.listener.fileno() == -1


def _with_marker_handler():
    def marker(signum, frame):              # noqa: ARG001
        pass
    prev = signal.signal(signal.SIGTERM, marker)
    return marker, prev


def test_q3b_cancel_via_sigterm_route_during_open_port_refuses(tmp_path):
    marker, prev = _with_marker_handler()
    try:
        a = _alloc(tmp_path, observer_period_s=0.05, install_sigterm=True)
        orig = a._sweep_siblings

        def sweep():
            os.kill(os.getpid(), signal.SIGTERM)          # the SIGTERM route
            assert a._reaper_done.wait(5.0)
            return orig()
        a._sweep_siblings = sweep
        with pytest.raises(A.AllocationError, match="close won during open"):
            a.open(workers=[{"worker_id": "h:gpu0"}], sweep=True)
        port = a.listener_disposed_at_open["port"]
        assert not _listening(port)
        assert a.primary_cause["kind"] == A.TC_CANCELLED, a.primary_cause
        _assert_unwound(a, marker)
        a.close()                                         # idempotent
        assert a.state == A.ALLOC_CLOSED
    finally:
        signal.signal(signal.SIGTERM, prev)


def test_f2a_no_staging_dir_unwinds_fully(tmp_path):
    marker, prev = _with_marker_handler()
    try:
        a = _alloc(tmp_path, install_sigterm=True)
        with pytest.raises(A.AllocationError, match="no staging_dir"):
            a.open(workers=[], staging_dir=None, miner_output_dir=None)
        _assert_unwound(a, marker)
        assert a.primary_cause["kind"] == "open_failed"
    finally:
        signal.signal(signal.SIGTERM, prev)


def test_f2a_listener_bind_failure_unwinds_fully(tmp_path):
    held = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    held.bind(("127.0.0.1", 0))
    held.listen(1)
    port = held.getsockname()[1]
    marker, prev = _with_marker_handler()
    try:
        a = _alloc(tmp_path, install_sigterm=True, port=port)
        with pytest.raises(OSError):
            a.open(workers=[{"worker_id": "h:gpu0"}])
        _assert_unwound(a, marker)
        assert "OPEN_FAILED" in a.primary_cause["detail"], a.primary_cause
    finally:
        signal.signal(signal.SIGTERM, prev)
        held.close()


def test_f2a_held_reservations_unwinds_fully(tmp_path, monkeypatch):
    db = tmp_path / "ledger.db"
    db.write_bytes(b"")
    monkeypatch.setattr(A, "held_reservations_by_run", lambda p: {"Rold": 2})
    marker, prev = _with_marker_handler()
    try:
        a = _alloc(tmp_path, install_sigterm=True)
        with pytest.raises(A.AllocationError, match="held reservations"):
            a.open(workers=[], ledger_db_path=str(db))
        _assert_unwound(a, marker)
    finally:
        signal.signal(signal.SIGTERM, prev)


# ===========================================================================
# F2b
# ===========================================================================
def test_f2b_failure_after_an_earlier_start_reaps_it(tmp_path, monkeypatch):
    real = subprocess.Popen
    started = []

    def spawn(argv, *a, **k):
        if not started:
            p = real([sys.executable, "-c", "import time; time.sleep(60)"], *a, **k)
            started.append(p)
            return p
        raise OSError(12, "s407a injected: Cannot allocate memory")
    monkeypatch.setattr(subprocess, "Popen", spawn)
    stg = tmp_path / "stg"
    stg.mkdir()
    c = types.SimpleNamespace(
        u34_allocation=True, use_range_miner=True, miner_host="127.0.0.1", miner_port=0,
        staging_dir=str(stg), miner_output_dir=None,
        u34_allocation_settings={"record_root": str(tmp_path / "rec"),
                                 "reaper_deadline_s": 5, "idle_limit_s": 5,
                                 "grace_s": 1.0,
                                 "workers": [{"gpu_id": 0}, {"gpu_id": 1}]})
    try:
        with pytest.raises(STEP1.U34AllocationRefused,
                           match="start failed.*OSError.*Cannot allocate memory"):
            STEP1._u34_open_allocation(c, 1)
        assert len(started) == 1
        assert started[0].poll() is not None, "the earlier worker was not reaped"
        recdir = os.path.join(str(tmp_path / "rec"), os.listdir(str(tmp_path / "rec"))[0])
        rep = json.load(open(os.path.join(recdir, A.CLOSE_REPORT_FILE)))
        rec = json.load(open(os.path.join(recdir, A.RECORD_FILE)))
        assert rec["state"] == A.ALLOC_CLOSED
        # the final record (written after the reap) holds each start's resolution;
        # the close report's `starts` is taken before the SIGTERM step, so the
        # reaped worker's disposition is read from its `workers` section
        states = sorted((s["state"], s["resolution"]) for s in rec["starts"].values())
        assert states == [("start_failed", "NEVER_STARTED"), ("started", "REAPED")], states
        disp = {w: v["disposition"] for w, v in rep["workers"].items()}
        assert list(disp.values()) == ["RELEASED"], disp
        pc = rep["primary_cause"]
        assert pc["kind"] == "open_failed" and "Cannot allocate memory" in pc["detail"], pc
    finally:
        for p in started:
            if p.poll() is None:
                p.kill()
                p.wait(5)


# ===========================================================================
# Q2c
# ===========================================================================
def _gate(tmp_path, clk, n):
    a = _alloc(tmp_path, clock=clk)
    a.open(workers=[{"worker_id": f"h:gpu{i}"} for i in range(n)])
    g = a.trial_gate("R1", 2, 180.0)
    clk.at(0.0)
    assert g.decide(0, False).kind == "wait"
    for i in range(n):
        clk.at(170.0 + i)
        g.note_boundary_sent(f"c{i}", _reg(f"h:gpu{i}", a, stamp=clk.t), True)
    return a, g


def test_q2c_losses_after_cutoff_applied_in_order(tmp_path):
    """Three qualified by the cutoff, two expected. w2 drops at 183 (still two),
    w0 at 185 (now one), w1 at 187: the cause is the loss that made the shortage
    (185), not the first loss (183) and not the latest (187)."""
    clk = FakeClock()
    a, g = _gate(tmp_path, clk, 3)
    try:
        for t, c in ((183.0, "c2"), (185.0, "c0"), (187.0, "c1")):
            clk.at(t)
            g.note_drop(c, "eof")
        clk.at(188.0)
        d = g.decide(0, False)
        assert d.terminal_class == A.TC_WORKER_ADMISSION_TIMEOUT, d
        assert d.observed_mono == 1185.0, d.observed_mono
        assert "1 after a loss at 1185.000" in d.reason and "3 by the cutoff" in d.reason, \
            d.reason
        assert d.reason.index("h:gpu2") < d.reason.index("h:gpu0") < d.reason.index("h:gpu1")
    finally:
        a.close()


def test_q2c_earlier_refusal_still_wins_over_later_shortage(tmp_path):
    """Two qualified, two expected; a refused ack at 182, then a drop at 184: the
    refusal is earlier, so it stays the cause (no later loss replaces it)."""
    clk = FakeClock()
    a, g = _gate(tmp_path, clk, 2)
    try:
        clk.at(182.0)
        assert g.note_ack("c1", "h:gpu1", _ack(g, "h:gpu1", stamp=1182.0,
                                               run_id="WRONG")) == "refused"
        clk.at(184.0)
        g.note_drop("c0", "eof")
        clk.at(185.0)
        d = g.decide(0, False)
        assert (d.terminal_class, d.observed_mono, d.worker_id) == \
            (A.TC_BOUNDARY_UNCONFIRMED, 1182.0, "h:gpu1"), d
    finally:
        a.close()


def test_q2c_shortage_at_cutoff_reports_count_at_cutoff(tmp_path):
    """One qualified of two at the cutoff; it drops at 183. The cause is at the
    cutoff and names the count AT the cutoff (1), not the count now (0)."""
    clk = FakeClock()
    a, g = _gate(tmp_path, clk, 1)
    try:
        clk.at(183.0)
        g.note_drop("c0", "eof")
        clk.at(184.0)
        d = g.decide(0, False)
        assert (d.terminal_class, d.observed_mono) == (A.TC_WORKER_ADMISSION_TIMEOUT, 1180.0)
        assert "1 by the cutoff" in d.reason, d.reason
    finally:
        a.close()
