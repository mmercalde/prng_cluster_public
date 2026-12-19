"""s408a: attack on U-34 fix round 3 (s407a). Tests that try to make each fixed
behaviour fail again by another route.

Marking (so the file's exit is clear):
  * a test that SHOWS wrong behaviour is `xfail(strict=True)` with the reason
    starting "s408a BREAK" or "s408a GAP". The file exits 0 while the behaviour
    is as found; a fix turns the test XPASS, which strict mode reports as a
    failure, so the marker must then be removed.
  * a test named `..._FACT` passes and records measured behaviour that the
    report discusses (no verdict in the test).
  * `--runxfail` shows every BREAK/GAP test failing with its assertion.

CPU only, real temporary record files, real loopback sockets. No GPU, no rig,
no worker fleet, no pipeline. Nothing in production is patched except where a
test says it injects a fault or a pause, and then only on the instance under
test (never the module).
"""
import hashlib
import json
import os
import signal
import socket
import sys
import threading

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tests"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import miner.allocation as A                                   # noqa: E402
from test_u34b_allocation import FakeClock, _alloc, _reg, _ack  # noqa: E402


def _read_raw(a, name):
    with open(os.path.join(a.record_dir, name), "rb") as f:
        return f.read()


def _read(a, name):
    return json.loads(_read_raw(a, name))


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


def _marker_handler():
    def marker(signum, frame):              # noqa: ARG001
        pass
    prev = signal.signal(signal.SIGTERM, marker)
    return marker, prev


def _prior(why, run_id, seq, wall):
    return {"frame": "trial_complete", "worker_id": "h:gpu0", "incarnation": 1,
            "boundary_seq": seq, "run_id": run_id, "why": why, "failed_wall": wall}


# ===========================================================================
# F4: a record version snapshotted before the final one lands after it
# ===========================================================================
@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "s408a BREAK F4: queue_record checks _final_record_queued and snapshots under "
    "the lock but submits after releasing it (allocation.py:1017-1029); a version "
    "snapshotted before the reaper's final one is queued behind it, so the record "
    "file ends on a CLOSING-state version while the close report says the final "
    "CLOSED version was written with another sha256"))
def test_s408a_f4_version_snapshotted_before_final_lands_after_it(tmp_path):
    """Deterministic form of probe_f4_race.py (which reaches the same end state
    with nothing patched: 7 of 300 runs at sys.setswitchinterval(1e-6), 0 of 200
    at the default interval). The pause is injected on the instance's
    `_submit_record` for the racing label only: it stands for the racing thread
    being descheduled between the lock release and the submit."""
    a = _alloc(tmp_path, reaper_deadline_s=5.0)
    a.open(workers=[])
    orig = a._submit_record
    snapped = threading.Event()
    final_in = threading.Event()

    def submit(label, snap):
        if label == "TRIAL_RESULT":
            snapped.set()
            final_in.wait(10)            # descheduled after the lock was released
            return orig(label, snap)
        job = orig(label, snap)
        if label == "CLOSED":
            final_in.set()
        return job

    a._submit_record = submit
    t = threading.Thread(target=lambda: a.queue_record("TRIAL_RESULT"), daemon=True)
    t.start()
    assert snapped.wait(5)
    a.begin_close("s408a_cancel")       # e.g. the observer's cancel
    t.join(10)
    out = a.close()
    assert out["close_report"] == "written", out
    raw = _read_raw(a, A.RECORD_FILE)
    rec = json.loads(raw)
    rep = _read(a, A.CLOSE_REPORT_FILE)
    assert rep["final_record"]["written"] is True
    # the agreement F4 promises
    assert (rec["label"], rec["state"]) == ("CLOSED", A.ALLOC_CLOSED), (rec["label"],
                                                                        rec["state"])
    assert rep["final_record"]["sha256"] == hashlib.sha256(raw).hexdigest()


# ===========================================================================
# F2a / Q3b: a failed open() by a BaseException that is not an Exception
# ===========================================================================
@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "s408a BREAK F2a: open()'s unwind is `except Exception` (allocation.py:881); a "
    "KeyboardInterrupt (SIGINT) during open() leaves the observer thread running, "
    "the allocation's SIGTERM handler installed and state OPEN. Step 1 calls "
    "open() outside its own try (window_optimizer_integration_final.py:1377, before the try at :1381), so "
    "nothing else unwinds it"))
def test_s408a_f2a_keyboardinterrupt_during_open_sweep_unwinds(tmp_path):
    marker, prev = _marker_handler()
    a = None
    try:
        a = _alloc(tmp_path, install_sigterm=True, observer_period_s=0.05)

        def sweep():
            raise KeyboardInterrupt("s408a: SIGINT during the startup sweep")
        a._sweep_siblings = sweep
        with pytest.raises(KeyboardInterrupt):
            a.open(workers=[{"worker_id": "h:gpu0"}], sweep=True)
        facts = {"state": a.state,
                 "observer_alive": a._observer.is_alive(),
                 "writer_alive": a.writer.thread.is_alive(),
                 "handler_restored": signal.getsignal(signal.SIGTERM) == marker}
        assert facts == {"state": A.ALLOC_CLOSED, "observer_alive": False,
                         "writer_alive": False, "handler_restored": True}, facts
    finally:
        if a is not None and a.state != A.ALLOC_CLOSED:
            a.close("s408a_cleanup")
        signal.signal(signal.SIGTERM, prev)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "s408a BREAK Q3b: a KeyboardInterrupt after the listener is published "
    "(allocation.py:860-864, then add_worker at :877) escapes `except Exception`; the "
    "listener stays bound and accepting, and no close runs"))
def test_s408a_q3b_keyboardinterrupt_after_publish_leaves_no_listener(tmp_path):
    marker, prev = _marker_handler()
    a = None
    try:
        a = _alloc(tmp_path, install_sigterm=True, observer_period_s=0.05)

        def add_worker(**kw):           # noqa: ARG001
            raise KeyboardInterrupt("s408a: SIGINT after the listener was published")
        a.add_worker = add_worker
        with pytest.raises(KeyboardInterrupt):
            a.open(workers=[{"worker_id": "h:gpu0"}])
        port = a.listener.getsockname()[1] if a.listener is not None else None
        bound = port is not None and _listening(port)
        assert not bound, f"listener still accepting on {port}; state {a.state}"
    finally:
        if a is not None and a.state != A.ALLOC_CLOSED:
            a.close("s408a_cleanup")
        signal.signal(signal.SIGTERM, prev)


# ===========================================================================
# F2a: a storage failure before the try (the record folder)
# ===========================================================================
@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "s408a GAP F2a: os.makedirs(record_dir) runs BEFORE open()'s try "
    "(allocation.py:806), after the state was set OPEN (:805). A storage "
    "failure there leaves the object OPEN with an allocation_id, and no record, "
    "no OPEN_FAILED cause and no close"))
def test_s408a_f2a_record_folder_storage_failure_is_not_half_open(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    a = A.Allocation(os.path.join(str(blocker), "alloc"), reaper_deadline_s=2.0,
                     install_sigterm=False, grace_s=1.0, post_kill_check_s=1.0)
    with pytest.raises(OSError):
        a.open(workers=[])
    facts = {"state": a.state, "allocation_id_set": bool(a.allocation_id),
             "primary_cause": (a.primary_cause or {}).get("kind"),
             "threads": sorted(t.name for t in threading.enumerate()
                               if t.name.startswith("alloc-"))}
    # no half-open object: CLOSED with the open failure named
    assert facts["state"] == A.ALLOC_CLOSED and facts["primary_cause"] == "open_failed", facts


# ===========================================================================
# Q6: an ack handled after the reaper's final snapshot
# ===========================================================================
@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "s408a GAP Q6: note_ack does not check CLOSING/CLOSED (allocation.py:2104-2132); "
    "an ack the serve thread dequeues after the reaper's final snapshot is "
    "'accepted' and its retried kernel failure goes to memory only: not in the "
    "final record, not in the close report, no reap error says so"))
def test_s408a_q6_failure_noted_after_final_snapshot_reaches_a_file(tmp_path):
    clk = FakeClock()
    a = _alloc(tmp_path, clock=clk, reaper_deadline_s=3.0)
    a.open(workers=[{"worker_id": "h:gpu0"}])
    a.reserve_boundary("R1", 1)
    g = a.trial_gate("R1", 1, 180.0)
    g.decide(0, False)
    g.note_boundary_sent("c1", _reg("h:gpu0", a, stamp=clk()), True)
    seq = a.admissible_tuple()["boundary_seq"]
    ack = _ack(g, "h:gpu0", stamp=clk(), kernel_action_seq=seq,
               resets_for_seq=(1 if seq > 0 else 0),
               prior_kernel_action_failure=_prior("[Errno 28] s408a", "R0", 0, 1.0))
    # the cancel lands; the reaper finishes (final CLOSED version queued) ...
    a.begin_close("s408a_cancel")
    a.join_close(10)
    # ... and the serve thread then handles an ack read before the socket closed
    outcome = g.note_ack("c1", "h:gpu0", ack)
    a.close()
    in_memory = [k["why"] for k in a.kernel_action_failures]
    rec = _read(a, A.RECORD_FILE)
    rep = _read(a, A.CLOSE_REPORT_FILE)
    on_disk = [k["why"] for k in rec.get("kernel_action_failures", [])]
    in_report = [k["why"] for k in rep.get("kernel_action_failures", [])]
    facts = {"ack_outcome": outcome, "state_at_ack": A.ALLOC_CLOSED,
             "in_memory": in_memory, "record": on_disk, "report": in_report,
             "reap_errors": rep.get("reap_errors")}
    assert in_memory == ["[Errno 28] s408a"], facts
    assert on_disk == in_memory or in_report == in_memory, facts


# ===========================================================================
# Q2c: a failed boundary send after the cutoff, for an in-time REGISTER
# ===========================================================================
def test_s408a_q2c_post_cutoff_send_failure_counts_as_shortage_at_cutoff_FACT(tmp_path):
    """Two expected, three workers. h:gpu0 REGISTERs at 170 and is accepted at
    171. A serve pass is held across the cutoff (180). After it: h:gpu2, which
    registered at 180.5, is sent its boundary at 181 and its ack is refused at
    182 (row 1); h:gpu1, whose REGISTER arrived at 175 (in time), is sent its
    boundary only at 183 and that send FAILS (row 3, a failed send).

    Measured: the send failure at 183 is counted as a shortage AT the cutoff
    (row 4, 180), because `_qualified_workers_at` drops a connection whose
    `qualified_mono` is None (allocation.py:2289) whatever the failure's time; it
    therefore beats the refusal at 182. Under v6 3.5 row 3 ("the trial_boundary
    send fails ... After the cutoff, if the qualified count is now below
    expected") the cause would be the refusal at 182. Recorded as a FACT for the
    owner; the test asserts what the code does."""
    clk = FakeClock()
    a = _alloc(tmp_path, clock=clk, reaper_deadline_s=3.0)
    a.open(workers=[{"worker_id": "h:gpu0"}, {"worker_id": "h:gpu1"},
                    {"worker_id": "h:gpu2"}])
    try:
        g = a.trial_gate("R1", 2, 180.0)
        clk.at(0.0)
        g.decide(0, False)
        clk.at(170.0)
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk()), True)
        clk.at(171.0)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk())) == "accepted"
        # held serve pass: h:gpu2 registered after the cutoff, sent at 181,
        # refused at 182; h:gpu1's REGISTER (stamp 175) sent at 183, send fails
        clk.at(181.0)
        g.note_boundary_sent("c2", _reg("h:gpu2", a, stamp=1000.0 + 180.5), True)
        clk.at(182.0)
        assert g.note_ack("c2", "h:gpu2",
                          _ack(g, "h:gpu2", stamp=clk(), run_id="wrong")) == "refused"
        clk.at(183.0)
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=1000.0 + 175.0), False,
                             error="BrokenPipeError: s408a")
        clk.at(184.0)
        d = g.decide(0, False)
        assert (d.terminal_class, d.observed_mono) == (A.TC_WORKER_ADMISSION_TIMEOUT,
                                                      1180.0), (d.terminal_class,
                                                                d.observed_mono, d.reason)
        assert "1 by the cutoff" in d.reason, d.reason
    finally:
        a.close()
