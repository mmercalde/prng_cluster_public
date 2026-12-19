"""Attack s401a on the U-34 fix round 1 (s398a). CPU only; no GPU, no rig, no pipeline.

Tree: c55b5bd + package_s398a.diff (s365a + s398a). Helpers are the package's own
(tests/test_u34b_allocation.py, tests/test_u34b_worker.py).

Each test is named after the attack item. A test whose name ends `_HELD` is a
control: it passes on the package and shows the property holds. A test whose name
ends `_FINDING` asserts the property the design states and FAILS on the package;
ATTACK_s401a.md gives the classification (BREAK / GAP / limit).

Run:
    CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider \
        tests/attack_s401a --basetemp=<dir outside the worktree>
"""
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tests"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import miner.allocation as A                                    # noqa: E402
import miner.range_miner_worker as W                            # noqa: E402
from test_u34b_allocation import FakeClock, _ack, _alloc, _open_with_clock, _reg  # noqa: E402
from test_u34b_worker import _fresh, env, mk, spin, admit, tb, tc, events  # noqa: E402,F401


def _two(tmp_path, clk, expected=2):
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0"}, {"worker_id": "h:gpu1"}])
    g = a.trial_gate("R1", expected, 180.0)
    clk.at(0.0)
    assert g.decide(0, False).kind == "wait"
    return a, g


# ===========================================================================
# Item 1: X1
# ===========================================================================
def test_1a_x1_interleaved_two_connections_dict_form_HELD(tmp_path):
    """c0 streams results stamped after c1's deadline across several passes that end
    `count_guard` (the coordinator's dict form); c1's in-time ack, still in its
    reader's put retry, is dequeued three passes later and is accepted."""
    clk = FakeClock()
    a, g = _two(tmp_path, clk)
    try:
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0))) == "accepted"
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.at(175.0)), True)  # deadline 190
        ack1 = _ack(g, "h:gpu1", stamp=1000.0 + 189.9)
        for i, t in enumerate((190.3, 190.6, 190.9)):
            clk.at(t)
            g.note_drain_pass("count_guard", {"c0": clk.t - 0.01})
            assert g.decide(0, False).kind == "wait", i
        clk.at(191.2)
        assert g.note_ack("c1", "h:gpu1", ack1) == "accepted"
        assert g.decide(0, False).kind == "proceed"
    finally:
        a.close()


def test_1b_x1_reconnect_same_worker_identity_HELD(tmp_path):
    """w1 drops on c1 while awaiting (EOF), reconnects on c1b. Late-stamped residual
    frames of the OLD connection c1, dequeued after the reconnect, never expire the
    NEW connection's window; c1b's in-time ack is accepted."""
    clk = FakeClock()
    a, g = _two(tmp_path, clk)
    try:
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0))) == "accepted"
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.at(100.0)), True)
        clk.at(101.0)
        g.note_drop("c1", "eof")
        g.note_boundary_sent("c1b", _reg("h:gpu1", a, stamp=clk.at(150.0)), True)  # deadline 165
        ack = _ack(g, "h:gpu1", stamp=1000.0 + 164.9)
        clk.at(165.4)
        g.note_drain_pass("count_guard", {"c1": 1000.0 + 165.3, "c0": 1000.0 + 165.3})
        assert g.conns["c1b"].outcome == "awaiting"
        assert g.note_ack("c1b", "h:gpu1", ack) == "accepted"
        assert g.decide(0, False).kind == "proceed"
    finally:
        a.close()


def test_1c_x1_silent_connection_bounded_by_pass_rule_HELD(tmp_path):
    """c1 goes silent for good while c0 keeps the queue busy (no pass ever ends
    `empty`). c1 is expired after at most N+1 passes past its deadline, with
    cause time = its deadline."""
    clk = FakeClock()
    a, g = _two(tmp_path, clk)
    try:
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0))) == "accepted"
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.at(175.0)), True)
        t, n, d = 190.0, 0, None
        while n < 100:
            t += 0.25
            n += 1
            clk.at(t)
            g.note_drain_pass("count_guard", {"c0": clk.t})
            d = g.decide(0, False)
            if d.kind == "fail":
                break
        assert d.kind == "fail" and d.terminal_class == A.TC_BOUNDARY_UNCONFIRMED
        assert n <= a.expiry_max_deferred_passes + 1, n
        assert d.observed_mono == 1000.0 + 190.0
    finally:
        a.close()


def test_1d_x1_out_of_order_stamps_HELD(tmp_path):
    """Stamps of one connection arrive across passes out of order (an older
    stamp in a later pass). The max is kept, an older stamp never lowers it, and an
    in-time stamp never expires the window."""
    clk = FakeClock()
    a, g = _two(tmp_path, clk, expected=1)
    try:
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.at(175.0)), True)
        clk.at(190.2)
        g.note_drain_pass("count_guard", {"c1": 1000.0 + 189.0})
        assert g.conns["c1"].outcome == "awaiting"
        g.note_drain_pass("count_guard", {"c1": 1000.0 + 185.0})
        assert g.conns["c1"].last_frame_mono == 1000.0 + 189.0
        assert g.conns["c1"].outcome == "awaiting"
        g.note_drain_pass("count_guard", {"c1": 1000.0 + 190.1})
        assert g.conns["c1"].outcome == "expired"
    finally:
        a.close()


@pytest.mark.xfail(strict=True, reason="LIMIT (ATTACK_s401a item 1): an ack stamped "
                   "within one stamp-to-put latency of its deadline can be expired by an "
                   "`empty` drain; measured gap p99 <= 0.042 ms (emulation)")
def test_1e_x1_empty_drain_between_stamp_and_put_LIMIT(tmp_path):
    """The `empty` rule assumes an empty queue means no ack is in flight. A reader
    stamps at decode (COORD:11386) and puts later (COORD:11560); a drain that finds
    the queue empty in between ends `empty`, and the window expires although its
    ack carries an in-time stamp. The ack is then `ignored`. The exposure is one
    stamp-to-put latency before the deadline (measured: see ATTACK_s401a item 1)."""
    clk = FakeClock()
    a, g = _two(tmp_path, clk, expected=1)
    try:
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.at(175.0)), True)
        ack = _ack(g, "h:gpu1", stamp=1000.0 + 189.999)      # stamped, not yet put
        clk.at(190.01)
        g.note_drain_pass("empty", {})
        out = g.note_ack("c1", "h:gpu1", ack)
        assert out == "accepted", f"in-time ack (stamp 189.999 <= 190.0) was {out!r}"
    finally:
        a.close()


# ===========================================================================
# Item 4 (a) and item 2: X4
# ===========================================================================
def test_4a_x4_trial_complete_failure_then_boundary_retry_succeeds_HELD(env):
    """Kernel action fails at trial_complete (cache root is a FILE); the root is
    then fixed and the next trial_boundary re-offers seq 1. The action runs: the
    kernel table is cleared, CUPY_CACHE_DIR is a NEW folder under the root, the ack
    reads applied / resets_for_seq 1 / kernel_action_seq 1 (what the gate's
    `_check_ack` requires for seq 1), and the budget is reset exactly once, at the
    successful apply. No trial runs on a worker whose kernels were not applied."""
    h, spool, root, fake = env
    w = mk(h.port, spool, kernel="per_trial", cache_root=root)
    t, box = spin(w)
    try:
        c1 = h.next_conn()
        admit(h, c1, "R1")
        bad = os.path.join(root, "not_a_dir")
        open(bad, "w").close()
        w.kernel_cache_root = bad
        w._recovery_spent_s = 12.5
        c1.send_msg(tc(1, "R1", "", 0))
        c2 = h.next_conn()
        h.recv(c2, "register")
        # untouched by the failed action (the post-completion dial itself is
        # charged, COORD-side design A23: worker :3009-3054)
        assert 12.5 <= w._recovery_spent_s < 13.5, w._recovery_spent_s
        assert fake._kernel_cache, "kernel table cleared by a failed action"
        cupy_before = os.environ.get("CUPY_CACHE_DIR")
        w.kernel_cache_root = root                                    # storage back
        c2.send_msg(tb(1, "R1", "", "R2", trial=0))
        ack = h.recv(c2, "boundary_ack")
        assert ack.outcome == "applied", ack
        assert (ack.boundary_seq, ack.resets_for_seq, ack.kernel_action_seq) == (1, 1, 1), ack
        assert ack.state == "idle" and not ack.current_stripe_id
        assert not fake._kernel_cache, "kernel table not cleared on the retry"
        assert os.environ["CUPY_CACHE_DIR"] != cupy_before
        assert os.path.dirname(os.environ["CUPY_CACHE_DIR"]) == root
        assert w._recovery_spent_s == 0.0
        assert len(events(w, "KERNEL_ACTION_FAILED")) == 1
        assert not events(w, "TRANSPORT_LOSS")
    finally:
        w.shutdown()
        t.join(5)


def test_2a_x4_failure_on_boundary_retry_keeps_budget_HELD(env):
    """trial_complete fails with the budget at 40; the trial_boundary retry fails
    too. The budget reads 20 (plus the post-completion dial's own charge) after
    both; the worker stops `kernel_action_failed`,
    zero reconnects, the ack names it."""
    h, spool, root, fake = env
    w = mk(h.port, spool, kernel="per_trial", cache_root=root)
    t, box = spin(w)
    try:
        c1 = h.next_conn()
        admit(h, c1, "R1")
        bad = os.path.join(root, "not_a_dir")
        open(bad, "w").close()
        w.kernel_cache_root = bad
        w._recovery_spent_s = 20.0                 # budget 30 (mk default)
        c1.send_msg(tc(1, "R1", "", 0))
        c2 = h.next_conn()
        h.recv(c2, "register")
        spent = w._recovery_spent_s
        assert 20.0 <= spent < 21.0, spent
        c2.send_msg(tb(1, "R1", "", "R2", trial=0))
        ack = h.recv(c2, "boundary_ack")
        assert ack.outcome == W.STOP_CAUSE_KERNEL_ACTION_FAILED
        t.join(10)
        assert 20.0 <= w._recovery_spent_s < 21.0, w._recovery_spent_s   # never reset
        assert w._stop_cause == W.STOP_CAUSE_KERNEL_ACTION_FAILED
        assert w.reconnect_attempts_total == 0
    finally:
        w.shutdown()
        t.join(5)


def test_2b_x4_failure_at_first_boundary_after_good_trials_HELD(env):
    """Two good trials (seq 1 via trial_complete), then the root breaks and the
    seq-2 trial_complete fails: applied stays seq 1, the budget is untouched, the
    stale folder is still CUPY_CACHE_DIR, and no extra folder was left by the
    failed attempt."""
    h, spool, root, fake = env
    w = _fresh(env)
    assert w._on_boundary_frame(tc(1, "R1", "", 0)) == "applied"
    folder1 = os.environ["CUPY_CACHE_DIR"]
    w.admitted_run_id = "R2"
    w._recovery_spent_s = 33.0
    n_before = len(os.listdir(root))
    bad = os.path.join(root, "not_a_dir")
    open(bad, "w").close()
    w.kernel_cache_root = bad
    with pytest.raises(W.KernelActionFailed):
        w._on_boundary_frame(tc(2, "R2", "R1", 1))
    assert w.applied_tuple["boundary_seq"] == 1
    assert w._recovery_spent_s == 33.0
    assert os.environ["CUPY_CACHE_DIR"] == folder1
    assert len(os.listdir(root)) == n_before + 1          # only the file `bad`


# ===========================================================================
# Item 5: s398a's two stated leftovers
# ===========================================================================
def test_5a_accepted_connection_drop_still_counts_FINDING(tmp_path):
    """w0 is accepted on c0, then c0 hits EOF before the stage starts and w0 never
    comes back. w1 is accepted. The gate still counts w0 confirmed and returns
    `proceed`; the coordinator's own admission block then waits up to
    worker_admission_timeout from that moment (COORD:10347-10375), past the gate's
    cutoff, and its reason names no gate fact. Expected: a dropped connection is not
    a confirmed worker."""
    clk = FakeClock()
    a, g = _two(tmp_path, clk)
    try:
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0))) == "accepted"
        clk.at(20.0)
        g.note_drop("c0", "eof")
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.at(30.0)), True)
        assert g.note_ack("c1", "h:gpu1", _ack(g, "h:gpu1", stamp=clk.at(31.0))) == "accepted"
        d = g.decide(0, False)
        assert d.kind != "proceed", (
            f"gate proceeds on {sorted(g.confirmed_workers())}; c0 outcome "
            f"{g.conns['c0'].outcome!r} after EOF")
    finally:
        a.close()


class _SecondCommitStall(A.FileRecordStore):
    def __init__(self):
        self.gate = threading.Event()
        self.n = 0

    def commit(self, tmp, path):
        if path.endswith(A.CLOSE_REPORT_FILE):
            self.n += 1
            if self.n == 2:
                self.gate.wait(30.0)
        super().commit(tmp, path)


def test_5b_second_rename_stall_on_time_on_disk_unavailable_in_memory_FINDING(tmp_path):
    """The first landing is read back by the deadline, so `_settle_close_report`
    builds `landed_by_deadline`; the SECOND rename then stalls past the reaper
    deadline (the same stall point as s385a X3, one rename later). The reaper
    returns UNAVAILABLE; when the rename completes the file reads on time.
    Expected (G4): never reads clean while memory says UNAVAILABLE."""
    store = _SecondCommitStall()
    a = _alloc(tmp_path, reaper_deadline_s=1.0, record_store=store)
    a.open(workers=[])
    a.begin_close(A.TC_CANCELLED)
    out = a.join_close(timeout=5.0)
    path = os.path.join(a.record_dir, A.CLOSE_REPORT_FILE)
    mid = json.load(open(path))
    store.gate.set()
    t0 = time.time()
    while store.n < 2 or time.time() - t0 < 0.5:
        time.sleep(0.05)
        if time.time() - t0 > 5:
            break
    time.sleep(0.3)
    body = json.load(open(path))
    try:
        assert "written_after_deadline" in mid and \
            mid["written_after_deadline"].get("state") == "landing_unconfirmed", mid
        assert str(out["close_report"]).startswith("UNAVAILABLE"), out
        assert "written_after_deadline" in body, (
            f"memory {out['close_report']!r}; disk keys {sorted(body)}; "
            f"landed_by_deadline={body.get('landed_by_deadline')}")
    finally:
        a.close()


_KILL_CHILD = textwrap.dedent("""
    import os, sys, threading
    sys.path.insert(0, {root!r})
    import miner.allocation as A
    class S(A.FileRecordStore):
        n = 0
        def write_tmp(self, path, data):
            if path.endswith(A.CLOSE_REPORT_FILE):
                S.n += 1
                if S.n == 2:
                    print("FIRST_LANDED", flush=True)
                    threading.Event().wait()
            return super().write_tmp(path, data)
    a = A.Allocation({d!r}, reaper_deadline_s=30.0, install_sigterm=False,
                     record_store=S())
    a.open(workers=[])
    print("RECORD_DIR", a.record_dir, flush=True)
    a.begin_close(A.TC_CANCELLED)
    a.join_close(timeout=60.0)
""")


def test_3_x3_kill_between_first_write_and_rewrite_HELD(tmp_path):
    """SIGKILL the Step 1 process after the first landing and before the rewrite.
    On disk: the close report reads PRESUMED LATE (`written_after_deadline`,
    state `landing_unconfirmed`, its deadline, completion None), never clean."""
    d = str(tmp_path / "alloc")
    p = subprocess.Popen([sys.executable, "-c", _KILL_CHILD.format(root=_ROOT, d=d)],
                         stdout=subprocess.PIPE, text=True)
    rec = None
    try:
        t0 = time.time()
        while time.time() - t0 < 30:
            line = p.stdout.readline()
            if line.startswith("RECORD_DIR"):
                rec = line.split(None, 1)[1].strip()
            if line.startswith("FIRST_LANDED"):
                break
        os.kill(p.pid, signal.SIGKILL)
        p.wait(10)
    finally:
        if p.poll() is None:
            p.kill()
    body = json.load(open(os.path.join(rec, A.CLOSE_REPORT_FILE)))
    wad = body.get("written_after_deadline")
    assert "landed_by_deadline" not in body, sorted(body)
    assert wad and wad["state"] == "landing_unconfirmed" and wad["completed_mono"] is None
    assert isinstance(wad["deadline_mono"], float)
    assert not os.path.exists(os.path.join(rec, A.CLOSE_REPORT_FILE + ".tmp"))


# ===========================================================================
# Item 7: the coordinator's half of X1 (kills mutants MX1a, MX1b)
# ===========================================================================
def test_7_x1_coordinator_feeds_each_connection_only_its_own_stamps_HELD(tmp_path, monkeypatch):
    """A real two-worker loopback trial in allocation mode. Every per-connection
    stamp the serve loop hands `note_drain_pass` (COORD:10249) must be the stamp of
    a frame sent by THAT connection's worker, and at least one pass must hand one
    over. s398a's own tests drive the gate directly and never check this wiring:
    feeding `{}` (MX1a) or one global max to every connection (MX1b, the s365a X1
    rule moved into the coordinator) survives them."""
    import miner.range_miner_coordinator as COORD
    from test_u34b_allocation import _AllocWorker, _run_trial_async
    stamp_wid = {}
    orig_stamp = COORD.RangeMinerCoordinator.stamp_frame_arrival

    def _stamp(msg, at=None):
        orig_stamp(msg, at=at)
        v = getattr(msg, COORD.FRAME_ARRIVAL_ATTR, None)
        if v is not None:
            stamp_wid[v] = getattr(msg, "worker_id", None)
    monkeypatch.setattr(COORD.RangeMinerCoordinator, "stamp_frame_arrival", staticmethod(_stamp))
    seen = []
    orig_ndp = A.TrialBoundaryGate.note_drain_pass

    def _ndp(self, drain_stop, per_conn_max=None):
        if isinstance(per_conn_max, dict) and per_conn_max:
            seen.append([(self.conns[c].worker_id if c in self.conns else None,
                          stamp_wid.get(v, "UNKNOWN"), v) for c, v in per_conn_max.items()])
        return orig_ndp(self, drain_stop, per_conn_max)
    monkeypatch.setattr(A.TrialBoundaryGate, "note_drain_pass", _ndp)

    a = _alloc(tmp_path, reaper_deadline_s=3.0)
    a.open(workers=[{"worker_id": "fakehost:gpu0"}, {"worker_id": "fakehost:gpu1"}])
    holder = _run_trial_async(tmp_path, a, expected=2)
    port = a.listener.getsockname()[1]
    ws = [_AllocWorker(port, "fakehost", g, a) for g in (0, 1)]
    try:
        for w in ws:
            w.connect_register()
            w.start_loop()
        holder["thread"].join(30.0)
        assert "err" not in holder, holder.get("err")
        assert seen, "no pass ever handed the gate a per-connection stamp"
        bad = [row for rows in seen for row in rows
               if row[0] is not None and row[0] != row[1]]
        assert not bad, f"stamps of another worker handed to a connection: {bad[:4]}"
    finally:
        for w in ws:
            w.stop()
        a.close()
