"""U-34 option (b) CPU build, brief s356a: gates for design note v6 and attack s352a.

CPU only (CUDA_VISIBLE_DEVICES=""); real coordinator, real loopback sockets, stub
sink, no GPU, no rig. Each of attack s352a's twelve items has a test named after
it, built from the attack's probe, that FAILS on the build without that item's fix
(evidence: READY_s356a.md, revert table) and PASSES with it.

Run:
    source ~/venvs/torch/bin/activate
    CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_u34b_allocation.py \
        --basetemp=<dir outside the worktree's tmp>
"""
import dataclasses
import hashlib
import importlib.util
import json
import os
import select
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import traceback

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tests"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import miner.allocation as A                                   # noqa: E402
import miner.range_miner_coordinator as COORD                  # noqa: E402
import miner.range_miner_protocol as P                         # noqa: E402
from miner.range_miner_worker import MinerFramedSocket         # noqa: E402

PINNED = "7f92422"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
class FakeClock:
    """A scripted monotonic clock (v6 A24: "real coordinator logic, scripted
    monotonic clock"). Starts at 1000 so a wall-clock value is far off it."""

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


def _open_with_clock(tmp, clock, workers, **kw):
    a = _alloc(tmp, clock=clock, **kw)
    a.open(workers=workers)
    return a


# ===========================================================================
# THE TWELVE (attack s352a section 5)
# ===========================================================================
def test_g1_ack_deferral_bounded(tmp_path):
    """P1f: a confirmed worker keeps the inbound queue non-empty (never full), so no
    drain ends `empty`; a worker registered at 175 s that never acks must still be
    declared `boundary_unconfirmed` at its own deadline (190 s), not left
    undecided at 320 s."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0"}, {"worker_id": "h:gpu1"}])
    try:
        g = a.trial_gate("R1", 2, 180.0)
        clk.at(0.0)
        assert g.decide(0, False).kind == "wait"
        # worker 0 registers at 10, acks at 11 (confirmed; it then streams results)
        clk.at(10.0)
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0))) == "accepted"
        # worker 1 registers at 175 and never acks
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.at(175.0)), True)
        decided = None
        first_post_deadline = None
        t = 175.0
        while t < 320.0:
            t += 0.25
            clk.at(t)
            # every pass ends on its drain budget; the frames dequeued are worker
            # 0's results ON c0, stamped a moment ago (P1f: 40-58 queued, max 1024)
            g.note_drain_pass("count_guard", {"c0": clk.t - 0.05})
            if first_post_deadline is None and t > 190.0:
                # [s403a N1] c0's later stamps must NOT expire c1 (X1): after the
                # first pass past c1's deadline, c1 is still awaiting.
                first_post_deadline = g.conns["c1"].outcome
            d = g.decide(0, False)
            if d.kind == "fail":
                decided = (d, t)
                break
        assert decided is not None, "no decision by 320 s (G1: deferral unbounded)"
        d, t = decided
        assert d.terminal_class == A.TC_BOUNDARY_UNCONFIRMED, d
        assert first_post_deadline == "awaiting", first_post_deadline   # [s403a N1]
        # [s403a N1] declared AT its own deadline: the cause time is the deadline.
        assert d.observed_mono == 1000.0 + 190.0, d.observed_mono
        # [s398a X1] c0's later frames prove nothing about c1's ack (another
        # reader's puts interleave out of stamp order), so c1 expires on the
        # pass bound: deadline + (N + 1) passes of 0.25 s at most.
        bound = 190.0 + (a.expiry_max_deferred_passes + 1) * 0.25
        assert t <= bound, f"declared at {t}, deadline 190, pass bound {bound}"
        # [s398a X1] arm 1b: a frame FROM c1 ITSELF stamped after its deadline
        # expires the window on that pass (c1's reader puts in stamp order).
        g1b = a.trial_gate("R1b", 1, 180.0)
        clk.at(0.0)
        g1b.decide(0, False)
        g1b.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.at(175.0)), True)
        clk.at(190.25)
        g1b.note_drain_pass("count_guard", {"c1": 1000.0 + 190.1})
        d1b = g1b.decide(0, False)
        assert d1b.kind == "fail" and d1b.terminal_class == A.TC_BOUNDARY_UNCONFIRMED, d1b
        # second arm: dequeued frames all stamped BEFORE the deadline (an old
        # backlog) -> bounded by expiry_max_deferred_passes
        g2 = a.trial_gate("R2", 1, 180.0)
        clk.at(0.0)
        g2.decide(0, False)
        g2.note_boundary_sent("c2", _reg("h:gpu1", a, stamp=clk.at(175.0)), True)
        clk.at(190.5)
        n = 0
        while g2.decide(0, False).kind != "fail":
            g2.note_drain_pass("count_guard", {"c2": 1000.0 + 100.0})   # stamped long before
            n += 1
            assert n <= a.expiry_max_deferred_passes + 1, "deferral not bounded by N passes"
    finally:
        a.close()


def test_g2_register_qualifies_at_arrival_stamp(tmp_path):
    """P1e/P1e': REGISTER arrives 179.5 s, the serve pass is held 179-182 s, so the
    boundary is sent at 182 s; the ack arrives at 183 s. Today's predicate admits
    this; v6's literal "qualified at send" aborted it at 182 s. It must admit."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0"}])
    try:
        g = a.trial_gate("R1", 1, 180.0)
        clk.at(0.0)
        assert g.decide(0, False).kind == "wait"
        reg = _reg("h:gpu0", a, stamp=clk.at(179.5))
        clk.at(182.0)                       # held pass: the send happens now
        g.note_boundary_sent("c0", reg, True)
        d = g.decide(0, False)
        assert d.kind == "wait", f"aborted at 182 s: {d}"
        clk.at(183.0)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.t)) == "accepted"
        assert g.decide(0, False).kind == "proceed"
        # control: a REGISTER that ARRIVES after the cutoff still does not count
        g2 = a.trial_gate("R2", 1, 180.0)
        clk.at(0.0)
        g2.decide(0, False)
        reg2 = _reg("h:gpu0", a, stamp=clk.at(181.0))
        g2.note_boundary_sent("c1", reg2, True)
        d2 = g2.decide(0, False)
        assert d2.kind == "fail" and d2.terminal_class == A.TC_WORKER_ADMISSION_TIMEOUT, d2
    finally:
        a.close()


def test_g3_one_monotonic_clock_for_causes(tmp_path):
    """P1g: a cancel offered first must stay the primary cause when a boundary
    expiry is offered 50 ms later. Both go through the real paths (the cancel
    observer, the gate's offer); a wall-clock stamp is refused; every M7 time field
    names its clock."""
    a = _alloc(tmp_path, observer_period_s=0.01)
    a.open(workers=[{"worker_id": "h:gpu0"}])
    try:
        g = a.trial_gate("R1", 1, 180.0)
        a.request_cancel_file(a.allocation_id)
        t0 = time.time()
        while a.primary_cause is None and time.time() - t0 < 3.0:
            time.sleep(0.005)
        time.sleep(0.05)
        a.offer_cause(A.TC_BOUNDARY_UNCONFIRMED, "expired", observed_mono=time.perf_counter())
        assert a.primary_cause["kind"] == A.TC_CANCELLED, a.primary_cause
        with pytest.raises(ValueError):
            a.offer_cause("x", "wall", observed_mono=time.time())
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=time.perf_counter()), True)
        for rec in g.m7:
            for k, v in rec.items():
                if isinstance(v, float) and k not in ("window_s", "latency_s"):
                    assert k.endswith("_mono") or k.endswith("_wall"), k
    finally:
        a.close()


class _BlockingStore(A.FileRecordStore):
    def __init__(self):
        self.gate = threading.Event()

    def write_tmp(self, path, data):
        self.gate.wait()
        return super().write_tmp(path, data)


def test_g4_late_close_report_marked_on_disk(tmp_path):
    """P2a: the store is blocked; the reaper returns the close report UNAVAILABLE at
    its deadline; once storage recovers the report lands on disk. It must carry
    `written_after_deadline`, never read clean."""
    store = _BlockingStore()
    a = _alloc(tmp_path, reaper_deadline_s=1.0, record_store=store)
    a.open(workers=[])
    a.begin_close(A.TC_CANCELLED)
    out = a.join_close(timeout=5.0)
    assert out is not None and out["close_report"].startswith("UNAVAILABLE: record storage stalled"), out
    store.gate.set()
    path = os.path.join(a.record_dir, A.CLOSE_REPORT_FILE)
    t0 = time.time()
    while not os.path.exists(path) and time.time() - t0 < 5.0:
        time.sleep(0.02)
    assert os.path.exists(path), "close report never landed after release"
    body = json.load(open(path))
    assert "written_after_deadline" in body, sorted(body)
    assert body["written_after_deadline"]["completed_mono"] >= \
        body["written_after_deadline"]["deadline_mono"]
    assert "written_at_wall" in body
    a.close()


_G5_CHILD = textwrap.dedent("""
    import os, sys, threading, json
    sys.path.insert(0, {root!r})
    import miner.allocation as A
    class S(A.FileRecordStore):
        def write_tmp(self, path, data):
            threading.Event().wait()          # storage never comes back
    a = A.Allocation({d!r}, reaper_deadline_s=1.0, install_sigterm=False,
                     record_store=S())
    a.open(workers=[])
    out = a.close()
    print(json.dumps({{"close_report": out["close_report"],
                       "unflushed": out.get("record_writer_unflushed"),
                       "writer": out.get("record_writer")}}), flush=True)
""")


def test_g5_writer_daemon_bounded_close(tmp_path):
    """P2c/P2d: with storage stalled, `close()` returns within the deadline with the
    unflushed writes named in its in-memory UNAVAILABLE cause, and the Step 1
    process EXITS (a non-daemon writer kept it alive until storage recovered)."""
    code = _G5_CHILD.format(root=_ROOT, d=str(tmp_path / "alloc"))
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, timeout=8.0)
    except subprocess.TimeoutExpired:
        pytest.fail("Step 1 process did not exit within 8 s with the writer blocked")
    wall = time.time() - t0
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["close_report"].startswith("UNAVAILABLE"), out
    assert out["unflushed"], out
    assert out["writer"].startswith("UNAVAILABLE"), out
    assert wall < 6.0, wall


def test_g6_reaper_reads_on_helpers(tmp_path):
    """P2b: the step-5 ledger read and the step-6 log hashing block on stalled
    storage; the reaper still finishes by its deadline, each `UNAVAILABLE`."""
    block = threading.Event()
    fifo = str(tmp_path / "worker.log.fifo")
    os.mkfifo(fifo)

    def stalled_ledger(run_ids):
        block.wait()
        return {}

    a = _alloc(tmp_path, reaper_deadline_s=1.5, staging_reader=stalled_ledger)
    a.open(workers=[{"worker_id": "h:gpu0", "log_path": fifo}])
    t0 = time.perf_counter()
    a.begin_close(A.TC_CANCELLED)
    out = a.join_close(timeout=4.0)
    took = time.perf_counter() - t0
    try:
        assert out is not None, "reaper still running past its deadline (G6)"
        assert took < 1.5 + 0.7, took
        assert str(out["staging_release"]).startswith("UNAVAILABLE"), out["staging_release"]
        assert str(out["log_sha256"][fifo]).startswith("UNAVAILABLE"), out["log_sha256"]
        assert out["close_report"] == "written", out["close_report"]
    finally:
        block.set()
        try:
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass
        a.close()


def test_g7_post_fence_wrap_tolerates_reaper_close(tmp_path):
    """P3b: the serve loop is paused after the fence, before the wrap; the reaper
    closes the registry socket meanwhile. The wrap must treat it as "closed by the
    reaper" (no exception, no reader, no maps), and the peer must be closed."""
    a = _alloc(tmp_path)
    a.open(workers=[])
    cl = socket.create_connection(a.listener.getsockname())
    select.select([a.listener], [], [], 2.0)

    def after_fence():
        a.begin_close(A.TC_CANCELLED)
        t0 = time.time()
        while a.registry_size() and time.time() - t0 < 3.0:
            time.sleep(0.005)
        time.sleep(0.05)

    a._test_hook_after_fence = after_fence
    cs = a.fence_accept(a.listener)
    assert cs is not None
    ok = a.prepare_accepted(cs)          # must not raise EBADF
    assert ok is False
    r, _, _ = select.select([cl], [], [], 1.0)
    assert r and cl.recv(1) == b"", "peer not closed"
    cl.close()
    a.close()


def test_g7_post_fence_arm_through_serve_trial(tmp_path):
    """A21(h2) after-fence arm through the REAL serve loop: the reaper closes the
    socket between the fence and the wrap; the serve loop must not raise and must
    leave through `fail_trial` with the original cause (the cancel)."""
    a = _alloc(tmp_path)
    a.open(workers=[{"worker_id": "h:gpu0"}])

    def after_fence():
        a._test_hook_after_fence = None
        a.begin_close(A.TC_CANCELLED)
        t0 = time.time()
        while a.registry_size() and time.time() - t0 < 3.0:
            time.sleep(0.005)
        time.sleep(0.05)

    a._test_hook_after_fence = after_fence
    holder = _run_trial_async(tmp_path, a, expected=1)
    cl = socket.create_connection(a.listener.getsockname())
    holder["thread"].join(15.0)
    cl.close()
    assert not holder["thread"].is_alive(), "serve loop hung"
    assert "err" not in holder, holder.get("err")
    res = holder["result"]
    assert res["state"] == "aborted", res["state"]
    trial = holder["coord"].ledger.get_trial(holder["result"]["run_id"])
    assert trial["terminal_class"] == A.TC_CANCELLED, dict(trial)
    a.close()


def test_n1_closing_refused_at_register_and_dispatch(tmp_path):
    """N1: within the pass running when CLOSING is set, a REGISTER is refused at
    disposition (real `_serve_register_frame`: nothing bound, no boundary sent) and
    the dispatch gate refuses a confirmed connection."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0"}, {"worker_id": "h:gpu1"}])
    g = a.trial_gate("R1", 1, 180.0)
    clk.at(0.0)
    g.decide(0, False)
    g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(1.0)), True)
    assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(2.0))) == "accepted"
    assert g.dispatch_allowed("c0") is True
    a.begin_close(A.TC_CANCELLED)
    assert g.dispatch_allowed("c0") is False
    coord = COORD.build_coordinator(staging_dir=str(tmp_path / "stg"))
    coord._alloc_gate = g
    s1, s2 = socket.socketpair()
    fs_by_sock = {s1: MinerFramedSocket(s1)}
    worker_by_sock, wconn, fs_by_worker, registered = {}, {}, {}, []
    status = coord._serve_register_frame(
        _reg("h:gpu1", a, stamp=clk.at(3.0)), s1, None, fs_by_sock, worker_by_sock,
        wconn, fs_by_worker, registered, {s1: {"registered": False}}, {})
    assert status == "reject_allocation", status
    assert not worker_by_sock and not fs_by_worker and not registered
    s2.settimeout(0.5)
    assert s2.recv(1) == b"", "refused socket not closed (or a frame was sent)"
    s2.close()
    a.close()


def test_n2_boundary_ack_takes_arrival_stamp(tmp_path):
    """N2: the coordinator's reader stamps `boundary_ack`; an ack type that refuses
    the stamp is refused at gate construction (else every ack reads as late)."""
    m = P.BoundaryAckMessage()
    COORD.RangeMinerCoordinator.stamp_frame_arrival(m)
    assert isinstance(getattr(m, COORD.FRAME_ARRIVAL_ATTR, None), float)

    @dataclasses.dataclass(slots=True)
    class FrozenAck:                      # a slotted ack: no attribute can be added
        message_type: str = "boundary_ack"
        worker_id: str = ""

    a = _alloc(tmp_path)
    a.open(workers=[])
    try:
        with pytest.raises(A.BoundaryAckTypeError):
            a.trial_gate("R1", 1, 180.0, ack_type=FrozenAck)
    finally:
        a.close()


def test_n3_admission_loss_reason_carries_process_facts(tmp_path):
    """N3: a worker lost while awaiting its ack after the cutoff ends the stage as
    `worker_admission_timeout`, and the reason carries the process facts owner
    answer 2b names: exit code, last stop cause, log sha256."""
    clk = FakeClock()
    log = tmp_path / "w0.log"
    log.write_bytes(b"worker log\n")
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0", "log_path": str(log)}])
    try:
        a.workers["h:gpu0"].exit_code = 3
        a.workers["h:gpu0"].last_stop_cause = "idle_limit"
        a.workers["h:gpu0"].pid = 777
        g = a.trial_gate("R1", 1, 180.0)
        clk.at(0.0)
        g.decide(0, False)
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(175.0)), True)
        clk.at(183.0)
        g.note_drop("c0", "eof")
        d = g.decide(0, False)
        assert d.kind == "fail" and d.terminal_class == A.TC_WORKER_ADMISSION_TIMEOUT, d
        sha = hashlib.sha256(log.read_bytes()).hexdigest()
        assert "dropped awaiting boundary_ack" in d.reason, d.reason
        assert "exit 3" in d.reason and "idle_limit" in d.reason and sha in d.reason, d.reason
    finally:
        a.close()


def test_n4_bound_per_card_ack_timeout(tmp_path):
    """N4: a rig card under `per_trial` uses ITS card's `boundary_ack_timeout`;
    the stage bound is cutoff + that value, not 180 + 15."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk,
                         [{"worker_id": "rig:gpu0", "card": "rx6600xt",
                           "kernel_action": "per_trial"}],
                         boundary_ack_timeout_by_card={"rx6600xt:per_trial": 40.0})
    try:
        g = a.trial_gate("R1", 1, 180.0)
        assert g.admission_end_if_sent_by_cutoff_s() == 220.0   # [s407a Q2b] renamed
        clk.at(0.0)
        g.decide(0, False)
        g.note_boundary_sent("c0", _reg("rig:gpu0", a, stamp=clk.at(175.0)), True)
        for t in (191.0, 200.0, 205.0):
            clk.at(t)
            g.note_drain_pass("empty", None)
            assert g.decide(0, False).kind == "wait", t
        assert g.note_ack("c0", "rig:gpu0", _ack(g, "rig:gpu0", stamp=clk.at(205.0),
                                                 kernel_action="per_trial")) == "accepted"
        assert g.decide(0, False).kind == "proceed"
    finally:
        a.close()


def test_n5_fence_hook_is_test_only_lock_exception():
    """N5 is a documentation NIT: the A21(h2) hook is marked as a TEST-ONLY
    exception to the lock rule, and it is off in production (None)."""
    import inspect
    src = " ".join(inspect.getsource(A.Allocation.__init__).replace("#", " ").split())
    assert "TEST-ONLY EXCEPTION to the lock rule" in src
    a = A.Allocation(tempfile.mkdtemp(), reaper_deadline_s=1.0, install_sigterm=False)
    assert a._test_hook_inside_fence is None and a._test_hook_after_fence is None


# ===========================================================================
# Loopback trial in allocation mode (A24 seq-0 ack; A6-TC3 (e) end frame;
# A13 per-run provenance; A21 h2 inside-fence arm)
# ===========================================================================
from test_s172_phase4_coordinator import _FakeWorker, _StubSink   # noqa: E402


class _AllocWorker(_FakeWorker):
    def __init__(self, port, wid_host, gpu, alloc, ack_mode="repeat", ack_delay=0.0,
                 inc=1):
        super().__init__("127.0.0.1", port, wid_host, gpu, "complete")
        self.alloc, self.ack_mode, self.ack_delay, self.inc = alloc, ack_mode, ack_delay, inc
        self.frames = []

    def connect_register(self):
        import dataclasses as dc
        from miner.range_miner_worker import VramCaps
        sock = socket.create_connection((self.host, self.port))
        self.fs = MinerFramedSocket(sock)
        from test_s172_phase4_coordinator import supported_variants as sv
        self.fs.send_msg(P.RegisterMessage(
            worker_id=self.worker_id, hostname=self.hostname, gpu_id=self.gpu_id,
            gpu_name="fake", backend="cuda", vram_bytes=12 * 1024 ** 3,
            capabilities={"supported_variants": sv(),
                          "seed_caps": dc.asdict(VramCaps())},
            allocation_id=self.alloc.allocation_id, incarnation=self.inc))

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
                    if self.ack_mode is None:
                        continue
                    time.sleep(self.ack_delay)
                    self.fs.send_msg(P.BoundaryAckMessage(
                        worker_id=self.worker_id, allocation_id=msg.allocation_id,
                        incarnation=self.inc, boundary_seq=msg.boundary_seq,
                        run_id=msg.run_id, admitting_run_id=msg.admitting_run_id,
                        outcome=self.ack_mode, resets_for_seq=0, kernel_action="keep",
                        kernel_action_seq=0, state="idle", current_stripe_id="",
                        pid=os.getpid()))
                elif msg.message_type == "stripe_assign":
                    self.assigns_received.append((msg.stripe_id, msg.attempt))
                    self._respond(msg)
                elif msg.message_type in ("shutdown", "trial_complete"):
                    self.end = msg
                    break
        except Exception:
            self.err = traceback.format_exc()


def _run_trial_async(tmp_path, alloc, expected=1, admission=30.0, family="java_lcg"):
    tmp = str(tmp_path)
    ds = os.path.join(tmp, "dataset.json")
    with open(ds, "w") as fh:
        fh.write('[{"draw":1},{"draw":2},{"draw":3}]')
    holder = {"sink": _StubSink()}
    orig_build = COORD.build_coordinator

    def _capture(*a, **k):
        c = orig_build(*a, **k)
        holder["coord"] = c
        return c

    def run():
        COORD.build_coordinator = _capture
        try:
            holder["result"] = COORD.run_trial_miner(
                "run-u34", None, 5, "java_lcg", [1, 2, 3], 30, 0.25, 0.25, False, ds,
                worker_pool_size=expected, staging_dir=os.path.join(tmp, "stg"),
                phase5_sink=holder["sink"], skip_min=0, skip_max=0, window_anchor=0,
                generator_phase=0, window_size=3, seed_start=0,
                serve_timeout=60.0, worker_admission_timeout=admission,
                family_name=family, workflow_phase=1, allocation=alloc)
        except Exception:                                       # noqa: BLE001
            holder["err"] = traceback.format_exc()
        finally:
            COORD.build_coordinator = orig_build

    t = threading.Thread(target=run, daemon=True)
    holder["thread"] = t
    t.start()
    time.sleep(0.2)
    return holder


def test_loopback_allocation_trial_commits_and_reserves(tmp_path):
    a = _alloc(tmp_path, reaper_deadline_s=3.0)
    a.open(workers=[{"worker_id": "fakehost:gpu0"}])
    holder = _run_trial_async(tmp_path, a)
    w = _AllocWorker(a.listener.getsockname()[1], "fakehost", 0, a)
    w.connect_register()
    w.start_loop()
    holder["thread"].join(30.0)
    w._t.join(5.0)
    try:
        assert "err" not in holder, holder.get("err")
        res = holder["result"]
        assert res["state"] == "committed", res["state"]
        al = res["allocation"]
        assert al["reserved"]["boundary_seq"] == 1 and al["reserved"]["run_id"] == res["run_id"]
        assert al["reserved"]["prev_run_id"] == ""
        assert al["end_frames"]["fakehost:gpu0"]["frame"] == "trial_complete"
        assert w.frames[0] == "trial_boundary" and w.frames[-1] == "trial_complete", w.frames
        assert w.frames.index("stripe_assign") > 0      # no stripe before the ack
        assert w.end.boundary_seq == 1 and w.end.run_id == res["run_id"]
        p = al["provenance_path"]
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == al["provenance_sha256"]
        assert al["provenance_before_after_equal"] is True
        outcomes = [r["outcome"] for r in al["m7"]]
        assert outcomes[-1] == "accepted", outcomes
    finally:
        w.stop()
        a.close()


def test_loopback_no_ack_ends_boundary_unconfirmed(tmp_path):
    a = _alloc(tmp_path, reaper_deadline_s=3.0, boundary_ack_timeout_s=0.5)
    a.open(workers=[{"worker_id": "fakehost:gpu0"}])
    holder = _run_trial_async(tmp_path, a, admission=0.3)
    w = _AllocWorker(a.listener.getsockname()[1], "fakehost", 0, a, ack_mode=None)
    w.connect_register()
    w.start_loop()
    holder["thread"].join(20.0)
    try:
        assert "err" not in holder, holder.get("err")
        assert holder["result"]["state"] == "aborted"
        tr = holder["coord"].ledger.get_trial(holder["result"]["run_id"])
        assert tr["terminal_class"] == A.TC_BOUNDARY_UNCONFIRMED, dict(tr)
        assert "stripe_assign" not in w.frames
        assert holder["result"]["allocation"]["end_frames"]["fakehost:gpu0"]["frame"] == "shutdown"
    finally:
        w.stop()
        a.close()


def test_loopback_wrong_pair_refused_before_bind(tmp_path):
    a = _alloc(tmp_path, reaper_deadline_s=3.0)
    a.open(workers=[{"worker_id": "fakehost:gpu0", "incarnation": 2}])
    holder = _run_trial_async(tmp_path, a, admission=0.5)
    w = _AllocWorker(a.listener.getsockname()[1], "fakehost", 0, a, inc=1)   # stale
    w.connect_register()
    w.start_loop()
    holder["thread"].join(20.0)
    try:
        assert "err" not in holder, holder.get("err")
        assert holder["result"]["workers_registered"] == []
        tr = holder["coord"].ledger.get_trial(holder["result"]["run_id"])
        assert tr["terminal_class"] == COORD.TC_WORKER_ADMISSION_TIMEOUT, dict(tr)
        assert "trial_boundary" not in w.frames
    finally:
        w.stop()
        a.close()


# ===========================================================================
# A20: the default route's wire bytes, both directions, against the pinned commit
# ===========================================================================
def _pinned_protocol():
    src = subprocess.run(["git", "-C", _ROOT, "show",
                          f"{PINNED}:miner/range_miner_protocol.py"],
                         capture_output=True, text=True, check=True).stdout
    import types
    mod = types.ModuleType("pinned_proto_7f92422")
    sys.modules[mod.__name__] = mod
    exec(compile(src, "pinned_proto_7f92422", "exec"), mod.__dict__)
    return mod


def test_a20_default_route_wire_bytes_identical():
    old = _pinned_protocol()
    samples = {
        "register": dict(worker_id="h:gpu0", hostname="h", gpu_id=0, gpu_name="x",
                         backend="cuda", vram_bytes=1, capabilities={"a": 1}),
        "stripe_assign": dict(worker_id="h:gpu0", stripe_id="r__st0_s0", seed_count=5,
                              payload={"k": 1}),
        "sub_stripe_result": dict(worker_id="h:gpu0", stripe_id="s", inline={"x": 1}),
        "stripe_complete": dict(worker_id="h:gpu0", stripe_id="s", elapsed_s=1.5),
        "stripe_error": dict(worker_id="h:gpu0", error="e"),
        "heartbeat": dict(worker_id="h:gpu0", busy=True),
        "shutdown": dict(worker_id="h:gpu0"),
        "status": dict(worker_id="h:gpu0", state="idle"),
    }
    for mtype, kw in samples.items():
        new_m = P._MINER_MSG_TYPES[mtype](timestamp=1.0, **kw)
        old_m = old._MINER_MSG_TYPES[mtype](timestamp=1.0, **kw)
        assert P.message_to_bytes(new_m) == old.message_to_bytes(old_m), mtype
        # both directions: each decoder reads the other's bytes to an equal message
        assert old.message_from_bytes(P.message_to_bytes(new_m))[0].to_dict() == old_m.to_dict()
        assert P.message_from_bytes(old.message_to_bytes(old_m))[0].to_dict() == new_m.to_dict()
    reg = P.RegisterMessage(worker_id="h:gpu0", timestamp=1.0)
    assert "allocation_id" not in json.loads(P.message_to_bytes(reg)[4:])
    # mutant: empty allocation keys serialised -> bytes differ
    d = dataclasses.asdict(reg)
    assert P.encode_frame(d) != P.message_to_bytes(reg)
    # allocation REGISTER carries the pair; an old decoder drops it
    reg2 = P.RegisterMessage(worker_id="h:gpu0", timestamp=1.0, allocation_id="a1",
                             incarnation=2)
    body = json.loads(P.message_to_bytes(reg2)[4:])
    assert body["allocation_id"] == "a1" and body["incarnation"] == 2
    assert old.message_from_bytes(P.message_to_bytes(reg2))[0].worker_id == "h:gpu0"
    # the frozen 8-type registry is unchanged; the old decoder refuses new types
    assert set(P._MINER_MSG_TYPES) == set(old._MINER_MSG_TYPES)
    with pytest.raises(ValueError):
        old.message_from_bytes(P.message_to_bytes(P.TrialBoundaryMessage()))


def test_a25_close_routes_one_reaper_and_restores_sigterm(tmp_path):
    """A25 arms: three callers of begin_close start ONE reaper with every trigger
    listed; SIGTERM handler restored after close (main thread).

    [s425a B167] The second trigger must reach the reaper's final snapshot
    (`miner/allocation.py` `_reap`, `rep["triggers"] = list(self.triggers)`). A
    trigger appended after that snapshot stays in memory only (owner 2026-12-18
    8:30 PM, F4 stated limit), so the test holds the reaper at its first clock
    read (`t0 = self.clock()`, before any step) until the second `begin_close`
    has returned. No sleep, no retry: the reaper waits on that event.

    [s533a B167 F3] The gate sets `entered` when the reaper reaches it. The test
    asserts `entered` before the second `begin_close`. If the gate does not engage
    (reaper thread renamed, or `t0` read from another clock), the reaper runs
    through and ends, and the test fails at once with a message naming the gate,
    not with the B167 race message."""
    import signal as _sig
    reaper_gate, entered = threading.Event(), threading.Event()

    def _gated_clock():
        if threading.current_thread().name == "alloc-reaper":
            entered.set()
            # safety bound only, so a broken build fails instead of hanging
            assert reaper_gate.wait(60.0), "test never released the reaper"
        return time.perf_counter()

    def _gate_engaged(reaper, bound_s=60.0):
        # waits for `entered`; stops early once the reaper has ended without it
        end = time.monotonic() + bound_s
        while not entered.wait(0.05):
            if not reaper.is_alive() or a._reaper_done.is_set() or time.monotonic() > end:
                return False
        return True

    prev = _sig.getsignal(_sig.SIGTERM)
    a = A.Allocation(str(tmp_path / "alloc"), reaper_deadline_s=1.0, install_sigterm=True,
                     clock=_gated_clock)
    a.open(workers=[])
    assert _sig.getsignal(_sig.SIGTERM) != prev
    a.begin_close("OPEN_FAILED: x")
    r1 = a._reaper
    assert r1 is not None
    assert _gate_engaged(r1), (
        "s425a reaper gate never engaged: the reaper did not enter _gated_clock "
        "(thread name 'alloc-reaper', Allocation.clock); the test is no longer gated (B167 F3)")
    assert r1.is_alive() and not a._reaper_done.is_set()
    a.begin_close(A.TC_CANCELLED)
    # the second call joined a reaper that is still running (none started anew)
    assert a._reaper is r1 and r1.is_alive() and not a._reaper_done.is_set()
    reaper_gate.set()
    out = a.close()
    assert a._reaper is r1
    assert [t["trigger"] for t in out["triggers"]][:2] == ["OPEN_FAILED: x", A.TC_CANCELLED]
    assert _sig.getsignal(_sig.SIGTERM) == prev


def test_s473a_a25b_trigger_added_mid_reap_reaches_report(tmp_path):
    """[s473a B167 attack] A25's gate holds the reaper BEFORE its first step, so it
    cannot see a reaper that copies `triggers` early (at its start, not at the
    final snapshot, `miner/allocation.py` `_reap`). Here the reaper is held at its
    LAST hook before the final snapshot (the reader census, step 5) and the cancel
    is added while it is held: the cancel arrives during the reap, before the
    snapshot, so it must be in the report. Deterministic: no sleep, no retry."""
    import signal as _sig
    entered, release = threading.Event(), threading.Event()

    def _census():
        entered.set()
        assert release.wait(60.0), "test never released the census"   # bound only
        return 0

    prev = _sig.getsignal(_sig.SIGTERM)
    a = A.Allocation(str(tmp_path / "alloc"), reaper_deadline_s=120.0,
                     helper_timeout_s=90.0, install_sigterm=True, reader_census=_census)
    a.open(workers=[])
    try:
        a.begin_close("OPEN_FAILED: x")
        r1 = a._reaper
        assert entered.wait(60.0), "reaper never reached the census (step 5)"
        assert r1.is_alive() and not a._reaper_done.is_set()
        a.begin_close(A.TC_CANCELLED)
        assert a._reaper is r1
    finally:
        release.set()
    out = a.close()
    assert a._reaper is r1
    assert [t["trigger"] for t in out["triggers"]][:2] == ["OPEN_FAILED: x", A.TC_CANCELLED]
    assert out.get("close_report") == "written"
    assert _sig.getsignal(_sig.SIGTERM) == prev


def test_s473a_a25c_begin_close_after_close_routes_no_second_reaper(tmp_path):
    """[s473a B167 attack] A25's gate makes every begin_close in that test land
    while the state is CLOSING, so a build that starts a second reaper from the
    CLOSED state is no longer seen (the unfixed test saw it only when it lost the
    race). Here a trigger after close() must start no reaper and leave the SIGTERM
    handler restored. The late trigger's place in the report is the owner's stated
    limit (2026-12-18 8:30 PM) and is not asserted."""
    import signal as _sig
    prev = _sig.getsignal(_sig.SIGTERM)
    a = A.Allocation(str(tmp_path / "alloc"), reaper_deadline_s=5.0, install_sigterm=True)
    a.open(workers=[])
    a.begin_close("OPEN_FAILED: x")
    r1 = a._reaper
    a.close()
    assert not r1.is_alive() and a._reaper_done.is_set()
    a.begin_close(A.TC_CANCELLED)
    assert a._reaper is r1, "a trigger after close() routed a second reaper"
    assert not [t for t in threading.enumerate()
                if t.name == "alloc-reaper" and t.is_alive()]
    assert _sig.getsignal(_sig.SIGTERM) == prev


def test_a21g_reap_does_not_wait_on_blocked_closing_write(tmp_path):
    """A21 (g) [v6 Q4a] with s352a G4: CLOSING write blocked; listener closed,
    registry socket closed (peer EOF) and SIGTERM sent while it is blocked; the
    close report is UNAVAILABLE at the deadline and lands marked once released."""
    store = _BlockingStore()
    a = _alloc(tmp_path, reaper_deadline_s=1.5, record_store=store, grace_s=0.5)
    a.open(workers=[{"worker_id": "h:gpu0"}])
    row = a.start_local_worker("h:gpu0", [sys.executable, "-c",
                                          "import time; time.sleep(60)"])
    cl = socket.create_connection(a.listener.getsockname())
    select.select([a.listener], [], [], 2.0)
    cs = a.fence_accept(a.listener)
    assert cs is not None and a.prepare_accepted(cs)
    t0 = time.perf_counter()
    a.begin_close(A.TC_CANCELLED)
    out = a.join_close(timeout=6.0)
    assert out is not None
    assert out["listener_closed_mono"] - t0 < 0.2
    assert out["registry_closed_mono"] - t0 < 0.2
    r, _, _ = select.select([cl], [], [], 0.5)
    assert r and cl.recv(1) == b""
    assert out["workers"]["h:gpu0"]["disposition"] == "RELEASED", out["workers"]
    assert out["close_report"].startswith("UNAVAILABLE: record storage stalled")
    assert row.resolution == "REAPED"
    store.gate.set()
    a.close()
    body = json.load(open(os.path.join(a.record_dir, A.CLOSE_REPORT_FILE)))
    assert "written_after_deadline" in body
    cl.close()


# ===========================================================================
# A24 admission-collision arms (v6 [v6 Q3]; s349a P1), gate level, scripted clock
# ===========================================================================
def _gate1(tmp_path, clk, **kw):
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0"}], **kw)
    g = a.trial_gate("R1", 1, 180.0)
    clk.at(0.0)
    g.decide(0, False)
    return a, g


def test_a24_register_175_ack_181_admits(tmp_path):
    clk = FakeClock()
    a, g = _gate1(tmp_path, clk)
    try:
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(175.0)), True)
        clk.at(180.5)
        g.note_drain_pass("empty", None)
        assert g.decide(0, False).kind == "wait"        # not worker_admission_timeout
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(181.0))) == "accepted"
        assert g.decide(0, False).kind == "proceed"
    finally:
        a.close()


def test_a24_arrival_not_dequeue_decides_lateness(tmp_path):
    clk = FakeClock()
    a, g = _gate1(tmp_path, clk)
    try:
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(175.0)), True)
        ack = _ack(g, "h:gpu0", stamp=clk.at(189.0))          # arrived in time
        clk.at(195.0)                                           # dequeued late
        assert g.note_ack("c0", "h:gpu0", ack) == "accepted"
        a2, g2 = a, a.trial_gate("R2", 1, 180.0)
        clk.at(0.0)
        g2.decide(0, False)
        g2.note_boundary_sent("c1", _reg("h:gpu0", a, stamp=clk.at(175.0)), True)
        late = _ack(g2, "h:gpu0", stamp=clk.at(191.0))
        assert g2.note_ack("c1", "h:gpu0", late) == "late"
        d = g2.decide(0, False)
        assert d.terminal_class == A.TC_BOUNDARY_UNCONFIRMED and "after deadline" in d.reason
        unstamped = _ack(g, "h:gpu0", stamp=None)
        g3 = a.trial_gate("R3", 1, 180.0)
        clk.at(0.0)
        g3.decide(0, False)
        g3.note_boundary_sent("c2", _reg("h:gpu0", a, stamp=clk.at(1.0)), True)
        assert g3.note_ack("c2", "h:gpu0", unstamped) == "late"
    finally:
        a.close()


@pytest.mark.parametrize("field,value", [
    ("boundary_seq", 1), ("run_id", "other"), ("admitting_run_id", "R0"),
    ("outcome", "refused"), ("state", "mining"), ("kernel_action", "per_trial"),
    ("kernel_action_seq", 1), ("incarnation", 2), ("resets_for_seq", 1)])
def test_a24_wrong_ack_field_ends_boundary_unconfirmed(tmp_path, field, value):
    clk = FakeClock()
    a, g = _gate1(tmp_path, clk)
    try:
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(5.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(6.0),
                                               **{field: value})) == "refused"
        d = g.decide(0, False)
        assert d.kind == "fail" and d.terminal_class == A.TC_BOUNDARY_UNCONFIRMED
        assert field in d.reason and "h:gpu0" in d.reason
    finally:
        a.close()


def test_a24_ack_on_wrong_socket_or_blank_envelope_ignored(tmp_path):
    clk = FakeClock()
    a, g = _gate1(tmp_path, clk)
    try:
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(5.0)), True)
        assert g.note_ack("cX", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(6.0))) == "ignored"
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(6.0),
                                               worker_id="")) == "ignored"
        assert not g.is_confirmed("c0")
    finally:
        a.close()


def test_a24_reconnect_same_id_starts_unconfirmed_and_drop_rules(tmp_path):
    clk = FakeClock()
    a, g = _gate1(tmp_path, clk)
    try:
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(5.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(6.0))) == "accepted"
        g.note_drop("c0", "eof")                 # confirmed conn dropped: no event
        g.note_boundary_sent("c1", _reg("h:gpu0", a, stamp=clk.at(200.0)), True)
        assert not g.is_confirmed("c1") and not g.dispatch_allowed("c1")
        # dropped at 178 awaiting, before the cutoff: not terminal; no reconnect ->
        # worker_admission_timeout at the cutoff naming the drop
        g2 = a.trial_gate("R2", 1, 180.0)
        clk.at(0.0)
        g2.decide(0, False)
        g2.note_boundary_sent("d0", _reg("h:gpu0", a, stamp=clk.at(170.0)), True)
        clk.at(178.0)
        g2.note_drop("d0", "eof")
        assert g2.decide(0, False).kind == "wait"
        clk.at(180.5)
        d = g2.decide(0, False)
        assert d.terminal_class == A.TC_WORKER_ADMISSION_TIMEOUT
        assert "dropped awaiting boundary_ack" in d.reason
        # trial_boundary send fails: recorded, out of the counts
        g3 = a.trial_gate("R3", 1, 180.0)
        clk.at(0.0)
        g3.decide(0, False)
        g3.note_boundary_sent("e0", _reg("h:gpu0", a, stamp=clk.at(1.0)), False, "EPIPE")
        assert g3.m7[-1]["outcome"] == "send_failed" and not g3.qualified()
    finally:
        a.close()


# ===========================================================================
# s398a fix round 1 (attack s385a X1-X5): the lead's own tests, beside the
# attack's (tests/attack_s385a/).
# ===========================================================================
def test_s398a_x1_note_frame_keeps_latest_per_connection(tmp_path):
    """X1: the gate keeps the LATEST stamp per connection across passes; an older
    stamp dequeued later never lowers it; a frame of an unknown connection is
    ignored; a later frame of the awaiting connection then expires it even on a
    pass that ends `count_guard`."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu1"}])
    try:
        g = a.trial_gate("R1", 1, 180.0)
        clk.at(0.0)
        g.decide(0, False)
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.at(175.0)), True)
        g.note_frame("c1", 1000.0 + 191.0)
        g.note_frame("c1", 1000.0 + 176.0)
        g.note_frame("ghost", 1000.0 + 500.0)
        assert g.conns["c1"].last_frame_mono == 1000.0 + 191.0
        assert "ghost" not in g.conns
        clk.at(190.3)
        g.note_drain_pass("count_guard", {})
        d = g.decide(0, False)
        assert d.kind == "fail" and d.terminal_class == A.TC_BOUNDARY_UNCONFIRMED, d
    finally:
        a.close()


def test_s398a_x2_distinct_workers_proceed_and_reason(tmp_path):
    """X2: two distinct workers confirmed -> proceed; one worker on two
    connections past the cutoff -> admission timeout naming 1 worker."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0"}, {"worker_id": "h:gpu1"}])
    try:
        g = a.trial_gate("R1", 2, 180.0)
        clk.at(0.0)
        g.decide(0, False)
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0))) == "accepted"
        g.note_drop("c0", "eof")
        g.note_boundary_sent("c0b", _reg("h:gpu0", a, stamp=clk.at(30.0)), True)
        assert g.note_ack("c0b", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(31.0))) == "accepted"
        # [s403a F2] the dropped accepted connection no longer counts (was 2
        # connections in s398a); the worker counts once, through c0b.
        assert g.confirmed_workers() == {"h:gpu0"} and g.confirmed_conns() == ["c0b"]
        # [s403a] X2 kept: one worker on two LIVE accepted connections counts once.
        g3 = a.trial_gate("R3", 2, 180.0)
        g3.decide(0, False)
        for c, t in (("e0", 10.0), ("e0b", 12.0)):
            g3.note_boundary_sent(c, _reg("h:gpu0", a, stamp=clk.at(t)), True)
            assert g3.note_ack(c, "h:gpu0", _ack(g3, "h:gpu0", stamp=clk.at(t + 1))) == "accepted"
        assert g3.confirmed_workers() == {"h:gpu0"} and len(g3.confirmed_conns()) == 2
        assert g3.decide(0, False).kind == "wait"
        clk.at(180.5)
        d = g.decide(0, False)
        assert d.kind == "fail" and d.terminal_class == A.TC_WORKER_ADMISSION_TIMEOUT, d
        assert "expected 2 qualified worker(s), 1 by the cutoff" in d.reason, d.reason
        g2 = a.trial_gate("R2", 2, 180.0)
        clk.at(0.0)
        g2.decide(0, False)
        for c, w, t in (("d0", "h:gpu0", 10.0), ("d1", "h:gpu1", 12.0)):
            g2.note_boundary_sent(c, _reg(w, a, stamp=clk.at(t)), True)
            assert g2.note_ack(c, w, _ack(g2, w, stamp=clk.at(t + 1))) == "accepted"
        assert g2.decide(0, False).kind == "proceed"
    finally:
        a.close()


def test_s398a_x4_gate_names_kernel_action_failed(tmp_path):
    """X4: a worker's ack with outcome `kernel_action_failed` ends the trial
    `boundary_unconfirmed` with a reason that names the kernel action, not a
    generic field list."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0", "kernel_action": "per_trial"}])
    try:
        g = a.trial_gate("R1", 1, 180.0)
        clk.at(0.0)
        g.decide(0, False)
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        out = g.note_ack("c0", "h:gpu0", _ack(
            g, "h:gpu0", stamp=clk.at(11.0), outcome=A.ACK_OUTCOME_KERNEL_ACTION_FAILED,
            cache_dir="/no/such"))
        assert out == "refused"
        d = g.decide(0, False)
        assert d.terminal_class == A.TC_BOUNDARY_UNCONFIRMED, d
        assert "kernel_action_failed on worker h:gpu0" in d.reason, d.reason
    finally:
        a.close()


def test_s398a_x3_on_time_close_report_carries_deadline_and_completion(tmp_path):
    """X3: a close report that lands in time reads `landed_by_deadline` with its
    deadline and completion time (completion <= deadline) and no
    `written_after_deadline`; the reaper's sha256 is the file on disk."""
    a = _alloc(tmp_path, reaper_deadline_s=5.0)
    a.open(workers=[])
    a.begin_close(A.TC_CANCELLED)
    out = a.join_close(timeout=10.0)
    assert out["close_report"] == "written", out
    path = os.path.join(a.record_dir, A.CLOSE_REPORT_FILE)
    raw = open(path, "rb").read()
    body = json.loads(raw)
    try:
        assert "written_after_deadline" not in body, sorted(body)
        lb = body["landed_by_deadline"]
        assert lb["completed_mono"] <= lb["deadline_mono"], lb
        import hashlib
        assert hashlib.sha256(raw).hexdigest() == out["close_report_sha256"]
    finally:
        a.close()


def test_s398a_x5_allocation_readers(tmp_path, monkeypatch):
    """X5: the production readers. `staging` splits held reservations into this
    allocation's runs and the others, read from the ledger the allocation
    resolved; `census` counts the kept reader threads still alive. With no
    ledger they say NOT RECORDED and why."""
    r = A.AllocationReaders()
    assert str(r.census()).startswith(A.NOT_RECORDED)
    a = _alloc(tmp_path, staging_reader=r.staging, reader_census=r.census)
    r.alloc = a
    a.open(workers=[])
    try:
        assert str(r.staging(["R1"])).startswith(A.NOT_RECORDED)
        db = os.path.join(str(tmp_path), "miner_ledger.db")
        open(db, "wb").close()
        seen = []
        monkeypatch.setattr(A, "held_reservations_by_run",
                            lambda p: seen.append(p) or {"R1": 2, "OTHER": 3})
        a.ledger_db_path = db
        v = r.staging(["R1", "R2"])
        assert seen == [db]
        assert v["held_by_run"] == {"R1": 2, "R2": 0}
        assert v["held_total_this_allocation"] == 2
        assert v["held_other_runs"] == {"OTHER": 3}
        ev = threading.Event()
        th = threading.Thread(target=ev.wait, daemon=True)
        th.start()
        dead = threading.Thread(target=lambda: None)
        dead.start()
        dead.join()
        a.keep_readers("R1", [("cA", th), ("cB", dead)])
        c = r.census()
        assert c["kept_total"] == 2 and c["kept_alive"] == 1, c
        ev.set()
        th.join(2)
    finally:
        a.close()


# ===========================================================================
# s403a (fix round 2)
# ===========================================================================
def test_s403a_f2_accepted_drop_leaves_counts_until_next_accept(tmp_path):
    """F2: w0 accepted on c0, then c0 drops before the stage. w0 leaves
    confirmed_workers() and qualified_workers(); the drop is in M7 and
    lost_in_stage. w0 back on c0b and accepted there: counted again."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0"}, {"worker_id": "h:gpu1"}])
    try:
        g = a.trial_gate("R1", 2, 180.0)
        clk.at(0.0)
        assert g.decide(0, False).kind == "wait"
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0))) == "accepted"
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.at(12.0)), True)
        assert g.note_ack("c1", "h:gpu1", _ack(g, "h:gpu1", stamp=clk.at(13.0))) == "accepted"
        clk.at(20.0)
        g.note_drop("c0", "eof")
        assert g.conns["c0"].outcome == "dropped_after_accept"
        assert g.confirmed_workers() == {"h:gpu1"}
        assert g.qualified_workers() == {"h:gpu1"}
        assert not g.dispatch_allowed("c0")
        assert g.m7[-1]["outcome"] == "dropped_after_accept" and g.m7[-1]["worker_id"] == "h:gpu0"
        assert [l["worker_id"] for l in g.lost_in_stage] == ["h:gpu0"]
        assert "dropped after boundary_ack accepted (eof)" in g.lost_in_stage[0]["cause"]
        assert g.decide(0, False).kind == "wait"
        # w0 back on a new connection: qualifies at its register, confirmed at accept
        g.note_boundary_sent("c0b", _reg("h:gpu0", a, stamp=clk.at(30.0)), True)
        assert g.qualified_workers() == {"h:gpu0", "h:gpu1"}
        assert g.confirmed_workers() == {"h:gpu1"}
        assert g.note_ack("c0b", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(31.0))) == "accepted"
        assert g.confirmed_workers() == {"h:gpu0", "h:gpu1"}
        assert g.decide(0, False).kind == "proceed"
    finally:
        a.close()


def test_s403a_f2_cutoff_failure_names_the_accepted_drop(tmp_path):
    """F2: w0 accepted then dropped, never back; the gate fails the stage at the
    cutoff (admission timeout) and its reason names the drop, instead of
    proceeding and leaving it to the coordinator's 180 s block."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0"}, {"worker_id": "h:gpu1"}])
    try:
        g = a.trial_gate("R1", 2, 180.0)
        clk.at(0.0)
        g.decide(0, False)
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0)))
        clk.at(20.0)
        g.note_drop("c0", "eof")
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.at(30.0)), True)
        g.note_ack("c1", "h:gpu1", _ack(g, "h:gpu1", stamp=clk.at(31.0)))
        assert g.decide(0, False).kind == "wait"
        clk.at(180.5)
        d = g.decide(0, False)
        assert d.kind == "fail" and d.terminal_class == A.TC_WORKER_ADMISSION_TIMEOUT, d
        assert "h:gpu0 dropped after boundary_ack accepted (eof)" in d.reason, d.reason
    finally:
        a.close()


def _l3_prior():
    return {"frame": "trial_complete", "worker_id": "h:gpu0", "incarnation": 1,
            "boundary_seq": 1, "run_id": "R0",
            "why": "[Errno 20] per_trial cache folder not made under '/x': NotADirectoryError",
            "failed_wall": 1765000000.0}


def _l3_check(rec, retry_outcome):
    assert rec["worker_id"] == "h:gpu0" and rec["incarnation"] == 1, rec
    assert rec["frame"] == "trial_complete" and rec["failed_run_id"] == "R0", rec
    assert rec["failed_boundary_seq"] == 1 and rec["failed_incarnation"] == 1, rec
    assert "per_trial cache folder not made" in rec["why"], rec
    assert rec["retried_by_run_id"] == "R1" and rec["retry_ack_outcome"] == retry_outcome, rec


def test_s403a_l3_retried_failure_in_trial_record_when_retry_succeeds(tmp_path):
    """L3: an `applied`/`repeat` ack carrying the earlier trial_complete kernel
    failure is ACCEPTED, and the failure is in the gate's list, in that
    connection's M7 row (the coordinator copies M7 into the trial result,
    `allocation.m7`), and in the allocation record Step 1 writes from that
    result (`trial_result.kernel_action_failures`)."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0"}])
    try:
        g = a.trial_gate("R1", 1, 180.0)
        clk.at(0.0)
        g.decide(0, False)
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        out = g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0),
                                              prior_kernel_action_failure=_l3_prior()))
        assert out == "accepted"
        assert g.decide(0, False).kind == "proceed"
        assert len(g.kernel_action_failures) == 1
        _l3_check(g.kernel_action_failures[0], "repeat")
        _l3_check(g.m7[-1]["prior_kernel_action_failure"], "repeat")
        g.note_drop("c0", "eof")                                     # a later M7 row
        a.note_trial_result({"run_id": "R1", "state": "committed",
                             "allocation": {"m7": list(g.m7)}})
        job = a.record_versions[-1]["job"]
        assert job.done.wait(3) and job.ok, job.error
        snap = json.load(open(os.path.join(a.record_dir, A.RECORD_FILE)))
        kf = snap["trial_result"]["kernel_action_failures"]
        assert len(kf) == 1, kf                                      # repeated rows: one
        _l3_check(kf[0], "repeat")
    finally:
        a.close()


def test_s403a_l3_retried_failure_recorded_when_retry_fails(tmp_path):
    """L3: the retry's ack is itself `kernel_action_failed` (refused): the
    earlier trial_complete failure is still recorded, next to the gate's own
    boundary_unconfirmed cause."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0", "kernel_action": "per_trial"}])
    try:
        g = a.trial_gate("R1", 1, 180.0)
        clk.at(0.0)
        g.decide(0, False)
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        out = g.note_ack("c0", "h:gpu0", _ack(
            g, "h:gpu0", stamp=clk.at(11.0), outcome=A.ACK_OUTCOME_KERNEL_ACTION_FAILED,
            prior_kernel_action_failure=_l3_prior()))
        assert out == "refused"
        d = g.decide(0, False)
        assert d.terminal_class == A.TC_BOUNDARY_UNCONFIRMED, d
        _l3_check(g.kernel_action_failures[0], A.ACK_OUTCOME_KERNEL_ACTION_FAILED)
        _l3_check(g.m7[-1]["prior_kernel_action_failure"], A.ACK_OUTCOME_KERNEL_ACTION_FAILED)
    finally:
        a.close()


def test_s403a_l3_no_failure_no_entry(tmp_path):
    """L3 control: an ordinary ack adds nothing (empty dict in M7, empty list)."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0"}])
    try:
        g = a.trial_gate("R1", 1, 180.0)
        clk.at(0.0)
        g.decide(0, False)
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0))) == "accepted"
        assert g.kernel_action_failures == [] and g.m7[-1]["prior_kernel_action_failure"] == {}
    finally:
        a.close()
