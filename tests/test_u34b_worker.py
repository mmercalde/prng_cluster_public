"""
tests/test_u34b_worker.py
=========================
U-34 option (b), the WORKER side (design note v6 sections 2.2, 3.1, 3.5, 6.1;
gates A6-TC1, A6-TC2, A6-TC3 worker arms, A9d worker arm, A11, A23 of v6 8.1).
Brief s365a. CPU only: a stub executor, loopback sockets and a scripted
coordinator that speaks the real framing (`MinerFramedSocket`). Each test is
named after its item and fails when only that item is reverted (revert evidence:
`READY_s365a.md`).

Run: CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_u34b_worker.py --basetemp=<outside the tree>
"""
import os
import queue
import socket
import sys
import threading
import time
import types

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import miner.range_miner_protocol as P                                  # noqa: E402
import miner.range_miner_worker as W                                    # noqa: E402
from miner.range_miner_worker import (                                  # noqa: E402
    GpuInfo, MinerFramedSocket, RangeMinerWorker, SubStripeOutcome, VramCaps)

DEADLINE = 20.0
CAPS = dict(amd=2_000_000, nvidia=5_000_000, amd_hybrid=1_000_000,
            nvidia_hybrid=2_500_000)
AID = "a" * 32
WID = "u34host:gpu0"


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------
class FakeCoord:
    """A scripted coordinator: accepts, and lets the test read and send frames."""

    def __init__(self):
        self.ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.ls.bind(("127.0.0.1", 0))
        self.ls.listen(8)
        self.port = self.ls.getsockname()[1]
        self.conns: "queue.Queue[MinerFramedSocket]" = queue.Queue()
        self.all = []
        self._stop = False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while not self._stop:
            try:
                s, _ = self.ls.accept()
            except OSError:
                return
            fs = MinerFramedSocket(s)
            self.all.append(fs)
            self.conns.put(fs)

    def next_conn(self, timeout=DEADLINE):
        return self.conns.get(timeout=timeout)

    def no_conn(self, wait):
        try:
            self.conns.get(timeout=wait)
            return False
        except queue.Empty:
            return True

    @staticmethod
    def recv(fs, mtype, timeout=DEADLINE):
        """Next frame of `mtype`, skipping heartbeats; raises on anything else."""
        fs.sock.settimeout(timeout)
        while True:
            m = fs.recv_msg()
            if m.message_type == "heartbeat":
                continue
            assert m.message_type == mtype, (m.message_type, mtype, m)
            return m

    def close(self):
        self._stop = True
        try:
            self.ls.close()
        except OSError:
            pass
        for fs in self.all:
            try:
                fs.close()
            except Exception:                                     # noqa: BLE001
                pass


class CountingExecutor:
    def __init__(self, block=None):
        self.calls = 0
        self.block = block
        self.entered = threading.Event()

    def __call__(self, assign, seed_start, seed_count):
        self.calls += 1
        self.entered.set()
        if self.block is not None:
            self.block.wait(DEADLINE)
        return SubStripeOutcome(survivors=[(seed_start, 0.9, None, [1])], count=1)


def mk(port, spool, *, token=True, ex=None, budget=30.0, idle=60.0, kernel="keep",
       cache_root=None, hb=999.0):
    kw = {}
    if token:
        kw = dict(allocation_id=AID, incarnation=1, kernel_action=kernel,
                  idle_limit_s=idle, kernel_cache_root=cache_root)
    w = RangeMinerWorker(
        host="127.0.0.1", port=port, gpu_id=0, caps=VramCaps(**CAPS),
        executor=ex or CountingExecutor(), gpu_info=GpuInfo("cuda", "stub", 12 * 1024 ** 3),
        hostname="u34host", heartbeat_interval=hb, miner_output_dir=spool,
        recovery_budget_s=budget, **kw)
    assert w.worker_id == WID
    return w


def spin(w):
    box = {}

    def _run():
        try:
            w.connect()
            w.register()
            w.serve_forever()
            box["returned"] = True
        except BaseException as exc:                              # noqa: BLE001
            box["err"] = repr(exc)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t, box


def tb(seq, run, prev, admitting, trial=0, aid=AID):
    return P.TrialBoundaryMessage(worker_id=WID, allocation_id=aid, boundary_seq=seq,
                                  run_id=run, trial_number=trial, prev_run_id=prev,
                                  admitting_run_id=admitting)


def tc(seq, run, prev, trial=0, aid=AID):
    return P.TrialCompleteMessage(worker_id=WID, allocation_id=aid, boundary_seq=seq,
                                  run_id=run, trial_number=trial, prev_run_id=prev)


SEQ0 = dict(seq=0, run="", prev="", trial=-1)


def assign(sid, seed_count=10):
    return P.StripeAssignMessage(
        worker_id=WID, stripe_id=sid, family_name="java_lcg", seed_start=0,
        seed_count=seed_count, phase=1,
        payload={"min_match_threshold": 0.4, "k": 3, "residues": [1, 2, 3],
                 "strategies": None})


def admit(h, fs, run):
    """REGISTER read, seq-0 trial_boundary sent, its ack returned."""
    reg = h.recv(fs, "register")
    fs.send_msg(tb(0, "", "", run, trial=-1))
    ack = h.recv(fs, "boundary_ack")
    return reg, ack


def events(w, kind):
    return [e for e in w.session_events if e["event"] == kind]


def wait_for(pred, timeout=DEADLINE):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def env(tmp_path, monkeypatch):
    spool = tmp_path / "spool"
    spool.mkdir()
    cache_root = tmp_path / "kcache"
    cache_root.mkdir()
    fake = types.ModuleType("sieve_gpu_worker")
    fake._kernel_cache = {"java_lcg": ("kernel", {})}
    monkeypatch.setitem(sys.modules, "sieve_gpu_worker", fake)
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cupy0"))
    h = FakeCoord()
    yield h, str(spool), str(cache_root), fake
    h.close()


# ---------------------------------------------------------------------------
# A6-TC1, A6-TC2
# ---------------------------------------------------------------------------
def test_a6_tc1_trial_complete_reregisters_without_recovery(env):
    """A6-TC1: `trial_complete` ends the session, not the daemon: no recovery
    attempt, no stop flag, the same identity registers again (heartbeat fast)."""
    h, spool, root, _ = env
    w = mk(h.port, spool, hb=0.05)
    t, box = spin(w)
    try:
        c1 = h.next_conn()
        reg1, ack = admit(h, c1, "R1")
        assert ack.outcome == "repeat"
        c1.send_msg(tc(1, "R1", "", 0))
        c2 = h.next_conn()
        reg2 = h.recv(c2, "register")
        assert not w._stop.is_set(), w._stop_cause
        assert w.reconnect_attempts_total == 0
        assert not events(w, "TRANSPORT_LOSS")
        assert W.identity_projection(reg2) == W.identity_projection(reg1)
        assert (reg2.allocation_id, reg2.incarnation) == (AID, 1)
        assert t.is_alive()
    finally:
        w.shutdown()
        t.join(5)


def test_a6_tc2_shutdown_after_trial_complete_exits_zero_reconnects(env):
    """A6-TC2: `shutdown` after a `trial_complete` still exits, zero reconnects.
    (Separate from A6's existing explicit-shutdown and signal arms.)"""
    h, spool, root, _ = env
    w = mk(h.port, spool)
    t, box = spin(w)
    try:
        c1 = h.next_conn()
        admit(h, c1, "R1")
        c1.send_msg(tc(1, "R1", "", 0))
        c2 = h.next_conn()
        h.recv(c2, "register")
        c2.send_msg(P.MinerShutdownMessage(worker_id=WID))
        t.join(10)
        assert not t.is_alive(), "worker did not exit on shutdown after trial_complete"
        assert box.get("returned") is True, box
        assert w._stop_cause == W.STOP_CAUSE_EXPLICIT_SHUTDOWN, w._stop_cause
        assert w.reconnect_attempts_total == 0
        assert h.no_conn(1.0), "the worker dialled again after shutdown"
    finally:
        w.shutdown()
        t.join(5)


# ---------------------------------------------------------------------------
# A6-TC3 worker arms (a), (b), (c), and (e)
# ---------------------------------------------------------------------------
def _trial2_checks(h, w, fs, ex, root, expect_outcome, calls_before):
    """Join trial 2: no stripe before the ack, the ack exactly as v6 3.5 pins it,
    idle, old accounting gone, reset exactly once, kernel action ran."""
    assert ex.calls == calls_before, "a stripe was computed before the boundary ack"
    fs.send_msg(tb(1, "R1", "", "R2"))
    ack = h.recv(fs, "boundary_ack")
    assert ack.outcome == expect_outcome, ack
    assert (ack.boundary_seq, ack.run_id, ack.admitting_run_id) == (1, "R1", "R2")
    assert ack.resets_for_seq == 1 and ack.kernel_action_seq == 1, ack
    assert ack.state == "idle" and ack.current_stripe_id == "", ack
    assert ack.worker_id == WID and ack.incarnation == 1
    assert w._last_stripe_acct is None, "old stripe accounting survived the boundary"
    applied = [b for b in w.boundary_log if b["outcome"] == "applied"]
    assert len(applied) == 1, w.boundary_log
    assert w.kernel_actions_run == 1, w.kernel_actions_run
    assert ack.cache_dir and ack.cache_dir.startswith(root) and os.path.isdir(ack.cache_dir)
    assert os.listdir(ack.cache_dir) == []
    assert sys.modules["sieve_gpu_worker"]._kernel_cache == {}
    fs.send_msg(assign("R2__st0_s0"))
    h.recv(fs, "sub_stripe_result")
    assert ex.calls == calls_before + 1


def _trial1(h, w, ex):
    c1 = h.next_conn()
    admit(h, c1, "R1")
    c1.send_msg(assign("R1__st0_s0"))
    h.recv(c1, "sub_stripe_result")
    h.recv(c1, "stripe_complete")
    assert wait_for(lambda: w._last_stripe_acct is not None)
    return c1


def test_a6_tc3_arm_a_trial_complete_readable(env):
    h, spool, root, fake = env
    ex = CountingExecutor()
    w = mk(h.port, spool, ex=ex, kernel="per_trial", cache_root=root)
    t, _ = spin(w)
    try:
        c1 = _trial1(h, w, ex)
        c1.send_msg(tc(1, "R1", "", 0))
        c2 = h.next_conn()
        h.recv(c2, "register")
        assert w.resets_for_seq == 1 and w.kernel_action_seq == 1
        _trial2_checks(h, w, c2, ex, root, "repeat", ex.calls)
    finally:
        w.shutdown()
        t.join(5)


def _busy_loss_arm(env, how):
    h, spool, root, fake = env
    block = threading.Event()
    ex = CountingExecutor()
    w = mk(h.port, spool, ex=ex, kernel="per_trial", cache_root=root, budget=30.0)
    t, _ = spin(w)
    try:
        c1 = _trial1(h, w, ex)
        ex.block, ex.entered = block, threading.Event()
        c1.send_msg(assign("R1__st1_s0"))
        assert ex.entered.wait(DEADLINE)
        if how == "send_error":                       # (b) send fails, nothing read
            c1.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                               b"\x01\x00\x00\x00\x00\x00\x00\x00")
            c1.sock.close()
        else:                                         # (c) send lands, then EOF
            c1.sock.shutdown(socket.SHUT_WR)
        block.set()
        c2 = h.next_conn()
        h.recv(c2, "register")
        assert events(w, "TRANSPORT_LOSS"), "the loss did not go through Defect A"
        assert wait_for(lambda: events(w, "RECONNECTED"))
        assert w.resets_for_seq == 0 and w.kernel_actions_run == 0
        assert w._recovery_spent_s > 0.0
        _trial2_checks(h, w, c2, ex, root, "applied", ex.calls)
        assert w._recovery_spent_s == 0.0
    finally:
        block.set()
        w.shutdown()
        t.join(5)


def test_a6_tc3_arm_b_send_error_before_read(env):
    _busy_loss_arm(env, "send_error")


def test_a6_tc3_arm_c_send_ok_then_eof(env):
    _busy_loss_arm(env, "eof")


def test_a6_tc3_arm_e_fast_path_then_repeat(env):
    """(e): the fast path applies the reserved tuple; at admission the worker
    answers `repeat` with `resets_for_seq` 1, and nothing runs twice."""
    h, spool, root, _ = env
    w = mk(h.port, spool, kernel="per_trial", cache_root=root)
    t, _ = spin(w)
    try:
        c1 = h.next_conn()
        admit(h, c1, "R1")
        c1.send_msg(tc(1, "R1", "", 0))
        c2 = h.next_conn()
        h.recv(c2, "register")
        folder = w.cache_dir
        c2.send_msg(tb(1, "R1", "", "R2"))
        ack = h.recv(c2, "boundary_ack")
        assert ack.outcome == "repeat" and ack.resets_for_seq == 1, ack
        assert ack.kernel_action_seq == 1 and ack.cache_dir == folder
        assert w.kernel_actions_run == 1 and w.applied_run_ids == ["R1"]
        assert w.admitted_run_id == "R2"
    finally:
        w.shutdown()
        t.join(5)


# ---------------------------------------------------------------------------
# A9d worker arm
# ---------------------------------------------------------------------------
def test_a9d_stripe_before_boundary_computes_nothing(env):
    """v6 3.1 [v5 N9]: `stripe_assign` before any `trial_boundary` (the old
    coordinator cell, or a coordinator without the send gate): nothing computed,
    exit `stripe_before_boundary`, zero reconnects. Also on a re-registered
    session that has not acked yet."""
    h, spool, root, _ = env
    ex = CountingExecutor()
    w = mk(h.port, spool, ex=ex)
    t, box = spin(w)
    try:
        c1 = h.next_conn()
        h.recv(c1, "register")
        c1.send_msg(assign("R1__st0_s0"))
        t.join(10)
        assert not t.is_alive()
        assert ex.calls == 0, "a stripe was computed before the boundary"
        assert w._stop_cause == W.STOP_CAUSE_STRIPE_BEFORE_BOUNDARY
        assert w.reconnect_attempts_total == 0 and h.no_conn(0.5)
    finally:
        w.shutdown()
        t.join(5)
    # second arm: acked in session 1, re-registered after trial_complete, then a
    # stripe arrives before the new session's ack.
    ex2 = CountingExecutor()
    w2 = mk(h.port, spool, ex=ex2)
    t2, _ = spin(w2)
    try:
        c1 = h.next_conn()
        admit(h, c1, "R1")
        c1.send_msg(tc(1, "R1", "", 0))
        c2 = h.next_conn()
        h.recv(c2, "register")
        c2.send_msg(assign("R2__st0_s0"))
        t2.join(10)
        assert not t2.is_alive() and ex2.calls == 0
        assert w2._stop_cause == W.STOP_CAUSE_STRIPE_BEFORE_BOUNDARY
    finally:
        w2.shutdown()
        t2.join(5)


def test_no_token_stripe_unchanged(env):
    """With no token the stripe branch is today's: computed with no boundary."""
    h, spool, root, _ = env
    ex = CountingExecutor()
    w = mk(h.port, spool, ex=ex, token=False)
    t, _ = spin(w)
    try:
        c1 = h.next_conn()
        reg = h.recv(c1, "register")
        assert "allocation_id" not in reg.to_dict() and "incarnation" not in reg.to_dict()
        c1.send_msg(assign("R1__st0_s0"))
        h.recv(c1, "sub_stripe_result")
        assert ex.calls == 1 and not w.idle_armed()
    finally:
        w.shutdown()
        t.join(5)


# ---------------------------------------------------------------------------
# A11 idle limit
# ---------------------------------------------------------------------------
def test_a11_idle_limit(env):
    """Entered after `trial_complete` and after a transport loss: the process
    exits `idle_limit` with no budget spent waiting; an acked worker with no
    stripe does not exit."""
    h, spool, root, _ = env
    idle = 0.8
    # (i) after trial_complete
    w = mk(h.port, spool, idle=idle)
    t, _ = spin(w)
    c1 = h.next_conn()
    admit(h, c1, "R1")
    # (iii) acked, no stripe: still alive after several idle limits
    time.sleep(idle * 3)
    assert t.is_alive() and not w._stop.is_set(), w._stop_cause
    c1.send_msg(tc(1, "R1", "", 0))
    c2 = h.next_conn()
    h.recv(c2, "register")
    assert wait_for(lambda: events(w, "POST_COMPLETION_REGISTERED"))
    spent = w._recovery_spent_s
    t.join(idle + 8)
    assert not t.is_alive(), "no exit on the idle limit after trial_complete"
    assert w._stop_cause == W.STOP_CAUSE_IDLE_LIMIT, w._stop_cause
    assert w._recovery_spent_s == spent, "the registered wait was charged"
    assert w.reconnect_attempts_total == 0
    # (ii) after a transport loss
    w2 = mk(h.port, spool, idle=idle, budget=30.0)
    t2, _ = spin(w2)
    try:
        d1 = h.next_conn()
        admit(h, d1, "R1")
        d1.sock.shutdown(socket.SHUT_RDWR)
        d1.sock.close()
        d2 = h.next_conn()
        h.recv(d2, "register")
        t2.join(idle + 8)
        assert not t2.is_alive(), "no exit on the idle limit after a transport loss"
        assert w2._stop_cause == W.STOP_CAUSE_IDLE_LIMIT, w2._stop_cause
    finally:
        w2.shutdown()
        t2.join(5)


# ---------------------------------------------------------------------------
# A23 the budget restart (worker rule, rows 1-5)
# ---------------------------------------------------------------------------
def _state(w):
    root_list = sorted(os.listdir(w.kernel_cache_root))
    return (w._recovery_spent_s, w._last_stripe_acct, dict(sys.modules["sieve_gpu_worker"]._kernel_cache),
            w.cache_dir, os.environ.get("CUPY_CACHE_DIR"), root_list, dict(w.applied_tuple),
            list(w.applied_run_ids), w.resets_for_seq, w.kernel_action_seq)


def _fresh(env, **kw):
    h, spool, root, fake = env
    fake._kernel_cache = {"java_lcg": ("kernel", {})}
    w = mk(h.port, spool, kernel="per_trial", cache_root=root, **kw)
    w.admitted_run_id = "R1"
    w._recovery_spent_s = 7.0
    w._last_stripe_acct = {"stripe_id": "R1__st0_s0"}
    return w


def test_a23_budget_restart_rule(env):
    h, spool, root, fake = env
    # valid reset, once
    w = _fresh(env)
    assert w._on_boundary_frame(tc(1, "R1", "", 0)) == "applied"
    assert w._recovery_spent_s == 0.0 and w.resets_for_seq == 1
    assert w._last_stripe_acct is None and fake._kernel_cache == {}
    # further losses accumulate until the next boundary; a repeat does not reset
    w._recovery_spent_s = 3.0
    assert w._on_boundary_frame(tb(1, "R1", "", "R2")) == "repeat"
    assert w._recovery_spent_s == 3.0 and w.kernel_actions_run == 1
    # the exact repeat on a fresh worker (seq-0)
    w0 = _fresh(env)
    before = _state(w0)
    assert w0._on_boundary_frame(tb(0, "", "", "R1", trial=-1)) == "repeat"
    assert _state(w0) == before
    # refused tuples change nothing at all
    cases = {
        "older run at applied+1": (lambda w: (w._on_boundary_frame(tc(1, "R1", "", 0)),
                                              setattr(w, "admitted_run_id", "R1")),
                                   tc(2, "R1", "R1", 1)),
        "unrelated run at applied+1": (None, tc(1, "RX", "", 0)),
        "broken prev_run_id": (None, tc(1, "R1", "RZ", 0)),
        "skipped seq": (None, tc(2, "R1", "", 0)),
        "lower seq": (lambda w: (w._on_boundary_frame(tc(1, "R1", "", 0)),
                                 setattr(w, "admitted_run_id", "R2")),
                      tc(0, "", "", -1)),
        "another allocation": (None, tc(1, "R1", "", 0, aid="b" * 32)),
        "malformed": (None, tc(1, "", "", 0)),
        "applied seq, other fields": (None, tc(0, "", "", 5)),
    }
    for name, (prep, frame) in cases.items():
        w = _fresh(env)
        if prep:
            prep(w)
            w._recovery_spent_s = 4.0
            w._last_stripe_acct = {"stripe_id": "x"}
            fake._kernel_cache["java_lcg"] = ("kernel", {})
        before = _state(w)
        assert w._on_boundary_frame(frame) == "refused", name
        assert _state(w) == before, f"{name}: a refused tuple changed state"
    # no reset on a plain REGISTER (no socket: the frame build and the rule only)
    w = _fresh(env)
    w._build_register_message()
    assert w._recovery_spent_s == 7.0


def test_a23_post_completion_dial_bounded(env, tmp_path):
    """The first post-completion dial to a black-holed route ends within the
    remaining allowance (then Defect A recovery finds the budget spent)."""
    h, spool, root, _ = env
    bh = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    bh.bind(("127.0.0.1", 0))
    bh.listen(0)
    port = bh.getsockname()[1]
    fillers = []
    for _ in range(4):                     # fill the accept queue; SYNs then drop
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setblocking(False)
        try:
            s.connect(("127.0.0.1", port))
        except (BlockingIOError, OSError):
            pass
        fillers.append(s)
    time.sleep(0.3)
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.settimeout(0.5)
    try:
        probe.connect(("127.0.0.1", port))
        pytest.skip("loopback route is not black-holed on this host")
    except (socket.timeout, OSError):
        pass
    finally:
        probe.close()
    budget = 1.5
    w = mk(port, spool, budget=budget)
    w.gpu_info = GpuInfo("cuda", "stub", 12 * 1024 ** 3)
    box = {}
    t0 = time.monotonic()
    th = threading.Thread(target=lambda: box.setdefault("r", w._post_completion_dial()),
                          daemon=True)
    th.start()
    th.join(budget + 4.0)
    took = time.monotonic() - t0
    try:
        assert not th.is_alive(), "the post-completion dial is unbounded"
        assert box["r"] is False and took < budget + 2.0, (box, took)
        assert events(w, "POST_COMPLETION_DIAL_FAILED")
    finally:
        w.shutdown()
        for s in fillers:
            s.close()
        bh.close()


def test_register_pair_only_with_token(env):
    """v6 2.2: the pair goes on REGISTER only with a token; no-token bytes are
    today's (fixed timestamp)."""
    h, spool, root, _ = env
    wt = mk(h.port, spool)
    wt.gpu_info = GpuInfo("cuda", "stub", 1)
    m = wt._build_register_message()
    assert (m.to_dict().get("allocation_id"), m.to_dict().get("incarnation")) == (AID, 1)
    wn = mk(h.port, spool, token=False)
    wn.gpu_info = GpuInfo("cuda", "stub", 1)
    n = wn._build_register_message()
    n.timestamp = 1.0
    ref = P.RegisterMessage(worker_id=n.worker_id, hostname=n.hostname, gpu_id=n.gpu_id,
                            gpu_name=n.gpu_name, backend=n.backend,
                            vram_bytes=n.vram_bytes, capabilities=n.capabilities)
    ref.timestamp = 1.0
    assert P.message_to_bytes(n) == P.message_to_bytes(ref)


def test_cli_token_pair_fails_closed():
    with pytest.raises(SystemExit):
        W.main(["--host", "127.0.0.1", "--gpu-id", "0", "--allocation-id", AID,
                "--idle-limit", "5"])                       # half a pair
    with pytest.raises(SystemExit):
        W.main(["--host", "127.0.0.1", "--gpu-id", "0", "--allocation-id", AID,
                "--incarnation", "1"])                      # no --idle-limit
    a = W._parse_args(["--host", "h", "--gpu-id", "0"])
    assert (a.allocation_id, a.incarnation, a.kernel_action, a.idle_limit) == \
        (None, None, "keep", None)


# ---------------------------------------------------------------------------
# s398a fix round 1, X4 (attack s385a): a failed kernel action is its own stop
# ---------------------------------------------------------------------------
def test_s398a_x4_failed_kernel_action_named_stop_end_to_end(env):
    """X4 over a real socket: admitted, then the per_trial cache root becomes a
    FILE. trial_complete: nothing applied, budget untouched, the session ends
    (no transport loss, no recovery, no stop). The next trial_boundary re-offers
    the same tuple; the action fails again; the worker answers with a
    boundary_ack whose outcome is `kernel_action_failed`, stops with that cause,
    and never dials again."""
    h, spool, root, fake = env
    w = mk(h.port, spool, kernel="per_trial", cache_root=root)
    t, box = spin(w)
    try:
        c1 = h.next_conn()
        admit(h, c1, "R1")
        bad = os.path.join(root, "not_a_dir")
        open(bad, "w").close()
        w.kernel_cache_root = bad
        before = dict(w.applied_tuple)
        c1.send_msg(tc(1, "R1", "", 0))
        c2 = h.next_conn()
        h.recv(c2, "register")
        assert not w._stop.is_set(), w._stop_cause
        assert w.applied_tuple == before and w.resets_for_seq == 0
        assert fake._kernel_cache, "in-memory kernel table cleared by a failed action"
        c2.send_msg(tb(1, "R1", "", "R2", trial=0))
        ack = h.recv(c2, "boundary_ack")
        assert ack.outcome == W.STOP_CAUSE_KERNEL_ACTION_FAILED, ack
        assert ack.boundary_seq == 0
        t.join(10)
        assert not t.is_alive() and box.get("returned") is True, box
        assert w._stop_cause == W.STOP_CAUSE_KERNEL_ACTION_FAILED, w._stop_cause
        assert w.reconnect_attempts_total == 0
        assert not events(w, "TRANSPORT_LOSS")
        assert len(events(w, "KERNEL_ACTION_FAILED")) == 2
        assert w.applied_tuple == before
        assert h.no_conn(1.0), "the worker dialled again after a kernel-action stop"
    finally:
        w.shutdown()
        t.join(5)


# ===========================================================================
# [s403a L3] a retried trial_complete kernel failure travels on the next ack
# ===========================================================================
def _l3_fail_trial_complete(h, w, root):
    c1 = h.next_conn()
    admit(h, c1, "R1")
    bad = os.path.join(root, "not_a_dir")
    open(bad, "w").close()
    w.kernel_cache_root = bad
    c1.send_msg(tc(1, "R1", "", 0))
    c2 = h.next_conn()
    h.recv(c2, "register")
    return c2


def _l3_assert_prior(ack, w):
    p = ack.prior_kernel_action_failure
    assert p, f"the next boundary_ack carries no prior failure: {ack}"
    assert p["frame"] == "trial_complete", p
    assert p["worker_id"] == w.worker_id and p["incarnation"] == w.incarnation, p
    assert (p["boundary_seq"], p["run_id"]) == (1, "R1"), p
    assert "per_trial cache folder not made" in p["why"], p
    assert isinstance(p["failed_wall"], float), p


def test_s403a_l3_prior_failure_on_ack_when_retry_succeeds(env):
    """L3: trial_complete's kernel action fails; storage comes back; the next
    trial_boundary retries and succeeds. The `applied` ack carries the earlier
    failure (frame, worker, incarnation, seq, run, the worker's reason), exactly
    once: a later ack (a repeat of the same tuple) carries none."""
    h, spool, root, fake = env
    w = mk(h.port, spool, kernel="per_trial", cache_root=root)
    t, box = spin(w)
    try:
        c2 = _l3_fail_trial_complete(h, w, root)
        w.kernel_cache_root = root                                    # storage back
        c2.send_msg(tb(1, "R1", "", "R2", trial=0))
        ack = h.recv(c2, "boundary_ack")
        assert ack.outcome == "applied", ack
        _l3_assert_prior(ack, w)
        c2.send_msg(tb(1, "R1", "", "R2", trial=0))                  # same tuple again
        ack2 = h.recv(c2, "boundary_ack")
        assert ack2.outcome == "repeat", ack2
        assert ack2.prior_kernel_action_failure == {}, ack2
    finally:
        w.shutdown()
        t.join(5)


def test_s403a_l3_prior_failure_on_ack_when_retry_fails(env):
    """L3: the retry fails too. The ack names the retry's own failure in its
    outcome AND carries the trial_complete failure."""
    h, spool, root, fake = env
    w = mk(h.port, spool, kernel="per_trial", cache_root=root)
    t, box = spin(w)
    try:
        c2 = _l3_fail_trial_complete(h, w, root)
        c2.send_msg(tb(1, "R1", "", "R2", trial=0))
        ack = h.recv(c2, "boundary_ack")
        assert ack.outcome == W.STOP_CAUSE_KERNEL_ACTION_FAILED, ack
        _l3_assert_prior(ack, w)
        t.join(10)
    finally:
        w.shutdown()
        t.join(5)
