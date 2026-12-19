"""s385a: attack tests on s365a's U-34 option (b) CPU build.

Each test names its finding (ATTACK_s385a.md). A test that FAILS on the s365a
package shows a BREAK or a GAP with a concrete triggering input; a test that
PASSES is a HELD probe kept as evidence.

CPU only. Run:
    CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider \
        tests/attack_s385a/test_attack_s385a.py --basetemp=<outside the tree>
"""
import json
import os
import sys
import threading
import time

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tests"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import miner.allocation as A                                    # noqa: E402
from test_u34b_allocation import FakeClock, _ack, _alloc, _open_with_clock, _reg  # noqa: E402
from test_u34b_worker import _fresh, env, tc                    # noqa: E402,F401


# ---------------------------------------------------------------------------
# X1 (G1) BREAK: expiry on ANY connection's later-stamped frame
# ---------------------------------------------------------------------------
def test_x1_g1_other_connections_frame_expires_in_flight_ack(tmp_path):
    """Two readers put into one `inbound`; put order across readers is not stamp
    order (each reader stamps at decode, then retries `inbound.put` in 0.25 s
    quanta while the queue is full: COORD:11377, 11553-11584). c1's ack is
    stamped at 189.9 (deadline 190.0) but its put lands after a frame of c0
    stamped 190.2. The pass that dequeues c0's frame ends on `count_guard`.
    s352a G1's fix reads "every earlier-stamped frame FROM THAT CONNECTION is
    already out"; the build uses the max stamp over ALL connections
    (COORD `_pass_max_arr`, allocation.py note_drain_pass), so c1's window is
    declared expired at once and its in-time ack, dequeued next pass, is
    ignored. Expected: the in-time ack is accepted (or at least not lost)."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0"}, {"worker_id": "h:gpu1"}])
    try:
        g = a.trial_gate("R1", 2, 180.0)
        clk.at(0.0)
        assert g.decide(0, False).kind == "wait"
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0))) == "accepted"
        clk.at(175.0)
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.t), True)   # deadline 190
        ack1 = _ack(g, "h:gpu1", stamp=1000.0 + 189.9)                       # in time
        # pass N: dequeues c0's result stamped 190.2; ends on count_guard; c1's ack
        # is still in its reader's put retry
        clk.at(190.3)
        g.note_drain_pass("count_guard", 1000.0 + 190.2)
        # pass N+1: c1's in-time ack is dequeued
        clk.at(190.5)
        out = g.note_ack("c1", "h:gpu1", ack1)
        d = g.decide(0, False)
        assert out == "accepted", (
            f"in-time ack (stamp 189.9 < deadline 190.0) was {out!r}; gate decision "
            f"{d.kind} {d.terminal_class}: {d.reason[:160]}")
    finally:
        a.close()


def test_x1b_g1_same_connection_rule_still_expires(tmp_path):
    """Control (HELD): a later-stamped frame FROM THE AWAITING CONNECTION itself
    does prove its ack is not in flight; expiry there is correct."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu1"}])
    try:
        g = a.trial_gate("R1", 1, 180.0)
        clk.at(0.0)
        g.decide(0, False)
        g.note_boundary_sent("c1", _reg("h:gpu1", a, stamp=clk.at(175.0)), True)
        clk.at(190.3)
        g.note_drain_pass("empty", None)
        d = g.decide(0, False)
        assert d.kind == "fail" and d.terminal_class == A.TC_BOUNDARY_UNCONFIRMED
    finally:
        a.close()


# ---------------------------------------------------------------------------
# X2 GAP: the gate counts CONNECTIONS, not workers
# ---------------------------------------------------------------------------
def test_x2_gate_proceeds_on_one_worker_confirmed_twice(tmp_path):
    """expected=2. w0 is accepted on c0, c0 drops (EOF): `note_drop` ignores it
    because its outcome is `accepted`, not `awaiting` (allocation.py note_drop).
    w0 reconnects on c0b and is accepted again. w1 never registers.
    `confirmed_conns()` and `qualified()` count c0 AND c0b, so `decide` returns
    "proceed" with ONE distinct worker; the coordinator's own block
    (COORD:10352-10389) then re-arms its window at that moment, so the trial
    ends `worker_admission_timeout` up to 180 s after the gate's cutoff instead of
    at it (v6 4.3 bound "cutoff + boundary_ack_timeout"). Expected: "wait" (and a
    fail at the cutoff)."""
    clk = FakeClock()
    a = _open_with_clock(tmp_path, clk, [{"worker_id": "h:gpu0"}, {"worker_id": "h:gpu1"}])
    try:
        g = a.trial_gate("R1", 2, 180.0)
        clk.at(0.0)
        g.decide(0, False)
        g.note_boundary_sent("c0", _reg("h:gpu0", a, stamp=clk.at(10.0)), True)
        assert g.note_ack("c0", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(11.0))) == "accepted"
        clk.at(20.0)
        g.note_drop("c0", "eof")
        g.note_boundary_sent("c0b", _reg("h:gpu0", a, stamp=clk.at(30.0)), True)
        assert g.note_ack("c0b", "h:gpu0", _ack(g, "h:gpu0", stamp=clk.at(31.0))) == "accepted"
        clk.at(32.0)
        d = g.decide(0, False)
        workers = {g.conns[c].worker_id for c in g.confirmed_conns()}
        assert d.kind == "wait", (
            f"decide={d.kind} with confirmed workers {sorted(workers)} "
            f"(connections {len(g.confirmed_conns())}) for expected 2")
    finally:
        a.close()


# ---------------------------------------------------------------------------
# X3 (G4) GAP: a stall in the rename (or read-back) lands a clean report
# ---------------------------------------------------------------------------
class _RenameBlockingStore(A.FileRecordStore):
    def __init__(self):
        self.gate = threading.Event()

    def commit(self, tmp, path):
        if path.endswith(A.CLOSE_REPORT_FILE):
            self.gate.wait(30.0)
        super().commit(tmp, path)


def test_x3_g4_rename_stall_close_report_reads_clean(tmp_path):
    """The writer checks the late flag BEFORE `commit` (allocation.py RecordWriter
    `_run`). If the stall is in the rename itself (slow metadata, NFS), the check
    has already passed: the reaper returns UNAVAILABLE in memory, and when the
    rename completes the report on disk has no `written_after_deadline`. G4's
    claim "never reads clean" fails on disk for this stall point."""
    store = _RenameBlockingStore()
    a = _alloc(tmp_path, reaper_deadline_s=1.0, record_store=store)
    a.open(workers=[])
    a.begin_close(A.TC_CANCELLED)
    out = a.join_close(timeout=5.0)
    assert out is not None and str(out["close_report"]).startswith("UNAVAILABLE"), out
    store.gate.set()
    path = os.path.join(a.record_dir, A.CLOSE_REPORT_FILE)
    t0 = time.time()
    while not os.path.exists(path) and time.time() - t0 < 5.0:
        time.sleep(0.02)
    assert os.path.exists(path)
    body = json.load(open(path))
    try:
        assert "written_after_deadline" in body, (
            "close report returned UNAVAILABLE in memory but reads clean on disk: "
            f"keys {sorted(body)}")
    finally:
        a.close()


# ---------------------------------------------------------------------------
# X4 BREAK (decision 1 / A23): budget reset on a FAILED apply, every attempt
# ---------------------------------------------------------------------------
def test_x4_failed_kernel_action_resets_budget_every_attempt(env):
    """`_apply_boundary` sets `_recovery_spent_s = 0.0` FIRST and only then runs
    `_kernel_action_run`, whose `os.makedirs` can raise (cache root not a folder,
    read-only, disk full). The OSError leaves `_dispatch`; `_run_session` catches
    it as SEND_TRANSPORT_EXCEPTIONS (OSError, worker :1789) and classifies a
    local disk error as a transport loss, so the worker recovers and is offered
    the same tuple again; `applied_tuple` never moved, so each attempt is row 4
    again and resets the budget again. Decision 1 is one restart per
    `boundary_seq` after a completed trial; here the recovery budget never
    binds. Expected: a failed apply leaves the budget as it was."""
    h, spool, root, fake = env
    w = _fresh(env)
    bad = os.path.join(root, "not_a_dir")
    open(bad, "w").close()
    w.kernel_cache_root = bad                       # makedirs under a FILE fails
    spent = []
    for attempt in range(3):
        w._recovery_spent_s = 50.0 + attempt
        with pytest.raises(OSError):
            w._on_boundary_frame(tc(1, "R1", "", 0))
        spent.append(w._recovery_spent_s)
    assert w.applied_tuple["boundary_seq"] == 0, "apply did not complete, as expected"
    assert spent == [50.0, 51.0, 52.0], (
        f"recovery budget after each FAILED apply at the same seq: {spent} "
        f"(reset to 0 on every attempt)")


# ---------------------------------------------------------------------------
# X5 (G6) GAP: the production route passes no staging reader / census
# ---------------------------------------------------------------------------
def test_x5_g6_step1_route_wires_staging_reader(tmp_path, monkeypatch):
    """G6 put step 5's ledger read on a helper, but only when `staging_reader` is
    given. Step 1's `_u34_open_allocation` constructs the Allocation without it
    (and without `reader_census`), so on the only production route the close
    report's `staging_release` is always NOT RECORDED: v6 step 5 ("held
    reservations by run id, read from the ledger") never happens."""
    import window_optimizer_integration_final as WOI
    seen = {}

    class _Stop(Exception):
        pass

    def fake_alloc(record_dir, **kw):
        seen.update(kw)
        raise _Stop()

    monkeypatch.setattr(A, "Allocation", fake_alloc)

    class C:
        u34_allocation = True
        use_range_miner = True
        u34_allocation_settings = {"record_root": str(tmp_path), "reaper_deadline_s": 5,
                                   "idle_limit_s": 60, "workers": [{"gpu_id": 0}]}
    with pytest.raises(_Stop):
        WOI._u34_open_allocation(C(), 1)
    assert seen.get("staging_reader") is not None, (
        f"Allocation built with {sorted(seen)}: no staging_reader, so the close "
        f"report's staging_release is always {A.NOT_RECORDED}")
