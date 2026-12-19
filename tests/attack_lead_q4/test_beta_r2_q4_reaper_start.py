"""Beta X-U34B-CODE R2, Q4: the `alloc-reaper` thread cannot start (lead, 2026-12-18).

Reproduction for row B169 ("before U-34 is switched on"), owner 2026-12-18 10:28 PM.
Real listener (a bound, accepting TCP socket); only `threading.Thread.start` for the
thread named `alloc-reaper` is made to raise, as a process at its thread limit would.
Each test SHOWS wrong behaviour and is `xfail(strict=True)`; `--runxfail` shows the
assertion. Switch-on only: nothing here is reachable without an Allocation object.
"""
import os
import signal
import socket
import sys
import threading

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import miner.allocation as A  # noqa: E402
from test_u34b_allocation import _alloc  # noqa: E402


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
    def marker(signum, frame):  # noqa: ARG001
        pass
    prev = signal.signal(signal.SIGTERM, marker)
    return marker, prev


class _DenyReaperStart:
    """threading.Thread.start raises for the reaper only; every other thread starts."""

    def __enter__(self):
        self.real = threading.Thread.start
        self.denied = 0
        outer = self

        def start(thread, *a, **k):
            if thread.name == "alloc-reaper":
                outer.denied += 1
                raise RuntimeError("can't start new thread")
            return outer.real(thread, *a, **k)
        threading.Thread.start = start
        return self

    def __exit__(self, *exc):
        threading.Thread.start = self.real
        return False


def _cleanup(a, prev):
    """Leave nothing behind whatever the code under test did."""
    try:
        if a is not None:
            ls = getattr(a, "listener", None)
            if a.state != A.ALLOC_CLOSED:
                a._reaper_done.set()          # no reaper exists to set it
                try:
                    a.close("lead_q4_cleanup")
                except Exception:
                    pass
            if ls is not None:
                try:
                    ls.close()
                except OSError:
                    pass
    finally:
        signal.signal(signal.SIGTERM, prev)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "Beta R2 Q4: on the n_parallel refusal, close() -> begin_close() sets CLOSING and "
    "then Thread.start for the reaper raises; the RuntimeError replaces the refusal, "
    "the observer and writer stay alive and SIGTERM stays intercepted (row B169)"))
def test_q4_parallel_refusal_with_reaper_start_denied_unwinds(tmp_path):
    marker, prev = _marker_handler()
    a = None
    try:
        a = _alloc(tmp_path, install_sigterm=True, observer_period_s=0.05)
        raised = None
        with _DenyReaperStart() as deny:
            try:
                a.open(workers=[{"worker_id": "h:gpu0"}], n_parallel=2)
            except BaseException as e:  # noqa: BLE001
                raised = e
        assert deny.denied >= 1, "the reaper start was never attempted: test proves nothing"
        facts = {"raised": type(raised).__name__, "state": a.state,
                 "observer_alive": a._observer.is_alive(),
                 "writer_alive": a.writer.thread.is_alive(),
                 "handler_restored": signal.getsignal(signal.SIGTERM) == marker,
                 "has_outcome": a.close_outcome is not None}
        assert facts == {"raised": "AllocationError", "state": A.ALLOC_CLOSED,
                         "observer_alive": False, "writer_alive": False,
                         "handler_restored": True, "has_outcome": True}, facts
    finally:
        _cleanup(a, prev)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "Beta R2 Q4: an ordinary failure after the listener is published (EAGAIN) plus a "
    "reaper that cannot start leaves the real listener bound and accepting (row B169)"))
def test_q4_failure_after_publish_with_reaper_start_denied_closes_listener(tmp_path):
    marker, prev = _marker_handler()
    a = None
    try:
        a = _alloc(tmp_path, install_sigterm=True, observer_period_s=0.05)

        def add_worker(**kw):  # noqa: ARG001
            raise BlockingIOError(11, "Resource temporarily unavailable")
        a.add_worker = add_worker
        raised = None
        with _DenyReaperStart() as deny:
            try:
                a.open(workers=[{"worker_id": "h:gpu0"}])
            except BaseException as e:  # noqa: BLE001
                raised = e
        assert deny.denied >= 1, "the reaper start was never attempted: test proves nothing"
        port = a.listener.getsockname()[1] if a.listener is not None else None
        bound = port is not None and _listening(port)
        facts = {"raised": type(raised).__name__, "listener_accepting": bound,
                 "state": a.state}
        assert facts == {"raised": "BlockingIOError", "listener_accepting": False,
                         "state": A.ALLOC_CLOSED}, facts
    finally:
        _cleanup(a, prev)


def test_q4_control_same_failures_with_a_reaper_that_starts(tmp_path):
    """Control: without the denial both refusals unwind fully (so the reds above are
    the reaper start, not the fixtures)."""
    marker, prev = _marker_handler()
    a = b = None
    try:
        a = _alloc(tmp_path / "a", install_sigterm=True, observer_period_s=0.05)
        with pytest.raises(A.AllocationError):
            a.open(workers=[{"worker_id": "h:gpu0"}], n_parallel=2)
        assert (a.state, a._observer.is_alive(), a.writer.thread.is_alive(),
                signal.getsignal(signal.SIGTERM) == marker) == (A.ALLOC_CLOSED, False, False, True)
        b = _alloc(tmp_path / "b", install_sigterm=True, observer_period_s=0.05)

        def add_worker(**kw):  # noqa: ARG001
            raise BlockingIOError(11, "Resource temporarily unavailable")
        b.add_worker = add_worker
        seen = {}
        real_close = b.close

        def close(*x, **k):
            seen["port"] = b.listener.getsockname()[1]
            seen["accepting_before"] = _listening(seen["port"])
            return real_close(*x, **k)
        b.close = close
        with pytest.raises(BlockingIOError):
            b.open(workers=[{"worker_id": "h:gpu0"}])
        assert seen["accepting_before"] is True, "listener was not real/accepting"
        assert not _listening(seen["port"]) and b.state == A.ALLOC_CLOSED
    finally:
        _cleanup(a, prev)
        _cleanup(b, prev)
