#!/usr/bin/env python3
"""s553a: attack tests on fix round 2 (Gemini g912a) of utils/scraper_fetch_transport.py.

Standard library only. Runs as a script or under pytest. No network beyond 127.0.0.1:
every socket primitive is tripwired at import. The TLS tests start a server on
127.0.0.1 and let through only connections to that server for host alpha.example:443;
they are skipped when the `openssl` command is missing. Hosts end in .example or .invalid.

Open findings are strict expected failures (`unittest.expectedFailure`: an unexpected
success fails the run). Every other test pins behaviour that held in round 2.

Module path: env FT_TRANSPORT_PATH, else the first utils/scraper_fetch_transport.py
found walking up from this file.
"""
from __future__ import annotations

import _socket
from datetime import datetime, timedelta, timezone
import http.client
import importlib.util
import io
import os
from pathlib import Path
import random
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.robotparser
from unittest import mock


def _find_module() -> Path:
    env = os.environ.get("FT_TRANSPORT_PATH")
    if env:
        return Path(env)
    for parent in Path(__file__).resolve().parents:
        cand = parent / "utils" / "scraper_fetch_transport.py"
        if cand.is_file():
            return cand
    raise FileNotFoundError("utils/scraper_fetch_transport.py")


MODULE_PATH = _find_module()
_spec = importlib.util.spec_from_file_location("_ft_s553a_under_test", MODULE_PATH)
T = importlib.util.module_from_spec(_spec)
sys.modules["_ft_s553a_under_test"] = T
_spec.loader.exec_module(T)

MARK = b"ZZMARKZZ"

# --- tripwire -------------------------------------------------------------------------

_REAL_CONNECT = _socket.socket.connect
_REAL_CREATE_CONNECTION = socket.create_connection


class Tripped(BaseException):
    pass


def _trip(*_a, **_k):
    raise Tripped("network tripwire")


def install_tripwire() -> None:
    socket.socket.connect = _trip
    socket.socket.connect_ex = _trip
    socket.create_connection = _trip
    socket.getaddrinfo = _trip
    socket.gethostbyname = _trip


install_tripwire()


# --- FetchRun fakes -------------------------------------------------------------------

class Clock:
    def __init__(self) -> None:
        self.mono = 1000.0
        self.utc = datetime(2026, 12, 22, 18, 0, 0, tzinfo=timezone.utc)

    def monotonic(self) -> float:
        return self.mono

    def utc_now(self) -> datetime:
        return self.utc

    def advance(self, s: float) -> None:
        self.mono += s
        self.utc += timedelta(seconds=s)


A1 = ("alpha.example", "/draws?y=2026")
A2 = ("alpha.example", "/other")
B1 = ("beta.invalid", "/feed")


def P(t):
    return T.AllowedPage(*t)


def settings(**over):
    base = dict(
        user_agent="PlainFetcher/1.0", per_host_gap_seconds=5, run_request_cap=20,
        host_request_cap=10, timeout_seconds=10.0, max_retries=2,
        backoff_start_seconds=5.0, backoff_ceiling_seconds=60.0,
        retry_after_limit_seconds=120.0, allowed_pages=(P(A1), P(A2), P(B1)),
        max_body_bytes=1 << 20, request_deadline_seconds=30.0,
        crawl_delay_limit_seconds=60.0,
    )
    base.update(over)
    return T.FetchSettings(**base)


class R:
    def __init__(self, status=200, body=b"ok", headers=()):
        self.status, self.body, self.headers = status, body, tuple(headers)


ROBOTS_OK = R(200, b"User-agent: *\nAllow: /\n")


class Harness:
    """Scripted sender; `dur` is a number or a function (host, path) -> seconds."""

    def __init__(self, script, dur=1.0, **over) -> None:
        self.clock = Clock()
        self.script = list(script)
        self.dur = dur
        self.sent: list[tuple[str, str, float]] = []
        self.sleeps: list[float] = []
        self.records: list = []
        self.run = T.open_fetch_run(settings(**over), send=self.send, clock=self.clock,
                                    sleep=self.sleep, record=self.records.append)

    def send(self, host, path, ua, timeout, max_body_bytes, deadline):
        self.sent.append((host, path, self.clock.mono))
        item = self.script.pop(0)
        self.clock.advance(self.dur(host, path) if callable(self.dur) else self.dur)
        if isinstance(item, BaseException):
            raise item
        return T.SendResponse(status=item.status, headers=item.headers, body=item.body, reason="r")

    def sleep(self, s):
        self.sleeps.append(s)
        self.clock.advance(s)

    def paths(self):
        return [p for _, p, _ in self.sent]

    def start_gaps(self):
        """Seconds from one send's start to the next send's start."""
        s = self.sent
        return [round(s[i + 1][2] - s[i][2], 6) for i in range(len(s) - 1)]


def code_of(fn):
    try:
        fn()
    except T.FetchError as e:
        return e.code
    return "OK"


# --- HttpsSender over real http.client parsing, fake socket, fake time -----------------

class FakeTime:
    def __init__(self) -> None:
        self.t = 0.0

    def monotonic(self) -> float:
        return self.t


class Raw(io.RawIOBase):
    """Serves `data` in pieces of at most `step` bytes; each read advances fake time by
    `tick`. Counts reads made after `deadline`."""

    def __init__(self, data, ft, step=1 << 20, tick=0.0, deadline=1e9):
        self.data, self.ft, self.step, self.tick, self.deadline = data, ft, step, tick, deadline
        self.pos = 0
        self.reads_after_deadline = 0

    def readable(self):
        return True

    def readinto(self, b):
        self.ft.t += self.tick
        if self.ft.t > self.deadline:
            self.reads_after_deadline += 1
        n = min(len(b), self.step, len(self.data) - self.pos)
        b[:n] = self.data[self.pos:self.pos + n]
        self.pos += n
        return n


class _Sock:
    def __init__(self, raw):
        self.raw = raw

    def makefile(self, *_a, **_k):
        return io.BufferedReader(self.raw)

    def sendall(self, _d):
        pass

    def close(self):
        pass


def _conn_for(raw):
    class Conn(http.client.HTTPConnection):
        def __init__(self, host, port=None, timeout=None, context=None):
            super().__init__(host, port, timeout=timeout)

        def connect(self):
            self.sock = _Sock(raw)
    return Conn


def sender_call(raw, ft, max_body=100, deadline=30.0, timeout=1.0):
    ft.t = 0.0
    with mock.patch.object(http.client, "HTTPSConnection", _conn_for(raw)), \
         mock.patch.object(T, "time", types.SimpleNamespace(monotonic=ft.monotonic)):
        try:
            return T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", timeout, max_body, deadline)
        except T.SendError as e:
            return e


HEAD = b"HTTP/1.1 200 OK\r\n"


# --- local TLS on 127.0.0.1 -------------------------------------------------------------

HAVE_OPENSSL = shutil.which("openssl") is not None


class _WaitsAfterStop:
    """Notes every call that can wait, made by this thread under the transport's own code, in
    order. It reads no clock: a slow machine changes when the calls happen, not which are made.
    unplanned() judges the whole call and the lookup's thread, late() only what comes after the stop."""

    CLOCKS = ("monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns", "time", "time_ns")
    SPIN = 10_000  # clock reads in one call; the unchanged transport makes fewer than a hundred
    TLS = ("do_handshake", "read")  # the TLS object's own two calls; the stop comes out of one of them
    OTHER = ("sleep", "acquire", "select", "poll", "recv", "recv_into", "shutdown", "pause", "sigtimedwait", "waitpid")

    def __enter__(self):
        self.calls: list[tuple[str, bool]] = []  # (name, is one of TLS)
        self.first_raised = None  # index of the first TLS call that raised
        self.event_waits: list = []  # the timeout asked for by each wait on an event or condition
        self.direct: list[str] = []  # every other wait that is not a TLS call
        self.clock_reads = 0
        self._thread = threading.get_ident()
        threading.setprofile(self._note)  # the lookup's own thread, for unplanned() only
        self._old = sys.getprofile()
        sys.setprofile(self._note)
        return self

    def __exit__(self, *_exc):
        sys.setprofile(self._old)
        threading.setprofile(None)

    @staticmethod
    def _under_transport(frame) -> tuple[bool, bool]:
        """(called from the transport's code, inside threading's own start, set or condition wait). A call
        from a stub in this file is the test's, even when the transport called the stub."""
        own = (threading.Thread.start.__code__, threading.Event.set.__code__, threading.Condition.wait.__code__)
        inside = False
        while frame is not None and frame.f_globals is not vars(T):
            if frame.f_globals is globals():
                return False, inside
            inside = inside or frame.f_code in own
            frame = frame.f_back
        return frame is not None, inside

    def _note(self, frame, event, arg):
        if event == "call" and frame.f_code is threading.Condition.wait.__code__:
            if self._under_transport(frame.f_back) == (True, False):
                self.event_waits.append(frame.f_locals["timeout"])
            return
        if event not in ("c_call", "c_exception"):
            return
        name = arg.__name__
        if event == "c_call" and name in self.CLOCKS and arg.__module__ == "time":
            self.clock_reads += self._under_transport(frame)[0]
            return
        tls = name in self.TLS and type(getattr(arg, "__self__", None)).__name__ == "_SSLSocket"
        if not tls and name not in self.OTHER:
            return
        by_transport, inside = self._under_transport(frame)
        if not by_transport:
            return  # the test's own call, not the transport's
        if event == "c_call":
            if threading.get_ident() == self._thread:
                self.calls.append((name, tls))
            if not tls and not inside:
                self.direct.append(name)
        elif tls and self.first_raised is None:
            self.first_raised = len(self.calls) - 1

    def late(self) -> list[str]:
        """The waits after the stop: after the first TLS call that raised, else after the last one."""
        stop = self.first_raised
        if stop is None:
            stop = max((i for i, (_n, tls) in enumerate(self.calls) if tls), default=len(self.calls))
        return [n for n, _tls in self.calls[stop + 1:]]

    def unplanned(self, deadline: float) -> list[str]:
        """Every wait of the whole call but the two planned kinds: the TLS object's own calls, and one
        wait for the name lookup that asks for no more than the deadline."""
        found = list(self.direct)
        planned = self.event_waits[:1]
        if planned and (planned[0] is None or planned[0] > deadline):
            found.append(f"lookup wait of {planned[0]} s, deadline {deadline} s")
        found += [f"another event wait, {t} s" for t in self.event_waits[1:]]
        if self.clock_reads > self.SPIN:
            found.append("a loop that reads the clock")
        return found


class TlsBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="s553a_tls_")
        cls.key = os.path.join(cls.dir, "k.pem")
        cls.crt = os.path.join(cls.dir, "c.pem")
        try:
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", cls.key,
                            "-out", cls.crt, "-days", "1", "-subj", "/CN=alpha.example",
                            "-addext", "subjectAltName=DNS:alpha.example"], check=True, capture_output=True)
        except (OSError, subprocess.SubprocessError) as exc:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise unittest.SkipTest(f"openssl TLS setup unavailable: {exc}") from exc

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.dir, ignore_errors=True)

    def sctx(self):
        c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        c.load_cert_chain(self.crt, self.key)
        return c

    def serve(self, handlers):
        """One handler per accepted connection, in order. Returns the port."""
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        srv.settimeout(20)

        def run():
            try:
                for h in handlers:
                    c, _ = srv.accept()
                    try:
                        h(c)
                    except Exception:  # noqa: BLE001
                        pass
                    finally:
                        try:
                            c.close()
                        except OSError:
                            pass
            except OSError:
                pass
            finally:
                srv.close()
        t = threading.Thread(target=run, daemon=True)
        t.start()
        self.addCleanup(t.join, 10)
        return srv.getsockname()[1]

    def tls_reply(self, payload, clean_close=False):
        def h(c):
            s = self.sctx().wrap_socket(c, server_side=True)
            buf = b""
            while b"\r\n\r\n" not in buf:
                d = s.recv(4096)
                if not d:
                    return
                buf += d
            s.sendall(payload)
            if clean_close:
                s.unwrap().close()
            else:
                socket.socket(fileno=s.detach()).close()  # TCP close, no close_notify
        return h

    def call(self, port, timeout=5.0, max_body=1 << 20, deadline=30.0, connect_delay=0.0):
        crt = self.crt
        orig_ctx = ssl.create_default_context

        def getaddrinfo(host, port_arg, *a, **k):
            if (host, port_arg) != ("alpha.example", 443):
                raise Tripped("getaddrinfo " + repr((host, port_arg)))
            time.sleep(connect_delay)
            return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", port))]

        def connect(self_sock, addr):
            if not (isinstance(addr, tuple) and addr[:2] == ("127.0.0.1", port)):
                raise Tripped("connect " + repr(addr))
            return _REAL_CONNECT(self_sock, addr)

        def ctx():
            c = orig_ctx()
            c.load_verify_locations(crt)
            return c
        t0 = time.monotonic()
        try:
            with mock.patch.object(socket, "getaddrinfo", getaddrinfo), \
                 mock.patch.object(socket.socket, "connect", connect), \
                 mock.patch.object(ssl, "create_default_context", ctx):
                try:
                    r = T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", timeout, max_body, deadline)
                except T.SendError as e:
                    r = e
        finally:
            install_tripwire()
        return r, time.monotonic() - t0


# =======================================================================================
# The seven ruled points (12:55 PM block), by this attack's own tests
# =======================================================================================

class TestPoint1HardStop(unittest.TestCase):
    def test_slow_drip_body_under_per_read_timeout_stops_at_the_deadline(self):
        ft = FakeTime()
        data = HEAD + b"Content-Length: 100000\r\n\r\n" + b"x" * 100000
        raw = Raw(data, ft, step=1, tick=0.9, deadline=5.0)
        r = sender_call(raw, ft, max_body=1 << 20, deadline=5.0, timeout=1.0)
        self.assertIsInstance(r, T.SendDeadlineExceeded)
        self.assertLessEqual(raw.reads_after_deadline, 1)

    def test_never_ending_headers_stop_at_the_deadline(self):
        ft = FakeTime()
        data = HEAD + b"X: y\r\n" * 90
        raw = Raw(data, ft, step=3, tick=0.5, deadline=5.0)
        r = sender_call(raw, ft, deadline=5.0)
        self.assertIsInstance(r, T.SendDeadlineExceeded)
        self.assertLessEqual(raw.reads_after_deadline, 1)

    def test_chunked_trailers_are_timed_and_counted(self):
        ft = FakeTime()
        data = (HEAD + b"Transfer-Encoding: chunked\r\n\r\n1\r\na\r\n0\r\n"
                + (b"X-T: " + b"y" * 1000 + b"\r\n") * 50 + b"\r\n")
        raw = Raw(data, ft, step=512, tick=0.25, deadline=1.0)
        self.assertIsInstance(sender_call(raw, ft, max_body=10, deadline=1.0), T.SendDeadlineExceeded)
        self.assertLessEqual(raw.reads_after_deadline, 1)
        ft2 = FakeTime()
        flood = (HEAD + b"Transfer-Encoding: chunked\r\n\r\n1\r\na\r\n0\r\n"
                 + (b"X-T: " + b"y" * 60000 + b"\r\n") * 20 + b"\r\n")
        self.assertIsInstance(sender_call(Raw(flood, ft2, step=65536), ft2, max_body=10), T.SendBodyTooLarge)

    def test_100_continue_flood_and_chunk_size_lines_are_timed(self):
        ft = FakeTime()
        flood = b"HTTP/1.1 100 Continue\r\n\r\n" * 2000 + HEAD + b"Content-Length: 1\r\n\r\na"
        raw = Raw(flood, ft, step=32, tick=0.01, deadline=1.0)
        self.assertIsInstance(sender_call(raw, ft, deadline=1.0), T.SendDeadlineExceeded)
        self.assertLessEqual(raw.reads_after_deadline, 1)
        ft2 = FakeTime()
        chunks = HEAD + b"Transfer-Encoding: chunked\r\n\r\n" + b"0000000000000000000000000001\r\na\r\n" * 3000
        raw2 = Raw(chunks, ft2, step=16, tick=0.01, deadline=1.0)
        self.assertIsInstance(sender_call(raw2, ft2, max_body=1 << 20, deadline=1.0), T.SendDeadlineExceeded)
        self.assertLessEqual(raw2.reads_after_deadline, 1)

    def test_wire_bytes_over_the_allowance_fail_even_with_a_small_body(self):
        ft = FakeTime()
        headers = (b"X-H: " + b"h" * 60000 + b"\r\n") * 30  # about 1.8 MB of header lines
        r = sender_call(Raw(HEAD + headers + b"\r\n", ft, step=65536), ft, max_body=10)
        self.assertIsInstance(r, (T.SendBodyTooLarge, T.SendConnectionError))
        self.assertEqual(T.WIRE_OVERHEAD_ALLOWANCE_BYTES, 1_048_576)

    def test_fetchrun_checks_the_deadline_for_any_sender(self):
        def dur(host, path):
            return 1.0 if path == "/robots.txt" else 40.0
        h = Harness([ROBOTS_OK, R(200, b"page")], dur=dur)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.REQUEST_TOO_LONG)
        self.assertEqual(len(h.sent), 2)  # not retried
        self.assertEqual(h.records[-1].failure_code, T.REQUEST_TOO_LONG)
        self.assertEqual(h.records[-1].byte_count, 4)
        h2 = Harness([ROBOTS_OK, R(503)], dur=dur)
        self.assertEqual(code_of(lambda: h2.run.fetch(P(A1))), T.REQUEST_TOO_LONG)
        self.assertEqual(len(h2.sent), 2)
        h3 = Harness([ROBOTS_OK, T.SendTimeout()], dur=dur)
        self.assertEqual(code_of(lambda: h3.run.fetch(P(A1))), T.REQUEST_TOO_LONG)
        self.assertEqual(len(h3.sent), 2)

    def test_G4_42_pre_read_deadline_boundary_attempts_no_read(self):
        """G4 (#42/M01): at the exact deadline (time_left == 0.0), before_read stops before
        any socket read is attempted, with after_read still in place."""
        head_only = HEAD + b"Content-Length: 4\r\n\r\n"
        payload = head_only + b"abcd"

        class BoundaryRaw(io.RawIOBase):
            def __init__(self, data, ft, step, first_tick, later_tick):
                self.data = data
                self.ft = ft
                self.step = step
                self.first_tick = first_tick
                self.later_tick = later_tick
                self.pos = 0
                self.read_start_times = []

            def readable(self):
                return True

            def readinto(self, b):
                self.read_start_times.append(self.ft.t)
                self.ft.t += self.first_tick if self.pos == 0 else self.later_tick
                n = min(len(b), self.step, len(self.data) - self.pos)
                b[:n] = self.data[self.pos:self.pos + n]
                self.pos += n
                return n

        class BoundarySock:
            def __init__(self, raw):
                self.raw = raw
                self.timeouts = []

            def settimeout(self, val):
                self.timeouts.append(val)

            def makefile(self, *_a, **_k):
                return io.BufferedReader(self.raw)

            def sendall(self, _d):
                pass

            def close(self):
                pass

        for later_tick in (0.1, 0.0):
            with self.subTest(later_tick=later_tick):
                ft = FakeTime()
                raw = BoundaryRaw(payload, ft, step=len(head_only), first_tick=1.0, later_tick=later_tick)
                sock = BoundarySock(raw)

                class Conn(http.client.HTTPConnection):
                    def __init__(self, host, port=None, timeout=None, context=None):
                        super().__init__(host, port, timeout=timeout)

                    def connect(self):
                        self.sock = sock

                with mock.patch.object(http.client, "HTTPSConnection", Conn), \
                     mock.patch.object(T, "time", types.SimpleNamespace(monotonic=ft.monotonic)):
                    try:
                        r = T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 5.0, 100, 1.0)
                    except T.SendError as e:
                        r = e
                self.assertIsInstance(r, T.SendDeadlineExceeded)
                self.assertEqual(raw.read_start_times, [0.0])
                self.assertTrue(all(t > 0 for t in sock.timeouts))


class _MemRaw(io.RawIOBase):
    def __init__(self, data):
        self._data = data
        self._pos = 0

    def readable(self):
        return True

    def readinto(self, b):
        n = min(len(b), len(self._data) - self._pos)
        b[:n] = self._data[self._pos:self._pos + n]
        self._pos += n
        return n


class _MemSocket:
    def __init__(self, data, connect_log, timeout_log):
        self._data = data
        self._connect_log = connect_log
        self._timeout_log = timeout_log

    def settimeout(self, val):
        self._timeout_log.append(val)

    def setsockopt(self, *_a, **_k):
        return None

    def connect(self, addr):
        self._connect_log.append(addr)

    def makefile(self, *_a, **_k):
        return io.BufferedReader(_MemRaw(self._data))

    def sendall(self, _d):
        pass

    def close(self):
        pass


class TestPoint1LookupBound(unittest.TestCase):
    def test_GAP1_lookup_phase_is_bounded_by_the_deadline(self):
        """G1 (was TestPoint1TlsLocal.test_GAP1_connect_phase_is_not_bounded_by_the_deadline):
        a delaying local resolver stub stops by the remaining request_deadline_seconds with
        SendDeadlineExceeded and starts no connect, handshake, or read even after a late
        resolver returns; a timely stub result proceeds."""
        # 1) Expired lookup in HttpsSender: resolver held by the test vs 0.5 s deadline, 2.0 s timeout
        connect_calls = []
        handshake_calls = []
        create_conn_calls = []
        stub_finished = threading.Event()
        release_stub = threading.Event()
        self.addCleanup(release_stub.set)

        def slow_getaddrinfo(host, port, *a, **k):
            release_stub.wait(5.0)  # held until released; the 5 s only ends a sender with no bound
            stub_finished.set()
            return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", 443))]

        def stub_connect(sock_self, addr):
            connect_calls.append(addr)
            raise OSError("stub connect refused")

        def tracked_create_connection(address, timeout=None, source_address=None):
            create_conn_calls.append(address)
            return _REAL_CREATE_CONNECTION(address, timeout=timeout, source_address=source_address)

        orig_ctx = ssl.create_default_context

        def tracked_ctx():
            c = orig_ctx()
            orig_wrap = c.wrap_socket

            def wrap(*a, **k):
                handshake_calls.append(a)
                return orig_wrap(*a, **k)

            c.wrap_socket = wrap
            return c

        try:
            with mock.patch.object(socket, "getaddrinfo", slow_getaddrinfo), \
                 mock.patch.object(socket.socket, "connect", stub_connect), \
                 mock.patch.object(socket, "create_connection", tracked_create_connection), \
                 mock.patch.object(ssl, "create_default_context", tracked_ctx):
                try:
                    with _WaitsAfterStop() as waits:
                        r = T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 2.0, 1 << 20, 0.5)
                except T.SendError as e:
                    r = e
            # Order of events, not a clock: the sender gave up while the resolver was still held.
            self.assertFalse(stub_finished.is_set(), "the sender returned only after the resolver did")
            self.assertIsInstance(r, T.SendDeadlineExceeded)
            self.assertEqual(waits.unplanned(0.5), [], "the transport waited for more than the lookup")
            self.assertEqual(connect_calls, [])
            self.assertEqual(handshake_calls, [])
            self.assertEqual(create_conn_calls, [])
            release_stub.set()
            self.assertTrue(stub_finished.wait(2.0))
            time.sleep(0.05)
            self.assertEqual(connect_calls, [])
            self.assertEqual(handshake_calls, [])
        finally:
            install_tripwire()

        # 2) FetchRun turns expired lookup into REQUEST_TOO_LONG (no retry) or ROBOTS_UNREADABLE
        for robots_via_sender, want_code, want_rec_count in (
            (False, T.REQUEST_TOO_LONG, 2),
            (True, T.ROBOTS_UNREADABLE, 1),
        ):
            with self.subTest(robots_via_sender=robots_via_sender):
                lookup_calls = []
                lookup_noted = threading.Event()
                fr_connects = []
                fr_release = threading.Event()
                self.addCleanup(fr_release.set)

                def fr_slow_getaddrinfo(host, port, *a, **k):
                    lookup_calls.append((host, port))
                    lookup_noted.set()
                    fr_release.wait(1.0)
                    return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", 443))]

                def fr_stub_connect(sock_self, addr):
                    fr_connects.append(addr)
                    raise OSError("stub connect refused")

                real_sender = T.HttpsSender()
                records = []

                def send_dispatch(host, path, ua, timeout, max_body, deadline):
                    if not robots_via_sender and path == "/robots.txt":
                        return T.SendResponse(status=200, headers=(), body=b"User-agent: *\nAllow: /\n", reason="r")
                    return real_sender(host, path, ua, timeout, max_body, deadline)

                fr_clock = Clock()
                run = T.open_fetch_run(
                    settings(request_deadline_seconds=0.3, timeout_seconds=2.0, max_retries=2),
                    send=send_dispatch,
                    clock=fr_clock,
                    sleep=fr_clock.advance,
                    record=records.append,
                )
                try:
                    with mock.patch.object(socket, "getaddrinfo", fr_slow_getaddrinfo), \
                         mock.patch.object(socket.socket, "connect", fr_stub_connect), \
                         mock.patch.object(socket, "create_connection", _REAL_CREATE_CONNECTION):
                        self.assertEqual(code_of(lambda: run.fetch(P(A1))), want_code)
                    self.assertTrue(lookup_noted.wait(5.0), "the lookup was never called")
                    self.assertEqual(len(lookup_calls), 1)
                    self.assertEqual(fr_connects, [])
                    self.assertEqual(len(records), want_rec_count)
                    self.assertEqual(records[-1].failure_code, T.REQUEST_TOO_LONG)
                    self.assertIsNone(records[-1].status)
                    self.assertEqual(records[-1].byte_count, 0)
                finally:
                    fr_release.set()
                    install_tripwire()

        # 3) Timely stub result proceeds (with socket.create_connection still tripwired)
        timely_connects = []
        timely_timeouts = []

        def timely_getaddrinfo(host, port, *a, **k):
            time.sleep(0.05)
            return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", 443))]

        def fake_socket(*a, **k):
            return _MemSocket(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok", timely_connects, timely_timeouts)

        def fake_ctx():
            ctx = mock.MagicMock()
            ctx.wrap_socket.side_effect = lambda s, **_k: s
            return ctx

        try:
            with mock.patch.object(socket, "getaddrinfo", timely_getaddrinfo), \
                 mock.patch.object(socket, "socket", fake_socket), \
                 mock.patch.object(ssl, "create_default_context", fake_ctx):
                with _WaitsAfterStop() as waits:
                    res = T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 2.0, 1 << 20, 30.0)
            self.assertIsInstance(res, T.SendResponse)
            self.assertEqual(waits.unplanned(30.0), [], "the transport waited for more than the lookup")
            self.assertEqual(res.status, 200)
            self.assertEqual(res.body, b"ok")
            self.assertEqual(timely_connects, [("127.0.0.1", 443)])
        finally:
            install_tripwire()

        # 4) A failed lookup is handed over at once: no wait here or in the lookup's own thread
        def failing_getaddrinfo(*_a, **_k):
            raise socket.gaierror("no such name")

        try:
            with mock.patch.object(socket, "getaddrinfo", failing_getaddrinfo), _WaitsAfterStop() as waits:
                with self.assertRaises(T.SendConnectionError):
                    T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 2.0, 1 << 20, 30.0)
            self.assertEqual(waits.unplanned(30.0), [], "the transport waited for more than the lookup")
        finally:
            install_tripwire()


@unittest.skipUnless(HAVE_OPENSSL, "openssl command not found")
class TestPoint1TlsLocal(TlsBase):
    def test_slow_drip_body_over_tls_stops_at_the_deadline(self):
        sent_all = threading.Event()

        def h(c):
            s = self.sctx().wrap_socket(c, server_side=True)
            buf = b""
            while b"\r\n\r\n" not in buf:
                buf += s.recv(4096)
            s.sendall(HEAD + b"Content-Length: 1000\r\n\r\n")
            for _ in range(20):
                s.sendall(b"x")
                time.sleep(0.25)
            sent_all.set()
        port = self.serve([h])
        with _WaitsAfterStop() as waits:
            r, _ = self.call(port, timeout=10.0, deadline=1.5)
        # Order of events, not a clock: the call ended while the 5 s drip was still running.
        self.assertFalse(sent_all.is_set(), "the call returned only after the server had sent everything")
        self.assertIsInstance(r, T.SendDeadlineExceeded)
        self.assertEqual(waits.late(), [], "the transport waited again after the deadline stop")
        self.assertEqual(waits.unplanned(1.5), [], "the transport waited for more than the lookup and TLS")

    def test_GAP1_tls_handshake_is_not_bounded_by_the_deadline(self):
        """G1 stated limit: the server accepts TCP and never answers the TLS handshake. With
        timeout 2.0 s and deadline 0.5 s, TLS handshake keeps timeout_seconds and HttpsSender
        returns SendTimeout around timeout_seconds (~2.0 s), before the server lets go."""
        stop_srv = threading.Event()
        let_go = threading.Event()
        self.addCleanup(stop_srv.set)

        def hold(_c):
            stop_srv.wait(6)
            let_go.set()

        port = self.serve([hold])
        with _WaitsAfterStop() as waits:
            r, el = self.call(port, timeout=2.0, deadline=0.5)
        self.assertFalse(let_go.is_set(), "the call returned only after the server let go")
        stop_srv.set()
        self.assertIsInstance(r, T.SendTimeout)
        self.assertGreaterEqual(el, 1.8)  # a delay can only make this longer
        self.assertEqual(waits.late(), [], "the transport waited again after the handshake timed out")
        self.assertEqual(waits.unplanned(0.5), [], "the transport waited for more than the lookup and TLS")


def _robots(cd_lines: str) -> R:
    return R(200, cd_lines.encode())


class TestPoint2And3CrawlDelay(unittest.TestCase):
    def _gaps(self, body):
        h = Harness([R(200, body), R(200), R(200)])
        c1 = code_of(lambda: h.run.fetch(P(A1)))
        c2 = code_of(lambda: h.run.fetch(P(A2)))
        return c1, c2, [round(g - 1.0, 6) for g in h.start_gaps()], len(h.sent)

    def test_decimals_are_honoured(self):
        for val, gap in (("7.5", 7.5), ("59.999999", 59.999999), ("60", 60.0), ("60.000", 60.0),
                         ("0", 5.0), ("0.0", 5.0), ("0005.25", 5.25)):
            with self.subTest(val=val):
                c1, c2, gaps, _ = self._gaps(f"User-agent: *\nCrawl-delay: {val}\n".encode())
                self.assertEqual((c1, c2), ("OK", "OK"))
                self.assertEqual(gaps, [gap, gap])

    def test_over_sixty_closes_after_the_robots_read_only(self):
        for val in ("60.0000000000000000001", "61", "120.0", "1" + "0" * 5000):
            with self.subTest(val=val[:30]):
                c1, c2, _, n = self._gaps(f"User-agent: *\nCrawl-delay: {val}\n".encode())
                self.assertEqual((c1, c2, n), (T.CRAWL_DELAY_TOO_LONG, T.CRAWL_DELAY_TOO_LONG, 1))

    def test_hostile_forms_close_the_host(self):
        for val in ("NaN", "inf", "-1", "1e9", "0x10", "5,5", ".5", "5.", "+5", "５", "", "10 20", "%35"):
            with self.subTest(val=val):
                c1, c2, _, n = self._gaps(f"User-agent: *\nCrawl-delay: {val}\n".encode())
                self.assertEqual((c1, c2, n), (T.ROBOTS_UNREADABLE, T.ROBOTS_UNREADABLE, 1))

    def test_two_values_in_one_group_take_the_longer(self):
        for body in (b"User-agent: *\nCrawl-delay: 30\nCrawl-delay: 7.5\n",
                     b"User-agent: *\nCrawl-delay: 7.5\nCrawl-delay: 30\n",
                     b"User-agent: plainfetcher\nCrawl-delay: 7.5\nDisallow: /x\nCrawl-delay: 30.0\n"
                     b"\nUser-agent: *\nCrawl-delay: 6\n"):
            with self.subTest(body=body):
                self.assertEqual(self._gaps(body)[2], [30.0, 30.0])

    def test_only_the_chosen_group_counts(self):
        self.assertEqual(self._gaps(b"User-agent: other\nCrawl-delay: 90\n\nUser-agent: *\nCrawl-delay: 6.5\n")[2],
                         [6.5, 6.5])
        self.assertEqual(self._gaps(b"User-agent: plainfetcher\nCrawl-delay: 8.25\n\nUser-agent: *\nCrawl-delay: 30\n")[2],
                         [8.25, 8.25])
        self.assertEqual(self._gaps(b"Crawl-delay: 90\nUser-agent: *\nCrawl-delay: 6\n")[2], [6.0, 6.0])

    def test_group_choice_matches_pythons_reader_on_random_files(self):
        rng = random.Random(553)
        ua = "PlainFetcher/1.0"
        agents = ["*", "plainfetcher", "Plain", "other", "PlainFetcher/2", "fetch", "%2A", "* ", "plainfetcherX"]
        pool = ["Disallow: /x", "Allow: /", "Sitemap: https://a/s", "Request-rate: 1/5", "# c", "garbage",
                "Disallow:", "  ", "\t"]
        for _ in range(3000):
            lines = []
            for _g in range(rng.randint(0, 5)):
                for _a in range(rng.randint(0, 2)):
                    lines.append("User-agent: " + rng.choice(agents))
                used = False
                for _r in range(rng.randint(0, 4)):
                    if rng.random() < 0.3 and not used:
                        lines.append(f"Crawl-delay: {rng.randint(1, 99)}")
                        used = True
                    else:
                        lines.append(rng.choice(pool))
                if rng.random() < 0.6:
                    lines.append("")
            san, nd, fd = T._scan_robots_for_parser(lines)
            p = urllib.robotparser.RobotFileParser()
            p.parse(san)
            ours = T._chosen_group_crawl_delays(p, ua, nd, fd)
            ref = urllib.robotparser.RobotFileParser()
            ref.parse(lines)
            self.assertEqual(int(ours[-1]) if ours else None, ref.crawl_delay(ua), lines)

    def test_G4_M38_robots_group_boundary_uses_robotparser_chosen_delay(self):
        """G4 (M38): Allow, Disallow, or Request-rate ends a User-agent header block so the
        following User-agent starts a new group and Crawl-delay comes from robotparser's
        chosen group."""
        cases = (
            (b"User-agent: PlainFetcher\nDisallow: /nope\nUser-agent: other\nCrawl-delay: 15\n", 5.0),
            (b"User-agent: PlainFetcher\nAllow: /\nUser-agent: other\nCrawl-delay: 15\n", 5.0),
            (b"User-agent: PlainFetcher\nRequest-rate: 1/5\nUser-agent: other\nCrawl-delay: 15\n", 5.0),
            (b"User-agent: other\nDisallow: /nope\nUser-agent: PlainFetcher\nCrawl-delay: 15\n", 15.0),
            (b"User-agent: other\nAllow: /\nUser-agent: PlainFetcher\nCrawl-delay: 15\n", 15.0),
            (b"User-agent: other\nRequest-rate: 1/5\nUser-agent: PlainFetcher\nCrawl-delay: 15\n", 15.0),
            (b"User-agent: *\nDisallow: /nope\nUser-agent: other\nCrawl-delay: 15\n", 5.0),
            (b"User-agent: *\nAllow: /\nUser-agent: PlainFetcher\nCrawl-delay: 15\n", 15.0),
        )
        for body, want_gap in cases:
            with self.subTest(body=body):
                c1, c2, gaps, n = self._gaps(body)
                self.assertEqual((c1, c2, n), ("OK", "OK", 3))
                self.assertEqual(gaps, [want_gap, want_gap])


@unittest.skipUnless(HAVE_OPENSSL, "openssl command not found")
class TestPoint4And5TlsCut(TlsBase):
    def test_cut_on_lengthless_page_fails_and_keeps_only_the_count(self):
        port = self.serve([self.tls_reply(HEAD + b"Connection: close\r\n\r\n" + MARK * 4)])
        r, _ = self.call(port)
        self.assertIsInstance(r, T.SendConnectionError)
        self.assertEqual(r.bytes_received, len(MARK) * 4)
        self.assertNotIn(MARK.decode(), repr(vars(r)) + repr(r.args))

    def test_clean_tls_close_on_lengthless_page_is_a_page(self):
        port = self.serve([self.tls_reply(HEAD + b"Connection: close\r\n\r\nfull", clean_close=True)])
        r, _ = self.call(port)
        self.assertIsInstance(r, T.SendResponse)
        self.assertEqual((r.status, r.body), (200, b"full"))

    def test_cut_short_of_content_length_fails(self):
        port = self.serve([self.tls_reply(HEAD + b"Content-Length: 100\r\n\r\nabc")])
        r, _ = self.call(port)
        self.assertIsInstance(r, T.SendConnectionError)
        self.assertEqual(r.bytes_received, 3)

    def test_limit_is_stated_in_the_docstring(self):
        doc = T.__doc__
        self.assertIn("close_notify", doc)
        self.assertIn("unreadable", doc)
        self.assertIn("dry run", doc)


class TestPoint4And5InFetchRun(unittest.TestCase):
    def test_cut_is_retried_with_waits_and_each_count_is_recorded(self):
        h = Harness([ROBOTS_OK, T.SendConnectionError(bytes_received=123),
                     T.SendConnectionError(bytes_received=7), R(200, b"full")])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), "OK")
        page = [r for r in h.records if r.kind == T.KIND_PAGE]
        self.assertEqual([(r.failure_code, r.byte_count) for r in page],
                         [(T.CONNECTION_ERROR, 123), (T.CONNECTION_ERROR, 7), (None, 4)])
        self.assertEqual(h.sleeps[-2:], [5.0, 10.0])


class TestPoint6FailClosed(unittest.TestCase):
    def test_every_fault_position_breaks_the_run_with_one_fixed_code(self):
        for target in ("monotonic", "utc_now", "record", "sleep"):
            for n in range(1, 8):
                with self.subTest(target=target, n=n):
                    h = Harness([ROBOTS_OK, R(200), R(200), R(200), R(200)])
                    cnt = {"n": 0}

                    def wrap(orig):
                        def f(*a):
                            cnt["n"] += 1
                            if cnt["n"] == n:
                                raise RuntimeError("SECRET-TEXT")
                            return orig(*a)
                        return f
                    if target == "record":
                        h.run._record = wrap(h.records.append)
                    elif target == "sleep":
                        h.run._sleep = wrap(h.sleep)
                    else:
                        setattr(h.clock, target, wrap(getattr(h.clock, target)))
                    broke_at = None
                    for i, pg in enumerate((A1, A2, A1, A2)):
                        sent_before = len(h.sent)
                        try:
                            h.run.fetch(P(pg))
                            self.assertIsNone(broke_at, "a fetch succeeded after the run broke")
                        except T.FetchError as e:
                            if broke_at is None:
                                if e.code != T.RUN_BROKEN:
                                    continue
                                broke_at = i
                            self.assertEqual(e.args, (T.RUN_BROKEN,))
                            self.assertIsNone(e.__cause__)
                            self.assertIsNone(e.__context__)
                            if i > broke_at:
                                self.assertEqual(len(h.sent), sent_before)
                    if cnt["n"] >= n:
                        self.assertIsNotNone(broke_at)


class TestPoint7OwnersYesNoSwitch(unittest.TestCase):
    def test_docstring_states_the_owners_yes_and_the_dry_run(self):
        doc = T.__doc__
        self.assertRegex(doc, r"robots file is a real fetch, so it needs the\s+owner's yes")
        self.assertRegex(doc, r"dry\s+run is where it is asked")
        self.assertRegex(doc, r"no\s+switch")

    def test_there_is_no_switch_in_the_code(self):
        src = MODULE_PATH.read_text(encoding="utf-8")
        code_only = src.split('"""', 2)[2]
        self.assertNotRegex(code_only, r"\bos\.environ|\bgetenv\b|import os\b")
        self.assertEqual(sorted(T.FetchSettings.__dataclass_fields__),
                         sorted(["user_agent", "per_host_gap_seconds", "run_request_cap", "host_request_cap",
                                 "timeout_seconds", "max_retries", "backoff_start_seconds",
                                 "backoff_ceiling_seconds", "retry_after_limit_seconds", "allowed_pages",
                                 "max_body_bytes", "request_deadline_seconds", "crawl_delay_limit_seconds"]))
        hits = re.findall(r"\b(?:skip_robots|robots_enabled|allow_robots|robots_switch|no_robots)\b", code_only.lower())
        self.assertEqual(hits, [])
        h = Harness([ROBOTS_OK, R(200)])
        h.run.fetch(P(A1))
        self.assertEqual(h.paths(), ["/robots.txt", "/draws?y=2026"])


# =======================================================================================
# New surface of round 2: pinned behaviour that held
# =======================================================================================

class TestNewSurfaceFraming(unittest.TestCase):
    def call(self, data, max_body=100):
        ft = FakeTime()
        return sender_call(Raw(data, ft), ft, max_body=max_body)

    def test_hostile_chunk_sizes(self):
        self.assertIsInstance(self.call(HEAD + b"Transfer-Encoding: chunked\r\n\r\n7fffffff\r\n" + b"a" * 50, 10),
                              T.SendBodyTooLarge)
        self.assertIsInstance(self.call(HEAD + b"Transfer-Encoding: chunked\r\n\r\n7fffffff\r\n" + b"a" * 50),
                              T.SendConnectionError)
        self.assertIsInstance(self.call(HEAD + b"Transfer-Encoding: chunked\r\n\r\n-1\r\nabcdefgh\r\n0\r\n\r\n"),
                              T.SendConnectionError)
        self.assertIsInstance(self.call(HEAD + b"Transfer-Encoding: chunked\r\n\r\n-1\r\n" + b"a" * 500, 10),
                              T.SendBodyTooLarge)
        self.assertIsInstance(self.call(HEAD + b"Transfer-Encoding: chunked\r\n\r\nzz\r\nabc\r\n0\r\n\r\n"),
                              T.SendConnectionError)
        self.assertIsInstance(self.call(HEAD + b"Transfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n"),
                              T.SendConnectionError)

    def test_content_length_cases(self):
        r = self.call(HEAD + b"Content-Length: 10\r\n\r\nabc")
        self.assertIsInstance(r, T.SendConnectionError)
        self.assertEqual(r.bytes_received, 3)
        self.assertEqual(self.call(HEAD + b"Content-Length: 2\r\n\r\nabcdef").body, b"ab")
        self.assertEqual(self.call(HEAD + b"Content-Length: 100\r\nTransfer-Encoding: chunked\r\n\r\n"
                                   b"3\r\nabc\r\n0\r\n\r\n").body, b"abc")

    def test_header_floods(self):
        self.assertIsInstance(self.call(HEAD + b"X: " + b"a" * 70000 + b"\r\n\r\n"), T.SendConnectionError)
        self.assertIsInstance(self.call(HEAD + b"X: a\r\n" * 101 + b"\r\n"), T.SendConnectionError)
        self.assertIsInstance(self.call(b"HTTP/1.1 099 X\r\n\r\n"), T.SendConnectionError)
        self.assertIsInstance(self.call(b"hello world"), T.SendConnectionError)

    def test_compressed_bodies_are_never_inflated(self):
        bomb_head = b"\x1f\x8b\x08\x00" + b"\x00" * 60
        r = self.call(HEAD + b"Content-Encoding: gzip\r\nContent-Length: 64\r\n\r\n" + bomb_head, 64)
        self.assertEqual(r.body, bomb_head)  # raw bytes, never decompressed; counted as sent
        src = MODULE_PATH.read_text(encoding="utf-8")
        self.assertIn('"Accept-Encoding": "identity"', src)
        self.assertNotRegex(src, r"\bimport (gzip|zlib|brotli)")


class TestNewSurfaceRedirects(unittest.TestCase):
    def run_loc(self, loc):
        h = Harness([ROBOTS_OK, R(301, b"", [("Location", loc)]), ROBOTS_OK, R(200, b"page")])
        return code_of(lambda: h.run.fetch(P(A1))), h.paths()

    def test_refused(self):
        for loc in ("https://ALPHA.example/other", "https://alpha.example./other", "https://127.0.0.1/other",
                    "http://alpha.example/other", "//beta.invalid/feed", "/other#x", "https://alpha.example:443:443/other",
                    "https://alpha.example:/other", "https://alpha.example:8443/other", "https://[::1]/other",
                    "https:/other", "https://alpha.example/other?", "/OTHER", "https://u@alpha.example/other",
                    "https://2130706433/other", "https://0x7f.1/other"):
            with self.subTest(loc=loc):
                code, paths = self.run_loc(loc)
                self.assertEqual(code, T.REDIRECT_NOT_LISTED)
                self.assertEqual(paths, ["/robots.txt", "/draws?y=2026"])
        self.assertEqual(self.run_loc("https://alpha.example\t/other")[0], T.BAD_REDIRECT)

    def test_followed(self):
        for loc in ("/other", "https://alpha.example/other", "HTTPS://alpha.example:443/other"):
            with self.subTest(loc=loc):
                self.assertEqual(self.run_loc(loc), ("OK", ["/robots.txt", "/draws?y=2026", "/other"]))
        self.assertEqual(self.run_loc("https://beta.invalid/feed"),
                         ("OK", ["/robots.txt", "/draws?y=2026", "/robots.txt", "/feed"]))

    def test_chain_back_to_the_start_is_a_loop(self):
        h = Harness([ROBOTS_OK, R(302, b"", [("Location", "/other")]),
                     R(302, b"", [("Location", "https://beta.invalid/feed")]), ROBOTS_OK,
                     R(302, b"", [("Location", "https://alpha.example/draws?y=2026")])])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.REDIRECT_LOOP)
        self.assertEqual(len(h.sent), 5)


class TestNewSurfaceRobots(unittest.TestCase):
    def test_cases(self):
        cases = {
            "empty": ([R(200, b""), R(200)], "OK"),
            "404": ([R(404), R(200)], "OK"),
            "403": ([R(403)], T.ROBOTS_UNREADABLE),
            "5xx x3": ([R(500), R(502), R(503)], T.ROBOTS_UNREADABLE),
            "not utf-8": ([R(200, b"\x1f\x8b\x08\x00\xff\xfe")], T.ROBOTS_UNREADABLE),
            "utf-16": ([R(200, "User-agent: *\nDisallow: /\n".encode("utf-16"))], T.ROBOTS_UNREADABLE),
            "over size": ([R(200, b"x" * 2000)], T.ROBOTS_UNREADABLE),
            "redirect to a page": ([R(301, b"", [("Location", "/other")])], T.ROBOTS_UNREADABLE),
            "redirected disallow": ([R(301, b"", [("Location", "https://beta.invalid/robots.txt")]),
                                     R(200, b"User-agent: *\nDisallow: /\n")], T.ROBOTS_DISALLOWED),
            "huge request-rate": ([R(200, ("User-agent: *\nRequest-rate: " + "9" * 5000 + "/1\n").encode())],
                                  T.ROBOTS_UNREADABLE),
            "huge crawl-delay in another group": (
                [R(200, ("User-agent: other\nCrawl-delay: " + "9" * 5000 + "\n\nUser-agent: *\nAllow: /\n").encode()),
                 R(200)], "OK"),
        }
        for name, (script, want) in cases.items():
            with self.subTest(name=name):
                h = Harness(script, max_body_bytes=1000 if name == "over size" else 20000)
                self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), want)


class TestNewSurfaceClockBackwards(unittest.TestCase):
    def test_gap_holds_when_the_clock_goes_back_between_fetches(self):
        h = Harness([ROBOTS_OK, R(200), R(200)])
        h.run.fetch(P(A1))
        end = h.clock.mono
        h.clock.mono -= 500
        self.assertEqual(code_of(lambda: h.run.fetch(P(A2))), "OK")
        self.assertGreaterEqual(h.sent[-1][2] - end, 5.0)

    def test_clock_that_stops_during_a_wait_sends_nothing(self):
        h = Harness([ROBOTS_OK, R(200), R(200)])
        h.run.fetch(P(A1))
        h.run._sleep = lambda s: None
        n = len(h.sent)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A2))), T.CLOCK_STUCK)
        self.assertEqual(len(h.sent), n)


# =======================================================================================
# Findings (strict expected failures)
# =======================================================================================

class TestFindings(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        name = self._testMethodName
        if name == "test_NIT1_transfer_encoding_other_than_bare_chunked_returns_the_framing_as_the_page":
            ft = FakeTime()
            self._n1_result = sender_call(
                Raw(HEAD + b"Transfer-Encoding: gzip, chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n", ft),
                ft,
            )
        elif name == "test_NIT2_two_different_content_lengths_return_a_page":
            ft = FakeTime()
            self._n2_result = sender_call(
                Raw(HEAD + b"Content-Length: 3\r\nContent-Length: 10\r\n\r\nabcdefghij", ft),
                ft,
            )
        elif name == "test_NIT3_content_encoding_is_not_checked":
            ft = FakeTime()
            self._n3_result = sender_call(
                Raw(HEAD + b"Content-Encoding: gzip\r\nContent-Length: 4\r\n\r\n\x1f\x8b\x08\x00", ft),
                ft,
            )
        elif name == "test_NIT4_other_base_exception_from_send_escapes_uncoded":
            class Odd(BaseException):
                pass
            h = Harness([ROBOTS_OK, Odd()])
            self._n4_raised: BaseException | None = None
            try:
                h.run.fetch(P(A1))
            except BaseException as exc:  # noqa: BLE001
                self._n4_raised = exc

    def test_GAP2_listed_path_with_bracket_authority_refused_invalid_path(self):
        """G2 (was test_GAP2_listed_path_with_bracket_authority_escapes_uncoded): a listed
        path '//[x/' is refused during settings validation with FetchConfigError(INVALID_PATH),
        no cause or context, and no sends or records."""
        page = ("alpha.example", "//[x/")
        sent = []
        sleeps = []
        records = []
        with self.assertRaises(T.FetchConfigError) as ctx:
            T.open_fetch_run(
                settings(allowed_pages=(P(page),)),
                send=lambda *a: sent.append(a),
                clock=Clock(),
                sleep=sleeps.append,
                record=records.append,
            )
        self.assertEqual(ctx.exception.args, (T.INVALID_PATH,))
        self.assertIsNone(ctx.exception.__cause__)
        self.assertIsNone(ctx.exception.__context__)
        self.assertEqual(sent, [])
        self.assertEqual(sleeps, [])
        self.assertEqual(records, [])

    def test_GAP3_shipped_mutant_runner_passes_clean_control(self):
        """G3 (was test_GAP3_shipped_mutant_runner_fails_its_own_clean_control): the
        shipped mutant runner's --clean-only mode completes with rc 0 and reports green
        for each applicable suite."""
        runner = MODULE_PATH.parents[1] / "tests" / "test_scraper_fetch_transport_mutants.py"
        if not runner.is_file():
            self.skipTest("mutant runner not present")
        p = subprocess.run(
            [sys.executable, str(runner), "--clean-only"],
            capture_output=True,
            text=True,
            timeout=80,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("clean control: GREEN", p.stdout)
        # s570a (owner 2026-12-22 5:21 PM, F7): pin the four counts, not only the labels,
        # so a suite that collects 0 tests cannot leave the control green.
        self.assertIn("clean control: GREEN (main=65, s536a=26, s545a=41, s553a=46)", p.stdout)

    @unittest.expectedFailure
    def test_NIT1_transfer_encoding_other_than_bare_chunked_returns_the_framing_as_the_page(self):
        """NIT: 'Transfer-Encoding: gzip, chunked' is not 'chunked' to http.client; the body is
        read to the close and the chunk framing comes back as a 200 page."""
        self.assertIsInstance(self._n1_result, T.SendError)

    def test_NIT1_pin_returns_200_with_chunk_framing_in_page(self):
        """Pin N1's exact current behavior: returns status 200 with raw chunk framing in body."""
        ft = FakeTime()
        r = sender_call(Raw(HEAD + b"Transfer-Encoding: gzip, chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n", ft), ft)
        self.assertIsInstance(r, T.SendResponse)
        self.assertEqual(r.status, 200)
        self.assertEqual(r.body, b"3\r\nabc\r\n0\r\n\r\n")

    @unittest.expectedFailure
    def test_NIT2_two_different_content_lengths_return_a_page(self):
        """NIT: two Content-Length headers (3 and 10) are not refused; http.client takes the
        first and returns 3 bytes as a complete 200 page."""
        self.assertIsInstance(self._n2_result, T.SendError)

    def test_NIT2_pin_returns_first_content_length_bytes(self):
        """Pin N2's exact current behavior: takes the first Content-Length and returns b'abc'."""
        ft = FakeTime()
        r = sender_call(Raw(HEAD + b"Content-Length: 3\r\nContent-Length: 10\r\n\r\nabcdefghij", ft), ft)
        self.assertIsInstance(r, T.SendResponse)
        self.assertEqual(r.status, 200)
        self.assertEqual(r.body, b"abc")

    @unittest.expectedFailure
    def test_NIT3_content_encoding_is_not_checked(self):
        """NIT: with Accept-Encoding: identity sent, a 'Content-Encoding: gzip' answer still
        comes back as a 200 page of compressed bytes (never inflated, so no bomb)."""
        self.assertIsInstance(self._n3_result, T.SendError)

    def test_NIT3_pin_returns_gzip_prefix_bytes_as_supplied(self):
        """Pin N3's exact current behavior: returns status 200 with raw gzip-prefix bytes."""
        ft = FakeTime()
        r = sender_call(Raw(HEAD + b"Content-Encoding: gzip\r\nContent-Length: 4\r\n\r\n\x1f\x8b\x08\x00", ft), ft)
        self.assertIsInstance(r, T.SendResponse)
        self.assertEqual(r.status, 200)
        self.assertEqual(r.body, b"\x1f\x8b\x08\x00")

    @unittest.expectedFailure
    def test_NIT4_other_base_exception_from_send_escapes_uncoded(self):
        """NIT: only KeyboardInterrupt and SystemExit are meant to pass; any other
        BaseException subclass from a sender also leaves fetch() uncoded, after a record
        that says SEND_FAILED, and the run stays open."""
        self.assertIsInstance(self._n4_raised, T.FetchError)

    def test_NIT4_pin_other_base_exception_escapes_as_custom_exception(self):
        """Pin N4's exact current behavior: Odd(BaseException) escapes uncoded, records
        SEND_FAILED, releases lock, and leaves run open."""
        class Odd(BaseException):
            pass
        h = Harness([ROBOTS_OK, Odd("odd-marker"), R(200, b"after")])
        with self.assertRaises(Odd) as ctx:
            h.run.fetch(P(A1))
        self.assertEqual(ctx.exception.args, ("odd-marker",))
        self.assertFalse(h.run._lock.locked())
        self.assertFalse(h.run._run_broken)
        self.assertEqual(
            [(r.kind, r.attempt, r.status, r.failure_code, r.byte_count) for r in h.records],
            [
                (T.KIND_ROBOTS, 1, 200, None, len(ROBOTS_OK.body)),
                (T.KIND_PAGE, 1, None, T.SEND_FAILED, 0),
            ],
        )
        self.assertEqual(h.run.fetch(P(A1)).body, b"after")


@unittest.skipUnless(HAVE_OPENSSL, "openssl command not found")
class TestFindingsTls(TlsBase):
    def setUp(self) -> None:
        super().setUp()
        self._n5_result = None
        if self._testMethodName == "test_NIT5_cut_before_the_headers_end_is_a_tls_error_and_never_retried":
            try:
                port = self.serve([self.tls_reply(b"HTTP/1.1 200")])
            except (PermissionError, OSError) as exc:
                self.skipTest(f"local TLS socket environment unavailable: {exc}")
            r, _ = self.call(port)
            self._n5_result = r

    @unittest.expectedFailure
    def test_NIT5_cut_before_the_headers_end_is_a_tls_error_and_never_retried(self):
        """NIT: a TCP close without close_notify in the middle of the status line maps to
        SendTLSError (TLS_ERROR, never retried), not SendConnectionError as a cut after
        the headers does."""
        self.assertIsInstance(self._n5_result, T.SendConnectionError)

    def test_NIT5_pin_partial_status_line_cut_gives_send_tls_error_and_one_attempt(self):
        """Pin N5's exact current behavior: partial status line then EOF without close_notify
        gives SendTLSError, and FetchRun records one page attempt with TLS_ERROR (no retry)."""
        try:
            port1 = self.serve([self.tls_reply(b"HTTP/1.1 200")])
            port2 = self.serve([self.tls_reply(b"HTTP/1.1 200")])
        except (PermissionError, OSError) as exc:
            self.skipTest(f"local TLS socket environment unavailable: {exc}")
        r, _ = self.call(port1)
        self.assertIsInstance(r, T.SendTLSError)
        self.assertEqual(r.args, ())
        self.assertIsNone(r.__cause__)
        self.assertIsNone(r.__context__)
        self.assertEqual(r.bytes_received, 0)

        clock = Clock()
        records = []
        sleeps = []

        def send_fn(host, path, ua, timeout, max_body, deadline):
            if path == "/robots.txt":
                return T.SendResponse(status=200, headers=(), body=b"User-agent: *\nAllow: /\n", reason="r")
            res, _ = self.call(port2, timeout=timeout, max_body=max_body, deadline=deadline)
            if isinstance(res, BaseException):
                raise res
            return res

        def sleep_fn(s):
            sleeps.append(s)
            clock.advance(s)

        run = T.open_fetch_run(
            settings(max_retries=2),
            send=send_fn,
            clock=clock,
            sleep=sleep_fn,
            record=records.append,
        )
        with self.assertRaises(T.FetchError) as ctx:
            run.fetch(P(A1))
        self.assertEqual(ctx.exception.code, T.TLS_ERROR)
        self.assertEqual(ctx.exception.args, (T.TLS_ERROR,))
        self.assertIsNone(ctx.exception.__cause__)
        self.assertIsNone(ctx.exception.__context__)
        page_records = [rec for rec in records if rec.kind == T.KIND_PAGE]
        self.assertEqual(
            [(rec.attempt, rec.status, rec.failure_code, rec.byte_count) for rec in page_records],
            [(1, None, T.TLS_ERROR, 0)],
        )
        self.assertEqual(sleeps, [5.0])


if __name__ == "__main__":
    unittest.main()
