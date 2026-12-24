#!/usr/bin/env python3
"""s536a attack tests for utils/scraper_fetch_transport.py (Gemini build g910a).

Standard library only. No socket is opened and no name is looked up: a tripwire
patches socket.socket.connect, socket.socket.connect_ex, socket.create_connection,
socket.getaddrinfo and socket.gethostbyname for the whole file. HttpsSender is
driven through real http.client parsing over an in-memory fake socket.

Passing tests pin behaviour that held under attack. Strict xfail tests mark open
faults found by s536a (see ATTACK_s536a.md, finding ids in each reason).

Module path: env FT_TRANSPORT_PATH, else the first utils/scraper_fetch_transport.py
found walking up from this file.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import http.client
import importlib.util
import io
import os
from pathlib import Path
import socket
import ssl
import sys
import threading
import traceback
import unittest
from unittest import mock


def _find_module() -> Path:
    env = os.environ.get("FT_TRANSPORT_PATH")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "utils" / "scraper_fetch_transport.py"
        if cand.is_file():
            return cand
    raise FileNotFoundError("utils/scraper_fetch_transport.py")


_spec = importlib.util.spec_from_file_location("_ft_s536a_under_test", _find_module())
T = importlib.util.module_from_spec(_spec)
sys.modules["_ft_s536a_under_test"] = T
_spec.loader.exec_module(T)

MARK = "ZZMARKZZ"


class Tripped(AssertionError):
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


# --- fakes ---------------------------------------------------------------------------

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


class Harness:
    """Scripted sender; each send takes `dur` seconds of fake time."""

    def __init__(self, script, dur: float = 1.0, sleep_factor: float = 1.0, **over) -> None:
        self.clock = Clock()
        self.script = list(script)
        self.dur = dur
        self.sent: list[tuple[str, str, float]] = []
        self.sleeps: list[float] = []
        self.records: list = []
        self.sleep_factor = sleep_factor
        self.run = T.open_fetch_run(
            settings(**over), send=self.send, clock=self.clock,
            sleep=self.sleep, record=self.records.append,
        )

    def send(self, host, path, ua, timeout, max_body_bytes, request_deadline_seconds):
        self.sent.append((host, path, self.clock.monotonic()))
        item = self.script.pop(0)
        self.clock.advance(self.dur)
        if isinstance(item, BaseException):
            raise item
        # rebuild with the module under test now (mutant runs swap T)
        return T.SendResponse(status=item.status, headers=item.headers, body=item.body, reason=item.reason)

    def sleep(self, s):
        self.sleeps.append(s)
        self.clock.advance(s * self.sleep_factor)

    def paths(self):
        return [(h, p) for h, p, _ in self.sent]


A1 = ("alpha.example", "/draws?y=2026")
A2 = ("alpha.example", "/other")
B1 = ("beta.invalid", "/feed")


def P(t):
    """Build the page with the module under test now (mutant runs swap T)."""
    return T.AllowedPage(*t)


def settings(**over):
    base = dict(
        user_agent="PlainFetcher/1.0", per_host_gap_seconds=5, run_request_cap=20,
        host_request_cap=10, timeout_seconds=10.0, max_retries=2,
        backoff_start_seconds=5.0, backoff_ceiling_seconds=60.0,
        retry_after_limit_seconds=120.0, allowed_pages=(P(A1), P(A2), P(B1)),
        max_body_bytes=1024 * 1024, request_deadline_seconds=30.0,
        crawl_delay_limit_seconds=60.0,
    )
    base.update(over)
    return T.FetchSettings(**base)


def resp(status=200, body=b"ok", headers=()):
    return T.SendResponse(status=status, headers=tuple(headers), body=body, reason="R")


ROBOTS_OK = resp(200, b"User-agent: *\nAllow: /\n")


def code_of(fn):
    try:
        fn()
    except T.FetchError as e:
        return e.code
    return "OK"


# --- held: redirects -----------------------------------------------------------------

class TestRedirectFormsHeld(unittest.TestCase):
    REFUSED = [
        "https://ALPHA.example/other", "https://alpha.example:/other",
        "https://alpha.example:0443/other", "https://alpha.example./other",
        "https://u@alpha.example/other", "https://u:p@alpha.example/other",
        "//alpha.example/other", "https:/alpha.example/other",
        "https:\\\\alpha.example/other", "https://alpha.example/%6Fther",
        "https://alpha.example/other?", "https://alpha.example/other#f",
        "https://alpha.example/oth\ter", "https://alpha.example/other\r\nX: y",
        "https://alpha.exampl\u00e9/other", "https://xn--alpha.example/other",
        "https://alpha.example\\@evil.invalid/other",
        "https://alpha.example%2Fevil.invalid/other", "https://evil.invalid/other",
        "http://alpha.example/other", "https://[::1]/other",
        "https://alpha.example/robots.txt",
    ]

    def test_no_request_after_refused_location(self) -> None:
        for loc in self.REFUSED:
            with self.subTest(loc=loc):
                h = Harness([ROBOTS_OK, resp(302, b"", [("Location", loc)])])
                code = code_of(lambda: h.run.fetch(P(A1)))
                self.assertIn(code, (T.REDIRECT_NOT_LISTED, T.BAD_REDIRECT))
                self.assertEqual(len(h.sent), 2)

    def test_accepted_forms_go_only_to_the_listed_page(self) -> None:
        for loc in ("HTTPS://alpha.example/other", "https://alpha.example:443/other",
                    " https://alpha.example/other\t"):
            with self.subTest(loc=loc):
                h = Harness([ROBOTS_OK, resp(302, b"", [("Location", loc)]), resp(200)])
                page = h.run.fetch(P(A1))
                self.assertEqual((page.host, page.path), ("alpha.example", "/other"))
                self.assertEqual(h.paths()[-1], ("alpha.example", "/other"))

    def test_two_location_headers_any_case(self) -> None:
        h = Harness([ROBOTS_OK, resp(302, b"", [("Location", "https://alpha.example/other"),
                                                 ("LOCATION", "https://alpha.example/other")])])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.BAD_REDIRECT)
        self.assertEqual(len(h.sent), 2)


class TestSurvivorKillersHeld(unittest.TestCase):
    """Behaviour g910a's suite did not pin (mutants M19, M23, M32, M38 survived it)."""

    def test_redirect_into_a_closed_host_sends_nothing_there(self) -> None:
        h = Harness([ROBOTS_OK, resp(503, b"", [("Retry-After", "121")]),
                     ROBOTS_OK, resp(302, b"", [("Location", "https://beta.invalid/feed")])],
                    max_retries=0)
        self.assertEqual(code_of(lambda: h.run.fetch(P(B1))), T.RETRY_AFTER_TOO_LONG)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.RETRY_AFTER_TOO_LONG)
        self.assertEqual([x for x in h.paths() if x[0] == "beta.invalid"],
                         [("beta.invalid", "/robots.txt"), ("beta.invalid", "/feed")])

    def test_dispatch_time_is_the_start_of_the_request(self) -> None:
        h = Harness([ROBOTS_OK, resp(200)], dur=3.0)
        page = h.run.fetch(P(A1))
        # robots 0..3, gap 5 -> page dispatched at 8 s after 18:00:00
        self.assertEqual(page.dispatched_at, datetime(2026, 12, 22, 18, 0, 8, tzinfo=timezone.utc))
        self.assertEqual([r.dispatched_at.second for r in h.records], [0, 8])

    def test_robots_group_for_our_agent_beats_star(self) -> None:
        h = Harness([resp(200, b"User-agent: *\nAllow: /\n\nUser-agent: plainfetcher\nDisallow: /draws\n")])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.ROBOTS_DISALLOWED)
        self.assertEqual(len(h.sent), 1)

    def test_robots_chain_back_to_a_host_in_progress_is_a_loop(self) -> None:
        # alpha robots -> listed page on beta -> beta robots -> alpha robots (in progress)
        h = Harness([resp(301, b"", [("Location", "https://beta.invalid/feed")]),
                     resp(301, b"", [("Location", "https://alpha.example/robots.txt")])])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.ROBOTS_UNREADABLE)
        self.assertEqual(h.paths(), [("alpha.example", "/robots.txt"), ("beta.invalid", "/robots.txt")])


# --- held: Retry-After ---------------------------------------------------------------

class TestRetryAfterValuesHeld(unittest.TestCase):
    # value -> (outcome, sleeps). Robots ends at t=1; 503 sent at t=6, ends t=7.
    CASES = {
        "0": ("OK", [5.0, 5.0]),
        "120": ("OK", [5.0, 120.0]),
        "121": (T.RETRY_AFTER_TOO_LONG, [5.0]),
        "-5": ("OK", [5.0, 5.0]),
        "+5": ("OK", [5.0, 5.0]),
        "5.0": ("OK", [5.0, 5.0]),
        "\u0661\u0662": ("OK", [5.0, 5.0]),
        "007": ("OK", [5.0, 7.0]),
        "Sun, 06 Nov 1994 08:49:37 GMT": ("OK", [5.0, 5.0]),
        "Tue, 22 Dec 2026 18:01:00 GMT": ("OK", [5.0, 53.0]),
        "Tue Dec 22 18:01:00 2026": ("OK", [5.0, 53.0]),
        "Tue, 22 Dec 2026 18:01:00": ("OK", [5.0, 5.0]),
        "Tue, 22 Dec 2026 18:01:00 +0000": ("OK", [5.0, 5.0]),
    }

    def test_values(self) -> None:
        for ra, (want, sleeps) in self.CASES.items():
            with self.subTest(ra=ra):
                h = Harness([ROBOTS_OK, resp(503, b"", [("Retry-After", ra)]), resp(200)])
                self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), want)
                self.assertEqual(h.sleeps, sleeps)


# --- held: threads, sleep raising ----------------------------------------------------

class TestLockHeld(unittest.TestCase):
    def test_threads_serialise_and_lock_freed_after_failure(self) -> None:
        active = {"n": 0, "max": 0}
        gate = threading.Event()
        h = Harness([ROBOTS_OK, T.SendConnectionError(), T.SendConnectionError(),
                     T.SendConnectionError(), resp(200), ROBOTS_OK, resp(200)])
        inner = h.send

        def send(*a):
            active["n"] += 1
            active["max"] = max(active["max"], active["n"])
            gate.wait(0.01)
            try:
                return inner(*a)
            finally:
                active["n"] -= 1

        h.run._send = send
        out = []

        def work(p):
            out.append(code_of(lambda: h.run.fetch(p)))

        ths = [threading.Thread(target=work, args=(p,)) for p in (P(A1), P(A2), P(B1))]
        for t in ths:
            t.start()
        for t in ths:
            t.join(10)
        self.assertEqual(active["max"], 1)
        self.assertFalse(h.run._lock.locked())
        self.assertEqual(sorted(out), sorted([T.CONNECTION_ERROR, "OK", "OK"]))

    def test_sleep_that_raises_sends_nothing_more_and_frees_lock(self) -> None:
        h = Harness([ROBOTS_OK, resp(200)])

        def bad_sleep(_s):
            raise KeyboardInterrupt

        h.run._sleep = bad_sleep
        with self.assertRaises(KeyboardInterrupt):
            h.run.fetch(P(A1))
        self.assertEqual(len(h.sent), 1)
        self.assertFalse(h.run._lock.locked())


# --- held: HttpsSender through real http.client --------------------------------------

class _FakeSock:
    def __init__(self, data: bytes, exc_after: BaseException | None = None) -> None:
        self.data = data
        self.exc_after = exc_after
        self.closed = False

    def sendall(self, _b):
        return None

    def makefile(self, *_a, **_k):
        sock = self

        class F(io.BufferedIOBase):
            def __init__(self):
                self.buf = io.BytesIO(sock.data)

            def readable(self):
                return True

            def _chk(self, out):
                if not out and sock.exc_after is not None:
                    raise sock.exc_after
                return out

            def _short(self, n):
                left = len(sock.data) - self.buf.tell()
                if sock.exc_after is not None and (n is None or n < 0 or n > left):
                    raise sock.exc_after

            def read(self, n=-1):
                self._short(n)
                return self._chk(self.buf.read(n))

            def read1(self, n=-1):
                self._short(n)
                return self._chk(self.buf.read(n))

            def readinto(self, b):
                d = self.read(len(b))
                b[: len(d)] = d
                return len(d)

            def readline(self, n=-1):
                return self._chk(self.buf.readline(n))

        return F()

    def close(self):
        self.closed = True


def _conn_factory(data: bytes, exc_after=None, log=None):
    class Conn(http.client.HTTPConnection):
        def __init__(self, host, port=None, timeout=None, context=None):
            super().__init__(host, port, timeout=timeout)
            if log is not None:
                log.append(self)

        def connect(self):
            self.sock = _FakeSock(data, exc_after)
    return Conn


class TestHttpsSenderHeld(unittest.TestCase):
    def call(self, data, exc_after=None):
        log = []
        with mock.patch.object(http.client, "HTTPSConnection", _conn_factory(data, exc_after, log)):
            try:
                r = T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 1.0, 1024 * 1024, 30.0)
                return r, log
            except BaseException as e:  # noqa: BLE001
                return e, log

    def test_parse_failures_map_to_connection_error_without_text(self) -> None:
        cases = {
            "bad status line": MARK.encode() + b" garbage\r\n\r\n",
            "very long header": b"HTTP/1.1 200 OK\r\nX-" + MARK.encode() + b": " + b"a" * 70000 + b"\r\n\r\n",
            "too many headers": b"HTTP/1.1 200 OK\r\n" + b"X: y\r\n" * 150 + b"\r\n",
            "short body": b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n" + MARK.encode(),
        }
        for name, data in cases.items():
            with self.subTest(name=name):
                e, log = self.call(data)
                self.assertIsInstance(e, T.SendConnectionError)
                self.assertEqual(e.args, ())
                self.assertIsNone(e.__context__)
                self.assertNotIn(MARK, "".join(traceback.format_exception(type(e), e, e.__traceback__)))

    def test_read_time_errors(self) -> None:
        head = b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nabc"
        for exc, want in ((ConnectionResetError(MARK), T.SendConnectionError),
                          (ssl.SSLError(MARK), T.SendConnectionError),
                          (ssl.CertificateError(MARK), T.SendTLSError),
                          (socket.timeout(MARK), T.SendTimeout)):
            with self.subTest(exc=type(exc).__name__):
                e, _ = self.call(head, exc_after=exc)
                self.assertIsInstance(e, want)
                self.assertEqual(e.args, ())

    def test_redirect_is_returned_not_followed(self) -> None:
        r, log = self.call(b"HTTP/1.1 302 Found\r\nLocation: https://evil.invalid/\r\nContent-Length: 0\r\n\r\n")
        self.assertEqual(r.status, 302)
        self.assertEqual(len(log), 1)

    def test_no_proxy_from_environment(self) -> None:
        seen = []

        def record_getaddrinfo(host, port, *a, **k):
            seen.append((host, port))
            raise OSError("refused by test")

        env = {k: "http://proxy.invalid:3128" for k in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "HTTP_PROXY")}
        with mock.patch.dict(os.environ, env), mock.patch.object(socket, "getaddrinfo", record_getaddrinfo):
            with self.assertRaises(T.SendConnectionError):
                T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 1.0, 1024 * 1024, 30.0)
        self.assertEqual(seen, [("alpha.example", 443)])


# --- open faults (fixed in round 1) --------------------------------------------------

class TestOpenFaults(unittest.TestCase):
    def test_F1_robots_redirect_to_listed_page_reads_robots_once(self) -> None:
        """F1: robots.txt 301 -> a listed page on the same host re-enters the robots load."""
        loc = [("Location", "https://alpha.example/other")]
        h = Harness([resp(301, b"", loc)] * 30, run_request_cap=12, host_request_cap=12)
        code_of(lambda: h.run.fetch(P(A1)))
        robots = [p for _, p in h.paths() if p == "/robots.txt"]
        self.assertLessEqual(len(robots), 1)

    def test_F2_retry_after_309_digits_closes_host(self) -> None:
        """F2: float(int(...)) overflows; OverflowError escapes, host stays open."""
        h = Harness([ROBOTS_OK, resp(503, b"", [("Retry-After", "9" * 309)])])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.RETRY_AFTER_TOO_LONG)

    def test_F2b_retry_after_4301_digits_closes_host(self) -> None:
        """F2: int() refuses over 4300 digits; ValueError escapes."""
        h = Harness([ROBOTS_OK, resp(503, b"", [("Retry-After", "1" * 4301)])])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.RETRY_AFTER_TOO_LONG)

    def test_F3_sender_exception_text_does_not_escape(self) -> None:
        """F3: a sender exception outside the caught classes leaves fetch with its text."""
        h = Harness([ROBOTS_OK, RuntimeError(MARK)])
        try:
            h.run.fetch(P(A1))
        except BaseException as e:  # noqa: BLE001
            self.assertIsInstance(e, T.FetchError)
            self.assertNotIn(MARK, "".join(traceback.format_exception(type(e), e, e.__traceback__)))

    def test_F3b_failed_send_still_keeps_the_gap_and_is_recorded(self) -> None:
        """F3: the failed request is counted but its end time and record are lost."""
        h = Harness([ROBOTS_OK, RuntimeError("x"), resp(200)])
        try:
            h.run.fetch(P(A1))
        except BaseException:  # noqa: BLE001
            pass
        self.assertEqual(len(h.records), 2)
        h.run.fetch(P(A1))
        failed_end = h.sent[1][2] + 1.0
        self.assertGreaterEqual(h.sent[2][2] - failed_end, 5.0)

    def test_F3c_plain_send_error_maps_to_a_code(self) -> None:
        """F3: SendError (the base class) maps to SEND_FAILED."""
        h = Harness([ROBOTS_OK, T.SendError()])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.SEND_FAILED)

    def test_F4_robots_with_bom_is_honoured(self) -> None:
        """F4: a UTF-8 byte-order mark hides the first User-agent line from robotparser."""
        h = Harness([resp(200, "\ufeffUser-agent: *\nDisallow: /\n".encode()), resp(200)])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.ROBOTS_DISALLOWED)
        self.assertEqual(len(h.sent), 1)

    def test_F5_https_sender_maps_any_read_error_without_text(self) -> None:
        """F5: ValueError or MemoryError from read1 maps to SendError without text."""
        r = mock.MagicMock()
        r.read1.side_effect = ValueError(MARK)
        c = mock.MagicMock()
        c.getresponse.return_value = r
        with mock.patch.object(http.client, "HTTPSConnection", return_value=c):
            with self.assertRaises(T.SendError):
                T.HttpsSender()("alpha.example", "/p", "U", 1.0, 1024 * 1024, 30.0)

    def test_G1_fetchrun_constructor_validates(self) -> None:
        """G1: the public FetchRun constructor takes any settings, cap None or gap 0."""
        with self.assertRaises(T.FetchConfigError):
            T.FetchRun(settings(per_host_gap_seconds=0, run_request_cap=None),
                       send=lambda *a: resp(), clock=Clock(), sleep=lambda s: None,
                       record=lambda r: None)

    def test_G2_hex_ip_host_refused(self) -> None:
        """G2: 0x7f.0x0.0x0.0x1 is an IP address to inet_aton but passes _is_valid_host."""
        with self.assertRaises(T.FetchConfigError):
            Harness([], allowed_pages=(T.AllowedPage("0x7f.0x0.0x0.0x1", "/"),))

    def test_G3_gap_kept_when_sleep_returns_early(self) -> None:
        """G3: the wait is slept once and never checked against the clock."""
        h = Harness([ROBOTS_OK, resp(200)], sleep_factor=0.1)
        h.run.fetch(P(A1))
        robots_end = h.sent[0][2] + 1.0
        self.assertGreaterEqual(h.sent[1][2] - robots_end, 5.0)

    def test_N1_send_response_repr_has_no_header_text(self) -> None:
        """N1: SendResponse repr prints headers, Location included."""
        self.assertNotIn(MARK, repr(resp(302, b"", [("Location", "https://" + MARK + ".example/")])))


if __name__ == "__main__":
    unittest.main()
