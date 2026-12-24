#!/usr/bin/env python3
"""s545a: attack tests on fix round 1 (g911a) of utils/scraper_fetch_transport.py.

Standard library only. Runs as a script or under pytest. No network: every socket
primitive is tripwired. One test (TLS cut on a length-less answer) starts a TLS server
on 127.0.0.1 and lets through only a connection to that server; it is skipped when the
`openssl` command is missing. Hosts end in .example or .invalid.

Open faults are strict expected failures (`unittest.expectedFailure`; an unexpected
success fails the run). Everything else pins behaviour that held.

Module path: env FT_TRANSPORT_PATH, else the first utils/scraper_fetch_transport.py
found walking up from this file.
"""
from __future__ import annotations

import _socket
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import http.client
import importlib.util
import io
import itertools
import os
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import traceback
import types
import unittest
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


_spec = importlib.util.spec_from_file_location("_ft_s545a_under_test", _find_module())
T = importlib.util.module_from_spec(_spec)
sys.modules["_ft_s545a_under_test"] = T
_spec.loader.exec_module(T)

MARK = "ZZMARKZZ"
_INET_ATON = _socket.inet_aton  # a parse of the text only; never a lookup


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


# --- fakes for FetchRun ----------------------------------------------------------------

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
        max_body_bytes=1024 * 1024, request_deadline_seconds=30.0,
        crawl_delay_limit_seconds=60.0,
    )
    base.update(over)
    return T.FetchSettings(**base)


class R:
    """A scripted answer, rebuilt as T.SendResponse at send time (mutant runs swap T)."""

    def __init__(self, status=200, body=b"ok", headers=()):
        self.status, self.body, self.headers = status, body, tuple(headers)


ROBOTS_OK = R(200, b"User-agent: *\nAllow: /\n")


class Harness:
    def __init__(self, script, dur: float = 1.0, **over) -> None:
        self.clock = Clock()
        self.script = list(script)
        self.dur = dur
        self.sent: list[tuple[str, str, float]] = []
        self.sleeps: list[float] = []
        self.records: list = []
        self.run = T.open_fetch_run(settings(**over), send=self.send, clock=self.clock,
                                    sleep=self.sleep, record=self.records.append)

    def send(self, host, path, ua, timeout, max_body_bytes, request_deadline_seconds):
        self.sent.append((host, path, self.clock.mono))
        item = self.script.pop(0)
        self.clock.advance(self.dur)
        if callable(item) and not isinstance(item, R):
            item = item()
        if isinstance(item, BaseException):
            raise item
        return T.SendResponse(status=item.status, headers=item.headers, body=item.body, reason="R")

    def sleep(self, s):
        self.sleeps.append(s)
        self.clock.advance(s)

    def paths(self):
        return [p for _, p, _ in self.sent]

    def gaps_after_end(self):
        s = self.sent
        return [round(s[i + 1][2] - (s[i][2] + self.dur), 6) for i in range(len(s) - 1)]


def code_of(fn):
    try:
        fn()
    except T.FetchError as e:
        return e.code
    return "OK"


# --- fakes for HttpsSender over real http.client parsing -------------------------------

class FakeTime:
    def __init__(self) -> None:
        self.t = 0.0

    def monotonic(self) -> float:
        return self.t


class Raw(io.RawIOBase):
    """Serves `data` in pieces of at most `step` bytes; reads at or after byte
    `tick_from` advance the fake time by `tick`. Counts reads made after `deadline`."""

    def __init__(self, data, ft, step=1 << 20, tick=0.0, tick_from=0, deadline=1.0,
                 eof_delay=0.0, exc_at_end=None):
        self.data, self.ft, self.step, self.tick = data, ft, step, tick
        self.tick_from, self.deadline, self.eof_delay = tick_from, deadline, eof_delay
        self.exc_at_end = exc_at_end
        self.pos = 0
        self.reads_after_deadline = 0

    def readable(self):
        return True

    def readinto(self, b):
        if self.pos >= self.tick_from:
            self.ft.t += self.tick
        if self.pos >= len(self.data):
            if self.exc_at_end is not None:
                raise self.exc_at_end
            self.ft.t += self.eof_delay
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


def sender_call(raw, ft, max_body=10, deadline=1.0):
    ft.t = 0.0
    with mock.patch.object(http.client, "HTTPSConnection", _conn_for(raw)), \
         mock.patch.object(T, "time", types.SimpleNamespace(monotonic=ft.monotonic)):
        try:
            return T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 1.0, max_body, deadline)
        except T.SendError as e:  # noqa: PERF203
            return e


def _no_mark_in(testcase, e):
    text = "".join(traceback.format_exception(type(e), e, e.__traceback__)) + repr(e) + str(e.args)
    testcase.assertNotIn(MARK, text)


# =======================================================================================
# HELD: pinned behaviour
# =======================================================================================

class TestRuleASettingsHeld(unittest.TestCase):
    """Rule a: two required settings, no default; bad values refused before any call."""

    def _code(self, **over):
        calls = []
        try:
            T.open_fetch_run(settings(**over), send=lambda *a: calls.append(a), clock=Clock(),
                             sleep=lambda s: calls.append(s), record=lambda r: calls.append(r))
        except T.FetchConfigError as e:
            self.assertEqual(calls, [])
            return e.code
        return "accepted"

    def test_missing_field_has_no_default(self) -> None:
        for name in ("max_body_bytes", "request_deadline_seconds", "crawl_delay_limit_seconds"):
            kw = {k: v for k, v in settings().__dict__.items() if k != name}
            with self.subTest(name=name), self.assertRaises(TypeError):
                T.FetchSettings(**kw)

    def test_none_is_cap_or_timeout_not_set(self) -> None:
        for name in ("max_body_bytes", "request_deadline_seconds"):
            with self.subTest(name=name):
                self.assertEqual(self._code(**{name: None}), T.CAP_OR_TIMEOUT_NOT_SET)

    def test_bad_values_refused(self) -> None:
        bad_bytes = (0, -1, True, False, 1.5, 1024.0, "1024", float("inf"), float("nan"))
        bad_time = (0, -1, 0.0, True, False, "30", float("inf"), float("nan"))
        for v in bad_bytes:
            with self.subTest(max_body_bytes=v):
                self.assertEqual(self._code(max_body_bytes=v), T.INVALID_MAX_BODY_BYTES)
        for v in bad_time:
            with self.subTest(request_deadline_seconds=v):
                self.assertEqual(self._code(request_deadline_seconds=v), T.INVALID_REQUEST_DEADLINE)

    def test_fetchrun_constructor_refuses_the_same(self) -> None:
        with self.assertRaises(T.FetchConfigError) as cm:
            T.FetchRun(settings(max_body_bytes=None), send=lambda *a: None, clock=Clock(),
                       sleep=lambda s: None, record=lambda r: None)
        self.assertEqual(cm.exception.code, T.CAP_OR_TIMEOUT_NOT_SET)

    def test_send_receives_both_limits(self) -> None:
        got = []

        def send(*a):
            got.append(a)
            return T.SendResponse(status=404, headers=(), body=b"", reason="")
        h = Harness([], max_body_bytes=777, request_deadline_seconds=12.5)
        h.run._send = send
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.BAD_STATUS)  # robots 404, page 404
        self.assertEqual([a[4:] for a in got], [(777, 12.5), (777, 12.5)])


class TestRuleASizeHeld(unittest.TestCase):
    """Rule a: a body of exactly the limit passes; one byte over fails, not retried."""

    def test_https_sender_boundary_content_length_and_lengthless(self) -> None:
        ft = FakeTime()
        for framing in ("cl", "close", "chunked"):
            for n, ok in ((9, True), (10, True), (11, False)):
                body = b"x" * n
                if framing == "cl":
                    data = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % n + body
                elif framing == "close":
                    data = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + body
                else:
                    data = (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                            + b"%x\r\n" % n + body + b"\r\n0\r\n\r\n")
                with self.subTest(framing=framing, n=n):
                    r = sender_call(Raw(data, ft, step=3), ft, max_body=10)
                    if ok:
                        self.assertIsInstance(r, T.SendResponse)
                        self.assertEqual(r.body, body)
                    else:
                        self.assertIsInstance(r, T.SendBodyTooLarge)
                        self.assertEqual(r.args, ())

    def test_fetchrun_body_over_limit_not_retried_and_counted_once(self) -> None:
        h = Harness([R(200, b""), R(200, b"x" * 11), R(200)], max_body_bytes=10, max_retries=2)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.BODY_TOO_LARGE)
        self.assertEqual(len(h.sent), 2)
        self.assertEqual([(r.failure_code, r.byte_count) for r in h.records],
                         [(None, 0), (T.BODY_TOO_LARGE, 11)])
        h2 = Harness([R(200, b""), R(200, b"x" * 10)], max_body_bytes=10)
        self.assertEqual(h2.run.fetch(P(A1)).body, b"x" * 10)

    def test_robots_over_limit_is_unreadable(self) -> None:
        h = Harness([R(200, b"User-agent: *\nAllow: /\n")], max_body_bytes=10)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.ROBOTS_UNREADABLE)
        self.assertEqual(h.paths(), ["/robots.txt"])


class TestRuleBRedirectsHeld(unittest.TestCase):
    """Rule b: a Location without the host is followed only to a listed address."""

    FOLLOWED = ("/other", "  /other  ", "/other\t", "https://alpha.example/other",
                "https://alpha.example:443/other", "HTTPS://alpha.example/other")
    REFUSED = ("/other#f", "/./other", "/a/../other", "/Other", "/%6Fther", "/other?", "?y=2026",
               "other", "./other", "#frag", "//alpha.example/other", "/\\other", "/other\\",
               "https://ALPHA.example/other", "https://alpha.example./other",
               "https://u@alpha.example/other", "https://alpha.example:8443/other", "/robots.txt",
               "/draws?y=2026#", "/ other", "/feed", "/" + MARK)

    def test_followed(self) -> None:
        for loc in self.FOLLOWED:
            with self.subTest(loc=loc):
                h = Harness([ROBOTS_OK, R(301, b"", [("Location", loc)]), R(200)])
                self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), "OK")
                self.assertEqual(h.paths(), ["/robots.txt", "/draws?y=2026", "/other"])
                self.assertEqual(h.gaps_after_end(), [5.0, 5.0])

    def test_refused_without_a_further_request(self) -> None:
        for loc in self.REFUSED:
            with self.subTest(loc=loc):
                h = Harness([ROBOTS_OK, R(301, b"", [("Location", loc)]), R(200)])
                try:
                    h.run.fetch(P(A1))
                    self.fail("followed")
                except T.FetchError as e:
                    self.assertEqual(e.code, T.REDIRECT_NOT_LISTED)
                    _no_mark_in(self, e)
                self.assertEqual(len(h.sent), 2)
                self.assertNotIn(MARK, repr(h.records))

    def test_empty_and_two_locations(self) -> None:
        for hs in ([("Location", "")], [("Location", "/other"), ("location", "/other")]):
            with self.subTest(hs=hs):
                h = Harness([ROBOTS_OK, R(301, b"", hs), R(200)])
                self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.BAD_REDIRECT)
                self.assertEqual(len(h.sent), 2)

    def test_relative_loop_and_leave_and_return(self) -> None:
        h = Harness([ROBOTS_OK, R(301, b"", [("Location", "/other")]),
                     R(301, b"", [("Location", "/draws?y=2026")]), R(200)])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.REDIRECT_LOOP)
        self.assertEqual(len(h.sent), 3)
        h = Harness([ROBOTS_OK, R(301, b"", [("Location", "https://beta.invalid/feed")]), ROBOTS_OK,
                     R(301, b"", [("Location", "/draws?y=2026")]), R(200)])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.REDIRECT_NOT_LISTED)
        self.assertEqual(len(h.sent), 4)  # "/draws?y=2026" on beta.invalid is not listed

    def test_loop_that_does_not_pass_the_first_page(self) -> None:
        h = Harness([ROBOTS_OK, R(301, b"", [("Location", "/other")]),
                     R(301, b"", [("Location", "/other")]), R(200)])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.REDIRECT_LOOP)
        self.assertEqual(len(h.sent), 3)

    def test_relative_hop_obeys_robots_caps_and_size(self) -> None:
        h = Harness([R(200, b"User-agent: *\nDisallow: /other\n"), R(301, b"", [("Location", "/other")]), R(200)])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.ROBOTS_DISALLOWED)
        self.assertEqual(len(h.sent), 2)
        h = Harness([ROBOTS_OK, R(301, b"", [("Location", "/other")]), R(200)], host_request_cap=2)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.HOST_CAP_REACHED)
        self.assertEqual(len(h.sent), 2)
        h = Harness([R(200, b""), R(301, b"", [("Location", "/other")]), R(200, b"x" * 11)], max_body_bytes=10)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.BODY_TOO_LARGE)
        self.assertEqual(len(h.sent), 3)

    def test_robots_relative_redirect_to_listed_page_reads_robots_once(self) -> None:
        h = Harness([R(301, b"", [("Location", "/other")])] * 5)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.ROBOTS_UNREADABLE)
        self.assertEqual(h.paths(), ["/robots.txt"])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A2))), T.ROBOTS_UNREADABLE)
        self.assertEqual(len(h.sent), 1)


class TestRuleDCrawlDelayHeld(unittest.TestCase):
    """Rule d: Crawl-delay honoured up to the limit; over it the host is unread."""

    def _run(self, robots: bytes, fetches=2):
        h = Harness([R(200, robots)] + [R(200)] * fetches)
        codes = [code_of(lambda: h.run.fetch(P(A1))) for _ in range(fetches)]
        return h, codes

    def test_integer_values(self) -> None:
        for cd, gap in (("60", 60.0), ("10", 10.0), ("0", 5.0), ("5", 5.0)):
            with self.subTest(cd=cd):
                h, codes = self._run(("User-agent: *\nCrawl-delay: %s\nAllow: /\n" % cd).encode())
                self.assertEqual(codes, ["OK", "OK"])
                self.assertEqual(h.gaps_after_end(), [gap, gap])
        for bad_cd in ("abc", "-5"):
            with self.subTest(cd=bad_cd):
                h, codes = self._run(("User-agent: *\nCrawl-delay: %s\nAllow: /\n" % bad_cd).encode())
                self.assertEqual(codes, [T.ROBOTS_UNREADABLE, T.ROBOTS_UNREADABLE])
                self.assertEqual(h.paths(), ["/robots.txt"])

    def test_over_limit_closes_after_one_request(self) -> None:
        for robots in (b"User-agent: *\nCrawl-delay: 61\n",
                       b"User-agent: PlainFetcher\nCrawl-delay: 61\n\nUser-agent: *\nCrawl-delay: 10\n",
                       b"User-agent: *\nCrawl-delay: " + b"9" * 5000 + b"\n"):
            with self.subTest(robots=robots[:60]):
                h, codes = self._run(robots)
                self.assertIn(codes[0], (T.CRAWL_DELAY_TOO_LONG, T.ROBOTS_UNREADABLE))
                self.assertEqual(codes[0], codes[1])
                self.assertEqual(h.paths(), ["/robots.txt"])

    def test_other_agent_group_does_not_apply(self) -> None:
        h, codes = self._run(b"User-agent: other\nCrawl-delay: 61\n\nUser-agent: *\nCrawl-delay: 10\n")
        self.assertEqual(codes, ["OK", "OK"])
        self.assertEqual(h.gaps_after_end(), [10.0, 10.0])

    def test_limit_setting_is_the_bound(self) -> None:
        h = Harness([R(200, b"User-agent: *\nCrawl-delay: 30\n"), R(200)], crawl_delay_limit_seconds=29)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.CRAWL_DELAY_TOO_LONG)
        h = Harness([R(200, b"User-agent: *\nCrawl-delay: 30\n"), R(200)], crawl_delay_limit_seconds=30)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), "OK")
        self.assertEqual(h.gaps_after_end(), [30.0])


class TestRuleERetryAfterHeld(unittest.TestCase):
    """Rule e: two Retry-After headers, the longer one; over the limit closes the host."""

    def _sleep_before_retry(self, headers):
        h = Harness([ROBOTS_OK, R(503, b"", headers), R(200)])
        code = code_of(lambda: h.run.fetch(P(A1)))
        return code, h.sleeps[-1] if code == "OK" else None, h

    def test_longer_wins_any_order_and_form(self) -> None:
        utc_end = Clock().utc + timedelta(seconds=7)  # robots 1 s + gap 5 s + send 1 s
        date30 = format_datetime(utc_end + timedelta(seconds=30), usegmt=True)
        date3 = format_datetime(utc_end + timedelta(seconds=3), usegmt=True)
        cases = (([("Retry-After", "7"), ("Retry-After", "20")], 20.0),
                 ([("Retry-After", "20"), ("Retry-After", "7")], 20.0),
                 ([("Retry-After", "7"), ("Retry-After", date30)], 30.0),
                 ([("Retry-After", date3), ("Retry-After", "7")], 7.0),
                 ([("Retry-After", "7"), ("Retry-After", "junk")], 7.0),
                 ([("Retry-After", "junk"), ("Retry-After", "7")], 7.0),
                 ([("Retry-After", "7"), ("retry-after", "120")], 120.0),
                 ([("Retry-After", "0" * 5000 + "9"), ("Retry-After", "3")], 9.0))
        for hs, want in cases:
            with self.subTest(hs=[v[:30] for _, v in hs]):
                code, slept, _ = self._sleep_before_retry(hs)
                self.assertEqual(code, "OK")
                self.assertEqual(slept, want)

    def test_a_later_longer_value_raises_the_wait(self) -> None:
        h = Harness([ROBOTS_OK, R(503, b"", [("Retry-After", "7")]), R(503, b"", [("Retry-After", "20")]), R(200)])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), "OK")
        self.assertEqual(h.gaps_after_end(), [5.0, 7.0, 20.0])

    def test_any_value_over_limit_closes(self) -> None:
        for hs in ([("Retry-After", "7"), ("Retry-After", "121")],
                   [("Retry-After", "121"), ("Retry-After", "7")],
                   [("Retry-After", "junk"), ("Retry-After", "9" * 5000)]):
            with self.subTest(hs=[v[:20] for _, v in hs]):
                code, _, h = self._sleep_before_retry(hs)
                self.assertEqual(code, T.RETRY_AFTER_TOO_LONG)
                self.assertEqual(len(h.sent), 2)
                self.assertEqual(code_of(lambda: h.run.fetch(P(A2))), T.RETRY_AFTER_TOO_LONG)
                self.assertEqual(len(h.sent), 2)


class TestRuleFCutHeld(unittest.TestCase):
    """Rule f: a cut mid-page fails the request, nothing of the page is kept, 5 s and 10 s waits."""

    def test_cut_is_retried_with_backoff_and_counted_once_per_try(self) -> None:
        cut = lambda: T.SendConnectionError(bytes_received=7)  # noqa: E731
        h = Harness([ROBOTS_OK, cut, cut, cut], max_retries=2)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.CONNECTION_ERROR)
        self.assertEqual(len(h.sent), 4)
        self.assertEqual(h.gaps_after_end(), [5.0, 5.0, 10.0])
        self.assertEqual([(r.attempt, r.failure_code, r.byte_count) for r in h.records[1:]],
                         [(1, T.CONNECTION_ERROR, 7), (2, T.CONNECTION_ERROR, 7), (3, T.CONNECTION_ERROR, 7)])
        self.assertEqual(h.run._run_requests_sent, 4)
        # the host stays open; the next fetch keeps the gap from the last failed try
        h.script.append(R(200))
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), "OK")
        self.assertEqual(h.gaps_after_end()[-1], 5.0)

    def test_odd_byte_counts_from_a_sender_record_zero(self) -> None:
        for v in (-5, True, 1.5, "7"):
            with self.subTest(v=v):
                h = Harness([ROBOTS_OK, lambda: T.SendConnectionError(bytes_received=v)], max_retries=0)
                self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.CONNECTION_ERROR)
                self.assertEqual(h.records[-1].byte_count, 0)

    def test_cut_then_success_returns_only_the_full_page(self) -> None:
        h = Harness([ROBOTS_OK, lambda: T.SendConnectionError(bytes_received=3), R(200, b"full")])
        page = h.run.fetch(P(A1))
        self.assertEqual(page.body, b"full")
        self.assertEqual(h.gaps_after_end(), [5.0, 5.0])

    def test_https_sender_cuts_carry_no_page_bytes(self) -> None:
        ft = FakeTime()
        part = MARK.encode() * 3
        cases = {
            "short content-length": (b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n" + part, None),
            "reset after a piece": (b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n" + part,
                                    ConnectionResetError(MARK)),
            "chunked cut in a chunk": (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1f4\r\n" + part, None),
            "chunked cut at size line": (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n18\r\n" + part + b"\r\n",
                                         None),
            "ssl eof after headers": (b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n" + part,
                                      ssl.SSLEOFError(MARK)),
        }
        for name, (data, exc) in cases.items():
            with self.subTest(name=name):
                r = sender_call(Raw(data, ft, step=8, exc_at_end=exc), ft, max_body=10_000, deadline=30.0)
                self.assertIsInstance(r, T.SendConnectionError)
                self.assertEqual(r.args, ())
                self.assertIsNone(r.__cause__)
                self.assertIsNone(r.__context__)
                self.assertEqual(r.bytes_received, len(part))
                _no_mark_in(self, r)


class TestRuleGHostsHeld(unittest.TestCase):
    """Rule g: a host without a dot is refused, and no address form passes."""

    REFUSED = ("localhost", "example", "", ".", "...", "example.", ".example", "a..b", "127.0.0.1",
               "::1", "[::1]", "0x7f.1", "1.2.3.04", "0x7f000001", "1.1", "017700000001", "exämple.example",
               "A.example", "a.example:443", "a_b.example", "ab-.example", "xn--p1ai")
    ACCEPTED = ("a.b", "alpha.example", "xn--p1ai.example", "1.a1", "0x.example")

    def test_listed_forms(self) -> None:
        for h in self.REFUSED:
            with self.subTest(host=h):
                with self.assertRaises(T.FetchConfigError) as cm:
                    Harness([], allowed_pages=(T.AllowedPage(h, "/"),))
                self.assertEqual(cm.exception.code, T.INVALID_HOST)
        for h in self.ACCEPTED:
            with self.subTest(host=h):
                Harness([], allowed_pages=(T.AllowedPage(h, "/"),))

    def test_no_accepted_host_parses_as_an_address(self) -> None:
        labels = ["0", "00", "1", "08", "0x", "0x0", "0x7f", "0xffffffff", "0x100000000", "255", "256",
                  "4294967295", "4294967296", "037777777777", "040000000000", "1a", "a", "0a", "7f", "1e5"]
        bad = []
        for k in (1, 2, 3, 4):
            for combo in itertools.product(labels, repeat=k) if k < 4 else itertools.islice(
                    itertools.product(labels, repeat=4), 0, None, 7):
                h = ".".join(combo)
                if T._is_valid_host(h):
                    try:
                        _INET_ATON(h)
                        bad.append(h)
                    except OSError:
                        pass
        self.assertEqual(bad, [])


class TestStateHeld(unittest.TestCase):
    def test_record_raising_keeps_end_time_and_frees_lock(self) -> None:
        h = Harness([ROBOTS_OK, R(200), R(200)])
        h.run.fetch(P(A1))
        h.run._record = mock.Mock(side_effect=RuntimeError("record fault"))
        with self.assertRaises(T.FetchError) as cm:
            h.run.fetch(P(A1))
        self.assertEqual(cm.exception.code, T.RUN_BROKEN)
        self.assertEqual(cm.exception.args, (T.RUN_BROKEN,))
        self.assertIsNone(cm.exception.__cause__)
        self.assertIsNone(cm.exception.__context__)
        self.assertFalse(h.run._lock.locked())
        self.assertEqual(h.run._host_last_end_mono["alpha.example"], h.sent[-1][2] + 1.0)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.RUN_BROKEN)
        self.assertEqual(len(h.sent), 3)

    def test_keyboard_interrupt_in_send_stores_end_and_record(self) -> None:
        h = Harness([ROBOTS_OK, KeyboardInterrupt(), R(200)])
        with self.assertRaises(KeyboardInterrupt):
            h.run.fetch(P(A1))
        self.assertFalse(h.run._lock.locked())
        self.assertEqual(len(h.records), 2)
        self.assertEqual(h.records[-1].failure_code, T.SEND_FAILED)
        h.run.fetch(P(A1))
        self.assertEqual(h.gaps_after_end()[-1], 5.0)

    def test_two_threads_never_overlap(self) -> None:
        inside = []
        overlap = []
        lock = threading.Lock()

        class Slow(Harness):
            def send(self, *a):
                with lock:
                    inside.append(1)
                    if len(inside) > 1:
                        overlap.append(1)
                threading.Event().wait(0.01)
                with lock:
                    inside.pop()
                return super().send(*a)

        h = Slow([ROBOTS_OK] + [R(200)] * 10, host_request_cap=20)
        ths = [threading.Thread(target=lambda: [h.run.fetch(P(A1)) for _ in range(5)]) for _ in range(2)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(10)
        self.assertEqual(overlap, [])
        self.assertEqual(len(h.sent), 11)


class TestReadyAndBriefHeld(unittest.TestCase):
    def test_docstring_names_the_robots_limit(self) -> None:
        doc = T.__doc__ or ""
        for word in ("urllib.robotparser", "first", "wildcards"):
            self.assertIn(word, doc)


# =======================================================================================
# OPEN FAULTS: strict expected failures
# =======================================================================================

class TestOpenFaults(unittest.TestCase):
    def test_A1_trailer_flood_is_neither_sized_nor_timed(self) -> None:
        """BREAK rule a: 2 MB of chunked trailers after a 1-byte body, 122 s past a 1 s deadline,
        with max_body_bytes 10, return 200. http.client reads and drops trailers inside one read1."""
        ft = FakeTime()
        data = (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1\r\na\r\n0\r\n"
                + (b"X-T: " + b"y" * 1000 + b"\r\n") * 2000 + b"\r\n")
        r = sender_call(Raw(data, ft, step=8192, tick=0.5, tick_from=60), ft, max_body=10, deadline=1.0)
        self.assertIsInstance(r, T.SendError)

    def test_A2_end_of_body_after_the_deadline_is_success(self) -> None:
        """GAP rule a: the last read (the end of a length-less body) is not checked against the
        deadline; EOF 5 s after a 1 s deadline returns 200."""
        ft = FakeTime()
        data = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nabc"
        r = sender_call(Raw(data, ft, eof_delay=5.0), ft, max_body=10, deadline=1.0)
        self.assertIsInstance(r, T.SendDeadlineExceeded)

    def test_A3_fetchrun_does_not_check_the_deadline(self) -> None:
        """GAP rule a: a send that ends 40 s after it began, deadline 30 s, fails on robots read."""
        h = Harness([ROBOTS_OK, R(200)], dur=40.0)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.ROBOTS_UNREADABLE)
        self.assertEqual(len(h.sent), 1)

    def test_A4_reads_continue_after_the_deadline_in_1xx_and_chunk_lines(self) -> None:
        """GAP rule a: the deadline is checked between read1 calls only; http.client's own loops
        (100-continue blocks, chunk-size lines) keep reading past it. Infinite input never stops."""
        ft = FakeTime()
        flood = b"HTTP/1.1 100 Continue\r\n\r\n" * 3000 + b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\na"
        raw = Raw(flood, ft, step=64, tick=0.01)
        r = sender_call(raw, ft, max_body=10, deadline=1.0)
        self.assertIsInstance(r, T.SendDeadlineExceeded)
        self.assertLessEqual(raw.reads_after_deadline, 1)

    def test_D1_decimal_crawl_delay_over_limit_is_ignored(self) -> None:
        """BREAK rule d: urllib.robotparser keeps only digit-only Crawl-delay values.
        'Crawl-delay: 120.0' is dropped and the host is read with the 5 s gap."""
        h = Harness([R(200, b"User-agent: *\nCrawl-delay: 120.0\n"), R(200)])
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.CRAWL_DELAY_TOO_LONG)
        self.assertEqual(len(h.sent), 1)

    def test_D2_decimal_crawl_delay_under_limit_is_ignored(self) -> None:
        """BREAK rule d: 'Crawl-delay: 60.0' is dropped; the gap stays 5 s, not 60 s."""
        h = Harness([R(200, b"User-agent: *\nCrawl-delay: 60.0\n"), R(200)])
        h.run.fetch(P(A1))
        self.assertEqual(h.gaps_after_end(), [60.0])

    def test_F1_clock_fault_after_send_loses_the_gap(self) -> None:
        """GAP rule f/F3 shape: monotonic() raising inside the send step fails closed with RUN_BROKEN."""
        h = Harness([ROBOTS_OK, R(200), R(200)])
        real = h.clock.monotonic
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("clock fault")
            return real()
        h.clock.monotonic = flaky
        with self.assertRaises(T.FetchError) as cm:
            h.run.fetch(P(A1))
        self.assertEqual(cm.exception.code, T.RUN_BROKEN)
        self.assertEqual(cm.exception.args, (T.RUN_BROKEN,))
        self.assertIsNone(cm.exception.__cause__)
        self.assertIsNone(cm.exception.__context__)
        sent_after_fault = len(h.sent)
        self.assertEqual(code_of(lambda: h.run.fetch(P(A1))), T.RUN_BROKEN)
        self.assertEqual(len(h.sent), sent_after_fault)

    def test_F2_partial_page_bytes_live_in_the_raised_exception(self) -> None:
        """NIT rule f: the SendError raised by HttpsSender keeps its frame, whose locals hold
        the last piece of the dropped body (chunk, chunk_bytes)."""
        ft = FakeTime()
        data = b"HTTP/1.1 200 OK\r\nContent-Length: 96\r\n\r\n" + MARK.encode() * 12
        r = sender_call(Raw(data, ft), ft, max_body=10, deadline=30.0)
        self.assertIsInstance(r, T.SendBodyTooLarge)
        tb, hits = r.__traceback__, []
        while tb is not None:
            if tb.tb_frame.f_code.co_name == "__call__":
                hits += [k for k, v in tb.tb_frame.f_locals.items()
                         if isinstance(v, (bytes, bytearray)) and MARK.encode() in v]
            tb = tb.tb_next
        self.assertEqual(hits, [])


# --- TLS on 127.0.0.1 only ---------------------------------------------------------------

def _guarded_net(port):
    """Patches that let exactly one connection through: alpha.example:443 -> 127.0.0.1:port."""
    seen = []

    def getaddrinfo(host, port_arg, *a, **k):
        seen.append((host, port_arg))
        if (host, port_arg) != ("alpha.example", 443):
            raise Tripped("getaddrinfo " + repr((host, port_arg)))
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", port))]

    def connect(self, addr):
        if not (isinstance(addr, tuple) and addr[:2] == ("127.0.0.1", port)):
            raise Tripped("connect " + repr(addr))
        return _socket.socket.connect(self, addr)

    return seen, connect, getaddrinfo


@unittest.skipUnless(shutil.which("openssl"), "openssl command not found")
class TestTlsCutOnLengthlessBody(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp()
        cls.key = os.path.join(cls.dir, "k.pem")
        cls.crt = os.path.join(cls.dir, "c.pem")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", cls.key,
                        "-out", cls.crt, "-days", "1", "-subj", "/CN=alpha.example",
                        "-addext", "subjectAltName=DNS:alpha.example"], check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.dir, ignore_errors=True)

    def _serve(self, payload):
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        sctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        sctx.load_cert_chain(self.crt, self.key)

        def run():
            try:
                c, _ = srv.accept()
                s = sctx.wrap_socket(c, server_side=True)
                buf = b""
                while b"\r\n\r\n" not in buf:
                    buf += s.recv(4096)
                s.sendall(payload)
                socket.socket(fileno=s.detach()).close()  # TCP close, no TLS close_notify: a cut
            finally:
                srv.close()
        t = threading.Thread(target=run, daemon=True)
        t.start()
        return srv.getsockname()[1], t

    def test_F3_tls_cut_on_lengthless_body_returns_the_partial_page(self) -> None:
        """GAP rule f: a TLS connection cut without close_notify on a body with no
        Content-Length and no chunking is read as a clean end (ssl suppress_ragged_eofs=True
        inside http.client); the partial page comes back as status 200."""
        port, t = self._serve(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + MARK.encode())
        seen, connect, gai = _guarded_net(port)
        orig_ctx = ssl.create_default_context

        def ctx():
            c = orig_ctx()
            c.load_verify_locations(self.crt)
            return c
        try:
            with mock.patch.object(socket, "getaddrinfo", gai), \
                 mock.patch.object(socket.socket, "connect", connect), \
                 mock.patch.object(ssl, "create_default_context", ctx):
                try:
                    r = T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 5.0, 1 << 20, 30.0)
                except T.SendError as e:
                    r = e
        finally:
            t.join(5)
            install_tripwire()
        self.assertEqual(seen, [("alpha.example", 443)])
        self.assertIsInstance(r, T.SendConnectionError)


if __name__ == "__main__":
    unittest.main()
