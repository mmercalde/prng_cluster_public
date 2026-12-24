"""s579a: attack tests on fix round 4 (g915a) of utils/scraper_fetch_transport.py.

Run from the repository root with the package files in place:
    python docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py
FETCH_TRANSPORT_ROOT may name another tree. No network: the real http.client runs on an
in-memory socket and the main suite's tripwire stays installed.

Strict expected failures are real faults of round 4. Each has a passing test beside it that
pins what the module does today, so an expected failure cannot hide an unrelated error.
"""
from __future__ import annotations

import http.client
import importlib.util
import io
import os
from pathlib import Path
import ssl
import sys
import traceback
import unittest
from unittest import mock
import urllib.robotparser

ROOT = Path(os.environ.get("FETCH_TRANSPORT_ROOT") or Path(__file__).resolve().parents[3])
_spec = importlib.util.spec_from_file_location("_s579a_main", ROOT / "tests" / "test_scraper_fetch_transport.py")
M = importlib.util.module_from_spec(_spec)
sys.modules["_s579a_main"] = M
_spec.loader.exec_module(M)
T = M.T

HOST = "alpha.example"


def page(path):
    return T.AllowedPage(HOST, path)


def drive(paths, robots, wire=None):
    """Open a run and fetch paths[0] through the real HttpsSender and http.client.
    Returns (outcome, request targets on the wire for pages, strings the reader compared)."""
    wire = wire or {}
    targets, compared = [], []
    orig = urllib.robotparser.RuleLine.applies_to

    def spy(rule, filename):
        compared.append(filename)
        return orig(rule, filename)

    class Sock:
        def __init__(self):
            self.buf = bytearray()

        def sendall(self, data):
            self.buf.extend(data)

        def makefile(self, *_a, **_k):
            target = bytes(self.buf).split(b"\r\n", 1)[0].decode("ascii").split(" ")[1]
            if target == "/robots.txt":
                body = robots
                return io.BufferedReader(io.BytesIO(
                    b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body))
            targets.append(target)
            return io.BufferedReader(io.BytesIO(
                wire.get(target, b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")))

        def settimeout(self, _v):
            pass

        def close(self):
            pass

    class Conn(http.client.HTTPConnection):
        def __init__(self, host, port=None, timeout=None, context=None):
            super().__init__(host, port, timeout=timeout)

        def connect(self):
            self.sock = Sock()

    clock = M.FakeClock()
    with mock.patch.object(http.client, "HTTPSConnection", Conn), \
            mock.patch.object(urllib.robotparser.RuleLine, "applies_to", spy):
        try:
            run = T.open_fetch_run(
                M._settings(allowed_pages=tuple(page(p) for p in paths)),
                send=T.HttpsSender(), clock=clock, sleep=M.FakeSleep(clock), record=lambda r: None)
            run.fetch(page(paths[0]))
            outcome = "FETCHED"
        except (T.FetchError, T.FetchConfigError) as exc:
            outcome = exc.code
    return outcome, targets, compared


def refused_silently(case, path, others=()):
    called = []
    with case.assertRaises(T.FetchConfigError) as ctx:
        T.open_fetch_run(
            M._settings(allowed_pages=tuple(page(p) for p in (*others, path))),
            send=lambda *a: called.append("send"), clock=M.FakeClock(),
            sleep=lambda s: called.append("sleep"), record=lambda r: called.append("record"))
    case.assertEqual(ctx.exception.args, (T.INVALID_PATH,))
    case.assertIsNone(ctx.exception.__cause__)
    case.assertIsNone(ctx.exception.__context__)
    case.assertEqual(called, [])


# (listed path, the other path whose Allow line it borrows, Disallow prefix)
VANISH = (("/pri%09vate", "/private", "/pri"), ("/pri%0Avate", "/private", "/pri"),
          ("/pri%0avate", "/private", "/pri"), ("/pri%0Dvate", "/private", "/pri"),
          ("/d?key=1%0D%0A2", "/d?key=12", "/d"))
RESERVED = (("/q?x=a%2Bb", "/q?x=a+b", "/q"), ("/a%3Ab", "/a:b", "/a"),
            ("/a%40b", "/a@b", "/a"), ("/a%2Cb", "/a,b", "/a"), ("/a%5Bb", "/a[b", "/a"))
BADUTF8 = (("/doc%ff", "/doc%fe", "/doc"), ("/doc%c0%af", "/doc%fe%fe", "/doc"))


def robots_for(allow, disallow):
    lines = ["User-agent: *"] + ([f"Allow: {allow}"] if allow else []) + [f"Disallow: {disallow}", ""]
    return "\n".join(lines).encode()


class TestR1Refusals(unittest.TestCase):
    def test_all_eight_escapes_both_cases_first_page_and_later_target(self):
        for ch in "/?#&=;%\\":
            for esc in {"%%%02X" % ord(ch), "%%%02x" % ord(ch)}:
                for form in ("/a%sb", "/a?k=%sv", "/a%s", "/a%%20%s"):
                    with self.subTest(form=form, esc=esc):
                        refused_silently(self, form % esc)
                        refused_silently(self, form % esc, others=("/start",))

    def test_double_encoding_is_refused_at_every_depth(self):
        for p in ("/a%252Fb", "/a%25252Fb", "/a%2509b", "/a%25zz"):
            with self.subTest(p=p):
                refused_silently(self, p)

    def test_plain_paths_go_out_unchanged_and_are_the_string_compared(self):
        for p in ("/a", "/a/b.html", "/a-b_c~d", "/a%20b", "/a%C3%A9", "/a/../b", "/%00"):
            with self.subTest(p=p):
                out, wire, cmp_ = drive([p], robots_for(None, "/zzz"))
                self.assertEqual((out, wire), ("FETCHED", [p]))
                self.assertEqual(set(cmp_), {p})


class BorrowMixin:
    CASES = ()

    def test_pin_listed_path_borrows_the_other_paths_allow_line(self):
        for listed, other, dis in self.CASES:
            with self.subTest(listed=listed):
                out, wire, cmp_ = drive([listed], robots_for(other, dis))
                self.assertEqual((out, wire), ("FETCHED", [listed]))
                self.assertNotEqual(listed, other)
                # The same site rules without the Allow line refuse it: the Allow line did it.
                self.assertEqual(drive([listed], robots_for(None, dis))[0], T.ROBOTS_DISALLOWED)
                # Both targets give the reader one and the same string.
                self.assertEqual(set(cmp_), set(drive([other], robots_for(other, dis))[2]))

    def test_pin_same_through_a_listed_redirect_target(self):
        listed, other, dis = self.CASES[0]
        hop = {"/start": b"HTTP/1.1 302 F\r\nLocation: " + listed.encode() + b"\r\nContent-Length: 0\r\n\r\n"}
        out, wire, _ = drive(["/start", listed], robots_for(other, dis), hop)
        self.assertEqual((out, wire), ("FETCHED", ["/start", listed]))


class TestBreakVanishingEscapes(BorrowMixin, unittest.TestCase):
    """BREAK: %09, %0A, %0D decode to characters urllib.parse deletes before the compare."""
    CASES = VANISH


class TestGapReservedEscapes(BorrowMixin, unittest.TestCase):
    """GAP: reserved characters outside the eight compare equal to their plain form."""
    CASES = RESERVED


class TestGapInvalidUtf8(BorrowMixin, unittest.TestCase):
    """GAP: every escape that is not UTF-8 compares as the one replacement character."""
    CASES = BADUTF8


def _accepted(path):
    return T._is_valid_path(path)


def _xfail_refused(path):
    @unittest.expectedFailure
    def test(self):
        self.assertFalse(_accepted(path))
    return test


class TestShouldBeRefused(unittest.TestCase):
    """One strict expected failure per case. Refusal by the validator is the wanted result."""


for _group, _cases in (("BREAK_vanish", VANISH), ("GAP_reserved", RESERVED), ("GAP_utf8", BADUTF8)):
    for _i, (_p, _o, _d) in enumerate(_cases):
        setattr(TestShouldBeRefused, f"test_{_group}_{_i}", _xfail_refused(_p))


class TestR2NoTextInRefusals(unittest.TestCase):
    MARK = "S579AMARK"

    def assert_clean(self, fn, code):
        try:
            fn()
        except (T.FetchError, T.FetchConfigError) as exc:
            text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            self.assertEqual(exc.args, (code,))
            self.assertIsNone(exc.__cause__)
            self.assertIsNone(exc.__context__)
            self.assertNotIn(self.MARK, text)
            self.assertNotIn("During handling", text)
            self.assertNotIn("alpha.example", text)
        else:
            self.fail("no refusal")

    def one(self, script, code, paths=None, **kw):
        paths = paths or ("/" + self.MARK,)
        run, *_ = M._open(script, allowed_pages=tuple(page(p) for p in paths), **kw)
        self.assert_clean(lambda: run.fetch(page(paths[0])), code)
        return run

    def test_every_reachable_refusal(self):
        R, k, m = M._resp, T, self.MARK
        ok = R(200, b"User-agent: *\nAllow: /\n")
        rb = lambda s: R(200, s.encode())  # noqa: E731
        loc = lambda v: R(302, b"", headers=(("Location", v),))  # noqa: E731
        cases = (
            ("robots parse", [rb(f"User-agent: *\nDisallow: //[{m}]/\n")], k.ROBOTS_UNREADABLE),
            ("robots parse nfkc", [R(200, f"User-agent: *\nDisallow: //{m}\u2100x/\n".encode())], k.ROBOTS_UNREADABLE),
            ("robots utf8", [R(200, m.encode() + b"\xff")], k.ROBOTS_UNREADABLE),
            ("robots delay", [rb(f"User-agent: *\nCrawl-delay: {m}\nDisallow:\n")], k.ROBOTS_UNREADABLE),
            ("robots delay long", [rb("User-agent: *\nCrawl-delay: 9999\nDisallow:\n")], k.CRAWL_DELAY_TOO_LONG),
            ("robots 500", [R(500, m.encode())] * 3, k.ROBOTS_UNREADABLE),
            ("robots disallow", [rb("User-agent: *\nDisallow: /\n")], k.ROBOTS_DISALLOWED),
            ("bad status", [ok, R(404, m.encode())], k.BAD_STATUS),
            ("redirect unlisted", [ok, loc("https://" + m.lower() + ".example/")], k.REDIRECT_NOT_LISTED),
            ("redirect missing", [ok, R(302, m.encode())], k.BAD_REDIRECT),
            ("redirect loop", [ok, loc("/" + m)], k.REDIRECT_LOOP),
            ("retry-after", [ok, R(503, b"", headers=(("Retry-After", "9999"),))], k.RETRY_AFTER_TOO_LONG),
            ("timeout", [ok] + [T.SendTimeout(m)] * 3, k.TIMEOUT),
            ("raw timeout", [ok] + [TimeoutError(m)] * 3, k.TIMEOUT),
            ("connection", [ok] + [OSError(m)] * 3, k.CONNECTION_ERROR),
            ("tls", [ok, ssl.SSLError(m)], k.TLS_ERROR),
            ("too large", [ok, T.SendBodyTooLarge(m)], k.BODY_TOO_LARGE),
            ("deadline", [ok, T.SendDeadlineExceeded(m)], k.REQUEST_TOO_LONG),
            ("odd error", [ok, RuntimeError(m)], k.SEND_FAILED),
            ("not a response", [ok, m], k.SEND_FAILED),
        )
        for name, script, code in cases:
            with self.subTest(name):
                run = self.one(script, code)
                if code.startswith("ROBOTS") or code in (k.CRAWL_DELAY_TOO_LONG, k.RETRY_AFTER_TOO_LONG):
                    self.assert_clean(lambda: run.fetch(page("/" + m)), code)

    def test_caps_unlisted_and_broken_run(self):
        self.one([M._resp(404)], T.RUN_CAP_REACHED, run_request_cap=1)
        self.one([M._resp(404)], T.HOST_CAP_REACHED, host_request_cap=1)
        run, *_ = M._open([], allowed_pages=(page("/a"),))
        self.assert_clean(lambda: run.fetch(page("/" + self.MARK)), T.NOT_LISTED)
        clock = M.FakeClock()

        def bad_record(_r):
            raise OSError(self.MARK)
        run = T.open_fetch_run(M._settings(allowed_pages=(page("/a"),)), send=M.FakeSender([M._resp(404)]),
                               clock=clock, sleep=M.FakeSleep(clock), record=bad_record)
        self.assert_clean(lambda: run.fetch(page("/a")), T.RUN_BROKEN)
        self.assert_clean(lambda: run.fetch(page("/a")), T.RUN_BROKEN)

    def test_config_refusals(self):
        for p in ("//[" + self.MARK + "]/", "/" + self.MARK + "%2F", self.MARK):
            with self.subTest(p=p):
                self.assert_clean(lambda: M._open([], allowed_pages=(page(p),)), T.INVALID_PATH)
        self.assert_clean(lambda: M._open([], allowed_pages=(T.AllowedPage(self.MARK, "/"),)), T.INVALID_HOST)

    def test_sender_level_errors_carry_nothing(self):
        for exc, cls in ((TimeoutError(self.MARK), T.SendTimeout), (OSError(self.MARK), T.SendConnectionError),
                         (ssl.SSLError(self.MARK), T.SendTLSError)):
            class Conn(http.client.HTTPConnection):
                def __init__(self, host, port=None, timeout=None, context=None):
                    super().__init__(host, port, timeout=timeout)

                def connect(self, _e=exc):
                    raise _e
            with self.subTest(cls=cls.__name__), mock.patch.object(http.client, "HTTPSConnection", Conn):
                with self.assertRaises(cls) as ctx:
                    T.HttpsSender()(HOST, "/p", "PlainFetcher/1.0", 1.0, 100, 5.0)
                self.assertEqual(ctx.exception.args, ())
                self.assertIsNone(ctx.exception.__context__)
                self.assertNotIn(self.MARK, "".join(traceback.format_exception(
                    type(ctx.exception), ctx.exception, ctx.exception.__traceback__)))


if __name__ == "__main__":
    unittest.main()
