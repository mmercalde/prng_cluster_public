#!/usr/bin/env python3
"""s565a attack tests on the fetch transport's round 3 (Gemini g913a).

Local only. Every socket primitive is tripwired at import. Tests patch in stub resolvers
and allow connects to 127.0.0.1 only. No real name lookup. Names are `.example`.

Run:  python3 tests/test_scraper_fetch_transport_attack_s565a.py   (finds
      utils/scraper_fetch_transport.py above this file, or set FT_TRANSPORT_PATH; the runner
      tests need the tests/ folder beside utils/). Shipped by s570a from the attack's
      tests_s565a.py (owner 2026-12-22 5:21 PM); only this docstring changed.

Strict expected failures mark real faults. Plain tests pin round-3 guards that no
shipped suite pins, or check the runner's honesty.
"""
from __future__ import annotations

import _socket
import contextlib
from datetime import datetime, timedelta, timezone
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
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


MODULE_PATH = _find_module()
REPO = MODULE_PATH.parents[1]
_spec = importlib.util.spec_from_file_location("_ft_s565a_under_test", MODULE_PATH)
T = importlib.util.module_from_spec(_spec)
sys.modules["_ft_s565a_under_test"] = T
_spec.loader.exec_module(T)

_REAL_CONNECT = _socket.socket.connect


class Tripped(BaseException):
    pass


def _trip(*_a, **_k):
    raise Tripped("s565a network tripwire")


def install_tripwire() -> None:
    socket.socket.connect = _trip
    socket.socket.connect_ex = _trip
    socket.create_connection = _trip
    socket.getaddrinfo = _trip
    socket.gethostbyname = _trip


install_tripwire()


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


def settings(pages, **over):
    base = dict(
        user_agent="PlainFetcher/1.0", per_host_gap_seconds=5, run_request_cap=20,
        host_request_cap=10, timeout_seconds=10.0, max_retries=2,
        backoff_start_seconds=5.0, backoff_ceiling_seconds=60.0,
        retry_after_limit_seconds=120.0, allowed_pages=pages,
        max_body_bytes=1 << 20, request_deadline_seconds=30.0,
        crawl_delay_limit_seconds=60.0,
    )
    base.update(over)
    return T.FetchSettings(**base)


LOCAL_ADDR = [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", 443))]


class _FakeTime:
    """Stands in for the module's `time` so the lookup clock can be moved by the stub."""

    def __init__(self, now: float) -> None:
        self.now = now

    def monotonic(self) -> float:
        return self.now


class _ThreadingWithEvent:
    """Stands in for the module's `threading`: only Event is replaced."""

    def __init__(self, event_cls) -> None:
        self.Event = event_cls

    def __getattr__(self, name):
        return getattr(threading, name)


def _observe_lookup(call):
    """Run call() with a held resolver and note how far each send got. No socket is made.

    The resolver answers only when the module has begun an ordinary wait for it. For a
    timeout Python cannot wait for, it stays held, so CPython itself must judge the
    timeout: no sleep, and no race between the lookup and the wait."""
    seen = types.SimpleNamespace(lookups=0, wait_timeouts=[], wait_errors=[], connect_steps=0, result=None)
    releases: list[threading.Event] = []

    class WatchedEvent(threading.Event):
        def __init__(self) -> None:
            super().__init__()
            self.release = threading.Event()
            releases.append(self.release)

        def wait(self, timeout=None):
            seen.wait_timeouts.append(timeout)
            if timeout is None or timeout <= threading.TIMEOUT_MAX:
                self.release.set()
            try:
                return super().wait(timeout)
            except BaseException as exc:
                seen.wait_errors.append(type(exc))
                raise

    def held_resolver(*_a, **_k):
        seen.lookups += 1
        releases[-1].wait(10.0)
        return LOCAL_ADDR

    def connect_step(*_a, **_k):
        seen.connect_steps += 1
        raise OSError("stub: the connect step was entered")

    before = set(threading.enumerate())
    try:
        with mock.patch.object(T, "threading", _ThreadingWithEvent(WatchedEvent)), \
             mock.patch.object(socket, "getaddrinfo", held_resolver), \
             mock.patch.object(T, "_connect_with_timeout", connect_step):
            try:
                seen.result = call()
            except (T.SendError, T.FetchError) as exc:
                seen.result = exc
            finally:
                for release in releases:
                    release.set()
                for thread in set(threading.enumerate()) - before:
                    thread.join(5.0)
    finally:
        install_tripwire()
    return seen


def _send_with_deadline(deadline: float):
    return lambda: T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 2.0, 1 << 20, deadline)


# =======================================================================================
# G1: guards inside _resolve_with_deadline that no shipped suite pins
# =======================================================================================

class TestG1LookupGuards(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        if self._testMethodName.startswith("test_huge_but_valid_deadline_"):
            # Beta R2 Q6: prove here that both F2 tests reach the point they watch. A failure
            # in setUp is a real red; inside an expected-failure body it would be swallowed.
            self.assertGreater(1e10, threading.TIMEOUT_MAX, "1e10 s is no overflow here: F2 cannot be watched")
            control = _observe_lookup(_send_with_deadline(30.0))
            self.assertEqual((control.lookups, control.wait_errors, control.connect_steps), (1, [], 1),
                             "positive control: a 30 s deadline did not reach the connect step")
            settings((T.AllowedPage("alpha.example", "/p"),), request_deadline_seconds=1e10)
            self._f2 = _observe_lookup(_send_with_deadline(1e10))
            self.assertEqual((self._f2.lookups, len(self._f2.wait_timeouts)), (1, 1),
                             "at 1e10 s the timed wait for the lookup was never entered")

    def tearDown(self) -> None:
        install_tripwire()

    def test_result_arriving_at_the_deadline_starts_no_connection(self):
        """The check after the wait (`elapsed >= request_deadline_seconds`) stops a lookup
        that finishes inside the wait but at or past the deadline. Removing only that
        check (hand mutant v7) passes every shipped suite. Here the stub moves the
        module's clock to the deadline and returns at once."""
        fake = _FakeTime(100.0)

        def stub(host, port, *a, **k):
            fake.now = 101.0  # start 100.0 + deadline 1.0: exactly spent
            return LOCAL_ADDR

        with mock.patch.object(T, "time", fake), mock.patch.object(socket, "getaddrinfo", stub):
            with self.assertRaises(T.SendDeadlineExceeded):
                T._resolve_with_deadline("alpha.example", 443, start_mono=100.0, request_deadline_seconds=1.0)

    def test_lookup_wait_is_never_longer_than_the_time_left(self):
        """Clock-free: the timeout handed to the wait is above 0 and at most the deadline.
        The order checks in main and s553a see a wait with no bound, but not a bound that is
        only some seconds too long; their old one-second limit did."""
        o = _observe_lookup(_send_with_deadline(30.0))
        self.assertEqual(len(o.wait_timeouts), 1)
        self.assertIsNotNone(o.wait_timeouts[0])
        self.assertGreater(o.wait_timeouts[0], 0)
        self.assertLessEqual(o.wait_timeouts[0], 30.0)

    def test_spent_deadline_starts_no_lookup_and_no_thread(self):
        """With no time left on entry, no lookup is started. Removing only the entry check
        (hand mutant v8) passes every shipped suite, but then a lookup (a real DNS query in
        production) is started with no time left."""
        calls = []

        def stub(host, port, *a, **k):
            calls.append(host)
            return LOCAL_ADDR

        before = set(threading.enumerate())
        with mock.patch.object(socket, "getaddrinfo", stub):
            with self.assertRaises(T.SendDeadlineExceeded):
                T._resolve_with_deadline("alpha.example", 443, start_mono=time.monotonic() - 5.0,
                                         request_deadline_seconds=1.0)
        time.sleep(0.05)
        self.assertEqual(calls, [])
        self.assertEqual([t for t in threading.enumerate() if t not in before], [])

    def test_late_result_starts_no_connection_and_its_thread_ends(self):
        """A lookup that returns after the bound: SendDeadlineExceeded by the bound, no
        connect when the late result arrives, and the thread ends with the resolver."""
        connects = []
        done = threading.Event()

        def late(host, port, *a, **k):
            time.sleep(0.6)
            done.set()
            return LOCAL_ADDR

        def connect(self_sock, addr):
            connects.append(addr)
            raise OSError("stub refused")

        before = set(threading.enumerate())
        with mock.patch.object(socket, "getaddrinfo", late), mock.patch.object(socket.socket, "connect", connect):
            t0 = time.monotonic()
            with self.assertRaises(T.SendDeadlineExceeded):
                r = T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 2.0, 1 << 20, 0.2)
                raise AssertionError(r)
            self.assertLess(time.monotonic() - t0, 0.5)
            self.assertTrue(done.wait(2.0))
            time.sleep(0.1)
        self.assertEqual(connects, [])
        self.assertEqual([t for t in threading.enumerate() if t not in before], [])

    def test_hanging_lookups_hold_one_thread_each_until_the_resolver_returns(self):
        """Characterization (stated limit, not a fault): each request whose lookup is cut
        off leaves one daemon thread waiting on the resolver. They end when it returns."""
        release = threading.Event()
        self.addCleanup(release.set)

        def hang(host, port, *a, **k):
            release.wait(5.0)
            return LOCAL_ADDR

        before = set(threading.enumerate())
        with mock.patch.object(socket, "getaddrinfo", hang):
            for _ in range(10):
                with self.assertRaises(T.SendDeadlineExceeded):
                    T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 2.0, 1 << 20, 0.02)
            self.assertEqual(len([t for t in threading.enumerate() if t not in before]), 10)
            release.set()
            time.sleep(0.2)
        self.assertEqual([t for t in threading.enumerate() if t not in before], [])

    @unittest.expectedFailure
    def test_huge_but_valid_deadline_still_connects(self):
        """FAULT (new in round 3, narrow): request_deadline_seconds above
        threading.TIMEOUT_MAX (about 9.2e9 s) passes the settings check, but
        Event.wait(timeout=...) raises OverflowError. HttpsSender maps it to
        SendConnectionError and never connects. Round 2 connected. setUp proves arrival."""
        self.assertEqual(self._f2.connect_steps, 1)

    def test_huge_but_valid_deadline_pin_three_failed_attempts(self):
        """Pin F2's exact current behavior: at 1e10 the wait raises OverflowError and nothing
        else, the connect step is not entered, HttpsSender fails with SendConnectionError,
        and FetchRun makes three failed page attempts before FetchError(CONNECTION_ERROR)."""
        self.assertEqual(self._f2.wait_errors, [OverflowError])
        self.assertEqual(self._f2.connect_steps, 0)
        self.assertIsInstance(self._f2.result, T.SendConnectionError)
        self.assertEqual(self._f2.result.args, ())
        self.assertIsNone(self._f2.result.__cause__)
        self.assertIsNone(self._f2.result.__context__)

        page = T.AllowedPage("alpha.example", "/p")
        cfg = settings((page,), request_deadline_seconds=1e10, max_retries=2)
        real_sender = T.HttpsSender()
        clock = Clock()
        records = []
        sleeps = []

        def send_fn(host, path, ua, timeout, max_body, deadline):
            if path == "/robots.txt":
                return T.SendResponse(status=200, headers=(), body=b"User-agent: *\nAllow: /\n", reason="r")
            return real_sender(host, path, ua, timeout, max_body, deadline)

        def sleep_fn(s):
            sleeps.append(s)
            clock.advance(s)

        run = T.open_fetch_run(cfg, send=send_fn, clock=clock, sleep=sleep_fn, record=records.append)
        o = _observe_lookup(lambda: run.fetch(page))
        self.assertIsInstance(o.result, T.FetchError)
        self.assertEqual(o.result.code, T.CONNECTION_ERROR)
        self.assertEqual(o.result.args, (T.CONNECTION_ERROR,))
        self.assertEqual((o.lookups, o.wait_errors, o.connect_steps), (3, [OverflowError] * 3, 0))
        self.assertEqual(sleeps, [5.0, 5.0, 10.0])
        page_records = [r for r in records if r.kind == T.KIND_PAGE]
        self.assertEqual(
            [(r.attempt, r.status, r.failure_code, r.byte_count) for r in page_records],
            [
                (1, None, T.CONNECTION_ERROR, 0),
                (2, None, T.CONNECTION_ERROR, 0),
                (3, None, T.CONNECTION_ERROR, 0),
            ],
        )


# Runs the F2 pair on the module copy named by FT_TRANSPORT_PATH and prints one JSON line.
_F2_CHILD = """
import errno, importlib.util, json, socket, sys, unittest
spec = importlib.util.spec_from_file_location("_f2_child", sys.argv[1])
A = importlib.util.module_from_spec(spec)
sys.modules["_f2_child"] = A
spec.loader.exec_module(A)
if sys.argv[2] == "refused":
    class Refused(socket.socket):
        def __init__(self, *a, **k):
            raise PermissionError(errno.EPERM, "Operation not permitted")
    socket.socket = Refused
out = {}
for key, name in (("xfail", "test_huge_but_valid_deadline_still_connects"),
                  ("pin", "test_huge_but_valid_deadline_pin_three_failed_attempts")):
    r = unittest.TestResult()
    A.TestG1LookupGuards(name).run(r)
    bad = r.failures + r.errors
    if bad:
        state = "red in setUp" if ", in setUp" in bad[0][1] else "red"
    elif r.unexpectedSuccesses:
        state = "unexpected success"
    elif r.expectedFailures:
        state = "expected failure"
    else:
        state = "skipped" if r.skipped else "pass"
    out[key] = state
print(json.dumps(out))
"""


class TestF2PairOnChangedCopies(unittest.TestCase):
    """Beta R2 Q6: the F2 pair must go red when F2 is gone, or when it cannot get there."""

    WAIT = "lookup_done.wait(timeout=remaining_lookup)"
    LOOKUP = "    getaddrinfo_fn = socket.getaddrinfo\n"
    PRESENT = {"xfail": "expected failure", "pin": "pass"}
    GONE = {"xfail": "unexpected success", "pin": "red"}
    NOT_REACHED = {"xfail": "red in setUp", "pin": "red in setUp"}
    COPIES = (
        ("as submitted", WAIT, WAIT, PRESENT),
        ("wait capped at 5 s", WAIT, "lookup_done.wait(timeout=min(remaining_lookup, 5.0))", GONE),
        ("wait capped at TIMEOUT_MAX", WAIT,
         "lookup_done.wait(timeout=min(remaining_lookup, threading.TIMEOUT_MAX))", GONE),
        ("OSError before every lookup", LOOKUP, "    raise OSError('other fault')\n" + LOOKUP, NOT_REACHED),
        ("OSError before the lookup, huge deadline only", LOOKUP,
         "    if request_deadline_seconds > 1e9:\n        raise OSError('other fault')\n" + LOOKUP, NOT_REACHED),
    )

    def test_the_pair_tells_f2_from_no_f2_and_from_other_faults(self):
        src = MODULE_PATH.read_text(encoding="utf-8")
        for name, old, new, want in self.COPIES:
            self.assertEqual(src.count(old), 1, name)
            d = Path(tempfile.mkdtemp(prefix="s565a_f2_", dir=os.environ.get("S565A_TMP")))
            self.addCleanup(shutil.rmtree, d, True)
            (d / "utils").mkdir()
            copy = d / "utils" / "scraper_fetch_transport.py"
            copy.write_text(src.replace(old, new), encoding="utf-8")
            for sockets in ("allowed", "refused"):
                with self.subTest(copy=name, sockets=sockets):
                    r = subprocess.run(
                        [sys.executable, "-c", _F2_CHILD, str(Path(__file__).resolve()), sockets],
                        capture_output=True, text=True, timeout=60, cwd=d,
                        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", FT_TRANSPORT_PATH=str(copy)))
                    self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertEqual(json.loads(r.stdout), want)


# =======================================================================================
# G2: listed paths
# =======================================================================================

def _run_path(path):
    sends, recs = [], []

    def send(host, p, *a):
        sends.append(p)
        if p == "/robots.txt":
            return T.SendResponse(status=200, headers=(), body=b"User-agent: *\nDisallow: /private\n", reason="r")
        return T.SendResponse(status=200, headers=(), body=b"ok", reason="r")

    c = Clock()
    page = T.AllowedPage("alpha.example", path)
    try:
        run = T.open_fetch_run(settings((page,)), send=send, clock=c, sleep=c.advance, record=recs.append)
    except T.FetchConfigError as e:
        return ("REFUSED", e.args, e.__cause__, e.__context__, sends, recs)
    try:
        run.fetch(page)
        return ("OK", sends)
    except T.FetchError as e:
        return ("CODED", e.code, sends)


class TestG2Paths(unittest.TestCase):
    REFUSED = ("//[x/", "//[", "//x]", "//[::1]/", "//a/b", "//", "/%2f[x/", "/%2Ffoo", "/%2Fprivate",
               "/%2F%2F[x/", "/a\x00b", "/a b", "/%5B", "/%00", "/%E2%82%AC", "/%3A//x")
    UNCHANGED_OK = ("/ok", "/a//[x/", "/[x/", "/%", "/%zz", "/a?b=//[x", "/a:b", "/http://x/")

    def test_neighbours_are_refused_with_the_fixed_code_and_nothing_sent(self):
        for path in self.REFUSED:
            with self.subTest(path=path):
                out = _run_path(path)
                self.assertEqual(out, ("REFUSED", (T.INVALID_PATH,), None, None, [], []))

    def test_neighbours_that_round_2_fetched_still_fetch(self):
        for path in self.UNCHANGED_OK:
            with self.subTest(path=path):
                self.assertEqual(_run_path(path), ("OK", ["/robots.txt", path]))

    def test_random_paths_never_escape_uncoded(self):
        """2,000 random paths over the characters that matter to urlsplit/unquote. Round 2
        let about 3 % escape as ValueError; round 3 must let none escape."""
        rng = random.Random(565)
        alpha = list("/[]%2fFx:?5BDa@#.") + ["%2F", "%5B", "%5D", "%3A", "%25", "%2f"]
        for _ in range(2000):
            path = "/" + "".join(rng.choice(alpha) for _ in range(rng.randint(0, 8)))
            try:
                _run_path(path)
            except BaseException as e:  # noqa: BLE001
                self.fail(f"{path!r} escaped uncoded: {e!r}")


# =======================================================================================
# G3: the runner (needs tests/ beside utils/)
# =======================================================================================

_SUITES = ("test_scraper_fetch_transport.py", "test_scraper_fetch_transport_attack_s536a.py",
           "test_scraper_fetch_transport_attack_s545a.py", "test_scraper_fetch_transport_attack_s553a.py",
           "test_scraper_fetch_transport_mutants.py")


@unittest.skipUnless(all((REPO / "tests" / f).is_file() for f in _SUITES), "round-3 tests/ not beside utils/")
class TestG3Runner(unittest.TestCase):
    def _copy_tree(self) -> Path:
        d = Path(tempfile.mkdtemp(prefix="s565a_g3_", dir=os.environ.get("S565A_TMP")))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "utils").mkdir()
        (d / "tests").mkdir()
        shutil.copy(MODULE_PATH, d / "utils" / "scraper_fetch_transport.py")
        for f in _SUITES:
            shutil.copy(REPO / "tests" / f, d / "tests" / f)
        return d

    def _runner(self, d: Path, *args: str, timeout: int = 300):
        return subprocess.run([sys.executable, str(d / "tests" / "test_scraper_fetch_transport_mutants.py"), *args],
                              capture_output=True, text=True, timeout=timeout, cwd=d,
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))

    def test_bad_pattern_syntax_error_and_noop_are_never_kills(self):
        d = self._copy_tree()
        p = d / "tests" / "test_scraper_fetch_transport_mutants.py"
        s = p.read_text()
        anchor = "\n)\n\n\ndef _load_test_module"
        self.assertEqual(s.count(anchor), 1)
        spec = importlib.util.spec_from_file_location("_s565a_runner_copy", p)
        runner_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner_mod)
        n = len(runner_mod.MUTANTS)
        extra = (
            '\n    ("s565a: no match", "transport", "    NOT IN THE MODULE\\n", "    x = 1\\n"),'
            '\n    ("s565a: syntax error", "transport", "            context = ssl.create_default_context()\\n",'
            ' "            context = = ssl\\n"),'
            '\n    ("s565a: no-op", "transport", "            context = ssl.create_default_context()\\n",'
            ' "            context = ssl.create_default_context()\\n"),'
        )
        p.write_text(s.replace(anchor, extra + anchor))
        r = self._runner(d, "--mutants", str(n + 1), str(n + 3))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn(f"#{n + 1} s565a: no match: BAD_PATTERN", r.stdout)
        self.assertIn(f"#{n + 2} s565a: syntax error: SYNTAX_ERROR", r.stdout)
        self.assertIn(f"#{n + 3} s565a: no-op: SURVIVED", r.stdout)
        self.assertNotIn("killed", r.stdout)

    def test_a_broken_tripwire_in_one_suite_leaves_the_others_green(self):
        d = self._copy_tree()
        p = d / "tests" / "test_scraper_fetch_transport_attack_s545a.py"
        s = p.read_text()
        old = "    socket.getaddrinfo = _trip\n"
        self.assertEqual(s.count(old), 1)
        # Another raiser, not the suite's own _trip; still no real lookup is possible.
        p.write_text(s.replace(old, "    socket.getaddrinfo = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('x'))\n"))
        got = {}
        for label in ("main", "s536a", "s545a", "s553a"):
            r = self._runner(d, "--child-suite", label, "--mutant-id", "0", timeout=150)
            got[label] = (r.stdout.strip().splitlines() or [""])[-1]
        self.assertTrue(got["main"].startswith("PASS "), got)
        self.assertTrue(got["s536a"].startswith("PASS "), got)
        self.assertTrue(got["s553a"].startswith("PASS "), got)
        self.assertEqual(got["s545a"], "TRIPWIRE_LEAK socket.getaddrinfo mismatched for s545a")
        r = self._runner(d, "--clean-only")
        self.assertEqual(r.returncode, 1)
        self.assertIn("clean control (s545a): FAILED", r.stderr)

    def test_child_exit_code_must_match_status_line(self):
        d = self._copy_tree()
        p = d / "tests" / "test_scraper_fetch_transport_mutants.py"
        spec = importlib.util.spec_from_file_location("_s565a_runner_exit_check", p)
        runner_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner_mod)
        for rc, stdout in (
            (-9, "FAIL 1 SomeTest.test_name\n"),
            (0, "FAIL 1 SomeTest.test_name\n"),
            (-9, "PASS 26\n"),
            (1, "PASS 26\n"),
        ):
            with self.subTest(rc=rc, stdout=stdout.strip()):
                fake_proc = subprocess.CompletedProcess(
                    args=["python"],
                    returncode=rc,
                    stdout=stdout,
                    stderr="",
                )
                with mock.patch.object(runner_mod.subprocess, "run", return_value=fake_proc):
                    status, _count, _detail = runner_mod._invoke_child("main", 1, failfast=True)
                self.assertNotIn(status, ("FAIL", "PASS"))

    def test_error_in_test_is_not_a_kill_and_replays_clean(self):
        for exc_expr in ("OSError('unrelated fixture error')", "Tripped('network tripwire')"):
            with self.subTest(exc_expr=exc_expr):
                d = self._copy_tree()
                s536a_p = d / "tests" / "test_scraper_fetch_transport_attack_s536a.py"
                s536a_src = s536a_p.read_text()
                target_fn = "    def test_no_request_after_refused_location(self) -> None:\n"
                self.assertEqual(s536a_src.count(target_fn), 1)
                injected = (
                    target_fn
                    + '        if T.__name__ != "_scraper_fetch_transport_clean_control":\n'
                    + f"            raise {exc_expr}\n"
                )
                s536a_p.write_text(s536a_src.replace(target_fn, injected))

                p = d / "tests" / "test_scraper_fetch_transport_mutants.py"
                s = p.read_text()
                anchor = "\n)\n\n\ndef _load_test_module"
                self.assertEqual(s.count(anchor), 1)
                spec = importlib.util.spec_from_file_location("_s565a_runner_err_copy", p)
                runner_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(runner_mod)
                n = len(runner_mod.MUTANTS)
                extra = (
                    '\n    ("s565a: noop for error test", "transport",'
                    ' "            context = ssl.create_default_context()\\n",'
                    ' "            context = ssl.create_default_context()\\n"),'
                )
                s = s.replace(anchor, extra + anchor)
                s = s.replace(
                    '_SUITE_ORDER: tuple[str, ...] = ("main", "s536a", "s545a", "s553a")',
                    '_SUITE_ORDER: tuple[str, ...] = ("s536a",)',
                )
                p.write_text(s)

                rc_child = self._runner(d, "--child-suite", "s536a", "--mutant-id", str(n + 1), "--failfast")
                self.assertNotEqual(rc_child.returncode, 1, rc_child.stdout + rc_child.stderr)
                last_line = (rc_child.stdout.strip().splitlines() or [""])[-1]
                self.assertTrue(last_line.startswith("TEST_ERROR "), last_line)

                r = self._runner(d, "--mutants", str(n + 1), str(n + 1))
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn("PROBLEM", r.stdout)
                self.assertIn("TEST_ERROR", r.stdout)
                self.assertIn("clean_replay=PASS", r.stdout)
                self.assertNotIn("killed", r.stdout)

    def test_skips_and_count_or_xfail_mismatch_fail_clean_control(self):
        # 1) Hidden openssl causes skips -> UNAVAILABLE and clean control not green
        d = self._copy_tree()
        empty_bin = d / "empty_bin"
        empty_bin.mkdir()
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PATH=str(empty_bin))
        r_skip = subprocess.run(
            [sys.executable, str(d / "tests" / "test_scraper_fetch_transport_mutants.py"), "--clean-only"],
            capture_output=True,
            text=True,
            timeout=150,
            cwd=d,
            env=env,
        )
        self.assertEqual(r_skip.returncode, 1, r_skip.stdout + r_skip.stderr)
        self.assertNotIn("GREEN", r_skip.stdout)
        self.assertIn("UNAVAILABLE", r_skip.stdout + r_skip.stderr)

        # 2) Removed test in s536a (25 instead of 26) -> child does not PASS
        d_cnt = self._copy_tree()
        s536a_p = d_cnt / "tests" / "test_scraper_fetch_transport_attack_s536a.py"
        s536a_src = s536a_p.read_text()
        victim = "    def test_sleep_that_raises_sends_nothing_more_and_frees_lock(self) -> None:\n"
        self.assertEqual(s536a_src.count(victim), 1)
        s536a_p.write_text(s536a_src.replace(victim, "    def _disabled_sleep_test(self) -> None:\n"))
        r_cnt = self._runner(d_cnt, "--child-suite", "s536a", "--mutant-id", "0")
        self.assertNotEqual(r_cnt.returncode, 0, r_cnt.stdout + r_cnt.stderr)
        self.assertFalse((r_cnt.stdout.strip().splitlines() or [""])[-1].startswith("PASS "))

        # 3) Missing expected-failure identity in s553a (passes instead of xfail) -> child does not PASS
        d_xf = self._copy_tree()
        s553a_p = d_xf / "tests" / "test_scraper_fetch_transport_attack_s553a.py"
        s553a_src = s553a_p.read_text()
        old_n1 = (
            "    @unittest.expectedFailure\n"
            "    def test_NIT1_transfer_encoding_other_than_bare_chunked_returns_the_framing_as_the_page(self):\n"
        )
        self.assertEqual(s553a_src.count(old_n1), 1)
        new_n1 = (
            "    def test_NIT1_transfer_encoding_other_than_bare_chunked_returns_the_framing_as_the_page(self):\n"
            "        return\n"
        )
        s553a_p.write_text(s553a_src.replace(old_n1, new_n1))
        r_xf = self._runner(d_xf, "--child-suite", "s553a", "--mutant-id", "0")
        self.assertNotEqual(r_xf.returncode, 0, r_xf.stdout + r_xf.stderr)
        self.assertFalse((r_xf.stdout.strip().splitlines() or [""])[-1].startswith("PASS "))

    # --- Beta R2 Q5: a failure counts as a kill only when it is confirmed -------------------

    ANCHOR = "\n)\n\n\ndef _load_test_module"
    NOOP_ROW = (
        '\n    ("s565a: no-op", "transport", "            context = ssl.create_default_context()\\n",'
        ' "            context = ssl.create_default_context()\\n"),'
    )
    ORDER = '_SUITE_ORDER: tuple[str, ...] = ("main", "s536a", "s545a", "s553a")'
    ON_MUTANT = 'T.__name__ != "_scraper_fetch_transport_clean_control"'

    def _replace_once(self, path: Path, old: str, new: str) -> None:
        s = path.read_text(encoding="utf-8")
        self.assertEqual(s.count(old), 1, old)
        path.write_text(s.replace(old, new), encoding="utf-8")

    def _load_runner(self, d: Path, name: str):
        spec = importlib.util.spec_from_file_location(name, d / "tests" / "test_scraper_fetch_transport_mutants.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _one_suite_runner(self, suite: str, *, noop_row: bool) -> tuple[Path, int]:
        """A tree whose runner uses one suite. With noop_row, its last row changes nothing."""
        d = self._copy_tree()
        runner = d / "tests" / "test_scraper_fetch_transport_mutants.py"
        self._replace_once(runner, self.ORDER, f'_SUITE_ORDER: tuple[str, ...] = ("{suite}",)')
        if noop_row:
            self._replace_once(runner, self.ANCHOR, self.NOOP_ROW + self.ANCHOR)
        return d, len(self._load_runner(d, "_s565a_runner_one_suite").MUTANTS)

    def test_only_a_confirmed_failure_is_a_kill(self):
        """The rule by table, with scripted child answers: mutant, clean, mutant again."""
        mod = self._load_runner(REPO, "_s565a_runner_table")
        ok = ("PASS", 65, "")
        x, y, t = ("FAIL", 3, "C.test_x"), ("FAIL", 3, "C.test_y"), ("TIMEOUT", 0, "child timed out")
        err = ("TEST_ERROR", 3, "C.test_x")
        for row, answers, want in (
            (1, (x, ok, x), "killed (main:C.test_x)"),
            (1, (x, ok, ok), "PROBLEM"),
            (1, (x, ok, y), "PROBLEM"),
            (1, (x, x, x), "PROBLEM"),
            (1, (x, ok, t), "PROBLEM"),
            (1, (x, ok, err), "PROBLEM"),
            (1, (x, t, x), "PROBLEM"),
            (55, (x, ok, ok), "PROBLEM (main:UNCONFIRMED:C.test_x"),
            (55, (x, ok, x), "PROBLEM (declared equivalent but KILLED by main:C.test_x"),
        ):
            with self.subTest(row=row, answers=[a[0] + a[2] for a in answers]):
                script, calls = list(answers), []

                def fake_child(label, mutant_id, *, failfast):
                    if not failfast:  # the clean control before the rows
                        return ok
                    calls.append((label, mutant_id))
                    return script.pop(0)

                out = io.StringIO()
                with mock.patch.object(mod, "_invoke_child", fake_child), contextlib.redirect_stdout(out):
                    rc = mod.main(["--mutants", str(row), str(row)])
                line = out.getvalue().splitlines()[-1]
                self.assertIn(f": {want}", line)
                self.assertEqual(rc, 0 if want.startswith("killed") else 1)
                self.assertNotIn("SURVIVED", line)
                if not want.startswith("killed"):
                    self.assertNotIn(": killed", line)
                self.assertEqual(calls, [("main", row), ("main", 0), ("main", row)])

    def _planted_delay_run(self, suite: str, plants, *, once: bool = False) -> str:
        """Plant (anchor, indent, seconds) pauses that act only in mutant runs, then run a row
        that changes nothing. Returns the runner's output; rc must be 1."""
        d, n = self._one_suite_runner(suite, noop_row=True)
        test_file = d / "tests" / {"main": _SUITES[0], "s553a": _SUITES[3]}[suite]
        mark = d / "planted"
        for anchor, indent, seconds in plants:
            pad = " " * indent
            cond = self.ON_MUTANT + (f" and not os.path.exists({str(mark)!r})" if once else "")
            self._replace_once(test_file, anchor, (
                f"{pad}if {cond}:\n"
                f"{pad}    open({str(mark)!r}, 'a').close()\n"
                f"{pad}    time.sleep({seconds})\n{anchor}"
            ))
        r = self._runner(d, "--mutants", str(n), str(n))
        self.assertTrue(mark.exists(), "the planted delay was never reached: " + r.stdout + r.stderr)
        self.assertIn("clean control: GREEN", r.stdout, r.stderr)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertNotIn("killed", r.stdout)
        return r.stdout

    MAIN_ORDER = (
        "            # Order of events, not a clock: the sender gave up while the resolver was still held.\n", 12, 0.65)
    MAIN_TIMELY = ("            time.sleep(0.05)\n            return [(socket.AF_INET", 12, 1.2)
    MAIN_FAILING = ("                    if isinstance(_out, BaseException):\n", 20, 1.2)
    MAIN_NOTED = ("                    fr_lookups.append((host, port))\n", 20, 0.4)

    def test_a_delay_in_main_on_an_unchanged_transport_is_never_a_kill(self):
        """Beta's own example (the pause before the first assertion after the cut-off lookup,
        on every mutant run), the same pause once, and the other spots that read a clock."""
        for name, plant, once in (
            ("before the order check, every mutant run", self.MAIN_ORDER, False),
            ("before the order check, first mutant run only", self.MAIN_ORDER, True),
            ("timely resolver", self.MAIN_TIMELY, False),
            ("failing resolver", self.MAIN_FAILING, False),
            ("before the lookup is noted", self.MAIN_NOTED, False),
        ):
            with self.subTest(plant=name):
                self.assertIn("s565a: no-op: SURVIVED", self._planted_delay_run("main", (plant,), once=once))

    def test_a_delay_in_s553a_on_an_unchanged_transport_is_never_a_kill(self):
        """The same for s553a, all spots in one run: any one of them back on a clock is a red."""
        out = self._planted_delay_run("s553a", (
            self.MAIN_ORDER,
            ("            time.sleep(0.05)\n            return [(socket.AF_INET", 12, 1.2),
            ("                    lookup_calls.append((host, port))\n", 20, 0.4),
            ("        # Order of events, not a clock: the call ended while the 5 s drip was still running.\n", 8, 0.8),
            ('        self.assertFalse(let_go.is_set(), "the call returned only after the server let go")\n', 8, 0.9),
        ))
        self.assertIn("s565a: no-op: SURVIVED", out)

    # --- Beta R2 Q5, last paragraph: which tests ran, not only how many --------------------

    BETA_VICTIM = "test_no_request_after_refused_location"

    def test_a_control_that_ran_other_tests_is_never_green(self):
        """Beta's own case first: a real test swapped for an empty one of another name, so the
        count stays 26. Then one removed, one added, two swapped, and a test moved to another
        class. Every one must be red and must name the tests."""
        name = "    def {}(self) -> None:\n"
        empty = name + "        pass\n\n"
        one, two = self.BETA_VICTIM, "test_sleep_that_raises_sends_nothing_more_and_frees_lock"
        end = "\n\nif __name__ == \"__main__\":\n"
        for case, edits, missing, extra in (
            ("Beta's swap", [(name.format(one), empty.format("test_empty_a") + name.format("_off_a"))],
             [one], ["test_empty_a"]),
            ("one removed", [(name.format(one), name.format("_off_a"))], [one], []),
            ("one added", [(name.format(one), empty.format("test_empty_a") + name.format(one))],
             [], ["test_empty_a"]),
            ("two swapped", [(name.format(one), empty.format("test_empty_a") + name.format("_off_a")),
                             (name.format(two), empty.format("test_empty_b") + name.format("_off_b"))],
             [one, two], ["test_empty_a", "test_empty_b"]),
            ("moved to another class", [
                (name.format(one), name.format("_off_a")),
                (end, "\n\nclass TestElsewhere(unittest.TestCase):\n" + empty.format(one) + end)],
             [one], [one]),
        ):
            with self.subTest(case=case):
                d, _n = self._one_suite_runner("s536a", noop_row=False)
                for old, new in edits:
                    self._replace_once(d / "tests" / _SUITES[1], old, new)
                r = self._runner(d, "--clean-only")
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertNotIn("GREEN", r.stdout)
                m = re.search(r"first=NAME_MISMATCH:missing=(\S+) extra=(\S+)\)", r.stderr)
                self.assertIsNotNone(m, r.stderr)
                got = [[] if g == "none" else [x.split(".")[1] for x in g.split(",")] for g in m.groups()]
                self.assertEqual([sorted(g) for g in got], [sorted(missing), sorted(extra)])

    def test_the_pinned_names_agree_with_the_pinned_counts(self):
        mod = self._load_runner(REPO, "_s565a_runner_names")
        self.assertEqual(set(mod._EXPECTED_TEST_NAMES), set(mod._SUITE_ORDER))
        for label, names in mod._EXPECTED_TEST_NAMES.items():
            with self.subTest(suite=label):
                self.assertEqual(len(set(names)), len(names))
                self.assertEqual(len(names), mod._EXPECTED_EXECUTED[label])
                self.assertLessEqual(mod._EXPECTED_XFAIL_IDS[label], set(names))
                self.assertIsNone(mod._name_mismatch(label, names))
                self.assertIsNotNone(mod._name_mismatch(label, names[1:]))
                self.assertIsNotNone(mod._name_mismatch(label, names[1:] + names[1:2]))

    # --- the two A1 lines ------------------------------------------------------------------

    def test_row_55_is_a_problem_where_urlunsplit_keeps_an_empty_authority(self):
        """Row 55 is declared equivalent for Python 3.10.12. Later Pythons (3.11.17) keep
        '////a' in urlunsplit; with that rule imitated the row must be a PROBLEM, which only
        the '////a' entry of main's bad_paths shows."""
        d, _n = self._one_suite_runner("main", noop_row=False)
        self.assertIn("Python 3.10.12", self._load_runner(d, "_s565a_runner_row55")._DECLARED_EQUIVALENTS[55][1])
        self._replace_once(d / "utils" / "scraper_fetch_transport.py", "\n\ndef _robotparser_step1(", """

_old_urlunsplit = urllib.parse.urlunsplit


def _later_urlunsplit(parts):
    scheme, netloc, url, query, fragment = parts
    if scheme or netloc or url[:2] != "//":
        return _old_urlunsplit(parts)
    return "//" + url + ("?" + query if query else "") + ("#" + fragment if fragment else "")


urllib.parse.urlunsplit = _later_urlunsplit


def _robotparser_step1(""")
        r = self._runner(d, "--mutants", "55", "55")
        self.assertIn("clean control: GREEN", r.stdout, r.stderr)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("PROBLEM (declared equivalent but KILLED by main:", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
