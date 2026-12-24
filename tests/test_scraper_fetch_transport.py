#!/usr/bin/env python3
"""Tests for utils/scraper_fetch_transport.py (G-POLITE and G-NO-NETWORK-TRIPS)."""
from __future__ import annotations

import _socket
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import importlib.util
import inspect
import io
import math
import os
from pathlib import Path
import random
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import traceback
import types
import unittest
from unittest import mock
import urllib.parse
import urllib.robotparser


_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = _REPO_ROOT / "utils" / "scraper_fetch_transport.py"


def _load_transport(module_name: str = "_scraper_fetch_transport_under_test"):
    spec = importlib.util.spec_from_file_location(module_name, _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load_transport()


class NetworkTripwireError(BaseException):
    """Raised whenever any code attempts a socket connect or DNS resolution."""


def _tripwire_connect(*args, **kwargs):
    raise NetworkTripwireError("G-NO-NETWORK-TRIPS: socket.socket.connect blocked")


def _tripwire_connect_ex(*args, **kwargs):
    raise NetworkTripwireError("G-NO-NETWORK-TRIPS: socket.socket.connect_ex blocked")


def _tripwire_create_connection(*args, **kwargs):
    raise NetworkTripwireError("G-NO-NETWORK-TRIPS: socket.create_connection blocked")


def _tripwire_getaddrinfo(*args, **kwargs):
    raise NetworkTripwireError("G-NO-NETWORK-TRIPS: socket.getaddrinfo blocked")


def _tripwire_gethostbyname(*args, **kwargs):
    raise NetworkTripwireError("G-NO-NETWORK-TRIPS: socket.gethostbyname blocked")


_REAL_CREATE_CONNECTION = socket.create_connection


def install_network_tripwire() -> None:
    socket.socket.connect = _tripwire_connect
    socket.socket.connect_ex = _tripwire_connect_ex
    socket.create_connection = _tripwire_create_connection
    socket.getaddrinfo = _tripwire_getaddrinfo
    socket.gethostbyname = _tripwire_gethostbyname


install_network_tripwire()


class FakeClock:
    """Monotonic + UTC clock moved explicitly by fake sleep or fake send duration."""

    def __init__(self, mono: float = 1000.0, utc: datetime | None = None) -> None:
        self._mono = float(mono)
        self._utc = utc or datetime(2026, 12, 22, 18, 0, 0, tzinfo=timezone.utc)

    def monotonic(self) -> float:
        return self._mono

    def utc_now(self) -> datetime:
        return self._utc

    def advance(self, seconds: float) -> None:
        self._mono += float(seconds)
        self._utc += timedelta(seconds=float(seconds))


class FakeSleep:
    """Records sleep durations and moves FakeClock forward."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        val = float(seconds)
        self.calls.append(val)
        self.clock.advance(val)


class FakeSender:
    """Scripted sender returning SendResponse or raising configured exceptions."""

    def __init__(self, script: list[object], clock: FakeClock | None = None) -> None:
        self._script = list(script)
        self._clock = clock
        self.calls: list[tuple[str, str, str, float]] = []
        self.full_calls: list[tuple[str, str, str, float, int, float]] = []

    def __call__(
        self,
        host: str,
        path: str,
        user_agent: str,
        timeout_seconds: float,
        max_body_bytes: int,
        request_deadline_seconds: float,
    ):
        self.calls.append((host, path, user_agent, timeout_seconds))
        self.full_calls.append(
            (
                host,
                path,
                user_agent,
                timeout_seconds,
                max_body_bytes,
                request_deadline_seconds,
            )
        )
        if not self._script:
            raise AssertionError(f"Unexpected send call: {host}{path}")
        item = self._script.pop(0)
        duration = 0.0
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], (int, float)):
            item, duration = item[0], float(item[1])
        if callable(item) and not isinstance(item, BaseException):
            item = item(
                host,
                path,
                user_agent,
                timeout_seconds,
                max_body_bytes,
                request_deadline_seconds,
            )
        if duration and self._clock is not None:
            self._clock.advance(duration)
        if isinstance(item, BaseException):
            raise item
        return item


def _resp(
    status: int = 200,
    body: bytes = b"ok",
    headers: tuple[tuple[str, str], ...] = (),
    reason: str = "OK",
):
    return T.SendResponse(status=status, headers=headers, body=body, reason=reason)


def _settings(**overrides):
    page_a1 = T.AllowedPage("alpha.example", "/draws?y=2026")
    page_a2 = T.AllowedPage("alpha.example", "/other")
    page_b1 = T.AllowedPage("beta.invalid", "/feed")
    defaults = {
        "user_agent": "PlainFetcher/1.0",
        "per_host_gap_seconds": 5,
        "run_request_cap": 20,
        "host_request_cap": 10,
        "timeout_seconds": 10.0,
        "max_retries": 2,
        "backoff_start_seconds": 5.0,
        "backoff_ceiling_seconds": 60.0,
        "retry_after_limit_seconds": 120.0,
        "allowed_pages": (page_a1, page_a2, page_b1),
        "max_body_bytes": 1024 * 1024,
        "request_deadline_seconds": 30.0,
        "crawl_delay_limit_seconds": 60.0,
    }
    defaults.update(overrides)
    return T.FetchSettings(**defaults)


def _open(script, **setting_overrides):
    clock = FakeClock()
    sleep = FakeSleep(clock)
    records: list = []
    sender = FakeSender(script, clock=clock)
    run = T.open_fetch_run(
        _settings(**setting_overrides),
        send=sender,
        clock=clock,
        sleep=sleep,
        record=records.append,
    )
    return run, sender, clock, sleep, records


class TestNetworkTripwire(unittest.TestCase):
    def test_01_tripwire_trips_on_all_socket_primitives(self) -> None:
        with self.assertRaises(NetworkTripwireError):
            socket.create_connection(("blocked.example", 443), timeout=1.0)
        with self.assertRaises(NetworkTripwireError):
            socket.getaddrinfo("blocked.example", 443)
        with self.assertRaises(NetworkTripwireError):
            socket.gethostbyname("blocked.example")
        sock = socket.socket()
        try:
            with self.assertRaises(NetworkTripwireError):
                sock.connect(("blocked.example", 443))
            with self.assertRaises(NetworkTripwireError):
                sock.connect_ex(("blocked.example", 443))
        finally:
            sock.close()

    def test_02_https_sender_hits_tripwire_without_mock(self) -> None:
        sender = T.HttpsSender()
        with self.assertRaises(NetworkTripwireError):
            sender("blocked.example", "/page", "PlainFetcher/1.0", 5.0, 65536, 15.0)


class TestRule1And2SettingsAndOpenFetchRun(unittest.TestCase):
    def test_settings_and_allowed_page_have_no_defaults_and_are_frozen(self) -> None:
        with self.assertRaises(TypeError):
            T.FetchSettings()
        with self.assertRaises(TypeError):
            T.AllowedPage("alpha.example")
        page = T.AllowedPage("alpha.example", "/p?x=1")
        with self.assertRaises(FrozenInstanceError):
            page.host = "other.example"
        cfg = _settings()
        with self.assertRaises(FrozenInstanceError):
            cfg.timeout_seconds = 1.0

    def test_missing_cap_or_timeout_fails_with_code_and_calls_nothing(self) -> None:
        for field_name in (
            "run_request_cap",
            "host_request_cap",
            "timeout_seconds",
            "max_body_bytes",
            "request_deadline_seconds",
        ):
            called = []
            clock = mock.MagicMock()
            clock.monotonic.side_effect = lambda: called.append("monotonic")
            clock.utc_now.side_effect = lambda: called.append("utc_now")
            with self.subTest(field=field_name):
                with self.assertRaises(T.FetchConfigError) as ctx:
                    T.open_fetch_run(
                        _settings(**{field_name: None}),
                        send=lambda *a: called.append("send"),
                        clock=clock,
                        sleep=lambda s: called.append("sleep"),
                        record=lambda r: called.append("record"),
                    )
                self.assertEqual(ctx.exception.code, T.CAP_OR_TIMEOUT_NOT_SET)
                self.assertEqual(ctx.exception.args, (T.CAP_OR_TIMEOUT_NOT_SET,))
                self.assertIsNone(ctx.exception.__cause__)
                self.assertIsNone(ctx.exception.__context__)
                self.assertEqual(called, [])

    def test_refuses_bool_nan_inf_wrong_types_and_bounds(self) -> None:
        bad_cases = [
            {"per_host_gap_seconds": True},
            {"per_host_gap_seconds": float("nan")},
            {"per_host_gap_seconds": float("inf")},
            {"per_host_gap_seconds": 4.99},
            {"per_host_gap_seconds": "5"},
            {"run_request_cap": True},
            {"run_request_cap": 0},
            {"run_request_cap": -1},
            {"run_request_cap": 2.0},
            {"host_request_cap": False},
            {"host_request_cap": 0},
            {"host_request_cap": -2},
            {"host_request_cap": 1.5},
            {"timeout_seconds": True},
            {"timeout_seconds": 0},
            {"timeout_seconds": -0.5},
            {"timeout_seconds": float("nan")},
            {"timeout_seconds": float("inf")},
            {"max_retries": True},
            {"max_retries": -1},
            {"max_retries": 3},
            {"max_retries": 1.0},
            {"backoff_start_seconds": False},
            {"backoff_start_seconds": -1},
            {"backoff_start_seconds": float("nan")},
            {"backoff_ceiling_seconds": float("inf")},
            {"backoff_start_seconds": 10, "backoff_ceiling_seconds": 9},
            {"retry_after_limit_seconds": True},
            {"retry_after_limit_seconds": -1},
            {"retry_after_limit_seconds": float("nan")},
            {"max_body_bytes": True},
            {"max_body_bytes": 0},
            {"max_body_bytes": -1},
            {"max_body_bytes": 10.5},
            {"request_deadline_seconds": True},
            {"request_deadline_seconds": 0},
            {"request_deadline_seconds": 0.0},
            {"request_deadline_seconds": -1.0},
            {"request_deadline_seconds": float("nan")},
            {"request_deadline_seconds": float("inf")},
            {"crawl_delay_limit_seconds": None},
            {"crawl_delay_limit_seconds": True},
            {"crawl_delay_limit_seconds": -1},
            {"crawl_delay_limit_seconds": float("nan")},
            {"crawl_delay_limit_seconds": float("inf")},
            {"crawl_delay_limit_seconds": "60"},
            {"allowed_pages": ()},
            {"allowed_pages": [T.AllowedPage("alpha.example", "/p")]},
            {"allowed_pages": ("not-a-page",)},
        ]
        for overrides in bad_cases:
            called = []
            with self.subTest(overrides=overrides):
                with self.assertRaises(T.FetchConfigError) as ctx:
                    T.open_fetch_run(
                        _settings(**overrides),
                        send=lambda *a: called.append("send"),
                        clock=FakeClock(),
                        sleep=lambda s: called.append("sleep"),
                        record=lambda r: called.append("record"),
                    )
                self.assertEqual(len(ctx.exception.args), 1)
                self.assertEqual(called, [])

    def test_refuses_invalid_hosts_paths_and_user_agents(self) -> None:
        bad_hosts = [
            "Alpha.example",
            "alpha.example:443",
            "user@alpha.example",
            "alpha.example.",
            ".alpha.example",
            "alpha..example",
            "127.0.0.1",
            "127.1",
            "127.0.1",
            "0177.0.0.1",
            "0177.1",
            "0x7f.0x0.0x0.0x1",
            "0x7f.0x1",
            "0x7f.1",
            "0x7f000001",
            "localhost",
            "intranet",
            "::1",
            "[::1]",
            "café.example",
            "bad_host.example",
            "",
        ]
        for host in bad_hosts:
            with self.subTest(host=host):
                with self.assertRaises(T.FetchConfigError):
                    T.open_fetch_run(
                        _settings(allowed_pages=(T.AllowedPage(host, "/p"),)),
                        send=lambda *a: None,
                        clock=FakeClock(),
                        sleep=lambda s: None,
                        record=lambda r: None,
                    )

        bad_paths = [
            "relative",
            "/a b",
            "/a#frag",
            "/a\nb",
            "/a\rb",
            "/a\tb",
            "/a\x00b",
            "/café",
            "",
        ]
        for path in bad_paths:
            with self.subTest(path=path):
                with self.assertRaises(T.FetchConfigError):
                    T.open_fetch_run(
                        _settings(allowed_pages=(T.AllowedPage("alpha.example", path),)),
                        send=lambda *a: None,
                        clock=FakeClock(),
                        sleep=lambda s: None,
                        record=lambda r: None,
                    )

        bad_agents = [
            "",
            "   ",
            "Agent#1",
            "Agent\r\nEvil: 1",
            "Agent\x00",
            "Agént/1.0",
            123,
        ]
        for agent in bad_agents:
            with self.subTest(agent=agent):
                with self.assertRaises(T.FetchConfigError):
                    T.open_fetch_run(
                        _settings(user_agent=agent),
                        send=lambda *a: None,
                        clock=FakeClock(),
                        sleep=lambda s: None,
                        record=lambda r: None,
                    )

    def test_valid_boundary_settings_accepted(self) -> None:
        run = T.open_fetch_run(
            _settings(
                user_agent="Plain Fetcher 1.0",
                per_host_gap_seconds=5,
                run_request_cap=1,
                host_request_cap=1,
                timeout_seconds=0.5,
                max_retries=0,
                backoff_start_seconds=5,
                backoff_ceiling_seconds=5,
                retry_after_limit_seconds=0,
                allowed_pages=(T.AllowedPage("alpha.example", "/draws?y=2026&s=mid"),),
            ),
            send=lambda *a: _resp(),
            clock=FakeClock(),
            sleep=lambda s: None,
            record=lambda r: None,
        )
        self.assertIsInstance(run, T.FetchRun)


class TestRule3And4OrderLockAndGap(unittest.TestCase):
    def test_not_listed_refused_before_closed_host_or_any_request(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/one")
        run, sender, _, sleep, records = _open(
            [_resp(403, b"no robots")],
            allowed_pages=(p1,),
        )
        with self.assertRaises(T.FetchError) as ctx1:
            run.fetch(p1)
        self.assertEqual(ctx1.exception.code, T.ROBOTS_UNREADABLE)
        self.assertEqual(len(sender.calls), 1)

        with self.assertRaises(T.FetchError) as ctx2:
            run.fetch(T.AllowedPage("alpha.example", "/unlisted"))
        self.assertEqual(ctx2.exception.code, T.NOT_LISTED)
        self.assertEqual(len(sender.calls), 1)
        self.assertEqual(sleep.calls, [])
        self.assertEqual(len(records), 1)

    def test_gap_measured_from_end_of_request_to_start_of_next_per_host(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        pb = T.AllowedPage("beta.invalid", "/pb")
        script = [
            (_resp(404, b""), 2.0),       # alpha /robots.txt ends at 1002.0
            (_resp(200, b"a1"), 1.0),     # sleeps 5.0 -> starts 1007.0, ends 1008.0
            (_resp(404, b""), 0.5),       # beta /robots.txt: 0 sleep -> starts 1008.0, ends 1008.5
            (_resp(200, b"b1"), 0.0),     # beta /pb: sleeps 5.0 -> starts 1013.5, ends 1013.5
            (_resp(200, b"a2"), 0.0),     # alpha /p2: last alpha end 1008.0 + 5 = 1013.0 <= 1013.5 -> 0 sleep!
        ]
        run, sender, clock, sleep, _ = _open(
            script,
            per_host_gap_seconds=5.0,
            allowed_pages=(p1, p2, pb),
        )
        r1 = run.fetch(p1)
        rb = run.fetch(pb)
        r2 = run.fetch(p2)
        self.assertEqual(r1.body, b"a1")
        self.assertEqual(rb.body, b"b1")
        self.assertEqual(r2.body, b"a2")
        self.assertEqual(sleep.calls, [5.0, 5.0])
        self.assertEqual(clock.monotonic(), 1013.5)
        self.assertEqual(len(sender.calls), 5)

    def test_single_run_lock_serializes_concurrent_fetch_calls(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        pb = T.AllowedPage("beta.invalid", "/pb")
        entered_first = threading.Event()
        release_first = threading.Event()
        events: list[str] = []

        def scripted_send(host, path, ua, timeout, max_body_bytes, request_deadline_seconds):
            if host == "alpha.example" and path == "/p1":
                events.append("alpha_start")
                entered_first.set()
                release_first.wait(timeout=2.0)
                events.append("alpha_end")
                return _resp(200, b"a")
            if host == "beta.invalid" and path == "/pb":
                events.append("beta_page")
                return _resp(200, b"b")
            return _resp(404, b"")

        clock = FakeClock()
        run = T.open_fetch_run(
            _settings(allowed_pages=(p1, pb)),
            send=scripted_send,
            clock=clock,
            sleep=FakeSleep(clock),
            record=lambda r: None,
        )

        results: dict[str, bytes] = {}
        t1 = threading.Thread(target=lambda: results.__setitem__("a", run.fetch(p1).body))
        t1.start()
        self.assertTrue(entered_first.wait(timeout=2.0))
        t2 = threading.Thread(target=lambda: results.__setitem__("b", run.fetch(pb).body))
        t2.start()
        time.sleep(0.05)
        self.assertNotIn("beta_page", events)
        release_first.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        self.assertEqual(results, {"a": b"a", "b": b"b"})
        self.assertLess(events.index("alpha_end"), events.index("beta_page"))


class TestRule5Caps(unittest.TestCase):
    def test_run_cap_exact_boundary_counts_robots_retries_and_redirects(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        p3 = T.AllowedPage("beta.invalid", "/p3")
        # 1: alpha robots (404)
        # 2: alpha p1 (503) -> retry
        # 3: alpha p1 (302 -> /p2)
        # 4: alpha p2 (200) -> last request under run_request_cap=4!
        # Next request (beta robots) hits RUN_CAP_REACHED with no send and no sleep.
        script = [
            _resp(404, b""),
            _resp(503, b"err"),
            _resp(302, b"", headers=(("Location", "https://alpha.example/p2"),)),
            _resp(200, b"done"),
        ]
        run, sender, _, sleep, _ = _open(
            script,
            run_request_cap=4,
            host_request_cap=10,
            allowed_pages=(p1, p2, p3),
        )
        res = run.fetch(p1)
        self.assertEqual(res.body, b"done")
        self.assertEqual(len(sender.calls), 4)
        sleep_count_before = len(sleep.calls)

        with self.assertRaises(T.FetchError) as ctx:
            run.fetch(p3)
        self.assertEqual(ctx.exception.code, T.RUN_CAP_REACHED)
        self.assertEqual(len(sender.calls), 4)
        self.assertEqual(len(sleep.calls), sleep_count_before)

    def test_host_cap_exact_boundary_blocks_host_while_other_host_works(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        pb = T.AllowedPage("beta.invalid", "/pb")
        # host_request_cap = 3:
        # alpha: 1=robots(404), 2=p1(timeout), 3=p1(200) -> succeeds on 3rd!
        # alpha p2 -> 4th would exceed host_request_cap=3 -> HOST_CAP_REACHED!
        # beta pb -> 1=robots(404), 2=pb(200) -> succeeds!
        script = [
            _resp(404, b""),
            T.SendTimeout(),
            _resp(200, b"ok1"),
            _resp(404, b""),
            _resp(200, b"okb"),
        ]
        run, sender, _, _, _ = _open(
            script,
            run_request_cap=10,
            host_request_cap=3,
            allowed_pages=(p1, p2, pb),
        )
        self.assertEqual(run.fetch(p1).body, b"ok1")
        with self.assertRaises(T.FetchError) as ctx:
            run.fetch(p2)
        self.assertEqual(ctx.exception.code, T.HOST_CAP_REACHED)
        self.assertEqual(len(sender.calls), 3)
        self.assertEqual(run.fetch(pb).body, b"okb")
        self.assertEqual(len(sender.calls), 5)

    def test_retries_and_redirects_count_even_when_cap_checked_later(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        # run_request_cap=3: robots(1) + p1(503, 2) + p1 retry(200, 3) -> cap full!
        run, sender, _, _, _ = _open(
            [_resp(404, b""), _resp(503, b""), _resp(200, b"ok")],
            run_request_cap=3,
            host_request_cap=10,
            allowed_pages=(p1, p2),
        )
        self.assertEqual(run.fetch(p1).body, b"ok")
        with self.assertRaises(T.FetchError) as ctx:
            run.fetch(p2)
        self.assertEqual(ctx.exception.code, T.RUN_CAP_REACHED)
        self.assertEqual(len(sender.calls), 3)

        # Redirect hop counts toward cap too: robots(1) + p1(302, 2) + p2(200, 3) -> cap full!
        run2, sender2, _, _, _ = _open(
            [
                _resp(404, b""),
                _resp(302, b"", headers=(("Location", "https://alpha.example/p2"),)),
                _resp(200, b"r"),
            ],
            run_request_cap=3,
            host_request_cap=10,
            allowed_pages=(p1, p2),
        )
        self.assertEqual(run2.fetch(p1).body, b"r")
        with self.assertRaises(T.FetchError) as ctx2:
            run2.fetch(p2)
        self.assertEqual(ctx2.exception.code, T.RUN_CAP_REACHED)
        self.assertEqual(len(sender2.calls), 3)


class TestRule6RetriesAndBackoff(unittest.TestCase):
    def test_owner_backoff_5_then_10_on_retryable_failures(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        script = [
            _resp(404, b""),
            T.SendTimeout(),
            T.SendConnectionError(),
            _resp(200, b"recovered"),
        ]
        run, sender, _, sleep, _ = _open(
            script,
            per_host_gap_seconds=5.0,
            max_retries=2,
            backoff_start_seconds=5.0,
            backoff_ceiling_seconds=60.0,
            allowed_pages=(p1,),
        )
        self.assertEqual(run.fetch(p1).body, b"recovered")
        self.assertEqual(len(sender.calls), 4)
        # waits: 5.0 after robots, 5.0 after 1st fail, 10.0 after 2nd fail
        self.assertEqual(sleep.calls, [5.0, 5.0, 10.0])

    def test_backoff_ceiling_reached(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        script = [
            _resp(404, b""),
            _resp(500, b""),
            _resp(599, b""),
            _resp(200, b"ok"),
        ]
        run, _, _, sleep, _ = _open(
            script,
            per_host_gap_seconds=5.0,
            max_retries=2,
            backoff_start_seconds=5.0,
            backoff_ceiling_seconds=8.0,
            allowed_pages=(p1,),
        )
        self.assertEqual(run.fetch(p1).body, b"ok")
        self.assertEqual(sleep.calls, [5.0, 5.0, 8.0])

    def test_no_retry_on_404_400_401_403_204_or_tls_error(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        for answer, expected_code in (
            (_resp(404, b"missing"), T.BAD_STATUS),
            (_resp(400, b"bad"), T.BAD_STATUS),
            (_resp(401, b"auth"), T.BAD_STATUS),
            (_resp(403, b"forbid"), T.BAD_STATUS),
            (_resp(204, b""), T.BAD_STATUS),
            (T.SendTLSError(), T.TLS_ERROR),
        ):
            with self.subTest(expected=expected_code, answer=answer):
                run, sender, _, _, _ = _open(
                    [_resp(404, b""), answer],
                    max_retries=2,
                    allowed_pages=(p1,),
                )
                with self.assertRaises(T.FetchError) as ctx:
                    run.fetch(p1)
                self.assertEqual(ctx.exception.code, expected_code)
                self.assertEqual(len(sender.calls), 2)

    def test_retry_budget_shared_across_redirect_hops_and_separate_for_robots(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        script = [
            _resp(503, b""),  # robots attempt 1
            _resp(200, b"User-agent: *\nAllow: /\n"),  # robots retry 1 succeeds
            _resp(502, b""),  # p1 attempt 1
            _resp(302, b"", headers=(("Location", "https://alpha.example/p2"),)),  # p1 retry 1
            _resp(429, b""),  # p2 attempt 1
            _resp(200, b"final"),  # p2 retry 2 succeeds!
        ]
        run, sender, _, sleep, _ = _open(
            script,
            max_retries=2,
            allowed_pages=(p1, p2),
        )
        res = run.fetch(p1)
        self.assertEqual(res.body, b"final")
        self.assertEqual(len(sender.calls), 6)
        # waits: robots retry=5, before p1 gap=5, p1 retry=5, before p2 gap=5, p2 retry(2nd page retry)=10
        self.assertEqual(sleep.calls, [5.0, 5.0, 5.0, 5.0, 10.0])

        # Exhausting shared budget across hops fails on 3rd retry attempt needed
        script_exhaust = [
            _resp(404, b""),
            _resp(503, b""),
            _resp(302, b"", headers=(("Location", "https://alpha.example/p2"),)),
            _resp(503, b""),
            _resp(503, b""),  # already used 2 retries total (1 on p1 + 1 on p2) -> no more!
        ]
        run2, sender2, _, _, _ = _open(
            script_exhaust,
            max_retries=2,
            allowed_pages=(p1, p2),
        )
        with self.assertRaises(T.FetchError) as ctx:
            run2.fetch(p1)
        self.assertEqual(ctx.exception.code, T.BAD_STATUS)
        self.assertEqual(len(sender2.calls), 5)


class TestRule7RetryAfter(unittest.TestCase):
    def test_retry_after_120_allowed_and_121_closes_host_even_with_no_retry_left(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        pb = T.AllowedPage("beta.invalid", "/pb")

        # 120 seconds accepted and honoured in full
        run_120, sender_120, _, sleep_120, _ = _open(
            [
                _resp(404, b""),
                _resp(429, b"", headers=(("Retry-After", "120"),)),
                _resp(200, b"after120"),
            ],
            max_retries=1,
            retry_after_limit_seconds=120.0,
            allowed_pages=(p1, p2, pb),
        )
        self.assertEqual(run_120.fetch(p1).body, b"after120")
        self.assertEqual(sleep_120.calls, [5.0, 120.0])
        self.assertEqual(len(sender_120.calls), 3)

        # 121 seconds closes host even with max_retries=0; next page refuses with 0 requests, beta still works
        run_121, sender_121, _, sleep_121, _ = _open(
            [
                _resp(404, b""),
                _resp(503, b"", headers=(("Retry-After", "121"),)),
                _resp(404, b""),
                _resp(200, b"beta_ok"),
            ],
            max_retries=0,
            retry_after_limit_seconds=120.0,
            allowed_pages=(p1, p2, pb),
        )
        with self.assertRaises(T.FetchError) as ctx1:
            run_121.fetch(p1)
        self.assertEqual(ctx1.exception.code, T.RETRY_AFTER_TOO_LONG)
        self.assertEqual(sleep_121.calls, [5.0])
        self.assertEqual(len(sender_121.calls), 2)

        with self.assertRaises(T.FetchError) as ctx2:
            run_121.fetch(p2)
        self.assertEqual(ctx2.exception.code, T.RETRY_AFTER_TOO_LONG)
        self.assertEqual(len(sender_121.calls), 2)

        self.assertEqual(run_121.fetch(pb).body, b"beta_ok")
        self.assertEqual(len(sender_121.calls), 4)

    def test_retry_after_http_date_limits_and_next_page_carryover(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        # Start 18:00:00Z; after 5s gap before p1 -> 18:00:05Z.
        # HTTP-date +120s = 18:02:05Z -> allowed and honoured onto next page even with max_retries=0!
        run, sender, clock, sleep, _ = _open(
            [
                _resp(404, b""),
                _resp(429, b"", headers=(("Retry-After", "Tue, 22 Dec 2026 18:02:05 GMT"),)),
                _resp(200, b"p2_ok"),
            ],
            max_retries=0,
            retry_after_limit_seconds=120.0,
            allowed_pages=(p1, p2),
        )
        with self.assertRaises(T.FetchError) as ctx:
            run.fetch(p1)
        self.assertEqual(ctx.exception.code, T.BAD_STATUS)
        self.assertEqual(sleep.calls, [5.0])

        # Advance 10s between calls; 110s remaining must be honoured before p2!
        clock.advance(10.0)
        self.assertEqual(run.fetch(p2).body, b"p2_ok")
        self.assertEqual(sleep.calls, [5.0, 110.0])
        self.assertEqual(len(sender.calls), 3)

        # HTTP-date +121s triggers RETRY_AFTER_TOO_LONG
        run2, _, _, _, _ = _open(
            [
                _resp(404, b""),
                _resp(503, b"", headers=(("Retry-After", "Tue, 22 Dec 2026 18:02:06 GMT"),)),
            ],
            max_retries=1,
            retry_after_limit_seconds=120.0,
            allowed_pages=(p1,),
        )
        with self.assertRaises(T.FetchError) as ctx2:
            run2.fetch(p1)
        self.assertEqual(ctx2.exception.code, T.RETRY_AFTER_TOO_LONG)

    def test_longest_of_backoff_gap_retry_after_and_malformed_ignored(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        # Attempt 1: 503 with malformed Retry-After -> backoff 5s (gap=5)
        # Attempt 2: 503 with Retry-After: 2 -> max(gap=5, backoff=10, Retry-After=2) = 10s
        run, _, _, sleep, _ = _open(
            [
                _resp(404, b""),
                _resp(503, b"", headers=(("Retry-After", "soon"),)),
                _resp(503, b"", headers=(("Retry-After", "2"),)),
                _resp(200, b"ok"),
            ],
            per_host_gap_seconds=5.0,
            max_retries=2,
            backoff_start_seconds=5.0,
            backoff_ceiling_seconds=60.0,
            allowed_pages=(p1,),
        )
        self.assertEqual(run.fetch(p1).body, b"ok")
        self.assertEqual(sleep.calls, [5.0, 5.0, 10.0])

        # Gap=12 > backoff=5 and Retry-After=3 -> sleeps 12s
        run_gap, _, _, sleep_gap, _ = _open(
            [
                _resp(404, b""),
                _resp(429, b"", headers=(("Retry-After", "3"),)),
                _resp(200, b"ok"),
            ],
            per_host_gap_seconds=12.0,
            max_retries=1,
            backoff_start_seconds=5.0,
            backoff_ceiling_seconds=60.0,
            allowed_pages=(p1,),
        )
        self.assertEqual(run_gap.fetch(p1).body, b"ok")
        self.assertEqual(sleep_gap.calls, [12.0, 12.0])


class TestRule8Robots(unittest.TestCase):
    def test_robots_read_once_404_and_410_allow_and_never_calls_read(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        pb = T.AllowedPage("beta.invalid", "/pb")
        script = [
            _resp(404, b""),
            _resp(200, b"a1"),
            _resp(200, b"a2"),
            _resp(410, b""),
            _resp(200, b"b1"),
        ]
        run, sender, _, _, _ = _open(script, allowed_pages=(p1, p2, pb))
        with mock.patch.object(
            urllib.robotparser.RobotFileParser,
            "read",
            side_effect=AssertionError("RobotFileParser.read must never be called"),
        ):
            self.assertEqual(run.fetch(p1).body, b"a1")
            self.assertEqual(run.fetch(p2).body, b"a2")
            self.assertEqual(run.fetch(pb).body, b"b1")
        self.assertEqual(
            [(h, p) for h, p, _, _ in sender.calls],
            [
                ("alpha.example", "/robots.txt"),
                ("alpha.example", "/p1"),
                ("alpha.example", "/p2"),
                ("beta.invalid", "/robots.txt"),
                ("beta.invalid", "/pb"),
            ],
        )

    def test_robots_disallowed_closes_host_for_run_while_other_host_works(self) -> None:
        p_dis = T.AllowedPage("alpha.example", "/private")
        p_pub = T.AllowedPage("alpha.example", "/public")
        pb = T.AllowedPage("beta.invalid", "/pb")
        robots_body = b"User-agent: *\nDisallow: /private\nAllow: /public\n"
        run, sender, _, _, _ = _open(
            [
                _resp(200, robots_body),
                _resp(404, b""),
                _resp(200, b"beta_ok"),
            ],
            allowed_pages=(p_dis, p_pub, pb),
        )
        with self.assertRaises(T.FetchError) as ctx1:
            run.fetch(p_dis)
        self.assertEqual(ctx1.exception.code, T.ROBOTS_DISALLOWED)
        self.assertEqual(len(sender.calls), 1)

        # Next page (/public) on same closed host is refused with 0 requests!
        with self.assertRaises(T.FetchError) as ctx2:
            run.fetch(p_pub)
        self.assertEqual(ctx2.exception.code, T.ROBOTS_DISALLOWED)
        self.assertEqual(len(sender.calls), 1)

        # Other host still works
        self.assertEqual(run.fetch(pb).body, b"beta_ok")
        self.assertEqual(len(sender.calls), 3)

    def test_unreadable_robots_cases_close_host(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        bad_robots_scripts = [
            [_resp(401, b"unauth")],
            [_resp(403, b"forbidden")],
            [_resp(500, b"err"), _resp(500, b"err")],
            [T.SendTimeout(), T.SendTimeout()],
            [T.SendTLSError()],
            [_resp(200, b"\xff\xfe\x00\x80")],
            [_resp(302, b"", headers=(("Location", "https://evil.example/robots.txt"),))],
        ]
        for script in bad_robots_scripts:
            with self.subTest(script=script):
                run, sender, _, _, _ = _open(
                    script,
                    max_retries=1,
                    allowed_pages=(p1, p2),
                )
                with self.assertRaises(T.FetchError) as ctx1:
                    run.fetch(p1)
                self.assertEqual(ctx1.exception.code, T.ROBOTS_UNREADABLE)
                calls_after_first = len(sender.calls)
                with self.assertRaises(T.FetchError) as ctx2:
                    run.fetch(p2)
                self.assertEqual(ctx2.exception.code, T.ROBOTS_UNREADABLE)
                self.assertEqual(len(sender.calls), calls_after_first)


class TestRule9And10RedirectsAndStatus(unittest.TestCase):
    def test_redirects_301_302_303_307_308_and_port_443_and_cross_host_robots(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/start")
        p2 = T.AllowedPage("alpha.example", "/mid?q=1")
        p3 = T.AllowedPage("beta.invalid", "/end")
        for code in (301, 302, 303, 307, 308):
            with self.subTest(status=code):
                script = [
                    _resp(404, b""),  # alpha robots
                    _resp(code, b"", headers=(("Location", "https://alpha.example:443/mid?q=1"),)),
                    _resp(code, b"", headers=(("Location", "https://beta.invalid/end"),)),
                    _resp(200, b"User-agent: *\nAllow: /\n"),  # beta robots
                    _resp(200, b"final_body"),
                ]
                run, sender, _, _, _ = _open(script, allowed_pages=(p1, p2, p3))
                res = run.fetch(p1)
                self.assertEqual(res.host, "beta.invalid")
                self.assertEqual(res.path, "/end")
                self.assertEqual(res.body, b"final_body")
                self.assertEqual(len(sender.calls), 5)

    def test_robots_redirect_to_listed_host_robots(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        pb = T.AllowedPage("beta.invalid", "/pb")
        script = [
            _resp(301, b"", headers=(("Location", "https://beta.invalid/robots.txt"),)),
            _resp(200, b"User-agent: *\nDisallow: /secret\n"),
            _resp(200, b"alpha_ok"),
        ]
        run, sender, _, _, _ = _open(script, allowed_pages=(p1, pb))
        self.assertEqual(run.fetch(p1).body, b"alpha_ok")
        self.assertEqual(len(sender.calls), 3)

    def test_redirect_refusals_not_listed_loop_and_bad_redirect(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        bad_locations = [
            "http://alpha.example/p2",
            "https://user@alpha.example/p2",
            "https://@alpha.example/p2",
            "https://alpha.example:8443/p2",
            "https://alpha.example/a/../p2",
            "https://alpha.example/p2#frag",
            "https://alpha.example/unlisted",
        ]
        for loc in bad_locations:
            with self.subTest(loc=loc):
                run, sender, _, _, _ = _open(
                    [_resp(404, b""), _resp(302, b"", headers=(("Location", loc),))],
                    allowed_pages=(p1, p2),
                )
                with self.assertRaises(T.FetchError) as ctx:
                    run.fetch(p1)
                self.assertEqual(ctx.exception.code, T.REDIRECT_NOT_LISTED)
                self.assertEqual(len(sender.calls), 2)

        # Redirect loop
        run_loop, sender_loop, _, _, _ = _open(
            [
                _resp(404, b""),
                _resp(302, b"", headers=(("Location", "https://alpha.example/p2"),)),
                _resp(302, b"", headers=(("Location", "https://alpha.example/p1"),)),
            ],
            allowed_pages=(p1, p2),
        )
        with self.assertRaises(T.FetchError) as ctx_loop:
            run_loop.fetch(p1)
        self.assertEqual(ctx_loop.exception.code, T.REDIRECT_LOOP)
        self.assertEqual(len(sender_loop.calls), 3)

        # Missing or repeated Location
        for hdrs in (
            (),
            (("Location", "https://alpha.example/p2"), ("Location", "https://alpha.example/p2")),
        ):
            with self.subTest(hdrs=hdrs):
                run_bad, sender_bad, _, _, _ = _open(
                    [_resp(404, b""), _resp(302, b"", headers=hdrs)],
                    allowed_pages=(p1, p2),
                )
                with self.assertRaises(T.FetchError) as ctx_bad:
                    run_bad.fetch(p1)
                self.assertEqual(ctx_bad.exception.code, T.BAD_REDIRECT)
                self.assertEqual(len(sender_bad.calls), 2)

    def test_cross_host_redirect_disallowed_by_target_robots_closes_only_target(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p_ok = T.AllowedPage("alpha.example", "/ok")
        pb = T.AllowedPage("beta.invalid", "/secret")
        run, sender, _, sleep, _ = _open(
            [
                _resp(404, b""),  # alpha robots
                _resp(302, b"", headers=(("Location", "https://beta.invalid/secret"),)),
                _resp(200, b"User-agent: *\nDisallow: /secret\n"),  # beta robots
                _resp(200, b"alpha_ok"),
            ],
            allowed_pages=(p1, p_ok, pb),
        )
        with self.assertRaises(T.FetchError) as ctx:
            run.fetch(p1)
        self.assertEqual(ctx.exception.code, T.ROBOTS_DISALLOWED)
        self.assertEqual(len(sender.calls), 3)
        self.assertEqual(sleep.calls, [5.0])

        # Source host alpha.example stays open; target host beta.invalid is closed
        self.assertEqual(run.fetch(p_ok).body, b"alpha_ok")
        with self.assertRaises(T.FetchError) as ctx_b:
            run.fetch(pb)
        self.assertEqual(ctx_b.exception.code, T.ROBOTS_DISALLOWED)
        self.assertEqual(len(sender.calls), 4)


class TestRule10Success200Only(unittest.TestCase):
    def test_only_status_200_succeeds_others_return_bad_status(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        for status, expected_calls, expected_sleeps in (
            (201, 2, [5.0]),
            (204, 2, [5.0]),
            (300, 2, [5.0]),
            (304, 2, [5.0]),
            (404, 2, [5.0]),
            (429, 3, [5.0, 5.0]),
            (500, 3, [5.0, 5.0]),
        ):
            with self.subTest(status=status):
                script = [_resp(404, b"")] + [_resp(status, b"x")] * (expected_calls - 1)
                run, sender, _, sleep, _ = _open(
                    script,
                    max_retries=1,
                    allowed_pages=(p1,),
                )
                with self.assertRaises(T.FetchError) as ctx:
                    run.fetch(p1)
                self.assertEqual(ctx.exception.code, T.BAD_STATUS)
                self.assertEqual(len(sender.calls), expected_calls)
                self.assertEqual(sleep.calls, expected_sleeps)


class TestRule11To13PageRecordAndLeakGuards(unittest.TestCase):
    def test_fetched_page_fields_sha256_dispatch_time_and_records(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        robots_txt = b"User-agent: *\nAllow: /\n"
        payload = b"hello draws"
        script = [
            _resp(200, robots_txt),
            _resp(503, b"retry"),
            _resp(302, b"redir", headers=(("Location", "https://alpha.example/p2"),)),
            _resp(200, payload),
        ]
        run, _, clock, _, records = _open(script, allowed_pages=(p1, p2))
        page = run.fetch(p1)
        self.assertEqual(page.host, "alpha.example")
        self.assertEqual(page.path, "/p2")
        self.assertEqual(page.status, 200)
        self.assertEqual(page.body, payload)
        self.assertEqual(page.sha256, hashlib.sha256(payload).hexdigest())
        self.assertEqual(page.dispatched_at, clock.utc_now())
        self.assertNotIn("hello draws", repr(page))

        self.assertEqual(len(records), 4)
        self.assertEqual(
            [(r.host, r.path, r.kind, r.attempt, r.status, r.failure_code, r.byte_count) for r in records],
            [
                ("alpha.example", "/robots.txt", "robots", 1, 200, None, len(robots_txt)),
                ("alpha.example", "/p1", "page", 1, 503, None, 5),
                ("alpha.example", "/p1", "page", 2, 302, None, 5),
                ("alpha.example", "/p2", "page", 1, 200, None, len(payload)),
            ],
        )

    def test_failed_request_records_zero_bytes_and_system_clock(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        run, _, _, _, records = _open(
            [_resp(404, b""), T.SendTimeout(), _resp(200, b"ok")],
            max_retries=1,
            allowed_pages=(p1,),
        )
        self.assertEqual(run.fetch(p1).body, b"ok")
        self.assertEqual(
            [(r.kind, r.attempt, r.status, r.failure_code, r.byte_count) for r in records],
            [
                ("robots", 1, 404, None, 0),
                ("page", 1, None, T.TIMEOUT, 0),
                ("page", 2, 200, None, 2),
            ],
        )
        sys_clock = T.SystemClock()
        self.assertIsInstance(sys_clock.monotonic(), float)
        utc_now = sys_clock.utc_now()
        self.assertEqual(utc_now.tzinfo, timezone.utc)

    def test_marker_never_leaks_and_exception_chain_is_clean(self) -> None:
        mark = "ZZMARKZZ"
        p1 = T.AllowedPage("alpha.example", "/p1")

        # 1) Marker in 200 body, headers, and status reason
        run1, _, _, _, rec1 = _open(
            [
                _resp(404, b""),
                _resp(
                    200,
                    body=f"body-{mark}".encode("ascii"),
                    headers=(("X-Secret", f"hdr-{mark}"),),
                    reason=f"reason-{mark}",
                ),
            ],
            allowed_pages=(p1,),
        )
        page = run1.fetch(p1)
        self.assertNotIn(mark, repr(page))
        for r in rec1:
            self.assertNotIn(mark, repr(r))

        # 2) Marker in redirect Location, headers, body, and status reason
        run2, _, _, _, rec2 = _open(
            [
                _resp(404, b""),
                _resp(
                    302,
                    body=f"body-{mark}".encode("ascii"),
                    headers=(("Location", f"https://alpha.example/{mark}"), ("X-Test", mark)),
                    reason=f"reason-{mark}",
                ),
            ],
            allowed_pages=(p1,),
        )
        with self.assertRaises(T.FetchError) as ctx2:
            run2.fetch(p1)
        self._assert_clean_exception(ctx2.exception, T.REDIRECT_NOT_LISTED, mark)
        for r in rec2:
            self.assertNotIn(mark, repr(r))

        # 3) Marker in sender's exception text
        for exc_cls, expected_code in (
            (T.SendTimeout, T.TIMEOUT),
            (T.SendConnectionError, T.CONNECTION_ERROR),
            (T.SendTLSError, T.TLS_ERROR),
            (TimeoutError, T.TIMEOUT),
            (OSError, T.CONNECTION_ERROR),
            (ssl.SSLError, T.TLS_ERROR),
        ):
            with self.subTest(exc_cls=exc_cls):
                run3, _, _, _, rec3 = _open(
                    [_resp(404, b""), exc_cls(f"secret-{mark}")],
                    max_retries=0,
                    allowed_pages=(p1,),
                )
                with self.assertRaises(T.FetchError) as ctx3:
                    run3.fetch(p1)
                self._assert_clean_exception(ctx3.exception, expected_code, mark)
                for r in rec3:
                    self.assertNotIn(mark, repr(r))

    def _assert_clean_exception(self, exc: BaseException, code: str, mark: str) -> None:
        self.assertEqual(exc.args, (code,))
        self.assertIsNone(exc.__cause__)
        self.assertIsNone(exc.__context__)
        formatted = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self.assertNotIn(mark, repr(exc))
        self.assertNotIn(mark, str(exc))
        self.assertNotIn(mark, formatted)


class TestRule14HttpsSender(unittest.TestCase):
    def test_https_sender_has_no_tls_disable_switch(self) -> None:
        self.assertEqual(len(inspect.signature(T.HttpsSender).parameters), 0)
        params = list(inspect.signature(T.HttpsSender.__call__).parameters)
        self.assertEqual(
            params,
            [
                "self",
                "host",
                "path",
                "user_agent",
                "timeout_seconds",
                "max_body_bytes",
                "request_deadline_seconds",
            ],
        )

    def test_https_sender_method_headers_timeout_tls_and_close_on_success(self) -> None:
        fake_resp = mock.MagicMock()
        fake_resp.status = 200
        fake_resp.reason = "ZZMARKZZ"
        fake_resp.length = 0
        fake_resp.read1.side_effect = [b"payload", b""]
        fake_resp.getheaders.return_value = [("Content-Type", "text/html"), ("X-M", "ZZMARKZZ")]

        fake_conn = mock.MagicMock()
        fake_conn.getresponse.return_value = fake_resp

        with mock.patch.object(http.client, "HTTPSConnection", return_value=fake_conn) as mock_cls:
            sender = T.HttpsSender()
            resp = sender("alpha.example", "/draws?y=2026", "PlainFetcher/1.0", 7.5, 65536, 30.0)

        mock_cls.assert_called_once()
        args, kwargs = mock_cls.call_args
        self.assertEqual(args, ("alpha.example",))
        self.assertEqual(kwargs.get("port"), 443)
        self.assertEqual(kwargs.get("timeout"), 7.5)
        ctx = kwargs["context"]
        self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(ctx.check_hostname)
        fake_conn.connect.assert_called_once()
        fake_conn.request.assert_called_once_with(
            "GET",
            "/draws?y=2026",
            headers={
                "Host": "alpha.example",
                "User-Agent": "PlainFetcher/1.0",
                "Accept-Encoding": "identity",
                "Connection": "close",
            },
        )
        fake_resp.read1.assert_called_with(65536)
        fake_conn.close.assert_called_once()
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.body, b"payload")

    def test_https_sender_error_mappings_and_close_on_error(self) -> None:
        cases = [
            (TimeoutError("ZZMARKZZ"), T.SendTimeout),
            (socket.timeout("ZZMARKZZ"), T.SendTimeout),
            (ssl.SSLError("ZZMARKZZ"), T.SendTLSError),
            (ssl.CertificateError("ZZMARKZZ"), T.SendTLSError),
            (OSError("ZZMARKZZ"), T.SendConnectionError),
            (http.client.RemoteDisconnected("ZZMARKZZ"), T.SendConnectionError),
            (http.client.HTTPException("ZZMARKZZ"), T.SendConnectionError),
        ]
        for raised_exc, expected_cls in cases:
            with self.subTest(raised_exc=raised_exc):
                fake_conn = mock.MagicMock()
                fake_conn.request.side_effect = raised_exc
                with mock.patch.object(http.client, "HTTPSConnection", return_value=fake_conn):
                    sender = T.HttpsSender()
                    with self.assertRaises(expected_cls) as ctx:
                        sender("alpha.example", "/p", "PlainFetcher/1.0", 5.0, 65536, 30.0)
                self.assertEqual(ctx.exception.args, ())
                self.assertEqual(str(ctx.exception), "")
                self.assertIsNone(ctx.exception.__cause__)
                self.assertIsNone(ctx.exception.__context__)
                fake_conn.close.assert_called_once()


class _FakeRawSock:
    def __init__(self, data: bytes, exc_after: BaseException | None = None) -> None:
        self.data = data
        self.exc_after = exc_after
        self.closed = False

    def sendall(self, _b):
        return None

    def makefile(self, *_a, **_k):
        sock = self

        class _Buf(io.BufferedIOBase):
            def __init__(self) -> None:
                self.buf = io.BytesIO(sock.data)

            def readable(self) -> bool:
                return True

            def _check_eof(self, out: bytes) -> bytes:
                if not out and sock.exc_after is not None:
                    raise sock.exc_after
                return out

            def _check_short(self, n: int | None) -> None:
                left = len(sock.data) - self.buf.tell()
                if sock.exc_after is not None and (n is None or n < 0 or n > left):
                    raise sock.exc_after

            def read(self, n: int = -1) -> bytes:
                self._check_short(n)
                return self._check_eof(self.buf.read(n))

            def read1(self, n: int = -1) -> bytes:
                self._check_short(n)
                return self._check_eof(self.buf.read(n))

            def readinto(self, b) -> int:
                d = self.read(len(b))
                b[: len(d)] = d
                return len(d)

            def readline(self, n: int = -1) -> bytes:
                return self._check_eof(self.buf.readline(n))

        return _Buf()

    def close(self) -> None:
        self.closed = True


def _raw_conn_factory(data: bytes, exc_after: BaseException | None = None, log: list | None = None):
    class _Conn(http.client.HTTPConnection):
        def __init__(self, host, port=None, timeout=None, context=None):
            super().__init__(host, port, timeout=timeout)
            self.created_sock: _FakeRawSock | None = None
            if log is not None:
                log.append(self)

        def connect(self):
            self.created_sock = _FakeRawSock(data, exc_after)
            self.sock = self.created_sock

    return _Conn


class TestRound1FixesAndRules(unittest.TestCase):
    def _fetch_ok(self, run, page):
        try:
            return run.fetch(page)
        except T.FetchError as exc:
            self.fail(f"Unexpected FetchError: {exc.code}")

    def test_c01_robots_redirect_to_listed_page_and_cross_host_loop(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/draws?y=2026")
        p2 = T.AllowedPage("alpha.example", "/other")
        pb = T.AllowedPage("beta.invalid", "/feed")

        # Same host: robots -> listed page on alpha.example
        run, sender, _, sleep, records = _open(
            [
                _resp(301, b"", headers=(("Location", "https://alpha.example/other"),)),
                _resp(404, b""),
                _resp(200, b"beta_ok"),
            ],
            allowed_pages=(p1, p2, pb),
        )
        with self.assertRaises(T.FetchError) as ctx1:
            run.fetch(p1)
        self.assertEqual(ctx1.exception.code, T.ROBOTS_UNREADABLE)
        self.assertEqual(sender.calls, [("alpha.example", "/robots.txt", "PlainFetcher/1.0", 10.0)])
        self.assertEqual(sleep.calls, [])
        self.assertEqual(
            [(r.host, r.path, r.kind, r.attempt, r.status, r.failure_code, r.byte_count) for r in records],
            [("alpha.example", "/robots.txt", "robots", 1, 301, None, 0)],
        )
        with self.assertRaises(T.FetchError) as ctx2:
            run.fetch(p2)
        self.assertEqual(ctx2.exception.code, T.ROBOTS_UNREADABLE)
        self.assertEqual(len(sender.calls), 1)
        self.assertEqual(run.fetch(pb).body, b"beta_ok")
        self.assertEqual(len(sender.calls), 3)

        # Cross-host loop back to alpha/robots.txt and back to alpha/other
        for final_loc in ("https://alpha.example/robots.txt", "https://alpha.example/other"):
            with self.subTest(final_loc=final_loc):
                run_loop, sender_loop, _, sleep_loop, rec_loop = _open(
                    [
                        _resp(301, b"", headers=(("Location", "https://beta.invalid/feed"),)),
                        _resp(301, b"", headers=(("Location", final_loc),)),
                    ],
                    allowed_pages=(p1, p2, pb),
                )
                with self.assertRaises(T.FetchError) as ctx_l:
                    run_loop.fetch(p1)
                self.assertEqual(ctx_l.exception.code, T.ROBOTS_UNREADABLE)
                self.assertEqual(
                    [(h, p) for h, p, _, _ in sender_loop.calls],
                    [("alpha.example", "/robots.txt"), ("beta.invalid", "/robots.txt")],
                )
                self.assertEqual(sleep_loop.calls, [])
                self.assertEqual(len(rec_loop), 2)

    def test_c02_retry_after_long_digits_leading_zeros_and_multiple_headers(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")

        # Leading zeros stripped: 120 accepted, 121 rejected, 0 accepted, 309/4301 digits closed
        run_ok, sender_ok, _, sleep_ok, rec_ok = _open(
            [_resp(404, b""), _resp(503, b"", headers=(("Retry-After", "0" * 5000 + "120"),)), _resp(200, b"ok")],
            allowed_pages=(p1, p2),
        )
        self.assertEqual(run_ok.fetch(p1).body, b"ok")
        self.assertEqual(sleep_ok.calls, [5.0, 120.0])
        self.assertEqual(len(sender_ok.calls), 3)
        self.assertEqual([r.status for r in rec_ok], [404, 503, 200])

        run_zero, _, _, sleep_zero, _ = _open(
            [_resp(404, b""), _resp(503, b"", headers=(("Retry-After", "0" * 5000),)), _resp(200, b"ok")],
            allowed_pages=(p1, p2),
        )
        self.assertEqual(run_zero.fetch(p1).body, b"ok")
        self.assertEqual(sleep_zero.calls, [5.0, 5.0])

        for bad_ra in ("0" * 5000 + "121", "9" * 309, "1" * 4301):
            with self.subTest(ra_len=len(bad_ra)):
                run_bad, sender_bad, _, sleep_bad, rec_bad = _open(
                    [_resp(404, b""), _resp(503, b"", headers=(("Retry-After", bad_ra),))],
                    allowed_pages=(p1, p2),
                )
                with self.assertRaises(T.FetchError) as ctx:
                    run_bad.fetch(p1)
                self.assertEqual(ctx.exception.code, T.RETRY_AFTER_TOO_LONG)
                self.assertEqual(len(sender_bad.calls), 2)
                self.assertEqual(sleep_bad.calls, [5.0])
                self.assertEqual(len(rec_bad), 2)
                with self.assertRaises(T.FetchError) as ctx_next:
                    run_bad.fetch(p2)
                self.assertEqual(ctx_next.exception.code, T.RETRY_AFTER_TOO_LONG)
                self.assertEqual(len(sender_bad.calls), 2)

        # Multiple Retry-After headers: longest valid wins, malformed ignored, any valid > limit closes
        multi_cases = [
            ((("Retry-After", "5"), ("Retry-After", "20")), "OK", [5.0, 20.0], 3),
            ((("Retry-After", "20"), ("Retry-After", "5")), "OK", [5.0, 20.0], 3),
            ((("Retry-After", "soon"), ("Retry-After", "15")), "OK", [5.0, 15.0], 3),
            ((("Retry-After", "10"), ("Retry-After", "bad")), "OK", [5.0, 10.0], 3),
            ((("Retry-After", "bad1"), ("Retry-After", "bad2")), "OK", [5.0, 5.0], 3),
            ((("Retry-After", "15"), ("Retry-After", "Tue, 22 Dec 2026 18:00:50 GMT")), "OK", [5.0, 45.0], 3),
            ((("Retry-After", "10"), ("Retry-After", "121")), T.RETRY_AFTER_TOO_LONG, [5.0], 2),
            ((("Retry-After", "121"), ("Retry-After", "10")), T.RETRY_AFTER_TOO_LONG, [5.0], 2),
        ]
        for hdrs, want, want_sleeps, want_calls in multi_cases:
            with self.subTest(hdrs=hdrs):
                run_m, sender_m, _, sleep_m, rec_m = _open(
                    [_resp(404, b""), _resp(503, b"", headers=hdrs), _resp(200, b"ok")],
                    allowed_pages=(p1,),
                )
                if want == "OK":
                    self.assertEqual(run_m.fetch(p1).body, b"ok")
                else:
                    with self.assertRaises(T.FetchError) as ctx_m:
                        run_m.fetch(p1)
                    self.assertEqual(ctx_m.exception.code, want)
                self.assertEqual(sleep_m.calls, want_sleeps)
                self.assertEqual(len(sender_m.calls), want_calls)
                self.assertEqual(len(rec_m), want_calls)

    def test_c03_unexpected_send_errors_malformed_response_and_base_exceptions(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        mark = "ZZMARKZZ"
        bad_outputs = [
            RuntimeError(f"secret-{mark}"),
            T.SendError(f"secret-{mark}"),
            "not-a-send-response",
            T.SendResponse(status="200 ZZMARKZZ", headers=(), body=b"x"),
            T.SendResponse(status=True, headers=(), body=b"x"),
            T.SendResponse(status=200, headers=123, body=b"x"),
            T.SendResponse(status=200, headers=(), body=f"str-{mark}"),
        ]
        for bad in bad_outputs:
            with self.subTest(bad=bad):
                run, sender, clock, sleep, records = _open(
                    [(_resp(404, b""), 1.0), (bad, 2.0), (_resp(200, b"recovered"), 0.0)],
                    max_retries=2,
                    allowed_pages=(p1,),
                )
                with self.assertRaises(T.FetchError) as ctx:
                    run.fetch(p1)
                self.assertEqual(ctx.exception.code, T.SEND_FAILED)
                self.assertEqual(ctx.exception.args, (T.SEND_FAILED,))
                self.assertIsNone(ctx.exception.__cause__)
                self.assertIsNone(ctx.exception.__context__)
                formatted = "".join(traceback.format_exception(type(ctx.exception), ctx.exception, ctx.exception.__traceback__))
                self.assertNotIn(mark, formatted)
                self.assertEqual(len(sender.calls), 2)
                self.assertEqual(len(records), 2)
                self.assertEqual(records[1].failure_code, T.SEND_FAILED)
                self.assertIsNone(records[1].status)
                self.assertNotIn(mark, repr(records[1]))
                # End time was stored at 1000+1+5+2 = 1008.0, so next fetch waits full 5.0s
                self.assertEqual(run.fetch(p1).body, b"recovered")
                self.assertEqual(sleep.calls, [5.0, 5.0])
                self.assertEqual(clock.monotonic(), 1013.0)

        # KeyboardInterrupt and SystemExit pass through after storing end time and record
        for base_cls in (KeyboardInterrupt, SystemExit):
            with self.subTest(base_cls=base_cls):
                run_b, sender_b, clock_b, sleep_b, rec_b = _open(
                    [(_resp(404, b""), 1.0), (base_cls(), 2.0), (_resp(200, b"after"), 0.0)],
                    allowed_pages=(p1,),
                )
                with self.assertRaises(base_cls):
                    run_b.fetch(p1)
                self.assertFalse(run_b._lock.locked())
                self.assertEqual(len(rec_b), 2)
                self.assertEqual(rec_b[1].failure_code, T.SEND_FAILED)
                self.assertEqual(run_b.fetch(p1).body, b"after")
                self.assertEqual(sleep_b.calls, [5.0, 5.0])
                self.assertEqual(clock_b.monotonic(), 1013.0)
                self.assertEqual(len(sender_b.calls), 3)

    def test_c04_robots_utf8_bom_stripped_and_invalid_utf8_refused(self) -> None:
        p_pub = T.AllowedPage("alpha.example", "/public")
        p_priv = T.AllowedPage("alpha.example", "/private")
        bom_robots = "\ufeffUser-agent: *\nDisallow: /private\nAllow: /public\n".encode("utf-8")
        run, sender, _, sleep, records = _open(
            [_resp(200, bom_robots), _resp(200, b"pub")],
            allowed_pages=(p_pub, p_priv),
        )
        self.assertEqual(run.fetch(p_pub).body, b"pub")
        self.assertEqual(len(sender.calls), 2)
        self.assertEqual(sleep.calls, [5.0])
        self.assertEqual(len(records), 2)

        with self.assertRaises(T.FetchError) as ctx:
            run.fetch(p_priv)
        self.assertEqual(ctx.exception.code, T.ROBOTS_DISALLOWED)
        self.assertEqual(len(sender.calls), 2)

        run_bad, sender_bad, _, _, _ = _open(
            [_resp(200, b"\xef\xbb\xbf\xff")],
            allowed_pages=(p_pub,),
        )
        with self.assertRaises(T.FetchError) as ctx_bad:
            run_bad.fetch(p_pub)
        self.assertEqual(ctx_bad.exception.code, T.ROBOTS_UNREADABLE)
        self.assertEqual(len(sender_bad.calls), 1)

    def test_c05_https_sender_maps_unexpected_exceptions_and_always_closes(self) -> None:
        mark = "ZZMARKZZ"
        for exc in (ValueError(mark), MemoryError(mark), RuntimeError(mark)):
            for stage in ("connect", "getresponse", "read1"):
                with self.subTest(exc=type(exc).__name__, stage=stage):
                    fake_resp = mock.MagicMock()
                    fake_resp.status = 200
                    fake_resp.reason = "OK"
                    fake_resp.length = None
                    fake_resp.getheaders.return_value = []
                    if stage == "read1":
                        fake_resp.read1.side_effect = exc
                    else:
                        fake_resp.read1.return_value = b""
                    fake_conn = mock.MagicMock()
                    fake_conn.getresponse.return_value = fake_resp
                    if stage == "connect":
                        fake_conn.connect.side_effect = exc
                    elif stage == "getresponse":
                        fake_conn.getresponse.side_effect = exc
                    fake_conn.close.side_effect = RuntimeError(f"close-{mark}")
                    with mock.patch.object(http.client, "HTTPSConnection", return_value=fake_conn):
                        with self.assertRaises(T.SendConnectionError) as ctx:
                            T.HttpsSender()("alpha.example", "/p", "U", 5.0, 65536, 30.0)
                    self.assertEqual(ctx.exception.args, ())
                    self.assertIsNone(ctx.exception.__cause__)
                    self.assertIsNone(ctx.exception.__context__)
                    formatted = "".join(traceback.format_exception(type(ctx.exception), ctx.exception, ctx.exception.__traceback__))
                    self.assertNotIn(mark, formatted)
                    fake_conn.close.assert_called_once()

    def test_c06_fetch_run_constructor_validates_directly(self) -> None:
        called = []
        for kwargs, want_code in (
            ({"run_request_cap": None}, T.CAP_OR_TIMEOUT_NOT_SET),
            ({"max_body_bytes": None}, T.CAP_OR_TIMEOUT_NOT_SET),
            ({"request_deadline_seconds": None}, T.CAP_OR_TIMEOUT_NOT_SET),
            ({"per_host_gap_seconds": 0}, T.INVALID_GAP),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(T.FetchConfigError) as ctx:
                    T.FetchRun(
                        _settings(**kwargs),
                        send=lambda *a: called.append("send"),
                        clock=FakeClock(),
                        sleep=lambda s: called.append("sleep"),
                        record=lambda r: called.append("record"),
                    )
                self.assertEqual(ctx.exception.code, want_code)
                self.assertEqual(called, [])

        with self.assertRaises(T.FetchConfigError) as ctx_dep:
            T.FetchRun(
                _settings(),
                send="not-callable",
                clock=FakeClock(),
                sleep=lambda s: None,
                record=lambda r: None,
            )
        self.assertEqual(ctx_dep.exception.code, T.INVALID_DEPENDENCY)

    def test_c07_hosts_dot_and_inet_aton_checked_without_socket(self) -> None:
        valid_hosts = ("a.b", "0x7f.example", "127.0.0.1.example", "a-1.example")
        invalid_hosts = (
            "localhost",
            "intranet",
            "0x7f000001",
            "0x7f.0x0.0x0.0x1",
            "0x7f.0x1",
            "0x7f.1",
            "0177.0.0.1",
            "0177.1",
            "127.1",
            "127.0.1",
            "127.0.0.0x1",
            "0x1.0xdead",
            "0xdead.0xbeef",
            "999.999.999.999",
        )
        with mock.patch.object(socket, "inet_aton", side_effect=AssertionError("socket.inet_aton must not be called")):
            for host in valid_hosts:
                with self.subTest(valid_host=host):
                    run = T.open_fetch_run(
                        _settings(allowed_pages=(T.AllowedPage(host, "/p"),)),
                        send=lambda *a: _resp(),
                        clock=FakeClock(),
                        sleep=lambda s: None,
                        record=lambda r: None,
                    )
                    self.assertIsInstance(run, T.FetchRun)
            for host in invalid_hosts:
                with self.subTest(invalid_host=host):
                    with self.assertRaises(T.FetchConfigError) as ctx:
                        T.open_fetch_run(
                            _settings(allowed_pages=(T.AllowedPage(host, "/p"),)),
                            send=lambda *a: _resp(),
                            clock=FakeClock(),
                            sleep=lambda s: None,
                            record=lambda r: None,
                        )
                    self.assertEqual(ctx.exception.code, T.INVALID_HOST)

    def test_c08_wait_loop_rechecks_clock_and_stops_on_clock_stuck(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        # Early wakeups: 1.5s, 2.0s, then full remaining
        clock = FakeClock()
        steps = [1.5, 2.0]
        sleeps = []
        records = []
        sender = FakeSender([(_resp(404, b""), 1.0), (_resp(200, b"ok"), 0.0)], clock=clock)

        def early_sleep(s: float) -> None:
            sleeps.append(s)
            adv = steps.pop(0) if steps else s
            clock.advance(adv)

        run = T.open_fetch_run(
            _settings(allowed_pages=(p1,)),
            send=sender,
            clock=clock,
            sleep=early_sleep,
            record=records.append,
        )
        self.assertEqual(run.fetch(p1).body, b"ok")
        self.assertEqual(sleeps, [5.0, 3.5, 1.5])
        self.assertEqual(clock.monotonic(), 1006.0)
        self.assertEqual(len(sender.calls), 2)
        self.assertEqual(len(records), 2)

        # Stuck clock (0 advance) and backwards clock stop before sending
        for delta in (0.0, -0.5):
            with self.subTest(delta=delta):
                clk = FakeClock()
                recs = []
                snd = FakeSender([(_resp(404, b""), 1.0), (_resp(200, b"never"), 0.0)], clock=clk)
                run_s = T.open_fetch_run(
                    _settings(allowed_pages=(p1,)),
                    send=snd,
                    clock=clk,
                    sleep=lambda s: clk.advance(delta),
                    record=recs.append,
                )
                with self.assertRaises(T.FetchError) as ctx_s:
                    run_s.fetch(p1)
                self.assertEqual(ctx_s.exception.code, T.CLOCK_STUCK)
                self.assertEqual(len(snd.calls), 1)
                self.assertEqual(len(recs), 1)

        # Stuck clock during robots.txt retry propagates CLOCK_STUCK, not ROBOTS_UNREADABLE
        clk_r = FakeClock()
        recs_r = []
        snd_r = FakeSender([(_resp(503, b""), 1.0)], clock=clk_r)
        run_r = T.open_fetch_run(
            _settings(allowed_pages=(p1,)),
            send=snd_r,
            clock=clk_r,
            sleep=lambda s: None,
            record=recs_r.append,
        )
        with self.assertRaises(T.FetchError) as ctx_r:
            run_r.fetch(p1)
        self.assertEqual(ctx_r.exception.code, T.CLOCK_STUCK)
        self.assertEqual(len(snd_r.calls), 1)
        self.assertEqual(len(recs_r), 1)

    def test_c09_body_size_and_request_deadline_limits(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        # FetchRun passes max_body_bytes and request_deadline_seconds to send
        run_f, sender_f, _, _, _ = _open(
            [_resp(404, b""), _resp(200, b"ok")],
            max_body_bytes=70000,
            request_deadline_seconds=12.5,
            allowed_pages=(p1,),
        )
        self.assertEqual(run_f.fetch(p1).body, b"ok")
        self.assertEqual(sender_f.full_calls[0][4:], (70000, 12.5))
        self.assertEqual(sender_f.full_calls[1][4:], (70000, 12.5))

        # HttpsSender read1 pieces: exact 70000 passes, 70001 raises SendBodyTooLarge
        exact_payload = b"a" * 70000
        raw_exact = b"HTTP/1.1 200 OK\r\nContent-Length: 70000\r\n\r\n" + exact_payload
        log_ok = []
        with mock.patch.object(http.client, "HTTPSConnection", _raw_conn_factory(raw_exact, log=log_ok)):
            res_ok = T.HttpsSender()("alpha.example", "/p1", "U", 5.0, 70000, 30.0)
        self.assertEqual(len(res_ok.body), 70000)
        self.assertTrue(log_ok[0].created_sock.closed)

        raw_over = b"HTTP/1.1 200 OK\r\nContent-Length: 70001\r\n\r\n" + b"a" * 70001
        log_over = []
        with mock.patch.object(http.client, "HTTPSConnection", _raw_conn_factory(raw_over, log=log_over)):
            with self.assertRaises(T.SendBodyTooLarge) as ctx_over:
                T.HttpsSender()("alpha.example", "/p1", "U", 5.0, 70000, 30.0)
        self.assertEqual(ctx_over.exception.args, ())
        self.assertTrue(log_over[0].created_sock.closed)

        # Verify read1 called with at most 65536
        mock_resp = mock.MagicMock()
        mock_resp.status = 200
        mock_resp.reason = "OK"
        mock_resp.length = 0
        mock_resp.getheaders.return_value = []
        mock_resp.read1.side_effect = [b"a" * 65536, b"b" * 4464, b""]
        mock_conn = mock.MagicMock()
        mock_conn.getresponse.return_value = mock_resp
        with mock.patch.object(http.client, "HTTPSConnection", return_value=mock_conn):
            res_chunks = T.HttpsSender()("alpha.example", "/p1", "U", 5.0, 70000, 30.0)
        self.assertEqual(len(res_chunks.body), 70000)
        for call_obj in mock_resp.read1.call_args_list:
            self.assertLessEqual(call_obj.args[0], 65536)

        # HttpsSender deadline exact boundary (1.0 == 1.0 passes) and > 1.0 at connect, headers, piece
        mock_resp_dl = mock.MagicMock()
        mock_resp_dl.status = 200
        mock_resp_dl.reason = "OK"
        mock_resp_dl.length = 0
        mock_resp_dl.getheaders.return_value = []
        mock_resp_dl.read1.side_effect = [b"x", b""]
        mock_conn_dl = mock.MagicMock()
        mock_conn_dl.getresponse.return_value = mock_resp_dl
        with (
            mock.patch.object(http.client, "HTTPSConnection", return_value=mock_conn_dl),
            mock.patch.object(time, "monotonic", side_effect=[10.0, 10.5, 10.8, 11.0, 11.0]),
        ):
            res_dl = T.HttpsSender()("alpha.example", "/p1", "U", 5.0, 70000, 1.0)
        self.assertEqual(res_dl.body, b"x")

        # After connect (> 1.0 -> skips request)
        mock_conn_c = mock.MagicMock()
        with (
            mock.patch.object(http.client, "HTTPSConnection", return_value=mock_conn_c),
            mock.patch.object(time, "monotonic", side_effect=[10.0, 11.01]),
        ):
            with self.assertRaises(T.SendDeadlineExceeded) as ctx_dc:
                T.HttpsSender()("alpha.example", "/p1", "U", 5.0, 70000, 1.0)
        self.assertEqual(ctx_dc.exception.args, ())
        mock_conn_c.request.assert_not_called()
        mock_conn_c.close.assert_called_once()

        # After headers (> 1.0 -> skips read1)
        mock_resp_h = mock.MagicMock()
        mock_resp_h.status = 200
        mock_resp_h.reason = "OK"
        mock_resp_h.getheaders.return_value = []
        mock_conn_h = mock.MagicMock()
        mock_conn_h.getresponse.return_value = mock_resp_h
        with (
            mock.patch.object(http.client, "HTTPSConnection", return_value=mock_conn_h),
            mock.patch.object(time, "monotonic", side_effect=[10.0, 10.2, 11.01]),
        ):
            with self.assertRaises(T.SendDeadlineExceeded):
                T.HttpsSender()("alpha.example", "/p1", "U", 5.0, 70000, 1.0)
        mock_resp_h.read1.assert_not_called()
        mock_conn_h.close.assert_called_once()

        # After piece (> 1.0)
        mock_resp_p = mock.MagicMock()
        mock_resp_p.status = 200
        mock_resp_p.reason = "OK"
        mock_resp_p.length = 10
        mock_resp_p.getheaders.return_value = []
        mock_resp_p.read1.side_effect = [b"x", b"y"]
        mock_conn_p = mock.MagicMock()
        mock_conn_p.getresponse.return_value = mock_resp_p
        with (
            mock.patch.object(http.client, "HTTPSConnection", return_value=mock_conn_p),
            mock.patch.object(time, "monotonic", side_effect=[10.0, 10.2, 10.4, 11.01]),
        ):
            with self.assertRaises(T.SendDeadlineExceeded):
                T.HttpsSender()("alpha.example", "/p1", "U", 5.0, 70000, 1.0)
        self.assertEqual(mock_resp_p.read1.call_count, 1)
        mock_conn_p.close.assert_called_once()

        # FetchRun: BODY_TOO_LARGE and REQUEST_TOO_LONG are not retried; robots over either is ROBOTS_UNREADABLE
        for exc_inst, want_page_code in (
            (T.SendBodyTooLarge(), T.BODY_TOO_LARGE),
            (T.SendDeadlineExceeded(), T.REQUEST_TOO_LONG),
        ):
            with self.subTest(want_page_code=want_page_code):
                run_p, sender_p, _, sleep_p, rec_p = _open(
                    [_resp(404, b""), exc_inst],
                    max_retries=2,
                    allowed_pages=(p1,),
                )
                with self.assertRaises(T.FetchError) as ctx_p:
                    run_p.fetch(p1)
                self.assertEqual(ctx_p.exception.code, want_page_code)
                self.assertEqual(len(sender_p.calls), 2)
                self.assertEqual(sleep_p.calls, [5.0])
                self.assertEqual(rec_p[1].failure_code, want_page_code)

                run_rob, sender_rob, _, _, rec_rob = _open(
                    [exc_inst],
                    max_retries=2,
                    allowed_pages=(p1,),
                )
                with self.assertRaises(T.FetchError) as ctx_rob:
                    run_rob.fetch(p1)
                self.assertEqual(ctx_rob.exception.code, T.ROBOTS_UNREADABLE)
                self.assertEqual(len(sender_rob.calls), 1)
                self.assertEqual(rec_rob[0].failure_code, want_page_code)

    def test_c10_relative_single_slash_redirects(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2?q=1")
        pb = T.AllowedPage("beta.invalid", "/feed")

        run, sender, _, sleep, records = _open(
            [_resp(404, b""), _resp(302, b"", headers=(("Location", "/p2?q=1"),)), _resp(200, b"ok")],
            allowed_pages=(p1, p2, pb),
        )
        res = self._fetch_ok(run, p1)
        self.assertEqual((res.host, res.path, res.body), ("alpha.example", "/p2?q=1", b"ok"))
        self.assertEqual(len(sender.calls), 3)
        self.assertEqual(sleep.calls, [5.0, 5.0])
        self.assertEqual([(r.host, r.path, r.status) for r in records], [
            ("alpha.example", "/robots.txt", 404),
            ("alpha.example", "/p1", 302),
            ("alpha.example", "/p2?q=1", 200),
        ])

        for bad_loc in (
            "/feed",
            "//alpha.example/p2?q=1",
            "/\\evil.invalid/p2",
            "/p2?q=1\\x",
            "/p2?q=1#frag",
            "/a/../p2?q=1",
            "p2?q=1",
            "/robots.txt",
        ):
            with self.subTest(bad_loc=bad_loc):
                run_bad, sender_bad, _, _, rec_bad = _open(
                    [_resp(404, b""), _resp(302, b"", headers=(("Location", bad_loc),))],
                    allowed_pages=(p1, p2, pb),
                )
                with self.assertRaises(T.FetchError) as ctx:
                    run_bad.fetch(p1)
                self.assertEqual(ctx.exception.code, T.REDIRECT_NOT_LISTED)
                self.assertEqual(len(sender_bad.calls), 2)
                self.assertEqual(len(rec_bad), 2)

        # Relative /robots.txt during robots fetch hits REDIRECT_LOOP -> ROBOTS_UNREADABLE
        run_rl, sender_rl, _, _, _ = _open(
            [_resp(301, b"", headers=(("Location", "/robots.txt"),))],
            allowed_pages=(p1,),
        )
        with self.assertRaises(T.FetchError) as ctx_rl:
            run_rl.fetch(p1)
        self.assertEqual(ctx_rl.exception.code, T.ROBOTS_UNREADABLE)
        self.assertEqual(len(sender_rl.calls), 1)

    def test_c11_crawl_delay_honoured_up_to_limit_and_over_limit_closes_host(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        pb = T.AllowedPage("beta.invalid", "/feed")

        # Under or equal to gap (5): keeps 5.0
        for delay in (4, 5):
            with self.subTest(delay=delay):
                run_g, _, _, sleep_g, _ = _open(
                    [_resp(200, f"User-agent: *\nCrawl-delay: {delay}\n".encode()), _resp(200, b"a1"), _resp(200, b"a2")],
                    per_host_gap_seconds=5,
                    crawl_delay_limit_seconds=60,
                    allowed_pages=(p1, p2),
                )
                self.assertEqual(run_g.fetch(p1).body, b"a1")
                self.assertEqual(run_g.fetch(p2).body, b"a2")
                self.assertEqual(sleep_g.calls, [5.0, 5.0])

        # Over gap (12) and exact limit (60): becomes host gap for run while other host keeps 5.0
        for delay in (12, 60):
            with self.subTest(delay=delay):
                run_d, sender_d, _, sleep_d, rec_d = _open(
                    [
                        _resp(200, f"User-agent: *\nCrawl-delay: {delay}\n".encode()),
                        _resp(200, b"a1"),
                        _resp(200, b"a2"),
                        _resp(404, b""),
                        _resp(200, b"b1"),
                    ],
                    per_host_gap_seconds=5,
                    crawl_delay_limit_seconds=60,
                    allowed_pages=(p1, p2, pb),
                )
                self.assertEqual(run_d.fetch(p1).body, b"a1")
                self.assertEqual(run_d.fetch(p2).body, b"a2")
                self.assertEqual(run_d.fetch(pb).body, b"b1")
                self.assertEqual(sleep_d.calls, [float(delay), float(delay), 5.0])
                self.assertEqual(len(sender_d.calls), 5)
                self.assertEqual(len(rec_d), 5)

        # Agent-specific group beats wildcard
        run_ag, _, _, sleep_ag, _ = _open(
            [
                _resp(200, b"User-agent: *\nCrawl-delay: 70\n\nUser-agent: plainfetcher\nCrawl-delay: 15\n"),
                _resp(200, b"a1"),
            ],
            per_host_gap_seconds=5,
            crawl_delay_limit_seconds=60,
            allowed_pages=(p1,),
        )
        self.assertEqual(run_ag.fetch(p1).body, b"a1")
        self.assertEqual(sleep_ag.calls, [15.0])

        # Over limit (61): closes host with CRAWL_DELAY_TOO_LONG, 0 page sends, beta still works
        run_over, sender_over, _, sleep_over, rec_over = _open(
            [
                _resp(200, b"User-agent: *\nCrawl-delay: 61\n"),
                _resp(404, b""),
                _resp(200, b"b1"),
            ],
            per_host_gap_seconds=5,
            crawl_delay_limit_seconds=60,
            allowed_pages=(p1, p2, pb),
        )
        with self.assertRaises(T.FetchError) as ctx1:
            run_over.fetch(p1)
        self.assertEqual(ctx1.exception.code, T.CRAWL_DELAY_TOO_LONG)
        self.assertEqual(len(sender_over.calls), 1)
        self.assertEqual(sleep_over.calls, [])
        self.assertEqual(len(rec_over), 1)
        with self.assertRaises(T.FetchError) as ctx2:
            run_over.fetch(p2)
        self.assertEqual(ctx2.exception.code, T.CRAWL_DELAY_TOO_LONG)
        self.assertEqual(len(sender_over.calls), 1)
        self.assertEqual(run_over.fetch(pb).body, b"b1")
        self.assertEqual(len(sender_over.calls), 3)

    def test_c12_body_cuts_short_body_and_tls_boundaries(self) -> None:
        # Short body with Content-Length via real http.client over _FakeRawSock
        short_raw = b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n" + b"partial12345"
        log_short = []
        with mock.patch.object(http.client, "HTTPSConnection", _raw_conn_factory(short_raw, log=log_short)):
            with self.assertRaises(T.SendConnectionError) as ctx_short:
                T.HttpsSender()("alpha.example", "/p", "U", 5.0, 65536, 30.0)
        self.assertEqual(ctx_short.exception.args, ())
        self.assertEqual(ctx_short.exception.bytes_received, 12)
        self.assertTrue(log_short[0].created_sock.closed)

        # SSLEOFError / ConnectionResetError after partial body -> SendConnectionError with byte count
        head = b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n1234567"
        for exc_after, want_cls in (
            (ssl.SSLEOFError("eof"), T.SendConnectionError),
            (ConnectionResetError("rst"), T.SendConnectionError),
            (ssl.CertificateError("cert"), T.SendTLSError),
        ):
            with self.subTest(exc_after=type(exc_after).__name__):
                with mock.patch.object(http.client, "HTTPSConnection", _raw_conn_factory(head, exc_after=exc_after)):
                    with self.assertRaises(want_cls) as ctx_e:
                        T.HttpsSender()("alpha.example", "/p", "U", 5.0, 65536, 30.0)
                self.assertEqual(ctx_e.exception.args, ())

        # Pre-header SSLEOFError / SSLError stays SendTLSError
        fake_conn_pre = mock.MagicMock()
        fake_conn_pre.getresponse.side_effect = ssl.SSLEOFError("pre-header")
        with mock.patch.object(http.client, "HTTPSConnection", return_value=fake_conn_pre):
            with self.assertRaises(T.SendTLSError):
                T.HttpsSender()("alpha.example", "/p", "U", 5.0, 65536, 30.0)

        # Partial body cut retried with 5s and 10s waits and logs byte_count only
        p1 = T.AllowedPage("alpha.example", "/p1")
        run_retry, sender_retry, _, sleep_retry, rec_retry = _open(
            [
                _resp(404, b""),
                T.SendConnectionError(bytes_received=12),
                T.SendConnectionError(bytes_received=7),
                _resp(200, b"complete"),
            ],
            max_retries=2,
            allowed_pages=(p1,),
        )
        self.assertEqual(self._fetch_ok(run_retry, p1).body, b"complete")
        self.assertEqual(len(sender_retry.calls), 4)
        self.assertEqual(sleep_retry.calls, [5.0, 5.0, 10.0])
        self.assertEqual(
            [(r.failure_code, r.byte_count) for r in rec_retry],
            [(None, 0), (T.CONNECTION_ERROR, 12), (T.CONNECTION_ERROR, 7), (None, 8)],
        )

        # Complete Content-Length, empty Content-Length: 0, and complete chunked succeed
        for raw_ok, want_body in (
            (b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello", b"hello"),
            (b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n", b""),
            (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhi\r\n0\r\n\r\n", b"hi"),
        ):
            with self.subTest(want_body=want_body):
                with mock.patch.object(http.client, "HTTPSConnection", _raw_conn_factory(raw_ok)):
                    r_ok = T.HttpsSender()("alpha.example", "/p", "U", 5.0, 65536, 30.0)
                self.assertEqual(r_ok.body, want_body)

    def test_c13_and_attack_survivor_killers(self) -> None:
        # N1: SendResponse repr hides headers, body, and reason
        mark = "ZZMARKZZ"
        r = T.SendResponse(status=302, headers=(("Location", f"https://{mark}.example/"),), body=mark.encode(), reason=mark)
        self.assertNotIn(mark, repr(r))

        # N2: lying AllowedPage subclass refused before any request
        class _LyingPage(T.AllowedPage):
            def __eq__(self, other: object) -> bool:
                return True

            def __hash__(self) -> int:
                return hash(T.AllowedPage("alpha.example", "/p1"))

        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
        pb = T.AllowedPage("beta.invalid", "/feed")
        run_n2, sender_n2, _, sleep_n2, rec_n2 = _open([_resp(200, b"ok")], allowed_pages=(p1,))
        with self.assertRaises(T.FetchError) as ctx_n2:
            run_n2.fetch(_LyingPage("evil.invalid", "/steal"))
        self.assertEqual(ctx_n2.exception.code, T.NOT_LISTED)
        self.assertEqual(len(sender_n2.calls), 0)
        self.assertEqual(sleep_n2.calls, [])
        self.assertEqual(rec_n2, [])

        # M19 killer: redirect into a closed host sends nothing to that host
        run_m19, sender_m19, _, _, _ = _open(
            [
                _resp(404, b""),
                _resp(503, b"", headers=(("Retry-After", "121"),)),
                _resp(404, b""),
                _resp(302, b"", headers=(("Location", "https://beta.invalid/feed"),)),
            ],
            max_retries=0,
            allowed_pages=(p1, p2, pb),
        )
        with self.assertRaises(T.FetchError) as ctx_b1:
            run_m19.fetch(pb)
        self.assertEqual(ctx_b1.exception.code, T.RETRY_AFTER_TOO_LONG)
        with self.assertRaises(T.FetchError) as ctx_a1:
            run_m19.fetch(p1)
        self.assertEqual(ctx_a1.exception.code, T.RETRY_AFTER_TOO_LONG)
        self.assertEqual(
            [c[:2] for c in sender_m19.calls if c[0] == "beta.invalid"],
            [("beta.invalid", "/robots.txt"), ("beta.invalid", "/feed")],
        )

        # M23 killer: dispatched_at is request start time, not end time
        run_m23, _, _, _, rec_m23 = _open(
            [(_resp(404, b""), 3.0), (_resp(200, b"ok"), 3.0)],
            allowed_pages=(p1,),
        )
        page_m23 = run_m23.fetch(p1)
        self.assertEqual(page_m23.dispatched_at, datetime(2026, 12, 22, 18, 0, 8, tzinfo=timezone.utc))
        self.assertEqual([rec.dispatched_at.second for rec in rec_m23], [0, 8])

        # M32 killer: robots group for our agent beats wildcard *
        run_m32, sender_m32, _, _, _ = _open(
            [_resp(200, b"User-agent: *\nAllow: /\n\nUser-agent: plainfetcher\nDisallow: /p1\n")],
            allowed_pages=(p1,),
        )
        with self.assertRaises(T.FetchError) as ctx_m32:
            run_m32.fetch(p1)
        self.assertEqual(ctx_m32.exception.code, T.ROBOTS_DISALLOWED)
        self.assertEqual(len(sender_m32.calls), 1)


class _TimedRawStream(io.RawIOBase):
    """Raw stream advancing fake monotonic clock and optionally raising at end."""

    def __init__(
        self,
        data: bytes,
        ft: FakeClock,
        *,
        step: int = 65536,
        tick: float = 0.0,
        tick_from: int = 0,
        eof_delay: float = 0.0,
        exc_at_end: BaseException | None = None,
        deadline: float = 30.0,
    ) -> None:
        self.data = data
        self.ft = ft
        self.step = step
        self.tick = tick
        self.tick_from = tick_from
        self.eof_delay = eof_delay
        self.exc_at_end = exc_at_end
        self.deadline = deadline
        self.pos = 0
        self.reads_after_deadline = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        if self.pos >= self.tick_from:
            self.ft.advance(self.tick)
        if self.pos >= len(self.data):
            if self.exc_at_end is not None:
                raise self.exc_at_end
            self.ft.advance(self.eof_delay)
        if self.ft.monotonic() > self.deadline:
            self.reads_after_deadline += 1
        n = min(len(b), self.step, len(self.data) - self.pos)
        b[:n] = self.data[self.pos : self.pos + n]
        self.pos += n
        return n


class _TimedSockWrapper:
    def __init__(self, raw: _TimedRawStream) -> None:
        self.raw = raw
        self.timeouts: list[float | None] = []
        self.closed = False

    def settimeout(self, val: float | None) -> None:
        self.timeouts.append(val)

    def makefile(self, *_a, **_k):
        return io.BufferedReader(self.raw)

    def sendall(self, _d: bytes) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def _timed_conn_factory(
    raw: _TimedRawStream,
    sock_log: list[_TimedSockWrapper] | None = None,
):
    class _Conn(http.client.HTTPConnection):
        def __init__(self, host, port=None, timeout=None, context=None):
            super().__init__(host, port, timeout=timeout)

        def connect(self):
            sock = _TimedSockWrapper(raw)
            if sock_log is not None:
                sock_log.append(sock)
            self.sock = sock

    return _Conn


def _run_https_sender(
    raw: _TimedRawStream,
    ft: FakeClock,
    *,
    timeout_seconds: float = 5.0,
    max_body_bytes: int = 10,
    deadline: float = 1.0,
    sock_log: list[_TimedSockWrapper] | None = None,
):
    with (
        mock.patch.object(
            http.client,
            "HTTPSConnection",
            _timed_conn_factory(raw, sock_log=sock_log),
        ),
        mock.patch.object(T, "time", types.SimpleNamespace(monotonic=ft.monotonic)),
    ):
        try:
            return T.HttpsSender()(
                "alpha.example",
                "/p",
                "PlainFetcher/1.0",
                timeout_seconds,
                max_body_bytes,
                deadline,
            )
        except T.SendError as exc:
            return exc


class TestRound2FixesAndRules(unittest.TestCase):
    def test_r2_c01_every_socket_read_timed_and_timeout_capped(self) -> None:
        # 1) settimeout receives min(timeout_seconds, time_left) before each read
        ft = FakeClock(mono=0.0)
        sock_log: list[_TimedSockWrapper] = []
        data = b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nabcd"
        raw = _TimedRawStream(data, ft, step=10, tick=0.6, deadline=1.5)
        res = _run_https_sender(
            raw,
            ft,
            timeout_seconds=1.0,
            max_body_bytes=10,
            deadline=1.5,
            sock_log=sock_log,
        )
        # Note: length of data=42, step=10 -> 5 reads * 0.6 = 3.0s > 1.5s deadline!
        self.assertIsInstance(res, T.SendDeadlineExceeded)
        # 1st timeout set right after connect (1.0 = min(1.0, 1.5)), then 1.0 (t=0, left=1.5),
        # 0.9 (t=0.6, left=0.9), 0.3 (t=1.2, left=0.3), then t=1.8 > 1.5 stops after 3rd read!
        self.assertEqual([round(t, 6) for t in sock_log[0].timeouts], [1.0, 1.0, 0.9, 0.3])
        self.assertTrue(sock_log[0].closed)

        # 2) Same socket succeeds when total read time <= deadline, with smaller of timeout & time_left
        ft_ok = FakeClock(mono=0.0)
        sock_ok: list[_TimedSockWrapper] = []
        raw_ok = _TimedRawStream(data, ft_ok, step=20, tick=0.5, deadline=1.5)
        res_ok = _run_https_sender(
            raw_ok,
            ft_ok,
            timeout_seconds=1.2,
            max_body_bytes=10,
            deadline=1.5,
            sock_log=sock_ok,
        )
        self.assertIsInstance(res_ok, T.SendResponse)
        self.assertEqual(res_ok.body, b"abcd")
        # 3 reads: t=0 (left 1.5 -> 1.2), t=0.5 (left 1.0 -> 1.0), t=1.0 (left 0.5 -> 0.5), finishes at t=1.5 == 1.5!
        self.assertEqual([round(t, 6) for t in sock_ok[0].timeouts], [1.2, 1.2, 1.0, 0.5])

        # 3) Stops http.client loops: 100 Continue flood, slow chunk-size line, chunk trailers, slow headers
        cases = {
            "100 Continue flood": b"HTTP/1.1 100 Continue\r\n\r\n" * 500
            + b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\na",
            "chunk-size extension line": b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1;"
            + b"x" * 2000
            + b"\r\na\r\n0\r\n\r\n",
            "chunked trailers": b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1\r\na\r\n0\r\n"
            + (b"X-T: " + b"y" * 200 + b"\r\n") * 500
            + b"\r\n",
            "slow headers": b"HTTP/1.1 200 OK\r\n"
            + (b"X-H: " + b"z" * 100 + b"\r\n") * 40
            + b"Content-Length: 1\r\n\r\na",
        }
        for name, payload in cases.items():
            with self.subTest(case=name):
                ft_c = FakeClock(mono=0.0)
                raw_c = _TimedRawStream(payload, ft_c, step=16, tick=0.02, deadline=1.0)
                out = _run_https_sender(
                    raw_c,
                    ft_c,
                    timeout_seconds=10.0,
                    max_body_bytes=10,
                    deadline=1.0,
                )
                self.assertIsInstance(out, T.SendDeadlineExceeded)
                self.assertLessEqual(raw_c.reads_after_deadline, 1)

        # 4) Length-less body EOF exact deadline passes; past deadline fails with SendDeadlineExceeded
        ll_data = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nabc"
        ft_exact = FakeClock(mono=0.0)
        res_exact = _run_https_sender(
            _TimedRawStream(ll_data, ft_exact, eof_delay=1.0, deadline=1.0),
            ft_exact,
            timeout_seconds=10.0,
            max_body_bytes=10,
            deadline=1.0,
        )
        self.assertIsInstance(res_exact, T.SendResponse)
        self.assertEqual(res_exact.body, b"abc")

        ft_late = FakeClock(mono=0.0)
        res_late = _run_https_sender(
            _TimedRawStream(ll_data, ft_late, eof_delay=1.01, deadline=1.0),
            ft_late,
            timeout_seconds=10.0,
            max_body_bytes=10,
            deadline=1.0,
        )
        self.assertIsInstance(res_late, T.SendDeadlineExceeded)
        self.assertEqual(res_late.bytes_received, 3)

        # 5) Socket TimeoutError while timeout was capped by deadline maps to SendDeadlineExceeded
        ft_cap = FakeClock(mono=0.0)
        res_cap = _run_https_sender(
            _TimedRawStream(ll_data, ft_cap, exc_at_end=TimeoutError("stalled"), deadline=1.0),
            ft_cap,
            timeout_seconds=10.0,
            max_body_bytes=10,
            deadline=1.0,
        )
        self.assertIsInstance(res_cap, T.SendDeadlineExceeded)
        self.assertEqual(res_cap.bytes_received, 3)

    def test_r2_c02_wire_bytes_counted_with_overhead_allowance(self) -> None:
        self.assertEqual(T.WIRE_OVERHEAD_ALLOWANCE_BYTES, 1_048_576)
        max_body = 10
        limit = max_body + T.WIRE_OVERHEAD_ALLOWANCE_BYTES
        prefix = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\na\r\n" + (b"x" * 10) + b"\r\n0\r\n"
        suffix = b"\r\n"
        trailer_line = b"X-T: " + (b"y" * 995) + b"\r\n"  # 1002 bytes per trailer line
        base_len = len(prefix) + len(suffix)
        remaining = limit - base_len
        full_lines = remaining // len(trailer_line)
        rem_bytes = remaining % len(trailer_line)
        # Pad the last trailer line to hit exact byte boundary (header name >= 3 + ": " + "\r\n")
        pad_line = b"X-P: " + (b"p" * (rem_bytes - 7)) + b"\r\n"
        exact_wire = prefix + (trailer_line * full_lines) + pad_line + suffix
        self.assertEqual(len(exact_wire), limit)

        ft = FakeClock(mono=0.0)
        res_ok = _run_https_sender(
            _TimedRawStream(exact_wire, ft),
            ft,
            timeout_seconds=10.0,
            max_body_bytes=max_body,
            deadline=30.0,
        )
        self.assertIsInstance(res_ok, T.SendResponse)
        self.assertEqual(res_ok.body, b"x" * 10)

        over_wire = prefix + (trailer_line * full_lines) + (b"X-P: " + (b"p" * (rem_bytes - 6)) + b"\r\n") + suffix
        self.assertEqual(len(over_wire), limit + 1)
        res_over = _run_https_sender(
            _TimedRawStream(over_wire, ft),
            ft,
            timeout_seconds=10.0,
            max_body_bytes=max_body,
            deadline=30.0,
        )
        self.assertIsInstance(res_over, T.SendBodyTooLarge)
        self.assertEqual(res_over.args, ())
        self.assertEqual(res_over.bytes_received, 10)

        # 100 Continue flood over wire allowance fails before headers -> bytes_received == 0
        cont = b"HTTP/1.1 100 Continue\r\n\r\n"  # 25 bytes
        count_over = (limit // len(cont)) + 1
        flood_wire = (cont * count_over) + b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\na"
        res_cont = _run_https_sender(
            _TimedRawStream(flood_wire, ft),
            ft,
            timeout_seconds=10.0,
            max_body_bytes=max_body,
            deadline=30.0,
        )
        self.assertIsInstance(res_cont, T.SendBodyTooLarge)
        self.assertEqual(res_cont.bytes_received, 0)

    def test_r2_c03_fetchrun_deadline_checked_for_any_sender(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")

        # 1) Exact boundary (30.0 == 30.0) succeeds
        run_ok, sender_ok, _, sleep_ok, rec_ok = _open(
            [(_resp(404, b""), 1.0), (_resp(200, b"ok"), 30.0)],
            request_deadline_seconds=30.0,
            allowed_pages=(p1, p2),
        )
        self.assertEqual(run_ok.fetch(p1).body, b"ok")
        self.assertEqual(len(sender_ok.calls), 2)
        self.assertEqual(sleep_ok.calls, [5.0])
        self.assertEqual([(r.status, r.failure_code, r.byte_count) for r in rec_ok], [(404, None, 0), (200, None, 2)])

        # 2) Over deadline (30.01 > 30.0) on 200/302/503 returns REQUEST_TOO_LONG, not retried, nothing kept/applied
        run_over, sender_over, _, sleep_over, rec_over = _open(
            [
                (_resp(404, b""), 1.0),
                (_resp(503, b"xx", headers=(("Retry-After", "121"),)), 30.01),
                (_resp(200, b"p2"), 1.0),
            ],
            max_retries=2,
            request_deadline_seconds=30.0,
            allowed_pages=(p1, p2),
        )
        with self.assertRaises(T.FetchError) as ctx_over:
            run_over.fetch(p1)
        self.assertEqual(ctx_over.exception.code, T.REQUEST_TOO_LONG)
        self.assertEqual(len(sender_over.calls), 2)
        self.assertEqual(sleep_over.calls, [5.0])
        self.assertEqual(
            [(r.status, r.failure_code, r.byte_count) for r in rec_over],
            [(404, None, 0), (None, T.REQUEST_TOO_LONG, 2)],
        )
        # Host was NOT closed by the ignored Retry-After: 121 on the timed-out response!
        self.assertEqual(run_over.fetch(p2).body, b"p2")
        self.assertEqual(sleep_over.calls, [5.0, 5.0])
        self.assertEqual(len(sender_over.calls), 3)

        # 3) Over deadline with injected SendTimeout / SendConnectionError is not retried
        for err in (T.SendTimeout(), T.SendConnectionError(bytes_received=4)):
            with self.subTest(err=type(err).__name__):
                run_e, sender_e, _, sleep_e, rec_e = _open(
                    [(_resp(404, b""), 1.0), (err, 30.01), (_resp(200, b"never"), 1.0)],
                    max_retries=2,
                    request_deadline_seconds=30.0,
                    allowed_pages=(p1,),
                )
                with self.assertRaises(T.FetchError) as ctx_e:
                    run_e.fetch(p1)
                self.assertEqual(ctx_e.exception.code, T.REQUEST_TOO_LONG)
                self.assertEqual(len(sender_e.calls), 2)
                self.assertEqual(sleep_e.calls, [5.0])
                self.assertEqual(rec_e[-1].failure_code, T.REQUEST_TOO_LONG)

        # 4) Over deadline on robots read -> ROBOTS_UNREADABLE and host closed
        run_rob, sender_rob, _, sleep_rob, rec_rob = _open(
            [(_resp(200, b"User-agent: *\nAllow: /\n"), 30.01)],
            max_retries=2,
            request_deadline_seconds=30.0,
            allowed_pages=(p1, p2),
        )
        with self.assertRaises(T.FetchError) as ctx_rob:
            run_rob.fetch(p1)
        self.assertEqual(ctx_rob.exception.code, T.ROBOTS_UNREADABLE)
        self.assertEqual(len(sender_rob.calls), 1)
        self.assertEqual(sleep_rob.calls, [])
        self.assertEqual([(r.kind, r.status, r.failure_code) for r in rec_rob], [("robots", None, T.REQUEST_TOO_LONG)])
        with self.assertRaises(T.FetchError) as ctx_rob2:
            run_rob.fetch(p2)
        self.assertEqual(ctx_rob2.exception.code, T.ROBOTS_UNREADABLE)
        self.assertEqual(len(sender_rob.calls), 1)

        # 5) Robots exact deadline boundary (30.0 == 30.0) succeeds
        run_rob_ok, sender_rob_ok, _, sleep_rob_ok, rec_rob_ok = _open(
            [(_resp(200, b"User-agent: *\nAllow: /\n"), 30.0), (_resp(200, b"ok"), 1.0)],
            request_deadline_seconds=30.0,
            allowed_pages=(p1,),
        )
        self.assertEqual(run_rob_ok.fetch(p1).body, b"ok")
        self.assertEqual(len(sender_rob_ok.calls), 2)
        self.assertEqual(sleep_rob_ok.calls, [5.0])
        self.assertEqual([(r.kind, r.status, r.failure_code) for r in rec_rob_ok], [("robots", 200, None), ("page", 200, None)])

    def test_r2_c04_crawl_delay_decimal_longest_invalid_and_groups(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")

        # Valid decimals, exact limit, longest of multiple in group, comment stripping
        valid_cases = [
            (b"User-agent: *\nCrawl-delay: 60.0\n", 60.0, 60.0),
            (b"User-agent: *\nCrawl-delay: 60.000 # comment\n", 60.0, 60.0),
            (b"User-agent: *\nCrawl-delay: 0.5\n", 60.0, 5.0),
            (b"User-agent: *\nCrawl-delay: 12.75\n", 60.0, 12.75),
            (b"User-agent: *\nCrawl-delay: 10\nCrawl-delay: 25.5\n", 60.0, 25.5),
            (b"User-agent: *\nCrawl-delay: 25.5\nCrawl-delay: 10\n", 60.0, 25.5),
            (b"User-agent: *\nCrawl-delay: 0.5\n", 0.5, 5.0),
            (b"User-agent: *\nCrawl-delay: " + b"0" * 100000 + b"60\n", 60.0, 60.0),
            # Empty agent group discarded by robotparser -> default group applies
            (b"User-agent: PlainFetcher\n\nUser-agent: *\nCrawl-delay: 11.5\n", 60.0, 11.5),
            # Comment inside agent group does not split it
            (b"User-agent: PlainFetcher\n# note\nCrawl-delay: 14.5\n", 60.0, 14.5),
            # Invalid or over-limit Crawl-delay in non-chosen group or 2nd '*' group ignored
            (b"User-agent: other\nCrawl-delay: abc\nCrawl-delay: " + b"9" * 100000 + b"\n\nUser-agent: *\nAllow: /\n", 60.0, 5.0),
            (b"User-agent: *\nCrawl-delay: 9.5\n\nUser-agent: *\nCrawl-delay: 120\nCrawl-delay: bad\n", 60.0, 9.5),
            (b"User-agent: PlainFetcher\nCrawl-delay: 8.5\n\nUser-agent: *\nCrawl-delay: bad\n", 60.0, 8.5),
        ]
        for robots_body, limit, want_gap in valid_cases:
            with self.subTest(robots=robots_body[:70], limit=limit):
                run, sender, _, sleep, _ = _open(
                    [_resp(200, robots_body), _resp(200, b"a1"), _resp(200, b"a2")],
                    per_host_gap_seconds=5.0,
                    crawl_delay_limit_seconds=limit,
                    allowed_pages=(p1, p2),
                )
                try:
                    self.assertEqual(run.fetch(p1).body, b"a1")
                    self.assertEqual(run.fetch(p2).body, b"a2")
                except T.FetchError as exc:
                    self.fail(f"unexpected FetchError: {exc.code}")
                self.assertEqual(sleep.calls, [want_gap, want_gap])
                self.assertEqual(len(sender.calls), 3)

        # Over limit closes host with CRAWL_DELAY_TOO_LONG after 1 request
        over_cases = [
            (b"User-agent: *\nCrawl-delay: 60.1\n", 60.0),
            (b"User-agent: *\nCrawl-delay: 60.0000000000000000001\n", 60.0),
            (b"User-agent: *\nCrawl-delay: 10\nCrawl-delay: 61\n", 60.0),
            (b"User-agent: *\nCrawl-delay: 61\nCrawl-delay: 10\n", 60.0),
            (b"User-agent: *\nCrawl-delay: 0.51\n", 0.5),
            (b"User-agent: *\nCrawl-delay: " + b"9" * 100000 + b"\n", 60.0),
            (b"User-agent: *\nCrawl-delay: " + b"9" * 5000 + b".5\n", 60.0),
        ]
        for robots_body, limit in over_cases:
            with self.subTest(over=robots_body[:60], limit=limit):
                run_o, sender_o, _, sleep_o, rec_o = _open(
                    [_resp(200, robots_body)],
                    crawl_delay_limit_seconds=limit,
                    allowed_pages=(p1, p2),
                )
                with self.assertRaises(T.FetchError) as ctx_o:
                    run_o.fetch(p1)
                self.assertEqual(ctx_o.exception.code, T.CRAWL_DELAY_TOO_LONG)
                self.assertEqual(len(sender_o.calls), 1)
                self.assertEqual(sleep_o.calls, [])
                self.assertEqual(len(rec_o), 1)
                with self.assertRaises(T.FetchError) as ctx_o2:
                    run_o.fetch(p2)
                self.assertEqual(ctx_o2.exception.code, T.CRAWL_DELAY_TOO_LONG)
                self.assertEqual(len(sender_o.calls), 1)

        # Malformed Crawl-delay in chosen group closes host with ROBOTS_UNREADABLE
        bad_values = (
            "+5",
            "-5",
            "1e3",
            "1E3",
            "\u0666\u0661",
            "\u00b2",
            "",
            "abc",
            ".5",
            "5.",
            "1.2.3",
            "10 s",
            "10%2e5",
            "10\nCrawl-delay: bad",
            "bad\nCrawl-delay: 10",
        )
        for bad in bad_values:
            with self.subTest(bad=bad):
                robots_bad = f"User-agent: *\nCrawl-delay: {bad}\n".encode("utf-8")
                run_b, sender_b, _, sleep_b, rec_b = _open(
                    [_resp(200, robots_bad)],
                    allowed_pages=(p1, p2),
                )
                with self.assertRaises(T.FetchError) as ctx_b:
                    run_b.fetch(p1)
                self.assertEqual(ctx_b.exception.code, T.ROBOTS_UNREADABLE)
                self.assertEqual(len(sender_b.calls), 1)
                self.assertEqual(sleep_b.calls, [])
                self.assertEqual(len(rec_b), 1)
                with self.assertRaises(T.FetchError) as ctx_b2:
                    run_b.fetch(p2)
                self.assertEqual(ctx_b2.exception.code, T.ROBOTS_UNREADABLE)
                self.assertEqual(len(sender_b.calls), 1)

    @unittest.skipUnless(shutil.which("openssl"), "openssl command not found")
    def test_r2_c05_tls_cut_vs_proper_close_on_lengthless_body(self) -> None:
        tmpdir = tempfile.mkdtemp()
        key_path = os.path.join(tmpdir, "k.pem")
        crt_path = os.path.join(tmpdir, "c.pem")
        try:
            subprocess.run(
                [
                    "openssl",
                    "req",
                    "-x509",
                    "-newkey",
                    "rsa:2048",
                    "-nodes",
                    "-keyout",
                    key_path,
                    "-out",
                    crt_path,
                    "-days",
                    "1",
                    "-subj",
                    "/CN=alpha.example",
                    "-addext",
                    "subjectAltName=DNS:alpha.example",
                ],
                check=True,
                capture_output=True,
            )

            def serve_once(payload: bytes, *, proper_close: bool):
                srv = socket.socket()
                srv.bind(("127.0.0.1", 0))
                srv.listen(1)
                sctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                sctx.load_cert_chain(crt_path, key_path)

                def run():
                    s = None
                    try:
                        c, _ = srv.accept()
                        s = sctx.wrap_socket(c, server_side=True)
                        buf = b""
                        while b"\r\n\r\n" not in buf:
                            buf += s.recv(4096)
                        s.sendall(payload)
                        if proper_close:
                            try:
                                s.unwrap().close()
                            except ssl.SSLError:
                                pass
                        else:
                            socket.socket(fileno=s.detach()).close()
                            s = None
                    finally:
                        if s is not None:
                            try:
                                s.close()
                            except Exception:
                                pass
                        srv.close()

                t = threading.Thread(target=run, daemon=True)
                t.start()
                return srv.getsockname()[1], t

            def call_local_tls(port: int):
                seen = []

                def getaddrinfo(host_arg, port_arg, *a, **k):
                    seen.append((host_arg, port_arg))
                    if (host_arg, port_arg) != ("alpha.example", 443):
                        raise NetworkTripwireError("blocked getaddrinfo " + repr((host_arg, port_arg)))
                    return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", port))]

                def connect(self_sock, addr):
                    if not (isinstance(addr, tuple) and addr[:2] == ("127.0.0.1", port)):
                        raise NetworkTripwireError("blocked connect " + repr(addr))
                    return _socket.socket.connect(self_sock, addr)

                orig_ctx = ssl.create_default_context

                def ctx():
                    c = orig_ctx()
                    c.load_verify_locations(crt_path)
                    return c

                with (
                    mock.patch.object(socket, "getaddrinfo", getaddrinfo),
                    mock.patch.object(socket.socket, "connect", connect),
                    mock.patch.object(ssl, "create_default_context", ctx),
                ):
                    return T.HttpsSender()(
                        "alpha.example",
                        "/p",
                        "PlainFetcher/1.0",
                        5.0,
                        1024,
                        30.0,
                    ), seen

            # 1) Cut without close_notify on length-less body -> SendConnectionError with byte count, retried
            partial = b"partial"
            p1 = T.AllowedPage("alpha.example", "/p")
            clock = FakeClock()
            sleep = FakeSleep(clock)
            records = []
            ports_threads = [
                serve_once(
                    b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + partial,
                    proper_close=False,
                )
                for _ in range(3)
            ]
            send_idx = {"i": 0}

            def mixed_send(host, path, ua, timeout, max_body, deadline):
                if path == "/robots.txt":
                    return _resp(404, b"")
                port, th = ports_threads[send_idx["i"]]
                send_idx["i"] += 1
                try:
                    resp, seen = call_local_tls(port)
                    self.assertEqual(seen, [("alpha.example", 443)])
                    return resp
                finally:
                    th.join(5)
                    install_network_tripwire()

            run_tls = T.open_fetch_run(
                _settings(allowed_pages=(p1,), max_retries=2),
                send=mixed_send,
                clock=clock,
                sleep=sleep,
                record=records.append,
            )
            with self.assertRaises(T.FetchError) as ctx_cut:
                run_tls.fetch(p1)
            self.assertEqual(ctx_cut.exception.code, T.CONNECTION_ERROR)
            self.assertEqual(send_idx["i"], 3)
            self.assertEqual(sleep.calls, [5.0, 5.0, 10.0])
            self.assertEqual(
                [(r.attempt, r.status, r.failure_code, r.byte_count) for r in records],
                [
                    (1, 404, None, 0),
                    (1, None, T.CONNECTION_ERROR, len(partial)),
                    (2, None, T.CONNECTION_ERROR, len(partial)),
                    (3, None, T.CONNECTION_ERROR, len(partial)),
                ],
            )

            # 2) Proper TLS close_notify on length-less body -> complete 200 page
            port_ok, th_ok = serve_once(
                b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nwhole-page",
                proper_close=True,
            )
            try:
                res_ok, seen_ok = call_local_tls(port_ok)
            finally:
                th_ok.join(5)
                install_network_tripwire()
            self.assertEqual(seen_ok, [("alpha.example", 443)])
            self.assertEqual(res_ok.status, 200)
            self.assertEqual(res_ok.body, b"whole-page")

            # 3) Cut without close_notify BEFORE headers finish -> SendTLSError (not retried)
            port_pre, th_pre = serve_once(b"HTTP/1.1 200 OK\r\n", proper_close=False)
            try:
                with self.assertRaises(T.SendTLSError):
                    call_local_tls(port_pre)
            finally:
                th_pre.join(5)
                install_network_tripwire()
        finally:
            install_network_tripwire()
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_r2_c06_run_broken_on_clock_sleep_or_record_fault(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        pb = T.AllowedPage("beta.invalid", "/pb")
        unlisted = T.AllowedPage("alpha.example", "/unlisted")
        mark = "ZZMARKZZ"

        def assert_broken(run, sender, sent_expected: int) -> None:
            self.assertFalse(run._lock.locked())
            self.assertEqual(len(sender.calls), sent_expected)
            for target in (p1, pb, unlisted):
                with self.assertRaises(T.FetchError) as ctx_next:
                    run.fetch(target)
                self.assertEqual(ctx_next.exception.code, T.RUN_BROKEN)
                self.assertEqual(ctx_next.exception.args, (T.RUN_BROKEN,))
                self.assertIsNone(ctx_next.exception.__cause__)
                self.assertIsNone(ctx_next.exception.__context__)
                self.assertEqual(len(sender.calls), sent_expected)

        # 1) clock.monotonic() raises at wait(robots), _send_once start(robots), _send_once finally(robots), wait(page)
        for fail_on_call, expected_sends in ((1, 0), (2, 0), (3, 1), (4, 1)):
            with self.subTest(monotonic_fail_on=fail_on_call):
                clk = FakeClock()
                real_mono = clk.monotonic
                calls = {"n": 0}

                def flaky_mono():
                    calls["n"] += 1
                    if calls["n"] == fail_on_call:
                        raise RuntimeError(mark)
                    return real_mono()

                clk.monotonic = flaky_mono
                slp = FakeSleep(clk)
                recs = []
                snd = FakeSender([(_resp(404, b""), 1.0), (_resp(200, b"ok"), 1.0)], clock=clk)
                run = T.open_fetch_run(
                    _settings(allowed_pages=(p1, pb)),
                    send=snd,
                    clock=clk,
                    sleep=slp,
                    record=recs.append,
                )
                with self.assertRaises(T.FetchError) as ctx:
                    run.fetch(p1)
                self.assertEqual(ctx.exception.code, T.RUN_BROKEN)
                self.assertNotIn(
                    mark,
                    "".join(traceback.format_exception(type(ctx.exception), ctx.exception, ctx.exception.__traceback__)),
                )
                self.assertIsNone(ctx.exception.__cause__)
                self.assertIsNone(ctx.exception.__context__)
                assert_broken(run, snd, expected_sends)

        # 2) clock.monotonic() raises after sleep (inside wait loop)
        clk_w = FakeClock()
        real_w = clk_w.monotonic
        w_calls = {"n": 0}

        def flaky_after_sleep():
            w_calls["n"] += 1
            if w_calls["n"] == 5:  # 1:wait_r, 2:start_r, 3:end_r, 4:wait_p, 5:after_sleep_p
                raise OSError(mark)
            return real_w()

        clk_w.monotonic = flaky_after_sleep
        snd_w = FakeSender([(_resp(404, b""), 1.0), (_resp(200, b"ok"), 1.0)], clock=clk_w)
        run_w = T.open_fetch_run(
            _settings(allowed_pages=(p1, pb)),
            send=snd_w,
            clock=clk_w,
            sleep=FakeSleep(clk_w),
            record=lambda r: None,
        )
        with self.assertRaises(T.FetchError) as ctx_w:
            run_w.fetch(p1)
        self.assertEqual(ctx_w.exception.code, T.RUN_BROKEN)
        assert_broken(run_w, snd_w, 1)

        # 3) clock.utc_now() raises at start or in finally
        for fail_on_utc, exp_sent in ((1, 0), (2, 1)):
            with self.subTest(utc_fail_on=fail_on_utc):
                clk_u = FakeClock()
                real_utc = clk_u.utc_now
                u_calls = {"n": 0}

                def flaky_utc():
                    u_calls["n"] += 1
                    if u_calls["n"] == fail_on_utc:
                        raise ValueError(mark)
                    return real_utc()

                clk_u.utc_now = flaky_utc
                snd_u = FakeSender([(_resp(404, b""), 1.0), (_resp(200, b"ok"), 1.0)], clock=clk_u)
                run_u = T.open_fetch_run(
                    _settings(allowed_pages=(p1, pb)),
                    send=snd_u,
                    clock=clk_u,
                    sleep=FakeSleep(clk_u),
                    record=lambda r: None,
                )
                with self.assertRaises(T.FetchError) as ctx_u:
                    run_u.fetch(p1)
                self.assertEqual(ctx_u.exception.code, T.RUN_BROKEN)
                assert_broken(run_u, snd_u, exp_sent)

        # 4) sleep raises Exception -> RUN_BROKEN, later fetch sends nothing
        clk_s = FakeClock()
        snd_s = FakeSender([(_resp(404, b""), 1.0), (_resp(200, b"ok"), 1.0)], clock=clk_s)
        run_s = T.open_fetch_run(
            _settings(allowed_pages=(p1, pb)),
            send=snd_s,
            clock=clk_s,
            sleep=mock.Mock(side_effect=RuntimeError(mark)),
            record=lambda r: None,
        )
        with self.assertRaises(T.FetchError) as ctx_s:
            run_s.fetch(p1)
        self.assertEqual(ctx_s.exception.code, T.RUN_BROKEN)
        assert_broken(run_s, snd_s, 1)

        # 5) record raises Exception on robots record or page record -> RUN_BROKEN, robots never re-read
        for fail_on_rec, exp_sent in ((1, 1), (2, 2)):
            with self.subTest(rec_fail_on=fail_on_rec):
                clk_r = FakeClock()
                snd_r = FakeSender([(_resp(404, b""), 1.0), (_resp(200, b"ok"), 1.0)], clock=clk_r)
                r_calls = {"n": 0}

                def flaky_rec(_rec):
                    r_calls["n"] += 1
                    if r_calls["n"] == fail_on_rec:
                        raise RuntimeError(mark)

                run_r = T.open_fetch_run(
                    _settings(allowed_pages=(p1, pb)),
                    send=snd_r,
                    clock=clk_r,
                    sleep=FakeSleep(clk_r),
                    record=flaky_rec,
                )
                with self.assertRaises(T.FetchError) as ctx_r:
                    run_r.fetch(p1)
                self.assertEqual(ctx_r.exception.code, T.RUN_BROKEN)
                assert_broken(run_r, snd_r, exp_sent)

        # 6) KeyboardInterrupt and SystemExit from clock, sleep, or record still pass through
        for base_exc in (KeyboardInterrupt, SystemExit):
            for who in ("clock", "sleep", "record"):
                with self.subTest(base_exc=base_exc.__name__, who=who):
                    clk_k = FakeClock()
                    slp_k = FakeSleep(clk_k)
                    rec_k = []
                    snd_k = FakeSender([(_resp(404, b""), 1.0), (_resp(200, b"ok"), 1.0)], clock=clk_k)
                    if who == "clock":
                        clk_k.monotonic = mock.Mock(side_effect=base_exc())
                    elif who == "sleep":
                        slp_k = mock.Mock(side_effect=base_exc())
                    else:
                        rec_k = mock.MagicMock(side_effect=base_exc())
                    run_k = T.open_fetch_run(
                        _settings(allowed_pages=(p1,)),
                        send=snd_k,
                        clock=clk_k,
                        sleep=slp_k,
                        record=rec_k if who == "record" else rec_k.append,
                    )
                    with self.assertRaises(base_exc):
                        run_k.fetch(p1)
                    self.assertFalse(run_k._lock.locked())

    def test_r2_c07_n1_no_body_bytes_in_frames_and_n4_no_backslash_path(self) -> None:
        mark = b"ZZMARKZZ"

        def assert_no_mark_in_frames(exc: BaseException) -> None:
            tb = exc.__traceback__
            while tb is not None:
                for name, val in tb.tb_frame.f_locals.items():
                    if isinstance(val, (bytes, bytearray, memoryview)):
                        self.assertNotIn(mark, bytes(val), msg=f"leaked in {tb.tb_frame.f_code.co_name}:{name}")
                tb = tb.tb_next

        ft = FakeClock(mono=0.0)
        # N1 on SendBodyTooLarge (body > max_body_bytes)
        data_big = b"HTTP/1.1 200 OK\r\nContent-Length: 48\r\n\r\n" + mark * 6
        err_big = _run_https_sender(_TimedRawStream(data_big, ft), ft, max_body_bytes=10, deadline=30.0)
        self.assertIsInstance(err_big, T.SendBodyTooLarge)
        assert_no_mark_in_frames(err_big)

        # N1 on SendBodyTooLarge from wire limit via buffered wrapper / raw reader
        ft2 = FakeClock(mono=0.0)
        err_dl = _run_https_sender(
            _TimedRawStream(
                b"HTTP/1.1 200 OK\r\nContent-Length: 16\r\n\r\n" + mark * 2,
                ft2,
                step=8,
                tick=0.6,
                deadline=1.0,
            ),
            ft2,
            max_body_bytes=100,
            deadline=1.0,
        )
        self.assertIsInstance(err_dl, T.SendDeadlineExceeded)
        assert_no_mark_in_frames(err_dl)

        # N4: backslash refused in listed AllowedPage path before calling anything
        for bad_path in ("/a\\b", "\\", "/\\"):
            with self.subTest(bad_path=bad_path):
                called = []
                with self.assertRaises(T.FetchConfigError) as ctx_p:
                    T.open_fetch_run(
                        _settings(allowed_pages=(T.AllowedPage("alpha.example", bad_path),)),
                        send=lambda *a: called.append("send"),
                        clock=FakeClock(),
                        sleep=lambda s: called.append("sleep"),
                        record=lambda r: called.append("record"),
                    )
                self.assertEqual(ctx_p.exception.code, T.INVALID_PATH)
                self.assertEqual(called, [])

    def test_r2_c08_docstring_and_attack_mutant_killers(self) -> None:
        doc = T.__doc__ or ""
        for phrase in (
            "2026-12-22, the 11:15 AM block and the 12:55 PM block",
            "the owner's yes",
            "dry run",
            "the transport has no switch for it",
            "suppress_ragged_eofs=False",
            "crawl_delay_limit_seconds",
            "60",
            "label rule",
            "not an enforced bound on the whole request",
            "recorder callback after the final measurement",
            "resolver thread's start",
            "are not redacted",
            "redaction is the caller's job",
        ):
            self.assertIn(phrase, doc)
        self.assertNotIn("Slow-trickle response headers", doc)
        self.assertNotIn("reads `robots.txt` again", doc)

        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")

        # C9 killer: FetchRun body size re-check on injected sender response
        run_c9, sender_c9, _, _, rec_c9 = _open(
            [_resp(404, b""), _resp(200, b"x" * 11)],
            max_body_bytes=10,
            max_retries=2,
            allowed_pages=(p1,),
        )
        with self.assertRaises(T.FetchError) as ctx_c9:
            run_c9.fetch(p1)
        self.assertEqual(ctx_c9.exception.code, T.BODY_TOO_LARGE)
        self.assertEqual(len(sender_c9.calls), 2)
        self.assertEqual(rec_c9[-1].byte_count, 11)

        # X03 killer: negative bytes_received clamped to 0
        run_x03, _, _, _, rec_x03 = _open(
            [_resp(404, b""), T.SendConnectionError(bytes_received=-5)],
            max_retries=0,
            allowed_pages=(p1,),
        )
        with self.assertRaises(T.FetchError):
            run_x03.fetch(p1)
        self.assertEqual(rec_x03[-1].byte_count, 0)

        # X15 killer: redirect hops added to seen (/p1 -> /p2 -> /p2 -> REDIRECT_LOOP)
        run_x15, sender_x15, _, _, _ = _open(
            [
                _resp(404, b""),
                _resp(302, b"", headers=(("Location", "/p2"),)),
                _resp(302, b"", headers=(("Location", "/p2"),)),
            ],
            allowed_pages=(p1, p2),
        )
        with self.assertRaises(T.FetchError) as ctx_x15:
            run_x15.fetch(p1)
        self.assertEqual(ctx_x15.exception.code, T.REDIRECT_LOOP)
        self.assertEqual(len(sender_x15.calls), 3)

        # X19 killer: later longer Retry-After raises wait
        run_x19, _, _, sleep_x19, _ = _open(
            [
                _resp(404, b""),
                _resp(503, b"", headers=(("Retry-After", "7"),)),
                _resp(503, b"", headers=(("Retry-After", "20"),)),
                _resp(200, b"ok"),
            ],
            allowed_pages=(p1,),
        )
        self.assertEqual(run_x19.fetch(p1).body, b"ok")
        self.assertEqual(sleep_x19.calls, [5.0, 7.0, 20.0])

        # X24 killer: robotparser ValueError (e.g. oversized Request-rate) closes with ROBOTS_UNREADABLE
        run_x24, sender_x24, _, _, _ = _open(
            [_resp(200, b"User-agent: *\nRequest-rate: 1/" + b"9" * 5000 + b"\n")],
            allowed_pages=(p1,),
        )
        try:
            run_x24.fetch(p1)
            self.fail("expected FetchError(ROBOTS_UNREADABLE)")
        except T.FetchError as ctx_x24:
            self.assertEqual(ctx_x24.code, T.ROBOTS_UNREADABLE)
        except ValueError as exc:
            self.fail(f"uncoded exception escaped: {type(exc).__name__}")
        self.assertEqual(len(sender_x24.calls), 1)


class _MemRawR3(io.RawIOBase):
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        n = min(len(b), len(self._data) - self._pos)
        b[:n] = self._data[self._pos : self._pos + n]
        self._pos += n
        return n


class _MemSocketR3:
    def __init__(self, data: bytes, connect_log: list, timeout_log: list) -> None:
        self._data = data
        self._connect_log = connect_log
        self._timeout_log = timeout_log
        self.closed = False

    def settimeout(self, val: float | None) -> None:
        self._timeout_log.append(val)

    def setsockopt(self, *_a: object, **_k: object) -> None:
        return None

    def connect(self, addr: object) -> None:
        self._connect_log.append(addr)

    def makefile(self, *_a: object, **_k: object) -> io.BufferedReader:
        return io.BufferedReader(_MemRawR3(self._data))

    def sendall(self, _d: bytes) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class TestRound3FixesAndRules(unittest.TestCase):
    def test_r3_g1_bounded_name_lookup(self) -> None:
        # 1) Delaying stub at resolver boundary exceeding request_deadline_seconds stops by bound
        connect_calls: list = []
        handshake_calls: list = []
        stub_done = threading.Event()
        release_stub = threading.Event()
        self.addCleanup(release_stub.set)

        def slow_getaddrinfo(host, port, *a, **k):
            release_stub.wait(5.0)  # held until released; the 5 s only ends a sender with no bound
            stub_done.set()
            return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", 443))]

        def stub_connect(sock_self, addr):
            connect_calls.append(addr)
            raise OSError("stub connect refused")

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
            with (
                mock.patch.object(socket, "getaddrinfo", slow_getaddrinfo),
                mock.patch.object(socket.socket, "connect", stub_connect),
                mock.patch.object(socket, "create_connection", _REAL_CREATE_CONNECTION),
                mock.patch.object(ssl, "create_default_context", tracked_ctx),
            ):
                try:
                    res_dl = T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 2.0, 65536, 0.5)
                    self.fail(f"expected SendDeadlineExceeded, got {res_dl!r}")
                except T.SendDeadlineExceeded:
                    pass
                except T.SendError as exc:
                    self.fail(f"expected SendDeadlineExceeded, got {type(exc).__name__}")
            # Order of events, not a clock: the sender gave up while the resolver was still held.
            self.assertFalse(stub_done.is_set(), "the sender returned only after the resolver did")
            self.assertEqual(connect_calls, [])
            self.assertEqual(handshake_calls, [])
            release_stub.set()
            self.assertTrue(stub_done.wait(2.0))
            time.sleep(0.05)
            self.assertEqual(connect_calls, [])
            self.assertEqual(handshake_calls, [])
        finally:
            install_network_tripwire()

        # 2) Timely resolver stub proceeds (with socket.create_connection still tripwired)
        timely_connects: list = []
        timely_timeouts: list = []

        def timely_getaddrinfo(host, port, *a, **k):
            time.sleep(0.05)
            return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", 443))]

        def fake_socket(*a, **k):
            return _MemSocketR3(
                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok",
                timely_connects,
                timely_timeouts,
            )

        def fake_ctx():
            ctx = mock.MagicMock()
            ctx.wrap_socket.side_effect = lambda s, **_k: s
            return ctx

        try:
            with (
                mock.patch.object(socket, "getaddrinfo", timely_getaddrinfo),
                mock.patch.object(socket, "socket", fake_socket),
                mock.patch.object(ssl, "create_default_context", fake_ctx),
            ):
                try:
                    res = T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 2.0, 65536, 30.0)
                except T.SendError as exc:
                    self.fail(f"unexpected SendError: {type(exc).__name__}")
            self.assertEqual(res.status, 200)
            self.assertEqual(res.body, b"ok")
            self.assertEqual(timely_connects, [("127.0.0.1", 443)])
            # The socket's own time limits: the asked-for 2 s was set, and never a longer one or none at all.
            self.assertEqual({t for t in timely_timeouts if t is None or t >= 2.0}, {2.0})
        finally:
            install_network_tripwire()

        # 2b) Resolver failure (gaierror / empty list) within deadline maps to SendConnectionError without text
        for gai_outcome in (socket.gaierror("ZZMARKZZ"), []):
            with self.subTest(gai_outcome=gai_outcome):
                def failing_getaddrinfo(*_a, _out=gai_outcome, **_k):
                    if isinstance(_out, BaseException):
                        raise _out
                    return _out

                try:
                    with mock.patch.object(socket, "getaddrinfo", failing_getaddrinfo):
                        with self.assertRaises(T.SendConnectionError) as ctx_gai:
                            T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 2.0, 65536, 30.0)
                    self.assertEqual(ctx_gai.exception.args, ())
                    self.assertNotIn(
                        "ZZMARKZZ",
                        "".join(traceback.format_exception(type(ctx_gai.exception), ctx_gai.exception, ctx_gai.exception.__traceback__)),
                    )
                finally:
                    install_network_tripwire()

        # 2c) FetchRun with expired lookup in HttpsSender -> REQUEST_TOO_LONG (page) or ROBOTS_UNREADABLE (robots)
        p1 = T.AllowedPage("alpha.example", "/p1")
        for robots_via_sender, want_code, want_rec_count in (
            (False, T.REQUEST_TOO_LONG, 2),
            (True, T.ROBOTS_UNREADABLE, 1),
        ):
            with self.subTest(robots_via_sender=robots_via_sender):
                fr_release = threading.Event()
                self.addCleanup(fr_release.set)
                fr_lookups: list = []
                fr_noted = threading.Event()

                def fr_slow_getaddrinfo(host, port, *a, **k):
                    fr_lookups.append((host, port))
                    fr_noted.set()
                    fr_release.wait(1.0)
                    return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", 443))]

                real_sender = T.HttpsSender()
                fr_clock = FakeClock()
                fr_records: list = []

                def fr_send(host, path, ua, timeout, max_body, deadline):
                    if not robots_via_sender and path == "/robots.txt":
                        return _resp(404, b"")
                    return real_sender(host, path, ua, timeout, max_body, deadline)

                run_fr = T.open_fetch_run(
                    _settings(request_deadline_seconds=0.25, timeout_seconds=2.0, max_retries=2, allowed_pages=(p1,)),
                    send=fr_send,
                    clock=fr_clock,
                    sleep=FakeSleep(fr_clock),
                    record=fr_records.append,
                )
                try:
                    with mock.patch.object(socket, "getaddrinfo", fr_slow_getaddrinfo):
                        with self.assertRaises(T.FetchError) as ctx_fr:
                            run_fr.fetch(p1)
                    self.assertEqual(ctx_fr.exception.code, want_code)
                    self.assertTrue(fr_noted.wait(5.0), "the lookup was never called")
                    self.assertEqual(len(fr_lookups), 1)
                    self.assertEqual(len(fr_records), want_rec_count)
                    self.assertEqual(fr_records[-1].failure_code, T.REQUEST_TOO_LONG)
                    self.assertEqual(fr_records[-1].byte_count, 0)
                finally:
                    fr_release.set()
                    install_network_tripwire()

        # 3) Connection-phase overrun (SendTimeout or SendConnectionError > deadline) fails closed in FetchRun
        p1 = T.AllowedPage("alpha.example", "/p1")
        for err in (T.SendTimeout(), T.SendConnectionError()):
            with self.subTest(err=type(err).__name__):
                run, sender, _, sleep, records = _open(
                    [(_resp(404, b""), 1.0), (err, 30.01), (_resp(200, b"never"), 1.0)],
                    max_retries=2,
                    request_deadline_seconds=30.0,
                    allowed_pages=(p1,),
                )
                with self.assertRaises(T.FetchError) as ctx:
                    run.fetch(p1)
                self.assertEqual(ctx.exception.code, T.REQUEST_TOO_LONG)
                self.assertEqual(len(sender.calls), 2)
                self.assertEqual(sleep.calls, [5.0])
                self.assertEqual(records[-1].failure_code, T.REQUEST_TOO_LONG)

    def test_r3_g2_malformed_listed_path_refused(self) -> None:
        bad_paths = ("//[x/", "////a", "//a/b", "//", "///", "///a/b", "/%2f[x/", "/%2Ffoo", "/a/b%20c?x=1&y=2")
        for bad_path in bad_paths:
            with self.subTest(bad_path=bad_path):
                called: list = []
                clock = mock.MagicMock()
                clock.monotonic.side_effect = lambda: called.append("monotonic")
                clock.utc_now.side_effect = lambda: called.append("utc_now")
                with self.assertRaises(T.FetchConfigError) as ctx:
                    T.open_fetch_run(
                        _settings(allowed_pages=(T.AllowedPage("alpha.example", bad_path),)),
                        send=lambda *a: called.append("send"),
                        clock=clock,
                        sleep=lambda s: called.append("sleep"),
                        record=lambda r: called.append("record"),
                    )
                self.assertEqual(ctx.exception.args, (T.INVALID_PATH,))
                self.assertIsNone(ctx.exception.__cause__)
                self.assertIsNone(ctx.exception.__context__)
                self.assertEqual(called, [])

                with self.assertRaises(T.FetchConfigError) as ctx_cls:
                    T.FetchRun(
                        _settings(allowed_pages=(T.AllowedPage("alpha.example", bad_path),)),
                        send=lambda *a: called.append("send"),
                        clock=clock,
                        sleep=lambda s: called.append("sleep"),
                        record=lambda r: called.append("record"),
                    )
                self.assertEqual(ctx_cls.exception.args, (T.INVALID_PATH,))
                self.assertEqual(called, [])

        # Normal valid paths continue to work
        for ok_path in ("/", "/draws?y=2026", "/a/b_c?x=1&y=2"):
            with self.subTest(ok_path=ok_path):
                run = T.open_fetch_run(
                    _settings(allowed_pages=(T.AllowedPage("alpha.example", ok_path),)),
                    send=lambda *a: _resp(),
                    clock=FakeClock(),
                    sleep=lambda s: None,
                    record=lambda r: None,
                )
                self.assertIsInstance(run, T.FetchRun)

    def test_r3_g4_m38_robots_group_boundary(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p1")
        p2 = T.AllowedPage("alpha.example", "/p2")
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
                run, sender, _, sleep, _ = _open(
                    [_resp(200, body), _resp(200, b"a1"), _resp(200, b"a2")],
                    per_host_gap_seconds=5.0,
                    crawl_delay_limit_seconds=60.0,
                    allowed_pages=(p1, p2),
                )
                self.assertEqual(run.fetch(p1).body, b"a1")
                self.assertEqual(run.fetch(p2).body, b"a2")
                self.assertEqual(sleep.calls, [want_gap, want_gap])
                self.assertEqual(len(sender.calls), 3)

    def test_r3_g4_42_pre_read_deadline_boundary(self) -> None:
        head_only = b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n"
        payload = head_only + b"abcd"

        class BoundaryRaw(io.RawIOBase):
            def __init__(self, data: bytes, ft: FakeClock, step: int, first_tick: float, later_tick: float) -> None:
                self.data = data
                self.ft = ft
                self.step = step
                self.first_tick = first_tick
                self.later_tick = later_tick
                self.pos = 0
                self.read_start_times: list[float] = []

            def readable(self) -> bool:
                return True

            def readinto(self, b: bytearray | memoryview) -> int:
                self.read_start_times.append(self.ft.monotonic())
                self.ft.advance(self.first_tick if self.pos == 0 else self.later_tick)
                n = min(len(b), self.step, len(self.data) - self.pos)
                b[:n] = self.data[self.pos : self.pos + n]
                self.pos += n
                return n

        class BoundarySock:
            def __init__(self, raw: BoundaryRaw) -> None:
                self.raw = raw
                self.timeouts: list[float | None] = []

            def settimeout(self, val: float | None) -> None:
                self.timeouts.append(val)

            def makefile(self, *_a: object, **_k: object) -> io.BufferedReader:
                return io.BufferedReader(self.raw)

            def sendall(self, _d: bytes) -> None:
                return None

            def close(self) -> None:
                return None

        for later_tick in (0.1, 0.0):
            with self.subTest(later_tick=later_tick):
                ft = FakeClock(mono=0.0)
                raw = BoundaryRaw(payload, ft, step=len(head_only), first_tick=1.0, later_tick=later_tick)
                sock = BoundarySock(raw)

                class Conn(http.client.HTTPConnection):
                    def __init__(self, host, port=None, timeout=None, context=None):
                        super().__init__(host, port, timeout=timeout)

                    def connect(self):
                        self.sock = sock

                with (
                    mock.patch.object(http.client, "HTTPSConnection", Conn),
                    mock.patch.object(T, "time", types.SimpleNamespace(monotonic=ft.monotonic)),
                ):
                    try:
                        res = T.HttpsSender()("alpha.example", "/p", "PlainFetcher/1.0", 5.0, 100, 1.0)
                    except T.SendError as exc:
                        res = exc
                self.assertIsInstance(res, T.SendDeadlineExceeded)
                self.assertEqual(raw.read_start_times, [0.0])
                self.assertTrue(all(t is not None and t > 0 for t in sock.timeouts))


def _run_real_http_with_robots_spy(
    pages: tuple,
    fetch_sequence: tuple,
    robots_body: bytes,
    wire_responses: dict[str, bytes] | None = None,
) -> tuple[list, list[bytes], list[str]]:
    """Fetch fetch_sequence via real HttpsSender/http.client on an in-memory socket and spy on RuleLine.applies_to."""
    sent_request_lines: list[bytes] = []
    compared_paths: list[str] = []
    orig_applies = urllib.robotparser.RuleLine.applies_to

    def spy_applies(rule_self, filename: str) -> bool:
        compared_paths.append(filename)
        return orig_applies(rule_self, filename)

    class _MemCaptureSock:
        def __init__(self, path_key: str) -> None:
            self._raw_buf = bytearray()
            self._path_key = path_key

        def sendall(self, data: bytes | bytearray | memoryview) -> None:
            self._raw_buf.extend(data)

        def makefile(self, *_a: object, **_k: object) -> io.BufferedReader:
            req_line = bytes(self._raw_buf).split(b"\r\n", 1)[0]
            sent_request_lines.append(req_line)
            if wire_responses is not None:
                payload = wire_responses[self._path_key]
            else:
                payload = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"
            return io.BufferedReader(io.BytesIO(payload))

        def settimeout(self, _val: float | None) -> None:
            return None

        def close(self) -> None:
            return None

    current_path = {"path": ""}

    class _CaptureConn(http.client.HTTPConnection):
        def __init__(self, host, port=None, timeout=None, context=None):
            super().__init__(host, port, timeout=timeout)

        def connect(self):
            self.sock = _MemCaptureSock(current_path["path"])

    real_sender = T.HttpsSender()

    def dispatch_send(host, path, ua, timeout, max_body, deadline):
        if path == "/robots.txt":
            return _resp(200, robots_body)
        current_path["path"] = path
        return real_sender(host, path, ua, timeout, max_body, deadline)

    clock = FakeClock()
    cap = max(20, len(fetch_sequence) + 10)
    run = T.open_fetch_run(
        _settings(
            allowed_pages=pages,
            run_request_cap=cap,
            host_request_cap=cap,
        ),
        send=dispatch_send,
        clock=clock,
        sleep=FakeSleep(clock),
        record=lambda r: None,
    )
    results = []
    with (
        mock.patch.object(http.client, "HTTPSConnection", _CaptureConn),
        mock.patch.object(urllib.robotparser.RuleLine, "applies_to", spy_applies),
    ):
        for fetch_page in fetch_sequence:
            results.append(run.fetch(fetch_page))
    return results, sent_request_lines, compared_paths


class TestRound4R1EncodedSeparators(unittest.TestCase):
    def test_r4_r1_refused_encoded_separators_and_paired_allowed_request_lines(self) -> None:
        refused_paths = (
            "/data%2Fpublic",
            "/data%2fpublic",
            "/data?key=1%26view=public",
            "/redir%2Ftarget",
            "/a%3Fb=1",
            "/a%3fb=1",
            "/a%23frag",
            "/a?k%3D1",
            "/a?k%3d1",
            "/a%3Bfoo",
            "/a%3bfoo",
            "/a%25b",
            "/data%252Fpublic",
            "/a%5Cb",
            "/a%5cb",
            "/a/b%20c",
        )
        for bad_path in refused_paths:
            with self.subTest(bad_path=bad_path):
                called: list[str] = []
                clock = mock.MagicMock()
                clock.monotonic.side_effect = lambda: called.append("monotonic")
                clock.utc_now.side_effect = lambda: called.append("utc_now")
                for opener in (T.open_fetch_run, T.FetchRun):
                    with self.assertRaises(T.FetchConfigError) as ctx:
                        opener(
                            _settings(allowed_pages=(T.AllowedPage("alpha.example", bad_path),)),
                            send=lambda *a: called.append("send"),
                            clock=clock,
                            sleep=lambda s: called.append("sleep"),
                            record=lambda r: called.append("record"),
                        )
                    self.assertEqual(ctx.exception.args, (T.INVALID_PATH,))
                    self.assertIsNone(ctx.exception.__cause__)
                    self.assertIsNone(ctx.exception.__context__)
                    self.assertEqual(called, [])

        # A listed redirect target carrying an encoded separator is also refused at validation.
        called_redir: list[str] = []
        with self.assertRaises(T.FetchConfigError) as ctx_redir:
            T.open_fetch_run(
                _settings(
                    allowed_pages=(
                        T.AllowedPage("alpha.example", "/start"),
                        T.AllowedPage("alpha.example", "/redir%2Ftarget"),
                    )
                ),
                send=lambda *a: called_redir.append("send"),
                clock=FakeClock(),
                sleep=lambda s: called_redir.append("sleep"),
                record=lambda r: called_redir.append("record"),
            )
        self.assertEqual(ctx_redir.exception.args, (T.INVALID_PATH,))
        self.assertIsNone(ctx_redir.exception.__cause__)
        self.assertIsNone(ctx_redir.exception.__context__)
        self.assertEqual(called_redir, [])

        # Runtime redirect to an unlisted encoded-separator path is refused as REDIRECT_NOT_LISTED.
        p_start = T.AllowedPage("alpha.example", "/start")
        p_redir_ok = T.AllowedPage("alpha.example", "/redir/target")
        run_unlisted, sender_unlisted, _, _, _ = _open(
            [
                _resp(404, b""),
                _resp(302, b"", headers=(("Location", "/redir%2Ftarget"),)),
            ],
            allowed_pages=(p_start, p_redir_ok),
        )
        with self.assertRaises(T.FetchError) as ctx_unlisted:
            run_unlisted.fetch(p_start)
        self.assertEqual(ctx_unlisted.exception.code, T.REDIRECT_NOT_LISTED)
        self.assertEqual(len(sender_unlisted.calls), 2)

        # Paired allowed cases via real http.client on an in-memory socket, checking reader target == request line.
        def fetch_with_real_http(
            pages: tuple,
            fetch_page,
            robots_body: bytes,
            wire_responses: dict[str, bytes],
        ) -> tuple[object, list[str], list[str]]:
            results, raw_lines, compared_paths = _run_real_http_with_robots_spy(
                pages,
                (fetch_page,),
                robots_body,
                wire_responses,
            )
            return results[0], [line.decode("ascii") for line in raw_lines], compared_paths

        # 1) Beta reproduction 1 (allowed pair): /data/public with Allow: /data/public + Disallow: /data
        p_data_pub = T.AllowedPage("alpha.example", "/data/public")
        page1, req_lines1, cmp1 = fetch_with_real_http(
            (p_data_pub,),
            p_data_pub,
            b"User-agent: *\nAllow: /data/public\nDisallow: /data\n",
            {"/data/public": b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"},
        )
        self.assertEqual(page1.body, b"ok")
        self.assertEqual(req_lines1, ["GET /data/public HTTP/1.1"])
        self.assertEqual(cmp1, ["/data/public"])
        self.assertEqual(req_lines1[0].split(" ")[1], cmp1[-1])

        # With Allow removed, /data/public is ROBOTS_DISALLOWED and sends nothing for the page.
        run_dis, sender_dis, _, _, _ = _open(
            [_resp(200, b"User-agent: *\nDisallow: /data\n")],
            allowed_pages=(p_data_pub,),
        )
        with self.assertRaises(T.FetchError) as ctx_dis:
            run_dis.fetch(p_data_pub)
        self.assertEqual(ctx_dis.exception.code, T.ROBOTS_DISALLOWED)
        self.assertEqual(len(sender_dis.calls), 1)

        # 2) Beta reproduction 2 (allowed pair): /data?key=1&view=public
        p_query = T.AllowedPage("alpha.example", "/data?key=1&view=public")
        page2, req_lines2, cmp2 = fetch_with_real_http(
            (p_query,),
            p_query,
            b"User-agent: *\nAllow: /data?key=1&view=public\nDisallow: /data\n",
            {"/data?key=1&view=public": b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nqk"},
        )
        self.assertEqual(page2.body, b"qk")
        self.assertEqual(req_lines2, ["GET /data?key=1&view=public HTTP/1.1"])
        self.assertEqual(cmp2, ["/data%3Fkey%3D1%26view%3Dpublic"])
        self.assertEqual(urllib.parse.unquote(cmp2[-1]), req_lines2[0].split(" ")[1])

        run_q_dis, sender_q_dis, _, _, _ = _open(
            [_resp(200, b"User-agent: *\nDisallow: /data\n")],
            allowed_pages=(p_query,),
        )
        with self.assertRaises(T.FetchError) as ctx_q_dis:
            run_q_dis.fetch(p_query)
        self.assertEqual(ctx_q_dis.exception.code, T.ROBOTS_DISALLOWED)
        self.assertEqual(len(sender_q_dis.calls), 1)

        # 3) Non-decodable percent sequence (%zz) passes step 1 and sends exact path vs quoted reader target.
        p_nondec = T.AllowedPage("alpha.example", "/a/b%zz")
        page_sp, req_lines_sp, cmp_sp = fetch_with_real_http(
            (p_nondec,),
            p_nondec,
            b"User-agent: *\nAllow: /a/b%zz\nDisallow: /a\n",
            {"/a/b%zz": b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nsp"},
        )
        self.assertEqual(page_sp.body, b"sp")
        self.assertEqual(req_lines_sp, ["GET /a/b%zz HTTP/1.1"])
        self.assertEqual(cmp_sp, ["/a/b%25zz"])
        self.assertEqual(urllib.parse.quote(req_lines_sp[0].split(" ")[1]), cmp_sp[-1])

        # 4) Listed redirect target (allowed pair): /start -> /redir/target
        page_redir, req_lines_r, cmp_r = fetch_with_real_http(
            (p_start, p_redir_ok),
            p_start,
            b"User-agent: *\nAllow: /start\nAllow: /redir/target\nDisallow: /redir\n",
            {
                "/start": b"HTTP/1.1 302 Found\r\nLocation: /redir/target\r\nContent-Length: 0\r\n\r\n",
                "/redir/target": b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nfinal",
            },
        )
        self.assertEqual(page_redir.path, "/redir/target")
        self.assertEqual(page_redir.body, b"final")
        self.assertEqual(
            req_lines_r,
            ["GET /start HTTP/1.1", "GET /redir/target HTTP/1.1"],
        )
        self.assertEqual(req_lines_r[0].split(" ")[1], "/start")
        self.assertEqual(req_lines_r[1].split(" ")[1], "/redir/target")
        self.assertIn("/start", cmp_r)
        self.assertIn("/redir/target", cmp_r)


class TestRound4R2RobotsTracebackLeak(unittest.TestCase):
    def test_r4_r2_malformed_robots_rule_has_no_context_or_marker_and_closes_host(self) -> None:
        p1 = T.AllowedPage("alpha.example", "/p")
        p2 = T.AllowedPage("alpha.example", "/p2")
        marker = "ROBOTS_MARKER"
        robots_body = f"User-agent: *\nDisallow: //[{marker}]/\n".encode("utf-8")
        run, sender, _, sleep, records = _open(
            [_resp(200, robots_body), _resp(200, b"page")],
            allowed_pages=(p1, p2),
        )
        tb_text = ""
        try:
            run.fetch(p1)
            self.fail("expected FetchError(ROBOTS_UNREADABLE)")
        except T.FetchError as exc:
            tb_text = traceback.format_exc()
            self.assertEqual(exc.code, T.ROBOTS_UNREADABLE)
            self.assertEqual(exc.args, (T.ROBOTS_UNREADABLE,))
            self.assertIsNone(exc.__cause__)
            self.assertIsNone(exc.__context__)
            self.assertNotIn(marker, repr(exc))
            self.assertNotIn(marker, str(exc))
        self.assertNotIn(marker, tb_text)
        self.assertEqual([(h, p) for h, p, _, _ in sender.calls], [("alpha.example", "/robots.txt")])
        self.assertEqual(sleep.calls, [])
        self.assertEqual(len(records), 1)
        self.assertNotIn(marker, repr(records))

        # Host remains closed on a second call without sending anything.
        try:
            run.fetch(p2)
            self.fail("expected FetchError(ROBOTS_UNREADABLE)")
        except T.FetchError as exc2:
            self.assertEqual(exc2.code, T.ROBOTS_UNREADABLE)
            self.assertEqual(exc2.args, (T.ROBOTS_UNREADABLE,))
            self.assertIsNone(exc2.__cause__)
            self.assertIsNone(exc2.__context__)
        self.assertEqual(len(sender.calls), 1)

    def test_r4_r2_timed_counting_reader_timeout_raises_outside_except(self) -> None:
        marker = "HOST_OR_PATH_MARKER"

        class _TimeoutRaw(io.RawIOBase):
            def readable(self) -> bool:
                return True

            def readinto(self, _b) -> int:
                raise TimeoutError(marker)

        class _TimeoutFp:
            def read(self, _n: int = -1) -> bytes:
                raise socket.timeout(marker)

            def read1(self, _n: int = -1) -> bytes:
                raise socket.timeout(marker)

            def readline(self, _n: int = -1) -> bytes:
                raise socket.timeout(marker)

            def readinto(self, _b) -> int:
                raise socket.timeout(marker)

            def close(self) -> None:
                return None

        sock = mock.MagicMock()
        state = T._ReadGuardState(
            start_mono=time.monotonic(),
            timeout_seconds=10.0,
            request_deadline_seconds=1.0,
            wire_limit_bytes=1024,
        )
        raw_reader = T._TimedCountingRawReader(sock, _TimeoutRaw(), state)
        buf_reader = T._TimedCountingBufferedIO(_TimeoutFp(), sock, state)
        for op in (
            lambda: raw_reader.readinto(bytearray(4)),
            lambda: buf_reader.read(4),
            lambda: buf_reader.read1(4),
            lambda: buf_reader.readline(4),
            lambda: buf_reader.readinto(bytearray(4)),
        ):
            tb_text = ""
            try:
                op()
                self.fail("expected SendDeadlineExceeded")
            except T.SendDeadlineExceeded as exc:
                tb_text = traceback.format_exc()
                self.assertEqual(exc.args, ())
                self.assertIsNone(exc.__cause__)
                self.assertIsNone(exc.__context__)
            self.assertNotIn(marker, tb_text)


class TestRound5Step1PathRuleAndProperty(unittest.TestCase):
    def _assert_refused_silently(self, path: str, *, others: tuple[str, ...] = ()) -> None:
        called: list[str] = []
        clock = mock.MagicMock()
        clock.monotonic.side_effect = lambda: called.append("monotonic")
        clock.utc_now.side_effect = lambda: called.append("utc_now")
        pages = tuple(T.AllowedPage("alpha.example", p) for p in (*others, path))
        for opener in (T.open_fetch_run, T.FetchRun):
            with self.assertRaises(T.FetchConfigError, msg=f"expected INVALID_PATH for {path!r}") as ctx:
                opener(
                    _settings(allowed_pages=pages),
                    send=lambda *a: called.append("send"),
                    clock=clock,
                    sleep=lambda s: called.append("sleep"),
                    record=lambda r: called.append("record"),
                )
            self.assertEqual(ctx.exception.args, (T.INVALID_PATH,))
            self.assertIsNone(ctx.exception.__cause__)
            self.assertIsNone(ctx.exception.__context__)
            self.assertEqual(called, [])

    def _assert_accepted_matches_reader_and_wire(
        self,
        paths: tuple[str, ...],
        seen_compared: dict[str, str],
    ) -> None:
        unique_paths = tuple(dict.fromkeys(paths))
        pages = tuple(T.AllowedPage("alpha.example", p) for p in unique_paths)
        fetch_seq = tuple(T.AllowedPage("alpha.example", p) for p in paths)
        results, req_lines, compared_paths = _run_real_http_with_robots_spy(
            pages,
            fetch_seq,
            b"User-agent: *\nAllow: /\n",
        )
        self.assertEqual(len(results), len(paths))
        self.assertEqual(len(req_lines), len(paths))
        self.assertEqual(len(compared_paths), len(paths))
        for path, res, wire_line, cmp_str in zip(paths, results, req_lines, compared_paths):
            self.assertEqual(res.status, 200)
            self.assertEqual(res.path, path)
            # 1. Real reader comparison string equals urllib.parse.quote(path)
            self.assertEqual(cmp_str, urllib.parse.quote(path), msg=f"reader mismatch for {path!r}")
            # 2. Request line sent via real http.client carries path byte for byte
            expected_wire = b"GET " + path.encode("ascii") + b" HTTP/1.1"
            self.assertEqual(wire_line, expected_wire, msg=f"wire mismatch for {path!r}")
            # 3. No two different accepted paths give the same compared string
            prev = seen_compared.get(cmp_str)
            if prev is not None:
                self.assertEqual(prev, path, msg=f"collision {cmp_str!r}: {prev!r} vs {path!r}")
            else:
                seen_compared[cmp_str] = path

    def test_r5_r51_fixed_refused_and_accepted_cases_with_real_reader_and_wire(self) -> None:
        eight_escapes = tuple(
            esc
            for ch in "/?#&=;%\\"
            for esc in sorted({f"%{ord(ch):02X}", f"%{ord(ch):02x}"})
        )
        refused_fixed = (
            tuple(f"/a{esc}b" for esc in eight_escapes)
            + (
                "/pri%09vate",
                "/pri%0Avate",
                "/pri%0avate",
                "/pri%0Dvate",
                "/pri%0dvate",
                "/d?key=1%0D%0A2",
                "/q?x=a%2Bb",
                "/a%3Ab",
                "/a%40b",
                "/a%2Cb",
                "/a%5Bb",
                "/a%5Db",
                "/doc%ff",
                "/doc%c0%af",
                "/a%20b",
                "/a%C3%A9",
                "/pub/%2e%2e/private",
                "/a%20b%2Fc",
                "/a?",
                "/?",
                "/a;",
                "/a;?x=1",
            )
        )
        for bad_path in refused_fixed:
            with self.subTest(refused=bad_path):
                self._assert_refused_silently(bad_path)
                self._assert_refused_silently(bad_path, others=("/start",))

        accepted_fixed = (
            "/p",
            "/a/b.html",
            "/d?date=12/22/2026&x=1",
            "/a%zz",
        )
        seen_compared: dict[str, str] = {}
        self._assert_accepted_matches_reader_and_wire(accepted_fixed, seen_compared)

    def test_r5_r52_property_5000_random_paths_against_real_reader_and_wire(self) -> None:
        seed = 20261222
        num_draws = 6000
        rng = random.Random(seed)
        upper_escapes = [f"%{b:02X}" for b in range(256)]
        lower_escapes = [f"%{b:02x}" for b in range(256)]
        all_escapes = upper_escapes + lower_escapes
        doubled_escapes = ("%252F", "%252f", "%2509", "%253F", "%253f", "%2525", "%25zz")
        broken_escapes = ("%", "%z", "%zz", "%2", "%2z", "%G0", "%0g")
        plain_segs = ("p", "a", "b.html", "pub", "private", "d", "12", "22", "2026", "a-b_c~d")
        dot_segs = (".", "..", "v1.0", "a.b")
        special_tokens = (":", "+", ";", "a:b", "a+b", "k=v")
        query_vals = ("1", "12/22/2026", "a+b", "a:b", "x;1", "ok")

        drawn: list[str] = []
        seen_tokens: set[str] = set()
        for _ in range(num_draws):
            if rng.random() < 0.42:
                prefix = "//" if rng.random() < 0.04 else "/"
                seg_pool = plain_segs + dot_segs + special_tokens + broken_escapes
                n_segs = 0 if rng.random() < 0.04 else rng.randint(1, 3)
                parts = [rng.choice(seg_pool) for _ in range(n_segs)]
                path = prefix + "/".join(parts)
                if rng.random() < 0.15:
                    path += rng.choice((";", ";p=1", ";k=v"))
                if rng.random() < 0.35:
                    if rng.random() < 0.28:
                        path += "?"
                    else:
                        q_pairs = [
                            f"{rng.choice(('k', 'x', 'date', 'p:1'))}={rng.choice(query_vals + broken_escapes)}"
                            for _ in range(rng.randint(1, 2))
                        ]
                        path += "?" + "&".join(q_pairs)
            else:
                prefix = "//" if rng.random() < 0.03 else "/"
                mixed_pool = plain_segs + dot_segs + special_tokens + broken_escapes + doubled_escapes
                parts = []
                for _ in range(rng.randint(1, 3)):
                    esc = rng.choice(all_escapes)
                    seen_tokens.add(esc)
                    parts.append(rng.choice(mixed_pool) + esc + rng.choice(("", rng.choice(plain_segs))))
                path = prefix + "/".join(parts)
                if rng.random() < 0.40:
                    if rng.random() < 0.20:
                        path += "?"
                    else:
                        esc_q = rng.choice(all_escapes)
                        seen_tokens.add(esc_q)
                        path += f"?{rng.choice(('k', 'x'))}={rng.choice(query_vals)}{esc_q}"
            drawn.append(path)

        self.assertGreaterEqual(len(drawn), 5000)
        self.assertTrue(set(all_escapes).issubset(seen_tokens))

        accepted_paths: list[str] = []
        refused_paths: list[str] = []
        for path in drawn:
            called: list[str] = []
            try:
                T.open_fetch_run(
                    _settings(allowed_pages=(T.AllowedPage("alpha.example", path),)),
                    send=lambda *a: called.append("send"),
                    clock=FakeClock(),
                    sleep=lambda s: called.append("sleep"),
                    record=lambda r: called.append("record"),
                )
                accepted_paths.append(path)
            except T.FetchConfigError as exc:
                self.assertEqual(exc.args, (T.INVALID_PATH,), msg=f"bad error for {path!r}: {exc.args}")
                self.assertIsNone(exc.__cause__)
                self.assertIsNone(exc.__context__)
                self.assertEqual(called, [])
                refused_paths.append(path)

        print(
            f"R5.2 property test: seed={seed}, drawn={len(drawn)}, "
            f"accepted={len(accepted_paths)}, refused={len(refused_paths)}",
            flush=True,
        )
        self.assertGreaterEqual(len(accepted_paths), 500)
        self.assertGreaterEqual(len(refused_paths), 500)

        seen_compared: dict[str, str] = {}
        self._assert_accepted_matches_reader_and_wire(tuple(accepted_paths), seen_compared)

    def test_r5_r53_x24_catch_does_not_swallow_unrelated_oserror(self) -> None:
        tc = TestRound2FixesAndRules("test_r2_c08_docstring_and_attack_mutant_killers")
        with mock.patch.object(
            urllib.robotparser.RobotFileParser,
            "parse",
            side_effect=OSError("unrelated error in X24"),
        ):
            with self.assertRaises(OSError):
                tc.test_r2_c08_docstring_and_attack_mutant_killers()


if __name__ == "__main__":
    unittest.main()
