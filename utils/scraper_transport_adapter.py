#!/usr/bin/env python3
"""utils/scraper_transport_adapter.py - the scraper's fetch transport (M1 item 4).

Joins two landed parts whose forms differ: daily3_scraper.py asks for `open_run(limits, allowed)`,
`fetch(host, path) -> FetchOutcome` and `records()`; utils/scraper_fetch_transport.py takes
`FetchSettings`, returns a page or raises a coded error, and calls back with one record for each
request. Gap, caps, retries, waits, robots and redirects are the transport's; nothing here adds
one. `open_run` checks every setting and sends nothing. The one refusal here: a page that came from
another address than the one asked for (a redirect inside the list) is not read under this name.

With `waits` (a private file) the run also remembers for each host until when it must be left alone,
and holds to it what earlier runs left there. The caller holds the run lock from open_run to the last
fetch. No file: a first run. A file that cannot be read: the longest ruled wait for every host.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from utils import scraper_fetch_transport as T
from utils import scraper_guards as G
from utils.scraper_config import LONGEST_WAIT, ConfigError
from utils.scraper_sources import FetchOutcome


REDIRECTED = "REDIRECTED_TO_OTHER_PAGE"


def fetch_settings(limits, allowed) -> T.FetchSettings:
    """The scraper's settings under the transport's names. `requests_at_once_per_host` has no
    counterpart: the transport sends one request at a time in the whole run."""
    return T.FetchSettings(
        user_agent=limits["user_agent"],
        per_host_gap_seconds=limits["min_gap_seconds"],
        run_request_cap=limits["run_request_cap"],
        host_request_cap=limits["host_request_cap"],
        timeout_seconds=limits["timeout_seconds"],
        max_retries=limits["max_retries"],
        backoff_start_seconds=limits["backoff_start_seconds"],
        backoff_ceiling_seconds=limits["backoff_ceiling_seconds"],
        retry_after_limit_seconds=limits["retry_after_limit_seconds"],
        allowed_pages=tuple(T.AllowedPage(h, p) for h, p in allowed),
        max_body_bytes=limits["max_page_bytes"],
        request_deadline_seconds=limits["request_deadline_seconds"],
        crawl_delay_limit_seconds=limits["crawl_delay_limit_seconds"])


class _HostWaits:
    """Until when each host is left alone, as clock time.
    It reads and seeds the transport's own per-host times (the four `_host_...`/`_closed_hosts`
    fields named here), so that the transport alone waits, before every request, also a redirect's."""
    SCHEMA = "tfm.scraper_6p2.host_waits.v1"

    def __init__(self, path, run, settings, clock):
        self.path, self.run, self.settings, self.clock = Path(path), run, settings, clock
        now = self._now()
        # a clock set back must not make a wait without end
        latest = now + max(LONGEST_WAIT, settings.per_host_gap_seconds)
        hosts = {p.host for p in settings.allowed_pages}
        try:
            o = json.loads(self.path.read_bytes())
            if o["schema"] != self.SCHEMA or any(
                    type(t) not in (int, float) or not math.isfinite(t) for t in o["until"].values()):
                raise ValueError
            self.until = {h: min(t, latest) for h, t in o["until"].items()}
        except FileNotFoundError:
            self.until = {}
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
            self.until = dict.fromkeys(hosts, latest)
        mono = float(clock.monotonic())
        for h in hosts & set(self.until):
            run._host_retry_after_mono[h] = mono + self.until[h] - now
        self.save()                            # a file that cannot be written stops the run here

    def _now(self):
        return self.clock.utc_now().timestamp()

    def save(self):
        now, mono, run, s = self._now(), float(self.clock.monotonic()), self.run, self.settings
        for h, end in run._host_last_end_mono.items():
            left_at = max(end + run._host_gap_seconds.get(h, s.per_host_gap_seconds),
                          run._host_retry_after_mono.get(h, end))
            # a site that asked for more than the limit was closed: it gets the limit
            left_at = max(left_at, end + {
                T.RETRY_AFTER_TOO_LONG: s.retry_after_limit_seconds,
                T.CRAWL_DELAY_TOO_LONG: s.crawl_delay_limit_seconds}.get(run._closed_hosts.get(h), 0))
            self.until[h] = now + left_at - mono
        self.until = {h: t for h, t in self.until.items() if t > now}
        G.write_durable(self.path, G.dump({"schema": self.SCHEMA, "until": self.until}))


class _Run:
    def __init__(self, settings, send, clock, sleep, waits=None):
        self._clock, self._sent, self._waits = clock, [], None

        def record(r):
            self._sent.append(r)
            self._save()

        def pause(seconds):                    # a Retry-After is on disk before it is waited for
            self._save()
            sleep(seconds)

        def sending(host, *rest):              # a run killed inside the request leaves its wait too
            self._run._host_last_end_mono[host] = float(clock.monotonic())
            self._save()
            return send(host, *rest)
        self._run = T.open_fetch_run(settings, send=sending, clock=clock, sleep=pause, record=record)
        if waits is not None:
            self._waits = _HostWaits(waits, self._run, settings, clock)

    def _save(self):
        if self._waits is not None:
            self._waits.save()

    def fetch(self, host, path) -> FetchOutcome:
        try:
            return self._fetch(host, path)
        finally:
            self._save()                       # the site's crawl delay is known only now

    def _fetch(self, host, path) -> FetchOutcome:
        before = len(self._sent)
        try:
            page = self._run.fetch(T.AllowedPage(host, path))
        except T.FetchError as e:
            code = e.code
        else:
            if (page.host, page.path) == (host, path):
                return FetchOutcome(True, page.dispatched_at.timestamp(), page.body, None)
            code = REDIRECTED
        # the request that failed, or now when none was sent (a cap, a closed host)
        t = self._sent[-1].dispatched_at if len(self._sent) > before else self._clock.utc_now()
        return FetchOutcome(False, t.timestamp(), None, code)

    def records(self):
        return [{"host": r.host, "path": r.path, "status": r.status,
                 "time": r.dispatched_at.timestamp(), "bytes": r.byte_count} for r in self._sent]


class TransportAdapter:
    """What daily3_scraper.main() puts into Env.transport. Tests pass a stand-in sender."""

    def __init__(self, send=None, clock=None, sleep=time.sleep):
        self._send, self._clock, self._sleep = send, clock, sleep

    def open_run(self, limits, allowed, waits=None) -> _Run:
        try:
            return _Run(fetch_settings(limits, allowed), self._send or T.HttpsSender(),
                        self._clock or T.SystemClock(), self._sleep, waits)
        except T.FetchConfigError as e:
            code = e.code
        raise ConfigError(["transport." + code])
