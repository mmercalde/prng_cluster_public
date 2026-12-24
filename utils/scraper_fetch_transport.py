#!/usr/bin/env python3
"""utils/scraper_fetch_transport.py - polite HTTPS fetch transport for 6-P2 scraper.

Governing text: 6-P2 scraper brief REV9 sections 7 and 15.1 (gates G-POLITE and
G-NO-NETWORK-TRIPS), owner 2026-12-10 10:57 AM and 1:43 PM, owner 2026-12-22 9:35 AM,
and owner 2026-12-22, the 11:15 AM block and the 12:55 PM block.

The rules, as built:
1. Settings (`FetchSettings`, `AllowedPage`) carry no code defaults. Missing cap,
   per-call timeout, `max_body_bytes`, or `request_deadline_seconds` (`None`) raises
   `CAP_OR_TIMEOUT_NOT_SET`. Wrong types, `bool`, NaN/inf, invalid bounds, empty page
   list, single-label hosts without a dot, `inet_aton`-parseable IPv4 forms, or
   non-ASCII/control-char hosts/paths/agent (and backslashes, leading '//', or
   unquoted authority forms in paths) fail in `FetchRun.__init__` and `open_fetch_run`
   before any dependency is called. A listed path (or listed redirect target) is
   accepted only when `urllib.robotparser`'s decode-and-re-parse step (`unquote`,
   `urlparse`, `urlunparse` of path/params/query/fragment) returns it unchanged,
   otherwise `INVALID_PATH`; as a cost, no decodable percent-escape (such as `%20` or
   `%C3%A9`) or trailing empty `?`/`;` can be listed, while non-decodable strings such
   as `/a%zz` stay accepted.
2. `FetchRun.fetch(page)` fails closed with `RUN_BROKEN` if an earlier clock, sleep,
   or record fault broke the run; otherwise requires `type(page) is AllowedPage`, then
   checks in order: listed in `allowed_pages` (`NOT_LISTED`), host not closed for this
   run (returns closing code), host `robots.txt` read once per run and allowed, then
   page fetch.
3. One run lock serializes the full `fetch` call. Per-host monotonic gap is kept from
   the end of one request to the start of the next to that host (robots, retries, hops).
   `Sleep` re-reads monotonic time in a loop until the wait finishes; if the clock does
   not advance after a sleep, it stops with `CLOCK_STUCK` and sends nothing.
4. Run and host caps are checked just before each send (`RUN_CAP_REACHED`,
   `HOST_CAP_REACHED`); every sent request counts, including robots, retries, hops,
   and failed attempts.
5. At most `max_retries` (0-2) per page fetch across all hops; `robots.txt` has its own
   `max_retries` budget. Retry only timeout, connection error, 429, and 500-599 with
   exponential backoff capped at `backoff_ceiling_seconds`. Never retry TLS, 4xx!=429,
   `BODY_TOO_LARGE`, `REQUEST_TOO_LONG`, `SEND_FAILED`, or `RUN_BROKEN`.
6. Any unexpected exception from `send`, plain `SendError`, or malformed response maps
   to fixed `SEND_FAILED` without text or chain; `finally` stores end time and writes
   one record. `KeyboardInterrupt` and `SystemExit` store end time and record, then pass.
   Any `Exception` from `clock`, `sleep`, or `record` during waiting or the send step
   breaks the run (`RUN_BROKEN`, no text, no chain) for that `fetch` and every later
   `fetch` of that run. After `send` returns, if `mono_end - mono_start` exceeds
   `request_deadline_seconds`, the request fails with `REQUEST_TOO_LONG` (or
   `ROBOTS_UNREADABLE` for robots), not retried and nothing returned or kept.
7. `Retry-After` on 429/5xx accepts whole seconds (digit-string compared without large
   integer conversion, leading zeros stripped) or HTTP-date vs UTC clock. With multiple
   `Retry-After` headers, the longest valid value is taken and malformed ones are
   ignored. Any valid value over `retry_after_limit_seconds` closes host
   (`RETRY_AFTER_TOO_LONG`). Valid values hold across pages; wait is
   max(backoff, host_gap, Retry-After).
8. `robots.txt` on a listed host needs no entry: 404/410 means no robots file; 200
   decodes UTF-8 with optional leading BOM (`utf-8-sig`). `urllib.robotparser` stays
   for Allow and Disallow (`parse`, never `read`). The one-time read of each listed
   site's robots file is a real fetch, so it needs the owner's yes at that time; the
   dry run is where it is asked; the transport has no switch for it. Any redirect back
   to a host whose robots load is in progress raises `REDIRECT_LOOP` ->
   `ROBOTS_UNREADABLE`. Over-limit body/deadline or non-UTF-8 closes `ROBOTS_UNREADABLE`.
   For `Crawl-delay`, the parser's chosen group's `Crawl-delay` lines are read directly:
   plain ASCII decimals (`0-9` with at most one `.`); invalid syntax closes
   `ROBOTS_UNREADABLE`; longest in that group over `crawl_delay_limit_seconds` closes
   host (`CRAWL_DELAY_TOO_LONG`), otherwise becomes that host's gap when above
   `per_host_gap_seconds`. Disallowed path closes host (`ROBOTS_DISALLOWED`).
9. Redirects (301, 302, 303, 307, 308) accept absolute `https` (no user part, no port
   except 443) or a path starting with a single `/` (not `//`, no `\\`) on the current
   host taken verbatim, checked for exact match in `allowed_pages` (`REDIRECT_NOT_LISTED`)
   plus `/robots.txt` on a listed host during robots loads. Seen targets raise
   `REDIRECT_LOOP`; missing/repeated `Location` raises `BAD_REDIRECT`.
10. Success is status 200 only; any other terminal status is `BAD_STATUS`.
11. Failures carry a fixed code only (`args == (code,)`, `__cause__ is None`,
    `__context__ is None`, raised outside `except`). Bodies, headers, locations, status
    text, and sender or parser exception text never leak into exceptions, records, or
    `repr`. `RequestRecord` objects are not redacted: they hold the configured `host`
    and the whole configured `path`, and redaction is the caller's job at the log
    boundary.
12. `HttpsSender` uses `http.client.HTTPSConnection` with `ssl.create_default_context()`
    and wraps the TLS socket with `suppress_ragged_eofs=False` so an unclean TLS close
    is detected. GET only, explicit headers, no redirects, no proxy. Name lookup via
    `socket.getaddrinfo` waits at most the remaining `request_deadline_seconds` (at
    most `request_deadline_seconds` total); if lookup exhausts the deadline, it stops
    before TCP connect or TLS with `SendDeadlineExceeded` and any late resolver result
    starts no connection. TCP connect (per address tried) and TLS handshake keep
    `timeout_seconds`. After connecting, every socket read goes through a raw reader
    that sets the socket timeout to `min(timeout_seconds, time_left)`, raises
    `SendDeadlineExceeded` when no time is left, and counts every wire byte (status,
    headers, chunk framing, trailers, body) against
    `max_body_bytes + WIRE_OVERHEAD_ALLOWANCE_BYTES` (1,048,576) with
    `SendBodyTooLarge`. Body reading via `read1` up to 65,536 bytes enforces
    `max_body_bytes`, drops the last piece (`del`) before raising `SendBodyTooLarge` or
    `SendDeadlineExceeded`, treats body cuts/short `Content-Length` bodies/post-header
    non-cert TLS errors (including ragged EOFs on length-less bodies) as
    `SendConnectionError` (preserving only `bytes_received` count), keeps cert failures
    and pre-header TLS failures as `SendTLSError`, keeps proper TLS close after
    length-less body as a complete page, maps any other `Exception` to
    `SendConnectionError` without text, and always closes the connection.

Stated limits:
- `urllib.robotparser` (kept for Allow/Disallow per owner rule c, 2026-12-22): no
  `*`/`$` wildcards, uses the first matching `User-agent` group only, evaluates rules by
  first match rather than longest match, and matches the agent token by
  substring/prefix (part-word match on the token before `/`).
- The one-time read of each listed site's robots file is a real fetch, so it needs the
  owner's yes at that time; the dry run is where it is asked; the transport has no
  switch for it.
- A site that never sends the proper TLS close (`close_notify`) after a page with no
  stated length (`Content-Length` or `Transfer-Encoding: chunked`) is unreadable, and
  the dry run is where this shows.
- `crawl_delay_limit_seconds` is required with no default and accepts any finite
  non-negative number; the owner's value is 60 and the configuration must set it.
- The address-form check (`_is_inet_aton_form`) in the host rule decides nothing that
  the label rule has not decided already.
- Name lookup wait is bounded by the remaining `request_deadline_seconds` (stopping
  before TCP connect or TLS with `SendDeadlineExceeded`), whereas TCP connect (per
  address tried) and TLS handshake use `timeout_seconds`. A connection-phase overrun
  still fails closed in `FetchRun` as `REQUEST_TOO_LONG` (or `ROBOTS_UNREADABLE` for
  robots) with no retry.
- 60 s (`D=30`, `t=10`, `N=2`, from `D + (N+1)*t`) is an estimate for the named blocking
  phases (lookup and reads sharing `D`, `N` connects of `t` each, and one TLS handshake
  of `t`), not an enforced bound on the whole request. Outside that estimate: the
  recorder callback after the final measurement, the resolver thread's start, the send,
  response processing, and connection close.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import email.utils
import hashlib
import http.client
import io
import ipaddress
import math
import re
import socket
import ssl
import threading
import time
import urllib.parse
import urllib.robotparser

# --- fixed error and status codes ----------------------------------------------------

WIRE_OVERHEAD_ALLOWANCE_BYTES = 1_048_576

CAP_OR_TIMEOUT_NOT_SET = "CAP_OR_TIMEOUT_NOT_SET"
INVALID_SETTINGS = "INVALID_SETTINGS"
INVALID_DEPENDENCY = "INVALID_DEPENDENCY"
INVALID_USER_AGENT = "INVALID_USER_AGENT"
INVALID_GAP = "INVALID_GAP"
INVALID_CAP = "INVALID_CAP"
INVALID_TIMEOUT = "INVALID_TIMEOUT"
INVALID_MAX_RETRIES = "INVALID_MAX_RETRIES"
INVALID_BACKOFF = "INVALID_BACKOFF"
INVALID_RETRY_AFTER_LIMIT = "INVALID_RETRY_AFTER_LIMIT"
INVALID_MAX_BODY_BYTES = "INVALID_MAX_BODY_BYTES"
INVALID_REQUEST_DEADLINE = "INVALID_REQUEST_DEADLINE"
INVALID_CRAWL_DELAY_LIMIT = "INVALID_CRAWL_DELAY_LIMIT"
INVALID_ALLOWED_PAGES = "INVALID_ALLOWED_PAGES"
EMPTY_ALLOWED_PAGES = "EMPTY_ALLOWED_PAGES"
INVALID_HOST = "INVALID_HOST"
INVALID_PATH = "INVALID_PATH"

NOT_LISTED = "NOT_LISTED"
RUN_CAP_REACHED = "RUN_CAP_REACHED"
HOST_CAP_REACHED = "HOST_CAP_REACHED"
RETRY_AFTER_TOO_LONG = "RETRY_AFTER_TOO_LONG"
CRAWL_DELAY_TOO_LONG = "CRAWL_DELAY_TOO_LONG"
ROBOTS_UNREADABLE = "ROBOTS_UNREADABLE"
ROBOTS_DISALLOWED = "ROBOTS_DISALLOWED"
REDIRECT_NOT_LISTED = "REDIRECT_NOT_LISTED"
REDIRECT_LOOP = "REDIRECT_LOOP"
BAD_REDIRECT = "BAD_REDIRECT"
BAD_STATUS = "BAD_STATUS"
TIMEOUT = "TIMEOUT"
CONNECTION_ERROR = "CONNECTION_ERROR"
TLS_ERROR = "TLS_ERROR"
BODY_TOO_LARGE = "BODY_TOO_LARGE"
REQUEST_TOO_LONG = "REQUEST_TOO_LONG"
SEND_FAILED = "SEND_FAILED"
CLOCK_STUCK = "CLOCK_STUCK"
RUN_BROKEN = "RUN_BROKEN"

KIND_PAGE = "page"
KIND_ROBOTS = "robots"

_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_HEX_LABEL_RE = re.compile(r"^0x[0-9a-f]+$")
_OCT_LABEL_RE = re.compile(r"^0[0-7]*$")
_DEC_LABEL_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")
_WHOLE_SECONDS_RE = re.compile(r"^[0-9]+$")
_PLAIN_DECIMAL_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?$", re.ASCII)
_HTTP_DATE_IMF_RE = re.compile(
    r"^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun), [0-9]{2} "
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) "
    r"[0-9]{4} [0-9]{2}:[0-9]{2}:[0-9]{2} GMT$"
)
_HTTP_DATE_RFC850_RE = re.compile(
    r"^(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), "
    r"[0-9]{2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-[0-9]{2} "
    r"[0-9]{2}:[0-9]{2}:[0-9]{2} GMT$"
)
_HTTP_DATE_ASCTIME_RE = re.compile(
    r"^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) "
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) "
    r"(?: [0-9]|[0-9]{1,2}) [0-9]{2}:[0-9]{2}:[0-9]{2} [0-9]{4}$"
)

__all__ = [
    "WIRE_OVERHEAD_ALLOWANCE_BYTES",
    "AllowedPage",
    "FetchSettings",
    "FetchedPage",
    "RequestRecord",
    "SendResponse",
    "FetchConfigError",
    "FetchError",
    "SendError",
    "SendTimeout",
    "SendConnectionError",
    "SendTLSError",
    "SendBodyTooLarge",
    "SendDeadlineExceeded",
    "HttpsSender",
    "SystemClock",
    "FetchRun",
    "open_fetch_run",
    "CAP_OR_TIMEOUT_NOT_SET",
    "INVALID_SETTINGS",
    "INVALID_DEPENDENCY",
    "INVALID_USER_AGENT",
    "INVALID_GAP",
    "INVALID_CAP",
    "INVALID_TIMEOUT",
    "INVALID_MAX_RETRIES",
    "INVALID_BACKOFF",
    "INVALID_RETRY_AFTER_LIMIT",
    "INVALID_MAX_BODY_BYTES",
    "INVALID_REQUEST_DEADLINE",
    "INVALID_CRAWL_DELAY_LIMIT",
    "INVALID_ALLOWED_PAGES",
    "EMPTY_ALLOWED_PAGES",
    "INVALID_HOST",
    "INVALID_PATH",
    "NOT_LISTED",
    "RUN_CAP_REACHED",
    "HOST_CAP_REACHED",
    "RETRY_AFTER_TOO_LONG",
    "CRAWL_DELAY_TOO_LONG",
    "ROBOTS_UNREADABLE",
    "ROBOTS_DISALLOWED",
    "REDIRECT_NOT_LISTED",
    "REDIRECT_LOOP",
    "BAD_REDIRECT",
    "BAD_STATUS",
    "TIMEOUT",
    "CONNECTION_ERROR",
    "TLS_ERROR",
    "BODY_TOO_LARGE",
    "REQUEST_TOO_LONG",
    "SEND_FAILED",
    "CLOCK_STUCK",
    "RUN_BROKEN",
    "KIND_PAGE",
    "KIND_ROBOTS",
]


# --- exceptions ----------------------------------------------------------------------


class _CodedError(Exception):
    """Exception whose args hold a single fixed code string and nothing else."""

    def __init__(self, code: str) -> None:
        super().__init__(code)

    @property
    def code(self) -> str:
        return self.args[0]


class FetchConfigError(_CodedError):
    """Raised by FetchRun or open_fetch_run when settings or dependencies are invalid."""


class FetchError(_CodedError):
    """Raised by FetchRun.fetch when a page cannot be fetched politely."""


class SendError(Exception):
    """Transport send failure raised without message text."""

    def __init__(self, *args: object, bytes_received: int = 0) -> None:
        super().__init__(*args)
        self.bytes_received = bytes_received


class SendTimeout(SendError):
    """Raised when a send times out."""


class SendConnectionError(SendError):
    """Raised on network, short-body, or HTTP protocol error."""


class SendTLSError(SendError):
    """Raised on TLS handshake, certificate, or pre-header TLS error."""


class SendBodyTooLarge(SendError):
    """Raised when a response body passes max_body_bytes."""


class SendDeadlineExceeded(SendError):
    """Raised when a request passes request_deadline_seconds."""


# --- data structures -----------------------------------------------------------------


@dataclass(frozen=True)
class AllowedPage:
    """One exact listed target: plain lower-case ASCII host and path with query."""

    host: str
    path: str


@dataclass(frozen=True)
class FetchSettings:
    """Required fetch transport settings. No field has a code default."""

    user_agent: object
    per_host_gap_seconds: object
    run_request_cap: object
    host_request_cap: object
    timeout_seconds: object
    max_retries: object
    backoff_start_seconds: object
    backoff_ceiling_seconds: object
    retry_after_limit_seconds: object
    allowed_pages: object
    max_body_bytes: object
    request_deadline_seconds: object
    crawl_delay_limit_seconds: object


@dataclass(frozen=True)
class SendResponse:
    """Raw HTTP response returned by a sender."""

    status: int
    headers: tuple[tuple[str, str], ...] = field(repr=False)
    body: bytes = field(repr=False)
    reason: str = field(default="", repr=False)


@dataclass(frozen=True)
class FetchedPage:
    """Successfully fetched 200 page; body bytes are omitted from repr."""

    host: str
    path: str
    status: int
    body: bytes = field(repr=False)
    sha256: str
    dispatched_at: datetime


@dataclass(frozen=True)
class RequestRecord:
    """Per-request metadata emitted after each request attempt finishes."""

    host: str
    path: str
    kind: str
    attempt: int
    status: int | None
    failure_code: str | None
    dispatched_at: datetime
    byte_count: int


@dataclass(frozen=True)
class _SendOutcome:
    response: SendResponse | None
    error_code: str | None
    dispatched_at: datetime
    mono_end: float
    utc_end: datetime


# --- clock and production sender -----------------------------------------------------


class SystemClock:
    """Production clock providing monotonic seconds and timezone-aware UTC time."""

    def monotonic(self) -> float:
        return time.monotonic()

    def utc_now(self) -> datetime:
        return datetime.now(timezone.utc)


class _ReadGuardState:
    """Shared per-request deadline and wire-byte counter across socket reads."""

    def __init__(
        self,
        *,
        start_mono: float,
        timeout_seconds: float,
        request_deadline_seconds: float,
        wire_limit_bytes: int,
    ) -> None:
        self.start_mono = start_mono
        self.timeout_seconds = timeout_seconds
        self.request_deadline_seconds = request_deadline_seconds
        self.wire_limit_bytes = wire_limit_bytes
        self.wire_bytes = 0

    def before_read(self, sock: object) -> bool:
        elapsed = time.monotonic() - self.start_mono
        time_left = self.request_deadline_seconds - elapsed
        if time_left <= 0:
            raise SendDeadlineExceeded()
        capped_by_deadline = time_left < self.timeout_seconds
        settimeout = getattr(sock, "settimeout", None)
        if callable(settimeout):
            settimeout(min(self.timeout_seconds, time_left))
        return capped_by_deadline

    def after_read(self, byte_count: int) -> None:
        self.wire_bytes += byte_count
        if self.wire_bytes > self.wire_limit_bytes:
            raise SendBodyTooLarge()
        if time.monotonic() - self.start_mono > self.request_deadline_seconds:
            raise SendDeadlineExceeded()


class _TimedCountingRawReader(io.RawIOBase):
    """Raw stream wrapper enforcing per-read timeout cap, deadline, and wire count."""

    def __init__(
        self,
        sock: object,
        raw: object,
        state: _ReadGuardState,
    ) -> None:
        self._sock = sock
        self._raw = raw
        self._state = state

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: bytearray | memoryview) -> int | None:
        capped = self._state.before_read(self._sock)
        timed_out_capped = False
        n: int | None = None
        try:
            n = self._raw.readinto(buffer)
        except (TimeoutError, socket.timeout):
            del buffer
            if not capped:
                raise
            timed_out_capped = True
        if timed_out_capped:
            raise SendDeadlineExceeded()
        del buffer
        if n is not None:
            self._state.after_read(n)
        return n

    def close(self) -> None:
        try:
            self._raw.close()
        finally:
            super().close()


class _TimedCountingBufferedIO(io.BufferedIOBase):
    """Buffered stream wrapper when socket.makefile does not return io.BufferedReader."""

    def __init__(
        self,
        fp: object,
        sock: object,
        state: _ReadGuardState,
    ) -> None:
        self._fp = fp
        self._sock = sock
        self._state = state

    def readable(self) -> bool:
        return True

    def _read_via(self, reader_fn: Callable[[int], bytes], size: int) -> bytes:
        capped = self._state.before_read(self._sock)
        timed_out_capped = False
        data = b""
        try:
            data = reader_fn(size)
        except (TimeoutError, socket.timeout):
            if not capped:
                raise
            timed_out_capped = True
        if timed_out_capped:
            raise SendDeadlineExceeded()
        n = len(data)
        try:
            self._state.after_read(n)
        except BaseException:
            del data
            raise
        return data

    def read(self, size: int = -1) -> bytes:
        return self._read_via(self._fp.read, size)

    def read1(self, size: int = -1) -> bytes:
        return self._read_via(self._fp.read1, size)

    def readline(self, size: int = -1) -> bytes:
        return self._read_via(self._fp.readline, size)

    def readinto(self, buffer: bytearray | memoryview) -> int:
        capped = self._state.before_read(self._sock)
        timed_out_capped = False
        n = 0
        try:
            n = self._fp.readinto(buffer)
        except (TimeoutError, socket.timeout):
            del buffer
            if not capped:
                raise
            timed_out_capped = True
        if timed_out_capped:
            raise SendDeadlineExceeded()
        del buffer
        self._state.after_read(n)
        return n

    def close(self) -> None:
        try:
            self._fp.close()
        finally:
            super().close()


class _TimedCountingSocket:
    """Socket wrapper routing http.client makefile streams through _ReadGuardState."""

    def __init__(self, sock: object, state: _ReadGuardState) -> None:
        self._sock = sock
        self._state = state

    def makefile(self, *args: object, **kwargs: object) -> object:
        orig_fp = self._sock.makefile(*args, **kwargs)
        if isinstance(orig_fp, io.BufferedReader):
            raw = orig_fp.detach()
            return io.BufferedReader(_TimedCountingRawReader(self._sock, raw, self._state))
        return _TimedCountingBufferedIO(orig_fp, self._sock, self._state)

    def sendall(
        self,
        data: bytes | bytearray | memoryview,
        *args: object,
        **kwargs: object,
    ) -> object:
        return self._sock.sendall(data, *args, **kwargs)

    def close(self) -> None:
        self._sock.close()

    def __getattr__(self, name: str) -> object:
        return getattr(self._sock, name)


def _resolve_with_deadline(
    host: str,
    port: int,
    *,
    start_mono: float,
    request_deadline_seconds: float,
) -> list[tuple[object, ...]]:
    remaining_lookup = request_deadline_seconds - (time.monotonic() - start_mono)
    if remaining_lookup <= 0:
        raise SendDeadlineExceeded()
    getaddrinfo_fn = socket.getaddrinfo
    lookup_done = threading.Event()
    lookup_result: list[list[tuple[object, ...]] | None] = [None]
    lookup_error: list[BaseException | None] = [None]

    def _resolve() -> None:
        try:
            lookup_result[0] = getaddrinfo_fn(host, port, 0, socket.SOCK_STREAM)
        except BaseException as exc:
            lookup_error[0] = exc
        finally:
            lookup_done.set()

    lookup_thread = threading.Thread(target=_resolve, daemon=True)
    lookup_thread.start()
    finished = lookup_done.wait(timeout=remaining_lookup)
    if not finished:
        raise SendDeadlineExceeded()
    err_exc = lookup_error[0]
    if err_exc is not None and not isinstance(err_exc, Exception):
        raise err_exc
    if time.monotonic() - start_mono >= request_deadline_seconds:
        raise SendDeadlineExceeded()
    if err_exc is not None:
        raise err_exc
    addrs = lookup_result[0]
    if not addrs:
        raise OSError("getaddrinfo returns an empty list")
    return addrs


def _connect_with_timeout(
    addrs: list[tuple[object, ...]],
    timeout: object,
    source_address: tuple[str, int] | None,
) -> socket.socket:
    last_os_err: OSError | None = None
    for af, socktype, proto, _canonname, sa in addrs:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sa)
            last_os_err = None
            return sock
        except OSError as exc:
            last_os_err = exc
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
    if last_os_err is not None:
        raise last_os_err
    raise OSError("getaddrinfo returns an empty list")


_HTTPS_CONNECTION_CLS = http.client.HTTPSConnection


class HttpsSender:
    """Production HTTPS GET sender using strict TLS defaults and no proxy."""

    def __call__(
        self,
        host: str,
        path: str,
        user_agent: str,
        timeout_seconds: float,
        max_body_bytes: int,
        request_deadline_seconds: float,
    ) -> SendResponse:
        headers = {
            "Host": host,
            "User-Agent": user_agent,
            "Accept-Encoding": "identity",
            "Connection": "close",
        }
        error_cls: type[SendError] | None = None
        conn: http.client.HTTPSConnection | None = None
        resp: http.client.HTTPResponse | None = None
        headers_received = False
        status = 0
        raw_headers: tuple[tuple[str, str], ...] = ()
        body = b""
        reason = ""
        chunks: list[bytes] = []
        total_bytes = 0
        chunk: bytes | bytearray | None = None
        chunk_bytes: bytes | None = None
        start_mono = time.monotonic()
        try:
            context = ssl.create_default_context()
            orig_wrap_socket = getattr(context, "wrap_socket", None)
            if callable(orig_wrap_socket):
                def _wrap_socket(*args: object, **kwargs: object) -> object:
                    kwargs["suppress_ragged_eofs"] = False
                    return orig_wrap_socket(*args, **kwargs)
                context.wrap_socket = _wrap_socket
            conn = http.client.HTTPSConnection(
                host,
                port=443,
                timeout=timeout_seconds,
                context=context,
            )
            if isinstance(conn, _HTTPS_CONNECTION_CLS):
                def _bounded_create_connection(
                    address: tuple[str, int],
                    timeout: object = socket._GLOBAL_DEFAULT_TIMEOUT,
                    source_address: tuple[str, int] | None = None,
                ) -> socket.socket:
                    addrs = _resolve_with_deadline(
                        address[0],
                        address[1],
                        start_mono=start_mono,
                        request_deadline_seconds=request_deadline_seconds,
                    )
                    return _connect_with_timeout(addrs, timeout, source_address)

                conn._create_connection = _bounded_create_connection
            conn.connect()
            elapsed = time.monotonic() - start_mono
            time_left = request_deadline_seconds - elapsed
            if time_left <= 0:
                error_cls = SendDeadlineExceeded
            else:
                read_state = _ReadGuardState(
                    start_mono=start_mono,
                    timeout_seconds=timeout_seconds,
                    request_deadline_seconds=request_deadline_seconds,
                    wire_limit_bytes=max_body_bytes + WIRE_OVERHEAD_ALLOWANCE_BYTES,
                )
                if conn.sock is not None:
                    settimeout = getattr(conn.sock, "settimeout", None)
                    if callable(settimeout):
                        settimeout(min(timeout_seconds, time_left))
                    conn.sock = _TimedCountingSocket(conn.sock, read_state)
                conn.request("GET", path, headers=headers)
                resp = conn.getresponse()
                headers_received = True
                raw_headers = tuple((str(k), str(v)) for k, v in resp.getheaders())
                status = int(resp.status)
                reason = str(getattr(resp, "reason", "") or "")
                if time.monotonic() - start_mono > request_deadline_seconds:
                    error_cls = SendDeadlineExceeded
                else:
                    while True:
                        chunk = resp.read1(65536)
                        if not isinstance(chunk, (bytes, bytearray)):
                            chunks.clear()
                            chunk = None
                            error_cls = SendConnectionError
                            break
                        chunk_bytes = bytes(chunk)
                        chunk = None
                        if not chunk_bytes:
                            chunk_bytes = None
                            remaining = getattr(resp, "length", None)
                            if remaining is not None and remaining != 0:
                                chunks.clear()
                                error_cls = SendConnectionError
                            elif time.monotonic() - start_mono > request_deadline_seconds:
                                chunks.clear()
                                error_cls = SendDeadlineExceeded
                            break
                        total_bytes += len(chunk_bytes)
                        if total_bytes > max_body_bytes:
                            chunks.clear()
                            error_cls = SendBodyTooLarge
                            break
                        if time.monotonic() - start_mono > request_deadline_seconds:
                            chunks.clear()
                            error_cls = SendDeadlineExceeded
                            break
                        chunks.append(chunk_bytes)
                        chunk_bytes = None
                    if error_cls is None:
                        body = b"".join(chunks)
                    chunks.clear()
        except SendBodyTooLarge:
            chunks.clear()
            error_cls = SendBodyTooLarge
        except SendDeadlineExceeded:
            chunks.clear()
            error_cls = SendDeadlineExceeded
        except (TimeoutError, socket.timeout):
            chunks.clear()
            error_cls = SendTimeout
        except ssl.CertificateError:
            chunks.clear()
            error_cls = SendTLSError
        except ssl.SSLError:
            chunks.clear()
            error_cls = SendConnectionError if headers_received else SendTLSError
        except Exception:
            chunks.clear()
            error_cls = SendConnectionError
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        if error_cls is not None:
            del chunk, chunk_bytes, chunks
            err = error_cls()
            if headers_received and total_bytes > 0:
                err.bytes_received = total_bytes
            raise err
        return SendResponse(
            status=status,
            headers=raw_headers,
            body=body,
            reason=reason,
        )


# --- validation helpers --------------------------------------------------------------


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _has_control_or_non_ascii(text: str) -> bool:
    if not text.isascii():
        return True
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def _parse_inet_aton_part(label: str) -> int | None:
    if _HEX_LABEL_RE.fullmatch(label):
        hex_digits = label[2:].lstrip("0")
        if len(hex_digits) > 8:
            return None
        return int(hex_digits, 16) if hex_digits else 0
    if _OCT_LABEL_RE.fullmatch(label):
        oct_digits = label.lstrip("0")
        if len(oct_digits) > 11:
            return None
        return int(oct_digits, 8) if oct_digits else 0
    if _DEC_LABEL_RE.fullmatch(label):
        if len(label) > 10:
            return None
        return int(label, 10)
    return None


def _is_inet_aton_form(labels: list[str]) -> bool:
    count = len(labels)
    if count < 1 or count > 4:
        return False
    parts: list[int] = []
    for label in labels:
        val = _parse_inet_aton_part(label)
        if val is None or val > 0xFFFFFFFF:
            return False
        parts.append(val)
    if count == 1:
        return True
    if count == 2:
        return parts[0] <= 0xFF and parts[1] <= 0xFFFFFF
    if count == 3:
        return parts[0] <= 0xFF and parts[1] <= 0xFF and parts[2] <= 0xFFFF
    return all(part <= 0xFF for part in parts)


def _is_valid_host(host: object) -> bool:
    if not isinstance(host, str) or not host or len(host) > 253:
        return False
    if not host.isascii() or host != host.lower():
        return False
    ip_parsed = False
    try:
        ipaddress.ip_address(host)
        ip_parsed = True
    except ValueError:
        ip_parsed = False
    if ip_parsed:
        return False
    labels = host.split(".")
    if len(labels) < 2:
        return False
    if any(not _HOST_LABEL_RE.fullmatch(label) for label in labels):
        return False
    if labels[-1].isdigit() or _HEX_LABEL_RE.fullmatch(labels[-1]):
        return False
    if _is_inet_aton_form(labels):
        return False
    return True


def _robotparser_step1(path: str) -> str:
    parsed_url = urllib.parse.urlparse(urllib.parse.unquote(path))
    return urllib.parse.urlunparse(
        ("", "", parsed_url.path, parsed_url.params, parsed_url.query, parsed_url.fragment)
    )


def _is_valid_path(path: object) -> bool:
    if not isinstance(path, str) or not path.startswith("/"):
        return False
    if _has_control_or_non_ascii(path):
        return False
    if " " in path or "#" in path or "\\" in path:
        return False
    if path.startswith("//"):
        return False
    try:
        parsed = urllib.parse.urlsplit(path)
        parsed_unquoted = urllib.parse.urlsplit(urllib.parse.unquote(path))
    except ValueError:
        return False
    if parsed.scheme or parsed.netloc or parsed_unquoted.scheme or parsed_unquoted.netloc:
        return False
    try:
        step1_path = _robotparser_step1(path)
    except ValueError:
        return False
    if step1_path != path:
        return False
    return True


def _validate_cap(value: object) -> None:
    if value is None:
        raise FetchConfigError(CAP_OR_TIMEOUT_NOT_SET)
    if not _is_plain_int(value) or value <= 0:
        raise FetchConfigError(INVALID_CAP)


def _validate_timeout(value: object) -> None:
    if value is None:
        raise FetchConfigError(CAP_OR_TIMEOUT_NOT_SET)
    if not _is_finite_number(value) or value <= 0:
        raise FetchConfigError(INVALID_TIMEOUT)


def _validate_max_body_bytes(value: object) -> None:
    if value is None:
        raise FetchConfigError(CAP_OR_TIMEOUT_NOT_SET)
    if not _is_plain_int(value) or value <= 0:
        raise FetchConfigError(INVALID_MAX_BODY_BYTES)


def _validate_request_deadline(value: object) -> None:
    if value is None:
        raise FetchConfigError(CAP_OR_TIMEOUT_NOT_SET)
    if not _is_finite_number(value) or value <= 0:
        raise FetchConfigError(INVALID_REQUEST_DEADLINE)


def _validate_settings(settings: object) -> None:
    if not isinstance(settings, FetchSettings):
        raise FetchConfigError(INVALID_SETTINGS)
    _validate_cap(settings.run_request_cap)
    _validate_cap(settings.host_request_cap)
    _validate_timeout(settings.timeout_seconds)
    _validate_max_body_bytes(settings.max_body_bytes)
    _validate_request_deadline(settings.request_deadline_seconds)

    agent = settings.user_agent
    if (
        not isinstance(agent, str)
        or not agent.strip()
        or _has_control_or_non_ascii(agent)
        or "#" in agent
    ):
        raise FetchConfigError(INVALID_USER_AGENT)

    gap = settings.per_host_gap_seconds
    if not _is_finite_number(gap) or gap < 5:
        raise FetchConfigError(INVALID_GAP)

    retries = settings.max_retries
    if not _is_plain_int(retries) or retries < 0 or retries > 2:
        raise FetchConfigError(INVALID_MAX_RETRIES)

    start = settings.backoff_start_seconds
    ceiling = settings.backoff_ceiling_seconds
    if (
        not _is_finite_number(start)
        or not _is_finite_number(ceiling)
        or start < 0
        or ceiling < start
    ):
        raise FetchConfigError(INVALID_BACKOFF)

    retry_limit = settings.retry_after_limit_seconds
    if not _is_finite_number(retry_limit) or retry_limit < 0:
        raise FetchConfigError(INVALID_RETRY_AFTER_LIMIT)

    crawl_limit = settings.crawl_delay_limit_seconds
    if not _is_finite_number(crawl_limit) or crawl_limit < 0:
        raise FetchConfigError(INVALID_CRAWL_DELAY_LIMIT)

    pages = settings.allowed_pages
    if not isinstance(pages, tuple):
        raise FetchConfigError(INVALID_ALLOWED_PAGES)
    if len(pages) == 0:
        raise FetchConfigError(EMPTY_ALLOWED_PAGES)
    for page in pages:
        if type(page) is not AllowedPage:
            raise FetchConfigError(INVALID_ALLOWED_PAGES)
        if not _is_valid_host(page.host):
            raise FetchConfigError(INVALID_HOST)
        if not _is_valid_path(page.path):
            raise FetchConfigError(INVALID_PATH)


def _validate_dependencies(
    *,
    send: object,
    clock: object,
    sleep: object,
    record: object,
) -> None:
    if not callable(send) or not callable(sleep) or not callable(record):
        raise FetchConfigError(INVALID_DEPENDENCY)
    if not callable(getattr(clock, "monotonic", None)) or not callable(
        getattr(clock, "utc_now", None)
    ):
        raise FetchConfigError(INVALID_DEPENDENCY)


# --- HTTP parsing helpers ------------------------------------------------------------


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_and_normalize_response(raw: object) -> SendResponse | None:
    if not isinstance(raw, SendResponse):
        return None
    if not _is_plain_int(raw.status) or raw.status < 100 or raw.status > 999:
        return None
    if not isinstance(raw.body, bytes):
        return None
    if not isinstance(raw.reason, str):
        return None
    raw_headers = raw.headers
    pairs: list[tuple[str, str]] = []
    if isinstance(raw_headers, Mapping):
        for k, v in raw_headers.items():
            if not isinstance(k, str) or not isinstance(v, str):
                return None
            pairs.append((k, v))
    elif isinstance(raw_headers, Sequence) and not isinstance(
        raw_headers, (str, bytes, bytearray)
    ):
        for item in raw_headers:
            if (
                not isinstance(item, Sequence)
                or isinstance(item, (str, bytes, bytearray))
                or len(item) != 2
            ):
                return None
            k, v = item
            if not isinstance(k, str) or not isinstance(v, str):
                return None
            pairs.append((k, v))
    else:
        return None
    return SendResponse(
        status=raw.status,
        headers=tuple(pairs),
        body=raw.body,
        reason=raw.reason,
    )


def _safe_bytes_received(exc: SendError) -> int:
    val = getattr(exc, "bytes_received", 0)
    if _is_plain_int(val) and val >= 0:
        return val
    return 0


def _header_values(
    headers: tuple[tuple[str, str], ...],
    name: str,
) -> list[str]:
    target = name.lower()
    return [value for key, value in headers if key.lower() == target]


def _parse_http_date(text: str) -> datetime | None:
    is_asctime = bool(_HTTP_DATE_ASCTIME_RE.fullmatch(text))
    if not (
        is_asctime
        or _HTTP_DATE_IMF_RE.fullmatch(text)
        or _HTTP_DATE_RFC850_RE.fullmatch(text)
    ):
        return None
    parsed: datetime | None = None
    try:
        parsed = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        parsed = None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        if not is_asctime:
            return None
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_single_retry_after(
    raw_value: str,
    utc_now: datetime,
    limit_floor_str: str,
    limit_seconds: float,
) -> tuple[bool, float | None]:
    raw = raw_value.strip(" \t")
    if not raw:
        return (False, None)
    if _WHOLE_SECONDS_RE.fullmatch(raw):
        stripped = raw.lstrip("0")
        if not stripped:
            return (False, 0.0)
        if len(stripped) > len(limit_floor_str) or (
            len(stripped) == len(limit_floor_str) and stripped > limit_floor_str
        ):
            return (True, None)
        return (False, float(int(stripped)))
    target_dt = _parse_http_date(raw)
    if target_dt is None:
        return (False, None)
    delta = (target_dt - _normalize_utc(utc_now)).total_seconds()
    if delta > limit_seconds:
        return (True, None)
    return (False, delta)


def _parse_retry_after(
    headers: tuple[tuple[str, str], ...],
    utc_now: datetime,
    limit_seconds: float,
) -> tuple[bool, float | None]:
    values = _header_values(headers, "Retry-After")
    if not values:
        return (False, None)
    limit_floor_str = str(math.floor(limit_seconds))
    best_delay: float | None = None
    for raw_value in values:
        too_long, delay = _parse_single_retry_after(
            raw_value,
            utc_now,
            limit_floor_str,
            limit_seconds,
        )
        if too_long:
            return (True, None)
        if delay is not None and (best_delay is None or delay > best_delay):
            best_delay = delay
    return (False, best_delay)


def _is_retryable_status(status: int) -> bool:
    return status == 429 or 500 <= status <= 599


def _parse_plain_decimal_tuple(raw: str) -> tuple[str, str] | None:
    if not _PLAIN_DECIMAL_RE.fullmatch(raw):
        return None
    if "." in raw:
        int_part, frac_part = raw.split(".", 1)
    else:
        int_part, frac_part = raw, ""
    return (int_part.lstrip("0") or "0", frac_part.rstrip("0"))


def _cmp_decimal_tuples(a: tuple[str, str], b: tuple[str, str]) -> int:
    i1, f1 = a
    i2, f2 = b
    if len(i1) != len(i2):
        return 1 if len(i1) > len(i2) else -1
    if i1 != i2:
        return 1 if i1 > i2 else -1
    if f1 != f2:
        return 1 if f1 > f2 else -1
    return 0


def _number_to_decimal_tuple(value: int | float) -> tuple[str, str]:
    if _is_plain_int(value) and value.bit_length() <= 14000:
        return (str(value).lstrip("0") or "0", "")
    text = str(float(value)).lower()
    if "e" in text:
        mantissa, exp_str = text.split("e", 1)
        exp = int(exp_str)
    else:
        mantissa = text
        exp = 0
    if "." in mantissa:
        m_int, m_frac = mantissa.split(".", 1)
    else:
        m_int, m_frac = mantissa, ""
    digits = m_int + m_frac
    point_pos = len(m_int) + exp
    if point_pos <= 0:
        int_part = "0"
        frac_part = ("0" * (-point_pos)) + digits
    elif point_pos >= len(digits):
        int_part = digits + ("0" * (point_pos - len(digits)))
        frac_part = ""
    else:
        int_part = digits[:point_pos]
        frac_part = digits[point_pos:]
    return (int_part.lstrip("0") or "0", frac_part.rstrip("0"))


def _decimal_tuple_to_float(val: tuple[str, str]) -> float:
    int_part, frac_part = val
    if not frac_part:
        return float(int_part)
    return float(f"{int_part}.{frac_part[:40]}")


def _scan_robots_for_parser(
    lines: list[str],
) -> tuple[list[str], list[list[str]], list[str] | None]:
    sanitized_lines: list[str] = []
    non_default_groups: list[list[str]] = []
    first_default_delays: list[str] | None = None

    state = 0
    current_is_default = False
    current_delays: list[str] = []

    def _commit_group() -> None:
        nonlocal first_default_delays
        if current_is_default:
            if first_default_delays is None:
                first_default_delays = list(current_delays)
        else:
            non_default_groups.append(list(current_delays))

    for raw_line in lines:
        if not raw_line:
            if state == 1:
                current_is_default = False
                current_delays = []
                state = 0
            elif state == 2:
                _commit_group()
                current_is_default = False
                current_delays = []
                state = 0
        comment_idx = raw_line.find("#")
        work = raw_line[:comment_idx] if comment_idx >= 0 else raw_line
        work = work.strip()
        if not work:
            sanitized_lines.append(raw_line)
            continue
        parts = work.split(":", 1)
        if len(parts) == 2:
            field_name = parts[0].strip().lower()
            field_val_raw = parts[1].strip()
            if field_name == "user-agent":
                if state == 2:
                    _commit_group()
                    current_is_default = False
                    current_delays = []
                agent_token = urllib.parse.unquote(field_val_raw)
                if agent_token == "*":
                    current_is_default = True
                state = 1
                sanitized_lines.append(raw_line)
                continue
            if field_name == "crawl-delay":
                if state != 0:
                    current_delays.append(field_val_raw)
                    state = 2
                    sanitized_lines.append("Crawl-delay: 0")
                    continue
            elif field_name in ("disallow", "allow", "request-rate"):
                if state != 0:
                    state = 2
        sanitized_lines.append(raw_line)

    if state == 2:
        _commit_group()

    return sanitized_lines, non_default_groups, first_default_delays


def _chosen_group_crawl_delays(
    parser: urllib.robotparser.RobotFileParser,
    user_agent: str,
    non_default_groups: list[list[str]],
    first_default_delays: list[str] | None,
) -> list[str]:
    for idx, entry in enumerate(parser.entries):
        if entry.applies_to(user_agent):
            if idx < len(non_default_groups):
                return non_default_groups[idx]
            return []
    if parser.default_entry is not None and first_default_delays is not None:
        return first_default_delays
    return []


# --- run implementation --------------------------------------------------------------


class FetchRun:
    """One polite fetch run enforcing allowlist, locks, gaps, caps, retries, and robots."""

    def __init__(
        self,
        settings: FetchSettings,
        *,
        send: Callable[[str, str, str, float, int, float], SendResponse],
        clock: object,
        sleep: Callable[[float], object],
        record: Callable[[RequestRecord], object],
    ) -> None:
        _validate_settings(settings)
        _validate_dependencies(send=send, clock=clock, sleep=sleep, record=record)
        self._settings = settings
        self._send = send
        self._clock = clock
        self._sleep = sleep
        self._record = record
        self._lock = threading.Lock()
        self._allowed_pages: frozenset[AllowedPage] = frozenset(settings.allowed_pages)
        self._allowed_hosts: frozenset[str] = frozenset(
            page.host for page in settings.allowed_pages
        )
        self._run_requests_sent = 0
        self._host_requests_sent: dict[str, int] = {}
        self._host_last_end_mono: dict[str, float] = {}
        self._host_gap_seconds: dict[str, float] = {}
        self._host_retry_after_mono: dict[str, float] = {}
        self._closed_hosts: dict[str, str] = {}
        self._robots_parsers: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._robots_in_progress: set[str] = set()
        self._run_broken = False

    def fetch(self, page: AllowedPage) -> FetchedPage:
        """Fetch one listed page politely, or raise FetchError(code)."""
        with self._lock:
            if self._run_broken:
                raise FetchError(RUN_BROKEN)
            if type(page) is not AllowedPage or page not in self._allowed_pages:
                raise FetchError(NOT_LISTED)
            closed_code = self._closed_hosts.get(page.host)
            if closed_code is not None:
                raise FetchError(closed_code)
            self._ensure_allowed_by_robots(page.host, page.path)
            result = self._fetch_loop(page, kind=KIND_PAGE)
            body = result.body
            return FetchedPage(
                host=result.host,
                path=result.path,
                status=result.status,
                body=body,
                sha256=hashlib.sha256(body).hexdigest(),
                dispatched_at=result.dispatched_at,
            )

    def _close_host(self, host: str, code: str) -> None:
        if host not in self._closed_hosts:
            self._closed_hosts[host] = code

    def _check_caps(self, host: str) -> None:
        if self._run_requests_sent >= self._settings.run_request_cap:
            raise FetchError(RUN_CAP_REACHED)
        if self._host_requests_sent.get(host, 0) >= self._settings.host_request_cap:
            raise FetchError(HOST_CAP_REACHED)

    def _charge_cap(self, host: str) -> None:
        self._run_requests_sent += 1
        self._host_requests_sent[host] = self._host_requests_sent.get(host, 0) + 1

    def _wait_before_send(self, host: str, backoff_target_mono: float | None) -> None:
        broken = False
        try:
            now_mono = float(self._clock.monotonic())
            if not math.isfinite(now_mono):
                raise ValueError("non-finite clock")
            target_mono = now_mono
            last_end = self._host_last_end_mono.get(host)
            if last_end is not None:
                host_gap = self._host_gap_seconds.get(
                    host,
                    self._settings.per_host_gap_seconds,
                )
                gap_target = last_end + float(host_gap)
                if gap_target > target_mono:
                    target_mono = gap_target
            retry_until = self._host_retry_after_mono.get(host)
            if retry_until is not None and retry_until > target_mono:
                target_mono = retry_until
            if backoff_target_mono is not None and backoff_target_mono > target_mono:
                target_mono = backoff_target_mono
            while True:
                remaining = target_mono - now_mono
                if remaining <= 0:
                    break
                min_step = math.ulp(max(abs(now_mono), abs(target_mono), 1.0)) * 128
                self._sleep(max(remaining, min_step))
                next_mono = float(self._clock.monotonic())
                if not math.isfinite(next_mono):
                    raise ValueError("non-finite clock")
                if next_mono <= now_mono:
                    raise FetchError(CLOCK_STUCK)
                now_mono = next_mono
        except FetchError:
            raise
        except Exception:
            broken = True
        if broken:
            self._run_broken = True
            raise FetchError(RUN_BROKEN)

    def _send_once(
        self,
        host: str,
        path: str,
        kind: str,
        attempt: int,
    ) -> _SendOutcome:
        broken = False
        mono_start = 0.0
        dispatch_utc: datetime | None = None
        try:
            mono_start = float(self._clock.monotonic())
            if not math.isfinite(mono_start):
                raise ValueError("non-finite clock")
            dispatch_utc = _normalize_utc(self._clock.utc_now())
        except Exception:
            broken = True
        if broken or dispatch_utc is None:
            self._run_broken = True
            raise FetchError(RUN_BROKEN)

        response: SendResponse | None = None
        error_code: str | None = SEND_FAILED
        byte_count = 0
        mono_end = mono_start
        utc_end = dispatch_utc
        try:
            try:
                raw = self._send(
                    host,
                    path,
                    self._settings.user_agent,
                    float(self._settings.timeout_seconds),
                    int(self._settings.max_body_bytes),
                    float(self._settings.request_deadline_seconds),
                )
                validated = _validate_and_normalize_response(raw)
                if validated is None:
                    error_code = SEND_FAILED
                elif len(validated.body) > int(self._settings.max_body_bytes):
                    error_code = BODY_TOO_LARGE
                    byte_count = len(validated.body)
                else:
                    response = validated
                    error_code = None
                    byte_count = len(validated.body)
            except (SendTimeout, TimeoutError, socket.timeout) as exc:
                error_code = TIMEOUT
                if isinstance(exc, SendError):
                    byte_count = _safe_bytes_received(exc)
            except (SendTLSError, ssl.SSLError, ssl.CertificateError) as exc:
                error_code = TLS_ERROR
                if isinstance(exc, SendError):
                    byte_count = _safe_bytes_received(exc)
            except (SendConnectionError, OSError, http.client.HTTPException) as exc:
                error_code = CONNECTION_ERROR
                if isinstance(exc, SendError):
                    byte_count = _safe_bytes_received(exc)
            except SendBodyTooLarge as exc:
                error_code = BODY_TOO_LARGE
                byte_count = _safe_bytes_received(exc)
            except SendDeadlineExceeded as exc:
                error_code = REQUEST_TOO_LONG
                byte_count = _safe_bytes_received(exc)
            except Exception:
                error_code = SEND_FAILED
        finally:
            try:
                mono_end = float(self._clock.monotonic())
                if not math.isfinite(mono_end):
                    raise ValueError("non-finite clock")
                self._host_last_end_mono[host] = mono_end
            except Exception:
                broken = True
            try:
                utc_end = _normalize_utc(self._clock.utc_now())
            except Exception:
                broken = True
            if (
                not broken
                and mono_end - mono_start > float(self._settings.request_deadline_seconds)
                and (response is not None or error_code in (TIMEOUT, CONNECTION_ERROR))
            ):
                response = None
                error_code = REQUEST_TOO_LONG
            try:
                if response is not None:
                    self._record(
                        RequestRecord(
                            host=host,
                            path=path,
                            kind=kind,
                            attempt=attempt,
                            status=response.status,
                            failure_code=None,
                            dispatched_at=dispatch_utc,
                            byte_count=byte_count,
                        )
                    )
                else:
                    self._record(
                        RequestRecord(
                            host=host,
                            path=path,
                            kind=kind,
                            attempt=attempt,
                            status=None,
                            failure_code=error_code,
                            dispatched_at=dispatch_utc,
                            byte_count=byte_count,
                        )
                    )
            except Exception:
                broken = True
        if broken:
            self._run_broken = True
            raise FetchError(RUN_BROKEN)
        return _SendOutcome(
            response=response,
            error_code=error_code,
            dispatched_at=dispatch_utc,
            mono_end=mono_end,
            utc_end=utc_end,
        )

    def _apply_retry_after(
        self,
        host: str,
        headers: tuple[tuple[str, str], ...],
        mono_end: float,
        utc_end: datetime,
    ) -> None:
        too_long, delay = _parse_retry_after(
            headers,
            utc_end,
            float(self._settings.retry_after_limit_seconds),
        )
        if too_long:
            self._close_host(host, RETRY_AFTER_TOO_LONG)
            raise FetchError(RETRY_AFTER_TOO_LONG)
        if delay is not None and delay > 0:
            until_mono = mono_end + delay
            prev = self._host_retry_after_mono.get(host)
            if prev is None or until_mono > prev:
                self._host_retry_after_mono[host] = until_mono

    def _parse_redirect_target(
        self,
        headers: tuple[tuple[str, str], ...],
        *,
        current_host: str,
        allow_robots_target: bool,
    ) -> AllowedPage:
        locations = _header_values(headers, "Location")
        if len(locations) != 1:
            raise FetchError(BAD_REDIRECT)
        raw_loc = locations[0].strip(" \t")
        if not raw_loc or _has_control_or_non_ascii(raw_loc):
            raise FetchError(BAD_REDIRECT)
        if raw_loc.startswith("/"):
            if raw_loc.startswith("//") or "\\" in raw_loc:
                raise FetchError(REDIRECT_NOT_LISTED)
            target = AllowedPage(host=current_host, path=raw_loc)
        else:
            if len(raw_loc) < 8 or raw_loc[:8].lower() != "https://":
                raise FetchError(REDIRECT_NOT_LISTED)
            rest = raw_loc[8:]
            split_at = len(rest)
            for sep in ("/", "?", "#"):
                idx = rest.find(sep)
                if idx != -1 and idx < split_at:
                    split_at = idx
            authority = rest[:split_at]
            tail = rest[split_at:]
            if not authority or "@" in authority or "#" in tail or not tail.startswith("/"):
                raise FetchError(REDIRECT_NOT_LISTED)
            if ":" in authority:
                host, port_str = authority.split(":", 1)
                if ":" in port_str or port_str != "443":
                    raise FetchError(REDIRECT_NOT_LISTED)
            else:
                host = authority
            target = AllowedPage(host=host, path=tail)
        is_allowed_robots = (
            allow_robots_target
            and target.host in self._allowed_hosts
            and target.path == "/robots.txt"
        )
        if target not in self._allowed_pages and not is_allowed_robots:
            raise FetchError(REDIRECT_NOT_LISTED)
        return target

    def _ensure_allowed_by_robots(self, host: str, path: str) -> None:
        if host in self._robots_in_progress:
            raise FetchError(REDIRECT_LOOP)
        if host not in self._robots_parsers:
            self._load_robots_for_host(host)
        parser = self._robots_parsers[host]
        if parser is not None and not parser.can_fetch(self._settings.user_agent, path):
            self._close_host(host, ROBOTS_DISALLOWED)
            raise FetchError(ROBOTS_DISALLOWED)

    def _load_robots_for_host(self, host: str) -> None:
        self._robots_in_progress.add(host)
        robots_result: FetchedPage | None = None
        caught_code: str | None = None
        try:
            robots_result = self._fetch_loop(
                AllowedPage(host=host, path="/robots.txt"),
                kind=KIND_ROBOTS,
            )
        except FetchError as exc:
            caught_code = exc.code
        finally:
            self._robots_in_progress.discard(host)

        if caught_code is not None:
            if caught_code in (
                RUN_CAP_REACHED,
                HOST_CAP_REACHED,
                CLOCK_STUCK,
                RUN_BROKEN,
            ):
                raise FetchError(caught_code)
            closed_code = self._closed_hosts.get(host)
            if closed_code is not None:
                raise FetchError(closed_code)
            self._close_host(host, ROBOTS_UNREADABLE)
            raise FetchError(ROBOTS_UNREADABLE)

        assert robots_result is not None
        if robots_result.status in (404, 410):
            self._robots_parsers[host] = None
            return

        text: str | None = None
        decode_ok = True
        try:
            text = robots_result.body.decode("utf-8-sig")
        except UnicodeDecodeError:
            decode_ok = False
        if not decode_ok or text is None:
            self._close_host(host, ROBOTS_UNREADABLE)
            raise FetchError(ROBOTS_UNREADABLE)

        sanitized_lines, non_default_groups, first_default_delays = _scan_robots_for_parser(
            text.splitlines()
        )
        parser = urllib.robotparser.RobotFileParser()
        parse_ok = True
        try:
            parser.parse(sanitized_lines)
        except ValueError:
            parse_ok = False
        if not parse_ok:
            self._close_host(host, ROBOTS_UNREADABLE)
            raise FetchError(ROBOTS_UNREADABLE)

        chosen_delays = _chosen_group_crawl_delays(
            parser,
            self._settings.user_agent,
            non_default_groups,
            first_default_delays,
        )
        best_tuple: tuple[str, str] | None = None
        for raw_val in chosen_delays:
            parsed = _parse_plain_decimal_tuple(raw_val)
            if parsed is None:
                self._close_host(host, ROBOTS_UNREADABLE)
                raise FetchError(ROBOTS_UNREADABLE)
            if best_tuple is None or _cmp_decimal_tuples(parsed, best_tuple) > 0:
                best_tuple = parsed
        if best_tuple is not None:
            limit_tuple = _number_to_decimal_tuple(self._settings.crawl_delay_limit_seconds)
            if _cmp_decimal_tuples(best_tuple, limit_tuple) > 0:
                self._close_host(host, CRAWL_DELAY_TOO_LONG)
                raise FetchError(CRAWL_DELAY_TOO_LONG)
            delay_seconds = _decimal_tuple_to_float(best_tuple)
            if delay_seconds > float(self._settings.per_host_gap_seconds):
                self._host_gap_seconds[host] = delay_seconds

        self._robots_parsers[host] = parser

    def _backoff_seconds(self, retries_used: int) -> float:
        raw = float(self._settings.backoff_start_seconds) * (2 ** retries_used)
        return min(raw, float(self._settings.backoff_ceiling_seconds))

    def _fetch_loop(self, initial: AllowedPage, *, kind: str) -> FetchedPage:
        current = initial
        seen: set[AllowedPage] = {initial}
        retries_used = 0
        attempt = 1
        backoff_target_mono: float | None = None

        while True:
            self._check_caps(current.host)
            self._wait_before_send(current.host, backoff_target_mono)
            backoff_target_mono = None
            self._charge_cap(current.host)

            outcome = self._send_once(current.host, current.path, kind, attempt)
            if outcome.response is None:
                assert outcome.error_code is not None
                if (
                    outcome.error_code in (TIMEOUT, CONNECTION_ERROR)
                    and retries_used < self._settings.max_retries
                ):
                    backoff_target_mono = outcome.mono_end + self._backoff_seconds(retries_used)
                    retries_used += 1
                    attempt += 1
                    continue
                raise FetchError(outcome.error_code)

            resp = outcome.response
            status = resp.status
            if status == 200:
                return FetchedPage(
                    host=current.host,
                    path=current.path,
                    status=200,
                    body=resp.body,
                    sha256="",
                    dispatched_at=outcome.dispatched_at,
                )
            if kind == KIND_ROBOTS and status in (404, 410):
                return FetchedPage(
                    host=current.host,
                    path=current.path,
                    status=status,
                    body=b"",
                    sha256="",
                    dispatched_at=outcome.dispatched_at,
                )

            if status in _REDIRECT_STATUSES:
                target = self._parse_redirect_target(
                    resp.headers,
                    current_host=current.host,
                    allow_robots_target=(kind == KIND_ROBOTS),
                )
                if target in seen:
                    raise FetchError(REDIRECT_LOOP)
                closed_code = self._closed_hosts.get(target.host)
                if closed_code is not None:
                    raise FetchError(closed_code)
                if kind == KIND_ROBOTS and target.path == "/robots.txt":
                    if target.host in self._robots_in_progress:
                        raise FetchError(REDIRECT_LOOP)
                else:
                    self._ensure_allowed_by_robots(target.host, target.path)
                seen.add(target)
                current = target
                attempt = 1
                continue

            if _is_retryable_status(status):
                self._apply_retry_after(
                    current.host,
                    resp.headers,
                    outcome.mono_end,
                    outcome.utc_end,
                )
                if retries_used < self._settings.max_retries:
                    backoff_target_mono = outcome.mono_end + self._backoff_seconds(retries_used)
                    retries_used += 1
                    attempt += 1
                    continue

            raise FetchError(BAD_STATUS)


def open_fetch_run(
    settings: FetchSettings,
    *,
    send: Callable[[str, str, str, float, int, float], SendResponse],
    clock: object,
    sleep: Callable[[float], object],
    record: Callable[[RequestRecord], object],
) -> FetchRun:
    """Validate settings and dependencies first, then open one polite FetchRun."""
    return FetchRun(
        settings,
        send=send,
        clock=clock,
        sleep=sleep,
        record=record,
    )
