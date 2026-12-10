#!/usr/bin/env python3
"""TFM Observation Console, O2 telemetry step 2 (s159a, fix rounds s161r, s164r): SER8 receiver for the Proxmox
Metric Server push.

Read-only observation. Python standard library only. Receives InfluxDB line protocol over UDP from the
Proxmox hosts' built-in metric server push (pvestatd, about every 10 s) and writes one JSON-lines file per
host per UTC day:

    <root>/<node>/<YYYY-MM-DD>.jsonl        root default: ~/tfm_observation_cache/live/proxmox

Each written line is one received metric line, classification "live" (O3 channel):

    {"classification": "live", "format": "tfm.proxmox_metric_line.v1",
     "received_at": "<ISO UTC>", "received_at_s": <float>, "source_ip": "...", "node": "<allow-list name>",
     "line_sha256": "<sha256 of the raw received line bytes>",
     "measurement": "...", "tags": {...}, "fields": {...},
     "timestamp_raw": "<digits as sent, or empty>", "measured_at_s": <float>,
     "measured_at_source": "line_timestamp_<unit>" | "receive_time (line had no timestamp)",
     "time_skew_s": <measured_at_s - received_at_s>, "time_check": "ok" | "outside_window"}

Nothing here sends anything, polls anything or talks to a Proxmox host, rig or GPU. The Proxmox side pushes;
this only listens. Proxmox side (the owner runs it, on one cluster node; this file does not):

    pvesh create /cluster/metrics/server/tfm-ser8 --type influxdb --influxdbproto udp \\
        --server <SER8 LAN IP> --port 8089

Bounds (O2-I), all per sending host unless stated:
  - source allow-list first: a kernel socket filter drops every other source before the socket queue (no
    firewall, by owner ruling 2026-12-08; the refusal lives in the receiver's own socket), and the loop
    checks the source again in case the filter could not be attached;
  - max datagram size (default 1500, the Proxmox plugin's default `mtu`);
  - datagram token bucket (--max-pps); a per-host queue of accepted datagrams, served round-robin, with the
    kernel queue drained between datagrams, so one host's expensive lines never delay another host's;
  - line token bucket (--max-lines-per-s, --line-burst), taken before a line is decoded or parsed;
  - CPU budget for line work (--cpu-s-per-s, --cpu-burst-s) and written-bytes budget (--write-bytes-per-s,
    --write-burst-bytes; by default a day file cannot fill in under 12 h);
  - max line length; max bytes per host per day; max total bytes, with oldest-day removal only of
    <node>/<YYYY-MM-DD>.jsonl regular files inside the root directory opened at start (held as a
    directory descriptor, so a later rename or symlink swap of the path cannot redirect writes or removals).
Bad input is counted per reason (and per host) and dropped; nothing in a datagram can stop the loop. Every
line the receiver saw and did not write is counted: per line, or, for a refused datagram, as the datagram plus
the lines inside it (lines_in_refused_datagrams). Datagrams the kernel dropped are counted by the kernel
(kernel_udp_drops; host_udp_rcvbuf_errors separates buffer overflow from source-filter refusals); their lines
cannot be counted. Nothing is logged per line or per packet: each kind of problem is logged at most once per
status interval, and drop counts are summarised at each status write. Counters go to
<root>/_receiver_status.json every --status-interval seconds (monotonic clock).

Subcommands:
    listen     run the UDP receiver (the systemd user unit runs this)
    summarise  turn one day file into contract-v1.1 measurement series (JSON on stdout or --out)
"""
import argparse
import collections
import datetime
import fcntl
import ctypes
import hashlib
import ipaddress
import json
import math
import os
import re
import select
import signal
import socket
import stat
import sys
import time

FORMAT = "tfm.proxmox_metric_line.v1"
CLASSIFICATION = "live"
SCHEMA_VERSION = "o2.v1"

DEFAULT_BIND = "0.0.0.0"
DEFAULT_PORT = 8089
DEFAULT_ROOT = os.path.join("~", "tfm_observation_cache", "live", "proxmox")
# Source allow-list: Proxmox host address -> folder name. Addresses and names from CLAUDE.md section 3
# (committed, corrected 2026-12-08 row B127). The folder name is a label for the sending host; the line's
# own tags (host=, object=, vmid=) are kept unchanged in every record.
DEFAULT_ALLOW = {
    "192.168.3.128": "pve-zeus",
    "192.168.3.121": "pve-rig6600",
    "192.168.3.155": "pve-rig6600b",
    "192.168.3.163": "pve-rig6600c",
}
# The Proxmox InfluxDB plugin batches lines into datagrams of at most its `mtu` option (default 1500). If the
# owner raises `--mtu` on the Proxmox side, raise --max-packet-bytes to match; too-large datagrams show up as
# drops.packet_too_large in the status file.
DEFAULT_MAX_PACKET_BYTES = 1500
DEFAULT_MAX_LINE_BYTES = 4096
DEFAULT_MAX_PPS = 50                      # datagrams per second, per host (bucket holds 1 s worth)
DEFAULT_MAX_LINES_PER_S = 20.0            # lines per second, per host, sustained
DEFAULT_LINE_BURST = 1000                 # lines per host in one burst (one pvestatd cycle arrives at once)
DEFAULT_MAX_DAY_BYTES = 128 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_MAX_TIME_SKEW_S = 3600.0          # |line time - receive time| above this is flagged, not dropped
# Per-host CPU budget for line work (decode, parse, encode, write), in seconds of loop time per second
# (s163b N3). Four hosts at the sustained rate use at most 8% of the one receive loop, and at most 0.4 s in
# total for their bursts (0.1 s each), so a host that sends the most expensive lines it can cannot make the loop fall
# behind and the kernel drop another host's data. Measured on VM101 (s164r c2_line_cost): a realistic line
# costs about 100 us, the worst 1.5 kB line about 2 ms, so 0.02 s/s is about 200 realistic lines per second
# (10x --max-lines-per-s) and the 0.1 s burst about 1000 realistic lines.
DEFAULT_CPU_S_PER_S = 0.02
DEFAULT_CPU_BURST_S = 0.1
# Per-host written-bytes budget (s163b N4): by default a host's day file cannot fill in less than 12 hours
# (rate = max_day_bytes / 43200), so a spoofed flood can no longer lock a host out of most of a day.
DAY_FILL_MIN_S = 43200.0
DEFAULT_WRITE_BURST_BYTES = 4 * 1024 * 1024
MIN_WRITE_BURST_BYTES = 64 * 1024
DEFAULT_RCVBUF_BYTES = 4 * 1024 * 1024    # asked for; the kernel caps it at net.core.rmem_max (status shows it)
# Datagrams waiting per host between the socket and the line work (s163b N3). The loop drains the kernel
# queue into these between datagrams and serves hosts round-robin, so a genuine datagram waits behind at most
# one datagram of each other host, and the small kernel buffer (net.core.rmem_max, 208 KiB on a stock Ubuntu)
# is emptied every millisecond even while one host's lines are expensive.
HOST_QUEUE_DATAGRAMS = 256
DRAIN_MAX = 4096                          # datagrams read from the socket per drain
HOOK_EVERY_S = 0.001                      # inside a many-line datagram, drain the socket this often. At 40k
# pps of 1500-byte datagrams a 208 KiB buffer fills in under 5 ms (s165e finding 1: 5 ms lost an innocent
# host's datagrams; 1 ms did not, evidence/runs/probe_n3_rate_after*.log); an empty drain is one recvfrom
STOP_GRACE_S = 10                         # after SIGTERM, SIGALRM's default action ends the process if the
                                          # loop has not finished by then (s163b N1: never hang a stop)
DEFAULT_STATUS_INTERVAL = 60.0
DEFAULT_SUMMARY_MAX_BYTES = 2 * 1000 * 1000   # contract rule 7: each record <= 2 MB
RECV_BUFFER = 65536                       # larger than any UDP payload, so a datagram is never cut short
PRUNE_TARGET = 0.9                        # prune down to 90% of the total cap (hysteresis)
INT64_MIN, INT64_MAX = -(2 ** 63), 2 ** 63 - 1

NODE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
DAY_FILE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.jsonl$")
STATUS_FILE = "_receiver_status.json"

DROP_REASONS = ("source_not_allowed", "packet_too_large", "rate_limited", "line_rate_limited",
                "queue_full", "cpu_budget", "line_too_long", "decode_error", "malformed", "byte_rate_limited",
                "day_file_full", "total_cap", "write_error", "internal_error", "recv_error")
# reasons that refuse a whole datagram; the lines inside it are counted too (lines_in_refused_datagrams)
DATAGRAM_REASONS = ("source_not_allowed", "packet_too_large", "rate_limited", "queue_full")
FLAG_NAMES = ("time_outside_window",)

_INT_RE = re.compile(r"^-?\d{1,19}i$")
_UINT_RE = re.compile(r"^\d{1,20}u$")
# The dot sits inside an optional group so that no two quantifiers can take the same digits: linear time on
# any input (s160r finding 1: the old pattern backtracked quadratically on long digit runs).
_FLOAT_RE = re.compile(r"^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d{1,3})?$")
_TS_RE = re.compile(r"^-?\d{1,19}$")
# C0 controls, DEL and C1 controls (incl. 8-bit CSI) are refused anywhere in a line: Proxmox sends none,
# and they must never reach a terminal or the browser raw. Also refused (s163b N6): the Unicode line and
# paragraph separators U+2028/U+2029 (str.splitlines() splits on them), zero-width characters, bidi
# embeddings, overrides and isolates, word joiner and invisible operators, and the BOM / ZWNBSP: they can
# split a record for a splitlines() reader or make a measurement name look like another one.
_CTRL_RE = re.compile("[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]")
_TRUE = ("t", "T", "true", "True", "TRUE")
_FALSE = ("f", "F", "false", "False", "FALSE")
# every byte mapped to "\n" (10), "\r" (13), or "a" (97) for single-pass line counting and scanning
_LINE_TABLE = bytes(10 if b == 10 else (13 if b == 13 else 97) for b in range(256))


def _scan_lines(data):
    """Return (line_count, raw_bytes, translated_bytes, has_leading) in one uniform C-speed pass."""
    b = data if isinstance(data, bytes) else bytes(data)
    t = b.translate(_LINE_TABLE)
    lead = bool(t) and (t[0] == 97 or (t[0] == 13 and len(t) >= 2 and t[1] != 10))
    n = t.count(b"\na") + t.count(b"\n\ra") + t.count(b"\n\r\r") + (1 if lead else 0)
    return n, b, t, lead


def _iter_lines(b, t, n_lines, lead):
    """Yield non-empty line byte slices matching Receiver._process's rule, lazily in O(bytes) total."""
    n = len(t)
    seen = 0
    pos = 0
    p1 = p2 = p3 = None
    start = 0 if lead else None
    while seen < n_lines:
        if start is None:
            if p1 is None or (p1 != -1 and p1 < pos):
                p1 = t.find(b"\na", pos)
            if p2 is None or (p2 != -1 and p2 < pos):
                p2 = t.find(b"\n\ra", pos)
            if p3 is None or (p3 != -1 and p3 < pos):
                p3 = t.find(b"\n\r\r", pos)
            nxt = p1
            if p2 != -1 and (nxt == -1 or p2 < nxt):
                nxt = p2
            if p3 != -1 and (nxt == -1 or p3 < nxt):
                nxt = p3
            if nxt == -1:
                break
            start = nxt + 1
        nl = t.find(b"\n", start)
        end = n if nl < 0 else nl
        raw = b[start:end]
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        yield raw
        seen += 1
        if nl < 0:
            break
        pos = nl
        start = None


def count_lines(data):
    """Number of lines in a datagram, by the rule Receiver._process uses: segments between "\\n", one
    trailing "\\r" removed, empty segments are separators, not lines. One uniform C-speed pass over the
    bytes and no per-line object, so refusing a datagram costs the same for 1 line or 32,000 with no
    \\r\\n slow path."""
    return _scan_lines(data)[0]


class LineError(ValueError):
    """A metric line that is not valid InfluxDB line protocol."""


# ---------------------------------------------------------------------------------------------------------
# InfluxDB line protocol parser (no eval; one pass per split; escapes per the protocol)
# ---------------------------------------------------------------------------------------------------------

def _split_unescaped(text, sep, quote_aware):
    """Split on unescaped `sep`. In quote-aware mode a '"' right after an unescaped '=' opens a string
    value that runs to the next unescaped '"'; `sep` inside it does not split. Escapes are kept."""
    # fast path (s163b N3): with no backslash, and no quote where quotes matter, nothing is escaped or
    # quoted, so the result is exactly str.split (C speed instead of a Python loop per character)
    if "\\" not in text and (not quote_aware or '"' not in text):
        return text.split(sep)
    parts, buf = [], []
    i, n = 0, len(text)
    in_str = False
    after_eq = False
    while i < n:
        c = text[i]
        if in_str:
            if c == "\\" and i + 1 < n and text[i + 1] in "\"\\":
                buf.append(text[i:i + 2])
                i += 2
                continue
            if c == '"':
                in_str = False
            buf.append(c)
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            buf.append(text[i:i + 2])
            i += 2
            after_eq = False
            continue
        if quote_aware and c == '"' and after_eq:
            in_str = True
            buf.append(c)
            after_eq = False
            i += 1
            continue
        if c == sep:
            parts.append("".join(buf))
            buf = []
            after_eq = False
            i += 1
            continue
        after_eq = (c == "=")
        buf.append(c)
        i += 1
    if in_str:
        raise LineError("unterminated string value")
    parts.append("".join(buf))
    return parts


def _first_unescaped(text, ch):
    if "\\" not in text:
        return text.find(ch)
    i, n = 0, len(text)
    while i < n:
        if text[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if text[i] == ch:
            return i
        i += 1
    return -1


def _unescape(text, chars):
    if "\\" not in text:
        return text
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n and text[i + 1] in chars:
            out.append(text[i + 1])
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _split_kv(item, what):
    if what == "tag":
        kv = _split_unescaped(item, "=", quote_aware=False)
        if len(kv) != 2:
            raise LineError("tag without exactly one '=': %r" % item[:80])
        return kv[0], kv[1]
    # field: split on the first unescaped '=' only (a string value may contain '=')
    i = _first_unescaped(item, "=")
    if i < 0:
        raise LineError("field without '=': %r" % item[:80])
    return item[:i], item[i + 1:]


def _parse_field_value(raw):
    if raw.startswith('"'):
        if len(raw) < 2 or not raw.endswith('"'):
            raise LineError("bad string value")
        inner = raw[1:-1]
        # an unescaped '"' inside means the splitter saw a malformed value
        j = 0
        while j < len(inner):
            if inner[j] == "\\" and j + 1 < len(inner):
                j += 2
                continue
            if inner[j] == '"':
                raise LineError("stray quote in string value")
            j += 1
        return _unescape(inner, "\"\\")
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    if _INT_RE.match(raw):
        v = int(raw[:-1])
        if not INT64_MIN <= v <= INT64_MAX:
            raise LineError("integer out of int64 range")
        return v
    if _UINT_RE.match(raw):
        v = int(raw[:-1])
        if v >= 2 ** 64:
            raise LineError("unsigned out of uint64 range")
        return v
    if _FLOAT_RE.match(raw):
        v = float(raw)
        if not math.isfinite(v):
            raise LineError("non-finite float")
        return v
    raise LineError("unrecognised field value %r" % raw[:40])


def parse_line(line):
    """Parse one InfluxDB line-protocol line (str, no newline).

    Returns (measurement, tags: dict, fields: dict, timestamp_raw: str or "").
    Raises LineError for anything that is not valid line protocol, including control characters, duplicate
    tag or field keys and timestamps outside int64."""
    if not line or line.strip() == "":
        raise LineError("empty line")
    if line[0] in " \t":
        raise LineError("leading whitespace")
    if _CTRL_RE.search(line):
        raise LineError("control character in line")
    # The key section (measurement and tags) ends at the first unescaped space; quotes have no meaning in it.
    cut = _first_unescaped(line, " ")
    if cut < 0:
        raise LineError("expected 'key fields [timestamp]', got 1 section")
    key_section, rest = line[:cut], line[cut + 1:]
    sections = [key_section] + _split_unescaped(rest, " ", quote_aware=True)
    # tolerate trailing spaces only
    while len(sections) > 2 and sections[-1] == "":
        sections.pop()
    if len(sections) not in (2, 3):
        raise LineError("expected 'key fields [timestamp]', got %d sections" % len(sections))
    if any(s == "" for s in sections):
        raise LineError("empty section (double space)")
    key = _split_unescaped(sections[0], ",", quote_aware=False)
    measurement = _unescape(key[0], ", ")
    if not measurement:
        raise LineError("empty measurement")
    tags = {}
    for item in key[1:]:
        k, v = _split_kv(item, "tag")
        k, v = _unescape(k, ",= "), _unescape(v, ",= ")
        if not k or not v:
            raise LineError("empty tag key or value")
        if k in tags:
            raise LineError("duplicate tag key %r" % k[:40])
        tags[k] = v
    fields = {}
    for item in _split_unescaped(sections[1], ",", quote_aware=True):
        if item == "":
            raise LineError("empty field")
        k, raw = _split_kv(item, "field")
        k = _unescape(k, ",= ")
        if not k:
            raise LineError("empty field key")
        if k in fields:
            raise LineError("duplicate field key %r" % k[:40])
        fields[k] = _parse_field_value(raw)
    if not fields:
        raise LineError("no fields")
    ts = ""
    if len(sections) == 3:
        ts = sections[2]
        if not _TS_RE.match(ts):
            raise LineError("bad timestamp %r" % ts[:40])
        if not INT64_MIN <= int(ts) <= INT64_MAX:
            raise LineError("timestamp out of int64 range")
    return measurement, dict(sorted(tags.items())), fields, ts


def timestamp_to_seconds(ts_raw):
    """Line protocol gives no precision with the timestamp; infer it from magnitude.
    Returns (seconds: float, unit: str). Proxmox's InfluxDB plugin sends nanoseconds (UNVERIFIED on our
    hosts until the first real push); the unit inferred is written into every record, and the receiver
    checks the result against receive time (time_check), so a wrong inference is flagged, not hidden."""
    v = int(ts_raw)
    a = abs(v)
    if a >= 10 ** 17:
        return v / 1e9, "ns"
    if a >= 10 ** 14:
        return v / 1e6, "us"
    if a >= 10 ** 11:
        return v / 1e3, "ms"
    return float(v), "s"


# ---------------------------------------------------------------------------------------------------------
# Receiver
# ---------------------------------------------------------------------------------------------------------

def _iso(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).isoformat(timespec="milliseconds")


def _utc_day(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime("%Y-%m-%d")


_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
# O_NONBLOCK on every open (s163b N1): a FIFO planted at a directory or file name fails at once (ENOTDIR,
# ENXIO) instead of blocking the loop in open() until a reader appears.
_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _NOFOLLOW | _NONBLOCK


def check_ipv4(ip):
    """Canonical dotted-quad text of an IPv4 address; ValueError for anything else (s163b N8: inet_aton
    accepted forms such as '192.168.1' or '3232236416' that never equal a received source address)."""
    if not isinstance(ip, str) or ip.strip() != ip:
        raise ValueError("not an IPv4 address: %r" % (ip,))
    try:
        addr = ipaddress.IPv4Address(ip)
    except ipaddress.AddressValueError:
        raise ValueError("not an IPv4 address: %r" % ip)
    if str(addr) != ip:
        raise ValueError("IPv4 address not in canonical dotted-quad form: %r (use %s)" % (ip, addr))
    return str(addr)


def kernel_udp_counters(inode):
    """(drops, rx_queue_bytes) for the UDP socket with this inode, from /proc/net/udp{,6}; None if not found.
    The kernel's per-socket drop counter counts datagrams it dropped because the socket buffer was full AND
    datagrams the source filter refused (both increment sk_drops); the receiver cannot see either any other
    way. host_udp_counters() separates the buffer-full part, host-wide."""
    for path in ("/proc/net/udp", "/proc/net/udp6"):
        try:
            with open(path, encoding="ascii", errors="replace") as fh:
                next(fh, None)
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 13 and parts[9] == str(inode):
                        return int(parts[12]), int(parts[4].split(":")[1], 16)
        except (OSError, ValueError, IndexError):
            continue
    return None


def host_udp_counters():
    """Host-wide UDP counters from /proc/net/snmp (this network namespace): {'RcvbufErrors': n,
    'InErrors': n, ...}; None if unreadable. RcvbufErrors counts only datagrams dropped for a full socket
    buffer (any UDP socket on the host); a datagram refused by a socket filter counts in InErrors, not here."""
    try:
        with open("/proc/net/snmp", encoding="ascii", errors="replace") as fh:
            rows = [line.split() for line in fh if line.startswith("Udp:")]
        if len(rows) >= 2:
            return {k: int(v) for k, v in zip(rows[0][1:], rows[1][1:])}
    except (OSError, ValueError):
        pass
    return None


# Classic BPF (SO_ATTACH_FILTER), Linux. A socket filter runs in the kernel before a datagram is queued on
# the socket, so a source that is not on the allow-list never takes queue space or loop time (s163b N2; the
# owner rejected a network firewall on 2026-12-08, so the refusal lives in the receiver's own socket).
SO_ATTACH_FILTER = 26
_BPF_LD_W_ABS, _BPF_JEQ_K, _BPF_RET_K = 0x20, 0x15, 0x06
_SKF_NET_OFF = -0x100000                  # offsets relative to the network (IP) header
_IPV4_SRC_OFF = 12


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8),
                ("k", ctypes.c_uint32)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(_SockFilter))]


def source_filter_program(ips):
    """[(code, jt, jf, k)]: accept a datagram whose IPv4 source is in `ips`, drop every other one."""
    ips = sorted({int(ipaddress.IPv4Address(ip)) for ip in ips})
    if not 1 <= len(ips) <= 200:
        raise ValueError("source filter wants 1..200 addresses")
    n = len(ips)
    prog = [(_BPF_LD_W_ABS, 0, 0, (_SKF_NET_OFF + _IPV4_SRC_OFF) & 0xFFFFFFFF)]
    for i, ip in enumerate(ips):
        # on a match jump to the accept at the end; instructions left after this one: (n - 1 - i) + 1 drop
        prog.append((_BPF_JEQ_K, n - i, 0, ip))
    prog.append((_BPF_RET_K, 0, 0, 0))             # drop
    prog.append((_BPF_RET_K, 0, 0, 0xFFFFFFFF))    # accept whole datagram
    return prog


def attach_source_filter(sock, ips):
    """Attach the allow-list filter to `sock`. Returns a status block for the status file."""
    try:
        prog = source_filter_program(ips)
        arr = (_SockFilter * len(prog))(*[_SockFilter(*ins) for ins in prog])
        fprog = _SockFprog(len(prog), ctypes.cast(arr, ctypes.POINTER(_SockFilter)))
        sock.setsockopt(socket.SOL_SOCKET, SO_ATTACH_FILTER, bytes(fprog))   # the kernel copies it now
    except (OSError, ValueError, TypeError) as e:
        return {"value": None, "status": "not_recorded",
                "reason": "source filter not attached (%s); non-allow-listed datagrams reach the loop and "
                          "are refused there (drops.source_not_allowed)" % e}
    return {"value": "attached", "status": "recorded", "allowed_sources": sorted(ips),
            "reason": "kernel socket filter: datagrams from any other source are dropped before the socket "
                      "queue; they are counted only in kernel_udp_drops.value (not in drops)"}


def _worst_record_envelope_bytes():
    """Byte length of a JSONL record with empty measurement/tags/fields and worst-case fixed envelope
    fields, plus 2 bytes for an optional torn-tail newline boundary and trailing newline."""
    sample = {
        "classification": CLASSIFICATION,
        "format": FORMAT,
        "received_at": "9999-12-31T23:59:59.999+00:00",
        "received_at_s": 253402300799.999,
        "source_ip": "255.255.255.255",
        "node": "N" * 64,
        "line_sha256": "0" * 64,
        "measurement": "",
        "tags": {},
        "fields": {},
        "timestamp_raw": str(INT64_MIN),
        "measured_at_s": float(INT64_MIN),
        "measured_at_source": "receive_time (line had no timestamp)",
        "time_skew_s": float(INT64_MIN),
        "time_check": "outside_window",
    }
    return len(json.dumps(sample, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")) + 2


_RECORD_ENVELOPE_BYTES = _worst_record_envelope_bytes()


def min_write_burst_for_line(max_line_bytes):
    """Minimum write_burst_bytes so any valid line up to `max_line_bytes` fits in one burst (s168b F5).
    Worst-case JSON ASCII expansion per input byte is 7/2 (2-byte UTF-8 key + '=1e15,' -> 28 bytes from 8),
    plus the fixed envelope bytes."""
    return max(MIN_WRITE_BURST_BYTES, _RECORD_ENVELOPE_BYTES + (7 * int(max_line_bytes) + 1) // 2)


class Config:
    def __init__(self, root=DEFAULT_ROOT, allow=None, max_packet_bytes=DEFAULT_MAX_PACKET_BYTES,
                 max_line_bytes=DEFAULT_MAX_LINE_BYTES, max_pps=DEFAULT_MAX_PPS,
                 max_day_bytes=DEFAULT_MAX_DAY_BYTES, max_total_bytes=DEFAULT_MAX_TOTAL_BYTES,
                 status_interval=DEFAULT_STATUS_INTERVAL, max_lines_per_s=DEFAULT_MAX_LINES_PER_S,
                 line_burst=DEFAULT_LINE_BURST, max_time_skew_s=DEFAULT_MAX_TIME_SKEW_S,
                 cpu_s_per_s=DEFAULT_CPU_S_PER_S, cpu_burst_s=DEFAULT_CPU_BURST_S,
                 write_bytes_per_s=None, write_burst_bytes=None, cpu_debt_s=None):
        self.root = os.path.abspath(os.path.expanduser(root))
        raw_allow = dict(DEFAULT_ALLOW if allow is None else allow)
        if not raw_allow:
            raise ValueError("allow-list is empty")
        self.allow = {}
        for ip, name in raw_allow.items():
            if not isinstance(name, str) or not NODE_RE.match(name):
                raise ValueError("bad node name %r for %s" % (name, ip))
            self.allow[check_ipv4(ip)] = name
        for name, v in (("max_packet_bytes", max_packet_bytes), ("max_line_bytes", max_line_bytes),
                        ("max_pps", max_pps), ("max_day_bytes", max_day_bytes),
                        ("max_total_bytes", max_total_bytes), ("status_interval", status_interval),
                        ("max_lines_per_s", max_lines_per_s), ("line_burst", line_burst),
                        ("max_time_skew_s", max_time_skew_s), ("cpu_s_per_s", cpu_s_per_s),
                        ("cpu_burst_s", cpu_burst_s)):
            if not _num_ok(v):
                raise ValueError("%s must be finite and > 0" % name)
        # byte caps are whole bytes; int() would turn 0.5 into a 0-byte cap (s165e finding 7)
        for name, v in (("max_packet_bytes", max_packet_bytes), ("max_line_bytes", max_line_bytes),
                        ("max_day_bytes", max_day_bytes), ("max_total_bytes", max_total_bytes)):
            if v != int(v):
                raise ValueError("%s must be a whole number of bytes, got %r" % (name, v))
        if write_bytes_per_s is None:
            write_bytes_per_s = max_day_bytes / DAY_FILL_MIN_S
        min_write_burst = min_write_burst_for_line(int(max_line_bytes))
        if write_burst_bytes is None:
            # 1/32 of a day file, capped at 4 MiB, and at least one worst-case record for max_line_bytes
            write_burst_bytes = max(min_write_burst, min(DEFAULT_WRITE_BURST_BYTES, max_day_bytes / 32))
        for name, v in (("write_bytes_per_s", write_bytes_per_s), ("write_burst_bytes", write_burst_bytes)):
            if not _num_ok(v):
                raise ValueError("%s must be finite and > 0" % name)
        # a bucket holds `rate` (or `burst`) tokens and a datagram or line needs a whole one; below 1 nothing
        # would ever pass (s163b N7)
        if max_pps < 1:
            raise ValueError("max_pps must be >= 1")
        if write_burst_bytes < min_write_burst:
            raise ValueError("write_burst_bytes must be >= %d (a record must fit in a burst)"
                             % min_write_burst)
        if cpu_s_per_s > 1:
            raise ValueError("cpu_s_per_s must be <= 1 (seconds of loop time per second)")
        # every host can fill its day file on the same day; the total must hold all of them, or the total cap
        # would refuse today's data with nothing older left to remove (s160r finding 7)
        n_nodes = len(set(self.allow.values()))
        if n_nodes * max_day_bytes > max_total_bytes:
            raise ValueError("max_total_bytes must be >= hosts x max_day_bytes (%d x %d)"
                             % (n_nodes, max_day_bytes))
        if line_burst < 1:
            raise ValueError("line_burst must be >= 1")
        if cpu_debt_s is None:
            cpu_debt_s = cpu_burst_s
        if not _num_ok(cpu_debt_s, allow_zero=True):
            raise ValueError("cpu_debt_s must be finite and >= 0")
        self.max_packet_bytes = int(max_packet_bytes)
        self.max_line_bytes = int(max_line_bytes)
        self.max_pps = float(max_pps)
        self.max_day_bytes = int(max_day_bytes)
        self.max_total_bytes = int(max_total_bytes)
        self.status_interval = float(status_interval)
        self.max_lines_per_s = float(max_lines_per_s)
        self.line_burst = float(line_burst)
        self.max_time_skew_s = float(max_time_skew_s)
        self.cpu_s_per_s = float(cpu_s_per_s)
        self.cpu_burst_s = float(cpu_burst_s)
        self.cpu_debt_s = float(cpu_debt_s)
        self.write_bytes_per_s = float(write_bytes_per_s)
        self.write_burst_bytes = float(write_burst_bytes)

    def as_dict(self):
        return {"root": self.root, "allow": self.allow, "max_packet_bytes": self.max_packet_bytes,
                "max_line_bytes": self.max_line_bytes, "max_pps_per_host": self.max_pps,
                "max_lines_per_s_per_host": self.max_lines_per_s, "line_burst_per_host": self.line_burst,
                "max_day_bytes": self.max_day_bytes, "max_total_bytes": self.max_total_bytes,
                "max_time_skew_s": self.max_time_skew_s, "status_interval": self.status_interval,
                "cpu_s_per_s_per_host": self.cpu_s_per_s, "cpu_burst_s_per_host": self.cpu_burst_s,
                "cpu_debt_s_per_host": self.cpu_debt_s,
                "write_bytes_per_s_per_host": self.write_bytes_per_s,
                "write_burst_bytes_per_host": self.write_burst_bytes}


def _num_ok(v, allow_zero=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v) and (v >= 0 if allow_zero else v > 0)
    except OverflowError:
        return False


class _Bucket:
    __slots__ = ("rate", "cap", "tokens", "floor", "t")

    def __init__(self, rate, cap, now, floor=0.0):
        self.rate, self.cap, self.tokens, self.floor, self.t = rate, cap, cap, floor, now

    def _refill(self, now):
        elapsed = max(0.0, now - self.t)
        self.t = now
        self.tokens = min(self.cap, self.tokens + elapsed * self.rate)

    def take(self, now, cost=1.0):
        self._refill(now)
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False

    def positive(self, now):
        """For a cost known only afterwards (CPU time): work may start while the balance is above zero."""
        self._refill(now)
        return self.tokens > 0.0

    def charge(self, cost):
        self.tokens = max(self.floor, self.tokens - cost)


class Receiver:
    """Datagram handling and bounded storage. `handle_datagram` is the whole per-packet path and never
    raises. `clock` is injectable for tests.

    All file operations go through a directory descriptor for the root opened at start (`dir_fd=`), and
    every directory and file is opened with O_NOFOLLOW and O_NONBLOCK, and a day file is used only if it is
    a regular file with one link, so nothing can be written or removed outside the directory that was the
    root when the receiver started, and no planted FIFO can block the loop.

    Clocks: `clock` is wall time (record stamps, day files). `mono` paces the buckets and the status
    interval, so a wall-clock step cannot stop status writes or refill a bucket (s163b N5); if a test injects
    `clock` only, it paces those too. `cpu_clock` measures line work for the CPU budget."""

    def __init__(self, config, clock=None, log=None, mono=None, cpu_clock=None):
        self.cfg = config
        self.clock = clock or time.time
        self.mono = mono or (clock if clock is not None else time.monotonic)
        self.cpu_clock = cpu_clock or time.perf_counter
        self.log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
        self.drops = {r: 0 for r in DROP_REASONS}
        self.lines_in_refused_datagrams = {r: 0 for r in DATAGRAM_REASONS}
        self.ignored = {"comment_lines": 0, "blank_lines": 0}
        self.empty_datagrams_refused = {"line_rate_limited": 0, "cpu_budget": 0}
        self.flags = {f: 0 for f in FLAG_NAMES}
        self.packets = 0
        self.lines_written = 0
        self.bytes_written = 0
        self.prunes = []                      # last few removed files (bounded)
        self.last_packet = {}                 # node -> ISO
        self.future_day_files = []            # day files dated after today, seen at the last prune
        now = self.clock()
        mnow = self.mono()
        nodes = sorted(set(self.cfg.allow.values()))
        c = self.cfg
        self._pkt_buckets = {n: _Bucket(c.max_pps, c.max_pps, mnow) for n in nodes}
        self._line_buckets = {n: _Bucket(c.max_lines_per_s, c.line_burst, mnow) for n in nodes}
        self._cpu_buckets = {n: _Bucket(c.cpu_s_per_s, c.cpu_burst_s, mnow, floor=-c.cpu_debt_s)
                             for n in nodes}
        self._byte_buckets = {n: _Bucket(c.write_bytes_per_s, c.write_burst_bytes, mnow) for n in nodes}
        # per-host view (s163b N10): which host a drop belongs to, and when a line was last written for it
        self.by_node = {n: {"drops": {}, "lines_written": 0, "packets_accepted": 0, "time_outside_window": 0}
                        for n in nodes}
        self.last_line_written = {}           # node -> ISO
        self._queues = {n: collections.deque() for n in nodes}   # node -> deque of (data, src, now, mnow)
        self._rr = collections.deque(nodes)   # round-robin order
        self.drain_hook = None                # serve() sets it: empty the kernel queue during long datagrams
        self._last_hook = 0.0
        self.source_filter = {"value": None, "status": "not_recorded", "reason": "no socket attached"}
        self.rcvbuf_bytes = None
        self._open = {}                       # node -> [day, fd, size, needs_newline_boundary]
        self._full_noted = set()              # (node, day) already logged as full
        self._noted = set()                   # problem keys logged since the last status write
        self._no_prune_day = None             # day on which pruning found nothing left to remove
        self._prune_exhausted = False
        self._started = now
        self._last_status = None
        self._last_logged_drops = dict(self.drops)
        self._last_kernel_drops = None
        self._last_host_rcvbuf = None
        self.sock_inode = None
        self._root_fd = None
        self._root_id = None
        self._ensure_root()
        self.total_bytes = self._scan_total()

    # -- logging ------------------------------------------------------------------------------------------
    def _log_once(self, key, msg):
        """Log a problem at most once per status interval per key; the counters carry the totals."""
        if key in self._noted:
            return
        if len(self._noted) < 256:
            self._noted.add(key)
            self.log(msg)

    # -- storage ------------------------------------------------------------------------------------------
    def _ensure_root(self):
        try:
            os.makedirs(self.cfg.root, mode=0o750, exist_ok=True)
            fd = os.open(self.cfg.root, _DIR_FLAGS)
        except OSError as e:
            raise RuntimeError("receiver root %s is not a plain directory (%s)" % (self.cfg.root, e))
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            os.close(fd)
            raise RuntimeError("receiver root %s is not a plain directory" % self.cfg.root)
        self._root_fd = fd
        self._root_id = (st.st_dev, st.st_ino)

    def root_path_unchanged(self):
        """True if the root path still names the directory opened at start (not renamed, not swapped)."""
        try:
            st = os.stat(self.cfg.root, follow_symlinks=False)
        except OSError:
            return False
        return stat.S_ISDIR(st.st_mode) and (st.st_dev, st.st_ino) == self._root_id

    def _node_dir_fd(self, node, create):
        if create:
            try:
                os.mkdir(node, 0o750, dir_fd=self._root_fd)
            except FileExistsError:
                pass
        return os.open(node, _DIR_FLAGS, dir_fd=self._root_fd)   # ELOOP/ENOTDIR for a symlink or a file

    def _day_files(self):
        """Every <node>/<YYYY-MM-DD>.jsonl regular file in the root (no symlinks followed)."""
        out = []
        try:
            nodes = os.listdir(self._root_fd)
        except OSError:
            return out
        for node in nodes:
            if not NODE_RE.match(node):
                continue
            try:
                nfd = self._node_dir_fd(node, create=False)
            except OSError:
                continue
            try:
                names = os.listdir(nfd)
                for name in names:
                    m = DAY_FILE_RE.match(name)
                    if not m:
                        continue
                    try:
                        st = os.stat(name, dir_fd=nfd, follow_symlinks=False)
                    except OSError:
                        continue
                    if stat.S_ISREG(st.st_mode):
                        out.append((m.group(1), node, name, st.st_size))
            except OSError:
                continue
            finally:
                os.close(nfd)
        return out

    def _scan_total(self):
        return sum(f[3] for f in self._day_files())

    def _close_node(self, node):
        cur = self._open.pop(node, None)
        if cur:
            try:
                os.close(cur[1])
            except OSError:
                pass

    def _prune(self, today, need=0):
        """Remove day files other than today's until total <= PRUNE_TARGET * cap and total + need <= cap:
        past days oldest first, then days dated after today (written while the clock ran ahead), oldest
        first. Only regular day files directly inside <root>/<node>/ of the root opened at start are ever
        removed."""
        files = self._day_files()
        total = sum(f[3] for f in files)
        self.future_day_files = sorted("%s/%s" % (f[1], f[0]) for f in files if f[0] > today)[:20]
        past = sorted(f for f in files if f[0] < today)
        future = sorted(f for f in files if f[0] > today)
        goal = min(int(self.cfg.max_total_bytes * PRUNE_TARGET), self.cfg.max_total_bytes - need)
        unlinked_all = True
        for day, node, name, size in past + future:
            if total <= goal:
                break
            cur = self._open.get(node)
            if cur and cur[0] == day:
                self._close_node(node)        # free the space now, not when the process exits
            try:
                nfd = self._node_dir_fd(node, create=False)
                try:
                    os.unlink(name, dir_fd=nfd)
                finally:
                    os.close(nfd)
            except OSError as e:
                unlinked_all = False
                self._log_once(("prune", node, getattr(e, "errno", None)),
                               "metric_receiver: could not remove %s/%s: %s" % (node, name, e))
                continue
            total -= size
            self.prunes = (self.prunes + ["%s/%s" % (node, day)])[-20:]
            self.log("metric_receiver: total cap - removed %s day file %s/%s.jsonl (%d bytes)"
                     % ("future-dated" if day > today else "oldest", node, day, size))
        self.total_bytes = total
        self._prune_exhausted = (total > goal) and unlinked_all
        return total

    def _fd_for(self, node, day):
        cur = self._open.get(node)
        if cur and cur[0] == day:
            return cur
        self._close_node(node)
        nfd = self._node_dir_fd(node, create=True)
        try:
            # O_NONBLOCK: opening a FIFO at this name never blocks (s163b N1); the S_ISREG check below
            # refuses it. O_RDWR, not O_WRONLY: the last byte is read to find a torn tail (s165e finding 4)
            flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | _NOFOLLOW | _NONBLOCK
            fd = os.open(day + ".jsonl", flags, 0o640, dir_fd=nfd)
        finally:
            os.close(nfd)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError("day file is not a regular file: %s/%s.jsonl" % (node, day))
            if st.st_nlink != 1:
                # a hard link would let records land in a file outside the folder (s163b N9)
                raise OSError("day file has %d links (expected 1): %s/%s.jsonl" % (st.st_nlink, node, day))
            fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) & ~_NONBLOCK)
            # a file left without a final newline (a torn write before a crash or restart) gets a newline
            # boundary before the next record, so that record is not fused onto the torn bytes (s165e
            # finding 4); the torn line stays as it is and summarise counts it as invalid
            torn = st.st_size > 0 and os.pread(fd, 1, st.st_size - 1) != b"\n"
        except OSError:
            os.close(fd)
            raise
        if torn:
            self._log_once(("torn_tail", node, day), "metric_receiver: day file %s/%s.jsonl does not end with "
                           "a newline; a newline is written before the next record" % (node, day))
        entry = [day, fd, st.st_size, torn]
        self._open[node] = entry
        return entry

    def _write(self, node, day, payload, mnow=None):
        entry = self._fd_for(node, day)
        if entry[3]:
            payload = b"\n" + payload
        n = len(payload)
        if entry[2] + n > self.cfg.max_day_bytes:
            self._drop("day_file_full", node)
            if (node, day) not in self._full_noted:
                if len(self._full_noted) > 64:
                    self._full_noted.clear()
                self._full_noted.add((node, day))
                self.log("metric_receiver: day file full for %s %s (cap %d bytes); dropping until next day"
                         % (node, day, self.cfg.max_day_bytes))
            return False
        if self.total_bytes + n > self.cfg.max_total_bytes:
            if self._no_prune_day != day:
                if self._prune(day, n) + n > self.cfg.max_total_bytes and self._prune_exhausted:
                    self._no_prune_day = day      # nothing left to remove today; do not rescan per line
            if self.total_bytes + n > self.cfg.max_total_bytes:
                self._drop("total_cap", node)
                self._log_once(("total_cap",), "metric_receiver: total cap reached with nothing removable "
                               "(future-dated files: %s); dropping" % (", ".join(self.future_day_files)
                                                                       or "none"))
                return False
            entry = self._fd_for(node, day)       # the prune may have closed it (it never removes `day`)
        # the written-bytes budget is taken last, only for a record that would otherwise be written
        if mnow is not None and not self._byte_buckets[node].take(mnow, n):
            self._drop("byte_rate_limited", node)
            return False
        fd, start = entry[1], entry[2]
        view = memoryview(payload)
        try:
            while view:
                k = os.write(fd, view)
                view = view[k:]
        except OSError:
            # a torn record must not stay in the file: cut back to the last whole record, or failing that
            # bring the size counters in line with what is on disk
            if len(view) != n:
                try:
                    os.ftruncate(fd, start)
                except OSError:
                    entry[3] = True               # torn bytes stay: the next record starts on a new line
                    try:
                        actual = os.fstat(fd).st_size
                        self.total_bytes += actual - start
                        entry[2] = actual
                    except OSError:
                        pass
            raise
        entry[3] = False
        entry[2] += n
        self.total_bytes += n
        self.bytes_written += n
        self.lines_written += 1
        return True

    # -- per packet -----------------------------------------------------------------------------------------
    def handle_datagram(self, data, addr):
        """Accept and fully process one datagram (enqueue, then drain every queue). Never raises."""
        self.accept_datagram(data, addr)
        while self.process_round():
            pass

    def accept_datagram(self, data, addr):
        """Cheap per-datagram checks at receive time (source, size, datagram rate); a datagram that passes is
        queued for its host. Never raises."""
        try:
            self._accept(data, addr)
        except Exception as e:  # noqa: BLE001 - the loop must survive anything
            self.drops["internal_error"] += 1
            self._log_once(("internal", type(e).__name__),
                           "metric_receiver: internal error (%s: %s)" % (type(e).__name__, e))

    def pending(self):
        return any(self._queues.values())

    def process_round(self):
        """Process at most one queued datagram per host, hosts in round-robin order. Returns True if any
        datagram was processed. Never raises."""
        did = False
        for _ in range(len(self._rr)):
            node = self._rr[0]
            self._rr.rotate(-1)
            q = self._queues[node]
            if not q:
                continue
            data, src, now, mnow = q.popleft()
            did = True
            try:
                self._process(node, data, src, now)
            except Exception as e:  # noqa: BLE001
                self._drop("internal_error", node)
                self._log_once(("internal", type(e).__name__),
                               "metric_receiver: internal error (%s: %s)" % (type(e).__name__, e))
        return did

    def _drop(self, reason, node=None, n=1):
        self.drops[reason] += n
        if node is not None:
            d = self.by_node[node]["drops"]
            d[reason] = d.get(reason, 0) + n

    def _maybe_drain_hook(self):
        if self.drain_hook is not None:
            t = self.cpu_clock()
            if t - self._last_hook > HOOK_EVERY_S:
                self._last_hook = t
                self.drain_hook()

    def _admit_unit(self, node, mnow, remaining_lines, t0, fn=None, *args):
        """Single admission path for every datagram and line unit before any parsing.

        Checks CPU budget then line budget without taking unused tokens on refusal, runs `fn(*args)`
        when provided, charges bounded CPU time only for admitted work, and triggers the drain hook."""
        cpu = self._cpu_buckets[node]
        line_bucket = self._line_buckets[node]
        reason = None
        if not cpu.positive(mnow):
            reason = "cpu_budget"
        elif not line_bucket.take(mnow):
            reason = "line_rate_limited"
        if reason is not None:
            if remaining_lines:
                self._drop(reason, node, remaining_lines)
            else:
                self.empty_datagrams_refused[reason] += 1
            self._maybe_drain_hook()
            return False
        try:
            if fn is not None:
                fn(*args)
        except Exception as e:  # noqa: BLE001
            self._drop("internal_error", node)
            self._log_once(("internal", type(e).__name__),
                           "metric_receiver: internal error (%s: %s)" % (type(e).__name__, e))
        finally:
            cpu.charge(max(0.0, self.cpu_clock() - t0))
            self._maybe_drain_hook()
        return True

    def _handle_next_line(self, it, node, src, now, mnow, day, recv_iso):
        self._handle_line(node, src, next(it), now, mnow, day, recv_iso)

    def _refuse_datagram(self, reason, node, data):
        """Count a refused datagram, and the lines inside it (newline-separated segments that are not
        blank; counted at C speed, no decode), so no line is lost without a count (s163b item 2)."""
        self._drop(reason, node)
        if not isinstance(data, (bytes, bytearray)):
            return
        self.lines_in_refused_datagrams[reason] += count_lines(data)

    def _accept(self, data, addr):
        now = self.clock()
        mnow = self.mono()
        src = addr[0] if addr else ""
        node = self.cfg.allow.get(src)
        if node is None:
            # reached only if the kernel source filter is not attached (status source_filter)
            self._refuse_datagram("source_not_allowed", None, data)
            return
        if len(data) > self.cfg.max_packet_bytes:
            self._refuse_datagram("packet_too_large", node, data)
            return
        if not self._pkt_buckets[node].take(mnow):
            self._refuse_datagram("rate_limited", node, data)
            return
        q = self._queues[node]
        if len(q) >= HOST_QUEUE_DATAGRAMS:
            self._refuse_datagram("queue_full", node, data)
            return
        q.append((data, src, now, mnow))

    def _process(self, node, data, src, now):
        mnow = self.mono()
        self.packets += 1
        per = self.by_node[node]
        per["packets_accepted"] += 1
        self.last_packet[node] = _iso(now)
        day = _utc_day(now)
        recv_iso = _iso(now)
        t0 = self.cpu_clock()
        n_lines, b, t, lead = _scan_lines(data)
        if n_lines == 0:
            self._admit_unit(node, mnow, 0, t0)
            return
        it = _iter_lines(b, t, n_lines, lead)
        for seen in range(n_lines):
            if not self._admit_unit(node, mnow, n_lines - seen, t0,
                                    self._handle_next_line, it, node, src, now, mnow, day, recv_iso):
                return
            t0 = self.cpu_clock()

    def _handle_line(self, node, src, raw, now, mnow, day, recv_iso):
        if raw.startswith(b"#"):
            self.ignored["comment_lines"] += 1
            return
        if not raw.strip():
            self.ignored["blank_lines"] += 1
            return
        self._parse_and_write(node, src, raw, now, mnow, day, recv_iso)

    def _parse_and_write(self, node, src, raw, now, mnow, day, recv_iso):
        if len(raw) > self.cfg.max_line_bytes:
            self._drop("line_too_long", node)
            return
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError:
            self._drop("decode_error", node)
            return
        try:
            measurement, tags, fields, ts_raw = parse_line(line)
        except (LineError, ValueError):
            self._drop("malformed", node)
            return
        if ts_raw:
            t_s, unit = timestamp_to_seconds(ts_raw)
            t_src = "line_timestamp_" + unit
        else:
            t_s, t_src = now, "receive_time (line had no timestamp)"
        skew = t_s - now
        if abs(skew) > self.cfg.max_time_skew_s:
            t_check = "outside_window"
            self.flags["time_outside_window"] += 1
            self.by_node[node]["time_outside_window"] += 1
        else:
            t_check = "ok"
        rec = {"classification": CLASSIFICATION, "format": FORMAT,
               "received_at": recv_iso, "received_at_s": round(now, 3),
               "source_ip": src, "node": node,
               "line_sha256": hashlib.sha256(raw).hexdigest(),
               "measurement": measurement, "tags": tags, "fields": fields,
               "timestamp_raw": ts_raw, "measured_at_s": t_s, "measured_at_source": t_src,
               "time_skew_s": round(skew, 3), "time_check": t_check}
        # ensure_ascii: every record is pure ASCII, so no reader can split one (s163b N6)
        payload = (json.dumps(rec, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
                   + "\n").encode("ascii")
        try:
            written = self._write(node, day, payload, mnow)
        except OSError as e:
            self._drop("write_error", node)
            self._log_once(("write", node, getattr(e, "errno", None)),
                           "metric_receiver: write error for %s: %s (further ones counted in "
                           "drops.write_error)" % (node, e))
            return
        if written:
            self.by_node[node]["lines_written"] += 1
            self.last_line_written[node] = recv_iso

    # -- status -----------------------------------------------------------------------------------------------
    def status(self):
        if self.sock_inode is None:
            kernel = {"value": None, "status": "not_recorded", "reason": "no socket attached"}
        else:
            kc = kernel_udp_counters(self.sock_inode)
            if kc is None:
                kernel = {"value": None, "status": "not_recorded",
                          "reason": "socket inode %s not found in /proc/net/udp{,6}" % self.sock_inode}
            else:
                kernel = {"value": kc[0], "status": "recorded", "rx_queue_bytes": kc[1],
                          "reason": "datagrams the kernel dropped on this socket (/proc/net/udp): refused by "
                                    "the source filter, or the socket buffer was full; host_udp_rcvbuf_errors "
                                    "separates the second (host-wide)"}
        hc = host_udp_counters()
        if hc is None or "RcvbufErrors" not in hc:
            host_rcvbuf = {"value": None, "status": "not_recorded", "reason": "/proc/net/snmp not readable"}
        else:
            host_rcvbuf = {"value": hc["RcvbufErrors"], "status": "recorded",
                           "reason": "UDP datagrams dropped host-wide for a full socket buffer (/proc/net/snmp "
                                     "Udp RcvbufErrors, any UDP socket); if it rises, genuine telemetry may "
                                     "be among them"}
        rcvbuf = ({"value": None, "status": "not_recorded", "reason": "no socket attached"}
                  if self.rcvbuf_bytes is None else
                  {"value": self.rcvbuf_bytes, "status": "recorded", "reason": "SO_RCVBUF as granted"})
        return {"classification": CLASSIFICATION, "format": FORMAT + ".status",
                "written_at": _iso(self.clock()), "started_at": _iso(self._started),
                "packets_accepted": self.packets, "lines_written": self.lines_written,
                "bytes_written": self.bytes_written, "total_bytes_on_disk": self.total_bytes,
                "drops": dict(self.drops), "flags": dict(self.flags), "kernel_udp_drops": kernel,
                "host_udp_rcvbuf_errors": host_rcvbuf, "socket_rcvbuf_bytes": rcvbuf,
                "source_filter": dict(self.source_filter),
                "lines_in_refused_datagrams": dict(self.lines_in_refused_datagrams),
                "ignored": dict(self.ignored),
                "empty_datagrams_refused": dict(self.empty_datagrams_refused),
                "by_node": {n: {"drops": dict(v["drops"]), "lines_written": v["lines_written"],
                                "packets_accepted": v["packets_accepted"],
                                "time_outside_window": v["time_outside_window"]}
                            for n, v in self.by_node.items()},
                "last_line_written_by_node": dict(self.last_line_written),
                "root_path_unchanged": self.root_path_unchanged(),
                "future_day_files": list(self.future_day_files),
                "last_packet_by_node": dict(self.last_packet),
                "recent_prunes": list(self.prunes), "config": self.cfg.as_dict()}

    def _write_status_file(self, st):
        tmp = STATUS_FILE + ".tmp"
        try:
            os.unlink(tmp, dir_fd=self._root_fd)      # removes a planted symlink itself, never its target
        except FileNotFoundError:
            pass
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW | _NONBLOCK, 0o640,
                     dir_fd=self._root_fd)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(st, fh, indent=1, sort_keys=True)
        os.replace(tmp, STATUS_FILE, src_dir_fd=self._root_fd, dst_dir_fd=self._root_fd)

    def maybe_status(self, force=False):
        now = self.mono()       # monotonic: a backward wall-clock step cannot stop status writes (s163b N5)
        if not force and self._last_status is not None and now - self._last_status < self.cfg.status_interval:
            return
        self._last_status = now
        self._noted.clear()
        st = self.status()
        try:
            self._write_status_file(st)
        except OSError as e:
            self._log_once(("status",), "metric_receiver: could not write status: %s" % e)
        if not st["root_path_unchanged"]:
            self._log_once(("root_moved",), "metric_receiver: %s no longer names the directory opened at "
                           "start; still writing into the original directory" % self.cfg.root)
        changed = {k: v - self._last_logged_drops.get(k, 0) for k, v in self.drops.items()
                   if v != self._last_logged_drops.get(k, 0)}
        kd = st["kernel_udp_drops"].get("value")
        if kd is not None and self._last_kernel_drops is not None and kd != self._last_kernel_drops:
            changed["kernel_udp_drops"] = kd - self._last_kernel_drops
        if kd is not None:
            self._last_kernel_drops = kd
        hr = st["host_udp_rcvbuf_errors"].get("value")
        if hr is not None and self._last_host_rcvbuf is not None and hr != self._last_host_rcvbuf:
            changed["host_udp_rcvbuf_errors"] = hr - self._last_host_rcvbuf
        if hr is not None:
            self._last_host_rcvbuf = hr
        if changed:
            self.log("metric_receiver: drops since last status: %s"
                     % ", ".join("%s=%d" % kv for kv in sorted(changed.items())))
            self._last_logged_drops = dict(self.drops)

    def close(self):
        for node in list(self._open):
            self._close_node(node)
        if self._root_fd is not None:
            try:
                os.close(self._root_fd)
            except OSError:
                pass
            self._root_fd = None


# SO_RCVBUF is a C int; a larger Python int makes setsockopt raise TypeError (s165e finding 3)
RCVBUF_MAX = 2 ** (8 * ctypes.sizeof(ctypes.c_int) - 1) - 1


def open_socket(bind, port, allow_ips=None, rcvbuf=DEFAULT_RCVBUF_BYTES):
    """The socket from open_listener, without the filter status."""
    return open_listener(bind, port, allow_ips, rcvbuf)[0]


def open_listener(bind, port, allow_ips=None, rcvbuf=DEFAULT_RCVBUF_BYTES):
    """A plain UDP socket. No SO_REUSEADDR/SO_REUSEPORT: a second listener on the same port must fail with
    EADDRINUSE, not silently take the traffic (s160r finding 4).

    With `allow_ips`, the kernel source filter is attached BEFORE the bind, so no datagram from another
    source is ever queued (s163b N2). Returns (sock, source_filter_status)."""
    if isinstance(rcvbuf, bool) or not isinstance(rcvbuf, int) or not 1 <= rcvbuf <= RCVBUF_MAX:
        raise ValueError("rcvbuf must be an integer 1..%d, got %r" % (RCVBUF_MAX, rcvbuf))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        filt = ({"value": None, "status": "not_applicable", "reason": "no allow-list given"}
                if allow_ips is None else attach_source_filter(sock, allow_ips))
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, int(rcvbuf))
        except OSError:
            pass
        sock.bind((bind, port))
    except (OSError, OverflowError, ValueError):
        sock.close()
        raise
    sock.settimeout(1.0)
    return sock, filt


def _drain(receiver, sock, wait_s):
    """Read every datagram waiting on the (non-blocking) socket, up to DRAIN_MAX, into the receiver's queues.
    With wait_s > 0 and nothing waiting, wait up to wait_s for the first one."""
    if wait_s > 0:
        try:
            ready, _, _ = select.select([sock], [], [], wait_s)
        except (OSError, ValueError):
            ready = [sock]
        if not ready:
            return
    for _ in range(DRAIN_MAX):
        try:
            data, addr = sock.recvfrom(RECV_BUFFER)
        except (BlockingIOError, InterruptedError, socket.timeout):
            return
        except OSError as e:
            receiver.drops["recv_error"] += 1
            receiver._log_once(("recv", getattr(e, "errno", None)), "metric_receiver: recv error: %s" % e)
            time.sleep(0.1)
            return
        receiver.accept_datagram(data, addr)


def serve(receiver, sock, stop=None):
    """Receive loop. `stop` is an object with is_set() (threading.Event in tests); None = forever.

    Each turn empties the kernel queue into the per-host queues (cheap checks only), then processes one
    datagram per host round-robin, then empties the kernel queue again, so the kernel buffer never waits on
    a long run of one host's line work."""
    try:
        receiver.sock_inode = os.fstat(sock.fileno()).st_ino
        receiver.rcvbuf_bytes = sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
    except OSError:
        receiver.sock_inode = None
    sock.setblocking(False)
    receiver.drain_hook = lambda: _drain(receiver, sock, 0.0)
    try:
        while stop is None or not stop.is_set():
            _drain(receiver, sock, 0.0 if receiver.pending() else 1.0)
            receiver.process_round()
            receiver.maybe_status()
    finally:
        # datagrams already accepted are written (or counted as dropped), not lost silently at stop
        receiver.drain_hook = None
        try:
            while receiver.process_round():
                pass
        finally:
            receiver.maybe_status(force=True)
            receiver.close()


# ---------------------------------------------------------------------------------------------------------
# Summariser: one day file -> contract-v1.1 measurement series
# ---------------------------------------------------------------------------------------------------------

def _na(reason):
    return {"value": None, "status": "not_applicable", "reason": reason}


def _esc_tag(v):
    return str(v).replace("\\", "\\\\").replace(",", "\\,").replace("=", "\\=")


def _reject_nonfinite_json(token):
    raise ValueError("non-finite JSON constant %r" % token)


def summarise(day_file, measurement=None, field=None, tag_filters=None,
              max_bytes=DEFAULT_SUMMARY_MAX_BYTES):
    """Read one <node>/<YYYY-MM-DD>.jsonl file and return an object holding contract-v1.1 `measurements`.

    One series per (measurement, tag set, numeric field). Points are only recorded samples, sorted by the
    line's own time; nothing is interpolated or merged across series. Records whose line time was outside
    the receiver's window around receive time (time_check "outside_window") are left out of the points and
    counted per series and in total. Booleans and strings are not numeric series and are listed under
    `not_series`. Raises ValueError if the result would exceed `max_bytes` (contract rule 7: refuse, never
    truncate silently)."""
    tag_filters = dict(tag_filters or {})
    fd = os.open(day_file, os.O_RDONLY | _NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("%s is not a regular file" % day_file)
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as fh:
        blob = fh.read()
    file_sha = hashlib.sha256(blob).hexdigest()
    series = {}
    not_series = {}
    lines_read = lines_invalid = lines_filtered = lines_time_outside = 0
    nodes = set()
    for raw in blob.split(b"\n"):
        if not raw.strip():
            continue
        lines_read += 1
        try:
            rec = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite_json)
            if (not isinstance(rec, dict) or rec.get("classification") != CLASSIFICATION
                    or rec.get("format") != FORMAT
                    or not isinstance(rec.get("fields"), dict) or not isinstance(rec.get("tags"), dict)
                    or not isinstance(rec.get("measurement"), str)):
                raise ValueError("not a receiver record")
            t = rec["measured_at_s"]
            if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
                raise ValueError("bad time")
            for v in rec["tags"].values():
                if not isinstance(v, str):
                    raise ValueError("bad tag")
            for v in rec["fields"].values():
                if isinstance(v, float) and not math.isfinite(v):
                    raise ValueError("non-finite field")
            ts_src = rec.get("measured_at_source", "")
            if not isinstance(ts_src, str):
                raise ValueError("bad time source")
        except (ValueError, UnicodeDecodeError, KeyError, TypeError, OverflowError):
            lines_invalid += 1
            continue
        m, tags = rec["measurement"], rec["tags"]
        if measurement is not None and m != measurement:
            lines_filtered += 1
            continue
        if any(tags.get(k) != v for k, v in tag_filters.items()):
            lines_filtered += 1
            continue
        nodes.add(str(rec.get("node")))
        outside = rec.get("time_check") == "outside_window"
        if outside:
            lines_time_outside += 1
        # escaped as in line protocol, so distinct tag sets never share a key (s165e finding 2)
        tag_key = ",".join("%s=%s" % (_esc_tag(k), _esc_tag(v)) for k, v in sorted(tags.items()))
        for fk, fv in rec["fields"].items():
            if field is not None and fk != field:
                continue
            sid = (m, tag_key, fk)
            if isinstance(fv, bool) or not isinstance(fv, (int, float)):
                not_series[sid] = type(fv).__name__
                continue
            s = series.setdefault(sid, {"points": [], "time_sources": set(), "tags": tags, "outside": 0})
            if outside:
                s["outside"] += 1
                continue
            s["points"].append((t, fv))
            s["time_sources"].add(rec.get("measured_at_source", ""))
    node_label = ",".join(sorted(nodes)) or os.path.basename(os.path.dirname(os.path.abspath(day_file)))
    day = os.path.basename(day_file).split(".")[0]
    out_series = []
    for (m, tag_key, fk) in sorted(series):
        s = series[(m, tag_key, fk)]
        pts = sorted(s["points"], key=lambda p: p[0])
        out_series.append({
            "name": "%s.%s" % (m, fk),
            "unit": "not stated by the source (Proxmox line protocol carries no units)",
            "scope": "Proxmox metric push received on SER8, node folder %s, UTC day %s, tags {%s}"
                     % (node_label, day, tag_key),
            "series_identity": {
                "phase": _na("live host telemetry, not a training fit"),
                "trial": _na("live host telemetry"),
                "fold": _na("live host telemetry"),
                "fit_id": "proxmox/%s/%s/%s{%s}" % (node_label, m, fk, tag_key),
                "checkpoint_state": _na("live host telemetry"),
                "tags": s["tags"]},
            "points": [{"step": p[0], "step_kind": "unix_time_s", "value": p[1], "valid": True}
                       for p in pts],
            "points_left_out_time_outside_window": s["outside"],
            "status": "recorded",
            "source": "%s (sha256 %s); time from %s" % (os.path.basename(day_file), file_sha,
                                                        " + ".join(sorted(s["time_sources"])) or "none")})
    result = {"schema_version": SCHEMA_VERSION, "classification": CLASSIFICATION,
              "kind": "proxmox_live_series", "node": node_label, "day_utc": day,
              "source_file": os.path.abspath(day_file), "source_file_sha256": file_sha,
              "filters": {"measurement": measurement or "", "field": field or "", "tags": tag_filters},
              "lines_read": lines_read, "lines_invalid": lines_invalid, "lines_filtered": lines_filtered,
              "lines_time_outside_window": lines_time_outside,
              "measurements": out_series,
              "not_series": [{"name": "%s.%s" % (m, fk), "tags": tk, "value_type": ty,
                              "reason": "not numeric; not a measurement series"}
                             for (m, tk, fk), ty in sorted(not_series.items())]}
    size = len(json.dumps(result, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    if size > max_bytes:
        raise ValueError("summary would be %d bytes, over the %d byte cap; narrow it with --measurement, "
                         "--field or --tag" % (size, max_bytes))
    return result


# ---------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------

EXIT_BAD_OPTION = 2       # the unit's RestartPreventExitStatus: a bad option does not restart forever
EXIT_BIND_FAILED = 3      # restarts: the address may not be up yet at boot


def _write_out_file(path, blob):
    """Write `blob` to `path`, a new or existing regular file. A FIFO, device or directory is refused
    without blocking (O_NONBLOCK: a FIFO with no reader fails with ENXIO; with a reader the S_ISREG check
    refuses it) and is never truncated (s165e finding 6)."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | _NONBLOCK | getattr(os, "O_CLOEXEC", 0), 0o644)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("not a regular file")
        fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) & ~_NONBLOCK)
        os.ftruncate(fd, 0)
        view = memoryview(blob)
        while view:
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)


def _port(text):
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("--port wants an integer, got %r" % text)
    if not 1 <= v <= 65535:
        raise argparse.ArgumentTypeError("--port must be 1..65535, got %d" % v)
    return v


def _parse_allow(items):
    allow = {}
    for item in items:
        ip, sep, name = item.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError("--allow wants IP=NAME, got %r" % item)
        try:
            ip = check_ipv4(ip)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e))
        if ip in allow:
            raise argparse.ArgumentTypeError("--allow lists %s twice" % ip)
        allow[ip] = name
    return allow


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    li = sub.add_parser("listen", help="run the UDP receiver")
    li.add_argument("--bind", default=DEFAULT_BIND)
    li.add_argument("--port", type=_port, default=DEFAULT_PORT)
    li.add_argument("--root", default=DEFAULT_ROOT)
    li.add_argument("--allow", action="append", default=[], metavar="IP=NAME",
                    help="source allow-list entry; repeat; replaces the default list when given")
    li.add_argument("--max-packet-bytes", type=int, default=DEFAULT_MAX_PACKET_BYTES,
                    help="match the Proxmox metric server's mtu option (default 1500)")
    li.add_argument("--max-line-bytes", type=int, default=DEFAULT_MAX_LINE_BYTES)
    li.add_argument("--max-pps", type=float, default=DEFAULT_MAX_PPS, help="datagrams per second, per host")
    li.add_argument("--max-lines-per-s", type=float, default=DEFAULT_MAX_LINES_PER_S,
                    help="lines per second, per host, sustained")
    li.add_argument("--line-burst", type=int, default=DEFAULT_LINE_BURST, help="lines per host in one burst")
    li.add_argument("--max-day-bytes", type=int, default=DEFAULT_MAX_DAY_BYTES)
    li.add_argument("--max-total-bytes", type=int, default=DEFAULT_MAX_TOTAL_BYTES)
    li.add_argument("--max-time-skew-s", type=float, default=DEFAULT_MAX_TIME_SKEW_S)
    li.add_argument("--status-interval", type=float, default=DEFAULT_STATUS_INTERVAL)
    li.add_argument("--cpu-s-per-s", type=float, default=DEFAULT_CPU_S_PER_S,
                    help="seconds of line work per second, per host, sustained (default %(default)s)")
    li.add_argument("--cpu-burst-s", type=float, default=DEFAULT_CPU_BURST_S,
                    help="seconds of line work per host in one burst (default %(default)s)")
    li.add_argument("--cpu-debt-s", type=float, default=None,
                    help="maximum negative CPU debt in seconds, per host (default: --cpu-burst-s)")
    li.add_argument("--write-bytes-per-s", type=float, default=None,
                    help="written record bytes per second, per host (default: max-day-bytes / 43200, so a "
                         "day file cannot fill in under 12 h)")
    li.add_argument("--write-burst-bytes", type=float, default=None,
                    help="written record bytes per host in one burst (default: max-day-bytes / 32, bounded "
                         "to at least one worst-case record for max-line-bytes (min 64 KiB) and 4 MiB)")
    li.add_argument("--rcvbuf-bytes", type=int, default=DEFAULT_RCVBUF_BYTES,
                    help="SO_RCVBUF to ask for (the kernel caps it at net.core.rmem_max)")
    su = sub.add_parser("summarise", help="turn one day file into contract-v1.1 measurement series")
    su.add_argument("day_file")
    su.add_argument("--measurement")
    su.add_argument("--field")
    su.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE")
    su.add_argument("--max-bytes", type=int, default=DEFAULT_SUMMARY_MAX_BYTES)
    su.add_argument("--out", help="write here instead of stdout")
    a = ap.parse_args(argv)

    if a.cmd == "summarise":
        tags = {}
        for t in a.tag:
            k, sep, v = t.partition("=")
            if not sep:
                ap.error("--tag wants KEY=VALUE")
            tags[k] = v
        try:
            res = summarise(a.day_file, a.measurement, a.field, tags, a.max_bytes)
        except (OSError, ValueError, OverflowError) as e:
            print("summarise: %s" % e, file=sys.stderr)
            return EXIT_BAD_OPTION
        text = json.dumps(res, indent=1, allow_nan=False)
        blob = (text + "\n").encode("utf-8")
        if len(blob) > a.max_bytes:
            print("summarise: summary would be %d bytes, over the %d byte cap; narrow it with --measurement, "
                  "--field or --tag" % (len(blob), a.max_bytes), file=sys.stderr)
            return EXIT_BAD_OPTION
        if a.out is not None:
            if not a.out:
                print("summarise: --out must not be empty", file=sys.stderr)
                return EXIT_BAD_OPTION
            try:
                _write_out_file(a.out, blob)
            except (OSError, ValueError) as e:
                print("summarise: --out %s: %s" % (a.out, e), file=sys.stderr)
                return EXIT_BAD_OPTION
        else:
            print(text)
        return 0

    try:
        allow = _parse_allow(a.allow) if a.allow else None
        cfg = Config(a.root, allow, a.max_packet_bytes, a.max_line_bytes, a.max_pps, a.max_day_bytes,
                     a.max_total_bytes, a.status_interval, a.max_lines_per_s, a.line_burst, a.max_time_skew_s,
                     a.cpu_s_per_s, a.cpu_burst_s, a.write_bytes_per_s, a.write_burst_bytes, a.cpu_debt_s)
        if not 1 <= a.rcvbuf_bytes <= RCVBUF_MAX:
            raise ValueError("--rcvbuf-bytes must be 1..%d, got %d" % (RCVBUF_MAX, a.rcvbuf_bytes))
        rec = Receiver(cfg)
    except (ValueError, OverflowError, OSError, RuntimeError, argparse.ArgumentTypeError) as e:
        print("listen: bad option: %s" % e, file=sys.stderr)
        return EXIT_BAD_OPTION
    try:
        sock, rec.source_filter = open_listener(a.bind, a.port, sorted(cfg.allow), a.rcvbuf_bytes)
    except (OSError, OverflowError, ValueError) as e:
        rec.close()
        print("listen: cannot bind %s:%d udp: %s" % (a.bind, a.port, e), file=sys.stderr)
        return EXIT_BIND_FAILED
    rec.log("metric_receiver: listening on %s:%d udp, root %s, allow %s, source filter %s"
            % (a.bind, sock.getsockname()[1], cfg.root, ", ".join(sorted(cfg.allow)),
               rec.source_filter.get("value") or "NOT attached: " + rec.source_filter.get("reason", "")))
    stop = _StopFlag()

    def _on_term(*_):
        # systemd stop: finish the loop and write status. If the loop is stuck in a system call (the
        # handler runs, the call is retried, PEP 475), SIGALRM's default action ends the process after
        # STOP_GRACE_S instead of waiting for systemd's SIGKILL (s163b N1).
        stop.set()
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(STOP_GRACE_S)
    signal.signal(signal.SIGTERM, _on_term)
    try:
        serve(rec, sock, stop)
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
    return 0


class _StopFlag:
    def __init__(self):
        self._set = False

    def set(self):
        self._set = True

    def is_set(self):
        return self._set


if __name__ == "__main__":
    sys.exit(main())
