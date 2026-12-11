#!/usr/bin/env python3
"""s164r: regression tests for the s163b attack findings on observation_console/ingest/metric_receiver.py.

One test class per finding (N1..N11 of /home/michael/tfm_inbox/s163b_ATTACK.md, and "Item2" for the
partly-fixed s160r finding 2: every line seen and not written is counted). Shared helpers come from the s159a
suite (tests/test_console_o2_metric_receiver.py). Localhost and ephemeral ports only."""
import contextlib
import errno
import io
import json
import os
import random
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_console_o2_metric_receiver import (  # noqa: E402
    DAY0, SAMPLE, SCRIPT, T0, UNIT, Clock, ReceiverBase, free_port, mr, read_jsonl)

SRC = ("127.0.0.1", 9)


def run_with_timeout(fn, timeout=5.0):
    """Run fn in a daemon thread; return (finished, result-or-exception)."""
    box = {}

    def target():
        try:
            box["r"] = fn()
        except BaseException as e:  # noqa: BLE001
            box["r"] = e
    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout)
    return not th.is_alive(), box.get("r")


FLOOD = """
import socket, sys, time
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind((sys.argv[1], 0))
end = time.time() + float(sys.argv[3])
while time.time() < end:
    try:
        s.sendto(b"x" * 64, ("127.0.0.1", int(sys.argv[2])))
    except OSError:
        pass
"""


def flood_procs(src, port, seconds, n):
    return [subprocess.Popen([sys.executable, "-I", "-c", FLOOD, src, str(port), str(seconds)]) for _ in range(n)]


# --------------------------------------------------------------------------------------------------------
class N1FifoAtDayFile(ReceiverBase):
    def plant_fifo(self, node="pve-test"):
        os.makedirs(os.path.join(self.root, node), exist_ok=True)
        path = self.day_file(node=node)
        os.mkfifo(path)
        return path

    def test_fifo_without_reader_does_not_block(self):
        rec = self.make()
        self.plant_fifo()
        done, _ = run_with_timeout(lambda: rec.handle_datagram(SAMPLE[0].encode(), SRC))
        self.assertTrue(done, "handle_datagram blocked on a FIFO")
        self.assertEqual(rec.drops["write_error"], 1)
        self.assertEqual(rec.by_node["pve-test"]["drops"], {"write_error": 1})
        self.assertEqual(sum("write error" in x for x in self.logs), 1)
        rec.close()

    def test_fifo_with_reader_is_refused_and_gets_nothing(self):
        rec = self.make()
        path = self.plant_fifo()
        rfd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        self.addCleanup(os.close, rfd)
        done, _ = run_with_timeout(lambda: rec.handle_datagram(SAMPLE[0].encode(), SRC))
        self.assertTrue(done)
        self.assertEqual(rec.drops["write_error"], 1)
        self.assertEqual(os.read(rfd, 100), b"")                # nothing was written into the FIFO
        rec.close()

    def test_summarise_refuses_a_fifo_without_blocking(self):
        path = self.plant_fifo()
        done, res = run_with_timeout(lambda: mr.summarise(path))
        self.assertTrue(done, "summarise blocked on a FIFO")
        self.assertIsInstance(res, ValueError)

    def test_cli_with_fifo_keeps_status_and_stops_on_sigterm(self):
        day = time.strftime("%Y-%m-%d", time.gmtime())
        os.makedirs(os.path.join(self.root, "legit"))
        os.mkfifo(os.path.join(self.root, "legit", day + ".jsonl"))
        port = free_port()
        p = subprocess.Popen([sys.executable, "-I", SCRIPT, "listen", "--bind", "127.0.0.1", "--port", str(port),
                              "--root", self.root, "--status-interval", "0.2", "--allow", "127.0.0.1=legit"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: p.poll() is None and p.kill())

        # s258a: wait for what the receiver says, never for a fixed time (a busy machine starts it late, and what
        # is sent before it listens is lost). The deadline only ends a wait that can no longer succeed.
        def status_when(ready):
            deadline = time.monotonic() + 120
            st = None
            while time.monotonic() < deadline and p.poll() is None:
                try:
                    with open(os.path.join(self.root, mr.STATUS_FILE)) as fh:
                        st = json.load(fh)
                except FileNotFoundError:
                    st = None
                if st is not None and ready(st):
                    return st
                time.sleep(0.02)
            self.fail("receiver ended (rc %s) or never got there; last status: %s" % (p.poll(), st))
        status_when(lambda st: True)                            # the first status is written by the receive loop
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for n in range(1, 4):
            s.sendto(b"m f=1", ("127.0.0.1", port))             # each refused write reaches the status on its own
            st = status_when(lambda st: st["drops"].get("write_error", 0) >= n)
            self.assertEqual(st["drops"]["write_error"], n)
        s.close()
        # A receiver that cannot finish its loop is ended by its own SIGALRM after STOP_GRACE_S: that is rc -14.
        p.send_signal(signal.SIGTERM)
        self.assertEqual(p.wait(timeout=mr.STOP_GRACE_S + 120), 0)
        with open(os.path.join(self.root, mr.STATUS_FILE)) as fh:
            self.assertEqual(json.load(fh)["drops"]["write_error"], 3)


# --------------------------------------------------------------------------------------------------------
class N2SourceFilter(ReceiverBase):
    def test_program_shape(self):
        prog = mr.source_filter_program(["192.168.3.128", "192.168.3.121"])
        self.assertEqual(len(prog), 1 + 2 + 2)
        self.assertEqual(prog[0], (0x20, 0, 0, (-0x100000 + 12) & 0xFFFFFFFF))
        # each jeq jumps to the final accept
        for i, (code, jt, jf, k) in enumerate(prog[1:3], start=1):
            self.assertEqual(code, 0x15)
            self.assertEqual(i + jt + 1, len(prog) - 1)
        self.assertEqual(prog[-2][3], 0)
        self.assertEqual(prog[-1][3], 0xFFFFFFFF)

    def test_kernel_refuses_other_sources_before_the_queue(self):
        sock, filt = mr.open_listener("127.0.0.1", 0, ["127.0.0.1"])
        self.addCleanup(sock.close)
        self.assertEqual(filt["value"], "attached")
        ino = os.fstat(sock.fileno()).st_ino
        port = sock.getsockname()[1]
        for src, n in (("127.0.0.9", 300), ("127.0.0.1", 3), ("127.0.0.9", 300)):
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.bind((src, 0))
            for _ in range(n):
                s.sendto(b"m f=1", ("127.0.0.1", port))
            s.close()
        got = []
        sock.settimeout(0.3)
        try:
            while True:
                got.append(sock.recvfrom(100)[1][0])
        except socket.timeout:
            pass
        self.assertEqual(got, ["127.0.0.1"] * 3)
        self.assertEqual(mr.kernel_udp_counters(ino)[0], 600)    # counted by the kernel, per socket

    def test_flood_from_unlisted_source_does_not_starve_genuine_lines(self):
        rec = self.make()
        sock, rec.source_filter = mr.open_listener("127.0.0.1", 0, sorted(rec.cfg.allow))
        port = sock.getsockname()[1]
        stop = threading.Event()
        th = threading.Thread(target=mr.serve, args=(rec, sock, stop), daemon=True)
        th.start()
        floods = flood_procs("127.0.0.9", port, 2.0, 2)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", 0))
        for i in range(8):
            s.sendto(b"m seq=%di" % i, ("127.0.0.1", port))
            time.sleep(0.2)
        s.close()
        for f in floods:
            f.wait(30)
        time.sleep(0.3)
        stop.set()
        th.join(5)
        sock.close()
        self.assertEqual(len(read_jsonl(self.day_file(day=DAY0))), 8)     # make() injects a clock at T0
        self.assertEqual(rec.drops["source_not_allowed"], 0)       # never reached the loop
        st = json.load(open(os.path.join(self.root, mr.STATUS_FILE)))
        self.assertEqual(st["source_filter"]["value"], "attached")
        self.assertGreater(st["kernel_udp_drops"]["value"], 0)

    def test_filter_not_attached_is_reported_and_loop_still_refuses(self):
        with mock.patch.object(socket.socket, "setsockopt", side_effect=OSError(22, "no filter")):
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            filt = mr.attach_source_filter(sock, ["127.0.0.1"])
            sock.close()
        self.assertEqual(filt["status"], "not_recorded")
        self.assertIsNone(filt["value"])
        self.assertIn("not attached", filt["reason"])
        rec = self.make()
        rec.source_filter = filt
        rec.handle_datagram(b"m f=1\nm f=2", ("127.0.0.9", 9))
        self.assertEqual(rec.drops["source_not_allowed"], 1)
        self.assertEqual(rec.lines_in_refused_datagrams["source_not_allowed"], 2)
        rec.close()


# --------------------------------------------------------------------------------------------------------
class Item2EveryDropCounted(ReceiverBase):
    def test_lines_inside_refused_datagrams_are_counted(self):
        rec = self.make(max_pps=1)
        rec.handle_datagram(b"m f=1\n" * 3, SRC)                    # accepted (bucket holds 1)
        rec.handle_datagram(b"m f=1\n" * 250, SRC)                  # rate_limited
        rec.handle_datagram(b"m f=1\n" * 251, SRC)                  # packet_too_large (1506 bytes)
        self.assertEqual(rec.drops["rate_limited"], 1)
        self.assertEqual(rec.lines_in_refused_datagrams["rate_limited"], 250)
        self.assertEqual(rec.lines_in_refused_datagrams["packet_too_large"], 251)
        rec.close()

    def test_queue_full_is_counted_with_its_lines(self):
        rec = self.make(max_pps=100)
        with mock.patch.object(mr, "HOST_QUEUE_DATAGRAMS", 2):
            for _ in range(5):
                rec.accept_datagram(b"m f=1\nm f=2\n", SRC)
        self.assertEqual(rec.drops["queue_full"], 3)
        self.assertEqual(rec.lines_in_refused_datagrams["queue_full"], 6)
        while rec.process_round():
            pass
        self.assertEqual(rec.lines_written, 4)
        rec.close()

    def test_internal_error_costs_one_line_not_the_datagram(self):
        rec = self.make()
        real = mr.parse_line
        calls = []

        def flaky(line):
            calls.append(line)
            if len(calls) == 2:
                raise RuntimeError("boom")
            return real(line)
        with mock.patch.object(mr, "parse_line", flaky):
            rec.handle_datagram(b"m f=1\nm f=2\nm f=3\nm f=4\n", SRC)
        self.assertEqual(rec.drops["internal_error"], 1)
        self.assertEqual(rec.lines_written, 3)
        rec.close()

    def test_comment_and_blank_lines_are_counted_as_ignored(self):
        rec = self.make()
        rec.handle_datagram(b"# hello\nm f=1\n   \n\n", SRC)
        self.assertEqual(rec.ignored, {"comment_lines": 1, "blank_lines": 1})
        self.assertEqual(rec.lines_written, 1)
        rec.close()

    def test_accounting_identity(self):
        """Every non-empty line sent is written, ignored, refused per line, or inside a refused datagram."""
        rng = random.Random(164)
        clock = Clock(T0)
        rec = self.make(clock=clock, max_pps=5, max_lines_per_s=50, line_burst=60, max_line_bytes=40)
        kinds = [b"m f=1", b"m f=", b"m f=\xff", b"m f=" + b"1" * 60, b"# c", b"m f=2"]
        sent = 0
        for _ in range(400):
            n = rng.randint(1, 30)
            lines = [rng.choice(kinds) for _ in range(n)]
            sent += n
            rec.handle_datagram(b"\n".join(lines), SRC)
            clock.t += rng.choice((0.0, 0.05, 0.5))
        line_drops = sum(v for k, v in rec.drops.items() if k not in mr.DATAGRAM_REASONS)
        accounted = (rec.lines_written + sum(rec.ignored.values()) + line_drops
                     + sum(rec.lines_in_refused_datagrams.values()))
        self.assertEqual(accounted, sent)
        self.assertGreater(rec.drops["rate_limited"], 0)
        self.assertGreater(rec.drops["line_rate_limited"], 0)
        self.assertGreater(rec.drops["malformed"] + rec.drops["decode_error"] + rec.drops["line_too_long"], 0)
        rec.close()


# --------------------------------------------------------------------------------------------------------
_OLD_SPLIT = '''
def _split_unescaped(text, sep, quote_aware):
    parts, buf = [], []
    i, n = 0, len(text)
    in_str = False
    after_eq = False
    while i < n:
        c = text[i]
        if in_str:
            if c == "\\\\" and i + 1 < n and text[i + 1] in "\\"\\\\":
                buf.append(text[i:i + 2])
                i += 2
                continue
            if c == '"':
                in_str = False
            buf.append(c)
            i += 1
            continue
        if c == "\\\\" and i + 1 < n:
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
    i, n = 0, len(text)
    while i < n:
        if text[i] == "\\\\" and i + 1 < n:
            i += 2
            continue
        if text[i] == ch:
            return i
        i += 1
    return -1


def _unescape(text, chars):
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\\\" and i + 1 < n and text[i + 1] in chars:
            out.append(text[i + 1])
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)
'''


class N3CostBounds(ReceiverBase):
    def _old_helpers(self):
        ns = {"LineError": mr.LineError}
        exec(_OLD_SPLIT, ns)   # the s161r helpers, verbatim, as the reference
        return ns

    def _parse(self, line):
        try:
            return mr.parse_line(line)
        except mr.LineError as e:
            return ("LineError", type(e).__name__)

    def test_fast_path_parses_exactly_as_the_s161r_parser(self):
        old = self._old_helpers()
        rng = random.Random(1640)
        alphabet = 'ab1 ,="\\.e-t' + "é"
        lines = ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 30))) for _ in range(10000)]

        def word():
            return "".join(rng.choice('ab1\\ ,="\u00e9') if rng.random() < 0.3 else rng.choice("abt19")
                           for _ in range(rng.randint(1, 6)))
        for _ in range(10000):                                 # line-shaped, with escapes and quotes inside
            key = word() + "".join("," + word() + "=" + word() for _ in range(rng.randint(0, 3)))
            vals = [word() + "=" + rng.choice(['"%s"' % word(), "1", "2i", "t", word()])
                    for _ in range(rng.randint(1, 3))]
            lines.append(key + " " + ",".join(vals) + rng.choice(["", " 123", " x"]))
        lines += SAMPLE + ['m,t=a\\ b s="x y=z",f=1i 1', 'my\\ meas,t=\\"q f="a\\"b"', "m f=1,g=2 1"]
        new = [self._parse(x) for x in lines]
        with mock.patch.multiple(mr, _split_unescaped=old["_split_unescaped"],
                                 _first_unescaped=old["_first_unescaped"], _unescape=old["_unescape"]):
            ref = [self._parse(x) for x in lines]
        self.assertEqual(new, ref)
        self.assertGreater(sum(1 for r in new if r[0] != "LineError"), 100)   # the fuzz reaches valid lines

    def test_cpu_budget_refuses_line_work_and_refills(self):
        mono = Clock(1000.0)
        cpu = Clock(0.0)
        real = mr.Receiver._parse_and_write

        def slow(self_, *a):
            cpu.t += 0.04                                      # each line "costs" 40 ms
            return real(self_, *a)
        rec = mr.Receiver(mr.Config(root=self.root, allow={"127.0.0.1": "pve-test"}, cpu_s_per_s=0.02,
                                    cpu_burst_s=0.1), clock=Clock(T0), mono=mono, cpu_clock=cpu,
                          log=self.logs.append)
        with mock.patch.object(mr.Receiver, "_parse_and_write", slow):
            rec.handle_datagram(b"m f=1\n" * 10, SRC)
            self.assertEqual(rec.lines_written, 3)                 # 0.1, 0.06, 0.02 > 0; then -0.02
            self.assertEqual(rec.drops["cpu_budget"], 7)
            mono.t += 2.0                                          # +0.04 s of budget
            rec.handle_datagram(b"m f=1\n" * 10, SRC)
        self.assertEqual(rec.lines_written, 4)
        self.assertEqual(rec.by_node["pve-test"]["drops"]["cpu_budget"], 16)
        rec.close()

    def test_round_robin_serves_each_host_before_a_backlog(self):
        allow = {"127.0.0.1": "pve-a", "127.0.0.2": "pve-b"}
        rec = self.make(allow=allow, max_pps=100)
        for i in range(20):
            rec.accept_datagram(b"m seq=%di" % i, ("127.0.0.1", 9))
        rec.accept_datagram(b"m seq=99i", ("127.0.0.2", 9))
        rec.process_round()
        self.assertEqual(len(read_jsonl(self.day_file(node="pve-b"))), 1)   # after one round, not 20
        self.assertEqual(len(read_jsonl(self.day_file(node="pve-a"))), 1)
        rec.close()

    def test_serve_drains_queued_datagrams_at_stop(self):
        rec = self.make(max_pps=100)
        sock = mr.open_socket("127.0.0.1", 0, ["127.0.0.1"])
        for i in range(5):
            rec.accept_datagram(b"m seq=%di" % i, SRC)
        stop = threading.Event()
        stop.set()
        mr.serve(rec, sock, stop)
        sock.close()
        self.assertEqual(len(read_jsonl(self.day_file())), 5)


# --------------------------------------------------------------------------------------------------------
class N4DayFillTime(ReceiverBase):
    def test_defaults(self):
        c = mr.Config(root=self.root, allow={"127.0.0.1": "h"})
        self.assertAlmostEqual(c.write_bytes_per_s, mr.DEFAULT_MAX_DAY_BYTES / 43200.0)
        self.assertEqual(c.write_burst_bytes, 4 * 1024 * 1024)

    def test_spoofed_worst_lines_cannot_fill_a_day_in_under_12_hours(self):
        line = b"m " + b",".join(b"k%d=1e15" % i for i in range(150))       # expands about 3x when written
        day_cap = 4 * 1024 * 1024
        clock = Clock(T0 - 12 * 3600)                                      # 00:00 UTC
        rec = self.make(clock=clock, max_day_bytes=day_cap, max_total_bytes=10 * day_cap,
                        write_burst_bytes=day_cap / 32)
        start, full_at = clock.t, None
        while clock.t - start < 86000:
            rec.handle_datagram(line, SRC)
            if rec.drops["day_file_full"] and full_at is None:
                full_at = clock.t - start
                break
            clock.t += 20
        self.assertGreater(rec.drops["byte_rate_limited"], 0)
        self.assertTrue(full_at is None or full_at >= 11.5 * 3600, full_at)
        size = os.path.getsize(self.day_file(day="2025-12-08"))
        self.assertLessEqual(size, day_cap)
        rec.close()


# --------------------------------------------------------------------------------------------------------
class N5MonotonicStatus(ReceiverBase):
    def test_backward_wall_step_does_not_stop_status_writes(self):
        wall, mono = Clock(T0), Clock(500.0)
        rec = mr.Receiver(mr.Config(root=self.root, allow={"127.0.0.1": "pve-test"}, status_interval=60),
                          clock=wall, mono=mono, log=self.logs.append)
        writes = []
        real = rec._write_status_file
        rec._write_status_file = lambda st: (writes.append(st["written_at"]), real(st))
        rec.maybe_status()
        wall.t -= 6 * 3600                                             # NTP steps the clock back 6 h
        for _ in range(10):
            wall.t += 61
            mono.t += 61
            rec.maybe_status()
        self.assertEqual(len(writes), 11)
        rec.close()


# --------------------------------------------------------------------------------------------------------
class N6UnicodeSeparators(ReceiverBase):
    def test_refused(self):
        for ch in (" ", " ", "‮", "​", "﻿", "⁦", "‏", "⁠"):
            for line in ("m%s f=1" % ch, "m,t=a%sb f=1" % ch, 'm f="x%sy"' % ch):
                with self.assertRaises(mr.LineError, msg=repr(line)):
                    mr.parse_line(line)

    def test_records_are_ascii_and_survive_splitlines(self):
        rec = self.make()
        rec.handle_datagram('m,t=café s="über 中" 1'.encode(), SRC)
        rec.close()
        raw = open(self.day_file(), "rb").read()
        self.assertTrue(all(b < 0x80 for b in raw))
        recs = [json.loads(x) for x in raw.decode("ascii").splitlines() if x.strip()]
        self.assertEqual(recs[0]["tags"], {"t": "café"})
        self.assertEqual(recs[0]["fields"], {"s": "über 中"})


# --------------------------------------------------------------------------------------------------------
class N7N8N11Options(ReceiverBase):
    def run_cli(self, *extra):
        return subprocess.run([sys.executable, "-I", SCRIPT, "listen", "--bind", "127.0.0.1",
                               "--root", os.path.join(self.tmp, "cli")] + list(extra),
                              capture_output=True, text=True, timeout=60)

    def test_max_pps_below_one_refused(self):
        with self.assertRaises(ValueError):
            mr.Config(root=self.root, allow={"127.0.0.1": "h"}, max_pps=0.5)
        r = self.run_cli("--port", str(free_port()), "--max-pps", "0.5")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_allow_needs_canonical_dotted_quad(self):
        for bad in ("192.168.3.128 extra", "192.168.0x3.128", "3232236416", "192.168.1", "192.168.003.128",
                    " 192.168.3.128", "::1"):
            with self.assertRaises(ValueError, msg=bad):
                mr.check_ipv4(bad)
            with self.assertRaises(ValueError, msg=bad):
                mr.Config(root=self.root, allow={bad: "h"})
        self.assertEqual(mr.check_ipv4("192.168.3.128"), "192.168.3.128")
        r = self.run_cli("--port", str(free_port()), "--allow", "192.168.1=x")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_port_out_of_range_exits_2(self):
        for port in ("70000", "0", "-1"):
            r = self.run_cli("--port", port)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertNotIn("Traceback", r.stderr)

    def test_unit_gives_up_and_bounds_stop(self):
        body = "\n".join(x for x in open(UNIT, encoding="utf-8").read().splitlines() if not x.startswith("#"))
        self.assertIn("StartLimitIntervalSec=", body)
        self.assertIn("StartLimitBurst=", body)
        self.assertIn("TimeoutStopSec=", body)
        self.assertGreater(int(body.split("TimeoutStopSec=")[1].split()[0]), mr.STOP_GRACE_S)


# --------------------------------------------------------------------------------------------------------
class N9HardLink(ReceiverBase):
    def test_hard_linked_day_file_refused(self):
        rec = self.make()
        outside = os.path.join(self.tmp, "outside_file.txt")
        with open(outside, "w") as fh:
            fh.write("keep me\n")
        os.makedirs(os.path.join(self.root, "pve-test"), exist_ok=True)
        os.link(outside, self.day_file())
        rec.handle_datagram(SAMPLE[0].encode(), SRC)
        self.assertEqual(open(outside).read(), "keep me\n")
        self.assertEqual(rec.drops["write_error"], 1)
        rec.close()


# --------------------------------------------------------------------------------------------------------
class N10PerHostStatus(ReceiverBase):
    def test_per_host_drops_and_last_line_written(self):
        allow = {"127.0.0.1": "pve-a", "127.0.0.2": "pve-b"}
        clock = Clock(T0)
        rec = self.make(clock=clock, allow=allow)
        rec.handle_datagram(b"m f=1", ("127.0.0.1", 9))
        clock.t += 30
        rec.handle_datagram(b"bad\n" * 10, ("127.0.0.1", 9))           # all malformed
        rec.handle_datagram(b"m f=1", ("127.0.0.2", 9))
        st = rec.status()
        self.assertEqual(st["by_node"]["pve-a"]["drops"], {"malformed": 10})
        self.assertEqual(st["by_node"]["pve-b"]["drops"], {})
        self.assertEqual(st["by_node"]["pve-a"]["lines_written"], 1)
        self.assertNotEqual(st["last_packet_by_node"]["pve-a"], st["last_line_written_by_node"]["pve-a"])
        self.assertEqual(st["last_line_written_by_node"]["pve-a"], mr._iso(T0))
        rec.close()



# ========================================================================================================
# s167b: fix round on the s165e attack findings (/home/michael/tfm_inbox/s165e_ATTACK.md "## Findings")
# ========================================================================================================
def _process_line_count(data):
    """Reference: the segments Receiver._process treats as lines (not separators), by its own rule."""
    n = 0
    for raw in data.split(b"\n"):
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        if raw:
            n += 1
    return n


class S165eF1RefusalCost(ReceiverBase):
    """Finding 1 (MAJOR) and 5: refusing a datagram counts its lines without a per-line object."""

    def test_count_lines_matches_the_process_rule(self):
        rng = random.Random(1651)
        cases = [b"", b"\n", b"\r\n", b"\r", b"\r\r\n", b"m f=1\r\n\r\n", b"\n\n\n", b"a", b"a\r", b"\ra",
                 b"a\n\r\n\rb", b" \n", b"#\r\n"]
        cases += [bytes(rng.choice(b"a \r\n#") for _ in range(rng.randint(0, 40))) for _ in range(20000)]
        for c in cases:
            self.assertEqual(mr.count_lines(c), _process_line_count(c), c)
            self.assertEqual(mr.count_lines(bytearray(c)), _process_line_count(c), c)

    def test_crlf_blank_lines_counted_alike_on_both_paths(self):
        """Finding 5: the same datagram adds the same number of lines accepted or refused."""
        rec = self.make(max_pps=1)
        rec.handle_datagram(b"m f=1\r\n\r\n", SRC)                 # accepted
        rec.handle_datagram(b"m f=1\r\n\r\n", SRC)                 # rate_limited
        rec.handle_datagram(b"\r\n\r\n", SRC)                      # rate_limited, no line in it
        self.assertEqual(rec.lines_written + sum(rec.ignored.values()), 1)
        self.assertEqual(rec.lines_in_refused_datagrams["rate_limited"], 1)
        rec.close()

    def test_accounting_identity_with_crlf_and_blank_segments(self):
        rng = random.Random(1655)
        clock = Clock(T0)
        rec = self.make(clock=clock, max_pps=5, max_lines_per_s=50, line_burst=60, max_line_bytes=40)
        kinds = [b"m f=1", b"m f=\xff", b"# c", b"", b"\r", b"  ", b"m f=2\r"]
        sent = 0
        for _ in range(400):
            data = b"\n".join(rng.choice(kinds) for _ in range(rng.randint(1, 30)))
            sent += _process_line_count(data)
            rec.handle_datagram(data, SRC)
            clock.t += rng.choice((0.0, 0.05, 0.5))
        line_drops = sum(v for k, v in rec.drops.items() if k not in mr.DATAGRAM_REASONS)
        accounted = (rec.lines_written + sum(rec.ignored.values()) + line_drops
                     + sum(rec.lines_in_refused_datagrams.values()))
        self.assertEqual(accounted, sent)
        self.assertGreater(rec.drops["rate_limited"], 0)

    def test_refusal_allocates_no_per_line_objects(self):
        """21,833 two-byte lines in a 65,499-byte datagram (two bytes: CPython caches one-byte bytes
        objects, so b"a" lines would hide the cost): the old split made 21,834 objects, about 0.9 MB at
        peak; a constant number of copies of the datagram stays under 4 x its size."""
        import tracemalloc
        rec = self.make()
        data = b"ab\n" * 21833
        tracemalloc.start()
        try:
            rec.accept_datagram(data, SRC)                         # packet_too_large at the default cap
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertEqual(rec.lines_in_refused_datagrams["packet_too_large"], 21833)
        self.assertLess(peak, 4 * len(data))
        rec.close()

    def test_refusal_cost_does_not_grow_with_line_count(self):
        """Refusing 750 one-byte lines costs about what refusing one 1500-byte line costs."""
        rec = self.make(max_pps=1)
        rec.handle_datagram(b"m f=1", SRC)
        many, one = b"a\n" * 750, b"x" * 1500

        def best(data):
            out = []
            for _ in range(5):
                t = time.perf_counter()
                for _ in range(2000):
                    rec._refuse_datagram("rate_limited", "pve-test", data)
                out.append(time.perf_counter() - t)
            return min(out)
        best(one)                                                    # warm up
        self.assertLess(best(many), 4 * best(one))
        rec.close()


class S165eF3RcvbufRange(ReceiverBase):
    def run_cli(self, *extra):
        return subprocess.run([sys.executable, "-I", SCRIPT, "listen", "--bind", "127.0.0.1",
                               "--root", os.path.join(self.tmp, "cli")] + list(extra),
                              capture_output=True, text=True, timeout=60)

    def test_out_of_range_exits_2_with_one_line(self):
        for v in (str(mr.RCVBUF_MAX + 1), "10000000000", "0", "-5"):
            r = self.run_cli("--port", str(free_port()), "--rcvbuf-bytes", v)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            self.assertEqual(len(r.stderr.strip().splitlines()), 1, r.stderr)

    def test_open_listener_refuses_out_of_range(self):
        for v in (mr.RCVBUF_MAX + 1, 0, True, 1.5):
            with self.assertRaises(ValueError, msg=repr(v)):
                mr.open_listener("127.0.0.1", 0, ["127.0.0.1"], v)
        sock, _ = mr.open_listener("127.0.0.1", 0, ["127.0.0.1"], mr.RCVBUF_MAX)
        sock.close()


class S165eF6SummariseOut(ReceiverBase):
    def _day(self):
        rec = self.make()
        rec.handle_datagram(SAMPLE[0].encode(), SRC)
        rec.close()
        return self.day_file()

    def _cli(self, out):
        return subprocess.run([sys.executable, "-I", SCRIPT, "summarise", self._day(), "--out", out],
                              capture_output=True, text=True, timeout=10)

    def test_fifo_out_refused_without_blocking(self):
        out = os.path.join(self.tmp, "out.fifo")
        os.mkfifo(out)
        r = self._cli(out)                                         # the old code blocked: TimeoutExpired
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_fifo_out_with_reader_refused(self):
        out = os.path.join(self.tmp, "out.fifo")
        os.mkfifo(out)
        rfd = os.open(out, os.O_RDONLY | os.O_NONBLOCK)
        self.addCleanup(os.close, rfd)
        r = self._cli(out)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("not a regular file", r.stderr)
        self.assertEqual(os.read(rfd, 100), b"")

    def test_directory_and_device_refused(self):
        for out in (self.tmp, os.devnull):
            r = self._cli(out)
            self.assertEqual(r.returncode, 2, (out, r.stderr))
            self.assertNotIn("Traceback", r.stderr)
            if out == os.devnull:
                self.assertIn("not a regular file", r.stderr)

    def test_regular_file_written_and_replaced(self):
        out = os.path.join(self.tmp, "sum.json")
        with open(out, "w") as fh:
            fh.write("x" * 100000)
        r = self._cli(out)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.load(open(out))["lines_read"], 1)


class S165eF4TornDayTail(ReceiverBase):
    def test_restart_on_file_without_final_newline(self):
        os.makedirs(os.path.join(self.root, "pve-test"))
        torn = b'{"classification":"live","for'
        with open(self.day_file(), "wb") as fh:
            fh.write(torn)
        rec = self.make()
        rec.handle_datagram(b"m f=42", SRC)
        rec.close()
        blob = open(self.day_file(), "rb").read()
        self.assertTrue(blob.startswith(torn + b"\n"))
        res = mr.summarise(self.day_file())
        self.assertEqual(res["lines_invalid"], 1)                  # the torn line, alone
        self.assertEqual([p["value"] for s in res["measurements"] for p in s["points"]], [42])
        self.assertEqual(rec.total_bytes, len(blob))
        self.assertEqual(sum("does not end with a newline" in x for x in self.logs), 1)

    def test_whole_file_gets_no_extra_newline(self):
        rec = self.make()
        rec.handle_datagram(b"m f=1", SRC)
        rec.close()
        rec = self.make()
        rec.handle_datagram(b"m f=2", SRC)
        rec.close()
        blob = open(self.day_file(), "rb").read()
        self.assertNotIn(b"\n\n", blob)
        self.assertEqual(len(read_jsonl(self.day_file())), 2)

    def test_torn_write_with_failed_truncate_is_followed_by_a_boundary(self):
        rec = self.make()
        rec.handle_datagram(b"m f=1", SRC)
        real_write = os.write
        calls = []

        def torn_write(fd, view):
            calls.append(1)
            if len(calls) == 1:
                return real_write(fd, bytes(view[:10]))
            raise OSError(5, "EIO")
        with mock.patch.object(mr.os, "write", torn_write), \
                mock.patch.object(mr.os, "ftruncate", side_effect=OSError(5, "EIO")):
            rec.handle_datagram(b"m f=2", SRC)
        rec.handle_datagram(b"m f=3", SRC)
        rec.close()
        res = mr.summarise(self.day_file())
        self.assertEqual(sorted(p["value"] for s in res["measurements"] for p in s["points"]), [1, 3])
        self.assertEqual(res["lines_invalid"], 1)
        self.assertEqual(rec.total_bytes, os.path.getsize(self.day_file()))


class S165eF2SummariseTagSets(ReceiverBase):
    def test_escaped_separators_keep_series_apart(self):
        rec = self.make()
        rec.handle_datagram(b"m,x=1\\,y\\=2 f=10\nm,x=1,y=2 f=20", SRC)
        rec.close()
        res = mr.summarise(self.day_file())
        self.assertEqual(len(res["measurements"]), 2)
        ids = {s["series_identity"]["fit_id"] for s in res["measurements"]}
        self.assertEqual(len(ids), 2)
        by_tags = {json.dumps(s["series_identity"]["tags"], sort_keys=True): [p["value"] for p in s["points"]]
                   for s in res["measurements"]}
        self.assertEqual(by_tags, {json.dumps({"x": "1,y=2"}): [10], json.dumps({"x": "1", "y": "2"}): [20]})


class S165eF7ConfigByteCaps(ReceiverBase):
    def test_fractional_byte_caps_refused(self):
        for k in ("max_packet_bytes", "max_line_bytes", "max_day_bytes", "max_total_bytes"):
            with self.assertRaises(ValueError, msg=k):
                mr.Config(root=self.root, allow={"127.0.0.1": "h"}, **{k: 0.5})
        cfg = mr.Config(root=self.root, allow={"127.0.0.1": "h"}, max_day_bytes=1e6, max_total_bytes=4e6)
        self.assertEqual(cfg.max_day_bytes, 1000000)


class S165eF8RevertCoverage(ReceiverBase):
    """Finding 8: each of these fails if its s164r fix is reverted."""

    def test_sigterm_stuck_in_a_system_call_ends_by_sigalrm(self):
        """The loop blocked in a retried system call: SIGALRM ends the process after STOP_GRACE_S."""
        code = ("import os, sys; sys.path.insert(0, sys.argv[1]); import metric_receiver as mr\n"
                "mr.STOP_GRACE_S = 1\n"
                "r, w = os.pipe()\n"
                "def stuck(rec, sock, stop=None):\n"
                "    print('serving', flush=True)\n"
                "    os.read(r, 1)\n"
                "mr.serve = stuck\n"
                "sys.exit(mr.main(sys.argv[2:]))\n")
        p = subprocess.Popen([sys.executable, "-I", "-c", code, os.path.dirname(SCRIPT), "listen", "--bind",
                              "127.0.0.1", "--port", str(free_port()), "--root", self.root,
                              "--allow", "127.0.0.1=h"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: p.poll() is None and p.kill())
        self.assertEqual(p.stdout.readline().strip(), b"serving")
        p.send_signal(signal.SIGTERM)
        try:
            rc = p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.fail("SIGTERM did not end a process stuck in a system call")
        self.assertEqual(rc, -signal.SIGALRM)

    def test_drain_hook_runs_inside_a_many_line_datagram(self):
        cpu = Clock(0.0)

        def tick():
            cpu.t += 2 * mr.HOOK_EVERY_S
            return cpu.t
        rec = mr.Receiver(mr.Config(root=self.root, allow={"127.0.0.1": "pve-test"}, cpu_burst_s=1.0),
                          clock=Clock(T0), cpu_clock=tick, log=self.logs.append)
        calls = []
        rec.drain_hook = lambda: calls.append(1)
        rec.handle_datagram(b"m f=1\n" * 20, SRC)
        self.assertEqual(rec.lines_written, 20)
        self.assertGreaterEqual(len(calls), 10)
        rec.close()

    def test_drain_hook_fires_every_2_ms_of_line_work(self):
        """A 208 KiB buffer fills in under 5 ms at 40k pps of 1500-byte datagrams (s165e finding 1): with
        2 ms of line work per line the hook must run on every line."""
        cpu = Clock(0.0)

        def tick():
            cpu.t += 0.001                                      # 2 ms between hook checks, 1 ms per line
            return cpu.t
        rec = mr.Receiver(mr.Config(root=self.root, allow={"127.0.0.1": "pve-test"}, cpu_burst_s=1.0),
                          clock=Clock(T0), cpu_clock=tick, log=self.logs.append)
        calls = []
        rec.drain_hook = lambda: calls.append(1)
        rec.handle_datagram(b"m f=1\n" * 20, SRC)
        self.assertGreaterEqual(len(calls), 19)
        rec.close()

    def test_serve_hook_moves_another_host_into_its_queue_mid_datagram(self):
        """serve() installs the hook: a datagram that arrives while another host's long datagram is being
        handled is taken off the socket before that datagram ends."""
        allow = {"127.0.0.1": "pve-a", "127.0.0.2": "pve-b"}
        rec = self.make(allow=allow, max_pps=100)
        sock = mr.open_socket("127.0.0.1", 0, ["127.0.0.1", "127.0.0.2"])
        port = sock.getsockname()[1]
        rec.accept_datagram(b"m f=1\n" * 50, ("127.0.0.1", 9))
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.2", 0))
        self.addCleanup(s.close)
        seen = []
        real = mr.Receiver._parse_and_write

        def spy(self_, node, *a):
            if node == "pve-a":
                if not seen:
                    s.sendto(b"m b=1", ("127.0.0.1", port))   # arrives after the loop's own drain
                    time.sleep(0.05)
                seen.append(len(self_._queues["pve-b"]))
            return real(self_, node, *a)

        class OneTurn:
            n = 0

            def is_set(self):
                self.n += 1
                return self.n > 1
        with mock.patch.object(mr.Receiver, "_parse_and_write", spy), \
                mock.patch.object(mr, "HOOK_EVERY_S", -1.0):
            mr.serve(rec, sock, OneTurn())
        sock.close()
        self.assertEqual(len(seen), 50)
        self.assertEqual(seen[0], 0)
        self.assertEqual(seen[-1], 1)                # queued mid-datagram, before pve-a's datagram ended
        self.assertEqual(len(read_jsonl(self.day_file(node="pve-b"))), 1)

    def test_fast_path_runs_at_str_split_speed(self):
        plain = "a" * 200000 + "," + "b" * 200000

        def best(fn):
            out = []
            for _ in range(5):
                t = time.perf_counter()
                for _ in range(20):
                    fn()
                out.append(time.perf_counter() - t)
            return min(out)
        for qa in (False, True):
            self.assertEqual(mr._split_unescaped(plain, ",", qa), plain.split(","))
            self.assertLess(best(lambda: mr._split_unescaped(plain, ",", qa)),
                            20 * best(lambda: plain.split(",")) + 0.002)


# ========================================================================================================
# s171b: fix round 2 on the s168b attack findings (s168b_ATTACK.md "## Findings")
# ========================================================================================================
class S168bF1CommentBlankBudgetAndHook(ReceiverBase):
    """Finding 1 (MAJOR): comments and blank lines must run drain_hook and obey line/CPU buckets."""

    def test_comment_and_blank_datagrams_fire_drain_hook(self):
        for label, payload, key in (("comment", b"#\n" * 20, "comment_lines"),
                                    ("blank", b" \n" * 20, "blank_lines")):
            cpu = Clock(0.0)

            def tick(c=cpu):
                c.t += 2 * mr.HOOK_EVERY_S
                return c.t
            rec = mr.Receiver(mr.Config(root=os.path.join(self.root, label),
                                        allow={"127.0.0.1": "pve-test"}, cpu_burst_s=1.0),
                              clock=Clock(T0), cpu_clock=tick, log=self.logs.append)
            calls = []
            rec.drain_hook = lambda: calls.append(1)
            rec.handle_datagram(payload, SRC)
            self.assertEqual(rec.ignored[key], 20, label)
            self.assertGreaterEqual(len(calls), 10, label)
            rec.close()

    def test_comment_and_blank_datagrams_obey_line_and_cpu_buckets(self):
        rec = self.make(max_lines_per_s=1, line_burst=5)
        rec.handle_datagram(b"#\n" * 10, SRC)
        self.assertEqual(rec.ignored["comment_lines"], 5)
        self.assertEqual(rec.drops["line_rate_limited"], 5)
        rec.close()

        rec2 = self.make(max_lines_per_s=1, line_burst=5)
        rec2.handle_datagram(b" \n" * 10, SRC)
        self.assertEqual(rec2.ignored["blank_lines"], 5)
        self.assertEqual(rec2.drops["line_rate_limited"], 5)
        rec2.close()

        cpu = Clock(0.0)

        def tick():
            cpu.t += 0.002
            return cpu.t
        rec3 = mr.Receiver(mr.Config(root=os.path.join(self.root, "cpu"),
                                     allow={"127.0.0.1": "pve-test"}, line_burst=100,
                                     cpu_s_per_s=0.01, cpu_burst_s=0.005),
                           clock=Clock(T0), cpu_clock=tick, log=self.logs.append)
        rec3.handle_datagram(b"#\n" * 20, SRC)
        self.assertLess(rec3.ignored["comment_lines"], 20)
        self.assertGreater(rec3.drops["cpu_budget"], 0)
        self.assertEqual(rec3.ignored["comment_lines"] + rec3.drops["cpu_budget"], 20)
        rec3.close()

    def test_serve_hook_drains_another_host_during_comment_datagram(self):
        allow = {"127.0.0.1": "pve-a", "127.0.0.2": "pve-b"}
        rec = self.make(allow=allow, max_pps=50, max_packet_bytes=65500, line_burst=100, cpu_burst_s=1.0)
        sock = mr.open_socket("127.0.0.1", 0, ["127.0.0.1", "127.0.0.2"])
        port = sock.getsockname()[1]
        rec.accept_datagram(b"#\n" * 40, ("127.0.0.1", 9))
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.2", 0))
        self.addCleanup(s.close)
        seen = []
        real_hl = mr.Receiver._handle_line

        def spy_hl(self_, node, *a):
            if node == "pve-a":
                if not seen:
                    s.sendto(b"m b=1", ("127.0.0.1", port))
                    time.sleep(0.05)
                seen.append(len(self_._queues["pve-b"]))
            return real_hl(self_, node, *a)

        class OneTurn:
            n = 0

            def is_set(self):
                self.n += 1
                return self.n > 1
        with mock.patch.object(mr.Receiver, "_handle_line", spy_hl), \
                mock.patch.object(mr, "HOOK_EVERY_S", -1.0):
            mr.serve(rec, sock, OneTurn())
        sock.close()
        self.assertEqual(len(seen), 40)
        self.assertEqual(seen[0], 0)
        self.assertEqual(seen[-1], 1)
        self.assertEqual(len(read_jsonl(self.day_file(node="pve-b"))), 1)


class S168bF2ExhaustedLineBucketEarlyStop(ReceiverBase):
    """Finding 2 (MAJOR): exhausted line or CPU bucket stops parsing early at O(bytes) C-speed."""

    def test_exhausted_line_bucket_stops_per_line_loop_early(self):
        rec = self.make(max_packet_bytes=65500, max_lines_per_s=1, line_burst=5)
        with mock.patch.object(mr.Receiver, "_handle_line", wraps=rec._handle_line) as hl:
            rec.handle_datagram(b"m f=1\n" * 2000, SRC)
            self.assertEqual(hl.call_count, 5)
            self.assertEqual(rec.lines_written, 5)
            self.assertEqual(rec.drops["line_rate_limited"], 1995)
            hl.reset_mock()
            rec.handle_datagram(b"m f=1\n" * 2000, SRC)
            self.assertEqual(hl.call_count, 0)
            self.assertEqual(rec.drops["line_rate_limited"], 3995)
        rec.close()

    def test_exhausted_line_bucket_cost_does_not_grow_with_line_count(self):
        rec = self.make(max_packet_bytes=65500, max_pps=1000, max_lines_per_s=1, line_burst=1)
        rec.handle_datagram(b"m f=1", SRC)
        many, one = b"ab\n" * 21833, b"x" * 65499

        def best(pkt):
            out = []
            for _ in range(5):
                t = time.perf_counter()
                for _ in range(20):
                    rec._process("pve-test", pkt, "127.0.0.1", T0)
                out.append(time.perf_counter() - t)
            return min(out)
        best(one)
        self.assertLess(best(many), 4 * best(one) + 0.002)
        rec.close()

    def test_exhausted_cpu_bucket_stops_early_and_stays_o_bytes(self):
        rec = self.make(max_packet_bytes=65500, max_pps=1000, line_burst=50000)
        rec._cpu_buckets["pve-test"].tokens = -0.001
        with mock.patch.object(mr.Receiver, "_handle_line", wraps=rec._handle_line) as hl:
            rec.handle_datagram(b"m f=1\n" * 2000, SRC)
            self.assertEqual(hl.call_count, 0)
        self.assertEqual(rec.drops["cpu_budget"], 2000)
        self.assertEqual(rec._line_buckets["pve-test"].tokens, 50000.0)
        many, one = b"ab\n" * 21833, b"x" * 65499

        def best(pkt):
            out = []
            for _ in range(5):
                t = time.perf_counter()
                for _ in range(20):
                    rec._process("pve-test", pkt, "127.0.0.1", T0)
                out.append(time.perf_counter() - t)
            return min(out)
        best(one)
        self.assertLess(best(many), 4 * best(one) + 0.002)
        rec.close()


class S168bF3CliIntegerOverflow(ReceiverBase):
    """Finding 3 (MINOR): huge integers on integer CLI options fail cleanly with rc=2, no traceback."""

    def test_huge_integers_rejected_by_config_and_cli(self):
        huge_int = 10 ** 400
        for key in ("max_packet_bytes", "max_line_bytes", "max_day_bytes", "max_total_bytes", "line_burst"):
            with self.assertRaises(ValueError, msg=key):
                mr.Config(root=self.root, allow={"127.0.0.1": "h"}, **{key: huge_int})
        huge_str = str(huge_int)
        for flag in ("--max-packet-bytes", "--max-line-bytes", "--max-day-bytes",
                     "--max-total-bytes", "--line-burst"):
            r = subprocess.run([sys.executable, "-I", SCRIPT, "listen", "--bind", "127.0.0.1",
                                "--port", str(free_port()), "--root", os.path.join(self.tmp, "cli"),
                                flag, huge_str], capture_output=True, text=True, timeout=10)
            self.assertEqual(r.returncode, 2, (flag, r.stderr))
            self.assertNotIn("Traceback", r.stderr, flag)
            self.assertEqual(len(r.stderr.strip().splitlines()), 1, (flag, r.stderr))

    def test_main_catches_unexpected_overflow_error(self):
        err = io.StringIO()
        with mock.patch.object(mr, "Config", side_effect=OverflowError("boom")), \
                contextlib.redirect_stderr(err):
            rc = mr.main(["listen", "--root", self.root, "--allow", "127.0.0.1=h"])
        self.assertEqual(rc, mr.EXIT_BAD_OPTION)
        self.assertIn("boom", err.getvalue())

        err2 = io.StringIO()
        with mock.patch.object(mr, "summarise", side_effect=OverflowError("sumboom")), \
                contextlib.redirect_stderr(err2):
            rc2 = mr.main(["summarise", os.path.join(self.tmp, "missing.jsonl")])
        self.assertEqual(rc2, mr.EXIT_BAD_OPTION)
        self.assertIn("sumboom", err2.getvalue())


class S168bF4PruneHysteresisLockout(ReceiverBase):
    """Finding 4 (MINOR): pruning past PRUNE_TARGET continues when needed and does not lock out."""

    def test_large_record_prunes_enough_and_keeps_later_pruning_alive(self):
        os.makedirs(os.path.join(self.root, "pve-test"))
        for d in range(1, 6):
            with open(os.path.join(self.root, "pve-test", "2025-12-0%d.jsonl" % d), "wb") as fh:
                fh.write(b"{}\n" * 6000 + b"x" * 2000)                  # 20,000 bytes each
        with open(self.day_file(), "wb") as fh:
            fh.write(b"{}\n" * 283333 + b"\n")                         # 850,000 bytes today
        clk = Clock(T0)
        rec = self.make(clock=clk, max_packet_bytes=65000, max_line_bytes=60000,
                        max_day_bytes=1000000, max_total_bytes=1000000,
                        write_burst_bytes=500000, write_bytes_per_s=500000, cpu_burst_s=1.0)
        big_line = b"m " + b",".join(b"k%d=1e15" % i for i in range(4200))
        rec.handle_datagram(big_line, SRC)
        self.assertEqual(rec.lines_written, 1)
        self.assertEqual(rec.drops["total_cap"], 0)
        self.assertIsNone(rec._no_prune_day)
        for _ in range(400):
            clk.t += 1.0
            rec.handle_datagram(b"m " + b"x" * 150 + b"=1", SRC)
        self.assertEqual(rec.drops["total_cap"], 0)
        self.assertFalse(os.path.exists(os.path.join(self.root, "pve-test", "2025-12-05.jsonl")))
        rec.close()

    def test_no_prune_day_only_set_when_no_removable_files_remain(self):
        os.makedirs(os.path.join(self.root, "pve-test"))
        os.makedirs(os.path.join(self.root, "pve-other"))
        with open(os.path.join(self.root, "pve-test", "2025-12-01.jsonl"), "wb") as fh:
            fh.write(b"x" * 20000)
        with open(self.day_file(node="pve-other"), "wb") as fh:
            fh.write(b"x" * 850000)
        clk = Clock(T0)
        rec = self.make(clock=clk, max_packet_bytes=80000, max_line_bytes=80000,
                        max_day_bytes=1000000, max_total_bytes=1000000,
                        write_burst_bytes=500000, write_bytes_per_s=500000, cpu_burst_s=1.0)
        huge_line = b"m " + b",".join(b"k%d=1e15" % i for i in range(6700))  # ~74KB raw, ~160KB JSON
        rec.handle_datagram(huge_line, SRC)
        self.assertEqual(rec.drops["total_cap"], 1)
        self.assertEqual(rec._no_prune_day, DAY0)
        self.assertFalse(os.path.exists(os.path.join(self.root, "pve-test", "2025-12-01.jsonl")))
        rec.handle_datagram(b"m f=1", SRC)
        self.assertEqual(rec.lines_written, 1)
        rec.close()

    def test_unlink_error_does_not_lock_out_later_pruning(self):
        os.makedirs(os.path.join(self.root, "pve-test"))
        with open(os.path.join(self.root, "pve-test", "2025-12-01.jsonl"), "wb") as fh:
            fh.write(b"x" * 200000)
        with open(self.day_file(), "wb") as fh:
            fh.write(b"x" * 799900)
        rec = self.make(max_day_bytes=1000000, max_total_bytes=1000000,
                        write_burst_bytes=500000, write_bytes_per_s=500000, cpu_burst_s=1.0)
        real_unlink = os.unlink
        calls = []

        def flaky_unlink(path, dir_fd=None):
            calls.append(path)
            if len(calls) == 1:
                raise OSError(errno.EACCES, "busy")
            return real_unlink(path, dir_fd=dir_fd)

        with mock.patch.object(mr.os, "unlink", flaky_unlink):
            rec.handle_datagram(b"m f=1", SRC)
            self.assertEqual(rec.drops["total_cap"], 1)
            self.assertIsNone(rec._no_prune_day)
            rec.handle_datagram(b"m f=2", SRC)
        self.assertEqual(rec.lines_written, 1)
        self.assertFalse(os.path.exists(os.path.join(self.root, "pve-test", "2025-12-01.jsonl")))
        rec.close()


class S168bF5WriteBurstDefaultF7b(ReceiverBase):
    """Finding 5 (MINOR, open F7b): default write_burst_bytes fits one worst-case valid record."""

    def test_default_write_burst_fits_raised_max_line_bytes_with_small_day_cap(self):
        cfg = mr.Config(root=self.root, allow={"127.0.0.1": "pve-test"},
                        max_day_bytes=100000, max_total_bytes=200000,
                        max_packet_bytes=65000, max_line_bytes=32000, cpu_burst_s=10.0)
        rec = mr.Receiver(cfg, clock=Clock(T0), log=self.logs.append)
        big_line = b"m " + b",".join(b"k%d=1e15" % i for i in range(2600))
        rec.handle_datagram(big_line, SRC)
        self.assertEqual(rec.lines_written, 1)
        self.assertEqual(rec.drops["byte_rate_limited"], 0)
        rec.close()

        # Worst-case UTF-8 + 1e15 expansion at full 32,000-byte line length (~112 KB JSON)
        cfg2 = mr.Config(root=os.path.join(self.root, "u"), allow={"127.0.0.1": "pve-test"},
                         max_day_bytes=200000, max_total_bytes=400000,
                         max_packet_bytes=65000, max_line_bytes=32000, cpu_burst_s=10.0)
        rec2 = mr.Receiver(cfg2, clock=Clock(T0), log=self.logs.append)
        utf8_1e15 = b"m " + b",".join((chr(0x00C0 + i) + "=1e15").encode("utf-8") for i in range(1800))
        utf8_1e15 = utf8_1e15[:32000].rsplit(b",", 1)[0]
        rec2.handle_datagram(utf8_1e15, SRC)
        self.assertEqual(rec2.lines_written, 1)
        self.assertEqual(rec2.drops["byte_rate_limited"], 0)
        self.assertGreaterEqual(cfg2.write_burst_bytes, os.path.getsize(
            os.path.join(self.root, "u", "pve-test", DAY0 + ".jsonl")))
        rec2.close()

    def test_explicit_too_small_write_burst_rejected(self):
        with self.assertRaises(ValueError):
            mr.Config(root=self.root, allow={"127.0.0.1": "pve-test"},
                      max_day_bytes=200000, max_total_bytes=400000,
                      max_line_bytes=32000, write_burst_bytes=mr.MIN_WRITE_BURST_BYTES)


class S168bF6SummariseEdgeCases(ReceiverBase):
    """Finding 6 (MINOR): non-finite field floats, empty --out, and CLI --max-bytes parity."""

    def test_summarise_survives_non_finite_field_floats_and_keeps_valid(self):
        os.makedirs(os.path.join(self.root, "pve-test"))
        df = self.day_file()
        with open(df, "w", encoding="utf-8") as fh:
            for bad in ("NaN", "Infinity", "1e999"):
                fh.write('{"classification":"live","format":"tfm.proxmox_metric_line.v1",'
                         '"measurement":"m","tags":{},"fields":{"f":%s},"measured_at_s":1765195200.0,'
                         '"node":"pve-test"}\n' % bad)
            fh.write('{"classification":"live","format":"tfm.proxmox_metric_line.v1",'
                     '"measurement":"m","tags":{},"fields":{"f":42.0},"measured_at_s":1765195200.0,'
                     '"node":"pve-test"}\n')
        res = mr.summarise(df)
        self.assertEqual(res["lines_read"], 4)
        self.assertEqual(res["lines_invalid"], 3)
        self.assertEqual([p["value"] for m in res["measurements"] for p in m["points"]], [42.0])
        r = subprocess.run([sys.executable, "-I", SCRIPT, "summarise", df],
                           capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_cli_summarise_rejects_empty_out_and_enforces_max_bytes_on_indented_output(self):
        rec = self.make()
        rec.handle_datagram(SAMPLE[0].encode(), SRC)
        rec.close()
        df = self.day_file()

        r_empty = subprocess.run([sys.executable, "-I", SCRIPT, "summarise", df, "--out", ""],
                                 capture_output=True, text=True, timeout=10)
        self.assertEqual(r_empty.returncode, 2, r_empty.stderr)
        self.assertEqual(r_empty.stdout, "")
        self.assertNotIn("Traceback", r_empty.stderr)

        res = mr.summarise(df)
        compact_len = len(json.dumps(res, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        indented_len = len((json.dumps(res, indent=1, allow_nan=False) + "\n").encode("utf-8"))
        self.assertLess(compact_len, indented_len)

        out_fail = os.path.join(self.tmp, "too_big.json")
        r_fail = subprocess.run([sys.executable, "-I", SCRIPT, "summarise", df,
                                 "--max-bytes", str(compact_len), "--out", out_fail],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(r_fail.returncode, 2, r_fail.stderr)
        self.assertFalse(os.path.exists(out_fail))
        self.assertIn("over the %d byte cap" % compact_len, r_fail.stderr)

        out_ok = os.path.join(self.tmp, "exact_ok.json")
        r_ok = subprocess.run([sys.executable, "-I", SCRIPT, "summarise", df,
                               "--max-bytes", str(indented_len), "--out", out_ok],
                              capture_output=True, text=True, timeout=10)
        self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
        self.assertEqual(os.path.getsize(out_ok), indented_len)

    def test_summarise_rejects_nonfinite_anywhere_and_non_string_metadata(self):
        os.makedirs(os.path.join(self.root, "pve-test"))
        df = self.day_file()
        with open(df, "w", encoding="utf-8") as fh:
            # NaN in non-field numeric key catches parse_constant removal (M6a)
            fh.write('{"classification":"live","format":"tfm.proxmox_metric_line.v1",'
                     '"measurement":"m","tags":{},"fields":{"f":1.0},"measured_at_s":1765195200.0,'
                     '"time_skew_s":NaN,"node":"pve-test"}\n')
            # non-string tag value and measured_at_source catch metadata type checks (M6c)
            fh.write('{"classification":"live","format":"tfm.proxmox_metric_line.v1",'
                     '"measurement":"m","tags":{"t":123},"fields":{"f":2.0},"measured_at_s":1765195200.0,'
                     '"node":"pve-test"}\n')
            fh.write('{"classification":"live","format":"tfm.proxmox_metric_line.v1",'
                     '"measurement":"m","tags":{},"fields":{"f":3.0},"measured_at_s":1765195200.0,'
                     '"measured_at_source":123,"node":"pve-test"}\n')
            fh.write('{"classification":"live","format":"tfm.proxmox_metric_line.v1",'
                     '"measurement":"m","tags":{},"fields":{"f":42.0},"measured_at_s":1765195200.0,'
                     '"measured_at_source":"line_timestamp_ns","node":"pve-test"}\n')
        res = mr.summarise(df)
        self.assertEqual(res["lines_read"], 4)
        self.assertEqual(res["lines_invalid"], 3)
        self.assertEqual([p["value"] for m in res["measurements"] for p in m["points"]], [42.0])


# ========================================================================================================
# s173b: fix round 3 on the s172b attack findings (s172b_ATTACK.md "## Findings")
# ========================================================================================================
class S172bF1ZeroLineSingleAdmission(ReceiverBase):
    """Finding 1 (MAJOR): 0-line datagrams (empty, LF, CRLF) share the single admission path."""

    def test_empty_lf_and_crlf_datagrams_hit_hook_line_and_cpu_buckets(self):
        rec = mr.Receiver(mr.Config(root=self.root, allow={"127.0.0.1": "pve-test"},
                                    max_packet_bytes=65500, cpu_burst_s=1.0),
                          clock=Clock(T0), log=self.logs.append)
        calls = []
        rec.drain_hook = lambda: calls.append(1)
        with mock.patch.object(mr, "HOOK_EVERY_S", -1.0):
            for payload in (b"", b"\n" * 1000, b"\r\n" * 1000):
                calls.clear()
                line0 = rec._line_buckets["pve-test"].tokens
                cpu0 = rec._cpu_buckets["pve-test"].tokens
                rec.handle_datagram(payload, SRC)
                self.assertEqual(len(calls), 1, repr(payload[:10]))
                self.assertEqual(line0 - rec._line_buckets["pve-test"].tokens, 1.0)
                self.assertLess(rec._cpu_buckets["pve-test"].tokens, cpu0)
        rec.close()

    def test_zero_line_datagram_refusal_respects_both_budgets_and_runs_hook(self):
        mono = Clock(1000.0)
        rec = mr.Receiver(mr.Config(root=self.root, allow={"127.0.0.1": "pve-test"}, line_burst=1),
                          clock=Clock(T0), mono=mono, log=self.logs.append)
        calls = []
        rec.drain_hook = lambda: calls.append(1)
        with mock.patch.object(mr, "HOOK_EVERY_S", -1.0):
            rec.handle_datagram(b"\r\n" * 100, SRC)              # takes the 1 line token
            cpu_before = rec._cpu_buckets["pve-test"].tokens
            rec.handle_datagram(b"\r\n" * 100, SRC)              # line_rate_limited
            self.assertEqual(rec.empty_datagrams_refused["line_rate_limited"], 1)
            self.assertEqual(rec._cpu_buckets["pve-test"].tokens, cpu_before)
            self.assertEqual(len(calls), 2)

            rec._line_buckets["pve-test"].tokens = 1.0           # refill line_bucket
            rec._cpu_buckets["pve-test"].tokens = -0.001         # exhaust CPU
            line_before = rec._line_buckets["pve-test"].tokens
            rec.handle_datagram(b"", SRC)                        # cpu_budget
            self.assertEqual(rec.empty_datagrams_refused["cpu_budget"], 1)
            self.assertEqual(rec._line_buckets["pve-test"].tokens, line_before)
            self.assertEqual(rec._cpu_buckets["pve-test"].tokens, -0.001)
            self.assertEqual(len(calls), 3)
        rec.close()

    def test_zero_line_65kb_crlf_and_lf_cost_bounded(self):
        rec = self.make(max_packet_bytes=65500, max_pps=10000, line_burst=10000, cpu_burst_s=10.0)
        one = b"x" * 65500
        crlf = b"\r\n" * 32750
        lf = b"\n" * 65500

        def best(pkt):
            out = []
            for _ in range(5):
                t = time.perf_counter()
                for _ in range(30):
                    rec._process("pve-test", pkt, "127.0.0.1", T0)
                out.append(time.perf_counter() - t)
            return min(out)
        base = best(one)
        self.assertLess(best(crlf), 4 * base + 0.002)
        self.assertLess(best(lf), 4 * base + 0.002)
        rec.close()


class S172bF2UniformLineCountingAndScan(ReceiverBase):
    """Finding 2 (MAJOR): uniform single-pass count_lines and exact line slicing without replace."""

    def test_count_lines_crlf_no_replace_slow_path(self):
        an = b"a\n" * 32750
        arn = b"a\r\n" * 21833

        def best(pkt):
            out = []
            for _ in range(5):
                t = time.perf_counter()
                for _ in range(40):
                    mr.count_lines(pkt)
                out.append(time.perf_counter() - t)
            return min(out)
        mr.count_lines(an)
        self.assertLess(best(arn), 3 * best(an) + 0.002)

    def test_process_handles_cr_leading_double_cr_and_crlf_endings(self):
        rec = self.make(max_packet_bytes=65500)
        # exercises \n\ra, \n\r\r, leading \ra, leading \r\r, trailing \r\n, and \r\n prefix before valid line
        rec.handle_datagram(b"\n\rm f=1\n\n\rm f=1b\n\n\r\r\nm f=2\r\n", SRC)
        rec.handle_datagram(b"\rm f=3", SRC)
        rec.handle_datagram(b"\r\r\nm f=4", SRC)
        rec.handle_datagram(b"\r", SRC)
        rec.handle_datagram(b"\r\n" * 500 + b"m f=5", SRC)
        self.assertEqual(rec.lines_written, 3)                   # m f=2, m f=4, m f=5
        self.assertEqual(rec.drops["malformed"], 3)              # \rm f=1, \rm f=1b, \rm f=3
        self.assertEqual(rec.ignored["blank_lines"], 2)          # \r\r\n x 2 (trailing \r stripped -> b"\r")
        self.assertEqual(mr.count_lines(b"\n\rm"), 1)
        self.assertEqual(mr.count_lines(b"\n\r\r\n"), 1)
        self.assertEqual(mr.count_lines(b"\r"), 0)
        self.assertEqual(mr.count_lines(b"\r\r"), 1)
        self.assertEqual(mr.count_lines(b"\rm"), 1)
        rec.close()


class S172bF3NoTokenTheftAndBoundedCpuDebt(ReceiverBase):
    """Finding 3 (MAJOR): refusal never steals unused tokens; CPU debt is bounded and configurable."""

    def test_cpu_budget_refusal_steals_zero_line_tokens_and_adds_no_debt(self):
        mono = Clock(1000.0)
        rec = mr.Receiver(mr.Config(root=self.root, allow={"127.0.0.1": "pve-test"}, max_packet_bytes=65500),
                          clock=Clock(T0), mono=mono, log=self.logs.append)
        rec._cpu_buckets["pve-test"].tokens = -0.001
        pkt = b"a\r\n" * 21833
        for _ in range(10):
            rec.handle_datagram(pkt, SRC)
        self.assertEqual(rec.drops["cpu_budget"], 218330)
        self.assertEqual(rec._line_buckets["pve-test"].tokens, rec.cfg.line_burst)
        self.assertEqual(rec._cpu_buckets["pve-test"].tokens, -0.001)
        rec.close()

    def test_line_rate_limit_refusal_takes_zero_cpu_tokens(self):
        mono = Clock(1000.0)
        rec = mr.Receiver(mr.Config(root=self.root, allow={"127.0.0.1": "pve-test"}, max_packet_bytes=65500),
                          clock=Clock(T0), mono=mono, log=self.logs.append)
        rec._line_buckets["pve-test"].tokens = 0.0
        pkt = b"a\r\n" * 21833
        for _ in range(10):
            rec.handle_datagram(pkt, SRC)
        self.assertEqual(rec.drops["line_rate_limited"], 218330)
        self.assertEqual(rec._cpu_buckets["pve-test"].tokens, rec.cfg.cpu_burst_s)
        rec.close()

    def test_mid_datagram_cpu_refusal_does_not_spend_unused_line_token(self):
        mono = Clock(1000.0)
        cpu = Clock(0.0)
        real = mr.Receiver._parse_and_write

        def slow(self_, *a):
            cpu.t += 0.04
            return real(self_, *a)
        rec = mr.Receiver(mr.Config(root=self.root, allow={"127.0.0.1": "pve-test"},
                                    cpu_s_per_s=0.02, cpu_burst_s=0.05, line_burst=10),
                          clock=Clock(T0), mono=mono, cpu_clock=cpu, log=self.logs.append)
        with mock.patch.object(mr.Receiver, "_parse_and_write", slow):
            rec.handle_datagram(b"m f=1\n" * 10, SRC)
        self.assertEqual(rec.lines_written, 2)
        self.assertEqual(rec.drops["cpu_budget"], 8)
        self.assertEqual(rec._line_buckets["pve-test"].tokens, 8.0)
        rec.close()

    def test_cpu_debt_bounded_by_configurable_cpu_debt_s_and_recovers(self):
        mono = Clock(1000.0)
        cpu = Clock(0.0)
        real = mr.Receiver._parse_and_write

        def very_slow(self_, *a):
            cpu.t += 1.0
            return real(self_, *a)
        cfg = mr.Config(root=self.root, allow={"127.0.0.1": "pve-test"},
                        cpu_s_per_s=0.02, cpu_burst_s=0.1, cpu_debt_s=0.05)
        rec = mr.Receiver(cfg, clock=Clock(T0), mono=mono, cpu_clock=cpu, log=self.logs.append)
        with mock.patch.object(mr.Receiver, "_parse_and_write", very_slow):
            rec.handle_datagram(b"m f=1\n" * 5, SRC)
        self.assertEqual(rec.lines_written, 1)
        self.assertEqual(rec.drops["cpu_budget"], 4)
        self.assertAlmostEqual(rec._cpu_buckets["pve-test"].tokens, -0.05)
        mono.t += 2.6                                            # +0.052s > 0.05s debt
        rec.handle_datagram(b"m f=2", SRC)
        self.assertEqual(rec.lines_written, 2)
        rec.close()

    def test_cpu_debt_s_option_validation_and_zero_floor(self):
        default_cfg = mr.Config(root=self.root, allow={"127.0.0.1": "h"})
        self.assertEqual(default_cfg.cpu_debt_s, default_cfg.cpu_burst_s)
        zero_cfg = mr.Config(root=self.root, allow={"127.0.0.1": "h"}, cpu_debt_s=0.0)
        self.assertEqual(zero_cfg.cpu_debt_s, 0.0)
        for bad in (-0.1, float("nan"), float("inf"), True, 10 ** 400):
            with self.assertRaises(ValueError, msg=repr(bad)):
                mr.Config(root=self.root, allow={"127.0.0.1": "h"}, cpu_debt_s=bad)
        r = subprocess.run([sys.executable, "-I", SCRIPT, "listen", "--bind", "127.0.0.1",
                            "--port", str(free_port()), "--root", os.path.join(self.tmp, "cli"),
                            "--cpu-debt-s", "-1"], capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("Traceback", r.stderr)


class S172bF4SummariseOverflow(ReceiverBase):
    """Finding 4 (MAJOR): summarise handles huge integer measured_at_s without OverflowError crash."""

    def test_summarise_rejects_huge_int_measured_at_s_without_crashing(self):
        os.makedirs(os.path.join(self.root, "pve-test"))
        df = self.day_file()
        with open(df, "w", encoding="utf-8") as fh:
            fh.write('{"classification":"live","format":"tfm.proxmox_metric_line.v1",'
                     '"measurement":"m","tags":{},"fields":{"f":42.0},"measured_at_s":1765195200.0,'
                     '"node":"pve-test"}\n')
            fh.write('{"classification":"live","format":"tfm.proxmox_metric_line.v1",'
                     '"measurement":"m","tags":{},"fields":{"f":1.0},"measured_at_s":'
                     + "1" + "0" * 400 + ',"node":"pve-test"}\n')
        res = mr.summarise(df)
        self.assertEqual(res["lines_read"], 2)
        self.assertEqual(res["lines_invalid"], 1)
        self.assertEqual([p["value"] for m in res["measurements"] for p in m["points"]], [42.0])
        r = subprocess.run([sys.executable, "-I", SCRIPT, "summarise", df],
                           capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["lines_invalid"], 1)


if __name__ == "__main__":
    unittest.main()
