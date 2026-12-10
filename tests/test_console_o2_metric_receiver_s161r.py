#!/usr/bin/env python3
"""s161r: regression tests for the s160r attack findings on observation_console/ingest/metric_receiver.py.

One test class per finding (F1..F12, numbering of /home/michael/tfm_inbox/s160r_ATTACK.md). Shared helpers come
from the s159a suite (tests/test_console_o2_metric_receiver.py)."""
import errno
import json
import os
import socket
import subprocess
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_console_o2_metric_receiver import (  # noqa: E402
    ALLOW, DAY0, SAMPLE, SCRIPT, T0, T0_NS, UNIT, Clock, ReceiverBase, free_port, mr, read_jsonl)

SRC = ("127.0.0.1", 9)


class F1FloatRegexLinear(unittest.TestCase):
    def test_long_digit_run_is_fast_and_refused(self):
        for tail in ("x", ".x", "e", "1.1.1"):
            line = "m f=" + "1" * 4080 + tail
            t = time.perf_counter()
            with self.assertRaises(mr.LineError):
                mr.parse_line(line)
            self.assertLess(time.perf_counter() - t, 0.05, tail)

    def test_valid_floats_still_parse(self):
        for raw, v in (("1.5", 1.5), ("-.5e3", -500.0), ("1.", 1.0), ("12e-7", 12e-7), ("+3", 3.0),
                       ("1" * 300, float("1" * 300))):
            self.assertEqual(mr.parse_line("m f=%s" % raw)[2]["f"], v)
        for raw in ("1e", "e5", ".", "1.2.3", "--1", "nan", "inf"):
            with self.assertRaises(mr.LineError):
                mr.parse_line("m f=%s" % raw)


class F2RateIsPerLineAndPerHost(ReceiverBase):
    def test_line_tokens_bound_work_per_datagram(self):
        rec = self.make(max_lines_per_s=1, line_burst=10)
        with mock.patch.object(mr, "parse_line", wraps=mr.parse_line) as parse:
            rec.handle_datagram(b"m f=1\n" * 200, SRC)
        self.assertEqual(parse.call_count, 10)                 # no parse work past the line budget
        self.assertEqual(rec.lines_written, 10)
        self.assertEqual(rec.drops["line_rate_limited"], 190)
        rec.close()

    def test_line_bucket_refills_with_time(self):
        clock = Clock(T0)
        rec = self.make(clock=clock, max_lines_per_s=2, line_burst=4)
        rec.handle_datagram(b"m f=1\n" * 10, SRC)
        self.assertEqual(rec.lines_written, 4)
        clock.t += 1.0
        rec.handle_datagram(b"m f=1\n" * 10, SRC)
        self.assertEqual(rec.lines_written, 6)
        rec.close()

    def test_flood_on_one_host_does_not_starve_another(self):
        allow = {"127.0.0.1": "pve-a", "127.0.0.2": "pve-b"}
        rec = self.make(allow=allow, max_pps=3, line_burst=5)
        for _ in range(50):
            rec.handle_datagram(b"m f=1\n" * 5, ("127.0.0.1", 9))
        rec.handle_datagram(SAMPLE[0].encode(), ("127.0.0.2", 9))
        self.assertEqual(len(read_jsonl(self.day_file(node="pve-b"))), 1)
        self.assertEqual(rec.drops["rate_limited"], 47)
        rec.close()

    def test_default_packet_cap_matches_proxmox_mtu(self):
        self.assertEqual(mr.DEFAULT_MAX_PACKET_BYTES, 1500)
        rec = self.make()
        rec.handle_datagram(b"m f=1\n" * 251, SRC)             # 1506 bytes
        self.assertEqual(rec.drops["packet_too_large"], 1)
        self.assertEqual(rec.lines_written, 0)
        rec.close()

    def test_kernel_drop_counter_in_status(self):
        rec = self.make(status_interval=1)
        sock = mr.open_socket("127.0.0.1", 0)
        self.addCleanup(sock.close)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)
        rec.sock_inode = os.fstat(sock.fileno()).st_ino
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for _ in range(300):                                  # nobody reads: the kernel must drop some
            s.sendto(b"m f=1\n" * 100, sock.getsockname())
        s.close()
        st = rec.status()
        self.assertEqual(st["kernel_udp_drops"]["status"], "recorded")
        self.assertGreater(st["kernel_udp_drops"]["value"], 0)
        rec.maybe_status(force=True)
        rec.maybe_status(force=True)
        on_disk = json.load(open(os.path.join(self.root, mr.STATUS_FILE)))
        self.assertGreater(on_disk["kernel_udp_drops"]["value"], 0)
        rec.close()

    def test_no_socket_status_is_not_recorded_with_reason(self):
        rec = self.make()
        k = rec.status()["kernel_udp_drops"]
        self.assertEqual((k["value"], k["status"]), (None, "not_recorded"))
        self.assertTrue(k["reason"])
        rec.close()


class F3WriteErrorsLoggedOncePerInterval(ReceiverBase):
    def test_enospc_counts_every_line_logs_once(self):
        clock = Clock(T0)
        rec = self.make(clock=clock, status_interval=60)
        enospc = OSError(errno.ENOSPC, "No space left on device")
        with mock.patch.object(mr.os, "write", side_effect=enospc):
            rec.handle_datagram(b"m f=1\n" * 100, SRC)
            rec.handle_datagram(b"m f=1\n" * 100, SRC)
            self.assertEqual(rec.drops["write_error"], 200)
            self.assertEqual(sum("write error" in x for x in self.logs), 1)
            clock.t += 61
            rec.maybe_status()
            rec.handle_datagram(b"m f=1\n" * 100, SRC)
        self.assertEqual(sum("write error" in x for x in self.logs), 2)
        self.assertTrue(any("write_error=200" in x for x in self.logs))
        rec.close()


class F4NoSharedPort(ReceiverBase):
    def test_second_bind_fails(self):
        a = mr.open_socket("127.0.0.1", 0)
        self.addCleanup(a.close)
        self.assertEqual(a.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR), 0)
        with self.assertRaises(OSError) as cm:
            mr.open_socket("127.0.0.1", a.getsockname()[1])
        self.assertEqual(cm.exception.errno, errno.EADDRINUSE)

    def test_cli_second_listener_exits_3(self):
        a = mr.open_socket("127.0.0.1", 0)
        self.addCleanup(a.close)
        r = subprocess.run([sys.executable, "-I", SCRIPT, "listen", "--bind", "127.0.0.1",
                            "--port", str(a.getsockname()[1]), "--root", self.root,
                            "--allow", "127.0.0.1=pve-test"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("cannot bind", r.stderr)
        self.assertNotIn("Traceback", r.stderr)


class F5TornWriteRolledBack(ReceiverBase):
    def test_partial_write_truncated(self):
        rec = self.make()
        rec.handle_datagram(b"m f=1", SRC)
        real_write = os.write
        calls = {"n": 0}

        def torn(fd, data):
            calls["n"] += 1
            if calls["n"] == 1:
                return real_write(fd, bytes(data[:40]))
            raise OSError(errno.ENOSPC, "No space left on device")

        with mock.patch.object(mr.os, "write", side_effect=torn):
            rec.handle_datagram(b"m f=2", SRC)
        rec.handle_datagram(b"m f=3", SRC)
        size = os.path.getsize(self.day_file())
        self.assertEqual(rec._open["pve-test"][2], size)
        self.assertEqual(rec.total_bytes, size)
        self.assertEqual([r["fields"]["f"] for r in read_jsonl(self.day_file())], [1.0, 3.0])
        self.assertEqual(rec.drops["write_error"], 1)
        self.assertEqual(mr.summarise(self.day_file())["lines_invalid"], 0)
        rec.close()


class F6FutureDayFile(ReceiverBase):
    def test_future_file_pruned_after_past_days(self):
        nd = os.path.join(self.root, "pve-test")
        os.makedirs(nd)
        for day, size in (("2027-01-01", 1900), ("2025-12-01", 50)):     # one record is 453 bytes
            with open(os.path.join(nd, day + ".jsonl"), "wb") as fh:
                fh.write(b"x" * size)
        rec = self.make(max_day_bytes=1500, max_total_bytes=2000)
        for _ in range(3):
            rec.handle_datagram(b"m f=1", SRC)
        self.assertEqual(rec.prunes, ["pve-test/2025-12-01", "pve-test/2027-01-01"])  # past first
        self.assertTrue(any("future-dated" in x for x in self.logs))
        self.assertEqual(rec.lines_written, 3)
        self.assertEqual(rec.drops["total_cap"], 0)
        rec.close()


class F7NoRescanPerLine(ReceiverBase):
    def test_config_needs_room_for_every_host(self):
        allow = {"10.0.0.%d" % i: "h%d" % i for i in range(1, 5)}
        with self.assertRaises(ValueError):
            mr.Config(root=self.root, allow=allow, max_day_bytes=300, max_total_bytes=1000)
        mr.Config(root=self.root, allow=allow, max_day_bytes=250, max_total_bytes=1000)

    def test_one_scan_when_nothing_removable(self):
        # today's file of a host no longer on the allow-list fills the total; nothing older to remove
        od = os.path.join(self.root, "pve-old")
        os.makedirs(od)
        with open(os.path.join(od, DAY0 + ".jsonl"), "wb") as fh:
            fh.write(b"x" * 990)
        rec = self.make(max_day_bytes=500, max_total_bytes=1000)
        with mock.patch.object(rec, "_day_files", wraps=rec._day_files) as scan:
            rec.handle_datagram(b"m f=1\n" * 100, SRC)
        self.assertEqual(scan.call_count, 1)
        self.assertEqual(rec.drops["total_cap"], 100)
        self.assertEqual(sum("total cap reached" in x for x in self.logs), 1)
        rec.close()


class F8PruneClosesOpenFile(ReceiverBase):
    def test_no_descriptor_left_on_removed_file(self):
        clock = Clock(T0)
        allow = {"127.0.0.1": "a", "127.0.0.2": "b"}
        rec = self.make(clock=clock, allow=allow, max_day_bytes=2000, max_total_bytes=4000)
        for _ in range(4):
            rec.handle_datagram(SAMPLE[0].encode(), ("127.0.0.2", 9))     # b writes on day 0, goes silent
        for _ in range(2):                                    # a fills day 1, then day 2 overflows the total
            clock.t += 86400
            for _ in range(6):
                rec.handle_datagram(SAMPLE[0].encode(), ("127.0.0.1", 9))
        self.assertIn("b/" + DAY0, rec.prunes)
        self.assertNotIn("b", rec._open)
        deleted = []
        for fd in os.listdir("/proc/self/fd"):
            try:
                target = os.readlink("/proc/self/fd/" + fd)
            except OSError:
                continue
            if target.startswith(self.tmp) and target.endswith("(deleted)"):
                deleted.append(target)
        self.assertEqual(deleted, [])
        rec.close()


class F9RootSwapCannotRedirect(ReceiverBase):
    def test_rename_and_symlink_swap(self):
        rec = self.make(max_day_bytes=10 ** 6, max_total_bytes=10 ** 7)
        rec.handle_datagram(SAMPLE[0].encode(), SRC)
        moved = self.root + ".moved"
        victim = os.path.join(self.tmp, "victim")
        os.makedirs(victim)
        precious = os.path.join(victim, "precious.txt")
        with open(precious, "w") as fh:
            fh.write("keep me")
        old_day = os.path.join(victim, "pve-test")
        os.makedirs(old_day)
        with open(os.path.join(old_day, "2025-01-01.jsonl"), "w") as fh:
            fh.write("old")
        os.rename(self.root, moved)
        os.symlink(victim, self.root)
        os.symlink(precious, os.path.join(moved, mr.STATUS_FILE + ".tmp"))       # planted in the real root
        os.symlink(precious, os.path.join(victim, mr.STATUS_FILE + ".tmp"))      # and in the swapped path
        rec.handle_datagram(SAMPLE[0].encode(), SRC)
        rec.maybe_status(force=True)
        self.assertFalse(rec.root_path_unchanged())
        self.assertEqual(open(precious).read(), "keep me")
        self.assertEqual(sorted(os.listdir(old_day)), ["2025-01-01.jsonl"])
        self.assertEqual(len(read_jsonl(os.path.join(moved, "pve-test", DAY0 + ".jsonl"))), 2)
        st_path = os.path.join(moved, mr.STATUS_FILE)
        self.assertFalse(os.path.islink(st_path))
        self.assertFalse(json.load(open(st_path))["root_path_unchanged"])
        self.assertTrue(any("no longer names the directory" in x for x in self.logs))
        # the scan that feeds pruning sees the original directory only, never the swapped-in path
        self.assertEqual([(d, n) for d, n, _, _ in rec._day_files()], [(DAY0, "pve-test")])
        rec.close()


class F10Timestamps(ReceiverBase):
    def test_out_of_int64_refused(self):
        for ts in ("9999999999999999999", "-9999999999999999999"):
            with self.assertRaises(mr.LineError):
                mr.parse_line("m f=1 " + ts)
        mr.parse_line("m f=1 9223372036854775807")

    def test_skew_flagged_and_left_out_of_series(self):
        rec = self.make()
        far = "99999999999"                                    # seconds, year 5138
        rec.handle_datagram(("m f=1 %s\nm f=2 %s\nm f=3" % (far, T0_NS)).encode(), SRC)
        recs = read_jsonl(self.day_file())
        self.assertEqual([r["time_check"] for r in recs], ["outside_window", "ok", "ok"])
        self.assertEqual(recs[2]["time_skew_s"], 0.0)
        self.assertEqual(rec.flags["time_outside_window"], 1)
        self.assertEqual(rec.lines_written, 3)                  # flagged, not dropped
        rec.close()
        res = mr.summarise(self.day_file())
        self.assertEqual(res["lines_time_outside_window"], 1)
        s = res["measurements"][0]
        self.assertEqual([p["value"] for p in s["points"]], [2.0, 3.0])
        self.assertEqual(s["points_left_out_time_outside_window"], 1)


class F11ParserStrictness(unittest.TestCase):
    def test_refused(self):
        for line in ("m,host=a,host=b f=1", "m f=1,f=2", 'm,t="a b" f=1 1', "m\x1b[31m f=1",
                     "m,t=a\x00 f=1", 'm s="a\x07b"', "m\x9b f=1", "m f=1\x7f"):
            with self.assertRaises(mr.LineError, msg=repr(line)):
                mr.parse_line(line)

    def test_still_accepted(self):
        m, tags, fields, ts = mr.parse_line('m,t=a\\ b s="x y=z",f=1i 1')
        self.assertEqual((m, tags, fields, ts), ("m", {"t": "a b"}, {"s": "x y=z", "f": 1}, "1"))
        m, tags, fields, ts = mr.parse_line('my\\ meas,t=\\"q f="a\\"b"')
        self.assertEqual((m, tags, fields), ("my meas", {"t": '\\"q'}, {"f": 'a"b'}))


class F12UnitAndExitCodes(ReceiverBase):
    def test_unit_file(self):
        text = open(UNIT, encoding="utf-8").read()
        body = "\n".join(x for x in text.splitlines() if not x.startswith("#"))
        self.assertNotIn("network-online.target", body)
        self.assertIn("RestartPreventExitStatus=2", body)
        self.assertNotIn("PrivateTmp", body)
        self.assertIn("Restart=always", body)

    def test_bad_root_exits_2_without_traceback(self):
        os.makedirs(os.path.join(self.tmp, "real"))
        os.makedirs(os.path.dirname(self.root))
        os.symlink(os.path.join(self.tmp, "real"), self.root)
        r = subprocess.run([sys.executable, "-I", SCRIPT, "listen", "--bind", "127.0.0.1",
                            "--port", str(free_port()), "--root", self.root,
                            "--allow", "127.0.0.1=pve-test"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
