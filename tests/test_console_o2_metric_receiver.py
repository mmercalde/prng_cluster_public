#!/usr/bin/env python3
"""s159a: tests for observation_console/ingest/metric_receiver.py (Proxmox Metric Server push receiver).

Real UDP datagrams to a listener on 127.0.0.1. Sample lines are modelled on the Proxmox InfluxDB plugin
output (measurement per stats group, tags object=/host=/vmid=/instance=, nanosecond timestamps); they were
NOT captured from our hosts (no push is configured yet).
"""
import datetime
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INGEST = os.path.join(ROOT, "observation_console", "ingest")
SCRIPT = os.path.join(INGEST, "metric_receiver.py")
UNIT = os.path.join(INGEST, "systemd", "claude-metric-receiver.service")
sys.path.insert(0, INGEST)
import metric_receiver as mr  # noqa: E402

T0 = 1765195200.0                      # 2025-12-08T12:00:00Z
T0_NS = "1765195200000000000"
DAY0 = "2025-12-08"
SAMPLE = [
    "system,object=nodes,host=pve-zeus uptime=123456,cpu=0.0523,cpus=32,wait=0.001 " + T0_NS,
    "cpustat,object=nodes,host=pve-zeus avg1=1.2,avg5=1.1,avg15=0.9,cpu=0.05,iowait=0.001 " + T0_NS,
    "memory,object=nodes,host=pve-zeus memtotal=134000000000,memused=50000000000,memfree=84000000000 " + T0_NS,
    "nics,object=nodes,host=pve-zeus,instance=vmbr0 receive=123456789i,transmit=987654321i " + T0_NS,
    'system,object=qemu,vmid=101,host=zeus-ubuntu name="zeus-ubuntu",status="running",cpu=0.4,'
    'mem=8000000000,template=f ' + T0_NS,
]
ALLOW = {"127.0.0.1": "pve-test"}


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def check_null_rule(test, obj, path="$"):
    """Contract v1.1: bare null only as "value": null in a status block whose status is not recorded,
    with a reason."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if v is None:
                test.assertEqual(k, "value", "null at %s.%s" % (path, k))
                test.assertIn(obj.get("status"), ("not_recorded", "not_applicable", "invalid", "unverified"),
                              path)
                test.assertTrue(obj.get("reason"), path)
            else:
                check_null_rule(test, v, "%s.%s" % (path, k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            test.assertIsNotNone(v, "%s[%d]" % (path, i))
            check_null_rule(test, v, "%s[%d]" % (path, i))


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class ParserTests(unittest.TestCase):
    def test_sample_lines_parse(self):
        for line in SAMPLE:
            m, tags, fields, ts = mr.parse_line(line)
            self.assertTrue(m)
            self.assertIn("object", tags)
            self.assertTrue(fields)
            self.assertEqual(ts, T0_NS)
        m, tags, fields, ts = mr.parse_line(SAMPLE[4])
        self.assertEqual(tags, {"host": "zeus-ubuntu", "object": "qemu", "vmid": "101"})
        self.assertEqual(fields["name"], "zeus-ubuntu")
        self.assertIs(fields["template"], False)
        self.assertEqual(mr.parse_line(SAMPLE[3])[2]["receive"], 123456789)

    def test_escapes_and_types(self):
        line = (r'my\ meas\,x,tag\ k=v\,1\=2 s="a \"q\" b, c=d \\ e",i=-5i,u=7u,b=TRUE,f=-1.5e3,g=.5 '
                "1700000000")
        m, tags, fields, ts = mr.parse_line(line)
        self.assertEqual(m, "my meas,x")
        self.assertEqual(tags, {"tag k": "v,1=2"})
        self.assertEqual(fields["s"], 'a "q" b, c=d \\ e')
        self.assertEqual((fields["i"], fields["u"], fields["b"], fields["f"], fields["g"]),
                         (-5, 7, True, -1500.0, 0.5))
        self.assertEqual(mr.timestamp_to_seconds(ts), (1700000000.0, "s"))
        self.assertEqual(mr.timestamp_to_seconds(T0_NS), (T0, "ns"))
        self.assertEqual(mr.timestamp_to_seconds("1765195200000"), (T0, "ms"))
        self.assertEqual(mr.parse_line("m v=1")[3], "")

    def test_malformed_rejected(self):
        bad = ["", "   ", " m v=1", "m", "m ", "m  v=1", "m v=1  1", "m v=nan", "m v=inf", "m v=1e999",
               "m v=", "m =1", "m v=1,", 'm v="open', 'm v="a"b"', "m v=1 12a", "m v=1 1 2",
               ",t=1 v=1", "m,t= v=1", "m,=v v=1", "m,t v=1", "m v=99999999999999999999i",
               "m v=18446744073709551616u", "m v=abc", "m v=1 99999999999999999999",
               "m v=__import__('os')", "m v=1;rm"]
        for line in bad:
            with self.assertRaises(mr.LineError, msg=repr(line)):
                mr.parse_line(line)


class ReceiverBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="s159a_")
        self.root = os.path.join(self.tmp, "live", "proxmox")
        self.logs = []

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make(self, clock=None, **kw):
        cfg = mr.Config(root=self.root, allow=kw.pop("allow", ALLOW), **kw)
        return mr.Receiver(cfg, clock=clock or Clock(T0), log=self.logs.append)

    def day_file(self, node="pve-test", day=DAY0):
        return os.path.join(self.root, node, day + ".jsonl")


class SocketTests(ReceiverBase):
    """End to end over real UDP on 127.0.0.1."""

    def start(self, rec):
        self.sock = mr.open_socket("127.0.0.1", 0)
        self.port = self.sock.getsockname()[1]
        self.stop = threading.Event()
        self.th = threading.Thread(target=mr.serve, args=(rec, self.sock, self.stop), daemon=True)
        self.th.start()
        self.addCleanup(self.finish)

    def finish(self):
        self.stop.set()
        self.th.join(5)
        self.sock.close()

    def send(self, payload, src="127.0.0.1"):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind((src, 0))
        s.sendto(payload, ("127.0.0.1", self.port))
        s.close()

    def wait_for(self, rec, packets=None, drops=None, timeout=5.0):
        end = time.time() + timeout
        while time.time() < end:
            seen = rec.packets + sum(rec.drops.values())
            if packets is not None and seen >= packets:
                return
            time.sleep(0.02)
        self.fail("timed out; packets=%d drops=%s" % (rec.packets, rec.drops))

    def test_real_format_lines_written_per_host_per_day(self):
        rec = self.make()
        self.start(rec)
        payload = ("\n".join(SAMPLE) + "\n").encode()
        self.send(payload)
        self.wait_for(rec, packets=1)
        time.sleep(0.05)
        recs = read_jsonl(self.day_file())
        self.assertEqual(len(recs), len(SAMPLE))
        for line, r in zip(SAMPLE, recs):
            self.assertEqual(r["classification"], "live")
            self.assertEqual(r["format"], mr.FORMAT)
            self.assertEqual(r["source_ip"], "127.0.0.1")
            self.assertEqual(r["node"], "pve-test")
            self.assertEqual(r["line_sha256"], hashlib.sha256(line.encode()).hexdigest())
            self.assertEqual(r["timestamp_raw"], T0_NS)
            self.assertEqual(r["measured_at_s"], T0)
            self.assertEqual(r["measured_at_source"], "line_timestamp_ns")
            self.assertTrue(r["received_at"].startswith("2025-12-08T12:00:00"))
            check_null_rule(self, r)
        self.assertEqual(recs[1]["measurement"], "cpustat")
        self.assertEqual(recs[1]["fields"]["avg1"], 1.2)
        self.assertEqual(sum(rec.drops.values()), 0)

    def test_malformed_and_binary_counted_loop_survives(self):
        rec = self.make()
        self.start(rec)
        mixed = b"\n".join([SAMPLE[0].encode(), b"garbage line", b"m v=nan", b"\xff\xfe\x00bad",
                            b"# comment", b"", SAMPLE[1].encode()])
        self.send(mixed)
        self.send(os.urandom(1200))
        self.send(b"\x00" * 50)
        self.send(SAMPLE[2].encode())
        self.wait_for(rec, packets=4)
        time.sleep(0.05)
        recs = read_jsonl(self.day_file())
        self.assertEqual([r["measurement"] for r in recs], ["system", "cpustat", "memory"])
        self.assertGreaterEqual(rec.drops["malformed"], 2)
        self.assertGreaterEqual(rec.drops["decode_error"] + rec.drops["malformed"], 4)
        self.assertEqual(rec.drops["internal_error"], 0)
        self.assertTrue(self.th.is_alive())

    def test_wrong_source_ip_dropped(self):
        rec = self.make()
        self.start(rec)
        self.send(SAMPLE[0].encode(), src="127.0.0.2")
        self.wait_for(rec, packets=1)
        self.assertEqual(rec.drops["source_not_allowed"], 1)
        self.assertFalse(os.path.exists(self.day_file()))
        self.assertFalse(os.path.exists(os.path.join(self.root, "pve-test")))

    def test_oversize_packet_and_line(self):
        rec = self.make(max_packet_bytes=2000, max_line_bytes=300)
        self.start(rec)
        self.send(b"m v=1\n" * 400)                                 # 2400 bytes > packet cap
        long_line = ("m " + ",".join("f%d=1" % i for i in range(100))).encode()  # > 300 bytes
        self.send(long_line + b"\n" + SAMPLE[0].encode())
        self.wait_for(rec, packets=2)
        time.sleep(0.05)
        self.assertEqual(rec.drops["packet_too_large"], 1)
        self.assertEqual(rec.drops["line_too_long"], 1)
        self.assertEqual(len(read_jsonl(self.day_file())), 1)

    def test_flood_rate_limited(self):
        rec = self.make(max_pps=5)          # frozen clock: the bucket never refills
        self.start(rec)
        for _ in range(60):
            self.send(SAMPLE[0].encode())
        self.wait_for(rec, packets=60)
        self.assertEqual(rec.packets, 5)
        self.assertEqual(rec.drops["rate_limited"], 55)
        self.assertEqual(len(read_jsonl(self.day_file())), 5)

    def test_wrong_source_does_not_spend_tokens(self):
        rec = self.make(max_pps=3)
        self.start(rec)
        for _ in range(20):
            self.send(SAMPLE[0].encode(), src="127.0.0.2")
        self.send(SAMPLE[0].encode())
        self.wait_for(rec, packets=21)
        self.assertEqual(rec.packets, 1)
        self.assertEqual(rec.drops["rate_limited"], 0)


class StorageTests(ReceiverBase):
    def test_day_rollover_and_day_cap(self):
        clock = Clock(T0)
        rec = self.make(clock=clock, max_day_bytes=1500, max_total_bytes=10 ** 6)
        for _ in range(10):
            rec.handle_datagram(SAMPLE[0].encode(), ("127.0.0.1", 9))
        n_day0 = len(read_jsonl(self.day_file()))
        self.assertLess(n_day0, 10)
        self.assertLessEqual(os.path.getsize(self.day_file()), 1500)
        self.assertEqual(rec.drops["day_file_full"], 10 - n_day0)
        self.assertEqual(sum("day file full" in x for x in self.logs), 1)   # logged once, counted always
        clock.t = T0 + 86400
        rec.handle_datagram(SAMPLE[0].encode(), ("127.0.0.1", 9))
        self.assertEqual(len(read_jsonl(self.day_file(day="2025-12-09"))), 1)
        rec.close()

    def test_total_cap_removes_oldest_days_only_inside_root(self):
        os.makedirs(os.path.join(self.root, "pve-test"))
        os.makedirs(os.path.join(self.root, "pve-other"))
        old = {("pve-test", "2025-12-01"): 4000, ("pve-other", "2025-12-02"): 4000,
               ("pve-test", "2025-12-05"): 4000}
        for (node, day), size in old.items():
            with open(os.path.join(self.root, node, day + ".jsonl"), "wb") as fh:
                fh.write(b"x" * size)
        keep = [os.path.join(self.root, "pve-test", "notes.txt"),            # not a day file
                os.path.join(self.root, "_receiver_status.json"),
                os.path.join(self.tmp, "live", "outside-2025-11-01.jsonl")]  # outside the root
        for p in keep:
            with open(p, "wb") as fh:
                fh.write(b"y" * 5000)
        outside_dir = os.path.join(self.tmp, "elsewhere")
        os.makedirs(outside_dir)
        victim = os.path.join(outside_dir, "2025-11-01.jsonl")
        with open(victim, "wb") as fh:
            fh.write(b"z" * 5000)
        os.symlink(outside_dir, os.path.join(self.root, "pve-link"))           # symlinked node folder
        os.symlink(victim, os.path.join(self.root, "pve-test", "2025-11-02.jsonl"))  # symlinked day file
        rec = self.make(max_day_bytes=4000, max_total_bytes=12500)
        self.assertEqual(rec.total_bytes, 12000)
        for _ in range(4):
            rec.handle_datagram(SAMPLE[0].encode(), ("127.0.0.1", 9))
        self.assertFalse(os.path.exists(os.path.join(self.root, "pve-test", "2025-12-01.jsonl")))
        # one removal brings the total under 90% of the cap; the next-oldest days stay
        self.assertTrue(os.path.exists(os.path.join(self.root, "pve-other", "2025-12-02.jsonl")))
        self.assertTrue(os.path.exists(os.path.join(self.root, "pve-test", "2025-12-05.jsonl")))
        self.assertEqual(rec.prunes, ["pve-test/2025-12-01"])
        for p in keep + [victim]:
            self.assertTrue(os.path.exists(p), p)
        self.assertTrue(os.path.islink(os.path.join(self.root, "pve-test", "2025-11-02.jsonl")))
        self.assertEqual(len(read_jsonl(self.day_file())), 4)
        self.assertEqual(rec.drops["total_cap"], 0)
        rec.close()

    def test_total_cap_drops_when_only_today_remains(self):
        rec = self.make(max_day_bytes=900, max_total_bytes=1000)
        for _ in range(10):
            rec.handle_datagram(SAMPLE[0].encode(), ("127.0.0.1", 9))
        self.assertLessEqual(os.path.getsize(self.day_file()), 900)
        self.assertGreater(rec.drops["day_file_full"] + rec.drops["total_cap"], 0)
        rec.close()

    def test_internal_error_never_raises(self):
        rec = self.make()
        rec.handle_datagram(None, ("127.0.0.1", 9))
        rec.handle_datagram(12345, None)
        self.assertEqual(rec.drops["internal_error"] + rec.drops["source_not_allowed"], 2)

    def test_status_file(self):
        rec = self.make()
        rec.handle_datagram(b"m v=1", ("127.0.0.2", 9))
        rec.maybe_status(force=True)
        st = json.load(open(os.path.join(self.root, mr.STATUS_FILE)))
        self.assertEqual(st["drops"]["source_not_allowed"], 1)
        self.assertEqual(st["classification"], "live")
        self.assertTrue(any("source_not_allowed=1" in x for x in self.logs))

    def test_config_rejects_bad_values(self):
        for kw in ({"allow": {"1.2.3.4": "../x"}}, {"max_pps": 0}, {"max_line_bytes": -1},
                   {"max_day_bytes": 10, "max_total_bytes": 5}):
            with self.assertRaises(ValueError):
                mr.Config(root=self.root, **kw)

    def test_root_symlink_refused(self):
        os.makedirs(os.path.join(self.tmp, "real"))
        os.makedirs(os.path.dirname(self.root))
        os.symlink(os.path.join(self.tmp, "real"), self.root)
        with self.assertRaises(RuntimeError):
            self.make()


class SummariserTests(ReceiverBase):
    def fill(self):
        clock = Clock(T0)
        rec = self.make(clock=clock)
        for k in range(3):
            ts = str(int((T0 + 10 * (2 - k)) * 1e9))          # out of order on purpose
            lines = [ln.replace(T0_NS, ts) for ln in SAMPLE]
            clock.t = T0 + k
            rec.handle_datagram("\n".join(lines).encode(), ("127.0.0.1", 9))
        rec.handle_datagram(b"cpustat,object=nodes,host=pve-zeus cpu=0.7", ("127.0.0.1", 9))
        rec.close()
        with open(self.day_file(), "ab") as fh:
            fh.write(b"{not json\n" + json.dumps({"classification": "historical"}).encode() + b"\n")
        return self.day_file()

    def test_series_shape_and_contract(self):
        path = self.fill()
        res = mr.summarise(path)
        check_null_rule(self, res)
        self.assertEqual(res["schema_version"], "o2.v1")
        self.assertEqual(res["classification"], "live")
        self.assertEqual(res["lines_invalid"], 2)
        self.assertEqual(res["source_file_sha256"], hashlib.sha256(open(path, "rb").read()).hexdigest())
        by_name = {}
        for m in res["measurements"]:
            by_name.setdefault(m["name"], []).append(m)
            for key in ("name", "unit", "scope", "series_identity", "points", "status", "source"):
                self.assertIn(key, m)
            si = m["series_identity"]
            for key in ("phase", "trial", "fold", "fit_id", "checkpoint_state"):
                self.assertIn(key, si)
            steps = [p["step"] for p in m["points"]]
            self.assertEqual(steps, sorted(steps))
        cpu = by_name["cpustat.cpu"]
        self.assertEqual(len(cpu), 1)
        self.assertEqual(len(cpu[0]["points"]), 4)            # 3 with timestamps + 1 receive-time
        self.assertIn("receive_time", cpu[0]["source"])
        # node and guest system series stay separate (rule 4: never merged)
        self.assertEqual(len(by_name["system.cpu"]), 2)
        self.assertEqual({n["name"] for n in res["not_series"]},
                         {"system.name", "system.status", "system.template"})

    def test_filters_and_size_cap(self):
        path = self.fill()
        res = mr.summarise(path, measurement="cpustat", field="cpu")
        self.assertEqual([m["name"] for m in res["measurements"]], ["cpustat.cpu"])
        res = mr.summarise(path, measurement="system", tag_filters={"object": "qemu"})
        self.assertTrue(all(m["series_identity"]["tags"]["object"] == "qemu" for m in res["measurements"]))
        with self.assertRaises(ValueError):
            mr.summarise(path, max_bytes=500)

    def test_cli_summarise(self):
        path = self.fill()
        out = os.path.join(self.tmp, "s.json")
        r = subprocess.run([sys.executable, "-I", SCRIPT, "summarise", path, "--measurement", "memory",
                            "--out", out], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(json.load(open(out))["measurements"]), 3)
        r = subprocess.run([sys.executable, "-I", SCRIPT, "summarise", path, "--max-bytes", "10"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2)
        self.assertIn("over the 10 byte cap", r.stderr)


class CliListenTests(ReceiverBase):
    def test_listen_subprocess_receives_and_stops_on_sigterm(self):
        port = free_port()
        p = subprocess.Popen([sys.executable, "-I", SCRIPT, "listen", "--bind", "127.0.0.1",
                              "--port", str(port), "--root", self.root, "--allow", "127.0.0.1=pve-test"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            end = time.time() + 20
            day = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
            target = self.day_file(day=day)
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            while time.time() < end and not os.path.exists(target):
                s.sendto(SAMPLE[0].encode(), ("127.0.0.1", port))
                time.sleep(0.2)
            s.close()
            self.assertTrue(os.path.exists(target))
            p.send_signal(signal.SIGTERM)
            p.wait(15)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
        err = p.stderr.read()
        self.assertEqual(p.returncode, 0, err)
        self.assertIn("listening on 127.0.0.1:%d" % port, err)
        st = json.load(open(os.path.join(self.root, mr.STATUS_FILE)))
        self.assertGreaterEqual(st["lines_written"], 1)

    def test_listen_bad_option(self):
        r = subprocess.run([sys.executable, "-I", SCRIPT, "listen", "--root", self.root,
                            "--allow", "not-an-ip=x"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2)


class StaticTests(unittest.TestCase):
    def test_unit_file(self):
        text = open(UNIT, encoding="utf-8").read()
        body = "\n".join(x for x in text.splitlines() if not x.startswith("#"))
        self.assertIn("Restart=always", body)
        self.assertIn("WantedBy=default.target", body)            # user unit target
        self.assertNotIn("User=", body)
        self.assertNotIn("nohup", body)
        self.assertIn("metric_receiver.py listen", body)
        self.assertIn("--port 8089", body)
        self.assertIn("pvesh create /cluster/metrics/server/tfm-ser8 --type influxdb --influxdbproto udp",
                      text)

    def test_no_eval_exec_and_stdlib_only(self):
        import ast
        tree = ast.parse(open(SCRIPT, encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("eval", "exec", "compile",
                                                                                "__import__"):
                self.fail("forbidden call %s" % node.func.id)
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.assertIn(a.name.split(".")[0], sys.stdlib_module_names)
            if isinstance(node, ast.ImportFrom):
                self.assertIn(node.module.split(".")[0], sys.stdlib_module_names)

    def test_defaults(self):
        self.assertEqual((mr.DEFAULT_BIND, mr.DEFAULT_PORT), ("0.0.0.0", 8089))
        self.assertEqual(sorted(mr.DEFAULT_ALLOW),
                         ["192.168.3.121", "192.168.3.128", "192.168.3.155", "192.168.3.163"])
        self.assertTrue(mr.Config().root.endswith(os.path.join("tfm_observation_cache", "live", "proxmox")))


if __name__ == "__main__":
    unittest.main()
