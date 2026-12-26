#!/usr/bin/env python3
"""Tests of scraper unit U4 (daily3_scraper.py, utils/scraper_*.py). REV9 9.6 gates as REV10b
rebased them. Everything is made up: dates in 2030, pages in the made-up layouts, a fake clock, an
injected transport and a stand-in for U3. A socket call of any kind fails the test.
"""
import contextlib
import fcntl
import hashlib
import io
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import daily3_scraper as X                                      # noqa: E402
import pool_contract as PC                                      # noqa: E402
from scripts import stage_release as SR                          # noqa: E402
from utils import draw_source_decide as D                       # noqa: E402
from utils import owner_notice as ON                            # noqa: E402
from utils import scraper_config as C                           # noqa: E402
from utils import scraper_evidence as EV                        # noqa: E402
from utils import scraper_guards as G                           # noqa: E402
from utils import scraper_sources as S                          # noqa: E402

O, NET, COR, EXT = D.SOURCES
SCH = {"timezone": "America/Los_Angeles", "midday": "13:00:00", "evening": "18:30:00"}
HOSTS = {O: "official.example", NET: "net.example", COR: "corner.example", EXT: "extreme.example"}
PATHS = {O: "/api/recent", NET: "/daily-3/2030", COR: "/daily-3/2030", EXT: "/daily-3/2030"}
DAY = 86400


def M(d):
    return (f"2030-03-{d:02d}", "midday")


def E(d):
    return (f"2030-03-{d:02d}", "evening")


def at(k, plus=0):
    return D.scheduled_epoch(k, SCH) + plus


def val(k, tag=0):
    n = int(k[0][-2:]) * 2 + (k[1] == "evening")
    return (100 + n * 7 + tag * 311) % 1000


def digits(v, sep="-"):
    return sep.join(f"{v:03d}")


STORED = [M(1), E(1), M(2), E(2)]


def page(src, keys, *, tag=0, declared=None, values=None):
    """One page in the made-up layout of its site."""
    v = {k: (values or {}).get(k, val(k, tag)) for k in keys}
    keys = sorted(keys, key=D.phys)
    if src == O:
        rows = [{"date": k[0], "session": k[1], "number": 500 + i,
                 "digits": [int(c) for c in f"{v[k]:03d}"]} for i, k in enumerate(keys)]
        return json.dumps({"count": len(rows) if declared is None else declared,
                           "draws": rows}).encode()
    if src in (NET, COR):
        if src == NET:
            rows = [f"<tr><td>{k[0]}</td><td>{k[1].title()}</td><td>{digits(v[k])}</td></tr>"
                    for k in keys]
        else:
            rows = [f"<tr><td>March {int(k[0][-2:])}, 2030</td><td>{digits(v[k], ' ')}</td></tr>"
                    for k in keys]
    else:
        by = {}
        for k in keys:
            by.setdefault(k[0], {})[k[1]] = digits(v[k])
        rows = [f"<tr><td>{d[8:]}.{d[5:7]}.{d[:4]}</td><td>{x.get('midday', '')}</td>"
                f"<td>{x.get('evening', '')}</td><td>7</td></tr>" for d, x in by.items()]
    n = len(rows) if declared is None else declared
    return (f'<html><table data-rows="{n}"><tr><th>h</th></tr>{"".join(rows)}</table>').encode()


class Clock:
    def __init__(self, t):
        self.t = t
        self.slept = []
        self.on_sleep = None

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s
        if self.on_sleep:
            self.on_sleep(self)


class Transport:
    """The injected transport. `pages[(host, path)]`: bytes, a failure code, or a callable."""

    def __init__(self, clock, pages, step=1, trace=None):
        self.clock, self.pages, self.step = clock, pages, step
        self.asked, self.opened, self.trace = [], [], trace

    def open_run(self, limits, allowed, waits=None):
        self.opened.append((limits, allowed))
        self.run_allowed = set(allowed)
        return self

    def fetch(self, host, path):
        assert (host, path) in self.run_allowed
        self.clock.t += self.step
        if self.trace:
            self.trace("request")
        self.asked.append((host, path))
        x = self.pages[(host, path)]
        if callable(x):
            x = x(self.clock.t)
        if isinstance(x, S.FetchOutcome):
            return x
        if isinstance(x, str):
            return S.FetchOutcome(False, self.clock.t, None, x)
        return S.FetchOutcome(True, self.clock.t, x, None)

    def records(self):
        return [{"host": h, "path": p, "status": 200, "time": self.clock.t, "bytes": 1,
                 "location": "MUST-NOT-SHOW"} for h, p in self.asked]


def publish(root, rows, *, candidate=False, predecessor=None, t=None):
    body = json.dumps(rows, separators=(",", ":")).encode()
    sha = hashlib.sha256(body).hexdigest()
    stamp = PC.parse_utc(G.utc_text(at(E(2), 60) if t is None else t))
    vid = f"daily3-{stamp.strftime('%Y%m%dT%H%M%S%f')}Z-{sha[:12]}"
    (root / (vid + ".json")).write_bytes(body)
    ends = [{"date": r["date"], "session": r["session"]} for r in (rows[0], rows[-1])]
    man = {"manifest_schema_version": 1, "version_id": vid, "filename": vid + ".json",
           "sha256": sha, "size_bytes": len(body), "record_count": len(rows),
           "first_draw": ends[0], "last_draw": ends[1],
           "published_utc": stamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
           "dataset_lineage_id": "daily3-combined-L001", "predecessor_sha256": predecessor,
           "notes": {}}
    (root / ("daily3_candidate.json" if candidate else "daily3_current.json")).write_text(
        json.dumps(man))
    return vid, sha


class Stager:
    """A stand-in for U3: looks for an image again, then writes a version and the pointer."""

    def __init__(self, clock, before=None, status=None):
        self.clock, self.calls, self.before, self.status = clock, [], before, status

    def stage(self, req):
        self.calls.append(req)
        if self.before:
            self.before(req)
        if self.status:
            return X.StageResult(self.status)
        if req.image_look() != G.CLEAR:
            return X.StageResult("WAITS")
        root = Path(req.root)
        cur = json.loads((root / "daily3_current.json").read_text())
        rows = json.loads((root / cur["filename"]).read_text()) + list(req.rows)
        vid, _ = publish(root, rows, candidate=True, predecessor=cur["sha256"], t=self.clock.t)
        return X.StageResult("STAGED", vid)


class NoNet(AssertionError):
    pass


class Base(unittest.TestCase):
    def setUp(self):
        def trip(*a, **k):
            raise NoNet("socket call")
        for name in ("socket", "create_connection", "getaddrinfo"):
            p = mock.patch.object(socket, name, trip)
            p.start()
            self.addCleanup(p.stop)
        self.root = Path(tempfile.mkdtemp(prefix="u4test_"))
        self.addCleanup(self._remove)
        rows = [{"date": k[0], "session": k[1], "draw": val(k)} for k in sorted(STORED)]
        self.vid, self.sha = publish(self.root, rows)
        self.cfg = self.config()
        self.clock = Clock(at(E(4), 1800))
        self.pages = {}
        self.set_pages([M(3), E(3), M(4), E(4)])
        self.out = io.StringIO()
        self.stager = Stager(self.clock)

    def _remove(self):
        for p in self.root.rglob("*"):
            if p.is_dir() and not p.is_symlink():
                p.chmod(0o700)
        shutil.rmtree(self.root)

    def config(self, **top):
        o = json.loads((ROOT / "configs/scraper_6p2.json").read_text())
        o["stage_image_look_seconds"] = 60
        o["limits"].update(run_request_cap=20, host_request_cap=10, timeout_seconds=10,
                           max_page_bytes=10**6, request_deadline_seconds=30, user_agent="made-up")
        for s in D.SOURCES:
            o["sources"][s].update(host=HOSTS[s], pages=[{
                "path": PATHS[s], "from": None if s == O else "2030-01-01",
                "to": None, "session": None}])
        o["sources"][COR]["pages"] = [
            {"path": PATHS[COR] + "/" + x, "from": "2030-01-01", "to": None, "session": x}
            for x in D.SESSIONS]
        o.update(top)
        return o

    def set_pages(self, keys, src=None, **kw):
        every = STORED + list(keys)
        for s in [src] if src else D.SOURCES:
            if s == COR:
                for x in D.SESSIONS:
                    self.pages[(HOSTS[s], PATHS[s] + "/" + x)] = page(
                        s, [k for k in every if k[1] == x], **kw)
            else:
                self.pages[(HOSTS[s], PATHS[s])] = page(s, every, **kw)

    def fail(self, src=None, code="TIMEOUT", msg=None):
        if src is None or src not in D.SOURCES:
            return super().fail(src if msg is None else msg)
        for h, p in list(self.pages):
            if h == HOSTS[src]:
                self.pages[(h, p)] = code

    def run_it(self, *args, transport=None, cfg=None, stager=0, trace=None):
        (self.root / "configs").mkdir(exist_ok=True)
        (self.root / "configs/scraper_6p2.json").write_text(json.dumps(cfg or self.cfg))
        self.tr = transport or Transport(self.clock, self.pages, trace=trace)
        env = X.Env(now=self.clock, sleep=self.clock.sleep, transport=self.tr,
                    stager=self.stager if stager == 0 else stager, out=self.out)
        return X.main(["--root", str(self.root), *args], env)

    def stage(self, **kw):
        return self.run_it("--stage", **kw)

    def release(self):
        c = self.root / "daily3_candidate.json"
        shutil.copy(c, self.root / "daily3_current.json")

    def notices(self, code=None, dry=False):
        p = self.root / ("data/dataset_staging/dry_runs" if dry else "predictions") / \
            "owner_notices.jsonl"
        got = [n.to_dict() for n in ON.read_owner_notices(p)]
        return [n for n in got if code is None or n["code"] == code]

    def runs(self, dry=False):
        d = self.root / "data/dataset_staging" / ("dry_runs/runs" if dry else "runs")
        return sorted(d.glob("*")) if d.exists() else []

    def report(self, name="stage_report", dry=False):
        return json.loads((self.runs(dry)[-1] / (name + ".json")).read_text())

    def known(self):
        p = self.root / X.KNOWN_REL
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def known_keys(self):
        return {(o["date"], o["session"]): o["known_utc"] for o in self.known() if "date" in o}

    def files(self):
        return {str(p.relative_to(self.root)): p.read_bytes()
                for p in self.root.rglob("*") if p.is_file() and not p.name.endswith(".lock")}

    def staged(self):
        return [(r["date"], r["session"]) for c in self.stager.calls[-1:] for r in c.rows]


class TestOldPathAndDryRun(Base):
    def test_destructive_path_gone(self):               # G-DESTRUCTIVE-PATH-GONE
        old = self.root / "daily3.json"
        old.write_text("[1]")
        for args in (["--json"], ["--recent"], ["--json", "--recent", "--stage"]):
            self.assertEqual(self.run_it(*args), X.EXIT_REFUSED)
            self.assertEqual(self.tr.asked, [])
        self.assertIn("OLD_OPTION_REFUSED", self.out.getvalue())
        self.assertEqual(self.run_it(), 0)
        self.assertEqual(self.stage(), 0)
        self.assertEqual(old.read_text(), "[1]")

    def test_plan_only_until_limits_are_set(self):      # G-NO-NETWORK-TRIPS; REV9 15.1
        for k in C.UNSET_LIMITS + ("user_agent",):
            with self.subTest(k):
                cfg = self.config()
                cfg["limits"][k] = None
                before = self.files()
                self.assertEqual(self.run_it(cfg=cfg), 0)
                self.assertEqual((self.tr.asked, self.tr.opened), ([], []))
                self.assertEqual(self.stage(cfg=cfg), X.EXIT_REFUSED)
                self.assertEqual(self.tr.asked, [])
                after = self.files()
                after.pop("configs/scraper_6p2.json")
                before.pop("configs/scraper_6p2.json", None)
                self.assertEqual(before, after)
        self.assertIn("PLAN_ONLY: 5 page(s)", self.out.getvalue())

    def test_shipped_config_fetches_nothing(self):
        cfg = json.loads((ROOT / "configs/scraper_6p2.json").read_text())
        self.assertEqual(self.run_it(cfg=cfg), 0)
        self.assertEqual(self.stage(cfg=cfg), X.EXIT_REFUSED)
        self.assertEqual(self.tr.opened, [])

    def test_missing_parts_refuse_before_any_request(self):
        env = X.Env(now=self.clock, out=self.out)
        (self.root / "configs").mkdir()
        (self.root / "configs/scraper_6p2.json").write_text(json.dumps(self.cfg))
        for args, code in (([], "TRANSPORT_NOT_LANDED"), (["--stage"], "TRANSPORT_NOT_LANDED")):
            self.assertEqual(X.main(["--root", str(self.root), *args], env), 2)
            self.assertIn(code, self.out.getvalue())
        self.assertEqual(self.stage(stager=None), 2)
        self.assertIn("STAGER_NOT_LANDED", self.out.getvalue())
        self.assertEqual(self.tr.asked, [])
        self.assertFalse((self.root / "predictions").exists())

    def test_socket_trips(self):
        with self.assertRaises(NoNet):
            socket.create_connection(("127.0.0.1", 9))

    def test_dry_run_moves_nothing(self):
        self.assertEqual(self.run_it(), 0)
        self.assertEqual(self.stager.calls, [])
        self.assertFalse((self.root / "daily3_candidate.json").exists())
        self.assertFalse((self.root / X.NOTICES_REL).exists())
        self.assertEqual(self.report(dry=True)["append"][-1], "2030-03-04 midday")


class TestSettings(Base):                               # G-POLITE at the caller; U4-2, U4-5
    def bad(self, cfg):
        for args in ([], ["--stage"]):
            self.assertEqual(self.run_it(*args, cfg=cfg), X.EXIT_REFUSED)
            self.assertEqual(self.tr.opened, [])
        self.assertFalse((self.root / "data").exists())

    def test_each_missing_or_broken_value_refuses(self):
        for k in list(self.cfg):
            with self.subTest(missing=k):
                cfg = self.config()
                del cfg[k]
                self.bad(cfg)
        for k in C.WAITS + ("stage_image_wait_notice_seconds",):
            for v in (None, 0, -1, "86400", 86400.0, True):
                with self.subTest(k, v=v):
                    self.bad(self.config(**{k: v}))
        for k in C.UNSET_LIMITS + C.RULED_LIMITS + tuple(C.RULED_WAITS):
            for v in ("1", 0.5, -1, True):
                with self.subTest(k, v=v):
                    cfg = self.config()
                    cfg["limits"][k] = v
                    self.bad(cfg)
        for v in ("", " ", 1, True, ["a"]):
            with self.subTest("user_agent", v=v):
                cfg = self.config()
                cfg["limits"]["user_agent"] = v
                self.bad(cfg)
        for k in self.cfg["limits"]:
            with self.subTest(missing=k):
                cfg = self.config()
                del cfg["limits"][k]
                self.bad(cfg)
        self.bad(self.config(extra=1))

    def test_every_bad_name_is_told(self):
        def told(change):
            cfg = self.config()
            change(cfg)
            self.bad(cfg)
            line = self.out.getvalue().splitlines()[-1]
            return line.removeprefix("[scraper] CONFIG_REFUSED: ").split(", ")

        def older(c):                          # a file from before the transport, and one bad value
            for k in (*C.RULED_WAITS, "user_agent"):
                del c["limits"][k]
            c["limits"]["min_gap_seconds"] = 1

        def misspelt(c):
            c["limits"]["user_agnet"] = c["limits"].pop("user_agent")
            c["limits"]["max_page_bytes"] = "1"

        def unknown(c):
            c["limits"]["extra"] = c["limits"]["731 x"] = 1

        def everywhere(c):
            del c["stall_notice_seconds"], c["sources"][NET]["host"], c["sources"][O]["pages"][0]["to"]
            c["more"] = c["sources"][COR]["pages"][0]["x"] = 1
            c["limits"]["max_retries"] = 3

        self.assertEqual(told(older), sorted(
            ["limits.min_gap_seconds", "missing:limits.user_agent", *("missing:limits." + k for k in C.RULED_WAITS)]))
        self.assertEqual(told(misspelt), ["limits.max_page_bytes", "missing:limits.user_agent", "unknown:limits.user_agnet"])
        self.assertEqual(told(unknown), ["unknown:limits.?", "unknown:limits.extra"])
        self.assertEqual(told(everywhere), [
            "STALL_NOTICE_SECONDS_MISSING", "limits.max_retries", f"missing:sources.{NET}.host",
            f"missing:sources.{O}.pages[0].to", "missing:stall_notice_seconds", "unknown:more",
            f"unknown:sources.{COR}.pages[0].x"])
        self.assertEqual(told(lambda c: c.pop("limits")), ["missing:limits"])
        self.assertEqual(told(lambda c: c.update(limits=[])), ["limits"])

    def test_ruled_limits_cannot_be_loosened(self):
        for k, v in (("min_gap_seconds", 4), ("max_retries", 3), ("requests_at_once_per_host", 2),
                     ("backoff_start_seconds", 4), ("backoff_start_seconds", 61),
                     ("backoff_ceiling_seconds", 61), ("backoff_ceiling_seconds", 4),
                     ("backoff_ceiling_seconds", 9), ("backoff_start_seconds", 31),
                     ("retry_after_limit_seconds", 121), ("crawl_delay_limit_seconds", 61),
                     ("crawl_delay_limit_seconds", None)):
            cfg = self.config()
            cfg["limits"][k] = v
            self.bad(cfg)

    def test_repeated_name_and_subclass(self):
        raw = json.dumps(self.cfg)
        with self.assertRaises(C.ConfigError):
            C.parse_config(raw.replace("{", '{"schema": "x",', 1).encode())
        got = C.parse_config(raw.encode())
        self.assertTrue(all(type(getattr(got.settings, k)) is int for k in C.WAITS))

    def test_same_config_hash_in_both_records(self):
        self.assertEqual(self.stage(), 0)
        want = hashlib.sha256((self.root / "configs/scraper_6p2.json").read_bytes()).hexdigest()
        self.assertEqual(self.report()["config_sha256"], want)
        self.assertEqual(self.report("step_record")["inputs"]["configs/scraper_6p2.json"], want)

    def test_transport_gets_the_limits_and_exact_addresses(self):
        self.assertEqual(self.stage(), 0)
        limits, allowed = self.tr.opened[0]
        self.assertEqual(limits, self.cfg["limits"])
        self.assertEqual(set(allowed), set(self.pages))
        # and again behind the plan, with the pages of this run
        self.assertEqual(self.tr.opened[1:], [(limits, tuple(self.tr.asked))])

    def test_step_record_names_every_file(self):
        self.stage()
        rec = self.report("step_record")["outputs"]
        folder = self.runs()[-1]
        on_disk = {p.name for p in folder.iterdir()} - {"step_record.json"}
        self.assertEqual(set(rec), on_disk)
        for n, h in rec.items():
            self.assertEqual(hashlib.sha256((folder / n).read_bytes()).hexdigest(), h)


class TestIntake(Base):
    def test_order_in_every_mode(self):                 # G-INTAKE-ALL-MODES
        for args in ([], ["--stage"]):
            with self.subTest(args):
                seen = []

                def trace(_):
                    lines = self.known()
                    seen.append("intent" if lines and "t_req" in lines[-1] else "none")

                def put(run, name, data, real=X.Run.put):
                    if name.endswith(".raw"):
                        seen.append("known" if "resolves" in self.known()[-1] else "early")
                    return real(run, name, data)
                with mock.patch.object(X.Run, "put", put):
                    self.assertEqual(self.run_it(*args, trace=trace), 0)
                n = len(self.tr.asked)
                self.assertEqual(seen, ["intent"] * n + ["known"] * n)

    def test_held_draws_have_known_lines(self):
        self.set_pages([M(3), E(3)], src=O)             # O lacks 4 March: held
        self.assertEqual(self.stage(), 0)
        self.assertIn("2030-03-04 evening", [h["key"] for h in self.report()["held"]])
        self.assertIn(E(4), self.known_keys())

    def test_failed_run_leaves_three_files(self):       # G-FAILED-RUN-WRITES
        self.stage(transport=Transport(self.clock, dict.fromkeys(self.pages, "TIMEOUT")))
        self.clock.t += 60
        for boom in (RuntimeError("SECRET 123"), OSError("SECRET 123"), KeyboardInterrupt()):
            with self.subTest(type(boom).__name__):
                before = self.files()
                at_request = {}

                def fault(_, boom=boom):
                    at_request.update(self.files())
                    raise boom
                pages = dict(self.pages)
                pages[list(pages)[-1]] = fault
                self.assertEqual(self.stage(transport=Transport(self.clock, pages)), 4)
                after = self.files()
                new = {n for n in after if after[n] != before.get(n)}
                # the floor log's mark (lengths and a hash of keys and times) moves in the trial,
                # which is over before the first request
                mark = "data/dataset_staging/marks/outcome_known.jsonl.mark.json"
                self.assertEqual(after[mark], at_request[mark])
                new.discard(mark)
                self.assertEqual({n.rsplit("/", 1)[-1] for n in new}, {
                    "outcome_known.jsonl", "request_log.jsonl", "run_report.json"})
                self.assertIn("t_req", self.known()[-1])
                self.assertNotIn("SECRET", self.out.getvalue() + str(after))
        first = [o["t_req"] for o in self.known() if "t_req" in o][1]
        self.clock.t += 3600
        self.assertEqual(self.stage(), 0)
        self.assertEqual(set(self.known_keys().values()), {first})

    def test_a_failed_page_does_not_abort(self):
        self.fail(NET)
        self.assertEqual(self.stage(), 0)
        self.assertIn("resolves", self.known()[-1])

    def test_transport_fault_times(self):
        for n, t in enumerate((float("nan"), None, True, at(M(1)), at(E(9)))):
            pages = dict(self.pages)
            pages[(HOSTS[O], PATHS[O])] = S.FetchOutcome(True, t, page(O, STORED))
            self.assertEqual(self.stage(transport=Transport(self.clock, pages)), 4)
            self.assertEqual(self.report("run_report")["code"], "TRANSPORT_FAULT")
            self.assertEqual(len(PC.open_intake_intents(self.root / X.KNOWN_REL)), n + 1)
        self.assertEqual(self.stager.calls, [])


class TestPages(Base):
    def outcome(self, src=O):
        return {p["source"]: p for p in self.report()["pages"]}[src]

    def test_official_page_fails(self):                 # G-REQUIRED-UNIT-FAIL (10b), G-O-REQUIRED
        self.fail(O)
        self.assertEqual(self.stage(), 0)               # 4 March is inside the wait
        # 3 March midday is past 24 h, 3 March evening too; 4 March waits
        self.assertEqual(self.staged(), [E(3), M(3)])
        self.assertIn(M(4), self.known_keys())

    def test_before_and_after_the_wait(self):           # G-O-LATE-WAITS, mutants 129, 132, 133
        self.fail(O)
        for t, want in ((at(E(3), DAY - 60), []), (at(E(3), DAY + 60), [E(3), M(3)])):
            self.clock.t = t
            self.stager.calls.clear()
            self.assertEqual(self.stage(), 0)
            self.assertEqual(self.staged(), want)
        self.assertEqual(self.notices(), [])

    def test_backup_fails(self):                        # G-OPTIONAL-UNIT-FAIL
        self.fail(NET)
        self.assertEqual(self.stage(), 0)
        self.assertEqual(self.staged(), [E(3), M(3), E(4), M(4)])
        self.assertEqual(self.outcome(NET)["outcome"], "failed:SOURCE_FETCH_FAILED")
        self.assertEqual(self.outcome(NET)["detail"], "TIMEOUT")

    def test_short_page(self):                          # G-SHORT-PAGE, mutant 18
        for decl in (9, 7):
            self.set_pages([M(3), E(3), M(4), E(4)], src=O, declared=decl)
            self.assertEqual(self.run_it(), 0)
            r = self.report(dry=True)
            self.assertEqual(r["pages"][0]["outcome"], "failed:PAGE_INCOMPLETE")
            self.assertIn("OFFICIAL_NOT_YET", {k["code"] for k in r["key_decisions"]})

    def test_empty_and_changed_layout(self):
        for body, why in ((page(O, []), "PAGE_INCOMPLETE"), (b"", "SOURCE_LAYOUT_CHANGED"),
                          (b"{}", "SOURCE_LAYOUT_CHANGED"), (b"\xff", "SOURCE_LAYOUT_CHANGED")):
            self.pages[(HOSTS[O], PATHS[O])] = body
            self.assertEqual(self.run_it(), 0)
            r = self.report(dry=True)
            self.assertEqual(r["pages"][0]["outcome"], "failed:" + why)
            if why == "SOURCE_LAYOUT_CHANGED":          # nothing of that page is stored
                self.assertFalse(list(self.runs(True)[-1].glob("official*")))

    def test_every_parser_fails_closed(self):
        for src, parse in S.PARSERS.items():
            good = page(src, [M(3)])
            n, rows = parse(good, "midday")
            self.assertEqual((n, [(r.date, r.session, r.value) for r in rows]),
                             (1, [(*M(3), val(M(3)))]))
            for bad in (b"<html></html>", b"[]", good.replace(b"2030", b"20x0"),
                        good.replace(b"table", b"div")):
                if bad == good:
                    continue
                with self.assertRaises(Exception):
                    parse(bad, "midday")

    def test_session_not_yet_drawn(self):               # G-FUTURE-SESSION, mutant 44
        self.clock.t = at(E(4), -3600)
        self.set_pages([M(3), E(3), M(4)])
        self.assertEqual(self.stage(), 0)
        self.assertEqual({p["outcome"] for p in self.report()["pages"]}, {"read"})
        self.assertEqual(self.staged(), [E(3), M(3)])

    def test_row_after_the_request(self):               # G-FUTURE-KEY, mutant 48
        self.clock.t = at(E(4), -3600)                  # every page shows 4 March evening
        self.assertEqual(self.stage(), 0)
        self.assertEqual([p["outcome"] for p in self.report()["pages"]],
                         ["failed:FUTURE_KEY"] * 2 + ["read"] + ["failed:FUTURE_KEY"] * 2)
        # (the third page is the midday-only one: it holds no such row)
        self.assertNotIn(E(4), self.known_keys())
        self.assertIn(M(4), self.known_keys())          # a valid sighting on a page without a vote

    def test_run_across_a_draw_time(self):              # G-REQUEST-TIME, mutant 70
        t0 = self.clock.t = at(E(4), -2)
        self.assertEqual(self.stage(transport=Transport(self.clock, self.pages, step=10)), 0)
        self.assertEqual(self.staged()[-2:], [E(4), M(4)])
        self.assertEqual(self.known_keys()[E(4)], G.utc_text(t0))

    def test_last_request_time_is_the_run_clock(self):
        got = []
        real = D.decide
        with mock.patch.object(D, "decide", lambda i: got.append(i) or real(i)):
            self.stage(transport=Transport(self.clock, self.pages, step=10))
        self.assertEqual([u.request_time for u in got[0].units],
                         [at(E(4), 1800) + 10 * (i + 1) for i in range(5)])
        self.assertEqual(got[0].now, at(E(4), 1850))

    def test_lotteryextreme_only_past_the_wait(self):
        self.clock.t = at(E(3), 600)
        self.set_pages([M(3), E(3)])
        self.run_it()
        self.assertNotIn(HOSTS[EXT], [h for h, _ in self.tr.asked])
        self.clock.t = at(E(3), DAY)
        self.run_it()
        self.assertIn(HOSTS[EXT], [h for h, _ in self.tr.asked])

    def test_nothing_due_asks_nothing(self):
        self.clock.t = at(M(3), -10)
        self.assertEqual(self.stage(), 0)
        self.assertEqual(self.tr.asked, [])
        self.assertEqual(self.known(), [])

    def test_reach_is_measured(self):                   # G-CATCHUP-BY-ENTRY (10b), mutant 162
        self.pages[(HOSTS[O], PATHS[O])] = page(O, [M(4), E(4)])
        self.assertEqual(self.stage(), 0)
        r = self.report()
        self.assertEqual(r["official_reach"], {"first_key": "2030-03-04 midday",
                                               "days": round((5.5 * 3600 + 1801) / DAY, 2)})
        # below the reach two backups are enough, at once
        self.assertEqual(self.staged(), [E(3), M(3), E(4), M(4)])
        self.assertEqual(r["backup_pairs"]["lottery_net+lotterycorner"], {"both": 4, "agree": 4})

    def test_withheld_source(self):                     # REV9 3.6 scenarios 3 and 4
        self.assertEqual(self.run_it("--withhold", O), 0)
        self.assertNotIn(HOSTS[O], [h for h, _ in self.tr.asked])
        self.assertEqual(self.report(dry=True)["pages"][0]["outcome"], "not_fetched")
        self.assertEqual(self.run_it("--stage", "--withhold", O), 2)


class TestWindow(Base):                                 # G-FETCH-WINDOW, mutant 71
    def seal(self):
        PC.append_sealed(self.root / X.LEDGER_REL, [{"record_sha256": "a" * 64}])

    def test_full_stage_closes_it(self):
        self.seal()
        self.assertEqual(self.stage(), 0)
        for released in (False, True):
            if released:
                self.release()
            n = len(self.known())
            self.clock.t = at(M(5), -1)
            self.assertEqual(self.run_it(), 2)
            self.assertEqual((self.tr.asked, len(self.known())), ([], n))
        self.assertEqual(self.stage(), 2)
        self.assertEqual(self.tr.asked, [])
        self.assertIn("FETCH_WINDOW_CLOSED", self.out.getvalue())
        self.clock.t = at(M(5), 1)
        self.set_pages([M(3), E(3), M(4), E(4), M(5)])
        self.assertEqual(self.run_it(), 0)
        self.assertTrue(self.tr.asked)

    def test_partial_stage_leaves_it_open(self):
        self.seal()
        self.set_pages([M(3), E(3)])
        self.assertEqual(self.stage(), 0)
        self.assertEqual(self.staged(), [E(3), M(3)])
        self.assertEqual(self.run_it(), 0)
        self.assertTrue(self.tr.asked)

    def test_open_while_the_backlog_is(self):
        self.assertEqual(self.stage(), 0)
        self.assertEqual(self.run_it(), 0)
        self.assertTrue(self.tr.asked)

    def test_closed_between_check_and_request(self):
        self.seal()
        real, n = X.read_authority, []

        def later(root):                                # a full stage lands behind the first check
            n.append(1)
            if len(n) == 2:
                rows = [{"date": k[0], "session": k[1], "draw": 1}
                        for k in sorted(STORED + [M(3), E(3), M(4), E(4)])]
                publish(self.root, rows, candidate=True, predecessor=self.sha, t=self.clock.t)
            return real(root)
        with mock.patch.object(X, "read_authority", later):
            self.assertEqual(self.run_it(), 2)
        self.assertEqual(self.tr.asked, [])
        self.assertEqual(PC.open_intake_intents(self.root / X.KNOWN_REL), [])

    def test_waiting_candidate(self):
        self.assertEqual(self.stage(), 0)
        self.clock.t += DAY
        self.assertEqual(self.stage(), X.EXIT_WAIT)
        self.assertEqual(self.tr.asked, [])

    def test_latest_due(self):
        for t, k in ((at(E(4)), E(4)), (at(E(4), -1), M(4)), (at(M(4), -1), E(3))):
            self.assertEqual(G.latest_due(t, SCH), k)


class TestRowsAndNotices(Base):
    def test_rows_do_not_depend_on_order(self):
        self.assertEqual(self.stage(), 0)
        rows = self.stager.calls[0].rows
        self.assertEqual([r["draw"] for r in rows], [val(k) for k in (E(3), M(3), E(4), M(4))])
        cfg = C.parse_config(json.dumps(self.cfg).encode())
        plan = S.make_plan(cfg, E(2), self.clock.t)

        def result(order):
            got = [S.read_page(pl, S.FetchOutcome(True, self.clock.t, self.pages[
                (pl.page.host, pl.page.path)]), E(2), SCH) for pl in order]
            dec = D.decide(D.DecisionInput(
                units=tuple(f.unit for f in got), published={k: val(k) for k in STORED},
                settings=cfg.settings, now=self.clock.t, last_added_at=0, first_run_at=0))
            return EV.bind_rows(dec, got), dec, got
        a, dec, got = result(plan)
        self.assertEqual(a, result(plan[::-1])[0])
        s = got[0].unit.sightings[-1]
        two = D.Sighting(s.source, s.date, s.session, (s.value + 1) % 1000)
        unit = D.SourceUnit(**{**got[0].unit.__dict__,
                               "sightings": got[0].unit.sightings + (two,)})
        got[0] = S.FetchedPage(got[0].page, unit, None)
        with self.assertRaises(EV.EvidenceError):
            EV.bind_rows(dec, got)

    def test_stored_record_that_ends_on_a_midday(self):
        """REV9 4.5: the last stored date has its midday only; the evening opens a new lineage."""
        rows = [{"date": k[0], "session": k[1], "draw": val(k)} for k in (M(1), E(1), M(2))]
        publish(self.root, rows)
        for n, stored_evening in enumerate((True, False)):
            with self.subTest(shown=stored_evening):
                (self.root / "daily3_candidate.json").unlink(missing_ok=True)
                self.stager.calls.clear()
                for s in D.SOURCES:
                    keys = STORED + [M(3), E(3), M(4), E(4)]
                    if not stored_evening:
                        keys.remove(E(2))
                    if s == COR:
                        for x in D.SESSIONS:
                            self.pages[(HOSTS[s], PATHS[s] + "/" + x)] = page(
                                s, [k for k in keys if k[1] == x])
                    else:
                        self.pages[(HOSTS[s], PATHS[s])] = page(s, keys)
                self.clock.t = at(E(4), 7 * DAY + 60 + n * 3600)
                self.assertEqual(self.stage(), 0)
                req = self.stager.calls[0]
                self.assertEqual(E(2) in self.staged(), stored_evening)
                self.assertEqual(req.new_lineage, E(2) if stored_evening else None)
                self.assertEqual(self.report()["new_lineage"],
                                 "2030-03-02 evening" if stored_evening else None)
                self.assertEqual({(r["date"], r["session"]): r["draw"] for r in req.rows},
                                 {k: val(k) for k in self.staged()})

    def test_binding_error_stages_nothing(self):
        with mock.patch.object(EV, "bind_rows", side_effect=EV.EvidenceError("ROW_BINDING_CONFLICT")):
            self.assertEqual(self.stage(), 4)
        self.assertEqual(self.stager.calls, [])

    def test_the_winner_is_the_official_site(self):     # G-O-DISAGREE-STOPS (10b)
        self.set_pages([M(3), E(3), M(4), E(4)], src=NET, tag=1)
        self.pages[(HOSTS[NET], PATHS[NET])] = page(NET, STORED + [M(3), E(3), M(4), E(4)],
                                                    values={M(3): 999})
        self.assertEqual(self.stage(), 0)
        self.assertEqual({(r["date"], r["session"]): r["draw"] for r in self.stager.calls[0].rows}[
            M(3)], val(M(3)))
        n = self.notices("BACKUP_DIFFERS")
        self.assertEqual([(x["target"]["date"], x["sources"][NET]) for x in n],
                         [("2030-03-03", "differs")])
        self.check_record(n[0]["record"])

    def check_record(self, rel):                        # G-DISAGREE-RECORD-KEPT
        p = self.root / rel
        self.assertEqual(p.stat().st_mode & 0o777, 0o600)
        self.assertEqual(p.parent.stat().st_mode & 0o777, 0o700)
        lines = [json.loads(x) for x in p.read_text().splitlines()]
        self.assertEqual({x["source"] for x in lines}, set(D.SOURCES))
        by = {x["source"]: x for x in lines}
        self.assertEqual((by[NET]["shown"]["value"], by[O]["shown"]["value"]), (999, val(M(3))))
        self.assertTrue(all("address" in by[s] and "fetched_utc" in by[s] for s in (O, NET)))
        return p

    def test_record_is_kept_and_notice_is_once(self):
        self.pages[(HOSTS[NET], PATHS[NET])] = page(NET, STORED + [M(3)], values={M(3): 999})
        self.set_pages([M(3)], src=O)                   # held: seen again in the next run
        self.assertEqual(self.stage(), 0)
        p = self.root / self.notices("BACKUP_DIFFERS")[0]["record"]
        before = p.read_bytes()
        self.pages[(HOSTS[NET], PATHS[NET])] = page(NET, STORED + [M(3)], values={M(3): 998})
        self.clock.t += 60
        self.assertEqual(self.stage(), 0)
        self.assertEqual(len(self.notices("BACKUP_DIFFERS")), 1)
        after = p.read_bytes()                          # one line more, the old ones unchanged
        self.assertTrue(after.startswith(before))
        self.assertEqual([(x["source"], x["shown"]["value"]) for x in map(
            json.loads, after[len(before):].splitlines())], [(NET, 998)])
        self.assertEqual(self.notices("RECORD_WRITTEN"), [])

    def test_record_fails_then_is_written(self):
        self.pages[(HOSTS[NET], PATHS[NET])] = page(NET, STORED + [M(3)], values={M(3): 999})
        self.set_pages([M(3)], src=O)
        area = self.root / "data/dataset_staging"
        area.mkdir(parents=True)
        (area / "disagreements").write_text("in the way")
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertEqual(self.notices("BACKUP_DIFFERS")[0]["record"], "NOT_WRITTEN")
        (area / "disagreements").unlink()
        self.clock.t += 60
        for _ in range(2):
            self.assertEqual(self.stage(), 0)
        self.assertEqual(len(self.notices("BACKUP_DIFFERS")), 1)
        self.check_record(self.notices("RECORD_WRITTEN")[0]["record"])
        self.assertEqual(len(self.notices("RECORD_WRITTEN")), 1)

    def test_record_failure_does_not_hold_the_draw(self):
        self.pages[(HOSTS[NET], PATHS[NET])] = page(
            NET, STORED + [M(3), E(3), M(4), E(4)], values={M(3): 999})
        (self.root / "data/dataset_staging").mkdir(parents=True)
        (self.root / "data/dataset_staging/disagreements").write_text("in the way")
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertEqual(len(self.staged()), 4)

    def test_record_folder_that_leads_out(self):
        out = self.root / "elsewhere"
        out.mkdir()
        (self.root / "data/dataset_staging").mkdir(parents=True)
        (self.root / "data/dataset_staging/disagreements").symlink_to(out)
        self.pages[(HOSTS[NET], PATHS[NET])] = page(NET, STORED + [M(3)], values={M(3): 999})
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertEqual(list(out.iterdir()), [])

    def test_nothing_added_repeats_by_period(self):
        self.set_pages([])
        t = self.clock.t = at(E(3))
        for plus, n in ((0, 0), (2 * DAY - 10, 0), (2 * DAY, 1), (2 * DAY + 60, 1), (3 * DAY, 2)):
            self.clock.t = t + plus
            self.assertEqual(self.stage(), 0)
            self.assertEqual(len(self.notices("NOTHING_ADDED")), n, plus)

    def test_slot_never_drawn_after_the_stage(self):
        keys = [M(3), E(3), E(4), M(5), E(5)]           # 4 March midday: no site shows it
        self.set_pages(keys)
        self.clock.t = at(M(4), 7 * DAY + 60)
        for s in D.SOURCES:
            self.set_pages(keys, src=s)
        self.stager.status = "REFUSED"
        self.assertEqual(self.stage(), 2)
        self.assertEqual(self.notices("SLOT_NEVER_DRAWN"), [])
        self.stager.status = None
        real = X.Run.after_stage

        def crash(run, newest):                         # stops right after the stage
            if M(3) in newest:
                raise RuntimeError
            return real(run, newest)
        with mock.patch.object(X.Run, "after_stage", crash):
            self.assertEqual(self.stage(), 4)
        self.assertEqual(self.notices("SLOT_NEVER_DRAWN"), [])
        for _ in range(2):
            self.stage()                                # the next run writes it, once
        self.assertEqual([n["target"] for n in self.notices("SLOT_NEVER_DRAWN")],
                         [{"date": "2030-03-04", "session": "midday"}])

    def test_a_refused_stage_leaves_no_false_never_drawn(self):
        self.clock.t = at(M(4), 7 * DAY + 60)
        self.set_pages([M(3), E(3), E(4)])              # 4 March midday is not shown yet
        self.stager.status = "REFUSED"
        self.assertEqual(self.stage(), 2)
        self.stager.status = None
        self.set_pages([M(3), E(3), M(4), E(4)])        # now it is, and it is staged
        self.clock.t += 60
        self.assertEqual(self.stage(), 0)
        self.assertIn(M(4), self.staged())
        self.stage()
        self.assertEqual(self.notices("SLOT_NEVER_DRAWN"), [])

    def test_an_unwritten_never_drawn_notice_is_not_lost(self):
        self.clock.t = at(M(4), 7 * DAY + 60)
        self.set_pages([M(3), E(3), E(4)])
        (self.root / X.NOTICES_REL).mkdir(parents=True)
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.release()
        self.set_pages([M(3), E(3), E(4), E(5)])        # the next stage passes a slot too
        self.clock.t = at(M(5), 7 * DAY + 60)
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        (self.root / X.NOTICES_REL).rmdir()
        self.stage()
        self.assertEqual([n["target"]["date"] for n in self.notices("SLOT_NEVER_DRAWN")],
                         ["2030-03-04", "2030-03-05"])

    def test_retired_codes_are_not_used(self):
        text = "".join((ROOT / p).read_text() for p in (
            "daily3_scraper.py", "utils/scraper_guards.py", "utils/scraper_evidence.py",
            "utils/scraper_sources.py"))
        for c in ON.RETIRED_CODES:
            self.assertNotIn(c, text)

    def test_notice_cannot_be_written(self):
        self.pages[(HOSTS[NET], PATHS[NET])] = page(
            NET, STORED + [M(3), E(3), M(4), E(4)], values={M(3): 999})
        (self.root / X.NOTICES_REL).mkdir(parents=True)
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertEqual(len(self.staged()), 4)

    def test_stage_is_checked_by_the_pointer(self):
        class Liar(Stager):
            def stage(self, req):
                return X.StageResult("STAGED", "daily3-20300305T000000000000Z-" + "a" * 12)
        self.assertEqual(self.stage(stager=Liar(self.clock)), 2)


class TestNoValue(Base):                                # G-NO-VALUE-ALL-SURFACES, G-NOTICE-NO-VALUE
    def test_marker_is_only_in_the_staging_files(self):
        mark = 987
        self.pages[(HOSTS[NET], PATHS[NET])] = page(
            NET, STORED + [M(3), E(3), M(4), E(4)], values={M(3): mark})
        self.assertEqual(self.stage(), 0)
        vid = json.loads((self.root / "daily3_candidate.json").read_text())["version_id"]
        rec = next((self.root / "data/dataset_staging/disagreements").iterdir())
        digest = hashlib.sha256(rec.read_bytes()).hexdigest()
        raw = [hashlib.sha256(b).hexdigest() for b in self.pages.values()]
        shown = {"stdout": self.out.getvalue()}
        for p in (self.root / "predictions").glob("*.jsonl"):
            shown[p.name] = p.read_text()
        for n in ("stage_report.json", "run_report.json", "request_log.jsonl"):
            shown[n] = (self.runs()[-1] / n).read_text()
        for name, text in shown.items():
            with self.subTest(name):
                bad = [w for w in [digest, vid, vid[-12:], "MUST-NOT-SHOW", *raw] if w in text]
                self.assertFalse(bad or re.search(rf'(?<![0-9T.]){mark}(?![0-9])', text),
                                 f"a hidden text is on {name}")
        self.assertIn(str(mark), rec.read_text())       # positive control
        self.assertIn("staged-", shown["stdout"])

    def test_values_in_errors_stay_hidden(self):
        class Loud(Stager):
            def stage(self, req):
                raise RuntimeError(f"SECRET {req.rows}")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(self.stage(stager=Loud(self.clock)), 2)
            self.pages[(HOSTS[O], PATHS[O])] = b'{"count": 1, "draws": [{"SECRET": 1}]}'
            self.run_it()
            self.run_it("--SECRET")
        text = self.out.getvalue() + err.getvalue()
        self.assertNotIn("SECRET", text)
        self.assertNotIn("SECRET", self.report(dry=True).__repr__())
        self.assertNotIn(str(val(M(3))), repr(self.stager) + repr(D.Sighting(O, *M(3), val(M(3)))))

    def test_requests_are_not_shown_with_values(self):
        req = X.StageRequest("r", ({"draw": 987},), "VID", "SHA", None, "", "", "", "", None)
        for w in ("987", "VID", "SHA"):
            self.assertNotIn(w, repr(req))

    def test_unlisted_address_in_the_log(self):
        got = EV.request_log([{"host": "x.example", "path": "/987", "status": 302}], [("a", "/")])
        self.assertEqual((got[0]["host"], got[0]["path"]), ("OTHER", "OTHER"))


class TestFloorLog(Base):
    """G-FLOOR-LOG-NOTICE, G-FLOOR-LOG-CHANGED, G-FLOOR-LOG-HANDLED (the scraper's part)."""

    def setUp(self):
        super().setUp()
        self.log = self.root / X.KNOWN_REL
        self.set_pages([])                              # nothing is staged: runs can repeat
        self.clock.t = at(E(3), 60)

    def first(self):
        self.assertEqual(self.stage(), 0)
        self.clock.t += 60

    def count(self, code):
        return len(self.notices(code))

    def test_cannot_open_repeats_and_ends(self):        # mutants 172-179, 182
        self.first()
        good = self.log.read_bytes()
        self.log.unlink()
        self.log.mkdir()
        t = self.clock.t
        for plus, n in ((0, 1), (5, 1), (DAY - 1, 1), (DAY, 2), (DAY + 9, 2), (4 * DAY, 3)):
            self.clock.t = t + plus
            self.assertEqual(self.stage(), 2)
            self.assertEqual((self.tr.asked, self.count("FLOOR_LOG_NOT_OPEN")), ([], n))
        last = self.notices("FLOOR_LOG_NOT_OPEN")[-1]
        self.assertEqual((last["file"], last["period"]), (X.KNOWN_REL, 4))
        self.log.rmdir()
        self.log.write_bytes(good)
        self.assertEqual(self.stage(), 0)
        self.assertTrue(self.tr.asked)
        self.assertEqual([n["reason"] for n in self.notices("RESOLVED")], ["OPENS_AGAIN"])
        self.clock.t += 2 * DAY
        self.stage()
        self.assertEqual(self.count("FLOOR_LOG_NOT_OPEN"), 3)
        self.log.chmod(0)                               # a new case: at once
        self.assertEqual(self.stage(), 2)
        self.assertEqual(self.count("FLOOR_LOG_NOT_OPEN"), 4)

    def test_repeat_follows_the_setting(self):          # mutant 174
        self.first()
        self.log.chmod(0)
        self.assertEqual(self.stage(), 2)
        self.clock.t += 100
        self.cfg["official_late_repeat_seconds"] = 100
        self.assertEqual(self.stage(), 2)
        self.assertEqual(self.count("FLOOR_LOG_NOT_OPEN"), 2)
        self.cfg["official_late_repeat_seconds"] = 1000
        for plus, n in ((999, 2), (1, 3)):
            self.clock.t += plus
            self.assertEqual(self.stage(), 2)
            self.assertEqual(self.count("FLOOR_LOG_NOT_OPEN"), n)

    def test_lock_file_and_busy(self):
        self.first()
        lock = PC.lock_path(self.log)
        with open(lock) as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            # the intake would wait for this lock without end: it must not be reached
            with mock.patch.object(PC, "outcome_known_intake", side_effect=AssertionError):
                self.assertEqual(self.stage(), X.EXIT_WAIT)
        self.assertEqual(self.notices(), [])
        lock.unlink()
        lock.mkdir()
        self.assertEqual(self.stage(), 2)
        self.assertEqual(self.notices()[0]["error_kind"], "lock")
        self.assertEqual(self.tr.asked, [])

    def test_intent_cannot_be_made_durable(self):       # WRITE_FAILED
        self.first()
        with mock.patch.object(PC, "_append_meta_line", side_effect=OSError(28, "full")):
            self.assertEqual(self.stage(), 2)
        self.assertEqual(self.tr.asked, [])
        self.assertEqual(self.notices()[0]["error_kind"], "WRITE_FAILED")
        # a trial that works does not end it
        with mock.patch.object(PC, "_append_meta_line", side_effect=OSError(28, "full")):
            self.assertEqual(self.stage(), 2)
        self.assertEqual(self.count("RESOLVED"), 0)
        self.assertEqual(self.stage(), 0)
        self.assertEqual([n["reason"] for n in self.notices("RESOLVED")], ["WRITE_DURABLE"])

    def test_not_a_case(self):
        self.first()
        with open(self.log, "ab") as f:
            f.write(b"damaged\n{torn")
        for _ in range(2):
            self.assertEqual(self.stage(), 0)
        self.assertEqual(self.notices(), [])

    def test_notice_file_cannot_be_written_either(self):
        self.first()
        self.log.chmod(0)
        (self.root / X.NOTICES_REL).mkdir()
        self.assertEqual(self.stage(), 2)
        self.assertIn("FLOOR_LOG_NOT_OPEN (NOTICE_NOT_WRITTEN)", self.out.getvalue())
        (self.root / X.NOTICES_REL).rmdir()
        self.clock.t += 5
        self.stage()
        self.assertEqual(self.count("FLOOR_LOG_NOT_OPEN"), 1)

    def losses(self):
        b = self.log.read_bytes()
        n = b.index(b"\n") + 1
        cut = b[:b.rstrip(b"\n").rindex(b"\n") + 1]
        return {"shorter": (cut, "SHORTER"), "empty": (b"", "SHORTER"), "gone": (None, "SHORTER"),
                "byte": (b"X" + b[1:], "PREFIX_CHANGED"),
                "longer": (b"X" * (n - 1) + b[n - 1:] + b"more\n", "PREFIX_CHANGED")}

    def put_log(self, b):
        if b is None:
            self.log.unlink()
        else:
            self.log.write_bytes(b)

    def test_changed(self):                             # mutants 183-188, 191
        self.first()
        whole = self.log.read_bytes()
        mark = json.loads((self.root / "data/dataset_staging/marks/outcome_known.jsonl.mark.json")
                          .read_text())
        for name, (b, why) in self.losses().items():
            for closed_before in (False, True):
                with self.subTest(name, closed_before=closed_before):
                    self.reset(whole, mark)
                    if closed_before:
                        self.log.chmod(0)
                        self.assertEqual(self.stage(), 2)
                        self.log.chmod(0o644)
                    self.put_log(b)
                    self.assertEqual(self.stage(), 0)   # the run goes on
                    self.assertTrue(self.tr.asked)
                    n = self.notices("FLOOR_LOG_CHANGED")
                    self.assertEqual([(x["reason"], x["mark_length"], x["found_length"])
                                      for x in n], [(why, len(whole), len(b or b""))])
                    self.assertEqual(self.notices("RESOLVED"), [])
                    if closed_before:
                        self.clock.t += DAY
                        self.stage()
                        self.assertTrue(self.notices("FLOOR_LOG_NOT_OPEN")[-1]["opens_but_changed"])

    def reset(self, whole, mark):
        self.log.write_bytes(whole)
        (self.root / X.NOTICES_REL).unlink(missing_ok=True)
        (self.root / "data/dataset_staging/marks/outcome_known.jsonl.mark.json").write_text(
            json.dumps(mark))

    def test_second_loss_and_mark_lost(self):           # mutants 186, 189
        self.first()
        self.put_log(self.losses()["shorter"][0])
        self.assertEqual(self.stage(), 0)
        self.clock.t += 60
        self.put_log(self.losses()["shorter"][0])
        self.assertEqual(self.stage(), 0)
        self.assertEqual(self.count("FLOOR_LOG_CHANGED"), 2)

    def test_mark_lost_uses_the_report(self):
        self.first()
        m = self.root / "data/dataset_staging/marks/outcome_known.jsonl.mark.json"
        m.unlink()
        cut = self.losses()["shorter"][0]
        self.put_log(cut)
        self.assertEqual(self.stage(), 0)
        self.assertEqual(self.count("FLOOR_LOG_CHANGED"), 1)
        # both lost: said so, and not a quiet fresh mark
        shutil.rmtree(self.root / "data/dataset_staging/runs")
        m.write_text("{")
        self.assertEqual(self.stage(), 0)
        self.assertEqual(self.report("run_report")["floor_log"]["compared"], "NOT_COMPARED")

    def test_first_mark_and_report_numbers(self):
        self.first()
        st = self.report("run_report")["floor_log"]
        b = self.log.read_bytes()
        self.assertEqual((st["mark"]["length"], st["mark"]["sha256"]),
                         (len(b), hashlib.sha256(b).hexdigest()))

    def entry(self, **kw):
        case = self.report("run_report")["floor_log"]["changed_cases"][0]["mark"]
        b = self.log.read_bytes()
        e = {"date": "2030-03-05", "file": X.KNOWN_REL, "remembered_length": case["length"],
             "remembered_sha256": case["sha256"], "accepted_length": len(b),
             "accepted_sha256": hashlib.sha256(b).hexdigest(), "reason": "seen",
             "approval_file": "a1.json"}
        ap = {k: e[k] for k in ("file", "remembered_length", "remembered_sha256",
                                "accepted_length", "accepted_sha256")}
        d = self.root / "data/dataset_staging/approvals"
        d.mkdir(exist_ok=True)
        (d / "a1.json").write_text(json.dumps({**ap, "words": "yes", **kw.pop("approval", {})}))
        e.update(kw)
        return e

    def test_handled(self):                             # G-FLOOR-LOG-HANDLED
        self.first()
        whole = self.log.read_bytes()
        cut = self.losses()["shorter"][0]
        self.put_log(cut)
        t = self.clock.t
        for plus, n in ((0, 1), (DAY - 100, 1), (DAY, 2), (DAY + 50, 2), (30 * DAY, 3)):
            self.clock.t = t + plus
            self.assertEqual(self.stage(), 0)           # the log also grows past its old length
            self.assertEqual(self.count("FLOOR_LOG_CHANGED"), n)
        grown = self.log.read_bytes()
        self.log.write_bytes(whole + grown[len(whole):])
        self.clock.t += DAY
        self.stage()                                    # the old bytes are back: it still waits
        self.assertTrue(any(n["old_bytes_back"] for n in self.notices("FLOOR_LOG_CHANGED")))
        self.assertEqual(self.count("RESOLVED"), 0)

    def test_entry_ends_one_finding(self):
        self.first()
        self.put_log(self.losses()["shorter"][0])
        self.assertEqual(self.stage(), 0)
        for kw in ({"remembered_sha256": "0" * 64}, {"accepted_sha256": "0" * 64},
                   {"accepted_sha256": "0" * 64, "approval": {"accepted_sha256": "0" * 64}},
                   {"file": "predictions/other.jsonl"}, {"approval_file": "none.json"},
                   {"approval": {"accepted_length": 1}}, {"approval": {"words": ""}}):
            with self.subTest(kw):
                self.cfg["floor_log_changes_handled"] = [self.entry(**kw)]
                self.assertEqual(self.stage(), 0)
                self.assertEqual(self.report("run_report")["floor_log"]["entry"],
                                 G.HANDLED_ENTRY_NOT_VALID)
                self.assertEqual(self.count("RESOLVED"), 0)
        good = self.cfg["floor_log_changes_handled"] = [self.entry()]
        self.assertEqual(self.stage(), 0)
        n = self.notices("RESOLVED")
        self.assertEqual([x["reason"] for x in n], ["HANDLED_BY_OWNER"])
        self.assertEqual(self.report("run_report")["floor_log"]["changed_cases"], [])
        ap = self.root / "data/dataset_staging/approvals/a1.json"
        self.assertEqual(self.report("step_record")["inputs"]["approvals"],
                         [hashlib.sha256(ap.read_bytes()).hexdigest()])
        self.clock.t += 40 * DAY
        self.assertEqual(self.stage(), 0)
        k = self.count("FLOOR_LOG_CHANGED")
        self.put_log(self.losses()["shorter"][0])       # the next cut: the old entry does not fit
        self.assertEqual(self.stage(), 0)
        self.assertEqual((self.count("FLOOR_LOG_CHANGED"), self.count("RESOLVED")), (k + 1, 1))
        self.assertEqual(self.cfg["floor_log_changes_handled"], good)

    def test_crash_between_mark_and_line(self):
        self.first()
        self.put_log(self.losses()["shorter"][0])
        self.assertEqual(self.stage(), 0)
        self.cfg["floor_log_changes_handled"] = [self.entry()]
        with mock.patch.object(ON, "append_owner_notice", side_effect=SystemError):
            self.assertEqual(self.stage(), 4)
        self.assertEqual(self.count("RESOLVED"), 0)
        for _ in range(2):
            self.stage()
        self.assertEqual(self.count("RESOLVED"), 1)

    def test_dry_run_notices_stay_in_its_folder(self):
        self.run_it()
        self.log.chmod(0)
        self.assertEqual(self.run_it(), 2)
        self.assertEqual(len(self.notices("FLOOR_LOG_NOT_OPEN", dry=True)), 1)
        self.assertEqual(self.notices(), [])


class TestSealFiles(Base):                              # G-SEAL-FILE-NOTICE, mutants 192-199
    def setUp(self):
        super().setUp()
        self.ledger = self.root / X.LEDGER_REL
        self.set_pages([])
        self.clock.t = at(E(3), 60)
        PC.append_sealed(self.ledger, [{"record_sha256": "a" * 64}])
        self.rec = PC.receipts_path(self.ledger)
        self.assertEqual(self.stage(), 0)

    def test_each_file_has_its_own_clock(self):
        codes = lambda: [(n["file"].split("/")[1], n["period"])     # noqa: E731
                         for n in self.notices("SEAL_FILE_NOT_OPEN")]
        self.rec.chmod(0)
        self.assertEqual(self.stage(), 0)               # the fetch goes on
        self.assertTrue(self.tr.asked)
        self.assertEqual(codes(), [(self.rec.name, 0)])
        self.clock.t += DAY - 100                       # a run moves the clock a few seconds
        self.ledger.chmod(0)
        self.stage()
        self.assertEqual(codes(), [(self.rec.name, 0), (self.ledger.name, 0)])
        self.clock.t += 100
        self.stage()
        self.assertEqual(codes()[-1], (self.rec.name, 1))
        self.rec.chmod(0o600)
        self.stage()
        self.assertEqual([n["resolves"]["file"] for n in self.notices("RESOLVED")],
                         ["predictions/" + self.rec.name])

    def test_repeat_follows_the_setting(self):
        self.cfg["official_late_repeat_seconds"] = 100
        self.ledger.chmod(0)
        self.stage()
        self.clock.t += 100
        self.stage()
        self.assertEqual([n["period"] for n in self.notices("SEAL_FILE_NOT_OPEN")], [0, 1])

    def test_opens_shorter_does_not_end_it(self):
        self.ledger.chmod(0)
        self.stage()
        self.ledger.chmod(0o600)
        self.ledger.write_bytes(b"")
        self.stage()
        self.assertEqual(self.notices("RESOLVED"), [])
        self.assertEqual({n["code"] for n in self.notices()}, {"SEAL_FILE_NOT_OPEN"})

    def test_not_a_case(self):
        with open(self.ledger, "ab") as f:
            f.write(b"damaged\n")
        with open(PC.lock_path(self.ledger)) as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.stage()
        self.stage()
        self.assertEqual(self.notices(), [])

    def test_lock_file_is_the_ledgers_case(self):
        lock = PC.lock_path(self.ledger)
        lock.unlink()
        lock.mkdir()
        self.stage()
        self.assertEqual([n["file"] for n in self.notices()], [X.LEDGER_REL])


class TestNoSealYet(Base):
    def test_absent_files_are_not_made(self):
        self.assertEqual(self.stage(), 0)
        self.assertEqual(self.notices(), [])
        self.assertEqual([p for p in (self.root / "predictions").iterdir()
                          if "sealed" in p.name], [])


class TestImage(Base):                                  # G-STAGE-WAITS-IMAGE
    def setUp(self):
        super().setUp()
        self.marks = self.root / "data/dataset_staging/marks"
        self.marks.mkdir(parents=True)
        self.mark = self.marks / "image_running"

    def test_waits_tells_once_and_goes_on(self):        # mutants 266-271, 284, 285, 287
        self.mark.write_text("{}")
        t0, told = self.clock.t, []

        def tick(c):
            told.append((c.t - t0, len(self.notices("STAGE_WAITS_IMAGE"))))
            self.assertEqual(self.tr.asked, [])
            if c.t - t0 > DAY:
                self.mark.unlink()
        self.clock.on_sleep = tick
        self.assertEqual(self.stage(), 0)
        self.assertTrue(self.tr.asked)
        self.assertGreater(told[-1][0], DAY)            # it waited until the mark was taken away
        self.assertEqual(max(t for t, n in told if n == 0), 1860)   # looked at 1800: none yet
        self.assertEqual(len(self.notices("STAGE_WAITS_IMAGE")), 1)
        self.assertEqual([n["reason"] for n in self.notices("RESOLVED")], ["STAGE_GOES_ON"])
        self.assertEqual(self.clock.slept[0], 60)

    def test_notice_time_is_the_setting(self):
        w = G.ImageWait(self.root, self.root / X.STAGE_LOCK_REL, self.marks,
                        self.root / X.NOTICES_REL, 1800)
        for plus, n in ((0, 0), (600, 0), (601, 1), (9999, 1)):
            w = G.ImageWait(self.root, w.lock.with_suffix(""), self.marks, w.notices, 600)
            w.waiting(1000.0 + plus)                    # a restart each time
            self.assertEqual(len(self.notices()), n)
        w.goes_on()
        w.goes_on()
        self.assertEqual(len(self.notices("RESOLVED")), 1)

    def test_cannot_tell(self):
        lock = PC.lock_path(self.root / X.STAGE_LOCK_REL)
        lock.parent.mkdir()
        for name in ("lock held", "folder", "lock file"):
            with self.subTest(name):
                hold = None
                if name == "lock held":
                    hold = open(lock, "w")
                    fcntl.flock(hold, fcntl.LOCK_EX)
                elif name == "folder":
                    self.marks.chmod(0)
                else:
                    lock.unlink()
                    lock.mkdir()
                n = len(self.clock.slept)

                def tick(c):
                    self.assertEqual(self.tr.asked, [])
                    if len(c.slept) < n + 40:
                        return
                    if hold:
                        hold.close()
                    self.marks.chmod(0o700)
                    if lock.is_dir():
                        lock.rmdir()
                self.clock.on_sleep = tick
                before = len(self.notices("STAGE_WAITS_IMAGE"))
                self.stage()
                self.assertEqual(len(self.clock.slept), n + 40)
                self.assertEqual(len(self.notices("STAGE_WAITS_IMAGE")), before + 1)
                shutil.rmtree(self.root / "data/dataset_staging/runs", ignore_errors=True)
                (self.root / "daily3_candidate.json").unlink(missing_ok=True)

    def test_no_lock_is_held_while_waiting(self):       # mutant 272
        self.mark.write_text("{}")

        def tick(c):
            for p in (self.root / X.STAGE_LOCK_REL, self.root / X.KNOWN_REL, self.root / X.LEDGER_REL,
                      self.marks / "run"):
                with open(PC.lock_path(p), "a") as f:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.mark.unlink()
        self.clock.on_sleep = tick
        self.assertEqual(self.stage(), 0)

    def test_checks_after_the_wait(self):               # mutant 273
        self.mark.write_text("{}")

        def tick(c):
            rows = json.loads((self.root / (self.vid + ".json")).read_text())
            publish(self.root, rows + [{"date": "2030-03-03", "session": "evening", "draw": 5}],
                    candidate=True, predecessor=self.sha, t=c.t)
            self.mark.unlink()
        self.clock.on_sleep = tick
        self.assertEqual(self.stage(), X.EXIT_WAIT)
        self.assertEqual(self.tr.asked, [])

    def test_image_after_the_fetch(self):               # mutant 265 is U3's; the look is handed over
        self.stager.before = lambda req: self.mark.write_text("{}")
        self.assertEqual(self.stage(), X.EXIT_WAIT)
        self.assertFalse((self.root / "daily3_candidate.json").exists())

    def test_dry_run_does_not_look(self):               # mutant 286 stays on hold
        self.mark.write_text("{}")
        self.assertEqual(self.run_it(), 0)
        self.assertEqual(self.clock.slept, [])


class TestReplay(Base):
    def rep(self, accepted=(), skipped=(), mode="dry_run"):
        return {"mode": mode, "never_drawn": list(skipped), "append": [],
                "key_decisions": [{"key": k, "code": "ACCEPTED"} for k in accepted]}

    def test_shrinking_history(self):                   # U4-1
        a, b = "2030-03-03 midday", "2030-03-04 midday"
        got = EV.accepted_then_skipped([self.rep([a]), self.rep([b], [a]), self.rep([], [a])])
        self.assertEqual((got["count"], got["keys"]), (1, [a]))
        self.assertEqual(EV.accepted_then_skipped([self.rep([a]), self.rep([a], [b])])["count"], 0)
        self.assertEqual(EV.accepted_then_skipped([self.rep([], [a]), self.rep([a])])["count"], 0)

    def test_two_dry_runs_from_end_to_end(self):
        self.pages[(HOSTS[O], PATHS[O])] = page(O, STORED + [M(3)])
        for s in (NET, COR, EXT):
            self.set_pages([], src=s)
        self.clock.t = at(M(3), 60)
        self.assertEqual(self.run_it(), 0)
        self.set_pages([E(3), M(4), E(4)])              # no page shows 3 March midday any more
        self.clock.t = at(M(3), 7 * DAY + 60)
        self.assertEqual(self.run_it(), 0)
        dirs = [str(p) for p in self.runs(dry=True)]
        self.assertEqual(self.run_it("--compare", *dirs), 0)
        self.assertIn("1 draw(s) accepted once and later passed as never drawn: 2030-03-03 midday",
                      self.out.getvalue())
        self.assertEqual(self.run_it("--compare", str(self.root)), 2)

    def test_short_skip_wait(self):                     # U4-3 and its twin U4-4
        self.cfg["never_drawn_wait_seconds"] = 7200
        self.clock.t = at(M(3), 6 * 3600)
        self.set_pages([E(3)])
        self.assertEqual(self.run_it(), 0)
        r = self.report(dry=True)
        self.assertEqual((r["append"], r["never_drawn"]),
                         (["2030-03-03 evening"], ["2030-03-03 midday"]))
        # the twin: only lotteryextreme shows the midday. Through the caller it is not even
        # asked inside the wait, so U2 is given the page here
        cfg = C.parse_config(json.dumps(self.cfg).encode())
        plan = [S.Planned(f"{p.source}-{i}", p) for i, p in enumerate(cfg.pages)]
        self.set_pages([M(3), E(3)], src=EXT)
        got = [S.read_page(pl, S.FetchOutcome(True, self.clock.t, self.pages[
            (pl.page.host, pl.page.path)]), E(2), SCH) for pl in plan]
        dec = D.decide(D.DecisionInput(
            units=tuple(f.unit for f in got), published={k: val(k) for k in STORED},
            settings=cfg.settings, now=self.clock.t, last_added_at=0, first_run_at=0))
        self.assertEqual((dec.append_stored, dec.key_decisions[M(3)].code,
                          dec.key_decisions[M(3)].sources[EXT]), ((), "OFFICIAL_NOT_YET", "not read"))


class TestFixRound1(Base):
    """The gaps G1 to G10 of the attack s715a, and the advisor's ruling on a lost notice."""
    ALL = [M(3), E(3), M(4), E(4)]

    def boom(self):
        """A run that breaks off on its last page, after it has read the others."""
        def fault(_):
            raise RuntimeError
        pages = dict(self.pages)
        pages[list(pages)[-1]] = fault
        self.assertEqual(self.stage(transport=Transport(self.clock, pages)), 4)
        return [o["t_req"] for o in self.known() if "t_req" in o][-1]

    def errors(self, dry=False):
        p = self.root / "data/dataset_staging" / ("dry_runs" if dry else "") / X.ERRORS_NAME
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    # .. G1 ..
    def test_known_since_survives_a_run_without_a_page(self):
        for name, bad in (("no page", "TIMEOUT"), ("layout", b"<html>new</html>"),
                          ("empty", None)):
            with self.subTest(name):
                first = self.boom()
                pages = {k: bad if bad else page(next(s for s in HOSTS if HOSTS[s] == k[0]), [])
                         for k in self.pages}
                for _ in range(2):
                    self.clock.t += 3600
                    self.assertEqual(self.stage(transport=Transport(self.clock, pages)), 0)
                    self.assertTrue(self.report()["known"]["older_intent_kept_open"])
                self.clock.t += 3600
                self.assertEqual(self.stage(), 0)
                self.assertEqual(set(self.known_keys().values()), {first})
                self.assertEqual(PC.open_intake_intents(self.root / X.KNOWN_REL), [])
                self.assertFalse(self.report()["known"]["older_intent_kept_open"])
                (self.root / X.KNOWN_REL).unlink()
                (self.root / "daily3_candidate.json").unlink()

    def test_a_run_without_a_page_closes_its_own_intent(self):
        """10b: a failed page does not abort the intake. Only an older intent changes that."""
        pages = dict.fromkeys(self.pages, "TIMEOUT")
        self.assertEqual(self.stage(transport=Transport(self.clock, pages)), 0)
        self.assertEqual(PC.open_intake_intents(self.root / X.KNOWN_REL), [])

    def test_known_since_survives_a_window_closed_late(self):
        first = self.boom()
        PC.append_sealed(self.root / X.LEDGER_REL, [{"record_sha256": "a" * 64}])
        with mock.patch.object(G, "window_closed", side_effect=[False, True]):
            self.assertEqual(self.stage(), 2)
        self.assertIn("FETCH_WINDOW_CLOSED", self.out.getvalue())
        self.assertEqual(self.tr.asked, [])
        self.assertEqual(self.stage(), 0)
        self.assertEqual(set(self.known_keys().values()), {first})

    # .. G2 ..
    def closed(self):
        """After a full stage: does a dry run find the window closed?"""
        self.clock.t += 60
        rc = self.run_it()
        self.assertEqual(rc == 2, self.tr.asked == [])
        return rc == 2

    def test_window_when_the_receipts_are_lost(self):
        led = self.root / X.LEDGER_REL
        rec = PC.receipts_path(led)
        PC.append_sealed(led, [{"record_sha256": "a" * 64}])
        self.assertEqual(self.stage(), 0)
        good = {p: p.read_bytes() for p in (led, rec)}

        def as_folder(p):
            p.unlink()
            p.mkdir()
        acts = {"deleted": lambda p: p.unlink(), "empty": lambda p: p.write_bytes(b""),
                "damaged": lambda p: p.write_bytes(b"xx\n"), "torn": lambda p: p.write_bytes(b"{"),
                "not a file": as_folder}
        for name, act in acts.items():
            for both in (False, True):                  # both gone: the marks still remember
                with self.subTest(name, both=both):
                    for p in (rec, led) if both else (rec,):
                        act(p)
                    self.assertTrue(self.closed())
                    for p, b in good.items():
                        if p.is_dir():
                            p.rmdir()
                        p.write_bytes(b)

    def test_window_by_one_sign_alone(self):
        self.assertEqual(self.stage(), 0)
        self.assertFalse(self.closed())                 # nothing shows a seal
        led = self.root / X.LEDGER_REL
        mark = self.root / "data/dataset_staging/marks/sealed_pools.jsonl.mark.json"
        head = (b'{"format_version":1,"created_by":"outcome-known-setup",'
                b'"created_utc":"2030-03-01T00:00:00Z"}\n')
        self.assertTrue(PC.is_setup_header(head[:-1]))
        led.write_bytes(head)
        self.assertFalse(self.closed())                 # the empty state of row B183
        for p in (led, PC.receipts_path(led), self.root / X.GRADES_REL):
            with self.subTest(p.name):
                p.write_bytes(b"{}\n")
                self.assertTrue(self.closed())
                p.unlink()
                self.assertFalse(self.closed())
                p.mkdir()                               # it cannot be read at all
                self.assertTrue(self.closed())
                p.rmdir()
        whole = json.loads(mark.read_text())
        good = {"length": 5, "lines": 1, "sha256": "a" * 64, "time_utc": G.utc_text(0)}
        for change, want in (({"mark": good}, True), ({"mark": {}}, True),
                             ({"uncompared": True}, True), ({"mark": {**good, "length": 0}}, False),
                             ({"mark": {**good, "length": len(head)}}, False)):
            with self.subTest(change):
                mark.write_text(json.dumps({**whole, **change}))
                self.assertEqual(self.closed(), want)
        mark.write_text("{")
        self.assertTrue(self.closed())

    # .. G3, and the advisor's ruling of 2026-12-23 on owner point 11 ..
    def test_owed_notice_is_written_after_the_release(self):
        nf = self.root / X.NOTICES_REL
        nf.mkdir(parents=True)
        self.set_pages(self.ALL, src=NET, tag=1)
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertEqual(len(self.staged()), 4)         # the draws go on
        got = self.errors()
        self.assertEqual([(e["error_code"], e["about"]["notice"], e["mode"]) for e in got],
                         [("NOTICE_NOT_WRITTEN", "BACKUP_DIFFERS", "stage")] * 4)
        self.assertEqual({(e["about"]["target"]["date"], e["about"]["target"]["session"])
                          for e in got}, set(self.ALL))
        self.assertEqual({e["run_id"] for e in got}, {self.runs()[-1].name})
        self.assertFalse(re.search("|".join(rf"\b{val(k, g)}\b" for k in self.ALL for g in (0, 1)),
                                   json.dumps([{**e, "run_id": "", "time_utc": ""} for e in got])))
        self.assertIn("NOTICE_NOT_WRITTEN", self.report("run_report")["problems"])
        self.release()
        (self.root / "daily3_candidate.json").unlink()
        self.clock.t += 60
        self.assertEqual(self.stage(), X.EXIT_NOTICE)   # still not possible: still owed
        nf.rmdir()
        for _ in range(2):
            self.clock.t += 60
            self.assertEqual(self.stage(), 0)
            n = self.notices("BACKUP_DIFFERS")
            self.assertEqual(sorted((x["target"]["date"], x["target"]["session"]) for x in n),
                             sorted(self.ALL))
            self.assertTrue(all((self.root / x["record"]).is_file() for x in n))
            self.assertEqual(json.loads((self.root / "data/dataset_staging/marks/notices_owed.json")
                                        .read_text()), [])

    def test_owed_notices_by_period_and_once_each(self):
        nf = self.root / X.NOTICES_REL
        nf.mkdir(parents=True)
        self.set_pages([])
        t = self.clock.t = at(E(3))
        for plus in (0, 2 * DAY, 2 * DAY + 60, 3 * DAY):
            self.clock.t = t + plus
            self.stage()
        nf.rmdir()
        self.assertEqual(self.stage(), 0)
        self.assertEqual(len(self.notices("NOTHING_ADDED")), 2)

    def test_owed_list_damaged_or_not_kept(self):
        nf = self.root / X.NOTICES_REL
        nf.mkdir(parents=True)
        owed = self.root / "data/dataset_staging/marks/notices_owed.json"
        owed.parent.mkdir(parents=True)
        owed.write_text("{")
        self.set_pages(self.ALL, src=NET, tag=1)
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertEqual(len(self.staged()), 4)
        self.assertEqual(self.errors()[0]["error_code"], "OWED_NOTICES_NOT_READ")
        self.assertTrue(owed.with_name(owed.name + ".damaged").exists())
        self.assertEqual(len(json.loads(owed.read_text())), 4)
        (self.root / "daily3_candidate.json").unlink()
        real = G.write_durable

        def full(path, data, *a):
            if Path(path) == owed:
                raise OSError(28, "full")
            return real(path, data, *a)
        owed.unlink()
        with mock.patch.object(G, "write_durable", full):
            self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertEqual(len(self.staged()), 4)
        self.assertIn("OWED_NOTICES_NOT_KEPT", {e["error_code"] for e in self.errors()})

    def test_error_log_cannot_be_written_either(self):
        (self.root / X.NOTICES_REL).mkdir(parents=True)
        log = self.root / "data/dataset_staging" / X.ERRORS_NAME
        log.mkdir(parents=True)
        self.set_pages(self.ALL, src=NET, tag=1)
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertEqual(len(self.staged()), 4)
        self.assertIn("ERROR_LOG_NOT_WRITTEN", self.out.getvalue())

    def test_every_kind_of_lost_notice_is_logged(self):
        self.set_pages([])
        self.assertEqual(self.stage(), 0)
        (self.root / X.KNOWN_REL).write_bytes(b"x\n")   # a guard's notice
        nf = self.root / X.NOTICES_REL
        nf.unlink(missing_ok=True)
        nf.mkdir()
        mark = self.root / "data/dataset_staging/marks/image_running"
        mark.write_text("{}")

        def tick(c):
            if len(c.slept) == 50:                      # the wait still runs: it is logged by now
                self.assertEqual([e["about"] for e in self.errors()],
                                 [{"notice": "STAGE_WAITS_IMAGE"}])
                mark.unlink()
        self.clock.on_sleep = tick
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertIn({"notice": "FLOOR_LOG_CHANGED", "file": X.KNOWN_REL},
                      [e["about"] for e in self.errors()])
        self.clock.t = at(M(4), 7 * DAY + 60)           # a passed slot's notice
        self.set_pages([M(3), E(3), E(4)])
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertIn({"notice": "SLOT_NEVER_DRAWN", "target": {
            "date": "2030-03-04", "session": "midday"}}, [e["about"] for e in self.errors()])

    def test_dry_run_logs_in_its_own_folder(self):
        (self.root / "data/dataset_staging/dry_runs/owner_notices.jsonl").mkdir(parents=True)
        self.set_pages(self.ALL, src=NET, tag=1)
        self.assertEqual(self.run_it(), X.EXIT_NOTICE)
        self.assertEqual((len(self.errors(dry=True)), self.errors()), (4, []))

    # .. G4 ..
    def test_changed_floor_log_is_reported_by_a_run_that_stops_early(self):
        self.assertEqual(self.stage(), 0)
        n = len(self.runs())
        self.assertEqual(self.stage(), X.EXIT_WAIT)
        self.assertEqual(len(self.runs()), n)           # nothing to say: no report
        log = self.root / X.KNOWN_REL
        old, new = log.read_bytes(), b"x\n"
        log.write_bytes(new)
        self.assertEqual(self.stage(), X.EXIT_WAIT)
        self.assertEqual(self.tr.asked, [])

        def check(code):
            r = self.report("run_report")
            self.assertEqual((r["code"], r["requests"], r["failed"]), (code, 0, False))
            self.assertEqual(r["floor_log"]["changed_cases"][0]["mark"]["sha256"],
                             hashlib.sha256(old).hexdigest())
            self.assertEqual(r["floor_log"]["found_since"]["sha256"],
                             hashlib.sha256(new).hexdigest())
        check("CANDIDATE_NOT_RELEASED")
        self.assertEqual(len(self.runs()), n + 1)
        self.release()
        (self.root / "daily3_candidate.json").unlink()
        self.clock.t = at(M(5), -10)
        self.assertEqual(self.stage(), 0)
        check("NOTHING_DUE")

    # .. G5 ..
    def test_step_record_names_the_settings_file_that_was_read(self):
        out = Path(tempfile.mkdtemp(prefix="u4cfg_"))
        self.addCleanup(shutil.rmtree, out)
        (self.root / "configs").mkdir()
        link = self.root / "configs/link.json"
        link.symlink_to(out / "a.json")
        for path, name in ((self.root / "other.json", "other.json"), (out / "a.json", None),
                           (link, None)):
            with self.subTest(path.name):
                path.write_text(json.dumps(self.config(official_late_notice_seconds=86399)))
                self.assertEqual(self.run_it("--config", str(path)), 0)
                got = self.report("step_record", dry=True)["inputs"]
                self.assertNotIn(X.CONFIG_REL, got)
                self.assertEqual(got[name or str((out / "a.json").resolve())],
                                 hashlib.sha256(path.read_bytes()).hexdigest())

    # .. G6 ..
    entry = None                                        # set below, from TestFloorLog

    def approve(self):
        self.log = self.root / X.KNOWN_REL
        self.log.write_bytes(self.log.read_bytes().split(b"\n")[0] + b"\n")
        self.assertEqual(self.stage(), 0)
        self.cfg["floor_log_changes_handled"] = [self.entry()]
        return [hashlib.sha256((self.root / "data/dataset_staging/approvals/a1.json")
                               .read_bytes()).hexdigest()]

    def test_approval_reaches_a_step_record_after_a_failed_run(self):
        self.set_pages([])
        self.assertEqual(self.stage(), 0)
        want = self.approve()
        self.boom()
        self.assertEqual([n["reason"] for n in self.notices("RESOLVED")], ["HANDLED_BY_OWNER"])
        for expect in (want, []):                       # the next good run names it, once
            self.assertEqual(self.stage(), 0)
            self.assertEqual(self.report("step_record")["inputs"]["approvals"], expect)

    def test_approval_reaches_a_step_record_after_nothing_was_due(self):
        self.set_pages([])
        self.assertEqual(self.stage(), 0)
        want = self.approve()
        t = self.clock.t
        self.clock.t = at(M(3), -10)
        self.assertEqual(self.stage(), 0)
        self.assertIn("NOTHING_DUE", self.out.getvalue())
        self.clock.t = t + 60
        self.assertEqual(self.stage(), 0)
        self.assertEqual(self.report("step_record")["inputs"]["approvals"], want)

    def test_an_entry_that_does_not_fit_has_its_reason(self):   # N1
        self.set_pages([])
        self.assertEqual(self.stage(), 0)
        self.approve()
        for kw, why in (({"remembered_sha256": "0" * 64}, "NOT_THIS_FINDING"),
                        ({"accepted_sha256": "0" * 64}, "LOG_IS_NOT_THE_ACCEPTED_ONE"),
                        ({"file": "predictions/other.jsonl"}, "OTHER_FILE"),
                        ({"approval_file": "none.json"}, "APPROVAL_NOT_READ"),
                        ({"approval": {"accepted_length": 1}}, "APPROVAL_DIFFERS")):
            with self.subTest(why):
                self.cfg["floor_log_changes_handled"] = [self.entry(**kw)]
                self.assertEqual(self.stage(), 0)
                self.assertEqual(self.report("run_report")["floor_log"]["entry_reasons"],
                                 [{"entry": 0, "reason": why}])

    # .. G7 and G8 ..
    def net(self, v):
        self.pages[(HOSTS[NET], PATHS[NET])] = "TIMEOUT" if v is None else page(
            NET, STORED + [M(3)], values={M(3): v})

    def test_record_gets_a_line_when_a_site_changes_its_row(self):
        self.set_pages([M(3)], src=O)                   # held: seen again in every run
        path = self.root / f"data/dataset_staging/disagreements/2030-03-03_midday_{EV.UNSEEN}.jsonl"
        before, right = b"", val(M(3))
        for shown, more in ((999, 4), (999, 0), (None, 0), (998, 1), (998, 0), (right, 1),
                            (right, 0), (999, 1)):
            with self.subTest(shown=shown, more=more):
                self.net(shown)
                self.clock.t += 60
                self.assertEqual(self.stage(), 0)
                now = path.read_bytes()
                self.assertTrue(now.startswith(before))
                new = [json.loads(x) for x in now[len(before):].splitlines()]
                if before:
                    self.assertEqual([(x["source"], x["shown"]["value"]) for x in new],
                                     [(NET, shown)] * more)
                else:
                    self.assertEqual({x["source"] for x in new}, set(D.SOURCES))
                before = now
                sha = hashlib.sha256(now).hexdigest()
                self.assertEqual(self.report("step_record")["disagreement_records"],
                                 {str(path.relative_to(self.root)): sha})
                for n in ("run_report", "stage_report"):
                    self.assertNotIn(sha, json.dumps(self.report(n)))
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(len(self.notices("BACKUP_DIFFERS")), 1)

    def test_record_with_a_torn_line(self):
        self.set_pages([M(3)], src=O)
        self.net(999)
        self.assertEqual(self.stage(), 0)
        path = next((self.root / "data/dataset_staging/disagreements").iterdir())
        with open(path, "ab") as f:
            f.write(b'{"torn')
        before = path.read_bytes()
        self.net(998)
        self.assertEqual(self.stage(), 0)
        now = path.read_bytes()
        self.assertTrue(now.startswith(before + b"\n"))
        self.assertEqual(json.loads(now.splitlines()[-1])["shown"]["value"], 998)

    def test_no_record_without_a_difference(self):
        self.assertEqual(self.stage(), 0)
        self.assertFalse((self.root / "data/dataset_staging/disagreements").exists())
        self.assertEqual(self.report("step_record")["disagreement_records"], {})

    # .. G10 ..
    def test_pair_counts_compare_the_two_sites(self):
        pair = f"{NET}+{COR}"
        for tags, agree in (((1, 1), 4), ((1, 2), 0), ((0, 1), 0), ((0, 0), 4)):
            with self.subTest(tags):
                self.set_pages(self.ALL, src=NET, tag=tags[0])
                self.set_pages(self.ALL, src=COR, tag=tags[1])
                self.assertEqual(self.run_it(), 0)
                self.assertEqual(self.report(dry=True)["backup_pairs"][pair],
                                 {"both": 4, "agree": agree})


TestFixRound1.entry = TestFloorLog.entry


class TestFixRound2(Base):
    """The findings of the attack s720a: B1, B2, P2, N4 and the 13 faults no test saw."""

    ALL = [M(3), E(3), M(4), E(4)]
    errors, closed, net = TestFixRound1.errors, TestFixRound1.closed, TestFixRound1.net
    entry = TestFloorLog.entry

    def new_reports(self, n):
        return [d for d in self.runs()[n:] if (d / "run_report.json").exists()]

    def damage_log(self):
        """After a released stage and with a new draw due: the floor log is found changed."""
        self.assertEqual(self.stage(), 0)
        self.release()
        (self.root / "daily3_candidate.json").unlink()
        self.clock.t = at(M(5), 60)
        self.set_pages(self.ALL + [M(5)])
        log = self.root / X.KNOWN_REL
        old = log.read_bytes()
        log.write_bytes(b"x\n")
        return hashlib.sha256(old).hexdigest(), len(self.runs())

    def check_report(self, n, sha, code, failed):
        self.assertEqual(len(self.notices("FLOOR_LOG_CHANGED")), 1)
        got = self.new_reports(n)
        self.assertEqual(len(got), 1)
        r = json.loads((got[0] / "run_report.json").read_text())
        self.assertEqual((r["code"], r["failed"]), (code, failed))
        self.assertEqual(r["floor_log"]["changed_cases"][0]["mark"]["sha256"], sha)

    # .. B1 (G4) ..
    def test_changed_log_and_window_closed_inside_the_intake(self):
        sha, n = self.damage_log()
        with mock.patch.object(G, "window_closed", side_effect=[False, True]):
            self.assertEqual(self.stage(), 2)
        self.assertEqual(self.tr.asked, [])
        self.check_report(n, sha, "FETCH_WINDOW_CLOSED", False)

    def test_changed_log_and_a_page_that_cannot_be_stored(self):
        sha, n = self.damage_log()
        real, hit = G.write_durable, []

        def full(path, data, *a):
            if str(path).endswith(".raw") and not hit:
                hit.append(1)
                raise OSError(28, "full")
            return real(path, data, *a)
        with mock.patch.object(G, "write_durable", full):
            self.assertEqual(self.stage(), 4)
        self.check_report(n, sha, "UNEXPECTED_ERROR", True)

    def test_changed_log_and_a_guard_that_stops_the_run(self):      # fault B21
        sha, n = self.damage_log()
        (self.root / "data/dataset_staging/marks/after_stage.json").write_text("{")
        self.assertEqual(self.stage(), 2)
        self.check_report(n, sha, "MARKS_NOT_USABLE", False)

    def test_changed_log_and_a_mark_that_fails_after_the_notice(self):
        sha, n = self.damage_log()
        real, seen = G.write_durable, []

        def full(path, data, *a):
            if Path(path).name == "outcome_known.jsonl.mark.json":
                seen.append(1)
                if len(seen) == 2:                      # the emptied outbox of the first trial
                    raise OSError(28, "full")
            return real(path, data, *a)
        with mock.patch.object(G, "write_durable", full):
            self.assertEqual(self.stage(), 0)
        self.check_report(n, sha, "OK", False)

    def test_entry_that_does_not_fit_is_reported_by_a_run_that_stops_early(self):   # fault B03
        self.assertEqual(self.stage(), 0)
        n = len(self.runs())
        self.cfg["floor_log_changes_handled"] = [{
            "date": "2030-03-05", "file": X.KNOWN_REL, "remembered_length": 1,
            "remembered_sha256": "0" * 64, "accepted_length": 1, "accepted_sha256": "0" * 64,
            "reason": "seen", "approval_file": "a1.json"}]
        self.assertEqual(self.stage(), X.EXIT_WAIT)
        self.assertEqual(len(self.new_reports(n)), 1)
        fl = self.report("run_report")["floor_log"]
        self.assertEqual((fl["changed_cases"], fl["entry_reasons"]),
                         ([], [{"entry": 0, "reason": "NO_OPEN_FINDING"}]))

    # .. the records of old draws: B2 (G7), and Beta R1 Q1 ..
    def test_a_stored_draw_is_never_rechecked(self):
        """The owner's source rule 1 (2026-12-21): after the release no site is compared with a
        stored draw, whatever its page shows, and the draw's record keeps its bytes."""
        self.set_pages(self.ALL, src=NET, tag=1)
        self.assertEqual(self.stage(), 0)
        self.release()
        (self.root / "daily3_candidate.json").unlink()
        folder = self.root / "data/dataset_staging/disagreements"
        before = {p.name: p.read_bytes() for p in folder.iterdir()}
        self.assertEqual(sorted(before), sorted(EV.record_path(folder, k).name for k in self.ALL))
        stored = set(X.read_authority(self.root)["stored"])
        self.assertEqual(stored, set(STORED + self.ALL))
        new = [M(5), E(5)]
        every = STORED + self.ALL + new
        self.clock.t = at(E(5), 60)
        self.set_pages(self.ALL + new)

        def net(keys=every, **kw):
            return page(NET, keys, **kw)
        gone = [k for k in every if k != M(4)]
        for name, body in (
                ("unchanged", net(values={k: val(k, 1) for k in self.ALL})),
                ("changed", net(values={M(4): 777})), ("corrected", net()),
                ("gone", net(gone)), ("back", net()), ("not read", "TIMEOUT"),
                ("begins later", net([E(4), *new])), ("only the new draws", net(new)),
                ("ends early", net(STORED + [M(3)]))):
            with self.subTest(name):
                self.pages[(HOSTS[NET], PATHS[NET])] = body
                self.clock.t += 60
                n = len(self.stager.calls)
                with mock.patch.object(EV, "words_now", wraps=EV.words_now) as words, \
                        mock.patch.object(EV, "disagreement_record",
                                          wraps=EV.disagreement_record) as record:
                    rc = self.stage()
                (self.root / "daily3_candidate.json").unlink(missing_ok=True)
                self.assertEqual(rc, 0)
                compared = [c.args[0] for c in words.call_args_list] \
                    + [c.args[2] for c in record.call_args_list]
                self.assertEqual([k for k in compared if k in stored], [])
                self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()
                                  if p.name in before}, before)
                self.assertEqual([k for k in self.report("step_record")["disagreement_records"]
                                  if Path(k).name in before], [])
                self.assertEqual((len(self.stager.calls) - n, set(self.staged())), (1, set(new)))
        self.assertEqual([n for n in self.notices() if (n["target"]["date"],
                          n["target"]["session"]) in stored], self.notices("BACKUP_DIFFERS"))
        self.assertEqual(len(self.notices("BACKUP_DIFFERS")), 4)

    def test_an_undecided_draw_that_no_page_shows(self):
        """Not stored yet, so its record goes on, also while a staged version waits for release
        (only a dry run goes on then)."""
        self.set_pages(self.ALL, src=NET, tag=1)
        self.assertEqual(self.run_it(), 0)
        path = EV.record_path(self.root / "data/dataset_staging/dry_runs/disagreements", M(4))
        self.assertEqual(self.stage(), 0)
        self.assertTrue((self.root / "daily3_candidate.json").exists())     # staged, not released
        rest = [k for k in self.ALL if k != M(4)]
        self.set_pages(rest)
        midday = (HOSTS[COR], PATHS[COR] + "/midday")
        good, whole = self.pages[midday], self.pages[(HOSTS[O], PATHS[O])]
        for name, official, cor, more in (
                # one lotterycorner page lists one session: the other one's page says nothing
                ("official begins later", page(O, [E(4)]), "TIMEOUT", [NET, EXT]),
                ("official reaches back", whole, "TIMEOUT", [O]), ("all read", whole, good, [COR]),
                ("again", whole, good, [])):
            with self.subTest(name):
                before = path.read_bytes()
                self.pages[(HOSTS[O], PATHS[O])], self.pages[midday] = official, cor
                self.clock.t += 60
                self.assertEqual(self.run_it(), 0)
                now = path.read_bytes()
                self.assertTrue(now.startswith(before))
                self.assertEqual([(x["source"], x["shown"], x["did"]) for x in map(
                    json.loads, now[len(before):].splitlines())],
                    [(s, None, D.NO_ROW) for s in more])
                self.assertEqual(self.report("step_record", dry=True)["disagreement_records"][
                    str(path.relative_to(self.root))], hashlib.sha256(now).hexdigest())

    def test_a_passed_draw_that_is_shown_again(self):
        """Every site took the row back, so the slot was passed as never drawn and is not stored:
        its record still gets what a site shows later, with nothing to compare it with."""
        self.set_pages(self.ALL, src=NET, tag=1)
        self.assertEqual(self.stage(), 0)
        (self.root / "daily3_candidate.json").unlink()
        rest = [k for k in self.ALL if k != M(4)]
        self.clock.t = at(M(4), 7 * DAY + 60)
        self.set_pages(rest)
        self.assertEqual(self.stage(), 0)
        self.assertEqual(len(self.notices("SLOT_NEVER_DRAWN")), 1)
        self.release()
        (self.root / "daily3_candidate.json").unlink()
        self.assertNotIn(M(4), X.read_authority(self.root)["stored"])
        path = self.root / f"data/dataset_staging/disagreements/2030-03-04_midday_{EV.UNSEEN}.jsonl"
        before = path.read_bytes()
        self.set_pages(self.ALL, src=NET)
        self.clock.t += 60
        self.assertEqual(self.stage(), 0)
        now = path.read_bytes()
        self.assertTrue(now.startswith(before))
        self.assertEqual([(x["source"], x["shown"]["value"], x["did"]) for x in map(
            json.loads, now[len(before):].splitlines())], [(NET, val(M(4)), D.ROW_SHOWN)])

    def test_records_that_cannot_be_listed(self):
        real = EV.recorded_keys
        with mock.patch.object(EV, "recorded_keys", side_effect=PermissionError):
            self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertEqual(len(self.staged()), 4)
        self.assertIn("RECORD_NOT_WRITTEN", self.report("run_report")["problems"])
        self.assertEqual(real(self.root / "none"), [])

    def test_a_record_that_is_a_link_is_refused(self):  # fault B13
        self.set_pages([M(3)], src=O)
        self.net(999)
        self.assertEqual(self.stage(), 0)
        path = next((self.root / "data/dataset_staging/disagreements").iterdir())
        other = self.root / "elsewhere.jsonl"
        shutil.move(path, other)
        path.symlink_to(other)
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertEqual(self.report("step_record")["disagreement_records"], {})

    # .. the owed notices ..
    def owed_file(self, dry=False):
        return self.root / "data/dataset_staging" / ("dry_runs" if dry else "") \
            / "marks/notices_owed.json"

    def test_a_bad_owed_entry_stops_no_run(self):       # P2, fault B17
        day = {"date": "2030-03-03", "session": "midday"}
        good = ["BACKUP_DIFFERS", {"target": day, "record": "NOT_WRITTEN",
                                   "sources": dict.fromkeys(D.SOURCES, "agrees")}]
        ON.build_notice(good[0], written_by="scraper", **good[1])
        for name, bad in (("unknown code", ["NO_SUCH", {"target": day}]),
                          ("field the call cannot take", [good[0], {**good[1], "code": "x"}]),
                          ("writer named", [good[0], {**good[1], "written_by": "x"}]),
                          ("target is a word", [good[0], {**good[1], "target": "x"}]),
                          ("no target", ["STAGE_WAITS_IMAGE", {
                              "wait_since_utc": "2030-03-01T00:00:00.000000Z"}]),
                          ("code is a list", [[], {"target": day}]), ("no pair", [good[0]]),
                          ("fields are a list", [good[0], []]), ("a number", 7), ("null", None)):
            with self.subTest(name):
                p = self.owed_file()
                p.parent.mkdir(parents=True, exist_ok=True)
                raw = json.dumps([bad, good])
                p.write_text(raw)
                k = len(self.errors())
                self.assertEqual(self.stage(), X.EXIT_NOTICE)
                self.assertEqual(len(self.staged()), 4)
                self.assertEqual([(e["error_code"], e["about"]) for e in self.errors()[k:]],
                                 [("OWED_NOTICE_NOT_VALID", {"file": p.name, "entry": 0})])
                self.assertEqual(len(self.notices("BACKUP_DIFFERS")), 1)    # the good one is out
                self.assertEqual(json.loads(p.read_text()), [])
                self.assertEqual(p.with_name(p.name + ".damaged").read_text(), raw)
                (self.root / "daily3_candidate.json").unlink()
                self.assertEqual(self.stage(), 0)       # and the next run is clean
                (self.root / "daily3_candidate.json").unlink()
                (self.root / X.NOTICES_REL).unlink()

    def test_a_list_with_only_a_bad_owed_entry(self):
        p = self.owed_file()
        p.parent.mkdir(parents=True)
        p.write_text("[7]")
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertEqual(json.loads(p.read_text()), [])

    def test_a_bad_owed_entry_that_cannot_be_put_aside(self):
        p = self.owed_file()
        p.parent.mkdir(parents=True)
        p.write_text("[7]")
        p.with_name(p.name + ".damaged").mkdir()
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.assertEqual((len(self.staged()), p.read_text()), (4, "[7]"))

    def test_a_damaged_owed_list_is_not_a_clean_end(self):          # fault B16
        p = self.owed_file()
        p.parent.mkdir(parents=True)
        for raw in ("{", "{}", "7"):
            with self.subTest(raw):
                p.write_text(raw)
                self.assertEqual(self.stage(), X.EXIT_NOTICE)
                self.assertEqual(self.report("run_report")["problems"], ["OWED_NOTICES_NOT_READ"])
                (self.root / "daily3_candidate.json").unlink()

    def test_a_dry_run_tries_its_owed_notices_again(self):          # fault B01
        nf = self.root / "data/dataset_staging/dry_runs/owner_notices.jsonl"
        nf.mkdir(parents=True)
        self.set_pages(self.ALL, src=NET, tag=1)
        self.assertEqual(self.run_it(), X.EXIT_NOTICE)
        self.assertEqual(len(json.loads(self.owed_file(dry=True).read_text())), 4)
        nf.rmdir()
        self.set_pages(self.ALL)                        # nothing differs now: only the owed ones
        self.clock.t += 60
        self.assertEqual(self.run_it(), 0)
        self.assertEqual(len(self.notices("BACKUP_DIFFERS", dry=True)), 4)
        self.assertEqual(json.loads(self.owed_file(dry=True).read_text()), [])
        self.assertFalse((self.root / X.NOTICES_REL).exists())

    def test_a_lost_never_drawn_notice_is_kept_in_one_place(self):  # fault B15
        self.clock.t = at(M(4), 7 * DAY + 60)
        self.set_pages([M(3), E(3), E(4)])
        (self.root / X.NOTICES_REL).mkdir(parents=True)
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        slots = json.loads((self.owed_file().parent / "after_stage.json").read_text())
        self.assertEqual([b["slots"] for b in slots], [[["2030-03-04", "midday"]]])
        self.assertFalse(self.owed_file().exists())

    # .. the error log ..
    def test_every_lost_notice_of_a_guard_is_logged(self):          # fault B14
        self.set_pages([])
        self.assertEqual(self.stage(), 0)
        (self.root / X.KNOWN_REL).write_bytes(b"x\n")
        nf = self.root / X.NOTICES_REL
        nf.unlink(missing_ok=True)
        nf.mkdir()
        self.assertEqual(self.stage(), X.EXIT_NOTICE)
        self.clock.t += DAY + 60                        # its repeat is lost as well: two now
        with mock.patch.object(X.Run, "send_owed", side_effect=X.Stop("HERE")):
            k = len(self.errors())
            self.assertEqual(self.stage(), 2)
        self.assertEqual([e["about"]["notice"] for e in self.errors()[k:]],
                         ["FLOOR_LOG_CHANGED"] * 2)

    def test_error_log_mode_word_and_file_mode(self):   # faults B04, B06
        for dry in (True, False):
            (self.root / ("data/dataset_staging/dry_runs/owner_notices.jsonl" if dry
                          else X.NOTICES_REL)).mkdir(parents=True)
            self.set_pages(self.ALL, src=NET, tag=1)
            self.assertEqual(self.run_it(*([] if dry else ["--stage"])), X.EXIT_NOTICE)
            self.assertEqual({e["mode"] for e in self.errors(dry)}, {"dry_run" if dry else "stage"})
            p = self.root / "data/dataset_staging" / ("dry_runs" if dry else "") / X.ERRORS_NAME
            self.assertEqual(p.stat().st_mode & 0o777, 0o600)

    def test_added_lines_are_flushed(self):             # fault B05
        p, done, real = self.root / "lines.jsonl", [], EV.os.fsync

        def fsync(fd):
            done.append((EV.os.fstat(fd).st_ino, EV.os.fstat(fd).st_size))
            return real(fd)
        with mock.patch.object(EV.os, "fsync", fsync):
            EV.append_durable(p, b"{}\n")
        self.assertIn((p.stat().st_ino, 3), done)

    # .. the guards ..
    def test_window_by_the_receipts_mark_alone(self):   # fault B08
        self.assertEqual(self.stage(), 0)
        self.assertFalse(self.closed())
        mark = self.root / "data/dataset_staging/marks/sealed_pools.receipts.jsonl.mark.json"
        o = json.loads(mark.read_text())
        o["mark"] = {"length": 5, "lines": 1, "sha256": "a" * 64, "time_utc": G.utc_text(0)}
        mark.write_text(json.dumps(o))
        self.assertTrue(self.closed())

    def test_reason_of_an_entry_with_two_open_findings(self):       # fault B11
        self.set_pages([])
        self.assertEqual(self.stage(), 0)
        log = self.log = self.root / X.KNOWN_REL
        for _ in range(2):                              # changed twice
            log.write_bytes(b"x\n")
            self.assertEqual(self.stage(), 0)
        self.assertEqual(len(self.report("run_report")["floor_log"]["changed_cases"]), 2)
        # it names the first finding, and only its accepted bytes are wrong
        self.cfg["floor_log_changes_handled"] = [self.entry(accepted_sha256="0" * 64)]
        self.assertEqual(self.stage(), 0)
        self.assertEqual(self.report("run_report")["floor_log"]["entry_reasons"],
                         [{"entry": 0, "reason": "LOG_IS_NOT_THE_ACCEPTED_ONE"}])

    # .. N4 ..
    def test_a_malformed_log_entry_of_the_transport(self):
        g = {"host": HOSTS[O], "path": PATHS[O], "status": 200, "time": 1.5, "bytes": 1}
        none = {"status": None, "time": None, "bytes": None}
        other = {"host": "OTHER", "path": "OTHER"}
        for name, rec, want in (
                ("host is a list", {**g, "host": [HOSTS[O]]}, {**g, **other}),
                ("path is a dict", {**g, "path": {}}, {**g, **other}),
                ("host is a set", {**g, "host": {1}}, {**g, **other}),
                ("not a dict", 7, {**other, **none}), ("null", None, {**other, **none}),
                ("path missing", {"host": "h"}, {**other, **none}),
                ("numbers that are none", {**g, "status": "200", "time": float("nan"),
                                           "bytes": 10 ** 5000}, {**g, **none}),
                ("infinite, true, a list", {**g, "status": True, "time": float("inf"),
                                            "bytes": []}, {**g, **none}),
                ("good", g, g)):
            with self.subTest(name):
                tr = Transport(self.clock, self.pages)
                tr.records = lambda rec=rec: [rec, g]
                self.assertEqual(self.stage(transport=tr), 0)
                self.assertEqual(self.report("run_report")["stage_result"], "STAGED")
                self.report("step_record")
                got = (self.runs()[-1] / "request_log.jsonl").read_text().splitlines()
                self.assertEqual([json.loads(x) for x in got], [want, g])
                (self.root / "daily3_candidate.json").unlink()
                self.clock.t += 60


class TestUnnoticedFaults(Base):
    """A test for each planted fault of the attack s715a that all 89 tests let pass (G14)."""

    def refused(self, change):
        cfg = self.config()
        change(cfg["sources"])
        for args in ([], ["--stage"]):
            self.assertEqual(self.run_it(*args, cfg=cfg), X.EXIT_REFUSED)
            self.assertEqual(self.tr.opened, [])
        self.assertIn("CONFIG_REFUSED", self.out.getvalue().splitlines()[-1])

    def test_one_run_at_a_time(self):                   # A03
        held = []

        def look(t):
            with open(self.root / "data/dataset_staging/marks/run.lock", "a") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    held.append(t)
            return page(O, STORED)
        self.pages[(HOSTS[O], PATHS[O])] = look
        self.assertEqual(self.run_it(), 0)
        self.assertEqual(self.stage(), 0)
        self.assertEqual(len(held), 2)

    def test_every_file_is_for_this_account_only(self):     # A05
        self.set_pages([M(3), E(3), M(4), E(4)], src=NET, tag=1)
        self.run_it()
        self.stage()
        area = self.root / "data/dataset_staging"
        modes = {str(p.relative_to(area)): p.stat().st_mode & 0o777
                 for p in area.rglob("*") if p.is_file() and not p.name.endswith(".lock")
                 and p.name != "owner_notices.jsonl"}    # its mode is the landed writer's
        self.assertTrue([n for n in modes if n.endswith(".raw")])
        self.assertEqual({n: m for n, m in modes.items() if m != 0o600}, {})

    def test_files_are_flushed_before_they_are_in_place(self):      # A07
        import os
        flushed, bad, sync, move = set(), [], os.fsync, os.replace

        def fsync(fd):
            flushed.add(os.fstat(fd).st_ino)
            sync(fd)

        def replace(a, b):
            if os.stat(a).st_ino not in flushed:
                bad.append(Path(b).name)
            flushed.clear()                             # an inode number can come back
            move(a, b)
        with mock.patch.object(os, "fsync", fsync), mock.patch.object(os, "replace", replace):
            self.assertEqual(self.stage(), 0)
        self.assertEqual(bad, [])

    def test_repeated_page(self):                       # A13
        self.refused(lambda s: s[NET]["pages"].append(dict(s[NET]["pages"][0], to="2030-02-01")))

    def test_backup_page_without_a_first_date(self):    # A14
        self.refused(lambda s: s[NET]["pages"][0].update({"from": None}))

    def test_provenance_word(self):                     # A15
        for w in ("KNOWN", "", None):
            self.refused(lambda s, w=w: s[NET].update(provenance=w))

    def test_free_text_of_the_transport(self):          # A16
        for text in ("SECRET 1-2-3", "Secret", "S" * 60, 987):
            self.pages[(HOSTS[NET], PATHS[NET])] = S.FetchOutcome(False, self.clock.t + 1, None, text)
            pages = dict(self.pages)
            pages[(HOSTS[NET], PATHS[NET])] = lambda t, x=text: S.FetchOutcome(False, t, None, x)
            self.assertEqual(self.run_it(transport=Transport(self.clock, pages)), 0)
            r = self.report(dry=True)
            self.assertEqual(r["pages"][1]["detail"], "NO_CODE")
            self.assertNotIn(str(text), json.dumps(r["pages"][1]))

    def test_held_draws_are_in_their_file(self):        # A17
        self.set_pages([M(3), E(3)], src=O)             # 4 March waits for the official site
        self.assertEqual(self.stage(), 0)
        p = self.runs()[-1] / f"quarantine_{EV.UNSEEN}.json"
        rows = json.loads(p.read_text())
        self.assertEqual({(r["date"], r["session"], r["value"]) for r in rows},
                         {(*k, val(k)) for k in (M(4), E(4))})
        self.assertEqual({r["reason"] for r in rows}, {"OFFICIAL_NOT_YET"})
        self.assertIn(NET, {r["source"] for r in rows})

    def test_robots_line_is_in_the_request_log(self):   # A23
        got = EV.request_log([{"host": "a.example", "path": "/robots.txt", "status": 200},
                              {"host": "b.example", "path": "/robots.txt", "status": 200}],
                             [("a.example", "/x")])
        self.assertEqual([(r["host"], r["path"]) for r in got],
                         [("a.example", "/robots.txt"), ("OTHER", "OTHER")])

    def test_run_report_says_when_a_run_failed(self):   # A24
        def fault(_):
            raise RuntimeError
        pages = dict(self.pages)
        pages[(HOSTS[O], PATHS[O])] = fault
        self.assertEqual(self.stage(transport=Transport(self.clock, pages)), 4)
        self.assertEqual((self.report("run_report")["code"], self.report("run_report")["failed"]),
                         ("INTAKE_ABORTED", True))
        self.clock.t += 60
        self.assertEqual(self.stage(), 0)
        self.assertEqual((self.report("run_report")["code"], self.report("run_report")["failed"]),
                         ("OK", False))

    def test_two_tables_on_one_page(self):              # A25
        one = page(NET, [M(3)])
        t = one[one.index(b"<table"):]
        with self.assertRaises(S.LayoutChanged):
            S.parse_lottery_net(one + t)
        with self.assertRaises(S.LayoutChanged):        # also when the last one counts both rows
            S.parse_lottery_net(one + t.replace(b'data-rows="1"', b'data-rows="2"'))

    def test_stored_rows_with_a_bad_value(self):        # A29
        for v in (1000, -1, "123", 1.0, True, None):
            with self.subTest(v=v):
                rows = [{"date": k[0], "session": k[1], "draw": val(k)} for k in sorted(STORED)]
                rows[1]["draw"] = v
                publish(self.root, rows)
                self.assertEqual(self.stage(), 2)
                self.assertIn("AUTHORITY_REFUSED", self.out.getvalue().splitlines()[-1])
                self.assertEqual(self.tr.asked, [])

    def test_never_drawn_wait_is_the_setting(self):     # A31
        self.set_pages([M(3), E(3), E(4)])              # no site shows 4 March midday
        for plus, want in ((7 * DAY - 60, []), (7 * DAY + 60, ["2030-03-04 midday"])):
            self.clock.t = at(M(4), plus)
            self.assertEqual(self.run_it(), 0)
            self.assertEqual(self.report(dry=True)["never_drawn"], want)

    def test_shape_of_host_and_path(self):              # A34, A35
        for h in ("https://a.example", "a.example/x", "A.example", "a b.example", "localhost",
                  "a.example:80", "u@a.example", "", 5):
            with self.subTest(host=h):
                self.refused(lambda s, h=h: s[NET].update(host=h))
        for p in ("x", "", "//b.example/%2e", "/a b", "/a#b", "/a\n", "/a\\b"):
            with self.subTest(path=p):
                self.refused(lambda s, p=p: s[NET]["pages"][0].update(path=p))

    def test_what_a_failed_first_run_leaves(self):      # G9: named in the READY
        def fault(_):
            raise RuntimeError
        pages = dict(self.pages)
        pages[list(pages)[-1]] = fault
        before = self.files()
        self.assertEqual(self.stage(transport=Transport(self.clock, pages)), 4)
        new = {n.rsplit("/", 1)[-1] for n in set(self.files()) - set(before)}
        self.assertEqual(new - {"scraper_6p2.json"}, {
            "outcome_known.jsonl", "request_log.jsonl", "run_report.json",      # REV9 section 7
            # state files, written before the first request; nothing of a page is in them
            "first_run.json", "outcome_known.jsonl.mark.json", "sealed_pools.jsonl.mark.json",
            "sealed_pools.receipts.jsonl.mark.json"})


class RealStage(Base):
    """What the tests of the real stage share: a made-up repository with its config."""
    ALL = [M(3), E(3), M(4), E(4)]

    def setUp(self):
        super().setUp()
        self.marks = self.root / "data/dataset_staging/marks"
        self.marks.mkdir(parents=True)

    def real_stager(self):
        return SR.RealStager(self.made_up_repo())

    def made_up_repo(self):
        repo = Path(tempfile.mkdtemp(prefix="u4repo_"))
        self.addCleanup(shutil.rmtree, repo)
        (repo / "configs").mkdir()
        (repo / "configs/delay.json").write_text("{}")
        (repo / "configs/walk_forward_gate.json").write_text(json.dumps(
            {"slices": {"A": {"start": 0, "end": 1, "state": "active", "dates": ["2026-01-01", "2026-01-01"]}},
             "reservation": {"dataset_sha256": self.sha, "record_count": len(STORED),
                             "date_session_map_sha256": "0" * 64}}))
        (repo / "configs/real_stream.json").write_text(json.dumps({
            "schema": "tfm.e2e.real_stream.v1", "root": str(self.root.resolve()), "stream_id": "test",
            "lineage": "daily3-combined-L001", "delay_config": "configs/delay.json",
            "primary_arm": "arm_a"}))
        p = mock.patch.object(PC, "utc_now_z", lambda: G.utc_text(self.clock.t))
        p.start()
        self.addCleanup(p.stop)
        return repo


class TestRealStager(RealStage):
    """M1 item 6: the hand-over to the real stage (scripts/stage_release.py), and a version that is
    released while a run fetches (the owner's rule of 2026-12-21)."""

    def test_look_under_the_lock(self):
        w = G.ImageWait(self.root, self.root / X.STAGE_LOCK_REL, self.marks, self.root / X.NOTICES_REL, 9)
        mark = self.marks / "image_running"
        for name, want in (("no mark", G.CLEAR), ("mark", G.RUNNING), ("folder", G.CANNOT_TELL),
                           ("no folder", G.CLEAR)):
            with self.subTest(name):
                if name == "mark":
                    mark.write_text("{}")
                elif name == "folder":
                    mark.unlink()
                    self.marks.chmod(0)
                elif name == "no folder":
                    self.marks.chmod(0o700)
                    self.marks.rmdir()
                self.assertEqual(w.look(), want)
                with PC.file_lock(self.root / X.STAGE_LOCK_REL):
                    self.assertEqual(w.look(), G.CANNOT_TELL)     # the scraper's own look needs it
                    self.assertEqual(w.look_held(), want)

    def test_the_real_stage_from_end_to_end(self):
        stager, out = self.real_stager(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            stage = stager.stage
            mark = self.marks / "image_running"

            def image_first(req):
                mark.write_text("{}")
                try:
                    return stage(req)
                finally:
                    mark.unlink()
            stager.stage = image_first
            self.assertEqual(self.stage(stager=stager), X.EXIT_WAIT)
            self.assertFalse((self.root / "daily3_candidate.json").exists())
            stager.stage = stage
            self.clock.t += 60
            self.assertEqual(self.stage(stager=stager), 0)
            self.clock.t += 60
            self.assertEqual(self.stage(stager=stager), X.EXIT_WAIT)      # its candidate waits
        cand = json.loads((self.root / "daily3_candidate.json").read_text())
        self.assertEqual(set(X.read_authority(self.root)["newest"]), set(STORED + self.ALL))
        text = out.getvalue() + self.out.getvalue()
        self.assertIn("[stage] staged staged-", text)
        self.assertIn("result STAGED staged-", text)
        for word in (cand["version_id"], cand["sha256"], cand["sha256"][:12]):
            self.assertNotIn(word, text)

    def test_the_real_stage_while_the_config_is_absent(self):
        stager, out = self.real_stager(), io.StringIO()
        (stager.repo / "configs/real_stream.json").unlink()
        with contextlib.redirect_stderr(out):
            self.assertEqual(self.stage(stager=stager), X.EXIT_REFUSED)
        self.assertEqual(out.getvalue(), "REFUSED: REAL_DISABLED\n")
        self.assertIn("STAGE_REFUSED", self.out.getvalue())
        self.assertFalse((self.root / "daily3_candidate.json").exists())

    def test_a_release_while_a_dry_run_fetches(self):
        """Limit 27 of U4's landing record: no site is compared with a draw that is stored by now."""
        folder = self.root / "data/dataset_staging/dry_runs/disagreements"
        for first in (True, False):                               # without and with older records
            with self.subTest(first_run=first):
                self.clock.t = at(E(4), 1800)
                self.set_pages(self.ALL)
                self.set_pages(self.ALL, src=NET, tag=1)
                (self.root / "daily3_candidate.json").unlink(missing_ok=True)
                publish(self.root, [{"date": k[0], "session": k[1], "draw": val(k)}
                                    for k in sorted(STORED)])
                if not first:
                    self.assertEqual(self.run_it(), 0)
                self.assertEqual(self.stage(), 0)                 # a candidate waits
                self.clock.t = at(E(5), 60)
                self.set_pages(self.ALL + [M(5), E(5)])
                self.set_pages(self.ALL + [M(5), E(5)], src=NET, tag=2)
                key = (HOSTS[O], PATHS[O])
                body = self.pages[key]

                def lands(t, body=body):
                    self.release()
                    return body
                self.pages[key] = lands
                before = {p.name: p.read_bytes() for p in folder.iterdir()} if folder.exists() else {}
                self.assertEqual(len(before), 0 if first else 4)
                told = len(self.notices(dry=True))
                with mock.patch.object(EV, "words_now", wraps=EV.words_now) as words, \
                        mock.patch.object(EV, "disagreement_record", wraps=EV.disagreement_record) as rec:
                    self.assertEqual(self.run_it(), 0)
                stored = set(X.read_authority(self.root)["stored"])
                self.assertEqual(stored, set(STORED + self.ALL))
                compared = [c.args[0] for c in words.call_args_list] + [c.args[2] for c in rec.call_args_list]
                self.assertEqual([k for k in compared if k in stored], [])
                now = {p.name: p.read_bytes() for p in folder.iterdir()}
                self.assertEqual({k: v for k, v in now.items() if k in before}, before)
                self.assertEqual(sorted(set(now) - set(before)),
                                 sorted(EV.record_path(folder, k).name for k in (M(5), E(5))))
                new = self.notices(dry=True)[told:]
                self.assertEqual({(n["target"]["date"], n["target"]["session"]) for n in new}, {M(5), E(5)})
                rep = self.report(dry=True)                       # the rest of the run: the new version
                self.assertEqual((rep["base_records"], rep["frontier"]), (8, D.key_text(E(4))))
                self.assertEqual({d["key"] for d in rep["key_decisions"]}, {D.key_text(M(5)), D.key_text(E(5))})
                self.assertEqual(rep["append"], [D.key_text(E(5)), D.key_text(M(5))])
                shutil.rmtree(self.root / "data/dataset_staging")
                self.marks.mkdir(parents=True)

    def test_a_release_while_a_stage_fetches(self):
        """The same second reading for --stage (attack l094a, N24): what is handed over follows the
        version that is released by now. A run that finds a candidate stops before the fetch, so the
        candidate is made and released while the pages come."""
        stager, seen = Stager(self.clock), []
        real_stage = stager.stage

        def records(req):
            seen.append((req.base_sha256, [(r["date"], r["session"]) for r in req.rows]))
            return real_stage(req)
        stager.stage = records
        self.set_pages(self.ALL)
        self.set_pages(self.ALL, src=NET, tag=1)
        key = (HOSTS[O], PATHS[O])

        def lands(t, body=self.pages[key]):
            self.vid, self.sha = publish(self.root, [{"date": k[0], "session": k[1], "draw": val(k)}
                                                     for k in sorted(STORED + [M(3), E(3)])])
            return body
        self.pages[key] = lands
        self.assertEqual(self.stage(stager=stager), 0)
        self.assertEqual(seen, [(self.sha, [E(4), M(4)])])
        rep = self.report()
        self.assertEqual((rep["base_records"], rep["append"]), (6, [D.key_text(E(4)), D.key_text(M(4))]))

    def test_the_stages_own_word_is_in_the_run_report(self):
        """Attack l094a, G8. A fixed word only; nothing is added when there is none to add."""
        def answers(status, code):
            return mock.Mock(stage=lambda req: SR.RealStageResult(status, None, code))

        def raises(req):
            raise ValueError("daily3-x")
        for stager, result, want in (
                (answers("REFUSED", "STREAM_ISOLATION"), "REFUSED", "STREAM_ISOLATION"),
                (answers("WAITS", "CANDIDATE_NOT_RELEASED"), "WAITS", "CANDIDATE_NOT_RELEASED"),
                (answers("REFUSED", "REFUSED"), "REFUSED", None), (answers("REFUSED", None), "REFUSED", None),
                (answers("REFUSED", "daily3-20260105"), "REFUSED", None),
                (answers("REFUSED", "STAGED daily3-20260105"), "REFUSED", None),      # M22 of l103a
                (answers("REFUSED", "draw 986"), "REFUSED", None), (answers("REFUSED", 986), "REFUSED", None),
                (mock.Mock(stage=raises), "REFUSED", None)):
            with self.subTest(want=want):
                self.clock.t += 60
                self.assertNotEqual(self.stage(stager=stager), 0)
                rep = self.report("run_report")
                self.assertEqual((rep["stage_result"], rep.get("stage_code", None)), (result, want))
                self.assertEqual("stage_code" in rep, want is not None)

    def test_the_real_stages_refusal_is_in_the_run_report(self):
        stager = self.real_stager()
        (stager.repo / "configs/real_stream.json").unlink()
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.stage(stager=stager), X.EXIT_REFUSED)
        self.assertEqual(self.report("run_report")["stage_code"], "REAL_DISABLED")

    def test_the_released_version_cannot_be_read_after_the_fetch(self):
        def breaks(t, body=self.pages[(HOSTS[O], PATHS[O])]):
            (self.root / "daily3_current.json").write_text("{")
            return body
        self.pages[(HOSTS[O], PATHS[O])] = breaks
        self.assertEqual(self.run_it(), X.EXIT_REFUSED)
        self.assertEqual(self.report("run_report", dry=True)["code"], "AUTHORITY_REFUSED")
        self.assertEqual(self.notices(dry=True), [])

    def test_a_notice_behind_a_held_lock_is_kept_and_sent_by_the_next_run(self):
        self.set_pages(self.ALL, src=NET, tag=1)
        lock = PC.lock_path(self.root / X.NOTICES_REL)
        lock.parent.mkdir()
        with mock.patch.object(ON, "LOCK_WAIT_S", 0.05):
            with open(lock, "w") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                self.assertEqual(self.stage(), X.EXIT_NOTICE)
                self.assertFalse((self.root / X.NOTICES_REL).exists())
            self.assertEqual(len(self.staged()), 4)               # the draws go on
            self.assertEqual(len(json.loads((self.marks / "notices_owed.json").read_text())), 4)
            self.clock.t += 60
            self.assertEqual(self.stage(), X.EXIT_WAIT)           # its candidate waits; the notices go out
        self.assertEqual(len(self.notices("BACKUP_DIFFERS")), 4)
        self.assertEqual(json.loads((self.marks / "notices_owed.json").read_text()), [])


class TestCommandGetsTheRealStage(RealStage):
    """M1 item 6: main() with no surroundings passed in, as the command line calls it. The repository
    is made up; the clock, the output and a stand-in transport are the defaults of Env here."""

    def setUp(self):
        super().setUp()
        self.repo = self.made_up_repo()
        self.config_file = self.repo / SR.REAL_CONFIG_REL
        self.text = io.StringIO()

    def command(self, *args, cfg=None, transport=True):
        (self.root / "configs").mkdir(exist_ok=True)
        (self.root / "configs/scraper_6p2.json").write_text(json.dumps(cfg or self.cfg))
        self.tr, self.envs, self.out, real_env = Transport(self.clock, self.pages), [], io.StringIO(), X.Env

        def defaults(**given):
            self.given = given
            # main() gives the real transport (M1 item 4): the stand-in takes its place, always
            self.envs.append(real_env(**{"now": self.clock, "sleep": self.clock.sleep, "out": self.out, **given,
                                         "transport": self.tr if transport else None}))
            return self.envs[-1]
        with mock.patch.object(X, "Env", defaults), mock.patch.object(X, "REPO", self.repo), \
                contextlib.redirect_stdout(self.text), contextlib.redirect_stderr(self.text):
            return X.main(["--root", str(self.root), *args])

    def nothing_fetched(self, before):
        self.assertEqual((self.tr.opened, self.tr.asked), ([], []))
        after = self.files()
        self.assertEqual({k: v for k, v in after.items() if k != "configs/scraper_6p2.json"}, before)

    def test_config_absent_the_refusals_stay_as_they_were(self):
        self.config_file.unlink()
        shipped = json.loads((ROOT / "configs/scraper_6p2.json").read_text())
        before = self.files()
        for cfg, transport, want in (
                (shipped, False, "[scraper] SETTINGS_NOT_SET: "), (self.cfg, False, "[scraper] TRANSPORT_NOT_LANDED\n"),
                (self.cfg, True, "[scraper] STAGER_NOT_LANDED\n")):
            with self.subTest(want):
                self.assertEqual(self.command("--stage", cfg=cfg, transport=transport), X.EXIT_REFUSED)
                self.assertTrue(self.out.getvalue().startswith(want), self.out.getvalue())
                self.assertEqual(self.out.getvalue().count("\n"), 1)
                self.assertIsNone(self.envs[0].stager)
                self.nothing_fetched(before)
        self.assertEqual(self.text.getvalue(), "")

    def test_config_there_a_stage_goes_through_to_a_candidate(self):
        self.assertEqual(self.command("--stage"), 0)
        self.assertIsInstance(self.envs[0].stager, SR.RealStager)
        self.assertEqual(self.envs[0].stager.repo, self.repo)
        self.assertEqual(set(X.read_authority(self.root)["newest"]), set(STORED + self.ALL))
        self.assertIn("[stage] staged staged-", self.text.getvalue())
        cand = json.loads((self.root / "daily3_candidate.json").read_text())
        for word in (cand["version_id"], cand["sha256"], cand["sha256"][:12]):
            self.assertNotIn(word, self.text.getvalue() + self.out.getvalue())

    def test_config_there_no_transport_is_given(self):
        before = self.files()
        self.assertEqual(self.command("--stage", transport=False), X.EXIT_REFUSED)
        self.assertEqual(self.out.getvalue(), "[scraper] TRANSPORT_NOT_LANDED\n")
        self.assertIsNone(self.envs[0].transport)
        self.nothing_fetched(before)

    def test_config_damaged_is_refused_before_a_request(self):
        good = json.loads(self.config_file.read_text())
        other = Path(tempfile.mkdtemp(prefix="u4other_")).resolve()
        self.addCleanup(shutil.rmtree, other)

        def link():
            self.config_file.unlink()
            self.config_file.symlink_to(self.repo / "nowhere")

        def shut():                                               # nobody can tell: no real stage
            self.config_file.parent.chmod(0)
        self.addCleanup(self.config_file.parent.chmod, 0o700)
        bad, off = "REAL_BINDING_INVALID", "REAL_BINDING_MISMATCH"
        for name, damage, want in (
                ("half a file", '{"schema": ', bad), ("empty", "", bad),
                ("a field missing", {k: v for k, v in good.items() if k != "primary_arm"}, bad),
                ("no delay file", {**good, "delay_config": "configs/none.json"}, bad),
                ("another root", {**good, "root": str(other)}, off),
                ("another lineage", {**good, "lineage": "daily3-combined-L002"}, off),
                ("a broken link", link, bad), ("a folder that cannot be read", shut, "STAGER_NOT_LANDED")):
            with self.subTest(name):
                if callable(damage):
                    damage()
                else:
                    self.config_file.write_text(damage if type(damage) is str else json.dumps(damage))
                before = self.files()
                before.pop("configs/scraper_6p2.json", None)
                self.assertEqual(self.command("--stage"), X.EXIT_REFUSED)
                self.assertEqual(self.out.getvalue(), f"[scraper] {want}\n")
                self.nothing_fetched(before)

    def test_a_dry_run_does_not_ask_the_config(self):
        self.config_file.write_text("{")
        self.assertEqual(self.command(), 0)
        self.assertIsNone(self.envs[0].stager)
        self.assertFalse((self.root / "daily3_candidate.json").exists())

    def test_surroundings_that_are_passed_in_are_left_alone(self):
        with mock.patch.object(X, "REPO", self.repo):
            self.assertEqual(self.stage(stager=None), X.EXIT_REFUSED)
        self.assertEqual(self.out.getvalue(), "[scraper] STAGER_NOT_LANDED\n")
        self.assertEqual(self.tr.asked, [])


class TestTree(Base):
    def test_staging_is_ignored(self):                  # G-STAGING-IGNORED, mutant 46
        self.pages[(HOSTS[NET], PATHS[NET])] = page(
            NET, STORED + [M(3), E(3), M(4), E(4)], values={M(3): 999})
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        shutil.copy(ROOT / ".gitignore", self.root / ".gitignore")
        self.assertEqual(self.run_it(), 0)
        self.assertEqual(self.stage(), 0)
        made = [n for n in self.files() if n.startswith("data/dataset_staging/")]
        self.assertGreater(len(made), 12)
        made += ["data/dataset_staging/x" + e for e in (".html", ".txt", ".npz", ".raw", "")]
        got = subprocess.run(["git", "-C", str(self.root), "check-ignore", "--no-index", *made],
                             capture_output=True, text=True).stdout.split("\n")
        self.assertEqual(sorted(set(made) - set(got)), [])
        for n in ("configs/scraper_6p2.json",):         # and the settings can be tracked
            r = subprocess.run(["git", "-C", str(self.root), "check-ignore", "-q", "--no-index", n])
            self.assertEqual(r.returncode, 1)

    def test_unit_texts(self):
        s = (ROOT / "docs/scraper_6p2/daily3scraper.service.txt").read_text()
        t = (ROOT / "docs/scraper_6p2/daily3scraper.timer.txt").read_text()
        live = [x for x in (s + t).splitlines() if not x.startswith("#")]
        self.assertIn("Type=oneshot", live)
        self.assertFalse([x for x in live if x.startswith("Restart") or "--release" in x])
        self.assertTrue([x for x in live if x.startswith("ExecStart=") and x.endswith("--stage")])
        self.assertIn("TimeoutStartSec=infinity", live)  # the wait for an image has no end by time
        self.assertEqual([x for x in live if x.startswith("On")], ["OnCalendar=OWNER-TO-SET"])

    def test_not_a_real_stream(self):
        p = self.root / "daily3_current.json"
        m = json.loads(p.read_text())
        m["dataset_lineage_id"] = "practice-x-L001"
        p.write_text(json.dumps(m))
        self.assertEqual(self.stage(), 2)
        self.assertEqual(self.tr.asked, [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
