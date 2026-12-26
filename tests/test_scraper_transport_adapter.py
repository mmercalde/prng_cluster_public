#!/usr/bin/env python3
"""Tests of utils/scraper_transport_adapter.py and of its place in daily3_scraper.py: the scraper
against the real FetchRun. Everything is made up and lies in a temporary folder (the Base of
tests/test_scraper_u4.py); the sender is a stand-in, and the real one ends the test if called."""
import contextlib
import io
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import daily3_scraper as X                                      # noqa: E402
import test_scraper_u4 as U                                     # noqa: E402
from test_scraper_u4 import COR, D, E, EXT, HOSTS, M, NET, O, PATHS, at  # noqa: E402
from utils import scraper_config as C                           # noqa: E402
from utils import scraper_fetch_transport as T                  # noqa: E402
from utils import scraper_sources as S                          # noqa: E402
from utils import scraper_transport_adapter as A                # noqa: E402

ROBOTS = "/robots.txt"
LIMITS = {"user_agent": "made-up", "min_gap_seconds": 7, "run_request_cap": 21, "host_request_cap": 11,
          "timeout_seconds": 12, "max_retries": 2, "backoff_start_seconds": 6,
          "backoff_ceiling_seconds": 50, "retry_after_limit_seconds": 110, "max_page_bytes": 1000,
          "request_deadline_seconds": 31, "crawl_delay_limit_seconds": 55,
          "requests_at_once_per_host": 1}
NAMES = {"user_agent": "user_agent", "min_gap_seconds": "per_host_gap_seconds",
         "run_request_cap": "run_request_cap", "host_request_cap": "host_request_cap",
         "timeout_seconds": "timeout_seconds", "max_retries": "max_retries",
         "backoff_start_seconds": "backoff_start_seconds",
         "backoff_ceiling_seconds": "backoff_ceiling_seconds",
         "retry_after_limit_seconds": "retry_after_limit_seconds",
         "max_page_bytes": "max_body_bytes", "request_deadline_seconds": "request_deadline_seconds",
         "crawl_delay_limit_seconds": "crawl_delay_limit_seconds"}


class FakeClock:
    """The transport's clock over the clock of the scraper's tests."""

    def __init__(self, clock):
        self.clock = clock

    def monotonic(self):
        return float(self.clock.t)

    def utc_now(self):
        return datetime.fromtimestamp(self.clock.t, timezone.utc)


class Site:
    """The stand-in sender. An answer is bytes (200), a status, (status, headers, body), an
    exception, or a list of these, one for each request to that address."""

    def __init__(self, clock, pages):
        self.clock, self.pages, self.sent = clock, dict(pages), []

    def __call__(self, host, path, agent, timeout, max_bytes, deadline):
        self.sent.append((host, path, self.clock.t))
        self.args = (agent, timeout, max_bytes, deadline)
        x = self.pages.get((host, path), 404)
        if isinstance(x, list):
            x = x.pop(0) if len(x) > 1 else x[0]
        self.clock.t += 1
        if isinstance(x, BaseException):
            raise x
        status, head, body = x if isinstance(x, tuple) else (x, (), b"") if isinstance(x, int) \
            else (200, (), x)
        return T.SendResponse(status, tuple(head), body)

    def asked(self, host=None):
        return [(h, p) for h, p, _ in self.sent if host in (None, h)]


class Base(U.Base):
    def setUp(self):
        super().setUp()
        p = mock.patch.object(T.HttpsSender, "__call__", side_effect=U.NoNet("the real sender"))
        self.real = p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        self.assertEqual(self.real.call_count, 0)

    def go(self, *args, pages=None, cfg=None):
        self.site = Site(self.clock, {**self.pages, **(pages or {})})
        ad = A.TransportAdapter(send=self.site, clock=FakeClock(self.clock), sleep=self.clock.sleep)
        return self.run_it(*args, transport=ad, cfg=cfg)

    def log(self, dry=False):
        text = (self.runs(dry)[-1] / "request_log.jsonl").read_text()
        return [json.loads(x) for x in text.splitlines()]

    def outcomes(self):
        return {(p["source"], i): p["outcome"] for i, p in enumerate(self.report()["pages"])}

    def details(self):
        return [p["detail"] for p in self.report()["pages"]]


class TestMappings(Base):
    def run_of(self, answers, **limits):
        self.site = Site(self.clock, answers)
        ad = A.TransportAdapter(self.site, FakeClock(self.clock), self.clock.sleep)
        return ad.open_run({**LIMITS, **limits}, tuple(k for k in answers if k[1] != ROBOTS))

    def test_each_setting_by_name_and_value(self):
        got = A.fetch_settings(LIMITS, (("a.example", "/x"), ("b.example", "/y")))
        for k, name in NAMES.items():
            self.assertEqual(getattr(got, name), LIMITS[k], k)
        self.assertEqual(got.allowed_pages, (T.AllowedPage("a.example", "/x"), T.AllowedPage("b.example", "/y")))
        self.assertEqual(len(NAMES) + 1, len(T.FetchSettings.__dataclass_fields__))
        cfg = self.config()
        self.assertEqual(set(cfg["limits"]), set(LIMITS))        # no setting is left behind

    def test_the_sender_gets_the_settings(self):
        self.run_of({("a.example", "/x"): b"p"}).fetch("a.example", "/x")
        self.assertEqual(self.site.args, ("made-up", 12.0, 1000, 31.0))

    def test_a_page(self):
        run = self.run_of({("a.example", "/x"): b"body"})
        t0 = self.clock.t
        got = run.fetch("a.example", "/x")
        # robots at t0 (1 s), 7 s gap, the page at t0 + 8: that request's time, not the end
        self.assertEqual((got.ok, got.request_time, got.body, got.code), (True, t0 + 8, b"body", None))
        self.assertTrue(S.good_time(got.request_time, t0, self.clock.t))
        self.assertEqual(run.records(), [
            {"host": "a.example", "path": ROBOTS, "status": 404, "time": t0, "bytes": 0},
            {"host": "a.example", "path": "/x", "status": 200, "time": t0 + 8, "bytes": 4}])

    def test_each_failure_is_an_outcome(self):
        at_page = ("a.example", "/x")
        for answer, code in ((404, T.BAD_STATUS), (T.SendTLSError(), T.TLS_ERROR),
                             (T.SendBodyTooLarge(bytes_received=1001), T.BODY_TOO_LARGE),
                             (b"x" * 1001, T.BODY_TOO_LARGE), (RuntimeError("731"), T.SEND_FAILED),
                             (T.SendDeadlineExceeded(), T.REQUEST_TOO_LONG),
                             ((302, (("Location", "/z"),), b""), T.REDIRECT_NOT_LISTED)):
            with self.subTest(code, a=str(type(answer))):
                run, t0 = self.run_of({at_page: answer}), self.clock.t
                got = run.fetch(*at_page)
                self.assertEqual((got.ok, got.body, got.code), (False, None, code))
                self.assertEqual(got.request_time, t0 + 8)       # of the request that failed
                self.assertRegex(got.code, S._CODE_RE)
        self.assertEqual([r["bytes"] for r in run.records()], [0, 0])

    def test_the_same_path_on_another_host_is_another_page(self):
        run = self.run_of({("a.example", "/x"): (302, (("Location", "https://b.example/x"),), b""),
                           ("b.example", "/x"): b"p"})
        got = run.fetch("a.example", "/x")
        self.assertEqual((got.ok, got.body, got.code), (False, None, A.REDIRECTED))
        self.assertEqual(got.request_time, run.records()[-1]["time"])
        self.assertTrue(run.fetch("b.example", "/x").ok)

    def test_a_failure_without_a_request_has_the_time_of_now(self):
        run = self.run_of({("a.example", "/x"): b"p", ("a.example", "/y"): b"p"}, host_request_cap=2)
        run.fetch("a.example", "/x")
        self.clock.t += 100
        got = run.fetch("a.example", "/y")
        self.assertEqual((got.code, got.request_time), (T.HOST_CAP_REACHED, self.clock.t))
        self.assertEqual(run.fetch("c.example", "/x").code, T.NOT_LISTED)
        self.assertEqual(len(run.records()), 2)

    def test_a_refused_setting_is_a_config_error_without_a_chain(self):
        with self.assertRaises(C.ConfigError) as cm:
            self.run_of({("a.example", "/x"): b"p"}, user_agent="a#b")
        self.assertEqual(cm.exception.problems, ("transport.INVALID_USER_AGENT",))
        self.assertIsNone(cm.exception.__context__)

    def test_the_defaults_are_the_real_parts(self):
        with mock.patch.object(T, "open_fetch_run") as m:
            A.TransportAdapter().open_run(LIMITS, (("a.example", "/x"),))
        kw = m.call_args.kwargs
        with self.assertRaises(U.NoNet):                        # the real sender, stopped by setUp
            kw["send"]("a.example", "/x")
        self.real.reset_mock()
        self.assertIs(type(kw["clock"]), T.SystemClock)
        self.assertIs(A.TransportAdapter()._sleep, A.time.sleep)


class TestNothingSent(Base):
    def command(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(X, "REPO", self.root):
            rc = X.main(["--root", str(self.root), *args])       # no env: as on the command line
        return rc, out.getvalue()

    def test_every_command_with_the_committed_settings(self):
        cfg = U.ROOT / X.CONFIG_REL
        before = self.files()
        for args, want, text in (
                ([], 0, "[dry-run] PLAN_ONLY: 0 page(s); nothing is fetched. Not set: "),
                (["--withhold", NET], 0, "[dry-run] PLAN_ONLY"),
                (["--stage"], 2, "[scraper] SETTINGS_NOT_SET: "),
                (["--json"], 2, "[scraper] OLD_OPTION_REFUSED"), (["--nope"], 2, "[scraper] BAD_OPTION"),
                (["--compare", str(self.root)], 2, "[scraper] REPORT_NOT_READ")):
            with self.subTest(args):
                rc, out = self.command("--config", str(cfg), *args)
                self.assertEqual(rc, want)
                self.assertTrue(out.startswith(text), out)
                if "Not set" in text or "SETTINGS" in text:
                    self.assertIn("limits.user_agent", out)
        self.assertEqual(self.files(), before)

    def test_committed_values(self):
        o = json.loads((U.ROOT / X.CONFIG_REL).read_text())
        lim = o["limits"]
        self.assertEqual([lim[k] for k in C.RULED_WAITS], [5, 60, 120, 60])
        self.assertEqual([lim[k] for k in (*C.UNSET_LIMITS, "user_agent")], [None] * 6)
        self.assertEqual({(v["host"], len(v["pages"])) for v in o["sources"].values()}, {(None, 0)})
        self.assertEqual(o["stage_image_look_seconds"], 900)

    def test_main_hands_the_adapter_over(self):
        """The run gets the real adapter and no stager; its go() is not called here."""
        (self.root / "c.json").write_text(json.dumps(self.config()))
        seen = []

        class Run(X.Run):
            def go(self):
                seen.append(self.env)
                return 0
        with mock.patch.object(X, "Run", Run):
            self.assertEqual(self.command("--config", str(self.root / "c.json"))[0], 0)
        self.assertIs(type(seen[0].transport), A.TransportAdapter)
        self.assertIsNone(seen[0].stager)
        # so --stage still stops there
        rc, out = self.command("--config", str(self.root / "c.json"), "--stage")
        self.assertEqual((rc, out), (2, "[scraper] STAGER_NOT_LANDED\n"))

    def test_a_setting_the_transport_refuses_leaves_no_intent_line(self):
        def path(c):
            c["sources"][NET]["pages"][0]["path"] = "//x/y"

        def agent(c):
            c["limits"]["user_agent"] = "caf\xe9"

        def backoff(c):
            c["limits"].update(max_retries=1, backoff_start_seconds=20, backoff_ceiling_seconds=10)

        def host(c):
            c["sources"][NET]["host"] = "1.2.3.4"
        for change, code in ((path, T.INVALID_PATH), (agent, T.INVALID_USER_AGENT),
                             (backoff, T.INVALID_BACKOFF), (host, T.INVALID_HOST)):
            for args in ([], ["--stage"]):
                with self.subTest(code, args=args):
                    cfg = self.config()
                    change(cfg)
                    self.assertEqual(self.go(*args, cfg=cfg), 2)
                    self.assertEqual(self.out.getvalue().splitlines()[-1],
                                     f"[scraper] CONFIG_REFUSED: transport.{code}")
                    self.assertEqual(self.site.sent, [])
                    self.assertFalse((self.root / "predictions").exists())
                    self.assertFalse((self.root / "data").exists())


    def test_the_second_retry_cannot_be_shortened(self):
        """Beta R1, Q4: with a ceiling of 5 the second retry waited 5 s, not 10."""
        for start, ceiling, retries, ok in ((5, 9, 2, False), (30, 59, 2, False), (5, 10, 2, True),
                                            (5, 5, 1, True)):
            with self.subTest(start=start, ceiling=ceiling, retries=retries):
                cfg = self.config()
                cfg["limits"].update(backoff_start_seconds=start, backoff_ceiling_seconds=ceiling, max_retries=retries)
                if ok:
                    C.parse_config(json.dumps(cfg).encode())
                    continue
                with self.assertRaises(C.ConfigError) as cm:
                    C.parse_config(json.dumps(cfg).encode())
                self.assertEqual(cm.exception.problems, ("limits.backoff_ceiling_seconds",))

    def test_the_preview_shows_the_limits(self):
        """Beta R1, Q4: what is asked for, how often and how fast, before the first real read."""
        cfg = self.config()
        cfg["limits"].update(user_agent=None, host_request_cap=None, backoff_start_seconds=7)
        self.assertEqual(self.go(cfg=cfg), 0)
        lines = self.out.getvalue().splitlines()
        for want in ("run_request_cap: 20", "host_request_cap: NOT SET", "timeout_seconds: 10",
                     "request_deadline_seconds: 30", "min_gap_seconds: 5", "max_retries: 2",
                     "retry_after_limit_seconds: 120", "crawl_delay_limit_seconds: 60", "user_agent: NOT SET"):
            self.assertIn("[dry-run]   limits." + want, lines)
        self.assertEqual(len([x for x in lines if "limits." in x[:20]]), len(cfg["limits"]))
        self.assertEqual(lines[-1], "[dry-run]   waits before a retry, in seconds: 7, then 14")
        self.assertEqual(self.site.sent, [])
        cfg["limits"].update(user_agent="made-up text")
        self.assertEqual(self.go(cfg=cfg), 0)
        self.assertIn("[dry-run]   limits.user_agent: set", self.out.getvalue().splitlines())
        self.assertNotIn("made-up text", self.out.getvalue())


class TestWaitsAcrossRuns(Base):
    """Beta R1, Q4: a second run forgot what the site had asked of the first."""
    SLOW = {(HOSTS[O], ROBOTS): b"User-agent: *\nCrawl-delay: 60\n"}

    def setUp(self):
        super().setUp()
        self.file = self.root / "data/dataset_staging/marks/host_waits.json"

    def pause(self, host=HOSTS[O], pages=None):
        """Seconds between the end of the last request to the host and its first in a new run."""
        end = [t for h, _, t in self.site.sent if h == host][-1] + 1
        self.assertEqual(self.go(pages=self.SLOW if pages is None else pages), 0)
        return [t for h, _, t in self.site.sent if h == host][0] - end

    def test_a_crawl_delay_holds_for_the_next_run(self):
        self.assertEqual(self.go(pages=self.SLOW), 0)
        self.assertEqual(self.pause(), 60)
        self.assertEqual(self.file.stat().st_mode & 0o777, 0o600)
        end = [t for h, _, t in self.site.sent if h == HOSTS[O]][-1] + 1
        self.assertEqual(self.go("--stage", pages=self.SLOW), 0)       # a stage shares the file
        self.assertEqual([t for h, _, t in self.site.sent if h == HOSTS[O]][0] - end, 60)

    def test_a_run_killed_inside_a_request_keeps_the_wait(self):
        """Read s852a: the next run asked the same site 0 s after the killed request was sent."""
        class Killed(BaseException):
            pass
        k, real = (HOSTS[O], PATHS[O]), A.G.write_durable

        def write(path, data, *a):                  # nothing reaches the disk after the kill
            if self.dead:
                raise Killed
            return real(path, data, *a)

        def killed(site, host, path, *a):
            if (host, path) == k:
                self.dead, self.sent_at = True, self.clock.t
                raise Killed
            return answer(site, host, path, *a)
        self.dead, answer = False, Site.__call__
        with mock.patch.object(Site, "__call__", killed), mock.patch.object(A.G, "write_durable", write), \
                self.assertRaises(Killed):
            self.go(pages=self.SLOW)
        self.dead = False
        self.assertEqual(self.go(pages=self.SLOW), 0)
        self.assertEqual([t for h, _, t in self.site.sent if h == HOSTS[O]][0] - self.sent_at, 60)

    def test_a_run_cap_of_one_keeps_the_gap(self):
        self.cfg["limits"]["run_request_cap"] = 1
        self.assertEqual(self.go(pages={}), 0)
        self.assertEqual((self.pause(pages={}), self.pause(pages={})), (5, 5))
        self.assertEqual(self.pause(), 5)                       # its crawl delay is read here
        self.assertEqual((self.pause(), len(self.site.sent)), (60, 1))

    def test_an_open_retry_after_holds(self):
        for asked, kept in (("100", 100), ("999", 120)):        # longer than the limit: the limit
            with self.subTest(asked):
                self.file.unlink(missing_ok=True)
                self.cfg["limits"]["max_retries"] = 0
                late = {(HOSTS[EXT], PATHS[EXT]): (429, (("Retry-After", asked),), b"")}
                self.assertEqual(self.go(pages=late), 0)
                self.assertEqual(self.pause(HOSTS[EXT], {}), kept)

    def test_a_crawl_delay_above_the_limit_holds_as_the_limit(self):
        slow = {(HOSTS[EXT], ROBOTS): b"User-agent: *\nCrawl-delay: 900\n"}
        self.assertEqual(self.go(pages=slow), 0)
        self.assertEqual(self.pause(HOSTS[EXT], slow), 60)

    def test_missing_unreadable_and_a_clock_set_back(self):
        def first(text):
            if text is None:
                self.file.unlink(missing_ok=True)
            else:
                self.file.write_text(text)
            t0 = self.clock.t
            self.assertEqual(self.go(), 0)
            return self.site.sent[0][2] - t0
        self.assertEqual(first(None), 0)
        good = {"schema": A._HostWaits.SCHEMA}
        for text in ("", "{", "[]", "{}", "[" * 100000, json.dumps(good), json.dumps({**good, "until": {HOSTS[O]: "x"}}),
                     json.dumps({**good, "until": {HOSTS[O]: float("nan")}}), json.dumps({**good, "until": {HOSTS[O]: 10**400}}),
                     json.dumps({**good, "until": {HOSTS[O]: self.clock.t + 10**7}})):
            with self.subTest(text[:80]):
                self.assertEqual(first(text), 120)
        self.assertEqual(first(json.dumps({**good, "until": {HOSTS[O]: self.clock.t - 1}})), 0)

    def test_a_wait_is_on_disk_before_it_is_waited_for(self):
        k = (HOSTS[O], PATHS[O])
        seen = []
        self.clock.on_sleep = lambda c: seen.append(json.loads(self.file.read_text())["until"].get(HOSTS[O]))
        self.go(pages={k: [(429, (("Retry-After", "90"),), b""), self.pages[k]]})
        self.assertIn([t for h, p, t in self.site.sent if (h, p) == k][1], seen)

    def test_a_file_that_cannot_be_written_asks_nothing(self):
        self.file.mkdir(parents=True)
        self.assertEqual(self.go(), 4)
        self.assertEqual((self.site.sent, self.known()), ([], []))


class TestOnlyThisRunsPages(Base):
    def test_a_redirect_reaches_no_withheld_or_not_due_source(self):
        """Beta R1, Q4: lotteryextreme was asked, robots.txt and page, though withheld or not due."""
        to_ext = {(HOSTS[NET], PATHS[NET]): (302, (("Location", f"https://{HOSTS[EXT]}{PATHS[EXT]}"),), b""),
                  (HOSTS[COR], ROBOTS): (302, (("Location", f"https://{HOSTS[EXT]}{ROBOTS}"),), b"")}
        self.clock.t = at(M(3), 3600)                           # before the 24-hour wait
        self.assertEqual(self.go(pages=to_ext), 0)
        self.assertEqual(self.site.asked(HOSTS[EXT]), [])
        self.assertNotIn(EXT, {p["source"] for p in self.report(dry=True)["pages"]})
        self.clock.t = at(E(4), 1800)
        self.assertEqual(self.go("--withhold", EXT, pages=to_ext), 0)
        self.assertEqual(self.site.asked(HOSTS[EXT]), [])
        rep = {p["source"]: p["detail"] for p in self.report(dry=True)["pages"]}
        self.assertEqual((rep[NET], rep[COR], rep[EXT]),
                         (T.REDIRECT_NOT_LISTED, T.ROBOTS_UNREADABLE, "WITHHELD"))


class TestCommandWithBoth(U.RealStage):
    def test_the_real_transport_and_the_real_stage_reach_one_run(self):
        """main() as the command line calls it: only the sender, the clock and the output are stand-ins."""
        (self.root / "configs").mkdir()                          # the real stage reads them there too
        (self.root / X.CONFIG_REL).write_text(json.dumps(self.config()))
        site, real_env, envs, text = Site(self.clock, self.pages), X.Env, [], io.StringIO()
        adapter = A.TransportAdapter(send=site, clock=FakeClock(self.clock), sleep=self.clock.sleep)

        def env(**given):
            envs.append(real_env(now=self.clock, sleep=self.clock.sleep, out=text, **given))
            return envs[-1]
        with mock.patch.object(X, "Env", env), mock.patch.object(X, "REPO", self.made_up_repo()), \
                mock.patch.object(A, "TransportAdapter", lambda: adapter), \
                mock.patch.object(T.HttpsSender, "__call__", side_effect=U.NoNet("the real sender")) as real, \
                contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            rc = X.main(["--root", str(self.root), "--stage"])
        self.assertEqual((rc, real.call_count, len(site.sent)), (0, 0, 9), text.getvalue())
        self.assertIs(envs[0].transport, adapter)
        self.assertIs(type(envs[0].stager), U.SR.RealStager)
        self.assertEqual(set(X.read_authority(self.root)["newest"]), set(U.STORED + self.ALL))


class TestScraperOnTheRealRun(Base):
    def test_a_good_stage(self):
        self.assertEqual(self.go("--stage"), 0)
        self.assertEqual(self.staged(), [E(3), M(3), E(4), M(4)])
        self.assertEqual(self.details(), [None] * 5)
        # one robots read for each host, then its pages, in the order of the plan
        self.assertEqual(self.site.asked(), [
            (HOSTS[O], ROBOTS), (HOSTS[O], PATHS[O]), (HOSTS[NET], ROBOTS), (HOSTS[NET], PATHS[NET]),
            (HOSTS[COR], ROBOTS), (HOSTS[COR], PATHS[COR] + "/midday"),
            (HOSTS[COR], PATHS[COR] + "/evening"), (HOSTS[EXT], ROBOTS), (HOSTS[EXT], PATHS[EXT])])
        # the log: one row for each request sent, in order, with its time
        log = self.log()
        self.assertEqual([(r["host"], r["path"], r["time"]) for r in log], self.site.sent)
        self.assertEqual([r["status"] for r in log], [404, 200] * 3 + [200, 404, 200])
        self.assertEqual([r["bytes"] for r in log if r["path"] != ROBOTS],
                         [len(self.pages[k]) for k in self.site.asked() if k[1] != ROBOTS])
        self.assertEqual(self.report("run_report")["requests"], 9)

    def test_gap(self):
        self.go("--stage")
        for h in HOSTS.values():
            t = [x[2] for x in self.site.sent if x[0] == h]
            self.assertTrue(all(b - a == 6 for a, b in zip(t, t[1:])), t)   # 1 s answer, 5 s gap

    def test_request_time_is_the_pages_own(self):
        got = []
        real = D.decide
        with mock.patch.object(D, "decide", lambda i: got.append(i) or real(i)):
            self.go("--stage")
        self.assertEqual([u.request_time for u in got[0].units],
                         [t for _, p, t in self.site.sent if p != ROBOTS])

    def test_run_cap(self):
        self.cfg["limits"]["run_request_cap"] = 4
        self.assertEqual(self.go("--stage"), 0)
        self.assertEqual(len(self.site.sent), 4)
        self.assertEqual(self.details(), [None, None] + [T.RUN_CAP_REACHED] * 3)
        self.assertEqual(len(self.log()), 4)

    def test_host_cap(self):
        self.cfg["limits"]["host_request_cap"] = 2
        self.assertEqual(self.go("--stage"), 0)
        self.assertEqual(self.details(), [None, None, None, T.HOST_CAP_REACHED, None])

    def test_robots(self):
        self.go("--stage", pages={(HOSTS[NET], ROBOTS): b"User-agent: *\nDisallow: /daily-3\n",
                                  (HOSTS[COR], ROBOTS): b"User-agent: *\nCrawl-delay: 20\n",
                                  (HOSTS[EXT], ROBOTS): b"User-agent: *\nCrawl-delay: 61\n"})
        self.assertEqual(self.details(), [None, T.ROBOTS_DISALLOWED, None, None, T.CRAWL_DELAY_TOO_LONG])
        self.assertEqual(self.site.asked(HOSTS[NET]) + self.site.asked(HOSTS[EXT]),
                         [(HOSTS[NET], ROBOTS), (HOSTS[EXT], ROBOTS)])
        t = [x[2] for x in self.site.sent if x[0] == HOSTS[COR]]
        self.assertEqual([b - a for a, b in zip(t, t[1:])], [21, 21])

    def test_redirect_out_of_the_list(self):
        self.go("--stage", pages={(HOSTS[NET], PATHS[NET]): (302, (("Location", "/other"),), b"")})
        self.assertEqual(self.details(), [None, T.REDIRECT_NOT_LISTED, None, None, None])
        self.assertNotIn("/other", json.dumps(self.log()))
        self.assertNotIn((HOSTS[NET], "/other"), self.site.asked())

    def test_redirect_to_another_listed_page_is_a_page_failure(self):
        """The page that answered is another one: it is not read under the name that was asked."""
        mid, eve = PATHS[COR] + "/midday", PATHS[COR] + "/evening"
        self.assertEqual(self.go("--stage", pages={(HOSTS[COR], mid): (302, (("Location", eve),), b"")}), 0)
        self.assertEqual(self.details(), [None, None, A.REDIRECTED, None, None])
        self.assertEqual(self.notices(), [])                    # no false BACKUP_DIFFERS
        self.assertEqual(self.staged(), [E(3), M(3), E(4), M(4)])
        self.assertEqual([r["path"] for r in self.log() if r["host"] == HOSTS[COR]],
                         [ROBOTS, mid, eve, eve])                # the log shows what was sent

    def test_two_sites_that_redirect_midday_to_evening_stage_nothing(self):
        """Attack l150a, B1 case E: two sites agreed on a wrong value, and it was staged."""
        self.clock.t = at(E(4), 2 * 86400)
        self.cfg["sources"][NET]["pages"] = [
            {"path": f"{PATHS[NET]}/{s}", "from": "2030-01-01", "to": None, "session": s} for s in D.SESSIONS]
        for s in D.SESSIONS:
            self.pages[(HOSTS[NET], f"{PATHS[NET]}/{s}")] = self.pages[(HOSTS[COR], f"{PATHS[COR]}/{s}")]
        bad = {(HOSTS[O], PATHS[O]): 403}
        with mock.patch.dict(S.PARSERS, {NET: S.PARSERS[COR]}):
            for src in (NET, COR):
                bad[(HOSTS[src], PATHS[src] + "/midday")] = (302, (("Location", PATHS[src] + "/evening"),), b"")
            self.assertEqual(self.go("--stage", pages=bad), 0)
        self.assertEqual(self.details().count(A.REDIRECTED), 2)
        self.assertEqual([c for c in self.stager.calls if c.rows], [])

    def test_a_program_fault_is_no_page_failure(self):
        """Only the transport's own coded errors are outcomes; anything else stops the run."""
        with mock.patch.object(T.FetchRun, "fetch", side_effect=RuntimeError("SECRET-731")):
            self.assertEqual(self.go("--stage"), 4)
        self.assertEqual(self.report("run_report")["code"], "INTAKE_ABORTED")
        self.assertNotIn("SECRET", self.out.getvalue() + json.dumps(self.report("run_report")))

    def test_error_status_and_size(self):
        self.cfg["limits"]["max_page_bytes"] = 2000
        self.go("--stage", pages={(HOSTS[NET], PATHS[NET]): 403, (HOSTS[EXT], PATHS[EXT]): b"7" * 2001})
        self.assertEqual(self.details(), [None, T.BAD_STATUS, None, None, T.BODY_TOO_LARGE])
        self.assertEqual(len(self.site.asked(HOSTS[NET])), 2)    # neither is asked again
        self.assertEqual(len(self.site.asked(HOSTS[EXT])), 2)
        self.assertEqual([(r["status"], r["bytes"]) for r in self.log() if r["path"] == PATHS[EXT]],
                         [(403, 0), (None, 2001)])               # NET and EXT share the path text

    def test_retry_and_its_waits(self):
        k = (HOSTS[NET], PATHS[NET])
        self.go("--stage", pages={k: [503, T.SendTimeout(), self.pages[k]]})
        self.assertEqual(self.details(), [None] * 5)
        t = [x[2] for x in self.site.sent if x[:2] == k]
        self.assertEqual([b - a for a, b in zip(t, t[1:])], [6, 11])        # 5 s, then 10 s
        self.assertEqual([r["status"] for r in self.log() if r["host"] == HOSTS[NET]], [404, 503, None, 200])

    def test_retry_after(self):
        net, ext = (HOSTS[NET], PATHS[NET]), (HOSTS[EXT], PATHS[EXT])
        self.go("--stage", pages={net: [(429, (("Retry-After", "120"),), b""), self.pages[net]],
                                  ext: (429, (("Retry-After", "121"),), b"")})
        self.assertEqual(self.details(), [None] * 4 + [T.RETRY_AFTER_TOO_LONG])
        t = [x[2] for x in self.site.sent if x[:2] == net]
        self.assertEqual(t[1] - t[0], 121)
        self.assertEqual(len(self.site.asked(HOSTS[EXT])), 2)

    def test_a_closed_host_does_not_close_another(self):
        k = (HOSTS[COR], PATHS[COR] + "/midday")
        self.go("--stage", pages={k: (429, (("Retry-After", "999"),), b"")})
        self.assertEqual(self.details(), [None, None] + [T.RETRY_AFTER_TOO_LONG] * 2 + [None])
        self.assertEqual(self.site.asked(HOSTS[COR]), [(HOSTS[COR], ROBOTS), k])

    def test_a_stop_in_between(self):
        self.assertEqual(self.go("--stage", pages={(HOSTS[COR], ROBOTS): KeyboardInterrupt()}), 4)
        rep = self.report("run_report")
        self.assertEqual((rep["code"], rep["failed"]), ("INTAKE_ABORTED", True))
        self.assertEqual([(r["host"], r["path"], r["time"]) for r in self.log()], self.site.sent)
        self.assertEqual(len(self.site.sent), 5)
        self.assertEqual(self.known_keys(), {})                  # the intent stays open
        self.assertEqual({p.name for p in self.runs()[-1].iterdir()}, {"request_log.jsonl", "run_report.json"})

    def test_a_dry_run_too(self):
        self.assertEqual(self.go(), 0)
        self.assertEqual([(r["host"], r["path"], r["time"]) for r in self.log(dry=True)], self.site.sent)
        self.assertEqual(self.stager.calls, [])

    def test_no_page_text_in_log_report_or_output(self):
        self.go("--stage", pages={(HOSTS[NET], PATHS[NET]): RuntimeError("SECRET-731")})
        self.assertEqual(self.details()[1], T.SEND_FAILED)
        self.assertNotIn("SECRET", self.out.getvalue() + json.dumps([self.log(), self.report()]))


if __name__ == "__main__":
    unittest.main(verbosity=1)
