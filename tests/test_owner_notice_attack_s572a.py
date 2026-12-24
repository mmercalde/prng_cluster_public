#!/usr/bin/env python3
"""s572a: Claude attack tests on utils/owner_notice.py (g914a). Synthetic data, temp folders only.

test_RED_*  : a finding. It FAILS on g914a's module as delivered and passes once the finding is fixed.
test_HOLD_* : a property that holds; several kill mutants the shipped suite does not.

Run from a tree holding the two package files:
  OWNER_NOTICE_ROOT=<tree with utils/owner_notice.py> TFM_REPO=<main tree> python test_attack_s572a.py
S572A_FULL=1 runs the 8 x (200 + 200) concurrency size (about 50 s); the default is 8 x (25 + 25).
"""
import copy, json, os, resource, signal, socket, stat, subprocess, sys, tempfile, time, unittest
sys.dont_write_bytecode = True
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

_up = [p for p in Path(__file__).resolve().parents if (p / "pool_contract.py").is_file()]
REPO = Path(os.environ.get("TFM_REPO") or _up[0])
ROOT = Path(os.environ.get("OWNER_NOTICE_ROOT") or REPO)
sys.path.insert(0, str(ROOT))
sys.path.append(str(REPO))
from utils import owner_notice as ON  # noqa: E402
import pool_contract as PC  # noqa: E402

N = ON.OWNER_NOTICES_NAME
VID = "daily3-20261222T010203000000Z-abcdef012345"
VID2 = "daily3-20261220T040506000000Z-fedcba987654"
SHA = "b" * 64
UTC = "2026-12-22T01:02:03.000001Z"
SRC = dict.fromkeys(("official", "lottery_net", "lotterycorner", "lotteryextreme"), "no row")


def tgt(i=0, s="midday"):
    return {"date": str(date(2020, 1, 1) + timedelta(days=i)), "session": s}


def slot(i=0, s="midday"):
    return ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=tgt(i, s))


def waits(period=1):
    return ON.build_notice("IMAGE_WAITS", written_by="image_step", wait_since_utc=UTC, last_answer="HELD", period=period)


def ready(**k):
    return ON.build_notice("RELEASE_NOT_READY", written_by="release", **dict(dict(
        candidate_version_id=VID, arm_id="a", target=tgt(), state="PENDING"), **k))


def backlog(**k):
    return ON.build_notice("ERROR_BACKLOG_STATE_UNKNOWN", written_by="k4", **dict(dict(
        file="receipts.jsonl", fault="BAD_LINES", bad_lines=[1], seal_shown_by=None, seal_shown_keys=[],
        candidate_version_id=VID, candidate_keys=[]), **k))


def grade(ev, state="ERROR_SEAL_DAMAGED", **k):
    return dict(dict(arm_id="a", target=tgt(), grading_version_id=VID, grading_dataset_sha256="d" * 64,
                     state=state, damage={"evidence": ev}), **k)


def is_dir(fd):
    return stat.S_ISDIR(os.fstat(fd).st_mode)


def _child(role, p):
    """Process A: SIGKILLed instead of making the named sync."""
    real = os.fsync
    def f(fd):
        if role == "file" or is_dir(fd):
            os.kill(os.getpid(), signal.SIGKILL)
        return real(fd)
    os.fsync = f
    ON.append_owner_notice(p, slot(0))


def _worker(p, k, n, go):
    import random
    while not os.path.exists(go):
        time.sleep(0.005)
    jobs = [(k * n + i, "midday") for i in range(n)] + [(i, "evening") for i in range(n)]
    random.Random(k).shuffle(jobs)
    print(json.dumps([[*j, ON.append_owner_notice(p, slot(*j))] for j in jobs]))


def spawn(*a, **k):
    return subprocess.Popen([sys.executable, __file__, "--child", *map(str, a)], stdout=subprocess.PIPE, text=True,
                            env=dict(os.environ, OWNER_NOTICE_ROOT=str(ROOT), TFM_REPO=str(REPO)), **k)


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.p = self.d / N

    def path(self, name):
        (self.d / name).mkdir()
        return self.d / name / N

    def coded(self, fn, code, why=""):
        try:
            r = fn()
        except (ON.NoticeValidationError, ON.NoticeWriteError) as e:
            self.assertEqual((e.code, e.args), (code, (code,)), why)
            return e
        except Exception as e:
            self.fail(f"{why}: raw {type(e).__name__} instead of {code}")
        self.fail(f"{why}: returned {r!r} instead of {code}")

    def traced(self, p, n):
        ev, real = [], os.fsync
        def f(fd):
            ev.append("dir" if is_dir(fd) else "file")
            return real(fd)
        with mock.patch("os.fsync", f):
            return ON.append_owner_notice(p, n), ev

    def store(self, *recs):
        self.p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="ascii")
        return ON.read_owner_notices(self.p)


class Findings(Base):
    def test_RED_F1_one_deep_line_must_not_stop_reader_and_writer(self):
        self.p.write_bytes(b"[" * 100000 + b"]" * 100000 + b"\n")
        try:
            self.assertEqual(ON.read_owner_notices(self.p), [])
            self.assertTrue(ON.append_owner_notice(self.p, slot()))
        except RecursionError:
            self.fail("raw RecursionError: this file can no longer be read or appended to")

    def test_RED_F2_true_only_when_folder_entry_was_synced(self):
        c = spawn("dir", self.p); c.communicate()
        self.assertEqual(c.returncode, -signal.SIGKILL)
        r, ev = self.traced(self.p, slot(1))
        self.assertTrue(r)
        self.assertIn("dir", ev, f"True returned, syncs were {ev}: nobody ever synced the folder entry")

    def test_RED_F3_false_with_a_stale_sync_record(self):
        for _ in range(20):
            self.assertTrue(ON.append_owner_notice(self.p, slot(9)))
            ino = self.p.stat().st_ino
            self.p.unlink()
            c = spawn("dir", self.p); c.communicate()
            if self.p.stat().st_ino == ino:
                break
            self.p.unlink()
        else:
            self.skipTest("this filesystem did not reuse the inode")
        r, ev = self.traced(self.p, slot(0))
        self.assertIs(r, False)
        self.assertIn("dir", ev, f"'already there' answered, syncs were {ev}, for a file whose folder was never synced")

    def test_RED_F4_write_error_context_holds_no_path_or_text(self):
        with mock.patch("os.fsync", side_effect=OSError(5, "SECRET text", "/SECRET/path")):
            e = self.coded(lambda: ON.append_owner_notice(self.p, slot()), "NOTICE_WRITE_FAILED")
        self.assertNotIn("SECRET", repr(e.__context__) + str(e.__context__))

    def test_RED_F5_nested_values_in_read_lines_leak_on_output(self):
        base = ready().to_dict()
        v1 = PC.owner_notice_for_grade(grade([{"code": "LINE_NO_RECEIPT", "ledger_line": 1}]), written_by="grader")
        v1["damage"]["evidence"][0]["file"] = {"line_sha256": SHA, "grading_version_id": VID2}
        cases = {"v1 evidence.file": v1,
                 "v2 target": dict(base, target={"candidate_version_id": VID}),
                 "v2 resolves": dict(base, resolves={"x": {"candidate_version_id": VID}})}
        bad = []
        for name, rec in cases.items():
            try:
                o = json.dumps(ON.notice_for_output(self.store(rec)[0], released=False, practice=False))
            except ON.NoticeValidationError:
                continue
            bad += [name] if any(x in o for x in (VID, VID2, SHA)) else []
        self.assertEqual(bad, [])

    def test_RED_F6_raw_exceptions(self):
        deep = {}
        for _ in range(1000):
            deep = {"a": deep}
        tainted = self.store(dict(slot().to_dict(), written_by=["x"]))[0]
        q = self.path("q")
        cases = [("deep value", lambda: ON.build_notice("SLOT_NEVER_DRAWN", written_by="k4", target=deep), "NOTICE_BAD_RECORD"),
                 ("5000-digit period", lambda: ON.append_owner_notice(q, waits(10 ** 5000)), "NOTICE_BAD_RECORD"),
                 ("written_by list in a read line", lambda: ON.append_owner_notice(q, tainted), "NOTICE_BAD_RECORD"),
                 ("NUL in path", lambda: ON.append_owner_notice(f"{self.d}/a\0b/{N}", slot()), "NOTICE_BAD_PATH"),
                 ("NUL in read path", lambda: ON.read_owner_notices(f"{self.d}/a\0b/{N}"), "NOTICE_BAD_PATH"),
                 ("surrogate in path", lambda: ON.append_owner_notice(f"{self.d}/a\ud800/{N}", slot()), "NOTICE_BAD_PATH")]
        raw = []
        for name, fn, code in cases:
            try:
                fn(); raw.append(name + ": accepted")
            except (ON.NoticeValidationError, ON.NoticeWriteError) as e:
                self.assertEqual(e.code, code, name)
            except Exception as e:
                raw.append(f"{name}: {type(e).__name__}")
        self.assertEqual(raw, [])

    def test_RED_F7_fifo_swapped_in_after_the_check_must_not_hang(self):
        ON.append_owner_notice(self.p, slot())
        real, seen = ON._check_regular_or_absent, []
        def swap(path):
            st = real(path)
            if path == self.p:
                seen.append(1)
                if len(seen) == 2:
                    self.p.unlink(); os.mkfifo(self.p)
            return st
        class Hang(BaseException): pass
        def boom(*_): raise Hang
        old = signal.signal(signal.SIGALRM, boom); signal.alarm(3)
        try:
            with mock.patch.object(ON, "_check_regular_or_absent", swap):
                ON.append_owner_notice(self.p, slot(1))
        except Hang:
            self.fail("blocked in open() on a FIFO while holding the lock")
        except (ON.NoticeValidationError, ON.NoticeWriteError):
            pass
        finally:
            signal.alarm(0); signal.signal(signal.SIGALRM, old)

    def test_RED_F8_identity_check_on_append_is_loose_about_type(self):
        for v in (1.0, True):
            d = waits().to_dict(); d["identity"]["period"] = v
            n = self.store(d)[0]
            self.coded(lambda: ON.append_owner_notice(self.path(f"x{v}"), n), "NOTICE_BAD_RECORD", f"identity period {v!r}, body 1")

    @unittest.expectedFailure
    def test_RED_F9_label_error_context_frames_hold_the_version_id(self):
        """F9 stays a stated limit and caller rule (print the code, never locals); context holds StagedLabelError."""
        n = ready(candidate_version_id="SECRET-ID")
        e = self.coded(lambda: ON.notice_for_output(n, released=False, practice=False), "NOT_A_VERSION_NAME")
        held, tb = [], e.__context__.__traceback__ if e.__context__ else None
        while tb:
            held += [tb.tb_frame.f_code.co_name] if "SECRET-ID" in repr(tb.tb_frame.f_locals) else []
            tb = tb.tb_next
        self.assertEqual(held, [])


class Holds(Base):
    def test_HOLD_false_after_kill_syncs_file_and_folder(self):
        for role in ("file", "dir"):
            p = self.path(role)
            c = spawn(role, p); c.communicate()
            self.assertEqual(c.returncode, -signal.SIGKILL)
            self.assertEqual(self.traced(p, slot(0)), (False, ["file", "dir"]))

    def test_HOLD_new_notice_after_failed_folder_sync_in_same_process(self):
        real = os.fsync
        def f(fd):
            if is_dir(fd): raise OSError("x")
            return real(fd)
        with mock.patch("os.fsync", f):
            self.coded(lambda: ON.append_owner_notice(self.p, slot(0)), "NOTICE_WRITE_FAILED")
        self.assertEqual(self.traced(self.p, slot(1)), (True, ["file", "dir"]))

    def test_HOLD_concurrent_processes_and_a_reader(self):
        n = 200 if os.environ.get("S572A_FULL") else 25
        go = self.d / "go"
        ps = [spawn("work", self.p, k, n, go) for k in range(8)]
        go.touch()
        last = 0
        while any(c.poll() is None for c in ps) and last < 9 * n:
            got = len(ON.read_owner_notices(self.p)); self.assertGreaterEqual(got, last); last = got
        res = [r for c in ps for r in json.loads(c.communicate()[0])]
        wins = Counter((i, s) for i, s, ok in res if ok)
        self.assertEqual((len(res), len(wins), set(wins.values())), (16 * n, 9 * n, {1}))
        raw = self.p.read_bytes()
        ids = [json.dumps(json.loads(x)["identity"], sort_keys=True) for x in raw.decode("ascii").splitlines()]
        self.assertEqual((len(ids), len(set(ids)), b"TORN" in raw), (9 * n, 9 * n, False))

    def test_HOLD_special_files_refused_without_hanging(self):
        def boom(*_): raise RuntimeError('hang')
        old = signal.signal(signal.SIGALRM, boom); signal.alarm(5)
        try:
            for sfx in ("", ".lock"):
                for kind in ("fifo", "sock", "dir", "link", "dangling"):
                    p = self.path(kind + sfx); f = Path(str(p) + sfx)
                    if kind == "fifo": os.mkfifo(f)
                    elif kind == "dir": f.mkdir()
                    elif kind == "sock":
                        s = socket.socket(socket.AF_UNIX); self.addCleanup(s.close); s.bind(str(f))
                    else:
                        (p.parent / "t").touch(); f.symlink_to(p.parent / ("t" if kind == "link" else "none"))
                    self.coded(lambda: ON.append_owner_notice(p, slot()), "NOTICE_BAD_PATH", kind + sfx)
        finally:
            signal.alarm(0); signal.signal(signal.SIGALRM, old)

    def test_HOLD_dirty_files(self):
        good = json.dumps(slot().to_dict()).encode()
        for name, raw, already in (("bom", b"\xef\xbb\xbf" + good + b"\n", False), ("crlf", good + b"\r\n", True),
                                   ("not objects", b'[1]\n3\nnull\n"x"\n\n\0\n', False), ("torn", good, False),
                                   ("v1 without key", b'{"schema":"tfm.e2e.owner_notice.v1"}\n', False),
                                   ("nan", good[:-1] + b',"x":NaN}\n', False)):
            p = self.path(name.replace(" ", "")); p.write_bytes(raw)
            self.assertIs(ON.append_owner_notice(p, slot()), not already, name)
            self.assertTrue(p.read_bytes().startswith(raw), name)
            self.assertEqual(len(ON.read_owner_notices(p)), 1, name)

    def test_HOLD_short_write_then_retry(self):
        ON.append_owner_notice(self.p, slot())
        old = resource.getrlimit(resource.RLIMIT_FSIZE); h = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (self.p.stat().st_size + 50, old[1]))
            self.coded(lambda: ON.append_owner_notice(self.p, slot(1)), "NOTICE_WRITE_FAILED")
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, old); signal.signal(signal.SIGXFSZ, h)
        self.assertTrue(ON.append_owner_notice(self.p, slot(1)))
        self.assertEqual((len(ON.read_owner_notices(self.p)), self.p.read_bytes().count(ON.TORN_CLOSER)), (2, 1))

    def test_HOLD_interrupt_releases_the_lock(self):
        for exc in (KeyboardInterrupt, MemoryError):
            p = self.path(exc.__name__); ON.append_owner_notice(p, slot())
            with mock.patch("os.fsync", side_effect=exc):
                if exc is MemoryError:  # row B209: a memory error is the fixed write failure
                    self.coded(lambda: ON.append_owner_notice(p, slot(1)), "NOTICE_WRITE_FAILED")
                else:
                    with self.assertRaises(exc):
                        ON.append_owner_notice(p, slot(1))
            self.assertIs(ON.append_owner_notice(p, slot(1)), False)
            self.assertEqual(len(ON.read_owner_notices(p)), 2)

    def test_HOLD_cut_list_never_hides_another_file(self):
        a = list(range(1, 1003))
        ON.append_owner_notice(self.p, backlog(bad_lines=a))
        self.assertIs(ON.append_owner_notice(self.p, backlog(bad_lines=a[:-1] + [5000])), False)
        for k in (dict(file="floor.jsonl"), dict(file="Receipts.jsonl"), dict(seal_shown_by="x.jsonl"),
                  dict(fault="CANNOT_OPEN"), dict(candidate_version_id=VID2), dict(bad_lines=a + [1003])):
            self.assertIs(ON.append_owner_notice(self.p, backlog(**dict(dict(bad_lines=a), **k))), True, k)

    def test_HOLD_v1_bytes_of_pool_contract(self):
        item = {"code": "CHECKED_GRADE_SEEN", "ledger_line": 2, "line_sha256": SHA, "grading_version_id": VID2,
                "grading_dataset_sha256": SHA, "state": "GRADED_HIT"}
        for code, st in (("SEAL_DAMAGED", "ERROR_SEAL_DAMAGED"), ("SEAL_DAMAGED_AFTER_FINAL_GRADE", "GRADED_HIT"),
                         ("SEAL_LOSS_SEEN_COUNT_UNSETTLED", None)):
            p, g = self.path(code), grade([item], st)
            v1 = PC.owner_notice_for_grade(g, written_by="grader", code=code)
            PC.append_owner_notice(p, v1); raw = p.read_bytes()
            self.assertEqual([x.to_dict() for x in ON.read_owner_notices(p)], [v1])
            n = ON.owner_notice_for_grade(g, written_by="release", code=code)
            self.assertIs(ON.append_owner_notice(p, n), False, code)
            self.assertEqual((p.read_bytes(), n["message"]), (raw, v1["message"]))
            self.assertIs(ON.append_owner_notice(p, ON.owner_notice_for_grade(
                dict(g, grading_dataset_sha256="e" * 64), written_by="grader", code=code)), True)

    def test_HOLD_stored_identity_must_match_the_body(self):
        d = slot().to_dict(); d["identity"]["target"] = tgt(5)
        n = self.store(d)[0]
        self.coded(lambda: ON.append_owner_notice(self.path("y"), n), "NOTICE_BAD_RECORD")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        a = sys.argv[2:]
        _worker(Path(a[1]), int(a[2]), int(a[3]), a[4]) if a[0] == "work" else _child(a[0], Path(a[1]))
    else:
        unittest.main()
