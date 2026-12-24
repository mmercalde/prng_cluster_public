#!/usr/bin/env python3
"""s581a: Claude attack 2 tests on utils/owner_notice.py (adapted for fix round 2, g918a). Synthetic data, temp folders only.

test_FAULT_A1_* / A3_* : fixed in round 2 (pass).
test_FAULT_A2_* / A4_* : pinned stated limits (strict expectedFailure).
test_KEEP_*            : ten properties from s581a unchanged in what they assert.
Round2Checks           : depth edge 128/129, string-escaped brackets, later-step resource errors, uncovered A3 spellings pin.
"""
import errno, fcntl, json, os, signal, stat, sys, tempfile, unittest
sys.dont_write_bytecode = True
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OWNER_ROOT = Path(os.environ.get("OWNER_NOTICE_ROOT") or _REPO_ROOT)
if str(_OWNER_ROOT) not in sys.path:
    sys.path.insert(0, str(_OWNER_ROOT))

from utils import owner_notice as ON  # noqa: E402

N = ON.OWNER_NOTICES_NAME
VID = "daily3-20261222T010203000000Z-abcdef012345"
VID2 = "daily3-20261220T040506000000Z-fedcba987654"
UTC = "2026-12-22T01:02:03.000001Z"
T = {"date": "2020-01-01", "session": "midday"}


def slot(i=1):
    return ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target={"date": f"2020-01-{i:02d}", "session": "midday"})


def frames_left(left, fn):
    f, n = sys._getframe(), 0
    while f:
        n, f = n + 1, f.f_back
    return fn() if sys.getrecursionlimit() - n <= left else frames_left(left, fn)


class Hang(BaseException):
    pass


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name).resolve()
        self.p = self.d / N
        def boom(*_):
            raise Hang
        old = signal.signal(signal.SIGALRM, boom)
        signal.alarm(20)
        self.addCleanup(signal.signal, signal.SIGALRM, old)
        self.addCleanup(signal.alarm, 0)

    def code(self, fn):
        try:
            return fn()
        except (ON.NoticeValidationError, ON.NoticeWriteError) as e:
            return e.code

    def lines(self):
        return self.p.read_bytes().count(b"\n")

    def stored(self, rec):
        self.p.write_text(json.dumps(rec) + "\n", encoding="ascii")
        return ON.read_owner_notices(self.p)[0]


class Faults(Base):
    def test_FAULT_A1_memory_error_on_a_good_line_writes_a_duplicate(self):
        """A1 fixed: MemoryError on a good stored line raises NOTICE_WRITE_FAILED (no cause/context), appends nothing, unlocks."""
        ON.append_owner_notice(self.p, slot())
        before = self.p.read_bytes()
        with mock.patch("json.loads", side_effect=MemoryError):
            with self.assertRaises(ON.NoticeWriteError) as ctx:
                ON.append_owner_notice(self.p, slot())
        err = ctx.exception
        self.assertEqual((err.code, err.args, str(err)), ("NOTICE_WRITE_FAILED", ("NOTICE_WRITE_FAILED",), "NOTICE_WRITE_FAILED"))
        self.assertIsNone(err.__cause__)
        self.assertIsNone(err.__context__)
        self.assertEqual((self.lines(), self.p.read_bytes()), (1, before))
        self.assertIs(ON.append_owner_notice(self.p, slot()), False)

    def test_FAULT_A1_low_stack_on_a_good_line_writes_a_duplicate(self):
        """A1 fixed: RecursionError on a good line within cap (20 and 100 deep) raises NOTICE_WRITE_FAILED, writes no duplicate."""
        for depth, low_end, high_start in ((20, 12, 45), (100, 12, 115)):
            q = self.d / f"stack_{depth}" / N
            q.parent.mkdir()
            q.write_text(json.dumps(dict(slot().to_dict(), extra=json.loads("[" * depth + "]" * depth))) + "\n", encoding="ascii")
            self.assertEqual(len(ON.read_owner_notices(q)), 1)
            self.assertIs(ON.append_owner_notice(q, slot()), False)
            saw_write_failed = False
            for left in range(high_start, low_end, -1):  # C calls above us also use the limit, so try a range
                def _call(target_path=q):
                    try:
                        return ON.append_owner_notice(target_path, slot())
                    except ON.NoticeWriteError as err:
                        self.assertEqual((err.code, err.args, str(err)), ("NOTICE_WRITE_FAILED", ("NOTICE_WRITE_FAILED",), "NOTICE_WRITE_FAILED"))
                        self.assertIsNone(err.__cause__)
                        self.assertIsNone(err.__context__)
                        return "WRITE_FAILED"

                try:
                    res = frames_left(left, _call)
                    self.assertIn(res, (False, "WRITE_FAILED"), f"unexpected return {res!r} at depth={depth}, left={left}")
                    if res == "WRITE_FAILED":
                        saw_write_failed = True
                except RecursionError:
                    pass
                self.assertEqual(q.read_bytes().count(b"\n"), 1, f"duplicate written at depth={depth}, with about {left} frames left")
            self.assertTrue(saw_write_failed, f"expected NOTICE_WRITE_FAILED at depth={depth}")
            self.assertIs(ON.append_owner_notice(q, slot()), False)

    @unittest.expectedFailure
    def test_FAULT_A2_folder_above_the_parent_swapped_after_the_check(self):
        """Stated limit (A2): a folder above the parent swapped after _check_parent_chain still writes to the swapped target."""
        (self.d / "mid" / "pred").mkdir(parents=True); (self.d / "other" / "pred").mkdir(parents=True)
        real, n = ON._check_regular_or_absent, []
        def swap(path):
            r = real(path)
            if str(path).endswith(".lock"):
                n.append(1)
                if len(n) == 2:
                    os.rename(self.d / "mid", self.d / "moved"); os.symlink(self.d / "other", self.d / "mid")
            return r
        with mock.patch.object(ON, "_check_regular_or_absent", swap):
            self.code(lambda: ON.append_owner_notice(self.d / "mid" / "pred" / N, slot()))
        self.assertEqual(len(n), 2)
        self.assertFalse((self.d / "other" / "pred" / N).exists())

    def test_FAULT_A3_plural_version_id_key_in_a_read_line_is_output(self):
        """A3 fixed: keys containing version_id in any letter case below top level are dropped in all six output modes."""
        base = ON.build_notice("PENDING", written_by="release", target=T, candidate_version_id=VID, reason="NO_PROOF").to_dict()
        res_base = ON.build_notice("RESOLVED", written_by="k4", resolves={"code": "IMAGE_WAITS", "wait_since_utc": UTC}, reason="CLEAR").to_dict()
        seal_base = ON.owner_notice_for_grade(
            {"arm_id": "a", "target": T, "grading_version_id": VID, "state": "ERROR_SEAL_DAMAGED",
             "damage": {"evidence": [{"code": "LINE_NO_RECEIPT", "ledger_line": 1}]}},
            written_by="grader",
            code="SEAL_DAMAGED",
        ).to_dict()
        for key in ("grading_version_ids", "Grading_Version_Id", "version_id_2", "VERSION_ID", "x_Version_Id_y"):
            seal_case = json.loads(json.dumps(seal_base))
            seal_case["damage"]["evidence"][0]["file"] = {key: VID2}
            cases = (
                dict(base, target={key: [VID2]}),
                dict(res_base, resolves=dict(res_base["resolves"], **{key: VID2})),
                dict(res_base, resolves=dict(res_base["resolves"], nested={key: VID2})),
                seal_case,
            )
            for idx, rec in enumerate(cases):
                stored = self.stored(rec)
                for rel in (True, False, None):
                    for prac in (False, True):
                        o = ON.notice_for_output(stored, released=rel, practice=prac)
                        self.assertNotIn(VID2, json.dumps(o), (key, idx, rel, prac))

    @unittest.expectedFailure
    def test_FAULT_A4_pathlike_returning_a_non_string(self):
        """Stated limit (A4): an os.PathLike whose __fspath__ returns neither a string nor bytes raises raw TypeError (bytes give NOTICE_BAD_PATH)."""
        class P(os.PathLike):
            def __fspath__(self):
                return 3
        try:
            r = self.code(lambda: ON.read_owner_notices(P()))
        except TypeError:
            r = "raw TypeError"
        self.assertEqual(r, "NOTICE_BAD_PATH")


class Keeps(Base):
    def test_KEEP_file_then_folder_then_unlock_on_every_answer(self):
        real, ev = os.fsync, []
        def f(fd):
            held = os.open(str(self.p) + ".lock", os.O_RDWR)
            try:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB); ev.append("NOT LOCKED")
            except BlockingIOError:
                ev.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
            finally:
                os.close(held)
            return real(fd)
        rec = "r/2020-01-01_midday_CONTAINS_UNSEEN.jsonl"
        src = dict.fromkeys(("official", "lottery_net", "lotterycorner", "lotteryextreme"), "no row")
        bd = ON.build_notice("BACKUP_DIFFERS", written_by="scraper", target=T, sources=src, record=rec)
        rw = ON.build_notice("RECORD_WRITTEN", written_by="scraper", target=T, record=rec)
        for n, want in ((slot(), True), (slot(2), True), (slot(2), False), (bd, True), (rw, False)):
            ev.clear()
            with mock.patch("os.fsync", f):
                self.assertIs(ON.append_owner_notice(self.p, n), want)
            self.assertEqual(ev, ["file", "dir"])

    def test_KEEP_swaps_between_the_last_check_and_the_open(self):
        real = os.open
        for sfx, want in (("", 1), ("", 2), (".lock", 1)):
            for kind in ("fifo", "folder", "symlink", "dangling", "devnull"):
                q = self.d / f"{want}{sfx}{kind}" / N; q.parent.mkdir(); f = str(q) + sfx; n = []
                victim = q.parent / "victim"; victim.write_bytes(b"")
                ON.append_owner_notice(q, slot())
                def swap(path, flags, mode=0o777, **kw):
                    if str(path) == f:
                        n.append(1)
                        if len(n) == want:
                            os.unlink(f)
                            if kind == "fifo": os.mkfifo(f)
                            elif kind == "folder": os.mkdir(f)
                            else: os.symlink({"symlink": victim, "dangling": q.parent / "none", "devnull": "/dev/null"}[kind], f)
                    return real(path, flags, mode, **kw)
                with mock.patch("os.open", swap):
                    self.assertEqual(self.code(lambda: ON.append_owner_notice(q, slot(2))), "NOTICE_BAD_PATH", (sfx, want, kind))
                self.assertEqual((victim.read_bytes(), (q.parent / "none").exists()), (b"", False), (sfx, want, kind))

    def test_KEEP_folder_swapped_for_a_link_before_its_sync(self):
        (self.d / "a").mkdir(); real = ON._fsync_dir_strict
        def sw(parent):
            os.rename(self.d / "a", self.d / "b"); os.symlink(self.d / "b", self.d / "a"); return real(parent)
        with mock.patch.object(ON, "_fsync_dir_strict", sw):
            self.assertEqual(self.code(lambda: ON.append_owner_notice(self.d / "a" / N, slot())), "NOTICE_BAD_PATH")

    def test_KEEP_nothing_is_created_through_a_link_above_a_missing_parent(self):
        (self.d / "real").mkdir(); (self.d / "link").symlink_to(self.d / "real")
        self.assertEqual(self.code(lambda: ON.append_owner_notice(self.d / "link" / "x" / "y" / N, slot())), "NOTICE_BAD_PATH")
        self.assertEqual(list((self.d / "real").iterdir()), [])

    def test_KEEP_link_put_in_while_the_parent_is_made(self):
        (self.d / "real").mkdir(); real = Path.mkdir
        def mk(p, *a, **k):
            if p == self.d / "m" / "pred":
                (self.d / "real" / "pred").mkdir(); os.symlink(self.d / "real", self.d / "m"); return None
            return real(p, *a, **k)
        with mock.patch.object(Path, "mkdir", mk):
            self.assertEqual(self.code(lambda: ON.append_owner_notice(self.d / "m" / "pred" / N, slot())), "NOTICE_BAD_PATH")
        self.assertEqual(list((self.d / "real" / "pred").iterdir()), [])

    def test_KEEP_version_id_keys_directly_in_resolves(self):
        r = ON.build_notice("RESOLVED", written_by="k4", resolves={"code": "IMAGE_WAITS", "wait_since_utc": UTC}, reason="CLEAR").to_dict()
        for key in ("version_id", "xversion_id", "grading_version_id", "candidate_version_id"):
            for rel in (False, None):
                o = ON.notice_for_output(self.stored(dict(r, resolves=dict(r["resolves"], **{key: VID2}))), released=rel, practice=False)
                self.assertNotIn(VID2, json.dumps(o), key)

    def test_KEEP_depth_cap_edges(self):
        raw = json.dumps(dict(slot().to_dict(), extra="@"))
        for n, want in ((127, 1), (128, 0)):
            self.p.write_text(raw.replace('"@"', "[" * n + "]" * n) + "\n")
            self.assertEqual(len(ON.read_owner_notices(self.p)), want, n)

    def test_KEEP_no_raw_memory_error_from_a_line(self):
        ON.append_owner_notice(self.p, slot())
        with mock.patch("json.loads", side_effect=MemoryError):
            for fn in (lambda: ON.read_owner_notices(self.p), lambda: ON.append_owner_notice(self.p, slot(2))):
                try:
                    self.code(fn)
                except MemoryError:
                    self.fail("raw MemoryError")

    def test_KEEP_int_bounds_under_other_digit_limits(self):
        def w(v):
            return ON.build_notice("IMAGE_WAITS", written_by="image_step", wait_since_utc=UTC, last_answer="HELD", period=v)
        old = sys.get_int_max_str_digits(); self.addCleanup(sys.set_int_max_str_digits, old)
        big = w(10 ** 700)
        sys.set_int_max_str_digits(640)
        self.assertEqual(self.code(lambda: ON.append_owner_notice(self.d / "q" / N, big)), "NOTICE_BAD_RECORD")
        self.assertFalse((self.d / "q").exists())
        sys.set_int_max_str_digits(0)
        self.assertEqual(self.code(lambda: w(10 ** 4300)), "NOTICE_BAD_RECORD")
        self.assertEqual(w(10 ** 4299)["period"], 10 ** 4299)

    def test_KEEP_no_context_from_any_stage(self):
        secret = OSError(errno.EIO, "INNER", "/INNER/path"); isd = lambda fd: stat.S_ISDIR(os.fstat(fd).st_mode); rf = os.fsync
        def only(d):
            def f(fd):
                if isd(fd) == d: raise secret
                return rf(fd)
            return f
        ON.append_owner_notice(self.p, slot())
        for what, p in (("lstat", mock.patch("os.lstat", side_effect=secret)), ("open", mock.patch("os.open", side_effect=secret)),
                        ("flock", mock.patch("fcntl.flock", side_effect=secret)), ("mkdir", mock.patch("pathlib.Path.mkdir", side_effect=secret)),
                        ("file", mock.patch("os.fsync", only(False))), ("dir", mock.patch("os.fsync", only(True)))):
            for n in (slot(), slot(2)):
                with p, self.assertRaises(ON.NoticeWriteError) as c:
                    ON.append_owner_notice(self.p, n)
                self.assertEqual((c.exception.__cause__, c.exception.__context__, c.exception.args), (None, None, ("NOTICE_WRITE_FAILED",)), what)


class Round2Checks(Base):
    def test_A1_depth_128_read_129_skipped_string_brackets_and_later_resource_error(self):
        raw = json.dumps(dict(slot(1).to_dict(), extra="@"))
        # 128 levels total (1 outer + 127 nested) is read and deduplicated.
        p128 = self.d / "d128" / N
        p128.parent.mkdir()
        p128.write_text(raw.replace('"@"', "[" * 127 + "]" * 127) + "\n", encoding="ascii")
        self.assertEqual(len(ON.read_owner_notices(p128)), 1)
        self.assertIs(ON.append_owner_notice(p128, slot(1)), False)
        self.assertEqual(p128.read_bytes().count(b"\n"), 1)

        # 129 levels total (1 outer + 128 nested) is skipped on read and append goes on.
        p129 = self.d / "d129" / N
        p129.parent.mkdir()
        p129.write_text(raw.replace('"@"', "[" * 128 + "]" * 128) + "\n", encoding="ascii")
        self.assertEqual(ON.read_owner_notices(p129), [])
        self.assertIs(ON.append_owner_notice(p129, slot(1)), True)
        self.assertEqual((p129.read_bytes().count(b"\n"), len(ON.read_owner_notices(p129))), (2, 1))

        # Brackets inside JSON strings (with escaped quotes and backslashes) do not count toward nesting.
        p_str = self.d / "dstr" / N
        p_str.parent.mkdir()
        tricky = 'a\\"b\\\\' + ("[" * 200) + ("{" * 200) + 'c\\"d'
        p_str.write_text(json.dumps(dict(slot(1).to_dict(), extra=tricky)) + "\n", encoding="ascii")
        self.assertEqual(len(ON.read_owner_notices(p_str)), 1)
        self.assertIs(ON.append_owner_notice(p_str, slot(1)), False)

        # Later step on a line within cap raising MemoryError or RecursionError fails with NOTICE_WRITE_FAILED, no duplicate.
        for exc in (MemoryError, RecursionError):
            p_later = self.d / f"later_{exc.__name__}" / N
            p_later.parent.mkdir()
            ON.append_owner_notice(p_later, slot(1))
            with mock.patch.object(ON, "_exceeds_json_depth", side_effect=exc):
                with self.assertRaises(ON.NoticeWriteError) as ctx:
                    ON.append_owner_notice(p_later, slot(1))
            self.assertEqual(ctx.exception.code, "NOTICE_WRITE_FAILED")
            self.assertIsNone(ctx.exception.__cause__)
            self.assertIsNone(ctx.exception.__context__)
            self.assertEqual(p_later.read_bytes().count(b"\n"), 1)
            self.assertIs(ON.append_owner_notice(p_later, slot(1)), False)

            real_canon = ON._canonical_json
            calls = []
            def fail_on_stored_id(obj):
                calls.append(1)
                if len(calls) == 1:
                    raise exc
                return real_canon(obj)
            with mock.patch.object(ON, "_canonical_json", side_effect=fail_on_stored_id):
                with self.assertRaises(ON.NoticeWriteError) as ctx2:
                    ON.append_owner_notice(p_later, slot(1))
            self.assertEqual(ctx2.exception.code, "NOTICE_WRITE_FAILED")
            self.assertIsNone(ctx2.exception.__cause__)
            self.assertIsNone(ctx2.exception.__context__)
            self.assertEqual(p_later.read_bytes().count(b"\n"), 1)
            self.assertIs(ON.append_owner_notice(p_later, slot(1)), False)

    def test_A3_uncovered_spellings_pinned(self):
        """Pin uncovered spellings as they behave today: versionid, SHA256, line_sha256_2, and an id used as a key."""
        sha = "b" * 64
        base = ON.build_notice("PENDING", written_by="release", target=T, candidate_version_id=VID, reason="NO_PROOF").to_dict()
        pinned_target = {
            "versionid": VID2,
            "SHA256": sha,
            "line_sha256_2": sha,
            VID2: "id_as_key",
        }
        stored = self.stored(dict(base, target=pinned_target))
        for rel in (True, False, None):
            for prac in (False, True):
                out = ON.notice_for_output(stored, released=rel, practice=prac)
                self.assertEqual(out["target"], pinned_target, (rel, prac))


class ReaderResourceError(Base):
    """Owner ruling 2026-12-22 9:42 PM: read_owner_notices reports the fixed write failure."""

    def _three_good_lines(self):
        built = [slot(i) for i in (1, 2, 3)]
        for n in built:
            self.assertIs(ON.append_owner_notice(self.p, n), True)
        return [n.to_dict() for n in built]

    def test_s591a_good_line_resource_error_is_the_fixed_write_failure(self):
        self._three_good_lines()
        real_loads = json.loads
        for exc in (MemoryError, RecursionError):
            def loads(s, *a, **k):
                if "2020-01-02" in s:
                    raise exc
                return real_loads(s, *a, **k)
            got = "NOTHING RETURNED"
            with mock.patch("json.loads", side_effect=loads):
                with self.assertRaises(ON.NoticeWriteError) as c:
                    got = ON.read_owner_notices(self.p)
            self.assertEqual(got, "NOTHING RETURNED", exc.__name__)
            e = c.exception
            self.assertEqual((e.code, e.args, e.__cause__, e.__context__), ("NOTICE_WRITE_FAILED", ("NOTICE_WRITE_FAILED",), None, None), exc.__name__)

    def test_s591a_line_over_the_depth_cap_is_still_skipped(self):
        raw = json.dumps(dict(slot(9).to_dict(), extra="@"))
        want = self._three_good_lines()
        with open(self.p, "a", encoding="ascii") as f:
            f.write(raw.replace('"@"', "[" * 128 + "]" * 128) + "\n")
        fourth = slot(4)
        self.assertIs(ON.append_owner_notice(self.p, fourth), True)
        self.assertEqual(self.lines(), 5)
        self.assertEqual([x.to_dict() for x in ON.read_owner_notices(self.p)], want + [fourth.to_dict()])

    def test_s591a_clean_file_reads_as_before(self):
        want = self._three_good_lines()
        self.assertEqual([x.to_dict() for x in ON.read_owner_notices(self.p)], want)
        self.assertEqual(ON.read_owner_notices(self.d / "missing" / N), [])


class AppendLineSteps(Base):
    """s590a N3, landed at landing prep s602a: from tests_s590a.py (Base.fixed, Base.free, Base.split_fails, Holds)."""

    def fixed(self, fn):
        """The fixed write failure, with no cause and no context, the lock free and the file unchanged."""
        before = self.p.read_bytes()
        with self.assertRaises(ON.NoticeWriteError) as c:
            fn()
        e = c.exception
        self.assertEqual((e.code, e.args, e.__cause__, e.__context__), ("NOTICE_WRITE_FAILED", ("NOTICE_WRITE_FAILED",), None, None))
        self.assertEqual(self.p.read_bytes(), before)
        self.free()

    def free(self):
        with open(str(self.p) + ".lock", "r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def split_fails(self, exc):
        class B(bytes):
            def split(self, *a):
                raise exc
        real = ON._read_closed_bytes
        return mock.patch.object(ON, "_read_closed_bytes", lambda *a, **k: B(real(*a, **k)))

    def test_HOLD_every_line_step_gives_the_fixed_failure_on_append(self):
        ON.append_owner_notice(self.p, slot(1))
        for exc in (MemoryError, RecursionError):
            real_open, n = ON._safe_open_fd, []
            def second(*a, **k):
                n.append(1)
                if len(n) == 2:  # 1 = the lock file, 2 = the notice file
                    raise exc
                return real_open(*a, **k)
            for m in (lambda: mock.patch("json.loads", side_effect=exc),
                      lambda: mock.patch.object(ON, "_exceeds_json_depth", side_effect=exc),
                      lambda: mock.patch.object(ON, "_canonical_json", side_effect=exc),
                      lambda: self.split_fails(exc),
                      lambda: mock.patch.object(ON, "_safe_open_fd", second)):
                for notice in (slot(1), slot(2)):
                    n.clear()
                    with m():
                        self.fixed(lambda: ON.append_owner_notice(self.p, notice))


if __name__ == "__main__":
    unittest.main()
