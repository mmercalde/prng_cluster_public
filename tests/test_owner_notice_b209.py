#!/usr/bin/env python3
"""Row B209: utils/owner_notice.py reports every memory or stack error as NOTICE_WRITE_FAILED. Synthetic data, temp folders only.

STEPS names each step of append_owner_notice and read_owner_notices and how a raw error is planted there.
The line sweep plants one error at the first and at the last pass of every module line a call runs.
OWNER_NOTICE_ROOT=<tree> runs the same checks on the module of another tree.
"""
import errno, fcntl, io, json, os, resource, stat, sys, tempfile, threading, time, unittest
sys.dont_write_bytecode = True
from pathlib import Path
from unittest import mock

ROOT = Path(os.environ.get("OWNER_NOTICE_ROOT") or Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(ROOT))
from utils import owner_notice as ON  # noqa: E402

N = ON.OWNER_NOTICES_NAME
RAW = (MemoryError, RecursionError)
T = {"date": "2020-01-01", "session": "midday"}
REC = "r/2020-01-01_midday_CONTAINS_UNSEEN.jsonl"
SRC = dict.fromkeys(("official", "lottery_net", "lotterycorner", "lotteryextreme"), "no row")


def slot(i=1):
    return ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target={"date": f"2020-01-{i:02d}", "session": "midday"})


def is_dir(fd):
    return stat.S_ISDIR(os.fstat(fd).st_mode)


# ---- planting one error at a named step ----

def call_no(target, name, exc, hit=lambda *a, **k: True, nth=1, after=False):
    """Patch target.name: the nth call for which hit() is true raises exc (after=True: once the real call is done)."""
    real, n = getattr(target, name), []

    def f(*a, **k):
        if hit(*a, **k):
            n.append(1)
            if len(n) == nth:
                if after:
                    real(*a, **k)
                raise exc
        return real(*a, **k)
    return mock.patch.object(target, name, f)


class Stream:
    """A file whose one named method raises; on close the real file is closed first."""

    def __init__(self, inner, method, exc):
        self._i, self._m, self._e = inner, method, exc

    def _do(self, name, *a):
        if name == self._m:
            raise self._e
        return getattr(self._i, name)(*a)

    def read(self): return self._do("read")
    def write(self, b): return self._do("write", b)
    def flush(self): return self._do("flush")
    def fileno(self): return self._i.fileno()
    def __enter__(self): return self

    def __exit__(self, *a):
        self._i.close()
        if self._m == "close":
            raise self._e


def stream(mode, method, exc):
    real = open

    def f(file, m="r", *a, **k):
        inner = real(file, m, *a, **k)
        return Stream(inner, method, exc) if m == mode else inner
    return mock.patch("builtins.open", f)


def fail_after_the_disk_took_it(exc, nth):
    """The nth raw write of an append reaches the disk whole, then raises exc once. Buffered or not is the module's own choice."""
    real, n = open, []

    class Raw(io.FileIO):
        def write(self, b):
            done = super().write(b)
            n.append(1)
            if len(n) == nth:
                raise exc
            return done

    def f(file, m="r", *a, **k):
        if m != "ab":
            return real(file, m, *a, **k)
        raw = Raw(file, "ab", opener=k["opener"])
        return raw if k.get("buffering") == 0 else io.BufferedWriter(raw)
    return mock.patch("builtins.open", f)


def open_fails(mode, exc, opened):
    """open() itself raises: before it calls the opener, or (opened=True) after the opener gave it a file."""
    real = open

    def f(file, m="r", *a, **k):
        if m != mode:
            return real(file, m, *a, **k)
        if opened:
            os.close(k["opener"](os.fspath(file), os.O_RDWR))  # the real open() closes it too
        raise exc
    return mock.patch("builtins.open", f)


def copies(p, notice):
    return sum(x.identity == notice.identity for x in ON.read_owner_notices(p))


def split(exc):
    class B(bytes):
        def split(self, *a): raise exc
    real = ON._read_closed_bytes
    return mock.patch.object(ON, "_read_closed_bytes", lambda *a, **k: B(real(*a, **k)))


def fstat_after_open(suffix, exc):
    """os.fstat fails on the descriptor of the file whose name ends with suffix."""
    real = os.fstat
    return mock.patch("os.fstat", lambda fd: (_ for _ in ()).throw(exc) if os.readlink(f"/proc/self/fd/{fd}").endswith(suffix) else real(fd))


def on(suffix):
    return lambda p, *a, **k: str(p).endswith(suffix)


def unlock(fd, op):
    return op == fcntl.LOCK_UN


def lock_fd(fd):
    return os.readlink(f"/proc/self/fd/{fd}").endswith(".lock")


# (step, file state, notice number, plant). "one": slot(1) stored. "torn": slot(1) and a cut line. "none": no folder.
APPEND = [
    ("record check", "one", 2, lambda e: call_no(ON, "_validate_v2_record_dict", e)),
    ("path check", "one", 2, lambda e: call_no(os, "lstat", e)),
    ("folder making", "none", 2, lambda e: call_no(Path, "mkdir", e)),
    ("lock file open", "one", 2, lambda e: call_no(os, "open", e, on(".lock"))),
    ("lock file look after its open", "one", 2, lambda e: fstat_after_open(".lock", e)),
    ("lock take", "one", 2, lambda e: call_no(fcntl, "flock", e)),
    ("notice file open", "one", 2, lambda e: call_no(os, "open", e, on(N))),
    ("notice file look after its open", "one", 2, lambda e: fstat_after_open(N, e)),
    ("read", "one", 2, lambda e: stream("rb", "read", e)),
    ("close after the read", "one", 2, lambda e: stream("rb", "close", e)),
    ("split into lines", "one", 2, split),
    ("bracket scan", "one", 2, lambda e: call_no(ON, "_line_exceeds_json_depth", e)),
    ("parse", "one", 2, lambda e: call_no(json, "loads", e)),
    ("depth check after the parse", "one", 2, lambda e: call_no(ON, "_exceeds_json_depth", e)),
    ("compare with stored notices", "one", 2, lambda e: call_no(ON, "_canonical_json", e)),
    ("closing a cut line", "torn", 2, lambda e: call_no(ON, "_close_open_tail", e)),
    ("line building", "one", 2, lambda e: call_no(ON, "_canonical_json", e, lambda o: "schema" in o)),
    ("open for the write", "one", 2, lambda e: call_no(os, "open", e, on(N), nth=2)),
    ("write", "one", 2, lambda e: stream("ab", "write", e)),
    ("flush", "one", 2, lambda e: stream("ab", "flush", e)),
    ("file sync, new notice", "one", 2, lambda e: call_no(os, "fsync", e, lambda fd: not is_dir(fd))),
    ("close after the write", "one", 2, lambda e: stream("ab", "close", e)),
    ("path check after the write", "one", 2, lambda e: call_no(ON, "_check_regular_or_absent", e, on(N), nth=3)),
    ("folder open for its sync", "one", 2, lambda e: call_no(os, "open", e, lambda p, *a: not str(p).endswith((N, ".lock")))),
    ("folder sync, new notice", "one", 2, lambda e: call_no(os, "fsync", e, is_dir)),
    ("file sync, notice already there", "one", 1, lambda e: call_no(os, "fsync", e, lambda fd: not is_dir(fd))),
    ("folder sync, notice already there", "one", 1, lambda e: call_no(os, "fsync", e, is_dir)),
    ("unlock", "one", 2, lambda e: call_no(fcntl, "flock", e, unlock)),
    ("lock file close", "one", 2, lambda e: call_no(os, "close", e, lock_fd, after=True)),
]
READ = [
    ("path check", lambda e: call_no(os, "lstat", e)),
    ("open", lambda e: call_no(os, "open", e, on(N))),
    ("look after the open", lambda e: fstat_after_open(N, e)),
    ("read", lambda e: stream("rb", "read", e)),
    ("close after the read", lambda e: stream("rb", "close", e)),
    ("split into lines", split),
    ("bracket scan", lambda e: call_no(ON, "_line_exceeds_json_depth", e)),
    ("parse", lambda e: call_no(json, "loads", e)),
    ("depth check after the parse", lambda e: call_no(ON, "_exceeds_json_depth", e)),
    ("copy of a notice", lambda e: call_no(ON, "_clone_json_value", e)),
]


def prepare(d, state):
    p = Path(d) / "pred" / N
    if state != "none":
        ON.append_owner_notice(p, slot(1))
    if state == "torn":
        with open(p, "ab") as f:
            f.write(b'{"cut":')
    return p


def outcome(fn):
    """'fixed' for the one write failure with no cause and no context; otherwise what came out."""
    try:
        r = fn()
    except ON.NoticeWriteError as e:
        if (e.code, e.args, e.__cause__, e.__context__) == ("NOTICE_WRITE_FAILED", ("NOTICE_WRITE_FAILED",), None, None):
            return "fixed"
        return "NoticeWriteError with a cause or a context"
    except Exception as e:
        return f"raw {type(e).__name__}"
    return f"returned {type(r).__name__}"


def lock_free(p):
    lp = str(p) + ".lock"
    if not os.path.exists(lp):
        return True
    with open(lp, "r+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def fds():
    return len(os.listdir("/proc/self/fd"))


def run_append(i, exc):
    """(outcome, lock free, open files left, notices for slot(n) after one retry)"""
    _name, state, n, plant = APPEND[i]
    with tempfile.TemporaryDirectory() as t:
        p, notice = prepare(t, state), slot(n)
        before = fds()
        with plant(exc()):
            out = outcome(lambda: ON.append_owner_notice(p, notice))
        left, free = fds() - before, lock_free(p)
        if not free:
            return out, free, left, None
        ON.append_owner_notice(p, notice)
        return out, free, left, sum(x.identity == notice.identity for x in ON.read_owner_notices(p))


def run_read(i, exc):
    with tempfile.TemporaryDirectory() as t:
        p = prepare(t, "one")
        before = fds()
        with READ[i][1](exc()):
            out = outcome(lambda: ON.read_owner_notices(p))
        return out, fds() - before, len(ON.read_owner_notices(p))


# ---- the line sweep ----

SKIP = {"append_owner_notice", "read_owner_notices", "_fail_write", "__init__"}  # the code that makes the fixed failure
PROBE = 5  # frames the module needs from the call to the raised fixed failure, with one to spare
BARE = ("try:", "finally:")  # these lines do nothing that can run out of memory or stack


def traced(fn, stop=None):
    """Run fn; record (function, line) of every module line, or raise stop[1] at pass number stop[0]."""
    seen = []

    def local(frame, event, arg):
        if event == "line":
            seen.append((frame.f_code.co_name, frame.f_lineno))
            if stop and len(seen) == stop[0] + 1:
                raise stop[1]
        return local

    def tr(frame, event, arg):
        return local if frame.f_code.co_filename == ON.__file__ and frame.f_code.co_name not in SKIP else None
    old = sys.gettrace()
    sys.settrace(tr)
    try:
        out = outcome(fn)
    finally:
        sys.settrace(old)
    return out, seen


class B209(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name).resolve()
        self.p = self.d / "pred" / N

    def test_append_every_named_step_gives_the_fixed_failure(self):
        for i, step in enumerate(APPEND):
            for exc in RAW:
                with self.subTest(step=step[0], error=exc.__name__):
                    self.assertEqual(run_append(i, exc), ("fixed", True, 0, 1))

    def test_read_every_named_step_gives_the_fixed_failure(self):
        for i, step in enumerate(READ):
            for exc in RAW:
                with self.subTest(step=step[0], error=exc.__name__):
                    self.assertEqual(run_read(i, exc), ("fixed", 0, 1))

    def test_line_sweep(self):
        src = Path(ON.__file__).read_text().splitlines()
        rw = ON.build_notice("RECORD_WRITTEN", written_by="scraper", target=T, record=REC)
        bd = ON.build_notice("BACKUP_DIFFERS", written_by="scraper", target=T, sources=SRC, record=REC)
        num, planted = 0, 0

        def fresh(kind):
            nonlocal num
            num += 1
            p = self.d / f"s{num}" / N
            if kind != "new folder":
                ON.append_owner_notice(p, slot(1))
                ON.append_owner_notice(p, bd)
            if kind == "cut line":
                with open(p, "ab") as f:
                    f.write(b'{"cut":')
            return p
        jobs = (("new folder", lambda p: ON.append_owner_notice(p, slot2)), ("cut line", lambda p: ON.append_owner_notice(p, slot2)),
                ("already there", lambda p: ON.append_owner_notice(p, slot1)), ("record written", lambda p: ON.append_owner_notice(p, rw)),
                ("reader", ON.read_owner_notices))
        slot1, slot2 = slot(1), slot(2)
        quick = mock.patch("os.fsync", lambda fd: None)  # about 2,000 syncs otherwise; no line is skipped
        quick.start()
        self.addCleanup(quick.stop)
        for kind, fn in jobs:
            p = fresh(kind)
            _out, seen = traced(lambda: fn(p))
            first, last = {}, {}
            for k, at in enumerate(seen):
                first.setdefault(at, k)
                last[at] = k
            for k in sorted(set(first.values()) | set(last.values())):
                name, line = seen[k]
                if src[line - 1].strip() in BARE:
                    continue
                p = fresh(kind)
                out, _ = traced(lambda: fn(p), (k, RAW[k % 2]("planted")))
                planted += 1
                self.assertEqual((out, lock_free(p)), ("fixed", True), (kind, name, line, src[line - 1].strip()))
        self.assertGreater(planted, 300)

    def test_a_held_lock_ends_in_the_fixed_failure(self):
        """The owner's point of 2026-12-24 12:02 PM: at most 30 seconds, then NOTICE_WRITE_FAILED."""
        self.assertEqual(ON.LOCK_WAIT_S, 30.0)
        ON.append_owner_notice(self.p, slot(1))
        before = self.p.read_bytes()
        held = open(ON._lock_path(self.p), "w")
        self.addCleanup(held.close)
        fcntl.flock(held, fcntl.LOCK_EX)
        with mock.patch.object(ON, "LOCK_WAIT_S", 0.3):
            start, open_before = time.monotonic(), fds()
            self.assertEqual(outcome(lambda: ON.append_owner_notice(self.p, slot(2))), "fixed")
            self.assertTrue(0.3 <= time.monotonic() - start < 5)
        self.assertEqual((self.p.read_bytes(), fds()), (before, open_before))
        # a lock that is let go in time costs nothing but the wait
        threading.Timer(0.2, held.close).start()
        self.assertIs(ON.append_owner_notice(self.p, slot(2)), True)
        self.assertEqual(len(ON.read_owner_notices(self.p)), 2)

    def test_low_stack_is_the_fixed_failure_and_never_a_duplicate(self):
        """Raw only when a plain chain of PROBE calls fails too: making the fixed failure needs a few frames itself."""
        def at(left, fn):
            f, n = sys._getframe(), 0
            while f:
                n, f = n + 1, f.f_back
            return fn() if sys.getrecursionlimit() - n <= left else at(left, fn)

        def chain(k):
            return True if k == 1 else chain(k - 1)
        ON.append_owner_notice(self.p, slot())
        one = slot()
        for name, fn in (("append", lambda: ON.append_owner_notice(self.p, one)), ("read", lambda: len(ON.read_owner_notices(self.p)))):
            got = []
            for left in range(60, 0, -1):
                try:
                    at(left, lambda: chain(PROBE))
                except RecursionError:
                    break
                try:
                    got.append(at(left, fn))
                except ON.NoticeWriteError as e:
                    self.assertEqual((e.code, e.__cause__, e.__context__), ("NOTICE_WRITE_FAILED", None, None))
                    got.append("fixed")
            self.assertEqual(set(got), {"fixed", False if name == "append" else 1}, name)
            self.assertGreaterEqual(got.count("fixed"), 5, name)
            self.assertTrue(lock_free(self.p))
        self.assertEqual(self.p.read_bytes().count(b"\n"), 1)

    def test_not_found_is_an_empty_file_only_when_the_open_fails(self):
        gone = lambda: FileNotFoundError(errno.ENOENT, "planted")
        self.assertEqual(ON.read_owner_notices(self.p), [])
        ON.append_owner_notice(self.p, slot())
        with call_no(os, "open", gone(), on(N)):
            self.assertEqual(ON.read_owner_notices(self.p), [])
        for step, plant in (("look after the open", fstat_after_open(N, gone())), ("read", stream("rb", "read", gone())),
                            ("close", stream("rb", "close", gone()))):
            before = fds()
            with self.subTest(step=step), plant:
                self.assertEqual(outcome(lambda: ON.read_owner_notices(self.p)), "fixed")
            self.assertEqual(fds(), before, step)
        self.assertEqual(len(ON.read_owner_notices(self.p)), 1)

    def test_about_a_thousand_missing_folders(self):
        deep = self.d.joinpath(*["d"] * 1050) / N
        self.assertEqual(outcome(lambda: ON.append_owner_notice(deep, slot())), "fixed")
        self.assertEqual(list(self.d.iterdir()), [])
        self.assertEqual(ON.read_owner_notices(deep), [])

    def test_a_write_that_fails_after_the_disk_took_the_line_leaves_one_copy(self):
        two = slot(2)
        # (file state, which write fails, copies right after the failed call); in "torn" the first write is the closer
        for state, nth, now in (("one", 1, 1), ("none", 1, 1), ("torn", 1, 0), ("torn", 2, 1)):
            for exc in (*RAW, OSError, KeyboardInterrupt):
                with self.subTest(state=state, write=nth, error=exc.__name__), tempfile.TemporaryDirectory() as t:
                    p, before = prepare(t, state), fds()
                    with fail_after_the_disk_took_it(exc("planted"), nth):
                        if exc is KeyboardInterrupt:
                            with self.assertRaises(exc):
                                ON.append_owner_notice(p, two)
                        else:
                            self.assertEqual(outcome(lambda: ON.append_owner_notice(p, two)), "fixed")
                    self.assertEqual((copies(p, two), fds() - before, lock_free(p)), (now, 0, True))
                    self.assertIs(ON.append_owner_notice(p, two), now == 0)
                    self.assertEqual(copies(p, two), 1)

    def test_a_short_write_fails_and_the_next_call_repairs(self):
        """A real short write at every length: the system's file size limit stops the line part way."""
        two = slot(2)
        ON.append_owner_notice(self.p, slot(1))
        start = self.p.read_bytes()
        ON.append_owner_notice(self.p, two)
        size = len(self.p.read_bytes()) - len(start)
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        with mock.patch("os.fsync", lambda fd: None):
            for cut in range(size):
                self.p.write_bytes(start)
                resource.setrlimit(resource.RLIMIT_FSIZE, (len(start) + cut, hard))
                try:
                    out = outcome(lambda: ON.append_owner_notice(self.p, two))
                finally:
                    resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
                self.assertEqual((out, len(self.p.read_bytes())), ("fixed", len(start) + cut))
                self.assertIs(ON.append_owner_notice(self.p, two), True, cut)
                self.assertEqual(copies(self.p, two), 1, cut)

    def test_a_memory_failure_that_python_renamed_is_the_fixed_failure(self):
        te, rt = TypeError("lstat: path should be string"), RuntimeError("can't allocate read lock")
        lstats = []
        with tempfile.TemporaryDirectory() as t:
            p = prepare(t, "one")
            with call_no(os, "lstat", te, lambda *a: lstats.append(1), nth=0):  # counts only
                ON.append_owner_notice(p, slot(2))
        plants = [("one", lambda k=k: call_no(os, "lstat", te, nth=k)) for k in range(1, len(lstats) + 1)]
        plants += [("none", lambda: call_no(Path, "mkdir", te))]
        plants += [("one", lambda m=m, e=e, o=o: open_fails(m, e, o)) for m in ("rb", "ab") for e, o in ((te, False), (rt, True))]
        self.assertGreater(len(plants), 12)
        for i, (state, plant) in enumerate(plants):
            with self.subTest(append=i), tempfile.TemporaryDirectory() as t:
                p, before = prepare(t, state), fds()
                with plant():
                    self.assertEqual(outcome(lambda: ON.append_owner_notice(p, slot(2))), "fixed")
                self.assertEqual((fds() - before, lock_free(p)), (0, True))
                ON.append_owner_notice(p, slot(2))
                self.assertEqual(copies(p, slot(2)), 1)
        ON.append_owner_notice(self.p, slot())
        for i, plant in enumerate((call_no(os, "lstat", te), open_fails("rb", te, False), open_fails("rb", rt, True))):
            with self.subTest(read=i), plant:
                self.assertEqual(outcome(lambda: ON.read_owner_notices(self.p)), "fixed")

    def test_a_type_error_of_the_caller_or_of_the_module_stays_raw(self):
        class BadPath(os.PathLike):
            def __fspath__(self): return 3
        ON.append_owner_notice(self.p, slot())
        append, read = (lambda: ON.append_owner_notice(self.p, slot(2))), (lambda: ON.read_owner_notices(self.p))
        for exc in (TypeError("planted"), RuntimeError("planted")):
            raw = f"raw {type(exc).__name__}"
            for name, fn, plant in (
                ("opener", append, call_no(ON, "_safe_open_fd", exc, on(N))),
                ("opener for the write", append, call_no(ON, "_safe_open_fd", exc, on(N), nth=2)),
                ("read", append, stream("rb", "read", exc)),
                ("write", append, stream("ab", "write", exc)),
                ("line building", append, call_no(ON, "_canonical_json", exc, lambda o: "schema" in o)),
                ("reader, opener", read, call_no(ON, "_safe_open_fd", exc)),
                ("reader, read", read, stream("rb", "read", exc)),
                ("reader, parse", read, call_no(json, "loads", exc)),
            ):
                with self.subTest(step=name, error=raw), plant:
                    self.assertEqual(outcome(fn), raw)
                self.assertTrue(lock_free(self.p), name)
        self.assertEqual(outcome(lambda: ON.append_owner_notice(BadPath(), slot(2))), "raw TypeError")
        self.assertEqual(outcome(lambda: ON.read_owner_notices(BadPath())), "raw TypeError")

    def test_child_journal_is_read_but_not_output(self):
        self.p.parent.mkdir()
        self.p.write_text(json.dumps(dict(slot().to_dict(), child_journal="x")) + "\n", encoding="ascii")
        n = ON.read_owner_notices(self.p)[0]
        self.assertEqual(n["child_journal"], "x")
        for released in (True, False, None):
            for practice in (True, False):
                self.assertNotIn("child_journal", ON.notice_for_output(n, released=released, practice=practice))


if __name__ == "__main__":
    unittest.main()
