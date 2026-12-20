"""Attack s445a on K4 part 1, fix round 1 (scripts/outcome_known_backfill.py), synthetic only.

The strict xfails document the accepted GAP-3 preflight limit.
Other cases exercise the owner rulings or preserve the round 1 observations.
Nothing here measures hit rate. No test opens a real pointer, ledger, receipts file or log.
"""

import fcntl
import hashlib
import json
import os
import signal
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pool_contract as PC  # noqa: E402
from scripts import outcome_known_backfill as K4  # noqa: E402
from scripts.stage_release import STAGE_LOCK_REL  # noqa: E402

MARK = "QQ445MARK"
VALUE = 487
FRONTIER, FIRST, END, NEXT, LATER = "2025-06-10", "2025-06-11", "2025-06-12", "2025-06-13", "2025-06-20"
NOW = "datetime(2025, 6, 14, 2, 30, tzinfo=timezone.utc)"      # Pacific date 2025-06-13
NOW_DT = datetime(2025, 6, 14, 2, 30, tzinfo=timezone.utc)
TORN_PREFIX = b'{"schema":"interrupted'
CLOSER = PC.TORN_CLOSER

RUNNER = r"""
import os, sys, time
sys.path.insert(0, {repo!r})
from datetime import datetime, timezone
from pathlib import Path
import pool_contract as PC
from scripts import outcome_known_backfill as K
# Test-only known-empty decision for the explicitly named synthetic seal files.
empty = tuple(map(Path, {empty!r}))
if empty:
    K._is_known_empty = lambda path, lines: not lines and path.resolve() in empty
sig = os.environ.get("K4_SIG")
where = os.environ.get("K4_PAUSE", "after")
def gate(name):
    open(os.path.join(sig, "at_" + name), "w").close()
    while not os.path.exists(os.path.join(sig, "go_" + name)):
        time.sleep(0.02)
if sig and where in ("after", "before"):
    real = PC.append_outcome_known
    calls = [0]
    def paused(*a, **k):
        calls[0] += 1
        n = calls[0]
        if where == "before":
            gate("k1_%d" % n)
        out = real(*a, **k)
        if where == "after":
            gate("k1_%d" % n)
        return out
    PC.append_outcome_known = paused
if sig and where == "pointer":
    real_ptr = K.read_pointer_manifest
    def paused_ptr(p):
        out = real_ptr(p)
        gate("ptr")
        return out
    K.read_pointer_manifest = paused_ptr
sys.exit(K.main(sys.argv[1:], clock=lambda: {clock}))
"""

TEAR_SEAL = r"""
import os, sys, json
sys.path.insert(0, {repo!r})
import pool_contract as PC
ledger, record, member = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
if member == "receipts":
    def torn(path, records):
        data = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in records)
        with open(path, "a") as f:
            f.write(data[: len(data) // 2]); f.flush(); os.fsync(f.fileno())
        os._exit(9)
    PC.append_records = torn
PC.append_sealed(ledger, [record])
"""


# ----------------------------------------------------------------------------- helpers ----
def manifest(frontier, sessions=("midday",)):
    version = "daily3-20250610T233000000000Z-bbbbbbbbbbbb"
    return {"manifest_schema_version": 1, "version_id": version, "filename": version + ".json",
            "sha256": "b" * 64, "size_bytes": 123, "record_count": len(sessions),
            "published_utc": "2025-06-10T23:30:00Z", "dataset_lineage_id": "attack-" + MARK,
            "predecessor_sha256": None, "notes": {MARK: MARK},
            "first_draw": {"date": frontier, "session": sessions[0], "draw": MARK},
            "last_draw": {"date": frontier, "session": sessions[-1], "draw": VALUE, "tag": MARK}}


def snap(base):
    st = base.lstat()
    out = {".": (st.st_mode, st.st_size, st.st_mtime_ns, st.st_ino, st.st_nlink)}
    for dp, dns, fns in os.walk(base, followlinks=False):
        for n in dns + fns:
            p = os.path.join(dp, n)
            st = os.lstat(p)
            e = (st.st_mode, st.st_size, st.st_mtime_ns, st.st_ino, st.st_nlink)
            if stat.S_ISLNK(st.st_mode):
                e += (os.readlink(p),)
            elif stat.S_ISREG(st.st_mode) and os.access(p, os.R_OK):
                e += (hashlib.sha256(Path(p).read_bytes()).hexdigest(),)
            out[os.path.relpath(p, base)] = e
    return out


def record(target, session="midday"):
    return PC.build_pool_record(
        arm_id="k4-s445a-" + MARK, settings={MARK: MARK}, dataset_sha256="b" * 64,
        history_rows=[{"date": FRONTIER, "session": "midday", "draw": VALUE}],
        target_date=target, target_session=session, pool=[VALUE], k_requested=1,
        generated_at_utc="2025-06-11T00:30:00Z")


def rec_line(target):
    return json.dumps(record(target), sort_keys=True, separators=(",", ":")).encode() + b"\n"


def intake_line(day, session="midday"):
    return json.dumps({"schema": PC.SCHEMA_OUTCOME_KNOWN, "date": day, "session": session,
                       "known_utc": "2025-06-01T05:00:00Z", "source": "intake-" + MARK,
                       "run_id": MARK}, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def make(base, *, ledger=b"test-empty", receipts=b"test-empty", log=None, frontier=FRONTIER,
         ledger_lock=True):
    """Test-empty seal files get a scoped K4 seam. Zero and closer fixtures get no seam."""
    if log is None:
        log = intake_line(frontier)
    root = base / "stream"
    pred = root / "predictions"
    pred.mkdir(parents=True)
    s = SimpleNamespace(base=base, root=root, pred=pred, ledger=pred / "sealed_pools.jsonl",
                        log=pred / "outcome_known.jsonl", pointer=root / "daily3_current.json")
    s.receipts = PC.receipts_path(s.ledger)
    s.lock = PC.lock_path(s.ledger)
    s.empty = []
    for p, content in ((s.ledger, ledger), (s.receipts, receipts), (s.log, log)):
        if content is None:
            continue
        if content == b"closer":
            p.write_bytes(TORN_PREFIX)
            assert PC.close_open_tail(p)
        elif content in (b"zero", b"test-empty"):
            p.touch()
            if content == b"test-empty":
                s.empty.append(str(p))
        else:
            p.write_bytes(content)
    if ledger_lock:
        s.lock.touch()
    s.pointer.write_text(json.dumps(manifest(frontier)))
    return s


def k4(s, end=END, *extra, write=False, clock=NOW, timeout=20, ledger=None, env=None):
    cmd = [sys.executable, "-B", "-c", RUNNER.format(repo=str(REPO), clock=clock, empty=s.empty),
           "--root", str(s.root), "--to-date", end, "--sealed-ledger", str(ledger or s.ledger),
           *(["--write"] if write else []), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          env=dict(os.environ, **(env or {})))


_PROCS = []


@pytest.fixture(autouse=True)
def _reap_children():
    yield
    while _PROCS:
        p = _PROCS.pop()
        if p.poll() is None:
            p.kill()
            p.wait()


def k4_popen(s, end=END, *extra, sig, pause="after", write=True):
    cmd = [sys.executable, "-B", "-c", RUNNER.format(repo=str(REPO), clock=NOW, empty=s.empty),
           "--root", str(s.root), "--to-date", end, "--sealed-ledger", str(s.ledger),
           *(["--write"] if write else []), *extra]
    env = dict(os.environ, K4_SIG=str(sig), K4_PAUSE=pause)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    _PROCS.append(p)
    return p


def wait_for(path, timeout=15):
    t0 = time.time()
    while not Path(path).exists():
        assert time.time() - t0 < timeout, f"timed out waiting for {path}"
        time.sleep(0.02)


def floor_keys(path):
    out = []
    for line in Path(path).read_bytes().split(b"\n"):
        try:
            o = json.loads(line)
        except ValueError:
            continue
        if isinstance(o, dict) and o.get("source") == "backfill_floor":
            out.append((o["date"], o["session"]))
    return out


def refused(r, code):
    return (r.returncode == 2 and not r.stdout and r.stderr.startswith(code + " ")
            and r.stderr.count("\n") == 1 and r.stderr.rstrip().endswith("."))


def no_values(r):
    return MARK not in r.stdout + r.stderr and str(VALUE) not in r.stdout + r.stderr


# ======================================================================================
# BREAK-1/2 and GAP-1. A closer is damaged seal evidence or a discarded floor tail.
# ======================================================================================
def assert_preflight_refusal(s, code, *, write, reason=None, **kwargs):
    before = snap(s.base)
    r = k4(s, write=write, **kwargs)
    assert refused(r, code), (r.returncode, r.stdout, r.stderr)
    if reason is not None:
        assert r.stderr.rstrip().endswith(reason)
    assert no_values(r)
    assert snap(s.base) == before


@pytest.mark.parametrize("member", ["ledger", "receipts", "log"])
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_break1_closer_only_file_is_not_known_empty(tmp_path, member, write):
    s = make(tmp_path, **{member: b"closer"})
    assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=write)


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_break1_closer_only_everywhere_refuses(tmp_path, write):
    s = make(tmp_path, ledger=b"closer", receipts=b"closer", log=b"closer")
    assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=write)


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_break1_receipts_has_no_passing_state(tmp_path, write):
    """With a valid ledger, the production receipts reader always stops before B176/B183."""
    for name, content in (("zero", b"zero"), ("missing", None), ("closer", b"closer")):
        s = make(tmp_path / name, ledger=rec_line(LATER), receipts=content)
        assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=write)
    s = make(tmp_path / "receipt", ledger=b"zero", receipts=b"zero")
    PC.append_sealed(s.ledger, [record(LATER)])
    assert_preflight_refusal(s, "BACKLOG_CLOSED", write=write)


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_unpatched_cli_refuses_uninitialized_receipts(tmp_path, write):
    s = make(tmp_path, ledger=rec_line(LATER), receipts=b"zero")
    before = snap(tmp_path)
    cmd = [sys.executable, "-B", str(Path(K4.__file__)), "--root", str(s.root),
           "--sealed-ledger", str(s.ledger), "--to-date", END, *(["--write"] if write else [])]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    assert refused(r, "ERROR_BACKLOG_STATE_UNKNOWN"), r.stderr
    assert s.receipts.name in r.stderr and no_values(r)
    assert snap(tmp_path) == before


def _torn_receipt_state(tmp_path, target):
    s = make(tmp_path, ledger=b"zero", receipts=b"zero")
    r = subprocess.run([sys.executable, "-B", "-c", TEAR_SEAL.format(repo=str(REPO)), str(s.ledger),
                        json.dumps(record(target)), "receipts"], capture_output=True, text=True,
                       timeout=20)
    assert r.returncode == 9
    assert not s.receipts.read_bytes().endswith(b"\n")
    return s


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_break2_torn_receipt_is_refused_while_open(tmp_path, write):
    s = _torn_receipt_state(tmp_path, LATER)
    assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=write)


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_break2_writer_closed_torn_receipt_must_not_pass_as_not_sealed(tmp_path, write):
    s = _torn_receipt_state(tmp_path, LATER)
    assert PC.close_open_tail(s.receipts)
    assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=write,
                             reason="The receipts file contains a closed torn seal line.")


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_break2_receipt_closer_refuses_alongside_real_receipt(tmp_path, write):
    s = _torn_receipt_state(tmp_path, LATER)
    PC.append_sealed(s.ledger, [record(LATER, "evening")])
    assert PC.read_receipts(s.receipts)
    assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=write,
                             reason="The receipts file contains a closed torn seal line.")


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_break2b_writer_closed_torn_record_hides_its_target(tmp_path, write):
    torn = rec_line(FIRST)[:-2]
    s = make(tmp_path, ledger=rec_line(LATER) + torn)
    assert PC.close_open_tail(s.ledger)
    assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=write,
                             reason="The sealed ledger contains a closed torn seal line.")


def test_break2b_intact_target_refuses(tmp_path):
    s = make(tmp_path, ledger=rec_line(LATER) + rec_line(FIRST))
    assert_preflight_refusal(s, "K4_END_AT_OR_AFTER_SEAL", write=True)


@pytest.mark.parametrize("prefix", [b"HELLO-" + MARK.encode(), b"\x00\x01", b"\xff\xfe\xfd",
                                    b"}", b" x", b"]]", b"#TORN-TAIL-CLOSE", b"{\xff"],
                         ids=["text", "nul", "nonascii", "brace", "space-x", "brackets",
                              "near", "nonascii-object"])
@pytest.mark.parametrize("member", ["ledger", "receipts", "log"])
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_gap1_non_writer_prefix_before_closer_refuses(tmp_path, member, prefix, write):
    real = {"ledger": rec_line(LATER), "receipts": b"", "log": intake_line(FRONTIER)}
    s = make(tmp_path, **{member: real[member] + prefix + CLOSER})
    assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=write)


@pytest.mark.parametrize("how", ["double-closer", "whitespace-tail", "torn-closer-then-closer"])
@pytest.mark.parametrize("member", ["ledger", "receipts", "log"])
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_gap1_writer_made_closer_shapes(tmp_path, member, how, write):
    s = make(tmp_path)
    p = getattr(s, member)
    real = p.read_bytes()
    if how == "double-closer":
        tail = TORN_PREFIX + CLOSER[:-1]
    elif how == "whitespace-tail":
        tail = b"  "
    else:
        tail = TORN_PREFIX + CLOSER[:9]
    p.write_bytes(real + tail)
    assert PC.close_open_tail(p)
    if member == "log" and how == "torn-closer-then-closer":
        before = snap(tmp_path)
        r = k4(s, write=write)
        assert r.returncode == 0 and "count=4" in r.stdout
        if not write:
            assert snap(tmp_path) == before
    else:
        assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=write)


@pytest.mark.parametrize("content,valid_tail", [
    (CLOSER, False), (TORN_PREFIX + CLOSER[:-1], False),
    (TORN_PREFIX + CLOSER[:-1] + b"x\n", False), (TORN_PREFIX + CLOSER + CLOSER, False),
    (TORN_PREFIX + CLOSER + TORN_PREFIX + CLOSER, True),
    (TORN_PREFIX + b"#TORN-TAIL-CLOSED\r\n", False),
    (TORN_PREFIX + b"#torn-tail-closed\n", False), (TORN_PREFIX + CLOSER + b"\n", False)],
    ids=["standalone", "last-no-lf", "more-bytes", "closer-line-alone-after", "two-lines",
         "crlf", "lowercase", "blank-after"])
@pytest.mark.parametrize("member", ["ledger", "receipts", "log"])
def test_closer_positions_held(tmp_path, member, content, valid_tail):
    real = intake_line(FRONTIER) if member == "log" else b""
    s = make(tmp_path, **{member: real + content})
    if member == "log" and valid_tail:
        before = snap(tmp_path)
        r = k4(s)
        assert r.returncode == 0 and "count=4" in r.stdout
        assert snap(tmp_path) == before
    else:
        assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=False)


# ======================================================================================
# Answer 7 held: 0-byte in every combination, dry and write, locks present or absent.
# ======================================================================================
COMBOS = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1) if a or b or c]


@pytest.mark.parametrize("log_lock", [False, True], ids=["nologlock", "loglock"])
@pytest.mark.parametrize("ledger_lock", [False, True], ids=["nolock", "lock"])
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
@pytest.mark.parametrize("combo", COMBOS, ids=["".join(map(str, c)) for c in COMBOS])
def test_zero_byte_every_combination_refuses_and_changes_nothing(tmp_path, combo, write,
                                                                ledger_lock, log_lock):
    normal = (rec_line(LATER), b"test-empty", intake_line(FRONTIER))
    z = dict(zip(("ledger", "receipts", "log"),
                 (b"zero" if damaged else good for damaged, good in zip(combo, normal))))
    s = make(tmp_path, ledger_lock=ledger_lock, **z)
    if log_lock:
        PC.lock_path(s.log).touch()
    before = snap(tmp_path)
    r = k4(s, write=write)
    assert refused(r, "ERROR_BACKLOG_STATE_UNKNOWN") and no_values(r)
    assert snap(tmp_path) == before


# ======================================================================================
# GAP-2. Answer 2 is met by path, but any ledger inside --root passes: a decoy ledger skips
# the real ledger's receipt; a hard link from outside passes the containment check.
# ======================================================================================
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_gap2_decoy_ledger_inside_root_refuses(tmp_path, write):
    s = make(tmp_path)
    PC.append_sealed(s.ledger, [record(LATER)])        # the real ledger is sealed: backlog closed
    assert_preflight_refusal(s, "BACKLOG_CLOSED", write=write)
    decoy = s.pred / "old" / "sealed_pools.jsonl"
    decoy.parent.mkdir()
    decoy.write_bytes(rec_line(LATER))
    PC.receipts_path(decoy).touch()
    s.empty.append(str(PC.receipts_path(decoy)))
    PC.lock_path(decoy).touch()
    assert_preflight_refusal(s, "K4_INVALID_ARGUMENT", write=write, ledger=decoy,
                             reason="--sealed-ledger must resolve to predictions/sealed_pools.jsonl under --root.")


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_gap2_hard_linked_ledger_from_outside_refuses(tmp_path, write):
    s = make(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    real = outside / "sealed_pools.jsonl"
    real.write_bytes(rec_line(LATER))
    s.ledger.unlink()
    os.link(real, s.ledger)
    PC.append_sealed(real, [record(LATER, "evening")])  # the outside sealer: its own lock, receipts
    assert PC.read_receipts(PC.receipts_path(real))
    assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=write,
                             reason="A K4 data file or floor log lock has more than one hard link.")


@pytest.mark.parametrize("member", ["ledger", "receipts", "log", "lock", "floor_lock"])
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_gap2_hard_linked_file_refuses_before_write(tmp_path, member, write):
    s = make(tmp_path)
    path = PC.lock_path(s.log) if member == "floor_lock" else getattr(s, member)
    if member == "floor_lock":
        path.touch()
    os.link(path, tmp_path / "other-name")
    reason = ("The sealed ledger lock has more than one hard link." if member == "lock" else
              "A K4 data file or floor log lock has more than one hard link.")
    assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=write, reason=reason)


# ======================================================================================
# GAP-3. Answer 1 and 3 checks are preflight only: an alias made after them (a real second
# process, here the test) hangs the write run (BREAK-1 of s439a) or creates a file outside.
# ======================================================================================
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GAP-3 limit: an alias of the floor-log lock made by another process after preflight")
def test_gap3_log_lock_hard_linked_to_ledger_lock_after_preflight_hangs(tmp_path):
    s = make(tmp_path)
    sig = tmp_path / "sig"
    sig.mkdir()
    loglock = PC.lock_path(s.log)
    assert not loglock.exists()
    proc = k4_popen(s, sig=sig, pause="before")
    wait_for(sig / "at_k1_1")                   # every preflight check has passed
    os.link(s.lock, loglock)                    # the second process makes the alias
    before = s.log.read_bytes()
    (sig / "go_k1_1").touch()
    time.sleep(4)
    assert s.log.read_bytes() == before
    assert proc.poll() == 2, "K1 waits on the lock K4 already holds"


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GAP-3 limit: an alias of the floor-log lock made by another process after preflight")
def test_gap3_log_lock_symlinked_after_preflight_creates_file_outside(tmp_path):
    s = make(tmp_path)
    sig = tmp_path / "sig"
    sig.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    proc = k4_popen(s, sig=sig, pause="before")
    wait_for(sig / "at_k1_1")
    PC.lock_path(s.log).symlink_to(outside / "created")
    (sig / "go_k1_1").touch()
    wait_for(sig / "at_k1_2")
    (sig / "go_k1_2").touch()
    out, err = proc.communicate(timeout=20)
    assert proc.returncode == 2 and not (outside / "created").exists(), (out, err)


# ======================================================================================
# Answer 6 held: a pointer rewritten between the two metadata reads by a second process.
# ======================================================================================
@pytest.mark.parametrize("change", ["other-frontier", "same-bytes-new-inode"])
def test_pointer_rewritten_between_reads(tmp_path, change):
    s = make(tmp_path)
    sig = tmp_path / "sig"
    sig.mkdir()
    proc = k4_popen(s, sig=sig, pause="pointer")
    wait_for(sig / "at_ptr")
    tmp = s.root / "ptr.tmp"
    data = s.pointer.read_bytes() if change == "same-bytes-new-inode" else \
        json.dumps(manifest(FIRST)).encode()
    tmp.write_bytes(data)
    os.replace(tmp, s.pointer)
    before = s.log.read_bytes()
    (sig / "go_ptr").touch()
    out, err = proc.communicate(timeout=20)
    if change == "other-frontier":
        assert proc.returncode == 2 and err.startswith("K4_FRONTIER_UNKNOWN ")
        assert s.log.read_bytes() == before
    else:
        assert proc.returncode == 0


@pytest.mark.parametrize("now,frontier,ok", [
    ("datetime(2025, 3, 9, 7, 59, tzinfo=timezone.utc)", "2025-03-09", False),   # PST 03-08 23:59
    ("datetime(2025, 3, 9, 8, 0, tzinfo=timezone.utc)", "2025-03-09", True),     # PST 03-09 00:00
    ("datetime(2025, 3, 9, 8, 0, tzinfo=timezone.utc)", "2025-03-10", False),
    ("datetime(2025, 3, 10, 6, 59, tzinfo=timezone.utc)", "2025-03-10", False),  # PDT 03-09 23:59
    ("datetime(2025, 3, 10, 7, 0, tzinfo=timezone.utc)", "2025-03-10", True),
    ("datetime(2025, 11, 2, 6, 59, tzinfo=timezone.utc)", "2025-11-02", False),  # PDT 11-01 23:59
    ("datetime(2025, 11, 2, 7, 0, tzinfo=timezone.utc)", "2025-11-02", True),
    ("datetime(2025, 11, 3, 7, 59, tzinfo=timezone.utc)", "2025-11-03", False),  # PST 11-02 23:59
    ("datetime(2025, 11, 3, 8, 0, tzinfo=timezone.utc)", "2025-11-03", True)])
def test_frontier_after_today_at_pacific_boundary_and_dst(tmp_path, now, frontier, ok):
    s = make(tmp_path, frontier=frontier)
    r = k4(s, "2025-01-01", clock=now)
    if ok:
        assert r.returncode == 0 and "count=0" in r.stdout
    else:
        assert refused(r, "K4_FRONTIER_UNKNOWN") and "after today" in r.stderr


# ======================================================================================
# Seal race and kill points, against round 1.
# ======================================================================================
@pytest.mark.parametrize("kill_at", ["k1_1", "k1_2"])
def test_sigkill_after_each_batch_then_seal_then_rerun(tmp_path, kill_at):
    s = make(tmp_path)
    sig = tmp_path / "sig"
    sig.mkdir()
    proc = k4_popen(s, sig=sig, pause="after")
    wait_for(sig / "at_k1_1")
    if kill_at == "k1_2":
        (sig / "go_k1_1").touch()
        wait_for(sig / "at_k1_2")
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)
    on_disk = floor_keys(s.log)
    expect = [(FIRST, "midday"), (FIRST, "evening")]
    if kill_at == "k1_2":
        expect += [(END, "midday"), (END, "evening")]
    assert on_disk == expect
    r = k4(s, write=True)
    assert r.returncode == 0
    keys = floor_keys(s.log)
    assert len(keys) == len(set(keys)) == 4
    PC.append_sealed(s.ledger, [record(NEXT)])
    assert refused(k4(s, NEXT, write=True, clock="datetime(2025, 6, 15, 2, 30, tzinfo=timezone.utc)"),
                   "BACKLOG_CLOSED")
    assert all(d < NEXT for d, _ in floor_keys(s.log))


def test_gap4_torn_floor_batch_blocks_k4_until_another_writer_closes_it(tmp_path):
    """A crash inside K1's write leaves an open tail; K4 refuses (dry and write) and cannot
    recover on its own. After any K1 writer closes the tail, the rerun completes."""
    s = make(tmp_path)
    assert k4(s, FIRST, write=True).returncode == 0
    full = json.dumps(dict(PC.outcome_known_line(END, "midday", f"{END}T00:00:00Z"),
                           source="backfill_floor", run_id="r"), sort_keys=True,
                      separators=(",", ":")).encode()
    with open(s.log, "ab") as f:
        f.write(full[:40])
    assert refused(k4(s), "ERROR_BACKLOG_STATE_UNKNOWN")
    assert refused(k4(s, write=True), "ERROR_BACKLOG_STATE_UNKNOWN")
    assert PC.close_open_tail(s.log)
    r = k4(s, write=True)
    assert r.returncode == 0 and "count=2" in r.stdout
    keys = floor_keys(s.log)
    assert len(keys) == len(set(keys)) == 4


# ======================================================================================
# Part 2 seam: the floor-log mark runs after the writes, and a Refusal from it exits 2 with
# lines on disk, the same exit as a refusal that wrote nothing.
# ======================================================================================
def test_gap5_seam_refusal_after_writes_exits_2_with_lines_written(tmp_path, monkeypatch, capsys):
    s = make(tmp_path)

    def mark(root):
        raise K4.Refusal(K4.ERROR_BACKLOG_STATE_UNKNOWN, "The floor-log mark failed.")
    monkeypatch.setattr(K4, "_floor_log_mark", mark)
    monkeypatch.setattr(K4, "_is_known_empty", lambda path, lines: not lines and str(path) in s.empty)
    rc = K4.main(["--root", str(s.root), "--to-date", END, "--sealed-ledger", str(s.ledger),
                  "--write"], clock=lambda: NOW_DT)
    assert rc == 2 and len(floor_keys(s.log)) == 4


# ======================================================================================
# READY's NITs, measured; the skips' reason, measured.
# ======================================================================================
def test_nit3_k4_waits_without_limit_on_a_held_ledger_lock(tmp_path):
    s = make(tmp_path)
    fd = os.open(str(s.lock), os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        cmd = [sys.executable, "-B", "-c", RUNNER.format(repo=str(REPO), clock=NOW, empty=s.empty), "--root",
               str(s.root), "--to-date", END, "--sealed-ledger", str(s.ledger)]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        _PROCS.append(p)
        time.sleep(5)
        assert p.poll() is None
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 0 and "count=4" in out


def test_nit4_k4_runs_while_stage_release_lock_is_held(tmp_path):
    s = make(tmp_path)
    with PC.file_lock(s.root / STAGE_LOCK_REL):
        r = k4(s, write=True, timeout=20)
    assert r.returncode == 0 and "count=4" in r.stdout


def test_nit2_run_id_with_control_characters_is_written(tmp_path):
    s = make(tmp_path)
    rid = "a\nb\x1b[31m" + MARK
    r = k4(s, END, "--run-id", rid, write=True)
    assert r.returncode == 0 and MARK not in r.stdout + r.stderr
    rows = [json.loads(x) for x in s.log.read_bytes().split(b"\n")[1:] if x]
    assert {row["run_id"] for row in rows} == {rid}


@pytest.mark.parametrize("junk", [b'{"schema":"torn', b"\xff\xfe" + MARK.encode(), b"[1]\n"])
def test_skip_reason_holds_lock_content_is_not_read(tmp_path, junk):
    s = make(tmp_path)
    s.lock.write_bytes(junk)
    r = k4(s)
    assert r.returncode == 0 and "count=4" in r.stdout and no_values(r)


# ======================================================================================
# No values in round 1's new refusals.
# ======================================================================================
@pytest.mark.parametrize("case", ["future", "dup-nested", "overlap-hardlink", "outside",
                                  "floorlock-ro", "zero-log"])
def test_round1_refusals_carry_no_values(tmp_path, case):
    s = make(tmp_path)
    ledger = None
    if case == "future":
        s.pointer.write_text(json.dumps(manifest("2025-06-20")))
    elif case == "dup-nested":
        s.pointer.write_text(json.dumps(manifest(FRONTIER))[:-1]
                             + ', "notes": {"x": "' + MARK + '", "x": "' + MARK + '"}}')
    elif case == "overlap-hardlink":
        os.link(s.lock, PC.lock_path(s.log))
    elif case == "outside":
        out = tmp_path / ("outside-" + MARK)
        out.mkdir()
        ledger = out / "sealed_pools.jsonl"
        ledger.write_bytes(rec_line(LATER))
    elif case == "floorlock-ro":
        PC.lock_path(s.log).touch()
        PC.lock_path(s.log).chmod(0o444)
    else:
        s.log.write_bytes(b"")
    before = snap(tmp_path)
    r = k4(s, write=True, ledger=ledger)
    assert r.returncode == 2 and str(VALUE) not in r.stderr
    if case != "outside":
        assert MARK not in r.stderr
    assert snap(tmp_path) == before


# ======================================================================================
# Answers 1 and 2 held: path spellings (.., ./, trailing slash, symlinked ancestor).
# ======================================================================================
@pytest.mark.parametrize("spelling,ok", [
    ("pred/../predictions/sealed_pools.jsonl", True),
    ("pred/./sealed_pools.jsonl", True),
    ("pred/../predictions/outcome_known.jsonl", False),
    ("pred/./outcome_known.jsonl.lock", False),
    ("pred/../daily3_current.json", False),
    ("anc/stream/predictions/sealed_pools.jsonl", True),
    ("anc/stream/predictions/outcome_known.jsonl", False),
    ("pred/../../stream/predictions/sealed_pools.jsonl.lock", False)])
@pytest.mark.parametrize("root_spelling", ["plain", "trailing-slash", "via-ancestor-link"])
def test_path_spellings(tmp_path, spelling, ok, root_spelling):
    s = make(tmp_path)
    (tmp_path / "anc").symlink_to(tmp_path)
    PC.lock_path(s.log).touch()
    ledger = Path(str(tmp_path) + "/" + spelling.replace("pred/", "stream/predictions/"))
    root = {"plain": str(s.root), "trailing-slash": str(s.root) + "/",
            "via-ancestor-link": str(tmp_path / "anc" / "stream")}[root_spelling]
    cmd = [sys.executable, "-B", "-c", RUNNER.format(repo=str(REPO), clock=NOW, empty=s.empty), "--root", root,
           "--to-date", END, "--sealed-ledger", str(ledger)]
    before = snap(s.root)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    if ok:
        assert r.returncode == 0 and "count=4" in r.stdout, r.stderr
    else:
        assert r.returncode == 2 and r.stderr.split()[0] in ("K4_INVALID_ARGUMENT",
                                                              "ERROR_BACKLOG_STATE_UNKNOWN"), r.stderr
    assert snap(s.root) == before


# ======================================================================================
# Mutant killers (s445a mutants B06, B13).
# ======================================================================================
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_valid_raw_utf8_ledger_record_is_accepted(tmp_path, write):
    row = record(LATER)
    row["arm_id"] += "-\u00e9"
    row["record_sha256"] = PC.record_sha256(row)
    line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    s = make(tmp_path, ledger=line)
    before = snap(tmp_path)
    r = k4(s, write=write)
    assert r.returncode == 0 and "count=4" in r.stdout, (r.returncode, r.stderr)
    assert no_values(r)
    if not write:
        assert snap(tmp_path) == before


@pytest.mark.parametrize("member", ["receipts", "log"])
def test_non_ascii_utf8_line_in_receipts_or_log_refuses(tmp_path, member):
    """OutcomeKnown and read_receipts decode ASCII and skip such a line; K4 calls it unknown."""
    if member == "log":
        line = intake_line(FRONTIER)
    else:
        line = (json.dumps({"schema": PC.SCHEMA_SEAL_RECEIPT, "ledger_line": 1,
                            "line_sha256": "b" * 64, "durable_utc": "2025-06-11T02:00:00Z",
                            "tag": MARK}) + "\n").encode("ascii")
    line = line.replace(MARK.encode(), "\u00e9".encode())
    s = make(tmp_path, **{member: line})
    assert_preflight_refusal(s, "ERROR_BACKLOG_STATE_UNKNOWN", write=False)



@pytest.mark.parametrize("member", ["log_lock", "pointer"])
def test_symlink_to_hard_link_of_ledger_lock_is_an_overlap(tmp_path, member):
    s = make(tmp_path)
    twin = tmp_path / "twin"
    os.link(s.lock, twin)
    p = PC.lock_path(s.log) if member == "log_lock" else s.pointer
    if p.exists():
        p.unlink()
    p.symlink_to(twin)
    before = snap(tmp_path)
    r = k4(s, write=True)
    assert refused(r, "K4_INVALID_ARGUMENT"), r.stderr
    assert r.stderr.rstrip().endswith("The K4 input and lock paths must be distinct.")
    assert snap(tmp_path) == before
