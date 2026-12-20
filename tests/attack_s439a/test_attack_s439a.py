"""Attack s439a on K4 part 1 (scripts/outcome_known_backfill.py), synthetic fixtures only.

The BREAK and GAP cases exercise the fix-round owner rulings. Other cases check the
original part-1 contract.
Nothing here measures hit rate. No test opens a real pointer, ledger, receipts or log.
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
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pool_contract as PC  # noqa: E402
from scripts import outcome_known_backfill as K4  # noqa: E402
from scripts.stage_release import LEGACY_ALIAS_NAME  # noqa: E402

MARK = "ZQX7MARK"
VALUE = 913
FRONTIER, FIRST, END, NEXT = "2025-06-10", "2025-06-11", "2025-06-12", "2025-06-13"
NOW = "datetime(2025, 6, 14, 2, 30, tzinfo=timezone.utc)"      # Pacific date 2025-06-13
NOW_DT = datetime(2025, 6, 14, 2, 30, tzinfo=timezone.utc)

TORN_PREFIX = b'{"schema":"interrupted'
RECOVERED_TAIL = TORN_PREFIX + PC.TORN_CLOSER
FLOOR_START = RECOVERED_TAIL + (json.dumps(
    PC.outcome_known_line(FRONTIER, "midday", f"{FRONTIER}T00:00:00Z")
) + "\n").encode("ascii")


def manifest(frontier, sessions):
    version = "daily3-20250610T233000000000Z-aaaaaaaaaaaa"
    return {"manifest_schema_version": 1, "version_id": version, "filename": version + ".json",
            "sha256": "a" * 64, "size_bytes": 123, "record_count": len(sessions),
            "published_utc": "2025-06-10T23:30:00Z", "dataset_lineage_id": "attack-synthetic",
            "predecessor_sha256": None, "notes": {MARK: MARK},
            "first_draw": {"date": frontier, "session": sessions[0], "draw": MARK},
            "last_draw": {"date": frontier, "session": sessions[-1], "draw": VALUE, "tag": MARK}}


RUNNER = r"""
import os, sys, time
sys.path.insert(0, {repo!r})
from datetime import datetime, timezone
from pathlib import Path
import pool_contract as PC
from scripts import outcome_known_backfill as K
# Test-only known-empty decision for the explicitly named synthetic seal files.
empty = tuple(map(Path, {empty!r}))
K._is_known_empty = lambda path, lines: not lines and path.resolve() in empty
sig = os.environ.get("K4_SIG")
if sig:
    real = PC.append_outcome_known
    calls = [0]
    def paused(*a, **k):
        out = real(*a, **k)
        calls[0] += 1
        open(os.path.join(sig, "done%d" % calls[0]), "w").close()
        while not os.path.exists(os.path.join(sig, "go%d" % calls[0])):
            time.sleep(0.02)
        return out
    PC.append_outcome_known = paused
sys.exit(K.main(sys.argv[1:], clock=lambda: {clock}))
"""

SEALER = r"""
import json, os, sys, time
sys.path.insert(0, {repo!r})
import pool_contract as PC
ledger, record, out, sig = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3], sys.argv[4]
if sig != "-":
    real = PC.append_records
    def paused(path, records):
        open(os.path.join(sig, "inside"), "w").close()
        while not os.path.exists(os.path.join(sig, "go")):
            time.sleep(0.02)
        return real(path, records)
    PC.append_records = paused
receipts = PC.append_sealed(ledger, [record])
open(out, "w").write(json.dumps({{"done_utc": PC.utc_now_z(), "receipts": receipts}}))
"""


# ----------------------------------------------------------------------------- helpers ----
def snap(base):
    """Every entry under base: type, mode, size, mtime_ns, inode, sha256 or link target."""
    out = {}
    for dp, dns, fns in os.walk(base, followlinks=False):
        for n in dns + fns:
            p = os.path.join(dp, n)
            st = os.lstat(p)
            e = (stat.S_IFMT(st.st_mode), st.st_mode & 0o7777, st.st_size, st.st_mtime_ns, st.st_ino)
            if stat.S_ISLNK(st.st_mode):
                e += (os.readlink(p),)
            elif stat.S_ISREG(st.st_mode) and os.access(p, os.R_OK):
                e += (hashlib.sha256(Path(p).read_bytes()).hexdigest(),)
            out[os.path.relpath(p, base)] = e
    return out


def make(base, frontier=FRONTIER, sessions=("midday",), pointer=None):
    root = base / "stream"
    pred = root / "predictions"
    pred.mkdir(parents=True)
    ledger = pred / "sealed_pools.jsonl"
    receipts = PC.receipts_path(ledger)
    log = pred / "outcome_known.jsonl"
    ledger.touch()
    receipts.touch()
    log.write_bytes(FLOOR_START)
    PC.lock_path(ledger).touch()
    ptr = root / "daily3_current.json"
    if pointer is None:
        pointer = manifest(frontier, sessions)
    ptr.write_text(pointer if isinstance(pointer, str) else json.dumps(pointer))
    return SimpleNamespace(base=base, root=root, pred=pred, ledger=ledger, receipts=receipts,
                           log=log, pointer=ptr, lock=PC.lock_path(ledger))


def k4(s, end=END, *extra, write=False, clock=NOW, timeout=20, env=None, root=None, ledger=None, reject_empty=None):
    cmd = [sys.executable, "-B", "-c", RUNNER.format(repo=str(REPO), clock=clock,
                  empty=[str(path) for path in (s.ledger, s.receipts) if path != reject_empty]),
           "--root", str(root or s.root), "--to-date", end,
           "--sealed-ledger", str(ledger or s.ledger), *(["--write"] if write else []), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          env=dict(os.environ, **(env or {})))


_PROCS = []


@pytest.fixture(autouse=True)
def _reap_children():
    """A failed assertion must not leave a paused K4 or sealer running."""
    yield
    while _PROCS:
        p = _PROCS.pop()
        if p.poll() is None:
            p.kill()
            p.wait()


def popen(cmd, **kw):
    p = subprocess.Popen(cmd, **kw)
    _PROCS.append(p)
    return p


def k4_popen(s, end=END, *extra, sig=None, clock=NOW):
    cmd = [sys.executable, "-B", "-c", RUNNER.format(repo=str(REPO), clock=clock,
                  empty=[str(s.ledger), str(s.receipts)]),
           "--root", str(s.root), "--to-date", end, "--sealed-ledger", str(s.ledger),
           "--write", *extra]
    env = dict(os.environ, **({"K4_SIG": str(sig)} if sig else {}))
    return popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


def wait_for(path, timeout=15):
    t0 = time.time()
    while not Path(path).exists():
        assert time.time() - t0 < timeout, f"timed out waiting for {path}"
        time.sleep(0.02)


def lock_free(path):
    fd = os.open(str(path), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def record(target, session="midday"):
    return PC.build_pool_record(
        arm_id="k4-attack-" + MARK, settings={MARK: MARK}, dataset_sha256="a" * 64,
        history_rows=[{"date": FRONTIER, "session": "midday", "draw": VALUE}],
        target_date=target, target_session=session, pool=[VALUE], k_requested=1,
        generated_at_utc="2025-06-11T00:30:00Z")


def lines(path):
    raw = Path(path).read_bytes()
    assert raw.startswith(FLOOR_START)
    return [json.loads(x) for x in raw[len(FLOOR_START):].splitlines()]


def assert_refusal(r, code):
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    assert not r.stdout
    assert r.stderr.startswith(code + " ") and r.stderr.count("\n") == 1
    assert r.stderr.rstrip().endswith(".")


# ------------------------------------------------- 1, 2: unknown input, nothing written ----
DAMAGE = ["missing", "mode000", "dir", "dangling", "torn", "badutf8", "wrongshape", "symlink"]


def damage(s, member, how):
    p = {"pointer": s.pointer, "ledger": s.ledger, "receipts": s.receipts, "log": s.log,
         "lock": s.lock}[member]
    good = p.read_bytes()
    if how == "missing":
        p.unlink()
    elif how == "mode000":
        p.chmod(0)
    elif how == "dir":
        p.unlink()
        p.mkdir()
    elif how == "dangling":
        p.unlink()
        p.symlink_to(s.base / "nowhere" / "x")
    elif how == "torn":
        p.write_bytes(good + b'{"schema":"' + MARK.encode())
    elif how == "badutf8":
        p.write_bytes(good + b"\xff\xfe" + MARK.encode() + b"\n")
    elif how == "wrongshape":
        p.write_bytes(b'{"last_draw":[1]}' if member == "pointer" else b'["' + MARK.encode() + b'"]\n')
    elif how == "symlink":
        real = s.base / "real_elsewhere"
        real.write_bytes(good)
        p.unlink()
        p.symlink_to(real)
    return p


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
@pytest.mark.parametrize("how", DAMAGE)
@pytest.mark.parametrize("member", ["pointer", "ledger", "receipts", "log", "lock"])
def test_unknown_input_refuses_and_changes_nothing(tmp_path, member, how, write):
    s = make(tmp_path)
    if member == "lock" and how in ("torn", "badutf8", "wrongshape"):
        pytest.skip("lock content is not data")
    p = damage(s, member, how)
    before = snap(tmp_path)
    try:
        r = k4(s, write=write)
    finally:
        after = snap(tmp_path)
        if how == "mode000":
            p.chmod(0o644)
    code = "K4_FRONTIER_UNKNOWN" if member == "pointer" else "ERROR_BACKLOG_STATE_UNKNOWN"
    if member == "ledger" and how in ("dangling", "symlink"):
        code = "K4_INVALID_ARGUMENT"
    assert_refusal(r, code)
    assert MARK not in r.stderr
    assert after == before


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_ledger_missing_while_receipts_exist(tmp_path, write):
    s = make(tmp_path)
    PC.append_sealed(s.ledger, [record(NEXT)])
    s.ledger.unlink()
    before = snap(tmp_path)
    r = k4(s, write=write)
    assert_refusal(r, "ERROR_BACKLOG_STATE_UNKNOWN")
    assert "sealed ledger" in r.stderr and snap(tmp_path) == before


@pytest.mark.parametrize("member", ["ledger", "receipts", "log"])
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_zero_byte_state_refuses(tmp_path, member, write):
    s = make(tmp_path)
    path = getattr(s, member)
    path.write_bytes(b"")
    before = snap(tmp_path)
    result = k4(s, write=write, reject_empty=path)
    assert_refusal(result, "ERROR_BACKLOG_STATE_UNKNOWN")
    assert path.name in result.stderr and snap(tmp_path) == before


@pytest.mark.parametrize("how", ["mode000", "readonly", "dir", "dangling", "symlink"])
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_floor_log_lock_preflight(tmp_path, how, write):
    s = make(tmp_path)
    lk = PC.lock_path(s.log)
    if how in ("mode000", "readonly"):
        lk.touch()
        lk.chmod(0 if how == "mode000" else 0o444)
    elif how == "dir":
        lk.mkdir()
    elif how == "dangling":
        lk.symlink_to(tmp_path / "nowhere" / "x")
    else:
        target = tmp_path / "regular-lock"
        target.touch()
        lk.symlink_to(target)
    before = snap(tmp_path)
    result = k4(s, write=write)
    assert_refusal(result, "ERROR_BACKLOG_STATE_UNKNOWN")
    assert "floor log lock" in result.stderr and snap(tmp_path) == before


def test_floor_log_lock_symlink_does_not_create_target(tmp_path):
    s = make(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    PC.lock_path(s.log).symlink_to(outside / "created")
    before = snap(tmp_path)
    result = k4(s, write=True)
    assert_refusal(result, "ERROR_BACKLOG_STATE_UNKNOWN")
    assert "floor log lock" in result.stderr and snap(tmp_path) == before


@pytest.mark.parametrize("member", ["log", "ledger", "receipts"])
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_writers_own_torn_tail_closer(tmp_path, member, write):
    s = make(tmp_path)
    p = getattr(s, member)
    real = FLOOR_START if member == "log" else b""
    p.write_bytes(real + TORN_PREFIX + b"-another")
    assert PC.close_open_tail(p)
    recovered = real + TORN_PREFIX + b"-another" + PC.TORN_CLOSER
    assert p.read_bytes() == recovered
    before = snap(tmp_path)
    r = k4(s, write=write)
    if member == "log":
        assert r.returncode == 0 and "count=4" in r.stdout
        assert p.read_bytes().startswith(recovered)
    else:
        assert_refusal(r, "ERROR_BACKLOG_STATE_UNKNOWN")
        assert "contains a closed torn seal line." in r.stderr
    if member != "log" or not write:
        assert snap(tmp_path) == before


# ------------------------------------------------------------------- 3: the frontier ----
@pytest.mark.parametrize("sessions,end,expect", [
    (("evening", "midday"), FRONTIER, []),
    (("midday",), FRONTIER, []),
    (("evening",), FIRST, [(FIRST, "midday"), (FIRST, "evening")]),
    (("midday",), "2025-06-09", []),
    (("evening", "midday"), END,
     [(FIRST, "midday"), (FIRST, "evening"), (END, "midday"), (END, "evening")]),
], ids=["both-end-eq", "one-end-eq", "evening-end+1", "end-before", "both-end+2"])
def test_frontier_and_floor_lines(tmp_path, sessions, end, expect):
    s = make(tmp_path, sessions=sessions)
    r = k4(s, end, write=True)
    assert r.returncode == 0, r.stderr
    got = lines(s.log)
    assert [(x["date"], x["session"]) for x in got] == expect
    for x in got:
        assert x["known_utc"] == f"{x['date']}T00:00:00Z" and x["source"] == "backfill_floor"
        assert set(x) <= set(PC.OUTCOME_KNOWN_FIELDS)
        assert x["date"] > FRONTIER


def test_future_frontier_refuses(tmp_path):
    s = make(tmp_path, frontier="2099-01-01")
    before = snap(tmp_path)
    result = k4(s, write=True)
    assert_refusal(result, "K4_FRONTIER_UNKNOWN")
    assert "after today" in result.stderr and snap(tmp_path) == before


@pytest.mark.parametrize("problem", ["unsupported-schema", "missing-fields"])
def test_pointer_schema_is_validated(tmp_path, problem):
    pointer = manifest(FRONTIER, ("midday",))
    if problem == "unsupported-schema":
        pointer["manifest_schema_version"] = 999
    else:
        del pointer["filename"]
    s = make(tmp_path, pointer=pointer)
    before = snap(tmp_path)
    assert_refusal(k4(s, write=True), "K4_FRONTIER_UNKNOWN")
    assert snap(tmp_path) == before


@pytest.mark.parametrize("key", ["last_draw", "session"])
def test_pointer_duplicate_keys_refuse(tmp_path, key):
    pointer = json.dumps(manifest(FRONTIER, ("midday",)))
    if key == "last_draw":
        pointer = pointer.replace('"last_draw":', '"last_draw": {}, "last_draw":')
    else:
        pointer = pointer.replace('"session":', '"session": "evening", "session":')
    s = make(tmp_path, pointer=pointer)
    before = snap(tmp_path)
    assert_refusal(k4(s, write=True), "K4_FRONTIER_UNKNOWN")
    assert snap(tmp_path) == before


# --------------------------------------------------------- 4: the Pacific date test ----
# (UTC instant, Pacific date by hand from the US rules: 2nd Sunday of March 02:00 PST ->
#  03:00 PDT at 10:00Z; 1st Sunday of November 02:00 PDT -> 01:00 PST at 09:00Z)
PACIFIC_CASES = [
    ("2025-03-09T07:59:59", "2025-03-08"), ("2025-03-09T08:00:00", "2025-03-09"),
    ("2025-03-09T09:59:59", "2025-03-09"), ("2025-03-09T10:00:00", "2025-03-09"),
    ("2025-03-10T06:59:59", "2025-03-09"), ("2025-03-10T07:00:00", "2025-03-10"),
    ("2025-11-02T06:59:59", "2025-11-01"), ("2025-11-02T07:00:00", "2025-11-02"),
    ("2025-11-02T08:30:00", "2025-11-02"), ("2025-11-02T09:30:00", "2025-11-02"),
    ("2025-11-03T07:59:59", "2025-11-02"), ("2025-11-03T08:00:00", "2025-11-03"),
    ("2025-06-14T06:59:59", "2025-06-13"), ("2025-06-14T07:00:00", "2025-06-14"),
    ("2025-12-20T07:59:59", "2025-12-19"), ("2025-12-20T08:00:00", "2025-12-20"),
]


@pytest.mark.parametrize("instant,pac", PACIFIC_CASES)
def test_pacific_today_yesterday_tomorrow(tmp_path, capsys, monkeypatch, instant, pac):
    today = date.fromisoformat(pac)
    clock = datetime.fromisoformat(instant).replace(tzinfo=timezone.utc)
    for delta, ok in ((-1, True), (0, False), (1, False)):
        end = (today + timedelta(days=delta)).isoformat()
        base = tmp_path / f"d{delta}"
        base.mkdir()
        s = make(base, frontier=(today - timedelta(days=3)).isoformat())
        monkeypatch.setattr(K4, "_is_known_empty", lambda path, lines: not lines and path in (s.ledger, s.receipts))
        rc = K4.main(["--root", str(s.root), "--to-date", end, "--sealed-ledger", str(s.ledger)],
                     clock=lambda: clock)
        out, err = capsys.readouterr()
        if ok:
            assert rc == 0 and "count=4" in out, (end, err)
        else:
            assert rc == 2 and err.startswith("K4_END_NOT_PAST "), (end, out, err)


@pytest.mark.parametrize("tz", ["UTC", "America/Los_Angeles"])
def test_naive_clock_refuses_in_any_host_zone(tmp_path, tz):
    s = make(tmp_path)
    before = snap(tmp_path)
    r = k4(s, END, write=True, clock="datetime(2025, 6, 13, 3, 0)", env={"TZ": tz})
    assert_refusal(r, "K4_INVALID_ARGUMENT")
    assert "time zone" in r.stderr and snap(tmp_path) == before


# ---------------------------------------------------------------- 5: the seal race ----
def test_sealer_blocks_until_k4_ends_and_floor_stays_before_its_target(tmp_path):
    s = make(tmp_path)
    sig = tmp_path / "sig"
    sig.mkdir()
    proc = k4_popen(s, sig=sig)
    wait_for(sig / "done1")
    out = tmp_path / "seal.json"
    seal = popen([sys.executable, "-B", "-c", SEALER.format(repo=str(REPO)), str(s.ledger),
                             json.dumps(record(NEXT)), str(out), "-"])
    time.sleep(1.0)
    assert seal.poll() is None and not out.exists() and s.ledger.read_bytes() == b""
    assert not lock_free(s.lock)
    (sig / "go1").touch()
    wait_for(sig / "done2")
    time.sleep(0.5)
    assert seal.poll() is None and s.ledger.read_bytes() == b""
    (sig / "go2").touch()
    assert proc.wait(timeout=20) == 0
    k4_end = PC.utc_now_z()
    assert seal.wait(timeout=20) == 0
    done = json.loads(out.read_text())
    assert PC.parse_utc(done["receipts"][0]["durable_utc"]) >= PC.parse_utc(k4_end) - timedelta(seconds=1)
    assert max(x["date"] for x in lines(s.log)) < NEXT
    # the next K4 run is refused: a receipt now exists
    assert_refusal(k4(s, write=True), "BACKLOG_CLOSED")


def test_seal_in_flight_before_k4_takes_lock(tmp_path):
    s = make(tmp_path)
    sig = tmp_path / "sig"
    sig.mkdir()
    out = tmp_path / "seal.json"
    seal = popen([sys.executable, "-B", "-c", SEALER.format(repo=str(REPO)), str(s.ledger),
                             json.dumps(record(NEXT)), str(out), str(sig)])
    wait_for(sig / "inside")                      # ledger line durable, receipt not yet written
    proc = k4_popen(s)
    time.sleep(1.0)
    assert proc.poll() is None and s.log.read_bytes() == FLOOR_START
    (sig / "go").touch()
    assert seal.wait(timeout=20) == 0
    _, err = proc.communicate(timeout=20)
    assert proc.returncode == 2 and err.startswith("BACKLOG_CLOSED ")
    assert s.log.read_bytes() == FLOOR_START


def test_sigkill_between_dates_then_rerun_completes_without_duplicates(tmp_path):
    s = make(tmp_path)
    sig = tmp_path / "sig"
    sig.mkdir()
    proc = k4_popen(s, sig=sig)
    wait_for(sig / "done1")
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)
    first = lines(s.log)
    assert [(x["date"], x["session"]) for x in first] == [(FIRST, "midday"), (FIRST, "evening")]
    assert lock_free(s.lock)
    r = k4(s, write=True)
    assert r.returncode == 0 and f"count=2 first={END} midday" in r.stdout
    keys = [(x["date"], x["session"]) for x in lines(s.log)]
    assert keys == [(FIRST, "midday"), (FIRST, "evening"), (END, "midday"), (END, "evening")]
    assert lines(s.log)[:2] == first


def test_read_only_lock_excludes_append_sealed_same_inode(tmp_path):
    s = make(tmp_path)
    sig = tmp_path / "sig"
    sig.mkdir()
    proc = k4_popen(s, sig=sig)
    wait_for(sig / "done1")
    ino = s.lock.stat().st_ino
    probe = subprocess.run([sys.executable, "-B", "-c",
                            "import sys,fcntl,os; sys.path.insert(0,%r); import pool_contract as PC\n"
                            "fd=os.open(str(PC.lock_path(sys.argv[1])), os.O_RDWR|os.O_CREAT, 0o644)\n"
                            "try:\n fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB); print('GOT')\n"
                            "except BlockingIOError: print('BLOCKED', os.fstat(fd).st_ino)" % str(REPO),
                            str(s.ledger)], capture_output=True, text=True, timeout=10)
    (sig / "go1").touch()
    wait_for(sig / "done2")
    (sig / "go2").touch()
    assert proc.wait(timeout=20) == 0
    assert probe.stdout.split() == ["BLOCKED", str(ino)]


# --------------------------------------------------------- containment and path identity ----
def _alias(tmp_path, s, via):
    PC.lock_path(s.log).touch()                   # K1 / the intake create it on first use
    PC.receipts_path(s.log).touch()
    if via == "root-symlink":
        (tmp_path / "rootlink").symlink_to(s.root)
        root = tmp_path / "rootlink"
        return root, root / "predictions" / "outcome_known.jsonl"
    (tmp_path / "predlink").symlink_to(s.pred)
    return s.root, tmp_path / "predlink" / "outcome_known.jsonl"


@pytest.mark.parametrize("via", ["root-symlink", "dir-symlink"])
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_overlap_guard_refuses_symlink_alias(tmp_path, via, write):
    s = make(tmp_path)
    root, ledger = _alias(tmp_path, s, via)
    before = snap(tmp_path)
    assert_refusal(k4(s, root=root, ledger=ledger, write=write, timeout=6), "K4_INVALID_ARGUMENT")
    assert snap(tmp_path) == before
    assert lock_free(PC.lock_path(s.log))


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_ledger_lock_same_inode_as_log_lock_refuses(tmp_path, write):
    s = make(tmp_path)
    s.lock.unlink()
    PC.lock_path(s.log).touch()
    os.link(PC.lock_path(s.log), s.lock)
    before = snap(tmp_path)
    assert_refusal(k4(s, write=write, timeout=6), "K4_INVALID_ARGUMENT")
    assert snap(tmp_path) == before
    assert lock_free(PC.lock_path(s.log))


@pytest.mark.parametrize("via", ["direct", "symlink"])
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_ledger_outside_stream_refuses_before_lock(tmp_path, via, write):
    s = make(tmp_path)
    outside = tmp_path / "outside.jsonl"
    outside.write_bytes(s.ledger.read_bytes())
    ledger = outside
    if via == "symlink":
        ledger = s.pred / "alias.jsonl"
        ledger.symlink_to(outside)
    # No lock at either path: the reason must still be containment.
    before = snap(tmp_path)
    result = k4(s, ledger=ledger, write=write)
    assert_refusal(result, "K4_INVALID_ARGUMENT")
    assert "must resolve to predictions/sealed_pools.jsonl" in result.stderr and snap(tmp_path) == before


def test_ledger_symlink_inside_stream_refuses(tmp_path):
    s = make(tmp_path)
    target = s.pred / "actual-ledger.jsonl"
    s.ledger.rename(target)
    s.ledger.symlink_to(target)
    before = snap(tmp_path)
    result = k4(s, write=True)
    assert_refusal(result, "K4_INVALID_ARGUMENT")
    assert "must resolve to predictions/sealed_pools.jsonl" in result.stderr and snap(tmp_path) == before


@pytest.mark.parametrize("member", ["pointer", "log", "receipts"])
def test_overlap_guard_refuses_hard_link_to_input(tmp_path, member):
    s = make(tmp_path)
    s.ledger.unlink()
    os.link(getattr(s, member), s.ledger)
    before = snap(tmp_path)
    result = k4(s, write=True)
    assert_refusal(result, "K4_INVALID_ARGUMENT")
    assert "must be distinct" in result.stderr and snap(tmp_path) == before


# ------------------------------------------------- 6: stops and K4_INVALID_ARGUMENT ----
@pytest.mark.parametrize("target,durable", [(NEXT, None), ("2025-07-30", None),
                                            (FIRST, "2030-01-01T00:00:00Z")],
                         ids=["receipt", "beyond-end", "late"])
def test_any_receipt_refuses(tmp_path, target, durable):
    s = make(tmp_path)
    PC.append_sealed(s.ledger, [record(target)], _now=(lambda: durable) if durable else None)
    before = snap(tmp_path)
    assert_refusal(k4(s, "2025-06-10", write=True), "BACKLOG_CLOSED")
    assert snap(tmp_path) == before


@pytest.mark.parametrize("end,code", [(NEXT, "K4_END_NOT_PAST"), (END, "K4_END_AT_OR_AFTER_SEAL"),
                                      (FIRST, None)])
def test_end_vs_unreceipted_seal_target(tmp_path, end, code):
    s = make(tmp_path)
    PC.append_records(s.ledger, [record(END), record("2025-06-20")])
    before = snap(tmp_path)
    r = k4(s, end, write=True)
    if code:
        assert_refusal(r, code)
        assert snap(tmp_path) == before
    else:
        assert r.returncode == 0 and max(x["date"] for x in lines(s.log)) < END


def _inproc(s, capsys, monkeypatch, *, root=None, ledger=None, extra=(), repo=None):
    if repo is not None:
        monkeypatch.setattr(K4, "_REPO", repo)
    before = snap(s.base)
    rc = K4.main(["--root", str(root or s.root), "--to-date", END, "--sealed-ledger",
                  str(ledger or s.ledger), "--write", *extra], clock=lambda: NOW_DT)
    out, err = capsys.readouterr()
    return rc, out, err, snap(s.base) == before


@pytest.mark.parametrize("kind", ["root-is-file", "root-is-repo", "root-above-repo",
                                  "legacy-alias", "predictions-symlink"])
def test_invalid_root(tmp_path, capsys, monkeypatch, kind):
    s = make(tmp_path)
    root, repo = s.root, None
    if kind == "root-is-file":
        root = tmp_path / "afile"
        root.write_text("x")
    elif kind == "root-is-repo":
        repo = s.root                             # a synthetic stand-in for the repository
    elif kind == "root-above-repo":
        repo = s.root / "sub" / "repo"
    elif kind == "legacy-alias":
        (s.root / LEGACY_ALIAS_NAME).write_text("{}")
    else:
        real = s.root / "realpred"
        s.pred.rename(real)
        s.pred.symlink_to(real)
        s.ledger = s.pred / "sealed_pools.jsonl"
    rc, out, err, same = _inproc(s, capsys, monkeypatch, root=root, repo=repo)
    assert rc == 2 and not out and err.startswith("K4_INVALID_ARGUMENT ") and same, err


@pytest.mark.parametrize("which", ["log", "pointer", "log-lock"])
def test_overlapping_paths_direct(tmp_path, capsys, monkeypatch, which):
    s = make(tmp_path)
    ledger = {"log": s.log, "pointer": s.pointer, "log-lock": PC.lock_path(s.log)}[which]
    ledger.touch()
    PC.lock_path(ledger).touch()
    PC.receipts_path(ledger).touch()
    before = snap(s.base)
    r = k4(s, write=True, ledger=ledger, timeout=10)   # subprocess: a missed guard deadlocks
    assert_refusal(r, "K4_INVALID_ARGUMENT")
    assert snap(s.base) == before


@pytest.mark.parametrize("extra", [["--run-id", ""], ["--zzz=" + MARK], ["--to-date", MARK]])
def test_invalid_cli(tmp_path, capsys, monkeypatch, extra):
    s = make(tmp_path)
    rc, out, err, same = _inproc(s, capsys, monkeypatch, extra=extra)
    code = "K4_END_NOT_WHOLE_DATE" if extra[0] == "--to-date" else "K4_INVALID_ARGUMENT"
    assert rc == 2 and err.startswith(code + " ") and same and MARK not in err + out, err


# ------------------------------------------------------------------ 7: no values ----
def test_no_values_in_output_or_new_lines(tmp_path):
    s = make(tmp_path)
    PC.append_records(s.ledger, [record("2025-06-20")])
    PC.append_outcome_known(s.log, [("2025-06-01", "midday")], "2025-06-01T05:00:00Z",
                            source="intake-" + MARK, run_id="run-" + MARK)
    old = s.log.read_bytes()
    outs = []
    for write in (False, True):
        r = k4(s, write=write)
        assert r.returncode == 0
        outs.append(r.stdout + r.stderr)
    new = s.log.read_bytes()[len(old):]
    assert MARK.encode() not in new and str(VALUE).encode() not in new
    for x in map(json.loads, new.splitlines()):
        assert set(x) <= {"schema", "date", "session", "known_utc", "source", "run_id"}
    # refusal paths with the marker in every refused input
    s2 = make(tmp_path / "r")
    s2.receipts.write_text(json.dumps({"schema": PC.SCHEMA_SEAL_RECEIPT, "ledger_line": 1,
                                       "line_sha256": "b" * 64, "record_sha256": MARK,
                                       "durable_utc": "2025-06-11T00:00:00Z", "x": MARK}) + "\n")
    outs.append(k4(s2, write=True).stderr)
    s2.receipts.write_bytes(b"")
    s2.ledger.write_text('{"x":"%s"}\n' % MARK)
    outs.append(k4(s2, write=True).stderr)
    s2.ledger.write_bytes(b"")
    s2.pointer.write_text('{"last_draw":{"date":"%s","session":"midday"}}' % MARK)
    outs.append(k4(s2, write=True).stderr)
    text = "\n".join(outs)
    assert MARK not in text and str(VALUE) not in text, text


def test_cli_run_id_is_written_verbatim(tmp_path):
    """NIT-2 (measured): --run-id is copied verbatim into every floor line; it is operator text,
    not a draw value, but it is the one free-text field K4 writes."""
    s2 = make(tmp_path / "b")
    r = k4(s2, END, "--run-id", MARK, write=True)
    assert r.returncode == 0 and all(x["run_id"] == MARK for x in lines(s2.log))


# --------------------------------------------------------------- 8: idempotence ----
def test_second_run_writes_nothing_and_existing_line_kept(tmp_path):
    s = make(tmp_path)
    PC.append_outcome_known(s.log, [(FIRST, "midday")], f"{FIRST}T05:00:00Z",
                            source="intake", run_id="intake-1")
    kept = s.log.read_bytes()
    r1 = k4(s, write=True)
    assert r1.returncode == 0 and "count=3" in r1.stdout
    assert s.log.read_bytes().startswith(kept)
    before = snap(tmp_path)
    r2 = k4(s, write=True)
    assert r2.returncode == 0 and "count=0" in r2.stdout
    assert snap(tmp_path) == before
    known = PC.OutcomeKnown(s.log)
    assert known.known((FIRST, "midday")) == PC.parse_utc(f"{FIRST}T05:00:00Z")


# ------------------------------------------- floor-log line checks (mutants A12, A13, A22) ----
@pytest.mark.parametrize("line", [
    {"extra": "x"}, {"source": ""}, {"run_id": 7}, {"known_utc": "not-a-time"},
    {"known_utc": "2025-06-01T00:00:00"},
], ids=["extra-field", "empty-source", "int-run-id", "bad-known-utc", "naive-known-utc"])
def test_floor_log_line_checks(tmp_path, line):
    s = make(tmp_path)
    row = {"schema": PC.SCHEMA_OUTCOME_KNOWN, "date": "2025-06-01", "session": "midday",
           "known_utc": "2025-06-01T00:00:00Z", "source": "s", "run_id": "r"}
    row.update(line)
    s.log.write_text(json.dumps(row) + "\n")
    before = snap(tmp_path)
    assert_refusal(k4(s, write=True), "ERROR_BACKLOG_STATE_UNKNOWN")
    assert snap(tmp_path) == before


def test_second_k4_blocks_while_first_holds_the_lock(tmp_path):
    """Mutant A09 (LOCK_SH): a second K4 must wait for the first."""
    s = make(tmp_path)
    sig = tmp_path / "sig"
    sig.mkdir()
    first = k4_popen(s, sig=sig)
    wait_for(sig / "done1")
    second = k4_popen(s)
    time.sleep(1.0)
    still = second.poll() is None
    (sig / "go1").touch()
    wait_for(sig / "done2")
    (sig / "go2").touch()
    assert first.wait(timeout=20) == 0
    out, _ = second.communicate(timeout=20)
    assert still and second.returncode == 0 and "count=0" in out


def test_unknown_state_refusal_carries_notice_preview_tag(tmp_path):
    """Mutant A16. NIT-1: the preview is a fixed tag; it names no key or file of a notice."""
    s = make(tmp_path)
    s.log.unlink()
    r = k4(s)
    assert r.stderr.startswith("ERROR_BACKLOG_STATE_UNKNOWN [owner notice preview] ")
