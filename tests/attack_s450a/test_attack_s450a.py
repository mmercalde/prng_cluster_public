"""Attack s450a on K4 part 1, fix round 2 (scripts/outcome_known_backfill.py).

Synthetic fixtures only, under pytest's tmp_path. Nothing here measures hit rate.
Strict xfails mark findings that are open today: each flips to XPASS (a red run) when fixed.
"""

import hashlib
import json
import os
import stat
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pool_contract as PC
from scripts import outcome_known_backfill as K4

FRONTIER = "2025-06-10"
FIRST = "2025-06-11"
END = "2025-06-12"
NEXT = "2025-06-13"
NOW = datetime(2025, 6, 14, 2, 30, tzinfo=timezone.utc)
SYNTHETIC_VALUE = 827
FLOOR_START = (json.dumps(PC.outcome_known_line(FRONTIER, "midday", f"{FRONTIER}T00:00:00Z"))
               + "\n").encode("ascii")


def _row(day, session, draw=SYNTHETIC_VALUE):
    return {"date": day, "session": session, "draw": draw}


def _pointer(path, rows):
    body = json.dumps(rows).encode()
    digest = PC.sha256_bytes(body)
    version = f"daily3-20250610T233000000000Z-{digest[:12]}"
    (path.parent / f"{version}.json").write_bytes(body)
    manifest = {"manifest_schema_version": 1, "version_id": version, "filename": f"{version}.json",
                "sha256": digest, "size_bytes": len(body), "record_count": len(rows),
                "first_draw": dict(zip(("date", "session"), PC.draw_key(rows[0]))),
                "last_draw": dict(zip(("date", "session"), PC.draw_key(rows[-1]))),
                "published_utc": "2025-06-10T23:30:00Z", "dataset_lineage_id": "k4-s450a-L001",
                "predecessor_sha256": None, "notes": {}}
    path.write_text(json.dumps(manifest), encoding="utf-8")


def _record(target):
    return PC.build_pool_record(
        arm_id="k4-s450a", settings={}, dataset_sha256="a" * 64,
        history_rows=[_row(FRONTIER, "midday")], target_date=target, target_session="midday",
        pool=[SYNTHETIC_VALUE], k_requested=1, generated_at_utc="2025-06-11T00:30:00Z")


@pytest.fixture
def stream(tmp_path, monkeypatch):
    root = tmp_path / "synthetic"
    predictions = root / "predictions"
    predictions.mkdir(parents=True)
    ledger = predictions / "sealed_pools.jsonl"
    receipts = PC.receipts_path(ledger)
    log = predictions / "outcome_known.jsonl"
    lock = PC.lock_path(ledger)
    ledger.touch()
    receipts.touch()
    lock.touch()
    log.write_bytes(FLOOR_START)
    empty = [ledger, receipts]
    # Test-only known-empty decision (the shipped seam), for named zero-byte synthetic files.
    monkeypatch.setattr(K4, "_is_known_empty",
                        lambda path, lines: not lines and Path(path).resolve() in empty)
    pointer = root / "daily3_current.json"
    _pointer(pointer, [_row(FRONTIER, "midday")])
    return SimpleNamespace(root=root, pred=predictions, pointer=pointer, ledger=ledger,
                           receipts=receipts, log=log, lock=lock, empty=empty, tmp=tmp_path)


def _run(s, end=END, *, write=True, ledger=None):
    argv = ["--root", str(s.root), "--to-date", end, "--sealed-ledger", str(ledger or s.ledger)]
    return K4.main(argv + (["--write"] if write else []), clock=lambda: NOW)


def _snap(base):
    out = {}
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


def _refused(s, capsys, code, *, write, end=END, ledger=None, reason=None):
    before = _snap(s.tmp)
    assert _run(s, end, write=write, ledger=ledger) == 2
    out, err = capsys.readouterr()
    assert not out
    assert err.startswith(code + " ") and err.count("\n") == 1 and err.rstrip().endswith(".")
    assert str(SYNTHETIC_VALUE) not in err
    if reason is not None:
        assert err.rstrip().endswith(reason)
    assert _snap(s.tmp) == before


def _settings(tmp_path, monkeypatch, text):
    path = tmp_path / "k4_settings.json"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(K4, "_SETTINGS_PATH", path)
    return path


def _spec(**over):
    spec = {"default": 400, "min": 1, "max": 400}
    spec.update(over)
    return json.dumps({"schema": "tfm.k4.config.v1", "max_backfill_dates": spec})


INVALID = "The registered K4 date limit is invalid."


# ======================================================================================
# GAP-A. The pin checks the resolved ledger path, but every later read, lock and the receipts
# path use the unresolved --sealed-ledger. A symlinked directory that resolves to predictions/
# at the pin and to a decoy afterwards makes K4 read the decoy's seal state.
# ======================================================================================
def test_gap_a_control_symlinked_dir_without_swap_is_closed(stream, capsys):
    PC.append_sealed(stream.ledger, [_record(NEXT)])       # the real backlog is closed
    alias = stream.tmp / "alias"
    alias.symlink_to(stream.pred)
    _refused(stream, capsys, "BACKLOG_CLOSED", write=True, ledger=alias / "sealed_pools.jsonl")


@pytest.mark.xfail(strict=True, reason="GAP-A s450a: post-pin reads use the unresolved ledger path")
def test_gap_a_symlinked_dir_swapped_after_pin_reads_decoy(stream, capsys, monkeypatch):
    PC.append_sealed(stream.ledger, [_record(NEXT)])       # the real backlog is closed
    decoy = stream.tmp / "decoy"
    decoy.mkdir()
    for name in ("sealed_pools.jsonl", "sealed_pools.receipts.jsonl", "sealed_pools.jsonl.lock"):
        (decoy / name).touch()
    # The decoy stands for an initialized-but-unused pair (the state B183 will make known-empty).
    stream.empty += [decoy / "sealed_pools.jsonl", decoy / "sealed_pools.receipts.jsonl"]
    alias = stream.tmp / "alias"
    alias.symlink_to(stream.pred)
    real_check = K4._check_paths

    def swap_then_check(*a, **k):                         # another process repoints the alias
        alias.unlink()
        alias.symlink_to(decoy)
        return real_check(*a, **k)

    monkeypatch.setattr(K4, "_check_paths", swap_then_check)
    log_before = stream.log.read_bytes()
    code = _run(stream, write=True, ledger=alias / "sealed_pools.jsonl")
    capsys.readouterr()
    assert code == 2, "K4 wrote floor lines although the stream's own receipts close the backlog"
    assert stream.log.read_bytes() == log_before


# ======================================================================================
# GAP-B. The bounds 1-400 live in the same file as the value; the code enforces only
# min <= default <= max as declared there. Raising default and max together lifts the cap.
# ======================================================================================
@pytest.mark.xfail(strict=True, reason="GAP-B s450a: registered bounds are not enforced by the code")
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_gap_b_bounds_raised_in_the_file_lift_the_cap(stream, capsys, monkeypatch, write):
    _settings(stream.tmp, monkeypatch, _spec(default=5000, max=5000))
    frontier = (date.fromisoformat(END) - timedelta(days=401)).isoformat()
    _pointer(stream.pointer, [_row(frontier, "midday")])
    before = stream.log.read_bytes()
    code = _run(stream, write=write)
    capsys.readouterr()
    assert code == 2, "a 401-date range ran past the registered 1-400 bounds"
    assert stream.log.read_bytes() == before


# ======================================================================================
# Registered setting: shapes the shipped tests do not exercise (missing, directory, not JSON,
# duplicate key, wrong schema, Boolean or float bound, min above default, wrong top level).
# Every one must refuse with K4_INVALID_ARGUMENT and change nothing, dry and write.
# ======================================================================================
BAD_SETTINGS = {
    "missing": None,
    "directory": "DIR",
    "not-json": "{",
    "empty": "",
    "duplicate-key": '{"schema":"tfm.k4.config.v1","max_backfill_dates":'
                     '{"default":400,"default":1,"min":1,"max":400}}',
    "wrong-schema": json.dumps({"schema": "tfm.k4.config.v2",
                                "max_backfill_dates": {"default": 400, "min": 1, "max": 400}}),
    "no-schema": json.dumps({"max_backfill_dates": {"default": 400, "min": 1, "max": 400}}),
    "min-boolean": _spec(min=True),
    "max-float": _spec(max=400.0),
    "default-float": _spec(default=400.0),
    "min-above-default": _spec(min=401, max=500),
    "min-zero": _spec(min=0),
    "top-list": "[]",
    "spec-list": json.dumps({"schema": "tfm.k4.config.v1", "max_backfill_dates": [400, 1, 400]}),
    "no-setting": json.dumps({"schema": "tfm.k4.config.v1"}),
    "not-utf8": b"\xff\xfe".decode("latin-1"),
}


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
@pytest.mark.parametrize("case", sorted(BAD_SETTINGS))
def test_bad_registered_setting_refuses(stream, capsys, monkeypatch, case, write):
    path = stream.tmp / "settings"
    text = BAD_SETTINGS[case]
    if text == "DIR":
        path.mkdir()
    elif case == "not-utf8":
        path.write_bytes(b"\xff\xfe{}")
    elif text is not None:
        path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(K4, "_SETTINGS_PATH", path)
    _refused(stream, capsys, "K4_INVALID_ARGUMENT", write=write, reason=INVALID)


def test_nit_settings_symlink_is_followed(stream, capsys, monkeypatch):
    """Characterisation (NIT-C): a symlink in place of the registered file is read through."""
    target = stream.tmp / "elsewhere.json"
    target.write_text(_spec(default=1), encoding="utf-8")
    link = stream.tmp / "linked_settings.json"
    link.symlink_to(target)
    monkeypatch.setattr(K4, "_SETTINGS_PATH", link)
    _refused(stream, capsys, "K4_DATE_LIMIT_EXCEEDED", write=True,
             reason="The requested date range exceeds the K4 date limit.")


RUNNER = r"""
import sys
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from scripts import outcome_known_backfill as K
empty = tuple(Path(p).resolve() for p in sys.argv[2:4])
if sys.argv[4] == "seam":
    K._is_known_empty = lambda path, lines: not lines and Path(path).resolve() in empty
sys.exit(K.main(sys.argv[5:], clock=lambda: datetime(2025, 6, 14, 2, 30, tzinfo=timezone.utc)))
"""


def _cli(s, *, cwd, seam=True, write=False, end=END):
    argv = ["--root", str(s.root), "--to-date", end, "--sealed-ledger", str(s.ledger)]
    cmd = [sys.executable, "-B", "-c", RUNNER, str(REPO), str(s.ledger), str(s.receipts),
           "seam" if seam else "none", *argv, *(["--write"] if write else [])]
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})


def test_registered_setting_is_read_from_the_checkout_not_the_cwd(stream):
    """The cap must come from configs/ in the code checkout whatever the working directory."""
    frontier = (date.fromisoformat(END) - timedelta(days=401)).isoformat()
    _pointer(stream.pointer, [_row(frontier, "midday")])
    elsewhere = stream.tmp / "cwd"
    (elsewhere / "configs").mkdir(parents=True)
    (elsewhere / "configs" / "outcome_known_backfill_config.json").write_text(
        _spec(default=5000, max=5000), encoding="utf-8")
    before = _snap(stream.root)
    r = _cli(stream, cwd=elsewhere)
    assert r.returncode == 2 and not r.stdout
    assert r.stderr == "K4_DATE_LIMIT_EXCEEDED The requested date range exceeds the K4 date limit.\n"
    assert _snap(stream.root) == before


# ======================================================================================
# Overlap is diagnosed before the link count (READY_K4_R2 point 3): a floor log hard-linked to
# the receipts file is an overlap, K4_INVALID_ARGUMENT, not a link-count refusal.
# ======================================================================================
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_overlap_by_hard_link_keeps_invalid_argument(stream, capsys, write):
    stream.log.unlink()
    os.link(stream.receipts, stream.log)
    _refused(stream, capsys, "K4_INVALID_ARGUMENT", write=write,
             reason="The K4 input and lock paths must be distinct.")


# ======================================================================================
# GAP-D. A stream root without search permission escapes as an uncaught PermissionError:
# exit 1 (the K4_WRITE_FAILED exit) with a traceback, instead of exit 2 with a code.
# ======================================================================================
@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_gap_d_unsearchable_root_exits_with_a_code(stream):
    stream.root.chmod(0o600)
    try:
        r = _cli(stream, cwd=stream.tmp)
    finally:
        stream.root.chmod(0o700)
    if r.returncode != 2:
        pytest.xfail(f"GAP-D s450a: exit {r.returncode}, stderr starts "
                     f"{r.stderr.splitlines()[0] if r.stderr else ''!r}")
    assert r.stderr.startswith("K4_INVALID_ARGUMENT ") and r.stderr.count("\n") == 1


# ======================================================================================
# Known-empty seam (scripts/outcome_known_backfill.py:149-161) in production: without the
# patch, no seal-file state lets a write run proceed today.
# ======================================================================================
def _no_seam_states(s):
    yield "zero-byte-pair", lambda: None
    yield "receipts-absent", lambda: s.receipts.unlink()

    def ledger_record_no_receipt():                        # crash between seal and receipt
        s.ledger.write_bytes(json.dumps(_record(NEXT), sort_keys=True,
                                        separators=(",", ":")).encode() + b"\n")
    yield "record-without-receipt", ledger_record_no_receipt

    def sealed():
        PC.append_sealed(s.ledger, [_record(NEXT)])
    yield "sealed", sealed

    def junk_receipt():
        s.receipts.write_bytes(b'{"schema":"other"}\n')
    yield "junk-receipt", junk_receipt


@pytest.mark.parametrize("state", ["zero-byte-pair", "receipts-absent", "record-without-receipt",
                                   "sealed", "junk-receipt"])
def test_production_known_empty_never_lets_a_write_through(stream, state):
    dict(_no_seam_states(stream))[state]()
    before = _snap(stream.root)
    r = _cli(stream, cwd=stream.tmp, seam=False, write=True)
    assert r.returncode == 2 and not r.stdout, r.stderr
    assert r.stderr.split(" ", 1)[0] in ("ERROR_BACKLOG_STATE_UNKNOWN", "BACKLOG_CLOSED")
    assert _snap(stream.root) == before


def test_known_empty_seam_is_patched_only_by_tests():
    hits = []
    for path in REPO.rglob("*.py"):
        rel = path.relative_to(REPO)
        if rel.parts[0] in ("tests", "build", "docs") or "_is_known_empty" not in path.read_text(
                encoding="utf-8", errors="replace"):
            continue
        hits.append(str(rel))
    assert hits == ["scripts/outcome_known_backfill.py"]


def test_known_empty_default_is_false_in_a_fresh_interpreter(tmp_path):
    probe = tmp_path / "zero.jsonl"
    probe.touch()
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
            "from scripts import outcome_known_backfill as K; "
            "print(K._is_known_empty(Path(sys.argv[2]), []))")
    r = subprocess.run([sys.executable, "-B", "-c", code, str(REPO), str(probe)],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and r.stdout == "False\n"


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_decoy_ledger_beside_the_real_one_refuses(stream, capsys, write):
    """Point 3 pin: a decoy in predictions/ itself (not a subfolder) is still not the ledger."""
    PC.append_sealed(stream.ledger, [_record(NEXT)])       # the real backlog is closed
    decoy = stream.pred / "decoy_pools.jsonl"
    decoy.touch()
    PC.receipts_path(decoy).touch()
    PC.lock_path(decoy).touch()
    stream.empty += [decoy, PC.receipts_path(decoy)]
    _refused(stream, capsys, "K4_INVALID_ARGUMENT", write=write, ledger=decoy,
             reason="--sealed-ledger must resolve to predictions/sealed_pools.jsonl under --root.")
