"""[s109w] Item 7 Lane 1: Beta R2 question 3 (X-ITEM7-LANE1_R2_BETA_REVIEW.md), backup patch v5.

The race: backup v4 (fixpass3_s109p/..._v4.patch) reads the journal once to decide the cut, then
queues the LIVE journal, head and requests.jsonl paths; the staging loop copies them later. The
backup's run.lock does not stop the gate. A normal TRY_ENDED appended in that gap (span OPEN,
true verdict, skipped_draws) reaches the saved journal, and the head names its hash.
v5 (fixw_s109w/..._v5.patch) reads the three from ONE snapshot under the gate's journal lock.

Harness as s109p's: block 2b is taken from the patch's '+' lines and exec'd with add_file
recording (src, dest); the test reads each src AFTER the race, as the staging loop would.
Synthetic data only; no real draw value is read or printed. Every test points the WATCHER halt
file at an absent per-test path.
"""
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
from test_walk_forward_gate_blind import root, scen  # noqa: F401,E402  fixtures only
import test_walk_forward_gate_blind as B  # noqa: E402

IO = B.io()
DRAFTS = REPO / "docs" / "drafts" / "item7_v1"
V4 = DRAFTS / "fixpass3_s109p" / "R1_tfm_state_backup_gate_state_v4.patch"
V5 = Path(os.environ.get("S109W_BACKUP_PATCH") or
          DRAFTS / "fixw_s109w" / "R1_tfm_state_backup_gate_state_v5.patch")
SNAP_FILES = ("gate_state/journal.jsonl", "gate_state/journal.head.json", "gate_state/requests.jsonl")


@pytest.fixture(autouse=True)
def _no_host_halt(monkeypatch, tmp_path):
    monkeypatch.setattr(IO, "AGENT_HALT_PATH", str(tmp_path / "no_agent_halt"))


def _block(patch):
    lines = Path(patch).read_text().splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("+# 2b. ~/tfm_gate_state"))
    out = []
    for ln in lines[i:]:
        if not ln.startswith("+"):
            break
        out.append(ln[1:])
    return "\n".join(out) + "\n"


def _run_block(home, patch=V5):
    inc, exc = [], []
    g = {"os": os, "HOME": str(home), "EXCLUDED": exc, "WORK": str(home / ".cache" / "work"),
         "add_file": lambda src, dest: inc.append((src, dest))}
    exec(compile(_block(patch), "patch_block_2b", "exec"), g)
    return inc, exc


@pytest.fixture
def live_home(root):
    """A home whose tfm_gate_state IS the scenario's live state root (a symlink), so the gate
    and the backup block share files and the journal lock."""
    made = []

    def _mk(s, tag):
        home = root / f"home_{tag}"
        home.mkdir()
        (home / "tfm_gate_state").symlink_to(Path(s.paths.root), target_is_directory=True)
        made.append(home)
        return home
    yield _mk
    for h in made:
        (h / "tfm_gate_state").unlink()
        shutil.rmtree(h, ignore_errors=True)


def _request_seen(paths, rid):
    with IO.journal_lock(paths, timeout_s=5):
        rec = IO.journal_append(paths, {"type": "REQUEST_SEEN", "request_id": rid,
                                        "request_sha256": hashlib.sha256(rid.encode()).hexdigest(),
                                        "class": "REPLAY", "kind": "retrain", "path": "/x",
                                        "created_at": None})
        IO.append_jsonl_fsync(paths.requests, rec)       # as intake_poll mirrors it
    return rec


def _sealed(paths):
    """Journal lines that are sealed while their span is OPEN (true verdict or skipped_draws)."""
    out = []
    for ln in Path(paths.journal).read_bytes().splitlines():
        o = json.loads(ln)
        if o.get("type") == "TRY_ENDED" and o.get("slice_state") == "OPEN" and \
                ("skipped_draws" in o or o.get("verdict") != o.get("published", "WITHHELD")):
            out.append(ln)
    return out


def _leaks(inc, sealed):
    """Staged copies (read now, as the staging loop would) that hold a sealed line or its hash."""
    shas = {hashlib.sha256(x).hexdigest().encode() for x in sealed}
    bad = []
    for src, dest in inc:
        try:
            b = Path(src).read_bytes()
        except OSError:
            continue
        if any(x in b for x in sealed) or any(h in b for h in shas) or b"skipped_draws" in b:
            bad.append(dest)
    return sorted(bad)


def _race(scen, live_home, patch):
    """Clean journal (one REQUEST_SEEN) -> block enumerates -> a normal try ends ERROR with the
    span OPEN (TRY_ENDED appended by the gate) -> staged copies read."""
    s, _ = B._skip_case(scen, "error")
    _request_seen(s.paths, "r_before")
    home = live_home(s, "race")
    assert not _sealed(s.paths)
    inc, exc = _run_block(home, patch)
    dests = {d for _, d in inc}
    assert set(SNAP_FILES) <= dests, dests            # uncut branch: all three eligible
    s.run()                                           # the append in the gap
    sealed = _sealed(s.paths)
    assert sealed, "the race did not produce a sealed OPEN TRY_ENDED line"
    return inc, exc, sealed


def test_R_before_v4_append_in_the_gap_leaks(scen, live_home):
    """Evidence of Beta's finding on v4: the saved journal, head and mirror read the live files."""
    inc, _, sealed = _race(scen, live_home, V4)
    bad = _leaks(inc, sealed)
    assert "gate_state/journal.jsonl" in bad and "gate_state/journal.head.json" in bad, bad


def test_R_after_v5_append_in_the_gap_does_not_leak(scen, live_home):
    """v5: journal, head and mirror come from the locked snapshot; the append after it is in no
    staged file (journal, head, requests or any other). Kills: queueing the live paths again."""
    inc, _, sealed = _race(scen, live_home, V5)
    assert _leaks(inc, sealed) == []
    by = {d: Path(src) for src, d in inc}
    for d in SNAP_FILES:
        assert "gate_snapshot" in str(by[d]), (d, by[d])
    saved = by["gate_state/journal.jsonl"].read_bytes().splitlines()
    assert [json.loads(x)["type"] for x in saved] == ["REQUEST_SEEN"]
    head = json.loads(by["gate_state/journal.head.json"].read_text())
    assert json.dumps(head).find(hashlib.sha256(saved[-1]).hexdigest()) >= 0, head


def test_R_v5_snapshot_waits_for_the_gate_journal_lock(scen, live_home):
    """While the gate holds its journal lock the block does not read; a sealed TRY_ENDED appended
    under that lock is then seen whole (journal cut, head withheld), never journal-old/head-new.
    Kills: taking the snapshot without the lock."""
    s, _ = B._skip_case(scen, "error")
    _request_seen(s.paths, "r_before")
    home = live_home(s, "lock")
    held, release, res = threading.Event(), threading.Event(), {}

    def gate():
        with IO.journal_lock(s.paths, timeout_s=5):
            held.set()
            release.wait(10)
            IO.journal_append(s.paths, {"type": "TRY_ENDED", "slice": "x", "try_index": 0,
                                        "verdict": "ERROR", "published": "WITHHELD",
                                        "slice_state": "OPEN", "span": [1, 2], "skipped_draws": 1})

    def backup():
        res["out"] = _run_block(home, V5)
        res["t"] = time.monotonic()

    tg = threading.Thread(target=gate)
    tg.start()
    assert held.wait(10)
    tb = threading.Thread(target=backup)
    tb.start()
    time.sleep(0.6)
    assert "out" not in res, "the block read the journal while the gate held its lock"
    t_release = time.monotonic()
    release.set()
    tg.join(10)
    tb.join(20)
    assert res["t"] >= t_release
    inc, exc = res["out"]
    by = {d: Path(src) for src, d in inc}
    assert "gate_state/journal.head.json" not in by
    saved = by["gate_state/journal.jsonl"].read_bytes()
    assert b"TRY_ENDED" not in saved and _leaks(inc, _sealed(s.paths)) == []


def test_R_v5_lock_not_got_withholds_journal_head_and_mirror(scen, live_home, monkeypatch):
    """Lock busy past GATE_LOCK_WAIT: journal, head, requests not saved; one lock line; another
    gate file that names a journal line's hash is withheld. Kills: saving live files on timeout."""
    s, _ = B._skip_case(scen, "clean")
    _request_seen(s.paths, "r1")
    live = Path(s.paths.journal).read_bytes().splitlines()
    (Path(s.paths.root) / "notes.json").write_text(json.dumps(
        {"h": hashlib.sha256(live[-1]).hexdigest()}))
    home = live_home(s, "busy")
    monkeypatch.setenv("TFM_SB_GATE_LOCK_WAIT", "0.3")
    with IO.journal_lock(s.paths, timeout_s=5):
        inc, exc = _run_block(home, V5)
    dests = {d for _, d in inc}
    assert not (set(SNAP_FILES) & dests), dests
    assert not [d for d in dests if d.startswith("gate_state/journal.head")], dests
    assert "gate_state/notes.json" not in dests
    assert any("journal lock was not got in time" in x[2] for x in exc), exc


def test_C_R_v5_no_race_saves_journal_head_and_mirror_unchanged(scen, live_home):
    """Control: no append after the snapshot; the saved bytes equal the live files."""
    s, _ = B._skip_case(scen, "clean")
    _request_seen(s.paths, "r1")
    inc, exc = _run_block(live_home(s, "ctl"), V5)
    by = {d: Path(src) for src, d in inc}
    root = Path(s.paths.root)
    for d in SNAP_FILES:
        assert by[d].read_bytes() == (root / d.split("/", 1)[1]).read_bytes(), d
    assert not [x for x in exc if "s109w" in x[2]], exc
