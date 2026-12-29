"""s950a, items 52/53 switched on: `make_loop_workspace.py create --real` supplies the real stream's folder with the
clone's watcher_policies.json (grade_draw_time) and configs/scraper_6p2.json (the draw times), which Chapter 13 reads
there. Made-up repository and stream in the test's temporary folder (test_loop_real_mode.Real); nothing real is
opened. Nothing here measures hit rate."""
import hashlib
import os
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_loop_real_mode import MW, REPO, Real, sr, no_network          # noqa: E402,F401

FILES = ("watcher_policies.json", sr.SCRAPER_CONFIG_REL)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tree(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(Path(root).rglob("*")) if p.is_file()}


def create(real, ws=None, *more):
    return MW.main(["create", "--real", "--source", str(real.source), "--workspace", str(ws or real.ws), *more])


@pytest.fixture
def real(tmp_path, monkeypatch):
    return Real(tmp_path, monkeypatch)


def test_a_separate_stream_folder_gets_both_files_by_their_sums(real):
    (real.root / sr.SCRAPER_CONFIG_REL).unlink()            # the folder has neither file
    assert not (real.root / "watcher_policies.json").exists()
    assert create(real) == 0
    for rel in FILES:
        assert sha(real.root / rel) == sha(real.ws / rel) == sha(REPO / rel), rel
    assert not [p for p in real.root.rglob("*.part")]
    assert real.marker()["mode"] == "real"


def test_the_same_bytes_there_are_left_as_they_are(real):
    for rel in FILES:
        (real.root / rel).write_bytes((REPO / rel).read_bytes())
    before = {rel: os.lstat(real.root / rel) for rel in FILES}
    assert create(real) == 0
    for rel in FILES:
        after = os.lstat(real.root / rel)
        assert (after.st_ino, after.st_mtime_ns) == (before[rel].st_ino, before[rel].st_mtime_ns), rel


@pytest.mark.parametrize("rel", FILES)
def test_other_bytes_there_refuse_by_name_and_nothing_is_overwritten(real, capsys, rel):
    (real.root / rel).write_bytes(b'{"grade_draw_time": {"mode": "off"}}')
    before = tree(real.root)
    assert create(real) == 2
    err = capsys.readouterr()
    assert "STREAM_SETTINGS_DIFFER" in err.out + err.err and str(real.root / rel) in err.out + err.err
    assert tree(real.root) == before and not real.ws.exists()


@pytest.mark.parametrize("what", ["file", "folder"])
def test_an_unreadable_file_or_folder_there_refuses_by_name(real, capsys, what):
    path = real.root / ("watcher_policies.json" if what == "file" else "configs")
    if what == "file":
        path.write_bytes((REPO / "watcher_policies.json").read_bytes())
    os.chmod(path, 0)
    try:
        assert create(real) == 2
    finally:
        os.chmod(path, 0o755 if what == "folder" else 0o644)
    err = capsys.readouterr()
    assert "STREAM_SETTINGS_UNREADABLE" in err.out + err.err and str(path) in err.out + err.err
    assert not (real.root / "watcher_policies.json").exists() or what == "file"
    assert not real.ws.exists()


def test_a_create_that_fails_behind_the_copy_leaves_whole_files_and_a_second_create_goes_on(real, monkeypatch):
    real_write = MW.write_json_atomic

    def boom(*a, **k):
        raise OSError("made-up disk fault behind the copy")
    monkeypatch.setattr(MW, "write_json_atomic", boom)
    with pytest.raises(OSError):
        create(real)
    for rel in FILES:                                        # what stays: the two files, whole, the clone's bytes
        assert sha(real.root / rel) == sha(REPO / rel), rel
    assert not [p for p in real.root.rglob("*.part")]
    monkeypatch.setattr(MW, "write_json_atomic", real_write)
    assert create(real, real.tmp / "ws2") == 0


def test_the_stream_in_the_source_checkout_itself_gets_nothing(real):
    """The folder is the source (os.path.samefile, here by another spelling): nothing is copied, nothing read there."""
    assert MW.stream_settings(str(real.source), str(real.source) + "/.", str(real.source)) == []
    assert MW.stream_settings(str(real.source), str(real.root), str(real.source)) == [
        (str(real.root / "watcher_policies.json"), (real.source / "watcher_policies.json").read_bytes())]


def test_the_source_checkout_is_left_alone_even_when_its_files_differ_from_the_clone(real, tmp_path):
    """s961a: a stream in the source checkout is never compared with the clone (its files may be edited in place)."""
    clone = tmp_path / "clone"
    (clone / "configs").mkdir(parents=True)
    for rel in FILES:
        (clone / rel).write_bytes(b'{"made-up": "other bytes"}')
    assert MW.stream_settings(str(clone), str(real.source), str(real.source)) == []


def test_replay_creates_nothing_in_the_stream_folder(real):
    before = tree(real.root)
    assert MW.main(["create", "--source", str(real.source), "--workspace", str(real.ws)]) == 0
    assert tree(real.root) == before


def test_a_link_in_place_of_configs_refuses_by_name_and_the_folder_it_points_to_stays_empty(real, capsys):
    """s968a (SEAL-ON R1 Q2): item 6's _isolated_file asks each file's place before it is compared or written."""
    import shutil
    shutil.rmtree(real.root / "configs")
    sibling = real.root.parent / "configs_elsewhere_s968a"
    sibling.mkdir()
    (real.root / "configs").symlink_to(sibling, target_is_directory=True)
    assert create(real) == 2
    err = capsys.readouterr()
    assert "STREAM_ISOLATION" in err.out + err.err and str(real.root / sr.SCRAPER_CONFIG_REL) in err.out + err.err
    assert list(sibling.iterdir()) == [] and not (real.root / "watcher_policies.json").exists()
    assert not real.ws.exists()


@pytest.mark.parametrize("there", ["absent", "same bytes"])
def test_the_marker_names_both_files_by_path_and_sum(real, there):
    """s968a (SEAL-ON R1 Finding 2): beside "real" and "stream", copied or not."""
    if there == "same bytes":
        for rel in FILES:
            (real.root / rel).write_bytes((REPO / rel).read_bytes())
    assert create(real) == 0
    assert real.marker()["stream_settings"] == [{"path": str(real.root / rel), "sha256": sha(REPO / rel)}
                                                for rel in (sr.SCRAPER_CONFIG_REL, "watcher_policies.json")]


def test_the_source_checkout_is_recorded_as_it_stands_and_left_alone(real, tmp_path):
    """s968a (SEAL-ON R1 Finding 2): the source checkout's own two files by their sums; absent: None; nothing written."""
    clone = tmp_path / "clone_s968a"
    (clone / "configs").mkdir(parents=True)
    for rel in FILES:
        (clone / rel).write_bytes(b'{"made-up": "other bytes"}')
    (real.source / "watcher_policies.json").unlink()
    before = tree(real.source)
    record = []
    assert MW.stream_settings(str(clone), str(real.source), str(real.source), record) == []
    assert record == [{"path": str(real.source / sr.SCRAPER_CONFIG_REL), "sha256": sha(REPO / sr.SCRAPER_CONFIG_REL)},
                      {"path": str(real.source / "watcher_policies.json"), "sha256": None}]
    assert tree(real.source) == before


def test_a_link_in_place_of_the_policy_file_refuses_by_name(real, capsys):
    """s969a: the check stands for each of the two files, not for the first alone."""
    elsewhere = real.root.parent / "policy_elsewhere_s969a.json"
    elsewhere.write_bytes((REPO / "watcher_policies.json").read_bytes())
    (real.root / "watcher_policies.json").symlink_to(elsewhere)
    assert create(real) == 2
    err = capsys.readouterr()
    assert "STREAM_ISOLATION" in err.out + err.err and str(real.root / "watcher_policies.json") in err.out + err.err
    assert not real.ws.exists()


def test_a_second_name_left_by_a_cut_write_does_not_stop_the_next_create(real, monkeypatch):
    """s969a: one I/O error on the unlink of the .part (or a stop between link and unlink) leaves the whole file with
    two names; the next create compares its bytes and goes on."""
    import errno
    (real.root / sr.SCRAPER_CONFIG_REL).unlink()
    real_unlink, hit = os.unlink, []

    def unlink(p, *a, **k):
        if not hit and str(p).endswith(".part"):
            hit.append(p)
            raise OSError(errno.EIO, "made-up I/O error")
        return real_unlink(p, *a, **k)
    monkeypatch.setattr(os, "unlink", unlink)
    assert create(real) == 2 and hit
    monkeypatch.setattr(os, "unlink", real_unlink)
    assert os.lstat(real.root / sr.SCRAPER_CONFIG_REL).st_nlink == 2
    assert create(real, real.tmp / "ws2") == 0
    assert sha(real.root / sr.SCRAPER_CONFIG_REL) == sha(REPO / sr.SCRAPER_CONFIG_REL)


def _one_eio(monkeypatch, path):
    """s984a: the first os.lstat or os.stat of `path` fails once with EIO (a passing read fault); then healthy again."""
    import errno
    hit, real_lstat, real_stat = [], os.lstat, os.stat

    def wrap(real_call):
        def call(p, *a, **k):
            if not hit and os.fspath(p) == path:
                hit.append(p)
                raise OSError(errno.EIO, "made-up passing I/O error", path)
            return real_call(p, *a, **k)
        return call
    monkeypatch.setattr(os, "lstat", wrap(real_lstat))
    monkeypatch.setattr(os, "stat", wrap(real_stat))
    return hit


@pytest.mark.parametrize("row", ["policy there", "schedule there", "folder look, policy missing",
                                 "folder look, policy one newline more"])
def test_one_failed_look_in_the_source_checkout_refuses_and_a_healthy_retry_is_right(real, tmp_path, monkeypatch,
                                                                                     row):
    """s984a (SEAL-ON R2 Q3, Beta's four rows): a failed look is not an absence. One EIO at the look of a settings
    file or of the source folder reaches STREAM_SETTINGS_UNREADABLE (no null sum, nothing to copy, no DIFFER); the
    healthy retry then gives the right record and copies nothing."""
    clone = tmp_path / "clone_s984a"                           # the clone carries the intact files, as a clean checkout
    (clone / "configs").mkdir(parents=True)
    for rel in FILES:
        (clone / rel).write_bytes((REPO / rel).read_bytes())
    pol = real.source / "watcher_policies.json"
    if row == "folder look, policy missing":
        pol.unlink()
    elif row == "folder look, policy one newline more":
        pol.write_bytes(pol.read_bytes() + b"\n")
    target = {"policy there": pol, "schedule there": real.source / sr.SCRAPER_CONFIG_REL}.get(row, real.source)
    before = tree(real.source)
    hit = _one_eio(monkeypatch, str(target))
    with pytest.raises(MW.Refused, match="STREAM_SETTINGS_UNREADABLE"):
        MW.stream_settings(str(clone), str(real.source), str(real.source), [])
    assert hit and tree(real.source) == before
    record = []                                                # the healthy retry
    assert MW.stream_settings(str(clone), str(real.source), str(real.source), record) == []
    assert record == [{"path": str(p), "sha256": sha(p) if p.exists() else None}
                      for p in (real.source / sr.SCRAPER_CONFIG_REL, pol)]
    assert record[1]["sha256"] is None if row == "folder look, policy missing" else record[1]["sha256"]
