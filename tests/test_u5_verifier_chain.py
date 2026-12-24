import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import verify_dataset_publication as verifier


def make_publication(tmp_path, variant):
    def version(stamp, data):
        digest = hashlib.sha256(data).hexdigest()
        path = tmp_path / f"daily3-20990101T{stamp}Z-{digest[:12]}.json"
        path.write_bytes(data)
        return path, digest

    first = {"date": "2099-01-01", "session": "midday", "draw": 723}
    second = {"date": "2099-01-02", "session": "midday", "draw": 548}
    prior_data = json.dumps([first]).encode()
    if variant == "duplicate":
        prior_data = prior_data.replace(b'"draw": 723', b'"draw": 999, "draw": 723')
    if variant == "bool":
        first["draw"] = 1
        prior_data = json.dumps([dict(first, draw=True)]).encode()
    if variant == "equal":
        prior_data += b" "
    stamp = {"later": "090000000000", "equal-stamp": "020000000000"}
    prior, pred = version(stamp.get(variant, "010000000000"), prior_data)
    if variant == "digest-collision":
        pred = pred[:12] + ("0" if pred[12] != "0" else "1") + pred[13:]
    rows = [first, second]
    if variant == "altered":
        rows[0] = dict(first, draw=721)
    if variant == "equal":
        rows = [first]
    if variant == "order":
        rows = [first, dict(second, date="2098-12-31")]
    current_data = json.dumps(rows).encode()
    if variant == "current-duplicate":
        current_data = current_data.replace(b'"draw": 723', b'"draw": 999, "draw": 723')
    current, digest = version("020000000000", current_data)
    if variant == "self":
        pred = digest
        prior = tmp_path / "missing-self"
    if variant == "wrong-name":
        prior = prior.rename(tmp_path / "wrong-name.json")
    if variant == "link":
        target = prior.rename(tmp_path / "link-target")
        prior.symlink_to(target)
    pointer = tmp_path / "synthetic-pointer"
    pointer.write_text(json.dumps(dict(
        manifest_schema_version=1, version_id=current.stem, filename=current.name,
        sha256=digest, size_bytes=current.stat().st_size, record_count=len(rows),
        first_draw={k: rows[0][k] for k in ("date", "session")},
        last_draw={k: rows[-1][k] for k in ("date", "session")},
        published_utc="2099-01-02T02:00:00Z",
        dataset_lineage_id="daily3-combined-L001", notes={},
        predecessor_sha256=None if variant == "root" else pred,
    )))
    if variant == "missing":
        prior.unlink()
    if variant == "corrupt":
        prior.write_text("[]")
    return pointer, current, prior


@pytest.mark.parametrize(("variant", "state"), [
    ("append", "PASS"), ("altered", "FAIL"), ("equal", "FAIL"),
    ("self", "FAIL"), ("missing", "UNAVAILABLE"), ("corrupt", "FAIL"),
    ("root", "UNAVAILABLE"), ("link", "UNAVAILABLE"),
    ("duplicate", "FAIL"), ("later", "FAIL"), ("bool", "FAIL"),
    ("order", "FAIL"), ("wrong-name", "FAIL"), ("digest-collision", "FAIL"),
    ("current-duplicate", "FAIL"), ("equal-stamp", "PASS"),
])
def test_direct_edge(tmp_path, variant, state):
    pointer, current, prior = make_publication(tmp_path, variant)
    verdict, report = verifier.verify(pointer, current, quiet=True, predecessor_path=prior)
    assert verdict == state
    assert report.rows[-1][0] == "P6"
    assert current.name not in repr(report.rows)


def test_public_mode_labels_only_consistent_version(tmp_path):
    pointer, current, _ = make_publication(tmp_path, "append")
    verdict, report = verifier.verify(pointer, current, quiet=True, release_safe=True)
    assert verdict == "UNAVAILABLE"
    assert "staged-20990101T020000000000Z" in repr(report.rows)
    assert current.stem not in repr(report.rows)
    current.write_text("[]")
    verdict, report = verifier.verify(pointer, current, quiet=True, release_safe=True)
    assert verdict == "FAIL"
    assert "staged-20990101T020000000000Z" not in repr(report.rows)


def test_public_mode_fails_on_alias_mismatch(tmp_path):
    pointer, _, _ = make_publication(tmp_path, "append")
    alias = tmp_path / "synthetic-alias"
    alias.write_text("[]")
    verdict, report = verifier.verify(pointer, alias, quiet=True, release_safe=True)
    assert verdict == "FAIL"
    assert any(row[0] == "A1" for row in report.failed)


@pytest.mark.parametrize("key", ["notes", "predecessor_sha256", "dataset_lineage_id"])
def test_predecessor_rejects_duplicate_manifest_key(tmp_path, key):
    pointer, current, prior = make_publication(tmp_path, "append")
    pointer.write_text('{"' + key + '": "private-marker", ' + pointer.read_text()[1:])
    assert verifier.verify(pointer, current, quiet=True, predecessor_path=prior)[0] == "FAIL"


@pytest.mark.parametrize("key", ["first_draw", "last_draw"])
def test_predecessor_requires_manifest_endpoints(tmp_path, key):
    pointer, current, prior = make_publication(tmp_path, "append")
    manifest = json.loads(pointer.read_text())
    manifest[key]["extra"] = "private-marker"
    pointer.write_text(json.dumps(manifest))
    assert verifier.verify(pointer, current, quiet=True, predecessor_path=prior)[0] == "FAIL"


@pytest.mark.parametrize("linked", ["manifest", "alias"])
def test_predecessor_accepts_compatibility_links(tmp_path, linked):
    pointer, current, prior = make_publication(tmp_path, "append")
    link = tmp_path / "synthetic-link"
    link.symlink_to(pointer if linked == "manifest" else current)
    assert verifier.verify(link if linked == "manifest" else pointer,
                           link if linked == "alias" else current,
                           quiet=True, predecessor_path=prior)[0] == "PASS"


def test_unavailable_predecessor_line(tmp_path, capsys):
    pointer, current, prior = make_publication(tmp_path, "missing")
    assert verifier.main(["--manifest", str(pointer), "--alias", str(current),
                          "--predecessor", str(prior)]) == 2
    out = capsys.readouterr().out
    assert "P6] UNAVAILABLE" in out
    assert "P6] FAIL" not in out


def test_predecessor_distinguishes_practice_lineage(tmp_path):
    pointer, current, prior = make_publication(tmp_path, "append")
    manifest = json.loads(pointer.read_text())
    manifest["dataset_lineage_id"] = "practice-lg07-L001"
    pointer.write_text(json.dumps(manifest))
    verdict, report = verifier.verify(pointer, current, quiet=True, predecessor_path=prior)
    assert verdict == "UNAVAILABLE"
    assert "PRACTICE CHAIN UNAVAILABLE" in report.rows[-1][-1]


def test_predecessor_fifo_returns_promptly(tmp_path):
    pointer, current, prior = make_publication(tmp_path, "missing")
    os.mkfifo(prior)
    result = subprocess.run(
        [sys.executable, str(Path(verifier.__file__).resolve()), "--manifest", str(pointer),
         "--alias", str(current), "--predecessor", str(prior)],
        cwd=tmp_path, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 2
    assert "PREDECESSOR EVIDENCE UNAVAILABLE" in result.stdout
    assert result.stderr == ""


def test_predecessor_snapshot_refuses_nonregular_file(tmp_path, monkeypatch):
    path = tmp_path / "synthetic-version"
    path.write_bytes(b"[]")
    monkeypatch.setattr(verifier.os, "fstat", lambda fd: SimpleNamespace(st_mode=stat.S_IFIFO))
    with pytest.raises(verifier._BoundaryError):
        verifier._read_snapshot(path)


def test_predecessor_attached_value_uses_private_parser(tmp_path, capsys):
    pointer, current, prior = make_publication(tmp_path, "append")
    with pytest.raises(SystemExit) as exc:
        verifier.main(["--manifest", str(pointer), "--alias", str(current),
                       f"--predecessor={prior}", "--private-marker"])
    assert exc.value.code == 2
    assert capsys.readouterr() == ("", "INVALID VERIFIER ARGUMENTS\n")
