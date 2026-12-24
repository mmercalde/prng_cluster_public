"""Synthetic tests for U3's admission boundary."""
import builtins
import hashlib
import io
import json
import os
import socket
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from scripts import stage_release as sr


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network call")

    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def call_writer(tmp_path, monkeypatch):
    def checked(opener):
        def open_fixture(path, *args, **kwargs):
            if not isinstance(path, int):
                target = Path(os.fsdecode(path)).resolve()
                if tmp_path not in target.parents:
                    pytest.fail(f"stream open outside fixture: {target}")
            return opener(path, *args, **kwargs)
        return open_fixture

    def call(argv, **kwargs):
        with monkeypatch.context() as patch:
            for module in (builtins, io, os):
                patch.setattr(module, "open", checked(module.open))
            return sr.main(argv, **kwargs)
    return call


def args(root, *mode):
    return ["--root", str(root), "--stream-id", "test", *mode]


def pointer(root, lineage):
    rows = [{"date": "2026-01-01", "session": "midday", "draw": 137}]
    body = json.dumps(rows).encode("ascii")
    digest = hashlib.sha256(body).hexdigest()
    name = f"daily3-20260102T000000000000Z-{digest[:12]}"
    (root / (name + ".json")).write_bytes(body)
    manifest = {
        "manifest_schema_version": 1, "version_id": name, "filename": name + ".json",
        "sha256": digest, "size_bytes": len(body), "record_count": 1,
        "first_draw": {"date": rows[0]["date"], "session": rows[0]["session"]},
        "last_draw": {"date": rows[0]["date"], "session": rows[0]["session"]},
        "published_utc": "2026-01-02T00:00:00.000000Z", "dataset_lineage_id": lineage,
        "predecessor_sha256": None, "notes": {},
    }
    (root / sr.POINTER_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="ascii")
    return name, digest


@pytest.mark.parametrize("mode", ["--stage", "--release", "--dry-run"])
def test_explicit_real_defaults_to_refusal(tmp_path, monkeypatch, capsys, mode):
    def forbidden(*a, **kw):
        pytest.fail("disabled real invocation entered stream I/O")

    monkeypatch.setattr(sr, "stream_paths", forbidden)
    monkeypatch.setattr(sr.PC, "file_lock", forbidden)
    monkeypatch.setattr(sr.PC, "outcome_known_intake", forbidden)
    assert sr.main(args(tmp_path, "--real", mode)) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == "REFUSED: REAL_DISABLED\n"


def test_practice_refuses_real_lineage_before_target_read(tmp_path, monkeypatch):
    pointer(tmp_path, "daily3-combined-L001")

    def forbidden(*a, **kw):
        pytest.fail("followed a cross-mode manifest target")

    monkeypatch.setattr("miner.dataset_authority._open_named_version", forbidden)
    with pytest.raises(sr.Refused, match="lineage"):
        sr.read_pointer(tmp_path / sr.POINTER_MANIFEST_NAME, "test")


def test_bound_real_status_hides_identity_and_writes_nothing(tmp_path, capsys, call_writer):
    name, digest = pointer(tmp_path, "daily3-combined-L001")
    binding = sr.RealStreamBinding.for_root(
        tmp_path, stream_id="test",
        lineage="daily3-combined-L001", root_digests=frozenset({digest}),
    )
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert call_writer(args(tmp_path, "--real"), real_binding=binding) == sr.EXIT_OK
    out, err = capsys.readouterr()
    assert out == "[dry-run] verified current; no candidate\n"
    assert not err
    assert name not in out and digest not in out
    assert call_writer(args(tmp_path, "--real", "--stage", "--source", "fetch:synthetic"),
                       real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == "REFUSED: REAL_WRITES_DISABLED\n"
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_real_status_pending_and_bad_manifest(tmp_path, capsys, call_writer):
    name, digest = pointer(tmp_path, "daily3-combined-L001")
    current = tmp_path / sr.POINTER_MANIFEST_NAME
    manifest = json.loads(current.read_text(encoding="ascii"))
    binding = sr.RealStreamBinding.for_root(
        tmp_path, stream_id="test",
        lineage="daily3-combined-L001", root_digests=frozenset({digest}),
    )
    rows = json.loads((tmp_path / manifest["filename"]).read_bytes())
    rows.extend(day("2026-01-02"))
    body = json.dumps(rows).encode("ascii")
    candidate_digest = hashlib.sha256(body).hexdigest()
    candidate_name = f"daily3-20260103T000000000000Z-{candidate_digest[:12]}"
    filename = candidate_name + ".json"
    (tmp_path / filename).write_bytes(body)
    manifest.update(version_id=candidate_name, filename=filename, sha256=candidate_digest,
                    size_bytes=len(body), record_count=3, predecessor_sha256=digest,
                    last_draw={"date": "2026-01-02", "session": "midday"},
                    published_utc="2026-01-03T00:00:00.000000Z")
    candidate = tmp_path / sr.CANDIDATE_POINTER_NAME
    candidate.write_text(json.dumps(manifest), encoding="ascii")
    argv = args(tmp_path, "--real")
    assert call_writer(argv, real_binding=binding) == sr.EXIT_OK
    assert capsys.readouterr() == ("[dry-run] staged-20260103T000000000000Z pending\n", "")

    candidate.write_text(f"CANARY {name} {candidate_name} {candidate_digest} 986", encoding="ascii")
    assert call_writer(argv, real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr() == ("", "REFUSED: REAL_STATUS_INVALID\n")


def day(date):
    return [{"date": date, "session": session, "draw": value}
            for session, value in (("evening", 986), ("midday", 137))]


def publish(root, rows, *, candidate=False, stamp="20260102", predecessor=None, **overrides):
    root.mkdir(parents=True, exist_ok=True)
    body = json.dumps(rows).encode("ascii")
    digest = hashlib.sha256(body).hexdigest()
    version = f"daily3-{stamp}T000000000000Z-{digest[:12]}"
    (root / (version + ".json")).write_bytes(body)
    endpoints = [{key: row[key] for key in ("date", "session")} for row in (rows[0], rows[-1])]
    manifest = {
        "manifest_schema_version": 1, "version_id": version, "filename": version + ".json",
        "sha256": digest, "size_bytes": len(body), "record_count": len(rows),
        "first_draw": endpoints[0], "last_draw": endpoints[1], "notes": {},
        "published_utc": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}T00:00:00Z",
        "dataset_lineage_id": "daily3-combined-L001", "predecessor_sha256": predecessor,
    }
    manifest.update(overrides)
    if candidate is not None:
        name = sr.CANDIDATE_POINTER_NAME if candidate else sr.POINTER_MANIFEST_NAME
        (root / name).write_text(json.dumps(manifest), encoding="ascii")
    return manifest


@pytest.fixture
def streams(tmp_path):
    real, practice = tmp_path / "real", tmp_path / "practice"
    rows = day("2026-01-01")
    current = publish(real, rows)
    publish(practice, rows, dataset_lineage_id="practice-test-L001")
    binding = sr.RealStreamBinding.for_root(
        real, stream_id="test",
        lineage="daily3-combined-L001", root_digests={current["sha256"]},
    )
    return real, practice, rows, current, binding


@pytest.mark.parametrize("change", ["release", "root", "stream", "inode", "parent_link"])
def test_binding_admission(tmp_path, streams, capsys, change):
    real, practice, _, _, binding = streams
    argv = args(real, "--real")
    code = "STREAM_ISOLATION"
    if change == "release":
        argv.append("--release")
        code = "REAL_WRITES_DISABLED"
    elif change == "root":
        argv = args(practice, "--real")
        code = "REAL_BINDING_MISMATCH"
    elif change == "stream":
        argv[3] = "other"
        code = "REAL_BINDING_MISMATCH"
    elif change == "inode":
        moved = real.rename(tmp_path / "moved")
        real.mkdir()
        for file in moved.iterdir():
            (real / file.name).write_bytes(file.read_bytes())
    else:
        parent = tmp_path / "parent"
        parent.mkdir()
        real = real.rename(parent / "real")
        binding = sr.RealStreamBinding.for_root(
            real, stream_id="test", lineage=binding.lineage,
            root_digests=binding.root_digests,
        )
        parent.rename(tmp_path / "moved")
        parent.symlink_to(tmp_path / "moved", target_is_directory=True)
        argv = args(real, "--real")
    assert sr.main(argv, real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == f"REFUSED: {code}\n"


@pytest.mark.parametrize("fields", [
    {"root_digests": frozenset()}, {"lineage": "practice-test-L001"},
    {"stream_id": "invalid!"}, {"root_identity": (-1, -1)}, {"root": Path(".")},
])
def test_constructor_checks_binding(streams, fields):
    with pytest.raises(sr.Refused, match="REAL_BINDING_INVALID"):
        replace(streams[-1], **fields)


@pytest.mark.parametrize(("fault", "code"), [
    ("lineage", "REAL_LINEAGE"), ("name", "NOT_A_VERSION_NAME"),
    ("no_predecessor", "REAL_LINEAGE_UNPROVEN"), ("prefix", "REAL_LINEAGE_UNPROVEN"),
    ("records", "REAL_STATUS_INVALID"), ("order", "REAL_STATUS_INVALID"),
    ("endpoints", "REAL_STATUS_INVALID"), ("other_predecessor", "REAL_LINEAGE_UNPROVEN"),
    ("duplicate", "REAL_STATUS_INVALID"), ("lookalike", "REAL_STATUS_INVALID"),
    ("early", "REAL_STATUS_INVALID"),
])
def test_bound_candidate_validation(streams, capsys, fault, code):
    real, _, rows, current, binding = streams
    extra = day("2026-01-02")
    pred = current["sha256"]
    options = {}
    if fault == "lineage":
        options["dataset_lineage_id"] = "daily3-combined-L002"
    elif fault == "no_predecessor":
        publish(real, rows, predecessor="f" * 64)
    elif fault == "prefix":
        rows[0]["draw"] += 1
    elif fault == "records":
        extra[0]["draw"] = True
    elif fault == "order":
        extra.reverse()
    elif fault == "endpoints":
        options["last_draw"] = {"date": "2026-01-02", "session": "evening"}
    elif fault == "other_predecessor":
        alternate = [dict(row, draw=42) for row in rows]
        prior = publish(real, alternate, stamp="20260101", candidate=None)
        rows, pred = alternate, prior["sha256"]
    elif fault == "early":
        options["published_utc"] = "2026-01-01T23:59:59.999999Z"
    cand = publish(real, rows + extra, candidate=True, stamp="20260103", predecessor=pred, **options)
    path = real / sr.CANDIDATE_POINTER_NAME
    if fault == "name":
        filename = cand["filename"].replace("2", "٢", 1)
        (real / cand["filename"]).rename(real / filename)
        cand.update(filename=filename, version_id=filename[:-5])
        path.write_text(json.dumps(cand), encoding="ascii")
    elif fault == "duplicate":
        path.write_text('{"dataset_lineage_id":"practice-test-L001",' + path.read_text()[1:])
    elif fault == "lookalike":
        path.write_text('{"datɑset_lineage_id":"practice-test-L001",' + path.read_text()[1:])
    assert sr.main(args(real, "--real"), real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr() == ("", f"REFUSED: {code}\n")


def test_disabled_cli_imports_only_stdlib(tmp_path):
    import subprocess

    script = Path(sr.__file__)
    bootstrap = """
import builtins, runpy, sys
original_import = builtins.__import__
def checked_import(name, *args, **kwargs):
    if name.split('.')[0] in {'numpy', 'utils', 'pool_contract', 'miner'}:
        raise AssertionError(name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = checked_import
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-B", "-c", bootstrap, str(script),
                             *args(tmp_path, "--real")], capture_output=True, text=True)
    assert (result.returncode, result.stdout, result.stderr) == (sr.EXIT_REFUSED, "", "REFUSED: REAL_DISABLED\n")


def test_bound_status_checks_target_after_scan(streams, monkeypatch, capsys):
    real, _, rows, current, binding = streams
    candidate = publish(real, rows + day("2026-01-02"), candidate=True, stamp="20260103",
                        predecessor=current["sha256"])
    scan = sr._check_stream_files

    def change_after_scan(*a, **kw):
        scan(*a, **kw)
        old = real / candidate["filename"]
        filename = old.name.replace("2", "٢", 1)
        old.rename(real / filename)
        candidate.update(filename=filename, version_id=filename[:-5])
        (real / sr.CANDIDATE_POINTER_NAME).write_text(json.dumps(candidate))

    monkeypatch.setattr(sr, "_check_stream_files", change_after_scan)
    assert sr.main(args(real, "--real"), real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == "REFUSED: NOT_A_VERSION_NAME\n"


def test_bound_status_checks_current_order(streams, capsys):
    real, _, rows, _, binding = streams
    current = publish(real, rows[::-1])
    binding = replace(binding, root_digests={current["sha256"]})
    assert sr.main(args(real, "--real"), real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == "REFUSED: REAL_STATUS_INVALID\n"


@pytest.mark.parametrize("additions", [
    [("2030-03-04", "midday"), ("2030-03-05", "evening"), ("2030-03-05", "midday")],
    [("2019-01-25", "evening")],
    [("2000-01-02", "evening"), ("2000-01-03", "evening")],
])
def test_round2_single_session_successors(streams, capsys, additions):
    from utils.dataset_publication import check_publication

    real, _, _, _, binding = streams
    first_date = {"2030": "2030-03-03", "2019": "2019-01-24", "2000": "2000-01-01"}
    rows = day(first_date[additions[0][0][:4]])
    current = publish(real, rows)
    binding = replace(binding, root_digests={current["sha256"]})
    extra = [{"date": date, "session": session, "draw": 17} for date, session in additions]
    publish(real, rows + extra, candidate=True, stamp="20260103", predecessor=current["sha256"])
    check_publication(real / sr.CANDIDATE_POINTER_NAME, root_digests=binding.root_digests)
    assert sr.main(args(real, "--real"), real_binding=binding) == sr.EXIT_OK
    assert capsys.readouterr().out.endswith(" pending\n")


@pytest.mark.parametrize(("current_time", "candidate_time", "code"), [
    (".500000", "", sr.EXIT_OK),
    (".500900", ".500", sr.EXIT_OK),
    (".500000", ".500000", sr.EXIT_OK),
    (".500001", ".500000", sr.EXIT_REFUSED),
])
def test_round2_timestamp_precision(streams, current_time, candidate_time, code):
    real, _, rows, current, binding = streams
    publish(real, rows, published_utc=f"2026-01-02T00:00:00{current_time}Z")
    publish(real, rows + day("2026-01-02"), candidate=True, predecessor=current["sha256"],
            published_utc=f"2026-01-02T00:00:00{candidate_time}Z")
    assert sr.main(args(real, "--real"), real_binding=binding) == code


def test_round2_release_abbreviation(tmp_path):
    assert sr.build_parser().parse_args(args(tmp_path, "--re")).release


def test_round2_binding_copies_digest_set(streams):
    real, _, _, current, _ = streams
    digests = {current["sha256"]}
    binding = sr.RealStreamBinding.for_root(
        real, stream_id="test", lineage="daily3-combined-L001", root_digests=digests)
    digests.clear()
    assert binding.root_digests == frozenset({current["sha256"]})


def test_round2_real_source_refused(streams, capsys):
    real, _, _, _, binding = streams
    assert sr.main(args(real, "--real", "--source", "vault:fixture"),
                   real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == "REFUSED: REAL_STATUS_SOURCE\n"


def test_round2_equal_candidate(streams, capsys):
    real, _, _, _, binding = streams
    (real / sr.CANDIDATE_POINTER_NAME).write_bytes((real / sr.POINTER_MANIFEST_NAME).read_bytes())
    assert sr.main(args(real, "--real"), real_binding=binding) == sr.EXIT_OK
    assert capsys.readouterr().out == "[dry-run] candidate equals current\n"
