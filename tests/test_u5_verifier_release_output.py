import subprocess
import sys
from pathlib import Path

from scripts import verify_dataset_publication as verifier


SCRIPT = Path(verifier.__file__).resolve()


def test_missing_manifest_public_rows(tmp_path, capsys):
    path = tmp_path / "private-marker"
    state, report = verifier.verify(path, path, quiet=True, release_safe=True)
    assert state == "UNAVAILABLE"
    assert "private-marker" not in repr(report.rows)
    assert capsys.readouterr().out == ""


def test_governed_parser_does_not_echo_bad_arguments():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--release-safe", "--private-marker"],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert result.stderr == "INVALID VERIFIER ARGUMENTS\n"


def test_staged_label_matches_shared_helper():
    from utils.staged_label import staged_label

    name = "daily3-20990101T123456000000Z-0123456789ab"
    assert verifier._staged_label(name) == staged_label(name)


def test_short_forms_keep_the_old_parser(tmp_path, capsys):
    import pytest

    for flag in ("--p", "--r"):
        with pytest.raises(SystemExit) as exc:
            verifier.main([flag, str(tmp_path / "synthetic-file")])
        assert exc.value.code == 2
        out, err = capsys.readouterr()
        assert out == ""
        assert f"unrecognized arguments: {flag} " in err
        assert "--release-safe" not in err
        assert "--predecessor" not in err


def test_public_banner_withholds_paths(tmp_path, capsys):
    path = tmp_path / "private-marker"
    state, _ = verifier.verify(path, path, release_safe=True)
    assert state == "UNAVAILABLE"
    out, err = capsys.readouterr()
    assert out.startswith(
        "Phase 6-P0 dataset publication verifier (read-only)\n"
        "  inputs: manifest and compatibility alias\n"
        "  RELEASE STATUS UNAVAILABLE\n"
    )
    assert "private-marker" not in out + err


def test_public_refuses_invalid_filename_before_opening(tmp_path, monkeypatch):
    import json

    from tests.test_u5_verifier_chain import make_publication

    pointer, current, _ = make_publication(tmp_path, "append")
    data = json.loads(pointer.read_text())
    outside_grammar = tmp_path / "private-version.json"
    current.rename(outside_grammar)
    data.update(filename=outside_grammar.name, version_id=outside_grammar.stem)
    pointer.write_text(json.dumps(data))

    read = verifier._read_snapshot

    def snapshot(path, **kwargs):
        assert Path(path) != outside_grammar
        return read(path, **kwargs)

    monkeypatch.setattr(verifier, "_read_snapshot", snapshot)
    state, _ = verifier.verify(pointer, outside_grammar, quiet=True, release_safe=True)
    assert state == "FAIL"
