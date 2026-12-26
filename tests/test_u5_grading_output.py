import subprocess
import sys
from pathlib import Path

import pytest

import chapter_13_diagnostics as diagnostics


@pytest.mark.parametrize("state", ["GRADED_HIT", "GRADED_MISS", "ABSTAINED"])
def test_governed_dry_run_projection(monkeypatch, capsys, state):
    def load(*args, **kwargs):
        assert kwargs["write_grades"] is False
        assert kwargs["quiet"] is True
        return [{"draw": 731}], {"raw_value": 731}, {
            "primary_arm": "synthetic",
            "grading_version_id": "daily3-20990101T020000000000Z-0123456789ab",
            "due_grade": {"state": state, "reason": "private-marker"},
        }

    monkeypatch.setattr(diagnostics, "load_sealed_grading", load)
    public = diagnostics.generate_diagnostics(
        pool_source="sealed", write_grades=False, pre_release=True,
    )
    assert public == {
        "status": "RELEASE STATUS UNAVAILABLE",
        "version": "staged-20990101T020000000000Z",
        "checked": "DATASET AND SEALED GRADING ONLY",
    }
    assert capsys.readouterr() == ("", "")


def test_governed_write_refused_before_loading(monkeypatch):
    def load(*args, **kwargs):
        pytest.fail("accessed inputs before the governed write check")

    monkeypatch.setattr(diagnostics, "load_sealed_grading", load)
    with pytest.raises(ValueError, match="GOVERNED GRADING UNAVAILABLE"):
        diagnostics.generate_diagnostics(pool_source="sealed", pre_release=True)


def test_governed_status_excludes_historical_files(tmp_path):
    old = tmp_path / "private-marker"
    old.write_text('{"draw_id": "private-marker"}')
    result = subprocess.run(
        [sys.executable, str(Path(diagnostics.__file__).resolve()),
         "--pre-release", "--status", "--output", str(old)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert result.stdout == "RELEASE STATUS UNAVAILABLE\n"
    assert result.stderr == ""


@pytest.mark.parametrize("ledger_readable", [True, False])
def test_b161_identity_in_normal_output_and_no_pre_release_writes(
    tmp_path, monkeypatch, capsys, ledger_readable,
):
    from types import SimpleNamespace

    import pool_contract as pc
    from miner import dataset_authority
    from utils import dataset_publication

    monkeypatch.chdir(tmp_path)
    frozen = SimpleNamespace(
        path=str(tmp_path / "synthetic-version.json"), sha256="a" * 64,
        version_id="daily3-20990101T020000000000Z-0123456789ab", predecessor_sha256=None,
    )
    target = {"date": "2099-01-01", "session": "midday"}
    rows = [dict(target, draw=731)]
    identity = {
        "due_record_step1_generation": {"state": "bound"},
        "due_record_sha256": "b" * 64,
        "due_record_ledger_line": 1,
        "due_record_line_sha256": "c" * 64,
    }
    grade = dict(
        target=target, state=pc.GRADED_HIT, arm_id="synthetic", first_for_key=True,
        grading_version_id=frozen.version_id, grading_dataset_sha256=frozen.sha256,
        record_sha256=identity["due_record_sha256"], ledger_line=1,
        line_sha256=identity["due_record_line_sha256"], baseline_p=0.001,
    )
    record = dict(
        pool=[731], record_sha256=identity["due_record_sha256"],
        step1_generation=identity["due_record_step1_generation"],
    )
    grades = tmp_path / "grades.jsonl"
    write_modes = []

    def grade_ledger(_ledger, grades_path, _frozen, _rows, *, write, **kwargs):
        write_modes.append(write)
        if write:
            Path(grades_path).write_text("synthetic grade\n")
        return dict(current=[grade], all=[grade], new=[grade] if write else [],
                    written=write, torn_grade_line=None)

    monkeypatch.setattr(dataset_authority, "resolve_pointer", lambda _path: frozen)
    monkeypatch.setattr(dataset_publication, "_read_frozen_records", lambda _frozen: rows)
    monkeypatch.setattr(pc, "load_rows", lambda _path: rows)
    monkeypatch.setattr(pc, "grade_sealed_ledger", grade_ledger)
    monkeypatch.setattr(pc, "read_ledger", lambda _path: iter(
        [(1, grade["line_sha256"], record, None)] if ledger_readable else []
    ))

    options = dict(pool_source="sealed", carry_step1_generation=True, pool_grades=str(grades))
    normal = diagnostics.generate_diagnostics(**options)
    assert {k: v for k, v in normal["sealed_grading"].items() if k.startswith("due_record_")} == (identity if ledger_readable else {})
    assert normal["sealed_grading"]["grades_written"] is True
    assert normal["prediction_validation"]["grade_state"] == pc.GRADED_HIT
    assert grades.read_text() == "synthetic grade\n"
    grades.unlink()
    assert ("ledger line can no longer be read" in capsys.readouterr().out) == (not ledger_readable)

    public = diagnostics.generate_diagnostics(**options, pre_release=True, write_grades=False)
    if ledger_readable:
        assert public == {"status": "RELEASE STATUS UNAVAILABLE",
                          "version": "staged-20990101T020000000000Z",
                          "checked": "DATASET AND SEALED GRADING ONLY"}
    else:
        assert public == {"status": "COUNTED LEDGER LINE UNREADABLE"}
    assert write_modes == [True, False]
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr() == ("", "")


def _main(monkeypatch, module, argv):
    monkeypatch.setattr(sys, "argv", [Path(module.__file__).name, *map(str, argv)])
    return module.main()


@pytest.mark.parametrize(("fault", "exit_code", "status", "warning"), [
    ("pointer", 99, "DATASET POINTER OR VERSION INVALID", None),
    ("version", 99, "DATASET VERSION INVALID", None),
    ("grades", 2, "INVALID GRADING DATA", None),
    ("ledger", 0, "ERROR_SEAL_DAMAGED", "ERROR_SEAL_DAMAGED"),
    ("release", 0, "RELEASE RECORD UNREADABLE", "RELEASE RECORD UNREADABLE"),
])
def test_preview_reports_damage(tmp_path, monkeypatch, capsys, fault, exit_code, status, warning):
    from tests import test_c13_audit_result_g as fixture

    monkeypatch.chdir(tmp_path)
    paths, _, _, version = fixture.stream(tmp_path)
    args = fixture.sealed_argv(paths, fixture.policies(tmp_path))[2:]
    args.append("--dry-run")
    if fault == "pointer":
        paths["pointer"].write_text('{"private-marker"')
    if fault == "version":
        paths["pointer"].with_name(version + ".json").write_text("private-marker")
    if fault == "grades":
        paths["grades"].write_text('{"private-marker"\n{}\n')
    if fault == "ledger":
        paths["ledger"].unlink()
    if fault == "release":
        paths["grades"].with_name("release_record.jsonl").write_text('{"private-marker"\n{}\n')

    before = fixture.tree_sha(tmp_path)
    assert _main(monkeypatch, diagnostics, args) == exit_code
    old = capsys.readouterr()
    if warning:
        assert warning in old.out
    result = _main(monkeypatch, diagnostics, [*args, "--pre-release"])
    output = capsys.readouterr()
    assert (result, output.out, output.err) == (exit_code, status + "\n", "")
    assert fixture.tree_sha(tmp_path) == before


@pytest.mark.parametrize(("fault", "warning"), [
    ("unsettled", "DUE GRADE UNSETTLED"),
    ("torn", "is torn"),
])
def test_grader_warnings_only_in_ordinary_output(tmp_path, monkeypatch, capsys, fault, warning):
    from tests import test_c13_audit_result_g as fixture

    monkeypatch.chdir(tmp_path)
    paths, _, _, _ = fixture.stream(tmp_path, sealed=fault != "unsettled")
    args = fixture.sealed_argv(paths, fixture.policies(tmp_path))[2:] + ["--dry-run"]
    if fault == "unsettled":
        import pool_contract

        monkeypatch.setattr(pool_contract, "grade_sealed_ledger", lambda *a, **kw: dict(
            current=[], all=[], new=[], written=False, torn_grade_line=None,
        ))
    if fault == "torn":
        paths["grades"].write_text('{"private-marker"')
    assert _main(monkeypatch, diagnostics, args) == 0
    normal = capsys.readouterr()
    assert warning in normal.out + normal.err
    assert _main(monkeypatch, diagnostics, [*args, "--pre-release"]) == 0
    preview = capsys.readouterr()
    expected = ("DUE GRADE MISSING\nDUE GRADE UNSETTLED\n" if fault == "unsettled"
                else "GRADE FILE TORN LAST LINE\n")
    assert preview.out == expected
    assert preview.err == ""


def test_diagnostics_short_forms(tmp_path, monkeypatch, capsys):
    def generate(**kwargs):
        assert kwargs["prediction_pool_path"] == str(path)
        return {}

    path = tmp_path / "synthetic-predictions"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(diagnostics, "generate_diagnostics", generate)
    usage = []
    for flag in ("--p", "--pre"):
        with pytest.raises(SystemExit) as exc:
            _main(monkeypatch, diagnostics, [flag, path, "--private-marker"])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        usage.append(err)
    assert "ambiguous option: --p could match --predictions, --policies, --pool-source, --pool-grades, --producer-dataset-dir" in usage[0]
    assert "unrecognized arguments: --private-marker" in usage[1]
    assert all("--pre-release" not in err for err in usage)
    assert _main(monkeypatch, diagnostics, ["--pre", path, "--dry-run"]) == 0


def test_preview_parser_withholds_arguments(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, diagnostics, ["--pre-release", "--pool-source", "private-marker"])
    assert exc.value.code == 2
    assert capsys.readouterr() == ("", "INVALID DIAGNOSTICS ARGUMENTS\n")


def test_preview_cli_refuses_non_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(diagnostics, "generate_diagnostics", lambda **kw: pytest.fail("started grading"))
    assert _main(monkeypatch, diagnostics, ["--pre-release", "--pool-source", "sealed"]) == 2
    assert capsys.readouterr() == ("GOVERNED GRADING UNAVAILABLE\n", "")


@pytest.mark.parametrize("mode", ["--once", "--approve", "--clear-halt", "--daemon"])
def test_orchestrator_refuses_before_starting(tmp_path, monkeypatch, capsys, mode):
    import chapter_13_orchestrator as orchestrator

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(orchestrator, "Chapter13Orchestrator", lambda **kw: pytest.fail("started cycle"))
    halt = tmp_path / "chapter_13_halt.flag"
    halt.touch()
    assert _main(monkeypatch, orchestrator, [mode, "--pre-release"]) == 2
    assert capsys.readouterr() == ("GOVERNED GRADING UNAVAILABLE\n", "")
    assert list(tmp_path.iterdir()) == [halt]


def test_preview_reports_damage_after_final(tmp_path, monkeypatch, capsys):
    from tests import test_c13_audit_result_g as fixture

    monkeypatch.chdir(tmp_path)
    paths, _, _, _ = fixture.stream(tmp_path)
    args = fixture.sealed_argv(paths, fixture.policies(tmp_path))[2:]
    assert _main(monkeypatch, diagnostics, [*args, "--output", tmp_path / "result.json",
                                          "--history-dir", tmp_path / "history"]) == 0
    capsys.readouterr()
    paths["ledger"].unlink()
    for release_bad in (False, True):
        if release_bad:
            paths["grades"].with_name("release_record.jsonl").mkdir()
        dry = [*args, "--dry-run"]
        before = fixture.tree_sha(tmp_path)
        assert _main(monkeypatch, diagnostics, dry) == 0
        ordinary = capsys.readouterr()
        if release_bad:
            assert "SEAL LOSS SEEN, COUNT UNSETTLED" in ordinary.out
            assert "RELEASE RECORD UNREADABLE" in ordinary.out
            statuses = ("DUE GRADE MISSING\nDUE GRADE UNSETTLED\n"
                        "SEAL LOSS SEEN, COUNT UNSETTLED\nRELEASE RECORD UNREADABLE\n")
        else:
            statuses = "SEAL OR LEDGER DAMAGED\nCOUNTED LEDGER LINE UNREADABLE\n"
        assert _main(monkeypatch, diagnostics, [*dry, "--pre-release"]) == 0
        assert capsys.readouterr() == (statuses, "")
        assert fixture.tree_sha(tmp_path) == before


@pytest.mark.parametrize(("error", "code", "status"), [
    (RuntimeError, 99, "GRADING FAILED"),
    (FileNotFoundError, 1, "GRADING INPUT MISSING"),
])
def test_preview_exception_boundary(tmp_path, monkeypatch, capsys, error, code, status):
    monkeypatch.chdir(tmp_path)

    def fail(*args, **kwargs):
        raise error(str(tmp_path / "private-marker"))

    monkeypatch.setattr(diagnostics, "load_sealed_grading", fail)
    dry = ["--dry-run", "--pool-source", "sealed"]
    assert _main(monkeypatch, diagnostics, dry) == code
    assert "private-marker" in capsys.readouterr().out
    assert _main(monkeypatch, diagnostics, [*dry, "--pre-release"]) == code
    assert capsys.readouterr() == (status + "\n", "")


def test_preview_classifies_every_grade_state(monkeypatch):
    import pool_contract as pc

    healthy = {"GRADED_HIT", "GRADED_MISS", "ABSTAINED"}
    other = {"PENDING", "SUPERSEDED", "ERROR_MISSING", "ERROR_MALFORMED", "ERROR_VALUE",
             "ERROR_STALE", "ERROR_NOT_FROZEN", "ERROR_SEAL_UNPROVEN", "ERROR_TARGET_MISMATCH",
             "ERROR_SEAL_DAMAGED"}
    assert set(pc.STATES) == healthy | other
    for state in (*pc.STATES, None, "private-marker", ["private-marker"]):
        monkeypatch.setattr(diagnostics, "load_sealed_grading", lambda *a, **kw: (
            [], {}, {"grading_version_id": "daily3-20990101T020000000000Z-0123456789ab",
                     "primary_arm": "synthetic",
                     "due_grade": {"state": state}},
        ))
        result = diagnostics.generate_diagnostics(pool_source="sealed", write_grades=False,
                                                  pre_release=True)
        if isinstance(state, str) and state in healthy:
            assert result == {"status": "RELEASE STATUS UNAVAILABLE",
                              "version": "staged-20990101T020000000000Z",
                              "checked": "DATASET AND SEALED GRADING ONLY"}
        else:
            expected = state if isinstance(state, str) and state in other else (
                "DUE GRADE MISSING" if state is None else "UNKNOWN DUE GRADE STATE"
            )
            assert result == {"status": expected}


def test_preview_checks_the_resolved_version_bytes(tmp_path, monkeypatch, capsys):
    from miner import dataset_authority
    from tests import test_c13_audit_result_g as fixture

    monkeypatch.chdir(tmp_path)
    paths, _, _, version = fixture.stream(tmp_path)
    resolve = dataset_authority.resolve_pointer

    def resolve_then_replace(path):
        frozen = resolve(path)
        version_path = paths["pointer"].with_name(version + ".json")
        version_path.write_bytes(version_path.read_bytes() + b" ")
        return frozen

    monkeypatch.setattr(dataset_authority, "resolve_pointer", resolve_then_replace)
    args = fixture.sealed_argv(paths, fixture.policies(tmp_path))[2:]
    assert _main(monkeypatch, diagnostics, [*args, "--dry-run", "--pre-release"]) == 99
    assert capsys.readouterr() == ("DATASET VERSION INVALID\n", "")


def test_preview_dry_run_refuses_legacy(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(diagnostics, "generate_diagnostics", lambda **kw: pytest.fail("started grading"))
    assert _main(monkeypatch, diagnostics, ["--dry-run", "--pre-release"]) == 2
    assert capsys.readouterr() == ("GOVERNED GRADING UNAVAILABLE\n", "")


@pytest.mark.parametrize("program", ["diagnostics", "orchestrator"])
def test_preview_parser_rejects_attached_value(tmp_path, monkeypatch, capsys, program):
    import chapter_13_orchestrator as orchestrator

    monkeypatch.chdir(tmp_path)
    module = diagnostics if program == "diagnostics" else orchestrator
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, module, ["--pre-release=private-marker"])
    assert exc.value.code == 2
    assert capsys.readouterr() == ("", "INVALID DIAGNOSTICS ARGUMENTS\n")


def test_orchestrator_preview_status_does_not_open_history(tmp_path, monkeypatch, capsys):
    import chapter_13_orchestrator as orchestrator

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(orchestrator, "Chapter13Orchestrator", lambda **kw: pytest.fail("opened history"))
    assert _main(monkeypatch, orchestrator, ["--status", "--pre-release"]) == 0
    assert capsys.readouterr() == ("RELEASE STATUS UNAVAILABLE\n", "")


def test_preview_reports_unreadable_outcome_log(tmp_path, monkeypatch, capsys):
    import pool_contract as pc
    from tests import test_c13_audit_result_g as fixture

    monkeypatch.chdir(tmp_path)
    paths, _, _, _ = fixture.stream(tmp_path)

    read_lines = pc._jsonl_closed_lines

    def unreadable(path):
        if Path(path) == paths["known"]:
            raise PermissionError(str(path))
        return read_lines(path)

    monkeypatch.setattr(pc, "_jsonl_closed_lines", unreadable)
    dry = fixture.sealed_argv(paths, fixture.policies(tmp_path))[2:] + ["--dry-run"]
    assert _main(monkeypatch, diagnostics, dry) == 0
    assert "ERROR_SEAL_UNPROVEN" in capsys.readouterr().out
    assert _main(monkeypatch, diagnostics, [*dry, "--pre-release"]) == 0
    assert capsys.readouterr() == ("ERROR_SEAL_UNPROVEN\nOUTCOME KNOWN LOG UNREADABLE\n", "")


@pytest.mark.parametrize(("case", "expected"), [
    ("unnamed-first", "DUE GRADE UNSETTLED"),
    ("unnamed-reversed", "DUE GRADE UNSETTLED"),
    ("abstained-ledger-lost", "ERROR_SEAL_DAMAGED"),
    ("older-error", "ERROR_NOT_FROZEN"),
    ("older-error-persisted", "ERROR_NOT_FROZEN"),
    ("other-arm-error", "ERROR_NOT_FROZEN"),
    ("regraded-older-error", None),
    ("healthy-named", None),
    ("healthy-unnamed", None),
])
def test_preview_checks_all_current_grades(tmp_path, monkeypatch, capsys, case, expected):
    import json

    import pool_contract as pc
    from tests import test_c13_audit_result_g as fixture

    monkeypatch.chdir(tmp_path)
    paths, _, _, version = fixture.stream(tmp_path, sealed=False)
    stream = paths["pointer"].parent
    producer = json.loads(paths["pointer"].read_text())["predecessor_sha256"]
    rows, target, draw = fixture.V1, fixture.TARGET, fixture.VAL[fixture.TARGET]
    generated = fixture.T["gen"]
    arm, other = fixture.ARM, "other_synthetic_arm"
    late = "2000-01-11T20:30:00.000000Z"
    older = case.startswith("older-error") or case == "regraded-older-error"
    abstained = case == "abstained-ledger-lost"
    unnamed = case.startswith("unnamed") or abstained or case == "healthy-unnamed"

    def seal(arm_id, when, *, abstain=False):
        record = pc.build_pool_record(
            arm_id=arm_id, settings={"test": True}, dataset_sha256=producer,
            history_rows=rows, target_date=target[0], target_session=target[1],
            pool=[] if abstain else [draw], k_requested=1, generated_at_utc=generated,
            **({"abstain": True, "abstain_reason": "synthetic"} if abstain else {}),
        )
        pc.append_sealed(paths["ledger"], [record], _now=lambda: when)

    if case == "unnamed-reversed":
        seal(other, fixture.T["seal"])
    seal(arm, late if older and case != "regraded-older-error" else fixture.T["seal"],
         abstain=abstained)
    if case in {"unnamed-first", "other-arm-error", "abstained-ledger-lost"}:
        seal(other, late if case == "other-arm-error" else fixture.T["seal"])

    if older:
        first_target = target
        if case == "regraded-older-error":
            known_bytes = paths["known"].read_bytes()
            paths["known"].write_bytes(b"".join(
                line for line in known_bytes.splitlines(keepends=True)
                if first_target[0].encode() not in line
            ))
        producer = json.loads(paths["pointer"].read_text())["sha256"]
        rows, target, draw = fixture.V2, (first_target[0], "evening"), 731
        generated = "2000-01-11T21:30:00.000000Z"
        seal(arm, "2000-01-11T21:30:01.000000Z")
        _, version = fixture.publish(
            stream, rows + [dict(date=target[0], session=target[1], draw=draw)],
            "2000-01-11T23:30:00.000000Z", producer,
        )
        pc.append_outcome_known(paths["known"], [target], "2000-01-11T23:00:00.000000Z",
                                source="practice:g", run_id="synthetic")

    grading = dict(dataset_pointer=str(paths["pointer"]), sealed_ledger=str(paths["ledger"]),
                   pool_grades=str(paths["grades"]), outcome_known_log=str(paths["known"]),
                   sealed_arm=None if unnamed else arm)
    if abstained or case in {"older-error-persisted", "regraded-older-error"}:
        _, _, initial = diagnostics.load_sealed_grading(**grading, write_grades=True)
        if abstained:
            assert initial["due_grade"]["state"] == "ABSTAINED"
            paths["ledger"].unlink()
        elif case == "regraded-older-error":
            assert initial["new_grades_by_state"]["ERROR_SEAL_UNPROVEN"] == 1
            pc.append_outcome_known(paths["known"], [first_target], fixture.T["known"],
                                    source="practice:g", run_id="restored")

    before = fixture.tree_sha(tmp_path)
    _, _, ordinary = diagnostics.load_sealed_grading(**grading, write_grades=False)
    capsys.readouterr()
    assert ordinary["primary_arm"] == (None if unnamed and case != "healthy-unnamed" else arm)
    if expected and expected.startswith("ERROR_"):
        if case == "older-error-persisted":
            assert expected not in ordinary["new_grades_by_state"]
            assert ordinary["summary_current"]["counts"][expected] == 1
        else:
            assert expected in ordinary["new_grades_by_state"]
    assert ordinary["due_grade"]["state"] == ("ABSTAINED" if abstained else "GRADED_HIT")

    args = ["--dry-run", "--pool-source", "sealed", "--pre-release"]
    for key, value in grading.items():
        if value is not None:
            args.extend(["--" + key.replace("_", "-"), value])
    assert _main(monkeypatch, diagnostics, args) == 0
    out, err = capsys.readouterr()
    if expected is None:
        assert json.loads(out) == {
            "status": "RELEASE STATUS UNAVAILABLE",
            "version": "staged-" + version.split("-")[1],
            "checked": "DATASET AND SEALED GRADING ONLY",
        }
    else:
        assert out == expected + "\n"
    assert err == ""
    assert fixture.tree_sha(tmp_path) == before


@pytest.mark.parametrize(("findings", "expected"), [
    ({"seal_file_damage": True}, "SEAL OR LEDGER DAMAGED"),
    ({"grade_error_states": {"ERROR_private-marker"}}, "INVALID GRADING DATA"),
])
def test_preview_uses_fixed_words_for_other_findings(monkeypatch, findings, expected):
    monkeypatch.setattr(diagnostics, "load_sealed_grading", lambda *args, **kwargs: (
        [], {}, dict(primary_arm="synthetic", due_grade={"state": "GRADED_HIT"},
                     grading_version_id="daily3-20990101T020000000000Z-0123456789ab",
                     **findings),
    ))
    assert diagnostics.generate_diagnostics(pool_source="sealed", write_grades=False,
                                            pre_release=True) == {"status": expected}
