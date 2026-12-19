"""Tests of the measured B153 policy and the BASE/NEW proof contract."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import proof_record as record
import proof_select_measured as measured


CORE = record.Suite("py", "tests/test_core.py").key
MAPPED = record.Suite("py", "tests/test_mapped.py").key
EXTRA = record.Suite("sc", "tests/test_mapped.py", ("--variant",)).key
FAILURE = (("check", "original failure"),)
REPO = Path(__file__).resolve().parents[1]
MAIN_REDS = REPO / "scripts/proof_main_reds.json"
D2_REDS = (REPO / "docs/drafts/d7b_measured_selection_20261214"
           / "attack_inputs/D7B_CORE_REDS_FROM_D2.txt")
STEP0 = record.Suite("sc", "tests/test_step0_trse_repair.py").key


def write(root, name, contents=""):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)
    return path


def result(status="pass", count=4, failures=()):
    return record.Outcome(status, count, failures=failures)


@pytest.fixture
def trees(tmp_path):
    base, new = tmp_path / "BASE", tmp_path / "NEW"
    for path in ("pkg/target.py", "pkg/other.py", "docs/x.md", measured.CORE_LIST,
                 "docs/TODO_CONSOLIDATED.md", "tests/test_core.py", "tests/test_mapped.py",
                 "file.json"):
        write(base, path, "baseline")
    shutil.copytree(base, new)
    return base, new


def model(**rows):
    return {"suites": {key: {"recorder": {"dependencies": paths}} for key, paths in rows.items()}}


def select(trees, get_map=lambda: model(**{MAPPED: ["pkg/target.py"], EXTRA: ["pkg/target.py"]})):
    base, new = trees
    old, current = measured.snapshot(base), measured.snapshot(new)
    changes = measured.changes_between(old, current)
    return measured.select(base, new, old, current, changes, {CORE}, get_map)[0]


def test_new_only_red_escalates():
    check = measured.compare({MAPPED}, {MAPPED: result()}, {MAPPED: result("red", failures=FAILURE)},
                             {MAPPED: (4, 0)}, set(), {})
    assert any("failures differ" in reason for reason in check["full_reasons"])


def test_listed_identical_red_is_main_red():
    red = result("red", failures=FAILURE)
    check = measured.compare({MAPPED}, {MAPPED: red}, {MAPPED: red}, {MAPPED: (4, 0)},
                             set(), {MAPPED: [FAILURE]})
    assert not check["full_reasons"]
    assert check["main_reds"] == [{"suite": MAPPED, "failures": FAILURE}]


def test_listed_red_with_different_new_name_or_message_escalates():
    red = result("red", failures=FAILURE)
    for failures in [(("check", "different failure"),), (("different", "original failure"),)]:
        check = measured.compare({MAPPED}, {MAPPED: red}, {MAPPED: result("red", failures=failures)},
                                 {MAPPED: (4, 0)}, set(), {MAPPED: [FAILURE]})
        assert len(check["full_reasons"]) == 1
        assert "BASE/NEW failures differ" in check["full_reasons"][0]
        assert not check["main_reds"] and not check["owner_notices"]


def test_d2_core_reds_match_both_copies_after_root_normalization(tmp_path):
    reds = measured.approved_reds(MAIN_REDS)
    copies = {"BASE": {}, "NEW": {}}
    expected = {}
    for block in D2_REDS.read_text().split("\n== ")[1:]:
        heading, *lines = block.splitlines()
        if heading.startswith("test_step0_trse_repair "):
            continue
        suite, copy, _ = heading.split()
        node = next(line.split()[1] for line in lines if line.startswith("FAILED "))
        path, check = node.split("::")
        classname = path.removesuffix(".py").replace("/", ".")
        key = record.Suite("py", path).key
        cases = ET.Element("testsuite")
        failed = ET.SubElement(cases, "testcase", classname=classname, name=check)
        rendered = [line[1:] for line in lines if line.startswith("E ")]
        pad = len(rendered[0]) - len(rendered[0].lstrip())
        ET.SubElement(failed, "failure", message="\n".join(line[pad:] for line in rendered))
        count = 1 + int(next(line.split()[2] for line in lines if line.startswith("1 failed,")))
        for index in range(count - 1):
            ET.SubElement(cases, "testcase", classname=classname, name=f"passed_{index}")
        xml = tmp_path / f"{copy}-{suite}.xml"
        ET.ElementTree(cases).write(xml)
        outcome = record.pytest_outcome(xml, 1)
        assert outcome.count == count
        basetemp = Path(f"/mnt/scratch/tfm_worktrees/d2proof-20261214/pt/{copy}/{suite}")
        record.normalize_failures(outcome, tmp_path / copy, basetemp)
        copies[copy][key] = outcome
        expected[key] = (count, 0)

    keys = set(expected)
    verdict = measured.compare(keys, copies["BASE"], copies["NEW"], expected, set(), reds)
    assert not verdict["full_reasons"]
    assert {row["suite"] for row in verdict["main_reds"]} == keys


def step0_outcome(row, *, failed=True):
    return record.script_outcome(
        "Step 0 TRSE repair suite — ROOT=/tree BASE=5c0e8d2 TMP=/tmp/input\n"
        f"{row}\n"
        "  [PASS ] HYGIENE repo and main tree unchanged  — clean\n"
        + ("1/2 passed\nCOMPLETION SENTINEL: FAIL\n" if failed else
           "2/2 passed\nCOMPLETION SENTINEL: PASS\n"),
        int(failed),
    )


def test_listed_base_g3_red_cleared_in_new_is_improvement(tmp_path):
    gate = "G3 trse.json: exactly three keys removed"
    message = "Step 1 manifest changed (Beta: do not remove trse_context from Step 1)"
    base = step0_outcome(f"  [FAIL ] {gate}  — {message}")
    new = step0_outcome(f"  [PASS ] {gate}  — three keys removed, rest equal to BASE, Step 1 manifest unchanged",
                        failed=False)
    registry = write(tmp_path, "reds.json", json.dumps({"version": record.VERSION, "reds": [{
        "mode": "sc", "path": "tests/test_step0_trse_repair.py", "args": [],
        "match": "exact", "failures": [[gate, message]],
        "provenance": ["tests/test_step0_trse_repair.py:706"],
    }]}))
    assert base.status == "red" and new.status == "pass"
    reds = measured.approved_reds(registry)
    verdict = measured.compare({STEP0}, {STEP0: base}, {STEP0: new}, {STEP0: (2, 0)}, set(), reds)
    assert not verdict["full_reasons"] and not verdict["main_reds"]
    assert verdict["improvements"] == [{"suite": STEP0, "failures": ((gate, message),)}]
    unlisted = measured.compare({STEP0}, {STEP0: base}, {STEP0: new}, {STEP0: (2, 0)}, set(), {})
    assert unlisted["full_reasons"] and not unlisted["improvements"]
    mismatched = measured.compare({STEP0}, {STEP0: base}, {STEP0: new}, {STEP0: (3, 0)}, set(), reds)
    assert mismatched["full_reasons"]


def test_b164_matches_both_verbatim_d2_tails_and_escalates_similar_reds(tmp_path):
    source = D2_REDS.read_text()
    gate = re.search(r"(?m)^MATCH gate: (.*)$", source)[1]
    tail = (re.search(r"(?m)^MATCH tail: (.*)$", source)[1]
            + "/135_land_kill/logs/e2e_session/step0_landing_refresh_T1")
    rows = [line for line in source.splitlines() if line.startswith(f"  [FAIL ] {gate}  — ")]
    assert len(rows) == 2
    temp_roots = [Path(row.rsplit(" --undo-interrupted ", 1)[1].split("/step0_trse_repair_")[0])
                  for row in rows]

    def parse(row, temp_root):
        outcome = step0_outcome(row)
        assert outcome.status == "red"
        record.normalize_failures(outcome, tmp_path, script_temp=temp_root)
        return outcome

    base, new = (parse(row, root) for row, root in zip(rows, temp_roots))
    assert base.failures != new.failures
    assert all(outcome.failures[0][1].endswith(tail) for outcome in (base, new))
    reds = measured.approved_reds(MAIN_REDS)

    def compare(a, b):
        return measured.compare({STEP0}, {STEP0: a}, {STEP0: b}, {STEP0: (2, 0)}, set(), reds)

    assert not compare(base, new)["full_reasons"]
    assert compare(base, new)["main_reds"] == [{"suite": STEP0, "failures": new.failures}]
    similar = (
        rows[1].replace("to undo it:", "to inspect it:"),      # same gate, different stable part
        rows[1].replace(gate, "L-other " + gate),              # same stable part, different gate
        rows[1].replace(str(temp_roots[1]) + "/", "/etc/"),   # path outside the invocation's temp root
        rows[1].replace(str(temp_roots[1]) + "/", f"{temp_roots[1]}-other/"),
        rows[1].replace(str(temp_roots[1]) + "/", f"{temp_roots[1]}/../"),
        rows[1] + " (undo refused)",                         # recorded tail followed by new text
    )
    for row in similar:
        changed = parse(row, temp_roots[1])
        verdict = compare(base, changed)
        assert verdict["full_reasons"] and not verdict["main_reds"], row
        identical = compare(changed, changed)
        assert identical["full_reasons"] and identical["owner_notices"], row


def test_step0_undo_hint_keeps_every_component_after_the_random_temp_dir(tmp_path):
    temp_root = tmp_path / "invocation"
    suffix = "/135_land_kill/logs/e2e_session/step0_landing_refresh_T1"
    for component, run in (("br4k971t", "T1"), ("x_6ix8ag", "T2")):
        hint = f"--undo-interrupted {temp_root}/step0_trse_repair_{component}{suffix[:-2]}{run}"
        outcome = step0_outcome(f"  [FAIL ] L-kill  — {hint}")
        record.normalize_failures(outcome, tmp_path / "copy", script_temp=temp_root)
        assert outcome.failures == (("L-kill", f"--undo-interrupted <TMP>{suffix[:-2]}{run}"),)


def test_step0_compares_continuation_lines_of_a_listed_gate():
    row = "  [FAIL ] L-kill  — truncated detail with stable hint"
    base = step0_outcome(row + "\nshared continuation\n\n  shared indentation")
    reds = {STEP0: [(("L-kill", "stable hint", "tail"),)]}

    def compare(new):
        return measured.compare({STEP0}, {STEP0: base}, {STEP0: new}, {STEP0: (2, 0)}, set(), reds)

    assert base.continuations == (("L-kill", "\nshared continuation\n\n  shared indentation"),)
    same = compare(step0_outcome(row + "\nshared continuation\n\n  shared indentation"))
    assert same["main_reds"] and not same["full_reasons"]
    drift = compare(step0_outcome(row + "\nNEW-only detail\n\n  shared indentation"))
    assert any("continuation lines differ" in reason for reason in drift["full_reasons"])
    assert not drift["main_reds"]


def test_listed_step0_gate_removed_forces_full_even_when_total_matches():
    gate = "L-kill"
    base = step0_outcome(f"  [FAIL ] {gate}  — killed")
    new = step0_outcome("  [PASS ] replacement  — ok", failed=False)
    reds = {STEP0: [base.failures]}
    verdict = measured.compare({STEP0}, {STEP0: base}, {STEP0: new}, {STEP0: (2, 0)}, set(), reds)
    assert verdict["full_reasons"] == [f"{STEP0}: gate removed: {gate}"]
    assert not verdict["improvements"]


def test_added_new_failure_after_a_listed_red_forces_full():
    base = step0_outcome("  [FAIL ] A-listed  — known")
    new = record.script_outcome(
        "Step 0 TRSE repair suite — ROOT=/tree BASE=5c0e8d2 TMP=/tmp/input\n"
        "  [FAIL ] A-listed  — known\n  [FAIL ] Z-new  — regression\n"
        "0/2 passed\nCOMPLETION SENTINEL: FAIL\n",
        1,
    )
    assert new.status == "red" and new.count == base.count == 2
    verdict = measured.compare({STEP0}, {STEP0: base}, {STEP0: new}, {STEP0: (2, 0)}, set(),
                               {STEP0: [base.failures]})
    assert verdict["full_reasons"] == [f"{STEP0}: BASE/NEW failures differ"]
    assert not verdict["main_reds"]


def test_summary_without_passing_gate_names_cannot_prove_improvement():
    contract = {"summary": r"^total (?P<count>\d+) failed (?P<failed>\d+)$",
                "failure": r"^FAIL (?P<check>[^:]+): (?P<message>.+)$"}
    base = record.script_outcome("FAIL gate-a: known\ntotal 2 failed 1\n", 1, contract)
    new = record.script_outcome("total 2 failed 0\n", 0, contract)
    verdict = measured.compare({EXTRA}, {EXTRA: base}, {EXTRA: new}, {EXTRA: (2, 0)}, set(),
                               {EXTRA: [base.failures]})
    assert verdict["full_reasons"] == [f"{EXTRA}: cannot verify listed gate passed (check names unavailable)"]
    assert not verdict["improvements"]


def test_listed_pytest_check_must_pass_and_cannot_be_replaced_by_a_skip(tmp_path):
    xml = tmp_path / "pytest.xml"

    def outcome(detail, rc):
        xml.write_text(f'<testsuites><testsuite><testcase classname="tests.test_mapped" name="test_gate">'
                       f'{detail}</testcase></testsuite></testsuites>')
        return record.pytest_outcome(xml, rc)

    base = outcome('<failure message="known"/>', 1)
    reds = {MAPPED: [base.failures]}
    new = outcome("", 0)
    verdict = measured.compare({MAPPED}, {MAPPED: base}, {MAPPED: new}, {MAPPED: (1, 0)}, set(), reds)
    assert not verdict["full_reasons"] and verdict["improvements"]
    skipped = outcome("<skipped/>", 0)
    verdict = measured.compare({MAPPED}, {MAPPED: base}, {MAPPED: skipped}, {MAPPED: (1, 0)}, set(), reds)
    assert f"{MAPPED}: listed gate skipped in NEW" in verdict["full_reasons"]
    assert not verdict["improvements"]


def test_benching_matches_mount_and_non_mount_git_diagnostics(tmp_path):
    reds = measured.approved_reds(MAIN_REDS)
    key = record.Suite("py", "tests/test_benching_switch.py").key
    start = (f"AssertionError: git status failed in {tmp_path}/test_snapshot_detects_a_write0/fake_repo"
             " (rc=128): fatal: not a git repository ")
    mounted = ("(or any parent up to mount point {})\n"
               "Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).\n")
    for suffix in (mounted.format("/mnt"), mounted.format("/media/another mount"),
                   "(or any of the parent directories): .git\n"):
        red = result("red", failures=((record.BENCHING_CHECK, start + suffix),))
        record.normalize_failures(red, tmp_path / "copy", tmp_path)
        verdict = measured.compare({key}, {key: red}, {key: red}, {key: (4, 0)}, set(), reds)
        assert not verdict["full_reasons"] and verdict["main_reds"], suffix
    changed = result("red", failures=((record.BENCHING_CHECK,
                     start + mounted.format("/mnt").replace("not set", "set")),))
    record.normalize_failures(changed, tmp_path / "copy", tmp_path)
    verdict = measured.compare({key}, {key: changed}, {key: changed}, {key: (4, 0)}, set(), reds)
    assert verdict["full_reasons"] and verdict["owner_notices"]


def test_copy_root_normalization_preserves_different_messages(tmp_path):
    base, new = (tmp_path / copy for copy in ("BASE", "NEW"))
    original = result("red", failures=(("check", f"failed in {base}/file; mount /mnt"),))
    for path, mount in ((new / "file", "/other"), (new.with_name("NEW-other") / "file", "/mnt"),
                        (new / "other", "/mnt")):
        changed = result("red", failures=(("check", f"failed in {path}; mount {mount}"),))
        record.normalize_failures(original, base)
        record.normalize_failures(changed, new)
        check = measured.compare({MAPPED}, {MAPPED: original}, {MAPPED: changed}, {MAPPED: (4, 0)},
                                 set(), {MAPPED: [original.failures]})
        assert len(check["full_reasons"]) == 1
        assert "BASE/NEW failures differ" in check["full_reasons"][0]
        assert not check["main_reds"]


def test_unlisted_identical_red_escalates_and_notifies_owner():
    red = result("red", failures=FAILURE)
    check = measured.compare({MAPPED}, {MAPPED: red}, {MAPPED: red}, {MAPPED: (4, 0)}, set(), {})
    assert check["full_reasons"]
    assert check["owner_notices"][0]["failures"] == FAILURE


def test_map_count_mismatch_escalates():
    check = measured.compare({MAPPED}, {MAPPED: result()}, {MAPPED: result()},
                             {MAPPED: (3, 0)}, set(), {})
    assert len(check["full_reasons"]) == 1
    assert "recorded invocation" in check["full_reasons"][0]


def test_pair_count_mismatch_escalates_without_map_count():
    check = measured.compare({MAPPED}, {MAPPED: result()}, {MAPPED: result(count=3)},
                             {MAPPED: (None, 0)}, set(), {})
    assert len(check["full_reasons"]) == 1
    assert "BASE/NEW count" in check["full_reasons"][0]


def test_hang_escalates():
    check = measured.compare({MAPPED}, {MAPPED: result()}, {MAPPED: result("timeout", None)},
                             {MAPPED: (4, 0)}, set(), {})
    assert any("timeout" in reason for reason in check["full_reasons"])


def test_traced_timeout_is_unrecorded_and_forces_full(trees, tmp_path, monkeypatch):
    base, new = trees
    suite = record.Suite("sc", "tests/test_mapped.py")
    for tree in trees:
        write(tree, suite.path, "import time\ntime.sleep(30)\n")
    write(new, "pkg/target.py", "changed")
    folder = tmp_path / "recording"
    log = folder / record.digest(suite.key.encode())
    launch = subprocess.Popen

    def trace_fixture(argv, **kwargs):
        assert argv[0] == "strace"
        write(log, "kernel.log", "partial trace\n")
        return launch(argv[argv.index("--") + 1:], **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "Popen", trace_fixture)
        outcome, evidence = record.invoke(base, suite, log, 0.1, {suite.path, "pkg/target.py"},
                                          ("p", "BASE", suite.key), recording=True)
    assert outcome.status == "timeout"
    assert evidence == {"status": "ineligible", "reason": "invocation status timeout"}
    inventory = {suite.key: {}}
    commit = "0" * 40
    identity = {"fixture": True}
    metadata = {"proof": "p", "copy": "BASE", "kind": "main-full", "commit": commit,
                "package": None, "identity": identity}
    assert record.publish(folder, metadata, inventory, {suite.key: (outcome, evidence)}, {}) is None
    trust = {"commit": commit, "head": commit, "proof": "p", "latest_full": "p",
             "code_landings": 0, "manifest_sha256": record.file_hash(folder / "manifest.json")}
    plan = select(trees, lambda: measured.load_map(base, folder, trust, identity, inventory, commit))
    assert plan["mode"] == "FULL"
    assert any("ineligible" in reason for reason in plan["full_reasons"])


def test_new_test_runs_in_both_and_base_missing_is_recorded(trees, tmp_path):
    base, new = trees
    names = ("tests/test_x.py", "tests/attack_trial/test_new.py")
    for path in (*names, "tests/test_core.py", "tests/test_mapped.py"):
        write(new, path, "def test_pass(): assert True\n")
    for path in ("tests/test_core.py", "tests/test_mapped.py"):
        write(base, path, "def test_pass(): assert True\n")
    write(new, "pkg/target.py", "installed")
    plan = select(trees, lambda: model(**{MAPPED: ["pkg/target.py"]}))
    novel = {record.Suite("py", path).key for path in names}
    assert plan["mode"] == "NARROW"
    assert set(plan["suites"]) == novel | {CORE, MAPPED}
    assert set(plan["expected_missing"]) == novel
    ran = measured.run_pair({"BASE": base, "NEW": new}, tmp_path / "logs", plan["suites"],
                            {"BASE": measured.snapshot(base), "NEW": measured.snapshot(new)},
                            novel, 10, "pair", recording=False)
    outcomes = [{key: value[0] for key, value in ran[copy].items()} for copy in ("BASE", "NEW")]
    for key in novel:
        assert outcomes[0][key].status == "missing"
        assert outcomes[1][key].status == "pass"
        source = tmp_path / "logs" / "BASE" / record.digest(key.encode()) / "outcome.json"
        assert json.loads(source.read_bytes())["outcome"]["status"] == "missing"
    assert not measured.compare(set(plan["suites"]), *outcomes,
                                {CORE: (1, 0), MAPPED: (1, 0)}, novel, {})["full_reasons"]


def test_added_test_whose_stem_shadows_a_base_package_forces_full(trees):
    base, new = trees
    for tree in trees:
        write(tree, "test_shadow/__init__.py", "VALUE = 1\n")
    added = "tests/attack_trial/test_shadow.py"
    write(new, added, "VALUE = 2\n\ndef test_ok():\n    pass\n")
    plan = select((base, new), lambda: model(**{MAPPED: ["test_shadow/__init__.py"]}))
    assert plan["mode"] == "FULL"
    assert plan["full_reasons"] == [f"{added}: added test can shadow a BASE import"]
    assert plan["expected_missing"] == [record.Suite("py", added).key]


def test_new_config_initializer_and_non_test_modules_are_full(trees):
    base, new = trees
    for name in ("tests/conftest.py", "tests/helpers/__init__.py", "tests/__init__.py",
                 "pytest.ini", "pyproject.toml", "pkg/new.py"):
        path = write(new, name, "[tool.pytest.ini_options]\n" if name == "pyproject.toml" else "")
        plan = select(trees, lambda: model(**{MAPPED: [name]}))
        assert plan["mode"] == "FULL", name
        path.unlink()
    write(base, "pyproject.toml", "[tool.pytest.ini_options]\n")
    write(new, "pyproject.toml", "[tool.pytest.ini_options]\naddopts = '-q'\n")
    assert select(trees)["mode"] == "FULL"


def test_attack_old_runs_when_new_helper_shadows_its_import(trees, tmp_path):
    base, new = trees
    suite = record.Suite("py", "tests/attack_old/test_old.py")
    helper = "tests/attack_old/utils.py"
    for tree in trees:
        write(tree, "tests/__init__.py")
        write(tree, "utils/__init__.py", "VALUE = 1\n")
        write(tree, suite.path, "import utils\n\ndef test_old():\n    assert utils.VALUE == 1\n")
    write(new, helper, "VALUE = 2\n\ndef test_helper_ok():\n    pass\n")
    plan = select(trees, lambda: model(**{suite.key: ["utils/__init__.py"]}))
    assert plan["mode"] == "FULL"
    assert plan["expected_missing"] == []
    outcomes = measured.run_pair({"BASE": base, "NEW": new}, tmp_path / "runs", {suite.key},
                                 {"BASE": measured.snapshot(base), "NEW": measured.snapshot(new)},
                                 set(), 30, "fixture", recording=False)
    assert outcomes["BASE"][suite.key][0].status == "pass"
    assert outcomes["NEW"][suite.key][0].status == "red"

    # Once the helper exists in BASE, a measured read selects this same suite.
    write(base, helper, "VALUE = 1\n")
    recorded = measured.run_pair({"BASE": base}, tmp_path / "audit-run", {suite.key},
                                 {"BASE": measured.snapshot(base)}, set(), 30, "fixture",
                                 recording="audit")
    outcome, evidence = recorded["BASE"][suite.key]
    assert outcome.status == "pass"
    assert helper in evidence["dependencies"]
    plan = select(trees, lambda: model(**{suite.key: evidence["dependencies"]}))
    assert plan["mode"] == "NARROW"
    assert set(plan["suites"]) == {CORE, suite.key}


def test_docs_master_and_mixed_packages_use_largest_policy(trees):
    _, new = trees
    for index, name in enumerate(("docs/x.md", "docs/TODO_CONSOLIDATED.md", "docs/deep/name\nwith space.md")):
        write(new, name, str(index))
    cases = (lambda: model(**{EXTRA: ["docs/x.md", "docs/TODO_CONSOLIDATED.md"]}),
             lambda: model(), lambda: measured.fail(record.EvidenceError("missing map")),
             lambda: measured.fail(record.EvidenceError("stale map")))
    for get_map in cases:
        plan = select(trees, get_map)
        assert plan["mode"] == "NARROW" and plan["suites"] == [CORE]
    write(new, "pkg/target.py", "docs and Python")
    assert set(select(trees)["suites"]) == {CORE, MAPPED, EXTRA}
    write(new, "file.json", "docs and Python and non-Python")
    assert select(trees)["mode"] == "FULL"


def test_all_shared_and_hub_cases_and_rename_old_side(trees):
    base, new = trees
    for expression in (*measured.path_reasons.__globals__["HUBS"], *measured.path_reasons.__globals__["SHARED_PATHS"]):
        path = expression.replace("*", "_variant")
        if path.endswith("/"):
            path += "leaf.py"
        created = write(new, path)
        assert select(trees)["mode"] == "FULL", expression
        created.unlink()
    write(base, "pkg/WINDOW_OPTIMIZER_probe.py")
    write(new, "pkg/renamed.py")
    plan = select(trees)
    assert any("hub basename" in reason for reason in plan["full_reasons"])


def test_symlink_target_retarget_and_old_deletion_lookup(trees):
    base, new = trees
    (base / "alias.py").symlink_to("pkg/target.py")
    (new / "alias.py").symlink_to("pkg/other.py")
    get_map = lambda: model(**{MAPPED: ["pkg/target.py"], EXTRA: ["pkg/other.py"]})
    assert set(select(trees, get_map)["suites"]) == {CORE, MAPPED, EXTRA}
    (new / "alias.py").unlink()
    assert set(select(trees, get_map)["suites"]) == {CORE, MAPPED}
    (new / "pkg/target.py").unlink()
    assert set(select(trees, get_map)["suites"]) == {CORE, MAPPED}


def test_escaping_alias_cannot_get_narrow(trees, tmp_path):
    base, new = trees
    write(tmp_path, "outside.py")
    (base / "alias.py").symlink_to("pkg/target.py")
    (new / "alias.py").symlink_to("../outside.py")
    plan = select(trees)
    assert plan["mode"] == "FULL" and any("escapes" in reason for reason in plan["full_reasons"])


def test_missing_map_entry_independently_forces_full(trees):
    _, new = trees
    write(new, "pkg/other.py", "changed")
    assert select(trees)["mode"] == "FULL"


def test_package_exact_paths_keep_ignored_mode_and_bad_inventory(trees, tmp_path):
    base, _ = trees
    write(base, ".gitignore", "ignored.py\n")
    old = measured.snapshot(base)
    patch = write(tmp_path, "package.diff",
                  "diff --git a/ignored.py b/ignored.py\nnew file mode 100644\n"
                  "--- /dev/null\n+++ b/ignored.py\n@@ -0,0 +1 @@\n+value = 1\n"
                  "diff --git a/pkg/target.py b/pkg/target.py\nold mode 100644\nnew mode 100755\n")
    spec = {"patch": str(patch), "sha256": record.file_hash(patch),
            "paths": {"ignored.py": "A", "pkg/target.py": "M"}}
    materialized, changes = measured.materialize(base, tmp_path / "mat", spec, old, "sha1")
    assert changes == spec["paths"]
    assert materialized["pkg/target.py"].mode == 0o100755
    with pytest.raises(record.EvidenceError, match="changed-path inventory"):
        measured.materialize(base, tmp_path / "bad", dict(spec, paths={"pkg/target.py": "M"}), old, "sha1")


def test_hidden_index_flags_block_snapshot(tmp_path):
    root = tmp_path
    path = write(root, "tracked.py")
    subprocess.run(["git", "init", "-q", "--template=", str(root)], check=True)
    measured.git(root, "add", "--", path.name)
    revision = measured.git(root, "write-tree").decode().strip()
    assert measured.check_index(root, revision)["tracked.py"][0] == 0o100644
    measured.git(root, "update-index", "--assume-unchanged", "--", path.name)
    with pytest.raises(record.EvidenceError, match="hidden"):
        measured.check_index(root, revision)


def test_invalid_core_rows_are_rejected(trees):
    base, _ = trees
    write(base, measured.CORE_LIST, "| Suite | Guards |\n|---|---|\n| `tests/test_core.py` | all |\n")
    assert measured.core_suites(base, {CORE: {}, MAPPED: {}}) == {CORE}
    with (base / measured.CORE_LIST).open("a") as output:
        output.write("| misplaced | invalid |\n")
    with pytest.raises(record.EvidenceError, match="invalid core-list row"):
        measured.core_suites(base, {CORE: {}})


@pytest.fixture
def named_trusted_map(tmp_path, monkeypatch):
    root, log = tmp_path, tmp_path / "map"
    log.mkdir()
    commit = "1" * 40
    identity = {"fixture": "proof-environment"}
    metadata = {"proof": "main", "copy": "BASE", "kind": "main-full", "package": None,
                "commit": commit, "identity": identity}
    inventory = {MAPPED: {}}
    complete = {"status": "complete", "dependencies": ["pkg/target.py"]}
    results = {MAPPED: (result(), complete)}
    suite_log = log / record.digest(MAPPED.encode())
    for name in ("kernel.log", "outcome.json", "pytest.xml", "audit/fixture.jsonl"):
        write(suite_log, name, "synthetic publication input")
    raw_file = write(suite_log, "command.log", "evidence")
    pin = record.publish(log, metadata, inventory, results, {})
    trust = {"commit": commit, "head": commit, "proof": "main", "latest_full": "main",
             "code_landings": 2, "manifest_sha256": pin}
    monkeypatch.setattr(measured, "git", lambda *args: b"")
    return root, log, trust, identity, inventory, commit, raw_file


def test_map_provenance_rejects_stale_partial_or_altered_artifacts(named_trusted_map):
    root, log, trust, identity, inventory, commit, raw_file = named_trusted_map
    assert measured.load_map(root, log, trust, identity, inventory, commit)["eligible"]
    for field, value, reason in (
            ("code_landings", 3, "periodic"), ("latest_full", "other", "predates"),
            ("manifest_sha256", "9" * 64, "trusted manifest")):
        with pytest.raises(record.EvidenceError, match=reason):
            measured.load_map(root, log, dict(trust, **{field: value}), identity, inventory, commit)
    with pytest.raises(record.EvidenceError, match="stale"):
        measured.load_map(root, log, trust, {"fixture": "changed"}, inventory, commit)
    raw_file.write_text("modified")
    with pytest.raises(record.EvidenceError, match="artifacts"):
        measured.load_map(root, log, trust, identity, inventory, commit)


def test_load_map_rejects_false_eligibility_even_when_artifacts_and_trust_match(named_trusted_map):
    root, log, trust, identity, inventory, commit, _ = named_trusted_map
    model = measured.load_map(root, log, trust, identity, inventory, commit)
    record.put(log / "map.json", dict(model, eligible=False))
    manifest = json.loads((log / "manifest.json").read_bytes())
    record.put(log / "manifest.json", dict(manifest, files=record.proof_files(log)))
    trust = dict(trust, manifest_sha256=record.file_hash(log / "manifest.json"))
    with pytest.raises(record.EvidenceError, match="stale or ineligible main BASE map"):
        measured.load_map(root, log, trust, identity, inventory, commit)


def test_runner_materializes_docs_and_executes_clean_copies(trees, tmp_path, monkeypatch):
    base, _ = trees
    write(base, measured.CORE_LIST, "| Suite | Guards |\n|---|---|\n| `tests/test_core.py` | all |\n")
    write(base, "tests/test_core.py", "def test_pass(): assert True\n")
    inventory = write(tmp_path, "suites.txt", "1 py tests/test_core.py\n1 py tests/test_mapped.py\n")
    patch = write(tmp_path, "docs.diff",
                  "diff --git a/docs/x.md b/docs/x.md\n--- a/docs/x.md\n+++ b/docs/x.md\n"
                  "@@ -1 +1 @@\n-baseline\n\\ No newline at end of file\n+changed\n")
    config = {"base": str(base), "commit": "1" * 40, "kind": "package", "proof": "fixture",
              "timeout": 10, "inventory": [str(inventory)],
              "inventory_sha256": {str(inventory): record.file_hash(inventory)},
              "package": {"patch": str(patch), "sha256": record.file_hash(patch), "paths": {"docs/x.md": "M"}}}
    monkeypatch.setattr(measured, "verify_base", lambda *_: (measured.snapshot(base), "sha1"))
    monkeypatch.setattr(measured, "proof_identity", lambda *_: {"fixture": True})
    logs = tmp_path / "logs"
    assert measured.runner(config, logs, enable_narrow=True) == 0
    proof = json.loads((logs / "proof.json").read_bytes())
    assert proof["phase"] == "selected"
    assert proof["executed"] == [CORE]
    assert proof["omitted_by_selection"] == [MAPPED]
    assert (base / "docs/x.md").read_text() == "baseline"
    assert (logs / "package-template/docs/x.md").read_text() == "changed\n"
