"""s387a attack on the d7b build (package_cx_d7b.diff on b1dee15).

Each test named test_break_* fails on the d7b package as delivered and states the BREAK it
demonstrates. test_control_* tests are controls that pass and show that the probe is valid.
Run: python3 -m pytest -q -p no:cacheprovider tests/attack_s387a/test_s387a_attacks.py
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import proof_record as record  # noqa: E402
import proof_select_measured as measured  # noqa: E402

ADMISSION = record.Suite("sc", "tests/test_s172_admission_stall.py").key
ADMISSION_PY = record.Suite("py", "tests/test_s172_admission_stall.py").key
# Owner record 2026-12-15 13:48 (~/d7b_attack_inputs/ADMISSION_STALL_MAIN_RED.txt).
ADMISSION_FAILURE = (("G-SCOPE", "Fail: added ['validate_skip_delivery'] removed []"),)


def write(root, name, contents=""):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)
    return path


def ptrace_works():
    if not shutil.which("strace"):
        return False
    probe = subprocess.run(["strace", "-f", "-o", os.devnull, "--", "/bin/true"],
                           capture_output=True)
    return probe.returncode == 0


# --- B1: live kernel recording cannot complete on a real pytest run -----------------------

def test_break_b1a_fd_path_rejects_strace_yy_device_rendering():
    """strace -yy renders a device descriptor as 5</dev/null<char 1:3>>. FD_PATH
    (proof_record.py:30) forbids nested '<>', so fd_path returns None and every open of
    /dev/null raises 'missing kernel descriptor path' (proof_record.py:332-335)."""
    assert record.fd_path("5</dev/null<char 1:3>>") == "/dev/null"


def test_break_b1b_o_tmpfile_open_blocks_recorder(tmp_path):
    """tempfile.TemporaryFile (pytest's capture) opens with O_TMPFILE; strace -yy shows the
    result as 7</dir/#123 (deleted)>. fd_path rejects ' (deleted)' (proof_record.py:107), so
    kernel_evidence raises for every pytest invocation."""
    root = tmp_path / "copy"
    root.mkdir()
    rows = [
        f'execve("/usr/bin/python3", ["python3"], 0x0 /* 0 vars */) = 0',
        f'openat(AT_FDCWD<{root}>, "/tmp/x", O_RDWR|O_EXCL|O_CLOEXEC|O_TMPFILE, 0600) '
        f'= 7</tmp/x/#10382778 (deleted)>',
        "+++ exited with 0 +++",
    ]
    log = tmp_path / "kernel.log"
    log.write_text("".join(f"100 1000.{i:06d} {row}\n" for i, row in enumerate(rows, 1)))
    record.kernel_evidence(log, root)  # raises EvidenceError on the package as delivered


def test_break_b1c_script_listing_its_root_blocks_recorder(tmp_path):
    """A script that opens its own working directory (os.listdir('.'), git, scandir) gives
    openat(AT_FDCWD<root>, ".") = 3<root>. resolve_access returns None for '.', the kernel
    target is '.', and access_set raises 'kernel path disagrees with snapshot'
    (proof_record.py:170-175). Seen live on scripts/todo_landing_check.py."""
    root = tmp_path / "copy"
    root.mkdir()
    record.access_set(root, set(), [(str(root / "."), str(root))])


def test_break_b1d_live_trace_of_trivial_pytest_suite_is_complete(tmp_path):
    """End to end: the recorder, run live under strace on a one-test pytest suite, must give
    status 'complete'. On the package as delivered it is 'ineligible' (B1a/B1b), so no main
    proof can ever publish a qualifying map."""
    if not ptrace_works():
        pytest.skip("strace/ptrace unavailable on this host (the build sandbox case)")
    root = tmp_path / "copy"
    write(root, "tests/test_trivial.py", "def test_ok():\n    assert True\n")
    suite = record.Suite("py", "tests/test_trivial.py")
    outcome, evidence = record.invoke(root, suite, tmp_path / "log", 120,
                                      {"tests/test_trivial.py"}, ("p", "BASE", suite.key),
                                      recording=True)
    assert outcome.status == "pass"
    assert evidence["status"] == "complete", evidence.get("reason")


# --- B2: the main-red data file is git-ignored -------------------------------------------

def test_break_b2_main_red_file_is_not_gitignored():
    """.gitignore:41 '*.json' ignores scripts/proof_main_reds.json. 'git add -A' after
    'git apply' leaves it out; on main the runner then fails at proof_select_measured.py:436
    and proof_record.py:628 (FileNotFoundError, every proof blocked)."""
    ignored = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", "--no-index",
                              "scripts/proof_main_reds.json"])
    assert ignored.returncode == 1, "scripts/proof_main_reds.json is ignored by .gitignore"


# --- B3: the one seeded main-red entry does not match the red it describes ---------------

def test_break_b3_seeded_registry_entry_matches_current_failure_text():
    """The seeded entry (scripts/proof_main_reds.json:10-12) is the 2026-12-02 text from a
    14-test run. The current source (tests/test_registry_ll_register.py:308-310) appends
    ' (the code commit descends from W3)' when the commit descends from W3, which is the case
    on main (d2 proof 2026-12-14: '1 failed, 8 passed' both copies; live on the Kamrui the
    junit message carries the suffix). The entry can never match, so this listed red is
    escalated as 'identical unlisted red' with an owner notice."""
    reds = measured.approved_reds(REPO / "scripts/proof_main_reds.json")
    key = record.Suite("py", "tests/test_registry_ll_register.py").key
    (failures,) = reds[key]
    (_, message), = failures
    assert message.endswith("(the code commit descends from W3)"), message


# --- B4: the owner-recorded admission_stall red is absent ---------------------------------

def test_control_b4_default_parser_reads_admission_stall_output():
    """Control: d7b's default script parser (proof_record.py:419-433) turns the
    admission_stall battery's output format (tests/test_s172_admission_stall.py:549-576)
    into exactly the owner-recorded failure, so an entry would be matchable."""
    output = ("=" * 78 + "\nS172 L-4 STAGING-ADMISSION STALL\n" + "=" * 78 + "\n"
              "  [PASS] G-A (1s): ok\n  [FAIL] G-SCOPE (0s): Fail: added ['validate_skip_delivery'] removed []\n"
              "MUTANTS (each must turn its gate RED)\n  [RED (detected)] MU1: x\n"
              "GATES 1/2  MUTANTS 1/1 detected\n"
              "--- FAIL G-SCOPE\nFail: added ['validate_skip_delivery'] removed []\n"
              "COMPLETION SENTINEL: FAIL\n")
    outcome = record.script_outcome(output, 1)
    assert outcome.status == "red" and outcome.failures == ADMISSION_FAILURE


def test_break_b4_admission_stall_red_is_on_the_main_red_list():
    """Owner 2026-12-15 13:48: the admission_stall G-SCOPE red is on record, identical in
    BASE and NEW. scripts/proof_main_reds.json has no entry for it, so a d7b proof that
    selects it escalates it as an unlisted red (owner rule 1, last sentence) instead of
    recording a main red."""
    reds = measured.approved_reds(REPO / "scripts/proof_main_reds.json")
    assert ADMISSION_FAILURE in reds.get(ADMISSION, ())


# --- B5: a listed main red in a script form blocks map publication forever ------------------

def _artifacts(folder, key, py):
    suite = folder / record.digest(key.encode())
    for name in ("command.log", "kernel.log", "outcome.json", "audit/1-1.jsonl"):
        write(suite, name, "x")
    if py:
        write(suite, "pytest.xml", "x")


def test_break_b5_listed_script_red_with_empty_pytest_twin_can_publish(tmp_path):
    """The inventory runs admission_stall both as pytest (collects nothing: rc 5, 'empty',
    suite_list.txt:119) and as a script (suite_list_scripts.txt:46). publish()
    (proof_record.py:651-664) accepts an expected-empty pytest row only when its script twin
    PASSES. With the script twin a listed main red (owner rule 1), the empty pytest row is
    never 'checked', so no main proof can publish a qualifying map."""
    folder = tmp_path / "BASE"
    inventory = {ADMISSION_PY: {"empty": True}, ADMISSION: {}}
    complete = {"status": "complete", "dependencies": []}
    results = {
        ADMISSION_PY: (record.Outcome("empty", 0, rc=5), complete),
        ADMISSION: (record.Outcome("red", 12, failures=ADMISSION_FAILURE, rc=1), complete),
    }
    _artifacts(folder, ADMISSION_PY, True)
    _artifacts(folder, ADMISSION, False)
    metadata = {"proof": "p", "copy": "BASE", "kind": "main-full", "commit": "0" * 40,
                "package": None, "identity": {}}
    pin = record.publish(folder, metadata, inventory, results, {ADMISSION: [ADMISSION_FAILURE]})
    assert pin is not None


# --- B6: a non-test module under tests/attack_*/ gets the new-test exception -------------

def test_break_b6_new_non_test_module_in_attack_dir_is_full(tmp_path):
    """Owner 2026-12-15 13:21 item 2: FULL still applies to any new non-test Python module.
    new_test() (proof_select_measured.py:269-274) accepts ANY .py under tests/attack_*/.
    tests/attack_old/utils.py (not a pytest test module name) gets NARROW. Measured on the
    Kamrui: with it added, an existing tests/attack_old/test_old.py that does 'import utils'
    goes from 1 passed to 1 failed (pytest prepend import mode puts tests/attack_old on
    sys.path), while the helper's own explicit invocation passes; the selector does not
    select test_old.py."""
    base, new = tmp_path / "BASE", tmp_path / "NEW"
    for name in ("utils/__init__.py", "tests/__init__.py", "tests/attack_old/test_old.py",
                 measured.CORE_LIST, "tests/test_core.py"):
        write(base, name, "x = 1\n")
    shutil.copytree(base, new)
    write(new, "tests/attack_old/utils.py", "def test_helper_ok():\n    pass\n")
    old, current = measured.snapshot(base), measured.snapshot(new)
    changes = measured.changes_between(old, current)
    core = {record.Suite("py", "tests/test_core.py").key}
    plan, _ = measured.select(base, new, old, current, changes, core,
                              lambda: {"suites": {}})
    assert plan["mode"] == "FULL", plan


def test_control_b6_new_attack_test_module_stays_narrow(tmp_path):
    """Control: a real new test module under tests/attack_*/ keeps the owner exception."""
    base, new = tmp_path / "BASE", tmp_path / "NEW"
    for name in (measured.CORE_LIST, "tests/test_core.py"):
        write(base, name, "x = 1\n")
    shutil.copytree(base, new)
    write(new, "tests/attack_new/test_new.py", "def test_ok():\n    pass\n")
    old, current = measured.snapshot(base), measured.snapshot(new)
    plan, _ = measured.select(base, new, old, current, measured.changes_between(old, current),
                              {record.Suite("py", "tests/test_core.py").key},
                              lambda: {"suites": {}})
    assert plan["mode"] == "NARROW"
