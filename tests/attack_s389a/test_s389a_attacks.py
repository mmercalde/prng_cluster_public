"""s389a re-attack on d7b fix round 1. Each test is a BREAK stated in
docs/drafts/d7b_measured_selection_20261214/REATTACK_s389a.md; it fails on the package as delivered."""

from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import proof_record as record  # noqa: E402
import proof_select_measured as measured  # noqa: E402


def write(root, name, contents=""):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)


def test_break_b6b_test_named_helper_that_shadows_an_existing_import_selects_that_suite(tmp_path):
    """Owner 14:35 B6: a helper under tests/ that a suite opens selects that suite.
    The fix (proof_select_measured.py:269-275, 301-306) decides by FILE NAME: an added
    tests/attack_old/test_shared_helper.py keeps the new-test exception, so the plan is NARROW
    with only the new file and core. The repository already imports test-named modules as
    helpers (tests/attack_s304a/test_attack_s304a_run.py:15-16, tests/attack_s293a/
    test_s293a_attacks.py:16-18, tests/test_walk_forward_gate_a42d_s109r.py:21-23).
    Here the existing tests/attack_old/test_old.py imports test_shared_helper (found in tests/
    in BASE); the added file shadows it, test_old goes pass -> red, and it is not selected.
    The BASE kernel map cannot carry the ENOENT lookup, so the measured map cannot help."""
    base, new = tmp_path / "BASE", tmp_path / "NEW"
    for tree in (base, new):
        write(tree, measured.CORE_LIST, "| Suite |\n|---|\n| `tests/test_core.py` |\n")
        write(tree, "tests/test_core.py", "def test_core():\n    pass\n")
        write(tree, "tests/__init__.py")
        write(tree, "tests/test_shared_helper.py", "VALUE = 1\n\ndef test_shared():\n    pass\n")
        write(tree, "tests/attack_old/test_old.py",
              "import sys, pathlib\n"
              "sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))\n"
              "import test_shared_helper as H\n\ndef test_old():\n    assert H.VALUE == 1\n")
    write(new, "tests/attack_old/test_shared_helper.py", "VALUE = 2\n\ndef test_new_ok():\n    pass\n")
    old, current = measured.snapshot(base), measured.snapshot(new)
    suite = record.Suite("py", "tests/attack_old/test_old.py")
    core = {record.Suite("py", "tests/test_core.py").key}
    measured_map = {"suites": {suite.key: {"recorder": {"dependencies": [
        "tests/__init__.py", "tests/attack_old/test_old.py", "tests/test_shared_helper.py"]}}}}
    plan, _ = measured.select(base, new, old, current, measured.changes_between(old, current),
                              core, lambda: measured_map)
    runs = measured.run_pair({"BASE": base, "NEW": new}, tmp_path / "runs", {suite.key},
                             {"BASE": old, "NEW": current}, set(), 60, "s389a", recording=False)
    assert runs["BASE"][suite.key][0].status == "pass"
    assert runs["NEW"][suite.key][0].status == "red"
    assert plan["mode"] == "FULL" or suite.key in plan["suites"], plan


# Verbatim tail of the live script run on the Kamrui (s389a, 2026-12-15, BASE and NEW identical):
# ~/s389a_scratch/b4plain/{BASE,NEW}/<digest>/command.log lines 21-24.
ADMISSION_LIVE_TAIL = ("GATES 10/11  MUTANTS 4/4 detected\n"
                       "--- FAIL G-SCOPE\n"
                       "Fail: added ['validate_skip_delivery'] removed []\n"
                       "COMPLETION SENTINEL: FAIL\n")


def test_break_b4b_listed_admission_stall_message_matches_the_real_script_output():
    """Owner 14:35 B4: admission_stall listed 'with its exact message'. The battery formats every
    failed gate as f"{type(e).__name__}: {e}" (tests/test_s172_admission_stall.py:113), and G-SCOPE
    raises Fail (:78), so the real message is "Fail: added ['validate_skip_delivery'] removed []"
    on every host. The entry (scripts/proof_main_reds.json:43-44) omits "Fail: ", copied from the
    owner record's summary line. Live on the Kamrui, BASE and NEW both gave the prefixed text and
    compare() escalated it as an unlisted red with an owner notice, so the entry never matches,
    and publish() can never accept the admission_stall rows (B5 is defeated in practice)."""
    key = record.Suite("sc", "tests/test_s172_admission_stall.py").key
    outcome = record.script_outcome(ADMISSION_LIVE_TAIL, 1)
    assert outcome.status == "red" and outcome.count == 15
    reds = measured.approved_reds(REPO / "scripts/proof_main_reds.json")
    verdict = measured.compare({key}, {key: outcome}, {key: outcome}, {key: (15, 0)}, set(), reds)
    assert not verdict["full_reasons"], verdict
    assert [row["suite"] for row in verdict["main_reds"]] == [key]
