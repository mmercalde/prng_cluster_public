"""s396a re-attack of d7b fix round 2. test_break_* fail on the package as delivered;
test_held_* are controls that pass. CPU only, no subprocess."""

from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import proof_record as record  # noqa: E402
import proof_select_measured as measured  # noqa: E402

STEP0 = record.Suite("sc", "tests/test_step0_trse_repair.py").key
D2 = (REPO / "docs/drafts/d7b_measured_selection_20261214/attack_inputs/D7B_CORE_REDS_FROM_D2.txt").read_text()
GATE = re.search(r"(?m)^MATCH gate: (.*)$", D2)[1]
ROWS = [line for line in D2.splitlines() if line.startswith(f"  [FAIL ] {GATE}  — ")]
ROOTS = [row.rsplit(" --undo-interrupted ", 1)[1].split("/step0_trse_repair_")[0] for row in ROWS]
HYG = "  [PASS ] HYGIENE repo and main tree unchanged  — clean"
REDS = measured.approved_reds(REPO / "scripts/proof_main_reds.json")


def outcome(rows, temp_root, extra=""):
    fails = sum(r.startswith("  [FAIL ]") for r in rows)
    text = ("Step 0 TRSE repair suite — ROOT=/tree BASE=5c0e8d2 TMP=/tmp/input\n" + "\n".join(rows)
            + "\n" + extra + f"{len(rows) - fails}/{len(rows)} passed\nCOMPLETION SENTINEL: "
            + ("FAIL" if fails else "PASS") + "\n")
    out = record.script_outcome(text, int(bool(fails)))
    if out.failures:
        record.normalize_failures(out, Path("/nonexistent-copy"), script_temp=Path(temp_root))
    return out


def verdict(a, b, count=2):
    return measured.compare({STEP0}, {STEP0: a}, {STEP0: b}, {STEP0: (count, 0)}, set(), REDS)


BASE = outcome([ROWS[0], HYG], ROOTS[0])


def test_held_control_d2_pair_matches_as_listed_main_red():
    v = verdict(BASE, outcome([ROWS[1], HYG], ROOTS[1]))
    assert not v["full_reasons"] and v["main_reds"]


def test_break_a5_hint_to_a_different_run_under_the_temp_root_is_absorbed():
    # NEW names the wrong run folder (T2, the precondition-stop run, not the killed T1).
    # Undoing T2 is a different behaviour; the <TMP> mask absorbs every path below TMPDIR.
    wrong = ROWS[1].replace("step0_landing_refresh_T1", "step0_landing_refresh_T2")
    assert wrong != ROWS[1]
    v = verdict(BASE, outcome([wrong, HYG], ROOTS[1]))
    assert v["full_reasons"], "a hint to a different run folder matched the listed L-kill red"


def test_break_a5_continuation_lines_of_a_gate_detail_are_not_compared():
    # The L-kill detail is so2[-900:], multi-line stdout. STEP0_GATE keeps only the first
    # line; new text on later lines (here a new error) never reaches the matcher.
    new = outcome([ROWS[1], HYG], ROOTS[1],
                  extra="Traceback: history.json deleted by the rerun (NEW behaviour)\n")
    assert new.status == "red"
    v = verdict(BASE, new)
    assert v["full_reasons"], "a NEW-only error on the detail's next line matched the listed red"


def test_break_a1_listed_red_that_vanishes_is_an_improvement_without_the_gate_passing():
    # NEW drops the failing L-kill gate and adds a different passing gate; count unchanged.
    new = outcome(["  [PASS ] L-new some other gate  — ok", HYG], ROOTS[1])
    assert new.status == "pass" and new.count == 2
    v = verdict(BASE, new)
    assert v["full_reasons"] or not v["improvements"], (
        "listed red recorded as an improvement although the listed gate never ran in NEW")


def test_held_a5_ansi_codes_escalate():
    for row in (ROWS[1].replace("'Interrupted run'", "\x1b[31m'Interrupted run'\x1b[0m"),
                ROWS[1].replace("--undo-interrupted ", "--undo-interrupted \x1b[1m"),
                ROWS[1] + "\x1b[0m"):
        v = verdict(BASE, outcome([row, HYG], ROOTS[1]))
        assert v["full_reasons"] and not v["main_reds"], repr(row[-60:])


def test_held_a5_same_gate_and_tail_with_different_count_escalates():
    new = outcome([ROWS[1], "  [PASS ] L-new extra gate  — ok", HYG], ROOTS[1])
    v = verdict(BASE, new)
    assert v["full_reasons"] and any("count" in r for r in v["full_reasons"])


def test_held_a5_two_reds_where_one_is_listed_escalate():
    other = "  [FAIL ] K9-other landing gate  — boom"
    both = outcome([ROWS[1], other, HYG], ROOTS[1])
    v = measured.compare({STEP0}, {STEP0: outcome([ROWS[0], other, HYG], ROOTS[0])}, {STEP0: both},
                         {STEP0: (3, 0)}, set(), REDS)
    assert v["full_reasons"] and not v["main_reds"]
    v = measured.compare({STEP0}, {STEP0: outcome([ROWS[0], "  [PASS ] K9-other landing gate  — ok", HYG],
                                                  ROOTS[0])}, {STEP0: both}, {STEP0: (3, 0)}, set(), REDS)
    assert v["full_reasons"] and not v["main_reds"]


def test_held_a5_listed_base_red_becomes_a_different_red_in_new():
    other = outcome(["  [FAIL ] " + GATE + "  — not killed: rc 0", HYG], ROOTS[1])
    v = verdict(BASE, other)
    assert v["full_reasons"] and not v["main_reds"] and not v["improvements"]
