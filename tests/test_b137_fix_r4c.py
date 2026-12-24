#!/usr/bin/env python3
"""tests/test_b137_fix_r4c.py -- [s672a] B137 round 4, the two BREAKs of attack s661a (ruling 2026-12-23 2:22 PM). CPU
only. No GPU, rig, network or real draw; every fixture is synthetic. Nothing here measures hit rate.

REAL: run_step3_full_scoring.sh end to end, and the rig-check block of both step scripts, cut out of the shipped files.
FAKE: ssh, scp.

  B1  A sha256 field that is not exactly the expected characters is a failed check, a space or a line end in it
      included. If this breaks: a rig that showed other draws in a damaged line is accepted after a clean answer, its rows
      are merged and Step 3 ends with exit 0. Only a line in which the reply broke off, all characters right, is no answer.
  B2  A line printed before the probe's first line (a login text) is not a reply line, also when it starts with the
      reply's marker. If this breaks: a healthy rig with such a text costs the whole run.
  test_mutant_r4c: each part of the rule, broken alone, turns its own test red with its own words.

    python3 -B -m pytest -q tests/test_b137_fix_r4c.py
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b137_fix_r4b as R4B                # noqa: E402
R4, REPO, STEP2, STEP3 = R4B.R4, R4B.REPO, R4B.STEP2, R4B.STEP3
SRC, HOLD, OTHER, NAME, HNAME, UNREADABLE = R4B.SRC, R4B.HOLD, R4B.OTHER, R4B.NAME, R4B.HNAME, R4B.UNREADABLE
P, T, H, SIL, REAL = R4B.P, R4B.T, R4B.H, R4B.SIL, R4B.REAL

# ------------------------------------------------------------------------------ end to end, the check after the jobs
_ANCHOR = '    silence)          exit 255 ;;\n'
assert R4B.SSH.count(_ANCHOR) == 1
SSH = R4B.SSH.replace(_ANCHOR, _ANCHOR + r'''    byte_*)           # byte_WHAT_WHICH_POS: the whole train line, the sha256 character at POS replaced; then the reply breaks off
                      IFS=_ read -r _ what which pos <<< "$mode"; [ "$which" = right ] && t=$real || t=$bad
                      t=$(printf '%s\n' "$t" | /bin/grep train_history); c=' '; [ "$what" = space ] || c=$'\n'
                      echo S109F_READY; printf '%s%s%s\n' "${t:0:$((10 + pos))}" "$c" "${t:$((11 + pos))}"; exit 255 ;;
    text_sha)         echo "S109F_SHA is my name"; printf '%s\n' "$real"; exit 0 ;;
    text_missing_cut) echo "S109F_MISSING x"; echo S109F_READY; t=$(printf '%s\n' "$real" | /bin/grep train_history); printf '%s' "${t:0:40}"; exit 255 ;;
''')
E2E = {     # name: (replies of rigA, exit, value of rigA)
    "space_first_other_draws_then_clean": (["byte_space_other_0", REAL], 3, "mismatch"),        # B1
    "line_end_first_other_draws_then_clean": (["byte_end_other_0", REAL], 3, "mismatch"),       # B1
    "space_first_other_draws_then_silence": (["byte_space_other_0", SIL], 3, "mismatch"),       # B1
    "space_inside_right_draws_then_clean": (["byte_space_right_30", REAL], 3, "mismatch"),      # B1
    "text_like_a_file_line_each_time": (["text_sha"], 0, "matched"),                            # B2
    "text_like_a_file_line_then_right_cut_then_clean": (["text_missing_cut", REAL], 0, "matched"),   # B2
}


@pytest.mark.parametrize("case", list(E2E))
def test_e2e(case, tmp_path, monkeypatch):
    monkeypatch.setattr(R4, "SSH", SSH)
    monkeypatch.setitem(R4.F5, case, (*E2E[case], E2E[case][1] == 3))
    R4.check_reply(tmp_path, case)


# ------------------------------------------------------------------------------------------- the reader alone
def put(d, k, c):
    return d[:k] + c + d[k + 1:]


R, X = "S109F_READY\n", OTHER[:30]
# group: {what: (the whole reply, the check fails)}; ssh exits 255
RULE = {
    "space": {(w, k, e): (R + P + put(d, k, " ") + e, True) for w, d in (("right", SRC), ("other", OTHER)) for k in range(64)
              for e in (f" {NAME}\n", f" {NAME}\n{H}S109F_END\n", "")},
    "space_last": {k: (R + P + SRC[:k] + " ", True) for k in range(64)},
    "line_end": {(w, k, e): (R + P + put(d, k, "\n") + e, True) for w, d in (("right", SRC), ("other", OTHER)) for k in range(64)
                 for e in (f" {NAME}\n", f" {NAME}\n{H}S109F_END\n")},
    "line_end_last": {k: (R + P + SRC[:k] + "\n", True) for k in range(64)},
    "other_bytes": {(k, b): (R + P + put(SRC, k, b) + f" {NAME}\n", True) for k in (0, 30, 63) for b in "\t\r\0*?[\\é"},
    "too_short_with_name": {k: (R + P + SRC[:k] + f" {NAME}\n", True) for k in (0, 1, 30, 63)},
    "holdout": {"space": (R + T + P + put(HOLD, 30, " ") + f" {HNAME}\n", True), "line_end": (R + T + P + put(HOLD, 30, "\n") + f" {HNAME}\n", True)},
    "cut_right": {k: (R + P + SRC[:k], False) for k in range(64)},
    "ended_but_exit_255": {"whole": (R + T + H + "S109F_END\n", False)},
    "text_sha_first": {"whole": (P + "is my name\n" + R + T + H + "S109F_END\n", False), "cut": (P + "is my name\n" + R + P + SRC[:30], False),
                       "empty": (P + "\n" + R + T, False), "named": (P + f"0123 {NAME}\n" + R, False)},
    "text_missing_first": {"cut": ("S109F_MISSING x\n" + R + P + SRC[:30], False)},
    "text_then_not_ready": {"cut": (P + "is my name\nS109F_NOREADY\n" + P + SRC[:30], False), "nodir": (P + "is my name\nS109F_NODIR\n", False)},
    # the text rule hides no evidence
    "text_then_other_draws": {"cut": (P + "is my name\n" + R + P + X, True)},
    "first_line_damaged": {"cut": ("S109F_REA?Y\n" + P + X, True)},
    "first_line_twice": {"cut": (R + P + X + "\n" + R, True)},
}


def check_rule(tmp, group, src=None):
    for loc in ("C.UTF-8", "C"):
        got = R4.read_replies(tmp, {k: v[0].encode() for k, v in RULE[group].items()}, src=src, locale=loc)
        for k, x in got.items():
            bad = [y for y in x[1:] if ": sha256 " in y and UNREADABLE in y]
            assert x and x[0].startswith("UNAVAILABLE:") and len(bad) == len(x) - 1 and bool(bad) is RULE[group][k][1], f"{group} {k}: {x}"


@pytest.mark.parametrize("script", [STEP2, STEP3])
@pytest.mark.parametrize("group", list(RULE))
def test_rule(group, script, tmp_path):
    check_rule(tmp_path, group, (REPO / script).read_text())


# ------------------------------------------------------------ the block before the jobs, called as the steps call it
BEFORE = {      # name: (rigA's reply, ssh exit, rigA is given jobs)
    "text_like_a_file_line": (P + "is my name\n" + R4B.GOOD, 0, True),
    "text_like_a_file_line_other_draws": (P + "is my name\n" + R4B.GOOD.replace(SRC, OTHER), 0, False),
    "space_in_the_digest": (R4B.GOOD.replace(SRC, put(SRC, 30, " ")), 0, False),
    "line_end_in_the_digest": (R4B.GOOD.replace(SRC, put(SRC, 30, "\n")), 0, False),
}


@pytest.mark.parametrize("script", [STEP2, STEP3])
@pytest.mark.parametrize("case", list(BEFORE))
def test_before_the_jobs(case, script, tmp_path, monkeypatch):
    monkeypatch.setitem(R4B.BEFORE, case, BEFORE[case])
    R4B.test_before_the_jobs(case, script, tmp_path)


# ------------------------------------------------------------------------------------------------- mutants
_CUT, _FIRST = '"$eof" -eq 1 && "$want" == "${line#S109F_SHA }"* ) ]]', '{ begun=1; k=0; short=""; }'
MUTANTS = [     # name, old, new, the group that must turn red
    ("a_line_end_is_a_cut", _CUT, '"$want" == "${line#S109F_SHA }"* ) ]]', "line_end"),
    ("a_last_line_end_is_a_cut", _CUT, '"$want" == "${line#S109F_SHA }"* ) ]]', "line_end_last"),
    ("compared_up_to_the_space", _CUT, '"$eof" -eq 1 && "$want" == "$got"* ) ]]', "space"),
    ("a_last_space_is_a_cut", _CUT, '"$eof" -eq 1 && "$want" == "$got"* ) ]]', "space_last"),
    ("end_mark_not_put", '$(ssh "$node" "$probe" 2>/dev/null || rc=$?; printf %s "$eot"; ', '$(ssh "$node" "$probe" 2>/dev/null || rc=$?; ', "cut_right"),
    ("exit_code_lost", '$(ssh "$node" "$probe" 2>/dev/null || rc=$?; printf %s "$eot"; exit "$rc")', '$(ssh "$node" "$probe" 2>/dev/null || rc=$?; printf %s "$eot"; exit 0)', "ended_but_exit_255"),
    ("text_is_evidence", _FIRST, "{ begun=1; k=0; }", "text_sha_first"),
    ("text_is_counted", _FIRST, '{ begun=1; short=""; }', "text_missing_first"),
    ("only_ready_starts_a_reply", "S109F_@(READY|NOREADY|NODIR) ]] ||", "S109F_READY ]] ||", "text_then_not_ready"),
    ("every_ready_clears", '[[ "$begun" -eq 1 || "$line" != S109F_@', '[[ "$line" != S109F_@', "first_line_twice"),
    ("no_first_line_no_evidence", 'odd="$odd${short:+', '[ "$begun" -eq 1 ] || short=""; odd="$odd${short:+', "first_line_damaged"),
]


@pytest.mark.parametrize("name,old,new,group", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant_r4c(name, old, new, group, tmp_path):
    src = (REPO / STEP3).read_text()
    if src.count(old) != 1:
        raise RuntimeError(f"{name}: anchor found {src.count(old)} times")
    try:
        check_rule(tmp_path, group, src.replace(old, new))
    except AssertionError as e:
        assert str(e).startswith(f"{group} "), f"{name}: red, but not for its own words: {str(e)[:600]}"
        return
    raise AssertionError(f"mutant {name} survived {group}")
