#!/usr/bin/env python3
"""tests/test_b137_fix_r4b.py -- [s634a] B137, round 4 completed (ruling 2026-12-23 10:40 AM). CPU only. No GPU, rig,
network or real draw; every fixture is synthetic. Nothing here measures hit rate.

REAL: run_step3_full_scoring.sh end to end (harness of tests/test_b137_dead_rig.py), and the rig-check block of both step
scripts, cut out of the shipped files. FAKE: ssh, scp.

  1  R-SAME: Step 2 has Step 3's block again (tests/test_step2_recheck_inputs_s109f.py compares them). Here: what that
     changes in Step 2. A reply cut right after a space no longer passes the rig (attack s626a, A1).
  2  A reply line "S109F_SHA ..." whose sha256 is not whole: the characters received differ from the expected sha256 at
     any position -> failed check, exit 3, like a full wrong sha256 (attack A2, and the damaged character); all of them
     agree so far -> no answer, as before. A line that is not in the reply's format is ignored, as before.
     [s672a; ruling 2:22 PM] No answer only while the reply broke off in that line: a short sha256 followed by a space, a
     name or a line end is a failed check (tests/test_b137_fix_r4c.py).
  test_mutant_r4b: each part of the rule, broken alone, turns its own test red with its own words.

    python3 -B -m pytest -q tests/test_b137_fix_r4b.py
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b137_fix_r4 as R4                  # noqa: E402
B, R3, REPO = R4.B, R4.R3, R4.REPO
SRC, HOLD, OTHER, NAME, UNREADABLE = R4.SRC, R4.HOLD, R4.OTHER, R4.NAME, R4.UNREADABLE
STEP2, STEP3 = "run_scorer_meta_optimizer.sh", R4.SCRIPT
HNAME = "holdout_history.json"

# ------------------------------------------------------------------------------ end to end, the check after the jobs
_ANCHOR = '    silence)          exit 255 ;;\n'
assert R4.SSH.count(_ANCHOR) == 1
SSH = R4.SSH.replace(_ANCHOR, _ANCHOR + r'''    flip_*)           # flip_POS_LEN: LEN characters of the right train sha256, the one at POS replaced; then cut
                      IFS=_ read -r _ pos len <<< "$mode"; t=$(printf '%s\n' "$real" | /bin/grep train_history); d=${t:10:$len}
                      c=0; [ "${d:$pos:1}" != 0 ] || c=1; echo S109F_READY; printf 'S109F_SHA %s' "${d:0:$pos}$c${d:$((pos+1))}"; exit 255 ;;
    damaged_*)        # the whole train line with one unreadable byte inside the sha256, and nothing after it
                      [ "$mode" = damaged_right ] && t=$real || t=$bad; t=$(printf '%s\n' "$t" | /bin/grep train_history)
                      echo S109F_READY; printf '%s\xff%s\n' "${t:0:40}" "${t:41}"; exit 255 ;;
    holdout_in_digest) printf '%s\n' "$real" | /bin/grep -v 'holdout\|^S109F_END'; printf '%s' "S109F_SHA ${Q6_BAD:0:20}"; exit 255 ;;
    login_then_cut)   echo "Welcome to rigA, last login 0123abcd"; echo S109F_READY; exit 255 ;;
''')
SIL, REAL = R4.SIL, R4.REAL
E2E = {     # name: (replies of rigA, exit, value of rigA)
    "other_draws_cut_in_digest_then_clean": ([f"cut_after_{R4.PFX + 30}", REAL], 3, "mismatch"),       # attack A2
    "other_draws_cut_in_digest_then_silence": ([f"cut_after_{R4.FULL - 1}", SIL], 3, "mismatch"),      # attack A2
    "damaged_character_other_draws_then_clean": (["damaged_other", REAL], 3, "mismatch"),              # attack, NEW case
    "damaged_character_right_draws_then_clean": (["damaged_right", REAL], 3, "mismatch"),
    "last_received_character_differs": (["flip_29_30", REAL], 3, "mismatch"),
    "holdout_cut_in_digest_then_clean": (["holdout_in_digest", REAL], 3, "mismatch"),
    "empty_digest_then_clean": ([f"cut_after_{R4.PFX}", REAL], 0, "matched"),
    "login_text_then_silence": (["login_then_cut", SIL], 0, "no_answer"),
}


@pytest.mark.parametrize("case", list(E2E))
def test_e2e(case, tmp_path, monkeypatch):
    monkeypatch.setattr(R4, "SSH", SSH)
    monkeypatch.setitem(R4.F5, case, (*E2E[case], E2E[case][1] == 3))
    R4.check_reply(tmp_path, case)


# ------------------------------------------------------------------------------------------- the reader alone
def flip(d, k):
    return d[:k] + ("0" if d[k] != "0" else "1") + d[k + 1:]


def upper(d):
    """The digest up to and with its first letter, that letter in upper case."""
    i = re.search("[a-f]", d).start()
    return d[:i] + d[i].upper()


P, T, H = "S109F_SHA ", f"S109F_SHA {SRC} {NAME}\n", f"S109F_SHA {HOLD} {HNAME}\n"
k0 = next(i for i in range(64) if SRC[i] != HOLD[i]) + 1            # characters until the two sources differ
# group: {what: (the reply after S109F_READY, the check fails)}; ssh exits 255
RULE = {
    "agrees": {n: (P + SRC[:n], False) for n in range(1, 64)},
    "first": {n: (P + flip(SRC, 0)[:n], True) for n in range(1, 64)},
    "middle": {n: (P + flip(SRC, n // 2)[:n], True) for n in range(3, 64)},
    "last": {n: (P + flip(SRC, n - 1)[:n], True) for n in range(1, 64)},
    "empty": {"cut": (P, False), "second": (T + P, False), "named": (P + " " + NAME + "\n", True)},
    "upper": {"train": (P + upper(SRC), True), "holdout": (T + P + upper(HOLD), True)},
    "which_file": {"holdout": (T + P + HOLD[:k0], False), "trains_digest_for_holdout": (T + P + SRC[:k0], True),
                   "holdouts_digest_for_train": (P + HOLD[:k0], True)},
    "train_missing": {"holdout": (f"S109F_MISSING {NAME}\n" + P + HOLD[:k0], False)},
    "named": {"holdout_first": (P + f"{HOLD[:63]} {HNAME}\n", True), "holdout_wrong": (P + f"{SRC[:63]} {HNAME}\n", True),
              "damaged": (P + f"{SRC[:30]}?{SRC[31:]} {NAME}\n", True), "damaged_name_cut": (P + f"{SRC[:30]}?{SRC[31:]} trai", True)},
    "one_line_too_many": {"cut": (T + H + P + "0", True)},
    "not_a_reply_line": {i: (x, False) for i, x in enumerate(
        ["Welcome to rigA", "0123abcd", "S109F_SHA", "S109F_SH", " " + P + "0", "note: " + P + "0", "S109F_MISSING train_hi",
         f"Last login\nS109F_READY\n{T}"])},
}


def check_rule(tmp, group, src=None):
    for loc in ("C.UTF-8", "C"):
        got = R4.read_replies(tmp, {k: b"S109F_READY\n" + v[0].encode() for k, v in RULE[group].items()}, src=src, locale=loc)
        for k, x in got.items():
            assert x[0].startswith("UNAVAILABLE:") and len(x) == 1 + RULE[group][k][1] and all(
                ": sha256 " in y and UNREADABLE in y for y in x[1:]), f"{group} {k}: {x}"
            if group == "named":        # the message names the expected sha256 of the file on the line
                assert f"how the source's {(HOLD if k.startswith('holdout') else SRC)[:12]} goes" in x[1], f"{group} {k}: {x}"


@pytest.mark.parametrize("script", [STEP2, STEP3])
@pytest.mark.parametrize("group", list(RULE))
def test_rule(group, script, tmp_path):
    check_rule(tmp_path, group, (REPO / script).read_text())


# ------------------------------------------------------------ the block before the jobs, called as the steps call it
BLOCK = r'''set -euo pipefail
verify_ramdisk_files() { :; }
ssh() { cat "$W/reply"; return "$REPLY_RC"; }
source "$W/block.sh"
RAMDISK_DIR=$W/rd; _RAMDISK_VERIFIED_NODES="localhost rigA"; _RAMDISK_DOWN_NODES=""
rc=0; if ! ramdisk_use_recheck T "$W/src/train_history.json" "$W/src/holdout_history.json"; then rc=1; fi
echo "RC=$rc V=[$_RAMDISK_VERIFIED_NODES] D=[${_RAMDISK_DOWN_NODES# }]"
'''
GOOD = f"S109F_READY\n{T}{H}S109F_END\n"
BEFORE = {      # name: (rigA's reply, ssh exit, rigA is given jobs)
    "cut_after_the_word_and_space": ("S109F_READY\n" + P, 255, False),                    # attack A1
    "cut_after_the_digest_and_space": (f"S109F_READY\n{P}{OTHER} ", 255, False),          # attack A1
    "other_digest_first_then_the_right_one": (GOOD.replace(T, T.replace(SRC, OTHER) + T), 0, False),
    "login_text_with_a_full_digest": (f"build {OTHER}\n{GOOD}", 0, False),
    "cut_in_digest_agrees": ("S109F_READY\n" + P + SRC[:30], 255, False),
    "whole": (GOOD, 0, True),
    "plain_login_text": ("Welcome to rigA\n" + GOOD, 0, True),
}


@pytest.mark.parametrize("script", [STEP2, STEP3])
@pytest.mark.parametrize("case", list(BEFORE))
def test_before_the_jobs(case, script, tmp_path):
    reply, rc, kept = BEFORE[case]
    text = (REPO / script).read_text()
    (tmp_path / "block.sh").write_text(text[text.index("# >>> s109f ramdisk_use_recheck"):text.index("# <<< s109f ramdisk_use_recheck")])
    for d in ("rd", "src"):
        (tmp_path / d).mkdir()
        (tmp_path / d / NAME).write_bytes(b"train")
        (tmp_path / d / HNAME).write_bytes(b"holdout")
    (tmp_path / "rd" / ".ready").write_text("")
    (tmp_path / "reply").write_text(reply)
    p = subprocess.run(["bash", "-c", BLOCK], capture_output=True, text=True, timeout=60,
                       env=dict(os.environ, W=str(tmp_path), REPLY_RC=str(rc)))
    out = p.stdout + p.stderr
    assert "bad array subscript" not in out and "unbound variable" not in out, out
    assert ("RC=0 V=[localhost rigA] D=[]" if kept else "RC=0 V=[localhost] D=[rigA]") in out, out
    assert ("rigA: 2 copies match" in out) is kept, out


# ------------------------------------------------------------------------------------------------- mutants
_CMP = '"$want" == "${line#S109F_SHA }"* ) ]] ||'
MUTANTS = [     # name, old, new, the group that must turn red
    ("rule_off", _CMP, "1 == 1 ) ]] ||", "first"),
    ("agreeing_prefix_fails", _CMP, '"$want" == "$got" ) ]] ||', "agrees"),
    ("first_character_not_compared", _CMP, '"${want:1}" == "${got:1}"* ) ]] ||', "first"),
    ("only_the_first_character_compared", _CMP, '"$want" == "${got:0:1}"* ) ]] ||', "middle"),
    ("last_received_character_not_compared", _CMP, '"$want" == "${got%?}"* ) ]] ||', "last"),
    ("empty_digest_fails", _CMP, '-n "$got" && "$want" == "$got"* ) ]] ||', "empty"),
    ("case_ignored", _CMP, '"$want" == "${got,,}"* ) ]] ||', "upper"),
    ("always_the_first_file", "|| k=$((k+1));", "|| k=1;", "which_file"),
    ("any_file_will_do", _CMP, '" ${wants[*]}" == *" $got"* ) ]] ||', "which_file"),
    ("missing_line_not_counted", '"S109F_"@(SHA|MISSING)" "*', '"S109F_SHA "*', "train_missing"),
    ("name_not_used", 'want="${_RC_WANT[$n]:-}"; ', "", "named"),
    ("line_too_many_breaks_the_reader", "want=\"${wants[k>0?k-1:0]:-}\"", 'want="${wants[k>0?k-1:0]}"', "one_line_too_many"),
    ("format_not_checked", '[[ "$line" != "S109F_SHA "* || "$line" =~', '[[ "$line" =~', "not_a_reply_line"),
]


@pytest.mark.parametrize("name,old,new,group", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant_r4b(name, old, new, group, tmp_path):
    src = (REPO / STEP3).read_text()
    if src.count(old) != 1:
        raise RuntimeError(f"{name}: anchor found {src.count(old)} times")
    words = "the reader broke" if name == "line_too_many_breaks_the_reader" else f"{group} "
    try:
        check_rule(tmp_path, group, src.replace(old, new))
    except AssertionError as e:
        assert str(e).startswith(words), f"{name}: red, but not for its own words: {str(e)[:600]}"
        return
    raise AssertionError(f"mutant {name} survived {group}")
