#!/usr/bin/env python3
"""tests/test_b137_fix_r4.py -- [s613a] B137 fix round 4 (owner 2026-12-23 8:54 AM: F5 "we fix now"; F6 and F7
agreed). CPU only. No GPU, rig, network or real draw; every fixture is synthetic. Nothing here measures hit rate.

REAL: run_step3_full_scoring.sh end to end through the harness of tests/test_b137_dead_rig.py and the scripted
ssh of tests/test_b137_fix_r3.py; its _ramdisk_recheck_node alone in the unit cases. FAKE: ssh, scp.

  F5  a rig's reply line that holds a full sha256 but is not whole (name cut or damaged, line damaged) fails that
      rig's history check: exit 3, nothing merged, whether the rig then stays silent or answers cleanly.
      Controls: a whole matching reply, a rig that never answers, and a line cut INSIDE the sha256 whose characters
      all agree with the expected sha256 behave as in round 3. [s634a] A line cut there whose characters differ is a
      failed check (ruling 2026-12-23 10:40 AM): tests/test_b137_fix_r4b.py.
  F7  the attack's (s567a) tests for the five round-3 guards that no shipped test covered: a1, a6, a7, a8, a9.
  test_mutant_r4: each guard, broken alone, turns its own test red with its own words.

    python3 -B -m pytest -q tests/test_b137_fix_r4.py
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import test_b137_dead_rig as B                 # noqa: E402
import test_b137_fix_r3 as R3                  # noqa: E402
SC = B.SC
SCRIPT, COORD = R3.SCRIPT, R3.COORD
UNREADABLE = "in a reply line that is incomplete or unreadable"
COUNTS_THE_SAME = "or the reply was incomplete or unreadable, which counts the same"
PFX = len("S109F_SHA ")
NAME = "train_history.json"

# ------------------------------------------------------------------------------------- the scripted replies
_SILENCE = '    silence)          exit 255 ;;\n'
assert R3.SSH_Q6.count(_SILENCE) == 1
SSH = R3.SSH_Q6.replace(_SILENCE, _SILENCE + r'''    cut_after_*)      # the reply stops after that many characters of the (other draws') train line
                      k=${mode#cut_after_}; t=$(printf '%s\n' "$bad" | /bin/grep train_history); echo S109F_READY
                      printf '%s' "${t:0:$k}"; exit 255 ;;
    right_cut_*)      # the same for the right train line
                      k=${mode#right_cut_}; t=$(printf '%s\n' "$real" | /bin/grep train_history); echo S109F_READY
                      printf '%s' "${t:0:$k}"; exit 255 ;;
    holdout_name_cut) echo S109F_READY; printf '%s' "S109F_SHA $Q6_BAD holdout_his"; exit 255 ;;
    byte_cut)         echo S109F_READY; printf 'S109F_SHA %s train_\xffistory.json\n' "$Q6_BAD"; exit 255 ;;
    byte_end)         printf '%s\n' "$bad" | LC_ALL=C sed 's/train_history/train_\xffistory/'; exit 0 ;;
    text_len_*)       # [s672a] before the probe's first line: that many characters of the right train sha256, then the whole name
                      k=${mode#text_len_}; t=$(printf '%s\n' "$real" | /bin/grep train_history)
                      echo "${t:0:$((10 + k))} train_history.json"; echo S109F_READY; exit 255 ;;
    len_*)            d=${mode#len_}; echo S109F_READY; x=$(printf '%s0' "$Q6_BAD"); echo "S109F_SHA ${x:0:$d} train_history.json"; exit 255 ;;
    source_cut)       printf '%s\n' "$real" | /bin/grep -v '^S109F_END'; exit 255 ;;
    holdout_cut)      echo S109F_READY; echo "S109F_SHA $Q6_BAD holdout_history.json"; exit 255 ;;
    twice_cut)        echo S109F_READY; echo "S109F_SHA $Q6_BAD train_history.json"; printf '%s\n' "$real" | /bin/grep train_history; exit 255 ;;
    ready_gone)       printf '%s\n' "$real" | sed 's/^S109F_READY/S109F_NOREADY/'; exit 0 ;;
    copies_gone)      echo S109F_NODIR; echo S109F_END; exit 0 ;;
''')


def after_jobs(tmp, modes):
    """modes: {rig: [reply of try 1, try 2, ...]} for the after-jobs check; the last one repeats."""
    run, env = B.tree(tmp, rigs=tuple(modes))
    (run / "stubbin" / "ssh").write_text(SSH)
    for rig, m in modes.items():
        (run / f"q6_{rig}").write_text("\n".join(m) + "\n")
    env["Q6_BAD"] = R3.BAD
    p = B.go(run, env)
    log = Path(env["STUB_LOG"]).read_text()
    assert all(f"Q6 {rig} try 1" in log for rig in modes), "fixture: the after-jobs reply was not scripted"
    man = B.manifest(run)
    return run, p, man.get("history_inputs", {}).get("copies_after_jobs", {}), man


SIL, REAL = "silence", "real"
FULL = PFX + 64                                     # characters up to the end of the digest
WHOLE = FULL + 1 + len(NAME)
# name: (replies of rigA, shell exit, value of rigA, the reply was unreadable)
F5 = {
    # the attack's two outcomes
    "cut_then_silence": ([f"cut_after_{FULL + 8}", SIL], 3, "mismatch", True),
    "cut_then_clean": ([f"cut_after_{FULL + 8}", REAL], 3, "mismatch", True),
    # where the cut falls
    "cut_after_digest": ([f"cut_after_{FULL}", REAL], 3, "mismatch", True),
    "cut_after_space": ([f"cut_after_{FULL + 1}", REAL], 3, "mismatch", True),
    "cut_one_before_the_end": ([f"cut_after_{WHOLE - 1}", SIL], 3, "mismatch", True),
    "cut_every_try": ([f"cut_after_{FULL + 8}"], 3, "mismatch", True),
    "late_cut": ([SIL, SIL, f"cut_after_{FULL + 8}"], 3, "mismatch", True),
    "holdout_name_cut": (["holdout_name_cut", REAL], 3, "mismatch", True),
    # the right digest, name cut: not a whole line either
    "right_digest_name_cut": ([f"right_cut_{FULL + 8}", REAL], 3, "mismatch", True),
    # an unreadable byte in the name, in a cut and in a complete reply
    "byte_in_name_cut": (["byte_cut", REAL], 3, "mismatch", True),
    "byte_in_name_complete": (["byte_end"], 3, "mismatch", True),
    # attack F5_len65: 65 hex characters hold 64, and the line is not well formed
    "digest_too_long": (["len_65", SIL], 3, "mismatch", True),
    # attack F5_two_lines_last_wins: a later right line for the same file does not hide other draws
    "two_lines": (["twice_cut", SIL], 3, "mismatch", False),
}
CONTROLS = {        # as in round 3
    "whole_clean": ([REAL], 0, "matched", False),
    "never_answers": ([SIL], 0, "no_answer", False),
    "right_lines_cut_before_end_then_clean": (["source_cut", REAL], 0, "matched", False),
    "right_lines_cut_before_end_then_silence": (["source_cut", SIL], 0, "no_answer", False),
    "whole_conflict_no_newline": ([f"cut_after_{WHOLE}", REAL], 3, "mismatch", False),
    # [s634a; ruling 2026-12-23 10:40 AM] cut inside the sha256, every character received agrees: no answer
    "right_cut_inside_digest_then_clean": ([f"right_cut_{PFX + 30}", REAL], 0, "matched", False),
    "right_cut_inside_digest_then_silence": ([f"right_cut_{FULL - 1}", SIL], 0, "no_answer", False),
}
F7_TABLE = {        # s567a's rows: a6 (len63), a7 (then_*), a9 (holdout_only)
    "len63": (["text_len_63", SIL], 0, "no_answer", False),
    "then_ready_gone": (["conflict_cut", "ready_gone"], 3, "mismatch", False),
    "then_copies_gone": (["conflict_cut", "copies_gone"], 3, "mismatch", False),
    "holdout_only": (["holdout_cut", SIL], 3, "mismatch", False),
}


def check_reply(tmp, case):
    modes, rc, value, unreadable = {**F5, **CONTROLS, **F7_TABLE}[case]
    run, p, val, man = after_jobs(tmp, {"rigA": modes})
    assert (p.returncode, val.get("rigA")) == (rc, value), f"{case}: rc {p.returncode}, rigA {val.get('rigA')}\n{B.text(p)[-1500:]}"
    err = [x for x in p.stdout.splitlines() if x.startswith("ERROR: [one-dataset guard]")]
    if rc == 0:
        assert not err and UNREADABLE not in p.stdout
        B.passed(run, p)
        assert [d["node"] for d in man.get("discarded", [])] == ([] if value == "matched" else ["rigA"])
        return
    B.stopped(run, p, R3.MISMATCH_WORDS)
    assert len(err) == 1 and "the history copies on rigA are not" in err[0], err
    assert not (run / R3.RECORD).exists(), "a history record after a stop"
    assert not man.get("rescored") and "[B137] re-scoring" not in p.stdout, "a re-score after a stop"
    assert man["history_inputs"].get("matched") is not True
    assert (UNREADABLE in err[0]) is unreadable, f"{case}: the unreadable line is not told: {err[0]}"
    assert (COUNTS_THE_SAME in err[0]) is unreadable, f"{case}: 'incomplete or unreadable' not in the reason: {err[0]}"


@pytest.mark.parametrize("case", list(F5))
def test_f5_a_line_that_is_not_whole_fails_the_check(case, tmp_path):
    check_reply(tmp_path, case)


@pytest.mark.parametrize("case", list(CONTROLS))
def test_f5_controls_as_round_3(case, tmp_path):
    check_reply(tmp_path, case)


def test_f5_names_the_cut_rig_only(tmp_path):
    run, p, val, man = after_jobs(tmp_path, {"rigB": [SIL], "rigA": [f"cut_after_{FULL + 8}", SIL]})
    assert p.returncode == 3 and val == {"rigA": "mismatch", "rigB": "no_answer", "localhost": "matched"}, val
    err, = [x for x in p.stdout.splitlines() if x.startswith("ERROR")]
    assert "rigA" in err and "rigB" not in err and UNREADABLE in err, err


# --------------------------------------------------------------------------------- the reply reader, alone
SRC, HOLD, OTHER = (hashlib.sha256(x).hexdigest() for x in (b"train", b"holdout", b"other"))
assert OTHER[0] != SRC[0]
UNIT = r'''set -euo pipefail
%s
_ramdisk_recheck_probe() { :; }
ssh() { cat "$REPLY_FILE"; return "$REPLY_RC"; }
declare -A _RC_WANT=([train_history.json]=%s [holdout_history.json]=%s)
for REPLY_FILE in "$@"; do echo "## $REPLY_FILE"; _ramdisk_recheck_node rigA /d train_history.json holdout_history.json; done
'''


def read_replies(tmp, replies, rc=255, src=None, locale="C.UTF-8"):
    """{name: the problem lines} of _ramdisk_recheck_node, the shell's own function, for each scripted reply."""
    text = src if src is not None else (REPO / SCRIPT).read_text()
    fn = re.search(r"^_ramdisk_recheck_node\(\) \{\n.*?^\}\n", text, re.M | re.S).group(0)
    names = {}
    for i, (k, v) in enumerate(replies.items()):
        f = Path(tmp) / f"reply{i}"
        f.write_bytes(v)
        names[str(f)] = k
    p = subprocess.run(["bash", "-c", UNIT % (fn, SRC, HOLD), "x", *names], capture_output=True, timeout=120,
                       env=dict(os.environ, REPLY_RC=str(rc), LC_ALL=locale))
    out = p.stdout.decode("utf-8", "replace")
    assert p.returncode == 0, f"the reader broke: rc {p.returncode} {p.stderr.decode('utf-8', 'replace')[-300:]}"
    got, cur = {}, None
    for x in out.splitlines():
        if x.startswith("## "):
            cur = got.setdefault(names[x[3:]], [])
        else:
            cur.append(x)
    return got


def check_every_position(tmp, src=None):
    """The other draws' train line cut after each of its characters: nothing while no character of the sha256 has
    arrived; [s634a] then differing characters (OTHER and SRC differ at the first), unreadable; a full sha256 and no whole name, unreadable; the whole line, the round-3 conflict."""
    line = f"S109F_SHA {OTHER} {NAME}"
    for loc in ("C.UTF-8", "C"):
        got = read_replies(tmp, {k: b"S109F_READY\n" + line[:k].encode() for k in range(len(line) + 1)}, src=src, locale=loc)
        for k, x in got.items():
            assert x[0].startswith("UNAVAILABLE:"), (k, x)
            want = [] if k <= PFX else [
                f"/d: sha256 {OTHER[:k - PFX][:12]} (cut or damaged, and not how the source's {SRC[:12]} goes) {UNREADABLE}"] if k < FULL else [f"/d: sha256 {OTHER[:12]} {UNREADABLE}"] if k < WHOLE else [
                f"/d/{NAME}: sha256 {OTHER[:12]} != source {SRC[:12]} (in a reply that did not end, exit 255)"]
            assert x[1:] == want, f"cut after {k} characters: {x[1:]}"


def test_f5_unit_cut_after_every_character(tmp_path):
    check_every_position(tmp_path)


def check_bytes(tmp, src=None):
    """One byte 0xff or 0xe2 (0xe2 can make bash join two lines) over each character of the name and the space, in a
    complete reply that is otherwise right; a head cut; whole lines."""
    good = f"S109F_SHA {SRC} {NAME}".encode()
    tail = f"\nS109F_SHA {HOLD} holdout_history.json\nS109F_END\n".encode()
    rep = {(b, k): b"S109F_READY\n" + good[:k] + bytes([b]) + good[k + 1:] + tail
           for b in (0xff, 0xe2) for k in range(FULL, len(good))}
    rep["head_cut"] = b"S109F_READY\n" + good[PFX:] + tail
    rep["whole"] = b"S109F_READY\n" + good + tail
    for loc in ("C.UTF-8", "C"):
        got = read_replies(tmp, rep, rc=0, src=src, locale=loc)
        assert got.pop("whole") == [], "a whole, matching reply is not clean any more"
        for k, x in got.items():
            assert f"/d: sha256 {SRC[:12]} {UNREADABLE}" in x, f"byte case {k}: {x}"


def test_f5_unit_unreadable_byte_and_whole_reply(tmp_path):
    check_bytes(tmp_path)


# ----------------------------------------------------------------------------- F7: the attack's five (s567a)
def _gpus(monkeypatch, n):
    real = SC.ScriptsCoordinator.load_config

    def load(self):
        real(self)
        for x in self.nodes:
            if x.is_localhost:
                x.gpu_count = x.max_concurrent = n
    monkeypatch.setattr(SC.ScriptsCoordinator, "load_config", load)


def check_worker_starts(tmp_path, monkeypatch):
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch, n_jobs=8)        # 4 jobs of rigX
    _gpus(monkeypatch, 4)
    monkeypatch.setattr(SC, "STAGGER_LOCALHOST", 3.0)
    monkeypatch.setattr(SC, "RESCORE_KILL_GRACE_S", 1.0)
    starts = []

    def job(self, node, job, gpu):
        starts.append((job.job_id, round(time.monotonic() - t0, 2)))
        self._run_local("sleep 60", timeout=90, cwd=str(tmp_path))
        return SC.JobResult(job.job_id, False, node.hostname, gpu, 0.5, error="slow", failure_mode=SC.FailureMode.TIMEOUT)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", job)
    k = new()
    t0 = k._started_mono = time.monotonic() - 11.0            # 1.6 s left of the 12.6 s budget
    t0 += 11.0
    k.rescore(str(mpath), ["rigX"], 192.6, margin_s=180.0)
    took = time.monotonic() - t0
    r = json.loads(mpath.read_text())["rescored"][-1]
    assert [s[0] for s in starts] == ["chunk_0000"] and r["overran"] is True and len(r["failed"]) == 4, (starts, r)
    assert took < 4.5, f"worker starts slept their staggers after the stop: {took:.2f} s"


def test_f7_a1_worker_start_wait_ends_at_the_stop(tmp_path, monkeypatch):
    """Four workers with the real 3 s stagger, stop at 1.6 s: one job started, return at once."""
    check_worker_starts(tmp_path, monkeypatch)


@pytest.mark.parametrize("case", list(F7_TABLE))
def test_f7_a6_a7_a9_replies(case, tmp_path):
    check_reply(tmp_path, case)


def check_one_conflicting_one_silent(tmp, order=("rigA", "rigB")):
    modes = {"rigA": ["conflict_cut", SIL], "rigB": [SIL]}
    run, p, val, man = after_jobs(tmp, {r: modes[r] for r in order})
    assert p.returncode == 3 and val == {"rigA": "mismatch", "rigB": "no_answer", "localhost": "matched"}, val
    err, = [x for x in p.stdout.splitlines() if x.startswith("ERROR")]
    assert "rigA" in err and "rigB" not in err, err


@pytest.mark.parametrize("order", [("rigA", "rigB"), ("rigB", "rigA")])
def test_f7_a8_one_rig_conflicting_one_silent(order, tmp_path):
    """The stop names the conflicting rig only; the silent one is not blamed; localhost is matched."""
    check_one_conflicting_one_silent(tmp_path, order)


# ------------------------------------------------------------------------------------------------- mutants
_ODD = '[[ ! "$line" =~ [[:xdigit:]]{64} ]] || odd='
_WS = ("                    if self._rescore_stop is not None:       # [B137 r3, Beta R1 Q3b] the stop ends this wait too\n"
       "                        self._rescore_stop.wait(node.stagger_delay)\n                    else:\n"
       "                        time.sleep(node.stagger_delay)\n")
# (name, file, old, new, check, words): as MUTANTS_R3
MUTANTS_R4 = [
    ("r4_not_whole_ignored", SCRIPT, _ODD, "true || odd=", "reply:cut_then_silence", "rc 0, rigA no_answer"),
    ("r4_not_whole_ignored_clean", SCRIPT, _ODD, "true || odd=", "reply:cut_then_clean", "rc 0, rigA matched"),
    ("r4_not_told_when_cut", SCRIPT, '[ -z "$odd" ] || echo "$odd"; return 0', "return 0", "reply:cut_then_silence",
     "rc 0, rigA no_answer"),
    ("r4_not_told_when_complete", SCRIPT, '[ -z "$odd" ] || echo "$odd"; if [ "$nodir"', 'if [ "$nodir"',
     "reply:byte_in_name_complete", "rc 0, rigA copies_gone"),
    ("r4_right_digest_let_through", SCRIPT, _ODD, '[[ ! "$line" =~ [[:xdigit:]]{64} || " ${_RC_WANT[*]} " == *" ${BASH_REMATCH[0]} "* ]] || odd=',
     "reply:right_digest_name_cut", "rc 0, rigA matched"),
    ("r4_later_line_hides", SCRIPT, '[[ "${seen[$n]:-}" =~ ^[0-9a-f]{64}$ && "${seen[$n]}" != "${_RC_WANT[$n]}" ]] || seen[$n]=$got;',
     "seen[$n]=$got;", "reply:two_lines", "rc 0, rigA no_answer"),
    ("r4_reason_words", SCRIPT, '== *"incomplete or unreadable"* ]]; then', "== *no-such-words* ]]; then",
     "reply:cut_then_silence", "'incomplete or unreadable' not in the reason"),
    ("r4_name_not_checked", SCRIPT, ' && -n "$n" && -n "${_RC_WANT[$n]:-}" ]]', ' && -n "$n" ]]', "u:check_every_position",
     f"cut after {FULL + 2} characters: []"),
    ("r4_empty_name", SCRIPT, ' && -n "$n" && -n "${_RC_WANT', ' && -n "${_RC_WANT', "u:check_every_position", "the reader broke"),
    ("r4_any_digest_length", SCRIPT, _ODD, '[[ ! "$line" =~ [[:xdigit:]]{63} ]] || odd=', "u:check_every_position",
     f"cut after {FULL - 1} characters"),
    ("r4_head_not_checked", SCRIPT, '[[ "$line" == "S109F_SHA $got $n" && -n "$n"', '[[ -n "$n"', "u:check_bytes",
     "byte case head_cut"),
    ("r4_whole_line_told_too", SCRIPT, '[[ ! "$got" =~ ^[0-9a-f]{64}$ ]] || continue; ', "", "u:check_bytes",
     "a whole, matching reply is not clean any more"),
    # F7: s567a's survivors on the round-3 tests
    ("a1_worker_start_sleep", COORD, _WS, "                    time.sleep(node.stagger_delay)\n", "starts",
     "worker starts slept their staggers"),
    ("a6_digest_any_length", SCRIPT, 'if [[ "$got" =~ ^[0-9a-f]{64}$ && ', 'if [[ "$got" =~ ^[0-9a-f]+$ && ', "reply:len63",
     "rc 3, rigA mismatch"),
    ("a7_iii_only_after_matched", SCRIPT, '" mismatch no_answer " != *" $R3_VALUE "* ]]', '"$R3_VALUE" == matched ]]',
     "reply:then_ready_gone", "rc 0, rigA ready_gone"),
    ("a8_conflict_not_reset_per_node", SCRIPT, 'R3_CONFLICT=""; for (( R3_TRY', ': "${R3_CONFLICT:=}"; for (( R3_TRY',
     "one_rig", "'rigB': 'mismatch'"),
    ("a9_train_only", SCRIPT, 'copies not re-read"; for n in "${names[@]}"; do', 'copies not re-read"; for n in train_history.json; do',
     "reply:holdout_only", "rc 0, rigA no_answer"),
]


@pytest.mark.parametrize("name,rel,old,new,check,words", MUTANTS_R4, ids=[m[0] for m in MUTANTS_R4])
def test_mutant_r4(name, rel, old, new, check, words, tmp_path, monkeypatch):
    """Each guard, broken alone, turns its own test red with its own words."""
    global SC
    src = (REPO / rel).read_text()
    if src.count(old) != 1:
        raise RuntimeError(f"{name}: anchor found {src.count(old)} times in {rel}")
    try:
        if check.startswith("u:"):
            globals()[check[2:]](tmp_path, src=src.replace(old, new))
        elif check == "starts":
            mod = type(sys)(f"b137_r4_mutant_{name}")
            mod.__file__ = str(REPO / rel)
            monkeypatch.setitem(sys.modules, mod.__name__, mod)
            exec(compile(src.replace(old, new), str(REPO / rel), "exec"), mod.__dict__)
            real = SC, B.SC
            SC = B.SC = mod
            try:
                check_worker_starts(tmp_path, monkeypatch)
            finally:
                SC, B.SC = real
        else:
            B.MUTANT.clear()
            B.MUTANT[rel] = (old, new)
            try:
                if check == "one_rig":
                    check_one_conflicting_one_silent(tmp_path)
                else:
                    check_reply(tmp_path, check[6:])
            finally:
                B.MUTANT.clear()
    except (AssertionError, pytest.fail.Exception) as e:
        assert words in str(e), f"{name}: red, but not for its own words ({words!r}): {str(e)[:600]}"
        return
    raise AssertionError(f"mutant {name} survived {check}")
