#!/usr/bin/env python3
"""
Attack s490a on row B133 fix round 5 (s487a). CPU only, synthetic draws only (the seeded values of
tests/test_stage_release_k3.py, dates in 2000), every file under this test's own scratch dir
(TMPDIR / B133_SELFTEST_DIR). Nothing here measures hit rate.

Each test asserts what the owner's 3:16 PM block (item 3) asks for. A test that FAILS on the package is a
finding (docs/drafts/b133_r5_attack_20261220/ATTACK_s490a.md); one that passes is a neighbour round 5 closes.

  X01 Q6 neighbour, third order: second receipt loss, V2 graded, V3 graded, THEN K3 releases V2: no
      SEAL_DAMAGED_AFTER_FINAL_GRADE notice on disk says a counted grade stands for a key the release
      record names as not counted (any version)
  X02 Q6 neighbour: second receipt loss, only V3 graded (not V2), then K3 releases V2: the same
  X03 Q1 neighbour: the release record path is a directory (IsADirectoryError): SD46's sequence counts
      nothing while it is one, and nothing when it is a file again
  X04 Q1 neighbour: the record unreadable while the due key has only a retryable line
      (ERROR_SEAL_UNPROVEN): no counted answer while unreadable; readable again it is counted once
  X05 Q1 x F5: while the record is unreadable the legacy prediction_validation block shows no hit
  X06 F2 (A07's sequence): the receipt loss on the candidate is told to the owner

Shipped in round 5b (s493a; owner 2026-12-20 4:55 PM block, item 2): "F1: a limit ... F3: ship X01, X02
and X06". X01 and X02 (F1) are strict xfail with the limit named (XFAIL in script form; an XPASS is a
failure). X06 is plain: red on round 5, green after the F2 fix. Its assertion follows the ruling "Sign the
notice with V3": the notice must carry the identity of the version that holds the standing hit, not the
candidate's (s490a's draft asked for the candidate's identity, which is the identity Q6 forbids).

Row B193 (s511a; Beta X-B133-SEAL-DAMAGE R3 Q7) tightened: X01 and X02 assert their post-release counts (V3
re-read, released pointer, next draw) apart from the F1 xfail (CountFail) and rerun the disagreement check after
V3's re-read; X04 requires the retryable line, the error and the unsettled key; X05 checks the exact state and
the unsettled reason of each phase.

Row B193 fix round 1 (s516a; attack s514a N4): the strict xfail of X01 and X02 had two causes in one check. It
is split: X01 and X02 check the F1 cause (an after-final notice on a key the release record holds), X01C and
X02C check the checker cause (SD48's disagreement check after V3's re-read); each is strict on its own. The
post-release counts stay asserted in each (CountFail).

Run:  python3 -u tests/test_attack_s490a.py         (script form: one line per test)
      pytest tests/test_attack_s490a.py
"""
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_seal_damaged_b133 as B          # noqa: E402  (its helpers; no gate is run by import)

try:
    import pytest
except ImportError:                          # script form without pytest
    pytest = None

LIMIT_F1 = ("limit F1, owner 2026-12-20 4:55 PM block item 2: an after-final notice written for one grading "
            "version before K3 releases another version of the same draw as not counted is not withdrawn; "
            "the release line and its notice govern; no count follows from the notice")
XFAIL = {}                                   # test id -> reason (strict: a pass is a failure)


class CountFail(Exception):
    """Row B193 (Beta R3 Q7): a count check inside a strict-xfail test. Not an AssertionError, so neither
    form takes it as the expected F1 failure: pytest's xfail is limited to AssertionError, and the
    script form reports it as a CRASH."""


def _xfail(reason):
    def deco(fn):
        XFAIL[fn.__name__.split("_")[1]] = reason
        return pytest.mark.xfail(strict=True, reason=reason, raises=AssertionError)(fn) if pytest else fn
    return deco


def _counts_zero(root, v3, vault, tag):
    """Row B193 (Beta R3 Q7): after the release, nothing is counted on V3's re-read, on the released
    pointer, or on the next draw (both due flags false, three summaries and the streak zero, read
    strictly). Raises CountFail, apart from the expected F1 failure. Returns V3's re-read block."""
    out = {}
    b3 = B.grade(root, pointer=v3)
    for name, b in (("V3 re-read", b3), ("released pointer", B.grade(root, pointer="daily3_current.json"))):
        ok, got = B._no_count(b)
        out[name] = got
        if not ok:
            raise CountFail(f"[{tag}-counts] {name}: {got}")
    B.stage(root, vault)
    ok, got = B._no_count(B.grade(root))
    if not ok:
        raise CountFail(f"[{tag}-counts] next draw: {got}")
    return b3, out


K = B.K
P = B.P
DMG = B.DMG
check = B.check
AF = "SEAL_DAMAGED_AFTER_FINAL_GRADE"


def _held_keys(root):
    out = set()
    for r in B.release_lines(root):
        for f in ("seal_damaged_not_counted", "not_counted"):
            for x in (r.get(f) or []):
                out.add((x.get("arm_id"), x.get("date"), x.get("session")))
    return out


def _af_on_held(root):
    """Every after-final notice on disk that says a counted grade stands for a key the release record
    names as not counted (on any version: owner 12-19 answer 3, 'not-counted is final')."""
    held = _held_keys(root)
    return [{"version": n.get("grading_version_id"), "state": n.get("state")} for n in B.notices(root)
            if n.get("code") == AF and (n.get("arm_id"), (n.get("target") or {}).get("date"),
                                        (n.get("target") or {}).get("session")) in held]


def _second_loss_setup(name):
    """SD48's common part: V2 seal damaged, receipts back, V3 GRADED_HIT, V2 re-read; receipts lost again."""
    B._mods()
    w, root, vault, dc = K.practice_root(name)
    K.seal_now(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()
    B.stage(root, vault)
    check(B._due(B.grade(root)) == DMG, "SETUP", "V2 not damaged")
    rp.write_bytes(saved)
    v3 = B._make_other_version(root)
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    B.grade(root)
    rp.unlink()
    return root, vault, dc, v3


def _x01(name):
    root, vault, dc, v3 = _second_loss_setup(name)
    b2 = B.grade(root)
    b3 = B.grade(root, pointer=v3)
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B._released_nc(root), "SETUP", f"K3 rc {rc} {(o + e)[-200:]}")
    bad = _af_on_held(root)
    checker_at_release = B._after_final_disagrees(root)
    _b3r, counts = _counts_zero(root, v3, vault, "X01")       # row B193: asserted, apart from F1
    got = {"v2_due": B._due(b2), "v3_due": B._due(b3), "v3_sad": [x.get("state") for x in
                                                                   b3.get("seal_damaged_after_final") or []],
           "codes": [n.get("code") for n in B.notices(root)], "sd48_checker_at_release": checker_at_release,
           "sd48_checker_after_v3_read": B._after_final_disagrees(root), "after_release": counts}
    return bad, got


# B193 fix round 1 (s516a; attack s514a N4): the strict xfail is split. X01 and X02 hold the F1 cause only (an
# after-final notice on a key the release record holds); X01C and X02C hold the checker cause only (SD48's
# disagreement check after V3's re-read). Each is strict on its own, so a fix of one cause alone turns its own
# test into an XPASS (a failure) and is seen.
@_xfail(LIMIT_F1)
def test_X01_second_loss_v2_then_v3_then_release():
    bad, got = _x01("x01")
    check(not bad, "X01", f"after-final notice(s) for a key released as not counted: {bad}; {got}")
    return got


@_xfail(LIMIT_F1)
def test_X01C_second_loss_v2_then_v3_then_release_checker():
    bad, got = _x01("x01c")
    check(not got["sd48_checker_after_v3_read"], "X01C",
          f"SD48's checker finds a disagreeing after-final notice after V3's re-read: {got}")
    return got


def _x02(name):
    root, vault, dc, v3 = _second_loss_setup(name)
    b3 = B.grade(root, pointer=v3)
    rc, o, e = B.release(root, dc)
    got = {"v3_due": B._due(b3), "k3": rc, "nc": B._released_nc(root),
           "codes": [n.get("code") for n in B.notices(root)], "sd48_checker": B._after_final_disagrees(root)}
    check(rc == 0 and B._released_nc(root), "SETUP", f"{got} {(o + e)[-200:]}")
    bad = _af_on_held(root)
    _b3r, got["after_release"] = _counts_zero(root, v3, vault, "X02")   # row B193: a post-release grade
    got["sd48_checker_after_v3_read"] = B._after_final_disagrees(root)
    return bad, got


@_xfail(LIMIT_F1)
def test_X02_second_loss_v3_only_then_release():
    bad, got = _x02("x02")
    check(not bad, "X02", f"after-final notice(s) for a key released as not counted: {bad}; {got}")
    return got


@_xfail(LIMIT_F1)
def test_X02C_second_loss_v3_only_then_release_checker():
    bad, got = _x02("x02c")
    check(not got["sd48_checker_after_v3_read"], "X02C",
          f"SD48's checker finds a disagreeing after-final notice after V3's re-read: {got}")
    return got


def test_X03_record_path_is_a_directory():
    B._mods()
    w, root, vault, dc = K.practice_root("x03")
    K.seal_now(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()
    B.stage(root, vault)
    check(B._due(B.grade(root)) == DMG, "SETUP", "V2 not damaged")
    rp.write_bytes(saved)
    v3 = B._make_other_version(root)
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    B.grade(root)
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B._released_nc(root), "SETUP", f"K3 rc {rc}")
    B.stage(root, vault)
    f = P(root)["release"]
    keep = f.read_bytes()
    f.unlink()
    f.mkdir()
    try:
        b3 = B.grade(root, pointer=v3)
        bn = B.grade(root)
    finally:
        shutil.rmtree(f)
        f.write_bytes(keep)
    res = {}
    for name, b in (("V3 re-read", b3), ("next", bn)):
        ok, got = B._no_count(b)
        res[name] = got
        check(b.get("release_record_error") and ok, "X03", f"directory, {name}: {got} err {b.get('release_record_error')}")
    for name, b in (("V3 re-read", B.grade(root, pointer=v3)), ("next", B.grade(root))):
        ok, got = B._no_count(b)
        check(not b.get("release_record_error") and ok, "X03", f"file again, {name}: {got}")
    return res


def test_X04_unreadable_record_then_retryable_due_key():
    """The due key's only grade line is retryable (ERROR_SEAL_UNPROVEN: graded with an empty outcome-known
    log in this fixture), no release has happened, then the record becomes unreadable (one undecodable
    line, written 50 ms after the grade so the mtime bound is clearly later than the grade stamp): no
    counted answer while unreadable (the key has a grade line before the bound); readable again (file
    gone = no release) it is counted once (counted_due_new once, not twice)."""
    B._mods()
    w, root, vault, dc = K.practice_root("x04")
    K.seal_now(root)
    B.stage(root, vault)
    f = P(root)["release"]
    # first grade with an outcome-known log that lists nothing: PENDING (retryable) if the grader honours it
    empty_known = root / "known_empty.jsonl"
    empty_known.write_text("")
    b0 = B.grade(root, known=empty_known)
    first = B._due(b0)
    time.sleep(0.05)                       # mtime is coarse (measured: up to ~1.4 ms behind the clock)
    f.write_bytes(b"{damaged line xxxxxxxxxx\n")
    b1 = B.grade(root)
    ok1, got1 = B._no_count(b1)
    f.unlink()
    b2 = B.grade(root)
    b3 = B.grade(root)
    got = {"first": first, "unreadable": got1, "unsettled": b1.get("release_record_unsettled"),
           "readable": (B._due(b2), b2.get("counted_due"), b2.get("counted_due_new")),
           "rerun": (b3.get("counted_due"), b3.get("counted_due_new"))}
    # row B193 (Beta R3 Q7): the fixture must give the retryable line, and the unreadable run must report
    # the error and the due key as unsettled (no silent pass when setup gives a hit)
    check(first == "ERROR_SEAL_UNPROVEN", "SETUP", f"first grade {first}, not the retryable line: {got}")
    check(b1.get("release_record_error") and [B.ARM, *K.TARGET] in (b1.get("release_record_unsettled") or []),
          "X04", f"no record error or the due key not unsettled: {got} err {b1.get('release_record_error')}")
    check(ok1, "X04", f"record unreadable, retryable due key: {got}")
    check(b2.get("counted_due_new") and not b3.get("counted_due_new"), "X04", f"counted once: {got}")
    return got


def test_X05_unreadable_record_legacy_block_shows_no_hit():
    """Q1 x F5: SD46's sequence through release, then the record mode 000: Chapter 13's legacy
    prediction_validation (generate_diagnostics) on V3 reports no hit (exact_hits 0, pool_size 0,
    grade_state UNSETTLED, membership null); readable again, the same."""
    B._mods()
    w, root, vault, dc = K.practice_root("x05")
    K.seal_now(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()
    B.stage(root, vault)
    check(B._due(B.grade(root)) == DMG, "SETUP", "V2 not damaged")
    rp.write_bytes(saved)
    v3 = B._make_other_version(root)
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    B.grade(root)
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B._released_nc(root), "SETUP", f"K3 rc {rc}")
    res = {}
    for phase in ("mode000", "readable"):
        if phase == "mode000":
            with B._record_unreadable(root, "mode000"):
                pv = B._c13_diagnostics(root, v3)["prediction_validation"]
        else:
            pv = B._c13_diagnostics(root, v3)["prediction_validation"]
        got = {k: pv.get(k) for k in ("exact_hits", "pool_size", "grade_state", "membership_hit", "due_unsettled")}
        res[phase] = got
        # row B193 (Beta R3 Q7): the exact state (V3's history keeps its ERROR_SEAL_DAMAGED, measured in both
        # phases), and the unsettled reason checked apart: the record error while unreadable, no governing
        # grade on V3 once readable (its hit is held by the release record)
        check(pv.get("exact_hits") == 0 and not pv.get("hit_values") and pv.get("pool_size") == 0
              and pv.get("membership_hit") is None and pv.get("grade_state") == B.DMG, "X05",
              f"{phase}: legacy block {got}")
        why = str(pv.get("due_unsettled") or "")
        want = "the release record cannot be read" if phase == "mode000" else "no governing grade for the due key"
        check(why.startswith(want), "X05", f"{phase}: unsettled reason {why[:160]!r} (want {want!r})")
    return res


def test_X06_a07_damage_is_told_to_the_owner():
    """Round 5's Q6 side effect (READY 'For the owner' 2): A07's sequence (the other version's hit first,
    then the receipts lost, the candidate graded). The owner rule of 2026-12-10 18:59 says a lost receipt
    is recorded as its own outcome "and tell me". Owner 2026-12-20 4:55 PM block, item 2: "Sign the notice
    with V3". Asserts, after the candidate (V2) is graded:
      - one new SEAL_DAMAGED_AFTER_FINAL_GRADE notice for the key, signed with V3's version id and dataset
        sha256 (those of V3's GRADED_HIT line) and state GRADED_HIT;
      - no new notice carries the candidate's identity (Q6: V2 has no counted grade to claim);
      - Chapter 13's seal_damaged_after_final entry names V3's version;
      - grading the candidate again adds no second notice;
      - K3 still waits (exit 3), as A07 requires."""
    B._mods()
    w, root, vault, dc = K.practice_root("x06")
    K.seal_now(root)
    B.stage(root, vault)
    v3 = B._make_other_version(root)
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    v3vid = B._cand_vid(root, v3)
    hit3 = [g for g in K.read_grades(P(root)["grades"]) if g.get("grading_version_id") == v3vid
            and g.get("state") == "GRADED_HIT" and g.get("arm_id") == B.ARM]
    check(len(hit3) == 1, "SETUP", f"V3 hit lines {len(hit3)}")
    v3sha = hit3[0].get("grading_dataset_sha256")
    P(root)["rec"].unlink()
    n0 = len(B.notices(root))
    blk = B.grade(root)
    cvid = B._cand_vid(root)
    new = B.notices(root)[n0:]
    B.grade(root)
    again = B.notices(root)[n0 + len(new):]
    rc, o, e = B.release(root, dc)
    tgt = {"date": K.TARGET[0], "session": K.TARGET[1]}
    signed_v3 = [n for n in new if n.get("code") == AF and n.get("arm_id") == B.ARM
                 and (n.get("target") or {}) == tgt and n.get("grading_version_id") == v3vid
                 and n.get("grading_dataset_sha256") == v3sha and n.get("state") == "GRADED_HIT"]
    sad = blk.get("seal_damaged_after_final") or []
    got = {"cand_due": B._due(blk), "due_unsettled": bool(blk.get("due_unsettled")),
           "new_notices": [(n.get("code"), "V3" if n.get("grading_version_id") == v3vid else
                            "V2" if n.get("grading_version_id") == cvid else n.get("grading_version_id"),
                            n.get("state")) for n in new],
           "again": len(again), "sad": [(x.get("state"), x.get("grading_version_id") == v3vid) for x in sad],
           "k3": rc}
    check(len(signed_v3) == 1, "X06", f"no after-final notice signed with V3 for the key: {got}")
    check(not [n for n in new if n.get("grading_version_id") == cvid], "X06",
          f"a notice carries the candidate's identity (Q6): {got}")
    check(len(sad) == 1 and sad[0].get("grading_version_id") == v3vid and sad[0].get("state") == "GRADED_HIT",
          "X06", f"Chapter 13 seal_damaged_after_final does not name V3: {got}")
    check(not again, "X06", f"a second notice on the candidate's re-grade: {got}")
    check(rc == 3 and "no grade line made against candidate" in (o + e), "X06", f"K3 did not wait: {got}")
    return got


TESTS = [test_X01_second_loss_v2_then_v3_then_release, test_X01C_second_loss_v2_then_v3_then_release_checker,
         test_X02_second_loss_v3_only_then_release, test_X02C_second_loss_v3_only_then_release_checker,
         test_X03_record_path_is_a_directory, test_X04_unreadable_record_then_retryable_due_key,
         test_X05_unreadable_record_legacy_block_shows_no_hit, test_X06_a07_damage_is_told_to_the_owner]


def main():
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    ok = n = 0
    for fn in TESTS:
        tid = fn.__name__.split("_")[1]
        if only and tid not in only:
            continue
        n += 1
        try:
            r = fn()
            if tid in XFAIL:
                print(f"{tid} XPASS (strict xfail: {XFAIL[tid]}) {json.dumps(r, default=str)[:300]}", flush=True)
                continue
            print(f"{tid} PASS {json.dumps(r, default=str)[:600]}", flush=True)
            ok += 1
        except AssertionError as e:
            if tid in XFAIL and not str(e).startswith("[SETUP]"):
                print(f"{tid} XFAIL ({XFAIL[tid][:60]}...) {str(e)[:600]}", flush=True)
                ok += 1
                continue
            print(f"{tid} FAIL {str(e)[:1400]}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{tid} CRASH {type(e).__name__}: {e} | {traceback.format_exc()[-800:]}", flush=True)
    if "--report-hits" in sys.argv[1:]:                # round 5b: B's mutant runner reads this
        print(f"MUT_HITS={B.HITS['n']}", flush=True)
    print(f"ATTACK {ok}/{n} PASS", flush=True)
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
