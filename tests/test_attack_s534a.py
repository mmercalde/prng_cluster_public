#!/usr/bin/env python3
"""
Attack s534a on row B193 fix round 3 (one read of the release record). Synthetic practice roots only (dates in
2000), CPU only, under the B133 suite's scratch (B133_SELFTEST_DIR / TMPDIR). No real file is read.

  AS01 The first draw's release line has a DECODED bad member (not an undecodable line), K3's lines for NEXT2
       are valid: the grader writes the matching target-level ERROR_SEAL_DAMAGED on V2 while the error stands
       (a bad line before a valid one does not stop the valid line's evidence). Kills s534a Y04 (line_bad not
       reset per line), which L10 (undecodable first line) does not.
  AS02 K3's two lines for NEXT2 each get not_counted that is not a list (a field error, not a member error):
       error reported, nothing counted, no new deciding line, one notice (Limit A, the field branch). Kills
       s534a Y01 (a field that is not a list does not mark its line), which L14 (member branch) does not.
  AS03 K3's 'released' line for V2 taken out (a crash after the pointer moved, only 'releasing' left) and an
       undecodable line appended: the grader still writes the matching damage line from the 'releasing' line
       while the error stands. Kills s534a Y07 (evidence only from 'released' lines).
Script form: python3 tests/test_attack_s534a.py [AS01 ...]
"""
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_lost_receipt_b193 as LR         # noqa: E402  (its helpers; no test is run by import)

B, K, P = LR.B, LR.K, LR.P
check = B.check


def _rewrite(root, pred, fn):
    rp = P(root)["release"]
    good = rp.read_bytes()
    out, hit = [], 0
    for x in good.split(b"\n"):
        if x:
            o = json.loads(x)
            if pred(o):
                o = fn(o)
                hit += 1
            x = json.dumps(o, separators=(",", ":")).encode("ascii")
        out.append(x)
    time.sleep(0.020)                           # the 1.2 ms stamp edge (B._record_unreadable)
    rp.write_bytes(b"\n".join(out))
    return good, hit


def _has_ev(o):
    nc = o.get("seal_damaged_not_counted")
    return isinstance(nc, list) and any(isinstance(m, dict) and m.get("missing_disproved") for m in nc)


def test_AS01_decoded_bad_member_on_first_draw_line_before_valid_k3_lines():
    root, vault, dc, v3 = LR._seq1_setup("as01")
    v2id, v3id = LR._ident(root, "daily3_candidate.json"), LR._ident(root, v3)
    rcs, n = LR._k3_released_disproved(root, dc, v2id, v3id, "AS01")
    good, hit = _rewrite(root, lambda o: not _has_ev(o),
                         lambda o: dict(o, not_counted=(o.get("not_counted") or []) + [{"arm_id": 5}]))
    check(hit >= 1, "SETUP", f"first-draw lines rewritten: {hit}")
    agree = LR._grader_agrees(root, v2id, n, "AS01")
    sc = LR._error_still_visible(B.grade(root, pointer="daily3_current.json"), "AS01", "bad member present")
    P(root)["release"].write_bytes(good)
    return {"k3": rcs, "grader": agree, "while_bad": sc,
            "after": LR._after_recovery_strict(root, vault, v3, "AS01")}


def test_AS02_k3_lines_not_counted_not_a_list_give_holds_not_evidence():
    root, vault, dc, v3 = LR._seq1_setup("as02")
    v2id, v3id = LR._ident(root, "daily3_candidate.json"), LR._ident(root, v3)
    rcs, n = LR._k3_released_disproved(root, dc, v2id, v3id, "AS02")
    good, hit = _rewrite(root, _has_ev, lambda o: dict(o, not_counted={}))
    check(hit == 2, "SETUP", f"K3's lines with the evidence: {hit}, not 2")
    g0 = len(K.read_grades(P(root)["grades"]))
    blk = B.grade(root, pointer="daily3_current.json")
    new = [g for g in K.read_grades(P(root)["grades"])[g0:] if not g.get("recorded_only")]
    sc = blk["summary_current"]
    check(bool(blk.get("release_record_error")) and not new and len(LR._n2_notices(root)) == 1
          and blk.get("counted_due") is False and blk.get("counted_due_new") is False
          and sc.get("graded") == 0, "AS02",
          f"not_counted not a list: error {blk.get('release_record_error')!r}, new deciding lines "
          f"{[(g.get('ledger_line'), g.get('state')) for g in new]}, notices {len(LR._n2_notices(root))}, "
          f"counted_due {blk.get('counted_due')} new {blk.get('counted_due_new')}, graded {sc.get('graded')}")
    # Beta X-B193-LOST-RECEIPT R2 finding 4 (Limit A as an exact regression test): while the lines are bad,
    # the due grade stays the old ERROR_MISSING and the due key is not among the unsettled keys
    uns = blk.get("release_record_unsettled") or []
    check(B._due(blk) == "ERROR_MISSING" and [B.ARM, *K.NEXT2] not in uns, "AS02",
          f"Limit A while bad: due {B._due(blk)!r}, due key in unsettled {[B.ARM, *K.NEXT2] in uns}, "
          f"unsettled {uns}")
    P(root)["release"].write_bytes(good)
    agree = LR._grader_agrees(root, v2id, n, "AS02")
    return {"k3": rcs, "while_bad": B._due(blk), "grader": agree,
            "after": LR._after_recovery_strict(root, vault, v3, "AS02")}


def test_AS03_releasing_line_alone_gives_evidence_beside_an_error():
    root, vault, dc, v3 = LR._seq1_setup("as03")
    v2id, v3id = LR._ident(root, "daily3_candidate.json"), LR._ident(root, v3)
    rcs, n = LR._k3_released_disproved(root, dc, v2id, v3id, "AS03")
    rp = P(root)["release"]
    good = rp.read_bytes()
    keep = [x for x in good.split(b"\n") if x and not (_has_ev(json.loads(x)) and json.loads(x).get("phase") == "released")]
    check(len(keep) == len([x for x in good.split(b"\n") if x]) - 1, "SETUP", "K3's 'released' line not found once")
    time.sleep(0.020)
    rp.write_bytes(b"\n".join(keep) + b"\n!bad closed line\n")
    agree = LR._grader_agrees(root, v2id, n, "AS03")
    sc = LR._error_still_visible(B.grade(root, pointer="daily3_current.json"), "AS03", "releasing only, bad line")
    rp.write_bytes(good)
    return {"k3": rcs, "grader": agree, "while_bad": sc,
            "after": LR._after_recovery_strict(root, vault, v3, "AS03")}


TESTS = [test_AS01_decoded_bad_member_on_first_draw_line_before_valid_k3_lines,
         test_AS02_k3_lines_not_counted_not_a_list_give_holds_not_evidence,
         test_AS03_releasing_line_alone_gives_evidence_beside_an_error]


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
            print(f"{tid} PASS {json.dumps(r, default=str)[:500]}", flush=True)
            ok += 1
        except AssertionError as e:
            print(f"{tid} FAIL {str(e)[:1000]}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{tid} CRASH {type(e).__name__}: {e} | {traceback.format_exc()[-600:]}", flush=True)
    print(f"ATTACK {ok}/{n} PASS", flush=True)
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
