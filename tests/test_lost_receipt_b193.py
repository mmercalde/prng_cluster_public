#!/usr/bin/env python3
"""
Row B193 (s511a): a lost receipt that is told nowhere. Team Beta X-B133-SEAL-DAMAGE R3 Q2 (OBJECTION LIVE),
owner 2026-12-21 1:12 PM block item 5: "its own row, HIGH, built right after B133 lands, with Beta's two
sequences as end-to-end tests and the Q7 test gaps folded in". Owner 2026-12-10 18:59: "A damaged seal or a
lost receipt must never pass as not sealed ... record it as seal damaged and tell me".

CPU only, synthetic draws only (the seeded values of tests/test_stage_release_k3.py, dates in 2000), every
file under this test's own scratch dir (TMPDIR / B133_SELFTEST_DIR / K3_SELFTEST_DIR). Driven through the
real entry points: Chapter 13's load_sealed_grading (the grader) and scripts/stage_release.py main (K3).
Nothing here measures hit rate.

Sequence 1 (Beta Q2.1): the first draw graded and released (a hit); NEXT2 sealed; the seal files cut back to
their first line while the candidate (V2) is staged and graded (ERROR_MISSING); both second lines put back;
another version V3 of the candidate earns a checked GRADED_HIT; receipt 2 is lost.
  L01 receipt 2 lost BEFORE V2 is graded again (Beta's order): V2 is graded seal damaged, its SEAL_DAMAGED
      notice is on disk before K3 runs, K3 releases V2 as seal damaged with that notice; receipt 2 put back
      before another grade call: the draw is never counted (released pointer, V3, next draw)
  L02 receipt 2 lost AFTER V2 is graded again and before the release: the regrade with every file intact
      already records V2 as seal damaged ('missing' is disproved by V3's checked grade) and tells the owner;
      the same release and recovery checks
  L03 fix round 1 (owner 2026-12-21 3:57 PM block item 1, "The release does not wait"): K3 run on V2's old
      ERROR_MISSING with no regrade releases it at once as seal damaged, not counted, with the SEAL_DAMAGED
      notice K3 writes itself, naming V3's checked grade; the grader's next call on the released pointer
      writes V2's matching target-level ERROR_SEAL_DAMAGED line (regrade_of_state ERROR_MISSING, the
      checked grade in its evidence) and no notice (the same notice_key is on disk); a further call adds
      nothing; receipt 2 lost after the release and put back: the draw is never counted, and V3's re-read
      after the loss is told as V3's own damage
  L07 fix round 1 (item 1), the other order of the receipt loss: receipt 2 lost BEFORE K3, no grade call
      between: five K3 calls in a row never exit 3, the first releases (seal damaged, one notice), the
      other four change nothing; the grader then agrees; receipt back: counts (1, 1) on every view
Sequence 2 (Beta Q2.2): NEXT2 graded a hit on V2; receipt 2 lost; the release record unreadable for one
regrade (mode 000, or one undecodable closed line).
  L04 the loss before the release (Beta's order): the unreadable run counts nothing, returns the loss in
      seal_loss_seen and writes one SEAL_LOSS_SEEN_COUNT_UNSETTLED notice that claims nothing (state null),
      no after-final notice; record readable, released, receipt put back before another grade call: the
      notice stays, one, and no other notice follows
  L05 the loss after the release: the same, on the released pointer
Q7 (Beta R3 Q7, test gaps):
  L06 an ordinary miss while the release record cannot be read: nothing counted (kills "mask only hits")
Fix round 1 (owner 2026-12-21 3:57 PM block item 2, attack s514a G2):
  L08 the loss-seen notice cannot be written during the unreadable run (notices path a directory); the
      recorded-only evidence line is in the grade file; path fixed, record readable, receipt back before
      another grade call: the next run writes exactly one SEAL_LOSS_SEEN notice naming the key from that
      line, three more runs add none, and the line changes no count on any view (four views, every run)
Fix round 2 (owner 2026-12-21 5:23 PM item 1, attack s519a G2-1):
  L09 two grading versions with byte-identical data (V2 and its twin V2b): V2's loss-seen line and notice
      are written; the notices path then fails for V2b; V2b gets its own line (the key carries the version
      id), and its notice is retried on later runs (also from a V2 run) until it is written exactly once;
      three more runs add none; V2's line and notice keep their bytes; no line changes a count on the four
      views (V2, V2b, the released pointer, the next draw); paired inputs with the draw values shifted by
      137 give identical texts after masking, and no draw value is in them
Fix round 3 (owner 2026-12-22 10:05 AM block, B2; Beta R1 Q3, Q9): one read of the release record
  L10 Beta's case: the first draw's release line damaged before K3; K3 releases NEXT2 as seal damaged;
      the grader, the line still damaged, writes the one matching damage line, no second notice, the
      error still reported, the first draw unsettled; repaired: (1, 1) (L03's agreement, damaged line)
  L11 the same with the bad closed line added after K3
  L12 the I/O error on what was the grader's second read: one read now; the wrong answer is gone; the
      one read failing gives neither holds nor evidence, the error reported
  L13 X_GRFILTER (Beta Q9's sequence): a loss-seen line is never a grade; (1, 1) before K3
  L14 a line that gives the error itself (a bad member) gives its holds but no evidence

Run:  python3 -u tests/test_lost_receipt_b193.py          (script form: one line per test)
      pytest tests/test_lost_receipt_b193.py
"""
import contextlib
import json
import re
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_seal_damaged_b133 as B          # noqa: E402  (its helpers; no gate is run by import)
import test_attack_s474a as A               # noqa: E402  (its _seal_next2; no test is run by import)

K = B.K
P = B.P
check = B.check
DMG = B.DMG
AF = "SEAL_DAMAGED_AFTER_FINAL_GRADE"
SD = "SEAL_DAMAGED"
SEEN = "SEAL_LOSS_SEEN_COUNT_UNSETTLED"
N2 = {"date": K.NEXT2[0], "session": K.NEXT2[1]}
TG = {"date": K.TARGET[0], "session": K.TARGET[1]}


# ------------------------------------------------------------------------------------------ helpers --
def _cut_to_first_line(root):
    """Leave only the first line in the synthetic ledger and receipts; returns their saved bytes."""
    q, saved = P(root), {}
    for n in ("led", "rec"):
        b = q[n].read_bytes()
        saved[n] = b
        q[n].write_bytes(b.split(b"\n")[0] + b"\n")
    return saved


def _drop_receipt2(root):
    """Remove only receipt 2 (NEXT2's line); returns the saved receipts bytes."""
    rp = P(root)["rec"]
    b = rp.read_bytes()
    lines = [x for x in b.split(b"\n") if x]
    check(len(lines) == 2, "SETUP", f"receipts lines {len(lines)} (want 2)")
    rp.write_bytes(lines[0] + b"\n")
    return b


def _n2_notices(root, code=None):
    return [n for n in B.notices(root) if n.get("arm_id") == B.ARM and (n.get("target") or {}) == N2
            and (code is None or n.get("code") == code)]


def _ident(root, pointer):
    ptr = json.loads((root / pointer).read_text())
    return ptr["version_id"], ptr["sha256"]


def _first_released(name):
    """practice root; TARGET sealed (a hit), staged, graded, released; NEXT2 sealed (line 2)."""
    B._mods()
    w, root, vault, dc = K.practice_root(name)
    K.seal_now(root)
    B.stage(root, vault)
    check(B._due(B.grade(root)) == "GRADED_HIT", "SETUP", "first draw not a hit")
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B.released(root), "SETUP", f"first release rc {rc} {(o + e)[-200:]}")
    A._seal_next2(root)
    return root, vault, dc


def _seq1_setup(name):
    """Beta Q2.1 steps 1-2 up to V3's checked hit: V2 ERROR_MISSING while the seal files are cut back,
    both second lines put back, V3 GRADED_HIT. Returns (root, vault, dc, v3)."""
    root, vault, dc = _first_released(name)
    saved = _cut_to_first_line(root)
    B.stage(root, vault)
    check(B._due(B.grade(root)) == "ERROR_MISSING", "SETUP", "V2 not ERROR_MISSING while the files are cut")
    for n, b in saved.items():
        P(root)[n].write_bytes(b)
    v3 = B._make_other_version(root)
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a checked hit")
    return root, vault, dc, v3


def _counts(blk):
    """(graded, hits) of the three summaries and the streak, each read strictly (a missing field fails)."""
    sc, sp = blk["summary_current"], blk["summary_arm_draw_pairs"]
    sb, ms = blk["summary_by_arm"][B.ARM], blk["miss_streak"]
    return {"current": (sc["graded"], sc["hits"]), "pairs": (sp["graded"], sp["hits"]),
            "by_arm": (sb["graded"], sb["hits"]), "streak": (ms["counted"], ms["hits"])}


def _only_first_draw_counted(blk, tag, where):
    """Only the first draw (a hit) is counted on this view; the due NEXT2 gives no counted answer."""
    c = _counts(blk)
    check(all(v == (1, 1) for v in c.values()) and not blk.get("counted_due") and not blk.get("counted_due_new"),
          tag, f"{where}: counts {c} counted_due {blk.get('counted_due')} new {blk.get('counted_due_new')}")
    return c


def _sd_notice_before_release(root, v2id, tag, want_codes):
    """Exactly one SEAL_DAMAGED notice for NEXT2, signed with V2, state ERROR_SEAL_DAMAGED, with the codes."""
    sd = _n2_notices(root, SD)
    check(len(sd) == 1 and (sd[0].get("grading_version_id"), sd[0].get("grading_dataset_sha256")) == v2id
          and sd[0].get("state") == DMG, tag,
          f"SEAL_DAMAGED notices for NEXT2 before release: {[(n.get('grading_version_id'), n.get('state')) for n in sd]}")
    codes = {e.get("code") for e in (sd[0].get("damage") or {}).get("evidence", [])}
    check(want_codes <= codes, tag, f"notice evidence codes {sorted(codes)} lack {sorted(want_codes - codes)}")
    return sd[0]


def _released_with_notice(root, dc, notice, tag):
    """K3 releases V2 with NEXT2 as seal damaged, not counted, naming the notice already on disk."""
    n_before = len(B.notices(root))
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B.released(root), tag, f"K3 rc {rc}: {(o + e)[-300:]}")
    rl = B._released_line(root)
    nc = [x for x in rl.get("seal_damaged_not_counted") or [] if (x.get("date"), x.get("session")) == K.NEXT2]
    check(len(nc) == 1 and nc[0].get("state") == DMG and nc[0].get("notice_key") == notice["notice_key"], tag,
          f"release line seal_damaged_not_counted {nc}")
    check(len(B.notices(root)) == n_before, tag, "K3 wrote a notice: the grader's was not on disk before it")
    return rc


def _after_recovery(root, vault, v3, tag):
    """Receipt 2 is back before another grade call; then every view: NEXT2 is never counted."""
    out = {}
    out["released"] = _only_first_draw_counted(B.grade(root, pointer="daily3_current.json"), tag, "released pointer")
    out["v3"] = _only_first_draw_counted(B.grade(root, pointer=v3), tag, "V3 re-read")
    B.stage(root, vault)
    blk = B.grade(root)
    c = _counts(blk)
    check(c["current"] == (1, 1), tag, f"next draw: counts {c}")
    out["next"] = c
    check(not B._after_final_disagrees(root), tag, f"an after-final notice disagrees: {B._after_final_disagrees(root)}")
    return out


# ----------------------------------------------------------------------------------- sequence 1 --
def test_L01_missing_then_loss_then_regrade_release():
    root, vault, dc, v3 = _seq1_setup("l01")
    saved = _drop_receipt2(root)
    v2id = _ident(root, "daily3_candidate.json")
    blk = B.grade(root)
    dg = blk.get("due_grade") or {}
    check(dg.get("state") == DMG, "L01", f"V2 after the loss: {dg.get('state')} ({dg.get('reason')})")
    n = _sd_notice_before_release(root, v2id, "L01", {"MISSING_DISPROVED_BY_CHECKED_GRADE", "PINNED_LINE_LOST"})
    check(not _n2_notices(root, AF), "L01", "an after-final notice beside V2's seal-damaged decision (Q6)")
    _released_with_notice(root, dc, n, "L01")
    P(root)["rec"].write_bytes(saved)
    return {"v2": DMG, "after": _after_recovery(root, vault, v3, "L01")}


def test_L02_missing_then_regrade_then_loss_release():
    root, vault, dc, v3 = _seq1_setup("l02")
    v2id = _ident(root, "daily3_candidate.json")
    blk = B.grade(root)                         # every file intact: 'missing' is disproved by V3's hit
    check(B._due(blk) == DMG, "L02", f"V2 regraded with the files intact: {B._due(blk)}")
    n = _sd_notice_before_release(root, v2id, "L02", {"MISSING_DISPROVED_BY_CHECKED_GRADE"})
    saved = _drop_receipt2(root)
    check(B._due(B.grade(root)) == DMG, "L02", "V2 after the loss")
    check(len(_n2_notices(root)) == 1, "L02", f"notices for NEXT2 {len(_n2_notices(root))} (want 1)")
    _released_with_notice(root, dc, n, "L02")
    P(root)["rec"].write_bytes(saved)
    return {"v2": DMG, "after": _after_recovery(root, vault, v3, "L02")}


def _k3_released_disproved(root, dc, v2id, v3id, tag, calls=1):
    """K3 on V2's governing ERROR_MISSING that V3's checked grade disproves, with no grade call first:
    `calls` release calls in a row. None exits 3; the first releases NEXT2 as seal damaged, not counted, with
    one SEAL_DAMAGED notice written by K3 (signed with V2, the checked grade in its evidence); the others
    change nothing (the tree is the same after each). Returns (exit codes, the notice)."""
    rcs = []
    rc, o, e = B.release(root, dc)
    rcs.append(rc)
    check(rc == 0 and B.released(root), tag, f"K3 on a disproved ERROR_MISSING: rc {rc} {(o + e)[-300:]}")
    sd = _n2_notices(root, SD)
    check(len(_n2_notices(root)) == 1 and len(sd) == 1 and sd[0].get("written_by") == "release"
          and (sd[0].get("grading_version_id"), sd[0].get("grading_dataset_sha256")) == v2id
          and sd[0].get("state") == DMG, tag,
          f"notices for NEXT2 after K3: {[(n.get('code'), n.get('written_by'), n.get('state')) for n in _n2_notices(root)]}")
    ev = {x.get("code"): x for x in (sd[0].get("damage") or {}).get("evidence", [])}
    chk = ev.get("MISSING_DISPROVED_BY_CHECKED_GRADE") or {}
    check((chk.get("grading_version_id"), chk.get("grading_dataset_sha256")) == v3id and chk.get("ledger_line") == 2
          and chk.get("state") in ("GRADED_HIT", "GRADED_MISS"), tag, f"notice evidence {sorted(ev)} {chk}")
    rl = B._released_line(root)
    nc = [x for x in rl.get("seal_damaged_not_counted") or [] if (x.get("date"), x.get("session")) == K.NEXT2]
    check(len(nc) == 1 and nc[0].get("state") == DMG and nc[0].get("notice_key") == sd[0].get("notice_key")
          and (nc[0].get("missing_disproved") or {}).get("grading_version_id") == v3id[0], tag,
          f"release line seal_damaged_not_counted {nc}")
    after = K.tree_sha(root, False)
    for _ in range(calls - 1):
        rc, o, e = B.release(root, dc)
        rcs.append(rc)
        check(rc == 0 and K.tree_sha(root, False) == after, tag,
              f"K3 call {len(rcs)}: rc {rc}, tree changed {K.tree_sha(root, False) != after} {(o + e)[-200:]}")
    return rcs, sd[0]


def _grader_agrees(root, v2id, notice, tag):
    """The grader's next call on the released pointer (V2): exactly one new line for NEXT2 on V2 that decides,
    the target-level ERROR_SEAL_DAMAGED that K3 released (regrade_of_state ERROR_MISSING, the checked grade in
    its evidence), and no notice (the one on disk has its notice_key). A second call adds nothing."""
    n0 = len(K.read_grades(P(root)["grades"]))
    blk = B.grade(root, pointer="daily3_current.json")
    new = K.read_grades(P(root)["grades"])[n0:]
    tl = [g for g in new if g.get("ledger_line") is None and (g.get("target") or {}).get("date") == K.NEXT2[0]
          and (g.get("grading_version_id"), g.get("grading_dataset_sha256")) == v2id]
    deciding = [g for g in new if not g.get("recorded_only")]
    check(B._due(blk) == DMG and len(tl) == 1 and tl[0].get("state") == DMG and deciding == tl
          and tl[0].get("regrade_of_state") == "ERROR_MISSING"
          and "MISSING_DISPROVED_BY_CHECKED_GRADE" in B.codes(tl[0]), tag,
          f"grader after K3: due {B._due(blk)}, new lines {[(g.get('ledger_line'), g.get('state'), g.get('recorded_only')) for g in new]}")
    nn = _n2_notices(root)
    check([n.get("notice_key") for n in nn] == [notice["notice_key"]], tag,
          f"notices after the grader's call {[(n.get('code'), n.get('written_by')) for n in nn]}")
    n1 = len(K.read_grades(P(root)["grades"]))
    B.grade(root, pointer="daily3_current.json")
    check(len(K.read_grades(P(root)["grades"])) == n1 and len(_n2_notices(root)) == 1, tag,
          "a further grade call added a line or a notice")
    return {"due": B._due(blk), "new_lines": len(new), "decides": tl[0].get("state")}


def _after_recovery_strict(root, vault, v3, tag):
    """_after_recovery, with the next draw read as strictly as the others: (1, 1) on all four views and both
    due flags false."""
    out = {}
    out["released"] = _only_first_draw_counted(B.grade(root, pointer="daily3_current.json"), tag, "released pointer")
    out["v3"] = _only_first_draw_counted(B.grade(root, pointer=v3), tag, "V3 re-read")
    B.stage(root, vault)
    out["next"] = _only_first_draw_counted(B.grade(root), tag, "next draw")
    check(not B._after_final_disagrees(root), tag, f"an after-final notice disagrees: {B._after_final_disagrees(root)}")
    return out


def test_L03_release_does_not_wait_on_disproved_missing():
    """Fix round 1 (owner 2026-12-21 3:57 PM block item 1). Was (s511a): K3 exit 3 until a grade call. Now:
    K3 releases at once with its own notice; the grader agrees; the receipt loss after the release."""
    root, vault, dc, v3 = _seq1_setup("l03")
    v2id, v3id = _ident(root, "daily3_candidate.json"), _ident(root, v3)
    rcs, n = _k3_released_disproved(root, dc, v2id, v3id, "L03")
    agree = _grader_agrees(root, v2id, n, "L03")
    saved = _drop_receipt2(root)                # the second loss after the release
    b3 = B.grade(root, pointer=v3)
    n3 = [x for x in _n2_notices(root, SD) if (x.get("grading_version_id"), x.get("grading_dataset_sha256")) == v3id]
    check(B._due(b3) == DMG and len(n3) == 1 and not _n2_notices(root, AF), "L03",
          f"V3 after the loss: {B._due(b3)}, V3 SEAL_DAMAGED notices {len(n3)}, AF {len(_n2_notices(root, AF))}")
    P(root)["rec"].write_bytes(saved)
    return {"k3": rcs, "grader": agree, "after": _after_recovery_strict(root, vault, v3, "L03")}


def test_L07_loss_before_k3_five_calls_no_wait():
    """Fix round 1 (item 1), receipt 2 lost before K3 (no grade call between): five K3 calls never exit 3."""
    root, vault, dc, v3 = _seq1_setup("l07")
    v2id, v3id = _ident(root, "daily3_candidate.json"), _ident(root, v3)
    saved = _drop_receipt2(root)
    rcs, n = _k3_released_disproved(root, dc, v2id, v3id, "L07", calls=5)
    check(3 not in rcs, "L07", f"exit codes {rcs}")
    agree = _grader_agrees(root, v2id, n, "L07")
    P(root)["rec"].write_bytes(saved)
    return {"k3": rcs, "grader": agree, "after": _after_recovery_strict(root, vault, v3, "L07")}


# ----------------------------------------------------------------------------------- sequence 2 --
def _seq2(name, how, release_first):
    root, vault, dc = _first_released(name)
    B.stage(root, vault)
    check(B._due(B.grade(root)) == "GRADED_HIT", "SETUP", "V2 not a hit")
    v2id = _ident(root, "daily3_candidate.json")
    if release_first:
        rc, o, e = B.release(root, dc)
        check(rc == 0 and B.released(root), "SETUP", f"release rc {rc}")
    saved = _drop_receipt2(root)
    ptr = "daily3_current.json" if release_first else "daily3_candidate.json"
    with B._record_unreadable(root, how):
        blk = B.grade(root, pointer=ptr)
    tag = "L05" if release_first else "L04"
    ok, got = B._no_count(blk)
    check(blk.get("release_record_error") and ok, tag, f"{how}, unreadable run counted: {got}")
    seen = [x for x in blk.get("seal_loss_seen") or [] if x.get("arm_id") == B.ARM and x.get("target") == N2]
    check(len(seen) == 1 and (seen[0].get("grading_version_id"), seen[0].get("grading_dataset_sha256")) == v2id
          and "state" not in seen[0], tag, f"{how}: Chapter 13 seal_loss_seen {seen}")
    ev = {e.get("code"): e for e in seen[0]["damage"]["evidence"]}
    chk = ev.get("CHECKED_GRADE_SEEN") or {}
    check("PINNED_LINE_LOST" in ev and chk.get("state") == "GRADED_HIT" and chk.get("ledger_line") == 2
          and chk.get("grading_version_id") == v2id[0], tag, f"{how}: evidence {sorted(ev)} checked {chk}")
    nn = _n2_notices(root)
    check(len(nn) == 1 and nn[0].get("code") == SEEN and nn[0].get("state") is None
          and (nn[0].get("grading_version_id"), nn[0].get("grading_dataset_sha256")) == v2id
          and "no claim" in (nn[0].get("message") or ""), tag,
          f"{how}: notices for NEXT2 after the unreadable run {[(n.get('code'), n.get('state')) for n in nn]}")
    check(not blk.get("seal_damaged_after_final"), tag, f"{how}: an after-final entry while unsettled")
    if not release_first:
        rc, o, e = B.release(root, dc)
        check(rc == 0 and B.released(root), tag, f"{how}: release after recovery rc {rc} {(o + e)[-200:]}")
    P(root)["rec"].write_bytes(saved)           # recovery before another grade call
    b = B.grade(root, pointer="daily3_current.json")
    c = _counts(b)
    check(all(v == (2, 2) for v in c.values()), tag, f"{how}: after recovery counts {c} (the checked hit stands)")
    nn2 = _n2_notices(root)
    check([n.get("notice_key") for n in nn2] == [nn[0].get("notice_key")], tag,
          f"{how}: notices after recovery {[(n.get('code'), n.get('state')) for n in nn2]}")
    return {"seen": len(seen), "notice": nn[0].get("code"), "after": c}


def test_L04_unreadable_record_loss_before_release():
    return {how: _seq2(f"l04{how}", how, release_first=False) for how in ("mode000", "undecodable")}


def test_L05_unreadable_record_loss_after_release():
    return {how: _seq2(f"l05{how}", how, release_first=True) for how in ("mode000", "undecodable")}


# ------------------------------------------------------------------------------------------- Q7 --
def test_L06_unreadable_record_ordinary_miss_not_counted():
    """Beta R3 Q7 (the 'mask only hits' mutation at pool_contract existing_r): the first draw graded an
    ordinary GRADED_MISS and released; the release record unreadable (mode 000): re-reading the released
    pointer counts nothing (the miss is unsettled too); readable again the miss counts once (one graded,
    no hit, one consecutive miss)."""
    pc, _ = B._mods()
    w, root, vault, dc = K.practice_root("l06")
    pc.append_sealed(P(root)["led"], [K.make_record(B._pool_miss(), pc.utc_now_z(), arm=B.ARM)])
    B.stage(root, vault)
    check(B._due(B.grade(root)) == "GRADED_MISS", "SETUP", "not a miss")
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B.released(root), "SETUP", f"release rc {rc}")
    with B._record_unreadable(root, "mode000"):
        b = B.grade(root, pointer="daily3_current.json")
    ok, got = B._no_count(b)
    check(b.get("release_record_error") and ok and [B.ARM, *K.TARGET] in (b.get("release_record_unsettled") or []),
          "L06", f"unreadable: {got}")
    b = B.grade(root, pointer="daily3_current.json")
    c = _counts(b)
    check(all(v == (1, 0) for v in c.values()) and b["miss_streak"].get("consecutive_misses") == 1, "L06",
          f"readable again: {c} streak {b.get('miss_streak')}")
    return {"unreadable": got, "readable": c}


# ------------------------------------------------------------------------- fix round 1, item 2 --
def _loss_lines(root):
    return [g for g in K.read_grades(P(root)["grades"]) if g.get("record") == "seal_loss_seen"]


def _view(blk):
    c = _counts(blk)
    return dict(c, counted_due=blk.get("counted_due"), counted_due_new=blk.get("counted_due_new"),
                due=B._due(blk))


def _same_without_line(root, pointer, tag, where):
    """The loss-seen line changes no count: a copy of the root with that line taken out of its grade file
    gives the same four views, both due flags and the same due state as the root itself, on this pointer."""
    import shutil
    twin = root.parent / (root.name + "_twin")
    if twin.exists():
        shutil.rmtree(twin)
    shutil.copytree(root, twin)
    gp = P(twin)["grades"]
    keep = [x for x in gp.read_bytes().split(b"\n") if x and b'"record":"seal_loss_seen"' not in x]
    check(len(keep) == len([x for x in gp.read_bytes().split(b"\n") if x]) - 1, tag, f"{where}: twin has no line to drop")
    gp.write_bytes(b"\n".join(keep) + b"\n")
    with_line = _view(B.grade(root, pointer=pointer))
    without = _view(B.grade(twin, pointer=pointer))
    shutil.rmtree(twin)
    check(with_line == without, tag, f"{where}: with the line {with_line}, without it {without}")
    return with_line


def test_L08_failed_loss_seen_notice_retried_from_its_line():
    """Fix round 1 (owner 2026-12-21 3:57 PM block item 2, attack s514a G2 / AT09)."""
    root, vault, dc = _first_released("l08")
    B.stage(root, vault)
    check(B._due(B.grade(root)) == "GRADED_HIT", "SETUP", "V2 not a hit")
    v2id = _ident(root, "daily3_candidate.json")
    saved = _drop_receipt2(root)
    npath = P(root)["notices"]
    keep = npath.read_bytes() if npath.is_file() else None
    if npath.exists():
        npath.unlink()
    npath.mkdir()                                # the notice cannot be written
    with B._record_unreadable(root, "mode000"):
        blk = B.grade(root)
    ok, got = B._no_count(blk)
    fails = [f for f in blk.get("owner_notice_failures") or [] if f.get("target") == N2]
    check(ok and len(fails) == 1 and fails[0].get("code") == SEEN, "L08", f"unreadable run: {got}; failures {fails}")
    ll = _loss_lines(root)
    check(len(ll) == 1 and ll[0].get("state") is None and ll[0].get("recorded_only") is True
          and ll[0].get("in_hit_rate") is False and ll[0].get("ledger_line") is None
          and ll[0].get("first_for_key") is False and ll[0].get("target") == N2 and ll[0].get("arm_id") == B.ARM
          and (ll[0].get("grading_version_id"), ll[0].get("grading_dataset_sha256")) == v2id, "L08",
          f"loss-seen lines in the grade file {ll}")
    npath.rmdir()
    if keep is not None:
        npath.write_bytes(keep)
    P(root)["rec"].write_bytes(saved)           # record readable, receipt back, before another grade call
    views = {"candidate": _same_without_line(root, "daily3_candidate.json", "L08", "first readable run")}
    nn = _n2_notices(root)
    check(len(nn) == 1 and nn[0].get("code") == SEEN and nn[0].get("state") is None
          and (nn[0].get("grading_version_id"), nn[0].get("grading_dataset_sha256")) == v2id
          and nn[0].get("target") == N2 and nn[0].get("arm_id") == B.ARM, "L08",
          f"notices for NEXT2 after the first readable run {[(n.get('code'), n.get('state')) for n in nn]}")
    for i in range(3):
        b = B.grade(root)
        check(not (b.get("owner_notice_failures") or []), "L08", f"run {i + 2}: failures {b.get('owner_notice_failures')}")
    check([n.get("notice_key") for n in _n2_notices(root)] == [nn[0]["notice_key"]] and len(_loss_lines(root)) == 1,
          "L08", f"after three more runs: notices {len(_n2_notices(root))}, lines {len(_loss_lines(root))}")
    views["candidate_after_3"] = _same_without_line(root, "daily3_candidate.json", "L08", "after three more runs")
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B.released(root), "L08", f"K3 rc {rc} {(o + e)[-200:]}")
    views["released"] = _same_without_line(root, "daily3_current.json", "L08", "released pointer")
    B.stage(root, vault)
    views["next"] = _same_without_line(root, "daily3_candidate.json", "L08", "next draw")
    check(views["released"]["current"] == (2, 2) and len(_n2_notices(root)) == 1, "L08",
          f"after release: {views['released']}, notices {len(_n2_notices(root))}")
    return {"failure": fails[0].get("code"), "notices": [n.get("code") for n in _n2_notices(root)], "views": views}


# ------------------------------------------------------------------------- fix round 2, item 1 --
_MASK = [(re.compile(r"[0-9a-f]{64}"), "<SHA>"), (re.compile(r"[0-9a-f]{12}"), "<H12>"),
         (re.compile(r"\d{4}-\d\d-\d\dT[0-9:.]+Z"), "<T>"), (re.compile(r"/[^\s\"']+"), "<PATH>")]


def _mask(s, vids):
    for v, lab in vids:                         # the two version ids by name first (they hold a stamp)
        s = s.replace(v, lab)
    for rx, r in _MASK:
        s = rx.sub(r, s)
    return s


def _twin_same_bytes(root):
    """Another pointer to the candidate's own file: the same bytes (same sha256), another version id (another
    publication stamp, the same sha suffix). From attack s519a E04."""
    ptr = json.loads((root / "daily3_candidate.json").read_text())
    head, suf = ptr["version_id"].rsplit("-", 1)
    stamp = head[:-1]
    vid = stamp[:-1] + ("0" if stamp[-1] != "0" else "1") + head[-1] + "-" + suf
    (root / f"{vid}.json").write_bytes((root / ptr["filename"]).read_bytes())
    ptr.update(version_id=vid, filename=f"{vid}.json")
    (root / "daily3_twin.json").write_text(json.dumps(ptr, indent=2))
    return "daily3_twin.json"


def _lines_of(root, vid):
    return [g for g in _loss_lines(root) if g.get("grading_version_id") == vid]


def _seen_of(root, vid):
    return [n for n in _n2_notices(root, SEEN) if n.get("grading_version_id") == vid]


def _raw_loss_lines(root):
    return [x for x in P(root)["grades"].read_bytes().split(b"\n") if b'"record":"seal_loss_seen"' in x]


def _same_without_lines(root, pointer, tag, where):
    """Every loss-seen line taken out of a copy of the root: the same four views, both due flags and the
    same due state as the root itself, on this pointer."""
    import shutil
    twin = root.parent / (root.name + "_nolines")
    if twin.exists():
        shutil.rmtree(twin)
    shutil.copytree(root, twin)
    gp = P(twin)["grades"]
    allx = [x for x in gp.read_bytes().split(b"\n") if x]
    keep = [x for x in allx if b'"record":"seal_loss_seen"' not in x]
    check(len(allx) - len(keep) == 2, tag, f"{where}: {len(allx) - len(keep)} loss-seen lines to drop (want 2)")
    gp.write_bytes(b"\n".join(keep) + b"\n")
    with_line = _view(B.grade(root, pointer=pointer))
    without = _view(B.grade(twin, pointer=pointer))
    shutil.rmtree(twin)
    check(with_line == without, tag, f"{where}: with the lines {with_line}, without them {without}")
    return with_line


def _l09_run(name, shift):
    """One L09 sequence with the draw values of TARGET and NEXT2 shifted by `shift` mod 1000. Returns the
    masked texts (lines, notices, failure entries, Chapter 13's SEAL LOSS lines) and the results."""
    import contextlib
    import io
    saved_val = dict(K.VAL)
    buf = io.StringIO()
    try:
        for k in (K.TARGET, K.NEXT2):
            K.VAL[k] = (saved_val[k] + shift) % 1000
        check(len(set(K.VAL.values())) == len(K.VAL), "SETUP", "shift made two values equal")
        root, vault, dc = _first_released(name)
        B.stage(root, vault)
        check(B._due(B.grade(root)) == "GRADED_HIT", "SETUP", "V2 not a hit")
        tw = _twin_same_bytes(root)
        check(B._due(B.grade(root, pointer=tw)) == "GRADED_HIT", "SETUP", "V2b not a hit")
        v2, v2b = _ident(root, "daily3_candidate.json"), _ident(root, tw)
        check(v2[1] == v2b[1] and v2[0] != v2b[0], "SETUP", f"not the same bytes under two versions: {v2} {v2b}")
        saved = _drop_receipt2(root)
        npath = P(root)["notices"]
        fails = []
        with contextlib.redirect_stdout(buf):
            with B._record_unreadable(root, "mode000"):
                b1 = B.grade(root)                               # V2: line and notice written
            fails += b1.get("owner_notice_failures") or []
            check(not fails and len(_lines_of(root, v2[0])) == 1 and len(_seen_of(root, v2[0])) == 1, "L09",
                  f"V2's unreadable run: failures {fails}, lines {len(_lines_of(root, v2[0]))}, "
                  f"notices {len(_seen_of(root, v2[0]))}")
            v2_line = [x for x in _raw_loss_lines(root)]
            v2_notice = json.dumps(_seen_of(root, v2[0]), sort_keys=True)
            keep = npath.read_bytes()
            npath.unlink()
            npath.mkdir()                                        # the notices path fails for V2b
            with B._record_unreadable(root, "mode000"):
                b2 = B.grade(root, pointer=tw)                   # V2b: its own line; its notice fails
                b3 = B.grade(root)                               # V2 run: V2b's retry fails again
            f2 = [f for f in b2.get("owner_notice_failures") or [] if f.get("code") == SEEN]
            f3 = [f for f in b3.get("owner_notice_failures") or [] if f.get("code") == SEEN]
            fails += f2 + f3
            lb = _lines_of(root, v2b[0])
            # the notices path is a directory, so no notice can be read as on disk: V2's own notice is
            # tried again and fails too (append_owner_notice would not write it twice). V2b's notice key
            # is the one failure key that is not V2's, the same on both runs
            k2 = json.loads(v2_notice)[0]["notice_key"]
            kb2 = {f.get("notice_key") for f in f2} - {k2}
            kb3 = {f.get("notice_key") for f in f3} - {k2}
            check(len(kb2) == 1 and kb2 == kb3 and len(lb) == 1 and len(_lines_of(root, v2[0])) == 1
                  and lb[0].get("grading_dataset_sha256") == v2b[1] and lb[0].get("state") is None
                  and lb[0].get("recorded_only") is True and lb[0].get("in_hit_rate") is False
                  and lb[0].get("grade_key") == ["seal_loss_seen", B.ARM, N2["date"], N2["session"], v2b[1], v2b[0]],
                  "L09", f"V2b: failure keys not V2's {kb2}, {kb3}; V2b lines {lb}; V2 lines {len(_lines_of(root, v2[0]))}")
            npath.rmdir()
            npath.write_bytes(keep)
            with B._record_unreadable(root, "mode000"):
                b4 = B.grade(root)                               # a V2 run retries V2b's notice from its line
            check(not (b4.get("owner_notice_failures") or []) and len(_seen_of(root, v2b[0])) == 1
                  and _seen_of(root, v2b[0])[0].get("notice_key") in kb2, "L09",
                  f"retry on a V2 run: failures {b4.get('owner_notice_failures')}, V2b notices "
                  f"{len(_seen_of(root, v2b[0]))}")
            P(root)["rec"].write_bytes(saved)                    # record readable, receipt back
            for i, ptr in enumerate(("daily3_candidate.json", tw, "daily3_candidate.json")):
                b = B.grade(root, pointer=ptr)
                check(not (b.get("owner_notice_failures") or []), "L09", f"run {i + 1} of 3: failures")
        seen = _n2_notices(root, SEEN)
        check(len(seen) == 2 and sorted(n.get("grading_version_id") for n in seen) == sorted([v2[0], v2b[0]])
              and len({n.get("notice_key") for n in seen}) == 2 and all(n.get("state") is None for n in seen), "L09",
              f"after three more runs: SEAL_LOSS_SEEN notices {[(n.get('grading_version_id'), n.get('state')) for n in seen]}")
        check(len(_loss_lines(root)) == 2 and _raw_loss_lines(root)[:1] == v2_line
              and json.dumps(_seen_of(root, v2[0]), sort_keys=True) == v2_notice, "L09",
              "V2's line or notice changed, or a line was added")
        views = {"V2": _same_without_lines(root, "daily3_candidate.json", "L09", "V2"),
                 "V2b": _same_without_lines(root, tw, "L09", "V2b")}
        rc, o, e = B.release(root, dc)
        check(rc == 0 and B.released(root), "L09", f"K3 rc {rc} {(o + e)[-200:]}")
        views["released"] = _same_without_lines(root, "daily3_current.json", "L09", "released pointer")
        B.stage(root, vault)
        views["next"] = _same_without_lines(root, "daily3_candidate.json", "L09", "next draw")
        check(views["released"]["current"] == (2, 2) and len(_n2_notices(root, SEEN)) == 2, "L09",
              f"after release: {views['released']}, notices {len(_n2_notices(root, SEEN))}")
        vids = [(v2b[0], "<V2B>"), (v2[0], "<V2>")]
        texts = {"lines": _mask(json.dumps([dict(g, graded_at_utc=None) for g in _loss_lines(root)], sort_keys=True), vids),
                 "notices": _mask(json.dumps([dict(n, written_at_utc=None) for n in seen], sort_keys=True), vids),
                 "failures": _mask(json.dumps(fails, sort_keys=True), vids),
                 "print": _mask("\n".join(x for x in buf.getvalue().splitlines() if "SEAL LOSS" in x), vids)}
        return texts, {"views": views, "values": (K.VAL[K.TARGET], K.VAL[K.NEXT2])}
    finally:
        K.VAL.clear()
        K.VAL.update(saved_val)


def test_L09_loss_seen_line_per_version_same_bytes():
    """Fix round 2 (owner 2026-12-21 5:23 PM item 1, attack s519a G2-1)."""
    ta, ra = _l09_run("l09a", 0)
    tb, rb = _l09_run("l09b", 137)
    diff = [k for k in ta if ta[k] != tb[k]]
    vals = [str(v) for v in ra["values"] + rb["values"]]
    leak = [k for k in ta for v in vals if re.search(rf"(?<![0-9]){v}(?![0-9])", ta[k] + tb[k])]
    empty = [k for k in ta if ta[k] in ("", "[]")]
    check(not empty, "L09", f"nothing to compare in {empty}")
    check(ra["values"] != rb["values"] and not diff and not leak, "L09",
          f"paired texts differ: {diff}; draw value seen in {leak}")
    return {"views": ra["views"], "pairs": [ra["values"], rb["values"]], "compared": list(ta)}


# ------------------------------------------------------------------------- fix round 3 (Beta R1 Q3) --
# Owner 2026-12-22 10:05 AM block, B2: the grader reads the release record ONCE; the valid lines give
# their holds and K3's missing_disproved evidence together, also when another line is damaged.
def _damage_first_byte(root):
    """The first release line (the first draw's) made undecodable: its first byte '{' -> '!'. Returns
    a function that puts the byte back."""
    rp = P(root)["release"]
    b = rp.read_bytes()
    check(b[:1] == b"{", "SETUP", "the release record does not start with '{'")
    time.sleep(0.020)                           # the 1.2 ms stamp edge (see B._record_unreadable)
    rp.write_bytes(b"!" + b[1:])

    def repair():
        x = rp.read_bytes()
        check(x[:1] == b"!", "SETUP", "the damaged byte is not there to repair")
        rp.write_bytes(b"{" + x[1:])
    return repair


def _error_still_visible(blk, tag, where):
    """The read error is reported; NEXT2 is seal damaged, not missing, in summary_current; no counted
    answer for the due draw; the first draw (a bad line could name it) is unsettled; NEXT2 is not
    (K3's valid line holds it: its holds are kept beside the error)."""
    sc = blk["summary_current"]
    check(bool(blk.get("release_record_error")) and sc.get("seal_damaged") == 1 and sc.get("missing", 0) == 0
          and blk.get("counted_due") is False and blk.get("counted_due_new") is False
          and [B.ARM, *K.TARGET] in (blk.get("release_record_unsettled") or [])
          and [B.ARM, *K.NEXT2] not in (blk.get("release_record_unsettled") or []), tag,
          f"{where}: error {blk.get('release_record_error')!r}, summary_current "
          f"{ {k: v for k, v in sc.items() if isinstance(v, int)} }, counted_due {blk.get('counted_due')} "
          f"new {blk.get('counted_due_new')}, unsettled {blk.get('release_record_unsettled')}")
    return {k: v for k, v in sc.items() if isinstance(v, int)}


def test_L10_damaged_first_line_before_k3():
    """Beta R1 Q3 steps 1-3 (and L03's grader agreement repeated with the damaged first line still
    present). _seq1_setup, the first draw's release line made undecodable, K3 with no regrade: K3 exit
    0 names ValueError, releases NEXT2 as seal damaged with one notice. The grader (the line still
    damaged) writes exactly one matching target-level ERROR_SEAL_DAMAGED line on V2 and no notice; a
    further call adds nothing; both due flags false; seal_damaged 1, missing 0; the read error still
    reported; the first draw unsettled. Then receipt 2 lost after the release and put back (as L03).
    The line repaired: the first draw counts, (1, 1) on every view."""
    root, vault, dc, v3 = _seq1_setup("l10")
    v2id, v3id = _ident(root, "daily3_candidate.json"), _ident(root, v3)
    repair = _damage_first_byte(root)
    rc, o, e = B.release(root, dc)
    check("ValueError" in o + e, "L10", f"K3 does not name the read error: {(o + e)[-300:]}")
    rcs = [rc]
    # _k3_released_disproved's checks, on the release already made
    sd = _n2_notices(root, SD)
    check(rc == 0 and B.released(root) and len(_n2_notices(root)) == 1 and len(sd) == 1
          and sd[0].get("written_by") == "release", "L10",
          f"K3 rc {rc}, notices {[(n.get('code'), n.get('written_by')) for n in _n2_notices(root)]}")
    agree = _grader_agrees(root, v2id, sd[0], "L10")
    sc = _error_still_visible(B.grade(root, pointer="daily3_current.json"), "L10", "damaged line present")
    saved = _drop_receipt2(root)                # L03: the second loss after the release
    B.grade(root, pointer=v3)
    P(root)["rec"].write_bytes(saved)
    check(len(_n2_notices(root, SD)) == 2 and not _n2_notices(root, AF), "L10",
          f"after V3's loss: SD notices {len(_n2_notices(root, SD))} (V2's, V3's), AF {len(_n2_notices(root, AF))}")
    repair()
    return {"k3": rcs, "grader": agree, "while_damaged": sc,
            "after": _after_recovery_strict(root, vault, v3, "L10")}


def test_L11_damaged_line_added_after_k3():
    """Beta R1 Q3, the bad closed line added AFTER K3. K3 releases (one notice); then an undecodable
    closed line is appended to the record: the grader writes the matching damage line from K3's valid
    line, no second notice, the error still reported, the first draw unsettled. The line taken out:
    (1, 1) on every view."""
    root, vault, dc, v3 = _seq1_setup("l11")
    v2id, v3id = _ident(root, "daily3_candidate.json"), _ident(root, v3)
    rcs, n = _k3_released_disproved(root, dc, v2id, v3id, "L11")
    rp = P(root)["release"]
    good = rp.read_bytes()
    time.sleep(0.020)
    rp.write_bytes(good + b"!bad closed line\n")
    agree = _grader_agrees(root, v2id, n, "L11")
    sc = _error_still_visible(B.grade(root, pointer="daily3_current.json"), "L11", "bad line present")
    rp.write_bytes(good)
    return {"k3": rcs, "grader": agree, "while_damaged": sc,
            "after": _after_recovery_strict(root, vault, v3, "L11")}


@contextlib.contextmanager
def _release_reads(fail_from):
    """Counts the grader's reads of the release record (pool_contract._jsonl_closed_lines on that file)
    and raises OSError(EIO) from read number `fail_from` on (1 = every read)."""
    import errno
    pc, _ = B._mods()
    real = pc._jsonl_closed_lines
    n = {"reads": 0}

    def fake(p, *a, **kw):
        if Path(p).name == pc.RELEASE_RECORD_NAME:
            n["reads"] += 1
            if n["reads"] >= fail_from:
                raise OSError(errno.EIO, "injected read error")
        return real(p, *a, **kw)
    pc._jsonl_closed_lines = fake
    try:
        yield n
    finally:
        pc._jsonl_closed_lines = real


def test_L12_io_error_on_what_was_the_second_read():
    """Beta R1 Q3, the I/O error on the grader's second read of a valid record. Now there is one read:
    with an error injected from the second read on, each grade call still reads the file once, writes
    the matching damage line and reports no error (the wrong ERROR_MISSING is gone). Then the one read
    failing: the error is reported, both keys are unsettled (no holds are taken), nothing is counted,
    and no line or notice is added."""
    root, vault, dc, v3 = _seq1_setup("l12")
    v2id, v3id = _ident(root, "daily3_candidate.json"), _ident(root, v3)
    rcs, n = _k3_released_disproved(root, dc, v2id, v3id, "L12")
    with _release_reads(fail_from=2) as r2:
        agree = _grader_agrees(root, v2id, n, "L12")
    check(r2["reads"] == 2, "L12", f"two grade calls in _grader_agrees read the record {r2['reads']} times, not once each")
    with _release_reads(fail_from=2) as r3:
        b3 = B.grade(root, pointer="daily3_current.json")
    check(r3["reads"] == 1 and not b3.get("release_record_error"), "L12",
          f"one grade call: reads {r3['reads']}, error {b3.get('release_record_error')!r}")
    g0, n0 = len(K.read_grades(P(root)["grades"])), len(B.notices(root))
    with _release_reads(fail_from=1) as r1:
        b1 = B.grade(root, pointer="daily3_current.json")
    ok, got = B._no_count(b1)
    err = b1.get("release_record_error") or ""
    uns = b1.get("release_record_unsettled") or []
    check(r1["reads"] == 1 and err.startswith("OSError") and ok
          and [B.ARM, *K.TARGET] in uns and [B.ARM, *K.NEXT2] in uns
          and len(K.read_grades(P(root)["grades"])) == g0 and len(B.notices(root)) == n0, "L12",
          f"the one read fails: reads {r1['reads']}, error {err!r}, counts {got}, unsettled {uns}, "
          f"lines {len(K.read_grades(P(root)['grades'])) - g0} new, notices {len(B.notices(root)) - n0} new")
    return {"k3": rcs, "grader": agree, "one_read_fails": got,
            "after": _after_recovery_strict(root, vault, v3, "L12")}


def test_L13_loss_seen_line_not_a_grade_x_grfilter():
    """Beta R1 Q9, X_GRFILTER (the grader keeps loss-seen lines among the grades): _seq1_setup, V2
    regraded intact (seal damaged: disproved), receipt 2 lost, V3 graded with the record mode 000 (the
    loss-seen line is written), receipt and record back, the still-current first draw read before K3:
    only the first draw counts, (1, 1) on every view (the mutant gave (2, 2))."""
    root, vault, dc, v3 = _seq1_setup("l13")
    check(B._due(B.grade(root)) == DMG, "SETUP", "V2 not seal damaged on its intact regrade")
    saved = _drop_receipt2(root)
    with B._record_unreadable(root, "mode000"):
        B.grade(root, pointer=v3)
    P(root)["rec"].write_bytes(saved)
    check(len(_loss_lines(root)) == 1, "SETUP", f"loss-seen lines {len(_loss_lines(root))}, not 1")
    blk = B.grade(root, pointer="daily3_current.json")
    c = _counts(blk)
    check(all(v == (1, 1) for v in c.values()), "L13", f"the first draw read before K3: counts {c}")
    return {"current_before_k3": c}


def test_L14_line_with_a_bad_member_gives_holds_not_evidence():
    """Fix round 3: a release line that gives the error itself (one member of its seal_damaged_not_counted
    names no str arm_id) gives its good holds but no evidence (unchanged from before this round: any
    error gave no evidence). K3's two lines for NEXT2 each get that bad member: the error is reported,
    NEXT2 stays held (nothing counted for it) and no line decides it from the damaged lines (no new
    deciding line, no second notice). The members taken out: the grader agrees as in L03."""
    root, vault, dc, v3 = _seq1_setup("l14")
    v2id, v3id = _ident(root, "daily3_candidate.json"), _ident(root, v3)
    rcs, n = _k3_released_disproved(root, dc, v2id, v3id, "L14")
    rp = P(root)["release"]
    good = rp.read_bytes()
    out, hit = [], 0
    for x in good.split(b"\n"):
        if x:
            o = json.loads(x)
            nc = o.get("seal_damaged_not_counted")
            if isinstance(nc, list) and any(isinstance(m, dict) and m.get("missing_disproved") for m in nc):
                o["seal_damaged_not_counted"] = nc + [{"arm_id": 5, "date": K.NEXT2[0], "session": K.NEXT2[1]}]
                hit += 1
            x = json.dumps(o, separators=(",", ":")).encode("ascii")
        out.append(x)
    check(hit == 2, "SETUP", f"K3's lines with the evidence: {hit}, not 2 (releasing, released)")
    time.sleep(0.020)
    rp.write_bytes(b"\n".join(out))
    g0 = len(K.read_grades(P(root)["grades"]))
    blk = B.grade(root, pointer="daily3_current.json")
    new = [g for g in K.read_grades(P(root)["grades"])[g0:] if not g.get("recorded_only")]
    sc = blk["summary_current"]
    check(bool(blk.get("release_record_error")) and not new and len(_n2_notices(root)) == 1
          and blk.get("counted_due") is False and blk.get("counted_due_new") is False
          and sc.get("graded") == 0, "L14",
          f"bad member: error {blk.get('release_record_error')!r}, new deciding lines "
          f"{[(g.get('ledger_line'), g.get('state')) for g in new]}, notices {len(_n2_notices(root))}, "
          f"counted_due {blk.get('counted_due')} new {blk.get('counted_due_new')}, graded {sc.get('graded')}")
    # Beta X-B193-LOST-RECEIPT R2 finding 4 (Limit A as an exact regression test): while the lines are bad,
    # the due grade stays the old ERROR_MISSING and the due key is not among the unsettled keys
    uns = blk.get("release_record_unsettled") or []
    check(B._due(blk) == "ERROR_MISSING" and [B.ARM, *K.NEXT2] not in uns, "L14",
          f"Limit A while bad: due {B._due(blk)!r}, due key in unsettled {[B.ARM, *K.NEXT2] in uns}, "
          f"unsettled {uns}")
    rp.write_bytes(good)
    agree = _grader_agrees(root, v2id, n, "L14")
    return {"k3": rcs, "while_bad": B._due(blk), "grader": agree,
            "after": _after_recovery_strict(root, vault, v3, "L14")}


TESTS = [test_L01_missing_then_loss_then_regrade_release, test_L02_missing_then_regrade_then_loss_release,
         test_L03_release_does_not_wait_on_disproved_missing, test_L04_unreadable_record_loss_before_release,
         test_L05_unreadable_record_loss_after_release, test_L06_unreadable_record_ordinary_miss_not_counted,
         test_L07_loss_before_k3_five_calls_no_wait, test_L08_failed_loss_seen_notice_retried_from_its_line,
         test_L09_loss_seen_line_per_version_same_bytes, test_L10_damaged_first_line_before_k3,
         test_L11_damaged_line_added_after_k3, test_L12_io_error_on_what_was_the_second_read,
         test_L13_loss_seen_line_not_a_grade_x_grfilter, test_L14_line_with_a_bad_member_gives_holds_not_evidence]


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
            print(f"{tid} PASS {json.dumps(r, default=str)[:700]}", flush=True)
            ok += 1
        except AssertionError as e:
            print(f"{tid} FAIL {str(e)[:1400]}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{tid} CRASH {type(e).__name__}: {e} | {traceback.format_exc()[-800:]}", flush=True)
    if "--report-hits" in sys.argv[1:]:
        print(f"MUT_HITS={B.HITS['n']}", flush=True)
    print(f"ATTACK {ok}/{n} PASS", flush=True)
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
