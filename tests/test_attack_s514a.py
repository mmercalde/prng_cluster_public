#!/usr/bin/env python3
"""
Attack s514a on the B193 build s511a (row B193: a lost receipt told nowhere; Beta X-B133-SEAL-DAMAGE R3 Q2, Q7).
Written by an agent that wrote none of the build. Owner 2026-12-10 18:59: "A damaged seal or a lost receipt must
never pass as not sealed ... record it as seal damaged and tell me". Owner 2026-12-10 19:33: "the release does
not wait" for seal damage. Settled in B133 R1-R3: a not-counted draw never makes a count.

CPU only, synthetic draws only (the seeded values of tests/test_stage_release_k3.py, dates in 2000), every file
under this test's own scratch dir (TMPDIR / B133_SELFTEST_DIR). Driven through the real entry points: Chapter
13's load_sealed_grading (the grader) and scripts/stage_release.py main (K3). Nothing here measures hit rate.

A break is a strict xfail with the rule in its reason; a confirmed behaviour is a plain test. Every plain test
returns what it measured (script form prints it).

  AT01 Beta Q2.1 with V3's checked grade a MISS: V2 graded seal damaged, one notice, released not counted
  AT02 Beta Q2.1 with receipt 2 lost BEFORE V3 is graded: no checked grade; V2 damaged by the unreceipted line
  AT03 Beta Q2.1 with V3 re-read after the loss (fix round 3, Beta R1 Q10.2: V3's re-read is GRADED_HIT and
       V3's one hit line still governs V3 just before V2's regrade; asserted): V2 still disproved
  AT04 (rewritten in fix round 1 s516a, owner 2026-12-21 3:57 PM block item 1: "The release does not wait")
       K3 on a disproved ERROR_MISSING: five K3 calls, no grade call between -> never exit 3; the first
       releases as seal damaged with one notice, the others write nothing; the grader then agrees
  AT05 a checked grade of ANOTHER ARM never disproves this arm's ERROR_MISSING (true never-sealed stays missing)
  AT06 a hand-made (forged) grade line on a version that names no dataset turns a true "never sealed" into
       seal damaged (fires; nothing counted)
  AT07 three versions: V2 and V4 'missing', V3 checked hit, loss: one notice per version, nothing counted
  AT08 SEAL_LOSS_SEEN_COUNT_UNSETTLED is written once over three unreadable runs; a later readable run with
       the loss still there adds the after-final notice (two notices for one loss)
  AT09 (fix round 1 s516a, item 2: was READY limit 2) the loss-seen notice cannot be written during the
       unreadable run; recovery before another grade call; then exactly one notice names the loss (retried
       from the recorded-only loss-seen line), and three more runs add none
  AT10 notice, seal_loss_seen entry, Chapter 13 lines: paired inputs with the draw values shifted by a
       constant mod 1000 give the same text once ids, digests and times are masked (no draw value)
  AT11 READY limit 3: V2's own pre-release summaries after V3's checked hit are (1, 1) on NEW (BASE: (2, 2));
       V3's own view and the released pointer before release
  AT12 K3 with the release record unreadable at K3 time on a disproved ERROR_MISSING (fix round 1 s516a, N2:
       mode 000 -> exit 2 naming PermissionError, nothing written; one undecodable line -> exit 0, released
       as seal damaged, the ValueError named)
  AT14 Beta Q2.1 with V2's regrade made while the release record cannot be read
  AT15 READY limit 6: a 'releasing' line holds the key; K3 must not wait for a grade never written (fix round
       1 s516a: K3 no longer skips a held key; it releases it as seal damaged with its notice, as for any key)
  AT13 READY limit 1: a release made by BASE code (V2 released ERROR_MISSING while V3's checked hit existed);
       then the NEW grader with receipt 2 lost: what the owner sees (needs S514A_BASE_TREE, else skipped)

Run:  python3 -u tests/test_attack_s514a.py          (script form: one line per test)
      pytest tests/test_attack_s514a.py
"""
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_seal_damaged_b133 as B          # noqa: E402  (its helpers; no gate is run by import)
import test_attack_s474a as A               # noqa: E402  (its _seal_next2)
import test_lost_receipt_b193 as LR         # noqa: E402  (its sequence helpers)

try:
    import pytest
except ImportError:                          # script form without pytest
    pytest = None

K = B.K
P = B.P
check = B.check
DMG = B.DMG
AF, SD, SEEN = LR.AF, LR.SD, LR.SEEN
N2 = LR.N2

XFAIL = set()                                # names of strict xfails (none: see the report)


def _xfail(reason):
    def deco(fn):
        XFAIL.add(fn.__name__)
        if pytest is not None:
            return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)(fn)
        return fn
    return deco


# ------------------------------------------------------------------------------------------ helpers --
def _first_released(name, pool_fn="hit", seal_next2=True):
    B._mods()
    w, root, vault, dc = K.practice_root(name)
    K.seal_now(root)
    B.stage(root, vault)
    check(B._due(B.grade(root)) == "GRADED_HIT", "SETUP", "first draw not a hit")
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B.released(root), "SETUP", f"first release rc {rc} {(o + e)[-200:]}")
    if seal_next2:
        A._seal_next2(root, pool_fn=pool_fn)
    return root, vault, dc


def _v2_missing(name, pool_fn="hit"):
    """Beta Q2.1 step 1 (own fixture): V2 ERROR_MISSING while both files hold only their first line; restored."""
    root, vault, dc = _first_released(name, pool_fn)
    saved = LR._cut_to_first_line(root)
    B.stage(root, vault)
    check(B._due(B.grade(root)) == "ERROR_MISSING", "SETUP", "V2 not ERROR_MISSING while cut")
    for n, b in saved.items():
        P(root)[n].write_bytes(b)
    return root, vault, dc


def _n2_lines(root, vid=None):
    return [g for g in K.read_grades(P(root)["grades"])
            if ((g.get("target") or {}).get("date"), (g.get("target") or {}).get("session")) == K.NEXT2
            and (vid is None or (g.get("grading_version_id"), g.get("grading_dataset_sha256")) == vid)]


def _counts_or_none(blk):
    try:
        return LR._counts(blk)
    except (KeyError, TypeError):
        return None


def _write_pointer_like(root, name, rows_bytes_fn):
    """Another grading version of the candidate (same rows, other bytes); name -> pointer file name."""
    ptr = json.loads((root / "daily3_candidate.json").read_text())
    rows = json.loads((root / ptr["filename"]).read_bytes())
    body = rows_bytes_fn(rows)
    sha = K.sha256_bytes(body)
    vid = ptr["version_id"].rsplit("-", 1)[0] + "-" + sha[:12]
    (root / f"{vid}.json").write_bytes(body)
    ptr.update(version_id=vid, filename=f"{vid}.json", sha256=sha, size_bytes=len(body))
    (root / name).write_text(json.dumps(ptr, indent=2))
    return name


# ------------------------------------------------------------------------------------ Beta Q2.1 --
def test_AT01_v3_checked_miss_disproves_missing():
    """V3's checked grade is a GRADED_MISS. A checked miss also shows the seal existed."""
    root, vault, dc = _v2_missing("at01", pool_fn="miss")
    v3 = B._make_other_version(root)
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_MISS", "SETUP", "V3 not a checked miss")
    saved = LR._drop_receipt2(root)
    v2id = LR._ident(root, "daily3_candidate.json")
    blk = B.grade(root)
    check(B._due(blk) == DMG, "AT01", f"V2 after the loss: {B._due(blk)}")
    n = LR._sd_notice_before_release(root, v2id, "AT01", {"MISSING_DISPROVED_BY_CHECKED_GRADE"})
    ev = [e for e in n["damage"]["evidence"] if e.get("code") == "MISSING_DISPROVED_BY_CHECKED_GRADE"]
    check(ev and ev[0].get("state") == "GRADED_MISS", "AT01", f"evidence {ev}")
    LR._released_with_notice(root, dc, n, "AT01")
    P(root)["rec"].write_bytes(saved)
    out = {}
    for name, ptr in (("released", "daily3_current.json"), ("v3", v3)):
        c = LR._counts(B.grade(root, pointer=ptr))
        check(all(v == (1, 1) for v in c.values()), "AT01", f"{name}: {c}")
        out[name] = c
    B.stage(root, vault)
    out["next"] = LR._counts(B.grade(root))
    check(out["next"]["current"] == (1, 1), "AT01", f"next {out['next']}")
    return {"notices_n2": len(LR._n2_notices(root)), **out}


def test_AT02_loss_before_v3_graded():
    """Receipt 2 lost before V3 is ever graded: V3 has no checked grade (its line is unreceipted). V2's regrade
    is seal damaged by the unreceipted line alone (B133), told, released not counted."""
    root, vault, dc = _v2_missing("at02")
    saved = LR._drop_receipt2(root)
    v3 = B._make_other_version(root)
    s3 = B._due(B.grade(root, pointer=v3))
    blk = B.grade(root)
    v2id = LR._ident(root, "daily3_candidate.json")
    v3id = LR._ident(root, v3)
    check(B._due(blk) == DMG, "AT02", f"V2 {B._due(blk)}")
    sd = LR._n2_notices(root, SD)
    mine = [x for x in sd if (x.get("grading_version_id"), x.get("grading_dataset_sha256")) == v2id]
    theirs = [x for x in sd if (x.get("grading_version_id"), x.get("grading_dataset_sha256")) == v3id]
    check(s3 == DMG and len(mine) == 1 and len(theirs) == 1 and len(sd) == 2, "AT02",
          f"V3 {s3}; SEAL_DAMAGED notices V2 {len(mine)} V3 {len(theirs)} all {len(sd)}")
    n = mine[0]
    codes = sorted({e.get("code") for e in n["damage"]["evidence"]})
    LR._released_with_notice(root, dc, n, "AT02")
    P(root)["rec"].write_bytes(saved)
    out = LR._after_recovery(root, vault, v3, "AT02")
    return {"v3": s3, "v2_codes": codes, "after": out}


def test_AT03_checked_grade_no_longer_governs():
    """V3's checked hit, then the loss, then V3 re-read, receipt back, V2 regraded: the V3 hit line still proves
    the seal; V2 seal damaged with its notice; K3 releases; nothing counted.

    Row B193 fix round 3 (Beta R1 Q10.2): the earlier text said V3 was "itself graded damaged" by the re-read
    and that its checked hit "no longer governs". Measured otherwise: V3's re-read after the loss is GRADED_HIT
    (its final counted grade made under a checked seal stands, B133 owner answer 2), and V3's one hit line
    still governs V3 just before V2's regrade. Both are now asserted. AT03 does not cover a checked grade
    that no longer governs its own version."""
    root, vault, dc = _v2_missing("at03")
    v3 = B._make_other_version(root)
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    saved = LR._drop_receipt2(root)
    s3 = B._due(B.grade(root, pointer=v3))
    check(s3 == "GRADED_HIT", "AT03", f"precondition: V3 re-read after the loss {s3}, not GRADED_HIT")
    P(root)["rec"].write_bytes(saved)
    pc, _ = B._mods()
    v3id = LR._ident(root, v3)
    v3_lines = pc.key_grade_lines(K.read_grades(P(root)["grades"]), K.NEXT2[0], K.NEXT2[1], B.ARM, *v3id)
    gov = pc.governing_grade(v3_lines)
    check(len([g for g in v3_lines if g.get("ledger_line") is not None]) == 1 and gov is not None
          and gov.get("state") == "GRADED_HIT" and gov.get("ledger_line") == 2, "AT03",
          f"precondition: V3 lines just before V2's regrade {[(g.get('ledger_line'), g.get('state')) for g in v3_lines]}"
          f", governing {None if gov is None else (gov.get('ledger_line'), gov.get('state'))}")
    blk = B.grade(root)
    v2id = LR._ident(root, "daily3_candidate.json")
    check(B._due(blk) == DMG, "AT03", f"V2 {B._due(blk)}")
    n = LR._sd_notice_before_release(root, v2id, "AT03", {"MISSING_DISPROVED_BY_CHECKED_GRADE"})
    LR._released_with_notice(root, dc, n, "AT03")
    out = LR._after_recovery(root, vault, v3, "AT03")
    return {"v3_after_loss": s3, "after": out}


def test_AT04_k3_never_waits_for_a_grade_call():
    """Fix round 1 (s516a; owner 2026-12-21 3:57 PM block item 1). Was: exit 3 on each of five calls until a grade
    call. Now: five K3 calls, no grade call between, never exit 3; the first releases NEXT2 as seal damaged, not
    counted, with one SEAL_DAMAGED notice written by K3; calls 2-5 change nothing; the grader's next call agrees
    (seal damaged, no second notice)."""
    root, vault, dc = _v2_missing("at04")
    v3 = B._make_other_version(root)
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    v2id, v3id = LR._ident(root, "daily3_candidate.json"), LR._ident(root, v3)
    rcs, n = LR._k3_released_disproved(root, dc, v2id, v3id, "AT04", calls=5)
    check(3 not in rcs and len(LR._n2_notices(root)) == 1, "AT04", f"rc {rcs}, notices {len(LR._n2_notices(root))}")
    agree = LR._grader_agrees(root, v2id, n, "AT04")
    return {"k3": rcs, "grader": agree}


def test_AT05_other_arm_checked_grade_does_not_disprove():
    """NEXT2 sealed for another arm only (this arm truly never sealed it). Another version V3 is graded first for
    the other arm (its checked hit is on V3, not on V2). V2 graded for this arm: ERROR_MISSING; graded again:
    still ERROR_MISSING (no false seal damaged), no notice for this arm, K3 exit 0 (R1:48 literal exception)."""
    root, vault, dc = _first_released("at05", seal_next2=False)
    pc, _ = B._mods()
    ptr = json.loads((root / "daily3_current.json").read_text())
    rows = json.loads((root / ptr["filename"]).read_bytes())
    v = K.VAL[K.NEXT2]
    rec = pc.build_pool_record(arm_id="other_arm", settings={"selftest": "s514a"}, dataset_sha256=ptr["sha256"],
                               history_rows=rows, target_date=K.NEXT2[0], target_session=K.NEXT2[1],
                               pool=[v] + [(v + 1 + j) % 1000 for j in range(19)], k_requested=20,
                               generated_at_utc=pc.utc_now_z())
    pc.append_sealed(P(root)["led"], [rec])
    B.stage(root, vault)
    v3 = B._make_other_version(root)
    q = P(root)
    blk3 = K.C13().load_sealed_grading(dataset_pointer=str(root / v3), sealed_ledger=str(q["led"]),
                                       pool_grades=str(q["grades"]), sealed_arm="other_arm",
                                       outcome_known_log=str(q["known"]))[2]
    s_other = B._due(blk3)
    v3id = LR._ident(root, v3)
    chk = [g for g in _n2_lines(root, v3id) if g.get("arm_id") == "other_arm" and g.get("state") == "GRADED_HIT"]
    first = B._due(B.grade(root))
    again = B._due(B.grade(root))
    mine = [n for n in LR._n2_notices(root)]
    rc, o, e = B.release(root, dc)
    check(s_other == "GRADED_HIT" and len(chk) == 1, "SETUP", f"other arm on V3 {s_other}, lines {len(chk)}")
    check(first == "ERROR_MISSING" and again == "ERROR_MISSING" and not mine and rc == 0, "AT05",
          f"this arm {first} then {again}, notices {len(mine)}, K3 rc {rc} {(o + e)[-200:]}")
    return {"other_arm_v3": s_other, "this_arm_v2": [first, again], "k3": rc}


def test_AT06_forged_grade_line_turns_never_sealed_into_damaged():
    """No NEXT2 record at all (a true 'never sealed'). A hand-made grade line, on a grading version that names
    no dataset, claims a checked GRADED_HIT for NEXT2. NEW: V2 is graded seal damaged with a notice. K3 does not
    wait (fix round 1, "The release does not wait"): it returns 0 before and after the grade call (fix round 3,
    Beta R1 Q10.2: the earlier text said K3 waits; both exit codes are now asserted). Measured; nothing is
    counted. (The grade file is trusted everywhere in B133; recorded as a NIT.)"""
    root, vault, dc = _first_released("at06", seal_next2=False)
    B.stage(root, vault)
    check(B._due(B.grade(root)) == "ERROR_MISSING", "SETUP", "V2 not ERROR_MISSING")
    fake_sha = "ab" * 32
    line = {"arm_id": B.ARM, "target": N2, "state": "GRADED_HIT", "first_for_key": True, "ledger_line": 2,
            "line_sha256": "cd" * 32, "grading_version_id": "forged-v", "grading_dataset_sha256": fake_sha,
            "grade_key": ["line", 2, "cd" * 32, fake_sha], "seal_durable_utc": "2000-01-11T00:00:00Z",
            "graded_at_utc": "2000-01-11T00:00:01Z"}
    with open(P(root)["grades"], "a") as f:
        f.write(json.dumps(line) + "\n")
    rc1, o, e = B.release(root, dc)
    blk = B.grade(root)
    st = B._due(blk)
    nn = LR._n2_notices(root)
    rc2, o2, e2 = B.release(root, dc)
    check(rc1 == 0 and rc2 == 0, "AT06", f"K3 exit codes {rc1} then {rc2} {(o + e)[-200:]} {(o2 + e2)[-200:]}")
    c = _counts_or_none(B.grade(root, pointer="daily3_current.json"))
    check(c is not None and c["current"] == (1, 1), "AT06", f"counts {c}")
    return {"k3_before": rc1, "v2_after": st, "notices": [n.get("code") for n in nn], "k3_after": rc2,
            "released_counts": c}


def test_AT07_three_versions():
    """V2 and V4 both ERROR_MISSING (graded while cut), V3 checked hit, receipt 2 lost, V2 and V4 regraded."""
    root, vault, dc = _first_released("at07")
    saved = LR._cut_to_first_line(root)
    B.stage(root, vault)
    v4 = _write_pointer_like(root, "daily3_v4.json", lambda rows: json.dumps(rows, indent=3).encode())
    check(B._due(B.grade(root)) == "ERROR_MISSING" and B._due(B.grade(root, pointer=v4)) == "ERROR_MISSING",
          "SETUP", "V2/V4 not missing")
    for n, b in saved.items():
        P(root)[n].write_bytes(b)
    v3 = B._make_other_version(root)
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    saved_r = LR._drop_receipt2(root)
    s2, s4 = B._due(B.grade(root)), B._due(B.grade(root, pointer=v4))
    nn = LR._n2_notices(root)
    rc, o, e = B.release(root, dc)
    P(root)["rec"].write_bytes(saved_r)
    after = LR._after_recovery(root, vault, v3, "AT07")
    check(s2 == DMG and s4 == DMG and rc == 0, "AT07", f"V2 {s2} V4 {s4} K3 {rc}")
    return {"notices": [(n.get("code"), n.get("grading_version_id")[-12:]) for n in nn], "k3": rc, "after": after}


# ------------------------------------------------------------------------------------ Beta Q2.2 --
def _seq2_root(name):
    root, vault, dc = _first_released(name)
    B.stage(root, vault)
    check(B._due(B.grade(root)) == "GRADED_HIT", "SETUP", "V2 not a hit")
    return root, vault, dc


def test_AT08_loss_seen_once_over_three_runs():
    root, vault, dc = _seq2_root("at08")
    saved = LR._drop_receipt2(root)
    with B._record_unreadable(root, "mode000"):
        for _ in range(3):
            B.grade(root)
    seen = LR._n2_notices(root, SEEN)
    check(len(seen) == 1, "AT08", f"SEEN notices after three unreadable runs {len(seen)}")
    B.grade(root)                                # readable, loss still there
    after = [(n.get("code"), n.get("state")) for n in LR._n2_notices(root)]
    rc, o, e = B.release(root, dc)
    P(root)["rec"].write_bytes(saved)
    c = LR._counts(B.grade(root, pointer="daily3_current.json"))
    return {"seen_after_3": len(seen), "notices_after_readable": after, "k3": rc, "released_counts": c}


def test_AT09_failed_loss_seen_notice_then_recovery():
    """READY limit 2, measured: the notice cannot be written (the notices path is a directory) during the
    unreadable run; the failure is reported in the block; then the notices path is good, the record readable,
    the receipt back, before another grade call. After that no notice on disk names the loss."""
    root, vault, dc = _seq2_root("at09")
    saved = LR._drop_receipt2(root)
    npath = P(root)["notices"]
    keep = npath.read_bytes() if npath.is_file() else None
    if npath.exists():
        npath.unlink()
    npath.mkdir()
    with B._record_unreadable(root, "mode000"):
        blk = B.grade(root)
    fails = [f for f in blk.get("owner_notice_failures") or [] if f.get("target") == N2]
    npath.rmdir()
    if keep is not None:
        npath.write_bytes(keep)
    P(root)["rec"].write_bytes(saved)
    blk2 = B.grade(root)
    rc, o, e = B.release(root, dc)
    blk3 = B.grade(root, pointer="daily3_current.json")
    nn = LR._n2_notices(root)
    check(len(fails) == 1 and fails[0].get("code") == SEEN, "AT09", f"failure entries {fails}")
    # fix round 1 (s516a, item 2): the loss is on disk, told once, from the recorded-only line
    check(len(nn) == 1 and nn[0].get("code") == SEEN and nn[0].get("state") is None
          and nn[0].get("target") == N2 and nn[0].get("arm_id") == B.ARM, "AT09",
          f"notices naming NEXT2 after recovery {[(x.get('code'), x.get('state')) for x in nn]}")
    for _ in range(3):
        B.grade(root, pointer="daily3_current.json")
    check([x.get("notice_key") for x in LR._n2_notices(root)] == [nn[0].get("notice_key")], "AT09",
          f"three more runs: notices {len(LR._n2_notices(root))}")
    return {"failure_reported": [(f.get("code"), f.get("state")) for f in fails],
            "later_failures": len(blk2.get("owner_notice_failures") or []) + len(blk3.get("owner_notice_failures") or []),
            "notices_on_disk_for_n2": len(nn), "k3": rc}


_MASK = [(re.compile(r"[0-9a-f]{64}"), "<SHA>"), (re.compile(r"[0-9a-f]{12}"), "<H12>"),
         (re.compile(r"\d{4}-\d\d-\d\dT[0-9:.]+Z"), "<T>"), (re.compile(r"/[^\s\"']+"), "<PATH>")]


def _mask(s):
    for rx, r in _MASK:
        s = rx.sub(r, s)
    return s


def _run_value_pair(name, shift):
    """Sequence 2 (loss before release under mode 000) and sequence 1 (V2 disproved), draw values of TARGET and
    NEXT2 shifted by `shift` mod 1000; returns masked texts of notices, block entries and printed lines."""
    saved_val = dict(K.VAL)
    try:
        for k in (K.TARGET, K.NEXT2):
            K.VAL[k] = (saved_val[k] + shift) % 1000
        check(len(set(K.VAL.values())) == len(K.VAL), "SETUP", "shift made two values equal")
        out = {}
        root, vault, dc = _seq2_root(f"{name}s2")
        LR._drop_receipt2(root)
        buf = io.StringIO()
        with B._record_unreadable(root, "mode000"), contextlib.redirect_stdout(buf):
            blk = B.grade(root)
        out["seen_notice"] = _mask(json.dumps([dict(n, written_at_utc=None) for n in LR._n2_notices(root)],
                                              sort_keys=True))
        out["seen_block"] = _mask(json.dumps(blk.get("seal_loss_seen"), sort_keys=True))
        out["seen_print"] = _mask("\n".join(x for x in buf.getvalue().splitlines() if "SEAL LOSS" in x))
        # fix round 1 (s516a, item 2): the recorded-only loss-seen line in the grade file
        out["seen_line"] = _mask(json.dumps([g for g in K.read_grades(P(root)["grades"])
                                             if g.get("record") == "seal_loss_seen"], sort_keys=True))
        check(out["seen_line"] != "[]", "SETUP", "no loss-seen line")
        root, vault, dc = _v2_missing(f"{name}s1")
        v3 = B._make_other_version(root)
        B.grade(root, pointer=v3)
        LR._drop_receipt2(root)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            B.grade(root)
        out["sd_notice"] = _mask(json.dumps(LR._n2_notices(root), sort_keys=True))
        rc, o, e = B.release(root, dc)
        out["k3_text"] = _mask(o + e)
        out["values"] = (K.VAL[K.TARGET], K.VAL[K.NEXT2])
        return out
    finally:
        K.VAL.clear()
        K.VAL.update(saved_val)


def test_AT10_no_draw_value_in_new_texts():
    a = _run_value_pair("at10a", 0)
    b = _run_value_pair("at10b", 137)
    diff = [k for k in a if k != "values" and a[k] != b[k]]
    vals = [str(v) for v in a["values"] + b["values"]]
    leak = [k for k in a if k != "values" for v in vals if re.search(rf"(?<![0-9]){v}(?![0-9])", a[k] + b[k])]
    check(not diff and not leak, "AT10", f"texts differ: {diff}; draw value seen in {leak}")
    return {"pairs": [a["values"], b["values"]], "compared": [k for k in a if k != "values"]}


# ------------------------------------------------------------------------------------------ counts --
def test_AT11_counts_before_release():
    """READY limit 3: after V3's checked hit, before release, each view's counts. NEW: V2 (1, 1)."""
    root, vault, dc = _v2_missing("at11")
    v3 = B._make_other_version(root)
    b3 = B.grade(root, pointer=v3)
    out = {"v3_own": _counts_or_none(b3), "v3_due_counted": b3.get("counted_due")}
    b2 = B.grade(root)
    out["v2"] = _counts_or_none(b2)
    out["v2_due"] = B._due(b2)
    out["v2_due_counted"] = (b2.get("counted_due"), b2.get("counted_due_new"))
    out["released_ptr"] = _counts_or_none(B.grade(root, pointer="daily3_current.json"))
    check(out["v2"] is not None and all(v == (1, 1) for v in out["v2"].values()), "AT11", f"V2 {out['v2']}")
    rc, o, e = B.release(root, dc)
    out["k3"] = rc
    out["v3_after"] = _counts_or_none(B.grade(root, pointer=v3))
    out["released_after"] = _counts_or_none(B.grade(root, pointer="daily3_current.json"))
    check(all(v == (1, 1) for v in out["v3_after"].values()) and all(v == (1, 1) for v in out["released_after"].values()),
          "AT11", f"after release {out}")
    return out


def test_AT12_k3_record_unreadable_on_disproved_missing():
    root, vault, dc = _v2_missing("at12")
    v3 = B._make_other_version(root)
    B.grade(root, pointer=v3)
    with B._record_unreadable(root, "mode000"):
        rc1, o1, e1 = B.release(root, dc)
    check(not LR._n2_notices(root) and not B.released(root), "AT12", "mode 000: K3 wrote a notice or released")
    with B._record_unreadable(root, "undecodable"):
        rc2, o2, e2 = B.release(root, dc)
    B.grade(root)
    rc3, o3, e3 = B.release(root, dc)
    # fix round 1 (s516a, N2): mode 000 refuses (exit 2) naming the error type, before any write; one
    # undecodable line does not stop the release (exit 0) and is named; neither gives the grade-again text
    t1, t2 = o1 + e1, o2 + e2
    check(rc1 == 2 and "PermissionError" in t1 and "grade the candidate again" not in t1, "AT12",
          f"mode 000: rc {rc1} {t1[-200:]}")
    check(rc2 == 0 and "ValueError" in t2 and "grade the candidate again" not in t2, "AT12",
          f"undecodable: rc {rc2} {t2[-200:]}")
    check(rc3 == 0 and B.released(root), "AT12", f"after grade rc {rc3}")
    return {"k3_mode000": (rc1, (o1 + e1)[-160:]), "k3_undecodable": (rc2, (o2 + e2)[-160:]), "k3_after": rc3}


# ---------------------------------------------------------------------------------------- limit 1 --
_PHASE1 = r"""
import json, sys
sys.path.insert(0, sys.argv[1] + "/tests"); sys.path.insert(0, sys.argv[1])
sys.dont_write_bytecode = True
import test_seal_damaged_b133 as B, test_attack_s474a as A
K, P = B.K, B.P
B._mods()
w, root, vault, dc = K.practice_root("at13")
K.seal_now(root); B.stage(root, vault); B.grade(root); assert B.release(root, dc)[0] == 0
A._seal_next2(root)
saved = {}
for n in ("led", "rec"):
    b = P(root)[n].read_bytes(); saved[n] = b; P(root)[n].write_bytes(b.split(b"\n")[0] + b"\n")
B.stage(root, vault)
s2 = B._due(B.grade(root))
for n, b in saved.items():
    P(root)[n].write_bytes(b)
v3 = B._make_other_version(root)
s3 = B._due(B.grade(root, pointer=v3))
rc, o, e = B.release(root, dc)
print(json.dumps({"root": str(root), "vault": str(vault), "dc": str(dc), "v3": v3, "s2": s2, "s3": s3, "rc": rc}))
"""


def test_AT13_release_made_by_base_code():
    """READY limit 1. BASE code: V2 ERROR_MISSING, V3 checked hit, K3 releases V2 (exit 0, no notice). Then NEW
    code with receipt 2 lost: re-read of the released pointer and V3, next draw. Measured: notices that name
    NEXT2 and the counts."""
    base = os.environ.get("S514A_BASE_TREE")
    if not base:
        if pytest is not None and os.environ.get("PYTEST_CURRENT_TEST"):
            pytest.skip("S514A_BASE_TREE not set")
        return {"skipped": "S514A_BASE_TREE not set"}
    r = subprocess.run([sys.executable, "-c", _PHASE1, base], capture_output=True, text=True,
                       env=dict(os.environ, B133_SELFTEST_DIR=str(B.WORK / "at13_base"), PYTHONDONTWRITEBYTECODE="1"))
    line = next((x for x in r.stdout.splitlines() if x.startswith("{")), None)
    check(line is not None, "SETUP", f"BASE phase failed: {r.stderr[-400:]}")
    ph = json.loads(line)
    check(ph["s2"] == "ERROR_MISSING" and ph["s3"] == "GRADED_HIT" and ph["rc"] == 0, "SETUP", f"BASE phase {ph}")
    root, vault, dc, v3 = Path(ph["root"]), Path(ph["vault"]), Path(ph["dc"]), ph["v3"]
    B._mods()
    before = [n.get("code") for n in LR._n2_notices(root)]
    out = {"notices_before": before}
    # every file intact: the NEW grader re-reads the released pointer and V3 (what limit 1 is about)
    out["intact_released"] = (B._due(b := B.grade(root, pointer="daily3_current.json")), _counts_or_none(b))
    out["intact_v3"] = (B._due(b := B.grade(root, pointer=v3)), _counts_or_none(b))
    out["intact_notices"] = [n.get("code") for n in LR._n2_notices(root)]
    # limit 1 as stated: with every file intact nothing names the draw (no grade, no notice); nothing counted
    check(out["intact_released"][0] == "ERROR_MISSING" and not out["intact_notices"], "AT13",
          f"limit 1 changed: {out}")
    LR._drop_receipt2(root)
    out["released"] = (B._due(b := B.grade(root, pointer="daily3_current.json")), _counts_or_none(b))
    out["v3"] = (B._due(b := B.grade(root, pointer=v3)), _counts_or_none(b))
    B.stage(root, vault)
    out["next"] = _counts_or_none(B.grade(root))
    out["notices_after"] = [(n.get("code"), (n.get("grading_version_id") or "")[-12:]) for n in LR._n2_notices(root)]
    check(out["next"] is not None and out["next"]["current"] == (1, 1), "AT13", f"next draw {out['next']}")
    return out


def test_AT14_disproved_regrade_while_record_unreadable():
    """Beta Q2.1 with V2's regrade made while the release record cannot be read (mode 000): V2 is graded seal
    damaged with its notice (target level, not held back), no loss-seen notice, nothing counted; then K3."""
    root, vault, dc = _v2_missing("at14")
    v3 = B._make_other_version(root)
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    saved = LR._drop_receipt2(root)
    with B._record_unreadable(root, "mode000"):
        blk = B.grade(root)
    ok, got = B._no_count(blk)
    st = B._due(blk)
    nn = [(n.get("code"), n.get("state")) for n in LR._n2_notices(root)]
    rc, o, e = B.release(root, dc)
    P(root)["rec"].write_bytes(saved)
    after = LR._after_recovery(root, vault, v3, "AT14")
    check(ok and st == DMG and nn == [(SD, DMG)] and rc == 0, "AT14",
          f"unreadable run: counts {got}, V2 {st}, notices {nn}, K3 {rc} {(o + e)[-200:]}")
    return {"v2": st, "notices": nn, "k3": rc, "after": after}


def test_AT15_releasing_line_holds_key_k3_does_not_wait():
    """READY limit 6 (K3's skip of a key the release record holds), built: Beta Q2.1 up to V3's checked hit;
    then a 'releasing' line for V2 naming NEXT2 not counted (ERROR_MISSING), as a K3 that stopped before the
    pointer moved would leave (hand-made from the first release's own line). K3 must not wait for a grade the
    grader will never write (its held view masks V3's hit): exit 0 within one grade call."""
    root, vault, dc = _v2_missing("at15")
    v3 = B._make_other_version(root)
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    lines = B.release_lines(root)
    first = [x for x in lines if x.get("phase") == "releasing"]
    check(len(first) == 1, "SETUP", f"releasing lines {len(first)}")
    cand = json.loads((root / "daily3_candidate.json").read_text())
    ln = dict(first[0])
    for f in ("version_id", "sha256"):
        if f in ln:
            ln[f] = cand[f]
    ln["not_counted"] = [{"arm_id": B.ARM, "date": K.NEXT2[0], "session": K.NEXT2[1], "state": "ERROR_MISSING"}]
    ln["seal_damaged_not_counted"] = []
    with open(P(root)["release"], "ab") as f:
        f.write((json.dumps(ln) + "\n").encode())
    rc1, o1, e1 = B.release(root, dc)
    rc2 = None
    if rc1 != 0:
        B.grade(root)
        rc2, o2, e2 = B.release(root, dc)
    nn = [n.get("code") for n in LR._n2_notices(root)]
    check(rc1 == 0 or rc2 == 0, "AT15", f"K3 waits: rc {rc1} then {rc2} after a grade call {(o1 + e1)[-200:]}")
    # fix round 1 (s516a, item 1): no wait at all, and the held key is released as seal damaged with its
    # notice like any disproved key (the skip that would release it as ERROR_MISSING, untold, is gone)
    rl = B._released_line(root)
    sdnc = [x for x in rl.get("seal_damaged_not_counted") or [] if (x.get("date"), x.get("session")) == K.NEXT2]
    check(rc1 == 0 and nn == [SD] and len(sdnc) == 1 and sdnc[0].get("state") == DMG, "AT15",
          f"K3 rc {rc1}, notices {nn}, release line {sdnc}")
    c = _counts_or_none(B.grade(root, pointer="daily3_current.json"))
    check(c is not None and c["current"] == (1, 1), "AT15", f"released counts {c}")
    return {"k3": (rc1, rc2), "notices": nn, "released_counts": c}


TESTS = [test_AT01_v3_checked_miss_disproves_missing, test_AT02_loss_before_v3_graded,
         test_AT03_checked_grade_no_longer_governs, test_AT04_k3_never_waits_for_a_grade_call,
         test_AT05_other_arm_checked_grade_does_not_disprove, test_AT06_forged_grade_line_turns_never_sealed_into_damaged,
         test_AT07_three_versions, test_AT08_loss_seen_once_over_three_runs,
         test_AT09_failed_loss_seen_notice_then_recovery, test_AT10_no_draw_value_in_new_texts,
         test_AT11_counts_before_release, test_AT12_k3_record_unreadable_on_disproved_missing,
         test_AT13_release_made_by_base_code, test_AT14_disproved_regrade_while_record_unreadable,
         test_AT15_releasing_line_holds_key_k3_does_not_wait]


def main():
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    ok = n = 0
    for fn in TESTS:
        tid = fn.__name__.split("_")[1]
        if only and tid not in only:
            continue
        n += 1
        xf = fn.__name__ in XFAIL
        try:
            r = fn()
            if xf:
                print(f"{tid} XPASS (strict xfail passed) {json.dumps(r, default=str)[:600]}", flush=True)
            else:
                print(f"{tid} PASS {json.dumps(r, default=str)[:1200]}", flush=True)
                ok += 1
        except AssertionError as e:
            if xf:
                print(f"{tid} XFAIL {str(e)[:600]}", flush=True)
                ok += 1
            else:
                print(f"{tid} FAIL {str(e)[:1400]}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{tid} CRASH {type(e).__name__}: {e} | {traceback.format_exc()[-800:]}", flush=True)
    print(f"ATTACK {ok}/{n} PASS", flush=True)
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
