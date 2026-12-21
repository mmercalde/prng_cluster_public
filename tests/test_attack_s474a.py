#!/usr/bin/env python3
"""
Attack s474a on row B133 fix round 3 (s460a). CPU only, synthetic draws only (the seeded values of
tests/test_stage_release_k3.py, dates in 2000), every file under this test's own scratch dir
(TMPDIR / B133_SELFTEST_DIR). Nothing here measures hit rate.

Each test asserts the behaviour the owner's rules and Beta R1 ask for. A test that FAILS on the
package is a finding (see docs/drafts/b133_r3_attack_20261220/ATTACK_s474a.md); a test that passes is
a neighbour the package closes.

  A01 Q7 x Q2(2): ERROR_MISSING released; the release record then unusable (undecodable / null
      not_counted / bad member) with the 'released' line lost; seal files put back -> never counted
  A02 Q7 neighbour: a release line that is valid JSON but whose schema (or phase) is damaged: the
      hold must not be lost silently (an error, or the key still held)
  A03 Q7: a bad member BESIDE a good one: the good key is still held (Beta: "retain good keys")
  A04 Q7: a member dict whose date is not a str: an error (not silently a key that matches nothing)
  A05 standing lead (READY "Stopped on", pool_contract.py:1698-1703): a pre-hold hit on another
      version of a key released as not counted, then damage again: no SEAL_DAMAGED_AFTER_FINAL_GRADE
      notice that says a counted final grade stands for a key no summary counts
  A06 Q5: three damage / restore cycles (SD40 (a) extended): each transition is one fresh line and
      the due grade follows; unchanged retries add nothing
  A07 Q2 x Q5 ordering: the other version's hit written BEFORE the first damage (not after)
  A08 Q2: a pre-hold MISS on another version is held too (not only hits)
  A09 Q2 + Q7 (standing error): an undecodable closed release line from an old release holds a
      LATER draw's damaged key: restored before its release it can no longer be counted
  A10 Q2: two keys released as not counted in two releases (second and third damage), all seals
      back: nothing counted on any re-read
  A12 Q7 side: a blank closed line in the release record is not a standing error
  A13 Q3 neighbour: the candidate version has a line that decides nothing (SUPERSEDED): unsettled
  A11 Q10 neighbour: the overlapping grade runs on ANOTHER grading version (hold first): its hit is
      evidence only

Fix round 4 (s479a; owner 2026-12-20 1:05 PM block, item 1): the file ships. A03, A04, A08 and
A13 are adopted as plain tests (they kill s474a's own mutants N08, N01 and N15); A05 (F3) and A09
(F2) pass after round 4; A06, A07, A10 and A11 stay plain. A01 (F1) and A02 (F4) are stated limits
under the Q7 deferral (docs/exchange/DEFERRED.md:58) and A12 (F7) needs no change (the owner):
those three are strict xfail (XFAIL in script form; an XPASS is a failure).

Fix round 5 (s487a; owner 2026-12-20 3:16 PM block, item 3; Beta R2 Q1, Q10): A01 passes now (an
unusable record leaves every key it could govern unsettled, Q1) and is a plain test; A02 and A12 stay
strict xfail. A07 requires K3's wait: exit 3 with the reason "no grade line made against candidate"
(Beta R2 Q10), never any nonzero exit.

Run:  python3 -u tests/test_attack_s474a.py         (script form: one line per test)
      pytest tests/test_attack_s474a.py
"""
import json
import os
import sys
import threading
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

LIMIT_Q7 = "limit, owner 1:05 PM block, Q7 deferral DEFERRED.md:58"
NO_CHANGE_F7 = "F7 nit, owner 1:05 PM block: F7 needs no change"
XFAIL = {}                                   # test id -> reason (strict: a pass is a failure)


def _xfail(reason):
    def deco(fn):
        XFAIL[fn.__name__.split("_")[1]] = reason
        return pytest.mark.xfail(strict=True, reason=reason)(fn) if pytest else fn
    return deco

K = B.K
P = B.P
DMG = B.DMG
check = B.check


def _pc():
    pc, _sr = B._mods()
    return pc


def _rel_lines_raw(root):
    f = P(root)["release"]
    return f.read_bytes().split(b"\n")[:-1] if f.is_file() else []


def _keep_only_releasing(root, edit):
    """Keep only the last 'releasing' line (the 'released' line lost) after edit(obj) -> bytes."""
    f = P(root)["release"]
    objs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    r = [o for o in objs if o.get("phase") == "releasing"][-1]
    f.write_bytes(edit(r))


def _counted_lines(root):
    return [g for _i, g in B._target_lines(root) if g["state"] in ("GRADED_HIT", "GRADED_MISS")
            and not g.get("recorded_only")]


def _missing_released(name):
    """SD38's first half: both seal files gone before any grade, ERROR_MISSING, released."""
    B._mods()
    w, root, vault, dc = K.practice_root(name)
    K.seal_now(root)
    q = P(root)
    led_b, rec_b = q["led"].read_bytes(), q["rec"].read_bytes()
    q["led"].unlink()
    q["rec"].unlink()
    B.stage(root, vault)
    blk = B.grade(root)
    check(B._due(blk) == "ERROR_MISSING", "SETUP", f"due {B._due(blk)}")
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B.released(root), "SETUP", f"release rc {rc}")
    return w, root, vault, dc, led_b, rec_b


# ---------------------------------------------------------------------------------------- A01 --
def test_A01_missing_release_record_unusable_never_counted():
    res = {}
    edits = {
        "undecodable": lambda r: b"{not json at all\n",
        "null": lambda r: (json.dumps(dict(r, not_counted=None)) + "\n").encode(),
        "bad_member_only": lambda r: (json.dumps(dict(r, not_counted=[5])) + "\n").encode(),
    }
    bad = []
    for how, ed in edits.items():
        w, root, vault, dc, led_b, rec_b = _missing_released(f"a01{how}")
        _keep_only_releasing(root, ed)
        P(root)["led"].write_bytes(led_b)
        P(root)["rec"].write_bytes(rec_b)
        blk = B.grade(root, pointer="daily3_current.json")
        cl = _counted_lines(root)
        res[how] = {"error": bool(blk.get("release_record_error")), "summary": B._sm(blk),
                    "counted_lines": len(cl), "due": B._due(blk), "counted_due": blk.get("counted_due")}
        if B._sm(blk)[0] != 0 or cl or blk.get("counted_due"):
            bad.append(f"{how}: {res[how]}")
    check(not bad, "A01", "a key released as not counted (ERROR_MISSING) is counted once the release "
          "record is unusable and the seal files come back: " + " | ".join(bad))
    return res


# ---------------------------------------------------------------------------------------- A02 --
@_xfail(LIMIT_Q7)
def test_A02_valid_json_damaged_schema_or_phase():
    res, bad = {}, []
    for how in ("schema", "phase"):
        w, root, vault, dc, led_b, rec_b = _missing_released(f"a02{how}")
        _keep_only_releasing(root, lambda r: (json.dumps(dict(r, **({"schema": "tfm.e2e.release_recorX.v1"}
                                                                   if how == "schema" else {"phase": "releasinX"})))
                                              + "\n").encode())
        P(root)["led"].write_bytes(led_b)
        P(root)["rec"].write_bytes(rec_b)
        blk = B.grade(root, pointer="daily3_current.json")
        res[how] = {"error": blk.get("release_record_error"), "summary": B._sm(blk),
                    "counted_lines": len(_counted_lines(root))}
        if not blk.get("release_record_error") and B._sm(blk)[0] != 0:
            bad.append(f"{how}: {res[how]}")
    check(not bad, "A02", "a release line that is valid JSON with a damaged schema/phase loses the hold "
          "silently (no error, counted): " + " | ".join(bad))
    return res


# ---------------------------------------------------------------------------------------- A03 --
def test_A03_bad_member_beside_good_key_keeps_good_key():
    pc = _pc()
    w, root, vault, dc, led_b, rec_b = _missing_released("a03")
    good = None

    def ed(r):
        nonlocal good
        good = r["not_counted"][0]
        return (json.dumps(dict(r, not_counted=[5, good])) + "\n").encode()
    _keep_only_releasing(root, ed)
    keys, err = pc.released_not_counted(P(root)["release"])
    check(err and (good["arm_id"], good["date"], good["session"]) in keys, "A03",
          f"bad member beside the good key: keys {keys} error {err}")
    P(root)["led"].write_bytes(led_b)
    P(root)["rec"].write_bytes(rec_b)
    blk = B.grade(root, pointer="daily3_current.json")
    check(B._sm(blk)[0] == 0 and not _counted_lines(root), "A03", f"counted: {B._sm(blk)}")
    return {"keys": len(keys), "error": err[:60]}


# ---------------------------------------------------------------------------------------- A04 --
def test_A04_member_with_non_str_date_is_error():
    pc = _pc()
    w, root, vault, dc, led_b, rec_b = _missing_released("a04")

    def ed(r):
        m = dict(r["not_counted"][0], date=20000111)
        return (json.dumps(dict(r, not_counted=[m])) + "\n").encode()
    _keep_only_releasing(root, ed)
    keys, err = pc.released_not_counted(P(root)["release"])
    check(err is not None, "A04", f"a member with an int date: keys {keys} error {err}")
    return {"error": err[:80]}


# ---------------------------------------------------------------------------------------- A05 --
def test_A05_held_prehold_hit_does_not_stand_for_notice():
    """SD37's sequence (V2 damaged, receipts back, V3 hit before the release, V2 released as not
    counted), then the receipts are lost again and the released pointer (V2) and V3 are graded:
    no notice may say a counted final grade stands for this key (SEAL_DAMAGED_AFTER_FINAL_GRADE)
    while every summary holds it as not counted."""
    B._mods()
    w, root, vault, dc = K.practice_root("a05")
    K.seal_now(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()
    B.stage(root, vault)
    blk = B.grade(root)
    check(B._due(blk) == DMG, "SETUP", f"V2 {B._due(blk)}")
    rp.write_bytes(saved)
    v3 = B._make_other_version(root)
    blk3 = B.grade(root, pointer=v3)
    check(B._due(blk3) == "GRADED_HIT", "SETUP", f"V3 {B._due(blk3)}")
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B._released_nc(root), "SETUP", f"K3 rc {rc}")
    n0 = [n.get("code") for n in B.notices(root)]
    rp.unlink()                                          # damaged again after the release
    blk2 = B.grade(root, pointer="daily3_current.json")
    blk3 = B.grade(root, pointer=v3)
    n1 = [n.get("code") for n in B.notices(root)]
    after = [c for c in n1[len(n0):]]
    sad = (blk2.get("seal_damaged_after_final") or []) + (blk3.get("seal_damaged_after_final") or [])
    check("SEAL_DAMAGED_AFTER_FINAL_GRADE" not in after and not sad, "A05",
          f"notices before {n0} after {after}; seal_damaged_after_final {[(x.get('state')) for x in sad]}; "
          f"V2 summary {B._sm(blk2)} V3 summary {B._sm(blk3)} V3 counted_due {blk3.get('counted_due')}")
    return {"notices_after": after}


# ---------------------------------------------------------------------------------------- A06 --
def test_A06_three_damage_restore_cycles():
    B._mods()
    nk = P  # noqa
    w, root, vault, dc = K.practice_root("a06")
    K.seal_now(root)
    led = P(root)["led"]
    led_b = led.read_bytes()
    nkl = root / "no_such_known.jsonl"
    B.grade(root, pointer="daily3_current.json")        # PENDING on V1
    B.stage(root, vault)
    vid = B._cand_vid(root)
    seq = []
    for cycle in range(3):
        led.unlink()
        blk = B.grade(root)
        n1 = len(K.read_grades(P(root)["grades"]))
        blk_r = B.grade(root)
        n2 = len(K.read_grades(P(root)["grades"]))
        seq.append(("loss", B._due(blk), B._due(blk_r), n2 - n1))
        led.write_bytes(led_b)
        blk = B.grade(root, known=nkl)
        n1 = len(K.read_grades(P(root)["grades"]))
        blk_r = B.grade(root, known=nkl)
        n2 = len(K.read_grades(P(root)["grades"]))
        seq.append(("restore", B._due(blk), B._due(blk_r), n2 - n1))
    want = [("loss", DMG, DMG, 0), ("restore", "ERROR_SEAL_UNPROVEN", "ERROR_SEAL_UNPROVEN", 0)] * 3
    nn = len([n for n in B.notices(root) if n.get("code") == "SEAL_DAMAGED"])
    check(seq == want, "A06", f"cycles {seq}")
    led.unlink()
    blk = B.grade(root)
    rc, o, e = B.release(root, dc)
    check(B._due(blk) == DMG and rc == 0 and B._released_nc(root), "A06",
          f"fourth loss: due {B._due(blk)} K3 rc {rc}")
    return {"cycles": len(seq), "seal_damaged_notices": nn}


# ---------------------------------------------------------------------------------------- A07 --
def test_A07_other_version_hit_before_damage():
    """The other version's hit is written first (receipts intact), then the receipts are lost and the
    candidate is graded (seal damaged, the line is final already so no line grade), K3 releases it
    not counted, next draw: nothing counted, V3 re-read not counted_due."""
    B._mods()
    w, root, vault, dc = K.practice_root("a07")
    K.seal_now(root)
    B.stage(root, vault)
    v3 = B._make_other_version(root)
    blk3 = B.grade(root, pointer=v3)
    check(B._due(blk3) == "GRADED_HIT", "SETUP", f"V3 {B._due(blk3)}")
    P(root)["rec"].unlink()
    blk = B.grade(root)
    rc, o, e = B.release(root, dc)
    out = {"v2_due": B._due(blk), "v2_unsettled": bool(blk.get("due_unsettled")), "k3": rc,
           "nc": B._released_nc(root)}
    # fix round 5 (Beta R2 Q10): the wait path only: exit 3 with its reason, nothing released, and the
    # candidate's due answer unsettled (not counted); any other exit is a failure
    check(rc == 3 and "no grade line made against candidate" in (o + e) and not B.released(root)
          and blk.get("due_unsettled") and not blk.get("counted_due") and not blk.get("counted_due_new"),
          "A07", f"{out} K3 said {(o + e)[-240:]!r}")
    return dict(out, note="K3 waits (exit 3, B179 mechanism)")


# ---------------------------------------------------------------------------------------- A08 --
def test_A08_prehold_miss_on_other_version_held():
    """SD37 with a MISS pool: a pre-hold GRADED_MISS on V3 of a key K3 released as not counted must
    not be counted (no graded, no streak) on the next draw."""
    B._mods()
    pc = _pc()
    w, root, vault, dc = K.practice_root("a08")
    rec = K.make_record(B._pool_miss(), pc.utc_now_z())
    pc.append_sealed(P(root)["led"], [rec])
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()
    B.stage(root, vault)
    blk = B.grade(root)
    check(B._due(blk) == DMG, "SETUP", f"V2 {B._due(blk)}")
    rp.write_bytes(saved)
    v3 = B._make_other_version(root)
    blk3 = B.grade(root, pointer=v3)
    check(B._due(blk3) == "GRADED_MISS", "SETUP", f"V3 {B._due(blk3)}")
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B._released_nc(root), "SETUP", f"K3 rc {rc}")
    B.stage(root, vault)
    blk = B.grade(root)
    sm = blk.get("summary_current") or {}
    ms = blk.get("miss_streak") or {}
    check(sm.get("graded") == 0 and ms.get("counted") == 0 and ms.get("consecutive_misses") == 0, "A08",
          f"next draw: summary graded {sm.get('graded')} streak {ms}")
    return {"graded": 0}


# ---------------------------------------------------------------------------------------- A09 --
def _seal_next2(root, pool_fn="hit"):
    """A record for NEXT2 sealed now, history = the released V2 rows (its version file in root)."""
    pc = _pc()
    ptr = json.loads((root / "daily3_current.json").read_text())
    rows = json.loads((root / ptr["filename"]).read_bytes())
    v = K.VAL[K.NEXT2]
    pool = [v] + [(v + 1 + j) % 1000 for j in range(19)] if pool_fn == "hit" else \
        [(v + 100 + j) % 1000 for j in range(20)]
    rec = pc.build_pool_record(arm_id=B.ARM, settings={"selftest": "s474a"}, dataset_sha256=ptr["sha256"],
                               history_rows=rows, target_date=K.NEXT2[0], target_session=K.NEXT2[1],
                               pool=pool, k_requested=20, generated_at_utc=pc.utc_now_z())
    pc.append_sealed(P(root)["led"], [rec])


def _next2_lines(root):
    return [g for g in K.read_grades(P(root)["grades"])
            if ((g.get("target") or {}).get("date"), (g.get("target") or {}).get("session")) == K.NEXT2]


def test_A09_old_undecodable_line_holds_later_restored_key():
    """An old release's closed line becomes undecodable (a standing release_record_error, READY For
    the owner 2). A LATER draw (NEXT2) is sealed, its receipts lost, staged and graded (seal damaged),
    its receipts restored BEFORE its release: the owner's item 3 says restored before any release is
    counted. Measured: is it?"""
    B._mods()
    w, root, vault, dc = K.practice_root("a09")
    K.seal_now(root)
    B.stage(root, vault)
    B.grade(root)
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B.released(root), "SETUP", f"first release rc {rc}")
    f = P(root)["release"]
    lines = f.read_bytes().split(b"\n")
    lines[0] = b"{damaged line" + b"x" * 10           # the old 'releasing' line, closed, not JSON
    f.write_bytes(b"\n".join(lines))
    _seal_next2(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    keep = saved.split(b"\n")
    rp.write_bytes(b"\n".join([keep[0], b""]))      # NEXT2's receipt (line 2) lost
    B.stage(root, vault)
    blk = B.grade(root)
    check(B._due(blk) == DMG, "SETUP", f"NEXT2 {B._due(blk)} err {blk.get('release_record_error')}")
    rp.write_bytes(saved)                              # restored before any release
    blk = B.grade(root)
    st = [(g["state"], g.get("ledger_line")) for g in _next2_lines(root)]
    rc, o, e = B.release(root, dc)
    rl = B._released_line(root)
    ncs = [(x.get("session"), x.get("state")) for x in (rl.get("not_counted") or [])]
    check(B._due(blk) == "GRADED_HIT", "A09",
          f"NEXT2 restored before its release: due {B._due(blk)}, error {str(blk.get('release_record_error'))[:80]}, "
          f"held {blk.get('release_record_held')}, NEXT2 lines {st}; K3 rc {rc} released not_counted {ncs}")
    return {"due": B._due(blk)}


# ---------------------------------------------------------------------------------------- A10 --
def test_A10_two_releases_two_holds_all_restored():
    B._mods()
    w, root, vault, dc = K.practice_root("a10")
    K.seal_now(root)
    rp = P(root)["rec"]
    saved1 = rp.read_bytes()
    rp.unlink()
    B.stage(root, vault)
    blk = B.grade(root)
    check(B._due(blk) == DMG, "SETUP", f"T1 {B._due(blk)}")
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B._released_nc(root), "SETUP", f"rel1 rc {rc}")
    rp.write_bytes(saved1)
    _seal_next2(root)
    saved2 = rp.read_bytes()
    q = P(root)
    led_b = q["led"].read_bytes()
    q["led"].unlink()
    rp.unlink()                                         # both files gone: T1 seal damage (shows a seal)
    B.stage(root, vault)
    blk = B.grade(root)
    st2 = B._due(blk)
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B.released(root), "SETUP", f"rel2 rc {rc} due {st2} {(o + e)[-200:]}")
    q["led"].write_bytes(led_b)
    rp.write_bytes(saved2)
    out = {}
    for name, ptr in (("current", "daily3_current.json"),):
        blk = B.grade(root, pointer=ptr)
        out[name] = (B._sm(blk), (blk.get("miss_streak") or {}).get("counted"))
    v3 = B._make_other_version(root)
    blk3 = B.grade(root, pointer=v3)
    out["other"] = (B._sm(blk3), blk3.get("counted_due"))
    counted = [g for g in K.read_grades(P(root)["grades"]) if g["state"] in ("GRADED_HIT", "GRADED_MISS")
               and not g.get("recorded_only")]
    check(out["current"][0][0] == 0 and out["other"][0][0] == 0 and not out["other"][1], "A10",
          f"two keys released as not counted ({st2} second), all seals back: {out}; counted lines on disk "
          f"{[((g.get('target') or {}).get('session'), g['state'], g.get('grading_version_id')[-12:]) for g in counted]}")
    return out


# ---------------------------------------------------------------------------------------- A11 --
def test_A11_overlapping_grade_on_other_version():
    pc = _pc()
    w, root, vault, dc, saved = B._damaged_then_graded("a11")
    P(root)["rec"].write_bytes(saved)
    v3 = B._make_other_version(root)
    th = {}

    def start_grade():
        th["t"] = threading.Thread(target=lambda: th.setdefault("blk", B.grade(root, pointer=v3)))
        th["t"].start()
        th["t"].join(timeout=1.5)
    rc, o, e = B._release_with_hook(root, dc, start_grade)
    th["t"].join(timeout=60)
    check(rc == 0 and B._released_nc(root), "SETUP", f"K3 rc {rc}")
    v3vid = B._cand_vid(root, v3)
    hits = [g for _i, g in B._target_lines(root, v3vid) if g["state"] == "GRADED_HIT"]
    blk = B.grade(root, pointer=v3)
    check(hits and all(g.get("recorded_only") for g in hits) and not blk.get("counted_due")
          and B._sm(blk)[0] == 0, "A11",
          f"V3 overlapping grade: {[(g['state'], g.get('recorded_only')) for g in hits]}, re-read {B._sm(blk)}")
    return {"v3_hits": len(hits)}


# ---------------------------------------------------------------------------------------- A12 --
@_xfail(NO_CHANGE_F7)
def test_A12_blank_closed_line_is_not_a_standing_error():
    """A blank closed line in the release record (no writer makes one; a hand edit can) carries no
    hold: it should not be a standing release_record_error (which holds every later damaged key)."""
    pc = _pc()
    d = Path(os.environ.get("TMPDIR", "/tmp")) / "a12"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "release_record.jsonl"
    f.write_bytes(b"\n")
    keys, err = pc.released_not_counted(f)
    check(err is None, "A12", f"blank closed line: error {err}")
    return {"error": err}


# ---------------------------------------------------------------------------------------- A13 --
def test_A13_unsettled_with_a_line_that_decides_nothing():
    """Q3 neighbour (kills own mutant N15): another grading version graded line 1 GRADED_HIT (final);
    a second record for the same arm and key is appended with no receipt (line 2); the candidate run
    grades only line 2 (SUPERSEDED, no slot). The candidate version HAS a line but none decides: the
    due answer is unsettled and nothing is counted_due."""
    pc = _pc()
    w, root, vault, dc = K.practice_root("a13")
    K.seal_now(root)
    B.stage(root, vault)
    v3 = B._make_other_version(root)
    b3 = B.grade(root, pointer=v3)
    check(B._due(b3) == "GRADED_HIT", "SETUP", f"V3 {B._due(b3)}")
    rec = K.make_record(B._pool_miss(), pc.utc_now_z())
    with open(P(root)["led"], "ab") as f:
        f.write((json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n").encode())
    blk = B.grade(root)
    lines = [(g["state"], g.get("ledger_line")) for _i, g in B._target_lines(root, B._cand_vid(root))]
    check(lines and blk.get("due_unsettled") and not blk.get("counted_due"), "A13",
          f"candidate lines {lines}: due {B._due(blk)} unsettled {blk.get('due_unsettled')} counted_due {blk.get('counted_due')}")
    return {"lines": lines}


TESTS = [test_A01_missing_release_record_unusable_never_counted, test_A02_valid_json_damaged_schema_or_phase,
         test_A03_bad_member_beside_good_key_keeps_good_key, test_A04_member_with_non_str_date_is_error,
         test_A05_held_prehold_hit_does_not_stand_for_notice, test_A06_three_damage_restore_cycles,
         test_A07_other_version_hit_before_damage, test_A08_prehold_miss_on_other_version_held,
         test_A09_old_undecodable_line_holds_later_restored_key, test_A10_two_releases_two_holds_all_restored,
         test_A11_overlapping_grade_on_other_version,
         test_A12_blank_closed_line_is_not_a_standing_error, test_A13_unsettled_with_a_line_that_decides_nothing]


def main():
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    ok = 0
    n = 0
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
            print(f"{tid} PASS {json.dumps(r, default=str)[:400]}", flush=True)
            ok += 1
        except AssertionError as e:
            if tid in XFAIL:
                print(f"{tid} XFAIL ({XFAIL[tid]}) {str(e)[:300]}", flush=True)
                ok += 1
                continue
            print(f"{tid} FAIL {str(e)[:900]}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{tid} CRASH {type(e).__name__}: {e} | {traceback.format_exc()[-600:]}", flush=True)
    if "--report-hits" in sys.argv[1:]:                # fix round 5: B's mutant runner reads this
        print(f"MUT_HITS={B.HITS['n']}", flush=True)
    print(f"ATTACK {ok}/{n} PASS", flush=True)
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
