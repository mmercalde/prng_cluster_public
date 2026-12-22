#!/usr/bin/env python3
"""
Attack s495a on row B133 fix round 5b (s493a: the F2 fix, the after-final notice signed with V3). CPU only,
synthetic draws only (the seeded values of tests/test_stage_release_k3.py, dates in 2000), every file under
this test's own scratch dir (TMPDIR / B133_SELFTEST_DIR / K3_SELFTEST_DIR). Nothing here measures hit rate.

Owner 2026-12-20 4:55 PM block, item 2: F2 is fixed by signing the after-final notice with V3; the owner's
12-10 18:59 rule is "Record it as its own outcome (seal damaged) and tell me". Each Y test asserts that the
receipt loss after a standing final grade is told once, signed with the identity of the version that holds
the standing grade, never with another version's, and never twice for one key.

  Y01 A07, then the receipts restored and lost a THIRD time, the candidate (V2) and V3 graded in between:
      exactly one after-final notice in total, signed with V3; none with V2's identity
  Y02 A07 with V3 a MISS (GRADED_MISS stands): one after-final notice signed with V3, state GRADED_MISS
  Y03 A07 grading order V3 first after the loss, then V2, then a third version V4: one notice, V3's identity,
      and every run's seal_damaged_after_final names V3 (version id and dataset sha256)
  Y04 A07 with only a third version V4 graded after the loss (neither the candidate nor V3): one notice, V3
  Y05 A07 with a prior NON-FINAL line of the candidate (V2 graded ERROR_SEAL_UNPROVEN before V3's final hit):
      after the loss, grading V2 tells the owner (some notice for the key). RED on round 5 and on round 5b
      (ATTACK_s495a F1): the F2 class, still told nowhere
  Y06 Y05's shape: Chapter 13's block for V2's run names the damage (seal_damaged_after_final or a damage
      grade). RED on round 5 and on round 5b (ATTACK_s495a F1)

Row B193 (s511a; Beta R3 Q7) tightened: Y02 checks Chapter 13's returned entry against the notice; Y05 wants
exactly one new notice (after-final, GRADED_HIT, V3) and K3's exit 3; Y06 wants exactly one entry, V3.

Run:  python3 -u tests/test_attack_s495a.py          (script form: one line per test)
      pytest tests/test_attack_s495a.py
"""
import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_seal_damaged_b133 as B          # noqa: E402  (its helpers; no gate is run by import)

K = B.K
P = B.P
check = B.check
AF = "SEAL_DAMAGED_AFTER_FINAL_GRADE"
TGT = {"date": K.TARGET[0], "session": K.TARGET[1]}


def _version(root, n):
    """A further grading version of the candidate (same rows, other bytes: indent n), pointer daily3_v{n}.json."""
    ptr = json.loads((root / "daily3_candidate.json").read_text())
    rows = json.loads((root / ptr["filename"]).read_bytes())
    body = json.dumps(rows, indent=n).encode()
    sha = K.sha256_bytes(body)
    vid = ptr["version_id"].rsplit("-", 1)[0] + "-" + sha[:12]
    (root / f"{vid}.json").write_bytes(body)
    ptr.update(version_id=vid, filename=f"{vid}.json", sha256=sha, size_bytes=len(body))
    name = f"daily3_v{n}.json"
    (root / name).write_text(json.dumps(ptr, indent=2))
    return name


def _ident_of(root, pointer):
    p = json.loads((root / pointer).read_text())
    return p["version_id"], p["sha256"]


def _key_notices(root):
    return [n for n in B.notices(root) if n.get("arm_id") == B.ARM and (n.get("target") or {}) == TGT]


def _af(root):
    return [n for n in _key_notices(root) if n.get("code") == AF]


def _label(root, vid, names):
    return next((k for k, v in names.items() if v == vid), vid)


def _a07(name, pool=None):
    """A07's start: sealed record (pool_hit, or `pool`), staged; V3 graded (final); returns its line."""
    pc, _ = B._mods()
    w, root, vault, dc = K.practice_root(name)
    if pool is None:
        K.seal_now(root)
    else:
        pc.append_sealed(P(root)["led"], [K.make_record(pool, pc.utc_now_z(), arm=B.ARM)])
    B.stage(root, vault)
    v3 = B._make_other_version(root)
    return w, root, vault, dc, v3


def _summ(root, names):
    return [(n.get("code"), _label(root, n.get("grading_version_id"), names), n.get("state"))
            for n in _key_notices(root)]


def test_Y01_third_loss_one_notice_signed_v3():
    w, root, vault, dc, v3 = _a07("y01")
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    names = {"V2": B._cand_vid(root), "V3": B._cand_vid(root, v3)}
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()
    B.grade(root)                          # second-loss notice (V3)
    rp.write_bytes(saved)
    B.grade(root)
    B.grade(root, pointer=v3)
    rp.unlink()                            # third loss
    B.grade(root)
    B.grade(root, pointer=v3)
    af = _af(root)
    got = {"notices": _summ(root, names)}
    v3id = _ident_of(root, v3)
    check(len(af) == 1, "Y01", f"after-final notices {len(af)} (want 1): {got}")
    check((af[0].get("grading_version_id"), af[0].get("grading_dataset_sha256")) == v3id, "Y01",
          f"not signed with V3: {got}")
    check(not [n for n in _key_notices(root) if n.get("grading_version_id") == names["V2"]], "Y01",
          f"a notice with V2's identity: {got}")
    return got


def test_Y02_v3_miss_stands_notice_signed_v3():
    w, root, vault, dc, v3 = _a07("y02", pool=B._pool_miss())
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_MISS", "SETUP", "V3 not a miss")
    names = {"V2": B._cand_vid(root), "V3": B._cand_vid(root, v3)}
    P(root)["rec"].unlink()
    blk = B.grade(root)
    af = _af(root)
    got = {"notices": _summ(root, names), "sad": [(x.get("state"), _label(root, x.get("grading_version_id"), names))
                                                  for x in blk.get("seal_damaged_after_final") or []]}
    check(len(af) == 1 and af[0].get("state") == "GRADED_MISS"
          and (af[0].get("grading_version_id"), af[0].get("grading_dataset_sha256")) == _ident_of(root, v3),
          "Y02", f"no after-final notice GRADED_MISS signed with V3: {got}")
    check(not [n for n in _key_notices(root) if n.get("grading_version_id") == names["V2"]], "Y02",
          f"a notice with V2's identity: {got}")
    # row B193 (Beta R3 Q7): Chapter 13's returned entry says what the notice on disk says (state and V3's
    # identity); kills the forced-hit mutation of the entry's state
    sad = blk.get("seal_damaged_after_final") or []
    check(len(sad) == 1 and sad[0].get("state") == "GRADED_MISS"
          and (sad[0].get("grading_version_id"), sad[0].get("grading_dataset_sha256")) == _ident_of(root, v3),
          "Y02", f"Chapter 13 seal_damaged_after_final does not match the notice: {got}")
    return got


def test_Y03_order_v3_then_v2_then_v4():
    w, root, vault, dc, v3 = _a07("y03")
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    v4 = _version(root, 3)
    names = {"V2": B._cand_vid(root), "V3": B._cand_vid(root, v3), "V4": B._cand_vid(root, v4)}
    v3sha = _ident_of(root, v3)[1]
    P(root)["rec"].unlink()
    sads = []
    for ptr in (v3, "daily3_candidate.json", v4, v3, "daily3_candidate.json"):
        blk = B.grade(root, pointer=ptr)
        sads.append([(_label(root, x.get("grading_version_id"), names), x.get("grading_dataset_sha256") == v3sha)
                     for x in blk.get("seal_damaged_after_final") or []])
    af = _af(root)
    got = {"notices": _summ(root, names), "sad_per_run": sads}
    check(len(af) == 1 and (af[0].get("grading_version_id"), af[0].get("grading_dataset_sha256"))
          == _ident_of(root, v3), "Y03", f"want one notice signed with V3: {got}")
    check(all(s == [("V3", True)] for s in sads), "Y03",
          f"a run's seal_damaged_after_final does not name V3 (version id and dataset sha256) alone: {got}")
    return got


def test_Y04_only_third_version_graded():
    w, root, vault, dc, v3 = _a07("y04")
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    v4 = _version(root, 3)
    names = {"V2": B._cand_vid(root), "V3": B._cand_vid(root, v3), "V4": B._cand_vid(root, v4)}
    P(root)["rec"].unlink()
    B.grade(root, pointer=v4)
    af = _af(root)
    got = {"notices": _summ(root, names)}
    check(len(af) == 1 and (af[0].get("grading_version_id"), af[0].get("grading_dataset_sha256"))
          == _ident_of(root, v3), "Y04", f"want one notice signed with V3: {got}")
    check(not [n for n in _key_notices(root) if n.get("grading_version_id") in (names["V2"], names["V4"])], "Y04",
          f"a notice with V2's or V4's identity: {got}")
    return got


def _retryable_first(name):
    """V2 graded first with an empty outcome-known log (ERROR_SEAL_UNPROVEN, not final), then V3 graded
    with the normal log (GRADED_HIT, final), then the receipts lost."""
    w, root, vault, dc, v3 = _a07(name)
    empty = root / "known_empty.jsonl"
    empty.write_text("")
    first = B._due(B.grade(root, known=empty))
    check(first not in ("GRADED_HIT", "GRADED_MISS", None), "SETUP", f"V2's first grade is {first}, not retryable")
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    names = {"V2": B._cand_vid(root), "V3": B._cand_vid(root, v3)}
    n0 = len(_key_notices(root))
    P(root)["rec"].unlink()
    return root, dc, v3, names, first, n0


def test_Y05_candidate_had_a_retryable_line_damage_told():
    root, dc, v3, names, first, n0 = _retryable_first("y05")
    blk = B.grade(root)
    B.grade(root)
    rc, o, e = B.release(root, dc)
    new = _key_notices(root)[n0:]
    got = {"v2_first": first, "v2_due_after_loss": B._due(blk), "due_unsettled": bool(blk.get("due_unsettled")),
           "sad": [(x.get("state"), _label(root, x.get("grading_version_id"), names))
                   for x in blk.get("seal_damaged_after_final") or []],
           "new_notices": [(n.get("code"), _label(root, n.get("grading_version_id"), names), n.get("state"))
                           for n in new],
           "k3": rc, "k3_tail": (o + e).strip().splitlines()[-1:] if (o + e).strip() else []}
    check(len(new) >= 1, "Y05", f"the receipt loss is told nowhere: {got}")
    check(not [n for n in new if n.get("code") == AF and n.get("grading_version_id") == names["V2"]], "Y05",
          f"an after-final notice with V2's identity (Q6): {got}")
    # row B193 (Beta R3 Q7): exactly one new notice, the after-final one signed with V3 (id and sha256), state
    # GRADED_HIT; and K3's exit asserted: it waits (exit 3) on V2's retryable line (row B179's wait)
    check(len(new) == 1 and new[0].get("code") == AF and new[0].get("state") == "GRADED_HIT"
          and (new[0].get("grading_version_id"), new[0].get("grading_dataset_sha256")) == _ident_of(root, v3),
          "Y05", f"want one after-final notice, GRADED_HIT, signed with V3: {got}")
    check(rc == 3 and "ERROR_SEAL_UNPROVEN" in (o + e), "Y05", f"K3 did not wait on the retryable line: {got}")
    return got


def test_Y06_candidate_had_a_retryable_line_c13_shows_damage():
    root, dc, v3, names, first, n0 = _retryable_first("y06")
    blk = B.grade(root)
    # row B193 (Beta R3 Q7): the block has no "new" list (the earlier form read one); exactly one
    # seal_damaged_after_final entry, GRADED_HIT, signed with V3 (id and sha256), with the damage evidence
    shown = blk.get("seal_damaged_after_final") or []
    got = {"v2_due": B._due(blk), "shown": [(x.get("state"), _label(root, x.get("grading_version_id"), names))
                                            for x in shown],
           "due_unsettled": blk.get("due_unsettled")}
    check(shown, "Y06", f"Chapter 13's block for V2 names no damage: {got}")
    check(len(shown) == 1 and shown[0].get("state") == "GRADED_HIT"
          and (shown[0].get("grading_version_id"), shown[0].get("grading_dataset_sha256")) == _ident_of(root, v3)
          and (shown[0].get("damage") or {}).get("evidence"), "Y06", f"want one entry, GRADED_HIT, V3: {got}")
    return got


TESTS = [test_Y01_third_loss_one_notice_signed_v3, test_Y02_v3_miss_stands_notice_signed_v3,
         test_Y03_order_v3_then_v2_then_v4, test_Y04_only_third_version_graded,
         test_Y05_candidate_had_a_retryable_line_damage_told,
         test_Y06_candidate_had_a_retryable_line_c13_shows_damage]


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
