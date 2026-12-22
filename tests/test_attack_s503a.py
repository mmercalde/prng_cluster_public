#!/usr/bin/env python3
"""
Attack s503a on row B133 fix round 5c (s498a: F1 fixed with s495a's MZ12 condition in _after_final_told, the F3
guard, Y03 shipped). CPU only, synthetic draws only (the seeded values of tests/test_stage_release_k3.py, dates
in 2000), every file under this test's own scratch dir (TMPDIR / B133_SELFTEST_DIR / K3_SELFTEST_DIR). Nothing
here measures hit rate. Each test is a fact about notices and grades on synthetic files.

  Z01 _after_final_told decision table (direct call, synthetic grade lines): V3's GRADED_HIT stands on line 1;
      this run is V2. V2 with no line, or a non-final line-level grade (ERROR_SEAL_UNPROVEN, PENDING,
      ERROR_STALE), lets the notice out; a FINAL line-level grade of V2 (GRADED_MISS on another ledger line of
      the key), a target-level ERROR_MISSING or a target-level ERROR_SEAL_DAMAGED blocks it. Pins both halves of
      the round-5c condition (kills MW1, MW2) and the F3 guard (no version id: no notice)
  Z02 MW2 reachability, live: three sequences (Y05 shape; the pinned line replaced with a re-made receipt; a
      second ledger line for the key). In each, the grade file holds at most one final grade per (ledger line,
      line sha256) across versions, and V2's governing grade is never a final line-level grade while V3's
      stands. So the FINAL_STATES half of the condition is unreachable from the grader (Z01 pins it anyway)
  Z03 F3 neighbour: V3's grade line hand-edited to dataset sha256 null (grading_dataset_sha256 AND grade_key's
      last field): the after-final notice and Chapter 13's entry go out signed with a null dataset sha256.
      Strict xfail: the guard checks the version id only (READY_s498a limits). No live path writes such a line
  Z04 F1 neighbour: Y05 with V3 a MISS: one after-final notice, GRADED_MISS, signed with V3 (id and sha256).
      RED on round 5b
  Z05 F1 neighbour: Y05, then receipts restored, V2 and V3 graded, lost a THIRD time, V2 graded: exactly one
      after-final notice in total, signed with V3. RED on round 5b
  Z06 F1 neighbour: two retryable versions (V2 and V4 both ERROR_SEAL_UNPROVEN) before V3's final hit; after
      the loss only V2 and V4 are graded: one notice signed with V3, none with V2's or V4's identity. RED on 5b
  Z07 F1 neighbour, the candidate graded with the empty log AFTER V3's final hit: it writes no line grade for
      the key (final_lines is across versions), so it is A07; after the loss one notice signed with V3
  Z08 another retryable state, live: a PENDING pin of the older (current) version, the candidate's GRADED_HIT
      stands. The key is not due for the current version, so its run after the loss names nothing; the
      candidate's run tells it once. PENDING never reaches _after_final_told as 'own' (Z01 covers it directly)

Row B193 (s511a; Beta R3 Q7) tightened: Z02 asserts its preconditions (V3 still stands; V2 has a decision).

Run:  python3 -u tests/test_attack_s503a.py          (script form: one line per test)
      pytest tests/test_attack_s503a.py
"""
import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_seal_damaged_b133 as B          # noqa: E402  (its helpers; no gate is run by import)
import test_attack_s495a as Y               # noqa: E402  (its helpers; no test is run by import)

try:
    import pytest
except ImportError:                          # script form without pytest
    pytest = None

LIMIT_F3_SHA = ("limit F3 (READY_s498a): the round-5c guard checks the standing grade's version id, not its "
                "dataset sha256; a hand-edited line with a null dataset sha256 (and a matching grade_key) is "
                "named in a notice signed with null. No live path writes such a line")
XFAIL = {}                                   # test id -> reason (strict: a pass is a failure)


def _xfail(reason):
    def deco(fn):
        XFAIL[fn.__name__.split("_")[1]] = reason
        return pytest.mark.xfail(strict=True, reason=reason)(fn) if pytest else fn
    return deco


K = B.K
P = B.P
check = B.check
AF = "SEAL_DAMAGED_AFTER_FINAL_GRADE"
TGT = {"date": K.TARGET[0], "session": K.TARGET[1]}


# ---- Z01: the decision table, by direct call -----------------------------------------------------------
def _line(state, vid, vsha, ln, lsha, first=True, **kw):
    g = {"state": state, "arm_id": B.ARM, "target": dict(TGT), "grading_version_id": vid,
         "grading_dataset_sha256": vsha, "ledger_line": ln, "line_sha256": lsha, "first_for_key": first,
         "in_hit_rate": state in ("GRADED_HIT", "GRADED_MISS")}
    if ln is not None:
        g["grade_key"] = ["line", ln, lsha, vsha]
        g["seal_durable_utc"] = "2000-01-01T00:00:00Z"
    g.update(kw)
    return g


def test_Z01_after_final_told_decision_table():
    pc, _ = B._mods()
    s1, s2 = "a" * 64, "b" * 64
    v3, v3s, v2, v2s = "daily3-v3", "3" * 64, "daily3-v2", "2" * 64
    g = _line("GRADED_HIT", v3, v3s, 1, s1)
    check(pc.grade_shows_checked_seal(g), "SETUP", "the synthetic standing line does not show a checked seal")
    rows = {
        "none": ([], True),
        "SEAL_UNPROVEN line 1": ([_line("ERROR_SEAL_UNPROVEN", v2, v2s, 1, s1)], True),
        "PENDING line 1": ([_line("PENDING", v2, v2s, 1, s1)], True),
        "ERROR_STALE line 1": ([_line("ERROR_STALE", v2, v2s, 1, s1)], True),
        "final GRADED_MISS line 2": ([_line("GRADED_MISS", v2, v2s, 2, s2)], False),
        "target ERROR_MISSING": ([_line("ERROR_MISSING", v2, v2s, None, None, first=False)], False),
        "target ERROR_SEAL_DAMAGED": ([_line("ERROR_SEAL_DAMAGED", v2, v2s, None, None, first=False)], False),
    }
    got, bad = {}, []
    for name, (own, want) in rows.items():
        r = pc._after_final_told(g, [g] + own, v2, v2s)
        got[name] = r
        if r is not want:
            bad.append(f"{name}: {r} (want {want})")
    gn = dict(g, grading_version_id=None)
    got["standing has no version id"] = pc._after_final_told(gn, [gn], v2, v2s)
    if got["standing has no version id"] is not False:
        bad.append("standing has no version id: notice kept (F3 guard)")
    check(not bad, "Z01", f"{bad}; table {got}")
    return got


# ---- Z02: MW2 reachability, live ---------------------------------------------------------------------
def _final_per_line(root):
    pc, _ = B._mods()
    seen = {}
    for g in K.read_grades(P(root)["grades"]):
        if g.get("state") in pc.FINAL_STATES and g.get("ledger_line") is not None:
            k = (g["ledger_line"], g.get("line_sha256"))
            seen[k] = seen.get(k, 0) + 1
    return {f"{k[0]}:{str(k[1])[:8]}": n for k, n in seen.items() if n > 1}


def _own(root, pointer):
    pc, _ = B._mods()
    vid, vsha = Y._ident_of(root, pointer)
    own = pc.governing_grade(pc.key_grade_lines(K.read_grades(P(root)["grades"]), TGT["date"], TGT["session"],
                                                B.ARM, vid, vsha))
    return None if own is None else (own.get("state"), own.get("ledger_line"))


def test_Z02_final_own_line_beside_standing_unreachable():
    pc, _ = B._mods()
    out, bad = {}, []
    cand = "daily3_candidate.json"
    # (a) Y05 shape, then V2 graded with the normal log too
    root, dc, v3, names, first, n0 = Y._retryable_first("z02a")
    for ptr in (cand, v3, cand):
        B.grade(root, pointer=ptr)
    out["a"] = {"own_v2": _own(root, cand), "own_v3": _own(root, v3), "dup_final": _final_per_line(root)}
    # (b) Y05 shape, then the pinned line replaced (same key, other bytes, re-made receipt), V2 graded
    w, root, vault, dc, v3 = Y._a07("z02b")
    empty = root / "known_empty.jsonl"
    empty.write_text("")
    B.grade(root, known=empty)
    B.grade(root, pointer=v3)
    B._replace_line_same_key(root, B._pool_miss())
    B.grade(root)
    B.grade(root)
    out["b"] = {"own_v2": _own(root, cand), "own_v3": _own(root, v3), "dup_final": _final_per_line(root)}
    # (c) Y05 shape, then a second ledger line for the same key (a later record), V2 graded twice
    root, dc, v3, names, first, n0 = Y._retryable_first("z02c")
    P(root)["rec"].unlink(missing_ok=True)
    pc.append_sealed(P(root)["led"], [K.make_record(B._pool_miss(), pc.utc_now_z(), arm=B.ARM)])
    B.grade(root)
    B.grade(root)
    out["c"] = {"own_v2": _own(root, cand), "own_v3": _own(root, v3), "dup_final": _final_per_line(root)}
    # row B193 (Beta R3 Q7): the preconditions are asserted, not assumed: in each case V3's GRADED_HIT still
    # governs V3, and V2 has a decision of its own (else "never a final line-level grade" is empty)
    for k, ptr_root in (("a", out["a"]), ("b", out["b"]), ("c", out["c"])):
        if ptr_root["own_v2"] is None:
            bad.append(f"{k}: V2 has no governing grade (the case tests nothing)")
        if ptr_root.get("own_v3") != ("GRADED_HIT", 1):
            bad.append(f"{k}: V3 does not still stand: {ptr_root.get('own_v3')}")
    for k, v in out.items():
        if v["dup_final"]:
            bad.append(f"{k}: two final grades on one (line, sha): {v['dup_final']}")
        if v["own_v2"] is not None and v["own_v2"][1] is not None and v["own_v2"][0] in pc.FINAL_STATES:
            bad.append(f"{k}: V2 governs a final line-level grade beside V3's standing one: {v['own_v2']}")
    check(not bad, "Z02", f"{bad}; {out}")
    return out


# ---- Z03: F3 with a null dataset sha256 --------------------------------------------------------------
@_xfail(LIMIT_F3_SHA)
def test_Z03_notice_never_signed_with_null_dataset_sha():
    w, root, vault, dc, v3 = Y._a07("z03")
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    q = P(root)
    lines, n = [], 0
    for ln in q["grades"].read_text().splitlines():
        g = json.loads(ln)
        if g.get("state") == "GRADED_HIT":
            g["grading_dataset_sha256"] = None
            g["grade_key"] = g["grade_key"][:3] + [None]
            n += 1
        lines.append(json.dumps(g, sort_keys=True))
    check(n == 1, "SETUP", f"{n} hit lines rewritten (want 1)")
    q["grades"].write_text("\n".join(lines) + "\n")
    q["rec"].unlink()
    blk = B.grade(root)
    nn = [(x.get("code"), x.get("grading_version_id") is None, x.get("grading_dataset_sha256"))
          for x in Y._key_notices(root) if x.get("grading_dataset_sha256") is None]
    ne = [(x.get("state"), x.get("grading_dataset_sha256"))
          for x in blk.get("seal_damaged_after_final") or [] if x.get("grading_dataset_sha256") is None]
    got = {"null_sha_notices": nn, "null_sha_entries": ne, "due": B._due(blk)}
    check(not nn and not ne, "Z03", f"signed with a null dataset sha256: {got}")
    return got


# ---- Z04-Z08: F1 neighbours --------------------------------------------------------------------------
def _signed_v3_once(root, v3, tag, extra_bad=()):
    af = Y._af(root)
    v3id = Y._ident_of(root, v3)
    check(len(af) == 1, tag, f"after-final notices {len(af)} (want 1): {[(n.get('grading_version_id'), n.get('state')) for n in af]}")
    check((af[0].get("grading_version_id"), af[0].get("grading_dataset_sha256")) == v3id, tag,
          f"not signed with the standing version: {af[0].get('grading_version_id')}")
    other = [n for n in Y._key_notices(root) if n.get("grading_version_id") in extra_bad]
    check(not other, tag, f"a notice with another version's identity: {[(n.get('code'), n.get('grading_version_id')) for n in other]}")
    return af[0]


def test_Z04_retryable_first_v3_miss():
    w, root, vault, dc, v3 = Y._a07("z04", pool=B._pool_miss())
    empty = root / "known_empty.jsonl"
    empty.write_text("")
    first = B._due(B.grade(root, known=empty))
    check(first == "ERROR_SEAL_UNPROVEN", "SETUP", f"V2 first {first}")
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_MISS", "SETUP", "V3 not a miss")
    P(root)["rec"].unlink()
    blk = B.grade(root)
    n = _signed_v3_once(root, v3, "Z04", (B._cand_vid(root),))
    check(n.get("state") == "GRADED_MISS", "Z04", f"state {n.get('state')}")
    sad = [(x.get("grading_version_id"), x.get("grading_dataset_sha256")) for x in blk.get("seal_damaged_after_final") or []]
    check(sad == [Y._ident_of(root, v3)], "Z04", f"Chapter 13 entry {sad}")
    return {"notice": (n.get("code"), n.get("state")), "entries": len(sad)}


def test_Z05_retryable_first_third_loss_one_notice():
    w, root, vault, dc, v3 = Y._a07("z05")
    empty = root / "known_empty.jsonl"
    empty.write_text("")
    check(B._due(B.grade(root, known=empty)) == "ERROR_SEAL_UNPROVEN", "SETUP", "V2 first not retryable")
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    names = {"V2": B._cand_vid(root), "V3": B._cand_vid(root, v3)}
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()                                  # second loss
    B.grade(root)
    rp.write_bytes(saved)                        # restored
    B.grade(root)
    B.grade(root, pointer=v3)
    rp.unlink()                                  # third loss
    B.grade(root)
    B.grade(root)
    n = _signed_v3_once(root, v3, "Z05", (names["V2"],))
    return {"notices": Y._summ(root, names), "v3_state": n.get("state")}


def test_Z06_two_retryable_versions_before_v3():
    w, root, vault, dc, v3 = Y._a07("z06")
    v4 = Y._version(root, 3)
    empty = root / "known_empty.jsonl"
    empty.write_text("")
    s2 = B._due(B.grade(root, known=empty))
    s4 = B._due(B.grade(root, pointer=v4, known=empty))
    check((s2, s4) == ("ERROR_SEAL_UNPROVEN",) * 2, "SETUP", f"V2 {s2}, V4 {s4}")
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    names = {"V2": B._cand_vid(root), "V3": B._cand_vid(root, v3), "V4": B._cand_vid(root, v4)}
    P(root)["rec"].unlink()
    B.grade(root)
    B.grade(root, pointer=v4)
    B.grade(root, pointer=v4)
    B.grade(root)
    _signed_v3_once(root, v3, "Z06", (names["V2"], names["V4"]))
    return {"notices": Y._summ(root, names)}


def test_Z07_candidate_retryable_after_v3_final_is_a07():
    w, root, vault, dc, v3 = Y._a07("z07")
    check(B._due(B.grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    names = {"V2": B._cand_vid(root), "V3": B._cand_vid(root, v3)}
    empty = root / "known_empty.jsonl"
    empty.write_text("")
    before = len(K.read_grades(P(root)["grades"]))
    B.grade(root, known=empty)
    v2_lines = [g for g in B.grades_for_target(root) if g.get("grading_version_id") == names["V2"]]
    check(not v2_lines, "Z07", f"V2 wrote a grade on the key after V3's final one: {[g['state'] for g in v2_lines]}")
    P(root)["rec"].unlink()
    B.grade(root, known=empty)
    B.grade(root)
    _signed_v3_once(root, v3, "Z07", (names["V2"],))
    return {"grades_before": before, "notices": Y._summ(root, names)}


def test_Z08_pending_pin_on_current_version():
    """A PENDING line of the older (current) version pins the key; the candidate's GRADED_HIT stands. PENDING
    means the target is not in that version's rows, so the key is not due for it: grading it after the loss
    makes no after-final entry at all (the round-5c condition is never asked). Grading the candidate then tells
    it once, signed with the candidate. So PENDING never reaches _after_final_told as 'own' (measured here)."""
    pc, _ = B._mods()
    w, root, vault, dc = K.practice_root("z08")
    K.seal_now(root)
    cur = "daily3_current.json"
    B.grade(root, pointer=cur)                   # its own due grade is an earlier draw; the key's line is PENDING
    check([g["state"] for g in B.grades_for_target(root)] == ["PENDING"], "SETUP", "current version not PENDING")
    B.stage(root, vault)
    check(B._due(B.grade(root)) == "GRADED_HIT", "SETUP", "candidate not a hit")
    names = {"CUR": B._cand_vid(root, cur), "CAND": B._cand_vid(root)}
    check(names["CUR"] != names["CAND"], "SETUP", "current and candidate are one version")
    n0 = len(Y._key_notices(root))
    P(root)["rec"].unlink()
    blk_cur = B.grade(root, pointer=cur)
    after_cur = len(Y._key_notices(root)) - n0
    blk = B.grade(root)
    new = Y._key_notices(root)[n0:]
    got = {"own_cur": _own(root, cur), "cur_entries": len(blk_cur.get("seal_damaged_after_final") or []),
           "notices_after_cur_run": after_cur,
           "new": [(n.get("code"), Y._label(root, n.get("grading_version_id"), names), n.get("state")) for n in new]}
    check(got["cur_entries"] == 0 and after_cur == 0, "Z08", f"the current version's run named the key: {got}")
    check(len(new) == 1 and new[0].get("code") == AF
          and (new[0].get("grading_version_id"), new[0].get("grading_dataset_sha256")) == Y._ident_of(root, "daily3_candidate.json"),
          "Z08", f"want one notice signed with the candidate: {got}")
    return got


TESTS = [test_Z01_after_final_told_decision_table, test_Z02_final_own_line_beside_standing_unreachable,
         test_Z03_notice_never_signed_with_null_dataset_sha, test_Z04_retryable_first_v3_miss,
         test_Z05_retryable_first_third_loss_one_notice, test_Z06_two_retryable_versions_before_v3,
         test_Z07_candidate_retryable_after_v3_final_is_a07, test_Z08_pending_pin_on_current_version]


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
                print(f"{tid} XPASS (strict xfail: {XFAIL[tid][:60]}...) {json.dumps(r, default=str)[:300]}", flush=True)
                continue
            print(f"{tid} PASS {json.dumps(r, default=str)[:700]}", flush=True)
            ok += 1
        except AssertionError as e:
            if tid in XFAIL and not str(e).startswith("[SETUP]"):
                print(f"{tid} XFAIL ({XFAIL[tid][:60]}...) {str(e)[:600]}", flush=True)
                ok += 1
                continue
            print(f"{tid} FAIL {str(e)[:1400]}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{tid} CRASH {type(e).__name__}: {e} | {traceback.format_exc()[-800:]}", flush=True)
    if "--report-hits" in sys.argv[1:]:
        print(f"MUT_HITS={B.HITS['n']}", flush=True)
    print(f"ATTACK {ok}/{n} PASS", flush=True)
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
