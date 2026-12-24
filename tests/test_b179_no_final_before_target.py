#!/usr/bin/env python3
"""
Row B179: no final grade before the target draw exists (owner 2026-12-19 11:08 PM, option (a);
owner 2026-12-22 6:58 PM, "B179: no switch"). CPU only, synthetic draws only.

A final grade line is never graded again on any version. So a final line made on a version that does
not hold the target leaves the target's own version with no grade line, and its release waits for
ever. Now such a line is PENDING until the target's row is in the grading version.

  P01  the goal end to end: abstention PENDING on the released version, ABSTAINED on the candidate,
       release exit 0 with the draw listed as not counted
  P02  the same for a receipted first record that grades ERROR_VALUE
  P03  an unreceipted ERROR_MALFORMED line with a valid target: PENDING early, final with the target
  P04  a later line for the same arm and target: PENDING early, then SUPERSEDED; never the first slot
  P05  a receipted first record that is malformed: ERROR_SEAL_DAMAGED early, with its notice
  P06  with the target present every grade is unchanged (12 states, live; and replay)
  P07  grading twice on one version adds no line
  P08  summaries count the early line as PENDING; the miss streak does not move
  P09  the loop's check_grade accepts the abstain seal on the candidate after an early grade
  P10  stated limit: an early final line already in the file still blocks its release
  P11  an unparseable line and a line with a bad target stay as they were
  P12  replay mode holds the same way, through grade_record and grade_ledger
  E3   target-level grades (no good sealed record for a due target) are not held (attack s595a, G1)

Run:  python3 -u tests/test_b179_no_final_before_target.py             all gates
      python3 -u tests/test_b179_no_final_before_target.py --mutants   the eight mutants
      pytest tests/test_b179_no_final_before_target.py                 the gates (no mutants)
Mutants are applied in memory, each in its own child process. KILLED only if the credited gate fails
on an assertion with its own tag and the mutated text was found once.
"""
import json
import os
import subprocess
import sys
import tempfile
import traceback
import types
from pathlib import Path
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("K3_SELFTEST_DIR", tempfile.mkdtemp(prefix="b179_"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
import test_stage_release_k3 as K          # noqa: E402  (helpers; its own gates do not run)

ARM = "step6_k20"
CUR, CAND = "daily3_current.json", "daily3_candidate.json"
MUTANT = os.environ.get("B179_MUTANT") or None
LEDGER_CALL = "        g = _hold_until_target(g, obj, gidx, grading_identity)       # row B179\n"
TARGET_LEVEL_END = '                g["ledger_line"] = None\n'      # after both target-level grades are made
STATE_TEST = '    if g["state"] not in FINAL_STATES or not isinstance(record, dict):\n'
# id: (old text, new text, gate, what is weakened)
MUTANTS = {
    "MP1": (STATE_TEST, STATE_TEST.replace("not in FINAL_STATES", "!= ABSTAINED"), "P02",
            "hold only ABSTAINED"),
    "MP2": ("    return _hold_until_target(g, record, gidx, grading_identity)\n", "    return g\n", "P12",
            "hold in grade_ledger only"),
    "MP3": (LEDGER_CALL, "", "P01", "hold in grade_record only"),
    "MP4": ('            or (tgt["date"], tgt["session"]) in gidx.by_key:\n', "            or False:\n", "P06",
            "hold when the target exists"),
    "MP5": (STATE_TEST, STATE_TEST.replace("FINAL_STATES", "FINAL_STATES + (ERROR_SEAL_DAMAGED,)"), "P05",
            "hold ERROR_SEAL_DAMAGED"),
    "MP6": (LEDGER_CALL, "        _was = g['state']\n" + LEDGER_CALL +
            "        first_for_key = first_for_key or (_was == SUPERSEDED and g['state'] == PENDING)\n", "P04",
            "first_for_key true on a held SUPERSEDED"),
    "MP7": (TARGET_LEVEL_END, "                if (d, s) not in gidx.by_key:\n"
            "                    g = _grade(PENDING, 'held', {'arm_id': aid, 'target': {'date': d, 'session': s}},\n"
            "                               grading_identity)\n" + TARGET_LEVEL_END, "E3",
            "hold target-level grades too"),
    "MP8": (TARGET_LEVEL_END, "                if g['state'] == ERROR_SEAL_DAMAGED and (d, s) not in gidx.by_key:\n"
            "                    g = _grade(PENDING, 'held', {'arm_id': aid, 'target': {'date': d, 'session': s}},\n"
            "                               grading_identity)\n" + TARGET_LEVEL_END, "E3",
            "hold only the target-level ERROR_SEAL_DAMAGED too"),
}

if MUTANT:
    _old, _new, _gate, _what = MUTANTS[MUTANT]
    _src = (REPO / "pool_contract.py").read_text(encoding="utf-8")
    if _src.count(_old) != 1:
        sys.exit(f"MUTANT {MUTANT}: text found {_src.count(_old)} times")
    _m = types.ModuleType("pool_contract")
    _m.__file__ = str(REPO / "pool_contract.py")
    sys.modules["pool_contract"] = _m
    exec(compile(_src.replace(_old, _new), "pool_contract.py@" + MUTANT, "exec"), _m.__dict__)
    K._MODS["pc"] = _m


def check(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


# ------------------------------------------------------------------------------- helpers ----
def record(kind="hit", arm=ARM, history=None, gen=None):
    """A record for TARGET. kind: hit, miss, abstain, value (a pool value of 1000), malformed (a
    pool_sha256 that does not match the pool)."""
    P = K.PC()
    hist = K.V1 if history is None else history
    v = K.VAL[K.TARGET]
    pool = [] if kind == "abstain" else [(v + (kind == "miss") + j) % 1000 for j in range(20)]
    r = P.build_pool_record(
        arm_id=arm, settings={"selftest": "b179"}, history_rows=hist,
        dataset_sha256=K.sha256_bytes(json.dumps(K.V1).encode()),
        target_date=K.TARGET[0], target_session=K.TARGET[1], pool=pool, k_requested=20,
        abstain=kind == "abstain", abstain_reason="signal_gate" if kind == "abstain" else None,
        generated_at_utc=gen or P.utc_now_z())
    if kind == "value":
        r["pool"] = [1000] + r["pool"][1:]
        r["pool_sha256"] = P.pool_sha256(r["pool"])
    elif kind == "malformed":
        r["pool_sha256"] = "0" * 64
    return resign(r)


def resign(r):
    r["record_sha256"] = K.PC().record_sha256(r)
    return r


def ledger(root):
    return root / "predictions" / "sealed_pools.jsonl"


def seal(root, *recs):
    K.PC().append_sealed(ledger(root), list(recs))


def raw_line(root, data):
    """A closed ledger line with no receipt."""
    ledger(root).parent.mkdir(parents=True, exist_ok=True)
    with open(ledger(root), "ab") as f:
        f.write(data + b"\n")


def lines(root, pointer=None):
    """The grade lines of the file (on one pointer's version, if given)."""
    out = K.read_grades(root / "predictions" / "pool_grades.jsonl")
    if pointer:
        sha = json.loads((root / pointer).read_text())["sha256"]
        out = [g for g in out if g["grading_dataset_sha256"] == sha]
    return out


def states(gs):
    return [(g["ledger_line"], g["state"]) for g in gs]


def stage(root, vault, tag):
    rc, _o, e = K.run_sr(K.base_args(root) + ["--stage", "--source", f"vault:{vault}"])
    check(rc == 0, "SETUP", f"{tag}: stage rc {rc} {e!r}")


def release(root, dc):
    return K.run_sr(K.base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", ARM])


def early_then_release(tag, kind, final):
    w, root, vault, dc = K.practice_root(tag.lower())
    seal(root, record(kind))
    K.grade_due(root, pointer=CUR)
    early = [g for g in lines(root) if g["ledger_line"] == 1]
    check([g["state"] for g in early] == ["PENDING"], tag, f"early grade {states(early)}")
    check(final in early[0]["reason"], tag, f"the reason does not name the held state: {early[0]['reason']}")
    stage(root, vault, tag)
    blk = K.grade_due(root, pointer=CAND)
    check((blk["due_grade"] or {}).get("state") == final, tag, f"candidate grade {blk['due_grade']}")
    check(states(lines(root, CAND)) == [(1, final)], tag, f"lines on the candidate {states(lines(root, CAND))}")
    cand = (root / CAND).read_bytes()
    rc, _o, e = release(root, dc)
    check(rc == 0, tag, f"release rc {rc} {e!r}")
    check((root / CUR).read_bytes() == cand, tag, "the release pointer is not the candidate")
    rec = [json.loads(x) for x in (root / "predictions" / "release_record.jsonl").read_text().splitlines()]
    want = [{"arm_id": ARM, "date": K.TARGET[0], "session": K.TARGET[1], "state": final}]
    check([r["phase"] for r in rec] == ["releasing", "released"]
          and all(r.get("not_counted") == want for r in rec), tag, f"release record {rec}")


# --------------------------------------------------------------------------------- gates ----
def test_P01_abstention_released():
    early_then_release("P01", "abstain", "ABSTAINED")


def test_P02_value_error_released():
    early_then_release("P02", "value", "ERROR_VALUE")


def test_P03_unreceipted_malformed():
    w, root, vault, dc = K.practice_root("p03")
    raw_line(root, json.dumps(record("malformed")).encode())
    K.grade_due(root, pointer=CUR)
    early = [g for g in lines(root) if g["ledger_line"] == 1]
    check([g["state"] for g in early] == ["PENDING"] and early[0]["first_for_key"] is False, "P03",
          f"early {early}")
    stage(root, vault, "P03")
    K.grade_due(root, pointer=CAND)
    late = [g for g in lines(root, CAND) if g["ledger_line"] == 1]
    check([g["state"] for g in late] == ["ERROR_MALFORMED"], "P03", f"with the target {states(late)}")


def test_P04_later_line():
    w, root, vault, dc = K.practice_root("p04")
    seal(root, record("hit"), record("miss"))
    P = K.PC()
    K.grade_due(root, pointer=CUR)
    early = [g for g in lines(root) if g["ledger_line"] is not None]
    check(states(early) == [(1, "PENDING"), (2, "PENDING")], "P04", f"early {states(early)}")
    gov = P.governing_grade([g for g in early if g["target"]["date"] == K.TARGET[0]])
    check([g["first_for_key"] for g in early] == [True, False] and gov["ledger_line"] == 1, "P04",
          f"first slot {[g['first_for_key'] for g in early]}, governing line {gov['ledger_line']}")
    stage(root, vault, "P04")
    blk = K.grade_due(root, pointer=CAND)
    late = lines(root, CAND)
    check(states(late) == [(1, "GRADED_HIT"), (2, "SUPERSEDED")]
          and [g["first_for_key"] for g in late] == [True, False], "P04", f"with the target {states(late)}")
    check(blk["due_grade"]["ledger_line"] == 1 and blk["summary_current"]["graded"] == 1, "P04",
          f"due grade {blk['due_grade']}")


def test_P05_seal_damaged_stays():
    w, root, vault, dc = K.practice_root("p05")
    seal(root, record("malformed"))
    K.grade_due(root, pointer=CUR)
    early = [g for g in lines(root) if g["ledger_line"] == 1]
    check([g["state"] for g in early] == ["ERROR_SEAL_DAMAGED"] and early[0]["first_for_key"] is True,
          "P05", f"early {states(early)}")
    P = K.PC()
    np = P.owner_notices_path(ledger(root))
    notes = [json.loads(x) for x in np.read_text().splitlines()] if np.is_file() else []
    mine = [n for n in notes if n.get("code") == "SEAL_DAMAGED" and n["target"]["date"] == K.TARGET[0]
            and n["target"]["session"] == K.TARGET[1]]
    check(len(mine) == 1, "P05", f"notices for the target: {notes}")


def _p06_grades(mode):
    """Grades on V2 (the target is present) of one ledger with a line per state."""
    P = K.PC()
    d = K.fresh(f"p06_{mode}")
    s1, _v = K.publish(d, K.V1, K.T["v1"], pointer=None)
    s2, v2 = K.publish(d, K.V2, K.T["v2"], s1, pointer=None)
    gen = "2000-01-11T08:10:00.000000Z"
    stale = record("hit", "stale", gen=gen)
    stale["dataset_sha256"] = "f" * 64
    recs = [record("hit", "hit", gen=gen), record("miss", "miss", gen=gen), record("abstain", "abst", gen=gen),
            record("hit", "hit", gen=gen), record("malformed", "malf", gen=gen), record("value", "value", gen=gen),
            record("hit", "late", gen=gen), record("hit", "short", history=K.V1[:-1], gen=gen), resign(stale),
            record("malformed", "damaged", gen=gen)]
    ent = [(i, K.sha256_bytes(json.dumps(r).encode()), r, None) for i, r in enumerate(recs, 1)]
    ent.append((11, "a" * 64, None, "bad JSON: x"))
    seals = {i: K.T["pre"] for i in range(1, 11)}
    del seals[5]                                   # no receipt: malformed, not seal damaged
    seals[7] = "2000-01-11T22:00:00.000000Z"       # sealed after the publication
    ident = {"sha256": s2, "version_id": v2, "published_utc": K.T["v2"], "predecessor_sha256": s1}
    kw = {"publications": P.Publications([str(d)]), "seal_times": seals, "seal_damage": [],
          "outcome_known": {K.TARGET: K.T["k2"]}} if mode == "live" else {}

    def run(entries, **more):
        return P.grade_ledger(entries, K.V2, ident, lambda s: K.V1 if s == s1 else None, mode=mode,
                              due_targets=[K.TARGET], **dict(kw, **more))
    out = run(ent)
    out += run([], arms=["none"])                  # nothing sealed
    unsealed = [(1, "b" * 64, record("hit", "unproven", gen=gen), None)]
    out += run(unsealed, **({"seal_times": {}} if mode == "live" else {}))
    return out


def test_P06_target_present_unchanged():
    P = K.PC()
    want = {"live": ["GRADED_HIT", "GRADED_MISS", "ABSTAINED", "SUPERSEDED", "ERROR_MALFORMED",
                     "ERROR_VALUE", "ERROR_NOT_FROZEN", "ERROR_TARGET_MISMATCH", "ERROR_STALE",
                     "ERROR_SEAL_DAMAGED", "ERROR_MALFORMED"],
            "replay": ["GRADED_HIT", "GRADED_MISS", "ABSTAINED", "SUPERSEDED", "ERROR_MALFORMED",
                       "ERROR_VALUE", "GRADED_HIT", "GRADED_HIT", "ERROR_STALE", "ERROR_MALFORMED",
                       "ERROR_MALFORMED"]}
    seen = set()
    for mode in ("live", "replay"):
        got = _p06_grades(mode)
        seen |= {g["state"] for g in got}
        by_line = [g["state"] for g in got[:11]]
        check(by_line == want[mode], "P06", f"{mode}: {by_line}")
        with mock.patch.object(P, "_hold_until_target", lambda g, *a: g, create=True):
            plain = _p06_grades(mode)
        check(got == plain, "P06", f"{mode}: a grade differs from the grade without the hold")
    check(seen == set(P.STATES) - {"PENDING"}, "P06", f"states not reached: {set(P.STATES) - seen}")


def test_P07_twice_adds_nothing():
    w, root, vault, dc = K.practice_root("p07")
    seal(root, record("abstain"), record("hit"), record("value", "other"))
    raw_line(root, json.dumps(record("malformed", "third")).encode())
    gf = root / "predictions" / "pool_grades.jsonl"
    for ptr in (CUR, CAND):
        if ptr == CAND:
            stage(root, vault, "P07")
        K.grade_due(root, pointer=ptr)
        one = gf.read_bytes()
        blk = K.grade_due(root, pointer=ptr)
        check(gf.read_bytes() == one and blk["new_grades"] == 0, "P07", f"{ptr}: the second run wrote a line")
    n = [g["ledger_line"] for g in lines(root, CUR) if g["state"] == "PENDING"]
    check(n == [1, 2, 3, 4], "P07", f"held lines on the released version {n}")


def test_P08_summary_and_streak():
    """One counted miss for the last draw of V1, then two early records for TARGET."""
    P = K.PC()
    d = K.fresh("p08")
    v0, last = K.V1[:-1], K.KEYS_V1[-1]
    s0, _ = K.publish(d, v0, "2000-01-11T06:00:00.000000Z", pointer=None)
    K.publish(d, K.V1, K.T["v1"], s0)
    miss = P.build_pool_record(arm_id=ARM, settings={"selftest": "b179"}, dataset_sha256=s0, history_rows=v0,
                               target_date=last[0], target_session=last[1],
                               pool=[(K.VAL[last] + 1 + j) % 1000 for j in range(20)], k_requested=20,
                               generated_at_utc="2000-01-11T06:30:00.000000Z")
    P.append_sealed(ledger(d), [miss], _now=lambda: "2000-01-11T07:00:00.000000Z")
    P.append_outcome_known(d / "predictions" / "outcome_known.jsonl", K.KEYS_V1,
                           "2000-01-11T07:30:00.000000Z", source="practice:k3t", run_id="fixture")
    a = K.grade_due(d)
    check(a["due_grade"]["state"] == "GRADED_MISS" and a["miss_streak"]["consecutive_misses"] == 1, "SETUP",
          f"{a['due_grade']} {a['miss_streak']}")
    seal(d, record("abstain"), record("hit"))
    b = K.grade_due(d)
    c = {k: v for k, v in b["summary_current"]["counts"].items() if v}
    check(c == {"GRADED_MISS": 1, "PENDING": 2}, "P08", f"counts {c}")
    check(b["miss_streak"] == a["miss_streak"], "P08", f"streak {a['miss_streak']} -> {b['miss_streak']}")
    check(all(b["summary_current"][k] == a["summary_current"][k] for k in ("graded", "hits", "expected_hits")),
          "P08", f"hit rate {a['summary_current']} -> {b['summary_current']}")


def test_P09_loop_accepts_abstain():
    """Chapter 13's real sealed block and result builder, read by the loop's real check_grade."""
    import agents.watcher_loop as WL
    import chapter_13_orchestrator as CO
    w, root, vault, dc = K.practice_root("p09")
    rec = record("abstain")
    seal(root, rec)
    K.grade_due(root, pointer=CUR)
    stage(root, vault, "P09")
    blk = K.grade_due(root, pointer=CAND)
    pred = root / "predictions"
    ent = K.PC().read_ledger(ledger(root))[0]
    ptr = json.loads((root / CAND).read_text())
    ctx = {"cycle_id": "cyc-1", "primary_arm": ARM,
           "dataset": {"version_id": ptr["version_id"], "sha256": ptr["sha256"]},
           "graded_draw": {"date": K.TARGET[0], "session": K.TARGET[1]},
           "snapshot_pointer": {"path": str(root / CAND)},
           "stream": {"sealed_ledger": str(ledger(root)), "pool_grades": str(pred / "pool_grades.jsonl"),
                      "outcome_known_log": str(pred / "outcome_known.jsonl")},
           "expected_seal": {"kind": "abstain", "ledger_line": 1, "line_sha256": ent[1],
                             "record_sha256": rec["record_sha256"]},
           "c13_interface": {"audit_only": True}}
    orch = types.SimpleNamespace(_last_sealed_grading=blk, loop_cycle_id="cyc-1", pool_source="sealed",
                                 _diag_kwargs={"outcome_known_log": str(pred / "outcome_known.jsonl")})
    check(blk["counted_due_new"] is False, "P09", "an abstention was counted")
    res = CO.build_once_result(orch, {"cycle_id": "c13-1", "outcome": "no_counted_grade"}, {})
    bad = WL.check_grade(ctx, res, types.SimpleNamespace(ledger=str(ledger(root))))
    check(bad is None, "P09", f"check_grade stopped the cycle: {bad}")


def test_P10_limit_old_final_line():
    """A stated limit, not a wish: a final line written early by the old code is not repaired."""
    w, root, vault, dc = K.practice_root("p10")
    seal(root, record("abstain"))
    with mock.patch.object(K.PC(), "_hold_until_target", lambda g, *a: g, create=True):
        K.grade_due(root, pointer=CUR)
    check([g["state"] for g in lines(root) if g["ledger_line"] == 1] == ["ABSTAINED"], "SETUP", "no old line")
    stage(root, vault, "P10")
    K.grade_due(root, pointer=CAND)
    rc, _o, e = release(root, dc)
    check(rc == 3 and "no grade line made against candidate" in e, "P10", f"rc {rc} {e!r}")


def test_P11_no_valid_target():
    """Without a valid target nothing is held: every such line keeps the grade it had."""
    P = K.PC()
    w, root, vault, dc = K.practice_root("p11")
    raw_line(root, b"{not json")
    bad = record("hit")
    bad["target"]["date"] = "2000-02-30"
    raw_line(root, json.dumps(resign(bad)).encode())
    nodict = record("hit")
    nodict["target"] = "2000-01-11"
    raw_line(root, json.dumps(resign(nodict)).encode())
    lst = record("hit")
    lst["target"]["date"] = ["2000-01-11"]
    raw_line(root, json.dumps(resign(lst)).encode())
    K.grade_due(root, pointer=CUR)
    got = [g for g in lines(root) if g["ledger_line"] is not None]
    check(states(got) == [(i, "ERROR_MALFORMED") for i in (1, 2, 3, 4)], "P11", f"{states(got)}")
    # the two other paths a bad target takes today are not changed either: a receipted first record
    # is seal damaged (row B133), and a second line for the same key is superseded
    ident = {"sha256": "e" * 64, "version_id": "v"}
    g = P.grade_ledger([bad, bad], K.V1, ident, lambda s: K.V1, seal_times={1: K.T["pre"], 2: K.T["pre"]},
                       seal_damage=[])
    check([x["state"] for x in g] == ["ERROR_SEAL_DAMAGED", "SUPERSEDED"], "P11", f"receipted {states(g)}")


def test_P12_replay():
    P = K.PC()
    s1 = K.sha256_bytes(json.dumps(K.V1).encode())
    ident = {"sha256": s1, "version_id": "v1"}
    ident2 = {"sha256": "e" * 64, "version_id": "v2"}
    for kind, final in (("abstain", "ABSTAINED"), ("value", "ERROR_VALUE"), ("malformed", "ERROR_MALFORMED")):
        for mode in ("replay", "live"):
            r = record(kind)
            early = P.grade_record(r, K.V1, ident, K.V1, mode=mode)
            check(early["state"] == "PENDING" and final in early["reason"] and early["in_hit_rate"] is False
                  and early["record_sha256"] == r["record_sha256"], "P12", f"{mode} {kind}: early {early}")
            late = P.grade_record(r, K.V2, ident2, K.V1, mode=mode)
            check(late["state"] == final, "P12", f"{mode} {kind}: with the target {late['state']}")
    recs = [record("abstain"), record("hit"), record("value", "b"), record("malformed", "c")]
    early = P.grade_ledger(recs, K.V1, ident, lambda s: K.V1, mode="replay")
    check([g["state"] for g in early] == ["PENDING"] * 4
          and [g["first_for_key"] for g in early] == [True, False, True, True], "P12", f"ledger {states(early)}")
    late = P.grade_ledger(recs, K.V2, ident2, lambda s: K.V1, mode="replay")
    check([g["state"] for g in late] == ["ABSTAINED", "SUPERSEDED", "ERROR_VALUE", "ERROR_MALFORMED"], "P12",
          f"ledger with the target {states(late)}")


def test_E3_target_level_grades_are_not_held():
    """The grade made for a due target with no good sealed record names no ledger line and is not final:
    it is graded again on the next version, so there is nothing to hold (build brief section 3 item 4).
    Reached through grade_ledger only: Chapter 13 asks only for a due target its version holds."""
    P = K.PC()
    check(K.TARGET not in [(r["date"], r["session"]) for r in K.V1], "SETUP", "V1 holds the target")
    ident = {"sha256": K.sha256_bytes(json.dumps(K.V1).encode()), "version_id": "v1", "published_utc": K.T["v1"]}

    def run(damage, mode="live"):
        """ARM sealed an abstention, the second arm sealed nothing."""
        kw = {"seal_times": {1: K.T["pre"]}, "seal_damage": damage} if mode == "live" else {}
        return P.grade_ledger([record("abstain")], K.V1, ident, lambda s: K.V1, mode=mode,
                              due_targets=[K.TARGET], arms=[ARM, "none"], **kw)
    for name, want, got in (("nothing sealed", "ERROR_MISSING", run([])),
                            ("nothing sealed, replay", "ERROR_MISSING", run([], "replay")),
                            ("receipts lost", "ERROR_SEAL_DAMAGED", run([{"code": P.DMG_RECEIPTS_LOST}]))):
        # line 1 shows that the hold is at work in the same call
        check(states(got) == [(1, "PENDING"), (None, want)], "E3", f"{name}: {states(got)}")
        check(got[1]["arm_id"] == "none" and got[1]["target"]["date"] == K.TARGET[0]
              and got[1]["target"]["session"] == K.TARGET[1] and got[1]["in_hit_rate"] is False, "E3",
              f"{name}: {got[1]}")


GATES = [f for n, f in sorted(globals().items()) if n.startswith(("test_P", "test_E"))]


def run_gates(only=None):
    bad = n = 0
    for fn in GATES:
        gid = fn.__name__.split("_")[1]
        if only and gid != only:
            continue
        n += 1
        try:
            fn()
            print(f"{gid} PASS", flush=True)
        except AssertionError as e:
            bad += 1
            print(f"{gid} FAIL {str(e)[:500]}", flush=True)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"{gid} CRASH {type(e).__name__}: {e} | {traceback.format_exc()[-600:]}", flush=True)
    print(f"GATES {n - bad}/{n} PASS", flush=True)
    return 0 if n and not bad else 1


def run_mutants():
    killed = 0
    for mid, (_o, _n, gate, what) in MUTANTS.items():
        env = {k: v for k, v in os.environ.items() if k != "K3_SELFTEST_DIR"}
        r = subprocess.run([sys.executable, "-u", __file__, "--only", gate], capture_output=True, text=True,
                           env=dict(env, B179_MUTANT=mid), timeout=600)
        line = next((x for x in r.stdout.splitlines() if x.startswith(gate + " ")), r.stderr[-300:])
        ok = line.startswith(f"{gate} FAIL [{gate}]")
        killed += ok
        print(f"{mid} {'KILLED' if ok else 'SURVIVED'} ({what}) :: {line[:260]}", flush=True)
    print(f"MUTANTS {killed}/{len(MUTANTS)} KILLED", flush=True)
    return 0 if killed == len(MUTANTS) else 1


if __name__ == "__main__":
    if "--mutants" in sys.argv:
        sys.exit(run_mutants())
    sys.exit(run_gates(sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None))
