#!/usr/bin/env python3
"""s519a: short attack on row B193 fix round 1 (s516a). Claude attack agent. CPU only, synthetic fixtures only
(the seeded practice roots of tests/test_stage_release_k3.py, dates in 2000), every file under the test's own
scratch dir. Nothing here measures hit rate.

  E01 crash between K3's 'releasing' line and the pointer move, then K3 retried directly
  E02 the same crash, then a grade call on the candidate (V2), then K3 retried
  E03 crash after K3's notice, before the 'releasing' line, then a grade call, then K3 retried
  E04 G2: two grading versions with the same bytes: the second version's failed loss-seen notice is retried from
      its own line. Was a STRICT XFAIL (finding G2-1); passes since B193 fix round 2 (s521a) put the grading
      version id in the line's key
  E05 G2: three unreadable runs give one loss-seen line; K3's grade_refs carry no loss-seen line
  E06 G2: agents/watcher_loop.py find_durable_grade kind 'none' returns a loss-seen line (READY For the owner 3)
  E07 G4: AT05's K3 side: no release entry and no notice for this arm after K3

Run:  python3 -u tests/test_attack_s519a.py      (script form)
      pytest tests/test_attack_s519a.py
"""
import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_seal_damaged_b133 as B          # noqa: E402
import test_lost_receipt_b193 as L          # noqa: E402
try:
    import pytest
except ImportError:                          # script form without pytest
    pytest = None

XFAIL = set()     # s521a: E04 (finding G2-1) passes since fix round 2 put the version id in the loss-seen key


def _xfail(fn):
    if pytest is not None:
        return pytest.mark.xfail(strict=True, raises=AssertionError, reason="s519a finding G2-1")(fn)
    return fn

K = B.K
P = B.P
check = B.check
DMG = B.DMG
SD = "SEAL_DAMAGED"


class _Crash(BaseException):
    """A simulated process death (not caught by K3's main)."""


def _release_crash_at(root, dc, where):
    """K3 --release in process, killed at `where`: 'move' (after the 'releasing' line, before the pointer
    move) or 'releasing' (after the notice, before the 'releasing' line)."""
    sr = K.SR()
    name = "_replace_file" if where == "move" else "_append_line"
    orig = getattr(sr, name)

    def boom(*a, **k):
        raise _Crash(where)
    setattr(sr, name, boom)
    try:
        B.release(root, dc)
    except _Crash:
        pass
    finally:
        setattr(sr, name, orig)
    check(not B.released(root), "SETUP", f"crash at {where}: the pointer moved")


def _rl(root):
    return B.release_lines(root)


def _n2_nc(line):
    return [x for x in line.get("seal_damaged_not_counted") or [] if (x.get("date"), x.get("session")) == K.NEXT2]


def _common_after(root, vault, v3, v2id, tag):
    nn = L._n2_notices(root)
    check(len(nn) == 1 and nn[0].get("code") == SD, tag, f"notices for NEXT2 {[(n.get('code'), n.get('written_by')) for n in nn]}")
    sdl = [g for g in K.read_grades(P(root)["grades"]) if g.get("ledger_line") is None
           and (g.get("target") or {}).get("date") == K.NEXT2[0] and g.get("state") == DMG
           and (g.get("grading_version_id"), g.get("grading_dataset_sha256")) == v2id]
    return nn, sdl


def test_E01_crash_before_move_then_retry():
    root, vault, dc, v3 = L._seq1_setup("e01")
    v2id = L._ident(root, "daily3_candidate.json")
    _release_crash_at(root, dc, "move")
    lines = _rl(root)
    check([x.get("phase") for x in lines][-1:] == ["releasing"] and _n2_nc(lines[-1])
          and _n2_nc(lines[-1])[0].get("missing_disproved"), "SETUP", f"crash left {[(x.get('phase')) for x in lines]}")
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B.released(root), "E01", f"retry rc {rc} {(o + e)[-300:]}")
    lines = _rl(root)
    v2l = [x for x in lines if x.get("sha256") == v2id[1]]
    ents = [_n2_nc(x) for x in v2l]
    check(all(len(e) == 1 and e[0].get("state") == DMG and e[0].get("missing_disproved") for e in ents), "E01",
          f"release lines for V2 {[(x.get('phase'), _n2_nc(x)) for x in v2l]}")
    check(len({e[0]["notice_key"] for e in ents}) == 1, "E01", "two notice keys across V2's release lines")
    nn, _ = _common_after(root, vault, v3, v2id, "E01")
    agree = L._grader_agrees(root, v2id, nn[0], "E01")
    after = L._after_recovery_strict(root, vault, v3, "E01")
    return {"phases": [x.get("phase") for x in v2l], "agree": agree, "after": after}


def test_E02_crash_before_move_grade_then_retry():
    root, vault, dc, v3 = L._seq1_setup("e02")
    v2id = L._ident(root, "daily3_candidate.json")
    _release_crash_at(root, dc, "move")
    n0 = len(K.read_grades(P(root)["grades"]))
    blk = B.grade(root)                            # the grader on V2 (candidate) between the crash and the retry
    new = K.read_grades(P(root)["grades"])[n0:]
    nn, sdl = _common_after(root, vault, v3, v2id, "E02")
    check(B._due(blk) == DMG and len(sdl) == 1 and [g for g in new if not g.get("recorded_only")] == sdl[-1:], "E02",
          f"grader between crash and retry: due {B._due(blk)} new {[(g.get('ledger_line'), g.get('state'), g.get('recorded_only')) for g in new]}")
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B.released(root), "E02", f"retry rc {rc} {(o + e)[-300:]}")
    v2l = [x for x in _rl(root) if x.get("sha256") == v2id[1]]
    ents = [_n2_nc(x) for x in v2l]
    check(all(len(e) == 1 and e[0].get("state") == DMG for e in ents)
          and len({e[0]["notice_key"] for e in ents}) == 1, "E02", f"release lines {[(x.get('phase'), _n2_nc(x)) for x in v2l]}")
    nn, sdl = _common_after(root, vault, v3, v2id, "E02")
    n1 = len(K.read_grades(P(root)["grades"]))
    B.grade(root, pointer="daily3_current.json")
    check(len(K.read_grades(P(root)["grades"])) == n1 and len(L._n2_notices(root)) == 1, "E02",
          "a grade call after the retry added a line or a notice")
    after = L._after_recovery_strict(root, vault, v3, "E02")
    return {"phases": [x.get("phase") for x in v2l],
            "md_in_retry_line": [bool(e[0].get("missing_disproved")) for e in ents], "after": after}


def test_E03_crash_before_releasing_grade_then_retry():
    root, vault, dc, v3 = L._seq1_setup("e03")
    v2id = L._ident(root, "daily3_candidate.json")
    nrl = len(_rl(root))
    _release_crash_at(root, dc, "releasing")
    check(len(_rl(root)) == nrl and len(L._n2_notices(root, SD)) == 1, "SETUP", "crash state")
    blk = B.grade(root)
    check(B._due(blk) == DMG and len(L._n2_notices(root)) == 1, "E03",
          f"grader after the crash: due {B._due(blk)} notices {len(L._n2_notices(root))}")
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B.released(root) and len(L._n2_notices(root)) == 1, "E03", f"retry rc {rc} {(o + e)[-300:]}")
    after = L._after_recovery_strict(root, vault, v3, "E03")
    return {"after": after}


def _same_bytes_other_vid(root):
    """Another pointer to the candidate's own file: the same bytes (same sha256), another version id (another
    publication stamp, the same sha suffix)."""
    ptr = json.loads((root / "daily3_candidate.json").read_text())
    head, suf = ptr["version_id"].rsplit("-", 1)
    stamp = head[:-1]                                   # ...T%H%M%S%f, then 'Z'
    vid = stamp[:-1] + ("0" if stamp[-1] != "0" else "1") + head[-1] + "-" + suf
    (root / f"{vid}.json").write_bytes((root / ptr["filename"]).read_bytes())
    ptr.update(version_id=vid, filename=f"{vid}.json")
    (root / "daily3_twin.json").write_text(json.dumps(ptr, indent=2))
    return "daily3_twin.json", (ptr["version_id"], ptr["sha256"])


def test_E04_loss_line_key_has_version_id():
    """G2: the loss-seen line is written once per (arm, key, dataset sha256, grading version id), as its
    notice_key is. Two grading versions with the same bytes: the second version's failed notice is retried
    from its own line (s521a; was a strict xfail on s516a)."""
    root, vault, dc = L._first_released("e04")
    B.stage(root, vault)
    check(B._due(B.grade(root)) == "GRADED_HIT", "SETUP", "V2 not a hit")
    tw, twid = _same_bytes_other_vid(root)
    check(B._due(B.grade(root, pointer=tw)) == "GRADED_HIT", "SETUP", "V2b not a hit")
    saved = L._drop_receipt2(root)
    npath = P(root)["notices"]
    keep = npath.read_bytes() if npath.is_file() else None
    if npath.exists():
        npath.unlink()
    npath.mkdir()
    with B._record_unreadable(root, "mode000"):
        b1 = B.grade(root)
        b2 = B.grade(root, pointer=tw)
    f1 = [f for f in b1.get("owner_notice_failures") or [] if f.get("code") == L.SEEN]
    f2 = [f for f in b2.get("owner_notice_failures") or [] if f.get("code") == L.SEEN]
    ll = L._loss_lines(root)
    npath.rmdir()
    if keep is not None:
        npath.write_bytes(keep)
    P(root)["rec"].write_bytes(saved)
    for _ in range(2):
        B.grade(root)
        B.grade(root, pointer=tw)
    seen = L._n2_notices(root, L.SEEN)
    vids = sorted({n.get("grading_version_id") for n in seen})
    out = {"failures": [len(f1), len(f2)], "lines": [(g.get("grading_version_id")) for g in ll], "seen_vids": vids}
    check(len(f1) >= 1 and len(f2) >= 1, "SETUP", f"failures {out}")
    check(len(seen) == 2, "E04", f"SEAL_LOSS_SEEN notices after recovery {len(seen)} (want 2, one per version): {out}")
    return out


def test_E05_loss_line_once_over_three_runs_and_k3_refs():
    """G2: three unreadable runs, then a readable one: one loss-seen line, one SEAL_LOSS_SEEN notice; then K3:
    its release line's grade_refs name no loss-seen line and no state null (K3's filter)."""
    root, vault, dc = L._first_released("e05")
    B.stage(root, vault)
    check(B._due(B.grade(root)) == "GRADED_HIT", "SETUP", "V2 not a hit")
    saved = L._drop_receipt2(root)
    with B._record_unreadable(root, "mode000"):
        for _ in range(3):
            B.grade(root)
    n_unreadable = len(L._loss_lines(root))
    B.grade(root)
    ll = L._loss_lines(root)
    seen = L._n2_notices(root, L.SEEN)
    check(n_unreadable == 1 and len(ll) == 1 and len(seen) == 1, "E05",
          f"loss-seen lines after 3 unreadable runs {n_unreadable}, after a readable one {len(ll)}, notices {len(seen)}")
    rc, o, e = B.release(root, dc)
    check(rc == 0 and B.released(root), "E05", f"K3 rc {rc} {(o + e)[-200:]}")
    refs = B._released_line(root).get("grade_refs") or []
    bad = [r for r in refs if (r.get("grade_key") or [None])[0] == "seal_loss_seen" or r.get("state") is None]
    check(not bad, "E05", f"K3 grade_refs carry the loss-seen line: {bad}")
    P(root)["rec"].write_bytes(saved)
    return {"lines": len(ll), "seen": len(seen), "refs": len(refs)}


def test_E06_watcher_find_durable_grade_matches_loss_line():
    """READY_s516a For the owner 3, measured (ALREADY RECORDED there, not a new finding): agents/watcher_loop.py
    find_durable_grade, kind 'none', returns a loss-seen line as a durable grade (its caller then stops the cycle
    with grade_without_decision); kind 'record' does not. Passes on the package as built: it pins today's
    behaviour so a change to either side is seen."""
    import importlib
    import os
    pc, _ = B._mods()
    sys.path.insert(0, str(HERE.parent))
    wl = importlib.import_module("agents.watcher_loop")
    d = B.WORK / "e06"
    d.mkdir(parents=True, exist_ok=True)
    gp = d / "pool_grades.jsonl"
    line = {"schema": pc.SCHEMA_GRADE, "record": pc.LOSS_SEEN_RECORD, "state": None, "recorded_only": True,
            "in_hit_rate": False, "arm_id": B.ARM, "target": dict(L.N2), "grading_version_id": "v2",
            "grading_dataset_sha256": "a" * 64, "ledger_line": None, "line_sha256": None, "first_for_key": False,
            "grade_key": [pc.LOSS_SEEN_RECORD, B.ARM, L.N2["date"], L.N2["session"], "a" * 64]}
    gp.write_text(json.dumps(line) + "\n")
    out = {}
    for kind in ("none", "record"):
        ctx = {"expected_seal": {"kind": kind, "ledger_line": 2, "record_sha256": "b" * 64},
               "dataset": {"version_id": "v2", "sha256": "a" * 64}, "graded_draw": dict(L.N2), "primary_arm": B.ARM}
        out[kind] = [g.get("record") for g in wl.find_durable_grade(ctx, str(gp))]
    check(out == {"none": [pc.LOSS_SEEN_RECORD], "record": []}, "E06", f"find_durable_grade {out}")
    os.remove(gp)
    return out


def test_E07_at05_k3_side_other_arm_never_disproves():
    """G4: AT05 reads the notices BEFORE K3 runs and asserts only K3's exit code, which item 1 made 0 in every
    case. This pins K3's side: after the release, no notice names NEXT2 for this arm and the release line
    has no seal_damaged_not_counted entry for it (this arm truly never sealed it)."""
    import test_attack_s514a as A
    r = A.test_AT05_other_arm_checked_grade_does_not_disprove()
    root = K.WORK / "at05" / "root"
    rl = B._released_line(root)
    nc = _n2_nc(rl)
    mine = L._n2_notices(root)
    check(not nc and not mine, "E07", f"K3 on this arm: release entry {nc}, notices {[(n.get('code'), n.get('written_by')) for n in mine]}")
    return dict(r, release_entry=nc, notices=len(mine))


TESTS = [test_E01_crash_before_move_then_retry, test_E02_crash_before_move_grade_then_retry,
         test_E03_crash_before_releasing_grade_then_retry,
         test_E04_loss_line_key_has_version_id, test_E05_loss_line_once_over_three_runs_and_k3_refs,
         test_E06_watcher_find_durable_grade_matches_loss_line,
         test_E07_at05_k3_side_other_arm_never_disproves]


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
                print(f"{tid} PASS {json.dumps(r, default=str)[:700]}", flush=True)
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
