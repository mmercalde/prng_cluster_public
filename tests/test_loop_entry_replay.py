#!/usr/bin/env python3
"""Item 6 loop through the NORMAL ENTRY (`watcher_agent.py --loop` as a real subprocess in an
isolated workspace clone). Lane D, written blind to lanes A, B, C, G, N.

Plan v4 §6 (normal-entry harness) with the owner decisions of 2026-11-30 governing:
  * no manual approval as the normal path: every cycle runs [6] (predict, seal, grade);
  * Q12 = yes: the loop's Chapter 13 calls carry --approval-requests audit_only and
    --audit-request-path, so a retrain/regime request is RECORD-ONLY;
  * E09 exercises item 27's replay proposal and approval boundary with synthetic inputs.
    E28 retains the legacy Step 0 dispatch probe.
Beta R3 LIVE points owned here (required gates): Q1 (E43G, E44), Q2 (E42, E25), Q3 (E25, E20A),
Q4 (E41 precondition of every normal-entry leg). R3 finding 2: E31.

In the legacy dispatch gates, WATCHER (argv, manifest filter, execution set, preflight, P0.5, freshness, Step 1
selection), Step 6 (prediction_generator.py), Chapter 13, K1 (pool_contract.outcome_known_intake ->
append_outcome_known, called by the replay publisher itself since fix s27a) run in the scratch clone.
E09 uses the real WATCHER entry and Chapter 13 with a sealing fixture and a recording step stub.
Observers (decide nothing): ssh/scp/rsync shims, per-process audit log (tests/fixtures/loop_replay/
observer). Offline precondition (Beta R3 Q4): P0.5 records verified on [localhost] with a
local-only set, zero shim calls, zero non-loopback connects, and the leg's dispatch or refusal.

Run:  CUDA_VISIBLE_DEVICES= LOOP_TEST_DIR=<big disk> python3 -u tests/test_loop_entry_replay.py
      ... --only E25 | --mutants | --mutants M_Q3_PENDING | --list
Expected today (no loop code at 2eb65de): every E gate FAIL INTERFACE (argparse has no --loop).
Synthetic draws only. A test never prints a draw value.
"""
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures" / "loop_replay"))
import loop_harness as H  # noqa: E402
from loop_harness import check, mut  # noqa: E402

LOOP_FLAGS = ("--loop", "--loop-watch-pointer", "--loop-runs-dir", "--loop-primary-k", "--loop-seal-k",
              "--loop-ledger-dir", "--loop-max-cycles")
N0 = 60                                  # draws in the first published version (synthetic)
PROGRESS = Path("/tmp/cluster_progress.json")     # read only: L29 checks it is not touched


def _progress_state():
    if not PROGRESS.exists():
        return None
    st = PROGRESS.stat()
    return (H.sha256_file(PROGRESS), st.st_mtime_ns)


def _git_state():
    import subprocess
    return (subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(H.CODE), capture_output=True, text=True).stdout,
            subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=str(H.CODE),
                           capture_output=True, text=True).stdout)


def setup_ws(case, *, checkpoint=True):
    """Workspace + imported checkpoint + upstream fixture files + v1 published (K1 known lines
    first). Returns (ws, history)."""
    H.need_flags(*LOOP_FLAGS)
    ws = H.make_ws(case)
    fx = H.step6_fixture()
    if checkpoint:
        p = H.import_checkpoint(case, ws, fx)
        check(p.returncode == 0, "SETUP", f"import: {p.stderr[-300:]}")
    H.seed_step_outputs(ws, fx)
    (ws / "loop_ledger").mkdir(exist_ok=True)
    hist = H.synthetic_history(N0 + 4)
    H.publish(case, ws, hist[:N0], known_log=ws / "loop_ledger" / "outcome_known.jsonl")
    return ws, hist


def run_loop(case, ws, *, env_extra=None, timeout=1500, **kw):
    return H.run(H.loop_cmd(ws, **kw), ws, H.case_env(case, env_extra), timeout=timeout)


def last_cycle(ws, runs_dir=None):
    cs = H.cycles(ws, runs_dir)
    return cs[-1] if cs else None


def cyc_file(c, name):
    p = c["dir"] / name
    return json.loads(p.read_text()) if p.is_file() else None


def ledger_records(ws):
    out = []
    for i, line in enumerate(H.ledger_lines(ws).split(b"\n"), 1):
        if line.strip():
            try:
                out.append((i, json.loads(line), line))
            except ValueError:
                out.append((i, None, line))
    return out


def receipts(ws):
    for name in ("sealed_pools.receipts.jsonl",):
        p = ws / "loop_ledger" / name
        if p.is_file():
            return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return []


def state_of(c):
    cy = c["cycle"] or {}
    return str(cy.get("state") or cy.get("terminal_state") or "")


def reason_of(c):
    cy = c["cycle"] or {}
    return json.dumps({k: cy.get(k) for k in ("reason", "stop_reason", "state", "detail")})


def find(o, key):
    if isinstance(o, dict):
        if key in o:
            return o[key]
        for v in o.values():
            r = find(v, key)
            if r is not None:
                return r
    elif isinstance(o, list):
        for v in o:
            r = find(v, key)
            if r is not None:
                return r
    return None


def genesis(case):
    """One full genesis cycle. Returns (ws, hist, cycle, result) after asserting the generic
    normal-entry facts every later gate stands on."""
    ws, hist = setup_ws(case)
    if mut("M_E42_JUNK"):                       # a stray non-seal line in the fresh ledger
        (ws / "loop_ledger" / "sealed_pools.jsonl").write_text("not a seal record\n")
    p = run_loop(case, ws)
    c = last_cycle(ws)
    check(c is not None, "E42", f"no cycle recorded: rc={p.returncode} {p.stderr[-500:]}")
    return ws, hist, c, p


# ======================================================================================= gates
def test_E41_offline_precondition():
    """Beta R3 Q4 (LIVE) / L41: a full normal-entry genesis cycle runs P0.5 in WATCHER on the
    dataset-consuming Step 6 with real local verification (PASS on [localhost] only, local-only
    execution set), Chapter 13 and Step 6 are dispatched, and no remote transport happens (zero
    ssh/scp/rsync, zero non-loopback connects in any Python process). L29: the source checkout and
    /tmp/cluster_progress.json are unchanged."""
    case = H.WORK / "E41"
    g0, p0 = _git_state(), _progress_state()
    ws, hist = setup_ws(case)
    if mut("M_E41_NODES"):
        mp = ws / "loop_workspace.json"
        m = json.loads(mp.read_text())
        m["execution_set_nodes"] = None
        mp.write_text(json.dumps(m))
    p = run_loop(case, ws)
    check(p.returncode == 0, "E41", f"--loop rc={p.returncode}: {p.stderr[-600:]}")
    off = H.assert_offline("E41", case, ws, need_p05=True, dispatch="prediction_generator.py")
    check(H.starts(case, "chapter_13_orchestrator.py"), "E41", "Chapter 13 never started")
    check(_git_state() == g0, "E41", "the source checkout changed (L29)")
    check(_progress_state() == p0, "E41", "/tmp/cluster_progress.json changed (L29)")
    return off


def test_E41S_step1_manifest_declares_set():
    """[ITEM6 fix N-a] attack s26e P2: marker intact (local-only set), but the workspace's Step 1
    manifest stops declaring execution_set_nodes, so WATCHER would drop the set and resolve the full
    fleet (agents/watcher_agent.py _ensure_execution_set). The loop refuses
    STEP1_EXECUTION_SET_UNDECLARED, exit 2, before any child: no Chapter 13 process (not even the
    --help probe), no Step 6, zero shim calls, no cycle. Control: the same workspace with the key
    back runs a cycle (E41 covers the full offline check)."""
    case = H.WORK / "E41S"
    ws, hist = setup_ws(case)
    mp = ws / "agent_manifests" / "window_optimizer.json"
    good = mp.read_text()
    m = json.loads(good)
    check("execution_set_nodes" in m["default_params"], "SETUP", "the maker must declare the key")
    check(json.loads((ws / "loop_workspace.json").read_text()).get("execution_set_nodes"), "SETUP",
          "the marker must name the set")
    m["default_params"].pop("execution_set_nodes")
    mp.write_text(json.dumps(m))
    p = run_loop(case, ws)
    out = p.stdout + p.stderr
    check(p.returncode == 2 and "STEP1_EXECUTION_SET_UNDECLARED" in out, "E41S",
          f"rc={p.returncode} {out[-400:]}")
    check(not H.starts(case, "chapter_13_orchestrator.py") and not H.starts(case, "prediction_generator.py"),
          "E41S", "a child was started")
    check(not H.shim_calls(case) and not H.net_connects(case), "E41S", "remote transport attempted")
    check(not H.cycles(ws), "E41S", "a cycle was pinned")
    return {"rc": p.returncode}


def test_E42_genesis_seals():
    """Beta R3 Q2 (LIVE) / L42 / L06 / L18 / L19: on a fresh ledger the real Chapter 13 selects
    ERROR_MISSING for the primary arm with no ledger line; the loop admits exactly that absence
    (genesis), keeps the actual state verbatim, runs [6], and Step 6 seals one receipt-backed record
    for D+1 into the cycle's ledger carrying the pinned version. The grade call has --no-llm, the
    audit-only flags, the primary arm and the SNAPSHOT pointer; the grade runs before Step 6; the
    result the loop stored carries the selected grade and the grading identity."""
    case = H.WORK / "E42"
    ws, hist, c, p = genesis(case)
    check(state_of(c).startswith("COMPLETE"), "E42", f"genesis cycle not complete: {reason_of(c)}")
    ctx = c["context"]
    ds = ctx.get("dataset") or {}
    gc = cyc_file(c, "grade_call.json") or {}
    argv = json.dumps(gc)
    for tok in ("--no-llm", "--approval-requests", "audit_only", "--audit-request-path", "step6_k20"):
        check(tok in argv, "E42", f"grade call lacks {tok}")
    snap = str(find(ctx, "snapshot_pointer") or "")
    check("loop_snapshot_" in argv and "loop_snapshot_" in snap and
          H.marker(ws)["watched_pointer"] not in argv, "E42", "grade call not on the snapshot pointer (L19)")
    res = cyc_file(c, "c13_result.json") or {}
    g = find(res, "due_grade")
    check(isinstance(g, dict), "E42", "c13_result.json has no due_grade (R3 Q2 handoff)")
    check((g.get("state"), g.get("arm_id"), g.get("ledger_line")) == ("ERROR_MISSING", "step6_k20", None),
          "E42", f"genesis selection {g}")
    check(find(res, "grading_version_id") == ds.get("version_id"), "E42", "grading identity != pinned version")
    kept = json.dumps(c["cycle"])
    check("ERROR_MISSING" in kept, "E42", "cycle.json does not keep the actual due_grade state")
    s13 = H.graders(case)  # [ITEM6 sync] grade calls only
    s6 = H.starts(case, "prediction_generator.py")
    check(len(s13) == 1 and len(s6) == 1 and s13[0]["t"] < s6[0]["t"], "E42", "grade not before seal (L06)")
    recs = [r for r in ledger_records(ws) if r[1]]
    check(len(recs) == 1, "E42", f"ledger records {len(recs)}")
    ln, rec, raw = recs[0]
    latest = max(((r["date"], r["session"]) for r in hist[:N0]), key=lambda k: (k[0], k[1] != "midday"))
    tgt = H.next_key(latest)
    check(rec.get("arm_id") == "step6_k20" and (rec["target"]["date"], rec["target"]["session"]) == tgt,
          "E42", "sealed record arm/target")
    check(rec.get("dataset_sha256") == ds.get("sha256"), "E42", "seal does not carry the pinned sha (L14)")
    import hashlib
    rc = [x for x in receipts(ws) if x.get("ledger_line") == ln]
    check(len(rc) == 1 and rc[0].get("line_sha256") == hashlib.sha256(raw).hexdigest(), "E42", "no receipt")
    refs = json.dumps(find(c["cycle"], "seal_refs"))
    check(rec["record_sha256"] in refs and rc[0]["line_sha256"] in refs, "E42", "seal_refs lack receipt refs")
    check(not (ws / "predictions" / "sealed_pools.jsonl").exists(), "E42", "workspace predictions/ ledger used (L18)")
    return {"state": state_of(c), "due_grade": {k: g.get(k) for k in ("state", "arm_id", "ledger_line")}}


def test_E42B_no_checkpoint():
    """L42 (F3): a workspace without an imported training checkpoint is refused by preflight
    (NO_TRAINING_CHECKPOINT, exit 2) before anything is graded or sealed: no Chapter 13 process, no
    Step 6 process, no ledger line. A checkpoint whose scored file no longer matches is refused
    the same way."""
    case = H.WORK / "E42B"
    ws, _ = setup_ws(case, checkpoint=False)
    p = run_loop(case, ws)
    out = p.stdout + p.stderr
    check(p.returncode == 2 and "NO_TRAINING_CHECKPOINT" in out, "E42B", f"rc={p.returncode} {out[-300:]}")
    check(not H.starts(case, "chapter_13_orchestrator.py") and not H.starts(case, "prediction_generator.py"),
          "E42B", "something was dispatched")
    check(not H.ledger_lines(ws).strip() and not (ws / "loop_ledger" / "pool_grades.jsonl").exists(),
          "E42B", "ledger or grades written")
    case2 = H.WORK / "E42B_tamper"
    ws2, _ = setup_ws(case2)
    ck = json.loads((ws2 / "loop_runs" / "training_checkpoint.json").read_text())
    with open(ck["scored"]["path"], "ab") as f:
        f.write(b" ")
    p2 = run_loop(case2, ws2)
    check(p2.returncode == 2 and not H.starts(case2, "chapter_13_orchestrator.py"), "E42B",
          f"tampered checkpoint not refused before grading: rc={p2.returncode}")
    return {"rc": p.returncode}


def test_E25_two_cycles_counted_audit_only():
    """L25 / L08 / L15 / L33 / Beta R3 Q2 + Q3 (LIVE): cycle 1 (genesis) seals D+1; the fixture
    publishes D+1 with an outcome OUTSIDE that sealed pool (K1 known line first, then the
    publication), so cycle 2's grade is a counted miss of the record cycle 1 sealed. Chapter 13
    fires its retrain trigger; under audit-only the request is written to the cycle's audit file
    with status audit_only and no pending_approval.json is EVER opened for write anywhere (write-
    boundary events in every process). The loop decides [6] only, seals D+2 on the new version and
    completes. Every leg keeps the offline precondition."""
    case = H.WORK / "E25"
    ws, hist, c1, p1 = genesis(case)
    check(state_of(c1).startswith("COMPLETE"), "E25", f"cycle 1: {reason_of(c1)}")
    recs = [r for r in ledger_records(ws) if r[1]]
    ln1, rec1, _ = recs[0]
    pool = set(v for v in rec1["pool"] if isinstance(v, int))
    outside = next(v for v in range(1000) if v not in pool)
    tgt = (rec1["target"]["date"], rec1["target"]["session"])
    rows2 = hist[:N0] + [{"date": tgt[0], "session": tgt[1], "draw": outside}]
    H.publish(case, ws, rows2, known_log=ws / "loop_ledger" / "outcome_known.jsonl")
    p2 = run_loop(case, ws)
    c2 = last_cycle(ws)
    check(c2 is not None and c2["dir"] != c1["dir"], "E25", f"no second cycle: rc={p2.returncode} {p2.stderr[-400:]}")
    check(state_of(c2).startswith("COMPLETE"), "E25", f"cycle 2: {reason_of(c2)}")
    res = cyc_file(c2, "c13_result.json") or {}
    g = find(res, "due_grade") or {}
    want = {"state": "GRADED_MISS", "arm_id": "step6_k20", "ledger_line": ln1,
            "record_sha256": rec1["record_sha256"], "newly_written": True}
    check({k: g.get(k) for k in want} == want, "E25", f"cycle 2 selected grade {g}")
    outcome = find(res, "outcome")
    check(outcome in ("pending_approval", "escalated"), "E25", f"trigger did not fire: outcome {outcome}")
    pw = H.pending_writes(case)
    check(not pw, "E25", f"pending_approval.json opened for write: {pw[:3]}")
    check(not list(ws.rglob("pending_approval.json")), "E25", "pending_approval.json exists in the workspace")
    audit = c2["dir"] / "c13_request_audit_only.json"
    check(audit.is_file() and json.loads(audit.read_text()).get("status") == "audit_only", "E25",
          "audit-only request not in the cycle dir")
    dec = cyc_file(c2, "decision.json") or {}
    check(dec.get("steps") == [6] and not dec.get("needs_approval"), "E25", f"decision {dec}")
    recs2 = [r for r in ledger_records(ws) if r[1]]
    check(len(recs2) == 2 and recs2[1][1]["dataset_sha256"] == c2["context"]["dataset"]["sha256"], "E25",
          "cycle 2 seal missing or on another version")
    H.assert_offline("E25", case, ws, need_p05=True, dispatch="prediction_generator.py")
    return {"cycle2": state_of(c2), "outcome": outcome, "audit": True}


def test_E45P_release_order_progression():
    """[ITEM6 fix s27a] Beta X-ITEM6 R1 Finding 2 (LIVE). From ONE canonical synthetic source file
    (per date evening before midday), the REAL publisher (no K1 from this test: the publisher's own
    intake writes it) publishes a version ending at an evening, then each draw in release order:
    next midday, same-day evening, next midday. After each, the real loop (normal entry) pins it
    (no STOPPED version_gap: coverage), the real sealed grader grades the seal the previous cycle
    made (receipt-backed, prior seal) and Chapter 13 hands over that grade as the cycle's due grade
    (GRADED_HIT or GRADED_MISS by membership, step6_k20, its ledger line and record digest, newly
    written; never ERROR_SEAL_UNPROVEN), and the loop seals the next draw on the new version."""
    case = H.WORK / "E45P"
    H.need_flags(*LOOP_FLAGS)
    ws = H.make_ws(case)
    fx = H.step6_fixture()
    p = H.import_checkpoint(case, ws, fx)
    check(p.returncode == 0, "SETUP", f"import: {p.stderr[-300:]}")
    H.seed_step_outputs(ws, fx)
    (ws / "loop_ledger").mkdir(exist_ok=True)
    real = H.synthetic_history(N0 + 3)                    # real-time order; N0 even: ends at an evening
    src = case / "canonical_source.json"
    src.write_text(json.dumps(H.canonical(real)))
    check(real[N0 - 1]["session"] == "evening", "SETUP", "fixture: the first version must end at an evening")
    v = H.publish(case, ws, history=src, upto=N0)     # the pointer's bounds are W06's; here the loop judges
    p = run_loop(case, ws)
    c = last_cycle(ws)
    check(c is not None and state_of(c).startswith("COMPLETE"), "E45P",
          f"genesis: rc={p.returncode} {reason_of(c) if c else p.stderr[-400:]}")
    seen = []
    for i in (1, 2, 3):
        recs = [r for r in ledger_records(ws) if r[1]]
        check(len(recs) == i, "E45P", f"step {i}: {len(recs)} seal records")
        ln, rec, _ = recs[-1]
        want = (real[N0 - 1 + i]["date"], real[N0 - 1 + i]["session"])
        check((rec["target"]["date"], rec["target"]["session"]) == want, "E45P",
              f"step {i}: sealed target {rec['target']} is not the draw released next {want}")
        check(any(x.get("ledger_line") == ln for x in receipts(ws)), "E45P",
              f"step {i}: the prior seal (line {ln}) has no receipt")
        v = H.publish(case, ws, history=src, upto=N0 + i)
        p = run_loop(case, ws)
        # a pin refusal (version_gap, lineage) writes a cycle with no context.json: read every cycle.json
        stops = [json.loads(x.read_text()) for x in sorted((ws / "loop_runs").glob("cyc_*/cycle.json"))]
        stops = [(y.get("state"), y.get("reason")) for y in stops if str(y.get("state")).startswith("STOPPED")]
        check(not stops, "E45P", f"step {i} ({want[1]}): coverage lost, pin stopped {stops} "
              f"(published last_draw {v['last_draw']})")
        c2 = last_cycle(ws)
        check(c2 is not None and c2["dir"] != c["dir"], "E45P", f"step {i}: no new cycle rc={p.returncode}")
        c = c2
        check("version_gap" not in reason_of(c) and state_of(c).startswith("COMPLETE"), "E45P",
              f"step {i} ({want[1]}): pin/cycle {reason_of(c)} last_draw {v['last_draw']}")
        g = find(cyc_file(c, "c13_result.json") or {}, "due_grade") or {}
        pool = set(x for x in rec["pool"] if isinstance(x, int))
        exp_state = "GRADED_HIT" if real[N0 - 1 + i]["draw"] in pool else "GRADED_MISS"
        want_g = {"state": exp_state, "arm_id": "step6_k20", "ledger_line": ln,
                  "record_sha256": rec["record_sha256"], "newly_written": True}
        check({k: g.get(k) for k in want_g} == want_g, "E45P",
              f"step {i} ({want[1]}): due grade state={g.get('state')} line={g.get('ledger_line')} "
              f"(want line {ln}) reason={str(g.get('reason') or g.get('detail'))[:200]}")
        seen.append(want[1])
    recs = [r for r in ledger_records(ws) if r[1]]
    check(len(recs) == 4 and recs[-1][1]["dataset_sha256"] == c["context"]["dataset"]["sha256"], "E45P",
          "last seal missing or on another version")
    check(seen == ["midday", "evening", "midday"], "E45P", f"progression {seen}")
    return {"graded": seen}


def test_E43G_grader_outlives_parent():
    """Beta R3 Q1 (LIVE): the Chapter 13 grade child of cycle 2 is held alive; the loop process is
    killed with SIGKILL. While the grade child lives, a fresh --loop exits 2 (CHILD_STILL_RUNNING
    or CHILD_UNKNOWN), starts no second grader and changes no record. After the child exits, the
    next start follows §3.7d: if a grade line for the expected seal exists, STOPPED
    grade_without_decision and Chapter 13 is not run again; at no time are two grade children of
    the cycle alive together."""
    case = H.WORK / "E43G"
    ws, hist, c1, _ = genesis(case)
    rec1 = [r for r in ledger_records(ws) if r[1]][0][1]
    tgt = (rec1["target"]["date"], rec1["target"]["session"])
    H.publish(case, ws, hist[:N0] + [{"date": tgt[0], "session": tgt[1], "draw": 1}],
              known_log=ws / "loop_ledger" / "outcome_known.jsonl")
    hold = {"LOOPTEST_HOLD_C13_S": "40", "LOOPTEST_HOLD_ONCE": "c13_hold.flag"}
    proc = H.spawn(H.loop_cmd(ws), ws, H.case_env(case, hold), case / "loop_a.log")
    try:
        ok = H.wait_for(lambda: any(e["ev"] == "hold" for e in H.obs_events(case)), 300)
        check(ok, "E43G", "grade child never reached its hold")
        held = [e for e in H.obs_events(case) if e["ev"] == "hold"][-1]["pid"]
        os.kill(proc.pid, signal.SIGKILL)                       # the parent only, not its group
        H.wait_for(lambda: not H.pid_alive(proc.pid), 30)
        check(H.pid_alive(held), "E43G", "grade child died with its parent (fixture invalid)")
        if mut("M_E43G_JOURNAL"):                              # a loop that never journaled the grader
            for cj in ws.glob("loop_runs/*/children.jsonl"):
                lines = cj.read_text().splitlines()
                keep = [x for x in lines if "chapter_13" not in x and "grade" not in x]
                cj.write_text("".join(x + "\n" for x in keep))
        d0 = H.tree_digest(ws / "loop_runs", skip=("refusal",))
        n13 = len(H.graders(case))  # [ITEM6 sync] grade calls only
        p = run_loop(case, ws, timeout=300)
        out = p.stdout + p.stderr
        check(H.pid_alive(held), "E43G", "grade child gone before the check (hold too short)")
        check(len(H.graders(case)) == n13, "E43G",
              "a second grader started while the first was alive")
        check(p.returncode == 2 and ("CHILD_STILL_RUNNING" in out or "CHILD_UNKNOWN" in out), "E43G",
              f"restart not refused: rc={p.returncode} {out[-300:]}")
        check(H.tree_digest(ws / "loop_runs", skip=("refusal",)) == d0, "E43G", "a record changed")
        H.wait_for(lambda: not H.pid_alive(held), 200)
        t_dead = time.time()
        check(not H.pid_alive(held), "E43G", "grade child did not finish")
        p3 = run_loop(case, ws, timeout=900)
        c = last_cycle(ws)
        later = [e for e in H.graders(case) if e["t"] > t_dead - 0.5]  # [ITEM6 sync] grade calls only
        grades = (ws / "loop_ledger" / "pool_grades.jsonl")
        gl = [json.loads(x) for x in grades.read_text().splitlines()] if grades.is_file() else []
        graded = any(x.get("record_sha256") == rec1["record_sha256"] for x in gl)
        # [ITEM6 sync] plan v4 §3.7d (PLAN_ITEM6_v4_20261130.md:468-471): the held grader ran on after its
        # parent died. If it also wrote its c13_result.json, the restart recomputes the decision from that
        # file and Chapter 13 is NOT re-run (L45 a); only a durable grade with no result file is the
        # STOPPED grade_without_decision row (that row is also lane A's G04).
        res_file = c["dir"] / "c13_result.json"
        if graded and res_file.is_file():
            import hashlib
            dec = cyc_file(c, "decision.json") or {}
            check(state_of(c).startswith("COMPLETE") and not later, "E43G",
                  f"result present, decision not recomputed: {reason_of(c)}; reruns={len(later)}")
            check(dec.get("c13_result_sha256") == hashlib.sha256(res_file.read_bytes()).hexdigest(), "E43G",
                  "decision not made from the surviving grader's result file")
        elif graded:
            check("grade_without_decision" in reason_of(c) and not later, "E43G",
                  f"durable grade without decision not stopped: {reason_of(c)}; reruns={len(later)}")
        return {"refused_rc": p.returncode, "grade_durable": graded, "after": reason_of(c), "rc3": p3.returncode}
    finally:
        H.kill_tree_wait([proc.pid])


def test_E44_one_claim_per_workspace():
    """Beta R3 Q1 (LIVE) / L44: while one --loop holds the workspace (its grade child held), a
    second --loop on the same workspace with a DIFFERENT --loop-runs-dir exits 2 and writes
    nothing: no second Chapter 13 start, no cycle in its runs dir."""
    case = H.WORK / "E44"
    ws, _ = setup_ws(case)
    hold = {"LOOPTEST_HOLD_C13_S": "45", "LOOPTEST_HOLD_ONCE": "c13_hold.flag"}
    proc = H.spawn(H.loop_cmd(ws), ws, H.case_env(case, hold), case / "loop_a.log")
    try:
        check(H.wait_for(lambda: any(e["ev"] == "hold" for e in H.obs_events(case)), 300), "E44",
              "first loop never reached its grade")
        other = ws / "loop_runs_B"
        p = H.run(H.loop_cmd(ws, runs_dir=other), ws, H.case_env(case), timeout=240)
        check(p.returncode == 2, "E44", f"second loop not refused: rc={p.returncode} {(p.stdout + p.stderr)[-300:]}")
        # [ITEM6 sync] lane A takes the claim before any other check (watcher_loop.py LoopRunner.start), so
        # the refusal must be the claim's, not the runs-dir rule's; and the same leg with the canonical
        # runs dir (only the claim can refuse it before liveness) must also say WORKSPACE_BUSY
        check("WORKSPACE_BUSY" in (p.stdout + p.stderr), "E44", "refusal is not the workspace claim")
        p2 = H.run(H.loop_cmd(ws), ws, H.case_env(case), timeout=240)
        check(p2.returncode == 2 and "WORKSPACE_BUSY" in (p2.stdout + p2.stderr), "E44",
              f"same-runs-dir loop not refused by the claim: rc={p2.returncode} {(p2.stdout + p2.stderr)[-300:]}")
        check(len(H.graders(case)) == 1, "E44", "second grader started")  # [ITEM6 sync] grade calls only
        check(not H.cycles(ws, other), "E44", "second loop wrote a cycle")
        return {"rc": p.returncode, "rc_same_dir": p2.returncode}
    finally:
        H.kill_tree_wait([proc.pid])


def _cut_case(case, how):
    ws, hist, c1, _ = genesis(case)
    check(state_of(c1).startswith("COMPLETE"), "E31", f"genesis: {reason_of(c1)}")
    led = ws / "loop_ledger" / "sealed_pools.jsonl"
    raw = led.read_bytes()
    check(raw.endswith(b"\n") and raw.count(b"\n") == 1, "E31", "fixture expects one sealed row")
    led.write_bytes(raw[:-1] if how == "before_newline" else raw[: len(raw) // 2])
    rp = ws / "loop_ledger" / "sealed_pools.receipts.jsonl"
    if rp.exists():
        rp.unlink()
    (c1["dir"] / "cycle.json").unlink()
    cut = led.read_bytes()
    n6 = len(H.starts(case, "prediction_generator.py"))
    p = run_loop(case, ws)
    c = [x for x in H.cycles(ws) if x["dir"] == c1["dir"]][0]
    check("partial" in reason_of(c).lower(), "E31", f"{how}: not STOPPED partial_seal: {reason_of(c)} rc={p.returncode}")
    check(led.read_bytes() == cut and len(H.starts(case, "prediction_generator.py")) == n6, "E31",
          f"{how}: sealed again after a cut inside the first row")
    return reason_of(c)


def test_E31_cut_inside_first_seal_row():
    """Beta R3 finding 2 / L31 (g, h): the first seal row of a cycle is cut (a) after its JSON,
    before the final newline (read_ledger: OPEN_TAIL, no parsed record) and (b) in the middle; its
    receipt and the terminal cycle.json are gone. A restart must not classify this as UNSEALED and
    seal again (the old row would close into a receipt-less first slot): it stops partial_seal and
    leaves the ledger bytes as they were."""
    a = _cut_case(H.WORK / "E31a", "before_newline")
    b = _cut_case(H.WORK / "E31b", "mid_row")
    return {"before_newline": a, "mid_row": b}


def test_E20A_stale_request_refused():
    """L20a / owner fallback rule: a pending_approval.json with status pending in the workspace at
    start: the loop refuses (exit 2), prints it, and writes nothing: no cycle, no Chapter 13."""
    case = H.WORK / "E20A"
    ws, _ = setup_ws(case)
    (ws / "pending_approval.json").write_text(json.dumps({"request_id": "stale", "status": "pending",
                                                          "steps_to_run": [3, 5, 6]}))
    p = run_loop(case, ws, timeout=300)
    check(p.returncode == 2, "E20A", f"rc={p.returncode} {(p.stdout + p.stderr)[-300:]}")
    check(not H.cycles(ws) and not H.starts(case, "chapter_13_orchestrator.py"), "E20A", "something ran")
    return {"rc": p.returncode}


def _regime_flags():
    h = H.wa_help()
    need = ("--regime-step0", "--loop-replay-approval-fixture", "--approve-loop")
    miss = [f for f in need if f not in h]
    if miss:
        raise H.NotBuilt(f"regime plumbing not built ({miss}); owner 2026-11-30: regime route waits for item 7")


def _regime_cycle(case, ws, steps, *, step0, env_extra=None, open_search=None):
    """Fixture request (test hook, replay only) -> WAITING_APPROVAL -> --approve-loop (test hook)."""
    fx = case / "regime_fixture.json"
    fx.write_text(json.dumps({"steps": steps}))
    extra = ["--loop-replay-approval-fixture", str(fx), "--regime-step0", "on" if step0 else "off"]
    p = run_loop(case, ws, extra=extra, env_extra=env_extra)
    c = last_cycle(ws)
    pend = cyc_file(c, "pending.json") if c else None
    check(pend is not None, "E09", f"no bound pending.json: rc={p.returncode} {p.stderr[-300:]}")
    if open_search:
        open_search()
    cmd = [H.PY, str(ws / H.WA), "--approve-loop", c["context"]["cycle_id"], "--request-id", pend["request_id"],
           "--loop-runs-dir", str(ws / "loop_runs")]
    pa = H.run(cmd, ws, H.case_env(case, env_extra), timeout=1500)
    return last_cycle(ws), pa


def _open_search_on(case, ws, version_file_ptr):
    """Open a Step 1 search with the existing CLI on the version a pointer names (the pinned or the
    previous one): the pointer and its version file are placed at the clone root for this call."""
    import shutil
    ptr = json.loads(Path(version_file_ptr).read_text())
    shutil.copy(version_file_ptr, ws / "daily3_current.json")
    shutil.copy(Path(version_file_ptr).parent / ptr["filename"], ws / ptr["filename"])
    p = H.run([H.PY, str(ws / H.WA), "--step1-search-open", "--search-range-start", "0",
               "--search-range-end", "1000000", "--search-reason", "lane D L09 fixture"], ws, H.case_env(case))
    check(p.returncode == 0, "E09", f"search open: {(p.stdout + p.stderr)[-300:]}")
    return next((x.split()[1] for x in p.stdout.splitlines() if x.startswith("STEP1_SEARCH_")), None)


def _printed(text):
    """The command lines the loop printed, whole."""
    return [ln for ln in text.splitlines() if "agents/watcher_agent.py" in ln]


def _want_printed(cycle_id, request_id):
    return [f"PYTHONPATH=. {shlex.quote(str(H.PY))} agents/watcher_agent.py --{a}-loop {cycle_id} "
            f"--request-id {request_id}" for a in ("reject", "approve")]


def _paste(ws, line):
    """Run one printed line as copied into a clean shell in the workspace. A real workspace is a
    whole code tree; this made-up one borrows the code (no data file) for the length of the call."""
    links = [ws / e.name for e in H.CODE.iterdir() if not (ws / e.name).exists()
             and (e.suffix == ".py" or (e.is_dir() and any(e.glob("*.py"))))]
    for ln in links:
        ln.symlink_to(H.CODE / ln.name)
    try:
        return subprocess.run(["bash", "--noprofile", "--norc", "-c", line], cwd=ws, text=True,
                              capture_output=True, timeout=120,
                              env={"HOME": str(ws), "PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "",
                                   "PYTHONDONTWRITEBYTECODE": "1"})
    finally:
        for ln in links:
            ln.unlink()


def test_E09_counted_regime_review():
    """Real CLI and Chapter 13 cover regime proposal, G4/G5, B1, B2, switch off, and stale handoff."""
    case = H.WORK / "E09"
    ws = case / "ws"
    case_env = H.case_env(case, {
        "PYTHONPATH": os.pathsep.join(map(str, (H.OBSERVER, H.CODE, H.CODE / "tests"))),
        "WL_SELFTEST_DIR": str(case)})
    boot = """
import inspect
import os
from pathlib import Path
from agents import watcher_loop as W
from test_watcher_loop_lane_a import FakeWatcher, make_ws, publish_next
f = make_ws("ws", n_rows=60)
root = f["root"]
for name in ("chapter_13_orchestrator.py", "watcher_policies.json", "distributed_config.json"):
    (root / name).write_bytes((Path.cwd() / name).read_bytes())
os.chdir(root)
watcher = FakeWatcher(root)
inspect.signature(watcher.run_step).bind(6, {}, _loop=None)
loop = W.LoopRunner(watcher, W.load_workspace(), primary_k=20)
assert loop.run() == 0
publish_next(f)
"""
    first = H.run([H.PY, "-c", boot], H.CODE, case_env)
    c1 = last_cycle(ws)
    check(first.returncode == 0 and c1 and state_of(c1) == "COMPLETE", "E09",
          f"synthetic genesis failed: {first.returncode} {first.stderr[-500:]}")
    marker = H.marker(ws)
    led = Path(marker["stream"]["ledger_dir"]) / "sealed_pools.jsonl"
    rec1, = [json.loads(line) for line in led.read_text().splitlines()]
    ln1 = 1
    cli = """
import inspect, os
from pathlib import Path
from agents import watcher_agent as W
def step_stub(self, step, params, _loop=None):
    if step == 6 and os.environ.get("E09_ALLOW_STEP6") == "1":
        from test_watcher_loop_lane_a import FakeWatcher
        return FakeWatcher(Path.cwd()).run_step(step, params, _loop=_loop)
    with open("unexpected_steps.jsonl", "a") as out:
        out.write(f"{step}\\n")
    return {"success": False, "return_code": 71}
inspect.signature(W.WatcherAgent.run_step).bind(None, 6, {}, _loop=None)
W.WatcherAgent.run_step = step_stub
W.main()
"""
    cmd = [H.PY, "-c", cli]
    policy_file = ws / "watcher_policies.json"
    policies = json.loads(policy_file.read_text())
    policies["regime_shift_triggers"].update(window_decay_threshold=-1, survivor_churn_threshold=-1)
    policies["loop_regime_search"] = {"mode": "replay"}
    policy_file.write_text(json.dumps(policies))
    p = H.run(cmd + ["--loop", "--loop-primary-k", "20", "--loop-histories", "pinned"],
              ws, case_env)
    c = last_cycle(ws)
    res = cyc_file(c, "c13_result.json") or {}
    trigger = res["result"]["steps"]["triggers"]
    grade = res["sealed"]["due_grade"]
    check(trigger["trigger_type"] == "regime_shift" and trigger["action"] == "full_pipeline"
          and grade["newly_written"] is True and grade["ledger_line"] == ln1
          and grade["record_sha256"] == rec1["record_sha256"], "E09",
          "the production grader did not produce a newly counted primary regime")
    dec = cyc_file(c, "decision.json") or {}
    pend = cyc_file(c, "pending.json") or {}
    req1 = pend["request_id"]
    check(p.returncode == 0 and dec.get("steps") == [1, 2, 3, 4, 5, 6]
          and pend.get("origin") == "chapter13_regime"
          and _printed(p.stdout) == _want_printed(c["dir"].name, req1), "E09",
          f"regime did not reach review with G4 hint: {p.returncode}, steps {dec.get('steps')}")
    audit_path = c["dir"] / "c13_request_audit_only.json"
    check(dec["audit_request_ref"]["sha256"] == H.sha256_file(audit_path), "E09",
          "decision lost its audit digest")
    pending_path = c["dir"] / "pending.json"
    result_path = c["dir"] / "c13_result.json"
    result_bytes = result_path.read_bytes()
    pending_path.unlink()
    resumed = H.run(cmd + ["--loop", "--loop-primary-k", "20"], ws, case_env)
    pending = json.loads(pending_path.read_text())
    check(resumed.returncode == 0 and pending["decision_sha256"] == pend["decision_sha256"]
          and pending["request_id"] == req1 and result_path.read_bytes() == result_bytes,
          "E09", "resuming after decision did not recreate the same pending request")
    waiting = H.run(cmd + ["--loop", "--loop-primary-k", "20"], ws, case_env)
    check(waiting.returncode == 2 and "WAITING_APPROVAL" in waiting.stdout
          and _printed(waiting.stdout) == _want_printed(c["dir"].name, req1),
          "E09", "waiting refusal lacked G4 hint")
    approve = cmd + ["--approve-loop", c["dir"].name, "--request-id", req1]
    approved = H.run(approve, ws, case_env)
    check(approved.returncode == 2 and "REGIME_DISPATCH_UNAVAILABLE" in approved.stdout
          and _printed(approved.stdout) == _want_printed(c["dir"].name, req1), "E09",
          "approval did not stop on clean ws with G4 command hint")
    for field, value, code in (("newly_written", False, "grade_not_counted"),
                               ("arm_id", "other_arm", "identity_mismatch"),
                               ("state", "ABSTAINED", "grade_not_counted")):
        old_grade = json.loads(result_bytes)
        old_grade["sealed"]["due_grade"][field] = value
        old_grade.pop("payload_sha256")
        payload = json.dumps(old_grade, sort_keys=True, separators=(",", ":"), default=str)
        old_grade["payload_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        result_path.write_text(json.dumps(old_grade))
        refused = H.run(approve, ws, case_env)
        check(refused.returncode == 2 and code in refused.stdout, "E09",
              f"altered grade {field} did not reach {code}")
    result_path.write_bytes(result_bytes)
    audit_bytes = audit_path.read_bytes()
    audit_path.write_bytes(audit_bytes + b"\n")
    refused = H.run(approve, ws, case_env)
    check(refused.returncode == 2 and "REGIME_AUDIT_UNBOUND" in refused.stdout, "E09",
          "an audit edit was not detected on approval")
    check(len(led.read_text().splitlines()) == 1
          and not (ws / "unexpected_steps.jsonl").exists()
          and cyc_file(c, "approval.json") is None, "E09", "review dispatched work")
    audit_path.write_bytes(audit_bytes)

    # B1: switch off while waiting -> approve refused, reject succeeds, --loop seals [6]
    policies["loop_regime_search"] = {"mode": "off"}
    policy_file.write_text(json.dumps(policies))
    revoked = H.run(approve, ws, case_env)
    check(revoked.returncode == 2 and "REGIME_POLICY_CHANGED" in revoked.stdout, "E09",
          "switched-off approval was not refused")
    rejected = _paste(ws, _printed(p.stdout)[0])
    check(rejected.returncode == 0 and (cyc_file(c, "approval.json") or {}).get("state") == "REJECTED",
          "E09", f"the printed rejection under mode=off failed: {rejected.stderr[-300:]}")
    env_s6 = dict(case_env, E09_ALLOW_STEP6="1")
    sealed_rej = H.run(cmd + ["--loop", "--loop-primary-k", "20"], ws, env_s6)
    c_rej = last_cycle(ws)
    check(sealed_rej.returncode == 0 and c_rej and state_of(c_rej) == "COMPLETE"
          and (cyc_file(c_rej, "cycle.json") or {}).get("approval") == "REJECTED"
          and len(led.read_text().splitlines()) == 2,
          "E09", "B1 Step 6 after reject under mode=off did not seal COMPLETE")

    # G5 + stale: next regime proposal links previous_rejected, then becomes APPROVAL_STALE
    def _pub(n_cur):
        src = (f"from pathlib import Path\n"
               f"from test_watcher_loop_lane_a import make_rows, publish_next\n"
               f"root = Path.cwd()\n"
               f"publish_next({{'pub': root / 'pub', 'led': root / 'ledger', "
               f"'rows': make_rows(70), 'n': {n_cur}}})\n")
        assert H.run([H.PY, "-c", src], ws, case_env).returncode == 0

    _pub(61)
    policies["loop_regime_search"] = {"mode": "replay"}
    policy_file.write_text(json.dumps(policies))
    p2 = H.run(cmd + ["--loop", "--loop-primary-k", "20", "--loop-histories", "pinned"],
               ws, case_env)
    c2 = last_cycle(ws)
    d2 = cyc_file(c2, "decision.json") or {}
    p2_rec = cyc_file(c2, "pending.json") or {}
    want_prev = {"cycle_id": c["dir"].name, "request_id": req1}
    check(p2.returncode == 0 and d2.get("regime_search", {}).get("previous_rejected") == want_prev
          and p2_rec.get("previous_rejected") == want_prev
          and f"replaces rejected {c['dir'].name} {req1}" in p2.stdout,
          "E09", "G5 previous_rejected link missing")
    _pub(62)
    stale = _paste(ws, _printed(p2.stdout)[1])
    disposition = cyc_file(c2, "approval.json") or {}
    check(stale.returncode == 0 and disposition.get("state") == "APPROVAL_STALE"
          and len(led.read_text().splitlines()) == 2 and not (ws / "unexpected_steps.jsonl").exists(),
          "E09", "approval after publication movement did not take the stale handoff")

    # The stale handoff leaves the new draw unread. Nothing was sealed for it, so that day has no
    # counted grade and no regime: it runs [6] before the next draw is published
    mid = H.run(cmd + ["--loop", "--loop-primary-k", "20"], ws, env_s6)
    check(mid.returncode == 0 and state_of(last_cycle(ws)) == "COMPLETE"
          and len(led.read_text().splitlines()) == 3, "E09", f"day after stale: {mid.stdout[-300:]}")

    # B2: regime day with histories=step1 prints start notice, records reason, seals [6]
    _pub(63)
    p_b2 = H.run(cmd + ["--loop", "--loop-primary-k", "20"], ws, env_s6)
    c_b2 = last_cycle(ws)
    d_b2 = cyc_file(c_b2, "decision.json") or {}
    check(p_b2.returncode == 0 and c_b2 and state_of(c_b2) == "COMPLETE"
          and d_b2.get("regime_not_proposed", {}).get("reason") == "REGIME_HISTORIES_REQUIRED"
          and "[LOOP] loop_regime_search: --loop-histories pinned is missing" in p_b2.stdout
          and "REGIME_NOT_PROPOSED REGIME_HISTORIES_REQUIRED" in p_b2.stdout
          and len(led.read_text().splitlines()) == 4,
          "E09", f"B2 step1 fallback failed: {p_b2.returncode} {p_b2.stdout[-300:]}")

    # Switch-off regime day seals routine [6]
    _pub(64)
    policies["loop_regime_search"] = {"mode": "off"}
    policy_file.write_text(json.dumps(policies))
    p_off = H.run(cmd + ["--loop", "--loop-primary-k", "20", "--loop-histories", "pinned"],
                  ws, env_s6)
    c_off = last_cycle(ws)
    check(p_off.returncode == 0 and c_off and state_of(c_off) == "COMPLETE"
          and (cyc_file(c_off, "decision.json") or {}).get("origin") == "routine"
          and len(led.read_text().splitlines()) == 5,
          "E09", "switch-off regime day did not run routine [6]")

    H.assert_offline("E09", case, ws, need_p05=False)
    calls = [e["argv"][:2] for e in H.obs_events(case) if e.get("ev") == "popen"]
    check(len(H.graders(case)) == 6 and not (ws / "unexpected_steps.jsonl").exists() and all(
        argv in ([H.PY, "chapter_13_orchestrator.py"], ["git", "rev-parse"], ["sleep", "0"])
        for argv in calls), "E09", "replay launched an unexpected subprocess or regraded")
    return {"grade": grade["state"], "origin": pend["origin"]}


def test_E28_step0_dispatch_and_handoff():
    """L28 (claim narrowed: dispatch and handoff, not recomputation): a FRESH same-identity
    trse_context.json is present; with --regime-step0 on the Step 0 stub is dispatched anyway
    (forced, not skipped as fresh), writes a refreshed context, and the Step 1 child (stub) starts
    with that refreshed context in its cwd, the search id from the real selector in its argv, and
    effective bounds in its argv. Offline precondition holds."""
    _regime_flags()
    case = H.WORK / "E28"
    ws, hist = setup_ws(case)
    H.install_stubs(ws, [0, 1, 2, 3, 4, 5])
    src = ("import sys, json; sys.path.insert(0, sys.argv[1]); import trse_context_io as t; "
           "from miner import dataset_authority as da; ptr=sys.argv[2]; "
           "fz=da.resolve_pointer(ptr); ident=t.frozen_dataset_identity(fz); "
           "print(json.dumps({'context_identity': t.build_context_identity(ident, 3, 8, 'stub', '2026-11-30T00:00:00Z')}))")
    p = H.run([H.PY, "-c", src, str(ws), str(ws / "loop_pub" / "daily3_current.json")], ws, H.case_env(case))
    check(p.returncode == 0, "E28", f"fresh context fixture: {p.stderr[-300:]}")
    fresh = json.loads(p.stdout.strip().splitlines()[-1])
    (ws / "trse_context.json").write_text(json.dumps(fresh))
    refreshed = dict(fresh, lane_d_refreshed=True)
    rp = case / "refreshed_context.json"
    rp.write_text(json.dumps(refreshed))
    want_sha = H.sha256_file(rp)
    c, pa = _regime_cycle(case, ws, [0, 1, 2, 3, 4, 5, 6], step0=True,
                          env_extra={"LOOPTEST_STUB_STEP0_SRC": str(rp)},
                          open_search=lambda: _open_search_on(case, ws, Path(find(last_cycle(ws)["context"],
                                                                                     "snapshot_pointer"))))
    calls = [x for x in H.stub_calls(ws) if x["ev"] == "start"]
    s0 = [x for x in calls if x["step"] == 0]
    s1 = [x for x in calls if x["step"] == 1]
    check(s0, "E28", "Step 0 stub not dispatched although a fresh context existed (not forced)")
    check(s1 and s1[0]["trse_context_sha256"] == want_sha, "E28", "Step 1 did not get the refreshed context")
    a1 = " ".join(s1[0]["argv"])
    check("--step1-search-id" in a1 or "search" in a1, "E28", "Step 1 argv lacks the search id")
    check(any(b in a1 for b in ("--window-min", "--window-max", "--bounds", "--window-size")), "E28",
          "Step 1 argv lacks effective bounds")
    H.assert_offline("E28", case, ws, need_p05=True)
    return {"step0": len(s0), "step1": len(s1)}


GATES = {
    "E41": (test_E41_offline_precondition, "lane A (--loop) + manifest key execution_set_nodes (lane E/owner)"),
    "E41S": (test_E41S_step1_manifest_declares_set, "item 6 fix N-a (attack s26e P2)"),
    "E42": (test_E42_genesis_seals, "lanes A + G (audit flags) + E (Step 6 manifest keys)"),
    "E42B": (test_E42B_no_checkpoint, "lane A"),
    "E25": (test_E25_two_cycles_counted_audit_only, "lanes A + G + E"),
    "E45P": (test_E45P_release_order_progression, "item 6 fix s27a (Beta X-ITEM6 R1 Finding 2)"),
    "E43G": (test_E43G_grader_outlives_parent, "lane A (grade child journal, §3.7b extended)"),
    "E44": (test_E44_one_claim_per_workspace, "lane A (§3.7a)"),
    "E31": (test_E31_cut_inside_first_seal_row, "lane A (§3.7c open tail)"),
    "E20A": (test_E20A_stale_request_refused, "lane A"),
    "E09": (test_E09_counted_regime_review, "item 27 replay review"),
    "E28": (test_E28_step0_dispatch_and_handoff, "NOT_BUILT until the regime route (item 7)"),
}

MUTANTS = {
    "M_E41_NODES": ("IN", "E41", "the workspace declares no execution set (loop resolves the full fleet)"),
    "M_E41S_NOCHECK": ("WRAP", "E41S", "[ITEM6 fix N-a] the loop does not check the Step 1 manifest declaration"),
    "M_E42_JUNK": ("IN", "E42", "a stray non-seal line in the fresh ledger: genesis must not be admitted"),
    "M_Q3_PENDING": ("WRAP", "E25", "request_approval writes pending_approval.json despite audit-only"),
    "M_PUB_ORDER": ("SRC", "E45P", "[s27a] publisher takes the prefix in file order (old)"),
    "M_PUB_LASTROW": ("SRC", "E45P", "[s27a] publisher's last_draw is the last stored row (old)"),
    "M_PUB_NOK1": ("SRC", "E45P", "[s27a] publisher writes no K1 outcome-known lines (old)"),
    "M_E43G_JOURNAL": ("IN", "E43G", "grade child absent from the child journal (never journaled)"),
    "M_E43G_NOLIVE": ("WRAP", "E43G", "[ITEM6 sync] the loop checks no child liveness (journal and /proc backstop off)"),
    "M_NOFLOCK": ("WRAP", "E44", "flock is a no-op in WATCHER (no exclusive claim)"),
    "M_OPEN_TAIL_DROP": ("WRAP", "E31", "seal class from parsed ledger rows only (OPEN_TAIL dropped)"),
    "M_HIDE_PENDING": ("WRAP", "E20A", "the start never sees a stale pending_approval.json"),
}

if __name__ == "__main__":
    sys.exit(H.main(GATES, MUTANTS, test_file=__file__))
