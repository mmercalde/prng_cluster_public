#!/usr/bin/env python3
"""Item 6 loop wiring, unit-level gates (lane D, written blind to lanes A, B, C, G, N).

Plan v4: docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md (§3.4, §3.5, §3.9, §3.11, §6).
Beta R3 LIVE points (required gates, owner 2026-11-30 12:55): Q2 and Q3 here; Q1 and Q4 in
tests/test_loop_entry_replay.py (Q4's workspace half is W02 here).
Owner decisions governing over the plan: no manual approval as the normal path; Q12 = yes
(Chapter 13 `--approval-requests audit_only --audit-request-path`); regime route waits for item 7.
First-task probe: docs/drafts/item6_v1/PROBE_OFFLINE_D_20261130.md.

Run (CPU only; LOOP_TEST_DIR on the big disk, never /tmp or <repo>/data):
  CUDA_VISIBLE_DEVICES= python3 -u tests/test_loop_wiring.py             all gates
  ... --only C03                                                         one gate (prefix)
  ... --mutants  |  --mutants M_W02_NODES,M_Q3_PENDING                   mutants vs their gates
  LOOP_CODE_ROOT=<clone of 2eb65de> ...                                  red-on-old run

Gates (plan id in brackets; "red until" = which lane makes it pass):
  W01 [L29 part]  workspace create: clone, marker, source untouched, non-empty refused
  W02 [L41a,Q4]   offline by workspace files: real run_step(6) reaches P0.5 local verification and
                  dispatch with zero remote transport; control: plain clone tries ssh and blocks
  W03 [L42a,F3]   --import-checkpoint: verified copy + record; mismatches refused, nothing written
  W04 [L19,§3.4]  replay publisher: lineage and predecessor; snapshot name ignored by Publications
  C01 [L35,Q2]    Chapter 13 hands the loop a framed JSON result carrying the SELECTED due grade
  C02 [L42,Q2]    genesis fact: a fresh empty ledger selects ERROR_MISSING (no ledger line)
  C03 [L36,Q3]    audit-only at creation: no pending_approval.json is ever opened for write
  C04 [L01]       Chapter 13 default parity with the base commit (no new flag given)
  W06 [Beta X-ITEM6 R1 F2] publisher: release-order prefix, canonical file, chronological bounds, K1
  W05 [Q3,Q4]     the observers are not vacuous: write-boundary, connect, shim and mutant hooks fire
Synthetic draws only; no value is printed. Seeds are vehicles; no gate judges a seed.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures" / "loop_replay"))
import loop_harness as H  # noqa: E402
from loop_harness import check, mut  # noqa: E402

BASE_REV = os.environ.get("LOOP_BASE_REV", "2eb65de")


def _git_state(root):
    st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=str(root),
                        capture_output=True, text=True).stdout
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True).stdout
    return head.strip(), st


# ================================================================================== W ======
def test_W01_workspace_create():
    """create clones CODE into an empty dir, writes the marker last, never writes the source;
    a non-empty workspace is refused with nothing changed."""
    case = H.WORK / "W01"
    before = _git_state(H.CODE)
    ws = H.make_ws(case)
    m = H.marker(ws)
    check(m["schema"] == "tfm.loop.workspace.v1" and m["mode"] == "replay", "W01", f"marker {m}")
    check(m["workspace"] == str(ws) and m["source"] == str(H.CODE), "W01", "marker paths")
    check(m["execution_set_nodes"] == "localhost" and m["offline_check"]["offline"], "W01", "offline check")
    check((ws / "dataset_provisioning.json").is_file(), "W01", "zero-node provisioning manifest missing")
    tracked_delta = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=str(ws),
                                   capture_output=True,
                                   text=True).stdout.splitlines()
    allowed = {d["path"] for d in m["clone_delta"]} | {o["path"] for o in (m["overlay_uncommitted"] or [])}
    stray = [x for x in tracked_delta if x[3:] not in allowed and x[3:] != "loop_workspace.json"]
    check(not stray, "W01", f"clone delta not recorded in the marker: {stray[:5]}")
    check(_git_state(H.CODE) == before, "W01", "the source tree changed")
    msha = H.sha256_file(ws / "loop_workspace.json")
    p = H.run([*H.mlw_cmd(), "create", "--source", str(H.CODE), "--workspace", str(ws)], case, H.case_env(case))
    check(p.returncode == 2 and "not empty" in p.stderr, "W01", f"non-empty workspace not refused: rc={p.returncode}")
    check(H.sha256_file(ws / "loop_workspace.json") == msha, "W01", "marker changed by a refused create")
    inside = H.CODE / "loop_ws_should_not_exist"
    p = H.run([*H.mlw_cmd(), "create", "--source", str(H.CODE), "--workspace", str(inside)], case, H.case_env(case))
    check(p.returncode == 2 and not inside.exists(), "W01", "workspace inside the source not refused")
    check(_git_state(H.CODE) == before, "W01", "the source tree changed")
    return {"clone_head": m["clone_head"], "delta": m["clone_delta"]}


_RUNSTEP6 = r"""
import json, os, sys
ws = os.getcwd(); sys.path.insert(0, ws); sys.path.insert(0, os.path.join(ws, "agents"))
import watcher_agent as WA
from miner import dataset_authority as DA
pub = os.path.join(ws, "loop_pub")
DA.freeze_for_run(os.path.join(pub, DA.LEGACY_ALIAS_NAME), pointer_manifest=os.path.join(pub, DA.POINTER_MANIFEST_NAME),
                  run_label="lane_d_W02")
WA.WatcherAgent._write_progress_atomic = lambda self, *a, **k: None   # observer: keep /tmp untouched
cfg = WA.WatcherConfig(); cfg.use_llm = False; cfg.force_steps = {6}
r = WA.WatcherAgent(cfg).run_step(6, json.loads(sys.argv[1]))
print("RUNSTEP6_RESULT " + json.dumps({k: (v if isinstance(v, (bool, int, float, type(None))) else str(v)[:300])
                                       for k, v in (r or {}).items()}))
"""


def _runstep6(case, ws, params):
    p = H.run([H.PY, "-c", _RUNSTEP6, json.dumps(params)], ws, H.case_env(case), timeout=900)
    line = next((x for x in p.stdout.splitlines() if x.startswith("RUNSTEP6_RESULT ")), None)
    return p, (json.loads(line[len("RUNSTEP6_RESULT "):]) if line else None)


def test_W02_offline_by_workspace_files():
    """Beta R3 Q4 (workspace half of L41): in a workspace made by make_loop_workspace, the real
    run_step(6) with the marker's execution_set_nodes freezes a local-only set, its preflight
    passes with no remote node, P0.5 verifies the frozen file ON localhost and records PASS, and
    Step 6 is dispatched, with zero ssh/scp calls and zero non-loopback connects. Control: a plain
    clone (zero-node provisioning manifest, no declaration) attempts ssh and is blocked, so the
    shims are reachable and a zero count is not vacuous."""
    case = H.WORK / "W02"
    ws = H.make_ws(case)
    m = H.marker(ws)
    H.publish(case, ws, H.synthetic_history(40))
    params = {"execution_set_nodes": m["execution_set_nodes"]}
    if mut("M_W02_NODES"):
        params = {}                                     # the loop does not pass the declaration
    if mut("M_W02_KEY"):                                # the clone's Step 1 manifest lacks the key
        mp = ws / "agent_manifests" / "window_optimizer.json"
        d = json.loads(mp.read_text())
        d["default_params"].pop("execution_set_nodes", None)
        mp.write_text(json.dumps(d, indent=2))
    p, r = _runstep6(case, ws, params)
    check(r is not None, "W02", f"run_step(6) did not return: rc={p.returncode} {p.stderr[-600:]}")
    check("PREFLIGHT CHECK - Step 6" in p.stdout and "Preflight BLOCKED" not in p.stdout, "W02",
          f"preflight record missing or blocked: {r}")
    off = H.assert_offline("W02", case, ws, need_p05=True, dispatch="prediction_generator.py")
    # control: a plain clone of the same code
    ctl = H.WORK / "W02_control"
    cws = ctl / "clone"
    if ctl.exists():
        shutil.rmtree(ctl)
    ctl.mkdir(parents=True)
    subprocess.run(["git", "clone", "-q", "--shared", str(ws), str(cws)], check=True)
    shutil.copy(ws / "dataset_provisioning.json", cws / "dataset_provisioning.json")
    shutil.copytree(ws / "loop_pub", cws / "loop_pub")
    mp = cws / "agent_manifests" / "window_optimizer.json"
    d = json.loads(mp.read_text())
    d["default_params"].pop("execution_set_nodes", None)
    mp.write_text(json.dumps(d, indent=2))
    p2, r2 = _runstep6(ctl, cws, {})
    check(r2 is not None and r2.get("success") is False and H.shim_calls(ctl), "W02",
          f"control did not reach the shims: {r2} shims={H.shim_calls(ctl)[:2]}")
    check(not H.starts(ctl, "prediction_generator.py"), "W02", "control dispatched Step 6")
    return {"p05": off["p05"], "run_step": r, "control": {"result": r2, "shim_calls": len(H.shim_calls(ctl))}}


def test_W03_import_checkpoint():
    """F3 / L42 setup half: --import-checkpoint copies scored file, sidecar, model; checks the
    sidecar's training_input (sha256 + rows) and checkpoint_path; writes training_checkpoint.json.
    Refused with nothing written: another scored sha, other rows, no training_input, wrong model,
    a second import."""
    case = H.WORK / "W03"
    fx = H.step6_fixture()
    bad = case / "bad"
    if bad.exists():
        shutil.rmtree(bad)
    bad.mkdir(parents=True)

    def sidecar_with(**ti_over):
        sc = json.loads(Path(fx["sidecar"]).read_text())
        ti = dict(sc["data_context"]["training_input"], **ti_over)
        if ti_over.get("_drop"):
            sc["data_context"].pop("training_input")
        else:
            sc["data_context"]["training_input"] = ti
        p = bad / f"sc_{len(list(bad.iterdir()))}.json"
        p.write_text(json.dumps(sc))
        return p

    refusals = {}
    for name, kw in (("other_sha", {"sidecar": sidecar_with(file_sha256="0" * 64)}),
                     ("other_rows", {"sidecar": sidecar_with(rows=fx["rows"] + 1)}),
                     ("no_training_input", {"sidecar": sidecar_with(_drop=True)}),
                     ("other_model", {"model": fx["fxdir"] / "models_xgboost" / "best_model.json"})):
        ws = H.make_ws(case / name)
        p = H.import_checkpoint(case / name, ws, fx, **kw)
        refusals[name] = p.returncode
        check(p.returncode == 2, "W03", f"{name}: not refused (rc={p.returncode}) {p.stderr[-300:]}")
        check(not (ws / "loop_runs" / "training_checkpoint.json").exists()
              and not (ws / "loop_runs" / "checkpoint_import").exists(), "W03", f"{name}: something written")
    ws = H.make_ws(case / "good")
    p = H.import_checkpoint(case / "good", ws, fx)
    check(p.returncode == 0, "W03", f"good import refused: {p.stderr[-400:]}")
    ck = json.loads((ws / "loop_runs" / "training_checkpoint.json").read_text())
    check(ck["origin"] == "imported" and ck["scored"]["sha256"] == H.sha256_file(fx["scored"])
          and ck["scored"]["rows"] == fx["rows"] and ck["model"]["sha256"] == H.sha256_file(fx["model"]),
          "W03", f"checkpoint record {ck}")
    for k in ("scored", "model", "sidecar"):
        check(Path(ck[k]["path"]).is_file() and str(ck[k]["path"]).startswith(str(ws)), "W03", f"{k} not in ws")
        check(H.sha256_file(ck[k]["path"]) == ck[k]["sha256"], "W03", f"{k} sha")
    sc = json.loads(Path(ck["sidecar"]["path"]).read_text())
    check(sc["checkpoint_path"] == ck["model"]["path"], "W03", "copied sidecar does not point at the copied model")
    s1 = H.sha256_file(ws / "loop_runs" / "training_checkpoint.json")
    p = H.import_checkpoint(case / "good", ws, fx)
    check(p.returncode == 2 and H.sha256_file(ws / "loop_runs" / "training_checkpoint.json") == s1, "W03",
          "second import not refused or changed the record")
    return {"refusals": refusals, "checkpoint": {k: ck[k] for k in ("origin", "scored")}}


def test_W04_publish_and_snapshot():
    """Replay publisher: v2's predecessor_sha256 = v1's sha256, same lineage, relative filename;
    the real Publications reads both versions; a loop_snapshot_<id>.json copy of the pointer in the
    same dir is ignored by Publications and still resolves (plan §3.4, L19 half). Backward or
    same-time publications are refused."""
    case = H.WORK / "W04"
    ws = H.make_ws(case)
    hist = H.synthetic_history(41)
    v1 = H.publish(case, ws, hist[:40])
    v2 = H.publish(case, ws, hist[:41])
    check(v1["predecessor_sha256"] is None and v2["predecessor_sha256"] == v1["sha256"], "W04",
          f"predecessor chain {v1['predecessor_sha256']} -> {v2['predecessor_sha256']}")
    check(v2["dataset_lineage_id"] == v1["dataset_lineage_id"] and "/" not in v2["filename"], "W04", "lineage/filename")
    pub = ws / "loop_pub"
    snap = pub / "loop_snapshot_c0001.json"
    shutil.copy(pub / "daily3_current.json", snap)
    src = ("import sys, json; sys.path.insert(0, sys.argv[1]); import pool_contract as pc; "
           "from miner import dataset_authority as da; P = pc.Publications([sys.argv[2]]); "
           "print(json.dumps({'n': len(P.entries), 'names': sorted(str(e) for e in P.entries), "
           "'snap': da.read_pointer_manifest(sys.argv[3]).get('version_id')}))")
    p = H.run([H.PY, "-c", src, str(ws), str(pub), str(snap)], ws, H.case_env(case))
    check(p.returncode == 0, "W04", f"Publications: {p.stderr[-400:]}")
    o = json.loads(p.stdout.strip().splitlines()[-1])
    check(o["n"] == 2 and not any("snapshot" in n for n in o["names"]), "W04", f"Publications saw {o}")
    check(o["snap"] == v2["version_id"], "W04", "snapshot pointer does not resolve to the pinned version")
    hf = case / "hist_41.json"
    p = H.run([*H.mlw_cmd(), "publish", "--workspace", str(ws), "--history", str(hf), "--upto", "41",
               "--published-utc", H.now_z()], case, H.case_env(case))
    check(p.returncode == 2, "W04", "same-length republication not refused")
    return {"v1": v1["version_id"], "v2": v2["version_id"]}


def test_W06_publisher_release_order_and_k1():
    """[ITEM6 fix s27a] Beta X-ITEM6 R1 Finding 2 (LIVE), publisher half. From ONE canonical
    synthetic source file (evening before midday per date), --upto N0 (ends at an evening), N0+1
    (next midday), N0+2 (same-day evening), N0+3 (next midday): each version's last_draw is the
    draw released next (chronological, not the last stored row), each file is in canonical order,
    first_draw is the chronological first, each version holds exactly the release-order prefix,
    and the publisher itself wrote one K1 outcome-known line per new draw (through the intake,
    known_utc <= published_utc) before the pointer moved. Non-successors are refused, nothing
    written."""
    case = H.WORK / "W06"
    ws = H.make_ws(case)
    n0 = 40
    real = H.synthetic_history(n0 + 3)                      # real-time order
    src = case / "canonical_source.json"
    src.write_text(json.dumps(H.canonical(real)))
    known_log = ws / "loop_ledger" / "outcome_known.jsonl"
    seen = []
    for n in (n0, n0 + 1, n0 + 2, n0 + 3):
        v = H.publish(case, ws, history=src, upto=n, known_log=known_log)
        want_last = (real[n - 1]["date"], real[n - 1]["session"])
        got_last = (v["last_draw"]["date"], v["last_draw"]["session"])
        check(got_last == want_last, "W06", f"upto {n}: last_draw {got_last} != released-next {want_last}")
        check((v["first_draw"]["date"], v["first_draw"]["session"]) == (real[0]["date"], real[0]["session"]),
              "W06", f"upto {n}: first_draw {v['first_draw']}")
        rows = json.loads((ws / "loop_pub" / v["filename"]).read_text())
        check([(r["date"], r["session"]) for r in rows] == sorted((r["date"], r["session"]) for r in rows),
              "W06", f"upto {n}: file not in canonical order")
        check({(r["date"], r["session"]): r["draw"] for r in rows} ==
              {(r["date"], r["session"]): r["draw"] for r in real[:n]}, "W06",
              f"upto {n}: version does not hold the release-order prefix")
        seen.append(got_last)
    sess = [k[1] for k in seen]
    check(sess == ["evening", "midday", "evening", "midday"] and seen[1][0] == seen[2][0], "W06",
          f"progression {sess}")
    lines = [json.loads(x) for x in known_log.read_text().splitlines() if x.strip()]
    kl = [o for o in lines if o.get("schema") == "tfm.e2e.outcome_known.v1"]
    check(len(kl) == n0 + 3 and len({(o["date"], o["session"]) for o in kl}) == n0 + 3, "W06",
          f"K1 lines {len(kl)} for {n0 + 3} draws")
    check(all(o.get("source") == "practice:loop_replay" for o in kl), "W06", "K1 source")
    # non-successors refused, nothing written: a history that changes an old draw; a backfill
    ptr = ws / "loop_pub" / "daily3_current.json"
    before = (H.sha256_file(ptr), H.sha256_file(known_log), sorted(os.listdir(ws / "loop_pub")))
    bad = [dict(r) for r in real] + [{"date": "2001-04-30", "session": "midday", "draw": 5}]
    bad[0]["draw"] = (bad[0]["draw"] + 1) % 1000
    bf = case / "bad_changed.json"
    bf.write_text(json.dumps(H.canonical(bad)))
    p1 = H.run([*H.mlw_cmd(), "publish", "--workspace", str(ws), "--history", str(bf), "--upto",
                str(n0 + 4)], case, H.case_env(case))
    back = [{"date": "2001-02-28", "session": "evening", "draw": 7}] + [dict(r) for r in real]
    bk = case / "bad_backfill.json"
    bk.write_text(json.dumps(H.canonical(back)))
    p2 = H.run([*H.mlw_cmd(), "publish", "--workspace", str(ws), "--history", str(bk), "--upto",
                str(n0 + 4)], case, H.case_env(case))
    p3 = H.run([*H.mlw_cmd(), "publish", "--workspace", str(ws), "--history", str(src), "--upto",
                str(n0 + 3), "--published-utc", H.now_z(-60)], case, H.case_env(case))
    check(p1.returncode == 2 and "NOT_A_SUCCESSOR" in p1.stderr, "W06", f"changed draw: rc={p1.returncode}")
    check(p2.returncode == 2 and "NOT_A_SUCCESSOR" in p2.stderr, "W06", f"backfill: rc={p2.returncode}")
    check(p3.returncode == 2, "W06", f"same length: rc={p3.returncode}")
    after = (H.sha256_file(ptr), H.sha256_file(known_log), sorted(os.listdir(ws / "loop_pub")))
    check(after == before, "W06", "a refused publication wrote something")
    return {"progression": sess, "k1_lines": len(kl)}


# ================================================================================== C ======
_TGL = {}


def tgl():
    """tests/test_grading_link.py helpers (publish, records, receipts, known lines) as a module,
    its work dir under LOOP_TEST_DIR."""
    if "m" not in _TGL:
        os.environ["GRADING_SELFTEST_DIR"] = str(H.WORK / "gl")
        spec = importlib.util.spec_from_file_location("tgl_loop", H.REPO / "tests" / "test_grading_link.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules["tgl_loop"] = m
        spec.loader.exec_module(m)
        _TGL["m"] = m
    return _TGL["m"]


def c13_case(name, *, records="miss"):
    """Chapter 13 working dir: v1 -> v2 published; ledger with one record for v2's latest draw
    (a counted miss: the pool excludes the outcome) or an empty ledger (genesis)."""
    T = tgl()
    tgt = T.dkey(202, "midday")
    recs = [] if records == "genesis" else [T.rec_next(tgt, T.excl(T.y(tgt)))]
    d = T.c13_dir(name, [(T.V1, "v1"), (T.V2, "v2")], recs)
    return d, recs


def c13_args(d, extra=()):
    p = d / "predictions"
    return ["--once", "--json", "--no-llm", "--pool-source", "sealed",
            "--dataset-pointer", str(d / "daily3_current.json"), "--sealed-arm", "step6_k20",
            "--sealed-ledger", str(p / "sealed_pools.jsonl"), "--pool-grades", str(p / "pool_grades.jsonl"),
            "--outcome-known-log", str(p / "outcome_known.jsonl")] + list(extra)


def run_c13_cli(d, case, code=None, extra=()):
    code = Path(code or H.CODE)
    return H.run([H.PY, str(code / "chapter_13_orchestrator.py")] + c13_args(d, extra), d, H.case_env(case),
                 timeout=900)


def c13_help(code=None):
    p = subprocess.run([H.PY, str(Path(code or H.CODE) / "chapter_13_orchestrator.py"), "--help"],
                       capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), timeout=300)
    return p.stdout


def _find_key(o, key):
    if isinstance(o, dict):
        if key in o:
            return o
        for v in o.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(o, list):
        for v in o:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def framed_result(p, d):
    """The machine-readable result the loop reads: the whole stdout as one JSON object, or the
    file named by a result-path flag Chapter 13's --help offers. None if neither (Beta R3 Q2)."""
    try:
        o = json.loads(p.stdout)
        if isinstance(o, dict):
            return o, "stdout"
    except ValueError:
        pass
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("C13_RESULT_JSON "):
            return json.loads(line[len("C13_RESULT_JSON "):]), "stdout_sentinel_line"
    for f in (d / "c13_result.json",):
        if f.is_file():
            return json.loads(f.read_text()), str(f.name)
    return None, None


def test_C01_selected_grade_handoff():
    """Beta R3 Q2 (LIVE): the result Chapter 13 hands the loop is framed JSON and carries the
    SELECTED due grade (state, reason, arm_id, record_sha256, ledger_line, newly_written) and the
    grading identity (version id and sha256), equal to what the ledger and the pointer say. The
    loop's identity check (§3.3) needs exactly these; at 2eb65de --json prints progress first and
    the result has no grade payload (measured)."""
    case = H.WORK / "C01"
    d, recs = c13_case("C01")
    rflag = [f for f in ("--result-json", "--json-out", "--result-path", "--result-file") if f in c13_help()]
    extra = [rflag[0], str(d / "c13_result.json")] if rflag else []
    p = run_c13_cli(d, case, extra=extra)
    check(p.returncode == 0, "C01", f"rc={p.returncode} {p.stderr[-400:]}")
    res, how = framed_result(p, d)
    check(res is not None, "C01", "no framed JSON result (stdout is not one JSON object; no result file)")
    if mut("M_C01_DROP"):
        holder = _find_key(res, "due_grade")
        if holder is not None:
            holder.pop("due_grade")
    holder = _find_key(res, "due_grade")
    check(holder is not None and isinstance(holder["due_grade"], dict), "C01",
          f"result has no due_grade payload (keys {sorted(res)[:12]})")
    g = holder["due_grade"]
    ptr = json.loads((d / "daily3_current.json").read_text())
    want = {"state": "GRADED_MISS", "arm_id": "step6_k20", "record_sha256": recs[0]["record_sha256"],
            "ledger_line": 1, "newly_written": True}
    got = {k: g.get(k) for k in want}
    check(got == want, "C01", f"due_grade {got} != {want}")
    check("reason" in g, "C01", "due_grade.reason missing")
    gv = _find_key(res, "grading_version_id")
    gs = _find_key(res, "grading_dataset_sha256")
    check(gv is not None and gv["grading_version_id"] == ptr["version_id"], "C01", "grading_version_id")
    check(gs is not None and gs["grading_dataset_sha256"] == ptr["sha256"], "C01", "grading_dataset_sha256")
    return {"framing": how, "due_grade": got}


def test_C02_genesis_selection():
    """Beta R3 Q2 (LIVE), genesis half: with a fresh EMPTY seal ledger and the declared primary arm
    step6_k20, the real Chapter 13 selects ERROR_MISSING for that arm with no ledger line and
    reports no_counted_grade. This is the exact absence the loop's genesis rule must admit (and only
    it); L42 in tests/test_loop_entry_replay.py checks the loop admits it."""
    case = H.WORK / "C02"
    d, _ = c13_case("C02", records="genesis")
    p = run_c13_cli(d, case)
    check(p.returncode == 0, "C02", f"rc={p.returncode}")
    gp = d / "predictions" / "pool_grades.jsonl"
    grades = [json.loads(x) for x in gp.read_text().splitlines()] if gp.is_file() else []
    if mut("M_C02_STATE"):
        grades = [dict(g, state="ERROR_SEAL_UNPROVEN") for g in grades]
    sel = [(g.get("state") or g.get("grade_state"), g.get("arm_id"), g.get("ledger_line")) for g in grades]
    check(sel == [("ERROR_MISSING", "step6_k20", None)], "C02", f"genesis grades {sel}")
    tail = p.stdout[p.stdout.rfind("\n{") + 1:]
    outcome = json.loads(tail).get("outcome") if tail.strip().startswith("{") else None
    res, _ = framed_result(p, d)
    outcome = (res or {}).get("outcome", outcome)
    check(outcome == "no_counted_grade", "C02", f"outcome {outcome}")
    return {"selected": sel, "outcome": outcome}


def test_C03_audit_only_at_creation():
    """Beta R3 Q3 (LIVE) / owner Q12 = yes: on a counted miss that fires hit_rate_collapse, Chapter 13
    run with --approval-requests audit_only --audit-request-path <abs> writes the request there with
    status audit_only and NEVER opens a pending_approval.json for write or moves one into place
    (write-boundary audit events in the Chapter 13 process, not a poll). The same call without the
    flags still writes pending_approval.json with status pending (today's default)."""
    case = H.WORK / "C03"
    h = c13_help()
    if "--approval-requests" not in h or "--audit-request-path" not in h:
        raise H.Interface("chapter_13_orchestrator.py --help lacks --approval-requests/--audit-request-path (lane G)")
    d, _ = c13_case("C03")
    audit = d / "c13_request_audit_only.json"
    p = run_c13_cli(d, case, extra=["--approval-requests", "audit_only", "--audit-request-path", str(audit)])
    check(p.returncode == 0, "C03", f"rc={p.returncode} {p.stderr[-300:]}")
    pw = H.pending_writes(case)
    check(not pw, "C03", f"pending_approval.json opened for write / moved in: {pw[:3]}")
    check(not list(d.rglob("pending_approval.json")), "C03", "pending_approval.json exists after the call")
    check(audit.is_file(), "C03", "audit request file not written")
    a = json.loads(audit.read_text())
    check(a.get("status") == "audit_only", "C03", f"audit status {a.get('status')}")
    trig = json.dumps(a)
    check("hit_rate_collapse" in trig, "C03", "audit record does not carry the trigger")
    # default leg: today's behaviour, unchanged
    case2 = H.WORK / "C03_default"
    d2, _ = c13_case("C03_default")
    p2 = run_c13_cli(d2, case2)
    pa = d2 / "pending_approval.json"
    check(p2.returncode == 0 and pa.is_file() and json.loads(pa.read_text()).get("status") == "pending",
          "C03", "default call no longer writes a pending request")
    return {"audit_status": a.get("status"), "pw_events": len(pw), "default_pending": True}


def _norm(o):
    drop = {"request_id", "created_at", "started_at", "completed_at", "duration_seconds", "cycle_id",
            "timestamp", "graded_utc", "graded_at_utc", "time_utc", "generated_at", "recorded_utc", "run_id"}
    if isinstance(o, dict):
        return {k: _norm(v) for k, v in o.items() if k not in drop}
    if isinstance(o, list):
        return [_norm(x) for x in o]
    return o


def base_tree():
    b = H.WORK / "base_tree"
    if not (b / ".git").exists():
        subprocess.run(["git", "clone", "-q", "--shared", str(H.REPO), str(b)], check=True)
        subprocess.run(["git", "checkout", "-q", BASE_REV], cwd=str(b), check=True)
    return b


def test_C04_c13_default_parity():
    """L01 (Chapter 13 half): with no new flag, the candidate Chapter 13 writes the same pending
    request, the same grades and the same outcome as the base commit on the same fixture (time
    stamps and ids removed)."""
    out = {}
    for who, code in (("base", base_tree()), ("cand", H.CODE)):
        case = H.WORK / f"C04_{who}"
        d, _ = c13_case(f"C04_{who}")
        p = run_c13_cli(d, case, code=code)
        tail = p.stdout[p.stdout.rfind("\n{") + 1:]
        pa = d / "pending_approval.json"
        gp = d / "predictions" / "pool_grades.jsonl"
        out[who] = {"rc": p.returncode,
                    "outcome": json.loads(tail).get("outcome") if tail.strip().startswith("{") else None,
                    "pending": _norm(json.loads(pa.read_text())) if pa.is_file() else None,
                    "grades": [_norm(json.loads(x)) for x in gp.read_text().splitlines()] if gp.is_file() else None}
    if mut("M_C04_EXTRA"):
        out["cand"]["pending"] = dict(out["cand"]["pending"] or {}, approval_requests="actionable")
    for k in ("rc", "outcome", "pending", "grades"):
        check(out["base"][k] == out["cand"][k], "C04", f"{k} differs from {BASE_REV}")
    return {"outcome": out["cand"]["outcome"], "base_rev": BASE_REV}


_FAKE_WA = r"""
import fcntl, json, os, socket, sys
mode = sys.argv[1]
if mode == "flock":
    fd = os.open(sys.argv[2], os.O_RDWR | os.O_CREAT); fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); print("FLOCKED")
elif mode == "tail":
    sys.path.insert(0, sys.argv[3]); import pool_contract as pc
    print("ENTRIES", len(pc.read_ledger(sys.argv[2])))
elif mode == "pending":
    print("EXISTS", os.path.exists(sys.argv[2]))
elif mode == "connect":
    s = socket.socket(); s.settimeout(1)
    try:
        s.connect(("127.0.0.1", 9))
    except OSError:
        pass
    print("CONNECTED_TRIED")
"""


def test_W05_observer_self_test():
    """The instruments are not vacuous (Beta R3 Q3, Q4): the per-process observer logs a
    pending_approval.json write at the write boundary (real Chapter 13, today's default), logs a
    socket connect with its loopback class, and each WATCHER-side mutant hook fires in a process
    whose script is named watcher_agent.py. The ssh shim logs a call."""
    case = H.WORK / "W05"
    d, _ = c13_case("W05")
    p = run_c13_cli(d, case)
    pw = H.pending_writes(case)
    check(p.returncode == 0 and pw and all(e["path"].endswith("pending_approval.json") for e in pw), "W05",
          f"write-boundary event not seen for today's pending request: {pw}")
    fake = case / "fakewa" / "watcher_agent.py"          # under LOOP_TEST_DIR, never in the repo
    fake.parent.mkdir(parents=True, exist_ok=True)
    fake.write_text(_FAKE_WA)
    led = case / "tail.jsonl"
    led.write_text('{"a": 1}\n{"b": 2}')
    pend = case / "pending_approval.json"
    pend.write_text("{}")
    hits = {}
    for mutant, args, expect in (("M_NOFLOCK", ["flock", str(case / "x.lock")], "FLOCKED"),
                                 ("M_OPEN_TAIL_DROP", ["tail", str(led), str(H.CODE)], "ENTRIES 1"),
                                 ("M_HIDE_PENDING", ["pending", str(pend)], "EXISTS False")):
        sub = case / f"obs_{mutant}"
        env = H.case_env(sub, {"LOOPTEST_MUTANT": mutant})
        q = H.run([H.PY, str(fake)] + args, case, env)
        n = sum(1 for e in H.obs_events(sub) if e["ev"] == "mutant_hit" and e.get("mutant") == mutant)
        hits[mutant] = n
        check(expect in q.stdout and n > 0, "W05", f"{mutant} hook did not fire: {q.stdout[-200:]} {q.stderr[-300:]}")
    sub = case / "obs_connect"
    q = H.run([H.PY, str(fake), "connect"], case, H.case_env(sub))
    ce = [e for e in H.obs_events(sub) if e["ev"] == "connect"]
    check(ce and ce[0]["loopback"] is True, "W05", f"connect not logged: {ce}")
    q = H.run(["ssh", "-o", "BatchMode=yes", "example.invalid", "true"], case, H.case_env(case))
    check(q.returncode == 255 and H.shim_calls(case), "W05", "ssh shim not first on PATH")
    if mut("M_W05_BLIND"):
        pw = []
    check(pw, "W05", "write-boundary detection lost")
    return {"pw_events": len(pw), "hooks": hits}


GATES = {
    "W01": (test_W01_workspace_create, "lane D (this file's script)"),
    "W02": (test_W02_offline_by_workspace_files, "lane D (script); loop must pass the marker value: lane A"),
    "W03": (test_W03_import_checkpoint, "lane D (script)"),
    "W04": (test_W04_publish_and_snapshot, "lane D (script)"),
    "C01": (test_C01_selected_grade_handoff, "lane G/A: framed result with sealed.due_grade"),
    "C02": (test_C02_genesis_selection, "green at 2eb65de (fact the loop must admit)"),
    "C03": (test_C03_audit_only_at_creation, "lane G (owner Q12 = yes)"),
    "C04": (test_C04_c13_default_parity, "parity: green by construction"),
    "W05": (test_W05_observer_self_test, "lane D (instruments)"),
    "W06": (test_W06_publisher_release_order_and_k1, "item 6 fix s27a (Beta X-ITEM6 R1 Finding 2)"),
}

MUTANTS = {
    "M_W01_NONEMPTY": ("SRC", "W01", "create skips the non-empty workspace check"),
    "M_W02_NODES": ("IN", "W02", "the loop does not pass the marker's execution_set_nodes"),
    "M_W02_KEY": ("IN", "W02", "the clone's Step 1 manifest lacks execution_set_nodes (filter drops it)"),
    "M_W03_SHA": ("SRC", "W03", "import skips the sidecar training_input sha256 check"),
    "M_W04_PRED": ("SRC", "W04", "publisher writes no predecessor_sha256"),
    "M_C01_DROP": ("OUT", "C01", "the handed-over result loses the due_grade payload"),
    "M_C02_STATE": ("OUT", "C02", "genesis selection read as another error state"),
    "M_Q3_PENDING": ("WRAP", "C03", "request_approval ignores audit-only and writes pending_approval.json"),
    "M_C04_EXTRA": ("OUT", "C04", "candidate default writes an extra field"),
    "M_W05_BLIND": ("OUT", "W05", "the observer's write-boundary events are discarded"),
    "M_PUB_ORDER_W": ("SRC", "W06", "[s27a] publisher takes the prefix in file order (old)"),
    "M_PUB_LASTROW_W": ("SRC", "W06", "[s27a] publisher's last_draw is the last stored row (old)"),
    "M_PUB_NOK1_W": ("SRC", "W06", "[s27a] publisher writes no K1 outcome-known lines (old)"),
}

if __name__ == "__main__":
    sys.exit(H.main(GATES, MUTANTS, test_file=__file__))

