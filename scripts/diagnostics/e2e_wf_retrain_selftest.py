#!/usr/bin/env python3
"""
scripts/diagnostics/e2e_wf_retrain_selftest.py -- [s284a] self-test of the older-model arm (U1b) of
e2e_walk_forward.py (--retrain-arms fresh_vs_stale; PLAN_s193c §6 item 6; owner q8 2026-12-01:
fresh versus one interval old). CPU only, SYNTHETIC FIXTURE ONLY (the e2e_step3_selftest
fixture, 2001 dates; no real draw is read). Everything is written under
<worktree>/data/e2e_wf_retrain_selftest_<stamp>/. Driver runs go ONE AT A TIME (each starts at
most 5 processes: driver, child, 2 Step 3 workers or 2 grader workers).

    ~/venvs/torch/bin/python3 -B scripts/diagnostics/e2e_wf_retrain_selftest.py

Gates:
  U0  refusals before any write (exit 2, out-dir not created): --retrain-arms without
      --arms-file; arms file and flag disagree (both ways); unknown mode in the arms file;
      non-consecutive origins; a warm-up origin with too little training; arms whose Step 2
      settings differ. The gate arms file mapping: case R only with fresh_vs_stale/fresh_vs_stale,
      case S only with null/off (in-process).
  U1  plan-only: the warm-up origin is in the frame and in PLAN.md; without the flag the frame
      has no warm-up key (today's outputs unchanged).
  U2  full fresh_vs_stale run on origins 1,2 (lightgbm, k 20): exit 0; arms result verifies and
      says requested = effective = fresh_vs_stale, lag 1; the incumbent at origin 1 votes with the
      warm-up's frozen model, at origin 2 with the challenger's model of origin 1 (checkpoint and
      sidecar sha256); the incumbent trains nothing (no copy, Step 3, Step 5 or frozen folders);
      its votes are sealed at b_i with history [0, b_i); the warm-up is never voted or graded and
      its labels end before the first block; G28 ok on both incumbent partitions; the gate's view
      (ARMS_RESULT.json) is not written outside a gate try.
  U3  the verifier re-checks G28 from the files: a result whose incumbent names the wrong model
      origin, the wrong checkpoint, or retrain off refuses (result_sha256 recomputed, so only the
      new check can catch it).
  U4  mutants, each a driver run: stale_uses_fresh (the incumbent is handed this origin's fresh
      model) -> G28 refuses, exit 7; the same with the G28 check skipped -> the model-age cutoff
      (G04, labels must end before b_i) still refuses, exit 4; stale_tamper_source (the older model's record changes after it was written) -> G28
      refuses, exit 7; stale_lag_two (origin 2's incumbent is handed the warm-up model: older, but
      two blocks old) -> G28 refuses, exit 7; the same with G28 skipped -> the verifier refuses, exit 3.
"""
import argparse
import copy
import datetime as _dt
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ST = _load(HERE / "e2e_walk_forward_selftest.py", "e2e_walk_forward_selftest")
WF = ST.WF
sha, gate, RESULTS = ST.sha, ST.gate, ST.RESULTS
ORIGINS = "1,2"


def arms_file(d: Path, name, decl, retrain="fresh_vs_stale", s2_challenger=None, k=20):
    a = {"schema": "tfm.wf_arms.v1", "declaration": {"path": str(decl), "sha256": sha(decl)},
         "device": "cpu", "primary_k": k, "distinct_k_rule": "raw_pool_size", "abstention": {"allow": False},
         "arms": [{"name": "incumbent", "k": k, "step2_apply": "off"},
                  {"name": "challenger", "k": k, "step2_apply": "off"}]}
    if retrain is not None:
        a["retrain_arms"] = retrain
    if s2_challenger:
        a["arms"][1].update(step2_apply="on", step2_config=dict(s2_challenger))
    p = d / f"arms_{name}.json"
    p.write_text(json.dumps(a, indent=1))
    return p


def args(C, fx, out, arms, origins=ORIGINS, flag="fresh_vs_stale", extra=None):
    ex = {"--grader-workers": "2"}
    if flag is not None:
        ex["--retrain-arms"] = flag
    ex.update(extra or {})
    return ST.g_args(C, fx, out, arms, origins=origins, pools="20", gk="20", extra=ex)


def refusal(C, fx, base, tag, arms, want, **kw):
    out = base / "runs" / f"refuse_{tag}"
    p = ST.g_run(args(C, fx, out, arms, **kw))
    ok = p.returncode == 2 and not out.exists() and want in p.text
    gate(f"U0 refusal {tag}: exit 2, nothing written, names the reason", ok,
         f"rc {p.returncode}; {ST.g_tail(p)}")


def u0_mapping():
    """gate_arms_to_wf pairs case and mode before anything else of the arms is read."""
    class A_:
        arms_distinct_k_rule = "exact"
    G = {"sha256": "0" * 64}
    rows = []
    for case, mode, flag, allowed in (("R", "fresh_vs_stale", "fresh_vs_stale", True),
                                      ("S", None, "off", True),
                                      ("R", None, "fresh_vs_stale", False),
                                      ("R", "fresh_vs_stale", "off", False),
                                      ("S", None, "fresh_vs_stale", False),
                                      ("S", "fresh_vs_stale", "fresh_vs_stale", False)):
        a = A_()
        a.retrain_arms = flag
        B = {"schema": WF.GATE_ARMS_SCHEMA, "case": case, "gate_declaration_sha256": "0" * 64,
             "retrain_arms": mode}
        try:
            WF.gate_arms_to_wf(a, B, G)
            msg = ""
        except WF.Refused as e:
            msg = str(e)
        paired_refusal = "runs here" in msg
        rows.append((case, mode, flag, allowed, paired_refusal))
    ok = all(allowed != pr for *_, allowed, pr in rows)
    gate("U0 gate arms file: case R needs fresh_vs_stale on both sides, case S null/off", ok, f"{rows}")


def partitions(res):
    return {(p["arm"], p["origin"]): p for p in res["partitions"]}


def u2_checks(out: Path, res, fx):
    P = partitions(res)
    rt = res.get("retrain_arms") or {}
    gate("U2 retrain_arms recorded: requested = effective = fresh_vs_stale, lag 1, stale arm incumbent",
         rt.get("requested") == rt.get("effective") == "fresh_vs_stale" and rt.get("lag_origins") == 1
         and rt.get("stale_arm") == "incumbent", f"{ {k: rt.get(k) for k in ('requested', 'effective', 'lag_origins')} }")
    ws = json.loads(Path(rt["warmup_summary"]["path"]).read_bytes())
    wm = next(iter(ws["step5"].values()))
    o1, o2 = [int(x) for x in ORIGINS.split(",")]
    inc1, inc2, ch1, ch2 = P[("incumbent", o1)], P[("incumbent", o2)], P[("challenger", o1)], P[("challenger", o2)]
    m = lambda p: (p["model"]["checkpoint_sha256"], p["model"]["sidecar_sha256"])
    gate("U2 incumbent at the first origin votes with the warm-up's frozen model",
         inc1["model_origin"] == WF.WARMUP and m(inc1) == (wm["checkpoint_sha256"],
                                                            wm["frozen_sha256"]["best_model.meta.json"]),
         f"model_origin {inc1['model_origin']}")
    gate("U2 incumbent at origin 2 votes with the challenger's model of origin 1, not origin 2's",
         inc2["model_origin"] == o1 and m(inc2) == m(ch1) and m(inc2) != m(ch2) and ch2["model_origin"] == o2,
         f"model_origin {inc2['model_origin']}")
    gate("U2 G28 ok on both incumbent partitions; the challenger partitions carry none",
         all((P[("incumbent", o)].get("older_model") or {}).get("ok") for o in (o1, o2))
         and all(P[("challenger", o)].get("older_model") is None for o in (o1, o2)))
    trained = [k for o in (o1, o2) for k in ("copy", "step3", "step5", "frozen", "winner")
               if (out / f"origin_{o}" / "arms" / "incumbent" / k).exists()]
    gate("U2 the incumbent trains nothing (no copy, Step 3, Step 5, frozen or winner folder)", not trained,
         f"{trained}")
    bad = []
    for o in (o1, o2):
        p = P[("incumbent", o)]
        b = p["block"][0]
        vr = json.loads((Path(p["vote"]["dir"]) / "run_record.json").read_bytes())
        dp = vr.get("declared_parameters") or {}
        hist = p["cutoff"].get("vote", {})
        if dp.get("seal_from") != b or dp.get("data_cutoff_index") != b or \
                not all(v.get("history_draws") == b for v in hist.values()):
            bad.append(o)
        if not p["labels"][1] < b or not p["train"][1] < P[("challenger", o)]["train"][1]:
            bad.append(f"{o}: model labels/train not older")
    gate("U2 incumbent votes sealed at b_i with history [0, b_i); its model is strictly older", not bad, f"{bad}")
    wu = (res_frame := json.loads(Path(res["producer"]["run_record"]["path"]).read_bytes())["frame"])["warmup"]
    wdir = out / f"origin_{WF.WARMUP}" / "arms" / "challenger"
    first_b = res_frame["block_table"][o1]["start_index"]
    gate("U2 the warm-up is trained, never voted or graded; its labels end before the first block",
         ws.get("train_only") and not (wdir / "vote").exists() and not (wdir / "grade").exists()
         and wu["labels"][1] == wu["start_index"] < first_b and wu["end_index"] == first_b
         and ws["label_block"] == wu["labels"],
         f"warm-up {wu['start_index']}..{wu['end_index']}, labels {wu['labels']}")
    gate("U2 no gate view outside a gate try (ARMS_RESULT.json absent)", not (out / WF.GATE_RESULT_NAME).exists())


def u3_verifier(out: Path, scratch: Path):
    src = json.loads((out / "arms_result.json").read_bytes())
    o2 = int(ORIGINS.split(",")[1])

    def forged(edit):
        r = copy.deepcopy(src)
        edit(r)
        r.pop("result_sha256", None)
        r["result_sha256"] = WF._canon_sha(r)
        p = scratch / f"forged_{len(list(scratch.glob('forged_*')))}.json"
        p.write_text(json.dumps(r))
        try:
            WF.verify_arms_result(p)
            return "accepted"
        except WF.ArmsResultError as e:
            return str(e)

    def inc(r):
        return next(p for p in r["partitions"] if p["arm"] == "incumbent" and p["origin"] == o2)

    ok0 = WF.verify_arms_result(out / "arms_result.json")["ok"]
    e1 = forged(lambda r: inc(r).update(model_origin=o2))
    e2 = forged(lambda r: inc(r)["model"].update(checkpoint_sha256="0" * 64))
    e3 = forged(lambda r: r["retrain_arms"].update(effective="off"))
    gate("U3 verifier re-checks G28: wrong model origin, wrong checkpoint, retrain off each refuse",
         ok0 and "G28" in e1 and "G28" in e2 and "retrain_arms effective" in e3, f"{e1[:80]} | {e2[:80]} | {e3[:80]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the base dir (default: removed when all pass)")
    ap.add_argument("--quick", action="store_true", help="U0 and U1 only (no training run; for source mutants)")
    A = ap.parse_args()
    t0 = time.time()
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = WT / "data" / f"e2e_wf_retrain_selftest_{stamp}"
    (base / "runs").mkdir(parents=True)
    C = ST.Ctx()
    (base / "pins").mkdir()
    shutil.copyfile(ST.GRADER, base / "pins" / "e2e_grader.py")
    C.grader = str(base / "pins" / "e2e_grader.py")
    C.vote = str(ST.snapshot_vote(base / "pins" / "vote"))
    C.vsha, C.gsha, C.csha = sha(C.vote), sha(C.grader), sha(ST.VCFG)
    fx = ST.ST3.make_fixture(base / "fx", rows=80, n_train=200, n_hold=160)
    decl = base / "declaration.json"
    decl.write_text(json.dumps({"schema": "selftest.declaration", "note": "stands in for the gate's declaration"}))
    af = arms_file(base, "retrain", decl)

    # U0 refusals
    refusal(C, fx, base, "no_arms_file", None, "needs --arms-file")
    refusal(C, fx, base, "file_off_flag_on", arms_file(base, "noretrain", decl, retrain=None),
            "retrain_arms 'off' != --retrain-arms 'fresh_vs_stale'")
    refusal(C, fx, base, "file_on_flag_off", af, "retrain_arms 'fresh_vs_stale' != --retrain-arms 'off'", flag=None)
    refusal(C, fx, base, "unknown_mode", arms_file(base, "bogus", decl, retrain="every_draw"), "retrain_arms 'every_draw'")
    refusal(C, fx, base, "non_consecutive", af, "not consecutive", origins="1,3")
    refusal(C, fx, base, "warmup_too_short", af, "warm-up origin", origins="0")
    s2 = ST.g_pinned_config(base / "step2", fx["npz"])
    refusal(C, fx, base, "settings_differ", arms_file(base, "s2differ", decl, s2_challenger=s2), "settings differ")
    u0_mapping()

    # U1 plan-only
    pl = base / "runs" / "plan_on"
    p = ST.g_run(args(C, fx, pl, af, extra={"--plan-only": True}))
    pl_off = base / "runs" / "plan_off"
    q = ST.g_run(args(C, fx, pl_off, arms_file(base, "off", decl, retrain=None), flag=None,
                      extra={"--plan-only": True}))
    fr_on = json.loads((pl / "run_record.json").read_bytes())["frame"] if p.returncode == 0 else {}
    fr_off = json.loads((pl_off / "run_record.json").read_bytes())["frame"] if q.returncode == 0 else {"warmup": 1}
    gate("U1 plan-only: warm-up in the frame and PLAN.md with the flag; no warm-up key without it",
         p.returncode == 0 and q.returncode == 0 and "warmup" in fr_on and "warmup" not in fr_off
         and "Warm-up origin" in (pl / "PLAN.md").read_text(), f"rc {p.returncode}/{q.returncode}")

    # U2 the full run
    if A.quick:
        return _finish(base, A, t0)
    out = base / "runs" / "u2_full"
    p = ST.g_run(args(C, fx, out, af))
    gate("U2 fresh_vs_stale run exits 0", p.returncode == 0, f"rc {p.returncode} in {p.seconds} s; {ST.g_tail(p)}")
    if p.returncode == 0:
        try:
            v = WF.verify_arms_result(out / "arms_result.json")
            gate("U2 arms result verifies (G28 re-check included)", v["ok"], f"{v['partitions']} partitions")
            u2_checks(out, json.loads((out / "arms_result.json").read_bytes()), fx)
            (base / "forged").mkdir()
            u3_verifier(out, base / "forged")
        except Exception as e:                                           # noqa: BLE001
            gate("U2/U3 checks ran", False, f"{type(e).__name__}: {e}")

    # U4 mutants (one at a time)
    for tag, m, want_rc, want in (("stale_uses_fresh", "stale_uses_fresh", 7, "G28"),
                                  ("stale_uses_fresh_unchecked", "stale_uses_fresh+stale_source_unchecked", 4,
                                   "G04"),
                                  ("stale_tamper_source", "stale_tamper_source", 7, "G28"),
                                  ("stale_lag_two", "stale_lag_two", 7, "not the previous origin"),
                                  ("stale_lag_two_unchecked", "stale_lag_two+stale_source_unchecked", 3,
                                   "does not verify")):
        o = base / "runs" / f"mut_{tag}"
        p = ST.g_run(args(C, fx, o, af), mutant=m)
        gate(f"U4 mutant {m}: killed (exit {want_rc}, names {want})", p.returncode == want_rc and want in p.text,
             f"rc {p.returncode} in {p.seconds} s; {ST.g_tail(p)}")

    return _finish(base, A, t0)


def _finish(base, A, t0):
    n_pass = sum(1 for _, ok in RESULTS if ok)
    summary = {"label": "DEVELOPMENT", "kind": "e2e_wf_retrain_selftest", "dir": str(base),
               "driver_sha256": sha(ST.DRIVER), "selftest_sha256": sha(__file__),
               "gates": [{"name": n, "ok": o} for n, o in RESULTS], "passed": n_pass, "total": len(RESULTS),
               "wall_seconds": round(time.time() - t0, 1)}
    (base / "selftest_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\n{n_pass} of {len(RESULTS)} gates pass; {summary['wall_seconds']} s; {base / 'selftest_summary.json'}")
    if n_pass == len(RESULTS) and not A.keep:
        shutil.rmtree(base, ignore_errors=True)
        print(f"removed {base} (all pass; --keep keeps it)")
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
