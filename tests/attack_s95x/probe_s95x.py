#!/usr/bin/env python3
"""Attack s95x on the discovery-boundary refusal (s95a + fix pass s95c). Probes only.

Run: S95A_SCRATCH=/tmp/s95x_scratch python3 -u tests/attack_s95x/probe_s95x.py [NAME ...]
CPU only. Synthetic fixtures only (the boundary suite's F6/P and the random-screen suite's
2,000-row fixture). The real draw history is never opened. Nothing is committed.

Each probe prints BREAK (the claim fails), HELD (the claim survives the attempt) or INFO.
A BREAK probe asserts the attacker's expectation; it does not fix anything.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("S95A_SCRATCH", "/tmp/s95x_scratch")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, ROOT)

_spec = importlib.util.spec_from_file_location(
    "_db_suite", os.path.join(ROOT, "tests", "test_discovery_boundary.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
SCR = os.path.join(T.SCRATCH, "attack")
RESULTS = {}


def say(name, verdict, detail):
    RESULTS[name] = verdict
    print(f"{verdict:5s} {name}: {detail}", flush=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest_rows(vals):
    """A digest of a list of draw values, so two lists can be compared without printing one."""
    return sha(json.dumps(vals).encode())[:16]


def fresh():
    os.makedirs(SCR, exist_ok=True)
    os.environ.pop(T.EXTRA_ENV, None)


# ---------------------------------------------------------------------------------------
def probe_seam_full():
    """A1: the env seam names the full history under other bytes (trailing newline)."""
    fresh()
    db = T.db()
    raw = open(T.Ctx.f6, "rb").read()
    full2 = os.path.join(SCR, "f6_plus_newline.json")
    open(full2, "wb").write(raw + b"\n")              # same rows, other sha256
    extra = T.write_settings(os.path.join(SCR, "extra_full.json"), T.N6, sha(raw + b"\n"), T.N6)
    p = T.plan6(full2)                                 # default selection_end_max: holdout 4800
    d = T.domain6(full2, p)
    with T.committed_at(T.Ctx.syn_committed):         # mirrors the real file: P + source F6
        with T.env_extra(None):
            r0 = T.refused(lambda: db.enforce_screen_run(p, d, ""))
        with T.env_extra(extra):
            try:
                rec = db.enforce_screen_run(p, d, "")
                err = None
            except Exception as e:                                # noqa: BLE001
                rec, err = None, e
    if r0 and rec and rec["end_exclusive"] == T.N6 and rec["max_selection_index"] >= T.END:
        say("A1-SEAM-FULL", "BREAK",
            f"without the seam: refused ({r0[:70]}...); with {T.EXTRA_ENV} naming the same "
            f"6000 rows + one newline: PASSES, end_exclusive {rec['end_exclusive']}, "
            f"max_selection_index {rec['max_selection_index']}, max_window_index "
            f"{rec['max_window_index']} (committed end is {T.END})")
    else:
        say("A1-SEAM-FULL", "HELD", f"r0={r0!r} rec={rec!r} err={err!r}")


def probe_seam_slice():
    """A2: a 4402-row file whose draws are rows [1598, 6000) relabelled with the dates and
    sessions of rows [0, 4402): same row count as the prefix, other sha256."""
    fresh()
    db = T.db()
    rows = json.loads(open(T.Ctx.f6).read())
    relab = [{"date": rows[i]["date"], "session": rows[i]["session"],
              "draw": rows[i + (T.N6 - T.END)]["draw"]} for i in range(T.END)]
    past = sum(1 for i in range(T.END) if i + (T.N6 - T.END) >= T.END)
    path = T.write_rows(os.path.join(SCR, "relabelled_4402.json"), relab)
    p = T.planP(path)
    d = T.domain6(path, p)
    with T.committed_at(T.Ctx.syn_committed):
        with T.env_extra(None):
            r0 = T.refused(lambda: db.enforce_screen_run(p, d, ""))
        extra = T.write_settings(os.path.join(SCR, "extra_relab.json"), T.END,
                                 T.sha_of(path), T.END)
        with T.env_extra(extra):
            r1 = T.refused(lambda: db.enforce_screen_run(p, d, ""))
    say("A2a-RELABEL-NO-SEAM", "HELD" if r0 and "is not the history" in r0 else "BREAK",
        f"committed file only: {str(r0)[:90]}")
    say("A2b-RELABEL-SEAM", "BREAK" if r1 is None else "HELD",
        f"through {T.EXTRA_ENV}: {'PASSES' if r1 is None else r1[:90]}; {past} of {T.END} "
        f"graded/sieved values come from source rows >= {T.END}")


def probe_seam_ow():
    """A3: A1 end to end through MultiGPUCoordinator.optimize_window (random-screen stub
    harness: run context, search and save stubbed; nothing sieved). A synthetic committed
    file mirrors the real one: draw_history = first 1600 rows of the 2000-row fixture,
    source_history = the fixture."""
    fresh()
    R = T.rs()
    raw = open(T.Ctx.rs_fx, "rb").read()
    rows = json.loads(raw)
    pre = os.path.join(SCR, "rs_prefix_1600.json")
    T.write_rows(pre, rows[:1600])
    com = T.write_settings(os.path.join(SCR, "rs_committed_mirror.json"), 1600, T.sha_of(pre),
                           1600, source_history={"sha256": sha(raw), "record_count": 2000})
    full2 = os.path.join(SCR, "rs_full_plus_newline.json")
    open(full2, "wb").write(raw + b"\n")
    extra = T.write_settings(os.path.join(SCR, "rs_extra_full.json"), 2000, sha(raw + b"\n"),
                             2000)
    out = {}
    with T.committed_at(com):
        for label, ds, ex in (("source", T.Ctx.rs_fx, None), ("source+seam", T.Ctx.rs_fx, extra),
                              ("full2+seam", full2, extra)):
            with T.env_extra(ex):
                kw = T._ow_kw("bayes")
                kw["dataset_path"] = ds
                cap, exc = R._ow_capture(kw)
            out[label] = (cap["optimize"] is not None,
                          None if exc is None else f"{type(exc).__name__}: {str(exc)[:80]}",
                          None if cap["optimize"] is None else cap["optimize"]["scorer"])
    brk = (not out["source"][0] and not out["source+seam"][0] and out["full2+seam"][0]
           and out["full2+seam"][2] == "ScreenScorer")
    say("A3-SEAM-OPTIMIZE_WINDOW", "BREAK" if brk else "HELD", json.dumps(out))


def probe_plan_toctou():
    """B1: build_screen_plan hashes the dataset and then opens it again to parse it. A file
    replaced between the two reads gives a plan whose sha256 is the prefix's and whose draws
    are another file's; the boundary accepts it (it trusts plan.dataset_sha256)."""
    fresh()
    db = T.db()
    import utils.step1_screen as S
    rows = json.loads(open(T.Ctx.f6).read())
    relab = [{"date": rows[i]["date"], "session": rows[i]["session"],
              "draw": rows[i + (T.N6 - T.END)]["draw"]} for i in range(T.END)]
    X = os.path.join(SCR, "dataset_X.json")
    shutil.copyfile(T.Ctx.p, X)
    swap = T.write_rows(os.path.join(SCR, "swap_in.json"), relab)
    p_sha = T.sha_of(T.Ctx.p)
    p_draws = [r["draw"] for r in json.loads(open(T.Ctx.p).read())]
    real_sha = S.sha256_file
    state = {"done": False}

    def racing_sha(path):
        h = real_sha(path)
        if os.path.abspath(path) == X and not state["done"]:
            os.replace(swap, X)          # the writer wins the race after the hash
            state["done"] = True
        return h
    S.sha256_file = racing_sha
    try:
        from window_optimizer import step1_holdout_split_point
        plan = S.build_screen_plan("screen_hits", T.rs().ts().cfg(selection_end_max=3808,
                                   confirmation_blocks=T.CONF_P), X, T.OPTS,
                                   split_point_fn=step1_holdout_split_point,
                                   expected_sha256=p_sha)
    finally:
        S.sha256_file = real_sha
    d = T.domain6(T.Ctx.p, plan)
    with T.committed_at(T.Ctx.syn_committed), T.env_extra(None):
        r = T.refused(lambda: db.enforce_screen_run(plan, d, ""))
    same = digest_rows(plan._draws) == digest_rows(p_draws)
    say("B1-PLAN-HASH-THEN-PARSE", "BREAK" if (r is None and not same) else "HELD",
        f"plan.dataset_sha256 == prefix sha: {plan.dataset_sha256 == p_sha}; boundary: "
        f"{'PASSES' if r is None else r[:60]}; plan draws == prefix draws: {same} "
        f"(digest {digest_rows(plan._draws)} vs {digest_rows(p_draws)}). Needs a writer racing "
        f"the run start (THEORETICAL)")
    # what the miner side would do with the swapped file at trial time
    from miner.range_miner_worker import ResidueResolver, ResidueVerificationError
    try:
        ResidueResolver().resolve({"dataset_path": X, "window_size": 10, "window_anchor": 0,
                                   "generator_phase": 0, "dataset_sha256": p_sha})
        msg = "worker ACCEPTED the swapped file"
    except ResidueVerificationError as e:
        msg = f"worker refused: {str(e)[:60]}"
    say("B2-WORKER-PER-TRIAL-HASH", "HELD" if "refused" in msg else "BREAK", msg)


def probe_study_pruned():
    """C1: resume of a derived-anchor study that has only PRUNED trials (intermediate values
    from a non-screen run on any history) is accepted by the screen study check and tagged."""
    import optuna
    from optuna.distributions import IntDistribution
    from optuna.trial import TrialState, create_trial
    from utils.step1_screen import screen_study_check
    from utils.window_anchor_domain import (anchor_domain_study_check, anchor_domain_tag,
                                            ANCHOR_DOMAIN_STUDY_ATTR)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction="maximize")
    atag = anchor_domain_tag(True, True)
    st.set_user_attr(ANCHOR_DOMAIN_STUDY_ATTR, atag)
    for v in (5.0, 900.0):
        st.add_trial(create_trial(state=TrialState.PRUNED, params={"window_size": 8},
                                  distributions={"window_size": IntDistribution(2, 50)},
                                  intermediate_values={0: v}))
    run_tag = "screen_hits:abc|dataset_sha256=" + "1" * 64 + "|boundary_sha256=" + "2" * 64
    try:
        anchor_domain_study_check(st, atag, 2)
        screen_study_check(st, run_tag, 2)
        ok = True
    except Exception as e:                                        # noqa: BLE001
        ok, err = False, e
    say("C1-RESUME-PRUNED-ONLY", "BREAK" if ok else "HELD",
        ("accepted and tagged; TPE then reads the two PRUNED trials' intermediate values "
         "(THEORETICAL: needs a resumed study whose earlier trials were all pruned)")
        if ok else f"refused: {err}")


def probe_tool_paths():
    """D1-D3: the prefix tool's output and leftovers inside the repo."""
    fresh()
    tool = T.tool()
    rows = json.loads(open(T.Ctx.f6).read())
    pubdir = os.path.join(SCR, "pub")
    shutil.rmtree(pubdir, ignore_errors=True)
    ptr = T._pub(pubdir, rows)
    pre_sha = sha(json.dumps(rows[:T.END]).encode())
    st = T._tool_settings(os.path.join(SCR, "tool_settings.json"), rows, pre_sha)
    # D1: OUT inside the repo, a name the *.json ignore rule does not cover
    d = os.path.join(ROOT, "tests", "attack_s95x", "_probe_out")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    out = os.path.join(d, "discovery_prefix")
    try:
        rc, o, e = T._run_tool(out, ptr, st)
        ign = subprocess.run(["git", "-C", ROOT, "check-ignore", "-q", out]).returncode == 0
        stat = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", d],
                              capture_output=True, text=True).stdout.strip()
        say("D1-TOOL-OUT-IN-REPO", "BREAK" if rc == 0 and not ign else "HELD",
            f"rc={rc}; git-ignored={ign}; git status shows: {stat!r} (a real run would leave "
            f"4402 real draws as an untracked, addable file; THEORETICAL)")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    # D2: the temp name an interrupted run leaves is not covered by *.json either
    tmpname = os.path.join(ROOT, "x_prefix.json.tmp.12345")
    ign = subprocess.run(["git", "-C", ROOT, "check-ignore", "-q", tmpname]).returncode == 0
    say("D2-TOOL-TMP-NAME-IGNORED", "HELD" if ign else "INFO",
        f"'<out>.tmp.<pid>' git-ignored: {ign}")
    # D3: SIGKILL between the temp write and the link leaves the temp file behind
    code = ("import os,sys,signal; sys.path.insert(0,%r); import scripts.make_discovery_prefix "
            "as M; os.chmod=lambda *a: os.kill(os.getpid(), signal.SIGKILL); "
            "M.write_new(%r, b'[1,2,3]')" % (ROOT, os.path.join(SCR, "killed_out.json")))
    for f in os.listdir(SCR):
        if f.startswith("killed_out.json"):
            os.unlink(os.path.join(SCR, f))
    subprocess.run([sys.executable, "-c", code])
    left = sorted(f for f in os.listdir(SCR) if f.startswith("killed_out.json"))
    say("D3-TOOL-KILLED", "INFO" if left and "killed_out.json" not in left else "HELD",
        f"left behind after SIGKILL before the link: {left} (OUT itself never appears "
        f"partial; the temp file holds the bytes, mode 0644, not cleaned on the next run)")
    # D4: determinism and no overwrite (re-check of the READY's claim)
    o1, o2 = os.path.join(SCR, "t1.json"), os.path.join(SCR, "t2.json")
    for f in (o1, o2):
        if os.path.exists(f):
            os.chmod(f, 0o644)
            os.unlink(f)
    r1 = T._run_tool(o1, ptr, st)
    r2 = T._run_tool(o2, ptr, st)
    r3 = T._run_tool(o1, ptr, st)
    same = open(o1, "rb").read() == open(o2, "rb").read()
    say("D4-TOOL-SAME-BYTES-NO-OVERWRITE",
        "HELD" if r1[0] == 0 and r2[0] == 0 and r3[0] == 2 and same else "BREAK",
        f"rc {r1[0]},{r2[0]},rerun {r3[0]}; same bytes {same}")


def probe_outputs_record():
    """E1: what a reader of the run's saved outputs can see of the boundary."""
    import window_optimizer_integration_final as W
    import inspect
    src = inspect.getsource(W._attach_step1_screen_record)
    from utils.step1_screen import ScreenPlan
    rr = inspect.getsource(ScreenPlan.run_record)
    has = any(k in rr for k in ("end_exclusive", "boundary", "settings_file"))
    say("E1-SAVED-RECORD", "INFO" if not has else "HELD",
        "results['step1_screen'] = plan.run_record(), which carries no end_exclusive, "
        "boundary file path or boundary sha256; the per-trial 'step1_screen' attr uses "
        "plan.tag() (no boundary suffix). The boundary is in stdout and in the Optuna study "
        "attr only" if not has else src[:80])


PROBES = {"A1": probe_seam_full, "A2": probe_seam_slice, "A3": probe_seam_ow,
          "B1": probe_plan_toctou, "C1": probe_study_pruned, "D": probe_tool_paths,
          "E1": probe_outputs_record}


def main():
    T.setup()
    names = sys.argv[1:] or list(PROBES)
    for n in names:
        try:
            PROBES[n]()
        except Exception as e:                                    # noqa: BLE001
            import traceback
            say(n, "ERROR", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}")
    print("SUMMARY " + json.dumps(RESULTS, sort_keys=True))


if __name__ == "__main__":
    main()
