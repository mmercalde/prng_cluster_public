#!/usr/bin/env python3
"""
Item 6 lane A+B gates: the loop module (agents/watcher_loop.py) and its WATCHER hunks
(agents/watcher_agent.py: --loop*, --approve-loop/--reject-loop test hook, run_step _loop keyword,
WatcherConfig.progress_file). CPU only, synthetic draws only, no network, no GPU.

Plan: docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md; owner rulings 2026-11-30 (no manual approval;
Q12 yes); Beta X-ITEM6-PLAN R3 (four LIVE points are required gates here).

Run:  python3 -u tests/test_watcher_loop_lane_a.py                  all gates
      python3 -u tests/test_watcher_loop_lane_a.py --only G03        one gate (prefix)
      python3 -u tests/test_watcher_loop_lane_a.py --mutants         every mutant against its gate
      python3 -u tests/test_watcher_loop_lane_a.py --mutants MA03    some mutants

Harness. Step 6 is a fake that seals through the real pool_contract.append_sealed and journals its
child through the real StepHook; Chapter 13 is a stub process (this file, --c13-stub) that grades
with the real chapter_13_diagnostics.load_sealed_grading and writes lane G's result file shape
(tfm.c13.once_result.v1, draft read from the lane G worktree on 2026-11-30). Kill tests run the
loop in a child process (this file, --loop-child) and SIGKILL it. Lane D's normal-entry harness
covers the real Step 6 and the real WATCHER entry; this suite covers the loop's own logic.

Each assertion carries "[<gate id>]". Mutants are weakenings of the code under test applied from
memory (never written as .py). KILLED = the credited gate fails on its own tag and the mutated
text was found (hit counter > 0). Outputs under WL_SELFTEST_DIR (default <repo>/data/
watcher_loop_lane_a_selftest/<stamp>/); no .py is written there. Nothing here measures hit rate.
"""
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO = Path(__file__).resolve().parents[1]
CODE = Path(os.environ.get("WL_CODE_ROOT", REPO)).resolve()
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(CODE))
PY = sys.executable
THIS = str(Path(__file__).resolve())
BASELINE_REV = os.environ.get("WL_BASELINE_REV", "2eb65de")
WORK = Path(os.environ.get("WL_SELFTEST_DIR", REPO / "data" / "watcher_loop_lane_a_selftest"
                           / time.strftime("run_%Y%m%dT%H%M%S")))
MUTANT = os.environ.get("WL_MUTANT") or None
MUT_HITS = {"n": 0}

# ===================================================================== MUTANTS =============
# id: (file, [(old, new), ...], credited gate, description)
MUTANTS = {
    "MA01": ("agents/watcher_loop.py",
             [("        self.claim = WorkspaceClaim(self.ws).acquire(role)\n"
               "        try:\n            check_runs_dir(self.ws, runs_dir_arg)\n",
               "        self.ws.claim_path = os.path.join(runs_dir_arg or self.ws.runs_dir, CLAIM_NAME)\n"
               "        os.makedirs(os.path.dirname(self.ws.claim_path), exist_ok=True)\n"
               "        self.claim = WorkspaceClaim(self.ws).acquire(role)\n        try:\n")],
             "G01", "claim under --loop-runs-dir (plan v4 3.7a as written), no canonical check"),
    "MA02": ("agents/watcher_loop.py",
             [("        fd = os.open(self.ws.claim_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)\n",
               "        fd = os.open(self.ws.claim_path, os.O_RDWR | os.O_CREAT, 0o644); os.set_inheritable(fd, True)\n"),
              ("                                     close_fds=True)", "                                     close_fds=False)")],
             "G02", "claim fd inherited by the Chapter 13 child"),
    "MA03": ("agents/watcher_loop.py",
             [("        j = ChildJournal(os.path.join(cdir, \"children.jsonl\"))\n        key = j.intent(\"c13\", \"grade\", argv)",
               "        j = ChildJournal(os.path.join(cdir, \"unjournaled.jsonl\"))\n        key = j.intent(\"c13\", \"grade\", argv)")],
             "G03", "the Chapter 13 child is not journaled with the step children"),
    "MA04": ("agents/watcher_loop.py",
             [("            if (t.get(\"date\"), t.get(\"session\")) == (gd[\"date\"], gd[\"session\"]) and \\\n"
               "                    g.get(\"arm_id\") == ctx[\"primary_arm\"]:\n                hits.append(g)",
               "            if False:\n                hits.append(g)")],
             "G04", "a durable grade with no seal line (expected kind none) is not matched"),
    "MA05": ("agents/watcher_loop.py",
             [("        ap, _ = read_json(os.path.join(cdir, \"approval.json\"))\n        if ap is not None:\n"
               "            return self._reconcile_approval(cdir, ctx, ap)\n",
               "        ap, _ = read_json(os.path.join(cdir, \"approval.json\"))\n")],
             "G05", "approval records do not take precedence over generic rows"),
    "MA06": ("agents/watcher_loop.py",
             [("        if not any(e.get(\"step\") == 5 for e in done):", "        if True:")],
             "G05", "INTERRUPTED after a finished Step 5: cooldown not recorded"),
    "MA07": ("agents/watcher_loop.py",
             [("        sealed_state = COMPLETE_ABSTAINED_RECOVERED if cls == SEALED_ABSTAINED else COMPLETE_RECOVERED",
               "        sealed_state = COMPLETE_RECOVERED")],
             "G06", "an abstained seal recovered on the rejected/interrupted route loses its abstain state"),
    "MA08": ("agents/watcher_loop.py",
             [("    return {a: {\"kind\": \"abstain\" if v[0][\"abstain\"] else \"record\",",
               "    return {a: {\"kind\": \"record\",")],
             "G06", "abstain refs recorded as kind record"),
    "MA09": ("agents/watcher_loop.py",
             [("            if st in HANDING_STATES or st == ABANDONED_BEFORE_GRADE:",
               "            if st in HANDING_STATES or st in (ABANDONED_BEFORE_GRADE, STOPPED):")],
             "G07", "a STOPPED cycle is passed over"),
    "MA10": ("agents/watcher_loop.py",
             [("            req = fixture_request(fx[\"pinned_path\"] if fx else None, ctx[\"graded_draw\"])",
               "            req = fixture_request(fx[\"source\"] if fx else None, ctx[\"graded_draw\"])")],
             "G08", "the decision reads the fixture source, not the copy pinned before grading"),
    "MA11": ("agents/watcher_loop.py",
             [("        ok = (isinstance(dg, dict) and dg.get(\"state\") == \"ERROR_MISSING\"",
               "        ok = (dg is None and dg.get(\"state\") == \"ERROR_MISSING\"")],
             "G09", "plan v4 3.3(a) as written: genesis accepts only a null due grade"),
    "MA12": ("agents/watcher_loop.py",
             [("        ok = (isinstance(dg, dict) and dg.get(\"state\") == \"ERROR_MISSING\"\n"
               "              and dg.get(\"arm_id\") == ctx[\"primary_arm\"] and dg.get(\"ledger_line\") is None\n"
               "              and dg.get(\"newly_written\") is True)",
               "        ok = isinstance(dg, dict)")],
             "G09", "genesis accepts any due-grade state"),
    "MA13": ("agents/watcher_loop.py",
             [("                 \"ledger_line\": (dg.get(\"ledger_line\"), exp[\"ledger_line\"]),\n", "")],
             "G10", "the selected grade's ledger line is not compared"),
    "MA14": ("agents/watcher_loop.py",
             [("        if gr is not None:\n            rec[\"due_grade\"] = gr.get(\"due_grade\")\n", "")],
             "G10", "cycle.json drops the actual due-grade state and reason (L24)"),
    "MA15": ("agents/watcher_agent.py",
             [("                    cmd.extend(str(int(v)) for v in value)", "                    cmd.append(str(value))")],
             "G11", "loop list encoded with str() (one token)"),
    "MA16": ("agents/watcher_loop.py",
             [("            if err == PC.OPEN_TAIL or (after is not None and lineno > after):\n"
               "                unexplained.append({\"ledger_line\": lineno, \"error\": err})\n", "")],
             "G12", "only parsed records counted: an open tail or torn row is not classified"),
    "MA17": ("agents/watcher_loop.py",
             [("    whole = (not unexplained and all(len(v) == 1 and v[0][\"receipt\"] for v in per_arm.values()))",
               "    whole = (not unexplained and all(len(v) == 1 for v in per_arm.values()))")],
             "G12", "a ledger line without a receipt counted as sealed"),
    "MA18": ("agents/watcher_loop.py",
             [("                if not st[\"ends_newline\"]:\n", "                if False:\n")],
             "G13", "an open tail before the seal is not classified (seal over it)"),
    "MA19": ("agents/watcher_loop.py",
             [("    if crossed:\n        raise LoopRefusal(\"STREAM_CROSSED\", \"; \".join(crossed))",
               "    if False:\n        raise LoopRefusal(\"STREAM_CROSSED\", \"; \".join(crossed))")],
             "G14", "entry arguments of another stream accepted"),
    "MA20": ("agents/watcher_loop.py",
             [("    if [p for p in used if p != ws.known_log]:", "    if False:")],
             "G14", "a ledger with records and no stream binding accepted"),
    "MA21": ("agents/watcher_loop.py",
             [("    if ctx[\"c13_interface\"][\"audit_only\"]:\n        a += [C13_FLAG_REQUESTS",
               "    if False:\n        a += [C13_FLAG_REQUESTS")],
             "G15", "the loop does not turn on Chapter 13 audit-only requests"),
    "MA22": ("agents/watcher_loop.py",
             [("        if not ctx[\"c13_interface\"][\"audit_only\"]:\n            return \"actionable_request_created\", {\"outcome\": outcome}\n", "")],
             "G15", "fallback: an actionable request written during the cycle is not a stop"),
    "MA23": ("agents/watcher_loop.py",
             [("    if outcome not in C13_ALLOWED_OUTCOMES:", "    if False:")],
             "G16", "an unknown or proposal-branch outcome treated as [6]"),
    "MA24": ("agents/watcher_loop.py",
             [("        assert_no_live_children(self.ws, cdir)\n        ctx, err = read_json(os.path.join(cdir, \"context.json\"))",
               "        ctx, err = read_json(os.path.join(cdir, \"context.json\"))"),
              # [ITEM6 sync] the start-time copy of the same check (run(), before the --help probe)
              ("                assert_no_live_children(self.ws, _c0)\n", "                pass\n")],
             "G17", "reconcile and run() start without the child liveness check (approval pid only)"),
    "MA25": ("agents/watcher_loop.py",
             [("        if pend.get(\"request_id\") != request_id:", "        if False:")],
             "G18", "the approval request id is not checked"),
    "MA26": ("agents/watcher_loop.py",
             [("    bad = [k for k in seal_k if k < 1 or k > pool_size]", "    bad = []")],
             "G19", "seal_k range not checked before the calls"),
    "MA27": ("agents/watcher_loop.py",
             [("                                          self.pool_size)\n            load_checkpoint(self.ws)\n",
               "                                          self.pool_size)\n")],
             "G20", "no checkpoint preflight (refused only after a cycle dir is written)"),
    "MA28": ("agents/watcher_agent.py",
             [("                if _loop is not None and key in _loop.list_keys and isinstance(value, list):",
               "                if key in (\"seal_k\",) and isinstance(value, list):")],
             "G21", "list encoding applied outside the loop (default argv changes)"),
    "MA29": ("agents/watcher_agent.py",
             [("    progress_file: str = \"/tmp/cluster_progress.json\"", "    progress_file: str = \"/tmp/cluster_progress_loop.json\"")],
             "G21", "default progress path changed"),
    "MA30": ("agents/watcher_agent.py",
             [("        if _lh is not None:\n            _lh.started(_lk, process.pid)\n", "")],
             "G22", "the child's pid and start time are not journaled after Popen"),
    # [ITEM6 diag level] owner ruling 2026-11-30 evening item 1: the loop passes diagnostics_level full
    "MA40": ("agents/watcher_loop.py",
             [(",\n             \"diagnostics_level\": LOOP_DIAGNOSTICS_LEVEL}", "}")],
             "G40", "the loop does not pass diagnostics_level (pass-through removed)"),
    "MA41": ("agents/watcher_loop.py",
             [("LOOP_DIAGNOSTICS_LEVEL = \"full\"", "LOOP_DIAGNOSTICS_LEVEL = \"legacy\"")],
             "G40", "the loop passes legacy instead of full"),
    # [ITEM6 fix B1/N4/N5] attack s26c (docs/drafts/item6_v1/READY_ITEM6_FIX_B1_N4_N5_20261130.md)
    "MA42": ("agents/watcher_loop.py",
             [("            validate_steps(r.get(\"steps\") or [])\n            return r",
               "            return r")],
             "G41", "B1: the pinned fixture's step list is not checked when the decision reads it"),
    "MA43": ("agents/watcher_loop.py",
             [("        bad.update(decision_unbound(ctx, dec, self.ws.marker))    # attack s26e R1: one check\n", "")],
             "G42", "B1/R1: approve() (via _pending_unbound) runs the decision's list without checking it"),
    "MA44": ("agents/watcher_loop.py",
             [("    require_execution_set(marker)\n    return Workspace(root, marker)",
               "    return Workspace(root, marker)")],
             "G43", "N4: load_workspace accepts a marker without execution_set_nodes"),
    "MA45": ("agents/watcher_loop.py",
             [("            require_execution_set(self.ws.marker)      # attack s26c N4: not only in load_workspace\n", "")],
             "G43", "N4: run()/approve() start without checking the marker's execution set"),
    "MA46": ("agents/watcher_loop.py",
             [("            require_step5_diagnostics_declared(self.ws)    # attack s26c N5, before any child\n", "")],
             "G44", "N5: the loop starts when reinforcement.json does not declare diagnostics_level"),
    "MA47": ("agents/watcher_loop.py",
             [("                require_step5_diagnostics_declared(self.ws)    # attack s26c N5\n",
               "                pass\n")],
             "G44", "N5: approve() runs when reinforcement.json does not declare diagnostics_level"),
    # [ITEM6 fix R1/N-a/N-c] attack s26e (docs/drafts/item6_v1/READY_ITEM6_FIX_R1_NA_NC_20261130.md)
    "MA50": ("agents/watcher_loop.py",
             [("        if self._decision_refused(cdir, ctx, dec):         # attack s26e R1 (resume 'run', reject)\n            return 1\n", "")],
             "G45", "R1: _advance runs a saved decision without the binding check"),
    "MA51": ("agents/watcher_loop.py",
             [("        if self._decision_refused(cdir, ctx, dec):         # attack s26e R1 (resume 'pending')\n            return None\n", "")],
             "G45", "R1: write_pending writes a pending.json for an unchecked decision"),
    "MA52": ("agents/watcher_loop.py",
             [("        bad[\"decision_sha256_recomputed\"] = \"decision.json does not hash to its digest\"\n    if ctx.get", "        pass\n    if ctx.get")],
             "G45", "R1: decision.json is not re-hashed"),
    "MA53": ("agents/watcher_loop.py",
             [("        bad[\"context_sha256_recomputed\"] = \"context.json does not hash to its digest\"\n    if dec.get", "        pass\n    if dec.get")],
             "G45", "R1/N-b: context.json is not re-hashed"),
    "MA54": ("agents/watcher_loop.py",
             [("        bad[\"decision_context_sha256\"] = ", "        _x = ")],
             "G45", "R1: the decision need not name this context"),
    "MA55": ("agents/watcher_loop.py",
             [("        bad[\"decision_cycle_id\"] = ", "        _x = ")],
             "G45", "R1: the decision need not name this cycle"),
    "MA56": ("agents/watcher_loop.py",
             [("        validate_steps(steps if isinstance(steps, list) else [])\n", "")],
             "G45", "R1: the saved list is not validated"),
    "MA57": ("agents/watcher_loop.py",
             [("        if dec.get(\"needs_approval\") is not True and steps != [6]:", "        if False:")],
             "G45", "R1: a decision without approval may carry more than [6]"),
    "MA58": ("agents/watcher_loop.py",
             [("        bad[\"params_execution_set_nodes\"] = ", "        _x = ")],
             "G45", "N-b: a re-hashed context without the execution set is accepted"),
    "MA59": ("agents/watcher_loop.py",
             [("        bad[\"params_diagnostics_level\"] = ", "        _x = ")],
             "G45", "N-c (ii): a re-hashed context with another diagnostics level is accepted"),
    "MA60": ("agents/watcher_loop.py",
             [("            require_step1_execution_set_declared(self.ws)   # attack s26e N-a, before any child\n", "")],
             "G46", "N-a: start does not check the Step 1 manifest declares execution_set_nodes"),
    "MA61": ("agents/watcher_loop.py",
             [("                require_step5_diagnostics_declared(self.ws)\n                why = step5_argv_problem(argv)",
               "                why = step5_argv_problem(argv)")],
             "G47", "N-c (i): the step hook does not re-check the Step 5 declaration"),
    "MA62": ("agents/watcher_loop.py",
             [("                why = step5_argv_problem(argv)\n", "                why = None\n")],
             "G47", "N-c (i): the step hook does not check Step 5's argv"),
}


class Missing(Exception):
    pass


class SimKill(BaseException):
    """A simulated process death inside a fake step (not caught by the loop's handlers)."""


def check(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _load_from_source(rel, modname):
    path = CODE / rel
    if not path.is_file():
        raise Missing(f"{path} does not exist")
    src = path.read_text(encoding="utf-8")
    m = MUTANTS.get(MUTANT)
    if m and m[0] == rel:
        for old, new in m[1]:
            if old in src:
                MUT_HITS["n"] += 1
                src = src.replace(old, new, 1)
    mod = types.ModuleType(modname)
    mod.__file__ = str(path)
    sys.modules[modname] = mod
    exec(compile(src, str(path) + ("@mutant" if m and m[0] == rel else ""), "exec"), mod.__dict__)
    return mod


_MODS = {}


def WL():
    if "wl" not in _MODS:
        __import__("agents")
        _MODS["wl"] = _load_from_source("agents/watcher_loop.py", "agents.watcher_loop")
        sys.modules["agents"].watcher_loop = _MODS["wl"]
    return _MODS["wl"]


def WA():
    if "wa" not in _MODS:
        try:
            WL()
        except Missing:
            pass                 # base code: WATCHER without the loop module (red-on-old runs)
        _MODS["wa"] = _load_from_source("agents/watcher_agent.py", "agents.watcher_agent")
    return _MODS["wa"]


def PC():
    import pool_contract
    return pool_contract


# ===================================================================== fixture =============
START = ("2001-03-01", "midday")


def make_rows(n, seed=7):
    rng = random.Random(seed)
    k, out = START, []
    for _ in range(n):
        out.append({"date": k[0], "session": k[1], "draw": rng.randrange(1000)})
        k = PC().next_draw_key(k)
    return out


def _stamp(t=None):
    t = t if t is not None else time.time()
    return time.strftime("%Y%m%dT%H%M%S", time.gmtime(t)) + f"{int((t % 1) * 1e6):06d}"


def publish(pubdir, rows, predecessor=None, lineage="wl-lane-a", t=None):
    pubdir.mkdir(parents=True, exist_ok=True)
    body = json.dumps(rows).encode()
    sha = sha256_bytes(body)
    t = t if t is not None else time.time()
    vid = f"daily3-{_stamp(t)}Z-{sha[:12]}"
    (pubdir / f"{vid}.json").write_bytes(body)
    ptr = {"manifest_schema_version": 1, "version_id": vid, "filename": f"{vid}.json",
           "sha256": sha, "size_bytes": len(body), "record_count": len(rows),
           "published_utc": utc_iso(t),
           "dataset_lineage_id": lineage, "predecessor_sha256": predecessor,
           "first_draw": {"date": rows[0]["date"], "session": rows[0]["session"]},
           "last_draw": {"date": rows[-1]["date"], "session": rows[-1]["session"]}}
    tmp = pubdir / ".ptr.tmp"
    tmp.write_text(json.dumps(ptr, indent=2))
    os.replace(tmp, pubdir / "daily3_current.json")
    return sha, vid


def utc_iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int((t % 1) * 1e6):06d}Z"


def make_checkpoint(ws_root, rows_n=30, tag="a"):
    d = ws_root / "ckpt" / tag
    (d / "models").mkdir(parents=True, exist_ok=True)
    scored = [{"seed": 1000 + i, "features": {"f": i}} for i in range(rows_n)]
    sp = d / "survivors_with_scores.json"
    sp.write_text(json.dumps(scored))
    ssha = sha256_bytes(sp.read_bytes())
    side = {"data_context": {"training_input": {"schema": "tfm.step5.training_input.v1",
                                                 "file": sp.name, "file_sha256": ssha,
                                                 "rows": rows_n}}}
    sd = d / "models" / "best_model.meta.json"
    sd.write_text(json.dumps(side))
    mp = d / "models" / "best_model.cbm"
    mp.write_bytes(b"synthetic-model-" + tag.encode())
    ck = {"schema": WL().SCHEMA_CHECKPOINT, "origin": "imported", "cycle_id": None,
          "scored": {"path": str(sp), "sha256": ssha, "rows": rows_n},
          "sidecar": {"path": str(sd), "sha256": sha256_bytes(sd.read_bytes())},
          "model": {"path": str(mp), "sha256": sha256_bytes(mp.read_bytes())}}
    (ws_root / "loop_runs").mkdir(exist_ok=True)
    (ws_root / "loop_runs" / "training_checkpoint.json").write_text(json.dumps(ck, indent=2))
    return ck


def make_ws(name, n_rows=40, checkpoint=True, stream_id=None):
    root = (WORK / name).resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    pub, led = root / "pub", root / "ledger"
    led.mkdir()
    rows = make_rows(n_rows + 6)
    sha, vid = publish(pub, rows[:n_rows], t=time.time() - 3600)
    marker = {"schema": WL().SCHEMA_WORKSPACE, "mode": "replay", "workspace": str(root),
              "stream": {"stream_id": stream_id or f"stream-{name}",
                         "watch_pointer": str(pub / "daily3_current.json"),
                         "ledger_dir": str(led)},
              # [ITEM6 fix N4] the explicit local-only set make_loop_workspace.py writes (default)
              "execution_set_nodes": "localhost"}
    (root / "loop_workspace.json").write_text(json.dumps(marker, indent=2))
    (root / "agent_manifests").mkdir()
    shutil.copy(CODE / "agent_manifests" / "prediction.json", root / "agent_manifests")
    # [ITEM6 fix N5] Step 5's manifest with diagnostics_level declared (the owner fragment's value),
    # as make_loop_workspace.py --manifest-fragments makes it
    rman = json.loads((CODE / "agent_manifests" / "reinforcement.json").read_text())
    rman.setdefault("default_params", {}).setdefault("diagnostics_level", "full")
    (root / "agent_manifests" / "reinforcement.json").write_text(json.dumps(rman, indent=2))
    # [ITEM6 fix N-a] Step 1's manifest declaring execution_set_nodes (null), as
    # scripts/make_loop_workspace.py create does (_merge_default_params, STEP1_MANIFEST)
    wman = json.loads((CODE / "agent_manifests" / "window_optimizer.json").read_text())
    wman.setdefault("default_params", {}).setdefault("execution_set_nodes", None)
    (root / "agent_manifests" / "window_optimizer.json").write_text(json.dumps(wman, indent=2))
    if checkpoint:
        make_checkpoint(root)
    return {"root": root, "pub": pub, "led": led, "rows": rows, "n": n_rows, "sha": sha,
            "vid": vid}


def publish_next(f, known_first=True, gap=False):
    """Publish the successor version holding one more draw. known_first: write the outcome-known
    line for the new target before the publication (K1, K5 in order)."""
    prev_sha = sha256_bytes((f["pub"] / json.load(open(f["pub"] / "daily3_current.json"))
                             ["filename"]).read_bytes())
    f["n"] += 2 if gap else 1
    rows = f["rows"][:f["n"]]
    k = (rows[-1]["date"], rows[-1]["session"])
    now = time.time()
    if known_first:
        PC().append_outcome_known(str(f["led"] / "outcome_known.jsonl"), [k], utc_iso(now),
                                  source="wl-selftest", run_id="wl")
        time.sleep(0.01)
        f["sha"], f["vid"] = publish(f["pub"], rows, predecessor=prev_sha, t=now + 1.0)
    else:
        f["sha"], f["vid"] = publish(f["pub"], rows, predecessor=prev_sha, t=now)
        time.sleep(0.01)
        PC().append_outcome_known(str(f["led"] / "outcome_known.jsonl"), [k], utc_iso(now + 5.0),
                                  source="wl-selftest", run_id="wl")
    return f


class Cfg:
    def __init__(self, root):
        self.force_steps = set()
        self.halt_file = str(root / "HALT")
        self.progress_file = "/nonexistent/unset"


class FakeWatcher:
    """run_step(step, params, _loop=hook). Step 6 seals through pool_contract.append_sealed and
    journals a real child through the hook. Modes per step in self.modes."""

    def __init__(self, root, modes=None):
        self.config = Cfg(root)
        self.root = root
        self.modes = dict(modes or {})
        self.calls = []

    def run_step(self, step, params, _loop=None):
        self.calls.append((step, dict(params)))
        mode = self.modes.get(step, "ok")
        argv = ["python3", f"step{step}.py"]
        for k, v in params.items():
            if isinstance(v, list) and _loop is not None and k in _loop.list_keys:
                argv += [f"--{k.replace('_', '-')}"] + [str(int(x)) for x in v]
            else:
                argv += [f"--{k.replace('_', '-')}", str(v)]
        sleep_s = "0"
        if isinstance(mode, str) and mode.startswith("sleep:"):
            sleep_s, mode = mode.split(":")[1], "ok"
        key = _loop.intent(step, argv) if _loop is not None else None
        if mode == "intent_only":
            raise SimKill("killed between intent and pid")
        p = subprocess.Popen(["sleep", sleep_s], start_new_session=True)
        if _loop is not None:
            _loop.started(key, p.pid)
        rc = p.wait()
        if step == 5:
            self._step5()
        rc = 0
        if step == 6:
            rc = self._step6(params, mode)
        if _loop is not None:
            _loop.ended(key, rc)
        return {"success": rc == 0, "return_code": rc} if rc else {"success": True}

    def _step5(self):
        sp = self.root / "survivors_with_scores.json"
        sp.write_text(json.dumps([{"seed": 5000 + i, "features": {"g": i}} for i in range(25)]))
        md = self.root / "models" / "reinforcement"
        md.mkdir(parents=True, exist_ok=True)
        (md / "best_model.meta.json").write_text(json.dumps({"data_context": {"training_input": {
            "schema": "tfm.step5.training_input.v1", "file": sp.name,
            "file_sha256": sha256_bytes(sp.read_bytes()), "rows": 25}}}))
        (md / "best_model.cbm").write_bytes(b"retrained")

    def _records(self, params, abstain=False, sha_override=None):
        P = PC()
        hist = params["lottery_history"]
        rows = P.load_rows(hist)
        dsha = sha_override or P.sha256_file(hist)
        vid = Path(hist).name[:-5]
        side = Path(params["models_dir"]) / "best_model.meta.json"
        w2 = {"training_input_binding": {"scored_file_sha256": P.sha256_file(params["survivors_scored"])},
              "sidecar_sha256": P.sha256_file(side)}
        recs = []
        for k in params["seal_k"]:
            pool = [(i * 37 + 7) % 1000 for i in range(k)]
            recs.append(P.build_pool_record(
                arm_id=f"step6_k{k}", settings={"selftest": "wl"}, dataset_sha256=dsha,
                history_rows=rows, target_date=params["target_date"],
                target_session=params["target_session"], pool=[] if abstain else pool,
                abstain=abstain, abstain_reason="signal_gate" if abstain else None,
                k_requested=k, dataset_version_id=vid, extra={"w2_input": w2}))
        return recs

    def _step6(self, params, mode):
        P = PC()
        led = params["seal_pool_ledger"]
        if mode == "fail":
            return 1
        if mode in ("ok", "ok_then_kill"):
            P.append_sealed(led, self._records(params))
            if mode == "ok_then_kill":
                raise SimKill("after seal, before cycle.json")
            return 0
        if mode in ("abstain", "abstain_then_kill"):
            P.append_sealed(led, self._records(params, abstain=True))
            if mode == "abstain_then_kill":
                raise SimKill("after abstained seal")
            return 3
        if mode == "foreign":
            P.append_sealed(led, self._records(params, sha_override="f" * 64))
            return 0
        lines = [json.dumps(r, sort_keys=True, separators=(",", ":")).encode() for r in
                 self._records(params)]
        with open(led, "ab") as f:
            if mode == "cut_inside_first_row":
                f.write(lines[0][:len(lines[0]) // 2])
            elif mode == "cut_before_newline":
                f.write(lines[0])
            elif mode in ("ledger_no_receipts", "some_receipts"):
                f.write(b"".join(x + b"\n" for x in lines))
            f.flush()
            os.fsync(f.fileno())
        if mode == "some_receipts":
            n0 = 0
            P.append_records(P.receipts_path(led), [{
                "schema": P.SCHEMA_SEAL_RECEIPT, "ledger_line": n0 + 1,
                "line_sha256": sha256_bytes(lines[0]), "record_sha256": None,
                "durable_utc": P.utc_now_z()}])
        raise SimKill(mode)


C13_STUB = [PY, "-u", THIS, "--c13-stub"]


class Env:
    """Set stub environment variables for one block."""

    def __init__(self, **kw):
        self.kw = {k: (json.dumps(v) if not isinstance(v, str) else v) for k, v in kw.items()}

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kw}
        os.environ.update(self.kw)

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def runner(f, watcher=None, **kw):
    W = WL()
    ws = W.load_workspace(str(f["root"]))
    kw.setdefault("primary_k", 20)
    kw.setdefault("c13_cmd", C13_STUB)
    kw.setdefault("out", lambda *_a: None)
    return W.LoopRunner(watcher or FakeWatcher(f["root"]), ws, **kw)


def run_loop(f, watcher=None, args=(), **kw):
    """In-process --loop; returns (rc or refusal code, watcher). SimKill is returned as 'KILLED'."""
    cwd = os.getcwd()
    os.chdir(f["root"])
    w = watcher or FakeWatcher(f["root"])
    try:
        return runner(f, w, **kw).run(*args), w
    except WL().LoopRefusal as e:
        return e.code, w
    except SimKill:
        return "KILLED", w
    except Exception as e:  # noqa: BLE001 — an unexpected crash is a result the gate judges
        return f"EXC:{type(e).__name__}:{str(e)[:120]}", w
    finally:
        os.chdir(cwd)


def cycles(f):
    d = f["root"] / "loop_runs"
    return sorted(p for p in d.iterdir() if p.is_dir() and p.name.startswith("cyc_")) if d.is_dir() else []


def jread(p):
    return json.loads(Path(p).read_text())


def last_cycle(f):
    cs = cycles(f)
    return cs[-1] if cs else None


def cycle_state(f):
    c = last_cycle(f)
    return jread(c / "cycle.json") if c and (c / "cycle.json").is_file() else None


def tree_hash(root, exclude=()):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and not any(x in str(p) for x in exclude):
            h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def c13_intents(cdir):
    return [o for o in WL().read_jsonl(cdir / "children.jsonl")
            if o.get("event") == "intent" and o.get("kind") == "c13"]


def child_loop(f, spec, env_extra=None):
    """Start --loop-child in a separate process (own session); returns the Popen."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.update(env_extra or {})
    spec = dict(spec, root=str(f["root"]))
    return subprocess.Popen([PY, "-u", THIS, "--loop-child", json.dumps(spec)], env=env,
                            cwd=str(f["root"]), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True)


def wait_for(cond, timeout=60.0, step=0.05):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(step)
    return False


def kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def journal_pids(cdir, kind=None, step=None):
    out = []
    for e in WL().child_states(cdir / "children.jsonl").values():
        if (kind is None or e.get("kind") == kind) and (step is None or e.get("step") == step) \
                and e.get("pid"):
            out.append(e["pid"])
    return out


def stub_pids(root):
    """Grade-stub processes whose cwd is the workspace, found in /proc (not from the journal)."""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes()
            cwd = os.readlink(str(d / "cwd"))
        except OSError:
            continue
        if b"--c13-stub" in cmd and os.path.realpath(cwd) == str(root):
            out.append(int(d.name))
    return out


def fixture_file(f, steps, request_id="req-1", graded=None):
    g = graded or {"date": f["rows"][f["n"] - 1]["date"], "session": f["rows"][f["n"] - 1]["session"]}
    p = f["root"] / "fixture.json"
    p.write_text(json.dumps({"schema": WL().SCHEMA_FIXTURE, "requests": [
        {"request_id": request_id, "graded_draw": g, "steps": steps}]}))
    return str(p)


def approve(f, cycle_id, request_id, watcher=None):
    cwd = os.getcwd()
    os.chdir(f["root"])
    try:
        r = runner(f, watcher or FakeWatcher(f["root"]))
        return r.approve(cycle_id, request_id)
    except WL().LoopRefusal as e:
        return e.code
    except SimKill:
        return "KILLED"
    finally:
        os.chdir(cwd)


def reject(f, cycle_id, request_id):
    cwd = os.getcwd()
    os.chdir(f["root"])
    try:
        return runner(f).reject(cycle_id, request_id, "selftest")
    except WL().LoopRefusal as e:
        return e.code
    finally:
        os.chdir(cwd)


# ===================================================================== gates =============
def g01_claim_fixed_path():
    """R3 Q1 / L44: differing --loop-runs-dir in one workspace cannot take two claims."""
    f = make_ws("g01")
    other = f["root"] / "other_runs"
    holder = child_loop(f, {"mode": "hold_claim", "runs_dir": None, "seconds": 30})
    try:
        check(wait_for(lambda: (f["root"] / "HOLDING").exists() or holder.poll() is not None, 30),
              "G01", "holder did not start")
        if holder.poll() is not None:
            check(False, "G01", f"holder exited: {holder.stdout.read()[-400:]}")
        before = tree_hash(f["root"], exclude=(".loop_workspace.claim", "HOLDING"))
        rc, w = run_loop(f, args=(None, None, str(other)))
        check(rc == "WORKSPACE_BUSY", "G01", f"second start with another runs dir: {rc}")
        check(tree_hash(f["root"], exclude=(".loop_workspace.claim", "HOLDING")) == before, "G01",
              "the refused start wrote something")
    finally:
        kill_group(holder.pid)
        holder.wait()
    rc, _ = run_loop(f, args=(None, None, str(other)))
    check(rc == "RUNS_DIR_NOT_CANONICAL", "G01", f"a non-canonical runs dir: {rc}")
    return "claim fixed; runs dir checked"


def g02_claim_not_inherited():
    """L44: a child the holder started does not hold the claim after the holder exits."""
    f = make_ws("g02")
    p = child_loop(f, {"mode": "loop"}, {"STUB_SLEEP_BEFORE": "30"})
    try:
        check(wait_for(lambda: last_cycle(f) is not None and bool(journal_pids(last_cycle(f), "c13")), 60),
              "G02", "grade child did not start")
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        c13 = journal_pids(last_cycle(f), "c13")[0]
        check(WL().pid_alive(c13, None), "G02", "grade child should still live")
        W = WL()
        ws = W.load_workspace(str(f["root"]))
        try:
            cl = W.WorkspaceClaim(ws).acquire("probe")
            cl.release()
            got = "ACQUIRED"
        except W.LoopRefusal as e:
            got = e.code
        check(got == "ACQUIRED", "G02", f"claim still held after the holder died (by its child): {got}")
    finally:
        for pid in journal_pids(last_cycle(f), "c13") if last_cycle(f) else []:
            kill_group(pid)
        kill_group(p.pid)
    return "child does not hold the claim"


def g03_c13_child_journaled():
    """R3 Q1 / L43 extended: kill the parent during grading; a restart while the grade child
    lives starts no second grader and changes no record."""
    f = make_ws("g03")
    p = child_loop(f, {"mode": "loop"}, {"STUB_SLEEP_BEFORE": "40"})
    c13 = None
    try:
        check(wait_for(lambda: bool(stub_pids(f["root"])), 60), "G03", "grade child did not start")
        time.sleep(0.3)
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        cdir = last_cycle(f)
        c13 = stub_pids(f["root"])[0]
        before = tree_hash(f["root"], exclude=(".loop_workspace.claim", "refusals.jsonl"))
        rc, w = run_loop(f)
        check(rc == "CHILD_STILL_RUNNING", "G03", f"restart while the grade child lives: {rc}")
        check(len(c13_intents(cdir)) == 1, "G03", f"a second grader was started: {len(c13_intents(cdir))}")
        check(tree_hash(f["root"], exclude=(".loop_workspace.claim", "refusals.jsonl")) == before,
              "G03", "the refused restart changed a record")
        kill_group(c13)
        check(wait_for(lambda: not WL().pid_alive(c13, None), 10), "G03", "child did not die")
        rc2, w2 = run_loop(f)
        check(rc2 == 0 and cycle_state(f)["state"] == "COMPLETE", "G03",
              f"after the child died (no grade durable) the cycle re-grades and completes: {rc2} "
              f"{cycle_state(f)}")
    finally:
        if c13:
            kill_group(c13)
        kill_group(p.pid)
    return "grade child journaled"


def g04_grade_call_recovery_none():
    """R3 Q1: a durable grade with expected_seal none (genesis) is found by pinned version, due
    target and primary arm: STOPPED grade_without_decision, Chapter 13 not re-run."""
    f = make_ws("g04")
    p = child_loop(f, {"mode": "loop"}, {"STUB_SLEEP_AFTER_GRADE": "40"})
    c13 = None
    try:
        gp = f["led"] / "pool_grades.jsonl"
        check(wait_for(lambda: gp.is_file() and gp.stat().st_size > 0, 60), "G04", "no grade written")
        cdir = last_cycle(f)
        c13 = journal_pids(cdir, "c13")[0]
        os.kill(p.pid, signal.SIGKILL)
        kill_group(c13)
        p.wait()
        check(wait_for(lambda: not WL().pid_alive(c13, None), 10), "G04", "child did not die")
        check(not (cdir / "c13_result.json").exists(), "G04", "fixture: the result must be absent")
        rc, w = run_loop(f)
        cy = cycle_state(f)
        check(cy and cy["state"] == "STOPPED" and cy["reason"] == "grade_without_decision", "G04",
              f"expected STOPPED grade_without_decision, got {rc} {cy and (cy['state'], cy['reason'])}")
        check(len(c13_intents(cdir)) == 1, "G04", "Chapter 13 was re-run")
        check(cy["due_grade"][0]["state"] == "ERROR_MISSING", "G04", f"durable grade kept: {cy['due_grade']}")
    finally:
        if c13:
            kill_group(c13)
        kill_group(p.pid)
    return "grade_without_decision on kind none"


def _waiting(f, steps, request_id="req-1"):
    fx = fixture_file(f, steps, request_id)
    rc, w = run_loop(f, fixture=fx)
    cdir = last_cycle(f)
    check(rc == 0 and (cdir / "pending.json").is_file(), "FIX", f"fixture cycle not waiting: {rc}")
    return cdir, fx


def g05_approval_precedence():
    """R3 Q1: an approval RUNNING with a dead process and a durable seal is reconciled through the
    approval route (INTERRUPTED, cooldown written when Step 5 had finished), not a generic row."""
    f = make_ws("g05")
    cdir, fx = _waiting(f, [5, 6])
    p = child_loop(f, {"mode": "approve", "cycle": cdir.name, "request_id": "req-1",
                       "modes": {"6": "ok_then_kill"}})
    out = p.communicate(timeout=120)[0].decode(errors="replace")
    ap = jread(cdir / "approval.json")
    check(ap["state"] == "RUNNING", "G05", f"fixture: approval should be left RUNNING: {ap['state']} {out[-300:]}")
    check(not (f["root"] / ".chapter13_cooldown_state.json").exists(), "G05", "fixture: no cooldown yet")
    rc, w = run_loop(f, fixture=fx)
    check((cdir / "cycle.json").is_file(), "G05", f"no terminal cycle record after the restart: {rc}")
    ap = jread(cdir / "approval.json")
    cy = jread(cdir / "cycle.json")
    check(ap["state"] == "INTERRUPTED", "G05", f"approval record: {ap['state']}")
    check(cy["state"] == "COMPLETE_RECOVERED" and cy.get("approval") == "INTERRUPTED", "G05",
          f"cycle: {cy['state']} approval={cy.get('approval')}")
    check(ap.get("cooldown") == "recorded_by_recovery", "G05", f"cooldown disposition {ap.get('cooldown')}")
    cd = jread(f["root"] / ".chapter13_cooldown_state.json")
    check(cd["runs_since_retrain"] == 0 and cd["last_retrain_at"], "G05", f"cooldown {cd}")
    check(not any(c[0] == 6 for c in w.calls), "G05", "Step 6 re-run on recovery")
    return "INTERRUPTED + cooldown + COMPLETE_RECOVERED"


def g06_abstain_refs():
    """R3 Q1 / L31(f): COMPLETE_ABSTAINED_RECOVERED and abstain refs kept on the plain, rejected
    and interrupted routes; the next cycle accepts the ABSTAINED grade."""
    f = make_ws("g06")
    rc, w = run_loop(f, FakeWatcher(f["root"], {6: "abstain_then_kill"}))
    check(rc == "KILLED", "G06", f"fixture: {rc}")
    rc, w = run_loop(f)
    cy = cycle_state(f)
    check(cy["state"] == "COMPLETE_ABSTAINED_RECOVERED", "G06", f"plain route: {cy['state']}")
    check(cy["hand_on"]["kind"] == "abstain" and cy["seal_refs"]["step6_k20"]["kind"] == "abstain",
          "G06", f"refs {cy['hand_on']}")
    check(not w.calls, "G06", "Step 6 re-run")
    publish_next(f)
    rc, w = run_loop(f)
    cy2 = cycle_state(f)
    check(rc == 0 and cy2["state"] == "COMPLETE" and cy2["due_grade"]["state"] == "ABSTAINED", "G06",
          f"next cycle on an abstain seal: {rc} {cy2['state']} {cy2.get('due_grade')} {cy2.get('detail')}")
    # rejected route
    g = make_ws("g06r")
    cdir, fx = _waiting(g, [5, 6])
    check(reject(g, cdir.name, "req-1") == 0, "G06", "reject")
    rc, w = run_loop(g, FakeWatcher(g["root"], {6: "abstain_then_kill"}), fixture=fx)
    check(rc == "KILLED", "G06", f"rejected [6] fixture: {rc}")
    rc, w = run_loop(g, fixture=fx)
    cy = jread(cdir / "cycle.json")
    check(cy["state"] == "COMPLETE_ABSTAINED_RECOVERED" and cy["approval"] == "REJECTED", "G06",
          f"rejected route: {cy['state']} {cy.get('approval')}")
    check(cy["hand_on"]["kind"] == "abstain", "G06", "rejected route abstain ref")
    return "abstain kept on plain and rejected routes"


def g07_stopped_disposition():
    """R3 Q1: a durable STOPPED stops every later start; nothing is written."""
    f = make_ws("g07")
    with Env(STUB_OUTCOME="error"):
        rc, _ = run_loop(f)
    check(rc == 1 and cycle_state(f)["state"] == "STOPPED", "G07", f"fixture: {rc}")
    n = len(cycles(f))
    before = tree_hash(f["root"], exclude=(".loop_workspace.claim",))
    rc, w = run_loop(f)
    check(rc == "LATEST_CYCLE_STOPPED", "G07", f"start after STOPPED: {rc}")
    check(len(cycles(f)) == n and tree_hash(f["root"], exclude=(".loop_workspace.claim",)) == before,
          "G07", "a start after STOPPED wrote something")
    return "STOPPED blocks"


class KillBeforeDecide:
    pass


def g08_fixture_pinned():
    """R3 Q1 / L45(a): the cut after c13_result.json reproduces the same decision from the fixture
    copy pinned before grading, even when the source fixture changed."""
    f = make_ws("g08")
    fx = fixture_file(f, [6], "req-pin")
    W = WL()
    orig = W.LoopRunner.check_and_decide

    def boom(self, cdir, ctx):
        raise SimKill("after c13_result, before decision")
    W.LoopRunner.check_and_decide = boom
    try:
        rc, _ = run_loop(f, fixture=fx)
    finally:
        W.LoopRunner.check_and_decide = orig
    cdir = last_cycle(f)
    check(rc == "KILLED" and (cdir / "c13_result.json").is_file() and not (cdir / "decision.json").exists(),
          "G08", f"fixture cut: {rc}")
    Path(fx).write_text(json.dumps({"schema": W.SCHEMA_FIXTURE, "requests": []}))
    rc, w = run_loop(f, fixture=fx)
    dec = jread(cdir / "decision.json")
    check(dec["needs_approval"] is True and dec["request_id"] == "req-pin" and dec["steps"] == [6],
          "G08", f"decision after the cut: {dec['needs_approval']} {dec['request_id']} {dec['steps']}")
    check(len(c13_intents(cdir)) == 1, "G08", "Chapter 13 re-run")
    return "decision from the pinned fixture"


def g09_genesis_exact_missing():
    """R3 Q2 / L42: a genuinely fresh ledger, the real grader: exactly ERROR_MISSING for the
    pinned identity, due target and primary arm is accepted; other states stay terminal."""
    f = make_ws("g09")
    check(not (f["led"] / "sealed_pools.jsonl").exists(), "G09", "fixture: ledger must be fresh")
    rc, w = run_loop(f)
    cy = cycle_state(f)
    check(rc == 0 and cy["state"] == "COMPLETE", "G09", f"genesis: {rc} {cy and (cy['state'], cy['reason'], cy.get('detail'))}")
    check(cy["due_grade"]["state"] == "ERROR_MISSING" and cy["due_grade"]["arm_id"] == "step6_k20", "G09",
          f"due grade kept: {cy['due_grade']}")
    check(cy["hand_on"]["kind"] == "record", "G09", "hand-on")
    for name, ov in (("g09b", {"state": "ERROR_MALFORMED", "reason": "synthetic other error"}),
                     ("g09c", {"newly_written": False}), ("g09d", {"arm_id": "step6_k10"})):
        g = make_ws(name)
        with Env(STUB_DUE_OVERRIDE=ov):
            rc, w = run_loop(g)
        cy = cycle_state(g)
        check(rc == 1 and cy["state"] == "STOPPED" and cy["reason"] == "grade_not_counted", "G09",
              f"{ov}: {rc} {cy and (cy['state'], cy['reason'])}")
        check(cy["due_grade"] and all(cy["due_grade"].get(k) == v for k, v in ov.items()), "G09",
              f"actual state kept verbatim: {cy['due_grade']}")
        check(not w.calls, "G09", "Step 6 ran")
    return "genesis exact"


def _two_cycles(name, known_first=True, cycle2_env=None, tag="G10"):
    f = make_ws(name)
    rc, w = run_loop(f)
    check(rc == 0 and cycle_state(f)["state"] == "COMPLETE", tag, f"cycle 1: {rc}")
    publish_next(f, known_first=known_first)
    with Env(**(cycle2_env or {})):
        rc, w = run_loop(f)
    return f, rc, w


def g10_selected_grade():
    """R3 Q2 / L33 / L24: the selected grade (Chapter 13's own result) binds to the expected seal."""
    f, rc, w = _two_cycles("g10")
    cy = cycle_state(f)
    check(rc == 0 and cy["state"] == "COMPLETE"
          and (cy.get("due_grade") or {}).get("state") in ("GRADED_HIT", "GRADED_MISS"),
          "G10", f"counted cycle 2: {rc} {cy['state']} {cy.get('reason')} {cy.get('due_grade')} {cy.get('detail')}")
    for name, env, reason in (("g10i", {"STUB_DUE_OVERRIDE": {"ledger_line": 999}}, "identity_mismatch"),
                              ("g10ii", {"STUB_IDENT_OVERRIDE": {"grading_version_id": "daily3-x"}}, "identity_mismatch"),
                              ("g10iii", {"STUB_CYCLE_ID": "cyc_other"}, "c13_result_binding")):
        g, rc, w = _two_cycles(name, cycle2_env=env)
        cy = cycle_state(g)
        check(rc == 1 and cy["reason"] == reason, "G10", f"{name}: {rc} {cy['state']} {cy['reason']}")
        check(not w.calls, "G10", f"{name}: Step 6 ran")
    g, rc, w = _two_cycles("g10k5", known_first=False)
    cy = cycle_state(g)
    dg = cy.get("due_grade") or {}
    check(rc == 1 and cy["reason"] == "grade_not_counted" and dg.get("state") == "ERROR_SEAL_UNPROVEN"
          and "intake order not shown" in (dg.get("reason") or ""), "G10",
          f"K5 order: {cy['reason']} {cy.get('due_grade')}")
    return "selected grade bound; K5 reason kept"


def g11_list_encoding_parser():
    """R3 Q2 / L17: with the seal_k manifest key installed, the loop's run_step emits
    --seal-k 20 50 and the real Step 6 parser accepts it; control: the old one-token encoding is
    refused by the parser (labelled control, not proof)."""
    WAm = WA()
    W = WL()
    tmp = (WORK / "g11").resolve()
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "m").mkdir(parents=True)
    man = json.loads((CODE / "agent_manifests" / "prediction.json").read_text())
    for k in ("seal_pool_ledger", "target_date", "target_session", "seal_k", "survivor_source",
              "survivors_scored"):
        man["default_params"][k] = None
    (tmp / "m" / "prediction.json").write_text(json.dumps(man))
    cfgp = tmp / "cfg.json"
    cfgp.write_text(json.dumps({"prediction": {"pool_size": 50}}))
    for nm in ("hist.json", "scored.json"):
        (tmp / nm).write_text(json.dumps([{"date": "2001-01-01", "session": "midday", "draw": 1}]))
    params = {"config": str(cfgp), "lottery_history": str(tmp / "hist.json"),
              "seal_pool_ledger": str(tmp / "led.jsonl"), "target_date": "2001-01-01",
              "target_session": "evening", "seal_k": [20, 50], "survivor_source": "scored",
              "survivors_scored": str(tmp / "scored.json")}

    def cmd_for(loop):
        w = WAm.WatcherAgent.__new__(WAm.WatcherAgent)
        w.config = WAm.WatcherConfig(manifests_dir=str(tmp / "m"), use_llm=False, force_steps={6})
        got = {}
        w._ensure_execution_set = lambda p=None: None
        w._run_preflight_check = lambda s: (True, "")
        w._run_post_step_cleanup = lambda s: None
        w._find_results = lambda s: None

        def stream(cmd, step, t):
            got["cmd"] = list(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        w._run_step_streaming = stream
        keys = WAm._P05_DATASET_PARAM_KEYS
        WAm._P05_DATASET_PARAM_KEYS = ()
        try:
            w.run_step(6, dict(params), _loop=loop)
        finally:
            WAm._P05_DATASET_PARAM_KEYS = keys
        return got["cmd"]

    hook = W.StepHook(W.ChildJournal(str(tmp / "children.jsonl")))
    c_loop = cmd_for(hook)
    check(W.argv_seal_k(c_loop) == ["20", "50"], "G11", f"loop argv seal_k: {W.argv_seal_k(c_loop)}")

    def parse(cmd):
        p = subprocess.run([PY, str(CODE / "prediction_generator.py")] + cmd[2:] + ["--dry-run"],
                           cwd=str(tmp), capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        return p.returncode, (p.stderr or "")[-300:]
    rc, err = parse(c_loop)
    check(rc == 0, "G11", f"real Step 6 parser on the loop argv: rc {rc} {err}")
    c_old = cmd_for(None)
    check(W.argv_seal_k(c_old) == ["[20, 50]"], "G11", f"control argv: {W.argv_seal_k(c_old)}")
    rc0, err0 = parse(c_old)
    check(rc0 == 2 and "--seal-k" in err0, "G11", f"control: parser should refuse the one-token list: {rc0} {err0}")
    return "loop --seal-k 20 50 parsed; control refused"


def g12_receipt_cuts():
    """R3 Finding 2 / L31 (d)(e)(g)(h): cuts inside the first row, before its newline, after the
    ledger fsync and after some receipts: STOPPED partial_seal, lines listed, no retry."""
    out = []
    for mode in ("cut_inside_first_row", "cut_before_newline", "ledger_no_receipts", "some_receipts"):
        f = make_ws(f"g12_{mode}")
        seal_k = [10, 20] if mode == "some_receipts" else None
        rc, w = run_loop(f, FakeWatcher(f["root"], {6: mode}), seal_k=seal_k)
        check(rc == "KILLED", "G12", f"{mode}: fixture {rc}")
        rc, w = run_loop(f, seal_k=seal_k)
        cy = cycle_state(f)
        check(rc == 1 and cy["state"] == "STOPPED" and cy["reason"] == "partial_seal", "G12",
              f"{mode}: {rc} {cy and (cy['state'], cy['reason'])}")
        check(not w.calls, "G12", f"{mode}: Step 6 retried")
        check(cy["seal"]["class"] == "PARTIAL_SEAL", "G12", f"{mode}: class {cy['seal']['class']}")
        out.append(mode)
    return out


def g13_open_tail_before_seal():
    """R3 Finding 2: an open tail in the stream's ledger before the seal is classified (stop), not
    sealed over."""
    f = make_ws("g13")
    rc, w = run_loop(f)
    check(rc == 0, "G13", "cycle 1")
    with open(f["led"] / "sealed_pools.jsonl", "ab") as fh:
        fh.write(b'{"schema":"tfm.e2e.pool.v1","arm_')
    publish_next(f)
    rc, w = run_loop(f)
    cy = cycle_state(f)
    check(rc == 1 and cy["state"] == "STOPPED" and cy.get("failed", {}).get("rc") == "open_tail_before_seal",
          "G13", f"{rc} {cy and (cy['state'], cy['reason'], cy.get('failed'))}")
    check(not any(c[0] == 6 for c in w.calls), "G13", "Step 6 ran over an open tail")
    return "open tail stops before Step 6"


def g14_stream_binding():
    """R3 Finding 1 / K125 Q3: partial and fully crossed sets refused before any file changes."""
    A = make_ws("g14a")
    B = make_ws("g14b")
    rc, _ = run_loop(B)
    check(rc == 0, "G14", "stream B cycle")
    hb = tree_hash(B["root"], exclude=(".loop_workspace.claim",))
    cases = [("ledger", (None, str(B["led"]))), ("pointer", (str(B["pub"] / "daily3_current.json"), None)),
             ("both", (str(B["pub"] / "daily3_current.json"), str(B["led"])))]
    for name, args in cases:
        ha = tree_hash(A["root"], exclude=(".loop_workspace.claim",))
        rc, w = run_loop(A, args=args + (None,))
        check(rc == "STREAM_CROSSED", "G14", f"{name}: {rc}")
        check(tree_hash(A["root"], exclude=(".loop_workspace.claim",)) == ha and not cycles(A), "G14",
              f"{name}: A changed")
    shutil.copy(B["led"] / "loop_stream_binding.json", A["led"] / "loop_stream_binding.json")
    rc, w = run_loop(A)
    check(rc == "STREAM_CROSSED", "G14", f"binding of B in A's ledger dir: {rc}")
    (A["led"] / "loop_stream_binding.json").unlink()
    shutil.copy(B["led"] / "sealed_pools.jsonl", A["led"] / "sealed_pools.jsonl")
    rc, w = run_loop(A)
    check(rc == "STREAM_UNBOUND_LEDGER", "G14", f"foreign ledger: {rc}")
    check(not cycles(A), "G14", "A wrote a cycle")
    check(tree_hash(B["root"], exclude=(".loop_workspace.claim",)) == hb, "G14", "B changed")
    return "crossed sets refused"


def g15_audit_only():
    """Q3 loop side: audit-only flags on the grade call; a record-only request is not acted on;
    without the flags an actionable request stops the cycle; a pending request refuses the start."""
    f, rc, w = _two_cycles("g15", cycle2_env={"STUB_OUTCOME": "pending_approval", "STUB_AUDIT": "1"},
                           tag="G15")
    cdir = last_cycle(f)
    gc = jread(cdir / "grade_call.json")["argv"]
    check("--approval-requests" in gc and gc[gc.index("--approval-requests") + 1] == "audit_only"
          and "--audit-request-path" in gc, "G15", f"grade argv lacks audit-only flags: {gc[-8:]}")
    cy = cycle_state(f)
    check(rc == 0 and cy["state"] == "COMPLETE" and (cy.get("audit_request_ref") or {}).get("status") == "audit_only",
          "G15", f"record-only request: {rc} {cy['state']} {cy.get('reason')} {cy.get('detail')}")
    check(not (f["root"] / "pending_approval.json").exists(), "G15", "pending_approval.json exists")
    g, rc, w = _two_cycles("g15b", cycle2_env={"STUB_NO_AUDIT_FLAGS": "1", "STUB_OUTCOME": "pending_approval",
                                               "STUB_WRITE_PENDING": "1"}, tag="G15")
    cy = cycle_state(g)
    check(rc == 1 and cy["reason"] == "actionable_request_created", "G15",
          f"fallback: {rc} {cy and (cy['state'], cy['reason'])}")
    check(not w.calls, "G15", "Step 6 ran after an actionable request")
    h = make_ws("g15c")
    (h["root"] / "pending_approval.json").write_text(json.dumps({"status": "pending", "steps_to_run": [3]}))
    rc, w = run_loop(h)
    check(rc == "ACTIONABLE_REQUEST_PENDING" and not cycles(h), "G15", f"pending at start: {rc}")
    return "audit-only on; fallback stops; pending refuses"


def g16_result_checks():
    """L35: rc, missing, malformed, error, unknown and proposal outcomes stop before Step 6."""
    for name, env, reason in (("rc", {"STUB_RC": "1"}, "c13_rc"),
                              ("none", {"STUB_NO_RESULT": "1"}, "c13_result_malformed"),
                              ("garbage", {"STUB_RESULT_GARBAGE": "1"}, "c13_result_malformed"),
                              ("error", {"STUB_OUTCOME": "error"}, "c13_error"),
                              ("unknown", {"STUB_OUTCOME": "something_new"}, "c13_outcome_not_allowed"),
                              ("proposal", {"STUB_OUTCOME": "proposal_accepted"}, "c13_outcome_not_allowed")):
        f = make_ws(f"g16_{name}")
        with Env(**env):
            rc, w = run_loop(f)
        cy = cycle_state(f)
        check(rc == 1 and cy["reason"] == reason, "G16", f"{name}: {rc} {cy and cy['reason']}")
        check(not w.calls, "G16", f"{name}: Step 6 ran")
        gc = jread(last_cycle(f) / "grade_call.json")["argv"]
        check("--no-llm" in gc, "G16", "grade call without --no-llm")
    return "result checks"


def g17_step_child_outlives_parent():
    """L43: the approval process is killed while its step child lives: --loop and --approve-loop
    refuse CHILD_STILL_RUNNING and change nothing; after the child exits: INTERRUPTED; an intent
    with no pid: CHILD_UNKNOWN."""
    f = make_ws("g17")
    cdir, fx = _waiting(f, [6])
    p = child_loop(f, {"mode": "approve", "cycle": cdir.name, "request_id": "req-1",
                       "modes": {"6": "sleep:40"}})
    kid = None
    try:
        check(wait_for(lambda: bool(journal_pids(cdir, "step", 6)), 60), "G17", "step child did not start")
        kid = journal_pids(cdir, "step", 6)[0]
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        before = tree_hash(f["root"], exclude=(".loop_workspace.claim", "refusals.jsonl"))
        rc, w = run_loop(f, fixture=fx)
        check(rc == "CHILD_STILL_RUNNING", "G17", f"--loop while the child lives: {rc}")
        rc2 = approve(f, cdir.name, "req-1")
        check(rc2 == "CHILD_STILL_RUNNING", "G17", f"--approve-loop while the child lives: {rc2}")
        check(tree_hash(f["root"], exclude=(".loop_workspace.claim", "refusals.jsonl")) == before, "G17",
              "a record changed")
        kill_group(kid)
        check(wait_for(lambda: not WL().pid_alive(kid, None), 10), "G17", "child did not die")
        rc, w = run_loop(f, fixture=fx)
        check(jread(cdir / "approval.json")["state"] == "INTERRUPTED", "G17", "INTERRUPTED not written")
        cy = jread(cdir / "cycle.json")
        check(cy["state"] == "STOPPED" and cy["reason"] == "interrupted", "G17", f"{cy['state']} {cy['reason']}")
    finally:
        if kid:
            kill_group(kid)
        kill_group(p.pid)
    g = make_ws("g17u")
    gdir, gfx = _waiting(g, [6])
    rc = approve(g, gdir.name, "req-1", FakeWatcher(g["root"], {6: "intent_only"}))
    check(rc == "KILLED", "G17", f"fixture: {rc}")
    rc, w = run_loop(g, fixture=gfx)
    check(rc == "CHILD_UNKNOWN", "G17", f"intent without pid: {rc}")
    return "child liveness"


def g18_approval_binding():
    """L30 / L37 / L46: a request that does not bind is refused with nothing run; a moved pointer
    gives APPROVAL_STALE, and the next cycle accepts the expected absence and seals D+2."""
    f = make_ws("g18")
    cdir, fx = _waiting(f, [6])
    W = WL()
    rc = approve(f, cdir.name, "req-WRONG")
    check(rc == "BINDING_MISMATCH" and not (cdir / "approval.json").exists(), "G18", f"wrong request id: {rc}")
    check((cdir / "approval_refusals.jsonl").is_file(), "G18", "no refusal line")
    pend = jread(cdir / "pending.json")
    bad = dict(pend, steps=[5, 6])
    bad["request_sha256"] = W.sha256_obj({k: v for k, v in bad.items() if k != "request_sha256"})
    (cdir / "pending.json").write_text(json.dumps(bad))
    rc = approve(f, cdir.name, "req-1")
    check(rc == "BINDING_MISMATCH", "G18", f"steps differ from decision: {rc}")
    (cdir / "pending.json").write_text(json.dumps(pend))
    check(not (f["root"] / "pending_approval.json").exists(), "G18", "bare --approve would find a request")
    publish_next(f)
    rc = approve(f, cdir.name, "req-1")
    cy = jread(cdir / "cycle.json")
    check(rc == 0 and cy["state"] == "APPROVAL_STALE" and cy["hand_on"]["kind"] == "none", "G18",
          f"stale: {rc} {cy['state']} {cy.get('hand_on')}")
    rc, w = run_loop(f, fixture=fx)
    cy2 = cycle_state(f)
    check(rc == 0 and cy2["state"] == "COMPLETE" and cy2["due_grade"]["state"] == "ERROR_MISSING", "G18",
          f"next cycle after stale: {rc} {cy2['state']} {cy2.get('reason')} {cy2.get('due_grade')}")
    return "binding + stale"


def g19_seal_k_validation():
    """L32: refused before any cycle file or Chapter 13 call."""
    for name, kw in (("notin", {"primary_k": 10, "seal_k": [20]}), ("repeat", {"seal_k": [20, 20]}),
                     ("low", {"seal_k": [0, 20]}), ("high", {"seal_k": [20, 21]}),
                     ("nonint", {"seal_k": [20, "5"]})):
        f = make_ws(f"g19_{name}")
        rc, w = run_loop(f, **kw)
        check(rc == "SEAL_K_INVALID", "G19", f"{name}: {rc}")
        check(not cycles(f), "G19", f"{name}: a cycle dir was written")
    return "seal_k refused before calls"


def g20_checkpoint_preflight():
    """L42 (part): no checkpoint, or a sidecar naming another scored file: refused, nothing graded."""
    f = make_ws("g20", checkpoint=False)
    rc, w = run_loop(f)
    check(rc == "NO_TRAINING_CHECKPOINT" and not cycles(f), "G20", f"no checkpoint: {rc} {cycles(f)}")
    g = make_ws("g20b")
    ck = jread(g["root"] / "loop_runs" / "training_checkpoint.json")
    side = json.loads(Path(ck["sidecar"]["path"]).read_text())
    side["data_context"]["training_input"]["file_sha256"] = "0" * 64
    Path(ck["sidecar"]["path"]).write_text(json.dumps(side))
    ck["sidecar"]["sha256"] = sha256_bytes(Path(ck["sidecar"]["path"]).read_bytes())
    (g["root"] / "loop_runs" / "training_checkpoint.json").write_text(json.dumps(ck))
    rc, w = run_loop(g)
    check(rc == "CHECKPOINT_MISMATCH" and not cycles(g), "G20", f"sidecar mismatch: {rc}")
    return "checkpoint preflight"


def g21_default_parity():
    """L01 for lane A's WATCHER hunks: with no loop, argv is byte-identical to BASE 2eb65de (lists
    included), and the default progress path is /tmp/cluster_progress.json, as before."""
    WAm = WA()
    old_src = subprocess.run(["git", "show", f"{BASELINE_REV}:agents/watcher_agent.py"], cwd=str(REPO),
                             capture_output=True, text=True, check=True).stdout
    old = types.ModuleType("wa_base")
    old.__file__ = "wa_base"
    exec(compile(old_src, f"{BASELINE_REV}:agents/watcher_agent.py", "exec"), old.__dict__)
    tmp = (WORK / "g21").resolve()
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "m").mkdir(parents=True)
    for nm in ("prediction.json", "reinforcement.json"):
        shutil.copy(CODE / "agent_manifests" / nm, tmp / "m" / nm)
    man = json.loads((tmp / "m" / "prediction.json").read_text())
    man["default_params"]["seal_k"] = None          # the lane E key, installed for this case
    (tmp / "m" / "prediction.json").write_text(json.dumps(man))

    def cmd_for(mod, step, params, loop=None):
        w = mod.WatcherAgent.__new__(mod.WatcherAgent)
        w.config = mod.WatcherConfig(manifests_dir=str(tmp / "m"), use_llm=False,
                                     force_steps={step})
        got = {}
        w._ensure_execution_set = lambda p=None: None
        w._run_preflight_check = lambda s: (True, "")
        w._run_post_step_cleanup = lambda s: None
        w._find_results = lambda s: None
        w._run_step_streaming = lambda cmd, s, t: (got.__setitem__("cmd", list(cmd)),
                                                   subprocess.CompletedProcess(cmd, 0, "", ""))[1]
        keys = mod._P05_DATASET_PARAM_KEYS
        mod._P05_DATASET_PARAM_KEYS = ()
        try:
            kw = {"_loop": loop} if loop is not None else {}
            w.run_step(step, dict(params), **kw)
        finally:
            mod._P05_DATASET_PARAM_KEYS = keys
        return got.get("cmd")
    cases = [(6, {"k": 20, "seal_k": [20, 50], "pool_size": [20, 50], "models_dir": "m"}),
             (6, {"lottery_history": "x.json", "k": 7}),
             (5, {"trials": 3, "exclude_features": ["a", "b"], "compare_models": False})]
    def mask(c):          # Step 5's binding run id is new on every dispatch (W3), by design
        c = list(c or [])
        for fl in ("--binding-run-id", "--binding-run-started-at"):
            if fl in c:
                c[c.index(fl) + 1] = "<per-dispatch>"
        return c
    for step, params in cases:
        a, b = mask(cmd_for(old, step, params)), mask(cmd_for(WAm, step, params))
        check(a == b, "G21", f"step {step} argv differs from base: {a} vs {b}")
    check(WAm.WatcherConfig().progress_file == "/tmp/cluster_progress.json", "G21",
          f"default progress path {WAm.WatcherConfig().progress_file}")

    class OsShim:
        def __init__(self, real):
            self._r = real
            self.renamed = []

        def __getattr__(self, n):
            return getattr(self._r, n)

        def rename(self, a, b):
            self.renamed.append(b)

        def getpid(self):
            return self._r.getpid()
    for mod in (old, WAm):
        w = mod.WatcherAgent.__new__(mod.WatcherAgent)
        w.config = mod.WatcherConfig()
        shim = OsShim(os)
        real_os, real_open = mod.os, mod.__dict__.get("open")
        mod.os = shim
        mod.open = lambda *a, **k: open(os.devnull, "w")
        try:
            w._write_progress_atomic(6, "x", {"current": 0, "total": 0}, 0.0)
        finally:
            mod.os = real_os
            if real_open is None:
                del mod.open
            else:
                mod.open = real_open
        check(shim.renamed == ["/tmp/cluster_progress.json"], "G21",
              f"{mod.__name__} default progress destination {shim.renamed}")
    return "argv and progress path byte-identical by default"


def g22_journal_at_popen():
    """L43 hook: _run_step_streaming journals intent before Popen and pid/start after, and writes
    progress to WatcherConfig.progress_file."""
    WAm = WA()
    W = WL()
    tmp = (WORK / "g22").resolve()
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    w = WAm.WatcherAgent.__new__(WAm.WatcherAgent)
    w.config = WAm.WatcherConfig(progress_file=str(tmp / "progress.json"))
    w._loop_ctx = W.StepHook(W.ChildJournal(str(tmp / "children.jsonl")))
    r = w._run_step_streaming(["sleep", "0.3"], 6, 60)
    check(r.returncode == 0, "G22", "child rc")
    ev = [o["event"] for o in W.read_jsonl(tmp / "children.jsonl")]
    check(ev == ["intent", "started", "ended"], "G22", f"journal events {ev}")
    st = [o for o in W.read_jsonl(tmp / "children.jsonl") if o["event"] == "started"][0]
    check(isinstance(st["pid"], int) and st["start"], "G22", f"pid/start {st}")
    check((tmp / "progress.json").is_file(), "G22", "progress not at the configured path")
    return "journal at Popen"


def _step5_argparse_choices():
    """(choices, default) of --diagnostics-level in the real Step 5 script, read by ast (no import)."""
    import ast
    tree = ast.parse((CODE / "meta_prediction_optimizer_anti_overfit.py").read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args and \
                isinstance(n.args[0], ast.Constant) and n.args[0].value == "--diagnostics-level":
            kw = {k.arg: ast.literal_eval(k.value) for k in n.keywords if k.arg in ("choices", "default")}
            return kw.get("choices"), kw.get("default")
    return None, None


def g40_step5_diagnostics_level_full():
    """Owner ruling 2026-11-30 evening item 1: the loop's Step 5 command carries
    --diagnostics-level full (with --enable-diagnostics), built by the REAL LoopRunner._params and
    the REAL WatcherAgent.run_step. (a) manifest declares the key as null: the loop puts full on
    argv, the same run with no loop value has no flag (so the value comes from the loop, not the
    manifest); (b) the owner fragment applied (value full): loop and no-loop argv both carry full;
    (c) Step 6 drops the key (not declared). The value is one of the Step 5 parser's choices."""
    WAm = WA()
    W = WL()
    tmp = (WORK / "g40").resolve()
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "m_null").mkdir(parents=True)
    (tmp / "m_frag").mkdir(parents=True)
    md = tmp / "models" / "reinforcement"
    md.mkdir(parents=True)
    ctx = {"training_checkpoint": {"scored": {"path": str(tmp / "scored.json")},
                                   "sidecar": {"path": str(md / "best_model.meta.json")}},
           "dataset": {"path": str(tmp / "hist.json")}, "stream": {"sealed_ledger": str(tmp / "led.jsonl")},
           "target_draw": {"date": "2001-01-02", "session": "midday"}, "seal_k": [20],
           "histories": {"mode": "pinned", "train": {"path": str(tmp / "train.json")},
                         "holdout": {"path": str(tmp / "hold.json")}}}
    fake = types.SimpleNamespace(ws=types.SimpleNamespace(marker={}))
    params = W.LoopRunner._params(fake, ctx)
    base = json.loads((CODE / "agent_manifests" / "reinforcement.json").read_text())
    man = json.loads(json.dumps(base))
    man["default_params"]["diagnostics_level"] = None
    (tmp / "m_null" / "reinforcement.json").write_text(json.dumps(man))
    frag = json.loads((CODE / "docs" / "drafts" / "item6_v1" / "manifest_fragments"
                       / "reinforcement.default_params.json").read_text())
    man = json.loads(json.dumps(base))
    man["default_params"].update(frag["add_keys_null"])
    man["default_params"].update(frag.get("add_keys_value", {}))
    (tmp / "m_frag" / "reinforcement.json").write_text(json.dumps(man))
    shutil.copy(CODE / "agent_manifests" / "prediction.json", tmp / "m_null" / "prediction.json")

    def cmd_for(mdir, step, p, loop):
        w = WAm.WatcherAgent.__new__(WAm.WatcherAgent)
        w.config = WAm.WatcherConfig(manifests_dir=str(mdir), use_llm=False, force_steps={step})
        got = {}
        w._ensure_execution_set = lambda p=None: None
        w._run_preflight_check = lambda s, params=None: (True, "")
        w._run_post_step_cleanup = lambda s: None
        w._find_results = lambda s: None
        w._run_step_streaming = lambda cmd, s, t: (got.__setitem__("cmd", list(cmd)),
                                                   subprocess.CompletedProcess(cmd, 0, "", ""))[1]
        keys = WAm._P05_DATASET_PARAM_KEYS
        WAm._P05_DATASET_PARAM_KEYS = ()
        try:
            kw = {"_loop": loop} if loop is not None else {}
            w.run_step(step, dict(p), **kw)
        finally:
            WAm._P05_DATASET_PARAM_KEYS = keys
        return got.get("cmd") or []

    def level(c):
        return c[c.index("--diagnostics-level") + 1] if "--diagnostics-level" in c else None
    hook = W.StepHook(W.ChildJournal(str(tmp / "children.jsonl")))
    choices, default = _step5_argparse_choices()
    check(choices == ["legacy", "full"] and default == "legacy", "G40",
          f"Step 5 parser --diagnostics-level choices {choices} default {default}")
    # (a) declared null: only the loop's value puts the flag on argv
    c_loop = cmd_for(tmp / "m_null", 5, params, hook)
    check(level(c_loop) == "full", "G40", f"(a) loop Step 5 argv level {level(c_loop)}: {c_loop[:3]}...")
    check(level(c_loop) in choices, "G40", "(a) value not a parser choice")
    check("--enable-diagnostics" in c_loop, "G40", "(a) --enable-diagnostics missing: full would not act")
    c_plain = cmd_for(tmp / "m_null", 5, {k: v for k, v in params.items() if k != "diagnostics_level"}, None)
    check(level(c_plain) is None, "G40", f"(a) control: no-loop argv carries a level {level(c_plain)}")
    # (b) the owner fragment applied
    c_floop = cmd_for(tmp / "m_frag", 5, params, hook)
    c_fplain = cmd_for(tmp / "m_frag", 5, {}, None)
    check(level(c_floop) == "full" and level(c_fplain) == "full", "G40",
          f"(b) fragment applied: loop {level(c_floop)} no-loop {level(c_fplain)}")
    # (c) Step 6 does not declare it: dropped
    c6 = cmd_for(tmp / "m_null", 6, params, hook)
    check(c6 and "--diagnostics-level" not in c6, "G40", f"(c) Step 6 argv carries the level or is empty: {c6[:4]}")
    return "loop Step 5 argv --diagnostics-level full; control none; fragment full; Step 6 dropped"


# ===================================================================== [ITEM6 fix] B1 / N4 / N5 ====
# Attack s26c (/home/michael/tfm_worktrees/_read/ATTACK_ITEM6_V2_20261130.md B1, N4, N5); lead
# decisions 2026-11-30 night. Synthetic draws only.
class _RewriteAfterFirstSeal(FakeWatcher):
    """After cycle 1's Step 6 has sealed: rewrite the SOURCE fixture's step lists and publish the next
    version, so the same run() pins it again at the second pin (attack s26c P3, in-run)."""

    def __init__(self, root, f, fx, steps):
        super().__init__(root)
        self.f, self.fx, self.steps, self.done = f, fx, steps, False

    def run_step(self, step, params, _loop=None):
        r = super().run_step(step, params, _loop=_loop)
        if step == 6 and not self.done:
            self.done = True
            d = json.loads(Path(self.fx).read_text())
            for q in d["requests"]:
                q["steps"] = list(self.steps)
            Path(self.fx).write_text(json.dumps(d))
            publish_next(self.f)
        return r


def _b1_setup(name):
    f = make_ws(name)
    nxt = f["rows"][f["n"]]                 # cycle 2 grades this draw (cycle 1's target)
    fx = fixture_file(f, [3, 5, 6], "req-b1", graded={"date": nxt["date"], "session": nxt["session"]})
    W = WL()
    check(W.load_fixture(fx)["requests"][0]["steps"] == [3, 5, 6], "FIX", "start fixture must be valid")
    return f, fx, W


def g41_fixture_steps_every_cycle():
    """B1: the source fixture is rewritten to [1, 6] between the start check and the second pin.
    (a) one run(), two cycles: cycle 2 STOPPED STEPS_NOT_ALLOWED_V1, no decision, no pending.json, no
    step run in cycle 2. (b) the same, with the run killed after cycle 2's grade and restarted WITHOUT
    the fixture flag (resume at decide, nothing checked at start): the same refusal."""
    out = {}
    for part in ("a", "b"):
        f, fx, W = _b1_setup(f"g41{part}")
        w = _RewriteAfterFirstSeal(f["root"], f, fx, [1, 6])
        orig = W.LoopRunner.check_and_decide
        if part == "b":
            def boom(self, cdir, ctx, _o=orig):
                if len(cycles(f)) == 2:
                    raise SimKill("cycle 2: after c13_result, before decision")
                return _o(self, cdir, ctx)
            W.LoopRunner.check_and_decide = boom
        try:
            rc, w = run_loop(f, w, fixture=fx, max_cycles=2)
        finally:
            W.LoopRunner.check_and_decide = orig
        cs = cycles(f)
        check(len(cs) == 2 and jread(cs[0] / "cycle.json")["state"] == "COMPLETE", "FIX",
              f"({part}) cycle 1 must complete: {rc} {len(cs)}")
        c2 = cs[1]
        check(jread(c2 / "fixture_pinned.json")["requests"][0]["steps"] == [1, 6], "FIX",
              f"({part}) the second pin must hold the rewritten list")
        try:
            W.load_fixture(fx)
            check(False, "FIX", f"({part}) control: load_fixture must refuse [1, 6]")
        except W.LoopRefusal as e:
            check(e.code == "STEPS_NOT_ALLOWED_V1", "FIX", f"({part}) control code {e.code}")
        if part == "b":
            check(rc == "KILLED" and (c2 / "c13_result.json").is_file()
                  and not (c2 / "decision.json").exists(), "FIX", f"(b) cut: {rc}")
            w = FakeWatcher(f["root"])
            rc, w = run_loop(f, w)                  # no --loop-replay-approval-fixture
        cy = jread(c2 / "cycle.json") if (c2 / "cycle.json").is_file() else {}
        check(rc == 1 and cy.get("state") == "STOPPED" and cy.get("reason") == "STEPS_NOT_ALLOWED_V1",
              "G41", f"({part}) cycle 2: rc {rc} {cy.get('state')} {cy.get('reason')}")
        check(not (c2 / "pending.json").exists() and not (c2 / "decision.json").exists(), "G41",
              f"({part}) cycle 2 wrote a decision or pending.json")
        steps2 = [s for s, _p in w.calls] if part == "b" else [s for s, _p in w.calls][1:]
        check(steps2 == [], "G41", f"({part}) a step ran in cycle 2: {steps2}")
        out[part] = cy["reason"]
    return out


def g42_approve_checks_steps():
    """B1: approve() checks the list it is about to run. (a) pending.json alone hand-edited to
    [1, 6]: BINDING_MISMATCH (existing layer). (b) pending.json AND decision.json edited to [1, 6]
    and re-hashed, so the binding check passes: STEPS_NOT_ALLOWED_V1, no approval.json, no step,
    a refusal line."""
    f = make_ws("g42")
    cdir, fx = _waiting(f, [5, 6])
    W = WL()
    pend0, dec0 = jread(cdir / "pending.json"), jread(cdir / "decision.json")
    bad = dict(pend0, steps=[1, 6])
    bad["request_sha256"] = W.sha256_obj({k: v for k, v in bad.items() if k != "request_sha256"})
    (cdir / "pending.json").write_text(json.dumps(bad))
    w = FakeWatcher(f["root"])
    rc = approve(f, cdir.name, "req-1", watcher=w)
    check(rc == "BINDING_MISMATCH" and not w.calls, "G42", f"(a) pending only: {rc} {w.calls}")
    dec = {k: v for k, v in dec0.items() if k != "decision_sha256"}
    dec["steps"] = [1, 6]
    dec["decision_sha256"] = W.sha256_obj(dec)
    pend = dict(pend0, steps=[1, 6], decision_sha256=dec["decision_sha256"])
    pend.pop("request_sha256")
    pend["request_sha256"] = W.sha256_obj(pend)
    (cdir / "decision.json").write_text(json.dumps(dec))
    (cdir / "pending.json").write_text(json.dumps(pend))
    ctx = jread(cdir / "context.json")
    # [ITEM6 fix R1] the step rule now lives in the binding check (decision_unbound): the edited pair
    # binds on every digest and differs only there
    check(set(W.decision_unbound(ctx, dec, jread(f["root"] / "loop_workspace.json"))) == {"step_rule"},
          "FIX", "(b) the edited pair must bind except for the step rule")
    w = FakeWatcher(f["root"])
    rc = approve(f, cdir.name, "req-1", watcher=w)
    check(rc == "STEPS_NOT_ALLOWED_V1", "G42", f"(b) bound [1, 6]: {rc} steps run {[s for s, _ in w.calls]}")
    check(not w.calls and not (cdir / "approval.json").exists(), "G42", "(b) a step ran or approval.json written")
    lines = W.read_jsonl(cdir / "approval_refusals.jsonl")
    check(lines and lines[-1]["code"] == "STEPS_NOT_ALLOWED_V1", "G42", "(b) no refusal line")
    return "approve refuses a bound [1, 6]"


def _no_child_probe(W):
    seen = []
    orig = W.c13_interface
    W.c13_interface = lambda *a, **k: (seen.append(1), orig(*a, **k))[1]
    return seen, orig


def g43_execution_set_required():
    """N4 / Beta R3 Q4: (a) load_workspace refuses a marker without execution_set_nodes (missing,
    None, "", " , ", []), naming the key; (b) a LoopRunner given such a workspace directly
    (load_workspace bypassed) refuses in run() and approve() before the first child: no Chapter 13
    probe, no step, no new cycle dir, no approval.json."""
    W = WL()
    f = make_ws("g43")
    mp = f["root"] / "loop_workspace.json"
    good = jread(mp)
    for v in ("MISSING", None, "", " , ", []):
        m = {k: x for k, x in good.items() if k != "execution_set_nodes"}
        if v != "MISSING":
            m["execution_set_nodes"] = v
        mp.write_text(json.dumps(m))
        try:
            W.load_workspace(str(f["root"]))
            check(False, "G43", f"(a) load_workspace accepted execution_set_nodes={v!r}")
        except W.LoopRefusal as e:
            check(e.code == "WORKSPACE_EXECUTION_SET_UNDECLARED" and "execution_set_nodes" in e.detail,
                  "G43", f"(a) {v!r}: {e.code} {e.detail[:120]}")
    mp.write_text(json.dumps(good))
    bare = {k: x for k, x in good.items() if k != "execution_set_nodes"}
    cdir = None
    seen, orig = _no_child_probe(W)
    cwd = os.getcwd()
    try:
        for what in ("run", "approve"):
            if what == "approve":
                W.c13_interface = orig
                os.chdir(cwd)
                cdir, fx = _waiting(f, [6])      # a waiting cycle made with the key present
                seen, orig = _no_child_probe(W)
            os.chdir(f["root"])
            n0 = len(cycles(f))
            w = FakeWatcher(f["root"])
            r = W.LoopRunner(w, W.Workspace(str(f["root"]), bare), primary_k=20, c13_cmd=C13_STUB,
                             out=lambda *_a: None)
            try:
                rc = r.run() if what == "run" else r.approve(cdir.name, "req-1")
            except W.LoopRefusal as e:
                rc = e.code
            except SimKill:
                rc = "KILLED"
            check(rc == "WORKSPACE_EXECUTION_SET_UNDECLARED", "G43", f"(b) {what}: {rc}")
            check(not seen and not w.calls and len(cycles(f)) == n0 and
                  not (cdir and (cdir / "approval.json").exists()), "G43",
                  f"(b) {what}: child probe {len(seen)} steps {w.calls} cycles {len(cycles(f))}")
    finally:
        W.c13_interface = orig
        os.chdir(cwd)
    rc = approve(f, cdir.name, "req-1")
    check(rc == 0, "FIX", f"control: the intact marker approves: {rc}")
    return "marker without execution_set_nodes refused at load and at start"


def g44_step5_diagnostics_declared():
    """N5: the loop relies on reinforcement.json declaring diagnostics_level (WATCHER drops an
    undeclared key). run() refuses STEP5_DIAGNOSTICS_UNDECLARED before any child when the key is
    absent or the manifest is missing; approve() refuses the same with no approval.json; with the
    key back, approve proceeds (control)."""
    W = WL()
    f = make_ws("g44")
    rp = f["root"] / "agent_manifests" / "reinforcement.json"
    good = rp.read_text()
    man = json.loads(good)
    man["default_params"].pop("diagnostics_level")
    seen, orig = _no_child_probe(W)
    try:
        for what, body in (("key absent", json.dumps(man)), ("manifest missing", None)):
            if body is None:
                rp.unlink()
            else:
                rp.write_text(body)
            rc, w = run_loop(f)
            check(rc == "STEP5_DIAGNOSTICS_UNDECLARED", "G44", f"run, {what}: {rc}")
            check(not seen and not w.calls and not cycles(f), "G44",
                  f"run, {what}: child probe {len(seen)} steps {w.calls} cycles {len(cycles(f))}")
    finally:
        W.c13_interface = orig
    rp.write_text(good)
    cdir, fx = _waiting(f, [6])
    rp.write_text(json.dumps(man))
    w = FakeWatcher(f["root"])
    rc = approve(f, cdir.name, "req-1", watcher=w)
    check(rc == "STEP5_DIAGNOSTICS_UNDECLARED" and not w.calls and not (cdir / "approval.json").exists(),
          "G44", f"approve, key absent: {rc} {w.calls}")
    rp.write_text(good)
    rc = approve(f, cdir.name, "req-1")
    check(rc == 0, "FIX", f"control: approve with the key: {rc}")
    return "loop start and approve refuse without the Step 5 declaration"


# ===================================================================== [ITEM6 fix] R1 / N-a / N-c ====
# Attack s26e (/home/michael/tfm_worktrees/_read/ATTACK_ITEM6_V3_20261130.md R1, N-a, N-b, N-c);
# lead decisions 2026-11-30 night (v4). Synthetic draws only.
def _cut_before_steps(name):
    """Attack s26e P1: a routine cycle cut after decision.json, before any step."""
    W = WL()
    f = make_ws(name)
    orig = W.LoopRunner.run_steps

    def boom(self, *a, **k):
        raise SimKill("after decision.json, before any step")
    W.LoopRunner.run_steps = boom
    try:
        rc, _w = run_loop(f)
    finally:
        W.LoopRunner.run_steps = orig
    c = last_cycle(f)
    check(rc == "KILLED" and (c / "decision.json").is_file() and not (c / "cycle.json").exists(),
          "FIX", f"{name}: cut {rc}")
    return f, c


def _rehash_dec(W, d):
    d = {k: v for k, v in d.items() if k != "decision_sha256"}
    d["decision_sha256"] = W.sha256_obj(d)
    return d


def _forge(W, c, dec_edit=None, ctx_edit=None, rehash_dec=True, rehash_ctx=True, relink=True):
    """Edit decision.json / context.json of cycle c. relink: the decision names the new context digest."""
    dec, ctx = jread(c / "decision.json"), jread(c / "context.json")
    if ctx_edit:
        ctx_edit(ctx)
        if rehash_ctx:
            ctx["context_sha256"] = W._ctx_digest(ctx)
        (c / "context.json").write_text(json.dumps(ctx))
        if relink:
            dec["context_sha256"] = ctx["context_sha256"]
    if dec_edit:
        dec_edit(dec)
    if rehash_dec:
        dec = _rehash_dec(W, dec)
    (c / "decision.json").write_text(json.dumps(dec))


def _pop_esn(ctx):
    ctx["params"].pop("execution_set_nodes")


def _set(dct_key, val):
    def ed(o):
        o[dct_key] = val
    return ed


def g45_decision_bound_on_every_route():
    """R1 / N-b / N-c (ii): every route that turns a saved decision into steps or a pending.json
    re-checks it (decision_unbound). Each forged case: restart rc 1, cycle STOPPED with the code,
    no step run, no pending.json, and (isolated cases) exactly the one check named in the detail.
    P1(a) [1, 6] routine, digest not fixed; P1(b) [0, 1, 6] needs approval, re-hashed (pending
    route); P1(c) control [6] COMPLETE; plus one isolated case per check, a context.json edit that
    drops execution_set_nodes (N-b, re-hashed and not), a re-hashed context with level legacy
    (N-c ii), and the reject route (run6_after_reject) with a re-hashed context without the set."""
    W = WL()
    legacy = lambda ctx: ctx["params"].__setitem__("diagnostics_level", "legacy")  # noqa: E731
    label = lambda ctx: ctx.__setitem__("labels", ["FORGED"])                       # noqa: E731
    cases = [
        # name, forge kwargs, expected reason, expected detail keys (None = not isolated)
        ("p1a", dict(dec_edit=lambda d: d.update(steps=[1, 6], needs_approval=False), rehash_dec=False),
         "BINDING_MISMATCH", None),
        ("p1b", dict(dec_edit=lambda d: d.update(steps=[0, 1, 6], needs_approval=True)),
         "STEPS_NOT_ALLOWED_V1", {"step_rule"}),
        ("dig", dict(dec_edit=_set("origin", "forged"), rehash_dec=False),
         "BINDING_MISMATCH", {"decision_sha256_recomputed"}),
        ("routine", dict(dec_edit=lambda d: d.update(steps=[3, 5, 6], needs_approval=False)),
         "STEPS_NOT_ALLOWED_V1", {"step_rule"}),
        ("ctxdig", dict(ctx_edit=label, rehash_ctx=False, relink=False),
         "BINDING_MISMATCH", {"context_sha256_recomputed"}),
        ("ctxlink", dict(ctx_edit=label, relink=False),
         "BINDING_MISMATCH", {"decision_context_sha256"}),
        ("cycid", dict(dec_edit=_set("cycle_id", "cyc_99999_forged")),
         "BINDING_MISMATCH", {"decision_cycle_id"}),
        ("esn", dict(ctx_edit=_pop_esn), "BINDING_MISMATCH", {"params_execution_set_nodes"}),
        ("esn_nohash", dict(ctx_edit=_pop_esn, rehash_ctx=False, relink=False),
         "BINDING_MISMATCH", {"context_sha256_recomputed", "params_execution_set_nodes"}),
        ("legacy", dict(ctx_edit=legacy), "BINDING_MISMATCH", {"params_diagnostics_level"}),
    ]
    out = {}
    for name, kw, reason, keys in cases:
        f, c = _cut_before_steps(f"g45_{name}")
        _forge(W, c, **kw)
        w = FakeWatcher(f["root"])
        rc, w = run_loop(f, w)
        cy = jread(c / "cycle.json") if (c / "cycle.json").is_file() else {}
        check(rc == 1 and cy.get("state") == "STOPPED" and cy.get("reason") == reason, "G45",
              f"({name}) rc {rc} {cy.get('state')} {cy.get('reason')} {canon_keys(cy.get('detail'))}")
        check(not w.calls, "G45", f"({name}) a step ran: {[s for s, _ in w.calls]}")
        check(not (c / "pending.json").exists(), "G45", f"({name}) pending.json written")
        if keys is not None:
            check(set(cy.get("detail") or {}) == keys, "G45",
                  f"({name}) detail keys {sorted(cy.get('detail') or {})} != {sorted(keys)}")
        out[name] = reason
    # control (attack P1 c): untouched decision runs [6] and completes
    f, c = _cut_before_steps("g45_control")
    rc, w = run_loop(f)
    check(rc == 0 and [s for s, _ in w.calls] == [6] and jread(c / "cycle.json")["state"] == "COMPLETE",
          "FIX", f"control: {rc} {[s for s, _ in w.calls]}")
    # reject route: a rejected request resumes run6_after_reject; the context is forged after reject
    f = make_ws("g45_reject")
    cdir, fx = _waiting(f, [5, 6])
    check(reject(f, cdir.name, "req-1") == 0, "FIX", "reject")
    _forge(W, cdir, ctx_edit=_pop_esn)
    w = FakeWatcher(f["root"])
    rc, w = run_loop(f, w)
    cy = jread(cdir / "cycle.json") if (cdir / "cycle.json").is_file() else {}
    check(rc == 1 and cy.get("reason") == "BINDING_MISMATCH" and not w.calls, "G45",
          f"(reject route) rc {rc} {cy.get('reason')} steps {[s for s, _ in w.calls]}")
    out["reject_route"] = cy.get("reason")
    return out


def canon_keys(d):
    return sorted(d) if isinstance(d, dict) else d


def g46_step1_manifest_declares_set():
    """N-a: WATCHER keeps the execution set only when the Step 1 manifest declares it. run() refuses
    STEP1_EXECUTION_SET_UNDECLARED before any child (key absent; manifest missing); approve() the
    same with no approval.json and no step; with the key back, approve proceeds (control)."""
    W = WL()
    f = make_ws("g46")
    mp = f["root"] / "agent_manifests" / "window_optimizer.json"
    good = mp.read_text()
    man = json.loads(good)
    man["default_params"].pop("execution_set_nodes")
    seen, orig = _no_child_probe(W)
    try:
        for what, body in (("key absent", json.dumps(man)), ("manifest missing", None)):
            if body is None:
                mp.unlink()
            else:
                mp.write_text(body)
            rc, w = run_loop(f)
            check(rc == "STEP1_EXECUTION_SET_UNDECLARED", "G46", f"run, {what}: {rc}")
            check(not seen and not w.calls and not cycles(f), "G46",
                  f"run, {what}: child probe {len(seen)} steps {w.calls} cycles {len(cycles(f))}")
    finally:
        W.c13_interface = orig
    mp.write_text(good)
    cdir, fx = _waiting(f, [6])
    mp.write_text(json.dumps(man))
    w = FakeWatcher(f["root"])
    rc = approve(f, cdir.name, "req-1", watcher=w)
    check(rc == "STEP1_EXECUTION_SET_UNDECLARED" and not w.calls and not (cdir / "approval.json").exists(),
          "G46", f"approve, key absent: {rc} {w.calls}")
    mp.write_text(good)
    rc = approve(f, cdir.name, "req-1")
    check(rc == 0, "FIX", f"control: approve with the key: {rc}")
    return "loop start and approve refuse without the Step 1 declaration"


class _EditBeforeStep5(FakeWatcher):
    """mode 'manifest': Step 3 removes diagnostics_level from the workspace's reinforcement.json
    (a mid-cycle edit, attack s26e N-c i); mode 'argv': Step 5's argv is built without the level
    (what WATCHER does for an undeclared key)."""

    def __init__(self, root, mode):
        super().__init__(root)
        self.mode = mode

    def run_step(self, step, params, _loop=None):
        if step == 5 and self.mode == "argv":
            params = {k: v for k, v in params.items() if k != "diagnostics_level"}
        r = super().run_step(step, params, _loop=_loop)
        if step == 3 and self.mode == "manifest":
            rp = self.root / "agent_manifests" / "reinforcement.json"
            m = json.loads(rp.read_text())
            m["default_params"].pop("diagnostics_level")
            rp.write_text(json.dumps(m))
        return r


def g47_step5_checked_before_it_runs():
    """N-c (i): the Step 5 declaration and argv are checked in the loop's step hook immediately
    before Step 5's child starts. (a) the manifest loses the key while Step 3 runs: Step 5 never
    starts (no Step 5 intent in the journal), approval APPROVAL_FAILED with rc
    STEP5_DIAGNOSTICS_UNDECLARED, cycle STOPPED; (b) Step 5's argv lacks the level:
    STEP5_DIAGNOSTICS_ARGV, same; (c) the REAL WatcherAgent._run_step_streaming with the hook
    raises before subprocess.Popen; (d) control: [3, 5, 6] with the key runs all three."""
    W = WL()
    out = {}
    for mode, code in (("manifest", "STEP5_DIAGNOSTICS_UNDECLARED"), ("argv", "STEP5_DIAGNOSTICS_ARGV")):
        f = make_ws(f"g47_{mode}")
        cdir, fx = _waiting(f, [3, 5, 6])
        w = _EditBeforeStep5(f["root"], mode)
        rc = approve(f, cdir.name, "req-1", watcher=w)
        ap = jread(cdir / "approval.json") if (cdir / "approval.json").is_file() else {}
        cy = jread(cdir / "cycle.json") if (cdir / "cycle.json").is_file() else {}
        ran = [s for s, _ in w.calls]
        i5 = [o for o in W.read_jsonl(cdir / "children.jsonl")
              if o.get("event") == "intent" and o.get("kind") == "step" and o.get("step") == 5]
        check(rc == 1 and ap.get("state") == W.A_FAILED and (ap.get("failed") or {}).get("rc") == code,
              "G47", f"({mode}) rc {rc} approval {ap.get('state')} {ap.get('failed')}")
        check(not i5 and 6 not in ran and cy.get("state") == "STOPPED", "G47",
              f"({mode}) Step 5 intent {len(i5)} steps {ran} cycle {cy.get('state')}")
        out[mode] = code
    # (c) real WATCHER: the hook raises before Popen
    WAm = WA()
    tmp = (WORK / "g47_real").resolve()
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "agent_manifests").mkdir(parents=True)
    rman = json.loads((CODE / "agent_manifests" / "reinforcement.json").read_text())
    rman["default_params"].pop("diagnostics_level", None)
    (tmp / "agent_manifests" / "reinforcement.json").write_text(json.dumps(rman))
    hook = W.StepHook(W.ChildJournal(str(tmp / "children.jsonl")),
                      ws=types.SimpleNamespace(root=str(tmp)))
    wa = WAm.WatcherAgent.__new__(WAm.WatcherAgent)
    wa._loop_ctx = hook
    popen = []
    o_popen = subprocess.Popen
    subprocess.Popen = lambda *a, **k: (popen.append(a), o_popen(["true"]))[1]
    try:
        try:
            wa._run_step_streaming(["python3", "step5.py", "--diagnostics-level", "full"], 5, 60)
            got = None
        except W.LoopRefusal as e:
            got = e.code
    finally:
        subprocess.Popen = o_popen
    check(got == "STEP5_DIAGNOSTICS_UNDECLARED" and not popen and hook.refusal is not None
          and not (tmp / "children.jsonl").exists(), "G47",
          f"(c) real _run_step_streaming: {got} popen {len(popen)}")
    out["real_watcher"] = got
    # (d) control
    f = make_ws("g47_control")
    cdir, fx = _waiting(f, [3, 5, 6])
    w = FakeWatcher(f["root"])
    rc = approve(f, cdir.name, "req-1", watcher=w)
    check(rc == 0 and [s for s, _ in w.calls] == [3, 5, 6], "FIX", f"control: {rc} {w.calls and [s for s, _ in w.calls]}")
    return out


GATES = [g01_claim_fixed_path, g02_claim_not_inherited, g03_c13_child_journaled,
         g04_grade_call_recovery_none, g05_approval_precedence, g06_abstain_refs,
         g07_stopped_disposition, g08_fixture_pinned, g09_genesis_exact_missing,
         g10_selected_grade, g11_list_encoding_parser, g12_receipt_cuts, g13_open_tail_before_seal,
         g14_stream_binding, g15_audit_only, g16_result_checks, g17_step_child_outlives_parent,
         g18_approval_binding, g19_seal_k_validation, g20_checkpoint_preflight, g21_default_parity,
         g22_journal_at_popen, g40_step5_diagnostics_level_full,
         g41_fixture_steps_every_cycle, g42_approve_checks_steps, g43_execution_set_required,
         g44_step5_diagnostics_declared, g45_decision_bound_on_every_route,
         g46_step1_manifest_declares_set, g47_step5_checked_before_it_runs]


# ===================================================================== child modes =========
def c13_stub(argv):
    """Stand-in for chapter_13_orchestrator.py --once (lane G interface draft). Grades with the
    real load_sealed_grading. Never prints a draw value."""
    if "--help" in argv:
        flags = ["--once", "--json", "--no-llm", "--pool-source", "--dataset-pointer", "--sealed-arm",
                 "--sealed-ledger", "--pool-grades", "--outcome-known-log"]
        if not os.environ.get("STUB_NO_RESULT_FLAG"):
            flags += ["--result-json", "--loop-cycle-id"]
        if not os.environ.get("STUB_NO_AUDIT_FLAGS"):
            flags += ["--approval-requests", "--audit-request-path"]
        print(" ".join(flags))
        return 0
    a = {}
    i = 0
    while i < len(argv):
        if argv[i].startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            a[argv[i]] = argv[i + 1]
            i += 2
        else:
            a[argv[i]] = True
            i += 1
    time.sleep(float(os.environ.get("STUB_SLEEP_BEFORE", "0")))
    import chapter_13_diagnostics as D
    _p, _act, sg = D.load_sealed_grading(dataset_pointer=a["--dataset-pointer"],
                                         sealed_ledger=a["--sealed-ledger"],
                                         pool_grades=a["--pool-grades"],
                                         sealed_arm=a["--sealed-arm"],
                                         outcome_known_log=a["--outcome-known-log"])
    time.sleep(float(os.environ.get("STUB_SLEEP_AFTER_GRADE", "0")))
    if os.environ.get("STUB_RC"):
        return int(os.environ["STUB_RC"])
    if os.environ.get("STUB_DUE_OVERRIDE") and sg.get("due_grade") is not None:
        sg["due_grade"].update(json.loads(os.environ["STUB_DUE_OVERRIDE"]))
    outcome = os.environ.get("STUB_OUTCOME") or ("no_action_needed" if sg.get("counted_due_new")
                                                 else "no_counted_grade")
    ident = {k: sg.get(k) for k in ("dataset_pointer", "grading_version_id", "grading_dataset_sha256",
                                    "due_target", "primary_arm", "primary_arm_source", "sealed_ledger",
                                    "pool_grades", "outcome_known_log")}
    if os.environ.get("STUB_IDENT_OVERRIDE"):
        ident.update(json.loads(os.environ["STUB_IDENT_OVERRIDE"]))
    req = None
    if outcome in ("pending_approval", "escalated"):
        if os.environ.get("STUB_AUDIT") and a.get("--audit-request-path"):
            Path(a["--audit-request-path"]).write_text(json.dumps({"status": "audit_only", "record_only": True}))
            req = {"mode": "audit_only", "path": a["--audit-request-path"], "status": "audit_only",
                   "request_id": "ch13_stub"}
        if os.environ.get("STUB_WRITE_PENDING"):
            Path("pending_approval.json").write_text(json.dumps({"status": "pending", "steps_to_run": [3, 5, 6]}))
            req = {"mode": "actionable", "path": os.path.abspath("pending_approval.json"), "status": "pending"}
    payload = {"schema": "tfm.c13.once_result.v1",
               "loop_cycle_id": os.environ.get("STUB_CYCLE_ID") or a.get("--loop-cycle-id"),
               "c13_cycle_id": "cycle_stub", "outcome": outcome, "error": None,
               "invocation": {"pid": os.getpid()},
               "inputs": {"outcome_known_log": a.get("--outcome-known-log"), "use_llm": False,
                          "approval_requests": a.get("--approval-requests", "actionable")},
               "sealed": sg, "grading_identity": ident, "approval_request": req, "result": {}}
    payload["payload_sha256"] = sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                                        default=str).encode("utf-8"))
    if os.environ.get("STUB_NO_RESULT"):
        return 0
    rp = a.get("--result-json")
    if rp:
        if os.environ.get("STUB_RESULT_GARBAGE"):
            Path(rp).write_text("{not json")
        else:
            Path(rp).write_text(json.dumps(payload, indent=2, default=str))
    return 0


def loop_child(spec):
    spec = json.loads(spec)
    root = Path(spec["root"])
    W = WL()
    f = {"root": root}
    os.chdir(root)
    if spec["mode"] == "hold_claim":
        ws = W.load_workspace(str(root))
        r = W.LoopRunner(FakeWatcher(root), ws, primary_k=20, c13_cmd=C13_STUB, out=lambda *_: None)
        r.start("hold", None, None, spec.get("runs_dir"))
        (root / "HOLDING").write_text(str(os.getpid()))
        time.sleep(spec.get("seconds", 30))
        return 0
    modes = {int(k): v for k, v in (spec.get("modes") or {}).items()}
    w = FakeWatcher(root, modes)
    if spec["mode"] == "loop":
        rc, _ = run_loop(f, w)
        return rc if isinstance(rc, int) else 9
    if spec["mode"] == "approve":
        r = approve(f, spec["cycle"], spec["request_id"], w)
        return r if isinstance(r, int) else 9
    return 2


# ===================================================================== driver =============
def classify(e):
    if isinstance(e, Missing):
        return "MISSING"
    if isinstance(e, AssertionError):
        return "BEHAVIOUR"
    return "CRASH"


def run_gate(fn):
    try:
        res = fn()
        return {"gate": fn.__name__, "status": "PASS", "detail": res}
    except Exception as e:  # noqa: BLE001
        return {"gate": fn.__name__, "status": "FAIL", "class": classify(e),
                "error": f"{type(e).__name__}: {e}"[:700],
                "tb": traceback.format_exc(limit=5)[-1200:] if classify(e) == "CRASH" else None}


def _gate_id(fn):
    return fn.__name__.split("_")[0].upper()


def main(argv):
    if argv and argv[0] == "--c13-stub":
        return c13_stub(argv[1:])
    if argv and argv[0] == "--loop-child":
        return loop_child(argv[1])
    WORK.mkdir(parents=True, exist_ok=True)
    if "--mutants" in argv:
        i = argv.index("--mutants")
        only = argv[i + 1].split(",") if i + 1 < len(argv) and argv[i + 1].startswith("M") else None
        return run_mutants(only)
    sel = GATES
    if "--only" in argv:
        pfx = argv[argv.index("--only") + 1].upper()
        sel = [g for g in GATES if _gate_id(g).startswith(pfx)]
    results = []
    for fn in sel:
        t = time.time()
        r = run_gate(fn)
        r["seconds"] = round(time.time() - t, 2)
        results.append(r)
        line = f"{r['status']:4s} {fn.__name__:36s} {r['seconds']:7.2f}s"
        if r["status"] == "FAIL":
            line += f"  {r['class']}: {r['error'][:400]}"
            if r.get("tb"):
                line += "\n" + r["tb"]
        print(line, flush=True)
    summary = {"work": str(WORK), "code": str(CODE), "mutant": MUTANT, "mutant_hits": MUT_HITS["n"],
               "results": results}
    (WORK / (f"result_{MUTANT}.json" if MUTANT else "result.json")).write_text(
        json.dumps(summary, indent=2, default=str))
    print(f"RESULT_JSON {json.dumps({'mutant': MUTANT, 'hits': MUT_HITS['n'], 'status': [(r['gate'], r['status'], r.get('error', '')[:300]) for r in results]})}", flush=True)
    n_fail = sum(r["status"] == "FAIL" for r in results)
    print(f"{len(results) - n_fail} passed, {n_fail} failed; outputs {WORK}", flush=True)
    return 1 if n_fail else 0


def run_mutants(only=None):
    rows, unmutated = [], {}

    def _plain(gid):
        if gid not in unmutated:
            env0 = dict(os.environ, WL_SELFTEST_DIR=str(WORK / f"plain_{gid}"), CUDA_VISIBLE_DEVICES="")
            env0.pop("WL_MUTANT", None)
            p0 = subprocess.run([PY, "-u", THIS, "--only", gid], capture_output=True, text=True,
                                env=env0, timeout=1800)
            l0 = next((x for x in p0.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
            unmutated[gid] = bool(l0) and all(x[1] == "PASS" for x in json.loads(l0[12:])["status"])
        return unmutated[gid]

    for mid, (_f, _pairs, gid, desc) in MUTANTS.items():
        if only and mid not in only:
            continue
        if not _plain(gid):
            rows.append((mid, gid, desc, "GATE FAILS UNMUTATED (no verdict)", ""))
            print(f"{mid} {gid} GATE FAILS UNMUTATED  {desc}", flush=True)
            continue
        env = dict(os.environ, WL_MUTANT=mid, WL_SELFTEST_DIR=str(WORK / f"mut_{mid}"), CUDA_VISIBLE_DEVICES="")
        p = subprocess.run([PY, "-u", THIS, "--only", gid], capture_output=True, text=True, env=env,
                           timeout=1800)
        line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
        if line is None:
            rows.append((mid, gid, desc, "ERROR", p.stderr[-300:]))
            print(f"{mid} {gid} ERROR  {p.stderr[-300:]}", flush=True)
            continue
        res = json.loads(line[len("RESULT_JSON "):])
        stat = res["status"][0] if res["status"] else (gid, "NONE", "")
        if res["hits"] == 0:
            verdict = "NOT APPLIED (mutated text not found)"
        elif stat[1] == "PASS":
            verdict = "SURVIVED"
        elif f"[{gid}]" in stat[2]:
            verdict = "KILLED"
        else:
            verdict = "FAILED OTHERWISE"
        rows.append((mid, gid, desc, verdict, stat[2][:200]))
        print(f"{mid} {gid} {verdict:10s} {desc} | {stat[2][:160]}", flush=True)
    (WORK / "mutants.json").write_text(json.dumps(rows, indent=2))
    n_k = sum(r[3] == "KILLED" for r in rows)
    print(f"MUTANTS {n_k}/{len(rows)} killed", flush=True)
    return 0 if n_k == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
