#!/usr/bin/env python3
"""S172 RUN-4 ROUTE-A ROUTING PATCH — acceptance suite.

Governing artifacts:
  docs/TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY.md          (§5, ten requirements)
  docs/TB_RULING_RUN4_ROUTING_PATCH_BRIEF_REVIEW.md           (Blockers 1 and 2)
  docs/S172_RUN4_ROUTING_PATCH_BRIEF_ROUTE_A.md               (revision 2)

Every gate terminates PASS | FAIL | UNAVAILABLE | INCOMPLETE; only PASS accepts
(VIR-3). No gate asserts a tally. Mutants are APPLIED, EXECUTED, DETECTED and
rebound against PRODUCTION module globals (the A8-B2 escape). [B43] The one
source-mutation mutant (M1b) is applied to a TEMP COPY of
`agents/watcher_agent.py` loaded as the live module — the tracked file is
NEVER written, not even to "restore" it if something else changed it mid-run
(M1b is marked INVALID and the change stays put) — so a SIGKILL cannot leave
a mutated file in the tree, and stale /tmp copies from a killed run are swept
on the next start.
"""
import ast
import copy
import hashlib
import importlib
import itertools
import json
import math
import os
import shutil
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from fixtures import run4_routing_clean_control as FX          # noqa: E402
from fixtures import run4_pin_harness as H                     # noqa: E402
# [MINER ADMISSION-STALL brief, Part 2] The SUCCESSOR builder: the frozen stub boundary
# plus the stage-1 search collaborator. Every gate builds through it EXCEPT
# G-UNPINNED-IDENTICAL, which keeps the frozen module for its 69ca910 comparison.
from fixtures import run4_routing_search_control as FXS         # noqa: E402
# [B43, s128a F7] the search fixture's throwaway ledgers go to the system temp
# dir, never into the checkout (its default, data/run4_fixture_tmp, was left
# behind by every run, and held a .db inside the real tree on a SIGKILL
# mid-gate). Set HERE, not in the fixture: the fixture's own bytes are pinned
# by sha256 in the b11b6fd successor control (search_fixture_sha256), so editing
# it would invalidate G-UNPINNED-SUCCESSOR's oracle. Same seam as
# tests/fixtures/l5_fresh_process_probe.py (`S._SCRATCH = d`).
import tempfile as _tempfile                                    # noqa: E402
from fixtures import run4_search_fixture as _S_FIX              # noqa: E402
_S_FIX._SCRATCH = _tempfile.gettempdir()
# With the loop-back switch on, run_pipeline uses the decision log's folder and the database in the
# working directory: _drive_pipeline runs in this folder, with a copy of the shipped switch file.
_LOG_DIR = _tempfile.TemporaryDirectory(prefix="run4_routing_log_")
shutil.copy(os.path.join(ROOT, "watcher_policies.json"), _LOG_DIR.name)

import agents.watcher_agent as W                               # noqa: E402

CONTROL = os.path.join(HERE, "fixtures", "run4_clean_control_69ca910.txt")
SEVEN = set(FX.SEVEN)
PINS = dict(FX.PIN_VALUES)
RESULTS = []


def record(name, verdict, detail=""):
    RESULTS.append((name, verdict, detail))
    print(f"  [{verdict:10s}] {name}" + (f"  — {detail}" if detail else ""))
    return verdict == "PASS"


def load_control():
    with open(CONTROL) as fh:
        return json.load(fh)


# ═══════════════════════════════════════════════════════════════════════════
# GATES
# ═══════════════════════════════════════════════════════════════════════════

def g_allowlist_exact():
    """8b — the allowlist is an exact literal seven, never derived."""
    got = set(W.STEP1_EXPLICIT_PIN_KEYS)
    if got != SEVEN:
        return record("G-ALLOWLIST-EXACT", "FAIL", f"set mismatch: {got ^ SEVEN}")
    hazardous = {"forward_threshold", "reverse_threshold",
                 "search_strategy", "seed_count"}
    leaked = hazardous & got
    if leaked:
        return record("G-ALLOWLIST-EXACT", "FAIL", f"hazardous names present: {leaked}")
    if "warm_start_session" in got:
        return record("G-ALLOWLIST-EXACT", "FAIL", "eighth key in allowlist")

    # AST arm: the constant is a literal frozenset of Str, not built from data.
    src = open(os.path.join(ROOT, "agents/watcher_agent.py")).read()
    tree = ast.parse(src)
    node = None
    for n in ast.walk(tree):
        if (isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == "STEP1_EXPLICIT_PIN_KEYS"):
            node = n.value
    if node is None:
        return record("G-ALLOWLIST-EXACT", "INCOMPLETE", "assignment not found")
    ok = (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id == "frozenset" and len(node.args) == 1
          and isinstance(node.args[0], ast.Set)
          and all(isinstance(e, ast.Constant) and isinstance(e.value, str)
                  for e in node.args[0].elts))
    if not ok:
        return record("G-ALLOWLIST-EXACT", "FAIL",
                      "constant is not a literal frozenset of strings")
    for bad in ("args_map", "default_params", "json", "manifest"):
        if bad in ast.dump(node):
            return record("G-ALLOWLIST-EXACT", "FAIL", f"derived from {bad}")
    return record("G-ALLOWLIST-EXACT", "PASS",
                  f"7 literals, 4 hazardous names absent, eighth key absent")


def g_unpinned_identical():
    """4 — unpinned argv list-equal to the STEP-0 pre-edit capture."""
    try:
        ctl = load_control()
    except Exception as e:
        return record("G-UNPINNED-IDENTICAL", "UNAVAILABLE", f"control unreadable: {e}")
    if FX.fixture_sha256() != ctl["fixture_module_sha256"]:
        return record("G-UNPINNED-IDENTICAL", "INCOMPLETE",
                      "fixture module changed since capture — oracle invalid")
    try:
        got = FX.build_argv(W, FX.CONTROL_PARAMS)
    except RuntimeError as e:
        return record("G-UNPINNED-IDENTICAL", "INCOMPLETE", str(e))
    want = ctl["argv_unpinned"]
    if got != want:
        diff = [(i, a, b) for i, (a, b) in
                enumerate(itertools.zip_longest(got, want)) if a != b]
        return record("G-UNPINNED-IDENTICAL", "FAIL", f"argv diverged at {diff[:4]}")
    return record("G-UNPINNED-IDENTICAL", "PASS",
                  f"list-equal, {len(got)} tokens, vs {ctl['base_commit'][:7]}")


# ── [MINER ADMISSION-STALL brief, Part 2, 2026-11-14] THE SUCCESSOR COMPARISON ──
#
# WHAT G-UNPINNED-IDENTICAL CAN AND CANNOT SHOW ON TODAY'S TREE. Its oracle is intact
# (frozen module restored byte-for-byte, sha check passes) but it cannot PASS: since
# stage 1 (`915d382`) Step 1 is scheduled from the open Step 1 search, and the frozen
# boundary has no search lookup, so run_step fails closed before any command exists and
# the gate reports INCOMPLETE. It still guards its own oracle (any edit to the frozen
# module reds it as "oracle invalid"). It no longer certifies today's unpinned argv.
#
# That job passes to G-UNPINNED-SUCCESSOR, scoped as Beta X-MINER-START R1 Q6 requires:
#   * an INDEPENDENT control: the unpinned argv captured from b11b6fd — the tree before
#     the miner seed-start change and before this brief's changes — under the stage-1
#     search collaborator (tests/capture_run4_search_control.py; WATCHER is byte-
#     identical b11b6fd..7b9184a, so it was not captured from the candidate);
#   * the stage-1 scheduling changes NAMED: against the frozen 69ca910 argv, exactly
#     `--seed-start 0 -> the search's first gap` and an inserted
#     `--step1-search-id <id>`; every other token equal, in order;
#   * the boundary of the successor harness itself gated (G-SUCCESSOR-BOUNDARY).
# COMPARISON BOUNDARY: argv construction by run_step(1) on the unpinned path, with the
# same stubs as the frozen control plus the search; not dispatch, not the child.
SUCCESSOR_CONTROL = os.path.join(HERE, "fixtures", "run4_search_control_b11b6fd.txt")
SUCCESSOR_BASE = "b11b6fde7ab57321b42c418f87af8cc2c75c814d"


def g_unpinned_successor():
    """4 (successor) — unpinned argv list-equal to the b11b6fd search-collaborator
    control, and differing from the frozen 69ca910 argv by exactly the two named
    stage-1 scheduling changes."""
    import subprocess
    try:
        ctl = json.load(open(SUCCESSOR_CONTROL))
        frozen = load_control()
    except Exception as e:
        return record("G-UNPINNED-SUCCESSOR", "UNAVAILABLE", f"control unreadable: {e}")
    if ctl.get("completion_sentinel") != "CAPTURE COMPLETE":
        return record("G-UNPINNED-SUCCESSOR", "INCOMPLETE", "successor control incomplete")
    from fixtures import run4_search_fixture as _S
    shas = {"frozen_fixture_sha256": FX.fixture_sha256(),
            "successor_module_sha256": FXS.module_sha256(),
            "search_fixture_sha256": hashlib.sha256(open(_S.__file__, "rb").read()).hexdigest()}
    changed = [k for k, v in shas.items() if ctl.get(k) != v]
    if changed:
        return record("G-UNPINNED-SUCCESSOR", "INCOMPLETE",
                      f"fixture changed since the successor capture: {changed} — oracle invalid")
    if ctl.get("base_commit") != SUCCESSOR_BASE:
        return record("G-UNPINNED-SUCCESSOR", "INCOMPLETE", "control not from b11b6fd")
    committed = subprocess.run(["git", "-C", ROOT, "show", f"{SUCCESSOR_BASE}:agents/watcher_agent.py"],
                               capture_output=True).stdout
    if hashlib.sha256(committed).hexdigest() != ctl.get("watcher_sha256_committed"):
        return record("G-UNPINNED-SUCCESSOR", "INCOMPLETE",
                      "control's WATCHER digest is not b11b6fd's")
    try:
        got = FXS.build_argv(W, FXS.CONTROL_PARAMS)
    except RuntimeError as e:
        return record("G-UNPINNED-SUCCESSOR", "INCOMPLETE", str(e))
    want = ctl["argv_unpinned"]
    if got != want:
        diff = [(i, a, b) for i, (a, b) in
                enumerate(itertools.zip_longest(got, want)) if a != b]
        return record("G-UNPINNED-SUCCESSOR", "FAIL", f"argv diverged at {diff[:4]}")
    # The named stage-1 delta against the frozen 69ca910 argv, and nothing else.
    f_argv = frozen["argv_unpinned"]
    if got.count("--step1-search-id") != 1 or got.index("--step1-search-id") + 2 != len(got):
        return record("G-UNPINNED-SUCCESSOR", "FAIL", "--step1-search-id not the final pair")
    sid = got[-1]
    if not sid.startswith("s1s-"):
        return record("G-UNPINNED-SUCCESSOR", "FAIL", f"search id {sid!r}")
    core = got[:-2]
    if len(core) != len(f_argv):
        return record("G-UNPINNED-SUCCESSOR", "FAIL",
                      f"token count {len(core)} != frozen {len(f_argv)} (besides the id)")
    delta = [(i, a, b) for i, (a, b) in enumerate(zip(f_argv, core)) if a != b]
    i_ss = f_argv.index("--seed-start") + 1
    want_delta = [(i_ss, "0", str(_S.RUN4_RANGE[0]))]
    if delta != want_delta:
        return record("G-UNPINNED-SUCCESSOR", "FAIL",
                      f"delta vs 69ca910 {delta[:4]} != the named stage-1 change {want_delta}")
    return record("G-UNPINNED-SUCCESSOR", "PASS",
                  f"list-equal to b11b6fd control ({len(got)} tokens); vs 69ca910 exactly "
                  f"--seed-start 0->{_S.RUN4_RANGE[0]} and +--step1-search-id")


# The successor builder's declared delta from the frozen builder, statement by statement
# (ast.unparse of the two `build_argv` bodies, docstrings and comments excluded).
_BOUNDARY_REMOVED = [
    "for (name, val) in (('check_output_freshness', lambda step: (False, 'clean-control: stale', False)), ('p05_freeze_dataset', lambda run_label='watcher': types.SimpleNamespace(path='/home/michael/distributed_prng_analysis/daily3.json', sha256='0' * 64, size=0, record_count=0, manifest_id='clean-control')), ('p05_resolve_dataset_path', lambda p: str(p))):",
    "stub_db_mod.DistributedPRNGDatabase = _StubDB",
]
_BOUNDARY_ADDED = [
    "for (name, val) in (('check_output_freshness', lambda step: (False, 'clean-control: stale', False)), ('p05_freeze_dataset', lambda run_label='watcher': _S.stub_frozen_dataset('/home/michael/distributed_prng_analysis/daily3.json')), ('p05_resolve_dataset_path', lambda p: str(p))):",
    "stub_db_mod.DistributedPRNGDatabase = _S.SearchDB",
    "_search_cleanup = None",
    "    _search_cleanup = _S.open_run4_search(agent_mod, agent, params, _S.SearchDB.pin_bundle)",
    "    if _search_cleanup is not None:",
    "        _search_cleanup()",
]


def g_successor_boundary():
    """The successor harness is the frozen stub boundary plus the declared search
    collaborator — nothing else (no stub added, removed or loosened)."""
    import difflib

    def body(mod):
        tree = ast.parse(open(mod.__file__).read())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "build_argv")
        stmts = fn.body
        if (stmts and isinstance(stmts[0], ast.Expr)
                and isinstance(stmts[0].value, ast.Constant)):
            stmts = stmts[1:]
        return ast.unparse(ast.Module(body=stmts, type_ignores=[])).splitlines()

    a, b = body(FX), body(FXS)
    removed, added = [], []
    for l in difflib.unified_diff(a, b, lineterm="", n=0):
        if l.startswith(("---", "+++", "@@")):
            continue
        (removed if l.startswith("-") else added).append(l[1:])
    if removed != _BOUNDARY_REMOVED or added != _BOUNDARY_ADDED:
        return record("G-SUCCESSOR-BOUNDARY", "FAIL",
                      f"undeclared delta: removed {removed} added {added}")
    for k in ("SEVEN", "CONTROL_PARAMS", "PIN_VALUES"):
        if getattr(FXS, k) is not getattr(FX, k):
            return record("G-SUCCESSOR-BOUNDARY", "FAIL", f"{k} not the frozen object")
    return record("G-SUCCESSOR-BOUNDARY", "PASS",
                  f"frozen boundary + declared search collaborator only "
                  f"({len(removed)} replaced, {len(added) - len(removed)} added statements)")


def g_chain():
    """1 — all seven survive WATCHER --params -> argv."""
    argv = H.build_argv_with_pin(W, FX.CONTROL_PARAMS, PINS)
    pairs = H.warm_pairs(argv)
    if set(pairs) != SEVEN:
        return record("G-CHAIN", "FAIL", f"routed {sorted(pairs)}")
    if len([v for v in PINS.values() if v is not None]) != 7:
        return record("G-CHAIN", "INCOMPLETE", "fixture did not supply seven values")
    return record("G-CHAIN", "PASS", f"7/7 routed to argv ({len(argv)} tokens)")


def g_exact():
    """2 — value AND type equality; never object identity."""
    argv = H.build_argv_with_pin(W, FX.CONTROL_PARAMS, PINS)
    pairs = H.warm_pairs(argv)
    bad = []
    for k, want in PINS.items():
        raw = pairs.get(k)
        if raw is None:
            bad.append(f"{k}: absent")
            continue
        # argv carries str(value); parse back in the declared type and require
        # both value AND type equality. `is` is deliberately never used.
        got = type(want)(raw) if not isinstance(want, bool) else (raw == "True")
        if type(got) is not type(want) or got != want:
            bad.append(f"{k}: {got!r}({type(got).__name__}) != {want!r}({type(want).__name__})")
    if bad:
        return record("G-EXACT", "FAIL", "; ".join(bad))
    if pairs["warm_start_session_idx"] != "1":
        return record("G-EXACT", "FAIL",
                      f"session_idx={pairs['warm_start_session_idx']} (the :780 default is 0)")
    return record("G-EXACT", "PASS",
                  "7/7 value+type equal; session_idx==1 as int; thresholds 0.71/0.47 intact")


def g_partial_closed():
    """5 — every one of the 126 proper non-empty subsets fails closed."""
    keys = sorted(SEVEN)
    checked = 0
    for r in range(1, 7):
        for combo in itertools.combinations(keys, r):
            params = dict(FX.CONTROL_PARAMS)
            params.update({k: PINS[k] for k in combo})
            try:
                W.capture_step1_pin_bundle(params)
            except W.Step1PinBundleError as e:
                msg = str(e)
                if not all(k in msg for k in combo):
                    return record("G-PARTIAL-CLOSED", "FAIL",
                                  f"error omits supplied keys for {combo}")
                checked += 1
                continue
            return record("G-PARTIAL-CLOSED", "FAIL", f"partial pin ACCEPTED: {combo}")
    if checked != 126:
        return record("G-PARTIAL-CLOSED", "INCOMPLETE", f"only {checked} subsets exercised")
    # The six-key subset that drops session_idx is the dangerous one (brief §3.4)
    six = tuple(k for k in keys if k != "warm_start_session_idx")
    p = dict(FX.CONTROL_PARAMS); p.update({k: PINS[k] for k in six})
    try:
        W.capture_step1_pin_bundle(p)
        return record("G-PARTIAL-CLOSED", "FAIL", "six-key/no-session_idx accepted")
    except W.Step1PinBundleError:
        pass
    return record("G-PARTIAL-CLOSED", "PASS",
                  "126/126 subsets rejected, incl. the session_idx-dropping six")


def g_eighth():
    """5b — warm_start_session never routes, pinned or unpinned."""
    for label, bundle in (("unpinned", None), ("pinned", PINS)):
        params = dict(FX.CONTROL_PARAMS)
        params["warm_start_session"] = "midday"
        argv = (FXS.build_argv(W, params) if bundle is None
                else H.build_argv_with_pin(W, params, bundle))
        if any(t.startswith("--warm-start-session") and not
               t.startswith("--warm-start-session-idx") for t in argv):
            return record("G-EIGHTH", "FAIL", f"eighth key routed on {label} path")
    return record("G-EIGHTH", "PASS", "absent on both paths")


def g_no_synth():
    """6 — retry carry-forward cannot synthesize; a real bundle may replay."""
    # (a) WATCHER manufactures the seven into retry_params; frozen record empty.
    synthesized = dict(FX.CONTROL_PARAMS)
    synthesized.update(PINS)                       # as if retry/LLM injected them
    argv = FXS.build_argv(W, synthesized)          # no _pin_bundle threaded
    if H.warm_pairs(argv):
        return record("G-NO-SYNTH", "FAIL", "synthesized values reached argv")
    # (b) an operator who DID supply all seven replays legitimately
    argv2 = H.build_argv_with_pin(W, synthesized, PINS)
    if set(H.warm_pairs(argv2)) != SEVEN:
        return record("G-NO-SYNTH", "FAIL", "legitimate replay was blocked")
    return record("G-NO-SYNTH", "PASS",
                  "synthesis routes 0/7; operator-supplied bundle replays 7/7")


def g_no_llm():
    """7 — LLM proposals cannot create these keys."""
    for step in (1, 5):
        proposed = {k: PINS[k] for k in SEVEN}
        bundle = W.capture_step1_pin_bundle(proposed)   # complete, but LLM-origin
        # The authority is the INVOCATION bundle, not any dict shaped like one:
        # run_pipeline captures before the LLM loop, so an LLM-built dict is
        # never the bundle threaded to run_step.
        if W._step1_explicit_pin(step, None) is not None:
            return record("G-NO-LLM", "FAIL", f"pin asserted with no bundle at step {step}")
        if step != 1 and W._step1_explicit_pin(step, bundle) is not None:
            return record("G-NO-LLM", "FAIL", f"pin asserted on step {step}")
    argv = FXS.build_argv(W, {**FX.CONTROL_PARAMS, **PINS})
    if H.warm_pairs(argv):
        return record("G-NO-LLM", "FAIL", "LLM-shaped params reached argv unthreaded")
    return record("G-NO-LLM", "PASS", "no bundle -> no pin, step-scoped, 0/7 routed")


def g_provenance():
    """8 — marker present pinned, ABSENT unpinned."""
    import logging

    class Cap(logging.Handler):
        def __init__(self): super().__init__(); self.lines = []
        def emit(self, r): self.lines.append(r.getMessage())

    out = {}
    for label, bundle in (("unpinned", None), ("pinned", PINS)):
        cap = Cap()
        W.logger.addHandler(cap)
        try:
            if bundle is None:
                FXS.build_argv(W, FX.CONTROL_PARAMS)
            else:
                H.build_argv_with_pin(W, FX.CONTROL_PARAMS, bundle)
        finally:
            W.logger.removeHandler(cap)
        out[label] = [l for l in cap.lines if "step1_pin_source" in l]
    if out["unpinned"]:
        return record("G-PROVENANCE", "FAIL",
                      f"marker present on unpinned run: {out['unpinned'][:1]}")
    if not out["pinned"]:
        return record("G-PROVENANCE", "FAIL", "marker absent on pinned run")
    if W.STEP1_PIN_SOURCE_MARKER not in " ".join(out["pinned"]):
        return record("G-PROVENANCE", "FAIL", "marker value wrong")

    # ---- structured-result arm, both directions (brief §4) ----------------
    # The log record alone leaves the acceptance record dependent on scraping
    # text. Brief §4 promises the marker in the step's STRUCTURED RESULT too.
    kmark, kargv = W.STEP1_PIN_PROVENANCE_KEY, W.STEP1_PIN_ARGV_KEY

    argv_p, res_p = H.build_result(W, FX.CONTROL_PARAMS, PINS)
    if not isinstance(res_p, dict):
        return record("G-PROVENANCE", "INCOMPLETE",
                      f"pinned dispatch returned {type(res_p).__name__}, not a result dict")
    if kmark not in res_p:
        return record("G-PROVENANCE", "FAIL",
                      f"structured result carries no {kmark} on the pinned path")
    if res_p[kmark] != W.STEP1_PIN_SOURCE_MARKER:
        return record("G-PROVENANCE", "FAIL",
                      f"structured {kmark}={res_p[kmark]!r}")
    if kargv not in res_p:
        return record("G-PROVENANCE", "FAIL",
                      f"structured result carries no {kargv} — the marker proves "
                      "authority but nothing records what it requested")
    if not isinstance(res_p[kargv], list):
        return record("G-PROVENANCE", "FAIL",
                      f"{kargv} is {type(res_p[kargv]).__name__}, not a list")
    # A FAITHFUL record of the argv actually built — deliberately NOT an
    # assertion that warm-start flags are present. Authority and routing are
    # separate facts; routing is G-CHAIN's. This is what keeps the gate green
    # under M1b, where the pin is genuinely authorized and genuinely stripped.
    if res_p[kargv] != argv_p:
        return record("G-PROVENANCE", "FAIL",
                      f"{kargv} does not match the argv actually built")

    argv_u, res_u = H.build_result(W, FX.CONTROL_PARAMS, None)
    if not isinstance(res_u, dict):
        return record("G-PROVENANCE", "INCOMPLETE",
                      f"unpinned dispatch returned {type(res_u).__name__}, not a result dict")
    present = [k for k in (kmark, kargv) if k in res_u]
    if present:
        # ABSENT, not None: `in` is the test, so a None placeholder fails here.
        return record("G-PROVENANCE", "FAIL",
                      f"unpinned structured result carries {present} "
                      f"(values {[res_u[k] for k in present]!r})")

    return record("G-PROVENANCE", "PASS",
                  f"log + structured result: {kmark}/{kargv} present pinned "
                  f"({len(res_p[kargv])}-token argv recorded), both keys ABSENT "
                  "(not null/empty) unpinned")


def _drive_pipeline(agent, params, operator_pin=None):
    """Run one run_pipeline invocation, capturing the argv its run_step builds.

    `operator_pin` goes through the OPERATOR-AUTHORITY CHANNEL (R1 Blocker 1),
    exactly as the real CLI seam supplies it. Ordinary `params` never carries
    the seven on a legitimate invocation, because the CLI MOVES them.
    """
    seen = {}
    real = W.WatcherAgent.run_step

    def spy(self, step, p=None, *, _pin_bundle=None):
        # Record what run_pipeline threaded, then build the argv through the
        # GENUINE run_step. The spy must be un-installed for that call: the
        # harness resolves `WatcherAgent.run_step` at call time, so leaving the
        # spy installed makes it capture itself and recurse.
        seen["bundle"] = _pin_bundle
        W.WatcherAgent.run_step = real
        try:
            seen["argv"] = H.build_argv_with_pin(W, p, _pin_bundle)
        finally:
            W.WatcherAgent.run_step = spy
        return {"success": True, "skipped": False}

    W.WatcherAgent.run_step = spy
    saved = {}
    for n, v in (("check_safety", lambda: True),
                 ("notify_telegram", lambda *a, **k: None),
                 ("PROGRESS_DISPLAY_AVAILABLE", False),
                 ("check_training_health", lambda *a, **k: {"action": "PROCEED"})):
        saved[n] = getattr(W, n, None)
        setattr(W, n, v)
    agent._pipeline_running = True
    agent._get_step_trials = lambda *a, **k: 1
    _dec = types.SimpleNamespace(
        recommended_action="proceed", confidence=1.0, reasoning="gate",
        warnings=[], suggested_param_adjustments={})
    agent.evaluate_results = lambda *a, **k: (_dec, {})
    # False -> `should_continue` is false -> the loop breaks after ONE step.
    # Exactly one dispatch per invocation is what this gate needs.
    agent.execute_decision = lambda *a, **k: False
    cwd = os.getcwd()
    os.chdir(_LOG_DIR.name)
    try:
        seen["returned"] = W.WatcherAgent.run_pipeline(
            agent, 1, 1, params, _operator_pin_params=operator_pin)
    finally:
        os.chdir(cwd)
        W.WatcherAgent.run_step = real
        for n, v in saved.items():
            setattr(W, n, v)
    return seen


def g_invocation_isolation():
    """10b — two run_pipeline invocations on ONE agent; no leakage."""
    agent = W.WatcherAgent.__new__(W.WatcherAgent)
    agent.config = types.SimpleNamespace(
        manifests_dir=os.path.join(ROOT, "agent_manifests"),
        force_steps=set(), get_step_timeout_minutes=lambda s: 600,
        log_file=os.path.join(_LOG_DIR.name, "watcher_decisions.jsonl"), step1_manifest_pin=False,
        daemon_state_file=os.path.join(ROOT, "daemon_state.json"))
    agent.retry_counts = {}
    agent.current_step = 1

    # The CLI seam MOVES the seven, so a legitimate pinned invocation carries
    # ordinary params WITHOUT them plus the authority channel WITH them.
    ordinary, authority = W.split_operator_pin_params({**FX.CONTROL_PARAMS, **PINS})
    first = _drive_pipeline(agent, ordinary, authority)
    if first.get("bundle") is None:
        return record("G-INVOCATION-ISOLATION", "INCOMPLETE",
                      "first invocation carried no bundle — nothing to leak")
    if set(H.warm_pairs(first["argv"])) != SEVEN:
        return record("G-INVOCATION-ISOLATION", "FAIL", "pinned invocation routed < 7")

    agent.current_step = 1
    second = _drive_pipeline(agent, dict(FX.CONTROL_PARAMS))
    if second.get("bundle") is not None:
        return record("G-INVOCATION-ISOLATION", "FAIL",
                      "second invocation inherited a pin bundle")
    if H.warm_pairs(second["argv"]):
        return record("G-INVOCATION-ISOLATION", "FAIL",
                      "warm-start routed on the second, unpinned invocation")

    leaked = [a for a in vars(agent)
              if any(k in str(getattr(agent, a, "")) for k in SEVEN)]
    if leaked:
        return record("G-INVOCATION-ISOLATION", "FAIL",
                      f"instance attributes hold pins: {leaked}")
    try:
        with open(agent.config.daemon_state_file) as fh:
            blob = fh.read()
        if any(k in blob for k in SEVEN):
            return record("G-INVOCATION-ISOLATION", "FAIL", "pins persisted to daemon state")
        state = "daemon_state read, clean"
    except FileNotFoundError:
        state = "daemon_state absent"
    except Exception as e:
        return record("G-INVOCATION-ISOLATION", "UNAVAILABLE", f"state unreadable: {e}")
    return record("G-INVOCATION-ISOLATION", "PASS",
                  f"invocation 1 routes 7/7, invocation 2 routes 0/7; {state}")


def g_one_trial():
    """3 — window_trials=1 reaches the optimizer as --trials 1 (one pinned trial)."""
    argv = H.build_argv_with_pin(W, FX.CONTROL_PARAMS, PINS)
    if "--trials" not in argv:
        return record("G-ONE-TRIAL", "INCOMPLETE", "--trials absent from argv")
    if argv[argv.index("--trials") + 1] != "1":
        return record("G-ONE-TRIAL", "FAIL",
                      f"--trials {argv[argv.index('--trials') + 1]}")
    return record("G-ONE-TRIAL", "PASS",
                  "--trials 1 with all seven pinned; the single trial is the enqueued one "
                  "(enqueue is window_optimizer_bayesian.py:774-786, unchanged by this patch)")


def g_origin():
    """R1 BLOCKER 1 — authority is ORIGIN, not presence.

    The seven in ordinary `run_pipeline(params=...)` with no authority must
    route 0/7 and carry no provenance; the same seven through the operator
    authority channel must route 7/7 with provenance. This is the distinction
    the previous patch could not make: it inferred authority from the presence
    of a complete bundle in generic params, which a live programmatic caller
    (`chapter_13_triggers.py:616`) can also produce.
    """
    def _fresh_agent():
        a = W.WatcherAgent.__new__(W.WatcherAgent)
        a.config = types.SimpleNamespace(
            manifests_dir=os.path.join(ROOT, "agent_manifests"),
            force_steps=set(), get_step_timeout_minutes=lambda s: 600,
            log_file=os.path.join(_LOG_DIR.name, "watcher_decisions.jsonl"), step1_manifest_pin=False,
            daemon_state_file=os.path.join(ROOT, "daemon_state.json"))
        a.retry_counts = {}
        a.current_step = 1
        return a

    # ---- arm 1: seven in ordinary params, NO authority --------------------
    impostor = {**FX.CONTROL_PARAMS, **PINS}
    unauth = _drive_pipeline(_fresh_agent(), impostor, None)
    if unauth.get("bundle") is not None:
        return record("G-ORIGIN", "FAIL",
                      "a caller acquired pin authority from ordinary params")
    if unauth.get("argv") and H.warm_pairs(unauth["argv"]):
        return record("G-ORIGIN", "FAIL",
                      "warm-start flags routed without operator authority")
    ret = unauth.get("returned") or {}
    # Beta prefers fail-LOUD; the essential property is that authority is never
    # acquired. Assert both: blocked, and blocked for the stated reason.
    if ret.get("blocked_by") != "step1_unauthorized_warm_start_pin":
        return record("G-ORIGIN", "FAIL",
                      f"unauthorized pin was not failed loud: blocked_by="
                      f"{ret.get('blocked_by')!r}")
    if W.STEP1_PIN_PROVENANCE_KEY in ret:
        return record("G-ORIGIN", "FAIL", "provenance stamped on a blocked run")

    # ---- arm 2: the same seven through the authority channel --------------
    ordinary, authority = W.split_operator_pin_params(dict(impostor))
    if set(authority) != SEVEN:
        return record("G-ORIGIN", "INCOMPLETE",
                      f"CLI seam did not move the seven: {sorted(authority)}")
    if SEVEN & set(ordinary):
        return record("G-ORIGIN", "FAIL",
                      f"seam DUPLICATED instead of MOVED: {sorted(SEVEN & set(ordinary))}")
    auth_run = _drive_pipeline(_fresh_agent(), ordinary, authority)
    if auth_run.get("bundle") is None:
        return record("G-ORIGIN", "FAIL", "authority channel granted no bundle")
    if set(H.warm_pairs(auth_run["argv"])) != SEVEN:
        return record("G-ORIGIN", "FAIL",
                      f"authorized run routed {sorted(H.warm_pairs(auth_run['argv']))}")

    # ---- arm 3: the two live programmatic callers default to no authority --
    import inspect
    sig = inspect.signature(W.WatcherAgent.run_pipeline)
    prm = sig.parameters.get("_operator_pin_params")
    if prm is None or prm.default is not None:
        return record("G-ORIGIN", "FAIL",
                      "authority channel is not a defaulted keyword — existing "
                      "callers would not default to zero authority")
    if prm.kind is not inspect.Parameter.KEYWORD_ONLY:
        return record("G-ORIGIN", "FAIL",
                      "authority channel is positional — a caller could supply "
                      "it by accident")
    return record("G-ORIGIN", "PASS",
                  "ordinary params -> 0/7 + fail-loud + no provenance; "
                  "authority channel -> 7/7 + provenance; channel is "
                  "keyword-only defaulting to None")


def g_value_usable():
    """R1 BLOCKER 2 — present-but-non-routable values fail loud.

    G-PARTIAL-CLOSED tests ABSENT keys. This sibling tests keys that are
    PRESENT but carry a value the `:2009-2018` command builder treats as
    absent, which previously produced a complete "authorized" bundle that
    logged a seven-key pin while the builder routed fewer, or zero.
    """
    cases = []
    keys = sorted(SEVEN)

    # 7 individually None, 7 individually '' (Beta's stated minimum), plus the
    # two bool cases the builder's OTHER branch drops or mangles.
    for bad, label in ((None, "None"), ("", "empty"), (False, "False"), (True, "True")):
        for k in keys:
            t = dict(PINS)
            t[k] = bad
            cases.append((f"{k}={label}", t))
    # all-seven variants
    for bad, label in ((None, "None"), ("", "empty")):
        cases.append((f"all-seven={label}", {k: bad for k in keys}))

    accepted = []
    for label, bundle in cases:
        try:
            got = W.capture_step1_pin_bundle(bundle)
        except W.Step1PinBundleError:
            continue
        # Silent collapse to "unpinned" is ALSO a failure: the ruling requires
        # a malformed explicit pin to fail, not to vanish.
        accepted.append(f"{label} -> {'ACCEPTED' if got else 'silently unpinned'}")
    if accepted:
        return record("G-VALUE-USABLE", "FAIL",
                      f"{len(accepted)} non-routable bundle(s) not rejected: {accepted[:4]}")
    if len(cases) < 15:
        return record("G-VALUE-USABLE", "INCOMPLETE",
                      f"only {len(cases)} negative cases (ruling requires >= 15)")

    # Non-vacuity: the very same shape with usable values must be ACCEPTED,
    # or this gate would pass on a capture that rejects everything.
    ok = W.capture_step1_pin_bundle(dict(PINS))
    if ok is None or set(ok) != SEVEN:
        return record("G-VALUE-USABLE", "INCOMPLETE",
                      "the valid control bundle was not accepted — the "
                      "rejections above prove nothing")
    if list(ok) != sorted(SEVEN):
        return record("G-VALUE-USABLE", "FAIL",
                      f"bundle key order is not deterministic: {list(ok)}")
    return record("G-VALUE-USABLE", "PASS",
                  f"{len(cases)} present-but-non-routable bundles rejected "
                  f"(7 None, 7 '', 7 False, 7 True, 2 all-seven); valid control "
                  "accepted in sorted key order")


def _capture_resolution_kwargs(params):
    """Drive the REAL `_ensure_execution_set` and return the kwargs it hands to
    `resolve_execution_set`. `_ensure_execution_set` imports from
    `execution_set` INSIDE the function, so patching the module attributes
    reaches the call site. Nothing contacts the fleet."""
    import execution_set as ES

    seen = {}
    names = ("_peek_execution_set", "resolve_execution_set", "freeze_execution_set")
    saved = {n: getattr(ES, n) for n in names}

    # `_ensure_execution_set` logs `s.describe()` on the frozen set, so the
    # sentinel must satisfy that surface — a bare string makes the gate raise
    # on the stub rather than on the property under test.
    sentinel = types.SimpleNamespace(describe=lambda: "parity-lock-sentinel")

    def _resolve(**kw):
        seen.update(kw)
        return sentinel

    ES._peek_execution_set = lambda: None
    ES.resolve_execution_set = _resolve
    ES.freeze_execution_set = lambda s: s
    try:
        agent = W.WatcherAgent.__new__(W.WatcherAgent)
        agent.config = types.SimpleNamespace(
            manifests_dir=os.path.join(ROOT, "agent_manifests"))
        W.WatcherAgent._ensure_execution_set(agent, params)
    finally:
        for n, v in saved.items():
            setattr(ES, n, v)
    return seen


def g_parity_inert():
    """PARITY REGRESSION LOCK — the mirror is live, and provably cannot move
    execution-set resolution.

    `_step1_declared_params` mirrors the seven so the two notions of "declared"
    cannot drift (brief §3.1). That mirror runs on ANY params dict carrying the
    seven, with or without pin authority, so its inertness for fleet resolution
    is load-bearing and must be locked by gate rather than by inspection.

    Three arms. Arm 1: the mirror is real (not dead code). Arm 2: the kwargs
    actually handed to `resolve_execution_set` are identical with and without
    the seven. Arm 3 is this gate's own fault-injection control — a key that
    SHOULD move resolution does move it, so arm 2's equality is not vacuous.
    """
    agent = W.WatcherAgent.__new__(W.WatcherAgent)
    agent.config = types.SimpleNamespace(
        manifests_dir=os.path.join(ROOT, "agent_manifests"))

    plain = dict(FX.CONTROL_PARAMS)
    seven = {**FX.CONTROL_PARAMS, **PINS}

    # ---- arm 1: parity holds — the mirror is not dead ----------------------
    d_plain = W.WatcherAgent._step1_declared_params(agent, plain)
    d_seven = W.WatcherAgent._step1_declared_params(agent, seven)
    mirrored = {k: d_seven.get(k) for k in SEVEN if k in d_seven}
    if set(mirrored) != SEVEN:
        return record("G-PARITY-INERT", "FAIL",
                      f"mirror dropped keys: {sorted(SEVEN - set(mirrored))}")
    if any(mirrored[k] != PINS[k] for k in SEVEN):
        return record("G-PARITY-INERT", "FAIL", "mirror altered a value")
    leaked = SEVEN & set(d_plain)
    if leaked:
        return record("G-PARITY-INERT", "FAIL",
                      f"mirror invented keys the caller never supplied: {sorted(leaked)}")

    # ---- arm 2: resolution is byte-identical with and without the seven ----
    kw_plain = _capture_resolution_kwargs(plain)
    kw_seven = _capture_resolution_kwargs(seven)
    if not kw_plain:
        return record("G-PARITY-INERT", "INCOMPLETE",
                      "resolve_execution_set was never reached — nothing was compared")
    if kw_plain != kw_seven:
        diff = {k: (kw_plain.get(k), kw_seven.get(k))
                for k in set(kw_plain) | set(kw_seven)
                if kw_plain.get(k) != kw_seven.get(k)}
        return record("G-PARITY-INERT", "FAIL",
                      f"the seven moved execution-set resolution: {diff}")

    # ---- arm 3: fault-injection control — the comparison CAN see a change --
    moved = dict(FX.CONTROL_PARAMS)
    moved["use_range_miner"] = False
    moved["use_persistent_workers"] = True
    kw_moved = _capture_resolution_kwargs(moved)
    if kw_moved == kw_plain:
        return record("G-PARITY-INERT", "INCOMPLETE",
                      "control key changed nothing — arm 2's equality proves nothing")
    if kw_moved.get("backend") != "pwc" or kw_plain.get("backend") != "miner":
        return record("G-PARITY-INERT", "INCOMPLETE",
                      f"backend control did not behave: {kw_plain.get('backend')} "
                      f"-> {kw_moved.get('backend')}")

    return record("G-PARITY-INERT", "PASS",
                  f"mirror routes 7/7 into declared; resolve kwargs identical "
                  f"({sorted(kw_plain)}); backend miner->pwc control moves them")


# ═══════════════════════════════════════════════════════════════════════════
# MUTANTS — applied, executed, detected, rebound to production globals
# ═══════════════════════════════════════════════════════════════════════════

def _run_gate_under_mutant(gate):
    """Run one gate and return (verdict, detail).

    Verdict is the gate's OWN terminal verdict. An unexpected exception is
    reported as `RAISED` and is deliberately NOT a verdict: brief §7 makes
    "any exception counts as detection" the recorded vacuity failure (§2.44),
    so a raising gate can neither credit a mutant as detected nor be counted as
    having stayed green.
    """
    before = len(RESULTS)
    try:
        gate()
    except Exception as e:                               # noqa: BLE001
        del RESULTS[before:]
        return "RAISED", f"{type(e).__name__}: {e}"
    if len(RESULTS) <= before:
        del RESULTS[before:]
        return "INCOMPLETE", "gate recorded no verdict"
    _, verdict, detail = RESULTS[before]
    del RESULTS[before:]
    return verdict, detail


# [B43, s128a F4] the longest kill window accepted, in seconds (one day). A kill
# proof needs tens of seconds; time.sleep() itself raises OverflowError above
# ~9.2e9 s (e.g. 1e20), so anything past this cap is a typo, refused at start.
_KILL_WINDOW_MAX_S = 86400.0


def _validated_kill_window(raw=None, max_s=None) -> float:
    """[B43] TFM_MUTANT_KILL_WINDOW: unset -> 0.0 (no wait). A value that is not
    a finite number — `inf`, `nan`, `abc`, `1e999` — or that is larger than
    _KILL_WINDOW_MAX_S (e.g. `1e20`, which time.sleep() cannot take) is REFUSED
    with a clear message and a non-zero exit, instead of crashing mid-mutant.
    `raw`/`max_s` are proof seams (default: the environment and the cap)."""
    if raw is None:
        raw = os.environ.get("TFM_MUTANT_KILL_WINDOW", "")
    if max_s is None:
        max_s = _KILL_WINDOW_MAX_S
    if not raw:
        return 0.0
    try:
        hold = float(raw)
    except ValueError:
        hold = float("nan")
    if not math.isfinite(hold) or hold > max_s:
        print(f"TFM_MUTANT_KILL_WINDOW={raw!r} is not a finite number of at most "
              f"{max_s:g} seconds — REFUSING to run the suite. Unset it for no "
              f"wait, or set it to a finite number of seconds (e.g. 90).",
              flush=True)
        print("COMPLETION SENTINEL: FAIL", flush=True)
        raise SystemExit(1)
    return hold


def _mutant_hold():
    """Seam for the kill proof: sleep TFM_MUTANT_KILL_WINDOW seconds (default 0)
    while a mutant is applied to its copy, so a kill test can land mid-mutant.
    With nothing set in the shell this is a no-op."""
    import time
    hold = _validated_kill_window()
    if hold > 0:
        time.sleep(hold)


# [B43, s128a F2] the mkstemp random part draws from [a-z0-9_] — `_` is in
# tempfile's alphabet (~19.7% of names carry one), so the pid pattern must
# accept it, or a LIVE concurrent run's copy misses the /proc check and is swept.
_COPY_PID_RE = r"^mutant_watcher_agent_p(\d+)_[A-Za-z0-9_]+\.py$"
# [B43, s128a F3] a bytecode file of a copy (written only if bytecode was on).
_PYC_PID_RE = r"^mutant_watcher_agent_p(\d+)_[A-Za-z0-9_]+\..+\.pyc$"


def _sweep_stale_temp_copies(tmpdir=None, pid_re=None):
    """[B43] a SIGKILL can leave an M1b mutation copy in /tmp. On start, remove
    stale copies matching THIS suite's own /tmp name pattern that are older
    than this run (never anything else), and say so. A copy whose name embeds
    a live pid belongs to a concurrent run and is never touched. [s128a F3]
    The same applies to a copy's bytecode under <tmp>/__pycache__/.
    `tmpdir`/`pid_re` are proof seams (default: the system temp dir and
    _COPY_PID_RE)."""
    import glob
    import re
    import tempfile
    import time
    tmp = tmpdir if tmpdir is not None else tempfile.gettempdir()
    jobs = [(os.path.join(tmp, "mutant_watcher_agent_*.py"),
             re.compile(pid_re if pid_re is not None else _COPY_PID_RE)),
            (os.path.join(tmp, "__pycache__", "mutant_watcher_agent_*.pyc"),
             re.compile(_PYC_PID_RE))]
    run_start = time.time()
    removed, live = 0, 0
    for pattern, rx in jobs:
        for entry in glob.glob(pattern):
            if not os.path.isfile(entry) or os.path.islink(entry):
                continue
            try:
                m = rx.match(os.path.basename(entry))
                if m and os.path.isdir(f"/proc/{m.group(1)}"):
                    live += 1
                    continue
                if os.path.getmtime(entry) >= run_start:
                    continue
                os.remove(entry)
                print(f"[B43] removed stale temp copy from an earlier run (likely "
                      f"a SIGKILL): {entry}", flush=True)
                removed += 1
            except OSError:
                continue
    if removed or live:
        print(f"[B43] temp sweep: removed {removed} stale copy/copies; {live} of "
              f"a live concurrent run left untouched", flush=True)
    return removed, live


def _mutant(name, apply_fn, restore_fn, must_red, must_stay_green):
    print(f"\n  -- {name} --")
    applied = False
    # [B43, s128a F4] apply and hold sit INSIDE the try: if either raises (a
    # half-applied mutant, an interrupted hold) restore_fn still runs, so the
    # next mutant never starts on a mutated W.
    try:
        apply_fn()
        print(f"[MUTANT-APPLIED {name}]", flush=True)
        applied = True
        _mutant_hold()
        red, undetected, raised = [], [], []
        for gate in must_red:
            v, d = _run_gate_under_mutant(gate)
            if v == "RAISED":
                raised.append((gate.__name__, d))
            elif v == "PASS":
                undetected.append((gate.__name__, v))
            else:
                red.append((gate.__name__, v))
        stayed, broke = [], []
        for gate in must_stay_green:
            v, d = _run_gate_under_mutant(gate)
            if v == "RAISED":
                raised.append((gate.__name__, d))
            elif v != "PASS":
                broke.append((gate.__name__, v))
            else:
                stayed.append((gate.__name__, v))
    finally:
        restore_fn()
    detail = (f"applied={applied} detected_by={[g for g, _ in red]} "
              f"still_green={[g for g, _ in stayed]}")
    if raised:
        # Vacuity guard: credit only a specific assertion failure. A gate that
        # blew up under the mutant proves nothing about what the gate detects.
        return record(name, "INCOMPLETE",
                      f"gate raised under mutant (not credited): {raised}")
    if undetected:
        return record(name, "FAIL", f"NOT DETECTED by {[g for g, _ in undetected]}")
    if broke:
        return record(name, "FAIL", f"reds a gate it must not: {broke}")
    if not red:
        return record(name, "FAIL", "mutant applied but no gate reddened")
    return record(name, "PASS", detail)


# [MINER ADMISSION-STALL brief, Part 2] The unpinned oracle each mutant needs is now
# G-UNPINNED-SUCCESSOR (valid today), in place of G-UNPINNED-IDENTICAL (INCOMPLETE on
# today's tree by construction, so it could neither stay green nor credit a detection).
# Every mutant's detecting gates (must_red) are unchanged; M2b's vacuous credit through
# the INCOMPLETE frozen oracle is replaced by a real one through the successor oracle.

def m1():
    """Restore WALL 2 unconditional eight-name stripping."""
    orig = W.STEP1_EXPLICIT_PIN_KEYS
    return _mutant(
        "M1-unconditional-strip",
        lambda: setattr(W, "STEP1_EXPLICIT_PIN_KEYS", frozenset()),
        lambda: setattr(W, "STEP1_EXPLICIT_PIN_KEYS", orig),
        must_red=[g_chain, g_exact],
        must_stay_green=[g_unpinned_successor])


_WATCHER_SRC = os.path.join(ROOT, "agents", "watcher_agent.py")

_WALL2_LIVE = (
    "            if _step1_pin:\n"
    "                _INTERNAL_ONLY_PARAMS = (\n"
    "                    _INTERNAL_ONLY_PARAMS - STEP1_EXPLICIT_PIN_KEYS\n"
    "                )\n"
)
_WALL2_DEAD = (
    "            if False:  # M1b mutant: WALL 2 strips unconditionally\n"
    "                _INTERNAL_ONLY_PARAMS = (\n"
    "                    _INTERNAL_ONLY_PARAMS - STEP1_EXPLICIT_PIN_KEYS\n"
    "                )\n"
)

_M1B_STATE = {}
# [s128a F3] proof seam: False reproduces the pre-fix load (bytecode allowed).
_M1B_NO_BYTECODE = True


def _m1b_pyc_path(copy_path):
    import importlib.util as _iu
    try:
        return _iu.cache_from_source(copy_path)
    except NotImplementedError:          # sys.implementation.cache_tag is None
        return None


def _remove_copy_and_pyc(copy_path):
    for p in (copy_path, _m1b_pyc_path(copy_path)):
        if p:
            try:
                os.remove(p)
            except OSError:
                pass


def _m1b_copy_write(copy_path, text):
    """Write the mutated WATCHER text to `copy_path`, REFUSING a copy path that
    resolves to the tracked file, and proving the tracked bytes are unchanged
    afterwards (B43). The tracked file is NEVER written — not even to "restore"
    it: if its bytes changed while the copy was being written, M1b is refused
    and the change stays put."""
    if os.path.realpath(copy_path) == os.path.realpath(_WATCHER_SRC):
        raise RuntimeError(
            "B43 guard: the mutation copy resolves to the tracked file "
            "agents/watcher_agent.py — refusing to mutate production source")
    before = open(_WATCHER_SRC, "rb").read()
    open(copy_path, "w").write(text)
    if open(_WATCHER_SRC, "rb").read() != before:
        # [B43] NEVER write the tracked file — there is no "restore".
        print("B43 TRACKED-FILE CHANGE: agents/watcher_agent.py changed while "
              "the mutation copy was being written — the file is NOT restored "
              "and M1b gets no credit.", flush=True)
        raise RuntimeError(
            "B43 guard: the tracked file agents/watcher_agent.py changed while "
            "the mutation copy was being written — NOT restored, refusing credit")


def _m1b_apply(copy_path=None):
    """Kill ONLY WALL 2's narrowing — in a TEMP COPY of agents/watcher_agent.py,
    loaded as the live module for the gates. The tracked file is never written
    ([B43] — a killed run can no longer leave a mutated file). Line count is
    preserved so every other file:line anchor stays valid.

    `copy_path` is a test seam: the guard must refuse it when it resolves to
    the tracked file (the broken-copy-step proof)."""
    import tempfile
    original = open(_WATCHER_SRC, "rb").read()
    _M1B_STATE["sha"] = hashlib.sha256(original).hexdigest()
    _M1B_STATE["orig_mod"] = sys.modules["agents.watcher_agent"]
    text = original.decode()
    if text.count(_WALL2_LIVE) != 1:
        raise RuntimeError(
            f"M1b anchor is not unique ({text.count(_WALL2_LIVE)} occurrences) "
            "— refusing to mutate production source")
    mutated = text.replace(_WALL2_LIVE, _WALL2_DEAD, 1)
    if copy_path is None:
        fd, copy_path = tempfile.mkstemp(
            prefix=f"mutant_watcher_agent_p{os.getpid()}_", suffix=".py")
        os.close(fd)
    try:
        _m1b_copy_write(copy_path, mutated)
        spec = importlib.util.spec_from_file_location("agents.watcher_agent", copy_path)
        copy_mod = importlib.util.module_from_spec(spec)
        # __file__-derived paths (REPO_ROOT, manifest lookups) must keep
        # pointing into the real tree: only the mutated module body is a copy.
        copy_mod.__file__ = _WATCHER_SRC
        copy_mod.__package__ = "agents"
        # [B43, s128a F3] no bytecode for the copy: exec_module would write
        # <tmp>/__pycache__/mutant_watcher_agent_*.pyc, which a kill mid-hold
        # leaves behind. Restored in `finally`, whatever exec_module does.
        _prev_dwb = sys.dont_write_bytecode
        sys.dont_write_bytecode = True if _M1B_NO_BYTECODE else _prev_dwb
        try:
            spec.loader.exec_module(copy_mod)   # exec FIRST — a copy that fails
                                                # to load must never replace the
                                                # live module
        finally:
            sys.dont_write_bytecode = _prev_dwb
        sys.modules["agents.watcher_agent"] = copy_mod
        import agents as _agents_pkg
        _agents_pkg.watcher_agent = copy_mod
        sys.modules[__name__].W = copy_mod   # the gates' W is this suite's global
        _M1B_STATE["copy_path"] = copy_path
        _M1B_STATE["copy_mod"] = copy_mod
    except BaseException:
        _M1B_STATE.clear()
        if os.path.realpath(copy_path) != os.path.realpath(_WATCHER_SRC):
            _remove_copy_and_pyc(copy_path)
        raise


def _m1b_restore():
    """Swap the live module back to the tracked source and drop the temp copy.
    A mutation harness that cannot prove restoration has left the tree in an
    unknown state — here restoration is proven by digest of the tracked file,
    which was never written."""
    copy_mod = _M1B_STATE.get("copy_mod")
    if copy_mod is None:
        return
    import agents as _agents_pkg
    sys.modules["agents.watcher_agent"] = _M1B_STATE["orig_mod"]
    _agents_pkg.watcher_agent = _M1B_STATE["orig_mod"]
    sys.modules[__name__].W = _M1B_STATE["orig_mod"]
    now = hashlib.sha256(open(_WATCHER_SRC, "rb").read()).hexdigest()
    if now != _M1B_STATE["sha"]:
        raise RuntimeError(
            f"M1b RESTORE FAILED: {now} != {_M1B_STATE['sha']} — "
            "agents/watcher_agent.py is NOT back to its pre-mutant bytes")
    copy_path = _M1B_STATE.get("copy_path")
    if copy_path and os.path.realpath(copy_path) != os.path.realpath(_WATCHER_SRC):
        _remove_copy_and_pyc(copy_path)
    _M1B_STATE.clear()


def m1b():
    """WALL 2 alone reverts to the unconditional eight-name strip.

    Distinct from M1: the allowlist constant and `capture_step1_pin_bundle` are
    untouched, so G-ALLOWLIST-EXACT and G-PARTIAL-CLOSED must stay green. This
    is the surgical WALL-2 defect — and the dangerous shape is that WALL 1 still
    fires, so the pin is ACCEPTED and its provenance LOGGED while nothing
    routes. G-PROVENANCE staying green under M1b is what proves the routing
    gates, not the marker, are what certify routing.
    """
    return _mutant(
        "M1b-wall2-only-unconditional-strip",
        _m1b_apply, _m1b_restore,
        must_red=[g_chain, g_exact],
        must_stay_green=[g_unpinned_successor, g_allowlist_exact,
                         g_partial_closed, g_provenance])


def m2a():
    """Invocation-local authority becomes agent-lifetime authority."""
    orig = W.capture_step1_pin_bundle
    cache = {}

    def leaky(params):
        got = orig(params)
        if got is not None:
            cache["b"] = got
        return got if got is not None else cache.get("b")

    return _mutant(
        "M2a-lifetime-authority",
        lambda: setattr(W, "capture_step1_pin_bundle", leaky),
        lambda: (setattr(W, "capture_step1_pin_bundle", orig), cache.clear()),
        must_red=[g_invocation_isolation],
        must_stay_green=[g_chain, g_unpinned_successor])


def m2b():
    """Pins contaminate ordinary/default final_params."""
    orig = W._step1_explicit_pin
    return _mutant(
        "M2b-default-contamination",
        lambda: setattr(W, "_step1_explicit_pin",
                        lambda step, bundle: dict(PINS) if step == 1 else None),
        lambda: setattr(W, "_step1_explicit_pin", orig),
        must_red=[g_unpinned_successor, g_provenance],
        must_stay_green=[g_chain])


def m4():
    """R1 BLOCKER 1 mutant — revert the capture source to ordinary `params`.

    This is the pre-R1 defect exactly: `run_pipeline` ignores the authority
    channel and captures from generic `params`, so any caller that can put the
    seven in `params` is misclassified as an explicit operator. The fail-loud
    guard is disabled alongside it, because in the pre-R1 shape it did not
    exist — reverting only one half would be a strawman that no real regression
    could produce.
    """
    real_pipeline = W.WatcherAgent.run_pipeline
    real_assert = W.assert_no_unauthorized_pin_keys

    def reverted(self, start_step=1, end_step=6, params=None, *,
                 _operator_pin_params=None):
        # capture from ORDINARY params, ignoring the authority channel
        return real_pipeline(self, start_step, end_step, params,
                             _operator_pin_params=params)

    return _mutant(
        "M4-origin-from-ordinary-params",
        lambda: (setattr(W, "assert_no_unauthorized_pin_keys",
                         lambda params, context: None),
                 setattr(W.WatcherAgent, "run_pipeline", reverted)),
        lambda: (setattr(W, "assert_no_unauthorized_pin_keys", real_assert),
                 setattr(W.WatcherAgent, "run_pipeline", real_pipeline)),
        must_red=[g_origin],
        must_stay_green=[g_chain, g_unpinned_successor, g_value_usable])


def m3():
    """Allowlist derived from args_map orphans instead of literals."""
    orig = W.STEP1_EXPLICIT_PIN_KEYS
    derived = frozenset(SEVEN | {"forward_threshold", "reverse_threshold",
                                 "search_strategy", "seed_count"})
    return _mutant(
        "M3-derived-allowlist",
        lambda: setattr(W, "STEP1_EXPLICIT_PIN_KEYS", derived),
        lambda: setattr(W, "STEP1_EXPLICIT_PIN_KEYS", orig),
        must_red=[g_allowlist_exact],
        must_stay_green=[g_chain, g_exact])


# ═══════════════════════════════════════════════════════════════════════════
# [s128a] B43 harness proofs (Gemini X-B43-TESTFIX R1 findings 2, 3, 4, 7).
# Each runs in a private temp dir or on in-process seams; none touches the
# real /tmp entries of another run or any tracked file.

_FIXTURE_TMP_IN_TREE = os.path.join(ROOT, "data", "run4_fixture_tmp")
_FIXTURE_TMP_EXISTED_AT_START = os.path.exists(_FIXTURE_TMP_IN_TREE)


def _dead_pid():
    """A pid with no /proc entry (no live process can own it right now)."""
    try:
        top = int(open("/proc/sys/kernel/pid_max").read().strip())
    except (OSError, ValueError):
        top = 4194304
    for pid in range(top - 1, 1, -1):
        if not os.path.isdir(f"/proc/{pid}"):
            return pid
    raise RuntimeError("no free pid found")


def _old_file(path, data="x\n"):
    import time
    with open(path, "w") as fh:
        fh.write(data)
    t = time.time() - 3600
    os.utime(path, (t, t))


def g_b43_sweep_underscore():
    """[s128a F2+F3] a LIVE run's copy whose mkstemp suffix carries `_` is kept
    by the startup sweep; a dead run's copy (and its .pyc) is removed. Strict
    mutant: the pre-fix pattern `[A-Za-z0-9]+` sweeps the live copy."""
    import tempfile
    me, dead = os.getpid(), _dead_pid()
    with tempfile.TemporaryDirectory(prefix="s128a_sweep_") as d:
        os.makedirs(os.path.join(d, "__pycache__"))
        live = [os.path.join(d, f"mutant_watcher_agent_p{me}_ab_cd.py"),
                os.path.join(d, f"mutant_watcher_agent_p{me}__x9.py"),
                os.path.join(d, "__pycache__",
                             f"mutant_watcher_agent_p{me}_q_r.cpython-312.pyc")]
        stale = [os.path.join(d, f"mutant_watcher_agent_p{dead}_ef_gh.py"),
                 os.path.join(d, "__pycache__",
                              f"mutant_watcher_agent_p{dead}_s_t.cpython-312.pyc")]
        for f in live + stale:
            _old_file(f)
        removed, kept = _sweep_stale_temp_copies(tmpdir=d)
        gone_live = [os.path.basename(f) for f in live if not os.path.exists(f)]
        left_stale = [os.path.basename(f) for f in stale if os.path.exists(f)]
        if gone_live or left_stale:
            return record("G-B43-SWEEP-UNDERSCORE", "FAIL",
                          f"live swept={gone_live} stale left={left_stale}")
        # strict mutant: the pre-fix pattern omits `_`
        _sweep_stale_temp_copies(
            tmpdir=d, pid_re=r"^mutant_watcher_agent_p(\d+)_[A-Za-z0-9]+\.py$")
        if os.path.exists(live[0]) or os.path.exists(live[1]):
            return record("G-B43-SWEEP-UNDERSCORE", "FAIL",
                          "mutant (pattern without `_`) kept the live copies — "
                          "the check does not discriminate")
    return record("G-B43-SWEEP-UNDERSCORE", "PASS",
                  f"live `_` copies + pyc kept ({kept}), stale removed "
                  f"({removed}); mutant without `_` swept the live copies")


def g_b43_m1b_no_bytecode():
    """[s128a F3] M1b's exec_module of the temp copy writes NO .pyc (checked
    while the mutant is applied, i.e. where a kill would leave it), and
    sys.dont_write_bytecode is restored. Strict mutant: with the guard off and
    bytecode allowed, the .pyc appears."""
    global _M1B_NO_BYTECODE
    prev = sys.dont_write_bytecode
    seen = {}
    for guard in (True, False):
        _M1B_NO_BYTECODE = guard
        sys.dont_write_bytecode = False
        try:
            _m1b_apply()
            try:
                pyc = _m1b_pyc_path(_M1B_STATE["copy_path"])
                seen[guard] = (pyc, bool(pyc) and os.path.exists(pyc),
                               sys.dont_write_bytecode)
            finally:
                _m1b_restore()
        finally:
            _M1B_NO_BYTECODE = True
            sys.dont_write_bytecode = prev
    pyc_on, exists_on, dwb_on = seen[True]
    pyc_off, exists_off, _ = seen[False]
    if pyc_on is None:
        return record("G-B43-M1B-NO-BYTECODE", "INCOMPLETE",
                      "interpreter has no bytecode cache tag")
    left = [p for p in (pyc_on, pyc_off) if p and os.path.exists(p)]
    if exists_on or dwb_on is not False or left:
        return record("G-B43-M1B-NO-BYTECODE", "FAIL",
                      f"pyc written={exists_on} dont_write_bytecode after load="
                      f"{dwb_on} pyc left after restore={left}")
    if not exists_off:
        return record("G-B43-M1B-NO-BYTECODE", "FAIL",
                      "mutant (guard off) wrote no .pyc — the check does not "
                      "discriminate")
    return record("G-B43-M1B-NO-BYTECODE", "PASS",
                  "no .pyc with the guard; mutant wrote "
                  f"{os.path.basename(pyc_off)}; flag restored; restore removed it")


def g_b43_mutant_restores_on_raise():
    """[s128a F4] _mutant() runs restore_fn when apply_fn or the hold raises,
    and a kill window too large for time.sleep (1e20) is refused at start.
    Strict mutant: with no cap the 1e20 window is accepted and time.sleep
    overflows mid-mutant."""
    import contextlib
    import io as _io
    import time
    g = globals()
    problems = []
    real_hold = g["_mutant_hold"]

    def boom():
        raise RuntimeError("s128a: hold raised")
    for where in ("apply", "hold"):
        calls = []

        def apply_fn():
            calls.append("apply")
            if where == "apply":
                boom()
        g["_mutant_hold"] = boom if where == "hold" else real_hold
        try:
            _mutant(f"s128a-{where}-raises", apply_fn,
                    lambda: calls.append("restore"), [], [])
            problems.append(f"{where}: did not raise")
        except RuntimeError:
            pass
        finally:
            g["_mutant_hold"] = real_hold
        if calls.count("restore") != 1:
            problems.append(f"{where} raised: restore_fn ran {calls.count('restore')}x")
    out = _io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            _validated_kill_window("1e20")
        problems.append("1e20 kill window accepted")
    except SystemExit as e:
        if e.code != 1 or "REFUSING" not in out.getvalue():
            problems.append(f"1e20 refusal wrong: code={e.code}")
    if _validated_kill_window("90") != 90.0:
        problems.append("90 s window not accepted")
    # strict mutant: no cap -> accepted -> time.sleep overflows
    try:
        hold = _validated_kill_window("1e20", max_s=math.inf)
        time.sleep(hold)
        problems.append("mutant: uncapped 1e20 slept?")
    except OverflowError:
        pass
    if problems:
        return record("G-B43-RESTORE-ON-RAISE", "FAIL", "; ".join(problems))
    return record("G-B43-RESTORE-ON-RAISE", "PASS",
                  "restore_fn ran once when apply and when hold raised; 1e20 "
                  "refused; mutant without the cap overflows time.sleep")


def g_b43_fixture_scratch_outside_tree():
    """[s128a F7] the Run-4 search fixture's throwaway ledgers live in the
    system temp dir, never in the checkout (redirected at this suite's import;
    the fixture file itself is hash-pinned by the successor control); this run
    did not create data/run4_fixture_tmp. (Runs last, after every
    search-backed gate.)"""
    import tempfile
    from fixtures import run4_search_fixture as _S
    scratch = os.path.realpath(_S._SCRATCH)
    root = os.path.realpath(ROOT)
    inside = os.path.commonpath([root, scratch]) == root
    created = (not _FIXTURE_TMP_EXISTED_AT_START
               and os.path.exists(_FIXTURE_TMP_IN_TREE))
    if inside or created or scratch != os.path.realpath(tempfile.gettempdir()):
        return record("G-B43-FIXTURE-SCRATCH", "FAIL",
                      f"scratch={scratch} inside_tree={inside} "
                      f"created data/run4_fixture_tmp={created}")
    return record("G-B43-FIXTURE-SCRATCH", "PASS",
                  f"scratch={scratch}; data/run4_fixture_tmp not created")


# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 74)
    print("S172 RUN-4 ROUTE-A ROUTING PATCH — ACCEPTANCE SUITE")
    print("=" * 74)
    # [B43] refuse a non-finite kill window BEFORE any work (RISK guard).
    _validated_kill_window()
    # [B43] sweep stale mutation copies left by killed earlier runs (RISK guard).
    _sweep_stale_temp_copies()
    print("\nGATES")
    gates = [g_allowlist_exact, g_unpinned_identical, g_unpinned_successor,
             g_successor_boundary, g_chain, g_exact,
             g_partial_closed, g_eighth, g_no_synth, g_no_llm, g_provenance,
             g_invocation_isolation, g_one_trial, g_parity_inert,
             g_origin, g_value_usable,
             # [s128a] B43 harness proofs; the fixture check runs last
             g_b43_sweep_underscore, g_b43_m1b_no_bytecode,
             g_b43_mutant_restores_on_raise, g_b43_fixture_scratch_outside_tree]
    for g in gates:
        try:
            g()
        except Exception as e:                           # noqa: BLE001
            import traceback; traceback.print_exc()
            record(g.__name__, "FAIL", f"raised {type(e).__name__}: {e}")

    print("\nMUTANTS")
    for m in (m1, m1b, m2a, m2b, m3, m4):
        try:
            m()
        except Exception as e:                           # noqa: BLE001
            # A mutant that raised did not complete its credited proof — no
            # credit. (This includes the [B43] tracked-file-change refusal,
            # which names the file and NEVER writes it back.)
            import traceback; traceback.print_exc()
            record(m.__name__, "INVALID", f"raised {type(e).__name__}: {e}")

    passed = sum(1 for _, v, _ in RESULTS if v == "PASS")
    total = len(RESULTS)
    print("\n" + "=" * 74)
    for n, v, d in RESULTS:
        if v != "PASS":
            print(f"  NOT-PASS: {n} [{v}] {d}")
    print(f"  {passed}/{total} PASS")
    if passed == total:
        print("  S172_RUN4_ROUTING_SUITE_COMPLETE")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
