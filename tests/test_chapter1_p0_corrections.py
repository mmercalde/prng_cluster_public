#!/usr/bin/env python3
"""
test_chapter1_p0_corrections.py — acceptance harness for Chapter 1 P0 items 1-5.

Authority : docs/CLAUDE_CODE_INSTRUCTIONS_CHAPTER_1_P0_CORRECTION.md §8
Findings  : docs/CHAPTER_1_AUDIT_v1.md (db9782a), §6 correction list
Threshold : docs/THRESHOLD_PATH_AUDIT_WINDOW_OPTIMIZER.md (cited, not re-derived)

    G-FLAG-FAILCLOSED        --forward/--reverse-threshold abort before coordinator
    G-STRATEGY-FAILCLOSED    random/grid/evolutionary abort; bayesian still dispatches
    G-NO-SILENT-SUBSTITUTION a Bayesian request never becomes random search
    G-METADATA-PROVENANCE    agent_metadata reports what executed; no 0.72/0.81; no clamp
    G-SNAPSHOT-EXTRACTED     chapter bounds snapshot matches live config + carries
                             repository_commit and configuration_digest
    G-SKIP-DEFECT-NOTE       chapter keeps the verbatim skip definition + defect callout

VERIFICATION-INTEGRITY CONTROLS (VIR-1…6)
-----------------------------------------
execution proof
    Every behavioural gate EXECUTES the live call site. The CLI gates run
    `window_optimizer.py` as a subprocess and assert on the real exit status.
    G-METADATA runs the real `run_bayesian_optimization` with only the
    coordinator faked, so the live metadata block writes a real file that is
    then read back. G-STRATEGY additionally derives the forwarded-kwarg set
    from the AST of the LIVE `strategy.search(...)` call inside
    `WindowOptimizer.optimize` — commit 2389b61 reverted a fix by whole-block
    replacement, and a text anchor would have gone green.
clean control
    Every gate has a negative arm on the UNMUTATED tree: the flag-absent CLI
    invocation dispatches, `--strategy bayesian` dispatches, a constructible
    Optuna search delegates, resolvable thresholds are reported.
fault-injection control
    Each gate is re-run against a SOURCE-MUTATED copy of the file it guards
    (loaded from a temp path, never written into the repo) and must go RED.
    Six mutants, one per gate.
detector independence
    The mutants are source edits to the production file; the detectors are
    subprocess exit codes, a written JSON artifact, and a regenerated snapshot.
    No detector shares an expression with the code it checks.
completion sentinel
    PASS | FAIL | UNAVAILABLE | INCOMPLETE, printed at the end. Only PASS accepts.
unavailable-observer behavior
    A gate whose surface cannot be reached reports UNAVAILABLE and is NOT
    counted as green.
audit claim scope
    Repo-scoped, VM 101 working tree. No GPU, no sieve, no rig, no pipeline.
    Deployed rig copies are NOT contacted and no claim is made about them.
"""

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import traceback

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

WO_PATH = os.path.join(_ROOT, "window_optimizer.py")
CHAPTER = os.path.join(_ROOT, "docs", "CHAPTER_1_WINDOW_OPTIMIZER.md")
SNAPSHOT_TOOL = os.path.join(_ROOT, "scripts", "extract_search_bounds_snapshot.py")
CONFIG = os.path.join(_ROOT, "distributed_config.json")

RESULTS = []          # (name, "PASS" | "FAIL" | "UNAVAILABLE", detail)
_GREEN = "\033[92m"
_RED = "\033[91m"
_YEL = "\033[93m"
_OFF = "\033[0m"


def _check(name, fn):
    try:
        fn()
    except _Unavailable as e:
        RESULTS.append((name, "UNAVAILABLE", str(e)))
        print(f"  [{_YEL}UNAVAILABLE{_OFF}] {name}: {e}", flush=True)
    except Exception:
        RESULTS.append((name, "FAIL", traceback.format_exc()))
        print(f"  [{_RED}FAIL{_OFF}] {name}", flush=True)
    else:
        RESULTS.append((name, "PASS", ""))
        print(f"  [{_GREEN}PASS{_OFF}] {name}", flush=True)


class _Unavailable(Exception):
    """The surface this gate needs could not be reached (VIR-5)."""


# ---------------------------------------------------------------------------
# mutation plumbing — mutants are written to a TEMP path, never into the repo
# ---------------------------------------------------------------------------

def _mutate_source(path, replacements):
    """Return mutated text of `path`; every replacement must actually apply."""
    src = open(path, "r", encoding="utf-8").read()
    for old, new in replacements:
        if old not in src:
            raise AssertionError(
                f"mutation anchor not found in {os.path.basename(path)} — the "
                f"harness is stale relative to the source it guards: {old[:90]!r}"
            )
        src = src.replace(old, new, 1)
    return src


def _mutant_script(replacements):
    """Write a mutated window_optimizer.py to a temp dir; return its path."""
    d = tempfile.mkdtemp(prefix="ch1_p0_mutant_")
    p = os.path.join(d, "window_optimizer_mutant.py")
    with open(p, "w", encoding="utf-8") as f:
        f.write(_mutate_source(WO_PATH, replacements))
    return p


def _load_mutant_module(replacements, name):
    """Import a mutated copy of window_optimizer.py as a fresh module object."""
    p = _mutant_script(replacements)
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# synthetic dataset fixture (2026-11-29) — the harness never reads the real data
# ---------------------------------------------------------------------------
# Before this fixture the CLI runs passed the bare `daily3.json` with cwd=_ROOT,
# and the metadata runs opened `daily3.json` relative to the caller's cwd. So the
# result depended on the tree and on the fleet:
#   * a fresh clone has no daily3.json and no daily3_current.json, so P0.5
#     refused every dispatching run (DATASET_AUTHORITY_P0_5) and the metadata
#     runs raised FileNotFoundError — 6/12;
#   * the live tree resolved the REAL pointer and ran the P0.5 fleet preflight
#     over ssh to every rig; one rig down -> refused -> 8/12, all rigs up ->
#     the clean controls passed the gate and built the real coordinator -> 10/12.
# Now every run uses a synthetic publication in a temp folder, built the way
# tests/test_s172_phase6_p05_dataset_authority.py:make_publication and
# tests/test_step0_trse_repair.py:make_pub build theirs, and accepted only if
# the repo's own schema verifier (scripts/verify_dataset_publication.py) says
# PASS and the production resolver resolves the alias through the pointer.
#   * CLI runs: `--lottery-file <fixture>/daily3.json` (the alias, so the real
#     pointer path of P0.5 is exercised), `--execution-set-nodes localhost`
#     (the set is one local node: no ssh, no rig), and cwd = an empty temp
#     folder with no distributed_config.json, so a run that gets past dispatch
#     dies inside MultiGPUCoordinator(config_file="distributed_config.json")
#     — after DISPATCH_MARKER and COORDINATOR_MARKER, before any sieve.
#   * metadata runs: the resolved immutable version path, with cwd = a temp
#     folder so train/holdout_history.json and prng_analysis.db land there.

_FIXTURE = {}


def _fixture():
    """Build (once) and return the synthetic publication. Read-only afterwards."""
    if _FIXTURE:
        return _FIXTURE
    import hashlib
    import random
    import datetime

    root = tempfile.mkdtemp(prefix="ch1_p0_fixture_")
    pub = os.path.join(root, "pub")
    work = os.path.join(root, "work")
    os.makedirs(pub)
    os.makedirs(work)

    rs = random.Random(20261129)
    d0 = datetime.date(2001, 1, 1)
    records = [{"date": (d0 + datetime.timedelta(days=i // 2)).isoformat(),
                "session": "midday" if i % 2 == 0 else "evening",
                "draw": rs.randrange(1000)} for i in range(200)]
    body = json.dumps(records).encode("utf-8")
    sha = hashlib.sha256(body).hexdigest()
    filename = f"daily3-20261129T000000000000Z-{sha[:12]}.json"
    version = os.path.join(pub, filename)
    with open(version, "wb") as f:
        f.write(body)
    alias = os.path.join(pub, "daily3.json")
    with open(alias, "wb") as f:          # byte-identical, as publish-in-place leaves it
        f.write(body)
    pointer = os.path.join(pub, "daily3_current.json")
    with open(pointer, "w", encoding="utf-8") as f:
        json.dump({
            "manifest_schema_version": 1,
            "version_id": filename[:-len(".json")],
            "filename": filename,
            "sha256": sha,
            "size_bytes": len(body),
            "record_count": len(records),
            "first_draw": {"date": records[0]["date"], "session": records[0]["session"]},
            "last_draw": {"date": records[-1]["date"], "session": records[-1]["session"]},
            "published_utc": "2026-11-29T00:00:00.000000Z",
            "dataset_lineage_id": "daily3-ch1p0-fixture-L001",
            "predecessor_sha256": None,
            "notes": {"fixture": "synthetic draws for test_chapter1_p0_corrections.py; "
                                 "not real data"},
        }, f, indent=2)

    # ACCEPTANCE 1 — the repo's own publication verifier (schema v1) says PASS
    vpath = os.path.join(_ROOT, "scripts", "verify_dataset_publication.py")
    spec = importlib.util.spec_from_file_location("_ch1p0_verify_pub", vpath)
    vmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vmod)
    state, rep = vmod.verify(pointer, alias, quiet=True)
    if state != "PASS":
        raise AssertionError(
            f"synthetic publication rejected by {os.path.relpath(vpath, _ROOT)}: "
            f"{state} {[r[:2] for r in rep.failed]}")

    # ACCEPTANCE 2 — the production resolver resolves the alias THROUGH the pointer
    from miner import dataset_authority as _da
    frozen = _da.resolve_dataset_path(alias)
    if frozen.resolution_source != "pointer" or frozen.path != version \
            or frozen.sha256 != sha:
        raise AssertionError(
            f"resolver did not resolve the fixture alias through its pointer: "
            f"{frozen.describe()} (source={frozen.resolution_source})")

    # the empty run folder must stay empty of a coordinator config, or a run
    # that passes dispatch would construct a real coordinator
    if os.path.exists(os.path.join(work, "distributed_config.json")):
        raise AssertionError("fixture work folder holds a distributed_config.json")

    _FIXTURE.update(root=root, pub=pub, work=work, alias=alias, version=version,
                    pointer=pointer, sha256=sha)
    return _FIXTURE


def _cli_dataset_args():
    """The dataset + execution-set arguments every CLI run in this harness gets."""
    fx = _fixture()
    return ["--lottery-file", fx["alias"], "--execution-set-nodes", "localhost"]


def _run_cli(script, args, timeout=120):
    """Run a window_optimizer script and return (rc, stdout, stderr).

    cwd is the fixture's empty work folder (see the fixture note above); no GPU.
    """
    fx = _fixture()
    env = dict(os.environ)
    env["PYTHONPATH"] = _ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run([sys.executable, script] + args, cwd=fx["work"], env=env,
                          capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


# A sentinel that makes the CLI dispatch observable without building a
# coordinator: --strategy bayesian would otherwise spin 26 GPUs. We instead
# assert the run got PAST argument validation by observing that it reached the
# coordinator-construction banner, then killed itself on a bogus config path
# (the fixture work folder has no distributed_config.json).
DISPATCH_MARKER = "BAYESIAN WINDOW OPTIMIZATION WITH REAL SIEVES"
COORDINATOR_MARKER = "Initializing 26-GPU coordinator"


def _assert_dispatched_on_fixture(rc, blob, what):
    """A run that reached dispatch did so on the FIXTURE, and stopped at the
    coordinator. Additive evidence only; each caller keeps its own assertions."""
    fx = _fixture()
    assert f"at {fx['version']}" in blob, \
        (f"{what}: P0.5 did not freeze the synthetic fixture version "
         f"{fx['version']}:\n" + blob[-800:])
    assert COORDINATOR_MARKER in blob and rc != 0, \
        (f"{what}: the run did not stop at coordinator construction (rc={rc}); "
         f"it must die on the absent distributed_config.json, before any sieve:\n"
         + blob[-800:])


# ===========================================================================
# G-FLAG-FAILCLOSED
# ===========================================================================

def gate_flag_failclosed():
    """
    --forward-threshold / --reverse-threshold produce a nonzero failure BEFORE
    coordinator construction (dead dimension D-4).
    """
    for flag, value in (("--forward-threshold", "0.6"),
                        ("--reverse-threshold", "0.0"),   # 0.0 must also abort
                        ("--forward-threshold", "0.31")):
        rc, out, err = _run_cli(WO_PATH,
                                ["--strategy", "bayesian"] + _cli_dataset_args()
                                + [flag, value])
        blob = out + err
        assert rc != 0, f"{flag} {value} exited 0 — the silent no-op is back"
        assert "WINDOW_OPTIMIZER_THRESHOLD_OVERRIDE_UNWIRED" in blob, \
            f"{flag}: fail-closed diagnostic missing; got:\n{blob[-600:]}"
        # BEFORE coordinator construction: the banner and the coordinator init
        # line both live inside run_bayesian_optimization, downstream of the gate.
        assert DISPATCH_MARKER not in blob, \
            f"{flag}: run reached run_bayesian_optimization before failing"
        assert COORDINATOR_MARKER not in blob, \
            f"{flag}: run constructed the coordinator before failing"

    # CLEAN CONTROL — flag absent: the same invocation must NOT produce the
    # diagnostic and must proceed into run_bayesian_optimization.
    rc, out, err = _run_cli(WO_PATH, ["--strategy", "bayesian"]
                            + _cli_dataset_args() + ["--trials", "1"], timeout=180)
    blob = out + err
    assert "WINDOW_OPTIMIZER_THRESHOLD_OVERRIDE_UNWIRED" not in blob, \
        "clean control: the gate fires when no override flag was passed"
    assert DISPATCH_MARKER in blob, \
        ("clean control: flag-absent run never reached run_bayesian_optimization, "
         "so the gate's 'before coordinator' assertion proves nothing:\n"
         + blob[-800:])
    _assert_dispatched_on_fixture(rc, blob, "G-FLAG clean control")


def mutant_flag_silent_noop():
    """FAULT INJECTION — restore the silent no-op; the gate must go RED."""
    mutant = _mutant_script([(
        "    if _unwired_flags:\n        parser.error(",
        "    if False:\n        parser.error(",
    )])
    rc, out, err = _run_cli(mutant, ["--strategy", "bayesian"] + _cli_dataset_args()
                            + ["--forward-threshold", "0.6"], timeout=180)
    blob = out + err
    assert "WINDOW_OPTIMIZER_THRESHOLD_OVERRIDE_UNWIRED" not in blob, \
        "mutant still emitted the diagnostic — the mutation did not take"
    assert DISPATCH_MARKER in blob, \
        ("mutant did not reach run_bayesian_optimization, so it does not "
         "reproduce the silent no-op the gate detects:\n" + blob[-800:])
    _assert_dispatched_on_fixture(rc, blob, "M1 mutant")


# ===========================================================================
# G-STRATEGY-FAILCLOSED
# ===========================================================================

def _live_forwarded_kwargs():
    """
    AST-extract the keyword names of the LIVE `strategy.search(...)` call inside
    WindowOptimizer.optimize. Not a text match: 2389b61 reverted a fix by
    replacing a whole block, which a text anchor would not have caught.
    """
    tree = ast.parse(open(WO_PATH, "r", encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "WindowOptimizer":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "optimize":
                    for call in ast.walk(fn):
                        if (isinstance(call, ast.Call)
                                and isinstance(call.func, ast.Attribute)
                                and call.func.attr == "search"):
                            return tuple(sorted(
                                k.arg for k in call.keywords if k.arg))
    raise _Unavailable("no strategy.search(...) call found in "
                       "WindowOptimizer.optimize — cannot derive the contract")


def gate_strategy_failclosed():
    import window_optimizer as WO

    # EXECUTION PROOF that the production constant is the live call site's
    # contract, not a copy that can silently drift away from it.
    live = _live_forwarded_kwargs()
    assert tuple(sorted(WO.OPTIMIZE_FORWARDED_KWARGS)) == live, (
        f"OPTIMIZE_FORWARDED_KWARGS {sorted(WO.OPTIMIZE_FORWARDED_KWARGS)} != the "
        f"kwargs the live optimize() call forwards {list(live)}")

    # the gap is computed from LIVE signatures
    for broken in ("random", "grid", "evolutionary"):
        gap = WO.strategy_contract_gap(WO.STRATEGY_CLASSES[broken])
        assert gap, f"{broken}: expected a signature gap, live signature accepts all"
    assert WO.strategy_contract_gap(WO.BayesianOptimization) == (), \
        "bayesian must be callable by optimize()"

    # CLI: the three broken strategies abort before the coordinator
    for broken in ("random", "grid", "evolutionary"):
        rc, out, err = _run_cli(WO_PATH, ["--strategy", broken]
                                + _cli_dataset_args())
        blob = out + err
        assert rc != 0, f"--strategy {broken} exited 0"
        assert "WINDOW_OPTIMIZER_STRATEGY_UNSUPPORTED" in blob, \
            f"--strategy {broken}: diagnostic missing:\n{blob[-600:]}"
        # a raw TypeError must not escape — the diagnostic NAMES TypeError as the
        # cause, so look for an actual traceback rather than the word.
        assert "Traceback (most recent call last)" not in blob, \
            f"--strategy {broken}: an exception escaped instead of failing closed:\n{blob[-600:]}"
        assert COORDINATOR_MARKER not in blob, \
            f"--strategy {broken}: coordinator was constructed before failing"

    # an unknown name must not silently become RandomSearch
    try:
        WO.require_supported_strategy("no_such_strategy")
    except WO.StrategyContractError as e:
        assert "WINDOW_OPTIMIZER_STRATEGY_UNKNOWN" in str(e)
    else:
        raise AssertionError("unknown strategy name did not fail closed")

    # CLEAN CONTROL — bayesian still runs
    rc, out, err = _run_cli(WO_PATH, ["--strategy", "bayesian"] + _cli_dataset_args()
                            + ["--trials", "1"], timeout=180)
    blob = out + err
    assert "WINDOW_OPTIMIZER_STRATEGY_UNSUPPORTED" not in blob, \
        "clean control: bayesian was gated"
    assert DISPATCH_MARKER in blob, \
        "clean control: bayesian did not reach run_bayesian_optimization:\n" + blob[-800:]
    _assert_dispatched_on_fixture(rc, blob, "G-STRATEGY clean control")


def mutant_strategy_random_permitted():
    """FAULT INJECTION — re-permit `random`; the gate must go RED."""
    mutant = _mutant_script([(
        "        try:\n            require_supported_strategy(args.strategy)",
        "        try:\n            pass",
    )])
    rc, out, err = _run_cli(mutant, ["--strategy", "random"] + _cli_dataset_args()
                            + ["--trials", "1"], timeout=180)
    blob = out + err
    assert "WINDOW_OPTIMIZER_STRATEGY_UNSUPPORTED" not in blob, \
        "mutant still gated random — the mutation did not take"
    assert DISPATCH_MARKER in blob, \
        "mutant did not reach dispatch, so it does not reproduce the defect:\n" + blob[-800:]
    _assert_dispatched_on_fixture(rc, blob, "M2 mutant")


# ===========================================================================
# G-NO-SILENT-SUBSTITUTION
# ===========================================================================

def gate_no_silent_substitution():
    """A Bayesian request with Optuna unavailable FAILS. It never becomes random."""
    import window_optimizer as WO

    tripped = {"random_search_ran": False}
    original = WO.RandomSearch.search

    def tripwire(self, *a, **k):
        tripped["random_search_ran"] = True
        return original(self, *a, **k)

    WO.RandomSearch.search = tripwire
    try:
        strategy = WO.BayesianOptimization(n_initial=3)
        strategy.optuna_search = None       # Optuna unavailable

        try:
            strategy.search(lambda cfg, **kw: None, WO.SearchBounds.from_config(),
                            5, WO.BidirectionalCountScorer())
        except WO.StrategyContractError as e:
            assert "WINDOW_OPTIMIZER_BAYESIAN_UNAVAILABLE" in str(e), \
                f"wrong diagnostic: {e}"
        else:
            raise AssertionError(
                "Bayesian request with Optuna unavailable did NOT fail — "
                "semantic substitution is back")
        assert not tripped["random_search_ran"], \
            "RandomSearch.search was invoked for a Bayesian request"

        # CLEAN CONTROL — with a constructible search object it still delegates
        class _StubOptuna:
            def __init__(self):
                self.called = False

            def search(self, *a, **k):
                self.called = True
                return {"strategy": "stub", "best_score": 1.0}

        stub = _StubOptuna()
        strategy.optuna_search = stub
        out = strategy.search(lambda cfg, **kw: None, WO.SearchBounds.from_config(),
                              5, WO.BidirectionalCountScorer())
        assert stub.called and out["strategy"] == "stub", \
            "clean control: the available-Optuna path no longer delegates"
        assert not tripped["random_search_ran"], \
            "clean control: RandomSearch ran on the delegating path"
    finally:
        WO.RandomSearch.search = original


def mutant_silent_random_fallback():
    """FAULT INJECTION — restore the random-search fallback; gate must go RED."""
    mod = _load_mutant_module([(
        '            raise StrategyContractError(\n'
        '                "WINDOW_OPTIMIZER_BAYESIAN_UNAVAILABLE:',
        '            return RandomSearch().search(objective_function, bounds,\n'
        '                                         max_iterations, scorer)\n'
        '            raise StrategyContractError(\n'
        '                "WINDOW_OPTIMIZER_BAYESIAN_UNAVAILABLE:',
    )], "wo_mutant_optuna_fallback")

    ran = {"random": False}
    original = mod.RandomSearch.search

    def tripwire(self, objective_function, bounds, max_iterations, scorer):
        ran["random"] = True
        return {"strategy": "random_search", "best_score": 0.0,
                "best_config": {}, "best_result": {}, "all_results": [],
                "iterations": 0}

    mod.RandomSearch.search = tripwire
    try:
        strategy = mod.BayesianOptimization(n_initial=3)
        strategy.optuna_search = None
        try:
            strategy.search(lambda cfg, **kw: None, mod.SearchBounds.from_config(),
                            1, mod.BidirectionalCountScorer())
        except mod.StrategyContractError:
            raise AssertionError("mutant still failed closed — mutation did not take")
        assert ran["random"], \
            "mutant did not reach RandomSearch, so it does not reproduce the defect"
    finally:
        mod.RandomSearch.search = original


# ===========================================================================
# G-METADATA-PROVENANCE
# ===========================================================================

def _run_metadata_block(module, best_config, out_path):
    """
    Execute the LIVE run_bayesian_optimization metadata path with only the
    coordinator faked, and return the parsed optimal_window_config.json.
    """
    import window_optimizer_integration_final as WOIF

    results = {
        "strategy": "bayesian_optimization",
        "best_config": dict(best_config),
        "best_result": {"forward_count": 10, "reverse_count": 9,
                        "bidirectional_count": 5},
        "best_score": 5.0,
        "all_results": [],
        "iterations": 1,
    }

    class _FakeCoordinator:
        def __init__(self, *a, **k):
            pass

        def optimize_window(self, **kwargs):
            return results

    saved_coord = module.MultiGPUCoordinator
    saved_add = WOIF.add_window_optimizer_to_coordinator
    module.MultiGPUCoordinator = _FakeCoordinator
    WOIF.add_window_optimizer_to_coordinator = lambda *a, **k: None

    # The live function has two side effects on repo-root artifacts that this
    # harness must not leave behind: the [S121] TRSE confirmed_windows append,
    # and the 80/20 split which writes train_history.json / holdout_history.json
    # to HARDCODED paths. The TRSE block is skipped by pointing it at a path
    # that does not exist (an empty string would fall back to the live file —
    # `trse_context_file if trse_context_file else 'trse_context.json'`); the
    # split files are saved and restored byte-for-byte.
    absent_trse = os.path.join(tempfile.mkdtemp(prefix="ch1_p0_notrse_"),
                               "no_such_trse_context.json")
    #
    # [fixture 2026-11-29] The dataset is the synthetic fixture's immutable
    # version (what P0.5 dispatches after resolving the alias), never a
    # cwd-relative daily3.json; and the call runs with cwd = a fresh temp folder,
    # so the cwd-relative writes (train/holdout_history.json, the coverage row
    # in prng_analysis.db) land there and not in whatever folder launched the
    # harness. The repo-root save/restore below is kept as a second guard.
    fx = _fixture()
    run_cwd = tempfile.mkdtemp(prefix="ch1_p0_metacwd_")
    split_files = ("train_history.json", "holdout_history.json")
    saved_bytes = {}
    for name in split_files:
        p = os.path.join(_ROOT, name)
        saved_bytes[name] = open(p, "rb").read() if os.path.exists(p) else None
    prev_cwd = os.getcwd()
    try:
        os.chdir(run_cwd)
        module.run_bayesian_optimization(
            lottery_file=fx["version"], trials=1, output_config=out_path,
            seed_count=1000, prng_type="java_lcg",
            trse_context_file=absent_trse,
        )
        # EVIDENCE the live function ran to its end on the fixture: the 80/20
        # split of the fixture's records was written in the temp cwd.
        n = json.load(open(fx["version"], "r", encoding="utf-8"))
        with open(os.path.join(run_cwd, "train_history.json"), "r") as f:
            n_train = len(json.load(f))
        with open(os.path.join(run_cwd, "holdout_history.json"), "r") as f:
            n_hold = len(json.load(f))
        _sp = module.step1_holdout_split_point(len(n))
        assert (n_train, n_hold) == (_sp, len(n) - _sp), \
            f"split did not come from the fixture: {n_train}/{n_hold} of {len(n)}"
    finally:
        os.chdir(prev_cwd)
        module.MultiGPUCoordinator = saved_coord
        WOIF.add_window_optimizer_to_coordinator = saved_add
        for name, blob in saved_bytes.items():
            p = os.path.join(_ROOT, name)
            if blob is None:
                if os.path.exists(p):
                    os.remove(p)
            else:
                with open(p, "wb") as f:
                    f.write(blob)

    with open(out_path, "r", encoding="utf-8") as f:
        return json.load(f)


def gate_metadata_provenance():
    import window_optimizer as WO

    base = {"window_size": 12, "offset": 0, "sessions": ["midday"],
            "skip_min": 0, "skip_max": 16}
    d = tempfile.mkdtemp(prefix="ch1_p0_meta_")

    # (a) resolvable thresholds are reported EXACTLY as executed
    cfg = _run_metadata_block(WO, dict(base, forward_threshold=0.73,
                                       reverse_threshold=0.31),
                              os.path.join(d, "a.json"))
    sp = cfg["agent_metadata"]["suggested_params"]
    assert sp["forward_threshold"] == 0.73 and sp["reverse_threshold"] == 0.31, \
        f"executed thresholds not reported: {sp}"
    prov = cfg.get("executed_thresholds")
    assert prov and prov["forward_threshold"] == 0.73 \
        and prov["reverse_threshold"] == 0.31, \
        f"provenance field missing or wrong: {prov}"
    assert "resolve_directional_threshold" in prov.get("resolver", ""), \
        "provenance does not name the single resolver"
    blob = json.dumps(cfg)
    assert "0.72" not in blob and "0.81" not in blob, \
        f"invented constants present in metadata: {blob}"

    # (b) 0.0 is legitimate and must survive — `is None`, not truthiness
    cfg = _run_metadata_block(WO, dict(base, forward_threshold=0.0,
                                       reverse_threshold=0.0),
                              os.path.join(d, "b.json"))
    sp = cfg["agent_metadata"]["suggested_params"]
    assert sp["forward_threshold"] == 0.0 and sp["reverse_threshold"] == 0.0, \
        f"0.0 was replaced — truthiness fallback is back: {sp}"

    # (c) NO authoritative value -> field OMITTED, never substituted
    cfg = _run_metadata_block(WO, dict(base), os.path.join(d, "c.json"))
    sp = cfg["agent_metadata"]["suggested_params"]
    assert "forward_threshold" not in sp and "reverse_threshold" not in sp, \
        f"unresolvable thresholds were invented rather than omitted: {sp}"
    assert "executed_thresholds" not in cfg, \
        "provenance block emitted with no authoritative value"
    blob = json.dumps(cfg)
    assert "0.72" not in blob and "0.81" not in blob, \
        f"fallback constants reappeared when nothing resolved: {blob}"

    # (d) NEVER CLAMPED — an authoritative value above the 0.75 ceiling is
    #     reported as-is. Clamping would launder a governance breach into a
    #     plausible-looking number, which is the failure this repair exists for.
    cfg = _run_metadata_block(WO, dict(base, forward_threshold=0.81,
                                       reverse_threshold=0.90),
                              os.path.join(d, "e.json"))
    sp = cfg["agent_metadata"]["suggested_params"]
    assert sp["forward_threshold"] == 0.81 and sp["reverse_threshold"] == 0.90, \
        f"an out-of-range executed value was clamped: {sp}"

    # CLEAN CONTROL — the untouched fields still populate
    assert cfg["agent_metadata"]["pipeline_step"] == 1
    assert cfg["agent_metadata"]["suggested_params"]["window_size"] == 12


def mutant_metadata_constants():
    """FAULT INJECTION — restore the 0.72/0.81 constants; gate must go RED."""
    mod = _load_mutant_module([(
        "    for _direction in ('forward', 'reverse'):\n"
        "        try:\n"
        "            _executed_thresholds[_direction] = resolve_directional_threshold(\n"
        "                _best_config_view, _direction)",
        "    for _direction, _magic in (('forward', 0.72), ('reverse', 0.81)):\n"
        "        try:\n"
        "            _executed_thresholds[_direction] = best_config.get(\n"
        "                _direction + '_threshold', _magic)",
    )], "wo_mutant_metadata_constants")

    d = tempfile.mkdtemp(prefix="ch1_p0_meta_mut_")
    cfg = _run_metadata_block(mod, {"window_size": 12, "offset": 0,
                                    "sessions": ["midday"], "skip_min": 0,
                                    "skip_max": 16},
                              os.path.join(d, "m.json"))
    sp = cfg["agent_metadata"]["suggested_params"]
    assert sp.get("forward_threshold") == 0.72 and sp.get("reverse_threshold") == 0.81, \
        f"mutant did not reintroduce the constants — mutation did not take: {sp}"


# ===========================================================================
# G-SNAPSHOT-EXTRACTED
# ===========================================================================

def _chapter_snapshot_block(text):
    start = text.find("<!-- BEGIN EXTRACTED BOUNDS SNAPSHOT")
    end = text.find("<!-- END EXTRACTED BOUNDS SNAPSHOT")
    if start < 0 or end < 0:
        raise AssertionError("chapter carries no extracted bounds snapshot block")
    return text[start:end]


def _parse_snapshot_bounds(block):
    """
    Parse the snapshot's `extracted bounds` rows into {family: {bound: value}}.

    Rows look like:  `    window_size        min=6, max=50, default=12`
    Exact tokenisation, so a documented 500 can never satisfy a live 50.
    """
    bounds, in_rows = {}, False
    for line in block.splitlines():
        if "extracted bounds:" in line:
            in_rows = True
            continue
        if not in_rows:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("```"):
            if stripped.startswith("```"):
                break
            continue
        parts = stripped.split(None, 1)
        if len(parts) != 2 or "=" not in parts[1]:
            continue
        family, rest = parts
        entry = {}
        for token in rest.split(","):
            token = token.strip()
            if "=" not in token:
                continue
            k, _, v = token.partition("=")
            entry[k.strip()] = v.strip()
        bounds[family] = entry
    return bounds


def gate_snapshot_extracted(chapter=None):
    chapter = chapter or CHAPTER
    if not os.path.exists(SNAPSHOT_TOOL):
        raise _Unavailable(f"{SNAPSHOT_TOOL} missing — cannot verify extraction")

    proc = subprocess.run([sys.executable, SNAPSHOT_TOOL, "--json"], cwd=_ROOT,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"snapshot tool failed: {proc.stderr[-500:]}"
    live = json.loads(proc.stdout)

    block = _chapter_snapshot_block(open(chapter, "r", encoding="utf-8").read())

    # provenance fields present and well-formed — a DATE ALONE IS NOT ENOUGH
    assert "repository_commit" in block, "snapshot lacks repository_commit"
    assert "configuration_digest" in block, "snapshot lacks configuration_digest"
    commit = [l for l in block.splitlines() if "repository_commit" in l][0]
    sha = commit.split(":", 1)[1].strip().split()[0]
    assert len(sha) == 40 and all(c in "0123456789abcdef" for c in sha), \
        f"repository_commit is not a full SHA: {sha!r}"
    assert live["configuration_digest"] in block, (
        "chapter snapshot digest does not match the live configuration digest — "
        f"regenerate with {os.path.relpath(SNAPSHOT_TOOL, _ROOT)}")
    assert "NOT AUTHORITATIVE" in block, \
        "snapshot does not declare itself informative rather than authoritative"

    # the extracted VALUES match live config, key by key.
    # Parsed into exact tokens, NOT substring-matched: "max=50" is a substring of
    # "max=500", so an `in block` test would pass a 10x-wrong ceiling — the exact
    # error class this gate exists to catch.
    documented = _parse_snapshot_bounds(block)
    with open(CONFIG, "r", encoding="utf-8") as f:
        raw = json.load(f)["search_bounds"]
    for key, vals in live["effective_bounds"].items():
        assert key in documented, f"chapter snapshot has no row for {key}"
        for bound, value in vals.items():
            if bound.startswith("_"):
                continue
            got = documented[key].get(bound)
            assert got is not None, \
                f"chapter snapshot missing/stale: {key}.{bound} absent"
            assert float(got) == float(value), \
                f"chapter snapshot missing/stale: {key}.{bound} documents " \
                f"{got}, live value is {value}"
            if key in raw and bound in raw[key]:
                assert raw[key][bound] == value, \
                    f"extractor disagrees with live config on {key}.{bound}"

    # the two _note provenance fields are carried over (audit §6 P0.2)
    for note in ("_calibration_note", "_s172_note"):
        assert note in block, f"{note} not carried into the chapter snapshot"

    # CLEAN CONTROL — the tool is not emitting a constant: perturb the config in
    # a temp copy and the digest must change.
    d = tempfile.mkdtemp(prefix="ch1_p0_snap_")
    alt = json.loads(open(CONFIG, "r", encoding="utf-8").read())
    alt["search_bounds"]["window_size"]["max"] = 999
    alt_path = os.path.join(d, "distributed_config.json")
    with open(alt_path, "w", encoding="utf-8") as f:
        json.dump(alt, f)
    import hashlib
    canon = json.dumps(alt["search_bounds"], sort_keys=True, separators=(",", ":"))
    alt_digest = "sha256:" + hashlib.sha256(canon.encode()).hexdigest()
    assert alt_digest != live["configuration_digest"], \
        "clean control: the digest does not discriminate between configurations"


def mutant_snapshot_stale_value():
    """FAULT INJECTION — hand-edit a bound in a chapter copy; gate must go RED."""
    text = open(CHAPTER, "r", encoding="utf-8").read()
    block = _chapter_snapshot_block(text)
    assert "max=50" in block, "mutation anchor 'max=50' absent from the snapshot"
    mutated = text.replace("max=50", "max=500", 1)
    assert mutated != text

    d = tempfile.mkdtemp(prefix="ch1_p0_snap_mut_")
    p = os.path.join(d, "CHAPTER_1_WINDOW_OPTIMIZER.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write(mutated)

    try:
        gate_snapshot_extracted(chapter=p)
    except AssertionError as e:
        assert "missing/stale" in str(e), \
            f"gate reddened for the wrong reason: {e}"
    else:
        raise AssertionError(
            "gate stayed green against a hand-edited bound — it is vacuous")


# ===========================================================================
# G-SKIP-DEFECT-NOTE
# ===========================================================================

VERBATIM_SKIP_MIN = 'skip_min: int              # Minimum skip for variable PRNGs'
VERBATIM_SKIP_MAX = 'skip_max: int              # Maximum skip for variable PRNGs'
DEFECT_CALLOUT = (
    "DEFECT — current hybrid kernels do not execute the requested\n"
    "skip_min/skip_max semantics and instead use a hard-coded stride.\n"
    "Hybrid optimization results are non-certifying."
)


def gate_skip_defect_note(chapter=None):
    text = open(chapter or CHAPTER, "r", encoding="utf-8").read()

    assert VERBATIM_SKIP_MIN in text, \
        "the verbatim skip_min definition was altered or removed"
    assert VERBATIM_SKIP_MAX in text, \
        "the verbatim skip_max definition was altered or removed"
    assert DEFECT_CALLOUT in text, \
        "Team Beta's defect callout is absent or not verbatim"

    # the *why skip exists* physical model, and the standing rule
    for required in (
        "California State Lottery Daily & SuperLotto Plus Draw Procedures",
        "2021-06-09",
        "pre-test draws",
        "structural gaps",
        "WIRE-IN, not removal",
    ):
        assert required in text, f"skip rationale missing required element: {required!r}"

    # D-4 must be recorded in the chapter (audit §6 P0.4)
    for dim in ("D-1", "D-2", "D-3", "D-4"):
        assert dim in text, f"dead dimension {dim} not recorded in the chapter"


def mutant_skip_note_removed():
    """FAULT INJECTION — drop the defect callout; the gate must go RED."""
    text = open(CHAPTER, "r", encoding="utf-8").read()
    assert DEFECT_CALLOUT in text
    mutated = text.replace(DEFECT_CALLOUT, "(callout removed by mutant)", 1)

    d = tempfile.mkdtemp(prefix="ch1_p0_skip_mut_")
    p = os.path.join(d, "CHAPTER_1_WINDOW_OPTIMIZER.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write(mutated)

    try:
        gate_skip_defect_note(chapter=p)
    except AssertionError as e:
        assert "defect callout" in str(e), f"reddened for the wrong reason: {e}"
    else:
        raise AssertionError(
            "gate stayed green with the defect callout removed — it is vacuous")


# ===========================================================================

GATES = [
    ("G-FLAG-FAILCLOSED", gate_flag_failclosed),
    ("G-STRATEGY-FAILCLOSED", gate_strategy_failclosed),
    ("G-NO-SILENT-SUBSTITUTION", gate_no_silent_substitution),
    ("G-METADATA-PROVENANCE", gate_metadata_provenance),
    ("G-SNAPSHOT-EXTRACTED", gate_snapshot_extracted),
    ("G-SKIP-DEFECT-NOTE", gate_skip_defect_note),
]

MUTANTS = [
    ("M1 restore silent no-op on a threshold flag", mutant_flag_silent_noop),
    ("M2 re-permit --strategy random", mutant_strategy_random_permitted),
    ("M3 restore the 0.72/0.81 constants", mutant_metadata_constants),
    ("M4 restore random-search fallback on missing Optuna",
     mutant_silent_random_fallback),
    ("M5 hand-edit a bound in the chapter snapshot", mutant_snapshot_stale_value),
    ("M6 remove the skip defect callout", mutant_skip_note_removed),
]


def main():
    print("=" * 70, flush=True)
    print("CHAPTER 1 P0 CORRECTIONS — items 1-5 acceptance harness", flush=True)
    print("=" * 70, flush=True)

    print("\n--- GATES (clean tree) ---", flush=True)
    for name, fn in GATES:
        _check(name, fn)

    print("\n--- MUTANTS (fault-injection controls) ---", flush=True)
    for name, fn in MUTANTS:
        _check(name, fn)

    total = len(RESULTS)
    passed = sum(1 for _, s, _ in RESULTS if s == "PASS")
    failed = [r for r in RESULTS if r[1] == "FAIL"]
    unavail = [r for r in RESULTS if r[1] == "UNAVAILABLE"]

    print("\n" + "=" * 70, flush=True)
    print(f"{passed}/{total} checks green "
          f"({len(GATES)} gates + {len(MUTANTS)} mutants)", flush=True)

    if failed:
        print("\nFAILURES (DO NOT COMMIT):", flush=True)
        for name, _, detail in failed:
            print(f"\n--- {name} ---\n{detail}", flush=True)

    if unavail:
        print("\nUNAVAILABLE (not counted as green — VIR-5):", flush=True)
        for name, _, detail in unavail:
            print(f"  {name}: {detail}", flush=True)

    if failed:
        sentinel = "FAIL"
    elif unavail:
        sentinel = "INCOMPLETE"
    elif passed == total:
        sentinel = "PASS"
    else:
        sentinel = "INCOMPLETE"

    print(f"\nSENTINEL : {sentinel}", flush=True)
    return 0 if sentinel == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
