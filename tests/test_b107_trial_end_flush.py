"""B107 (2026-12-07): a completed trial's pending tail must be in the D6.2 checkpoint at trial end.

TODO row B107: with the [S149] per-trial NPZ write removed (B39, commit 75b4e8c), a Step 1 crash
loses the unflushed tail of fewer than PRNG_FLUSH_EVERY (default 10) bidirectional records — the D6
flush (`_flush_npz_incremental`) writes only when 10 new records accumulated
(window_optimizer_integration_final.py:765-767). B107 forces the EXISTING flush at trial end
(`force=True` from the Optuna after-trial callback in
window_optimizer_bayesian.create_incremental_save_callback, and at the end of each route's
objective), so each trial ATTEMPTS to checkpoint its tail before COMPLETE. [Q5 s132a] The records
are durable only after a successful validated write; a failed write (D6 contract: non-fatal) is
recorded on the trial and the study before COMPLETE (gates at the end of this file). The flush
still writes the run-isolated `.s172_checkpoint/<run_id>/`
members — never the finalizer-owned alias names (that write was B39's defect).

Test shape:
  * the REAL callback is driven by a REAL Optuna study with one COMPLETE trial (as the B39 test);
  * a REAL D6.2 RunContext is installed on the real window_optimizer_integration_final module, with
    `checkpoint_dir` inside the temp root — the flush then writes the run-isolated member pair there;
  * records are the canonical 24 fields (the flush runs the finalizer's three walls over them);
  * `_FLUSH_EVERY` is pinned to 10, so 1..9 records are BELOW threshold: only a forced trial-end
    flush can land them (the pre-B107 code flushes nothing at trial end — red on main);
  * credited assertions: after the trial ends, checkpoint member B carries exactly the pending
    seeds, and the in-memory tail is cleared (the records left memory INTO the checkpoint);
  * mutant arms: the fixed source with the forced call degraded to a threshold-gated call, or
    removed entirely, must FAIL the same assertions — proving they credit the forced flush and not
    the study drive alone.

Not covered here (stated, not claimed): a full crash-and-resume of optimize_window.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

optuna = pytest.importorskip("optuna")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import utils.checkpoint_d6_2 as CK                          # noqa: E402
import window_optimizer_integration_final as W              # noqa: E402

_BAYES_PATH = REPO / "window_optimizer_bayesian.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _records(n):
    """Canonical 24-field records — anything less fails the flush's three walls."""
    return [{
        "seed": 1000 + i, "forward_match_rate": 0.4, "reverse_match_rate": 0.6,
        "score": 0.5, "window_size": 8, "offset": 0, "skip_min": 0,
        "skip_max": 16, "skip_range": 16, "sessions": ["midday"],
        "trial_number": 1, "prng_base": "java_lcg",
        "skip_mode": "constant", "prng_type": "java_lcg",
        "forward_count": 10.0, "reverse_count": 12.0,
        "bidirectional_count": 3.0, "intersection_count": 3.0,
        "intersection_ratio": 0.25, "forward_only_count": 7.0,
        "reverse_only_count": 9.0, "survivor_overlap_ratio": 0.3,
        "bidirectional_selectivity": 10.0 / 12.0,
        "intersection_weight": 3.0 / 22.0,
    } for i in range(n)]


def _context(root: Path):
    comps = CK.run_context_components(
        dataset_version_id="daily3-20260801T000000000000Z-abcdef123456",
        dataset_filename="daily3-20260801T000000000000Z-abcdef123456.json",
        dataset_sha256="ab" * 32, repository_commit="c" * 40,
        prng_base="java_lcg", skip_modes_executed=("constant",),
        seed_start=0, seed_count=1_000_000, execution_set_id=None)
    return CK.RunContext(
        run_id="b107-run",
        checkpoint_dir=CK.resolve_checkpoint_dir(str(root), "b107-run"),
        run_context_digest=CK.build_run_context_digest(comps),
        prng_base="java_lcg", skip_modes_executed=("constant",),
        seed_start=0, seed_count=1_000_000, components=comps)


def _drive(mod, root: Path, n: int, monkeypatch):
    """Run the REAL callback through a REAL one-trial Optuna study."""
    monkeypatch.chdir(root)
    monkeypatch.delenv("PRNG_FLUSH_EVERY", raising=False)
    acc = {"forward_count": 0, "reverse_count": 0, "bidirectional": _records(n)}
    prev_every, prev_last = W._FLUSH_EVERY, W._flush_last_count
    W._FLUSH_EVERY = 10          # the default: the tail of 1..9 is below it
    W._flush_last_count = 0
    try:
        W._install_flush_run_context(_context(root))
        cb = mod.create_incremental_save_callback(
            output_config_path="optimal_window_config.json",
            output_survivors_path="bidirectional_survivors.json",
            total_trials=1, survivor_accumulator=acc)
        study = optuna.create_study(direction="maximize")
        study.optimize(lambda t: float(t.suggest_int("window_size", 12, 12)),
                       n_trials=1, callbacks=[cb])
    finally:
        W._clear_flush_run_context()
        W._FLUSH_EVERY, W._flush_last_count = prev_every, prev_last
    assert study.trials[0].state.name == "COMPLETE"
    return acc


def _checkpoint_members(root: Path):
    d = Path(CK.resolve_checkpoint_dir(str(root), "b107-run"))
    return d / CK.MEMBER_A_NAME, d / CK.MEMBER_B_NAME


def _assert_tail_in_checkpoint(root: Path, acc: dict, n: int):
    member_a, member_b = _checkpoint_members(root)
    assert member_a.is_file(), (
        "checkpoint member A was not written at trial end — the forced flush "
        "did not run")
    with np.load(member_b) as z:
        assert set(int(s) for s in z["seed"]) == {1000 + i for i in range(n)}, (
            "the trial's pending records are not in checkpoint member B")
    assert acc["bidirectional"] == [], (
        "the flushed tail stayed in memory — the checkpoint did not take "
        "ownership of the completed trial's records")


@pytest.mark.parametrize("n", [1, 9])
def test_trial_end_forced_flush_lands_tail(tmp_path, monkeypatch, n):
    mod = _load(_BAYES_PATH, f"wob_b107_fixed_{n}")
    acc = _drive(mod, tmp_path, n, monkeypatch)
    _assert_tail_in_checkpoint(tmp_path, acc, n)


# ── strict mutants: the credited assertions must red on the injected defect ──
_MUTANTS = {
    "threshold-gated": (
        '                _flush_npz_incremental(survivor_accumulator,\n'
        '                                       label=f"trial-end-{trial.number}", force=True)',
        '                _flush_npz_incremental(survivor_accumulator,\n'
        '                                       label=f"trial-end-{trial.number}")'),
    "call-removed": (
        '                from window_optimizer_integration_final import _flush_npz_incremental\n'
        '                _flush_npz_incremental(survivor_accumulator,\n'
        '                                       label=f"trial-end-{trial.number}", force=True)',
        '                pass  # MUTANT: trial-end forced flush removed'),
}


@pytest.mark.parametrize("mutant", sorted(_MUTANTS))
def test_mutants_red_the_credited_assertion(tmp_path, monkeypatch, mutant):
    old, new = _MUTANTS[mutant]
    src = _BAYES_PATH.read_text(encoding="utf-8")
    assert old in src, f"mutant anchor not found in the fixed source: {mutant}"
    mpath = tmp_path / "mut" / "window_optimizer_bayesian.py"
    mpath.parent.mkdir()
    mpath.write_text(src.replace(old, new))
    root = tmp_path / "root"
    root.mkdir()
    mod = _load(mpath, f"wob_b107_mut_{mutant}")
    acc = _drive(mod, root, 5, monkeypatch)
    with pytest.raises(AssertionError):
        _assert_tail_in_checkpoint(root, acc, 5)


# ═════════════════════════════════════════════════════════════════════════════
# [B107 BREAK 2, attack s126c BREAK 2] the forced flush must run at the END OF
# THE OBJECTIVE, before it returns: Optuna marks the trial COMPLETE only after
# the objective returns, and the trial-end callback runs after that point plus
# three slow steps — a kill -9 in that window left a COMPLETE trial with its
# 1-9 records only in memory. The two end-of-objective builders now call the
# flush with force=True (window_optimizer_integration_final.py, both call
# sites); the callback above is the second line of defence, not the first.
# ═════════════════════════════════════════════════════════════════════════════

def _pw_result(n):
    """A valid `step1_trial_populations_v2` result: n seeds in both constant maps."""
    m = {1000 + i: 0.5 for i in range(n)}
    b = {1000 + i: 0.6 for i in range(n)}
    return {
        "schema_version": "step1_trial_populations_v2",
        "forward_map_constant": dict(m), "reverse_map_constant": dict(b),
        "forward_map_variable": {}, "reverse_map_variable": {},
        "bidirectional_constant": set(m), "bidirectional_variable": set(),
        "pruned": False, "reason": None,
    }


def _drive_builder(mod, root: Path, n: int, monkeypatch):
    """Run the REAL PWC/ZMQ builder — the objective's last accumulator mutation —
    with a 1..9-record tail below _FLUSH_EVERY."""
    from window_optimizer import WindowConfig
    monkeypatch.delenv("PRNG_FLUSH_EVERY", raising=False)
    acc = {"forward_count": 0, "reverse_count": 0, "bidirectional": []}
    prev_every, prev_last = mod._FLUSH_EVERY, mod._flush_last_count
    mod._FLUSH_EVERY = 10          # the tail of 1..9 is below it
    mod._flush_last_count = 0
    try:
        mod._install_flush_run_context(_context(root))
        tr = mod._build_test_result_from_pw(
            _pw_result(n), acc,
            WindowConfig(window_size=8, offset=0, sessions=["midday"],
                         skip_min=0, skip_max=16),
            "java_lcg", 1)
    finally:
        mod._clear_flush_run_context()
        mod._FLUSH_EVERY, mod._flush_last_count = prev_every, prev_last
    assert tr is not None
    return acc


@pytest.mark.parametrize("n", [1, 9])
def test_objective_end_flush_lands_tail(tmp_path, monkeypatch, n):
    """The builder's end-of-objective flush is FORCED: the pending tail is in the
    run-isolated checkpoint before the objective returns — the property a kill -9
    after COMPLETE depends on (the callback runs too late to provide it)."""
    acc = _drive_builder(W, tmp_path, n, monkeypatch)
    _assert_tail_in_checkpoint(tmp_path, acc, n)


def _miner_builder_force_flags(src: str):
    import ast as _ast
    tree = _ast.parse(src)
    for node in _ast.walk(tree):
        if isinstance(node, _ast.FunctionDef) and node.name == "_build_test_result_from_miner":
            flags = []
            for sub in _ast.walk(node):
                if (isinstance(sub, _ast.Call)
                        and getattr(sub.func, "id", "") == "_flush_npz_incremental"):
                    flags.append(any(
                        k.arg == "force" and isinstance(k.value, _ast.Constant)
                        and k.value.value is True for k in sub.keywords))
            return flags
    raise AssertionError("_build_test_result_from_miner not found")


def test_miner_builder_objective_flush_is_forced():
    """The miner builder's end-of-objective flush is the same forced call — pinned
    inside _build_test_result_from_miner (its own ingress walls are proved by the
    pwc suite, which declares this edit)."""
    src = Path(W.__file__).read_text(encoding="utf-8")
    assert _miner_builder_force_flags(src) == [True], (
        "the miner builder's flush call is not forced — a COMPLETE miner trial "
        "could lose its tail to a kill -9 after the objective returned")


# ── BREAK 2 strict mutants: the credited assertions must red on the injected defect ──

_FORCED_CALL = ('        _flush_npz_incremental(accumulator, label=f"chunk/trial-{trial_number}",\n'
                '                               force=True)')
_GATED_CALL = ('        _flush_npz_incremental(accumulator, label=f"chunk/trial-{trial_number}")')


# The forced end-of-objective calls, in file order: the PW/ZMQ builder, the miner
# builder, and (s129b, attack s128b RISK 1) the legacy route in run_bidirectional_test.
_SITE_PW, _SITE_MINER, _SITE_LEGACY = 0, 1, 2


def _replace_nth(text, old, new, n):
    parts = text.split(old)
    assert len(parts) - 1 == 3, (
        f"expected exactly the three forced end-of-objective calls, found {len(parts) - 1}")
    return old.join(parts[:n + 1]) + new + old.join(parts[n + 1:])


def _woi_mutant(tmp_path, site):
    src = Path(W.__file__).read_text(encoding="utf-8")
    mpath = tmp_path / "mut" / "window_optimizer_integration_final.py"
    mpath.parent.mkdir()
    mpath.write_text(_replace_nth(src, _FORCED_CALL, _GATED_CALL, site))
    return _load(mpath, f"woi_b107_break2_site{site}")


def test_forced_call_sites_are_where_declared():
    """The three forced calls sit in the PW builder, the miner builder and
    run_bidirectional_test, in that order — so the index-based mutants below
    degrade the call they claim to."""
    import ast as _ast
    src = Path(W.__file__).read_text(encoding="utf-8")
    owners = []
    for node in _ast.walk(_ast.parse(src)):
        if isinstance(node, _ast.FunctionDef) and node.name in (
                "_build_test_result_from_pw", "_build_test_result_from_miner",
                "run_bidirectional_test"):
            for sub in _ast.walk(node):
                if (isinstance(sub, _ast.Call)
                        and getattr(sub.func, "id", "") == "_flush_npz_incremental"
                        and any(k.arg == "force" for k in sub.keywords)):
                    owners.append((sub.lineno, node.name))
    assert [n for _, n in sorted(owners)] == [
        "_build_test_result_from_pw", "_build_test_result_from_miner",
        "run_bidirectional_test"], owners


def test_mutant_pw_builder_threshold_gated_reds(tmp_path, monkeypatch):
    """Without force=True at the PW/ZMQ builder the tail is below the cadence
    threshold again: nothing lands in the checkpoint at the end of the objective."""
    mod = _woi_mutant(tmp_path, _SITE_PW)
    root = tmp_path / "root"
    root.mkdir()
    acc = _drive_builder(mod, root, 5, monkeypatch)
    with pytest.raises(AssertionError):
        _assert_tail_in_checkpoint(root, acc, 5)


def test_mutant_miner_builder_threshold_gated_reds(tmp_path):
    """Without force=True at the miner builder the miner-side pin reds."""
    mpath = tmp_path / "mut" / "window_optimizer_integration_final.py"
    mpath.parent.mkdir()
    mpath.write_text(_replace_nth(
        Path(W.__file__).read_text(encoding="utf-8"), _FORCED_CALL, _GATED_CALL,
        _SITE_MINER))
    assert _miner_builder_force_flags(mpath.read_text(encoding="utf-8")) == [False], (
        "the mutant did not degrade the miner builder's flush — the pin assertion "
        "would be vacuous")


# ═════════════════════════════════════════════════════════════════════════════
# [s129b, attack s128b RISK 1] THE LEGACY ROUTE. The command-line default when
# none of --use-range-miner / --use-persistent-workers / --use-zmq-sqlite is set.
# Its objective appended records to the accumulator and never flushed, so it
# relied only on the trial-end callback, which s126c showed runs too late. The
# REAL run_bidirectional_test is driven here through a fake coordinator that
# returns the coordinator's own result shape (no worker runs, no GPU).
# ═════════════════════════════════════════════════════════════════════════════

class _LegacyCoord:
    """No use_range_miner / use_persistent_workers / use_zmq_sqlite attribute:
    run_bidirectional_test takes the legacy branch."""

    def __init__(self, seeds):
        self.seeds = list(seeds)
        self.calls = 0

    def execute_distributed_analysis(self, target_file, output_file, args, seeds,
                                     samples, lmax, grid):
        self.calls += 1
        return {"results": [{"survivors": [
            {"seed": s, "match_rate": 0.5} for s in self.seeds]}],
            "total_jobs": 1, "successful_jobs": 1, "failed_jobs": 0}


def _drive_legacy(mod, root: Path, n: int, monkeypatch):
    from window_optimizer import WindowConfig
    monkeypatch.chdir(root)
    monkeypatch.delenv("PRNG_FLUSH_EVERY", raising=False)
    acc = {"forward_count": 0, "reverse_count": 0, "bidirectional": []}
    coord = _LegacyCoord(1000 + i for i in range(n))
    prev_every, prev_last = mod._FLUSH_EVERY, mod._flush_last_count
    mod._FLUSH_EVERY = 10          # the tail of 1..9 is below it
    mod._flush_last_count = 0
    try:
        mod._install_flush_run_context(_context(root))
        tr = mod.run_bidirectional_test(
            coord,
            WindowConfig(window_size=8, offset=0, sessions=["midday"],
                         skip_min=0, skip_max=16),
            str(root / "daily3.json"), 0, 1_000_000,
            prng_base="java_lcg", test_both_modes=False,
            trial_number=1, accumulator=acc)
    finally:
        mod._clear_flush_run_context()
        mod._FLUSH_EVERY, mod._flush_last_count = prev_every, prev_last
    assert coord.calls == 2, "the legacy branch (forward + reverse sieve) did not run"
    assert tr.step1_sweep_evidence["route"] == "legacy"
    return acc


@pytest.mark.parametrize("n", [1, 9])
def test_legacy_route_objective_end_flush_lands_tail(tmp_path, monkeypatch, n):
    """The legacy objective's end-of-objective flush is FORCED: the pending tail is
    in the run-isolated checkpoint before run_bidirectional_test returns."""
    acc = _drive_legacy(W, tmp_path, n, monkeypatch)
    _assert_tail_in_checkpoint(tmp_path, acc, n)


def test_mutant_legacy_route_threshold_gated_reds(tmp_path, monkeypatch):
    """Strict mutant: the legacy call degraded to the threshold-gated form leaves
    the 5-record tail in memory — the credited assertion reds."""
    mod = _woi_mutant(tmp_path, _SITE_LEGACY)
    root = tmp_path / "root"
    root.mkdir()
    acc = _drive_legacy(mod, root, 5, monkeypatch)
    with pytest.raises(AssertionError):
        _assert_tail_in_checkpoint(root, acc, 5)


def test_mutant_legacy_route_call_removed_reds(tmp_path, monkeypatch):
    """Strict mutant: the legacy call removed (the pre-s129b tree) — reds."""
    src = Path(W.__file__).read_text(encoding="utf-8")
    parts = src.split(_FORCED_CALL)
    assert len(parts) == 4
    mtext = _FORCED_CALL.join(parts[:3]) + "        pass  # MUTANT: legacy flush removed" + parts[3]
    mpath = tmp_path / "mut" / "window_optimizer_integration_final.py"
    mpath.parent.mkdir()
    mpath.write_text(mtext)
    mod = _load(mpath, "woi_b107_legacy_removed")
    root = tmp_path / "root"
    root.mkdir()
    acc = _drive_legacy(mod, root, 5, monkeypatch)
    with pytest.raises(AssertionError):
        _assert_tail_in_checkpoint(root, acc, 5)


# ═════════════════════════════════════════════════════════════════════════════
# [Q5 s132a, Beta X-STEP1-RESUME R1 Q5] the forced flush is an ATTEMPT. A write
# failure (ENOSPC) is non-fatal by the D6 contract, so Optuna still marks the
# trial COMPLETE — the study body now records, BEFORE COMPLETE, that the trial's
# records are not durable (trial attrs), lists it on the study, and a later
# resume names it. Driven through the REAL run_optimization with a stub
# objective that does what the three route builders do: append the trial's
# records, then call the forced flush.
# ═════════════════════════════════════════════════════════════════════════════
import errno as _errno                                      # noqa: E402


def _recs_at(base, n, trial_number):
    out = _records(n)
    for i, r in enumerate(out):
        r["seed"] = base + i
        r["trial_number"] = trial_number
    return out


def _run_body(mod, root: Path, acc, *, trials=1, resume=False, name="", fail=False,
              monkeypatch=None, seed_base=1000, plan=None):
    """REAL OptunaBayesianSearch.run_optimization; storage + cwd in `root`.
    `plan` (Q5 s134b): {objective call index: n records | "prune" | ("prune", n)};
    default 3 records per trial. "prune" prunes BEFORE adding records; ("prune", n)
    adds n records, then prunes (the legacy route can do either)."""
    from window_optimizer import SearchBounds
    (root / "optuna_studies").mkdir(exist_ok=True)
    monkeypatch.chdir(root)
    monkeypatch.setattr(mod, "_OPTUNA_STORAGE_BASE", str(root))
    if fail:
        def _enospc(*a, **k):
            raise OSError(_errno.ENOSPC, "No space left on device (injected)")
        monkeypatch.setattr(W, "_write_checkpoint_transaction", _enospc)
    calls = []

    def objective(config, optuna_trial=None):
        tn = optuna_trial.number
        step = (plan or {}).get(len(calls), 3)
        n = step[1] if isinstance(step, tuple) else (0 if step == "prune" else step)
        acc["bidirectional"].extend(_recs_at(seed_base + 100 * len(calls), n, tn + 1))
        calls.append(tn)
        if step == "prune" or isinstance(step, tuple):
            raise optuna.TrialPruned()
        W._flush_npz_incremental(acc, label=f"q5-trial-{tn}", force=True)
        return mod.OptimizationResult(config=config, forward_count=3, reverse_count=3,
                                      bidirectional_count=3)

    search = mod.OptunaBayesianSearch(n_startup_trials=1, seed=0)
    search._survivor_accumulator = acc
    prev_every, prev_last = W._FLUSH_EVERY, W._flush_last_count
    W._FLUSH_EVERY = 10
    W._flush_last_count = 0
    try:
        W._install_flush_run_context(_context(root))
        search.run_optimization(
            objective, SearchBounds(), trials, mod.ResultScorer(),
            sampler=optuna.samplers.RandomSampler(seed=0),
            sampler_metadata={"strategy": "q5-test"},
            resume_study=resume, study_name=name)
    finally:
        W._clear_flush_run_context()
        W._FLUSH_EVERY, W._flush_last_count = prev_every, prev_last
    import glob
    dbs = glob.glob(str(root / "optuna_studies" / "window_opt_*.db"))
    assert len(dbs) == 1, dbs
    sname = Path(dbs[0]).stem
    study = optuna.load_study(study_name=sname, storage=f"sqlite:///{dbs[0]}")
    return study, search, calls


def _assert_failed_write_recorded(study):
    t = study.trials[0]
    assert t.state.name == "COMPLETE", "the D6 failure contract is non-fatal: COMPLETE expected"
    assert t.user_attrs.get("step1_checkpoint_durable") is False, (
        f"a COMPLETE trial whose forced flush FAILED is not recorded undurable: {t.user_attrs}")
    assert t.user_attrs.get("step1_checkpoint_pending_records") == 3, t.user_attrs
    listed = study.user_attrs.get("step1_checkpoint_undurable_trials") or []
    assert [e.get("trial") for e in listed] == [0], (
        f"the study does not list the undurable trial: {listed}")


def test_q5_enospc_complete_trial_is_recorded_undurable(tmp_path, monkeypatch):
    mod = _load(_BAYES_PATH, "wob_q5_fail")
    acc = {"forward_count": 0, "reverse_count": 0, "bidirectional": []}
    study, _, calls = _run_body(mod, tmp_path, acc, fail=True, monkeypatch=monkeypatch)
    assert calls == [0]
    member_a, _ = _checkpoint_members(tmp_path)
    assert not member_a.exists(), "the injected ENOSPC did not stop the write"
    assert len(acc["bidirectional"]) == 3, "the D6 contract keeps every record in memory"
    _assert_failed_write_recorded(study)


def test_q5_success_control_is_durable(tmp_path, monkeypatch):
    mod = _load(_BAYES_PATH, "wob_q5_ok")
    acc = {"forward_count": 0, "reverse_count": 0, "bidirectional": []}
    study, _, _ = _run_body(mod, tmp_path, acc, monkeypatch=monkeypatch)
    t = study.trials[0]
    assert t.user_attrs.get("step1_checkpoint_durable") is True, t.user_attrs
    assert t.user_attrs.get("step1_checkpoint_pending_records") == 0, t.user_attrs
    assert not study.user_attrs.get("step1_checkpoint_undurable_trials"), study.user_attrs
    member_a, _ = _checkpoint_members(tmp_path)
    assert member_a.is_file()


def test_q5_resume_after_process_death_names_the_trial(tmp_path, monkeypatch, capsys):
    """Process 1: ENOSPC, then 'dies' (its accumulator is dropped). Process 2 (a new
    accumulator) resumes the study by name and its own flush succeeds: the dead
    process's entry must SURVIVE that success and the resume must name trial 0."""
    mod = _load(_BAYES_PATH, "wob_q5_resume")
    acc1 = {"forward_count": 0, "reverse_count": 0, "bidirectional": []}
    study, _, _ = _run_body(mod, tmp_path, acc1, fail=True, monkeypatch=monkeypatch)
    monkeypatch.undo()
    del acc1                                      # the process died with its records
    capsys.readouterr()
    acc2 = {"forward_count": 0, "reverse_count": 0, "bidirectional": []}
    study, search, calls = _run_body(mod, tmp_path, acc2, resume=True,
                                     name=study.study_name, monkeypatch=monkeypatch,
                                     seed_base=5000)
    err = capsys.readouterr().err
    assert calls == [1]
    assert "trial(s) [0]" in err, f"the resume did not name the pending trial: {err[-600:]}"
    # [Q5 s134b, Beta R2 Q5] the entry is the state at the last recorded check, not
    # proof of loss: the message must say PENDING and must not claim the records are
    # missing from the recovered checkpoint
    _msg = err[err.index("resumed study"):]
    assert "PENDING" in _msg and "does not establish" in _msg and "never reached" not in _msg, (
        f"the resume message claims loss it cannot establish: {_msg[:600]}")
    assert getattr(search, "_step1_undurable_trials_at_resume", None) == [0]
    assert study.trials[1].user_attrs.get("step1_checkpoint_durable") is True
    listed = study.user_attrs.get("step1_checkpoint_undurable_trials") or []
    assert [e.get("trial") for e in listed] == [0], (
        f"a NEW process's successful flush cleared the dead process's entry: {listed}")


def test_q5_same_process_later_success_clears_entry(tmp_path, monkeypatch):
    """In ONE process the records stay in memory, so a later successful flush (the
    checkpoint is cumulative) makes them durable: the entry is removed."""
    mod = _load(_BAYES_PATH, "wob_q5_same")
    acc = {"forward_count": 0, "reverse_count": 0, "bidirectional": []}
    calls = {"n": 0}
    real = W._write_checkpoint_transaction

    def fail_first(*a, **k):
        calls["n"] += 1
        if calls["n"] <= 2:          # trial 0: objective flush + callback retry fail
            raise OSError(_errno.ENOSPC, "injected")
        return real(*a, **k)
    monkeypatch.setattr(W, "_write_checkpoint_transaction", fail_first)
    study, _, _ = _run_body(mod, tmp_path, acc, trials=2, monkeypatch=monkeypatch)
    assert study.trials[0].user_attrs.get("step1_checkpoint_durable") is False
    assert study.trials[1].user_attrs.get("step1_checkpoint_durable") is True
    assert not study.user_attrs.get("step1_checkpoint_undurable_trials"), study.user_attrs
    _, member_b = _checkpoint_members(tmp_path)
    with np.load(member_b) as z:
        assert len(set(int(s) for s in z["seed"])) == 6, "trial 0's records not in the checkpoint"


# strict mutants: each must red the credited ENOSPC assertion
_Q5_MUTANTS = {
    "objective-end-record-removed": (
        "                _record_checkpoint_durability(trial.study, trial, _ckd_acc,\n"
        "                                              at_objective_end=True)\n",
        "                pass  # MUTANT: durability not recorded before COMPLETE\n"),
    "pending-always-zero": (
        "    _acc_pending = int(_flush_pending_count(accumulator))\n",
        "    _acc_pending = 0  # MUTANT\n"),
}


@pytest.mark.parametrize("mutant", sorted(_Q5_MUTANTS))
def test_q5_mutants_red(tmp_path, monkeypatch, mutant):
    old, new = _Q5_MUTANTS[mutant]
    src = _BAYES_PATH.read_text(encoding="utf-8")
    assert src.count(old) == 1, f"mutant anchor not found once: {mutant}"
    mpath = tmp_path / "mut" / "window_optimizer_bayesian.py"
    mpath.parent.mkdir()
    mpath.write_text(src.replace(old, new))
    root = tmp_path / "root"
    root.mkdir()
    mod = _load(mpath, f"wob_q5_mut_{mutant}")
    acc = {"forward_count": 0, "reverse_count": 0, "bidirectional": []}
    study, _, _ = _run_body(mod, root, acc, fail=True, monkeypatch=monkeypatch)
    with pytest.raises(AssertionError, match="is not recorded undurable"):
        _assert_failed_write_recorded(study)


def test_q5_mutant_resume_clears_foreign_entries_reds(tmp_path, monkeypatch, capsys):
    """Strict mutant: a successful flush clears EVERY entry (not just its own
    process's) — the process-death test must red."""
    old = '        _new = [e for e in _listed if e.get("process") != _token]\n'
    src = _BAYES_PATH.read_text(encoding="utf-8")
    assert src.count(old) == 1
    mpath = tmp_path / "mut" / "window_optimizer_bayesian.py"
    mpath.parent.mkdir()
    mpath.write_text(src.replace(old, "        _new = []  # MUTANT\n"))
    monkeypatch.setattr(sys.modules[__name__], "_BAYES_PATH", mpath)
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(AssertionError, match="cleared the dead process's entry"):
        test_q5_resume_after_process_death_names_the_trial(root, monkeypatch, capsys)


# ═════════════════════════════════════════════════════════════════════════════
# [Q5 s134b, Beta X-STEP1-RESUME R2 Q5] per-trial attribution. ENOSPC on every
# write: trial 0 adds 3 records and completes; trial 1 adds ZERO records and
# completes (a valid zero-survivor sweep); trial 2 prunes before adding records;
# trial 3 adds 2 records and then prunes. Only the trials that SUPPLIED pending
# records are charged, each with its own count; a fresh-accumulator resume names
# exactly those.
# ═════════════════════════════════════════════════════════════════════════════
_Q5B_PLAN = {0: 3, 1: 0, 2: "prune", 3: ("prune", 2)}


def _assert_attribution(study):
    st = [t.state.name for t in study.trials]
    assert st == ["COMPLETE", "COMPLETE", "PRUNED", "PRUNED"], st
    t0, t1 = study.trials[0], study.trials[1]
    assert t0.user_attrs.get("step1_checkpoint_durable") is False, t0.user_attrs
    assert t0.user_attrs.get("step1_checkpoint_pending_records") == 3, t0.user_attrs
    assert t1.user_attrs.get("step1_checkpoint_durable") is True, (
        f"a zero-record trial is charged with another trial's records: {t1.user_attrs}")
    assert t1.user_attrs.get("step1_checkpoint_pending_records") == 0, (
        f"a zero-record trial is charged with another trial's records: {t1.user_attrs}")
    assert t1.user_attrs.get("step1_checkpoint_accumulator_pending_records") == 3, t1.user_attrs
    listed = study.user_attrs.get("step1_checkpoint_undurable_trials") or []
    got = [(e.get("trial"), e.get("pending_records"), e.get("state")) for e in listed]
    assert got == [(0, 3, "COMPLETE"), (3, 2, "PRUNED")], (
        f"a zero-record trial is charged with another trial's records: {got}")


def test_q5b_per_trial_attribution(tmp_path, monkeypatch, capsys):
    mod = _load(_BAYES_PATH, "wob_q5b_attr")
    acc = {"forward_count": 0, "reverse_count": 0, "bidirectional": []}
    study, _, calls = _run_body(mod, tmp_path, acc, trials=4, fail=True,
                                monkeypatch=monkeypatch, plan=_Q5B_PLAN)
    assert calls == [0, 1, 2, 3]
    assert len(acc["bidirectional"]) == 5, "the D6 contract keeps every record in memory"
    _assert_attribution(study)
    # a fresh accumulator resumes and its own flush succeeds: it names [0, 3] only
    monkeypatch.undo()
    del acc
    capsys.readouterr()
    acc2 = {"forward_count": 0, "reverse_count": 0, "bidirectional": []}
    study, search, _ = _run_body(mod, tmp_path, acc2, resume=True, name=study.study_name,
                                 monkeypatch=monkeypatch, seed_base=5000)
    assert getattr(search, "_step1_undurable_trials_at_resume", None) == [0, 3]
    assert "trial(s) [0, 3]" in capsys.readouterr().err


def test_q5b_control_success_charges_nothing(tmp_path, monkeypatch):
    """Positive control for the mutants below: same plan, writes succeed."""
    mod = _load(_BAYES_PATH, "wob_q5b_ok")
    acc = {"forward_count": 0, "reverse_count": 0, "bidirectional": []}
    study, _, _ = _run_body(mod, tmp_path, acc, trials=4, monkeypatch=monkeypatch,
                            plan=_Q5B_PLAN)
    assert not study.user_attrs.get("step1_checkpoint_undurable_trials"), study.user_attrs
    assert all(t.user_attrs.get("step1_checkpoint_durable") is True
               for t in study.trials if t.state.name == "COMPLETE")


_Q5B_MUTANTS = {
    # R2 behaviour: the whole accumulator's pending count is charged to every trial
    "charge-whole-accumulator": (
        "        _own = max(0, _acc_pending - _charged)\n",
        "        _own = _acc_pending  # MUTANT\n"),
    # charges never accumulate across trials of this process
    "charged-always-zero": (
        "        _charged = sum(int(e.get(\"pending_records\") or 0) for e in _others\n",
        "        _charged = 0 * sum(int(e.get(\"pending_records\") or 0) for e in _others\n"),
}


@pytest.mark.parametrize("mutant", sorted(_Q5B_MUTANTS))
def test_q5b_mutants_red(tmp_path, monkeypatch, mutant):
    old, new = _Q5B_MUTANTS[mutant]
    src = _BAYES_PATH.read_text(encoding="utf-8")
    assert src.count(old) == 1, f"mutant anchor not found once: {mutant}"
    mpath = tmp_path / "mut" / "window_optimizer_bayesian.py"
    mpath.parent.mkdir()
    mpath.write_text(src.replace(old, new))
    root = tmp_path / "root"
    root.mkdir()
    mod = _load(mpath, f"wob_q5b_mut_{mutant}")
    acc = {"forward_count": 0, "reverse_count": 0, "bidirectional": []}
    study, _, _ = _run_body(mod, root, acc, trials=4, fail=True, monkeypatch=monkeypatch,
                            plan=_Q5B_PLAN)
    with pytest.raises(AssertionError, match="charged with another trial's records"):
        _assert_attribution(study)


def test_q5b_mutant_resume_claims_loss_reds(tmp_path, monkeypatch, capsys):
    """Strict mutant: the R2 resume wording (records 'never reached a checkpoint')
    must red the wording assertion in the process-death test."""
    old = ('f"trial(s) {_ckd_pending} with records that were PENDING (not yet in a "')
    src = _BAYES_PATH.read_text(encoding="utf-8")
    assert src.count(old) == 1
    mpath = tmp_path / "mut" / "window_optimizer_bayesian.py"
    mpath.parent.mkdir()
    mpath.write_text(src.replace(
        old, 'f"trial(s) {_ckd_pending} whose records never reached a checkpoint (MUTANT "'))
    monkeypatch.setattr(sys.modules[__name__], "_BAYES_PATH", mpath)
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(AssertionError, match="claims loss it cannot establish"):
        test_q5_resume_after_process_death_names_the_trial(root, monkeypatch, capsys)
