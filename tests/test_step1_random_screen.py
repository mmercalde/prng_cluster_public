#!/usr/bin/env python3
"""Step 1 random screen (--step1-sampler optuna_random_control): gates and mutants.

Run: taskset -c 6,7 nice -n 15 python3 -u tests/test_step1_random_screen.py   (VM 101, ~/venvs/torch, CPU)

Fixtures only. No GPU, no rig, no Step 1 run, no real draws. The sieve is a stub objective.
Scratch output under <worktree>/data/test_step1_random_screen/, removed at the end. G-DEFAULT-OBJ
keeps live studies in the child's working directory. Other studies in the worktree's own
optuna_studies/ are removed. Fixture: the screen suite's (tests/test_step1_screen.py make_fixture), 2,000
synthetic rows, split 1,600, confirmation block [1600, 2000).

The CLI gates run window_optimizer.py through a wrapper (_CLI_WRAPPER) that replaces
execution_set.resolve_execution_set - the first step after the argv refusals - with an exit 97.
An argv (or a mutant) that passes every refusal therefore stops on this box before any fleet
resolution, dataset verification or ssh.

Gates
  G-LABEL           a sampler record that does not describe the sampler object is refused, and
                    run_optimization refuses it before any study is created or loaded
  G-RANDOM-ARM      the random entrypoint: RandomSampler, seeded, labelled; every trial inside
                    the declared bounds and the hooked anchor domain; selection blocks end before
                    the reserved confirmation block; same seed = same trials, other seed differs;
                    same parameter space as the TPE route over the same bounds
  G-RANDOM-RESERVED under the random sampler, an anchor domain without the screen hook draws a
                    trial whose selection block reaches the reserved region and is refused
  G-PLAN-REFUSALS   the screen plan's own refusals (repeated date+session, confirmation block
                    before selection_end_max) - the plan is built before the sampler is swapped
  G-ORDER           optimize_window: validation before any run context or optimizer; the swap
                    is guarded by the setting, after the domain and plan, before optimize()
  G-HOP2            run_bayesian_optimization refusals before the dataset precheck; signature
  G-HOP3            optimize_window refusals under random (seed, not screen, resume_study,
                    strategy, n_parallel, resume_checkpoint, holdout guard); valid random and
                    default runs pass the refusals (stopped at the run context by a sentinel)
  G-CLI             CLI refusals under random (each refusal of the screen and Brief II, plus the
                    sampler's own)
  G-DEFAULT-OBJ     default TPE study and the bayesian screen study: trials, user-attr keys and
                    the sampler record identical to pristine HEAD's code
  G-DEFAULT-CLI     existing refusal argvs: same rc and error line as pristine HEAD's CLI
  G-DEFAULT-WIRING  the sampler kwargs travel only inside a non-default conditional; default
                    build returns the inner object itself
  Fix pass 1 (s90df, from attack s90dx):
  G-RECORD          the study's sampler record is checked against the request; a missing or
                    mismatched record is refused (no fallback label); hop 2 writes
                    optimal_config['step1_sampler'] only through that check; the sampler's own
                    config_file refusal (a backstop for direct callers) fires
  G-OW-RANDOM       optimize_window under random, run (with the stub) through the plan build,
                    the swap and the search to the results save: the entrypoint carries the
                    operator's seed, pruning and n_parallel; a study record with another seed,
                    another label or none is refused before the save; the plan-stage refusals
                    (repeated date+session, confirmation block before selection_end_max) fire
                    under random before any search
  G-DEFAULT-OW      the same stubbed optimize_window run, default sampler (plain and bayesian
                    screen): what reaches the search and the saved results are identical with
                    pristine HEAD's window_optimizer_integration_final.py, window_optimizer.py
                    and window_optimizer_bayesian.py
  G-ABBREV          every option abbreviation the f66b534 CLI accepted resolves to the same
                    option in the live CLI (the new options add no ambiguity)
  Fix pass 2 (s92f, from Beta X-RANDOM-SCREEN R1 Q1 and Q3), real study body, stub sieve:
  G-RESUME-ID       a fresh random study records its identity before its first trial; a default
                    TPE resume of it by name is refused before any trial (nothing appended);
                    automatic selection skips it; a legacy TPE study resumes by name and by
                    automatic selection; the default path writes no identity
  G-RESUME-ID-NP    the same rule on the n_parallel > 1 route's study pick, and its wiring
  G-DEFAULT-RESUME  default TPE fresh, named and automatic resume: trials, attributes, record
                    and every file in the run folder identical with pristine HEAD's code
                    (optimal_window_config.json byte for byte, wall-clock stamps masked)
  G-Q3-WRITES       under random, every provisional optimal_window_config.json write carries the
                    verified record and none says complete; complete only after the post-search
                    check; a failure after the study and an alternate --output (hop 2 run to its
                    final write) leave no file that says complete without the record
  Fix pass 3 (s92g, from attack s92x), extending the four gates above:
  G-RESUME-ID       + the random study is made with a trial_history_context (M13); a random study
                    is never resumed: same seed and another seed refused by name with zero sieve
                    calls, automatic random resume goes fresh; random never adopts a legacy study
  G-RESUME-ID-NP    + every pick leaves the store folder's files unchanged (names, sha256,
                    mtime): a missing named study creates no file (#1); two legacy studies: the
                    newest is picked; the route's own pick and create lines are EXECUTED (store
                    base mapped to the scratch folder) and a missing named study is created and
                    loadable by the workers, the same as under f66b534's lines
  G-DEFAULT-RESUME  + the real unseeded default entrypoint (BayesianOptimization), fresh and named
                    resume: attributes, sampler record and file shapes identical with f66b534
  G-Q3-WRITES       + hop 3 leaves the file in_progress (#9); complete only after hop 2's final
                    write, for the default and an alternate --output; a failure before that write
                    leaves it in_progress with its record; hop 2 refuses a standard-path file with
                    a missing or wrong record; a write before any trial completes carries the
                    record; the finalizer refuses the right seed with another label or class
  Fix pass 4 (s92h, attack s92x #3):
  G-RESUME-LOCK-NP  n_parallel > 1 pick and route over a random study held under an EXCLUSIVE
                    sqlite lock by a live holder, a legacy study beside it and a zero-byte
                    (damaged) store: automatic selection is refused naming the unreadable
                    store and reason, takes and opens no other study (owner 2026-12-29), and takes the
                    legacy study once they can be read or are gone; the named
                    locked study is refused before any worker starts (not treated as legacy);
                    no store file changes; each locked read waits no longer than before; the
                    holder keeps its lock and transaction, and no read leaves a lock behind
  Fix pass 5 (s92i, from Beta X-RANDOM-SCREEN R2, final round):
  G-CFG-ONCE        Finding 1: hop 2 run to its end with a partial write + OSError and with a
                    bare OSError injected at the finalize's write: with the default --output
                    the complete config is published once (no second write; the file is the
                    complete config with its record); with an alternate --output the failed
                    finalize leaves the earlier in_progress file valid JSON with its record and
                    no temp file; the atomic finalize keeps the file's permission bits
  G-FALLBACK-NAME   Q1: the n_parallel > 1 route's own lines, executed with a fixed clock equal
                    to a tagged (random) study's creation second and the next suffixed name
                    taken: the fallback creates a new study under a name that is no existing
                    store's; a worker trial goes to it; the tagged store is unchanged. With no
                    clash, the fallback and the fresh branch give exactly f66b534's name
  G-NAMED-PREFLIGHT Finding 2 (evidence limit, records base behaviour): optimize_window, default
                    sampler, a NAMED resume of a locked store and of a zero-byte store, on both
                    routes (n_parallel 1 and 2), live code and f66b534 side by side: the same
                    exception, raised in the earlier preflight before the new selector or any
                    search or worker; the store grows (zero-byte) or stays (locked) the same in
                    both; the lock holder keeps its lock
"""
import ast
import concurrent.futures as cf
import contextlib
import importlib.util
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# A mutant runner sets S90D_SCRATCH to its own folder to isolate it from other mutants.
SCRATCH = os.environ.get("S90D_SCRATCH") or os.path.join(ROOT, "data", "test_step1_random_screen")
sys.path.insert(0, ROOT)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# Pristine HEAD the default path is proved against: the commit this change was built on.
# Pinned by name (after landing, HEAD is the changed code). Override: TFM_IDENTITY_BASE.
PRE_CHANGE_BASE = "f66b5347b6f5dd9fe45c1a1e1db8619842265615"
RANDOM, DEFAULT = "optuna_random_control", "optuna_bayesian"
CREATED = []


def out(msg):
    os.write(1, (msg + "\n").encode())


class GateFail(AssertionError):
    pass


def check(cond, aid, detail=""):
    if not cond:
        raise GateFail(f"[{aid}] {detail}")


def hit():
    import builtins
    getattr(builtins, "_MUT_HIT", lambda: None)()


def base_commit():
    base = os.environ.get("TFM_IDENTITY_BASE") or PRE_CHANGE_BASE
    return subprocess.check_output(
        ["git", "-C", ROOT, "rev-parse", "--verify", f"{base}^{{commit}}"]).decode().strip()


_TS = None


def ts():
    """The screen suite's fixture helpers (make_fixture, plan_for, domain_with_hook, ...)."""
    global _TS
    if _TS is None:
        spec = importlib.util.spec_from_file_location(
            "_screen_suite", os.path.join(ROOT, "tests", "test_step1_screen.py"))
        _TS = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_TS)
    return _TS


def _snap():
    d = os.path.join(ROOT, "optuna_studies")
    return set(os.listdir(d)) if os.path.isdir(d) else set()


def _run_search(entry, bounds, trials, scorer, objective):
    time.sleep(1.1)                       # study names are window_opt_<int(time)>
    before = _snap()
    cwd = os.getcwd(); os.chdir(SCRATCH)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = entry.search(objective, bounds, trials, scorer,
                             trse_context_file=os.path.join(SCRATCH, "none.json"))
    finally:
        os.chdir(cwd)
        new = sorted(_snap() - before)
        CREATED.extend(new)
    return r, new


def _load(name):
    import optuna
    return optuna.load_study(study_name=name[:-3],
                             storage=f"sqlite:///{ROOT}/optuna_studies/{name}")


def _bounds():
    from window_optimizer import SearchBounds
    b = SearchBounds(); b.min_window_size, b.max_window_size = 6, 12
    b.session_options = ts().OPTS
    return b


def screen_cfg_file():
    p = os.path.join(SCRATCH, "screen_cfg.json")
    with open(p, "w") as f:
        json.dump(ts().cfg(), f)
    return p


# ---------------------------------------------------------------- gates -----------
def gate_label():
    import optuna
    import window_optimizer_bayesian as wob
    from window_optimizer import SearchBounds
    from utils.step1_sampler import check_sampler_label, Step1SamplerError
    tpe, rnd = optuna.samplers.TPESampler(seed=0), optuna.samplers.RandomSampler(seed=0)
    d = wob.describe_sampler
    hit()
    bad = [(tpe, d(tpe, strategy=RANDOM, seed=0), "LABEL-unit-class"),
           (rnd, d(rnd, strategy=DEFAULT, seed=0), "LABEL-unit-class"),
           (tpe, d(rnd, strategy="x", seed=0), "LABEL-unit-recorded"),
           (rnd, {"strategy": RANDOM, "sampler_seed": 0}, "LABEL-unit-missing")]
    for s, md, aid in bad:
        try:
            check_sampler_label(s, md)
            raise GateFail(f"[{aid}] {type(s).__name__} accepted with {md}")
        except Step1SamplerError:
            pass
    # fix s90df #6: the seed is compared, a subclass or a same-named class is refused, and the
    # random label refuses an unseeded sampler
    class RandomSampler(optuna.samplers.TPESampler):              # noqa: N801 - same name
        pass

    class SubRandom(optuna.samplers.RandomSampler):
        pass
    rnd6, unseeded = optuna.samplers.RandomSampler(seed=6), optuna.samplers.RandomSampler()
    fake, sub = RandomSampler(seed=0), SubRandom(seed=0)
    bad6 = [(rnd6, d(rnd6, strategy=RANDOM, seed=5), "LABEL-unit-seed"),
            (tpe, d(tpe, strategy=DEFAULT, seed=1), "LABEL-unit-seed"),
            (optuna.samplers.TPESampler(), d(tpe, strategy=DEFAULT, seed=0), "LABEL-unit-seed"),
            (unseeded, d(unseeded, strategy=RANDOM, seed=None), "LABEL-unit-unseeded"),
            (fake, d(fake, strategy=RANDOM, seed=0), "LABEL-unit-subclass"),
            (sub, dict(d(sub, strategy=RANDOM, seed=0), sampler_class="RandomSampler"),
             "LABEL-unit-subclass")]
    for s, md, aid in bad6:
        try:
            check_sampler_label(s, md)
            raise GateFail(f"[{aid}] {type(s).__module__}.{type(s).__name__} accepted with {md}")
        except Step1SamplerError:
            pass
    tpe_none = optuna.samplers.TPESampler(seed=None)
    for s, md in ((tpe, d(tpe, strategy=DEFAULT, seed=0)), (rnd, d(rnd, strategy=RANDOM, seed=0)),
                  (tpe_none, d(tpe_none, strategy=DEFAULT, seed=None)),
                  (rnd6, d(rnd6, strategy=RANDOM, seed=6)),
                  (rnd, {"strategy": "t"}), (rnd, d(rnd, strategy="d6_2_gate_control", seed=0))):
        check_sampler_label(s, md)        # every existing caller's shape passes
    # run_optimization: refused before any study is created or loaded
    calls = []
    real_c, real_l = wob.optuna.create_study, wob.optuna.load_study
    def _c(*a, **k):
        calls.append("create"); raise _Reached()

    def _l(*a, **k):
        calls.append("load"); raise _Reached()
    wob.optuna.create_study, wob.optuna.load_study = _c, _l
    before = _snap()
    try:
        for s, md in ((tpe, d(tpe, strategy=RANDOM, seed=0)), (rnd, d(rnd, strategy=DEFAULT, seed=0)),
                      (rnd6, d(rnd6, strategy=RANDOM, seed=5))):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    wob.OptunaBayesianSearch(n_startup_trials=1, seed=0).run_optimization(
                        lambda c, optuna_trial=None: None, SearchBounds(), 2, wob.ResultScorer(),
                        sampler=s, sampler_metadata=md, resume_study=True, study_name="")
                raise GateFail(f"[LABEL-run-opt] {md['strategy']} on {type(s).__name__} "
                               f"(seed {md['sampler_seed']}) ran")
            except Step1SamplerError:
                pass
            except Exception as e:                                  # noqa: BLE001
                raise GateFail(f"[LABEL-run-opt] {md['strategy']} on {type(s).__name__} went on "
                               f"to {calls}: {type(e).__name__}: {e}")
    finally:
        wob.optuna.create_study, wob.optuna.load_study = real_c, real_l
        new = sorted(_snap() - before); CREATED.extend(new)
    check(not calls and not new, "LABEL-run-opt-nostudy", f"calls {calls} new {new}")


def _arm(seed, plan, dom, sampler=RANDOM, trials=20):
    import window_optimizer_bayesian as wob
    from window_optimizer import ScreenScorer
    from utils.step1_sampler import build_sampler_entrypoint
    inner = wob.OptunaBayesianSearch(n_startup_trials=3, seed=None, enable_pruning=False,
                                     n_parallel=1)
    ent = build_sampler_entrypoint(sampler, seed, inner) if sampler == RANDOM else \
        wob.OptunaBayesianSearch(n_startup_trials=3, seed=seed)
    ent._window_anchor_domain = dom
    calls = []
    r, new = _run_search(ent, _bounds(), trials, ScreenScorer(plan),
                         ts()._stub_objective(calls, plan))
    return ent, r, new, calls


def gate_random_arm(fx):
    import window_optimizer_bayesian as wob
    from utils.step1_sampler import build_sampler_entrypoint
    # fix s90df #4: non-default inner values, so carried and hardcoded differ
    inner = wob.OptunaBayesianSearch(n_startup_trials=7, seed=None, enable_pruning=True,
                                     n_parallel=3)
    hit()
    e = build_sampler_entrypoint(RANDOM, 99, inner)
    check(e.enable_pruning is True and e.n_parallel == 3 and e.n_startup_trials == 7
          and e.seed == 99, "ARM-carried", str(vars(e)))     # class: ARM-entrypoint below
    check(type(e) is wob.OptunaRandomSearch, "ARM-entrypoint", type(e).__name__)
    plan = ts().plan_for(fx, "screen_hits")
    _, dom = ts().domain_with_hook(fx, plan)
    ent, r, new, calls = _arm(4242, plan, dom)
    check(type(ent) is wob.OptunaRandomSearch, "ARM-entrypoint", type(ent).__name__)
    check(ent.enable_pruning is False and ent.n_parallel == 1 and ent.seed == 4242,
          "ARM-carried", str(vars(ent)))
    s = r.get("sampler", {})
    check(r.get("strategy") == RANDOM and s.get("strategy") == RANDOM
          and s.get("sampler_class") == "RandomSampler" and s.get("sampler_seed") == 4242
          and s.get("n_startup_trials") is None, "ARM-record", json.dumps(s))
    check(len(new) == 1, "ARM-one-study", str(new))
    st = _load(new[0])
    done = [t for t in st.trials if t.state.name == "COMPLETE"]
    check(len(done) == 20, "ARM-all-complete", str(len(done)))
    lim = min([plan.selection_end_max] + [b0 for b0, _ in plan.confirmation_blocks])
    for t in done:
        ws, a = t.params["window_size"], t.params["offset"]
        sess = ts().OPTS[t.params["session_idx"]]
        blk = t.user_attrs["step1_screen"]["selection_block"]
        check(6 <= ws <= 12, "ARM-bounds-ws", str(t.params))
        check(0 <= a <= plan.anchor_max(ws, sess), "ARM-bounds-anchor", str(t.params))
        check(blk[1] <= lim, "ARM-reserved", f"{blk} vs {lim}")
    _, _, new2, calls2 = _arm(4242, plan, dom)
    _, _, new3, calls3 = _arm(4243, plan, dom)
    check([c[:3] for c in calls] == [c[:3] for c in calls2], "ARM-seed-repro", "")
    check([c[:3] for c in calls] != [c[:3] for c in calls3], "ARM-seed-differs", "")
    # the same declared space as the TPE route over the same bounds and domain
    _, rt, newt, _ = _arm(4242, plan, dom, sampler=DEFAULT)
    check(rt.get("strategy") == DEFAULT, "ARM-tpe-label", str(rt.get("strategy")))
    stt = _load(newt[0])

    def space(study):
        names, fixed, anchor = set(), {}, {}
        for t in study.trials:
            names.add(tuple(sorted(t.distributions)))
            for k, dist in t.distributions.items():
                if k == "offset":
                    anchor[(t.params["window_size"], t.params["session_idx"])] = repr(dist)
                else:
                    fixed.setdefault(k, set()).add(repr(dist))
        return names, fixed, anchor
    n1, f1, a1 = space(st)
    n2, f2, a2 = space(stt)
    common = set(a1) & set(a2)
    check(n1 == n2 and f1 == f2 and all(a1[k] == a2[k] for k in common), "ARM-same-space",
          f"{n1} {n2} {f1} {f2}")


def gate_random_reserved(fx):
    from utils.step1_screen import Step1ScreenError
    plan = ts().plan_for(fx, "screen_hits")
    unhooked, _ = ts().domain_with_hook(fx, plan)
    try:
        _arm(7, plan, unhooked, trials=40)
        raise GateFail("[RES-refused] 40 random trials over an unhooked domain all accepted")
    except Step1ScreenError as e:
        check("selection block" in str(e), "RES-refused", str(e))


def gate_plan_refusals(fx):
    from utils.step1_screen import Step1ScreenError
    try:
        ts().plan_for(fx, confirmation_blocks=[[1500, 2000]])
        raise GateFail("[PLAN-conf] confirmation block before selection_end_max accepted")
    except Step1ScreenError as e:
        check("starts before selection_end_max" in str(e), "PLAN-conf", str(e))
    ds = json.load(open(fx))
    ds[251] = dict(ds[250])
    bad = os.path.join(SCRATCH, "fixture_repeated.json")
    with open(bad, "w") as f:
        json.dump(ds, f)
    try:
        ts().plan_for(bad)
        raise GateFail("[PLAN-dup] repeated (date, session) accepted")
    except Step1ScreenError as e:
        check("repeated (date, session)" in str(e), "PLAN-dup", str(e))


def _ow_tree():
    import window_optimizer_integration_final as wif
    src = getattr(wif, "__mutated_source__", None)
    if src is not None:
        hit()
    else:
        src = open(os.path.join(ROOT, "window_optimizer_integration_final.py")).read()
    tree = ast.parse(src)
    return [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
            and n.name == "optimize_window" and n.args.args and len(n.args.args) > 2][0]


def _call_lines(fn, name):
    return [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call)
            and (getattr(n.func, "id", None) == name or getattr(n.func, "attr", None) == name)]


def gate_order():
    fn = _ow_tree()
    v = _call_lines(fn, "_s1s_validate")
    b = _call_lines(fn, "_s1s_build")
    check(len(v) == 1 and len(b) == 1, "ORDER-one", f"validate {v} build {b}")
    for later in ("_prepare_checkpoint_run_context", "WindowOptimizer", "_s1o_build",
                  "_wad_resolve"):
        ls = _call_lines(fn, later)
        check(ls and v[0] < min(ls), "ORDER-validate-first", f"{later} {ls} vs {v}")
    for earlier in ("_s1o_build", "_wad_resolve", "_s1o_load"):
        ls = _call_lines(fn, earlier)
        check(ls and max(ls) < b[0], "ORDER-swap-after", f"{earlier} {ls} vs {b}")
    opt = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call)
           and getattr(n.func, "attr", None) == "optimize"
           and getattr(n.func.value, "id", None) == "optimizer"]
    check(opt and b[0] < min(opt), "ORDER-swap-before-optimize", f"{opt} vs {b}")
    guard = [st for st in fn.body if isinstance(st, ast.If)
             and any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_s1s_build"
                     for n in ast.walk(st))]
    check(len(guard) == 1 and ast.unparse(guard[0].test) == "_s1_sampler != 'optuna_bayesian'",
          "ORDER-guard", ast.unparse(guard[0].test) if guard else "no top-level guard")
    check(any(isinstance(n, ast.Raise) for n in ast.walk(guard[0].body[0]))
          and "_s1_screen_plan is None" in ast.unparse(guard[0].body[0]), "ORDER-plan-required",
          ast.unparse(guard[0].body[0])[:200])


class _Reached(Exception):
    pass


def gate_hop2(fx):
    import window_optimizer as wo
    from utils.step1_sampler import Step1SamplerError
    sig = inspect.signature(wo.run_bayesian_optimization)
    for name, default in (("step1_sampler", DEFAULT), ("step1_sampler_seed", None)):
        p = sig.parameters.get(name)
        check(p is not None and p.default == default and p.kind == p.KEYWORD_ONLY,
              "HOP2-sig", f"{name} {p}")
    real = wo._step1_dataset_precheck

    def stop(*a, **k):
        raise _Reached()
    wo._step1_dataset_precheck = stop
    cfgp = screen_cfg_file()
    screen = dict(derived_anchor_domain=True, anchor_holdout_guard=True,
                  step1_objective="screen_hits", screen_config=cfgp)
    base = dict(lottery_file=fx, trials=2, output_config=os.path.join(SCRATCH, "o.json"),
                seed_count=1000, use_range_miner=True)
    cases = [
        ("HOP2-seed", dict(screen, step1_sampler=RANDOM), "non-negative integer seed"),
        ("HOP2-seed", dict(screen, step1_sampler=RANDOM, step1_sampler_seed=True),
         "non-negative integer seed"),
        ("HOP2-seed-negative", dict(screen, step1_sampler=RANDOM, step1_sampler_seed=-1),
         "non-negative integer seed (got -1)"),
        ("HOP2-seed-max", dict(screen, step1_sampler=RANDOM, step1_sampler_seed=2 ** 32),
         "is above 4294967295"),
        ("HOP2-default-seed", dict(screen, step1_sampler_seed=3), "read only with"),
        ("HOP2-not-screen", dict(step1_sampler=RANDOM, step1_sampler_seed=3), "cheap-screen"),
        ("HOP2-resume", dict(screen, step1_sampler=RANDOM, step1_sampler_seed=3,
                             resume_study=True), "--resume-study"),
        ("HOP2-search-id", dict(screen, step1_sampler=RANDOM, step1_sampler_seed=3,
                                step1_search_id="s1"), "--step1-search-id"),
        ("HOP2-strategy", dict(screen, step1_sampler=RANDOM, step1_sampler_seed=3,
                               strategy_name="random"), "--strategy random"),
        ("HOP2-name", dict(screen, step1_sampler="optuna_tpe"), "is not one of"),
    ]
    try:
        for aid, kw, msg in cases:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    wo.run_bayesian_optimization(**base, **kw)
                raise GateFail(f"[{aid}] accepted")
            except Step1SamplerError as e:
                check(msg in str(e), aid, str(e))
            except _Reached:
                raise GateFail(f"[{aid}] passed the refusals and reached the dataset precheck")
            except Exception as e:                                  # noqa: BLE001
                raise GateFail(f"[{aid}] not refused by the validator: {type(e).__name__}: {e}")
        for kw in (dict(screen, step1_sampler=RANDOM, step1_sampler_seed=3),
                   dict(screen, step1_sampler=RANDOM, step1_sampler_seed=2 ** 32 - 1), screen, {}):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    wo.run_bayesian_optimization(**base, **kw)
                raise GateFail("[HOP2-valid-reaches] returned")
            except _Reached:
                pass
    finally:
        wo._step1_dataset_precheck = real


def _ow():
    import window_optimizer_integration_final as wif
    with contextlib.redirect_stdout(io.StringIO()):
        wif.add_window_optimizer_to_coordinator()
    from coordinator import MultiGPUCoordinator
    return wif, MultiGPUCoordinator.optimize_window


def gate_hop3(fx):
    from utils.step1_sampler import Step1SamplerError
    from utils.step1_screen import Step1ScreenError
    from utils.window_anchor_domain import WindowAnchorDomainError
    wif, ow = _ow()
    real = wif._prepare_checkpoint_run_context

    def stop(*a, **k):
        raise _Reached()
    wif._prepare_checkpoint_run_context = stop
    cfgp = screen_cfg_file()
    good = dict(dataset_path=fx, seed_start=0, seed_count=1000, max_iterations=4,
                derived_anchor_domain=True, anchor_holdout_guard=True,
                step1_objective="screen_hits", screen_config=cfgp,
                step1_sampler=RANDOM, step1_sampler_seed=11)
    nos = {k: v for k, v in good.items() if k not in ("step1_objective", "screen_config")}
    cases = [
        ("HOP3-seed", dict(good, step1_sampler_seed=None), Step1SamplerError, "integer seed"),
        ("HOP3-seed-max", dict(good, step1_sampler_seed=2 ** 32), Step1SamplerError,
         "is above 4294967295"),
        ("HOP3-not-screen", nos, Step1SamplerError, "cheap-screen"),
        ("HOP3-resume", dict(good, resume_study=True, study_name="window_opt_1"),
         Step1SamplerError, "--resume-study"),
        ("HOP3-strategy", dict(good, strategy_name="grid"), WindowAnchorDomainError,
         "strategy 'grid'"),
        ("HOP3-n-parallel", dict(good, n_parallel=2), WindowAnchorDomainError, "n_parallel=2"),
        ("HOP3-resume-checkpoint", dict(good, resume_checkpoint="abc"), WindowAnchorDomainError,
         "resume_checkpoint"),
        ("HOP3-guard", dict(good, anchor_holdout_guard=False), Step1ScreenError,
         "anchor_holdout_guard"),
    ]
    try:
        for aid, kw, exc, msg in cases:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    ow(types.SimpleNamespace(use_range_miner=True), **kw)
                raise GateFail(f"[{aid}] accepted")
            except _Reached:
                raise GateFail(f"[{aid}] passed every refusal")
            except exc as e:
                check(msg in str(e), aid, f"{type(e).__name__}: {e}")
        for aid, kw in (("HOP3-valid-random", good),
                        ("HOP3-valid-default", {k: v for k, v in good.items()
                                                if not k.startswith("step1_sampler")})):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    ow(types.SimpleNamespace(use_range_miner=True), **kw)
                raise GateFail(f"[{aid}] returned")
            except _Reached:
                pass
            except Exception as e:                                  # noqa: BLE001
                raise GateFail(f"[{aid}] refused: {type(e).__name__}: {e}")
    finally:
        wif._prepare_checkpoint_run_context = real


SCREEN_ARGV = ["--use-range-miner", "--derived-anchor-domain", "--anchor-holdout-guard",
               "--step1-objective", "screen_hits", "--screen-config", "x.json",
               "--strategy", "bayesian"]
RAND_ARGV = ["--optuna-sampler", RANDOM, "--optuna-sampler-seed", "5"]


STOP_RC, STOP_MARK = 97, "S90D-STOPPED-AFTER-REFUSALS"
_CLI_WRAPPER = r'''
import os, runpy, sys
wo = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(wo)))
sys.path.insert(1, os.environ["S90D_ROOT"])
import execution_set
def _stop(*a, **k):
    sys.stderr.write("S90D-STOPPED-AFTER-REFUSALS\n"); sys.stderr.flush()
    os._exit(97)
execution_set.resolve_execution_set = _stop
sys.argv = [wo] + sys.argv[2:]
runpy.run_path(wo, run_name="__main__")
'''


def _cli(wo_path, argv):
    env = dict(os.environ, PYTHONPATH=ROOT, CUDA_VISIBLE_DEVICES="", S90D_ROOT=ROOT)
    wrapper = os.path.join(SCRATCH, "cli_wrapper.py")
    if not os.path.exists(wrapper):
        import threading
        tmp = f"{wrapper}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w") as f:
            f.write(_CLI_WRAPPER)
        os.replace(tmp, wrapper)
    p = subprocess.run([sys.executable, "-u", wrapper, wo_path] + argv
                       + ["--lottery-file", "nope.json"],
                       capture_output=True, text=True, timeout=300, cwd=SCRATCH, env=env)
    lines = [l for l in p.stderr.splitlines() if l.strip()]
    return p.returncode, (lines[-1] if lines else "")


def gate_cli():
    wo_path = os.environ.get("S90D_WO") or os.path.join(ROOT, "window_optimizer.py")
    s = SCREEN_ARGV
    no = lambda flag, argv: [a for i, a in enumerate(argv)            # noqa: E731
                             if a != flag and not (i and argv[i - 1] == flag and flag in
                                                   ("--step1-objective", "--screen-config"))]
    cases = [
        ("CLI-not-screen", ["--use-range-miner", "--strategy", "bayesian"] + RAND_ARGV,
         "--optuna-sampler optuna_random_control is refused with: it is wired only through"),
        ("CLI-guard", no("--anchor-holdout-guard", s) + RAND_ARGV,
         "needs --derived-anchor-domain and --anchor-holdout-guard"),
        ("CLI-needs-config", no("--screen-config", s) + RAND_ARGV, "needs --screen-config"),
        ("CLI-n-parallel", s + RAND_ARGV + ["--n-parallel", "2"],
         "--derived-anchor-domain is refused with: --n-parallel 2"),
        ("CLI-resume-checkpoint", s + RAND_ARGV + ["--resume-checkpoint", "abc"],
         "--derived-anchor-domain is refused with: --resume-checkpoint"),
        ("CLI-config-file", s + RAND_ARGV + ["--config-file", "c.json"],
         "--derived-anchor-domain is refused with: --config-file"),
        ("CLI-route", no("--use-range-miner", s) + RAND_ARGV,
         "a route other than --use-range-miner"),
        ("CLI-strategy", [a if a != "bayesian" else "random" for a in s] + RAND_ARGV,
         "WINDOW_OPTIMIZER_STRATEGY_UNSUPPORTED"),
        ("CLI-seed", s + ["--optuna-sampler", RANDOM], "non-negative integer seed"),
        ("CLI-seed-negative", s + ["--optuna-sampler", RANDOM, "--optuna-sampler-seed", "-1"],
         "non-negative integer seed (got -1)"),
        ("CLI-seed-max", s + ["--optuna-sampler", RANDOM, "--optuna-sampler-seed", "4294967296"],
         "seed 4294967296 is above 4294967295"),
        ("CLI-default-seed", s + ["--optuna-sampler-seed", "5"], "read only with"),
        ("CLI-resume-study", s + RAND_ARGV + ["--resume-study"],
         "--optuna-sampler optuna_random_control is refused with: --resume-study"),
        ("CLI-search-id", s + RAND_ARGV + ["--step1-search-id", "s1"],
         "--optuna-sampler optuna_random_control is refused with: --step1-search-id"),
    ]
    # positive controls: a valid random screen argv and a valid bayesian screen argv pass every
    # refusal and reach the stub (rc 97), so the refusals do not over-refuse
    valid = [("CLI-valid-random", s + RAND_ARGV), ("CLI-valid-default", s),
             ("CLI-valid-seed-max", s + ["--optuna-sampler", RANDOM,
                                         "--optuna-sampler-seed", "4294967295"])]
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(lambda c: _cli(wo_path, c[1]), cases + valid))
    for (aid, _, msg), (rc, last) in zip(cases, res):
        check(rc == 2 and msg in last, aid, f"rc={rc} {last[-300:]}")
    for (aid, _), (rc, last) in zip(valid, res[len(cases):]):
        check(rc == STOP_RC and STOP_MARK in last, aid, f"rc={rc} {last[-300:]}")


_DEFAULT_OBJ_CHILD = r'''
import contextlib, io, json, os, sys, importlib.util
root, scratch, fx, src, arm = sys.argv[1:6]
if src != "LIVE":
    sys.path.insert(0, src)
sys.path.insert(1, root)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.chdir(scratch)
import window_optimizer_bayesian as wob
storage_base = os.path.dirname(os.path.abspath(wob.__file__))
if arm == "live":
    storage_base = scratch
    wob._OPTUNA_STORAGE_BASE = storage_base
    os.makedirs(os.path.join(storage_base, "optuna_studies"), exist_ok=True)
from window_optimizer import SearchBounds, ScreenScorer
spec = importlib.util.spec_from_file_location("_ss", os.path.join(root, "tests", "test_step1_screen.py"))
ts = importlib.util.module_from_spec(spec); spec.loader.exec_module(ts)
outd = {"file": wob.__file__}
def run(screen):
    b = SearchBounds(); b.min_window_size, b.max_window_size = 6, 50
    s = wob.OptunaBayesianSearch(n_startup_trials=3, seed=11)
    seen = []
    if screen:
        plan = ts.plan_for(fx, "screen_hits")
        _, dom = ts.domain_with_hook(fx, plan)
        b.max_window_size = 12; b.session_options = ts.OPTS
        s._window_anchor_domain = dom
        calls = []
        f0 = ts._stub_objective(calls, plan)
        def f(config, optuna_trial=None):
            seen.append([config.window_size, config.offset, list(config.sessions)])
            return f0(config, optuna_trial)
        scorer = ScreenScorer(plan)
    else:
        def f(config, optuna_trial=None):
            seen.append([config.window_size, config.offset, list(config.sessions)])
            return wob.OptimizationResult(config=config, forward_count=1, reverse_count=1,
                                          bidirectional_count=(config.offset % 7) + 1)
        scorer = wob.ResultScorer()
    with contextlib.redirect_stdout(io.StringIO()):
        r = s.search(f, b, 8, scorer, trse_context_file=os.path.join(scratch, "none.json"))
    import optuna
    st = optuna.load_study(study_name=r["optuna_study"]["study_name"],
                           storage=f"sqlite:///{storage_base}/optuna_studies/{r['optuna_study']['study_name']}.db")
    return {"seen": seen, "strategy": r["strategy"], "sampler": r["sampler"],
            "best": r["best_score"], "attrs": [sorted(t.user_attrs) for t in st.trials],
            "study": r["optuna_study"]["study_name"] + ".db"}
outd["default"] = run(False)
import time; time.sleep(1.1)
outd["screen"] = run(True)
os.write(1, ("RESULT " + json.dumps(outd) + "\n").encode())
'''


def gate_default_obj(fx):
    hs = os.path.join(SCRATCH, "head_src")
    os.makedirs(os.path.join(hs, "optuna_studies"), exist_ok=True)
    for rel in ("window_optimizer.py", "window_optimizer_bayesian.py"):
        src = subprocess.check_output(["git", "-C", ROOT, "show", f"{base_commit()}:{rel}"]).decode()
        open(os.path.join(hs, rel), "w").write(src)
        live = open(os.path.join(ROOT, rel)).read()
        check(src != live or os.environ.get("TFM_IDENTITY_BASE"), "DEF-nonvacuous",
              f"{rel}: base equals the live file, so identity would prove nothing")
    child = os.path.join(SCRATCH, "default_obj_child.py")
    open(child, "w").write(_DEFAULT_OBJ_CHILD)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    mut = os.environ.get("S90D_MUT_BAYES")          # mutant child: live side uses the mutated file
    live_src = mut if mut else "LIVE"

    def run(src, arm):
        # Both studies write optimal_window_config.tmp relative to the child's cwd.
        with tempfile.TemporaryDirectory(prefix="default_obj_", dir=SCRATCH) as wd:
            p = subprocess.run([sys.executable, "-u", child, ROOT, wd, fx, src, arm],
                               capture_output=True, text=True, timeout=600, env=env)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        check(p.returncode == 0 and line, "DEF-ran", f"{src}: {p.stderr[-800:]}")
        return json.loads(line[-1][7:])
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        head, live = ex.map(run, (hs, live_src), ("head", "live"))
    check(head["file"].startswith(hs) and not live["file"].startswith(hs), "DEF-which-code",
          f"{head['file']} {live['file']}")
    for part in ("default", "screen"):
        h, l = head[part], live[part]
        hs_dir = os.path.join(hs, "optuna_studies")
        check(h["seen"] == l["seen"], "DEF-obj-identical", f"{part}: head={h['seen']} live={l['seen']}")
        check(h["attrs"] == l["attrs"], "DEF-attrs-identical", part)
        hs_, ls_ = dict(h["sampler"]), dict(l["sampler"])
        check(hs_ == ls_ and h["strategy"] == l["strategy"] == DEFAULT and h["best"] == l["best"],
              "DEF-record-identical", f"{part}: {hs_} {ls_}")
        check(os.path.exists(os.path.join(hs_dir, h["study"])), "DEF-head-study", h["study"])


def gate_default_cli():
    hs = os.path.join(SCRATCH, "head_cli")
    os.makedirs(hs, exist_ok=True)
    for rel in ("window_optimizer.py", "window_optimizer_bayesian.py"):
        open(os.path.join(hs, rel), "w").write(subprocess.check_output(
            ["git", "-C", ROOT, "show", f"{base_commit()}:{rel}"]).decode())
    live = os.environ.get("S90D_WO") or os.path.join(ROOT, "window_optimizer.py")
    argvs = [
        ["--step1-objective", "screen_hits", "--use-range-miner"],
        ["--step1-objective", "screen_rank", "--use-range-miner", "--derived-anchor-domain",
         "--anchor-holdout-guard", "--strategy", "bayesian"],
        ["--screen-config", "x.json", "--use-range-miner"],
        SCREEN_ARGV + ["--n-parallel", "2"],
        [a if a != "bayesian" else "random" for a in SCREEN_ARGV],
        ["--anchor-holdout-guard", "--use-range-miner"],
    ]
    jobs = [(p, a) for a in argvs for p in (os.path.join(hs, "window_optimizer.py"), live)]
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(lambda j: _cli(*j), jobs))
    for i, a in enumerate(argvs):
        h, l = res[2 * i], res[2 * i + 1]
        check(h[0] == 2 and h == l, "DEF-cli-identical", f"{a}: head={h} live={l}")
    # the valid bayesian screen argv: both reach the stub after every refusal
    h, l = _cli(os.path.join(hs, "window_optimizer.py"), SCREEN_ARGV), _cli(live, SCREEN_ARGV)
    check(h == l and h[0] == STOP_RC, "DEF-cli-valid-identical", f"head={h} live={l}")


def gate_default_wiring():
    import window_optimizer as wo
    import window_optimizer_bayesian as wob
    from utils.step1_sampler import build_sampler_entrypoint
    inner = wob.OptunaBayesianSearch(n_startup_trials=3)
    check(build_sampler_entrypoint(DEFAULT, None, inner) is inner, "WIRE-default-identity", "")
    for path, callee in (("window_optimizer.py", "run_bayesian_optimization"),
                         ("window_optimizer.py", "optimize_window")):
        tree = ast.parse(open(os.path.join(ROOT, path)).read())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and (getattr(n.func, "id", "") == callee or getattr(n.func, "attr", "") == callee)]
        carrying = [c for c in calls if "step1_sampler" in ast.unparse(c)]
        check(carrying, "WIRE-carried", f"{callee}: no call carries step1_sampler")
        for c in carrying:
            check(all(k.arg not in ("step1_sampler", "step1_sampler_seed") for k in c.keywords),
                  "WIRE-only-conditional", f"{callee}: direct kwarg")
            star = [k for k in c.keywords if k.arg is None and "step1_sampler" in ast.unparse(k.value)]
            check(len(star) == 1 and isinstance(star[0].value, ast.IfExp)
                  and "optuna_bayesian" in ast.unparse(star[0].value.test)
                  and ast.unparse(star[0].value.orelse) == "{}", "WIRE-only-conditional",
                  ast.unparse(star[0].value) if star else "none")
    src = open(os.path.join(ROOT, "window_optimizer.py")).read()
    check("optimal_config['step1_sampler']" in src and
          "    if step1_sampler != 'optuna_bayesian':\n        optimal_config['step1_sampler']" in src,
          "WIRE-record-only-when-on", "")
    m = json.load(open(os.path.join(ROOT, "agent_manifests", "window_optimizer.json")))
    check("step1_sampler" not in json.dumps(m), "WIRE-manifest-untouched",
          "the manifest is hand-landed")
    check(wo.STRATEGY_CLASSES["random"] is wo.RandomSearch, "WIRE-strategies-untouched", "")


# ---------------------------------------------------------------- fix pass 1 (s90df) -----
def gate_record():
    """#5 and #8: the record check and its hop 2 wiring; the config_file backstop."""
    from utils.step1_sampler import sampler_run_record, step1_sampler_refusals, Step1SamplerError
    good = {"strategy": RANDOM, "sampler_seed": 5, "sampler_class": "RandomSampler"}
    hit()
    check(sampler_run_record({"sampler": good}, RANDOM, 5) == good, "RECORD-ok", "")
    for res, aid in (({}, "RECORD-missing"), ({"sampler": None}, "RECORD-missing"),
                     ({"sampler": {}}, "RECORD-missing"),
                     ({"sampler": dict(good, sampler_seed=6)}, "RECORD-seed"),
                     ({"sampler": dict(good, strategy=DEFAULT)}, "RECORD-label")):
        try:
            r = sampler_run_record(res, RANDOM, 5)
            raise GateFail(f"[{aid}] {res} accepted as {r}")
        except Step1SamplerError:
            pass
    import window_optimizer as wo
    src = getattr(wo, "__mutated_source__", None)
    if src is not None:
        hit()
    else:
        src = open(os.path.join(ROOT, "window_optimizer.py")).read()
    fn = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef)
          and n.name == "run_bayesian_optimization"][0]
    asg = [n for n in ast.walk(fn) if isinstance(n, ast.Assign)
           and any(ast.unparse(t) == "optimal_config['step1_sampler']" for t in n.targets)]
    check(len(asg) == 1 and isinstance(asg[0].value, ast.Call)
          and ast.unparse(asg[0].value.func) == "_s1s_run_record"
          and [ast.unparse(a) for a in asg[0].value.args]
          == ["results", "step1_sampler", "step1_sampler_seed"], "RECORD-hop2",
          ast.unparse(asg[0].value) if asg else "no assignment")
    check("sampler_run_record as _s1s_run_record" in ast.unparse(fn), "RECORD-hop2",
          "_s1s_run_record is not utils.step1_sampler.sampler_run_record")
    why = step1_sampler_refusals(RANDOM, step1_objective="screen_hits", strategy_name="bayesian",
                                 config_file="c.json")
    check(any("--config-file" in w for w in why), "RECORD-config-file-backstop", str(why))
    check(step1_sampler_refusals(RANDOM, step1_objective="screen_hits",
                                 strategy_name="bayesian") == [], "RECORD-no-overrefuse", "")


def _jsafe(x):
    return json.loads(json.dumps(x, sort_keys=True, default=lambda o: type(o).__name__))


def _stub_ctx_components(k):
    """[s129b, attack s128b RISK 2] The run-context fields optimize_window reads to
    build the study identity (dataset sha256, PRNG, seed range); the real D6.2
    RunContext always carries them (utils/checkpoint_d6_2.run_context_components)."""
    import hashlib
    s0 = int(k.get("seed_start", 0))
    ds = k.get("dataset_path")
    sha = (hashlib.sha256(open(ds, "rb").read()).hexdigest()
           if ds and os.path.isfile(ds) else None)       # the real context hashes the file
    return {"dataset": {"sha256": sha},
            "prng_base": k.get("prng_base"), "seed_start": s0,
            "seed_end": s0 + int(k.get("seed_count", 0))}


def _ow_capture(kw, record=None, cwd=None):
    """optimize_window with the test stub, from argument checks through the run context
    (stubbed), the Brief II domain, the screen plan, the sampler swap and the search
    (stubbed: WindowOptimizer.optimize returns a fixed results dict carrying the sampler record
    of the entrypoint it was handed, or `record(rec)`), to the results save (stubbed: the
    saved dict is captured and _Reached raised). No sieve, no fleet, no file written.
    Returns (capture, exception)."""
    import window_optimizer as wo
    wif, ow = _ow()
    cap = {"optimize": None, "saved": None}

    def ctx(*a, **k):
        return types.SimpleNamespace(run_id="s90df-stub-run", sequence=0,
                                     components=_stub_ctx_components(k)), 0

    def optimize(self_o, strategy, bounds, max_iterations=50, scorer=None, **k):
        e = getattr(strategy, "optuna_search", None)
        dom = getattr(strategy, "_window_anchor_domain", None)
        cap["optimize"] = _jsafe({
            "strategy": type(strategy).__name__,
            "entry": None if e is None else type(e).__name__,
            "entry_vars": None if e is None else {
                a: v for a, v in sorted(vars(e).items())
                if isinstance(v, (int, float, str, bool, type(None)))},
            "domain": None if dom is None else dom.run_record(),
            "hooked": None if dom is None else dom.anchor_max_hook is not None,
            "scorer": type(scorer).__name__,
            "max_iterations": max_iterations,
            "bounds": [bounds.min_window_size, bounds.max_window_size],
            "kw": k,
            "strategy_attrs": sorted(vars(strategy)),
        })
        rec = {"strategy": RANDOM if type(e).__name__ == "OptunaRandomSearch" else DEFAULT,
               "sampler_class": ("RandomSampler" if type(e).__name__ == "OptunaRandomSearch"
                                 else "TPESampler"),
               "sampler_seed": getattr(e, "seed", None)}
        if record is not None:
            rec = record(rec)
        res = {"best_config": {"window_size": 8, "offset": 3, "sessions": ["midday"],
                               "skip_min": 0, "skip_max": 16},
               "best_score": 1.0, "best_result": {"bidirectional_count": 1},
               "strategy": DEFAULT if rec is None else rec["strategy"]}
        if rec is not None:
            res["sampler"] = rec
        return res

    def save(self_o, results, path):
        cap["saved"] = _jsafe(results)
        raise _Reached()
    patches = [(wif, "_prepare_checkpoint_run_context", ctx),
               (wif, "_install_flush_run_context", lambda c: None),
               (wo.WindowOptimizer, "optimize", optimize),
               (wo.WindowOptimizer, "save_results", save),
               (wo.SearchBounds, "from_config", classmethod(lambda cls, *a, **k: _bounds()))]
    saved = [(o, n, o.__dict__[n]) for o, n, _ in patches]
    for o, n, v in patches:
        setattr(o, n, v)
    exc = None
    # [s92f] run in a scratch folder: under random, hop 3 now finalizes the relative
    # optimal_window_config.json after its record check, and a tree's own file is never touched
    _cwd = os.getcwd()
    _wd = cwd or os.path.join(SCRATCH, "ow_capture_wd")    # cwd: fix pass 5 (G-NAMED-PREFLIGHT)
    os.makedirs(_wd, exist_ok=True)
    os.chdir(_wd)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ow(types.SimpleNamespace(use_range_miner=True), **kw)
    except Exception as e:                                          # noqa: BLE001
        exc = e
    finally:
        os.chdir(_cwd)
        for o, n, v in saved:
            setattr(o, n, v)
    return cap, exc


def _ow_good(fx, cfgp, **over):
    kw = dict(dataset_path=fx, seed_start=0, seed_count=1000, max_iterations=4,
              derived_anchor_domain=True, anchor_holdout_guard=True,
              step1_objective="screen_hits", screen_config=cfgp, enable_pruning=True,
              step1_sampler=RANDOM, step1_sampler_seed=11)
    kw.update(over)
    return kw


def gate_ow_random(fx):
    """#2, #3, #9: optimize_window under random, run through the plan build to the save."""
    from utils.step1_sampler import Step1SamplerError
    from utils.step1_screen import Step1ScreenError
    cfgp = screen_cfg_file()
    cap, exc = _ow_capture(_ow_good(fx, cfgp))
    o = cap["optimize"]
    check(o is not None, "OW-reaches-search", f"{type(exc).__name__}: {exc}")
    check(o["entry"] == "OptunaRandomSearch", "OW-entrypoint", str(o["entry"]))
    check(o["entry_vars"].get("seed") == 11, "OW-seed", str(o["entry_vars"]))
    check(o["entry_vars"].get("enable_pruning") is True and o["entry_vars"].get("n_parallel") == 1,
          "OW-carried", str(o["entry_vars"]))
    check(o["hooked"] is True and o["scorer"] == "ScreenScorer", "OW-plan-built", str(o))
    check(isinstance(exc, _Reached) and cap["saved"] is not None, "OW-reaches-save",
          f"{type(exc).__name__}: {exc}")
    sv = cap["saved"]
    check(sv.get("sampler", {}).get("strategy") == RANDOM
          and sv["sampler"].get("sampler_seed") == 11 and "step1_screen" in sv, "OW-saved",
          json.dumps(sv)[:400])
    # the study recorded another seed, another label, or no record at all: refused before save
    for why, fn in (("seed 12", lambda r: dict(r, sampler_seed=12)),
                    ("default label", lambda r: dict(r, strategy=DEFAULT)),
                    ("no record", lambda r: None)):
        cap, exc = _ow_capture(_ow_good(fx, cfgp), fn)
        check(cap["optimize"] is not None and cap["saved"] is None
              and isinstance(exc, Step1SamplerError), "OW-post-check",
              f"{why}: saved={cap['saved'] is not None} exc={type(exc).__name__}: {exc}")
    # plan-stage refusals under random fire before any search
    ds = json.load(open(fx))
    ds[251] = dict(ds[250])
    bad = os.path.join(SCRATCH, "fixture_repeated_ow.json")
    with open(bad, "w") as f:
        json.dump(ds, f)
    cap, exc = _ow_capture(_ow_good(fx, cfgp, dataset_path=bad))
    check(cap["optimize"] is None and isinstance(exc, Step1ScreenError)
          and "repeated (date, session)" in str(exc), "OW-plan-dup",
          f"optimize={cap['optimize'] is not None} {type(exc).__name__}: {exc}")
    cb = os.path.join(SCRATCH, "screen_cfg_conf_early.json")
    with open(cb, "w") as f:
        json.dump(ts().cfg(confirmation_blocks=[[1500, 2000]]), f)
    cap, exc = _ow_capture(_ow_good(fx, cb))
    check(cap["optimize"] is None and isinstance(exc, Step1ScreenError)
          and "starts before selection_end_max" in str(exc), "OW-plan-conf",
          f"optimize={cap['optimize'] is not None} {type(exc).__name__}: {exc}")


_DEFAULT_OW_CHILD = r"""
import importlib.util, json, os, sys
root, scratch, fx, src, cfgp = sys.argv[1:6]
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["S90D_SCRATCH"] = scratch
spec = importlib.util.spec_from_file_location(
    "_s90d_t", os.path.join(root, "tests", "test_step1_random_screen.py"))
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
t._discovery_boundary_fixture(fx)     # [s95e] in-process SETTINGS_PATH; no environment seam
if src != "LIVE":
    sys.path.insert(0, src)
import window_optimizer, window_optimizer_bayesian, window_optimizer_integration_final
outd = {"files": [m.__file__ for m in (window_optimizer, window_optimizer_bayesian,
                                       window_optimizer_integration_final)]}
base = dict(dataset_path=fx, seed_start=0, seed_count=1000, max_iterations=4)
screen = dict(base, derived_anchor_domain=True, anchor_holdout_guard=True,
              step1_objective="screen_hits", screen_config=cfgp)
for name, kw in (("plain", base), ("screen", screen)):
    cap, exc = t._ow_capture(kw)
    outd[name] = {"cap": cap, "exc": type(exc).__name__, "msg": str(exc)[:300]}
os.write(1, ("RESULT " + json.dumps(outd, sort_keys=True) + "\n").encode())
"""


def gate_default_ow(fx):
    """#10: the default path through optimize_window, pristine HEAD vs live, all three files."""
    hs = os.path.join(SCRATCH, "head_ow")
    os.makedirs(hs, exist_ok=True)
    rels = ("window_optimizer.py", "window_optimizer_bayesian.py",
            "window_optimizer_integration_final.py")
    for rel in rels:
        src = subprocess.check_output(["git", "-C", ROOT, "show", f"{base_commit()}:{rel}"]).decode()
        open(os.path.join(hs, rel), "w").write(src)
        live = open(os.path.join(ROOT, rel)).read()
        check(src != live or os.environ.get("TFM_IDENTITY_BASE"), "DEFOW-nonvacuous",
              f"{rel}: base equals the live file")
    cfgp = screen_cfg_file()
    child = os.path.join(SCRATCH, "default_ow_child.py")
    open(child, "w").write(_DEFAULT_OW_CHILD)
    live_src = os.environ.get("S90D_MUT_WIF") or "LIVE"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")

    def run(src):
        p = subprocess.run([sys.executable, "-u", child, ROOT, SCRATCH, fx, src, cfgp],
                           capture_output=True, text=True, timeout=600, env=env)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        check(p.returncode == 0 and line, "DEFOW-ran", f"{src}: {p.stderr[-800:]}")
        return json.loads(line[-1][7:])
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        head, live = ex.map(run, (hs, live_src))
    check(all(f.startswith(hs) for f in head["files"])
          and not any(f.startswith(hs) for f in live["files"]), "DEFOW-which-code",
          f"{head['files']} {live['files']}")
    for part in ("plain", "screen"):
        h, l = head[part], live[part]
        check(h["exc"] == "_Reached" and h["cap"]["optimize"] is not None, "DEFOW-reached",
              f"{part} head: {h['exc']} {h['msg']}")
        hb, lb = _pop_boundary_record(h), _pop_boundary_record(l)   # [s95e] E1
        ht, lt = _pop_screen_tag_attr(h), _pop_screen_tag_attr(l)   # [s95f] Beta R1 Q4
        check(not ht and lt == (part == "screen"), "DEFOW-identical",
              f"{part}: screen study tag seam head={ht} live={lt}")
        check(hb is None and (lb is None if part == "plain" else
                              lb is not None and lb.get("end_exclusive") == 2000),
              "DEFOW-identical", f"{part}: boundary record head={hb} live={lb}")
        # [B160] Exempt only trial_history_context.run_id, after checking both formats.
        ids = []
        for capture in (h, l):
            call = capture["cap"]["optimize"] or {}
            history = call.get("kw", {}).get("trial_history_context", {})
            ids.append(history.pop("run_id", None))
        head_id, live_id = ids
        check(head_id == "step1_java_lcg_0" and
              isinstance(live_id, str) and re.fullmatch(r"step1_[0-9a-f]{32}", live_id),
              "DEFOW-identical", f"{part}: B160 run id head={head_id!r} live={live_id!r}")
        check(json.dumps(h, sort_keys=True) == json.dumps(l, sort_keys=True), "DEFOW-identical",
              f"{part}: head={json.dumps(h, sort_keys=True)[:600]} "
              f"live={json.dumps(l, sort_keys=True)[:600]}")
    check(head["screen"]["cap"]["optimize"]["entry"] == "OptunaBayesianSearch"
          and head["screen"]["cap"]["optimize"]["hooked"] is True, "DEFOW-reached",
          "screen run did not reach the search with a hooked domain")


def _pop_boundary_record(part):
    """[s95e] attack s95x E1: a screen run's saved step1_screen record now carries the
    discovery boundary that governed it (absent under base code and on a plain run). Pop it
    so the rest of the capture is compared unchanged; return it (None when absent)."""
    saved = (part.get("cap") or {}).get("saved")
    rec = saved.get("step1_screen") if isinstance(saved, dict) else None
    return rec.pop("discovery_boundary", None) if isinstance(rec, dict) else None


def _pop_screen_tag_attr(part):
    """[s95f] Beta X-DISCOVERY-BOUNDARY R1 Q4: a screen run's strategy now carries
    _step1_screen_study_tag (the study body checks a resumed study with it before any trial);
    absent under base code and on a plain run. Remove it from the captured attribute names so
    the rest is compared unchanged; return whether it was there."""
    names = ((part.get("cap") or {}).get("optimize") or {}).get("strategy_attrs")
    if isinstance(names, list) and "_step1_screen_study_tag" in names:
        names.remove("_step1_screen_study_tag")
        return True
    return False


_ABBREV_CHILD = r"""
import argparse, json, os, runpy, sys
wo, root = sys.argv[1:3]
sys.path.insert(0, os.path.dirname(os.path.abspath(wo)))
sys.path.insert(1, root)
cap = {}
class _Stop(Exception):
    pass
def _pa(self, *a, **k):
    cap["p"] = self
    raise _Stop()
argparse.ArgumentParser.parse_args = _pa
sys.argv = [wo]
try:
    runpy.run_path(wo, run_name="__main__")
except _Stop:
    pass
p = cap["p"]
class _Err(Exception):
    pass
def _error(msg):
    raise _Err(msg)
p.error = _error
opts = sorted(o for o in p._option_string_actions if o.startswith("--"))
res = {}
for o in opts:
    for i in range(3, len(o) + 1):
        q = o[:i]
        if q in res:
            continue
        try:
            r = p._parse_optional(q)
            res[q] = None if (r is None or r[0] is None) else r[0].dest
        except _Err:
            res[q] = "AMBIGUOUS"
os.write(1, ("RESULT " + json.dumps({"opts": opts, "res": res}) + "\n").encode())
"""


def gate_abbrev():
    """#11: every abbreviation the base CLI accepted still resolves to the same option."""
    hs = os.path.join(SCRATCH, "head_abbrev")
    os.makedirs(hs, exist_ok=True)
    open(os.path.join(hs, "window_optimizer.py"), "w").write(subprocess.check_output(
        ["git", "-C", ROOT, "show", f"{base_commit()}:window_optimizer.py"]).decode())
    live = os.environ.get("S90D_WO") or os.path.join(ROOT, "window_optimizer.py")
    child = os.path.join(SCRATCH, "abbrev_child.py")
    open(child, "w").write(_ABBREV_CHILD)
    env = dict(os.environ, PYTHONPATH=ROOT, CUDA_VISIBLE_DEVICES="")

    def run(wo_path):
        p = subprocess.run([sys.executable, "-u", child, wo_path, ROOT], capture_output=True,
                           text=True, timeout=300, cwd=SCRATCH, env=env)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        check(p.returncode == 0 and line, "ABBREV-ran", f"{wo_path}: {p.stderr[-600:]}")
        return json.loads(line[-1][7:])
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        head, cur = ex.map(run, (os.path.join(hs, "window_optimizer.py"), live))
    accepted = {q: d for q, d in head["res"].items() if d not in (None, "AMBIGUOUS")}
    check(len(accepted) > 500 and accepted.get("--step1-s") == "step1_search_id",
          "ABBREV-nonvacuous", f"{len(accepted)} accepted; --step1-s -> {accepted.get('--step1-s')}")
    lost = {q: (d, cur["res"].get(q)) for q, d in accepted.items() if cur["res"].get(q) != d}
    check(not lost, "ABBREV-kept", f"{len(lost)} base abbreviations changed: "
          f"{dict(list(lost.items())[:8])}")
    new = sorted(set(cur["opts"]) - set(head["opts"]))
    check(new == ["--optuna-sampler", "--optuna-sampler-seed", "--require-parent-manifest"]
          and cur["res"]["--optuna-sampler"] == "step1_sampler"
          and cur["res"]["--optuna-sampler-seed"] == "step1_sampler_seed"
          and cur["res"]["--require-parent-manifest"] == "require_parent_manifest", "ABBREV-new-options",
          f"{new}")


# ---------------------------------------------------------------- fix pass 2 (s92f) ----
# Beta X-RANDOM-SCREEN R1 Q1 (sampler identity on resume) and Q3 (the provisional config file).
# Every study and file these gates make lives in its own folder under SCRATCH: the study body's
# storage base (window_optimizer_bayesian._OPTUNA_STORAGE_BASE) and the cwd both point there,
# so the relative resume glob and the relative optimal_window_config.json are the fixture's own.
IDENT_ATTR = "step1_sampler_identity"
CFG = "optimal_window_config.json"


@contextlib.contextmanager
def _iso(name):
    import window_optimizer_bayesian as wob
    wd = os.path.join(SCRATCH, name)
    shutil.rmtree(wd, ignore_errors=True)
    os.makedirs(os.path.join(wd, "optuna_studies"))
    cwd, base = os.getcwd(), wob._OPTUNA_STORAGE_BASE
    os.chdir(wd)
    wob._OPTUNA_STORAGE_BASE = wd
    try:
        yield wd
    finally:
        os.chdir(cwd)
        wob._OPTUNA_STORAGE_BASE = base


def _iso_load(wd, name):
    import optuna
    return optuna.load_study(study_name=name,
                             storage=f"sqlite:///{wd}/optuna_studies/{name}.db")


def _bo_default():
    """The default entrypoint a default run builds (window_optimizer_integration_final.py
    strategies['bayesian']): BayesianOptimization over an unseeded OptunaBayesianSearch."""
    from window_optimizer import BayesianOptimization
    return BayesianOptimization(n_initial=3, enable_pruning=False, n_parallel=1)


def _bo_random(seed):
    from utils.step1_sampler import build_sampler_entrypoint
    bo = _bo_default()
    bo.optuna_search = build_sampler_entrypoint(RANDOM, seed, bo.optuna_search)
    return bo


def _study_run(bo, fx, trials, calls, probe=None, **kw):
    """The real study body (BayesianOptimization.search -> run_optimization), synthetic draws,
    the screen suite's stub sieve. Returns the results dict."""
    from window_optimizer import ScreenScorer
    plan = ts().plan_for(fx, "screen_hits")
    _, dom = ts().domain_with_hook(fx, plan)
    bo._window_anchor_domain = dom
    f0 = ts()._stub_objective(calls, plan)

    def f(config, optuna_trial=None):
        if probe is not None:
            probe(optuna_trial)
        return f0(config, optuna_trial)
    time.sleep(1.1)                       # study names are window_opt_<int(time)>
    with contextlib.redirect_stdout(io.StringIO()):
        return bo.search(f, _bounds(), trials, ScreenScorer(plan),
                         trse_context_file=os.path.join(SCRATCH, "none.json"), **kw)


def _ncomplete(st):
    return sum(1 for t in st.trials if t.state.name == "COMPLETE")


def gate_resume_identity(fx):
    """Q1 (a)-(c): a fresh random study records its identity before its first trial; a default
    TPE resume of it is refused by name and skipped by automatic selection; nothing appended."""
    with _iso("q1_resume") as wd:
        # a legacy default TPE study (no identity), then a random study (newer)
        r_leg = _study_run(_bo_default(), fx, 2, [])
        leg = r_leg["optuna_study"]["study_name"]
        seen_attrs = []
        # fix pass 3 (attack s92x M13): a live run always passes a trial_history_context, so the
        # random study is made with one (n_parallel_gt1 keeps the trial-history DB write off)
        r_rnd = _study_run(_bo_random(11), fx, 3, [],
                           probe=lambda t: seen_attrs.append(dict(t.study.user_attrs)),
                           trial_history_context={"run_id": "s92g", "n_parallel_gt1": True})
        rnd = r_rnd["optuna_study"]["study_name"]
        want = {"strategy": RANDOM, "sampler_class": "RandomSampler", "sampler_seed": 11}
        check(_iso_load(wd, rnd).user_attrs.get(IDENT_ATTR) == want, "RID-fresh-identity",
              f"{_iso_load(wd, rnd).user_attrs}")
        check(seen_attrs and seen_attrs[0].get(IDENT_ATTR) == want, "RID-fresh-identity",
              f"identity not present at the first trial: {seen_attrs[:1]}")
        check(IDENT_ATTR not in _iso_load(wd, leg).user_attrs, "RID-default-writes-nothing",
              f"{_iso_load(wd, leg).user_attrs}")
        n_rnd = len(_iso_load(wd, rnd).trials)
        # (b) named default resume of the random study: refused before any trial
        calls = []
        try:
            r = _study_run(_bo_default(), fx, 5, calls, resume_study=True, study_name=rnd)
            raise GateFail(f"[RID-named-refused] default TPE resumed {rnd}: "
                           f"{r.get('optuna_study')} strategy={r.get('strategy')}")
        except GateFail:
            raise
        except Exception as e:                                      # noqa: BLE001
            check(type(e).__name__ == "Step1SamplerError" and "refused before any trial" in str(e),
                  "RID-named-refused", f"{type(e).__name__}: {e}")
        check(not calls and len(_iso_load(wd, rnd).trials) == n_rnd, "RID-named-refused",
              f"calls={len(calls)} trials {n_rnd}->{len(_iso_load(wd, rnd).trials)}")
        # fix pass 3 (attack s92x #2, M1, M2; lead decision): a random study is never resumed,
        # by any sampler or seed, the same seed included; random never adopts a legacy study.
        # Each named case is refused before any trial: zero sieve calls, nothing appended.
        n_leg = len(_iso_load(wd, leg).trials)
        for bo, target, aid, phrase in (
                (_bo_random(11), rnd, "RID-same-seed-refused", "a random screen starts a new study"),
                (_bo_random(12), rnd, "RID-other-seed-refused", "a random screen starts a new study"),
                (_bo_random(11), leg, "RID-random-over-legacy", "records no sampler identity")):
            calls = []
            try:
                r = _study_run(bo, fx, 6, calls, resume_study=True, study_name=target)
                raise GateFail(f"[{aid}] resumed {target}: {r.get('optuna_study')}")
            except GateFail:
                raise
            except Exception as e:                                  # noqa: BLE001
                check(type(e).__name__ == "Step1SamplerError"
                      and "refused before any trial" in str(e) and phrase in str(e),
                      aid, f"{type(e).__name__}: {e}")
            check(not calls and len(_iso_load(wd, rnd).trials) == n_rnd
                  and len(_iso_load(wd, leg).trials) == n_leg, aid,
                  f"calls={len(calls)} random {n_rnd}->{len(_iso_load(wd, rnd).trials)} "
                  f"legacy {n_leg}->{len(_iso_load(wd, leg).trials)}")
        # automatic selection under random, same seed: both stored studies are
        # skipped by their sampler identities and the run starts fresh, exactly as
        # before. [s127b RISK 3] when a mutant disables the sampler skip, the
        # no-identity studies reach the identity wall and the WHOLE auto-pick is
        # refused naming them — the same assertion catches both: the random study
        # must never be resumed, and must never even reach the identity refusal.
        calls = []
        os.utime(os.path.join(wd, "optuna_studies", rnd + ".db"))
        refused_msg = None
        try:
            r = _study_run(_bo_random(11), fx, 2, calls, resume_study=True, study_name="")
        except Exception as e:                                  # noqa: BLE001
            if type(e).__name__ == "Step1AutopickRefusal":
                refused_msg = str(e)
            else:
                raise GateFail(f"[RID-same-seed-refused] automatic random resume: "
                               f"{type(e).__name__}: {e}")
        if refused_msg is None:
            check(r["optuna_study"]["study_name"] not in (rnd, leg)
                  and len(_iso_load(wd, rnd).trials) == n_rnd
                  and len(_iso_load(wd, leg).trials) == n_leg, "RID-same-seed-refused",
                  f"automatic random resume took {r['optuna_study']['study_name']}")
            os.remove(os.path.join(wd, "optuna_studies",
                                   r["optuna_study"]["study_name"] + ".db"))
        else:
            check(rnd not in refused_msg and leg not in refused_msg,
                  "RID-same-seed-refused",
                  f"a no-identity study reached the identity wall under the random "
                  f"control (the sampler skip must refuse it first): {refused_msg}")
        # (d) a legacy TPE study resumes by name as before; no identity is written into it.
        # [s120a option i] --trials means the trials this run ADDS: 2 here (4 - 2 existing).
        calls = []
        try:
            r = _study_run(_bo_default(), fx, 2, calls, resume_study=True, study_name=leg)
        except Exception as e:                                      # noqa: BLE001
            raise GateFail(f"[RID-legacy-resume] {type(e).__name__}: {e}")
        st = _iso_load(wd, leg)
        check(r["optuna_study"]["study_name"] == leg and _ncomplete(st) == 4 and len(calls) == 2,
              "RID-legacy-resume", f"{r['optuna_study']} complete={_ncomplete(st)}")
        check(IDENT_ATTR not in st.user_attrs, "RID-default-writes-nothing", f"{st.user_attrs}")
        # (c) automatic selection: the random study is made the newest file (selection is by
        # mtime), so only the sampler-identity skip keeps it from being picked; the legacy
        # study passes the sampler wall (a default run may adopt a study with no sampler
        # identity) but records no dataset / PRNG / seed-range identity, so the auto-pick now
        # REFUSES and names it (s127b RISK 3, attack s126c RISK 3) instead of resuming it.
        # [s120a option i] --trials means the trials this run ADDS: 2 here (none are added —
        # the refusal happens before any objective).
        os.utime(os.path.join(wd, "optuna_studies", rnd + ".db"))
        calls = []
        try:
            r = _study_run(_bo_default(), fx, 2, calls, resume_study=True, study_name="")
            raise GateFail(f"[RID-auto-skips] automatic resume ran: "
                           f"{r.get('optuna_study')}")
        except GateFail:
            raise
        except Exception as e:                                  # noqa: BLE001
            check(type(e).__name__ == "Step1AutopickRefusal" and leg in str(e),
                  "RID-auto-skips", f"{type(e).__name__}: {e}")
        check(len(_iso_load(wd, rnd).trials) == n_rnd, "RID-auto-skips",
              f"random study grew {n_rnd}->{len(_iso_load(wd, rnd).trials)}")
        check(not calls and _ncomplete(_iso_load(wd, leg)) == 4, "RID-auto-skips",
              f"calls={len(calls)} legacy {leg} complete={_ncomplete(_iso_load(wd, leg))}")


_PROD_STORE = "sqlite:////home/michael/distributed_prng_analysis/"


def _dir_state(d):
    """Every file in `d`: name -> (sha256, mtime_ns). The gate's 'writes nothing' evidence."""
    import hashlib
    return {n: (hashlib.sha256(open(os.path.join(d, n), "rb").read()).hexdigest(),
                os.stat(os.path.join(d, n)).st_mtime_ns)
            for n in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, n))}


def _route_block(src):
    """The n_parallel > 1 route's study pick and create section of optimize_window, as text:
    from 'Determine shared Optuna study name' to 'Divide trials and launch worker processes'."""
    import textwrap
    lines = src.splitlines(keepends=True)
    i = next(k for k, l in enumerate(lines) if "Determine shared Optuna study name" in l)
    j = next(k for k, l in enumerate(lines) if k > i and "Divide trials and launch worker" in l)
    while lines[j - 1].strip().startswith("# ---"):
        j -= 1
    return textwrap.dedent("".join(lines[i:j]))


def _run_route(src, wd, resume_study, study_name, clock=None):
    """Execute the route's own pick and create lines (from `src`, the live or a mutated or the
    base file text) in the scratch folder `wd` (cwd). The route's one production store base,
    a literal in those lines, is mapped to `wd`; nothing else in the text is changed. After the
    lines run, the partition workers' own step (load_study by name on the route's URL) is done.
    `clock` (fix pass 5) replaces the route's time module (a fixed second).
    Returns (study name, worker-load error or None, completed trial count)."""
    import glob
    from types import SimpleNamespace
    import optuna
    import window_optimizer_integration_final as wif
    code = _route_block(src).replace(_PROD_STORE, f"sqlite:///{wd}/")
    ns = {"os": os, "_mpglob": glob, "_mptime": clock or time, "_warm_start_params": None,
          "resume_study": resume_study, "study_name": study_name,
          # [s935a B2] the route asks the real session check; every session set offered, as in these cases
          "_session_options_study_check": wif._session_options_study_check, "_s1_chunk": SimpleNamespace(session_tag=None)}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code, "<n_parallel route block>", "exec"), ns)
    try:
        st = optuna.load_study(study_name=ns["_mp_study_name"],
                               storage=optuna.storages.RDBStorage(
                                   url=ns["_mp_storage_url"], skip_table_creation=True))
        return ns["_mp_study_name"], None, _ncomplete(st)
    except Exception as e:                                          # noqa: BLE001
        return ns["_mp_study_name"], f"{type(e).__name__}: {e}", None


def gate_resume_identity_np(fx):
    """Q1 on the n_parallel > 1 route (workers are TPE): the named study carrying an identity is
    refused, automatic selection skips it and takes the newest legacy study; the pick writes
    nothing (fix pass 3, attack s92x #1); the route's own lines are executed, not searched."""
    from utils.step1_sampler import default_resume_pick, Step1SamplerError
    import window_optimizer_integration_final as wif
    src = getattr(wif, "__mutated_source__", None)
    if src is None:
        src = open(os.path.join(ROOT, "window_optimizer_integration_final.py")).read()
    base_src = subprocess.check_output(
        ["git", "-C", ROOT, "show", f"{base_commit()}:window_optimizer_integration_final.py"]
    ).decode()
    with _iso("q1_np") as wd:
        sd = os.path.join(wd, "optuna_studies")
        leg = _study_run(_bo_default(), fx, 1, [])["optuna_study"]["study_name"]
        leg2 = _study_run(_bo_default(), fx, 1, [])["optuna_study"]["study_name"]
        rnd = _study_run(_bo_random(5), fx, 1, [])["optuna_study"]["study_name"]
        url = (lambda n: f"sqlite:///{sd}/{n}.db")
        before = _dir_state(sd)
        try:
            default_resume_pick(rnd, (), url)
            raise GateFail(f"[RNP-named-refused] {rnd} picked")
        except Step1SamplerError as e:
            check("a random screen starts a new study" in str(e), "RNP-named-refused", str(e))
        check(default_resume_pick(leg, (), url) == leg, "RNP-legacy", "")
        try:                                # fix pass 4: a refusal is a failed check here
            _got0 = default_resume_pick("window_opt_0", (), url)
        except Step1SamplerError as e:
            _got0 = f"refused: {e}"
        check(_got0 == "window_opt_0", "RNP-legacy",
              f"a missing named study must pass through as before; got {_got0!r}")
        check(default_resume_pick("", [leg2, leg, rnd], url) == leg2, "RNP-newest",
              "two legacy studies, newest first: the newest is picked, as at f66b534")
        check(default_resume_pick("", [rnd, leg2, leg], url) == leg2, "RNP-auto-skips", "")
        check(default_resume_pick("", [rnd], url) is None, "RNP-auto-skips", "")
        after = _dir_state(sd)
        check(after == before, "RNP-writes-nothing",
              f"files before {sorted(before)} after {sorted(after)}; changed "
              f"{sorted(n for n in set(before) | set(after) if before.get(n) != after.get(n))}")
        # the route's own lines, executed. Store mtimes: leg < leg2 < rnd (newest)
        t0 = time.time() - 100
        for k, n in enumerate((leg, leg2, rnd)):
            os.utime(os.path.join(sd, n + ".db"), (t0 + 10 * k, t0 + 10 * k))
        before = _dir_state(sd)
        try:
            got = _run_route(src, wd, True, rnd)
            raise GateFail(f"[RNP-route-named] the route took named random study {rnd}: {got}")
        except Step1SamplerError as e:
            check("a random screen starts a new study" in str(e), "RNP-route-named", str(e))
        name, err, _ = _run_route(src, wd, True, "")
        check(name == leg2 and err is None, "RNP-route-auto",
              f"automatic resume took {name} ({err}); newest legacy is {leg2}, random {rnd}")
        name, err, n = _run_route(src, wd, True, leg)
        check(name == leg and err is None and n == 1, "RNP-route-named-legacy", f"{name} {err} {n}")
        check(_dir_state(sd) == before, "RNP-writes-nothing", "the route's resume picks wrote")
        # a named study that does not exist: created by the route and loadable by the workers,
        # exactly as the base route does
        ghost = "window_opt_1"
        name, err, n = _run_route(src, wd, True, ghost)
        check(name == ghost and err is None and n == 0, "RNP-route-missing",
              f"live route, missing named study: {name} worker load: {err}")
        live_files = sorted(_dir_state(sd))
        os.remove(os.path.join(sd, ghost + ".db"))
        bname, berr, bn = _run_route(base_src, wd, True, ghost)
        check((bname, berr, bn) == (name, err, n) and sorted(_dir_state(sd)) == live_files,
              "RNP-route-missing", f"base {(bname, berr, bn)} live {(name, err, n)}")
        os.remove(os.path.join(sd, ghost + ".db"))
        # only a random study stored: automatic resume goes fresh, as the base does with none
        for n_ in (leg, leg2):
            os.remove(os.path.join(sd, n_ + ".db"))
        name, err, _ = _run_route(src, wd, True, "")
        check(name != rnd and err is None, "RNP-route-auto", f"took {name}")
        check(not os.path.exists(os.path.join(sd, "window_opt_0.db")), "RNP-writes-nothing",
              "window_opt_0.db was created")


def gate_resume_lock_np(fx):
    """Fix pass 4 (attack s92x #3): on the n_parallel > 1 route a study whose store exists but
    cannot be read is never handed to TPE workers as a legacy study."""
    import sqlite3
    from utils.step1_sampler import default_resume_pick, Step1SamplerError
    import window_optimizer_integration_final as wif
    src = getattr(wif, "__mutated_source__", None)
    if src is None:
        src = open(os.path.join(ROOT, "window_optimizer_integration_final.py")).read()
    with _iso("q1_lock") as wd:
        sd = os.path.join(wd, "optuna_studies")
        leg = _study_run(_bo_default(), fx, 1, [])["optuna_study"]["study_name"]
        rnd = _study_run(_bo_random(5), fx, 1, [])["optuna_study"]["study_name"]
        bad = "window_opt_9999999999"                # a damaged store: zero bytes
        open(os.path.join(sd, bad + ".db"), "wb").close()
        import optuna
        oth = "window_opt_5"  # a healthy store that holds no study of its name
        optuna.create_study(storage=f"sqlite:///{sd}/{oth}.db", study_name="another")
        t0 = time.time() - 100  # mtimes: leg < rnd < bad (newest)
        for k, n in enumerate((leg, rnd, bad)):
            os.utime(os.path.join(sd, n + ".db"), (t0 + 10 * k, t0 + 10 * k))
        rpath, bpath = os.path.join(sd, rnd + ".db"), os.path.join(sd, bad + ".db")
        url = (lambda n: f"sqlite:///{sd}/{n}.db")
        before = _dir_state(sd)

        def refused(what, call, *words):
            try:
                got_ = call()
                check(_dir_state(sd) == before, "RNP-lock-writes-nothing", f"{what}: the read changed a file")
                raise GateFail(f"[RNP-lock-auto] {what}: automatic selection went on: {got_!r}")
            except Step1SamplerError as e:
                check(all(w in str(e) for w in (*words, "could not be read", "no other study")),
                      "RNP-lock-auto", f"{what}: {e}")
        # unlocked: the damaged store refuses the choice; without it the random study and the store that
        # holds no study of its name are read and skipped
        refused("damaged store", lambda: default_resume_pick("", [bad, rnd, leg], url), bpath)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            got = default_resume_pick("", [oth, rnd, leg], url)
        check(got == leg, "RNP-lock-auto", f"unlocked: picked {got}; legacy is {leg}")
        bl = [l for l in buf.getvalue().splitlines() if oth in l]
        check(len(bl) == 1 and "KeyError" in bl[0], "RNP-lock-auto", f"store of another name, line(s): {bl}")
        # [s988a G3] one failed look at the file is not "no store file", by name and automatically
        real_stat = os.stat

        def no_look(p, *a, **k):
            if p == rpath:
                raise OSError(5, "Input/output error (made up)", p)
            return real_stat(p, *a, **k)
        os.stat = no_look
        try:
            for kind, named_, cand in (("named", rnd, ()), ("auto", "", [rnd, leg])):
                try:
                    got = default_resume_pick(named_, cand, url)
                    raise GateFail(f"[RNP-lock-{kind}] failed look: took {got!r}")
                except Step1SamplerError as e:
                    check("the file could not be checked, OSError" in str(e) and "exists" not in str(e),
                          "RNP-lock-auto", str(e))
        finally:
            os.stat = real_stat
        # [Beta R3 Q1] the route's own lines use the names of the one listing: a later failed scan opens no new study
        real_scan = os.scandir

        def no_scan(p=".", *a, **k):
            if p == "optuna_studies":
                raise OSError(5, "Input/output error (made up)", p)
            return real_scan(p, *a, **k)
        os.scandir = no_scan
        try:
            refused("route, folder read once", lambda: _run_route(src, wd, True, ""), bpath)
        finally:
            os.scandir = real_scan
        real_list = os.listdir

        def no_list(p="."):
            if p == "optuna_studies":
                raise OSError(13, "Permission denied (made up)", p)
            return real_list(p)
        os.listdir = no_list
        try:
            refused("route, folder not readable", lambda: _run_route(src, wd, True, ""),
                    "the folder optuna_studies", "PermissionError")
        finally:
            os.listdir = real_list
        # the live holder takes its EXCLUSIVE lock (no read may have left a lock behind)
        holder = sqlite3.connect(rpath, timeout=0, isolation_level=None)
        try:
            holder.execute("BEGIN EXCLUSIVE")
            took = None
        except sqlite3.OperationalError as e:
            took = str(e)
        check(took is None, "RNP-lock-holder", f"the holder could not take its lock: {took}")
        try:
            t = time.time()
            refused("locked store", lambda: default_resume_pick("", [rnd, leg], url), rpath, "locked")
            el = time.time() - t
            check(el < 8.0, "RNP-lock-wait", f"automatic pick waited {el:.1f}s on the lock")
            t = time.time()
            try:
                got = default_resume_pick(rnd, (), url)
                raise GateFail(f"[RNP-lock-named] named locked study {rnd} returned {got!r}")
            except Step1SamplerError as e:
                m = str(e)
                check(rpath in m and "could not be read" in m and "not treated as a legacy" in m,
                      "RNP-lock-named", m)
            el = time.time() - t
            check(el < 8.0, "RNP-lock-wait", f"named pick waited {el:.1f}s on the lock")
            # the route's own lines, executed, under the lock: glob order bad, rnd, leg
            refused("route", lambda: _run_route(src, wd, True, ""), bpath)
            try:
                got = _run_route(src, wd, True, rnd)
                raise GateFail(f"[RNP-lock-named] the route took named locked study {rnd}: {got}")
            except Step1SamplerError as e:
                check("could not be read" in str(e), "RNP-lock-named", str(e))
            after = _dir_state(sd)
            check(after == before, "RNP-lock-writes-nothing",
                  f"changed {sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))}")
            # the holder is undisturbed: still in its transaction, still exclusive
            check(holder.in_transaction, "RNP-lock-holder", "the holder lost its transaction")
            holder.execute("SELECT count(*) FROM studies").fetchone()
            probe = sqlite3.connect(rpath, timeout=0)
            try:
                probe.execute("SELECT count(*) FROM studies").fetchone()
                raise GateFail("[RNP-lock-holder] the holder no longer holds its EXCLUSIVE lock")
            except sqlite3.OperationalError:
                pass
            finally:
                probe.close()
        finally:
            if holder.in_transaction:
                holder.execute("ROLLBACK")
            holder.close()
        # no read left a lock: every store can be locked exclusively at once
        for n in (leg, rnd):
            c = sqlite3.connect(os.path.join(sd, n + ".db"), timeout=0, isolation_level=None)
            try:
                c.execute("BEGIN EXCLUSIVE")
                c.execute("ROLLBACK")
                left = None
            except sqlite3.OperationalError as e:
                left = str(e)
            finally:
                c.close()
            check(left is None, "RNP-lock-holder", f"a read left a lock on {n}: {left}")
        check(_dir_state(sd) == before, "RNP-lock-writes-nothing", "files changed at the end")
        # healthy again: the route goes on in the legacy study
        os.remove(bpath)
        name, err, n = _run_route(src, wd, True, "")
        check(name == leg and err is None and n == 1, "RNP-lock-auto",
              f"route, automatic, healthy again: took {name} ({err}); legacy is {leg}")


def _snapshot_writes(store):
    """Wrap the study body's incremental-save callback: after each provisional write, the file's
    parsed content is appended to `store`. Returns the restore function."""
    import window_optimizer_bayesian as wob
    real = wob.create_incremental_save_callback

    def wrapped(*a, **k):
        cb = real(*a, **k)
        path = k.get("output_config_path", a[0] if a else CFG)

        def cb2(study, trial):
            cb(study, trial)
            store.append(json.load(open(path)) if os.path.exists(path) else None)
        return cb2
    wob.create_incremental_save_callback = wrapped
    return lambda: setattr(wob, "create_incremental_save_callback", real)


def _ow_real(fx, kw, record=None):
    """optimize_window under the test stub as _ow_capture, except that the search is the REAL
    study body (BayesianOptimization.search over the swapped entrypoint) with the stub sieve, so
    every write of optimal_window_config.json is the code's own. `record(rec)` may replace the
    study's returned sampler record (a failure after the study). The save is captured and
    _Reached raised. Returns (capture, exception)."""
    import window_optimizer as wo
    wif, ow = _ow()
    cap = {"results": None, "saved": None, "calls": []}

    def ctx(*a, **k):
        return types.SimpleNamespace(run_id="s92f-stub-run", sequence=0,
                                     components=_stub_ctx_components(k)), 0

    def optimize(self_o, strategy, bounds, max_iterations=50, scorer=None, **k):
        plan = ts().plan_for(fx, "screen_hits")
        with contextlib.redirect_stdout(io.StringIO()):
            res = strategy.search(ts()._stub_objective(cap["calls"], plan), bounds,
                                  max_iterations, scorer,
                                  resume_study=k.get("resume_study", False),
                                  study_name=k.get("study_name", ""),
                                  trse_context_file=os.path.join(SCRATCH, "none.json"),
                                  trial_history_context=None)
        if record is not None:
            res["sampler"] = record(res["sampler"])
        cap["results"] = res
        return res

    def save(self_o, results, path):
        cap["saved"] = results
        raise _Reached()
    patches = [(wif, "_prepare_checkpoint_run_context", ctx),
               (wif, "_install_flush_run_context", lambda c: None),
               (wo.WindowOptimizer, "optimize", optimize),
               (wo.WindowOptimizer, "save_results", save),
               (wo.SearchBounds, "from_config", classmethod(lambda cls, *a, **k: _bounds()))]
    saved = [(o, n, o.__dict__[n]) for o, n, _ in patches]
    for o, n, v in patches:
        setattr(o, n, v)
    exc = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ow(types.SimpleNamespace(use_range_miner=True), **kw)
    except Exception as e:                                          # noqa: BLE001
        exc = e
    finally:
        for o, n, v in saved:
            setattr(o, n, v)
    return cap, exc


def _complete_without_record(wd):
    bad = []
    for root, _, files in os.walk(wd):
        for n in files:
            if n.endswith(".json"):
                try:
                    d = json.load(open(os.path.join(root, n)))
                except Exception:                                   # noqa: BLE001
                    continue
                if isinstance(d, dict) and d.get("status") == "complete" and not (
                        isinstance(d.get("step1_sampler"), dict)
                        and d["step1_sampler"].get("strategy") == RANDOM):
                    bad.append(os.path.relpath(os.path.join(root, n), wd))
    return bad


def gate_q3_writes(fx):
    """Q3: under random, every provisional write of optimal_window_config.json carries the
    verified sampler record and none says complete; complete is written only after the
    post-search record check; a failure after the study and an alternate --output leave no file
    that says complete without the record."""
    from utils.step1_sampler import Step1SamplerError
    cfgp = screen_cfg_file()
    # (1) success through hop 3 (the real study body), stopped at the results save
    with _iso("q3_ok") as wd:
        writes = []
        undo = _snapshot_writes(writes)
        try:
            cap, exc = _ow_real(fx, _ow_good(fx, cfgp))
        finally:
            undo()
        check(cap["results"] is not None, "W-ran", f"{type(exc).__name__}: {exc}")
        rec = cap["results"]["sampler"]
        check(rec.get("strategy") == RANDOM and rec.get("sampler_seed") == 11, "W-ran", str(rec))
        # the provisional writes are checked first: they happened whatever hop 3 did after
        check(len(writes) == 4 and all(isinstance(w, dict) for w in writes), "W-provisional-record",
              f"{len(writes)} writes")
        for i, w in enumerate(writes):
            check(w.get("step1_sampler") == rec, "W-provisional-record",
                  f"write {i}: {json.dumps(w)[:300]}")
            check(w.get("status") != "complete", "W-not-complete-before-check",
                  f"write {i} says complete")
        check(isinstance(exc, _Reached), "W-ran", f"{type(exc).__name__}: {exc}")
        # fix pass 3 (attack s92x #9): hop 3 passed its record check and reached the save, and
        # the file is still in_progress with the record; only hop 2 marks it complete
        final = json.load(open(os.path.join(wd, CFG)))
        check(final.get("status") != "complete" and final.get("step1_sampler") == rec,
              "W-hop3-in-progress", json.dumps(final)[:300])
        check(not _complete_without_record(wd), "W-no-complete-without-record",
              str(_complete_without_record(wd)))
    # (1b) fix pass 3 (attack s92x M8): a provisional write made before any trial completes (the
    # first trial is pruned) carries the record too
    import optuna
    with _iso("q3_pruned") as wd:
        writes = []
        undo = _snapshot_writes(writes)

        def prune_first(t):
            if t.number == 0:
                raise optuna.TrialPruned()
        try:
            r = _study_run(_bo_random(11), fx, 2, [], probe=prune_first)
        finally:
            undo()
        check(len(writes) == 2 and isinstance(writes[0], dict)
              and writes[0].get("note") == "No successful trials yet", "W-ran",
              json.dumps(writes)[:300])
        check(writes[0].get("step1_sampler") == r["sampler"]
              and r["sampler"].get("sampler_seed") == 11, "W-provisional-record",
              f"write before any completed trial: {json.dumps(writes[0])[:300]}")
        check(all(w.get("status") != "complete" for w in writes), "W-not-complete-before-check",
              "a provisional write says complete")
    # (2) a failure after the study: the post-search check refuses another seed; the file stays
    # in_progress with the study's verified record
    with _iso("q3_fail") as wd:
        cap, exc = _ow_real(fx, _ow_good(fx, cfgp), lambda r: dict(r, sampler_seed=12))
        check(isinstance(exc, Step1SamplerError) and cap["saved"] is None, "W-fail-refused",
              f"{type(exc).__name__}: {exc}")
        d = json.load(open(os.path.join(wd, CFG)))
        check(d.get("status") != "complete", "W-not-complete-before-check",
              f"status {d.get('status')} after a failed check")
        check(isinstance(d.get("step1_sampler"), dict)
              and d["step1_sampler"].get("sampler_seed") == 11, "W-provisional-record",
              json.dumps(d)[:300])
        check(not _complete_without_record(wd), "W-no-complete-without-record",
              str(_complete_without_record(wd)))
    # (2b) fix pass 3 (attack s92x #9): a failure after hop 3's record check and before any
    # final write (the line after it raises): the file stays in_progress with its record
    import window_optimizer_integration_final as _wif
    with _iso("q3_after") as wd:
        real_attach = _wif._attach_window_anchor_domain_record

        def boom(*a, **k):
            raise RuntimeError("s92g injected failure after the hop 3 record check")
        _wif._attach_window_anchor_domain_record = boom
        try:
            cap, exc = _ow_real(fx, _ow_good(fx, cfgp))
        finally:
            _wif._attach_window_anchor_domain_record = real_attach
        check(isinstance(exc, RuntimeError) and "s92g injected" in str(exc)
              and cap["results"] is not None and cap["saved"] is None, "W-ran",
              f"{type(exc).__name__}: {exc}")
        d = json.load(open(os.path.join(wd, CFG)))
        check(d.get("status") != "complete" and d.get("step1_sampler") == cap["results"]["sampler"],
              "W-hop3-in-progress", json.dumps(d)[:300])
        check(not _complete_without_record(wd), "W-no-complete-without-record",
              str(_complete_without_record(wd)))
    # (3) the finalizer refuses a file whose record is not the verified one
    import window_optimizer_bayesian as wob
    with _iso("q3_unit") as wd:
        good = {"strategy": RANDOM, "sampler_class": "RandomSampler", "sampler_seed": 3}
        for body, aid in (({"status": "in_progress"}, "W-finalize-refuses"),
                          ({"status": "in_progress", "step1_sampler": dict(good, sampler_seed=4)},
                           "W-finalize-refuses"),
                          # fix pass 3 (attack s92x M5): the right seed is not enough
                          ({"status": "in_progress", "step1_sampler": dict(good, strategy=DEFAULT)},
                           "W-finalize-refuses"),
                          ({"status": "in_progress",
                            "step1_sampler": dict(good, sampler_class="TPESampler")},
                           "W-finalize-refuses")):
            json.dump(body, open(CFG, "w"))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    wob.finalize_incremental_output(None, CFG, expected_sampler_record=good)
                raise GateFail(f"[{aid}] {body} marked complete")
            except Step1SamplerError:
                pass
            check(json.load(open(CFG)).get("status") == "in_progress", aid, "file changed")
    # (4) hop 2 (run_bayesian_optimization) through the real hop 3 and the real study body to
    # its final write. Fix pass 3 (attack s92x #9): complete is written only after that write.
    def std():
        return json.load(open(os.path.join(os.getcwd(), CFG)))
    # (4a) the alternate --output
    with _iso("q3_alt") as wd:
        alt = os.path.join(wd, "elsewhere", "alt_config.json")
        os.makedirs(os.path.dirname(alt))
        hop3, exc = _hop2_run(fx, cfgp, wd, alt)
        check(exc is None and isinstance(hop3.get("exc"), _Reached), "W-alt-ran",
              f"{hop3} {type(exc).__name__}: {exc}")
        a = json.load(open(alt))
        check(a.get("step1_sampler", {}).get("strategy") == RANDOM
              and a["step1_sampler"].get("sampler_seed") == 11, "W-alt-record",
              json.dumps(a)[:300])
        check(hop3["std_at_return"].get("status") != "complete"
              and hop3["std_at_return"].get("step1_sampler") == a["step1_sampler"],
              "W-hop3-in-progress", json.dumps(hop3["std_at_return"])[:300])
        check(std().get("step1_sampler") == a["step1_sampler"], "W-provisional-record",
              f"standard path: {json.dumps(std())[:300]}")
        check(std().get("status") == "complete", "W-complete-after-check", std().get("status"))
        check(not _complete_without_record(wd), "W-no-complete-without-record",
              str(_complete_without_record(wd)))
    # (4b) the default --output, which is the standard path: the final config is that file
    with _iso("q3_same") as wd:
        hop3, exc = _hop2_run(fx, cfgp, wd, CFG)
        check(exc is None and isinstance(hop3.get("exc"), _Reached), "W-alt-ran",
              f"{hop3} {type(exc).__name__}: {exc}")
        check(hop3["std_at_return"].get("status") != "complete", "W-hop3-in-progress",
              json.dumps(hop3["std_at_return"])[:300])
        d = std()
        check(d.get("status") == "complete" and d.get("step1_sampler", {}).get("sampler_seed") == 11
              and "agent_metadata" in d, "W-complete-after-check", json.dumps(d)[:300])
        check(not _complete_without_record(wd), "W-no-complete-without-record",
              str(_complete_without_record(wd)))
    # (4c) a failure at hop 2 after the study and before the final write: the standard-path file
    # stays in_progress with its record (both --output cases)
    import window_optimizer as wo
    for tag, out_rel in (("q3_h2fail_same", None), ("q3_h2fail_alt", "alt.json")):
        with _iso(tag) as wd:
            def boom(*a, **k):
                raise RuntimeError("s92g injected failure before the hop 2 final write")
            hop3, exc = _hop2_run(fx, cfgp, wd, os.path.join(wd, out_rel) if out_rel else CFG,
                                  extra=[(wo, "inject_agent_metadata", boom)])
            check(isinstance(exc, RuntimeError) and "s92g injected" in str(exc), "W-alt-ran",
                  f"{type(exc).__name__}: {exc}")
            d = std()
            check(d.get("status") != "complete"
                  and d.get("step1_sampler", {}).get("sampler_seed") == 11,
                  "W-not-complete-before-final", f"{tag}: {json.dumps(d)[:300]}")
            check(not _complete_without_record(wd), "W-no-complete-without-record",
                  str(_complete_without_record(wd)))
    # (4d) fix pass 3 (attack s92x M6): hop 2 given a standard-path file with a missing or a wrong
    # record (changed on disk after hop 3 returned) refuses to mark it complete
    from utils.step1_sampler import Step1SamplerError as _E
    for tag, edit in (("q3_h2_norec", lambda d: d.pop("step1_sampler", None)),
                      ("q3_h2_badrec", lambda d: d.__setitem__(
                          "step1_sampler", dict(d["step1_sampler"], sampler_seed=12)))):
        with _iso(tag) as wd:
            hop3, exc = _hop2_run(fx, cfgp, wd, os.path.join(wd, "alt.json"), edit_std=edit)
            check(isinstance(exc, _E) and "not marked complete" in str(exc), "W-final-refuses",
                  f"{tag}: {type(exc).__name__}: {exc}")
            check(std().get("status") != "complete", "W-final-refuses",
                  f"{tag}: {json.dumps(std())[:300]}")
            check(not _complete_without_record(wd), "W-no-complete-without-record",
                  str(_complete_without_record(wd)))


def _hop2_run(fx, cfgp, wd, output_config, edit_std=None, extra=()):
    """run_bayesian_optimization (hop 2) under the test stub, through the real hop 3
    (_ow_real) and the real study body. The coordinator class and the coverage DB writer are
    stubbed; the TRSE path does not exist. `edit_std(d)` may change the standard-path file after
    hop 3 returned; `extra` adds (object, name, value) patches. Returns (hop3 info, exception)."""
    import window_optimizer as wo
    import database_system
    hop3 = {}

    class _Coord:
        def __init__(self, *a, **k):
            pass

        def optimize_window(self, **kw):
            kw.pop("output_file", None)
            c, e = _ow_real(fx, kw)
            hop3["exc"] = e
            if not isinstance(e, _Reached):
                raise e
            p = os.path.join(os.getcwd(), CFG)
            d = json.load(open(p))
            hop3["std_at_return"] = dict(d)
            if edit_std is not None:
                edit_std(d)
                json.dump(d, open(p, "w"), indent=2)
            return c["saved"]

    class _DB:
        def __init__(self, *a, **k):
            pass

        def update_exhaustive_progress(self, *a, **k):
            pass
    patches = [(wo, "MultiGPUCoordinator", _Coord), (wo, "COORDINATOR_AVAILABLE", True),
               (database_system, "DistributedPRNGDatabase", _DB)] + list(extra)
    saved = [(o, n, getattr(o, n, None)) for o, n, _ in patches]
    for o, n, v in patches:
        setattr(o, n, v)
    exc = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            wo.run_bayesian_optimization(
                lottery_file=fx, trials=4, output_config=output_config, seed_count=1000,
                use_range_miner=True, derived_anchor_domain=True, anchor_holdout_guard=True,
                step1_objective="screen_hits", screen_config=cfgp, enable_pruning=True,
                step1_sampler=RANDOM, step1_sampler_seed=11,
                trse_context_file=os.path.join(wd, "none_trse.json"))
    except Exception as e:                                          # noqa: BLE001
        exc = e
    finally:
        for o, n, v in saved:
            setattr(o, n, v)
    return hop3, exc


_DEFAULT_RESUME_CHILD = r'''
import contextlib, io, json, os, re, sys, time, importlib.util
root, wd, fx, src = sys.argv[1:5]
if src != "LIVE":
    sys.path.insert(0, src)
sys.path.insert(1, root)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.makedirs(os.path.join(wd, "optuna_studies"), exist_ok=True)
os.chdir(wd)
import optuna
import window_optimizer_bayesian as wob
wob._OPTUNA_STORAGE_BASE = wd
from window_optimizer import SearchBounds
outd = {"file": wob.__file__}
# [Q6 s134b, Beta X-STEP1-RESUME R2 Q6] the R2 progress fields (Q1 s132a trial
# accounting) are the only DECLARED file difference from the frozen comparator. Each
# is lifted out of the file text (its whole line) and returned separately, so the
# byte comparison covers everything else and the parent asserts their real values.
DECL = ("trial_count_scope", "attempted_trials", "study_completed_trials",
        "study_finished_trials_before_run")
# [s135a, Beta X-STEP1-RESUME R3 Finding 2] only the immediate top-level keys: the files
# are written with indent=2, so a top-level key sits at exactly two spaces. A nested key of
# the same name (e.g. best_params.attempted_trials) stays in the byte comparison.
_DECL_RE = re.compile(r'\n  "(' + "|".join(DECL) + r')": ("[^"\n]*"|[^,\n]*),')
# [B123] the top-level fields about the published generation and the latest attempted trial
# are the other DECLARED difference. They are lifted out only from a file whose text is exactly
# json.dump(indent=2) of its content, so the byte comparison still covers everything else
# (window fields, best_*, best_params), and the parent asserts their values.
B123 = ("published_generation_id", "published_artifact_sha256", "published_sidecar_sha256",
        "published_trials", "this_run_contributed_survivors", "window_fields_describe",
        "latest_trial")
b123 = {}
def files():
    d, prog = {}, {}
    b123.clear()
    for n in sorted(os.listdir(wd)):
        p = os.path.join(wd, n)
        if os.path.isfile(p):
            b = open(p, "rb").read().decode()
            # the two wall-clock stamps are the only values allowed to differ
            b = re.sub(r'"(last_updated|completed_at)": "[^"]*"', r'"\1": "T"', b)
            found = {m.group(1): json.loads(m.group(2)) for m in _DECL_RE.finditer(b)}
            if found:
                prog[n] = found
                b = _DECL_RE.sub("", b)
            if n == "optimal_window_config.json":
                j = json.loads(b)
                if json.dumps(j, indent=2) == b:
                    b123.update({k: j.pop(k) for k in B123 if k in j})
                    b = json.dumps(j, indent=2)
            d[n] = b
    return d, prog
# [B123, Beta X-B123-SETTINGS R1 Q8] what the fixture's own last objective call was given and
# returned: the whole latest_trial record is compared with it, never with the file's own values.
last = {}
def fixture_result(config):
    n = (config.offset % 7) + 1
    last.clear()
    last.update({k: getattr(config, k) for k in (
        "window_size", "offset", "skip_min", "skip_max", "forward_threshold",
        "reverse_threshold")}, sessions=list(config.sessions), forward_count=1, reverse_count=1,
        bidirectional_count=n, score=float(n))
    return wob.OptimizationResult(config=config, forward_count=1, reverse_count=1,
                                  bidirectional_count=n)
def latest_want(st):
    t = st.trials[-1]
    return {"trial_number": t.number, "state": "COMPLETE", "params": dict(t.params), **last}
def run(trials, **kw):
    seen = []
    b = SearchBounds(); b.min_window_size, b.max_window_size = 6, 50
    def f(config, optuna_trial=None):
        seen.append([config.window_size, config.offset, list(config.sessions)])
        return fixture_result(config)
    time.sleep(1.1)
    with contextlib.redirect_stdout(io.StringIO()):
        r = wob.OptunaBayesianSearch(n_startup_trials=3, seed=11).search(
            f, b, trials, wob.ResultScorer(), trse_context_file=os.path.join(wd, "none.json"), **kw)
    name = r["optuna_study"]["study_name"]
    st = optuna.load_study(study_name=name, storage=f"sqlite:///{wd}/optuna_studies/{name}.db")
    fs, prog = files()
    return name, {"study": name, "seen": seen, "strategy": r["strategy"], "sampler": r["sampler"],
                  "best": r["best_score"], "study_attrs": st.user_attrs,
                  "trial_attrs": [sorted(t.user_attrs) for t in st.trials],
                  "n": len(st.trials), "files": fs, "progress": prog, "b123": dict(b123),
                  "latest_want": latest_want(st)}
name, outd["fresh"] = run(3)
_, outd["named"] = run(6, resume_study=True, study_name=name)
# [s127b RISK 3, attack s126c RISK 3] the automatic (unnamed) resume is REFUSED and named:
# the fresh study records no dataset / PRNG / seed-range identity, so the auto-pick must
# not adopt it. HEAD (the pre-fix oracle) still resumes; the live child reports the refusal.
try:
    _, outd["auto"] = run(8, resume_study=True, study_name="")
except Exception as e:                                          # noqa: BLE001
    outd["auto"] = {"refused": type(e).__name__, "msg": str(e)[:300],
                    "studies": sorted(n[:-3] for n in
                                      os.listdir(os.path.join(wd, "optuna_studies")))}
# fix pass 3 (attack s92x M7): the REAL default entrypoint a default run builds, unseeded TPE
# (BayesianOptimization over OptunaBayesianSearch(seed=None)), fresh and named resume.
# Its trial parameters come from an unseeded RNG; everything else is compared.
def shape(fs):
    d = {}
    for n, b in fs.items():
        try:
            j = json.loads(b)
            d[n] = sorted(j) if isinstance(j, dict) else type(j).__name__
        except Exception:
            d[n] = "text"
    return d
def run_bo(trials, **kw):
    from window_optimizer import BayesianOptimization
    b = SearchBounds(); b.min_window_size, b.max_window_size = 6, 50
    def f(config, optuna_trial=None):
        return fixture_result(config)
    time.sleep(1.1)
    with contextlib.redirect_stdout(io.StringIO()):
        r = BayesianOptimization(n_initial=3, enable_pruning=False, n_parallel=1).search(
            f, b, trials, wob.ResultScorer(), trse_context_file=os.path.join(wd, "none.json"), **kw)
    name = r["optuna_study"]["study_name"]
    st = optuna.load_study(study_name=name, storage=f"sqlite:///{wd}/optuna_studies/{name}.db")
    fs, prog = files()
    cfg = json.loads(fs.get("optimal_window_config.json", "{}"))
    return name, {"strategy": r["strategy"], "sampler": r["sampler"],
                  "study_attrs": st.user_attrs,
                  "trial_attrs": [sorted(t.user_attrs) for t in st.trials],
                  "n": len(st.trials), "shape": shape(fs),
                  "cfg_status": cfg.get("status"), "cfg_keys": sorted(cfg),
                  "progress": prog, "b123": dict(b123), "latest_want": latest_want(st)}
for n in os.listdir(wd):
    if os.path.isfile(os.path.join(wd, n)):
        os.remove(os.path.join(wd, n))
name, outd["bo_fresh"] = run_bo(3)
_, outd["bo_named"] = run_bo(5, resume_study=True, study_name=name)
os.write(1, ("RESULT " + json.dumps(outd) + "\n").encode())
'''


def _dres_progress(attempted, study_completed, before_run):
    """[Q6 s134b] the R2 progress fields' values for a run that adds `attempted` trials
    (none pruned) to a study holding `before_run` finished trials."""
    return {"trial_count_scope": "this_run", "attempted_trials": attempted,
            "study_completed_trials": study_completed,
            "study_finished_trials_before_run": before_run}


def _dres_b123(part, h, l, label):
    """[B123] No generation is published in this root, so the file claims none; the latest
    attempted trial is the study's last, and its whole record (score, sampled parameters, resolved
    settings, counts; no key more or less) is what the fixture ran. The comparator has none of it
    (or, once landed, all)."""
    want = {"published_generation_id": None, "published_artifact_sha256": None,
            "published_sidecar_sha256": None, "published_trials": [],
            "this_run_contributed_survivors": False,
            "window_fields_describe": "best_trial_of_study_not_published"}
    got = dict(l["b123"])
    latest = got.pop("latest_trial", None)
    check(got == want and set(h["b123"]) in (set(), set(l["b123"])), label,
          f"{part}: b123 live={got} head={sorted(h['b123'])} want={want}")
    check(latest == l["latest_want"] and latest["trial_number"] == l["n"] - 1, label,
          f"{part}: latest_trial={latest} want={l['latest_want']} n={l['n']}")


def gate_default_resume(fx):
    """Q1 (d), Q3 (d): a default TPE study, fresh, named resume and automatic resume: trials,
    study and trial user attributes, sampler record and every file in the run folder
    (optimal_window_config.json byte for byte, the two wall-clock stamps masked) identical
    with pristine HEAD's code."""
    hs = os.path.join(SCRATCH, "head_res")
    os.makedirs(hs, exist_ok=True)
    for rel in ("window_optimizer.py", "window_optimizer_bayesian.py"):
        src = subprocess.check_output(["git", "-C", ROOT, "show", f"{base_commit()}:{rel}"]).decode()
        open(os.path.join(hs, rel), "w").write(src)
    child = os.path.join(SCRATCH, "default_resume_child.py")
    open(child, "w").write(_DEFAULT_RESUME_CHILD)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    live_src = os.environ.get("S90D_MUT_BAYES") or "LIVE"

    def run(args):
        src, wd = args
        shutil.rmtree(wd, ignore_errors=True)
        p = subprocess.run([sys.executable, "-u", child, ROOT, wd, fx, src],
                           capture_output=True, text=True, timeout=600, env=env)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        check(p.returncode == 0 and line, "DRES-ran", f"{src}: {p.stderr[-800:]}")
        return json.loads(line[-1][7:])
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        head, live = ex.map(run, ((hs, os.path.join(SCRATCH, "dres_head")),
                                  (live_src, os.path.join(SCRATCH, "dres_live"))))
    check(head["file"].startswith(hs) and not live["file"].startswith(hs), "DRES-which-code",
          f"{head['file']} {live['file']}")
    # [s120a option i] --trials is the trials a run ADDS to the study. Fresh runs are
    # unchanged from HEAD; the two resume runs now GROW the study (named: 3+6=9, auto:
    # 9+8=17) instead of topping it up to the per-run budget (named: 6, auto: 8). HEAD is
    # the oracle for the old numbers; live must hit the new ones, with the first head-n
    # trials byte-identical (same seed, same history -> same suggestions).
    for part, old_n, new_n, adds in (("fresh", 3, 3, 3), ("named", 6, 9, 6)):
        h, l = head[part], live[part]
        check(h["n"] == old_n and l["n"] == new_n, "DRES-ran",
              f"{part} head={h['n']} live={l['n']} (old={old_n} new={new_n})")
        # [s120a option i] named: live's first len(h["seen"]) trials were sampled from the
        # SAME TPE history as head's, so they must match exactly (h["seen"] is this run's
        # objective calls, not the study total).
        if part == "named":
            check(l["seen"][:len(h["seen"])] == h["seen"], "DRES-prefix-identical",
                  f"{part}: trials head={h['seen']} live={l['seen']}")
        check(l["study_attrs"] == h["study_attrs"], "DRES-identical", f"{part}: study attrs")
        check(l["trial_attrs"][:h["n"]] == h["trial_attrs"], "DRES-identical",
              f"{part}: trial attrs head={h['trial_attrs']} live={l['trial_attrs']}")
        check(l["sampler"] == h["sampler"] and l["strategy"] == h["strategy"] == DEFAULT,
              "DRES-identical", part)
        check(l["best"] >= h["best"], "DRES-identical",
              f"{part}: a resume adds trials, so the best value cannot fall "
              f"({h['best']} -> {l['best']})")
        if part == "fresh":
            check(h["seen"] == l["seen"] and h["n"] == l["n"], "DRES-identical",
                  f"{part}: fresh trials must match HEAD exactly")
            # [Q6 s134b, Beta R2 Q6] the declared progress fields carry their real values;
            # the comparator lacks them (or, once landed, carries the same values)
            _want = {CFG: _dres_progress(3, 3, 0)}
            check(l["progress"] == _want, "DRES-progress-values",
                  f"{part}: live={l['progress']} want={_want}")
            check(h["progress"] in ({}, l["progress"]), "DRES-progress-values",
                  f"{part}: head={h['progress']}")
            check(CFG in h["files"] and h["files"] == l["files"], "DRES-files-identical",
                  f"{part}: head={json.dumps(h['files'])[:500]} live={json.dumps(l['files'])[:500]}")
        _dres_b123(part, h, l, "DRES-b123-values")
    # [s127b RISK 3, attack s126c RISK 3] the automatic (unnamed) resume is now REFUSED and
    # named: HEAD's oracle still resumes (n=8), while live refuses with
    # Step1AutopickRefusal naming the study — the behaviour the fix removes. No new study is
    # created and the named study's trial count stays at 9 (3 fresh + 6 named).
    h_auto, l_auto = head["auto"], live["auto"]
    check(h_auto["n"] == 8, "DRES-auto-refused", f"head auto n={h_auto['n']} (oracle: 8)")
    check(l_auto.get("refused") == "Step1AutopickRefusal"
          and live["fresh"]["study"] in l_auto.get("msg", ""),
          "DRES-auto-refused",
          f"the live auto-pick was not refused naming {live['fresh']['study']}: {l_auto}")
    check(l_auto.get("studies") == [live["fresh"]["study"]], "DRES-auto-refused",
          f"the refused auto-pick left {l_auto.get('studies')} — no new study may exist")
    # fix pass 3 (attack s92x M7): the real unseeded default entrypoint.
    # [s120a option i] bo_named adds 5 to the fresh 3 (total 8); HEAD topped up to 5.
    for part, h_n, l_n in (("bo_fresh", 3, 3), ("bo_named", 5, 8)):
        h, l = head[part], live[part]
        # [Q6 s134b, Beta R2 Q6] declared progress values, asserted before the
        # unseeded comparison (which sees the files with those fields lifted out)
        # bo_fresh adds 3 to an empty study; bo_named adds 5 to the fresh 3 (total 8)
        _want = {CFG: _dres_progress(*{"bo_fresh": (3, 3, 0), "bo_named": (5, 8, 3)}[part])}
        check(l["progress"] == _want, "DRES-unseeded-progress-values",
              f"{part}: live={l['progress']} want={_want}")
        check(h["progress"] in ({}, l["progress"]), "DRES-unseeded-progress-values",
              f"{part}: head={h['progress']}")
        check(h["n"] == h_n and l["n"] == l_n and l["sampler"].get("sampler_seed") is None,
              "DRES-ran", f"{part} head={h['n']} live={l['n']} ({h_n}/{l_n}) {h['sampler']}")
        check(l["study_attrs"] == h["study_attrs"] and l["trial_attrs"][:h["n"]] == h["trial_attrs"],
              "DRES-unseeded-identical",
              f"{part}: attrs head={h['study_attrs']} live={l['study_attrs']}")
        check(l["sampler"] == h["sampler"] and l["strategy"] == h["strategy"] == DEFAULT,
              "DRES-unseeded-identical", f"{part}: {h['sampler']} {l['sampler']}")
        check(l["shape"] == h["shape"] and l["cfg_status"] == l["cfg_status"] == "complete"
              and l["cfg_keys"] == h["cfg_keys"], "DRES-unseeded-identical",
              f"{part}: head={h['shape']} live={l['shape']}")
        _dres_b123(part, h, l, "DRES-b123-values")


# ---------------------------------------------------------------- mutants ---------
# ---------------------------------------------------------------- fix pass 5 (s92i) ----------
class _InjJson:
    """A stand-in for window_optimizer_bayesian's json module: while armed, dump() fails with an
    OSError, after writing half of the text ('partial') or nothing ('oserror')."""
    def __init__(self, real, mode):
        self.real, self.mode, self.armed, self.fired = real, mode, False, 0

    def dump(self, obj, f, **k):
        if self.armed:
            self.fired += 1
            if self.mode == "partial":
                t = self.real.dumps(obj, **k)
                f.write(t[:len(t) // 2])
                f.flush()
            raise OSError(28, "s92i injected write failure")
        return self.real.dump(obj, f, **k)

    def __getattr__(self, n):
        return getattr(self.real, n)


def gate_cfg_once(fx):
    """Beta R2 Finding 1: the complete standard-path config is published once; an alternate
    --output's finalize is an atomic replace, so a failed write leaves the earlier valid file."""
    import glob
    import stat
    import window_optimizer_bayesian as wob
    cfgp = screen_cfg_file()

    def std():
        return json.load(open(os.path.join(os.getcwd(), CFG)))
    for mode in ("partial", "oserror"):
        for which in ("std", "alt"):
            with _iso(f"q5_{which}_{mode}") as wd:
                inj = _InjJson(wob._patch_json, mode)
                real_fin = wob.finalize_incremental_output
                fin_calls = []

                def fin(*a, **k):
                    fin_calls.append(k.get("expected_sampler_record"))
                    inj.armed = True                 # the injection is AT the finalize's write
                    try:
                        return real_fin(*a, **k)
                    finally:
                        inj.armed = False
                out_cfg = CFG if which == "std" else os.path.join(wd, "elsewhere", "alt.json")
                os.makedirs(os.path.join(wd, "elsewhere"), exist_ok=True)
                hop3, exc = _hop2_run(fx, cfgp, wd, out_cfg,
                                      extra=[(wob, "_patch_json", inj),
                                             (wob, "finalize_incremental_output", fin)])
                tag = f"{which}/{mode}"
                check(isinstance(hop3.get("exc"), _Reached), "CFG-ran",
                      f"{tag}: hop 3 {hop3} {type(exc).__name__}: {exc}")
                try:
                    d = std()
                except Exception as e:                              # noqa: BLE001
                    d = None
                    bad = f"{type(e).__name__}: {e}"
                if which == "std":
                    check(not fin_calls and exc is None, "CFG-once-std",
                          f"{tag}: {len(fin_calls)} second write(s); {type(exc).__name__}: {exc}")
                    check(d is not None, "CFG-std-valid", f"{tag}: {bad if d is None else ''}")
                    check(d.get("status") == "complete"
                          and d.get("step1_sampler", {}).get("strategy") == RANDOM
                          and d["step1_sampler"].get("sampler_seed") == 11
                          and "agent_metadata" in d, "CFG-std-valid", f"{tag}: {json.dumps(d)[:300]}")
                else:
                    check(len(fin_calls) == 1 and inj.fired == 1 and isinstance(exc, OSError)
                          and "s92i injected" in str(exc), "CFG-alt-injected",
                          f"{tag}: calls={len(fin_calls)} fired={inj.fired} "
                          f"{type(exc).__name__}: {exc}")
                    check(d is not None, "CFG-alt-valid", f"{tag}: the earlier file is gone: "
                          f"{bad if d is None else ''}")
                    check(d.get("status") == "in_progress"
                          and d.get("step1_sampler") == fin_calls[0], "CFG-alt-valid",
                          f"{tag}: {json.dumps(d)[:300]}")
                    a = json.load(open(out_cfg))
                    check(a.get("step1_sampler") == fin_calls[0], "CFG-alt-valid",
                          f"{tag}: alternate output {json.dumps(a)[:300]}")
                    left = glob.glob(os.path.join(wd, "*.s1s.tmp"))
                    check(not left, "CFG-alt-no-temp", f"{tag}: temp files left {left}")
                check(not _complete_without_record(wd), "CFG-no-complete-without-record",
                      f"{tag}: {_complete_without_record(wd)}")
    # the atomic finalize, success: complete, permission bits kept, no temp file
    with _iso("q5_unit") as wd:
        good = {"strategy": RANDOM, "sampler_class": "RandomSampler", "sampler_seed": 3}
        json.dump({"status": "in_progress", "step1_sampler": good}, open(CFG, "w"))
        os.chmod(CFG, 0o640)
        with contextlib.redirect_stdout(io.StringIO()):
            wob.finalize_incremental_output(None, CFG, expected_sampler_record=good)
        d = json.load(open(CFG))
        check(d.get("status") == "complete" and d.get("step1_sampler") == good, "CFG-atomic-ok",
              json.dumps(d))
        check(stat.S_IMODE(os.stat(CFG).st_mode) == 0o640, "CFG-atomic-ok",
              oct(stat.S_IMODE(os.stat(CFG).st_mode)))
        check(not glob.glob(os.path.join(wd, "*.tmp")), "CFG-alt-no-temp", str(os.listdir(wd)))


def gate_fallback_name(fx):
    """Beta R2 Q1: the n_parallel > 1 route's automatic fallback never takes an existing store's
    name, so a tagged study it skipped is never handed to TPE workers."""
    import optuna
    import window_optimizer_integration_final as wif
    src = getattr(wif, "__mutated_source__", None)
    if src is None:
        src = open(os.path.join(ROOT, "window_optimizer_integration_final.py")).read()
    base_src = subprocess.check_output(
        ["git", "-C", ROOT, "show", f"{base_commit()}:window_optimizer_integration_final.py"]).decode()
    with _iso("q5_fallback") as wd:
        sd = os.path.join(wd, "optuna_studies")
        rnd = _study_run(_bo_random(5), fx, 1, [])["optuna_study"]["study_name"]
        T = int(rnd.rsplit("_", 1)[1])
        # the next name is taken too: a healthy store that holds no study of its name
        optuna.create_study(storage=f"sqlite:///{sd}/{rnd}_1.db", study_name="another")
        before = _dir_state(sd)
        n_rnd = _ncomplete(_iso_load(wd, rnd))
        name, err, n = _run_route(src, wd, True, "",
                                  clock=types.SimpleNamespace(time=lambda: T + 0.4))
        check(name not in (rnd, f"{rnd}_1") and name + ".db" not in before, "FBN-fresh-name",
              f"fixed clock {T}: the route took {name}; existing {sorted(before)}")
        check(name == f"{rnd}_2" and err is None and n == 0, "FBN-fresh-name",
              f"{name} {err} {n}")
        after = _dir_state(sd)
        check(all(after.get(k) == v for k, v in before.items()), "FBN-tagged-untouched",
              f"changed {[k for k, v in before.items() if after.get(k) != v]}")
        # a worker's trial (the partition worker loads the route's name) goes to the new study
        st = optuna.load_study(study_name=name, storage=f"sqlite:///{sd}/{name}.db")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        st.optimize(lambda t: float(t.suggest_int("window_size", 6, 50)), n_trials=1)
        check(_ncomplete(_iso_load(wd, rnd)) == n_rnd
              and _dir_state(sd)[rnd + ".db"] == before[rnd + ".db"], "FBN-tagged-untouched",
              f"the tagged study {rnd} changed")
    # no clash: exactly f66b534's name, for the fallback and for the fresh branch
    got = {}
    for which, s in (("live", src), ("base", base_src)):
        for rs in (True, False):
            with _iso(f"q5_fb_{which}_{rs}") as wd:
                name, err, n = _run_route(s, wd, rs, "",
                                          clock=types.SimpleNamespace(time=lambda: 1700000000.7))
                got[(which, rs)] = (name, err, n, sorted(os.listdir(os.path.join(wd, "optuna_studies"))))
    for rs in (True, False):
        check(got[("live", rs)] == got[("base", rs)]
              and got[("live", rs)][0] == "window_opt_1700000000", "FBN-default-name",
              f"resume_study={rs}: live {got[('live', rs)]} base {got[('base', rs)]}")


_NAMED_PF_CHILD = r"""
import importlib.util, json, os, sys, traceback
root, scratch, fx, src, wd, name, npar = sys.argv[1:8]
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["S90D_SCRATCH"] = scratch
spec = importlib.util.spec_from_file_location(
    "_s92i_t", os.path.join(root, "tests", "test_step1_random_screen.py"))
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
if src != "LIVE":
    sys.path.insert(0, src)
import multiprocessing
import window_optimizer_bayesian as wob, window_optimizer_integration_final as wif
import utils.step1_sampler as s1
class _Workers(Exception):
    pass
def _no_workers(*a, **k):
    raise _Workers("a partition worker would have started")
multiprocessing.Process = _no_workers
multiprocessing.get_context = lambda *a, **k: (_ for _ in ()).throw(_Workers("get_context"))
calls = []
for fn in ("default_resume_pick", "read_study_identity", "resume_identity_conflict"):
    real = getattr(s1, fn)
    def spy(*a, _r=real, _n=fn, **k):
        calls.append(_n)
        return _r(*a, **k)
    setattr(s1, fn, spy)
os.chdir(wd)
wob._OPTUNA_STORAGE_BASE = wd
p = os.path.join(wd, "optuna_studies", name + ".db")
size0 = os.path.getsize(p)
cap, exc = t._ow_capture(dict(dataset_path=fx, seed_start=0, seed_count=1000, max_iterations=4,
                              resume_study=True, study_name=name, n_parallel=int(npar)), cwd=wd)
frames = [f.name for f in traceback.extract_tb(exc.__traceback__)
          if f.filename == wif.__file__] if exc is not None else []
outd = {"exc": type(exc).__name__, "msg": str(exc).splitlines()[0][:200] if exc else "",
        "frames": frames, "calls": calls, "dispatched": cap["optimize"] is not None,
        "size0": size0, "size1": os.path.getsize(p), "wif": wif.__file__}
os.write(1, ("RESULT " + json.dumps(outd) + "\n").encode())
"""


def gate_named_preflight(fx):
    """Beta R2 Finding 2 (evidence limit; records base behaviour, changes nothing): a NAMED
    resume of a store that exists but cannot be read stops in optimize_window's earlier
    preflight, on both routes, as at f66b534, before the new selector is reached."""
    import sqlite3
    hs = os.path.join(SCRATCH, "head_npf")
    os.makedirs(hs, exist_ok=True)
    for rel in ("window_optimizer.py", "window_optimizer_bayesian.py",
                "window_optimizer_integration_final.py"):
        open(os.path.join(hs, rel), "w").write(subprocess.check_output(
            ["git", "-C", ROOT, "show", f"{base_commit()}:{rel}"]).decode())
    live_src = os.environ.get("S90D_MUT_WIF") or "LIVE"
    child = os.path.join(SCRATCH, "named_pf_child.py")
    open(child, "w").write(_NAMED_PF_CHILD)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    with _iso("q5_named_pf") as wd:
        sd = os.path.join(wd, "optuna_studies")
        rnd = _study_run(_bo_random(5), fx, 1, [])["optuna_study"]["study_name"]
        rpath = os.path.join(sd, rnd + ".db")
        runs = []
        for which, s in (("base", hs), ("live", live_src)):
            for npar in (1, 2):
                runs.append((which, s, npar, "locked", rnd))
                z = f"window_opt_zero_{which}_{npar}"
                open(os.path.join(sd, z + ".db"), "wb").close()
                runs.append((which, s, npar, "zero", z))
        before = _dir_state(sd)[rnd + ".db"]
        holder = sqlite3.connect(rpath, timeout=0, isolation_level=None)
        holder.execute("BEGIN EXCLUSIVE")

        def one(r):
            which, s, npar, case, name = r
            p = subprocess.run([sys.executable, "-u", child, ROOT, SCRATCH, fx, s, wd, name,
                                str(npar)], capture_output=True, text=True, timeout=600, env=env)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            check(p.returncode == 0 and line, "NPF-ran", f"{r}: {p.stderr[-800:]}")
            return (which, npar, case), json.loads(line[-1][7:])
        try:
            with cf.ThreadPoolExecutor(max_workers=4) as ex:
                res = dict(ex.map(one, runs))
            check(holder.in_transaction, "NPF-holder", "the holder lost its transaction")
            probe = sqlite3.connect(rpath, timeout=0)
            try:
                probe.execute("SELECT count(*) FROM studies").fetchone()
                raise GateFail("[NPF-holder] the holder no longer holds its EXCLUSIVE lock")
            except sqlite3.OperationalError:
                pass
            finally:
                probe.close()
        finally:
            if holder.in_transaction:
                holder.execute("ROLLBACK")
            holder.close()
        global _NPF_RESULT
        _NPF_RESULT = res
        for npar in (1, 2):
            for case in ("locked", "zero"):
                b, l = res[("base", npar, case)], res[("live", npar, case)]
                tag = f"n_parallel={npar} {case}"
                check(b["wif"].startswith(hs) and not l["wif"].startswith(hs), "NPF-which-code",
                      f"{tag}: {b['wif']} {l['wif']}")
                for d, w in ((b, "base"), (l, "live")):
                    check(d["exc"] not in ("NoneType", "_Reached", "_Workers")
                          and not d["dispatched"], "NPF-no-dispatch", f"{tag} {w}: {d}")
                    check(d["frames"] and "preflight" in " ".join(d["frames"]), "NPF-preflight",
                          f"{tag} {w}: {d['frames']}")
                check(not l["calls"], "NPF-before-selector", f"{tag}: live called {l['calls']}")
                check((l["exc"], l["msg"], l["frames"], l["size1"] - l["size0"])
                      == (b["exc"], b["msg"].replace(b["wif"], l["wif"]), b["frames"],
                          b["size1"] - b["size0"]), "NPF-same-as-base",
                      f"{tag}: base {b} live {l}")
                if case == "locked":
                    check("locked" in l["msg"], "NPF-preflight", f"{tag}: {l['msg']}")
        check(_dir_state(sd)[rnd + ".db"] == before, "NPF-locked-unchanged",
              "the locked store changed")
        for k in sorted(res):
            d = res[k]
            out(f"   NPF {k}: {d['exc']}: {d['msg'][:90]} | frames {d['frames'][-2:]} | "
                f"size {d['size0']}->{d['size1']} | selector calls {d['calls']}")


_NPF_RESULT = None


MUTANTS = {
    # [s129b, attack s128b RISK 2] strict mutants for the identity plumbing
    "P1": ("window_optimizer_bayesian.py", "G-RISK2-PLUMB", "R2-fresh-records",
           "    return getattr(search_obj, _STUDY_IDENTITY_SEAM, None)\n",
           "    return _MUT_HIT() or None\n"),
    "P2": ("window_optimizer_integration_final.py", "G-RISK2-PLUMB", "R2-fresh-records",
           "        if not _np2_complete and getattr(strategy, 'optuna_search', None) is not None:\n",
           "        if _MUT_HIT() and not _np2_complete and getattr(strategy, 'optuna_search', None) is not None:\n"),
    "P3": ("window_optimizer_bayesian.py", "G-RISK2-PLUMB", "R2-random-records",
           "               study_identity: dict = None) -> Dict:   # [RISK-2 s129b]\n"
           "        from optuna.samplers import RandomSampler\n",
           "               study_identity: dict = None) -> Dict:   # [RISK-2 s129b]\n"
           "        self._step1_study_identity = _MUT_HIT() or None\n"
           "        from optuna.samplers import RandomSampler\n"),
    "R1": ("utils/step1_sampler.py", "G-LABEL", "LABEL-unit-class",
           "        if type(sampler) is not expected_cls:\n",
           "        if type(sampler) is not expected_cls and _MUT_HIT():\n"),
    "R2": ("window_optimizer_bayesian.py", "G-LABEL", "LABEL-run-opt",
           "        _s1s_check_label(sampler, sampler_metadata)\n",
           "        _MUT_HIT()\n"),
    "R3": ("utils/step1_sampler.py", "G-HOP3", "HOP3-not-screen",
           '    if step1_objective == "bidirectional_count":\n',
           '    if step1_objective == "bidirectional_count" and _MUT_HIT():\n'),
    "R4": ("utils/step1_sampler.py", "G-HOP2", "HOP2-seed",
           "        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:\n",
           "        if _MUT_HIT():\n"),
    "R5": ("utils/step1_sampler.py", "G-RANDOM-ARM", "ARM-entrypoint",
           "    cls = SAMPLER_ENTRYPOINTS[name]\n",
           "    _MUT_HIT(); cls = SAMPLER_ENTRYPOINTS[STEP1_SAMPLER_DEFAULT]\n"),
    "R6": ("utils/step1_sampler.py", "G-HOP2", "HOP2-resume",
           "    if resume_study:\n", "    if resume_study and _MUT_HIT():\n"),
    "R7": ("window_optimizer_integration_final.py", "G-ORDER", "ORDER-guard",
           "        if _s1_sampler != 'optuna_bayesian':\n            # [STEP1 SAMPLER] placed",
           "        if _s1_sampler != 'optuna_bayesian' or True:\n            # [STEP1 SAMPLER] placed"),
    "R8": ("window_optimizer_integration_final.py", "G-HOP3", "HOP3-not-screen",
           "        if _s1s_why:\n            raise _S1SamErr(f\"step1_sampler={_s1_sampler!r} refused",
           "        if _s1s_why and _MUT_HIT():\n            raise _S1SamErr(f\"step1_sampler={_s1_sampler!r} refused"),
    "R9": ("window_optimizer.py", "G-CLI", "CLI-not-screen",
           "        if _s1s_why:\n            parser.error(",
           "        if _s1s_why and _MUT_HIT():\n            parser.error("),
    "R10": ("window_optimizer_bayesian.py", "G-DEFAULT-OBJ", "DEF-obj-identical",
            "                multivariate=True   # S119\n",
            "                multivariate=bool(_MUT_HIT())   # S119\n"),
    "R11": ("window_optimizer.py", "G-DEFAULT-CLI", "DEF-cli-identical",
            'parser.error(f"--step1-objective {args.step1_objective} needs --screen-config")',
            'parser.error(f"--step1-objective {args.step1_objective} needs --screen-config" + " MUTATED" + str(_MUT_HIT() or ""))'),
    "R12": ("window_optimizer_integration_final.py", "G-ORDER", "ORDER-one",
            "            if _s1_screen_cfg is not None:\n                # [STEP1 CHEAP SCREEN] resolved once",
            "            if _s1_screen_cfg is not None:\n                _s1s_build(_s1_sampler, step1_sampler_seed, None)  # moved\n                # [STEP1 CHEAP SCREEN] resolved once"),
    # ---- fix pass 1 (s90df): the attack's surviving mutants, and one per fix
    "A1": ("window_optimizer_integration_final.py", "G-OW-RANDOM", "OW-post-check",
           "                _s1s_rec = _s1s_run_record(results, _s1_sampler, step1_sampler_seed)\n",
           "                _s1s_rec = results.get('sampler') if not _MUT_HIT() else None\n"),
    "A2": ("utils/step1_sampler.py", "G-HOP2", "HOP2-seed-negative",
           "        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:\n",
           "        if isinstance(seed, bool) or not isinstance(seed, int) or (seed < 0 and _MUT_HIT()):\n"),
    "A4": ("utils/step1_sampler.py", "G-RANDOM-ARM", "ARM-carried",
           "               enable_pruning=inner.enable_pruning, n_parallel=inner.n_parallel)\n",
           "               enable_pruning=bool(_MUT_HIT()), n_parallel=1)\n"),
    "A7": ("window_optimizer.py", "G-RECORD", "RECORD-hop2",
           "        optimal_config['step1_sampler'] = _s1s_run_record(results, step1_sampler,\n"
           "                                                          step1_sampler_seed)\n",
           "        optimal_config['step1_sampler'] = results.get('sampler') or {\n"
           "            'strategy': step1_sampler, 'sampler_seed': step1_sampler_seed}\n"),
    "A9": ("window_optimizer_integration_final.py", "G-OW-RANDOM", "OW-seed",
           "            strategy.optuna_search = _s1s_build(_s1_sampler, step1_sampler_seed,\n",
           "            strategy.optuna_search = _s1s_build(_s1_sampler, 0 or _MUT_HIT() or 0,\n"),
    "F1": ("utils/step1_sampler.py", "G-HOP2", "HOP2-seed-max",
           "        if seed > STEP1_SAMPLER_SEED_MAX:\n",
           "        if seed > STEP1_SAMPLER_SEED_MAX and _MUT_HIT():\n"),
    "F5": ("utils/step1_sampler.py", "G-RECORD", "RECORD-missing",
           "    if not isinstance(rec, dict) or not rec:\n        raise",
           "    if not isinstance(rec, dict) or not rec:\n        return {'strategy': name, 'sampler_seed': seed, 'm': _MUT_HIT()}\n        raise"),
    "F6a": ("utils/step1_sampler.py", "G-LABEL", "LABEL-unit-seed",
            "        if not _seed_state_matches(sampler, rec_seed):\n",
            "        if not _seed_state_matches(sampler, rec_seed) and _MUT_HIT():\n"),
    "F6b": ("utils/step1_sampler.py", "G-LABEL", "LABEL-unit-subclass",
            "        if type(sampler) is not expected_cls:\n",
            "        if _MUT_HIT() or actual != expected_cls.__name__:\n"),
    "F6c": ("utils/step1_sampler.py", "G-LABEL", "LABEL-unit-unseeded",
            "        if label == STEP1_SAMPLER_RANDOM and (isinstance(rec_seed, bool)\n",
            "        if label == STEP1_SAMPLER_RANDOM and _MUT_HIT() and (isinstance(rec_seed, bool)\n"),
    "F8": ("utils/step1_sampler.py", "G-RECORD", "RECORD-config-file-backstop",
           "    if config_file:\n", "    if config_file and _MUT_HIT():\n"),
    "F9": ("window_optimizer_integration_final.py", "G-OW-RANDOM", "OW-reaches-search",
           "            if _s1_screen_cfg is not None:\n                # [STEP1 CHEAP SCREEN] resolved once",
           "            if _s1_screen_cfg is not None and (_MUT_HIT() or _s1_sampler == 'optuna_bayesian'):\n                # [STEP1 CHEAP SCREEN] resolved once"),
    "F10": ("window_optimizer_integration_final.py", "G-DEFAULT-OW", "DEFOW-identical",
            "'bayesian': BayesianOptimization(n_initial=3,",
            "'bayesian': BayesianOptimization(n_initial=(3 if _MUT_HIT() else 4),"),
    "F11": ("window_optimizer.py", "G-ABBREV", "ABBREV-kept",
            "    parser.add_argument('--optuna-sampler', dest='step1_sampler',",
            "    parser.add_argument('--step1-sampler' + ('' if _MUT_HIT() else ''), dest='step1_sampler',"),
    # ---- fix pass 2 (s92f): Beta X-RANDOM-SCREEN R1 Q1 and Q3, one per case
    "Q1a": ("window_optimizer_bayesian.py", "G-RESUME-ID", "RID-fresh-identity",
            "            _s1s_record_identity(study, sampler_metadata)\n",
            "            _MUT_HIT()\n"),
    "Q1b": ("window_optimizer_bayesian.py", "G-RESUME-ID", "RID-named-refused",
            "                    if _s1s_conflict and study_name:\n",
            "                    if _s1s_conflict and study_name and _MUT_HIT():\n"),
    # [s120a option i] credited aid changed: with the resume condition now
    # `_candidate_completed > 0`, a conflict-skip removed by this mutant makes the FIRST
    # automatic random resume (RID-same-seed-refused) take the random study; the gate
    # reds there, before RID-auto-skips is reached.
    "Q1c": ("window_optimizer_bayesian.py", "G-RESUME-ID", "RID-same-seed-refused",
            "                    if _s1s_conflict:\n                        print(",
            "                    if _s1s_conflict and _MUT_HIT():\n                        print("),
    "Q1d": ("utils/step1_sampler.py", "G-RESUME-ID", "RID-legacy-resume",
            "        if want is None:\n            return None\n",
            "        if want is None:\n            return None if _MUT_HIT() else 'mutant'\n"),
    "Q1e": ("utils/step1_sampler.py", "G-RESUME-ID", "RID-default-writes-nothing",
            "    if label == STEP1_SAMPLER_DEFAULT or label not in EXPECTED_SAMPLER_CLASS:\n",
            "    if (label == STEP1_SAMPLER_DEFAULT and _MUT_HIT()) or label not in EXPECTED_SAMPLER_CLASS:\n"),
    "Q1f": ("window_optimizer_bayesian.py", "G-DEFAULT-RESUME", "DRES-identical",
            "            _s1s_record_identity(study, sampler_metadata)\n",
            "            _s1s_record_identity(study, sampler_metadata); study.set_user_attr('m', bool(_MUT_HIT()))\n"),
    "Q1g": ("utils/step1_sampler.py", "G-RESUME-ID-NP", "RNP-named-refused",
            "        if have is not None:\n            raise Step1SamplerError(f\"resume of study {named!r}",
            "        if have is not None and _MUT_HIT():\n            raise Step1SamplerError(f\"resume of study {named!r}"),
    "Q1h": ("utils/step1_sampler.py", "G-RESUME-ID-NP", "RNP-auto-skips",
            "        if have is None:\n            return name\n",
            "        if _MUT_HIT() or True:\n            return name\n"),
    "Q1i": ("window_optimizer_integration_final.py", "G-RESUME-ID-NP", "RNP-route-named",
            "                _mp_study_name = _s1s_mp_pick(study_name, (), _s1s_mp_url)\n",
            "                _mp_study_name = _MUT_HIT() or study_name\n"),
    "Q3a": ("window_optimizer_bayesian.py", "G-Q3-WRITES", "W-provisional-record",
            "            if sampler_record is not None:\n                best_config[",
            "            if sampler_record is not None and _MUT_HIT():\n                best_config["),
    # fix pass 3: re-credited; since #9 the first check this mutant fails is hop 3's
    "Q3b": ("window_optimizer_bayesian.py", "G-Q3-WRITES", "W-hop3-in-progress",
            "        if _s1s_prov_record is None:\n            finalize_incremental_output(",
            "        if _s1s_prov_record is None or not _MUT_HIT():\n            finalize_incremental_output("),
    "Q3c": ("window_optimizer.py", "G-Q3-WRITES", "W-complete-after-check",
            "        _s1s_fin(None, \"optimal_window_config.json\",\n",
            "        _MUT_HIT() and _s1s_fin(None, \"optimal_window_config.json\",\n"),
    "Q3d": ("utils/step1_sampler.py", "G-Q3-WRITES", "W-finalize-refuses",
            "    if got != expected_record:\n",
            "    if got != expected_record and _MUT_HIT():\n"),
    "Q3e": ("window_optimizer_bayesian.py", "G-DEFAULT-RESUME", "DRES-files-identical",
            "            if sampler_record is not None:\n                best_config[",
            "            if sampler_record is not None or _MUT_HIT() is False:\n                best_config["),
    # ---- fix pass 3 (s92g, from attack s92x): the fixes, and the attack's surviving mutants
    # fix #1's file check off; fix pass 4 opens read-only, so a missing store is no longer
    # created but is unreadable, and the named missing study is refused: re-credited
    "G1": ("utils/step1_sampler.py", "G-RESUME-ID-NP", "RNP-legacy",               # fix #1 off
           "        except FileNotFoundError:\n            return STORE_ABSENT",
           "        except FileNotFoundError:\n            if _MUT_HIT():\n                return STORE_ABSENT"),
    "G2": ("utils/step1_sampler.py", "G-RESUME-ID", "RID-same-seed-refused",       # fix #2 off
           "    return (f\"the study records sampler identity {have!r} and this run is {label!r} \"\n",
           "    if (_MUT_HIT() or want is not None) and dict(have) == want:\n        return None\n"
           "    return (f\"the study records sampler identity {have!r} and this run is {label!r} \"\n"),
    "M1": ("utils/step1_sampler.py", "G-RESUME-ID", "RID-same-seed-refused",
           "    return (f\"the study records sampler identity {have!r} and this run is {label!r} \"\n",
           "    if (_MUT_HIT() or want is not None) and dict(have).get('strategy') == want.get('strategy'):\n"
           "        return None\n"
           "    return (f\"the study records sampler identity {have!r} and this run is {label!r} \"\n"),
    "M1c": ("utils/step1_sampler.py", "G-RESUME-ID", "RID-other-seed-refused",
            "    return (f\"the study records sampler identity {have!r} and this run is {label!r} \"\n",
            "    if (_MUT_HIT() or want is not None) and dict(have).get('sampler_seed') != want.get('sampler_seed'):\n"
            "        return None\n"
            "    return (f\"the study records sampler identity {have!r} and this run is {label!r} \"\n"),
    "M2": ("utils/step1_sampler.py", "G-RESUME-ID", "RID-random-over-legacy",
           "        if want is None:\n            return None\n",
           "        if _MUT_HIT() or True:\n            return None\n"),
    "M3": ("window_optimizer_integration_final.py", "G-RESUME-ID-NP", "RNP-route-auto",
           "                _mp_dbs = [_d for _d in _mp_dbs if _s1s_mp_first is not None and\n",
           "                _mp_dbs = (_MUT_HIT() or _mp_dbs) or [_d for _d in _mp_dbs if _s1s_mp_first is not None and\n"),
    "M4": ("window_optimizer_integration_final.py", "G-RESUME-ID-NP", "RNP-route-named",
           "            _s1s_mp_url = (lambda _n: \"sqlite:////home/michael/distributed_prng_analysis/\"\n",
           "            _s1s_mp_url = (lambda _n: ('' if not _MUT_HIT() else 'x') + \"sqlite:////nonexistent/\"\n"),
    "M5": ("utils/step1_sampler.py", "G-Q3-WRITES", "W-finalize-refuses",
           "    if got != expected_record:\n",
           "    if (got or {}).get('sampler_seed') != expected_record.get('sampler_seed') or _MUT_HIT():\n"),
    "M6": ("window_optimizer.py", "G-Q3-WRITES", "W-final-refuses",
           "                 expected_sampler_record=optimal_config['step1_sampler'])\n",
           "                 expected_sampler_record=(_MUT_HIT() or json.load(open(\"optimal_window_config.json\")).get(\"step1_sampler\")))\n"),
    "M7": ("window_optimizer_bayesian.py", "G-DEFAULT-RESUME", "DRES-unseeded-identical",
           "            _s1s_record_identity(study, sampler_metadata)\n",
           "            _s1s_record_identity(study, sampler_metadata)\n"
           "            if sampler_metadata.get('sampler_seed') is None: study.set_user_attr('s92x_mut', bool(_MUT_HIT()))\n"),
    # ---- [Q6 s134b, Beta X-STEP1-RESUME R2 Q6] the declared progress fields are compared by
    # VALUE, not masked: a wrong this-run attempt count reds the seeded fresh check; a wrong
    # before-run count that only shows on a resume (0 * k = 0 on a fresh study) reds the
    # unseeded named-resume check
    "Q6a": ("window_optimizer_bayesian.py", "G-DEFAULT-RESUME", "DRES-progress-values",
            "            \"attempted_trials\": len(_run_finished),\n",
            "            \"attempted_trials\": len(_run_finished) + 1 + int(bool(_MUT_HIT())),\n"),
    "Q6b": ("window_optimizer_bayesian.py", "G-DEFAULT-RESUME", "DRES-unseeded-progress-values",
            "            \"study_finished_trials_before_run\": len(_baseline),\n",
            "            \"study_finished_trials_before_run\": len(_baseline) * (2 + int(bool(_MUT_HIT()))),\n"),
    # [s135a, Beta X-STEP1-RESUME R3 Finding 2] a nested key named like a progress field,
    # carrying the top-level value, must stay in the byte comparison (not be lifted out).
    # Placed FIRST in best_params so its line ends with a comma, the form the old any-indent
    # pattern lifted out (a last key has no comma and was never matched)
    "Q6c": ("window_optimizer_bayesian.py", "G-DEFAULT-RESUME", "DRES-files-identical",
            "                _patch_json.dump(best_config, f, indent=2)\n",
            "                if _MUT_HIT() is False and best_config[\"best_params\"]:\n"
            "                    best_config[\"best_params\"] = {\"attempted_trials\":"
            " best_config[\"attempted_trials\"], **best_config[\"best_params\"]}\n"
            "                _patch_json.dump(best_config, f, indent=2)\n"),
    # ---- [B123, Beta X-B123-SETTINGS R1 Q8] latest_trial is compared whole: a wrong resolved
    # threshold, a negative count, a wrong nested parameter, a wrong score, an extra key; and a
    # key of that name inside best_params stays in the byte comparison
    **{mid: ("window_optimizer_bayesian.py", "G-DEFAULT-RESUME", "DRES-b123-values",
             "            \"params\": _b123_possible(trial.params or {}), **_b123_trial_settings(trial)}\n",
             "            \"params\": _b123_possible(trial.params or {}), **_b123_trial_settings(trial),\n"
             f"            **({{}} if _MUT_HIT() else {{{wrong}}})}}\n")
       for mid, wrong in (("L1", "'forward_threshold': 0.99"), ("L2", "'bidirectional_count': -1"),
                          ("L3", "'params': {**trial.params, 'offset': -1}"), ("L4", "'score': 0.5"),
                          ("L5", "'extra': 1"))},
    "L6": ("window_optimizer_bayesian.py", "G-DEFAULT-RESUME", "DRES-files-identical",
           "                _patch_json.dump(best_config, f, indent=2)\n",
           "                if not _MUT_HIT() and best_config[\"best_params\"]:\n"
           "                    best_config[\"best_params\"] = {\"latest_trial\":"
           " best_config[\"latest_trial\"], **best_config[\"best_params\"]}\n"
           "                _patch_json.dump(best_config, f, indent=2)\n"),
    "M8": ("window_optimizer_bayesian.py", "G-Q3-WRITES", "W-provisional-record",
           "                progress[\"step1_sampler\"] = sampler_record\n",
           "                _MUT_HIT()\n"),
    "M9": ("window_optimizer_integration_final.py", "G-Q3-WRITES", "W-hop3-in-progress",  # fix #9 off
           "                _s1s_rec = _s1s_run_record(results, _s1_sampler, step1_sampler_seed)\n",
           "                _s1s_rec = _s1s_run_record(results, _s1_sampler, step1_sampler_seed)\n"
           "                __import__('window_optimizer_bayesian').finalize_incremental_output(None, "
           "\"optimal_window_config.json\", expected_sampler_record=_s1s_rec) if not _MUT_HIT() else None\n"),
    "M10": ("utils/step1_sampler.py", "G-RESUME-ID-NP", "RNP-newest",
            "    for name in candidates:\n",
            "    for name in (list(candidates)[::-1] if not _MUT_HIT() else candidates):\n"),
    "M11": ("window_optimizer_integration_final.py", "G-RESUME-ID-NP", "RNP-route-named",
            "                _mp_study_name = _s1s_mp_pick(study_name, (), _s1s_mp_url)\n",
            "                _mp_study_name = study_name if not _MUT_HIT() else _s1s_mp_pick(study_name, (), _s1s_mp_url)\n"),
    # ---- fix pass 4 (s92h, attack s92x #3): one per gate case
    "H1": ("utils/step1_sampler.py", "G-RESUME-LOCK-NP", "RNP-lock-auto",
           "        if state == STORE_UNREADABLE and not why.startswith(\"KeyError:\"):",
           "        if state == STORE_UNREADABLE and not why.startswith(\"KeyError:\") and _MUT_HIT():"),
    "H2": ("utils/step1_sampler.py", "G-RESUME-LOCK-NP", "RNP-lock-named",
           "        if state == STORE_UNREADABLE:\n            raise",
           "        if state == STORE_UNREADABLE and _MUT_HIT():\n            raise"),
    "H3": ("utils/step1_sampler.py", "G-RESUME-LOCK-NP", "RNP-lock-writes-nothing",
           "        storage = optuna.storages.RDBStorage(url=url, skip_table_creation=True)\n",
           "        storage = optuna.storages.RDBStorage(url=storage_url, skip_table_creation=bool(_MUT_HIT()))\n"),
    "H4": ("utils/step1_sampler.py", "G-RESUME-LOCK-NP", "RNP-lock-holder",
           "        ident = (st.user_attrs or {}).get(STUDY_IDENTITY_ATTR)\n",
           "        ident = (st.user_attrs or {}).get(STUDY_IDENTITY_ATTR)\n"
           "        _MUT_HIT(); _lk = __import__('sqlite3').connect(storage_url[len(_SQLITE_PREFIX):]); "
           "globals().setdefault('_LEAK', []).append(_lk); _lk.execute('BEGIN'); "
           "_lk.execute('SELECT count(*) FROM studies').fetchone()\n"),
    "H5": ("utils/step1_sampler.py", "G-RESUME-LOCK-NP", "RNP-lock-wait",
           "        storage = optuna.storages.RDBStorage(url=url, skip_table_creation=True)\n",
           "        storage = optuna.storages.RDBStorage(url=url, skip_table_creation=True, "
           "engine_kwargs={'connect_args': {'timeout': 12 + int(bool(_MUT_HIT()))}})\n"),
    # ---- fix pass 5 (s92i, from Beta X-RANDOM-SCREEN R2)
    "I1": ("window_optimizer.py", "G-CFG-ONCE", "CFG-once-std",
           '        if os.path.realpath(output_config) != os.path.realpath("optimal_window_config.json"):\n',
           '        if os.path.realpath(output_config) != os.path.realpath("optimal_window_config.json")'
           ' or _MUT_HIT() is False:\n'),
    "I2": ("window_optimizer_bayesian.py", "G-CFG-ONCE", "CFG-alt-valid",
           '    if expected_sampler_record is None:\n        with open(config_path, "w") as f:\n',
           '    if expected_sampler_record is None or _MUT_HIT() is False:\n'
           '        with open(config_path, "w") as f:\n'),
    "I3": ("window_optimizer_integration_final.py", "G-FALLBACK-NAME", "FBN-fresh-name",
           '                    while os.path.exists(f"optuna_studies/{_mp_study_name}.db"):\n',
           '                    while os.path.exists(f"optuna_studies/{_mp_study_name}.db") and _MUT_HIT():\n'),
    "I4": ("window_optimizer_integration_final.py", "G-NAMED-PREFLIGHT", "NPF-same-as-base",
           '    if resume_study and study_name and os.path.exists(f"optuna_studies/{study_name}.db"):\n'
           '        import optuna as _op\n        tag =',
           '    if resume_study and study_name and os.path.exists(f"optuna_studies/{study_name}.db")'
           ' and _MUT_HIT() is None:\n        import optuna as _op\n        tag ='),
    "M13": ("window_optimizer_bayesian.py", "G-RESUME-ID", "RID-fresh-identity",
            "        if not _resume:\n            _s1s_record_identity(study, sampler_metadata)\n",
            "        if not _resume and (_MUT_HIT() or not trial_history_context):\n"
            "            _s1s_record_identity(study, sampler_metadata)\n"),
}

# Mutants of window_optimizer.py and of the bayesian file under G-DEFAULT-OBJ run in
# subprocesses; those copies report execution through a marker file, not builtins.
_FILE_HIT = "(open(__import__('os').environ['S90D_MARKER'], 'a').write('hit\\n') and False)"

_MUTANT_CHILD = r'''
import os, sys, importlib, types, builtins, runpy
root, mid, rel, old, new, gate, marker, scratch, file_hit = sys.argv[1:10]
sys.path.insert(0, root)
scratch = os.path.join(scratch, "mut_" + mid)
os.makedirs(scratch, exist_ok=True)
os.environ["S90D_SCRATCH"] = scratch
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["S90D_MARKER"] = marker
src = open(os.path.join(root, rel)).read()
cnt = src.count(old)
if cnt != 1:
    os.write(1, f"MUTANT NOT APPLIED count={cnt}\n".encode()); sys.exit(3)
mutated = src.replace(old, new)
def _hit():
    open(marker, "a").write("hit\n")
    return False
builtins._MUT_HIT = _hit
if rel == "window_optimizer.py" and gate in ("G-CLI", "G-DEFAULT-CLI", "G-ABBREV"):
    d = os.path.join(scratch, "src"); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, rel), "w").write(mutated.replace("_MUT_HIT()", file_hit))
    os.environ["S90D_WO"] = os.path.join(d, rel)
elif rel == "window_optimizer_bayesian.py" and gate in ("G-DEFAULT-OBJ", "G-DEFAULT-RESUME"):
    d = os.path.join(scratch, "src"); os.makedirs(os.path.join(d, "optuna_studies"), exist_ok=True)
    open(os.path.join(d, rel), "w").write(mutated.replace("_MUT_HIT()", file_hit))
    os.environ["S90D_MUT_BAYES"] = d
elif rel == "window_optimizer_integration_final.py" and gate in ("G-DEFAULT-OW", "G-NAMED-PREFLIGHT"):
    d = os.path.join(scratch, "src"); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, rel), "w").write(mutated.replace("_MUT_HIT()", file_hit))
    os.environ["S90D_MUT_WIF"] = d
else:
    modname = rel[:-3].replace("/", ".")
    mod = types.ModuleType(modname); mod.__file__ = os.path.join(root, rel)
    mod.__dict__["__mutated_source__"] = mutated
    mod.__dict__["__name__"] = modname
    sys.modules[modname] = mod
    if "." in modname:
        pkg = importlib.import_module(modname.rsplit(".", 1)[0]); setattr(pkg, modname.rsplit(".", 1)[1], mod)
    exec(compile(mutated, mod.__file__, "exec"), mod.__dict__)
os.write(1, b"MUTANT APPLIED\n")
sys.argv = [sys.argv[0], "--only", gate]
runpy.run_path(os.path.join(root, "tests", "test_step1_random_screen.py"), run_name="__main__")
'''


def run_mutants():
    child = os.path.join(SCRATCH, "mutant_child.py")
    open(child, "w").write(_MUTANT_CHILD)

    def one(item):
        mid, (rel, gate, aid, old, new) = item
        marker = os.path.join(SCRATCH, f"{mid}.hit")
        if os.path.exists(marker):
            os.remove(marker)
        p = subprocess.run([sys.executable, "-u", child, ROOT, mid, rel, old, new, gate, marker,
                            SCRATCH, _FILE_HIT], capture_output=True, text=True, timeout=1500)
        applied = "MUTANT APPLIED" in p.stdout
        executed = os.path.exists(marker)
        detected = f"FAIL {gate} [{aid}]" in p.stdout
        status = "DETECTED" if (applied and executed and detected) else \
            ("NOT APPLIED" if not applied else ("NOT EXECUTED" if not executed else "SURVIVED"))
        return mid, status, applied, executed, gate, aid, detected, p
    results = {}
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        for mid, status, applied, executed, gate, aid, detected, p in ex.map(one, MUTANTS.items()):
            results[mid] = status
            out(f"  {mid:3s} {status:12s} applied={applied} executed={executed} "
                f"credited={gate}[{aid}] detected={detected}")
            if status != "DETECTED":
                out("     stdout tail: " + p.stdout[-900:].replace("\n", " | "))
                out("     stderr tail: " + p.stderr[-700:].replace("\n", " | "))
    return results


def _discovery_boundary_fixture(fx):
    """[s95a] A screen run is refused unless a discovery-boundary settings file names the
    loaded history (utils/discovery_boundary.py). The committed file names the real prefix
    only, so the synthetic fixture gets its own. [s95c] Schema v2; end_exclusive = the
    fixture's row count (2000). [s95e] attack s95x A1-A3: the module reads no environment, so
    the fixture file is injected by setting the module attribute SETTINGS_PATH in this test
    process (mutant children run this main() and so set it too). Returns the file's path."""
    import hashlib
    raw = open(fx, "rb").read()
    n = len(json.loads(raw))
    p = os.path.join(SCRATCH, "discovery_boundary_fixture.json")
    tmp = f"{p}.{os.getpid()}.tmp"           # children may write it side by side: atomic
    with open(tmp, "w") as f:
        json.dump({"schema": "tfm.discovery_boundary.v2", "end_exclusive": n,
                   "draw_history": {"sha256": hashlib.sha256(raw).hexdigest(),
                                    "size_bytes": len(raw),      # [s95g] Beta R3 Q1
                                    "record_count": n}}, f)
    os.replace(tmp, p)
    import utils.discovery_boundary as _db
    _db.SETTINGS_PATH = p
    return p


def gate_risk2_plumb(fx):
    """[s129b, attack s128b RISK 2] The study identity is PLUMBED in production: no caller
    passed `study_identity`, so no fresh study recorded one and every unnamed --resume-study
    was refused. Driven through the REAL chain — optimize_window (the integration seam, from
    the run context) -> BayesianOptimization.search -> the sampler wrapper -> the study body
    (_ow_real; only the sieve, the run context and the save are stubbed):
      (1) a fresh default run records dataset sha256 / PRNG / seed range on its study;
      (2) an unnamed --resume-study with the SAME identity resumes it (no new study, trials grow);
      (3) the same with a different seed range is refused, naming the study and the field;
      (4) a study that recorded none is refused, by name;
      (5) the random-control wrapper records the identity on its fresh study too.
    Named resumes are unchanged (G-NAMED-PREFLIGHT, G-DEFAULT-RESUME); WATCHER never sends an
    unnamed resume (agents/watcher_agent.py forces a fresh study when no name is given)."""
    import hashlib
    import optuna
    import window_optimizer_bayesian as wob
    cfgp = screen_cfg_file()
    want = {"dataset_identity": hashlib.sha256(open(fx, "rb").read()).hexdigest(),
            "prng_base": "java_lcg", "seed_start": 0, "seed_end_exclusive": 1000}

    def studies(wd):
        return sorted(n[:-3] for n in os.listdir(os.path.join(wd, "optuna_studies"))
                      if n.endswith(".db"))

    def n_complete(wd, name):
        return sum(1 for t in _iso_load(wd, name).trials if t.state.name == "COMPLETE")
    # a plain DEFAULT run (TPE, survivor-count objective, no screen): the stub objective
    # writes no screen tags, so a screen study would be skipped by the s95f screen check
    tpe = dict(step1_sampler="optuna_bayesian", step1_sampler_seed=None,
               step1_objective="bidirectional_count", screen_config=None,
               derived_anchor_domain=False, anchor_holdout_guard=False)
    with _iso("risk2_plumb") as wd:
        cap, exc = _ow_real(fx, _ow_good(fx, cfgp, **tpe))
        check(isinstance(exc, _Reached), "R2-fresh-ran", f"{type(exc).__name__}: {exc}")
        made = studies(wd)
        check(len(made) == 1, "R2-fresh-ran", str(made))
        got = (_iso_load(wd, made[0]).user_attrs or {}).get(wob._STUDY_IDENTITY_ATTR)
        check(got == want, "R2-fresh-records",
              f"the fresh study recorded {got!r}, not the run's identity {want!r}")
        n0 = n_complete(wd, made[0])
        # (2) the same identity: the unnamed auto-pick resumes the study
        cap, exc = _ow_real(fx, _ow_good(fx, cfgp, resume_study=True, **tpe))
        check(isinstance(exc, _Reached), "R2-match-resumes",
              f"a matching study was not resumed: {type(exc).__name__}: {exc}")
        check(studies(wd) == made and n_complete(wd, made[0]) == n0 + 4, "R2-match-resumes",
              f"studies {studies(wd)} (want {made}); trials {n_complete(wd, made[0])} "
              f"(want {n0 + 4})")
        # (3) another seed range: refused, naming the study and the field; nothing added
        cap, exc = _ow_real(fx, _ow_good(fx, cfgp, resume_study=True, seed_start=1000, **tpe))
        check(isinstance(exc, wob.Step1AutopickRefusal) and made[0] in str(exc)
              and "seed_start" in str(exc), "R2-mismatch-refused",
              f"{type(exc).__name__}: {exc}")
        check(studies(wd) == made and n_complete(wd, made[0]) == n0 + 4, "R2-mismatch-refused",
              f"the refused run changed the store: {studies(wd)}")
    with _iso("risk2_unrecorded") as wd:
        st = optuna.create_study(study_name="window_opt_unrecorded", direction="maximize",
                                 storage=f"sqlite:///{wd}/optuna_studies/window_opt_unrecorded.db")
        st.add_trial(optuna.trial.create_trial(value=1.0, params={}, distributions={}))
        cap, exc = _ow_real(fx, _ow_good(fx, cfgp, resume_study=True, **tpe))
        check(isinstance(exc, wob.Step1AutopickRefusal)
              and "window_opt_unrecorded" in str(exc), "R2-unrecorded-refused",
              f"{type(exc).__name__}: {exc}")
        check(studies(wd) == ["window_opt_unrecorded"], "R2-unrecorded-refused",
              f"the refused run created a study: {studies(wd)}")
    with _iso("risk2_random") as wd:
        cap, exc = _ow_real(fx, _ow_good(fx, cfgp))
        check(isinstance(exc, _Reached), "R2-random-records", f"{type(exc).__name__}: {exc}")
        made = studies(wd)
        got = (_iso_load(wd, made[0]).user_attrs or {}).get(wob._STUDY_IDENTITY_ATTR) \
            if len(made) == 1 else None
        check(got == want, "R2-random-records",
              f"the random-control study recorded {got!r} (studies {made})")


# ---------------------------------------------------------------- driver ----------
def main():
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    os.makedirs(SCRATCH, exist_ok=True)
    studies = os.path.join(ROOT, "optuna_studies")
    made_studies = not os.path.isdir(studies)
    os.makedirs(studies, exist_ok=True)
    fx = os.path.join(SCRATCH, "fixture_daily3.json")
    if not os.path.exists(fx):
        ts().make_fixture(fx)
    _discovery_boundary_fixture(fx)        # [s95a] screen runs need a boundary naming fx
    gates = [
        ("G-LABEL", gate_label),
        ("G-RANDOM-ARM", lambda: gate_random_arm(fx)),
        ("G-RANDOM-RESERVED", lambda: gate_random_reserved(fx)),
        ("G-PLAN-REFUSALS", lambda: gate_plan_refusals(fx)),
        ("G-ORDER", gate_order),
        ("G-HOP2", lambda: gate_hop2(fx)),
        ("G-HOP3", lambda: gate_hop3(fx)),
        ("G-CLI", gate_cli),
        ("G-DEFAULT-OBJ", lambda: gate_default_obj(fx)),
        ("G-DEFAULT-CLI", gate_default_cli),
        ("G-DEFAULT-WIRING", gate_default_wiring),
        ("G-RECORD", gate_record),                          # fix s90df #5, #8
        ("G-OW-RANDOM", lambda: gate_ow_random(fx)),        # fix s90df #2, #3, #9
        ("G-DEFAULT-OW", lambda: gate_default_ow(fx)),      # fix s90df #10
        ("G-ABBREV", gate_abbrev),                          # fix s90df #11
        ("G-RESUME-ID", lambda: gate_resume_identity(fx)),  # fix s92f, Beta R1 Q1
        ("G-RESUME-ID-NP", lambda: gate_resume_identity_np(fx)),  # fix s92f, Beta R1 Q1
        ("G-DEFAULT-RESUME", lambda: gate_default_resume(fx)),    # fix s92f, Q1 (d), Q3 (d)
        ("G-Q3-WRITES", lambda: gate_q3_writes(fx)),        # fix s92f, Beta R1 Q3
        ("G-RESUME-LOCK-NP", lambda: gate_resume_lock_np(fx)),  # fix s92h, attack s92x #3
        ("G-CFG-ONCE", lambda: gate_cfg_once(fx)),          # fix s92i, Beta R2 Finding 1
        ("G-FALLBACK-NAME", lambda: gate_fallback_name(fx)),  # fix s92i, Beta R2 Q1
        ("G-NAMED-PREFLIGHT", lambda: gate_named_preflight(fx)),  # s92i, Beta R2 Finding 2
        ("G-RISK2-PLUMB", lambda: gate_risk2_plumb(fx)),    # s129b, attack s128b RISK 2
    ]
    passed = failed = 0
    for name, fn in gates:
        if only and name != only:
            continue
        t0 = time.time()
        try:
            fn()
            passed += 1
            out(f"PASS {name} ({time.time() - t0:.1f}s)")
        except GateFail as e:
            failed += 1
            out(f"FAIL {name} {e}")
        except Exception as e:
            failed += 1
            out(f"FAIL {name} [UNEXPECTED] {type(e).__name__}: {e}")
            out(traceback.format_exc()[-1500:])
    for n in set(CREATED):
        try:
            os.remove(os.path.join(studies, n))
        except FileNotFoundError:
            pass
    if only:
        if made_studies and not os.listdir(studies):
            os.rmdir(studies)
        return 1 if failed else 0
    out(f"GATES {passed}/{passed + failed}")
    out("MUTANTS")
    mres = run_mutants()
    det = sum(1 for v in mres.values() if v == "DETECTED")
    out(f"MUTANTS {det}/{len(mres)} DETECTED")
    if made_studies and not os.listdir(studies):
        os.rmdir(studies)
    ok = failed == 0 and det == len(mres)
    if ok:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    out("COMPLETION SENTINEL: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
