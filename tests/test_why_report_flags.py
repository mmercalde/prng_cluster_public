#!/usr/bin/env python3
"""
Why-report flag reader and WATCHER look-out tests (2026-11-26; owner rulings 07:10, record
logs/e2e_session/OWNER_RULING_benching_switch_20261126.txt). CPU only, synthetic fixtures, no network:
no notification is ever sent. WATCHER's notify_telegram is replaced by a list, and why_report_flags' own
sender (send_notification, R1 F2) runs against a fake subprocess module installed for EVERY test by the
autouse fixture _no_real_notify; the real sender code runs, only its subprocess boundary is stubbed.

  R  why_report_flags.py: grouping by flag_id, open until attached, append-only attach, CLI, git-ignore
  N  R1 F2 (Beta Q6): the sender's outcomes (exit 0, spawn error, non-zero exit, timeout), the policy's
     script path, and a failed NEW-flag notification logged at ERROR, recorded as failed and tried again
  F  R1 F1 (Beta Q5 last paragraph) and F3: flag_id_of agrees with the writer for a line without
     flag_id; after an attached why-report three more criticals raise a NEW linked flag
  W  agents/watcher_agent.py hook: open flags at the top of the run's summary and log, one reminder per
     run, one notification per NEW flag_id, a reader failure logged and the pipeline goes on, and with no
     flags run_pipeline(5, 6) is identical to the WATCHER at BASE_REV (run_step calls = argv inputs,
     notifications, stdout, log)
Credited assertions carry [CREDIT:<tag>]; tests/why_flags_mutants.py turns each tag red.

Run (from the worktree root), one suite at a time:
    PYTHONDONTWRITEBYTECODE=1 nice -n 15 python3 -B -m pytest -q tests/test_why_report_flags.py --basetemp=data/why_flags/pt -p no:cacheprovider
Code under test is imported from $WHY_CODE_ROOT (default: the worktree root).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import contextlib
import copy
import importlib.util
import ast
import inspect
import io
import json
import logging
import subprocess
import sys
import time as _time
import types
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
CODE_ROOT = Path(os.environ.get("WHY_CODE_ROOT", str(WORKTREE))).resolve()
BASE_REV = "7f28109"   # main the package is rebased on (agents/watcher_agent.py identical to 933a4a0)
B119_RUN_STEP_LINES = [  # [B119] The owner-landed merge block, word for word.
    '        if step == 5 and "k_folds" in final_params:\n',
    '            from agents.watcher_applied_types import spec_for\n',
    '\n',
    '            fold_spec = spec_for(step, "k_folds")\n',
    '            for index, folds in enumerate((final_params["k_folds"], default_params["k_folds"])):\n',
    '                if folds is None:\n',
    '                    final_params["k_folds"] = None\n',
    '                    break\n',
    '                if isinstance(folds, bool) or not isinstance(folds, int):\n',
    '                    reason = "type_mismatch"\n',
    '                elif fold_spec["min"] <= folds <= fold_spec["max"]:\n',
    '                    final_params["k_folds"] = folds\n',
    '                    break\n',
    '                else:\n',
    '                    reason = "out_of_bounds"\n',
    '                logger.warning("Step 5: refusing k_folds (%s)", reason)\n',
    '                if index == 0 and params and "k_folds" in params and _n1 is not None:\n',
    '                    try:\n',
    '                        if _n1._ctx is not None:\n',
    '                            from agents.watcher_applied_record import _Offer\n',
    '\n',
    "                            # Point A resolves this offer and applies the recorder's normal redaction.\n",
    '                            offers = _n1._ctx.offers\n',
    '                            source = _n1.param_sources.get("k_folds", "operator")\n',
    '                            offers.append(_Offer(f"{source}:{len(offers)}", source, "k_folds", folds, "bounds"))\n',
    '                    except Exception as e:\n',
    '                        _n1._internal(e, getattr(_n1, "_ctx", None))\n',
    '            else:\n',
    '                del final_params["k_folds"]\n',
    '\n',
]
sys.path.insert(0, str(WORKTREE))
sys.path.insert(0, str(CODE_ROOT))


def credit(tag):
    return f"[CREDIT:{tag}]"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


wrf = _load("why_report_flags", CODE_ROOT / "why_report_flags.py")   # the name WATCHER imports
thc = _load("thc_for_why_flags", CODE_ROOT / "training_health_check.py")
TAG = "[WATCHER][WHY-REPORT]"


class FakeSubprocess:
    """Stands in for the subprocess module inside why_report_flags only. mode: ok | spawn | exit | timeout,
    or a list of modes consumed one per call."""
    TimeoutExpired = subprocess.TimeoutExpired
    CompletedProcess = subprocess.CompletedProcess
    DEVNULL, PIPE = subprocess.DEVNULL, subprocess.PIPE

    def __init__(self):
        self.calls, self.mode = [], "ok"

    def run(self, argv, **kw):
        self.calls.append((list(argv), kw))
        m = self.mode.pop(0) if isinstance(self.mode, list) else self.mode
        if m == "spawn":
            raise FileNotFoundError(2, "No such file or directory", argv[0])
        if m == "timeout":
            raise subprocess.TimeoutExpired(argv, kw.get("timeout"))
        if m == "exit":
            return subprocess.CompletedProcess(argv, 3, b"", b"synthetic failure")
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    def messages(self):
        return [a[1] for a, _ in self.calls]


_FAKE = []


@pytest.fixture(autouse=True)
def _no_real_notify(monkeypatch):
    """Every test: why_report_flags.subprocess is a fake, so the notification script is never run."""
    fake = FakeSubprocess()
    monkeypatch.setattr(wrf, "subprocess", fake)
    _FAKE[:] = [fake]
    yield fake
    _FAKE[:] = []


def flag(model="neural_net", since="2026-11-26T01:00:00+00:00", n=3, at=None, fid=True):
    d = {"schema": "ch14_why_report_flag/1", "model_type": model, "consecutive_critical": n, "threshold": 3,
         "critical_since": since, "critical_since_known": since is not None,
         "flagged_at": at or f"2026-11-26T0{n}:00:00+00:00", "last_critical": "x"}
    if fid:
        d["flag_id"] = f"{model}@{since or d['flagged_at']}"
    return d


def write_flags(root, flags, extra_lines=()):
    p = Path(root) / wrf.FLAGS_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(f) + "\n" for f in flags) + "".join(extra_lines))
    return p


# ─────────────────────────────────────────────────────────────────────────────
# R  the reader
# ─────────────────────────────────────────────────────────────────────────────

def test_paths_match_the_writer():
    assert wrf.FLAGS_PATH == thc.WHY_REPORT_FLAGS_PATH
    assert wrf.ATTACH_PATH == thc.WHY_REPORT_ATTACH_PATH       # R1 F3: the writer reads attachments


def test_group_open_flags(tmp_path):
    old = flag("lightgbm", since=None, n=4, at="2026-11-20T00:00:00+00:00", fid=False)  # pre-flag_id line
    write_flags(tmp_path, [flag(n=3), flag(n=4), flag(n=5), old, flag("catboost", n=3)],
                extra_lines=["{not json\n"])
    rf = wrf.read_flags(str(tmp_path))
    g = rf["groups"]
    nn = "neural_net@2026-11-26T01:00:00+00:00"
    assert list(g) == [nn, "lightgbm@2026-11-20T00:00:00+00:00", "catboost@2026-11-26T01:00:00+00:00"], \
        credit("GROUP")
    assert g[nn]["repeats"] == 3 and g[nn]["max_consecutive_critical"] == 5, credit("GROUP")
    assert g["lightgbm@2026-11-20T00:00:00+00:00"]["critical_since_known"] is False, credit("GROUP")
    assert all(x["open"] for x in g.values()) and len(wrf.open_flags(str(tmp_path))) == 3, credit("GROUP")
    assert rf["bad_lines"] == {wrf.FLAGS_PATH: [6]}, credit("GROUP")       # counted, never hidden
    lines = wrf.summary_lines(str(tmp_path))
    assert any(nn in l for l in lines) and any("unreadable" in l for l in lines), credit("GROUP")
    assert wrf.read_flags(str(tmp_path / "nothing"))["groups"] == {} and wrf.summary_lines(str(tmp_path / "n")) == []


def test_attach_closes_and_is_append_only(tmp_path):
    write_flags(tmp_path, [flag(n=3), flag("catboost", n=3)])
    nn = "neural_net@2026-11-26T01:00:00+00:00"
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "why_nn.md").write_text("why")
    flags_before = (tmp_path / wrf.FLAGS_PATH).read_bytes()
    with pytest.raises(ValueError, match="unknown flag_id"):
        wrf.attach("nope@x", "docs/why_nn.md", "michael", root=str(tmp_path))
    with pytest.raises(ValueError, match="not found"):
        wrf.attach(nn, "docs/missing.md", "michael", root=str(tmp_path))
    with pytest.raises(ValueError, match="--by"):
        wrf.attach(nn, "docs/why_nn.md", " ", root=str(tmp_path))
    rec = wrf.attach(nn, "docs/why_nn.md", "michael", root=str(tmp_path), note="lr too high")
    assert rec["flag_id"] == nn and rec["by"] == "michael", credit("ATTACH")
    assert list(wrf.open_flags(str(tmp_path))) == ["catboost@2026-11-26T01:00:00+00:00"], credit("ATTACH")
    with pytest.raises(ValueError, match="already has"):
        wrf.attach(nn, "docs/why_nn.md", "michael", root=str(tmp_path))
    att1 = (tmp_path / wrf.ATTACH_PATH).read_bytes()
    # a repeat flag for an attached id stays closed; files only grow
    write_flags(tmp_path, [flag(n=3), flag("catboost", n=3), flag(n=6)])
    wrf.attach("catboost@2026-11-26T01:00:00+00:00", "docs/why_nn.md", "ai", root=str(tmp_path))
    assert (tmp_path / wrf.ATTACH_PATH).read_bytes().startswith(att1), credit("ATTACH")
    assert (tmp_path / wrf.FLAGS_PATH).read_bytes().startswith(flags_before)
    assert wrf.open_flags(str(tmp_path)) == {}, credit("ATTACH")


def test_cli_list_and_attach(tmp_path):
    write_flags(tmp_path, [flag(n=3)])
    (tmp_path / "r.md").write_text("why")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    run = lambda *a: subprocess.run([sys.executable, "-B", str(CODE_ROOT / "why_report_flags.py"),  # noqa: E731
                                     "--root", str(tmp_path), *a], capture_output=True, text=True, env=env)
    p = run("list")
    assert p.returncode == 0 and "neural_net@2026-11-26T01:00:00+00:00" in p.stdout and "OPEN" in p.stdout
    p = run("list", "--json")
    assert json.loads(p.stdout)["flags"][0]["open"] is True
    assert run("attach", "bad@id", "r.md", "--by", "m").returncode == 2
    p = run("attach", "neural_net@2026-11-26T01:00:00+00:00", "r.md", "--by", "michael")
    assert p.returncode == 0, p.stderr
    assert "no open why-report flags" in run("list").stdout, credit("ATTACH")
    assert "r.md" in run("list", "--all").stdout


def test_state_files_are_git_ignored():
    """Review fix (a): every record this package writes is git-ignored, so the first flag never dirties the
    tree and the clean-tree admission gate (scripts/gate12_cleantree_gate.py) is not tripped."""
    paths = [thc.WHY_REPORT_FLAGS_PATH, wrf.FLAGS_PATH, wrf.ATTACH_PATH, wrf.NOTIFIED_PATH,
             wrf.ATTEMPTS_PATH]  # [W1] the runner's attempt record
    for p in paths:
        r = subprocess.run(["git", "-C", str(WORKTREE), "check-ignore", "-q", "--no-index", p])
        assert r.returncode == 0, credit("GITIGNORE") + f" not ignored: {p}"
        # [R1 F6] Beta Q8: --no-index passes for a force-added path; the index is checked separately
        t = subprocess.run(["git", "-C", str(WORKTREE), "ls-files", "--", p], capture_output=True, text=True)
        assert t.returncode == 0 and t.stdout.strip() == "", credit("TRACKED") + f" tracked: {p}"
    # non-vacuity of the tracked check: the tracked skip registry next to them is listed
    t = subprocess.run(["git", "-C", str(WORKTREE), "ls-files", "--", "diagnostics_outputs/model_skip_registry.json"],
                       capture_output=True, text=True)
    assert t.returncode == 0 and t.stdout.strip() == "diagnostics_outputs/model_skip_registry.json"
    # non-vacuity: the check does say "not ignored" for a neighbouring path
    r = subprocess.run(["git", "-C", str(WORKTREE), "check-ignore", "-q", "--no-index",
                        "diagnostics_outputs/why_report_flags.txt"])
    assert r.returncode == 1


def test_end_to_end_with_health_check(tmp_path, monkeypatch):
    """The writer (training_health_check, benching off by default) and the reader agree on flag_id."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "watcher_policies.json").write_text(json.dumps(
        {"training_diagnostics": {"model_skip_rules": {"max_consecutive_critical": 2}}}))
    rep = {"model_type": "neural_net", "status": "complete",
           "training_summary": {"rounds_captured": 17, "final_train_loss": 0.9, "final_val_loss": 0.95,
                                "best_val_round": 14},
           "diagnosis": {"severity": "critical", "issues": ["c"], "suggested_fixes": []}}
    os.makedirs("diagnostics_outputs", exist_ok=True)
    res = []
    for _ in range(4):
        Path("diagnostics_outputs/training_diagnostics.json").write_text(json.dumps(rep))
        res.append(thc.check_training_health())
    fids = {r["why_report_needed"]["flag_id"] for r in res[1:]}
    assert len(fids) == 1, credit("E2E")
    g = wrf.open_flags()
    assert list(g) == list(fids) and g[next(iter(fids))]["repeats"] == 3, credit("E2E")


# ─────────────────────────────────────────────────────────────────────────────
# W  the WATCHER hook
# ─────────────────────────────────────────────────────────────────────────────

def _load_watcher(name, path, block_reader=False):
    saved = sys.modules.get("why_report_flags")
    if block_reader:
        sys.modules["why_report_flags"] = None          # makes `from why_report_flags import ...` fail
    try:
        return _load(name, path)
    finally:
        if saved is not None:
            sys.modules["why_report_flags"] = saved
        else:
            sys.modules.pop("why_report_flags", None)


@pytest.fixture(scope="session")
def W():
    return _load_watcher("watcher_under_test", CODE_ROOT / "agents" / "watcher_agent.py")


@pytest.fixture(scope="session")
def W_base(tmp_path_factory):
    d = tmp_path_factory.mktemp("watcher_base")
    src = subprocess.run(["git", "-C", str(WORKTREE), "show", f"{BASE_REV}:agents/watcher_agent.py"],
                         check=True, capture_output=True).stdout
    (d / "watcher_agent.py").write_bytes(src)
    return _load_watcher("watcher_base", d / "watcher_agent.py")


class Cap(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, r):
        self.records.append((r.levelname, r.getMessage()))


HEALTH_OK = {"action": "PROCEED", "model_type": "catboost", "severity": "ok", "issues": [],
             "suggested_fixes": [], "confidence": 0.9}
HEALTH_RETRY = {"action": "RETRY", "model_type": "neural_net", "severity": "critical", "issues": ["overfit"],
                "suggested_fixes": ["lower lr"], "confidence": 0.3, "consecutive_critical": 1}


def health_flagged(fid="neural_net@2026-11-26T01:00:00+00:00", n=3):
    h = dict(HEALTH_RETRY, consecutive_critical=n)
    h["why_report_needed"] = flag(n=n) | {"flag_id": fid}
    return h


def drive(Wmod, root, healths):
    """run_pipeline(5, 6) with run_step, evaluate/execute, health check, notify and sleep faked.
    Returns what WATCHER did: run_step calls (step, params), notifications, stdout, log, return value."""
    obs = {"run_step": [], "telegram": [], "reset": [], "health_seen": []}
    fake = _FAKE[0]
    n_sent0 = len(fake.calls)
    cfg = Wmod.WatcherConfig(
        use_llm=False, manifests_dir=str(WORKTREE / "agent_manifests"),
        history_file=str(root / "watcher_history.json"), log_file=str(root / "watcher_decisions.jsonl"),
        pid_file=str(root / "watcher_daemon.pid"), daemon_state_file=str(root / "daemon_state.json"),
        pending_approval_file=str(root / "pending_approval.json"), halt_file=str(root / "halt"))
    agent = Wmod.WatcherAgent(cfg)
    agent.llm_lifecycle = agent.llm_router = None

    def run_step(step, params=None, **kw):
        obs["run_step"].append((step, json.loads(json.dumps(params, sort_keys=True, default=str))))
        return {"success": True, "confidence": 0.9}

    def evaluate(step, results, run_number):
        return types.SimpleNamespace(recommended_action="proceed", confidence=0.9), {}

    def execute(decision, context):
        agent.current_step += 1
        return True

    agent.run_step, agent.evaluate_results, agent.execute_decision = run_step, evaluate, execute
    agent._invalidate_step_freshness = lambda step: None
    hq = list(healths)
    fake_time = types.SimpleNamespace(**{k: getattr(_time, k) for k in dir(_time) if not k.startswith("_")})
    fake_time.sleep = lambda s: None
    def health(*a, **k):
        h = copy.deepcopy(hq.pop(0) if len(hq) > 1 else hq[0])
        obs["health_seen"].append(h["severity"])
        return h

    patches = dict(check_safety=lambda: True, notify_telegram=lambda m, *a, **k: obs["telegram"].append(m),
                   PROGRESS_DISPLAY_AVAILABLE=False, TRAINING_HEALTH_CHECK_AVAILABLE=True,
                   check_training_health=health,
                   reset_skip_registry=lambda m: obs["reset"].append(m), time=fake_time)
    saved = {k: Wmod.__dict__.get(k) for k in patches}
    Wmod.__dict__.update(patches)
    cap = Cap()
    lg = logging.getLogger("WatcherAgent")
    lg.addHandler(cap)
    out = io.StringIO()
    old = os.getcwd()
    os.chdir(root)
    try:
        with contextlib.redirect_stdout(out):
            obs["returned"] = agent.run_pipeline(start_step=5, end_step=6)
    finally:
        os.chdir(old)
        lg.removeHandler(cap)
        Wmod.__dict__.update(saved)
    obs["stdout"] = out.getvalue()
    obs["log"] = cap.records
    obs["telegram"] += fake.messages()[n_sent0:]   # why_report_flags' own sender (fake subprocess)
    return obs


def _no_why(obs):
    return [m for _, m in obs["log"] if TAG in m] + [m for m in obs["telegram"] if TAG in m]


@pytest.mark.parametrize("healths", [[HEALTH_OK], [HEALTH_RETRY, HEALTH_RETRY, HEALTH_RETRY, HEALTH_OK],
                                     [HEALTH_RETRY, HEALTH_RETRY, HEALTH_OK]],
                         ids=["proceed", "retry_exhausted", "retry_retry_then_healthy"])
def test_no_flags_identical_to_base(healths, W, W_base, tmp_path):
    """With no flags WATCHER does exactly what the WATCHER at BASE_REV does: the same run_step calls with
    the same params (the argv inputs of Steps 5 and 6), notifications, stdout and log."""
    (tmp_path / "new").mkdir()
    (tmp_path / "base").mkdir()
    new = drive(W, tmp_path / "new", healths)
    base = drive(W_base, tmp_path / "base", healths)
    assert [s for s, _ in new["run_step"]] == [s for s, _ in base["run_step"]], credit("WIDENT")
    assert new["run_step"] == base["run_step"], credit("WIDENT")
    if "[R1-4]" in inspect.getsource(W.notify_telegram):
        # [s109b 2026-12-05, owner 20:20 R1-4] WATCHER's Telegram texts are rewritten (run, step, the code's own
        # reason, what changed, what happens next) and a text per passed step is added: the texts are compared
        # by kind, in order, with the pass texts ([WATCHER][OK] / [WATCHER][NOTE]) left out
        def _kinds(ts):
            return [t.split("\n", 1)[0].split(" run ")[0] for t in ts
                    if not t.startswith(("[WATCHER][OK]", "[WATCHER][NOTE]"))]
        assert _kinds(new["telegram"]) == _kinds(base["telegram"]) and new["stdout"] == base["stdout"], \
            credit("WIDENT")
    else:
        assert new["telegram"] == base["telegram"] and new["stdout"] == base["stdout"], credit("WIDENT")
    assert new["log"] == base["log"], credit("WIDENT")
    expected_outcome = {"success": True} if hasattr(W, "check_step3_history_freshness") else base["returned"]
    assert new["returned"] == expected_outcome, credit("WIDENT")
    assert _no_why(new) == []
    # non-vacuity: steps 5 and 6 ran, and the retry arm passed modified params to Step 5
    assert {5, 6} <= {s for s, _ in new["run_step"]}
    if len(healths) > 1:
        assert len(new["run_step"]) >= 3 and new["run_step"][1][1] != new["run_step"][0][1]
    if len(healths) == 3:   # [R1 F6] Beta Q8: the third health result is the healthy one and is consumed
        assert new["health_seen"] == ["critical", "critical", "ok"] == base["health_seen"], new["health_seen"]


W2_RUN_STEP_LINE = ('        if step == 5: self._step5_output_dir = final_params.get("output_dir")'
                    '  # [W2 2026-11-27] for the why-report flag\n')


# [Step 0 repair 2026-11-28; owner ruling logs/e2e_session/OWNER_RULING_step0_build_20261128.txt; Beta
# X-STEP0-TRSE-REPAIR R2 Finding 2] the Step 0 repair resolves Step 0's input, output and params ONCE in
# run_step, for the freshness check and the dispatch both. Its run_step change is these three blocks,
# word for word, keyed on S0_MARK; (repair text, base text). Any other edit to run_step still fails.
S0_MARK = "        # [Step 0 fix pass 3, Beta R2 findings 2 and 3] Step 0's dataset, output and params\n"
S0_RUN_STEP_BLOCKS = (
    (S0_MARK +
     "        # are resolved ONCE, here, with the P0.5 freeze first. The freshness check below\n"
     "        # and the command built further down both use this one result. A missing or\n"
     "        # malformed pointer is the clean P0.5 block, before any freshness skip or dispatch.\n"
     "        _step0_inv = None\n"
     "        if step == 0:\n"
     "            try:\n"
     "                _step0_inv = resolve_step0_invocation(\n"
     "                    params, manifest_path=os.path.join(self.config.manifests_dir,\n"
     "                                                       STEP_MANIFESTS[0]))\n"
     "            except Step0InvocationError as _s0e:\n"
     "                if _s0e.p05:\n"
     '                    _msg = f"DATASET_AUTHORITY_P0_5: {_s0e}"\n'
     '                    logger.error("Step %d blocked before dispatch: %s", step, _msg)\n'
     '                    print(f"\u274c {_msg}")\n'
     '                    return {"success": False, "error": _msg,\n'
     '                            "blocked_by": "dataset_authority_p0_5"}\n'
     '                logger.error(f"Step {step} blocked by hard failure: HARD: {_s0e}")\n'
     '                return {"success": False, "error": f"HARD: {_s0e}",\n'
     '                        "blocked_by": "freshness_hard_failure"}\n'
     "\n"
     "        # FRESHNESS CHECK (Phase 1 Patch v1.1.2)\n",
     "        # FRESHNESS CHECK (Phase 1 Patch v1.1.2)\n"),
    ("        else:\n"
     "            # [Step 0 repair 2026-11-28, F2] Step 0 alone: freshness by context identity\n"
     "            is_fresh, freshness_msg, is_hard_freshness = (\n"
     "                check_step0_context_identity(params, invocation=_step0_inv) if step == 0\n"
     "                else check_output_freshness(step))\n",
     "        else:\n"
     "            is_fresh, freshness_msg, is_hard_freshness = check_output_freshness(step)\n"),
    ('        final_params.pop("output_file", None)\n'
     "\n"
     "        # [Step 0 fix pass 3] Step 0 dispatches exactly what its freshness check judged:\n"
     "        # the same merge, with the dataset already the frozen absolute path and the\n"
     "        # output absolute (resolve_step0_invocation above).\n"
     "        if _step0_inv is not None:\n"
     '            final_params = dict(_step0_inv["final_params"])\n'
     "\n",
     '        final_params.pop("output_file", None)\n'
     "\n"),
)
# the module-level code the repair adds above class WatcherAgent (whole-file count below): this constant,
# these three new objects, and 9 blank lines (2 after each, and the one whitespace-only line it cleans)
S0_MODULE_LINE = 'STEP0_IDENTITY_PARAM_KEYS = ("k_clusters", "recommended_window_size")'
S0_MODULE_OBJECTS = ("Step0InvocationError", "resolve_step0_invocation", "check_step0_context_identity")
S0_MODULE_BLANKS = 9


def _s0_run_step_undo(new):
    """run_step source lines with the Step 0 repair's three blocks put back to base text."""
    txt = "".join(new)
    for rep, base in S0_RUN_STEP_BLOCKS:
        assert txt.count(rep) == 1, ("run_step", "Step 0 block not word for word", rep.splitlines()[0])
        txt = txt.replace(rep, base)
    return txt.splitlines(keepends=True)


def _s0_added_lines(watcher_source):
    """The '+' lines the Step 0 repair adds to agents/watcher_agent.py against BASE_REV."""
    plus = ["+" + S0_MODULE_LINE] + ["+"] * S0_MODULE_BLANKS
    lines = watcher_source.splitlines()
    definitions = {node.name: node for node in ast.parse(watcher_source).body
                   if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    for name in S0_MODULE_OBJECTS:
        node = definitions[name]
        plus += ["+" + line for line in lines[node.lineno - 1:node.end_lineno]]
    for rep, base in S0_RUN_STEP_BLOCKS:
        r, b = rep.splitlines(), base.splitlines()
        for l in b:
            if l in r:
                r.remove(l)                  # base lines the block keeps are not added
        plus += ["+" + l for l in r]
    return plus


# [ITEM6 sync 2026-11-30; owner ruling logs/e2e_session/OWNER_RULING_item6_build_after_r3_20261130.txt] item 6
# lane A changes run_step on purpose (plan v4 §3.1a loop-scoped list encoding, §3.7b child journal): a keyword
# `_loop`, its docstring lines, a re-entry block and a list-encoding block that runs only with `_loop` set. Its
# own gate (tests/test_watcher_loop_lane_a.py G21) proves the argv without the loop equals base. Here they are
# put back to base text word for word; any other edit to run_step still fails. Lane N's N1 lines all carry
# "[N1" and change no base line, so they are dropped. Whole-file lines of lane A come from its recorded patch.
ITEM6_A_MARK = "        _loop=None\n"
ITEM6_A_RUN_STEP_BLOCKS = (
    ("        _pin_bundle=None,\n" + ITEM6_A_MARK,
     "        _pin_bundle=None\n"),
    ("            params: Optional parameters to pass (overrides defaults)\n"
     "            _loop: [ITEM6 lane A] agents.watcher_loop.StepHook, only from the loop and its\n"
     "                approval route: loop-scoped list encoding and the child journal. None = today.\n",
     "            params: Optional parameters to pass (overrides defaults)\n"),
    ('        if _loop is not None and getattr(self, "_loop_ctx", None) is not _loop:\n'
     '            _prev_loop_ctx = getattr(self, "_loop_ctx", None)\n'
     "            self._loop_ctx = _loop\n"
     "            try:\n"
     "                return self.run_step(step, params, _pin_bundle=_pin_bundle, _loop=_loop)\n"
     "            finally:\n"
     "                self._loop_ctx = _prev_loop_ctx\n",
     ""),
    ("                # [ITEM6 lane A] loop-scoped list encoding (plan §3.1a): one token per int\n"
     "                if _loop is not None and key in _loop.list_keys and isinstance(value, list):\n"
     '                    cmd.append(f"--{cli_key}")\n'
     "                    cmd.extend(str(int(v)) for v in value)\n"
     "                    continue\n"
     "\n",
     ""),
)


def _item6_run_step_undo(new):
    """run_step source lines with item 6 put back to base text: N1 lines dropped, lane A blocks undone."""
    txt = "".join(l for l in new if "[N1" not in l)
    for rep, base in ITEM6_A_RUN_STEP_BLOCKS:
        assert txt.count(rep) == 1, ("run_step", "item 6 lane A block not word for word", rep.splitlines()[0])
        txt = txt.replace(rep, base)
    return txt.splitlines(keepends=True)


def _item6_a_patch_plus():
    """[ITEM6 sync] '+' lines of agents/watcher_agent.py in docs/drafts/item6_v1/sync/ITEM6_LANE_A_WA.patch."""
    p = WORKTREE / "docs" / "drafts" / "item6_v1" / "sync" / "ITEM6_LANE_A_WA.patch"
    return [l for l in (p.read_text().splitlines() if p.is_file() else [])
            if l.startswith("+") and not l.startswith("+++")]


# [s109b 2026-12-05] run 1 fix list R1-4 / R1-5(c) / R1-7 (docs/drafts/item7_v1/READY_WATCHER_FIXES_R14_R15_R17_B21_20261205.md):
# its own lines, read from its patch file (agents/watcher_agent.py against 1637ebe). Undone by reverse-applying
# the patch's hunks, so the pins below compare the code as it was before it.
S109B_PATCH = WORKTREE / "docs" / "drafts" / "item7_v1" / "S109B_WATCHER_FIXES_watcher_agent.patch"
S109B_MARK = "[R1-4]"


def _s109b_hunks():
    return _patch_hunks(S109B_PATCH.read_text().splitlines() if S109B_PATCH.is_file() else [])


def _patch_hunks(lines):
    hunks, cur = [], None
    for l in lines:
        if l.startswith("@@"):
            cur = ([], [])
            hunks.append(cur)
        elif cur is not None and l[:1] in (" ", "+", "-") and not l.startswith(("+++", "---")):
            if l[:1] in (" ", "-"):
                cur[0].append(l[1:])
            if l[:1] in (" ", "+"):
                cur[1].append(l[1:])
    return hunks


def _s109b_plus():
    return [l for l in (S109B_PATCH.read_text().splitlines() if S109B_PATCH.is_file() else [])
            if l.startswith("+") and not l.startswith("+++")]


# [B109 2026-12-11, registered s241a] WATCHER loop-back limits (docs/drafts/watcher_b109_20261210/PACKAGE_B109_FINAL.md):
# its own lines, read from its patch file (agents/watcher_agent.py against 345da3d), handled as the s109b patch above.
# The file is named by hash, and each hunk must be found in the code once, whole and in place.
B109_PATCH = WORKTREE / "docs" / "drafts" / "watcher_b109_20261210" / "watcher_agent_s216a.diff"
B109_SHA256 = "4474c9b080b0178659714434636602d252bf909c4107f7aaf5bae21e21ca1427"
B109_MARK = "[B109]"


# [B35 B8/P1 2026-12-22, s564a] WATCHER runs Step 2 with its pin (owner 2026-12-22 3:12 PM, point 2;
# docs/drafts/b35_pin_default_20261222/). Its owner-by-hand lines in run_step, word for word, each tagged
# [B35 B8/P1]: the bool_flag_args route in the positional builder, the Step 2 refusal before dispatch and the
# pair check after exit 0. Same handling as the patches above: each line must be present (checked) and only
# those lines are removed; any other line still fails the comparison and the count.
B35_MARK = "[B35 B8/P1]"
B35_PLUS = [
    '+            for arg_name, _b35_toks in (manifest_data.get("bool_flag_args") or {}).items():  # [B35 B8/P1] key exactly True -> its tokens',
    '+                if final_params.get(arg_name) is True:  # [B35 B8/P1]',
    '+                    cmd.extend(str(t) for t in _b35_toks)  # [B35 B8/P1]',
    '+        _b35_pin_before = None  # [B35 B8/P1]',
    '+        if step == 2:  # [B35 B8/P1] refuse before dispatch unless the built command carries the pin (owner 2026-12-22 3:12 PM, 2.4)',
    '+            try:  # [B35 B8/P1]',
    '+                from agents import watcher_step2_pin as _b35  # [B35 B8/P1]',
    '+                _b35_ok = _b35.argv_carries_pin(cmd, cmd[1] if len(cmd) > 1 else None)  # [B35 B8/P1]',
    '+                _b35_pin_before = _b35.snapshot() if _b35_ok else None  # [B35 B8/P1]',
    '+            except Exception as _b35_e:  # [B35 B8/P1] the check could not run: refuse, fail closed',
    '+                logger.error("Step 2 pin check did not run: %s", _b35_e)  # [B35 B8/P1]',
    '+                _b35_ok = False  # [B35 B8/P1]',
    '+            if not _b35_ok:  # [B35 B8/P1]',
    '+                _msg = ("STEP2_PIN_NOT_ROUTED: the built Step 2 command does not carry "  # [B35 B8/P1]',
    '+                        "--step2-config-mode pin, or its launcher does not declare that flag. "  # [B35 B8/P1]',
    '+                        "A Step 2 run through WATCHER writes its pin; refused before dispatch.")  # [B35 B8/P1]',
    '+                logger.error("Step %d blocked before dispatch: %s (argv %s)", step, _msg, cmd)  # [B35 B8/P1]',
    '+                print(f"❌ {_msg}")  # [B35 B8/P1]',
    '+                return {"success": False, "error": _msg, "blocked_by": "step2_pin_not_routed"}  # [B35 B8/P1]',
    '+            if step == 2:  # [B35 B8/P1] the new config and its pin must match, this one file only (owner 2.6)',
    '+                _b35_err = _b35.pair_error(_b35_pin_before)  # [B35 B8/P1]',
    '+                if _b35_err:  # [B35 B8/P1]',
    '+                    logger.error("Step %d failed after exit 0: %s", step, _b35_err)  # [B35 B8/P1]',
    '+                    print(f"❌ {_b35_err}")  # [B35 B8/P1]',
    '+                    return _step1_stamp_pin_provenance(_w3_stamp({"success": False, "error": _b35_err,  # [B35 B8/P1]',
    '+                                                                   "reason_lines": [_b35_err]}), _step1_pin, cmd)  # [B35 B8/P1]',
]


def _b35_undo(source):
    """[B35 B8/P1] the source with each B35 line taken out; each must be there exactly once when any is."""
    lines = source.split("\n")
    if not any(B35_MARK in l for l in lines):
        return source
    for l in B35_PLUS:
        assert lines.count(l[1:]) == 1, ("B35 line not in the source once", l)
        lines.remove(l[1:])
    assert not any(B35_MARK in l for l in lines), "a [B35 B8/P1] line not registered in B35_PLUS"
    return "\n".join(lines)


# [B175] The Step 1 locked dataset handoff. Undo its exact hunks before the
# earlier WATCHER landings, whose context some of these hunks touch.
B175_HUNKS = [
    '@@ -154,7 +154,8 @@ def notify_telegram(message: str):',
    '             stderr=subprocess.DEVNULL,',
    '         )',
    '     except Exception:',
    '-        pass  # best-effort, never block',
    '+        return False  # best-effort, never block',
    '+    return True',
    ' ',
    ' ',
    ' # [R1-4 2026-12-05] Telegram text that a reader can place (owner 20:20: "totally out of context").',
    '@@ -484,6 +485,7 @@ class WatcherConfig:',
    '     force_steps: set = None  # [S152] steps to bypass freshness check',
    '     # [ITEM6 lane A] progress path; the loop sets <workspace>/loop_runs/cluster_progress.json',
    '     progress_file: str = "/tmp/cluster_progress.json"',
    '+    step1_manifest_pin: bool = False',
    ' ',
    '     def to_dict(self) -> Dict[str, Any]:',
    '         """Convert to dict."""',
    '@@ -910,9 +912,9 @@ def _step1_cli_final_params(watcher, params, pin_bundle):',
    '     return final',
    ' ',
    ' ',
    '-def step1_search_cli(watcher, args):',
    '-    """S2: open / close / status. The ONLY opener in the codebase. Returns an exit code.',
    '-    Opening writes the record and exits; it runs no step."""',
    '+def step1_search_cli(watcher, args, *, replaces_reason=None):',
    '+    """S2: open / close / status. Opening runs no step.',
    '+    CLI calls return an exit code. A loop-back open returns its committed search on success."""',
    '     from database_system import DistributedPRNGDatabase as _DBM',
    '     from utils import step1_search_ledger as _l',
    '     ordinary = None',
    '@@ -954,7 +956,12 @@ def step1_search_cli(watcher, args):',
    '             print("ERROR: --step1-search-open needs --search-reason")',
    '             return 2',
    '         try:',
    '-            frozen = p05_freeze_dataset(run_label="watcher_step1_search_open")',
    '+            if replaces_reason is None:',
    '+                frozen = p05_freeze_dataset(run_label="watcher_step1_search_open")',
    '+            else:',
    '+                from miner import dataset_authority as authority',
    "+                # Resolve the release for the successor without changing the running search's freeze.",
    '+                frozen = authority.resolve_dataset_path(str(Path(REPO_ROOT) / authority.LEGACY_ALIAS_NAME))',
    '         except Exception as e:',
    '             print(f"ERROR: the current frozen dataset cannot be resolved ({e}); a search is "',
    '                   f"not opened without its dataset identity")',
    '@@ -969,14 +976,21 @@ def step1_search_cli(watcher, args):',
    '                                     capture_output=True, text=True, timeout=30).stdout.strip()',
    '         except Exception:',
    '             commit = ""',
    '+        automatic = replaces_reason is not None',
    '+        if automatic:',
    '+            watcher._loopback_refuse_if_stopped()',
    '         rec, created = ledger.open_search(',
    '             configuration=presented, range_start=args.search_range_start,',
    '             range_end_exclusive=args.search_range_end, dataset=dataset,',
    '-            opened_reason="operator",',
    '-            opened_by_ref=f"watcher_cli:{_os_module.getpid()}:"',
    '-                          f"{datetime.now().isoformat(timespec=\'seconds\')}",',
    '+            opened_reason=LOOPBACK_OPEN_REASON if automatic else "operator",',
    '+            opened_by_ref=f"{LOCKED_LOOPBACK_REF if automatic else \'watcher_cli:\'}"',
    '+                          f"{_os_module.getpid()}:{datetime.now().isoformat(timespec=\'seconds\')}",',
    '             repository_commit=commit or "unknown",',
    '-            repeat_of=args.search_repeat_of)',
    '+            repeat_of=args.search_repeat_of,',
    '+            replaces=args.search_repeat_of if automatic else None,',
    '+            replaces_reason=replaces_reason or "")',
    '+        if automatic:',
    '+            return rec',
    '         print(f"STEP1_SEARCH_{\'OPENED\' if created else \'ALREADY_OPEN\'} {rec.search_id} "',
    '               f"range=[{rec.range_start}, {rec.range_end_exclusive}) "',
    '               f"dataset={rec.dataset_version_id} trials_per_chunk={rec.trials_per_chunk} "',
    '@@ -998,6 +1012,7 @@ LOOPBACK_POLICY_SECTION = "step1_loopback"',
    ' #: utils/step1_search_ledger.OPEN_REASONS must list it, or the loop-back refuses (and escalates)',
    ' #: before it closes anything.',
    ' LOOPBACK_OPEN_REASON = "watcher_loopback"',
    '+LOCKED_LOOPBACK_REF = "watcher_loopback:manifest_pin:"',
    ' #: Belong to the failed search, so never carried into the new one. (The seven pins cannot be in',
    ' #: ordinary params; the new search runs with no pin bundle.)',
    ' LOOPBACK_DROPPED_PARAMS = frozenset({',
    '@@ -1365,10 +1380,33 @@ def loopback_valid_starts(window) -> str:',
    '     return "" if last < 2 else "2" if last == 2 else f"2 to {last}"',
    ' ',
    ' ',
    '-def open_loopback_search(watcher, params, failed_search_id, seed_start, why) -> Dict[str, Any]:',
    '+def _locked_followup_params(record, window_trials=None):',
    '+    from utils.rule_a_cap import RULE_A_CAP_SEARCH_KEY',
    '+    from utils.window_anchor_domain import ANCHOR_DOMAIN_SEARCH_KEY, anchor_domain_tag',
    '+',
    '+    modes, space = set(record.required_modes), record.search_space',
    '+    anchor = space.get(ANCHOR_DOMAIN_SEARCH_KEY)',
    '+    return {',
    '+        "prng_type": record.prng_base + ("_hybrid" if modes == {"variable"} else ""),',
    '+        "test_both_modes": modes == {"constant", "variable"},',
    '+        "window_trials": record.trials_per_chunk if window_trials is None else window_trials,',
    '+        "max_seeds": record.chunk_seeds,',
    '+        "strategy": record.sampler["strategy"],',
    '+        "n_parallel": record.sampler["n_parallel"],',
    '+        "enable_pruning": record.pruning,',
    '+        "rule_a_cap": space.get(RULE_A_CAP_SEARCH_KEY, "on"),',
    '+        "deliver_skip_range": space.get("constant_skip_delivery") == "trial_range",',
    '+        "derived_anchor_domain": anchor is not None,',
    '+        "anchor_holdout_guard": anchor == anchor_domain_tag(True, True),',
    '+    }',
    '+',
    '+',
    '+def open_loopback_search(watcher, params, failed_search_id, seed_start, why, *,',
    '+                         automatic=False, window_trials=None) -> Dict[str, Any]:',
    '     """Close the failed Step 1 search and open a new one with no pins, over the seeds of the',
    "     failing run and the rest of the failed search's declared range, in one ledger transaction:",
    '-    both happen or neither does. The new record names the failed one in `repeat_of`."""',
    '+    both happen or neither does. The new record names the failed one in `repeat_of`.',
    '+    With the dataset pin enabled, use the CLI opener for the replacement and its fresh release."""',
    '     from database_system import DistributedPRNGDatabase as _DBM',
    '     final = _step1_cli_final_params(watcher, params, None)',
    '     db = _DBM()',
    '@@ -1379,6 +1417,45 @@ def open_loopback_search(watcher, params, failed_search_id, seed_start, why) ->',
    '         raise LoopbackError(f"the selected Step 1 search is "',
    '                             f"{None if sel.search is None else sel.search.search_id}, not the one "',
    '                             f"this run used ({failed_search_id}); nothing was closed or opened")',
    '+    if getattr(watcher.config, "step1_manifest_pin", False):',
    '+        import shlex',
    '+',
    '+        ended = sel.search',
    '+        followup = _locked_followup_params(ended, window_trials)',
    '+        command = shlex.join([',
    '+            "python3", "-m", "agents.watcher_agent", "--step1-search-open",',
    '+            "--search-range-start", str(seed_start),',
    '+            "--search-range-end", str(ended.range_end_exclusive),',
    '+            "--search-reason", "B109 failed window", "--search-repeat-of", ended.search_id,',
    '+            "--params", json.dumps(followup),',
    '+        ])',
    '+        omitted = (',
    '+            "The opener uses current search bounds, anchor bounds, session options, "',
    '+            "session filter and generator phase. It starts without warm-start pins or study state."',
    '+        )',
    '+        message = (',
    '+            f"Step 1 search {failed_search_id} ended. {why}. {omitted} "',
    '+            "For a manual open, run the command below. In the separate run, pass "',
    '+            "--step1-manifest-pin and merge these --params into the original run settings, "',
    '+            "including use_persistent_workers, use_range_miner and miner_stripe_size.\\n"',
    '+            f"{command}"',
    '+        )',
    '+        if not automatic:',
    '+            watcher._loopback_refuse_if_stopped()',
    '+            ledger.close_search(failed_search_id, f"STEP1_SEARCH_ENDED: {message}")',
    '+            return {"failed_search_id": failed_search_id, "ended_message": message}',
    '+',
    '+        rec = step1_search_cli(watcher, argparse.Namespace(',
    '+            params=json.dumps(followup), step1_search_close=None, step1_search_status=False,',
    '+            search_range_start=seed_start, search_range_end=ended.range_end_exclusive,',
    '+            search_reason=why, search_repeat_of=ended.search_id,',
    '+        ), replaces_reason=f"STEP1_SEARCH_ENDED: {message}")',
    '+        if isinstance(rec, int):',
    '+            raise LoopbackError(f"the Step 1 opener refused the successor (exit {rec})")',
    '+        return {"failed_search_id": failed_search_id, "new_search_id": rec.search_id,',
    '+                "new_search_range": [rec.range_start, rec.range_end_exclusive],',
    '+                "new_dataset_version_id": rec.dataset_version_id,',
    '+                "followup_params": followup, "omitted_settings": omitted}',
    '     frozen = p05_freeze_dataset(run_label="watcher_loopback")',
    '     presented = step1_presented_configuration(final, None)',
    '     commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],',
    '@@ -1424,6 +1501,144 @@ def p05_freeze_dataset(run_label: str = "watcher"):',
    '     return _dsauth.freeze_for_run(alias, run_label=run_label)',
    ' ',
    ' ',
    '+def _step1_search_before_freeze(final_params, *, closed_notice=False):',
    '+    """Read the open record or the last loop-back close notice without writing."""',
    '+    from contextlib import closing',
    '+    import sqlite3',
    '+    from utils import step1_search_ledger as ledger',
    '+    from utils.seed_coverage_ledger import canonical_coverage_identity',
    '+',
    '+    db = Path("prng_analysis.db").resolve()',
    '+    try:',
    '+        db.stat()',
    '+    except FileNotFoundError:',
    '+        return None',
    '+    family, modes = canonical_coverage_identity(',
    '+        final_params.get("prng_type", "java_lcg"),',
    '+        test_both_modes=bool(final_params.get("test_both_modes", False)),',
    '+    )',
    '+    with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as conn:',
    '+        conn.row_factory = sqlite3.Row',
    '+        conn.execute("BEGIN")',
    '+        tables = {row[0] for row in conn.execute(',
    '+            "SELECT name FROM sqlite_master WHERE type=\'table\'")}',
    '+        if not tables.intersection(ledger.ALL_TABLES):',
    '+            return None',
    '+        ledger.Step1SearchLedger._assert_schema_exact(conn)',
    '+        selector = ledger.selector_key(family, sorted(modes))',
    '+        ids = ledger.Step1SearchLedger._open_ids(conn, selector)',
    '+        if closed_notice:',
    '+            if ids:',
    '+                return None',
    '+            event = conn.execute(',
    '+                f"SELECT search_id, event_type, reason FROM {ledger.T_EVENT} "',
    '+                "WHERE selector_key=? ORDER BY seq DESC LIMIT 1", (selector,),',
    '+            ).fetchone()',
    '+            marker = "STEP1_SEARCH_ENDED: "',
    '+            if (event is not None and event["event_type"] == ledger.EV_CLOSED',
    '+                    and event["reason"].startswith(marker)):',
    '+                return event["search_id"], event["reason"][len(marker):]',
    '+            return None',
    '+        if not ids:',
    '+            return None',
    '+        if len(ids) != 1:',
    '+            raise ledger.Step1SearchLookupError(f"multiple open searches for {family}: {ids}")',
    '+        row = conn.execute(f"SELECT * FROM {ledger.T_SEARCH} WHERE search_id=?", ids).fetchone()',
    '+        if row is None:',
    '+            raise ledger.Step1SearchLookupError(f"open search {ids[0]} has no record")',
    '+        return ledger.Step1SearchLedger._row_to_record(row)',
    '+',
    '+',
    '+def _freeze_step1_search_dataset(record):',
    '+    """Prove the recorded version\'s bytes before making it the run\'s P0.5 freeze."""',
    '+    from miner import dataset_authority as authority',
    '+    from trse_context_io import dataset_identity_from_bytes',
    '+',
    '+    def refuse(reason):',
    '+        return authority.DatasetIdentityError(f"STEP1_SEARCH_{reason}")',
    '+',
    '+    if not record.dataset_version_id:',
    '+        raise refuse("VERSION_UNRECORDED")',
    '+    if not re.fullmatch(r"[0-9a-f]{64}", record.dataset_sha256 or ""):',
    '+        raise refuse("DIGEST_UNRECORDED")',
    '+    filename = f"{record.dataset_version_id}.json"',
    '+    if Path(filename).name != filename:',
    '+        raise refuse("VERSION_OUTSIDE_DATASET_FOLDER")',
    '+    if authority.VERSION_FILENAME_RE.fullmatch(filename) is None:',
    '+        raise refuse("VERSION_NAME_INVALID")',
    '+    folder = Path(REPO_ROOT).resolve()',
    '+    path = folder / filename',
    '+    pointer = str(folder / authority.POINTER_MANIFEST_NAME)',
    '+    try:',
    '+        if path.resolve().parent != folder:',
    '+            raise refuse("VERSION_OUTSIDE_DATASET_FOLDER")',
    '+    except (OSError, RuntimeError) as exc:',
    '+        raise refuse("VERSION_OUTSIDE_DATASET_FOLDER") from exc',
    '+    try:',
    '+        with authority._open_named_version(str(path), pointer) as dataset:',
    '+            identity = dataset_identity_from_bytes(dataset.read(), str(path))',
    '+    except FileNotFoundError as exc:',
    '+        raise refuse("VERSION_MISSING") from exc',
    '+    except (OSError, ValueError, RecursionError, authority.DatasetIdentityError) as exc:',
    '+        raise refuse("VERSION_DAMAGED") from exc',
    '+    if identity["sha256"] != record.dataset_sha256:',
    '+        raise refuse("DIGEST_MISMATCH")',
    '+    if not re.fullmatch(r"[0-9a-f]{64}", record.input_manifest_sha256 or ""):',
    '+        raise refuse("MANIFEST_UNRECORDED")',
    '+    frozen = authority.FrozenDataset(',
    '+        dataset_logical_name="daily3",',
    '+        filename=filename,',
    '+        resolution_source="explicit_version",',
    '+        dataset_lineage_id=record.dataset_lineage_id,',
    '+        manifest_path=pointer,',
    '+        manifest_sha256=record.input_manifest_sha256,',
    '+        frozen_utc=authority._utc_now_iso(),',
    '+        frozen_on_node=authority.local_node_identity(),',
    '+        **identity,',
    '+    )',
    '+    return authority.freeze_run_dataset(frozen, run_label="watcher_step1")',
    '+',
    '+',
    '+def _prepare_step1_dataset_freeze(watcher, params, pin_bundle, *, step=1):',
    '+    """Prove the selected open search\'s dataset before taking a process freeze."""',
    '+    if not getattr(watcher.config, "step1_manifest_pin", False):',
    '+        return None',
    '+    from miner import dataset_authority as authority',
    '+',
    '+    if authority.get_frozen_dataset() is not None:',
    '+        return None',
    '+    final = params or {}',
    '+    try:',
    '+        try:',
    '+            final = _step1_cli_final_params(watcher, params, pin_bundle)',
    '+        except (FileNotFoundError, json.JSONDecodeError):',
    '+            if step == 1:',
    '+                # The existing Step 1 and loop-back paths report settings failures.',
    '+                return None',
    '+            raise',
    '+        if step != 1 or any(key in final for key in _P05_DATASET_PARAM_KEYS):',
    '+            record = _step1_search_before_freeze(final)',
    '+            if record is not None:',
    '+                _freeze_step1_search_dataset(record)',
    '+            else:',
    '+                p05_freeze_dataset(run_label=f"watcher_step{step}")',
    '+    except authority.DatasetAuthorityError as exc:',
    '+        message = f"DATASET_AUTHORITY_P0_5: {exc}"',
    '+        logger.error("Step %d blocked before dispatch: %s", step, message)',
    '+        print(f"❌ {message}")',
    '+        return {"success": False, "error": message, "blocked_by": "dataset_authority_p0_5"}',
    '+    except Exception as exc:',
    '+        message = (f"STEP1_SEARCH_LOOKUP_FAILED: the Step 1 search for "',
    '+                   f"{final.get(\'prng_type\', \'java_lcg\')} could not be "',
    '+                   f"resolved: {type(exc).__name__}: {exc}. Step 1 is BLOCKED; there is "',
    '+                   f"no fallback to seed_start=0 and no default search.")',
    '+        logger.error("Step %d blocked before dispatch: %s", step, message)',
    '+        print(f"❌ {message}")',
    '+        return {"success": False, "error": message, "blocked_by": "step1_search_lookup_failed",',
    '+                STEP1_SEARCH_RESULT_KEY: _s1_result_lookup_failed()}',
    '+    return None',
    '+',
    '+',
    ' def p05_resolve_dataset_path(p: str) -> str:',
    '     """Map a declared dataset path onto the run\'s frozen ABSOLUTE version path.',
    ' ',
    '@@ -1551,7 +1766,8 @@ class Step0InvocationError(Exception):',
    ' ',
    ' ',
    ' def resolve_step0_invocation(params: Optional[Dict[str, Any]] = None,',
    '-                             manifest_path: Optional[str] = None) -> Dict[str, Any]:',
    '+                             manifest_path: Optional[str] = None, *,',
    '+                             use_search_version: bool = False) -> Dict[str, Any]:',
    '     """[fix pass 3, Beta R2 findings 2 and 3] Step 0\'s effective invocation, resolved ONCE.',
    ' ',
    '     Both the Step 0 freshness check and the Step 0 command take their dataset, output',
    '@@ -1595,9 +1811,19 @@ def resolve_step0_invocation(params: Optional[Dict[str, Any]] = None,',
    ' ',
    '     try:',
    '         frozen = p05_freeze_dataset(run_label="watcher_step0")',
    '+        from miner import dataset_authority as authority',
    '+',
    '         for key in _P05_DATASET_PARAM_KEYS:',
    '             if key in final:',
    '-                final[key] = p05_resolve_dataset_path(resolve_repo_path(str(final[key])))',
    '+                path = resolve_repo_path(str(final[key]))',
    '+                if (use_search_version and frozen.resolution_source == "explicit_version"',
    '+                        and authority.VERSION_FILENAME_RE.fullmatch(Path(path).name)):',
    '+                    if path != frozen.path:',
    '+                        logger.info("[P0.5] Step 0 uses locked version %s in place of %s",',
    '+                                    frozen.path, path)',
    '+                    final[key] = frozen.path',
    '+                else:',
    '+                    final[key] = p05_resolve_dataset_path(path)',
    '         required = [p05_resolve_dataset_path(resolve_repo_path(p)) for p in required_inputs]',
    '     except Exception as e:                       # every dataset-authority failure, P0.5',
    '         raise Step0InvocationError(f"{type(e).__name__}: {e}", p05=True)',
    '@@ -2659,6 +2885,10 @@ class WatcherAgent:',
    '                 return self.run_step(step, params, _pin_bundle=_pin_bundle, _loop=_loop)',
    '             finally:',
    '                 self._loop_ctx = _prev_loop_ctx',
    '+        if step in (0, 1):',
    '+            refused = _prepare_step1_dataset_freeze(self, params, _pin_bundle, step=step)',
    '+            if refused is not None:',
    '+                return refused',
    "         _n1 = getattr(self, '_n1_record', None)  # [N1 item 6 lane N] applied-values record; absent when off",
    '         if _n1 is not None and not _n1.in_dispatch:  # [N1] one dispatch wrapper records what the step applies',
    '             return _n1.dispatch(type(self).run_step, self, step, params, _pin_bundle=_pin_bundle, _loop=_loop)  # [N1] [ITEM6 sync] _loop passed through',
    '@@ -2716,7 +2946,8 @@ class WatcherAgent:',
    '             try:',
    '                 _step0_inv = resolve_step0_invocation(',
    '                     params, manifest_path=os.path.join(self.config.manifests_dir,',
    '-                                                       STEP_MANIFESTS[0]))',
    '+                                                       STEP_MANIFESTS[0]),',
    '+                    use_search_version=getattr(self.config, "step1_manifest_pin", False))',
    '             except Step0InvocationError as _s0e:',
    '                 if _s0e.p05:',
    '                     _msg = f"DATASET_AUTHORITY_P0_5: {_s0e}"',
    '@@ -2754,6 +2985,15 @@ class WatcherAgent:',
    '                 else:',
    '                     logger.debug(f"Skipping param \'{key}\' - not declared in step {step} manifest")',
    ' ',
    '+        if step > 1 and getattr(self.config, "step1_manifest_pin", False):',
    '+            from miner.dataset_authority import LEGACY_ALIAS_NAME',
    '+',
    '+            if any(Path(path).name == LEGACY_ALIAS_NAME',
    '+                   for path in manifest_data.get("required_inputs", ())):',
    '+                refused = _prepare_step1_dataset_freeze(self, params, _pin_bundle, step=step)',
    '+                if refused is not None:',
    '+                    return refused',
    '+',
    '         # FRESHNESS CHECK (Phase 1 Patch v1.1.2)',
    '         # [S152] --force-step bypass: treat output as stale for forced steps',
    "         _force_steps = getattr(self.config, 'force_steps', None) or set()",
    '@@ -2890,6 +3130,10 @@ class WatcherAgent:',
    '         #      (requirement 5).',
    '         _p05_dataset_keys = [k for k in _P05_DATASET_PARAM_KEYS if k in final_params]',
    '         if _p05_dataset_keys:',
    '+            if step > 1:',
    '+                refused = _prepare_step1_dataset_freeze(self, params, _pin_bundle, step=step)',
    '+                if refused is not None:',
    '+                    return refused',
    '             from miner import dataset_authority as _dsauth',
    '             from miner.range_miner_worker import (',
    '                 DatasetProvisioningError as _P05ProvErr,',
    '@@ -2898,7 +3142,14 @@ class WatcherAgent:',
    '                 _p05_frozen = p05_freeze_dataset(run_label=f"watcher_step{step}")',
    '                 for _k in _p05_dataset_keys:',
    '                     _p05_before = final_params[_k]',
    '-                    final_params[_k] = p05_resolve_dataset_path(str(_p05_before))',
    "+                    # A full-dataset step must use the open search's version even",
    '+                    # when its argument names a different published version.',
    '+                    if (step > 1 and getattr(self.config, "step1_manifest_pin", False)',
    '+                            and _p05_frozen.resolution_source == "explicit_version"',
    '+                            and _dsauth.VERSION_FILENAME_RE.fullmatch(Path(str(_p05_before)).name)):',
    '+                        final_params[_k] = _p05_frozen.path',
    '+                    else:',
    '+                        final_params[_k] = p05_resolve_dataset_path(str(_p05_before))',
    '                     if final_params[_k] != _p05_before:',
    '                         logger.info(',
    '                             "[P0.5] step %d param %s: %s -> %s",',
    '@@ -3265,6 +3516,17 @@ class WatcherAgent:',
    '                 STEP1_PIN_SOURCE_MARKER, ",".join(sorted(_step1_pin)),',
    '             )',
    ' ',
    '+        streaming_kwargs = {}',
    '+        if step == 1 and getattr(self.config, "step1_manifest_pin", False):',
    '+            if final_params.get("lottery_file") != _p05_frozen.path:',
    '+                message = "STEP1_MANIFEST_PIN_INVALID: lottery_file must equal the frozen dataset path."',
    '+                logger.error("Step %d blocked before dispatch: %s", step, message)',
    '+                print(f"❌ {message}")',
    '+                return {"success": False, "error": message,',
    '+                        "blocked_by": "step1_manifest_pin_invalid"}',
    '+            cmd.append("--require-parent-manifest")',
    '+            streaming_kwargs["parent_frozen_dataset"] = _p05_frozen',
    '+',
    '         if _n1 is not None:  # [N1] point A: resolve offers and non-default keys against the built argv',
    '             _n1.build_rows(step, default_params, final_params, params, cmd, manifest_data, _step1_pin)  # [N1]',
    '         # [STEP1-SEARCH S6] A Step 1 run reached through WATCHER without its search id',
    '@@ -3311,7 +3573,8 @@ class WatcherAgent:',
    '             result = self._run_step_streaming(',
    '                 cmd,',
    '                 step,',
    '-                _timeout_min * 60',
    '+                _timeout_min * 60,',
    '+                **streaming_kwargs,',
    '             )',
    '             if result.returncode != 0:',
    '                 logger.error(f"Step {step} failed with code {result.returncode}")',
    '@@ -3889,7 +4152,7 @@ class WatcherAgent:',
    '                     env.get("TFM_RIG_SET_ID", "<none>"), xs.set_id())',
    '         return xs.rig_profile',
    ' ',
    '-    def _run_step_streaming(self, cmd, step, timeout_seconds):',
    '+    def _run_step_streaming(self, cmd, step, timeout_seconds, *, parent_frozen_dataset=None):',
    '         """',
    '         Run command with live output streaming.',
    '         Adapted from complete_whitepaper_workflow_with_meta_optimizer.py',
    '@@ -3905,6 +4168,9 @@ class WatcherAgent:',
    '         # Environment with unbuffered Python output',
    '         env = os.environ.copy()',
    '         env["PYTHONUNBUFFERED"] = "1"',
    '+        if parent_frozen_dataset is not None:',
    '+            env["TFM_STEP1_PARENT_MANIFEST_SHA256"] = parent_frozen_dataset.manifest_sha256',
    '+            env["TFM_STEP1_PARENT_FROZEN_DATASET"] = json.dumps(parent_frozen_dataset.to_provenance())',
    "         if step in (2, 3):  # [s42a O-6] hand the frozen set's rig profile down to Steps 2-3",
    '             self._hand_down_rig_profile(env, step)',
    '         ',
    '@@ -4329,6 +4595,9 @@ class WatcherAgent:',
    '         """Before Step 1: step results standing for a window that an earlier start left unsettled, so',
    '         it is dealt with now and the failed search is not run again. Otherwise None, after noting that',
    '         the window Step 1 is about to make will have to be judged."""',
    '+        refused = _prepare_step1_dataset_freeze(self, lb["params"], lb.get("pins"))',
    '+        if refused is not None:',
    '+            return refused',
    '         running = None',
    '         try:',
    '             from utils.step1_search_ledger import SEL_SEARCH_COMPLETE',
    '@@ -4482,9 +4751,12 @@ class WatcherAgent:',
    '                       if k not in LOOPBACK_DROPPED_PARAMS}',
    '             if lb["policy"]["window_trials"] is not None:',
    '                 params["window_trials"] = lb["policy"]["window_trials"]',
    '+            open_kwargs = {}',
    '+            if getattr(self.config, "step1_manifest_pin", False):',
    '+                open_kwargs = {"automatic": True, "window_trials": lb["policy"]["window_trials"]}',
    '             search = open_loopback_search(',
    '                 self, params, self._step1_search_id, trigger["seed_start"],',
    '-                f"B109 loop-back {attempt}/{limit}: {trigger[\'why\']}")',
    '+                f"B109 loop-back {attempt}/{limit}: {trigger[\'why\']}", **open_kwargs)',
    '         except Exception as e:',
    '             why = (f"{trigger[\'why\']}; no loop-back: {e}" if trigger else',
    '                    str(e) if results.get("unfinished_loopback") else',
    '@@ -4515,6 +4787,18 @@ class WatcherAgent:',
    '             return False, AgentDecision(',
    '                 success_condition_met=False, confidence=0.0, reasoning=why[:500],',
    '                 recommended_action="escalate", parse_method="step1_loopback")',
    '+        if "ended_message" in search:',
    '+            message = search["ended_message"]',
    '+            self._report_ended_search(step, context.run_number, search["failed_search_id"], message)',
    '+            lb["ended_message"] = message',
    '+            self._pipeline_running = False',
    '+            return True, decision',
    '+        followup = search.pop("followup_params", None)',
    '+        omitted = search.pop("omitted_settings", None)',
    '+        if followup is not None:',
    '+            from miner import dataset_authority as authority',
    '+            authority.clear_frozen_dataset()',
    '+            params.update(followup)',
    '         lb["params"], lb["pins"] = params, None',
    '         lb["work"]["searches_replaced"].append([search["failed_search_id"], search["new_search_id"]])',
    '         record = {"step": step, "step_name": STEP_NAMES.get(step, "Unknown"),',
    '@@ -4527,14 +4811,42 @@ class WatcherAgent:',
    '         self._log_decision(record)',
    '         logger.warning("[B109] LOOP-BACK %d/%d to Step 1: %s. Search %s -> %s", attempt, limit,',
    '                        trigger["why"], search["failed_search_id"], search["new_search_id"])',
    '-        notify_telegram(safe_text(lambda: build_step_message(',
    '-            "LOOP-BACK", step, trigger["why"],',
    '-            changed=(f"pins off; Step 1 search {search[\'failed_search_id\'][:16]} replaced by "',
    '-                     f"{search[\'new_search_id\'][:16]}"),',
    '-            next_action=f"new window search at Step 1 (loop-back {attempt} of {limit})")))',
    '+        if followup is not None:',
    '+            if not self._loopback_stop():',
    '+                self._report_ended_search(step, context.run_number, search["failed_search_id"],',
    '+                                          f"{trigger[\'why\']}. {omitted}", search["new_search_id"])',
    '+        else:',
    '+            notify_telegram(safe_text(lambda: build_step_message(',
    '+                "LOOP-BACK", step, trigger["why"],',
    '+                changed=(f"pins off; Step 1 search {search[\'failed_search_id\'][:16]} replaced by "',
    '+                         f"{search[\'new_search_id\'][:16]}"),',
    '+                next_action=f"new window search at Step 1 (loop-back {attempt} of {limit})")))',
    '         self.current_step = 1',
    '         return True, decision',
    ' ',
    '+    def _report_ended_search(self, step, run_number, search_id, message, successor_id=None):',
    '+        if os.path.lexists(self.config.log_file):',
    '+            raw, _ = _loopback_hashed_read(self.config.log_file)',
    '+            for line in raw.splitlines():',
    '+                try:',
    '+                    entry = json.loads(line)',
    '+                except (ValueError, UnicodeError):',
    '+                    continue  # a torn line is no proof of a notice',
    '+                if (isinstance(entry, dict) and entry.get("action") == "step1_search_ended"',
    '+                        and entry.get("search_id") == search_id):',
    '+                    return',
    '+        changed = f"Step 1 search {search_id} ended"',
    '+        next_action = "Open the next search before starting the run."',
    '+        if successor_id is not None:',
    '+            changed += f". Step 1 search {successor_id} began"',
    '+            next_action = "Run the successor at Step 1."',
    '+        print(message)',
    '+        if notify_telegram(safe_text(lambda: build_step_message(',
    '+                "SEARCH ENDED", step, message, changed=changed, next_action=next_action))):',
    '+            self._log_decision({"step": step, "step_name": STEP_NAMES.get(step, "Unknown"),',
    '+                                "run_number": run_number, "action": "step1_search_ended",',
    '+                                "search_id": search_id, "reasoning": message})',
    '+',
    '     def run_pipeline(self, start_step: int = 1, end_step: int = 6, params: Dict[str, Any] = None,',
    '                      *, _operator_pin_params: Dict[str, Any] = None, _operator_take_over: Optional[str] = None):',
    '         """',
    '@@ -4951,10 +4951,11 @@',
    '                         **window, **counted, "why": f"Steps 2 to {last} passed after the note, in a run "',
    '                                                     "that names no writer (switch off)"})',
    '                     return None',
    '+                start = _step_to_start_after_halt(self, 2)',
    '                 why = ("Step 1 kept enough own survivors, the later steps have no recorded result. To judge it: "',
    '                        + ("log the clear, run python3 -m agents.watcher_agent --clear-halt alone, "',
    '-                          "then run --run-pipeline --start-step 2 separately" if configured_halt() else',
    '-                          "--clear-halt --run-pipeline --start-step 2"))',
    '+                          f"then run --run-pipeline --start-step {start} separately" if configured_halt() else',
    '+                          f"--clear-halt --run-pipeline --start-step {start}"))',
    '             except Exception as e:',
    '                 why = f"its own survivors could not be counted: {type(e).__name__}: {e}"',
    '         return {"why": f"an earlier WATCHER ended before it judged this window: {why}",',
    '@@ -4678,6 +4990,47 @@ class WatcherAgent:',
    '                 logger.info(f"STEP {step}: {STEP_NAMES.get(step, \'Unknown\')} (run #{run_number})")',
    '                 logger.info(f"{\'=\'*60}")',
    ' ',
    '+                if step == 1 and getattr(getattr(self, "config", None), "step1_manifest_pin", False):',
    '+                    try:',
    '+                        final = _step1_cli_final_params(self, params, _pin_bundle)',
    '+                        closed = _step1_search_before_freeze(final, closed_notice=True)',
    '+                    except Exception:',
    '+                        # The regular Step 1 lookup handles settings and ledger failures.',
    '+                        final = closed = None',
    '+                    if closed is not None:',
    '+                        search_id, message = closed',
    '+                        self._report_ended_search(step, run_number, search_id, message)',
    '+                        outcome.update(failed_step=step, error=message)',
    '+                        break',
    '+                    if _lb and final is not None:',
    '+                        try:',
    '+                            successor = _step1_search_before_freeze(final)',
    '+                        except Exception:',
    '+                            successor = None  # Step 1 handles lookup failures',
    '+                        if successor is not None and successor.opened_by_ref.startswith(LOCKED_LOOPBACK_REF):',
    '+                            from miner import dataset_authority as authority',
    '+                            params = {**{k: v for k, v in (params or {}).items()',
    '+                                         if k not in LOOPBACK_DROPPED_PARAMS},',
    '+                                      **_locked_followup_params(successor)}',
    '+                            from database_system import DistributedPRNGDatabase',
    '+                            ledger = DistributedPRNGDatabase().step1_search_ledger()',
    '+                            previous = ledger.get_search(successor.repeat_of)',
    '+                            if previous is not None:',
    '+                                previous_name = f"{previous.dataset_version_id}.json"',
    '+                                for key in _P05_DATASET_PARAM_KEYS:',
    '+                                    if key in params and Path(str(params[key])).name == previous_name:',
    '+                                        params[key] = authority.LEGACY_ALIAS_NAME',
    '+                            _lb["params"], _lb["pins"], _pin_bundle = params, None, None',
    '+                            while successor.opened_by_ref.startswith(LOCKED_LOOPBACK_REF):',
    '+                                self._report_ended_search(',
    '+                                    step, run_number, successor.repeat_of,',
    '+                                    "WATCHER opened the successor on the newest release at opening.",',
    '+                                    successor.search_id)',
    '+                                if previous is None:',
    '+                                    break',
    '+                                successor = previous',
    '+                                previous = ledger.get_search(successor.repeat_of) if successor.repeat_of else None',
    '+',
    '                 if _lb and step == 1:  # [B109] the generation this Step 1 will build on',
    '                     try:',
    '                         _lb_gen = read_current_generation()',
    '@@ -4756,6 +5109,9 @@ class WatcherAgent:',
    '                 if _lb:  # [B109] a failing window: back to Step 1 with a new search and no pins',
    '                     _lb_looped, decision = self._try_loopback(step, results, decision, context, _lb)',
    '                     if _lb_looped:',
    '+                        if "ended_message" in _lb:',
    '+                            outcome.update(failed_step=step, error=_lb["ended_message"])',
    '+                            break',
    '                         params, _pin_bundle, training_health_retries = _lb["params"], _lb["pins"], 0',
    '                         if progress:',
    '                             progress.complete_step(step, success=False, score=0.0)',
    '@@ -5592,6 +5948,8 @@ def main(*, legacy_clear=False):',
    '                              "window, or without a name. Does nothing while step1_loopback.mode is off")',
    '     parser.add_argument("--approve", action="store_true",',
    '                         help="Approve pending Chapter 13 request and execute pipeline")',
    '+    parser.add_argument("--step1-manifest-pin", action="store_true",',
    '+                        help="Require the Step 1 child to verify and use WATCHER\'s frozen dataset.")',
    "     # [STEP1-SEARCH stage 1 — S2] The operator's ONLY route to open, close or read a Step",
    '     # 1 search. Opening writes the record and exits; it runs no step. The configuration',
    '     # (including the seven pins, via the existing --params route) is the one a run would',
    '@@ -5644,6 +6002,7 @@ def main(*, legacy_clear=False):',
    '         auto_proceed_threshold=args.threshold,',
    '         use_llm=not args.no_llm,',
    '         use_grammar=not args.no_grammar,',
    '+        step1_manifest_pin=args.step1_manifest_pin,',
    '         force_steps=set(args.force_steps) if args.force_steps else set(),  # [S152]',
    '         # [S95] Step 5 NN Optuna needs more time (20 trials × ~35min × 2 GPUs)',
    '         # [S121] Step 0 TRSE is fast (~5s) — explicit override prevents default 120min wait',
]



def _b175_undo(watcher_source):
    if "    step1_manifest_pin: bool = False\n" not in watcher_source:
        return watcher_source
    lines = watcher_source.split("\n")
    for old, new in reversed(_patch_hunks(B175_HUNKS)):
        matches = [i for i in range(len(lines) - len(new) + 1) if lines[i:i + len(new)] == new]
        assert len(matches) == 1, ("B175 hunk not in live WATCHER as recorded", new)
        at, = matches
        lines[at:at + len(new)] = old
    return "\n".join(lines)


def _b109_patch_lines():
    import hashlib
    raw = B109_PATCH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == B109_SHA256, ("not the registered B109 patch", str(B109_PATCH))
    return raw.decode().splitlines()


def _b109_plus():
    return [l for l in _b109_patch_lines() if l.startswith("+") and not l.startswith("+++")]


def _b109_undo(text):
    """The lines of agents/watcher_agent.py with the B109 hunks reverse-applied (unchanged when not installed)."""
    if not any(B109_MARK in l for l in text):
        return text
    for old, new in reversed(_patch_hunks(_b109_patch_lines())):
        at = [i for i in range(len(text) - len(new) + 1) if text[i:i + len(new)] == new]
        assert len(at) == 1, ("B109 hunk not in the code as recorded", len(at), new[:8])
        text[at[0]:at[0] + len(new)] = old
    return text


def _s109b_method(name, watcher_source):
    """The WatcherAgent method `name` as it was before the s109b patch (its hunks reverse-applied), and before
    the B109 patch that landed on top of it."""
    text = _b109_undo(watcher_source.split("\n"))
    for old, new in reversed(_s109b_hunks()):
        k = next(i for i in range(len(text) - len(new) + 1) if text[i:i + len(new)] == new)
        text[k:k + len(new)] = old
    return _watcher_method(name, "\n".join(text))


def _watcher_method(name, source):
    import ast
    text = source.split("\n")
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "WatcherAgent")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return [l + "\n" for l in text[fn.lineno - 1:fn.end_lineno]]


def _w3_patch_lines():
    """[W3 2026-11-27] (+lines, -lines) of agents/watcher_agent.py in docs/drafts/unit_w/W3_OWNER_LAND.patch."""
    p = WORKTREE / "docs" / "drafts" / "unit_w" / "W3_OWNER_LAND.patch"
    plus, minus, sec = [], [], None
    for l in (p.read_text().splitlines() if p.is_file() else []):
        if l.startswith("diff --git "):
            sec = l.split(" b/")[-1]
        elif sec == "agents/watcher_agent.py" and l.startswith("+") and not l.startswith("+++"):
            plus.append(l)
        elif sec == "agents/watcher_agent.py" and l.startswith("-") and not l.startswith("---"):
            minus.append(l)
    return plus, minus


# [s42a O-6 hand-down, WATCHER_HANDDOWN_V2_20261202.patch, sha256 prefix 17da80f2] WATCHER V2 adds one
# method (_hand_down_rig_profile) and its 2-line call site in _run_step_streaming: 44 '+' lines against
# BASE_REV, exact text taken from that patch (the patch file is not in this tree, so the lines are
# recorded here verbatim). Same handling as the owner patches above: when the patch is installed every
# line must be present in the diff (checked) and only those lines are removed; any line not in an
# allowed patch still fails the count.
ITEM7_U3_MARK = ('            except Exception as _ne:  # [ITEM7 U3] gate launch: intent row not durable '
                 '-> no child')
# [ITEM7 U3 2026-12-01, registered s99f 2026-12-04] item 7 Lane 1 U3's owner-by-hand hunk in
# _run_step_streaming (docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch): the N1
# arm_launch call wrapped in try/except; its 7 lines that carry no [N1] tag, word for word.
ITEM7_U3_PLUS = [
    '+            try:',
    '+' + ITEM7_U3_MARK,
    '+                if _lh is not None:',
    '+                    _lh.launch_failed(_lk, getattr(_ne, "code", type(_ne).__name__))',
    '+                    if hasattr(_lh, "refuse"):',
    '+                        _lh.refuse(getattr(_ne, "code", "N1_GATE_INTENT_FAILED"), str(_ne))',
    '+                raise',
]
WATCHER_V2_MARK = '    def _hand_down_rig_profile(self, env, step):'
WATCHER_V2_PLUS = [
    '+    def _hand_down_rig_profile(self, env, step):',
    '+        """[s42a O-6] Owner ruling 2026-12-01 (OWNER_RULING_o6_automatic_20261201.txt):',
    '+        "WATCHER hands its own rig addresses down to Steps 2 and 3, so they always match."',
    '+',
    '+        Sets env["TFM_RIG_PROFILE"] to the NAME of the profile this process froze',
    '+        (e.g. "proxmox", never "default"), so the Step 2-3 child resolves that profile',
    "+        (step23_endpoints.py) even if rig_profiles_config.json's default_profile is",
    "+        edited after the freeze. Overrides any value inherited from WATCHER's own",
    '+        environment, including the opt-out "config": under WATCHER the frozen set wins.',
    '+        Resolver owner, so the non-counting peek (same reason as _ensure_execution_set).',
    '+        No frozen set: env is left as is (the child then follows the map default',
    '+        itself, or stops if it cannot resolve one). Returns the name handed down, or None.',
    '+        [s45f H1] Also sets env["TFM_RIG_SET_ID"] to the frozen set\'s id',
    '+        (step23_endpoints.handdown_set_id), so a child that resolves a different set',
    '+        (an endpoint edited after the freeze) refuses (rc 2) instead of reaching it.',
    '+        """',
    '+        try:',
    '+            from execution_set import _peek_execution_set',
    '+            xs = _peek_execution_set()',
    '+        except ImportError:',
    '+            xs = None',
    '+        if xs is None:',
    '+            logger.warning("[s42a O-6] Step %d: no frozen execution set to hand down; "',
    '+                           "the child resolves the rig profile itself", step)',
    '+            return None',
    '+        prev = env.get("TFM_RIG_PROFILE")',
    '+        if prev and prev != xs.rig_profile:',
    '+            logger.warning("[s42a O-6] Step %d: TFM_RIG_PROFILE=%r in WATCHER\'s environment "',
    '+                           "replaced by the frozen set\'s profile %r", step, prev, xs.rig_profile)',
    '+        env["TFM_RIG_PROFILE"] = xs.rig_profile',
    '+        env.pop("TFM_RIG_SET_ID", None)  # [s45f H1] never pass on a stale inherited id',
    '+        try:',
    '+            from step23_endpoints import handdown_set_id',
    '+            env["TFM_RIG_SET_ID"] = handdown_set_id(xs)',
    '+        except Exception as e:  # the child cannot resolve without step23_endpoints either',
    '+            logger.error("[s45f H1] Step %d: set id not handed down (%s: %s); the child "',
    '+                         "checks the profile name only", step, type(e).__name__, e)',
    '+        logger.info("[s42a O-6] Step %d child: TFM_RIG_PROFILE=%s TFM_RIG_SET_ID=%s "',
    '+                    "(frozen set %s)", step, xs.rig_profile,',
    '+                    env.get("TFM_RIG_SET_ID", "<none>"), xs.set_id())',
    '+        return xs.rig_profile',
    '+',
    "+        if step in (2, 3):  # [s42a O-6] hand the frozen set's rig profile down to Steps 2-3",
    '+            self._hand_down_rig_profile(env, step)',
]


# Exact B143/B144 changes against the watcher immediately before this package.
# Reverse these changes in the live text before applying the historical allowances.
B143_B144_HUNKS = [
    '@@ -1408,6 +1408,30 @@ def check_output_freshness(step: int) -> tuple:',
    '     return True, f"Fresh: {primary_output} ({output_time_str})", False',
    ' ',
    ' ',
    '+def check_step3_history_freshness(params: Dict[str, Any]) -> Tuple[bool, str]:',
    '+    """Match the Step 3 aggregate and the history bytes named by its invocation."""',
    '+    from utils.step2_config import HIST_FIELDS, sha256_file',
    '+',
    '+    try:',
    '+        _, primary_output = get_step_io_from_manifest(3)',
    '+        output = Path(primary_output)',
    '+        # The Step 3 shell and its relative arguments use the child working directory.',
    '+        if output.parent.resolve() != Path.cwd():',
    '+            return False, "STALE: Step 3 output is outside the child working directory"',
    '+        record = json.loads(output.with_suffix(".history_inputs.json").read_bytes())',
    '+        if record["aggregate_sha256"] != sha256_file(output):',
    '+            return False, "STALE: Step 3 aggregate differs from its history record"',
    '+        for history, field, _ in HIST_FIELDS:',
    '+            path = params[f"{history}_history"]',
    '+            if not path or isinstance(path, bool):',
    '+                return False, f"STALE: Step 3 has no explicit {history} history argument"',
    '+            if record[field] != sha256_file(str(path)):',
    '+                return False, f"STALE: Step 3 {history} history differs from its history record"',
    '+    except (OSError, ValueError, KeyError, TypeError) as exc:',
    '+        return False, f"STALE: Step 3 history hashes could not be verified: {exc}"',
    '+    return True, "Step 3 aggregate and both history hashes match"',
    '+',
    '+',
    ' STEP0_IDENTITY_PARAM_KEYS = ("k_clusters", "recommended_window_size")',
    ' ',
    ' ',
    '@@ -2584,6 +2608,32 @@ class WatcherAgent:',
    '                 return {"success": False, "error": f"HARD: {_s0e}",',
    '                         "blocked_by": "freshness_hard_failure"}',
    ' ',
    '+        # Try to load default params from manifest',
    '+        default_params = {}',
    '+        manifest_data = {}',
    '+        manifest_name = STEP_MANIFESTS.get(step)',
    '+        if manifest_name:',
    '+            manifest_path = os.path.join(self.config.manifests_dir, manifest_name)',
    '+            if os.path.exists(manifest_path):',
    '+                try:',
    '+                    with open(manifest_path) as f:',
    '+                        manifest_data = json.load(f)',
    '+                    default_params = manifest_data.get("default_params", {})',
    '+                    logger.debug(f"Loaded default params: {list(default_params.keys())}")',
    '+                except Exception as e:',
    '+                    logger.warning(f"Could not load manifest defaults: {e}")',
    '+',
    '+        # Merge params: user params override defaults (STEP-SCOPED)',
    '+        final_params = {**default_params}',
    '+        if params:',
    "+            # Only merge params that this step's manifest declares (Team Beta: step-scoped filtering)",
    '+            allowed_params = set(default_params.keys())',
    '+            for key, value in params.items():',
    '+                if key in allowed_params:',
    '+                    final_params[key] = value',
    '+                else:',
    '+                    logger.debug(f"Skipping param \'{key}\' - not declared in step {step} manifest")',
    '+',
    '         # FRESHNESS CHECK (Phase 1 Patch v1.1.2)',
    '         # [S152] --force-step bypass: treat output as stale for forced steps',
    "         _force_steps = getattr(self.config, 'force_steps', None) or set()",
    '@@ -2604,10 +2654,13 @@ class WatcherAgent:',
    '                 "blocked_by": "freshness_hard_failure"',
    '             }',
    '         ',
    '+        if is_fresh and step == 3:',
    '+            is_fresh, freshness_msg = check_step3_history_freshness(final_params)',
    '+',
    '         # [STEP1-SEARCH S5] For Step 1 ONLY, file times no longer skip it: Step 1 is due',
    '         # when the open search has a gap, and that is decided by the search lookup below',
    '-        # (no open search / search complete are clean stops there). Every other step keeps',
    '-        # the freshness check unchanged. The hard-failure branch above still applies.',
    '+        # (no open search / search complete are clean stops there).',
    '+        # The hard-failure branch above still applies.',
    '         if is_fresh and step == 1:',
    '             logger.info(',
    '                 "Step 1: %s - NOT skipped: Step 1 is due when its open search has a gap "',
    '@@ -2625,31 +2678,6 @@ class WatcherAgent:',
    ' ',
    ' ',
    ' ',
    '-        # Try to load default params from manifest',
    '-        default_params = {}',
    '-        manifest_name = STEP_MANIFESTS.get(step)',
    '-        if manifest_name:',
    '-            manifest_path = os.path.join(self.config.manifests_dir, manifest_name)',
    '-            if os.path.exists(manifest_path):',
    '-                try:',
    '-                    with open(manifest_path) as f:',
    '-                        manifest_data = json.load(f)',
    '-                    default_params = manifest_data.get("default_params", {})',
    '-                    logger.debug(f"Loaded default params: {list(default_params.keys())}")',
    '-                except Exception as e:',
    '-                    logger.warning(f"Could not load manifest defaults: {e}")',
    '-',
    '-        # Merge params: user params override defaults (STEP-SCOPED)',
    '-        final_params = {**default_params}',
    '-        if params:',
    "-            # Only merge params that this step's manifest declares (Team Beta: step-scoped filtering)",
    '-            allowed_params = set(default_params.keys())',
    '-            for key, value in params.items():',
    '-                if key in allowed_params:',
    '-                    final_params[key] = value',
    '-                else:',
    '-                    logger.debug(f"Skipping param \'{key}\' - not declared in step {step} manifest")',
    '-',
    '         # [W3 2026-11-27] one run id per Step 5 dispatch, made here (after any freshness skip) when the manifest',
    "         # declares binding_run_id; always overwrites a caller's value. Stamped on every result returned below.",
    '         _w3_run = None',
    '@@ -4214,6 +4242,9 @@ class WatcherAgent:',
    '         """',
    '         Run the full pipeline from start_step to end_step.',
    ' ',
    '+        Returns an outcome with success only when the requested range completes.',
    "+        A halted step includes failed_step and the child's return_code, if any.",
    '+',
    '         Args:',
    '             start_step: First step to run (1-6)',
    '             end_step: Last step to run (1-6)',
    '@@ -4285,8 +4316,11 @@ class WatcherAgent:',
    '                 print("Reason: Unknown (halt file exists)")',
    '             print(f"\\nTo resume: python3 -m agents.watcher_agent --clear-halt")',
    '             print("="*60 + "\\n")',
    '-            return',
    '+            return {"success": False, "error": "Pipeline blocked by safety halt",',
    '+                    "blocked_by": "safety_halt", "safety_start_blocked": True}',
    '         self._pipeline_running = True',
    '+        outcome = {"success": False}',
    '+        step_started = False',
    "         _why_normal_end = False  # [W2 2026-11-27] invocation-local; True only at the loop's normal end (below)",
    '         training_health_retries = 0  # Session 76: RETRY param-threading counter',
    '         self.current_step = start_step',
    '@@ -4315,6 +4349,10 @@ class WatcherAgent:',
    '                 # Safety check',
    '                 if not check_safety():',
    '                     logger.error("Safety halt detected - stopping pipeline")',
    '+                    outcome["blocked_by"] = "safety_halt"',
    '+                    if not step_started:',
    '+                        outcome["safety_start_blocked"] = True',
    '+                        outcome["error"] = "Pipeline blocked by safety halt"',
    '                     break',
    ' ',
    '                 step = self.current_step',
    '@@ -4342,6 +4380,7 @@ class WatcherAgent:',
    '                     _lb["model_before"] = step5_model_hashes()',
    ' ',
    '                 # Run the step ([B109] or first settle the window an earlier stop or kill left)',
    '+                step_started = True',
    '                 results = (_lb and step == 1 and self._loopback_resume(_lb)) or self.run_step(',
    '                     step, params, _pin_bundle=_pin_bundle)',
    ' ',
    '@@ -4417,6 +4456,11 @@ class WatcherAgent:',
    '                                                             reasoning=getattr(decision, "reasoning", None))))',
    ' ',
    '                 if not should_continue:',
    '+                    # _handle_proceed stops the loop at the final pipeline step.',
    '+                    if decision.recommended_action == "proceed":',
    '+                        outcome["success"] = step == end_step',
    '+                    else:',
    '+                        outcome.update(failed_step=step, return_code=results.get("return_code"))',
    '                     break',
    ' ',
    '                 # If retry, stay on same step; if proceed, move to next',
    '@@ -4548,6 +4592,9 @@ class WatcherAgent:',
    '             except Exception as _why_auto_err:',
    '                 logger.error("[WATCHER][WHY-REPORT] automatic why-report hook failed (pipeline result unchanged): "',
    '                              "%r", _why_auto_err, exc_info=True)',
    '+        if _why_normal_end and start_step <= end_step:',
    '+            outcome["success"] = True',
    '+        return outcome',
    ' ',
    '     def _get_step_trials(self, step: int, params: dict = None) -> int:',
    '         """Get expected number of trials for a step from manifest."""',
    '@@ -4952,23 +4999,27 @@ class WatcherAgent:',
    '             end_step = max(steps_to_run)',
    '             try:',
    '                 result = self.run_pipeline(start_step, end_step)',
    '-                if isinstance(result, dict) and result.get("loopback_start_refused"):  # [B109]',
    '-                    self._lb_refused_requests = {*getattr(self, "_lb_refused_requests", ()), request_id}',
    '-                    self._approval_stays_pending(request, approval_path)',
    '-                    notify_telegram(',
    '-                        f"[WATCHER][START REFUSED] approved request {request_id} is NOT done and stays "',
    '-                        "pending. Once the block named in the text before this one is lifted: "',
    '-                        "watcher_agent.py --approve")',
    '-                    return True',
    '-                archive_status = "completed_by_watcher"',
    '-            except Exception as e:',
    '-                logger.error("[WATCHER][APPROVAL] Pipeline failed: %s", e)',
    '-                archive_status = "failed_by_watcher"',
    '+            except Exception:',
    '+                logger.exception("[WATCHER][APPROVAL] Pipeline raised for %s", request_id)',
    '+                result = {"success": False}',
    ' ',
    '-            # Archive: copy original + status update, then remove',
    '-            self._archive_pending_approval(',
    '-                request, approval_path, archive_status',
    '-            )',
    '+            if isinstance(result, dict) and result.get("loopback_start_refused"):  # [B109]',
    '+                self._lb_refused_requests = {*getattr(self, "_lb_refused_requests", ()), request_id}',
    '+                self._approval_stays_pending(request, approval_path)',
    '+                notify_telegram(',
    '+                    f"[WATCHER][START REFUSED] approved request {request_id} is NOT done and stays "',
    '+                    "pending. Once the block named in the text before this one is lifted: "',
    '+                    "watcher_agent.py --approve")',
    '+                return True',
    '+            if isinstance(result, dict) and result.get("safety_start_blocked"):',
    '+                self._approval_stays_pending(request, approval_path)',
    '+                return True',
    '+',
    '+            completed = isinstance(result, dict) and result.get("success") is True',
    '+            archive_status = "completed_by_watcher" if completed else "failed_by_watcher"',
    '+            self._archive_pending_approval(request, approval_path, archive_status)',
    '+            if not completed:',
    '+                notify_telegram(f"[WATCHER][APPROVAL] Pipeline failed for approved request {request_id}")',
    '             return True',
    ' ',
    '         else:',
    '@@ -5092,6 +5143,17 @@ class WatcherAgent:',
    ' # CLI',
    ' # ════════════════════════════════════════════════════════════════════════════════',
    ' ',
    '+APPROVAL_HALT_EXIT_CODE = 4',
    '+',
    '+',
    '+def _pipeline_failure_exit_code(outcome):',
    '+    """Return a nonzero process status for an unsuccessful pipeline outcome."""',
    '+    code = outcome.get("return_code") if isinstance(outcome, dict) else None',
    '+    if not isinstance(code, int) or code in (2, 3, APPROVAL_HALT_EXIT_CODE):',
    '+        return 1',
    '+    return min(255, max(1, code))',
    '+',
    '+',
    ' def main():',
    '     parser = argparse.ArgumentParser(',
    '         description="Watcher Agent v2.0.0 - Autonomous pipeline daemon with grammar-constrained LLM"',
    '@@ -5462,16 +5524,29 @@ def main():',
    '         print()',
    ' ',
    '         # Dispatch',
    '-        result = watcher.run_pipeline(min(steps), max(steps))',
    '+        try:',
    '+            result = watcher.run_pipeline(min(steps), max(steps))',
    '+        except Exception:',
    '+            logger.exception("[WATCHER][APPROVAL] Pipeline raised for %s", request_id)',
    '+            result = {"success": False}',
    '         if isinstance(result, dict) and result.get("loopback_start_refused"):  # [B109] no step ran',
    '             print(f"NOT RUN: {result[\'error\']}\\nThe request stays pending.")',
    '             sys.exit(3)',
    ' ',
    '+        if isinstance(result, dict) and result.get("safety_start_blocked"):',
    '+            print(f"NOT RUN: {result[\'error\']}\\nThe request stays pending.")',
    '+            sys.exit(APPROVAL_HALT_EXIT_CODE)',
    '+',
    '         # Archive (uses watcher_requests/archive/ per TB-REQ-2.2)',
    '+        completed = isinstance(result, dict) and result.get("success") is True',
    '         watcher._archive_pending_approval(',
    '-            request, approval_path, "completed_by_cli", approved_by="watcher_cli"',
    '+            request, approval_path, "completed_by_cli" if completed else "failed_by_cli",',
    '+            approved_by="watcher_cli"',
    '         )',
    '-        print(f"Approval archived. Pipeline complete.")',
    '+        if not completed:',
    '+            print("Approval archived. Pipeline failed.")',
    '+            sys.exit(_pipeline_failure_exit_code(result))',
    '+        print("Approval archived. Pipeline complete.")',
    ' ',
    '     elif args.evaluate:',
    '         # Evaluate single file',
    '@@ -5499,13 +5574,13 @@ def main():',
    '     elif args.run_pipeline:',
    '         # Parse params JSON if provided',
    '         override_params = None',
    '-        if args.params:',
    '+        if args.params is not None:',
    '             try:',
    '                 override_params = json.loads(args.params)',
    '                 logger.info(f"CLI param overrides: {override_params}")',
    '             except json.JSONDecodeError as e:',
    '                 print(f"ERROR: Invalid JSON in --params: {e}")',
    '-                return',
    '+                sys.exit(1)',
    '         # [S172 RUN-4 ROUTE-A / R1 BLOCKER 1] THE ONLY OPERATOR-AUTHORITY SEAM.',
    '         # This branch is the real human `--run-pipeline --params` entry point,',
    '         # so it -- and nothing else in the codebase -- may populate the',
    '@@ -5524,6 +5599,15 @@ def main():',
    '         if isinstance(result, dict) and result.get("loopback_start_refused"):  # [B109] no step ran',
    '             print(f"NOT RUN: {result[\'error\']}")',
    '             sys.exit(3)',
    '+        if isinstance(result, dict):',
    '+            if result.get("blocked_by") in {',
    '+                "safety_halt",',
    '+                "step1_partial_warm_start_pin",',
    '+                "step1_unauthorized_warm_start_pin",',
    '+            }:',
    '+                sys.exit(1)',
    '+            if result.get("failed_step") is not None:',
    '+                sys.exit(_pipeline_failure_exit_code(result))',
    ' ',
    '     elif args.daemon:',
    '         watcher.run_daemon()',
]


# [B109 round A 2026-12-23, s704a, s716a, s719a, s727a, s749a] docs/drafts/loopback_round_a_fix2_s749a/package_A-W_s749a.diff: its hunks of
# agents/watcher_agent.py, word for word. They sit on top of B35, B119 and B143 + B144: undone first.
B109_ROUND_A_HUNKS = [
    '@@ -40,6 +40,7 @@',
    ' """',
    ' ',
    ' import argparse',
    '+import contextlib',
    ' import json',
    ' import os',
    ' import sys',
    '@@ -1143,6 +1144,75 @@',
    '     return f"{pid}:gone" if stat[0] in "ZX" else f"{pid}:{stat[19]}"',
    ' ',
    ' ',
    '+def _loopback_run_lock_path(log_file, process) -> Path:',
    '+    """The lock file of one WATCHER process, beside the decision log, in logs/ (git ignores it)."""',
    '+    return Path(log_file).resolve().parent / "logs" / "watcher_runs" / f"{process.replace(\':\', \'-\')}.lock"',
    '+',
    '+',
    '+def _loopback_run_start(log_file, process):',
    '+    """Hold this process\'s lock file while its run lasts; the open file, or None if that failed. Letting go',
    '+    of it needs no disk write, so another start can see that a run has ended although a full disk kept',
    '+    that out of the decision log. A POSIX lock: child processes do not hold it, forked ones neither.',
    '+    Lock files of processes that are gone are removed here: nobody asks for them any more."""',
    '+    import fcntl',
    '+    path = _loopback_run_lock_path(log_file, process)',
    '+    held = None',
    '+    try:',
    '+        path.parent.mkdir(parents=True, exist_ok=True)',
    '+        for old in path.parent.glob("*.lock"):',
    '+            if _loopback_process(old.stem.partition("-")[0]) != old.stem.replace("-", ":"):',
    '+                old.unlink(missing_ok=True)',
    '+        held = open(path, "ab")',
    '+        for attempt in range(40):  # another start that looks at the lock has it for an instant',
    '+            try:',
    '+                fcntl.lockf(held, fcntl.LOCK_EX | fcntl.LOCK_NB)',
    '+                return held',
    '+            except (BlockingIOError, PermissionError):',
    '+                time.sleep(0.05)',
    '+        raise LoopbackError("the lock was not free")',
    '+    except Exception as e:',
    '+        logger.error("[B109] no lock file for this run, a start beside it is refused as long as this "',
    '+                     "process exists: %s: %s", type(e).__name__, e)',
    '+        try:',
    '+            if held:',
    '+                held.close()',
    '+            path.unlink(missing_ok=True)  # a free lock file would say that this run has ended',
    '+        except OSError as err:',
    '+            logger.error("[B109] %s was not removed: %s", path, err)',
    '+        return None',
    '+',
    '+',
    '+@contextlib.contextmanager',
    '+def _loopback_one_take_over(log_file):',
    '+    """One --take-over-window at a time, from the last look at the owner to the note that names the new',
    '+    one. The file stays (it is no *.lock, so no run removes it). LoopbackError if it is not free in 10 s."""',
    '+    import fcntl',
    '+    path = Path(log_file).resolve().parent / "logs" / "watcher_runs" / "take-over"',
    '+    path.parent.mkdir(parents=True, exist_ok=True)',
    '+    with open(path, "ab") as turn:',
    '+        for attempt in range(200):',
    '+            try:',
    '+                fcntl.lockf(turn, fcntl.LOCK_EX | fcntl.LOCK_NB)',
    '+                break',
    '+            except (BlockingIOError, PermissionError):',
    '+                time.sleep(0.05)',
    '+        else:',
    '+            raise LoopbackError("another take-over did not end")',
    '+        yield',
    '+',
    '+',
    '+def _loopback_run_ended(log_file, process) -> bool:',
    '+    """Has the run of that WATCHER process ended? True only if its lock file is there and free. Held, no',
    '+    file, or any doubt: False."""',
    '+    import fcntl',
    '+    try:',
    '+        with open(_loopback_run_lock_path(log_file, process), "rb") as f:',
    '+            fcntl.lockf(f, fcntl.LOCK_SH | fcntl.LOCK_NB)',
    '+            return True',
    '+    except OSError:',
    '+        return False',
    '+',
    '+',
    ' def _step5_sidecar() -> Path:',
    '     """The model sidecar WATCHER\'s file check judges Step 5 by (working directory, as that check)."""',
    '     manifest = Path(REPO_ROOT) / "agent_manifests" / STEP_MANIFESTS[5]',
    '@@ -1260,6 +1330,40 @@',
    '             "evidence": evidence}',
    ' ',
    ' ',
    '+def own_seeds_scored() -> Tuple[bool, List[Dict[str, str]]]:',
    '+    """Does Step 3\'s file hold any seed of the current generation\'s own interval, and the files read.',
    '+    None: Step 3 has not run for this generation. (Which search a scored row belongs to is not known.)"""',
    '+    import io',
    '+    import numpy as np',
    '+    gen = read_current_generation()',
    '+    side = gen["sidecar"]',
    '+    raw, ref = _loopback_hashed_read(gen["npz"])',
    '+    if ref["sha256"] != side["artifact_sha256"]:',
    '+        raise LoopbackError(f"{gen[\'npz\']} sha256 {ref[\'sha256\']} is not the sidecar\'s")',
    '+    with np.load(io.BytesIO(raw)) as npz:',
    '+        own = {int(x) for x in npz["seeds"] if side["seed_start"] <= x < side["seed_end_exclusive"]}',
    '+    raw, scored_ref = _loopback_hashed_read("survivors_with_scores.json")',
    '+    return (any(int(row["seed"]) in own for row in json.loads(raw)), [gen["ref"], ref, scored_ref])',
    '+',
    '+',
    '+def loopback_work_text(work) -> str:',
    '+    """What this run did before it was refused, for a person; \'\' if it did nothing."""',
    '+    parts = []',
    '+    if work["steps"]:',
    '+        steps = list(dict.fromkeys(work["steps"]))',
    '+        parts.append(f"Step{\'s\' if len(steps) > 1 else \'\'} {\', \'.join(map(str, steps))} ran")',
    '+    parts += [f"Step 1 search {old} was closed and replaced by {new}"',
    '+              for old, new in work["searches_replaced"]]',
    '+    return "; ".join(parts)',
    '+',
    '+',
    '+def loopback_valid_starts(window) -> str:',
    '+    """The --start-step values from which a run can take this window, besides Step 1; \'\' if none. A failed',
    '+    window (no end_step) can be taken from Steps 2 to 5."""',
    '+    last = min(window.get("end_step", 5), 5)',
    '+    return "" if last < 2 else "2" if last == 2 else f"2 to {last}"',
    '+',
    '+',
    ' def open_loopback_search(watcher, params, failed_search_id, seed_start, why) -> Dict[str, Any]:',
    '     """Close the failed Step 1 search and open a new one with no pins, over the seeds of the',
    "     failing run and the rest of the failed search's declared range, in one ledger transaction:",
    '@@ -3954,9 +4058,42 @@',
    '             test_both_modes=bool(final.get("test_both_modes", False)))',
    ' ',
    '     def _loopback_other_running(self, window) -> Optional[str]:',
    '-        """The pid of another, still running WATCHER that has this started window, or None."""',
    '+        """The name (`pid:start time`) of another WATCHER that has this window and whose run still lasts, or',
    '+        None. A process that exists but whose run has ended is idle: it has let its window go."""',
    '         pid = window["watcher"].partition(":")[0]',
    '-        return pid if pid != str(os.getpid()) and window["watcher"] == _loopback_process(pid) else None',
    '+        pid = pid if pid != str(os.getpid()) and window["watcher"] == _loopback_process(pid) else None',
    '+        if pid and _loopback_run_ended(self.config.log_file, window["watcher"]):',
    '+            logger.warning("[B109] WATCHER process %s still exists, but its run has ended: it no longer has "',
    '+                           "its window", pid)',
    '+            return None',
    '+        return pid and window["watcher"]',
    '+',
    '+    def _loopback_claim(self, window, name):',
    '+        """(owner, window): the other WATCHER that has the window and whose run lasts, or None. `name`: a',
    "+        person's --take-over-window. Only if that is still the owner is the window taken, by a note under",
    '+        this process\'s name, and there is no owner any more. Two starts with the same name: one gets it."""',
    '+        def holder(w):  # of a failed window: the process that deals with it',
    '+            return self._loopback_other_running(w if "end_step" in w else {"watcher": w.get("handler", "")})',
    '+        owner = holder(window)',
    '+        if name is not None and not owner:',
    '+            logger.warning("[B109] --take-over-window %s: no other running WATCHER has the window of search "',
    '+                           "%s, so there is nothing to take over", name, self._step1_search_id)',
    '+        if not owner or name is None:',
    '+            return owner, window',
    '+        try:',
    '+            with _loopback_one_take_over(self.config.log_file):',
    '+                window = unfinished_loopback(self.config.log_file, self._step1_search_id)  # as it is now',
    '+                owner = window and holder(window)',
    '+                if owner and owner == name:',
    '+                    if "end_step" in window:',
    '+                        self._loopback_take_over(window)',
    '+                    else:  # a failed window stays failed',
    '+                        self._loopback_note_failed(window)',
    '+                    return None, unfinished_loopback(self.config.log_file, self._step1_search_id)',
    '+        except (OSError, LoopbackError) as e:',
    '+            logger.error("[B109] the window was not taken from %s: %s: %s", name, type(e).__name__, e)',
    '+            return name, window',
    '+        return owner, window',
    ' ',
    '     def _loopback_take_over(self, window):',
    '         """The note again under this process\'s name: from now on this run\'s lines settle the window."""',
    '@@ -4005,18 +4142,32 @@',
    '         note over, so that its own steps settle it, and returns the window. Too few own survivors, or',
    '         not countable: the window is left open, the run goes on all the same, and the next start from',
    "         Step 1 judges it. `take_over`: a person's --take-over-window, the only way to take a window",
    '-        from a WATCHER that still exists."""',
    '+        from a WATCHER whose run still lasts: from the one it names. Another one has it, or that cannot',
    '+        be looked up: refused."""',
    '+        looked = False',
    '         try:',
    '             sel = self._loopback_selected(params)',
    '             window = sel.search and unfinished_loopback(self.config.log_file, sel.search.search_id)',
    '-            if window and take_over and "end_step" not in window:  # a failed window stays failed',
    '+            looked = True',
    '+            if window and "end_step" in window and start_step > min(window["end_step"], 5):',
    '+                pid = None if take_over is None else self._loopback_other_running(window)',
    '+                if pid:  # a take-over that would lift nothing: no step runs',
    '+                    self._step1_search_id = sel.search.search_id',
    '+                    return self._loopback_refuse_start(pid, window, start_step=start_step, asked=take_over)',
    '+                starts = loopback_valid_starts(window)',
    '+                logger.warning("[B109] this run starts at Step %d, after the last step of the window of "',
    '+                               "search %s: it does not settle that window and does not lift its block. "',
    '+                               "Starts that do: Step 1%s", start_step, sel.search.search_id,',
    '+                               f", or --start-step {starts}" if starts else "")',
    '+            elif window and take_over is not None:',
    '                 self._step1_search_id = sel.search.search_id',
    '-                self._loopback_note_failed(window)',
    '-                self._step1_search_id = None  # only a start from Step 1 deals with it',
    '-                return None',
    '+                owner, window = self._loopback_claim(window, take_over)',
    '+                if owner:',
    '+                    return self._loopback_refuse_start(owner, window, asked=take_over)',
    '+                self._step1_search_id = None  # of a failed window: only a start from Step 1 deals with it',
    '             if not window or start_step > min(window.get("end_step", 0), 5):',
    '                 return None',
    '-            pid = None if take_over else self._loopback_other_running(window)',
    '+            pid = self._loopback_other_running(window)',
    '             if pid:',
    '                 logger.warning("[B109] WATCHER process %s still has this window, not taken over", pid)',
    '                 return None',
    '@@ -4039,6 +4190,8 @@',
    '             self._step1_search_id = None',
    '             logger.error("[B109] the window was not taken over, the next start from Step 1 judges it: "',
    '                          "%s: %s", type(e).__name__, e)',
    '+            if take_over is not None and not looked:  # a person asked for a take-over: no silent run without it',
    '+                return self._loopback_refuse_start(None, None, asked=take_over, unread=f"{type(e).__name__}: {e}")',
    '             return None',
    ' ',
    '     def _loopback_hand_check(self, step, window, policy) -> Optional[Dict[str, Any]]:',
    '@@ -4051,27 +4204,59 @@',
    '             self._loopback_leave_open(window, short, step >= 3)',
    '         return None if short else window',
    ' ',
    '-    def _loopback_refuse_start(self, pid) -> Dict[str, Any]:',
    '+    def _loopback_refuse_start(self, owner, window, work=None, start_step=None, asked=None,',
    '+                               unread=None) -> Dict[str, Any]:',
    '         """Another WATCHER has this search\'s window: a text and a log line, and this run ends. No halt',
    '-        file (it would stop the other one) and no note."""',
    '+        file (it would stop the other one) and no note. `work`: what this run did before; if it did',
    '+        anything the answer carries it as `work_done`, and the run counts as failed at Step 1.',
    "+        `start_step`: of a take-over that starts after the window's last step. `owner`: that WATCHER's name,",
    '+        as --take-over-window wants it. `asked`: the name this run was given. `unread`: why the window could',
    '+        not be looked up; there is no owner and no window to name then."""',
    '+        if unread:',
    '+            return self._loopback_refused(',
    '+                f"--take-over-window was given, but the window could not be looked up: {unread}. Nothing was "',
    '+                "taken", "", None, "find the cause (is the decision log or the search database readable?), then give "',
    '+                "the same command again. Without the option the run goes on and takes nothing")',
    '+        pid = owner.partition(":")[0]',
    '         why = (f"WATCHER process {pid} is still running and has the window of Step 1 search "',
    '-               f"{self._step1_search_id[:16]}. It is working on it, or it hangs, or it is idle after a "',
    '-               f"stopped run")',
    '+               f"{self._step1_search_id[:16]}. It is working on it, or it hangs, or it is idle and "',
    '+               f"left no lock file that shows it. Its name for --take-over-window is {owner}")',
    '+        if asked is not None and asked != owner:',
    '+            why += (f". This run was given {asked or \'no name\'}: that is not the process that has the "',
    '+                    "window, so nothing was taken")',
    '+        elif asked is not None and not start_step:',
    '+            why += ". This run named it, but the take-over could not be noted (see the WATCHER log): nothing was taken"',
    '+        starts = loopback_valid_starts(window)',
    '+        if start_step:',
    '+            why += (f". --take-over-window with --start-step {start_step} does not lift this block: use it "',
    '+                    f"from Step 1{f\' or with --start-step {starts}\' if starts else \'\'}")',
    '+        done = loopback_work_text(work) if work else ""',
    '+        if done:',
    '+            why += f". Before this refusal this run did work: {done}"',
    '+        return self._loopback_refused(why, done, work, (',
    '+            f"none if process {pid} is working. If it hangs or is idle, end it and start "',
    '+            "again: the window is then judged. Or lift this block by hand and leave the "',
    '+            f"process alone: watcher_agent.py --run-pipeline --take-over-window {owner} (the "',
    '+            "window is judged now)"',
    '+            + (f", or the same with --start-step {starts} (the run goes on with it). " if starts else ". ") +',
    '+            f"Never do that while process {pid} is working"))',
    '+',
    '+    def _loopback_refused(self, why, done, work, next_action) -> Dict[str, Any]:',
    '+        """The text, the log line and the answer of a refused start."""',
    '         logger.error("[B109] start refused: %s", why)',
    '         notify_telegram(safe_text(lambda: build_step_message(',
    '             "START REFUSED][ACTION REQUIRED", 1, why,',
    '-            changed="nothing: no step was started, no search closed or opened, no halt file written",',
    '-            next_action=(f"none if process {pid} is working. If it hangs or is idle, end it and start "',
    '-                         "again: the window is then judged. Or lift this block by hand and leave the "',
    '-                         "process alone: watcher_agent.py --run-pipeline --take-over-window (the window "',
    '-                         "is judged now), or the same with --start-step 2 to 5 (the run goes on with it). "',
    '-                         f"Never do that while process {pid} is working"))))',
    '+            changed=(f"{done}. No halt file written" if done else',
    '+                     "nothing: no step was started, no search closed or opened, no halt file written"),',
    '+            next_action=next_action)))',
    '         try:',
    '             self._log_decision({"step": 1, "step_name": STEP_NAMES[1], "action": "start_refused",',
    '-                                "reasoning": why, "search_id": self._step1_search_id})',
    '+                                "reasoning": why, "search_id": self._step1_search_id,',
    '+                                **({"work_done": work} if done else {})})',
    '         except OSError as e:  # the text went out; a halt here would stop the other WATCHER',
    '             logger.error("[B109] start_refused is not in the decision log: %s", e)',
    '-        return {"success": False, "error": f"start refused: {why}", "loopback_start_refused": True}',
    '+        return {"success": False, "error": f"start refused: {why}", "loopback_start_refused": True,',
    '+                **({"work_done": work, "failed_step": 1, "return_code": None} if done else {})}',
    ' ',
    '     def _safety_ok(self):',
    '         if configured_halt():',
    '@@ -4108,22 +4293,24 @@',
    '             self._step1_search_id = sel.search.search_id',
    '             complete = sel.state == SEL_SEARCH_COMPLETE',
    '             window = unfinished_loopback(self.config.log_file, self._step1_search_id)',
    '-            take_over, lb["take_over"] = lb["take_over"], False  # only for the window found at the start',
    '+            asked, lb["take_over"] = lb["take_over"], None  # only for the window found at the start',
    '             if window and "end_step" in window:',
    '                 if lb["noted"] == self._step1_search_id and window["watcher"] == self._lb_writer:',
    '                     window = None  # this run noted it, judged Step 1 and runs it again (a retry)',
    '-                else:',
    '-                    running = None if take_over else self._loopback_other_running(window)',
    '-                    if not running:',
    '-                        started, window = window, self._loopback_judge_started(window, complete, lb)',
    '-                        if window:',
    '-                            self._loopback_take_over(started)',
    '+            if window:',
    '+                running, window = self._loopback_claim(window, asked)',
    '+            if running:',
    '+                pass  # refused below',
    '+            elif window and "end_step" in window:',
    '+                started, window = window, self._loopback_judge_started(window, complete, lb)',
    '+                if window:',
    '+                    self._loopback_take_over(started)',
    '             elif window:  # it failed: refused only while another WATCHER is dealing with it',
    '-                handler = window.pop("handler", None)',
    '-                if handler and not take_over:',
    '-                    running = self._loopback_other_running({"watcher": handler})',
    '-                if not running:',
    '-                    self._loopback_note_failed(window)',
    '+                window.pop("handler", None)',
    '+                self._loopback_note_failed(window)',
    '+            stop = None if running or window else self._loopback_stop()',
    '+            if stop:  # its owner may have halted since the first look: Step 1 does not run beside a halt file',
    '+                return {"success": False, "error": f"Step 1 was not started: {stop}", "loopback_stopped": True}',
    '             if not window and not complete:',
    '                 self._log_window("window_started", 1, None, {',
    '                     "why": "Step 1 is about to run", "end_step": lb["end_step"],',
    '@@ -4134,7 +4321,7 @@',
    '             return {"success": False, "error": "STEP1_SEARCH_LOOKUP_FAILED: before Step 1 the search or "',
    '                                                f"the window\'s note failed: {type(e).__name__}: {e}"}',
    '         if running:',
    '-            return self._loopback_refuse_start(running)',
    '+            return self._loopback_refuse_start(running, window, lb["work"], asked=asked)',
    '         if not window:',
    '             return None',
    '         logger.warning("[B109] unfinished window of search %s: %s", self._step1_search_id, window["why"])',
    '@@ -4155,7 +4342,14 @@',
    '         else:',
    '             try:',
    '                 steps = (1, 3) if window.get("step3_counted") or (passed and last >= 3) else (1,)',
    '-                trigger = self._loopback_short(window, steps, lb["policy"])',
    '+                trigger = self._loopback_short(window, steps[:1], lb["policy"])',
    '+                if not trigger and steps[1:]:',
    '+                    scored, files = (True, None) if window.get("step3_counted") else own_seeds_scored()',
    '+                    if scored:',
    '+                        trigger = self._loopback_short(window, steps[1:], lb["policy"])',
    '+                    else:  # Step 1 published after those steps ran: they passed on older survivors',
    '+                        logger.warning("[B109] Step 3 has scored none of this window\'s own seeds: %s", files)',
    '+                        passed = False',
    '                 if trigger:',
    '                     return {**trigger, "resumed_from": window["resumed_from"]}',
    '                 if passed:',
    '@@ -4275,6 +4469,7 @@',
    '                 success_condition_met=False, confidence=0.0, reasoning=why[:500],',
    '                 recommended_action="escalate", parse_method="step1_loopback")',
    '         lb["params"], lb["pins"] = params, None',
    '+        lb["work"]["searches_replaced"].append([search["failed_search_id"], search["new_search_id"]])',
    '         record = {"step": step, "step_name": STEP_NAMES.get(step, "Unknown"),',
    '                   "run_number": context.run_number, "action": "loopback_to_step1",',
    '                   "reasoning": trigger["why"], "attempt": attempt, "max_loopbacks": limit,',
    '@@ -4294,7 +4489,7 @@',
    '         return True, decision',
    ' ',
    '     def run_pipeline(self, start_step: int = 1, end_step: int = 6, params: Dict[str, Any] = None,',
    '-                     *, _operator_pin_params: Dict[str, Any] = None, _operator_take_over: bool = False):',
    '+                     *, _operator_pin_params: Dict[str, Any] = None, _operator_take_over: Optional[str] = None):',
    '         """',
    '         Run the full pipeline from start_step to end_step.',
    ' ',
    '@@ -4312,7 +4507,8 @@',
    '                 any change to its call. Populated ONLY by the real CLI',
    '                 `--run-pipeline --params` seam via `split_operator_pin_params`.',
    "             _operator_take_over: [B109] a person's --take-over-window, populated ONLY by the real CLI:",
    '-                this run takes the window from a WATCHER that still exists. Loop-back switch on only.',
    '+                this run takes the window from the WATCHER process it names (`pid:start time`), if that',
    '+                still has it. Loop-back switch on only.',
    '         """',
    '         logger.info(f"Starting pipeline from step {start_step} to {end_step}")',
    '         _why_run_start(logger)  # [BENCHING] open why-report flags, top of summary and log',
    '@@ -4389,10 +4585,17 @@',
    '         _lb = _lb_policy and {"policy": _lb_policy, "params": params, "pins": _pin_bundle,',
    '                               "before_generation_id": None, "seed_start": None,',
    '                               "end_step": end_step, "model_before": None, "noted": None,',
    '-                              "take_over": _operator_take_over}',
    '+                              "take_over": _operator_take_over,',
    '+                              "work": {"steps": [], "searches_replaced": []}}',
    '+        _lb_lock = self._lb_writer and _loopback_run_start(self.config.log_file, self._lb_writer)',
    '         _lb_hand, _lb_refused = None, None  # the window this run took over; the answer of a refused start',
    '         if _lb_on and start_step > 1:',
    '             _lb_hand = self._loopback_continue(start_step, params, _lb_on, _operator_take_over)',
    '+            if _lb_hand and _lb_hand.get("loopback_start_refused"):  # before any step',
    '+                self._pipeline_running, self._step1_search_id = False, None',
    '+                if _lb_lock:',
    '+                    _lb_lock.close()',
    '+                return _lb_hand',
    ' ',
    '         # Use progress display if available',
    '         progress = None',
    '@@ -4437,8 +4640,12 @@',
    ' ',
    '                 # Run the step ([B109] or first settle the window an earlier stop or kill left)',
    '                 step_started = True',
    '-                results = (_lb and step == 1 and self._loopback_resume(_lb)) or self.run_step(',
    '+                _lb_resumed = _lb and step == 1 and self._loopback_resume(_lb)',
    '+                results = _lb_resumed or self.run_step(',
    '                     step, params, _pin_bundle=_pin_bundle)',
    '+                if _lb and not _lb_resumed and isinstance(results, dict) and not (',
    '+                        results.get("skipped") or results.get("blocked_by")):',
    '+                    _lb["work"]["steps"].append(step)  # [B109] its child was started: work done',
    ' ',
    '                 if results is None:',
    '                     results = {"success": False, "error": "No results returned"}',
    '@@ -4447,6 +4654,14 @@',
    '                     _lb_refused = results',
    '                     break  # [B109] another WATCHER has this window; the text went out',
    ' ',
    '+                if _lb and isinstance(results, dict) and results.get("loopback_stopped"):',
    '+                    logger.error("Safety halt detected - stopping pipeline: %s", results["error"])',
    '+                    if self._pipeline_running:  # [B109] as at the top of the loop; not after a shutdown request',
    '+                        outcome["blocked_by"] = "safety_halt"',
    '+                        if not any(_lb["work"].values()):  # nothing was done: an approved request stays pending',
    '+                            outcome.update(safety_start_blocked=True, error=results["error"])',
    '+                    break',
    '+',
    '                 # [F-1 WATCHER FOLLOW-UP 2026-11-11] A finished sweep is a clean',
    "                 # stop, not a failure. (History: run_step's S145 §6 COMPLETE return",
    '                 # carried success=False plus seed_domain_complete=True; superseded below.)',
    '@@ -4636,10 +4851,12 @@',
    '             if progress:',
    '                 progress.__exit__(None, None, None)',
    '             self._step1_search_id = None  # [B109] what this process does next settles no window of this run',
    '+            if _lb_lock:  # [B109] this run has ended; closing the file needs no disk write',
    '+                _lb_lock.close()',
    ' ',
    '         self._pipeline_running = False',
    '         logger.info("Pipeline execution finished")',
    '-        if _lb_refused:  # [B109] no step ran: the caller must not count this as a run',
    '+        if _lb_refused:  # [B109] the caller must not count this as a run; `work_done`: it did part of one',
    '             return _lb_refused',
    '         if _why_normal_end and getattr(self, "_daemon_state", None) != "SHUTTING_DOWN":',
    '             try:  # [W2 2026-11-27] automatic why-report (why_report_auto.py); off by default; never changes the run',
    '@@ -5059,7 +5276,9 @@',
    '                 logger.exception("[WATCHER][APPROVAL] Pipeline raised for %s", request_id)',
    '                 result = {"success": False}',
    ' ',
    '-            if isinstance(result, dict) and result.get("loopback_start_refused"):  # [B109]',
    '+            refused_after_work = isinstance(result, dict) and result.get("work_done")  # [B109]',
    '+            if (isinstance(result, dict) and result.get("loopback_start_refused")  # [B109]',
    '+                    and not refused_after_work):',
    '                 self._lb_refused_requests = {*getattr(self, "_lb_refused_requests", ()), request_id}',
    '                 self._approval_stays_pending(request, approval_path)',
    '                 notify_telegram(',
    '@@ -5073,8 +5292,15 @@',
    ' ',
    '             completed = isinstance(result, dict) and result.get("success") is True',
    '             archive_status = "completed_by_watcher" if completed else "failed_by_watcher"',
    '+            if refused_after_work:  # [B109]',
    '+                request["work_done"] = refused_after_work',
    '             self._archive_pending_approval(request, approval_path, archive_status)',
    '-            if not completed:',
    '+            if refused_after_work:  # [B109]',
    '+                notify_telegram(',
    '+                    f"[WATCHER][START REFUSED] approved request {request_id} did part of its work "',
    '+                    f"({loopback_work_text(refused_after_work)}) and is archived as failed. It is not run "',
    '+                    "again by itself: a new request is needed")',
    '+            elif not completed:',
    '                 notify_telegram(f"[WATCHER][APPROVAL] Pipeline failed for approved request {request_id}")',
    '             return True',
    ' ',
    '@@ -5308,10 +5534,11 @@',
    '                         help="Stop running daemon (sends SIGTERM via PID file)")',
    '     parser.add_argument("--explain", type=int, nargs="?", const=5, metavar="N",',
    '                         help="Show last N decision records (default: 5)")',
    '-    parser.add_argument("--take-over-window", action="store_true",',
    '-                        help="[B109] with --run-pipeline, by a person only: take the Step 1 window from a "',
    '-                             "WATCHER process that still exists but hangs or is idle (lifts START "',
    '-                             "REFUSED). Does nothing while step1_loopback.mode is off")',
    '+    parser.add_argument("--take-over-window", nargs="?", const="", metavar="PID:START_TIME",',
    '+                        help="[B109] with --run-pipeline, by a person only: take the Step 1 window from the "',
    '+                             "WATCHER process of this name, which still exists but hangs or is idle (lifts "',
    '+                             "START REFUSED, whose text gives the name). Refused if another WATCHER has the "',
    '+                             "window, or without a name. Does nothing while step1_loopback.mode is off")',
    '     parser.add_argument("--approve", action="store_true",',
    '                         help="Approve pending Chapter 13 request and execute pipeline")',
    "     # [STEP1-SEARCH stage 1 — S2] The operator's ONLY route to open, close or read a Step",
    '@@ -5585,7 +5812,12 @@',
    '         except Exception:',
    '             logger.exception("[WATCHER][APPROVAL] Pipeline raised for %s", request_id)',
    '             result = {"success": False}',
    '-        if isinstance(result, dict) and result.get("loopback_start_refused"):  # [B109] no step ran',
    '+        refused_after_work = isinstance(result, dict) and result.get("work_done")  # [B109]',
    '+        if refused_after_work:',
    '+            request["work_done"] = refused_after_work',
    '+            print(f"REFUSED AFTER WORK: {result[\'error\']}\\nThe request is archived as failed and is not run "',
    '+                  "again by itself: a new request is needed.")',
    '+        elif isinstance(result, dict) and result.get("loopback_start_refused"):  # [B109] no step ran',
    '             print(f"NOT RUN: {result[\'error\']}\\nThe request stays pending.")',
    '             sys.exit(3)',
    ' ',
    '@@ -5651,8 +5883,11 @@',
    '             )',
    '         result = watcher.run_pipeline(args.start_step, args.end_step, override_params,',
    '                                       _operator_pin_params=_operator_pin,',
    '-                                      **({"_operator_take_over": True} if args.take_over_window else {}))',
    '-        if isinstance(result, dict) and result.get("loopback_start_refused"):  # [B109] no step ran',
    '+                                      **({} if args.take_over_window is None else',
    '+                                         {"_operator_take_over": args.take_over_window}))',
    '+        if isinstance(result, dict) and result.get("work_done"):  # [B109] exits 1 below, by failed_step',
    '+            print(f"REFUSED AFTER WORK: {result[\'error\']}")',
    '+        elif isinstance(result, dict) and result.get("loopback_start_refused"):  # [B109] no step ran',
    '             print(f"NOT RUN: {result[\'error\']}")',
    '             sys.exit(3)',
    '         if isinstance(result, dict):',
]


# [B109 round B 2026-12-24, l137a; as corrected up to l179a and by s866a] docs/drafts/m1_item43_35_fix3_l179a/package_l179a.diff: its hunks of
# agents/watcher_agent.py, word for word. They sit on top of round A's: undone first.
B109_ROUND_B_HUNKS = [
    '@@ -47,6 +47,7 @@',
    ' import time',
    ' import subprocess',
    ' import signal',
    '+import sqlite3',
    ' import atexit',
    ' import errno',
    ' import fnmatch',
    '@@ -978,6 +979,7 @@',
    '             commit = ""',
    '         automatic = replaces_reason is not None',
    '         if automatic:',
    '+            _loopback_check_after_db_wait(watcher, ledger)',
    '             watcher._loopback_refuse_if_stopped()',
    '         rec, created = ledger.open_search(',
    '             configuration=presented, range_start=args.search_range_start,',
    '@@ -1004,7 +1006,7 @@',
    ' # ============================================================================',
    ' # [B109] Loop-back: a failing window gets a new window search (CLAUDE.md learning loop, item 5).',
    ' # Owner: 2026-12-07 12:42 and 19:44, 2026-12-08 17:07. Master list row B109.',
    '-# Switch: watcher_policies.json -> step1_loopback.mode, "off" (default) | "on". Off: nothing',
    '+# Switch: watcher_policies.json -> step1_loopback.mode, "off" | "on". Off: nothing',
    ' # below runs. A bad value is logged at ERROR and read as off.',
    ' # ============================================================================',
    ' LOOPBACK_POLICY_SECTION = "step1_loopback"',
    '@@ -1013,6 +1015,7 @@',
    ' #: before it closes anything.',
    ' LOOPBACK_OPEN_REASON = "watcher_loopback"',
    ' LOCKED_LOOPBACK_REF = "watcher_loopback:manifest_pin:"',
    '+LOOPBACK_RANGE_USED_UP = "search_range_used_up"  # the trigger that follows no failed window: it counts for none',
    ' #: Belong to the failed search, so never carried into the new one. (The seven pins cannot be in',
    ' #: ordinary params; the new search runs with no pin bundle.)',
    ' LOOPBACK_DROPPED_PARAMS = frozenset({',
    '@@ -1027,6 +1030,16 @@',
    ' ',
    ' class LoopbackStopped(LoopbackError):',
    '     """A halt file, the stop switch or SIGTERM: nothing is closed, opened or launched."""',
    '+',
    '+',
    '+def _loopback_db_busy(error):',
    '+    while error is not None and not isinstance(error, sqlite3.OperationalError):',
    '+        error = error.__cause__',
    '+    code = getattr(error, "sqlite_errorcode", None)',
    '+    return (isinstance(error, sqlite3.OperationalError)',
    '+            and ((code is not None and (code & 0xff) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED))',
    '+                 or str(error).startswith(("database is locked", "database table is locked",',
    '+                                           "database schema is locked"))))',
    ' ',
    ' ',
    ' def _loopback_hashed_read(path) -> Tuple[bytes, Dict[str, str]]:',
    '@@ -1057,15 +1070,16 @@',
    '     if os.path.lexists(log_file):',
    '         raw, ref = _loopback_hashed_read(log_file)',
    '         for line in raw.splitlines():',
    '-            if b\'"loopback_\' not in line:',
    '+            if b\'"loopback_\' not in line and b\'"window_settled"\' not in line:',
    '                 continue',
    '             try:',
    '                 rec = json.loads(line)',
    '-                if rec["action"] not in ("loopback_to_step1", "loopback_run_passed"):',
    '+                settled = rec["action"] == "window_settled" and rec["step"] == 5  # a pass with the switch off',
    '+                if not settled and rec["action"] not in ("loopback_to_step1", "loopback_run_passed"):',
    '                     continue',
    '                 if rec["record_sha256"] != _loopback_record_sha256(rec):',
    '                     raise ValueError("record_sha256 does not match the record")',
    '-                recorded[rec["new_search_id"]] = rec["loopbacks_used"]',
    '+                recorded[rec["search_id" if settled else "new_search_id"]] = 0 if settled else rec["loopbacks_used"]',
    '             except Exception as e:',
    '                 logger.error("[B109] a loop-back record in %s is not used, the search ledger is "',
    '                              "counted instead: %s: %s", log_file, type(e).__name__, e)',
    '@@ -1074,8 +1088,28 @@',
    '         rec = ledger.get_search(sid)',
    '         if rec is None or rec.opened_reason != LOOPBACK_OPEN_REASON:',
    '             return used, ref',
    '-        used, sid = used + 1, rec.repeat_of',
    '+        # the search that followed a used-up range replaced no failed window: "loop-back 0/n"',
    '+        after_pass = any("B109 loop-back 0/" in event["reason"] for event in ledger.events(sid))',
    '+        used, sid = used + (not after_pass), rec.repeat_of',
    '     return used + recorded[sid], ref',
    '+',
    '+',
    '+def _loopback_last_window_passed(log_file, search_id) -> bool:',
    '+    """Is the last record on a window of this search its pass at Step 5?"""',
    '+    if not os.path.lexists(log_file):',
    '+        return False',
    '+    for line in reversed(_loopback_hashed_read(log_file)[0].splitlines()):',
    '+        try:',
    '+            rec = json.loads(line)',
    '+            action = rec["action"]',
    '+            if action == "loopback_run_passed" and rec["new_search_id"] == search_id:',
    '+                return rec["record_sha256"] == _loopback_record_sha256(rec)',
    '+            if action in ("window_started", "window_failed", "window_settled") and rec["search_id"] == search_id:',
    '+                return (action == "window_settled" and rec["step"] == 5',
    '+                        and rec["record_sha256"] == _loopback_record_sha256(rec))',
    '+        except (ValueError, KeyError, TypeError):',
    '+            continue  # a torn line, or one of another kind',
    '+    return False',
    ' ',
    ' ',
    ' def unfinished_loopback(log_file, search_id) -> Optional[Dict[str, Any]]:',
    '@@ -1091,8 +1125,10 @@',
    '     `window_failed` is written before a failing window is dealt with. A loop-back replaces the search;',
    "     otherwise only the window's own refusal and the halt of that same process settle it. `handler` is",
    '     the process that deals with it, until that process has stopped or halted.',
    '+    A recorded pass of any run on the same search settles it too. `step5_passed`: Step 5 proceeded after',
    '+    it in a run that names no writer (switch off); the next start from Step 1 then counts again.',
    '     `passed_steps`: the steps up to which Steps 2, 3, ... have proceeded in this order since the note,',
    '-    in runs of its owner or in runs that name no writer (switch off)."""',
    '+    in runs of its owner or in runs that name no writer (switch off). `search_id`: the window\'s search."""',
    '     found, refused = None, None  # refused: the process that refused this window its loop-back',
    '     proceeds: Dict[int, int] = {}  # step: the line of its last proceed for this window',
    '     if not os.path.lexists(log_file):',
    '@@ -1111,6 +1147,8 @@',
    '             here = rec.get("search_id") == search_id',
    '             if action == "proceed" and last_step and ("watcher" not in rec or (own and here)):',
    '                 proceeds[rec["step"]] = number',
    '+            if action == "proceed" and found and not last_step and rec["step"] == 5 and "watcher" not in rec:',
    '+                found["step5_passed"] = True',
    '             if not here and action != "loopback_run_passed":',
    '                 continue  # a run on another search, or one that has no window',
    '             if action in ("halt_written", "loopback_skipped_stop") and found:',
    '@@ -1121,7 +1159,7 @@',
    '             elif action == "halt_written":',
    '                 found = None if own and not rec["window_kept"] else found',
    '             elif action == "loopback_run_passed":',
    '-                if (last_step and own and rec["new_search_id"] == search_id',
    '+                if ((own or not last_step) and rec["new_search_id"] == search_id',
    '                         and rec["record_sha256"] == _loopback_record_sha256(rec)):',
    '                     found = None',
    '             elif action == "proceed":',
    '@@ -1147,6 +1185,8 @@',
    '             if proceeds.get(step, -1) <= proceeds.get(step - 1, -1) or step not in proceeds:',
    '                 break',
    '             found["passed_steps"].append(step)',
    '+    if found:',
    '+        found["search_id"] = search_id',
    '     return found',
    ' ',
    ' ',
    '@@ -1235,6 +1275,13 @@',
    '     return Path(json.loads(manifest.read_bytes())["primary_output"])',
    ' ',
    ' ',
    '+def _run_meant_as_single(start_step, end_step, test_run) -> bool:',
    '+    """THE one place that decides it: this run opens no next search. Nothing else changes: the refusal beside another',
    "+    WATCHER, the window's note and the search's own dataset version are as in any run. A start from Step 0 or 1",
    '+    that ends before Step 5 cannot say whether its window passes; the poll\'s test mode is a test."""',
    '+    return test_run or (start_step <= 1 and end_step < 5)',
    '+',
    '+',
    ' def step5_model_hashes() -> Optional[Dict[str, str]]:',
    '     """{file name: sha256} of the model files and sidecar in Step 5\'s model folder, or None."""',
    '     try:',
    '@@ -1274,7 +1321,10 @@',
    '         if mode != "on":',
    '             raise ValueError(f"mode must be \'off\' or \'on\', got {mode!r}")',
    '         default_min = FILE_VALIDATION_CONFIG["json_array_minimums"]["survivors_with_scores*.json"]',
    '-        out = {"policy_file": ref}',
    '+        manifest_pin = sec.get("step1_manifest_pin", False)',
    '+        if type(manifest_pin) is not bool:',
    '+            raise ValueError(f"step1_manifest_pin must be a boolean, got {manifest_pin!r}")',
    '+        out = {"policy_file": ref, "step1_manifest_pin": manifest_pin}',
    '         for key, null_value in (("max_loopbacks", None), ("min_own_survivors", default_min),',
    '                                 ("window_trials", None),',
    '                                 ("step5_all_families_failed_exit_code", None)):',
    '@@ -1309,22 +1359,35 @@',
    '     return {"sidecar": json.loads(raw), "ref": ref, "npz": gen_dir / BINARY_NPZ_NAME}',
    ' ',
    ' ',
    '-def count_own_survivors(step: int, before_generation_id: Optional[str]) -> Dict[str, Any]:',
    '+def count_own_survivors(step: int, before_generation_id: Optional[str], search_id: Optional[str],',
    '+                        window_seed: Optional[int], any_chunk: bool = False) -> Dict[str, Any]:',
    '     """This run\'s OWN survivors (owner 2026-12-08 17:07), never the cumulative file\'s rows.',
    ' ',
    '     Step 1: `l2_winner_count` of the generation this run published: the distinct seeds its own',
    '     sieve kept, before the merge with earlier rows. The generation must be the direct child of',
    "-    the one that was current before this run's Step 1; anything else raises.",
    "+    the one that was current before this run's Step 1, and the search database must link it to this",
    "+    window's search, at the seed this window's Step 1 started from; anything else raises. `any_chunk`: a",
    '+    run that has no Step 1 of its own asks for the link to the search only.',
    '     Step 3: the same number, less every seed of this run\'s interval that has no scored row."""',
    '     gen = read_current_generation()',
    '     if gen is None:',
    '         raise LoopbackError("no survivor generation is published")',
    '     side = gen["sidecar"]',
    '-    if (side["generation_id"] == before_generation_id',
    '+    if not any_chunk and (',
    '+            side["generation_id"] == before_generation_id',
    '             or side["parent_generation_id"] != before_generation_id):',
    '         raise LoopbackError(',
    '             f"current generation {side[\'generation_id\']} (parent {side[\'parent_generation_id\']}) is "',
    '             f"not the one this run\'s Step 1 published on top of {before_generation_id}")',
    '+    from database_system import DistributedPRNGDatabase',
    '+    link = DistributedPRNGDatabase().step1_search_ledger().generation_link(side["generation_id"], search_id)',
    '+    if (link is None or link["search_id"] != search_id or link["seed_start"] != side["seed_start"]',
    '+            or (not any_chunk and link["seed_start"] != window_seed)):',
    '+        raise LoopbackError(',
    '+            f"current generation {side[\'generation_id\']} (seeds from {side[\'seed_start\']}) is linked to "',
    '+            + (f"search {link[\'search_id\']}, seeds from {link[\'seed_start\']}" if link else "no search")',
    '+            + f"; this window is search {search_id}"',
    '+            + ("" if any_chunk else f", seeds from {window_seed}"))',
    '     own, evidence = side["l2_winner_count"], [gen["ref"]]',
    '     if type(own) is not int or own < 0:',
    '         raise LoopbackError(f"l2_winner_count is {own!r}")',
    '@@ -1347,8 +1410,9 @@',
    ' ',
    ' ',
    ' def own_seeds_scored() -> Tuple[bool, List[Dict[str, str]]]:',
    '-    """Does Step 3\'s file hold any seed of the current generation\'s own interval, and the files read.',
    '-    None: Step 3 has not run for this generation. (Which search a scored row belongs to is not known.)"""',
    '+    """Does Step 3\'s file hold every seed of the current generation\'s own interval, and the files read.',
    '+    Step 3 scores all or fails, so if one is missing the file is an older one: Step 3 has not run for this',
    '+    generation. (Which search a scored row belongs to is not known.)"""',
    '     import io',
    '     import numpy as np',
    '     gen = read_current_generation()',
    '@@ -1359,7 +1423,7 @@',
    '     with np.load(io.BytesIO(raw)) as npz:',
    '         own = {int(x) for x in npz["seeds"] if side["seed_start"] <= x < side["seed_end_exclusive"]}',
    '     raw, scored_ref = _loopback_hashed_read("survivors_with_scores.json")',
    '-    return (any(int(row["seed"]) in own for row in json.loads(raw)), [gen["ref"], ref, scored_ref])',
    '+    return (own <= {int(row["seed"]) for row in json.loads(raw)}, [gen["ref"], ref, scored_ref])',
    ' ',
    ' ',
    ' def loopback_work_text(work) -> str:',
    '@@ -1399,6 +1463,15 @@',
    '         "derived_anchor_domain": anchor is not None,',
    '         "anchor_holdout_guard": anchor == anchor_domain_tag(True, True),',
    '     }',
    '+',
    '+',
    '+def _loopback_check_after_db_wait(watcher, ledger):',
    '+    state_of = ledger._search_state',
    '+',
    '+    def look_again(conn, search_id):  # open_search asks this first once it has the database (up to 30 s)',
    '+        watcher._loopback_refuse_if_stopped()',
    '+        return state_of(conn, search_id)',
    '+    ledger._search_state = look_again  # on this one object, used for this one search only',
    ' ',
    ' ',
    ' def open_loopback_search(watcher, params, failed_search_id, seed_start, why, *,',
    '@@ -1442,14 +1515,17 @@',
    '         )',
    '         if not automatic:',
    '             watcher._loopback_refuse_if_stopped()',
    '-            ledger.close_search(failed_search_id, f"STEP1_SEARCH_ENDED: {message}")',
    '+            with contextlib.closing(ledger._connect()) as conn, conn:',
    '+                conn.execute("BEGIN IMMEDIATE")',
    '+                watcher._loopback_refuse_if_stopped()',
    '+                ledger.close_search(failed_search_id, f"STEP1_SEARCH_ENDED: {message}", conn=conn)',
    '             return {"failed_search_id": failed_search_id, "ended_message": message}',
    ' ',
    '         rec = step1_search_cli(watcher, argparse.Namespace(',
    '             params=json.dumps(followup), step1_search_close=None, step1_search_status=False,',
    '             search_range_start=seed_start, search_range_end=ended.range_end_exclusive,',
    '             search_reason=why, search_repeat_of=ended.search_id,',
    '-        ), replaces_reason=f"STEP1_SEARCH_ENDED: {message}")',
    '+        ), replaces_reason=f"STEP1_SEARCH_ENDED: {why}. {omitted}")',
    '         if isinstance(rec, int):',
    '             raise LoopbackError(f"the Step 1 opener refused the successor (exit {rec})")',
    '         return {"failed_search_id": failed_search_id, "new_search_id": rec.search_id,',
    '@@ -1460,6 +1536,7 @@',
    '     presented = step1_presented_configuration(final, None)',
    '     commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],',
    '                             capture_output=True, text=True, timeout=30).stdout.strip()',
    '+    _loopback_check_after_db_wait(watcher, ledger)',
    '     watcher._loopback_refuse_if_stopped()',
    '     try:',
    '         rec, _ = ledger.open_search(',
    '@@ -1474,6 +1551,8 @@',
    '                           f"{datetime.now().isoformat(timespec=\'seconds\')}",',
    '             repository_commit=commit or "unknown", repeat_of=failed_search_id,',
    '             replaces=failed_search_id, replaces_reason=why)',
    '+    except LoopbackStopped:',
    '+        raise',
    '     except Exception as e:',
    '         raise LoopbackError(f"the ledger refused to replace search {failed_search_id}, nothing was "',
    '                             f"closed or opened: {type(e).__name__}: {e}") from e',
    '@@ -1600,12 +1679,22 @@',
    ' ',
    ' ',
    '-def _prepare_step1_dataset_freeze(watcher, params, pin_bundle, *, step=1):',
    '-    """Prove the selected open search\'s dataset before taking a process freeze."""',
    '+def _step1_runs_own_version(authority, search_id, lineage, own, *, needed=False):',
    '+    """The run\'s version: `own`, or else the newest now; None while it cannot be read, unless `needed`. Refused',
    '+    when its draw history is not the search\'s but a corrected one."""',
    '+    if own is None:',
    '+        try:',
    '+            own = authority.resolve_dataset_path(str(Path(REPO_ROOT) / authority.LEGACY_ALIAS_NAME))',
    '+        except Exception as exc:',
    '+            if needed:',
    '+                raise authority.DatasetIdentityError(f"the newest dataset version cannot be read: {exc}") from exc',
    '+            logger.warning("[P0.5] the newest dataset version cannot be read now; it is compared with Step 1 search "',
    '+                           "%s before a later step: %s", search_id, exc)',
    '+            return None',
    '+    if own.dataset_lineage_id != lineage:',
    '+        authority.clear_frozen_dataset()',
    '+        raise authority.DatasetIdentityError(',
    '+            "STEP1_SEARCH_VERSION_CORRECTED: draw history corrected: --step1-search-status (the ID), "',
    '+            "--step1-search-close ID --search-reason WHY, --step1-search-open, then start at Step 1. "',
    '+            f"Search {search_id}")',
    '+    return own',
    '+',
    '+',
    '+def _step_to_start_after_halt(watcher, step, reasoning=""):',
    '+    """The step that a halt\'s text names: the halted one, but Step 1 when only a start there compares the draw',
    '+    history: it was corrected, or this run prepared a search and could not compare its version yet."""',
    '+    for_search, own, _ = getattr(watcher, "_step1_freeze", None) or (None, None, None)',
    '+    not_compared = step > 1 and for_search is not None and own is None',
    '+    return 1 if not_compared or "STEP1_SEARCH_VERSION_CORRECTED" in reasoning else step',
    '+',
    '+',
    '+def _prepare_step1_dataset_freeze(watcher, params, pin_bundle, *, step=1, run_ended=False):',
    '+    """Freeze the selected open search\'s own dataset version, for Steps 0 and 1 only. The run\'s version (the',
    '+    newest when Step 0 or 1 begins) is set aside and is the freeze again from Step 2 on."""',
    '     if not getattr(watcher.config, "step1_manifest_pin", False):',
    '         return None',
    '     from miner import dataset_authority as authority',
    ' ',
    '-    if authority.get_frozen_dataset() is not None:',
    '+    frozen = authority.get_frozen_dataset()',
    '+    for_search, own, search_id = getattr(watcher, "_step1_freeze", None) or (None, None, None)',
    '+    in_use = frozen is not None and frozen is for_search',
    '+    if in_use and step <= 1:',
    '         return None',
    '+    if in_use:',
    '+        authority.clear_frozen_dataset()',
    '+        frozen = None',
    '+    if run_ended or step <= 1:',
    '+        watcher._step1_freeze = None',
    '     final = params or {}',
    '     try:',
    '+        if step > 1:',
    '+            if for_search is not None and own is None and not run_ended:  # it could not be read at Step 1',
    '+                own = _step1_runs_own_version(authority, search_id, for_search.dataset_lineage_id, frozen,',
    '+                                              needed=step == 6)',
    '+                watcher._step1_freeze = (for_search, own, search_id)',
    '+                in_use = frozen is None',
    '+            if in_use and own is not None:',
    '+                authority.freeze_run_dataset(own, run_label="watcher_run")',
    '+            return None',
    '@@ -1619,9 +1708,25 @@',
    '         if step != 1 or any(key in final for key in _P05_DATASET_PARAM_KEYS):',
    '             record = _step1_search_before_freeze(final)',
    '             if record is not None:',
    '-                _freeze_step1_search_dataset(record)',
    '-            else:',
    '-                p05_freeze_dataset(run_label=f"watcher_step{step}")',
    '+                authority.clear_frozen_dataset()',
    '+                for_search = _freeze_step1_search_dataset(record)',
    '+                own = _step1_runs_own_version(authority, record.search_id, record.dataset_lineage_id, frozen)',
    '+                watcher._step1_freeze = (for_search, own, record.search_id)',
    '+                if own is not None and own.version_id != record.dataset_version_id:',
    '+                    logger.warning("[P0.5] Step 1 search %s keeps its own dataset version %s, older than this "',
    '+                                   "run\'s %s; Steps 2 to 5 read the search\'s draws, Step 6 this run\'s", record.search_id,',
    '+                                   record.dataset_version_id, own.version_id)',
    '     except authority.DatasetAuthorityError as exc:',
    '         message = f"DATASET_AUTHORITY_P0_5: {exc}"',
    '         logger.error("Step %d blocked before dispatch: %s", step, message)',
    '@@ -2740,6 +2740,7 @@',
    '         _extra = []',
    "         if 'return_code' in _res:",
    '             _extra.append(f"Exit code: {_res.get(\'return_code\')}")',
    '+        _from = _step_to_start_after_halt(self, step, decision.reasoning)',
    '         notify_telegram(safe_text(lambda: build_step_message(',
    '             "CRITICAL][ACTION REQUIRED", step, _why,',
    '             changed=("no setting changed by WATCHER on a halt; retries used for this step: "',
    '@@ -2747,10 +2748,10 @@',
    '             next_action=(',
    '                 f"{halt_status}. After review, log the clear and run "',
    '                 "python3 -m agents.watcher_agent --clear-halt alone. "',
    '-                f"Then, in a separate command: --run-pipeline --start-step {step}."',
    '+                f"Then, in a separate command: --run-pipeline --start-step {_from}."',
    '                 if shared_halt else',
    '                 "pipeline HALTED (halt file written). Human review required; to resume after "',
    '-                f"review: watcher_agent.py --clear-halt --run-pipeline --start-step {step}"',
    '+                f"review: watcher_agent.py --clear-halt --run-pipeline --start-step {_from}"',
    '             ),',
    '             extra=_extra)))',
    ' ',
    '@@ -2805,6 +2806,7 @@',
    '         if decision.warnings:',
    '             print(f"Warnings: {decision.warnings}")',
    '         print("-" * 60)',
    '+        step = _step_to_start_after_halt(self, step, decision.reasoning)',
    '         print("To resume after review:")',
    '         if configured_halt():',
    '             print("  Log the clear in logs/e2e_session/, then run python3 -m agents.watcher_agent --clear-halt alone.")',
    '@@ -2885,10 +2984,9 @@',
    '                 return self.run_step(step, params, _pin_bundle=_pin_bundle, _loop=_loop)',
    '             finally:',
    '                 self._loop_ctx = _prev_loop_ctx',
    '-        if step in (0, 1):',
    '-            refused = _prepare_step1_dataset_freeze(self, params, _pin_bundle, step=step)',
    '-            if refused is not None:',
    '-                return refused',
    '+        refused = _prepare_step1_dataset_freeze(self, params, _pin_bundle, step=step)',
    '+        if refused is not None:',
    '+            return refused',
    "         _n1 = getattr(self, '_n1_record', None)  # [N1 item 6 lane N] applied-values record; absent when off",
    '         if _n1 is not None and not _n1.in_dispatch:  # [N1] one dispatch wrapper records what the step applies',
    '             return _n1.dispatch(type(self).run_step, self, step, params, _pin_bundle=_pin_bundle, _loop=_loop)  # [N1] [ITEM6 sync] _loop passed through',
    '@@ -2985,15 +3083,6 @@',
    '                 else:',
    '                     logger.debug(f"Skipping param \'{key}\' - not declared in step {step} manifest")',
    ' ',
    '-        if step > 1 and getattr(self.config, "step1_manifest_pin", False):',
    '-            from miner.dataset_authority import LEGACY_ALIAS_NAME',
    '-',
    '-            if any(Path(path).name == LEGACY_ALIAS_NAME',
    '-                   for path in manifest_data.get("required_inputs", ())):',
    '-                refused = _prepare_step1_dataset_freeze(self, params, _pin_bundle, step=step)',
    '-                if refused is not None:',
    '-                    return refused',
    '-',
    '         # FRESHNESS CHECK (Phase 1 Patch v1.1.2)',
    '         # [S152] --force-step bypass: treat output as stale for forced steps',
    "         _force_steps = getattr(self.config, 'force_steps', None) or set()",
    '@@ -3130,10 +3219,6 @@',
    '         #      (requirement 5).',
    '         _p05_dataset_keys = [k for k in _P05_DATASET_PARAM_KEYS if k in final_params]',
    '         if _p05_dataset_keys:',
    '-            if step > 1:',
    '-                refused = _prepare_step1_dataset_freeze(self, params, _pin_bundle, step=step)',
    '-                if refused is not None:',
    '-                    return refused',
    '             from miner import dataset_authority as _dsauth',
    '             from miner.range_miner_worker import (',
    '                 DatasetProvisioningError as _P05ProvErr,',
    '@@ -3142,14 +3227,7 @@',
    '                 _p05_frozen = p05_freeze_dataset(run_label=f"watcher_step{step}")',
    '                 for _k in _p05_dataset_keys:',
    '                     _p05_before = final_params[_k]',
    "-                    # A full-dataset step must use the open search's version even",
    '-                    # when its argument names a different published version.',
    '-                    if (step > 1 and getattr(self.config, "step1_manifest_pin", False)',
    '-                            and _p05_frozen.resolution_source == "explicit_version"',
    '-                            and _dsauth.VERSION_FILENAME_RE.fullmatch(Path(str(_p05_before)).name)):',
    '-                        final_params[_k] = _p05_frozen.path',
    '-                    else:',
    '-                        final_params[_k] = p05_resolve_dataset_path(str(_p05_before))',
    '+                    final_params[_k] = p05_resolve_dataset_path(str(_p05_before))',
    '                     if final_params[_k] != _p05_before:',
    '                         logger.info(',
    '                             "[P0.5] step %d param %s: %s -> %s",',
    '@@ -3229,5 +3313,6 @@',
    '                     fleet_status=_p05_fleet_status,',
    '                     extra={"step": step, "script": script,',
    '-                           "dataset_params": _p05_dataset_keys},',
    '+                           "dataset_params": _p05_dataset_keys,',
    '+                           "dataset_files": {k: final_params[k] for k in _p05_dataset_keys}},  # as given to the step',
    '                 )',
    '             except (_dsauth.DatasetAuthorityError, _P05ProvErr) as _p05_err:',
    '@@ -3564,6 +3642,22 @@',
    '                 logger.error("Step %d blocked before dispatch: %s (argv %s)", step, _msg, cmd)  # [B35 B8/P1]',
    '                 print(f"❌ {_msg}")  # [B35 B8/P1]',
    '                 return {"success": False, "error": _msg, "blocked_by": "step2_pin_not_routed"}  # [B35 B8/P1]',
    '+        if step == 2 and _b35_pin_before is None:  # [B210] only a pin that is truly absent counts as "no old pin"',
    '+            from utils.step2_config import pin_path_for',
    '+            _b210_pin = pin_path_for(_b35.CONFIG_FILE)',
    '+            try:',
    '+                _b210_err = _b210_pin.is_file() and "it is there, but its sha256 could not be taken"',
    '+                if not _b210_err:',
    '+                    with contextlib.suppress(FileNotFoundError):',
    '+                        os.stat(_b210_pin)',
    '+            except OSError as _b210_e:',
    '+                _b210_err = f"{type(_b210_e).__name__}: {_b210_e}"',
    '+            if _b210_err:',
    '+                _msg = (f"STEP2_OLD_PIN_UNREADABLE: the old Step 2 pin {_b210_pin} cannot be read ({_b210_err}), so a "',
    '+                        "new one could not be told from it; refused before dispatch.")',
    '+                logger.error("Step %d blocked before dispatch: %s", step, _msg)',
    '+                print(f"❌ {_msg}")',
    '+                return {"success": False, "error": _msg, "blocked_by": "step2_old_pin_unreadable"}',
    '         if step == 5: self._step5_output_dir = final_params.get("output_dir")  # [W2 2026-11-27] for the why-report flag',
    '         logger.info(f"EXEC CMD: {\' \'.join(cmd)}")',
    '         try:',
    '@@ -4397,7 +4491,8 @@',
    '         self._log_window("window_started", 1, None, {',
    '             **window, "why": f"left open by a run that went on with it: {why}",',
    '             "watcher": f"{self._lb_writer}:left open", "taken_over_from": window["watcher"],',
    '-            "step3_counted": step3_counted or window.get("step3_counted", False)})',
    '+            "step3_counted": step3_counted or window.get("step3_counted", False),',
    '+            "step3_skipped": False})  # of this run only',
    '         self._step1_search_id = None',
    ' ',
    '     def _loopback_note_failed(self, window):',
    '@@ -4410,8 +4505,10 @@',
    '         from types import SimpleNamespace',
    '         for step in steps:',
    '             trigger = self._loopback_trigger(',
    '-                step, {}, SimpleNamespace(recommended_action="proceed"),',
    '-                {"policy": policy, "before_generation_id": window["before_generation_id"]})',
    '+                step, {"skipped": window.get("step3_skipped")}, SimpleNamespace(recommended_action="proceed"),',
    '+                {"policy": policy, "search_id": window["search_id"], "window_seed": window.get("window_seed"),',
    '+                 "any_chunk": window.get("any_chunk", False),',
    '+                 "before_generation_id": window["before_generation_id"]})',
    '             if trigger:',
    '                 return trigger',
    '         return None',
    '@@ -4460,11 +4557,12 @@',
    '                 return None',
    '             gen = read_current_generation()',
    '             unpublished = window["before_generation_id"] == (gen and gen["sidecar"]["generation_id"])',
    '-            step3 = start_step > 3 and 3 in window["passed_steps"]',
    '             short = None if unpublished else self._loopback_why_short(',
    '                 window, (1, 3) if start_step > 3 else (1,), policy)',
    '             if short:',
    '                 self._step1_search_id = sel.search.search_id',
    "+                # a Step 3 that was skipped proceeded too: only a file with every own seed is this window's",
    '+                step3 = start_step > 3 and 3 in window["passed_steps"] and own_seeds_scored()[0]',
    '                 self._loopback_leave_open(window, short, step3)',
    '                 return None',
    '             self._step1_search_id = sel.search.search_id',
    '@@ -4488,8 +4586,76 @@',
    '             return window',
    '         short = self._loopback_why_short(window, (1, 3) if step >= 3 else (1,), policy)',
    '         if short:',
    '-            self._loopback_leave_open(window, short, step >= 3)',
    '+            self._loopback_leave_open(window, short, step >= 3 and not window.get("step3_skipped"))',
    '         return None if short else window',
    '+',
    '+    def _loopback_settled_by_hand(self, window, policy) -> bool:',
    '+        """A failed window after which Step 5 passed with the switch off: settled here if the search\'s current',
    '+        generation has enough own survivors, all counted now. If not, it stays a failed window."""',
    '+        if not window.pop("step5_passed", False):',
    '+            return False',
    '+        short = self._loopback_why_short({"search_id": window["search_id"], "before_generation_id": None,',
    '+                                          "any_chunk": True}, (3,), policy)',
    '+        if short:',
    '+            logger.warning("[B109] Step 5 passed after the window of search %s failed, but that does not "',
    '+                           "settle it: %s", window["search_id"], short)',
    '+            return False',
    '+        self._log_window("window_settled", 5, None, {',
    '+            "why": f"Step 5 passed after this window failed ({window[\'why\']}), in a run that names no writer "',
    '+                   "(switch off), and the search\'s current generation has enough own survivors"})',
    '+        return True',
    '+',
    '+    def _loopback_late_start(self) -> Dict[str, Any]:',
    '+        """For a run that starts after Step 1: the survivors it works on, to judge its Step 5 pass by."""',
    '+        try:',
    '+            gen = read_current_generation()',
    '+            return {"generation_id": gen and gen["sidecar"]["generation_id"], "model_before": None}',
    '+        except Exception as e:',
    '+            logger.error("[B109] current generation unreadable, a pass of this run is not recorded: %s", e)',
    '+            return {"generation_id": None, "model_before": None}',
    '+',
    '+    def _loopback_late_pass(self, step, results, decision, params, policy, late):',
    '+        """Step 5 passed in a run that started after Step 1: the same record as in a run from Step 1, if the',
    '+        run worked on survivors of the selected search, enough of them its own, and no other running WATCHER',
    '+        has the window. Otherwise nothing is recorded and the run goes on."""',
    '+        search_id = None',
    '+        try:',
    '+            sel = self._loopback_selected(params)',
    '+            search_id = sel.search and sel.search.search_id',
    '+            window = search_id and unfinished_loopback(self.config.log_file, search_id)',
    '+            gen = read_current_generation()',
    '+            now = gen and gen["sidecar"]["generation_id"]',
    '+            if not search_id or now is None:',
    '+                why = "there is no search or no survivor generation"',
    '+            elif window and self._loopback_claim(window, None)[0]:',
    '+                why = "another running WATCHER has the window"',
    '+            elif now != late["generation_id"] or (window and window.get("before_generation_id") == now):',
    '+                why = "it worked on older survivors than the window\'s"',
    '+            else:',
    '+                why = self._loopback_why_short({"search_id": search_id, "before_generation_id": None,',
    '+                                                "any_chunk": True}, (3,), policy)',
    '+        except Exception as e:',
    '+            why = f"{type(e).__name__}: {e}"',
    '+        if why:',
    '+            logger.info("[B109] this Step 5 pass is not recorded for search %s: %s", search_id, why)',
    '+        else:',
    '+            self._loopback_record_pass(step, results, decision, late["model_before"], search_id)',
    '+',
    '+    def _loopback_record_pass(self, step, results, decision, model_before, search_id, *, verify_scores=False):',
    '+        """This window passed: a new count (the rule of loopbacks_used), if Step 5 wrote a model."""',
    '+        if step == 5 and decision.recommended_action == "proceed" and not results.get("skipped"):',
    '+            if verify_scores:',
    '+                try:',
    '+                    if not own_seeds_scored()[0]:',
    '+                        return',
    '+                except Exception as exc:',
    '+                    logger.warning("[B109] this Step 5 pass is not recorded for %s: %s", search_id, exc)',
    '+                    return',
    '+            wrote, hashes = step5_model_written(model_before)',
    '+            passed = {"action": "loopback_run_passed" if wrote else "loopback_pass_not_counted",',
    '+                      "new_search_id": search_id, "watcher": self._lb_writer,',
    '+                      **({"loopbacks_used": 0} if wrote else {}), **hashes}',
    '+            self._log_decision({**passed, "record_sha256": _loopback_record_sha256(passed)})',
    ' ',
    '     def _loopback_refuse_start(self, owner, window, work=None, start_step=None, asked=None,',
    '                                unread=None) -> Dict[str, Any]:',
    '@@ -4528,6 +4694,30 @@',
    '             + (f", or the same with --start-step {starts} (the run goes on with it). " if starts else ". ") +',
    '             f"Never do that while process {pid} is working"))',
    ' ',
    '+    def _loopback_db_stayed_busy(self, why, work) -> Dict[str, Any]:',
    '+        """The search database stayed busy: told and answered as a refused start. The window is kept."""',
    '+        done = loopback_work_text(work)',
    '+        return self._loopback_refused(',
    '+            f"the search database stayed busy. {why}" + (f". Before this refusal this run did work: {done}" if done else ""),',
    '+            done, work, "start again from Step 1 when no other program holds prng_analysis.db. A window that was not "',
    '+            "judged is kept and is taken up then")',
    '+',
    '+    def _loopback_range_taken(self, lb) -> Optional[Dict[str, Any]]:',
    '+        """Another start opened the search that follows this used-up range: the answer of a refused start.',
    '+        None if the used-up search is still the selected one, or that cannot be looked up."""',
    '+        try:',
    '+            now = self._loopback_selected(lb["params"]).search',
    '+        except Exception as e:',
    '+            logger.error("[B109] the search that follows the used-up range was not looked up: %s", e)',
    '+            return None',
    '+        if now is None or now.search_id == self._step1_search_id:',
    '+            return None',
    '+        done = loopback_work_text(lb["work"])',
    '+        return self._loopback_refused(',
    '+            f"Step 1 search {self._step1_search_id[:16]} used up its seed range, and another start has already opened "',
    '+            f"the next one, {now.search_id[:16]}" + (f". Before this refusal this run did work: {done}" if done else ""),',
    '+            done, lb["work"], "none: the other start goes on with the new search. If it has ended, start again")',
    '+',
    '     def _loopback_refused(self, why, done, work, next_action) -> Dict[str, Any]:',
    '         """The text, the log line and the answer of a refused start."""',
    '         logger.error("[B109] start refused: %s", why)',
    '@@ -4605,7 +4795,9 @@',
    '             if sel.search is None:',
    '                 return None',
    '             self._step1_search_id = sel.search.search_id',
    '+            lb["search_id"], lb["window_seed"] = self._step1_search_id, sel.next_seed_start',
    '             complete = sel.state == SEL_SEARCH_COMPLETE',
    '+            self._loopback_replay_notices(sel.search)',
    '             window = unfinished_loopback(self.config.log_file, self._step1_search_id)',
    '             asked, lb["take_over"] = lb["take_over"], None  # only for the window found at the start',
    '             if window and "end_step" in window:',
    '@@ -4619,23 +4811,53 @@',
    '                 started, window = window, self._loopback_judge_started(window, complete, lb)',
    '                 if window:',
    '                     self._loopback_take_over(started)',
    '+                    if lb.get("single") and "trigger" in window:',
    '+                        self._loopback_note_failed(window)',
    '             elif window:  # it failed: refused only while another WATCHER is dealing with it',
    '                 window.pop("handler", None)',
    '-                self._loopback_note_failed(window)',
    '+                if self._loopback_settled_by_hand(window, lb["policy"]):',
    '+                    window = None',
    '+                else:',
    '+                    self._loopback_note_failed(window)',
    '+            if lb.get("single") and not running and window and "trigger" in window:',
    '+                window, lb["left"] = None, True  # its note stays for a run that may open the next search',
    '+            used_up = None',
    '+            if complete and not running and not window:',
    '+                used_up = f"Step 1 search {self._step1_search_id[:16]} used up its seed range and its last window "',
    '+                passed = _loopback_last_window_passed(self.config.log_file, self._step1_search_id)',
    '+                if passed and not lb.get("single"):',
    '+                    window = {"trigger": LOOPBACK_RANGE_USED_UP, "seed_start": sel.search.range_start,',
    '+                              "why": f"{used_up}passed"}',
    '             stop = None if running or window else self._loopback_stop()',
    '             if stop:  # its owner may have halted since the first look: Step 1 does not run beside a halt file',
    '                 return {"success": False, "error": f"Step 1 was not started: {stop}", "loopback_stopped": True}',
    '-            if not window and not complete:',
    '+            if not window and not complete and not lb.get("left"):  # a new note would replace the failed window\'s',
    '                 self._log_window("window_started", 1, None, {',
    '                     "why": "Step 1 is about to run", "end_step": lb["end_step"],',
    '-                    "before_generation_id": lb["before_generation_id"],',
    '+                    "before_generation_id": lb["before_generation_id"], "window_seed": lb["window_seed"],',
    '                     "watcher": self._lb_writer})',
    '                 lb["noted"] = self._step1_search_id',
    '         except Exception as e:  # Step 1 does not run un-noted; an earlier note stays unsettled',
    '+            if _loopback_db_busy(e):',
    '+                stop = self._loopback_stop()',
    '+                if stop:',
    '+                    return {"success": False, "error": f"Step 1 was not started: {stop}", "loopback_stopped": True}',
    '+                return self._loopback_db_stayed_busy(f"Step 1 was not started: {type(e).__name__}: {e}", lb["work"])',
    '             return {"success": False, "error": "STEP1_SEARCH_LOOKUP_FAILED: before Step 1 the search or "',
    '                                                f"the window\'s note failed: {type(e).__name__}: {e}"}',
    '         if running:',
    '             return self._loopback_refuse_start(running, window, lb["work"], asked=asked)',
    '+        if not window and used_up:  # Step 1 stops cleanly below; never without a text',
    '+            by_run = passed or lb.get("left")',
    '+            why = (used_up + ("passed" if passed else "failed" if by_run else "has no recorded pass at Step 5")',
    '+                   + (". This is a single run, which opens no next search" if by_run else',
    '+                      ". No next search is opened by itself"))',
    '+            logger.warning("[B109] %s", why)',
    '+            notify_telegram(safe_text(lambda: build_step_message(',
    '+                "SEARCH USED UP][ACTION REQUIRED", 1, why,',
    '+                changed="nothing: no search closed or opened, no halt file written",',
    '+                next_action="start Steps 1 to 6: that run deals with the next search" if by_run else',
    '+                "open the next search by hand (watcher_agent.py --step1-search-open), then start again")))',
    '         if not window:',
    '             return None',
    '         logger.warning("[B109] unfinished window of search %s: %s", self._step1_search_id, window["why"])',
    '@@ -4662,12 +4884,13 @@',
    '                     if scored:',
    '                         trigger = self._loopback_short(window, steps[1:], lb["policy"])',
    '                     else:  # Step 1 published after those steps ran: they passed on older survivors',
    '-                        logger.warning("[B109] Step 3 has scored none of this window\'s own seeds: %s", files)',
    '+                        logger.warning("[B109] Step 3 has not scored all of this window\'s own seeds: %s", files)',
    '                         passed = False',
    '                 if trigger:',
    '                     return {**trigger, "resumed_from": window["resumed_from"]}',
    '                 if passed:',
    '-                    counted = count_own_survivors(steps[-1], window["before_generation_id"])',
    '+                    counted = count_own_survivors(steps[-1], window["before_generation_id"],',
    '+                                                  window["search_id"], window.get("window_seed"))',
    '                     self._log_window("window_settled", last, None, {',
    '                         **window, **counted, "why": f"Steps 2 to {last} passed after the note, in a run "',
    '                                                     "that names no writer (switch off)"})',
    '@@ -4703,19 +4926,28 @@',
    '             code = lb["policy"]["step5_all_families_failed_exit_code"]',
    '             if failed and results.get("return_code") == code:',
    '                 return {"trigger": "step5_all_families_failed", "return_code": code,',
    '-                        "seed_start": lb["seed_start"], "evidence": [],',
    '+                        "seed_start": lb["seed_start"], "evidence": lb["evidence"],',
    '                         "why": f"Step 5 exited {code}: every model family failed"}',
    '             return None',
    '         # Step 1 is counted only when it passed; Step 3 also when its own file check failed (that',
    "-        # is today's too-few halt). A step that itself reported failure escalates as before.",
    '-        if failed or not (step == 3 or (step == 1 and decision.recommended_action == "proceed")):',
    "+        # is today's too-few halt). A step that itself reported failure escalates as before. A skipped",
    '+        # Step 3 scored nothing for this window: its file is not counted.',
    '+        skipped = step == 3 and isinstance(results, dict) and results.get("skipped")',
    '+        if failed or skipped or not (step == 3 or (step == 1 and decision.recommended_action == "proceed")):',
    '             return None',
    '-        counted = count_own_survivors(step, lb["before_generation_id"])',
    '-        lb["seed_start"] = counted["seed_start"]',
    '+        counted = count_own_survivors(step, lb["before_generation_id"], lb["search_id"], lb["window_seed"],',
    '+                                      lb.get("any_chunk", False))',
    '+        lb["seed_start"], lb["evidence"] = counted["seed_start"], counted["evidence"]',
    '         minimum = lb["policy"]["min_own_survivors"]',
    '         logger.info("[B109] Step %d: own survivors %d (minimum %d), cumulative file %d",',
    '                     step, counted["own_survivors"], minimum, counted["cumulative_rows"])',
    '         if counted["own_survivors"] >= minimum:',
    '+            self._log_decision({  # rule 9: the files that decided it',
    '+                "step": step, "step_name": STEP_NAMES[step], "action": "own_survivors_enough",',
    '+                "reasoning": f"Step {step}: own survivors {counted[\'own_survivors\']} >= {minimum}",',
    '+                "search_id": lb["search_id"], "min_own_survivors": minimum, **counted})',
    '+            if step == 3:',
    '+                lb["step3_counted"] = True',
    '             return None',
    '         return {"trigger": "too_few_own_survivors", "min_own_survivors": minimum, **counted,',
    '                 "why": f"Step {step}: this run\'s own survivors {counted[\'own_survivors\']} < "',
    '@@ -4726,19 +4958,23 @@',
    '         stop, which ends the run there (if it was cleared meanwhile, the unfinished window is taken',
    '         up again). Otherwise (False, decision), where a failing window is an escalation."""',
    '         trigger, used, count_file = None, None, None',
    '+        if lb.get("left"):',
    '+            return False, decision  # a single run that left its failed window open judges nothing more',
    '         try:',
    '+            if step == 3:',
    '+                lb["step3_counted"] = False',
    '             trigger = self._loopback_trigger(step, results, decision, lb)',
    '             if trigger is None:',
    '-                if step == 5 and decision.recommended_action == "proceed" and not results.get("skipped"):',
    '-                    # this window passed: a new count (the rule above), if Step 5 wrote a model',
    '-                    wrote, hashes = step5_model_written(lb["model_before"])',
    '-                    passed = {"action": "loopback_run_passed" if wrote else "loopback_pass_not_counted",',
    '-                              "new_search_id": self._step1_search_id, "watcher": self._lb_writer,',
    '-                              **({"loopbacks_used": 0} if wrote else {}), **hashes}',
    '-                    self._log_decision({**passed, "record_sha256": _loopback_record_sha256(passed)})',
    '+                self._loopback_record_pass(step, results, decision, lb["model_before"], self._step1_search_id,',
    '+                                           verify_scores=not lb.get("step3_counted"))',
    '                 return False, decision',
    '             if not results.get("unfinished_loopback"):',
    '                 self._log_window("window_failed", step, context, trigger)',
    '+            if lb.get("single"):',
    '+                lb["left"] = True',
    '+                logger.warning("[B109] %s. A single run opens no next search: the next start of Steps 1 to 5 or 6 "',
    '+                               "takes this window up", trigger["why"])',
    '+                return False, decision',
    '             self._loopback_refuse_if_stopped()',
    '             from database_system import DistributedPRNGDatabase',
    '             ledger = DistributedPRNGDatabase().step1_search_ledger()',
    '@@ -4746,11 +4982,13 @@',
    '             used, count_file = loopbacks_used(self.config.log_file, ledger, self._step1_search_id)',
    '             if used >= limit:',
    '                 raise LoopbackError(f"{used} of {limit} loop-backs used")',
    '-            attempt = used + 1',
    '+            attempt = used + (trigger.get("trigger") != LOOPBACK_RANGE_USED_UP)',
    '             params = {k: v for k, v in (lb["params"] or {}).items()',
    '                       if k not in LOOPBACK_DROPPED_PARAMS}',
    '             if lb["policy"]["window_trials"] is not None:',
    '                 params["window_trials"] = lb["policy"]["window_trials"]',
    '+            else:  # as many as the search it replaces',
    '+                params["window_trials"] = ledger.get_search(self._step1_search_id).trials_per_chunk',
    '             open_kwargs = {}',
    '             if getattr(self.config, "step1_manifest_pin", False):',
    '                 open_kwargs = {"automatic": True, "window_trials": lb["policy"]["window_trials"]}',
    '@@ -4758,12 +4996,27 @@',
    '                 self, params, self._step1_search_id, trigger["seed_start"],',
    '                 f"B109 loop-back {attempt}/{limit}: {trigger[\'why\']}", **open_kwargs)',
    '         except Exception as e:',
    '+            if lb.get("single") and trigger is None:  # it goes on, as with the switch off; its proceed line ends the window',
    '+                lb["left"] = True',
    '+                logger.warning("[B109] Step %d: a single run, this window is not judged: %s: %s", step, type(e).__name__, e)',
    '+                return False, decision',
    '+            if (trigger or {}).get("trigger") == LOOPBACK_RANGE_USED_UP and not isinstance(e, LoopbackStopped):',
    '+                lb["refused"] = self._loopback_range_taken(lb)',
    '+                if lb["refused"]:',
    '+                    return True, decision',
    '+                del lb["refused"]',
    '+            busy = _loopback_db_busy(e)',
    '+            if busy:',
    '+                try:',
    '+                    self._loopback_refuse_if_stopped()',
    '+                except LoopbackStopped as stop:',
    '+                    e = stop',
    '             why = (f"{trigger[\'why\']}; no loop-back: {e}" if trigger else',
    '                    str(e) if results.get("unfinished_loopback") else',
    '                    f"B109: Step {step} own survivors could not be counted: "',
    '                    f"{type(e).__name__}: {e}")',
    '             stopped = isinstance(e, LoopbackStopped)',
    '-            if trigger is None:',
    '+            if trigger is None and not busy:',
    '                 self._log_window("window_failed", step, context, {"why": why})',
    '                 stop = self._loopback_stop()',
    '                 stopped, why = bool(stop), f"{why}; {stop}" if stop else why',
    '@@ -4780,6 +5033,9 @@',
    '                         recommended_action="escalate", parse_method="step1_loopback"), context,',
    '                         window_kept=True)',
    '                 self.current_step = 1',
    '+                return True, decision',
    '+            if busy:',
    '+                lb["refused"] = self._loopback_db_stayed_busy(why, lb["work"])',
    '                 return True, decision',
    '             if (trigger is None and decision.recommended_action == "escalate"',
    '                     and not results.get("unfinished_loopback")):',
    '@@ -4811,20 +5067,38 @@',
    '         self._log_decision(record)',
    '         logger.warning("[B109] LOOP-BACK %d/%d to Step 1: %s. Search %s -> %s", attempt, limit,',
    '                        trigger["why"], search["failed_search_id"], search["new_search_id"])',
    '-        if followup is not None:',
    '-            if not self._loopback_stop():',
    '-                self._report_ended_search(step, context.run_number, search["failed_search_id"],',
    '-                                          f"{trigger[\'why\']}. {omitted}", search["new_search_id"])',
    '-        else:',
    '-            notify_telegram(safe_text(lambda: build_step_message(',
    '-                "LOOP-BACK", step, trigger["why"],',
    '-                changed=(f"pins off; Step 1 search {search[\'failed_search_id\'][:16]} replaced by "',
    '-                         f"{search[\'new_search_id\'][:16]}"),',
    '-                next_action=f"new window search at Step 1 (loop-back {attempt} of {limit})")))',
    '+        message = f"{trigger[\'why\']}. loop-back {attempt} of {limit}."',
    '+        if omitted:',
    '+            message += f" {omitted}"',
    '+        self._report_ended_search(step, context.run_number, search["failed_search_id"], message,',
    '+                                  search["new_search_id"], pinned=followup is not None)',
    '         self.current_step = 1',
    '         return True, decision',
    ' ',
    '-    def _report_ended_search(self, step, run_number, search_id, message, successor_id=None):',
    '+    def _loopback_replay_notices(self, successor):',
    '+        if successor.opened_reason != LOOPBACK_OPEN_REASON:',
    '+            return',
    '+        from database_system import DistributedPRNGDatabase',
    '+        from utils.step1_search_ledger import EV_CLOSED, EV_OPENED',
    '+',
    '+        ledger = DistributedPRNGDatabase().step1_search_ledger()',
    '+        while successor and successor.opened_reason == LOOPBACK_OPEN_REASON and successor.repeat_of:',
    '+            predecessor = successor.repeat_of',
    '+            reason = next((event["reason"] for event in reversed(ledger.events(predecessor))',
    '+                           if event["event_type"] == EV_CLOSED), "")',
    '+            if not reason.startswith(("STEP1_SEARCH_ENDED: ", "B109 loop-back ")):',
    '+                reason = next((event["reason"] for event in ledger.events(successor.search_id)',
    '+                               if event["event_type"] == EV_OPENED), "")',
    '+            match = re.search(r"(?:^|[.:] )B109 loop-back (\\d+)/(\\d+): (.*)", reason)',
    '+            if match:',
    '+                attempt, limit, why = match.groups()',
    '+                why = why.split(" For a manual open,", 1)[0]',
    '+                self._report_ended_search(1, 1, predecessor, f"{why} (loop-back {attempt} of {limit})",',
    '+                                          successor.search_id,',
    '+                                          pinned=successor.opened_by_ref.startswith(LOCKED_LOOPBACK_REF))',
    '+            successor = ledger.get_search(predecessor)',
    '+',
    '+    def _report_ended_search(self, step, run_number, search_id, message, successor_id=None, *, pinned=True):',
    '         if os.path.lexists(self.config.log_file):',
    '             raw, _ = _loopback_hashed_read(self.config.log_file)',
    '             for line in raw.splitlines():',
    '@@ -4839,10 +5113,12 @@',
    '         next_action = "Open the next search before starting the run."',
    '         if successor_id is not None:',
    '             changed += f". Step 1 search {successor_id} began"',
    '-            next_action = "Run the successor at Step 1."',
    '-        print(message)',
    '+            next_action = "WATCHER goes on by itself from Step 1 when it can run."',
    '+        if pinned:',
    '+            print(message)',
    '         if notify_telegram(safe_text(lambda: build_step_message(',
    '-                "SEARCH ENDED", step, message, changed=changed, next_action=next_action))):',
    '+                "SEARCH ENDED" if pinned else "LOOP-BACK", step, message,',
    '+                changed=changed, next_action=next_action))):',
    '             self._log_decision({"step": step, "step_name": STEP_NAMES.get(step, "Unknown"),',
    '                                 "run_number": run_number, "action": "step1_search_ended",',
    '                                 "search_id": search_id, "reasoning": message})',
    '@@ -4943,15 +5219,25 @@',
    '         # such a run has survivors of its own to count. Invocation-local, as the pin bundle is.',
    '         # With the switch on every run, also one that starts later, writes its name on its log lines.',
    '         _lb_on = read_loopback_policy()',
    '+        _lb_single = bool(_lb_on) and _run_meant_as_single(start_step, end_step, getattr(self, "_test_run", False))',
    '+        if _lb_single:',
    '+            logger.info("[B109] Steps %d to %d%s: a single run, no next search is opened", start_step, end_step,',
    '+                        " in test mode" if getattr(self, "_test_run", False) else "")',
    '+        if _lb_on and TRAINING_HEALTH_CHECK_AVAILABLE and self._get_max_training_retries() != 0:',
    '+            logger.error("[B109] the loop-back stays OFF: training health retries are %r, not 0. A retry reruns "',
    '+                         "a Step 5 that was already recorded as a pass", self._get_max_training_retries())',
    '+            _lb_on = None',
    '         self._lb_writer = _lb_on and _loopback_process(os.getpid())',
    '         _lb_policy = _lb_on if start_step <= 1 <= end_step else None',
    '         _lb = _lb_policy and {"policy": _lb_policy, "params": params, "pins": _pin_bundle,',
    '                               "before_generation_id": None, "seed_start": None,',
    '                               "end_step": end_step, "model_before": None, "noted": None,',
    '-                              "take_over": _operator_take_over,',
    '+                              "evidence": [], "search_id": None, "window_seed": None,',
    '+                              "take_over": _operator_take_over, "single": _lb_single,',
    '                               "work": {"steps": [], "searches_replaced": []}}',
    '         _lb_lock = self._lb_writer and _loopback_run_start(self.config.log_file, self._lb_writer)',
    '         _lb_hand, _lb_refused = None, None  # the window this run took over; the answer of a refused start',
    '+        _lb_late = self._loopback_late_start() if _lb_on and start_step > 1 else None',
    '         if _lb_on and start_step > 1:',
    '             _lb_hand = self._loopback_continue(start_step, params, _lb_on, _operator_take_over)',
    '             if _lb_hand and _lb_hand.get("loopback_start_refused"):  # before any step',
    '@@ -4966,6 +5252,12 @@',
    '             progress = WatcherProgress()',
    '             progress.__enter__()',
    ' ',
    '+        policy_pin = bool(_lb_policy and _lb_policy.get("step1_manifest_pin"))',
    '+        if policy_pin:',
    '+            from miner import dataset_authority as authority',
    "+            authority.clear_frozen_dataset()  # a new run: the newest version now, not an earlier run's",
    '+            prior_pin = self.config.step1_manifest_pin',
    '+            self.config.step1_manifest_pin = True',
    '         try:',
    '             while self._pipeline_running and self.current_step <= end_step:',
    '                 # Safety check',
    '@@ -5014,24 +5306,17 @@',
    '                                       **_locked_followup_params(successor)}',
    '                             from database_system import DistributedPRNGDatabase',
    '                             ledger = DistributedPRNGDatabase().step1_search_ledger()',
    '-                            previous = ledger.get_search(successor.repeat_of)',
    '-                            if previous is not None:',
    '-                                previous_name = f"{previous.dataset_version_id}.json"',
    '-                                for key in _P05_DATASET_PARAM_KEYS:',
    '-                                    if key in params and Path(str(params[key])).name == previous_name:',
    '-                                        params[key] = authority.LEGACY_ALIAS_NAME',
    "+                            previous, earlier = successor, set()  # the versions back to the operator's own search",
    '+                            while previous is not None and previous.opened_reason == LOOPBACK_OPEN_REASON:',
    '+                                previous = ledger.get_search(previous.repeat_of)',
    '+                                earlier.add(previous and f"{previous.dataset_version_id}.json")',
    '+                            for key in _P05_DATASET_PARAM_KEYS:',
    '+                                if key in params and Path(str(params[key])).name in earlier:',
    '+                                    params[key] = authority.LEGACY_ALIAS_NAME',
    '                             _lb["params"], _lb["pins"], _pin_bundle = params, None, None',
    '-                            while successor.opened_by_ref.startswith(LOCKED_LOOPBACK_REF):',
    '-                                self._report_ended_search(',
    '-                                    step, run_number, successor.repeat_of,',
    '-                                    "WATCHER opened the successor on the newest release at opening.",',
    '-                                    successor.search_id)',
    '-                                if previous is None:',
    '-                                    break',
    '-                                successor = previous',
    '-                                previous = ledger.get_search(successor.repeat_of) if successor.repeat_of else None',
    ' ',
    '                 if _lb and step == 1:  # [B109] the generation this Step 1 will build on',
    '+                    _lb["step3_counted"] = False',
    '                     try:',
    '                         _lb_gen = read_current_generation()',
    '                         _lb["before_generation_id"] = _lb_gen and _lb_gen["sidecar"]["generation_id"]',
    '@@ -5041,6 +5326,8 @@',
    ' ',
    '                 if _lb and step == 5:  # [B109] a pass needs a model that this Step 5 wrote',
    '                     _lb["model_before"] = step5_model_hashes()',
    '+                if _lb_late and step == 5:',
    '+                    _lb_late["model_before"] = step5_model_hashes()',
    ' ',
    '                 # Run the step ([B109] or first settle the window an earlier stop or kill left)',
    '                 step_started = True',
    '@@ -5104,11 +5391,20 @@',
    '                 decision, context = self.evaluate_results(step, results, run_number)',
    ' ',
    '                 if _lb_hand and decision.recommended_action == "proceed":  # [B109] before its proceed line',
    '+                    if step == 3 and results.get("skipped"):',
    '+                        _lb_hand["step3_skipped"] = True',
    '                     _lb_hand = self._loopback_hand_check(step, _lb_hand, _lb_on)',
    '+',
    '+                if (_lb_late and step == 5 and not results.get("skipped")',
    '+                        and decision.recommended_action == "proceed"):  # [B109] before its proceed line',
    '+                    self._loopback_late_pass(step, results, decision, params, _lb_on, _lb_late)',
    ' ',
    '                 if _lb:  # [B109] a failing window: back to Step 1 with a new search and no pins',
    '                     _lb_looped, decision = self._try_loopback(step, results, decision, context, _lb)',
    '                     if _lb_looped:',
    '+                        if "refused" in _lb:',
    '+                            _lb_refused = _lb["refused"]',
    '+                            break',
    '                         if "ended_message" in _lb:',
    '                             outcome.update(failed_step=step, error=_lb["ended_message"])',
    '                             break',
    '@@ -5254,6 +5550,9 @@',
    '             raise',
    ' ',
    '         finally:',
    '+            if policy_pin:',
    "+                # an older search's version ends with its run",
    '+                _prepare_step1_dataset_freeze(self, None, None, step=2, run_ended=True)',
    '+                self.config.step1_manifest_pin = prior_pin',
    '             # Clean up progress display',
    '             if progress:',
    '                 progress.__exit__(None, None, None)',
    '@@ -5677,13 +5976,16 @@',
    '                 % (request_id, steps_to_run)',
    '             )',
    ' ',
    '+            self._test_run = True  # [B109] see _run_meant_as_single',
    '             try:',
    '                 from agents.watcher_dispatch import run_pending',
    ' ',
    '                 result = run_pending(self, steps_to_run, request)',
    '             except Exception:',
    '                 logger.exception("[WATCHER][APPROVAL] Pipeline raised for %s", request_id)',
    '                 result = {"success": False}',
    '+            finally:',
    '+                self._test_run = False',
    ' ',
    '             refused_after_work = isinstance(result, dict) and result.get("work_done")  # [B109]',
    '             if (isinstance(result, dict) and result.get("loopback_start_refused")  # [B109]',
]


def _b109_round_b_undo(watcher_source):
    """The WATCHER before round B; as it is when round B is not in it."""
    if "def _loopback_late_pass(" not in watcher_source:
        return watcher_source
    lines = watcher_source.split("\n")
    for old, new in reversed(_patch_hunks(B109_ROUND_B_HUNKS)):
        matches = [i for i in range(len(lines) - len(new) + 1) if lines[i:i + len(new)] == new]
        assert len(matches) == 1, ("B109 round B hunk not in live WATCHER as recorded", new)
        at, = matches
        lines[at:at + len(new)] = old
    return "\n".join(lines)


def _b109_round_a_undo(watcher_source):
    """The WATCHER before round A; as it is when round A is not in it."""
    watcher_source = _b109_round_b_undo(watcher_source)   # [B109 round B] on top of round A: out first
    if "def _loopback_run_start(" not in watcher_source:
        return watcher_source
    lines = watcher_source.split("\n")
    for old, new in reversed(_patch_hunks(B109_ROUND_A_HUNKS)):
        matches = [i for i in range(len(lines) - len(new) + 1) if lines[i:i + len(new)] == new]
        assert len(matches) == 1, ("B109 round A hunk not in live WATCHER as recorded", new)
        at, = matches
        lines[at:at + len(new)] = old
    return "\n".join(lines)



# B97 changed halt control and its operator text. Reverse those exact hunks
# before checking the historical B143/B144 and argv-builder pins.
B97_HUNKS = [
    '@@ -245,4 +245,5 @@ def info_texts_enabled(policies_path: str = "watcher_policies.json") -> bool:',
    ' ',
    ' from agents.safety import KillSwitch, check_safety, create_halt, clear_halt',
    '+from agents.safety.kill_switch import configured_halt, default_halt_path, probe_halt, RESTART_HOLD',
    ' from agents.pipeline import get_step_info',
    ' from agents.doctrine import validate_decision_against_doctrine',
    '@@ -479,5 +480,5 @@ class WatcherConfig:',
    ' ',
    '     # Safety',
    '-    halt_file: str = "/tmp/agent_halt"',
    '+    halt_file: str = field(default_factory=default_halt_path)',
    '     force_steps: set = None  # [S152] steps to bypass freshness check',
    '     # [ITEM6 lane A] progress path; the loop sets <workspace>/loop_runs/cluster_progress.json',
    '@@ -2265,8 +2266,12 @@ class WatcherAgent:',
    '             logger.error(f"   Warnings: {decision.warnings}")',
    ' ',
    '-        # Create halt file',
    '-        self.kill_switch.create_halt_file(',
    '-            f"Escalated at step {step}: {decision.reasoning[:100]}"',
    '-        )',
    '+        reason = f"Escalated at step {step}: {decision.reasoning[:100]}"',
    '+        shared_halt = configured_halt()',
    '+        if shared_halt:',
    '+            written, halt_status = self._write_shared_halt(reason)',
    '+        else:',
    '+            # Create halt file',
    '+            self.kill_switch.create_halt_file(reason)',
    '+            written, halt_status = True, "pipeline HALTED (halt file written)"',
    ' ',
    '         # Notify human',
    '@@ -2287,12 +2292,19 @@ class WatcherAgent:',
    '             changed=("no setting changed by WATCHER on a halt; retries used for this step: "',
    '                      f"{self.retry_counts.get(step, 0)}"),',
    '-            next_action=("pipeline HALTED (halt file written). Human review required; to resume after "',
    '-                         f"review: watcher_agent.py --clear-halt --run-pipeline --start-step {step}"),',
    '+            next_action=(',
    '+                f"{halt_status}. After review, log the clear and run "',
    '+                "python3 -m agents.watcher_agent --clear-halt alone. "',
    '+                f"Then, in a separate command: --run-pipeline --start-step {step}."',
    '+                if shared_halt else',
    '+                "pipeline HALTED (halt file written). Human review required; to resume after "',
    '+                f"review: watcher_agent.py --clear-halt --run-pipeline --start-step {step}"',
    '+            ),',
    '             extra=_extra)))',
    ' ',
    '         if self._lb_writer:  # [B109] only now was a person told: this line settles the window',
    '             self._log_decision({',
    '-                "step": step, "step_name": STEP_NAMES.get(step, "Unknown"), "action": "halt_written",',
    '+                "step": step, "step_name": STEP_NAMES.get(step, "Unknown"), "action": "halt_written" if written else "halt_write_failed",',
    '                 "reasoning": decision.reasoning, "halt_file": self.kill_switch.halt_file_path,',
    '+                **({"halt_status": halt_status} if shared_halt else {}),',
    '                 "window_kept": window_kept or "STEP1_SEARCH_LOOKUP_FAILED" in decision.reasoning})',
    ' ',
    '@@ -2342,5 +2354,9 @@ class WatcherAgent:',
    '         print("-" * 60)',
    '         print("To resume after review:")',
    '-        print(f"  python3 watcher_agent.py --clear-halt --run-pipeline --start-step {step}")',
    '+        if configured_halt():',
    '+            print("  Log the clear in logs/e2e_session/, then run python3 -m agents.watcher_agent --clear-halt alone.")',
    '+            print(f"  Then run: python3 -m agents.watcher_agent --run-pipeline --start-step {step}")',
    '+        else:',
    '+            print(f"  python3 watcher_agent.py --clear-halt --run-pipeline --start-step {step}")',
    '         print("=" * 60 + "\\n")',
    ' ',
    '@@ -3906,4 +3922,9 @@ class WatcherAgent:',
    '         if not self._pipeline_running:',
    '             return "stopped by a shutdown request"',
    '+        if configured_halt():',
    '+            halt = probe_halt(self.kill_switch.halt_file_path)',
    '+            if halt.blocked:',
    '+                logger.warning("[B109] %s", halt.message)',
    '+                return "stopped by the halt file" if halt.present else LOOPBACK_SAFETY_STOP',
    '         if os.path.exists(self.kill_switch.halt_file_path):',
    '             return "stopped by the halt file"',
    '@@ -4044,4 +4065,22 @@ class WatcherAgent:',
    '         return {"success": False, "error": f"start refused: {why}", "loopback_start_refused": True}',
    ' ',
    '+    def _safety_ok(self):',
    '+        if configured_halt():',
    '+            path = self.kill_switch.halt_file_path',
    '+            if path != default_halt_path():',
    '+                return KillSwitch(halt_file_path=path).check_all()',
    '+        return check_safety()',
    '+',
    '+    def _write_shared_halt(self, reason):',
    '+        path = self.kill_switch.halt_file_path',
    '+        try:',
    '+            self.kill_switch.create_halt_file(reason)',
    '+        except (OSError, ValueError) as exc:',
    '+            status = probe_halt(path)',
    '+            visible = "halt flag visible; durability unconfirmed" if status.present else "halt flag not confirmed"',
    '+            logger.error("WATCHER stopped at %s: %s (%s)", path, exc, visible)',
    '+            return False, f"WATCHER stopped at {path}: {visible} ({exc}). {RESTART_HOLD}"',
    '+        return True, f"WATCHER stopped; durable halt confirmed at {path}"',
    '+',
    '     def _loopback_log_unwritable(self, step, err):',
    '         """A file WATCHER needs (the decision log, the history) cannot be written, or another system',
    '@@ -4053,16 +4092,22 @@ class WatcherAgent:',
    '         why = f"{what}: {type(err).__name__}: {err}"',
    '         logger.error("[B109] %s", why)',
    '-        halt = self.kill_switch.halt_file_path',
    '-        try:',
    "-            if not os.path.exists(halt):  # a person's halt file keeps its text",
    '-                self.kill_switch.create_halt_file(f"Stopped at step {step}: {why[:200]}")',
    '-        except OSError as e:',
    '-            logger.error("[B109] the halt file was not written completely either: %s", e)',
    '-        there = "pipeline HALTED (halt file written)" if os.path.exists(halt) else "NO halt file could be written"',
    '+        shared_halt = configured_halt()',
    '+        if shared_halt:',
    '+            _, there = self._write_shared_halt(f"Stopped at step {step}: {why[:200]}")',
    '+        else:',
    '+            halt = self.kill_switch.halt_file_path',
    '+            try:',
    "+                if not os.path.exists(halt):  # a person's halt file keeps its text",
    '+                    self.kill_switch.create_halt_file(f"Stopped at step {step}: {why[:200]}")',
    '+            except OSError as e:',
    '+                logger.error("[B109] the halt file was not written completely either: %s", e)',
    '+            there = "pipeline HALTED (halt file written)" if os.path.exists(halt) else "NO halt file could be written"',
    '         notify_telegram(safe_text(lambda: build_step_message(',
    '             "CRITICAL][ACTION REQUIRED", step, why,',
    '             changed="nothing more: what the run did before this stays as it is",',
    '             next_action=(f"{there}. Find the cause{\' (a full disk?)\' if files else \'\'}, then: "',
    '-                         "watcher_agent.py --clear-halt --run-pipeline; a window that was not judged is then taken up"))))',
    '+                         + ("log the clear and run python3 -m agents.watcher_agent --clear-halt alone. "',
    '+                            "Run --run-pipeline separately to take up an unjudged window" if shared_halt else',
    '+                            "watcher_agent.py --clear-halt --run-pipeline; a window that was not judged is then taken up")))))',
    ' ',
    '     def _loopback_resume(self, lb) -> Optional[Dict[str, Any]]:',
    '@@ -4135,6 +4180,8 @@ class WatcherAgent:',
    '                                                     "that names no writer (switch off)"})',
    '                     return None',
    '-                why = ("Step 1 kept enough own survivors, the later steps have no recorded result. To "',
    '-                       "judge it: --clear-halt --run-pipeline --start-step 2")',
    '+                why = ("Step 1 kept enough own survivors, the later steps have no recorded result. To judge it: "',
    '+                       + ("log the clear, run python3 -m agents.watcher_agent --clear-halt alone, "',
    '+                          "then run --run-pipeline --start-step 2 separately" if configured_halt() else',
    '+                          "--clear-halt --run-pipeline --start-step 2"))',
    '             except Exception as e:',
    '                 why = f"its own survivors could not be counted: {type(e).__name__}: {e}"',
    '@@ -4330,17 +4377,21 @@ class WatcherAgent:',
    '         ',
    '         # Check for halt file BEFORE starting',
    '-        if not check_safety():',
    '-            halt_file = "/tmp/agent_halt"',
    '-            print("\\n" + "="*60)',
    '-            print(f"⛔ PIPELINE HALTED - Cannot start")',
    '-            print("="*60)',
    '-            try:',
    '-                with open(halt_file) as f:',
    '-                    reason = f.read().strip()',
    '-                print(f"Reason: {reason}")',
    '-            except:',
    '-                print("Reason: Unknown (halt file exists)")',
    '-            print(f"\\nTo resume: python3 -m agents.watcher_agent --clear-halt")',
    '-            print("="*60 + "\\n")',
    '+        if not self._safety_ok():',
    '+            if configured_halt():',
    '+                print(f"\\nPIPELINE HALTED - Cannot start\\n{probe_halt(self.kill_switch.halt_file_path).message}")',
    '+                print("For a halt flag, log the clear and run python3 -m agents.watcher_agent --clear-halt alone.")',
    '+            else:',
    '+                halt_file = default_halt_path()',
    '+                print("\\n" + "="*60)',
    '+                print(f"⛔ PIPELINE HALTED - Cannot start")',
    '+                print("="*60)',
    '+                try:',
    '+                    with open(halt_file) as f:',
    '+                        reason = f.read().strip()',
    '+                    print(f"Reason: {reason}")',
    '+                except:',
    '+                    print("Reason: Unknown (halt file exists)")',
    '+                print(f"\\nTo resume: python3 -m agents.watcher_agent --clear-halt")',
    '+                print("="*60 + "\\n")',
    '             return {"success": False, "error": "Pipeline blocked by safety halt",',
    '                     "blocked_by": "safety_halt", "safety_start_blocked": True}',
    '@@ -4374,5 +4425,5 @@ class WatcherAgent:',
    '             while self._pipeline_running and self.current_step <= end_step:',
    '                 # Safety check',
    '-                if not check_safety():',
    '+                if not self._safety_ok():',
    '                     logger.error("Safety halt detected - stopping pipeline")',
    '                     outcome["blocked_by"] = "safety_halt"',
    '@@ -4854,5 +4905,5 @@ class WatcherAgent:',
    '         while self.running:',
    '             # Safety check',
    '-            if not check_safety():',
    '+            if not self._safety_ok():',
    '                 logger.warning("Safety halt detected — pausing daemon")',
    '                 self._daemon_state = "HALTED"',
    '@@ -5181,5 +5232,5 @@ def _pipeline_failure_exit_code(outcome):',
    ' ',
    ' ',
    '-def main():',
    '+def main(*, legacy_clear=False):',
    '     parser = argparse.ArgumentParser(',
    '         description="Watcher Agent v2.0.0 - Autonomous pipeline daemon with grammar-constrained LLM"',
    '@@ -5344,12 +5395,30 @@ def main():',
    ' ',
    '     # Handle halt commands',
    '-    if args.clear_halt:',
    '-        clear_halt()',
    '-        print("Halt file cleared")',
    '-',
    '-    if args.halt:',
    '-        create_halt(args.halt)',
    '-        print(f"Halt file created: {args.halt}")',
    '+    if configured_halt() and (args.clear_halt or args.halt is not None):',
    '+        if args.clear_halt and sys.argv[1:] != ["--clear-halt"]:',
    '+            parser.error("--clear-halt must be used alone after the lead logs the clear")',
    '+        try:',
    '+            if args.clear_halt:',
    '+                if legacy_clear:',
    '+                    clear_halt()',
    '+                else:',
    '+                    clear_halt(halt_file_path=config.halt_file)',
    '+            else:',
    '+                create_halt(args.halt, halt_file_path=config.halt_file)',
    '+        except (OSError, ValueError) as exc:',
    '+            print(f"Halt operation failed: {exc}. {RESTART_HOLD}", file=sys.stderr)',
    '+            sys.exit(1)',
    '         return',
    '+    try:',
    '+        if args.clear_halt:',
    '+            clear_halt()',
    '+            print("Halt file cleared")',
    '+        if args.halt:',
    '+            create_halt(args.halt)',
    '+            print(f"Halt file created: {args.halt}. A reboot can clear this legacy halt.")',
    '+            return',
    '+    except (OSError, ValueError) as exc:',
    '+        print(f"Halt operation failed: {exc}. {RESTART_HOLD}", file=sys.stderr)',
    '+        sys.exit(1)',
    ' ',
    '     # Create watcher',
    '@@ -5371,5 +5440,7 @@ def main():',
    '     if args.status:',
    '         print("\\n=== Watcher Agent Status (v2.0.0) ===")',
    '-        print(f"Safety: {\'SAFE\' if check_safety() else \'HALTED\'}")',
    '+        safe = watcher._safety_ok()',
    '+        detail = f" ({probe_halt(watcher.kill_switch.halt_file_path).message})" if configured_halt() else ""',
    '+        print(f"Safety: {\'SAFE\' if safe else \'HALTED\'}{detail}")',
    ' ',
    '         # Daemon status from PID file',
    '@@ -5664,4 +5735,5 @@ bind_to_watcher(WatcherAgent)',
    ' ',
    ' if __name__ == "__main__":',
    '-    main()',
    '+    # Historical direct-file sweep commands clear only the legacy flag.',
    '+    main(legacy_clear=__spec__ is None)',
    ' ',
    ' ',
]


def _b97_undo(source):
    if "def _write_shared_halt(" not in source:
        return source
    lines = source.split("\n")
    for old, new in reversed(_patch_hunks(B97_HUNKS)):
        matches = [i for i in range(len(lines) - len(new) + 1) if lines[i:i + len(new)] == new]
        assert len(matches) == 1, ("B97 hunk differs from the registered edit", new)
        at, = matches
        lines[at:at + len(new)] = old
    return "\n".join(lines)


# Exact WATCHER request-route hunks from item 59.
LG59_HUNKS = [
    '@@ -5050,11 +5050,10 @@ class WatcherAgent:',
    '                 % (request_id, steps_to_run)',
    '             )',
    ' ',
    '-            # Dispatch via existing run_pipeline()',
    '-            start_step = min(steps_to_run)',
    '-            end_step = max(steps_to_run)',
    '             try:',
    '-                result = self.run_pipeline(start_step, end_step)',
    '+                from agents.watcher_dispatch import run_pending',
    '+',
    '+                result = run_pending(self, steps_to_run, request)',
    '             except Exception:',
    '                 logger.exception("[WATCHER][APPROVAL] Pipeline raised for %s", request_id)',
    '                 result = {"success": False}',
    '@@ -5067,7 +5066,8 @@ class WatcherAgent:',
    '                     "pending. Once the block named in the text before this one is lifted: "',
    '                     "watcher_agent.py --approve")',
    '                 return True',
    '-            if isinstance(result, dict) and result.get("safety_start_blocked"):',
    '+            if isinstance(result, dict) and (result.get("safety_start_blocked")',
    '+                                             or result.get("retrain_approval_refused")):',
    '                 self._approval_stays_pending(request, approval_path)',
    '                 return True',
    ' ',
    '@@ -5299,6 +5299,8 @@ def main():',
    '     parser.add_argument("--dispatch-learning-loop", type=str, nargs="?",',
    '                         const="steps_3_5_6", metavar="SCOPE",',
    '                         help="Dispatch learning loop (default: steps_3_5_6)")',
    '+    parser.add_argument("--retrain-request", metavar="JSON_FILE",',
    '+                        help="Already version-bound request for --dispatch-learning-loop")',
    '     parser.add_argument("--process-requests", action="store_true",',
    '                         help="Process pending watcher_requests/*.json")',
    '     parser.add_argument("--dry-run", action="store_true",',
    '@@ -5341,6 +5343,18 @@ def main():',
    '     parser.add_argument("--applied-record-dir", type=str, default="logs/watcher_applied", help="[N1] directory of the applied-values record (used only with --applied-record on)")',
    '     parser.add_argument("--applied-record-lock-timeout-s", type=float, default=5.0, help="[N1] seconds to wait for the record lock; on timeout that write is skipped and reported, the step is not changed")',
    '     args = parser.parse_args()',
    '+    if args.retrain_request is not None:',
    '+        from agents.watcher_dispatch import retrain_option_error',
    '+',
    '+        reason = retrain_option_error(args.retrain_request, args.dispatch_learning_loop, args.dry_run)',
    '+        if (args.status or args.stop or args.explain is not None or args.approve or args.evaluate',
    '+                or args.run_pipeline or args.daemon or args.dispatch_selfplay or args.process_requests',
    '+                or args.step1_search_open or args.step1_search_close or args.step1_search_status',
    '+                or args.halt or args.clear_halt or _watcher_loop.loop_mode_requested(args)):',
    '+            reason = "cannot be combined with another command"',
    '+        if reason:',
    '+            print(f"ERROR: --retrain-request {reason}", flush=True)',
    '+            sys.exit(2)',
    ' ',
    '     # [R-2 WATCHER SAFETY 2026-11-11] --dry-run must never launch. Only the',
    '     # three dispatch modes honour it; these three modes start real work and',
    '@@ -5579,9 +5593,10 @@ def main():',
    '         print(f"Dispatching pipeline: step {min(steps)} → {max(steps)}")',
    '         print()',
    ' ',
    '-        # Dispatch',
    '         try:',
    '-            result = watcher.run_pipeline(min(steps), max(steps))',
    '+            from agents.watcher_dispatch import run_pending',
    '+',
    '+            result = run_pending(watcher, steps, request)',
    '         except Exception:',
    '             logger.exception("[WATCHER][APPROVAL] Pipeline raised for %s", request_id)',
    '             result = {"success": False}',
    '@@ -5589,6 +5604,9 @@ def main():',
    '             print(f"NOT RUN: {result[\'error\']}\\nThe request stays pending.")',
    '             sys.exit(3)',
    ' ',
    '+        if isinstance(result, dict) and result.get("retrain_approval_refused"):',
    '+            print(f"ERROR: {result[\'error\']}")',
    '+            sys.exit(2)',
    '         if isinstance(result, dict) and result.get("safety_start_blocked"):',
    '             print(f"NOT RUN: {result[\'error\']}\\nThe request stays pending.")',
    '             sys.exit(APPROVAL_HALT_EXIT_CODE)',
    '@@ -5676,8 +5694,10 @@ def main():',
    '         sys.exit(0 if ok else 1)',
    '     elif hasattr(args, "dispatch_learning_loop") and args.dispatch_learning_loop:',
    '         dry = getattr(args, "dry_run", False)',
    '-        ok = watcher.dispatch_learning_loop(',
    '-            scope=args.dispatch_learning_loop, dry_run=dry)',
    '+        from agents.watcher_dispatch import dispatch_learning_entry',
    '+',
    '+        ok = dispatch_learning_entry(',
    '+            watcher, args.dispatch_learning_loop, dry, args.retrain_request, parser)',
    '         sys.exit(0 if ok else 1)',
    '     elif hasattr(args, "process_requests") and args.process_requests:',
    '         dry = getattr(args, "dry_run", False)',
]


def _lg59_undo(watcher_source):
    if 'parser.add_argument("--retrain-request"' not in watcher_source:
        return watcher_source
    lines = watcher_source.split("\n")
    for old, new in reversed(_patch_hunks(LG59_HUNKS)):
        matches = [i for i in range(len(lines) - len(new) + 1) if lines[i:i + len(new)] == new]
        assert len(matches) == 1, ("item 59 hunk not in live WATCHER as recorded", new)
        at, = matches
        lines[at:at + len(new)] = old
    return "\n".join(lines)


def _b143_b144_undo(watcher_source):
    lines = _b97_undo(watcher_source).split("\n")
    for old, new in reversed(_patch_hunks(B143_B144_HUNKS)):
        matches = [i for i in range(len(lines) - len(new) + 1) if lines[i:i + len(new)] == new]
        assert len(matches) == 1, ("B143/B144 hunk not in live WATCHER as recorded", new)
        at, = matches
        lines[at:at + len(new)] = old
    return "\n".join(lines)



# Item 54 input-check handoff. Reverse its exact hunks before prior landings.
LP54_HUNKS = [
    '@@ -86,5 +86,5 @@ except ImportError:',
    ' # Preflight Check Integration (Team Beta Item A)',
    ' try:',
    '-    from preflight_check import PreflightChecker',
    '+    from preflight_check import PreflightChecker, named_step_inputs',
    '     PREFLIGHT_AVAILABLE = True',
    ' except ImportError:',
    '@@ -2460,5 +2460,5 @@ class WatcherAgent:',
    '         return s',
    ' ',
    '-    def _run_preflight_check(self, step: int) -> Tuple[bool, str]:',
    '+    def _run_preflight_check(self, step: int, params: Optional[Dict] = None) -> Tuple[bool, str]:',
    '         """',
    '         Run preflight checks before executing a step.',
    '@@ -2473,5 +2473,6 @@ class WatcherAgent:',
    '         try:',
    '             checker = PreflightChecker()',
    '-            result = checker.check_all(step)',
    '+            result = (checker.check_all(step, params=params) if step != 1 and params',
    '+                      else checker.check_all(step))',
    ' ',
    '             # DISPLAY FIX: Print preflight results visibly BEFORE Rich display',
    '@@ -2589,6 +2590,43 @@ class WatcherAgent:',
    '             return _xset_result                    # blocked — fleet unestablished',
    ' ',
    '+        # Try to load default params from manifest',
    '+        default_params = {}',
    '+        manifest_data = {}',
    '+        manifest_log = []',
    '+        manifest_name = STEP_MANIFESTS.get(step)',
    '+        if manifest_name:',
    '+            manifest_path = os.path.join(self.config.manifests_dir, manifest_name)',
    '+            if os.path.exists(manifest_path):',
    '+                try:',
    '+                    with open(manifest_path) as f:',
    '+                        manifest_data = json.load(f)',
    '+                    default_params = manifest_data.get("default_params", {})',
    '+                    manifest_log.append((logging.DEBUG, f"Loaded default params: {list(default_params.keys())}"))',
    '+                except Exception as e:',
    '+                    manifest_log.append((logging.WARNING, f"Could not load manifest defaults: {e}"))',
    '+',
    '+        # Merge declared values for preflight. A malformed default mapping reaches',
    '+        # the same preflight and manifest error as the ordinary step path.',
    '+        valid_defaults = isinstance(default_params, dict)',
    '+        final_params = default_params.copy() if valid_defaults else {}',
    '+        if params and valid_defaults:',
    "+            # Only merge params that this step's manifest declares (Team Beta: step-scoped filtering)",
    '+            allowed_params = set(default_params.keys())',
    '+            for key, value in params.items():',
    '+                if key in allowed_params:',
    '+                    final_params[key] = value',
    '+                else:',
    '+                    manifest_log.append((logging.DEBUG, f"Skipping param \'{key}\' - not declared in step {step} manifest"))',
    '+',
    '+        preflight_params = final_params',
    '+        if step == 5 and _os_module.path.basename(str(final_params.get("lottery_data"))) == "daily3.json":',
    '+            # Dataset authority handles this alias at its usual point after freshness.',
    '+            preflight_params = {**final_params, "lottery_data": None}',
    '+',
    '         # PREFLIGHT CHECK (Team Beta Item A)',
    '-        preflight_passed, preflight_msg = self._run_preflight_check(step)',
    '+        if PREFLIGHT_AVAILABLE and named_step_inputs(step, preflight_params):',
    '+            preflight_passed, preflight_msg = self._run_preflight_check(step, preflight_params)',
    '+        else:',
    '+            preflight_passed, preflight_msg = self._run_preflight_check(step)',
    '         if not preflight_passed:',
    '             failure_type = classify_preflight_failure(preflight_msg)',
    '@@ -2625,29 +2663,9 @@ class WatcherAgent:',
    '                         "blocked_by": "freshness_hard_failure"}',
    ' ',
    '-        # Try to load default params from manifest',
    '-        default_params = {}',
    '-        manifest_data = {}',
    '-        manifest_name = STEP_MANIFESTS.get(step)',
    '-        if manifest_name:',
    '-            manifest_path = os.path.join(self.config.manifests_dir, manifest_name)',
    '-            if os.path.exists(manifest_path):',
    '-                try:',
    '-                    with open(manifest_path) as f:',
    '-                        manifest_data = json.load(f)',
    '-                    default_params = manifest_data.get("default_params", {})',
    '-                    logger.debug(f"Loaded default params: {list(default_params.keys())}")',
    '-                except Exception as e:',
    '-                    logger.warning(f"Could not load manifest defaults: {e}")',
    '-',
    '-        # Merge params: user params override defaults (STEP-SCOPED)',
    '-        final_params = {**default_params}',
    '-        if params:',
    "-            # Only merge params that this step's manifest declares (Team Beta: step-scoped filtering)",
    '-            allowed_params = set(default_params.keys())',
    '-            for key, value in params.items():',
    '-                if key in allowed_params:',
    '-                    final_params[key] = value',
    '-                else:',
    '-                    logger.debug(f"Skipping param \'{key}\' - not declared in step {step} manifest")',
    '+        # Keep manifest messages in their original position relative to preflight.',
    '+        for level, message in manifest_log:',
    '+            logger.log(level, message)',
    '+        if not valid_defaults:',
    '+            raise TypeError(f"\'{type(default_params).__name__}\' object is not a mapping")',
    ' ',
    '         # FRESHNESS CHECK (Phase 1 Patch v1.1.2)',
    '@@ -3877,10 +3895,13 @@ class WatcherAgent:',
    '             logger.warning("[s42a O-6] Step %d: TFM_RIG_PROFILE=%r in WATCHER\'s environment "',
    '                            "replaced by the frozen set\'s profile %r", step, prev, xs.rig_profile)',
    '         env["TFM_RIG_PROFILE"] = xs.rig_profile',
    '+        env.pop("TFM_EXECUTION_SET_NODES", None)',
    '         env.pop("TFM_RIG_SET_ID", None)  # [s45f H1] never pass on a stale inherited id',
    '         try:',
    '             from step23_endpoints import handdown_set_id',
    '             env["TFM_RIG_SET_ID"] = handdown_set_id(xs)',
    '+            if xs.partial:',
    '+                env["TFM_EXECUTION_SET_NODES"] = ",".join(xs.node_ids())',
    '         except Exception as e:  # the child cannot resolve without step23_endpoints either',
    '             logger.error("[s45f H1] Step %d: set id not handed down (%s: %s); the child "',
    '                          "checks the profile name only", step, type(e).__name__, e)',
    '@@ -5424,4 +5442,26 @@ def main(*, legacy_clear=False):',
    '     )',
    ' ',
    '+    if args.approve_loop or args.reject_loop:',
    '+        marker, _ = _watcher_loop.read_json(Path.cwd() / _watcher_loop.MARKER_NAME)',
    '+        if isinstance(marker, dict) and "practice" in marker:',
    '+            try:',
    '+                ws = _watcher_loop.load_workspace()',
    '+                if (Path(REPO_ROOT).resolve() != Path(ws.root)',
    '+                        or Path(_watcher_loop.__file__).resolve().parent.parent != Path(ws.root)):',
    '+                    raise _watcher_loop.LoopRefusal(',
    '+                        "PRACTICE_WORKSPACE_PROGRAM", f"use the WATCHER program inside {ws.root}")',
    '+                _watcher_loop.configure_practice_watcher(config, ws.root)',
    '+                _watcher_loop.require_practice_running(ws.root)',
    '+                from scripts.practice import run_practice_loop',
    '+                try:',
    '+                    run_practice_loop.receivers(Path(ws.root))',
    '+                except (ValueError, KeyError, TypeError, OSError) as exc:',
    '+                    raise _watcher_loop.LoopRefusal("PRACTICE_WORKSPACE", str(exc)) from exc',
    '+            except _watcher_loop.LoopRefusal as exc:',
    '+                print(f"[LOOP] REFUSED {exc.code}: {exc.detail}", flush=True)',
    '+                sys.exit(2)',
    '+            sys.exit(_watcher_loop.main_entry(WatcherAgent(config), args))',
    '+',
    '     # Handle halt commands',
    '     if configured_halt() and (args.clear_halt or args.halt is not None):',
]


def _lp54_undo(watcher_source):
    lines = watcher_source.split('\n')
    for old, new in reversed(_patch_hunks(LP54_HUNKS)):
        matches = [i for i in range(len(lines) - len(new) + 1) if lines[i:i + len(new)] == new]
        assert len(matches) == 1, ('LP54 hunk not in live WATCHER as recorded', new)
        at, = matches
        lines[at:at + len(new)] = old
    return '\n'.join(lines)

def test_argv_builders_unchanged(W, W_base, tmp_path):
    """Audit live argv builder source and allow only the recorded WATCHER edits."""
    watcher_source = (CODE_ROOT / "agents" / "watcher_agent.py").read_text()
    if "PRACTICE_WORKSPACE_PROGRAM" in watcher_source:  # [item 54] not in the scratch copy that test_why_report_auto makes
        watcher_source = _lp54_undo(watcher_source)
    watcher_source = _b175_undo(_b109_round_b_undo(watcher_source))   # [M1 items 43 and 35] on top of round A
    watcher_source = _b109_round_a_undo(watcher_source)   # [B109 round A] on top of the others: out first
    lines = watcher_source.splitlines(keepends=True)
    if B119_RUN_STEP_LINES[0] in lines:
        assert lines.count(B119_RUN_STEP_LINES[0]) == 1
        i = lines.index(B119_RUN_STEP_LINES[0])
        j = i + len(B119_RUN_STEP_LINES)
        assert lines[i:j] == B119_RUN_STEP_LINES
        # G1 move (owner 2026-12-22 2:40 PM): watcher_agent.py lines 2637–2666 moved to 2681–2710.
        assert lines[i - 4] == (
            '            logger.info(f"Step {step}: {freshness_msg} - will execute")\n'
        )
        assert lines[j] == (
            "        # [W3 2026-11-27] one run id per Step 5 dispatch, made here (after any freshness skip) when the manifest\n"
        )
        # B119 sits inside the B143/B144 patch context. Undo it first.
        watcher_source = "".join(lines[:i] + lines[j:])
    watcher_source = _lg59_undo(watcher_source)
    if "def check_step3_history_freshness(" in watcher_source:
        watcher_source = _b143_b144_undo(watcher_source)

    w3_plus, w3_minus = _w3_patch_lines()
    methods_source = _b35_undo(watcher_source)   # [B35 B8/P1] its lines out first; the diff below still sees them
    for name in ("run_step", "_build_retry_params", "_get_max_training_retries"):
        new = inspect.getsource(getattr(W.WatcherAgent, name)).splitlines(keepends=True)
        base = inspect.getsource(getattr(W_base.WatcherAgent, name)).splitlines(keepends=True)
        if name == "run_step":
            new = _watcher_method(name, methods_source)
        if any(S109B_MARK in l or "[R1-5(c)" in l or "[R1-7" in l for l in new):
            new = _s109b_method(name, methods_source)   # [s109b 2026-12-05] its lines undone; the other undos follow
        if name == "run_step" and any("[W3 2026-11-27]" in l for l in new):
            # [W3 2026-11-27, owner decisions 1-2] the W3 owner patch makes the Step 5 run id in run_step and
            # stamps it on every returned result; those lines are its own (+ lines out of new, - lines out of base),
            # every other line as base
            i = next(k for k, l in enumerate(new) if "[W3 2026-11-27] one run id per Step 5 dispatch" in l)
            j = next(k for k, l in enumerate(new) if k > i and l.strip() == "return res")
            new = new[:i] + new[j + 2:]          # the W3 block and the blank line after it
            new = [l.replace("_step1_stamp_pin_provenance(_w3_stamp(results)", "_step1_stamp_pin_provenance(results")
                    .replace("_step1_stamp_pin_provenance(_w3_stamp({", "_step1_stamp_pin_provenance({")
                    .replace("}), _step1_pin, cmd)", "}, _step1_pin, cmd)") for l in new]
        if name == "run_step" and W2_RUN_STEP_LINE in new:
            # [W2 2026-11-27, lead decision 4(a)(i)] the ONE allowed difference: the owner patch keeps Step 5's
            # output dir on self, the line just before EXEC CMD; every other line (argv builder, EXEC CMD) as base
            assert new.count(W2_RUN_STEP_LINE) == 1, name
            new.remove(W2_RUN_STEP_LINE)
        if name == "run_step" and S0_MARK in new:
            # [Step 0 repair 2026-11-28] its three run_step blocks, word for word, back to base text
            new = _s0_run_step_undo(new)
        if name == "run_step" and ITEM6_A_MARK in new:
            # [ITEM6 sync 2026-11-30] item 6 lanes A and N, back to base text (see ITEM6_A_RUN_STEP_BLOCKS)
            new = _item6_run_step_undo(new)
        elif any("[N1" in l for l in new):
            new = [l for l in new if "[N1" not in l]   # [N1 item 6 lane N] its lines change no base line
        assert new == base, name
    if CODE_ROOT == WORKTREE:
        historical = tmp_path / "historical_watcher.py"
        historical.write_bytes(subprocess.check_output(
            ["git", "-C", str(WORKTREE), "show", f"{BASE_REV}:agents/watcher_agent.py"]))
        live = tmp_path / "live_watcher.py"
        live.write_text(watcher_source)
        diff = subprocess.run(
            ["git", "diff", "--no-index", "--no-color", "-U0", str(historical), str(live)],
            capture_output=True, text=True)
        assert diff.returncode in (0, 1), diff.stderr
        added = [l for l in diff.stdout.splitlines() if l.startswith("+") and not l.startswith("+++")]
        # [W2 2026-11-27] the owner patch (docs/drafts/unit_w/W2_OWNER_LAND.patch) adds its own lines at the end
        # of run_pipeline; the tree is right with it applied in full or not at all, and the 9 stay as they were
        w2p = WORKTREE / "docs" / "drafts" / "unit_w" / "W2_OWNER_LAND.patch"
        w2, sec = [], None
        for l in (w2p.read_text().splitlines() if w2p.is_file() else []):
            if l.startswith("diff --git "):
                sec = l.split(" b/")[-1]
            elif sec == "agents/watcher_agent.py" and l.startswith("+") and not l.startswith("+++"):
                w2.append(l)
        n1_plus = [l for l in added if "[N1" in l]   # [N1 item 6 lane N 2026-11-30] the record's own lines
        rest = [l for l in added if "[N1" not in l]
        a6_on = ("+" + ITEM6_A_MARK.rstrip("\n")) in added   # [ITEM6 sync] lane A's lines, all of them
        a6_plus = _item6_a_patch_plus() if a6_on else []
        for l in a6_plus:
            assert l in rest, ("item 6 lane A line not added as recorded", l)
            rest.remove(l)
        for l in w2:
            if l in rest:
                rest.remove(l)
        w3_on = any("[W3 2026-11-27]" in l for l in added)
        for l in (w3_plus if w3_on else []):   # [W3 2026-11-27] the W3 owner patch's own lines, when installed
            if l in rest:
                rest.remove(l)
        s0_on = ("+" + S0_MARK.rstrip("\n")) in added   # [Step 0 repair 2026-11-28] its own lines, all of them
        s0_plus = _s0_added_lines(watcher_source) if s0_on else []
        for l in s0_plus:
            assert l in rest, ("Step 0 repair line not added as recorded", l)
            rest.remove(l)
        wv2_on = ("+" + WATCHER_V2_MARK) in added   # [WATCHER V2 2026-12-02] its own lines, all of them
        for l in (WATCHER_V2_PLUS if wv2_on else []):
            assert l in rest, ("WATCHER V2 hand-down line not added as recorded", l)
            rest.remove(l)
        s109b_n = 0   # [s109b 2026-12-05] its own '+' lines, when installed
        if any(S109B_MARK in l for l in added):
            for l in _s109b_plus():
                if l in rest:
                    rest.remove(l)
                    s109b_n += 1
        b109_plus = _b109_plus() if any(B109_MARK in l for l in added) else []   # [B109] its own lines, all of them
        for l in b109_plus:
            assert l in rest, ("B109 line not added as recorded", l)
            rest.remove(l)
        u3_on = ("+" + ITEM7_U3_MARK) in added   # [ITEM7 U3] its own lines, all of them (owner-by-hand)
        for l in (ITEM7_U3_PLUS if u3_on else []):
            assert l in rest, ("item 7 U3 line not added as recorded", l)
            rest.remove(l)
        b35_on = any(B35_MARK in l for l in added)   # [B35 B8/P1] its own lines, all of them
        for l in (B35_PLUS if b35_on else []):
            assert l in rest, ("B35 line not added as recorded", l)
            rest.remove(l)
        assert len(rest) == 9, rest            # 7-line import block (with comment, blank line) + 2 calls
        w2_replaced = len([l for l in w3_minus if "+" + l[1:] in w2])   # W2 lines the W3 patch rewrites
        assert len(added) - len(s0_plus) - len(n1_plus) - len(a6_plus) - (len(WATCHER_V2_PLUS) if wv2_on else 0) \
            - s109b_n - len(b109_plus) - (len(ITEM7_U3_PLUS) if u3_on else 0) - (len(B35_PLUS) if b35_on else 0) \
            in ((9 + len(w2) - w2_replaced + len(w3_plus),) if w3_on
                else (9, 9 + len(w2))), added


def test_run_start_lists_open_flags_and_reminds_once(W, tmp_path):
    write_flags(tmp_path, [flag(n=3), flag(n=4), flag("catboost", n=3)])
    obs = drive(W, tmp_path, [HEALTH_OK])
    first = obs["stdout"].lstrip().splitlines()
    assert first and first[0].startswith(TAG) and "2 open why-report flag(s)" in first[0], credit("WSTART")
    assert "neural_net@2026-11-26T01:00:00+00:00" in obs["stdout"], credit("WSTART")
    logged = [m for lvl, m in obs["log"] if TAG in m and lvl == "WARNING"]
    assert any("2 open" in m for m in logged), credit("WSTART")
    rem = [m for m in obs["telegram"] if "Reminder" in m]
    assert len(rem) == 1 and "2 open" in rem[0], credit("WREMIND")
    # the run went on: both steps ran
    assert [s for s, _ in obs["run_step"]] == [5, 6]
    # attached -> no longer listed, no reminder
    (tmp_path / "w.md").write_text("why")
    for fid in list(wrf.open_flags(str(tmp_path))):
        wrf.attach(fid, "w.md", "michael", root=str(tmp_path))
    obs2 = drive(W, tmp_path, [HEALTH_OK])
    assert _no_why(obs2) == [], credit("WSTART")


def test_new_flag_notified_once_repeat_not(W, tmp_path):
    fid = "neural_net@2026-11-26T01:00:00+00:00"
    obs1 = drive(W, tmp_path, [health_flagged(fid, 3), HEALTH_OK])
    new1 = [m for m in obs1["telegram"] if "NEW flag" in m]
    assert len(new1) == 1 and fid in new1[0], credit("WNEW")
    obs2 = drive(W, tmp_path, [health_flagged(fid, 4), HEALTH_OK])
    assert [m for m in obs2["telegram"] if "NEW flag" in m] == [], credit("WNEW")
    assert any("repeat" in m for _, m in obs2["log"]), credit("WNEW")
    assert any("notification sent" in m for _, m in obs1["log"]), credit("WNEW")
    obs3 = drive(W, tmp_path, [health_flagged("catboost@2026-11-26T09:00:00+00:00", 3), HEALTH_OK])
    assert len([m for m in obs3["telegram"] if "NEW flag" in m]) == 1, credit("WNEW")
    # the health action is handled exactly as before: RETRY re-runs Step 5, then Step 6
    assert [s for s, _ in obs1["run_step"]] == [5, 5, 6]


def test_reader_failure_never_stops_the_pipeline(W, tmp_path, monkeypatch):
    write_flags(tmp_path, [flag(n=3)])

    def boom(*a, **k):
        raise RuntimeError("synthetic reader failure")
    monkeypatch.setattr(wrf, "read_flags", boom)
    monkeypatch.setattr(wrf, "flag_id_of", boom)
    try:
        obs = drive(W, tmp_path, [health_flagged(n=3), HEALTH_OK])
    except Exception as e:  # the pipeline must never stop on a reader failure
        pytest.fail(credit("WFAIL") + f" the pipeline stopped: {e!r}")
    assert [s for s, _ in obs["run_step"]] == [5, 5, 6], credit("WFAIL")
    errs = [m for lvl, m in obs["log"] if lvl == "ERROR" and TAG in m]
    assert any("run start" in m and "synthetic reader failure" in m for m in errs), credit("WFAIL")
    assert any("after the health check" in m for m in errs), credit("WFAIL")


def test_reader_import_failure_logged_pipeline_goes_on(tmp_path):
    Wb = _load_watcher("watcher_no_reader", CODE_ROOT / "agents" / "watcher_agent.py", block_reader=True)
    obs = drive(Wb, tmp_path, [health_flagged(n=3), HEALTH_OK])
    assert [s for s, _ in obs["run_step"]] == [5, 5, 6], credit("WFAIL")
    errs = [m for lvl, m in obs["log"] if lvl == "ERROR" and "flag reader not available" in m]
    assert len(errs) == 3, credit("WFAIL")             # once at run start, once per health check (2)


# ─────────────────────────────────────────────────────────────────────────────
# N  R1 F2: the sender and a failed notification (Beta Q6, Q8)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode,ok,detail", [("ok", True, "exited 0"), ("spawn", False, "could not be run"),
                                            ("exit", False, "exited 3: synthetic failure"),
                                            ("timeout", False, "timed out")])
def test_sender_outcomes(mode, ok, detail, _no_real_notify, tmp_path):
    """The real send_notification, subprocess stubbed: ok only on exit status 0; never raises."""
    fake = _no_real_notify
    fake.mode = mode
    got_ok, got_detail = wrf.send_notification("hello", root=str(tmp_path))
    assert got_ok is ok and detail in got_detail, credit("WSEND") + f" {got_ok} {got_detail}"
    argv, kw = fake.calls[-1]
    assert argv == [wrf.DEFAULT_NOTIFY_SCRIPT, "hello"], credit("WSEND")
    assert kw.get("timeout") == wrf.NOTIFY_TIMEOUT_S, credit("WSEND")


def test_sender_takes_the_policy_script(_no_real_notify, tmp_path):
    fake = _no_real_notify
    (tmp_path / "watcher_policies.json").write_text(json.dumps(
        {"notifications": {"telegram_enabled": True, "script_path": "/opt/synthetic/notify.sh"}}))
    assert wrf.send_notification("m", root=str(tmp_path))[0] is True
    assert fake.calls[-1][0][0] == "/opt/synthetic/notify.sh", credit("WSEND")
    (tmp_path / "watcher_policies.json").write_text(json.dumps({"notifications": {"telegram_enabled": False}}))
    n = len(fake.calls)
    ok, detail = wrf.send_notification("m", root=str(tmp_path))
    assert ok is False and "telegram_enabled" in detail and len(fake.calls) == n, credit("WSEND")


def _notified(root):
    return wrf._read_jsonl(os.path.join(str(root), wrf.NOTIFIED_PATH))[0]


@pytest.mark.parametrize("mode", ["spawn", "exit", "timeout"])
@pytest.mark.parametrize("retry_at", ["same_flag_health", "other_health", "run_start"])
def test_failed_send_logged_recorded_and_retried(mode, retry_at, _no_real_notify, tmp_path):
    """A failed NEW-flag notification: ERROR log, no 'notification sent', an appended 'failed' record, and
    the flag stays eligible: the next health check (same flag or any other) or run start tries again."""
    fake = _no_real_notify
    fid = "neural_net@2026-11-26T01:00:00+00:00"
    write_flags(tmp_path, [flag(n=3)])
    cap, lg = Cap(), logging.getLogger(f"why_test_{mode}_{retry_at}")
    lg.addHandler(cap)
    lg.propagate = False
    fake.mode = mode
    assert wrf.watcher_on_health(health_flagged(fid, 3), lg, root=str(tmp_path)) == "failed", credit("WRETRY")
    assert [(r["flag_id"], r["status"]) for r in _notified(tmp_path)] == [(fid, "failed")], credit("WRETRY")
    assert any(l == "ERROR" and "NOT sent" in m for l, m in cap.records), credit("WLOG")
    assert not any("notification sent" in m for _, m in cap.records), credit("WLOG")
    fake.mode = "ok"
    with contextlib.redirect_stdout(io.StringIO()):
        if retry_at == "same_flag_health":
            assert wrf.watcher_on_health(health_flagged(fid, 4), lg, root=str(tmp_path)) == "new", credit("WRETRY")
        elif retry_at == "other_health":
            assert wrf.watcher_on_health(HEALTH_OK, lg, root=str(tmp_path)) is None
        else:
            wrf.watcher_run_start(lg, root=str(tmp_path))
    assert [r["status"] for r in _notified(tmp_path)] == ["failed", "sent"], credit("WRETRY")
    assert sum("NEW flag" in m for m in fake.messages()) == 2, credit("WRETRY")
    assert any("notification sent" in m for _, m in cap.records), credit("WLOG")
    # sent now: a further check is a repeat, nothing more is sent
    n = sum("NEW flag" in m for m in fake.messages())
    assert wrf.watcher_on_health(health_flagged(fid, 5), lg, root=str(tmp_path)) == "repeat", credit("WRETRY")
    assert sum("NEW flag" in m for m in fake.messages()) == n, credit("WRETRY")


def test_watcher_send_failure_then_retry(W, _no_real_notify, tmp_path):
    """Through WATCHER's hook and the production sender (subprocess stubbed): a spawn error is not
    recorded as sent and the next run tries again."""
    fake = _no_real_notify
    fid = "neural_net@2026-11-26T01:00:00+00:00"
    write_flags(tmp_path, [flag(n=3)])
    fake.mode = "spawn"
    obs1 = drive(W, tmp_path, [health_flagged(fid, 3), HEALTH_OK])
    assert any(l == "ERROR" and "NEW flag" in m and "NOT sent" in m for l, m in obs1["log"]), credit("WLOG")
    # the flagged check fails, and the next (healthy) check of the same run tries again and fails again
    assert [r["status"] for r in _notified(tmp_path)] == ["failed", "failed"], credit("WRETRY")
    assert [s for s, _ in obs1["run_step"]] == [5, 5, 6]           # the pipeline went on
    fake.mode = "ok"
    obs2 = drive(W, tmp_path, [HEALTH_OK])
    assert "sent" in [r["status"] for r in _notified(tmp_path)], credit("WRETRY")
    assert any("NEW flag" in m for m in obs2["telegram"]), credit("WRETRY")


# ─────────────────────────────────────────────────────────────────────────────
# F  R1 F1 flag_id formula, R1 F3 a NEW flag after an attached why-report
# ─────────────────────────────────────────────────────────────────────────────

CRIT = {"model_type": "neural_net", "status": "complete",
        "training_summary": {"rounds_captured": 17, "final_train_loss": 0.9, "final_val_loss": 0.95,
                             "best_val_round": 14},
        "diagnosis": {"severity": "critical", "issues": ["c"], "suggested_fixes": []}}


def _crit():
    Path("diagnostics_outputs/training_diagnostics.json").write_text(json.dumps(CRIT))
    return thc.check_training_health()


def _policy_max3(root):
    (root / "watcher_policies.json").write_text(json.dumps(
        {"training_diagnostics": {"model_skip_rules": {"max_consecutive_critical": 3}}}))
    os.makedirs(root / "diagnostics_outputs", exist_ok=True)


@pytest.mark.parametrize("since", ["known", "unknown"])
def test_flag_id_formula_agrees_with_writer(since, tmp_path, monkeypatch):
    """R1 F1 (Beta Q5 last paragraph): for every line the writer emits, flag_id_of on the line without its
    flag_id derives the same id (critical_since known, and the count that predates the record)."""
    monkeypatch.chdir(tmp_path)
    _policy_max3(tmp_path)
    if since == "unknown":
        (tmp_path / "diagnostics_outputs/model_skip_registry.json").write_text(json.dumps(
            {"neural_net": {"consecutive_critical": 2, "last_critical": "2026-11-20T00:00:00+00:00"}}))
    for _ in range(3):
        _crit()
    lines = [json.loads(l) for l in Path(wrf.FLAGS_PATH).read_text().splitlines()]
    assert lines and all((l["critical_since"] is None) == (since == "unknown") for l in lines)
    for l in lines:
        assert wrf.flag_id_of({k: v for k, v in l.items() if k != "flag_id"}) == l["flag_id"], \
            credit("FIDFORMULA") + f" {l}"


def test_new_flag_after_attached_report_when_still_critical(_no_real_notify, tmp_path, monkeypatch):
    """R1 F3: flag, attach, two more criticals -> no flag and no notification; the third -> a NEW open flag
    linked by previous_flag_id and exactly one new notification; a fourth is a repeat of it."""
    fake = _no_real_notify
    monkeypatch.chdir(tmp_path)
    _policy_max3(tmp_path)
    lg = logging.getLogger("why_test_reflag")
    lg.addHandler(Cap())
    lg.propagate = False
    res = [_crit() for _ in range(3)]
    F = res[2]["why_report_needed"]["flag_id"]
    assert wrf.watcher_on_health(res[2], lg) == "new"
    Path("why.md").write_text("why")
    wrf.attach(F, "why.md", "michael")
    more = [_crit() for _ in range(2)]
    assert [r["action"] for r in more] == ["RETRY", "RETRY"]
    assert all("why_report_needed" not in r for r in more), credit("REFLAG_QUIET")
    assert wrf.open_flags() == {}, credit("REFLAG_QUIET")
    assert [wrf.watcher_on_health(r, lg) for r in more] == [None, None], credit("REFLAG_QUIET")
    assert sum("NEW flag" in m for m in fake.messages()) == 1, credit("REFLAG_QUIET")
    r3 = _crit()
    w = r3.get("why_report_needed") or {}
    G = w.get("flag_id")
    assert G and G != F and w.get("previous_flag_id") == F, credit("REFLAG") + f" {w}"
    assert list(wrf.open_flags()) == [G] and wrf.open_flags()[G]["previous_flag_id"] == F, credit("REFLAG")
    assert wrf.watcher_on_health(r3, lg) == "new", credit("REFLAG")
    news = [m for m in fake.messages() if "NEW flag" in m]
    assert len(news) == 2 and G in news[1] and f"Follows {F}" in news[1], credit("REFLAG")
    r4 = _crit()
    assert r4["why_report_needed"]["flag_id"] == G and wrf.watcher_on_health(r4, lg) == "repeat", credit("REFLAG")
    assert r4["consecutive_critical"] == 7       # the count is never reset by an attachment
    # control: without an attachment the same family keeps one flag_id (no new segment)
    thc.reset_skip_registry("neural_net")
    ids = {(_crit().get("why_report_needed") or {}).get("flag_id") for _ in range(5)} - {None}
    assert len(ids) == 1, ids
