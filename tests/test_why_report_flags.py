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


def _s0_added_lines(W):
    """The '+' lines the Step 0 repair adds to agents/watcher_agent.py against BASE_REV."""
    plus = ["+" + S0_MODULE_LINE] + ["+"] * S0_MODULE_BLANKS
    for o in S0_MODULE_OBJECTS:
        plus += ["+" + l for l in inspect.getsource(getattr(W, o)).splitlines()]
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


def _b143_b144_undo(watcher_source):
    lines = _b97_undo(watcher_source).split("\n")
    for old, new in reversed(_patch_hunks(B143_B144_HUNKS)):
        matches = [i for i in range(len(lines) - len(new) + 1) if lines[i:i + len(new)] == new]
        assert len(matches) == 1, ("B143/B144 hunk not in live WATCHER as recorded", new)
        at, = matches
        lines[at:at + len(new)] = old
    return "\n".join(lines)


def test_argv_builders_unchanged(W, W_base, tmp_path):
    """Audit live argv builder source and allow only the recorded WATCHER edits."""
    watcher_source = (CODE_ROOT / "agents" / "watcher_agent.py").read_text()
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
        s0_plus = _s0_added_lines(W) if s0_on else []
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
