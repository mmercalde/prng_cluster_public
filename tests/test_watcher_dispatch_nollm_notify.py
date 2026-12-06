"""s109h (owner ruling 2026-12-05 22:15, logs/e2e_session/OWNER_RULING_s109b_5q_20261205.txt, q2 and q3).

NOLLM   agents/watcher_dispatch.py: no LLM server start under --no-llm (config.use_llm False):
        selfplay restart, the three learning-loop restarts, and the Strategy Advisor (which starts
        the server itself, parameter_advisor.py StrategyAdvisor.analyze lifecycle.ensure_running()).
INFO    the per-step 'passed' Telegram texts (s109b R1-4) follow notifications.classes.info.enabled
        in the run's watcher_policies.json; the switch is on in the repo policy.

Fakes only: a counting LLM lifecycle, a recording Telegram Popen, stubbed subprocess / bundle factory /
advisor. No LLM server, no network, no Telegram, no pipeline. Mutants: tests/s109h_dispatch_nollm_notify_mutants.py.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import types

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import agents.watcher_agent as W      # noqa: E402
import agents.watcher_dispatch as D   # noqa: E402


# ════════════════════════════════════════════════════════════════════════════
# fakes
# ════════════════════════════════════════════════════════════════════════════

class FakeLifecycle:
    def __init__(self):
        self.calls = []

    def stop(self, *a, **kw):
        self.calls.append("stop")

    def ensure_running(self, *a, **kw):
        self.calls.append("ensure_running")
        return True

    @property
    def starts(self):
        return self.calls.count("ensure_running")


class FakeAgent:
    """Stands in for WatcherAgent: the dispatch functions only read config, llm_lifecycle, run_step and
    evaluate_results (heuristic path)."""

    def __init__(self, tmp_path, use_llm, step_results=None):
        self.config = types.SimpleNamespace(use_llm=use_llm, halt_file=str(tmp_path / "agent_halt"),
                                            manifests_dir=os.path.join(REPO, "agent_manifests"))
        self.kill_switch = None
        self.llm_lifecycle = FakeLifecycle()
        self.llm_router = None
        self._step_results = step_results or (lambda s: {"success": True})
        self.ran = []

    def run_step(self, step, params=None, **kw):
        self.ran.append(step)
        return self._step_results(step)

    def evaluate_results(self, step, results, run_number=1):
        return types.SimpleNamespace(recommended_action="proceed", confidence=0.9), None


@pytest.fixture
def dispatch_env(tmp_path, monkeypatch):
    """No decision-log write into the repo, no bundle factory, no HTTP LLM call, cwd in tmp (no halt flag)."""
    rec = {"decisions": [], "llm_evals": 0}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(D, "_log_dispatch_decision",
                        lambda self, run_id, kind, status, details: rec["decisions"].append((kind, status)))
    monkeypatch.setattr(D, "_get_build_llm_context", lambda: (lambda **kw: ("prompt", "watcher_decision.gbnf", {})))

    def _eval(self, prompt, grammar):
        rec["llm_evals"] += 1
        return {"decision": "proceed", "confidence": 0.9}
    monkeypatch.setattr(D, "_evaluate_step_via_bundle", _eval)
    return rec


# ════════════════════════════════════════════════════════════════════════════
# NOLLM: the gate itself
# ════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("cfg,expected", [
    (types.SimpleNamespace(use_llm=True), True),
    (types.SimpleNamespace(use_llm=False), False),
    (types.SimpleNamespace(), False),        # no key: off, as the file's existing evaluation gates
    (None, False),
])
def test_nollm_gate_reads_config_use_llm(cfg, expected):
    assert D._llm_enabled(types.SimpleNamespace(config=cfg)) is expected


def test_nollm_cli_no_llm_reaches_dispatch_config(tmp_path):
    """--no-llm -> WatcherConfig.use_llm False (watcher_agent.py main: use_llm=not args.no_llm) -> the bound
    dispatch methods read self.config of that same agent."""
    src = open(os.path.join(REPO, "agents", "watcher_agent.py")).read()
    assert "use_llm=not args.no_llm" in src
    assert W.WatcherAgent.dispatch_learning_loop is D.dispatch_learning_loop
    assert W.WatcherAgent.dispatch_selfplay is D.dispatch_selfplay
    cfg = W.WatcherConfig(use_llm=False, manifests_dir=os.path.join(REPO, "agent_manifests"),
                          history_file=str(tmp_path / "h.json"), log_file=str(tmp_path / "d.jsonl"),
                          pid_file=str(tmp_path / "p.pid"), daemon_state_file=str(tmp_path / "s.json"),
                          pending_approval_file=str(tmp_path / "pa.json"), halt_file=str(tmp_path / "halt"))
    agent = W.WatcherAgent(cfg)
    assert D._llm_enabled(agent) is False
    agent.config.use_llm = True
    assert D._llm_enabled(agent) is True


# ════════════════════════════════════════════════════════════════════════════
# NOLLM: learning loop (the three restart sites)
# ════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("use_llm,starts", [(False, 0), (True, 2)])
def test_nollm_learning_loop_success_restart(tmp_path, dispatch_env, use_llm, starts):
    """steps 3,5,6: 3 and 5 are GPU-heavy -> stop, run, restart (site 'Restart LLM for evaluation')."""
    a = FakeAgent(tmp_path, use_llm)
    assert D.dispatch_learning_loop(a, scope="steps_3_5_6") is True
    assert a.ran == [3, 5, 6]
    assert a.llm_lifecycle.starts == starts
    assert a.llm_lifecycle.calls.count("stop") == 2          # freeing VRAM is unchanged
    assert dispatch_env["llm_evals"] == (3 if use_llm else 0)


@pytest.mark.parametrize("use_llm,starts", [(False, 0), (True, 1)])
def test_nollm_learning_loop_no_result_restart(tmp_path, dispatch_env, use_llm, starts):
    """site 'Ensure LLM is restarted before returning' (step returned None)."""
    a = FakeAgent(tmp_path, use_llm, step_results=lambda s: None)
    assert D.dispatch_learning_loop(a, scope="steps_3_5_6") is False
    assert a.ran == [3] and a.llm_lifecycle.starts == starts
    assert ("learning_loop", "STEP_FAILED") in dispatch_env["decisions"]


@pytest.mark.parametrize("use_llm,starts", [(False, 0), (True, 1)])
def test_nollm_learning_loop_step_failed_restart(tmp_path, dispatch_env, use_llm, starts):
    """site inside F2_STEP_FAILED (step returned success=False)."""
    a = FakeAgent(tmp_path, use_llm, step_results=lambda s: {"success": False, "return_code": 1})
    assert D.dispatch_learning_loop(a, scope="steps_3_5_6") is False
    assert a.ran == [3] and a.llm_lifecycle.starts == starts


def test_nollm_learning_loop_logs_why(tmp_path, dispatch_env, caplog):
    a = FakeAgent(tmp_path, False)
    with caplog.at_level("INFO", logger="watcher_dispatch"):
        D.dispatch_learning_loop(a, scope="steps_3")
    assert any("LLM disabled (--no-llm)" in r.getMessage() for r in caplog.records)


# ════════════════════════════════════════════════════════════════════════════
# NOLLM: selfplay (the finally restart)
# ════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("rc_or_exc", [0, 1, "raise"])
@pytest.mark.parametrize("use_llm,starts", [(False, 0), (True, 1)])
def test_nollm_selfplay_restart(tmp_path, dispatch_env, monkeypatch, use_llm, starts, rc_or_exc):
    launched = []

    def fake_run(cmd, **kw):
        launched.append(cmd)
        if rc_or_exc == "raise":
            raise RuntimeError("s109h: fake selfplay crash")
        return types.SimpleNamespace(returncode=rc_or_exc, stdout="", stderr="")
    monkeypatch.setattr(D.subprocess, "run", fake_run)
    a = FakeAgent(tmp_path, use_llm)
    D.dispatch_selfplay(a, {"episodes": 1})
    assert len(launched) == 1 and "selfplay_orchestrator.py" in launched[0][1]
    assert a.llm_lifecycle.calls[0] == "stop"
    assert a.llm_lifecycle.starts == starts


# ════════════════════════════════════════════════════════════════════════════
# NOLLM: Chapter 13 request -> Strategy Advisor (starts the LLM itself)
# ════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("use_llm", [False, True])
def test_nollm_strategy_advisor_not_started(tmp_path, dispatch_env, monkeypatch, use_llm):
    made = []

    class FakeAdvisor:
        def __init__(self, *a, **kw):
            made.append("init")

        def analyze(self, *a, **kw):
            made.append("analyze")   # the real one calls lifecycle.ensure_running() here
            return None
    monkeypatch.setitem(sys.modules, "parameter_advisor", types.SimpleNamespace(StrategyAdvisor=FakeAdvisor))
    sent = []
    monkeypatch.setattr(D, "dispatch_selfplay", lambda self, req, dry_run=False: sent.append(req) or True)
    monkeypatch.setattr(D, "_validate_selfplay_request", lambda self, req: True)
    req = tmp_path / "watcher_requests" / "r1.json"
    req.parent.mkdir()
    req.write_text(json.dumps({"request_type": "selfplay_retrain", "episodes": 1, "source": "s109h"}))
    a = FakeAgent(tmp_path, use_llm)
    assert D.process_chapter_13_request(a, str(req)) == "COMPLETED"
    assert made == (["init", "analyze"] if use_llm else [])
    assert len(sent) == 1 and "selfplay_overrides" not in sent[0]
    assert dispatch_env["llm_evals"] == (1 if use_llm else 0)   # pre-validation (already gated)


def test_nollm_every_ensure_running_is_gated():
    """Source scan: each ensure_running() call in the file sits under a _llm_enabled check."""
    lines = open(os.path.join(REPO, "agents", "watcher_dispatch.py")).read().splitlines()
    sites = [i for i, l in enumerate(lines) if ".ensure_running()" in l and not l.lstrip().startswith("#")]
    assert len(sites) == 4, sites
    for i in sites:
        window = "\n".join(lines[max(0, i - 4):i])
        assert "_llm_enabled(self)" in window, (i + 1, window)


# ════════════════════════════════════════════════════════════════════════════
# INFO: the switch and where it is read
# ════════════════════════════════════════════════════════════════════════════

def _policy():
    with open(os.path.join(REPO, "watcher_policies.json")) as f:
        return json.load(f)


def test_info_switch_on_in_repo_policy():
    n = _policy()["notifications"]
    assert n["classes"]["info"]["enabled"] is True
    # untouched neighbours
    assert n["classes"]["critical"]["enabled"] is True and n["classes"]["degraded"]["enabled"] is True
    assert n["info_on_complete"] is False and n["telegram_enabled"] is True


@pytest.mark.parametrize("content,expected", [
    (None, False),                                                            # no file
    ("{not json", False),
    (json.dumps({}), False),
    (json.dumps({"notifications": {"classes": {"info": {"enabled": False}}}}), False),
    (json.dumps({"notifications": {"classes": {"info": {"enabled": "true"}}}}), False),
    (json.dumps({"notifications": {"classes": {"info": {"enabled": True}}}}), True),
    (json.dumps({"notifications": {"info_on_complete": True}}), False),         # the other switch is not it
])
def test_info_switch_reader(tmp_path, monkeypatch, content, expected):
    monkeypatch.chdir(tmp_path)
    if content is not None:
        (tmp_path / "watcher_policies.json").write_text(content)
    assert W.info_texts_enabled() is expected


# ════════════════════════════════════════════════════════════════════════════
# INFO: pipeline drives (stubbed run_step, recording Telegram)
# ════════════════════════════════════════════════════════════════════════════

class TgRecorder:
    def __init__(self):
        self.texts = []

    def __call__(self, argv, **kw):
        assert argv[0] == "/usr/local/bin/cluster_notify.sh"
        self.texts.append(argv[1])
        return types.SimpleNamespace(pid=0)


@pytest.fixture
def tg(monkeypatch):
    rec = TgRecorder()
    monkeypatch.setattr(W.subprocess, "Popen", rec)
    return rec


def _agent(tmp_path):
    cfg = W.WatcherConfig(use_llm=False, manifests_dir=os.path.join(REPO, "agent_manifests"),
                          history_file=str(tmp_path / "watcher_history.json"),
                          log_file=str(tmp_path / "watcher_decisions.jsonl"),
                          pid_file=str(tmp_path / "watcher_daemon.pid"),
                          daemon_state_file=str(tmp_path / "daemon_state.json"),
                          pending_approval_file=str(tmp_path / "pending_approval.json"),
                          halt_file=str(tmp_path / "agent_halt"))
    a = W.WatcherAgent(cfg)
    a.llm_lifecycle = None
    a.llm_router = None
    return a


def _drive(tmp_path, monkeypatch, info, start, end, step_results, health=None, proceed_steps=()):
    """run_pipeline in a run tree holding the repo policy with notifications.classes.info set to `info`."""
    d = tmp_path / "run_s109h"
    d.mkdir()
    pol = _policy()
    pol["notifications"]["classes"]["info"]["enabled"] = info
    (d / "watcher_policies.json").write_text(json.dumps(pol))
    a = _agent(tmp_path)
    a._get_max_training_retries = lambda: 1
    a._invalidate_step_freshness = lambda s: None
    a.run_step = lambda step, params=None, **kw: dict(step_results(step))
    orig_eval = a.evaluate_results

    def ev(step, results, run_number=1):
        if step in proceed_steps:
            dec = W.AgentDecision(success_condition_met=True, confidence=0.9, reasoning="s109h fixture",
                                  recommended_action="proceed", parse_method="fixture")
            return dec, W.build_full_context(step=step, results=results, run_number=run_number,
                                             manifest_path=None)
        return orig_eval(step, results, run_number)
    a.evaluate_results = ev
    hseq = list(health or [])
    monkeypatch.setattr(W, "check_training_health", lambda **kw: hseq.pop(0))
    monkeypatch.setattr(W, "TRAINING_HEALTH_CHECK_AVAILABLE", True)
    monkeypatch.setattr(W, "_why_on_health", lambda h, lg: None)
    monkeypatch.setattr(W, "reset_skip_registry", lambda m: None)
    monkeypatch.setattr(W, "check_safety", lambda: True)
    monkeypatch.setattr(W, "PROGRESS_DISPLAY_AVAILABLE", False)
    monkeypatch.setattr(W.time, "sleep", lambda s: None)
    old = os.getcwd()
    os.chdir(d)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            a.run_pipeline(start_step=start, end_step=end)
    finally:
        os.chdir(old)
    return a


def _pass_texts(texts):
    return [t for t in texts if t.startswith(("[WATCHER][OK]", "[WATCHER][NOTE]"))]


@pytest.mark.parametrize("info,n", [(True, 2), (False, 0)])
def test_info_step_pass_texts_follow_switch(tmp_path, monkeypatch, tg, info, n):
    _drive(tmp_path, monkeypatch, info, 3, 4, lambda s: {"success": True}, proceed_steps=(3, 4))
    assert len(_pass_texts(tg.texts)) == n
    assert len(tg.texts) == n          # nothing else was sent


PROCEED = {"action": "PROCEED", "severity": "ok", "model_type": "catboost", "issues": []}
RETRY = {"action": "RETRY", "severity": "critical", "model_type": "catboost",
         "issues": ["WATCHER: Early stop ratio 0.00 (peaked at round 0/200) — severe overfitting"]}


@pytest.mark.parametrize("info,n", [(True, 1), (False, 0)])
def test_info_step5_health_pass_text_follows_switch(tmp_path, monkeypatch, tg, info, n):
    _drive(tmp_path, monkeypatch, info, 5, 5, lambda s: {"success": True, "step5_run_id": "s5-X"},
           health=[PROCEED], proceed_steps=(5,))
    assert len(_pass_texts(tg.texts)) == n == len(tg.texts)


def test_info_off_keeps_degraded_texts(tmp_path, monkeypatch, tg):
    """Switch off: the Step 5 RETRY (class B, DEGRADED) text is still sent; only the pass text goes."""
    _drive(tmp_path, monkeypatch, False, 5, 5, lambda s: {"success": True, "step5_run_id": "s5-X"},
           health=[RETRY, PROCEED], proceed_steps=(5,))
    assert _pass_texts(tg.texts) == []
    assert [t.split("\n", 1)[0].split(" run ")[0] for t in tg.texts] == ["[WATCHER][DEGRADED]"]


def test_info_off_keeps_failure_texts(tmp_path, monkeypatch, tg):
    """Switch off: a failed step's escalation text (class A) is still sent."""
    res = {"success": False, "return_code": 4, "error": "", "reason_lines": ["STEP2 s109h fake MISMATCH"]}
    _drive(tmp_path, monkeypatch, False, 2, 2, lambda s: res)
    assert _pass_texts(tg.texts) == []
    assert len(tg.texts) >= 1 and any("STEP2 s109h fake MISMATCH" in t for t in tg.texts)
