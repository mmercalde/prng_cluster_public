"""s109k: fix-list row R1-8, owner ruling 2026-12-05 22:19 / 22:22 (logs/e2e_session/
OWNER_RULING_step5_retries_0_20261205.txt): WATCHER max_training_retries = 0.

The shipped watcher_policies.json holds training_diagnostics.severity_thresholds.critical.max_retries = 0
(read only by WatcherAgent._get_max_training_retries). With 0, a Step 5 health check that says
CRITICAL/RETRY does not re-run Step 5, sends one Step 5 Telegram text (DEGRADED) and WATCHER goes on
to Step 6. With 1 (test-only policy copy) the retry path still runs once.

run_pipeline is driven for real; only its edges are fakes: run_step (no subprocess, no GPU),
evaluate_results (a fixture "proceed" decision, no LLM), check_training_health (a fixed sequence),
and subprocess.Popen inside notify_telegram (a recorder; no Telegram network). The retry count is
read by the REAL _get_max_training_retries from the policy file in the run folder (WATCHER's cwd).

Mutants live in this file (one new test file only): each is one exact text replacement, applied
either to an in-memory copy of agents/watcher_agent.py (exec'd as a separate module; the real file
is never written) or to the policy text copied into the test's run folder. Every mutant must make a
check fail; the unmutated source must pass the same checks.

s109m (row R1-4, owner ruling 2026-12-05 20:20): under 0 the DEGRADED text says what really happened
(no retry, why, "Changed: nothing (retries are off)", "action RETRY (WATCHER retries are off)"); the
exact text is pinned, and the texts under 1 and 2 (and the skip text) are pinned to a golden copy
taken before the edit. Mutants M11-M18.

Writes only under pytest's tmp_path (run with --basetemp inside the work folder).
"""
import contextlib
import io
import json
import os
import sys
import types

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import agents.watcher_agent as W  # noqa: E402

WA_PATH = os.path.join(REPO, "agents", "watcher_agent.py")
POL_PATH = os.path.join(REPO, "watcher_policies.json")
RUN = "run_r18_s109k"
SHIPPED_KEY_LINE = '        "max_retries": 0,\n'

CAPTURED = {}  # name -> Telegram text; printed by test_zz_show_captured (pytest -s)


# ════════════════════════════════════════════════════════════════════════════
# fakes and driver (parameterised by the module, so mutants reuse them)
# ════════════════════════════════════════════════════════════════════════════

class TgRecorder:
    """Fake notifier: stands in for subprocess.Popen inside notify_telegram."""

    def __init__(self):
        self.texts = []

    def __call__(self, argv, **kw):
        assert argv[0] == "/usr/local/bin/cluster_notify.sh"
        self.texts.append(argv[1])
        return types.SimpleNamespace(pid=0)


@contextlib.contextmanager
def _cwd(p):
    old = os.getcwd()
    os.chdir(p)
    try:
        yield
    finally:
        os.chdir(old)


def crit(rid):
    """A CRITICAL / RETRY health result shaped like run 1 attempt 3 (neural_net winner, 2/17)."""
    return {"action": "RETRY", "severity": "critical", "model_type": "neural_net", "grading_rules": "fixed",
            "report_source": "compare_pointer_winner_report",
            "issues": ["WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) "
                       "— severe overfitting"],
            "metrics": {"early_stop_ratio": 2 / 17, "best_round": 1, "best_round_key": "best_val_round",
                        "rounds_captured": 17},
            "binding_run_id": rid}


def healthy(rid):
    return {"action": "PROCEED", "severity": "ok", "model_type": "catboost", "grading_rules": "fixed",
            "report_source": "compare_pointer_winner_report", "issues": [],
            "metrics": {"early_stop_ratio": 131 / 200, "best_round": 130, "best_round_key": "best_val_round",
                        "rounds_captured": 200},
            "binding_run_id": rid}


def policy_text(max_retries=None):
    """The shipped policy text; with max_retries given, that one value replaced (test-only copy)."""
    txt = open(POL_PATH).read()
    if max_retries is None:
        return txt
    assert txt.count(SHIPPED_KEY_LINE) == 1
    return txt.replace(SHIPPED_KEY_LINE, f'        "max_retries": {max_retries},\n')


def drive(Wm, tmp_path, monkeypatch, pol_text, health_seq, start=5, end=6):
    """Real Wm.WatcherAgent.run_pipeline from `start` to `end` in a run folder holding `pol_text`.

    Returns a record: steps dispatched in order, health checks made, Telegram texts, the agent."""
    run = tmp_path / RUN
    (run / "diagnostics_outputs").mkdir(parents=True, exist_ok=True)
    (run / "watcher_policies.json").write_text(pol_text)
    cfg = Wm.WatcherConfig(
        use_llm=False,
        manifests_dir=os.path.join(REPO, "agent_manifests"),
        history_file=str(tmp_path / "watcher_history.json"),
        log_file=str(tmp_path / "watcher_decisions.jsonl"),
        pid_file=str(tmp_path / "watcher_daemon.pid"),
        daemon_state_file=str(tmp_path / "daemon_state.json"),
        pending_approval_file=str(tmp_path / "pending_approval.json"),
        halt_file=str(tmp_path / "agent_halt"),
    )
    agent = Wm.WatcherAgent(cfg)
    agent.llm_lifecycle = None
    agent.llm_router = None
    agent.config.use_llm = False
    steps, hcalls = [], []
    rids = iter(f"s5-r18-{i}" for i in range(1, 50))

    def fake_run_step(step, params=None, **kw):
        steps.append(step)
        if len(steps) > 12:
            raise RuntimeError("r18 driver: too many steps (retry loop not bounded)")
        return {"success": True, "step5_run_id": next(rids)} if step == 5 else {"success": True}
    agent.run_step = fake_run_step
    agent._invalidate_step_freshness = lambda s: None

    def ev(step, results, run_number=1):
        d = Wm.AgentDecision(success_condition_met=True, confidence=0.9, reasoning="r18 fixture: outputs valid",
                             recommended_action="proceed", parse_method="fixture")
        return d, Wm.build_full_context(step=step, results=results, run_number=run_number, manifest_path=None)
    agent.evaluate_results = ev

    seq = list(health_seq)

    def fake_health(**kw):
        hcalls.append(kw)
        if not seq:
            raise RuntimeError("r18 driver: more health checks than scripted")
        return seq.pop(0)
    rec = TgRecorder()
    monkeypatch.setattr(Wm.subprocess, "Popen", rec)
    monkeypatch.setattr(Wm, "check_training_health", fake_health)
    monkeypatch.setattr(Wm, "TRAINING_HEALTH_CHECK_AVAILABLE", True)
    monkeypatch.setattr(Wm, "_why_on_health", lambda h, lg: None)
    monkeypatch.setattr(Wm, "reset_skip_registry", lambda m: None)
    monkeypatch.setattr(Wm, "check_safety", lambda: True)
    monkeypatch.setattr(Wm, "PROGRESS_DISPLAY_AVAILABLE", False)
    monkeypatch.setattr(Wm.time, "sleep", lambda s: None)
    with _cwd(run), contextlib.redirect_stdout(io.StringIO()):
        read_back = agent._get_max_training_retries()
        agent.run_pipeline(start_step=start, end_step=end)
    return types.SimpleNamespace(steps=steps, hcalls=len(hcalls), texts=rec.texts, agent=agent,
                                 read_back=read_back, halt=(tmp_path / "agent_halt").exists())


def step5_texts(texts):
    return [t for t in texts if f"Step 5: {W.STEP_NAMES[5]}" in t]


def step6_texts(texts):
    return [t for t in texts if f"Step 6: {W.STEP_NAMES[6]}" in t]


# ════════════════════════════════════════════════════════════════════════════
# checks (each raises AssertionError on a wrong behaviour; the tests and the mutants share them)
# ════════════════════════════════════════════════════════════════════════════

def check_shipped(pol_text):
    pol = json.loads(pol_text)
    crit_pol = pol["training_diagnostics"]["severity_thresholds"]["critical"]
    assert crit_pol["max_retries"] == 0, crit_pol
    assert type(crit_pol["max_retries"]) is int
    assert crit_pol["action"] == "RETRY_OR_SKIP"   # the action is unchanged; only the count is 0


def check_zero(Wm, tmp_path, monkeypatch, pol_text):
    r = drive(Wm, tmp_path, monkeypatch, pol_text, [crit("s5-r18-1")])
    assert r.read_back == 0, r.read_back
    assert r.steps == [5, 6], r.steps                 # Step 5 not re-run; Step 6 reached
    assert r.hcalls == 1, r.hcalls
    s5 = step5_texts(r.texts)
    assert len(s5) == 1, r.texts                      # one Step 5 message
    t = s5[0]
    assert t.startswith(f"[WATCHER][DEGRADED] run {RUN}\nStep 5: {W.STEP_NAMES[5]}"), t
    assert "Next: proceeding to Step 6" in t and "confidence REDUCED" in t, t
    assert "re-running Step 5" not in t and "Retry " not in t, t
    assert "graded model neural_net" in t and "Early stop ratio 0.12" in t, t
    assert not r.halt                                  # owner 22:22: the run is not stopped
    assert not any("CRITICAL][ACTION REQUIRED" in x for x in r.texts), r.texts
    # the only other text is Step 6's own pass text (notifications.classes.info.enabled is true)
    assert len(r.texts) == 1 + len(step6_texts(r.texts)), r.texts
    return r


def check_one_retry(Wm, tmp_path, monkeypatch, pol_text):
    """max_retries 1, health CRITICAL twice: Step 5 runs twice, then exhausted, then Step 6."""
    r = drive(Wm, tmp_path, monkeypatch, pol_text, [crit("s5-r18-1"), crit("s5-r18-2")])
    assert r.read_back == 1, r.read_back
    assert r.steps == [5, 5, 6], r.steps
    assert r.hcalls == 2, r.hcalls
    s5 = step5_texts(r.texts)
    assert len(s5) == 2, r.texts
    retry, exhausted = s5
    assert retry.startswith(f"[WATCHER][DEGRADED] run {RUN}"), retry
    assert "Retry 1/1" in retry and "re-running Step 5 (retry 1 of 1)" in retry, retry
    assert "all 1 health retries used" in exhausted and "Next: proceeding to Step 6" in exhausted, exhausted
    assert not r.halt
    return r


def check_one_retry_then_healthy(Wm, tmp_path, monkeypatch, pol_text):
    """max_retries 1, CRITICAL then healthy: one retry, then Step 5 passes, then Step 6."""
    r = drive(Wm, tmp_path, monkeypatch, pol_text, [crit("s5-r18-1"), healthy("s5-r18-2")])
    assert r.steps == [5, 5, 6], r.steps
    assert r.hcalls == 2, r.hcalls
    s5 = step5_texts(r.texts)
    assert len(s5) == 2 and "Retry 1/1" in s5[0] and s5[1].startswith(f"[WATCHER][OK] run {RUN}"), r.texts
    return r


# ════════════════════════════════════════════════════════════════════════════
# tests on the real code and the shipped policy
# ════════════════════════════════════════════════════════════════════════════

def test_shipped_policy_holds_zero():
    check_shipped(policy_text())


def test_reader_returns_zero_from_shipped_policy(tmp_path):
    """The real reader returns 0 (not its default 2): 0 must not be read as 'missing'."""
    (tmp_path / "watcher_policies.json").write_text(policy_text())
    agent = types.SimpleNamespace()
    with _cwd(tmp_path):
        assert W.WatcherAgent._get_max_training_retries(agent) == 0
    # control: the default 2 still applies when the file or key is missing
    (tmp_path / "nopol").mkdir()
    with _cwd(tmp_path / "nopol"):
        assert W.WatcherAgent._get_max_training_retries(agent) == 2


def test_zero_critical_no_rerun_one_message_proceeds_to_step6(tmp_path, monkeypatch):
    r = check_zero(W, tmp_path, monkeypatch, policy_text())
    CAPTURED["max_retries 0: Step 5 CRITICAL"] = step5_texts(r.texts)[0]
    if step6_texts(r.texts):
        CAPTURED["max_retries 0: Step 6 pass (follows)"] = step6_texts(r.texts)[0]


def test_one_retry_path_still_runs_once(tmp_path, monkeypatch):
    r = check_one_retry(W, tmp_path, monkeypatch, policy_text(1))
    CAPTURED["max_retries 1 (test-only): retry 1/1"] = step5_texts(r.texts)[0]
    CAPTURED["max_retries 1 (test-only): exhausted"] = step5_texts(r.texts)[1]


def test_one_retry_then_healthy(tmp_path, monkeypatch):
    check_one_retry_then_healthy(W, tmp_path, monkeypatch, policy_text(1))


# ════════════════════════════════════════════════════════════════════════════
# s109m: DEGRADED wording under 0 (owner ruling 2026-12-05 20:20, row R1-4; lead accepted s109k's text)
# ════════════════════════════════════════════════════════════════════════════

# Step 5 texts taken BEFORE the s109m edit (s109k's laid set). Under 1 and 2 retries, and for the skip
# text, the s109m edit must leave them byte-identical.
GOLDEN_BEFORE = {  # captured with s109k's watcher_agent.py (sha256 5af140fc...), before the s109m edit
    '1_crit_crit': {'steps': [5, 5, 6], 's5': [
        "[WATCHER][DEGRADED] run run_r18_s109k\nStep 5: Anti-Overfit Training\nRetry 1/1\nWhy:\n- Step 5 itself finished (exit 0) run id s5-r18-1; the WATCHER training health check graded model neural_net (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY\n- best held-out round 1 of 17 captured (best_val_round); early-stop ratio 0.12\n- health check: WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) — severe overfitting\nChanged: passed to Step 5 but no effect (compare-models trains all four families): model_type (unset) -> 'catboost'; NOT passed to Step 5 (not declared in its manifest): dropout (unset) -> 0.4; no setting Step 5 reads changed; Step 5 re-runs with the same settings\nNext: re-running Step 5 (retry 1 of 1). If the check still fails after retry 1, WATCHER proceeds to Step 6 with confidence REDUCED.",
        "[WATCHER][DEGRADED] run run_r18_s109k\nStep 5: Anti-Overfit Training\nWhy:\n- all 1 health retries used; the check still fails\n- Step 5 itself finished (exit 0) run id s5-r18-2; the WATCHER training health check graded model neural_net (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY\n- best held-out round 1 of 17 captured (best_val_round); early-stop ratio 0.12\n- health check: WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) — severe overfitting\nChanged: no further change. Last retry: passed to Step 5 but no effect (compare-models trains all four families): model_type (unset) -> 'catboost'; NOT passed to Step 5 (not declared in its manifest): dropout (unset) -> 0.4; no setting Step 5 reads changed; Step 5 re-runs with the same settings\nNext: proceeding to Step 6 with this Step 5 model (best effort); confidence REDUCED",
    ]},
    '1_crit_ok': {'steps': [5, 5, 6], 's5': [
        "[WATCHER][DEGRADED] run run_r18_s109k\nStep 5: Anti-Overfit Training\nRetry 1/1\nWhy:\n- Step 5 itself finished (exit 0) run id s5-r18-1; the WATCHER training health check graded model neural_net (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY\n- best held-out round 1 of 17 captured (best_val_round); early-stop ratio 0.12\n- health check: WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) — severe overfitting\nChanged: passed to Step 5 but no effect (compare-models trains all four families): model_type (unset) -> 'catboost'; NOT passed to Step 5 (not declared in its manifest): dropout (unset) -> 0.4; no setting Step 5 reads changed; Step 5 re-runs with the same settings\nNext: re-running Step 5 (retry 1 of 1). If the check still fails after retry 1, WATCHER proceeds to Step 6 with confidence REDUCED.",
        '[WATCHER][OK] run run_r18_s109k\nStep 5: Anti-Overfit Training\nWhy:\n- Step 5 itself finished (exit 0) run id s5-r18-2; the WATCHER training health check graded model catboost (source compare_pointer_winner_report, grading rules fixed): ok, action PROCEED\n- best held-out round 130 of 200 captured (best_val_round); early-stop ratio 0.66\nChanged: nothing\nNext: starting Step 6: Prediction Generator',
    ]},
    '2_crit_x3': {'steps': [5, 5, 5, 6], 's5': [
        "[WATCHER][DEGRADED] run run_r18_s109k\nStep 5: Anti-Overfit Training\nRetry 1/2\nWhy:\n- Step 5 itself finished (exit 0) run id s5-r18-1; the WATCHER training health check graded model neural_net (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY\n- best held-out round 1 of 17 captured (best_val_round); early-stop ratio 0.12\n- health check: WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) — severe overfitting\nChanged: passed to Step 5 but no effect (compare-models trains all four families): model_type (unset) -> 'catboost'; NOT passed to Step 5 (not declared in its manifest): dropout (unset) -> 0.4; no setting Step 5 reads changed; Step 5 re-runs with the same settings\nNext: re-running Step 5 (retry 1 of 2). If the check still fails after retry 2, WATCHER proceeds to Step 6 with confidence REDUCED.",
        '[WATCHER][DEGRADED] run run_r18_s109k\nStep 5: Anti-Overfit Training\nRetry 2/2\nWhy:\n- Step 5 itself finished (exit 0) run id s5-r18-2; the WATCHER training health check graded model neural_net (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY\n- best held-out round 1 of 17 captured (best_val_round); early-stop ratio 0.12\n- health check: WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) — severe overfitting\nChanged: NOT passed to Step 5 (not declared in its manifest): dropout 0.4 -> 0.5; no setting Step 5 reads changed; Step 5 re-runs with the same settings\nNext: re-running Step 5 (retry 2 of 2). If the check still fails after retry 2, WATCHER proceeds to Step 6 with confidence REDUCED.',
        '[WATCHER][DEGRADED] run run_r18_s109k\nStep 5: Anti-Overfit Training\nWhy:\n- all 2 health retries used; the check still fails\n- Step 5 itself finished (exit 0) run id s5-r18-3; the WATCHER training health check graded model neural_net (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY\n- best held-out round 1 of 17 captured (best_val_round); early-stop ratio 0.12\n- health check: WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) — severe overfitting\nChanged: no further change. Last retry: NOT passed to Step 5 (not declared in its manifest): dropout 0.4 -> 0.5; no setting Step 5 reads changed; Step 5 re-runs with the same settings\nNext: proceeding to Step 6 with this Step 5 model (best effort); confidence REDUCED',
    ]},
    '0_skip': {'steps': [5, 6], 's5': [
        '[WATCHER][DEGRADED] run run_r18_s109k\nStep 5: Anti-Overfit Training\nWhy:\n- model neural_net critical 3 times in a row: skipped\n- Step 5 itself finished (exit 0) run id s5-r18-1; the WATCHER training health check graded model neural_net (source compare_pointer_winner_report, grading rules fixed): critical, action SKIP_MODEL\n- best held-out round 1 of 17 captured (best_val_round); early-stop ratio 0.12\n- health check: WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) — severe overfitting\nChanged: model neural_net benched (skip registry)\nNext: proceeding to Step 6 without this model; confidence REDUCED',
    ]},
}

GOLDEN_SEQ = {
    "1_crit_crit": (1, lambda: [crit("s5-r18-1"), crit("s5-r18-2")]),
    "1_crit_ok": (1, lambda: [crit("s5-r18-1"), healthy("s5-r18-2")]),
    "2_crit_x3": (2, lambda: [crit("s5-r18-1"), crit("s5-r18-2"), crit("s5-r18-3")]),
    "0_skip": (0, lambda: [dict(crit("s5-r18-1"), action="SKIP_MODEL", consecutive_critical=3)]),
}

# The exact Step 5 text under 0 (CRITICAL / RETRY), after the s109m edit.
EXPECTED_ZERO_TEXT = (
    "[WATCHER][DEGRADED] run run_r18_s109k\n"
    "Step 5: Anti-Overfit Training\n"
    "Why:\n"
    "- no retry: max_training_retries is 0 in watcher_policies.json (owner ruling 2026-12-05, row R1-8: "
    "a retry re-runs Step 5 with the same settings)\n"
    "- Step 5 itself finished (exit 0) run id s5-r18-1; the WATCHER training health check graded model "
    "neural_net (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY "
    "(WATCHER retries are off)\n"
    "- best held-out round 1 of 17 captured (best_val_round); early-stop ratio 0.12\n"
    "- health check: WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) "
    "— severe overfitting\n"
    "Changed: nothing (retries are off)\n"
    "Next: proceeding to Step 6 with this Step 5 model (best effort); confidence REDUCED"
)


def check_zero_text(Wm, tmp_path, monkeypatch, pol_text):
    """Under 0 the one Step 5 text is exactly EXPECTED_ZERO_TEXT (none of the three old wrong parts)."""
    r = drive(Wm, tmp_path, monkeypatch, pol_text, [crit("s5-r18-1")])
    s5 = step5_texts(r.texts)
    assert len(s5) == 1, r.texts
    t = s5[0]
    assert "all 0 health retries used" not in t and "the check still fails" not in t, t
    assert "no further change" not in t and "Last retry" not in t, t
    assert t == EXPECTED_ZERO_TEXT, t
    return r


def check_golden(Wm, tmp_path, monkeypatch, pol_by_count):
    """Under 1 and 2 (and the skip text under 0) the Step 5 texts equal the pre-edit golden copy."""
    for key, (n, seq) in GOLDEN_SEQ.items():
        r = drive(Wm, tmp_path / key, monkeypatch, pol_by_count[n], seq())
        got = {"steps": r.steps, "s5": step5_texts(r.texts)}
        assert got == GOLDEN_BEFORE[key], (key, got)


def _pols(pol0):
    return {0: pol0, 1: policy_text(1), 2: policy_text(2)}


def test_zero_text_exact(tmp_path, monkeypatch):
    check_zero_text(W, tmp_path, monkeypatch, policy_text())


@pytest.mark.parametrize("key", list(GOLDEN_SEQ))
def test_text_unchanged_against_golden(tmp_path, monkeypatch, key):
    n, seq = GOLDEN_SEQ[key]
    r = drive(W, tmp_path, monkeypatch, _pols(policy_text())[n], seq())
    assert {"steps": r.steps, "s5": step5_texts(r.texts)} == GOLDEN_BEFORE[key]


def test_golden_is_the_pre_edit_text():
    """Guard: the golden copy still holds the old text under 1 and 2 (it was not regenerated after the edit)."""
    assert "- all 1 health retries used; the check still fails" in GOLDEN_BEFORE["1_crit_crit"]["s5"][1]
    assert "- all 2 health retries used; the check still fails" in GOLDEN_BEFORE["2_crit_x3"]["s5"][2]
    assert "Changed: no further change. Last retry: " in GOLDEN_BEFORE["2_crit_x3"]["s5"][2]
    assert not any("retries are off" in t for v in GOLDEN_BEFORE.values() for t in v["s5"])


# ════════════════════════════════════════════════════════════════════════════
# mutants
# ════════════════════════════════════════════════════════════════════════════

_WA = "wa"
_POL = "pol"
MUTANTS = [
    # (name, target, old, new, checks that must fail)
    ("M1_policy_back_to_2", _POL, SHIPPED_KEY_LINE, '        "max_retries": 2,\n', ("shipped", "zero")),
    ("M2_policy_key_removed", _POL, SHIPPED_KEY_LINE, "", ("shipped", "zero")),
    ("M3_reader_ignores_policy", _WA, '                return st.get("max_retries", 2)\n',
     "                return 2\n", ("zero",)),
    ("M4_reader_zero_is_missing", _WA, 'return st.get("max_retries", 2)',
     'return (st.get("max_retries") or 2)', ("zero",)),
    ("M5_retry_guard_le", _WA, "if training_health_retries < _max_retries:",
     "if training_health_retries <= _max_retries:", ("zero", "one")),
    ("M6_exhausted_no_text", _WA,
     '                            notify_telegram(safe_text(lambda: build_step_message(\n'
     '                                "DEGRADED", 5,\n'
     '                                (["no retry:',
     '                            (lambda *a: None)(safe_text(lambda: build_step_message(\n'
     '                                "DEGRADED", 5,\n'
     '                                (["no retry:', ("zero",)),
    ("M7_exhausted_stops_run", _WA,
     '"[WATCHER][HEALTH] Max training retries (%d) exhausted -- proceeding to Step 6",\n'
     '                                _max_retries\n'
     '                            )\n',
     '"[WATCHER][HEALTH] Max training retries (%d) exhausted -- proceeding to Step 6",\n'
     '                                _max_retries\n'
     '                            )\n'
     '                            break\n', ("zero",)),
    ("M8_retry_does_not_rerun_step5", _WA,
     "                            self.current_step = 5\n                            params = retry_params\n",
     "                            params = retry_params\n", ("one",)),
    ("M9_retry_counter_not_counted", _WA, "                            training_health_retries += 1\n",
     "                            pass\n", ("one",)),
    ("M10_retry_without_text", _WA,
     "                            notify_telegram(safe_text(lambda: build_step_message(\n"
     "                                \"DEGRADED\", 5, self._health_why(_health, results),",
     "                            (lambda *a: None)(safe_text(lambda: build_step_message(\n"
     "                                \"DEGRADED\", 5, self._health_why(_health, results),", ("one",)),
    # s109m (DEGRADED wording under 0)
    ("M11_zero_first_line_old", _WA, '"settings)"] if _retries_off else', '"settings)"] if False else',
     ("zero_text",)),
    ("M12_zero_changed_old", _WA, 'changed=("nothing (retries are off)" if _retries_off else',
     'changed=("nothing (retries are off)" if False else', ("zero_text",)),
    ("M13_zero_health_note_dropped", _WA, "self._health_why(_health, results, retries_off=_retries_off)",
     "self._health_why(_health, results)", ("zero_text",)),
    ("M14_zero_ruling_dropped", _WA, '"no retry: max_training_retries is 0 in watcher_policies.json (owner "\n'
     '                                  "ruling 2026-12-05, row R1-8: a retry re-runs Step 5 with the same "\n'
     '                                  "settings)"]',
     '"no retry: max_training_retries is 0 in watcher_policies.json"]', ("zero_text",)),
    ("M15_off_always", _WA, "_retries_off = _max_retries == 0", "_retries_off = True", ("golden",)),
    ("M16_off_below_max", _WA, "_retries_off = _max_retries == 0", "_retries_off = _max_retries <= 1",
     ("golden",)),
    ("M17_health_note_always", _WA, "if retries_off and h.get('action') == \"RETRY\" else \"\"",
     "if h.get('action') == \"RETRY\" else \"\"", ("golden",)),
    ("M18_health_note_any_action", _WA, "if retries_off and h.get('action') == \"RETRY\" else \"\"",
     "if retries_off or h.get('action') == \"SKIP_MODEL\" else \"\"", ("golden",)),
]
_CHECKS = {"shipped": None, "zero": check_zero, "one": check_one_retry,
           "zero_text": check_zero_text, "golden": check_golden}

_MOD_N = [0]


def _mutant_module(src):
    """Exec mutated watcher_agent source as a separate module (the real file and module are untouched)."""
    _MOD_N[0] += 1
    name = f"agents._r18_mutant_{_MOD_N[0]}"
    mod = types.ModuleType(name)
    mod.__file__ = WA_PATH
    mod.__package__ = "agents"
    sys.modules[name] = mod
    try:
        exec(compile(src, WA_PATH, "exec"), mod.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def _apply(text, old, new, name):
    assert text.count(old) == 1, f"{name}: pattern count {text.count(old)} (mutant NOT APPLIED)"
    out = text.replace(old, new)
    assert out != text
    return out


def test_mutant_patterns_present_once():
    """Every mutant pattern exists exactly once in the real source (a missing pattern is not 'killed')."""
    wa, pol = open(WA_PATH).read(), policy_text()
    for name, tgt, old, new, _ in MUTANTS:
        _apply(wa if tgt == _WA else pol, old, new, name)


def test_unmutated_copy_passes_same_checks(tmp_path, monkeypatch):
    """Base control: the exec'd copy of the unmutated source passes every check the mutants must fail."""
    Wm = _mutant_module(open(WA_PATH).read())
    check_shipped(policy_text())
    check_zero(Wm, tmp_path / "z", monkeypatch, policy_text())
    check_one_retry(Wm, tmp_path / "o", monkeypatch, policy_text(1))
    check_zero_text(Wm, tmp_path / "zt", monkeypatch, policy_text())
    check_golden(Wm, tmp_path / "g", monkeypatch, _pols(policy_text()))


@pytest.mark.parametrize("name,tgt,old,new,must_fail", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant_killed(tmp_path, monkeypatch, name, tgt, old, new, must_fail):
    wa_src = open(WA_PATH).read()
    pol0, pol1 = policy_text(), policy_text(1)
    if tgt == _WA:
        Wm = _mutant_module(_apply(wa_src, old, new, name))
    else:
        Wm = _mutant_module(wa_src)
        pol0 = _apply(pol0, old, new, name)
        # the 1-retry copy is derived from the shipped text; a policy mutant applies to it as well when present
        pol1 = pol1.replace(old, new) if pol1.count(old) == 1 else pol1
    for chk in must_fail:
        with monkeypatch.context() as mp:
            try:
                if chk == "shipped":
                    check_shipped(pol0)
                elif chk == "zero":
                    check_zero(Wm, tmp_path / chk, mp, pol0)
                elif chk == "zero_text":
                    check_zero_text(Wm, tmp_path / chk, mp, pol0)
                elif chk == "golden":
                    check_golden(Wm, tmp_path / chk, mp, _pols(pol0))
                else:
                    check_one_retry(Wm, tmp_path / chk, mp, pol1)
            except (AssertionError, RuntimeError, KeyError):
                continue
            pytest.fail(f"mutant {name} SURVIVED check '{chk}'")


def test_zz_show_captured():
    """Prints the captured texts (pytest -s); the report quotes this output."""
    for k, v in CAPTURED.items():
        print(f"\n===== {k} ({len(v)} chars) =====\n{v}")
    assert len(CAPTURED) >= 3
