"""s109b WATCHER fixes, run 1 (run06r1b) fix list rows R1-4, R1-5(c), R1-7 and TODO B21.

B21    watcher_policies.json training_diagnostics: grading_rules fixed, early_stop_round_base 1.
       Graded on the REAL archived reports of run06r1b (copied to tests/fixtures/run06r1b_20261205,
       renamed *.json.txt because *.json is git-ignored).
R1-5c  a Step 5 health retry changes a neural-net-only setting (dropout, LeakyReLU, normalization)
       only when the graded model is neural_net.
R1-7   the Step 5 retry LLM analysis is not started when config.use_llm is False (--no-llm).
R1-4   every WATCHER Telegram text names the run, the step and step name, the code's own reason,
       what changed and what WATCHER does next; a text when a step passes. Captured with a fake notifier.

Writes only under pytest's tmp_path (run with --basetemp inside the work folder). No GPU, no LLM,
no real Telegram: subprocess.Popen inside notify_telegram is replaced by a recorder.
"""
import contextlib
import glob
import io
import json
import os
import shutil
import sys
import types

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import training_health_check as thc  # noqa: E402
import agents.watcher_agent as W  # noqa: E402

FIX = os.path.join(REPO, "tests", "fixtures", "run06r1b_20261205")
FIX_DIAG = os.path.join(FIX, "diagnostics_outputs")
ATTEMPTS = {  # Step 5 dispatch id -> (compare summary written by that attempt, its winner_best_effort)
    "s5-20261206T040343Z-1807ef7d": ("compare_models_summary_S88_20261206_040347.json.txt", "catboost"),
    "s5-20261206T041624Z-a5082311": ("compare_models_summary_S88_20261206_041628.json.txt", "xgboost"),
    "s5-20261206T042800Z-31cd6cfe": ("compare_models_summary_S88_20261206_042804.json.txt", "neural_net"),
}
FAMILIES = ("catboost", "lightgbm", "neural_net", "xgboost")
LEGACY_TEXT = "Early stop ratio 0.00 (peaked at round 0/200)"


def _load(path):
    with open(path) as f:
        return json.load(f)


def repo_td_policy():
    return _load(os.path.join(REPO, "watcher_policies.json"))["training_diagnostics"]


# ════════════════════════════════════════════════════════════════════════════
# B21
# ════════════════════════════════════════════════════════════════════════════

def test_b21_policy_keys_on():
    td = repo_td_policy()
    assert td.get("grading_rules") == "fixed"
    assert td.get("early_stop_round_base") == 1
    s = thc._grading_settings(td)
    assert s["grading_rules"] == "fixed" and s["early_stop_round_base"] == 1


ARCHIVED = sorted(glob.glob(os.path.join(FIX_DIAG, "history", "*.json.txt")))


def test_b21_fixture_is_the_real_archive():
    # the three graded reports WATCHER archived in run06r1b (each said 'Early stop ratio 0.00')
    assert [os.path.basename(p) for p in ARCHIVED] == [
        "catboost_20261206_041529.json.txt", "catboost_20261206_042709.json.txt",
        "catboost_20261206_043843.json.txt"]
    for p in ARCHIVED:
        rec = _load(p)
        assert rec["watcher_severity"] == "critical"
        assert any(LEGACY_TEXT in i for i in rec["watcher_issues"])


@pytest.mark.parametrize("path", ARCHIVED, ids=[os.path.basename(p) for p in ARCHIVED])
def test_b21_archived_reports_no_longer_grade_0_00(path):
    report = _load(path)["diagnostics"]
    ts = report["training_summary"]
    pol = repo_td_policy()
    fixed = thc.grade_report(report, pol)
    legacy = thc.grade_report(report, dict(pol, grading_rules="legacy"))
    # control: today's legacy reads reproduce the run-1 text
    assert legacy["severity"] == "critical" and any(LEGACY_TEXT in i for i in legacy["issues"])
    # B21: the key the producer writes is read, base 1
    assert fixed["grading_rules"] == "fixed"
    assert not any("Early stop ratio 0.00" in i for i in fixed["issues"])
    assert not any("severe overfitting" in i for i in fixed["issues"])
    m = fixed["metrics"]
    assert m["best_round_key"] == "best_val_round" and m["best_round"] == ts["best_val_round"]
    assert m["early_stop_ratio"] == pytest.approx((ts["best_val_round"] + 1) / ts["rounds_captured"])
    assert fixed["severity"] == "ok"


@pytest.mark.parametrize("attempt", sorted(ATTEMPTS))
def test_b21_each_attempt_winner_graded_by_the_policy(attempt):
    """Per-attempt replay: the winner's own report from that attempt's dispatch dir."""
    summary, winner = ATTEMPTS[attempt]
    assert thc._winner_from_summary(_load(os.path.join(FIX_DIAG, summary))) == winner
    rep = _load(os.path.join(FIX_DIAG, attempt, f"cmp-{winner}", f"{winner}_diagnostics.json.txt"))
    g = thc.grade_report(rep, repo_td_policy())
    expected = {"catboost": "ok", "xgboost": "ok", "neural_net": "critical"}[winner]
    assert g["severity"] == expected, g["issues"]


def _stage_attempt(tmp_path, attempt, *, winner_override=None, last_written="catboost"):
    """A run dir with the repo policy and one attempt's family reports + compare pointer (CD-06)."""
    d = tmp_path / "run"
    dd = d / "diagnostics_outputs"
    dd.mkdir(parents=True)
    shutil.copy(os.path.join(REPO, "watcher_policies.json"), d / "watcher_policies.json")
    summary_name, _ = ATTEMPTS[attempt]
    if attempt == "s5-20261206T042800Z-31cd6cfe":
        ptr = _load(os.path.join(FIX_DIAG, "compare_models_summary_latest.json.txt"))  # real pointer
    else:
        # only the last attempt's pointer survives in the run tree; earlier attempts: their own
        # compare summary, stamped with the attempt's dispatch id (the field the pointer adds)
        ptr = dict(_load(os.path.join(FIX_DIAG, summary_name)), diagnostics_run_id=attempt)
    assert ptr["diagnostics_run_id"] == attempt
    if winner_override:
        ptr["winner_best_effort"] = dict(ptr["winner_best_effort"], model_type=winner_override)
    (dd / "compare_models_summary_latest.json").write_text(json.dumps(ptr))
    for m in FAMILIES:
        shutil.copy(os.path.join(FIX_DIAG, attempt, f"cmp-{m}", f"{m}_diagnostics.json.txt"),
                    dd / f"{m}_diagnostics.json")
    # the canonical file holds the last-written family (run 1: catboost every time)
    shutil.copy(dd / f"{last_written}_diagnostics.json", dd / "training_diagnostics.json")
    return d


@contextlib.contextmanager
def _cwd(p):
    old = os.getcwd()
    os.chdir(p)
    try:
        yield
    finally:
        os.chdir(old)


def test_b21_cd06_real_pointer_grades_winner_not_last_written(tmp_path):
    att = "s5-20261206T042800Z-31cd6cfe"
    run = _stage_attempt(tmp_path, att)
    with _cwd(run):
        h = thc.check_training_health(binding_run_id=att)
    assert h["grading_rules"] == "fixed"
    assert h["report_source"] == "compare_pointer_winner_report"
    assert h["model_type"] == "neural_net"            # winner_best_effort, not catboost
    assert h["report_path"].endswith("neural_net_diagnostics.json")
    assert set(h["per_family"]) == set(FAMILIES)
    assert h["severity"] == "critical" and h["action"] == "RETRY"   # 2/17 = 0.12 < 0.15
    # control: the legacy reads grade the last-written catboost with the run-1 text
    pol = _load(run / "watcher_policies.json")
    pol["training_diagnostics"]["grading_rules"] = "legacy"
    (run / "watcher_policies.json").write_text(json.dumps(pol))
    with _cwd(run):
        h2 = thc.check_training_health(binding_run_id=att)
    assert h2["model_type"] == "catboost" and any(LEGACY_TEXT in i for i in h2["issues"])


@pytest.mark.parametrize("override", ["xgboost", "lightgbm"])
def test_b21_cd06_follows_winner_best_effort(tmp_path, override):
    """Winner swapped in the pointer -> the graded report follows it (not file order, not mtime)."""
    att = "s5-20261206T042800Z-31cd6cfe"
    run = _stage_attempt(tmp_path, att, winner_override=override)
    with _cwd(run):
        h = thc.check_training_health(binding_run_id=att)
    assert h["model_type"] == override
    assert h["report_path"].endswith(f"{override}_diagnostics.json")


@pytest.mark.parametrize("attempt,winner,action", [
    ("s5-20261206T040343Z-1807ef7d", "catboost", "PROCEED_WITH_NOTE"),   # winner ok, a family not ok
    ("s5-20261206T041624Z-a5082311", "xgboost", "PROCEED_WITH_NOTE"),
])
def test_b21_cd06_attempts_1_2_would_have_proceeded(tmp_path, attempt, winner, action):
    run = _stage_attempt(tmp_path, attempt)
    with _cwd(run):
        h = thc.check_training_health(binding_run_id=attempt)
    assert h["model_type"] == winner and h["action"] == action, (h["severity"], h["issues"])


# ════════════════════════════════════════════════════════════════════════════
# WATCHER helpers
# ════════════════════════════════════════════════════════════════════════════

class TgRecorder:
    """Fake notifier: stands in for subprocess.Popen inside notify_telegram."""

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


def make_agent(tmp_path, use_llm=False):
    cfg = W.WatcherConfig(
        use_llm=False,
        manifests_dir=os.path.join(REPO, "agent_manifests"),
        history_file=str(tmp_path / "watcher_history.json"),
        log_file=str(tmp_path / "watcher_decisions.jsonl"),
        pid_file=str(tmp_path / "watcher_daemon.pid"),
        daemon_state_file=str(tmp_path / "daemon_state.json"),
        pending_approval_file=str(tmp_path / "pending_approval.json"),
        halt_file=str(tmp_path / "agent_halt"),
    )
    agent = W.WatcherAgent(cfg)
    agent.llm_lifecycle = None
    agent.llm_router = None
    agent.config.use_llm = use_llm
    return agent


def run_dir(tmp_path, name="run06r1b_20261205", policies=False):
    d = tmp_path / name
    (d / "diagnostics_outputs").mkdir(parents=True, exist_ok=True)
    if policies:  # [s109h] a run tree holds its own policy copy; pass texts follow its notifications.classes.info
        shutil.copy(os.path.join(REPO, "watcher_policies.json"), d / "watcher_policies.json")
    return d


OVERFIT_HEALTH = {"action": "RETRY", "severity": "critical", "model_type": "catboost",
                  "issues": ["WATCHER: Early stop ratio 0.00 (peaked at round 0/200) — severe overfitting"]}


# ════════════════════════════════════════════════════════════════════════════
# R1-5(c)
# ════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("family", ["catboost", "xgboost", "lightgbm", "unknown"])
def test_r15c_tree_winner_retry_does_not_touch_nn_settings(tmp_path, family):
    agent = make_agent(tmp_path)
    health = dict(OVERFIT_HEALTH, model_type=family,
                  issues=OVERFIT_HEALTH["issues"] + ["gradient spread 2000 (scaling)", "dead neuron 60%"])
    with _cwd(run_dir(tmp_path)):
        rp = agent._build_retry_params(health, {"trials": 20, "compare_models": True})
    assert rp == {"trials": 20, "compare_models": True}
    assert "dropout" in agent._last_retry_changed and "does not use it" in agent._last_retry_changed
    assert "no setting Step 5 reads changed" in agent._last_retry_changed


def test_r14_change_summary_single_model_mode(tmp_path):
    """compare_models off: a declared model_type change does reach Step 5 and is said so."""
    agent = make_agent(tmp_path)
    with _cwd(run_dir(tmp_path)):
        agent._build_retry_params(dict(OVERFIT_HEALTH, model_type="neural_net"), {"compare_models": False})
    assert "passed to Step 5: model_type (unset) -> 'catboost'" in agent._last_retry_changed
    assert "no setting Step 5 reads changed" not in agent._last_retry_changed


def test_r15c_nn_winner_retry_changes_nn_settings(tmp_path):
    agent = make_agent(tmp_path)
    health = dict(OVERFIT_HEALTH, model_type="neural_net",
                  issues=OVERFIT_HEALTH["issues"] + ["dead neuron 60%"])
    with _cwd(run_dir(tmp_path)):
        rp = agent._build_retry_params(health, {"trials": 20})
    assert rp["dropout"] == pytest.approx(0.4) and rp["use_leaky_relu"] is True
    assert rp["model_type"] == "catboost"          # the existing NN -> catboost switch is kept
    # honest about the Step 5 interface: model_type is declared, dropout is not (agent_manifests/reinforcement.json)
    # model_type is declared, but compare_models (manifest default true) trains all four families
    assert "passed to Step 5 but no effect (compare-models trains all four families): model_type" \
        in agent._last_retry_changed
    assert "no setting Step 5 reads changed" in agent._last_retry_changed
    assert "NOT passed to Step 5" in agent._last_retry_changed and "dropout" in agent._last_retry_changed


# ════════════════════════════════════════════════════════════════════════════
# R1-7
# ════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("use_llm,expected_calls", [(False, 0), (True, 1)])
def test_r17_retry_llm_gated_on_use_llm(tmp_path, monkeypatch, use_llm, expected_calls):
    calls = []

    def spy(**kw):
        calls.append(kw)
        return None

    monkeypatch.setattr(W, "LLM_DIAGNOSTICS_AVAILABLE", True)
    monkeypatch.setattr(W, "request_llm_diagnostics_analysis", spy, raising=False)
    agent = make_agent(tmp_path, use_llm=use_llm)
    d = run_dir(tmp_path)
    (d / "diagnostics_outputs" / "training_diagnostics.json").write_text("{}")
    with _cwd(d):
        agent._build_retry_params(dict(OVERFIT_HEALTH), {"trials": 20})
    assert len(calls) == expected_calls


def test_r17_main_no_llm_sets_use_llm_false():
    src = open(os.path.join(REPO, "agents", "watcher_agent.py")).read()
    assert "use_llm=not args.no_llm" in src


# ════════════════════════════════════════════════════════════════════════════
# R1-4: captured texts
# ════════════════════════════════════════════════════════════════════════════

CAPTURED = {}   # name -> text; printed by test_r14_zz_show_captured (run with -s to see them)

STEP2_TAIL = open(os.path.join(FIX, "step2_output_tail_run06r1.txt")).read()
STEP6_TAIL = open(os.path.join(FIX, "step6_output_tail_run06r1b.txt")).read()


def _common(text, step, run="run06r1b_20261205"):
    assert f"run {run}" in text
    assert f"Step {step}: {W.STEP_NAMES[step]}" in text
    assert "\nChanged: " in text and "\nNext: " in text
    assert len(text) <= W.TELEGRAM_MAX_CHARS < 4096


class _Done:
    def __init__(self, rc, out):
        self.returncode, self.stdout, self.stderr = rc, out, ""


def _run_step_to_dispatch(agent, step, stream_out, rc, monkeypatch):
    """Real run_step up to and through dispatch; the child is replaced by its real logged output.
    Stub boundary as tests/test_registry_ll_register.py _build_argv."""
    agent._ensure_execution_set = lambda p=None: object()
    agent._run_preflight_check = lambda s: (True, "s109b")
    agent._run_step_streaming = lambda cmd, s, t: _Done(rc, stream_out)
    agent._run_post_step_cleanup = lambda *a, **kw: None
    agent._find_results = lambda *a, **kw: {}
    agent.config.force_steps = set()
    monkeypatch.setattr(W, "check_output_freshness", lambda s: (False, "s109b: stale", False))
    monkeypatch.setattr(W, "p05_freeze_dataset", lambda run_label="watcher": types.SimpleNamespace(
        path="daily3.json", sha256="0" * 64, size=0, record_count=0, manifest_id="s109b"))
    monkeypatch.setattr(W, "p05_resolve_dataset_path", lambda p: str(p))
    import miner.dataset_authority as _ds
    for n, v in (("_active_execution_set", lambda: None), ("load_provisioning_nodes", lambda *a, **kw: []),
                 ("fleet_preflight", lambda *a, **kw: []),
                 ("resolve_absent_fleet_status", lambda *a, **kw: "NOT_APPLICABLE"),
                 ("default_provisioning_manifest_path", lambda *a, **kw: "<s109b>"),
                 ("write_run_provenance", lambda *a, **kw: None)):
        monkeypatch.setattr(_ds, n, v, raising=False)
    with _cwd(REPO), contextlib.redirect_stdout(io.StringIO()):
        return W.WatcherAgent.run_step(agent, step, {})


@pytest.mark.parametrize("step,tail,rc,needle", [
    (2, STEP2_TAIL, 4, "STEP2 SURVIVORS HASH MISMATCH: 75 trial results"),
    (6, STEP6_TAIL, 1, "STEP 6 REFUSED: the model's label history ends at draw 3892"),
], ids=["step2", "step6"])
def test_r14_run_step_failure_keeps_step_reason(tmp_path, monkeypatch, step, tail, rc, needle):
    agent = make_agent(tmp_path)
    res = _run_step_to_dispatch(agent, step, tail, rc, monkeypatch)
    assert res["success"] is False and res["return_code"] == rc
    assert res["error"] == ""                                   # stderr is merged: nothing there
    assert sum(needle in l for l in res["reason_lines"]) == 1, res["reason_lines"]
    assert len(res["reason_lines"]) == len(set(res["reason_lines"]))  # logged + printed copy kept once


def _drive(tmp_path, monkeypatch, tg, start, end, step_results, decisions=None, health=None,
           max_retries=2):
    """run_pipeline with run_step stubbed (returns the real failure dict shapes); real evaluate/
    execute/escalate unless `decisions` gives a decision per step."""
    agent = make_agent(tmp_path)
    agent._get_max_training_retries = lambda: max_retries
    agent._invalidate_step_freshness = lambda s: None
    agent.run_step = lambda step, params=None, **kw: dict(step_results(step))
    if decisions:
        orig_eval = agent.evaluate_results

        def ev(step, results, run_number=1):
            if step in decisions:
                d = W.AgentDecision(success_condition_met=True, confidence=0.9, reasoning=decisions[step],
                                    recommended_action="proceed", parse_method="fixture")
                return d, W.build_full_context(step=step, results=results, run_number=run_number,
                                               manifest_path=None)
            return orig_eval(step, results, run_number)
        agent.evaluate_results = ev
    hseq = list(health or [])
    monkeypatch.setattr(W, "check_training_health", lambda **kw: hseq.pop(0))
    monkeypatch.setattr(W, "TRAINING_HEALTH_CHECK_AVAILABLE", True)
    monkeypatch.setattr(W, "_why_on_health", lambda h, lg: None)
    monkeypatch.setattr(W, "reset_skip_registry", lambda m: None)
    monkeypatch.setattr(W, "check_safety", lambda: True)
    monkeypatch.setattr(W, "PROGRESS_DISPLAY_AVAILABLE", False)
    monkeypatch.setattr(W.time, "sleep", lambda s: None)
    d = run_dir(tmp_path, policies=True)
    with _cwd(d), contextlib.redirect_stdout(io.StringIO()):
        agent.run_pipeline(start_step=start, end_step=end)
    return agent


def test_r14_step_pass_text(tmp_path, monkeypatch, tg):
    _drive(tmp_path, monkeypatch, tg, 3, 4, lambda s: {"success": True},
           decisions={3: "fixture: outputs valid", 4: "fixture: outputs valid"})
    assert len(tg.texts) == 2
    t3, t4 = tg.texts
    _common(t3, 3)
    assert t3.startswith("[WATCHER][OK] run run06r1b_20261205")
    assert "Next: starting Step 4: " + W.STEP_NAMES[4] in t3 and "Changed: nothing" in t3
    _common(t4, 4)
    assert "this run's last step" in t4
    CAPTURED["step pass (Step 3)"] = t3


def test_r14_step2_fail_text(tmp_path, monkeypatch, tg):
    reason = W.step_reason_lines(STEP2_TAIL)
    agent = _drive(tmp_path, monkeypatch, tg, 2, 2,
                   lambda s: {"success": False, "return_code": 4, "error": "", "reason_lines": reason})
    assert len(tg.texts) == 1
    t = tg.texts[0]
    _common(t, 2)
    assert t.startswith("[WATCHER][CRITICAL][ACTION REQUIRED] run run06r1b_20261205")
    assert "Step's own words: ERROR: STEP2 SURVIVORS HASH MISMATCH: 75 trial results" in t
    assert "Step's own words: ERROR: 75 of 100 trials not collected" in t
    assert "Exit code: 4" in t
    assert "pipeline HALTED" in t and "--start-step 2" in t
    assert (tmp_path / "agent_halt").exists()
    CAPTURED["Step 2 fail"] = t


def test_r14_step6_refusal_text(tmp_path, monkeypatch, tg):
    reason = W.step_reason_lines(STEP6_TAIL)
    _drive(tmp_path, monkeypatch, tg, 6, 6,
           lambda s: {"success": False, "return_code": 1, "error": "", "reason_lines": reason})
    t = tg.texts[-1]
    _common(t, 6)
    assert t.count("STEP 6 REFUSED: the model's label history ends at draw 3892") == 1
    assert "Exit code: 1" in t and "--start-step 6" in t
    CAPTURED["Step 6 refusal"] = t


def _crit(model, ratio_text, best, rounds, rid):
    return {"action": "RETRY", "severity": "critical", "model_type": model, "grading_rules": "fixed",
            "report_source": "compare_pointer_winner_report",
            "issues": [f"WATCHER: Early stop ratio {ratio_text} (best best_val_round={best} of {rounds} "
                       f"rounds, base 1) — severe overfitting"],
            "metrics": {"early_stop_ratio": (best + 1) / rounds, "best_round": best,
                        "best_round_key": "best_val_round", "rounds_captured": rounds},
            "binding_run_id": rid}


def test_r14_step5_retry_and_exhausted_texts(tmp_path, monkeypatch, tg):
    rids = iter(["s5-A", "s5-B", "s5-C"])
    health = [_crit("neural_net", "0.12", 1, 17, "s5-A"), _crit("xgboost", "0.01", 0, 130, "s5-B"),
              _crit("xgboost", "0.01", 0, 130, "s5-C")]
    agent = _drive(tmp_path, monkeypatch, tg, 5, 5,
                   lambda s: {"success": True, "step5_run_id": next(rids)},
                   decisions={5: "fixture: outputs valid"}, health=health)
    assert len(tg.texts) == 3, tg.texts
    r1, r2, ex = tg.texts
    for t in (r1, r2, ex):
        _common(t, 5)
        assert t.startswith("[WATCHER][DEGRADED] run run06r1b_20261205")
        assert "Step 5 itself finished (exit 0)" in t
    assert "run id s5-A" in r1 and "graded model neural_net" in r1
    assert "best held-out round 1 of 17 captured" in r1
    assert "Early stop ratio 0.12" in r1
    assert "Retry 1/2" in r1 and "re-running Step 5 (retry 1 of 2)" in r1
    assert "proceeds to Step 6 with confidence REDUCED" in r1
    assert "passed to Step 5 but no effect (compare-models trains all four families): model_type (unset) -> 'catboost'" in r1
    assert "NOT passed to Step 5 (not declared in its manifest): dropout (unset) -> 0.4" in r1
    # retry 2: xgboost winner (attempt 3's real xgboost numbers), nothing NN-only changes
    assert "graded model xgboost" in r2 and "dropout (overfitting): not changed, xgboost does not use it" in r2
    assert "no setting Step 5 reads changed" in r2
    assert "Next: proceeding to Step 6" in ex and "confidence REDUCED" in ex
    assert "all 2 health retries used" in ex and "run id s5-C" in ex
    CAPTURED["Step 5 retry (1/2, NN winner)"] = r1
    CAPTURED["Step 5 retry (2/2, xgboost winner)"] = r2
    CAPTURED["Step 5 retries exhausted"] = ex


def test_r14_step5_pass_text(tmp_path, monkeypatch, tg):
    ok = {"action": "PROCEED_WITH_NOTE", "severity": "warning", "model_type": "catboost",
          "grading_rules": "fixed", "report_source": "compare_pointer_winner_report",
          "issues": ["[neural_net] WATCHER: Early stop ratio 0.06 (best best_val_round=0 of 16 rounds, "
                     "base 1) — severe overfitting"],
          "metrics": {"early_stop_ratio": 131 / 200, "best_round": 130, "best_round_key": "best_val_round",
                      "rounds_captured": 200}}
    _drive(tmp_path, monkeypatch, tg, 5, 5, lambda s: {"success": True, "step5_run_id": "s5-X"},
           decisions={5: "fixture"}, health=[ok])
    assert len(tg.texts) == 1
    t = tg.texts[0]
    _common(t, 5)
    assert t.startswith("[WATCHER][NOTE] run run06r1b_20261205")
    assert "graded model catboost" in t and "best held-out round 130 of 200" in t
    assert "this run's last step" in t
    CAPTURED["Step 5 pass (health NOTE)"] = t


def test_r14_every_text_named_and_capped(tmp_path, tg):
    with _cwd(run_dir(tmp_path)):
        W.notify_telegram("✅ WATCHER daemon started (PID 1)")
        W.notify_telegram("x" * 10000)
        W.notify_telegram(W.build_step_message("CRITICAL", 2, ["E" * 3000, "F" * 3000], "c", "n"))
    a, b, c = tg.texts
    assert a.startswith("[run run06r1b_20261205] ✅ WATCHER daemon started")
    assert len(b) <= W.TELEGRAM_MAX_CHARS and b.endswith("full text in the WATCHER log]")
    assert len(c) <= W.TELEGRAM_MAX_CHARS and c.count("run run06r1b_20261205") == 1


def test_r14_reason_lines_cut_and_limited():
    out = "\n".join(f"ERROR: line {i} " + "z" * 2000 for i in range(20))
    rl = W.step_reason_lines(out)
    assert len(rl) == W.TELEGRAM_REASON_LINES
    assert rl[-1].startswith("ERROR: line 19") and all(len(l) <= W.TELEGRAM_REASON_LINE_CHARS + 3 for l in rl)
    assert W.step_reason_lines("all good\nfinished\ndone") == ["all good", "finished", "done"]


def test_r14_zz_show_captured():
    """Prints the captured texts (pytest -s); the report quotes this output."""
    for k, v in CAPTURED.items():
        print(f"\n===== {k} ({len(v)} chars) =====\n{v}")
    assert len(CAPTURED) >= 6


def test_r14_text_build_failure_never_stops_watcher(tmp_path, monkeypatch, tg):
    """A builder that raises gives a short fallback text; a decision double without `reasoning`
    (tests/test_why_report_flags.py uses SimpleNamespace decisions) does not stop the pipeline."""
    with _cwd(run_dir(tmp_path)):
        W.notify_telegram(W.safe_text(lambda: 1 / 0))
    assert tg.texts[-1].startswith("[run run06r1b_20261205] [WATCHER] a notification text could not be built "
                                   "(ZeroDivisionError")
    agent = make_agent(tmp_path)
    agent.run_step = lambda step, params=None, **kw: {"success": True}
    agent.evaluate_results = lambda step, results, run_number=1: (
        types.SimpleNamespace(recommended_action="proceed", confidence=1.0), None)
    agent.execute_decision = lambda d, c: (setattr(agent, "current_step", agent.current_step + 1) or True)
    monkeypatch.setattr(W, "check_safety", lambda: True)
    monkeypatch.setattr(W, "PROGRESS_DISPLAY_AVAILABLE", False)
    monkeypatch.setattr(W.time, "sleep", lambda s: None)
    with _cwd(run_dir(tmp_path, policies=True)), contextlib.redirect_stdout(io.StringIO()):
        agent.run_pipeline(start_step=3, end_step=4)
    assert agent.current_step == 5
    assert "WATCHER evaluation: proceed (no reason given)" in tg.texts[-2]
    assert "Step 4: " + W.STEP_NAMES[4] in tg.texts[-1]
