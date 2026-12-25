#!/usr/bin/env python3
"""proposal_s287a_watcher_tests.py -- PROPOSAL ONLY (s287a). Failing tests for two changes in hand-landed files
(agents/watcher_agent.py; scripts/owner_land.py:86-87) and one in chapter_13_triggers.py. Not in the package.
Each test states the behaviour the proposed change must have. All three are red on main f1fb8ca + s287a.

    CUDA_VISIBLE_DEVICES="" python3 -m pytest -q -p no:cacheprovider docs/drafts/one_dataset_b2_20261210/proposal_s287a_watcher_tests.py

P1 (Beta X-ONE-DATASET R1 Q7, WATCHER's command exit): run_pipeline ends with an outcome
   ({"success": False, "failed_step": n, ...} when a step did not proceed), and main()'s --run-pipeline branch
   exits non-zero on it (agents/watcher_agent.py:5520-5526). Today run_pipeline returns None at its end
   (:4539-4552) and main falls through to exit 0.
P2 (Q7, Chapter 13; already named in X-B109-LIMITS R1 request :141): execute_learning_loop
   (chapter_13_triggers.py:715-725) counts a run only when run_pipeline's outcome says it finished; no cooldown
   reset otherwise.
P3 (finding 3, freshness skip): run_step(3) does not skip as fresh when the run's histories are not the ones
   the earlier survivors_with_scores.json was built from (agents/watcher_agent.py:2587-2621; the history
   params are merged only after the skip, :2639-2650).
"""
import os
import sys
import time
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def test_p1_cli_passes_a_failed_pipeline_through(monkeypatch, tmp_path):
    import agents.watcher_agent as wa
    monkeypatch.chdir(tmp_path)

    class Fake:
        def __init__(self, config):
            self.config = config

        def run_pipeline(self, *a, **k):     # the outcome the proposed run_pipeline returns after Step 3 exit 3
            return {"success": False, "failed_step": 3, "return_code": 3}
    monkeypatch.setattr(wa, "WatcherAgent", Fake)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--start-step", "3", "--end-step", "3",
                                      "--no-llm"])
    with pytest.raises(SystemExit) as e:
        wa.main()
    assert e.value.code not in (0, None)


def test_p2_chapter13_does_not_count_a_failed_pipeline():
    import chapter_13_triggers as c
    saved = []
    cd = types.SimpleNamespace(last_retrain_at=None, runs_since_retrain=5, save=lambda: saved.append(1))
    w = types.SimpleNamespace(run_pipeline=lambda *a, **k: {"success": False, "failed_step": 3, "return_code": 3})
    me = types.SimpleNamespace(watcher_agent=w, cooldown=cd)
    assert c.Chapter13TriggerManager.execute_learning_loop(me, [3, 5, 6], None) is False
    assert saved == [] and cd.last_retrain_at is None and cd.runs_since_retrain == 5


def test_p3_step3_not_skipped_for_other_histories(monkeypatch, tmp_path):
    import agents.watcher_agent as wa
    root = tmp_path / "tree"
    (root / "agent_manifests").mkdir(parents=True)
    (root / "agent_manifests" / "full_scoring.json").write_bytes(
        (REPO / "agent_manifests" / "full_scoring.json").read_bytes())
    old = time.time() - 100
    for n in ("bidirectional_survivors_binary.npz", "optimal_scorer_config.json", "train_history.json",
              "holdout_history.json"):
        (root / n).write_text("[1]")
        os.utime(root / n, (old, old))
    (root / "survivors_with_scores.json").write_text("[]")            # an earlier result, newer than the inputs
    other = tmp_path / "cycle"
    other.mkdir()
    for n in ("train_history.json", "holdout_history.json"):
        (other / n).write_text("[2]")                                 # this run's histories: other bytes
    monkeypatch.setattr(wa, "REPO_ROOT", str(root))
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.config = types.SimpleNamespace(force_steps=set(), manifests_dir=str(root / "agent_manifests"))
    monkeypatch.setattr(agent, "_ensure_execution_set", lambda params: None, raising=False)
    monkeypatch.setattr(agent, "_run_preflight_check", lambda step, params=None: (True, "stub"), raising=False)
    real_fresh, asked = wa.check_output_freshness, []
    monkeypatch.setattr(wa, "check_output_freshness", lambda s: asked.append(s) or real_fresh(s))
    ran = []
    monkeypatch.setattr(wa.subprocess, "Popen", lambda *a, **k: ran.append(a) or (_ for _ in ()).throw(
        RuntimeError("dispatch reached (the proposed behaviour); stopped here")))
    try:
        res = agent.run_step(3, {"train_history": str(other / "train_history.json"),
                                 "holdout_history": str(other / "holdout_history.json")})
    except RuntimeError:
        res = {"dispatched": True}
    except Exception as e:                    # anything past the skip decision counts as "not skipped"
        res = {"past_the_skip": type(e).__name__}
    assert asked == [3], "the run never reached the freshness decision: the fixture proves nothing"
    assert not (isinstance(res, dict) and res.get("skipped")), res
