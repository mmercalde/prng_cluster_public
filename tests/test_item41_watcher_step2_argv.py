"""Item 41 dispatch checks with synthetic paths and intercepted child starts."""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agents import walk_forward_gate_apply as gate
from agents import watcher_agent as watcher


ROOT = Path(__file__).resolve().parents[1]
WATCHER_STEP2_ARGV_CHECK = "ITEM41_WATCHER_STEP2_ARGV"


class WatcherArgvMismatch(AssertionError):
    pass


def _watcher_child_argv(agent, step, params):
    class ChildStart(BaseException):
        """Stop at Popen before run_step can handle a child result."""

    def capture(cmd, **kwargs):
        raise ChildStart(list(cmd))

    with patch.object(subprocess, "Popen", capture):
        try:
            result = agent.run_step(step, params)
        except ChildStart as start:
            return start.args[0]
    raise WatcherArgvMismatch(f"{WATCHER_STEP2_ARGV_CHECK}: Step {step} did not reach Popen ({result!r})")


def check_watcher_step2_argv(config_path, binding_path, *, manifests_dir, bare_off=False):
    """Check WATCHER's Step 3 and Step 5 argv at the subprocess boundary."""
    agent = watcher.WatcherAgent.__new__(watcher.WatcherAgent)
    agent.config = SimpleNamespace(
        manifests_dir=str(manifests_dir),
        get_step_timeout_minutes=lambda step: 1,
    )
    agent._ensure_execution_set = lambda params: None
    agent._run_preflight_check = lambda step, params=None: (True, "argv check")
    agent._hand_down_rig_profile = lambda env, step: None

    mode = "off" if config_path is None else "on"
    if bare_off:
        params3, params5 = {}, {}
    else:
        # Exercise the gate's mapping with a synthetic config path and no blob reads.
        with patch.object(gate, "materialize_settings", return_value=config_path):
            overlays = gate.step_params_for(  # paths is unused by the materializer stub
                None, {"step2_apply": mode}, manifests_dir.parent,
            )
        params3, params5 = overlays[3], overlays[5]
        if mode == "on":
            # The binding comes from the Step 3 completion hook, outside step_params_for.
            params5 = {**params5, "step3_binding": str(binding_path)}

    with (patch.object(watcher, "_P05_DATASET_PARAM_KEYS", ()),
          patch.object(watcher, "check_output_freshness", return_value=(False, "argv check", False))):
        commands = {3: _watcher_child_argv(agent, 3, params3), 5: _watcher_child_argv(agent, 5, params5)}

    programs = {3: "run_step3_full_scoring.sh", 5: "meta_prediction_optimizer_anti_overfit.py"}
    problems = []
    for step in (3, 5):
        argv = commands[step]
        if argv[1:2] != [programs[step]]:
            problems.append(f"Step {step} {mode} started unexpected command {argv[:2]!r}")
        expected = {
            "--step2-apply": None if bare_off else mode,
            "--step2-config": config_path if step == 5 and mode == "on" else None,
        }
        if step == 5:
            expected["--step3-binding"] = str(binding_path) if mode == "on" else None
        else:
            expected["--config"] = config_path if mode == "on" else "optimal_scorer_config.json"
        for flag, value in expected.items():
            actual = [argv[i + 1] if i + 1 < len(argv) else None
                      for i, token in enumerate(argv) if token == flag]
            joined = [token.partition("=")[2] for token in argv if token.startswith(flag + "=")]
            # The Step 3 shell only parses the separate-token form.
            separate_only = step == 3 and mode == "on"
            if not separate_only:
                actual.extend(joined)
            if actual != ([] if value is None else [value]) or (separate_only and joined):
                wanted = "absent" if value is None else repr(value)
                problems.append(f"Step {step} {mode} {flag} expected {wanted}, got {actual!r}")
    if problems:
        raise WatcherArgvMismatch(f"{WATCHER_STEP2_ARGV_CHECK}: " + "; ".join(problems))


@pytest.fixture
def run_paths(tmp_path, monkeypatch):
    def prevent_dataset_access(*args, **kwargs):
        pytest.fail("argv probe reached dataset preflight")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(watcher, "p05_freeze_dataset", prevent_dataset_access)
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    for name in ("full_scoring.json", "reinforcement.json"):
        shutil.copyfile(ROOT / "agent_manifests" / name, manifests / name)
    return manifests, str(tmp_path / "case-config.json"), tmp_path / "case-step3-binding.json"


def test_main_off(run_paths):
    manifests, _, binding = run_paths
    check_watcher_step2_argv(None, binding, manifests_dir=manifests, bare_off=True)
    check_watcher_step2_argv(None, binding, manifests_dir=manifests)


def test_main_on(run_paths):
    manifests, config, binding = run_paths
    check_watcher_step2_argv(config, binding, manifests_dir=manifests)


@pytest.mark.parametrize("fault, step, flag", [
    ("wrong_program", 3, None),
    ("wrong_option", 3, "--config"),
    ("old_config", 3, "--config"),
    ("joined_config", 3, "--config"),
    ("joined_apply", 3, "--step2-apply"),
    ("drop_apply", 3, "--step2-apply"),
    ("apply_off", 3, "--step2-apply"),
    ("drop_binding", 5, "--step3-binding"),
    ("only_step5_wrong", 5, "--step2-config"),
])
def test_on_argv_planted_faults(run_paths, monkeypatch, fault, step, flag):
    manifests, config, binding = run_paths
    other_config = str(binding.parent / "other.json")
    expected, observed = {
        "wrong_program": (None, []),
        "wrong_option": (config, []),
        "old_config": (config, ["optimal_scorer_config.json"]),
        "joined_config": (config, []),
        "joined_apply": ("on", []),
        "drop_apply": ("on", []),
        "apply_off": ("on", ["off"]),
        "drop_binding": (str(binding), []),
        "only_step5_wrong": (config, [other_config]),
    }[fault]

    capture = _watcher_child_argv
    starts = []

    def capture_with_fault(agent, child_step, params):
        argv = capture(agent, child_step, params)
        starts.append(child_step)
        if child_step != step:
            return argv
        if fault == "wrong_program":
            argv[1] = str(binding.parent / "other-step.sh")
            return argv
        index = argv.index(flag)
        if fault == "wrong_option":
            argv[index:index + 2] = ["--step2-config", config]
        elif fault in {"joined_config", "joined_apply"}:
            argv[index:index + 2] = [f"{flag}={argv[index + 1]}"]
        else:
            argv[index:index + 2] = [flag, *observed] if observed else []
        return argv

    monkeypatch.setattr(sys.modules[__name__], "_watcher_child_argv", capture_with_fault)
    with pytest.raises(WatcherArgvMismatch) as failure:
        check_watcher_step2_argv(config, binding, manifests_dir=manifests)
    prefix = "ITEM41_WATCHER_STEP2_ARGV: "
    diagnostic = f"Step {step} on {flag} expected {expected!r}, got {observed!r}"
    assert str(failure.value).startswith(prefix)
    problems = str(failure.value).removeprefix(prefix).split("; ")
    if fault == "wrong_program":
        command = ["bash", str(binding.parent / "other-step.sh")]
        assert problems == [f"Step 3 on started unexpected command {command!r}"]
    elif fault == "wrong_option":
        assert problems == [f"Step 3 on --step2-config expected absent, got {[config]!r}", diagnostic]
    else:
        assert problems == [diagnostic]
    assert starts == [3, 5]


def test_no_child_command():
    agent = SimpleNamespace(run_step=lambda step, params: None)
    with pytest.raises(WatcherArgvMismatch, match=r"Step 3 did not reach Popen \(None\)"):
        _watcher_child_argv(agent, 3, {})


def test_off_rejects_joined_step5_config(run_paths, monkeypatch):
    manifests, config, binding = run_paths
    capture = _watcher_child_argv

    def capture_with_joined_config(agent, step, params):
        argv = capture(agent, step, params)
        if step == 5:
            argv.append(f"--step2-config={config}")
        return argv

    monkeypatch.setattr(sys.modules[__name__], "_watcher_child_argv", capture_with_joined_config)
    with pytest.raises(WatcherArgvMismatch) as failure:
        check_watcher_step2_argv(None, binding, manifests_dir=manifests)
    assert str(failure.value) == (
        f"ITEM41_WATCHER_STEP2_ARGV: Step 5 off --step2-config expected absent, got {[config]!r}"
    )


def test_on_rejects_repeated_step5_config(run_paths, monkeypatch):
    manifests, config, binding = run_paths
    capture = _watcher_child_argv

    def capture_with_repeated_config(agent, step, params):
        argv = capture(agent, step, params)
        if step == 5:
            argv.extend(["--step2-config", config])
        return argv

    monkeypatch.setattr(sys.modules[__name__], "_watcher_child_argv", capture_with_repeated_config)
    with pytest.raises(WatcherArgvMismatch) as failure:
        check_watcher_step2_argv(config, binding, manifests_dir=manifests)
    assert str(failure.value) == (
        f"ITEM41_WATCHER_STEP2_ARGV: Step 5 on --step2-config expected {config!r}, "
        f"got {[config, config]!r}"
    )
