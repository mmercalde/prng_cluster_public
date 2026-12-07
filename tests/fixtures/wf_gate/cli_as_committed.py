"""[s109t A6-1/A6-2] Test helper. The gate CLI now runs F5 (governed_config) before every mode
but --stop: its --config must be the committed gate config (utils.gate_reservation
.default_config_path()). In-process, gate tests stand their own config in for the committed one
with monkeypatch (e.g. tests/test_walk_forward_gate_blind.py `root`). A CLI child does not get
that patch; as_committed() gives it the same stand-in, in the child only. Production code has no
such hook: the child runs the real scripts/walk_forward_gate.py after the patch.
"""
from pathlib import Path

PRELUDE = (
    "import runpy, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
    "import utils.gate_reservation as g; c = Path(sys.argv[2]); "
    "g.default_config_path = lambda: c; "
    "sys.argv = sys.argv[3:]; runpy.run_path(sys.argv[0], run_name='__main__')")


def as_committed(cmd, committed):
    """cmd = [python, *interpreter flags, <...>/scripts/walk_forward_gate.py, *args] ->
    the same command, with `committed` standing in for the committed config in the child."""
    cmd = [str(c) for c in cmd]
    i = next(k for k, c in enumerate(cmd) if c.endswith("walk_forward_gate.py"))
    repo = str(Path(cmd[i]).resolve().parents[1])
    return cmd[:i] + ["-c", PRELUDE, repo, str(committed)] + cmd[i:]
