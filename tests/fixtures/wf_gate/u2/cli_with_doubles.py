#!/usr/bin/env python3
"""Runs scripts/walk_forward_gate.py main() with the U2 test doubles installed (tests only)."""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402

harness.load_gate()
# [s104a owner F5] tests only: the sandbox config stands in for the committed one in this process
# (harness.cli sets the variable; the production CLI has no such route)
_committed = __import__("os").environ.get("WF_GATE_U2_COMMITTED_CONFIG")
_gr = sys.modules.get("utils.gate_reservation")
if _committed and _gr is not None and hasattr(_gr, "default_config_path"):
    _gr.default_config_path = lambda: Path(_committed)
spec = importlib.util.spec_from_file_location("wfg_cli", str(harness.REPO / "scripts" / "walk_forward_gate.py"))
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)
sys.exit(cli.main(sys.argv[1:]))
