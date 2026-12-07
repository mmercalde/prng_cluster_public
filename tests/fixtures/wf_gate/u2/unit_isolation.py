"""[s99f4 H-1] Several gate test files in one pytest process.

U2's harness (harness.install) puts doubles of other units' modules (U3 apply, U4 reservation,
horizon, Step 2 provenance) into sys.modules, once per process. A test file that tests the REAL
units must not pick those up because another file was collected first. Such a file binds its
modules with real(name) and imports the autouse fixture `real_units`, which puts the real
modules in sys.modules (and on their package) for each test; monkeypatch restores the previous
entries after the test, so the harness files still see their doubles. Run alone, a file gets
exactly the modules it got before (real() returns the module already imported).
"""
import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
DOUBLES = HERE / "doubles"
UNITS = ("agents.walk_forward_gate_io", "agents.walk_forward_gate_apply",
         "utils.gate_reservation", "utils.search_horizon", "utils.step2_provenance")
_REAL = {}


def _is_double(mod):
    f = getattr(mod, "__file__", None)
    return bool(f) and Path(f).resolve().parent == DOUBLES


def real(name):
    """The tree's real module for `name`, loaded once, whatever the harness installed."""
    if name in _REAL:
        return _REAL[name]
    cur = sys.modules.get(name)
    if cur is not None and not _is_double(cur):
        mod = cur
    elif cur is None:
        mod = importlib.import_module(name)
    else:                                       # a double is installed: load the real file beside it
        spec = importlib.util.spec_from_file_location(name, str(REPO / (name.replace(".", "/") + ".py")))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod                 # the module may look itself up while it executes
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.modules[name] = cur             # the harness's double stays where it was
    _REAL[name] = mod
    return mod


@pytest.fixture(autouse=True)
def real_units(monkeypatch):
    for name in UNITS:
        mod = real(name)
        pkg, _, leaf = name.rpartition(".")
        monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.setattr(importlib.import_module(pkg), leaf, mod, raising=False)
    yield
