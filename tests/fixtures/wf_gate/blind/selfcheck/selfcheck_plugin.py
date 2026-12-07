"""pytest plugin: run the blind tests against T's reference doubles (self-check of the tests only).

Usage (from the repo root):
  PYTHONPATH=tests/fixtures/wf_gate/blind/selfcheck python -m pytest -p selfcheck_plugin \
      tests/test_walk_forward_gate_blind.py -k "io_ or G25f_write or reservation or G11 or G14_ or date_session or Q3_ or check_dataset or check_range or G13_"
Never used by the lead's proof. It registers the doubles under the unit module names in sys.modules
for this pytest process only, and points SHIPPED_CFG at a reference config written here.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def pytest_configure(config):
    _load("agents.walk_forward_gate_io", "ref_io.py")
    r = _load("utils.gate_reservation", "ref_reservation.py")
    sys.modules["utils.search_horizon"] = r
    os.environ["WF_GATE_BLIND_SELFCHECK_DIR"] = str(HERE)
    cfg = {"schema": "tfm.gate.config.v1",
           "slices": {"A": {"start": 4402, "end": 9428, "state": "active"},
                      "B": {"start": 9428, "end": 14453, "state": "sealed"}},
           "reservation": {"dataset_sha256": "a" * 64, "record_count": 18068,
                           "date_session_map_sha256": "b" * 64},
           "reservation_dataset_match": "sha_or_key_prefix"}
    out = Path(os.environ.get("WF_GATE_BLIND_ROOT", str(Path.home() / ".cache" / "tfm_wf_gate_blind")))
    out.mkdir(parents=True, exist_ok=True)
    f = out / "selfcheck_shipped_cfg.json"
    f.write_text(json.dumps(cfg))
    os.environ["WF_GATE_BLIND_SHIPPED_CFG"] = str(f)
