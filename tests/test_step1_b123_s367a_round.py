"""s367a (owner 2026-12-14 08:53): the --config-file route gets the 2^31-2 ceiling.

"In d3: the --config-file route must use the same 2^31-2 ceiling (route it through
check_skip_bounds or the shared constant)". _b123_check_window_fields now uses the shared
_B123_SKIP_BOUND_MAX; _B123_SKIP_INT32_MAX stays the int32 cast limit."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import window_optimizer as wo  # noqa: E402

INT32_MAX = 2 ** 31 - 1
KERNEL_MAX = 2 ** 31 - 2
_PROBE = ROOT / "tests" / "attack_s332a" / "b123_s367a_config_file_probe.py"
_BASE = {"window_size": 256, "offset": 0, "forward_threshold": 0.5, "reverse_threshold": 0.5,
         "sessions": ["midday"]}


def test_constants_keep_their_meanings():
    assert wo._B123_SKIP_INT32_MAX == INT32_MAX          # the int32 cast limit, unchanged
    assert wo._B123_SKIP_BOUND_MAX == KERNEL_MAX         # the shared ceiling of both routes


@pytest.mark.parametrize("pair,rc,named", [
    ({"skip_min": 0, "skip_max": KERNEL_MAX}, 99, None),
    ({"skip_min": KERNEL_MAX, "skip_max": KERNEL_MAX}, 99, None),
    ({"skip_min": 0, "skip_max": INT32_MAX}, 1, "skip_max=2147483647"),
    ({"skip_min": INT32_MAX, "skip_max": INT32_MAX}, 1, "skip_min=2147483647"),
    ({"skip_min": 0, "skip_max": 2 ** 31}, 1, "skip_max=2147483648"),
    ({"skip_min": 2 ** 31, "skip_max": 2 ** 31}, 1, "skip_min=2147483648"),
    ({"skip_min": 0, "skip_max": 2 ** 32 + 5}, 1, "skip_max=4294967301"),
    ({"skip_min": 2 ** 32 + 5, "skip_max": 2 ** 32 + 5}, 1, "skip_min=4294967301"),
], ids=["0..2^31-2", "both_2^31-2", "max_2^31-1", "both_2^31-1", "max_2^31", "both_2^31",
        "max_2^32+5", "both_2^32+5"])
def test_config_file_pair_ceiling_by_subprocess(tmp_path, pair, rc, named):
    """window_optimizer.py main() --config-file, in a scratch cwd. The real run_with_config and
    _b123_check_window_fields run; everything past the check (the coordinator) is stubbed to exit
    99. rc 99 = passed on; rc 1 = IncompletePublishedSettingsError naming the field and 2147483646."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TFM_", "_RAMDISK_"))}
    env["CUDA_VISIBLE_DEVICES"] = ""
    p = subprocess.run([sys.executable, str(_PROBE), str(ROOT), str(tmp_path / "cwd"),
                        json.dumps({**_BASE, **pair})],
                       capture_output=True, text=True, env=env, timeout=300)
    out = p.stdout + p.stderr
    assert p.returncode == rc, out[-2000:]
    if rc == 99:
        assert "PROBE reached the coordinator past the --config-file check" in out, out[-2000:]
        assert f"Skip range: [{pair['skip_min']}, {pair['skip_max']}]" in out, out[-2000:]
    else:
        assert "IncompletePublishedSettingsError" in out and named in out, out[-2000:]
        assert f"from 0 to {KERNEL_MAX}" in out and "PROBE reached" not in out, out[-2000:]
