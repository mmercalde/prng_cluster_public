#!/usr/bin/env python3
"""
tests/test_s43r_ramdisk_dispatch_profile.py -- [s43r] ramdisk_preload.sh ramdisk_dispatch_config
under a RESOLVED rig profile (TFM_RIG_PROFILE unset = the map's default, here "proxmox").

The preload's node list holds endpoints (CT addresses); distributed_config.json holds the config
hostnames. A node whose ramdisk copies did not verify is named by its endpoint in
_RAMDISK_DOWN_NODES; ramdisk_dispatch_config must drop the matching CONFIG node, so the
dispatch set the real resolver builds from its output has no job target at that endpoint.
The item 4c and C1 harnesses run with TFM_RIG_PROFILE=config, where no mapping happens.

Real code: the real ramdisk_preload.sh (sourced; RAMDISK_BASE redirected to tmp, nothing under
/dev/shm is written, no ssh: only the dispatch function is called), the real step23_endpoints.py
and execution_set.py, the fleet fixture of tests/test_step23_runtree_endpoints_build.py.
Mutant: the endpoint -> config-hostname mapping line removed; the check must go red.

    CUDA_VISIBLE_DEVICES="" python3 -m pytest -q -p no:cacheprovider tests/test_s43r_ramdisk_dispatch_profile.py
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
import test_step23_runtree_endpoints_build as b   # noqa: E402  (fixture: _helper_tree, _env, RIG_*, CT_*)

BASE_LINE = 'RAMDISK_BASE="/dev/shm/prng"'
MAP_LINE = '    names |= {c for c, e in m.items() if e in down}\n'
DROP = ("_RAMDISK_NODE_LIST", "_RAMDISK_VERIFIED_NODES", "_RAMDISK_DOWN_NODES")


def _tree(tmp: Path, mutate=None) -> Path:
    t = b._helper_tree(tmp)
    src = (t / "ramdisk_preload.sh").read_text()
    assert src.count(BASE_LINE) == 1
    src = src.replace(BASE_LINE, f'RAMDISK_BASE="{tmp}/_ramdisk/prng"')
    if mutate:
        assert src.count(mutate[0]) == 1, "mutant anchor not found once"
        src = src.replace(*mutate)
    (t / "ramdisk_preload.sh").write_text(src)
    return t


def _dispatch(t: Path, down: str):
    env = {k: v for k, v in b._env().items() if k not in DROP}
    env["_RAMDISK_DOWN_NODES"] = down
    p = subprocess.run(["bash", "-c", "source ./ramdisk_preload.sh >/dev/null && "
                        "ramdisk_dispatch_config distributed_config.json step3_dispatch_nodes.json"],
                       cwd=t, env=env, capture_output=True, text=True)
    hosts = subprocess.run([sys.executable, "step23_endpoints.py", "hosts", "--config", "step3_dispatch_nodes.json"],
                           cwd=t, env={k: v for k, v in env.items() if k != "_RAMDISK_DOWN_NODES"},
                           capture_output=True, text=True)
    return p, hosts


def _check(t: Path):
    p, hosts = _dispatch(t, f" {b.CT_A}")
    assert p.returncode == 0 and p.stdout.strip() == "step3_dispatch_nodes.json", (p.returncode, p.stdout, p.stderr)
    assert f"ramdisk not verified on ['{b.CT_A}']" in p.stderr, p.stderr
    cfg = json.loads((t / "step3_dispatch_nodes.json").read_text())
    assert [n["hostname"] for n in cfg["nodes"]] == ["localhost", b.RIG_B], cfg["nodes"]
    assert cfg["ramdisk_dispatch"]["excluded_nodes"] == [b.CT_A], cfg["ramdisk_dispatch"]
    # the real resolver over the filtered config: no job target at the unverified endpoint
    assert hosts.returncode == 0 and hosts.stdout.split() == ["localhost", b.CT_B], (hosts.stdout, hosts.stderr)


def test_profile_mapped_unverified_endpoint_dropped(tmp_path):
    _check(_tree(tmp_path))


def test_mutant_no_endpoint_mapping_goes_red(tmp_path):
    """Without the mapping the config keeps RIG_A, so CT_A would still get jobs."""
    with pytest.raises(AssertionError, match=b.RIG_A.replace(".", r"\.")):
        _check(_tree(tmp_path, (MAP_LINE, "")))
