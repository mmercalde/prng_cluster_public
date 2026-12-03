"""s36a: Step 2-3 faults B16 (main-tree coupling) and O-6 (addresses).

CPU only. Temp dirs, fake nodes, no ssh: every subprocess call that would reach
a remote node is replaced by a recorder, and the only real child process is a
stub `distributed_worker.py` inside a temp "run tree".

B16: scripts_coordinator.py --local-tree launch makes localhost jobs read and
     write in the launch tree; remote nodes keep their configured path; started
     from the main tree (or in the default 'config' mode) the commands are the
     same as at HEAD_REF (d6b4235, the pre-batch main).
O-6: step23_endpoints.py + scripts_coordinator.py + ramdisk_preload.sh resolve
     node endpoints through execution_set.resolve_execution_set /
     filter_config_nodes when TFM_RIG_PROFILE (or --rig-profile) is given; ROCm
     detection survives the re-point; with nothing given the config is used
     unchanged.
Each fix has a mutant that must turn its check red.
"""

import importlib.util
import logging
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import execution_set  # noqa: E402
import scripts_coordinator as sc  # noqa: E402
import step23_endpoints as s23  # noqa: E402

LEGACY_MAIN = "/home/michael/distributed_prng_analysis"   # string only; never touched
RIG_A, RIG_B = "192.168.3.120", "192.168.3.154"           # in sc.ROCM_HOSTNAMES
CT_A, CT_B = "192.168.3.122", "192.168.3.156"             # CT100 endpoints (not in the list)
HEAD_REF = "d6b4235"   # pre-batch main: the Step 2-3 batch landed at 2b71e40/71fc169, so HEAD no
                       # longer is the start state the B16-unchanged check compares against


# --------------------------------------------------------------------------- fixtures

@pytest.fixture(autouse=True)
def _clean_set():
    execution_set.clear_execution_set()
    yield
    execution_set.clear_execution_set()


@pytest.fixture
def no_ssh(monkeypatch):
    """Record every subprocess.run the coordinator makes; refuse ssh/scp outright."""
    calls = []
    real = subprocess.run

    def fake(cmd, *a, **kw):
        calls.append(cmd)
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] in ("ssh", "scp"):
            raise AssertionError(f"test attempted a remote call: {cmd}")
        return real(cmd, *a, **kw)

    monkeypatch.setattr(sc.subprocess, "run", fake)
    return calls


def _node(host, path, py="/usr/bin/python3", gpus=1, env=None):
    return {"hostname": host, "username": "michael", "gpu_count": gpus,
            "gpu_type": "fake", "script_path": path,
            "python_env": env or py, "max_concurrent_script_jobs": gpus}


def _write(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))
    return p


def _fleet(tmp: Path, local_path: str, remote_path: str = None):
    """distributed_config.json + rig_profiles_config.json for localhost + two rigs."""
    remote_path = remote_path or local_path
    cfg = _write(tmp / "distributed_config.json", {"nodes": [
        _node("localhost", local_path, py=sys.executable),
        _node(RIG_A, remote_path, env="/home/michael/rocm_env/bin/python", gpus=2),
        _node(RIG_B, remote_path, env="/home/michael/rocm_env/bin/python", gpus=2),
    ]})
    pmap = _write(tmp / "rig_profiles_config.json", {
        "manifest_schema_version": 1, "default_profile": "proxmox",
        "profiles": ["baremetal", "proxmox"],
        "nodes": [
            {"node_id": "localhost", "config_hostname": "localhost",
             "worker_hostname": socket.gethostname(), "local": True, "ssh_user": "michael",
             "endpoints": {"baremetal": "localhost", "proxmox": "localhost"}},
            {"node_id": "rigA", "config_hostname": RIG_A, "worker_hostname": "rigA",
             "local": False, "ssh_user": "michael",
             "endpoints": {"baremetal": RIG_A, "proxmox": CT_A}},
            {"node_id": "rigB", "config_hostname": RIG_B, "worker_hostname": "rigB",
             "local": False, "ssh_user": "michael",
             "endpoints": {"baremetal": RIG_B, "proxmox": CT_B}},
        ]})
    return cfg, pmap


def _resolve(tmp, cfg, pmap, request):
    return s23.resolve_for_steps23(
        request, consumer="test", fleet_config_path=str(cfg),
        profile_map_path=str(pmap),
        provisioning_manifest_path=str(tmp / "no_such_provisioning.json"),
        repo_root=str(tmp))


STUB_WORKER = r'''
import json, sys
job = json.load(open(sys.argv[1]))
a = job["args"]
chunk = a[a.index("--chunk-file") + 1]
out = a[a.index("--output-file") + 1]
rows = json.load(open(chunk))
import os
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump([{"seed": r, "src": chunk} for r in rows], open(out, "w"))
'''


def _step3_jobs(path: Path, base: str, n=1):
    """Jobs shaped like generate_step3_scoring_jobs.py:239-242 (paths under `base`)."""
    jobs = []
    for i in range(n):
        jobs.append({
            "job_id": f"full_scoring_{i:04d}",
            "script": "full_scoring_worker.py",
            "args": ["--chunk-file", f"{base}/scoring_chunks/chunk_{i:04d}.json",
                     "--train-history", f"/dev/shm/prng/step3/train_history.json",
                     "--output-file", f"{base}/full_scoring_results/chunk_{i:04d}.json"],
            "expected_output": f"full_scoring_results/chunk_{i:04d}.json",
            "chunk_file": f"scoring_chunks/chunk_{i:04d}.json",
            "timeout": 120,
        })
    return _write(path, jobs)


def _trees(tmp: Path):
    main, run = tmp / "main", tmp / "run"
    for t, rows in ((main, [111]), (run, [222])):
        (t / "scoring_chunks").mkdir(parents=True)
        _write(t / "scoring_chunks" / "chunk_0000.json", rows)
        (t / "distributed_worker.py").write_text(STUB_WORKER)
    return main, run


def _coord(cfg, jobs, **kw):
    c = sc.ScriptsCoordinator(config_file=str(cfg), jobs_file=str(jobs), max_retries=0, **kw)
    c.load_config()
    c.load_jobs()
    return c


def _by_host(c):
    return {n.hostname: n for n in c.nodes}


# --------------------------------------------------------------------------- B16

def check_b16_run_tree(tmp, monkeypatch, no_ssh, **kw):
    """Run one localhost job end to end from the run tree, with the coordinator's
    defaults (local_tree 'auto', job base = the config's localhost path) unless kw
    says otherwise; return (main, run, coordinator)."""
    main, run = _trees(tmp)
    cfg = _write(tmp / "local_only_config.json",
                 {"nodes": [_node("localhost", str(main), py=sys.executable)]})
    jobs = _step3_jobs(run / "scoring_jobs.json", str(main))
    monkeypatch.chdir(run)
    monkeypatch.setattr(sc, "STAGGER_LOCALHOST", 0.0)
    c = sc.ScriptsCoordinator(config_file=str(cfg), jobs_file=str(jobs), max_retries=0, **kw)
    res = c.run()
    out = run / c.output_dir / "chunk_0000.json"
    assert res["successful"] == 1, res
    assert out.exists(), f"no output in the run tree at {out}"
    rows = json.loads(out.read_text())
    assert rows[0]["seed"] == 222, f"localhost read the main tree's chunk: {rows}"
    assert rows[0]["src"].startswith(str(run)), rows
    assert (run / c.output_dir / "scripts_run_manifest.json").exists()
    assert not (main / "full_scoring_results").exists(), "wrote into the main tree"
    return main, run, c


def test_b16_localhost_reads_and_writes_launch_tree(tmp_path, monkeypatch, no_ssh):
    check_b16_run_tree(tmp_path, monkeypatch, no_ssh)                     # defaults (auto)


def test_b16_explicit_launch(tmp_path, monkeypatch, no_ssh):
    check_b16_run_tree(tmp_path, monkeypatch, no_ssh, local_tree="launch",
                       job_base=str(tmp_path / "main"))


def test_b16_config_mode_is_the_old_coupling(tmp_path, monkeypatch, no_ssh):
    """'config' keeps the fault (localhost runs in the configured tree): the check goes red.
    The configured tree here is a temp "main", so nothing real is touched."""
    with pytest.raises(AssertionError):
        check_b16_run_tree(tmp_path, monkeypatch, no_ssh, local_tree="config")


def test_b16_remote_keeps_configured_path(tmp_path, monkeypatch, no_ssh):
    main, run = _trees(tmp_path)
    remote_tree = "/srv/remote_tree"
    cfg, _ = _fleet(tmp_path, str(main), remote_path=remote_tree)
    jobs = _step3_jobs(run / "scoring_jobs.json", remote_tree)   # run_step3: --remote-base-path REMOTE_BASE
    monkeypatch.chdir(run)
    c = _coord(cfg, jobs, local_tree="launch", job_base=remote_tree)
    h = _by_host(c)
    job = c.jobs[0]
    loc = c._build_command(h["localhost"], job, 0)
    rem = c._build_command(h[RIG_A], job, 0)
    assert f"cd '{run}'" in loc and f"{run}/scoring_chunks/chunk_0000.json" in loc
    assert remote_tree not in loc
    assert f"cd '{remote_tree}'" in rem and f"{remote_tree}/scoring_chunks/chunk_0000.json" in rem
    assert f"{remote_tree}/full_scoring_results/{c.run_id}/chunk_0000.json" in rem
    assert str(run) not in rem


def _head_module(tmp: Path):
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{HEAD_REF}:scripts_coordinator.py"],
                         check=True, capture_output=True, text=True).stdout
    p = tmp / "head_scripts_coordinator.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("head_scripts_coordinator", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_b16_unchanged_against_head(tmp_path, monkeypatch, no_ssh):
    """'config' mode, and 'launch' started from the main tree, build HEAD's commands."""
    head = _head_module(tmp_path)
    cfg, _ = _fleet(tmp_path, LEGACY_MAIN)            # the committed config's paths, as strings
    jobs = _step3_jobs(tmp_path / "scoring_jobs.json", LEGACY_MAIN, n=2)

    def cmds(mod, **kw):
        c = mod.ScriptsCoordinator(config_file=str(cfg), jobs_file=str(jobs), **kw)
        c.run_id, c.output_dir = "full_scoring_results_X", "full_scoring_results/full_scoring_results_X"
        c.load_config()
        c.load_jobs()
        return [c._build_command(n, j, 0) for n in c.nodes for j in c.jobs], \
               [(n.hostname, n.script_path, n.is_rocm) for n in c.nodes]

    want = cmds(head)
    assert cmds(sc, local_tree="config") == want
    want_p = cmds(head, preserve_paths=True)
    assert cmds(sc, preserve_paths=True) == want_p                  # auto -> config (Step 2)
    monkeypatch.chdir(tmp_path)                                     # not a TFM tree
    assert cmds(sc) == want                                         # auto -> config
    fake_main = tmp_path / "fake_main"
    fake_main.mkdir()
    (fake_main / "distributed_worker.py").write_text("")
    (tmp_path / "f2").mkdir()
    cfg2, _ = _fleet(tmp_path / "f2", str(fake_main))
    jobs2 = _step3_jobs(tmp_path / "jobs2.json", str(fake_main), n=2)
    monkeypatch.chdir(fake_main)                      # launch from the main tree itself

    def cmds2(**kw):
        c = sc.ScriptsCoordinator(config_file=str(cfg2), jobs_file=str(jobs2), **kw)
        c.run_id, c.output_dir = "R", "full_scoring_results/R"
        c.load_config()
        c.load_jobs()
        return [c._build_command(n, j, 0) for n in c.nodes for j in c.jobs]

    assert cmds2(local_tree="launch", job_base=str(fake_main)) == cmds2(local_tree="config")
    assert cmds2() == cmds2(local_tree="config")                     # auto from the main tree


def test_b16_launch_outside_a_tree_refuses(tmp_path, monkeypatch):
    cfg = _write(tmp_path / "c.json", {"nodes": [_node("localhost", "/x")]})
    jobs = _step3_jobs(tmp_path / "j.json", "/x")
    monkeypatch.chdir(tmp_path)                       # no distributed_worker.py here
    c = sc.ScriptsCoordinator(config_file=str(cfg), jobs_file=str(jobs), local_tree="launch")
    with pytest.raises(sc.LocalTreeError):
        c.load_config()


def _mutant_identity_map(self, node, value):
    return value


def _mutant_restore_config_path(orig):
    def load_config(self):
        nodes = orig(self)
        cfg = json.load(open(self.config_file))["nodes"]
        for n, d in zip(nodes, cfg):
            n.script_path = d["script_path"]
        return nodes
    return load_config


@pytest.mark.parametrize("mutant", ["identity_map", "localhost_cwd_config"])
def test_b16_mutants_turn_red(tmp_path, monkeypatch, no_ssh, mutant):
    kw = {}
    if mutant == "identity_map":
        monkeypatch.setattr(sc.ScriptsCoordinator, "_map_path_for_node", _mutant_identity_map)
        # [s42a W5b] the refusal now stops this mutant before any job runs; the override
        # lets the job run so the B16 output check itself is what goes red.
        with pytest.raises(sc.LocalTreeError):
            check_b16_run_tree(tmp_path / "refused", monkeypatch, no_ssh)
        kw = {"allow_unmapped_local_paths": True}
    else:
        monkeypatch.setattr(sc.ScriptsCoordinator, "load_config",
                            _mutant_restore_config_path(sc.ScriptsCoordinator.load_config))
    with pytest.raises(AssertionError):
        check_b16_run_tree(tmp_path, monkeypatch, no_ssh, **kw)
    # the mutant may have written into the fake main tree: that is a temp dir, by design


# --------------------------------------------------------------------------- O-6

def test_o6_requested_profile_sources():
    # [s42a] nothing set = "default" (follow the map); only "config" = no set
    assert s23.requested_profile(None, env={}) == "default"
    assert s23.requested_profile(None, env={"TFM_RIG_PROFILE": " "}) == "default"
    assert s23.requested_profile(None, env={"TFM_RIG_PROFILE": "default"}) == "default"
    assert s23.requested_profile(None, env={"TFM_RIG_PROFILE": "config"}) is None
    assert s23.requested_profile("config", env={"TFM_RIG_PROFILE": "proxmox"}) is None
    assert s23.requested_profile("baremetal", env={"TFM_RIG_PROFILE": "proxmox"}) == "baremetal"
    assert s23.requested_profile("baremetal", env={"TFM_RIG_PROFILE": "config"}) == "baremetal"


def check_o6_repointed(tmp, request, expect):
    cfg, pmap = _fleet(tmp, LEGACY_MAIN)
    rs = _resolve(tmp, cfg, pmap, request)
    jobs = _step3_jobs(tmp / "jobs.json", LEGACY_MAIN)
    c = _coord(cfg, jobs, resolved_set=rs)
    h = _by_host(c)
    assert sorted(h) == sorted(["localhost"] + expect), sorted(h)
    for ep, cfg_host in zip(expect, (RIG_A, RIG_B)):
        assert h[ep].config_hostname == cfg_host
        assert h[ep].is_rocm, f"{ep} lost ROCm detection"
        cmd = c._build_command(h[ep], c.jobs[0], 3)
        assert "HSA_OVERRIDE_GFX_VERSION=10.3.0" in cmd and "HIP_VISIBLE_DEVICES=3" in cmd
    assert not h["localhost"].is_rocm
    return c


def test_o6_default_profile_is_the_maps(tmp_path):
    c = check_o6_repointed(tmp_path, "default", [CT_A, CT_B])
    assert c.resolved_set.rig_profile == "proxmox"


def test_o6_explicit_profiles(tmp_path):
    for sub, prof, want in (("a", "proxmox", [CT_A, CT_B]), ("b", "baremetal", [RIG_A, RIG_B])):
        execution_set.clear_execution_set()
        (tmp_path / sub).mkdir()
        check_o6_repointed(tmp_path / sub, prof, want)


def test_o6_same_resolver_as_watcher(tmp_path):
    """Steps 2-3 'default' == what WATCHER resolves with no rig_profile (watcher_agent.py:1971-1977)."""
    cfg, pmap = _fleet(tmp_path, LEGACY_MAIN)
    mine = _resolve(tmp_path, cfg, pmap, "default")
    watcher_like = execution_set.resolve_execution_set(
        backend="legacy", invoked_by="watcher_agent.run_step", rig_profile=None,
        declared_nodes=None, admission_count=None, config_path=str(cfg),
        profile_map_path=str(pmap),
        provisioning_manifest_path=str(tmp_path / "no_such_provisioning.json"))
    assert mine.set_id() == watcher_like.set_id()
    assert mine.endpoints() == watcher_like.endpoints()


def test_o6_no_profile_unchanged(tmp_path):
    cfg, _ = _fleet(tmp_path, LEGACY_MAIN)
    jobs = _step3_jobs(tmp_path / "jobs.json", LEGACY_MAIN)
    c = _coord(cfg, jobs)
    assert [n.hostname for n in c.nodes] == ["localhost", RIG_A, RIG_B]
    assert [n.is_rocm for n in c.nodes] == [False, True, True]
    assert execution_set._peek_execution_set() is None      # nothing frozen


def test_o6_unknown_profile_fails_closed(tmp_path):
    cfg, pmap = _fleet(tmp_path, LEGACY_MAIN)
    with pytest.raises(s23.Step23EndpointError):
        _resolve(tmp_path, cfg, pmap, "nonesuch")


@pytest.mark.parametrize("mutant", ["no_repoint", "rocm_by_hostname_only"])
def test_o6_mutants_turn_red(tmp_path, monkeypatch, mutant):
    if mutant == "no_repoint":
        monkeypatch.setattr(s23, "repoint",
                            lambda nodes, rs, consumer: [(dict(n), n["hostname"]) for n in nodes])
    else:
        monkeypatch.setattr(sc.NodeConfig, "is_rocm",
                            property(lambda self: self.hostname in sc.ROCM_HOSTNAMES))
    with pytest.raises(AssertionError):
        check_o6_repointed(tmp_path, "default", [CT_A, CT_B])


def _helper_tree(tmp: Path):
    """A temp tree holding copies of the helper and resolver plus the fake fleet files."""
    for f in ("step23_endpoints.py", "execution_set.py", "ramdisk_preload.sh"):
        (tmp / f).write_text((REPO / f).read_text())
    # script_path = the temp tree itself: a coordinator started here (any --local-tree
    # mode) can only make directories inside tmp, never in a real checkout.
    _fleet(tmp, str(tmp))
    return tmp


def _env(**extra):
    e = {k: v for k, v in os.environ.items()
         if k not in ("TFM_RIG_PROFILE", "_RAMDISK_NODES_CACHED", "_RAMDISK_CLUSTER_NODES",
                      "TFM_RIG_SET_ID")}                                   # [s45f H1]
    e.update(extra)
    return e


def test_o6_helper_cli(tmp_path):
    t = _helper_tree(tmp_path)
    run = lambda what, **env: subprocess.run(
        [sys.executable, "step23_endpoints.py", what], cwd=t, env=_env(**env),
        capture_output=True, text=True)
    assert run("remote-hosts").stdout.split() == [CT_A, CT_B]                 # [s42a] unset = default
    assert run("remote-hosts", TFM_RIG_PROFILE="config").stdout.split() == [RIG_A, RIG_B]
    assert run("remote-hosts", TFM_RIG_PROFILE="default").stdout.split() == [CT_A, CT_B]
    assert run("hosts", TFM_RIG_PROFILE="baremetal").stdout.split() == ["localhost", RIG_A, RIG_B]
    assert run("map", TFM_RIG_PROFILE="default").stdout.split() == \
        ["localhost", "localhost", RIG_A, CT_A, RIG_B, CT_B]
    bad = run("hosts", TFM_RIG_PROFILE="nonesuch")
    assert bad.returncode == 2 and bad.stdout == ""


def test_o6_ramdisk_preload_node_list(tmp_path):
    """Sourcing ramdisk_preload.sh only sets variables; nothing under /dev/shm is written."""
    t = _helper_tree(tmp_path)
    show = 'source ./ramdisk_preload.sh && echo "${CLUSTER_NODES[@]}"'
    run = lambda **env: subprocess.run(["bash", "-c", show], cwd=t, env=_env(**env),
                                       capture_output=True, text=True)
    assert run().stdout.split() == ["localhost", CT_A, CT_B]                  # [s42a] unset = default
    assert run(TFM_RIG_PROFILE="config").stdout.split() == ["localhost", RIG_A, RIG_B]
    assert run(TFM_RIG_PROFILE="default").stdout.split() == ["localhost", CT_A, CT_B]
    bad = run(TFM_RIG_PROFILE="nonesuch")
    assert bad.returncode != 0 and "not resolved" in bad.stdout


def test_o6_scripts_coordinator_cli_env_route(tmp_path, monkeypatch):
    """main(): TFM_RIG_PROFILE reaches the node list (dry run, no execution)."""
    t = _helper_tree(tmp_path)
    jobs = _step3_jobs(t / "scoring_jobs.json", LEGACY_MAIN)
    (t / "scripts_coordinator.py").write_text((REPO / "scripts_coordinator.py").read_text())
    (t / "distributed_worker.py").write_text("")
    # The dry run still makes the remote output dirs (scripts_coordinator.py
    # _create_output_dirs, before the dry-run stop). A fake `ssh` first on PATH
    # records those calls instead of reaching any machine.
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    log = tmp_path / "ssh_calls.log"
    (fakebin / "ssh").write_text(f'#!/bin/sh\necho "$@" >> {log}\nexit 0\n')
    (fakebin / "ssh").chmod(0o755)
    env = _env(TFM_RIG_PROFILE="default", PATH=f"{fakebin}:{os.environ['PATH']}")
    r = subprocess.run([sys.executable, "scripts_coordinator.py", "--jobs-file", str(jobs),
                        "--dry-run"], cwd=t, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"node {CT_A} (config {RIG_A})" in r.stdout, r.stdout
    assert "profile=proxmox" in r.stdout
    targets = sorted(line.split()[0] for line in log.read_text().splitlines())
    assert targets == [f"michael@{CT_A}", f"michael@{CT_B}"], targets


# =========================================================================== s38f fix-up
# Attack report s37x section 8, fixes 1-5 (W1, W5, W6, W2, W4, W7). Each fix has a
# check and a mutant that must turn the check red. With no TFM_RIG_PROFILE and no
# --rig-profile, nothing here changes the behaviour at 75dc413 (A1 is the owner's).

# --------------------------------------------------------------------------- W1

W1_ANCHOR = "    # [s36a O-6] resolve the set before anything reads the node list\n"


def check_w1_no_helper_no_import(tmp: Path, src: str):
    """scripts_coordinator.py alone (no step23_endpoints.py beside it). [s42a] Under the
    opt-out TFM_RIG_PROFILE=config the dry run works (nothing imported). With no
    variable (default follow) or a profile it stops cleanly (rc 2), not a traceback,
    and does not fall back to the config's addresses."""
    t = tmp / "alone"
    t.mkdir()
    (t / "scripts_coordinator.py").write_text(src)
    (t / "distributed_worker.py").write_text("")
    _write(t / "distributed_config.json",
           {"nodes": [_node("localhost", str(t), py=sys.executable)]})
    jobs = _step3_jobs(t / "scoring_jobs.json", str(t))
    run = lambda **env: subprocess.run(
        [sys.executable, "-B", "scripts_coordinator.py", "--jobs-file", str(jobs), "--dry-run"],
        cwd=t, env=_env(**env), capture_output=True, text=True)
    r = run(TFM_RIG_PROFILE="config")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "step23_endpoints" not in r.stderr, r.stderr
    for env in ({}, {"TFM_RIG_PROFILE": "default"}):
        r2 = run(**env)
        assert r2.returncode == 2 and "step23_endpoints.py, which cannot be imported" in r2.stdout, \
            (env, r2.stdout + r2.stderr)
        assert "Job Distribution" not in r2.stdout, r2.stdout


def test_w1_import_only_unless_opted_out(tmp_path):
    check_w1_no_helper_no_import(tmp_path, (REPO / "scripts_coordinator.py").read_text())


def test_w1_mutant_unconditional_import_turns_red(tmp_path):
    src = (REPO / "scripts_coordinator.py").read_text()
    assert src.count(W1_ANCHOR) == 1
    mutant = src.replace(W1_ANCHOR, "    import step23_endpoints  # mutant: import always\n" + W1_ANCHOR)
    with pytest.raises(AssertionError):
        check_w1_no_helper_no_import(tmp_path, mutant)


# --------------------------------------------------------------------------- W5

def test_w5_relative_job_base_refused(tmp_path):
    cfg = _write(tmp_path / "c.json", {"nodes": [_node("localhost", "/x")]})
    jobs = _step3_jobs(tmp_path / "j.json", "/x")
    for bad in (".", "main", "./x"):
        with pytest.raises(sc.LocalTreeError):
            sc.ScriptsCoordinator(config_file=str(cfg), jobs_file=str(jobs),
                                  local_tree="launch", job_base=bad)
    for ok in (None, "", "/x"):                                    # unset or absolute: accepted
        sc.ScriptsCoordinator(config_file=str(cfg), jobs_file=str(jobs), job_base=ok)


def test_w5_mutant_relative_job_base_turns_red(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "_checked_job_base", lambda v: v)
    with pytest.raises(pytest.fail.Exception):
        test_w5_relative_job_base_refused(tmp_path)


def check_w5_flags_unmapped(tmp: Path, monkeypatch, capsys):
    """Jobs written through a symlink to the configured tree (attack case B2b):
    nothing maps them, so the localhost job would read the configured tree.
    [s42a W5b] The run STOPS (LocalTreeError, before any output directory is made);
    with allow_unmapped_local_paths=True it prints the s38f WARNING and goes on.
    The correctly written job set runs with neither."""
    main, run = _trees(tmp)
    link = tmp / "main_link"
    link.symlink_to(main)
    cfg = _write(tmp / "local_only_config.json",
                 {"nodes": [_node("localhost", str(main), py=sys.executable)]})
    monkeypatch.chdir(run)
    bad = _step3_jobs(tmp / "jobs_link.json", str(link))
    c = sc.ScriptsCoordinator(config_file=str(cfg), jobs_file=str(bad), max_retries=0,
                              dry_run=True, local_tree="launch", job_base=str(main))
    with pytest.raises(sc.LocalTreeError) as ei:
        c.run()
    msg = str(ei.value)
    assert "still name the configured tree" in msg and "--allow-unmapped-local-paths" in msg, msg
    assert f"{link}/scoring_chunks/chunk_0000.json" in msg, msg
    assert not (run / "full_scoring_results").exists(), "refused run made its output dir"
    capsys.readouterr()
    c_ok = sc.ScriptsCoordinator(config_file=str(cfg), jobs_file=str(bad), max_retries=0,
                                 dry_run=True, local_tree="launch", job_base=str(main),
                                 allow_unmapped_local_paths=True)
    c_ok.run()                                                      # override: continues
    out = capsys.readouterr().out
    assert "WARNING: 1 localhost job(s) still name the configured tree" in out, out
    good = _step3_jobs(tmp / "jobs_good.json", str(main))
    c2 = sc.ScriptsCoordinator(config_file=str(cfg), jobs_file=str(good), max_retries=0,
                               dry_run=True)
    c2.run()
    assert c2._unmapped_localhost_paths() == []
    assert "still name the configured tree" not in capsys.readouterr().out
    assert not (main / "full_scoring_results").exists(), "dry run wrote into the fake main tree"


def test_w5_unmapped_localhost_path_refused(tmp_path, monkeypatch, capsys):
    check_w5_flags_unmapped(tmp_path, monkeypatch, capsys)


def test_w5_mutant_no_flag_turns_red(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sc.ScriptsCoordinator, "_unmapped_localhost_paths", lambda self: [])
    # [s42a] the check is now a refusal, so the mutant's red is the missing raise
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        check_w5_flags_unmapped(tmp_path, monkeypatch, capsys)


def test_w5b_mutant_warn_only_turns_red(tmp_path, monkeypatch, capsys):
    """[s42a] mutant: the s38f behaviour (warn and continue, as if the override were
    always given). Red: 'DID NOT RAISE LocalTreeError'."""
    orig = sc.ScriptsCoordinator.__init__

    def init(self, *a, **kw):
        orig(self, *a, **kw)
        self.allow_unmapped_local_paths = True
    monkeypatch.setattr(sc.ScriptsCoordinator, "__init__", init)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        check_w5_flags_unmapped(tmp_path, monkeypatch, capsys)


def check_w5b_cli(tmp: Path):
    """[s42a] scripts_coordinator.py CLI: the refusal is an ERROR line and rc 2, before
    the output directory and before 'Job Distribution'; --allow-unmapped-local-paths
    runs (dry run, rc 0). TFM_RIG_PROFILE=config: the fixture has no rig map."""
    main, run = _trees(tmp)
    (run / "scripts_coordinator.py").write_text((REPO / "scripts_coordinator.py").read_text())
    link = tmp / "main_link"
    link.symlink_to(main)
    cfg = _write(run / "distributed_config.json",
                 {"nodes": [_node("localhost", str(main), py=sys.executable)]})
    jobs = _step3_jobs(run / "scoring_jobs.json", str(link))
    argv = [sys.executable, "-B", "scripts_coordinator.py", "--jobs-file", str(jobs),
            "--config", str(cfg), "--local-tree", "launch", "--job-base", str(main), "--dry-run"]
    r = subprocess.run(argv, cwd=run, env=_env(TFM_RIG_PROFILE="config"),
                       capture_output=True, text=True)
    assert r.returncode == 2, (r.returncode, r.stdout + r.stderr)
    err = [l for l in r.stdout.splitlines() if l.startswith("ERROR: ")]
    assert len(err) == 1 and "still name the configured tree" in err[0], r.stdout
    assert "Job Distribution" not in r.stdout and not (run / "full_scoring_results").exists()
    r2 = subprocess.run(argv + ["--allow-unmapped-local-paths"], cwd=run,
                        env=_env(TFM_RIG_PROFILE="config"), capture_output=True, text=True)
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert "WARNING: 1 localhost job(s)" in r2.stdout and "Job Distribution" in r2.stdout


def test_w5b_cli_refuses_rc2(tmp_path):
    check_w5b_cli(tmp_path)


# --------------------------------------------------------------------------- W6

def check_w6_nested(tmp: Path, monkeypatch):
    """Run tree nested under the configured tree (attack case B3): a base path maps
    into the run tree once; a path already in the run tree is left alone."""
    main = tmp / "main"
    run = main / "runs" / "T1"
    run.mkdir(parents=True)
    (run / "distributed_worker.py").write_text("")
    cfg = _write(tmp / "c.json", {"nodes": [_node("localhost", str(main), py=sys.executable)]})
    jobs = _step3_jobs(tmp / "j.json", str(main))
    monkeypatch.chdir(run)
    c = _coord(cfg, jobs, local_tree="launch")
    loc = _by_host(c)["localhost"]
    assert loc.script_path == str(run.resolve())
    tree = loc.script_path
    assert c._map_path_for_node(loc, f"{main}/scoring_chunks/c.json") == f"{tree}/scoring_chunks/c.json"
    inside = f"{tree}/scoring_chunks/c.json"
    assert c._map_path_for_node(loc, inside) == inside, c._map_path_for_node(loc, inside)
    assert c._map_path_for_node(loc, tree) == tree


def test_w6_nested_run_tree_not_mapped_twice(tmp_path, monkeypatch):
    check_w6_nested(tmp_path, monkeypatch)


def _mutant_map_s36a(self, node, value):
    """_map_path_for_node as s36a built it (no already-in-tree guard)."""
    if (getattr(self, 'effective_local_tree', 'config') != 'launch'
            or not node.is_localhost or not getattr(self, 'job_base', None)):
        return value
    base, tree = self.job_base, node.script_path.rstrip('/')
    if not isinstance(value, str) or base == tree:
        return value
    if value == base:
        return tree
    if value.startswith(base + '/'):
        return tree + value[len(base):]
    return value


def test_w6_mutant_double_map_turns_red(tmp_path, monkeypatch):
    monkeypatch.setattr(sc.ScriptsCoordinator, "_map_path_for_node", _mutant_map_s36a)
    with pytest.raises(AssertionError):
        check_w6_nested(tmp_path, monkeypatch)


# --------------------------------------------------------------------------- W2

def check_w2_notice(tmp: Path, monkeypatch, capsys):
    """'auto' started outside a tree (attack case B1) prints one NOTICE line naming
    the configured tree; from the configured tree itself, or under --preserve-paths,
    it prints nothing."""
    main, run = _trees(tmp)
    sub = run / "logs_sub"
    sub.mkdir()
    cfg = _write(tmp / "c.json", {"nodes": [_node("localhost", str(main), py=sys.executable)]})
    jobs = _step3_jobs(tmp / "j.json", str(main))
    monkeypatch.chdir(sub)
    c = _coord(cfg, jobs)
    assert c.effective_local_tree == "config"
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.startswith("NOTICE: --local-tree auto")]
    assert len(lines) == 1 and str(main) in lines[0] and str(sub.resolve()) in lines[0], out
    _coord(cfg, jobs, preserve_paths=True)                    # Step 2 shape: config by design
    monkeypatch.chdir(main)                                   # the configured tree itself
    _coord(cfg, jobs)
    assert "NOTICE" not in capsys.readouterr().out


def test_w2_auto_fallback_notice(tmp_path, monkeypatch, capsys):
    check_w2_notice(tmp_path, monkeypatch, capsys)


def test_w2_mutant_silent_fallback_turns_red(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sc.ScriptsCoordinator, "_notice_auto_fallback", lambda self, cwd: None)
    with pytest.raises(AssertionError):
        check_w2_notice(tmp_path, monkeypatch, capsys)


# --------------------------------------------------------------------------- W4

PIN_SCRIPTS = ("run_step3_full_scoring.sh", "run_scorer_meta_optimizer.sh")


def _pin_block(script: str) -> str:
    s = (REPO / script).read_text()
    a = s.index("# [s38f W4] BEGIN pin")
    b = s.index("# [s38f W4] END pin")
    # order: the pin runs before the ramdisk preload, the first consumer
    import re
    src = re.search(r"^source .*ramdisk_preload\.sh", s, re.M)
    assert src and a < b < src.start(), f"{script}: pin is not before the ramdisk preload"
    return s[a:b]


def check_w4_pin(tmp: Path, block: str):
    """The block, then the map's default_profile is flipped, then a later consumer
    resolves: it must still get the profile the run started with."""
    t = _helper_tree(tmp)
    pmap = t / "rig_profiles_config.json"
    flip = (f"{sys.executable} -c \"import json,sys; p=sys.argv[1]; d=json.load(open(p)); "
            f"d['default_profile']='baremetal'; json.dump(d, open(p,'w'))\" {pmap}")
    script = (f"set -e\n{block}\necho PIN=$TFM_RIG_PROFILE\n{flip}\n"
              f"python3 step23_endpoints.py remote-hosts --config distributed_config.json\n")
    r = subprocess.run(["bash", "-c", script], cwd=t, env=_env(TFM_RIG_PROFILE="default"),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PIN=proxmox" in r.stdout, r.stdout
    assert r.stdout.split()[-2:] == [CT_A, CT_B], r.stdout
    # [s42a] unset = default follow: pinned to the map's default_profile NAME
    unset = subprocess.run(["bash", "-c", f"set -e\n{block}\necho PIN=${{TFM_RIG_PROFILE:-unset}}"],
                           cwd=t, env=_env(), capture_output=True, text=True)
    assert unset.returncode == 0 and unset.stdout.strip().splitlines()[-1] == "PIN=baremetal", \
        unset.stdout + unset.stderr                     # the map was flipped to baremetal above
    # [s42a] opt-out: nothing resolved, nothing printed, the value kept; works without the helper
    (t / "step23_endpoints.py").unlink()
    off = subprocess.run(["bash", "-c", f"set -e\n{block}\necho PIN=$TFM_RIG_PROFILE"],
                         cwd=t, env=_env(TFM_RIG_PROFILE="config"), capture_output=True, text=True)
    assert off.returncode == 0 and off.stdout == "PIN=config\n" and off.stderr == "", \
        off.stdout + off.stderr
    for env in ({"TFM_RIG_PROFILE": "nonesuch"}, {}):     # [s42a] {} = unset, helper now gone
        bad = subprocess.run(["bash", "-c", f"set -e\n{block}\necho REACHED"], cwd=t,
                             env=_env(**env), capture_output=True, text=True)
        assert bad.returncode == 2 and "REACHED" not in bad.stdout, (env, bad.stdout + bad.stderr)
        assert "ERROR: [s42a] rig profile not resolved" in bad.stderr, bad.stderr


@pytest.mark.parametrize("script", PIN_SCRIPTS)
def test_w4_shell_pins_resolved_profile(tmp_path, script):
    check_w4_pin(tmp_path, _pin_block(script))


def test_w4_profile_cli(tmp_path):
    t = _helper_tree(tmp_path)
    run = lambda **env: subprocess.run([sys.executable, "step23_endpoints.py", "profile"],
                                       cwd=t, env=_env(**env), capture_output=True, text=True)
    assert run().stdout == "proxmox\n"                       # [s42a] unset = default follow
    assert run(TFM_RIG_PROFILE="config").stdout == "config\n"   # [s42a] the opt-out token
    assert run(TFM_RIG_PROFILE="default").stdout.strip() == "proxmox"
    assert run(TFM_RIG_PROFILE="baremetal").stdout.strip() == "baremetal"
    assert run(TFM_RIG_PROFILE="nonesuch").returncode == 2


@pytest.mark.parametrize("script", PIN_SCRIPTS)
def test_w4_mutant_no_export_turns_red(tmp_path, script):
    block = _pin_block(script)
    line = '    export TFM_RIG_PROFILE="$_S23_PROFILE"\n'
    assert block.count(line) == 1
    with pytest.raises(AssertionError):
        check_w4_pin(tmp_path, block.replace(line, ""))


# --------------------------------------------------------------------------- W7

def check_w7_dropped_warning(tmp: Path, caplog):
    cfg, pmap = _fleet(tmp, LEGACY_MAIN)
    d = json.loads(cfg.read_text())
    d["nodes"].append(_node("192.168.3.200", LEGACY_MAIN, gpus=2))   # in the config, not the map
    cfg.write_text(json.dumps(d))
    rs = _resolve(tmp, cfg, pmap, "default")
    caplog.clear()
    with caplog.at_level(logging.INFO):
        pairs = s23.repoint(d["nodes"], rs, consumer="test")
    assert [p[1] for p in pairs] == ["localhost", RIG_A, RIG_B]
    warn = [r for r in caplog.records
            if r.levelno >= logging.WARNING and "192.168.3.200" in r.getMessage()]
    assert len(warn) == 1, [(r.levelname, r.getMessage()) for r in caplog.records]
    assert "profile=proxmox" in warn[0].getMessage()
    execution_set.clear_execution_set()
    caplog.clear()
    with caplog.at_level(logging.INFO):                                 # nothing dropped: silent
        s23.repoint(d["nodes"][:3], rs, consumer="test")
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_w7_dropped_nodes_warned(tmp_path, caplog):
    check_w7_dropped_warning(tmp_path, caplog)


def test_w7_cli_prints_warning(tmp_path):
    t = _helper_tree(tmp_path)
    d = json.loads((t / "distributed_config.json").read_text())
    d["nodes"].append(_node("192.168.3.200", str(t), gpus=2))
    (t / "distributed_config.json").write_text(json.dumps(d))
    r = subprocess.run([sys.executable, "step23_endpoints.py", "remote-hosts"], cwd=t,
                       env=_env(TFM_RIG_PROFILE="default"), capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.split() == [CT_A, CT_B], r.stdout + r.stderr
    assert "WARNING:" in r.stderr and "192.168.3.200" in r.stderr, r.stderr
    quiet = subprocess.run([sys.executable, "step23_endpoints.py", "remote-hosts"], cwd=t,
                           env=_env(TFM_RIG_PROFILE="config"), capture_output=True,
                           text=True)   # [s42a] opt-out: as at 75dc413
    assert quiet.stdout.split() == [RIG_A, RIG_B, "192.168.3.200"] and quiet.stderr == ""


def test_w7_mutant_info_level_turns_red(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(s23.logger, "warning", s23.logger.info)
    with pytest.raises(AssertionError):
        check_w7_dropped_warning(tmp_path, caplog)


# =========================================================================== s42a
# Owner rulings: OWNER_RULING_step23_default_follow_20261202.txt ("# 1 yes": Steps 2-3
# follow the rig map default with no variable), OWNER_RULING_o6_automatic_20261201.txt
# (WATCHER hands its frozen set's profile down to Steps 2 and 3). W5b refuses (Alpha call
# recorded in the first file). Each behaviour has a check and a mutant that turns it red.

import importlib  # noqa: E402
import types  # noqa: E402


def _flip_default(pmap: Path, to: str):
    d = json.loads(pmap.read_text())
    d["default_profile"] = to
    pmap.write_text(json.dumps(d))


# --------------------------------------------------------------------------- D1 default follow

def check_d1_cli_follows_map(tmp: Path, monkeypatch, capsys):
    """step23_endpoints main(), no variable, no flag: the map's default_profile, and it
    moves when the map moves; 'config' still gives the config addresses."""
    t = _helper_tree(tmp)
    monkeypatch.chdir(t)
    monkeypatch.setattr(execution_set, "_repo_root", lambda: str(t))   # [s45f M1] code tree = t
    monkeypatch.delenv("TFM_RIG_PROFILE", raising=False)
    capsys.readouterr()
    assert s23.main(["remote-hosts"]) == 0
    assert capsys.readouterr().out.split() == [CT_A, CT_B]
    execution_set.clear_execution_set()
    _flip_default(t / "rig_profiles_config.json", "baremetal")
    assert s23.main(["profile"]) == 0
    assert capsys.readouterr().out == "baremetal\n"
    execution_set.clear_execution_set()
    _flip_default(t / "rig_profiles_config.json", "proxmox")
    monkeypatch.setenv("TFM_RIG_PROFILE", "config")
    assert s23.main(["remote-hosts"]) == 0
    assert capsys.readouterr().out.split() == [RIG_A, RIG_B]
    assert execution_set._peek_execution_set() is None             # opt-out: nothing frozen


def test_d1_no_variable_follows_map_default(tmp_path, monkeypatch, capsys):
    check_d1_cli_follows_map(tmp_path, monkeypatch, capsys)


def test_d1_mutant_opt_in_turns_red(tmp_path, monkeypatch, capsys):
    """Mutant: the s38f opt-in (unset = no set). Red: .120/.154 instead of .122/.156."""
    orig = s23.requested_profile

    def opt_in(cli_value=None, env=None):
        e = os.environ if env is None else env
        if not (cli_value or "").strip() and not str(e.get(s23.ENV_VAR, "") or "").strip():
            return None
        return orig(cli_value, env)
    monkeypatch.setattr(s23, "requested_profile", opt_in)
    with pytest.raises(AssertionError):
        check_d1_cli_follows_map(tmp_path, monkeypatch, capsys)


@pytest.mark.parametrize("env", [{}, {"TFM_RIG_PROFILE": "default"}], ids=["unset", "default"])
def test_d1_scripts_coordinator_cli_no_variable(tmp_path, env):
    """scripts_coordinator.py --dry-run with NO variable: banner and ssh targets are the
    CT endpoints; with TFM_RIG_PROFILE=config they are the config addresses."""
    t = _helper_tree(tmp_path)
    jobs = _step3_jobs(t / "scoring_jobs.json", LEGACY_MAIN)
    (t / "scripts_coordinator.py").write_text((REPO / "scripts_coordinator.py").read_text())
    (t / "distributed_worker.py").write_text("")
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    log = tmp_path / "ssh_calls.log"
    (fakebin / "ssh").write_text(f'#!/bin/sh\necho "$@" >> {log}\nexit 0\n')
    (fakebin / "ssh").chmod(0o755)

    def run(**e):
        if log.exists():
            log.unlink()
        r = subprocess.run([sys.executable, "-B", "scripts_coordinator.py", "--jobs-file", str(jobs),
                            "--dry-run"], cwd=t, env=_env(PATH=f"{fakebin}:{os.environ['PATH']}", **e),
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout, sorted(l.split()[0] for l in log.read_text().splitlines())
    out, targets = run(**env)
    assert f"node {CT_A} (config {RIG_A})" in out and "profile=proxmox" in out, out
    assert targets == [f"michael@{CT_A}", f"michael@{CT_B}"], targets
    out, targets = run(TFM_RIG_PROFILE="config")
    assert "Execution set" not in out and "(config " not in out, out
    assert targets == [f"michael@{RIG_A}", f"michael@{RIG_B}"], targets


# --------------------------------------------------------------------------- D2 missing map / resolver

def check_d2_missing_map_is_error(tmp: Path, monkeypatch, capsys):
    """No map: step23_endpoints exits 2 with an ERROR naming the map; it does not print
    the config addresses (no silent fall back)."""
    t = _helper_tree(tmp)
    (t / "rig_profiles_config.json").unlink()
    monkeypatch.chdir(t)
    monkeypatch.setattr(execution_set, "_repo_root", lambda: str(t))   # [s45f M1] code tree = t
    monkeypatch.delenv("TFM_RIG_PROFILE", raising=False)
    capsys.readouterr()
    rc = s23.main(["remote-hosts"])
    cap = capsys.readouterr()
    assert rc == 2, (rc, cap.out, cap.err)
    assert cap.out == "", cap.out
    assert cap.err.startswith("ERROR: ") and "rig profile map MISSING" in cap.err, cap.err


def test_d2_missing_map_is_error(tmp_path, monkeypatch, capsys):
    check_d2_missing_map_is_error(tmp_path, monkeypatch, capsys)


def test_d2_mutant_silent_fallback_turns_red(tmp_path, monkeypatch, capsys):
    """Mutant: an unresolvable set falls back to the config (None). Red: rc 0 != 2."""
    orig = s23.resolve_for_steps23

    def fallback(*a, **kw):
        try:
            return orig(*a, **kw)
        except s23.Step23EndpointError:
            return None
    monkeypatch.setattr(s23, "resolve_for_steps23", fallback)
    with pytest.raises(AssertionError):
        check_d2_missing_map_is_error(tmp_path, monkeypatch, capsys)


@pytest.mark.parametrize("missing", ["rig_profiles_config.json", "execution_set.py"])
def test_d2_every_consumer_stops_without_map_or_resolver(tmp_path, missing):
    """No variable, the map or the resolver removed: the coordinator CLI, the helper
    CLI, the ramdisk preload and both entry-script pin blocks stop with an ERROR; none
    reaches a node (fake ssh log stays empty)."""
    t = _helper_tree(tmp_path)
    (t / missing).unlink()
    jobs = _step3_jobs(t / "scoring_jobs.json", LEGACY_MAIN)
    (t / "scripts_coordinator.py").write_text((REPO / "scripts_coordinator.py").read_text())
    (t / "distributed_worker.py").write_text("")
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    log = tmp_path / "ssh_calls.log"
    (fakebin / "ssh").write_text(f'#!/bin/sh\necho "$@" >> {log}\nexit 0\n')
    (fakebin / "ssh").chmod(0o755)
    env = _env(PATH=f"{fakebin}:{os.environ['PATH']}")
    why = "rig profile map MISSING" if missing.endswith(".json") else "execution_set.py cannot be imported"
    r = subprocess.run([sys.executable, "-B", "scripts_coordinator.py", "--jobs-file", str(jobs),
                        "--dry-run"], cwd=t, env=env, capture_output=True, text=True)
    assert r.returncode == 2 and "ERROR: " in r.stdout and why in r.stdout, r.stdout + r.stderr
    assert "Job Distribution" not in r.stdout
    h = subprocess.run([sys.executable, "-B", "step23_endpoints.py", "hosts"], cwd=t, env=env,
                       capture_output=True, text=True)
    assert h.returncode == 2 and h.stdout == "" and why in h.stderr, h.stdout + h.stderr
    p = subprocess.run(["bash", "-c", 'source ./ramdisk_preload.sh && echo "N=${CLUSTER_NODES[@]}"'],
                       cwd=t, env=env, capture_output=True, text=True)
    assert p.returncode != 0 and "N=" not in p.stdout and "[ERROR] ramdisk_preload" in p.stdout, \
        p.stdout + p.stderr
    for script in PIN_SCRIPTS:
        s = subprocess.run(["bash", "-c", f"set -e\n{_pin_block(script)}\necho REACHED"], cwd=t,
                           env=env, capture_output=True, text=True)
        assert s.returncode == 2 and "REACHED" not in s.stdout, (script, s.stdout + s.stderr)
        assert "ERROR: [s42a] rig profile not resolved" in s.stderr and why in s.stderr, s.stderr
    assert not log.exists(), log.read_text()


# --------------------------------------------------------------------------- H1 WATCHER hand-down

def _watcher_module():
    sys.path.insert(0, str(REPO / "agents"))
    spec = importlib.util.spec_from_file_location("s42a_watcher_agent", REPO / "agents" / "watcher_agent.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def W():
    return _watcher_module()


CHILD = ("import os, subprocess, sys; print('ENV=' + os.environ.get('TFM_RIG_PROFILE', '<unset>'), "
         "flush=True); sys.exit(subprocess.call([sys.executable, '-B', 'step23_endpoints.py', 'profile']))")


def check_h1_hand_down(tmp: Path, monkeypatch, W):
    """WATCHER froze a set under default_profile=proxmox; the map is then flipped to
    baremetal. A Step 2 and a Step 3 child started through the REAL _run_step_streaming
    get TFM_RIG_PROFILE=proxmox (the frozen set's name) and resolve proxmox, even
    with WATCHER's own environment holding the opt-out 'config'. A Step 4 child's
    environment is not touched."""
    t = _helper_tree(tmp)
    cfg, pmap = t / "distributed_config.json", t / "rig_profiles_config.json"
    frozen = execution_set.freeze_execution_set(_resolve(t, cfg, pmap, "default"))
    assert frozen.rig_profile == "proxmox"
    _flip_default(pmap, "baremetal")
    monkeypatch.chdir(t)
    monkeypatch.delenv("TFM_RIG_PROFILE", raising=False)
    agent = object.__new__(W.WatcherAgent)
    agent.config = types.SimpleNamespace(progress_file=str(tmp / "progress.json"))
    cmd = [sys.executable, "-B", "-c", CHILD]
    for step in (2, 3):
        r = agent._run_step_streaming(cmd, step, 60)
        assert r.returncode == 0, r.stdout
        assert r.stdout.split() == ["ENV=proxmox", "proxmox"], (step, r.stdout)
    monkeypatch.setenv("TFM_RIG_PROFILE", "config")                 # operator opt-out in WATCHER's env
    r = agent._run_step_streaming(cmd, 3, 60)
    assert r.stdout.split() == ["ENV=proxmox", "proxmox"], r.stdout
    monkeypatch.delenv("TFM_RIG_PROFILE")
    r4 = agent._run_step_streaming(cmd, 4, 60)
    assert r4.stdout.split()[0] == "ENV=<unset>", r4.stdout


def test_h1_watcher_hands_frozen_profile_to_steps_2_3(tmp_path, monkeypatch, W):
    check_h1_hand_down(tmp_path, monkeypatch, W)


def test_h1_no_frozen_set_leaves_env(tmp_path, monkeypatch, W, caplog):
    agent = object.__new__(W.WatcherAgent)
    env = {"TFM_RIG_PROFILE": "config"}
    with caplog.at_level(logging.WARNING):
        assert agent._hand_down_rig_profile(env, 2) is None
    assert env == {"TFM_RIG_PROFILE": "config"}
    assert any("no frozen execution set" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("mutant", ["no_hand_down", "hand_down_default_token"])
def test_h1_mutants_turn_red(tmp_path, monkeypatch, W, mutant):
    """no_hand_down: the diff not applied (child follows the flipped map: baremetal).
    hand_down_default_token: 'default' handed down instead of the name (same red)."""
    if mutant == "no_hand_down":
        monkeypatch.setattr(W.WatcherAgent, "_hand_down_rig_profile", lambda self, env, step: None)
    else:
        def tok(self, env, step):
            env["TFM_RIG_PROFILE"] = "default"
        monkeypatch.setattr(W.WatcherAgent, "_hand_down_rig_profile", tok)
    with pytest.raises(AssertionError, match="baremetal"):
        check_h1_hand_down(tmp_path, monkeypatch, W)


# --------------------------------------------------------------------------- R1 ROCm on translated addresses

def check_r1_rocm_committed_fleet(tmp: Path, monkeypatch):
    """The COMMITTED distributed_config.json and rig_profiles_config.json, no variable
    (default follow): every rig node is re-pointed to its CT endpoint, none of which is
    in ROCM_HOSTNAMES (scripts_coordinator.py:79), and still gets the ROCm env
    (ROCM_ENV_VARS + HIP_VISIBLE_DEVICES), the HIP cache clear and the warm-up."""
    cfg = tmp / "distributed_config.json"
    cfg.write_text((REPO / "distributed_config.json").read_text())
    m = json.loads((REPO / "rig_profiles_config.json").read_text())
    for n in m["nodes"]:
        if n.get("local"):
            n["worker_hostname"] = socket.gethostname()      # this box may not be VM101
    pmap = _write(tmp / "rig_profiles_config.json", m)
    rs = _resolve(tmp, cfg, pmap, s23.requested_profile(None, env={}))
    want = {n["config_hostname"]: n["endpoints"][m["default_profile"]]
            for n in m["nodes"] if not n.get("local")}
    jobs = _step3_jobs(tmp / "jobs.json", LEGACY_MAIN)
    c = _coord(cfg, jobs, resolved_set=rs)
    rigs = [n for n in c.nodes if not n.is_localhost]
    assert {n.config_hostname: n.hostname for n in rigs} == want, [(n.config_hostname, n.hostname) for n in rigs]
    for n in rigs:
        assert n.hostname not in sc.ROCM_HOSTNAMES               # detection is by config hostname
        assert n.is_rocm, f"{n.hostname} (config {n.config_hostname}) lost ROCm detection"
        cmd = c._build_command(n, c.jobs[0], 5)
        assert all(v in cmd for v in sc.ROCM_ENV_VARS) and "HIP_VISIBLE_DEVICES=5" in cmd, cmd
    calls = []
    monkeypatch.setattr(sc, "CLEAR_HIP_CACHE", "1")
    monkeypatch.setattr(sc, "WARMUP_ROCM", "1")
    monkeypatch.setattr(sc.subprocess, "run",
                        lambda cmd, *a, **k: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    sc.clear_hip_cache_on_nodes(c.nodes, "r1")
    sc.warmup_rocm_on_nodes(c.nodes, "r1")
    targets = sorted(x[5] for x in calls)
    assert targets == sorted([f"michael@{e}" for e in want.values()] * 2), targets


def test_r1_rocm_env_on_translated_addresses(tmp_path, monkeypatch):
    check_r1_rocm_committed_fleet(tmp_path, monkeypatch)


def test_r1_mutant_rocm_by_endpoint_only_turns_red(tmp_path, monkeypatch):
    monkeypatch.setattr(sc.NodeConfig, "is_rocm",
                        property(lambda self: self.hostname in sc.ROCM_HOSTNAMES))
    with pytest.raises(AssertionError, match="lost ROCm detection"):
        check_r1_rocm_committed_fleet(tmp_path, monkeypatch)


# =========================================================================== s45f fix-up
# Attack report s43x (ATTACK_STEP23_AUTO_20261202.md): H1, R1, M1, W5b-1. Each fix has a
# check and a mutant that turns it red. No ssh: a fake `ssh`/`scp` first on PATH logs argv.

def _consumer_tree(tmp: Path, s23_src: str = None, es_src: str = None):
    """_helper_tree + the coordinator, a stub worker, Step 3 jobs and a fake ssh/scp."""
    (tmp / "tree").mkdir()
    t = _helper_tree(tmp / "tree")
    if s23_src is not None:
        (t / "step23_endpoints.py").write_text(s23_src)
    if es_src is not None:
        (t / "execution_set.py").write_text(es_src)
    (t / "scripts_coordinator.py").write_text((REPO / "scripts_coordinator.py").read_text())
    (t / "distributed_worker.py").write_text("")
    _step3_jobs(t / "scoring_jobs.json", LEGACY_MAIN)
    fakebin = tmp / "fakebin"
    fakebin.mkdir()
    log = tmp / "net.log"
    for tool in ("ssh", "scp"):
        (fakebin / tool).write_text(f'#!/bin/sh\necho "{tool} $@" >> {log}\nexit 0\n')
        (fakebin / tool).chmod(0o755)
    return t, fakebin, log


def _collection_block() -> str:
    """The Step 2 collection freeze, cut from run_scorer_meta_optimizer.sh (not retyped)."""
    lines = (REPO / "run_scorer_meta_optimizer.sh").read_text().splitlines()
    a = next(i for i, l in enumerate(lines) if l.startswith("if os.environ.get('TFM_RIG_PROFILE'"))
    b = next(i for i in range(a, len(lines)) if "sys.exit(EXIT_COLLECTION_FAILED)" in lines[i])
    return ("import os, sys\nEXIT_COLLECTION_FAILED = 4\n" + "\n".join(lines[a:b + 1])
            + "\nprint('COLLECTION_FREEZE_OK')\n")


def _every_consumer(t: Path, env: dict) -> dict:
    """rc and output of each consumer that resolves: helper CLI, coordinator CLI (dry
    run), both pin blocks, the ramdisk preload node list, the Step 2 collection freeze."""
    run = lambda argv: subprocess.run(argv, cwd=t, env=env, capture_output=True, text=True)
    out = {"helper": run([sys.executable, "-B", "step23_endpoints.py", "remote-hosts"]),
           "coordinator": run([sys.executable, "-B", "scripts_coordinator.py", "--jobs-file",
                               "scoring_jobs.json", "--dry-run"]),
           "preload": run(["bash", "-c", 'source ./ramdisk_preload.sh && echo "N=${CLUSTER_NODES[@]}"']),
           "collection": run([sys.executable, "-B", "-c", _collection_block()])}
    for script in PIN_SCRIPTS:
        out["pin:" + script] = run(["bash", "-c", f"set -e\n{_pin_block(script)}\necho REACHED"])
    return out


def _edit_endpoint(pmap: Path, node_id: str, profile: str, addr: str):
    d = json.loads(pmap.read_text())
    for n in d["nodes"]:
        if n["node_id"] == node_id:
            n["endpoints"][profile] = addr
    pmap.write_text(json.dumps(d))


H1B_NEW = "192.168.3.123"          # an address no profile uses (the s43x edit)


def check_h1b_endpoint_edit_refused(tmp: Path, W, provisioning: bool, s23_src: str = None,
                                    backend: str = "legacy"):
    """s43x H1: WATCHER froze a set (proxmox: CT_A, CT_B); after the freeze rigA's proxmox
    ENDPOINT is edited (not default_profile). The env the REAL _hand_down_rig_profile builds
    for Step 3 carries the profile name and the set id; every consumer stops (ERROR; rc 2,
    preload non-zero, collection rc 4) and the fake ssh/scp log stays empty. Before the edit
    the same env runs every consumer to the frozen endpoints (rc 0)."""
    t, fakebin, log = _consumer_tree(tmp, s23_src=s23_src)
    cfg, pmap = t / "distributed_config.json", t / "rig_profiles_config.json"
    prov = t / "dataset_provisioning.json"
    if provisioning:      # as on the live box: the resolver cross-checks proxmox endpoints
        _write(prov, {"datasets": [{"dataset_logical_name": "daily3", "nodes": [
            {"node_id": "rigA", "ssh_address": CT_A}, {"node_id": "rigB", "ssh_address": CT_B}]}]})
    frozen = execution_set.freeze_execution_set(execution_set.resolve_execution_set(
        backend=backend, invoked_by="watcher_agent.run_step", config_path=str(cfg),
        profile_map_path=str(pmap), provisioning_manifest_path=str(prov),
        admission_count=2 if backend == "pwc" else None, repo_root=str(t)))
    agent = object.__new__(W.WatcherAgent)
    env = _env(PATH=f"{fakebin}:{os.environ['PATH']}")
    assert agent._hand_down_rig_profile(env, 3) == "proxmox"
    # (the id's value is asserted in test_h1b_watcher_child_env_through_run_step_streaming;
    # here a missing id must show up as an address reached, not as a KeyError)
    before = _every_consumer(t, env)                      # control: the frozen set itself
    for k, r in before.items():
        assert r.returncode == 0, (k, r.stdout + r.stderr)
    assert before["helper"].stdout.split() == [CT_A, CT_B]
    assert sorted({l.split()[1] for l in log.read_text().splitlines()}) == \
        [f"michael@{CT_A}", f"michael@{CT_B}"], log.read_text()
    log.unlink()
    _edit_endpoint(pmap, "rigA", "proxmox", H1B_NEW)
    after = _every_consumer(t, env)
    reached = log.read_text() if log.exists() else ""
    for k, r in after.items():
        text = r.stdout + r.stderr
        want = 4 if k == "collection" else 1 if k == "preload" else 2
        assert r.returncode == want, (k, r.returncode, text, reached)
        assert "ERROR" in text and "Traceback" not in text, (k, text)
    if not provisioning:  # the cross-check would stop it first with the manifest present
        assert "differs from the set WATCHER froze" in after["helper"].stderr, after["helper"].stderr
    assert H1B_NEW not in reached and reached == "", reached


@pytest.mark.parametrize("provisioning", [False, True], ids=["no_provisioning", "provisioning"])
def test_h1b_endpoint_edit_after_freeze_refused(tmp_path, W, provisioning):
    check_h1b_endpoint_edit_refused(tmp_path, W, provisioning)


def test_h1b_non_legacy_watcher_backend_still_matches(tmp_path, W):
    """WATCHER's frozen set carries Step 1's backend (pwc here, admission 2); Steps 2-3
    resolve legacy. The handed-down id compares the addresses, so the unedited set passes
    (the control half of the check) and the edit is still refused."""
    check_h1b_endpoint_edit_refused(tmp_path, W, False, backend="pwc")


def test_h1b_mutant_set_id_ignored_turns_red(tmp_path, W):
    """Mutant: the resolver ignores the handed-down set id (s42a behaviour). The child
    reaches the edited address: red (rc 0 where 2 is required)."""
    src = (REPO / "step23_endpoints.py").read_text()
    anchor = "    _check_handed_down_set(resolved, consumer=consumer, request=request)   # [s45f H1]\n"
    assert src.count(anchor) == 1
    with pytest.raises(AssertionError, match=H1B_NEW.replace(".", r"\.")):
        check_h1b_endpoint_edit_refused(tmp_path, W, False, s23_src=src.replace(anchor, ""))


def test_h1b_mutant_watcher_hands_name_only_turns_red(tmp_path, monkeypatch, W):
    """Mutant: WATCHER hands down the profile name only (the s42a patch). Red."""
    orig = W.WatcherAgent._hand_down_rig_profile

    def name_only(self, env, step):
        r = orig(self, env, step)
        env.pop("TFM_RIG_SET_ID", None)
        return r
    monkeypatch.setattr(W.WatcherAgent, "_hand_down_rig_profile", name_only)
    with pytest.raises(AssertionError, match=H1B_NEW.replace(".", r"\.")):
        check_h1b_endpoint_edit_refused(tmp_path, W, False)


def test_h1b_hand_run_without_set_id_unchanged(tmp_path):
    """No TFM_RIG_SET_ID (a hand run): the endpoint edit is simply followed, as before."""
    t, fakebin, log = _consumer_tree(tmp_path)
    _edit_endpoint(t / "rig_profiles_config.json", "rigA", "proxmox", H1B_NEW)
    r = subprocess.run([sys.executable, "-B", "step23_endpoints.py", "remote-hosts"], cwd=t,
                       env=_env(), capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.split() == [H1B_NEW, CT_B], r.stdout + r.stderr


def test_h1b_watcher_child_env_through_run_step_streaming(tmp_path, monkeypatch, W):
    """The REAL _run_step_streaming gives a Step 3 child both variables; Step 4 neither."""
    t = _helper_tree(tmp_path)
    frozen = execution_set.freeze_execution_set(_resolve(t, t / "distributed_config.json",
                                                         t / "rig_profiles_config.json", "default"))
    monkeypatch.chdir(t)
    monkeypatch.delenv("TFM_RIG_PROFILE", raising=False)
    monkeypatch.setenv("TFM_RIG_SET_ID", "stale")              # an inherited value is replaced
    agent = object.__new__(W.WatcherAgent)
    agent.config = types.SimpleNamespace(progress_file=str(tmp_path / "progress.json"))
    child = ("import os; print(os.environ.get('TFM_RIG_PROFILE', '-'), "
             "os.environ.get('TFM_RIG_SET_ID', '-'))")
    r = agent._run_step_streaming([sys.executable, "-B", "-c", child], 3, 60)
    assert r.stdout.split() == ["proxmox", s23.handdown_set_id(frozen)], r.stdout
    monkeypatch.delenv("TFM_RIG_SET_ID")
    r4 = agent._run_step_streaming([sys.executable, "-B", "-c", child], 4, 60)
    assert r4.stdout.split() == ["-", "-"], r4.stdout


def test_h1b_opt_out_with_handed_down_set_refused(tmp_path):
    """config + a handed-down set id: helper and coordinator refuse (rc 2), nothing reached."""
    t, fakebin, log = _consumer_tree(tmp_path)
    env = _env(TFM_RIG_PROFILE="config", TFM_RIG_SET_ID="0" * 64,
               PATH=f"{fakebin}:{os.environ['PATH']}")
    out = _every_consumer(t, env)
    for k in ("helper", "coordinator"):
        assert out[k].returncode == 2 and "ERROR" in out[k].stdout + out[k].stderr, (k, out[k].stdout)


# --------------------------------------------------------------------------- R1 broken resolver

def _r1_resolver(kind: str) -> str:
    if kind == "syntax":
        return "def broken(:\n"
    return ((REPO / "execution_set.py").read_text()
            + "\ndef resolve_execution_set(**kw):\n    raise KeyError('s45f injected')\n")


def check_r1_broken_resolver(tmp: Path, kind: str, s23_src: str = None):
    """A resolver that raises something other than ImportError/ExecutionSetError: the
    helper CLI and the coordinator CLI each print one ERROR line, exit 2, no traceback,
    and reach no node."""
    t, fakebin, log = _consumer_tree(tmp, s23_src=s23_src, es_src=_r1_resolver(kind))
    env = _env(PATH=f"{fakebin}:{os.environ['PATH']}")
    for argv in ([sys.executable, "-B", "step23_endpoints.py", "hosts"],
                 [sys.executable, "-B", "scripts_coordinator.py", "--jobs-file",
                  "scoring_jobs.json", "--dry-run"]):
        r = subprocess.run(argv, cwd=t, env=env, capture_output=True, text=True)
        text = r.stdout + r.stderr
        assert r.returncode == 2, (argv[2], r.returncode, text)
        assert "Traceback" not in text, text
        assert len([l for l in text.splitlines() if l.startswith("ERROR: ")]) == 1, text
    assert not log.exists(), log.read_text()


@pytest.mark.parametrize("kind", ["syntax", "raises"])
def test_r1_broken_resolver_is_error_rc2(tmp_path, kind):
    check_r1_broken_resolver(tmp_path, kind)


@pytest.mark.parametrize("kind", ["syntax", "raises"])
def test_r1_mutant_narrow_catch_turns_red(tmp_path, kind):
    """Mutant: the s42a catches (ImportError around the import, nothing around the call)."""
    src = (REPO / "step23_endpoints.py").read_text()
    imp = "    except Exception as e:       # [s45f R1] any import failure, not only ImportError\n"
    call = "    except Exception as e:       # [s45f R1] a broken resolver: still one ERROR, rc 2\n"
    assert src.count(imp) == 1 and src.count(call) == 1
    mut = src.replace(imp, "    except ImportError as e:\n").replace(
        call, "    except ImportError as e:  # mutant\n")
    with pytest.raises(AssertionError):
        check_r1_broken_resolver(tmp_path, kind, s23_src=mut)


# --------------------------------------------------------------------------- M1 one map rule

def check_m1_one_map_rule(tmp: Path, s23_src: str = None):
    """Both CLIs started by ABSOLUTE path from another folder (a launch tree whose own
    map says baremetal) read the map next to the code they run (proxmox), as WATCHER
    and Step 1 do; with no map in the launch tree both still run (rc 0)."""
    code, fakebin, log = _consumer_tree(tmp, s23_src=s23_src)       # map default: proxmox
    (tmp / "launch").mkdir()
    rundir = _helper_tree(tmp / "launch")
    _flip_default(rundir / "rig_profiles_config.json", "baremetal")
    (rundir / "distributed_worker.py").write_text("")
    _step3_jobs(rundir / "scoring_jobs.json", LEGACY_MAIN)
    env = _env(PATH=f"{fakebin}:{os.environ['PATH']}")
    for with_map in (True, False):
        if not with_map:
            (rundir / "rig_profiles_config.json").unlink()
        h = subprocess.run([sys.executable, "-B", str(code / "step23_endpoints.py"), "remote-hosts"],
                           cwd=rundir, env=env, capture_output=True, text=True)
        c = subprocess.run([sys.executable, "-B", str(code / "scripts_coordinator.py"), "--jobs-file",
                            "scoring_jobs.json", "--dry-run"], cwd=rundir, env=env,
                           capture_output=True, text=True)
        assert (h.returncode, c.returncode) == (0, 0), (with_map, h.stderr, c.stdout + c.stderr)
        assert h.stdout.split() == [CT_A, CT_B], (with_map, h.stdout)
        assert "profile=proxmox" in c.stdout, c.stdout


def test_m1_helper_and_coordinator_read_one_map(tmp_path):
    check_m1_one_map_rule(tmp_path)


def test_m1_mutant_helper_reads_cwd_map_turns_red(tmp_path):
    """Mutant: the s42a helper rule (repo_root=os.getcwd())."""
    src = (REPO / "step23_endpoints.py").read_text()
    a = "                provisioning_manifest_path=a.provisioning_manifest)\n"
    assert src.count(a) == 1
    mut = src.replace(a, "                provisioning_manifest_path=a.provisioning_manifest,\n"
                         "                repo_root=os.getcwd())\n")
    with pytest.raises(AssertionError):
        check_m1_one_map_rule(tmp_path, s23_src=mut)


# --------------------------------------------------------------------------- W5b-1 path forms

W5B1_FORMS = {
    "relative_up": (["--chunk-file", "../main/scoring_chunks/chunk_0000.json"], None),
    "eq_form": (["--chunk-file={main}/scoring_chunks/chunk_0000.json"], None),
    "abs_script": (["--chunk-file", "scoring_chunks/chunk_0000.json"], "{main}/full_scoring_worker.py"),
}


def check_w5b1_forms(tmp: Path, monkeypatch, form: str):
    """s43x W5b-1: a relative value climbing into the configured tree, an --opt=/abs token
    naming it, and an absolute job.script in it are refused (LocalTreeError, before any
    output dir); the generator-shaped job set (separate absolute tokens, relative script)
    passes untouched."""
    main, run = _trees(tmp)
    cfg = _write(tmp / "local_only_config.json",
                 {"nodes": [_node("localhost", str(main), py=sys.executable)]})
    monkeypatch.chdir(run)
    args, script = W5B1_FORMS[form]
    job = {"job_id": "j0", "script": (script or "full_scoring_worker.py").format(main=main),
           "args": [a.format(main=main) for a in args]
           + ["--output-file", f"{main}/full_scoring_results/chunk_0000.json"],
           "expected_output": "full_scoring_results/chunk_0000.json", "timeout": 60}
    bad = _write(tmp / f"jobs_{form}.json", [job])
    c = sc.ScriptsCoordinator(config_file=str(cfg), jobs_file=str(bad), max_retries=0,
                              dry_run=True, local_tree="launch", job_base=str(main))
    with pytest.raises(sc.LocalTreeError, match="still name the configured tree"):
        c.run()
    assert not (run / "full_scoring_results").exists()
    good = _step3_jobs(tmp / "jobs_good.json", str(main))
    c2 = sc.ScriptsCoordinator(config_file=str(cfg), jobs_file=str(good), max_retries=0,
                               dry_run=True, local_tree="launch", job_base=str(main))
    c2.run()
    assert c2._unmapped_localhost_paths() == []


@pytest.mark.parametrize("form", sorted(W5B1_FORMS))
def test_w5b1_more_path_forms_refused(tmp_path, monkeypatch, form):
    check_w5b1_forms(tmp_path, monkeypatch, form)


@pytest.mark.parametrize("form", sorted(W5B1_FORMS))
def test_w5b1_mutant_absolute_args_only_turns_red(tmp_path, monkeypatch, form):
    """Mutant: the s42a check (absolute whole tokens of args/expected_output only)."""
    def s42a(self):
        loc = next((n for n in self.nodes if n.is_localhost), None)
        cfg = getattr(self, 'configured_local_path', None)
        if self.effective_local_tree != 'launch' or loc is None or not cfg:
            return []
        cr, tr = os.path.realpath(cfg), os.path.realpath(loc.script_path)
        under = lambda p, r: p == r or p.startswith(r + '/')
        return [(j.job_id, v) for j in self.jobs for v in list(j.args) + [j.expected_output]
                if isinstance(v, str) and v.startswith('/')
                and under(os.path.realpath(self._map_path_for_node(loc, v)), cr)
                and not under(os.path.realpath(self._map_path_for_node(loc, v)), tr)]
    monkeypatch.setattr(sc.ScriptsCoordinator, "_unmapped_localhost_paths", s42a)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        check_w5b1_forms(tmp_path, monkeypatch, form)
