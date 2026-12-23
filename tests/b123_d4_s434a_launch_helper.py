"""[B123 d4, row B166; s434a, owner 2026-12-19 2:24 PM, point 2] The parent process of
tests/test_step1_b123_d4_s434a_launch.py.

    python tests/b123_d4_s434a_launch_helper.py CASE FOLDER WORKDIR

The parent takes the checkpoint-folder lock of FOLDER, writes its own pid to WORKDIR/parent, then
starts a child the way Step 1 starts it at the site named by CASE (CASES below: the real function
where it runs on CPU with synthetic data, otherwise the identical multiprocessing or subprocess
call: the same function, the same start method and the same keyword arguments, with the program
replaced by a sleeper). Every child writes its own pid to WORKDIR/pids/<pid> and stays alive; none
of them calls the lock module except what the real worker code does (the n_parallel > 1 partition
stand-in runs the real early-return flush, `_flush_npz_incremental(..., force=True)`, that the
real `_partition_worker` reaches first). The parent then blocks (in the launch call itself when
the real code waits for the child) until the test SIGKILLs it.

The sleepers (`WORKDIR/fakebin/*`, put first on PATH by the test) contact nothing: the fake `ssh`
here is a local sleeper, not a network client. CPU only. Nothing here measures hit rate.
"""
import multiprocessing as mp
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PIDS = os.environ.get("S434A_PIDDIR", "")


def _mark():
    with open(os.path.join(PIDS, str(os.getpid())), "w") as fh:
        fh.write("child\n")


def _sleep_task(_x=None):                    # a pool / executor task: alive until killed
    _mark()
    time.sleep(300)
    return 0


def _partition_stand_in(pi, partition, config_file, dataset_path, seed_start, seed_count,
                        prng_base, test_both_modes, storage_url, study_name, n_trials,
                        result_queue, survivors_path, warm_start_params, use_persistent,
                        transport, min_workers, pool_size, cap_nvidia, cap_amd, host, port):
    """The 22-argument shape of WOIF `_partition_worker` (a closure inside `optimize_window`,
    which cannot be called on its own and needs a GPU fleet). It runs what the real worker runs
    of the lock path, the trial-end flush of the legacy route (WOIF `run_bidirectional_test`
    -> `_flush_npz_incremental(..., force=True)`), with no new record, then stays alive."""
    import window_optimizer_integration_final as W
    W._flush_npz_incremental({"bidirectional": []}, label=f"P{pi}", force=True)
    _mark()
    time.sleep(300)


def _sh(name):
    return os.path.join(WORK, "fakebin", name)


def _py_sleeper():
    return os.path.join(WORK, "fakebin", "sleeper.py")


# ------------------------------------------------------------------------------- the cases
def c_woif3964_mp_fork_process():
    # WOIF:3915 set_start_method('fork', force=True); :3958 Queue; :3964 Process(...); :3990 start
    _mp = mp
    try:
        _mp.set_start_method('fork', force=True)
    except RuntimeError:
        pass
    _rq = _mp.Queue()
    _proc = _mp.Process(
        target=_partition_stand_in,
        args=(0, "P0", "distributed_config.json", "synthetic.json", 0, 1000, "java_lcg", False,
              "sqlite:///" + os.path.join(WORK, "np.db"), "s434a", 1, _rq,
              os.path.join(WORK, "partition_0_survivors_x.json"), None, False, "tcp", 1, 8,
              5_000_000, 2_000_000, "0.0.0.0", 5600),
        daemon=False,
    )
    _proc.start()
    _rq.get(timeout=7200)


def c_step1screen432_vote_matrix_real():
    # utils/step1_screen.py:421 vote_matrix (REAL): :432 mp.get_context("spawn").Pool(workers)
    from utils.step1_screen import vote_matrix
    vote_matrix(list(range(1, 2001)), [0] * 2000, list(range(200)), "java_lcg", 1000, 2)


def c_step1screen432_spawn_pool_identical():
    with mp.get_context("spawn").Pool(2) as p:
        p.map(_sleep_task, [0, 1])


def _ppe(method):
    import concurrent.futures
    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=min(2, len([0])), mp_context=mp.get_context(method))
    executor.submit(_sleep_task).result()


def c_assembly820_ppe_spawn():
    _ppe("spawn")          # miner/assembly_shard_worker.py:820 (spawn)


def c_assembly820_ppe_forkserver():
    _ppe("forkserver")     # miner/assembly_shard_worker.py:820 (forkserver)


def c_allocation1600_popen():
    # miner/allocation.py:1600 (spawn or subprocess.Popen)(argv, env=env, stdout=fh, stderr=fh)
    fh = open(os.path.join(WORK, "alloc.log"), "ab")
    p = (None or subprocess.Popen)([_sh("worker")], env=dict(os.environ), stdout=fh, stderr=fh)
    p.wait()


def c_woif150_repository_state_real():
    # WOIF:135 _repository_state (REAL): :150 run(["git", ...], check=True, capture_output=True, text=True)
    import window_optimizer_integration_final as W
    W._repository_state(ROOT)


def c_woif3929_ssh_run():
    subprocess.run(['ssh', '-q', '-o', 'StrictHostKeyChecking=no', 'michael@192.0.2.1',
                    'pkill -9 -f pwc_worker_service 2>/dev/null; echo ok'],
                   capture_output=True, timeout=10)


def c_woif3947_fuser_run():
    subprocess.run(['fuser', '-k', '5600/tcp'], capture_output=True, timeout=5)


def c_wo1995_convert_run():
    # window_optimizer.py:1995 run(["python3", "convert_survivors_to_binary.py", out], check=True)
    os.chdir(os.path.join(WORK, "fakebin"))
    from subprocess import run
    run(["python3", "convert_survivors_to_binary.py", "survivors.json"], check=True)


def c_co143_pgrep_run():
    subprocess.run(['pgrep', '-f', 'progress_monitor.py'], capture_output=True)


def c_co147_tmux_has_run():
    subprocess.run(['tmux', 'has-session', '-t', 'prng_monitor'], capture_output=True)


def c_co157_tmux_split_run():
    subprocess.run(['tmux', 'split-window', '-h', '-p', '35', 'python3', 'monitor.py'],
                   capture_output=True, text=True)


def c_co168_tmux_new_run():
    subprocess.run(['tmux', 'new-session', '-d', '-s', 'prng_monitor', 'python3', 'monitor.py'],
                   capture_output=True, text=True)


def c_co216_lsof_run():
    subprocess.run(["lsof", "-i", ":5000"], capture_output=True)


def c_co223_popen_new_session():
    subprocess.Popen(["python3", _py_sleeper()], stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    time.sleep(300)


def c_co494_call_shell():
    subprocess.call(_sh("worker") + " >/dev/null 2>&1", shell=True)


def c_co866_popen_shell_preexec():
    proc = subprocess.Popen(_sh("worker"), shell=True, executable="/bin/bash",
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=WORK,
                            env=dict(os.environ), preexec_fn=os.setsid, text=True)
    proc.communicate(timeout=3600)


def _ssh_base():
    return ["ssh", "-q", "-o", "BatchMode=yes", "michael@192.0.2.1"]


def c_pwc1070_ssh_run():
    subprocess.run(_ssh_base() + ["rocm-smi"], capture_output=True, text=True, timeout=45)


def c_pwc1183_shell_run():
    subprocess.run(_sh("ssh") + " x", shell=True, capture_output=True, text=True, timeout=10)


def c_pwc1199_shell_run():
    subprocess.run(_sh("ssh") + " x", shell=True, capture_output=True, text=True, timeout=15)


def c_pwc1328_ssh_run():
    subprocess.run(_ssh_base() + ["rm -rf cache"], capture_output=True, text=True, timeout=30)


def c_pwc1377_popen_pipes():
    proc = subprocess.Popen(_ssh_base() + ["worker"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    proc.wait()


def c_pwc1433_bash_run():
    subprocess.run(["bash", "-c", _sh("worker")], capture_output=True, text=True, timeout=15)


def c_pwc1485_ssh_run():
    subprocess.run(_ssh_base() + ["kill"], capture_output=True, text=True, timeout=15)


def c_pwc1563_ssh_input_run():
    subprocess.run(_ssh_base() + ["cat > s && chmod +x s"], input="#!/bin/sh\n".encode(),
                   capture_output=True, timeout=10)


def c_pwc1576_ssh_run():
    subprocess.run(_ssh_base() + ["bash s"], capture_output=True, text=True, timeout=10)


def c_pwc1641_popen_new_session():
    lf = open(os.path.join(WORK, "pwc.log"), "ab")
    subprocess.Popen([sys.executable, _py_sleeper()], env=dict(os.environ), cwd=WORK,
                     stdout=lf, stderr=lf, start_new_session=True)
    time.sleep(300)


def c_pwc1831_ssh_run():
    subprocess.run(_ssh_base() + ["reap"], capture_output=True, text=True, timeout=60)


def c_pwc2042_run_cwd_env():
    subprocess.run([sys.executable, _py_sleeper()], capture_output=True, text=True,
                   timeout=3600, cwd=WORK, env=dict(os.environ))


def c_zmq535_ssh_run():
    subprocess.run(['ssh', '-q', '-o', 'StrictHostKeyChecking=no', '-o', 'BatchMode=yes',
                    '-o', 'ConnectTimeout=10', 'michael@192.0.2.1', 'bash', '-lc', 'x'],
                   capture_output=True, text=True, timeout=30)


def c_zmq569_popen():
    subprocess.Popen(['python3', _py_sleeper(), '--zeus-host', 'localhost', '--cuda'],
                     env=dict(os.environ), stdout=open(os.path.join(WORK, 'zmq.log'), 'w'),
                     stderr=subprocess.STDOUT)
    time.sleep(300)


def c_zmq642_ssh_run():
    subprocess.run(["ssh", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                    "-o", "StrictHostKeyChecking=no", "michael@192.0.2.1", "bash", "-c", "x"],
                   capture_output=True, text=True, timeout=20)


def c_zmq697_ssh_run():
    c_zmq642_ssh_run()


def c_da711_run_real():
    # miner/dataset_authority.py:710 _run (REAL): subprocess.run(list(cmd), capture_output=True, text=True, timeout)
    from miner.dataset_authority import _run
    _run(["ssh", "michael@192.0.2.1", "true"], 3600)


CASES = {k[2:]: v for k, v in dict(globals()).items() if k.startswith("c_")}
WORK = ""

if __name__ == "__main__":
    case, folder, WORK = sys.argv[1], sys.argv[2], sys.argv[3]
    import window_optimizer_integration_final as W   # the production take (WOIF wrapper)
    W._take_checkpoint_folder_lock(folder, run_id="s434a-" + case, role="fresh-before-partitions")
    with open(os.path.join(WORK, "parent"), "w") as fh:
        fh.write(str(os.getpid()))
    CASES[case]()
    time.sleep(300)
