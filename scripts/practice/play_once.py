"""Call the existing commands for one synthetic selfplay episode."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy


PROC_ROOT = Path("/proc")
WORKER_START_TIMEOUT = 180.0  # range_miner_coordinator.DEFAULT_WORKER_ADMISSION_TIMEOUT


def fingerprints(play, paths):
    result = {}
    for path in paths:
        target = path.resolve()
        if target.is_relative_to(play) and target.is_file():
            digest = hashlib.sha256()
            with target.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            result[str(path.relative_to(play))] = digest.hexdigest()
    return result


PYTHON_RUNS = {
    "watcher_agent", "run_practice_loop", "play_once", "selfplay_orchestrator",
    "window_optimizer", "run_scorer_meta_optimizer", "scripts_coordinator",
    "meta_prediction_optimizer_anti_overfit", "range_miner_coordinator", "range_miner_worker",
    # The programs of Steps 1 to 6 that hold the card or the RAM disk.
    "distributed_worker", "scorer_trial_worker", "full_scoring_worker", "coordinator",
    "train_single_trial", "nn_gpu_worker", "adaptive_meta_optimizer", "prediction_generator",
    "reinforcement_engine", "sieve_gpu_worker", "persistent_worker_coordinator", "pwc_worker_service",
}
SHELL_RUNS = {
    "run_scorer_meta_optimizer.sh", "run_step3_full_scoring.sh", "run_step3_full_scoring_v2.sh",
    "clear_ramdisk.sh",
}

# The window of the practice run (item 54), which these draws are known to pass, in the words of Step 1's
# options. The search record and the Step 1 command both take it from here.
WINDOW = dict(warm_start_window=12, warm_start_offset=25, warm_start_session_idx=1, warm_start_skip_min=0,
              warm_start_skip_max=16, warm_start_fwd_thresh=0.30, warm_start_rev_thresh=0.30)
STEP2_SAMPLE = 450

# Runs in the play's checkout after the draws are made. Main's publisher gives them a version, a pointer
# and a lineage, as in run_practice_loop.py. Main's opener then records the search that Step 1 will run,
# in the play's own prng_analysis.db.
OPEN_SEARCH = """
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
from scripts.make_loop_workspace import cmd_publish
from miner.dataset_authority import resolve_pointer
from utils.step1_search_ledger import Step1SearchLedger, presented_configuration
from window_optimizer import SearchBounds, load_search_bounds_from_config

draws, pointer, result = map(Path, sys.argv[1:4])
trials, seeds = map(int, sys.argv[4:6])
window = json.loads(sys.argv[6])
learn = Path.cwd()
cmd_publish(SimpleNamespace(workspace=str(learn), history=str(draws), upto=len(json.loads(draws.read_text())),
                            lineage_id="practice-play_once-L001", published_utc=None, no_outcome_known=True),
            practice_marker={"stream": {"watch_pointer": str(pointer)}})
frozen = resolve_pointer(str(pointer))
# The same settings as the Step 1 command in main().
settings = dict(prng_type="java_lcg", test_both_modes=True, strategy="bayesian", n_parallel=1,
                enable_pruning=False, window_trials=trials, max_seeds=seeds)
search, _ = Step1SearchLedger(str(learn / "prng_analysis.db")).open_search(
    configuration=presented_configuration(settings, window, load_search_bounds_from_config(),
                                          SearchBounds().session_options),
    range_start=0, range_end_exclusive=seeds,
    dataset=dict(dataset_version_id=frozen.version_id, dataset_sha256=frozen.sha256,
                 input_manifest_sha256=frozen.manifest_sha256, dataset_lineage_id=frozen.dataset_lineage_id),
    opened_reason="operator", opened_by_ref=f"play_once:{os.getpid()}",
    repository_commit=(learn / ".git/HEAD").read_text().strip())
result.write_text(json.dumps({"dataset": frozen.path, "search_id": search.search_id}))
"""


def is_tfm_run(argv):
    if not argv:
        return False
    interpreter = Path(argv[0]).name
    args = iter(argv[1:])
    if re.fullmatch(r"python(?:[0-9]+(?:\.[0-9]+)*)?", interpreter):
        for arg in args:
            if arg.startswith("-m"):
                module = arg[2:] or next(args, "")
                return module.rsplit(".", 1)[-1] in PYTHON_RUNS
            if arg == "--":
                arg = next(args, "")
                break
            if arg in ("-W", "-X", "--check-hash-based-pycs"):
                next(args, None)
            elif not re.fullmatch(r"-(?:[bBdEiIOPqRsSuvx]+|[WX].+)", arg):
                break
        else:
            return False
        return Path(arg).name in {name + ".py" for name in PYTHON_RUNS}
    if interpreter in ("bash", "sh"):
        for arg in args:
            if arg == "--":
                arg = next(args, "")
                break
            if arg in ("-o", "-O"):
                next(args, None)
            elif not re.fullmatch(r"-[leuxv]+", arg):
                break
        else:
            return False
        return Path(arg).name in SHELL_RUNS
    return False


def other_tfm_run():
    ancestors = set()
    pid = os.getpid()
    while pid and pid not in ancestors:
        ancestors.add(pid)
        try:
            stat = (PROC_ROOT / str(pid) / "stat").read_text(errors="replace")
        except FileNotFoundError:
            # An ancestor can exit while the process list is being read.
            break
        pid = int(stat.rsplit(")", 1)[1].split()[1])

    for process in PROC_ROOT.iterdir():
        if not process.name.isdecimal() or int(process.name) in ancestors:
            continue
        try:
            raw = (process / "cmdline").read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            continue
        argv = [os.fsdecode(arg) for arg in raw.removesuffix(b"\0").split(b"\0")] if raw else []
        if is_tfm_run(argv):
            return process.name, argv
    return None


def kill_family(leader):
    """End a process that this play started and every process below it, whatever its session.

    The shape is that of scripts_coordinator.py _kill_trees: /proc, by pid and start time.
    """
    def table():
        found = {}
        for path in Path("/proc").glob("[0-9]*/stat"):
            try:
                rest = path.read_text(errors="replace").rsplit(")", 1)[1].split()
            except (OSError, IndexError):
                continue
            found[int(path.parent.name)] = (int(rest[1]), rest[19], rest[0])
        return found

    def send(pid, signum):
        try:
            os.kill(pid, signum)
        except (ProcessLookupError, PermissionError):
            pass

    family = {}
    while True:  # Hold each process first, so that none starts another one unseen.
        now = table()
        new = {pid: row[1] for pid, row in now.items()
               if pid not in family and (pid == leader or row[0] in family)}
        if not new:
            break
        family.update(new)
        for pid in new:
            send(pid, signal.SIGSTOP)
    for pid in family:
        send(pid, signal.SIGKILL)
    try:
        os.killpg(leader, signal.SIGKILL)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        now = table()
        if not any(pid in now and now[pid][1] == start and now[pid][2] != "Z"
                   for pid, start in family.items()):
            break
        time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new folder for this play")
    parser.add_argument("--commit", default="HEAD", help="source commit in the runner's repository")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--max-seeds", type=int, default=2**24)
    parser.add_argument("--until", choices=["step3"])
    parser.add_argument("--sequence-alignment", choices=["off", "practice"], default="off",
                        help="practice: midday draws only, and a survivor keeps its place (utils/sequence_alignment.py)")
    args = parser.parse_args()
    if not re.fullmatch(r"HEAD|[0-9a-f]{7,40}", args.commit) or min(args.trials, args.max_seeds) < 1:
        parser.error("use HEAD or a commit hash and positive trial and seed counts")

    if args.trials > 1:
        parser.exit(2, "Only one trial is supported until the runner can restart its worker.\n")

    try:
        running = other_tfm_run()
    except (OSError, ValueError, IndexError):
        parser.exit(2, "Cannot check for another TFM run.\n")
    if running:
        pid, argv = running
        parser.exit(2, f"Another TFM run is active: PID {pid} ({' '.join(argv)}).\n")

    source = Path(__file__).resolve().parents[2]
    aligned = args.sequence_alignment == "practice"
    play = args.folder.parent.resolve() / args.folder.name
    try:
        play.mkdir(mode=0o700)
    except FileExistsError:
        parser.exit(2, f"Play folder already exists: {play}\n")
    except OSError as exc:
        parser.exit(2, f"Cannot create play folder: {exc}\n")
    learn, spec = play / "learn", play / "spec.json"
    prefix, truth = (learn / "data/practice" / part for part in ("prefix", "truth"))
    dataset = prefix / "daily3_practice.json"
    stage, spool, episode = (play / name for name in ("st1", "spool", "episode.json"))
    for folder in (stage, spool, play / "tmp", play / "home"):
        folder.mkdir(mode=0o700)
    env = dict(PATH=os.environ["PATH"], HOME=str(play / "home"), TMPDIR=str(play / "tmp"),
               XDG_CACHE_HOME=str(play / "home/.cache"), CUPY_CACHE_DIR=str(play / "cupy"),
               PYTHONPATH=str(learn), LD_LIBRARY_PATH=os.environ.get("LD_LIBRARY_PATH", ""),
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    python = sys.executable
    surv, train, hold, config, pin, scored = (
        learn / name for name in ("bidirectional_survivors_binary.npz", "train_history.json",
                                  "holdout_history.json", "optimal_scorer_config.json",
                                  "optimal_scorer_config.pin.json", "survivors_with_scores.json")
    )
    active = None
    worker = None
    stopped = None

    def stop(signum, _frame):
        nonlocal stopped
        stopped = signum
        if active is not None:
            kill_family(active.pid)

    def wait_for_step1(child):
        deadline = time.monotonic() + WORKER_START_TIMEOUT
        while not stopped:
            if child.poll() is not None:
                raise RuntimeError("Step 1 ended before listening on port 5700.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                listeners = subprocess.run(
                    ["ss", "-Hlnpt", "sport = :5700"], capture_output=True, text=True,
                    timeout=remaining, check=True,
                ).stdout
            except subprocess.TimeoutExpired:
                break
            except (OSError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(f"Cannot check whether Step 1 is listening: {exc}.") from exc
            if f"pid={child.pid}," in listeners and time.monotonic() < deadline:
                if child.poll() is not None:
                    raise RuntimeError("Step 1 ended before listening on port 5700.")
                return
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        if not stopped:
            raise RuntimeError("Step 1 did not listen on port 5700 in time.")

    def run(name, command, reads=(), writes=(), *, optional_writes=(), then=None, worker_command=None):
        nonlocal active, worker
        log = play / f"{name}.log"
        row = dict(step=name, command=list(map(str, command)), started=datetime.now(timezone.utc).isoformat(),
                   reads=fingerprints(play, reads), log=log.name)
        if then:
            row["then_command"] = list(map(str, then))
        try:
            with log.open("wb") as out:
                for cmd in (command, then) if then else (command,):
                    if stopped:
                        break
                    cwd = play if name == "clone" and cmd is command else learn
                    active = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                              stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                    if worker_command:
                        wait_for_step1(active)
                    if worker_command and not stopped:
                        with (play / "worker.log").open("wb") as worker_log:
                            worker = subprocess.Popen(worker_command, cwd=learn,
                                                      env=dict(env, CUDA_VISIBLE_DEVICES="0"),
                                                      stdin=subprocess.DEVNULL, stdout=worker_log,
                                                      stderr=subprocess.STDOUT, start_new_session=True)
                        row.update(worker_command=list(map(str, worker_command)), worker_pid=worker.pid)
                    if stopped:
                        stop(stopped, None)
                    row["exit_code"] = active.wait()
                    active = None
                    if row["exit_code"]:
                        break
        except (OSError, RuntimeError) as exc:
            code = active.poll() if active is not None else None
            row.update(exit_code=code or 1, error=str(exc))
            if active is not None:
                stop_child = active
                active = None
                kill_family(stop_child.pid)
                stop_child.wait()
        finally:
            if worker is not None:
                kill_family(worker.pid)
                row["worker_exit_code"] = worker.wait()
                worker = None
        row.update(ended=datetime.now(timezone.utc).isoformat(), stop_signal=stopped,
                   writes=fingerprints(play, (*writes, *optional_writes)), exit_code=row.get("exit_code"))
        if not stopped and row["exit_code"] == 0:
            missing = [str(path.relative_to(play)) for path in writes
                       if str(path.relative_to(play)) not in row["writes"]]
            if missing:
                row.update(exit_code=1, error=f"Missing required output: {', '.join(missing)}.")
        with log.open("rb") as out:
            out.seek(max(0, log.stat().st_size - 8192))
            tail = out.read().decode(errors="replace")
        if name == "episode":
            row["episode_output"] = tail
        with (play / "report.jsonl").open("a") as report:
            report.write(json.dumps(row) + "\n")
        if stopped:
            parser.exit(128 + stopped, f"{name} stopped by signal {stopped}.\n")
        if row["exit_code"]:
            if "error" in row:
                message = row["error"]
                if message == "Step 1 ended before listening on port 5700." and tail.splitlines():
                    message += " " + tail.splitlines()[-1]
                print(message, file=sys.stderr)
            for line in tail.splitlines():
                if name in ("step2", "step3") and "Refused: Steps 2-3 run only on WATCHER's set" in line:
                    print(line, file=sys.stderr)
                    print("item 54 must land first.", file=sys.stderr)
                    break
            code = row["exit_code"]
            parser.exit(code if code > 0 else 128 - code, f"{name} failed (exit {code}). See {log}.\n")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:  # Honor nohup.
        signal.signal(signal.SIGHUP, stop)
    run("clone", ["git", "clone", "--no-local", "--no-checkout", source, learn],
        writes=[learn / ".git/HEAD"], then=["git", "checkout", "--detach", args.commit])
    mappings = learn / "schemas/field_mappings.json"  # Not in git, so a fresh copy lacks it.
    if (source / "schemas/field_mappings.json").is_file():
        mappings.parent.mkdir(exist_ok=True)
        shutil.copy2(source / "schemas/field_mappings.json", mappings)
    # The draws of the practice run (item 54).
    calendar = {"start_date": "2021-06-01"}
    if aligned:     # one session: the sieve, Step 3 and Step 6 lay a survivor on the draws of one session
        calendar["sessions"] = ["midday"]
    spec.write_text(json.dumps({"name": "lr54_skip3", "calendar": calendar,
                                "consumption": {"default": {"pre": 3, "post": 0,
                                                            "anomaly": {"prob": 0.0, "units": 0}}}}))
    pointer, opened = learn / "data/practice/play_once/daily3_current.json", play / "search.json"
    run("draws", [python, "scripts/practice/practice_streams.py", "--spec", spec, "--workspace", prefix,
                  "--truth-dir", truth, "--holdout", "14"], [spec],
        [dataset, truth / "manifest.json", truth / "TRUTH_DO_NOT_FEED_TO_PIPELINE.json",
         truth / "FULL_STREAM_DO_NOT_FEED_TO_PIPELINE.json", opened],
        optional_writes=[pointer, learn / "prng_analysis.db"],
        then=[python, "-c", OPEN_SEARCH, dataset, pointer, opened, str(args.trials), str(args.max_seeds),
              json.dumps(WINDOW)])
    search = json.loads(opened.read_text())
    dataset = Path(search["dataset"])  # The published version of the same draws.
    (learn / "optuna_studies").mkdir(exist_ok=True)
    run("step1", [python, "-u", "window_optimizer.py", "--strategy", "bayesian", "--lottery-file", dataset,
                  "--trials", str(args.trials), "--test-both-modes",
                  *(str(part) for key, value in WINDOW.items() for part in ("--" + key.replace("_", "-"), value)),
                  "--max-seeds", str(args.max_seeds), "--seed-start", "0",
                  "--prng-type", "java_lcg", "--step1-objective", "bidirectional_count", "--use-range-miner",
                  "--execution-set-nodes", "localhost", "--worker-pool-size", "1", "--study-name", "play_once",
                  "--staging-dir", stage, "--miner-output-dir", spool,
                  "--step1-search-id", search["search_id"]], [dataset, mappings],
        [surv, train, hold, learn / "optimal_window_config.json", play / "worker.log"],
        worker_command=[python, "miner/range_miner_worker.py", "--host", "127.0.0.1", "--port", "5700",
                        "--gpu-id", "0", "--device-index", "0", "--miner-output-dir", spool])
    with numpy.load(surv) as survivors:
        kept = len(survivors["seeds"])
    if kept < STEP2_SAMPLE:
        parser.exit(1, f"Step 1 kept {kept} survivors, Step 2 needs {STEP2_SAMPLE}.\n")

    sys.path.insert(0, str(learn))
    try:
        from execution_set import resolve_execution_set
        from step23_endpoints import handdown_set_id
        local = resolve_execution_set(backend="legacy", invoked_by="play_once",
                                      declared_nodes=["localhost"], repo_root=str(learn))
        if local.remote_execution:
            raise ValueError("the execution set contains a remote node")
        env.update(TFM_RIG_PROFILE=local.rig_profile, TFM_RIG_SET_ID=handdown_set_id(local),
                   TFM_EXECUTION_SET_NODES="localhost")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"step2 could not resolve the local execution set: {exc}\n")
    run("step2", ["bash", "run_scorer_meta_optimizer.sh", "100", "--sample-size", str(STEP2_SAMPLE),
                  "--step2-config-mode", "pin"], [surv, train, hold], [config, pin])
    if aligned:     # the setting: Step 3 reads it from this marker (agents/watcher_loop.py aligned_workspace)
        from agents.watcher_loop import MARKER_NAME, PRACTICE_SCHEMA, SCHEMA_WORKSPACE
        marker = {"schema": SCHEMA_WORKSPACE, "mode": "replay", "workspace": str(learn),
                  "execution_set_nodes": "localhost",
                  "practice": {"schema": PRACTICE_SCHEMA, "sequence_alignment": "practice"},
                  "stream": {"stream_id": "play_once", "watch_pointer": str(pointer),
                             "ledger_dir": str(pointer.parent)}}
        (learn / MARKER_NAME).write_text(json.dumps(marker))
    run("step3", ["bash", "run_step3_full_scoring.sh", "--survivors", surv.name, "--config", config.name,
                  "--step2-apply", "on"], [surv, config, pin, train, hold],
        [scored, learn / "survivors_with_scores.step2_binding.json",
         learn / "survivors_with_scores.history_inputs.json"])
    if args.until:
        for path in (scored, train, config, learn / "models/reinforcement"):
            print(path)
        return
    run("episode", [python, "selfplay_orchestrator.py", "--single-episode", "--survivors", scored,
                    "--survivors-dataset", dataset, "--project-root", learn, "--fold-work-root", play / "folds",
                    "--run-id", "play_once", "--episode-record", episode],
        [scored, surv, dataset], [episode], optional_writes=[learn / "learned_policy_candidate.json"])


if __name__ == "__main__":
    main()
