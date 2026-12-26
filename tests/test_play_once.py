"""Exercise the runner with made-up files and programs in each test's temporary folder."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import socket
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
STEPS = ("clone", "draws", "step1", "step2", "step3", "episode")
FILES = {
    "draws": ["data/practice/prefix/daily3_practice.json", "data/practice/truth/manifest.json",
              "data/practice/truth/TRUTH_DO_NOT_FEED_TO_PIPELINE.json",
              "data/practice/truth/FULL_STREAM_DO_NOT_FEED_TO_PIPELINE.json"],
    "step1": ["bidirectional_survivors_binary.npz", "train_history.json", "holdout_history.json", "optimal_window_config.json"],
    "step2": ["optimal_scorer_config.json", "optimal_scorer_config.pin.json"],
    "step3": ["survivors_with_scores.json", "survivors_with_scores.step2_binding.json",
              "survivors_with_scores.history_inputs.json"],
    "episode": ["../episode.json"],
}
PROGRAM = """
import json, os, pathlib, signal, sqlite3, subprocess, sys, time
step = STEP
args = sys.argv[1:]
if step == "clone":
    if args[0] == "clone":
        pathlib.Path(args[-1]).mkdir()
    else:
        import shutil
        shutil.copytree(FIXTURE / "programs", pathlib.Path.cwd(), dirs_exist_ok=True)
        pathlib.Path(".git").mkdir()
        pathlib.Path(".git/HEAD").write_text("made up")
        sys.exit(0)
if step == "pgrep":
    import re
    if ACTION == "probe-error":
        sys.exit(2)
    for path in PROC.glob("*/cmdline"):
        if re.search(args[-1], path.read_bytes().replace(b"\\0", b" ").decode()):
            print(path.parent.name)
    sys.exit(0)
if step == "ss":
    assert args == ["-Hlnpt", "sport = :5700"]
    marker = PLAY / "listener.pid"
    if marker.exists():
        print(f'LISTEN 0 8 127.0.0.1:5700 0.0.0.0:* users:(("python",pid={marker.read_text()},fd=3))')
    sys.exit(0)
if step == "worker":
    if not pathlib.Path("../listener.pid").exists():
        pathlib.Path("../early-worker").touch()
    pathlib.Path("../worker.pid").write_text(str(os.getpid()))
    signal.pause()
    sys.exit(0)
print(json.dumps({"step": step, "args": args, "profile": os.getenv("TFM_RIG_PROFILE"),
                  "set_id": os.getenv("TFM_RIG_SET_ID"),
                  "nodes": os.getenv("TFM_EXECUTION_SET_NODES")}), flush=True)
if ACTION in ("stop-" + step, "hangup-" + step) and ACTION != "hangup-step1":
    (PLAY / "stopped.pid").write_text(str(os.getpid()))
    os.kill(os.getppid(), signal.SIGHUP if ACTION.startswith("hangup") else signal.SIGTERM)
    signal.pause()
if ACTION == "family-" + step:
    child = subprocess.Popen(["sleep", "60"], start_new_session=True)
    (PLAY / "child.pid").write_text(str(child.pid))
    os.kill(os.getppid(), signal.SIGTERM)
    signal.pause()
if ACTION == "fail-" + step:
    sys.exit(9)
if ACTION == "f1-" + step:
    os.environ.pop("TFM_EXECUTION_SET_NODES")
    sys.exit(subprocess.call([sys.executable, "step23_endpoints.py", "profile",
                              "--config", "distributed_config.json"]))
if ACTION == "item54" and step in ("step2", "step3"):
    for request, expected in (("profile", "local-test"), ("hosts", "localhost"),
                              ("remote-hosts", ""), ("map", "localhost localhost"),
                              ("describe", "profile=local-test endpoints=localhost->localhost")):
        actual = subprocess.check_output([sys.executable, "step23_endpoints.py", request,
                                          "--config", "distributed_config.json"], text=True)
        assert actual.strip() == expected, (request, actual)
if ACTION == "study" and step == "step1":
    with sqlite3.connect("optuna_studies/made_up.db") as db:
        db.execute("CREATE TABLE trial (id INTEGER)")
if ACTION == "preload" and step in ("step2", "step3"):
    inputs = ["bidirectional_survivors_binary.npz", "train_history.json", "holdout_history.json"]
    if step == "step3":
        inputs.append("optimal_scorer_config.json")
    subprocess.run(["bash", "-ec", 'source ramdisk_preload.sh; preload_ramdisk "$@"', step, *inputs],
                   env=dict(os.environ, RAMDISK_STEP_ID=step[-1]), check=True)
for name in OUTPUTS:
    target = pathlib.Path(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if name.endswith(".npz"):
        import numpy
        numpy.savez(target, seeds=numpy.arange(449 if ACTION == "few" else 450), play=PLAY.name)
    elif ACTION != "missing-" + step or name != OUTPUTS[-1]:
        target.write_text(PLAY.name if ACTION == "preload" else "made up")
if step == "step1":
    if ACTION == "no-listener":
        time.sleep(3)
        sys.exit(0)
    if ACTION == "early-exit":
        print("made-up study error", file=sys.stderr)
        sys.exit(0)
    if ACTION == "delayed-listener":
        time.sleep(.25)
    pathlib.Path("../listener.pid").write_text(str(os.getpid()))
    while not pathlib.Path("../worker.pid").exists():
        time.sleep(.01)
    if ACTION == "hangup-step1":
        (PLAY / "stopped.pid").write_text(str(os.getpid()))
        os.kill(os.getppid(), signal.SIGHUP)
        signal.pause()
    if ACTION == "search":
        # What Step 1 leaves behind for the episode, written by Step 1's own check and the real ledgers.
        import dataclasses
        from miner.dataset_authority import freeze_for_run
        from utils.run_finalizer import RunArtifactResult
        from utils.seed_coverage_ledger import CoverageLedger
        from window_optimizer_integration_final import _step1_search_preflight
        options = dict(zip(args, args[1:]))
        frozen = freeze_for_run(options["--lottery-file"], run_label="made-up play")
        seeds, trials = int(options["--max-seeds"]), int(options["--trials"])
        context = _step1_search_preflight(
            step1_search_id=options.get("--step1-search-id", ""), prng_base=options["--prng-type"],
            test_both_modes="--test-both-modes" in args, seed_start=int(options["--seed-start"]),
            seed_count=seeds, max_iterations=trials, resume_study="--resume-study" in args,
            study_name=options["--study-name"], n_parallel=1)
        generation = pathlib.Path(".s172_accumulator/generations/made-up")
        generation.mkdir(parents=True)
        (generation / "provenance.json").write_text(json.dumps({"generation_id": "made-up", "run_id": "made-up"}))
        if context:
            ledger, search = context["ledger"], context["record"].search_id
            chunk = ledger.chunk_open(search_id=search, seed_start=0, seed_end_exclusive=seeds,
                                      study_name="made-up", study_trials_at_open=0, budget_target=trials,
                                      checkpoint_run_id="made-up")
            values = {field.name: "made-up" for field in dataclasses.fields(RunArtifactResult)}
            values.update(prng_base="java_lcg", skip_modes_executed=context["record"].required_modes, seed_start=0,
                          seed_count=seeds, seed_end_exclusive=seeds, artifact_sha256="a" * 64,
                          repository_tree_clean=True)
            artifact = RunArtifactResult(**values)
            coverage = CoverageLedger("prng_analysis.db").record_publication(
                artifact, dataset_sha256=frozen.sha256, study_identity="made-up")
            ledger.record_chunk_link(search_id=search, chunk_id=chunk["chunk_id"], artifact=artifact,
                                     coverage=coverage, trial_counts={"complete": trials})
"""

PROGRAMS = {
    "draws": "scripts/practice/practice_streams.py",
    "step1": "window_optimizer.py",
    "worker": "miner/range_miner_worker.py",
    "step2": "run_scorer_meta_optimizer.sh",
    "step3": "run_step3_full_scoring.sh",
    "episode": "selfplay_orchestrator.py",
}


def write_preload(work, bin_dir, ramdisk):
    preload = (ROOT / "ramdisk_preload.sh").read_text()
    (work / "ramdisk_preload.sh").write_text(preload.replace("/dev/shm/prng", str(ramdisk)))
    bin_dir.mkdir()
    for name, script in {
        "df": "#!/bin/sh\nprintf 'header\\nfs 100 0 100 0%% tmp\\n'\n",
        "ssh": "#!/bin/sh\nexit 99\n",
        "scp": "#!/bin/sh\nexit 99\n",
    }.items():
        executable = bin_dir / name
        executable.write_text(script)
        executable.chmod(0o700)


def run(tmp_path, action="", options=(), existing=False, *, play_name="play", processes=(), starter=False):
    fixture = tmp_path / ("source-" + play_name)
    play = tmp_path / play_name
    ramdisk = tmp_path / "ramdisk"
    proc_root = fixture / "proc"
    proc_root.mkdir(parents=True)
    for pid, argv in enumerate(processes, 1000000):
        folder = proc_root / str(pid)
        folder.mkdir()
        (folder / "cmdline").write_bytes(b"\0".join(os.fsencode(arg) for arg in (*argv, "")))
    if action == "preload":
        (fixture / "programs").mkdir()
        write_preload(fixture / "programs", fixture / "bin", ramdisk)
    for step, name in {"clone": "bin/git", "ss": "bin/ss", "pgrep": "bin/pgrep", **{s: "programs/" + p for s, p in PROGRAMS.items()}}.items():
        path = fixture / name
        path.parent.mkdir(parents=True, exist_ok=True)
        program = (f"from pathlib import Path\nSTEP = {step!r}\nACTION = {action!r}\n"
                   f"FIXTURE = Path({str(fixture)!r})\nPLAY = Path({str(play)!r})\n"
                   f"PROC = Path({str(proc_root)!r})\nOUTPUTS = {FILES.get(step, [])!r}\n" + PROGRAM)
        if name.endswith(".sh"):
            program = f"exec {sys.executable} - \"$@\" <<'PYTHON'\n{program}\nPYTHON\n"
        if action == "search" and step == "step1":  # Imported, it is main's own module.
            program = ("import sys\nif __name__ == '__main__':\n"
                       f"    exec({program!r})\nelse:\n"
                       "    from importlib.util import module_from_spec, spec_from_file_location\n"
                       f"    spec = spec_from_file_location(__name__, {str(ROOT / 'window_optimizer.py')!r})\n"
                       "    sys.modules[__name__] = module_from_spec(spec)\n"
                       "    spec.loader.exec_module(sys.modules[__name__])\n")
        path.write_text(f"#!{sys.executable}\n" + program)
        path.chmod(0o700)
    programs = fixture / "programs"
    if action == "search":  # Main's own generator, publisher and opener; other modules are read from ROOT.
        for name in ("scripts/practice/practice_streams.py", "pool_contract.py", "distributed_config.json"):
            shutil.copyfile(ROOT / name, programs / name)
        (programs / "sitecustomize.py").write_text(
            "import os, sys\n"
            f"sys.path.append({str(ROOT)!r})\n"
            "sys.dont_write_bytecode = True\n"
            "os.environ['CUDA_VISIBLE_DEVICES'] = ''\n"
        )
    else:  # Stands in for the publisher and the opener.
        (programs / "scripts/make_loop_workspace.py").write_text(
            "import json, pathlib, sys\n"
            "pathlib.Path(sys.argv[3]).write_text(json.dumps("
            "{'dataset': sys.argv[1], 'search_id': 'made-up'}))\n"
            "sys.exit(0)\n"
        )
    (fixture / "programs/execution_set.py").write_text(
        "from types import SimpleNamespace\n"
        "def resolve_execution_set(**kw):\n"
        "    assert kw['declared_nodes'] == ['localhost']\n"
        "    return SimpleNamespace(rig_profile='local-test', remote_execution=False)\n"
    )
    (fixture / "programs/step23_endpoints.py").write_text(
        "def handdown_set_id(xs): return 'fixture-set'\n"
        "if __name__ == '__main__': print('localhost')\n"
    )
    if action.startswith("f1-") or action in ("item54", "preload"):
        for name in ("execution_set.py", "step23_endpoints.py"):
            shutil.copyfile(ROOT / name, programs / name)
        nodes = [
            dict(node_id=node, config_hostname=node, worker_hostname=socket.gethostname() if node == "localhost" else node,
                 local=node == "localhost", endpoints={"local-test": node})
            for node in ("localhost", "rig.invalid")
        ]
        (programs / "rig_profiles_config.json").write_text(json.dumps(dict(
            manifest_schema_version=1, default_profile="local-test", profiles=["local-test"],
            nodes=nodes,
        )))
        (programs / "distributed_config.json").write_text(json.dumps({"nodes": [
            {"hostname": n["node_id"], "gpu_count": 1} for n in nodes
        ]}))
    runner = fixture / "scripts/practice/play_once.py"
    runner.parent.mkdir(parents=True)
    if (ROOT / "scripts/practice/play_once.py").exists():
        shutil.copyfile(ROOT / "scripts/practice/play_once.py", runner)
    (fixture / "schemas").mkdir()
    (fixture / "schemas/field_mappings.json").write_text("made-up mappings")
    driver = fixture / "driver.py"
    driver.write_text(
        "import os, runpy, sys\n"
        "from pathlib import Path\n"
        "sys.argv.pop(0)\n"
        "module = runpy.run_path(sys.argv[0])\n"
        "main = module['main']\n"
        f"root = Path({str(proc_root)!r})\n"
        "for pid, parent in ((os.getpid(), os.getppid()), (os.getppid(), 999999)):\n"
        "    folder = root / str(pid)\n"
        "    folder.mkdir(exist_ok=True)\n"
        "    (folder / 'stat').write_text(f'{pid} (fake name) S {parent} 0')\n"
        f"    if pid == os.getpid() or {starter!r}:\n"
        "        (folder / 'cmdline').write_bytes(b'python3\\0play_once.py\\0')\n"
        + ("root = root / 'absent'\n" if action == "probe-error" else "")
        + f"main.__globals__.update(WORKER_START_TIMEOUT=1.5, RAMDISK_BASE={str(ramdisk)!r}, PROC_ROOT=root)\n"
        "main()\n"
    )
    if existing:
        play.mkdir()
        (play / "sentinel").write_text("untouched")
    env = dict(os.environ, PATH=str(fixture / "bin") + os.pathsep + os.environ["PATH"],
               TFM_RIG_PROFILE="config", TFM_RIG_SET_ID="stale")
    before = {p: p.read_bytes() for p in fixture.rglob("*") if p.is_file() and proc_root not in p.parents}
    dirs = set(tmp_path.iterdir())
    proc = subprocess.run([sys.executable, str(driver), str(runner), str(play), *options],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
    assert set(tmp_path.iterdir()) <= dirs | {play, ramdisk}, proc.stderr
    assert before == {p: p.read_bytes() for p in fixture.rglob("*") if p.is_file() and proc_root not in p.parents}
    for pidfile in (play / "worker.pid", play / "stopped.pid", play / "child.pid"):
        if not pidfile.exists():
            continue
        pid = int(pidfile.read_text())
        try:
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                continue
        except (FileNotFoundError, ProcessLookupError):
            continue
        os.kill(pid, signal.SIGKILL)
        pytest.fail(f"stand-in process {pid} survived {proc.returncode}")
    return proc, play


def report(play):
    return [json.loads(line) for line in (play / "report.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("until", [False, True])
def test_success(tmp_path, until):
    options = ("--until", "step3", "--max-seeds", "23") if until else ()
    proc, play = run(tmp_path, options=options)
    assert proc.returncode == 0, proc.stderr
    rows = report(play)
    assert [r["step"] for r in rows] == list(STEPS[:5] if until else STEPS)
    assert all(r["started"] <= r["ended"] and r["exit_code"] == 0 for r in rows)
    assert "--holdout" in rows[1]["command"] and rows[1]["command"][-1] == "14"
    args = json.loads((play / "step1.log").read_text())["args"]
    for flag, value in (("--trials", "1"), ("--max-seeds", "23" if until else "16777216"),
                        ("--execution-set-nodes", "localhost"), ("--worker-pool-size", "1"),
                        ("--step1-objective", "bidirectional_count"), ("--prng-type", "java_lcg")):
        assert args[args.index(flag) + 1] == value
    assert "--use-range-miner" in args
    assert rows[3]["command"][-5:] == ["100", "--sample-size", "450", "--step2-config-mode", "pin"]
    assert rows[4]["command"][-6:] == ["--survivors", "bidirectional_survivors_binary.npz",
                                        "--config", "optimal_scorer_config.json", "--step2-apply", "on"]
    for step in ("step2", "step3"):
        data = json.loads((play / f"{step}.log").read_text())
        assert (data["profile"], data["set_id"], data["nodes"]) == ("local-test", "fixture-set", "localhost")
    digest = hashlib.sha256(b"made up").hexdigest()
    assert digest in rows[1]["writes"].values()
    assert digest in rows[2]["reads"].values()
    assert (play / "learn/schemas/field_mappings.json").read_text() == "made-up mappings"
    assert "learn/schemas/field_mappings.json" in rows[2]["reads"]
    if until:
        assert all(str(play / "learn" / name) in proc.stdout for name in
                   ("survivors_with_scores.json", "train_history.json", "optimal_scorer_config.json", "models/reinforcement"))
        assert not (play / "episode.json").exists()
    else:
        cmd = rows[-1]["command"]
        assert cmd.count("--single-episode") == 1
        assert cmd[cmd.index("--survivors-dataset") + 1].endswith("/prefix/daily3_practice.json")
        assert rows[-1]["episode_output"]
        assert digest in rows[-1]["writes"].values()


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("action,code", [("fail", 9), ("stop", 143)])
def test_interrupted(tmp_path, step, action, code):
    proc, play = run(tmp_path, f"{action}-{step}")
    assert proc.returncode == code, proc.stderr
    rows = report(play)
    assert [r["step"] for r in rows] == list(STEPS[:STEPS.index(step) + 1])
    assert rows[-1]["stop_signal"] == (signal.SIGTERM if action == "stop" else None)
    assert step in proc.stderr
    if step != "clone":
        assert (play / "learn").is_dir()


@pytest.mark.parametrize("step", ["step2", "step3"])
def test_f1(tmp_path, step):
    proc, play = run(tmp_path, f"f1-{step}")
    assert proc.returncode == 2
    assert report(play)[-1]["step"] == step
    assert "Refused: Steps 2-3 run only on WATCHER's set" in proc.stderr
    assert "item 54 must land first" in proc.stderr


def test_existing(tmp_path):
    proc, play = run(tmp_path, existing=True)
    assert proc.returncode != 0
    assert "already exists" in proc.stderr
    assert list(play.iterdir()) == [play / "sentinel"]


def test_dates(tmp_path):
    from scripts.practice.practice_streams import build_practice, split_published
    from utils.gate_reservation import ReservationError, check_read_span

    proc, play = run(tmp_path)
    assert proc.returncode == 0, proc.stderr
    spec = json.loads((play / "spec.json").read_text())
    cfg = json.loads((ROOT / "configs/walk_forward_gate.json").read_text())
    cfg["reservation"]["dataset_path"] = str(tmp_path / "absent.json")
    config = tmp_path / "reservation.json"
    config.write_text(json.dumps(cfg))
    assert spec["calendar"] == {"start_date": "2021-06-01"}  # The draws of the practice run.
    assert spec["consumption"]["default"] == {"pre": 3, "post": 0, "anomaly": {"prob": 0.0, "units": 0}}
    for label, settings in (("default", {}), ("runner", spec)):
        rows, _ = build_practice(settings)
        published, held = split_published(rows, 14)
        assert len(published) == 786 and len(held) == 14
        assert {(r["date"], r["session"]) for r in published}.isdisjoint(
            (r["date"], r["session"]) for r in held
        )
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps(published))
        if label == "default":
            with pytest.raises(ReservationError, match="inside slice B"):
                check_read_span((0, 10), purpose="selfplay_sieve_params", dataset_path=path, config_path=config)
        else:
            assert check_read_span((0, 10), purpose="selfplay_sieve_params", dataset_path=path,
                                   config_path=config)["binding"]["match"] == "foreign_disjoint_dates"


def test_worker_waits_for_listener(tmp_path):
    proc, play = run(tmp_path, "delayed-listener")
    assert proc.returncode == 0, proc.stderr
    assert not (play / "early-worker").exists()
    assert report(play)[2]["worker_pid"]


@pytest.mark.parametrize("action, sentence", [
    ("early-exit", "Step 1 ended before listening on port 5700."),
    ("no-listener", "Step 1 did not listen on port 5700 in time."),
])
def test_worker_never_starts_without_listener(tmp_path, action, sentence):
    proc, play = run(tmp_path, action)
    assert proc.returncode == 1
    assert sentence in proc.stderr
    assert report(play)[-1]["step"] == "step1"
    assert not (play / "worker.log").exists()


def test_study_directory(tmp_path):
    proc, play = run(tmp_path, "study")
    assert proc.returncode == 0, proc.stderr
    assert (play / "learn/optuna_studies/made_up.db").is_file()


def test_step1_early_exit_shows_last_log_line(tmp_path):
    proc, _ = run(tmp_path, "early-exit")
    assert proc.returncode == 1
    assert "Step 1 ended before listening on port 5700. made-up study error" in proc.stderr


@pytest.mark.parametrize("ordinary_step3", [False, True])
def test_repeat_with_preload(tmp_path, ordinary_step3):
    if ordinary_step3:
        previous = tmp_path / "ordinary"
        previous.mkdir()
        inputs = ("bidirectional_survivors_binary.npz", "optimal_scorer_config.json",
                  "train_history.json", "holdout_history.json")
        for name in (*inputs, "old_only.json"):
            (previous / name).write_text("previous Step 3")
        write_preload(previous, previous / "bin", tmp_path / "ramdisk")
        (previous / "step23_endpoints.py").write_text("print('localhost')\n")
        env = dict(PATH=str(previous / "bin") + os.pathsep + os.environ["PATH"],
                   RAMDISK_STEP_ID="3", TFM_RIG_PROFILE="local-test")
        subprocess.run(["bash", "-ec", 'source ramdisk_preload.sh; preload_ramdisk "$@"',
                        "step3", *inputs, "old_only.json"], cwd=previous, env=env, check=True)
    for name in ("first", "second"):
        proc, play = run(tmp_path, "preload", play_name=name)
        assert proc.returncode == 0, proc.stderr
        assert report(play)[-1]["step"] == "episode"
        for step in (2, 3):
            target = tmp_path / f"ramdisk/step{step}"
            assert (target / ".ready").is_file()
            survivors = "bidirectional_survivors_binary.npz"
            assert (target / survivors).read_bytes() == (play / "learn" / survivors).read_bytes()
            assert (target / "train_history.json").read_text() == name
            assert not (target / "old_only.json").exists()


@pytest.mark.parametrize("step", STEPS)
def test_hangup(tmp_path, step):
    proc, play = run(tmp_path, "hangup-" + step)
    assert proc.returncode == 128 + signal.SIGHUP
    assert report(play)[-1]["step"] == step
    assert report(play)[-1]["stop_signal"] == signal.SIGHUP


@pytest.mark.parametrize("argv", [
    ("python3", "agents/watcher_agent.py"),
    ("python3", "-m", "agents.watcher_agent"),
    ("python3", "scripts/practice/run_practice_loop.py", "run"),
    ("python3", "-m", "scripts.practice.run_practice_loop", "run"),
    ("python3", "-u", "window_optimizer.py"),
    ("/bin/bash", "./run_scorer_meta_optimizer.sh"),
    ("bash", "--", "run_step3_full_scoring.sh"),
    ("python3", "meta_prediction_optimizer_anti_overfit.py"),
    ("python3", "scripts_coordinator.py"),
    ("python3", "miner/range_miner_coordinator.py"),
    ("python3", "miner/range_miner_worker.py"),
    ("python3", "selfplay_orchestrator.py"),
    ("python3", "scripts/practice/play_once.py"),
])
def test_active_process_named(tmp_path, argv):
    proc, play = run(tmp_path, processes=[argv])
    assert proc.returncode == 2
    assert f"Another TFM run is active: PID 1000000 ({' '.join(argv)})" in proc.stderr
    assert not play.exists()


def test_other_commands_ignored(tmp_path):
    proc, _ = run(tmp_path, processes=[
        ("vim", "window_optimizer.py"),
        ("tail", "-f", "logs/window_optimizer.py.log"),
        ("python3", "-m", "pytest", "tests/test_play_once.py"),
        ("grep", "-rn", "x", "selfplay_orchestrator.py"),
        ("timeout", "60", "python3", "scripts/practice/play_once.py"),
        ("bash", "-c", "cd X && python3 scripts/practice/play_once.py"),
        ("python3", "-c", "pass", "window_optimizer.py"),
        ("python3", "other.py", "window_optimizer.py"),
    ])
    assert proc.returncode == 0, proc.stderr


def test_starter_ignored(tmp_path):
    proc, _ = run(tmp_path, starter=True)
    assert proc.returncode == 0, proc.stderr


def test_failed_process_probe_refused(tmp_path):
    proc, play = run(tmp_path, "probe-error")
    assert proc.returncode == 2
    assert "Cannot check for another TFM run." in proc.stderr
    assert not play.exists()


@pytest.mark.parametrize("step", STEPS[1:])
def test_missing_output_fails(tmp_path, step):
    proc, play = run(tmp_path, "missing-" + step)
    assert proc.returncode == 1
    row = report(play)[-1]
    assert row["step"] == step
    assert row["exit_code"] == 1
    assert Path(FILES[step][-1]).name in row["error"]


def test_multiple_trials_refused(tmp_path):
    proc, play = run(tmp_path, options=("--trials", "2"))
    assert proc.returncode == 2
    assert proc.stderr == "Only one trial is supported until the runner can restart its worker.\n"
    assert not play.exists()


def test_result_pointers(tmp_path):
    proc, play = run(tmp_path)
    assert proc.returncode == 0, proc.stderr
    rows = report(play)
    digest = hashlib.sha256(b"made up").hexdigest()
    # Step 1's window config also carries the bidirectional survivor count.
    assert rows[2]["writes"]["learn/optimal_window_config.json"] == digest
    assert rows[-1]["writes"]["episode.json"] == digest


def test_item54_localhost(tmp_path):
    proc, play = run(tmp_path, "item54")
    assert proc.returncode == 0, proc.stderr + (play / "step2.log").read_text()
    assert [row["step"] for row in report(play)] == list(STEPS)


def test_episode_can_tell_what_the_search_read(tmp_path):
    from utils.gate_reservation import check_read_span, configured_horizon_source
    from utils.search_horizon import horizon_exclusive, require_agreement

    proc, play = run(tmp_path, "search")
    logs = "".join(path.read_text() for path in play.glob("*.log"))
    assert proc.returncode == 0, proc.stderr + logs
    command = report(play)[-1]["command"]
    dataset = Path(command[command.index("--survivors-dataset") + 1])
    # The episode's own calls (selfplay_orchestrator.py _check_survivors_reservation).
    horizon = horizon_exclusive(play / "learn/.s172_accumulator/generations/made-up",
                                source=configured_horizon_source(), dataset_path=dataset)
    require_agreement(horizon)
    opened = json.loads((play / "search.json").read_text())
    assert horizon["per_generation"][0]["search_id"] == opened["search_id"]
    # The record holds the window that Step 1 is given; Step 1's own check does not compare it.
    from utils.step1_search_ledger import PIN_KEYS, Step1SearchLedger
    step1 = report(play)[2]["command"]
    record = Step1SearchLedger(str(play / "learn/prng_analysis.db")).get_search(opened["search_id"])
    assert sorted(record.required_modes) == ["constant", "variable"] and "--test-both-modes" in step1
    given = {key: float(step1[step1.index("--" + key.replace("_", "-")) + 1]) for key in PIN_KEYS}
    assert record.search_space["pins"] == given == {
        "warm_start_window": 12, "warm_start_offset": 25, "warm_start_session_idx": 1, "warm_start_skip_min": 0,
        "warm_start_skip_max": 16, "warm_start_fwd_thresh": 0.3, "warm_start_rev_thresh": 0.3}
    assert dataset.is_relative_to(play)
    draws = json.loads(dataset.read_text())
    assert draws == json.loads((play / "learn/data/practice/prefix/daily3_practice.json").read_text())
    assert 0 < horizon["horizon_exclusive"] <= len(draws)
    cfg = json.loads((ROOT / "configs/walk_forward_gate.json").read_text())
    cfg["reservation"]["dataset_path"] = str(tmp_path / "absent.json")
    config = tmp_path / "reservation.json"
    config.write_text(json.dumps(cfg))
    check_read_span(horizon["read_span"], purpose="selfplay_sieve_params", dataset_path=dataset,
                    config_path=config)


def test_stop_ends_a_child_in_its_own_session(tmp_path):
    proc, play = run(tmp_path, "family-step2")  # run() fails if the child is still there.
    assert proc.returncode == 128 + signal.SIGTERM
    assert (play / "child.pid").exists()


def test_programs_that_hold_the_card_or_the_ram_disk():
    is_tfm_run = runpy.run_path(str(ROOT / "scripts/practice/play_once.py"))["is_tfm_run"]
    names = ("distributed_worker", "scorer_trial_worker", "full_scoring_worker", "coordinator",
             "train_single_trial", "nn_gpu_worker", "adaptive_meta_optimizer", "prediction_generator",
             "reinforcement_engine", "sieve_gpu_worker", "persistent_worker_coordinator",
             "persistent/pwc_worker_service")
    missed = [name for name in names if not is_tfm_run(["python3", "-u", name + ".py"])]
    missed += [argv for argv in (["bash", "clear_ramdisk.sh", "3"], ["bash", "-l", "run_step3_full_scoring.sh"])
               if not is_tfm_run(argv)]
    assert not missed
    assert all((ROOT / (name + ".py")).is_file() for name in names)
    assert not is_tfm_run(["bash", "-lc", "python3 full_scoring_worker.py"])


def test_too_few_survivors_stops_after_step1(tmp_path):
    proc, play = run(tmp_path, "few")
    assert proc.returncode == 1
    assert proc.stderr == "Step 1 kept 449 survivors, Step 2 needs 450.\n"
    assert report(play)[-1]["step"] == "step1"
