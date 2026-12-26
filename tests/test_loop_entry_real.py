"""M1 item 16 through the normal entry: `agents/watcher_agent.py --loop` as a real process in a
workspace that `make_loop_workspace.py create --real` made (like tests/test_loop_entry_replay.py).

Real here: item 6's stage and `--real --release`, the set-up script with its resolver child, WATCHER,
Chapter 13's interface. Stand-ins: the set-up script's git calls (the source is a plain copy of this
tree's program files with made-up configs, so no repository is cloned) and the checkpoint. The stream
is made up under the test's folder. No step, no training, no GPU: the made-up draws lie in the past of the
real clock, so the loop checks and releases the staged version and then has no draw it may still seal for.
Nothing here measures hit rate.
"""
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_loop_real_cycle import HEADER                          # noqa: E402
from test_loop_real_mode import REPO, MW, checkpoint_files, dump  # noqa: E402
from test_stage_release_u3 import LATER_ROWS, World, sr             # noqa: E402

LEFT_OUT = ("docs/", "tests/", "logs/", "data/", "predictions/")
WATCH = '''import os, sys
_log = os.open(os.environ["OPENED_LOG"], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
def _hook(event, args):
    if event == "open" and os.environ["STREAM_ROOT"] in str(args[0]):
        os.write(_log, (str(args[0]) + "\\n").encode())
    elif event in ("socket.connect", "subprocess.Popen"):
        os.write(_log, (event + " " + str(args[-1] if event[1] == "o" else args[1]) + "\\n").encode())
sys.addaudithook(_hook)
'''


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    tmp, mp = tmp_path_factory.mktemp("entry"), pytest.MonkeyPatch()
    world = World(tmp, mp)
    world.write("real_stream", {**world.config, "primary_arm": "step6_k20"})
    for name in ("sealed_pools.jsonl", "sealed_pools.receipts.jsonl", "outcome_known.jsonl"):
        (world.root / "predictions").mkdir(exist_ok=True)
        (world.root / "predictions" / name).write_bytes(HEADER)     # row B176's set-up, once per stream
    world.first_release()                                    # item 6's own --real --release
    assert world.stage(LATER_ROWS).status == "STAGED"
    ws, source = tmp / "ws", world.repo
    listed = subprocess.run(["git", "ls-files", "-z", "-co", "--exclude-standard"], cwd=REPO,
                            capture_output=True, text=True, check=True).stdout.split("\0")
    for name in filter(None, listed):
        if not name.startswith(LEFT_OUT) and (REPO / name).is_file() and not (source / name).exists():
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / name, source / name)
    # the resolver wants the machine it runs on: this copy names it (the committed file names VM101)
    rigs = source / "rig_profiles_config.json"
    rigs.write_text(rigs.read_text().replace('"zeus-ubuntu-vm"', json.dumps(socket.gethostname())))
    (source / ".git").mkdir()
    # the source goes over to the workspace in one move: one tree on the disk, not two

    def git(args, cwd=None):
        if args[0] == "clone":
            shutil.move(args[-2], args[-1])
        return "made-up"
    mp.setattr(MW, "_git", git)
    assert MW.main(["create", "--real", "--source", str(source), "--workspace", str(ws)]) == 0
    man = ws / "agent_manifests/reinforcement.json"
    doc = json.loads(man.read_text())
    doc["default_params"].setdefault("diagnostics_level", "full")
    man.write_text(json.dumps(doc))
    s, m, d = checkpoint_files(tmp / "step5")
    assert MW.main(["import-checkpoint", "--workspace", str(ws), "--scored", str(s), "--sidecar", str(m),
                    "--model", str(d)]) == 0
    (tmp / "watch").mkdir()
    (tmp / "watch/sitecustomize.py").write_text(WATCH)
    yield tmp, ws, world
    mp.undo()
    shutil.rmtree(tmp)


def loop(box, mode):
    tmp, ws, world = box
    policy = json.loads((ws / "watcher_policies.json").read_text())
    dump(ws / "watcher_policies.json", {**policy, "loop_real_mode": {"mode": mode}})
    log = tmp / "opened"
    log.write_text("")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TFM_")}
    env.update(PYTHONPATH=f"{tmp / 'watch'}{os.pathsep}.", CUDA_VISIBLE_DEVICES="", TMPDIR=str(tmp),
               PYTHONDONTWRITEBYTECODE="1", OPENED_LOG=str(log), STREAM_ROOT=str(world.root))
    p = subprocess.run([sys.executable, str(ws / "agents/watcher_agent.py"), "--loop", "--loop-primary-k",
                        "20", "--loop-seal-k", "20", "--loop-max-cycles", "1"], cwd=ws, env=env, capture_output=True, text=True,
                       timeout=300)
    return p, log.read_text().splitlines()


def test_with_the_switch_off_the_same_workspace_is_refused_as_today(box):
    before = box[2].files()
    p, seen = loop(box, "off")
    assert box[2].files() == before
    assert p.returncode == 2
    assert "[LOOP] REFUSED WORKSPACE_MODE: mode 'real'; v1 runs replay only" in p.stdout.splitlines()
    assert not seen


def test_the_loop_checks_and_releases_a_staged_version_and_starts_no_step(box):
    """Runs after the test above, on the same workspace."""
    _, ws, world = box
    cand = json.loads((world.root / sr.CANDIDATE_POINTER_NAME).read_text())
    p, seen = loop(box, "on")
    print(p.stdout[-3000:], p.stderr[-1500:])
    assert p.returncode == 0
    said = [x for x in p.stdout.splitlines() if x.startswith("[LOOP]")]
    assert world.pointer()["sha256"] == cand["sha256"]                       # released by the loop
    cycle, = (ws / "loop_runs").glob("cyc_*")
    end = json.loads((cycle / "cycle.json").read_text())
    assert (end["state"], end["reason"]) == ("COMPLETE_UNSEALED", "seal_too_late"), said
    started = [x for x in seen if x.startswith("subprocess.Popen")]
    order = [next((i for i, x in enumerate(started) if w in x), None) for w in (
        "--release-safe", "chapter_13_diagnostics.py", "--backlog", "--result-json")]
    assert None not in order and order == sorted(order), started
    assert not [x for x in started if "prediction_generator.py" in x or "reinforcement_engine.py" in x]
    assert not [x for x in seen if x.startswith("socket.connect")], seen
    assert (world.root / "predictions/sealed_pools.jsonl").read_bytes() == HEADER
