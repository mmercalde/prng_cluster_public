"""l229a: the random control pools of a practice run. Everything is made up and lies under tmp_path; the loop, the runner,
the seal and the grader are the real ones, Steps 3, 5 and 6 are the stand-ins of tests/test_practice_loop_item54.py."""
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_practice_loop_item54 as practice
import test_watcher_loop_lane_a as lane

W = practice.W
from scripts.practice import random_control as RC  # noqa: E402

PC = RC.PC
SIZES = ("--seal-k", "20", "100", "300")
DISTINCT = {20: 18, 100: 95, 300: 260}          # TFM's pools hold fewer different numbers than their name says


def fewer(self, params, abstain=False, sha_override=None, real=lane.FakeWatcher._records):
    out = []
    for row in real(self, params, abstain, sha_override):
        k = row["k_requested"]
        pool = [(i % DISTINCT[k] * 37 + 7) % 1000 for i in range(k)]
        body = {key: value for key, value in row.items() if key != "record_sha256"}
        body.update(pool=pool, pool_sha256=PC.pool_sha256(pool), k_distinct=DISTINCT[k])
        out.append(dict(body, record_sha256=PC.record_sha256(body)))
    return out


def side(game):
    return Path(game.ws.ledger_dir) / "random_control"


def rows(path):
    return [row for _, _, row, bad in PC.read_ledger(path) if not bad]


def pools(game):
    return {(row["arm_id"], *PC.draw_key(row["target"])): row["pool"] for row in rows(side(game) / "sealed_pools.jsonl")}


def said(capsys):
    return [line for line in capsys.readouterr().out.splitlines() if "random control" in line]


def test_tfm_is_the_same_with_and_without_the_control(tmp_path, monkeypatch, capsys):
    """(a) Six draws with one retrain: without it, once more without it, with it, and with a control that hangs
    when it is to seal and fails when it is to start or to grade. TFM's files, steps, pools, grades, retrain decisions and releases are the same bytes."""
    seen, sealed = {}, {}
    ids = (r"\bch13_[0-9a-f]{32}\b", r"\blearner_retrain_[0-9a-f]{32}\b",      # a request's name, a clone's folder,
           r"\bs5-TIME-[0-9a-f]{8}\b")                                         # the name of a Step 5 run
    for name in ("off", "off again", "on", "broken"):
        folder = tmp_path / name.replace(" ", "_")
        folder.mkdir()
        with monkeypatch.context() as scoped, practice.played(folder, scoped, 6) as game:
            scoped.setattr(lane.FakeWatcher, "_records", fewer)
            if name.startswith("off"):
                game.policy(random_control={"mode": "off"})
            if name == "broken":                        # the runner's own call, of a program that is broken
                game.policy(random_control={"timeout_seconds": 1})
                broken = folder / "scripts/practice/random_control.py"
                broken.parent.mkdir(parents=True)
                broken.write_text("import sys, time\ntime.sleep(60 * (sys.argv[1] == 'seal'))\nsys.exit('made up fault')")
                real = game.runner.random_control
                scoped.setattr(game.runner, "random_control", lambda *a, r=real, f=folder, g=game: (
                    setattr(g.runner, "REPO", f), r(*a), setattr(g.runner, "REPO", lane.REPO)))
            (game.out / W.COOLDOWN_NAME).write_text(json.dumps(
                {"last_retrain_at": "2021-06-01T00:00:00+00:00", "runs_since_retrain": 48}))
            capsys.readouterr()
            assert game.run(*SIZES) == 0
            lines = said(capsys)
            files, steps = practice.masked(game)
            settings = json.loads(files.pop("watcher_policies.json"))
            settings.pop("random_control")              # the one part in which the runs differ
            seen[name] = dict(files, steps=json.dumps(steps, sort_keys=True), settings=json.dumps(settings))
            assert [step for step, _ in game.steps()] == [6, 6, 6, 3, 5, 6, 6, 6, 6]
            released = [r for r in game.runner.k3._release_lines(game.paths["release"]) if r["phase"] == "released"]
            assert len(released) == 6
            sealed[name] = [json.dumps([r["arm_id"], r["target"], r["pool"]]) for r in rows(game.ws.ledger)]
            assert len(sealed[name]) == 18 and sealed[name] == sealed["off"]
            if name.startswith("off"):
                assert not side(game).exists() and not lines
            elif name == "on":
                assert len(lines) == 13 and not any("not recorded" in line for line in lines)
                made = rows(side(game) / "sealed_pools.jsonl")
                grades = PC._read_grades(side(game) / "pool_grades.jsonl")
                assert len(made) == len(grades) == 18
                assert {g["state"] for g in grades} <= {PC.GRADED_HIT, PC.GRADED_MISS}
                assert not {r["record_sha256"] for r in made} & {r["record_sha256"] for r in rows(game.ws.ledger)}
            else:                                       # one line for each call, and every draw was released all the same
                assert len(lines) == 14 and all("not recorded (%s)" % (
                    "TimeoutExpired" if ", seal:" in line else "exit 1: made up fault") in line for line in lines)
                assert not side(game).exists()

    def differ(a, b, mask=False):
        assert set(seen[a]) == set(seen[b])
        same = (lambda text: re.sub("|".join(ids), "ID", text)) if mask else str
        return {n for n in seen[a] if same(seen[a][n]) != same(seen[b][n])}

    by_nature = {"watcher_trigger_approvals/requests/SUM.json", "watcher_trigger_approvals/requests/SUM.receipt",
                 "watcher_trigger_approvals/state.json", "watcher_trigger_approvals/swap-SUM.jsonl", "steps"}
    for name in ("off again", "on", "broken"):
        assert differ("off", name) <= by_nature         # these three random ids and nothing else
        assert differ("off", name, mask=True) == set()


def test_same_pools_after_a_retry_and_a_restart_and_none_after_the_reveal(tmp_path, monkeypatch, capsys):
    """(b), (d) and the seed's life in a whole run that is cut at the reveal."""
    with practice.played(tmp_path, monkeypatch, 3, approver="person") as game:
        monkeypatch.setattr(lane.FakeWatcher, "_records", fewer)
        k3, folder, real = game.runner.k3, side(game), game.runner.k3.do_stage
        cuts = []

        def cut_before(args):
            cuts.append(1)
            raise OSError("cut between the control's seal and the reveal")
        monkeypatch.setattr(k3, "do_stage", cut_before)
        assert game.run(*SIZES) == 2
        seed, first = (folder / RC.SEED).read_bytes(), pools(game)
        assert len(first) == 3
        assert game.run(*SIZES) == 2                    # sealed already: read, not made anew
        assert pools(game) == first and len(rows(folder / "sealed_pools.jsonl")) == 3
        for path in folder.glob("sealed_pools*"):       # as if it was killed before its own seal
            path.unlink()
        assert game.run(*SIZES) == 2
        assert pools(game) == first and (folder / RC.SEED).read_bytes() == seed and len(cuts) == 3

        def cut_after(args):
            real(args)
            raise OSError("cut after the reveal")
        for path in folder.glob("sealed_pools*"):
            path.unlink()
        monkeypatch.setattr(game.runner, "random_control", lambda *a, r=game.runner.random_control: None)
        monkeypatch.setattr(k3, "do_stage", cut_after)
        assert game.run(*SIZES) == 2
        with pytest.raises(SystemExit, match="never made afterwards"):
            RC.main("seal", str(game.out))
        assert not (folder / "sealed_pools.jsonl").exists()
        monkeypatch.undo()                              # nothing below runs the loop

    ws = SimpleNamespace(ledger=game.ws.ledger, ledger_dir=game.ws.ledger_dir, root=str(game.out), stream_id="synthetic")
    (folder / RC.SEED).unlink()                         # draws are sealed: it is not made a second time
    with pytest.raises(SystemExit, match="none is made any more"):
        RC.make_seed(ws, folder, "e")
    assert not (folder / RC.SEED).exists()


def test_the_ordering_goes_by_seed_and_draw_alone():
    """(b), (d) without a loop."""
    draws = [(f"2021-06-{d:02d}", s) for d in range(1, 11) for s in PC.SESSIONS]
    before = random.getstate()
    once = {d: RC.ordering("a" * 64, "run", *d) for d in draws}
    random.shuffle(draws)
    random.setstate(before)
    assert {d: RC.ordering("a" * 64, "run", *d) for d in draws} == once
    assert random.getstate() == before                  # never the global generator
    assert all(sorted(order) == list(range(1000)) for _, order in once.values())
    others = [RC.ordering("b" * 64, "run", *draws[0]), RC.ordering("a" * 64, "other", *draws[0])]
    assert len({seed for seed, _ in [*once.values(), *others]}) == len(draws) + 2
    assert len({tuple(order) for _, order in [*once.values(), *others]}) == len(draws) + 2


ORDERS = {"midday first": lambda d: ("midday", "evening"), "evening first": lambda d: ("evening", "midday"),
          "mixed": lambda d: ("evening", "midday") if d % 2 else ("midday", "evening")}


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("abstain", [None, 100, "all"])
@pytest.mark.parametrize("session", PC.SESSIONS)
def test_seal_and_grade_go_by_date_and_session(tmp_path, monkeypatch, order, abstain, session):
    """(c), (d): the same draw in a list whose days begin with midday, with evening, or both; and a pool
    size, or the whole draw, that TFM abstained from."""
    listed = [{"date": f"2021-06-{d:02d}", "session": s, "draw": (d * 97 + 13 * (s == "evening")) % 1000}
              for d in range(1, 6) for s in ORDERS[order](d) if (d, s) != (5, "evening") or session == "evening"]
    target = ("2021-06-05", session)
    monkeypatch.setattr(PC, "utc_now_z", lambda: "2021-06-05T12:00:00Z")

    def version(rows_, stamp, before=None):
        raw = json.dumps(rows_).encode()
        sha = PC.sha256_bytes(raw)
        path = tmp_path / f"daily3-{stamp}Z-{sha[:12]}.json"
        path.write_bytes(raw)
        return SimpleNamespace(path=str(path), sha256=sha, version_id=path.stem, predecessor_sha256=before,
                               published_utc=f"2021-06-05T{stamp[9:11]}:00:00Z")
    history = [r for r in listed if (r["date"], r["session"]) != target]
    old = version(history, "20210605T100000000000")
    new = version(listed, "20210605T140000000000", old.sha256)
    ws = SimpleNamespace(ledger=tmp_path / "p/sealed_pools.jsonl", ledger_dir=tmp_path / "p", root=str(tmp_path),
                         stream_id="s", known_log=tmp_path / "p/outcome_known.jsonl", watch_pointer="pointer",
                         marker={})      # a two-session practice's marker (scripts/practice/random_control.py seal)
    folder = tmp_path / "p/random_control"
    folder.parent.mkdir()
    monkeypatch.setattr(RC, "resolve_pointer", lambda _: old)
    RC.make_seed(ws, folder, "run")
    seed = (folder / RC.SEED).read_bytes()
    RC.make_seed(ws, folder, "run")                     # started twice before the first seal: still the one seed
    assert (folder / RC.SEED).read_bytes() == seed
    PC.append_sealed(ws.ledger, [PC.build_pool_record(
        arm_id=f"step6_k{k}", settings={}, dataset_sha256=old.sha256, history_rows=history, target_date=target[0],
        target_session=target[1], pool=[i % DISTINCT[k] for i in range(k)], k_requested=k, dataset_version_id=old.version_id,
        abstain=abstain in (k, "all"), abstain_reason="signal_gate" if abstain in (k, "all") else None) for k in DISTINCT])
    if abstain == "all":
        with pytest.raises(SystemExit, match="TFM sealed no pool"):
            RC.seal(ws, folder, "run")
        assert not (folder / "sealed_pools.jsonl").exists()
        return
    monkeypatch.setattr(PC, "open_intake_intents", lambda _: [("made_up", "2021-06-05T11:00:00Z")])
    with pytest.raises(SystemExit, match="never made afterwards"):      # an intake that was cut may have read the draw
        RC.seal(ws, folder, "run")
    assert not (folder / "sealed_pools.jsonl").exists()
    monkeypatch.setattr(PC, "open_intake_intents", lambda _: [])
    RC.seal(ws, folder, "run")
    RC.make_seed(ws, folder, "run")
    assert (folder / RC.SEED).read_bytes() == seed      # one for the run
    made = {r["k_requested"]: r for r in rows(folder / "sealed_pools.jsonl")}
    want = {k: n for k, n in DISTINCT.items() if k != abstain}
    assert {k: len(r["pool"]) for k, r in made.items()} == {k: len(set(r["pool"])) for k, r in made.items()} == want
    full = made[300]["pool"]
    assert all(r["pool"] == full[:len(r["pool"])] for r in made.values())       # the 20 in the 100 in the 300
    assert {PC.draw_key(r["target"]) for r in made.values()} == {target}
    PC.append_outcome_known(ws.known_log, [target], "2021-06-05T13:00:00Z", source="practice:s", run_id="made_up")
    monkeypatch.setattr(RC, "resolve_pointer", lambda _: new)
    RC.grade(ws, folder)
    drawn = next(r["draw"] for r in listed if (r["date"], r["session"]) == target)
    grades = {g["ledger_line"]: g for g in PC._read_grades(folder / "pool_grades.jsonl")}
    assert len(grades) == len(want)
    for g, r in zip(grades.values(), made.values()):
        assert g["state"] == (PC.GRADED_HIT if drawn in r["pool"] else PC.GRADED_MISS) and PC.draw_key(g["target"]) == target


def test_a_first_start_that_fails_is_made_once_more_and_any_fault_is_one_line(tmp_path, monkeypatch, capsys):
    with practice.played(tmp_path, monkeypatch, 1, approver="person") as game:
        real, calls, start = game.runner.random_control, [], game.runner.subprocess.run

        def first_fails(cmd, *more, **options):
            if not str(cmd[2]).endswith("random_control.py"):
                return start(cmd, *more, **options)
            calls.append(cmd[3])
            return start(cmd, *more, **options) if len(calls) > 1 else SimpleNamespace(returncode=1, stdout="", stderr="made up")
        monkeypatch.setattr(game.runner.subprocess, "run", first_fails)
        assert game.run() == 0 and calls == ["start", "start", "seal", "grade"]
        assert len(pools(game)) == 1
        capsys.readouterr()
        game.policy(random_control={"timeout_seconds": "twenty"})       # not a fault of the program itself
        real(game.out, "seal")
        assert "not recorded (TypeError)" in said(capsys)[0]


@pytest.mark.parametrize("mode", ["practice", "off"])
def test_a_folder_that_cannot_be_read_ends_no_run(tmp_path, monkeypatch, capsys, mode):
    """Q1, Beta X-RANDOM-CONTROL R1: the control's folder has mode 000."""
    with practice.played(tmp_path, monkeypatch, 1, approver="person") as game:
        game.policy(random_control={"mode": mode})
        side(game).mkdir(parents=True)
        side(game).chmod(0)
        try:
            assert not os.access(side(game), os.X_OK)
            assert game.run() == 0
        finally:
            side(game).chmod(0o700)
        assert [r["phase"] for r in game.runner.k3._release_lines(game.paths["release"])].count("released") == 1
        lines = said(capsys)
        assert len(lines) == (4 if mode == "practice" else 0) and not list(side(game).glob("sealed_pools*"))


STATES = {      # what stands in the place of the control's folder, or in it -> what the program says of it
    "a link": "its folder is a link or holds one", "a dangling link": "its folder is a link or holds one",
    "mode 400": "Permission", "a second name": "its folder is a link or holds one",
    "a link inside": "its folder is a link or holds one"}


@pytest.mark.parametrize("state", STATES)
def test_a_link_in_the_controls_folder_costs_the_control_alone(tmp_path, monkeypatch, capsys, state):
    """Beta, 2026-12-26 2:24 PM, and s901a GAP 1: the control is not recorded, the run goes on, TFM's files are those of a
    run without it, and nothing is written through the link. Every other link in the workspace ends the run as before."""
    seen, elsewhere = {}, tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "sealed_pools.jsonl").write_text("not the control's\n")
    before = lane.tree_hash(elsewhere)
    for mode in ("off", "practice"):
        (tmp_path / mode).mkdir()
        with monkeypatch.context() as scoped, practice.played(tmp_path / mode, scoped, 3, approver="person") as game:
            game.policy(random_control={"mode": mode})
            here = side(game)
            here.parent.mkdir(exist_ok=True)
            if mode == "practice":
                if state in ("a link", "a dangling link"):
                    here.symlink_to(elsewhere if state == "a link" else tmp_path / "nowhere")
                else:
                    here.mkdir()
                    (here / "note").write_text("made up")
                    if state == "mode 400":
                        here.chmod(0o400)
                    elif state == "a second name":
                        os.link(here / "note", here / "sealed_pools.jsonl")
                    else:
                        (here / "sealed_pools.jsonl").symlink_to(game.ws.ledger)
            capsys.readouterr()
            try:
                assert game.run(*SIZES) == 0
            finally:
                if state == "mode 400" and mode == "practice":
                    here.chmod(0o700)
            lines = said(capsys)
            assert [r["phase"] for r in game.runner.k3._release_lines(game.paths["release"])].count("released") == 3
            if mode == "off":
                assert not lines
            else:                                       # start twice, then seal and grade of three draws
                assert len(lines) == 8 and all("not recorded (exit 1: " in x and STATES[state] in x for x in lines)
                shutil.rmtree(here) if not here.is_symlink() else here.unlink()
            files, _ = practice.masked(game)
            settings = json.loads(files.pop("watcher_policies.json"))
            settings.pop("random_control")
            seen[mode] = dict(files, settings=json.dumps(settings))
    ids = r"\bch13_[0-9a-f]{32}\b"
    assert set(seen["off"]) == set(seen["practice"])
    assert {n for n in seen["off"] if re.sub(ids, "ID", seen["off"][n]) != re.sub(ids, "ID", seen["practice"][n])} == set()
    assert lane.tree_hash(elsewhere) == before


def test_every_other_link_still_ends_the_run(tmp_path, monkeypatch, capsys):
    """The one folder that is passed over is the run's own; a folder of that name anywhere else is looked through."""
    with practice.played(tmp_path, monkeypatch, 1, approver="person") as game:
        stream, target = game.paths["root"], tmp_path / "elsewhere"
        private = Path(game.args[game.args.index("--private") + 1])
        target.mkdir()
        (target / "file").write_text("made up")
        side(game).mkdir(parents=True)
        for place in (game.out / "random_control", game.out / "predictions/random_control", stream / "random_control",
                      stream.parent / "other/predictions/random_control", side(game) / "../beside",
                      side(game).parent / "random_control.old", private / "predictions/random_control"):
            place = Path(os.path.normpath(place))
            made = [p for p in place.parents if not p.exists()]
            place.parent.mkdir(parents=True, exist_ok=True)
            for how in ("link", "dangling", "second name"):
                if how == "second name":
                    os.link(target / "file", place)
                else:
                    place.symlink_to(target if how == "link" else tmp_path / "nowhere")
                assert game.run() == 2, (place, how)
                assert "REFUSED" in capsys.readouterr().err
                place.unlink()
            for folder in made:
                folder.rmdir()
        predictions = side(game).parent                 # and predictions itself, moved away and linked back
        predictions.rename(tmp_path / "moved")
        predictions.symlink_to(tmp_path / "moved")
        assert game.run() == 2 and "REFUSED" in capsys.readouterr().err
        predictions.unlink()
        (tmp_path / "moved").rename(predictions)
        assert not game.steps()
        assert game.run() == 0                          # with all of them gone it runs


# The real program, held right before its append until the file "go" is there.
HELD = """import os, runpy, sys, time
from pathlib import Path
sys.path.insert(0, %(repo)r)
import pool_contract as PC
real, here = PC.append_sealed, Path(%(here)r)
def held(*a, **k):
    (here / "pid.tmp").write_text(str(os.getpid()))
    (here / "pid.tmp").rename(here / "pid")
    while not (here / "go").exists():
        time.sleep(0.01)
    return real(*a, **k)
PC.append_sealed = held
runpy.run_path(%(repo)r + "/scripts/practice/random_control.py", run_name="__main__")
"""
STARTER = """import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from scripts.practice import run_practice_loop as runner
runner.REPO = Path(sys.argv[2])
runner.random_control(Path(sys.argv[3]), "seal")
"""


def ended(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except (FileNotFoundError, ProcessLookupError):
        return True


def until(what, seconds=15):
    end = time.monotonic() + seconds
    while not what() and time.monotonic() < end:
        time.sleep(0.01)
    return what()


@pytest.mark.parametrize("again", ["gives up", "succeeds"])
def test_a_program_left_behind_by_its_runner_seals_nothing(tmp_path, monkeypatch, again):
    """Q2, Beta X-RANDOM-CONTROL R1: the runner is killed while the control stands before its append; the run is started
    again and reveals the draw; then the one left behind may go on."""
    held = tmp_path / "held"
    (held / "scripts/practice").mkdir(parents=True)
    (held / "scripts/practice/random_control.py").write_text(HELD % {"repo": str(lane.REPO), "here": str(held)})
    (tmp_path / "game").mkdir()
    with practice.played(tmp_path / "game", monkeypatch, 1, approver="person") as game:
        monkeypatch.setattr(lane.FakeWatcher, "_records", fewer)
        ledger = side(game) / "sealed_pools.jsonl"

        def cut(args):
            raise OSError("cut before the reveal")
        with monkeypatch.context() as scoped:       # TFM's own pools are sealed, the control's not yet
            scoped.setattr(game.runner.k3, "do_stage", cut)
            scoped.setattr(game.runner, "random_control", lambda out, action, r=game.runner.random_control:
                           action == "seal" or r(out, action))
            assert game.run(*SIZES) == 2
        assert (side(game) / RC.SEED).exists() and not ledger.exists()
        starter = subprocess.Popen([sys.executable, "-B", "-c", STARTER, str(lane.REPO), str(held), str(game.out)],
                                   stdout=subprocess.DEVNULL)
        try:
            assert until((held / "pid").exists), "the control never came to its append"
            starter.send_signal(signal.SIGKILL)
            starter.wait()
            if again == "gives up":
                game.policy(random_control={"timeout_seconds": 0.001})
            assert game.run(*SIZES) == 0
            assert PC.OutcomeKnown(game.ws.known_log).known(PC.draw_key(rows(game.ws.ledger)[0]["target"]))
            before = ledger.read_bytes() if ledger.exists() else b""
            assert before.count(b"\n") == (0 if again == "gives up" else 3)
        finally:
            (held / "go").write_text("")
            starter.kill()
            starter.wait()
        assert until(lambda: ended(int((held / "pid").read_text())))
        assert (ledger.read_bytes() if ledger.exists() else b"") == before      # not one line of the one left behind


def test_a_program_whose_starter_is_gone_already_leaves_at_once(tmp_path):
    """Q2: the runner ended before the program could ask the kernel."""
    p = subprocess.run([sys.executable, "-B", str(lane.REPO / "scripts/practice/random_control.py"), "seal", str(tmp_path), "1"],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 1 and "has ended" in p.stderr and not list(tmp_path.iterdir())


def test_a_real_draw_cannot_get_it(tmp_path, monkeypatch, capsys):
    with practice.played(tmp_path, monkeypatch, 3, approver="person") as game:
        marker = game.out / W.MARKER_NAME
        good = json.loads(marker.read_text())
        plain = {key: value for key, value in good.items() if key != "practice"}
        elsewhere = dict(good, stream=dict(good["stream"], watch_pointer=str(game.out / "daily3_current.json"),
                                           ledger_dir=str(game.out / "predictions")))
        (game.out / "predictions").mkdir(exist_ok=True)
        for other in (plain, elsewhere, dict(good, mode="real")):
            marker.write_text(json.dumps(other))
            before = lane.tree_hash(game.out)
            for action in ("start", "seal", "grade"):
                with pytest.raises((SystemExit, W.LoopRefusal)):
                    RC.main(action, str(game.out))
            assert lane.tree_hash(game.out) == before
        marker.write_text(json.dumps(good))
        calls = []
        monkeypatch.setattr(game.runner.subprocess, "run", lambda *a, **k: calls.append(a))
        for setting in ("off", "on", "real", None):     # only the word "practice" turns it on
            game.policy(random_control={"mode": setting})
            game.runner.random_control(game.out, "seal")
        assert not calls
    # Nothing but the practice runner starts it.
    named = [str(p.relative_to(lane.REPO)) for p in lane.REPO.rglob("*.py")
             if "tests" not in p.parts and "docs" not in p.parts and "random_control.py" in p.read_text(errors="ignore")]
    assert sorted(named) == ["scripts/practice/random_control.py", "scripts/practice/run_practice_loop.py"]
