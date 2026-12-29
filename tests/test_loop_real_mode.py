"""M1 item 16: the switch and the binding of the loop's real mode (the cycle itself: test_loop_real_cycle.py).

Everything is made up inside the temporary folder of the test: the stream root, its pointers, records
and versions, configs/real_stream.json, the workspace. The stream is the one of item 6's own tests
(World in test_stage_release_u3.py), and its version is released by item 6's real `--real --release`.
The workspace is written by `make_loop_workspace.py create --real`; only its git calls and the
resolver child are stand-ins here (tests/test_loop_entry_real.py runs the real resolver and WATCHER).
Nothing here measures hit rate.
"""
import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage_release_u3 import LATER_ROWS, World, no_network, sr  # noqa: E402,F401
from agents import watcher_loop as WL                                # noqa: E402
from agents.safety import kill_switch as KS                          # noqa: E402
from scripts import make_loop_workspace as MW                        # noqa: E402
from utils.staged_label import staged_label                          # noqa: E402

SETTING = "TFM_WATCHER_HALT_PATH"
HEADER = b'{"format_version":1,"created_by":"outcome-known-setup","created_utc":"2026-01-01T00:00:00Z"}\n'
SET_UP = ("sealed_pools.jsonl", "sealed_pools.receipts.jsonl", "outcome_known.jsonl")       # row B176's three files
C13 = "import sys; print('--result-json --loop-cycle-id --approval-requests --audit-request-path')"


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def checkpoint_files(folder):
    """A made-up Step 5 result in the form import-checkpoint takes: (scored, sidecar, model)."""
    folder.mkdir()
    scored, side, model = (folder / n for n in ("scored.json", "best_model.meta.json", "best_model.cbm"))
    scored.write_text(json.dumps([{"seed": n, "features": {}} for n in range(3)]))
    model.write_bytes(b"made up")
    side.write_text(json.dumps({"checkpoint_path": str(model), "data_context": {"training_input": {
        "schema": MW.TRAINING_INPUT_SCHEMA, "file_sha256": MW.sha256_file(scored), "rows": 3}}}))
    return scored, side, model


class Real:
    """A real workspace on item 6's made-up stream, one version released and one candidate waiting."""

    def __init__(self, tmp, mp, release=True):
        self.tmp, self.mp, self.world = tmp, mp, World(tmp, mp)
        self.root = self.world.root
        self.world.write("real_stream", {**self.world.config, "primary_arm": "step6_k20"})
        (self.root / "predictions").mkdir(exist_ok=True)
        for name in SET_UP:
            (self.root / "predictions" / name).write_bytes(HEADER)
        (self.root / "predictions/outcome_known.jsonl.intake.lock").touch()        # as the scraper's own look leaves it
        if release:
            self.world.first_release()
            assert self.world.stage(LATER_ROWS).status == "STAGED"
        self.source, self.ws = self.world.repo, tmp / "ws"
        self.halt = tmp / "old_halt"
        (self.source / ".git").mkdir()
        shutil.copytree(REPO / "agent_manifests", self.source / "agent_manifests")
        for rel in ("watcher_policies.json", sr.SCRAPER_CONFIG_REL):     # s950a: as every checkout of main has them
            shutil.copy2(REPO / rel, self.source / rel)
        self.policy = json.loads((REPO / "watcher_policies.json").read_text())
        mp.setattr(MW, "_git", self.git)
        mp.setattr(MW, "resolve_in_clone", lambda clone, nodes: {"offline": True})
        mp.delenv(SETTING, raising=False)
        mp.delenv("TFM_WATCHER_HALT_LEGACY", raising=False)

    def git(self, args, cwd=None):
        if args[0] == "clone":
            shutil.copytree(args[-2], args[-1])
        return "made-up"

    def create(self, *more):
        rc = MW.main(["create", "--source", str(self.source), "--workspace", str(self.ws), *more])
        if rc == 0:
            self.switch("on")
            man = self.ws / "agent_manifests/reinforcement.json"      # the owner fragment's value
            doc = json.loads(man.read_text())
            doc["default_params"].setdefault("diagnostics_level", "full")
            man.write_text(json.dumps(doc))
            s, m, d = checkpoint_files(self.tmp / "step5")
            assert MW.main(["import-checkpoint", "--workspace", str(self.ws), "--scored", str(s),
                            "--sidecar", str(m), "--model", str(d)]) == 0
        return rc

    def switch(self, mode, **more):
        dump(self.ws / "watcher_policies.json", {**self.policy, "loop_real_mode": {"mode": mode}, **more})

    def marker(self, change=None):
        path = self.ws / WL.MARKER_NAME
        m = json.loads(path.read_text())
        if change is not None:
            change(m)
            path.write_text(json.dumps(m))
        return m

    def go(self, *argv):
        ap = argparse.ArgumentParser()
        WL.add_arguments(ap)
        self.mp.chdir(self.ws)
        watcher = SimpleNamespace(config=SimpleNamespace(halt_file=str(self.halt), progress_file=None))
        return WL.main_entry(watcher, ap.parse_args(argv or ["--loop", "--loop-primary-k", "20",
                                                              "--loop-seal-k", "20"]),
                             c13_cmd=[sys.executable, "-c", C13], cwd=str(self.ws))

    def load(self):
        return WL.load_workspace(str(self.ws))

    def names(self):
        c = json.loads((self.root / sr.CANDIDATE_POINTER_NAME).read_text())
        raw = (self.root / sr.CANDIDATE_POINTER_NAME).read_bytes()
        return c, [c["version_id"], c["sha256"], c["sha256"][:12], sr.PC.sha256_bytes(raw)]


@pytest.fixture
def real(tmp_path, monkeypatch, capsys):
    r = Real(tmp_path, monkeypatch)
    assert r.create("--real") == 0
    capsys.readouterr()
    return r


def begins(real, monkeypatch, capsys, *argv):
    """The start passes and the loop comes to its first look; no file of the stream changes."""
    def look(self):
        raise WL.Waiting("the first look")
    before = real.world.files()
    with monkeypatch.context() as mp:
        mp.setattr(WL.LoopRunner, "_next_version", look)
        assert real.go(*argv) == 0
    out = capsys.readouterr().out
    assert out == "[LOOP] WAIT the first look\n" and real.world.files() == before


def refused(real, capsys, code, *argv):
    """The loop refuses with `code`, and no file of the stream changes."""
    before = real.world.files()
    assert real.go(*argv) == 2
    out = capsys.readouterr().out
    assert f"[LOOP] REFUSED {code}: " in out
    assert real.world.files() == before
    return out


# ------------------------------------------------------------------------- 18: the set-up header ----
@pytest.mark.parametrize("name", SET_UP)
@pytest.mark.parametrize("found", [None, b"", HEADER[:-1], HEADER.replace(b"setup", b"other"), b'{"arm_id":"x"}\n' + HEADER])
def test_a_file_without_the_header_line_is_not_set_up(real, monkeypatch, capsys, name, found):
    path = real.root / "predictions" / name
    path.unlink() if found is None else path.write_bytes(found)
    for _ in range(2):
        assert real.go() == 2
        assert "REFUSED STREAM_FILES_NOT_SET_UP" in capsys.readouterr().out
    n, = [json.loads(x) for x in (real.root / sr.OWNER_NOTICES_REL).read_text().splitlines()]
    assert n["file"] == name and "set-up command of row B176" in n["message"]
    path.write_bytes(HEADER)
    assert WL.bind_stream(real.load())[1] is True


@pytest.mark.parametrize("name", SET_UP)
def test_a_header_lost_after_work_is_a_file_to_repair(real, monkeypatch, capsys, name):
    begins(real, monkeypatch, capsys)
    path = real.root / "predictions" / name
    raw = path.read_bytes()
    path.write_bytes(b"")
    assert real.go() == 2
    n, = [json.loads(x) for x in (real.root / sr.OWNER_NOTICES_REL).read_text().splitlines()]
    assert "repair the file and do not run the set-up command" in n["message"] and "B176" not in n["message"]
    path.write_bytes(raw)
    capsys.readouterr()
    begins(real, monkeypatch, capsys)


@pytest.mark.parametrize("how", ["shut", "gone after the loop knew it"])
def test_a_file_that_was_set_up_is_not_called_new(real, monkeypatch, capsys, how):
    """The set-up command is not for a file that only does not open: the file look tells that."""
    begins(real, monkeypatch, capsys)
    dump(real.root / "predictions" / WL.BINDING_NAME, WL.bind_stream(real.load())[0])
    path = real.root / "predictions/sealed_pools.jsonl"
    path.chmod(0) if how == "shut" else path.unlink()
    assert real.go() == 0
    assert "WAIT nothing is graded or sealed: sealed_pools.jsonl cannot be opened" in capsys.readouterr().out
    n, = [json.loads(x) for x in (real.root / sr.OWNER_NOTICES_REL).read_text().splitlines()]
    assert n["code"] == "SEAL_FILE_NOT_OPEN"


# ------------------------------------------------------------------------- 1, 2: switch, setup ----
def test_a_real_stream_passes_the_binding(real, monkeypatch, capsys):
    begins(real, monkeypatch, capsys)
    assert not list((real.ws / "loop_runs").glob("cyc_*"))
    assert json.loads((real.ws / "loop_runs/real_root.json").read_text())["root"] == str(real.root)


@pytest.mark.parametrize("off", ["switch", "no block", "a wrong value", "no policies", "no config",
                                 "a damaged config", "replay marker"])
def test_without_all_three_it_is_todays_answer(real, monkeypatch, capsys, off):
    config, policies = real.ws / "configs/real_stream.json", real.ws / "watcher_policies.json"
    if off == "switch":
        real.switch("off")
    elif off == "no block":
        dump(policies, {})
    elif off == "a wrong value":
        real.switch(True)
    elif off == "no policies":
        policies.unlink()
    elif off == "no config":
        config.unlink()
    elif off == "a damaged config":
        config.write_text(config.read_text()[:-1])
    else:
        real.marker(lambda m: m.update(mode="replay"))
        monkeypatch.setattr(sr, "load_real_binding", lambda *a: pytest.fail("a replay marker asked"))
        # the stream of this marker is outside the workspace: today's rule for replay
        assert "not inside" in refused(real, capsys, "STREAM_OUTSIDE_WORKSPACE")
        return
    text = {"no config": "the switch loop_real_mode is on, but configs/real_stream.json is not there",
            "a damaged config": "the switch loop_real_mode is on, but configs/real_stream.json cannot be read",
            }.get(off, "v1 runs replay only")
    assert refused(real, capsys, "WORKSPACE_MODE") == f"[LOOP] REFUSED WORKSPACE_MODE: mode 'real'; {text}\n"


@pytest.mark.parametrize("fault,words", [
    ("root gone", "root folder is not there"), ("root a link", "reached through a link"),
    ("root a file", "root is no folder"), ("no delay file", "delay file it names is not there"),
    ("no reservation", "reservation in configs/walk_forward_gate.json is missing"),
    ("a field", "a field of configs/real_stream.json is missing or wrong")])
def test_with_the_switch_on_he_reads_the_true_cause(real, capsys, fault, words):
    away = real.tmp / "away"
    if fault.startswith("root"):
        real.root.rename(away)
        if fault == "root a link":
            real.root.symlink_to(away)
        elif fault == "root a file":
            real.root.write_text("x")
    elif fault == "a field":
        config = real.ws / "configs/real_stream.json"
        dump(config, {**json.loads(config.read_text()), "lineage": "other"})
    else:
        (real.ws / "configs" / ("delay.json" if "delay" in fault else "walk_forward_gate.json")).unlink()
    assert real.go() == 2
    out = capsys.readouterr().out
    assert "REFUSED WORKSPACE_MODE" in out and words in out and "replay only" not in out


def test_the_switch_lands_off_and_there_is_no_config():
    assert json.loads((REPO / "watcher_policies.json").read_text())["loop_real_mode"]["mode"] == "off"
    assert not (REPO / "configs/real_stream.json").exists()


def test_only_the_setup_makes_a_workspace_real(tmp_path, monkeypatch, capsys):
    r = Real(tmp_path, monkeypatch, release=False)
    before = r.world.files()
    assert r.create("--real", "--stream-id", "other") == 2 and not r.ws.exists()
    config = r.source / "configs/real_stream.json"
    raw = config.read_bytes()
    config.unlink()
    assert r.create("--real") == 2 and "REAL_DISABLED" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["repo", "root"]      # nothing is left
    config.write_bytes(raw)
    assert r.create("--real") == 0
    m = r.marker()
    info = r.root.stat()
    assert m["mode"] == "real" and m["execution_set_nodes"] == "localhost"
    assert m["real"] == {"root": str(r.root), "config_sha256": sr.PC.sha256_bytes(raw),
                         "note": {"root_device": info.st_dev, "root_inode": info.st_ino}}
    assert m["stream"] == {"stream_id": "test", "watch_pointer": str(r.root / "daily3_current.json"),
                           "ledger_dir": str(r.root / "predictions")}
    monkeypatch.setattr(MW, "_workspace_pool_contract", lambda ws, **k: sr.PC)
    dump(tmp_path / "hist.json", LATER_ROWS)
    assert MW.main(["publish", "--workspace", str(r.ws), "--history", str(tmp_path / "hist.json"),
                    "--upto", "1"]) == 2
    assert "is not inside the workspace" in capsys.readouterr().err
    # s950a (owner 2026-12-28 6:33 PM): create --real adds main's switch file to the stream, and nothing else
    assert r.world.files() == {**before, "watcher_policies.json": (REPO / "watcher_policies.json").read_bytes()}
    assert not (r.ws / "loop_pub").exists()


def test_a_replay_workspace_is_not_made_real_by_the_loop(tmp_path, monkeypatch, capsys):
    r = Real(tmp_path, monkeypatch, release=False)
    assert r.create() == 0
    m = r.marker()
    assert m["mode"] == "replay" and "real" not in m
    monkeypatch.setattr(sr, "load_real_binding", lambda *a: pytest.fail("a replay workspace asked"))
    assert r.load().real is None
    with pytest.raises(FileNotFoundError, match="loop_pub"):     # as today: its own pointer, not there
        r.go()
    assert r.marker() == m and not (r.ws / "loop_runs/real_root.json").exists()


def test_the_gpus_stay_visible_for_the_steps(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delitem(sys.modules, "scripts.stage_release")
    monkeypatch.delattr(sys.modules["scripts"], "stage_release", raising=False)
    MW.stage_release()
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


# ----------------------------------------------------------------------------- 4: root, links ----
@pytest.mark.parametrize("change,code", [
    (lambda m: m["real"].update(config_sha256="0" * 64), "REAL_BINDING_CHANGED"),
    (lambda m: m["real"].update(root="/elsewhere"), "REAL_BINDING_CHANGED"),
    (lambda m: m["real"].pop("root"), "REAL_BINDING_CHANGED"),
    (lambda m: m.pop("real"), "REAL_BINDING_CHANGED"),
    (lambda m: m["stream"].update(stream_id="other"), "STREAM_CROSSED"),
    (lambda m: m["stream"].update(ledger_dir=m["workspace"]), "STREAM_CROSSED"),
    (lambda m: m["stream"].update(watch_pointer=m["workspace"] + "/daily3_current.json"), "STREAM_CROSSED"),
    (lambda m: m["stream"].pop("ledger_dir"), "WORKSPACE_STREAM_UNDECLARED"),
])
def test_another_root_config_or_path_is_refused(real, capsys, change, code):
    real.marker(change)
    refused(real, capsys, code)


def test_another_config_file_is_refused_though_it_loads(real, capsys):
    config = real.ws / "configs/real_stream.json"
    config.write_text(config.read_text() + "\n")
    refused(real, capsys, "REAL_BINDING_CHANGED")


def test_paths_on_the_command_line_must_be_the_same(real, monkeypatch, capsys):
    base = ("--loop", "--loop-primary-k", "20", "--loop-seal-k", "20")
    refused(real, capsys, "STREAM_CROSSED", *base, "--loop-ledger-dir", str(real.ws))
    begins(real, monkeypatch, capsys, *base, "--loop-ledger-dir", str(real.root / "predictions"))


def test_another_primary_arm_than_the_streams_is_refused(real, capsys):
    refused(real, capsys, "PRIMARY_ARM", "--loop", "--loop-primary-k", "10", "--loop-seal-k", "10", "20")


def test_the_second_workspace_on_one_root_is_refused(real, monkeypatch, capsys):
    """Both start on a fresh root; the stream's own binding file goes to the first one only."""
    other = real.tmp / "other"
    shutil.copytree(real.ws, other)
    dump(other / WL.MARKER_NAME, {**real.marker(), "workspace": str(other)})
    one, two = (WL.LoopRunner(SimpleNamespace(config=None), WL.load_workspace(str(w)), out=print)
                for w in (real.ws, other))
    one.start("loop"), two.start("loop")
    one._claim_root(), one._claim_root()
    path = real.root / "predictions" / WL.BINDING_NAME
    before = path.read_bytes()
    with pytest.raises(WL.LoopRefusal, match="STREAM_CROSSED"):
        two._claim_root()
    assert path.read_bytes() == before and json.loads(before)["workspace"] == str(real.ws)
    one.claim.release(), two.claim.release()
    begins(real, monkeypatch, capsys)
    real.ws = other
    refused(real, capsys, "STREAM_CROSSED")


def test_another_device_or_inode_is_accepted_and_written_down(real, monkeypatch, capsys):
    """A restore: the same files under the same path, in another folder."""
    old = real.root.stat().st_ino
    kept = real.tmp / "kept"
    real.root.rename(kept)
    shutil.copytree(kept, real.root)
    new = real.root.stat().st_ino
    assert new != old
    before = real.marker()
    begins(real, monkeypatch, capsys)
    assert real.marker() == before and before["real"]["note"]["root_inode"] == old
    seen = json.loads((real.ws / "loop_runs/real_root.json").read_text())
    assert seen["note"] == {"root_device": real.root.stat().st_dev, "root_inode": new}


RECORD = "predictions/release_record.jsonl"


@pytest.mark.parametrize("name,kind", [(n, k) for n in ("daily3_current.json", "daily3_candidate.json", RECORD)
                                       for k in ("link", "second name", "folder")] + [(RECORD, "linked folder")])
def test_a_file_that_is_not_plain_is_not_read(real, monkeypatch, capsys, name, kind):
    path, away = real.root / name, real.tmp / "outside"
    if kind == "linked folder":
        path.parent.rename(away)
        path.parent.symlink_to(away)
    elif kind == "second name":
        os.link(path, away)
    else:
        path.rename(away)
        path.symlink_to(away) if kind == "link" else path.mkdir()
    opened = []
    monkeypatch.setattr(WL, "version_released", lambda *a: opened.append(a))
    assert real.go() == 2
    out = capsys.readouterr().out
    assert "[LOOP] REFUSED STREAM_FILE_NOT_PLAIN: " in out and path.name in out and not opened
    notices = real.root / sr.OWNER_NOTICES_REL
    lines = [json.loads(x) for x in notices.read_text().splitlines()] if notices.exists() else []
    if kind == "linked folder":
        assert not lines                          # the notice file lies behind the same link
        return
    assert [(n["code"], n["file"]) for n in lines] == [("LOOP_STREAM_FILE_NOT_PLAIN", path.name)]
    assert real.go() == 2 and len(notices.read_text().splitlines()) == 1        # said once


def test_the_same_fault_after_a_repair_is_told_again(real, monkeypatch, capsys):
    path, away = real.root / "daily3_current.json", real.tmp / "outside"
    notices = real.root / sr.OWNER_NOTICES_REL
    for told in (1, 2):
        path.rename(away)
        path.symlink_to(away)
        assert real.go() == real.go() == 2
        assert len(notices.read_text().splitlines()) == told
        path.unlink()
        away.rename(path)
        capsys.readouterr()
        begins(real, monkeypatch, capsys)


def test_the_files_are_looked_at_before_every_question(real):
    ws = real.load()
    c, _ = real.names()
    cur = real.world.pointer()
    assert WL.version_released(ws, cur["sha256"]) and not WL.version_released(ws, c["sha256"])
    path = real.root / "daily3_current.json"
    path.rename(real.tmp / "outside")
    path.symlink_to(real.tmp / "outside")
    with pytest.raises(WL.LoopRefusal, match="STREAM_FILE_NOT_PLAIN"):
        WL.version_released(ws, cur["sha256"])


# -------------------------------------------------------------- 5, 7: nothing read, nothing shown ----
_watched = {"names": (), "seen": []}


def _hook(event, args):
    if event == "open" and _watched["names"] and any(n in str(args[0]) for n in _watched["names"]):
        _watched["seen"].append(str(args[0]))


sys.addaudithook(_hook)


@pytest.fixture
def opens():
    yield _watched
    _watched.update(names=(), seen=[])


def cycle(real, c):
    """The records of a cycle on version `c` that waits for a person, as the loop writes them."""
    ws = real.load()
    cdir = Path(ws.runs_dir) / "cyc_00001_20260104T000000000000Z"
    cdir.mkdir(parents=True)
    raw = json.dumps(c).encode()
    snap = real.ws / "snapshot.json"
    snap.write_bytes(raw)
    ctx = {"cycle_id": cdir.name, "workspace": ws.root, "labels": [WL.LABEL_REAL],
           "graded_draw": c["first_draw"], "target_draw": c["last_draw"], "seal_k": [20], "primary_arm": "step6_k20",
           "snapshot_pointer": {"path": str(snap), "sha256": WL.sha256_bytes(raw)},
           "watched_pointer": {"sha256": WL.sha256_file(ws.watch_pointer)},
           "dataset": {"version_id": c["version_id"], "sha256": c["sha256"], "lineage_id": "x"},
           "params": {"execution_set_nodes": "localhost", "diagnostics_level": "full"}}
    ctx["context_sha256"] = WL._ctx_digest(ctx)
    dec = {"steps": [3, 5, 6], "needs_approval": True, "request_id": "r1", "cycle_id": cdir.name,
           "context_sha256": ctx["context_sha256"]}
    dec["decision_sha256"] = WL.sha256_obj(dec)
    pend = {k: dec[k] for k in ("steps", "request_id", "cycle_id", "context_sha256", "decision_sha256")}
    pend["request_sha256"] = WL.sha256_obj(pend)
    for name, o in (("context", ctx), ("decision", dec), ("pending", pend)):
        dump(cdir / f"{name}.json", o)
    return cdir, ctx


def test_the_loop_opens_a_released_version_only(real, monkeypatch, opens):
    """Point 4, held by the program: pin and freeze refuse before the version file is opened."""
    c, words = real.names()
    r = WL.LoopRunner(SimpleNamespace(config=None), real.load(), out=print)
    _, ctx = cycle(real, c)
    opens.update(names=(c["filename"],))
    with pytest.raises(WL.LoopRefusal) as e:
        r._freeze(ctx)
    assert e.value.code == "VERSION_NOT_RELEASED" and not any(w in str(e.value) for w in words)
    open(real.root / c["filename"], "rb").close()
    assert opens["seen"]                                                  # the look itself works
    opens["seen"].clear()
    r.last_handing = lambda: (None, False)
    r.ws.watch_pointer = str(real.root / sr.CANDIDATE_POINTER_NAME)
    with pytest.raises(WL.LoopRefusal, match="VERSION_NOT_RELEASED"):
        r.pin()
    (real.root / sr.RELEASE_RECORD_REL).write_text("damaged\n")           # unknown is not released
    with pytest.raises(WL.LoopRefusal, match="VERSION_NOT_RELEASED"):
        WL.require_released(r.ws, "0" * 64)
    assert not opens["seen"]


def test_label(real):
    ws = real.load()
    r = WL.LoopRunner(SimpleNamespace(config=None), ws, out=lambda t: None)
    cdir = real.ws / "loop_runs/cyc_00009_x"
    cdir.mkdir(parents=True)
    assert r._terminal(str(cdir), None, WL.STOPPED, "x")["labels"] == ["REAL_STREAM"]
    ws.real = None
    assert r._terminal(str(cdir), None, WL.STOPPED, "x")["labels"] == ["DEVELOPMENT_DATA"]


# ----------------------------------------------------------------------------- 3: manual route ----
def test_the_fixture_route_is_closed(real, capsys):
    refused(real, capsys, "FIXTURE_REPLAY_ONLY", "--loop", "--loop-primary-k", "20",
            "--loop-replay-approval-fixture", "x.json")


@pytest.mark.parametrize("which", ["approve", "reject"])
def test_the_persons_route(real, monkeypatch, capsys, which):
    """person: it works, with the record and a notice. watcher: refused before anything is written."""
    c = real.world.pointer()
    cdir, ctx = cycle(real, c)
    argv = (f"--{which}-loop", cdir.name, "--request-id", "r1")
    real.switch("on", trigger_approver={"retrain": "watcher"})
    refused(real, capsys, "MANUAL_ROUTE_CLOSED", *argv)
    assert not (cdir / "approval.json").exists()

    real.switch("on", trigger_approver={"retrain": "person"})
    notices, ran = real.root / sr.OWNER_NOTICES_REL, []

    def steps(self, *a, **k):
        ran.append(notices.exists())
        return False, 3, "halt"
    monkeypatch.setattr(WL.LoopRunner, "run_steps", steps)
    assert real.go(*argv) == (1 if which == "approve" else 0)
    out = capsys.readouterr().out
    line, *more = [json.loads(x) for x in notices.read_text().splitlines()]
    assert [n["code"] for n in more] == (["LOOP_CYCLE_STOPPED"] if which == "approve" else [])   # its step failed
    assert (line["code"], line["action"], line["request_id"]) == ("LOOP_MANUAL_ROUTE_USED", which, "r1")
    assert (line["grading_version_id"], line["grading_dataset_sha256"]) == (c["version_id"], c["sha256"])
    assert json.loads((cdir / "approval.json").read_text())["request_id"] == "r1"
    assert ran == ([True] if which == "approve" else [])                  # the notice came first
    assert c["version_id"] in out                                          # it is released


@pytest.mark.parametrize("which", ["approve", "reject"])
@pytest.mark.parametrize("why,code", [("not released", "VERSION_NOT_RELEASED"), ("stop", "STOP_PRESENT"),
                                      ("step 5", "STEP5_DIAGNOSTICS_UNDECLARED")])
def test_a_refused_use_leaves_the_request_as_it_was(real, monkeypatch, capsys, which, why, code):
    """No approval used up and no notice of a use that did not happen."""
    c = real.names()[0] if why == "not released" else real.world.pointer()
    cdir, _ = cycle(real, c)
    if why == "stop":
        real.halt.write_text("x")
    elif why == "step 5":
        man = real.ws / "agent_manifests/reinforcement.json"
        dump(man, {"default_params": {}})
    argv = (f"--{which}-loop", cdir.name, "--request-id", "r1")
    if which == "reject" and why != "not released":
        assert real.go(*argv) == 0                                         # a rejection starts nothing
        return
    before = real.world.files()
    assert real.go(*argv) == 2 and f"REFUSED {code}" in capsys.readouterr().out
    assert real.world.files() == before and not (cdir / "approval.json").exists()


def test_a_shown_notice_names_a_released_version_only(real):
    c, words = real.names()
    ws = real.load()
    key = WL.write_notice(ws, "LOOP_MANUAL_ROUTE_USED", "x", grading_version_id=c["version_id"])
    text = WL.shown_notice(ws, key, False)
    assert staged_label(c["version_id"]) in text and not any(w in text for w in words)
    assert c["version_id"] in WL.shown_notice(ws, key, True)


def test_no_notice_no_approval(real, monkeypatch, capsys):
    cdir, _ = cycle(real, real.world.pointer())
    (real.root / sr.OWNER_NOTICES_REL).symlink_to(real.tmp / "outside")
    refused(real, capsys, "NOTICE_NOT_WRITTEN", "--reject-loop", cdir.name, "--request-id", "r1")
    assert not (cdir / "approval.json").exists() and not (real.tmp / "outside").exists()


def test_a_notice_that_cannot_be_written_is_no_crash(real, monkeypatch):
    ws, path = real.load(), real.root / sr.OWNER_NOTICES_REL
    lock = Path(sr.PC.lock_path(path))
    lock.symlink_to(real.tmp / "outside")
    assert WL.write_notice(ws, "LOOP_NO_SEAL", "x") is None and not (real.tmp / "outside").exists()
    lock.unlink()

    def full(*a):
        raise OSError(28, "made up")
    monkeypatch.setattr(sr.PC, "append_owner_notice", full)
    assert WL.write_notice(ws, "LOOP_NO_SEAL", "x") is None


# ------------------------------------------------------------------------------ 8, 9: the stop ----
def test_the_stop_comes_before_an_open_cycle_is_touched(real, capsys):
    cdir, _ = cycle(real, real.world.pointer())
    for path in cdir.iterdir():
        if path.name != "context.json":
            path.unlink()
    real.halt.write_text("made up")
    assert real.go() == 0 and "[LOOP] halt" in capsys.readouterr().out
    assert [x.name for x in cdir.iterdir()] == ["context.json"]


def persistent(real, monkeypatch):
    """The persistent stop file in the test's folder. The volatile roots and the old file are set for
    the test: its folder lies under /tmp, and the machine's own /tmp/agent_halt is not looked at."""
    path = real.tmp / "state/halt"
    path.parent.mkdir()
    monkeypatch.setattr(KS, "VOLATILE_ROOTS", ("/nowhere",))
    monkeypatch.setattr(KS, "LEGACY_HALT_PATH", str(real.tmp / "legacy_halt"))
    monkeypatch.setattr(KS, "_last_lookup_issue", {})
    monkeypatch.setenv(SETTING, str(path))
    real.halt = path
    return path, real.tmp / "legacy_halt"


@pytest.mark.parametrize("where", ["unset, old file", "set, persistent file", "set, old file"])
def test_a_stop_in_each_place_stops_the_loop(real, monkeypatch, capsys, where):
    stop = real.halt
    if where != "unset, old file":
        stop = persistent(real, monkeypatch)[where == "set, old file"]
    stop.write_text("made-up stop")
    assert real.go() == 0
    out = capsys.readouterr().out
    assert "[LOOP] halt" in out and "REFUSED" not in out
    stop.unlink()
    begins(real, monkeypatch, capsys)


def test_the_stop_reason_stays_out_of_the_alert_and_the_log(real, monkeypatch, capsys, caplog):
    c, words = real.names()
    _, old = persistent(real, monkeypatch)
    monkeypatch.setenv("TFM_WATCHER_HALT_LEGACY", "off")
    reason = f"stopped at {c['filename']} {c['sha256']}"
    old.write_text(reason)
    sent = []
    monkeypatch.setattr(KS.subprocess, "Popen", lambda argv, **k: sent.append(argv[1]))
    real.mp.setattr(WL, "c13_interface", lambda *a: {"result_json": True, "audit_only": True})
    with caplog.at_level(logging.DEBUG):
        assert real.go() == 0
    out = capsys.readouterr().out
    assert sent == [f"[WATCHER][HALT] {old}: Legacy halt found after cutover"] and sent[0] in caplog.text
    assert not any(w in text for w in words for text in (sent[0], caplog.text, out))
    KS._last_lookup_issue.clear()
    assert KS.probe_halt().message == f"{old}: Legacy halt found after cutover: {old}: {reason}"
    assert reason in sent[1]                                              # without the keyword: today's text


def test_every_answer_of_the_look_without_its_reason(real, monkeypatch):
    path, old = persistent(real, monkeypatch)
    monkeypatch.setattr(KS, "_alert", lambda m: None)
    assert KS.probe_halt(withhold_reason=True) == KS.probe_halt()
    path.write_text("the reason")
    got = KS.probe_halt(withhold_reason=True)
    assert got.blocked and got.message == f"{path}: Manual halt requested"
    path.write_bytes(b"\xff")
    assert KS.probe_halt(withhold_reason=True).message == f"{path}: Halt reason could not be read"
    monkeypatch.setitem(KS._unconfirmed, str(path), "Halt creation could not be confirmed: the reason")
    assert KS.probe_halt(withhold_reason=True).message == f"{path}: Halt creation could not be confirmed"
    monkeypatch.setenv(SETTING, "relative")
    assert KS.probe_halt(withhold_reason=True) == KS.probe_halt()
