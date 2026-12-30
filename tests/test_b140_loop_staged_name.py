"""M1 item 17 (row B140): no message of agents/watcher_loop.py names an unreleased draw file.

Owner 2026-12-11 9:17 AM: a staged file's name counts as holding an unreleased draw value. Design:
REV9 section 5.8.1. Every file is made up, inside the temporary folder of the test. The loop refuses
every workspace mode but replay; these tests build a real-form Workspace object themselves and leave
that refusal alone (test_the_loop_still_refuses_every_mode_but_replay).
"""
import argparse
import ast
import collections
import contextlib
import hashlib
import io
import json
import logging
import os
import sys
import tempfile
import traceback
import types
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agents.safety import kill_switch as KS
from miner import dataset_authority as DA
from utils import dataset_release as DR
from utils.staged_label import label_matches

LOOP_FILE = REPO / "agents" / "watcher_loop.py"
SOURCE = LOOP_FILE.read_text(encoding="utf-8")
RECORD_SCHEMA = "tfm.e2e.release_record.v1"
ROWS = [{"date": "2040-01-01", "session": "midday", "draw": 101},
        {"date": "2040-01-01", "session": "evening", "draw": 202},
        {"date": "2040-01-02", "session": "midday", "draw": 303}]
STAMPS = ("20400102T120000000000Z", "20400103T120000000000Z", "20400104T120000000000Z")


def load_loop(*changes):
    """The loop module from its source, with (old, new) text changes: a mutant is never written."""
    src = SOURCE
    for old, new in changes:
        if old not in src:
            raise AssertionError(f"mutant text not found: {old[:60]}")
        src = src.replace(old, new)
    mod = types.ModuleType("agents.watcher_loop")
    mod.__file__ = str(LOOP_FILE)
    exec(compile(src, str(LOOP_FILE), "exec"), mod.__dict__)
    return mod


WL = load_loop()


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Stream:
    """A publication folder with a released version and a staged successor, and a workspace."""

    def __init__(self, W, mode="real", outside=False):
        self.W = W
        self.box = tempfile.TemporaryDirectory()
        top = Path(os.path.realpath(self.box.name))
        self.root = top / "ws"
        self.pub = top / "pub" if outside else self.root
        self.root.mkdir()
        self.pub.mkdir(exist_ok=True)
        self.record = self.pub / "predictions" / "release_record.jsonl"
        self.cur = self.version(STAMPS[0], ROWS[:1], None)
        self.cand = self.version(STAMPS[1], ROWS[:2], self.cur["sha256"])
        self.point("daily3_current.json", self.cur)
        self.candidate = self.point("daily3_candidate.json", self.cand)
        (self.root / "loop_runs").mkdir()
        marker = {"schema": W.SCHEMA_WORKSPACE, "mode": mode, "workspace": str(self.root),
                  "execution_set_nodes": "localhost",
                  "stream": {"stream_id": "made-up", "watch_pointer": str(self.candidate),
                             "ledger_dir": str(self.root / "ledger")}}
        self.ws = W.Workspace(str(self.root), marker)

    def version(self, stamp, rows, pred):
        body = json.dumps(rows).encode()
        vid = f"daily3-{stamp}-{sha(body)[:12]}"
        (self.pub / f"{vid}.json").write_bytes(body)
        ends = [{k: r[k] for k in ("date", "session")} for r in (rows[0], rows[-1])]
        return {"manifest_schema_version": 1, "version_id": vid, "filename": f"{vid}.json",
                "sha256": sha(body), "size_bytes": len(body), "record_count": len(rows),
                "first_draw": ends[0], "last_draw": ends[1],
                "published_utc": "2040-01-03T12:00:00.000000Z",
                "dataset_lineage_id": "daily3-combined-L001", "predecessor_sha256": pred}

    def point(self, name, manifest):
        p = self.pub / name
        p.write_text(json.dumps(manifest, indent=2))
        return p

    def line(self, digest, **fields):
        self.record.parent.mkdir(exist_ok=True)
        with open(self.record, "a", encoding="ascii") as f:
            f.write(json.dumps({"schema": RECORD_SCHEMA, "sha256": digest, **fields}) + "\n")

    def release(self):
        self.line(self.cur["sha256"], kind="bootstrap")
        self.line(self.cand["sha256"], phase="releasing")
        self.point("daily3_current.json", self.cand)
        self.line(self.cand["sha256"], phase="released")

    def runner(self, **kw):
        return self.W.LoopRunner(types.SimpleNamespace(config=None), self.ws, **kw)

    def context(self, m, **changed):
        """A cycle's context as pin() writes it, for the version `m`; `changed` alters the block."""
        cdir = self.root / "loop_runs" / "cyc_00001_20400103T130000000000Z"
        cdir.mkdir(exist_ok=True)
        raw = json.dumps(m, indent=2).encode()
        snap = self.pub / f"loop_snapshot_{cdir.name}.json"
        snap.write_bytes(raw)
        block = {"version_id": m["version_id"], "sha256": m["sha256"], "manifest_sha256": sha(raw),
                 "lineage_id": m["dataset_lineage_id"],
                 "predecessor_sha256": m["predecessor_sha256"],
                 "path": str(self.pub / m["filename"]), "record_count": m["record_count"]}
        block.update(changed)
        ctx = {"cycle_id": cdir.name, "dataset": block,
               "snapshot_pointer": {"path": str(snap), "sha256": sha(raw)}}
        (cdir / "context.json").write_text(json.dumps(ctx))
        return str(cdir), ctx

    def secrets(self, m, *raws):
        """What counts as the name (REV9 5.8.1 rule 1). The size is searched as a whole number."""
        out = [m["version_id"], m["filename"], m["sha256"], m["sha256"][:12]]
        for raw in raws or (self.candidate.read_bytes(),):
            out += [sha(raw), sha(raw)[:12]]
        return out

    def close(self):
        DA.clear_frozen_dataset()
        self.box.cleanup()


def printed(W, stream, act):
    """What main_entry prints for a refusal raised by act(runner), through its own print."""
    args = argparse.Namespace(loop=True, approve_loop=None, reject_loop=None, dry_run=False,
                              loop_primary_k=20, loop_seal_k=None, loop_histories="step1",
                              loop_replay_approval_fixture=None, loop_max_cycles=1,
                              loop_poll_seconds=0.0, loop_watch_pointer=None, loop_ledger_dir=None,
                              loop_runs_dir=None)
    out, err = io.StringIO(), io.StringIO()
    raised = []

    def run(runner, *_a):
        try:
            return act(runner)
        except W.LoopRefusal as e:
            raised.append(e)
            raise

    # the dataset code's own freeze log is item 5's (test_known_limit_freeze_log)
    level = DA.logger.level
    DA.logger.setLevel(logging.CRITICAL)
    try:
        with mock.patch.object(W, "load_workspace", return_value=stream.ws), \
                mock.patch.object(W.LoopRunner, "run", run), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = W.main_entry(types.SimpleNamespace(config=None), args)
    finally:
        DA.logger.setLevel(level)
    assert rc == 2 and len(raised) == 1, (rc, out.getvalue(), err.getvalue())
    return out.getvalue() + err.getvalue(), raised[0]


def outside_refusal(W, stream):
    return printed(W, stream, lambda r: r.pin())


def snapshot_refusal(W, stream, m, **changed):
    _cdir, ctx = stream.context(m, **changed)
    return printed(W, stream, lambda r: r._freeze(ctx))


class Base(unittest.TestCase):
    def stream(self, W=WL, **kw):
        s = Stream(W, **kw)
        self.addCleanup(s.close)
        return s

    def hidden(self, texts, secrets, size=None):
        for text in texts:
            for secret in secrets:
                self.assertNotIn(secret, text)
            if size is not None:
                self.assertNotRegex(text, rf"(?<![0-9]){size}(?![0-9])")

    def unreleased(self, W, prepare=lambda s: None):
        """Both refusals on a staged version, in the exception and in the printed line."""
        s = self.stream(W, outside=True)
        prepare(s)
        text, e = outside_refusal(W, s)
        self.assertEqual(e.code, "STREAM_OUTSIDE_WORKSPACE")
        self.hidden((text, e.detail), s.secrets(s.cand), s.cand["size_bytes"])
        label = e.detail.split()[-1]
        self.assertTrue(label_matches(label, s.cand["version_id"]), e.detail)
        self.assertIn(label, text)

        s = self.stream(W)
        prepare(s)
        text, e = snapshot_refusal(W, s, s.cand, sha256="d" * 64, manifest_sha256="e" * 64)
        self.assertEqual(e.code, "SNAPSHOT_CHANGED")
        self.hidden((text, e.detail), s.secrets(s.cand) + ["d" * 12, "e" * 12], s.cand["size_bytes"])
        self.assertTrue(label_matches(e.detail.split()[0], s.cand["version_id"]), e.detail)
        self.assertTrue(e.detail.endswith(" (differs: sha256)"), e.detail)
        self.assertIn(e.detail, text)
        return s


class TestRefusals(Base):
    def test_1_unreleased_shows_the_label(self):
        self.unreleased(WL)
        self.unreleased(WL, lambda s: s.line(s.cand["sha256"], phase="releasing"))
        self.unreleased(WL, lambda s: s.line(s.cand["sha256"], kind="withdrawn"))
        self.unreleased(WL, lambda s: s.line(s.cand["sha256"], kind="root", phase="completed",
                                             placement="main"))

    def test_2_the_search_finds_what_is_there(self):
        s = self.stream(outside=True)
        outside_refusal(WL, s)
        pointer = s.candidate.read_text()
        snap = next(s.pub.glob("loop_snapshot_*.json")).read_text()
        for text in (pointer, snap):
            for secret in s.secrets(s.cand)[:4]:
                with self.assertRaises(AssertionError):
                    self.hidden((text,), [secret])
            with self.assertRaises(AssertionError):
                self.hidden((text,), [], s.cand["size_bytes"])
        s = self.stream()
        cdir, _ctx = s.context(s.cand)
        for secret in s.secrets(s.cand):
            self.assertIn(secret, (Path(cdir) / "context.json").read_text())

    def test_3_after_the_release_todays_text(self):
        s = self.stream(outside=True)
        s.release()
        text, e = outside_refusal(WL, s)
        self.assertEqual(e.detail, f"resolved version {s.pub / s.cand['filename']}")
        self.assertEqual(text, f"[LOOP] REFUSED STREAM_OUTSIDE_WORKSPACE: {e.detail}\n")

        # the frozen version and the pinned one differ, and both are released
        s = self.stream()
        s.release()
        block = s.context(s.cur)[1]["dataset"]
        text, e = snapshot_refusal(WL, s, s.cand, **block)
        self.assertEqual(e.detail, f"{s.cand['version_id']} != {block}")
        self.assertEqual(text, f"[LOOP] REFUSED SNAPSHOT_CHANGED: {e.detail}\n")

    def test_one_released_version_does_not_open_the_block_of_another(self):
        s = self.stream()
        block = s.context(s.cand)[1]["dataset"]
        text, e = snapshot_refusal(WL, s, s.cur, **block)
        self.hidden((text, e.detail), s.secrets(s.cand), s.cand["size_bytes"])
        self.assertTrue(e.detail.startswith(f"{s.cur['version_id']} != staged-{STAMPS[1]} "), e.detail)
        # the block names a released version, but its path or predecessor is the staged one
        third = s.version(STAMPS[2], ROWS, s.cur["sha256"])
        s.line(third["sha256"], phase="released")
        plain = s.context(third)[1]["dataset"]
        _text, e = snapshot_refusal(WL, s, s.cur, **plain)
        self.assertEqual(e.detail, f"{s.cur['version_id']} != {plain}")
        for changed in ({"path": block["path"]}, {"predecessor_sha256": s.cand["sha256"]},
                        {"version_id": s.cand["version_id"]}, {"sha256": s.cand["sha256"]},
                        {"manifest_sha256": s.cand["sha256"]},
                        {"lineage_id": block["manifest_sha256"]},
                        {"manifest_sha256": block["manifest_sha256"].upper()},
                        {"manifest_sha256": block["manifest_sha256"]}):
            with self.subTest(changed=changed):
                text, e = snapshot_refusal(WL, s, s.cur, **{**plain, **changed})
                self.hidden((text, e.detail), s.secrets(s.cand), s.cand["size_bytes"])
                self.hidden((text.lower(), e.detail.lower()), [block["manifest_sha256"]])
        self.assertEqual(e.detail, f"{s.cur['version_id']} != {third['version_id']} "
                                   "(differs: version_id, sha256)")
        # the claim did not clear the staged pointer's digest; the staged version's release does
        self.assertIn(block["manifest_sha256"], s.ws.withheld_digests)
        s.release()
        s.point("daily3_current.json", s.cur)
        WL.note_block(s.ws, block)
        self.assertNotIn(block["manifest_sha256"], s.ws.withheld_digests)
        mixed = {**plain, "manifest_sha256": block["manifest_sha256"]}
        _text, e = snapshot_refusal(WL, s, s.cur, **mixed)
        self.assertEqual(e.detail, f"{s.cur['version_id']} != {mixed}")

    def test_a_pointer_digest_seen_beside_two_versions_stays_hidden(self):
        """Neither version is released when they are noted; then only the wrong one is."""
        for mixed_first in (True, False):
            with self.subTest(mixed_first=mixed_first):
                s = self.stream()
                block = s.context(s.cand)[1]["dataset"]
                third = s.version(STAMPS[2], ROWS, s.cur["sha256"])
                mixed = dict(s.context(third)[1]["dataset"], manifest_sha256=block["manifest_sha256"])
                for noted in (mixed, block) if mixed_first else (block, mixed):
                    WL.note_block(s.ws, noted)
                s.line(third["sha256"], phase="released")
                WL.note_block(s.ws, mixed)
                self.assertEqual(WL.shown_text(s.ws, block["manifest_sha256"]), WL.NAME_WITHHELD)
                self.assertEqual(WL.shown_text(s.ws, third["sha256"]), third["sha256"])
                s.release()                                 # now the other one too
                WL.note_block(s.ws, block)
                self.assertEqual(WL.shown_text(s.ws, block["manifest_sha256"]),
                                 block["manifest_sha256"])

    def test_a_held_pointer_digest_is_not_opened_by_a_second_damaged_block(self):
        """The first block pairs the staged pointer's digest with a wrong name or sha256; the second
        claims it for a released version. A right block that follows a damaged one of its own version
        looks the same to the loop, so its pointer digest stays hidden too (READY, limit 11)."""
        for own in (False, True):
            for wrong in ({"version_id": "current"}, {"sha256": None}, {"sha256": 5},
                          {"sha256": "staged"}, {"version_id": "file"}, {"sha256": "capitals"}):
                with self.subTest(own=own, wrong=wrong):
                    s = self.stream()
                    third = s.version(STAMPS[2], ROWS, s.cur["sha256"])
                    s.line(third["sha256"], phase="released")
                    claimed = dict(s.context(third)[1]["dataset"])
                    if not own:
                        claimed["manifest_sha256"] = s.context(s.cand)[1]["dataset"]["manifest_sha256"]
                    real = {"current": s.cur["version_id"], "staged": s.cand["sha256"],
                            "file": third["filename"], "capitals": third["sha256"].upper()}
                    WL.note_block(s.ws, {**claimed, **{k: real.get(v, v) for k, v in wrong.items()}})
                    self.assertIn(claimed["manifest_sha256"], s.ws.withheld_digests)
                    for _again in range(2):
                        text, e = snapshot_refusal(WL, s, s.cur, **claimed)
                        self.hidden((text, e.detail), [claimed["manifest_sha256"]])
                        self.assertEqual(e.detail, f"{s.cur['version_id']} != {third['version_id']} "
                                                   "(differs: version_id, sha256)")
                        line = e.detail
                        if wrong == {"sha256": "capitals"}:     # noted as a digest of its own, and it
                            twelve = third["sha256"][:12]       # hides the released one (limit 11)
                            line = line.replace(twelve, WL.NAME_WITHHELD)
                        self.assertIn(line, text)
                        self.assertEqual(WL.shown_text(s.ws, claimed["manifest_sha256"]),
                                         WL.NAME_WITHHELD)

    def unknown_state(self, W):
        def bad_record(s):
            s.release()
            s.line(s.cand["sha256"], phase="done")

        def no_pointer(s):
            s.release()
            (s.pub / "daily3_current.json").unlink()

        for prepare in (bad_record, no_pointer):
            with self.subTest(prepare.__name__):
                self.unreleased(W, prepare)

    def test_4_unknown_state_shows_the_label(self):
        self.unknown_state(WL)

    def test_a_name_the_label_function_refuses_gives_a_fixed_word(self):
        s = self.stream()
        for name in ("/x/" + s.cand["filename"], "made_up.json", "", None, 5):
            with self.subTest(name=name):
                self.assertEqual(WL.shown_version(s.ws, name, s.cand["sha256"]), WL.NAME_WITHHELD)

    def test_5_replay_texts_are_todays_and_nothing_asks_about_release(self):
        def refuse(*_a, **_k):
            raise AssertionError("a replay workspace asked about release")

        with mock.patch.object(DR, "release_status", refuse), \
                mock.patch("utils.staged_label.name_for_output", refuse):
            s = self.stream(mode="replay", outside=True)
            text, _e = outside_refusal(WL, s)
            self.assertEqual(text, "[LOOP] REFUSED STREAM_OUTSIDE_WORKSPACE: resolved version "
                                   f"{s.pub / s.cand['filename']}\n")
            s = self.stream(mode="replay")
            block = dict(s.context(s.cand)[1]["dataset"], sha256="d" * 64)
            text, _e = snapshot_refusal(WL, s, s.cand, sha256="d" * 64)
            self.assertEqual(text, f"[LOOP] REFUSED SNAPSHOT_CHANGED: {s.cand['version_id']} != "
                                   f"{block}\n")
            self.assertEqual((s.ws.released_names, s.ws.withheld_digests), (set(), set()))
            line = f"any text {s.cand['filename']} {s.cand['sha256']}"
            self.assertIs(WL.shown_text(s.ws, line), line)
            # no workspace yet: the marker was refused, so its mode is not to be trusted
            self.assertEqual(WL.shown_text(None, line),
                             f"any text staged-{STAMPS[1]} {WL.NAME_WITHHELD}")

    def test_6_no_message_shows_the_snapshots_content(self):
        s = self.stream()
        _cdir, ctx = s.context(s.cand)
        snap = Path(ctx["snapshot_pointer"]["path"])
        ctx["snapshot_pointer"]["sha256"] = "0" * 64
        text, e = printed(WL, s, lambda r: r._freeze(ctx))
        self.assertEqual((e.code, e.detail), ("SNAPSHOT_CHANGED", str(snap)))
        self.hidden((text,), s.secrets(s.cand, snap.read_bytes()), s.cand["size_bytes"])
        s = self.stream(outside=True)
        text, _e = outside_refusal(WL, s)
        snaps = list(s.pub.glob("loop_snapshot_*.json"))
        self.assertEqual([p.name for p in snaps],
                         [f"loop_snapshot_{next((s.root / 'loop_runs').iterdir()).name}.json"])
        self.assertEqual(snaps[0].read_bytes(), s.candidate.read_bytes())
        self.hidden((text,), s.secrets(s.cand, snaps[0].read_bytes()))


class TestOtherMessages(Base):
    def test_stray_process_line(self):
        for cut in (0, 3, 9):
            with self.subTest(cut=cut):
                s = self.stream()
                cdir, _ctx = s.context(s.cand)
                cmd = f"python3 prediction_generator.py --lottery-history {s.cand['version_id']}.json"
                if cut:
                    cmd = cmd[:-len(".json") - cut]          # the scan keeps 200 characters
                hits = [{"pid": 7, "cmd": cmd}]
                with mock.patch.object(WL, "scan_workspace_processes", return_value=hits):
                    act = (lambda r: WL.assert_no_live_children(s.ws, cdir))
                    text, e = printed(WL, s, act)
                    self.hidden((text, e.detail), s.secrets(s.cand) + [s.cand["sha256"][:3 if cut == 9 else 9]])
                    self.assertIn(f"staged-{STAMPS[1]}", text)
                    s.release()
                    text, e = printed(WL, s, act)
                    want = f"processes in the workspace not in the journal: {hits}"
                    if cut:                                   # a cut name is no whole name
                        want = want.replace(cmd.split()[-1], f"staged-{STAMPS[1]}")
                    self.assertEqual(e.detail, want)
                    self.assertIn(e.detail, text)

    def test_the_reason_of_the_stop_file(self):
        """_halted prints it. WATCHER writes the first 100 characters of a decision's reasoning into
        it (_handle_escalate), and those may name files."""
        for mode in ("real", "replay"):
            for left in (None, 9, 3, 0):                    # characters of the digest before the cut
                with self.subTest(mode=mode, left=left):
                    s = self.stream(mode=mode)
                    vid, label = s.cand["version_id"], f"staged-{STAMPS[1]}"
                    shown = s.cand["filename"] if left is None else vid[:len(vid) - 12 + left]
                    front = "File validation failed: ['"
                    if left is not None:                    # a folder that puts the cut there
                        front += "x" * (100 - len(front) - len(shown) - 1) + "/"
                    reasoning = f"{front}{s.cand['filename']}: File missing']"
                    reason = f"Escalated at step 3: {reasoning[:100]}"
                    self.assertTrue(shown in reason if left is None else reason.endswith(shown))
                    halt = s.root / "halt"
                    halt.write_text(reason)
                    lines = []
                    runner = s.runner(out=lines.append)
                    runner.watcher.config = types.SimpleNamespace(halt_file=str(halt))
                    # the real probe; every path it looks at is made up, and it may send no alert
                    with mock.patch.dict(os.environ, {KS.HALT_PATH_SETTING: str(halt)}), \
                            mock.patch.object(KS, "LEGACY_HALT_PATH", str(s.root / "old_halt")), \
                            mock.patch.object(KS, "VOLATILE_ROOTS", ()), \
                            mock.patch.object(KS, "_alert", side_effect=AssertionError("alert")):
                        self.assertTrue(runner._halted())
                        s.release()
                        WL.note_version(s.ws, vid, s.cand["sha256"])
                        self.assertTrue(runner._halted())
                    whole = f"[LOOP] {halt}: {reason}"
                    hidden = whole.replace(shown, label)
                    if mode == "replay":
                        self.assertEqual(lines, [whole, whole])
                    else:                                   # a cut name is no whole name
                        self.hidden(lines[:1], s.secrets(s.cand))
                        self.assertEqual(lines, [hidden, whole if left is None else hidden])

    def record_refused(self, W):
        """[item 27] The ledger folder is named after the staged version and its ledger may not be
        read: the refusal prints the path twice and the error's text once."""
        s = self.stream(W)
        cdir, ctx = s.context(s.cand)
        ctx.update(seal_k=[20], target_draw={"date": "2040-01-03", "session": "midday"})
        (Path(cdir) / "context.json").write_text(json.dumps(ctx))
        folder = s.root / s.cand["version_id"]
        folder.mkdir()
        s.ws.ledger_dir = str(folder)
        ledger = Path(s.ws.ledger)
        ledger.write_bytes(b"")
        ledger.chmod(0)
        text, e = printed(W, s, lambda r: r.reconcile(cdir))
        self.assertEqual(e.code, "CYCLE_RECORD_UNREADABLE")
        self.assertEqual(e.detail.count(s.cand["version_id"]), 3, e.detail)
        self.hidden((text,), s.secrets(s.cand))
        self.assertEqual(text.count(f"staged-{STAMPS[1]}/{ledger.name}"), 3, text)

    def test_item27_the_record_that_must_be_put_right(self):
        self.record_refused(WL)

    def request_lines(self, W):
        """[item 27] The three places that print a regime request: the Python's path and the link to
        an earlier request hold the staged version's name."""
        s = self.stream(W)
        cdir, ctx = s.context(s.cand)
        ctx["context_sha256"] = "c"
        ctx["watched_pointer"] = {"sha256": W.sha256_file(s.ws.watch_pointer)}
        dec = {"request_id": "req-1", "steps": [6], "decision_sha256": "d", "origin": "made up",
               "needs_approval": True, "regime_search": {
                   "previous_rejected": {"cycle_id": "cyc_00000", "request_id": s.cand["filename"]}}}
        (Path(cdir) / "decision.json").write_text(json.dumps(dec))
        lines, label = [], f"staged-{STAMPS[1]}"
        runner = s.runner(out=lines.append)
        with mock.patch.object(sys, "executable", f"/x/{s.cand['version_id']}/python3"), \
                mock.patch.object(W.LoopRunner, "_decision_refused", return_value=None), \
                mock.patch.object(W.LoopRunner, "_pending_unbound", return_value={}), \
                mock.patch.object(W.LoopRunner, "_approval_preamble",
                                  return_value=(cdir, ctx, dec, {})), \
                mock.patch.object(W, "require_step5_diagnostics_declared"):
            runner.write_pending(cdir, ctx)
            with self.assertRaises(W.LoopRefusal) as refused:
                runner.approve("cyc_00001", "req-1")
            text, e = printed(W, s, lambda r: r.reconcile(cdir))
        self.assertEqual((refused.exception.code, e.code),
                         ("REGIME_DISPATCH_UNAVAILABLE", "WAITING_APPROVAL"))
        self.assertEqual(len(lines), 2, lines)
        for shown, names in ((lines[0], 3), (lines[1], 2), (text, 3)):
            self.hidden((shown,), s.secrets(s.cand))
            self.assertEqual(shown.count(label), names, shown)

    def test_item27_the_lines_of_a_regime_request(self):
        self.request_lines(WL)

    def test_stray_process_and_a_context_nested_too_deep(self):
        """json.loads raises RecursionError on it; any other error of that read is no different. The
        refusal comes in every mode; a replay workspace does not even read the file, as before item 17."""
        for mode in ("replay", "real"):
            for deep in (False, True, MemoryError):
                with self.subTest(mode=mode, deep=deep):
                    s = self.stream(mode=mode)
                    cdir, _ctx = s.context(s.cand)
                    if deep is True:
                        (Path(cdir) / "context.json").write_text("[" * 2000 + "]" * 2000)
                    hits = [{"pid": 7, "cmd": f"python3 x.py --lottery-history {s.cand['filename']}"}]
                    read = mock.Mock(side_effect=deep if deep is MemoryError else WL.read_json)
                    with mock.patch.object(WL, "scan_workspace_processes", return_value=hits), \
                            mock.patch.object(WL, "read_json", read):
                        text, e = printed(WL, s, lambda r: WL.assert_no_live_children(s.ws, cdir))
                    self.assertEqual(e.code, "CHILD_UNKNOWN")
                    names = [os.path.basename(c.args[0]) for c in read.call_args_list]
                    today = f"processes in the workspace not in the journal: {hits}"
                    if mode == "replay":
                        self.assertEqual((e.detail, names), (today, []))
                    else:
                        self.assertEqual(e.detail, today.replace(s.cand["filename"],
                                                                 f"staged-{STAMPS[1]}"))
                        self.assertEqual(names, ["context.json"])
                    self.assertEqual(text, f"[LOOP] REFUSED CHILD_UNKNOWN: {e.detail}\n")

    def test_every_printed_line_passes_the_last_check(self):
        s = self.stream()
        _cdir, ctx = s.context(s.cand)
        leak = (f"{s.pub / s.cand['filename']} {s.cand['sha256']} {s.cand['sha256'][:12]} "
                f"{ctx['dataset']['manifest_sha256']}")

        def act(runner):
            WL.note_block(s.ws, ctx["dataset"])
            raise WL.LoopRefusal("GATE_ERROR", leak)

        text, _e = printed(WL, s, act)
        self.hidden((text,), s.secrets(s.cand) + [ctx["dataset"]["manifest_sha256"][:12]])
        lines = []
        runner = s.runner(out=lines.append)
        runner.out(leak)
        self.hidden(lines, s.secrets(s.cand) + [ctx["dataset"]["manifest_sha256"][:12]])
        s.release()
        WL.note_block(s.ws, ctx["dataset"])
        runner.out(leak)
        self.assertEqual(lines[1], leak)

    def test_sampled_hex_forms_of_a_noted_digest_are_hidden(self):
        s = self.stream()
        _cdir, ctx = s.context(s.cand)
        WL.note_block(s.ws, ctx["dataset"])
        n, word = WL.DIGEST_PART, WL.NAME_WITHHELD
        for d in (s.cand["sha256"], ctx["dataset"]["manifest_sha256"]):
            for form in (d, d[:12], d[:8], d[:n], d[20:40], d[30:30 + n], d[-12:], d[-n:],
                         "ab" + d[8:40], d[:12] + "abcdef", "0" * 9 + d[-n:]):
                for typed in (form, form.upper()):
                    with self.subTest(form=typed):
                        self.assertEqual(WL.shown_text(s.ws, f"x {typed}, y"), f"x {word}, y")
            self.assertEqual(WL.shown_text(s.ws, d[:n] + "…"), word + "…")
            short = d[:n - 1]                                       # the stated limit
            self.assertEqual(WL.shown_text(s.ws, f"x {short}, y"), f"x {short}, y")
        for name in (s.cand["version_id"].upper(), s.cand["filename"].upper(),
                     s.cand["version_id"][:-12] + s.cand["sha256"][:12].upper()):
            with self.subTest(name=name):
                self.assertEqual(WL.shown_text(s.ws, name), f"staged-{STAMPS[1]}")

    def test_ordinary_words_and_numbers_stay(self):
        """Whatever the digest is: a year, a time stamp, a cycle id and a label are never hidden."""
        s = self.stream()
        stamp = "20400103T130000000000Z"
        text = (f"[LOOP] cyc_00001_{stamp} STOPPED: 2040-01-03 evening, 2040 rows, k 20, "
                f"staged-{stamp} loop_snapshot_cyc_00001_{stamp}.json dead seed added")
        s.ws.withheld_digests = {"0000120400103130000000000"}
        self.assertEqual(WL.shown_text(s.ws, text), text)
        self.assertEqual(WL.shown_text(s.ws, "00001 20400103"), f"{WL.NAME_WITHHELD} {WL.NAME_WITHHELD}")

    def test_a_released_name_opens_no_other_name_of_the_same_second(self):
        s = self.stream()
        s.release()
        self.assertTrue(WL.note_version(s.ws, s.cand["version_id"], s.cand["sha256"]))
        vid = s.cand["version_id"]
        other = vid[:-12] + sha(b"another version")[:12]
        label = f"staged-{STAMPS[1]}"
        self.assertEqual(WL.shown_text(s.ws, f"{vid} {vid[:-4]} {other} {other[:-4]}"),
                         f"{vid} {label} {label} {label}")

    def test_only_a_whole_released_name_by_itself_is_shown(self):
        s = self.stream()
        s.release()
        self.assertTrue(WL.note_version(s.ws, s.cand["version_id"], s.cand["sha256"]))
        vid, label = s.cand["version_id"], f"staged-{STAMPS[1]}"
        for text in (vid, f"{vid}.json", f"/x/{vid}.json", f"a={vid}.json b", f"{{'a': '{vid}'}}",
                     f'["{vid}", 1]', f"({vid})", f"{vid}: x",
                     f"{vid}, x", f"{vid}.json; x", f"[{vid}]"):
            with self.subTest(text=text):
                self.assertEqual(WL.shown_text(s.ws, text), text)
        for front, behind in (("", "abc"), ("", "0"), ("", "xyz"), ("", "-" + "f" * 12), ("", "_1"),
                              ("", ".json.bak"), ("", ".jsonl"), ("", ".txt"), ("", "/x"), ("", "é"),
                              ("x", ""), ("x-", ""), ("x_", ""), ("x.", ""), ("é", ""), ("+", "")):
            with self.subTest(front=front, behind=behind):
                shown = WL.shown_text(s.ws, f"a {front}{vid}{behind} b")
                self.assertNotIn(vid, shown)
                self.assertIn(label, shown)

    def test_a_staged_name_inside_a_crafted_version_id_is_not_shown(self):
        """The id ends in a released digest's 12 characters but is no whole version name."""
        s = self.stream()
        twelve = s.cur["sha256"][:12]
        for wrong in (f"{s.cand['version_id']}-{twelve}", f"{s.cand['filename']}-{twelve}",
                      f"x-{twelve}", f"x{s.cur['version_id']}", f"{s.cur['version_id']}\n", twelve):
            with self.subTest(wrong=wrong):
                s.ws.released_names.clear()
                cdir, _ctx = s.context(s.cur, version_id=wrong)
                hits = [{"pid": 7, "cmd": f"python3 x.py --lottery-history {s.cand['filename']}"}]
                with mock.patch.object(WL, "scan_workspace_processes", return_value=hits):
                    text, e = printed(WL, s, lambda r: WL.assert_no_live_children(s.ws, cdir))
                self.hidden((text, e.detail), s.secrets(s.cand))
                self.assertIn(f"staged-{STAMPS[1]}", text)
                self.assertEqual(s.ws.released_names, set())

    def test_a_version_withdrawn_later_is_hidden_when_noted_again(self):
        s = self.stream()
        _cdir, ctx = s.context(s.cand)
        s.release()
        WL.note_block(s.ws, ctx["dataset"])
        line = f"{s.cand['version_id']} {s.cand['sha256']}"
        self.assertEqual(WL.shown_text(s.ws, line), line)
        s.line(s.cand["sha256"], kind="withdrawn")
        WL.note_block(s.ws, ctx["dataset"])
        self.assertEqual(WL.shown_text(s.ws, line), f"staged-{STAMPS[1]} {WL.NAME_WITHHELD}")

    def test_pin_notes_the_version_and_the_pointers_own_digest(self):
        """A gate error comes after pin() has read the pointer and before anything else notes it."""
        s = self.stream()
        pointer = sha(s.candidate.read_bytes())
        for digest in (s.cand["sha256"], pointer):
            with self.subTest(pointer=digest == pointer):
                s.ws.withheld_digests.clear()

                def act(runner):
                    runner.gate = {}
                    refusal = WL.LoopRefusal("GATE_ERROR", f"made up, dataset {digest}")
                    with mock.patch.object(WL, "load_checkpoint", return_value=None), \
                            mock.patch.object(runner, "_gate_hook", side_effect=refusal):
                        return runner.pin()

                text, _e = printed(WL, s, act)
                self.assertEqual(text, "[LOOP] REFUSED GATE_ERROR: made up, dataset "
                                       f"{WL.NAME_WITHHELD}\n")

    def test_freeze_notes_the_cycles_version(self):
        """After a restart _freeze is the first to read the cycle's block; a later refusal names it."""
        for key in ("sha256", "manifest_sha256"):
            with self.subTest(key=key):
                s = self.stream()
                _cdir, ctx = s.context(s.cand)

                def act(runner):
                    runner._freeze(ctx)
                    raise WL.LoopRefusal("SOME_CODE", f"made up {ctx['dataset'][key]}")

                text, _e = printed(WL, s, act)
                self.assertEqual(text, f"[LOOP] REFUSED SOME_CODE: made up {WL.NAME_WITHHELD}\n")

    def test_every_mode_but_replay_hides_the_name(self):
        for mode in ("real", "shadow", "Replay", "", None):
            with self.subTest(mode=mode):
                s = self.stream(mode=mode, outside=True)
                self.assertFalse(WL.is_replay(s.ws))
                text, e = outside_refusal(WL, s)
                self.hidden((text, e.detail), s.secrets(s.cand), s.cand["size_bytes"])

    def test_the_version_file_cannot_be_read_after_the_freeze(self):
        import pool_contract as PC
        real = PC.load_rows

        def gone(path):
            os.unlink(path)
            return real(path)

        def no_list(path):
            Path(path).write_text("{}")
            return real(path)

        def bad_json(path):
            Path(path).write_text("[")
            return real(path)

        for broken, kind in ((gone, "FileNotFoundError"), (no_list, "ValueError"),
                             (bad_json, "JSONDecodeError")):
            with self.subTest(broken.__name__), mock.patch.object(PC, "load_rows", broken):
                s = self.stream()
                text, e = printed(WL, s, lambda r: r.pin())
                self.assertEqual(e.code, "DATASET_UNREADABLE")
                self.assertTrue(e.detail.startswith(f"{kind}: "), e.detail)
                whole = "".join(traceback.format_exception(e))
                self.hidden((text, e.detail, whole), s.secrets(s.cand))
                self.assertIsNone(e.__context__)
                if broken is not bad_json:                  # that error's text names no file
                    self.assertIn(f"staged-{STAMPS[1]}", text)
                # replay: today's error, untouched
                s = self.stream(mode="replay")
                with self.assertRaises((OSError, ValueError)) as ctx:
                    printed(WL, s, lambda r: r.pin())
                self.assertEqual(type(ctx.exception).__name__, kind)
                if broken is not bad_json:
                    self.assertIn(s.cand["filename"], str(ctx.exception))

    def test_7a_the_error_being_handled_is_not_printed(self):
        s = self.stream()

        def act(runner):
            try:
                raise ValueError(s.cand["filename"])
            except ValueError:
                raise WL.LoopRefusal("SOME_CODE", "fixed text")

        text, _e = printed(WL, s, act)
        self.assertEqual(text, "[LOOP] REFUSED SOME_CODE: fixed text\n")

    def test_known_limit_freeze_log(self):
        """The dataset code's own freeze log (miner/dataset_authority.py) names the version. It is
        item 5's to change (O-17-2 (a)); once its callers land the last line fails: turn it into
        self.hidden((log.getvalue(),), s.secrets(s.cand))."""
        s = self.stream()
        log = io.StringIO()
        handler = logging.StreamHandler(log)
        level = DA.logger.level
        DA.logger.addHandler(handler)
        DA.logger.setLevel(logging.INFO)
        try:
            s.runner()._freeze(s.context(s.cand)[1])
        finally:
            DA.logger.removeHandler(handler)
            DA.logger.setLevel(level)
        self.assertIn(s.cand["version_id"], log.getvalue())

    def test_known_limit_traceback_of_the_dataset_code(self):
        """An error of the dataset code that is no LoopRefusal leaves the loop with its own text
        (O-17-2 (a), as above; then the last line becomes self.hidden)."""
        s = self.stream()
        (s.pub / s.cand["filename"]).unlink()
        with self.assertRaises(DA.DatasetAuthorityError) as ctx:
            s.runner().pin()
        self.assertIn(s.cand["filename"], str(ctx.exception))

    def test_the_loop_still_refuses_every_mode_but_replay(self):
        s = self.stream()
        (s.root / "loop_workspace.json").write_text(json.dumps(s.ws.marker))
        with self.assertRaises(WL.LoopRefusal) as ctx:
            WL.load_workspace(str(s.root))
        self.assertEqual(ctx.exception.code, "WORKSPACE_MODE")

    def marker_refusal(self, s, **changed):
        """What main_entry prints for the marker of `s` with `changed` keys, read from its file."""
        (s.root / "loop_workspace.json").write_text(json.dumps({**s.ws.marker, **changed}))
        args = argparse.Namespace(loop=True, approve_loop=None, reject_loop=None, dry_run=False,
                                  loop_primary_k=None)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(WL.main_entry(None, args, cwd=str(s.root)), 2)
        return out.getvalue()

    def test_a_damaged_marker_shows_no_version_name_or_digest(self):
        s = self.stream(mode="replay")
        root, label, word = s.ws.root, f"staged-{STAMPS[1]}", WL.NAME_WITHHELD
        pointer = sha(s.candidate.read_bytes())
        for value, shown in ((s.cand["filename"], label), (s.cand["version_id"], label),
                             (s.cand["version_id"].upper(), label), (pointer, word),
                             (pointer.upper(), word), ("0" + pointer, word), ("made up", "made up")):
            with self.subTest(value=value):
                self.assertEqual(self.marker_refusal(s, mode=value),
                                 f"[LOOP] REFUSED WORKSPACE_MODE: mode '{shown}'; v1 runs replay only\n")
                self.assertEqual(self.marker_refusal(s, workspace=f"/x/{value}"),
                                 f"[LOOP] REFUSED WORKSPACE_PATH_MISMATCH: marker names '/x/{shown}', "
                                 f"cwd is {root}\n")
                self.assertTrue(self.marker_refusal(s, execution_set_nodes={"a": value}).startswith(
                    "[LOOP] REFUSED WORKSPACE_EXECUTION_SET_UNDECLARED: marker key "
                    f"'execution_set_nodes' is missing or empty ({{'a': '{shown}'}}); the loop needs "))
        # a valid replay marker gets past all three
        self.assertEqual(self.marker_refusal(s),
                         "[LOOP] REFUSED PRIMARY_K_REQUIRED: --loop needs --loop-primary-k\n")


# ------------------------------------------------------------- every message site of the file ----
# (function, code or call) -> number of sites. COVERED: a version value can reach it. The reason for
# every other one is in docs/drafts/m1_item17_behind_s801a/READY_i17_s801a.md. A site that is new or gone
# fails the test: put it here, with its reason there. Every site is printed only by main_entry's
# print or LoopRunner.out, and both go through shown_text.
COVERED = {
    ("run_steps", "self.out"): 4,               # s922a: also a rerun that did not start or was not taken over;
                                                # s949a: its histories not the approved cut (the check's own reason)
    ("_reconcile_approval", "self.out"): 1,     # s922a: a rerun that ended before its seal, with its step
    ("_watcher_retrain", "self.out"): 1,         # a retrain's outcome, with the error it may have had
    ("grade_practice_candidate", "PRACTICE_GRADE_FAILED"): 1,
    ("grade_practice_candidate", "PRACTICE_GRADE_STATE"): 2,
    ("require_practice_running", "PRACTICE_STOP"): 1,
    ("load_workspace", "WORKSPACE_MODE"): 1,
    ("load_workspace", "WORKSPACE_PATH_MISMATCH"): 1,
    ("require_execution_set", "WORKSPACE_EXECUTION_SET_UNDECLARED"): 1,
    ("assert_no_live_children", "CHILD_UNKNOWN"): 1,
    ("_freeze", "SNAPSHOT_CHANGED"): 2,
    ("pin", "STREAM_OUTSIDE_WORKSPACE"): 1,
    ("pin", "DATASET_UNREADABLE"): 1,
    ("_gate_open", "e.code"): 1,
    ("_gate_hook", "e.code"): 1,
    ("bind_stream", "STREAM_CROSSED"): 2,
    ("load_fixture", "FIXTURE_INVALID"): 2,
    ("check_runs_dir", "RUNS_DIR_NOT_CANONICAL"): 1,
    ("_approval_preamble", "NO_SUCH_CYCLE"): 1,
    ("_approval_refusal", "code"): 1,
    ("_run_child", "self.out"): 1,              # item 16: the name of the step only
    ("_halted", "self.out"): 1,
    ("_note_manual_route", "self.out"): 1,      # item 16: the notice, through notice_for_output
    # item 16, part 2: what a child or the dataset code said, and the notices; tests/test_loop_real_cycle.py
    # looks for the name and the digest in all that is printed and told before a release
    ("_pin_real", "POINTER_UNREADABLE"): 2,
    ("_whole_context", "VERSION_NOT_RELEASED"): 1,
    ("_refused_by", "code"): 1,
    ("_tell", "self.out"): 1,
    ("_release_version", "self.out"): 1,        # says the name of the version it has just released
    ("run", "self.out"): 5,                     # one of them: [LOOP] WAIT and the release program's reason; one item 27's
    ("main_entry", "print"): 1,
    # item 27: a path and an error's text; the request's lines (the path of the Python, and a link to
    # an earlier request read from a saved record)
    ("_record_refused", "CYCLE_RECORD_UNREADABLE"): 1,
    ("reconcile", "WAITING_APPROVAL"): 2,       # one of them item 6's: cycle and request id only
    ("write_pending", "self.out"): 2,           # one of them item 6's: the same and the steps
    ("approve", "self.out"): 1,
    ("_regime_decision_again", "self.out"): 1,  # s936a: the cycle's id and the binding's own detail
    ("_regime_decision_again", "CYCLE_RECORD_UNREADABLE"): 1,  # s942a: an earlier record unread, refused
}
NO_VERSION_VALUE = {
    ("load_workspace", "NOT_A_LOOP_WORKSPACE"): 2,
    ("load_workspace", "WORKSPACE_STREAM_UNDECLARED"): 1,
    ("require_step5_diagnostics_declared", "STEP5_DIAGNOSTICS_UNDECLARED"): 1,
    ("require_step1_execution_set_declared", "STEP1_EXECUTION_SET_UNDECLARED"): 1,
    ("acquire", "WORKSPACE_BUSY"): 1,
    ("bind_stream", "STREAM_OUTSIDE_WORKSPACE"): 1,
    ("bind_stream", "STREAM_BINDING_UNREADABLE"): 1,
    ("bind_stream", "STREAM_UNBOUND_LEDGER"): 1,
    ("require_set_up", "STREAM_FILES_NOT_SET_UP"): 1,       # item 16, part 3: a fixed name and fixed words
    ("intent", "STEP5_DIAGNOSTICS_ARGV"): 1,
    ("refuse", "code"): 1,
    ("assert_no_live_children", "code"): 1,
    ("validate_seal_k", "SEAL_K_INVALID"): 5,
    ("load_checkpoint", "NO_TRAINING_CHECKPOINT"): 1,
    ("load_checkpoint", "CHECKPOINT_MISMATCH"): 1,
    ("checkpoint_from_step5", "CHECKPOINT_MISMATCH"): 2,
    # Practice-only stop path, binding, grading and Chapter 13 interface.
    ("start", "PRACTICE_REQUEST_REQUIRED"): 1,
    ("start", "PRACTICE_BINDING"): 3,
    ("start", "PRACTICE_CANDIDATE_PENDING"): 1,
    ("_freeze", "PRACTICE_BINDING"): 1,
    ("_watcher_retrain", "PROMOTED_MODEL_NOT_COPIED"): 1,       # the cycle, and a model file's own fault
    ("pin", "PRACTICE_RELEASE_UNSETTLED"): 1,
    ("grade_practice_candidate", "PRACTICE_GRADE_INTERRUPTED"): 2,
    ("grade_practice_candidate", "PRACTICE_AUDIT_REQUIRED"): 1,
    ("run", "PRACTICE_AUDIT_REQUIRED"): 1,
    ("c13_interface", "C13_INTERFACE_UNREADABLE"): 1,
    ("validate_steps", "STEPS_NOT_ALLOWED_V1"): 1,
    ("_gate_open", "GATE_MODULE_MISSING"): 1,
    ("_gate_open", "GATE_STATE_ROOT_MISMATCH"): 1,
    ("reconcile", "LATEST_CYCLE_STOPPED"): 1,
    ("_system_error", "SYSTEM_ERROR"): 1,
    ("reconcile", "CYCLE_RECORD_UNREADABLE"): 1,
    ("_reconcile_approval", "APPROVAL_STILL_RUNNING"): 1,
    ("_reconcile_approval", "APPROVAL_RECORD_UNKNOWN"): 1,
    ("_terminal", "self.out"): 1,
    ("pin", "NO_HANDING_CYCLE"): 1,
    ("pin", "ACTIONABLE_REQUEST_PENDING"): 1,
    ("pin", "EXPECTED_SEAL_TARGET"): 1,
    ("run", "ACTIONABLE_REQUEST_PENDING"): 1,
    ("run", "C13_RESULT_INTERFACE_MISSING"): 1,
    ("_approval_preamble", "NOT_LATEST_CYCLE"): 1,
    ("_approval_preamble", "NOT_WAITING_APPROVAL"): 2,
    ("reject", "self.out"): 1,
    ("main_entry", "LOOP_MODE"): 1,
    ("main_entry", "DRY_RUN"): 1,
    ("main_entry", "PRIMARY_K_REQUIRED"): 1,
    ("main_entry", "GATE_LOOP_ONLY"): 1,
    ("main_entry", "REQUEST_ID_REQUIRED"): 1,
    # item 27; reasons in docs/drafts/m1_item27_answer2_s819a/READY_i27_s819a.md
    ("regime_audit", "REGIME_AUDIT_UNBOUND"): 4,
    ("_seal_without_decision", "self.out"): 1,
    ("_replay_decision", "bad[0]"): 1,
    ("_replay_decision", "fixture_changed"): 1,
    ("_replay_decision", "REGIME_REQUEST_CONFLICT"): 1,
    ("_replay_decision", "gate_rebuild_fixture_conflict"): 1,
    ("_replay_decision", "REGIME_GRADE_REQUIRED"): 1,
    ("_replay_decision", "hold"): 1,
    ("_replay_decision", "REGIME_HISTORIES_CHANGED"): 1,
    ("_replay_decision", "self.out"): 2,
    ("_explain", "self.out"): 1,        # practice only; the cycle's name and the report program's last line
    # item 16, part 1: fixed text; require_plain_files adds the fixed name of one of three files
    ("require_real_binding", "REAL_BINDING_CHANGED"): 1,
    ("require_real_binding", "STREAM_CROSSED"): 1,
    ("require_plain_files", "STREAM_FILE_NOT_PLAIN"): 1,
    ("require_released", "VERSION_NOT_RELEASED"): 1,
    ("require_manual_route", "MANUAL_ROUTE_CLOSED"): 1,
    ("_note_manual_route", "NOTICE_NOT_WRITTEN"): 1,
    # item 16, part 2: fixed text; STREAM_CROSSED adds the path of the binding file
    ("run", "PRIMARY_ARM"): 1,
    ("_claim_root", "STREAM_CROSSED"): 1,
    ("_whole_context", "SNAPSHOT_CHANGED"): 1,
    ("_approval_preamble", "STOP_PRESENT"): 2,        # one of them item 27's
    ("main_entry", "FIXTURE_REPLAY_ONLY"): 1,
}
# raised and caught inside load_checkpoint; the text goes out as CHECKPOINT_MISMATCH
CAUGHT_VALUE_ERRORS = 6
# item 27: _record_refused returns the LoopRefusal that is listed above; the two ValueErrors are caught
# in _seal_without_decision and go out through it
RECORD_REFUSED = [("_read_or_refuse", "self._record_refused"), ("_c13_or_refuse", "self._record_refused"),
                  ("_audit_ref", "self._record_refused"), *[("_seal_without_decision", "ValueError")] * 2,
                  ("_seal_without_decision", "self._record_refused")]
# item 16, part 2: _refused_by returns the LoopRefusal listed above; run() catches Waiting and prints it
# (part 3: a context or a file that cannot be read, by its fixed name; the round after Beta's R1: a program that
# could not be ended, by the fixed name of its step and its pid)
RAISED_BY_NAME = {"r._system_error": 1, "self._refused_by": 8, "Waiting": 9}


def message_sites(source):
    """Counter of (enclosing function, code or call) for every LoopRefusal, print and self.out."""
    sites, others = collections.Counter(), []

    def walk(node, func):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func = node.name
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name == "LoopRefusal":
                a = node.args[0]
                sites[func, a.value if isinstance(a, ast.Constant) else ast.unparse(a)] += 1
            elif name in ("print", "self.out"):
                sites[func, name] += 1
            elif name.split(".")[0] in ("logging", "logger", "warnings", "traceback") or \
                    name.startswith(("sys.stdout", "sys.stderr")):
                others.append((func, name))
        if isinstance(node, ast.Raise) and node.exc is not None and \
                not ast.unparse(node.exc).startswith("LoopRefusal("):
            others.append((func, ast.unparse(node.exc).split("(")[0]))
        for child in ast.iter_child_nodes(node):
            walk(child, func)

    walk(ast.parse(source), None)
    return sites, others


class TestEverySite(unittest.TestCase):
    def test_7_every_site_is_listed(self):
        sites, others = message_sites(SOURCE)
        self.assertEqual(dict(sites), {**COVERED, **NO_VERSION_VALUE})
        self.assertFalse(set(COVERED) & set(NO_VERSION_VALUE))
        named = collections.Counter(name for _, name in others if name in RAISED_BY_NAME)
        self.assertEqual(dict(named), RAISED_BY_NAME)
        # The three of a practice retrain are caught in _watcher_retrain, which says them once.
        self.assertEqual(sorted(x for x in others if x[1] not in RAISED_BY_NAME), sorted(
            [("load_checkpoint", "ValueError")] * CAUGHT_VALUE_ERRORS
            + [(name, "ValueError") for name in ("_watcher_retrain", "_retrain_request", "_adopt_live_model",
                                                 "_adopt_live_model")]      # s943a: a model its record does not name
            + [("fold_wal", "OSError")]       # s929a: caught in run_steps, said once by its self.out
            + [("_regime_clone", "ValueError"), ("_regime_back", "ValueError")]     # s936a: the same road
            + [("_unreadable_refused", "self._record_refused"), ("_approval_preamble", "self._record_refused")]
            + [(name, "self._record_refused") for name in ("_context_of", "_cycle_read", "_regime_close", "_regime_close")]   # s949a
            + RECORD_REFUSED))

    def test_7_a_new_site_is_noticed(self):
        for extra in ('raise LoopRefusal("NEW_CODE", x)', 'raise LoopRefusal("SNAPSHOT_CHANGED", x)',
                      "print(x)", "logger.info(x)", "sys.stderr.write(x)", "raise ValueError(x)"):
            with self.subTest(extra):
                self.assertNotEqual(message_sites(SOURCE), message_sites(
                    SOURCE + f"\n\ndef _freeze(x):\n    {extra}\n"))

    def test_both_ways_out_go_through_the_last_check(self):
        tree = ast.parse(SOURCE)
        prints = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and ast.unparse(n.func) == "print"]
        self.assertEqual([ast.unparse(n.args[0].func) for n in prints], ["shown_text"])
        outs = [ast.unparse(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and ast.unparse(n.targets[0]) == "self.out"]
        self.assertEqual(outs, ["lambda text: out(shown_text(ws, text))"])


class TestMutants(Base):
    """Point 8: each weakening turns the named check red."""

    def red(self, check, *changes):
        W = load_loop(*changes)
        with self.assertRaises(AssertionError):
            check(W)

    def test_8_label_taken_back_at_a_refusal(self):
        self.red(self.unreleased, ("f\"resolved version {fr.path if shown == name else shown}\"",
                                   "f\"resolved version {fr.path}\""))
        self.red(self.unreleased, ("snapshot_changed_text(self.ws, fr, ctx[\"dataset\"]))",
                                   "f\"{fr.version_id} != {ctx['dataset']}\")"))

    def test_8_item27_the_last_check_taken_away(self):
        printed_whole = ("print(shown_text(ws, f\"[LOOP] REFUSED {e.code}: {e.detail}\"), flush=True)",
                         "print(f\"[LOOP] REFUSED {e.code}: {e.detail}\", flush=True)")
        check = TestOtherMessages()
        self.addCleanup(check.doCleanups)
        self.red(check.record_refused, printed_whole)
        self.red(check.request_lines, printed_whole)
        self.red(check.request_lines, ("self.out = lambda text: out(shown_text(ws, text))",
                                       "self.out = out"))

    def test_8_name_shown_when_the_state_is_unknown(self):
        old = "release_status(sha256, root=os.path.dirname(ws.watch_pointer)).released is True"
        new = "release_status(sha256, root=os.path.dirname(ws.watch_pointer)).state != 'not_released'"
        W = load_loop((old, new))
        self.unreleased(W)                       # a staged version with a good record is still hidden
        s = self.stream(W, outside=True)
        s.release()
        s.line(s.cand["sha256"], phase="done")
        text, _e = outside_refusal(W, s)
        with self.assertRaises(AssertionError):
            self.hidden((text,), s.secrets(s.cand))

    def test_8_the_twelve_characters_alone_are_caught(self):
        s = self.stream()
        short = s.cand["sha256"][:12]
        self.assertNotIn(s.cand["sha256"], short)
        with self.assertRaises(AssertionError):
            self.hidden((f"text {short}",), s.secrets(s.cand))
        WL.note_block(s.ws, s.cand)
        self.assertEqual(WL.shown_text(s.ws, f"text {short}"), f"text {WL.NAME_WITHHELD}")


if __name__ == "__main__":
    unittest.main()
