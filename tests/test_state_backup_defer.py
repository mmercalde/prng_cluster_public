"""Run with python3 tests/test_state_backup_defer.py SCRIPT [--baseline INSTALLED_COPY]."""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

REPO = Path(__file__).resolve().parents[1]
STAMP = "2026-01-01T00:00:00Z"
OPTIONS = None
FAKE_COMMAND = """#!/usr/bin/python3
import fcntl, os, shutil, sys
from pathlib import Path

name = Path(sys.argv[0]).name
args = sys.argv[1:]
home = Path(os.environ["HOME"])
main = home / "distributed_prng_analysis"
with (home / "calls").open("a") as log:
    print(name, *args[:3], file=log)
if name == "ssh":
    sys.exit(99)
if name == "cluster_notify.sh":
    if (home / "fail-notice").exists():
        sys.exit(1)
    with (home / "notices").open("a") as log:
        print(args[0], file=log)
elif name == "rsync":
    if (home / "race").exists():
        with (main / "predictions/stage_release.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            (main / "daily3_candidate.json").write_text("new stage after collection")
    shutil.copytree(args[-2], args[-1])
elif args[:2] == ["-C", str(main)]:
    first_stage = home / "first-stage"
    if first_stage.exists():
        path = main / first_stage.read_text()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fictional first-stage artifact")
    if (home / "race").exists():
        with (main / "predictions/stage_release.lock").open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                (home / "blocked-during-collect").touch()
            else:
                (main / "daily3_candidate.json").write_text("new stage during collection")
    (home / "collected").touch()
    for entry in sorted(main.rglob("*")):
        if entry.is_file():
            sys.stdout.buffer.write(str(entry.relative_to(main)).encode() + b"\\0")
elif args[0] == "init":
    Path(args[-1]).mkdir(exist_ok=True)
elif args[2] == "init":
    (Path(args[1]) / ".git").mkdir()
elif args[2] == "diff":
    sys.exit(1)
elif args[2] == "push":
    shutil.copytree(args[1], home / "dry/bare.git", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".git"))
"""


def files(root):
    return {str(p.relative_to(root)): p.read_bytes()
            for p in root.rglob("*") if p.is_file() and p.name != "status"}


class BackupTests(unittest.TestCase):
    def setUp(self):
        if OPTIONS is None:
            self.skipTest("the backup script is not in this repository; run this file with SCRIPT --baseline INSTALLED_COPY")
        tmp = tempfile.TemporaryDirectory(prefix="backup-defer-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.main = self.root / "distributed_prng_analysis"
        self.main.mkdir()
        self.pred = self.main / "predictions"
        self.lock = self.pred / "stage_release.lock"
        self.current = self.main / "daily3_current.json"
        self.candidate = self.main / "daily3_candidate.json"
        self.known = self.pred / "outcome_known.jsonl"
        self.dry = self.root / "dry"
        self.status = self.dry / "status"
        self.calls = self.root / "calls"
        self.notices = self.root / "notices"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name in ("ssh", "rsync", "git", "cluster_notify.sh"):
            command = self.bin / name
            command.write_text(FAKE_COMMAND)
            command.chmod(0o700)
        (self.main / "daily3_fixture.json").write_text("fictional backup bytes")
        (self.main / "logs").mkdir()
        (self.main / "logs" / "fixture.log").write_text("fictional log")
        for name in ("pool_contract.py", "utils/dataset_release.py", "utils/staged_label.py",
                     "scripts/stage_release.py", "miner/__init__.py",
                     "miner/dataset_authority.py", "miner/range_miner_coordinator.py",
                     "miner/range_miner_worker.py", "miner/range_miner_protocol.py"):
            target = self.main / name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(REPO / name, target)

    def run_backup(self, script=None, *extra, edit=None):
        # The installed script has three fixed mount roots. Redirect them in both test copies.
        source = (script or OPTIONS.script).read_text()
        source = source.replace('"/mnt/scratch/', f'"{self.root}/fake-mount/')
        source = source.replace('"/usr/local/bin/cluster_notify.sh"', '"cluster_notify.sh"')
        local = self.root / "backup.sh"
        local.write_text(edit(source) if edit else source)
        env = {"HOME": str(self.root), "PATH": f"{self.bin}:/usr/bin:/bin",
               "TFM_SB_NOTIFY_TEST": "1", "CUDA_VISIBLE_DEVICES": "",
               "TZ": "UTC", "LC_ALL": "C"}
        result = subprocess.run(
            ["bash", str(local), "--dry-run", "--dry-run-dir", str(self.dry), *extra],
            env=env, capture_output=True, text=True, timeout=12)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def version(self, count):
        rows = [{"date": f"2026-01-0{i}", "session": "midday", "draw": i}
                for i in range(1, count + 1)]
        raw = json.dumps(rows).encode()
        digest = hashlib.sha256(raw).hexdigest()
        version = f"daily3-2026010{count}T000000000000Z-{digest[:12]}"
        name = version + ".json"
        (self.main / name).write_bytes(raw)
        return json.dumps(dict(
            manifest_schema_version=1, version_id=version, filename=name, sha256=digest,
            size_bytes=len(raw), record_count=count, first_draw={"date": "2026-01-01", "session": "midday"},
            last_draw={"date": f"2026-01-0{count}", "session": "midday"},
            published_utc=f"2026-01-0{count}T00:00:00Z", dataset_lineage_id="practice-fixture-L001",
            predecessor_sha256=None if count == 1 else json.loads(self.current.read_text())["sha256"],
        ))

    def stream(self):
        self.pred.mkdir(exist_ok=True)
        self.lock.touch()
        self.current.write_text(self.version(1))

    def assert_deferred(self, reason, *extra, edit=None, after_collection=False):
        calls = self.calls.read_bytes() if self.calls.exists() else None
        line = self.run_backup(None, *extra, edit=edit)
        self.assertIn("copy1=deferred copy2=deferred", line)
        self.assertIn("note=" + reason, line)
        self.assertNotIn("daily3", line)
        new_calls = self.calls.read_bytes() if self.calls.exists() else None
        if new_calls != calls:
            allowed = (b"cluster_notify.sh ",)
            if after_collection:
                allowed += (f"git -C {self.main} ".encode(),)
            self.assertTrue(all(row.startswith(allowed)
                                for row in (new_calls or b"")[len(calls or b""):].splitlines()))

    def test_pending_preserves_all_copies_and_release_resumes(self):
        self.stream()
        self.assertIn("copy1=ok copy2=ok", self.run_backup())
        old = self.dry / "copy1/2000-01-01T000000Z.partial"
        old.mkdir()
        (old / "marker").write_bytes(b"must not clean on defer")
        saved = files(self.dry)
        self.candidate.write_text(self.version(2))
        self.assert_deferred("draw-pending")
        self.assertEqual(files(self.dry), saved)
        self.current.write_bytes(self.candidate.read_bytes())
        release = self.pred / "release_record.jsonl"
        release.write_text(json.dumps(dict(schema="tfm.e2e.release_record.v1", phase="released",
                                          sha256=json.loads(self.current.read_text())["sha256"])) + "\n")
        # A dated dry-run destination only accepts one snapshot per second.
        for snapshot in (self.dry / "copy1").iterdir():
            if snapshot != old:
                snapshot.rename(snapshot.with_name("2000-01-01T000001Z"))
        self.assertIn("copy1=ok(pruned 1) copy2=ok", self.run_backup())

    def test_interrupted_stage(self):
        self.stream()
        self.known.write_text(json.dumps(dict(schema="tfm.e2e.outcome_known_intent.v1",
                              run_id="fake", source="practice:fixture", t_req=STAMP)) + "\n")
        self.known.write_text(self.known.read_text() + json.dumps(dict(schema="tfm.e2e.outcome_known.v1",
                              date="2026-01-02", session="midday", known_utc=STAMP)) + "\n")
        self.version(2)
        self.assert_deferred("stage-incomplete")

    def test_cannot_tell(self):
        self.stream()
        self.candidate.write_text("private made-up broken pointer")
        self.assert_deferred("status-unavailable")
        self.candidate.unlink()
        self.candidate.symlink_to("missing")
        self.assert_deferred("status-unavailable")
        self.candidate.unlink()
        self.known.write_text('{"partial":')
        self.assert_deferred("status-unavailable")
        self.known.unlink()
        self.lock.unlink()
        self.candidate.touch()
        self.assert_deferred("stage-lock-missing")
        self.assertFalse(self.lock.exists())
        self.candidate.unlink()
        self.lock.touch()
        (self.pred / "release_record.jsonl").mkdir()
        self.assert_deferred("status-unavailable")
        (self.pred / "release_record.jsonl").rmdir()
        (self.main / "scripts/stage_release.py").write_text("import os; os._exit(0)")
        self.assert_deferred("status-unavailable")

    def test_busy_and_silent_status_during_shutdown(self):
        self.stream()
        start = time.monotonic()
        with self.lock.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assert_deferred("stage-lock-busy", "--trigger", "shutdown")
        (self.main / "scripts/stage_release.py").write_text("import time; time.sleep(60)")
        self.assert_deferred("status-unavailable", "--trigger", "shutdown")
        self.assertLess(time.monotonic() - start, 12)

    def test_stage_lock_held_through_collection_and_released_before_send(self):
        self.stream()
        (self.root / "race").touch()
        self.assertIn("copy1=ok copy2=ok", self.run_backup())
        self.assertTrue((self.root / "blocked-during-collect").exists())
        self.assertEqual(self.candidate.read_text(), "new stage after collection")
        self.assertFalse(any(self.dry.rglob("daily3_candidate.json")))

    def at_hour(self, hour):
        now = (datetime(2030, 1, 1, tzinfo=timezone.utc) + timedelta(hours=hour)).isoformat()
        return lambda source: source.replace(
            "NOW = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)",
            f"NOW = datetime.datetime.fromisoformat({now!r})")

    def notice_count(self):
        return len(self.notices.read_text().splitlines()) if self.notices.exists() else 0

    def test_notice_after_six_hours_then_every_twenty_four(self):
        self.stream()
        self.run_backup(edit=self.at_hour(0))
        self.candidate.write_text(self.version(2))
        for hour, count in ((12, 0), (17, 0), (18, 1), (20, 1), (41, 1), (42, 2), (65, 2), (66, 3), (90, 4)):
            with self.subTest(hour=hour):
                self.assert_deferred("draw-pending", edit=self.at_hour(hour))
                self.assertEqual(self.notice_count(), count)
        for line in self.notices.read_text().splitlines():
            self.assertIn("deferred", line)
            self.assertNotRegex(line, r"daily3|FAILED")
        self.assertEqual([line.split("at least ")[1].split(" (")[0] for line in self.notices.read_text().splitlines()],
                         ["6 hours", "30 hours", "54 hours", "78 hours"])

    def test_a_backup_that_failed_ends_the_wait_and_one_that_never_answered_does_not(self):
        self.stream()
        self.candidate.write_text(self.version(2))
        self.assert_deferred("draw-pending", edit=self.at_hour(0))
        self.assert_deferred("draw-pending", edit=self.at_hour(6))
        self.assertEqual(self.notice_count(), 1)
        for copies, notices in (("copy1=fail(ssh rc=1) copy2=ok", 1), ("copy1=ok copy2=skipped(no conf file)", 1),
                                ("copy1=fail(script rc=124) copy2=fail(script rc=124)", 2),
                                ("copy1=skipped(locked) copy2=skipped(locked)", 2)):
            with self.subTest(copies=copies):
                saved = self.status.read_bytes()
                with self.status.open("ab") as status:
                    status.write(f"2030-01-01T07:00:00Z trigger=timer size=1B {copies} skipped_files=0 caf\u00e9\n".encode())
                self.assert_deferred("draw-pending", edit=self.at_hour(30))  # 24 h after the notice, 0 h after an end
                self.assertEqual(self.notice_count(), notices)
                self.status.write_bytes(saved)
                self.notices.write_text(self.notices.read_text().splitlines()[0] + "\n")

    def test_every_line_the_project_writes_is_read(self):
        self.stream()
        sha = json.loads(self.current.read_text())["sha256"]
        torn = '{"partial":#TORN-TAIL-CLOSED\n'
        rows = [dict(schema="tfm.e2e.outcome_known_intent.v1", run_id="fake", source="practice:fixture", t_req=STAMP),
                dict(schema="tfm.e2e.outcome_known.v1", date="2026-01-01", session="midday", known_utc=STAMP),
                dict(schema="tfm.e2e.outcome_known_intent_done.v1", resolves=["fake"])]
        self.known.write_text(torn + "".join(json.dumps(row) + "\n" for row in rows))
        record = dict(schema="tfm.e2e.release_record.v1", sha256=sha)
        release = self.pred / "release_record.jsonl"
        lines = [dict(record, kind="bootstrap"), dict(record, kind="withdrawn"), dict(record, phase="releasing"),
                 dict(record, phase="released")]
        release.write_text(torn + "".join(json.dumps(line) + "\n" for line in lines))
        self.assertIn("copy1=ok copy2=ok", self.run_backup())
        for path, bad in ((release, dict(record, phase="unknown")), (release, dict(record, kind="unknown")),
                          (self.known, dict(schema="unknown"))):
            with self.subTest(bad=bad):
                saved = path.read_text()
                path.write_text(saved + json.dumps(bad) + "\n")
                self.assert_deferred("status-unavailable")
                path.write_text(saved)

    def test_failed_notice_is_retried_and_successful_backup_resets_wait(self):
        self.stream()
        self.candidate.write_text(self.version(2))
        self.assert_deferred("draw-pending", edit=self.at_hour(0))
        failure = self.root / "fail-notice"
        failure.touch()
        self.assert_deferred("draw-pending", edit=self.at_hour(6))
        self.assertEqual(self.notice_count(), 0)
        failure.unlink()
        self.assert_deferred("draw-pending", edit=self.at_hour(7))
        self.assertEqual(self.notice_count(), 1)
        self.current.write_bytes(self.candidate.read_bytes())
        self.assertIn(" resumed", self.run_backup(edit=self.at_hour(8)))
        self.assertNotIn(" resumed", self.run_backup(edit=self.at_hour(9)))
        self.candidate.write_text(self.version(3))
        self.assert_deferred("draw-pending", edit=self.at_hour(20))
        self.assertEqual(self.notice_count(), 1)
        self.assert_deferred("draw-pending", edit=self.at_hour(26))
        self.assertEqual(self.notice_count(), 2)

    def test_pointer_only_dry_run_matches_installed(self):
        pointer = self.version(1)
        shutil.rmtree(self.main)
        self.main.mkdir()
        self.current.write_text(pointer)
        self.assertEqual(list(self.main.iterdir()), [self.current])
        self.assert_dry_run_matches_installed()
        self.assertEqual(files(self.main), {self.current.name: pointer.encode()})

    def test_fetched_traces_do_not_hold_or_enter_copies(self):
        self.stream()
        raw = self.main / "data/dataset_staging/private-page.raw"
        raw.parent.mkdir(parents=True)
        raw.write_text("fictional fetched page")
        self.known.write_text(json.dumps(dict(schema="tfm.e2e.outcome_known.v1",
                              date="2026-01-02", session="midday", known_utc=STAMP)) + "\n")
        self.lock.unlink()
        for hour, locked in enumerate((False, True)):
            with self.subTest(locked=locked):
                if locked:
                    self.lock.touch()
                self.assertIn("copy1=ok copy2=ok", self.run_backup(edit=self.at_hour(hour)))
                for root in (self.dry / "copy1", self.dry / "bare.git"):
                    payload = repr(files(root))
                    self.assertNotRegex(payload, "fictional fetched page|private-page|outcome_known|known_utc")
                    self.assertIn("ignored directory, 1 files", payload)

    def test_lock_must_be_regular_and_not_a_symlink(self):
        self.stream()
        self.lock.unlink()
        target = self.root / "other-lock"
        target.touch()
        self.lock.symlink_to(target)
        self.assert_deferred("status-unavailable")
        self.lock.unlink()
        self.lock.mkdir()
        self.assert_deferred("status-unavailable")

    def test_missing_lock_with_dangling_candidate(self):
        self.candidate.symlink_to("missing")
        self.assert_deferred("stage-lock-missing")

    def test_missing_lock_with_unreadable_candidate_at_either_check(self):
        for late in (False, True):
            with self.subTest(late=late):
                def edit(source):
                    anchor = "stage_fd = None"
                    injected = f"""
original_lstat = os.lstat
def fixture_lstat(path, *args, **kwargs):
    if path == {str(self.candidate)!r} and (
            not {late!r} or os.path.exists({str(self.root / "collected")!r})):
        raise PermissionError("fictional lookup failure")
    return original_lstat(path, *args, **kwargs)
os.lstat = fixture_lstat

"""
                    self.assertEqual(source.count(anchor), 1)
                    return source.replace(anchor, injected + anchor)
                self.assert_deferred("status-unavailable", edit=edit, after_collection=late)

    def test_shutdown_timeout_matches_installed(self):
        shim = self.bin / "timeout"
        shim.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$HOME/timeouts"\nexec /usr/bin/timeout "$@"\n')
        shim.chmod(0o700)
        self.run_backup(OPTIONS.baseline, "--trigger", "shutdown")
        calls = self.root / "timeouts"
        expected = calls.read_text()
        calls.unlink()
        shutil.rmtree(self.dry)
        self.run_backup(None, "--trigger", "shutdown")
        self.assertEqual(calls.read_text(), expected)

    def test_same_second_uses_dated_stage(self):
        dated = self.dry / "cache/stages/2030-01-01T000000Z"
        dated.mkdir(parents=True)

        def edit(source):
            source = self.at_hour(0)(source)
            anchor = "def link_or_copy"
            return source.replace(anchor, 'assert STAGE == os.path.join(STAGES, TS)\n\n' + anchor)

        self.assertIn("copy1=ok copy2=ok", self.run_backup(edit=edit))

    def test_first_stage_during_collection_discards_only_new_copy(self):
        ledger = self.root / "miner_staging/miner_ledger.db"
        ledger.parent.mkdir()
        with sqlite3.connect(ledger) as db:
            db.execute("CREATE TABLE fixture (value TEXT)")
            db.execute("INSERT INTO fixture VALUES ('fictional ledger')")
        db.close()
        for with_pointer in (True, False):
            for name in (str(self.lock.relative_to(self.main)), self.candidate.name):
                with self.subTest(with_pointer=with_pointer, name=name):
                    if with_pointer:
                        self.current.write_text(self.version(1))
                    old = self.dry / "cache/stages/2000-01-01T000000Z"
                    old.mkdir(parents=True)
                    (old / "marker").write_bytes(b"previous stage")
                    (self.dry / "cache/ledger_stamp").write_text("previous ledger stamp")
                    prior = files(self.dry)
                    (self.root / "first-stage").write_text(name)
                    try:
                        line = self.run_backup()
                        self.assertTrue((self.main / name).is_file(), "collection did not run")
                        self.assertIn("copy1=deferred copy2=deferred", line)
                        self.assertIn("note=stage-started-during-collection", line)
                        calls = self.calls.read_text().splitlines()
                        self.assertTrue(calls)
                        self.assertTrue(all(call.startswith(f"git -C {self.main} ")
                                            for call in calls), calls)
                        self.assertEqual(files(self.dry), prior)
                        self.assertEqual(list(old.parent.iterdir()), [old])
                    finally:
                        shutil.rmtree(self.dry)
                        self.calls.unlink(missing_ok=True)
                        (self.main / name).unlink(missing_ok=True)
                        self.current.unlink(missing_ok=True)
                        shutil.rmtree(self.main / "data", ignore_errors=True)

    def test_unconfigured_dry_run_matches_installed(self):
        self.assert_dry_run_matches_installed()
        self.assertFalse(self.pred.exists())

    def assert_dry_run_matches_installed(self):
        self.assertIsNotNone(OPTIONS.baseline)
        old_line = self.run_backup(OPTIONS.baseline)
        old_files = files(self.dry)
        shutil.rmtree(self.dry)
        new_line = self.run_backup()
        def normalize(line):
            return re.sub(r" secs=\d+\([^)]*\)", " secs=<timings>", line[20:])

        def snapshot(tree):
            return {re.sub(r"\d{4}-\d\d-\d\dT\d{6}Z", "STAMP", k): v
                    for k, v in tree.items()}

        self.assertEqual(normalize(new_line), normalize(old_line))
        self.assertIn("copy1=ok copy2=ok", new_line)
        self.assertEqual(snapshot(files(self.dry)), snapshot(old_files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("script", type=Path)
    parser.add_argument("--baseline", type=Path, default=REPO / "inputs_launcher/pkg/tfm_state_backup.sh")
    OPTIONS, remaining = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *remaining])
