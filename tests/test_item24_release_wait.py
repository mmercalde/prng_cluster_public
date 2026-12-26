"""Item 24 release gates on synthetic practice streams."""
import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

import test_stage_release_k3 as k3

SR = k3.SR()
PC = k3.PC()
START = "2000-01-14T12:00:00.000000Z"
ARM = "step6_k20"


class ReleaseWait(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix="item24-")
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.root = self.work / "stream"
        self.prior, _ = k3.publish(self.root, k3.V1, k3.T["v1"])
        self.paths = SR.stream_paths(self.root)
        self.vault = self.work / "vault.json"
        self.vault.write_text(json.dumps(k3.V2[-1:]))
        self.delay = self.work / "delay.json"
        self.delay.write_text(json.dumps({"schema": SR.SCHEMA_DELAY, "release_delay_seconds": 0}))
        self.policy = self.work / "policy.json"
        self.settings()
        self.receipt = self.root / "release_publication.json"

    def settings(self, **overrides):
        policy = dict(schema="tfm.e2e.release_wait.v1", enabled=True,
                      notice_after_seconds=86400, release_after_seconds=172800)
        policy.update(overrides)
        self.policy.write_text(json.dumps(policy))

    def run_mode(self, mode, age=0, *, enabled=True, arm=ARM):
        args = k3.base_args(self.root) + ["--delay-config", str(self.delay)]
        if enabled:
            args += ["--release-wait-config", str(self.policy)]
        if arm is not None:
            args += ["--primary-arm", arm]
        if mode:
            args.append("--" + mode)
        if mode == "stage":
            args += ["--source", f"vault:{self.vault}"]
        now = PC.parse_utc(START) + timedelta(seconds=age)
        with mock.patch.object(PC, "utc_now_z", return_value=SR._stamp(now)[1]):
            return k3.run_sr(args)

    def call(self, mode, age=0, expected=0, **kwargs):
        code, out, err = self.run_mode(mode, age, **kwargs)
        self.assertEqual(code, expected, (out, err))
        return out + err

    def lines(self, name):
        path = self.paths[name]
        return [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []

    def stage(self):
        self.call("stage")
        self.assertTrue(self.receipt.is_file())
        return SR.read_pointer(self.paths["candidate"], k3.STREAM)

    def grade(self, state, key=k3.TARGET, arm=ARM, version=None, **extra):
        version = version or SR.read_pointer(self.paths["candidate"], k3.STREAM)
        self.paths["grades"].parent.mkdir(exist_ok=True)
        PC.append_records(self.paths["grades"], [
            dict(schema=PC.SCHEMA_GRADE, arm_id=arm, target=dict(zip(("date", "session"), key)),
                 grading_version_id=version.version_id, grading_dataset_sha256=version.sha256,
                 state=state, **extra)])

    def assert_wait_notice(self, count=1):
        self.assertEqual(sum(n["code"] == "RELEASE_WAITING" for n in self.lines("notices")), count)

    def assert_timeout(self, key=k3.TARGET):
        lines = self.lines("release")
        self.assertEqual([x["phase"] for x in lines], ["releasing", "released"])
        self.assertEqual(lines[0]["run_id"], lines[1]["run_id"])
        for x in lines:
            self.assertIn(dict(arm_id=ARM, date=key[0], session=key[1],
                               state="WAIT_TIMEOUT", reason="wait_timeout"), x["not_counted"])
            self.assertEqual(x["wait_policy_sha256"], PC.sha256_bytes(self.policy.read_bytes()))
        self.assertEqual(self.paths["current"].read_bytes(), self.paths["candidate"].read_bytes())

    def thresholds(self, state):
        self.stage()
        if state:
            self.grade(state)
        self.call("release", 86399, 3)
        self.assert_wait_notice(0)
        with mock.patch.object(SR, "monotonic", return_value=0):
            self.call("release", 86400, 3)
        self.assert_wait_notice()
        self.call("release", 172799, 3)
        self.assertFalse(self.paths["release"].exists())
        self.call("release", 172800)
        self.assert_timeout()
        self.assert_wait_notice()

    def test_missing_thresholds(self):
        self.thresholds(None)

    def test_pending_thresholds(self):
        self.thresholds(PC.PENDING)

    def test_stale_thresholds(self):
        self.thresholds(PC.ERROR_STALE)

    def test_unproven_thresholds(self):
        self.thresholds(PC.ERROR_SEAL_UNPROVEN)

    def test_default_dry_run_and_overdue_restart(self):
        self.call("stage", enabled=False)
        self.assertFalse(self.receipt.exists())
        self.call("release", 180000, 3)
        self.assert_wait_notice(0)
        self.grade(PC.ABSTAINED)
        self.call("release", 180000)
        self.vault.write_text(json.dumps(k3.rows_of([k3.NEXT2])))
        self.call("stage", 180001)
        self.assertTrue(self.receipt.exists())
        before = k3.tree_sha(self.work)
        self.call("", 360000)
        self.assertEqual(k3.tree_sha(self.work), before)
        self.call("release", 180001 + 23 * 3600, 3)
        self.assert_wait_notice(0)
        self.call("release", 180001 + 49 * 3600)
        self.assert_wait_notice()
        self.assertEqual(self.lines("release")[-1]["not_counted"][0]["session"], k3.NEXT2[1])

    def test_receipt_recovery_after_pointer_install(self):
        replace = SR._replace_file

        def fail_receipt(path, data):
            if path == self.receipt and self.paths["candidate"].exists():
                raise OSError("injected receipt write failure")
            return replace(path, data)

        with mock.patch.object(SR, "_replace_file", side_effect=fail_receipt):
            self.call("stage", expected=2)
        self.call("release", 23 * 3600, 3)
        self.assertTrue(self.receipt.is_file())
        self.call("release", 48 * 3600)
        self.assert_timeout()

    def test_lost_pointer_and_publication_allow_restaging(self):
        self.stage()
        self.receipt.unlink()
        self.paths["candidate"].unlink()
        self.call("stage", 1)
        self.assertEqual(self.faults()[0]["reason_code"], "PUBLICATION_RECOVERED_FROM_INTAKE")
        self.call("release", 172800, 3)
        self.call("release", 172801)
        self.assert_timeout()

    def test_lost_pointer_restages_and_keeps_first_receipt(self):
        self.stage()
        self.paths["candidate"].unlink()
        self.assertIn("missing for a waiting draw", self.call("", 24 * 3600))
        self.call("release", 24 * 3600, 2)
        self.assertFalse(self.paths["candidate"].exists())
        self.assert_wait_notice()
        self.call("stage", 24 * 3600)
        self.call("release", 48 * 3600)
        self.assert_timeout()

    def test_verified_replacement_keeps_first_publication(self):
        self.stage()
        first = self.receipt.read_bytes()
        when = SR._stamp(PC.parse_utc(START) + timedelta(hours=30))[1]
        k3.publish(self.root, k3.V2, when, self.prior, pointer=SR.CANDIDATE_POINTER_NAME)
        self.call("release", 48 * 3600)
        self.assert_timeout()
        self.assertEqual(self.receipt.read_bytes(), first)
        self.assertEqual(self.lines("release")[0]["wait_observations"][0]["first_published_utc"], START)

    def test_declared_primary_arm_is_required_for_timeout(self):
        self.stage()
        self.call("release", 172800, 2, arm="secondary")
        self.assertFalse(self.paths["release"].exists())
        self.call("release", 172800)
        self.assert_timeout()

    def test_torn_end_line_is_reconciled_after_move(self):
        self.stage()
        append = SR._append_line

        def tear_end(path, record):
            if record.get("phase") == "released":
                with path.open("ab") as stream:
                    stream.write(b'{"at_utc":')
                raise OSError("injected torn release end")
            return append(path, record)

        with mock.patch.object(SR, "_append_line", side_effect=tear_end):
            self.call("release", 172800, 2)
        self.call("release", 172801)
        lines = SR._release_lines(self.paths["release"])
        self.assertEqual([x["phase"] for x in lines], ["releasing", "released"])
        self.assertTrue(lines[-1]["recovered"])
        self.assert_wait_notice()

    def test_mismatched_stamp_refused(self):
        self.stage()
        doc = json.loads(self.paths["candidate"].read_bytes())
        doc["published_utc"] = START.replace("12:00", "11:00")
        self.paths["candidate"].write_text(json.dumps(doc))
        self.call("release", 180000, 2)
        self.assertFalse(self.paths["release"].exists())

    def test_notice_failures_and_transaction_recovery(self):
        self.stage()
        replace = SR._replace_file
        append = SR._append_line
        with mock.patch.object(PC, "append_owner_notice", side_effect=OSError("notice append failed")):
            self.call("release", 86400, 2)
        self.call("release", 86400, 3)
        with mock.patch.object(PC, "read_owner_notice_keys", side_effect=OSError("dedup read failed")):
            self.call("release", 172800, 2)
        self.assertFalse(self.paths["release"].exists())

        def no_move(path, data):
            if path == self.paths["current"]:
                self.assert_wait_notice()
                self.assertEqual(self.lines("release")[-1]["phase"], "releasing")
                raise OSError("pointer move failed")
            return replace(path, data)

        with mock.patch.object(SR, "_replace_file", side_effect=no_move):
            self.call("release", 172800, 2)

        def no_end(path, obj):
            if obj.get("phase") == "released":
                raise OSError("release end write failed")
            return append(path, obj)

        with mock.patch.object(SR, "_append_line", side_effect=no_end):
            self.call("release", 172801, 2)
        self.call("release", 172802)
        self.assert_wait_notice()
        self.assert_timeout()

    def test_final_grade_after_notice_wins(self):
        self.stage()
        self.call("release", 86400, 3)
        self.grade(PC.GRADED_HIT, ledger_line=1, first_for_key=True)
        self.call("release", 30 * 3600)
        self.assert_wait_notice()
        self.assertNotIn("not_counted", self.lines("release")[-1])

    def test_late_grading_is_evidence_after_hold(self):
        with mock.patch.object(PC, "utc_now_z", return_value=k3.T["seal"]):
            k3.seal_now(self.root)
            k3.seal_now(self.root, arm="secondary")
        self.stage()
        replace = SR._replace_file
        late = []

        def grade_after_hold(path, data):
            if path == self.paths["current"]:
                late.append(k3.grade_due(self.root, pointer=SR.CANDIDATE_POINTER_NAME))
            return replace(path, data)

        with mock.patch.object(SR, "_replace_file", side_effect=grade_after_hold):
            self.call("release", 180000)
        self.assert_timeout()
        self.assertTrue(late)
        grades = self.lines("grades")
        primary_hits = [g for g in grades if g["arm_id"] == ARM and g["state"] == PC.GRADED_HIT]
        self.assertTrue(primary_hits)
        self.assertTrue(all(g["recorded_only"] for g in primary_hits))
        self.assertEqual({g["recorded_only_why"] for g in primary_hits}, {PC.HELD_WHY_EXISTING})
        self.assertFalse(PC.counted_view(primary_hits))
        self.assertIsNone(PC.governing_grade(primary_hits))
        k3.grade_due(self.root, arm="secondary")
        self.assertTrue(PC.counted_view([g for g in self.lines("grades") if g["arm_id"] == "secondary"]))

    def test_release_record_is_the_only_timeout_hold(self):
        self.stage()
        self.call("release", 180000)
        self.assert_timeout()
        self.assertIn((ARM, *k3.TARGET), PC.released_not_counted(self.paths["release"])[0])
        self.assertFalse(self.paths["release"].with_suffix(".timeouts.json").exists())

    def test_hard_guard_notices_never_release(self):
        self.stage()
        self.paths["known"].unlink()
        self.call("release", 86399, 2)
        self.assert_wait_notice(0)
        self.call("release", 86400, 2)
        self.call("release", 180000, 2)
        self.assert_wait_notice()
        self.assertFalse(self.paths["release"].exists())

    def test_unknown_and_torn_grades_hold(self):
        self.stage()
        self.grade("UNRECOGNIZED_STATE")
        self.call("release", 180000, 2)
        self.paths["grades"].write_bytes(b'{"state":')
        self.call("release", 180000, 2)
        self.assert_wait_notice()
        self.assertFalse(self.paths["release"].exists())

    def test_mixed_damage_final_and_timeout(self):
        self.call("release")  # Activate with an empty release queue.
        keys = k3.TARGET, k3.NEXT2, k3.dkey(k3.N_DAYS + 1, "midday")
        k3.publish(self.root, k3.V1 + k3.rows_of(keys), START, self.prior,
                   pointer=SR.CANDIDATE_POINTER_NAME)
        PC.append_outcome_known(self.paths["known"], keys, START,
                                source="practice:k3t", run_id="synthetic-intake")
        self.grade(PC.GRADED_HIT, keys[0], ledger_line=1, first_for_key=True)
        self.grade(PC.ERROR_SEAL_DAMAGED, keys[1])
        self.call("release", 180000)
        self.assert_timeout(keys[2])
        self.assertEqual({n["code"] for n in self.lines("notices")}, {"RELEASE_WAITING", "SEAL_DAMAGED"})
        self.assertNotIn((ARM, *keys[0]), PC.released_not_counted(self.paths["release"])[0])
        release = self.paths["release"]
        release.write_bytes(b"{bad\n" + release.read_bytes())
        current = SR.read_pointer(self.paths["current"], k3.STREAM)
        identity = {"version_id": current.version_id, "sha256": current.sha256,
                    "published_utc": current.published_utc}
        view = PC.grade_sealed_ledger(self.paths["ledger"], self.paths["grades"],
                                      identity, PC.load_rows(current.path), write=False,
                                      release_record=release)
        hits = [g for g in PC.counted_view(view["all"]) if g["state"] == PC.GRADED_HIT]
        self.assertEqual([PC.draw_key(g["target"]) for g in hits], [keys[0]])

    def test_clock_uses_latest_log_timestamp_and_settings(self):
        self.delay.write_text(json.dumps({"schema": SR.SCHEMA_DELAY, "release_delay_seconds": 172801}))
        self.call("stage", expected=2)
        self.delay.write_text(json.dumps({"schema": SR.SCHEMA_DELAY, "release_delay_seconds": 0}))
        self.stage()
        self.call("release", -1, 2)
        future = SR._stamp(PC.parse_utc(START) + timedelta(seconds=180001))[1]
        SR._append_line(self.paths["known"], PC.outcome_known_line(*k3.TARGET, known_utc=future))
        self.call("release", 180000, 2)
        self.assertFalse(self.paths["release"].exists())
        self.assertIn("RELEASE_CLOCK_FAULT", [n["code"] for n in self.lines("notices")])
        self.call("release", 180001)
        self.assert_timeout()


    def test_off_ignores_corrupt_publication(self):
        self.stage()
        self.receipt.write_text("{")
        self.grade(PC.ABSTAINED)
        with mock.patch.object(SR.RP, "read_publications", side_effect=AssertionError("off")):
            self.call("release", 180000, enabled=False)
            self.call("stage", 180001, enabled=False)

    def test_final_on_replacement_waits_and_counts(self):
        with mock.patch.object(PC, "utc_now_z", return_value=k3.T["seal"]):
            k3.seal_now(self.root)
        self.stage()
        k3.grade_due(self.root, pointer=SR.CANDIDATE_POINTER_NAME)
        self.replace_candidate(30 * 3600)
        self.call("release", 180000, 3)
        self.assert_wait_notice()
        self.assertFalse(self.paths["release"].exists())
        self.assertTrue(PC.counted_view(self.lines("grades")))

    def replace_candidate(self, age, *, rows=None, predecessor=None):
        when = SR._stamp(PC.parse_utc(START) + timedelta(seconds=age))[1]
        k3.publish(self.root, k3.V2 if rows is None else rows, when,
                   self.prior if predecessor is None else predecessor,
                   pointer=SR.CANDIDATE_POINTER_NAME)

    def test_bad_replacement_keeps_notice(self):
        self.stage()
        self.replace_candidate(3600, predecessor="0" * 64)
        self.call("release", 86400, 2)
        self.assert_wait_notice()

    def test_lost_pointer_after_replacement_refuses(self):
        self.stage()
        self.replace_candidate(3600)
        self.paths["candidate"].unlink()
        self.assertIn(self.paths["candidate"].name, self.call("release", 180000, 2))
        self.assertFalse(self.paths["candidate"].exists())

    def test_stage_retries_before_and_after_version_write(self):
        for before in (True, False):
            with self.subTest(before=before):
                write = SR._write_new_file

                def interrupt(path, data):
                    if not before:
                        write(path, data)
                    raise OSError("interrupted")

                with mock.patch.object(SR, "_write_new_file", side_effect=interrupt):
                    self.call("stage", expected=2)
                self.call("stage", 1)
                self.call("release", 172801)
                self.assert_timeout()
                if before:
                    self.doCleanups()
                    self.setUp()

    def test_torn_notice_and_releasing_line_are_repaired(self):
        self.stage()
        self.paths["notices"].parent.mkdir(exist_ok=True)
        self.paths["notices"].write_bytes(b'{bad\n{"notice_key":')
        self.paths["release"].write_bytes(b'{"phase":"releasing"')
        self.call("release", 180000)
        self.assertEqual([r["phase"] for r in SR._release_lines(self.paths["release"])],
                         ["releasing", "released"])
        self.assertEqual(len(PC.read_owner_notice_keys(self.paths["notices"])), 1)
        self.assertIn(PC.TORN_CLOSER, self.paths["notices"].read_bytes())

    def test_old_damage_does_not_prevent_timeout(self):
        self.stage()
        self.paths["ledger"].parent.mkdir(exist_ok=True)
        other = k3.dkey(k3.N_DAYS + 3, "midday")
        with mock.patch.object(PC, "utc_now_z", return_value=k3.T["seal"]):
            k3.seal_now(self.root)
        ledger = self.paths["ledger"]
        receipts = PC.receipts_path(ledger)
        with ledger.open("ab") as stream:
            stream.write(b"{bad\n{open")
        with receipts.open("ab") as stream:
            stream.write(b"{bad\n")
        with self.paths["known"].open("ab") as stream:
            stream.write(b"{bad\n")
        self.grade(PC.ERROR_MALFORMED, other, arm=None)
        self.call("release", 180000)
        self.assert_timeout()

    def test_lost_receipt_holds_until_real_damage_grade(self):
        with mock.patch.object(PC, "utc_now_z", return_value=k3.T["seal"]):
            k3.seal_now(self.root)
        self.stage()
        receipts = PC.receipts_path(self.paths["ledger"])
        receipts.write_bytes(b"{bad\n")
        self.call("release", 180000, 3)
        k3.grade_due(self.root, pointer=SR.CANDIDATE_POINTER_NAME)
        self.grade(PC.ERROR_MALFORMED, k3.NEXT2, arm=None)
        self.call("release", 180001)
        self.assertEqual(self.lines("release")[-1]["not_counted"][0]["state"],
                         PC.ERROR_SEAL_DAMAGED)

    def test_early_refusal_names_file_in_notice(self):
        self.stage()
        self.delay.unlink()
        self.call("release", 86400, 2)
        faults = [n for n in self.lines("notices") if n["code"] == "RELEASE_EVIDENCE_FAULT"]
        self.assertEqual(len(faults), 1)
        self.assertEqual(faults[0]["file_role"], "delay settings file")
        self.assertEqual(faults[0]["target"], dict(zip(("date", "session"), k3.TARGET)))

    def test_missing_explicit_policy_refuses(self):
        self.policy.unlink()
        self.assertIn(self.policy.name, self.call("stage", expected=2))
        self.assertFalse(self.paths["candidate"].exists())

    def test_old_decision_copy_is_ignored_by_grading_and_later_timeouts(self):
        with mock.patch.object(PC, "utc_now_z", return_value=k3.T["seal"]):
            k3.seal_now(self.root, arm="secondary")
        self.stage()
        self.call("release", 180000)
        self.paths["release"].with_suffix(".timeouts.json").write_bytes(b"{")
        k3.grade_due(self.root, arm="secondary")
        self.assertTrue(PC.counted_view(self.lines("grades")))
        self.vault.write_text(json.dumps(k3.rows_of([k3.NEXT2])))
        self.call("stage", 180001)
        self.call("release", 180001 + 172800)
        self.assertIn((ARM, *k3.NEXT2), PC.released_not_counted(self.paths["release"])[0])
        self.assertEqual(self.faults(), [])

    def test_clock_checks_receipts_release_and_decision_time(self):
        with mock.patch.object(PC, "utc_now_z", return_value=k3.T["seal"]):
            k3.seal_now(self.root)
        self.stage()
        receipts = PC.receipts_path(self.paths["ledger"])
        original = receipts.read_bytes()
        future = SR._stamp(PC.parse_utc(START) + timedelta(seconds=180001))[1]
        row = json.loads(original)
        row["durable_utc"] = future
        receipts.write_text(json.dumps(row) + "\n")
        self.assertIn("UTC is earlier", self.call("release", 180000, 2))
        receipts.write_bytes(original)
        release = self.paths["release"]
        SR._append_line(release, dict(schema=SR.SCHEMA_RELEASE, phase="released", at_utc=future))
        self.assertIn("UTC is earlier", self.call("release", 180000, 2))
        release.unlink()
        stamps = [SR._stamp(PC.parse_utc(START) + timedelta(seconds=age))[1]
                  for age in (180000, 180000, 172799)]
        args = k3.base_args(self.root) + [
            "--release", "--primary-arm", ARM, "--delay-config", str(self.delay),
            "--release-wait-config", str(self.policy),
        ]
        with (mock.patch.object(SR, "monotonic", side_effect=[0, 1]),
              mock.patch.object(PC, "utc_now_z", side_effect=stamps)):
            code, out, err = k3.run_sr(args)
        self.assertEqual(code, 3, (out, err))
        self.assertFalse(release.exists())

    def test_wrong_draw_replacement_keeps_notice_and_refuses(self):
        self.stage()
        rows = [dict(row) for row in k3.V2]
        rows[-1]["draw"] = (rows[-1]["draw"] + 1) % 1000
        self.replace_candidate(3600, rows=rows)
        self.call("release", 180000, 2)
        self.assert_wait_notice()

    def test_conflicting_grade_version_refuses(self):
        self.stage()
        version = SR.read_pointer(self.paths["candidate"], k3.STREAM)
        from dataclasses import replace
        self.grade(PC.GRADED_HIT, version=replace(version, sha256="0" * 64))
        self.call("release", 180000, 2)
        self.assert_wait_notice()

    def test_recovery_does_not_recreate_lost_notice_or_change_arm(self):
        self.stage()
        replace = SR._replace_file

        def stop_move(path, data):
            if path == self.paths["current"]:
                raise OSError("interrupted pointer move")
            return replace(path, data)

        with mock.patch.object(SR, "_replace_file", side_effect=stop_move):
            self.call("release", 180000, 2)
        self.call("release", 180001, 2, arm="secondary")
        self.paths["notices"].unlink()
        self.call("release", 180002, 2)
        self.assertFalse(self.paths["notices"].exists())
        self.assertEqual([row["phase"] for row in self.lines("release")], ["releasing"])

    def test_ordinary_delay_still_applies_to_replacement(self):
        self.stage()
        self.delay.write_text(json.dumps({"schema": SR.SCHEMA_DELAY, "release_delay_seconds": 7200}))
        self.replace_candidate(47 * 3600)
        self.call("release", 48 * 3600, 3)
        self.assert_wait_notice()
        self.call("release", 49 * 3600)
        self.assert_timeout()

    def test_notice_label_and_pointer_change_at_decision(self):
        self.stage()
        version = SR.read_pointer(self.paths["candidate"], k3.STREAM)
        notice = SR._wait_notice

        def change_pointer(*args, **kwargs):
            result = notice(*args, **kwargs)
            with self.paths["candidate"].open("ab") as stream:
                stream.write(b" ")
            return result

        current = self.paths["current"].read_bytes()
        with mock.patch.object(SR, "_wait_notice", side_effect=change_pointer):
            self.call("release", 180000, 2)
        self.assertEqual(self.paths["current"].read_bytes(), current)
        self.assertFalse(self.paths["release"].exists())
        record = next(n for n in self.lines("notices") if n["code"] == "RELEASE_WAITING")
        self.assertEqual(record["staged_label"], SR.staged_label(version.version_id))
        self.assertNotIn(version.version_id, json.dumps(record))

    def test_switch_off_then_on_leaves_waiting_candidate_inactive(self):
        self.stage()
        self.grade(PC.ABSTAINED)
        self.call("release", 1)
        self.vault.write_text(json.dumps(k3.rows_of([k3.NEXT2])))
        self.call("stage", 2, enabled=False)
        self.call("release", 180000, 3)
        self.assert_wait_notice(0)

    def test_two_clock_faults_name_distinct_draws(self):
        self.stage()
        self.call("release", -1, 2)
        self.grade(PC.ABSTAINED)
        self.call("release", 1)
        self.vault.write_text(json.dumps(k3.rows_of([k3.NEXT2])))
        self.call("stage", 2)
        self.call("release", 1, 2)
        faults = [n for n in self.lines("notices") if n["code"] == "RELEASE_CLOCK_FAULT"]
        self.assertEqual([PC.draw_key(n["target"]) for n in faults], [k3.TARGET, k3.NEXT2])


    def test_torn_ordinary_release_after_timeout(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                self.stage()
                self.call("release", 180000)
                self.vault.write_text(json.dumps(k3.rows_of([k3.NEXT2])))
                self.call("stage", 180001, enabled=enabled)
                self.grade(PC.ABSTAINED, key=k3.NEXT2)
                with self.paths["release"].open("ab") as stream:
                    stream.write(b'{"phase":"releasing"')
                self.call("release", 180002, enabled=enabled)
                self.assertEqual([r["phase"] for r in SR._release_lines(self.paths["release"])],
                                 ["releasing", "released", "releasing", "released"])
                self.doCleanups()
                self.setUp()

    def test_missing_ledger_with_receipt_holds_timeout(self):
        with mock.patch.object(PC, "utc_now_z", return_value=k3.T["seal"]):
            k3.seal_now(self.root)
        self.stage()
        self.paths["ledger"].unlink()
        self.call("release", 180000, 2)
        self.assert_wait_notice()
        self.assertFalse(self.paths["release"].exists())
        PC.receipts_path(self.paths["ledger"]).unlink()
        self.paths["ledger"].mkdir()
        self.call("release", 180001, 2)
        self.assertFalse(self.paths["release"].exists())

    def test_lost_receipt_damage_reason_survives_release(self):
        with mock.patch.object(PC, "utc_now_z", return_value=k3.T["seal"]):
            k3.seal_now(self.root)
        self.stage()
        receipts = PC.receipts_path(self.paths["ledger"])
        receipt_bytes = receipts.read_bytes()
        receipts.unlink()
        k3.grade_due(self.root, pointer=SR.CANDIDATE_POINTER_NAME)
        self.call("release", 180000)
        receipts.write_bytes(receipt_bytes)
        k3.grade_due(self.root)
        self.assertTrue(any(g.get("recorded_only_why") == "released as seal damaged, not counted"
                            for g in self.lines("grades")))


    def faults(self):
        return [n for n in self.lines("notices") if n["code"].endswith("_FAULT")]

    def test_cut_version_notice_has_only_safe_fields(self):
        candidate = self.stage()
        version = Path(candidate.path)
        version.write_bytes(version.read_bytes()[:-5])
        self.call("release", 5, 2)
        fault, = self.faults()
        self.assertEqual(fault["reason_code"], "CANDIDATE_VERSION_INVALID")
        self.assertEqual(fault["file_role"], "candidate version file")
        self.assertEqual(fault["target"], dict(zip(("date", "session"), k3.TARGET)))
        self.assertEqual(fault["staged_label"], SR.staged_label(candidate.version_id))
        self.assertEqual(set(fault), {
            "schema", "code", "stream_id", "dataset_lineage_id", "target", "notice_key",
            "noted_at_utc", "written_by", "reason_code", "file_role", "staged_label",
        })
        for secret in (candidate.version_id, candidate.sha256[:12], str(self.work)):
            self.assertNotIn(secret, json.dumps(fault))

    def test_distinct_faults_on_one_draw_are_each_told_once(self):
        self.stage()
        known = self.paths["known"].read_bytes()
        self.paths["known"].unlink()
        for age in (1, 2):
            self.call("release", age, 2)
        self.paths["known"].write_bytes(known)
        self.paths["grades"].mkdir()
        for age in (3, 4):
            self.call("release", age, 2)
        self.assertEqual([n["file_role"] for n in self.faults()], ["intake log", "grade file"])
        self.assertEqual(len({n["notice_key"] for n in self.faults()}), 2)

    def test_distinct_clock_sources_on_same_draw(self):
        self.stage()
        self.call("release", -1, 2)
        self.call("release", -1, 2)
        future = SR._stamp(PC.parse_utc(START) + timedelta(hours=80))[1]
        SR._append_line(self.paths["release"], dict(
            schema=SR.SCHEMA_RELEASE, phase="released", at_utc=future))
        self.call("release", 180000, 2)
        self.assertEqual([n["file_role"] for n in self.faults()],
                         ["candidate version file", "release record"])

    def test_rebuild_lost_publication_from_first_intake(self):
        self.stage()
        self.receipt.unlink()
        self.call("release", 172799, 3)
        self.assert_wait_notice()
        self.call("release", 172800)
        self.assert_timeout()
        self.assertEqual(len(self.faults()), 1)
        fault, = self.faults()
        self.assertEqual(fault["reason_code"], "PUBLICATION_RECOVERED_FROM_INTAKE")
        self.assertEqual(fault["file_role"], "publication record")

    def test_rebuild_damaged_publication_after_unmarked_replacement(self):
        self.stage()
        self.replace_candidate(3600)
        self.receipt.write_bytes(b"{")
        self.call("release", 172799, 3)
        self.call("release", 172800, 3)
        self.call("release", 172800 + 3600)
        self.assert_timeout()
        self.assertEqual(self.faults()[0]["reason_code"], "PUBLICATION_RECOVERED_FROM_INTAKE")

    def test_restart_clock_when_publication_and_intake_are_lost(self):
        self.stage()
        self.receipt.unlink()
        self.paths["known"].unlink()
        loss_seen = 180000
        self.call("release", loss_seen, 3)
        self.assert_wait_notice(0)
        self.call("release", loss_seen + 172799, 3)
        self.call("release", loss_seen + 172800)
        self.assert_timeout()
        self.assertEqual(self.faults()[0]["reason_code"], "PUBLICATION_CLOCK_RESTARTED")
        self.assertEqual({n["file_role"] for n in self.faults()}, {"publication record", "intake log"})

    def test_publication_damage_does_not_stop_graded_release_or_next_stage(self):
        self.stage()
        self.receipt.write_bytes(b"{")
        self.grade(PC.GRADED_HIT)
        self.call("release", 1)
        self.receipt.write_bytes(b"{")
        self.vault.write_text(json.dumps(k3.rows_of([k3.NEXT2])))
        self.call("stage", 2)

    def test_ordinary_pointer_line_end_loss_allows_grade_to_release(self):
        self.stage()
        path = self.paths["candidate"]
        path.write_bytes(path.read_bytes().rstrip(b"\n"))
        self.grade(PC.GRADED_HIT)
        self.call("release", 1)

    def test_damaged_settings_fall_back_to_ordinary_stage_and_release(self):
        self.policy.write_bytes(b"{")
        self.call("stage")
        self.assertFalse(self.receipt.exists())
        self.call("release", 172800, 3)
        self.grade(PC.GRADED_HIT)
        self.call("release", 172801)
        self.assert_wait_notice(0)
        self.assertEqual({n["file_role"] for n in self.faults()}, {"release-wait settings file"})

    def test_damaged_enabled_settings_skip_timeout_and_allow_grade(self):
        self.stage()
        self.policy.write_bytes(b"")
        self.call("release", 172800, 3)
        self.grade(PC.GRADED_HIT)
        self.call("release", 172801)
        self.assert_wait_notice(0)
        self.assertEqual({n["file_role"] for n in self.faults()}, {"release-wait settings file"})

    def test_disabled_pending_timeout_is_refused_and_told(self):
        self.stage()
        replace = SR._replace_file

        def stop_move(path, data):
            if path == self.paths["current"]:
                raise OSError("interrupted pointer move")
            return replace(path, data)

        with mock.patch.object(SR, "_replace_file", side_effect=stop_move):
            self.call("release", 180000, 2)
        self.settings(enabled=False)
        self.call("release", 180001, 2)
        self.assertEqual([row["phase"] for row in self.lines("release")], ["releasing"])
        self.assertEqual(self.faults()[-1]["reason_code"], "TIMEOUT_POLICY_DISABLED")

    def test_post_move_recovery_ignores_missing_delay(self):
        for mode, expected in (("release", 0), ("stage", 2)):
            with self.subTest(mode=mode):
                self.stage()
                append = SR._append_line

                def stop_end(path, record):
                    if record.get("phase") == "released":
                        raise OSError("interrupted end line")
                    return append(path, record)

                with mock.patch.object(SR, "_append_line", side_effect=stop_end):
                    self.call("release", 180000, 2)
                self.delay.unlink()
                self.call(mode, 180001, expected)
                self.assertTrue(self.lines("release")[-1]["recovered"])
                if mode == "release":
                    self.doCleanups()
                    self.setUp()

    def test_early_delay_fault_also_sends_waiting_notice(self):
        self.stage()
        self.delay.unlink()
        self.call("release", 86400, 2)
        self.assert_wait_notice()

    def test_lost_receipts_for_other_arm_do_not_block_timeout(self):
        with mock.patch.object(PC, "utc_now_z", return_value=k3.T["seal"]):
            k3.seal_now(self.root, arm="secondary")
        self.stage()
        PC.receipts_path(self.paths["ledger"]).unlink()
        self.call("release", 172800)
        self.assert_timeout()

    def test_seal_wait_does_not_consume_grade_file_fault(self):
        with mock.patch.object(PC, "utc_now_z", return_value=k3.T["seal"]):
            k3.seal_now(self.root)
        self.stage()
        PC.receipts_path(self.paths["ledger"]).unlink()
        self.call("release", 172800, 3)
        self.assert_wait_notice()
        self.assertEqual(self.faults(), [])
        self.paths["grades"].write_bytes(b"{")
        self.call("release", 180000, 2)
        fault, = self.faults()
        self.assertEqual(fault["file_role"], "grade file")


    def test_retry_reuses_same_already_written_version(self):
        install = SR._replace_file

        def stop_pointer(path, body):
            if path == self.paths["candidate"]:
                raise OSError("interrupted candidate pointer install")
            return install(path, body)

        with mock.patch.object(SR, "_replace_file", side_effect=stop_pointer):
            self.call("stage", expected=2)
        self.call("stage")  # Same wall-clock stamp, so main's no-clobber write cannot retry it.
        self.call("release", 172800)
        self.assert_timeout()

    def test_structurally_valid_publication_with_invalid_receipt_is_rebuilt(self):
        self.stage()
        record = json.loads(self.receipt.read_bytes())
        receipt, = record["receipts"].values()
        receipt["published_utc"] = START.replace("12:00", "11:00")
        self.receipt.write_text(json.dumps(record))
        self.call("release", 172799, 3)
        self.call("release", 172800)
        self.assert_timeout()
        self.assertEqual(self.faults()[0]["reason_code"], "PUBLICATION_RECOVERED_FROM_INTAKE")

    def test_stage_names_its_missing_delay_config(self):
        args = k3.base_args(self.root) + [
            "--stage", "--source", f"vault:{self.vault}", "--primary-arm", ARM,
            "--release-wait-config", str(self.policy),
        ]
        code, _, err = k3.run_sr(args)
        self.assertEqual(code, 2)
        self.assertIn("--stage with release wait enabled needs --delay-config", err)

    def test_unwritable_publication_record_role_does_not_stop_next_stage(self):
        self.stage()
        self.receipt.unlink()
        self.receipt.mkdir()
        self.grade(PC.GRADED_HIT)
        self.call("release", 1)
        self.vault.write_text(json.dumps(k3.rows_of([k3.NEXT2])))
        self.call("stage", 2)
        self.assertEqual({n["file_role"] for n in self.faults()}, {"publication record"})

    def test_tampered_waiting_notice_refuses_and_names_the_notice_log(self):
        self.stage()
        self.call("release", 86400, 3)
        waiting, = self.lines("notices")
        waiting["target"]["session"] = "evening"
        self.paths["notices"].write_text(json.dumps(waiting) + "\n")
        self.call("release", 172800, 2)
        self.assertFalse(self.paths["release"].exists())
        self.assertEqual(self.faults()[0]["file_role"], "owner notice log")

    def test_staging_reports_candidate_history_fault(self):
        self.stage()
        self.replace_candidate(3600, rows=k3.V2[1:])
        self.call("stage", 86400, 2)
        self.assertEqual(len(self.faults()), 1)
        fault, = self.faults()
        self.assertEqual(fault["reason_code"], "CANDIDATE_HISTORY_CHANGED")
        self.assertEqual(fault["file_role"], "candidate version file")

    def test_replacement_older_than_first_publication_is_refused(self):
        self.stage()
        self.replace_candidate(-1)
        self.call("release", 172800, 2)
        self.assertFalse(self.paths["release"].exists())
        self.assertEqual(self.faults()[0]["reason_code"], "FIRST_PUBLICATION_CONFLICT")

    def test_changed_pointer_bytes_after_move_needs_end_line_recovery(self):
        self.stage()
        replace = SR._replace_file

        def append_after_move(path, body):
            replace(path, body)
            if path == self.paths["current"]:
                with path.open("ab") as stream:
                    stream.write(b" ")

        with mock.patch.object(SR, "_replace_file", side_effect=append_after_move):
            self.call("release", 172800, 2)
        self.assertEqual([r["phase"] for r in self.lines("release")], ["releasing"])
        self.call("release", 172801)
        self.assertTrue(self.lines("release")[-1]["recovered"])


if __name__ == "__main__":
    unittest.main()
