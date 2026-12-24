"""``release_status`` of utils/dataset_release.py (M1 item 17, row B140).

It says whether a digest is released from the current pointer and the release
record alone. Every file is made up, inside the temporary folder of the test.
The sandbox of tests/test_dataset_release.py fails a test that reaches outside it.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_dataset_release as F

DR = F.DR
SCHEMA = F._RECORD_SCHEMA

_OPENED: list[str] | None = None


def _open_probe(event: str, args: tuple) -> None:
    if _OPENED is not None and event == "open" and not isinstance(args[0], int):
        _OPENED.append(os.path.realpath(os.fsdecode(args[0])))


sys.addaudithook(_open_probe)


def status(sha, root):
    """The answer, and the files that were opened for it."""
    global _OPENED
    _OPENED = []
    try:
        answer = F._sealed(DR.release_status, sha, root=root)
        return answer, _OPENED
    finally:
        _OPENED = None


class TestReleaseStatus(unittest.TestCase):
    def setUp(self):
        box = F._sandbox()
        self.td = Path(box.__enter__())
        self.addCleanup(box.__exit__, None, None, None)
        self.n = 0

    def stream(self) -> dict:
        """A released version, and a staged one that the candidate pointer names."""
        self.n += 1
        fx = F._setup_stream(self.td / f"s{self.n}")
        path, vid, sha, data = F._write_version_file(fx["root"], F._STAMP_B, F._ROWS_B)
        F._write_pointer(
            fx["root"] / "daily3_candidate.json",
            F._make_pointer_dict(vid, sha, data, F._ROWS_B, predecessor_sha256=fx["sha"]),
        )
        return dict(fx, cand_sha=sha, cand_vid=vid, cand_path=path, cand_data=data)

    def line(self, fx, sha, **fields):
        F._append_release_line(fx["record_path"], {"schema": SCHEMA, "sha256": sha, **fields})

    def check(self, fx, sha, state, reason):
        answer, opened = status(sha, fx["root"])
        self.assertEqual((answer.state, answer.reason, answer.released), (state, reason, state == "released"))
        allowed = {os.path.realpath(fx["ptr_path"]), os.path.realpath(fx["record_path"])}
        self.assertLessEqual(set(opened), allowed)
        for text in (repr(answer), str(answer), answer.reason):
            for secret in (sha, sha[:12], fx["sha"][:12], fx["cand_sha"][:12], "daily3", F._STAMP_A, F._STAMP_B):
                self.assertNotIn(secret, text)
        return opened

    def test_pointer_target_is_released_and_only_two_files_are_opened(self):
        fx = self.stream()
        opened = self.check(fx, fx["sha"], "released", "CURRENT_POINTER")
        self.assertEqual(set(opened), {os.path.realpath(fx["ptr_path"])})  # there is no record yet
        self.line(fx, "b" * 64, phase="released")
        opened = self.check(fx, fx["sha"], "released", "CURRENT_POINTER")
        self.assertEqual(set(opened), {os.path.realpath(fx["ptr_path"]), os.path.realpath(fx["record_path"])})

    def test_no_version_file_is_needed_or_opened(self):
        fx = self.stream()
        self.line(fx, fx["cand_sha"], phase="releasing")
        for path in (fx["vpath"], fx["cand_path"], fx["root"] / "daily3_candidate.json"):
            path.unlink()
        self.check(fx, fx["sha"], "released", "CURRENT_POINTER")
        self.check(fx, fx["cand_sha"], "not_released", "NOT_RELEASED")

    def test_releasing_alone_grants_nothing(self):
        fx = self.stream()
        self.check(fx, fx["cand_sha"], "not_released", "NOT_RELEASED")
        self.line(fx, fx["cand_sha"], phase="releasing")
        self.check(fx, fx["cand_sha"], "not_released", "NOT_RELEASED")
        self.line(fx, fx["cand_sha"], phase="released")
        self.check(fx, fx["cand_sha"], "released", "RELEASE_RECORD")

    def test_bootstrap_line_releases_and_stops_nothing(self):
        fx = self.stream()
        self.line(fx, "b" * 64, phase="released")
        self.line(fx, "c" * 64, kind="bootstrap", record_count=3)
        for sha in ("b" * 64, "c" * 64):
            self.check(fx, sha, "released", "RELEASE_RECORD")
        self.check(fx, fx["sha"], "released", "CURRENT_POINTER")
        self.check(fx, fx["cand_sha"], "not_released", "NOT_RELEASED")

    def test_a_repaired_bootstrap_line_answers_like_the_plain_one(self):
        """The copy of the repair step (scripts/stage_release.py), as current and as an older version."""
        repaired = {"phase": "released", "recovered": True, "released_utc": "2040-01-04T12:00:00.000000Z"}
        for extra in ({}, repaired):
            with self.subTest(repaired=bool(extra)):
                fx = self.stream()
                for sha in (fx["sha"], "c" * 64, "c" * 64):
                    self.line(fx, sha, kind="bootstrap", record_count=3, **extra)
                self.check(fx, fx["sha"], "released", "CURRENT_POINTER")
                self.check(fx, "c" * 64, "released", "RELEASE_RECORD")
                self.check(fx, fx["cand_sha"], "not_released", "NOT_RELEASED")
                for path, sha in ((fx["vpath"], fx["sha"]), (fx["cand_path"], fx["cand_sha"])):
                    admitted = F.check_released(path, F.GRADER, root=fx["root"]).admitted_as
                    self.assertEqual(admitted == "released", status(sha, fx["root"])[0].released)
                self.line(fx, "c" * 64, kind="withdrawn")
                self.check(fx, "c" * 64, "not_released", "WITHDRAWN")

    def test_root_lines_by_placement_and_phase(self):
        for phase, placement, state, reason in (
            ("completed", "beside", "released", "RELEASE_RECORD"),
            ("intent", "beside", "not_released", "PENDING_ROOT"),
            ("completed", "main", "not_released", "PENDING_ROOT"),
            ("intent", "main", "not_released", "PENDING_ROOT"),
        ):
            with self.subTest(phase=phase, placement=placement):
                fx = self.stream()
                self.line(fx, fx["cand_sha"], kind="pending_root")
                self.check(fx, fx["cand_sha"], "not_released", "PENDING_ROOT")
                self.line(fx, fx["cand_sha"], kind="root", phase=phase, placement=placement)
                self.check(fx, fx["cand_sha"], state, reason)
                F._write_pointer(
                    fx["ptr_path"], F._make_pointer_dict(fx["cand_vid"], fx["cand_sha"], fx["cand_data"], F._ROWS_B)
                )
                self.check(fx, fx["cand_sha"], "released", "CURRENT_POINTER")

    def test_root_main_without_a_pending_line_is_not_released(self):
        fx = self.stream()
        self.line(fx, fx["cand_sha"], kind="root", phase="completed", placement="main")
        self.check(fx, fx["cand_sha"], "not_released", "NOT_RELEASED")

    def test_withdrawn_wins_in_either_order(self):
        for order in (("withdrawn", "released"), ("released", "withdrawn")):
            with self.subTest(order=order):
                fx = self.stream()
                for word in order:
                    self.line(fx, fx["cand_sha"], **({"kind": word} if word == "withdrawn" else {"phase": word}))
                self.line(fx, fx["cand_sha"], kind="bootstrap")
                self.line(fx, fx["cand_sha"], kind="root", phase="completed", placement="beside")
                self.check(fx, fx["cand_sha"], "not_released", "WITHDRAWN")
        self.line(fx, fx["sha"], kind="withdrawn")
        self.check(fx, fx["sha"], "not_released", "WITHDRAWN")  # also when the pointer names it

    def test_open_tail_and_closed_torn_line_are_skipped(self):
        fx = self.stream()
        self.line(fx, "b" * 64, phase="released")
        with open(fx["record_path"], "ab") as f:
            f.write(b'{"schema":"tfm.e2e.rel#TORN-TAIL-CLOSED\n{"schema":"' + SCHEMA.encode() + b'","kind":"wi')
        self.check(fx, "b" * 64, "released", "RELEASE_RECORD")
        self.check(fx, fx["cand_sha"], "not_released", "NOT_RELEASED")

    def test_damaged_record_is_unknown_for_every_digest(self):
        head = '{"schema":"%s","sha256":"SHA",' % SCHEMA
        damaged = {
            "bad JSON": head + '"phase":',
            "blank line": "",
            "not an object": "[1]",
            "no schema": '{"sha256":"SHA","phase":"released"}',
            "bad digest": '{"schema":"%s","sha256":"abc","phase":"released"}' % SCHEMA,
            "unknown phase": head + '"phase":"done"}',
            "unknown kind": head + '"kind":"done"}',
            "no phase and no kind": head + '"note":1}',
            "bootstrap releasing": head + '"kind":"bootstrap","phase":"releasing"}',
            "bootstrap unknown phase": head + '"kind":"bootstrap","phase":"done"}',
            "pending root with phase": head + '"kind":"pending_root","phase":"released"}',
            "withdrawn with phase": head + '"kind":"withdrawn","phase":"released"}',
            "root without placement": head + '"kind":"root","phase":"completed"}',
            "root without phase": head + '"kind":"root","placement":"beside"}',
            "name twice": head + '"phase":"released","phase":"released"}',
            "look-alike beside the name": head + '"kind":"bootstrap","Kind":"withdrawn"}',
            "look-alike alone": head + '"phase":"released","Kind":"withdrawn"}',
        }
        for label, text in damaged.items():
            with self.subTest(label):
                fx = self.stream()
                fx["record_path"].parent.mkdir(parents=True)
                fx["record_path"].write_text(text.replace("SHA", fx["cand_sha"]) + "\n", encoding="ascii")
                self.check(fx, fx["cand_sha"], "unknown", "RELEASE_RECORD_UNREADABLE")
                self.check(fx, fx["sha"], "unknown", "RELEASE_RECORD_UNREADABLE")
        with self.subTest("a folder in its place"):
            fx = self.stream()
            fx["record_path"].mkdir(parents=True)
            self.check(fx, fx["sha"], "unknown", "RELEASE_RECORD_UNREADABLE")

    def test_missing_or_damaged_pointer_is_unknown(self):
        for label, raw in (("missing", None), ("not JSON", b"{"), ("field missing", b"{}"), ("deep", b"[" * 100000)):
            with self.subTest(label):
                fx = self.stream()
                self.line(fx, fx["cand_sha"], phase="released")
                fx["ptr_path"].unlink() if raw is None else fx["ptr_path"].write_bytes(raw)
                self.check(fx, fx["cand_sha"], "unknown", "POINTER_UNREADABLE")
        answer, opened = status("a" * 64, self.td / "no_such_folder")
        self.assertEqual((answer.state, answer.reason), ("unknown", "POINTER_UNREADABLE"))

    def test_bad_arguments_are_unknown_and_open_nothing(self):
        fx = self.stream()

        class Text(str):
            pass

        for sha in (None, 5, "", "a" * 63, "A" * 64, "a" * 64 + "\n", fx["cand_vid"], b"a" * 64, Text(fx["sha"])):
            with self.subTest(sha=repr(sha)[:20]):
                answer, opened = status(sha, fx["root"])
                self.assertEqual((answer.state, answer.reason, opened), ("unknown", "BAD_ARGUMENT", []))
        for root in (None, 5, "", "a\x00b", b"x"):
            with self.subTest(root=repr(root)):
                answer, opened = status(fx["sha"], root)
                self.assertEqual((answer.state, answer.reason, opened), ("unknown", "BAD_ARGUMENT", []))
        class Odd(os.PathLike):
            def __init__(self, error):
                self.error = error

            def __fspath__(self):
                raise self.error("made up")

        for error in (RuntimeError, MemoryError, OSError, KeyError):
            with self.subTest(error=error.__name__):
                answer, opened = status(fx["sha"], Odd(error))
                self.assertEqual((answer.state, answer.reason, opened), ("unknown", "BAD_ARGUMENT", []))
        with self.assertRaises(TypeError):
            DR.release_status(fx["sha"])  # the root is never guessed

    def test_no_error_while_reading_gets_out(self):
        fx = self.stream()
        for name, reason in (
            ("read_pointer_identity", "POINTER_UNREADABLE"),
            ("_read_release_record", "RELEASE_RECORD_UNREADABLE"),
        ):
            for error in (MemoryError, RecursionError, OSError):
                with self.subTest(name=name, error=error.__name__), mock.patch.object(DR, name, side_effect=error):
                    self.check(fx, fx["sha"], "unknown", reason)


if __name__ == "__main__":
    unittest.main()
