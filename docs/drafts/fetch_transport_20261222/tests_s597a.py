#!/usr/bin/env python3
"""s597a: tests for the findings on the two small edits of s591a. CPU only, no network, no real files.

S597A_FT_ROOT: a tree with the transport package. S597A_NOTICE_ROOT: a tree with the notice package.
Both default to the repository root. A half whose module is absent is skipped.
"""
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_ROOT = next((p for p in Path(__file__).resolve().parents if (p / "utils").is_dir()), Path.cwd())
FT = Path(os.environ.get("S597A_FT_ROOT") or _ROOT)
NOTICE = Path(os.environ.get("S597A_NOTICE_ROOT") or _ROOT)
_RUNNER = FT / "tests/test_scraper_fetch_transport_mutants.py"
_TRANSPORT = FT / "utils/scraper_fetch_transport.py"


def _module(name, src, path):
    m = types.ModuleType(name)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src, str(path), "exec"), m.__dict__)
    return m


@unittest.skipUnless(_RUNNER.is_file(), "transport package not in the tree")
class PartA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = _module("_s597a_runner", _RUNNER.read_text(encoding="utf-8"), _RUNNER)

    def test_only_row_55_is_declared_and_has_a_reason(self):
        self.assertEqual(list(self.R._DECLARED_EQUIVALENTS), [55])
        name, reason = self.R._DECLARED_EQUIVALENTS[55]
        self.assertEqual(name, self.R.MUTANTS[54][0])
        self.assertTrue(reason.strip())

    def test_a1_row_55_is_equivalent_on_this_python(self):
        """Passes on Python 3.10.12. Fails on 3.11.17, where urlunsplit keeps an empty authority."""
        src = _TRANSPORT.read_text(encoding="utf-8")
        _n, _k, old, new = self.R.MUTANTS[54]
        self.assertEqual(src.count(old), 1)
        a = _module("_s597a_with", src, _TRANSPORT)
        b = _module("_s597a_without", src.replace(old, new), _TRANSPORT)
        for p in ("//", "///", "////", "////a", "/////a/b", "//a/b", "///a"):
            self.assertFalse(a._is_valid_path(p), p)
            self.assertEqual(b._is_valid_path(p), a._is_valid_path(p), p)


@unittest.skipUnless((NOTICE / "utils/owner_notice.py").is_file(), "notice package not in the tree")
class PartB(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(NOTICE))
        self.addCleanup(sys.path.remove, str(NOTICE))
        from utils import owner_notice as ON
        self.ON = ON
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.p = Path(td.name).resolve() / ON.OWNER_NOTICES_NAME
        for day in ("01", "02"):
            ON.append_owner_notice(self.p, ON.build_notice(
                "RELEASE_NOT_READY", written_by="release", arm_id="a", state="PENDING",
                candidate_version_id="daily3-20261222T010203000000Z-abcdef012345",
                target={"date": "2020-01-" + day, "session": "midday"}))

    def fixed_failure(self, patch):
        before = self.p.read_bytes()
        with patch, self.assertRaises(self.ON.NoticeWriteError) as c:
            self.ON.read_owner_notices(self.p)
        e = c.exception
        self.assertEqual((e.code, e.__cause__, e.__context__), ("NOTICE_WRITE_FAILED", None, None))
        self.assertEqual(self.p.read_bytes(), before)

    @unittest.expectedFailure
    def test_b1_resource_error_while_copying_a_good_line(self):
        self.fixed_failure(mock.patch.object(self.ON, "_clone_json_value", side_effect=MemoryError()))

    @unittest.expectedFailure
    def test_b1_resource_error_while_reading_the_file(self):
        class F:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self, *_a):
                raise MemoryError()
        self.fixed_failure(mock.patch.object(self.ON, "open", lambda *a, **k: F(), create=True))

    def test_keep_resource_error_in_the_depth_check_of_a_parsed_line(self):
        self.fixed_failure(mock.patch.object(self.ON, "_exceeds_json_depth", side_effect=RecursionError()))


if __name__ == "__main__":
    unittest.main()
