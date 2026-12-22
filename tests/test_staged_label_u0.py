"""Unit tests for utils/staged_label.py (U0-label, REV9 section 5.8.1)."""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_staged_label():
    try:
        from utils import staged_label as mod
        return mod
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        path = _REPO_ROOT / "utils" / "staged_label.py"
        spec = importlib.util.spec_from_file_location("staged_label_u0", str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["staged_label_u0"] = mod
        spec.loader.exec_module(mod)
        return mod


_MOD = _load_staged_label()
StagedLabelError = _MOD.StagedLabelError
label_matches = _MOD.label_matches
name_for_output = _MOD.name_for_output
staged_label = _MOD.staged_label

_STAMP = "20400103T123456789012Z"
_HEX_A = "abcdef012345"
_HEX_B = "fedcba987654"
_VERSION_ID_A = f"daily3-{_STAMP}-{_HEX_A}"
_FILENAME_A = f"{_VERSION_ID_A}.json"
_VERSION_ID_B = f"daily3-{_STAMP}-{_HEX_B}"
_FILENAME_B = f"{_VERSION_ID_B}.json"
_EXPECTED_LABEL = f"staged-{_STAMP}"
_LABEL_RE = re.compile(r"staged-[0-9]{8}T[0-9]{12}Z", re.ASCII)

_MARKER = "ZZMARKZZ"
_THREE_DIGIT = "427"


class TestStagedLabelU0(unittest.TestCase):
    """Proofs for U0-label using synthetic names only."""

    def test_version_id_and_filename_produce_same_timestamp_label(self):
        label_from_id = staged_label(_VERSION_ID_A)
        label_from_file = staged_label(_FILENAME_A)
        self.assertEqual(label_from_id, _EXPECTED_LABEL)
        self.assertEqual(label_from_file, _EXPECTED_LABEL)
        self.assertIsNotNone(_LABEL_RE.fullmatch(label_from_id))

    def test_names_differing_only_in_hex_share_label_without_hex(self):
        label_a = staged_label(_VERSION_ID_A)
        label_b = staged_label(_VERSION_ID_B)
        file_label_a = staged_label(_FILENAME_A)
        file_label_b = staged_label(_FILENAME_B)
        self.assertEqual(label_a, label_b)
        self.assertEqual(file_label_a, file_label_b)
        self.assertEqual(label_a, _EXPECTED_LABEL)
        for hex_part in (_HEX_A, _HEX_B):
            self.assertNotIn(hex_part, label_a)
            self.assertNotIn(hex_part, label_b)

    def test_name_for_output_true_returns_name_unchanged(self):
        self.assertEqual(name_for_output(_VERSION_ID_A, True), _VERSION_ID_A)
        self.assertEqual(name_for_output(_FILENAME_A, True), _FILENAME_A)

    def test_name_for_output_false_returns_label(self):
        self.assertEqual(name_for_output(_VERSION_ID_A, False), _EXPECTED_LABEL)
        self.assertEqual(name_for_output(_FILENAME_A, False), _EXPECTED_LABEL)

    def test_name_for_output_none_returns_label(self):
        self.assertEqual(name_for_output(_VERSION_ID_A, None), _EXPECTED_LABEL)
        self.assertEqual(name_for_output(_FILENAME_A, None), _EXPECTED_LABEL)

    def test_name_for_output_non_literal_true_returns_label(self):
        for flag in ("yes", "true", "True", 1, 0, 1.0, [True], {"released": True}):
            with self.subTest(flag=flag):
                self.assertEqual(name_for_output(_VERSION_ID_A, flag), _EXPECTED_LABEL)
                self.assertEqual(name_for_output(_FILENAME_A, flag), _EXPECTED_LABEL)

    def test_label_matches_true_and_false(self):
        self.assertTrue(label_matches(_EXPECTED_LABEL, _VERSION_ID_A))
        self.assertTrue(label_matches(_EXPECTED_LABEL, _FILENAME_A))
        self.assertTrue(label_matches(staged_label(_VERSION_ID_B), _VERSION_ID_A))

        other_stamp = "20400103T123456789013Z"
        other_label = f"staged-{other_stamp}"
        false_labels = [
            other_label,
            f"staged-{_STAMP}-{_HEX_A}",
            _VERSION_ID_A,
            _FILENAME_A,
            f"{_EXPECTED_LABEL}.json",
            f"{_EXPECTED_LABEL}\n",
            f" {_EXPECTED_LABEL}",
            f"{_EXPECTED_LABEL} ",
            "staged-20400103T123456789012",
            "STAGED-20400103T123456789012Z",
            "",
            None,
            123,
            _EXPECTED_LABEL.encode("ascii"),
        ]
        for bad_label in false_labels:
            with self.subTest(bad_label=bad_label):
                self.assertFalse(label_matches(bad_label, _VERSION_ID_A))
                self.assertFalse(label_matches(bad_label, _FILENAME_A))

    def test_bad_inputs_raise_staged_label_error_without_leaking_input(self):
        bad_inputs = [
            # Wrong types (including marker and three-digit string)
            None,
            int(_THREE_DIGIT),
            42.7,
            True,
            False,
            f"{_MARKER}-{_THREE_DIGIT}".encode("utf-8"),
            _VERSION_ID_A.encode("ascii"),
            bytearray(f"{_MARKER}-{_THREE_DIGIT}", "utf-8"),
            Path(_FILENAME_A),
            Path(f"{_MARKER}/{_THREE_DIGIT}/{_FILENAME_A}"),
            [f"{_MARKER}-{_THREE_DIGIT}"],
            {_MARKER: _THREE_DIGIT},
            # Empty / whitespace
            "",
            " ",
            "\n",
            # Folders / paths
            f"staging/{_FILENAME_A}",
            f"/tmp/{_FILENAME_A}",
            f"./{_VERSION_ID_A}",
            f"{_MARKER}/{_THREE_DIGIT}/{_FILENAME_A}",
            f"staging\\{_FILENAME_A}",
            # Marker + bare three-digit string shapes
            _MARKER,
            _THREE_DIGIT,
            f"{_MARKER}-{_THREE_DIGIT}",
            f"daily3-{_MARKER}-{_THREE_DIGIT}",
            f"daily3-{_STAMP}-{_MARKER}{_THREE_DIGIT}",
            f"{_VERSION_ID_A}.{_MARKER}.{_THREE_DIGIT}.json",
            # Unicode digits (timestamp and hex)
            f"daily3-\u06620400103T123456789012Z-{_HEX_A}",
            f"daily3-20400103T\uff1123456789012Z-{_HEX_A}",
            f"daily3-20400103T123456789012Z-\u0660123456789ab",
            f"daily3-20400103T123456789012Z-0123456789a\u0966",
            f"daily3-20400103T123456789012Z-0123456789a\u00b2",
            # Wrong shape / lengths / casing / trailing newline
            f"daily3-2040010T123456789012Z-{_HEX_A}",
            f"daily3-204001031T123456789012Z-{_HEX_A}",
            f"daily3-20400103T12345678901Z-{_HEX_A}",
            f"daily3-20400103T1234567890123Z-{_HEX_A}",
            f"daily3-20400103t123456789012Z-{_HEX_A}",
            f"daily3-20400103T123456789012z-{_HEX_A}",
            f"daily3-{_STAMP}-ABCDEF012345",
            f"daily3-{_STAMP}-abcdef01234",
            f"daily3-{_STAMP}-abcdef0123456",
            f"daily3-{_STAMP}-abcdef01234g",
            f"staged-{_STAMP}",
            f"daily4-{_STAMP}-{_HEX_A}",
            f"{_VERSION_ID_A}.txt",
            f"{_VERSION_ID_A}.JSON",
            f"{_FILENAME_A}.bak",
            f"{_VERSION_ID_A}\n",
            f"{_FILENAME_A}\n",
            f" {_VERSION_ID_A}",
            f"{_FILENAME_A} ",
            "a" * 64,
        ]
        for bad in bad_inputs:
            calls = (
                ("staged_label", lambda x=bad: staged_label(x)),
                ("name_for_output(True)", lambda x=bad: name_for_output(x, True)),
                ("name_for_output(False)", lambda x=bad: name_for_output(x, False)),
                ("name_for_output(None)", lambda x=bad: name_for_output(x, None)),
                ("label_matches", lambda x=bad: label_matches(_EXPECTED_LABEL, x)),
            )
            for label_call, fn in calls:
                with self.subTest(call=label_call, bad=bad):
                    with self.assertRaises(StagedLabelError) as ctx:
                        fn()
                    exc = ctx.exception
                    msg = str(exc)
                    rep = repr(exc)
                    self.assertEqual(msg, "NOT_A_VERSION_NAME")
                    self.assertNotIn(_MARKER, msg)
                    self.assertNotIn(_MARKER, rep)
                    self.assertNotIn(_THREE_DIGIT, msg)
                    self.assertNotIn(_THREE_DIGIT, rep)
                    if isinstance(bad, str) and bad:
                        self.assertNotIn(bad, msg)
                        self.assertNotIn(bad, rep)

    def test_module_uses_stdlib_only_and_three_line_docstring(self):
        source_path = _REPO_ROOT / "utils" / "staged_label.py"
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        docstring = ast.get_docstring(tree, clean=False)
        self.assertIsNotNone(docstring)
        lines = docstring.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("REV9 section 5.8.1", docstring)
        self.assertIn("2026-12-11 09:17", docstring)

        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported, {"__future__", "re"})


if __name__ == "__main__":
    unittest.main()
