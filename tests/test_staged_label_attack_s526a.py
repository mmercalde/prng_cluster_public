"""s526a attack reproducers for utils/staged_label.py (U0-label, REV9 section 5.8.1).

Every test passes on the unit as built (Gemini g909a, inputs sha256-checked by s526a).
A strict expected failure marks a GAP or NIT that the unit does not meet today. It
names the assertion it expects (`_expected_failure`): any other failure in its body is
reported as a failure, and an unexpected pass is red, so the marker must then be removed.
GAP-3, GAP-4 and the context case (Q1 of Beta R1) are ordinary tests that pin today's
behaviour exactly; each turns red when that behaviour changes (s539a).
All names are made up. No dataset, pointer, draw file or ledger is opened.

Root: the folder that holds utils/staged_label.py. Found by walking up from this file,
or set S526A_UNIT_ROOT. The module is loaded by file path, so numpy is not needed.
"""

from __future__ import annotations

import contextlib
import enum
import functools
import importlib.util
import io
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import tempfile
import traceback
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True


def _find_root() -> Path:
    env = os.environ.get("S526A_UNIT_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "utils" / "staged_label.py").is_file():
            return p
    raise RuntimeError("utils/staged_label.py not found; set S526A_UNIT_ROOT")


ROOT = _find_root()
_spec = importlib.util.spec_from_file_location("staged_label_s526a", str(ROOT / "utils" / "staged_label.py"))
m = importlib.util.module_from_spec(_spec)
sys.modules["staged_label_s526a"] = m
_spec.loader.exec_module(m)

STAMP = "20400103T123456789012Z"
HEX = "abcdef012345"
HEX2 = "fedcba987654"
VID = f"daily3-{STAMP}-{HEX}"
FN = VID + ".json"
LABEL = f"staged-{STAMP}"

# Inputs that carry the 12 hex characters but fail the grammar (realistic caller mistakes).
BAD_WITH_HEX = [
    f"/srv/made_up/{FN}",                 # a path in place of a name
    f"{FN}\n",                            # trailing newline (miner/dataset_authority accepts it, row B191)
    f"daily3-٢0400103T123456789012Z-{HEX}.json",  # non-ASCII digit (authority accepts it, B191)
    f"{FN}.bak",
    f"{FN}.tmp",
    f"daily3-{STAMP}-{HEX}0000",          # a longer digest prefix
    f"daily3-{STAMP}-{HEX}{HEX}{HEX}{HEX}{HEX}abcd",  # whole 64-hex digest in place of 12
]


def _expected_failure(exc_type, needle):
    """A strict expected failure that counts only exc_type whose text holds needle.

    Any other exception, or the right type with other text, is turned into a failure
    by a cleanup (cleanups run after the expected-failure part, so their failure is
    reported). An unexpected pass is red under unittest and pytest alike.
    """
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self):
            try:
                fn(self)
            except exc_type as e:
                if needle in str(e):
                    raise
                self.addCleanup(self.fail, f"not the expected failure {needle!r}: {type(e).__name__}")
                raise
            except Exception as e:
                self.addCleanup(self.fail, f"not the expected failure {needle!r}: {type(e).__name__}")
                raise
        return unittest.expectedFailure(wrapper)
    return deco


_UNIT_FILE = (ROOT / "utils" / "staged_label.py").resolve()


def _raise(fn, *a):
    try:
        fn(*a)
    except m.StagedLabelError as e:
        return e
    raise AssertionError("no StagedLabelError")


class AttackS526a(unittest.TestCase):

    # ---- 1. leaks through the exception -------------------------------------------------
    def test_exception_holds_no_input_in_args_chain_or_attributes(self):
        for bad in BAD_WITH_HEX:
            for fn, args in ((m.staged_label, (bad,)), (m.name_for_output, (bad, False)),
                             (m.name_for_output, (bad, True)), (m.label_matches, (LABEL, bad))):
                with self.subTest(fn=fn.__name__, bad=bad):
                    e = _raise(fn, *args)
                    self.assertEqual(e.args, ("NOT_A_VERSION_NAME",))
                    self.assertIsNone(e.__cause__)
                    self.assertIsNone(e.__context__)
                    self.assertFalse(hasattr(e, "__notes__"))
                    self.assertEqual(vars(e), {})
                    text = "".join(traceback.format_exception(type(e), e, e.__traceback__))
                    self.assertNotIn(HEX, text)

    def test_default_logging_exc_info_and_stack_info_hold_no_hex(self):
        buf = io.StringIO()
        lg = logging.getLogger("s526a.probe")
        h = logging.StreamHandler(buf)
        lg.addHandler(h)
        lg.propagate = False
        try:
            for bad in BAD_WITH_HEX:
                try:
                    m.name_for_output(bad, None)
                except m.StagedLabelError:
                    lg.error("label failed", exc_info=True, stack_info=True)
                    lg.exception("label failed again")
        finally:
            lg.removeHandler(h)
        self.assertIn("NOT_A_VERSION_NAME", buf.getvalue())
        self.assertNotIn(HEX, buf.getvalue())

    @_expected_failure(AssertionError, "GAP-1 locals traceback")
    def test_gap1_traceback_with_locals_holds_no_hex(self):
        # Demonstration for callers: the full traceback with locals also holds this
        # file's own _raise frame, so it shows what a locals-printing caller would print.
        e = _raise(m.name_for_output, BAD_WITH_HEX[0], False)
        text = "".join(traceback.TracebackException.from_exception(e, capture_locals=True).format())
        self.assertNotIn(HEX, text, "GAP-1 locals traceback")

    @_expected_failure(AssertionError, "GAP-1 unit frames")
    def test_gap1_exception_frames_keep_no_input(self):
        # GAP-1: the unit's own raising frames keep the input as long as the exception
        # lives. Only frames whose code is utils/staged_label.py are read (Beta R1 Q6).
        e = _raise(m.staged_label, BAD_WITH_HEX[0])
        tb, unit_frames, seen = e.__traceback__, 0, []
        while tb is not None:
            if Path(tb.tb_frame.f_code.co_filename).resolve() == _UNIT_FILE:
                unit_frames += 1
                seen.extend(repr(v) for v in tb.tb_frame.f_locals.values())
            tb = tb.tb_next
        self.assertEqual(unit_frames, 1)  # setup: not the expected failure if it breaks
        self.assertFalse(any(HEX in s for s in seen), "GAP-1 unit frames")

    def test_q1_error_raised_in_a_handler_keeps_the_old_error_as_context(self):
        """Stated limit (Beta R1 Q1; owner 2026-12-22 11:15, item 1): pins today's behaviour.

        Raised inside a handler of an error that holds the name, the new error keeps the
        old one as its __context__, so a formatted traceback or logging with exception
        information prints the name. A caller prints the fixed code only, without
        exception text. Goes into the callers' briefs and gate G-STAGED-NAME-HIDDEN.
        """
        bad = BAD_WITH_HEX[0]
        for fn, args in ((m.staged_label, (bad,)), (m.name_for_output, (bad, None)),
                         (m.label_matches, (LABEL, bad))):
            with self.subTest(fn=fn.__name__):
                old = ValueError(bad)
                try:
                    try:
                        raise old
                    except ValueError:
                        fn(*args)
                except m.StagedLabelError as e:
                    new = e
                else:
                    self.fail("no StagedLabelError")
                self.assertIs(new.__context__, old)
                self.assertIsNone(new.__cause__)
                self.assertFalse(new.__suppress_context__)
                self.assertEqual(new.args, ("NOT_A_VERSION_NAME",))
                self.assertIn(HEX, "".join(traceback.format_exception(type(new), new, new.__traceback__)))
                self.assertNotIn(HEX, new.args[0])   # the fixed code alone is clean

    def test_exception_class_is_valueerror(self):
        self.assertTrue(issubclass(m.StagedLabelError, ValueError))

    def test_no_output_and_no_logging_during_calls(self):
        out, err, logbuf = io.StringIO(), io.StringIO(), io.StringIO()
        root = logging.getLogger()
        h = logging.StreamHandler(logbuf)
        old = root.level
        root.addHandler(h)
        root.setLevel(logging.DEBUG)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                for n in (VID, FN):
                    m.staged_label(n)
                    m.name_for_output(n, False)
                    m.label_matches(LABEL, n)
                for bad in BAD_WITH_HEX:
                    with contextlib.suppress(m.StagedLabelError):
                        m.name_for_output(bad, None)
        finally:
            root.removeHandler(h)
            root.setLevel(old)
        self.assertEqual((out.getvalue(), err.getvalue(), logbuf.getvalue()), ("", "", ""))

    def test_module_keeps_no_state_from_inputs(self):
        m.name_for_output(VID, False)
        m.label_matches(LABEL, FN)
        for k, v in vars(m).items():
            self.assertNotIn(HEX, repr(v), k)
            self.assertFalse(hasattr(v, "cache_info"), k)

    # ---- 2. the released argument -------------------------------------------------------
    def test_released_non_literal_true_values_take_the_safe_side(self):
        class E(enum.Enum):
            T = True

        class IE(enum.IntEnum):
            T = 1

        flags = [mock.Mock(), mock.MagicMock(), mock.sentinel.released, E.T, IE.T,
                 "1", b"True", 1j, (True,)]
        try:
            import numpy as np
            flags += [np.bool_(True), np.array(True), np.int64(1)]
        except ImportError:
            pass
        for flag in flags:
            with self.subTest(flag=repr(flag)):
                self.assertEqual(m.name_for_output(VID, flag), LABEL)

    def test_released_true_from_json_shows_name(self):
        self.assertEqual(m.name_for_output(VID, json.loads("true")), VID)
        self.assertEqual(m.name_for_output(FN, json.loads('{"r": true}')["r"]), FN)

    # ---- str subclasses -----------------------------------------------------------------
    def test_str_subclass_label_is_plain_str_and_released_returns_same_object(self):
        class S(str):
            def __str__(self):
                return "STR-OVERRIDE"

            def __format__(self, spec):
                return "FMT-OVERRIDE"

        s = S(VID)
        lab = m.name_for_output(s, False)
        self.assertIs(type(lab), str)
        self.assertEqual(lab, LABEL)
        self.assertIs(m.name_for_output(s, True), s)   # NIT-2: returned unchanged, its own __format__ prints
        self.assertEqual(f"{m.name_for_output(s, True)}", "FMT-OVERRIDE")

    def test_label_matches_hands_eq_only_the_label(self):
        seen = []

        class Spy(str):
            def __eq__(self, other):
                seen.append(other)
                return str.__eq__(self, other)

            __hash__ = str.__hash__

        m.label_matches(Spy("x"), VID)
        self.assertTrue(seen)
        self.assertFalse(any(HEX in str(x) for x in seen))

    def test_non_str_label_never_matches_even_if_eq_says_yes(self):
        class Yes:
            def __eq__(self, other):
                return True

            __hash__ = object.__hash__

        for lab in (Yes(), mock.MagicMock(), LABEL.encode("ascii"), bytearray(LABEL, "ascii")):
            with self.subTest(lab=type(lab).__name__):
                self.assertFalse(m.label_matches(lab, VID))

    @_expected_failure(AssertionError, "NIT-1 always-equal")
    def test_nit1_always_equal_label_does_not_match(self):
        class Yes(str):
            def __eq__(self, other):
                return True

            __hash__ = str.__hash__

        self.assertFalse(m.label_matches(Yes("not-a-label"), VID), "NIT-1 always-equal")

    # ---- 3. grammar ----------------------------------------------------------------------
    def test_names_the_authority_regex_accepts_but_the_label_refuses(self):
        try:
            sys.path.insert(0, str(ROOT))
            from miner.dataset_authority import VERSION_FILENAME_RE as A
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"miner.dataset_authority not importable: {type(exc).__name__}")
        finally:
            with contextlib.suppress(ValueError):
                sys.path.remove(str(ROOT))
        for bad in (f"{FN}\n", f"daily3-٢0400103T123456789012Z-{HEX}.json"):
            with self.subTest(bad=bad):
                self.assertTrue(A.match(bad))          # row B191, ALREADY RECORDED
                _raise(m.staged_label, bad)            # the label refuses: no label for such a name

    def test_calendar_invalid_stamps_are_labelled(self):
        for st in ("20401303T123456789012Z", "20400103T123461000000Z", "20400103T240000000000Z",
                   "20400230T000000000000Z", "00000000T000000000000Z"):
            with self.subTest(st=st):
                self.assertEqual(m.staged_label(f"daily3-{st}-{HEX}.json"), f"staged-{st}")

    # ---- 4. the rule ---------------------------------------------------------------------
    def test_label_is_the_name_without_its_last_part_property(self):
        rnd = random.Random(526)
        for _ in range(500):
            st = "".join(rnd.choice("0123456789") for _ in range(8)) + "T" + \
                 "".join(rnd.choice("0123456789") for _ in range(12)) + "Z"
            hx = "".join(rnd.choice("0123456789abcdef") for _ in range(12))
            vid = f"daily3-{st}-{hx}"
            for n in (vid, vid + ".json"):
                lab = m.staged_label(n)
                self.assertEqual(lab, "staged-" + vid.rsplit("-", 1)[0][len("daily3-"):])
                self.assertEqual(lab, m.name_for_output(n, False))
                self.assertEqual(m.name_for_output(n, True), n)
                self.assertTrue(m.label_matches(lab, n))

    def test_gap2_same_stamp_names_share_a_label(self):
        # Rule 3 says the label is unique; uniqueness rests on the writer
        # (scripts/stage_release.py:336, pub_t strictly after the released version's).
        a, b = f"daily3-{STAMP}-{HEX}.json", f"daily3-{STAMP}-{HEX2}.json"
        self.assertEqual(m.staged_label(a), m.staged_label(b))
        self.assertTrue(m.label_matches(m.staged_label(a), b))

    # ---- 5. import behaviour -------------------------------------------------------------
    def test_gap3_isolated_file_loads_and_package_import_needs_numpy(self):
        """GAP-3, stated limit (RF:4306): pins today's outcome exactly.

        An isolated interpreter (-I -S: no user site, no site packages, no PYTHON*
        variables) with the repository root put in explicitly. The file alone loads; the
        package import fails with ModuleNotFoundError for numpy, raised at
        utils/survivor_loader.py through utils/__init__.py. Turns red when either changes.
        """
        py = shutil.which("python3", path="/usr/bin")
        if py is None:
            self.skipTest("no /usr/bin/python3 on this machine")
        root = str(ROOT)
        file_alone = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('sl_iso', {str(_UNIT_FILE)!r})\n"
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
            f"print(mod.staged_label({FN!r}))\n"
        )
        package = (
            "import json, sys, traceback\n"
            f"sys.path.insert(0, {root!r})\n"
            "try:\n"
            "    import utils.staged_label\n"
            "except BaseException as e:\n"
            "    tb = traceback.extract_tb(e.__traceback__)\n"
            "    print(json.dumps([type(e).__name__, getattr(e, 'name', None), [f.filename for f in tb]]))\n"
            "else:\n"
            "    print(json.dumps(['imported', None, []]))\n"
        )
        env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
        with tempfile.TemporaryDirectory(prefix="s539a_gap3_") as td:
            numpy_probe = subprocess.run([py, "-I", "-S", "-c", "import numpy"], cwd=td, env=env,
                                         capture_output=True, text=True)
            if numpy_probe.returncode == 0:
                self.skipTest(f"{py} -I -S imports numpy; the numpy-free path cannot be shown here")
            r1 = subprocess.run([py, "-I", "-S", "-c", file_alone], cwd=td, env=env,
                                capture_output=True, text=True)
            r2 = subprocess.run([py, "-I", "-S", "-c", package], cwd=td, env=env,
                                capture_output=True, text=True)
        self.assertEqual((r1.returncode, r1.stdout), (0, LABEL + "\n"), r1.stderr[-300:])
        self.assertEqual(r2.returncode, 0, r2.stderr[-300:])
        kind, missing, files = json.loads(r2.stdout)
        self.assertEqual((kind, missing), ("ModuleNotFoundError", "numpy"))
        rel = [os.path.relpath(f, root) for f in files]
        self.assertEqual(rel[-1], os.path.join("utils", "survivor_loader.py"))
        self.assertIn(os.path.join("utils", "__init__.py"), rel)
        self.assertNotIn(os.path.join("utils", "staged_label.py"), rel)

    def test_gap4_gate12_closure_after_authority_imports_label(self):
        """GAP-4, stated limit (RF:4306): pins the exact closure change.

        On an unchanged copy gate 12's closure check is clean. With one import of the
        label added to miner/dataset_authority.py, utils/staged_label.py is the only
        uncovered file and no minimum file is missing. Turns red when either changes.
        """
        gate = ROOT / "scripts" / "gate12_parity_gate.py"
        self.assertTrue(gate.is_file(), "gate12 script absent")
        sys.path.insert(0, str(ROOT / "scripts"))
        sys.path.insert(0, str(ROOT))
        try:
            spec = importlib.util.spec_from_file_location("g12_s526a", str(gate))
            g = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(g)
            with tempfile.TemporaryDirectory(prefix="s526a_g12_") as td:
                for rel in set(g.GOVERNED_FILES) | {"utils/__init__.py", "utils/staged_label.py"}:
                    dst = Path(td) / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(ROOT / rel, dst)
                self.assertEqual(g.closure_coverage(repo_root=Path(td)), (True, [], []))
                da = Path(td) / "miner" / "dataset_authority.py"
                src = da.read_text(encoding="utf-8")
                self.assertEqual(src.count("\nimport re\n"), 1)
                da.write_text(src.replace("\nimport re\n", "\nimport re\nfrom utils.staged_label import name_for_output\n", 1),
                              encoding="utf-8")
                self.assertEqual(g.closure_coverage(repo_root=Path(td)),
                                 (False, ["utils/staged_label.py"], []))
        finally:
            for p in (str(ROOT / "scripts"), str(ROOT)):
                with contextlib.suppress(ValueError):
                    sys.path.remove(p)


if __name__ == "__main__":
    unittest.main()
