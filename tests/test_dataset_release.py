"""Unit and boundary tests for utils/dataset_release.py (M1 item 5 P1).

All fixtures are synthetic, written in temporary directories with 2040 dates.
Every call of the module goes through ``check_released`` or
``read_pointer_identity`` below. They refuse a missing root, and any path or root
outside the test's own temporary folder. While the module runs, opening a file or
listing a folder outside that folder fails the test before anything is opened.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import dataclasses
import hashlib
import io
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import traceback
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pool_contract as PC
from miner.dataset_authority import read_pointer_manifest
from scripts import stage_release as SR
import utils.dataset_release as DR
from utils.dataset_release import (
    GRADER,
    READER,
    RELEASE,
    Admission,
    DatasetNotReleased,
    PointerIdentity,
    PointerIdentityError,
)
from utils.staged_label import staged_label

_STAMP_A = "20400103T120000000000Z"
_STAMP_B = "20400104T120000000000Z"
_STAMP_C = "20400105T120000000000Z"

_ROWS_A = [
    {"date": "2040-01-01", "session": "midday", "draw": 101},
    {"date": "2040-01-01", "session": "evening", "draw": 202},
    {"date": "2040-01-02", "session": "midday", "draw": 303},
]
_ROWS_B = _ROWS_A + [
    {"date": "2040-01-02", "session": "evening", "draw": 404},
]
_ROWS_C = _ROWS_B + [
    {"date": "2040-01-03", "session": "midday", "draw": 505},
]

_MARK_DIR = "ZZDIRMARKZZ"
_MARK_FILE = "ZZFILEMARKZZ"
_MARK_VAL = "737"
_MARK_EXTRA = "ZZEXTRALEAKZZ"


_RECORD_SCHEMA = "tfm.e2e.release_record.v1"

_SANDBOX: str | None = None  # real path of the running test's own temporary folder
_SEAL_ON = False
_SEALED_EVENTS = frozenset({"open", "os.listdir", "os.scandir"})


class _SealBroken(AssertionError):
    """A test tried to reach something outside its own temporary folder."""


def _inside_sandbox(path: object) -> bool:
    if _SANDBOX is None:
        return False
    real = os.path.realpath(os.fsdecode(path))
    return real == _SANDBOX or real.startswith(_SANDBOX + os.sep)


def _seal_hook(event: str, args: tuple) -> None:
    if not _SEAL_ON or event not in _SEALED_EVENTS:
        return
    target = "." if args[0] is None else args[0]
    if not isinstance(target, int) and not _inside_sandbox(target):
        raise _SealBroken("the module reached outside the test's temporary folder")


sys.addaudithook(_seal_hook)  # does nothing except inside _sealed()


@contextlib.contextmanager
def _sandbox():
    global _SANDBOX
    with tempfile.TemporaryDirectory() as td:
        before, _SANDBOX = _SANDBOX, os.path.realpath(td)
        try:
            yield td
        finally:
            _SANDBOX = before


def _sealed(function, *args, **kwargs):
    global _SEAL_ON
    if _SANDBOX is None:
        raise _SealBroken("no temporary folder is active")
    _SEAL_ON = True
    try:
        return function(*args, **kwargs)
    finally:
        _SEAL_ON = False


def _refuse_outside(value: object) -> None:
    # Other values (numbers, bytes, empty text, NUL) are bad input the module itself must refuse.
    if isinstance(value, (str, Path)) and str(value) and "\x00" not in str(value) and not _inside_sandbox(value):
        raise _SealBroken("path or root lies outside the test's temporary folder")


def check_released(path, role=READER, *, root=None):
    if root is None:
        raise _SealBroken("a test must name its own root: None means the repository itself")
    _refuse_outside(root)
    _refuse_outside(path)
    return _sealed(DR.check_released, path, role, root=root)


def read_pointer_identity(pointer_path):
    _refuse_outside(pointer_path)
    return _sealed(DR.read_pointer_identity, pointer_path)


@contextlib.contextmanager
def _no_hang(seconds: int = 2):
    """Fail instead of blocking. AssertionError, because the module catches OSError and so TimeoutError."""

    def _alarm(_signum, _frame):
        raise AssertionError("blocked on a FIFO")

    old_handler = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def _write_version_file(root: Path, stamp: str, rows: object, *, raw_bytes: bytes | None = None) -> tuple[Path, str, str, bytes]:
    data = raw_bytes if raw_bytes is not None else (json.dumps(rows, separators=(",", ":")) + "\n").encode("utf-8")
    sha = hashlib.sha256(data).hexdigest()
    vid = f"daily3-{stamp}-{sha[:12]}"
    fname = f"{vid}.json"
    path = root / fname
    path.write_bytes(data)
    return path, vid, sha, data


def _make_pointer_dict(
    vid: str,
    sha: str,
    data: bytes,
    rows: list[dict],
    *,
    published_utc: str = "2040-01-03T12:00:00.000000Z",
    lineage: str = "practice-synthetic-L001",
    predecessor_sha256: str | None = None,
    notes: object = None,
    last_draw: dict | None = None,
) -> dict:
    first = {"date": rows[0]["date"], "session": rows[0]["session"]}
    if last_draw is None:
        latest = max(((r["date"], r["session"]) for r in rows), key=PC.time_order_key)
        last_draw = {"date": latest[0], "session": latest[1]}
    obj = {
        "manifest_schema_version": 1,
        "version_id": vid,
        "filename": f"{vid}.json",
        "sha256": sha,
        "size_bytes": len(data),
        "record_count": len(rows),
        "first_draw": first,
        "last_draw": last_draw,
        "published_utc": published_utc,
        "dataset_lineage_id": lineage,
        "predecessor_sha256": predecessor_sha256,
    }
    if notes is not None:
        obj["notes"] = notes
    else:
        obj["notes"] = {"synthetic": True}
    return obj


def _write_pointer(path: Path, obj: dict) -> bytes:
    raw = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return raw


def _append_release_line(record_path: Path, obj: dict) -> None:
    record_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii") + b"\n"
    existing = record_path.read_bytes() if record_path.exists() else b""
    record_path.write_bytes(existing + line)


def _setup_stream(tmp: Path, *, rows: list[dict] | None = None, stamp: str = _STAMP_A) -> dict:
    rows = _ROWS_A if rows is None else rows
    root = tmp / "stream_root"
    root.mkdir(parents=True, exist_ok=True)
    vpath, vid, sha, data = _write_version_file(root, stamp, rows)
    ptr_dict = _make_pointer_dict(vid, sha, data, rows)
    ptr_path = root / "daily3_current.json"
    ptr_raw = _write_pointer(ptr_path, ptr_dict)
    return {
        "root": root,
        "vpath": vpath,
        "vid": vid,
        "sha": sha,
        "data": data,
        "ptr_path": ptr_path,
        "ptr_dict": ptr_dict,
        "ptr_raw": ptr_raw,
        "record_path": root / "predictions" / "release_record.jsonl",
        "cand_ptr_path": root / "daily3_candidate.json",
    }


def _assert_no_secrets(testcase: unittest.TestCase, exc: BaseException, secrets: list[str], *, allowed_label: str | None = None) -> None:
    testcase.assertIsNone(exc.__cause__)
    testcase.assertIsNone(exc.__context__)
    # assertRaises throws the trace away, so an error caught by it fails here. See _refusal.
    testcase.assertIsNotNone(exc.__traceback__, "the error has no trace left to check")
    testcase.assertIsNotNone(exc.__traceback__.tb_next, "the trace has no frame below the helper")
    tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    # Where this tree lies says nothing about file content; a folder name must not look like a marker.
    tb_text = tb_text.replace(f'File "{_REPO_ROOT}{os.sep}', 'File "')
    surfaces = [str(exc), repr(exc), repr(exc.args), tb_text]
    if hasattr(exc, "reason"):
        surfaces.append(str(getattr(exc, "reason")))
    for text in surfaces:
        cleaned = text.replace(allowed_label, "<LABEL>") if allowed_label else text
        for secret in secrets:
            if secret:
                testcase.assertNotIn(secret, cleaned, f"leaked {secret!r} in {text!r}")


def _refusal(testcase: unittest.TestCase, expected: type[BaseException], secrets: list[str], function, *args, allowed_label: str | None = None, **kwargs):
    """Call ``function``, which must raise ``expected``. Check the error while its trace exists, clear the trace, return the error."""
    try:
        function(*args, **kwargs)
    except expected as exc:
        try:
            _assert_no_secrets(testcase, exc, secrets, allowed_label=allowed_label)
        finally:
            exc.__traceback__ = None
        return exc
    testcase.fail(f"no refusal: the call returned without {expected.__name__}")


def _with_nested_arrays(obj: dict, field: str, arrays: int) -> bytes:
    """JSON of ``obj`` with ``field`` set to nested arrays. The object itself is one more level."""
    text = json.dumps(dict(obj, **{field: "NESTED"}))
    return text.replace('"NESTED"', "[" * arrays + "]" * arrays).encode("ascii")


class _BadPathLike:
    def __init__(self, result: object = None, exc: BaseException | None = None) -> None:
        self._result = result
        self._exc = exc

    def __fspath__(self):
        if self._exc is not None:
            raise self._exc
        return self._result


class _StrSubclass(str):
    def __str__(self) -> str:
        return "HOSTILE_STR_OVERRIDE"

    def __repr__(self) -> str:
        return "HOSTILE_REPR_OVERRIDE"


class TestSeal(unittest.TestCase):
    """The helpers above keep every test inside its own temporary folder."""

    def test_none_missing_or_outside_root_or_path_is_refused_before_the_module_runs(self):
        with _sandbox() as td, tempfile.TemporaryDirectory() as other:
            fx = _setup_stream(Path(td))
            outside_link = fx["root"] / "outside_link"
            outside_link.symlink_to(other)
            calls = {
                "root missing": lambda: check_released(fx["vpath"]),
                "root missing, role given": lambda: check_released(fx["vpath"], role=READER),
                "root None": lambda: check_released(fx["vpath"], root=None),
                "root is the repository": lambda: check_released(fx["vpath"], root=_REPO_ROOT),
                "root is another folder": lambda: check_released(fx["vpath"], root=other),
                "root is a neighbour whose name starts the same": lambda: check_released(fx["vpath"], root=os.path.realpath(td) + "x"),
                "root is a link to another folder": lambda: check_released(fx["vpath"], root=outside_link),
                "path in another folder": lambda: check_released(Path(other) / "x.json", root=fx["root"]),
                "pointer in another folder": lambda: read_pointer_identity(Path(other) / "x.json"),
            }
            with mock.patch.object(DR, "check_released") as check, mock.patch.object(DR, "read_pointer_identity") as read:
                for label, call in calls.items():
                    with self.subTest(label), self.assertRaises(_SealBroken):
                        call()
                check.assert_not_called()
                read.assert_not_called()
        with self.assertRaises(_SealBroken):  # no temporary folder active
            check_released("x.json", root="somewhere")

    def test_seal_stops_opens_and_listings_outside_the_temporary_folder(self):
        with _sandbox() as td, tempfile.TemporaryDirectory() as other:
            secret = Path(other) / "outside.json"
            secret.write_bytes(b"[]")
            link = Path(td) / "link.json"
            link.symlink_to(secret)
            own = Path(td) / "own.json"
            own.write_bytes(b"[]")
            for label, function, target in (
                ("open", open, secret),
                ("os.open", lambda p: os.open(p, os.O_RDONLY), secret),
                ("open through a link", open, link),
                ("listdir", os.listdir, other),
                ("scandir", os.scandir, other),
            ):
                with self.subTest(label), self.assertRaises(_SealBroken):
                    _sealed(function, target)
            self.assertEqual(_sealed(own.read_bytes), b"[]")
            self.assertEqual(secret.read_bytes(), b"[]")  # the seal is off again

    def test_a_default_root_that_is_the_repository_opens_nothing(self):
        # What the delivered test did by accident. The seal stops it at the first open outside.
        with _sandbox() as td, tempfile.TemporaryDirectory() as other:
            fx = _setup_stream(Path(td))
            with mock.patch.object(DR, "_default_root", return_value=Path(other)):
                with self.assertRaises(_SealBroken):
                    _sealed(DR.check_released, fx["vpath"])

    def test_the_module_functions_are_called_only_through_the_seal(self):
        tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        names = {"check_released", "read_pointer_identity"}
        sealed = {
            id(node.args[0])
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_sealed"
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in names:
                self.assertIn(id(node), sealed, f"line {node.lineno} calls the module without the seal")
            if isinstance(node, ast.ImportFrom) and node.module == "utils.dataset_release":
                self.assertFalse(names & {alias.name for alias in node.names})


class TestRefusalHelper(unittest.TestCase):
    """The helper that looks for file content in an error sees the frames of its trace."""

    def test_marker_only_in_a_frame_is_caught_and_a_call_that_returns_fails(self):
        space: dict = {}
        exec(compile("def refuse(error):\n    raise error\n", f"{_MARK_FILE}.py", "exec"), space)
        error = DatasetNotReleased("fixed text")
        self.assertNotIn(_MARK_FILE, str(error) + repr(error) + repr(error.args))
        with self.assertRaisesRegex(self.failureException, f"leaked '{_MARK_FILE}'"):
            _refusal(self, DatasetNotReleased, [_MARK_FILE], space["refuse"], error)
        self.assertIs(_refusal(self, DatasetNotReleased, [_MARK_DIR], space["refuse"], error), error)
        with self.assertRaisesRegex(self.failureException, "no trace left"):
            _assert_no_secrets(self, error, [_MARK_DIR])
        with self.assertRaisesRegex(self.failureException, "no refusal"):
            _refusal(self, DatasetNotReleased, [], lambda: None)


class TestModuleContractAndImports(unittest.TestCase):
    """Static import constraints and fresh-process import hygiene."""

    def test_module_imports_only_stdlib_and_staged_label(self):
        src = (_REPO_ROOT / "utils" / "dataset_release.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                if node.module and node.module.startswith("utils"):
                    for alias in node.names:
                        imported.add(f"{node.module}.{alias.name}")
                elif node.module:
                    imported.add(node.module)
        for mod in imported:
            top = mod.split(".")[0]
            self.assertNotIn(top, {"miner", "pool_contract", "importlib"})
            if top == "utils":
                self.assertTrue(mod.startswith("utils.staged_label"), mod)
        for name in ast.walk(tree):
            if isinstance(name, ast.Attribute) and isinstance(name.value, ast.Name):
                if name.value.id == "sys" and name.attr == "modules":
                    self.fail("must not access sys.modules")

    def test_module_reads_no_environment_or_command_line(self):
        src = (_REPO_ROOT / "utils" / "dataset_release.py").read_text(encoding="utf-8")
        used = {n.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute)}
        used |= {n.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Name)}
        self.assertEqual(used & {"environ", "environb", "getenv", "getenvb", "argv", "expandvars"}, set())

    def test_import_in_fresh_process_opens_no_dataset_pointer_or_record(self):
        probe = (
            "import builtins, json, os, sys\n"
            "opened = []\n"
            "orig_open = builtins.open\n"
            "orig_os_open = os.open\n"
            "def spy_open(file, *a, **kw):\n"
            "    opened.append(os.fspath(file) if isinstance(file, (str, os.PathLike)) else repr(file))\n"
            "    return orig_open(file, *a, **kw)\n"
            "def spy_os_open(path, *a, **kw):\n"
            "    opened.append(os.fspath(path) if isinstance(path, (str, os.PathLike)) else repr(path))\n"
            "    return orig_os_open(path, *a, **kw)\n"
            "builtins.open = spy_open\n"
            "os.open = spy_os_open\n"
            "repo = os.path.realpath(os.getcwd())\n"
            "import utils.dataset_release\n"
            "bad = []\n"
            "for p in opened:\n"
            "    rp = os.path.realpath(p)\n"
            "    bn = os.path.basename(p)\n"
            "    if bn in ('daily3_current.json', 'daily3_candidate.json', 'daily3.json', 'release_record.jsonl'):\n"
            "        bad.append(p)\n"
            "    elif bn.startswith('daily3-') and bn.endswith('.json'):\n"
            "        bad.append(p)\n"
            "    elif rp.startswith(os.path.join(repo, 'data') + os.sep) or rp.startswith(os.path.join(repo, 'predictions') + os.sep):\n"
            "        bad.append(p)\n"
            "print(json.dumps(bad))\n"
        )
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), [])


class TestReadPointerIdentity(unittest.TestCase):
    """Tests for Section 4.1 read_pointer_identity."""

    def test_pointer_read_with_version_absent_and_open_spy_sees_only_pointer(self):
        with _sandbox() as td:
            root = Path(td)
            rows = _ROWS_A
            body = (json.dumps(rows, separators=(",", ":")) + "\n").encode("utf-8")
            sha = hashlib.sha256(body).hexdigest()
            vid = f"daily3-{_STAMP_A}-{sha[:12]}"
            ptr_path = root / "daily3_current.json"
            ptr_obj = _make_pointer_dict(vid, sha, body, rows)
            ptr_raw = _write_pointer(ptr_path, ptr_obj)

            builtin_opens: list[str] = []
            os_opens: list[str] = []
            orig_open = builtins.open
            orig_os_open = os.open

            def spy_open(file, *args, **kwargs):
                if isinstance(file, (str, os.PathLike)):
                    builtin_opens.append(os.fspath(file))
                return orig_open(file, *args, **kwargs)

            def spy_os_open(path, *args, **kwargs):
                if isinstance(path, (str, os.PathLike)):
                    os_opens.append(os.fspath(path))
                return orig_os_open(path, *args, **kwargs)

            with mock.patch("builtins.open", side_effect=spy_open), mock.patch("os.open", side_effect=spy_os_open):
                ident = read_pointer_identity(ptr_path)

            self.assertIsInstance(ident, PointerIdentity)
            self.assertEqual(ident.version_id, vid)
            self.assertEqual(ident.filename, f"{vid}.json")
            self.assertEqual(ident.sha256, sha)
            self.assertEqual(ident.size_bytes, len(body))
            self.assertEqual(ident.record_count, len(rows))
            self.assertEqual(ident.first_draw, ("2040-01-01", "midday"))
            self.assertEqual(ident.last_draw, ("2040-01-02", "midday"))
            self.assertEqual(ident.manifest_sha256, hashlib.sha256(ptr_raw).hexdigest())
            self.assertEqual(builtin_opens, [str(ptr_path)])
            self.assertEqual(os_opens, [str(ptr_path)])

    def test_pointer_fields_equal_read_pointer_manifest(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            ident = read_pointer_identity(fx["ptr_path"])
            raw = read_pointer_manifest(str(fx["ptr_path"]))

            self.assertEqual(ident.version_id, raw["version_id"])
            self.assertEqual(ident.filename, raw["filename"])
            self.assertEqual(ident.sha256, raw["sha256"])
            self.assertEqual(ident.size_bytes, raw["size_bytes"])
            self.assertEqual(ident.record_count, raw["record_count"])
            self.assertEqual(ident.first_draw, (raw["first_draw"]["date"], raw["first_draw"]["session"]))
            self.assertEqual(ident.last_draw, (raw["last_draw"]["date"], raw["last_draw"]["session"]))
            self.assertEqual(ident.published_utc, raw["published_utc"])
            self.assertEqual(ident.dataset_lineage_id, raw["dataset_lineage_id"])
            self.assertEqual(ident.predecessor_sha256, raw["predecessor_sha256"])

    def test_stage_runcut_and_loop_workspace_pointer_forms_read(self):
        with _sandbox() as td:
            root = Path(td)
            body = json.dumps(_ROWS_A).encode("utf-8")
            sha = hashlib.sha256(body).hexdigest()
            vid = f"daily3-{_STAMP_A}-{sha[:12]}"
            pred = "a" * 64

            stage_ptr = _make_pointer_dict(
                vid,
                sha,
                body,
                _ROWS_A,
                published_utc="2040-01-03T12:00:00.123456Z",
                lineage="practice-p1-L001",
                predecessor_sha256=pred,
                notes={"k3_stage_run_id": "run-1"},
            )
            runcut_ptr = _make_pointer_dict(
                vid,
                sha,
                body,
                _ROWS_A,
                published_utc="20400103T120000000000",
                lineage="daily3-combined-L001-cut10-run06r1",
                predecessor_sha256=None,
                notes={"derivative": "cut"},
                last_draw={"date": "2040-01-02", "session": "midday"},
            )
            loop_ptr = _make_pointer_dict(
                vid,
                sha,
                body,
                _ROWS_A,
                published_utc="2040-01-03T12:00:00.000000Z",
                lineage="loop-replay",
                predecessor_sha256=None,
                notes="loop replay workspace publication",
            )
            loop_ptr["extra_top_level"] = "ignored_value_999"

            for idx, obj in enumerate((stage_ptr, runcut_ptr, loop_ptr)):
                p = root / f"ptr_{idx}.json"
                raw = _write_pointer(p, obj)
                ident = read_pointer_identity(p)
                self.assertEqual(ident.version_id, vid)
                self.assertEqual(ident.manifest_sha256, hashlib.sha256(raw).hexdigest())
                self.assertEqual(ident.dataset_lineage_id, obj["dataset_lineage_id"])
                self.assertEqual(ident.predecessor_sha256, obj["predecessor_sha256"])
                self.assertFalse(hasattr(ident, "extra_top_level"))
                self.assertFalse(hasattr(ident, "notes"))
                self.assertEqual(repr(ident), f"PointerIdentity(label='staged-{_STAMP_A}')")
                self.assertNotIn("999", repr(ident))
                self.assertNotIn(sha, repr(ident))

    def test_extra_field_in_last_draw_or_first_draw_refuses_without_leak(self):
        with _sandbox() as td:
            root = Path(td)
            body = json.dumps(_ROWS_A).encode("utf-8")
            sha = hashlib.sha256(body).hexdigest()
            vid = f"daily3-{_STAMP_A}-{sha[:12]}"
            for field in ("last_draw", "first_draw"):
                obj = _make_pointer_dict(vid, sha, body, _ROWS_A)
                obj[field] = {"date": "2040-01-01", "session": "midday", "draw": int(_MARK_VAL), _MARK_EXTRA: "secret"}
                p = root / f"{_MARK_FILE}_{field}.json"
                _write_pointer(p, obj)
                exc = _refusal(self, PointerIdentityError, [_MARK_FILE, _MARK_VAL, _MARK_EXTRA, sha, sha[:12], vid], read_pointer_identity, p)
                self.assertEqual(exc.code, "POINTER_IDENTITY_REFUSED")
                self.assertTrue(str(exc).startswith("POINTER_IDENTITY_REFUSED: "))

    def test_bad_pointer_inputs_fields_and_depths_refuse(self):
        with _sandbox() as td:
            root = Path(td)
            body = json.dumps(_ROWS_A).encode("utf-8")
            sha = hashlib.sha256(body).hexdigest()
            vid = f"daily3-{_STAMP_A}-{sha[:12]}"
            base = _make_pointer_dict(vid, sha, body, _ROWS_A)

            # Missing / wrong type paths / non-regular / bad JSON / deep JSON
            fifo = root / f"{_MARK_FILE}_fifo.json"
            os.mkfifo(fifo)
            d = root / f"{_MARK_DIR}_dir.json"
            d.mkdir()

            bad_raw_cases: list[tuple[str, bytes]] = [
                ("empty", b""),
                ("bad_json", b'{"' + _MARK_EXTRA.encode() + b'": '),
                ("bad_utf8", b'{"a": "\xff' + _MARK_VAL.encode() + b'"}'),
                ("utf8_bom", b"\xef\xbb\xbf" + json.dumps(base).encode("utf-8")),
                ("nan", json.dumps(dict(base, notes=float("nan"))).encode("utf-8")),
                ("infinity", json.dumps(dict(base, notes={"x": float("-inf")})).encode("utf-8")),
                ("list_top", json.dumps([base]).encode("utf-8")),
                # Valid in every other way: the depth is the only reason to refuse.
                ("deep_129", _with_nested_arrays(base, "notes", 128)),
                ("deep_2000", _with_nested_arrays(base, "notes", 1999)),
            ]
            for label, raw in bad_raw_cases:
                p = root / f"raw_{label}_{_MARK_FILE}.json"
                p.write_bytes(raw)
                with self.subTest(label=label):
                    exc = _refusal(self, PointerIdentityError, [_MARK_FILE, _MARK_VAL, _MARK_EXTRA, sha[:12]], read_pointer_identity, p)
                    if label.startswith("deep_"):
                        self.assertEqual(exc.reason, "pointer JSON nesting is too deep")

            for bad_path in (
                root / f"missing_{_MARK_FILE}.json",
                fifo,
                d,
                None,
                123,
                b"bytes.json",
                "",
                "a\x00b.json",
                _BadPathLike(123),
                _BadPathLike(exc=TypeError("bad fspath")),
            ):
                with self.subTest(bad_path=repr(bad_path)), _no_hang():
                    _refusal(self, PointerIdentityError, [_MARK_FILE, _MARK_DIR, "bad fspath"], read_pointer_identity, bad_path)

            # Depth 128 is still read.
            deep_ok = root / "deep_128.json"
            deep_ok.write_bytes(_with_nested_arrays(base, "notes", 127))
            self.assertEqual(read_pointer_identity(deep_ok).sha256, sha)

            # Mutated pointer fields
            muts = [
                ("missing_sha", lambda o: o.pop("sha256")),
                ("schema_2", lambda o: o.__setitem__("manifest_schema_version", 2)),
                ("schema_bool", lambda o: o.__setitem__("manifest_schema_version", True)),
                ("size_bool", lambda o: o.__setitem__("size_bytes", True)),
                ("size_neg", lambda o: o.__setitem__("size_bytes", -1)),
                ("count_bool", lambda o: o.__setitem__("record_count", False)),
                ("count_neg", lambda o: o.__setitem__("record_count", -1)),
                ("pub_int", lambda o: o.__setitem__("published_utc", 123)),
                ("lineage_none", lambda o: o.__setitem__("dataset_lineage_id", None)),
                ("vid_bad", lambda o: o.__setitem__("version_id", f"daily3-{_STAMP_A}-ZZZZZZZZZZZZ")),
                ("vid_unicode", lambda o: o.__setitem__("version_id", f"daily3-\u06620400103T120000000000Z-{sha[:12]}")),
                ("fname_mismatch", lambda o: o.__setitem__("filename", f"daily3-{_STAMP_B}-{sha[:12]}.json")),
                ("fname_prefix_mismatch", lambda o: (
                    o.__setitem__("version_id", f"daily3-{_STAMP_A}-ffffffffffff"),
                    o.__setitem__("filename", f"daily3-{_STAMP_A}-ffffffffffff.json"),
                )),
                ("sha_upper", lambda o: o.__setitem__("sha256", sha.upper())),
                ("sha_short", lambda o: o.__setitem__("sha256", sha[:63])),
                ("pred_bad", lambda o: o.__setitem__("predecessor_sha256", "not_sha")),
                ("first_bad_date", lambda o: o.__setitem__("first_draw", {"date": "2040-02-30", "session": "midday"})),
                ("last_bad_session", lambda o: o.__setitem__("last_draw", {"date": "2040-01-01", "session": "night"})),
                ("last_not_dict", lambda o: o.__setitem__("last_draw", ["2040-01-01", "midday"])),
            ]
            for label, fn in muts:
                obj = json.loads(json.dumps(base))
                fn(obj)
                p = root / f"mut_{label}_{_MARK_FILE}.json"
                _write_pointer(p, obj)
                with self.subTest(label=label):
                    _refusal(self, PointerIdentityError, [_MARK_FILE, sha, sha[:12], "ZZZZZZZZZZZZ"], read_pointer_identity, p)


class TestCheckReleased(unittest.TestCase):
    """Tests for Section 4.2 check_released and Section 4.3 release record rules."""

    def test_staging_folder_and_marker_refuse_directly_and_via_symlink_for_all_roles(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            root = fx["root"]
            staging = root / "data" / "dataset_staging"
            staging.mkdir(parents=True)
            staged_v, _vid, _sha, _data = _write_version_file(staging, _STAMP_B, _ROWS_B)
            staged_plain = staging / "plain_staged.json"
            staged_plain.write_bytes(fx["data"])
            link_to_staging = root / "link_to_staging.json"
            link_to_staging.symlink_to(staged_v)
            link_to_plain_staging = root / "link_to_plain_staging.json"
            link_to_plain_staging.symlink_to(staged_plain)

            unseen_direct = root / "daily3_CONTAINS_UNSEEN_test.json"
            unseen_direct.write_bytes(fx["data"])
            unseen_target = root / "other_CONTAINS_UNSEEN.json"
            unseen_target.write_bytes(fx["data"])
            link_to_unseen = root / "innocent_link.json"
            link_to_unseen.symlink_to(unseen_target)
            unseen_link = root / "CONTAINS_UNSEEN_link.json"
            unseen_link.symlink_to(fx["vpath"])

            cases = [
                (staged_v, staged_label(staged_v.name)),
                (staged_plain, "restricted dataset"),
                (link_to_staging, "restricted dataset"),
                (link_to_plain_staging, "restricted dataset"),
                (unseen_direct, "restricted dataset"),
                (link_to_unseen, "restricted dataset"),
                (unseen_link, "restricted dataset"),
            ]
            for target, expected_label in cases:
                for role in (READER, GRADER, RELEASE):
                    with self.subTest(target=target.name, role=role):
                        secrets = [str(root), target.name, "dataset_staging", "CONTAINS_UNSEEN", fx["sha"][:12]]
                        exc = _refusal(self, DatasetNotReleased, secrets, check_released, target, role=role, root=root, allowed_label=expected_label)
                        self.assertEqual(exc.label, expected_label)

    def test_staging_subfolder_and_linked_staging_folder_refuse(self):
        for linked in (False, True):
            with self.subTest(staging_folder_is_a_link=linked), _sandbox() as td:
                root = _setup_stream(Path(td))["root"]
                staging = root / "data" / "dataset_staging"
                if linked:
                    staging.parent.mkdir()
                    (root / "elsewhere").mkdir()
                    staging.symlink_to(root / "elsewhere")
                (staging / "run1" / "deeper").mkdir(parents=True)
                for folder in (staging, staging / "run1", staging / "run1" / "deeper"):
                    staged = folder / "f.json"
                    staged.write_bytes(json.dumps(_ROWS_A[:1]).encode("utf-8"))
                    for target in (staged, staged.resolve()):
                        for role in (READER, GRADER, RELEASE):
                            with self.assertRaises(DatasetNotReleased) as ctx:
                                check_released(target, role=role, root=root)
                            self.assertEqual(ctx.exception.reason, "file lies in staging directory")

    def test_real_path_names_the_file_behind_a_link(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            free = fx["root"] / "free.json"
            free.write_bytes(json.dumps(_ROWS_A[:1]).encode("utf-8"))
            for target, admitted_as in ((free, "old_keys"), (fx["vpath"], "released")):
                with self.subTest(admitted_as=admitted_as):
                    link = fx["root"] / f"link_{admitted_as}.json"
                    link.symlink_to(target)
                    before = target.stat().st_mtime_ns
                    adm = check_released(link, role=READER, root=fx["root"])
                    self.assertEqual((adm.admitted_as, adm.real_path), (admitted_as, target.resolve()))
                    self.assertEqual(target.stat().st_mtime_ns, before)  # the check changes nothing on disk
                    with self.assertRaises(dataclasses.FrozenInstanceError):
                        adm.sha256 = "0" * 64

    def test_unreleased_version_file_refuses_even_when_all_keys_are_old(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td), rows=_ROWS_B, stamp=_STAMP_B)
            root = fx["root"]
            old_vpath, old_vid, old_sha, _ = _write_version_file(root, _STAMP_A, _ROWS_A)
            # Also a tampered version file whose digest prefix does not match content
            tampered_path = root / f"daily3-{_STAMP_A}-000000000000.json"
            tampered_path.write_bytes(json.dumps(_ROWS_A).encode("utf-8"))

            for target in (old_vpath, tampered_path):
                expected_label = staged_label(target.name)
                for role in (READER, GRADER, RELEASE):
                    with self.subTest(target=target.name, role=role):
                        secrets = [target.name, old_sha[:12], "000000000000"]
                        _refusal(self, DatasetNotReleased, secrets, check_released, target, role=role, root=root, allowed_label=expected_label)

    def test_released_bytes_under_a_wrong_version_name_refuse(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            root = fx["root"]
            wrong = root / f"daily3-{_STAMP_B}-000000000000.json"
            wrong.write_bytes(fx["data"])
            wrong_given = root / f"daily3-{_STAMP_C}-000000000000.json"
            wrong_given.symlink_to(fx["vpath"])
            wrong_real = root / "plain_link.json"
            wrong_real.symlink_to(wrong)
            for target in (wrong, wrong_given, wrong_real):
                for role in (READER, GRADER, RELEASE):
                    with self.subTest(target=target.name, role=role):
                        with self.assertRaises(DatasetNotReleased) as ctx:
                            check_released(target, role=role, root=root)
                        self.assertEqual(ctx.exception.reason, "version file digest does not match filename prefix")
            plain = root / "plain_copy.json"
            plain.write_bytes(fx["data"])
            self.assertEqual(check_released(plain, role=READER, root=root).admitted_as, "released")

    def test_unreleased_version_refuses_when_only_the_given_or_only_the_real_name_is_a_version_name(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            root = fx["root"]
            old_v, _vid, _sha, _data = _write_version_file(root, _STAMP_B, _ROWS_A[:2])
            real_only = root / "plain_link.json"
            real_only.symlink_to(old_v)
            free = root / "free.json"
            free.write_bytes(json.dumps(_ROWS_A[:1]).encode("utf-8"))
            given_only = root / f"daily3-{_STAMP_C}-{hashlib.sha256(free.read_bytes()).hexdigest()[:12]}.json"
            given_only.symlink_to(free)
            for target in (real_only, given_only):
                for role in (READER, GRADER, RELEASE):
                    with self.subTest(target=target.name, role=role):
                        with self.assertRaises(DatasetNotReleased) as ctx:
                            check_released(target, role=role, root=root)
                        self.assertEqual(ctx.exception.reason, "version file is not released")
            self.assertEqual(check_released(free, role=READER, root=root).admitted_as, "old_keys")

    def test_candidate_whose_digest_differs_after_the_name_part_refuses(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            cand_path, vid, sha, data = _write_version_file(fx["root"], _STAMP_B, _ROWS_B)
            other_sha = sha[:12] + ("0" if sha[12] != "0" else "1") + sha[13:]
            _write_pointer(fx["cand_ptr_path"], _make_pointer_dict(vid, other_sha, data, _ROWS_B))
            for role in (GRADER, RELEASE):
                with self.subTest(role=role), self.assertRaises(DatasetNotReleased):
                    check_released(cand_path, role=role, root=fx["root"])
            _write_pointer(fx["cand_ptr_path"], _make_pointer_dict(vid, sha, data, _ROWS_B))
            self.assertEqual(check_released(cand_path, role=GRADER, root=fx["root"]).admitted_as, "candidate")

    def test_path_changed_between_the_check_and_the_open_refuses(self):
        real_os_open = os.open
        for case in ("link changed", "folder replaced by a link", "link changed and put back"):
            with self.subTest(case=case), _sandbox() as td:
                fx = _setup_stream(Path(td))
                root = fx["root"]
                staging = root / "data" / "dataset_staging"
                staging.mkdir(parents=True)
                staged = staging / "f.json"
                staged.write_bytes(json.dumps(_ROWS_A[:1]).encode("utf-8"))
                folder = root / "folder"
                folder.mkdir()
                free = folder / "f.json"
                free.write_bytes(json.dumps(_ROWS_A[:2]).encode("utf-8"))
                link = root / "link.json"
                link.symlink_to(free)
                given = free if case.startswith("folder") else link

                def point_link_at(target):
                    link.unlink()
                    link.symlink_to(target)

                self.assertEqual(check_released(given, role=READER, root=root).admitted_as, "old_keys")
                swapped = []

                def swapping_open(name, *a, **kw):
                    if swapped or os.fspath(name) != str(given):
                        return real_os_open(name, *a, **kw)
                    swapped.append(True)
                    if case.startswith("folder"):
                        folder.rename(root / "folder_before")
                        folder.symlink_to(staging)
                    else:
                        point_link_at(staged)
                    fd = real_os_open(name, *a, **kw)
                    if case.endswith("put back"):
                        point_link_at(free)
                    return fd

                with mock.patch("os.open", side_effect=swapping_open):
                    exc = _refusal(self, DatasetNotReleased, ["f.json", "link.json", "folder", "staging"], check_released, given, role=READER, root=root)
                self.assertEqual(swapped, [True])
                self.assertEqual(exc.reason, "dataset path changed while it was opened")

    def test_candidate_access_by_role_copy_and_pointer_refusal(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td), rows=_ROWS_A, stamp=_STAMP_A)
            root = fx["root"]
            cand_path, cand_vid, cand_sha, cand_data = _write_version_file(root, _STAMP_B, _ROWS_B)
            cand_ptr_obj = _make_pointer_dict(cand_vid, cand_sha, cand_data, _ROWS_B, predecessor_sha256=fx["sha"])
            _write_pointer(fx["cand_ptr_path"], cand_ptr_obj)

            # Reader must never open candidate pointer and must refuse candidate file
            opened: list[str] = []
            orig_os_open = os.open

            def spy_os_open(path, *a, **kw):
                opened.append(os.fspath(path))
                return orig_os_open(path, *a, **kw)

            with mock.patch("os.open", side_effect=spy_os_open):
                with self.assertRaises(DatasetNotReleased) as ctx:
                    check_released(cand_path, role=READER, root=root)
            self.assertEqual(ctx.exception.label, f"staged-{_STAMP_B}")
            self.assertFalse(any("daily3_candidate.json" in p for p in opened))

            # Grader and Release get exact candidate
            for role in (GRADER, RELEASE):
                adm = check_released(cand_path, role=role, root=root)
                self.assertIsInstance(adm, Admission)
                self.assertEqual(adm.admitted_as, "candidate")
                self.assertEqual(adm.real_path, cand_path.resolve())
                self.assertEqual(adm.sha256, cand_sha)
                self.assertEqual(adm.data, cand_data)
                self.assertEqual(repr(adm), f"Admission(label='staged-{_STAMP_B}', admitted_as='candidate')")
                self.assertNotIn(cand_sha, repr(adm))
                self.assertNotIn(cand_path.name, repr(adm))

            # Copy of candidate under ordinary name refuses for all roles
            copy_cand = root / "copy_of_candidate.json"
            copy_cand.write_bytes(cand_data)
            for role in (READER, GRADER, RELEASE):
                with self.subTest(copy_role=role):
                    with self.assertRaises(DatasetNotReleased):
                        check_released(copy_cand, role=role, root=root)

            # Candidate pointer itself and copy of it refuse for all roles
            copy_ptr = root / "copy_of_candidate_pointer.json"
            copy_ptr.write_bytes(fx["cand_ptr_path"].read_bytes())
            for ptr_target in (fx["cand_ptr_path"], copy_ptr, fx["ptr_path"]):
                for role in (READER, GRADER, RELEASE):
                    with self.subTest(ptr_target=ptr_target.name, role=role):
                        with self.assertRaises(DatasetNotReleased):
                            check_released(ptr_target, role=role, root=root)

    def test_damaged_candidate_pointer_allows_reader_released_and_refuses_grader_candidate(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td), rows=_ROWS_A, stamp=_STAMP_A)
            root = fx["root"]
            cand_path, _vid, _sha, _data = _write_version_file(root, _STAMP_B, _ROWS_B)
            fx["cand_ptr_path"].write_bytes(b"{broken json")

            adm = check_released(fx["vpath"], role=READER, root=root)
            self.assertEqual(adm.admitted_as, "released")
            self.assertEqual(adm.sha256, fx["sha"])

            with self.assertRaises(DatasetNotReleased):
                check_released(cand_path, role=GRADER, root=root)

            # Grader still gets old_keys when candidate pointer is damaged
            old_free = root / "old_free.json"
            old_free.write_bytes(json.dumps(_ROWS_A).encode("utf-8"))
            adm_old = check_released(old_free, role=GRADER, root=root)
            self.assertEqual(adm_old.admitted_as, "old_keys")

    def test_invalid_role_and_bad_path_or_root_refuse(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            for bad_role in ("admin", "Reader", "GRADER", "RELEASE", "", None, 123, _StrSubclass("reader")):
                with self.subTest(bad_role=repr(bad_role)):
                    secrets = [fx["vpath"].name, fx["sha"]]
                    _refusal(self, DatasetNotReleased, secrets, check_released, fx["vpath"], role=bad_role, root=fx["root"], allowed_label=f"staged-{_STAMP_A}")
            for bad_arg in (None, 123, b"x.json", "", "a\x00b", _BadPathLike(123), f"{fx['root']}/a\udcff.json"):
                with self.subTest(bad_path=repr(bad_arg)):
                    with self.assertRaises(DatasetNotReleased) as ctx:
                        check_released(bad_arg, role=READER, root=fx["root"])
                    self.assertEqual(ctx.exception.reason, "dataset path is invalid")
                if bad_arg is None:
                    continue  # not a bad root: None is the repository itself, and the helper refuses it
                with self.subTest(bad_root=repr(bad_arg)):
                    with self.assertRaises(DatasetNotReleased) as ctx:
                        check_released(fx["vpath"], role=READER, root=bad_arg)
                    self.assertEqual(ctx.exception.reason, "publication root is invalid")

    def test_frontier_order_and_stored_last_draw_vs_rows(self):
        with _sandbox() as td:
            # 1. Frontier at midday -> same-date evening refuses; same-date midday admits
            fx = _setup_stream(Path(td), rows=_ROWS_A, stamp=_STAMP_A)
            root = fx["root"]
            evening_file = root / "same_date_evening.json"
            evening_file.write_bytes(json.dumps([{"date": "2040-01-02", "session": "evening", "draw": 1}]).encode("utf-8"))
            for role in (READER, GRADER, RELEASE):
                with self.assertRaises(DatasetNotReleased):
                    check_released(evening_file, role=role, root=root)
            midday_file = root / "same_date_midday.json"
            midday_file.write_bytes(json.dumps([{"date": "2040-01-02", "session": "midday"}]).encode("utf-8"))
            self.assertEqual(check_released(midday_file, role=READER, root=root).admitted_as, "old_keys")

        with _sandbox() as td:
            # 2. Canonical stored order (evening before midday) with last_draw=midday:
            #    free file with that evening must be admitted as old_keys!
            canonical_rows = [
                {"date": "2040-01-01", "session": "evening", "draw": 10},
                {"date": "2040-01-01", "session": "midday", "draw": 11},
                {"date": "2040-01-02", "session": "evening", "draw": 12},
                {"date": "2040-01-02", "session": "midday", "draw": 13},
            ]
            root = Path(td) / "canon_root"
            root.mkdir()
            vpath, vid, sha, data = _write_version_file(root, _STAMP_A, canonical_rows)
            ptr_obj = _make_pointer_dict(
                vid,
                sha,
                data,
                canonical_rows,
                last_draw={"date": "2040-01-02", "session": "midday"},
            )
            _write_pointer(root / "daily3_current.json", ptr_obj)
            free_evening = root / "free_evening.json"
            free_evening.write_bytes(json.dumps([{"date": "2040-01-02", "session": "evening", "draw": 999}]).encode("utf-8"))
            adm = check_released(free_evening, role=READER, root=root)
            self.assertEqual(adm.admitted_as, "old_keys")

        with _sandbox() as td:
            # 3. Unsorted rows: a late key in the middle of the file refuses
            fx = _setup_stream(Path(td), rows=_ROWS_A, stamp=_STAMP_A)
            unsorted = fx["root"] / "unsorted_late_middle.json"
            unsorted.write_bytes(json.dumps([
                {"date": "2040-01-01", "session": "midday", "draw": 1},
                {"date": "2040-01-09", "session": "midday", "draw": 2},
                {"date": "2040-01-01", "session": "evening", "draw": 3},
            ]).encode("utf-8"))
            with self.assertRaises(DatasetNotReleased):
                check_released(unsorted, role=READER, root=fx["root"])

    def test_no_record_current_admitted_other_version_and_late_key_refused(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td), rows=_ROWS_A, stamp=_STAMP_A)
            self.assertFalse(fx["record_path"].exists())
            adm = check_released(fx["vpath"], role=READER, root=fx["root"])
            self.assertEqual(adm.admitted_as, "released")
            other_v, _vid, _sha, _data = _write_version_file(fx["root"], _STAMP_B, _ROWS_A[:2])
            with self.assertRaises(DatasetNotReleased):
                check_released(other_v, role=READER, root=fx["root"])
            late = fx["root"] / "late.json"
            late.write_bytes(json.dumps([{"date": "2040-01-05", "session": "midday", "draw": 1}]).encode("utf-8"))
            with self.assertRaises(DatasetNotReleased):
                check_released(late, role=READER, root=fx["root"])

    def test_broken_current_pointer_refuses_for_every_role(self):
        mismatch = "current version file identity mismatch"
        bad_rows_reason = "current version file failed row validation"
        no_target = "current pointer target is missing or outside root"
        cases = {
            "missing_ptr": "current pointer does not resolve",
            "missing_ver": no_target,
            "bad_size": mismatch,
            "bad_sha": mismatch,
            "altered_rows": mismatch,
            "bad_count": bad_rows_reason,
            "empty_ver": bad_rows_reason,
            "outside_root": no_target,
            "subdir_root": no_target,
            "bad_row_key": bad_rows_reason,
        }
        for case, expected_reason in cases.items():
            with self.subTest(case=case), _sandbox() as td:
                root = Path(td) / "r"
                root.mkdir()
                old_free = root / "old_free.json"
                old_free.write_bytes(json.dumps(_ROWS_A).encode("utf-8"))
                # Also plant a valid candidate so we verify even GRADER refuses when current fails
                cand_path, cand_vid, cand_sha, cand_data = _write_version_file(root, _STAMP_C, _ROWS_C)
                _write_pointer(root / "daily3_candidate.json", _make_pointer_dict(cand_vid, cand_sha, cand_data, _ROWS_C))

                if case == "missing_ptr":
                    pass
                elif case == "missing_ver":
                    body = json.dumps(_ROWS_A).encode("utf-8")
                    sha = hashlib.sha256(body).hexdigest()
                    vid = f"daily3-{_STAMP_A}-{sha[:12]}"
                    _write_pointer(root / "daily3_current.json", _make_pointer_dict(vid, sha, body, _ROWS_A))
                elif case == "bad_size":
                    vpath, vid, sha, data = _write_version_file(root, _STAMP_A, _ROWS_A)
                    ptr = _make_pointer_dict(vid, sha, data, _ROWS_A)
                    ptr["size_bytes"] += 1
                    _write_pointer(root / "daily3_current.json", ptr)
                elif case == "bad_sha":
                    vpath, vid, sha, data = _write_version_file(root, _STAMP_A, _ROWS_A)
                    ptr = _make_pointer_dict(vid, sha, data, _ROWS_A)
                    vpath.write_bytes(b" " * len(data))
                    _write_pointer(root / "daily3_current.json", ptr)
                elif case == "altered_rows":
                    # Valid rows of the same size and number: only the sha256 can tell.
                    vpath, vid, sha, data = _write_version_file(root, _STAMP_A, _ROWS_A)
                    altered = data.replace(b"101", b"109")
                    self.assertEqual((len(altered), altered == data), (len(data), False))
                    vpath.write_bytes(altered)
                    _write_pointer(root / "daily3_current.json", _make_pointer_dict(vid, sha, data, _ROWS_A))
                elif case == "bad_count":
                    vpath, vid, sha, data = _write_version_file(root, _STAMP_A, _ROWS_A)
                    ptr = _make_pointer_dict(vid, sha, data, _ROWS_A)
                    ptr["record_count"] += 1
                    _write_pointer(root / "daily3_current.json", ptr)
                elif case == "empty_ver":
                    empty_bytes = b"[]"
                    sha = hashlib.sha256(empty_bytes).hexdigest()
                    vid = f"daily3-{_STAMP_A}-{sha[:12]}"
                    (root / f"{vid}.json").write_bytes(empty_bytes)
                    ptr = _make_pointer_dict(vid, sha, empty_bytes, _ROWS_A)
                    ptr["record_count"] = 0
                    _write_pointer(root / "daily3_current.json", ptr)
                elif case == "outside_root":
                    outside = Path(td) / "outside_dir"
                    outside.mkdir()
                    ext_v, vid, sha, data = _write_version_file(outside, _STAMP_A, _ROWS_A)
                    (root / ext_v.name).symlink_to(ext_v)
                    _write_pointer(root / "daily3_current.json", _make_pointer_dict(vid, sha, data, _ROWS_A))
                elif case == "subdir_root":
                    sub = root / "sub"
                    sub.mkdir()
                    sub_v, vid, sha, data = _write_version_file(sub, _STAMP_A, _ROWS_A)
                    (root / sub_v.name).symlink_to(sub_v)
                    _write_pointer(root / "daily3_current.json", _make_pointer_dict(vid, sha, data, _ROWS_A))
                elif case == "bad_row_key":
                    bad_rows = [{"date": "2040-02-30", "session": "midday", "draw": 1}]
                    vpath, vid, sha, data = _write_version_file(root, _STAMP_A, bad_rows)
                    ptr = _make_pointer_dict(vid, sha, data, _ROWS_A)
                    ptr["record_count"] = len(bad_rows)
                    _write_pointer(root / "daily3_current.json", ptr)

                version_files = [p for p in sorted(root.glob(f"daily3-{_STAMP_A}-*.json")) if p != cand_path]
                for target in (*version_files, old_free, cand_path):
                    for role in (READER, GRADER, RELEASE):
                        with self.assertRaises(DatasetNotReleased) as ctx:
                            check_released(target, role=role, root=root)
                        if target == old_free:
                            self.assertEqual(ctx.exception.reason, expected_reason)

    def test_release_and_crash_transitions(self):
        with _sandbox() as td:
            fx1 = _setup_stream(Path(td), rows=_ROWS_A, stamp=_STAMP_A)
            root = fx1["root"]
            rec = fx1["record_path"]
            v2_path, v2_vid, v2_sha, v2_data = _write_version_file(root, _STAMP_B, _ROWS_B)
            v2_ptr = _make_pointer_dict(v2_vid, v2_sha, v2_data, _ROWS_B, predecessor_sha256=fx1["sha"])
            v3_path, v3_vid, v3_sha, v3_data = _write_version_file(root, _STAMP_C, _ROWS_C)
            v3_ptr = _make_pointer_dict(v3_vid, v3_sha, v3_data, _ROWS_C, predecessor_sha256=v2_sha)

            # 1. releasing line for V2, pointer NOT moved -> V2 refused for reader
            _append_release_line(rec, {"schema": "tfm.e2e.release_record.v1", "phase": "releasing", "sha256": v2_sha})
            with self.assertRaises(DatasetNotReleased):
                check_released(v2_path, role=READER, root=root)

            # 2. pointer moved to V2, NO released line for V2 -> V2 admitted
            _write_pointer(fx1["ptr_path"], v2_ptr)
            self.assertEqual(check_released(v2_path, role=READER, root=root).admitted_as, "released")

            # 3. pointer moved on to V3; V1 has released line, V2 has only releasing line:
            #    V1 admitted (released line), V2 refused (only releasing line)
            _append_release_line(rec, {"schema": "tfm.e2e.release_record.v1", "phase": "released", "sha256": fx1["sha"]})
            _write_pointer(fx1["ptr_path"], v3_ptr)
            self.assertEqual(check_released(fx1["vpath"], role=READER, root=root).admitted_as, "released")
            for role in (READER, GRADER, RELEASE):
                with self.assertRaises(DatasetNotReleased):
                    check_released(v2_path, role=role, root=root)

    def test_release_record_table_rows(self):
        # Row 1 (no record file) tested above.
        # Row 2: not regular or unreadable
        for kind in ("dir", "fifo", "dangling", "unreadable"):
            if kind == "unreadable" and hasattr(os, "geteuid") and os.geteuid() == 0:
                continue
            with self.subTest(kind=kind), _sandbox() as td:
                fx = _setup_stream(Path(td))
                rec = fx["record_path"]
                rec.parent.mkdir(parents=True, exist_ok=True)
                if kind == "dir":
                    rec.mkdir()
                elif kind == "fifo":
                    os.mkfifo(rec)
                elif kind == "dangling":
                    rec.symlink_to(fx["root"] / "missing_target.jsonl")
                elif kind == "unreadable":
                    rec.write_bytes(b"")
                    os.chmod(rec, 0)
                try:
                    for role in (READER, GRADER, RELEASE):
                        with _no_hang(), self.assertRaises(DatasetNotReleased):
                            check_released(fx["vpath"], role=role, root=fx["root"])
                finally:
                    if kind == "unreadable":
                        os.chmod(rec, 0o600)

        # Row 3: open torn tail (no newline) ignored
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            rec = fx["record_path"]
            rec.parent.mkdir(parents=True, exist_ok=True)
            v_old, _vid, old_sha, _ = _write_version_file(fx["root"], _STAMP_B, _ROWS_A[:2])
            rec.write_bytes(
                json.dumps({"schema": "tfm.e2e.release_record.v1", "phase": "released", "sha256": old_sha}).encode("ascii")
                + b"\n"
                + b'{"schema":"tfm.e2e.release_record.v1","phase":"released","sha256":"'
            )
            self.assertEqual(check_released(v_old, role=READER, root=fx["root"]).admitted_as, "released")
            self.assertEqual(check_released(fx["vpath"], role=READER, root=fx["root"]).admitted_as, "released")

        # Row 3 again: a whole released line without its newline is still torn and grants nothing,
        # and the same line closed as torn grants nothing either.
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            rec = fx["record_path"]
            rec.parent.mkdir(parents=True, exist_ok=True)
            v_old, _vid, old_sha, _ = _write_version_file(fx["root"], _STAMP_B, _ROWS_A[:2])
            rec.write_bytes(json.dumps({"schema": _RECORD_SCHEMA, "phase": "released", "sha256": old_sha}).encode("ascii"))
            for closed in (False, True):
                with self.subTest(whole_line_closed_as_torn=closed):
                    if closed:
                        self.assertTrue(PC.close_open_tail(rec))
                    with self.assertRaises(DatasetNotReleased) as ctx:
                        check_released(v_old, role=READER, root=fx["root"])
                    self.assertEqual(ctx.exception.reason, "version file is not released")
                    self.assertEqual(check_released(fx["vpath"], role=READER, root=fx["root"]).admitted_as, "released")

        # Row 4: closed line ending in #TORN-TAIL-CLOSED made with pool_contract.close_open_tail
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            rec = fx["record_path"]
            rec.parent.mkdir(parents=True, exist_ok=True)
            rec.write_bytes(b'{"partial_torn": ')
            self.assertTrue(PC.close_open_tail(rec))
            # Even alone as the only line in the record, a closed torn line is ignored
            self.assertEqual(check_released(fx["vpath"], role=READER, root=fx["root"]).admitted_as, "released")
            v_old, _vid, old_sha, _ = _write_version_file(fx["root"], _STAMP_B, _ROWS_A[:2])
            _append_release_line(rec, {"schema": "tfm.e2e.release_record.v1", "phase": "released", "sha256": old_sha})
            self.assertEqual(check_released(v_old, role=READER, root=fx["root"]).admitted_as, "released")

        # Row 5 & Row 6: bad closed lines refuse every read
        valid_line = {"schema": _RECORD_SCHEMA, "phase": "released", "sha256": "a" * 64}
        bad_lines = [
            ("non_json", b"{not json\n"),
            ("non_ascii", b'{"schema":"other","note":"\xc3\xa9"}\n'),
            ("blank_line", b"\n"),
            ("not_object", b"[1,2,3]\n"),
            # Valid in every other way: the depth is the only reason to refuse.
            ("deep_129", _with_nested_arrays(valid_line, "note", 128) + b"\n"),
            ("deep_2000", _with_nested_arrays(valid_line, "note", 1999) + b"\n"),
            ("missing_schema", b'{"phase":"released"}\n'),
            ("empty_schema", b'{"schema":""}\n'),
            ("schema_not_text", b'{"schema":5}\n'),
            ("phase_not_text", json.dumps({"schema": _RECORD_SCHEMA, "phase": ["released"], "sha256": "a" * 64}).encode("ascii") + b"\n"),
            ("bad_sha_short", json.dumps({"schema": "tfm.e2e.release_record.v1", "phase": "released", "sha256": "a" * 63}).encode("ascii") + b"\n"),
            ("bad_sha_upper", json.dumps({"schema": "tfm.e2e.release_record.v1", "phase": "released", "sha256": "A" * 64}).encode("ascii") + b"\n"),
            ("phase_bootstrap", json.dumps({"schema": "tfm.e2e.release_record.v1", "phase": "bootstrap", "sha256": "a" * 64}).encode("ascii") + b"\n"),
            ("phase_pending_root", json.dumps({"schema": "tfm.e2e.release_record.v1", "phase": "pending_root", "sha256": "a" * 64}).encode("ascii") + b"\n"),
            ("phase_root", json.dumps({"schema": "tfm.e2e.release_record.v1", "phase": "root", "sha256": "a" * 64}).encode("ascii") + b"\n"),
            ("phase_withdrawn", json.dumps({"schema": "tfm.e2e.release_record.v1", "phase": "withdrawn", "sha256": "a" * 64}).encode("ascii") + b"\n"),
            # The closer counts only at the end of the line.
            ("closer_inside_line", json.dumps({"schema": _RECORD_SCHEMA, "phase": "withdrawn", "sha256": "a" * 64, "note": "#TORN-TAIL-CLOSED"}).encode("ascii") + b"\n"),
            ("nan_in_line", json.dumps({"schema": _RECORD_SCHEMA, "phase": "released", "sha256": "a" * 64, "note": float("nan")}).encode("ascii") + b"\n"),
            ("phase_other", json.dumps({"schema": "tfm.e2e.release_record.v1", "phase": "unknown", "sha256": "a" * 64}).encode("ascii") + b"\n"),
        ]
        for label, line_bytes in bad_lines:
            with self.subTest(bad_line=label), _sandbox() as td:
                fx = _setup_stream(Path(td))
                rec = fx["record_path"]
                rec.parent.mkdir(parents=True, exist_ok=True)
                rec.write_bytes(line_bytes)
                for role in (READER, GRADER, RELEASE):
                    with self.assertRaises(DatasetNotReleased) as ctx:
                        check_released(fx["vpath"], role=role, root=fx["root"])
                    if label.startswith("deep_"):
                        self.assertEqual(ctx.exception.reason, "release record line exceeds maximum JSON depth")

        # The same line at depth 128 is read, and releases its file.
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            v_old, _vid, old_sha, _ = _write_version_file(fx["root"], _STAMP_B, _ROWS_A[:2])
            fx["record_path"].parent.mkdir(parents=True)
            fx["record_path"].write_bytes(_with_nested_arrays(dict(valid_line, sha256=old_sha), "note", 127) + b"\n")
            self.assertEqual(check_released(v_old, role=READER, root=fx["root"]).admitted_as, "released")

        # Row 7: closed line with another schema ignored
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            rec = fx["record_path"]
            rec.parent.mkdir(parents=True, exist_ok=True)
            _append_release_line(rec, {"schema": "tfm.e2e.future_note.v1", "note": "ignored"})
            self.assertEqual(check_released(fx["vpath"], role=READER, root=fx["root"]).admitted_as, "released")

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root can enter a closed folder")
    def test_record_in_a_closed_folder_stops_every_read(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            _append_release_line(fx["record_path"], {"schema": _RECORD_SCHEMA, "phase": "withdrawn", "sha256": fx["sha"]})
            folder = fx["record_path"].parent
            os.chmod(folder, 0)
            try:
                for role in (READER, GRADER, RELEASE):
                    with self.assertRaises(DatasetNotReleased) as ctx:
                        check_released(fx["vpath"], role=role, root=fx["root"])
                    self.assertEqual(ctx.exception.reason, "release record could not be accessed")
            finally:
                os.chmod(folder, 0o700)

    def test_damaged_record_also_stops_an_ordinary_file_with_old_keys(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            free = fx["root"] / "free.json"
            free.write_bytes(json.dumps(_ROWS_A[:1]).encode("utf-8"))
            self.assertEqual(check_released(free, role=READER, root=fx["root"]).admitted_as, "old_keys")
            _append_release_line(fx["record_path"], {"schema": _RECORD_SCHEMA, "phase": "withdrawn", "sha256": "a" * 64})
            for role in (READER, GRADER, RELEASE):
                with self.assertRaises(DatasetNotReleased) as ctx:
                    check_released(free, role=role, root=fx["root"])
                self.assertEqual(ctx.exception.reason, "release record line has an unsupported phase")

    def test_later_record_lines_take_no_release_away(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            v_old, _vid, old_sha, _ = _write_version_file(fx["root"], _STAMP_B, _ROWS_A[:2])
            for phase, sha in (("released", old_sha), ("releasing", old_sha), ("released", "b" * 64)):
                _append_release_line(fx["record_path"], {"schema": _RECORD_SCHEMA, "phase": phase, "sha256": sha})
                with self.subTest(last_line=phase, same_file=sha == old_sha):
                    self.assertEqual(check_released(v_old, role=READER, root=fx["root"]).admitted_as, "released")

    def test_record_line_with_two_look_alike_names_stops_every_read(self):
        head = f'"schema":"{_RECORD_SCHEMA}"'
        lines = {
            "Phase": '{%s,"sha256":"SHA","Phase":"withdrawn","phase":"released"}' % head,
            "PHASE, second": '{%s,"sha256":"SHA","phase":"released","PHASE":"withdrawn"}' % head,
            "space after": '{%s,"sha256":"SHA","phase ":"withdrawn","phase":"released"}' % head,
            "space before": '{%s,"sha256":"SHA"," phase":"withdrawn","phase":"released"}' % head,
            "NUL after": '{%s,"sha256":"SHA","phase\\u0000":"withdrawn","phase":"released"}' % head,
            "tab and no-break space": '{%s,"sha256":"SHA","\\tphase\\u00a0":"withdrawn","phase":"released"}' % head,
            "case and space, neither exact": '{%s,"sha256":"SHA","phase":"released","Note":1," NOTE ":2}' % head,
            "SHA256": '{%s,"sha256":"SHA","SHA256":"%s","phase":"released"}' % (head, "a" * 64),
            "Schema of ours, schema of another": '{"Schema":"%s","schema":"other.v1","sha256":"SHA","phase":"withdrawn"}' % _RECORD_SCHEMA,
            "inside a nested object": '{%s,"sha256":"SHA","phase":"released","note":[{"x":1,"X":2}]}' % head,
        }
        for label, line in lines.items():
            with self.subTest(label), _sandbox() as td:
                fx = _setup_stream(Path(td))
                v_old, _vid, old_sha, _ = _write_version_file(fx["root"], _STAMP_B, _ROWS_A[:2])
                free = fx["root"] / "free.json"
                free.write_bytes(json.dumps(_ROWS_A[:1]).encode("utf-8"))
                fx["record_path"].parent.mkdir(parents=True)
                fx["record_path"].write_bytes(line.replace('"SHA"', f'"{old_sha}"').encode("ascii") + b"\n")
                for target in (v_old, fx["vpath"], free):
                    for role in (READER, GRADER, RELEASE):
                        with self.assertRaises(DatasetNotReleased) as ctx:
                            check_released(target, role=role, root=fx["root"])
                        self.assertEqual(ctx.exception.reason, "release record contains an unreadable line")
        # A look-alike in another object, or a name that really differs, is no repeat.
        # A look-alike alone does not stand for the real name.
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            v_old, _vid, old_sha, _ = _write_version_file(fx["root"], _STAMP_B, _ROWS_A[:2])
            good = {"schema": _RECORD_SCHEMA, "phase": "released", "sha256": old_sha, "phases": 1, "note": {"Phase": "x"}}
            _append_release_line(fx["record_path"], good)
            self.assertEqual(check_released(v_old, role=READER, root=fx["root"]).admitted_as, "released")
            _append_release_line(fx["record_path"], {"schema": _RECORD_SCHEMA, "Phase": "released", "sha256": old_sha})
            with self.assertRaises(DatasetNotReleased) as ctx:
                check_released(v_old, role=READER, root=fx["root"])
            self.assertEqual(ctx.exception.reason, "release record line has an unsupported phase")

    def test_record_line_that_gives_a_name_twice_stops_every_read(self):
        head = f'"schema":"{_RECORD_SCHEMA}"'
        lines = {
            "withdrawn then released": '{%s,"sha256":"SHA","phase":"withdrawn","phase":"released"}' % head,
            "releasing then released": '{%s,"sha256":"SHA","phase":"releasing","phase":"released"}' % head,
            "released then releasing": '{%s,"sha256":"SHA","phase":"released","phase":"releasing"}' % head,
            "same value twice": '{%s,"sha256":"SHA","phase":"released","phase":"released"}' % head,
            "name written with an escape": '{%s,"sha256":"SHA","ph\\u0061se":"withdrawn","phase":"released"}' % head,
            "digest twice": '{%s,"sha256":"%s","sha256":"SHA","phase":"released"}' % (head, "a" * 64),
            "schema twice": '{%s,"schema":"other.v1","sha256":"SHA","phase":"withdrawn"}' % head,
            "other field twice": '{%s,"sha256":"SHA","phase":"released","note":1,"note":2}' % head,
            "inside a nested object": '{%s,"sha256":"SHA","phase":"released","note":{"x":1,"x":2}}' % head,
            "line of another schema": '{"schema":"other.v1","note":1,"note":2}',
        }
        for label, line in lines.items():
            with self.subTest(label), _sandbox() as td:
                fx = _setup_stream(Path(td))
                v_old, _vid, old_sha, _ = _write_version_file(fx["root"], _STAMP_B, _ROWS_A[:2])
                rec = fx["record_path"]
                rec.parent.mkdir(parents=True)
                rec.write_bytes(line.replace("SHA", old_sha).encode("ascii") + b"\n")
                for target in (v_old, fx["vpath"]):
                    for role in (READER, GRADER, RELEASE):
                        with self.assertRaises(DatasetNotReleased) as ctx:
                            check_released(target, role=role, root=fx["root"])
                        self.assertEqual(ctx.exception.reason, "release record contains an unreadable line")
        # The same name in two different objects of one line is not a repeat.
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            v_old, _vid, old_sha, _ = _write_version_file(fx["root"], _STAMP_B, _ROWS_A[:2])
            _append_release_line(fx["record_path"], {"schema": _RECORD_SCHEMA, "phase": "released", "sha256": old_sha, "note": {"phase": "x"}})
            self.assertEqual(check_released(v_old, role=READER, root=fx["root"]).admitted_as, "released")

    def test_rows_without_keys_and_bad_dataset_shapes_refuse(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            bad_datasets = [
                ("keyless_history", [{"seed": 1, "score": 0.5}]),
                ("missing_session", [{"date": "2040-01-01", "draw": 1}]),
                ("row_not_dict", [["2040-01-01", "midday"]]),
                ("empty_list", []),
                ("dict_top", {"date": "2040-01-01", "session": "midday"}),
                ("str_top", "hello"),
                ("nan_in_row", [{"date": "2040-01-01", "session": "midday", "x": float("nan")}]),
            ]
            for label, obj in bad_datasets:
                p = fx["root"] / f"{label}.json"
                p.write_bytes(json.dumps(obj).encode("utf-8"))
                with self.subTest(label=label):
                    with self.assertRaises(DatasetNotReleased):
                        check_released(p, role=READER, root=fx["root"])

    def test_every_row_is_checked_and_a_very_deep_file_refuses(self):
        late = {"date": "2040-01-09", "session": "midday", "draw": 5}
        cases = {
            "late key at the end of a long file": (
                json.dumps(_ROWS_A[:1] * 5000 + [late]).encode("utf-8"),
                "dataset contains a key after the released frontier",
            ),
            "bad key in the second row": (
                json.dumps(_ROWS_A[:1] + [dict(late, date="2040-1-09")]).encode("utf-8"),
                "dataset row has an invalid key",
            ),
            "very deep": (b"[" * 200000 + b"]" * 200000, "dataset file is not valid UTF-8 JSON"),
        }
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            target = fx["root"] / "f.json"
            for label, (raw, reason) in cases.items():
                target.write_bytes(raw)
                with self.subTest(label), self.assertRaises(DatasetNotReleased) as ctx:
                    check_released(target, role=READER, root=fx["root"])
                self.assertEqual(ctx.exception.reason, reason)

    def test_fifo_refuses_without_blocking_and_given_file_opened_once(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            fifo = fx["root"] / f"{_MARK_FILE}_pipe.json"
            os.mkfifo(fifo)

            with _no_hang():
                _refusal(self, DatasetNotReleased, [_MARK_FILE, fx["sha"][:12]], check_released, fifo, role=READER, root=fx["root"])

            # Also FIFO as current pointer refuses without blocking
            fx["ptr_path"].unlink()
            os.mkfifo(fx["ptr_path"])
            with _no_hang(), self.assertRaises(DatasetNotReleased):
                check_released(fx["vpath"], role=READER, root=fx["root"])

        # Given file opened once (for old_keys and for current version file directly)
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            old_free = fx["root"] / "old_free.json"
            old_bytes = json.dumps(_ROWS_A).encode("utf-8")
            old_free.write_bytes(old_bytes)

            for target, expect_bytes, expect_as in (
                (old_free, old_bytes, "old_keys"),
                (fx["vpath"], fx["data"], "released"),
            ):
                builtin_opens: list[str] = []
                os_opens: list[str] = []
                orig_open = builtins.open
                orig_os_open = os.open

                def spy_open(file, *a, **kw):
                    if isinstance(file, (str, os.PathLike)):
                        builtin_opens.append(os.path.realpath(os.fspath(file)))
                    return orig_open(file, *a, **kw)

                def spy_os_open(path, *a, **kw):
                    if isinstance(path, (str, os.PathLike)):
                        os_opens.append(os.path.realpath(os.fspath(path)))
                    return orig_os_open(path, *a, **kw)

                with mock.patch("builtins.open", side_effect=spy_open), mock.patch("os.open", side_effect=spy_os_open):
                    adm = check_released(target, role=READER, root=fx["root"])

                self.assertEqual(adm.admitted_as, expect_as)
                self.assertEqual(adm.data, expect_bytes)
                self.assertEqual(adm.sha256, hashlib.sha256(expect_bytes).hexdigest())
                real_t = os.path.realpath(target)
                self.assertEqual(builtin_opens.count(real_t), 1)
                self.assertEqual(os_opens.count(real_t), 1)

    def test_refusals_leak_no_secrets_and_module_writes_no_output_or_logs(self):
        out, err, logbuf = io.StringIO(), io.StringIO(), io.StringIO()
        root_logger = logging.getLogger()
        handler = logging.StreamHandler(logbuf)
        old_level = root_logger.level
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.DEBUG)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), _sandbox() as td:
                fx = _setup_stream(Path(td))
                marked_dir = fx["root"] / _MARK_DIR
                marked_dir.mkdir()
                late_file = marked_dir / f"{_MARK_FILE}.json"
                late_file.write_bytes(json.dumps([{"date": "2040-09-09", "session": "midday", "draw": int(_MARK_VAL)}]).encode("utf-8"))
                unreleased_v, _vid, unreleased_sha, _ = _write_version_file(marked_dir, _STAMP_B, _ROWS_A[:2])
                bad_json = marked_dir / f"bad_{_MARK_FILE}.json"
                bad_json.write_bytes(b'{"secret": "' + _MARK_EXTRA.encode() + b'"')

                secrets = [_MARK_DIR, _MARK_FILE, _MARK_VAL, _MARK_EXTRA, "2040-09-09", fx["sha"], fx["sha"][:12], unreleased_sha, unreleased_sha[:12]]

                for target, expected_label in (
                    (late_file, "restricted dataset"),
                    (unreleased_v, f"staged-{_STAMP_B}"),
                    (bad_json, "restricted dataset"),
                    (marked_dir / f"absent_{_MARK_FILE}.json", "restricted dataset"),
                ):
                    exc = _refusal(self, DatasetNotReleased, secrets, check_released, target, role=READER, root=fx["root"], allowed_label=expected_label)
                    self.assertEqual(exc.label, expected_label)

                # Good call produces no stdout/stderr/log either
                check_released(fx["vpath"], role=READER, root=fx["root"])
        finally:
            root_logger.removeHandler(handler)
            root_logger.setLevel(old_level)
        self.assertEqual((out.getvalue(), err.getvalue(), logbuf.getvalue()), ("", "", ""))

    def test_key_order_and_validity_agree_with_pool_contract(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td), rows=[{"date": "2040-12-31", "session": "evening", "draw": 0}], stamp=_STAMP_A)
            candidates = [
                ("2040-01-01", "midday"),
                ("2040-01-01", "evening"),
                ("2040-02-29", "midday"),  # 2040 is leap year
                ("2041-02-29", "midday"),  # 2041 is not leap year
                ("2040-04-31", "evening"),
                ("2040-13-01", "midday"),
                ("2040-00-01", "midday"),
                ("2040-1-01", "midday"),
                ("2040-01-01\n", "midday"),
                ("2040-01-01", "MIDDAY"),
                ("2040-01-01", "midday\n"),
                ("2040-01-01", "night"),
                ("", "midday"),
            ]
            valid_keys = []
            for d, s in candidates:
                expected = PC.valid_target(d, s)
                probe = fx["root"] / "probe.json"
                probe.write_bytes(json.dumps([{"date": d, "session": s}]).encode("utf-8"))
                if expected:
                    adm = check_released(probe, role=READER, root=fx["root"])
                    self.assertEqual(adm.admitted_as, "old_keys")
                    valid_keys.append((d, s))
                else:
                    with self.assertRaises(DatasetNotReleased):
                        check_released(probe, role=READER, root=fx["root"])

            # Verify ordering against pool_contract.time_order_key
            expected_sorted = sorted(valid_keys, key=PC.time_order_key)
            for i in range(len(expected_sorted) - 1):
                k_prev = expected_sorted[i]
                k_next = expected_sorted[i + 1]
                cur_v, vid, sha, data = _write_version_file(fx["root"], _STAMP_B, [{"date": k_prev[0], "session": k_prev[1], "draw": 1}])
                _write_pointer(fx["ptr_path"], _make_pointer_dict(vid, sha, data, [{"date": k_prev[0], "session": k_prev[1]}]))
                later = fx["root"] / f"later_{i}.json"
                later.write_bytes(json.dumps([{"date": k_next[0], "session": k_next[1]}]).encode("utf-8"))
                with self.assertRaises(DatasetNotReleased):
                    check_released(later, role=READER, root=fx["root"])

            # Non-ASCII digits in date are always refused
            non_ascii_date = fx["root"] / "non_ascii_date.json"
            non_ascii_date.write_bytes(json.dumps([{"date": "\u0662040-01-01", "session": "midday"}]).encode("utf-8"))
            with self.assertRaises(DatasetNotReleased):
                check_released(non_ascii_date, role=READER, root=fx["root"])

    def test_default_root_is_the_module_repo_root_and_is_used_when_no_root_is_given(self):
        # Two halves, so that no test ever runs the check against the repository itself.
        with _sandbox() as td:
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                with mock.patch.dict(os.environ, {"TFM_ROOT": td}):
                    self.assertEqual(_sealed(DR._default_root), Path(DR.__file__).resolve().parents[1])
            finally:
                os.chdir(old_cwd)

            fx = _setup_stream(Path(td))
            staged = fx["root"] / "data" / "dataset_staging" / "synthetic_probe.json"
            with mock.patch.object(DR, "_default_root", return_value=fx["root"]):
                self.assertEqual(_sealed(DR.check_released, fx["vpath"]).admitted_as, "released")
                with self.assertRaises(DatasetNotReleased) as ctx:
                    _sealed(DR.check_released, staged)
                self.assertEqual(ctx.exception.reason, "file lies in staging directory")


class TestRecordKinds(unittest.TestCase):
    """The line kinds of REV9 sections 5.2 and 9.4 in ``check_released`` (M1 item 17)."""

    @staticmethod
    def _line(sha: str, **fields) -> dict:
        return {"schema": _RECORD_SCHEMA, "sha256": sha, **fields}

    def _old_version(self, td: str):
        fx = _setup_stream(Path(td))
        v_old, _vid, old_sha, _ = _write_version_file(fx["root"], _STAMP_B, _ROWS_A[:2])
        return fx, v_old, old_sha

    def test_reads_go_on_after_the_bootstrap_line(self):
        with _sandbox() as td:
            fx, v_old, old_sha = self._old_version(td)
            _append_release_line(fx["record_path"], self._line(old_sha, kind="bootstrap", record_count=2))
            for role in (READER, GRADER, RELEASE):
                self.assertEqual(check_released(v_old, role=role, root=fx["root"]).admitted_as, "released")
                self.assertEqual(check_released(fx["vpath"], role=role, root=fx["root"]).admitted_as, "released")

    def test_a_bootstrap_line_copied_by_the_repair_step_stops_no_read(self):
        """The real repair step, inside the real ``--stage``, on a made-up practice stream."""
        with _sandbox() as td:
            fx, v_old, old_sha = self._old_version(td)
            # published before today, or --stage refuses: the clock would be behind the released version
            _write_pointer(fx["ptr_path"], dict(fx["ptr_dict"], published_utc="2020-01-03T12:00:00.000000Z"))
            vault = Path(td) / "vault.json"
            vault.write_text(json.dumps(_ROWS_C), encoding="ascii")
            line = self._line(fx["sha"], kind="bootstrap", record_count=3)
            _append_release_line(fx["record_path"], line)
            _append_release_line(fx["record_path"], self._line(old_sha, phase="released"))
            argv = ["--root", str(fx["root"]), "--stream-id", "synthetic", "--stage", "--source", f"vault:{vault}"]
            # item 24: the stage step reads configs/release_wait.json of its repository; here that is the made-up folder
            with mock.patch.object(SR, "_REPO", Path(td)), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(_sealed(SR.main, argv), 0)
            # M1 item 6: the step copies a releasing line only. The copy main made before is made by hand
            self.assertEqual(len(fx["record_path"].read_text(encoding="ascii").splitlines()), 2)
            last = dict(line, phase="released", recovered=True, released_utc="2040-01-04T12:00:00.000000Z")
            _append_release_line(fx["record_path"], last)
            staged = json.loads(fx["cand_ptr_path"].read_text())
            cand = fx["root"] / staged["filename"]
            self.assertNotEqual(staged["sha256"], fx["sha"])

            def reads():
                for role in (READER, GRADER, RELEASE):
                    for target in (fx["vpath"], v_old):
                        self.assertEqual(check_released(target, role=role, root=fx["root"]).admitted_as, "released")
                for role in (GRADER, RELEASE):
                    self.assertEqual(check_released(cand, role=role, root=fx["root"]).admitted_as, "candidate")
                with self.assertRaises(DatasetNotReleased) as ctx:
                    check_released(cand, role=READER, root=fx["root"])
                self.assertFalse(ctx.exception.reason.startswith("release record"), ctx.exception.reason)

            reads()
            _append_release_line(fx["record_path"], last)  # the same copy a second time
            reads()
            _append_release_line(fx["record_path"], self._line(fx["sha"], kind="withdrawn"))
            for role in (READER, GRADER, RELEASE):
                with self.assertRaises(DatasetNotReleased) as ctx:
                    check_released(fx["vpath"], role=role, root=fx["root"])
                self.assertEqual(ctx.exception.reason, "dataset version is withdrawn")
                self.assertEqual(check_released(v_old, role=role, root=fx["root"]).admitted_as, "released")

    def test_only_a_completed_root_beside_is_released(self):
        for phase, placement, admitted in (
            ("completed", "beside", True),
            ("intent", "beside", False),
            ("completed", "main", False),
            ("intent", "main", False),
        ):
            with self.subTest(phase=phase, placement=placement), _sandbox() as td:
                fx, v_old, old_sha = self._old_version(td)
                _append_release_line(fx["record_path"], self._line(old_sha, kind="pending_root"))
                _append_release_line(fx["record_path"], self._line(old_sha, kind="root", phase=phase, placement=placement))
                copy = fx["root"] / "plain_copy.json"
                copy.write_bytes(v_old.read_bytes())
                for target in (v_old, copy):
                    for role in (READER, GRADER, RELEASE):
                        if admitted:
                            self.assertEqual(check_released(target, role=role, root=fx["root"]).admitted_as, "released")
                            continue
                        with self.assertRaises(DatasetNotReleased) as ctx:
                            check_released(target, role=role, root=fx["root"])
                        self.assertEqual(ctx.exception.reason, "dataset is a root that is not released")
                self.assertEqual(check_released(fx["vpath"], role=READER, root=fx["root"]).admitted_as, "released")

    def test_root_main_is_released_by_the_pointer_and_then_by_its_released_line(self):
        with _sandbox() as td:
            fx = _setup_stream(Path(td))
            root_path, vid, sha, data = _write_version_file(fx["root"], _STAMP_B, _ROWS_B)
            _append_release_line(fx["record_path"], self._line(sha, kind="pending_root"))
            _append_release_line(fx["record_path"], self._line(sha, kind="root", phase="intent", placement="main"))
            _write_pointer(fx["root"] / "daily3_candidate.json", _make_pointer_dict(vid, sha, data, _ROWS_B))
            for role in (READER, GRADER, RELEASE):
                with self.assertRaises(DatasetNotReleased):
                    check_released(root_path, role=role, root=fx["root"])
            _write_pointer(fx["ptr_path"], _make_pointer_dict(vid, sha, data, _ROWS_B))
            self.assertEqual(check_released(root_path, role=READER, root=fx["root"]).admitted_as, "released")
            _append_release_line(fx["record_path"], self._line(sha, phase="released"))
            _p, vid3, sha3, data3 = _write_version_file(fx["root"], _STAMP_C, _ROWS_C)
            _write_pointer(fx["ptr_path"], _make_pointer_dict(vid3, sha3, data3, _ROWS_C))
            self.assertEqual(check_released(root_path, role=READER, root=fx["root"]).admitted_as, "released")

    def test_withdrawn_wins_over_every_release_under_any_name(self):
        with _sandbox() as td:
            fx, v_old, old_sha = self._old_version(td)
            copy = fx["root"] / "plain_copy.json"
            copy.write_bytes(v_old.read_bytes())
            self.assertEqual(check_released(copy, role=READER, root=fx["root"]).admitted_as, "old_keys")
            for sha in (old_sha, fx["sha"]):
                _append_release_line(fx["record_path"], self._line(sha, kind="withdrawn"))
                _append_release_line(fx["record_path"], self._line(sha, phase="released"))
            for target in (v_old, copy, fx["vpath"]):
                for role in (READER, GRADER, RELEASE):
                    with self.assertRaises(DatasetNotReleased) as ctx:
                        check_released(target, role=role, root=fx["root"])
                    self.assertEqual(ctx.exception.reason, "dataset version is withdrawn")

    def test_damaged_kind_lines_stop_every_read(self):
        sha = "a" * 64
        lines = {
            "unknown kind": self._line(sha, kind="note"),
            "kind not text": self._line(sha, kind=["withdrawn"]),
            "kind null": self._line(sha, kind=None, phase="released"),
            "withdrawn with phase": self._line(sha, kind="withdrawn", phase="released"),
            "pending root with phase": self._line(sha, kind="pending_root", phase="released"),
            "bootstrap releasing": self._line(sha, kind="bootstrap", phase="releasing"),
            "bootstrap unknown phase": self._line(sha, kind="bootstrap", phase="done"),
            "bootstrap phase null": self._line(sha, kind="bootstrap", phase=None),
            "bootstrap phase not text": self._line(sha, kind="bootstrap", phase=["released"]),
            "root without phase": self._line(sha, kind="root", placement="beside"),
            "root without placement": self._line(sha, kind="root", phase="completed"),
            "root unknown phase": self._line(sha, kind="root", phase="complete", placement="beside"),
            "root unknown placement": self._line(sha, kind="root", phase="completed", placement="side"),
            "root placement not text": self._line(sha, kind="root", phase="completed", placement=["beside"]),
            "kind word used as phase": self._line(sha, phase="withdrawn"),
            "look-alike kind": self._line(sha, phase="released", Kind="withdrawn"),
            "look-alike placement": self._line(sha, phase="released", **{"placement ": "main"}),
        }
        for kind in ("bootstrap", "pending_root", "withdrawn", "root"):
            lines[f"{kind} without sha256"] = {
                "schema": _RECORD_SCHEMA, "kind": kind, **({"phase": "completed", "placement": "beside"} if kind == "root" else {})
            }
        for label, line in lines.items():
            with self.subTest(label), _sandbox() as td:
                fx = _setup_stream(Path(td))
                _append_release_line(fx["record_path"], line)
                for role in (READER, GRADER, RELEASE):
                    with self.assertRaises(DatasetNotReleased) as ctx:
                        check_released(fx["vpath"], role=role, root=fx["root"])
                    self.assertTrue(ctx.exception.reason.startswith("release record line has"), ctx.exception.reason)


if __name__ == "__main__":
    unittest.main()
