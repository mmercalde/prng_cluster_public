#!/usr/bin/env python3
"""Inspect or initialize the seal files for a stream before its first stage."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
import re
from pathlib import Path
import stat
import subprocess
import sys
import time


_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import pool_contract as PC
from scripts import stage_release as stage
# Load the stdlib-only state reader without initializing the utils package.
_state_spec = spec_from_file_location("outcome_known_setup_state",
                                     _REPO / "utils/outcome_known_setup_state.py")
setup = module_from_spec(_state_spec)
_state_spec.loader.exec_module(setup)
SetupError = setup.SetupError
validate_recorded_headers = setup.validate_recorded_headers


# On-disk workspace contract from agents/watcher_loop.py. Importing agents
# initializes the watcher framework, which the setup command does not use.
_WORKSPACE_MARKER = "loop_workspace.json"
_WORKSPACE_SCHEMA = "tfm.loop.workspace.v1"
_WORKSPACE_CLAIM = ".loop_workspace.claim"
_CYCLE_SCHEMA = "tfm.loop.cycle.v1"
_TERMINAL_STATES = {
    "COMPLETE", "COMPLETE_ABSTAINED", "COMPLETE_RECOVERED",
    "COMPLETE_ABSTAINED_RECOVERED", "APPROVAL_STALE", "STOPPED", "ABANDONED_BEFORE_GRADE",
}

def _stat(path):
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _directory(path):
    info = _stat(path)
    if info is None:
        return None
    if not stat.S_ISDIR(info.st_mode):
        raise setup.SetupError(f"Setup cannot inspect the directory {path}.")
    return info


def _entries(path):
    return [] if _directory(path) is None else sorted(path.iterdir())


def _objects(path, *, lines=False):
    if _stat(path) is None:
        return []
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError
            if lines:
                rows = []
                for line in file:
                    if not line.endswith(b"\n"):
                        raise ValueError
                    rows.append(json.loads(line, object_pairs_hook=stage._unique_pointer_fields))
            else:
                rows = [json.load(file, object_pairs_hook=stage._unique_pointer_fields)]
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError
        return rows
    except (OSError, ValueError, RecursionError):
        raise setup.SetupError(f"Setup cannot read {path}.") from None


def _mentions(obj, fields):
    if isinstance(obj, dict):
        return any((key in fields and value) or _mentions(value, fields)
                   for key, value in obj.items())
    if isinstance(obj, list):
        return any(_mentions(value, fields) for value in obj)
    return False


_POOL_FIELDS = {"pool", "pool_id", "pool_sha256", "pool_refs", "sealed_pool",
                "record_sha256", "ledger_line", "line_sha256", "seal_durable_utc"}
_GRADE_FIELDS = {"grade_key", "grade_refs", "not_counted", "seal_damaged_not_counted"}


def _first_stage(path):
    raise setup.SetupError(f"The first stage has already run, as shown by {path}.")


def _stream(root, paths):
    if _stat(root / _WORKSPACE_CLAIM) is not None:
        raise setup.SetupError(f"A loop claim exists at {root / _WORKSPACE_CLAIM}.")
    for cycle in _entries(root / "loop_runs"):
        if cycle.name.startswith("cyc_"):
            rows = _objects(cycle / "cycle.json") if stat.S_ISDIR(cycle.lstat().st_mode) else []
            if (not rows or rows[0].get("schema") != _CYCLE_SCHEMA
                    or rows[0].get("state") not in _TERMINAL_STATES):
                raise setup.SetupError(f"An open or unreadable loop cycle exists at {cycle}.")
            if (rows[0].get("reason") in ("sealed", "partial_seal", "readback_mismatch")
                    or _mentions(rows[0], _POOL_FIELDS)):
                raise setup.SetupError(f"A terminal loop cycle names a sealed pool at {cycle / 'cycle.json'}.")
            for row in _objects(cycle / "pre_seal.json"):
                # Either file may hold its setup header alone. That is not a seal.
                if any(not isinstance(row.get(name), dict)
                       or row[name].get("bytes") not in (0, PC.SETUP_HEADER_LEN + 1)
                       for name in ("ledger", "receipts")):
                    raise setup.SetupError(f"A loop cycle counted seal bytes at {cycle / 'pre_seal.json'}.")
    rows = _objects(root / _WORKSPACE_MARKER)
    if not rows:
        return re.sub(r"[^a-z0-9_-]", "-", root.name.lower()).strip("-_")[:64] or "stream"
    marker = rows[0]
    declared = marker.get("stream")
    if (marker.get("schema") != _WORKSPACE_SCHEMA
            or marker.get("workspace") != str(root) or not isinstance(declared, dict)
            or declared.get("watch_pointer") != str(paths["current"])
            or declared.get("ledger_dir") != str(paths["known"].parent)):
        raise setup.SetupError(f"The stream layout in {root / _WORKSPACE_MARKER} does not match this setup.")
    return declared.get("stream_id")


def _check_seal_marks(marks, ledger, report=None):
    # Match scraper_guards.backlog_closed's retained-mark rules, including the
    # ledger-only header exception, using the setup command's safe JSON reader.
    for file, header in ((PC.receipts_path(ledger), 0), (ledger, PC.SETUP_HEADER_LEN + 1)):
        path = report or marks / (file.name + ".mark.json")
        for row in _objects(path):
            if report:
                if file.name not in row:
                    continue
                row = row[file.name] if isinstance(row[file.name], dict) else {}
                # A report has no "uncompared"; only ABSENT says there was no file to mark.
                row = {**row, "uncompared": row.get("state") != "ABSENT"}
            mark = row.get("mark")
            if mark is None:
                empty = "mark" in row and "uncompared" in row and not row["uncompared"]
            else:
                fields = {"length": int, "lines": int, "sha256": str, "time_utc": str}
                empty = (isinstance(mark, dict) and mark.keys() == fields.keys()
                         and all(type(mark[key]) is kind for key, kind in fields.items())
                         and PC.parse_utc(mark["time_utc"]) is not None
                         and re.fullmatch(r"[0-9a-f]{64}", mark["sha256"]) is not None
                         and mark["length"] in (0, header))
            if not empty:
                raise setup.SetupError(f"A scraper mark remembers a seal or cannot be verified at {path}.")


def _evidence(root, paths):
    directory = paths["known"].parent
    entries = {path.name for path in _entries(directory)}
    if _stat(paths["candidate"]) is not None:
        _first_stage(paths["candidate"])
    for current in _objects(paths["current"]):
        notes = current.get("notes")
        if isinstance(notes, dict) and notes.get("k3_stage_run_id"):
            _first_stage(paths["current"])
    for row in _objects(paths["release"], lines=True):
        if row.get("phase") == "released":
            _first_stage(paths["release"])
        if _mentions(row, _POOL_FIELDS | _GRADE_FIELDS):
            raise setup.SetupError(f"{paths['release']} names a pool or a grade.")
    if _stat(root / "stage_report.json") is not None:
        _first_stage(root / "stage_report.json")
    if "stage_report.json" in entries:
        _first_stage(directory / "stage_report.json")
    staging = root
    for part in ("data", "dataset_staging"):
        staging = staging / part
        if _directory(staging) is None:
            break
    else:
        marks = staging / "marks"
        if _directory(marks) is not None:
            _check_seal_marks(marks, directory / "sealed_pools.jsonl")
        for run in _entries(staging / "runs"):
            if run.name.startswith("scraper-"):
                for item in _entries(run):
                    if item.name == "stage_report.json":
                        _first_stage(item)
                    if item.name == "run_report.json":
                        _check_seal_marks(marks, directory / "sealed_pools.jsonl", item)
    if paths["grades"].name in entries:
        raise setup.SetupError(f"Prior stream activity exists at {paths['grades']}.")
    old_predictions = []
    # Step 6 writes plain prediction results first and seals separately via
    # _seal_records and pool_contract.build_pool_record.
    for prediction in [directory / "next_draw_prediction.json", *_entries(directory / "history")]:
        for row in _objects(prediction):
            if _mentions(row, _POOL_FIELDS):
                raise setup.SetupError(f"Prediction output names a sealed pool at {prediction}.")
            old_predictions.append(prediction)
    for notice in _objects(paths["notices"], lines=True):
        code, resolves = notice.get("code"), notice.get("resolves")
        # K4 run before setup reports files as MISSING and names no seal; that alone is accepted.
        if (_mentions(notice, _POOL_FIELDS | _GRADE_FIELDS | {"seal_shown_by", "seal_shown_keys"})
                or str(code).startswith("SEAL_") or code == "ERROR_FIRST_SEAL_UNKNOWN"
                or (code == "ERROR_BACKLOG_STATE_UNKNOWN" and notice.get("fault") != "MISSING")
                or (isinstance(resolves, dict) and resolves.get("code") == "SEAL_FILE_NOT_OPEN")):
            raise setup.SetupError(f"{paths['notices']} contains a notice about a sealed pool.")
    return old_predictions


def _look(root, paths):
    stream_id = _stream(root, paths)
    if not isinstance(stream_id, str) or not stage.STREAM_ID_RE.fullmatch(stream_id):
        raise setup.SetupError("Setup cannot use the stream identifier declared in the workspace marker.")
    old_predictions = _evidence(root, paths)
    state = "new" if _stat(paths["known"].parent) is None else setup.inspect_publication(root, stream_id)
    return stream_id, state, old_predictions


@contextmanager
def _stage_lock(path, *, create):
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    if create:
        flags |= os.O_CREAT
    with os.fdopen(os.open(path, flags, 0o644), "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise setup.SetupError(f"Setup cannot use the stage lock at {path}.")
        deadline = time.monotonic() + 1.0
        while True:
            try:
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise setup.SetupError(f"The stage lock at {path} is busy.") from None
                time.sleep(0.01)
        current = path.lstat()
        if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
            raise setup.SetupError(f"The stage lock at {path} changed during inspection.")
        yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", help="canonical stream folder")
    parser.add_argument("operator", help="name of the person running setup")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.root.strip():
            raise setup.SetupError("Setup requires a canonical stream folder.")
        root = Path(args.root).absolute()
        print(f"Setup folder: {root}", flush=True)
        if (root.resolve(strict=True) != root or not root.is_dir()
                or root in _REPO.parents or not args.operator.strip()):
            raise setup.SetupError("Setup requires a canonical stream folder and a named operator.")
        paths = stage.stream_paths(root)
        lock = PC.lock_path(paths["lock"])
        directory = lock.parent
        _directory(directory)
        try:
            _, state, old_predictions = _look(root, paths)
        except setup.SetupError:
            # Another setup may have published between the individual lookups.
            # Recheck under its stage lock without creating anything on this path.
            if not args.write or _stat(lock) is None:
                raise
            state = "recheck"

        if state == "done" or not args.write:
            for prediction in old_predictions:
                print(f"{prediction}: old prediction output, names no sealed pool")
        if state == "done":
            print("Setup is already done and intact.")
            return 0
        if not args.write:
            print(f"Setup would {'resume' if state == 'resume' else 'create'} the initial seal files in {paths['known'].parent}.")
            return 0

        if _directory(directory) is None:
            directory.mkdir(exist_ok=True)
        _directory(directory)
        # Also sync on retry if an earlier mkdir was interrupted before its sync.
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(root_fd)
        finally:
            os.close(root_fd)

        with _stage_lock(lock, create=state != "recheck"):
            stream_id, state, old_predictions = _look(root, paths)
            for prediction in old_predictions:
                print(f"{prediction}: old prediction output, names no sealed pool")
            if state == "done":
                print("Setup is already done and intact.")
                return 0
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=_REPO, text=True, timeout=5,
                stderr=subprocess.DEVNULL,
            ).strip()

            def recheck():
                if _stream(root, paths) != stream_id:
                    raise setup.SetupError("The stream identifier changed during setup.")
                _evidence(root, paths)

            result = setup.publish_initial_files(
                root, stream_id, revision=revision, owner_reference=args.operator.strip(),
                now=datetime.now(timezone.utc), recheck=recheck,
            )
        print(f"Setup done, with the record at {result}.")
        return 0
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, setup.SetupError) as exc:
        detail = " ".join(str(exc).strip().rstrip(".").splitlines())
        print(f"{detail} — leave the files in place and show this setup refusal to the lead.",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
