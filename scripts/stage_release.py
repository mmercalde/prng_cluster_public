#!/usr/bin/env python3
"""
K3 of the outcome-known log plan: the candidate pointer and the stage-and-release tool.

Plan:   docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md §2 ("Release, smallest form"),
        §3 (K3 row), §4 (G-K2, G-K3, G-K4, G-K5).
Rule:   grade before release (logs/e2e_session/OWNER_RULING_next_work_20261126.txt:9-12, option C).
Schema: docs/DATASET_PUBLICATION_SCHEMA_v1.md §2 (version filename), §3 (pointer manifest), §4.

A stream root holds, side by side (schema §1):
    daily3-<UTC>Z-<sha256[:12]>.json   immutable version files
    daily3_current.json                the RELEASE pointer (every reader but the grader)
    daily3_candidate.json              the CANDIDATE pointer: the newest published, unreleased
                                       version. Chapter 13 grades with
                                       --dataset-pointer <root>/daily3_candidate.json
    predictions/outcome_known.jsonl    the outcome-known log (K1), written only by the intake
    predictions/pool_grades.jsonl      Chapter 13's grade file (read here, never written)
    predictions/release_record.jsonl   one line per release step (written here)
    predictions/owner_notices.jsonl    row B133: one notice per seal-damaged key (grader, and here
                                       before the release if the grader's line is not on disk)

Modes (one at a time; --dry-run is the default):
    --dry-run   report the frontier, the candidate and whether it can be released. Opens no
                vault, writes nothing, takes no lock.
    --stage     intake one draw from the practice vault through pool_contract.outcome_known_intake
                (t_req, intent, read, known line, fsync), THEN write the new version file
                (temp, fsync, no-clobber link) and the candidate pointer (temp, fsync, os.replace).
                Refused while an unreleased candidate is pending. Under the lock and before any
                write, it first finishes the release record of the released pointer if a release
                moved the pointer but stopped before its 'released' line (Beta X-ITEM6 R1 F3).
    --release   move daily3_current.json to the candidate only when every new key has a known
                line and a grade line made against the candidate's version (version id and
                sha256; the primary arm when given), and the configured delay has passed. A
                'releasing' line is written first, then the pointer, then a 'released' line.
                row B133: per new key and arm the governing grade (governing_grade) must be in
                RELEASE_STATES; ERROR_SEAL_DAMAGED (and ERROR_MALFORMED) is released as not
                counted once its owner notice is on disk (written here if missing; owner
                2026-12-10 19:33 "The release does not wait"); PENDING, ERROR_STALE,
                ERROR_SEAL_UNPROVEN or an unknown state is not ready (exit 3).
                B133 fix round 1 (owner 2026-12-19 answer 5): --release needs --primary-arm
                (refused, exit 2, without it): Chapter 13 grades the primary arm only, so another
                arm's line could never settle. Fix round 2: an empty or whitespace-only arm is
                refused the same way; an arm name that no grade line carries is not refused: it
                is not ready (exit 3) on every run (a stated limit until the 24 h / 48 h item).
                Fix round 3 (owner 2026-12-20 8:19 AM; Beta R1 Q2, Q10): every key released as not
                counted (governing state not GRADED_*, ERROR_MISSING included) is named with its
                state in the release lines' not_counted field (the grader holds it for good); and
                the grade file's lock is held from the grade read through the 'releasing' line, so
                a grade run is either seen by this release or sees its hold.
                Row B193 (Beta X-B133-SEAL-DAMAGE R3 Q2.1; owner 2026-12-21 3:57 PM, "no wait"): a
                governing ERROR_MISSING that a checked final grade of another version disproves
                (PC.missing_disproved) is released on this call as seal damaged, not counted: the
                owner notice is written first, and the release lines name it and the checked grade.
                No grade call is needed before it; the grader writes the matching grade later.
                Item 24 (owner 2026-12-19 12:06 and 12:14 PM; configs/release_wait.json, shipped on):
                with the switch on, a draw that waits for its grade is told in the owner notices once
                notice_after_seconds (24 h) have passed since its first publication, and released as
                not counted (WAIT_TIMEOUT) after release_after_seconds (48 h). Both happen in a
                --release call; nothing here calls it by itself. A checked result is never timed out.

Writes are for practice streams only: --source vault:<path> (the vault outside the root), a stream
lineage 'practice-<stream_id>-L<nnn>', and a root that holds no legacy alias daily3.json and is
not the repository root. Nothing prints a draw value.

The real stream (M1 item 6) is off while configs/real_stream.json is absent: every real mode then
answers REAL_DISABLED before any stream file is opened. The owner lands that file by hand. With it:
    --real              the read-only status. NOT READY: STAGE_AT_WORK (exit 3) in the moment in which
                        a stage writes its version file; --release answers the same then. What a
                        killed stage left is named, with the command that clears it.
    --real --release    the same release as above (one way through, do_release) with the real
                        pointer reader, the bounds of _append_bounds, and the stage report with
                        its source decision checked again. The first release needs --backlog and
                        the owner's approval file from data/dataset_staging/approvals/;
                        --backlog releases without grades. The delay and the arm come from the
                        config, never from the command line.
                        Item 24 acts here too, from the second release on; its settings come from
                        configs/release_wait.json only.
    RealStager.stage    the real stage, called in process by the scraper only. --real --stage on the
                        command line stays REAL_WRITES_DISABLED.
In real mode every printed line passes _LastCheck: no version name or digest of an unreleased
version is shown, and an unexpected error is one fixed code.

Exit codes: 0 done (or nothing to do), 2 refused (usage, guard, bad state, --release with no
--primary-arm or an empty or whitespace-only one, an owner notice that cannot be written), 3 not ready (a pending candidate on
--stage; on --release: no grade line against the candidate, a governing grade state that is not
settled (PENDING, ERROR_STALE, ERROR_SEAL_UNPROVEN, unknown, none), or the delay).
"""
import argparse
import base64
import contextlib
import fcntl
import io
import json
import os
import re
import stat
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

SCHEMA_DELAY = "tfm.e2e.release_delay.v1"
SCHEMA_WAIT = "tfm.e2e.release_wait.v1"
EXIT_OK, EXIT_REFUSED, EXIT_NOT_READY = 0, 2, 3
REAL_CONFIG_REL = "configs/real_stream.json"           # landed by the owner by hand


def build_parser():
    ap = argparse.ArgumentParser(description="K3: stage a practice draw as a candidate, or "
                                 "release a graded candidate (grade before release).")
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--dry-run", action="store_true", help="report only (default)")
    m.add_argument("--stage", action="store_true", help="intake one draw and write the candidate")
    m.add_argument("--release", "--re", action="store_true", help="release a graded candidate")
    ap.add_argument("--root", required=True, help="the stream root (practice only in v1)")
    ap.add_argument("--stream-id", required=True, help="practice stream id ([a-z0-9_-])")
    ap.add_argument("--real", action="store_true", help="the real stream: status, or --release "
                    f"(off while {REAL_CONFIG_REL} is absent)")
    ap.add_argument("--backlog", action="store_true", help="--real --release without grades")
    ap.add_argument("--owner-approval", default=None, help="the owner's approval file (the first "
                    "real release only)")
    ap.add_argument("--owner-approval-sha256", default=None, help="the sha256 of that file")
    ap.add_argument("--source", default=None, help="vault:<path> (--stage)")
    ap.add_argument("--delay-config", default=None, help=f"JSON {{schema: {SCHEMA_DELAY}, "
                    "release_delay_seconds}} (--release, and --dry-run readiness)")
    ap.add_argument("--release-wait-config", help=f"JSON policy ({SCHEMA_WAIT}): enabled, "
                    "notice_after_seconds and release_after_seconds; defaults to configs/release_wait.json")
    ap.add_argument("--primary-arm", default=None, help="the declared primary arm (required by "
                    "--release and when activating release wait)")
    return ap


# With no real config the CLI refuses before loading project modules.
_cli_args = None
if __name__ == "__main__":
    _cli_args = build_parser().parse_args()
    if _cli_args.real and not os.path.lexists(Path(__file__).resolve().parents[1] / REAL_CONFIG_REL):
        print("REFUSED: REAL_DISABLED", file=sys.stderr, flush=True)
        sys.exit(EXIT_REFUSED)
    # Only for this command line: an importer (WATCHER) hands its environment to every step.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import pool_contract as PC                                     # noqa: E402
from miner.dataset_authority import (                          # noqa: E402
    POINTER_MANIFEST_NAME, LEGACY_ALIAS_NAME, VERSION_FILENAME_RE, resolve_pointer,
    DatasetAuthorityError, PointerValidationError, _read_pointer_manifest_once,
    _frozen_from_pointer_manifest, _validate_pointer_document, read_pointer_manifest)
RP = PC._release_helper("release_publication")
staged_label = PC._release_helper("staged_label").staged_label

CANDIDATE_POINTER_NAME = "daily3_candidate.json"
OUTCOME_KNOWN_REL = "predictions/outcome_known.jsonl"
POOL_GRADES_REL = "predictions/pool_grades.jsonl"
RELEASE_RECORD_REL = "predictions/release_record.jsonl"
OWNER_NOTICES_REL = "predictions/" + PC.OWNER_NOTICES_NAME          # row B133
STAGE_LOCK_REL = "predictions/stage_release"
STAGING_REL = "data/dataset_staging"
APPROVALS_REL = STAGING_REL + "/approvals"
SCRAPER_CONFIG_REL = "configs/scraper_6p2.json"        # under the root: the draw times
SCHEMA_REAL_STREAM = "tfm.e2e.real_stream.v1"
SCHEMA_STAGE_REPORT = "tfm.scraper_6p2.stage_report.v1"
FIRST_DRAW_KEY = ("2000-01-01", "evening")
SCHEMA_RELEASE = "tfm.e2e.release_record.v1"
STREAM_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
REAL_LINEAGE_RE = re.compile(r"daily3-combined-L[0-9]{3}")
STRICT_VERSION_FILE_RE = re.compile(r"daily3-([0-9]{8}T[0-9]{12})Z-([0-9a-f]{12})\.json")


class Refused(Exception):
    """A guard or state check refused the step (exit 2)."""


class NotReady(Exception):
    """The step cannot run yet (exit 3)."""


class EvidenceFault(Refused):
    told = False                               # True once the owner notice of it was asked for

    def __init__(self, reason_code, file_role, message):
        super().__init__(message)
        self.reason_code = reason_code
        self.file_role = file_role


class ClockFault(EvidenceFault):
    """A stored timestamp is ahead of the observed clock."""


@contextlib.contextmanager
def _file_evidence(reason, role):
    try:
        yield
    except (OSError, RP.EvidenceError) as exc:
        raise EvidenceFault(reason, role, str(exc)) from exc


@dataclass(frozen=True)
class RealReleaseSettings:
    """What a real release or stage needs besides the binding (load_real_binding fills it)."""

    delay_config: Path
    primary_arm: str
    bootstrap_sha256: str
    bootstrap_count: int
    reservation_config_sha256: str
    real_config_sha256: str


@dataclass(frozen=True)
class RealStreamBinding:
    """Owner binding supplied by trusted Python configuration, never by CLI arguments."""

    root: Path
    root_identity: tuple[int, int]
    stream_id: str
    lineage: str
    root_digests: frozenset[str]
    settings: RealReleaseSettings | None = None       # None: status only, real writes refused

    def __post_init__(self):
        digests = frozenset(self.root_digests)
        if (not isinstance(self.root, Path) or not self.root.is_absolute()
                or not STREAM_ID_RE.fullmatch(self.stream_id)
                or not REAL_LINEAGE_RE.fullmatch(self.lineage)
                or not digests or any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in digests)):
            raise Refused("REAL_BINDING_INVALID")
        try:
            self.verify_root()
        except Refused:
            raise Refused("REAL_BINDING_INVALID") from None
        object.__setattr__(self, "root_digests", digests)

    @classmethod
    def for_root(cls, root, *, stream_id, lineage, root_digests, settings=None):
        root = Path(root).resolve(strict=True)
        identity = root.stat()
        return cls(root, (identity.st_dev, identity.st_ino), stream_id, lineage, root_digests,
                   settings)

    def verify_root(self):
        try:
            info = self.root.lstat()
        except OSError:
            raise Refused("STREAM_ISOLATION") from None
        if (not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != self.root_identity
                or self.root.resolve() != self.root):
            raise Refused("STREAM_ISOLATION")


def load_real_binding(repo_root):
    """The one loader of the real stream's config, for the release and the stage. Absent:
    REAL_DISABLED. Anything wrong in it, or in the reservation it leans on: REAL_BINDING_INVALID.
    The root digest is read from the committed reservation, by its own reader, never copied here."""
    from utils import gate_reservation

    repo = Path(repo_root).resolve()
    path = repo / REAL_CONFIG_REL
    if not os.path.lexists(path):
        raise Refused("REAL_DISABLED")
    names = {"schema", "root", "stream_id", "lineage", "delay_config", "primary_arm"}
    binding = None
    try:
        raw = path.read_bytes()
        o = json.loads(raw.decode("ascii"), object_pairs_hook=_unique_pointer_fields)
        committed = gate_reservation.load_reservation(repo / gate_reservation.DEFAULT_CONFIG_REL)
        reserved = committed["reservation"]
        delay = (repo / o["delay_config"]).resolve(strict=True)
        if (set(o) == names and all(type(v) is str and v.strip() for v in o.values())
                and o["schema"] == SCHEMA_REAL_STREAM and os.path.isabs(o["root"])
                and os.path.realpath(o["root"]) == o["root"]
                and not os.path.isabs(o["delay_config"]) and repo in delay.parents and delay.is_file()):
            binding = RealStreamBinding.for_root(
                o["root"], stream_id=o["stream_id"], lineage=o["lineage"],
                root_digests={reserved["dataset_sha256"]},
                settings=RealReleaseSettings(delay, o["primary_arm"], reserved["dataset_sha256"],
                                             reserved["record_count"], committed["config_sha256"],
                                             PC.sha256_bytes(raw)))
    except Exception:                          # its text could quote the file
        binding = None
    if binding is None:
        raise Refused("REAL_BINDING_INVALID")
    return binding


class _LastCheck:
    """Real mode: stdout and stderr both go through one of these, whole lines at a time. A version
    name becomes its staged label until open_name() says that it is released; a noted digest, and
    its first 12 digits, become the label too."""

    NAME = re.compile(r"daily3-[0-9]{8}T[0-9]{12}Z-[0-9a-f]{12}(?:\.json)?")

    def __init__(self):
        self.digests, self.released = {}, set()

    def note(self, version):
        self.note_name(version.version_id, version.sha256, version.manifest_sha256)

    def note_name(self, version_id, sha256, *more):
        for digest in (sha256, *more, sha256[:12]):
            self.digests[digest] = (self.label(version_id), version_id)

    def open_name(self, version):
        self.released.add(version.version_id)

    @staticmethod
    def label(name):
        from utils.staged_label import staged_label
        return staged_label(name)

    def clean(self, text):
        text = self.NAME.sub(lambda m: m[0] if m[0].removesuffix(".json") in self.released
                             else self.label(m[0]), text)
        for digest, (label, version_id) in self.digests.items():
            if version_id not in self.released:
                text = re.sub(digest, label, text, flags=re.IGNORECASE)
        return text

    def clean_notice(self, notice):
        """An owner notice written before the release: the version's label in the place of its name
        and digest. notice_key stays the grader's, so one key still has one notice."""
        out = {k: v for k, v in notice.items()
               if k not in ("grading_version_id", "grading_dataset_sha256")}
        out = json.loads(self.clean(json.dumps(out)))
        return dict(out, notice_key=notice["notice_key"],
                    staged_label=self.label(notice["grading_version_id"]))

    @contextlib.contextmanager
    def on_output(self):
        with contextlib.redirect_stdout(_CheckedLines(self, sys.stdout)) as out, \
                contextlib.redirect_stderr(_CheckedLines(self, sys.stderr)) as err:
            try:
                yield self
            finally:
                out.end()
                err.end()


class _CheckedLines(io.TextIOBase):
    def __init__(self, check, stream):
        self.check, self.stream, self.kept = check, stream, ""

    def writable(self):
        return True

    def write(self, text):
        *lines, self.kept = (self.kept + text).split("\n")
        for line in lines:
            self.stream.write(self.check.clean(line) + "\n")
        return len(text)

    def flush(self):                           # an unfinished line waits: a name could be cut in two
        self.stream.flush()

    def end(self):
        if self.kept:
            self.stream.write(self.check.clean(self.kept))
            self.kept = ""
        self.stream.flush()


def say(msg):
    print(msg, flush=True)


def _key_txt(k):
    return f"{k[0]} {k[1]}"


# ------------------------------------------------------------------ stream and pointers ----
def stream_paths(root):
    r = Path(root).resolve()
    return {"root": r, "current": r / POINTER_MANIFEST_NAME, "candidate": r / CANDIDATE_POINTER_NAME,
            "known": r / OUTCOME_KNOWN_REL, "grades": r / POOL_GRADES_REL,
            "release": r / RELEASE_RECORD_REL, "lock": r / STAGE_LOCK_REL,
            "notices": r / OWNER_NOTICES_REL, "publication": r / RP.PUBLICATION_NAME,
            "ledger": r / "predictions/sealed_pools.jsonl"}


def guard_root(root, stream_id):
    """v1 practice-only guards (no real publication is ever touched)."""
    if not isinstance(stream_id, str) or not STREAM_ID_RE.fullmatch(stream_id):
        raise Refused(f"--stream-id {stream_id!r} does not match {STREAM_ID_RE.pattern}")
    p = stream_paths(root)
    r = p["root"]
    if not r.is_dir():
        raise Refused(f"root {r} is not a directory")
    if r == _REPO or r in _REPO.parents:
        raise Refused(f"root {r} is the repository root or above it; v1 runs practice streams only")
    if (r / LEGACY_ALIAS_NAME).exists():
        raise Refused(f"root {r} holds the legacy alias {LEGACY_ALIAS_NAME} (a real tree); "
                      "v1 runs practice streams only")
    return p


def _isolated_file(path, *, required=False):
    if path.resolve() != path:
        raise Refused("STREAM_ISOLATION")
    try:
        info = path.lstat()
    except FileNotFoundError:
        if required:
            raise
        return
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise Refused("STREAM_ISOLATION")


def _check_version_file(path, *, real=False):
    _isolated_file(path)
    if not STRICT_VERSION_FILE_RE.fullmatch(path.name):
        raise Refused("NOT_A_VERSION_NAME" if real else "STREAM_ISOLATION")


def _own_part(path):
    """The second name that _write_new_file gives a version file for a moment, and leaves there when
    it is killed in that moment: `.<name>.<pid>.part`, in the same folder, on the same file, and no
    third name. Anything else: None."""
    info = path.lstat()
    if stat.S_ISREG(info.st_mode) and info.st_nlink == 2:
        own = re.compile(rf"\.{re.escape(path.name)}\.[0-9]+\.part")
        for f in path.parent.iterdir():
            try:
                if own.fullmatch(f.name) and os.path.samestat(f.lstat(), info):
                    return f
            except FileNotFoundError:                  # its stage has just taken it away
                pass
    return None


def _check_stream_files(p, *, parts, real=False):
    """`parts`, a list, takes the names that _own_part finds."""
    paths = [path for key, path in p.items() if key not in ("root", "ledger")]
    paths += [PC.lock_path(p[key]) for key in ("lock", "known", "grades", "notices")]
    paths.append(PC.lock_path(PC.intake_lock_path(p["known"])))
    for path in paths:
        _isolated_file(path)
    for path in p["root"].iterdir():
        if VERSION_FILENAME_RE.match(path.name):
            part = _own_part(path) if STRICT_VERSION_FILE_RE.fullmatch(path.name) else None
            if part is None:
                _check_version_file(path, real=real)
            else:
                parts.append(part)


def _lineage_ok(lineage, stream_id):
    return isinstance(lineage, str) and re.fullmatch(rf"practice-{re.escape(stream_id)}-L[0-9]{{3}}", lineage)


def read_pointer(path, stream_id):
    """Check the practice lineage in the same manifest snapshot used to verify the target."""
    path = Path(path).absolute()
    role = "candidate" if path.name == CANDIDATE_POINTER_NAME else "release"
    try:
        manifest, digest = _read_pointer_manifest_once(str(path))
    except (DatasetAuthorityError, ValueError, OSError) as exc:
        raise EvidenceFault(f"{role.upper()}_POINTER_INVALID", f"{role} pointer",
                            f"pointer {path.name} does not resolve: {exc}") from exc
    lineage = manifest.get("dataset_lineage_id")
    if not _lineage_ok(lineage, stream_id):
        raise EvidenceFault(f"{role.upper()}_POINTER_INVALID", f"{role} pointer",
                            f"pointer {path.name}: lineage {lineage!r} is not "
                            f"practice-{stream_id}-L<nnn>; v1 runs practice streams only")
    try:
        return _frozen_from_pointer_manifest(str(path), manifest, digest, verify_record_count=True)
    except PointerValidationError as exc:
        raise EvidenceFault(f"{role.upper()}_POINTER_INVALID", f"{role} pointer",
                            f"pointer {path.name} does not resolve: {exc}") from exc
    except (DatasetAuthorityError, ValueError, TypeError, KeyError) as exc:
        raise EvidenceFault(f"{role.upper()}_VERSION_INVALID", f"{role} version file",
                            f"pointer {path.name} does not resolve: {exc}") from exc


def _unique_pointer_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("duplicate pointer field")
        fields[key] = value
    return fields


def _read_real_pointer(path, binding):
    from utils import dataset_publication as publication

    _isolated_file(path, required=True)
    raw = path.read_bytes()
    with io.TextIOWrapper(io.BytesIO(raw)) as text:
        document = json.load(text, object_pairs_hook=_unique_pointer_fields)
    manifest = _validate_pointer_document(str(path), document)
    if any(not key.isascii() for key in manifest):
        raise ValueError("non-ASCII pointer field")
    manifest_sha = PC.sha256_bytes(raw)
    if manifest.get("dataset_lineage_id") != binding.lineage:
        raise Refused("REAL_LINEAGE")
    filename = manifest["filename"]
    if not isinstance(filename, str) or not STRICT_VERSION_FILE_RE.fullmatch(filename):
        raise Refused("NOT_A_VERSION_NAME")
    _isolated_file(path.parent / filename, required=True)
    # Apply U1 to the manifest snapshot already checked for lineage and filename.
    # Its path-based entry point would reopen the pointer before verifying the target.
    publication._require_fields(manifest)
    frozen = _frozen_from_pointer_manifest(str(path), manifest, manifest_sha, verify_record_count=True)
    rows = publication._read_frozen_records(frozen)
    publication._require_endpoints(manifest, rows)
    publication._require_records(rows)
    publication._require_order(rows)
    try:
        publication._require_predecessor(manifest, rows, binding.root_digests, binding.root, frozen.path)
    except publication.PublicationError:
        raise Refused("REAL_LINEAGE_UNPROVEN") from None
    return frozen, rows


def _real_paths(binding, parts):
    """The binding still holds and every stream file is a plain file of the root. `parts` takes the
    second names of a write of ours that is at work now, or was killed."""
    binding.verify_root()
    p = stream_paths(binding.root)
    _check_stream_files(p, real=True, parts=parts)
    return p


def _settle_real_paths(binding):
    """The same, for a caller that holds the stage lock. No stage is at work then, so such a second
    name is what a killed one left: it is taken away."""
    parts = []
    _real_paths(binding, parts)
    for part in parts:
        os.unlink(part)                        # lost in a power cut: the next caller does it again


def _stage_at_work(p):
    """Somebody holds the stage lock now. Asked without waiting; the lock is let go at once."""
    try:
        fd = os.open(PC.lock_path(p["lock"]), os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def _same_config(binding, repo_root):
    """The config again, once a lock is held: the wait for it has no end. Gone: REAL_DISABLED.
    Damaged, or changed in any way: REAL_BINDING_INVALID."""
    if load_real_binding(repo_root) != binding:
        raise Refused("REAL_BINDING_INVALID")


def _require_successor(current, candidate):
    if candidate.predecessor_sha256 != current.sha256:
        raise Refused("REAL_LINEAGE_UNPROVEN")
    if _published_before(candidate.published_utc, current.published_utc):
        raise Refused("REAL_STATUS_INVALID")


def _append_bounds(current_rows, candidate_rows):
    """REV9 5.5: what a real version may add to the released one. Called at the stage, when a file
    left by a crash is taken over, and at the release, each time on the exact rows. Stored order has
    the evening of a date before its midday, so "ends on an evening" is asked in time order."""
    from utils import dataset_publication as publication

    n = len(current_rows)
    new = candidate_rows[n:]
    good = False
    try:
        publication._require_records(new)
        publication._require_order(candidate_rows)
        keys = [PC.draw_key(r) for r in new]
        good = (n > 0 and new and candidate_rows[:n] == current_rows
                and min(k[0] for k in keys) > current_rows[-1]["date"]
                and max(keys, key=PC.time_order_key)[1] == "evening"
                and all(PC.time_order_key(k) >= PC.time_order_key(FIRST_DRAW_KEY) for k in keys))
    except (DatasetAuthorityError, ValueError, TypeError, KeyError, AttributeError):
        good = False
    if not good:
        raise Refused("REAL_LINEAGE_UNPROVEN")
    return keys


def _check_source_decision(p, report, released, keys):
    """The owner's source rules (2026-12-21; utils/draw_source_decide.py), read back from the bound
    stage report; no site is asked. Every added draw has one accepted decision that the rules allow,
    was held when its pages were asked for, and every calendar slot between the last released draw
    and the last added one is added or written down as never drawn."""
    from utils import draw_source_decide as D
    from utils.scraper_config import ConfigError, load_config

    try:
        schedule = load_config(p["root"] / SCRAPER_CONFIG_REL).settings.schedule
    except ConfigError:
        raise Refused("SCRAPER_CONFIG_INVALID") from None
    decided = {}
    for d in report["key_decisions"]:
        decided.setdefault(d["key"], []).append(d)
    never = set(report["never_drawn"])
    not_added = never | set(report["waiting"]) | {x["key"] for x in report["held"] + report["deferred"]}
    waited = {x["key"] for x in report["log"] if x["code"] == D.BACKUPS_AFTER_WAIT}
    reach = min((g["first_date"] for g in report["pages"] if g["source"] == D.SRC_O), default="")

    def deciders(key, text):
        """The sites whose row counts for this draw: the official one alone (rule 2), or lottery.net
        and a second backup (rule 5), before the official pages begin or after the wait (3, 4)."""
        if len(decided.get(text, ())) != 1 or text in not_added:
            return ()
        words = decided[text][0]["sources"]
        if decided[text][0]["code"] != D.ACCEPTED or set(words) != set(D.SOURCES):
            return ()
        if words[D.SRC_O] == D.AGREES:
            return (D.SRC_O,)
        pair = tuple(s for s in D.BACKUPS if words[s] == D.AGREES)
        good = (words[D.SRC_O] in (D.NO_ROW, D.NOT_READ) and D.SRC_NET in pair and len(pair) > 1
                and (key[0] < reach or text in waited))
        return pair if good else ()

    for key in keys:
        # by the time of the page's own request: known_utc can come from an older adopted intent
        asked = [[g["request_time"] for g in report["pages"]
                  if g["source"] == site and g["outcome"] == "read"
                  and g["first_date"] <= key[0] <= g["last_date"]]
                 for site in deciders(key, _key_txt(key))]
        if not asked or not all(asked):
            raise Refused("DRAW_NOT_ACCEPTED")
        if any(max(times) < D.scheduled_epoch(key, schedule) for times in asked):
            raise Refused("DRAW_BEFORE_ITS_TIME")
    slot, last = max(map(PC.draw_key, released), key=D.phys), max(keys, key=D.phys)
    while D.phys(slot) < D.phys(last):
        slot = D.next_slot(slot)
        if slot not in keys and (_key_txt(slot) not in never or _key_txt(slot) in decided):
            raise Refused("SLOT_NOT_WRITTEN_DOWN")


def _check_stage_report(p, path, sha256, keys, run_id, released=None):
    """The one stage report of the run that staged these keys. With the `released` rows its source
    decision is read too. Returns its path under the root."""
    good = False
    try:
        path = Path(path)
        _isolated_file(path, required=True)
        raw = path.read_bytes()
        o = json.loads(raw)
        good = (p["root"] / STAGING_REL in path.parents and PC.sha256_bytes(raw) == sha256
                and o["schema"] == SCHEMA_STAGE_REPORT and type(run_id) is str and run_id
                and o["run_id"] == run_id and o["append"] == [_key_txt(k) for k in keys])
    except (Refused, OSError, ValueError, TypeError, KeyError, RecursionError):
        good = False
    if not good:
        raise Refused("STAGE_REPORT_MISMATCH")
    if released is not None:
        try:
            _check_source_decision(p, o, released, keys)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            raise Refused("STAGE_REPORT_MISMATCH") from None       # a field is missing or not of its kind
    return path.relative_to(p["root"]).as_posix()


LEFT_OVER = "[dry-run] a stage that was killed left a second name of its version file; "


def _real_status(a):
    binding = a.real_binding
    if a.stage or a.release:
        raise Refused("REAL_WRITES_DISABLED")
    if a.source is not None:
        raise Refused("REAL_STATUS_SOURCE")
    if a.backlog or a.owner_approval is not None or a.owner_approval_sha256 is not None:
        raise Refused("REAL_BINDING_MISMATCH")
    if Path(a.root).absolute() != binding.root or a.stream_id != binding.stream_id:
        raise Refused("REAL_BINDING_MISMATCH")
    parts, still = [], []
    p = _real_paths(binding, parts)
    if parts:
        # A second name that stands before and after a moment in which nobody held the stage lock was
        # left by a killed stage. Taking it away is for the next command under the lock, not for a look.
        if _stage_at_work(p):
            raise NotReady("STAGE_AT_WORK")
        _real_paths(binding, still)
        if set(still) - set(parts):
            raise NotReady("STAGE_AT_WORK")
    current, _ = _read_real_pointer(p["current"], binding)
    if not p["candidate"].exists():
        say("[dry-run] verified current; no candidate")
        if still:
            say(LEFT_OVER + "the next stage or --real --release clears it")
        return EXIT_OK
    candidate, _ = _read_real_pointer(p["candidate"], binding)
    if candidate.manifest_sha256 == current.manifest_sha256:
        say("[dry-run] candidate equals current")
    else:
        _require_successor(current, candidate)
        from utils.staged_label import name_for_output

        label = name_for_output(candidate.version_id, None)
        say(f"[dry-run] {label} pending")
    if still:
        say(LEFT_OVER + ("the next stage or --real --release clears it"
                         if candidate.manifest_sha256 == current.manifest_sha256 else
                         "the next --real --release clears it"))
    return EXIT_OK


def _published_before(candidate, current):
    # U1 permits seconds, milliseconds and microseconds. Compare at the
    # precision both timestamps provide.
    def precision(stamp):
        return len(stamp[:-1].partition(".")[2])

    quantum = 10 ** (6 - min(precision(candidate), precision(current)))
    candidate_time, current_time = PC.parse_utc(candidate), PC.parse_utc(current)
    return (candidate_time.replace(microsecond=candidate_time.microsecond // quantum * quantum)
            < current_time.replace(microsecond=current_time.microsecond // quantum * quantum))


def _keys_of(path):
    rows = PC.load_rows(path)
    keys = []
    for r in rows:
        if not isinstance(r, dict) or not PC.valid_target(r.get("date"), r.get("session")):
            raise Refused(f"{Path(path).name}: a row has no valid date/session")
        keys.append((r["date"], r["session"]))
    return rows, keys


def candidate_status(root):
    """Lane A interface (item 6, plan v4 §3.4). Read only. Returns
    {"current": {...}, "candidate": {...} or None, "pending": bool, "pending_keys": [[date, session]],
     "candidate_pointer": abs path, "current_pointer": abs path}
    where each {...} is {version_id, sha256, published_utc, dataset_lineage_id, predecessor_sha256,
    last_draw}. pending = a candidate exists whose sha256 differs from the release pointer's.
    Raises DatasetAuthorityError if a pointer does not resolve. No value is returned."""
    p = stream_paths(root)

    def ident(fd):
        return {"version_id": fd.version_id, "sha256": fd.sha256, "published_utc": fd.published_utc,
                "dataset_lineage_id": fd.dataset_lineage_id,
                "predecessor_sha256": fd.predecessor_sha256, "last_draw": fd.last_draw}

    cur = resolve_pointer(str(p["current"]))
    cand = resolve_pointer(str(p["candidate"])) if p["candidate"].exists() else None
    pending = cand is not None and cand.sha256 != cur.sha256
    pk = []
    if pending:
        have = {PC.draw_key(r) for r in PC.load_rows(cur.path)}
        pk = sorted((PC.draw_key(r) for r in PC.load_rows(cand.path) if PC.draw_key(r) not in have),
                    key=PC.time_order_key)
    return {"current": ident(cur), "candidate": ident(cand) if cand else None, "pending": pending,
            "pending_keys": [list(k) for k in pk], "candidate_pointer": str(p["candidate"]),
            "current_pointer": str(p["current"])}


# ------------------------------------------------------------------------- durable I/O ----
def _write_new_file(final, data):
    """temp, fsync, os.link (fails if final exists: no clobber), unlink temp, directory fsync."""
    final = Path(final)
    tmp = final.with_name(f".{final.name}.{os.getpid()}.part")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, final)
    finally:
        os.unlink(tmp)
    PC._fsync_dir_strict(final)


def _replace_file(final, data):
    """temp, fsync, os.replace (atomic), directory fsync."""
    final = Path(final)
    tmp = final.with_name(f".{final.name}.{os.getpid()}.part")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)
    PC._fsync_dir_strict(final)


def _append_line(path, obj):
    """One JSON line: close a torn tail, one write, fsync, directory fsync (caller holds the
    stage lock)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    PC.close_open_tail(path)
    line = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    with open(path, "ab") as f:
        f.write(line + b"\n")
        f.flush()
        os.fsync(f.fileno())
    PC._fsync_dir_strict(path)


def _release_lines(path):
    closed, _tail = PC._jsonl_closed_lines(path)
    out = []
    for _n, line in closed:
        try:
            o = json.loads(line.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(o, dict) and o.get("schema") == SCHEMA_RELEASE:
            out.append(o)
    return out


def _stamp(t):
    """parse_utc datetime -> (version filename stamp YYYYMMDDThhmmssffffff, published_utc text)."""
    return t.strftime("%Y%m%dT%H%M%S%f"), t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ------------------------------------------------------------------------------ vault ----
def _vault_path(source, root):
    if not isinstance(source, str) or not source.startswith("vault:") or len(source) <= 6:
        raise Refused("--source must be vault:<path> (v1 is practice only; the real fetcher is 6-P2)")
    vp = Path(source[6:]).resolve()
    r = Path(root).resolve()
    if vp == r or r in vp.parents:
        raise Refused("the vault must sit outside the stream root (the grader reads the root)")
    return vp


def _vault_reader(vault, last_key):
    """read_keys for outcome_known_intake: open the vault, take the earliest draw after
    last_key. Returns ([key], row) or ([], None). Errors name counts only, never a value."""
    def read_keys():
        rows = PC.load_rows(vault)
        later = []
        for i, r in enumerate(rows):
            if not isinstance(r, dict) or not PC.valid_target(r.get("date"), r.get("session")) \
                    or "draw" not in r:
                raise ValueError(f"vault row {i} has no valid date/session/draw")
            k = PC.draw_key(r)
            if last_key is None or PC.time_order_key(k) > PC.time_order_key(last_key):
                later.append((PC.time_order_key(k), k, r))
        if not later:
            return [], None
        later.sort(key=lambda x: x[0])
        if len(later) > 1 and later[0][0] == later[1][0]:
            raise ValueError("the vault holds the next draw key twice")
        _o, k, r = later[0]
        return [k], {"date": r["date"], "session": r["session"], "draw": r["draw"]}
    return read_keys


# ------------------------------------------------------------------------------ modes ----
def do_dry_run(a):
    p = guard_root(a.root, a.stream_id)
    cur = read_pointer(p["current"], a.stream_id)
    _rows, ckeys = _keys_of(cur.path)
    last = max(ckeys, key=PC.time_order_key) if ckeys else None
    say(f"[dry-run] stream {a.stream_id}: released version {cur.version_id}, "
        f"{len(ckeys)} draws, frontier {_key_txt(last) if last else '-'}")
    if not p["candidate"].exists():
        try:
            pending = _load_wait_policy(a) and _waiting_receipts(a, p, cur)
        except (ValueError, OSError, Refused):
            pending = None
        if pending:
            say("[dry-run] candidate pointer is missing for a waiting draw; --stage would intake it again")
        else:
            say("[dry-run] no candidate pointer; --stage would intake the next draw after the frontier")
        return EXIT_OK
    cand = read_pointer(p["candidate"], a.stream_id)
    if cand.sha256 == cur.sha256:
        say("[dry-run] candidate equals the release; --stage would intake the next draw")
        return EXIT_OK
    try:
        policy = _load_wait_policy(a)
        _policy_delay(a, policy)
        publication = _publication_state(a, p, cur, policy, cand=cand)
        clock = _publication_clock(a, p, cur, cand, *publication, write=False) if publication else None
        info = _release_checks(a, p, cur, cand, policy=policy if clock else None, clock=clock)
        if info["hard"]:
            raise Refused("release blocked by grade or seal evidence")
        if set(info["waiting"]) != set(info["timeouts"]):
            raise NotReady("grade still waiting")
        say(f"[dry-run] candidate {cand.version_id} is ready: --release would release "
            f"{len(info['keys'])} draw(s): {', '.join(_key_txt(k) for k in info['keys'])}"
            + (f"; {len(info['seal_damaged'])} seal-damaged key(s) as not counted, with the owner "
               "notice" if info["seal_damaged"] else ""))
    except (NotReady, Refused) as e:
        say(f"[dry-run] candidate {cand.version_id} is pending and not ready: {e}")
    return EXIT_OK


def _version_of(rows, stamp):
    """(body, sha256, version_id, filename) of a version file holding `rows`."""
    body = json.dumps(rows, separators=(",", ":")).encode("ascii")
    sha = PC.sha256_bytes(body)
    version_id = f"daily3-{stamp}Z-{sha[:12]}"
    filename = version_id + ".json"
    if not VERSION_FILENAME_RE.match(filename):
        raise Refused(f"version name {filename} fails the schema §2 grammar")
    return body, sha, version_id, filename


def _write_candidate(p, cur, filename, body, count, first, last, published, notes):
    """The candidate pointer for a version file that is on disk."""
    manifest = {
        "manifest_schema_version": 1, "version_id": filename[:-5], "filename": filename,
        "sha256": PC.sha256_bytes(body), "size_bytes": len(body), "record_count": count,
        "first_draw": {"date": first[0], "session": first[1]},
        "last_draw": {"date": last[0], "session": last[1]},
        "published_utc": published, "dataset_lineage_id": cur.dataset_lineage_id,
        "predecessor_sha256": cur.sha256,
        "notes": notes,
    }
    _replace_file(p["candidate"], (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("ascii"))


def do_stage(a):
    p = guard_root(a.root, a.stream_id)
    vault = _vault_path(a.source, p["root"])
    policy = _release_context(a, p)
    cur = None
    try:
        cur = read_pointer(p["current"], a.stream_id)
    except EvidenceFault as fault:
        if policy:
            _fault_notice(a, p, cur, fault, policy=policy)
        raise
    with PC.file_lock(p["lock"]):
        cur = read_pointer(p["current"], a.stream_id)
        # Finish an already-moved release even if the delay cannot be loaded for this intake.
        reconciled = _reconcile_release_record(p, cur)
        try:
            _policy_delay(a, policy, stage=True)
            publication = _prepare_stage(a, p, cur, policy)
        except EvidenceFault as fault:
            if policy:
                _fault_notice(a, p, cur, fault, policy=policy)
            raise
        rows, ckeys = _keys_of(cur.path)
        last = max(ckeys, key=PC.time_order_key) if ckeys else None
        # write-ahead: t_req, intent, vault read, known line, fsync -- all inside the intake
        info, row = PC.outcome_known_intake(p["known"], _vault_reader(vault, last),
                                            source=f"practice:{a.stream_id}")
        if not info["keys_read"]:
            say(f"[stage] the vault holds no draw after {_key_txt(last) if last else '-'}; "
                f"nothing staged{' (release record of ' + cur.version_id + ' recovered)' if reconciled else ''}")
            return EXIT_OK
        key = info["keys_read"][0]
        if key in set(ckeys):
            raise Refused(f"the vault's next key {_key_txt(key)} is already released")
        # only now may a value-bearing byte reach disk
        pub_t = PC.parse_utc(PC.utc_now_z())
        known_t = PC.parse_utc(info["known_utc"])
        prev_pub = PC.parse_utc(cur.published_utc)
        if pub_t < known_t or (prev_pub is not None and pub_t <= prev_pub):
            raise Refused("the clock is behind the known time or the released version; nothing "
                          "value-bearing was written")
        stamp, published = _stamp(pub_t)
        body, sha, version_id, filename = _version_of(rows + [row], stamp)
        version_path = p["root"] / filename
        if not (publication and version_path.is_file() and version_path.read_bytes() == body):
            _write_new_file(version_path, body)
        keys_all = ckeys + [key]
        first = min(keys_all, key=PC.time_order_key)
        _write_candidate(p, cur, filename, body, len(rows) + 1, first, key, published,
                         {"k3_stage_run_id": info["run_id"], "source": f"practice:{a.stream_id}",
                          "outcome_known_utc": info["known_utc"], **_wait_marks(publication)})
        chk = read_pointer(p["candidate"], a.stream_id)
        if chk.sha256 != sha:
            raise Refused("the candidate pointer does not resolve to the version just written")
        _start_clock(a, p, cur, chk, policy, publication)
    if reconciled:
        say(f"[stage] recovered the release record of {cur.version_id} before staging")
    say(f"[stage] staged {_key_txt(key)} as candidate {version_id} (known_utc {info['known_utc']}"
        f"{', adopted ' + str(len(info['adopted'])) + ' open intake(s)' if info['adopted'] else ''}); "
        f"grade it with --dataset-pointer {p['candidate']}")
    return EXIT_OK


def _prepare_stage(a, p, cur, policy):
    if p["candidate"].exists():
        cand = read_pointer(p["candidate"], a.stream_id)
        if cand.sha256 != cur.sha256:
            publication = _publication_state(a, p, cur, policy, cand=cand)
            if publication:
                _publication_clock(a, p, cur, cand, *publication, write=True)
            raise NotReady(f"candidate {cand.version_id} is not released yet; grade it and run "
                           "--release before staging the next draw")
    return _open_publication(a, p, cur, policy)


def _open_publication(a, p, cur, policy):
    """The publication record of a stream whose next stage runs under the wait policy, or None."""
    publication = _publication_state(a, p, cur, policy)
    if publication and publication[1] and not publication[2]:
        _save_publication(p, publication[0])
    return publication


def _wait_marks(publication):
    """What a candidate pointer carries when its wait is timed."""
    return {"release_wait": True, "release_wait_arm": publication[0]["primary_arm"]} if publication else {}


def _start_clock(a, p, cur, cand, policy, publication):
    """The first publication receipt of the candidate just written (caller holds the stage lock)."""
    if publication:
        try:
            _publication_clock(a, p, cur, cand, *publication, write=True)
        except EvidenceFault as fault:
            _fault_notice(a, p, cur, fault, policy=policy, cand=cand)
            raise


class _Waits(NotReady):
    """The real stage cannot run now; nothing was written."""


@dataclass(frozen=True)
class RealStageResult:
    """status: STAGED, NO_CHANGE, WAITS or REFUSED (the scraper's StageResult). version_id is for
    the caller's memory only. code: a fixed word, never a name or a value."""

    status: str
    version_id: object = field(default=None, repr=False)
    code: object = None


class RealStager:
    """The real stage: the scraper's one door (Env.stager). It moves no release pointer, makes no
    fetch and no intake, and changes no version file. No exception leaves stage()."""

    def __init__(self, repo_root=None):
        self.repo = _REPO if repo_root is None else Path(repo_root)

    def stage(self, req):
        with _LastCheck().on_output() as check:
            try:
                status, version = self._stage(req, check)
                if status == "STAGED":
                    say(f"[stage] staged {check.label(version)}")
                    return RealStageResult(status, version, status)
                say("[stage] this version is the candidate already; nothing written")
                return RealStageResult(status, None, status)
            except NotReady as e:
                status, text = "WAITS", str(e)
                print(f"NOT READY: {text}", file=sys.stderr, flush=True)
            except Refused as e:
                status, text = "REFUSED", str(e)
                print(f"REFUSED: {text}", file=sys.stderr, flush=True)
            except Exception:                  # its text can name a staged file or quote a row
                status, text = "REFUSED", "REAL_STATUS_INVALID"
                print("REFUSED: REAL_STATUS_INVALID", file=sys.stderr, flush=True)
            return RealStageResult(status, None, text if re.fullmatch(r"[A-Z_]+", text)
                                   else "REAL_STATUS_INVALID")

    def _stage(self, req, check):
        from utils.scraper_guards import CLEAR

        binding = load_real_binding(self.repo)
        if Path(req.root).absolute() != binding.root:
            raise Refused("REAL_BINDING_MISMATCH")
        if req.new_lineage is not None:
            raise Refused("REAL_LINEAGE")             # a root is not staged here

        def read(path):
            frozen, rows = _read_real_pointer(path, binding)
            check.note(frozen)
            return frozen, rows

        new = [dict(r) for r in req.rows]
        read(_real_paths(binding, [])["current"])      # refuse before the lock file is created
        p = stream_paths(binding.root)
        keys = [(r.get("date"), r.get("session")) for r in new]
        report = _check_stage_report(p, req.stage_report_path, req.stage_report_sha256, keys,
                                     req.run_id)
        with PC.file_lock(p["lock"]):
            _same_config(binding, self.repo)
            _settle_real_paths(binding)
            cur, rows = read(p["current"])
            if req.base_sha256 != cur.sha256 or req.base_version_id != cur.version_id:
                raise Refused("REAL_LINEAGE_UNPROVEN")
            keys = _append_bounds(rows, rows + new)
            # again under the lock, now with the decision: also for a file left by a crash (below)
            _check_stage_report(p, req.stage_report_path, req.stage_report_sha256, keys, req.run_id,
                                rows)
            new = [{"date": r["date"], "session": r["session"], "draw": r["draw"]} for r in new]
            now = PC.parse_utc(PC.utc_now_z())
            stamp, published = _stamp(now)
            body, sha, version_id, filename = _version_of(rows + new, stamp)
            check.note_name(version_id, sha)
            if p["candidate"].exists():
                cand, _ = read(p["candidate"])
                if cand.sha256 == sha:
                    return "NO_CHANGE", None
                if cand.sha256 != cur.sha256:
                    raise _Waits("CANDIDATE_NOT_RELEASED")
            # the practice checks in the practice order: the released version's own record first
            if _reconcile_release_record(p, cur):
                check.open_name(cur)
                say(f"[stage] recovered the release record of {cur.version_id} before staging")
            known = _require_known(p, keys)
            known_t, before = PC.parse_utc(req.known_utc), PC.parse_utc(cur.published_utc)
            if now < max([known_t, *known]) or now <= before:
                raise Refused("the clock is behind the known time or the released version; nothing "
                              "value-bearing was written")
            left = self._left_by_a_crash(p, rows, sha, max(known), before)
            known_text = req.known_utc
            if left is not None:
                filename, published = left
                version_id, known_text = filename[:-5], _stamp(max(known))[1]
            elif any(check.label(f.name) == check.label(filename) for f in p["root"].iterdir()
                     if STRICT_VERSION_FILE_RE.fullmatch(f.name)):
                raise Refused("LABEL_IN_USE")          # row B201
            if req.image_look() != CLEAR:
                raise _Waits("IMAGE_RUNNING_OR_NOT_KNOWN")
            # item 24: from the second release on, a waiting real draw is timed. The first is the owner's
            wait = SimpleNamespace(stream_id=binding.stream_id, primary_arm=binding.settings.primary_arm)
            policy = _release_context(wait, p, cur) if _has_released(p) else None
            publication = _open_publication(wait, p, cur, policy)
            if left is None:
                _write_new_file(p["root"] / filename, body)
            marks = _wait_marks(publication)
            if marks and left is not None:      # nobody could grade it before this pointer is there
                marks["release_wait_from"] = PC.utc_now_z()
            _write_candidate(p, cur, filename, body, len(rows) + len(new), PC.draw_key(rows[0]),
                             PC.draw_key(new[-1]), published,
                             {"source": f"fetch:{req.run_id}", "outcome_known_utc": known_text,
                              "stage_report_sha256": req.stage_report_sha256,
                              "stage_report_path": report, **marks})
            chk = read(p["candidate"])[0]
            if chk.sha256 != sha:
                raise Refused("REAL_STATUS_INVALID")
            _start_clock(wait, p, cur, chk, policy, publication)
        return "STAGED", version_id

    @staticmethod
    def _left_by_a_crash(p, rows, sha, earliest, before):
        """(filename, published_utc) of a version file with exactly these bytes that a crash left
        before the pointer moved. Its own time stamp must fit: not before the draws were known, and
        after the released version. No pointer names it (the caller has looked at both)."""
        for f in sorted(p["root"].iterdir(), reverse=True):
            name = STRICT_VERSION_FILE_RE.fullmatch(f.name)
            if name is None or name[2] != sha[:12]:
                continue
            _isolated_file(f, required=True)
            raw = f.read_bytes()
            t = datetime.strptime(name[1], "%Y%m%dT%H%M%S%f").replace(tzinfo=timezone.utc)
            if PC.sha256_bytes(raw) == sha and t >= earliest and t > before:
                _append_bounds(rows, json.loads(raw))
                return f.name, _stamp(t)[1]
        return None


def _load_delay(path, *, stage=False):
    role = "delay settings file"
    if not path:
        option = "--stage with release wait enabled" if stage else "--release"
        raise EvidenceFault("RELEASE_DELAY_INVALID", role,
                            f"{option} needs --delay-config <file> (the stream's committed delay)")
    raw = Path(path).read_bytes()
    try:
        o = json.loads(raw.decode("ascii"))
    except ValueError as exc:
        raise EvidenceFault("RELEASE_DELAY_INVALID", role, f"delay config {path}: not JSON ({exc})") from exc
    seconds = o.get("release_delay_seconds") if isinstance(o, dict) else None
    if not PC._is_int(seconds) or seconds < 0 or o.get("schema") != SCHEMA_DELAY:
        raise EvidenceFault("RELEASE_DELAY_INVALID", role,
                            f"delay config {path}: needs schema {SCHEMA_DELAY} and an int "
                            "release_delay_seconds >= 0")
    return seconds, PC.sha256_bytes(raw)


def _load_wait_policy(a):
    explicit = getattr(a, "release_wait_config", None)
    path = Path(explicit or _REPO / "configs/release_wait.json")
    if not RP.regular_file(path):
        if explicit:
            raise EvidenceFault("RELEASE_WAIT_SETTINGS_MISSING", "release-wait settings file",
                                f"release wait policy {path.name} does not exist")
        return None
    raw = path.read_bytes()
    try:
        o = json.loads(raw)
    except ValueError:
        raise Refused(f"release wait policy {path.name} is not readable JSON") from None
    if not isinstance(o, dict) or o.get("schema") != SCHEMA_WAIT or type(o.get("enabled")) is not bool:
        raise Refused(f"release wait policy {path.name} has an invalid schema or enabled switch")
    if not o["enabled"]:
        return None
    notice, release = o.get("notice_after_seconds"), o.get("release_after_seconds")
    if not PC._is_int(notice) or not PC._is_int(release) or not 0 < notice < release:
        raise Refused(f"release wait policy {path.name} requires positive seconds, with notice before timeout")
    return {"notice": notice, "timeout": release, "sha256": PC.sha256_bytes(raw)}


def _policy_delay(a, policy, *, stage=False):
    if policy:
        role = "delay settings file"
        try:
            delay, _ = _load_delay(a.delay_config, stage=stage)
        except OSError as exc:
            raise EvidenceFault("RELEASE_DELAY_INVALID", role, f"{type(exc).__name__}: {exc}") from exc
        if delay > policy["timeout"]:
            raise EvidenceFault("RELEASE_DELAY_EXCEEDS_TIMEOUT", "delay settings file",
                                "ordinary release delay exceeds the release wait timeout")


def _known_clock_records(path):
    if not RP.regular_file(path):
        return
    closed, _tail = PC._jsonl_closed_lines(path)
    for _, line in closed:
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(row, dict):
            yield row


def _waiting_receipts(a, p, cur):
    doc = RP.read_publications(p["publication"], a.stream_id, cur.dataset_lineage_id)
    released = set(_keys_of(cur.path)[1])
    return {tuple(k.split("/")): receipt for k, receipt in doc["receipts"].items()
            if tuple(k.split("/")) not in released}


def _fault_notice(a, p, cur, fault, *, policy=None, cand=None, key=None):
    fault.told = True
    lineage = cur.dataset_lineage_id if cur else None
    pending = {}
    if cur:
        try:
            pending = _waiting_receipts(a, p, cur)
        except (ValueError, OSError, Refused):
            pass
    targets = {k: r["version_id"] for k, r in pending.items()}
    try:
        ptr = read_pointer_manifest(str(p["candidate"]))
        if not cur or ptr["sha256"] != cur.sha256:
            date, session = PC.draw_key(ptr["last_draw"])
            if PC.valid_target(date, session):
                targets[(date, session)] = ptr["version_id"]
            if not lineage and _lineage_ok(ptr.get("dataset_lineage_id"), a.stream_id):
                lineage = ptr["dataset_lineage_id"]
    except (DatasetAuthorityError, ValueError, OSError, TypeError, KeyError, AttributeError):
        pass
    if cand is not None and key is not None:
        targets[key] = cand.version_id
    code = "RELEASE_CLOCK_FAULT" if isinstance(fault, ClockFault) else "RELEASE_EVIDENCE_FAULT"
    for target in ([key] if key is not None else sorted(targets) or [None]):
        try:
            label = staged_label(targets.get(target))
        except ValueError:
            label = None
        RP.write_notice(p["notices"], code, stream=a.stream_id, lineage=lineage, now=PC.utc_now_z(),
                        key=target, reason_code=fault.reason_code, file_role=fault.file_role,
                        staged_label=label)
    if pending and policy and fault.file_role != "owner notice log":
        _tell_hard_hold(a, p, cur, pending, policy, fault.reason_code)


def _release_context(a, p, cur=None):
    try:
        return _load_wait_policy(a)
    except (ValueError, OSError, RecursionError, Refused) as exc:
        if cur is None:
            try:
                cur = read_pointer(p["current"], a.stream_id)
            except Refused:
                pass
        fault = exc if isinstance(exc, EvidenceFault) else EvidenceFault(
            "RELEASE_WAIT_SETTINGS_INVALID", "release-wait settings file", str(exc))
        _fault_notice(a, p, cur, fault)
        if isinstance(exc, EvidenceFault):
            raise
        return None


def _publication_state(a, p, cur, policy, *, cand=None):
    if not policy:
        return None
    path = p["publication"]
    empty = dict(schema=RP.PUBLICATION_SCHEMA, active=False, stream_id=a.stream_id,
                 dataset_lineage_id=cur.dataset_lineage_id, receipts={})
    try:
        exists = RP.regular_file(path)
        doc = RP.read_publications(path, a.stream_id, cur.dataset_lineage_id) if exists else empty
        damaged = False
    except (RP.EvidenceError, OSError):
        exists, doc, damaged = False, empty, True
    notes = {}
    if cand:
        notes = json.loads(_verified_candidate_bytes(p, cand)).get("notes")
        notes = notes if isinstance(notes, dict) else {}
        marked = notes.get("release_wait") is True
        released = {"/".join(k) for k in _keys_of(cur.path)[1]}
        pending = bool(doc["receipts"].keys() - released)
        if not marked and notes.get("k3_stage_run_id") and not pending:
            return None  # This candidate was staged with the switch off.
        earlier = not pending and _earlier_version(p, cur, cand)
        if not doc["active"] and not (marked or damaged or earlier):
            return None  # First activation with an outstanding legacy candidate.
        recover = not pending and (not exists or marked or earlier)
    else:
        recover = not exists and any(
            VERSION_FILENAME_RE.fullmatch(x.name) and x.name[7:28] > cur.version_id[7:28]
            for x in p["root"].iterdir())
    activate = not doc["active"]
    if activate:
        arm = notes.get("release_wait_arm", a.primary_arm)
        if not isinstance(arm, str) or not arm.strip():
            raise Refused("activating release wait needs the declared --primary-arm")
        doc.update(active=True, primary_arm=arm)
    return doc, activate, recover, damaged


def _earlier_version(p, cur, cand):
    return any(VERSION_FILENAME_RE.fullmatch(path.name) and
               cur.version_id[7:28] < path.name[7:28] < cand.version_id[7:28]
               for path in p["root"].iterdir())


def _save_publication(p, doc):
    try:
        if not p["publication"].is_dir():
            _replace_file(p["publication"], (PC.canonical_json(doc) + "\n").encode("ascii"))
            return True
    except OSError as exc:
        raise EvidenceFault("PUBLICATION_WRITE_FAILED", "publication record", str(exc)) from exc
    return False


def _verified_candidate_bytes(p, cand):
    with _file_evidence("CANDIDATE_POINTER_INVALID", "candidate pointer"):
        data = p["candidate"].read_bytes()
    if PC.sha256_bytes(data) != cand.manifest_sha256:
        raise EvidenceFault("CANDIDATE_POINTER_CHANGED", "candidate pointer",
                            "candidate pointer changed after verification")
    return data


def _publication_clock(a, p, cur, cand, doc, activate, recover, damaged, *, write):
    keys = _candidate_keys(cur, cand)
    pub = PC.parse_utc(cand.published_utc)
    notes = json.loads(_verified_candidate_bytes(p, cand)).get("notes")
    # a version file that a kill left behind is older than its pointer: the pointer says from when
    start = PC.parse_utc(notes.get("release_wait_from", cand.published_utc)) if isinstance(notes, dict) else pub
    if (pub is None or not cand.version_id.startswith("daily3-" + _stamp(pub)[0] + "Z-")
            or start is None or start < pub):
        raise EvidenceFault("CANDIDATE_PUBLICATION_TIME_INVALID", "candidate pointer",
                            "candidate publication time does not match its version stamp")
    released = set(_keys_of(cur.path)[1])
    pending = {tuple(k.split("/")) for k in doc["receipts"]} - released
    if pending and pending != set(keys):
        raise EvidenceFault("CANDIDATE_KEYS_CHANGED", "candidate version file",
                            "replacement changes the keys in the first publication receipt")
    originals = {}
    replacement_rows = None

    def verify_replacement(first, key):
        nonlocal replacement_rows
        version = first["version_id"]
        if version not in originals:
            try:
                old_file = p["root"] / (version + ".json")
                if old_file.resolve().parent != p["root"] or not RP.regular_file(old_file):
                    raise ValueError
                first_pub = RP.version_time(version)
                if first_pub > pub:
                    raise ValueError
                raw = old_file.read_bytes()
                if PC.sha256_bytes(raw) != first["dataset_sha256"]:
                    raise ValueError
                originals[version] = {PC.draw_key(row): row for row in json.loads(raw)}
            except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
                raise EvidenceFault("FIRST_PUBLICATION_CONFLICT", "publication record",
                                    "replacement cannot verify the first publication") from None
        if replacement_rows is None:
            replacement_rows = {PC.draw_key(r): r for r in PC.load_rows(cand.path)}
        if originals[version].get(key) != replacement_rows[key]:
            raise EvidenceFault("CANDIDATE_DRAW_CHANGED", "candidate version file",
                                "replacement changes the draw in the first publication receipt")

    known = PC.OutcomeKnown(p["known"]) if recover else None
    clock, recovered = {}, {}
    for key in keys:
        receipt = {"published_utc": cand.published_utc, "version_id": cand.version_id,
                   "dataset_sha256": cand.sha256}
        if start > pub:
            receipt.update(published_utc=_stamp(start)[1], clock_source="pointer")
        if recover:
            intake = known.known(key)
            if intake is None:
                at = PC.parse_utc(PC.utc_now_z())
                source = "loss"
            else:
                at, source = intake, "intake"
            # Intake is recorded before publication. A loss can never make the clock older
            # than the publication we can still verify, including an outside replacement.
            receipt.update(published_utc=_stamp(max(start, at))[1], clock_source=source)
            recovered[key] = source
        with _file_evidence("PUBLICATION_RECEIPT_INVALID", "publication record"):
            clock[key] = RP.record_publication(doc, key, receipt, verify_replacement)
    if write:
        with _file_evidence("CANDIDATE_POINTER_UNREADABLE", "candidate pointer"):
            PC._fsync_file_strict(p["candidate"])
            PC._fsync_dir_strict(p["candidate"])
        for key, source in recovered.items():
            reason = "PUBLICATION_RECOVERED_FROM_INTAKE" if source == "intake" else "PUBLICATION_CLOCK_RESTARTED"
            _fault_notice(a, p, cur, EvidenceFault(reason, "publication record", ""), cand=cand, key=key)
            if source == "loss":
                _fault_notice(a, p, cur, EvidenceFault("INTAKE_RECEIPT_MISSING", "intake log", ""),
                              cand=cand, key=key)
        if damaged and not recover:
            _fault_notice(a, p, cur, EvidenceFault(
                "PUBLICATION_RECORD_DAMAGED", "publication record", ""), cand=cand)
        if activate or not pending:
            if not _save_publication(p, doc) and "loss" in recovered.values():
                # A restarted clock must survive this call before it can expire.
                raise EvidenceFault("PUBLICATION_WRITE_FAILED", "publication record",
                                    "cannot save the restarted publication clock")
        else:
            with _file_evidence("PUBLICATION_READ_FAILED", "publication record"):
                PC._fsync_file_strict(p["publication"])
                PC._fsync_dir_strict(p["publication"])
    return clock


def _candidate_keys(cur, cand):
    if cand.dataset_lineage_id != cur.dataset_lineage_id or cand.predecessor_sha256 != cur.sha256:
        raise EvidenceFault("CANDIDATE_SUCCESSOR_INVALID", "candidate pointer",
                            f"candidate {cand.version_id} is not the same-lineage successor of the "
                            f"release {cur.version_id}")
    crow, ckeys = _keys_of(cur.path)
    nrow, nkeys = _keys_of(cand.path)
    by = {PC.draw_key(r): r for r in nrow}
    if len(by) != len(nrow) or any(by.get(PC.draw_key(r)) != r for r in crow):
        raise EvidenceFault("CANDIDATE_HISTORY_CHANGED", "candidate version file",
                            f"candidate {cand.version_id} does not keep every released row unchanged")
    new = sorted(set(nkeys) - set(ckeys), key=PC.time_order_key)
    if not new:
        raise EvidenceFault("CANDIDATE_ADDS_NO_DRAW", "candidate version file",
                            f"candidate {cand.version_id} adds no draw")
    return new


def _check_clock(p, now, cand, clock, entries, receipts):
    stamps = {
        ("CLOCK_BEHIND_CANDIDATE", "candidate version file"): [PC.parse_utc(cand.published_utc)],
        ("CLOCK_BEHIND_PUBLICATION", "publication record"): [
            PC.parse_utc(r["published_utc"]) for r in clock.values()],
        ("CLOCK_BEHIND_SEAL_RECEIPTS", "seal receipts"): [PC.parse_utc(t) for t in receipts.values()],
        ("CLOCK_BEHIND_LEDGER", "ledger"): [
            PC.parse_utc(entry[2].get("generated_at_utc")) for entry in entries if entry[2] is not None],
        ("CLOCK_BEHIND_INTAKE", "intake log"): [],
        ("CLOCK_BEHIND_RELEASE", "release record"): [
            PC._release_line_stamp(row) for row in _release_lines(p["release"])],
    }
    try:
        for row in _known_clock_records(p["known"]):
            field = {PC.SCHEMA_OUTCOME_KNOWN: "known_utc",
                     PC.SCHEMA_OUTCOME_KNOWN_INTENT: "t_req"}.get(row.get("schema"))
            if field:
                stamps[("CLOCK_BEHIND_INTAKE", "intake log")].append(PC.parse_utc(row.get(field)))
    except (OSError, RP.EvidenceError):
        if not all(r.get("clock_source") == "loss" for r in clock.values()):
            raise EvidenceFault("INTAKE_LOG_UNREADABLE", "intake log", "outcome-known log cannot be read")
    for (reason, role), times in stamps.items():
        if any(t is not None and now < t for t in times):
            raise ClockFault(reason, role, f"UTC is earlier than a timestamp in the {role}")


def _wait_notice(a, p, cur, receipt, key, reason, *, require_existing=False):
    try:
        return RP.write_notice(
            p["notices"], "RELEASE_WAITING", stream=a.stream_id, lineage=cur.dataset_lineage_id,
            now=PC.utc_now_z(), key=key, require_existing=require_existing, wait_reason=reason,
            first_published_utc=receipt["published_utc"], staged_label=staged_label(receipt["version_id"]),
            message="The candidate draw is still waiting for release.")
    except FileNotFoundError:
        raise  # Pending recovery may not recreate its original notice.
    except OSError as exc:
        raise EvidenceFault("WAITING_NOTICE_INVALID", "owner notice log", str(exc)) from exc


def _tell_hard_hold(a, p, cur, clock, policy, reason):
    now = PC.parse_utc(PC.utc_now_z())
    for key, receipt in clock.items():
        if (now - PC.parse_utc(receipt["published_utc"])).total_seconds() >= policy["notice"]:
            _wait_notice(a, p, cur, receipt, key, reason)


# row B133: which governing grade states let a key be released. Owner 2026-12-10 19:33 (seal
# damaged): "The release does not wait. Write me the notice, release the draw as not counted, and
# carry on." PENDING, ERROR_STALE, ERROR_SEAL_UNPROVEN, an unknown state or no governing grade:
# not ready (the row's "release refuses"; no later ruling covers them).
RELEASE_STATES = (PC.GRADED_HIT, PC.GRADED_MISS, PC.ABSTAINED, PC.ERROR_NOT_FROZEN,
                  PC.ERROR_TARGET_MISMATCH, PC.ERROR_VALUE, PC.ERROR_MISSING)
RELEASE_WITH_NOTICE = (PC.ERROR_SEAL_DAMAGED, PC.ERROR_MALFORMED)



def _require_known(p, new, can_restart=frozenset()):
    """Every new key has an outcome-known line. Returns the times. A key of `can_restart` (item 24:
    its receipts were lost and its clock was started again) may have none: its time is None."""
    known = PC.OutcomeKnown(p["known"])
    if known.error and can_restart != set(new):
        raise EvidenceFault("INTAKE_LOG_UNREADABLE", "intake log",
                            f"outcome-known log cannot be read ({known.error[:120]})")
    nk = [k for k in new if known.known(k) is None and k not in can_restart]
    if nk:
        raise EvidenceFault("INTAKE_RECEIPT_MISSING", "intake log",
                            f"no outcome-known line for {', '.join(_key_txt(k) for k in nk)} "
                            "(the intake order cannot be shown)")
    return [known.known(k) for k in new]


def _release_checks(a, p, cur, cand, *, policy=None, clock=None):
    """Every check of --release; raises Refused or NotReady; returns the release facts."""
    if not (a.primary_arm or "").strip():
        # B133 fix round 2 (owner 2026-12-19 10:41 PM item 12, attack s443a A8): an arm that is
        # empty or only whitespace is refused like no arm.
        # B133 fix round 1 (attack F5; owner 2026-12-19 answer 5): Chapter 13 grades the declared
        # primary arm only (--sealed-arm), so with no arm named another arm's unreceipted line
        # has no target-level grade and could never settle: the release would wait for ever
        raise Refused("--release needs --primary-arm <arm> (the arm Chapter 13 grades with "
                      "--sealed-arm): without it another arm's grade lines, which Chapter 13 does "
                      "not settle, would hold the release for ever (row B133, owner 2026-12-19)")
    new = _candidate_keys(cur, cand)
    can_restart = {k for k in new if clock and clock[k].get("clock_source") == "loss"}
    known = _require_known(p, new, can_restart)
    try:
        if policy:
            RP.regular_file(p["grades"])
        grades, torn = PC._read_grades_ex(p["grades"], warn=False)
    except (ValueError, OSError, TypeError) as exc:
        if policy:
            raise EvidenceFault("GRADE_FILE_UNREADABLE", "grade file",
                                f"grade evidence cannot be read ({type(exc).__name__})") from None
        raise
    if policy and any(not isinstance(g, dict) for g in grades):
        raise EvidenceFault("GRADE_FILE_INVALID", "grade file", "grade evidence is torn or invalid")
    # row B193 fix round 1 (item 2): the grader's loss-seen evidence lines are not grades
    grades = [x for x in grades if not PC.is_loss_seen_line(x)]
    if policy:
        grades = [g for g in grades if isinstance(g.get("target"), dict)]
    # M1 item 6: --real --release --backlog releases without grades (REV9 5.5), and only that does.
    # Item 24's wait for a missing grade belongs to the graded route: do_release hands no policy here
    # for a backlog release.
    to_grade = [] if getattr(a, "backlog", False) else new
    refs, missing = [], []
    for k in to_grade:
        g = [x for x in grades
             if (x.get("target") or {}).get("date") == k[0] and (x.get("target") or {}).get("session") == k[1]
             and x.get("grading_version_id") == cand.version_id
             and x.get("grading_dataset_sha256") == cand.sha256
             and (a.primary_arm is None or x.get("arm_id") == a.primary_arm)]
        if not g:
            missing.append(k)
        else:
            refs += [{"grade_key": x.get("grade_key"), "state": x.get("state"), "arm_id": x.get("arm_id")}
                     for x in g]
    if missing and not policy:
        raise NotReady(f"no grade line made against candidate {cand.version_id} for "
                       f"{', '.join(_key_txt(k) for k in missing)}"
                       f"{' (arm ' + a.primary_arm + ')' if a.primary_arm else ''}; grade before release")
    # row B133: the governing grade per new key and arm decides (RELEASE_STATES)
    damaged, unsettled, not_counted, disproved = [], [], [], []
    waiting, hard = {}, {}
    for k in to_grade:
        # fix round 2 (owner 2026-12-19 10:41 PM item 8): the same list Chapter 13 hands
        # governing_grade (every grade line, file order, for the key and the primary arm on the
        # candidate's grading version)
        lines = PC.key_grade_lines(grades, k[0], k[1], a.primary_arm, cand.version_id, cand.sha256)
        if policy:
            allowed = RELEASE_WITH_NOTICE + RELEASE_STATES + RP.WAIT_STATES + (PC.SUPERSEDED,)
            if any(line.get("schema") != PC.SCHEMA_GRADE or line.get("state") not in allowed
                   or line.get("state") is None
                   or (line.get("ledger_line") is not None and not PC._is_int(line["ledger_line"]))
                   for line in lines):
                hard[k] = "UNKNOWN_STATE"
                continue
            if any(line.get("grading_version_id") == cand.version_id
                   and line.get("grading_dataset_sha256") != cand.sha256
                   and PC._grade_target_key(line) == (a.primary_arm, *k) for line in grades):
                hard[k] = "CONFLICTING_GRADE_VERSION"
                continue
        g = PC.governing_grade(lines)
        st = g.get("state") if g else None
        if st == PC.ERROR_MISSING:
            # row B193: 'missing' is disproved once a checked grade of another version shows the
            # key had a sealed record; it is never released as not sealed (the same
            # PC.missing_disproved the grader reads).
            # fix round 1 (owner 2026-12-21 3:57 PM block item 1, attack s514a G1; owner 2026-12-10
            # 19:33 "The release does not wait"): K3 does not wait for a grade call. It releases the
            # key as seal damaged, not counted, with the SEAL_DAMAGED notice it writes itself (the
            # RELEASE_WITH_NOTICE path below), naming the checked grade. The skip of a key the release
            # record already holds is gone with the wait: it only kept K3 from waiting on a grade the
            # grader's held view would never write, and K3's decision is now the same on a retry
            md = PC.missing_disproved(grades, k[0], k[1], a.primary_arm, cand.version_id, cand.sha256)
            if md is not None:
                g = PC.missing_disproved_release_grade(md, k[0], k[1], a.primary_arm,
                                                       cand.version_id, cand.sha256)
                st = g["state"]
                disproved.append(k)
        if st in RELEASE_WITH_NOTICE:
            damaged.append(g)
        elif st not in RELEASE_STATES:
            unsettled.append(f"{_key_txt(k)} arm {a.primary_arm}: {st or 'no governing grade'}")
            if policy:
                if any(PC._grade_target_key(line) == (a.primary_arm, *k)
                       and PC.grade_shows_checked_seal(line) for line in grades):
                    hard[k] = "CHECKED_FINAL_GRADE"
                elif st in RP.WAIT_STATES:
                    waiting[k] = st or "NO_GRADE_LINE"
                else:
                    hard[k] = "UNKNOWN_STATE"
        if g is not None and st not in PC.IN_HIT_RATE and (st in RELEASE_WITH_NOTICE or st in RELEASE_STATES):
            # fix round 3 (Beta R1 Q2; owner 2026-12-20 8:19 AM): every key released as not
            # counted (its governing state is not GRADED_*), ERROR_MISSING included, whatever its
            # notice eligibility: the release record's not_counted field holds it for good
            not_counted.append({"arm_id": g.get("arm_id"), "date": k[0], "session": k[1], "state": st})
    if policy and torn and (unsettled or hard):     # the cut line may be the grade that is missing
        raise EvidenceFault("GRADE_FILE_INVALID", "grade file", "grade evidence is torn or invalid")
    if unsettled and not policy:
        raise NotReady(f"grade state not settled against candidate {cand.version_id} "
                       f"({'; '.join(unsettled)}); grade the same candidate again once it is final")
    rr_err = None
    if disproved:
        # row B193 fix round 1 (owner 2026-12-21 3:57 PM block, N2): a release record that cannot be
        # read is named by its error type (never its content); one bad line does not stop this
        # release (K3's decision does not read the record) and is named.
        # row B193 fix round 3 (Beta R1 Q8): "nothing was written" holds only when this opening
        # one-byte probe fails. A record that passes it can still fail later: a full read that fails
        # gives exit 0 with the error type noted (when appending still works); a record that cannot
        # be appended to (mode 0444) is refused at the append, after the notice is written (notice
        # before record append), with the pointer not moved. The read error is named only on a
        # call that releases; a delayed call (exit 3) names only the delay (stated limit)
        try:
            if p["release"].exists():
                with open(p["release"], "rb") as f:
                    f.read(1)
        except OSError as e:
            raise Refused(f"the release record cannot be read ({type(e).__name__}); "
                          f"{', '.join(_key_txt(k) for k in disproved)} would be released as seal "
                          "damaged, not counted (row B193); nothing was written")
        _held, rr_err = PC.released_not_counted(p["release"])
        rr_err = rr_err.split(":")[0] if rr_err else None
    delay, delay_sha = _load_delay(a.delay_config)
    pub = PC.parse_utc(cand.published_utc)
    now = PC.parse_utc(PC.utc_now_z())
    if pub is None:
        raise Refused(f"candidate {cand.version_id} has no usable published_utc")
    wait = delay - (now - pub).total_seconds()
    eligible = wait <= 0
    timeouts = {}
    if policy and (waiting or hard):
        waiting_targets = {(a.primary_arm, *k) for k in waiting}
        relevant = [g for g in grades if PC._grade_target_key(g) in waiting_targets]
        entries, receipts, damage = PC._read_seal_files(p["ledger"], PC.receipts_path(p["ledger"]), relevant)
        _check_clock(p, now, cand, clock, entries, receipts)
        for k in waiting:
            if _seal_needs_grading(entries, receipts, damage, grades, (a.primary_arm, *k)):
                hard[k] = "SEAL_EVIDENCE_NEEDS_GRADING"
            elif eligible and (now - PC.parse_utc(clock[k]["published_utc"])).total_seconds() >= policy["timeout"]:
                timeouts[k] = waiting[k]
    if any(at is None and k not in waiting for k, at in zip(new, known)):
        raise EvidenceFault("INTAKE_RECEIPT_MISSING", "intake log",
                            "a graded release needs the outcome-known line")
    if not eligible and not (waiting or hard):
        raise NotReady(f"release delay {delay} s not passed ({wait:.0f} s left)")
    return {"keys": new, "grade_refs": refs, "delay": delay, "delay_sha": delay_sha, "now": now,
            "seal_damaged": damaged, "not_counted": not_counted, "release_record_error": rr_err,
            "waiting": waiting, "hard": hard, "timeouts": timeouts}


def _seal_needs_grading(entries, receipts, damage, grades, key):
    targets = {line: PC._line_key(record) for line, _, record, error in entries if not error}
    graded_targets = {g.get("ledger_line"): PC._grade_target_key(g) for g in grades}
    for finding in damage:
        line = finding.get("ledger_line")
        if finding["code"] == PC.DMG_RECEIPTS_LOST:
            continue  # Unreceipted records are checked by target below.
        if line is None or graded_targets.get(line, targets.get(line)) in (None, key):
            reason = finding["code"]
            role = "seal receipts" if reason == PC.DMG_RECEIPTS_UNREADABLE else "ledger"
            raise EvidenceFault(reason, role, f"{role} evidence needs grading")
    return any(not error and targets[line] == key
               and ((line, digest) not in receipts or PC._check_shape(record, "live"))
               for line, digest, record, error in entries)


def _reconcile_release_record(p, cur):
    """Finish the release record of the released pointer `cur` (caller holds the stage lock).
    A 'releasing' line for cur.sha256 with no 'released' line means the pointer moved (it resolves
    to cur now) and the step stopped before its end line. The end line is copied from that
    'releasing' line, so it keeps the grade refs that _release_checks found before the move; no
    grade is made or changed here. Called by --release (same-version retry) and by --stage before
    it replaces the candidate (Beta X-ITEM6 R1 Finding 3). Returns True if a line was written.
    A line with a 'kind' (bootstrap, root, pending_root, withdrawn) is no release line: it is never
    copied, wherever it stands (attack l079a D1: a copy with a 'phase' would stop every read)."""
    mine = [r for r in _release_lines(p["release"]) if r.get("sha256") == cur.sha256
            and "kind" not in r and r.get("phase") in ("releasing", "released")]
    if not mine or any(r.get("phase") == "released" for r in mine):
        return False
    _append_line(p["release"], dict(mine[-1], phase="released", recovered=True,
                                    released_utc=PC.utc_now_z()))
    return True


def _has_released(p):
    return any(r.get("phase") == "released" and "kind" not in r for r in _release_lines(p["release"]))


class _RealRelease:
    """What the release of the real stream does besides do_release's own steps."""

    def __init__(self, a, check):
        self.a, self.binding, self.check = a, a.real_binding, check
        self.settings = a.real_binding.settings
        self.rows, self.facts = {}, {}

    def admit(self):
        """Every check that can refuse before the lock file is made. Writes nothing."""
        parts = []
        p = _real_paths(self.binding, parts)
        if parts and _stage_at_work(p):
            raise NotReady("STAGE_AT_WORK")
        cur = self.read(p["current"])
        if p["candidate"].exists():
            cand = self.read(p["candidate"])
            if cand.sha256 != cur.sha256:
                self.successor(p, cur, cand)
        return p

    def tell_damage(self):
        """Item 24 on a real stream: a refused release whose candidate cannot be read is told, at
        once and after 24 hours. Off, or with a readable candidate: nothing."""
        p = stream_paths(self.binding.root)
        with contextlib.suppress(Refused, DatasetAuthorityError, OSError, ValueError):
            policy = _load_wait_policy(self.a)
            self.same_config()
            self.binding.verify_root()
            for name in ("lock", "notices", "publication"):
                _isolated_file(p[name])
            cur = self.read(p["current"])
            if not policy or not os.path.lexists(p["candidate"]):
                return
            try:
                self.read(p["candidate"])
            except (Refused, DatasetAuthorityError, OSError, ValueError):
                with PC.file_lock(p["lock"]):
                    _fault_notice(self.a, p, cur, EvidenceFault(
                        "CANDIDATE_INVALID", "candidate pointer or version file", ""), policy=policy)

    def same_config(self):
        if self.a.config_was_read:             # a binding handed in by Python has no file
            _same_config(self.binding, _REPO)

    def read(self, path, _stream_id=None):
        frozen, rows = _read_real_pointer(path, self.binding)
        self.check.note(frozen)
        self.rows[frozen.sha256] = rows
        return frozen

    def successor(self, p, cur, cand):
        """The candidate follows from the released version, the report that staged it is the same
        file still, and its source decision carries every added draw."""
        _require_successor(cur, cand)
        keys = _append_bounds(self.rows[cur.sha256], self.rows[cand.sha256])
        raw = self.pointer_bytes(p, cand)
        notes = json.loads(raw).get("notes")
        notes = notes if isinstance(notes, dict) else {}
        source, rel = notes.get("source"), notes.get("stage_report_path")
        if type(source) is not str or not source.startswith("fetch:") or type(rel) is not str:
            raise Refused("STAGE_REPORT_MISMATCH")
        _check_stage_report(p, p["root"] / rel, notes.get("stage_report_sha256"), keys, source[6:],
                            self.rows[cur.sha256])
        self.report_sha256 = notes["stage_report_sha256"]

    @staticmethod
    def pointer_bytes(p, cand):
        raw = p["candidate"].read_bytes()
        if PC.sha256_bytes(raw) != cand.manifest_sha256:
            raise Refused("REAL_STATUS_INVALID")
        return raw

    def authorise(self, p, cur, cand):
        """Caller holds the stage lock. The first release is the owner's: a backlog release with his
        approval of exactly this candidate and its stage report. A later one takes no approval."""
        a = self.a
        given = a.owner_approval is not None or a.owner_approval_sha256 is not None
        self.first = not _has_released(p)
        self.facts = {"route": "backlog" if a.backlog else "graded",
                      "real_stream_config_sha256": self.settings.real_config_sha256}
        if self.first:
            if not a.backlog or not self._approved(p, cand):
                raise Refused("RELEASE_NOT_AUTHORISED")
            if (cur.sha256 != self.settings.bootstrap_sha256
                    or cur.record_count != self.settings.bootstrap_count):
                raise Refused("REAL_STATUS_INVALID")
            self.facts.update(owner_approval_path=str(a.owner_approval),
                              owner_approval_sha256=a.owner_approval_sha256)
        elif given:
            raise Refused("RELEASE_NOT_AUTHORISED")
        # BACKLOG_CLOSED (REV9 5.5) is not asked here yet: it needs item 18's
        # PC.classify_first_seal. Its one place is this line, its one call
        #     if a.backlog and PC.classify_first_seal(...) says closed: raise Refused("BACKLOG_CLOSED")
        # Until then --backlog also releases after the first real seal (a stated limit).

    def _approved(self, p, cand):
        """REV9 5.3 and 8: a file of its own in the approvals folder, with the owner's words."""
        a = self.a
        if not a.owner_approval or not a.owner_approval_sha256:
            return False
        try:
            path = Path(a.owner_approval).absolute()
            if path.parent != p["root"] / APPROVALS_REL:
                return False
            _isolated_file(path, required=True)
            raw = path.read_bytes()
            o = json.loads(raw.decode("ascii"), object_pairs_hook=_unique_pointer_fields)
            return (PC.sha256_bytes(raw) == a.owner_approval_sha256 and type(o) is dict
                    and type(o.get("words")) is str and o["words"].strip() != ""
                    and o.get("version_id") == cand.version_id and o.get("sha256") == cand.sha256
                    and o.get("stage_report_sha256") == self.report_sha256)
        except (Refused, OSError, ValueError, RecursionError):
            return False

    def bootstrap(self, p, cur):
        """Once, before the first release: the version the stream began with counts as released."""
        if not self.first or any(r.get("kind") == "bootstrap" and r.get("sha256") == cur.sha256
                                 for r in _release_lines(p["release"])):
            return
        _append_line(p["release"], {
            "schema": SCHEMA_RELEASE, "kind": "bootstrap", "sha256": self.settings.bootstrap_sha256,
            "record_count": self.settings.bootstrap_count, "stream_id": self.a.stream_id,
            "dataset_lineage_id": cur.dataset_lineage_id, "at_utc": PC.utc_now_z(),
            "reservation_config_sha256": self.settings.reservation_config_sha256})

    @staticmethod
    def standing(p, base):
        """The 'releasing' line an earlier try left with the same facts and no end line: it is not
        written twice. With other facts (a grade changed since) the new line is needed."""
        lines = [r for r in _release_lines(p["release"]) if "kind" not in r
                 and r.get("sha256") == base["sha256"]]
        if not lines or any(r.get("phase") == "released" for r in lines):
            return None
        own = ("phase", "at_utc", "run_id")
        same = {k: v for k, v in lines[-1].items() if k not in own} \
            == {k: v for k, v in json.loads(json.dumps(base)).items() if k not in own}
        return lines[-1] if same else None


def _move_release(a, p, cand, cand_bytes, decision, real=None):
    _replace_file(p["current"], cand_bytes)
    chk = (read_pointer if real is None else real.read)(p["current"], a.stream_id)
    if chk.sha256 != cand.sha256 or chk.manifest_sha256 != cand.manifest_sha256:
        raise Refused("the release pointer does not resolve to the candidate after the move")
    _append_line(p["release"], dict(decision, phase="released", released_utc=PC.utc_now_z()))
    if real is not None:
        real.check.open_name(cand)


def _pending_timeout(a, p, cur, cand, records):
    """Resume the exact decision that made it to the release record."""
    mine = [r for r in records if r.get("predecessor_sha256") == cur.sha256
            and r.get("wait_policy_sha256")]
    if not mine:
        return None
    if len(mine) != 1 or mine[0]["phase"] != "releasing":
        raise RP.EvidenceError("timeout release has conflicting transactions")
    decision = {k: v for k, v in mine[0].items() if k not in {"phase", "released_utc", "recovered"}}
    keys = _candidate_keys(cur, cand)
    if (decision["stream_id"] != a.stream_id or decision["primary_arm"] != a.primary_arm
            or decision["dataset_lineage_id"] != cand.dataset_lineage_id
            or decision["version_id"] != cand.version_id or decision["sha256"] != cand.sha256
            or decision["published_utc"] != cand.published_utc
            or decision["candidate_pointer_sha256"] != cand.manifest_sha256
            or decision["keys"] != [dict(zip(("date", "session"), k)) for k in keys]):
        raise RP.EvidenceError("pending timeout release does not match the candidate or the primary arm")
    with _file_evidence("PUBLICATION_RECEIPT_INVALID", "publication record"):
        doc = RP.read_publications(p["publication"], a.stream_id, cur.dataset_lineage_id)
        if not all(f"{date}/{session}" in doc["receipts"] for date, session in keys):
            raise RP.EvidenceError("pending timeout release is missing its first publication evidence")
    clock = _publication_clock(a, p, cur, cand, doc, False, False, False, write=True)
    entries = PC.read_ledger(p["ledger"])
    _check_clock(p, PC.parse_utc(PC.utc_now_z()), cand, clock, entries,
                 PC.read_receipts(PC.receipts_path(p["ledger"])))
    timed_out = {(x["arm_id"], x["date"], x["session"]) for x in decision.get("not_counted", [])
                 if x.get("state") == RP.WAIT_TIMEOUT}
    observations = decision.get("wait_observations", [])
    try:
        observed_keys = {(decision["primary_arm"], o["date"], o["session"]) for o in observations}
    except (KeyError, TypeError):
        raise RP.EvidenceError("pending timeout release has invalid waiting observations") from None
    if not timed_out or observed_keys != timed_out or len(observations) != len(timed_out):
        raise RP.EvidenceError("pending timeout release has inconsistent waiting observations")
    for obs in observations:
        key = obs["date"], obs["session"]
        notice = _wait_notice(a, p, cur, clock[key], key, obs["wait_reason"], require_existing=True)
        if notice != obs["notice_key"]:
            raise RP.EvidenceError("pending timeout release has an inconsistent notice reference")
    for disposition in decision.get("seal_damaged_not_counted", []):
        PC.append_owner_notice(p["notices"], {
            "notice_key": disposition["notice_key"], "schema": PC.SCHEMA_OWNER_NOTICE,
            "code": PC.NOTICE_SEAL_DAMAGED,
            "target": {"date": disposition["date"], "session": disposition["session"]},
        }, strict=True, require_existing=True)
    PC._fsync_file_strict(p["release"])
    PC._fsync_dir_strict(p["release"])
    return decision


def _timeout_history(p, cur, policy):
    try:
        records = _release_lines(p["release"])
    except OSError:
        return []
    pending = [r for r in records if r.get("predecessor_sha256") == cur.sha256
               and r.get("wait_policy_sha256")]
    if pending and not policy:
        raise EvidenceFault("TIMEOUT_POLICY_DISABLED", "release-wait settings file",
                            f"{p['release'].name} contains a pending timeout decision; "
                            "enable its policy to recover it")
    if pending:
        with _file_evidence("RELEASE_RECORD_INVALID", "release record"):
            RP.regular_file(p["release"])
            _, error, _ = PC._read_release_record(p["release"])
            if error:
                raise RP.EvidenceError(f"{p['release'].name}: {error}")
        return records
    return []


def _release_without_move(a, p, cur, cand, real=None):
    if (cand or real is None) and _reconcile_release_record(p, cur):   # real, no candidate: the stage does it
        if real is not None:
            real.check.open_name(cur)
        say(f"[release] recovered the release record of {cur.version_id}")
        return EXIT_OK
    if cand:
        say("[release] the candidate is already released; nothing to release")
        return EXIT_OK
    policy = _release_context(a, p, cur)
    records = _timeout_history(p, cur, policy)
    if policy:
        try:
            with _file_evidence("PUBLICATION_RECORD_INVALID", "publication record"):
                pending = _waiting_receipts(a, p, cur)
            if pending or records:
                raise EvidenceFault("CANDIDATE_POINTER_MISSING", "candidate pointer",
                                    f"{p['candidate'].name} is missing; retry --stage")
            publication = _publication_state(a, p, cur, policy)
            if publication[1] and not publication[2]:
                _save_publication(p, publication[0])
        except EvidenceFault as fault:
            _fault_notice(a, p, cur, fault, policy=policy)
            raise
    say("[release] no candidate pointer; nothing to release")
    return EXIT_OK


def do_release(a, real=None):
    """One way through for both kinds of stream; `real` (a _RealRelease) swaps the pointer reader
    and adds the real stream's own checks and record fields."""
    if real is None:
        p, read = guard_root(a.root, a.stream_id), read_pointer
    else:
        p, read = real.admit(), real.read
    read(p["current"], a.stream_id)        # refuse before the lock file is created
    with PC.file_lock(p["lock"]):
        cur = policy = None
        try:
            if real is not None:
                real.same_config()
                _settle_real_paths(real.binding)
            cur = read(p["current"], a.stream_id)
            if not p["candidate"].exists():
                return _release_without_move(a, p, cur, None, real)
            cand = read(p["candidate"], a.stream_id)
            if cand.sha256 == cur.sha256:
                return _release_without_move(a, p, cur, cand, real)
            if real is not None:
                real.successor(p, cur, cand)
                real.authorise(p, cur, cand)
            policy = _release_context(a, p, cur)
            records = _timeout_history(p, cur, policy)
            publication = None
            if not getattr(a, "backlog", False):       # a backlog release waits for no grade
                _policy_delay(a, policy)
                publication = _publication_state(a, p, cur, policy, cand=cand)
            return _release_candidate(a, p, cur, cand, policy if publication else None,
                                      publication, records, real)
        except EvidenceFault as fault:
            if policy or fault.reason_code == "TIMEOUT_POLICY_DISABLED":
                _fault_notice(a, p, cur, fault, policy=policy)
            elif fault.file_role in ("release pointer", "release version file",
                                     "candidate pointer", "candidate version file"):
                policy = _release_context(a, p, cur)
                if policy:
                    _fault_notice(a, p, cur, fault, policy=policy)
            raise
        except (Refused, OSError, ValueError) as exc:
            # Recovery requires its original waiting notice. Leave a lost notice log absent.
            missing_notice = isinstance(exc, FileNotFoundError) and exc.filename == str(p["notices"])
            if policy and not missing_notice:
                _fault_notice(a, p, cur, EvidenceFault(
                    "RELEASE_RECORD_OR_TRANSACTION_INVALID", "release record", str(exc)))
            raise


def _candidate_bytes(p, cand, real):
    return _verified_candidate_bytes(p, cand) if real is None else real.pointer_bytes(p, cand)


def _release_candidate(a, p, cur, cand, policy, publication, records, real=None):
    with contextlib.ExitStack() as grade_lock:
        # Grade rechecks, notices and the durable hold share the grader's serialization.
        # fix round 3 (Beta R1 Q10; owner 2026-12-20 8:19 AM): a grade run either finishes before the
        # grade read in _release_checks (this release sees its grade) or starts after the durable
        # 'releasing' line (it sees the hold: its line grade of a key released as not counted is
        # recorded only)
        grade_lock.enter_context(PC.file_lock(p["grades"]))
        if real is not None:
            # this lock is waited for too: what was read before the wait is read again
            real.same_config()
            real.successor(p, cur, cand)
            real.authorise(p, cur, cand)
        if policy or records:
            grade_lock.enter_context(PC.file_lock(p["known"]))
            grade_lock.enter_context(PC.file_lock(p["ledger"]))
            decision = _pending_timeout(a, p, cur, cand, records)
            if decision is not None:
                cand_bytes = _candidate_bytes(p, cand, real)
                grade_lock.close()
                _move_release(a, p, cand, cand_bytes, decision, real)
                say(f"[release] recovered the pending timeout release of {cand.version_id}")
                return EXIT_OK
        clock = None
        checked_at = monotonic()
        if policy:
            if a.primary_arm != publication[0]["primary_arm"]:
                raise EvidenceFault("PRIMARY_ARM_MISMATCH", "publication record",
                                    "--primary-arm does not match the arm declared when release wait was activated")
            clock = _publication_clock(a, p, cur, cand, *publication, write=True)
        info = _release_checks(a, p, cur, cand, policy=policy, clock=clock)
        observations = []
        for key, reason in (info["waiting"] | info["hard"]).items():
            reason = info["hard"].get(key, reason)
            if (info["now"] - PC.parse_utc(clock[key]["published_utc"])).total_seconds() >= policy["notice"]:
                notice_key = _wait_notice(a, p, cur, clock[key], key, reason)
                if key in info["timeouts"]:
                    observations.append({"date": key[0], "session": key[1], "wait_reason": reason,
                                         "first_published_utc": clock[key]["published_utc"],
                                         "notice_key": notice_key})
        for reason in info["hard"].values():
            if reason in ("UNKNOWN_STATE", "CONFLICTING_GRADE_VERSION"):
                raise EvidenceFault(reason, "grade file", f"release blocked by {reason}")
        if "CHECKED_FINAL_GRADE" in info["hard"].values():
            raise NotReady("checked final grade exists; wait for a governing grade on the candidate")
        if info["hard"]:
            raise NotReady("seal needs grading first")
        if set(info["waiting"]) != set(info["timeouts"]):
            raise NotReady("grade still waiting for " + ", ".join(_key_txt(k) for k in info["waiting"]))
        # row B133: the owner notice of each damaged key is on disk (fsynced) before the release
        # moves anything; the grader normally wrote it already (same notice_key, so no second line)
        not_counted = []
        for g in info["seal_damaged"]:
            n = PC.owner_notice_for_grade(g, written_by="release")
            if real is not None:
                n = real.check.clean_notice(n)
            PC.append_owner_notice(p["notices"], n)
            t = g.get("target") or {}
            not_counted.append({"arm_id": g.get("arm_id"), "date": t.get("date"),
                                "session": t.get("session"), "state": g.get("state"),
                                "outcome": g.get("state"),        # fix round 1 (F10): the governing state
                                "notice_key": n["notice_key"]})
            if g.get("missing_disproved"):
                # row B193 fix round 1 (item 1): the checked grade that disproved 'missing' (no draw
                # value); the grader's next call on this version reads it and writes the matching grade
                not_counted[-1]["missing_disproved"] = g["missing_disproved"]
        cand_bytes = _candidate_bytes(p, cand, real)
        base = {"schema": SCHEMA_RELEASE, "stream_id": a.stream_id, "version_id": cand.version_id,
                "sha256": cand.sha256, "predecessor_sha256": cand.predecessor_sha256,
                "dataset_lineage_id": cand.dataset_lineage_id, "published_utc": cand.published_utc,
                "keys": [{"date": k[0], "session": k[1]} for k in info["keys"]],
                "grade_refs": info["grade_refs"], "primary_arm": a.primary_arm,
                "release_delay_seconds": info["delay"], "delay_config_sha256": info["delay_sha"],
                "candidate_pointer_sha256": PC.sha256_bytes(cand_bytes),
                "run_id": f"release-{info['now'].strftime('%Y%m%dT%H%M%S%fZ')}-{os.getpid()}"}
        if not_counted:
            base["seal_damaged_not_counted"] = not_counted          # row B133
        if info["not_counted"]:
            base["not_counted"] = info["not_counted"]               # fix round 3 (Beta R1 Q2)
        standing = None
        if real is not None:
            base.update(real.facts, candidate_pointer_b64=base64.b64encode(cand_bytes).decode("ascii"))
            real.bootstrap(p, cur)
            # a timeout decision has its own way back (_pending_timeout)
            standing = None if observations else real.standing(p, base)
        decision = dict(base, at_utc=PC.utc_now_z()) if standing is None else base
        if observations:
            # After durable notice writes, resample UTC if monotonic time advanced. A wall-clock
            # step cannot increase the age already observed or invalidate the watermark silently.
            if monotonic() > checked_at:
                now = PC.parse_utc(decision["at_utc"])
                entries = PC.read_ledger(p["ledger"])
                _check_clock(p, now, cand, clock, entries, PC.read_receipts(PC.receipts_path(p["ledger"])))
                if any((now - PC.parse_utc(clock[k]["published_utc"])).total_seconds() < policy["timeout"]
                       for k in info["timeouts"]):
                    raise NotReady("the timeout threshold no longer holds at the release decision")
            decision.update(wait_policy_sha256=policy["sha256"], wait_observations=observations)
            decision["not_counted"] = info["not_counted"] + [
                {"arm_id": a.primary_arm, "date": date, "session": session,
                 "state": RP.WAIT_TIMEOUT, "reason": "wait_timeout"} for date, session in info["timeouts"]]
        if standing is None:
            _append_line(p["release"], dict(decision, phase="releasing"))
        else:
            base["run_id"] = standing["run_id"]     # the end line belongs to the line that stands
        grade_lock.close()          # fix round 3 (Q10): the 'releasing' line is durable; the hold is on disk
        _move_release(a, p, cand, cand_bytes, decision if observations else base, real)
    say(f"[release] released {cand.version_id}: {', '.join(_key_txt(k) for k in info['keys'])} "
        f"({len(info['grade_refs'])} grade line(s) against it)")
    for x in not_counted:
        say(f"[release] SEAL DAMAGED: {x['date']} {x['session']} arm {x['arm_id']} released as not "
            f"counted; owner notice {x['notice_key'][:12]} in {OWNER_NOTICES_REL}"
            + (f" ('missing' disproved by a checked {x['missing_disproved'].get('state')} on grading "
               f"version {x['missing_disproved'].get('grading_version_id')}, row B193)"
               if x.get("missing_disproved") else ""))
    if info.get("release_record_error"):
        say(f"[release] note: the release record has a line that cannot be read "
            f"({info['release_record_error']}); it does not change this release (row B193)")
    return EXIT_OK


def main(argv=None, *, real_binding=None):
    return _run(build_parser().parse_args(argv), real_binding)


def _real_release(a, check):
    binding = a.real_binding
    if binding.settings is None:
        raise Refused("REAL_WRITES_DISABLED")
    if a.source is not None:
        raise Refused("REAL_STATUS_SOURCE")
    if (Path(a.root).absolute() != binding.root or a.stream_id != binding.stream_id
            or a.delay_config is not None or a.primary_arm is not None
            or a.release_wait_config is not None):
        raise Refused("REAL_BINDING_MISMATCH")
    a.delay_config, a.primary_arm = binding.settings.delay_config, binding.settings.primary_arm
    real = _RealRelease(a, check)
    try:
        return do_release(a, real)
    except (Refused, DatasetAuthorityError, OSError, ValueError):
        real.tell_damage()
        raise


def _run_real(a, real_binding):
    with _LastCheck().on_output() as check:
        try:
            a.config_was_read = real_binding is None
            a.real_binding = real_binding if real_binding is not None else load_real_binding(_REPO)
            return _real_release(a, check) if a.release else _real_status(a)
        except Refused as e:                   # a fault that was told is one fixed word here
            print(f"REFUSED: {e.reason_code if getattr(e, 'told', False) else e}", file=sys.stderr, flush=True)
        except NotReady as e:
            print(f"NOT READY: {e}", file=sys.stderr, flush=True)
            return EXIT_NOT_READY
        except Exception:                      # its text can name a file or quote a row
            print("REFUSED: REAL_STATUS_INVALID", file=sys.stderr, flush=True)
        return EXIT_REFUSED


def _run(a, real_binding):
    if a.real:
        return _run_real(a, real_binding)
    try:
        if real_binding is not None:
            raise Refused("REAL_BINDING_MISMATCH")
        if a.backlog or a.owner_approval is not None or a.owner_approval_sha256 is not None:
            raise Refused("--backlog and --owner-approval belong to --real --release")
        if a.stage:
            return do_stage(a)
        if a.release:
            return do_release(a)
        return do_dry_run(a)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        return EXIT_REFUSED
    except NotReady as e:
        print(f"NOT READY: {e}", file=sys.stderr, flush=True)
        return EXIT_NOT_READY
    except (ValueError, OSError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(_run(_cli_args, None))
