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

Writes are for practice streams only: --source vault:<path> (the vault outside the root), a stream
lineage 'practice-<stream_id>-L<nnn>', and a root that holds no legacy alias daily3.json and is
not the repository root. Real read-only status requires an explicit mode and an owner binding
from the trusted caller. Real writes remain disabled. Nothing prints a draw value.

Exit codes: 0 done (or nothing to do), 2 refused (usage, guard, bad state, --release with no
--primary-arm or an empty or whitespace-only one, an owner notice that cannot be written), 3 not ready (a pending candidate on
--stage; on --release: no grade line against the candidate, a governing grade state that is not
settled (PENDING, ERROR_STALE, ERROR_SEAL_UNPROVEN, unknown, none), or the delay).
"""
import argparse
import contextlib
import io
import json
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

SCHEMA_DELAY = "tfm.e2e.release_delay.v1"
EXIT_OK, EXIT_REFUSED, EXIT_NOT_READY = 0, 2, 3


def build_parser():
    ap = argparse.ArgumentParser(description="K3: stage a practice draw as a candidate, or "
                                 "release a graded candidate (grade before release).")
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--dry-run", action="store_true", help="report only (default)")
    m.add_argument("--stage", action="store_true", help="intake one draw and write the candidate")
    m.add_argument("--release", "--re", action="store_true", help="release a graded candidate")
    ap.add_argument("--root", required=True, help="the stream root (practice only in v1)")
    ap.add_argument("--stream-id", required=True, help="practice stream id ([a-z0-9_-])")
    ap.add_argument("--real", action="store_true", help="request owner-bound real status")
    ap.add_argument("--source", default=None, help="vault:<path> (--stage)")
    ap.add_argument("--delay-config", default=None, help=f"JSON {{schema: {SCHEMA_DELAY}, "
                    "release_delay_seconds}} (--release, and --dry-run readiness)")
    ap.add_argument("--primary-arm", default=None, help="the declared primary arm whose grade "
                    "must exist (required by --release; row B133 fix round 1)")
    return ap


# The standalone CLI has no binding provider. Refuse before loading project modules.
_cli_args = None
if __name__ == "__main__":
    _cli_args = build_parser().parse_args()
    if _cli_args.real:
        print("REFUSED: REAL_DISABLED", file=sys.stderr, flush=True)
        sys.exit(EXIT_REFUSED)


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import pool_contract as PC                                     # noqa: E402
from miner.dataset_authority import (                          # noqa: E402
    POINTER_MANIFEST_NAME, LEGACY_ALIAS_NAME, VERSION_FILENAME_RE, resolve_pointer,
    DatasetAuthorityError, _read_pointer_manifest_once, _frozen_from_pointer_manifest,
    _validate_pointer_document)

CANDIDATE_POINTER_NAME = "daily3_candidate.json"
OUTCOME_KNOWN_REL = "predictions/outcome_known.jsonl"
POOL_GRADES_REL = "predictions/pool_grades.jsonl"
RELEASE_RECORD_REL = "predictions/release_record.jsonl"
OWNER_NOTICES_REL = "predictions/" + PC.OWNER_NOTICES_NAME          # row B133
STAGE_LOCK_REL = "predictions/stage_release"
SCHEMA_RELEASE = "tfm.e2e.release_record.v1"
STREAM_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
REAL_LINEAGE_RE = re.compile(r"daily3-combined-L[0-9]{3}")
STRICT_VERSION_FILE_RE = re.compile(r"daily3-[0-9]{8}T[0-9]{12}Z-[0-9a-f]{12}\.json")


class Refused(Exception):
    """A guard or state check refused the step (exit 2)."""


class NotReady(Exception):
    """The step cannot run yet (exit 3)."""


@dataclass(frozen=True)
class RealStreamBinding:
    """Owner binding supplied by trusted Python configuration, never by CLI arguments."""

    root: Path
    root_identity: tuple[int, int]
    stream_id: str
    lineage: str
    root_digests: frozenset[str]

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
    def for_root(cls, root, *, stream_id, lineage, root_digests):
        root = Path(root).resolve(strict=True)
        identity = root.stat()
        return cls(root, (identity.st_dev, identity.st_ino), stream_id, lineage, root_digests)

    def verify_root(self):
        try:
            info = self.root.lstat()
        except OSError:
            raise Refused("STREAM_ISOLATION") from None
        if (not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != self.root_identity
                or self.root.resolve() != self.root):
            raise Refused("STREAM_ISOLATION")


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
            "notices": r / OWNER_NOTICES_REL}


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


def _check_stream_files(p, *, real=False):
    paths = [path for key, path in p.items() if key != "root"]
    paths += [PC.lock_path(p[key]) for key in ("lock", "known", "grades", "notices")]
    paths.append(PC.lock_path(PC.intake_lock_path(p["known"])))
    for path in paths:
        _isolated_file(path)
    for path in p["root"].iterdir():
        if VERSION_FILENAME_RE.match(path.name):
            _check_version_file(path, real=real)


def _lineage_ok(lineage, stream_id):
    return isinstance(lineage, str) and re.fullmatch(rf"practice-{re.escape(stream_id)}-L[0-9]{{3}}", lineage)


def read_pointer(path, stream_id):
    """Check the practice lineage in the same manifest snapshot used to verify the target."""
    path = Path(path).absolute()
    try:
        manifest, manifest_sha = _read_pointer_manifest_once(str(path))
        lineage = manifest.get("dataset_lineage_id")
        if not _lineage_ok(lineage, stream_id):
            raise Refused(f"pointer {path.name}: lineage {lineage!r} is not "
                          f"practice-{stream_id}-L<nnn>; v1 runs practice streams only")
        return _frozen_from_pointer_manifest(str(path), manifest, manifest_sha, verify_record_count=True)
    except DatasetAuthorityError as e:
        raise Refused(f"pointer {path.name} does not resolve: {e}")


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


def _real_status(a):
    binding = a.real_binding
    if binding is None:
        raise Refused("REAL_DISABLED")
    if a.stage or a.release:
        raise Refused("REAL_WRITES_DISABLED")
    if a.source is not None:
        raise Refused("REAL_STATUS_SOURCE")
    if Path(a.root).absolute() != binding.root or a.stream_id != binding.stream_id:
        raise Refused("REAL_BINDING_MISMATCH")
    binding.verify_root()
    p = stream_paths(binding.root)
    _check_stream_files(p, real=True)
    current, _ = _read_real_pointer(p["current"], binding)
    if not p["candidate"].exists():
        say("[dry-run] verified current; no candidate")
        return EXIT_OK
    candidate, _ = _read_real_pointer(p["candidate"], binding)
    if candidate.manifest_sha256 == current.manifest_sha256:
        say("[dry-run] candidate equals current")
    elif candidate.predecessor_sha256 == current.sha256:
        if _published_before(candidate.published_utc, current.published_utc):
            raise Refused("REAL_STATUS_INVALID")
        from utils.staged_label import name_for_output

        label = name_for_output(candidate.version_id, None)
        say(f"[dry-run] {label} pending")
    else:
        raise Refused("REAL_LINEAGE_UNPROVEN")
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
        say("[dry-run] no candidate pointer; --stage would intake the next draw after the frontier")
        return EXIT_OK
    cand = read_pointer(p["candidate"], a.stream_id)
    if cand.sha256 == cur.sha256:
        say("[dry-run] candidate equals the release; --stage would intake the next draw")
        return EXIT_OK
    try:
        info = _release_checks(a, p, cur, cand)
        say(f"[dry-run] candidate {cand.version_id} is ready: --release would release "
            f"{len(info['keys'])} draw(s): {', '.join(_key_txt(k) for k in info['keys'])}"
            + (f"; {len(info['seal_damaged'])} seal-damaged key(s) as not counted, with the owner "
               "notice" if info["seal_damaged"] else ""))
    except (NotReady, Refused) as e:
        say(f"[dry-run] candidate {cand.version_id} is pending and not ready: {e}")
    return EXIT_OK


def do_stage(a):
    p = guard_root(a.root, a.stream_id)
    vault = _vault_path(a.source, p["root"])
    read_pointer(p["current"], a.stream_id)        # refuse before the lock file is created
    with PC.file_lock(p["lock"]):
        cur = read_pointer(p["current"], a.stream_id)
        if p["candidate"].exists():
            cand = read_pointer(p["candidate"], a.stream_id)
            if cand.sha256 != cur.sha256:
                raise NotReady(f"candidate {cand.version_id} is not released yet; grade it and run "
                               "--release before staging the next draw")
        # Beta X-ITEM6 R1 Finding 3: finish the released pointer's own release record before
        # this stage replaces the candidate (after that, --release can no longer see it)
        reconciled = _reconcile_release_record(p, cur)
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
        body = json.dumps(rows + [row], separators=(",", ":")).encode("ascii")
        sha = PC.sha256_bytes(body)
        version_id = f"daily3-{stamp}Z-{sha[:12]}"
        filename = version_id + ".json"
        if not VERSION_FILENAME_RE.match(filename):
            raise Refused(f"version name {filename} fails the schema §2 grammar")
        _write_new_file(p["root"] / filename, body)
        keys_all = ckeys + [key]
        first = min(keys_all, key=PC.time_order_key)
        manifest = {
            "manifest_schema_version": 1, "version_id": version_id, "filename": filename,
            "sha256": sha, "size_bytes": len(body), "record_count": len(rows) + 1,
            "first_draw": {"date": first[0], "session": first[1]},
            "last_draw": {"date": key[0], "session": key[1]},
            "published_utc": published, "dataset_lineage_id": cur.dataset_lineage_id,
            "predecessor_sha256": cur.sha256,
            "notes": {"k3_stage_run_id": info["run_id"], "source": f"practice:{a.stream_id}",
                      "outcome_known_utc": info["known_utc"]},
        }
        _replace_file(p["candidate"], (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("ascii"))
        chk = read_pointer(p["candidate"], a.stream_id)
        if chk.sha256 != sha:
            raise Refused("the candidate pointer does not resolve to the version just written")
    if reconciled:
        say(f"[stage] recovered the release record of {cur.version_id} before staging")
    say(f"[stage] staged {_key_txt(key)} as candidate {version_id} (known_utc {info['known_utc']}"
        f"{', adopted ' + str(len(info['adopted'])) + ' open intake(s)' if info['adopted'] else ''}); "
        f"grade it with --dataset-pointer {p['candidate']}")
    return EXIT_OK


def _load_delay(path):
    if not path:
        raise Refused("--release needs --delay-config <file> (the stream's committed delay)")
    raw = Path(path).read_bytes()
    try:
        o = json.loads(raw.decode("ascii"))
    except (ValueError, UnicodeDecodeError) as e:
        raise Refused(f"delay config {path}: not JSON ({e})")
    s = o.get("release_delay_seconds") if isinstance(o, dict) else None
    if not isinstance(o, dict) or o.get("schema") != SCHEMA_DELAY or not PC._is_int(s) or s < 0:
        raise Refused(f"delay config {path}: needs schema {SCHEMA_DELAY} and an int "
                      "release_delay_seconds >= 0")
    return s, PC.sha256_bytes(raw)


# row B133: which governing grade states let a key be released. Owner 2026-12-10 19:33 (seal
# damaged): "The release does not wait. Write me the notice, release the draw as not counted, and
# carry on." PENDING, ERROR_STALE, ERROR_SEAL_UNPROVEN, an unknown state or no governing grade:
# not ready (the row's "release refuses"; no later ruling covers them).
RELEASE_STATES = (PC.GRADED_HIT, PC.GRADED_MISS, PC.ABSTAINED, PC.ERROR_NOT_FROZEN,
                  PC.ERROR_TARGET_MISMATCH, PC.ERROR_VALUE, PC.ERROR_MISSING)
RELEASE_WITH_NOTICE = (PC.ERROR_SEAL_DAMAGED, PC.ERROR_MALFORMED)



def _release_checks(a, p, cur, cand):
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
    if cand.dataset_lineage_id != cur.dataset_lineage_id or cand.predecessor_sha256 != cur.sha256:
        raise Refused(f"candidate {cand.version_id} is not the same-lineage successor of the "
                      f"release {cur.version_id}")
    crow, ckeys = _keys_of(cur.path)
    nrow, nkeys = _keys_of(cand.path)
    by = {PC.draw_key(r): r for r in nrow}
    if len(by) != len(nrow) or any(by.get(PC.draw_key(r)) != r for r in crow):
        raise Refused(f"candidate {cand.version_id} does not keep every released row unchanged")
    new = sorted(set(nkeys) - set(ckeys), key=PC.time_order_key)
    if not new:
        raise Refused(f"candidate {cand.version_id} adds no draw")
    known = PC.OutcomeKnown(p["known"])
    if known.error:
        raise Refused(f"outcome-known log cannot be read ({known.error[:120]})")
    nk = [k for k in new if known.known(k) is None]
    if nk:
        raise Refused(f"no outcome-known line for {', '.join(_key_txt(k) for k in nk)} "
                      "(the intake order cannot be shown)")
    grades, _torn = PC._read_grades_ex(p["grades"], warn=False)
    # row B193 fix round 1 (item 2): the grader's loss-seen evidence lines are not grades
    grades = [x for x in grades if not PC.is_loss_seen_line(x)]
    refs, missing = [], []
    for k in new:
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
    if missing:
        raise NotReady(f"no grade line made against candidate {cand.version_id} for "
                       f"{', '.join(_key_txt(k) for k in missing)}"
                       f"{' (arm ' + a.primary_arm + ')' if a.primary_arm else ''}; grade before release")
    # row B133: the governing grade per new key and arm decides (RELEASE_STATES)
    damaged, unsettled, not_counted, disproved = [], [], [], []
    for k in new:
        # fix round 2 (owner 2026-12-19 10:41 PM item 8): the same list Chapter 13 hands
        # governing_grade (every grade line, file order, for the key and the primary arm on the
        # candidate's grading version)
        g = PC.governing_grade(PC.key_grade_lines(grades, k[0], k[1], a.primary_arm,
                                                  cand.version_id, cand.sha256))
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
        if g is not None and st not in PC.IN_HIT_RATE and (st in RELEASE_WITH_NOTICE or st in RELEASE_STATES):
            # fix round 3 (Beta R1 Q2; owner 2026-12-20 8:19 AM): every key released as not
            # counted (its governing state is not GRADED_*), ERROR_MISSING included, whatever its
            # notice eligibility: the release record's not_counted field holds it for good
            not_counted.append({"arm_id": g.get("arm_id"), "date": k[0], "session": k[1], "state": st})
    if unsettled:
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
    if wait > 0:
        raise NotReady(f"release delay {delay} s not passed ({wait:.0f} s left)")
    return {"keys": new, "grade_refs": refs, "delay": delay, "delay_sha": delay_sha, "now": now,
            "seal_damaged": damaged, "not_counted": not_counted, "release_record_error": rr_err}


def _reconcile_release_record(p, cur):
    """Finish the release record of the released pointer `cur` (caller holds the stage lock).
    A 'releasing' line for cur.sha256 with no 'released' line means the pointer moved (it resolves
    to cur now) and the step stopped before its end line. The end line is copied from that
    'releasing' line, so it keeps the grade refs that _release_checks found before the move; no
    grade is made or changed here. Called by --release (same-version retry) and by --stage before
    it replaces the candidate (Beta X-ITEM6 R1 Finding 3). Returns True if a line was written."""
    mine = [r for r in _release_lines(p["release"]) if r.get("sha256") == cur.sha256]
    if not mine or any(r.get("phase") == "released" for r in mine):
        return False
    _append_line(p["release"], dict(mine[-1], phase="released", recovered=True,
                                    released_utc=PC.utc_now_z()))
    return True


def do_release(a):
    p = guard_root(a.root, a.stream_id)
    read_pointer(p["current"], a.stream_id)        # refuse before the lock file is created
    with PC.file_lock(p["lock"]), contextlib.ExitStack() as grade_lock:
        cur = read_pointer(p["current"], a.stream_id)
        if not p["candidate"].exists():
            say("[release] no candidate pointer; nothing to release")
            return EXIT_OK
        cand = read_pointer(p["candidate"], a.stream_id)
        if cand.sha256 == cur.sha256:
            if _reconcile_release_record(p, cur):
                say(f"[release] recovered the release record of {cur.version_id}")
            else:
                say("[release] the candidate is already released; nothing to release")
            return EXIT_OK
        # fix round 3 (Beta R1 Q10; owner 2026-12-20 8:19 AM): the grade file's lock (the one the
        # grader holds while it reads the release record, grades and appends) is held from the
        # grade read in _release_checks through the durable 'releasing' line. A grade run either
        # finishes before that read (this release sees its grade) or starts after the 'releasing'
        # line (it sees the hold: its line grade of a key released as not counted is recorded only)
        grade_lock.enter_context(PC.file_lock(p["grades"]))
        info = _release_checks(a, p, cur, cand)
        # row B133: the owner notice of each damaged key is on disk (fsynced) before the release
        # moves anything; the grader normally wrote it already (same notice_key, so no second line)
        not_counted = []
        for g in info["seal_damaged"]:
            n = PC.owner_notice_for_grade(g, written_by="release")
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
        cand_bytes = p["candidate"].read_bytes()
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
        _append_line(p["release"], dict(base, phase="releasing", at_utc=PC.utc_now_z()))
        grade_lock.close()          # fix round 3 (Q10): the 'releasing' line is durable; the hold is on disk
        _replace_file(p["current"], cand_bytes)
        chk = read_pointer(p["current"], a.stream_id)
        if chk.sha256 != cand.sha256:
            raise Refused("the release pointer does not resolve to the candidate after the move")
        _append_line(p["release"], dict(base, phase="released", released_utc=PC.utc_now_z()))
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


def _run(a, real_binding):
    a.real_binding = real_binding
    if a.real:
        try:
            return _real_status(a)
        except Refused as e:
            print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        except (DatasetAuthorityError, OSError, ValueError, RuntimeError, TypeError):
            print("REFUSED: REAL_STATUS_INVALID", file=sys.stderr, flush=True)
        return EXIT_REFUSED
    try:
        if real_binding is not None:
            raise Refused("REAL_BINDING_MISMATCH")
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
