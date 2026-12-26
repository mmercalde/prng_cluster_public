"""Synthetic tests for U3's admission boundary."""
import builtins
import hashlib
import io
import json
import os
import socket
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from scripts import stage_release as sr


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network call")

    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def call_writer(tmp_path, monkeypatch):
    def checked(opener):
        def open_fixture(path, *args, **kwargs):
            if not isinstance(path, int):
                target = Path(os.fsdecode(path)).resolve()
                if tmp_path not in target.parents:
                    pytest.fail(f"stream open outside fixture: {target}")
            return opener(path, *args, **kwargs)
        return open_fixture

    def call(argv, **kwargs):
        with monkeypatch.context() as patch:
            for module in (builtins, io, os):
                patch.setattr(module, "open", checked(module.open))
            return sr.main(argv, **kwargs)
    return call


def args(root, *mode):
    return ["--root", str(root), "--stream-id", "test", *mode]


def pointer(root, lineage):
    rows = [{"date": "2026-01-01", "session": "midday", "draw": 137}]
    body = json.dumps(rows).encode("ascii")
    digest = hashlib.sha256(body).hexdigest()
    name = f"daily3-20260102T000000000000Z-{digest[:12]}"
    (root / (name + ".json")).write_bytes(body)
    manifest = {
        "manifest_schema_version": 1, "version_id": name, "filename": name + ".json",
        "sha256": digest, "size_bytes": len(body), "record_count": 1,
        "first_draw": {"date": rows[0]["date"], "session": rows[0]["session"]},
        "last_draw": {"date": rows[0]["date"], "session": rows[0]["session"]},
        "published_utc": "2026-01-02T00:00:00.000000Z", "dataset_lineage_id": lineage,
        "predecessor_sha256": None, "notes": {},
    }
    (root / sr.POINTER_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="ascii")
    return name, digest


@pytest.mark.parametrize("mode", ["--stage", "--release", "--dry-run"])
def test_explicit_real_defaults_to_refusal(tmp_path, monkeypatch, capsys, mode):
    def forbidden(*a, **kw):
        pytest.fail("disabled real invocation entered stream I/O")

    monkeypatch.setattr(sr, "stream_paths", forbidden)
    monkeypatch.setattr(sr.PC, "file_lock", forbidden)
    monkeypatch.setattr(sr.PC, "outcome_known_intake", forbidden)
    assert sr.main(args(tmp_path, "--real", mode)) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == "REFUSED: REAL_DISABLED\n"


def test_practice_refuses_real_lineage_before_target_read(tmp_path, monkeypatch):
    pointer(tmp_path, "daily3-combined-L001")

    def forbidden(*a, **kw):
        pytest.fail("followed a cross-mode manifest target")

    monkeypatch.setattr("miner.dataset_authority._open_named_version", forbidden)
    with pytest.raises(sr.Refused, match="lineage"):
        sr.read_pointer(tmp_path / sr.POINTER_MANIFEST_NAME, "test")


def test_bound_real_status_hides_identity_and_writes_nothing(tmp_path, capsys, call_writer):
    name, digest = pointer(tmp_path, "daily3-combined-L001")
    binding = sr.RealStreamBinding.for_root(
        tmp_path, stream_id="test",
        lineage="daily3-combined-L001", root_digests=frozenset({digest}),
    )
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert call_writer(args(tmp_path, "--real"), real_binding=binding) == sr.EXIT_OK
    out, err = capsys.readouterr()
    assert out == "[dry-run] verified current; no candidate\n"
    assert not err
    assert name not in out and digest not in out
    assert call_writer(args(tmp_path, "--real", "--stage", "--source", "fetch:synthetic"),
                       real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == "REFUSED: REAL_WRITES_DISABLED\n"
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_real_status_pending_and_bad_manifest(tmp_path, capsys, call_writer):
    name, digest = pointer(tmp_path, "daily3-combined-L001")
    current = tmp_path / sr.POINTER_MANIFEST_NAME
    manifest = json.loads(current.read_text(encoding="ascii"))
    binding = sr.RealStreamBinding.for_root(
        tmp_path, stream_id="test",
        lineage="daily3-combined-L001", root_digests=frozenset({digest}),
    )
    rows = json.loads((tmp_path / manifest["filename"]).read_bytes())
    rows.extend(day("2026-01-02"))
    body = json.dumps(rows).encode("ascii")
    candidate_digest = hashlib.sha256(body).hexdigest()
    candidate_name = f"daily3-20260103T000000000000Z-{candidate_digest[:12]}"
    filename = candidate_name + ".json"
    (tmp_path / filename).write_bytes(body)
    manifest.update(version_id=candidate_name, filename=filename, sha256=candidate_digest,
                    size_bytes=len(body), record_count=3, predecessor_sha256=digest,
                    last_draw={"date": "2026-01-02", "session": "midday"},
                    published_utc="2026-01-03T00:00:00.000000Z")
    candidate = tmp_path / sr.CANDIDATE_POINTER_NAME
    candidate.write_text(json.dumps(manifest), encoding="ascii")
    argv = args(tmp_path, "--real")
    assert call_writer(argv, real_binding=binding) == sr.EXIT_OK
    assert capsys.readouterr() == ("[dry-run] staged-20260103T000000000000Z pending\n", "")

    candidate.write_text(f"CANARY {name} {candidate_name} {candidate_digest} 986", encoding="ascii")
    assert call_writer(argv, real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr() == ("", "REFUSED: REAL_STATUS_INVALID\n")


def day(date):
    return [{"date": date, "session": session, "draw": value}
            for session, value in (("evening", 986), ("midday", 137))]


def publish(root, rows, *, candidate=False, stamp="20260102", predecessor=None, **overrides):
    root.mkdir(parents=True, exist_ok=True)
    body = json.dumps(rows).encode("ascii")
    digest = hashlib.sha256(body).hexdigest()
    version = f"daily3-{stamp}T000000000000Z-{digest[:12]}"
    (root / (version + ".json")).write_bytes(body)
    endpoints = [{key: row[key] for key in ("date", "session")} for row in (rows[0], rows[-1])]
    manifest = {
        "manifest_schema_version": 1, "version_id": version, "filename": version + ".json",
        "sha256": digest, "size_bytes": len(body), "record_count": len(rows),
        "first_draw": endpoints[0], "last_draw": endpoints[1], "notes": {},
        "published_utc": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}T00:00:00Z",
        "dataset_lineage_id": "daily3-combined-L001", "predecessor_sha256": predecessor,
    }
    manifest.update(overrides)
    if candidate is not None:
        name = sr.CANDIDATE_POINTER_NAME if candidate else sr.POINTER_MANIFEST_NAME
        (root / name).write_text(json.dumps(manifest), encoding="ascii")
    return manifest


@pytest.fixture
def streams(tmp_path):
    real, practice = tmp_path / "real", tmp_path / "practice"
    rows = day("2026-01-01")
    current = publish(real, rows)
    publish(practice, rows, dataset_lineage_id="practice-test-L001")
    binding = sr.RealStreamBinding.for_root(
        real, stream_id="test",
        lineage="daily3-combined-L001", root_digests={current["sha256"]},
    )
    return real, practice, rows, current, binding


@pytest.mark.parametrize("change", ["release", "root", "stream", "inode", "parent_link"])
def test_binding_admission(tmp_path, streams, capsys, change):
    real, practice, _, _, binding = streams
    argv = args(real, "--real")
    code = "STREAM_ISOLATION"
    if change == "release":
        argv.append("--release")
        code = "REAL_WRITES_DISABLED"
    elif change == "root":
        argv = args(practice, "--real")
        code = "REAL_BINDING_MISMATCH"
    elif change == "stream":
        argv[3] = "other"
        code = "REAL_BINDING_MISMATCH"
    elif change == "inode":
        moved = real.rename(tmp_path / "moved")
        real.mkdir()
        for file in moved.iterdir():
            (real / file.name).write_bytes(file.read_bytes())
    else:
        parent = tmp_path / "parent"
        parent.mkdir()
        real = real.rename(parent / "real")
        binding = sr.RealStreamBinding.for_root(
            real, stream_id="test", lineage=binding.lineage,
            root_digests=binding.root_digests,
        )
        parent.rename(tmp_path / "moved")
        parent.symlink_to(tmp_path / "moved", target_is_directory=True)
        argv = args(real, "--real")
    assert sr.main(argv, real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == f"REFUSED: {code}\n"


@pytest.mark.parametrize("fields", [
    {"root_digests": frozenset()}, {"lineage": "practice-test-L001"},
    {"stream_id": "invalid!"}, {"root_identity": (-1, -1)}, {"root": Path(".")},
])
def test_constructor_checks_binding(streams, fields):
    with pytest.raises(sr.Refused, match="REAL_BINDING_INVALID"):
        replace(streams[-1], **fields)


@pytest.mark.parametrize(("fault", "code"), [
    ("lineage", "REAL_LINEAGE"), ("name", "NOT_A_VERSION_NAME"),
    ("no_predecessor", "REAL_LINEAGE_UNPROVEN"), ("prefix", "REAL_LINEAGE_UNPROVEN"),
    ("records", "REAL_STATUS_INVALID"), ("order", "REAL_STATUS_INVALID"),
    ("endpoints", "REAL_STATUS_INVALID"), ("other_predecessor", "REAL_LINEAGE_UNPROVEN"),
    ("duplicate", "REAL_STATUS_INVALID"), ("lookalike", "REAL_STATUS_INVALID"),
    ("early", "REAL_STATUS_INVALID"),
])
def test_bound_candidate_validation(streams, capsys, fault, code):
    real, _, rows, current, binding = streams
    extra = day("2026-01-02")
    pred = current["sha256"]
    options = {}
    if fault == "lineage":
        options["dataset_lineage_id"] = "daily3-combined-L002"
    elif fault == "no_predecessor":
        publish(real, rows, predecessor="f" * 64)
    elif fault == "prefix":
        rows[0]["draw"] += 1
    elif fault == "records":
        extra[0]["draw"] = True
    elif fault == "order":
        extra.reverse()
    elif fault == "endpoints":
        options["last_draw"] = {"date": "2026-01-02", "session": "evening"}
    elif fault == "other_predecessor":
        alternate = [dict(row, draw=42) for row in rows]
        prior = publish(real, alternate, stamp="20260101", candidate=None)
        rows, pred = alternate, prior["sha256"]
    elif fault == "early":
        options["published_utc"] = "2026-01-01T23:59:59.999999Z"
    cand = publish(real, rows + extra, candidate=True, stamp="20260103", predecessor=pred, **options)
    path = real / sr.CANDIDATE_POINTER_NAME
    if fault == "name":
        filename = cand["filename"].replace("2", "٢", 1)
        (real / cand["filename"]).rename(real / filename)
        cand.update(filename=filename, version_id=filename[:-5])
        path.write_text(json.dumps(cand), encoding="ascii")
    elif fault == "duplicate":
        path.write_text('{"dataset_lineage_id":"practice-test-L001",' + path.read_text()[1:])
    elif fault == "lookalike":
        path.write_text('{"datɑset_lineage_id":"practice-test-L001",' + path.read_text()[1:])
    assert sr.main(args(real, "--real"), real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr() == ("", f"REFUSED: {code}\n")


def test_disabled_cli_imports_only_stdlib(tmp_path):
    import subprocess

    script = Path(sr.__file__)
    bootstrap = """
import builtins, runpy, sys
original_import = builtins.__import__
def checked_import(name, *args, **kwargs):
    if name.split('.')[0] in {'numpy', 'utils', 'pool_contract', 'miner'}:
        raise AssertionError(name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = checked_import
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-B", "-c", bootstrap, str(script),
                             *args(tmp_path, "--real")], capture_output=True, text=True)
    assert (result.returncode, result.stdout, result.stderr) == (sr.EXIT_REFUSED, "", "REFUSED: REAL_DISABLED\n")


def test_bound_status_checks_target_after_scan(streams, monkeypatch, capsys):
    real, _, rows, current, binding = streams
    candidate = publish(real, rows + day("2026-01-02"), candidate=True, stamp="20260103",
                        predecessor=current["sha256"])
    scan = sr._check_stream_files

    def change_after_scan(*a, **kw):
        scan(*a, **kw)
        old = real / candidate["filename"]
        filename = old.name.replace("2", "٢", 1)
        old.rename(real / filename)
        candidate.update(filename=filename, version_id=filename[:-5])
        (real / sr.CANDIDATE_POINTER_NAME).write_text(json.dumps(candidate))

    monkeypatch.setattr(sr, "_check_stream_files", change_after_scan)
    assert sr.main(args(real, "--real"), real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == "REFUSED: NOT_A_VERSION_NAME\n"


def test_bound_status_checks_current_order(streams, capsys):
    real, _, rows, _, binding = streams
    current = publish(real, rows[::-1])
    binding = replace(binding, root_digests={current["sha256"]})
    assert sr.main(args(real, "--real"), real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == "REFUSED: REAL_STATUS_INVALID\n"


@pytest.mark.parametrize("additions", [
    [("2030-03-04", "midday"), ("2030-03-05", "evening"), ("2030-03-05", "midday")],
    [("2019-01-25", "evening")],
    [("2000-01-02", "evening"), ("2000-01-03", "evening")],
])
def test_round2_single_session_successors(streams, capsys, additions):
    from utils.dataset_publication import check_publication

    real, _, _, _, binding = streams
    first_date = {"2030": "2030-03-03", "2019": "2019-01-24", "2000": "2000-01-01"}
    rows = day(first_date[additions[0][0][:4]])
    current = publish(real, rows)
    binding = replace(binding, root_digests={current["sha256"]})
    extra = [{"date": date, "session": session, "draw": 17} for date, session in additions]
    publish(real, rows + extra, candidate=True, stamp="20260103", predecessor=current["sha256"])
    check_publication(real / sr.CANDIDATE_POINTER_NAME, root_digests=binding.root_digests)
    assert sr.main(args(real, "--real"), real_binding=binding) == sr.EXIT_OK
    assert capsys.readouterr().out.endswith(" pending\n")


@pytest.mark.parametrize(("current_time", "candidate_time", "code"), [
    (".500000", "", sr.EXIT_OK),
    (".500900", ".500", sr.EXIT_OK),
    (".500000", ".500000", sr.EXIT_OK),
    (".500001", ".500000", sr.EXIT_REFUSED),
])
def test_round2_timestamp_precision(streams, current_time, candidate_time, code):
    real, _, rows, current, binding = streams
    publish(real, rows, published_utc=f"2026-01-02T00:00:00{current_time}Z")
    publish(real, rows + day("2026-01-02"), candidate=True, predecessor=current["sha256"],
            published_utc=f"2026-01-02T00:00:00{candidate_time}Z")
    assert sr.main(args(real, "--real"), real_binding=binding) == code


def test_round2_release_abbreviation(tmp_path):
    assert sr.build_parser().parse_args(args(tmp_path, "--re")).release


def test_round2_binding_copies_digest_set(streams):
    real, _, _, current, _ = streams
    digests = {current["sha256"]}
    binding = sr.RealStreamBinding.for_root(
        real, stream_id="test", lineage="daily3-combined-L001", root_digests=digests)
    digests.clear()
    assert binding.root_digests == frozenset({current["sha256"]})


def test_round2_real_source_refused(streams, capsys):
    real, _, _, _, binding = streams
    assert sr.main(args(real, "--real", "--source", "vault:fixture"),
                   real_binding=binding) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == "REFUSED: REAL_STATUS_SOURCE\n"


def test_round2_equal_candidate(streams, capsys):
    real, _, _, _, binding = streams
    (real / sr.CANDIDATE_POINTER_NAME).write_bytes((real / sr.POINTER_MANIFEST_NAME).read_bytes())
    assert sr.main(args(real, "--real"), real_binding=binding) == sr.EXIT_OK
    assert capsys.readouterr().out == "[dry-run] candidate equals current\n"


# ---- M1 item 6: the real release and the real stage. Everything below is made up under tmp_path. ----
import base64                                                                    # noqa: E402
import fcntl                                                                     # noqa: E402
import multiprocessing                                                           # noqa: E402
import re                                                                        # noqa: E402
import subprocess                                                                # noqa: E402
from types import SimpleNamespace                                                # noqa: E402

from utils import draw_source_decide as source                                   # noqa: E402
from utils import scraper_evidence as evidence                                   # noqa: E402
from utils import scraper_guards as guards                                       # noqa: E402
from utils.dataset_release import release_status                                 # noqa: E402
from utils.staged_label import staged_label                                      # noqa: E402

ARM = "arm_a"
APPROVAL = "data/dataset_staging/approvals/first_release.json"
SCRAPER_CONFIG = (Path(sr.__file__).resolve().parents[1] / sr.SCRAPER_CONFIG_REL).read_bytes()
SCHEDULE = json.loads(SCRAPER_CONFIG)["schedule"]
BASE_ROWS, NEW_ROWS, LATER_ROWS = day("2026-01-01"), day("2026-01-02"), day("2026-01-03")


def epoch(text):
    """2026-01-05T12:00, in UTC, as the scraper writes a request time."""
    return sr.datetime.fromisoformat(text + "+00:00").timestamp()


class Crash(BaseException):
    """The process ends here: nothing in the program may catch it."""


class World:
    """A repository folder with the two configs, a stream root beside it, and a clock."""

    def __init__(self, base, monkeypatch, delay=0):
        self.repo, self.root, self.mp = base / "repo", base / "root", monkeypatch
        (self.repo / "configs").mkdir(parents=True)
        self.first = publish(self.root, BASE_ROWS)
        self.config = {"schema": "tfm.e2e.real_stream.v1", "root": str(self.root), "stream_id": "test",
                       "lineage": "daily3-combined-L001", "delay_config": "configs/delay.json",
                       "primary_arm": ARM}
        self.write("real_stream", self.config)
        self.write("delay", {"schema": sr.SCHEMA_DELAY, "release_delay_seconds": delay})
        self.reserve(self.first["sha256"], 2)
        self.micro, self.n, self.start = 0, 0, "2026-01-05T12:00"
        (self.root / "configs").mkdir()
        (self.root / sr.SCRAPER_CONFIG_REL).write_bytes(SCRAPER_CONFIG)
        monkeypatch.setattr(sr, "_REPO", self.repo)
        monkeypatch.setattr(sr.PC, "utc_now_z", self.now)
        (self.root / "data/dataset_staging/marks").mkdir(parents=True)
        self.image = guards.ImageWait(self.root, self.root / sr.STAGE_LOCK_REL,
                                      self.root / "data/dataset_staging/marks",
                                      self.root / sr.OWNER_NOTICES_REL, 1800)

    def now(self):
        self.micro += 1
        return f"{self.start}:{self.micro // 10**6:02d}.{self.micro % 10**6:06d}Z"

    def write(self, name, obj):
        (self.repo / f"configs/{name}.json").write_text(json.dumps(obj))

    def reserve(self, sha256, count):
        self.write("walk_forward_gate", {
            "slices": {"A": {"start": 0, "end": 1, "state": "active", "dates": ["2026-01-01", "2026-01-01"]}},
            "reservation": {"dataset_sha256": sha256, "record_count": count,
                            "date_session_map_sha256": "0" * 64}})

    def pointer(self, candidate=False):
        name = sr.CANDIDATE_POINTER_NAME if candidate else sr.POINTER_MANIFEST_NAME
        return json.loads((self.root / name).read_text())

    def report(self, rows, run_id, never=(), written=None):
        """A stage report in the scraper's form: every row seen on the official page. `written`: the
        report to bind instead (source_report makes one with the scraper's own writer)."""
        path = self.root / f"data/dataset_staging/runs/{run_id}/stage_report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = [f"{r['date']} {r['session']}" for r in rows]
        only = {**dict.fromkeys(source.SOURCES, "not read"), "official": "agrees"}
        raw = json.dumps({"schema": "tfm.scraper_6p2.stage_report.v1", "append": keys,
                          "key_decisions": [{"key": k, "code": "ACCEPTED", "sources": only} for k in keys],
                          "pages": [{"source": "official", "outcome": "read", "request_time": epoch(self.start),
                                     "first_date": "2026-01-01", "last_date": "2026-01-05"}],
                          "never_drawn": list(never), "waiting": [], "held": [], "deferred": [], "log": [],
                          **(written or {}), "run_id": run_id}).encode()
        path.write_bytes(raw)
        return path, hashlib.sha256(raw).hexdigest()

    def request(self, rows=NEW_ROWS, never=(), written=None, known=None, **change):
        self.n += 1
        run_id, known = f"scraper-{self.n}", known or self.now()
        path, sha = self.report(rows, run_id, never, written)
        sr.PC.append_outcome_known(self.root / sr.OUTCOME_KNOWN_REL,
                                   [(r["date"], r["session"]) for r in rows
                                    if sr.PC.valid_target(r["date"], r["session"])],
                                   known, source="fetch:test", run_id=run_id)
        cur = self.pointer()
        return SimpleNamespace(**{**dict(
            root=str(self.root), rows=tuple(rows), base_version_id=cur["version_id"],
            base_sha256=cur["sha256"], new_lineage=None, known_utc=known, run_id=run_id,
            stage_report_path=str(path), stage_report_sha256=sha,
            image_look=self.image.look_held), **change})

    def stage(self, rows=NEW_ROWS, **change):
        return sr.RealStager().stage(self.request(rows, **change))

    def approve(self, **change):
        cand = self.pointer(True)
        path = self.root / APPROVAL
        path.parent.mkdir(exist_ok=True)
        raw = json.dumps({"words": "yes, release this one", "version_id": cand["version_id"], "sha256": cand["sha256"],
                          "stage_report_sha256": cand["notes"]["stage_report_sha256"], **change}).encode()
        path.write_bytes(raw)
        return ["--backlog", "--owner-approval", str(path),
                "--owner-approval-sha256", hashlib.sha256(raw).hexdigest()]

    def release(self, *more):
        return sr.main(args(self.root, "--real", "--release", *more))

    def grade(self, state="GRADED_HIT", rows=NEW_ROWS):
        cand = self.pointer(True)
        path = self.root / sr.POOL_GRADES_REL
        path.parent.mkdir(exist_ok=True)
        with open(path, "a") as f:
            for r in rows:
                f.write(json.dumps({"schema": sr.PC.SCHEMA_GRADE, "state": state, "arm_id": ARM,
                                    "target": {"date": r["date"], "session": r["session"]},
                                    "grading_version_id": cand["version_id"], "ledger_line": None,
                                    "grading_dataset_sha256": cand["sha256"]}) + "\n")

    def lines(self):
        path = self.root / sr.RELEASE_RECORD_REL
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def shape(self):
        return [(x.get("kind") or x["phase"], x["sha256"][:12]) for x in self.lines()]

    def versions(self):
        return sorted(p.name for p in self.root.glob("daily3-*.json"))

    def files(self):
        """Every byte of the stream; lock files count by name."""
        return {str(p.relative_to(self.root)): p.read_bytes()
                for p in self.root.rglob("*") if p.is_file()}

    def first_release(self):
        assert self.stage().status == "STAGED"
        assert self.release(*self.approve()) == sr.EXIT_OK


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def hidden(world, text):
    """No name, digest or value of an unreleased version, or of any staged one, in `text`."""
    for path in world.root.glob("daily3-*.json"):
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        for word in (path.name, path.stem, sha, sha[:12]):
            assert word not in text
    assert not re.search(r"\b(986|137)\b", text)


def refused(world, capsys, code, *more, exit_code=sr.EXIT_REFUSED):
    assert world.release(*more) == exit_code
    out, err = capsys.readouterr()
    hidden(world, out + err)
    assert err == f"REFUSED: {code}\n" and not out


def crash_after(monkeypatch, n):
    """The process dies right after its n-th durable write. n None: only counts."""
    seen = []
    for name in ("_append_line", "_replace_file", "_write_new_file"):
        def wrapped(*a, _real=getattr(sr, name), _name=name):
            _real(*a)
            seen.append(_name)
            if len(seen) == n:
                raise Crash
        monkeypatch.setattr(sr, name, wrapped)
    return seen


# ---- step 1: the config ----

@pytest.mark.parametrize("mode", [[], ["--release"], ["--stage"]])
def test_i6_no_config_refuses_before_any_stream_file(world, monkeypatch, capsys, mode):
    (world.repo / "configs/real_stream.json").unlink()
    before = world.files()
    monkeypatch.setattr(sr, "stream_paths", lambda root: pytest.fail("entered the stream"))
    assert sr.main(args(world.root, "--real", *mode)) == sr.EXIT_REFUSED
    assert capsys.readouterr() == ("", "REFUSED: REAL_DISABLED\n")
    assert sr.RealStager().stage(SimpleNamespace()).code == "REAL_DISABLED"
    assert world.files() == before


@pytest.mark.parametrize("change", [
    {"schema": None}, {"root": None}, {"stream_id": None}, {"lineage": None}, {"delay_config": None},
    {"primary_arm": None}, {"extra": "x"}, {"schema": "other"}, {"root": "relative"},
    {"root": "/not/there"}, {"lineage": "practice-test-L001"}, {"stream_id": "A!"},
    {"primary_arm": " "}, {"delay_config": "configs/none.json"}, {"delay_config": "../root/x"},
    {"primary_arm": 3}, "not json", "[]", "gate", "gate count",
])
def test_i6_a_bad_config_is_refused(world, capsys, change):
    if change == "gate":
        world.write("walk_forward_gate", {"reservation": {}})
    elif change == "gate count":
        world.reserve(world.first["sha256"], True)
    elif isinstance(change, str):
        (world.repo / "configs/real_stream.json").write_text(change)
    else:
        world.write("real_stream", {k: v for k, v in {**world.config, **change}.items() if v is not None})
    before = world.files()
    refused(world, capsys, "REAL_BINDING_INVALID", "--backlog")
    assert sr.RealStager().stage(SimpleNamespace()).code == "REAL_BINDING_INVALID"
    assert world.files() == before


def test_i6_status_from_the_config_and_a_binding_for_status_only(world, capsys):
    assert sr.main(args(world.root, "--real")) == sr.EXIT_OK
    assert capsys.readouterr().out == "[dry-run] verified current; no candidate\n"
    world.stage()
    capsys.readouterr()
    assert sr.main(args(world.root, "--real")) == sr.EXIT_OK
    assert capsys.readouterr().out == f"[dry-run] {staged_label(world.pointer(True)['version_id'])} pending\n"
    assert sr.main(args(world.root, "--real", "--stage")) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == "REFUSED: REAL_WRITES_DISABLED\n"
    only = replace(sr.load_real_binding(world.repo), settings=None)
    assert sr.main(args(world.root, "--real", "--release"), real_binding=only) == sr.EXIT_REFUSED
    assert capsys.readouterr().err == "REFUSED: REAL_WRITES_DISABLED\n"


def test_i6_command_line_with_a_config(world):
    """The script itself, as the loop will start it: a copy of the program in the made-up repository."""
    source = Path(sr.__file__).resolve().parents[1]
    for name in ("scripts/stage_release.py", "pool_contract.py"):
        (world.repo / name).parent.mkdir(exist_ok=True)
        (world.repo / name).write_bytes((source / name).read_bytes())
    for name in ("miner", "utils", "prng_registry.py"):
        (world.repo / name).symlink_to(source / name)
    run = [sys.executable, "-B", str(world.repo / "scripts/stage_release.py"),
           *args(world.root, "--real")]
    got = subprocess.run(run, capture_output=True, text=True)
    assert (got.returncode, got.stdout, got.stderr) == (0, "[dry-run] verified current; no candidate\n", "")
    got = subprocess.run([*run, "--release"], capture_output=True, text=True)
    assert (got.returncode, got.stdout) == (0, "[release] no candidate pointer; nothing to release\n")


@pytest.mark.parametrize(("more", "code"), [
    (["--delay-config", "x"], "REAL_BINDING_MISMATCH"), (["--primary-arm", ARM], "REAL_BINDING_MISMATCH"),
    (["--source", "vault:x"], "REAL_STATUS_SOURCE"),
])
def test_i6_release_takes_nothing_from_the_command_line(world, capsys, more, code):
    refused(world, capsys, code, *more)


def test_i6_the_new_options_are_not_for_practice(streams, capsys):
    for more in (["--backlog"], ["--owner-approval", "x"], ["--owner-approval-sha256", "x"]):
        assert sr.main(args(streams[1], *more)) == sr.EXIT_REFUSED
        assert "--real --release" in capsys.readouterr().err


# ---- step 1: the release ----

def test_i6_first_release_then_a_graded_one(world, capsys):
    assert world.stage().status == "STAGED"
    cand, raw = world.pointer(True), (world.root / sr.CANDIDATE_POINTER_NAME).read_bytes()
    approval = world.approve()
    capsys.readouterr()
    assert world.release(*approval) == sr.EXIT_OK
    assert cand["version_id"] in capsys.readouterr().out                 # released: the name may show
    assert (world.root / sr.POINTER_MANIFEST_NAME).read_bytes() == raw
    boot, ing, ed = world.lines()
    assert boot == {"schema": sr.SCHEMA_RELEASE, "kind": "bootstrap", "sha256": world.first["sha256"],
                    "record_count": 2, "stream_id": "test", "dataset_lineage_id": "daily3-combined-L001",
                    "at_utc": boot["at_utc"], "reservation_config_sha256": hashlib.sha256(
                        (world.repo / "configs/walk_forward_gate.json").read_bytes()).hexdigest()}
    for line, phase in ((ing, "releasing"), (ed, "released")):
        assert (line["phase"], line["route"], line["sha256"]) == (phase, "backlog", cand["sha256"])
        assert base64.b64decode(line["candidate_pointer_b64"]) == raw
        assert line["candidate_pointer_sha256"] == hashlib.sha256(raw).hexdigest()
        assert line["owner_approval_path"] == approval[2]
        assert line["owner_approval_sha256"] == approval[4]
        assert line["real_stream_config_sha256"] == hashlib.sha256(
            (world.repo / "configs/real_stream.json").read_bytes()).hexdigest()
        assert "kind" not in line and line["primary_arm"] == ARM
    assert ing["run_id"] == ed["run_id"]
    for sha in (world.first["sha256"], cand["sha256"]):
        assert release_status(sha, root=world.root).state == "released"
    before = world.files()
    assert world.release(*approval) == sr.EXIT_OK                        # again: nothing to do
    assert world.files() == before

    assert world.stage(LATER_ROWS).status == "STAGED"
    capsys.readouterr()
    pointer = world.pointer()
    assert world.release() == sr.EXIT_NOT_READY                          # no grade yet
    out, err = capsys.readouterr()
    hidden(world, out + err)
    assert staged_label(world.pointer(True)["version_id"]) in err
    assert (world.pointer(), len(world.lines())) == (pointer, 3)
    world.grade(rows=LATER_ROWS)
    assert world.release() == sr.EXIT_OK
    assert [x[0] for x in world.shape()] == ["bootstrap"] + ["releasing", "released"] * 2
    last = world.lines()[-1]
    assert last["route"] == "graded" and len(last["grade_refs"]) == 2 and "owner_approval_path" not in last


def test_i6_first_release_needs_the_owners_approval(world, capsys):
    world.stage()
    capsys.readouterr()
    before = {**world.files(), "predictions/stage_release.lock": b""}
    good = world.approve()
    altered = [*good[:4], "0" * 64]
    cases = [[], ["--backlog"], good[:3], good[1:], altered,
             world.approve(version_id="daily3-20260102T000000000000Z-" + "0" * 12),
             world.approve(sha256="0" * 64), world.approve(stage_report_sha256="0" * 64)]
    contents = [None] * 5 + [{"version_id": "daily3-20260102T000000000000Z-" + "0" * 12},
                             {"sha256": "0" * 64}, {"stage_report_sha256": "0" * 64}]
    for case, change in zip(cases, contents):
        world.approve(**(change or {}))
        refused(world, capsys, "RELEASE_NOT_AUTHORISED", *case)
    good = world.approve()
    Path(good[2]).write_bytes(Path(good[2]).read_bytes() + b" ")         # altered after he gave the sum
    refused(world, capsys, "RELEASE_NOT_AUTHORISED", *good)
    after = world.files()
    after.pop(APPROVAL)
    after.pop("predictions/pool_grades.jsonl.lock", None)
    assert after == before


def test_i6_a_later_release_takes_no_approval(world, capsys):
    world.first_release()
    world.stage(LATER_ROWS)
    capsys.readouterr()
    refused(world, capsys, "RELEASE_NOT_AUTHORISED", *world.approve())
    assert world.release("--backlog") == sr.EXIT_OK
    assert world.lines()[-1]["route"] == "backlog" and world.lines()[-1]["grade_refs"] == []


@pytest.mark.parametrize("change", [{"dataset_sha256": "0" * 64}, {"record_count": 3}])
def test_i6_the_first_version_must_be_the_reserved_one(world, monkeypatch, capsys, change):
    world.stage()
    binding = sr.load_real_binding(world.repo)
    settings = replace(binding.settings, **{
        {"dataset_sha256": "bootstrap_sha256"}.get(k, "bootstrap_count"): v for k, v in change.items()})
    monkeypatch.setattr(sr, "load_real_binding", lambda repo: replace(binding, settings=settings))
    capsys.readouterr()
    refused(world, capsys, "REAL_STATUS_INVALID", *world.approve())
    assert world.lines() == []


@pytest.mark.parametrize(("fault", "code"), [
    ("lineage", "REAL_LINEAGE"), ("prefix", "REAL_LINEAGE_UNPROVEN"), ("not current", "REAL_LINEAGE_UNPROVEN"),
    ("midday last", "REAL_LINEAGE_UNPROVEN"), ("no notes", "STAGE_REPORT_MISMATCH"),
    ("report", "STAGE_REPORT_MISMATCH"), ("report gone", "STAGE_REPORT_MISMATCH"),
])
def test_i6_what_does_not_follow_is_not_released(world, capsys, fault, code):
    path, sha = world.report(NEW_ROWS, "scraper-x")
    notes = {"source": "fetch:scraper-x", "stage_report_sha256": sha,
             "stage_report_path": str(path.relative_to(world.root))}
    rows, options, pred = BASE_ROWS + NEW_ROWS, {"notes": notes}, world.first["sha256"]
    if fault == "lineage":
        options["dataset_lineage_id"] = "daily3-combined-L002"
    elif fault == "prefix":
        rows = [dict(rows[0], draw=1), *rows[1:]]
    elif fault == "not current":
        pred = publish(world.root, rows, stamp="20260103", candidate=None, predecessor=pred)["sha256"]
        rows = rows + LATER_ROWS
    elif fault == "midday last":
        rows = BASE_ROWS + NEW_ROWS[1:]
    elif fault == "no notes":
        options = {}
    elif fault == "report":
        path.write_bytes(path.read_bytes() + b" ")
    else:
        path.unlink()
    publish(world.root, rows, candidate=True, stamp="20260104", predecessor=pred, **options)
    before = world.files()
    refused(world, capsys, code, "--backlog")
    assert world.files() == before                                       # no lock file either


@pytest.mark.parametrize("repeat_with", ["same", "new grades"])
def test_i6_release_crash_after_every_write(tmp_path, monkeypatch, repeat_with):
    graded = repeat_with == "new grades"
    total = 3 if graded else 4
    for n in [*range(1, total + 1), None]:
        with monkeypatch.context() as mp:
            w = World(tmp_path / f"{graded}{n}", mp)
            w.stage()
            more = w.approve()
            if graded:
                assert w.release(*more) == sr.EXIT_OK
                w.stage(LATER_ROWS)
                w.grade(rows=LATER_ROWS)
                more = []
            old = len(w.lines())
            with mp.context() as inner:
                seen = crash_after(inner, n)
                if n is None:
                    assert w.release(*more) == sr.EXIT_OK
                    assert len(seen) == total
                else:
                    with pytest.raises(Crash):
                        w.release(*more)
            cand = w.pointer(True)
            if graded and n == 1:                                        # the facts have changed since
                w.grade("ERROR_SEAL_DAMAGED", LATER_ROWS)
            assert w.release(*more) == sr.EXIT_OK
            assert w.pointer() == cand
            want = ["releasing", "released"] if graded else ["bootstrap", "releasing", "released"]
            if graded and n == 1:
                want = ["releasing"] + want                              # the new facts need their line
                assert len(w.lines()[-2]["not_counted"]) == len(w.lines()[-1]["not_counted"]) == 2
            assert [x[0] for x in w.shape()[old:]] == want
            assert release_status(cand["sha256"], root=w.root).reason == "CURRENT_POINTER"
            before = w.files()
            assert w.release(*more) == sr.EXIT_OK
            assert w.files() == before


@pytest.mark.parametrize("kind", [
    {"kind": "root", "phase": "completed", "placement": "main"},
    {"kind": "root", "phase": "intent", "placement": "beside"},
    {"kind": "pending_root"}, {"kind": "withdrawn"}, {"kind": "bootstrap"},
])
@pytest.mark.parametrize("where", ["after", "alone"])
def test_i6_the_repair_copies_a_releasing_line_only(world, kind, where):
    """Attack l079a D1: a root line behind 'releasing', then a crash behind the pointer move."""
    from utils.dataset_release import _read_release_record as read

    world.stage()
    if where == "after":
        with world.mp.context() as mp:
            crash_after(mp, 3)
            with pytest.raises(Crash):
                world.release(*world.approve())
    else:
        (world.root / sr.POINTER_MANIFEST_NAME).write_bytes((world.root / sr.CANDIDATE_POINTER_NAME).read_bytes())
    sha = world.pointer()["sha256"]
    sr._append_line(world.root / sr.RELEASE_RECORD_REL, {"schema": sr.SCHEMA_RELEASE, "sha256": sha, **kind})
    before = world.lines()
    assert world.release() == sr.EXIT_OK
    added = world.lines()[len(before):]
    if where == "after":
        (line,) = added
        assert line["phase"] == "released" and line["recovered"] is True and "kind" not in line
        assert line["run_id"] == before[1]["run_id"]
    else:
        assert added == []
    record, error = read(str(world.root / sr.RELEASE_RECORD_REL))
    assert error is None and (sha in record.released) == (where == "after" or kind["kind"] == "bootstrap")
    assert release_status(sha, root=world.root).state == (
        "not_released" if kind["kind"] == "withdrawn" else "released")
    # the grader's own reader of the same record
    assert sr.PC.released_not_counted(world.root / sr.RELEASE_RECORD_REL)[1] is None


def test_i6_delay_and_a_seal_damaged_draw(tmp_path, monkeypatch, capsys):
    world = World(tmp_path, monkeypatch, delay=1)
    world.stage()
    capsys.readouterr()
    assert world.release(*world.approve()) == sr.EXIT_NOT_READY
    assert "release delay 1 s" in capsys.readouterr().err
    assert world.lines() == []                                           # no bootstrap line either
    world.micro += 10**6
    assert world.release(*world.approve()) == sr.EXIT_OK
    world.stage(LATER_ROWS)
    world.grade("ERROR_SEAL_DAMAGED", LATER_ROWS)
    world.micro += 10**6
    cand = world.pointer(True)
    with world.mp.context() as mp:                                       # stop before the release
        mp.setattr(sr, "_append_line", lambda *a: (_ for _ in ()).throw(Crash()))
        with pytest.raises(Crash):
            world.release()
    notices = (world.root / sr.OWNER_NOTICES_REL).read_text()
    hidden(world, notices)
    lines = [json.loads(x) for x in notices.splitlines()]
    assert [x["staged_label"] for x in lines] == [staged_label(cand["version_id"])] * 2
    # the grader's notice of the same key is the same notice: no second line from either side
    g = json.loads((world.root / sr.POOL_GRADES_REL).read_text().splitlines()[-1])
    assert not sr.PC.append_owner_notice(world.root / sr.OWNER_NOTICES_REL,
                                         sr.PC.owner_notice_for_grade(g, written_by="grader"))
    assert world.release() == sr.EXIT_OK
    assert len(world.lines()[-1]["seal_damaged_not_counted"]) == 2
    assert (world.root / sr.OWNER_NOTICES_REL).read_text() == notices


def test_i6_the_pointer_that_is_released_is_the_one_that_was_checked(world, monkeypatch, capsys):
    world.stage()
    more = world.approve()
    checks = sr._release_checks

    def swapped(*a):
        info = checks(*a)
        path = world.root / sr.CANDIDATE_POINTER_NAME
        path.write_bytes(path.read_bytes() + b"\n")
        return info
    monkeypatch.setattr(sr, "_release_checks", swapped)
    capsys.readouterr()
    refused(world, capsys, "REAL_STATUS_INVALID", *more)
    assert world.pointer() == world.first and world.lines() == []


# ---- step 2: the stage ----

def test_i6_stage(world, capsys):
    before = world.files()
    req = world.request()
    got = sr.RealStager().stage(req)
    cand = world.pointer(True)
    assert (got.status, got.version_id) == ("STAGED", cand["version_id"])
    assert cand["version_id"] not in repr(got)
    out, err = capsys.readouterr()
    assert (out, err) == (f"[stage] staged {staged_label(cand['version_id'])}\n", "")
    body = (world.root / cand["filename"]).read_bytes()
    assert json.loads(body) == BASE_ROWS + NEW_ROWS and hashlib.sha256(body).hexdigest() == cand["sha256"]
    assert cand["notes"] == {"source": f"fetch:{req.run_id}", "outcome_known_utc": req.known_utc,
                             "stage_report_sha256": req.stage_report_sha256,
                             "stage_report_path": f"data/dataset_staging/runs/{req.run_id}/stage_report.json"}
    assert (cand["last_draw"], cand["predecessor_sha256"]) == (
        {"date": "2026-01-02", "session": "midday"}, world.first["sha256"])
    after = world.files()
    assert {k: after[k] for k in before} == before and world.lines() == []

    held = world.files()                                                 # the same rows again
    got = world.stage()
    assert (got.status, got.version_id) == ("NO_CHANGE", None)
    got = world.stage(NEW_ROWS + LATER_ROWS)                             # another candidate stands
    assert (got.status, got.code) == ("WAITS", "CANDIDATE_NOT_RELEASED")
    now = world.files()
    assert {k: now[k] for k in held if "outcome_known" not in k} == {
        k: v for k, v in held.items() if "outcome_known" not in k}
    assert len(world.versions()) == 2
    out, err = capsys.readouterr()
    hidden(world, out + err)


def test_i6_stage_binding(world, capsys):
    before = world.files()
    for change, code in (({"root": str(world.repo)}, "REAL_BINDING_MISMATCH"),
                         ({"new_lineage": ("2026-01-01", "evening")}, "REAL_LINEAGE")):
        assert world.stage(**change).code == code
    after = world.files()
    assert "predictions/stage_release.lock" not in after
    assert world.versions() == [world.first["filename"]] and before.items() <= after.items()


@pytest.mark.parametrize("fault", ["sum", "outside", "run", "append", "order", "link", "gone", "schema"])
def test_i6_stage_report(world, tmp_path, fault):
    req = world.request()
    path = Path(req.stage_report_path)
    if fault == "sum":
        path.write_bytes(path.read_bytes() + b" ")
    elif fault == "outside":
        other = world.root / "stage_report.json"
        other.write_bytes(path.read_bytes())
        req.stage_report_path = str(other)
    elif fault == "run":
        req.run_id = "scraper-other"
    elif fault == "append":
        req.rows = req.rows + tuple(LATER_ROWS)
    elif fault == "order":
        req.rows = req.rows[::-1]
    elif fault == "link":
        real = path.rename(path.with_name("real.json"))
        path.symlink_to(real)
    elif fault == "gone":
        path.unlink()
    else:
        raw = path.read_bytes().replace(b"stage_report.v1", b"stage_report.v2")
        path.write_bytes(raw)
        req.stage_report_sha256 = hashlib.sha256(raw).hexdigest()
    got = sr.RealStager().stage(req)
    assert (got.status, got.code) == ("REFUSED", "STAGE_REPORT_MISMATCH")
    assert len(world.versions()) == 1 and not (world.root / "predictions/stage_release.lock").exists()


@pytest.mark.parametrize("fault", ["base", "base name", "midday last", "date split", "old", "field", "value",
                                   "none", "twice"])
def test_i6_stage_bounds(world, capsys, fault):
    rows, change = NEW_ROWS, {}
    if fault == "base":
        change["base_sha256"] = "0" * 64
    elif fault == "base name":
        change["base_version_id"] = "daily3-20260102T000000000000Z-" + "0" * 12
    elif fault == "midday last":
        rows = NEW_ROWS + LATER_ROWS[1:]
    elif fault == "date split":
        world.first = publish(world.root, BASE_ROWS[:1])                 # ends on an evening
        world.reserve(world.first["sha256"], 1)
        rows = BASE_ROWS[1:] + NEW_ROWS
    elif fault == "old":
        world.first = publish(world.root, day("1999-12-30"))
        world.reserve(world.first["sha256"], 2)
        rows = day("1999-12-31")
    elif fault == "field":
        rows = [dict(NEW_ROWS[0], note="x"), NEW_ROWS[1]]
    elif fault == "value":
        rows = [dict(NEW_ROWS[0], draw=1000), NEW_ROWS[1]]
    elif fault == "none":
        rows = []
    else:
        rows = [NEW_ROWS[0], *NEW_ROWS]
    versions = world.versions()
    got = world.stage(rows, **change)
    assert (got.status, got.code) == ("REFUSED", "REAL_LINEAGE_UNPROVEN")
    assert world.versions() == versions and not (world.root / sr.CANDIDATE_POINTER_NAME).exists()
    out, err = capsys.readouterr()
    hidden(world, out + err)


def test_i6_bounds_function_alone():
    keys = [("2026-01-02", "evening"), ("2026-01-02", "midday")]
    assert sr._append_bounds(BASE_ROWS, BASE_ROWS + NEW_ROWS) == keys
    changed = [dict(BASE_ROWS[0], draw=1), BASE_ROWS[1]]
    for old, new in ((BASE_ROWS, changed + NEW_ROWS), (BASE_ROWS, NEW_ROWS), (BASE_ROWS, BASE_ROWS),
                     ([], NEW_ROWS), (BASE_ROWS, BASE_ROWS + ["x"])):
        with pytest.raises(sr.Refused, match="^REAL_LINEAGE_UNPROVEN$"):
            sr._append_bounds(old, new)


def test_i6_stage_needs_the_known_line_and_the_clock(world, capsys):
    req = world.request()
    (world.root / sr.OUTCOME_KNOWN_REL).unlink()
    assert sr.RealStager().stage(req).status == "REFUSED"
    assert "no outcome-known line" in capsys.readouterr().err
    req = world.request(known_utc="2026-01-06T00:00:00.000000Z")
    assert sr.RealStager().stage(req).status == "REFUSED"
    assert "clock is behind" in capsys.readouterr().err
    assert len(world.versions()) == 1


def test_i6_stage_label_in_use(world, monkeypatch):
    req = world.request()
    monkeypatch.setattr(sr.PC, "utc_now_z", lambda: "2026-01-05T12:00:09.000000Z")
    publish(world.root, [dict(r, draw=5) for r in BASE_ROWS], candidate=None)
    (world.root / f"daily3-20260105T120009000000Z-{'0' * 12}.json").write_text("[]")
    versions = world.versions()
    assert sr.RealStager().stage(req).code == "LABEL_IN_USE"
    assert world.versions() == versions


def test_i6_stage_looks_for_an_image_under_its_own_lock(world):
    """The real ImageWait. Its plain look() takes the stage lock and could only say 'cannot tell'."""
    marks = world.root / "data/dataset_staging/marks"
    assert world.stage(image_look=world.image.look).status == "WAITS"    # what every stage did before
    (marks / "image_running").write_text("{}")
    assert world.stage().code == "IMAGE_RUNNING_OR_NOT_KNOWN"
    (marks / "image_running").unlink()
    marks.chmod(0)
    try:
        if os.access(marks, os.R_OK):
            pytest.skip("this account reads every folder")
        assert world.stage().status == "WAITS"
    finally:
        marks.chmod(0o700)
    assert len(world.versions()) == 1 and not (world.root / sr.CANDIDATE_POINTER_NAME).exists()
    assert world.stage().status == "STAGED"


def test_i6_stage_crash_after_every_write(tmp_path, monkeypatch, capsys):
    for n in (1, 2, 3, None):
        with monkeypatch.context() as mp:
            w = World(tmp_path / str(n), mp)
            w.stage()
            with mp.context() as inner:                                  # the release's end line is lost
                crash_after(inner, 3)
                with pytest.raises(Crash):
                    w.release(*w.approve())
            assert w.shape()[-1][0] == "releasing"
            with mp.context() as inner:
                seen = crash_after(inner, n)
                if n is None:
                    assert w.stage(LATER_ROWS).status == "STAGED"
                    assert seen == ["_append_line", "_write_new_file", "_replace_file"]
                else:
                    with pytest.raises(Crash):
                        w.stage(LATER_ROWS)
            versions = w.versions()
            got = w.stage(LATER_ROWS)
            assert got.status == ("NO_CHANGE" if n in (3, None) else "STAGED")
            assert [x[0] for x in w.shape()] == ["bootstrap", "releasing", "released"]
            assert len(w.versions()) == 3 and (n == 1 or w.versions() == versions)
            cand = w.pointer(True)
            assert cand["filename"] == w.versions()[-1]
            assert cand["published_utc"] == sr._stamp(sr.datetime.strptime(
                cand["version_id"][7:28], "%Y%m%dT%H%M%S%f"))[1]
            assert cand["notes"]["outcome_known_utc"] < cand["published_utc"]
            w.grade(rows=LATER_ROWS)
            assert w.release() == sr.EXIT_OK


def test_i6_a_left_file_older_than_the_released_version_is_not_taken_over(world):
    """Four rows staged, a crash before the pointer; then two of them are released on their own."""
    with world.mp.context() as mp:
        crash_after(mp, 1)
        with pytest.raises(Crash):
            world.stage(NEW_ROWS + LATER_ROWS)
    old = world.versions()[-1]
    world.first_release()
    assert world.stage(LATER_ROWS).status == "STAGED"
    cand = world.pointer(True)
    assert cand["filename"] != old and cand["filename"][30:] == old[30:]
    assert cand["published_utc"] > world.pointer()["published_utc"]


def test_i6_no_exception_leaves_the_stage(world, monkeypatch, capsys):
    for error in (ValueError, OSError, MemoryError, KeyError, RecursionError):
        def bad(final, data):
            raise error(f"{final} {data!r}")
        monkeypatch.setattr(sr, "_write_new_file", bad)
        got = world.stage()
        assert (got.status, got.version_id, got.code) == ("REFUSED", None, "REAL_STATUS_INVALID")
        assert capsys.readouterr() == ("", "REFUSED: REAL_STATUS_INVALID\n")


def test_i6_nothing_leaves_before_the_release(world, tmp_path, monkeypatch, capfd):
    """Names, digests and values: in everything printed, also by a module that prints a name itself,
    in two pieces, and in every file outside the root."""
    monkeypatch.setattr(sys, "stdout", os.fdopen(os.dup(1), "w"))
    monkeypatch.setattr(sys, "stderr", os.fdopen(os.dup(2), "w"))
    write = sr._write_new_file

    def loud(final, data):
        write(final, data)
        name, sha = final.name, hashlib.sha256(data).hexdigest()
        sys.stdout.write(f"wrote {name[:20]}")
        sys.stdout.flush()
        print(name[20:], sha, sha.upper(), flush=True)
        print(final.stem, sha[:12], file=sys.stderr, end="")
    monkeypatch.setattr(sr, "_write_new_file", loud)
    assert world.stage().status == "STAGED"
    sr.main(args(world.root, "--real"))
    world.release()
    world.first_release_args = world.approve()
    checks = sr._release_checks

    def refuses(a, p, cur, cand, **_):
        raise sr.NotReady(f"{cand.path} {cand.sha256} {cur.version_id}")
    monkeypatch.setattr(sr, "_release_checks", refuses)
    assert world.release(*world.first_release_args) == sr.EXIT_NOT_READY
    monkeypatch.setattr(sr, "_release_checks", checks)
    sys.stdout.flush()
    sys.stderr.flush()
    out, err = capfd.readouterr()
    label = staged_label(world.pointer(True)["version_id"])
    assert f"wrote {label}" in out and label in err
    sha = world.pointer(True)["sha256"]
    for text in (out + err, (out + err).lower()):
        hidden(world, text)
        assert sha not in text
    for path in tmp_path.rglob("*"):
        if path.is_file() and world.root not in path.parents:
            text = path.read_text()
            if path.name == "walk_forward_gate.json":
                text = text.replace(world.first["sha256"], "")           # the first version's own config
            hidden(world, text)


# ---- two processes at once ----

def _child(world, what, more, gate, done):
    sys.stdout = sys.stderr = open(os.devnull, "w")
    gate.wait()
    if what == "stage":
        done.put((what, sr.RealStager().stage(more).status))
    else:
        done.put((what, world.release(*more)))


@pytest.mark.parametrize("pair", ["release beside release", "stage beside release"])
def test_i6_two_processes(tmp_path, monkeypatch, pair):
    ctx = multiprocessing.get_context("fork")
    for n in range(6):
        with monkeypatch.context() as mp:
            w = World(tmp_path / str(n), mp)
            w.first_release()
            w.stage(LATER_ROWS)
            w.grade(rows=LATER_ROWS)
            cand = w.pointer(True)
            jobs = [("release", [])]
            jobs.append(("release", []) if pair.startswith("release") else
                        ("stage", w.request(LATER_ROWS + day("2026-01-04"))))
            gate, done = ctx.Event(), ctx.Queue()
            kids = [ctx.Process(target=_child, args=(w, *job, gate, done)) for job in jobs]
            for kid in kids:
                kid.start()
            gate.set()
            got = sorted((done.get(timeout=60) for _ in kids), key=str)
            for kid in kids:
                kid.join(60)
            assert ("release", 0) in got
            assert w.pointer() == cand
            assert [x[0] for x in w.shape()] == ["bootstrap"] + ["releasing", "released"] * 2
            if pair.startswith("stage"):                                 # it waits, or its base has moved
                assert dict(got)["stage"] in ("WAITS", "REFUSED")
                assert w.pointer(True) == cand


# ---- item 6, fix round 1 (attack l094a) ----

def killed_between_the_names(w, do):
    """The process dies after a version file has its final name and before the first name is gone."""
    with w.mp.context() as mp:
        unlink = os.unlink

        def dies(path, *a, **k):
            if os.fspath(path).endswith(".part"):
                raise Crash
            return unlink(path, *a, **k)
        mp.setattr(os, "unlink", dies)
        with pytest.raises(Crash):
            do()
    left = [f for f in w.root.iterdir() if f.name.endswith(".part")]
    assert len(left) == 1 and left[0].lstat().st_nlink == 2
    return left[0]


def kill_world(base, mp, kind):
    """A stream whose first stage, later stage, or later stage that repairs the record was killed
    there. Returns the world and the rows of that stage."""
    w = World(base, mp)
    rows = NEW_ROWS
    if kind != "first stage":
        w.stage()
        rows = LATER_ROWS
        if kind == "later stage":
            assert w.release(*w.approve()) == sr.EXIT_OK
        else:                                                            # the release's end line is lost
            with mp.context() as inner:
                crash_after(inner, 3)
                with pytest.raises(Crash):
                    w.release(*w.approve())
    killed_between_the_names(w, lambda: w.stage(rows))
    return w, rows


@pytest.mark.parametrize("kind", ["first stage", "later stage", "stage that repairs the record"])
@pytest.mark.parametrize("order", ["same", "status first", "more rows", "release first", "other rows"])
def test_i6_fix1_a_kill_between_the_two_names_shuts_nothing(tmp_path, monkeypatch, capsys, kind, order):
    w, rows = kill_world(tmp_path, monkeypatch, kind)
    old, never = w.versions()[-1], ()
    capsys.readouterr()
    if order == "status first":
        before = w.files()
        assert sr.main(args(w.root, "--real")) == sr.EXIT_OK             # nobody is at work
        out, err = capsys.readouterr()
        assert out.endswith(sr.LEFT_OVER + "the next stage or --real --release clears it\n") and not err
        assert w.files() == before
    elif order == "release first":
        assert w.release() == sr.EXIT_OK                                 # nothing to release, and healed
        assert "nothing to release" in capsys.readouterr().out
        assert not list(w.root.glob(".daily3-*.part"))
        assert sr.main(args(w.root, "--real")) == sr.EXIT_OK
    elif order == "more rows":
        rows = rows + day("2026-01-04")
        if kind == "first stage":                                       # the 3rd is not among them
            never = [f"2026-01-03 {s}" for s in source.SESSIONS]
    elif order == "other rows":
        rows = day("2026-01-04")                                        # what lies between: never drawn
        never = [f"2026-01-{d} {s}" for d in ("02", "03") for s in source.SESSIONS]
    assert w.stage(rows, never=never).status == "STAGED"
    assert not list(w.root.glob(".daily3-*.part"))
    assert all(f.lstat().st_nlink == 1 for f in w.root.glob("daily3-*.json"))
    assert (w.pointer(True)["filename"] == old) == (order not in ("more rows", "other rows"))
    w.grade(rows=rows)
    assert w.release(*([] if kind != "first stage" else w.approve())) == sr.EXIT_OK
    assert w.pointer() == w.pointer(True)
    assert [x[0] for x in w.shape()] == ["bootstrap"] + ["releasing", "released"] * (1 + (kind != "first stage"))


@pytest.mark.parametrize("fault", ["another name", "another folder", "another version's name", "a third name",
                                   "a like name on another file", "no number", "on the pointer", "no version name",
                                   "on the publication record"])
def test_i6_fix1_any_other_second_name_is_refused(world, capsys, fault):
    world.first_release()
    version = world.root / world.pointer()["filename"]
    own = world.root / f".{version.name}.123.part"
    more = [own]
    if fault == "another name":
        more = [world.root / "copy.json"]
    elif fault == "another folder":
        more = [world.root / "data" / own.name]
    elif fault == "another version's name":
        more = [world.root / f".{world.first['filename']}.123.part"]
    elif fault == "a third name":
        more = [own, world.root / f".{version.name}.124.part"]
    elif fault == "a like name on another file":
        own.write_bytes(version.read_bytes())
        more = [world.root / "copy.json"]
    elif fault == "no number":
        more = [world.root / f".{version.name}.x.part"]
    elif fault == "on the pointer":
        version = world.root / sr.CANDIDATE_POINTER_NAME
        more = [world.root / f".{version.name}.123.part"]
    elif fault == "on the publication record":                           # item 24's file, a stream file too
        version = world.root / sr.RP.PUBLICATION_NAME
        version.write_text("{}")
        more = [world.root / f".{version.name}.123.part"]
    elif fault == "no version name":
        old = version.read_bytes()
        version = world.root / version.name.replace("2", "\u0662", 1)
        version.write_bytes(old)
        more = [world.root / f".{version.name}.123.part"]
    for name in more:
        os.link(version, name)
    req = world.request(LATER_ROWS)
    before = world.files()
    capsys.readouterr()
    refused(world, capsys, "STREAM_ISOLATION")
    assert sr.main(args(world.root, "--real")) == sr.EXIT_REFUSED
    assert sr.RealStager().stage(req).code == "STREAM_ISOLATION"
    assert world.files() == before


def test_i6_fix1_a_look_while_a_stage_writes_says_wait(world, capsys):
    """Status and release in the moment in which the version file has two names, the stage held there."""
    world.first_release()
    req, unlink, got = world.request(LATER_ROWS), os.unlink, []
    capsys.readouterr()

    def looks(path, *a, **k):
        if os.fspath(path).endswith(".part") and not got:
            got.append(None)
            before = world.files()
            with world.mp.context() as mp:                               # a wait here would never end
                mp.setattr(sr.PC, "file_lock", lambda path: pytest.fail("waits for the stage"))
                for mode in ([], ["--release"]):
                    got.append((sr.main(args(world.root, "--real", *mode)), capsys.readouterr()))
            assert world.files() == before
        return unlink(path, *a, **k)
    world.mp.setattr(os, "unlink", looks)
    assert sr.RealStager().stage(req).status == "STAGED"
    assert got[1:] == [(sr.EXIT_NOT_READY, ("", "NOT READY: STAGE_AT_WORK\n"))] * 2
    assert sr.main(args(world.root, "--real")) == sr.EXIT_OK
    assert world.release() == sr.EXIT_NOT_READY                          # no grade yet


@pytest.mark.parametrize("change", ["gone", "damaged", "arm", "spaces"])
@pytest.mark.parametrize("what", ["stage", "release", "release at the grades"])
def test_i6_fix1_the_config_is_read_again_under_the_lock(world, monkeypatch, capsys, what, change):
    world.first_release()
    req = world.request(LATER_ROWS)
    if what != "stage":
        assert sr.RealStager().stage(req).status == "STAGED"
        world.grade(rows=LATER_ROWS)
    config = world.repo / "configs/real_stream.json"
    good, lock, before = config.read_text(), sr.PC.file_lock, world.files()
    waits_at = sr.POOL_GRADES_REL if what.endswith("grades") else sr.STAGE_LOCK_REL

    @sr.contextlib.contextmanager
    def after_a_wait(path):
        with lock(path):
            if path == world.root / waits_at:
                if change == "gone":
                    config.unlink()
                else:
                    config.write_text({"damaged": "{", "arm": good.replace(ARM, "arm_b"),
                                       "spaces": good + "\n"}[change])
            yield
    capsys.readouterr()
    with monkeypatch.context() as mp:
        mp.setattr(sr.PC, "file_lock", after_a_wait)
        want = "REAL_DISABLED" if change == "gone" else "REAL_BINDING_INVALID"
        if what == "stage":
            assert sr.RealStager().stage(req).code == want
        else:
            refused(world, capsys, want)
    after = world.files()
    after.pop(sr.POOL_GRADES_REL + ".lock", None)                        # an empty lock file, no more
    before.pop(sr.POOL_GRADES_REL + ".lock", None)
    assert after == before
    config.write_text(good)
    if what == "stage":
        assert world.stage(LATER_ROWS).status == "STAGED"
    else:
        assert world.release() == sr.EXIT_OK


def test_i6_fix1_nothing_is_taken_away_when_the_config_is_gone(world):
    """The left-over second name too is touched only after the config was read again."""
    part = killed_between_the_names(world, world.stage)
    config, lock = world.repo / "configs/real_stream.json", sr.PC.file_lock
    req = world.request()

    @sr.contextlib.contextmanager
    def after_a_wait(path):
        with lock(path):
            config.unlink()
            yield
    world.mp.setattr(sr.PC, "file_lock", after_a_wait)
    assert sr.RealStager().stage(req).code == "REAL_DISABLED"
    assert part.exists()


def test_i6_fix1_a_record_is_not_repaired_when_the_config_is_gone(world, capsys):
    """The release that only writes a lost end line does not come as far as the grades."""
    world.stage()
    more = world.approve()
    with world.mp.context() as mp:
        crash_after(mp, 3)
        with pytest.raises(Crash):
            world.release(*more)
    config, lock, before = world.repo / "configs/real_stream.json", sr.PC.file_lock, world.files()

    @sr.contextlib.contextmanager
    def after_a_wait(path):
        with lock(path):
            config.unlink()
            yield
    world.mp.setattr(sr.PC, "file_lock", after_a_wait)
    capsys.readouterr()
    refused(world, capsys, "REAL_DISABLED")
    assert world.files() == before


def test_i6_fix1_a_binding_handed_in_by_python_has_no_file(world):
    world.stage()
    more, binding = world.approve(), sr.load_real_binding(world.repo)
    (world.repo / "configs/real_stream.json").unlink()
    assert sr.main(args(world.root, "--real", "--release", *more), real_binding=binding) == sr.EXIT_OK


# the planted faults that nothing caught (l094a, point 17); N24 stands in test_scraper_u4.py

def test_i6_fix1_a_config_field_given_twice(world, capsys):                                     # N1
    config = world.repo / "configs/real_stream.json"
    config.write_text(config.read_text().replace("{", '{"primary_arm": "arm_b", ', 1))
    refused(world, capsys, "REAL_BINDING_INVALID")


def test_i6_fix1_a_delay_file_outside_the_repository(world, capsys):                            # N2
    (world.repo.parent / "delay.json").write_text((world.repo / "configs/delay.json").read_text())
    world.write("real_stream", {**world.config, "delay_config": "../delay.json"})
    refused(world, capsys, "REAL_BINDING_INVALID")


def test_i6_fix1_a_root_behind_a_link(world, capsys):                                           # N3
    link = world.root.parent / "link"
    link.symlink_to(world.root)
    world.write("real_stream", {**world.config, "root": str(link)})
    refused(world, capsys, "REAL_BINDING_INVALID")


@pytest.mark.parametrize("what", ["stage", "release"])
def test_i6_fix1_the_files_are_looked_at_again_under_the_lock(world, monkeypatch, capsys, what):  # N4, N5
    """While the caller waits, an older version file gets a second name that is not ours."""
    world.first_release()
    req, lock = world.request(LATER_ROWS), sr.PC.file_lock
    if what == "release":
        assert sr.RealStager().stage(req).status == "STAGED"
        world.grade(rows=LATER_ROWS)
    before = (world.pointer(), world.pointer(True), world.lines(), world.versions())

    @sr.contextlib.contextmanager
    def after_a_wait(path):
        with lock(path):
            if not (world.root / "copy").exists():
                os.link(world.root / world.first["filename"], world.root / "copy")
            yield
    capsys.readouterr()
    monkeypatch.setattr(sr.PC, "file_lock", after_a_wait)
    if what == "stage":
        assert sr.RealStager().stage(req).code == "STREAM_ISOLATION"
    else:
        refused(world, capsys, "STREAM_ISOLATION")
    assert (world.pointer(), world.pointer(True), world.lines(), world.versions()) == before


def test_i6_fix1_the_successor_is_asked_again_under_the_lock(world, monkeypatch, capsys):       # N6
    """While the release waits, the report that staged the candidate changes."""
    world.first_release()
    world.stage(LATER_ROWS)
    world.grade(rows=LATER_ROWS)
    lock, before = sr.PC.file_lock, world.lines()

    @sr.contextlib.contextmanager
    def after_a_wait(path):
        with lock(path):
            (world.root / world.pointer(True)["notes"]["stage_report_path"]).write_text("{}")
            yield
    capsys.readouterr()
    monkeypatch.setattr(sr.PC, "file_lock", after_a_wait)
    refused(world, capsys, "STAGE_REPORT_MISMATCH")
    assert world.lines() == before


def test_i6_fix1_the_pointers_digest_is_hidden_too(world, capsys):                              # N9
    world.stage()
    raw = (world.root / sr.CANDIDATE_POINTER_NAME).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()

    def shows(*a, **_):
        raise sr.NotReady(f"pointer {sha}")
    world.mp.setattr(sr, "_release_checks", shows)
    capsys.readouterr()
    assert world.release(*world.approve()) == sr.EXIT_NOT_READY
    text = "".join(capsys.readouterr())
    assert text.startswith("NOT READY: pointer staged-") and sha not in text


def test_i6_fix1_the_end_line_belongs_to_the_line_that_stands(world):                           # N10
    world.stage()
    more = world.approve()
    with world.mp.context() as mp:
        crash_after(mp, 2)
        with pytest.raises(Crash):
            world.release(*more)
    world.mp.setattr(os, "getpid", lambda: 999999999)                    # the repeat is another process
    assert world.release(*more) == sr.EXIT_OK
    start, end = world.lines()[-2:]
    assert (start["phase"], end["phase"]) == ("releasing", "released")
    assert start["run_id"] == end["run_id"] and not end["run_id"].endswith("-999999999")


def test_i6_fix1_the_same_moment_as_the_last_publication(world):                                # N12
    world.first_release()
    world.request(LATER_ROWS)                                            # its known lines are older
    path, sha = world.report(LATER_ROWS, "scraper-same")
    published = world.pointer()["published_utc"]
    req = world.request(LATER_ROWS, run_id="scraper-same", stage_report_path=str(path),
                        stage_report_sha256=sha, known_utc="2026-01-05T12:00:00.000001Z")
    log = world.root / sr.OUTCOME_KNOWN_REL
    log.write_text(re.sub(r"2026-01-05T[0-9:.]+Z", "2026-01-05T12:00:00.000001Z", log.read_text()))
    versions = world.versions()
    world.mp.setattr(sr.PC, "utc_now_z", lambda: published)
    got = sr.RealStager().stage(req)                                     # the clock, not LABEL_IN_USE
    assert (got.status, got.code) == ("REFUSED", "REAL_STATUS_INVALID")
    assert world.versions() == versions
    later = published[:-2] + str(int(published[-2]) + 1) + "Z"
    world.mp.setattr(sr.PC, "utc_now_z", lambda: later)
    assert sr.RealStager().stage(req).status == "STAGED"


def test_i6_fix1_a_left_file_with_the_same_twelve_digits_only(world):                           # N13
    with world.mp.context() as mp:
        crash_after(mp, 1)
        with pytest.raises(Crash):
            world.stage()
    left = world.root / world.versions()[-1]
    other = json.loads(left.read_text())
    other[-1]["draw"] = 5
    left.write_text(json.dumps(other, separators=(",", ":")))            # its name keeps the digits
    assert world.stage().status == "STAGED"
    cand = world.pointer(True)
    assert cand["filename"] != left.name
    assert json.loads((world.root / cand["filename"]).read_text())[-1]["draw"] == NEW_ROWS[-1]["draw"]


def test_i6_fix1_the_grade_lock_is_held_until_the_releasing_line(world, monkeypatch):           # N18
    """At every write of a release: may a grader start now? Not before 'releasing' is on disk."""
    world.stage()
    more = world.approve()
    lock, seen = sr.PC.lock_path(world.root / sr.POOL_GRADES_REL), []

    def free():
        with open(lock) as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                return False
    for name in ("_append_line", "_replace_file"):
        def wrapped(path, data, _real=getattr(sr, name)):
            seen.append((data.get("kind") or data["phase"] if type(data) is dict else "pointer", free()))
            _real(path, data)
            seen.append(("written", free()))
        monkeypatch.setattr(sr, name, wrapped)
    assert world.release(*more) == sr.EXIT_OK
    assert seen == [("bootstrap", False), ("written", False), ("releasing", False), ("written", False),
                    ("pointer", True), ("written", True), ("released", True), ("written", True)]


def test_i6_fix1_the_candidate_is_read_back(world, monkeypatch):                                # N22
    """The pointer that stands after the write is not the one of this stage."""
    replace = sr._replace_file

    def lost(final, data):
        manifest = json.loads(data)
        first = json.loads((world.root / sr.POINTER_MANIFEST_NAME).read_text())
        replace(final, json.dumps(first).encode() if final.name == sr.CANDIDATE_POINTER_NAME else data)
        assert manifest["sha256"] != first["sha256"]
    monkeypatch.setattr(sr, "_replace_file", lost)
    got = world.stage()
    assert (got.status, got.version_id, got.code) == ("REFUSED", None, "REAL_STATUS_INVALID")


# ---- item 6, fix round 2 (Beta X-M1-ITEM6 R1, attack l103a) ----

O, NET, CORNER, EXTREME = source.SOURCES


def source_report(released, shown, asked, *, first=None, differs=()):
    """A stage report as the scraper makes it: made-up pages, U2's own decision, U4's own writer.
    shown: {site: the draws its page shows, or None: the page failed}. asked: when the pages were asked
    for (UTC). first: the first date the official page covers. differs: rows with another value. Returns (the rows to add, the report)."""
    settings = json.loads(SCRAPER_CONFIG)
    settings = source.Settings(settings["schedule"], *(settings[k] for k in (
        "official_late_notice_seconds", "official_late_repeat_seconds", "stall_notice_seconds",
        "never_drawn_wait_seconds")))
    stored = {(r["date"], r["session"]): r["draw"] for r in released}
    fetched = []
    for site, draws in shown.items():
        start = sr.datetime.fromisoformat(first if site == O and first else "2026-01-01")
        t = epoch(asked)
        dates = tuple((start + sr_days(n)).date().isoformat() for n in range(40)
                      if (start + sr_days(n)).date().isoformat() <= asked[:10])
        unit = source.SourceUnit(f"{site}-1", site, "failed" if draws is None else "ok", t,
                                 draws is not None, dates, tuple(
            source.Sighting(site, d, s, 7 if (site, d, s) in differs else 137) for d, s in draws or ()))
        fetched.append(SimpleNamespace(unit=unit, detail=None, page=SimpleNamespace(
            host="site.example", path="/" + site, session=None, first=None)))
    now = max(f.unit.request_time for f in fetched)
    decision = source.decide(source.DecisionInput(
        units=tuple(f.unit for f in fetched), published=stored, settings=settings, now=now,
        last_added_at=now, first_run_at=now))
    rows = evidence.bind_rows(decision, fetched)
    report = evidence.stage_report(
        mode="stage", run_id="", config_sha256="0" * 64, plan=fetched, fetched=fetched, decision=decision,
        base={"records": len(stored), "frontier": max(stored, key=source.phys)}, schedule=SCHEDULE,
        info={"known_utc": "", "keys_read": [], "keys_written": [], "adopted": []})
    return rows, json.loads(json.dumps(report))


def sr_days(n):
    from datetime import timedelta
    return timedelta(days=n)


def on(n):
    return [(f"2026-01-{n:02d}", s) for s in source.SESSIONS]


EVE = [("2026-01-01", "midday")]                 # a released version that ends on a midday
GOOD = {
    # name: (released, pages, asked, more, the draws added, the slots named as never drawn)
    "one evening draw": (None, {O: [on(2)[1]]}, "2026-01-12T12:00", {}, 1, 1),
    "a midday and an evening": (None, {O: on(2)}, "2026-01-03T03:00", {}, 2, 0),
    "evening-only days": (None, {O: [on(2)[1], on(3)[1], on(4)[1]]}, "2026-01-14T12:00", {}, 3, 3),
    "a day never drawn": (None, {O: on(3)}, "2026-01-12T12:00", {}, 2, 2),
    "official, no other page": (None, {O: on(2) + on(3)}, "2026-01-04T03:00", {}, 4, 0),
    "official and a backup that agrees": (None, {O: on(2), NET: on(2)}, "2026-01-03T03:00", {}, 2, 0),
    "official and a backup that differs": (None, {O: on(2) + on(3), NET: on(2) + on(3)}, "2026-01-04T03:00",
                                           {"differs": [(NET, "2026-01-03", "evening")]}, 4, 0),
    "a day late, official": (None, {O: on(2)}, "2026-01-04T12:00", {}, 2, 0),
    "a day late, two backups": (None, {O: [on(2)[0]], NET: on(2), CORNER: on(2)}, "2026-01-04T12:00", {}, 2, 0),
    "a day late, the official page failed": (None, {O: None, NET: on(2), CORNER: on(2)}, "2026-01-04T12:00",
                                             {}, 2, 0),
    "a day late, the third site differs": (None, {O: [], NET: on(2), CORNER: on(2), EXTREME: on(2)},
                                           "2026-01-04T12:00",
                                           {"differs": [(EXTREME, "2026-01-02", "midday")]}, 2, 0),
    "older than the official page": (None, {O: on(3), NET: on(2), EXTREME: on(2)}, "2026-01-04T03:00",
                                     {"first": "2026-01-03"}, 4, 0),
    "the evening of the released day never drawn": (EVE, {O: on(2)}, "2026-01-12T12:00", {}, 2, 1),
    "the last second": (None, {O: on(2)}, "2026-01-03T02:30", {}, 2, 0),
}


def source_world(base, mp, case):
    released, shown, asked, more, *_ = GOOD[case]
    w = World(base, mp)
    rows = BASE_ROWS
    if released:
        rows = BASE_ROWS[1:]
        w.first = publish(w.root, rows)
        w.reserve(w.first["sha256"], 1)
    w.start = f"2026-01-{int(asked[8:10]) + 1:02d}T12:00"                # the stage: some hours later
    return w, *source_report(rows, shown, asked, **more)


@pytest.mark.parametrize("case", GOOD)
@pytest.mark.parametrize("intent", ["of this run", "older than the draws"])
def test_i6_fix2_a_good_day_goes_through(tmp_path, monkeypatch, case, intent):
    """The stage, the adoption of a file left by a crash, and the release, on the scraper's own report.
    An older adopted intent gives a known time before the draw; that day is as good (Beta Q1)."""
    w, rows, report = source_world(tmp_path, monkeypatch, case)
    assert (len(rows), len(report["never_drawn"])) == GOOD[case][4:]
    more = {} if intent == "of this run" else {"known": "2026-01-02T00:00:00.000001Z"}
    with w.mp.context() as mp:
        crash_after(mp, 1)                                               # the version file, no pointer
        with pytest.raises(Crash):
            w.stage(rows, written=report, **more)
    left = w.versions()[-1]
    assert w.stage(rows, written=report, **more).status == "STAGED"
    assert w.pointer(True)["filename"] == left
    assert w.release(*w.approve()) == sr.EXIT_OK
    assert w.pointer()["filename"] == left


def spoil(report, fault):
    """One contradiction inside a report that is bound with its right sum."""
    first, last = report["key_decisions"][0], report["key_decisions"][-1]

    def backups(*sites, official="no row", waited=True):
        """The last draw rests on these sites; each has its page, and the wait has passed."""
        last["sources"] = {**dict.fromkeys(source.SOURCES, "no row"), "official": official,
                           **dict.fromkeys(sites, "agrees")}
        report["pages"] += [dict(report["pages"][0], source=s) for s in sites]
        if waited:
            report["log"].append({"code": "BACKUPS_AFTER_WAIT", "key": last["key"], "source": None})
    if fault == "still waiting":                                         # Beta's probe
        last.update(code="OFFICIAL_NOT_YET", sources=dict.fromkeys(source.SOURCES, "not read"))
        report["waiting"].append(last["key"])
    elif fault == "code only":
        last["code"] = "OFFICIAL_NOT_YET"
    elif fault == "one backup only":
        backups(NET)
    elif fault == "two that count as one":
        backups(CORNER, EXTREME)
    elif fault == "backups before the wait":
        backups(NET, CORNER, waited=False)
    elif fault == "the official row differs":
        backups(NET, CORNER, official="differs")
    elif fault == "a site missing":
        del last["sources"]["lottery_net"]
    elif fault in ("held", "deferred"):
        report[fault].append({"key": last["key"], "code": "DEFERRED"})
    elif fault == "waiting":
        report["waiting"].append(first["key"])
    elif fault == "never drawn and added":
        report["never_drawn"].append(first["key"])
    elif fault == "no decision":
        report["key_decisions"].remove(first)
    elif fault == "two decisions":
        report["key_decisions"].append(dict(last, code="OFFICIAL_NOT_YET"))
    elif fault == "the same decision twice":
        report["key_decisions"].append(dict(last))
    elif fault == "page not read":
        report["pages"][0]["outcome"] = "failed:PAGE_INCOMPLETE"
    elif fault == "page of other dates":
        report["pages"][0]["last_date"] = "2026-01-01"
    elif fault == "one second early":
        report["pages"][0]["request_time"] = source.scheduled_epoch(("2026-01-03", "evening"), SCHEDULE) - 1
    elif fault == "the hole not written down":
        report["never_drawn"].remove("2026-01-02 evening")
    elif fault == "the hole has a decision":
        report["key_decisions"].insert(0, dict(last, key="2026-01-02 evening", code="SINGLE_SOURCE"))
    elif fault == "no list of skipped slots":
        report["never_drawn"] = None
    elif fault == "no request time":
        report["pages"][0]["request_time"] = None
    return report


BAD = {
    **dict.fromkeys(["still waiting", "code only", "one backup only", "two that count as one",
                     "backups before the wait", "the official row differs", "a site missing", "held",
                     "deferred", "waiting", "never drawn and added", "no decision", "two decisions",
                     "the same decision twice", "page not read", "page of other dates"], "DRAW_NOT_ACCEPTED"),
    "one second early": "DRAW_BEFORE_ITS_TIME",
    **dict.fromkeys(["the hole not written down", "the hole has a decision"], "SLOT_NOT_WRITTEN_DOWN"),
    **dict.fromkeys(["no list of skipped slots", "no request time"], "STAGE_REPORT_MISMATCH"),
}


def rebind(w, report):
    """The waiting candidate names this report, with its right sum."""
    path = w.root / sr.CANDIDATE_POINTER_NAME
    cand = json.loads(path.read_text())
    file, sha = w.report([], cand["notes"]["source"][6:], written=report)
    cand["notes"]["stage_report_sha256"] = sha
    path.write_text(json.dumps(cand))


@pytest.mark.parametrize("fault", BAD)
@pytest.mark.parametrize("where", ["stage", "left-over", "release"])
def test_i6_fix2_a_report_that_does_not_carry_the_draws(tmp_path, monkeypatch, capsys, fault, where):
    w, rows, good = source_world(tmp_path, monkeypatch, "a day never drawn")
    bad = spoil(json.loads(json.dumps(good)), fault)
    if where == "left-over":
        with w.mp.context() as mp:
            crash_after(mp, 1)
            with pytest.raises(Crash):
                w.stage(rows, written=good)
    if where != "release":
        req = w.request(rows, written=bad)
        before = {**w.files(), "predictions/stage_release.lock": b""}
        capsys.readouterr()
        got = sr.RealStager().stage(req)
        assert (got.status, got.version_id, got.code) == ("REFUSED", None, BAD[fault])
        assert capsys.readouterr() == ("", f"REFUSED: {BAD[fault]}\n")
        assert w.files() == before                                       # nothing moved, nothing made
        assert w.stage(rows, written=good).status == "STAGED"            # the next run's report is good
        return
    assert w.stage(rows, written=good).status == "STAGED"
    rebind(w, bad)
    more = w.approve()
    before = w.files()
    capsys.readouterr()
    refused(w, capsys, BAD[fault], *more)
    assert w.files() == before
    rebind(w, good)
    assert w.release(*w.approve()) == sr.EXIT_OK


@pytest.mark.parametrize("session", ["one midday", "a whole day"])
def test_i6_fix2_a_hole_between_two_draws(world, session):
    """Beta's second probe: 3 January after 1 January, nothing written down about the 2nd."""
    never = [] if session == "a whole day" else ["2026-01-02 midday"]
    assert world.stage(LATER_ROWS, never=never).code == "SLOT_NOT_WRITTEN_DOWN"
    assert world.stage(LATER_ROWS, never=never, written={"never_drawn": [
        f"2026-01-02 {s}" for s in source.SESSIONS]}).status == "STAGED"


def test_i6_fix2_the_evening_of_the_released_day(world):
    world.first = publish(world.root, BASE_ROWS[1:])                     # it ends on the midday
    world.reserve(world.first["sha256"], 1)
    assert world.stage().code == "SLOT_NOT_WRITTEN_DOWN"
    assert world.stage(never=["2026-01-01 evening"]).status == "STAGED"


def test_i6_fix2_a_backup_page_asked_for_too_early(tmp_path, monkeypatch):
    """Rule 5 needs both pages after the draw, whatever the official page's time is."""
    for site in (NET, CORNER):
        with monkeypatch.context() as mp:
            w, rows, report = source_world(tmp_path / site, mp, "a day late, two backups")
            early = json.loads(json.dumps(report))
            page = next(g for g in early["pages"] if g["source"] == site)
            page["request_time"] = epoch("2026-01-03T02:29")
            assert w.stage(rows, written=early).code == "DRAW_BEFORE_ITS_TIME"
            assert w.stage(rows, written=report).status == "STAGED"


@pytest.mark.parametrize("damage", ["gone", "damaged"])
def test_i6_fix2_the_draw_times_cannot_be_read(world, capsys, damage):
    """They stand in the scraper's settings. With them back the same candidate goes."""
    config = world.root / sr.SCRAPER_CONFIG_REL
    world.stage()
    more = world.approve()
    config.unlink() if damage == "gone" else config.write_text("{")
    before = world.files()
    capsys.readouterr()
    refused(world, capsys, "SCRAPER_CONFIG_INVALID", *more)
    assert world.files() == before
    config.write_bytes(SCRAPER_CONFIG)
    assert world.release(*more) == sr.EXIT_OK


def test_i6_fix2_the_report_is_read_again_under_the_stage_lock(world, monkeypatch):
    req, lock = world.request(), sr.PC.file_lock

    @sr.contextlib.contextmanager
    def after_a_wait(path):
        with lock(path):
            Path(req.stage_report_path).unlink()
            yield
    monkeypatch.setattr(sr.PC, "file_lock", after_a_wait)
    assert sr.RealStager().stage(req).code == "STAGE_REPORT_MISMATCH"
    assert len(world.versions()) == 1


# point 2

@pytest.mark.parametrize("fault", ["identifiers alone", "empty words", "words of another kind", "elsewhere",
                                   "a folder below", "outside the root", "a link", "a second name",
                                   "a folder that is a link", "gone"])
def test_i6_fix2_the_approval_is_his_own_file_with_his_words(world, tmp_path, capsys, fault):
    world.stage()
    good = world.approve()
    path = Path(good[2])
    more, other = list(good), None
    if fault == "identifiers alone":
        o = json.loads(path.read_text())
        del o["words"]
        path.write_text(json.dumps(o))
    elif fault in ("empty words", "words of another kind"):
        more = world.approve(words=" \n" if fault == "empty words" else True)
    elif fault == "gone":
        path.unlink()
    elif fault == "a second name":
        os.link(path, tmp_path / "second")
    elif fault == "a folder that is a link":
        path.parent.rename(tmp_path / "moved")
        path.parent.symlink_to(tmp_path / "moved")
    else:
        other = {"elsewhere": path.parent.parent, "a folder below": path.parent / "old",
                 "outside the root": tmp_path, "a link": tmp_path}[fault] / path.name
        other.parent.mkdir(exist_ok=True)
        path.rename(other)
        if fault == "a link":
            path.symlink_to(other)
        else:
            more[2] = str(other)
    if fault != "gone":
        more[4] = hashlib.sha256(Path(more[2]).read_bytes()).hexdigest()
    before = {**world.files(), "predictions/stage_release.lock": b""}
    capsys.readouterr()
    refused(world, capsys, "RELEASE_NOT_AUTHORISED", *more)
    assert world.files() == before and world.lines() == []
    if fault == "a second name":
        (tmp_path / "second").unlink()
    elif fault == "a folder that is a link":
        path.parent.unlink()
    elif fault == "a link":
        path.unlink()
    assert world.release(*world.approve()) == sr.EXIT_OK                 # the whole file, in its place


# point 3

@pytest.mark.parametrize("change", ["nothing", "report gone", "report says waiting", "approval changed",
                                    "approval gone"])
def test_i6_fix2_what_changes_while_the_release_waits_for_the_grader(world, monkeypatch, capsys, change):
    world.stage()
    more, lock = world.approve(), sr.PC.file_lock
    report = world.root / world.pointer(True)["notes"]["stage_report_path"]

    @sr.contextlib.contextmanager
    def after_a_wait(path):
        with lock(path):
            if path == world.root / sr.POOL_GRADES_REL:
                if change == "report gone":
                    report.unlink()
                elif change == "report says waiting":
                    report.write_bytes(report.read_bytes().replace(b"ACCEPTED", b"NOT_YET"))
                elif change == "approval changed":
                    Path(more[2]).write_text("{}")
                elif change == "approval gone":
                    Path(more[2]).unlink()
            yield
    monkeypatch.setattr(sr.PC, "file_lock", after_a_wait)
    capsys.readouterr()
    if change == "nothing":
        assert world.release(*more) == sr.EXIT_OK
        return
    refused(world, capsys, "STAGE_REPORT_MISMATCH" if change.startswith("report") else "RELEASE_NOT_AUTHORISED",
            *more)
    assert world.pointer() == world.first and world.lines() == []


# point 4

def listing(root):
    """Every file with its sum, its size and its time of change."""
    return {str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_size,
                                       p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("state", ["no candidate", "candidate waits", "released", "stage at work",
                                   "killed, no candidate", "killed, released before", "killed, candidate waits",
                                   "killed, current damaged", "killed, candidate damaged",
                                   "left name on the released version", "work begins during the look",
                                   "work ends during the look"])
def test_i6_fix2_the_status_tells_work_from_what_was_left(world, capsys, state):
    current, candidate = world.root / sr.POINTER_MANIFEST_NAME, world.root / sr.CANDIDATE_POINTER_NAME
    clears, held = sr.LEFT_OVER + "the next stage or --real --release clears it\n", None
    want = (sr.EXIT_OK, "[dry-run] verified current; no candidate\n", "")
    if state not in ("no candidate", "candidate waits", "killed, no candidate"):
        world.first_release()
        want = (sr.EXIT_OK, "[dry-run] candidate equals current\n", "")
    if state == "candidate waits":
        world.stage()
    part = None
    if state.startswith("killed") or state.startswith("work"):
        rows = NEW_ROWS if state == "killed, no candidate" else LATER_ROWS
        part = killed_between_the_names(world, lambda: world.stage(rows))
        want = (want[0], want[1] + clears, "")
    if state in ("candidate waits", "killed, candidate waits"):
        if state.startswith("killed"):
            other = world.root / world.versions()[-1]                    # the left-over stays beside it
            data = other.read_bytes()
            part.unlink()
            other.unlink()
            assert world.stage(LATER_ROWS + day("2026-01-04")).status == "STAGED"
            other.write_bytes(data)
            os.link(other, part)
        want = (sr.EXIT_OK, f"[dry-run] {staged_label(world.pointer(True)['version_id'])} pending\n", "")
        if part:
            want = (want[0], want[1] + sr.LEFT_OVER + "the next --real --release clears it\n", "")
    elif state.endswith("damaged"):
        (current if "current" in state else candidate).write_text("{")
        want = (sr.EXIT_REFUSED, "", "REFUSED: REAL_STATUS_INVALID\n")
    elif state == "left name on the released version":
        version = world.root / world.pointer()["filename"]
        os.link(version, world.root / f".{version.name}.7.part")
        want = (sr.EXIT_REFUSED, "", "REFUSED: STREAM_ISOLATION\n")
    elif state == "stage at work":
        part = killed_between_the_names(world, lambda: world.stage(LATER_ROWS))
        held = sr.PC.file_lock(world.root / sr.STAGE_LOCK_REL)
        held.__enter__()
        want = (sr.EXIT_NOT_READY, "", "NOT READY: STAGE_AT_WORK\n")
    elif state.startswith("work"):
        at_work, data = sr._stage_at_work, part.read_bytes()

        def moves(p):
            found = at_work(p)
            part.unlink()                                                # the first one is done
            if "begins" in state:                                        # and another has begun
                name = world.root / f"daily3-20260105T130000000000Z-{'0' * 12}.json"
                name.write_bytes(data)
                os.link(name, world.root / f".{name.name}.8.part")
            return found
        world.mp.setattr(sr, "_stage_at_work", moves)
        want = ((sr.EXIT_NOT_READY, "", "NOT READY: STAGE_AT_WORK\n") if "begins" in state else
                (sr.EXIT_OK, "[dry-run] candidate equals current\n", ""))
    capsys.readouterr()
    before = listing(world.root)
    got = (sr.main(args(world.root, "--real")), *capsys.readouterr())
    if held:
        held.__exit__(None, None, None)
    assert got == want
    if not state.startswith("work"):
        assert listing(world.root) == before


def test_i6_fix2_the_command_the_status_names_clears_it(world, capsys):
    killed_between_the_names(world, world.stage)
    assert world.release() == sr.EXIT_OK                                 # nothing to release
    capsys.readouterr()
    assert sr.main(args(world.root, "--real")) == sr.EXIT_OK
    assert capsys.readouterr().out == "[dry-run] verified current; no candidate\n"


# point 5: M13 and M16 of attack l103a; M22 stands in test_scraper_u4.py

@pytest.mark.parametrize("what", ["stage", "release"])
def test_i6_fix2_a_changed_reservation_is_noticed_under_the_lock(world, monkeypatch, capsys, what):   # M13
    """The real stream's own config is the same to the byte; what it leans on is not."""
    if what == "release":
        world.stage()
    more = world.approve() if what == "release" else []
    req, lock = world.request(), sr.PC.file_lock

    @sr.contextlib.contextmanager
    def after_a_wait(path):
        with lock(path):
            world.reserve(world.first["sha256"], 3)
            yield
    monkeypatch.setattr(sr.PC, "file_lock", after_a_wait)
    capsys.readouterr()
    if what == "stage":
        assert sr.RealStager().stage(req).code == "REAL_BINDING_INVALID"
    else:
        refused(world, capsys, "REAL_BINDING_INVALID", *more)
    assert world.pointer() == world.first and world.lines() == []


def test_i6_fix2_a_release_takes_nothing_away_when_the_config_is_gone(world, capsys):               # M16
    part = killed_between_the_names(world, world.stage)
    config, lock = world.repo / "configs/real_stream.json", sr.PC.file_lock

    @sr.contextlib.contextmanager
    def after_a_wait(path):
        with lock(path):
            config.unlink()
            yield
    world.mp.setattr(sr.PC, "file_lock", after_a_wait)
    capsys.readouterr()
    refused(world, capsys, "REAL_DISABLED")
    assert part.exists()


# ---- item 24 on the real stream: told after 24 hours, released as not counted after 48 ----

WAIT = {"schema": sr.SCHEMA_WAIT, "enabled": True, "notice_after_seconds": 86400,
        "release_after_seconds": 172800}


def waiting_world(world, **change):
    """The first release is done, the switch is on, and a graded-route candidate waits from noon."""
    world.write("release_wait", {**WAIT, **change})
    world.first_release()
    world.start = "2026-01-05T13:00"
    assert world.stage(LATER_ROWS).status == "STAGED"
    return world


def told(world):
    path = world.root / sr.OWNER_NOTICES_REL
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_i24_a_real_draw_is_told_and_then_released_as_not_counted(world, capsys):
    world.write("release_wait", WAIT)
    world.first_release()
    assert not (world.root / sr.RP.PUBLICATION_NAME).exists()            # the owner's own release is not timed
    world.start = "2026-01-05T13:00"
    assert world.stage(LATER_ROWS).status == "STAGED"
    cand = world.pointer(True)
    assert cand["notes"]["release_wait"] is True and cand["notes"]["release_wait_arm"] == ARM
    receipts = json.loads((world.root / sr.RP.PUBLICATION_NAME).read_text())["receipts"]
    keys = [(r["date"], r["session"]) for r in LATER_ROWS]
    assert sorted(receipts) == sorted("/".join(k) for k in keys)
    before = world.pointer()
    for start, notices in (("2026-01-06T12:59", 0), ("2026-01-06T13:01", 2), ("2026-01-07T12:59", 2)):
        world.start = start
        capsys.readouterr()
        assert world.release() == sr.EXIT_NOT_READY
        out, err = capsys.readouterr()
        hidden(world, out + err)
        assert err.startswith("NOT READY: grade still waiting for ") and not out
        assert (len(told(world)), world.pointer(), len(world.lines())) == (notices, before, 3)
    for notice in told(world):
        hidden(world, json.dumps(notice))
        assert (notice["code"], notice["wait_reason"]) == ("RELEASE_WAITING", "NO_GRADE_LINE")
        assert notice["staged_label"] == staged_label(cand["version_id"])
    assert world.stage(LATER_ROWS + day("2026-01-04")).status == "WAITS"
    world.start = "2026-01-07T13:01"
    assert world.release() == sr.EXIT_OK
    assert world.pointer() == cand and len(told(world)) == 2
    ing, ed = world.lines()[-2:]
    for line, phase in ((ing, "releasing"), (ed, "released")):
        assert (line["phase"], line["route"]) == (phase, "graded")
        assert [(x["date"], x["session"], x["state"]) for x in line["not_counted"]] == [
            (*k, "WAIT_TIMEOUT") for k in sorted(keys, key=sr.PC.time_order_key)]
    held, error = sr.PC.released_not_counted(world.root / sr.RELEASE_RECORD_REL)
    assert held == {(ARM, *k) for k in keys} and error is None           # the grader holds them for good
    assert release_status(cand["sha256"], root=world.root).state == "released"
    world.start = "2026-01-07T14:00"
    assert world.stage(day("2026-01-04")).status == "STAGED"             # and TFM carries on


@pytest.mark.parametrize("state", ["GRADED_HIT", "GRADED_MISS"])
def test_i24_a_real_grade_in_time_is_counted(world, state):
    waiting_world(world)
    world.grade(state, rows=LATER_ROWS)
    world.start = "2026-01-09T13:00"
    assert world.release() == sr.EXIT_OK
    line = world.lines()[-1]
    assert "not_counted" not in line and "wait_policy_sha256" not in line and len(line["grade_refs"]) == 2
    assert not told(world)


def test_i24_off_leaves_a_real_draw_as_item_6_has_it(world):
    waiting_world(world, enabled=False)
    assert "release_wait" not in world.pointer(True)["notes"]
    world.start = "2026-01-20T13:00"
    before = world.files()
    assert world.release() == sr.EXIT_NOT_READY
    assert world.files() == before and not told(world)


@pytest.mark.parametrize("damage", ["pointer cut", "version gone", "version changed"])
def test_i24_a_real_candidate_that_cannot_be_read_is_told(world, capsys, damage):
    waiting_world(world)
    path = world.root / (sr.CANDIDATE_POINTER_NAME if damage == "pointer cut" else world.pointer(True)["filename"])
    if damage == "version gone":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes()[:-9])
    before = world.pointer()
    for start, codes in (("2026-01-05T14:00", {"RELEASE_EVIDENCE_FAULT"}),
                         ("2026-01-06T13:01", {"RELEASE_EVIDENCE_FAULT", "RELEASE_WAITING"}),
                         ("2026-01-09T13:00", {"RELEASE_EVIDENCE_FAULT", "RELEASE_WAITING"})):
        world.start = start
        capsys.readouterr()
        assert world.release() == sr.EXIT_REFUSED
        out, err = capsys.readouterr()
        hidden(world, out + err)
        assert {x["code"] for x in told(world)} == codes and world.pointer() == before
    assert len(told(world)) == 4                                         # each once for each draw
    hidden(world, json.dumps(told(world)))


def test_i24_a_real_timeout_crash_after_every_write(tmp_path, monkeypatch):
    """Dead after any durable write of the timeout release: the next call ends it, once."""
    n = 0
    while True:
        n += 1
        with monkeypatch.context() as mp:
            w = waiting_world(World(tmp_path / str(n), mp))
            cand, w.start = w.pointer(True), "2026-01-07T13:01"
            with mp.context() as inner:
                seen = crash_after(inner, n)
                try:
                    done = w.release() == sr.EXIT_OK
                except Crash:
                    done = False
            if done:
                break
            assert w.release() == sr.EXIT_OK
            assert w.pointer() == cand
            assert [x["phase"] for x in w.lines()[-2:]] == ["releasing", "released"] and len(w.lines()) == 5
            assert len(w.lines()[-1]["not_counted"]) == 2
    assert n > 3 and seen


def test_i24_a_real_stage_crash_after_every_write(tmp_path, monkeypatch):
    """Dead after any durable write of a timed stage: staged again, it is timed from its publication."""
    n = 0
    while True:
        n += 1
        with monkeypatch.context() as mp:
            w = World(tmp_path / str(n), mp)
            w.write("release_wait", WAIT)
            w.first_release()
            w.start = "2026-01-05T13:00"
            req = w.request(LATER_ROWS)
            with mp.context() as inner:
                crash_after(inner, n)
                try:
                    done = sr.RealStager().stage(req).status == "STAGED"
                except Crash:
                    done = False
            if done:
                break
            assert sr.RealStager().stage(req).status in ("STAGED", "NO_CHANGE")
            w.start = "2026-01-07T12:59"
            assert w.release() == sr.EXIT_NOT_READY
            w.start = "2026-01-07T13:01"
            assert w.release() == sr.EXIT_OK
            assert len(w.lines()[-1]["not_counted"]) == 2
    assert n > 3


def test_i24_a_backlog_release_does_not_wait_and_no_option_changes_the_times(world, capsys):
    waiting_world(world)
    config = world.repo / "configs/release_wait.json"
    capsys.readouterr()
    refused(world, capsys, "REAL_BINDING_MISMATCH", "--release-wait-config", str(config))
    (world.root / sr.POOL_GRADES_REL).write_text('{"torn')                # no grade is asked, so none can stop it
    assert world.release("--backlog") == sr.EXIT_OK
    assert world.lines()[-1]["route"] == "backlog" and "not_counted" not in world.lines()[-1]


@pytest.mark.parametrize("lost", [None, "receipt", "record"])
@pytest.mark.parametrize("gap", ["2026-01-05T19:00", "2026-01-07T14:00"])
def test_i24_a_version_a_kill_left_waits_from_its_pointer(world, gap, lost):
    """Killed behind the version file, staged again hours later (and perhaps killed again behind the
    pointer, or the publication record is lost): the 48 hours start when the pointer is written."""
    world.write("release_wait", WAIT)
    world.first_release()
    world.start = "2026-01-05T13:00"
    req = world.request(LATER_ROWS)
    with world.mp.context() as inner:
        crash_after(inner, 2)                                            # the record, the version file
        with pytest.raises(Crash):
            sr.RealStager().stage(req)
    assert len(world.versions()) == 3 and world.pointer(True)["sha256"] == world.pointer()["sha256"]
    world.start = gap
    with world.mp.context() as inner:
        if lost == "receipt":
            crash_after(inner, 1)
            with pytest.raises(Crash):
                sr.RealStager().stage(req)
        else:
            assert sr.RealStager().stage(req).status == "STAGED"
    assert len(world.versions()) == 3 and world.pointer(True)["published_utc"].startswith("2026-01-05T13:00")
    if lost == "record":
        (world.root / sr.RP.PUBLICATION_NAME).unlink()
    day_of = int(gap[8:10])
    for start, code, waits in ((f"2026-01-{day_of + 1:02d}{gap[10:]}", sr.EXIT_NOT_READY, 0),
                               (f"2026-01-{day_of + 2:02d}{gap[10:13]}:00", sr.EXIT_NOT_READY, 2),
                               (f"2026-01-{day_of + 2:02d}{gap[10:13]}:01", sr.EXIT_OK, 2)):
        hour = f"{int(gap[11:13]) - 1:02d}:59"
        world.start = start if code == sr.EXIT_OK else start[:11] + hour
        assert world.release() == code
        assert sum(x["code"] == "RELEASE_WAITING" for x in told(world)) == waits
    assert len(world.lines()[-1]["not_counted"]) == 2
    assert lost or {x["code"] for x in told(world)} == {"RELEASE_WAITING"}  # the record stands: no fault is told


@pytest.mark.parametrize("value", ["2026-01-05T12:59:00Z", "x", None])
def test_i24_a_start_that_cannot_be_is_refused(world, capsys, value):
    waiting_world(world)
    path = world.root / sr.CANDIDATE_POINTER_NAME
    cand = world.pointer(True)
    cand["notes"]["release_wait_from"] = value
    path.write_text(json.dumps(cand))
    world.start = "2026-01-09T13:00"
    capsys.readouterr()
    refused(world, capsys, "CANDIDATE_PUBLICATION_TIME_INVALID")


@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("graded", [2, 1])
def test_i24_a_torn_last_grade_line_holds_only_a_draw_without_a_grade(world, capsys, on, graded):
    waiting_world(world, enabled=on)
    world.grade("GRADED_HIT", rows=LATER_ROWS[:graded])
    with open(world.root / sr.POOL_GRADES_REL, "a") as f:
        f.write('{"half')
    capsys.readouterr()
    if graded == 2:
        assert world.release() == sr.EXIT_OK and not told(world)
        assert "not_counted" not in world.lines()[-1] and len(world.lines()[-1]["grade_refs"]) == 2
    elif on:
        world.start = "2026-01-09T13:00"
        refused(world, capsys, "GRADE_FILE_INVALID")                     # one fixed word, not a sentence
        assert {x["code"] for x in told(world)} == {"RELEASE_EVIDENCE_FAULT", "RELEASE_WAITING"}
    else:
        assert world.release() == sr.EXIT_NOT_READY and not told(world)


@pytest.mark.parametrize(("damage", "code"), [
    ("intake", "INTAKE_RECEIPT_MISSING"), ("delay", "RELEASE_DELAY_INVALID"),
    ("long delay", "RELEASE_DELAY_EXCEEDS_TIMEOUT"), ("switch", "TIMEOUT_POLICY_DISABLED")])
def test_i24_a_real_refusal_that_was_told_prints_its_reason_code(world, capsys, damage, code):
    waiting_world(world)
    if damage == "intake":
        (world.root / sr.OUTCOME_KNOWN_REL).unlink()
    elif damage == "switch":
        world.start = "2026-01-07T13:01"
        with world.mp.context() as inner:
            crash_after(inner, 1)
            with pytest.raises(Crash):
                world.release()
        world.write("release_wait", {**WAIT, "enabled": False})
    else:
        world.write("delay", {"schema": sr.SCHEMA_DELAY, "release_delay_seconds": 200000} if damage == "long delay" else {})
    capsys.readouterr()
    refused(world, capsys, code)
    assert code in {x.get("reason_code") for x in told(world)}


def test_i24_a_clock_fault_at_the_real_stage_is_told(world):                                      # F3
    world.write("release_wait", WAIT)
    world.first_release()
    world.start = "2026-01-05T13:00"
    with world.mp.context() as inner:
        inner.setattr(sr.PC, "_fsync_file_strict", lambda path: (_ for _ in ()).throw(OSError("no disk")))
        assert sr.RealStager().stage(world.request(LATER_ROWS)).status == "REFUSED"
    assert [x["reason_code"] for x in told(world)] == ["CANDIDATE_POINTER_UNREADABLE"]


def test_i24_damage_is_not_told_once_the_config_has_changed(world):                               # F5
    waiting_world(world)
    path, load = world.root / sr.CANDIDATE_POINTER_NAME, sr._load_wait_policy
    path.write_bytes(path.read_bytes()[:-9])

    def then_changed(a):
        world.write("real_stream", {**world.config, "primary_arm": "arm_b"})
        return load(a)
    with world.mp.context() as inner:
        inner.setattr(sr, "_load_wait_policy", then_changed)
        assert world.release() == sr.EXIT_REFUSED
    assert not told(world)
