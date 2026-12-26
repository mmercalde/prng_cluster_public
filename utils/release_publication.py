"""Runtime metadata for the release-wait clock. Call writers under the stage lock."""
import json
import stat
from datetime import datetime, timezone

import pool_contract as PC
from miner.dataset_authority import VERSION_FILENAME_RE


PUBLICATION_NAME = "release_publication.json"
WAIT_TIMEOUT = "WAIT_TIMEOUT"
WAIT_STATES = (None, PC.PENDING, PC.ERROR_STALE, PC.ERROR_SEAL_UNPROVEN)
PUBLICATION_SCHEMA = "tfm.e2e.release_publication.v1"


class EvidenceError(ValueError):
    """Metadata could not establish a safe release."""


def regular_file(path):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise EvidenceError(f"{path.name} is not a regular file")
    return True


def read_document(path, schema, **empty):
    if not regular_file(path):
        return dict(empty, schema=schema)
    try:
        doc = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError) as exc:
        raise EvidenceError(f"{path.name} cannot be read ({type(exc).__name__})") from None
    if not isinstance(doc, dict) or doc.get("schema") != schema:
        raise EvidenceError(f"{path.name} has an invalid schema")
    return doc


def read_publications(path, stream, lineage):
    doc = read_document(path, PUBLICATION_SCHEMA, active=False, stream_id=stream,
                        dataset_lineage_id=lineage, receipts={})
    if (doc.get("stream_id") != stream or doc.get("dataset_lineage_id") != lineage
            or not isinstance(doc.get("active"), bool) or not isinstance(doc.get("receipts"), dict)
            or (doc["active"] and (not isinstance(doc.get("primary_arm"), str)
                                   or not doc["primary_arm"].strip()))):
        raise EvidenceError(f"{path.name} has an invalid stream or lineage")
    for key, receipt in doc["receipts"].items():
        try:
            parts = key.split("/")
            published = PC.parse_utc(receipt["published_utc"])
            version, digest = receipt["version_id"], receipt["dataset_sha256"]
            first = version_time(version)
            source = receipt.get("clock_source")
            if (len(parts) != 2 or not PC.valid_target(*parts) or not PC._SHA_RE.fullmatch(digest)
                    or not version.endswith(digest[:12]) or published is None
                    or source not in (None, "intake", "loss", "pointer")
                    or published < first or (source is None and published != first)):
                raise ValueError
        except (KeyError, TypeError, ValueError, AttributeError):
            raise EvidenceError(f"{path.name} has an invalid receipt") from None
        doc["receipts"][key] = {field: receipt[field] for field in
                                ("published_utc", "version_id", "dataset_sha256", "clock_source")
                                if field in receipt}
    return doc


def version_time(version):
    match = VERSION_FILENAME_RE.fullmatch(version + ".json")
    if match is None:
        raise ValueError("invalid version stamp")
    return datetime.strptime(match["stamp"], "%Y%m%dT%H%M%S%f").replace(tzinfo=timezone.utc)


def record_publication(doc, key, receipt, verify_replacement):
    first = doc["receipts"].setdefault("/".join(key), receipt)
    if first["version_id"] != receipt["version_id"]:
        verify_replacement(first, key)
    elif first["dataset_sha256"] != receipt["dataset_sha256"]:
        raise EvidenceError("candidate digest conflicts with its first publication")
    return first


def write_notice(path, code, *, stream, lineage, now, key=None, require_existing=False,
                 reason_code=None, **details):
    """Use the existing v1 writer and its notice lock for item 24 codes."""
    core = {"code": code, "stream_id": stream, "dataset_lineage_id": lineage}
    if key is not None:
        core["target"] = dict(zip(("date", "session"), key))
    if reason_code is not None:
        core["reason_code"] = reason_code
    notice = dict(core, schema=PC.SCHEMA_OWNER_NOTICE,
                  notice_key=PC.sha256_bytes(PC.canonical_json(core).encode("ascii")),
                  noted_at_utc=now, written_by="release", **details)
    PC.append_owner_notice(path, notice, require_existing=require_existing, strict=True)
    return notice["notice_key"]
