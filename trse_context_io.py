#!/usr/bin/env python3
"""
trse_context_io — shared reading and writing of the Step 0 (TRSE) context.

Step 0 repair, 2026-11-28 (design `step0_design_v1.md` section 3.2; owner ruling
2026-11-28: F2-A with F3-A, one landing, behaviour unchanged).

Who uses it:
  - trse_step0.py        (Step 0): stamps `context_identity`, decides "fresh" by
                          identity, carries old `confirmed_windows` before a rewrite.
  - window_optimizer.py   (Step 1 write-back): appends to the separate history file;
                          never writes the context.
  - window_optimizer_bayesian.py and window_optimizer_integration_final.py
                          (the two Rule A readers): one loader.
  - agents/watcher_agent.py (Step 0 freshness by identity).

Nothing here decides Rule A. Rule A stays in the two readers, byte for byte.
No path is hardcoded here; every path comes from the caller.
"""

import contextlib
import fcntl
import hashlib
import json
import os
import sys
import tempfile
from typing import Any, Dict, Optional, Tuple

IDENTITY_SCHEMA = "trse_context_identity.v1"
HISTORY_SCHEMA = "trse_confirmed_windows.v1"
HISTORY_MEANING = (
    "Step 1 best sieve-search configurations that had bidirectional survivors. "
    "Not a measure of prediction-pool hit rate and not validated predictive "
    "success. Nothing reads this file today."
)
HISTORY_CAP = 50          # owner ruling 2026-11-28: keep the 50-entry cap (window_optimizer.py, S121)
RECORD_KIND = "step1_sieve_search_configuration"
LEGACY_SOURCE = "legacy_trse_context"
STEP1_SOURCE = "step1_write_back"

# context_matches reasons (fixed strings)
MATCH = "MATCH"
NO_IDENTITY = "NO_IDENTITY"
DATASET_SHA_MISMATCH = "DATASET_SHA_MISMATCH"
RECORD_COUNT_MISMATCH = "RECORD_COUNT_MISMATCH"
CUTOFF_MISMATCH = "CUTOFF_MISMATCH"
PARAMS_MISMATCH = "PARAMS_MISMATCH"

_DATASET_AUTHORITY_MODULE = "miner.dataset_authority"


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------

def _draw_point(rec: Any) -> Optional[Dict[str, Any]]:
    if isinstance(rec, dict):
        return {"date": rec.get("date"), "session": rec.get("session")}
    return None


def _version_id_from_name(path: str) -> Optional[str]:
    """version_id from the basename when it matches the published version grammar.

    The grammar is the one in miner/dataset_authority.py (VERSION_FILENAME_RE);
    it is imported, not copied. If the import fails, version_id is null.
    """
    try:
        from miner.dataset_authority import VERSION_FILENAME_RE
    except Exception:
        return None
    name = os.path.basename(path)
    if VERSION_FILENAME_RE.match(name):
        return name[:-len(".json")]
    return None


def dataset_identity(path: str) -> Dict[str, Any]:
    """Identity of a dataset file: sha256 of its bytes, size, record count, first and
    last record's date and session, version_id (from the basename, else null) and the
    absolute path (provenance only, never compared). Raises on an unreadable file.
    """
    with open(path, "rb") as f:
        raw = f.read()
    return dataset_identity_from_bytes(raw, path)


def dataset_identity_from_bytes(raw: bytes, path: str) -> Dict[str, Any]:
    """dataset_identity() of bytes already read from `path`. [fix pass 2, item 1] Step 0
    reads the dataset file once and builds both the draws and the identity from the same
    bytes, so the identity stamp always names the draws the context was built on."""
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"dataset {path!r} is not a top-level JSON array")
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
        "record_count": len(data),
        "first_draw": _draw_point(data[0]) if data else None,
        "last_draw": _draw_point(data[-1]) if data else None,
        "version_id": _version_id_from_name(path),
        "path": os.path.abspath(path),
    }


def frozen_dataset_identity(frozen: Any) -> Dict[str, Any]:
    """The same shape as dataset_identity(), from a miner.dataset_authority.FrozenDataset.

    A dataset frozen from an explicit path (not the pointer) carries no first/last draw;
    this is the case WATCHER's children hit (miner/dataset_authority.py, case 2 of
    resolve_dataset_path). Then they are read from the frozen file itself, and used only
    if the bytes read hash to the frozen sha256. If the read fails or the bytes differ
    they stay null and the cut-off is not compared (the sha256 still pins the bytes).
    [sync pass, test gap 8]"""
    first, last = frozen.first_draw, frozen.last_draw
    if first is None or last is None:
        try:
            with open(frozen.path, "rb") as f:
                raw = f.read()
            if hashlib.sha256(raw).hexdigest() == frozen.sha256:
                data = json.loads(raw.decode("utf-8"))
                if isinstance(data, list) and data:
                    first = first if first is not None else _draw_point(data[0])
                    last = last if last is not None else _draw_point(data[-1])
        except Exception:
            pass
    return {
        "sha256": frozen.sha256,
        "size_bytes": frozen.size_bytes,
        "record_count": frozen.record_count,
        "first_draw": first,
        "last_draw": last,
        "version_id": frozen.version_id,
        "path": frozen.path,
    }


def build_context_identity(dataset_identity: Dict[str, Any], k_clusters: Any,
                           recommended_window_size: Any, trse_version: str,
                           generated_utc: str) -> Dict[str, Any]:
    """The `context_identity` block Step 0 adds to its context."""
    return {
        "schema": IDENTITY_SCHEMA,
        "dataset": dict(dataset_identity),
        "historical_cutoff": dataset_identity.get("last_draw"),
        "params": {
            "k_clusters": k_clusters,
            "recommended_window_size": recommended_window_size,
        },
        "trse_version": trse_version,
        "generated_utc": generated_utc,
    }


def _same_value(a: Any, b: Any) -> bool:
    """Exact compare: same type and same value. No truncation and no coercion, so a
    caller k_clusters of 5.9, 5.0, "5" or True does not match a stored 5 (fix pass 1, n1)."""
    return type(a) is type(b) and a == b


def _same_point(a: Any, b: Any) -> bool:
    if not isinstance(a, dict) or not isinstance(b, dict):
        return a == b
    return (a.get("date"), a.get("session")) == (b.get("date"), b.get("session"))


def context_matches(ctx: Optional[dict], dataset_identity: Dict[str, Any],
                    params: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
    """(True, "MATCH") when the context's identity block names this dataset (and these
    params, when given). Otherwise (False, reason) with a fixed reason string.

    sha256 and record_count are always compared. The cut-off is compared only when both
    sides have it (the context's `historical_cutoff` and `dataset_identity`'s
    `last_draw` both non-null); a context is never refused only because one side lacks
    it, since the sha256 already pins the bytes. [sync pass, test gap 8]
    """
    block = ctx.get("context_identity") if isinstance(ctx, dict) else None
    if not isinstance(block, dict) or not isinstance(block.get("dataset"), dict):
        return False, NO_IDENTITY
    ds = block["dataset"]
    if not ds.get("sha256") or ds.get("sha256") != dataset_identity.get("sha256"):
        return False, DATASET_SHA_MISMATCH
    if ds.get("record_count") != dataset_identity.get("record_count"):
        return False, RECORD_COUNT_MISMATCH
    want_cutoff = dataset_identity.get("last_draw")
    have_cutoff = block.get("historical_cutoff")
    if want_cutoff is not None and have_cutoff is not None \
            and not _same_point(have_cutoff, want_cutoff):
        return False, CUTOFF_MISMATCH
    if params is not None:
        have = block.get("params") or {}
        for key, value in params.items():
            if key not in have or not _same_value(have.get(key), value):
                return False, PARAMS_MISMATCH
    return True, MATCH


def _cutoff_text(point: Any) -> str:
    if isinstance(point, dict):
        return f"{point.get('date')} {point.get('session')}"
    return "unknown"


# ---------------------------------------------------------------------------
# The one Rule A loader
# ---------------------------------------------------------------------------

def _frozen_dataset():
    """The run's frozen dataset, or None. The module is looked up, not imported: if
    this process never imported miner.dataset_authority, no dataset was frozen in it."""
    mod = sys.modules.get(_DATASET_AUTHORITY_MODULE)
    if mod is None:
        return None
    try:
        return mod.get_frozen_dataset()
    except Exception:
        return None


def load_accepted_context(path: str, log_prefix: Optional[str] = None) -> Optional[dict]:
    """The one loader for both Rule A paths. Never raises.

    Same order and messages as the two loaders it replaces:
      - log_prefix None  -> the bayesian path's messages (window_optimizer_bayesian.py):
        empty path and absent file are silent; read errors print "Could not load context".
      - log_prefix given -> the partition path's messages (window_optimizer_integration_final.py),
        e.g. "[TRSE][P0] No context found — running with default bounds".
    Then, if a dataset is frozen in this process, the context's identity must name it
    (sha256, record count, cutoff); otherwise it is refused and None is returned.
    """
    bayes = log_prefix is None
    p = "[TRSE]" if bayes else log_prefix
    try:
        if not path or not os.path.exists(path):
            if not bayes:
                print(f"{p} No context found — running with default bounds")
            return None
        with open(path) as f:
            ctx = json.load(f)
        # Version guard — require v1.15+ for regime_type field
        version = ctx.get('trse_version', '0.0.0')
        major, minor = int(version.split('.')[0]), int(version.split('.')[1])
        if (major, minor) < (1, 15):
            print(f"{p} Context version {version} < 1.15 — skipping bounds narrowing")
            return None
    except Exception as e:
        if bayes:
            print(f"{p} Could not load context: {e} — running with default bounds")
        else:
            print(f"{p} Context load failed (non-fatal): {e}")
        return None

    try:
        frozen = _frozen_dataset()
        if frozen is None:
            print(f"{p} context identity not checked: no dataset frozen in this process")
            return ctx
        want = frozen_dataset_identity(frozen)
        ok, reason = context_matches(ctx, want)
        if not ok:
            block = ctx.get("context_identity") if isinstance(ctx, dict) else None
            built = _cutoff_text(block.get("historical_cutoff")) if isinstance(block, dict) else "unknown"
            print(f"{p} context refused ({reason}): built on {built}, run dataset "
                  f"{_cutoff_text(want.get('last_draw'))} - running Step 1 with default bounds")
            return None
        return ctx
    except Exception as e:
        if bayes:
            print(f"{p} Could not load context: {e} — running with default bounds")
        else:
            print(f"{p} Context load failed (non-fatal): {e}")
        return None


# ---------------------------------------------------------------------------
# History file (confirmed_windows, moved out of the context)
# ---------------------------------------------------------------------------

def history_path_for(context_path: str) -> str:
    """`<context path without .json>_confirmed_windows.json`, beside the context."""
    base = context_path[:-len(".json")] if context_path.endswith(".json") else context_path
    return base + "_confirmed_windows.json"


def write_json_atomic(path: str, obj: Any) -> None:
    """Write JSON (indent 2) to a temp file in the same directory, then os.replace.

    The new file keeps the old file's permission bits; a new file gets the umask
    default, as a plain open(path, "w") would."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    if os.path.exists(path):
        mode = os.stat(path).st_mode & 0o7777
    else:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _empty_history() -> Dict[str, Any]:
    return {"schema": HISTORY_SCHEMA, "meaning": HISTORY_MEANING, "entries": []}


def _read_history(history_path: str) -> Dict[str, Any]:
    if not os.path.exists(history_path):
        return _empty_history()
    with open(history_path) as f:
        hist = json.load(f)
    if not isinstance(hist, dict) or not isinstance(hist.get("entries"), list):
        raise ValueError(f"history file {history_path!r} is not a {HISTORY_SCHEMA} file")
    hist.setdefault("schema", HISTORY_SCHEMA)
    hist.setdefault("meaning", HISTORY_MEANING)
    return hist


# [fix pass 1, B5] Every read-modify-write of the history file holds an exclusive
# advisory lock (fcntl.flock) on a sidecar file beside it, so two writers at once
# (Step 0 and Step 1, or parallel Step 1 runs) cannot lose each other's entries.
# The lock file is created on first use and never removed (removing it would let a
# waiting writer and a new writer lock two different files).
def history_lock_path(history_path: str) -> str:
    """`<history path>.lock`, beside the history file."""
    return history_path + ".lock"


@contextlib.contextmanager
def _history_lock(history_path: str):
    lock_path = history_lock_path(history_path)
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)          # closing the descriptor releases the lock


# [fix pass 3, Beta R2 finding 4] One more lock, on the CONTEXT, not the history. Step 0
# holds it from its carry through its context replace; the landing refresh holds it from
# its carry through its undo (or its swap). So no Step 0 can finish a carry and then
# replace the context inside the landing's carry-to-undo gap, which is the interleaving
# Beta drove: the landing's undo moved the history out, the other Step 0 then replaced
# the legacy context, and the 20 entries were left only in the evidence folder. It is a
# separate file from the history lock because the carry takes the history lock inside
# it (two flocks on one file from one process would deadlock). Created on first use and
# never removed, for the same reason as the history lock.
def context_lock_path(context_path: str) -> str:
    """`<context path>.lock`, beside the context."""
    return context_path + ".lock"


@contextlib.contextmanager
def context_write_lock(context_path: str):
    """Exclusive flock on context_lock_path(context_path), waiting as long as it takes."""
    lock_path = context_lock_path(context_path)
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)          # closing the descriptor releases the lock


# [fix pass 1, B3] A legacy entry is known by its whole content (canonical JSON) and by
# which copy of that content it is (1st, 2nd, ...) in the old context. Entries that share
# a timestamp, or have none, are all carried; a second carry still adds nothing.
def _canonical(entry: Any) -> str:
    return json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _legacy_keys(legacy: list) -> list:
    seen_count: Dict[str, int] = {}
    keys = []
    for entry in legacy:
        digest = hashlib.sha256(_canonical(entry).encode("utf-8")).hexdigest()
        n = seen_count.get(digest, 0) + 1
        seen_count[digest] = n
        keys.append(f"{digest}#{n}")
    return keys


# [fix pass 1, B4] The carry never changes an entry's own keys. Its tags go under one
# new key. If an old entry already has that key, the next free `carried_from_<n>` is used.
LEGACY_TAG_KEY = "carried_from"


def _tagged(entry: Any) -> Dict[str, Any]:
    tags = {
        "source": LEGACY_SOURCE,
        "record_kind": RECORD_KIND,
        "dataset": None,
        "context_generated_utc": None,
        "context_dataset_sha256": None,
        "context_accepted": None,
        "context_refusal_reason": None,
    }
    if not isinstance(entry, dict):
        # not an object: kept whole, as a value, beside the tags
        return {"carried_value": entry, LEGACY_TAG_KEY: tags}
    rec = dict(entry)
    key, n = LEGACY_TAG_KEY, 0
    while key in rec:
        n += 1
        key = f"{LEGACY_TAG_KEY}_{n}"
    rec[key] = tags
    return rec


def _ts_key(entry: Any) -> str:
    ts = entry.get("timestamp") if isinstance(entry, dict) else None
    return "" if ts is None else str(ts)


class CarryResult(int):
    """What a carry did. Its int value is `kept`: the legacy entries this call put in the
    history file that are still there after the 50 cap. `trimmed` were carried (and marked
    as carried) but the cap cut them at once, because the history already held 50 newer
    entries. `trimmed_existing` are older history entries the cap cut to make room.
    [fix pass 1, B2]"""

    def __new__(cls, kept: int = 0, trimmed: int = 0, trimmed_existing: int = 0,
                already_carried: int = 0):
        obj = int.__new__(cls, kept)
        obj.kept = kept
        obj.trimmed = trimmed
        obj.trimmed_existing = trimmed_existing
        obj.already_carried = already_carried
        return obj

    @property
    def added(self) -> int:
        return self.kept + self.trimmed

    def summary(self) -> str:
        return (f"{self.added} confirmed_windows entries carried: kept {self.kept}, "
                f"trimmed by the {HISTORY_CAP}-entry cap {self.trimmed} "
                f"(older history entries trimmed {self.trimmed_existing}; "
                f"already carried before {self.already_carried})")


def carry_legacy_windows(context_path: str, history_path: str) -> int:
    """Copy any `confirmed_windows` found in the existing context into the history file.

    - Each carried entry is the old entry unchanged plus one new key, `carried_from`
      (source `legacy_trse_context`, record_kind, identity fields null, not guessed).
    - Legacy entries go in by timestamp order among the history's entries (the history's
      own order is kept); then the cap keeps the newest HISTORY_CAP, as before.
    - Idempotent: each old entry is known by its canonical JSON and its copy number, and
      those keys are kept in the history file outside the capped list, so a second carry
      adds nothing, even after the cap has dropped entries.
    - Holds the history lock for the whole read-modify-write.

    Returns a CarryResult (an int: the carried entries still in the file after the cap;
    `.trimmed`, `.trimmed_existing`, `.added`, `.summary()` give the rest). Raises on a
    read or write error (callers decide; Step 0 then does not overwrite the context).
    """
    if not context_path or not os.path.exists(context_path):
        return CarryResult()
    with open(context_path) as f:
        ctx = json.load(f)
    legacy = ctx.get("confirmed_windows") if isinstance(ctx, dict) else None
    if not isinstance(legacy, list) or not legacy:
        return CarryResult()
    keys = _legacy_keys(legacy)
    with _history_lock(history_path):
        hist = _read_history(history_path)
        carried = hist.setdefault("legacy_carried_keys", [])
        seen = set(carried)
        new = [(_tagged(e), k) for e, k in zip(legacy, keys) if k not in seen]
        already = len(legacy) - len(new)
        if not new:
            return CarryResult(already_carried=already)
        # stable sort of the new entries by timestamp, then merge into the history's order
        new.sort(key=lambda pair: _ts_key(pair[0]))
        old = hist["entries"]
        merged, i, j = [], 0, 0
        while i < len(old) and j < len(new):
            if _ts_key(new[j][0]) <= _ts_key(old[i]):
                merged.append(new[j][0]); j += 1
            else:
                merged.append(old[i]); i += 1
        merged.extend(old[i:])
        merged.extend(rec for rec, _ in new[j:])
        cut = merged[:-HISTORY_CAP] if len(merged) > HISTORY_CAP else []
        new_ids = {id(rec) for rec, _ in new}
        trimmed = sum(1 for x in cut if id(x) in new_ids)
        trimmed_existing = len(cut) - trimmed
        hist["entries"] = merged[-HISTORY_CAP:]
        carried.extend(k for _, k in new)
        if trimmed:
            hist["legacy_trimmed_by_cap"] = int(hist.get("legacy_trimmed_by_cap", 0)) + trimmed
        write_json_atomic(history_path, hist)
        return CarryResult(kept=len(new) - trimmed, trimmed=trimmed,
                           trimmed_existing=trimmed_existing, already_carried=already)


def append_history_entry(history_path: str, entry: Dict[str, Any]) -> None:
    """Read, append, keep the last HISTORY_CAP entries, write atomically; under the
    history lock."""
    with _history_lock(history_path):
        hist = _read_history(history_path)
        hist["entries"].append(entry)
        hist["entries"] = hist["entries"][-HISTORY_CAP:]
        write_json_atomic(history_path, hist)
