"""
utils/gate_reservation.py -- item 7 Lane 1, unit U4: the slice reservation, read by default.

Plan v3 §B.2b; build brief BUILD_BRIEF_ITEM7_LANE1_20261201.md §2.3, §3.4, §4.1. Team Alpha.

One committed file, configs/walk_forward_gate.json, carries `slices` and `reservation`
(dataset sha256, record count, date_session_map_sha256). Every ordinary entry point that
grades, labels, validates or selects on a combined index range calls check_range() or
check_dataset() with NO flag and NO off switch:

  * a missing or unreadable file is a refusal (RESERVATION_MISSING), never a pass;
  * a range overlapping a sealed slice is refused (RESERVATION_OVERLAP);
  * a range overlapping the active slice is refused unless a gate try names it and verifies
    (ACTIVE_SLICE_OUTSIDE_TRY / GATE_TRY_UNVERIFIED). [s99f R-1/R-2/R-3, lead D-GATETRY] A try
    verifies only when the gate journal (read with agents/walk_forward_gate_io's chain-verified
    reader, under the state root io.gate_paths resolves) holds its TRY_DECLARED with the
    declaration file's sha256 and no TRY_ENDED for it; the range must lie inside the declared
    span and the purpose must be listed in reservation.gate_try_purposes (absent = none);
  * index bounds are valid only with the reserved dataset: the reserved file itself, a copy or
    append whose first record_count (date, session) keys verify (setting
    reservation_dataset_match, default sha_or_key_prefix), or [s99f F1/L-8, port §6 P-B] a
    SHORTER file whose keys are exactly the first n reserved keys (offsets valid, so its ranges
    are still checked); otherwise DATASET_MISMATCH, or, only under
    reservation_foreign_dataset admit_disjoint_dates, a foreign file with no date inside a
    protected slice (dates parsed strictly as ISO YYYY-MM-DD, s99f F-5).

Light import on purpose: json, hashlib, os, pathlib only. agents/walk_forward_gate_io is
imported lazily, and only when a gate try is to be verified.

No draw value is read here. Only `date` and `session` of each record are read.
"""
from __future__ import annotations

import codecs
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_REL = Path("configs") / "walk_forward_gate.json"

PURPOSES = ("wf_frame", "wf_selfplay_window", "wf_split", "step1_screen", "step1_split",
            "step3_label_block", "selfplay_sieve_params", "gate_try",
            # [s99f R-6] the wf driver's two-arm hook (e2e_walk_forward.py load_arms)
            "wf_arms")

# Slice states. Only `released` admits ordinary use; `active` admits the named gate try
# only; every other state (sealed, closed, spent, or an unknown word) refuses: fail closed.
STATE_ACTIVE = "active"
STATE_RELEASED = "released"
PROTECTED_STATES_KNOWN = ("sealed", "active", "closed", "spent")

# §4.1 Q3: reservation_dataset_match.
DATASET_MATCH_VALUES = ("sha_or_key_prefix", "sha_only")
DATASET_MATCH_DEFAULT = "sha_or_key_prefix"
# U4 D1 (owner point P-A): a dataset that is neither the reserved one nor a verified
# copy/append/prefix. Plan B.2b: "Dataset mismatch is a refusal" -> code default `refuse`.
# `admit_disjoint_dates` admits it only when every protected slice declares its date span
# and no record of the dataset has a date inside one (practice streams, synthetic fixtures).
FOREIGN_DATASET_VALUES = ("refuse", "admit_disjoint_dates")
FOREIGN_DATASET_DEFAULT = "refuse"
# [s99f F-5] the one date format admit_disjoint_dates compares (slice dates and record dates).
ISO_DATE_LEN = len("YYYY-MM-DD")

ERROR_CODES = ("RESERVATION_MISSING", "RESERVATION_OVERLAP", "DATASET_MISMATCH",
               "KEY_MAP_UNVERIFIED", "ACTIVE_SLICE_OUTSIDE_TRY", "SIEVE_PARAMS_OVERLAP",
               # added by U4 (the brief's list has no code for these cases):
               "RESERVATION_INVALID", "PURPOSE_UNKNOWN", "GATE_TRY_UNVERIFIED",
               # [s104a owner R12] a gate-try label block that does not end at a declared origin
               "LABEL_BLOCK_PAST_ORIGIN",
               # [s109e A3-1, owner F5] a named gate config that is not the committed one
               "CONFIG_NOT_COMMITTED")
# [s99f R-4/R-5, lead D-STATE] detail word inside GATE_TRY_UNVERIFIED when the config names no
# absolute state_root: no gate try can be verified (fail closed).
STATE_ROOT_UNSET = "STATE_ROOT_UNSET"


class ReservationError(Exception):
    """str(e) = f"{code}: {detail}"; .code is one of ERROR_CODES."""

    def __init__(self, code: str, detail: str):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


# --------------------------------------------------------------------------- helpers
def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_hex64(x: Any) -> bool:
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def iso_date(value: Any):
    """[s99f F-5] A date as datetime.date, parsed strictly as ISO YYYY-MM-DD; else None.
    Dates are never compared as strings: another format (MM/DD/YYYY) would compare wrong."""
    import datetime as _dt
    if not isinstance(value, str) or len(value) != ISO_DATE_LEN or value[4] != "-" or value[7] != "-":
        return None
    if not (value[:4] + value[5:7] + value[8:]).isdigit():
        return None
    try:
        return _dt.date.fromisoformat(value)
    except ValueError:
        return None


def date_session_map_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """sha256 of canonical [[date, session], ...] in stored order. No draw values."""
    keys = []
    for i, r in enumerate(rows):
        if not isinstance(r, Mapping) or "date" not in r or "session" not in r:
            raise ReservationError("KEY_MAP_UNVERIFIED",
                                   f"record {i} has no (date, session) key")
        keys.append([str(r["date"]), str(r["session"])])
    return _sha256_bytes(canonical_json(keys).encode("ascii"))


# --------------------------------------------------------------------------- config
def default_config_path() -> Path:
    return REPO_ROOT / DEFAULT_CONFIG_REL


def _norm_slices(raw: Any, cfg_path: Path) -> List[Dict[str, Any]]:
    """Accepts {name: {...}} or [{"name"|"slice": ..., ...}]. Range keys: "range" | "span" |
    "index" | ("start", "end"); half-open [start, end). Optional "dates": [first, last]."""
    if isinstance(raw, Mapping):
        items = [(str(k), v) for k, v in raw.items()]
    elif isinstance(raw, list):
        items = []
        for v in raw:
            if not isinstance(v, Mapping):
                raise ReservationError("RESERVATION_INVALID", f"{cfg_path}: slice entry {v!r}")
            items.append((str(v.get("name", v.get("slice"))), v))
    else:
        raise ReservationError("RESERVATION_INVALID", f"{cfg_path}: 'slices' must be a map or list")
    out = []
    for name, v in items:
        if not isinstance(v, Mapping) or name in ("None", ""):
            raise ReservationError("RESERVATION_INVALID", f"{cfg_path}: slice {name!r}: {v!r}")
        rng = None
        for k in ("range", "span", "index"):
            if k in v:
                rng = v[k]
                break
        if rng is None and "start" in v and "end" in v:
            rng = [v["start"], v["end"]]
        if (not isinstance(rng, (list, tuple)) or len(rng) != 2 or not all(_is_int(x) for x in rng)
                or not 0 <= rng[0] < rng[1]):
            raise ReservationError("RESERVATION_INVALID",
                                   f"{cfg_path}: slice {name!r} has no valid half-open range: {rng!r}")
        state = v.get("state")
        if not isinstance(state, str) or not state:
            raise ReservationError("RESERVATION_INVALID", f"{cfg_path}: slice {name!r} has no state")
        dates = v.get("dates")
        if dates is not None and (not isinstance(dates, (list, tuple)) or len(dates) != 2
                                  or not all(iso_date(d) is not None for d in dates)
                                  or iso_date(dates[0]) > iso_date(dates[1])):
            # [s99f F-5] slice dates must be ISO YYYY-MM-DD, first <= last
            raise ReservationError("RESERVATION_INVALID", f"{cfg_path}: slice {name!r} dates {dates!r} "
                                   f"are not two ISO YYYY-MM-DD dates, first <= last")
        out.append({"name": name, "start": int(rng[0]), "end": int(rng[1]),
                    "state": state.lower(), "dates": list(dates) if dates else None})
    names = [s["name"] for s in out]
    if len(set(names)) != len(names):
        raise ReservationError("RESERVATION_INVALID", f"{cfg_path}: duplicate slice names {names}")
    return out


def _norm_prefix_maps(raw: Any, ds: str, rc: int, p: Path) -> Tuple[Dict[int, str], bool]:
    """[s99f F1/L-8] reservation.verified_prefixes:
         {"of_dataset_sha256": <hex64>, "key_maps": {"<n>": date_session_map_sha256 of the first n
          (date, session) keys of THAT dataset}}.
    Config, not code; absent = no entry. The entries describe one dataset: they apply only when
    of_dataset_sha256 is the reserved dataset_sha256 (then each n must lie in [1, record_count)).
    Entries made for another dataset (e.g. a test config that rebinds the reservation to a
    synthetic file and keeps the committed entries) are not applicable: they admit nothing.
    Returns (maps, applicable)."""
    if raw is None:
        return {}, False
    if (not isinstance(raw, Mapping) or not _is_hex64(raw.get("of_dataset_sha256"))
            or not isinstance(raw.get("key_maps"), Mapping) or set(raw) - {"of_dataset_sha256", "key_maps"}):
        raise ReservationError("RESERVATION_INVALID",
                               f"{p}: reservation.verified_prefixes must be {{\"of_dataset_sha256\": "
                               f"hex64, \"key_maps\": {{\"<n>\": hex64}}}}; got {raw!r}")
    out = {}
    for k, v in raw["key_maps"].items():
        n = int(k) if isinstance(k, str) and k.isdigit() and not k.startswith("0") else None
        if n is None or not _is_hex64(v):
            raise ReservationError("RESERVATION_INVALID",
                                   f"{p}: reservation.verified_prefixes.key_maps entry {k!r}: {v!r} "
                                   f"needs a positive integer key and a hex64 key-map sha256")
        out[n] = v
    if raw["of_dataset_sha256"] != ds:
        return {}, False                        # another dataset's prefixes: admit nothing
    bad = sorted(n for n in out if not 1 <= n < rc)
    if bad:
        raise ReservationError("RESERVATION_INVALID",
                               f"{p}: reservation.verified_prefixes.key_maps {bad} are not in "
                               f"[1, {rc}) for the reserved dataset {ds}")
    return out, True


def load_reservation(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Read `slices` and `reservation` (and U4's own settings and `state_root`) from the gate
    config. Missing file, or a file without both sections -> RESERVATION_MISSING."""
    p = Path(config_path) if config_path is not None else default_config_path()
    try:
        raw = p.read_bytes()
    except FileNotFoundError:
        raise ReservationError("RESERVATION_MISSING",
                               f"{p} does not exist; the reservation is read by default and a "
                               f"missing file is a refusal (plan v3 B.2b)") from None
    except OSError as e:
        raise ReservationError("RESERVATION_MISSING", f"{p} unreadable: {e}") from None
    try:
        cfg = json.loads(raw)
    except ValueError as e:
        raise ReservationError("RESERVATION_MISSING", f"{p} is not valid JSON: {e}") from None
    if not isinstance(cfg, dict) or "slices" not in cfg or "reservation" not in cfg:
        raise ReservationError("RESERVATION_MISSING",
                               f"{p} has no 'slices' and 'reservation' sections")
    res = cfg["reservation"]
    if not isinstance(res, Mapping):
        raise ReservationError("RESERVATION_INVALID", f"{p}: 'reservation' must be an object")
    ds = res.get("dataset_sha256")
    rc = res.get("record_count")
    km = res.get("date_session_map_sha256")
    if not _is_hex64(ds) or not _is_int(rc) or rc < 1 or not _is_hex64(km):
        raise ReservationError("RESERVATION_INVALID",
                               f"{p}: reservation needs dataset_sha256 (hex64), record_count (int "
                               f">= 1) and date_session_map_sha256 (hex64); got {dict(res)!r}")
    slices = _norm_slices(cfg["slices"], p)
    # [s99f F5 blind group] a slice may run past the reserved record_count: it then also
    # reserves rows an append adds later (brief §2.3 sets no such limit; refusing it protected
    # nothing). Its positions are still positions of the reserved dataset's index.
    match = cfg.get("reservation_dataset_match", res.get("dataset_match", DATASET_MATCH_DEFAULT))
    if match not in DATASET_MATCH_VALUES:
        raise ReservationError("RESERVATION_INVALID",
                               f"{p}: reservation_dataset_match {match!r} not in {DATASET_MATCH_VALUES}")
    foreign = cfg.get("reservation_foreign_dataset",
                      res.get("foreign_dataset", FOREIGN_DATASET_DEFAULT))
    if foreign not in FOREIGN_DATASET_VALUES:
        raise ReservationError("RESERVATION_INVALID",
                               f"{p}: reservation_foreign_dataset {foreign!r} not in "
                               f"{FOREIGN_DATASET_VALUES}")
    # [s99f R-2, lead D-GATETRY] purposes a verified gate try admits to its active slice.
    gtp = res.get("gate_try_purposes", [])
    if (not isinstance(gtp, list) or not all(isinstance(x, str) for x in gtp)
            or set(gtp) - set(PURPOSES)):
        raise ReservationError("RESERVATION_INVALID",
                               f"{p}: reservation.gate_try_purposes {gtp!r} must be a list of "
                               f"purposes from {PURPOSES} (absent = none admitted)")
    prefix_maps, prefix_ok = _norm_prefix_maps(res.get("verified_prefixes"), ds, int(rc), p)
    dpath = res.get("dataset_path")
    if dpath is not None and (not isinstance(dpath, str) or not dpath):
        raise ReservationError("RESERVATION_INVALID", f"{p}: reservation.dataset_path {dpath!r}")
    # [s99f R-4/R-5, lead D-STATE] the gate state root is resolved by ONE function,
    # agents/walk_forward_gate_io.gate_paths_if_set (the readers' form of io.gate_paths), and only
    # when a try is verified. Here only the raw values are kept; "state_root" is an informative
    # echo of an absolute configured path, never used to find gate state.
    sr, sf = cfg.get("state_root"), cfg.get("stop_file")
    hs = cfg.get("horizon_source")
    return {"config_path": str(p.resolve()), "config_sha256": _sha256_bytes(raw),
            "slices": slices,
            "reservation": {"dataset_sha256": ds, "record_count": int(rc),
                            "date_session_map_sha256": km, "dataset_path": dpath,
                            "prefix_key_maps": prefix_maps,
                            "verified_prefixes_applicable": prefix_ok},
            "settings": {"reservation_dataset_match": match,
                         "reservation_foreign_dataset": foreign,
                         "gate_try_purposes": list(gtp),
                         "horizon_source": hs},
            "state_root": str(sr) if isinstance(sr, str) and sr and os.path.isabs(sr) else None,
            "gate_paths_cfg": {"state_root": sr, "stop_file": sf}}


def protected_slices(res: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [s for s in res["slices"] if s["state"] != STATE_RELEASED]


# [s101x X1-3] what of a config the reservation reads: a config named by a caller must carry
# exactly the committed values for these (other keys, e.g. consumer or wf, may differ).
RESERVATION_FIELDS = ("slices", "reservation", "settings", "state_root", "gate_paths_cfg")


def require_committed_reservation(config_path) -> Dict[str, Any]:
    """[s101x X1-3] A gate config named by a caller (a CLI flag, the gate hook context) is used
    only when its reservation is the committed one (default_config_path()): same slices, states,
    reserved dataset, settings and gate state root. Otherwise RESERVATION_INVALID: a config of
    one's own can not release a slice (NO flag and NO off switch). Returns the loaded reservation."""
    named = load_reservation(config_path)
    committed = load_reservation(default_config_path())
    diff = [k for k in RESERVATION_FIELDS if named[k] != committed[k]]
    if diff:
        raise ReservationError("RESERVATION_INVALID",
                               f"{named['config_path']} differs from the committed reservation "
                               f"{committed['config_path']} in {diff}; a named config may not change "
                               f"the reservation")
    return named


# [s109e A3-1, owner F5 "gate under a non-committed config: refuse before declaring the try"]
# The gate itself (declare_try) runs only under the committed config: every top-level key of the
# named file must equal the committed file's, compared as canonical JSON (so 1 vs 1.0 vs true
# differ). The file's own location is never compared. The only other keys left out are the ones
# the COMMITTED config lists in NAMED_CONFIG_FREE_KEY (committed value []: none); a named config
# cannot widen that list, because the list is itself compared. These keys can never be listed:
NAMED_CONFIG_FREE_KEY = "named_config_free_keys"
NAMED_CONFIG_NEVER_FREE = ("named_config_free_keys", "schema", "slices", "reservation",
                           "state_root", "stop_file", "reservation_dataset_match",
                           "reservation_foreign_dataset", "horizon_source")


def _raw_config_object(p: Path, data: Optional[bytes] = None) -> Dict[str, Any]:
    try:
        obj = json.loads(Path(p).read_bytes() if data is None else data)
    except (OSError, ValueError) as e:
        raise ReservationError("RESERVATION_INVALID", f"{p}: not a readable JSON config: {e}")
    if not isinstance(obj, Mapping):
        raise ReservationError("RESERVATION_INVALID", f"{p}: a gate config is a JSON object")
    return dict(obj)


def named_config_free_keys(committed: Mapping[str, Any], where="the committed config") -> List[str]:
    """The committed config's list of keys a named config may change. Absent, not a list of
    unique strings, or naming a key of NAMED_CONFIG_NEVER_FREE: refused (no code default)."""
    free = committed.get(NAMED_CONFIG_FREE_KEY)
    if (not isinstance(free, list) or not all(isinstance(k, str) and k for k in free)
            or len(set(free)) != len(free)):
        raise ReservationError("RESERVATION_INVALID",
                               f"{where}: {NAMED_CONFIG_FREE_KEY} must be a list of unique key "
                               f"names (committed value []); got {free!r}")
    bad = sorted(set(free) & set(NAMED_CONFIG_NEVER_FREE))
    if bad:
        raise ReservationError("RESERVATION_INVALID",
                               f"{where}: {NAMED_CONFIG_FREE_KEY} may not name {bad}")
    return list(free)


def require_committed_config(config_path) -> Dict[str, Any]:
    """[s109e A3-1] The whole named config equals the committed one (default_config_path()),
    key by key, except the committed list NAMED_CONFIG_FREE_KEY. Also runs
    require_committed_reservation. Refused CONFIG_NOT_COMMITTED naming the differing keys
    (never their values). Returns {config_sha256, committed_sha256, free_keys, reservation}."""
    res = require_committed_reservation(config_path)
    named_p, committed_p = Path(config_path), default_config_path()
    # [s109n A4-1b] the named file is read ONCE: the keys compared and the config_sha256 returned
    # are of the same bytes, so a caller that compares config_sha256 with the sha256 its config
    # dict was loaded from (agents/walk_forward_gate._require_config_in_use) checks exactly the
    # bytes that passed here (no swap between two reads)
    try:
        named_bytes = named_p.read_bytes()
    except OSError as e:
        raise ReservationError("RESERVATION_INVALID", f"{named_p}: not a readable JSON config: {e}")
    named, committed = _raw_config_object(named_p, named_bytes), _raw_config_object(committed_p)
    free = set(named_config_free_keys(committed, str(committed_p)))
    keys = (set(named) | set(committed)) - free
    diff = sorted(k for k in keys if k not in named or k not in committed
                  or canonical_json(named[k]) != canonical_json(committed[k]))
    if diff:
        raise ReservationError("CONFIG_NOT_COMMITTED",
                               f"{named_p} differs from the committed gate config {committed_p} "
                               f"in {diff}; the gate runs a try only under the committed config "
                               f"(owner F5); keys a named config may change: {sorted(free)}")
    return {"config_sha256": _sha256_bytes(named_bytes),
            "committed_sha256": _sha256_bytes(committed_p.read_bytes()),
            "free_keys": sorted(free), "reservation": res}


def configured_horizon_source(config_path: Optional[Path] = None) -> str:
    """[s99f R-8] The one horizon_source: the gate config's. Absent or not a string -> refused
    (RESERVATION_INVALID); there is no code default."""
    res = load_reservation(config_path)
    hs = res["settings"]["horizon_source"]
    if not isinstance(hs, str) or not hs:
        raise ReservationError("RESERVATION_INVALID",
                               f"{res['config_path']} gives no horizon_source; the search-input "
                               f"horizon source is config only (no code default)")
    return hs


# --------------------------------------------------------------------------- dataset
_BINDING_CACHE: Dict[Tuple[str, ...], Dict[str, Any]] = {}


def _load_rows(path: Path) -> List[Any]:
    try:
        with open(path, "rb") as f:
            data = json.loads(f.read())
    except (OSError, ValueError) as e:
        raise ReservationError("KEY_MAP_UNVERIFIED", f"dataset {path} unreadable: {e}") from None
    if isinstance(data, Mapping) and isinstance(data.get("draws"), list):
        data = data["draws"]
    if not isinstance(data, list):
        raise ReservationError("KEY_MAP_UNVERIFIED", f"dataset {path} is not a record list")
    return data


KEY_PREFIX_CHUNK = 1 << 16


def load_records_prefix(path: Path, n: int) -> List[Any]:
    """[s109e A3-4] The first n records of a dataset, whole (see _load_key_prefix). The gate try's
    run-copy builder compares its prefix file with the declared dataset's first n records."""
    return _load_key_prefix(path, n, keys_only=False)


def load_records_capped(path: Path, n: int) -> Tuple[List[Any], bool]:
    """[s109n A4-4b, owner R12] (the first n records, whether the list has MORE than n) of a
    dataset that is a top-level JSON list. Records 0..n-1 are decoded one at a time; record n
    and later are never decoded: after record n-1 the next non-space character tells (',' more,
    ']' end). A file that is not a top-level JSON list is refused (KEY_MAP_UNVERIFIED), never
    read whole. The run-copy builder in a gate try reads its --dataset only through this, so a
    file that runs past the origin is refused without any row at or after the origin parsed."""
    return _records_prefix(path, n, keys_only=False, probe_more=True)


def _load_key_prefix(path: Path, n: int, keys_only: bool = True) -> List[Dict[str, Any]]:
    """[s109e A3-4] See _records_prefix (kept as the binding's own entry point)."""
    return _records_prefix(path, n, keys_only)


def _records_prefix(path: Path, n: int, keys_only: bool = True, probe_more: bool = False):
    """[s109e A3-4] The (date, session) keys of the first n records of a dataset that is a JSON
    list, parsed one record at a time; parsing stops after record n-1 (bytes past it are read from
    disk at most one chunk ahead, never decoded). A file that is not a top-level list (e.g. the
    {"draws": [...]} form) falls back to _load_rows. Raises KEY_MAP_UNVERIFIED as _load_rows does.
    keys_only=False keeps each record whole (load_records_prefix)."""
    dec = json.JSONDecoder()
    u8 = codecs.getincrementaldecoder("utf-8")()             # a chunk may split a character
    out: List[Dict[str, Any]] = []
    try:
        with open(path, "rb") as f:
            buf, pos, eof = "", 0, False

            def more():
                nonlocal buf, eof
                b = f.read(KEY_PREFIX_CHUNK)
                if not b:
                    eof = True
                buf += u8.decode(b, final=not b)

            def skip_ws():
                nonlocal pos
                while True:
                    while pos < len(buf) and buf[pos] in " \t\r\n":
                        pos += 1
                    if pos < len(buf) or eof:
                        return
                    more()
            more()
            if buf.startswith("\ufeff"):
                pos = 1
            skip_ws()
            if pos >= len(buf) or buf[pos] != "[":
                if probe_more:                      # [s109n A4-4b] never read a non-list whole
                    raise ValueError("not a top-level JSON list of records")
                return [{"date": r.get("date"), "session": r.get("session")}
                        if keys_only and isinstance(r, Mapping) else r for r in _load_rows(path)[:n]]
            pos += 1
            while len(out) < n:
                skip_ws()
                if pos < len(buf) and buf[pos] == "]":
                    break
                if out:
                    if pos >= len(buf) or buf[pos] != ",":
                        raise ValueError(f"expected ',' after record {len(out) - 1}")
                    pos += 1
                    skip_ws()
                while True:
                    try:
                        obj, end = dec.raw_decode(buf, pos)
                        if end >= len(buf) and not eof:
                            raise ValueError("record may continue past the buffer")
                        break
                    except ValueError:
                        if eof:
                            raise
                        more()
                out.append({"date": obj.get("date"), "session": obj.get("session")}
                           if keys_only and isinstance(obj, Mapping) else obj)
                pos = end
                if pos > KEY_PREFIX_CHUNK:          # drop decoded text (keys already kept)
                    buf, pos = buf[pos:], 0
            if probe_more:
                # [s109n A4-4b] is there a record n? Only the next non-space character is looked
                # at: ']' ends the list, ',' (or, for n == 0, any value) means more
                skip_ws()
                if pos >= len(buf):
                    raise ValueError("the list is not closed")
                if buf[pos] == "]":
                    more = False
                elif out:
                    if buf[pos] != ",":
                        raise ValueError(f"expected ',' or ']' after record {len(out) - 1}")
                    more = True
                else:
                    more = True
    except (OSError, ValueError, UnicodeDecodeError) as e:
        raise ReservationError("KEY_MAP_UNVERIFIED", f"dataset {path} unreadable: {e}") from None
    return (out, more) if probe_more else out


def _reserved_file(res: Mapping[str, Any]) -> Optional[Path]:
    """The reserved dataset file named by reservation.dataset_path (relative = from the repo
    root), only when it exists and its sha256 is the reserved one; else None."""
    dp = res["reservation"].get("dataset_path")
    if not dp:
        return None
    q = Path(dp) if os.path.isabs(dp) else REPO_ROOT / dp
    try:
        if q.is_file() and _sha256_file(q) == res["reservation"]["dataset_sha256"]:
            return q
    except OSError:
        return None
    return None


def _prefix_binding(rows: Sequence[Any], res: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """[s99f F1/L-8, port §6 P-B] A file SHORTER than the reserved one whose (date, session)
    keys are exactly the first n reserved keys keeps the reserved positions (offset_valid),
    so its ranges are still checked against every slice. Verified against the config's
    reservation.verified_prefixes.key_maps[n] (only when that entry is for the reserved
    dataset_sha256), else against the reserved file itself (sha-verified).
    Only key material (dates, sessions) is read. None when it does not verify."""
    n, R = len(rows), res["reservation"]["record_count"]
    if not 1 <= n < R:
        return None
    try:
        km = date_session_map_sha256(rows)
    except ReservationError:
        return None
    want = res["reservation"]["prefix_key_maps"].get(n)
    how = None
    if want is not None:
        how = "config_prefix_key_map" if km == want else None
        if how is None:
            return None
    else:
        q = _reserved_file(res)
        if q is None:
            return None
        try:
            # [s109e A3-4, owner R12] only the first n reserved records are parsed (their keys
            # kept): a gate try's builder binds a dataset prefix that stops at the origin, and the
            # reserved records at or after it are never parsed in that process
            if date_session_map_sha256(_load_key_prefix(q, n)) != km:
                return None
        except ReservationError:
            return None
        how = "reserved_file_keys"
    return {"match": "key_prefix_short", "offset_valid": True, "record_count": n,
            "prefix_of_reserved": True, "verified_by": how}


def _bind(path: Path, res: Mapping[str, Any], purpose: str) -> Dict[str, Any]:
    want = res["reservation"]
    sha = _sha256_file(path)
    base = {"dataset_path": str(path), "dataset_sha256": sha, "purpose": purpose,
            "reserved_dataset_sha256": want["dataset_sha256"],
            "config_sha256": res["config_sha256"]}
    if sha == want["dataset_sha256"]:
        return dict(base, match="sha", offset_valid=True, record_count=want["record_count"])
    mode = res["settings"]["reservation_dataset_match"]
    rows = _load_rows(path)
    R = want["record_count"]
    if mode == "sha_or_key_prefix" and len(rows) >= R:
        if date_session_map_sha256(rows[:R]) == want["date_session_map_sha256"]:
            return dict(base, match="key_prefix", offset_valid=True, record_count=len(rows),
                        appended_rows=len(rows) - R)
    if mode == "sha_or_key_prefix":
        pb = _prefix_binding(rows, res)
        if pb is not None:
            return dict(base, **pb)
    # Not the reserved dataset and not a verified copy, append or prefix.
    if res["settings"]["reservation_foreign_dataset"] == "admit_disjoint_dates":
        prot = protected_slices(res)
        if prot and all(s["dates"] for s in prot):
            hits = []
            spans = [(iso_date(s["dates"][0]), iso_date(s["dates"][1]), s["name"]) for s in prot]
            for i, r in enumerate(rows):
                if not isinstance(r, Mapping) or "date" not in r:
                    raise ReservationError("KEY_MAP_UNVERIFIED", f"{path}: record {i} has no date")
                d = iso_date(r["date"])          # [s99f F-5] dates compared as dates, never strings
                if d is None:
                    raise ReservationError(
                        "KEY_MAP_UNVERIFIED",
                        f"{path}: record {i} date is not ISO YYYY-MM-DD; its date cannot be "
                        f"compared with the protected slices' spans (refused, not guessed)")
                for d0, d1, nm in spans:
                    if d0 <= d <= d1:
                        hits.append((i, nm))
                        break
                if hits:
                    break
            if not hits:
                return dict(base, match="foreign_disjoint_dates", offset_valid=False,
                            record_count=len(rows))
            raise ReservationError(
                "DATASET_MISMATCH",
                f"dataset {path} (sha256 {sha}) is not the reserved dataset "
                f"({want['dataset_sha256']}) nor a verified copy/append/prefix, and record "
                f"{hits[0][0]} has a date inside slice {hits[0][1]}'s span; positions are not "
                f"carried across an unverified lineage change")
    raise ReservationError(
        "DATASET_MISMATCH",
        f"dataset {path} (sha256 {sha}, {len(rows)} records) is not the reserved dataset "
        f"({want['dataset_sha256']}, {R} records) and its (date, session) key map does not "
        f"verify as a copy, append or prefix of it (mode {mode}); index bounds made for one "
        f"dataset are not valid for another (plan v3 B.2b)")


def check_dataset(dataset_path: Path, *, purpose: str, config_path=None) -> Dict[str, Any]:
    """Bind a dataset to the reservation. sha match; else (sha_or_key_prefix) the first
    record_count (date, session) keys must hash to date_session_map_sha256 (copy/append), or a
    shorter file's keys must be the first n reserved keys (prefix). Returns the binding:
    {match: sha | key_prefix | key_prefix_short | foreign_disjoint_dates, offset_valid, ...}."""
    _check_purpose(purpose)
    res = load_reservation(config_path)
    p = Path(dataset_path)
    if not p.is_file():
        raise ReservationError("DATASET_MISMATCH", f"dataset {p} is not a file")
    st = p.stat()
    key = (str(p.resolve()), f"{st.st_size}:{st.st_mtime_ns}", res["config_sha256"])
    hit = _BINDING_CACHE.get(key)
    if hit is not None and hit["dataset_sha256"] == _sha256_file(p):
        return dict(hit, purpose=purpose)
    b = _bind(p, res, purpose)
    _BINDING_CACHE[key] = b
    return dict(b)


def _check_purpose(purpose: str) -> None:
    if purpose not in PURPOSES:
        raise ReservationError("PURPOSE_UNKNOWN", f"purpose {purpose!r} not in {PURPOSES}")


# --------------------------------------------------------------------------- gate try
def _gate_io():
    try:
        import importlib
        import sys
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        return importlib.import_module("agents.walk_forward_gate_io")
    except Exception as e:                               # noqa: BLE001 -- cannot verify: refuse
        raise ReservationError("GATE_TRY_UNVERIFIED",
                               f"agents/walk_forward_gate_io is not importable, so no gate try "
                               f"can be verified: {type(e).__name__}: {e}") from None


def _verify_gate_try(gate_try: Any, res: Mapping[str, Any]) -> Dict[str, Any]:
    """[s99f R-1/R-3/R-4/R-5, lead D-GATETRY/D-STATE] A gate try is verified only when:
      * the config names one absolute state_root, resolved by
        agents/walk_forward_gate_io.gate_paths_if_set (the one resolver; None = STATE_ROOT_UNSET;
        no path arithmetic here);
      * the slice is a configured slice, and <paths.tries>/<slice>/<i>/declaration.json has the
        named sha256 and names that slice, try and a span inside the slice;
      * io.journal_read (chain verified) holds exactly one TRY_DECLARED for (slice, i) with that
        declaration_sha256 and no TRY_ENDED for (slice, i) after it."""
    if not isinstance(gate_try, Mapping):
        raise ReservationError("GATE_TRY_UNVERIFIED", f"gate_try must be an object, got {gate_try!r}")
    sl, ti, ds = gate_try.get("slice"), gate_try.get("try_index"), gate_try.get("declaration_sha256")
    if not isinstance(sl, str) or not _is_int(ti) or ti < 1 or not _is_hex64(ds):
        raise ReservationError("GATE_TRY_UNVERIFIED",
                               f"gate_try needs slice (str), try_index (int >= 1), "
                               f"declaration_sha256 (hex64): {dict(gate_try)!r}")
    by_name = {s["name"]: s for s in res["slices"]}
    if sl not in by_name:
        raise ReservationError("GATE_TRY_UNVERIFIED", f"gate_try slice {sl!r} is not a configured slice")
    io = _gate_io()
    resolve = getattr(io, "gate_paths_if_set", None)
    if not callable(resolve):
        raise ReservationError("GATE_TRY_UNVERIFIED",
                               "agents/walk_forward_gate_io has no gate_paths_if_set, so the gate "
                               "state root cannot be resolved; no gate try can be verified")
    try:
        paths = resolve(dict(res["gate_paths_cfg"]), REPO_ROOT)
    except Exception as e:                               # noqa: BLE001
        code = getattr(e, "code", type(e).__name__)
        raise ReservationError("GATE_TRY_UNVERIFIED", f"{code}: gate state root refused: {e}") from None
    if paths is None:
        raise ReservationError("GATE_TRY_UNVERIFIED",
                               f"{STATE_ROOT_UNSET}: {res['config_path']} gives no absolute "
                               f"state_root; a gate try is verified only against the one gate "
                               f"state folder the config names")
    decl = Path(paths.tries) / sl / str(ti) / "declaration.json"
    if not decl.is_file():
        raise ReservationError("GATE_TRY_UNVERIFIED", f"no declaration file {decl}")
    raw = decl.read_bytes()
    got = _sha256_bytes(raw)
    if got != ds:
        raise ReservationError("GATE_TRY_UNVERIFIED",
                               f"declaration {decl} sha256 {got} != gate_try {ds}")
    try:
        recs = io.journal_read(paths)
    except Exception as e:                               # noqa: BLE001
        raise ReservationError("GATE_TRY_UNVERIFIED",
                               f"gate journal {paths.journal} does not verify: "
                               f"{getattr(e, 'code', type(e).__name__)}: {e}") from None
    pos = [i for i, r in enumerate(recs) if r.get("type") == "TRY_DECLARED"
           and r.get("slice") == sl and r.get("try_index") == ti]
    if len(pos) != 1 or recs[pos[0]].get("declaration_sha256") != ds:
        raise ReservationError("GATE_TRY_UNVERIFIED",
                               f"gate journal {paths.journal} has no single TRY_DECLARED for "
                               f"{sl}/{ti} with declaration_sha256 {ds}: no such try was declared")
    # [s101x X1-2] the per-try child token: TRY_DECLARED records child_token_sha256 (the gate
    # always does), and the gate_try must carry the token whose sha256 it is. Only the gate's own
    # child is given the token. [s104a owner F6] a try whose TRY_DECLARED records no token hash
    # (declared before the per-try secret existed) is refused here too, as the builder and the
    # wf hook refuse it: no path admits it.
    tok, tok_sha = gate_try.get("child_token"), recs[pos[0]].get("child_token_sha256")
    if not (_is_hex64(tok) and _is_hex64(tok_sha) and _sha256_bytes(tok.encode("ascii")) == tok_sha):
        raise ReservationError("GATE_TRY_UNVERIFIED",
                               f"gate try {sl}/{ti}: the per-try child token is missing or does not "
                               f"match TRY_DECLARED child_token_sha256; only the gate's own child "
                               f"carries it")
    if any(r.get("type") == "TRY_ENDED" and r.get("slice") == sl and r.get("try_index") == ti
           for r in recs[pos[0] + 1:]):
        raise ReservationError("GATE_TRY_UNVERIFIED",
                               f"gate try {sl}/{ti} has ended (TRY_ENDED in the journal); its "
                               f"declaration admits nothing any more")
    try:
        body = json.loads(raw)
    except ValueError:
        raise ReservationError("GATE_TRY_UNVERIFIED", f"declaration {decl} is not JSON") from None
    span = body.get("span") if isinstance(body, Mapping) else None
    s = by_name[sl]
    if (not isinstance(body, Mapping) or body.get("slice") != sl or body.get("try_index") != ti
            or not isinstance(span, (list, tuple)) or len(span) != 2
            or not all(_is_int(x) for x in span)
            or not s["start"] <= span[0] < span[1] <= s["end"]):
        raise ReservationError("GATE_TRY_UNVERIFIED",
                               f"declaration {decl} does not name slice {sl}, try {ti} and a span "
                               f"inside [{s['start']}, {s['end']})")
    jspan = recs[pos[0]].get("span")
    if jspan is not None and list(jspan) != list(span):
        raise ReservationError("GATE_TRY_UNVERIFIED",
                               f"gate journal TRY_DECLARED span {jspan} != declaration span {span}")
    # [s104a owner R12] the try's declared origin starts (declaration.geometry.cuts without the
    # span end); None when the declaration names no valid cuts inside its span
    geo = body.get("geometry") if isinstance(body.get("geometry"), Mapping) else {}
    cuts = geo.get("cuts")
    starts = None
    if (isinstance(cuts, (list, tuple)) and len(cuts) >= 2 and all(_is_int(c) for c in cuts)
            and list(cuts) == sorted(set(cuts)) and cuts[0] == span[0] and cuts[-1] == span[1]):
        starts = [int(c) for c in cuts[:-1]]
    return {"slice": sl, "try_index": ti, "declaration_sha256": ds, "declaration_path": str(decl),
            "span": [int(span[0]), int(span[1])], "journal": str(paths.journal),
            "origin_starts": starts}


def declared_dataset_sha256(gate_try: Any, config_path: Optional[Path] = None) -> Optional[str]:
    """[s109n A4-4c] The dataset sha256 the verified gate try's declaration names
    (declaration.json "dataset"."sha256": the gate bound that file by sha256 when it declared the
    try), or None when the declaration names none. The try is verified first (_verify_gate_try:
    declaration sha256, single TRY_DECLARED, child token, not ended); the declaration is read
    again and must still hash to the gate_try's declaration_sha256."""
    v = _verify_gate_try(gate_try, load_reservation(config_path))
    raw = Path(v["declaration_path"]).read_bytes()
    if _sha256_bytes(raw) != v["declaration_sha256"]:
        raise ReservationError("GATE_TRY_UNVERIFIED", f"declaration {v['declaration_path']} changed")
    body = json.loads(raw)
    ds = body.get("dataset") if isinstance(body, Mapping) else None
    sha = ds.get("sha256") if isinstance(ds, Mapping) else None
    return sha if _is_hex64(sha) else None


# --------------------------------------------------------------------------- ranges
def check_range(start: int, end: int, *, purpose: str, dataset_path: Optional[Path] = None,
                dataset_sha256: Optional[str] = None, gate_try: Optional[dict] = None,
                config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Half-open [start, end) in the combined index of the named dataset. Refuses overlap
    with any protected slice; the active slice is admitted only to a verified gate try that
    names it, for a purpose in reservation.gate_try_purposes, inside the declared try span.
    dataset_path and dataset_sha256 are optional (brief §2.3). [s99f F5 group 1] With neither,
    the range is checked against the reserved geometry only (the slices' index spans, read as
    positions of the reserved dataset) and the returned record says so. Returns the record of
    what was checked; every refusal raises ReservationError."""
    _check_purpose(purpose)
    if not _is_int(start) or not _is_int(end) or start < 0 or end < start:
        raise ReservationError("RESERVATION_INVALID", f"range [{start!r}, {end!r}) is not half-open")
    res = load_reservation(config_path)
    out: Dict[str, Any] = {"range": [start, end], "purpose": purpose, "binding": None,
                           "gate_try": None, "config_sha256": res["config_sha256"]}
    if dataset_path is not None:
        b = check_dataset(Path(dataset_path), purpose=purpose, config_path=config_path)
        if dataset_sha256 is not None and dataset_sha256 != b["dataset_sha256"]:
            raise ReservationError("DATASET_MISMATCH",
                                   f"dataset_sha256 {dataset_sha256} != file {b['dataset_sha256']}")
        out["binding"] = b
        if b["offset_valid"] is not True and (purpose == "gate_try" or gate_try is not None):
            # [s101x X1-1] a gate try reads positions of a slice; a foreign dataset has none of
            # them. The disjoint-dates admission is for ordinary (non-gate) use only.
            raise ReservationError(
                "DATASET_MISMATCH",
                f"dataset {dataset_path} binds as {b['match']} (offset_valid False): not the "
                f"reserved dataset, so no gate try ({purpose}) reads it")
        if not b["offset_valid"]:
            # foreign dataset admitted by the disjoint-dates setting: no record of it lies in a
            # protected slice's dates, and its positions are not reserved positions
            out["checked_against"] = ("none: foreign dataset admitted by reservation_foreign_dataset "
                                      "admit_disjoint_dates (no date inside a protected slice)")
            return out
        out["checked_against"] = "reserved_slices"
    elif dataset_sha256 is not None:
        if dataset_sha256 != res["reservation"]["dataset_sha256"]:
            raise ReservationError("DATASET_MISMATCH",
                                   f"dataset sha256 {dataset_sha256} is not the reserved "
                                   f"{res['reservation']['dataset_sha256']} and no file was given "
                                   f"to verify its key map")
        out["checked_against"] = "reserved_slices"
    else:
        out["checked_against"] = ("reserved_geometry_only: no dataset named, the range is read as "
                                  "positions of the reserved dataset and checked against the slices' "
                                  "index spans; no dataset binding was verified")
    if start == end:
        return out
    if purpose == "gate_try" and gate_try is None:
        raise ReservationError("GATE_TRY_UNVERIFIED", "purpose gate_try without a gate_try")
    verified = None
    for s in protected_slices(res):
        if not (start < s["end"] and s["start"] < end):
            continue
        if s["state"] == STATE_ACTIVE:
            if gate_try is None:
                raise ReservationError(
                    "ACTIVE_SLICE_OUTSIDE_TRY",
                    f"[{start}, {end}) ({purpose}) overlaps active slice {s['name']} "
                    f"[{s['start']}, {s['end']}); only the gate's own try reads it")
            allowed = res["settings"]["gate_try_purposes"]
            if purpose not in allowed:
                raise ReservationError(
                    "ACTIVE_SLICE_OUTSIDE_TRY",
                    f"[{start}, {end}) ({purpose}) overlaps active slice {s['name']}; a gate try "
                    f"admits only reservation.gate_try_purposes {allowed} to it (s99f R-2)")
            verified = verified or _verify_gate_try(gate_try, res)
            if verified["slice"] != s["name"]:
                raise ReservationError(
                    "ACTIVE_SLICE_OUTSIDE_TRY",
                    f"[{start}, {end}) overlaps active slice {s['name']} but the gate try names "
                    f"slice {verified['slice']}")
            o0, o1 = max(start, s["start"]), min(end, s["end"])
            if not (verified["span"][0] <= o0 and o1 <= verified["span"][1]):
                raise ReservationError(
                    "ACTIVE_SLICE_OUTSIDE_TRY",
                    f"[{start}, {end}) reads [{o0}, {o1}) of active slice {s['name']}, outside "
                    f"the declared try span {verified['span']} (s99f R-2)")
            if purpose == "step3_label_block":
                # [s104a owner R12] a Step 3 label block read in a gate try ends exactly at one of
                # the try's declared origin starts: it holds the draws before that origin and no
                # draw at or after it (labels [T_i, b_i), e2e_walk_forward.py label_window)
                starts = verified.get("origin_starts")
                if not starts or end not in starts:
                    raise ReservationError(
                        "LABEL_BLOCK_PAST_ORIGIN",
                        f"[{start}, {end}) (step3_label_block) reads active slice {s['name']} in "
                        f"gate try {verified['slice']}/{verified['try_index']} but does not end at "
                        f"a declared origin start {starts}: a label block never reads a draw at "
                        f"or after its origin")
            continue
        raise ReservationError(
            "RESERVATION_OVERLAP",
            f"[{start}, {end}) ({purpose}) overlaps slice {s['name']} [{s['start']}, {s['end']}) "
            f"state {s['state']}; it is admitted to nothing until the owner opens it")
    out["gate_try"] = verified
    return out


# --------------------------------------------------------------------------- selfplay
# Coordinator scripts and what their --key value arguments do to the draws read.
#   window_free: keys verified not to choose which draw rows are read.
#   window_mapping: None = no verified mapping from the script's window to combined
#     indices; "step1_anchor" = window_anchor/window_size/sessions over a dataset, the
#     miner rule (miner/range_miner_worker.py load_residue_window).
#   default_window: True when the script reads a draw window even with no key given.
SIEVE_KEY_MAP: Dict[str, Dict[str, Any]] = {
    # coordinator.py argparse :2687-2773 (read 2026-12-01). --window-size (default 512),
    # --offset, --session-filter, target_file: the mapping from these to combined indices
    # is not verified, so the window keys are unmapped.
    "coordinator.py": {
        "window_free": ["seeds", "seed-start", "samples", "lmax", "grid-size", "analysis-type",
                        "seed-cap-nvidia", "seed-cap-amd", "seed-cap-default", "max-concurrent",
                        "max-per-node", "max-local-concurrent", "job-timeout", "method",
                        "prng-type", "k-sigma", "skip", "skip-min", "skip-max", "threshold",
                        "hybrid", "phase1-threshold", "phase2-threshold", "opt-iterations",
                        "opt-seed-count", "test-only", "config"],
        "window_keys": ["window-size", "offset", "session-filter", "target_file", "target-file",
                        "draw-match", "jobs-file", "output"],
        "window_mapping": None,
        "default_window": True,
    },
}


def _filtered_combined(rows: Sequence[Mapping[str, Any]], sessions: Sequence[str]) -> List[int]:
    return [i for i, r in enumerate(rows) if r.get("session") in list(sessions)]


def check_sieve_params(sieve_params: Mapping[str, Any], *, coordinator_script: str,
                       dataset_path: Optional[Path] = None, config_path: Optional[Path] = None,
                       key_map: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """The selfplay orchestrator's outer episode passes sieve_params as --key value to a
    coordinator (selfplay_orchestrator.py _run_outer_episode). Each key must be verified:
    window-free, or a window key with a verified mapping to combined indices, which is then
    checked with check_range(purpose="selfplay_sieve_params"). Anything else refuses."""
    load_reservation(config_path)                    # missing file refuses first
    km = dict(SIEVE_KEY_MAP if key_map is None else key_map)
    name = Path(str(coordinator_script)).name
    spec = km.get(name)
    if spec is None:
        raise ReservationError("KEY_MAP_UNVERIFIED",
                               f"coordinator {name!r} has no verified key map; its draw window "
                               f"cannot be checked against the reservation")
    params = {str(k).lstrip("-").replace("_", "-"): v for k, v in dict(sieve_params or {}).items()}
    unknown = sorted(k for k in params if k not in spec.get("window_free", [])
                     and k not in spec.get("window_keys", []))
    if unknown:
        raise ReservationError("KEY_MAP_UNVERIFIED",
                               f"sieve_params keys {unknown} are not in {name}'s verified key map")
    win = {k: params[k] for k in params if k in spec.get("window_keys", [])}
    mapping = spec.get("window_mapping")
    if mapping is None:
        if win or spec.get("default_window"):
            raise ReservationError(
                "KEY_MAP_UNVERIFIED",
                f"{name} reads a draw window ({'keys ' + str(sorted(win)) if win else 'its default'}) "
                f"whose mapping to combined indices is not verified; refused rather than passed")
        return {"coordinator": name, "window": None}
    if mapping != "step1_anchor":
        raise ReservationError("KEY_MAP_UNVERIFIED", f"{name}: unknown mapping kind {mapping!r}")
    need = ("window-anchor", "window-size", "sessions", "dataset")
    miss = [k for k in need if k not in params]
    if miss:
        raise ReservationError("KEY_MAP_UNVERIFIED",
                               f"{name}: step1_anchor mapping needs {list(need)}, missing {miss}")
    ds = Path(str(params["dataset"])) if dataset_path is None else Path(dataset_path)
    sess = params["sessions"]
    sess = [sess] if isinstance(sess, str) else list(sess)
    a, w = int(params["window-anchor"]), int(params["window-size"])
    rows = _load_rows(ds)
    f = _filtered_combined(rows, sess)
    if a < 0 or w < 1 or a + w > len(f):
        raise ReservationError("KEY_MAP_UNVERIFIED",
                               f"{name}: window [{a}, {a + w}) outside the {len(f)} filtered rows")
    s0, s1 = f[a], f[a + w - 1] + 1
    try:
        check_range(s0, s1, purpose="selfplay_sieve_params", dataset_path=ds,
                    config_path=config_path)
    except ReservationError as e:
        if e.code in ("RESERVATION_OVERLAP", "ACTIVE_SLICE_OUTSIDE_TRY"):
            raise ReservationError("SIEVE_PARAMS_OVERLAP", f"{name} window -> {e}") from None
        raise
    return {"coordinator": name, "window": [s0, s1]}


def check_read_span(span: Sequence[int], *, purpose: str, dataset_path: Path,
                    config_path: Optional[Path] = None) -> Dict[str, Any]:
    """A generation's read span [start, horizon_exclusive) (utils.search_horizon) against the
    reservation; used for inputs whose draws were read by an earlier search."""
    return check_range(int(span[0]), int(span[1]), purpose=purpose, dataset_path=dataset_path,
                config_path=config_path)
