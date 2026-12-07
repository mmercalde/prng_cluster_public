"""
utils/search_horizon.py -- item 7 Lane 1, unit U4: the search-input horizon of a survivor
generation (plan v3 §B.2c; build brief §2.3, §4.1 `horizon_source`; Beta R2 Q3).

horizon_exclusive = 1 + the largest combined index that ANY Step 1 trial of the producing
search could read, maximum over the generation's parent chain
(utils/run_finalizer.py parent_generation_id; provenance.json of each generation).

Sources (setting `horizon_source`; the caller passes the configured value):
  search_record  the search record (utils/step1_search_ledger.py tables in the run's
                 prng_analysis.db, owner-accepted PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1)
                 and, for a bounded search, every trial of the Optuna study its chunk names.
                 A pinned search has exactly one window.
  search_bounds  (committed config value) the declared search space: the pinned window, or the worst case
                 of the declared bounds over every session option (and the whole derived
                 anchor domain when that arm was on). With no record, the caller's
                 `search_bounds` (the bounds in force; AUD2 row 3a method).
  trial_table    step1_trial_history rows for the generation's run_id. Telemetry: INSERT OR
                 IGNORE (database_system.py:493), skipped when n_parallel > 1
                 (window_optimizer_bayesian.py:316). Always computed as a cross-check.

Mapping rule (the miner's, miner/range_miner_worker.py load_residue_window): the session
filter keeps records whose `session` is in the trial's session list, in stored order; the
window is filtered[anchor : anchor + window_size]; its combined indices are the positions
of those records in the unfiltered list. horizon = combined index of the last record + 1.

Only `date` and `session` of each dataset record are read. No draw value.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

HORIZON_SOURCES = ("search_record", "search_bounds", "trial_table")
# [s99f R-8] no code default: the source is configs/walk_forward_gate.json horizon_source.
MAPPING_RULE = ("v1: filtered = [i for i, r in enumerate(dataset) if r.session in sessions]; "
                "window = filtered[anchor : anchor + window_size]; horizon_exclusive = "
                "filtered[anchor + window_size - 1] + 1 (combined index, half-open); bounds: "
                "max over session options of the last reachable filtered row "
                "(miner/range_miner_worker.py load_residue_window); max over the parent chain")
DEFAULT_SESSION_OPTIONS = [["midday", "evening"], ["midday"], ["evening"]]


class HorizonError(Exception):
    """codes: HORIZON_UNKNOWN, HORIZON_AFTER_SLICE, HORIZON_INSIDE_SLICE, PARENT_CHAIN_BROKEN,
    [s99f] HORIZON_SOURCE_MISMATCH (R-8: a caller's source differs from the gate config's),
    HORIZON_CROSS_CHECK_DISAGREES (R-9: the trial table shows a read the authority misses)"""

    def __init__(self, code: str, detail: str):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _ro(db: Path) -> sqlite3.Connection:
    # immutable=1: plain mode=ro writes -wal/-shm sidecars next to a live ledger.
    c = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    c.row_factory = sqlite3.Row
    return c


def _tables(c: sqlite3.Connection) -> set:
    return {r[0] for r in c.execute("select name from sqlite_master where type='table'")}


# --------------------------------------------------------------------------- dataset
class _Keys:
    def __init__(self, dataset_path: Path):
        try:
            raw = Path(dataset_path).read_bytes()
        except OSError as e:
            raise HorizonError("HORIZON_UNKNOWN", f"dataset {dataset_path} unreadable: {e}") from None
        self.sha256 = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw)
        if isinstance(data, Mapping) and isinstance(data.get("draws"), list):
            data = data["draws"]
        if not isinstance(data, list):
            raise HorizonError("HORIZON_UNKNOWN", f"dataset {dataset_path} is not a record list")
        self.sessions = [r.get("session") if isinstance(r, Mapping) else None for r in data]
        self.n = len(self.sessions)
        self._f: Dict[Tuple[str, ...], List[int]] = {}

    def filtered(self, sessions: Sequence[str]) -> List[int]:
        k = tuple(sorted(str(s) for s in sessions))
        if k not in self._f:
            self._f[k] = [i for i, s in enumerate(self.sessions) if s in k]
        return self._f[k]

    def window(self, anchor: int, size: int, sessions: Sequence[str]) -> Tuple[int, int]:
        f = self.filtered(sessions)
        if anchor < 0 or size < 1 or anchor + size > len(f):
            raise HorizonError("HORIZON_UNKNOWN",
                               f"window anchor {anchor} size {size} sessions {list(sessions)} lies "
                               f"outside the {len(f)} filtered records")
        return f[anchor], f[anchor + size - 1] + 1

    def bounds_span(self, *, amin: int, amax: Optional[int], wmin: int, wmax: int,
                    session_options: Sequence[Sequence[str]], derived: bool = False,
                    guard_split: Optional[int] = None, max_cap: Optional[int] = None
                    ) -> Tuple[int, int]:
        lo, hi = None, None
        for opt in session_options:
            f = self.filtered(opt)
            if not f:
                continue
            if derived:
                end = len(f) if guard_split is None else sum(1 for i in f if i < guard_split)
                last = end - 1
                if max_cap is not None:
                    last = min(last, int(max_cap) + int(wmax) - 1)
            else:
                last = min(int(amax) + int(wmax) - 1, len(f) - 1)
            if last < 0 or amin >= len(f):
                continue
            s, h = f[min(int(amin), len(f) - 1)], f[last] + 1
            lo = s if lo is None else min(lo, s)
            hi = h if hi is None else max(hi, h)
        if hi is None:
            raise HorizonError("HORIZON_UNKNOWN", "no session option reaches a record")
        return lo, hi


# --------------------------------------------------------------------------- chain
def _read_prov(gdir: Path) -> Dict[str, Any]:
    p = gdir / "provenance.json"
    if not p.is_file():
        raise HorizonError("PARENT_CHAIN_BROKEN", f"{gdir} has no provenance.json")
    try:
        return json.loads(p.read_bytes())
    except ValueError as e:
        raise HorizonError("PARENT_CHAIN_BROKEN", f"{p}: {e}") from None


def generation_chain(generation_dir: Path) -> List[Tuple[Path, Dict[str, Any]]]:
    """[(dir, provenance)] from the generation to its root, following parent_generation_id
    among sibling generation folders."""
    gdir = Path(generation_dir)
    out = [(gdir, _read_prov(gdir))]
    _root_ref_complete(out[0][1])
    seen = {out[0][1].get("generation_id")}
    # [s99f R-10] every sibling read once; a generation_id carried by two folders is ambiguous
    # (a sibling could cut an ancestor out of the chain) and refuses
    by_id: Dict[Any, List[Tuple[Path, Dict[str, Any]]]] = {}
    for sib in sorted(gdir.parent.iterdir()):
        if sib.is_dir() and (sib / "provenance.json").is_file():
            pv = _read_prov(sib)
            by_id.setdefault(pv.get("generation_id"), []).append((sib, pv))
    own = by_id.get(out[0][1].get("generation_id"), [])
    if len(own) > 1:
        raise HorizonError("PARENT_CHAIN_BROKEN",
                           f"generation_id {out[0][1].get('generation_id')} is carried by "
                           f"{len(own)} folders under {gdir.parent}: {[str(x[0].name) for x in own]}")
    while out[-1][1].get("parent_generation_id"):
        pid = out[-1][1]["parent_generation_id"]
        cands = by_id.get(pid, [])
        if len(cands) > 1:
            raise HorizonError("PARENT_CHAIN_BROKEN",
                               f"parent generation_id {pid} is carried by {len(cands)} folders "
                               f"under {gdir.parent}: {[str(x[0].name) for x in cands]}")
        found = cands[0] if cands else None
        if found is None:
            raise HorizonError("PARENT_CHAIN_BROKEN",
                               f"parent generation {pid} of {out[-1][1].get('generation_id')} "
                               f"not found under {gdir.parent}")
        if pid in seen:
            raise HorizonError("PARENT_CHAIN_BROKEN", f"parent chain loops at {pid}")
        pa = out[-1][1].get("parent_artifact_sha256")
        if pa is not None and found[1].get("artifact_sha256") != pa:     # [s101x X1-6]
            raise HorizonError("PARENT_CHAIN_BROKEN",
                               f"parent {pid}: artifact_sha256 {found[1].get('artifact_sha256')} != "
                               f"the child's parent_artifact_sha256 {pa}")
        _root_ref_complete(found[1])
        seen.add(pid)
        out.append(found)
    return out


PARENT_REF_FIELDS = ("parent_generation_id", "parent_artifact_sha256", "parent_sidecar_sha256")


def _root_ref_complete(prov: Mapping[str, Any]) -> None:
    """[s101x X1-6] utils/run_finalizer.py _validate_chain: a clean-start root has ALL parent_*
    fields null. A provenance with no parent_generation_id but another parent_* field set is a
    partial reference (its parent is unknown), not a root: refused."""
    if not prov.get("parent_generation_id") and any(prov.get(k) is not None for k in PARENT_REF_FIELDS):
        raise HorizonError("PARENT_CHAIN_BROKEN",
                           f"generation {prov.get('generation_id')}: partially null parent reference "
                           f"{ {k: prov.get(k) for k in PARENT_REF_FIELDS} }; a root has all null")


def _run_dir(gdir: Path) -> Path:
    # <run>/.s172_accumulator/generations/<generation>
    return Path(gdir).resolve().parent.parent.parent


# --------------------------------------------------------------------------- sources
def _search_record(db: Path, gid: str) -> Optional[Dict[str, Any]]:
    c = _ro(db)
    try:
        t = _tables(c)
        if "step1_search" not in t:
            return None
        sid, chunk = None, None
        for tab in ("step1_chunk_link", "step1_link_pending"):
            if tab in t:
                r = c.execute(f"select search_id, chunk_id from {tab} where generation_id=?",
                              (gid,)).fetchone()
                if r:
                    sid, chunk = r["search_id"], r["chunk_id"]
                    break
        if sid is None:
            return None
        rec = c.execute("select * from step1_search where search_id=?", (sid,)).fetchone()
        if rec is None:
            return None
        study = None
        if "step1_chunk_open" in t:
            r = c.execute("select study_name from step1_chunk_open where chunk_id=?",
                          (chunk,)).fetchone()
            study = r["study_name"] if r else None
        return {"search_id": sid, "chunk_id": chunk, "study_name": study or rec["study_name"],
                "search_space": json.loads(rec["search_space_json"]),
                "session_options": json.loads(rec["session_options_json"]),
                "dataset_sha256": rec["dataset_sha256"]}
    finally:
        c.close()


def _space_span(keys: _Keys, rec: Mapping[str, Any], *, dataset_n: int) -> Tuple[int, int, str]:
    sp = rec["search_space"]
    opts = rec.get("session_options") or DEFAULT_SESSION_OPTIONS
    kind = sp.get("kind")
    if kind == "pinned":
        e = sp["effective"]
        s, h = keys.window(int(e["window_anchor"]), int(e["window_size"]), e["sessions"])
        return s, h, "pinned"
    if kind == "bounds":
        b = sp.get("bounds") or {}
        off, ws = b.get("offset") or {}, b.get("window_size") or {}
        if not all(isinstance(x.get(k), int) for x in (off, ws) for k in ("min", "max")):
            raise HorizonError("HORIZON_UNKNOWN", f"bounds without integer offset/window_size: {b}")
        dom = sp.get("window_anchor_domain")
        derived = dom in ("derived", "derived_holdout_guard")
        split = None
        if dom == "derived_holdout_guard":
            try:
                from window_optimizer import step1_holdout_split_point
            except Exception as e:                              # noqa: BLE001
                raise HorizonError("HORIZON_UNKNOWN",
                                   f"guarded derived domain needs Step 1's split helper: {e}") from None
            split = int(step1_holdout_split_point(dataset_n))
        cap = (sp.get("window_anchor_bounds") or {}).get("max_cap") if derived else None
        s, h = keys.bounds_span(amin=int(off["min"]), amax=int(off["max"]), wmin=int(ws["min"]),
                                wmax=int(ws["max"]), session_options=opts, derived=derived,
                                guard_split=split, max_cap=cap)
        return s, h, f"bounds{'/' + dom if dom else ''}"
    raise HorizonError("HORIZON_UNKNOWN", f"search space kind {kind!r} is not known")


def _study_span(keys: _Keys, study_db: Path, study_name: str,
                session_options: Sequence[Sequence[str]]) -> Tuple[int, int]:
    c = _ro(study_db)
    try:
        st = c.execute("select study_id from studies where study_name=?", (study_name,)).fetchone()
        if st is None:
            raise HorizonError("HORIZON_UNKNOWN", f"study {study_name} not in {study_db}")
        trials = c.execute("select trial_id, number from trials where study_id=?",
                           (st[0],)).fetchall()
        if not trials:
            raise HorizonError("HORIZON_UNKNOWN", f"study {study_name} has no trials")
        lo, hi = None, None
        for tr in trials:
            p = {r["param_name"]: r["param_value"] for r in c.execute(
                "select param_name, param_value from trial_params where trial_id=?",
                (tr["trial_id"],))}
            if not all(k in p for k in ("offset", "window_size", "session_idx")):
                raise HorizonError("HORIZON_UNKNOWN",
                                   f"trial {tr['number']} of {study_name} lacks offset/window_size/"
                                   f"session_idx; its window is unknown")
            si = int(p["session_idx"])
            if not 0 <= si < len(session_options):
                raise HorizonError("HORIZON_UNKNOWN", f"trial {tr['number']}: session_idx {si}")
            s, h = keys.window(int(p["offset"]), int(p["window_size"]), session_options[si])
            lo = s if lo is None else min(lo, s)
            hi = h if hi is None else max(hi, h)
        return lo, hi
    finally:
        c.close()


def _study_selection_end(study_db: Path, study_name: str) -> Optional[int]:
    """[s99f L-6] The largest exclusive end of any Step 1 cheap-screen selection block recorded
    on a trial of the study (user attr step1_screen.selection_block, utils/step1_screen.py
    SCREEN_TRIAL_ATTR; window_optimizer_bayesian.py). A screen trial also reads that block.
    None when no trial records one. A malformed record refuses (HORIZON_UNKNOWN)."""
    c = _ro(study_db)
    try:
        if "trial_user_attributes" not in _tables(c):
            return None
        st = c.execute("select study_id from studies where study_name=?", (study_name,)).fetchone()
        if st is None:
            return None
        rows = c.execute("select a.value_json from trial_user_attributes a join trials t on "
                         "a.trial_id = t.trial_id where t.study_id=? and a.key='step1_screen'",
                         (st[0],)).fetchall()
    finally:
        c.close()
    hi = None
    for r in rows:
        try:
            v = json.loads(r[0])
            s0, s1 = v["selection_block"]
            s0, s1 = int(s0), int(s1)
        except (ValueError, KeyError, TypeError):
            raise HorizonError("HORIZON_UNKNOWN",
                               f"study {study_name}: a step1_screen trial record has no readable "
                               f"selection_block") from None
        hi = s1 if hi is None else max(hi, s1)
    return hi


def _trial_table_span(keys: _Keys, db: Path, run_id: str,
                      session_options: Sequence[Sequence[str]]) -> Optional[Tuple[int, int]]:
    c = _ro(db)
    try:
        if "step1_trial_history" not in _tables(c):
            return None
        rows = c.execute("select offset, window_size, session from step1_trial_history "
                         "where run_id=?", (run_id,)).fetchall()
    finally:
        c.close()
    if not rows:
        return None
    lo, hi = None, None
    # [s101x X1-5] a row's session is the writer's ",".join(option) of a session option
    # (window_optimizer_integration_final.py); one that names no option (NULL, "unknown") is
    # the worst case over every option.
    named = {tuple(sorted(str(x) for x in o)): list(o) for o in session_options}
    for r in rows:
        spans = []
        if r["offset"] is not None and r["window_size"] is not None:
            k = tuple(sorted(str(r["session"]).split(","))) if r["session"] else None
            for o in ([named[k]] if k in named else session_options):
                try:
                    spans.append(keys.window(int(r["offset"]), int(r["window_size"]), o))
                except HorizonError:
                    continue
        if not spans:
            # [s101x X1-4] a row with no offset/window_size, or one no option maps, could have
            # read any record: worst case is the whole dataset. The other rows are kept.
            spans = [(0, keys.n)]
        for s, h in spans:
            lo = s if lo is None else min(lo, s)
            hi = h if hi is None else max(hi, h)
    return None if hi is None else (lo, hi)


# --------------------------------------------------------------------------- API
def horizon_exclusive(generation_dir: Path, *, source: str, dataset_path: Path,
                      search_bounds: Optional[dict] = None, trial_db: Optional[Path] = None
                      ) -> Dict[str, Any]:
    """Return {"horizon_exclusive", "source", "per_generation", "cross_check", "mapping_rule",
    "inputs_sha256", "read_span"}. Unknown -> HorizonError(HORIZON_UNKNOWN)."""
    if source not in HORIZON_SOURCES:
        raise HorizonError("HORIZON_UNKNOWN", f"horizon_source {source!r} not in {HORIZON_SOURCES}")
    chain = generation_chain(Path(generation_dir))
    keys = _Keys(Path(dataset_path))
    inputs = {"dataset": keys.sha256}
    per = []
    for gdir, prov in chain:
        gid = prov.get("generation_id")
        inputs[f"provenance:{gid}"] = _sha256_file(gdir / "provenance.json")
        db = Path(trial_db) if trial_db is not None else _run_dir(gdir) / "prng_analysis.db"
        rec = None
        if db.is_file():
            inputs[f"trial_db:{db}"] = _sha256_file(db)
            rec = _search_record(db, gid)
        if rec is not None and rec["dataset_sha256"] != keys.sha256:
            raise HorizonError("HORIZON_UNKNOWN",
                               f"generation {gid}: search {rec['search_id']} was made on dataset "
                               f"{rec['dataset_sha256']}, not {dataset_path} ({keys.sha256}); "
                               f"its combined indices cannot be mapped")
        opts = (rec or {}).get("session_options") or (search_bounds or {}).get(
            "session_options") or DEFAULT_SESSION_OPTIONS
        # cross-check, always
        tt = None
        if db.is_file() and prov.get("run_id"):
            # [s101x X1-4] no catch: a bad row is the worst case inside, never a dropped table
            tt = _trial_table_span(keys, db, prov["run_id"], opts)
        if source == "trial_table":
            if tt is None:
                raise HorizonError("HORIZON_UNKNOWN", f"generation {gid}: no trial table rows")
            span, how = tt, "trial_table"
        elif source == "search_record":
            if rec is None:
                raise HorizonError("HORIZON_UNKNOWN",
                                   f"generation {gid}: no search record links it (db {db})")
            kind = rec["search_space"].get("kind")
            if kind == "pinned":
                s, h, how = _space_span(keys, rec, dataset_n=keys.n)
                span = (s, h)
            else:
                sdb = _run_dir(gdir) / "optuna_studies" / f"{rec['study_name']}.db"
                if not rec.get("study_name") or not sdb.is_file():
                    raise HorizonError("HORIZON_UNKNOWN",
                                       f"generation {gid}: bounded search {rec['search_id']} and its "
                                       f"study {rec.get('study_name')} is not on disk ({sdb})")
                inputs[f"study:{rec['study_name']}"] = _sha256_file(sdb)
                span, how = _study_span(keys, sdb, rec["study_name"], opts), "search_record/study"
        else:                                               # search_bounds
            if rec is not None:
                s, h, how = _space_span(keys, rec, dataset_n=keys.n)
                span = (s, h)
            elif search_bounds:
                b = search_bounds
                try:
                    s, h = keys.bounds_span(
                        amin=int(b["offset"]["min"]), amax=int(b["offset"]["max"]),
                        wmin=int(b["window_size"]["min"]), wmax=int(b["window_size"]["max"]),
                        session_options=opts)
                except (KeyError, TypeError, ValueError) as e:
                    raise HorizonError("HORIZON_UNKNOWN", f"search_bounds malformed: {e}") from None
                span, how = (s, h), "caller_bounds"
            else:
                raise HorizonError("HORIZON_UNKNOWN",
                                   f"generation {gid}: no search record and no search bounds given")
        # [s99f L-6] a cheap-screen trial also read its selection block: when the search's
        # study is on disk, every recorded selection block counts as a read (any source).
        sel_end = None
        if rec is not None and rec.get("study_name"):
            sdb = _run_dir(gdir) / "optuna_studies" / f"{rec['study_name']}.db"
            if sdb.is_file():
                inputs.setdefault(f"study:{rec['study_name']}", _sha256_file(sdb))
                sel_end = _study_selection_end(sdb, rec["study_name"])
        authority = int(span[1])
        covered = authority if sel_end is None else max(authority, sel_end)
        # [s99f R-9/F-3] telemetry above the authority: the trial table shows a read past what
        # the search record or bounds (and screen selection blocks) cover. Every observed read
        # counts, so the horizon is raised to it (a consumer that uses only the number never
        # grades below a read), and the disagreement is recorded; check_against_slice refuses
        # any disagreement (HORIZON_CROSS_CHECK_DISAGREES), so no consumer has to read it.
        hx = covered if tt is None else max(covered, int(tt[1]))
        per.append({"generation_id": gid, "horizon_exclusive": hx,
                    "authority_horizon_exclusive": authority,
                    "selection_block_end": sel_end,
                    "read_start": int(span[0]) if tt is None else min(int(span[0]), int(tt[0])),
                    "source": how,
                    "search_id": (rec or {}).get("search_id"),
                    "trial_table": None if tt is None else int(tt[1]),
                    "agrees": None if tt is None else int(tt[1]) <= covered})
    h = max(p["horizon_exclusive"] for p in per)
    start = min(p["read_start"] for p in per)
    tts = [p["trial_table"] for p in per]
    tt_all = None if all(t is None for t in tts) else max(t for t in tts if t is not None)
    disagree = [p["generation_id"] for p in per if p["agrees"] is False]
    return {"horizon_exclusive": h, "source": source, "per_generation": per,
            "cross_check": {"trial_table": tt_all,
                            "agrees": (False if disagree else
                                       None if any(t is None for t in tts) else True),
                            "disagreeing_generations": disagree},
            "mapping_rule": MAPPING_RULE, "inputs_sha256": inputs,
            "read_span": [start, h]}


def require_agreement(h: Any) -> None:
    """[s99f R-9/F-3] A horizon record whose trial-table cross-check disagrees with its
    authority (the table shows a read the search record or bounds do not cover) is refused.
    Called by check_against_slice; any consumer of a horizon record may call it directly."""
    if not isinstance(h, Mapping):
        return None
    cc = h.get("cross_check") or {}
    if cc.get("agrees") is False:
        raise HorizonError("HORIZON_CROSS_CHECK_DISAGREES",
                           f"the trial table shows reads up to combined index "
                           f"{int(cc.get('trial_table')) - 1} that the {h.get('source')} authority "
                           f"does not cover (generations {cc.get('disagreeing_generations')}); the "
                           f"search record does not cover every read, so the horizon is refused")
    return None


def check_against_slice(h: Any, slice_start: int, slice_end: int) -> None:
    """Every graded t satisfies t >= max(h, slice_start): a horizon inside the slice, or a
    search that read after the slice, is refused. `h == slice_start` is allowed."""
    require_agreement(h)                  # [s99f R-9/F-3] a disagreement refuses first
    hx = h["horizon_exclusive"] if isinstance(h, Mapping) else h
    if isinstance(hx, bool) or not isinstance(hx, int):
        raise HorizonError("HORIZON_UNKNOWN", f"horizon {hx!r} is not an int")
    if hx <= slice_start:
        return None
    if hx > slice_end:
        raise HorizonError("HORIZON_AFTER_SLICE",
                           f"search read up to {hx - 1}, after slice [{slice_start}, {slice_end})")
    raise HorizonError("HORIZON_INSIDE_SLICE",
                       f"horizon_exclusive {hx} > slice start {slice_start}: the search read draws "
                       f"inside [{slice_start}, {slice_end})")
