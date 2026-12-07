"""
utils/step2_provenance.py -- item 7 Lane 1, unit U4: Step 2 config provenance
(plan v3 §B.6a, §B.9 items 2-3, §Q10; build brief §2.3, §4.1 step2_expect_npz /
step2_search_space_mismatch; Beta R2 Q10).

validate_step2_proposal() wraps utils.step2_config.load_pinned (step2_config.py:321) and then:
  * expect_npz is REQUIRED (Q10a);
  * pinned.search_space_matches_current is not True -> SEARCH_SPACE_MISMATCH (default
    `refuse`; `report` records it instead);
  * the provenance record (schema tfm.step2.provenance.v1, written by
    scripts/diagnostics/e2e_step2_local.py) binds config, pin, NPZ, study, horizon and every
    selection input;
  * objective_inputs.horizon_exclusive <= slice_start, else HORIZON_IN_SLICE;
  * a selection input derived from any protected slice range -> A_DERIVED_SELECTION_INPUT;
  * the study snapshot's sha256 equals the record, and the winner recomputed from it by the
    fixed rule (best value, ties by lowest trial number) equals the pinned params.

Histories are NOT bound here: Step 2 does not read them (scorer_trial_worker.py main, args 2
and 3 "accepted ... but ignored"). Steps 3 and 5 are bound per cycle by U3 (STAGED).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

PROVENANCE_SCHEMA = "tfm.step2.provenance.v1"
SELECTION_RULE = "best_value_ties_lowest_trial"
EXPECT_NPZ_VALUES = ("required",)
SEARCH_SPACE_MISMATCH_VALUES = ("refuse", "report")

ERROR_CODES = ("NO_PROVENANCE", "HORIZON_IN_SLICE", "A_DERIVED_SELECTION_INPUT",
               "WINNER_MISMATCH", "NPZ_MISMATCH", "SEARCH_SPACE_MISMATCH",
               "STUDY_SNAPSHOT_MISMATCH",
               # added by U4: the brief's list has no code for an invalid config/pin pair
               # (hand-edited config, G07b d) or for a selection input whose bytes changed
               "PIN_INVALID", "PROVENANCE_INPUT_MISMATCH")


class ProvenanceError(Exception):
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


def _is_hex64(x: Any) -> bool:
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


# --------------------------------------------------------------------------- winner
def recompute_winner(db_path: Path, study_name: str) -> Dict[str, Any]:
    """Best COMPLETE trial of a maximise study, ties by the lowest trial number. Read-only,
    immutable (no sidecar written)."""
    c = sqlite3.connect(f"file:{Path(db_path)}?mode=ro&immutable=1", uri=True)
    try:
        st = c.execute("select study_id from studies where study_name=?", (study_name,)).fetchone()
        if st is None:
            raise ProvenanceError("STUDY_SNAPSHOT_MISMATCH", f"study {study_name} not in {db_path}")
        sid = st[0]
        dirs = [r[0] for r in c.execute(
            "select direction from study_directions where study_id=?", (sid,))]
        if dirs != ["MAXIMIZE"]:
            raise ProvenanceError("STUDY_SNAPSHOT_MISMATCH",
                                  f"study {study_name}: directions {dirs}, expected ['MAXIMIZE']")
        n_all = c.execute("select count(*) from trials where study_id=?", (sid,)).fetchone()[0]
        rows = c.execute(
            "select t.trial_id, t.number, v.value from trials t join trial_values v "
            "on v.trial_id=t.trial_id and v.objective=0 where t.study_id=? and t.state='COMPLETE'",
            (sid,)).fetchall()
        rows = [r for r in rows if r[2] is not None]
        if not rows:
            raise ProvenanceError("WINNER_MISMATCH", f"study {study_name}: no COMPLETE trial")
        best = sorted(rows, key=lambda r: (-r[2], r[1]))[0]
        params = {}
        for name, val, dist in c.execute(
                "select param_name, param_value, distribution_json from trial_params "
                "where trial_id=?", (best[0],)):
            d = json.loads(dist)
            if d.get("name") == "CategoricalDistribution":
                params[name] = d["attributes"]["choices"][int(val)]
            elif d.get("name") == "IntDistribution":
                params[name] = int(val)
            else:
                params[name] = float(val)
        return {"trial_number": int(best[1]), "value": float(best[2]), "params": params,
                "n_trials": int(n_all)}
    finally:
        c.close()


# --------------------------------------------------------------------------- validate
def _protected(reservation: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    return [s for s in reservation.get("slices", []) if s.get("state") != "released"]


def validate_step2_proposal(config_path: Path, *, expect_npz: Path, provenance_path: Path,
                            slice_start: int, reservation: dict,
                            search_space_mismatch: str = "refuse") -> Dict[str, Any]:
    """See the module docstring. `reservation` is utils.gate_reservation.load_reservation()."""
    from utils.step2_config import load_pinned, Step2ConfigError
    if search_space_mismatch not in SEARCH_SPACE_MISMATCH_VALUES:
        raise ProvenanceError("SEARCH_SPACE_MISMATCH",
                              f"step2_search_space_mismatch {search_space_mismatch!r} not in "
                              f"{SEARCH_SPACE_MISMATCH_VALUES}")
    if expect_npz is None:
        raise ProvenanceError("NPZ_MISMATCH", "expect_npz is required (step2_expect_npz: required)")
    npz = Path(expect_npz)
    if not npz.is_file():
        raise ProvenanceError("NPZ_MISMATCH", f"survivor NPZ {npz} is missing")
    try:
        pinned = load_pinned(config_path, expect_npz=npz)
    except Step2ConfigError as e:
        msg = str(e)
        code = "NPZ_MISMATCH" if "NPZ" in msg else "PIN_INVALID"
        raise ProvenanceError(code, msg) from None
    report = {}
    if pinned.search_space_matches_current is not True:
        if search_space_mismatch == "refuse":
            raise ProvenanceError("SEARCH_SPACE_MISMATCH",
                                  f"pin search space vs current declared space: "
                                  f"{pinned.search_space_matches_current!r} (not True)")
        report["search_space_matches_current"] = pinned.search_space_matches_current
    pp = Path(provenance_path) if provenance_path is not None else None
    if pp is None or not pp.is_file():
        raise ProvenanceError("NO_PROVENANCE",
                              f"no provenance record for {config_path} ({pp}); a config with no "
                              f"provenance is not admitted (plan v3 B.6a)")
    try:
        prov = json.loads(pp.read_bytes())
    except ValueError as e:
        raise ProvenanceError("NO_PROVENANCE", f"{pp}: {e}") from None
    if not isinstance(prov, dict) or prov.get("schema") != PROVENANCE_SCHEMA:
        raise ProvenanceError("NO_PROVENANCE", f"{pp}: schema is not {PROVENANCE_SCHEMA}")
    for k in ("producer", "study", "selection_rule", "objective_inputs", "selection_inputs",
              "config_sha256", "pin_digest"):
        if k not in prov:
            raise ProvenanceError("NO_PROVENANCE", f"{pp}: field {k} missing")
    if prov["config_sha256"] != pinned.config_sha256 or prov["pin_digest"] != pinned.digest:
        raise ProvenanceError("NO_PROVENANCE",
                              f"{pp} names config {prov['config_sha256']} / pin {prov['pin_digest']}, "
                              f"not this pair ({pinned.config_sha256} / {pinned.digest})")
    if prov["selection_rule"] != SELECTION_RULE:
        raise ProvenanceError("WINNER_MISMATCH",
                              f"selection_rule {prov['selection_rule']!r} != {SELECTION_RULE!r}")
    prod = prov["producer"]
    if not isinstance(prod, dict) or not all(_is_hex64(prod.get(k)) for k in
                                             ("worker_sha256", "job_generator_sha256")) \
            or not prod.get("objective_version"):
        raise ProvenanceError("NO_PROVENANCE", f"{pp}: producer incomplete: {prod!r}")
    # objective inputs
    oi = prov["objective_inputs"]
    npz_sha = _sha256_file(npz)
    if oi.get("npz_sha256") != npz_sha or pinned.pin.get("survivors_npz_sha256") != npz_sha:
        raise ProvenanceError("NPZ_MISMATCH",
                              f"provenance NPZ {oi.get('npz_sha256')}, pin "
                              f"{pinned.pin.get('survivors_npz_sha256')}, file {npz_sha}")
    hx = oi.get("horizon_exclusive")
    if isinstance(hx, bool) or not isinstance(hx, int):
        raise ProvenanceError("NO_PROVENANCE", f"{pp}: objective_inputs.horizon_exclusive {hx!r}")
    if hx > int(slice_start):
        raise ProvenanceError("HORIZON_IN_SLICE",
                              f"the survivor NPZ's search read up to {hx - 1}, at or after slice "
                              f"start {slice_start} (horizon_exclusive {hx})")
    # selection inputs
    sel = prov["selection_inputs"]
    if not isinstance(sel, list):
        raise ProvenanceError("NO_PROVENANCE", f"{pp}: selection_inputs must be a list")
    prot = _protected(reservation)
    for item in sel:
        if not isinstance(item, dict) or not _is_hex64(item.get("sha256")) \
                or not isinstance(item.get("derived_from_ranges"), list):
            raise ProvenanceError("NO_PROVENANCE", f"{pp}: selection input {item!r}")
        for r in item["derived_from_ranges"]:
            if not (isinstance(r, list) and len(r) == 2 and all(isinstance(x, int) for x in r)):
                raise ProvenanceError("NO_PROVENANCE", f"{pp}: range {r!r}")
            for s in prot:
                if r[0] < s["end"] and s["start"] < r[1]:
                    raise ProvenanceError(
                        "A_DERIVED_SELECTION_INPUT",
                        f"selection input {item.get('path')} is derived from [{r[0]}, {r[1]}), "
                        f"which overlaps slice {s['name']} [{s['start']}, {s['end']})")
        p = item.get("path")
        if p and Path(p).is_file() and _sha256_file(Path(p)) != item["sha256"]:
            raise ProvenanceError("PROVENANCE_INPUT_MISMATCH",
                                  f"selection input {p} changed since selection")
    # study snapshot and winner
    st = prov["study"]
    db = Path(str(st.get("db_path", "")))
    if not db.is_file():
        raise ProvenanceError("STUDY_SNAPSHOT_MISMATCH", f"study snapshot {db} is missing")
    if _sha256_file(db) != st.get("db_sha256_at_selection"):
        raise ProvenanceError("STUDY_SNAPSHOT_MISMATCH",
                              f"study snapshot {db} sha256 != db_sha256_at_selection")
    win = recompute_winner(db, str(st.get("name")))
    if st.get("n_trials") != win["n_trials"]:
        raise ProvenanceError("STUDY_SNAPSHOT_MISMATCH",
                              f"n_trials {st.get('n_trials')} != snapshot {win['n_trials']}")
    want = {k: v for k, v in pinned.params.items() if k in win["params"]}
    if want != win["params"] or set(win["params"]) != set(pinned.params) \
            or pinned.pin.get("best_trial_number") != win["trial_number"]:
        raise ProvenanceError(
            "WINNER_MISMATCH",
            f"the winner recomputed from {db} is trial {win['trial_number']} "
            f"{win['params']}; the pin names trial {pinned.pin.get('best_trial_number')} "
            f"{pinned.params}")
    out = {"config_sha256": pinned.config_sha256, "pin_digest": pinned.digest,
           "provenance_sha256": _sha256_file(pp), "npz_sha256": npz_sha,
           "horizon_exclusive": hx}
    if report:
        out["report"] = report
    return out
