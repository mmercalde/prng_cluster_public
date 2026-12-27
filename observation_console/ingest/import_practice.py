#!/usr/bin/env python3
"""Observation Console O2 (l191a): import the finished records of a practice experiment while it runs.

Reads only, below each experiment's `root` (a small JSON file describes the experiments); takes no lock there, uses no
card, is one process at the lowest priority. Writes only <build>/practice/ (build folder: extract_step5.py's own rule):
  <experiment>/first.json          the first training, once its compare summary is whole and names all four families
  <experiment>/retrain-<id>.json   one retrain, once the approver's record of it is final and its training is whole
  <experiment>/attribution-<cycle>.json   what the model of one cycle leaned on (l207a), from the cycle's own finished
                                   record loop_runs/<cycle>/attribution, once every sum that record names fits
  <experiment>/draw-<date>-<session>.json   one released draw (l209a): its sealed pools, the raw scores saved with it, the drawn number and,
                                   made with --rankings, the ranking of all numbers, kept only if it begins with the sealed pools
  <experiment>/net-<training>.json the layers and weight statistics of one training's neural net (l209a)
  <experiment>/story.json          the run's story (l234a): each cycle with its programs and Chapter 13's answer, each request with WATCHER's decision and the
                                   retrain it led to, Chapter 14's later verdicts, the searches; it grows, and a part that is whole stays as it is
  <experiment>/progress.json       the counts so far, for each cycle whether it has such a record and if not why, the pool grades, and what was left out, by name and reason
  SOURCES_SHA256SUMS.txt           the sha256 list of the source files, made at the import (the old list stays as it is)
  SHA256SUMS                       the fingerprints of all files above
A record that is there already keeps its bytes; of a draw's record only a part that was "not recorded" may still be filled. The 44 records under <build>/records/ are not opened.
Loss curves, feature importance and Chapter 14's verdict: extract_step5.measurements. Pool counts:
pool_contract.summarize_by_arm; rates, lift and odds: scripts/diagnostics/e2e_grader.py. Nothing is scored here.

Run (VM101, ~/venvs/torch):
  python3 -B observation_console/ingest/import_practice.py [--experiments FILE] [--out DIR] [--rankings]
"""
import argparse
import collections
import contextlib
import glob
import hashlib
import importlib
import importlib.util
import io
import json
import os
import re
import sqlite3
import sys
import tempfile
import urllib.parse
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SCHEMA = "o2.practice.v1"
WORDS = "synthetic practice draws"
FINAL = ("completed", "failed", "prevented", "interrupted")     # watcher_trigger_approval.py:557
NOT_YET = ("HISTORIES_PREPARING", "CHILDREN_RECONCILED")        # agents/retrain_check.py recover() still rewrites these
POOLS = (20, 100, 300)
STORE = "watcher_trigger_approvals"
ATTRIBUTION = "tfm.loop.attribution.v1"                         # scripts/diagnostics/loop_attribution.py
TOP = 10                                                        # shares kept of a survivor, rows kept of a comparison
MAX_FILES = 5000                                                # serve.py O2_MAX_FILES
LISTS = 4 * 1024 * 1024                                         # room kept for progress.json and the two lists


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


x5 = _load("o2_extract_step5", os.path.join(HERE, "extract_step5.py"))
o2v = x5.o2v


class LeftOut(Exception):
    """This record is not taken now; the message is the reason shown."""


def digest(value):
    """The approver's own digest (watcher_trigger_approval.py digest)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Source:
    """The files below one root: opened for reading only, read whole, size and time the same before and after."""

    def __init__(self, root):
        self.root = os.path.realpath(root)
        self.used = {}

    def read(self, rel, growing=False):
        path = os.path.join(self.root, rel)
        if os.path.commonpath([os.path.realpath(path), self.root]) != self.root:
            raise LeftOut("%s lies outside the experiment's folder" % rel)
        try:
            with open(path, "rb") as fh:
                a = os.fstat(fh.fileno())
                data = fh.read()
            b = os.stat(path)
        except OSError as exc:
            raise LeftOut("%s: %s" % (rel, exc.strerror or exc))
        if growing:                      # append-only: whole lines only, an unfinished last line is left out
            data = data[:data.rfind(b"\n") + 1]
        elif (a.st_size, a.st_mtime_ns, a.st_ino) != (b.st_size, b.st_mtime_ns, b.st_ino) or len(data) != a.st_size:
            raise LeftOut("%s changed while it was read" % rel)
        self.used[rel] = {"path": rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        return data

    def json(self, rel):
        try:
            out = json.loads(self.read(rel).decode("utf-8"))
        except ValueError as exc:
            raise LeftOut("%s is half written or damaged (%s)" % (rel, exc))
        if not isinstance(out, dict):
            raise LeftOut("%s is not a JSON object" % rel)
        return out

    def lines(self, rel, growing=False, skip_damaged=False):
        if skip_damaged:                 # a line that a cut left damaged costs its own draw, not the whole run
            rows = []
            for x in self.read(rel, growing).decode("utf-8", "replace").splitlines():
                with contextlib.suppress(ValueError):
                    rows.append(json.loads(x))
            return [r for r in rows if isinstance(r, dict)]
        try:
            rows = [json.loads(x) for x in self.read(rel, growing).decode("utf-8").splitlines() if x.strip()]
        except ValueError as exc:
            raise LeftOut("%s holds a damaged line (%s)" % (rel, exc))
        if not all(isinstance(r, dict) for r in rows):
            raise LeftOut("%s holds a line that is not an object" % rel)
        return rows

    def there(self, *parts):
        """Paths below the root that match, sorted."""
        found = glob.glob(os.path.join(glob.escape(self.root), *parts))
        return sorted(os.path.relpath(p, self.root) for p in found)

    def take(self):
        used, self.used = [self.used[k] for k in sorted(self.used)], {}
        return used


# ------------------------------------------------------------------------------------------------- one training

def family_record(src, exp_id, folder, family, entry, run_id, archive):
    """One family of one training. A part that is not there is 'not recorded', with its reason; the rest is shown."""
    code = entry.get("returncode")
    out = {"family": family, "returncode": code if o2v.is_int(code) else None, "notes": []}
    score = o2v.finite(entry.get("score_best_effort"))
    out["score"] = x5.status(score, "recorded", source="compare summary, score_best_effort") if score is not None \
        else x5.nr("the compare summary holds no score (%s)" % (entry.get("failure_cause") or "exit code %s" % code))
    stages = src.there(glob.escape(folder), "*", "cmp-" + family)
    flat = "%s/%s_diagnostics.json" % (folder, family)
    where = "%s/%s_diagnostics.json" % (stages[0], family) if len(stages) == 1 else flat
    sidecar, side_src, diag, ident = {}, "sidecar", None, {}
    out["checkpoint"] = x5.nr("no stage folder of this training is here, so no model file")
    try:
        if len(stages) > 1:
            raise LeftOut("%d stage folders of this family: %s" % (len(stages), ", ".join(stages)))
        if stages:
            try:
                ident = src.json(stages[0] + "/identity.json")
            except LeftOut as exc:
                out["notes"].append("identity not recorded: %s" % exc)
            ck = stages[0] + "/" + o2v.CHECKPOINTS[family]
            try:
                src.read(ck)
                same = src.used[ck]["sha256"] == ident.get("checkpoint_sha256")
                out["checkpoint"] = x5.status(src.used[ck]["sha256"], "recorded", source=ck) if same or not ident else \
                    x5.status(None, "invalid", source=ck, reason="the model file is not the one identity.json names")
            except LeftOut as exc:
                out["checkpoint"] = x5.nr("model file: %s" % exc)
        diag = src.json(where)
        if diag.get("model_type") != family:
            raise LeftOut("%s says it is of %r" % (where, diag.get("model_type")))
        if ident and ident.get("report_sha256") != src.used[where]["sha256"]:
            raise LeftOut("%s is not the report identity.json names" % where)
        if run_id and diag.get("diagnostics_run_id") not in (None, run_id):
            raise LeftOut("%s belongs to run %s, the summary to %s" % (where, diag["diagnostics_run_id"], run_id))
    except LeftOut as exc:
        out["report"] = x5.nr(str(exc))
        diag = None
    want = entry.get("sidecar_sha256")
    if not archive:
        out["sidecar"] = x5.nr("this training kept no archive of the families' own records")
    else:
        side_src = "%s/%s/best_model.meta.json" % (archive, family)
        try:
            sidecar = src.json(side_src)
            if want and src.used[side_src]["sha256"] != want:
                sidecar = {}
                raise LeftOut("%s is not the file the compare summary names" % side_src)
            out["sidecar"] = x5.status(src.used[side_src]["sha256"], "recorded", source=side_src)
        except LeftOut as exc:
            out["sidecar"] = x5.nr(str(exc))
    if diag is None:
        out["measurements"], out["curve"] = [], {"saved": None, "of": None}
        return out
    out["report"] = x5.status(src.used[where]["sha256"], "recorded", source=where)
    out["measurements"] = x5.measurements(exp_id, family, diag, where, sidecar, side_src)
    history = x5.training_history(family, diag, where)          # None: this training ran without that switch
    if history is not None:
        out["training_history"] = history
    total = x5._as_dict(diag.get("training_summary")).get("rounds_captured")
    stride = x5._as_dict(diag.get("training_summary")).get("round_stride")
    out["curve"] = {"saved": len(x5._as_list(diag.get("round_data_sample"))),
                    "stride": stride if o2v.is_int(stride) else 1,
                    "of": total if o2v.is_int(total) else None}
    return out


def fitted(body):
    """The record within the size limit: the largest training history goes first, with the reason in its place."""
    held = [f for f in body["training"]["families"] if x5._as_dict(f.get("training_history")).get("status") == "recorded"]
    for f in sorted(held, key=lambda f: len(x5.canonical(f["training_history"])), reverse=True):
        if len(x5.canonical(body)) > o2v.RECORD_MAX_BYTES - 1024:       # the fields that give() adds need some room
            f["training_history"] = x5.status(
                None, "invalid", source=f["training_history"]["source"],
                reason="with it this record of four families does not stay under the record limit of %d bytes" % o2v.RECORD_MAX_BYTES)
    return body


def training(src, exp_id, folder, archive_root=None):
    """The four families of one finished training, from its compare summary. LeftOut while it is not finished."""
    found = [p for p in src.there(glob.escape(folder), "compare_models_summary_*.json") if not p.endswith("_latest.json")]
    if not found:
        raise LeftOut("%s holds no compare summary yet" % folder)
    path = found[-1]                                            # the run id in the name is a time
    summary = src.json(path)
    if summary.get("incomplete"):
        raise LeftOut("%s is not finished: %s" % (path, summary["incomplete"]))
    models = x5._as_dict(summary.get("models"))
    absent = [f for f in o2v.FAMILIES if not o2v.is_int(x5._as_dict(models.get(f)).get("returncode"))]
    if absent:
        raise LeftOut("%s names no outcome of %s" % (path, ", ".join(absent)))
    run_id = None
    try:                                                        # the pointer beside it carries the reports' run id
        latest = src.json(folder + "/compare_models_summary_latest.json")
        run_id = latest.get("diagnostics_run_id") if latest.get("run_id") == summary.get("run_id") else None
    except LeftOut:
        pass
    name = os.path.basename(path)[len("compare_models_summary_"):-len(".json")]
    archive = "%s/%s" % (archive_root, name) if archive_root and src.there(archive_root, name) else None
    winner = x5._as_dict(summary.get("winner_best_effort")).get("model_type")
    return {"folder": folder, "run_id": name, "winner": winner if winner in o2v.FAMILIES else None,
            "families": [family_record(src, exp_id, folder, f, models[f], run_id, archive) for f in o2v.FAMILIES]}


# ------------------------------------------------------------------------------------------------- the retrains

def open_swap(rows):
    """Why a retrain's journal is still open, or None (agents/retrain_check.py _phase)."""
    promoting = clone = step6 = False
    for row in rows:
        event = row.get("event")
        clone = True if event == "CLONE" else False if event == "REMOVED" else clone
        promoting = True if event == "PROMOTING" else False if event in ("PROMOTED", "REFUSED") else promoting
        step6 = True if event == "PROMOTED" else False if event == "STEP6" else step6
    return ("the new model is on its way in" if promoting else "Step 6 of the new model has not begun" if step6
            else "its working copy is still there" if clone else None)


def hits(check):
    """Both models' hits per pool size over the same judged draws, or why there are none."""
    out = {}
    for k in POOLS:
        row = x5._as_dict(x5._as_dict(check.get("totals")).get(str(k)))
        out[str(k)] = {"new": row["challenger_hits"], "live": row.get("incumbent_hits"), "draws": row["denominator"]} \
            if o2v.is_int(row.get("challenger_hits")) and o2v.is_int(row.get("denominator")) else \
            x5.nr("no comparison of this pool size is in the approver's record")
    return out


def child_open(rows):
    """True while a step of the retrain is begun and not ended in its journal of steps."""
    last = {r.get("key"): r.get("event") for r in rows}
    return any(e in ("intent", "started") for e in last.values())


def approver_retrain(src, exp_id, ws, row):
    """One retrain that WATCHER approved, from the approver's own record. retrain.json is not used: after a cut it can
    name the wrong model (attack l185a, GAP 2)."""
    rid, launch = row["approval_id"], row["launch"]
    outcome, why = launch.get("outcome"), launch.get("reason")
    steps = "%s/%s/children-%s.jsonl" % (ws, STORE, rid)
    if outcome == "intent" and src.there(steps) and child_open(src.lines(steps, growing=True)):
        raise LeftOut("being trained or checked now (as of this import)")
    if outcome not in FINAL or why in NOT_YET:
        raise LeftOut("still open: the approver's record says %s" % (outcome if outcome not in FINAL else why))
    journal = "%s/%s/swap-%s.jsonl" % (ws, STORE, rid)
    still = open_swap(src.lines(journal)) if src.there(journal) else None
    if still:
        raise LeftOut("still open: " + still)
    check = x5._as_dict(launch.get("check"))
    folder = "%s/%s/training-%s" % (ws, STORE, rid)
    try:
        trained = training(src, exp_id, folder)
    except LeftOut as exc:
        if check:                       # a comparison was made, so a whole training belongs to it
            raise
        trained = {"folder": folder, "run_id": None, "winner": None, "families": [], "reason": str(exc)}
    live = outcome == "completed" or bool(launch.get("promoted"))
    answer = ("accepted" if outcome == "completed" else "accepted, but something after it failed" if live else
              "refused" if str(check.get("verdict", "")).startswith("refused") else
              "compared, but it did not go live" if check else "ended without a comparison")
    return {"draw": x5._as_dict(row.get("evidence")).get("draw_id"), "request": row.get("request_id"),
            "trigger": row.get("trigger_type"), "decided_by": row.get("approver"),
            "decision": "%s (%s)" % (row.get("outcome"), row.get("reason")),
            "decided_at": row.get("approved_at") or row.get("time_utc"), "ended_at": launch.get("time_utc"),
            "answer": answer, "live": live, "compared": bool(check),
            "reason": str((check.get("reason") if outcome == "completed" else None) or why or "not recorded"),
            "hits": hits(check), "judged": check.get("held_back_draws"),
            "judged_from": check.get("first_held_back"), "judged_to": check.get("last_held_back"),
            "approver_row_sha256": digest(row), "training": trained}


def cycle_retrain(src, exp_id, ws, cycle):
    """A retrain of the run before the approver (loop_runs/<cycle>/approval.json): it went live without a comparison."""
    ap = src.json(cycle + "/approval.json")
    if ap.get("state") != "APPROVED_COMPLETE":
        raise LeftOut("still open or not finished: approval.json says %s" % ap.get("state"))
    trained = training(src, exp_id, ws + "/diagnostics_outputs")
    started = x5._as_dict(src.json(ws + "/diagnostics_outputs/compare_models_summary_latest.json")).get(
        "diagnostics_run_started_at")
    span = [r.get("time_utc") for r in src.lines(cycle + "/children.jsonl")     # Steps 3 to 5 of this very cycle
            if str(r.get("key", "")).startswith(("step:3:", "step:5:")) and r.get("event") in ("started", "ended")]
    at = [o2v.parse_iso(t) for t in [started] + span]
    if None in at or len(at) != 5 or not min(at[1:]) <= at[0] <= max(at[1:]):
        raise LeftOut("the training in %s is not shown to be this retrain's" % (ws + "/diagnostics_outputs"))
    draw = x5._as_dict(src.json(cycle + "/context.json").get("graded_draw"))
    origin = src.json(cycle + "/decision.json").get("origin")
    none = x5.nr("this run put its new model live without comparing it with the old one")
    return {"draw": "%s:%s" % (draw.get("date"), draw.get("session")), "request": ap.get("request_id"), "trigger": None,
            "decided_by": "request file" if origin == "replay_fixture" else str(origin),
            "decision": "approved (%s)" % ap["state"], "decided_at": None, "ended_at": ap.get("time_utc"),
            "answer": "live without a comparison", "live": True, "compared": False, "reason": "not recorded",
            "hits": {str(k): none for k in POOLS}, "judged": None, "judged_from": None, "judged_to": None,
            "approver_row_sha256": None, "training": trained}


# ------------------------------------------------------------------------------------------------- the pools

def draw_order(PC, text):
    return PC.time_order_key(tuple(str(text).split(":", 1))) if text and ":" in str(text) else None


def pool_part(E, label, rows):
    """The figures of one pool size over one stretch, by the grader's own functions."""
    graded = [{"hit": int(r["state"] == "GRADED_HIT"), "k": r["k_distinct"]} for r in rows]
    if not graded:
        return {"label": label, "graded": 0, "reason": "no draw of this stretch is graded yet"}
    s, ps = E.arm_statistics(graded, 1000)
    low, high = E.lift_bounds(ps, s["hits"], 0.025, 0.025)
    return {"label": label, "graded": s["n_graded"], "hits": s["hits"], "hit_rate": s["hit_rate"],
            "chance": s["baseline_rate"], "expected_hits": s["expected_hits"], "lift": s["lift_point"],
            "lift_low": low, "lift_high": high, "odds": E.pb_upper_tail(ps, s["hits"])}


def ungraded(PC, rows, arm, first_sealed):
    """The draws of one pool size that have no grade: one entry per state and reason. `lost` is False where the draw lies
    before the run's first sealed pool."""
    mine = [r for r in PC.counted_view(rows) if r.get("arm_id") == arm]
    key = lambda r: (x5._as_dict(r.get("target")).get("date"), x5._as_dict(r.get("target")).get("session"))  # noqa: E731
    done, last, out = {key(r) for r in mine if r.get("state") in PC.IN_HIT_RATE}, {}, {}
    for i, r in enumerate(mine):
        if key(r) not in done:                      # the newest line of a draw; a line that names no draw stands alone
            last[key(r) if None not in key(r) else i] = r
    named = sorted((r for r in last.values() if None not in key(r)), key=lambda r: PC.time_order_key(key(r)))
    for r in named + [r for r in last.values() if None in key(r)]:
        early = None not in key(r) and first_sealed is not None and PC.time_order_key(key(r)) < PC.time_order_key(first_sealed)
        what = (str(r.get("state")), str(r.get("reason") or "no reason recorded"), not early)
        out.setdefault(what, []).append("%s %s" % key(r) if None not in key(r) else "a draw that its line does not name")
    return [{"state": s, "reason": why, "lost": lost, "draws": d} for (s, why, lost), d in out.items()]


def control_lines(src, ws, side):
    """({record hash: sealed line of this experiment}, the grade lines) of the random control, or LeftOut with the reason."""
    if not src.there(glob.escape(side), "sealed_pools.jsonl"):
        policy = src.json(ws + "/watcher_policies.json") if src.there(ws, "watcher_policies.json") else {}
        on = x5._as_dict(policy.get("random_control")).get("mode") == "practice"
        raise LeftOut("this run sealed no random control pools" + (
            ", though it is switched on" + ("" if src.there(glob.escape(side), "master_seed.json") else
                                            ": no master seed can be read: its start failed, or its folder is gone or closed") if on else ""))
    experiment = digest(src.json(ws + "/loop_workspace.json"))
    if src.json(side + "master_seed.json").get("experiment") != experiment:
        raise LeftOut("the random control is of another experiment than this run")
    read = lambda name: src.lines(side + name, growing=True, skip_damaged=True)  # noqa: E731
    return ({r.get("record_sha256"): r for r in read("sealed_pools.jsonl") if r.get("experiment") == experiment},
            read("pool_grades.jsonl") if src.there(glob.escape(side), "pool_grades.jsonl") else [])


def no_pair(own, grade, seal):
    """Why this control grade does not count beside TFM's grade `own` of the same draw and size (None: TFM has none), or None."""
    if seal is None or any(seal.get(n) != grade.get(n) for n in ("arm_id", "target")):
        return "its own sealed line is missing or damaged, or is of another experiment"
    if own and not (own.get("record_sha256") and own["record_sha256"] == seal.get("beside_record_sha256")):
        return "it was sealed beside another line than TFM's graded one"
    if own and own["k_distinct"] != grade.get("k_distinct"):
        return "it has another count of different numbers than TFM's pool"
    return None


def random_control(src, ws, folder, PC, E, tfm):
    """{k: the coverage, counted from TFM alone, and TFM's pool beside the really random one of the same size over the same
    draws, or the reason why there is none}. Joined by experiment, date and session and by the hash of TFM's sealed line,
    never by a line's place. `tfm`: the grade lines of TFM's own pools."""
    key = lambda r: PC.draw_key(r["target"])  # noqa: E731
    view = lambda lines: [r for r in PC.counted_view(lines) if PC.valid_target(  # noqa: E731
        *(x5._as_dict(r.get("target")).get(n) for n in ("date", "session")))]
    pick = lambda lines, arm: {key(r): r for r in lines if r.get("arm_id") == arm and r.get("state") in PC.IN_HIT_RATE}  # noqa: E731
    named, sealed, rows, why = view(tfm), {}, [], None
    first = min((key(r) for r in named if r.get("ledger_line") is not None), key=PC.time_order_key, default=None)
    played = {key(r) for r in named if r["state"] != PC.PENDING and first and PC.time_order_key(key(r)) >= PC.time_order_key(first)}
    try:
        sealed, lines = control_lines(src, ws, folder + "/random_control/")
        rows = view(lines)
    except Exception as exc:       # noqa: BLE001 - it costs no figure of TFM's
        why = x5.nr(str(exc))
    out = {}
    for k in POOLS:
        a, b, left = pick(named, "step6_k%d" % k), pick(rows, "random_control_k%d" % k), {}
        out[k] = {"played": len(played), "with_tfm": len(played & set(a))}
        if why:
            out[k].update(why)
            continue
        for d in sorted(b, key=PC.time_order_key):
            reason = no_pair(a.get(d), b[d], sealed.get(b[d].get("record_sha256")))
            if reason:
                left.setdefault(reason, []).append("%s %s" % d)
                del b[d]
        both = sorted(set(a) & set(b), key=PC.time_order_key)
        out[k].update(tfm=pool_part(E, "TFM", [a[d] for d in both]), random=pool_part(E, "random control", [b[d] for d in both]),
                      with_control=len(played & set(b)), left_out=[{"reason": r, "draws": d} for r, d in left.items()],
                      without_control=["%s %s" % d for d in sorted(played - set(b), key=PC.time_order_key)])
    return out


def pools(src, ws, retrains):
    """(pool figures, {draw: its number}). Pool sizes are never added together."""
    found = src.there(ws, "data", "practice", "*", "predictions", "pool_grades.jsonl")
    if len(found) != 1:
        raise LeftOut("expected one pool_grades.jsonl below %s/data/practice, found %d" % (ws, len(found)))
    rows = src.lines(found[0], growing=True)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    PC, E = importlib.import_module("pool_contract"), importlib.import_module("scripts.diagnostics.e2e_grader")
    by_arm, order = PC.summarize_by_arm(rows), {}
    for r in rows:
        if r.get("state") in PC.IN_HIT_RATE:
            order.setdefault(PC.time_order_key(PC.draw_key(r["target"])), "%s:%s" % PC.draw_key(r["target"]))
    number = {order[key]: i for i, key in enumerate(sorted(order), 1)}
    cuts = [(draw_order(PC, r["draw"]), n) for n, r in retrains if draw_order(PC, r["draw"])]
    sealed = [PC.draw_key(r["target"]) for r in rows if r.get("ledger_line") is not None
              and {"date", "session"} <= set(x5._as_dict(r.get("target")))]
    first_sealed, out = min(sealed, key=PC.time_order_key) if sealed else None, []
    try:
        control = random_control(src, ws, os.path.dirname(found[0]), PC, E, rows)
    except Exception as exc:       # noqa: BLE001 - it costs no figure of TFM's
        control = dict.fromkeys(POOLS, x5.nr(str(exc)))
    for k in sorted(set(POOLS) | {int(a[7:]) for a in by_arm if re.fullmatch(r"step6_k\d+", str(a))}):
        arm = "step6_k%d" % k
        mine = [r for r in PC.counted_view(rows) if r.get("arm_id") == arm and r.get("state") in PC.IN_HIT_RATE]
        if not mine:
            out.append({"k": k, "arm": arm, "graded": 0, "reason": "this run has no graded pool of %d numbers" % k,
                        "ungraded": ungraded(PC, rows, arm, first_sealed)})
            continue
        at = lambda r: PC.time_order_key(PC.draw_key(r["target"]))  # noqa: E731
        mine.sort(key=at)
        if any(abs(r["baseline_p"] - r["k_distinct"] / 1000.0) > 1e-12 for r in mine):
            raise LeftOut("%s: a grade's chance is not its count of different numbers / 1000" % arm)
        parts, edges = [pool_part(E, "all draws", mine)], [(None, None)] + cuts + [(None, None)]
        if (parts[0]["graded"], parts[0]["hits"]) != (by_arm[arm]["graded"], by_arm[arm]["hits"]):
            raise LeftOut("%s: the two counts of its grades differ" % arm)
        for (low, a), (high, b) in zip(edges, edges[1:]) if cuts else ():
            label = " ".join(x for x in ("after retrain %d" % a if a else "from the start",
                                         "up to retrain %d" % b if b else "until now") if x)
            parts.append(pool_part(E, label, [r for r in mine if (low is None or at(r) > low)
                                              and (high is None or at(r) <= high)]))
        out.append({"k": k, "arm": arm, "graded": len(mine), "parts": parts, "first_sealed": "%s %s" % first_sealed if first_sealed else None,
                    "ungraded": ungraded(PC, rows, arm, first_sealed),
            "entries": [{"draw_id": order[at(r)], "hit": r["state"] == PC.GRADED_HIT} for r in mine]})
    for q in out:
        q["control"] = control.get(q["k"]) or x5.nr("a random control is made for the pools of 20, 100 and 300 only")
    return out, number


# ------------------------------------------------------------------------------------------------- the attribution

def hits_and_misses(report, at):
    """LL-8's comparison C1 per session and pool size: the survivors that voted the drawn number on draws with a hit,
    against those that voted it on draws without one. [input, difference, low, high, part the ranking alone makes]."""
    out = []
    for cell, body in sorted(x5._as_dict(report.get("contrasts")).items()):
        session, sizes = cell.split("/")[-1], x5._as_dict(body.get("cohorts"))
        if not sizes:
            out.append({"session": session, "k": None, "reason": str(body.get("abstain_reason") or "no reason given")})
        for k, both in sorted(sizes.items(), key=lambda kv: int(kv[0])):
            c = both["C1"]
            row = {"session": session, "k": int(k), "hits": c["H"]["draws"], "misses": c["M"]["draws"]}
            if c["abstained"]:
                why = c["abstain_reasons"]
                row["reason"] = "too few to compare (%s)" % "; ".join(
                    "%s: %s" % (words, ", ".join(why[side])) for side, words in (("H", "hits"), ("M", "misses")) if why[side])
            else:
                alone = {f["feature"]: f["point"] for f in c["selection_reference"]}
                row["of"] = len(c["features"])
                row["rows"] = [[at[f["feature"]]] + [round(v, 3) for v in (f["point"], *f["ci95"], alone[f["feature"]])]
                               for f in c["features"][:TOP]]
            out.append(row)
    return out


def short(value, digits):
    """Rounded; a value that would become 0 keeps its first digit and its sign."""
    return round(value, digits) or float("%.0e" % value)


def attribution(src, folder):
    """One cycle's finished record: whose sums all fit, which names this cycle, and whose ranks and shares are whole."""
    np = x5._lib("numpy")                                       # the way of extract_step5.py: only when it is needed
    cycle, own = folder.split("/")[-1], folder + "/attribution/"
    rec = src.json(own + "record.json")
    if rec.get("schema") != ATTRIBUTION or rec.get("cycle_id") != cycle:
        raise LeftOut("%srecord.json is not this cycle's record" % own)
    outputs, inputs, data = x5._as_dict(rec.get("outputs")), x5._as_dict(rec.get("inputs")), {}
    for name in sorted({"survivors.npz", "report/attribution_cycle.json"} | set(outputs)):
        data[name] = src.read(own + name)
        if src.used[own + name]["sha256"] != outputs.get(name):
            raise LeftOut("%s%s is not the file its record names" % (own, name))
    for name in ("cycle", "context"):
        data[name] = src.json("%s/%s.json" % (folder, name))
        if src.used["%s/%s.json" % (folder, name)]["sha256"] != x5._as_dict(inputs.get(name)).get("sha256"):
            raise LeftOut("%s/%s.json is not the file the record was made from" % (folder, name))
    try:
        report = json.loads(data["report/attribution_cycle.json"])
        with np.load(io.BytesIO(data["survivors.npz"]), allow_pickle=False) as z:
            seed, rank, share, names, model = (z[n] for n in ("seed", "rank", "signed_share", "feature_names",
                                                              "checkpoint_sha256"))
        n, size = len(seed), np.abs(share)
        if share.shape != (n, len(names)) or sorted(rank.tolist()) != list(range(1, n + 1)) or not np.isfinite(share).all():
            raise LeftOut("%ssurvivors.npz is not whole" % own)
        if str(model) != rec["checkpoint_sha256"] or not o2v.is_int(rec["graded_draws"]):
            raise LeftOut("%ssurvivors.npz is of another model than its record" % own)
        order = np.argsort(-size.mean(axis=0, dtype=float), kind="stable")       # inputs, largest mean size first
        names, share, size = [str(names[j]) for j in order], share[:, order], size[:, order]
        same = {r["name"] for r in report["namespaces"]["per_run"] if r["distinct_values"] == 1}
        top = np.argsort(-size, axis=1, kind="stable")[:, :TOP]
        rows = [[int(rank[i]), int(seed[i])] + [x for j in top[i].tolist() if share[i, j] for x in (j, short(float(share[i, j]), 4))]
                for i in np.argsort(rank).tolist()]
        compared = hits_and_misses(report, {name: j for j, name in enumerate(names)}) if rec["graded_draws"] else \
            x5.nr("no pool that this model made has a graded draw yet")
        target, graded = ("%s:%s" % (d["date"], d["session"]) for d in (data["context"]["target_draw"],
                                                                         data["context"]["graded_draw"]))
        return {"cycle": cycle, "draw": target, "graded_draw": graded, "graded_draws": rec["graded_draws"],
                "model": {"family": str(rec["model_type"]), "checkpoint_sha256": rec["checkpoint_sha256"]},
                "features": [[name, short(float(a), 5), short(float(b), 5), int(name in same)] for name, a, b in zip(
                    names, size.mean(axis=0, dtype=float), share.mean(axis=0, dtype=float))],
                "survivors": rows, "hits_and_misses": compared}
    except (KeyError, TypeError, AttributeError, ValueError, OSError, zipfile.BadZipFile) as exc:
        raise LeftOut("%s is damaged: %s: %s" % (own, type(exc).__name__, exc))


def without_attribution(src, ws, folder, newest, setting):
    """Why a cycle has no attribution record."""
    try:
        end = src.json(folder + "/cycle.json")
    except LeftOut as exc:
        return "the cycle has not ended (as of this import)" if not src.there(glob.escape(folder), "cycle.json") else str(exc)
    if end.get("reason") != "sealed":
        return "the cycle did not end with a sealed pool that was read back (%s, %s)" % (end.get("state"), end.get("reason"))
    if "ABSTAINED" in str(end.get("state")):
        return "the cycle sealed an abstention and no pool (%s), so there was nothing to explain" % end["state"]
    if setting:
        return setting
    if newest and src.there(ws, "data", "attribution_work"):
        return "its report was being written at this import, or it was cut"
    return "its report failed, was cut or was never started; the loop's own output says which"


def attributions(src, ws, room, files, give):
    """Takes every cycle's record through `give`; returns one entry per cycle, a missing one with its reason."""
    folders, out, setting = src.there(ws, "loop_runs", "cyc_*"), [], None
    try:
        mode = x5._as_dict(src.json(ws + "/watcher_policies.json").get("loop_attribution")).get("mode")
        setting = None if mode == "practice" else "this run's settings do not switch these reports on (loop_attribution: %s)" % (
            mode or "not in its watcher_policies.json, so the run was set up before they existed")
    except LeftOut:
        if not src.there(ws, "loop_runs", "cyc_*", "attribution"):
            setting = "no cycle of this run left such a record, and its settings file is not here to say whether they were on"
    src.take()
    for folder in folders:
        cycle = os.path.basename(folder)
        name, row = "attribution-%s.json" % cycle, {"cycle": cycle}
        try:
            if not o2v.NAME_RE.fullmatch(name[:-5]):
                raise LeftOut("its name is not a plain name")
            if not src.there(glob.escape(folder), "attribution"):
                raise LeftOut(without_attribution(src, ws, folder, folder == folders[-1], setting))
            body = attribution(src, folder)
            used = {s["path"]: s for s in src.take()}      # record.json names the sums of all the other files
            body["sources"] = [used[folder + "/attribution/" + n] for n in ("record.json", "survivors.npz",
                                                                              "report/attribution_cycle.json")]
            give(name, dict(body, kind="attribution"), room)
        except (LeftOut, ValueError) as exc:                    # ValueError: canonical() refuses what is not a number
            try:                                                # which draw it was, where the cycle says so
                draw = src.json(folder + "/context.json")["target_draw"]
                row["draw"] = "%s:%s" % (draw["date"], draw["session"])
            except (LeftOut, KeyError, TypeError):
                pass
            row["reason"] = str(exc) if isinstance(exc, LeftOut) else "%s/attribution/ holds a value that is not a number" % folder
        src.take()
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------------- one draw (l209a)

LATER = "not made at this import (import_practice.py --rankings makes it)"


def closed_lines(data):
    """[(line number, sha256 of the line, its object)] of an append-only file; damaged lines are not records."""
    out = []
    for n, line in enumerate(data.split(b"\n")[:-1], 1):
        with contextlib.suppress(ValueError):
            out.append((n, hashlib.sha256(line).hexdigest(), x5._as_dict(json.loads(line))))
    return out


def sealed_draws(src, folder):
    """{(date, session): (its sealed records by pool size, why it is not shown yet or None, graded sizes that the ledger does
    not hold)}, oldest first. Shown is a draw that is released and whose sealed pools all have their grade. The release record
    is read first, the ledger last."""
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    PC = importlib.import_module("pool_contract")
    released = {PC.draw_key(k) for r in src.lines(folder + "/release_record.jsonl", growing=True)
                if r.get("phase") == "released" for k in r["keys"]}
    grades = {(g["ledger_line"], g["line_sha256"]): g for g in PC.counted_view(src.lines(folder + "/pool_grades.jsonl", growing=True))
              if g.get("ledger_line") is not None}
    size = lambda r: re.fullmatch(r"step6_k(\d+)", str(r.get("arm_id")))  # noqa: E731
    counted = {(PC.draw_key(g["target"]), int(size(g).group(1))) for g in grades.values() if g.get("state") in PC.IN_HIT_RATE and size(g)}
    pools, why, graded, ended = {}, {}, set(), {}
    for n, sha, rec in closed_lines(src.read(folder + "/sealed_pools.jsonl", growing=True)):
        arm = size(rec)
        if not arm or rec.get("schema") != PC.SCHEMA_POOL:
            continue
        key, k, g = PC.draw_key(rec["target"]), int(arm.group(1)), grades.get((n, sha))
        if (key, k) in graded and not (g and g.get("state") in PC.IN_HIT_RATE):     # a later seal, also one the grader refused
            continue
        if g and g.get("state") in PC.IN_HIT_RATE:
            graded.add((key, k))
            if rec.get("record_sha256") != PC.record_sha256(rec) or rec.get("pool_sha256") != PC.pool_sha256(rec["pool"]) \
                    or g.get("record_sha256") != rec["record_sha256"]:
                why[key] = "its sealed pool of %d does not match its own fingerprint" % k
        elif g and g.get("state") != PC.PENDING:
            ended[key] = "its pool of %d has neither hit nor miss: %s, %s" % (k, g.get("state"), g.get("reason") or "no reason recorded")
        pools.setdefault(key, {})[k] = dict(rec, line=n, line_sha256=sha, hit=bool(g) and g.get("state") == PC.GRADED_HIT)
    for key in pools:
        bare = [k for k in sorted(pools[key]) if (key, k) not in graded]
        changed = [k for k in bare if (key, k) in counted]
        if changed:                                 # a hit or a miss is on file for this pool, but not for this line
            why[key] = "its sealed pool of %d: its ledger line does not match its grade" % changed[0]
        elif key not in released or bare:
            why[key] = ended.get(key) or ("released, but its sealed pool of %d has no hit or miss that counts" % bare[0] if key in released
                                          else "still open: sealed, and not yet graded and released (as of this import)")
    return {key: (pools[key], why.get(key), sorted(k for at, k in counted if at == key and k not in pools[key]))
            for key in sorted(pools, key=PC.time_order_key)}


def drawn_numbers(src, folder):
    """{(date, session): number} of the newest released list of draws that is here, found by its sum."""
    for r in reversed(src.lines(folder + "/release_record.jsonl", growing=True)):
        rel = "%s/%s.json" % (os.path.dirname(folder), r.get("version_id"))
        if r.get("phase") == "released" and src.there(glob.escape(rel)):
            rows = json.loads(src.read(rel))
            if src.used[rel]["sha256"] == r["sha256"]:
                return {(d["date"], d["session"]): d["draw"] for d in rows}
    return {}


def saved_votes(src, ws):
    """{sum of the list of draws that Step 6 read: (path, Step 6's own saved prediction, {role: sum of an input})}."""
    out = {}
    for rel in src.there(ws, "predictions", "history", "predictions_*.json"):
        with contextlib.suppress(LeftOut, AttributeError, TypeError):
            p = src.json(rel)
            roles = {i.get("role"): str(i.get("hash")).split(":")[-1] for i in p["agent_metadata"]["inputs"]}
            out[roles.get("lottery_history")] = (rel, p, roles)
    return out


def rankings(src, ws, folder, wanted, saved):
    """The votes of all survivors for each wanted draw, by the existing scripts/diagnostics/e2e_vote_harness.py on the
    processor: one call for each model, with the model, sidecar, survivor file and settings whose sums the draws name.
    `wanted`: {key: its sealed pool of the largest size}. Returns {key: the ranking, or 'not recorded' and why}."""
    H = _load("e2e_vote_harness", os.path.join(REPO, "scripts", "diagnostics", "e2e_vote_harness.py"))
    pg = importlib.import_module("prediction_generator")
    out, groups = {}, {}
    for key, rec in wanted.items():
        roles = saved.get(rec["dataset_sha256"], (None, None, {}))[2]
        groups.setdefault((rec["w2_input"]["checkpoint_sha256"], rec["settings"]["sidecar_sha256"], rec["settings"]["survivors_sha256"],
                           roles.get("step6_config"), rec["settings"]["survivor_source"]), []).append((rec["target"]["combined_index"], key))
    homes = [os.path.dirname(p) for p in src.there(ws, "loop_runs", "checkpoint_import", "best_model.meta.json") +
             src.there(ws, "loop_runs", "cyc_*", "swap-*", "best_model.meta.json")]

    def by_sum(paths, sha, what):
        for rel in paths:
            src.read(rel)
            if src.used[rel]["sha256"] == sha:
                return rel
        raise LeftOut("the %s that this draw names is not in the run's folders" % what)

    for (ck, side, surv, conf, _rule), group in groups.items():
        group.sort()
        try:
            if not conf:
                raise LeftOut("no saved prediction names the settings file of this draw")
            home = os.path.dirname(by_sum([h + "/best_model.meta.json" for h in homes], side, "model's own record"))
            by_sum(src.there(glob.escape(home), "best_model.*"), ck, "model file")
            rows = by_sum([home + "/survivors_with_scores.json"], surv, "survivor file")
            config = src.json(by_sum(src.there(ws, "*_config.json"), conf, "settings file"))
            data = None
            for t, key in reversed(group):          # the newest list of draws that is here serves the earlier ones too
                rel = "%s/%s.json" % (os.path.dirname(folder), wanted[key]["dataset_version_id"])
                if src.there(glob.escape(rel)):
                    data = by_sum([rel], wanted[key]["dataset_sha256"], "list of draws")
                    break
            if not data:
                raise LeftOut("the list of draws it was made from is not here")
            last, n = wanted[key], str(wanted[key]["w2_input"]["rows"])
            at = lambda rel: os.path.join(src.root, rel)  # noqa: E731
            here, card = os.getcwd(), pg.GPU_AVAILABLE
            with tempfile.TemporaryDirectory(prefix="console_ranking_") as tmp:
                try:                                # an empty folder: Step 6's code also looks for settings where it runs
                    os.chdir(tmp)
                    pg.GPU_AVAILABLE = False        # the module's own switch for the processor
                    # Step 6 was told on its command line which skip rule to use; the sealed record names it.
                    (config["prediction"] if "prediction" in config else config)["survivor_source"] = last["settings"]["survivor_source"]
                    with open("settings.json", "w") as fh:
                        json.dump(config, fh)
                    H.main(["--survivors", at(rows), "--dataset", at(data), "--data-cutoff-index", "t", "--block-start", str(group[0][0]),
                            "--block-end", str(t + 1), "--pending-date", last["target"]["date"], "--pending-session", last["target"]["session"],
                            "--config", os.path.join(tmp, "settings.json"), "--models-dir", at(home), "--k", n, "--pool-size", n,
                            "--emit-value-ordering", "full_vote", "--expect-sidecar-sha256", side, "--expect-checkpoint-sha256", ck,
                            "--out-dir", os.path.join(tmp, "out"), "--log-level", "ERROR"])
                finally:
                    pg.GPU_AVAILABLE = card
                    os.chdir(here)
                with open(os.path.join(tmp, "out", "run_record.json")) as fh:
                    made = json.load(fh)
                with open(os.path.join(tmp, "out", "pools.jsonl")) as fh:
                    votes = {v["target"]["combined_index"]: v for v in map(json.loads, fh)}
            if (made["inputs"]["survivors"]["sha256"], made["inputs"]["dataset"]["sha256"]) != (surv, last["dataset_sha256"]):
                raise LeftOut("a file changed while the ranking was made")
            for t, key in group:
                rec, v = wanted[key], votes.get(t)
                if v is None:
                    out[key] = x5.nr("the list of draws it was made from is not here")
                elif v["target"] != rec["target"] or any(made["prng"][name] != rec["settings"][name] for name in ("prng_type", "mod")):
                    out[key] = x5.nr("the reconstruction is not of this draw's target or settings")
                else:
                    s, count = v["value_scores"], collections.Counter(v["pool"])
                    order = sorted((i for i in range(1000) if count[i]), key=lambda i: -s[i])
                    out[key] = {"status": "recorded", "kind": "reconstructed", "order": order, "votes": [count[i] for i in order],
                                "survivors": len(v["pool"]), "first_votes": v["pool"][:len(rec["pool"])], "settings_sha256": conf,
                                "program_sha256": made["code"]["harness_sha256"], "step6_sha256": made["code"]["prediction_generator_sha256"]}
        except (Exception, SystemExit) as exc:      # one model that cannot be ranked costs its own draws only
            why = str(exc) if isinstance(exc, LeftOut) else "the ranking program stopped: %s: %s" % (type(exc).__name__, exc)
            out.update((key, x5.nr(why)) for _t, key in group)
    return out


def checked(ranking, pools):
    """The ranking as it is kept: only if its first votes are the sealed pools, vote for vote."""
    if ranking["status"] != "recorded":
        return ranking
    ranking = dict(ranking)
    first = ranking.pop("first_votes")
    for k, rec in sorted(pools.items()):
        if first[:len(rec["pool"])] != rec["pool"] or ranking["order"][:len(set(rec["pool"]))] != list(dict.fromkeys(rec["pool"])):
            return x5.nr("refused: the reconstructed ranking does not begin with the sealed pool of %d" % k)
    return ranking


def draw_records(src, ws, make, old, put_record):
    """One record for each released draw through `put_record`; returns one entry per sealed draw, an open one with its reason."""
    found = src.there(ws, "data", "practice", "*", "predictions", "sealed_pools.jsonl")
    if len(found) != 1:
        raise LeftOut("expected one sealed_pools.jsonl below %s/data/practice, found %d" % (ws, len(found)))
    folder, out = os.path.dirname(found[0]), []
    sealed = sealed_draws(src, folder)
    drawn, used = drawn_numbers(src, folder), src.take()
    saved = saved_votes(src, ws)
    prints = {s["path"]: s for s in src.take()}
    name = lambda key: "draw-%s-%s" % key  # noqa: E731
    have = {key: old.get(name(key), {}) for key in sealed}
    want = {key: pools[max(pools)] for key, (pools, why, _gone) in sealed.items()
            if make and not why and x5._as_dict(have[key].get("ranking")).get("status") != "recorded"}
    ranked = rankings(src, ws, folder, want, saved) if want else {}
    src.take()
    for key, (pools, why, gone) in sealed.items():
        row = dict({"draw": "%s:%s" % key}, **({"missing_pools": gone} if gone else {}))
        try:
            if why:
                raise LeftOut(why)
            top, number = pools[max(pools)], drawn.get(key)
            if number is not None and any((number in rec["pool"]) != rec["hit"] for rec in pools.values()):
                raise LeftOut("the drawn number does not agree with this draw's grades")
            rel, p, _roles = saved.get(top["dataset_sha256"], (None, {}, None))
            scores = p.get("raw_scores")
            same = rel and p.get("predictions") == pools[min(pools)]["pool"] and len(scores or ()) == len(p["predictions"])
            body = {"kind": "draw", "name": name(key), "draw": row["draw"], "index": top["target"]["combined_index"],
                    "model": {"family": top["model_type"], "checkpoint_sha256": top["w2_input"]["checkpoint_sha256"],
                              "sidecar_sha256": top["settings"]["sidecar_sha256"], "survivors_sha256": top["settings"]["survivors_sha256"]},
                    "pools": {str(k): {n: rec[n] for n in ("pool", "pool_sha256", "record_sha256", "line", "line_sha256", "hit")}
                              for k, rec in sorted(pools.items())},
                    "raw_scores": x5.status(scores, "recorded", source=rel) if same else x5.nr("no saved prediction holds this pool's scores"),
                    "drawn": x5.nr("no released list of draws with this draw is here") if number is None else x5.status(
                        number, "recorded", source="the run's released list of draws; it agrees with the grades of this draw's pools"),
                    "ranking": checked(ranked.get(key) or x5.nr(LATER), pools), "sources": [prints[rel]] if same else []}
            for part in ("raw_scores", "drawn", "ranking"):     # what an earlier import recorded stays
                before = x5._as_dict(have[key].get(part))
                if before.get("status") == "recorded" or (part == "ranking" and before and key not in ranked):
                    body[part] = before
                    body["sources"] = have[key]["sources"] if part == "raw_scores" else body["sources"]
            row["name"], row["reconstructed"] = name(key), put_record(name(key) + ".json", body)
        except LeftOut as exc:
            row["reason"] = str(exc)
        out.append(row)
    return out, used


def net_record(src, name, body):
    """The neural net of one training, from the model file whose sum the training's record names."""
    f = next((f for f in body["training"]["families"] if f["family"] == "neural_net"), None)
    if not f or f["checkpoint"]["status"] != "recorded":
        raise LeftOut(f["checkpoint"]["reason"] if f else body["training"].get("reason", "this training holds no neural net"))
    path = f["checkpoint"]["source"]
    data = src.read(path)
    if src.used[path]["sha256"] != f["checkpoint"]["value"]:
        raise LeftOut("%s is not the model file of this training any more" % path)
    try:
        shapes, meta, stats = x5.load_nn_checkpoint(data)
        topology, hidden = x5.nn_topology(shapes, meta, path, x5.NN_LAYOUT_CODE, stats=stats)
    except Exception as exc:  # noqa: BLE001 - a model file that cannot be read costs its own inspector only
        raise LeftOut("%s could not be read: %s: %s" % (path, type(exc).__name__, exc))
    built = {"hidden_layers": meta.get("hidden_layers", hidden), "input_features": meta.get("feature_count", topology["layers"][0]["width"])}
    return {"kind": "net", "name": name, "family": "neural_net", "winner": body["training"]["winner"], "checkpoint_sha256": f["checkpoint"]["value"],
            "topology": topology, "configuration": {"effective": x5.stage_value(built, path + " (the model file's own keys)")},
            "source_identity": {"checkpoint_file": os.path.basename(path)}, "sources": src.take()}


# ------------------------------------------------------------------------------------------------- the run's story (l234a)
# Every part is one entry with the list "missing": what of it is not there and why. An entry without one is whole and stays.

SEARCHES = [("window_opt_", "Step 1"), ("scorer_meta_opt_", "Step 2")] + [("step5_%s_" % f, "Step 5, %s" % f) for f in o2v.FAMILIES]


def plain(text):
    """A record's sentence without the folders of the machine: only the last name of a path stays."""
    return None if text is None else re.sub(r"(?<![\w.])/(?:[^\s/:'\"]+/)+", "", str(text))


def programs(rows):
    """[[program, started, ended, exit code]] of a journal of child programs, in the order they were begun. Without a line that it
    started, the time is that of the intent; one that could not be started has "not started" for its exit code."""
    out = collections.OrderedDict()
    for r in rows:
        p = out.setdefault(str(r.get("key")), [None, None, None, None])
        p[0] = str(r["step"]) if r.get("step") is not None else p[0]
        if r.get("event") in ("intent", "started", "ended", "launch_failed"):
            p[1 if r["event"] in ("intent", "started") else 2] = r.get("time_utc")
            p[3] = "not started" if r["event"] == "launch_failed" else r.get("rc", p[3])
    return list(out.values())


def story_cycle(src, folder):
    """One cycle, from its own files. One that has not ended gives its draw and its start only."""
    cycle, out = os.path.basename(folder), {"missing": []}
    day = lambda d: "%s:%s" % (d["date"], d["session"]) if x5._as_dict(d).get("date") else None  # noqa: E731

    def get(name, key="cycle_id"):
        try:
            body = src.json("%s/%s.json" % (folder, name))
            if body.get(key) != cycle:
                raise LeftOut("%s.json is not of this cycle" % name)
            return body
        except LeftOut as exc:
            out["missing"].append(str(exc))
            return {}
    ctx = get("context")
    out.update(draw=day(ctx.get("graded_draw")), pool_for=day(ctx.get("target_draw")), started=ctx.get("started_utc"))
    if not src.there(glob.escape(folder), "cycle.json"):
        out["missing"].append("the cycle has not ended (as of this import)")
        return out
    end, dec, c13 = get("cycle"), get("decision"), get("c13_result", "loop_cycle_id")
    if c13 and dec and src.used[folder + "/c13_result.json"]["sha256"] != dec.get("c13_result_sha256"):
        out["missing"].append("c13_result.json is not the file that the cycle's decision names")
        c13 = {}
    result = x5._as_dict(c13.get("result"))
    trigger = x5._as_dict(x5._as_dict(result.get("steps")).get("triggers"))
    out.update(ended=end.get("time_utc"), state=end.get("state"), reason=plain(end.get("reason")),
               grade=x5._as_dict(end.get("due_grade")).get("state"), steps=dec.get("steps"), origin=dec.get("origin"),
               c13=c13 and {"answer": c13.get("outcome"), "at": result.get("started_at"), "trigger": trigger.get("trigger_type"),
                            "why": plain(c13.get("error") or trigger.get("reasoning") or trigger.get("reason"))})
    try:
        out["programs"] = programs(src.lines(folder + "/children.jsonl", growing=True))
    except LeftOut as exc:
        out["missing"].append(str(exc))
    return out


def story_request(src, ws, row, final):
    """One request with WATCHER's decision and, once its retrain is final, that retrain's own facts."""
    ev, launch, out = x5._as_dict(row.get("evidence")), x5._as_dict(row.get("launch")), {"missing": []}
    rid, check, store = str(row.get("approval_id")), x5._as_dict(launch.get("check")), "%s/%s/" % (ws, STORE)
    out.update(cycle=ev.get("cycle_id"), draw=ev.get("draw_id"), request=row.get("request_id"), trigger=row.get("trigger_type"),
               decision=row.get("outcome"), reason=plain(row.get("reason")), by=row.get("approver"), decided=row.get("time_utc"),
               approved=row.get("approved_at"), retrain=rid if launch else None)

    def get(read, rel, sha=None):
        try:
            body = read(rel)
            if sha and src.used[rel]["sha256"] != sha:
                raise LeftOut("%s is not the file that WATCHER's record names" % rel)
            return body
        except LeftOut as exc:
            out["missing"].append(str(exc))
            return {}
    req = get(src.json, store + "requests/" + os.path.basename(str(row.get("request_path"))), row.get("request_sha256"))
    out.update(requested=req.get("created_at"), why=plain(x5._as_dict(req.get("evaluation")).get("reasoning")))
    if row.get("outcome") == "pending":
        out["missing"].append("WATCHER has not decided yet (as of this import)")
    if launch and not final:
        out["missing"].append("its retrain is still open (as of this import)")
    if not launch or not final:
        return out
    out.update(result=launch.get("outcome"), ended=launch.get("time_utc"), judged=[check.get("first_held_back"), check.get("last_held_back")],
               made_with={who: x5._as_dict(check.get(who + "_model")).get("made_with_draws") for who in ("new", "live")},
               programs=programs(get(src.lines, "%schildren-%s.jsonl" % (store, rid))),
               switch=[str(r.get("event")) for r in get(src.lines, "%sswap-%s.jsonl" % (store, rid))])
    found = src.there(ws, "loop_runs", "*", "swap-" + glob.escape(rid), "best_model.meta.json")
    if len(found) != 1:
        out["missing"].append("the winner's own record: %d copies of it are here (a run keeps one of a model that went in)" % len(found))
        return out
    meta, model = get(src.json, found[0]), x5._as_dict(x5._as_dict(check.get("new_model")).get("files")).get("model")
    if meta and not (model and x5._as_dict(meta.get("step5_identity")).get("checkpoint_sha256") == model):
        out["missing"].append("%s is not the record of the model file that WATCHER's record names" % found[0])     # its own sum
    elif meta:                                      # differs from the one WATCHER saw: the loop wrote the new folder into it
        out["winner"] = {"family": meta.get("model_type"), "r2": x5._as_dict(meta.get("training_metrics")).get("r2"),
                         "settings": x5._as_dict(meta.get("hyperparameters"))}
    return out


def story_verdict(src, sha):
    """What the check after the run (training_health_check.py, chapter14_verdicts.json) says of one report, found by its sum."""
    doc = src.json("chapter14_verdicts.json")
    if not str(doc.get("schema")).startswith("ch14_regrade/"):
        raise LeftOut("chapter14_verdicts.json is not a list of later verdicts")
    row = next((r for r in doc["rows"] if r.get("sha256") == sha), None)
    if not row:
        raise LeftOut("chapter14_verdicts.json does not name this report")
    return {"missing": [], "verdict": row["fixed"], "issues": [plain(t) for t in row.get("fixed_issues") or ()], "at": doc["generated_at"]}


@contextlib.contextmanager
def opened_copy(data):
    """A temporary copy of a finished database, for reading. sqlite never opens the database itself: an open can write files beside it."""
    with tempfile.TemporaryDirectory(prefix="tfm_search_") as tmp:
        path = os.path.join(tmp, "search.db")
        with open(path, "wb") as fh:
            fh.write(data)
        with contextlib.closing(sqlite3.connect("file:%s?mode=ro&immutable=1" % urllib.parse.quote(path), uri=True)) as db:
            yield db


def story_search(src, rel, step):
    """One finished search, read from a temporary copy of its database."""
    if src.there(glob.escape(rel) + "-*"):
        raise LeftOut("%s is still open: a journal lies beside it" % rel)
    data = src.read(rel)
    try:
        with opened_copy(data) as db:
            goals = [r[0] for r in db.execute("SELECT direction FROM study_directions")]
            trials = db.execute("SELECT t.number, t.state, v.value, t.trial_id FROM trials t LEFT JOIN trial_values v ON v.trial_id = t.trial_id "
                                "ORDER BY t.number").fetchall()
            if len(goals) != 1 or len({t[0] for t in trials}) != len(trials):
                raise LeftOut("%s does not hold one search with one goal" % rel)
            if any(t[1] in ("RUNNING", "WAITING") for t in trials):
                raise LeftOut("%s is still open: a trial has not ended" % rel)
            ended = [t for t in trials if t[1] == "COMPLETE" and t[2] is not None]
            best = (min if goals[0] == "MINIMIZE" else max)(ended, key=lambda t: t[2], default=None)
            rows = db.execute("SELECT param_name, param_value, distribution_json FROM trial_params WHERE trial_id = ? ORDER BY param_id",
                              (best[3],)).fetchall() if best else []
    except (sqlite3.Error, OSError) as exc:
        raise LeftOut("%s could not be read: %s" % (rel, exc))
    sha = src.used[rel]["sha256"]
    src.read(rel)
    if src.used[rel]["sha256"] != sha:
        raise LeftOut("%s changed while it was read" % rel)
    settings = {}
    for name, value, dist in rows:
        d = json.loads(dist)
        settings[name] = d["attributes"]["choices"][int(value)] if d["name"].startswith("Categorical") else int(value) if d["name"].startswith("Int") else value
    return {"missing": [], "step": step, "goal": "smallest" if goals[0] == "MINIMIZE" else "largest", "trials": len(trials), "ended": len(ended),
            "values": [[t[0], t[2] if t[1] == "COMPLETE" else None] for t in trials], "best": best and {"trial": best[0], "value": best[2], "settings": settings}}


def story_curve(src, folder, family):
    """CatBoost's own files of the first training, taken only if they are of the fit whose report the kept model has."""
    if family["report"]["status"] != "recorded" or family["checkpoint"]["status"] != "recorded":
        raise LeftOut("the report or the model file of this family is not recorded")
    rel, sides = family["report"]["source"], {}
    diag = src.json(rel)
    if src.used[rel]["sha256"] != family["report"]["value"]:
        raise LeftOut("%s is not the report of this training any more" % rel)
    for side in ("learn", "test"):
        name = "%s/%s_error.tsv" % (folder, side)
        rows = [line.split("\t") for line in src.read(name).decode("utf-8", "replace").splitlines()]
        try:
            sides[side] = [float(v) for _n, v in rows[1:]]
            if rows[0] != ["iter", "RMSE"] or [int(n) for n, _v in rows[1:]] != list(range(len(rows) - 1)):
                raise ValueError
        except ValueError:
            raise LeftOut("%s is not a whole list of rounds" % name)
    last, total = diag["round_data_sample"], diag["training_summary"]["rounds_captured"]
    if not last or len(sides["learn"]) != total or len(sides["test"]) != total or any(
            abs(sides[side][r["round"]] ** 2 - r[loss]) > 1e-8 * r[loss] for r in last for side, loss in (("learn", "train_loss"), ("test", "val_loss"))):
        raise LeftOut("%s: its rounds are not those of the kept model's report" % folder)
    return {"missing": [], "rounds": total, "compared": len(last), "learn": sides["learn"], "test": sides["test"]}


def story(src, exp, rows, files):
    """(story.json, lines for the terminal). A part that an earlier import has whole stays; the others are read again."""
    ws, was = exp.get("workspace"), json.loads(files.get("story.json", b"{}"))
    out, sources, lines, trained = {}, [], [], {n: json.loads(d) for n, d in files.items() if n == "first.json" or n.startswith("retrain-")}
    first = trained.get("first.json")
    near = os.path.join(os.path.dirname(exp.get("first") or ""), "")

    def take(section, makers):
        old, out[section] = x5._as_dict(was.get(section)), {}
        for name in sorted(set(old) | set(makers)):
            try:
                new = makers[name]() if name in makers else {"missing": ["it is not there any more"]}
                x5.canonical(new)
            except (LeftOut, KeyError, TypeError, ValueError, AttributeError) as exc:
                new = {"missing": [str(exc) if isinstance(exc, LeftOut) else "damaged: %s: %s" % (type(exc).__name__, exc)]}
            used, part, had = src.take(), "%s/%s" % (section, name), old.get(name)
            if had and (not had["missing"] or len(new["missing"]) > len(had["missing"]) or set(new) < set(had)):   # never fewer facts
                if had != new and not new["missing"]:
                    lines.append("%s/story.json: %s: kept as first imported; its source reads differently now" % (exp["id"], part))
                new, used = had, [s for s in was["sources"] if s["part"] == part]
            out[section][name] = new
            sources.extend({"path": s["path"], "sha256": s["sha256"], "part": part} for s in used)
        lines.append("%s: story: %s: %d, of them with something missing: %d" % (
            exp["id"], section, len(out[section]), sum(bool(v["missing"]) for v in out[section].values())))
    take("cycles", {os.path.basename(f): (lambda f=f: story_cycle(src, f)) for f in (src.there(ws, "loop_runs", "cyc_*") if ws else ())})
    take("requests", {k: (lambda r=r: story_request(src, ws, r, "retrain-%s.json" % r.get("approval_id") in trained)) for k, r in rows.items()})
    reports = {f["report"]["value"] for r in trained.values() for f in r["training"]["families"] if f["report"]["status"] == "recorded"}
    take("verdicts", {sha: (lambda sha=sha: story_verdict(src, sha)) for sha in reports})
    dbs, was["searches"] = {}, {n: v for n, v in x5._as_dict(was.get("searches")).items() if n.endswith(".db")}
    for prefix, step in SEARCHES:
        found = src.there(glob.escape(near + "optuna_studies"), prefix + "*.db")
        for rel in found if first else ():
            dbs[os.path.basename(rel)] = lambda rel=rel, step=step: story_search(src, rel, step)
        if (not found or not first) and not any(n.startswith(prefix) for n in was["searches"]):
            why = "no database of this search is here" if not found else "still open: the first training has not ended"
            dbs[prefix] = lambda step=step, why=why: {"missing": [why], "step": step}
    take("searches", dbs)
    kept = next((f for f in first["training"]["families"] if f["family"] == "catboost"), None) if first else None
    take("curves", {"catboost": lambda: story_curve(src, near + "catboost_info", kept)}
         if kept and x5._as_dict(kept.get("training_history")).get("status") != "recorded" else {})
    body = dict({"schema": SCHEMA, "experiment": exp["id"], "class": "synthetic", "words": WORDS, "kind": "story", "sources": sources}, **out)
    data = (json.dumps(body, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if len(data) > o2v.RECORD_MAX_BYTES:
        raise LeftOut("it has %d bytes, a record may have %d; an earlier one stays as it is" % (len(data), o2v.RECORD_MAX_BYTES))
    return data, lines


# ------------------------------------------------------------------------------------------------- one experiment

def experiment(exp, listed, room=(o2v.CACHE_MAX_BYTES, MAX_FILES), with_rankings=False):
    """Every record of one experiment: {file name: bytes}, and the lines for the terminal. `room`: the bytes and files
    that the cache has left for it; only draws, nets and attribution records are left out for want of room, each by name.
    `with_rankings`: also make the rankings that are not there yet."""
    src, eid, ws = Source(exp["root"]), exp["id"], exp.get("workspace")
    files, left, lines = {}, [], []

    def give(name, body, room=None):
        """A new record, or the earlier one with the bytes it has."""
        body = dict({"schema": SCHEMA, "experiment": eid, "class": "synthetic", "words": WORDS}, **body)
        data, old = x5.canonical(body), listed.get("%s/%s" % (eid, name))
        if room:                                    # one line: the numbers of 1,100 survivors, not one line each
            data = (json.dumps(body, separators=(",", ":"), allow_nan=False) + "\n").encode()
        if old is not None and old != data:
            lines.append("%s/%s: kept as first imported; its source reads differently now" % (eid, name))
            data = old
        if room and old is None and (sum(map(len, files.values())) + len(data) > room[0] or len(files) >= room[1]):
            raise LeftOut("no room left in the console's cache (at most %d bytes and %d files)" % (o2v.CACHE_MAX_BYTES, MAX_FILES))
        files[name] = data

    def leave(what, exc):
        left.append({"what": what, "reason": str(exc)})
        src.used = {}

    first = exp.get("first")
    try:
        if not first:
            raise LeftOut("the experiment's description names no first training")
        t = training(src, eid, first, exp.get("archive"))
        give("first.json", fitted({"kind": "first", "training": t, "sources": src.take()}))
    except LeftOut as exc:
        leave("first training", exc)
    progress = {"kind": "progress", "label": exp["label"], "imported_at": x5.now_iso(), "root": src.root, "workspace": ws,
                "planned_draws": exp.get("planned_draws"), "refused_requests": [], "waiting_requests": 0}
    if ws and src.there(ws, "loop_workspace.json"):     # Correction 2: the run's setting, shown by the page
        try:
            progress["sequence_alignment"] = x5._as_dict(src.json(ws + "/loop_workspace.json").get("practice")).get(
                "sequence_alignment", "off")
        except LeftOut as exc:                          # this run alone goes without it, the import goes on
            leave("the practice's setting", exc)
    opened, rows = [], {}
    store = "%s/%s/state.json" % (ws, STORE)
    refused = {}
    try:
        if not ws:
            raise LeftOut("the experiment's description names no workspace")
        if src.there(store):
            state = src.json(store)
            if digest({k: v for k, v in state.items() if k != "payload_sha256"}) != state.get("payload_sha256"):
                raise LeftOut("%s does not match its own fingerprint" % store)
            src.take()
            rows = {str(k): x5._as_dict(r) for k, r in x5._as_dict(state.get("decisions")).items()}
            for row in rows.values():
                if row.get("launch"):
                    opened.append((row["approval_id"], row, approver_retrain))
                elif row.get("outcome") == "refused":
                    refused.setdefault(str(row.get("reason")), []).append(x5._as_dict(row.get("evidence")).get("draw_id"))
                else:
                    progress["waiting_requests"] += 1
        else:
            for path in src.there(ws, "loop_runs", "cyc_*", "approval.json"):
                cycle = os.path.dirname(path)
                opened.append((os.path.basename(cycle), cycle, cycle_retrain))
    except LeftOut as exc:
        leave("WATCHER's decisions", exc)
    for rid, what, make in opened:
        name = "retrain-%s.json" % rid
        try:
            if not o2v.NAME_RE.fullmatch(name[:-5]):
                raise LeftOut("its name is not a plain name")
            body = make(src, eid, ws, what)
            give(name, fitted(dict(body, kind="retrain", id=rid, sources=src.take())))
        except LeftOut as exc:
            leave("retrain %s" % rid, exc)
    for path, data in listed.items():               # an earlier record stays, also when its source is gone
        if path.startswith(eid + "/") and not path.endswith("/progress.json"):
            files.setdefault(path.split("/", 1)[1], data)
    nets, played = [], []
    for name in sorted(n for n in files if n == "first.json" or n.startswith("retrain-")):
        net = "net-" + name[:-5]
        try:
            if net + ".json" not in files:
                give(net + ".json", net_record(src, net, json.loads(files[name])), room)
            nets.append({"training": name[:-5], "name": net})
        except LeftOut as exc:
            nets.append({"training": name[:-5], "reason": str(exc)})
        src.take()
    old = {n[:-5]: json.loads(d) for n, d in files.items() if n.startswith("draw-")}

    def draw(name, body):
        """A draw's record; of an earlier one only the parts that were not recorded may differ. True with a ranking."""
        before = old.get(name[:-5])
        if before:
            fixed = lambda r: {k: v for k, v in r.items() if k not in ("schema", "experiment", "class", "words", "sources") and not (  # noqa: E731
                k in ("raw_scores", "drawn", "ranking") and before[k]["status"] != "recorded")}
            if fixed(before) != fixed(body):
                lines.append("%s/%s: kept as first imported; its source reads differently now" % (eid, name))
                return before["ranking"]["status"] == "recorded"
            was, kept = listed.pop("%s/%s" % (eid, name)), files.pop(name)
            try:
                give(name, body, room)
            except LeftOut:                         # no room for the new part: the record stays as it is
                listed["%s/%s" % (eid, name)], files[name], body = was, kept, before
            return body["ranking"]["status"] == "recorded"
        give(name, body, room)
        return body["ranking"]["status"] == "recorded"
    try:
        played, progress["draw_source"] = draw_records(src, ws, with_rankings, old, draw) if ws else ([], [])
    except (LeftOut, KeyError, TypeError, ValueError, AttributeError) as exc:
        progress["draws_reason"] = str(exc) if isinstance(exc, LeftOut) else "%s: %s" % (type(exc).__name__, exc)
        src.take()
    at = {r["draw"] for r in played}
    played = sorted(played + [{"draw": r["draw"], "name": n, "reconstructed": r["ranking"]["status"] == "recorded"} for n, r in old.items()
                              if r["draw"] not in at], key=lambda r: (r["draw"][:10], r["draw"].endswith("evening")))
    progress["nets"], progress["draws"] = nets, played
    newest = next((r["name"] + ".json" for r in reversed(played) if "name" in r), None)
    if newest:
        progress["live_model"] = dict(json.loads(files[newest])["model"], draw=played[[r.get("name") for r in played].index(newest[:-5])]["draw"])
    lines.append("%s: draws: %d of %d sealed ones, %d with the ranking of all numbers; neural nets: %d of %d trainings" % (
        eid, sum("name" in r for r in played), len(played), sum(bool(r.get("reconstructed")) for r in played), sum("name" in r for r in nets), len(nets)))
    cycles = []
    try:
        cycles = attributions(src, ws, room, files, give) if ws else []
    except LeftOut as exc:
        leave("attribution records", exc)
    try:
        files["story.json"], told = story(src, exp, rows, files)
        lines += told
    except LeftOut as exc:
        leave("the run's story", exc)
    left = [x for x in left if "%s.json" % x["what"].replace("first training", "first").replace(" ", "-") not in files]
    records = {n: json.loads(d) for n, d in files.items()}
    done = sorted((r for r in records.values() if r["kind"] == "retrain"), key=lambda r: str(r["ended_at"]))
    progress["pools"], number = [], {}
    try:
        if ws:
            progress["pools"], number = pools(src, ws, [(i, r) for i, r in enumerate(done, 1)
                                                        if r["compared"] or r["live"]])
            progress["pool_source"] = src.take()
    except (LeftOut, KeyError, TypeError, ValueError, AttributeError) as exc:
        progress["pools_reason"] = str(exc) if isinstance(exc, LeftOut) else "%s: %s" % (type(exc).__name__, exc)
        left.append({"what": "pool grades", "reason": progress["pools_reason"]})
    progress["draws_graded"] = len(number) if progress["pools"] else None
    progress["retrains"] = [{"id": r["id"], "number": i, "after_draw": number.get(r["draw"])} for i, r in enumerate(done, 1)]
    progress["refused_requests"] = [{"reason": why, "count": len(at), "draws": sorted(
        number[d] for d in at if d in number)} for why, at in sorted(refused.items())]
    kept = {r["cycle"]: r for r in records.values() if r["kind"] == "attribution"}
    for c in [dict({"cycle": c}) for c in kept if c not in {x["cycle"] for x in cycles}]:
        cycles.append(c)                            # its source is gone, its record stays
    progress["attribution"] = [{"cycle": c["cycle"], "draw": kept[c["cycle"]]["draw"]} if c["cycle"] in kept else c
                               for c in sorted(cycles, key=lambda c: c["cycle"])]
    lines.append("%s: attribution records: %d of %d cycles" % (eid, len(kept), len(cycles)))
    why = [c["reason"] for c in progress["attribution"] if "reason" in c]
    lines.extend("%s/attribution-%s.json: kept as first imported; its source reads differently now: %s" % (
        eid, c["cycle"], c["reason"]) for c in cycles if c["cycle"] in kept and "reason" in c)
    lines.extend("%s: attribution not taken, %d cycles: %s" % (eid, why.count(w), w) for w in sorted(set(why)))
    progress["left_out"] = left
    progress["records"] = sorted(files)
    lines.extend("%s: left out: %s: %s" % (eid, x["what"], x["reason"]) for x in left)
    files["progress.json"] = x5.canonical(dict({"schema": SCHEMA, "experiment": eid, "class": "synthetic", "words": WORDS},
                                               **progress))
    return files, lines


def described(path):
    with open(path, "rb") as fh:
        doc = json.loads(fh.read().decode("utf-8"))
    exps = doc.get("experiments") if isinstance(doc, dict) else None
    if not isinstance(exps, list) or not exps:
        raise x5.ExtractError("%s holds no list 'experiments'" % path)
    taken = {e[0] for e in x5.EXPERIMENTS}
    for e in exps:
        if not (isinstance(e, dict) and isinstance(e.get("id"), str) and o2v.NAME_RE.fullmatch(e["id"])
                and isinstance(e.get("label"), str) and os.path.isabs(str(e.get("root", ""))) and e["id"] not in taken):
            raise x5.ExtractError("%s: an experiment needs its own plain id, a label and a full root path" % path)
        if e.get("class") != "synthetic":
            raise x5.ExtractError("%s: %s is not of class 'synthetic'; this import takes practice runs only" % (path, e["id"]))
        for key in ("first", "archive", "workspace"):
            if e.get(key) is not None and (os.path.isabs(e[key]) or ".." in e[key].split("/")):
                raise x5.ExtractError("%s: %s of %s must lie below its root" % (path, key, e["id"]))
        taken.add(e["id"])
    return exps


def earlier(folder):
    """{path: bytes} of the records an earlier import wrote and listed, each checked against its fingerprint."""
    out = {}
    try:
        listed, _sha = x5.load_manifest(os.path.join(folder, "SHA256SUMS"))
    except OSError:
        return out
    for rel, sha in listed.items():
        try:
            with open(os.path.join(folder, rel), "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        if rel.count("/") == 1 and hashlib.sha256(data).hexdigest() == sha:
            out[rel] = data
    return out


def put(path, data):
    if os.path.exists(path + ".new"):    # left by an import that was cut off
        os.remove(path + ".new")
    try:
        with open(path, "rb") as fh:
            if fh.read() == data:
                return
    except OSError:
        pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".new", "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(path + ".new", path)


def run(args):
    out = os.path.realpath(x5.resolve_out_dir(args.out))
    exps = described(args.experiments)
    for e in exps:
        root = os.path.realpath(e["root"])
        if os.path.commonpath([out, root]) in (out, root):
            raise x5.ExtractError("the build folder %s and the experiment's folder %s lie in one another" % (out, root))
    folder = os.path.join(out, "practice")
    listed = earlier(folder)
    keep = {p: d for p, d in listed.items() if p.split("/")[0] not in {e["id"] for e in exps}}
    outside = [os.path.getsize(os.path.join(d, f)) for d, _dirs, names in os.walk(out) for f in names
               if os.path.relpath(d, out).split(os.sep)[0] not in ("practice", "live")]
    for e in exps:
        others = [len(d) for p, d in dict(listed, **keep).items() if p.split("/")[0] != e["id"]]
        files, lines = experiment(e, listed, (o2v.CACHE_MAX_BYTES - LISTS - sum(outside) - sum(others),
                                              MAX_FILES - 5 - len(outside) - len(others)), getattr(args, "rankings", False))
        keep.update(("%s/%s" % (e["id"], n), d) for n, d in files.items())
        print("\n".join(["%s: %d records" % (e["id"], len(files) - 1)] + ["  " + x for x in lines]), flush=True)
    sources = {}
    for data in keep.values():
        rec = json.loads(data)
        for s in rec.get("sources", ()):
            sources["%s/%s" % (rec["experiment"], s["path"])] = s["sha256"]
    keep["SOURCES_SHA256SUMS.txt"] = "".join("%s  %s\n" % (s, p) for p, s in sorted(sources.items())).encode()
    for data in keep.values():
        if len(data) > o2v.RECORD_MAX_BYTES:
            raise x5.ExtractError("a record is over the size limit of contract rule 7")
    for rel, data in sorted(keep.items()):
        put(os.path.join(folder, rel), data)
    sums = "".join("%s  %s\n" % (hashlib.sha256(d).hexdigest(), p) for p, d in sorted(keep.items())).encode()
    put(os.path.join(folder, "SHA256SUMS"), sums)
    print("%d files in %s; fingerprint of the list: %s" % (len(keep) + 1, folder, hashlib.sha256(sums).hexdigest()))
    size, count = sum(outside) + sum(map(len, keep.values())) + len(sums), len(outside) + len(keep) + 1
    if size > o2v.CACHE_MAX_BYTES or count > MAX_FILES:
        print("OVER THE LIMIT: the cache has %d bytes and %d files, at most %d and %d are allowed; the page may leave records out and "
              "the copy to SER8 stops. Runbook, part 1: how to make room" % (size, count, o2v.CACHE_MAX_BYTES, MAX_FILES))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Import the finished records of a practice experiment (read-only)")
    ap.add_argument("--experiments", default=os.path.join(HERE, "practice_experiments.json"),
                    help="the JSON file that describes the experiments")
    ap.add_argument("--out", default=None, help="build folder (default: as extract_step5.py)")
    ap.add_argument("--rankings", action="store_true", help="also make the ranking of all numbers for each released draw that has "
                    "none (loads each model once, on the processor)")
    args = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.nice(19)                          # the run beside it goes first
    try:
        return run(args)
    except (x5.ExtractError, OSError, ValueError) as exc:
        print("ERROR: %s" % exc, file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
