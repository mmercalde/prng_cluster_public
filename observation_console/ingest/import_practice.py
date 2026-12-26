#!/usr/bin/env python3
"""Observation Console O2 (l191a): import the finished records of a practice experiment while it runs.

Reads only, below each experiment's `root` (a small JSON file describes the experiments); takes no lock there, uses no
card, is one process at the lowest priority. Writes only <build>/practice/ (build folder: extract_step5.py's own rule):
  <experiment>/first.json          the first training, once its compare summary is whole and names all four families
  <experiment>/retrain-<id>.json   one retrain, once the approver's record of it is final and its training is whole
  <experiment>/progress.json       the counts so far, the pool grades, and what was left out, by name and reason
  SOURCES_SHA256SUMS.txt           the sha256 list of the source files, made at the import (the old list stays as it is)
  SHA256SUMS                       the fingerprints of all files above
A record that is there already keeps its bytes. The 44 records under <build>/records/ are not opened.
Loss curves, feature importance and Chapter 14's verdict: extract_step5.measurements. Pool counts:
pool_contract.summarize_by_arm; rates, lift and odds: scripts/diagnostics/e2e_grader.py. Nothing is scored here.

Run (VM101, ~/venvs/torch):
  python3 -B observation_console/ingest/import_practice.py [--experiments FILE] [--out DIR]
"""
import argparse
import glob
import hashlib
import importlib
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SCHEMA = "o2.practice.v1"
WORDS = "synthetic practice draws"
FINAL = ("completed", "failed", "prevented", "interrupted")     # watcher_trigger_approval.py:557
NOT_YET = ("HISTORIES_PREPARING", "CHILDREN_RECONCILED")        # agents/retrain_check.py recover() still rewrites these
POOLS = (20, 100, 300)
STORE = "watcher_trigger_approvals"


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

    def lines(self, rel, growing=False):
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
    total = x5._as_dict(diag.get("training_summary")).get("rounds_captured")
    stride = x5._as_dict(diag.get("training_summary")).get("round_stride")
    out["curve"] = {"saved": len(x5._as_list(diag.get("round_data_sample"))),
                    "stride": stride if o2v.is_int(stride) else 1,
                    "of": total if o2v.is_int(total) else None}
    return out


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
    return out, number


# ------------------------------------------------------------------------------------------------- one experiment

def experiment(exp, listed):
    """Every record of one experiment: {file name: bytes}, and the lines for the terminal."""
    src, eid, ws = Source(exp["root"]), exp["id"], exp.get("workspace")
    files, left, lines = {}, [], []

    def give(name, body):
        """A new record, or the earlier one with the bytes it has."""
        body = dict({"schema": SCHEMA, "experiment": eid, "class": "synthetic", "words": WORDS}, **body)
        data, old = x5.canonical(body), listed.get("%s/%s" % (eid, name))
        if old is not None and old != data:
            lines.append("%s/%s: kept as first imported; its source reads differently now" % (eid, name))
            data = old
        files[name] = data

    def leave(what, exc):
        left.append({"what": what, "reason": str(exc)})
        src.used = {}

    first = exp.get("first")
    try:
        if not first:
            raise LeftOut("the experiment's description names no first training")
        t = training(src, eid, first, exp.get("archive"))
        give("first.json", {"kind": "first", "training": t, "sources": src.take()})
    except LeftOut as exc:
        leave("first training", exc)
    progress = {"kind": "progress", "label": exp["label"], "imported_at": x5.now_iso(), "root": src.root,
                "planned_draws": exp.get("planned_draws"), "refused_requests": [], "waiting_requests": 0}
    opened = []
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
            for row in x5._as_dict(state.get("decisions")).values():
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
            give(name, dict(body, kind="retrain", id=rid, sources=src.take()))
        except LeftOut as exc:
            leave("retrain %s" % rid, exc)
    for path, data in listed.items():               # an earlier record stays, also when its source is gone
        if path.startswith(eid + "/") and not path.endswith("/progress.json"):
            files.setdefault(path.split("/", 1)[1], data)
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
    for e in exps:
        files, lines = experiment(e, listed)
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
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Import the finished records of a practice experiment (read-only)")
    ap.add_argument("--experiments", default=os.path.join(HERE, "practice_experiments.json"),
                    help="the JSON file that describes the experiments")
    ap.add_argument("--out", default=None, help="build folder (default: as extract_step5.py)")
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
