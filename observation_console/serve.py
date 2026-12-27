#!/usr/bin/env python3
"""TFM Observation Console, phase O1: offline prototype (row B110).

Read-only. Python standard library only. Binds 127.0.0.1 only; there is no option
to bind any other address. Reads only files inside observation_console/fixtures/
(data) and observation_console/static/ (page assets). Every fixture is SYNTHETIC.
O2 (s157c): the /api/o2/ routes also read the historical observation cache given by
--cache (default ~/tfm_observation_cache), and nothing else; see the O2 section below.

Run:  python3 observation_console/serve.py --port 7690
Then open http://127.0.0.1:7690/ in a browser on the same machine.

Forbidden here by the O0 report section 7: GPU sensor reads, gpu_monitor,
gpu_data_collector, modules/system_monitor, ProgressWriter, cluster_status,
any production path, any Optuna database, the miner ledger.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BIND_HOST = "127.0.0.1"
HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES_DIR = os.path.join(HERE, "fixtures")
STATIC_DIR = os.path.join(HERE, "static")
MANIFEST = "SYNTHETIC_copy_manifest.json"
SYNTHETIC = "SYNTHETIC"
SYNTHETIC_LABEL = "SYNTHETIC - fixture data, not production"

# Words shown for each state (the O0 report section 7 asks for words, not colours).
NOT_AVAILABLE = "not available"
UNREADABLE = "unreadable"
STALE = "stale"
DEVELOPMENT = "DEVELOPMENT"
CHANGED = "changed since copy"
UNLABELLED = "not labelled SYNTHETIC - refused"
OK = "ok"
NO_COPY_RECORD = "not available: no copy record"

# Staleness is measured against the clock (s141a, attack F-8). CLOCK is a module attribute so a
# test can pin it; production uses the wall clock.
CLOCK = time.time
COPY_STALE_AFTER_S = 24 * 3600   # a panel copy older than this reads "stale" (owner may set)
CLOCK_SKEW_S = 300               # a copy_time further than this in the future is malformed

PANELS = {
    "q1_candidate_landscape": {
        "title": "Quadrant 1 - Candidate landscape (aggregate only)",
        "file": "SYNTHETIC_q1_pool_aggregates.json", "kind": "json"},
    "q2_model_diagnostics": {
        "title": "Quadrant 2 - Model diagnostics",
        "file": "SYNTHETIC_q2_model_diagnostics.json", "kind": "json"},
    "q3_selfplay_activity": {
        "title": "Quadrant 3 - Selfplay activity",
        "file": "SYNTHETIC_q3_selfplay_episodes.json", "kind": "json"},
    "q4_learning_curves": {
        "title": "Quadrant 4 - Historical learning curves (walk-forward)",
        "file": "SYNTHETIC_q4_walkforward.json", "kind": "json"},
    "q4_sealed_pool_grades": {
        "title": "Quadrant 4 - Sealed pool grades",
        "file": "SYNTHETIC_pool_grades.jsonl", "kind": "jsonl"},
    "fleet_strip": {
        "title": "Infrastructure strip (rig recorder output only)",
        "file": "SYNTHETIC_rig_gpu_recorder.jsonl", "kind": "jsonl", "stale_after_s": 600},
    "event_timeline": {
        "title": "Event timeline (observations, not instructions)",
        "file": "SYNTHETIC_event_timeline.jsonl", "kind": "jsonl"},
    "ch13_cycle_history": {
        "title": "Chapter 13 cycle history",
        "file": "SYNTHETIC_chapter13_cycle_history.jsonl", "kind": "jsonl"},
}

STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/static/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
    "/training": ("training.html", "text/html; charset=utf-8"),
}


def _inside(path, root):
    real = os.path.realpath(path)
    return os.path.commonpath([real, os.path.realpath(root)]) == os.path.realpath(root)


class Unreadable(Exception):
    """A file or its content cannot be used; the message is the reason shown to the operator."""


def _read_bytes(root, name):
    """Read a file by registry name from root only. Returns (bytes, mtime), or (None, None) if absent.

    Raises Unreadable (never anything else) for a symlink leaving root or an OS error on read."""
    if os.sep in name or "/" in name or name.startswith("."):
        raise Unreadable("refused: name outside registry: %r" % name)
    path = os.path.join(root, name)
    if not _inside(path, root):
        raise Unreadable("refused: path escapes its folder (symlink): %r" % name)
    if not os.path.isfile(path):
        return None, None
    try:
        with open(path, "rb") as fh:
            data = fh.read()
        return data, os.stat(path).st_mtime
    except OSError as exc:
        raise Unreadable("%s: %s" % (type(exc).__name__, exc.strerror or exc))


def _iso(epoch):
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(text):
    # fromisoformat, not strptime: strptime lazily imports _strptime from outside the console.
    if not isinstance(text, str):
        raise Unreadable("copy_time is not text: %r" % (text,))
    try:
        dt = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise Unreadable("copy_time is not an ISO-8601 date: %r" % text)
    if dt.tzinfo is None:
        raise Unreadable("copy_time has no time zone: %r" % text)
    return dt.timestamp()


def _manifest():
    """Return the manifest's copies dict, {} if the manifest is absent. Raises Unreadable."""
    data, _ = _read_bytes(FIXTURES_DIR, MANIFEST)
    if data is None:
        return {}
    try:
        doc = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise Unreadable("%s: %s" % (type(exc).__name__, exc))
    if not isinstance(doc, dict) or not isinstance(doc.get("copies"), dict):
        raise Unreadable("no 'copies' object")
    return doc["copies"]


def wilson(hits, n, z=1.96):
    if n <= 0:
        return None
    p = hits / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _summarise_fleet(rows, copy_epoch, now, stale_after_s):
    """Per-host summary. A host is stale when its newest sample is older than stale_after_s
    at the copy time OR against the clock now; a sample dated after the copy is unreadable."""
    hosts = {}
    for r in rows:
        h = r.get("host", "unknown")
        if not isinstance(r.get("host_ts"), (int, float)):
            raise Unreadable("host %r row without a numeric host_ts" % (h,))
        if h not in hosts or r["host_ts"] > hosts[h]["host_ts"]:
            hosts[h] = r
    out = []
    for h in sorted(hosts):
        r = hosts[h]
        cards = r.get("cards", [])
        if not isinstance(cards, list) or not all(isinstance(c, dict) for c in cards):
            raise Unreadable("host %r cards is not a list of objects" % (h,))
        age = round(copy_epoch - r["host_ts"], 1)
        age_now = round(now - r["host_ts"], 1)
        if age < 0:
            state = "%s: sample time after copy time" % UNREADABLE
        elif age > stale_after_s or age_now > stale_after_s:
            state = STALE
        else:
            state = OK

        def vals(key):
            return [c[key] for c in cards if isinstance(c.get(key), (int, float))]
        busy, temp, power = vals("busy_pct"), vals("temp_junction_c"), vals("power_w")
        out.append({
            "host": h, "last_sample": _iso(r["host_ts"]),
            "age_at_copy_s": age, "age_now_s": age_now, "state": state,
            "cards": len(cards),
            "mean_busy_pct": round(sum(busy) / len(busy), 1) if busy else NOT_AVAILABLE,
            "max_temp_junction_c": max(temp) if temp else NOT_AVAILABLE,
            "total_power_w": round(sum(power), 1) if power else NOT_AVAILABLE,
            "missing_fields": sum(len(c.get("missing", [])) for c in cards),
        })
    return {"hosts": out, "source_format": "logs/rig_gpu_recorder/*.jsonl (recorder output; no GPU reads here)"}


def _summarise_q4(data):
    # s150a (attack s148x A3): a non-finite count (null after the scrub) is that origin's 'not
    # available', never the panel's. A missing field is still a malformed file (s141a F-5: KeyError).
    for o in data.get("origins", []):
        n = o.get("n_draws", 0)
        for arm in ("incumbent", "challenger"):
            hits = o[arm + "_hits"]
            ok = all(isinstance(v, int) and not isinstance(v, bool) for v in (n, hits)) and 0 <= hits <= n and n > 0
            o[arm + "_rate"] = round(hits / n, 4) if ok else None
            o[arm + "_wilson95"] = wilson(hits, n) if ok else None
    k = data.get("pool_size_k")
    data["baseline_rate"] = luck_of(k)
    if isinstance(data.get("probability_history"), dict):
        _summarise_q4_probability(data["probability_history"])
    return data


# Quadrant 1 allow-list (O0 section 7: aggregate only). Anything else in the file is withheld;
# only the withheld field NAMES are reported, never their values (s141a, attack F-12).
Q1_TOP = ("label", "label_note", "pools", "synthetic_practice_landscape")
# s144a adds the pool-hit probability fields (one number per pool and per step, never contents).
Q1_POOL = ("pool_id", "arm", "pool_size_k", "outcome_state", "created",
           "pool_hit_probability", "calibration_state", "calibration_n")
Q1_IDENTITY = ("run_id", "experiment")
Q1_STEP = ("step", "pool_hit_probability")
# s145a adds practice_pool_size_k: one whole number, the size of the SYNTHETIC practice pool outlined
# on the landscape (synthetic practice stream only, never a production pool).
Q1_LANDSCAPE = ("label", "label_note", "quantity", "domain", "values", "practice_pool_size_k")

# s150a (attack s148x A5): the Q4 probability_history allow-list. Said, hit, pool size (the luck figure
# is derived from it), an id and a time per draw; the calibration state and count are kept because the
# calibration label must go everywhere the number goes (s144a). Nothing else is served.
Q4_HISTORY = ("label", "label_note", "pool_size_k", "calibration_state", "calibration_n", "entries")
Q4_ENTRY = ("draw_id", "time", "said", "hit")

# s150a (attack s148x A4): every allowed field accepts only its type. A scalar field takes only its
# scalar type (or null); a list or object in it, or a wrong scalar type, is withheld and named in
# withheld_fields. 'list' and 'object' fields are the structure the allow-list itself walks into.
FIELD_KIND = {
    "label": "text", "label_note": "text", "pools": "list", "synthetic_practice_landscape": "object",
    "pool_id": "text", "arm": "text", "pool_size_k": "int", "outcome_state": "text", "created": "text",
    "pool_hit_probability": "number", "calibration_state": "text", "calibration_n": "int",
    "identity": "object", "probability_steps": "list", "run_id": "text", "experiment": "text",
    "step": "text", "quantity": "text", "domain": "text", "values": "list", "practice_pool_size_k": "int",
    "entries": "list", "draw_id": "text", "time": "text", "said": "number", "hit": "bool",
}


def _kind_ok(kind, v):
    if kind == "list":
        return isinstance(v, list)
    if kind == "object":
        return isinstance(v, dict)
    if v is None:
        return True
    if isinstance(v, bool):
        return kind == "bool"
    return {"text": isinstance(v, str), "int": isinstance(v, int),
            "number": isinstance(v, (int, float))}.get(kind, False)


def _non_finite_to_none(obj, where, found):
    """s150a (attack s148x A1-A3): NaN, Infinity and -Infinity are not JSON. Each becomes null, so the
    figure it fed reads 'not available'; the field name (never a value) is recorded in found."""
    if isinstance(obj, float) and not math.isfinite(obj):
        found.add(where)
        return None
    if isinstance(obj, dict):
        return {k: _non_finite_to_none(v, "%s.%s" % (where, k) if where else str(k), found)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_non_finite_to_none(v, where + "[]", found) for v in obj]
    return obj

# s144a: 'chance this pool holds the next draw' (owner 2026-12-08 08:54, row B110). The label of
# how tested the number is goes everywhere the number goes; anything short of a calibrated state
# with a positive count of graded draws reads UNCALIBRATED.
UNCALIBRATED = "UNCALIBRATED estimate"


def _probability(v):
    """A usable probability in [0, 1], or None. bool, NaN and out-of-range values are not usable."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or not 0.0 <= v <= 1.0:
        return None
    return float(v)


def pct_text(p):
    """0.02 -> '2.0%', 0.1 -> '10.0%', 0.125 -> '12.5%'; None -> 'not available' (never 0%).

    One format on both sides of 10% (s150a, attack s148x A11): always one decimal place."""
    if p is None:
        return NOT_AVAILABLE
    s = "%.1f" % (p * 100.0)
    return s + "%"


def utc_epoch(text):
    """A 'created' time as UTC epoch seconds, or None if it is not ISO-8601 text with a time zone."""
    if not isinstance(text, str):
        return None
    try:
        dt = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return None if dt.tzinfo is None else dt.timestamp()


def luck_of(k):
    """The luck figure k/1000 for a pool of k, or None if k is not a positive whole number."""
    if isinstance(k, bool) or not isinstance(k, int) or not 0 < k <= 1000:
        return None
    return k / 1000.0


def points_text(diff):
    """Difference from luck in percentage points: +1.3 points, -0.2 points, 0.0 points."""
    if diff is None:
        return NOT_AVAILABLE
    s = "%+.1f" % (diff * 100.0)
    return ("0.0" if s in ("+0.0", "-0.0") else s) + " points"


def calibration_label(state, n):
    if state == "calibrated" and isinstance(n, int) and not isinstance(n, bool) and n > 0:
        return "calibrated on %d graded draws" % n
    return UNCALIBRATED


def probability_view(p_raw, k, cal_label):
    """The served figures for one estimate: percentage, luck figure, difference, calibration label."""
    p, luck = _probability(p_raw), luck_of(k)
    diff = round(p - luck, 6) if p is not None and luck is not None else None
    return {
        "pool_hit_probability_pct": pct_text(p),
        "luck_probability": luck,
        "luck_pct": pct_text(luck),
        "difference_vs_luck": diff,
        "difference_vs_luck_text": points_text(diff),
        "calibration_label": cal_label,
    }


def _summarise_q1_probability(data):
    pools = data.get("pools", [])
    newest = newest_t = None
    for pool in pools:
        k = pool.get("pool_size_k")
        cal = calibration_label(pool.get("calibration_state"), pool.get("calibration_n"))
        pool.update(probability_view(pool.get("pool_hit_probability"), k, cal))
        for s in pool.get("probability_steps", []):
            s.update(probability_view(s.get("pool_hit_probability"), k, cal))
        # s150a (attack s148x A7): newest by parsed UTC time, never by comparing text. A 'created' that
        # does not parse (or has no time zone, or is missing) is never newest.
        t = utc_epoch(pool.get("created"))
        if t is not None and (newest_t is None or t >= newest_t):
            newest, newest_t = pool, t
    data["newest_pool"] = None if newest is None else dict(
        {k: newest.get(k) for k in ("pool_id", "pool_size_k", "created", "pool_hit_probability_pct",
                                    "luck_pct", "difference_vs_luck_text", "calibration_label")},
        created_utc=_iso(newest_t))
    return data


# s145a: colour legend for the 000-999 landscape (owner 2026-12-08 09:10, row B110). The ticks run
# from the lowest to the highest value in the file, so the colour bar always matches the cells.
LEGEND_TICKS = 5
LANDSCAPE_COLUMNS = 50
LANDSCAPE_CELL_TEXT = ("One cell is one number from 000 to 999. A brighter cell means more "
                       "normalized support for that number in this synthetic practice landscape.")
LANDSCAPE_UNIT_TEXT = "normalized support (NOT a probability; calibration not established)"


def _summarise_q1_landscape(data):
    L = data.get("synthetic_practice_landscape")
    if not isinstance(L, dict):
        return data
    # s150a: a null cell (a non-finite number in the file) is that cell's 'not available' only; the
    # check below runs on the other cells, and a landscape with no finite cell is unreadable.
    raw = L.get("values")
    vals = [v for v in raw if v is not None] if isinstance(raw, list) else raw
    if (not isinstance(vals, list) or not vals or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or v != v for v in vals)):
        raise Unreadable("synthetic_practice_landscape.values is not a list of numbers")
    vals = raw
    good = [i for i, v in enumerate(vals) if v is not None]
    # Colour follows rank (the values are heavy-tailed; a straight min-max scale leaves almost every
    # cell dark). Tick i is the value at fraction i/(LEGEND_TICKS-1) of the sorted values, so the
    # first tick is the lowest value and the last the highest.
    srt = sorted(vals[i] for i in good)
    lo, hi = srt[0], srt[-1]
    ticks = [srt[round(i * (len(srt) - 1) / (LEGEND_TICKS - 1))] for i in range(LEGEND_TICKS)]
    rows = (len(vals) + LANDSCAPE_COLUMNS - 1) // LANDSCAPE_COLUMNS
    L["legend"] = {
        "min": lo, "max": hi, "ticks": ticks,
        "unit": LANDSCAPE_UNIT_TEXT,
        "scale": ("Colour follows rank: the darkest cell has the lowest value, the brightest the highest; "
                  "the ticks are the values at the lowest, a quarter of the way, the middle, three "
                  "quarters and the highest."),
        "cell": LANDSCAPE_CELL_TEXT,
        "columns": LANDSCAPE_COLUMNS, "rows": rows,
        "layout": ("Numbers run left to right, then top to bottom: each row holds %d numbers, the "
                   "label at the left of a row is its first number, the label above a column is "
                   "added to it. Point at or tap a cell to read its number and value."
                   % LANDSCAPE_COLUMNS),
        "not_available_cells": len(vals) - len(good),
        "not_available_text": ("%d cell(s) not available (no finite value in the file), drawn blank."
                               % (len(vals) - len(good)) if len(good) < len(vals) else None),
    }
    # s150a (attack s148x A12-ties): say how ties are ordered; never call an all-tied pool 'highest'.
    distinct = len(set(srt))
    all_tied = distinct == 1 and len(srt) > 1
    if all_tied:
        L["legend"]["ties"] = ("Every value is tied (%s): every cell has the same colour, and ties are "
                               "ordered by number (lowest number first)." % (lo,))
    elif distinct < len(srt):
        L["legend"]["ties"] = ("Some values tie: tied cells share one colour, and ties are ordered by "
                               "number (lowest number first).")
    else:
        L["legend"]["ties"] = None
    k = L.get("practice_pool_size_k")
    if isinstance(k, int) and not isinstance(k, bool) and 0 < k <= len(good):
        order = sorted(good, key=lambda i: (-vals[i], i))
        L["practice_pool_members"] = sorted(order[:k])
        if all_tied:
            L["legend"]["pool_marker"] = ("Outlined cell: one of the %d numbers in the SYNTHETIC practice "
                                          "pool. All values are tied, so these are simply the first %d "
                                          "numbers in number order." % (k, k))
        else:
            L["legend"]["pool_marker"] = ("Outlined cell: one of the %d numbers in the SYNTHETIC practice "
                                          "pool (the %d highest-support numbers here%s)."
                                          % (k, k, "; ties ordered by number" if distinct < len(srt) else ""))
    else:
        L["practice_pool_members"] = []
        L["legend"]["pool_marker"] = "Outlined cell: practice pool not available, no cell outlined."
    return data


def _summarise_q4_probability(h):
    """History line: what the percentage said each time vs whether the pool hit, with the luck line."""
    k = h.get("pool_size_k")
    cal = calibration_label(h.get("calibration_state"), h.get("calibration_n"))
    h["calibration_label"] = cal
    h["luck_probability"], h["luck_pct"] = luck_of(k), pct_text(luck_of(k))
    graded = hits = 0
    said = []
    for e in h.get("entries", []):
        e.update(probability_view(e.get("said"), k, cal))
        # s150a (attack s148x A6): the chart draws only what the server marks valid (0-1).
        e["said_valid"] = _probability(e.get("said")) is not None
        e["outcome"] = {True: "hit", False: "miss"}.get(e.get("hit"), "not graded")
        if e["outcome"] != "not graded":
            graded += 1
            hits += e["outcome"] == "hit"
            if _probability(e.get("said")) is not None:
                said.append(_probability(e.get("said")))
    h["graded_draws"], h["hits"] = graded, hits
    h["observed_hit_rate_pct"] = pct_text(hits / graded) if graded else NOT_AVAILABLE
    h["mean_said_pct"] = pct_text(sum(said) / len(said)) if said else NOT_AVAILABLE
    return h


def _picker(withheld):
    def pick(obj, keys, where):
        if not isinstance(obj, dict):
            raise Unreadable("%s is not an object" % where)
        withheld.update("%s.%s" % (where, k) for k in obj
                        if k not in keys or not _kind_ok(FIELD_KIND[k], obj[k]))
        return {k: obj[k] for k in keys if k in obj and _kind_ok(FIELD_KIND[k], obj[k])}
    return pick


def _allow_q4_history(data):
    """s150a (attack s148x A5): probability_history through its own allow-list."""
    withheld = set()
    h = data.get("probability_history")
    if h is None:
        return data, []
    if not isinstance(h, dict):
        data.pop("probability_history")
        return data, ["file.probability_history"]
    pick = _picker(withheld)
    out = pick(h, Q4_HISTORY, "probability_history")
    entries = []
    for e in out.get("entries", []):
        if isinstance(e, dict):
            entries.append(pick(e, Q4_ENTRY, "probability_history.entries[]"))
        else:
            withheld.add("probability_history.entries[]")
    out["entries"] = entries
    data["probability_history"] = out
    return data, sorted(withheld)


def _allow_q1(data):
    withheld = set()

    pick = _picker(withheld)
    out = pick(data, Q1_TOP, "file")
    pools = []
    for p in out.get("pools", []):
        if not isinstance(p, dict):
            withheld.add("pools[]")
            continue
        q = pick(p, Q1_POOL + ("identity", "probability_steps"), "pools[]")
        if "identity" in q:
            q["identity"] = pick(q["identity"], Q1_IDENTITY, "pools[].identity")
        if "probability_steps" in q:
            if any(not isinstance(s, dict) for s in q["probability_steps"]):
                withheld.add("pools[].probability_steps[]")
            q["probability_steps"] = [pick(s, Q1_STEP, "pools[].probability_steps[]")
                                      for s in q["probability_steps"] if isinstance(s, dict)]
        pools.append(q)
    out["pools"] = pools
    if "synthetic_practice_landscape" in out:
        out["synthetic_practice_landscape"] = pick(out["synthetic_practice_landscape"], Q1_LANDSCAPE,
                                                   "synthetic_practice_landscape")
    return out, sorted(withheld)


def _labelled(parsed, kind):
    """The SYNTHETIC check reads one exact field: label == "SYNTHETIC" (every row for jsonl)."""
    rows = [parsed] if kind == "json" else parsed
    return bool(rows) and all(isinstance(r, dict) and r.get("label") == SYNTHETIC for r in rows)


def build_panel(panel_id):
    spec = PANELS[panel_id]
    name = spec["file"]
    now = CLOCK()
    env = {
        "panel": panel_id, "title": spec["title"], "synthetic_label": SYNTHETIC_LABEL,
        "source_file": "observation_console/fixtures/" + name,
        "sha256": NOT_AVAILABLE, "sha256_at_copy": NOT_AVAILABLE, "copy_time": NOT_AVAILABLE,
        "file_mtime": NOT_AVAILABLE, "states": [], "data": None, "error": None,
    }

    def unreadable(reason):
        env["states"].append(UNREADABLE)
        env["error"] = reason
        env["data"] = None
        return env
    try:
        data, mtime = _read_bytes(FIXTURES_DIR, name)
    except Unreadable as exc:
        return unreadable("fixture unreadable: %s" % exc)
    if data is None:
        env["states"] = [NOT_AVAILABLE]
        return env
    env["sha256"] = hashlib.sha256(data).hexdigest()
    env["file_mtime"] = _iso(mtime)
    # Copy record: without one the data has no provenance and is not shown (attack F-6).
    try:
        entry = _manifest().get(name)
    except Unreadable as exc:
        return unreadable("copy manifest unreadable: %s" % exc)
    if entry is None:
        env["states"] = [NO_COPY_RECORD]
        return env
    if not isinstance(entry, dict) or not isinstance(entry.get("sha256_at_copy"), str):
        return unreadable("copy record malformed: no sha256_at_copy")
    env["sha256_at_copy"] = entry["sha256_at_copy"]
    env["copy_time"] = entry.get("copy_time", NOT_AVAILABLE)
    try:
        copy_epoch = _parse_iso(entry.get("copy_time"))
    except Unreadable as exc:
        return unreadable("copy record malformed: %s" % exc)
    if copy_epoch > now + CLOCK_SKEW_S:
        return unreadable("copy record malformed: copy_time is in the future")
    if entry["sha256_at_copy"] != env["sha256"]:
        env["states"].append(CHANGED)
    try:
        text = data.decode("utf-8")
        if spec["kind"] == "json":
            parsed = json.loads(text)
        else:
            parsed = [json.loads(line) for line in text.splitlines() if line.strip()]
    except (ValueError, UnicodeDecodeError) as exc:
        return unreadable("%s: %s" % (type(exc).__name__, exc))
    found = set()
    parsed = _non_finite_to_none(parsed, "", found)
    env["not_available_fields"] = sorted(found)
    if not _labelled(parsed, spec["kind"]):
        env["states"].append(UNLABELLED)
        return env
    copy_age = round(now - copy_epoch, 1)
    env["copy_age_now_s"] = copy_age
    stale_after = spec.get("stale_after_s", COPY_STALE_AFTER_S)
    if copy_age > stale_after:
        env["states"].append("%s (copy is %d s old)" % (STALE, copy_age))
    try:
        if panel_id == "fleet_strip":
            parsed = _summarise_fleet(parsed, copy_epoch, now, stale_after)
            n_bad = sum(1 for h in parsed["hosts"] if h["state"].startswith(UNREADABLE))
            if n_bad:
                env["states"].append("%s (%d of %d hosts: sample time after copy time)"
                                     % (UNREADABLE, n_bad, len(parsed["hosts"])))
            n_stale = sum(1 for h in parsed["hosts"] if h["state"] == STALE)
            if n_stale:
                env["states"].append("%s (%d of %d hosts)" % (STALE, n_stale, len(parsed["hosts"])))
        elif panel_id == "q4_learning_curves":
            parsed, env["withheld_fields"] = _allow_q4_history(parsed)
            parsed = _summarise_q4(parsed)
        elif panel_id == "q1_candidate_landscape":
            parsed, env["withheld_fields"] = _allow_q1(parsed)
            parsed = _summarise_q1_probability(parsed)
            parsed = _summarise_q1_landscape(parsed)
    except Unreadable as exc:
        return unreadable("content malformed: %s" % exc)
    except (KeyError, TypeError, AttributeError, ValueError, ZeroDivisionError) as exc:
        return unreadable("content malformed: %s: %s" % (type(exc).__name__, exc))
    if isinstance(parsed, dict) and parsed.get("development"):
        env["states"].append(DEVELOPMENT)
    if not env["states"]:
        env["states"] = [OK]
    env["data"] = parsed
    return env


# ------------------------------------------------------------ O2 historical observation cache
#
# Read-only, from --cache only. Contract: docs/research/console/O2_OBSERVATION_CONTRACT_v1.md. What a valid
# record is lives in o2_validate.py, which the extractor uses too. This file reads bytes, checks them against the
# cache manifest and asks o2_validate.verdict() once per record; the index and the detail route both use that answer.
# An excluded record is described by fixed reason codes and their fixed sentences ("reason"). "detail" may quote the
# value that failed: it is technical evidence, and the page shows it as such.

def _load_validator():
    """o2_validate.py from this folder, by path: the same file and the same module object as the extractor's."""
    mod = sys.modules.get("o2_validate")
    if mod is None:
        spec = importlib.util.spec_from_file_location("o2_validate", os.path.join(HERE, "o2_validate.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["o2_validate"] = mod
        spec.loader.exec_module(mod)
    return mod


o2v = _load_validator()

O2_CACHE_DIR = ""                        # set by main() or a test; empty means "no cache"
O2_MANIFEST = "cache_manifest.json"
O2_MANIFEST_SHA = "cache_manifest.json.sha256"
O2_COPY_RECEIPT = "copy_receipt.json"    # written by copy_to_ser8.sh after the copy; never part of a record
O2_MANIFEST_MAX_BYTES = 2 * 1024 * 1024
O2_RECEIPT_MAX_BYTES = 64 * 1024
O2_MAX_FILES = 5000
PRACTICE = "practice"                    # l191a: finished records of practice runs (ingest/import_practice.py)
PRACTICE_SCHEMA = "o2.practice.v1"
PRACTICE_KINDS = ("first", "retrain", "progress", "story")
# One record per cycle (l207a), released draw and training (l209a), read and checked when it is chosen: the key that names it.
PRACTICE_CHOSEN = {"attribution": "cycle", "draw": "name", "net": "name"}
PRACTICE_TRAININGS = ("first", "retrain")   # l234a: also asked for whole, when the fold with the training's history is opened
HISTORY_CLOSED = ("status", "reason", "source", "states", "every_round", "rounds_run", "rounds_recorded", "rounds_limit", "round_stride")
O2_HISTORICAL_FRESHNESS = "historical - an immutable completed record; freshness applies only to live channels"


def _o2_rel_parts(rel):
    """Split a cache-relative path; refuse anything but NAME or records/EXP/FAMILY.json."""
    if not isinstance(rel, str):
        raise Unreadable("refused: cache path is not text")
    parts = rel.split("/")
    if not all(o2v.NAME_RE.fullmatch(p) for p in parts):
        raise Unreadable("refused: cache path %r" % rel)
    if len(parts) == 1 or (len(parts) == 3 and parts[0] == "records" and parts[2].endswith(".json")):
        return parts
    raise Unreadable("refused: cache path %r is not records/<experiment>/<family>.json" % rel)


def _o2_read(rel, limit):
    """Read a cache file by relative path. (bytes, None) or (None, reason-if-absent). Raises Unreadable."""
    root = O2_CACHE_DIR
    parts = _o2_rel_parts(rel)
    path = os.path.join(root, *parts)
    for i in range(1, len(parts) + 1):
        if os.path.islink(os.path.join(root, *parts[:i])):
            raise Unreadable("refused: symlink in cache path %r" % rel)
    if not _inside(path, root):
        raise Unreadable("refused: path escapes the cache folder: %r" % rel)
    if not os.path.isfile(path):
        return None, "absent"
    try:
        size = os.stat(path).st_size
        if size > limit:
            raise Unreadable("refused: %s is %d bytes, over the %d-byte limit (contract rule 7)" % (rel, size, limit))
        with open(path, "rb") as fh:
            data = fh.read(limit + 1)
    except OSError as exc:
        raise Unreadable("%s: %s" % (type(exc).__name__, exc.strerror or exc))
    if len(data) > limit:
        raise Unreadable("refused: %s grew over the %d-byte limit while read" % (rel, limit))
    return data, None


def _o2_strict_json(data, what):
    try:
        return o2v.strict_json(data)
    except ValueError as exc:            # UnicodeDecodeError is a ValueError
        raise Unreadable("%s is not strict JSON: %s" % (what, exc))


def _o2_cache_size():
    """Total bytes of the historical cache (bounded walk). Raises Unreadable over the limits. The folder live/ at the top
    belongs to the Proxmox metric receiver, which has its own limits; it is not part of the cache and is not counted.
    The folder practice/ has its own list and the same limit (practice_view)."""
    total, n = 0, 0
    for d, dirs, files in os.walk(O2_CACHE_DIR, followlinks=False):
        if d == O2_CACHE_DIR:
            dirs[:] = [x for x in dirs if x not in ("live", PRACTICE)]
        for f in files:
            n += 1
            if n > O2_MAX_FILES:
                raise Unreadable("refused: more than %d files in the cache folder" % O2_MAX_FILES)
            try:
                total += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
            if total > o2v.CACHE_MAX_BYTES:
                raise Unreadable("refused: cache folder over %d bytes (contract rule 7)" % o2v.CACHE_MAX_BYTES)
    return total


def _o2_copied_at(verified_manifest_sha, built_at=None):
    """copied_at as a status block: only from a copy receipt that names this verified cache manifest."""
    try:
        data, _ = _o2_read(O2_COPY_RECEIPT, O2_RECEIPT_MAX_BYTES)
        if data is None:
            return {"value": None, "status": "not_recorded", "reason": "no copy_receipt.json in the cache folder"}
        return o2v.receipt_block(_o2_strict_json(data, O2_COPY_RECEIPT), verified_manifest_sha, built_at,
                                 datetime.datetime.fromtimestamp(CLOCK(), datetime.timezone.utc))
    except Unreadable as exc:
        return {"value": None, "status": "invalid", "reason": str(exc)}


def o2_load_cache():
    """Read and check the whole cache. Returns {"state", "error", "manifest", "copied_at", "trusted": {(e,f): rec},
    "listing": [...], "excluded": [...]}. Never raises for content problems; they become exclusions."""
    out = {"state": OK, "error": None, "manifest": {}, "trusted": {}, "listing": [], "excluded": [],
           "copied_at": {"value": None, "status": "not_recorded", "reason": "cache not available"}}
    if not O2_CACHE_DIR or not os.path.isdir(O2_CACHE_DIR):
        out["state"], out["error"] = NOT_AVAILABLE, "no cache folder (--cache)"
        return out
    try:
        total = _o2_cache_size()
        mdata, _ = _o2_read(O2_MANIFEST, O2_MANIFEST_MAX_BYTES)
        if mdata is None:
            raise Unreadable("cache_manifest.json absent")
        man = _o2_strict_json(mdata, O2_MANIFEST)
        if not (isinstance(man, dict) and man.get("schema_version") == o2v.SCHEMA
                and isinstance(man.get("records"), list)):
            raise Unreadable("cache_manifest.json is not an %s manifest" % o2v.SCHEMA)
    except Unreadable as exc:
        out["state"], out["error"] = UNREADABLE, str(exc)
        return out
    man_sha = hashlib.sha256(mdata).hexdigest()
    try:
        sdata, _ = _o2_read(O2_MANIFEST_SHA, 4096)
        words = sdata.decode("ascii", "replace").split() if sdata is not None else None
        man_problem = o2v.manifest_copy_problem(man_sha, (words or [""])[0] if words is not None else None)
    except Unreadable as exc:
        man_problem = "cache_manifest.json.sha256 unreadable: %s" % exc
    sm = man.get("source_manifest")
    out["manifest"] = {"sha256": man_sha, "verified": man_problem is None, "problem": man_problem or "",
                       "contract_version": str(man.get("contract_version", "")),
                       "built_at": str(man.get("built_at", "")), "builder": str(man.get("builder", "")),
                       "records_listed": len(man["records"]), "cache_bytes": total,
                       "source_manifest_sha256": str(sm.get("sha256", "")) if isinstance(sm, dict) else "",
                       "source_manifest_verified": o2v.source_manifest_problem(man) is None}
    out["copied_at"] = _o2_copied_at(None if man_problem else man_sha, man.get("built_at"))

    def exclude(rel, exp, fam, failed, rec=None):
        # failed: [o2v.failure(...), ...]. The two trust results stay separate booleans next to the failed checks, so a
        # reader never has to infer one from the other. A record that could not be read was never evaluated, so it
        # claims nothing.
        checks = sorted({c for c, _code, _d in failed})
        codes = list(dict.fromkeys(code for _c, code, _d in failed))
        sentences = [o2v.REASONS[code][1] for code in codes]
        cls = rec.get("classification") if isinstance(rec, dict) else None
        out["excluded"].append({
            "path": rel, "experiment_id": exp, "family": fam,
            "classification": cls if isinstance(cls, str) and cls in o2v.CLASSIFICATIONS else "", "trusted": False,
            "cache_verified": o2v.CHECK_CACHE not in checks,
            "original_verified": rec is not None and o2v.CHECK_ORIGINAL not in checks,
            "original_check": "evaluated" if rec is not None else "not evaluated: the record could not be read",
            "failed_checks": checks, "reason_codes": codes, "reasons": sentences, "reason": "; ".join(sentences),
            "detail": "; ".join("%s: %s" % (code, d) for _c, code, d in failed)})

    now = datetime.datetime.fromtimestamp(CLOCK(), datetime.timezone.utc)
    entries, counts = [], {}
    for ent in man["records"]:
        rel = ent.get("path") if isinstance(ent, dict) else None
        try:
            parts = _o2_rel_parts(rel)
            if len(parts) != 3:
                raise Unreadable("manifest entry %r is not a record path" % rel)
        except Unreadable as exc:
            exclude(str(rel), "", "", [o2v.failure("cache_path", exc)])
            continue
        if rel not in counts:
            entries.append((rel, parts[1], parts[2][:-len(".json")], ent))
        counts[rel] = counts.get(rel, 0) + 1

    for rel, exp, fam, ent in entries:
        failed = [o2v.failure("cache_manifest", man_problem)] if man_problem else []
        if counts[rel] > 1:
            exclude(rel, exp, fam, [o2v.failure("cache_listed_twice", "listed twice in cache_manifest.json")])
            continue
        try:
            data, _absent = _o2_read(rel, o2v.RECORD_MAX_BYTES)
            if data is None:
                raise Unreadable("listed but absent")
        except Unreadable as exc:
            exclude(rel, exp, fam, failed + [o2v.failure("cache_unreadable", exc)])
            continue
        sha = hashlib.sha256(data).hexdigest()
        changed = o2v.copy_problem(ent, sha, len(data))
        if changed:
            failed.append(o2v.failure("cache_changed", changed))
        try:
            rec = _o2_strict_json(data, rel)
        except Unreadable as exc:
            exclude(rel, exp, fam, failed + [o2v.failure("contract_json", exc)])
            continue
        try:
            failed = o2v.verdict(rec, exp, fam, man, failed, now)
        except Exception as exc:  # noqa: BLE001 - one record that cannot be checked is excluded; the rest still load
            exclude(rel, exp, fam, failed + [
                o2v.failure("uncheckable", "record could not be checked (%s: %s)" % (type(exc).__name__, exc))])
            continue
        if failed:
            exclude(rel, exp, fam, failed, rec)
            continue
        out["trusted"][(exp, fam)] = rec
        out["listing"].append({
            "path": rel, "experiment_id": exp, "family": fam, "classification": rec["classification"],
            "trusted": True, "cache_verified": True, "original_verified": True,
            "verdict": {"trusted": True, "contract_version": o2v.CONTRACT_VERSION, "experiment_id": exp,
                        "family": fam, "cache_generation": man_sha, "record_sha256": sha,
                        "checks": {c: True for c in (o2v.CHECK_VERSION, o2v.CHECK_CACHE, o2v.CHECK_CONTRACT,
                                                     o2v.CHECK_ORIGINAL, o2v.CHECK_IDENTITY)}},
            "code_label": rec["source_identity"]["code_label"], "run": rec["source_identity"]["run"]})
    # Files present but not listed are never served (no silent substitution, O2-D). A directory symlink is never
    # followed; it is named here too.
    rec_root = os.path.join(O2_CACHE_DIR, "records")
    if os.path.isdir(rec_root) and not os.path.islink(rec_root):
        for d, dirs, files in os.walk(rec_root, followlinks=False):
            for f in sorted(x for x in dirs if os.path.islink(os.path.join(d, x))) + sorted(files):
                rel = os.path.relpath(os.path.join(d, f), O2_CACHE_DIR).replace(os.sep, "/")
                if rel not in counts:
                    exclude(rel, "", "", [o2v.failure(
                        "cache_not_listed", "present in the cache but not listed in cache_manifest.json")])
    out["listing"].sort(key=lambda r: (r["experiment_id"], r["family"]))
    return out


def o2_index():
    st = o2_load_cache()
    return {"classification": "historical", "freshness": O2_HISTORICAL_FRESHNESS,
            "states": [st["state"]], "error": st["error"] or "",
            "cache_manifest": st["manifest"], "copied_at": st["copied_at"], "read_at": _iso(CLOCK()),
            "trust_rule": "a record is shown only if every check in its verdict passed: record_version, "
                          "cache_verified, contract, original_verified and identity_consistent. Every other record "
                          "is in the excluded list with fixed reason sentences; its detail field may quote the "
                          "value that failed, as technical evidence",
            "records": st["listing"], "excluded": st["excluded"]}


def o2_record(experiment_id, family):
    """(http code, body). The verdict is the index's own: same loader, same checks. An excluded record returns its
    reasons only, never its data (O2-D)."""
    if not (o2v.NAME_RE.fullmatch(experiment_id or "") and o2v.NAME_RE.fullmatch(family or "")):
        return 404, {"error": "unknown record", "states": [NOT_AVAILABLE]}
    st = o2_load_cache()
    if st["state"] != OK:
        return 200, {"states": [st["state"]], "error": st["error"], "record": None}

    def mine(rows):
        return [r for r in rows if r["experiment_id"] == experiment_id and r["family"] == family]
    ex = mine(st["excluded"])
    if ex:
        return 200, {"states": ["excluded"], "trusted": False, "excluded": ex[0], "record": None}
    listed = mine(st["listing"])
    if listed:
        return 200, {"states": [OK], "classification": "historical", "freshness": O2_HISTORICAL_FRESHNESS,
                     "trusted": True, "cache_verified": True, "original_verified": True,
                     "verdict": listed[0]["verdict"], "copied_at": st["copied_at"],
                     "read_at": _iso(CLOCK()), "record": st["trusted"][(experiment_id, family)]}
    return 404, {"error": "unknown record", "states": [NOT_AVAILABLE]}


def _practice_read(rel, left):
    """A file of practice/, read once; at most `left` bytes. Raises Unreadable."""
    path = O2_CACHE_DIR
    for part in [PRACTICE] + rel.split("/"):
        path = os.path.join(path, part)
        if not o2v.NAME_RE.fullmatch(part) or os.path.islink(path):
            raise Unreadable("refused: %r is not a plain path" % rel)
    try:
        with open(path, "rb") as fh:
            data = fh.read(left + 1)
    except OSError as exc:
        raise Unreadable("%s: %s" % (rel, exc.strerror or exc))
    if len(data) > left:
        raise Unreadable("%s is over the size limit (contract rule 7)" % rel)
    return data


def _practice_pools(progress):
    """The pool figures through the existing display functions. Real grades hold no estimated chance."""
    for pool in progress.get("pools", []):
        k = pool.get("k")
        pool["estimate"] = dict(probability_view(None, k, "no calibration exists for these pools"),
                                pool_hit_probability_pct="Candidate ranking — probability calibration pending")
        entries = [{"draw_id": e.get("draw_id"), "said": None, "hit": e.get("hit")} for e in pool.pop("entries", [])]
        both = pool.get("control") or {}
        for p in pool.get("parts", []) + [both[who] for who in ("tfm", "random") if who in both]:
            p.update({n + "_pct": pct_text(_probability(p.get(n))) for n in ("hit_rate", "chance", "odds")})
        whole = (pool.get("parts") or [{}])[0]       # "all draws": chance from the different numbers each pool holds
        pool["history"] = dict(_summarise_q4_probability({"pool_size_k": k, "entries": entries}), real_grades=True,
                               luck_probability=_probability(whole.get("chance")), luck_pct=whole.get("chance_pct"))


def _practice_list():
    """(the fingerprints of the practice records as [sha256, path], the list's own sha256). Raises Unreadable."""
    sums = _practice_read("SHA256SUMS", O2_MANIFEST_MAX_BYTES)
    try:
        listed = [line.split("  ", 1) for line in sums.decode("utf-8").splitlines()]
    except UnicodeDecodeError as exc:
        raise Unreadable(str(exc))
    if not listed or any(len(x) != 2 or not o2v.HEX64_RE.fullmatch(x[0]) for x in listed):
        raise Unreadable("practice/SHA256SUMS is not a list of fingerprints")
    if len(listed) > O2_MAX_FILES:
        raise Unreadable("refused: more than %d practice files" % O2_MAX_FILES)
    return listed, hashlib.sha256(sums).hexdigest()


def _practice_landscape(rec):
    """The 000-999 map of one released draw for the page's heatMap(): colour by rank, outline from the sealed pools."""
    sealed = {k: list(dict.fromkeys(p["pool"])) for k, p in rec["pools"].items()}
    ranking, largest = rec["ranking"], max(sealed, key=int)
    full = ranking.get("status") == "recorded"
    if full and any(ranking["order"][:len(v)] != v for v in sealed.values()):
        raise Unreadable("the ranking of %s does not begin with its sealed pools" % rec["name"])
    order = ranking["order"] if full else sealed[largest]
    values = [None] * 1000 if not full else [-(len(order) + 1)] * 1000    # numbers that no survivor named share the last place
    for place, number in enumerate(order, 1):
        values[number] = -place
    out = _summarise_q1_landscape({"synthetic_practice_landscape": {"values": values}})["synthetic_practice_landscape"]
    lg, shared = out["legend"], 1000 - len(order)
    lg.update(ticks=["rank %d" % -t for t in lg["ticks"]], unit="rank (1 is first). Candidate ranking — probability calibration pending",
              cell="One cell is one number from 000 to 999. A brighter cell means a better rank: a survivor higher in the model's order named it.",
              ties="The %d numbers that no survivor named share the last place and one colour." % shared if full and shared else None,
              not_available_text=None if full else "%d numbers are drawn blank: outside the sealed pool of %s, and no ranking of them is recorded."
              % (shared, largest))
    out["members"] = {k: sorted(v) for k, v in sealed.items()}
    out["markers"] = {k: "Outlined cell: one of the %d different numbers of the sealed pool of %s." % (len(v), k) for k, v in sealed.items()}
    return out


def practice_record(kind, experiment, name):
    """(status, body): one record that is read only when it is chosen, if it matches the import's list."""
    rel = "%s/%s.json" % (experiment, name if kind != "attribution" else "attribution-" + name)
    try:
        if not O2_CACHE_DIR:
            raise Unreadable("no records imported")
        sha = {path: sha for sha, path in _practice_list()[0]}.get(rel)
        if kind not in PRACTICE_CHOSEN and not (kind in PRACTICE_TRAININGS and name.split("-")[0] == kind) or sha is None:
            return 404, {"error": "no %s record of this name was imported" % kind, "states": [NOT_AVAILABLE]}
        data = _practice_read(rel, o2v.RECORD_MAX_BYTES)
        if hashlib.sha256(data).hexdigest() != sha:
            raise Unreadable("%s does not match its fingerprint" % rel)
        rec = _o2_strict_json(data, rel)
        if not (isinstance(rec, dict) and rec.get("schema") == PRACTICE_SCHEMA and rec.get("class") == "synthetic" and
                (rec.get("kind"), rec.get("experiment"), rec.get(PRACTICE_CHOSEN[kind]) if kind in PRACTICE_CHOSEN else
                 "retrain-%s" % rec.get("id") if kind == "retrain" else kind) == (kind, experiment, name)):
            raise Unreadable("%s is not the %s record of this name" % (rel, kind))
        more = {"landscape": _practice_landscape(rec)} if kind == "draw" else {}
    except Unreadable as exc:
        return 200, {"states": [UNREADABLE], "record": None, "error": str(exc)}
    return 200, dict(more, states=[OK], record=rec, sha256=sha)


def practice_attribution(experiment, cycle):
    """(status, body): what the model of one cycle leaned on (l207a)."""
    return practice_record("attribution", experiment, cycle)


def practice_view():
    """Every practice record that matches the list made at its import; the others by name. Never raises for content."""
    out = {"states": [OK], "class": "synthetic", "words": "synthetic practice draws", "experiments": [], "excluded": [],
           "list": {}, "read_at": _iso(CLOCK())}
    if not O2_CACHE_DIR or not os.path.isdir(os.path.join(O2_CACHE_DIR, PRACTICE)):
        return dict(out, states=[NOT_AVAILABLE], error="no records imported")
    try:
        listed, sums_sha = _practice_list()
    except Unreadable as exc:
        return dict(out, states=[UNREADABLE], error=str(exc))
    out["list"] = {"sha256": sums_sha, "files": len(listed)}
    left, by_exp = o2v.CACHE_MAX_BYTES, {}
    for sha, rel in listed:
        try:
            if rel.split("/")[-1].startswith(tuple(k + "-" for k in PRACTICE_CHOSEN)):   # only counted here (practice_record)
                left -= os.path.getsize(os.path.join(O2_CACHE_DIR, PRACTICE, rel))
                continue
            data = _practice_read(rel, min(left, o2v.RECORD_MAX_BYTES))
            left -= len(data)
            if hashlib.sha256(data).hexdigest() != sha:
                raise Unreadable("%s does not match its fingerprint" % rel)
            if rel.count("/") != 1:
                out["list"]["sources_sha256"] = sha
                continue
            rec = _o2_strict_json(data, rel)
            if not (isinstance(rec, dict) and rec.get("schema") == PRACTICE_SCHEMA and rec.get("class") == "synthetic"
                    and rec.get("kind") in PRACTICE_KINDS and rec.get("experiment") == rel.split("/")[0]):
                raise Unreadable("%s is not a practice record of this experiment" % rel)
            if rec["kind"] == "progress":
                _practice_pools(rec)
            if rec["kind"] == "story":                                  # the page shows no source; the list keeps them
                rec["sources"] = len(rec["sources"])
            for f in rec["training"]["families"] if rec["kind"] in PRACTICE_TRAININGS else ():
                if f.get("training_history"):                           # the page asks for the rest when the fold is opened
                    f["training_history"] = {k: v for k, v in f["training_history"].items() if k in HISTORY_CLOSED}
        except (Unreadable, OSError) as exc:
            out["excluded"].append({"path": rel, "reason": str(exc)})
            continue
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            out["excluded"].append({"path": rel, "reason": "damaged: %s: %s" % (type(exc).__name__, exc)})
            continue
        exp = by_exp.setdefault(rec["experiment"], {"id": rec["experiment"], "first": None, "progress": None, "story": None, "retrains": []})
        if rec["kind"] == "retrain":
            exp["retrains"].append(rec)
        else:
            exp[rec["kind"]] = rec
    for exp in by_exp.values():
        exp["retrains"].sort(key=lambda r: str(r.get("ended_at")))
    out["experiments"] = [by_exp[k] for k in sorted(by_exp)]
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "TFMObservationConsoleO1"

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; connect-src 'self'; img-src 'self' data:")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        # Strict JSON only (s150a, attack s148x A1): a non-finite number that reached here is null.
        self._send(code, json.dumps(_non_finite_to_none(obj, "", set()), indent=1,
                                    allow_nan=False).encode("utf-8"), "application/json")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in STATIC_FILES:
            fname, ctype = STATIC_FILES[path]
            try:
                data, _ = _read_bytes(STATIC_DIR, fname)
            except Unreadable:
                data = None
            if data is None:
                return self._send(404, b"not available", "text/plain")
            return self._send(200, data, ctype)
        if path == "/api/panels":
            return self._json(200, {"synthetic_label": SYNTHETIC_LABEL,
                                    "panels": [{"panel": k, "title": v["title"]} for k, v in PANELS.items()]})
        if path.startswith("/api/panel/"):
            pid = path[len("/api/panel/"):]
            if pid not in PANELS:
                return self._json(404, {"error": "unknown panel", "states": [NOT_AVAILABLE]})
            try:
                env = build_panel(pid)
            except Exception as exc:  # last guard: one bad panel never drops the connection
                env = {"panel": pid, "title": PANELS[pid]["title"], "synthetic_label": SYNTHETIC_LABEL,
                       "states": [UNREADABLE], "data": None,
                       "error": "internal error: %s: %s" % (type(exc).__name__, exc)}
            return self._json(200, env)
        if path == "/api/o2/index":
            try:
                return self._json(200, o2_index())
            except Exception as exc:  # last guard: a bad cache never drops the O1 panels
                return self._json(200, {"states": [UNREADABLE], "error": "internal error: %s: %s" % (
                    type(exc).__name__, exc), "records": [], "excluded": []})
        if path == "/api/o2/practice":
            try:
                return self._json(200, practice_view())
            except Exception as exc:  # last guard: bad practice records never drop the older ones
                return self._json(200, {"states": [UNREADABLE], "experiments": [], "excluded": [],
                                        "error": "internal error: %s: %s" % (type(exc).__name__, exc)})
        if path.startswith("/api/o2/practice/"):         # <kind>/<experiment>/<name>
            bits = path[len("/api/o2/practice/"):].split("/")
            try:
                code, body = practice_record(*bits) if len(bits) == 3 else (404, {"error": "unknown record"})
            except Exception as exc:
                code, body = 200, {"states": [UNREADABLE], "record": None,
                                   "error": "internal error: %s: %s" % (type(exc).__name__, exc)}
            return self._json(code, body)
        if path.startswith("/api/o2/record/"):
            bits = path[len("/api/o2/record/"):].split("/")
            if len(bits) != 2:
                return self._json(404, {"error": "unknown record", "states": [NOT_AVAILABLE]})
            try:
                code, body = o2_record(bits[0], bits[1])
            except Exception as exc:
                code, body = 200, {"states": [UNREADABLE], "record": None,
                                   "error": "internal error: %s: %s" % (type(exc).__name__, exc)}
            return self._json(code, body)
        return self._send(404, b"not available", "text/plain")


def make_server(port):
    return ThreadingHTTPServer((BIND_HOST, port), Handler)


def main(argv=None):
    ap = argparse.ArgumentParser(description="TFM Observation Console O1 (offline, SYNTHETIC fixtures)")
    ap.add_argument("--port", type=int, default=7690)
    ap.add_argument("--cache", default="~/tfm_observation_cache",
                    help="O2 historical source: the only folder the O2 routes read (default ~/tfm_observation_cache)")
    args = ap.parse_args(argv)
    global O2_CACHE_DIR
    O2_CACHE_DIR = os.path.expanduser(args.cache)
    srv = make_server(args.port)
    host, port = srv.server_address[:2]
    print("Observation Console O1 (SYNTHETIC fixtures) on http://%s:%d/" % (host, port), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
