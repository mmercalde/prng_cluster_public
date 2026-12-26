#!/usr/bin/env python3
"""Fill the open marks of page_with_marks.md from the finished second practice run (s880a).

Usage: python3 -I fill_run_end.py --run FOLDER --log FILE --out NEWFILE [--end-line N]
FOLDER is the console's final import `practice_second` (first.json, progress.json, five retrain-*.json); FILE the final
practice_second.out. Prints each mark it fills. What the page already says (retrains 1 to 4, the first four parts, the sums)
is worked out again and must be there word for word. A missing or differing record: it stops and writes nothing.
The end is the log's line "10 of 10, ...: done". If the log words its end otherwise, --end-line names the line's number.
Standard library only."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--run", required=True, type=Path)
ap.add_argument("--log", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--end-line", type=int)
a = ap.parse_args()
FAMILIES, POOLS, PLAYED = ("neural_net", "catboost", "lightgbm", "xgboost"), (20, 100, 300), 300
DAYS = {"Fri": "Friday 2026-12-25", "Sat": "Saturday 2026-12-26"}
FIRST_PLAYED = "2024-07-20"


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    if not path.is_file():
        stop(f"missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def when(line):
    m = re.match(r"\[(Fri|Sat) (\d+:\d\d [AP]M)\] ", line)
    return m.groups() if m else stop(f"no Friday or Saturday time in the log line {line[:80]!r}")


def shown(value):
    return "not recorded" if value is None else str(value)


page = (Path(__file__).resolve().parent / "page_with_marks.md").read_text(encoding="utf-8")
if not a.log.is_file():
    stop(f"missing: {a.log}")
log = a.log.read_text(encoding="utf-8").split("\n")
progress, first = load(a.run / "progress.json"), load(a.run / "first.json")

# 1. The run is over.
if progress.get("draws_graded") != PLAYED:
    stop(f"{progress.get('draws_graded')} draws graded in progress.json, want {PLAYED}")
if not any(f"draw {PLAYED} of {PLAYED} graded and released" in line for line in log):
    stop(f"the log has no line 'draw {PLAYED} of {PLAYED} graded and released'")
if a.end_line:
    if not 0 < a.end_line <= len(log):
        stop("--end-line is not a line of the log")
    ends = [log[a.end_line - 1]]
else:
    ends = [line for line in log if re.match(r"\[\w+ [^\]]+\] 10 of 10, .*: done\b", line)]
if len(ends) != 1:
    stop(f"{len(ends)} log lines '10 of 10, ...: done', want 1; see --end-line")
day, clock = when(ends[0])
marks = {"END": f"{DAYS[day]}, {clock}"}

# 2. The retrains, their trainings, the parts between them.
listed = progress.get("retrains") or []
if [r["number"] for r in listed] != [1, 2, 3, 4, 5]:
    stop(f"retrains in progress.json: {[r['number'] for r in listed]}, want 1 to 5")
known, trainings = [], []


def training_row(name, training):
    scores = {f["family"]: f["score"].get("value") for f in training["families"]}
    if set(scores) != set(FAMILIES) or not training.get("winner"):
        stop(f"the training '{name}' has not four families and a winner")
    cells = [shown(None) if scores[f] is None else f"{scores[f]:.5f}" for f in FAMILIES]
    return f"| {name} | {training['winner']} | " + " | ".join(cells) + " |"


known.append(training_row("first", first.get("training", first)))
for item in listed:
    n, path = item["number"], a.run / f"retrain-{item['id']}.json"
    r = load(path)
    begin = [line for line in log if f"] RETRAIN {n} begins after draw {item['after_draw']} of {PLAYED}" in line]
    end = [line for line in log if f"] RETRAIN {n}: " in line]
    if len(begin) != 1 or len(end) != 1:
        stop(f"retrain {n}: {len(begin)} begin and {len(end)} end lines in the log, want 1 and 1")
    if r["reason"] not in end[0]:
        print(f"LOOK: retrain {n}: the log words the reason otherwise: {end[0]}")
    pairs = []
    for k in POOLS:
        h = (r.get("hits") or {}).get(str(k)) or {}
        if h.get("draws") not in (None, 300):
            stop(f"retrain {n}: judged on {h['draws']} draws, want 300")
        pairs.append(f"{shown(h.get('new'))} / {shown(h.get('live'))}")
    decision = r["answer"] + (", live" if r["live"] and r["answer"] == "accepted" else "" if r["live"] else ", not live")
    if "|" in r["reason"] or "|" in decision:
        stop(f"retrain {n}: a table sign in its reason or answer")
    row = (f"| {n} | {item['after_draw']} ({r['draw'].replace(':', ' ')}) | {' '.join(when(begin[0]))} | {' '.join(when(end[0]))} | "
           + " | ".join(pairs) + f' | {decision} | "{r["reason"]}" |')
    file_row = f"| retrain {n}, `{path.name}` | `{sha(path)}` |"
    older = PLAYED - item["after_draw"]
    if r["compared"] and (r["judged"] != 300 or r["judged_from"][0] >= FIRST_PLAYED):
        stop(f"retrain {n}: judged {r['judged']} draws from {r['judged_from']}, not as the page counts them")
    if n < 5:
        known += [row, file_row, training_row(f"retrain {n}", r["training"])]
        if older != (249, 198, 147, 96)[n - 1]:
            stop(f"retrain {n}: {older} held-back draws before the first played one, not the page's number")
    else:
        marks |= {"RETRAIN5_ROW": row, "RETRAIN5_FILE_ROW": file_row, "TRAINING5_ROW": training_row("retrain 5", r["training"]),
                  "RETRAIN5_EXCHANGED": f"judged the same way, {older} of 300 draws" if r["compared"] else "no comparison was made for it"}

pools = {p["k"]: p["parts"] for p in progress["pools"]}
if set(pools) != set(POOLS) or any(len(parts) != 7 for parts in pools.values()):
    stop("progress.json has not three pools with 'all draws' and six parts each")
names = ["all", "start to retrain 1"] + [f"retrain {n} to retrain {n + 1}" for n in range(1, 5)] + ["retrain 5 to the end"]
edges = [0] + [r["after_draw"] for r in listed] + [PLAYED]
draws = [PLAYED] + [edges[i + 1] - edges[i] for i in range(6)]
rows = []
for i, name in enumerate(names):
    parts = [pools[k][i] for k in POOLS]
    if any(part["graded"] != draws[i] for part in parts):
        stop(f"part '{name}': graded {[part['graded'] for part in parts]}, want {draws[i]}")
    rows.append(f"| {name} | {draws[i]} | " + " | ".join(str(part["hits"]) for part in parts) + " |")
for k in POOLS:
    if sum(part["hits"] for part in pools[k][1:]) != pools[k][0]["hits"]:
        stop(f"the parts of the pool of {k} do not add up")
known += rows[1:5]
marks |= {"PART5_ROW": rows[5], "PART6_ROW": rows[6], "ALL_ROW": rows[0].replace("| all |", "| **all draws** |")}

# 3. The sums, the check of what the page says already, the marks.
known.append(f"| `first.json` | `{sha(a.run / 'first.json')}` |")
marks |= {"LOG_SHA": sha(a.log), "PROGRESS_SHA": sha(a.run / "progress.json")}
for line in known:
    if page.count(line + "\n") != 1:
        stop(f"the page does not say what the record says: {line}")
for what in ("left_out", "refused_requests", "waiting_requests"):
    if progress.get(what):
        print(f"LOOK, not on the page: {what} in progress.json: {json.dumps(progress[what])[:400]}")
for name, value in marks.items():
    if page.count(f"@{name}@") != 1:
        stop(f"mark @{name}@ stands {page.count(f'@{name}@')} times in the page, want 1")
    page = page.replace(f"@{name}@", value)
if re.search(r"@[A-Z0-9_]+@", page):
    stop(f"open marks: {re.findall(r'@[A-Z0-9_]+@', page)}")
with open(a.out, "x", encoding="utf-8") as f:
    f.write(page)
for name, value in marks.items():
    print(f"filled {name}: {value}")
print(f"written: {a.out}; {len(marks)} marks filled, 0 open; sha256 {sha(a.out)}")
