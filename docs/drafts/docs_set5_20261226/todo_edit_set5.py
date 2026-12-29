#!/usr/bin/env python3
"""The whole to-do edit of documents set 5: the launcher's todo_edit_docs5.py, then the finisher's notes for row B196 and one sentence in the top line."""
import argparse, os, subprocess, sys, tempfile
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("source"); ap.add_argument("out")
ap.add_argument("--prev", required=True); ap.add_argument("--date", required=True); ap.add_argument("--final", action="store_true")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
REC = " Record `docs/drafts/docs_set5_20261226/READY_docs5.md`."
ADD = " Row B196 noted twice, and Team Beta's texts 58 to 69 recorded in `docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md` (finisher)."
with tempfile.TemporaryDirectory() as t:
    one, two = os.path.join(t, "one"), os.path.join(t, "two")
    subprocess.run([sys.executable, "-I", os.path.join(here, "todo_edit_docs5.py"), a.source, one, "--prev", a.prev, "--date", a.date], check=True)
    subprocess.run([sys.executable, "-I", os.path.join(here, "todo_edit_b196_notes.py"), one, two], check=True)
    lines = open(two, encoding="utf-8").read().split("\n")
i = [n for n, l in enumerate(lines[:30]) if l.startswith(f"**Brought current {a.date} at this commit**")]
if len(i) != 1 or lines[i[0]].count(REC) != 1:
    sys.exit("STOP, nothing written: the top line is not as it was")
lines[i[0]] = lines[i[0]].replace(REC, ADD + REC)
with open(a.out, "x", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("top line: one sentence added")
