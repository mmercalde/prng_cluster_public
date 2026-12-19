"""s408a probe (no injection): how often does a record version that was
snapshotted BEFORE the reaper's final CLOSED version land AFTER it?

`Allocation.queue_record` reads `_final_record_queued` and takes its snapshot
under the lock, releases the lock, and only then submits the write
(`_submit_record`). The reaper sets the flag and submits the final version in
the same way. A caller whose snapshot was taken just before the flag was set,
but whose submit comes after the reaper's, queues a non-final version BEHIND the
final one: the record file then ends on that version, not on CLOSED, while the
close report says `final_record: written, state CLOSED, sha256 <final>`.

The racing caller here is a second thread calling `queue_record` in a loop, as
Step 1's main thread does (TRIAL_RESULT, INGEST, ...) while the observer thread
handles a cancel. Nothing is patched, slowed or hooked.

usage: python probe_f4_race.py <runs> <tmp dir> [switch interval s]
(the optional third argument sets sys.setswitchinterval: a scheduler setting,
not a change to the code under test)
prints one line per disagreement and a final "DISAGREE n of m".
"""
import hashlib
import json
import os
import shutil
import sys
import threading

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tests"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import miner.allocation as A                       # noqa: E402
from test_u34b_allocation import _alloc             # noqa: E402


def one(tmp):
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    a = _alloc(tmp, reaper_deadline_s=5.0)
    a.open(workers=[])
    stop = threading.Event()

    def hammer():
        while not stop.is_set() and not a._final_record_queued:
            a.queue_record("RACE")

    t = threading.Thread(target=hammer, daemon=True)
    t.start()
    a.begin_close("probe_cancel")
    a.join_close()
    stop.set()
    t.join(5)
    out = a.close()
    with open(os.path.join(a.record_dir, A.RECORD_FILE), "rb") as f:
        raw = f.read()
    rec = json.loads(raw)
    with open(os.path.join(a.record_dir, A.CLOSE_REPORT_FILE), "rb") as f:
        rep = json.loads(f.read())
    fr = rep.get("final_record", {})
    agree = (rec.get("label") == "CLOSED" and rec.get("state") == A.ALLOC_CLOSED
             and fr.get("written") is True
             and fr.get("sha256") == hashlib.sha256(raw).hexdigest())
    return agree, rec.get("label"), rec.get("state"), fr, out.get("close_report")


def main():
    n = int(sys.argv[1])
    base = sys.argv[2]
    if len(sys.argv) > 3:
        sys.setswitchinterval(float(sys.argv[3]))
    bad = 0
    for i in range(n):
        agree, label, state, fr, cr = one(os.path.join(base, f"r{i}"))
        if not agree:
            bad += 1
            print(f"run {i}: file label={label} state={state}; report final_record="
                  f"{fr}; close_report={cr}", flush=True)
    print(f"DISAGREE {bad} of {n}")


if __name__ == "__main__":
    main()
