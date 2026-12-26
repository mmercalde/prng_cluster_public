#!/usr/bin/env python3
"""Wording of six places in five records, documents set 2 (s861a).

    python3 -I wording_edit.py ROOT

ROOT is the full path of the staging folder that holds docs/. Each file is named with its sha256 before, the
places (byte offset, bytes taken out, text put in) and its sha256 after. All five are checked before the first
is written; a file with another sha256 stops the script. The sixth file, the to-do, is in todo_edit_docs2.py.
"""
import hashlib, os, sys

EDITS = [
    ('docs/TFM_SESSION_HANDOFF_20261120.md',
     '4ef64024227686a5e4f329031ee645c8683a7154a212b2dcda02d2fabcb78c6e',
     [(1107, 33, 'started\n ')],
     '328586cf66455d6fd9b964b96767cc16be50287abd396e09646452c502039e33'),
    ('docs/TFM_SESSION_HANDOFF_20261205_ADDENDUM_15.md',
     '8a40a80d34e348bc2106f06bd02182d47c89b04f9606e01e5dc57f5cda1053a7',
     [(11597, 90, 'of the restart is not in the logs')],
     '7ed3449b3042fb16b15ed4dcd69dc8439c1cede636e7d1f590fb9ca1d73d5234'),
    ('docs/TFM_HANDOFF_ARCHIVE_20261211_20261219.md',
     '301770e37c6844d74c689df95b200c94a8e691364f6a029125903fa0cbaf9567',
     [(343759, 12, 'restart'), (359975, 12, 'Restart')],
     '6be7989a00f6a64dfc7dad8d7226990a949da0913657d640a7f39cb5f1ad7a4f'),
    ('docs/drafts/item7_v1/READY_STEP2_RECHECK_INPUTS_20261205.md',
     '3f03eeb791bab879d7a1f01409726beb90634da91df2ebd6331806224a9c92bb',
     [(225, 10, 'restarted')],
     '85cb741bc08532e2f1710c926d4941fbfe7f03f64e1b2bef58d54060f16be3f0'),
    ('docs/drafts/step2_repair_v1/READY_STEP2_WIRING_20261124.md',
     '64f14f29b023e04e9437fc9298e88a73066892a8bec47dde9444505cde72d455',
     [(24705, 11, 'restart')],
     'e6904e7399c0cbd64357b711dab7c0972ef74d901aabc04cb839e9c47e98ad4f'),
]


def stop(why):
    sys.exit("STOP, nothing written: " + why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


if len(sys.argv) != 2 or not sys.argv[1].startswith("/") or os.path.realpath(sys.argv[1]) in ("/", os.path.realpath(os.path.expanduser("~"))):
    stop("one full path is needed, not / and not the home folder itself")
new = {}
for path, before, places, after in EDITS:
    full = os.path.join(sys.argv[1], path)
    if not os.path.isfile(full) or os.path.islink(full):
        stop(f"not an ordinary file: {full}")
    with open(full, "rb") as f:
        data = f.read()
    if sha(data) != before:
        stop(f"{path} is not the file this edit was made for")
    for at, length, text in sorted(places, reverse=True):
        data = data[:at] + text.encode() + data[at + length:]
    if sha(data) != after:
        stop(f"{path} would not have the sha256 named here")
    new[full] = data
for full, data in new.items():
    with open(full, "wb") as f:
        f.write(data)
    print("written:", full)
