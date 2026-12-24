#!/usr/bin/env python3
"""probe_s701a.py MAIN_TREE R4B_TREE PACKAGE_TREE : zero bytes and glued lines, the reply reader alone (stub ssh, synthetic data).
Uses UNIT and read1 of attack/reader_s691a.py. Prints; asserts nothing. Nothing here measures hit rate."""
import sys, os
from pathlib import Path
trees = dict(zip(("main", "r4b", "package"), sys.argv[1:4]))
src = Path(os.path.expanduser("~/s701a_inputs/attack/reader_s691a.py")).read_text().split("POOL =")[0]
sys.argv = ["x", trees["r4b"], trees["package"]]
exec(src)
P, R, E = b"S109F_SHA ", b"S109F_READY\n", b"S109F_END\n"
L = lambda d, n: P + d.encode() + b" " + n.encode() + b"\n"
s, h, o = SRC, HOLD, OTHER
full = R + L(s, TN) + L(h, HN) + E; ofull = R + L(o, TN) + L(h, HN) + E
def ins(b): return [b[:i] + b"\0" + b[i:] for i in range(len(b) + 1)]
C = {
 "right, complete, one zero byte added at every place of the reply": (ins(full), 0),
 "other draws, complete, one zero byte added at every place": (ins(ofull), 0),
 "other draws, whole line then break, one zero byte added at every place": (ins(R + L(o, TN)), 255),
 "other draws, cut after 30, one zero byte added at every place": (ins(R + P + o[:30].encode()), 255),
 "other draws, complete, zero byte IN PLACE OF each hash character": ([R + P + o[:i].encode() + b"\0" + o[i+1:].encode() + b" " + TN.encode() + b"\n" + L(h, HN) + E for i in range(64)], 0),
 "other draws cut after 30, zero byte in place of the line end before the line": ([R[:-1] + b"\0" + P + o[:30].encode()], 255),
 "other draws cut after 30, zero byte in place of the space after the marker": ([R + b"S109F_SHA\0" + o[:30].encode()], 255),
 "other draws WHOLE, zero byte in place of the line end before the line": ([R[:-1] + b"\0" + L(o, TN)], 255),
 "other draws WHOLE, zero byte in place of the space after the marker": ([R + b"S109F_SHA\0" + o.encode() + b" " + TN.encode() + b"\n"], 255),
 "right, cut after 30, then a zero byte": ([R + P + s[:30].encode() + b"\0"], 255),
 "right cut after 30, no zero byte": ([R + P + s[:30].encode()], 255),
 "login text holding 64 hex, marker not at its start, before a right complete reply": ([b"motd " + o.encode() + b"\n" + full], 0),
 "the same after the first line": ([R + b"motd " + o.encode() + b"\n" + full[len(R):]], 0),
 "right whole hash behind a damaged marker, complete": ([R + b"S109F_SHX " + s.encode() + b" " + TN.encode() + b"\n" + L(h, HN) + E], 0),
 "glued: READY and other draws whole on one line": ([R[:-1] + b" " + L(o, TN)], 255),
 "glued: READY and 30 characters of other draws": ([R[:-1] + b" " + P + o[:30].encode()], 255),
}
import collections
for k, (reps, rc) in C.items():
    print("==", k, f"(ssh exit {rc}, {len(reps)} replies)")
    for t, d in trees.items():
        for sc in (S2, S3): print(f"   {t:8} {sc[:9]:9}", dict(collections.Counter(read1(Path(d), sc, reps, rc))))
