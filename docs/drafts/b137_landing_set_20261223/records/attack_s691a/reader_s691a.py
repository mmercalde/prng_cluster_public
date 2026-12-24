#!/usr/bin/env python3
"""reader_s691a.py -- [s691a] the reply reader alone, cut out of the shipped scripts; ssh is a stub, all data synthetic.
Nothing here measures hit rate.   python3 -B reader_s691a.py R4B_TREE PACKAGE_TREE     (prints; asserts nothing)
Damage to ONE hash field: a character replaced, inserted or removed at every position, in a line that arrives whole and in one that breaks off."""
import collections, hashlib, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
OLD, NEW = map(Path, sys.argv[1:3])
S2, S3 = "run_scorer_meta_optimizer.sh", "run_step3_full_scoring.sh"
TN, HN = "train_history.json", "holdout_history.json"
SRC, HOLD, OTHER = (hashlib.sha256(x).hexdigest() for x in (b"train", b"holdout", b"other"))
UNIT = r'''%s
%s
_ramdisk_recheck_probe() { :; }
ssh() { cat "$F"; return "$RC"; }
declare -A _RC_WANT=([train_history.json]=%s [holdout_history.json]=%s)
for ((i=0;i<N;i++)); do F=$D/$i; echo "## $i"; x=$(_ramdisk_recheck_node rigA /d train_history.json holdout_history.json) || :; echo "$x"; done
'''
def read1(tree, script, reps, rc, loc="C.UTF-8"):
    fn = re.search(r"^_ramdisk_recheck_node\(\) \{\n.*?^\}\n", (tree / script).read_text(), re.M | re.S).group(0)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        for i, r in enumerate(reps): (Path(d) / str(i)).write_bytes(r)
        opts = "set -euo pipefail" if script == S2 else "set -e"
        p = subprocess.run(["bash", "-c", UNIT % (opts, fn, SRC, HOLD)], capture_output=True,
                           env=dict(os.environ, D=d, N=str(len(reps)), RC=str(rc), LC_ALL=loc))
    assert p.returncode == 0, p.stderr[-400:]
    parts = re.split(r"^## \d+\n", p.stdout.decode("utf-8", "replace"), flags=re.M)[1:]
    assert len(parts) == len(reps)
    return ["pass" if not x.strip() else "STOP" if ": sha256 " in x else "no_answer" if x.startswith("UNAVAILABLE:") else "gone" for x in parts]
POOL = ThreadPoolExecutor(8)
def read(tree, script, reps, rc, loc):
    """the same, in chunks of 60 replies side by side; order kept"""
    fs = [POOL.submit(read1, tree, script, reps[i:i+60], rc, loc) for i in range(0, len(reps), 60)]
    return lambda: [x for f in fs for x in f.result()]
P, R, E = b"S109F_SHA ", b"S109F_READY\n", b"S109F_END\n"
L = lambda d, n: P + d.encode() + b" " + n.encode() + b"\n"
def tab(title, cases, trees=(("package", NEW),)):
    """cases: {name: (reply, rc)}"""
    print("==", title)
    for tn, t in trees:
        for rc in sorted({c[1] for c in cases.values()}):
            ks = [k for k in cases if cases[k][1] == rc]; reps = [cases[k][0] for k in ks]
            res = {(s, l): read(t, s, reps, rc, l) for s in (S2, S3) for l in ("C.UTF-8", "C")}; res = {k: f() for k, f in res.items()}
            v = next(iter(res.values())); same = all(x == v for x in res.values())
            by = collections.defaultdict(list)
            for k, x in zip(ks, v): by[x].append(k)
            print(f" {tn}, ssh exit {rc}: {dict((x, len(k)) for x, k in by.items())}; both scripts and both locales the same: {same}")
            for x, k in by.items():
                if x != "STOP": print(f"   {x}: " + (", ".join(map(str, k)) if len(k) <= 14 else ", ".join(map(str, k[:10])) + f", ... ({len(k)})"))
BY = {"space": b" ", "LF": b"\n", "tab": b"\t", "CR": b"\r", "NUL": b"\0", "?": b"?", "*": b"*", "g": b"g", "0xff": b"\xff", "0xe2": b"\xe2", "A": b"A", "0": b"0"}
def damaged(d):
    b = d.encode()
    for p in range(64):
        for n, c in BY.items():
            if b[p:p+1] != c: yield f"{n} for char {p+1}", b[:p] + c + b[p+1:]
        yield f"char {p+1} missing", b[:p] + b[p+1:]
        if d[p].upper() != d[p]: yield f"char {p+1} upper case", b[:p] + d[p].upper().encode() + b[p+1:]
    for p in range(65):
        for n, c in BY.items(): yield f"{n} inserted before char {p+1}", b[:p] + c + b[p:]
    yield "all upper case", d.upper().encode()
    yield "second hash after it", b + b" " + OTHER.encode()
    yield "right hash after it", b + b" " + SRC.encode()
    yield "second hash glued", b + OTHER.encode()
rest = L(HOLD, HN) + E
for what, d in (("right", SRC), ("other", OTHER)):
    dm = list(damaged(d)); nm = b" " + TN.encode() + b"\n"
    tab(f"B1a {what} draws, train field damaged, line arrives whole, then the reply breaks off", {k: (R + P + x + nm, 255) for k, x in dm}, (("r4b", OLD), ("package", NEW)))
    tab(f"B1b {what} draws, train field damaged, the reply is COMPLETE", {k: (R + P + x + nm + rest, 0) for k, x in dm}, (("r4b", OLD), ("package", NEW)))
dm = list(damaged(HOLD))
tab("B1c the same for the holdout field, complete", {k: (R + L(SRC, TN) + P + x + b" " + HN.encode() + b"\n" + E, 0) for k, x in dm})
tab("B1d the same for the holdout field, breaks off", {k: (R + L(SRC, TN) + P + x + b" " + HN.encode() + b"\n", 255) for k, x in dm})
def cutdm(d):
    b = d.encode()
    for k in (1, 2, 30, 63):
        for n, c in BY.items(): yield f"{k} chars then {n} as the last byte", b[:k] + c
        for n, c in BY.items(): yield f"{k} chars, {n} inserted before the last", b[:k-1] + c + b[k-1:k]
tab("B1e right draws, field damaged AND the reply breaks off inside it ('0' may be the right next character)", {k: (R + P + x, 255) for k, x in cutdm(SRC)})
o = OTHER.encode(); X = o[:30]; clean = R + L(SRC, TN) + rest
tab("B1f damage next to the field, other draws", {
 "space before the hash turned into LF, hash whole": (R + b"S109F_SHA\n" + o + b" " + TN.encode() + b"\n", 255),
 "space before the hash turned into LF, cut after 30": (R + b"S109F_SHA\n" + X, 255),
 "space before the hash turned into tab, cut after 30": (R + b"S109F_SHA\t" + X, 255),
 "space before the hash turned into tab, hash whole": (R + b"S109F_SHA\t" + o + b"\n", 255),
 "LF before the line turned into a space, cut after 30": (R[:-1] + b" " + P + X, 255),
 "LF before the line turned into a space, hash whole": (R[:-1] + b" " + L(OTHER, TN), 255),
 "marker damaged, cut after 30": (R + b"S109F_SHX " + X, 255),
 "two spaces before the hash, cut after 30": (R + P + b" " + X, 255),
 "file name damaged to @": (R + P + o + b" @\n", 255), "file name damaged to *": (R + P + o + b" *\n", 255),
 "file name damaged to @, then the rest": (R + P + o + b" @\n" + rest, 0)})
tab("B2 text before the probe's first line, other draws in the reply", {
 "text SHA is my name, then other draws whole, complete": (P + b"is my name\n" + R + L(OTHER, TN) + rest, 0),
 "text SHA is my name, then other draws cut at 30": (P + b"is my name\n" + R + P + X, 255),
 "text MISSING x, other draws cut at 30": (b"S109F_MISSING x\n" + R + P + X, 255),
 "text right train line, then other draws, complete": (L(SRC, TN) + R + L(OTHER, TN) + rest, 0),
 "text right train line, then other draws cut at 30": (L(SRC, TN) + R + P + X, 255),
 "text right train line, then a space in the field": (L(SRC, TN) + R + P + b" " + o[1:] + b" " + TN.encode() + b"\n" + rest, 0),
 "text other draws whole, then all right": (L(OTHER, TN) + clean, 0),
 "text S109F_READY, then SHA short, READY, right": (R + P + b"is my name\n" + clean, 0),
 "first line glued to a text without LF, damaged field": (b"motd: " + R + P + X, 255),
 "first line with CR, damaged field": (b"S109F_READY\r\n" + P + X, 255),
 "first line cut off, damaged field": (P + X, 255),
 "first line damaged, damaged field, complete": (b"S109F_REA?Y\n" + P + X + b"\n" + rest, 0),
 "NOREADY, damaged field": (b"S109F_NOREADY\n" + P + X, 255),
 "damaged field BEFORE the first line (30 other), then right, complete": (P + X + b"\n" + clean, 0),
 "damaged field BEFORE the first line (30 other), then cut": (P + X + b"\n" + R, 255),
 "text right train line, then MISSING train": (L(SRC, TN) + R + b"S109F_MISSING " + TN.encode() + b"\n" + rest, 0)}, (("r4b", OLD), ("package", NEW)))
M = b"<s672a:end>"
tab("the builder's end mark inside the reply, other draws / right", {
 "mark after 30 right chars, LF, then other draws whole": (R + P + SRC[:30].encode() + M + b"\n" + L(OTHER, TN), 255),
 "mark after 30 right chars, LF, then the rest": (R + P + SRC[:30].encode() + M + b"\n" + rest, 0),
 "mark after 30 right chars and a break": (R + P + SRC[:30].encode() + M, 255)})
