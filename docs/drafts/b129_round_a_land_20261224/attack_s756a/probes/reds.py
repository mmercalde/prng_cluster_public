"""names and failure text (the E lines and the FAILED summary, per test) of two pytest logs, volatile parts removed"""
import re, sys
def load(p):
    s = open(p, errors="replace").read()
    s = re.sub(r"/tmp/s756a\.\w+/(old|new)", "<TREE>", s); s = re.sub(r"/tmp/s756a\.\w+/tmp/pt", "<PT>", s)
    s = re.sub(r"agents[./]watcher_agent(\.py)?:\d+", "watcher:<L>", s)
    s = re.sub(r"\b[0-9a-f]{16,64}\b", "<H>", s); s = re.sub(r"\d{4}-\d\d-\d\d[T ][\d:.]+", "<T>", s)
    s = re.sub(r"\b\d{5,}(:\d+)?\b", "<N>", s); s = re.sub(r"0x[0-9a-f]+", "<P>", s)
    out, cur = {}, None
    for l in s.split("= FAILURES =")[1].splitlines():
        m = re.match(r"^_{3,} (.+?) _{3,}$", l)
        if m: cur = m.group(1); out[cur] = []
        elif l.startswith("E ") and cur: out[cur].append(l)
    return out
for f in ("attack5_s211a", "attack6_s220a"):
    a, b = (load(f"{sys.argv[1]}/suite_{t}_{f}.txt") for t in ("old", "new"))
    diff = [k for k in a if a[k] != b.get(k)]
    print(f, len(a), len(b), "same names", set(a) == set(b), "| different text:", len(diff))
    for k in diff: print("  ", k); [print("     old", x[:260], "\n     new", y[:260]) for x, y in zip(a[k], b[k]) if x != y]
