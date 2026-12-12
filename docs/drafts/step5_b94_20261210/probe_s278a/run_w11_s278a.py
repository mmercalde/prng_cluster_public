"""[s278a] Run walk-forward self-test gate W11 alone, unmodified, on the tree given.
usage: run_w11_s278a.py <tree> <new base dir>
Calls the self-test's own w11_wrappers(base, A) with the self-test's own defaults
(caps_without_rev = its pinned revision, caps_with_root = default_caps_with_root()).
Nothing of section W or G is run, so none of their fits or fixtures is needed (W11 uses none).
A thread samples this process's descendants every 0.05 s for the process limit."""
import importlib.util, os, sys, threading, time, types
from pathlib import Path
sys.dont_write_bytecode = True
tree, base = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
base.mkdir(parents=True)
f = tree / "scripts/diagnostics/e2e_walk_forward_selftest.py"
sys.path.insert(0, str(f.parent))
spec = importlib.util.spec_from_file_location("wf_selftest", f)
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
assert T.WT == tree, T.WT
peak, stop = [0, []], threading.Event()
def meter():
    while not stop.is_set():
        kids, cmd = {}, {}
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    s = open(f"/proc/{d}/stat").read(); pp = int(s[s.rindex(")") + 2:].split()[1])
                    kids.setdefault(pp, []).append(int(d)); cmd[int(d)] = open(f"/proc/{d}/comm").read().strip()
                except (OSError, ValueError): pass
        todo, seen = [os.getpid()], []
        while todo:
            p = todo.pop(); seen.append(cmd.get(p, "?")); todo += kids.get(p, [])
        if len(seen) > peak[0]: peak[:] = [len(seen), seen]
        time.sleep(0.05)
t = threading.Thread(target=meter, daemon=True); t.start()
A = types.SimpleNamespace(caps_without_rev=T.CAPS_WITHOUT_REV, caps_with_root=str(T.default_caps_with_root()))
print("tree", tree); print("selftest sha256", T.sha(f)); print("shim sha256", T.sha(T.SHIM)); print("module5 sha256", T.sha(T.MODULE5))
print("without", A.caps_without_rev, "with", A.caps_with_root, flush=True)
t0 = time.time(); T.w11_wrappers(base, A); stop.set(); t.join()
n = sum(ok for _, ok in T.RESULTS)
print(f"W11: {n}/{len(T.RESULTS)} gates pass, {time.time()-t0:.1f} s; peak processes incl. this one {peak[0]} {peak[1]}")
sys.exit(n != len(T.RESULTS))
