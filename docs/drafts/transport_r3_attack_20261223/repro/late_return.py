"""Item 5, through the real runner: transports that return 2 s late, added as rows 68-70. R2's runner against R3's; plus all other s565a classes."""
from lib import *
R2 = Path(os.environ["S645_R2"])
Z = '__import__("time").sleep(2.0)'
HAND = ("            error_cls = SendTimeout\n", f"            {Z}\n            error_cls = SendTimeout\n")
READ = ("        except SendDeadlineExceeded:\n            chunks.clear()\n", f"        except SendDeadlineExceeded:\n            {Z}\n            chunks.clear()\n")
BODY = ("            err = error_cls()\n", f"            if headers_received and error_cls is SendDeadlineExceeded:\n                {Z}\n            err = error_cls()\n")
FA = [("handshake timeout reported 2 s late", HAND), ("every deadline stop reported 2 s late", READ), ("body deadline stop reported 2 s late", BODY)]
def row(tree, name, f):
    def g():
        d = copy(tree); m = d/"tests"/F["mut"]; a = "\n)\n\n\ndef _load_test_module"
        sub(m, a, f"\n    ({name!r}, 'transport', {f[0]!r}, {f[1]!r}),{a}")
        n = "68" if tree == TREE else "67"
        rc, o, e = run(d, "--mutants", n, n); return f"rc={rc} {o.splitlines()[-1]} {e[-200:]}"
    return g
def rest(name, f):
    def g():
        d = copy(); m = d/"utils/scraper_fetch_transport.py"; sub(m, *f)
        rc, o, e = run(d, "TestG1LookupGuards", "TestG2Paths", file="s565a", env={"FT_TRANSPORT_PATH": str(m)})
        return f"rc={rc} {e.splitlines()[-1]}" + "".join("\n" + l for l in e.splitlines() if l.startswith(("FAIL:", "ERROR:")))
    return g
pool([(f"{lab} runner | {n}", row(t, n, f)) for n, f in FA for lab, t in (("R2", R2), ("R3", TREE))] + [(f"R3 s565a, G1 and G2 classes | {n}", rest(n, f)) for n, f in FA], 9)
