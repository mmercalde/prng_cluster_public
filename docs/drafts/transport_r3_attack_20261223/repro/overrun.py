"""Item 5: transport faults that return late. Run every suite's CHILD on the changed module, R2 forms against R3 forms, plus s565a."""
from lib import *
R2 = Path(os.environ["S645_R2"])
W = "    finished = lookup_done.wait(timeout=remaining_lookup)\n"
FAULTS = [("none", None, None),
 ("sleep 2 s after the lookup wait ran out", W, W + "    if not finished:\n        time.sleep(2.0)\n"),
 ("second wait of 2 s after the first ran out", W, "    finished = lookup_done.wait(timeout=remaining_lookup) or lookup_done.wait(timeout=2.0)\n"),
 ("lookup wait 2 s too long (stated)", W, W.replace("remaining_lookup)", "remaining_lookup + 2.0)")),
 ("sleep 2 s on every timeout (handshake, read)", "            error_cls = SendTimeout\n", "            time.sleep(2.0)\n            error_cls = SendTimeout\n"),
 ("sleep 2 s when a read passes the deadline", "        except SendDeadlineExceeded:\n            chunks.clear()\n", "        except SendDeadlineExceeded:\n            time.sleep(2.0)\n            chunks.clear()\n"),
]
def go(tree, fault, suite):
    def f():
        d = copy(tree); m = d/"utils/scraper_fetch_transport.py"
        if fault[1]: sub(m, fault[1], fault[2])
        if suite == "s565a":
            rc, o, e = run(d, "TestG1LookupGuards", file="s565a", env={"FT_TRANSPORT_PATH": str(m)}); return f"rc={rc} {e.splitlines()[-1]}" + "".join("\n" + l for l in e.splitlines() if l.startswith(("FAIL:", "ERROR:")))
        rc, o, e = run(d, "--child-suite", suite, "--mutant-id", "0"); return f"rc={rc} {o[-230:]}"
    return f
pool([(f"{lab} | {ft[0]} | {s}", go(t, ft, s)) for ft in FAULTS for s in ("main", "s536a", "s545a", "s553a", "s565a") for lab, t in (("R2", R2), ("R3", TREE))], 12)
