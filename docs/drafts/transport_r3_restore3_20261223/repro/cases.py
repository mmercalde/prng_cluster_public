"""s695a: faults run as added rows through the runners, one process at a time. Round 2's runner gets the ones nobody had run there (and the two time-limit faults again); this package's gets all.
Adapted from s684a's extras.py. argv: SCRATCH (holds r2, new, recorded.py, extra2.py)"""
import re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
S = Path(sys.argv[1]); sys.path.insert(0, str(S)); sys.argv = ["x", str(S), str(S/"w")]
import recorded as r
ns = {}; exec((S/"extra2.py").read_text().split("\nJ = ")[0], ns); n = ns["n"]; N = r.N
C = "            sock.connect(sa)\n"; NF = "    if not finished:\n"; T1 = "                sock.settimeout(timeout)\n"; WR = "                    kwargs[\"suppress_ragged_eofs\"] = False\n"
def at(place, ind, *st): return (place, place + "".join(ind + s + "\n" for s in st))
LOCK = ("_l = threading.Lock(); _l.__enter__(); _tm = threading.Timer(2.0, _l.release); _tm.daemon = True; _tm.start()", "with _l: pass")
LOOP = (f"for _i in range({n}): pass",); OS = ("__import__('os').system('sleep 2')",)
a, b = " " * 12, " " * 8
new_ones = [("socket limit 2 s too long in _connect_with_timeout", (T1, T1.replace("(timeout)", "(timeout + 2.0)"))), ("socket limit raised 2 s just before the handshake", (WR, WR + "                    args[0].settimeout(timeout_seconds + 2.0)\n")),
 ("socket limit None in _connect_with_timeout", (T1, T1.replace("(timeout)", "(None)"))), ("socket limit None just before the handshake", (WR, WR + "                    args[0].settimeout(None)\n")),
 ("before the handshake: 'with lock:'", at(C, a, *LOCK)), ("after a cut-off lookup: 'with lock:'", at(NF, b, *LOCK)),
 ("before the handshake: a loop that reads no clock", at(C, a, *LOOP)), ("after a cut-off lookup: a loop that reads no clock", at(NF, b, *LOOP)),
 ("before the handshake: os.system", at(C, a, *OS)), ("after a cut-off lookup: os.system", at(NF, b, *OS))]
VIA = "            data = reader_fn(size)\n        except (TimeoutError, socket.timeout):\n            if not capped:\n                raise\n            timed_out_capped = True\n"
RIN = "            n = self._fp.readinto(buffer)\n        except (TimeoutError, socket.timeout):\n            del buffer\n            if not capped:\n                raise\n            timed_out_capped = True\n"
up = lambda t: t.replace("timed_out_capped = True", "raise SendDeadlineExceeded()")
old = [("s579a own a", (VIA, up(VIA))), ("s579a own b", (RIN, up(RIN))),
 ("s579a own c", ("    if step1_path != path:\n", "    if step1_path != path and '%5c' not in path.lower():\n")),
 ("s579a own d", ("        step1_path = _robotparser_step1(path)\n    except ValueError:\n        return False\n    if step1_path != path:\n", "        _p = path[:path.find('%') + 3] if '%' in path else path\n        step1_path = _robotparser_step1(_p)\n    except ValueError:\n        return False\n    if step1_path != _p:\n"))] + ns["F"]
for t, F in (("r2", new_ones), ("new", new_ones + old)):
    d = Path(tempfile.mkdtemp(dir=S/"w")); (d/"utils").mkdir(); (d/"tests").mkdir(); t0 = time.time()
    for x in (S/t/"tests").glob(N+"*.py"): shutil.copy(x, d/"tests")
    src = (S/t/"utils/scraper_fetch_transport.py").read_text(); (d/"utils/scraper_fetch_transport.py").write_text(src); rows = ""
    for name, f in F:
        if isinstance(f, list):
            i, j = src.index(f[0][0]), src.index(f[1][0])+len(f[1][0]); o = w = src[i:j]
            for x, y in f: assert w.count(x) == 1, name; w = w.replace(x, y)
        else: o, w = f
        assert src.count(o) == 1, name; compile(src.replace(o, w), name, "exec"); rows += f"\n    ({name!r}, 'transport', {o!r}, {w!r}),"
    m = d/"tests"/f"{N}_mutants.py"; s = m.read_text(); e = "\n)\n\n\ndef _load_test_module"; assert s.count(e) == 1; m.write_text(s.replace(e, rows + e))
    last = int(re.search(r"<= (\d+)", subprocess.run([sys.executable, str(m), "--mutants", "9999", "9999"], capture_output=True, text=True).stderr)[1])
    p = subprocess.Popen([sys.executable, str(m), "--mutants", str(last-len(F)+1), str(last)], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for l in p.stdout: print(f"{t}: {l.rstrip()}", flush=True)
    print(f"{t}: rc={p.wait()} {time.time()-t0:.0f} s", flush=True); shutil.rmtree(d)
