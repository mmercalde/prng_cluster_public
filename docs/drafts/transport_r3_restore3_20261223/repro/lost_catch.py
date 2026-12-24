"""s695a: main's lookup test alone, with the second restoration's test file and with this one, on the unchanged transport and on each planted time-limit fault. One process at a time.
argv: SCRATCH (holds new/ and tests_restore2/)"""
import shutil, subprocess, sys, tempfile
from pathlib import Path
S = Path(sys.argv[1]); N = "test_scraper_fetch_transport"; M = "utils/scraper_fetch_transport.py"
T1 = "                sock.settimeout(timeout)\n"; WR = '                    kwargs["suppress_ragged_eofs"] = False\n'
B = "                    args[0].settimeout(%s)\n"
F = {"unchanged transport": None, "+2 s in _connect_with_timeout": (T1, T1.replace("(timeout)", "(timeout + 2.0)")), "+2 s just before the handshake": (WR, WR + B % "timeout_seconds + 2.0"),
     "no limit in _connect_with_timeout": (T1, T1.replace("(timeout)", "(None)")), "no limit just before the handshake": (WR, WR + B % "None")}
for tests in ("tests_restore2", "new/tests"):
    for n, f in F.items():
        d = Path(tempfile.mkdtemp(dir=S/"w")); shutil.copytree(S/"new/utils", d/"utils"); (d/"tests").mkdir(); shutil.copy(S/tests/f"{N}.py", d/"tests")
        s = (d/M).read_text()
        if f: assert s.count(f[0]) == 1; (d/M).write_text(s.replace(*f))
        r = subprocess.run([sys.executable, f"tests/{N}.py", "TestRound3FixesAndRules.test_r3_g1_bounded_name_lookup"], cwd=d, capture_output=True, text=True, timeout=60)
        e = r.stderr.splitlines(); print(f"[{tests}] [{n}] rc={r.returncode} {e[-1]} | " + " ".join(x for x in e if x.startswith(("AssertionError", "FAIL:", "ERROR:"))), flush=True); shutil.rmtree(d)
