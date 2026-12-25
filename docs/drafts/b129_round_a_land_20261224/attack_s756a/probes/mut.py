"""write fault <name> into $S/mut (exact strings from faults_mine.py)"""
import re, sys
from pathlib import Path
src = (Path(__file__).parent / "faults_mine.py").read_text()
ns = {}; exec(src[src.index("COND = "):src.index("gates = [")], ns)
S = Path(open("/tmp/s756a_path").read().strip()); clean = (S / "new/agents/watcher_agent.py").read_text()
old, new = next((o, n) for name, o, n in ns["F"] if name.split()[0] == sys.argv[1])
assert clean.count(old) == 1
(S / "mut/agents/watcher_agent.py").write_text(clean.replace(old, new))
