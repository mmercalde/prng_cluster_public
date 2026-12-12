import sys; s=open(sys.argv[1]).read()
a='    elif s is not None and not ("incomplete" in s and "restore_error" in s and not s["models"]):'
assert s.count(a)==1
s=s.replace(a,'    elif s is not None:').replace("sys.path.insert(0, str(Path(__file__).resolve().parents[4]))",f"sys.path.insert(0, {sys.argv[2]!r})")
s=s.replace('                    table[key] += 1','                    table[key] += 1\n                    if "before any child" in b: print("OLDJUDGE", op, mode, o.get("raised"), sorted(o["canon"]), SC in o["canon"], (o["summary"] or {}).get("restore_error",{}).get("stage"), o["exits"], flush=True)')
open('/tmp/s272a/h_old.py','w').write(s)
