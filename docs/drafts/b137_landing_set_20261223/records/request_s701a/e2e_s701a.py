#!/usr/bin/env python3
"""e2e_s701a.py TREE -- [s701a: s691a's script plus four zero-byte replies] full Step 3 runs (real shell, stub ssh and scp, CPU worker, synthetic data). Nothing measures hit rate."""
import os, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
TREE = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(TREE / "tests"))
import test_b137_fix_r4 as R4
EDIT = r'''
import os, sys
n, bad = sys.argv[1], os.environ["Q6_BAD"].encode()
L = sys.stdin.buffer.read().splitlines(); good = L[1].split(b" ")[1]; full = b"\n".join(L) + b"\n"
P = b"S109F_SHA "; T = b" train_history.json\n"; R = L[0] + b"\n"; rest = b"\n".join(L[2:]) + b"\n"
o = {"nul_ins_complete": R + P + good[:30] + b"\0" + good[30:] + T + rest,
 "nul_for_char_complete": R + P + good[:30] + b"\0" + good[31:] + T + rest,
 "nul_last_cut": R + P + good[:30] + b"\0",
 "tab_other": R + P + b"\t" + bad[1:] + T, "missing_other": R + P + bad[1:] + T, "extra_other": R + P + b" " + bad + T,
 "upper_right": R + P + good.upper() + T, "second_hash": R + P + good + b" " + bad + T,
 "space_other": R + P + b" " + bad[1:] + T, "lf_other": R + P + b"\n" + bad[1:] + T,
 "lf_right_last": R + P + good[:30] + b"\n",
 "text_then_space_other": P + b"is my name\n" + R + P + b" " + bad[1:] + T,
 "text_then_other30": P + b"is my name\n" + R + P + bad[:30],
 "early_other30": P + bad[:30] + b"\n" + R, "glued_other30": R[:-1] + b" " + P + bad[:30], "tag_other30": R + b"S109F_SHX " + bad[:30],
 "text_sha_right": P + b"is my name\n" + full,
 "nul_for_line_end_other30": R[:-1] + b"\0" + P + bad[:30], "nul_for_space_other30": R + b"S109F_SHA\0" + bad[:30], "nul_for_line_end_other_whole": R[:-1] + b"\0" + P + bad + T, "nul_added_other": R + P + bad[:30] + b"\0" + bad[30:] + T}[n]
sys.stdout.buffer.write(o)
'''
A = '    silence)          exit 255 ;;\n'; assert R4.SSH.count(A) == 1
R4.SSH = R4.SSH.replace(A, A + '    py:*) IFS=: read -r _ what code <<< "$mode"; printf \'%s\\n\' "$real" | "$S691A_PY" -I "$S691A_EDIT" "$what"; exit "$code" ;;\n')
CASES = {k: [f"py:{k}:{0 if 'complete' in k or k == 'text_sha_right' else 255}", "real"] for k in
 ("nul_ins_complete nul_for_char_complete nul_last_cut tab_other missing_other extra_other upper_right second_hash space_other lf_other lf_right_last "
  "text_then_space_other text_then_other30 early_other30 glued_other30 tag_other30 text_sha_right nul_for_line_end_other30 nul_for_space_other30 nul_for_line_end_other_whole nul_added_other").split()}
ed = Path(tempfile.mkdtemp(dir=os.environ["TMPDIR"])) / "edit.py"; ed.write_text(EDIT)
os.environ.update(S691A_PY=sys.executable, S691A_EDIT=str(ed))
def one(k):
    run, p, val, man = R4.after_jobs(Path(tempfile.mkdtemp(prefix="e", dir=os.environ["TMPDIR"])), {"rigA": CASES[k]})
    gone = [d["node"] for d in man.get("discarded", [])]
    return (f"{k}, then clean | exit {p.returncode} | rigA {val.get('rigA')} | rigA rows merged: {p.returncode == 0 and 'rigA' not in gone}")
with ThreadPoolExecutor(4) as ex:
    for x in ex.map(one, sys.argv[2:] or list(CASES)): print(x, flush=True)
