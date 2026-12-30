#!/usr/bin/env python3
"""The to-do edit of documents set 6: its parts, one behind the other (the console's words of 12-28; notes and rows B244 to B246; the M2 path, Practice 4 and the M1 list), then one top line. Each part stops when an anchor is not found exactly once."""
import argparse, pathlib, re, subprocess, sys, tempfile
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('source'); ap.add_argument('out')
ap.add_argument('--date', required=True); ap.add_argument('--prev', required=True); ap.add_argument('--final', action='store_true')
a = ap.parse_args(); H = pathlib.Path(__file__).resolve().parent
def stop(why): sys.exit('STOP ' + why)
lines = open(a.source, encoding='utf-8').read().split('\n')
if any('documents set 6, documents only' in l for l in lines): stop('this edit is already in the list')
if not re.fullmatch(r'[0-9a-f]{7,40}', a.prev) or not re.fullmatch(r'\d{4}-\d\d-\d\d', a.date): stop('--prev or --date')
top = next((i for i, l in enumerate(lines[:30]) if l.startswith('**Brought current ')), None)
if top is None: stop('no Brought current line')
filled = []
if ' at this commit**' in lines[top]:
    lines[top] = lines[top].replace(' at this commit**', ' at `' + a.prev + '`**', 1); filled.append('the line below')
for i, l in enumerate(lines):
    if l.startswith('|') and re.search(r'\bthis commit\b', l):
        lines[i] = re.sub(r'\bthis commit\b', '`' + a.prev + '`', l); filled.append(l.split(' / ')[0].strip('| '))
with tempfile.TemporaryDirectory() as t:
    p = [pathlib.Path(t) / str(n) for n in range(5)]; p[0].write_text('\n'.join(lines), encoding='utf-8')
    for n, part in enumerate((['todo_edit_set6_draft.py'], ['todo_edit_set6b.py', '244'], ['todo_edit_m2path.py'], ['todo_edit_p4_decided.py'])):
        r = subprocess.run([sys.executable, '-I', str(H / part[0]), str(p[n]), str(p[n + 1]), *part[1:]], capture_output=True, text=True); print(r.stdout, end='')
        if r.returncode: stop(part[0] + ' ' + r.stderr)
    lines = p[4].read_text(encoding='utf-8').split('\n')
lines[top:top] = ['**Brought current ' + a.date + ' at this commit** by the finisher and the launcher: documents set 6, documents only. Section 0 has the M2 path (owner 2026-12-29, 12:37 PM), a line on Practice 4 and one on the M1 list; the links stand as dated notes in their rows. Rows B244, B245 and B246 new: a damaged study with several workers, four services of VM101, three small points of the rerun after a regime day. Row B136 CLOSED; B32, B112, B169 and the rows of P1, P2 and P4 noted. '
  + ('Landing hash `' + a.prev + '` filled in for ' + ', '.join(filled) + '. ' if filled else '') + 'Section 1 counts not recomputed.', '']
open(a.out, 'x', encoding='utf-8').write('\n'.join(lines))
print('written: ' + a.out + '; hash filled in for: ' + (', '.join(filled) or 'nothing'))
