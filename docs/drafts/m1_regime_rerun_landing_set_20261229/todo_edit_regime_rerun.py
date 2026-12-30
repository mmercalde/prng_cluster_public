#!/usr/bin/env python3
"""The to-do edit of the rerun after a regime day: rows B213 and B214 closed, a note in row B236, the open line of section 2, one top line. No row is new."""
import argparse, re, sys
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('source'); ap.add_argument('out')
ap.add_argument('--date', required=True); ap.add_argument('--prev', required=True); ap.add_argument('--final', action='store_true')
a = ap.parse_args()
D = 'docs/drafts/m1_regime_rerun_landing_set_20261229/'
def stop(why): sys.exit('STOP ' + why)
lines = open(a.source, encoding='utf-8').read().split('\n')
if any(D in l for l in lines): stop('this edit is already in the list')
if not re.fullmatch(r'[0-9a-f]{7,40}', a.prev) or not re.fullmatch(r'\d{4}-\d\d-\d\d', a.date): stop('--prev or --date')
top = next((i for i, l in enumerate(lines[:30]) if l.startswith('**Brought current ')), None)
if top is None: stop('no Brought current line')
filled = []
if ' at this commit**' in lines[top]:
    lines[top] = lines[top].replace(' at this commit**', ' at `' + a.prev + '`**', 1); filled.append('the line below')
for i, l in enumerate(lines):
    if l.startswith('|') and re.search(r'\bthis commit\b', l):
        lines[i] = re.sub(r'\bthis commit\b', '`' + a.prev + '`', l); filled.append(l.split(' / ')[0].strip('| '))
def row(n):
    r = [i for i, l in enumerate(lines) if l.startswith('| ' + n + ' / ')]
    if len(r) != 1: stop('row ' + n)
    c = lines[r[0]].split(' | ')
    if len(c) != 4: stop('row ' + n + ' has other columns')
    return r[0], c
for n in ('B213', 'B214'):
    i, c = row(n)
    if not c[2].startswith('OPEN'): stop('row ' + n + ' is not open')
    c[2] = 'LANDED at this commit (' + a.date + '), with the rerun after a regime day: closed for `--sealed-write-back on`; the loop passes that option only in practice with `loop_regime_search` on. Before: ' + c[2]
    c[3] = '`' + D + 'READY_regime_rerun.md`; ' + c[3]
    lines[i] = ' | '.join(c)
i, c = row('B236')
if not c[2].endswith(']'): stop('row B236 is not as it was')
c[2] += (' [' + a.date + ' (finisher): the full rerun after a regime day LANDED at this commit, OFF, practice only: a yes starts Steps 1 to 6 in a copy beside the workspace, and window, survivors and model go in together or not at all; a failed or killed rerun leaves the old files and one seal. '
  'ON: `loop_regime_search.mode` = `replay` in a practice workspace and one yes for each rerun; its first use needs the owner. The real copy step and the real Steps 1 to 5 have not run in it. In practice a read error of `context.json` or `pending.json` (limit 39) no longer stops the loop for good; in real mode it still does. '
  'Record `' + D + 'READY_regime_rerun.md`]')
lines[i] = ' | '.join(c)
n = [i for i, l in enumerate(lines) if l.startswith('- The full rerun after a regime day (M1 item 27; row B236)')]
if len(n) != 1 or 'nobody to build it' not in lines[n[0]]: stop('the open line')
lines[n[0]] = lines[n[0]].replace('nobody to build it', 'LANDED ' + a.date + ', off', 1)
lines[top:top] = ['**Brought current ' + a.date + ' at this commit** by the finisher: rows B213 and B214 closed, row B236 noted, the full rerun after a regime day LANDED, off, practice only. '
  + ('Landing hash `' + a.prev + '` filled in for ' + ', '.join(filled) + '. ' if filled else '') + 'No other row changes. Section 1 counts not recomputed.', '']
open(a.out, 'x', encoding='utf-8').write('\n'.join(lines))
print('written: ' + a.out + '; hash filled in for: ' + (', '.join(filled) or 'nothing'))
