#!/usr/bin/env python3
"""The to-do edit of the Telegram text at the retrain limit: one note in row B225, the open line of section 2, one top line. No row is new."""
import argparse, re, sys
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('source'); ap.add_argument('out')
ap.add_argument('--date', required=True); ap.add_argument('--prev', required=True); ap.add_argument('--final', action='store_true')
a = ap.parse_args()
D = 'docs/drafts/m1_cap_text_landing_set_20261228/'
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
r = [i for i, l in enumerate(lines) if l.startswith('| B225 / ')]
if len(r) != 1: stop('row B225')
c = lines[r[0]].split(' | ')
if len(c) != 4 or not c[2].endswith(']'): stop('row B225 is not as it was')
c[2] += (' [' + a.date + ' (finisher): one Telegram text when the limit of retrains without a hit is reached, LANDED at this commit; it speaks only where WATCHER is the approver, so nothing is sent as shipped. '
  'Open, words only (Beta, X-M1-CAP-TEXT R3, Q2): if the second of two texts fails, the first still says that the newer hold has its own text; Beta proposes "WATCHER recorded a newer hold during this same check." '
  'Record `' + D + 'READY_cap_text.md`]')
lines[r[0]] = ' | '.join(c)
n = [i for i, l in enumerate(lines) if l.startswith('- One Telegram text when WATCHER has used up its retrains without a hit (')]
if len(n) != 1 or not lines[n[0]].endswith('nobody'): stop('the open line')
lines[n[0]] = lines[n[0]][:-len('nobody')] + 'LANDED ' + a.date + ' (row B225)'
lines[top:top] = ['**Brought current ' + a.date + ' at this commit** by the finisher: row B225 noted, one Telegram text when WATCHER has used up its retrains without a hit LANDED; with the settings on main a person approves retrains, so none is sent. '
  + ('Landing hash `' + a.prev + '` filled in for ' + ', '.join(filled) + '. ' if filled else '') + 'No other row changes. Section 1 counts not recomputed.', '']
open(a.out, 'x', encoding='utf-8').write('\n'.join(lines))
print('written: ' + a.out + '; hash filled in for: ' + (', '.join(filled) or 'nothing'))
