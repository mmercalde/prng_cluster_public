#!/usr/bin/env python3
"""The to-do edit of the judged model beside a refit on all draws: a note in row B235, its line of section 2, one top line. No row is new."""
import argparse, re, sys
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('source'); ap.add_argument('out')
ap.add_argument('--date', required=True); ap.add_argument('--prev', required=True); ap.add_argument('--final', action='store_true')
a = ap.parse_args()
D = 'docs/drafts/m1_model_pair_landing_set_20261229/'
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
i, c = row('B235')
if not c[2].endswith(']'): stop('row B235 is not as it was')
c[2] += (' [' + a.date + ' (finisher): the judged model beside a refit on all draws LANDED at this commit, `retrain_swap.refit_on_all_draws` ships `true`. After a retrain that WATCHER approved has passed the check, a second training on all draws makes the model that predicts, and the judged one stays in `judged_reference/` as the reference of the next check; both go in together or not at all. '
  'It starts nothing by itself: `trigger_approver.retrain` ships at `person`, `retrain_histories.mode` at `off`; in practice one model goes live as before. The question that this row calls open was answered by the owner on 2026-12-27, 2:16 PM (trained again on all draws) and 2:22 PM (the judged model kept as reference); the use on real draws stays held by him. What that needs: `' + D + 'READY_s958a.md`, point 5. '
  'Record `' + D + 'READY_model_pair.md`]')
lines[i] = ' | '.join(c)
n = [i for i, l in enumerate(lines) if l.startswith('- WATCHER approving retrains on real draws (M1 items 25, 26 and 59')]
if len(n) != 1 or 'released for building with made-up data' not in lines[n[0]]: stop('the open line')
lines[n[0]] = lines[n[0]].replace('released for building with made-up data', 'both LANDED ' + a.date + ', built with made-up data', 1)
lines[top:top] = ['**Brought current ' + a.date + ' at this commit** by the finisher: row B235 noted, the judged model beside a refit on all draws LANDED, its setting on; it starts nothing by itself. '
  + ('Landing hash `' + a.prev + '` filled in for ' + ', '.join(filled) + '. ' if filled else '') + 'No other row changes. Section 1 counts not recomputed.', '']
open(a.out, 'x', encoding='utf-8').write('\n'.join(lines))
print('written: ' + a.out + '; hash filled in for: ' + (', '.join(filled) or 'nothing'))
