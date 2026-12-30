# finisher 2026-12-28, DRAFT for the documents set after set 5: the owner's words of 8:15 PM on the training dashboard into three rows. python3 -I todo_edit_set6_draft.py TODO_IN TODO_OUT
import sys
R = '`OWNER_RULING_four_track_lanes_20261209.txt`'
N = [
 (lambda l: l.startswith('| B112 / '), ' | [',
  '[2026-12-28, owner 8:15 PM (' + R + '): "The existing dashboard must eventually display simultaneous training activity, individual progress, GPU allocation, training histories, fold results and the existing detailed neural-network diagnostics." By reuse of the existing dashboard, telemetry and training-history mechanisms; no separate dashboard project now. The records it needs are kept apart inside P1 and P2; this phase stays OPEN] '),
 (lambda l: l.startswith('| 5 / after | Step 5 trees in parallel'), ' | [',
  '[2026-12-28, owner 8:15 PM (' + R + '), for P1 and P2: "Ensure that concurrent model families and concurrent neural-network folds retain independently identifiable training telemetry." All Chapter 14 visibility and existing inspection stay; no new dashboard (row B112)] '),
 (lambda l: 'ACTIVE PRIORITY' in l and 'step P2, the folds side by side, RELEASED FOR BUILDING' in l and l.startswith('|'), '| [2026-12-27 (documents set 5): ACTIVE PRIORITY',
  '[2026-12-28, owner 8:15 PM (' + R + '): each fold of a neural net trained side by side keeps a record of its own (see section 0, "Step 5 trees in parallel", and row B112)] '),
]
lines = open(sys.argv[1], encoding='utf-8').read().split('\n')
for want, mark, note in N:
    i = [n for n, l in enumerate(lines) if want(l)]
    if len(i) != 1 or lines[i[0]].count(mark) < 1 or 'owner 8:15 PM' in lines[i[0]]: sys.exit('STOP %s %s' % (mark, i))
    l = lines[i[0]]; at = l.index(mark) + mark.index('['); new = l[:at] + note + l[at:]
    if new.count(' | ') != l.count(' | '): sys.exit('STOP columns')
    lines[i[0]] = new; print('line', i[0] + 1, 'noted')
open(sys.argv[2], 'x', encoding='utf-8').write('\n'.join(lines))
