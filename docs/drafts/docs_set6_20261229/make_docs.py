# launcher 2026-12-29: the addendum (at the end) and the pointer (section 16). Lines only added.
# python3 -I make_docs.py DIRECTION.md REPO
import sys, hashlib
D = open(sys.argv[1], encoding='utf-8').read()
if not hashlib.sha256(D.encode()).hexdigest().startswith('870d959534dfd629'): sys.exit('STOP direction sum')
def cut(a, b):
    if D.count('\n' + a + '\n') != 1 or D.count('\n' + b + '\n') != 1: sys.exit('STOP cut ' + a)
    return D[D.index('\n' + a + '\n') + 1:D.index('\n' + b + '\n')].strip('\n')
S = [cut('2. Walk-forward is Selfplay\'s verification and reward mechanism', '3. Master TODO integration'),
     cut('4. Required functional learning cycle', '5. Revised parallel execution priorities'),
     cut('5. Revised parallel execution priorities', '6. Functional completion criteria'),
     cut('6. Functional completion criteria', '7. Required response from Alpha')]
q = '\n>\n'.join('\n'.join(('> ' + l).rstrip() for l in s.split('\n')) for s in S)
H = sys.argv[2] + '/docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md'
t = open(H, encoding='utf-8').read()
if 'Addendum, 2026-12-29' in t: sys.exit('STOP addendum there')
t = t.rstrip('\n') + '\n' * (len(t) - len(t.rstrip('\n')))
open(H, 'w', encoding='utf-8').write(t + ('' if t.endswith('\n') else '\n') + '\n---\n\n## Addendum, 2026-12-29 (owner): the M2 learning path\n\n'
 'Lines only added; everything above stands as it was. The owner\'s direction of 2026-12-29, 12:37 PM, "OWNER DIRECTION — M2", sections 2, 4, 5 and 6, word for word. '
 'The direction says of itself: "The documentation and prioritization update is authorized. Existing implementation, testing, hardware, landing and activation authorization boundaries remain unchanged." '
 'The path row by row, with the state of each link, is in `docs/TODO_CONSOLIDATED.md`, section 0, track B; "done when" is in row B41.\n\n' + q + '\n\n'
 '**Where each part of this plan stands in the active list** (Team Alpha, 2026-12-29; his words of 1:13 PM, as relayed in `claude/ADVISOR_TO_LEAD_PART2.md`: Practice 4, M1, M2, walk-forward as selfplay\'s verification and reward, cumulative learning, the November runner, qualified knowledge transfer, P1, P2, P3 and P4 "must appear in the active master TODO and parallel execution plan, not merely in historical records or separate proposals"). All in `docs/TODO_CONSOLIDATED.md`, section 0:\n\n'
 '- **M1:** track A and the M1 list, project page `claude/M1_TABLE.md`.\n'
 '- **Practice 4:** track A, its own line: design, amendment 1, what still stops its start. Rows B241 and B243.\n'
 '- **M2, walk-forward as reward, cumulative learning, the November runner, transfer to TFM:** track B, the M2 path, one link for each, with its rows (B41 "done when"; A3 and B11 for the reward and the runner\'s port; LL-13, LL-8 and Chapter 14 for memory and learning; items 6 and 7 with B203 for the gate and WATCHER).\n'
 '- **P1 to P4:** the row "Step 5 trees in parallel" (P1 and P3), the row on vmap batching (P2), the row on Phase 3B (P4); scope `docs/drafts/docs_set5_20261226/PARALLEL_TRAINING_SCOPE_20261227.md`.\n')
O = sys.argv[2] + '/docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md'
t = open(O, encoding='utf-8').read(); m = '## 16. Remaining integration plan\n\n'
if t.count(m) != 1 or 'the M2 learning path' in t: sys.exit('STOP design')
open(O, 'w', encoding='utf-8').write(t.replace(m, m + '**2026-12-29 (owner):** the M2 learning path, his direction of 12:37 PM: walk-forward is selfplay\'s reward, and M2 is done only when a later play uses what an earlier one learned. '
 'His words, sections 2, 4, 5 and 6: `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`, addendum of 2026-12-29. The links and their rows: `docs/TODO_CONSOLIDATED.md`, section 0, track B. The list below stands as it was.\n\n'))
