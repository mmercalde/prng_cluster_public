# finisher 2026-12-29: Practice 4's line in section 0 behind Beta's answer (posted by the owner 3:37 PM). Runs behind the launcher's todo_edit_m2path.py (v4). python3 -I todo_edit_p4_decided.py TODO_IN TODO_OUT
import sys
T = open(sys.argv[1], encoding='utf-8').read()
def sub(old, new):
    global T
    if T.count(old) != 1: sys.exit('STOP %d %s' % (T.count(old), old[:70]))
    T = T.replace(old, new)
B = '`docs/drafts/docs_set6_20261229/BETA_PRACTICE4_DECISIONS_20261229.md`'
sub('It stays as written until Beta and the owner decide on one existing setting for the control alone (`--warm-start-rev-thresh 0.0`, constant mode; it kept the known seed in 290 of 300 checks); until then it is read with this limit. ',
    'Decided 2026-12-29 (Beta, posted by the owner 3:37 PM): for this control alone, constant mode with the existing setting `--warm-start-rev-thresh 0.0`; its population stays wholly apart from the examination and the training population, it shows engineering only and is no measure of learning. ')
a = '**What still stops the start:** the one correction round of the preparation and its short check;'; z = '**Not prerequisites:** P1 to P4'
if T.count(a) != 1: sys.exit('STOP the start line')
i = T.index(a); j = T.index(z, i)
T = T[:i] + ('**Decided by Beta\'s answer, posted by the owner 2026-12-29, 3:37 PM, whole in ' + B + ':** amendment 1 accepted with its clarifications, no further design round; `window_anchor.max_cap` 1491 (1592 training draws less the largest window 50 less 51 compared draws), the holdout guard stays; D1, stream S first, a clean stream only by a later decision; D2\', option A, and only draws [2290, 2590) are examination evidence, C [1990, 2290) is development; D3, the full regime rerun in the examination once its code is on main, it does not hold Stage E; D4, both settings of the per-seed sieve features in Stage E, after showing that they work with the alignment correction, the choice on development evidence only and before the examination; D6, WATCHER approves retrains in this workspace only, with the owner\'s separate yes for the examination; D8, learned pools of 20 are the primary comparison, 100, 300, random and unlearned pools stay. Stage E: the training target is its one primary test, the inputs are a family of their own; too little support reads "unavailable for meaningful inference", never "no relationship". '
  '**What still stops the start:** the one correction round of the preparation and its short check; then the owner\'s yes for Stage E on the card, HELD, and later his separate yes for the examination. ') + T[j:]
open(sys.argv[2], 'x', encoding='utf-8').write(T); print('Practice 4: decisions of 3:37 PM')
