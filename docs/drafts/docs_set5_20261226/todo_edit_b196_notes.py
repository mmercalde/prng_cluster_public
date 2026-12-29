# Two notes into row B196, behind todo_edit_docs5.py. python3 -I todo_edit_b196_notes.py TODO_IN TODO_OUT
import sys
NOTE = (" [2026-12-27, two notes without a row, nothing is built (advisor's order of 2026-12-27, 1:58 PM): the study's name does not hold the number of folds "
 "(`meta_prediction_optimizer_anti_overfit.py:2862`), but each stored trial carries it in its fit identity (`cv_folds`, `:3078`), so a 20-fold run on the same rows leaves a 5-fold study "
 "untouched and opens a new one; nothing is lost. The 20 folds are looked at again when the survivors shrink towards the floor of 50 (`policy_transform.py:45`).]")
END = " This note adds no gate, wait or authority.]"; NEXT = " | owner 2026-12-21 2:50 PM ADVISOR_TO_LEAD"
lines = open(sys.argv[1], encoding='utf-8').read().split('\n')
i = [n for n, l in enumerate(lines) if l.startswith('| B196 / ')]; assert len(i) == 1, i
l = lines[i[0]]; assert l.count(END + NEXT) == 1 and '2026-12-27, two notes' not in l
lines[i[0]] = l.replace(END + NEXT, END + NOTE + NEXT); assert lines[i[0]].count(' | ') == l.count(' | ')
open(sys.argv[2], 'x', encoding='utf-8').write('\n'.join(lines)); print('row B196: one note added, line', i[0] + 1)
