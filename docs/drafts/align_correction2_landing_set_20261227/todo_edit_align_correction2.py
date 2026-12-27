#!/usr/bin/env python3
"""To-do edit of correction 2 of the training alignment: row B241 new, rows B235 and B240 noted, the top line, the hash of the landing before."""
import argparse, re, sys
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('source')
ap.add_argument('out')
ap.add_argument('--date', default='@DATE@')
ap.add_argument('--prev', default='@HASH_PREV@')
ap.add_argument('--final', action='store_true')
a = ap.parse_args()
SET = 'docs/drafts/align_correction2_landing_set_20261227/'
def stop(why):
    sys.exit('STOP ' + why)
lines = open(a.source, encoding='utf-8').read().split('\n')
if any(SET in line for line in lines):
    stop('this edit is already in the list')
if not re.fullmatch(r'[0-9a-f]{7,40}|@HASH_PREV@', a.prev) or not re.fullmatch(r'\d{4}-\d\d-\d\d|@DATE@', a.date):
    stop('--prev or --date')
top = next((i for i, line in enumerate(lines[:30]) if line.startswith('**Brought current ')), None)
if top is None:
    stop('no Brought current line')
filled = []
if ' at this commit**' in lines[top]:
    lines[top] = lines[top].replace(' at this commit**', ' at `' + a.prev + '`**', 1)
    filled.append('the line below')
for i, line in enumerate(lines):
    if line.startswith('|') and re.search(r'\bthis commit\b', line):
        lines[i] = re.sub(r'\bthis commit\b', '`' + a.prev + '`', line)
        filled.append(re.match(r'\| *([A-Z]?\d+)', line).group(1))
def row(name, inside):
    found = [i for i, line in enumerate(lines) if line.startswith('| ' + name + ' / ') and inside in line]
    if not len(found) == 1:
        stop('row %s: %d places' % (name, len(found)))
    if not len(lines[found[0]].split(' | ')) == 4:
        stop('row %s is not built as it was' % name)
    return found[0]
def note(name, inside, text):
    i = row(name, inside)
    cells = lines[i].split(' | ')
    cells[2] += ' ' + text
    lines[i] = ' | '.join(cells)
D = a.date
READY = '`' + SET + 'READY_align_correction2_land.md`'
note('B235', 'M1 item 26', '[' + D + ' (finisher): correction 2 LANDED this commit, off, practice only (row B241). In a practice workspace that is set up with it, the inputs of (1), the target of (2) and the votes of Step 6 read the same output of a survivor for the same draw; the first retrain check against a model made before it says that the recipe has changed and trains nothing. For real draws and for every workspace without the setting (1) to (3) stay as they are. Record ' + READY + ']')
note('B240', 'real zero', '[' + D + ' (finisher): correction 2 LANDED this commit (row B241) and moved the lines: `full_scoring_worker.py:498-503` and, one by one, `:562-565`; the `else` parts `:504-506` and `:566-568`. Rows that carry a place (aligned practice) stop there now instead of writing 0.0. Without the setting, real draws included, nothing has changed: this row stays OPEN]')
i = row('B240', 'real zero')
new = ('| B241 / Correction 2 of the training alignment: in practice a survivor keeps its place on the draws (owner 2026-12-26, 2026-12-27) [track A; lane -; M1] | '
    'New `utils/sequence_alignment.py`; changes in Steps 3, 5 and 6, `pool_contract.py`, `agents/watcher_loop.py`, `agents/retrain_check.py`, `agents/retrain_swap.py`, `survivor_scorer.py`, `utils/step1_screen.py`, the voting program, the attribution, the practice programs and the console. **Now:** training, target, votes, grading, attribution and retrain read the same output of a survivor for the same draw; before, they counted from the first row of the file. Behind the search window a survivor goes on from its last hit with its most frequent gap; that rule is a hypothesis. A training target with a missing or not finite part stops Step 3. **Off.** What turns it on: a practice workspace made with `scripts/practice/play_once.py --sequence-alignment practice` (one session, a file of at least 1,746 draws when 300 are held back), and the owner\'s separate yes for that run. Real draws cannot get it. **Still OPEN:** the third practice run, the first real use | '
    'LANDED this commit (' + D + '), off, practice only. Built by Claude (s909a to s919a), attacked and read by s910a, s913a, s916a, s918a, s920a; Beta X-ALIGN-PLACE R1, final disposition 2026-12-27: no material objection, for controlled synthetic practice only. 15 stated limits in the request. The one real fit is no complete end-to-end training verification (Beta) | '
    + READY + '; `' + SET + 'records/beta_request/`; `' + SET + 'PROOF_RECORD.md`; rows B203, B235, B240 |')
lines[i + 1:i + 1] = [new]
top_text = ('**Brought current ' + D + ' at this commit** by the finisher: row B241 new, correction 2 of the training alignment LANDED, off, practice only (owner 2026-12-27). In a practice workspace that is set up with it, a survivor keeps its place on the draws, the same for training, target, votes, grading, attribution and retrain. What turns it on stands in row B241. Built by Claude, Beta X-ALIGN-PLACE R1, 2026-12-27, no material objection. Record ' + READY + '. Rows B235 and B240 noted. '
    + ('Landing hash `' + a.prev + '` filled in for ' + ', '.join(filled) + '. ' if filled else '') + 'No other row changes. Section 1 counts not recomputed.')
lines[top:top] = [top_text, '']
text = '\n'.join(lines)
marks = sorted(set(re.findall(r'@(?:DATE|HASH_\w+)@', text)))
if a.final and marks:
    stop('open marks: ' + ', '.join(marks))
with open(a.out, 'x', encoding='utf-8') as fh:
    fh.write(text)
print('written: ' + a.out + '; hash filled in for: ' + (', '.join(filled) or 'nothing'))
