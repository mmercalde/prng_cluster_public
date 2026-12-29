import argparse, re, sys
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('source')
ap.add_argument('out')
ap.add_argument('--date', default='@DATE@')
ap.add_argument('--prev', default='@HASH_PREV@')
ap.add_argument('--final', action='store_true')
a = ap.parse_args()
SET = 'docs/drafts/m1_step1_rows_landing_set_20261229/'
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
D = a.date
READY = '`' + SET + 'READY_step1_rows.md`'
numbers = [(int(m.group(1)), i) for i, line in enumerate(lines) for m in [re.match(r'\| *B(\d+) / ', line)] if m]
last, at = max(numbers)
name = 'B%d' % (last + 1)
new = ('| ' + name + " / Step 1's rows: numbers that go on, session sets that occur, no unreadable study taken for a missing one (corrections B1 and B2; owner 2026-12-28, 3:41 AM, 2:20 PM, 7:50 PM; 2026-12-29, 7:10, 7:56, 10:12 and 11:46 AM) [track A; lane Step 1; M1] | "
    '`window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`, `window_optimizer.py`, `utils/sequence_alignment.py`, `utils/step1_sampler.py`. A run that adds to a published generation numbers its rows above its highest number; Step 3 tells two runs apart by number and window; the search draws only session sets whose sessions all occur in the dataset; a study with other session sets is refused before anything of it is written; a study that is there and cannot be read stops the run before its first trial and is never replaced | '
    'LANDED this commit (' + D + '), no switch: it acts in every new Step 1 run. Limits, stated: ' + '(1) A study store that is damaged for good stops every automatic choice until a person moves it away; a named resume of another study and a fresh start are not touched. WATCHER never chooses automatically; (2) After a refusal WATCHER stops with a notice and does not try again by itself (`agents/watcher_agent.py:2157-2184`); a lock of a moment needs a new start by a person; (3) Partition workers (`n_parallel` above 1; it is 1 by ruling) number their rows from 1, without the floor, as before; nor are their existing stores asked for the session sets (Beta R1, finding 4). A damaged study there can still count as one that does not exist (Beta R3, Q3; kept open by the owner, 2026-12-29, 10:12 AM); (4) Two runs that start at once read the same floor and share numbers; Step 3 tells them apart by number and window; (5) Step 2 counts a shared number once (`scorer_trial_worker.py:488-491`), as before; (6) A one-session study opened before this landing is not continued on a one-session dataset; the way on is a fresh study; (7) A checkpoint made before B160 still gets its `resume_provenance.json` before the refusal, as before; (8) One published entry that contradicts its own rows is not caught (Beta R1, finding 5); (9) Cost: the floor reads the whole archive for its sum, and the session question builds a list of every earlier trial also where the tag already matches (Beta R2, finding 5: two early returns); (10) An entry that vanishes or cannot be looked at while the study files are sorted by age stops the run with the system error, as before; no study is opened. A folder that carries the name of a study is refused with the words of the driver, "disk I/O error"' + '. Limits 3, 8 and 9 stay open as small corrections of their own. Beta X-M1-STEP1-ROWS R1 to R4 | '
    + READY + '; `' + SET + 'PROOF_RECORD.md`; `docs/exchange/from_beta/X-M1-STEP1-ROWS_R4_BETA_REVIEW.md` |')
lines[at + 1:at + 1] = [new]
top_text = ('**Brought current ' + D + ' at this commit** by the finisher: row ' + name + ' new, the rows of Step 1 (corrections B1 and B2) LANDED, no switch: numbers go on over chained launches, only session sets that occur are searched, and a study that cannot be read is never replaced. '
    + ('Landing hash `' + a.prev + '` filled in for ' + ', '.join(filled) + '. ' if filled else '') + 'No other row changes. Section 1 counts not recomputed.')
lines[top:top] = [top_text, '']
text = '\n'.join(lines)
if a.final and re.search(r'@(?:DATE|HASH_\w+)@', text):
    stop('open marks')
with open(a.out, 'x', encoding='utf-8') as fh:
    fh.write(text)
print('written: ' + a.out + '; row ' + name + '; hash filled in for: ' + (', '.join(filled) or 'nothing'))
