import argparse, re, sys
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('source')
ap.add_argument('out')
ap.add_argument('--date', default='@DATE@')
ap.add_argument('--prev', default='@HASH_PREV@')
ap.add_argument('--final', action='store_true')
a = ap.parse_args()
SET = 'docs/drafts/m1_item52_53_on_landing_set_20261229/'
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
READY = '`' + SET + 'READY_item52_53_on.md`'
old = [i for i, line in enumerate(lines) if line.startswith('| ') and '| Outcome-known log: K1 (writer' in line]
if len(old) != 1 or 'Q2 seal-before-draw-time as a switch' not in lines[old[0]]:
    stop('the outcome-known row is not built as it was')
numbers = [(int(m.group(1)), i) for i, line in enumerate(lines) for m in [re.match(r'\| *B(\d+) / ', line)] if m]
last, at = max(numbers)
name = 'B%d' % (last + 1)
lines[old[0]] = lines[old[0]].replace('Q2 seal-before-draw-time as a switch, off by default, after the first practice runs', 'Q2 seal-before-draw-time as a switch, off by default, after the first practice runs (LANDED on, owner 2026-12-28, 6:33 PM: row ' + name + ')', 1)
open_line = [i for i, line in enumerate(lines) if line.startswith("- The seal's check against the draw time (M1 items 52 and 53, in no row)")]
if len(open_line) != 1 or 'nobody to build it' not in lines[open_line[0]]:
    stop('the open line')
lines[open_line[0]] = lines[open_line[0]].replace('in no row', 'row ' + name, 1).replace('nobody to build it', 'LANDED ' + D + ', on (owner 2026-12-28, 6:33 PM)', 1)
new = ('| ' + name + ' / M1 items 52 and 53: a pool sealed at or after its draw never counts [track A; lane -; M1] | '
    'Chapter 13 compares the durable seal time with the scheduled draw time, the same for the loop and by hand (`stream_draw_times`, `chapter_13_diagnostics.py`; `_grade_one`, `pool_contract.py`); a late pool is `ERROR_NOT_FROZEN`. Switch `grade_draw_time` in `watcher_policies.json` | '
    'LANDED this commit (' + D + '), ON (owner 2026-12-28, 6:33 PM). `make_loop_workspace.py create --real` lays the setting and the draw times into the real stream folder; practice and replay stay free by their marker; it starts nothing on real draws (`loop_real_mode` off). Limits, stated: (1) `create --real` compares the whole policy file, so an unrelated landing that changes it asks for a hand step before the next `create --real`; Beta (R1 Q4) suggests to compare the one block; (2) a practice stream reached through a link that a person made inside the workspace is not told as practice; (3) THEORETICAL: a marker taken away between the look and its opening counts as absent; (4) THEORETICAL: a source checkout moved away and back during `create --real` can leave two false absences in the setup record (Beta R3 Q2 names the correction); (5) older than this package: a read error at `configs/real_stream.json` is reported as `REAL_DISABLED` (`scripts/stage_release.py:257-266`), to be corrected when that loader is touched. Beta X-M1-ITEM52 R1 to R3 and X-M1-SEAL-ON R1 to R3 | '
    + READY + '; `' + SET + 'PROOF_RECORD.md`; `docs/exchange/from_beta/X-M1-SEAL-ON_R3_BETA_REVIEW.md` |')
lines[at + 1:at + 1] = [new]
top_text = ('**Brought current ' + D + ' at this commit** by the finisher: row ' + name + ' new, M1 items 52 and 53 LANDED, ON: a pool sealed at or after its draw never counts. The outcome-known row and the open line of section 2 name it. '
    + ('Landing hash `' + a.prev + '` filled in for ' + ', '.join(filled) + '. ' if filled else '') + 'No other row changes. Section 1 counts not recomputed.')
lines[top:top] = [top_text, '']
text = '\n'.join(lines)
if a.final and re.search(r'@(?:DATE|HASH_\w+)@', text):
    stop('open marks')
with open(a.out, 'x', encoding='utf-8') as fh:
    fh.write(text)
print('written: ' + a.out + '; row ' + name + '; hash filled in for: ' + (', '.join(filled) or 'nothing'))
