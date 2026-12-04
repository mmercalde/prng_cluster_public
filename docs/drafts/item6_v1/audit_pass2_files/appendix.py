#!/usr/bin/env python3
import json, re
g = json.load(open('/tmp/s96b_work/groups.json'))
rows = [l for l in open('/tmp/s96b_work/sec0b.txt') if re.match(r'^\| [ABC]\d+ ', l)]
def _exp(l):
    def rep(m):
        n, a, b = m.group(1), m.group(2), m.group(4)
        return ' '.join('s%s%s' % (n, chr(c)) for c in range(ord(a), ord(b) + 1)) if m.group(3) == n else m.group(0)
    return re.sub(r's(\d+)([a-z])-s(\d+)([a-z])', rep, l)
rows = [_exp(l) for l in rows]
rid = [re.match(r'^\| ([ABC]\d+) ', l).group(1) for l in rows]
C16_HOME = ['miner_', 'gate12_', '~/backups', 'doc_updates_staging', 'dsh-scratch', 'gemini_reviews', 'automation_tb_loop', '_review', '_read', 'piece_matcher']
NONTFM_KEYS = ('HOME:~/Downloads/uup24h2', 'HOME:~/Desktop', 'HOME:~/ml_scripts', 'HOME:~/Downloads/TestU01')
def short(k):
    k = k.replace('/home/michael/.local/state/api-agents/worktrees/', 'API/').replace('/mnt/scratch/tfm_worktrees/sub/', 'SUB/')
    k = k.replace('/mnt/scratch/tfm_worktrees/', 'TW/').replace('/home/michael/', '~/')
    return k
def toks(k):
    body = k.split(':', 1)[1]
    t = set()
    for part in re.split(r'[/:]+', body):
        if not part or part in ('mnt', 'scratch', 'home', 'michael', 'tfm_worktrees', 'sub', 'api', 'logs', 'data', '(top)', 'work', 'lanes', 'tmp', 'tools', 'proof', '.local', 'state', 'api-agents', 'worktrees', 'base', 'out', 'bin', 'scripts', 'report'):
            continue
        m = re.findall(r'(?<![a-z0-9])(s\d+[a-z]{0,2})(?=[_\-]|$)', part)
        t.update(m)
        if len(part) >= 6 and not re.match(r'^\d{8}-\d{6}-', part):
            t.add(part)
        m2 = re.match(r'^\d{8}-\d{6}-(.*)$', part)
        if m2:
            t.add(m2.group(1))
    return t
def map0b(k):
    hit = set()
    for tk in toks(k):
        for i, l in enumerate(rows):
            if re.search(r'(?<![A-Za-z0-9])' + re.escape(tk) + r'(?![A-Za-z0-9])', l):
                hit.add(rid[i])
    if k.startswith('HOME') and any(c in k for c in C16_HOME):
        hit.add('C16')
    if k.startswith('SCR:/mnt/scratch/s9') and ('s91' in k or 's92' in k):
        hit.add('C16')
    return ','.join(sorted(hit, key=lambda x: (x[0], int(x[1:])))) or 'NO ROW'
out = []
for r in sorted(g, key=lambda r: -r.get('ob', 0)):
    if not r.get('on'):
        continue
    k = r['k']
    if k.startswith('HOME:(top-level files)'):
        continue  # listed per file in section 3
    loc = 'sdb' if ('/mnt/scratch' in k or k.startswith(('SCR', 'NEST:TW', 'NEST:/mnt'))) else 'sda2'
    if k.startswith('MAIN'):
        loc = 'sda2'
    kind = 'non-TFM' if k.startswith(NONTFM_KEYS) else 'TFM'
    cites = f"sha {r.get('csha',0)}, path {r.get('cpath',0)}, subfolder {r.get('cfold',0)}"
    ex = r['cf'][0][0] if r.get('cf') else ''
    out.append(f"| `{short(k)}` | {kind} | {loc} | {r['n']} | {r['on']} | {r.get('ob',0)/1e6:.1f} | {r.get('sb',0)} | {r['mh']} | {cites}{(' (e.g. `'+short(ex)+'`)') if ex else ''} | {map0b(k)} |")
open('/tmp/s96b_work/appendix.md', 'w').write('\n'.join(out) + '\n')
print(len(out))
nr = sum(1 for o in out if o.endswith('| NO ROW |'))
print('NO ROW', nr)
