#!/usr/bin/env python3
import collections, hashlib, re, os, json
G = {}
def gkey(src, p):
    if src == 'nr2':
        k = gkey('sc' if p.startswith('/mnt/scratch/') else 'hm', p)
        return 'NEST:' + k.split(':', 1)[1]
    if src == 'main_ignored':
        r = p[len('/home/michael/distributed_prng_analysis/'):].split('/')
        if r[0] in ('logs', 'data', 'results') and len(r) > 2:
            return 'MAIN:' + r[0] + '/' + r[1]
        return 'MAIN:' + (r[0] if len(r) > 1 else '(top-level files)')
    if src in ('ig', 'ig2'):
        m = re.match(r'(/mnt/scratch/tfm_worktrees/(?:sub|api)/[^/]+|/mnt/scratch/tfm_worktrees/[^/]+|/home/michael/\.local/state/api-agents/worktrees/[^/]+|/mnt/scratch/s92/proof\d*/[^/]+|/mnt/scratch/[^/]+/[^/]+|/home/michael/agent_lanes_2026113?0?1?/[^/]+/[^/]+|/home/michael/[^/]+)/(.*)', p)
        if not m:
            return 'WTIGN:' + os.path.dirname(p)
        rel = m.group(2).split('/')
        return 'WTIGN:' + m.group(1) + '::' + (rel[0] if len(rel) > 1 else '(top)')
    if src == 'sc':
        r = p[len('/mnt/scratch/'):].split('/')
        if r[0] == 'tfm_worktrees' and len(r) > 3 and r[1] in ('sub', 'api'):
            return 'SCR:/mnt/scratch/' + '/'.join(r[:3])
        if len(r) > 2:
            return 'SCR:/mnt/scratch/' + '/'.join(r[:2])
        return 'SCR:/mnt/scratch/' + (r[0] if len(r) > 1 else '(top-level files)')
    r = p[len('/home/michael/'):].split('/')
    if len(r) == 1:
        return 'HOME:(top-level files)'
    if r[0] in ('agent_lanes_20261130', 'Downloads', 'tfm_inbox', 'agy_trial', '.claude') and len(r) > 2:
        return 'HOME:~/' + r[0] + '/' + r[1]
    return 'HOME:~/' + r[0]

WT=re.compile(r'^(/mnt/scratch/tfm_worktrees/(?:sub|api)/[^/]+|/mnt/scratch/tfm_worktrees/[^/]+|/home/michael/\.local/state/api-agents/worktrees/[^/]+|/mnt/scratch/[^/]+/[^/]+|/home/michael/agent_lanes_2026113?0?1?/[^/]+|/home/michael/[^/]+)')
TOPS=set()
import glob
for d in glob.glob('/home/michael/*')+glob.glob('/mnt/scratch/*')+glob.glob('/home/michael/agent_lanes_*/*'): TOPS.add(d)
stats = collections.defaultdict(lambda: collections.Counter())
man = collections.defaultdict(list)
ext = collections.defaultdict(collections.Counter)
cf_ex = collections.defaultdict(collections.Counter)
only_sha = {}
for l in open('/tmp/s96b_work/classified.tsv', errors='surrogateescape'):
    src, path, size, sha, cs, cp, cf, cn, nother, a1, sb, other = l.rstrip('\n').split('\t')
    k = gkey(src, path)
    s = stats[k]
    size = int(size)
    s['n'] += 1; s['b'] += size
    only = (nother == '0' and a1 == '-' and sb == '-')
    if only:
        s['on'] += 1; s['ob'] += size
        only_sha[sha] = size
    if sb != '-': s['sb'] += 1
    if a1 != '-': s['a1'] += 1
    if nother != '0': s['dup'] += 1
    if cs == 'Y': s['csha'] += 1
    if cp == 'Y': s['cpath'] += 1
    if cf != '-':
        mm = WT.match(path)
        root = mm.group(1) if mm else ''
        if cf == root or cf in TOPS:
            s['croot'] += 1; cf = '-'
        else:
            s['cfold'] += 1; cf_ex[k][cf] += 1
    if cn == 'Y': s['cname'] += 1
    if any(x == 'Y' for x in (cs, cp, cn)) or cf != '-':
        s['cany'] += 1
        if only: s['cany_only'] += 1; s['cany_only_b'] += size
    man[k].append(sha + '  ' + path)
    e = os.path.splitext(path)[1].lower() or '(none)'
    ext[k][e] += 1
out = []
for k, s in stats.items():
    mh = hashlib.sha256('\n'.join(sorted(man[k])).encode('utf-8', 'surrogateescape')).hexdigest()[:8]
    out.append(dict(k=k, mh=mh, ext=ext[k].most_common(4), cf=cf_ex[k].most_common(2), **s))
json.dump(out, open('/tmp/s96b_work/groups.json', 'w'))
print('groups', len(out), 'only-copy unique sha', len(only_sha), 'bytes', sum(only_sha.values()) / 1e9)
