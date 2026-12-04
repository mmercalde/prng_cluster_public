#!/usr/bin/env python3
"""Classify never-on-main files: citation on main HEAD and copies. Output classified.tsv
cols: src, path, size, sha256, cited_sha, cited_path, cited_folder, cited_name, ncopies, copy_elsewhere_example
"""
import re, os, sys, glob, json, collections

corpus = open('/tmp/s96b_work/main_corpus.txt', 'rb').read().decode('utf-8', 'replace')
hexset = set(m[:8] for m in re.findall(r'(?<![0-9a-f])[0-9a-f]{8,64}(?![0-9a-f])', corpus))
toks = set()
for m in re.findall(r'[~A-Za-z0-9_.+\-/{}*]+', corpus):
    m = m.strip('.,:;)(`\'"*')
    if '/' in m or '.' in m:
        toks.add(m.replace('~/', '/home/michael/', 1) if m.startswith('~/') else m)
names = set()
abs_dirs = set()
rel = set()
for t in toks:
    t2 = t.rstrip('/')
    b = t2.rsplit('/', 1)[-1]
    if b:
        names.add(b)
    if t2.startswith('/'):
        abs_dirs.add(t2)
    if '/' in t2:
        rel.add(t2.lstrip('./'))

MAINP='/home/michael/distributed_prng_analysis/'
GENERIC_DIRS=set(['/home/michael','/home/michael/distributed_prng_analysis','/mnt/scratch','/mnt/scratch/tfm_worktrees','/mnt/scratch/tfm_worktrees/sub','/mnt/scratch/tfm_worktrees/api','/home/michael/tfm_worktrees','/home/michael/tfm_worktrees/sub','/home/michael/tfm_worktrees/api','/home/michael/.local/state/api-agents/worktrees','/home/michael/.local/state/api-agents','/home/michael/.local','/home/michael/.local/state'])
WT_ROOT_RE=re.compile(r'^(/mnt/scratch/tfm_worktrees/(?:sub|api)/[^/]+|/mnt/scratch/tfm_worktrees/[^/]+|/home/michael/\.local/state/api-agents/worktrees/[^/]+|/home/michael/[^/]+)')
GENERIC = set('README.md __init__.py SHA256SUMS run.log out.txt stdout.txt stderr.txt pytest.log log.txt config.json summary.json report.md manifest.json'.split())

def classify(path, sha):
    cs = 'Y' if sha[:8] in hexset else '-'
    parts = path.strip('/').split('/')
    cp = '-'
    for i in range(1, len(parts) - 1):
        if '/'.join(parts[i:]) in rel:
            cp = 'Y'; break
    if path in abs_dirs:
        cp = 'Y'
    cf = '-'
    for i in range(len(parts) - 1, 2, -1):
        d = '/' + '/'.join(parts[:i])
        if d in GENERIC_DIRS:
            break
        if d in abs_dirs:
            cf = d; break
    if cf == '-' and path.startswith(MAINP):
        rp = path[len(MAINP):].split('/')
        for i in range(len(rp) - 1, 1, -1):
            d = '/'.join(rp[:i])
            if d in rel:
                cf = 'main:' + d; break
    if cf == '-':
        # worktree-relative folder citation (e.g. docs/drafts/x/ or logs/y/ inside a worktree)
        for root in WT_ROOT_RE.findall(path)[:1]:
            rp = path[len(root):].lstrip('/').split('/')
            for i in range(len(rp) - 1, 1, -1):
                d = '/'.join(rp[:i])
                if d in rel:
                    cf = 'rel:' + d; break
    b = parts[-1]
    cn = 'Y' if (b in names and b not in GENERIC) else '-'
    return cs, cp, cf, cn

rows = []
for f in glob.glob('/tmp/s96b_work/sc/*.tsv') + glob.glob('/tmp/s96b_work/hm/*.tsv') + ['/tmp/s96b_work/main_ignored.tsv'] + glob.glob('/tmp/s96b_work/ig/*.tsv') + glob.glob('/tmp/s96b_work/ig2/*.tsv') + glob.glob('/tmp/s96b_work/nr2/*.tsv'):
    src = f.split('/')[-2] if '/ig/' in f or '/ig2/' in f or '/nr2/' in f or '/sc/' in f or '/hm/' in f else 'main_ignored'
    for l in open(f, errors='surrogateescape'):
        x = l.rstrip('\n').split('\t')
        if len(x) != 7:
            continue
        rows.append((src,) + tuple(x[1:]))

ROOT_RE=re.compile(r'^(/mnt/scratch/tfm_worktrees/(?:sub|api)/[^/]+|/mnt/scratch/tfm_worktrees/[^/]+|/home/michael/\.local/state/api-agents/worktrees/[^/]+|/home/michael/distributed_prng_analysis|/mnt/scratch/[^/]+|/home/michael/agent_lanes_2026113?0?1?/[^/]+|/home/michael/[^/]+)')
RC={}
def rootof(p):
    m=ROOT_RE.match(p)
    return m.group(1) if m else p
bysha = collections.defaultdict(list)
for r in rows:
    if r[3] not in ('ERR', '-', 'SKIPPED-KEYPAT'):
        bysha[r[3]].append(r[1])
a1 = set()
for fn in ('/tmp/s93b_scan.jsonl', '/tmp/s93b_scan_extra.jsonl'):
    for l in open(fn):
        d = json.loads(l)
        for x in d.get('files', []) or []:
            if x.get('sha256'):
                a1.add(x['sha256'])

sb=set(open('/tmp/s96b_work/sb_sha.txt').read().split())
sbsrc=set(l.split('\t')[3].strip() for l in open('/home/michael/tfm_state_backup/MANIFEST_INCLUDED.tsv') if l.count('\t')>=3)
with open('/tmp/s96b_work/classified.tsv', 'w', errors='surrogateescape') as o:
    for r in rows:
        src, path, size, sha, blob, inm, kind = r
        if inm == 'Y' or kind != 'file':
            continue
        cs, cp, cf, cn = classify(path, sha)
        L = bysha.get(sha, [])
        myroot = rootof(path)
        if len(L) <= 1:
            nother = 0; others = []
        else:
            rc = RC.get(sha)
            if rc is None:
                rc = collections.Counter(rootof(q) for q in L); RC[sha] = rc
            nother = len(rc) - (1 if myroot in rc else 0)
            others = []
            if nother:
                for q in L:
                    if rootof(q) != myroot:
                        others = [q]; break
        o.write('\t'.join([src, path, size, sha, cs, cp, cf, cn, str(nother), 'A1' if sha in a1 else '-', 'SB' if sha in sb else ('SBpath' if path in sbsrc else '-'), others[0] if others else '-']) + '\n')
print('rows', len(rows))
