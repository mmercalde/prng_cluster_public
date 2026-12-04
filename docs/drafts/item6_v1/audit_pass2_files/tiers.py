import re
exec(open('/tmp/s96b_work/tally.py').read().split('seen = {}')[0])
T1=re.compile(r'^(/home/michael/(bin/|tfm_state_backup_units/|\.claude/skills/|tfm_skill_[^/]*$|Downloads/[^/]*$|Downloads/f1_lease[^/]*/|[^/]*$)|/mnt/scratch/(tfm_worktrees/_(records|staging|proof|review|read|briefs)/|[^/]*$|s91/[^/]*$|s91/gates/|s92/[^/]*$|s92/proof\d*/[^/]*$))')
T2=re.compile(r'^(/mnt/scratch/tfm_worktrees/rig-gpu-fault/logs/|/home/michael/(run[A-Z0-9]+_evidence_[^/]*|run4_(attempt|confirm)[^/]*|miner_[^/]*|gate12_[^/]*|worker_log_snapshots|skipsw_(blocks|survey)|attempt6_riglogs_[^/]*|d6_[^/]*|pause_backup_[^/]*|rig_save_[^/]*)/|/mnt/scratch/tfm_worktrees/(ch14-learn/data|e2e-grader/data|e2e-vote/data|pwc-offset/logs)/)')
bk={}; t={1:[0,0],2:[0,0],3:[0,0]}
for l in open('/tmp/s96b_work/classified.tsv', errors='surrogateescape'):
    src, path, size, sha, cs, cp, cf, cn, nother, a1, sb, other = l.rstrip('\n').split('\t')
    if NONTFM.search(path) or THIRD.search(path) or ARCHIVE.search(path) or sb!='-' or sha in bk: continue
    size=int(size); bk[sha]=1
    k=1 if T1.search(path) else (2 if T2.search(path) else 3)
    t[k][0]+=1; t[k][1]+=size
for k,v in t.items(): print(k, v[0], round(v[1]/1e9,3),'GB')
print(len(bk))
