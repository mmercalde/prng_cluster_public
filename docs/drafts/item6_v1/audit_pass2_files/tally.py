#!/usr/bin/env python3
import re, collections, json
NONTFM = re.compile(r'^/home/michael/(Downloads/uup24h2/|Desktop/|backups/dadvoice/|ml_scripts/(cuda_|cudnn)|'
    r'(FreeCAD\.AppImage|VMware-[^/]*|cmake-[^/]*\.tar\.gz|sunshine[^/]*|Win11_[^/]*|dad_[^/]*|reply\.wav|finetune[^/]*\.log|dots_tts\.log|voicemail_prep\.py|'
    r'voice_clone_ui\.py|tts_server[^/]*|omnivoice_tts\.log|start_voice_clone\.sh|install_zeus_(vmware|sunshine|freecad)\.sh|install_sunshine_flatpak\.sh|'
    r'sideload_libstdcpp_sunshine\.sh|package-lock\.json|cuda-keyring[^/]*|claude-api-agents[^/]*\.tar\.gz|PIECE_MATCHER[^/]*|dsh-home-backup[^/]*|dsh\.log|chat\.log|test_inference\.py)$|'
    r'Downloads/(VMware[^/]*|test_john2?\.wav|test_filler\.wav|bonnie_final\.mp4|dad_[^/]*|26100[^/]*|piece_matcher_docs\.tar\.gz))')
THIRD = re.compile(r'(/models/DeepSeek-[^/]*\.gguf$|^/home/michael/Downloads/(TestU01|guideshorttestu01))')
ARCHIVE = re.compile(r'^/home/michael/(latest_working_backup\.tar\.gz|prng_COMPLETE_backup_[^/]*\.tar\.gz|backups/stable_pre_sieve_[^/]*\.tar\.gz)$')
seen = {}
bk = {}
bkd = collections.Counter()
cat = collections.defaultdict(lambda: [0, 0])
disk = collections.defaultdict(lambda: [0, 0])
small_text = re.compile(r'\.(md|txt|log|json|jsonl|patch|diff|py|sh|out|csv|tsv|yaml|yml|toml|cfg|ini)$', re.I)
tierA = [0, 0]; tierB = [0, 0]
cited_only = [0, 0]
for l in open('/tmp/s96b_work/classified.tsv', errors='surrogateescape'):
    src, path, size, sha, cs, cp, cf, cn, nother, a1, sb, other = l.rstrip('\n').split('\t')
    size = int(size)
    if NONTFM.search(path):
        c = 'non-TFM'
    elif THIRD.search(path):
        c = 'third-party'
    elif ARCHIVE.search(path):
        c = 'old home/tree archive'
    else:
        c = 'TFM'
    only = (nother == '0' and a1 == '-' and sb == '-')
    if c=='TFM' and sb=='-' and sha not in bk:
        bk[sha]=size; bkd['sdb' if path.startswith('/mnt/scratch/') else 'sda2']+=size
    if not only:
        continue
    cat[c][0] += 1; cat[c][1] += size
    if c != 'TFM' or sha in seen:
        continue
    seen[sha] = size
    d = 'sdb /mnt/scratch' if path.startswith('/mnt/scratch/') else 'sda2 /'
    disk[d][0] += 1; disk[d][1] += size
    if size < 5_000_000 and small_text.search(path):
        tierA[0] += 1; tierA[1] += size
    else:
        tierB[0] += 1; tierB[1] += size
    if cs == 'Y' or cp == 'Y':
        cited_only[0] += 1; cited_only[1] += size
print('only-copy by category (not deduped):')
for k, v in cat.items(): print(f'  {k}: {v[0]} files {v[1]/1e9:.2f} GB')
print('TFM only-copy deduped by sha256, by disk:')
for k, v in disk.items(): print(f'  {k}: {v[0]} files {v[1]/1e9:.2f} GB')
print(f'  total {len(seen)} files {sum(seen.values())/1e9:.2f} GB')
print(f'tier A small text (<5MB, text ext): {tierA[0]} files {tierA[1]/1e9:.3f} GB; tier B rest: {tierB[0]} files {tierB[1]/1e9:.2f} GB')
print(f'file-level cited (sha prefix or path) among TFM only-copy: {cited_only[0]} files {cited_only[1]/1e9:.3f} GB')
print(f'BACKUP SET (TFM, never on main, not in state backup, one copy per sha256): {len(bk)} files {sum(bk.values())/1e9:.2f} GB; first-seen disk:', {k: round(v/1e9,2) for k,v in bkd.items()})
