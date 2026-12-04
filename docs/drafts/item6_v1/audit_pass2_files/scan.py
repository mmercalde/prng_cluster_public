#!/usr/bin/env python3
"""Read-only hasher for task s96b. Usage:
  scan.py nonrepo LABEL ROOT OUT.tsv   -> hash every file not inside a nested git repo; list repos to OUT.repos
  scan.py list LABEL LISTFILE OUT.tsv  -> hash each NUL-separated path in LISTFILE
Columns: label, path, size, sha256, gitblob, in_main_history(Y/N), kind
"""
import hashlib, os, sys, re
from concurrent.futures import ThreadPoolExecutor

MAIN = set(open('/tmp/s96b_work/main_blobs.txt').read().split())

KEYPAT=re.compile(r'(/keys?/|/\.ssh/|\.pem$|\.key$|/id_(rsa|ed25519|ecdsa)|credential|secret|token|\.env$|api[_-]?key|/claude-api-agents/)', re.I)
def h(path):
    if KEYPAT.search(path):
        return (path, -1, 'SKIPPED-KEYPAT', '-', 'N', 'skipped')
    try:
        st = os.lstat(path)
    except OSError as e:
        return (path, -1, 'ERR', 'ERR', 'N', 'err:' + e.__class__.__name__)
    import stat
    if stat.S_ISLNK(st.st_mode):
        t = os.readlink(path).encode()
        b = hashlib.sha1(b'blob %d\0' % len(t) + t).hexdigest()
        return (path, len(t), hashlib.sha256(t).hexdigest(), b, 'Y' if b in MAIN else 'N', 'symlink')
    if not stat.S_ISREG(st.st_mode):
        return (path, st.st_size, '-', '-', 'N', 'special')
    s2, s1 = hashlib.sha256(), hashlib.sha1(b'blob %d\0' % st.st_size)
    try:
        with open(path, 'rb') as f:
            while True:
                c = f.read(1 << 20)
                if not c:
                    break
                s2.update(c); s1.update(c)
    except OSError as e:
        return (path, st.st_size, 'ERR', 'ERR', 'N', 'err:' + e.__class__.__name__)
    b = s1.hexdigest()
    return (path, st.st_size, s2.hexdigest(), b, 'Y' if b in MAIN else 'N', 'file')

def main():
    mode, label, src, out = sys.argv[1:5]
    paths, repos = [], []
    if mode == 'nonrepo':
        for dp, dns, fns in os.walk(src):
            if dp != src and ('.git' in dns or '.git' in fns):
                repos.append(dp); dns[:] = []; continue
            if dp == src and ('.git' in dns or '.git' in fns):
                repos.append(dp); dns[:] = []; continue
            dns[:] = [d for d in dns if d != '.git']
            for fn in fns:
                paths.append(os.path.join(dp, fn))
            # symlinked dirs are not followed by os.walk; record them as symlinks
            for d in list(dns):
                p = os.path.join(dp, d)
                if os.path.islink(p):
                    paths.append(p)
    else:
        paths = [p for p in open(src, 'rb').read().decode('utf-8', 'surrogateescape').split('\0') if p]
    with ThreadPoolExecutor(12) as ex, open(out, 'w') as o:
        for r in ex.map(h, paths):
            o.write('\t'.join([label] + [str(x) for x in r]) + '\n')
    if mode == 'nonrepo':
        with open(out + '.repos', 'w') as o:
            o.write('\n'.join(repos) + ('\n' if repos else ''))

main()
