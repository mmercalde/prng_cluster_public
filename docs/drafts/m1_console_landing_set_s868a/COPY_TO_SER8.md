# After the landing: the practice run onto the console's page

From `docs/drafts/console_o2_20261211/RUNBOOK_SER8_CACHE_l191a.md`. Order: A on VM101, B and C on SER8. **[WRITES ON SER8]** marks each command that does. The lead runs it. Nothing here has been run on either machine.

**A. VM101** (after both pushes; reads the run, writes only `~/tfm_observation_build/practice/`)
```
cd ~/distributed_prng_analysis && . ~/venvs/torch/bin/activate
git log -1 --oneline && git status --short observation_console
free -g | head -2
env -u TFM_O2_BUILD_DIR OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -B observation_console/ingest/import_practice.py
bash observation_console/ingest/copy_to_ser8.sh --local-dest /tmp/tfm_observation_cache --dry-run | grep -v -e records/ -e practice/
cut -d' ' -f1 ~/tfm_observation_build/cache_manifest.json.sha256
sha256sum < ~/tfm_observation_build/practice/SHA256SUMS | cut -d' ' -f1
```
Good: the landing's commit and no changed file; `practice_second: N records` (what is left out has its reason; for a running retrain that is right) and `... fingerprint of the list: ...`; `the console would show 44 records and leave out 0`; then fingerprint 1 and fingerprint 2.

**B. SER8, the copy.** Look first; the last command must answer `zeus-ubuntu-vm` without asking:
```
hostname
ls -la ~/tfm_observation_cache ~/tfm_observation_cache.prev ~/tfm_observation_cache.incoming ~/tfm_observation_cache.next
ssh -o BatchMode=yes michael@192.168.3.177 hostname
```
**[WRITES ON SER8: `~/tfm_observation_cache` and its `.incoming`, `.next`, `.prev`]** Put in both fingerprints:
```
WANT=PASTE_THE_FIRST_FINGERPRINT
PRACTICE=PASTE_THE_SECOND_FINGERPRINT
N=tfm_observation_cache
FROM=michael@192.168.3.177
cd ~ && SWAP="$(ssh -o BatchMode=yes $FROM cat distributed_prng_analysis/observation_console/ingest/cache_swap.sh)" &&
( bash -c "$SWAP" cache_swap begin "$N" &&
rsync -a --checksum --timeout=300 -e "ssh -o BatchMode=yes" --include=/records/ --include='/records/**' --include=/practice/ --include='/practice/**' --include=/cache_manifest.json --include=/cache_manifest.json.sha256 --include=/SHA256SUMS --exclude='*' $FROM:tfm_observation_build/ "$N.incoming/" &&
test "$(sha256sum < "$N.incoming/practice/SHA256SUMS" | cut -d' ' -f1)" = "$PRACTICE" &&
bash -c "$SWAP" cache_swap swap "$N" "$WANT" zeus-ubuntu-vm ) 9<. &&
echo "COPY DONE" || echo "COPY FAILED"
```
Good: `COPY DONE`. At `COPY FAILED`: read the line above it, run the block again. Undo: the runbook's undo block.

**C. SER8, the page**
1. First time only: `git -C ~/tfm_console_code status --short` (prints nothing); **[WRITES ON SER8]** `git -C ~/tfm_console_code pull --ff-only`; `git -C ~/tfm_console_code log -1 --oneline` (the landing's commit; put it on the lane board). Ctrl-C in the old server's terminal, then `cd ~/tfm_console_code && python3 -B observation_console/serve.py --port 7690`.
2. Each time: reload `http://127.0.0.1:7690/training`, then
```
curl -s http://127.0.0.1:7690/api/o2/index | python3 -c "import json,sys; d=json.load(sys.stdin); print(len(d['records']), len(d['excluded']))"
curl -s http://127.0.0.1:7690/api/o2/practice | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['list'].get('sha256'), len(d['excluded'])); [print(x['id'], 'first training' if x['first'] else 'no first training yet', len(x['retrains']), 'retrains', x['progress']['draws_graded'], 'draws') for x in d['experiments']]"
```
Good: `44 0`; then fingerprint 2 and `0`; then `practice_second first training ... retrains ... draws`.

**Again after each retrain:** A whole, B whole, C.2. No new pull, no new start of the server. Fingerprint 1 stays, fingerprint 2 is new each time. No import on VM101 while B copies.

**Never touched:** the run's folder `/home/michael/practice_second` (only read); the 44 old records (do not run `extract_step5.py`); `live/` on SER8; the metric receiver is not started or restarted during a copy. The older runbook `RUNBOOK_SER8_CACHE_s275a.md` is not used any more: its block takes the practice records off SER8.
