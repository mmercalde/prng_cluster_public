# Runbook: practice records into the console, and the copy to SER8 (l191a, 2026-12-25)

For the lead. **Replaces `RUNBOOK_SER8_CACHE_s275a.md` for every copy from now on.** Two things of the older one no longer hold: its fixed "47 files" and its "44 records" as the whole content of the cache.

What stays as it is: the pull goes from SER8 (VM101 cannot log in there), one copy at a time, do not start or restart the metric receiver during a copy, `live/` is never touched, and no `~/tfm_observation_cache*` folder is deleted by hand after a cut.

## Prior record

- Searched: the older runbook, `copy_to_ser8.sh`, `cache_swap.sh`, rows B111, B112, B118.
- ALREADY RECORDED: the way of the copy, the lock, `live/`. NEW: part 1 (the import), the second fingerprint. CHANGES A RULING: none.
- Not searched: SER8 and VM101 themselves.

## What is read and written

| Machine | Read | Written |
|---|---|---|
| VM101 | `/home/michael/practice_second/` (for reading only; no lock, no card, lowest priority) | `~/tfm_observation_build/practice/` only |
| SER8 | VM101's `~/tfm_observation_build/`, over ssh | `~/tfm_observation_cache/` and its `.incoming`, `.next`, `.prev` |

**The 44 older records are not rebuilt.** Do not run `extract_step5.py` for this.

## Part 1, on VM101: import (first time and each later time)

The first time: after the landing. Later: after the end of each retrain, or whenever wanted. The run goes on.

```
cd ~/distributed_prng_analysis && . ~/venvs/torch/bin/activate
git log -1 --oneline && git status --short observation_console
free -g | head -2
env -u TFM_O2_BUILD_DIR OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -B observation_console/ingest/import_practice.py
bash observation_console/ingest/copy_to_ser8.sh --local-dest /tmp/tfm_observation_cache --dry-run | grep -v -e records/ -e practice/
cut -d' ' -f1 ~/tfm_observation_build/cache_manifest.json.sha256
sha256sum < ~/tfm_observation_build/practice/SHA256SUMS | cut -d' ' -f1
```

- The status line shows no changed file.
- The import names how many records it has, and each thing it left out with the reason. While the first training or a retrain is still going on, "left out" is right.
- "attribution records: 7 of 9 cycles" counts the cycles whose own record of what the model leaned on was taken; the lines after it give the reason for each of the others. About 140 KB per cycle with 1,100 survivors. When the cache's 100 MB are full, the later ones are left out and named.
- **How to make room** (also when the import ends with "OVER THE LIMIT"): choose a run that the page need not show any more, take its entry out of `practice_experiments.json`, move its folder `~/tfm_observation_build/practice/<id>` out of `~/tfm_observation_build`, and import again. Taking out the entry alone frees nothing. The run itself is not touched.
- "draws: 148 of 153 sealed ones, 0 with the ranking of all numbers; neural nets: 3 of 3 trainings": a draw that is not released yet is only named. About 8 KB per draw.
- "story: cycles: 300, of them with something missing: 0" (the same for requests and verdicts): what of the run's story was taken; the page names what is missing and why. About 1.6 KB per cycle. A run that was imported earlier gets it with the next ordinary import; its other records stay as they are.
- "kept as first imported; its source reads differently now" means: a finished record of the run changed afterwards. Report it.
- The dry run writes nothing. It says `the console would show 44 records and leave out 0`. That is the older list; the practice records are checked against their own list.
- The last two lines are the two fingerprints for part 2. The first one stays the same as long as the 44 are not rebuilt. The second is new at every import.

**The ranking of all 1,000 numbers, for the map** (l209a), once, after the run has ended and after the import above. It reads the run only, is one process at the lowest priority with one thread, and uses no card. A draw that has its ranking is not made again. About 0.7 s per draw and 0.6 GB (measured on the Kamrui), so about 4 minutes for 300 draws:

```
cd ~/distributed_prng_analysis && . ~/venvs/torch/bin/activate && env -u TFM_O2_BUILD_DIR OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B observation_console/ingest/import_practice.py --rankings
```

A ranking that does not begin with the sealed pools is refused, and the page shows the sealed pool with that reason. Afterwards take the second fingerprint again (last line above) and copy (part 2).

Another experiment: add an entry to `observation_console/ingest/practice_experiments.json` (id, label, class `synthetic`, its folders).

## Part 2, on SER8: copy

In SER8's own terminal (the prompt must say `michael@SER8`). Look first:

```
hostname
ls -la ~/tfm_observation_cache ~/tfm_observation_cache.prev ~/tfm_observation_cache.incoming ~/tfm_observation_cache.next
ssh -o BatchMode=yes michael@192.168.3.177 hostname
```

"No such file" is fine for the last three folders. The third command must answer `zeus-ubuntu-vm` without asking anything; otherwise stop.

Then paste both fingerprints and run the block. Do not import on VM101 meanwhile; if it happens, the block ends with `COPY FAILED` and the old cache stays.

<!-- pull-block -->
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

There is no fixed number of files: the block compares each file with its list, both ways. After `COPY FAILED`, read the line above it and run the block again. A copy that was cut off is put back by the next run.

To undo a copy that ended with `COPY DONE` (never after `COPY FAILED`):

<!-- undo-block -->
```
N=tfm_observation_cache
FROM=michael@192.168.3.177
cd ~ && SWAP="$(ssh -o BatchMode=yes $FROM cat distributed_prng_analysis/observation_console/ingest/cache_swap.sh)" &&
bash -c "$SWAP" cache_swap undo "$N" &&
echo "UNDO DONE" || echo "UNDO FAILED"
```

## Part 3, on SER8: the page

First time only, after the landing (the page must have the new code):

1. `git -C ~/tfm_console_code status --short` (shows nothing), `git -C ~/tfm_console_code pull --ff-only`, `git -C ~/tfm_console_code log -1 --oneline` (record the commit on the lane board).
2. Stop the old server with Ctrl-C in its terminal, then: `cd ~/tfm_console_code && python3 -B observation_console/serve.py --port 7690`

Each time:

3. Reload `http://127.0.0.1:7690/training`. A later import needs no new start of the server.
4. Check:

   ```
   curl -s http://127.0.0.1:7690/api/o2/index | python3 -c "import json,sys; d=json.load(sys.stdin); print(len(d['records']), len(d['excluded']))"
   curl -s http://127.0.0.1:7690/api/o2/practice | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['list'].get('sha256'), len(d['excluded'])); [print(x['id'], 'first training' if x['first'] else 'no first training yet', len(x['retrains']), 'retrains', x['progress']['draws_graded'], 'draws') for x in d['experiments']]"
   ```

   Expect `44 0`, then the second fingerprint and `0`, then the line of today's run.

5. The full recording of a training: open "First training" or "Training of retrain n", then the fold of a family. The charts are drawn when the fold is
   opened. For the neural net, "Figure" chooses what is shown for each layer and "Step" chooses the weight histograms. A training that ran without the
   recording says so in one sentence and shows its last ten rounds.
