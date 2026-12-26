**Replaced by `RUNBOOK_SER8_CACHE_l191a.md` (2026-12-25). Do not run the block below any more: it takes the practice records away from SER8.**

# Runbook: rebuild the console cache on VM101 and copy it to SER8 (s275a, 2026-12-11)

For the lead. Owner, 2026-12-11 07:43: "Rebuild the SER8 cache and copy it over. Touch only the console cache and its
copy target on SER8, nothing else there."

**Replaces `RUNBOOK_SER8_CACHE_s266a.md` and `_s258a.md`. Do not use an older one:** the copy block of s258a could delete
the metric receiver's `live/` folder, and neither held a lock during the whole copy.

**Order, after this package has landed:** part 1 on VM101, part 2 (the copy) and part 3 (pull, then check) on SER8. Part 2
reads `observation_console/ingest/cache_swap.sh` from VM101's main, so it needs the landing first.

**Two rules for the copy:**

- **One copy at a time.** A second copy or an undo is refused while one runs ("another copy or undo is working on ...").
- **Do not start or restart the receiver during a copy.** A receiver that already runs can keep running.

## State of SER8 (lane board, 2026-12-11; nothing re-read by s275a)

- Cache copied 08:13: 44 records, fingerprint `eb770570...`, no earlier cache, no `live/` folder.
- Console code: a clone of the public repository in `~/tfm_console_code`, made 08:22 to 08:24, at commit `6ccc4f3`.
- **O2-A met at 08:23:** 44 records, 0 left out. The server was left running on `127.0.0.1:7690`.

## Prior record

- Searched: `/bin/grep -rniE 'copy_to_ser8|rser8|SER8 cache|192\.168\.3\.24' docs logs/e2e_session`, the copy script, the extractor, row B111.
- Found: acceptance record of s196b, section 4 (the copy); `docs/SER8_ARCHIVE_INVENTORY.md` sections 1-2 and `docs/SER8_WEB_TERMINAL_20261202.md` (access); contract v1.3, trust chain.
- ALREADY RECORDED: the first copy and O2-A (`logs/lane_board/BOARD_LOG.txt:350`, `:354`); the folder `~/tfm_console_code` and its rules (owner 2026-12-11 08:20, `OWNER_RULING_four_track_lanes_20261209.txt:436-441`); VM101 cannot log in to SER8 (both access documents). NEW: the pull commands in part 2 (s258a); `live/` stays in the cache (s266a, owner ruling 2026-12-11 08:20); one lock for the whole copy (s275a).
- Not searched: SER8 itself. What is said here about SER8 comes from the lane board.

## Which way the copy goes

**Pull from SER8. Do not push from VM101.** `copy_to_ser8.sh` pushes to the alias `rser8`, and that cannot work today:
the alias is the relay `45.32.131.224:2005`, VM101 has no host key on file for it (checked 2026-12-11), and SER8
refused VM101's keys on its home address. Repairing that would change login files, which the ruling does not cover.
SER8 logging in to VM101 has worked for a long time (inventory section 2.2). Part 2 does the script's own steps from that side.

## What is read and written

| Machine | Read | Written |
|---|---|---|
| VM101 | the originals the manifest lists, under `/mnt/scratch/step5_replicates_20261208/`, `/mnt/scratch/step5_rerun_20261208/` and `~/run06r2c_20261206/`; `~/distributed_prng_analysis/observation_console/`; `~/distributed_prng_analysis/logs/o2_inputs/STEP5_EXPERIMENTS_SHA256SUMS.txt` | `~/tfm_observation_build/` only: `records/`, `cache_manifest.json`, `cache_manifest.json.sha256`, `SHA256SUMS` are replaced |
| SER8 | VM101's `~/tfm_observation_build/`, over ssh | `~/tfm_observation_cache/` (the cache), `~/tfm_observation_cache.incoming/` and `~/tfm_observation_cache.next/` (during the copy), `~/tfm_observation_cache.prev/` (the cache that was there before) |

Part 3 also updates `~/tfm_console_code/` by a pull. Nothing else is written on SER8. An older `~/tfm_observation_cache.prev/` is deleted, unless it holds a `live/` folder; then the copy stops.

## Part 1, on VM101: rebuild and check (about 10 seconds)

```
cd ~/distributed_prng_analysis && . ~/venvs/torch/bin/activate
git log -1 --oneline && git status --short observation_console
env -u TFM_O2_BUILD_DIR python3 -B observation_console/ingest/extract_step5.py --manifest logs/o2_inputs/STEP5_EXPERIMENTS_SHA256SUMS.txt --replace
bash observation_console/ingest/copy_to_ser8.sh --local-dest /tmp/tfm_observation_cache --dry-run | grep -v records/
cut -d' ' -f1 ~/tfm_observation_build/cache_manifest.json.sha256
```

- The status line shows no changed file.
- The extractor ends with `records written: 44; failures: 0`.
- The dry run writes nothing. It says `the console would show 44 records and leave out 0`, and `verified 44 records` twice: for the source, and for what would be copied.
- The last line is the fingerprint to paste into part 2. It is new at every rebuild.

## Part 2, on SER8: look first

In SER8's own terminal (the prompt must say `michael@SER8`):

```
hostname
ls -la ~/tfm_observation_cache ~/tfm_observation_cache.prev ~/tfm_observation_cache.incoming ~/tfm_observation_cache.next
ssh -o BatchMode=yes michael@192.168.3.177 hostname
```

- "No such file" is fine for `.prev`, `.incoming` and `.next`.
- A `live` folder in `~/tfm_observation_cache` is the Proxmox metric receiver's data. The copy carries it into the new cache by a rename. It must be a real folder: if `live`, or anything in it, is a link, the copy stops and says so.
- A `live` folder in `~/tfm_observation_cache.prev` came from an older copy. The copy will stop and print what to do.
- The third command must answer `zeus-ubuntu-vm` without asking anything. If it does not, stop: the address may have changed, or the login is not set up.

## Part 2, on SER8: copy

Paste the fingerprint into the first line. If it ends with `COPY FAILED`, read the line above it; it says what happened and what to do. If the copy was cut off in the middle (power, closed window), **do not delete any of these folders by hand**: run the block again. It first puts back what the cut left.

**The lock.** The whole block holds one lock on the home folder, rsync included. There is no lock file. The lock ends by itself when the last process of the copy ends, also after a closed window or a kill. If a copy is refused and none should be running, `pgrep -af 'cache_swap|rsync'` shows what is left of it; end that process. A transfer that stands still ends by itself after 5 minutes.

<!-- pull-block -->
```
WANT=PASTE_THE_FINGERPRINT_FROM_PART_1
N=tfm_observation_cache
FROM=michael@192.168.3.177
cd ~ && SWAP="$(ssh -o BatchMode=yes $FROM cat distributed_prng_analysis/observation_console/ingest/cache_swap.sh)" &&
( bash -c "$SWAP" cache_swap begin "$N" &&
rsync -a --checksum --timeout=300 -e "ssh -o BatchMode=yes" --include=/records/ --include='/records/**' --include=/cache_manifest.json --include=/cache_manifest.json.sha256 --include=/SHA256SUMS --exclude='*' $FROM:tfm_observation_build/ "$N.incoming/" &&
test "$(find "$N.incoming" -type f | wc -l)" -eq 47 &&
bash -c "$SWAP" cache_swap swap "$N" "$WANT" zeus-ubuntu-vm ) 9<. &&
echo "COPY DONE" || echo "COPY FAILED"
```

47 files: 44 records, the list of records, its fingerprint and the list of hashes.

`cache_swap.sh` is read from VM101 and run; it is not saved on SER8. It checks every hash and the fingerprint before it touches the old cache. `9<.` is what holds the lock from the first step to the last; do not leave it out.

To undo a copy that ended with `COPY DONE` (`live/` stays in place, the newer cache is deleted). **Do not undo after `COPY FAILED`:** the good cache is then usually still in use, and the undo would go back one too far.

<!-- undo-block -->
```
N=tfm_observation_cache
FROM=michael@192.168.3.177
cd ~ && SWAP="$(ssh -o BatchMode=yes $FROM cat distributed_prng_analysis/observation_console/ingest/cache_swap.sh)" &&
bash -c "$SWAP" cache_swap undo "$N" &&
echo "UNDO DONE" || echo "UNDO FAILED"
```

## Part 3, on SER8: update the console code and check O2-A again

O2-A: "At least one genuine completed experiment is displayed on SER8 with verified provenance and authentic Q2 data." It was met at 08:23 with the first copy; this checks it again with the landed code and the new copy.

The console code is the clone in `~/tfm_console_code`. Owner rules (2026-12-11 08:20): that one folder only; used only to serve the console page, on 127.0.0.1; no pipeline code is run from it; the commit it sits at is recorded; it is updated only by a pull after a landing.

1. Update the code, and record the commit it shows on the lane board:

   ```
   git -C ~/tfm_console_code status --short
   git -C ~/tfm_console_code pull --ff-only
   git -C ~/tfm_console_code log -1 --oneline
   ls ~/tfm_console_code/observation_console/ingest/cache_swap.sh
   ```

   The first command shows nothing. The commit is the landing of this package or a later one. If the pull refuses, stop; do not repair the clone by hand.
2. Stop the old server (Ctrl-C in its terminal; it still runs the old code), then start it from the updated folder: `cd ~/tfm_console_code && python3 -B observation_console/serve.py --port 7690` (it answers on SER8 only; Ctrl-C stops it).
3. In a second terminal:

   ```
   curl -s http://127.0.0.1:7690/api/o2/index | python3 -c "import json,sys; d=json.load(sys.stdin); print(len(d['records']), len(d['excluded']), d['cache_manifest']['sha256'], d['copied_at'])"
   ```

   Expect `44 0`, the part 1 fingerprint, and a copy time marked `recorded`.
4. In Chrome on SER8, open `http://127.0.0.1:7690/training` and choose `POST_1 / neural_net`. Expect:
   - the green word "verified" and the label "HISTORICAL";
   - both "yes" marks under "Where this record came from";
   - a time at "record copied here at";
   - layer sizes 89, 134, 115, 57, 1.
5. O2-A still holds when steps 3 and 4 both hold. The matching fingerprint says these are the records built on VM101. The acceptance run checked the same content there against the original files.
6. Save a screenshot as evidence.

## What was tested

Both blocks are run by `tests/test_console_o2_cache_swap.py`, taken from this file, in temporary folders on VM101 with a stand-in for ssh, also with a second block started while the first one copies. Nothing was run on SER8 by s275a.
