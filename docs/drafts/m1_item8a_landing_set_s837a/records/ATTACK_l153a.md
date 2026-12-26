# l153a: attack on item 8 part A, the state backup that waits (package lt08)

## Prior record

**Searches run.** `grep`/a small Python search over `docs/*.md` and `docs/exchange/**/*.md` for `state backup` near stage/candidate/release/draw, `unreleased draw`, `secs=`; `grep` for `tfm_state_backup`, `data/dataset_staging`, `stage_release` over the tree at `1b618e0`; `docs/TODO_CONSOLIDATED.md:464` (row B139) and `:580` (row C18) read; `docs/BACKUP_RECORD_20261204.md:1-60` read. That covers the catalog, rulings, proposals, chapters, audits, to-do, backlog and leads files by name pattern, without reading each hit.

| Item | Label |
|---|---|
| The backup must not carry an unreleased draw off VM101 | ALREADY RECORDED, row B139 part (1), `docs/TODO_CONSOLIDATED.md:464` |
| The whole backup waits, instead of skipping the staged files | CHANGES A RULING. B139 holds his 2026-12-11 9:52 words: "must SKIP the staged, unreleased files and copy everything else; they do not refuse the whole run". The brief cites his later words of 2026-12-24 6:51 PM, which I could not read (ruling file is not in Git). The READY cites B139 but does not say this. |
| "raw fetched pages count as unreleased and start a hold" | ALREADY RECORDED, `docs/TFM_HANDOFF_ARCHIVE_20261211_20261219.md:226`. It bears on finding B1. |
| B1, B2, G1 to G7 below | NEW |

**Not searched:** VM101, the real installed script and its settings, the timer unit, the ruling files in `logs/`, the private repository, the first build's own attack (see point 1).

## What was run, and safety

Inputs: `sha256sum -c --quiet SHA256SUMS_lead` rc 0; `pkg/` and `first/` are the same. Base `1b618e0`; `package_lt08.diff` applies to it. One tree, `/tmp/l153a_work/tree` (without `docs/`).
All probes run the script in its real mode, not only `--dry-run`, in made-up home folders. `ssh`, `rsync`, `git` and the notice script are stand-ins first on PATH (`out/p1_basic.txt`: the four paths, and an `ssh` to another host stops in the stand-in). The "Zeus host" and "GitHub" are two folders in the same made-up home. Real programs behind the stand-ins: `rsync` between two of those folders, and read-only `git ls-files` on a made-up folder. Commit, remote and push are imitated, so real Git behaviour of copy 2 is not tested.
Stages are made with the project's own `scripts/stage_release.py --stage`, dry runs with its own `daily3_scraper.py`, with the made-up pages of `tests/test_scraper_u4.py`. The scraper's stager is that test's stand-in, because U3 is not on main. Releases are imitated by moving the pointer and adding the record lines.
Fixed paths: `tests/test_state_backup_defer.py` and the helpers used from `tests/test_scraper_u4.py` hold no `/home/michael/...` path; their roots come from `tempfile` (`:76` and `setUp`).

## Findings

**BREAK 2**

- **B1. After one scraper dry run that fetches, the backup waits with no end.** (`out/p4_dryrun.txt`)
  The dry run leaves `data/dataset_staging/` and `predictions/outcome_known.jsonl` but never makes the stage lock file. The script then says `stage-lock-missing` (`tfm_state_backup.sh:256-257, 400-407`): still waiting 0, 2, 24, 168 and 720 hours later. Making the lock file by hand only changes the word to `stage-incomplete` (`:327-332`). It ended only when those draws were staged and released, and the next dry run started it again. Real stages are switched off on this commit (`scripts/stage_release.py`, `REAL_WRITES_DISABLED`), so nothing available today ends it, short of deleting the known log, which must not be deleted. A dry run that finds no new draw does the same.
  With the shipped settings the dry run only prints its plan and leaves nothing, so the backup is not affected until the fetch limits are set.
- **B2. The READY's hand-landing step would install the made-up address.** The READY says to put "the executable delivered here" at `~/bin/tfm_state_backup.sh`. That file has `192.0.2.10` as its built-in Zeus address (`:89`). With no `COPY1_DEST` line in the settings, which the script calls optional, copy 1 fails on every run (`out/p8_mask.txt`). Whether VM101's settings have that line is not known here. Landing the **diff** avoids this; see point 7.

**GAP 7**

- **G1. A version file that no record explains is copied.** The status check never looks at the version files themselves. The draw got into both copies in three made-up states (`out/p5_odd.txt`): a stage killed just before the candidate pointer and then `predictions/` deleted; the same with only the known log deleted; a newer version file that changes a stored draw. Each needs a second fault, or a program that does not exist today. Not named in the READY.
- **G2. The notice can say something untrue.** "Deferred for at least 6 hours" is counted from the last good backup (`:376`), not from the first wait. Machine off for 10 hours, or 8 hours of failed backups: the very first wait sends that text at once (`out/p6_notice.txt`).
- **G3. The later notices repeat.** They come every 24 hours (hours 6, 30, 54), not once more. If the timer is 3 seconds early, the second comes at hour 32.
- **G4. The shutdown limits changed, which the requirement does not ask for.** A shutdown run is now cut at 73 s instead of 80 s (`:68-76`). Measured with a limit of 12 s and 10.5 s of reading: the installed script finishes with both copies ok; the new one is killed, both copies `fail(script rc=124)`, with a FAILED notice (`out/p7_shutdown.txt`). There is a reason for the change: the installed worst case (5+80+3+8 = 96 s) is over the unit's 90 s. The READY does not say it changes a run with no draw waiting.
- **G5. The lock is held for the whole collecting, and a stage waits without a word.** Details in point 5. The READY does not give a time.
- **G6. Twelve of 32 planted faults are not caught** by the package's tests (point 11).
- **G7. The change against row B139 is not labelled** in the READY (see Prior record).

**NIT 4**

- N1. A shutdown run whose limit was used up waiting for its own lock ends with exit 0 and no status line (`:73`). With the default 75 s this cannot happen.
- N2. A run killed inside the same-second branch would leave a `.collect-*` folder that nothing removes (`:1000-1002`). By reading.
- N3. The READY has no `Base:` line and no line for proof folders, which `CLAUDE.md` asks for. Its logs under `/tmp` are not on this machine, so its red run was not checked.
- N4. Nothing tells him that a wait has ended; he sees it only in the status file.

## The points

**1. The earlier attack.** `attack1/` holds no probes, planted faults, findings or logs, only the build brief and the installed script. So there was nothing of that kind to rerun. The four points of that brief instead:

| Point | Result | Run |
|---|---|---|
| Only the released pointer: runs as today | fixed | `out/p2_today.txt` |
| Any other sign without the lock: waits | done as written; it causes B1 | `out/p4_dryrun.txt` |
| First stage ever during the collecting: new copy thrown away, nothing sent | fixed | `out/p3_race.txt`, first ever, points 1 to 9 |
| The rest as it was; one diff | package tests 10 of 10 green; the diff gives the delivered script | `out/suite_new.log`, `out/p8_mask.txt` |

**2 and 9. The machine as it is today: the same.** 13 steps, installed against new: first run, nothing changed, one file changed, ledger changed, ssh, rsync and push failing, settings gone and back, a shutdown, a bad option, a manual run, main tree gone. Compared: exit code, status line, printed text, every file of both copies, hard links, work folder, ledger stamp, notices, clean-up of old copies, and the commands in order. Nothing differs apart from times. The one difference found elsewhere is G4.

**3. An unreleased draw in a copy.**

| Way | Runs | Draw in a copy |
|---|---|---|
| Stage killed before each of its 12 durable steps, and one not killed | 13 | none |
| Stage begins at 15 points of a run, lock file there | 15 | none (the stage waits, or begins after the last read) |
| The same, first stage ever | 15 | none |
| Pointer broken, unreadable, a link, gone, or with a second name; lock a link, folder, unreadable, deleted or busy; `predictions` a file | 13 | none; all wait |
| Lock holder killed | 1 | none; the lock is free at once |
| Clock two days back, draw pending | 1 | none; waits |
| Two backups at once | 1 | not a stage case; the second says `skipped(locked)` |
| Record or folder deleted after a killed stage; changed stored draw | 3 | **yes, G1** |

After each wait checked here, both copies were the same byte for byte. In the kill runs an over-age copy was still there, so the clean-up had not run.

**4. After a dry run.** It waits without an end (B1). It need not: the backup never collects those folders. `predictions/` and `data/` of the main tree only reach the "ignored directory" line, with a file count and total size (`:857`; `CONFIG_DIRS` at `:803`). The installed script on the same state put no page, report or log line, and no name of one, into a copy.
**Smallest rule that is still safe:** with no lock file, only `daily3_candidate.json` counts, and the second look at the lock stays. With a lock file, a known but unreleased draw holds the backup only while the top folder has a version file, or the `.part` of one, newer than the released one. Reason: a stage makes the lock before it writes any version file (`scripts/stage_release.py`, `do_stage`). Tried in a probe copy: 12 kill points, no leak; dry-run traces no longer hold the backup (`out/p4b_rule.txt`). It also stops cases 2 and 3 of G1, but not case 1, where the lock file is gone too.
**One question for the owner:** his words of 2026-12-19, "raw fetched pages count as unreleased and start a hold", can be read as wanting this wait. Those pages never leave VM101 through this backup.

**5. The lock.** 1.1 GB in 6,000 new files: held 12.5 s. 0.3 GB: 3.5 s; unchanged, 0.3 s (`out/p9_hold.txt`). The real time also holds the Git listings of every agent folder, up to 60 s for the main tree and 30 s for each listing; no folder of that kind was in the probe. The only upper limit is the run's own, 1,805 s. VM101's status lines (`collect:` plus `stage:`) give the real figure.
- A stage waits with no limit and no message, then runs. No draw lost.
- The scraper, before its fetch: looks again until the lock is free, then stages.
- The scraper, when the backup takes the lock between fetch and stage: exit 3, `STAGE_WAITS`; the next run staged the draw. Not lost, but late by one run, and the backup waits meanwhile (`out/p9b_scraper.txt`, with the stand-in stager).
- A release takes the same lock in the same way; by reading, not by run.

**6. Waiting is not failing.** Status `copy1=deferred copy2=deferred note=<reason>`, exit code 0, so the timer sees success. He reads: `TFM state backup deferred for at least 6 hours (draw-pending). See ~/tfm_state_backup.status.` No draw, date or version name in it. If the notice cannot be sent it is tried again on the next run. Limits: G2, G3.

**7. Putting it in.** The diff applies with no fuzz to a script with other private values. The masked lines are 23 (repository), 24 and 80 (address); no hunk reads them, and they keep their own values. First compare the installed file with `attack1/installed.sh`: only lines 23, 24 and 80 may differ. Tried on a made-up folder (`out/p8b_install.txt`); `<DIFF>` is the full path of `tfm_state_backup.diff`:

    set -euo pipefail; cp -p /home/michael/bin/tfm_state_backup.sh /home/michael/bin/tfm_state_backup.sh.before_item8a; sha256sum /home/michael/bin/tfm_state_backup.sh.before_item8a
    set -euo pipefail; cp -p /home/michael/bin/tfm_state_backup.sh /home/michael/bin/tfm_state_backup.sh.new; patch --fuzz=0 /home/michael/bin/tfm_state_backup.sh.new <DIFF>; bash -n /home/michael/bin/tfm_state_backup.sh.new; mv /home/michael/bin/tfm_state_backup.sh.new /home/michael/bin/tfm_state_backup.sh

Way back: `set -euo pipefail; cp -p /home/michael/bin/tfm_state_backup.sh.before_item8a /home/michael/bin/tfm_state_backup.sh.back; mv /home/michael/bin/tfm_state_backup.sh.back /home/michael/bin/tfm_state_backup.sh`
The last step is a `mv`, so a backup that is running keeps its old file.

**8 and 11. Planted faults:** 32, in `out/p11_faults.txt`, 20 caught (named there by test). Not caught:

| Fault | Weight |
|---|---|
| lock may be a link; lock may be a folder | my probe p5 shows the right behaviour today |
| evidence that cannot be read is ignored; the same at the second look; a link to nothing not seen | the "cannot tell" side has no test when the lock is missing |
| second notice after 2 h; failed notice counts as sent; a good backup does not start the count anew | the notice he relies on |
| shutdown limits as before | G4 has no test |
| ledger stamp never written | costs time only |
| same-second copy not put in place | see point 13 |
| shared lock in place of exclusive | no harm: a stage is still kept out |

**10. The withdrawn test.** None of the four phrases, and no "uncounted", is in the package.

**12. The READY's sentences.** Those checked by run or reading hold, except: the hand-landing sentence (B2). Unstated: that a dry run stops the backup without end (it says only that the staging folder "counts as evidence"), that known draws hold it with the lock there too, G1, and G4 for runs with no draw waiting. Its red run on ls08 was not repeated.
Left, on this base: `tfm_state_backup.sh:256-257, 327-332, 400-407` (B1); `:89` and the READY's last limit (B2); `:299-332` (G1); `:376-381` (G2, G3); `:68-76` (G4).

**13. The smallest part that does the job**

| Hunk (installed line) | Needed | Why |
|---|---|---|
| 65, shutdown limits; 95, shorter deadline; 1184, notice time at shutdown | no | a separate repair of the shutdown (G4) |
| 85, four constants | yes | times of the wait and the notice |
| 118, work folder made later | no | tidiness, harmless |
| 237, lock, status check, wait, notice | yes | the requirement; the evidence list is wider than needed (B1) |
| 816, a second folder for two runs in one second | no | not a case the timer can make |
| 848, 877, ledger stamp written later | yes | otherwise a thrown-away copy could leave an old ledger marked as current |
| 923, scan cache written later | no | harmless |
| 959, lock let go, second look | yes | a first stage during the collecting |

## Not run

The suites on main: none covers this script except `tests/test_walk_forward_gate_backup_race_s109w.py`, which tests older patches of the gate part, unchanged here. No release by run, no real Git, no real machine. Nothing here measures hit rate.

## Files and clean-up

Probes `p*.py`, `harness.py`, `stage_kill.py`, `p8b_install.sh`; output in `out/`. `out/p7_shutdown.txt` and `out/p9_hold.txt` each join two runs, because the first try of the probe stopped early. One leftover stand-in process of the first hold probe ran on until it ended by itself; it wrote only in its made-up home. My test tree and made-up homes (`/tmp/l153a_work`) and my search script (`/tmp/l153a_g.py`) are removed. To repeat the probes, make the tree again at `/tmp/l153a_work/tree` with `package_lt08.diff` applied.
