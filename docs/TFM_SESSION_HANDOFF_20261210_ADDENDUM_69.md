# TFM session handoff 2026-12-10, addendum 69

Written 2026-12-11 at 09:28 PST (`date` on VM101 read 09:27:31 one step before). Follows addendum 68; where they differ, this governs. Main `336063b`, clean. Project docs size at 09:27: 1,749,042 of 2,000,000 bytes (tell Michael past 1,900,000). Note for the lead: `project_info` returns the whole doc list and is costly; read it at most once an hour, and estimate in between (each addendum is about 2 to 4 KB).

## s274a finished (REV9, owner 09:17); report and READY sections read in full

REV9 sha256 **`90c128d2d5278c4f83eb1d60ff81aacd451216cccc0282e9d6bcc3b337339637`**; worktree `*s274a`; `READY_s274a.md` holds the backup row text (replaces s270a's). Items 39 to 41; sections 5.5 (gate `G-FLOOR-LOG-HANDLED`), 5.8.1 (staged name hidden: label from the time stamp; gate `G-STAGED-NAME-HIDDEN`), 5.8.2 (no image or Drive copy while a draw is staged; no gate yet). Change rows 269 to 292. Beta blocks byte-identical. Nothing on main changed (owner 09:21: wait for this report before anything changes on main).

The two notes he asked for:
1. **Staged file names, code outside the scraper build:** two refusals in `agents/watcher_loop.py` (`:1251`, `:1525`, printed by `:2207`) name the version, its sha256 and path; small change, can land ahead of item 6. The backup script `~/bin/tfm_state_backup.sh` (outside the repo, installed by the owner by hand) needs the change too. Inside the scraper units it also touches landed files (`miner/dataset_authority.py` hand-landed, `scripts/stage_release.py`, `pool_contract.py`, `chapter_13_diagnostics.py`, `chapter_13_orchestrator.py`, `scripts/verify_dataset_publication.py`). **New, by reading:** the loop saves a copy of the pointer it watches as `loop_snapshot_<cycle>.json` next to the pointer (`agents/watcher_loop.py:1519-1521`); in real mode that can be the candidate pointer, and the backup's name rule does not know that name (`tfm_state_backup.sh:551-557`, `:576-584`). REV9 section 5.8 rule 2 now covers it.
2. **Image and Drive timing:** on a normal day it blocks a little over one hour in the evening; before the first release it can last days. Not settled: who enforces it (tools check `candidate_status` field `pending`, `scripts/stage_release.py:137-160`; or a schedule; or whoever starts a copy looks first; an image is made on the Zeus host, which cannot see the test by itself), and who gives way when a copy is running at stage time. Whether the Zeus host runs scheduled images: UNVERIFIED (one image on record, 2026-11-29, `docs/BACKUP_RECORD_20261204.md:22`).

Other points his words do not settle (READY_s274a.md items 3 to 9 and the carried items): unreleased draws on disk that are not staged (raw pages, quarantined draws) under the timing rule; whether every Drive copy waits; what ends the notice if the floor log's remembered numbers are lost; `daily3_evening.json` and `daily3_midday.json` would drop out of the backup under the new rule unless listed by sha256; a lock-file conflict in section 5.5 rule 4 for the build to settle.

## s271a finished (console attack): NOT ready to land; report read in full

Breaks: (1) `cache_swap.sh` deletes receiver data on the second copy when `live` is a symlink to a folder inside the cache (a plain `live/` survived everything); (2) a verified page says "given on the command line" for source `cli --dropout was not given; manifest default`; (3) runbook part 3 and the B111 row text are stale (no `~/tfm_console_code`; SER8 copy and O2-A listed as owed); (4) two copies at once collide in 8 of 60 timed tries (no lock during rsync; console never showed a mixed cache as verified; `live/` untouched). Confirmed: over 100 MB or 5,000 files in `live/` makes the console show 0 records; fix is 2 lines in `serve.py`. Suites 465 passed. It removed 14 `tmp.*` folders from `/tmp` (its own killed copies or empty ones from the same minutes).
- **s275a launched 09:27** (build, budget 3): fixes 1, 2, the copy lock, the `serve.py` limit, the runbook and row text; delivers the file list and the landing command.

## Running at 09:27 (from `ps`)

s268a (one-dataset attack, since 08:51), s272a (B94 attack), s273a (B123 attack), s275a (console fixes).
