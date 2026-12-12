# Addendum 21 — update 21:18 PST (read with Addendum 21; supersedes its §0 main line)

- **Main = `6b7f2c3`** (land7: master to-do, owner answers of 2026-12-07, R-22 landed, Gemini trial result, Proxmox-only correction, B94+B109 linked), pushed to origin and public, tree clean.
- The master to-do is current at `6b7f2c3`: 406 rows, 298 open, 0 owner questions and 0 lead-recommends waiting.
- Nothing running. Next: Step 5 rerun (waits on Michael's go), then Step 1 land, then Run 3; parallel tracks for the new chat: Observation Console O1 on SER8 and scraper 6-P2 (Addendum 21 §4).
- **State backup ran manually at 21:08** (`~/bin/tfm_state_backup.sh --trigger manual --max-seconds 1800`, rc 0, copy1 ok, copy2 ok; `miner_ledger.db` >95 MB is copy1 only, as before). It holds today's ruling files. Note: `systemctl start tfm-state-backup.service` from the lead's shell fails (needs Michael's sudo); run the script directly as michael instead.

## Two to-do items for the new chat (owner 20:54-20:55, "298 open?")
The 298 open rows break down as: CLEANUP 69, REVIEW 61 (mostly old S172 certification items never sent to Beta), FLEET 24, owner HAND 16, waits on NONE 128 (includes parked research and Chapter 14 extras). The number overstates the real work. Do both, as a small update from `6b7f2c3` forward (not a re-audit):
1. **Count PARKED separately** from open work in the section 1 table (rows the owner parked: research items, B32 until Run 3, Chapter 14 extras, etc.), so "open" means work that can or must be done.
2. **One cleanup decision (B46)**: the lead brings Michael one folder-by-folder list (row, where its content now lives, size) covering the CLEANUP rows; with his yes, about 60 rows close. Nothing is deleted without his yes.

## Google Drive backup — NOT SET UP (owner 21:16: "You forgot the Google drive backup!!")
- Row B77 (master to-do): DECIDED 2026-12-05 14:08 (Michael has 5 TB Google Drive; "we can keep little files and backups on zeus but lets get everything else on google drive"), NOT SET UP. Plan: rclone with a crypt remote (encrypted), Michael signs in to Google once and picks the encryption password himself — the lead never enters either.
- Then: SER8 `~/tfm_offsite` and Zeus `tfm-only-copy-20261204` move to Drive, and are removed locally only after the Drive copy is verified and Michael says yes. Big backups (e.g. `miner_ledger.db`, run data) go to Drive; small files and backups stay on Zeus.
- **Put this in the new chat's first steps**: prepare the rclone install and config steps (which machine, exact commands), hand Michael the sign-in and password steps, then verify a test upload/restore. Add it to the pending list given to Michael every time until it is done.
