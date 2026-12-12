# TFM session handoff 2026-12-04, addendum (updated 12:12 PST)

Read after `claude/TFM_SESSION_HANDOFF_20261204.md`. It changes sections 2, 4, 5, 6 and 10 of that file.

## Owner answers at 12:05 (verbatim)

"#1 yes. #2 yes #3 yes #4 how large is the backup?"

The four items he was answering:
1. **Yes:** the screen trial goes before run 1. (It still needs his GPU go per arm and his word on the survivor-cap one-off.)
2. **Yes:** one Beta round on the discovery boundary once fix pass 2 is in.
3. **Yes:** a documents landing for today's reports (handoff section 6).
4. **Not answered, he asked the size first:** where the backup copy goes.

## Owner at 12:09 on the backup (verbatim)

"Question about the backup . Are we backing up the entire drive? We already have a private git and auto save on Zeus.also there is an old backup that we could move or deley"

Lead's answer to him (12:12), which replaces the "copy everything as it sits" recommendation made at 12:08:
- **No, not the entire drive.** The private git already holds main and every branch (origin has all the unmerged branches), so the 83 branch-only files are not at risk of loss, only of being forgotten.
- What the private git does NOT hold: uncommitted files in agent folders and scratch (the item 7 Lane 1 gate, the attack and READY reports of table C, today's reports), git-ignored files (owner ruling files, logs, the boundary settings JSON), and unreachable git objects (blob `6aa35ac`, 714 MB).
- The right protection for most of it is to LAND it, which is already the plan; then git is the backup. For the rest, one small archive of only the changed and untracked files in the agent folders (not the repo copies), not a drive copy.
- UNVERIFIED and to be checked before saying more: what the Zeus auto-save (the small VM101 state backup that pushes to the private state-backup repo, set up 2026-12-02) actually includes, and whether it ran; whether the old 282 GB full VM101 image at `/mnt/crucial-bk/dump` on Zeus is still there and whether that drive is the same physical drive as VM101's scratch disk. On 2026-12-02 he said to delete that image once the small backup was running ("lets get it running and then can clean up tha282gb"). Do not delete it without checking those two things and asking him.

## Ruling file is now current

All owner lines from today through 12:05 were appended to `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt` at 12:06. Step 1 of the handoff's section 10 is done. The 12:09 line above is NOT yet appended: append it.

## Backup size: measurement running

A background `du` (nohup) was started at 12:06 on VM101; output at `~/tfm_worktrees/_read/s91/du.txt` (reader: `http://127.0.0.1:7698/_read/s91/du.txt`). First number: `/mnt/scratch/tfm_worktrees/sub` = 29 GB apparent size, mostly duplicate repo copies. The size that matters is the only-copy files alone: take it from the files audit (`s96b`, `AUDIT_PASS2_FILES_20261204.md`) and bring him that number.

## Agents at 12:07

Still running: `20261204-120242-s95e-boundary-fix2` (`~/tfm_worktrees/s95a`), `20261204-111204-s96b-fspass2` (`~/tfm_worktrees/s96b`).
