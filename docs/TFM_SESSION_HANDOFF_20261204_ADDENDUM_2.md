# TFM session handoff 2026-12-04, addendum 2 (written 12:33 PST)

Read after `claude/TFM_SESSION_HANDOFF_20261204.md` and `..._ADDENDUM.md`. This is newer and wins where they differ.
Checked on VM101 by the lead unless marked UNVERIFIED. Main is still `549b73a`, tree clean except one untracked
request file in `docs/exchange/to_beta/` (below).

## Done since 12:11

- Owner's 12:09 line appended to `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt` (verified by reading it back).
- Both agents finished. s96b files audit: done 12:18, report read by the lead (sections 1-6 and "Not searched"; the
  900-line appendix NOT read). s95e boundary fix pass 2: done 12:24, READY section, the whole module, the prefix
  tool, the settings file and the tracked diff read by the lead; all sha256 values match the READY; three proof logs
  end `COMPLETION SENTINEL: PASS` (24/24 and 56/56; 16/16 and 15/15; 23/23 and 64/64).

## Selfplay: discovery boundary

- Candidate: `~/tfm_worktrees/s95a` (uncommitted, base `549b73a`). Fix pass 2 removed the env seam entirely and
  answered B1, C1, D1-D3, E1. `utils/step1_screen.py` is newly in the change set.
- The lead added one `.gitignore` exception (`!configs/discovery_boundary.json`) in s95a so the settings file can
  land with `owner_land.py` (it has no force-add). `.gitignore` sha256 `ecb98f2d...`. `.gitignore` is not governed.
- **Beta round 1 RUNNING since 12:29**: thread `X-DISCOVERY-BOUNDARY`, request
  `docs/exchange/to_beta/X-DISCOVERY-BOUNDARY_R1_ALPHA_REVIEW_REQUEST_screen_boundary.md` (sha256 `e3281f54...`),
  relay log `~/tfm_worktrees/_read/s91/relay_X-DISCOVERY-BOUNDARY_R1.log`. Owner's yes: 12:05 "#2 yes".
  **Do not write in the main tree while it runs** (that includes the ruling file).
- Next: read Beta's review in full; fix anything LIVE; build `land-s95` (clone --shared of main, the 11 files of the
  request's table, a TODO note on the discovery-boundary row and B25, no header paragraph); the owner lands the
  exchange (`owner_land.py --exchange X-DISCOVERY-BOUNDARY`) and then the code. A running relay blocks any landing.

## Screen trial 1 runbook: FINAL, in land-s96

`docs/drafts/item6_v1/RUNBOOK_SCREEN_TRIAL_1_20261204.md` (516 lines; made from the s95b draft by
`_read/s91/runbook_final.py`; section 0 lists what changed; changed lines are marked `[final]`). Bayesian arm first,
then random. P03 now calls `scripts/make_discovery_prefix.py`. Settings land as `screen_cfg_trial1.json.txt`
(sha256 `3a272a60f2c9061c...`, same bytes as the draft JSON). Still the owner's before launch: his word on the
survivor-cap one-off, and his GPU go per arm. The trial cannot start before the boundary lands.

## Documents landing: READY, `~/tfm_worktrees/land-s96` (owner said yes 12:05)

63 paths (list: `~/tfm_worktrees/_read/s91/s96_paths.txt`), 1.5 MB, no code. `scripts/todo_landing_check.py` passes.
- 34 documents read out of branches unchanged: `docs/drafts/step2_repair_v1/` (25) and the X-STEP2-REPAIR R1
  request from `origin/step2-repair`; five ch14-learn notes; three selfplay READY notes.
- 12 documents copied from agent folders with sha256 checked against TODO rows A2, A14, A15, A16, A17, A18.
- Today's reports: `AUDIT_PASS2_GIT_OBJECTS` (+TSVs), `AUDIT_PASS2_FILES` (+its scripts; the 36 MB manifests stay
  in s96b), `PRIOR_RECORD_U34`, `CHECK_SCREEN_TRIAL_READINESS`, the final runbook, and the lead's
  `BRANCH_FILE_LINEAGE_20261204.md`.
- TODO edit (script `_read/s91/todo_s96.py`): notes on A2, A7, A14-A18, B1, B11, B12, C13, C14, C16 and the
  accumulator row; new rows A22 (s166 commits pinned), A23 (blob 6aa35ac), B37 (U-34), B38 (trial 1), C17-C24.
- Held OUT, owner's word needed: `MAP_OLD_ADDRESSES_HOSTS_20261201.md` (names the public address and port forwards
  of his outside server; main is mirrored publicly; copy at `_read/s91/held/`), A8 PM record index (held by the
  owner 2026-11-25), A11 (row says do not adopt). Asked: `AUDIT_PASS2_FILES` names his non-TFM home folders;
  it is in the landing unless he says no.
- Landing command (after the relay ends and the exchange is landed):
  `cd ~/distributed_prng_analysis && python3 scripts/owner_land.py --worktree land-s96 $(cat ~/tfm_worktrees/_read/s91/s96_paths.txt) -m "<message>"`

## Branch work: measured by the lead

`~/tfm_worktrees/_read/s91/lineage.txt` (also the landing's `BRANCH_FILE_LINEAGE_20261204.md`): of the 84 files
changed on both a branch and main, **31 are byte for byte an earlier version of main's file** (nothing left to port
in them); **53 are not and are still to be read by the lead**. Nearly closed: `s172-bp-r3-review` 2/2,
`anchor-brief2` 8/9, `pwc-offset` 6/8, `e2e-grader` 5/7. Heaviest to read: `step2-repair` (9 files),
`selfplay-nn` (9), `e2e-map` (10), `ch14-diag` (6), `ch14-learn` (5). `s173_pre_split_backup` is local only (no
remote holds it): ask the owner's yes to push it to the private remote.

## Backup: facts for the owner (no copy made, nothing deleted)

- Zeus auto-save (`tfm-state-backup.timer`, every 2 hours, pushes to `tfm-state-private`): RUNNING, last complete
  run 10:11 PST today, both copies ok, 1.1 GB. It reads only `tfm_worktrees/sub` and the api-agent worktrees.
  **It holds nothing from today's folders** (`s95a`, `s95b`, `s95d`, `s95x`, `s96a`, `s96b`, `land-s93`, `land-s94`,
  `/mnt/scratch/s91`, `s92`): 0 manifest lines each.
- Size that exists nowhere else (audit pass 2): **16.93 GB** of TFM content not on main and not in the auto-save:
  records and tools 0.85 GB, cited evidence 5.15 GB, run outputs and test copies 10.94 GB. PIECE-MATCHER (6.4 GB)
  not counted.
- Old image: `/mnt/crucial-bk/dump/vzdump-qemu-101-2026_11_29-02_17_02.vma.zst`, 302.5 GB (282 GiB), 2026-11-29,
  home disk only (the scratch disk has `backup=0`), on the Crucial drive that also holds the scratch disk; 191 GB
  free there; the weekly job is disabled. It is the only second copy of the older home-side evidence. Delete only
  at the owner's word.
- Lead's proposal: copy tiers 1 and 2 (6.0 GB) to the home disk and to the Zeus backup folder, add the top-level
  worktree folders to the auto-save's list, then the old image can go. Not asked for a yes yet beyond this report.

## Agents

s96b $9.76, s95e $5.15 (would-have-cost, subscription route, not billed). Day about $89.7. API credits unchanged.
None running. Folders that must not be deleted: as handoff section 9, plus `land-s96`.

## Order for whoever continues

1. Relay result: read the review file, act per RELAY_PROTOCOL section 2.4, then `land-s95`.
2. Post the three landing commands to the owner in order: exchange, boundary code, documents.
3. Ask for the cap one-off and the GPU go; then the trial.
4. Read the 53 differing files, smallest first; port with tests in the agreed order.
5. Backup, on the owner's answers.
