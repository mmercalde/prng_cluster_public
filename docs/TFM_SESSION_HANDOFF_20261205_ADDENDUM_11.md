# TFM session handoff, 2026-12-05 08:55 (Addendum 11)

Supersedes Addendum 10 for the items below. Read Addendum 10 first for the overnight audit and backup history.

## 0. State at 08:55

- **Main:** 1637ebe, the same on origin and public. `git status` in `~/distributed_prng_analysis` is clean (0 lines).
- **Scratch disk** `/mnt/scratch`: 388 GB, 22 GB used, 347 GB free (6%).
- **Agents running:** s103g and s103m, both on the subscription route. s103b and s103i have finished. See §2.
- **SER8:** the owner is rebooting it into Windows for the drive swap (§4). Nothing for TFM runs on SER8, so the agents on VM101 are not affected.
- **Old chat check-in:** the previous chat has a check-in set for 08:59 (trig_015JmDjSr9NyNjRz1NZCdJpS) that checks the s103 agents. If the owner has not deleted it, it may wake the old chat. Do the agent follow-up from the new chat only.

## 1. Finished since Addendum 10

- **Landing 2** landed as **1637ebe** ("docs: audit closure batch 2 …"). It has 90 doc files:
  - TODO 0b rows C25-C79, B44-B50 and the A/N/V gap rows;
  - CLAUDE.md rule 10 "no work branches" and AGENTS.md;
  - BACKUP_RECORD_20261204 (passes 1-5, Zeus and SER8 checked);
  - the audit reports and the branch-file manifests.
  - The owner typed `land`.
- **Backup pass 6** (`pass6_20261205`, 7,041 files) was checked on Zeus at 08:02 and on SER8 at 08:04. The report is `TW/s100b4/READY_BACKUP_PASS6_20261205.md`.
- **Scratch clean-up B46** was done in two batches, each with the owner's yes (07:27 and 08:08). Use went from 98% to 6%.
  - Removal logs: `TW/_read/lead/CLEANUP1_removal.log` and `CLEANUP2_removal.log`. Path lists: `CLEANUP1_SAFE_PATHS.txt` and `CLEANUP2_PATHS.txt`. Source list: `TW/s102c/CLEANUP_LIST_20261205.md`.
  - Kept:
    - the agent folders s99f, s101x, s98t, s102c, s100b4, _read and _briefs;
    - 11 branch worktrees: ch14-learn, e2e-map, e2e-grader, selfplay-nn, e2e-vote, practice-streams, pwc-offset, step2-repair, anchor-brief2, ch14-diag and pm-record;
    - lost+found.
  - Batch 1 removed **s98a** (the C15 guard build) although C15 is still pending. Its files are in pass 3, in `g14_guard_items.tar.zst`. s103g is restoring them.
  - `_tools_s99d/run_c7.py` still points at the removed s98a path.
  - s103b found that **the first item-7 attack report (s97x) is no longer on disk.** It was probably archived before the clean-up, but this is UNVERIFIED. Check the pass archives' MEMBERS lists for `ATTACK_ITEM7`.
- **Owner rulings** are appended to `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt`:
  - 06:41: personal projects "Do not touch"; ~/Downloads and the key and .env files "Leave them alone".
  - 07:27: batch 1 yes.
  - 07:38: pass 6 yes.
  - 08:04: on the scratch disk only, finished work may be deleted and pending work stays.
  - 08:08: batch 2 keep list.

## 2. Agents launched 08:26-08:28

- Briefs are in `~/tfm_worktrees/_briefs/`. Every brief carries the RULES header with main at 1637ebe, plus the HARD RULE.
- Each agent clones main into its own folder under `~/tfm_worktrees/`.
- Launch note: `api-agent run --dir` refuses a folder that does not exist. Run `mkdir` on the folder first. An empty folder is fine for the agent's `git clone`.

| Agent | Brief sha256 (first 12) | Status | Output |
|---|---|---|---|
| s103b, item 7 Beta request (docs) | b0eddd4ffe2b | done, $2.19 | `s103b/docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v1.md`, `s103b/OWNER_SUMMARY_ITEM7_20261205.md` (the 19 owner questions merged into one list with recommended answers, P1 first), `s103b/READY_S103B_20261205.md` |
| s103i, selfplay open items (read-only) | c4b15a10cdf7 | done, $9.99 | `s103i/PLAN_SELFPLAY_OPEN_ITEMS_20261205.md`, `s103i/docs/exchange/to_beta/X-SELFPLAY-ENGINE_R2_ALPHA_ANSWER_Q3_draft.md` |
| s103g, C15 guard fix (build) | 9985ee5caae1 | running | expected: `s103g/docs/drafts/item6_v1/READY_C15_GUARD_FIX_20261205.md` |
| s103m, selfplay four families B44 (build) | c0bbad4ce2fc | running (suites were running at 08:50) | expected: `s103m/docs/drafts/item6_v1/READY_SELFPLAY_FOUR_FAMILIES_20261205.md` |

What s103g and s103m were asked to do:
- **s103g:**
  - Restore s98a from pass 3 and check every file against MEMBERS.
  - Fix the guard for the three loose files at the scan roots, git-ignored files outside docs/ and tests/, and objects in nested git repositories.
  - Run s98t's test set and the guard's own tests, then run the guard on the current state.
- **s103m:**
  - Make the selfplay default the four families LightGBM, XGBoost, CatBoost and NN, at `configs/selfplay_config.json:4` and `selfplay_orchestrator.py:216-218`.
  - Send the NN through Step 5's normalisation path.
  - Refuse with a clear message when the NN cannot train, instead of dropping it silently.
  - CPU tests only.

s103i's recommended order for selfplay comes after runs 1-3 of Steps 0-6 and the rig code sync, which stay ahead as recorded at `docs/TODO_CONSOLIDATED.md:58`:
1. **S149 fix.** Small, needs no owner answer, CPU-testable, and removes the `PRNG_FLUSH_EVERY=1` workaround. Beta reviews it before commit.
2. **The owner picks the operating-contract wording (E).** This decides whether Q3 needs a bound at all.
3. **Send the Q3 answer** once the owner answers section 0 of the draft (the release bound).
4. **U-34 option (b).** Write the PWC §7 brief, then send the design note to Beta in one exchange together with C's cancel and reaping bounds. Then: CPU loopback build, attack, Beta, rig sync, a two-trial run on one VM101 card, and the fleet measurement.
5. **LL-12/14 report-only tool** (CPU). It can run alongside step 4 once Q5 and Q6 are answered or defaulted.
6. **Unattended selfplay on shared resources** only after B and C are proven and the owner accepts the bound.

**Next for the lead:**
- When s103g and s103m finish, read their reports. Then launch an attack agent on each, each in its own clone, while a prior-record search runs for the next item.
- After that: Beta, then the fresh-copy proof, then landing with the owner's yes.

## 3. Waiting on the owner

1. **Item 7 Lane 1:**
   - Answer the 19 questions, with P1, the release rule, first. Alpha recommends (a): the journal records the real verdict. See `s103b/OWNER_SUMMARY_ITEM7_20261205.md`.
   - Give a go to relay the R1 Beta request. Then the fresh-copy proof and landing of the 92 files in TW/s99f.
   - `agents/watcher_agent.py` is landed by the owner by hand.
2. **Selfplay:**
   - The operating-contract wording (E).
   - Section 0 of the Q3 draft (the release bound).
   - Q5 and Q6 for LL-12/14.
3. `git worktree prune`: 90 stale entries in main's .git. Offered, not approved.
4. The backup script fix: skip instead of abort.
5. Runs 1-3 of Steps 0-6: they need the owner's go and the rigs powered.
6. C14: retire the 11 branch worktrees after the lead reads the 13 heavy branch files and A22.
7. B42: courtesy note to Beta. B43: strict mutant credit.

## 4. SER8 / Zeus drive swap: in progress

**Goal:** the owner's words were "i dont want to lose my windows install- i just want to swap and keep everything". He wants:
- SER8's 2 TB Windows NVMe moved into Zeus;
- Zeus's new 1 TB **Kingston** moved into SER8, carrying an exact copy of Windows.

**Facts measured at 08:33**, read-only over ssh from VM101 to `michael@192.168.3.24`, where `sudo -n` works:

- **SER8 nvme0n1, 1.8 TB, Windows.** Partitions:
  - p1: 128 MB, Microsoft reserved;
  - p2: 100 MB, vfat, "SYSTEM" (EFI);
  - p3: 1000 MB, ntfs, "Recovery";
  - p4: 1.8 TB, ntfs, "Windows".
- **The Windows partition** (`ntfsinfo -f -m /dev/nvme0n1p4`): 488,063,999 clusters of 4,096 bytes (2.0 TB); 346,572,758 free (71%); **about 580 GB used**. **Volume flag DIRTY** (0x0201).
- **SER8 nvme1n1, 477 GB, Ubuntu.** Holds `~/tfm_offsite` (about 40 GB) and has 162 GB free. The backups are on this drive, not on the Windows drive.
- **Zeus drives:**
  - **Kingston (nvme1n1)** is the target. It holds VM100's scsi0 disk in the `nvme-games` lvmthin pool: 800 GB allocated, about 440 GB used.
  - **Timetec (nvme0n1) is the Proxmox system drive (local, local-lvm): DO NOT TOUCH.** The owner said "timetec" once at 08:46 and was corrected: the target is the Kingston.
  - The Crucial (nvme2n1) holds crucial-bk and crucial-thin, which is the VM101 scratch disk.
- Zeus host: `root@192.168.3.128`.

**What the owner is doing now (since 08:46):**
1. Boot SER8 into Windows so the DIRTY flag clears; let any disk check finish.
2. Shrink C: to about 900 GB in Disk Management.
3. Turn off Fast Startup, and BitLocker if it is on.
4. Shut down fully with Shift + Shut Down.
5. Put the 2 TB on a USB adapter on Zeus. He has a JESOT M.2→USB and others, has used them before, and said "stop arguing". **Do not question the adapters.** Only check that Zeus detects the drive.

**Then the lead does the following, and each write step needs the owner's yes:**
1. **Check the drive on Zeus.** Confirm the serial, size and partition table match the above and p4 is now about 900 GB. Confirm the DIRTY flag is clear.
2. **Make a storage area on the 2 TB.** Create a new partition in the free space after p4 and an lvmthin pool on it. Never touch p1-p4.
3. **Move VM100's disk off the Kingston.** In Proxmox, use "Move disk" from nvme-games to the new pool. VM100 runs from the USB-attached 2 TB until the physical swap.
4. **Copy Windows onto the Kingston.**
   - Replicate the GPT with the **same disk and partition GUIDs** (sgdisk), sized so p4 ends inside 1 TB.
   - Copy p1-p4 with dd, one partition at a time, and hash-check each copy.
   - Keeping the GUIDs keeps Windows' BCD, the SER8 firmware boot entry and Ubuntu's GRUB entry for Windows working.
5. **Physical swap:** the Kingston goes into SER8 and the 2 TB into Zeus's M.2 slot.
6. **Boot Windows from the Kingston on SER8.** Only after it boots: delete p1-p4 on the 2 TB and grow the new pool.

**Rollback:** the Windows partitions on the 2 TB are not written until step 6. If the Kingston copy fails to boot, the 2 TB goes back into SER8 unchanged.

**What the owner was told:**
- Not 100%, but a standard copy and safe because the original stays as it is.
- Activation is tied to the motherboard.
- The Kingston may be a bit slower.

**On SER8, not touched:** the owner's processes, which stop when SER8 shuts down:
- the Hyperliquid copytrader `bot.run` and its cron `copytrader-pull-report` (at :05 and :35);
- `command-center/agents/ser8_a`;
- `zeus-proxmox-build/scripts/scanner_discovery_proxy.py`.

## 5. Standing rules (verbatim where quoted)

- Personal projects: "No. All of that is my personal projects. Do not touch". ~/Downloads and the key/.env files: "Leave them alone". On the scratch disk, finished work may be deleted and pending work stays.
- "Don't stop telegram." Test runs may send real WATCHER why-report reminders.
- Never read, print or export key files.
- Nothing is committed, pushed or landed without the owner's yes; he types `land` through `scripts/owner_land.py`.
- Tell him before any GPU run. Use nohup, never tmux. No work branches (CLAUDE.md rule 10). Opus for agents.
- Plain language, one thing at a time, and do not argue about his hardware.

## 6. How to work (VM101)

- **VM101 terminal:** Chrome deviceId 337d9ee9-34bf-4c11-b6a3-c487c96374e1, tab "tmux … (zeus-ubuntu-vm)" at http://127.0.0.1:7681. Confirm the hostname before typing.
- **Briefs:**
  - Write the brief locally, gzip and base64 it, and build `cmd_X.txt`.
  - Read the file, then type the exact text: `echo <b64> | base64 -d | gunzip > ~/tfm_worktrees/_briefs/X.txt && (cd ~/tfm_worktrees && nohup api-agent run --name … --kind … --route subscription --model opus --dir ~/tfm_worktrees/X --prompt-file … --max-turns 400 > X.launch.log 2>&1 &)`.
  - Check the sha256 against the local copy.
- **Monitoring:** `api-agent status`, `api-agent result RUN`, `api-agent wait`.
- **HARD RULE in every brief:** nothing may outlive the agent's turn. Sub-agents run only in the foreground. The launcher kills background sub-agents 10 minutes after the agent's last turn.
