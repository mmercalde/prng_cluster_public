# TFM session handoff — 2026-12-02 (covers the evening of 2026-12-01 and the morning of 2026-12-02)

Written 2026-12-02 07:30 PST by Team Alpha (Claude), at the owner's request, while the state was fresh.
The session's context overflowed once (about 22:35 on 12-01). Anything marked **(notes)** comes from the
summary of the earlier half and was not re-opened when this was written. Anything marked **UNVERIFIED** was not checked.

## 0. Read first

1. Repo state: main = `75dc413` on VM101, working tree clean (read 07:26). **Nothing was committed or pushed this session.**
   The private and public remotes were not re-verified this session.
2. Three agents are running (section 3). Six finished agent reports are **unread** (section 4). Read each in full before reporting it.
3. All three rigs were cleanly shut down and their outlets switched off on 12-01 at 22:00-22:04. Zeus is on. Rig state today: UNVERIFIED.
4. API credits: about $4 of $215 left (notes), below the per-agent cap. Agents run on the subscription through
   `bash ~/tfm_inbox/sub-agent.sh NAME PROMPT_FILE` (Opus).
5. The owner asked whether context was OK because earlier sessions ran long and broke TFM rules. Keep sessions short. Slips this session are in section 8.

## 1. Owner decisions this session

Each has a verbatim file in `logs/e2e_session/` on VM101 (git-ignored) unless marked otherwise.

| # | Decision | File |
|---|---|---|
| 1 | Fix the two known Step 2-3 faults (B16, O-6) before the Step 0-6 test run | `OWNER_RULING_step23_faults_first_20261201.txt` |
| 2 | Local LLM agents: hypothetical only; keep the workflow as it is. Beta's fleet proposal belongs to his LLM project | no file (notes) |
| 3 | Reboot VM101 after the fix agent finished, then start the Lane 1 build agents | `OWNER_DIRECTION_reboot_then_lane1_20261201.txt`, `OWNER_GO_lane1_after_reboot_20261201.txt` |
| 4 | O-6 must be automatic: "WATCHER hands its own rig addresses down to Steps 2 and 3, so they always match" | `OWNER_RULING_o6_automatic_20261201.txt` |
| 5 | Lift the "old addresses must not be corrected" rule; map every instance | `OWNER_RULING_lift_baremetal_address_rule_20261201.txt` |
| 6 | Backup: yes to a script pushing by itself to a separate private repo; Alpha creates the repo; rigs on to check drives | `OWNER_RULING_backup_push_and_rigs_on_20261201.txt` |
| 7 | rig-6600: add the amdgpu load file ("dont break anything else"); shut both rigs down | `OWNER_RULING_rig6600_amdgpu_loadfile_20261201.txt` |
| 8 | Bare-metal rig profile: "Remove it." | `OWNER_RULING_remove_baremetal_profile_20261201.txt` |
| 9 | Out-of-repo addresses: fix SER8 status tool and SER8 shortcuts; prepare (not apply) the Vultr change | `OWNER_RULING_ser8_addr_fixes_20261201.txt` |
| 10 | 12-02 06:47: he still uses the outside ports, from Termux on his phone. 06:54: "yes- fix the phone" | **no file yet — owed** |
| 11 | 12-02 07:03: Kamrui asks the phone for a password from outside: "can we fix this" | **no file yet — owed** |
| 12 | 12-02 07:19: "# 1 yes" = Steps 2-3 follow the rig map's default even on a hand run without WATCHER. 07:12: WATCHER hand-down "agreed this is next" | `OWNER_RULING_step23_default_follow_20261202.txt` |

Not rulings:
- Making the public repo private: a thought only ("just a thougth"), no task.
- Order proposed by Alpha 12-02 07:17 and not objected to, **not explicitly ruled**: finish automatic O-6 now; remove the old
  addresses and the bare-metal profile from the repo after the Step 0-6 run. Decision 8 therefore waits. Confirm with the owner.
- "Stop, not warn" on an unmapped job path is Alpha's call, recorded as such in file 12. One-line change either way.

## 2. What was done

### 2.1 Step 2-3 faults (all in agent worktrees; nothing landed)

- **s36a build** (`20261201-192617-s36a_step23fix`): B16 fixed (Step 3 localhost jobs read and write the run's own tree,
  `--local-tree/--job-base`); O-6 as opt-in (`TFM_RIG_PROFILE`, new `step23_endpoints.py`). Contains an unapplied 9-line WATCHER
  diff near `agents/watcher_agent.py:3113`.
- **s36b blind proof tests**: 19 tests.
- **s37x attack**: no BREAK, 7 WEAK (W1-W7).
- **s38f fix-up** (`20261201-211317-s38f_step23fixup`), report read in full 12-02: W1, W2, W4, W5, W6, W7 fixed; opt-in (A1) left
  alone as instructed. Agent's numbers: build tests 37 passed; proof 19 passed with the variable, 5 fail without it (the opt-in gap);
  item4 80/80, item4b 34/34 + 30/30 mutants, item4c 55/55 + 54/54 mutants with `--baseline-rev d1dfa3f`, launcher c1 18/18, vote
  harness 15/15. **Not re-run by the lead.** Combined patch against clean `75dc413`:
  `docs/drafts/step06_v1/STEP23_FIXUP_COMBINED_20261201.patch`, sha256 `8b6cee096792590ae84cda749847d8f673d65baceefee245c422db38f12daacf`.
- Also finished and read (notes): s36c runbook update (owner choices OC-1/2/5/6 open), s36d verification of Beta's R2 on the item 7 plan (all 11 points confirmed).

Background the owner asked for on 12-02: the rig map (`rig_profiles_config.json`, `default_profile: "proxmox"`) and its resolver
(`execution_set.py`) landed 2026-08-01 at `63e627f` (S185). WATCHER and Step 1 translate the config's old addresses through it.
Steps 2 and 3 were never connected; that is O-6. `docs/CHAPTER_9_AUDIT.md` row 7 calls the old addresses in the config deliberate.
The bare metal was wiped 2026-11-28, so the raw addresses are dead from that date. When Steps 2-3 last ran on the rigs: UNVERIFIED.

### 2.2 Item 7 Lane 1 (walk-forward gate), agents finished, **reports unread**

- s37a build brief: `20261201-204511-s37a_lane1brief/docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` (read, notes): units,
  frozen interfaces, gates G01-G35, pending owner points P1-P12, U1b follow-up needed.
- s37b (U1 driver), s38_U2, s38_U3, s38_U4, s38_T (blind tests): all have `.done` markers. None read.

### 2.3 Old addresses

- Maps (read, notes): `20261201-213053-s39a_addrmap_repo/docs/drafts/addr_v1/MAP_OLD_ADDRESSES_REPO_20261201.md` (change order
  groups 1-8) and `20261201-213055-s39b_addrmap_hosts/.../MAP_OLD_ADDRESSES_HOSTS_20261201.md`. Re-open before quoting.
- Addresses. Old, dead: rigs .120 / .154 / .162, Zeus .127. Current: rig containers (CT100) .122 / .156 / .164; Proxmox hosts
  .121 / .155 / .163 / .128; VM101 .177; SER8 .24; Kamrui .152 (all 192.168.3.x).
- **Repo: nothing changed.** A config-only edit would break WATCHER's cross-check, the launcher and the AMD driver setup
  (`scripts_coordinator.py:79`) and change the fleet identity stamp (notes).
- **SER8 `~/mcp/cluster_status.py`** replaced 12-01 22:37. New sha256 prefix `3a3533b4440805f1`; old file `cluster_status.py.bak_20261201`.
  Dead Ubuntu addresses and branches removed; rig commands go to the Proxmox hosts. Not run on SER8; the Claude desktop app there
  must be restarted to load it. The tracked draft `docs/drafts/ser8_mcp_cluster_status/cluster_status.py` is now behind the live file (a to-do line is owed).
- **SER8 `~/.ssh/config`**: `zeus` -> .177, `rig6600` -> .122, `rig6600b` -> .156, `rig6600c` -> .164 (backup `config.bak_20261201`).
  12-02: `rzeus`, `rrig6600`, `rrig6600b`, `rrig6600c` switched from Vultr ports to `ProxyJump vultr` at the same targets (backup
  `config.bak_20261202`). `ssh -G rzeus` on SER8 reads .177 via vultr. No connection opened.
- **Phone (Termux) `~/.ssh/config`**, edited over USB from SER8 with `adb shell run-as com.termux`: the same eight shortcuts
  repointed the same way. Read back identical; backup `config.bak_20261202` beside it. Not tested from the phone. The rig shortcuts
  log in as `michael`; whether that user exists in the containers is UNVERIFIED.
- **Kamrui `~/.ssh/authorized_keys`**: the phone's public key (`u0_a380@localhost`, SHA256 `0vZpoW...`) added; backup
  `authorized_keys.bak_20261202`. Cause of the password prompt: the key was not in the list. Login not tested.
- **Vultr: untouched.** Draft `DRAFT_VULTR_FORWARDS_20261201.md` was sent to the owner in chat; sources copied to VM101
  `~/tfm_inbox/vultr_draft/` (SER8's `zeus-proxmox-build/vps/setup_vps_tunnels.sh` and `docs/NETWORK.md`). With phone and SER8 on the
  jump method, Alpha suggested shelving it; the owner has not answered. Still dead: the dashboard link on Vultr port 5002.
- Kamrui's Moonlight setup is the owner's to fix.

### 2.4 Rigs

- rig-6600: container CT100 did not start because `/dev/kfd` was absent without `amdgpu` loaded. `/etc/modules-load.d/amdgpu.conf`
  created on pve-rig6600 (.121) 12-01 22:02, same content as rig-6600c. **Unproven until its next boot.** Its CT100 (.122) was never
  searched for old addresses.
- All rig hosts: the boot Telegram message fails (DNS timeout during a link drop, one attempt, script always exits 0). A retry fix
  is recommended and **awaits the owner's yes**.
- rig-6600b showed four cards powered with the GPU supply thought off. The owner will check that supply himself.
- Diagnosis reports (read, notes): `20261201-214325-s41_rig-6600/docs/drafts/rigs_v1/DIAG_rig-6600_20261201.md`, `20261201-214326-s41_rig-6600b/...`.
- Power: `~/smart-plugs/bin/python ~/tuya-config/rigpower.py status|on|off|cycle rig-6600|rig-6600b|rig-6600c`. **Never switch the
  Zeus outlet (switch_3) or the whole strip.** `off` only after a clean shutdown. GPU supplies are separate and hand-switched.

### 2.5 Backup of VM101's small state

- Design agreed with the owner (notes): script `~/bin/tfm_state_backup.sh` on VM101; runs 10 minutes after boot, every 2 hours, and
  at clean shutdown with a 90-second limit; copy 1 = rsync snapshots to `root@192.168.3.128:/mnt/crucial-bk/tfm-small-backup/`
  (14 days); copy 2 = git push to the private repo `mmercalde/tfm-state-private` (created empty 12-01 21:43 with SER8's `gh`; URL in
  `~/.config/tfm_state_backup.conf`); status line `~/tfm_state_backup.status` read at each session start; secrets excluded.
- Builder s40 (`20261201-213716-s40_statebackup`) is finished, **report unread**. Read 07:26: `~/bin/tfm_state_backup.sh` exists on
  VM101; `~/tfm_state_backup.status` does not. Whether the agent or an earlier step put the script there, whether any timer is
  installed, and whether anything has been pushed: UNVERIFIED. **Check before anything else touches it.**
- Owner's condition: he sees the include and exclude lists before the first push. The push goes only to `tfm-state-private`, never to the TFM repos.
- The 302 GB full image of 2026-11-29 on the Zeus backup drive still exists (notes); the weekly job is disabled. Proxmox Backup Server was mentioned as a later option, not approved.

## 3. Agents running now (launched 2026-12-02 07:21, Opus, own worktrees, no GPU, no rigs)

| Agent | Worktree under `/mnt/scratch/tfm_worktrees/sub/` | Job | Deliverable in `docs/drafts/step06_v1/` |
|---|---|---|---|
| s42a build | `20261202-072120-s42a_step23auto` | Starts from the s38f patch. (1) No variable = follow the rig map default, with one explicit opt-out; missing map = error. (2) WATCHER hands the frozen set's profile name to Steps 2-3. (3) Unmapped job path stops the run, rc 2, with an override flag. Also checks ROCm setup under translated addresses | `READY_STEP23_AUTO_20261202.md`, `STEP23_AUTO_COMBINED_20261202.patch`, `WATCHER_HANDDOWN_20261202.patch` |
| s42t blind tests | `20261202-072123-s42t_step23autoproof` | Tests S1-S7 from the specification, without reading s42a | `tests/test_step23_auto_proof.py`, `READY_STEP23_AUTO_PROOF_TESTS_20261202.md` |
| s42r search | `20261202-072126-s42r_b17map` | Prior record and fault map for B17 (Step 2 results land in the main tree) and the stale ramdisk check | `MAP_B17_AND_RAMDISK_20261202.md` |

Prompts: `~/tfm_inbox/s42a_step23auto.txt`, `s42t_step23autoproof.txt`, `s42r_b17map.txt` (rules tail `s36_rules.txt`).
A check-in is scheduled in this session for about 08:02 PST. **Not launched yet:** the attack agent on s42a; it needs the build to exist.

How to read reports: `python3 -m http.server 7698 --directory ~/tfm_worktrees` is running on VM101; open
`http://127.0.0.1:7698/sub/<worktree>/...` in the SER8 Chrome. Terminal: `http://127.0.0.1:7681`. Typed text must be ASCII.

## 4. Unread finished reports

1. s37b U1 driver; s38_U2; s38_U3; s38_U4; s38_T blind tests (item 7 Lane 1).
2. s40 backup builder.

## 5. Next steps, in order

1. When s42a is done: read its report in full; launch the attack agent on it; run s42t's tests against s42a's build.
2. Fresh-copy proof (full suite list, two clean clones side by side). Beta before-commit review: this is coordinator code and the
   WATCHER launch path. Then ask the owner for the yes to land. `agents/watcher_agent.py` is applied by the owner by hand.
3. Read s42r; propose the smallest fixes for B17 and the ramdisk check.
4. Read the Lane 1 reports one at a time; reconcile s37b's names with the brief's sections 2.2-2.3; plan U1b; then merge, attack, Beta code round, proof.
5. Backup: verify what is installed (2.5), read s40, show the owner the lists and the measured size, install, first push only after he has seen them.
6. Step 0-6 run still needs: the Step 2-3 fixes landed; the runbook choices OC-1/2/5/6; rigs up with GPU supplies on; netconsole re-armed; the survivor-volume gate override; the owner launches. Tell him before any GPU run.

## 6. Waiting on the owner

- Yes or no on the rig boot-message retry fix.
- Shelve the Vultr draft or apply it (and what to do about the port 5002 dashboard link).
- Confirm the order in section 1: old-address removal after the Step 0-6 run.
- Warn or stop on an unmapped job path (Alpha chose stop).
- Item 7 open points P1-P12 in the Lane 1 brief (for example the release rule default and the retrain cadence).
- Root `test_prediction_generator.py`: fix or retire (already on the to-do list).

## 7. To-do lines owed (`docs/TODO_CONSOLIDATED.md`, to land with the owner's yes)

The list is tracked at `75dc413` and was **not** edited this session.

- Step 0-6 row: B16 fixed in a worktree; O-6 automatic in progress; B17 and the ramdisk check open.
- New: remove the old addresses and the bare-metal profile; the `CLAUDE.md` section 3 rule on the old addresses is lifted by owner ruling 5 and its text must change.
- New: VM101 small-state backup.
- New: rig boot-message retry; rig-6600 amdgpu load file unproven until next boot.
- New: SER8 status tool changed; the tracked draft copy is behind.
- Ruling files owed for decisions 10 and 11.

## 8. Slips this session (so the next session does not repeat them)

- Told the owner USB debugging could not read Termux's files without checking. It can (`run-as com.termux`).
- Quoted the rig-map facts from notes before re-opening the source.
- Should have raised that the `CLAUDE.md` section 3 address rule was stale before the owner had to ask why the addresses could not simply be changed.
- Acted on "can we fix this" (Kamrui key) and chose "stop" over "warn" without a plain yes. Both flagged, both reversible.
- Presented the Step 2-3 repair and the repo-wide address removal as one large job. They are two; only the first blocks the Step 0-6 run.

## 9. Housekeeping

- VM101 scratch: 188 GB free (07:26). s37x left a 2.5 GB clean clone at its `logs/s37x/clean`, deletable (notes).
- The agent s36a left an empty folder in the main tree on 12-01; removed.
- Chrome: device `337d9ee9-...`, terminal tab id changes after a reboot; one tab per batch.
