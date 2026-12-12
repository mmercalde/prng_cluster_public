# TFM session handoff, 2026-12-05 18:35 (Addendum 14) — START HERE

Supersedes Addenda 11-13 for everything below. Main is **1637ebe** (origin and public); `git status` clean; nothing committed, pushed or landed today after it. All owner ruling files of today are in VM101 `~/distributed_prng_analysis/logs/e2e_session/` (git-ignored; covered by the VM101 state backup to the private GitHub repo).

## 0. Immediate next steps (in order)

1. **Wait for agent s106a** (item 7 cross-check build, running since 17:54). Read `s106a/docs/drafts/item7_v1/READY_ITEM7_CROSSCHECK_20261205.md`.
2. **Run 1 of Steps 0-6 (shake-out).** Owner go given (runs123 ruling). Use the runbook as edited by **s108d** (in `/home/michael/tfm_worktrees/s108d/`, not yet landed): `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` + `CHECK_RUNBOOK06_THREE_RUNS_20261203.md`. Pre-launch:
   - P03 netconsole re-arm (receiver on VM101; `dmesg -n 7` + modprobe netconsole on each Proxmox host .121/.155/.163; fresh NCPROOF lines);
   - P02 card check counts AMD cards (vendor 0x1002), 8 per CT (9 render nodes is expected);
   - P02b code-hash check (P01b deploy already done 2026-12-03);
   - P05: no `api-agent _worker` or `claude -p` process on VM101 at launch;
   - P07a: build the run-local cut with `make_cut_run1_20261205.py` (sha256 7ba5afb8…ea41), cut sha256 6a4d1a9cd06c…, rows [14453, 18068);
   - window W12_O1434 (anchor 1434, size 12, midday, 2025-02-18..2025-03-01), 2,892/723 split;
   - **tell the owner before the GPU launch.** Cap one-off is given if the volume gate refuses (P10, now pointed at the cut; the new window's residue digest is unmeasured — record it).
3. **Item 7 fix pass** for attack s106x findings (below), on top of s106a's set. May run during run 1 only under the conditions in `OWNER_RULING_fixpass_during_run1_20261205.txt` (nice, ≤4 lanes, CPU only incl. LightGBM/XGBoost/CatBoost, never `/dev/shm/prng`, no W/G self-tests until run 1 ends); otherwise after run 1. Then a narrow re-attack, Beta R1 request (draft by s103b: `s103b/docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v1.md`, update it for today's changes), fresh-copy proof (two clones, full suite list), owner `land`. `agents/watcher_agent.py` is landed by the owner by hand.
4. **Run 2**: same cut and anchor 1434, only thresholds change. Run 3 decided after runs 1-2 (row B37 open).

## 1. Owner rulings today (file, sha256 first 12)

| File | sha | Content |
|---|---|---|
| OWNER_RULING_item7_19q_20261205.txt | 3ed677a54674 | Item 7's 19 answers = lead picks (P1 shape (a); R1 state folder /home/michael/tfm_gate_state + backup; R3 strict 100; R4 Step 0-6 outputs; R5 600/block; R6 both tests; R7 first calibration counts; R8 keep + skip counter; R9 manual; R10 accept; R11 keep; R12 + proof test; F1-F7 as recommended). Principle: strict defaults, every value a setting, measure before loosening. |
| OWNER_RULING_runs123_20261205.txt | a328ca0a26eb | Runs 1-2 go after agents/storage; not in slice B; netconsole re-arm; OC values accepted; run 3 later. (Item 4 "runbook fixes later" superseded at 18:02.) |
| OWNER_RULING_item7_3q_20261205.txt | 84d78ca11eb1 | Committed pass test block_signflip (per_draw_exact stays a setting, all 8 scenarios required); skip counter hidden from chooser in masked shape; backup excludes sealed results. |
| OWNER_RULING_item7_s105a_3q_20261205.txt | b6c24c223770 | Exact cross-check of block_signflip p-value; keep counter hidden in masked shape; backup keeps declaration.json + arms_file.json per try only. Lead note: ~8 blocks on slice A → min p 1/256 → a try passes only if all 8 blocks favour the challenger; block size (R5) to revisit after real calibration. |
| OWNER_RULING_runbook_fix_now_20261205.txt | 7860c3a7e405 | Runbook fixes made now, before run 1; launch only after item 7 agents finish (P05 stands). |
| OWNER_RULING_run1_window_20261205.txt | ffba0f23a86a | Run 1 = post-B cut, anchor 1434; run-local version name OK; make_cut as one-off runbook text + TODO row to land it later; runs 1-2 are shake-out runs (cannot feed a gate try on A); gate's real-try data needs a later run whose window ends before slice A; **OQ-4 strict**: training on any draw of A or B disqualifies that slice; run 2 same cut/anchor. |
| OWNER_RULING_fixpass_during_run1_20261205.txt | c0d1be3c9f48 | Item 7 fix pass may run during run 1 "if it doesn't conflict" (conditions above). |
| Earlier today (Add. 11) | — | 06:41 personal projects/Downloads/keys "do not touch"; 07:27 & 08:08 scratch clean-up batches; 07:38 pass 6; 08:04 finished scratch work may be deleted. |

Other owner decisions today (chat): 14:08 big backups go to **Google Drive** (rclone crypt, encrypted; owner signs in once and picks the password; Zeus keeps small backups + the LLM library; SER8 `~/tfm_offsite` and Zeus `tfm-only-copy-20261204` move to Drive and are removed locally only after verification, asking first) — **not set up yet**. 13:23 delete the 282 GB VM101 image — done. Owner wants the dataset staleness noted: dataset ends **2026-02-26** (scraper 6-P2 not built).

## 2. Agents (all subscription route)

| Agent | Status | Cost | Output / notes |
|---|---|---|---|
| s103b item 7 Beta request | done | $2.19 | Beta R1 request draft; OWNER_SUMMARY_ITEM7 (19 questions, now answered) |
| s103i selfplay open items | done | $9.99 | PLAN_SELFPLAY_OPEN_ITEMS; Q3 answer draft |
| s103g C15 landing guard | done | $7.52 | **8 owner questions waiting** (Q1: flags on at every landing; agent recommends root-top-names + nested-objects; ignored-all would fail every landing on 82,606 ignored files). Then attack, Beta, land. |
| s103m selfplay four families (B44) | done | $9.92 | **4 owner questions waiting**: D4 reversal (refuse whole run vs trees win); NN on GPU vs CPU until a 3080 Ti is assigned; `agents/watcher_dispatch.py` keeps only 500 chars (REFUSED line lost; owner's file); stop when every family fails. configs/selfplay_config.json: stage by name. |
| s104a item 7 owner answers | done | $11.80 | 19 answers built; R12 found and fixed a real leak (Step 3 run copy got draws at/after origin; refusal LABEL_BLOCK_PAST_ORIGIN) |
| s104p (failed, API error turn 1) / s104p2 runs prior record | done | $0 / $5.79 | s104p/PRIOR_RECORD_RUNS123_20261205.md |
| s105a item 7 final three + W/G | done | $11.96 | 119 files; W 108/108, G 83/83 base=after; first W runs timed out under load and were rerun |
| s106x item 7 attack 3 | done | $8.78 | **4 findings** (tests in s106x/tests/attack3_item7/test_attack3.py; report ATTACK3_ITEM7_LANE1_20261205.md): A3-1 MEDIUM F5 compares only reservation fields (alpha 0.5 config passed) — fix: refuse unless every non-path key equals the committed config (`utils/gate_reservation.py:301`, `:304-317`); A3-2 MEDIUM calibration seed shopping via below-config replicate runs (`agents/walk_forward_gate.py:1471-1489`, `:1562`) — fix: first run of any replicate count fixes the seed; A3-3 MEDIUM backup copies journal.jsonl which holds ERROR/INSUFFICIENT and skipped_draws while slice OPEN (shape a) — fix: back up a journal with only the published verdict, or keep subtype in sealed files; A3-4 LOW builder loads all rows incl. slice B past origin (`e2e_build_run_copy.py:264`, `e2e_walk_forward.py:2004`; output still correct) — fix: pass each try a dataset file that stops at its origin. Held: block_signflip 8-block behaviour, crash/resume, other new refusals. |
| s106p run 1 window | done | $5.68 | s106p/PROPOSAL_RUN1_WINDOW_20261205.md |
| s106a item 7 cross-check | **running** | — | expected READY_ITEM7_CROSSCHECK_20261205.md (file list = s105a set + cross-check) |
| s107d runbook fix | done | $5.85 | 62 runbook edits + 10 check edits + Tuya doc rule 5; CLAUDE.md §3 replacement text in its report §4 (owner edits CLAUDE.md — not done) |
| s108d runbook window | done | $2.92 | run 1/2 window folded in; old boot text fixed in RIG_POWER_CONTROL_TUYA_REFERENCE.md:72, RUNBOOK_NETCONSOLE_REARM.md §2, RUN4_LAUNCH_CHECKLIST.md §1; 4 small questions (below) |

Today's would-have-cost at API rates ≈ $82 before s106a (not billed; subscription).

s108d's questions (lead may decide as docs details, tell owner): (1) the copied make_cut script's first line still says "draft" and cites the 14:30 ruling — fix both (changes its sha) or keep byte-identical; (2) lineage name `...-run06r1` reused for run 2 — acceptable or rename; (3) runbook §9 (run 3) still has run I's anchor 6695 — leave until run 3 is decided; (4) keep `pct status 100` in RUN4's Fail bullet.
s107d's question already decided by the lead (told owner 18:21): lead fills the window (done by s108d), fixes the 3 leftover boot texts (done), writes a record of the 2026-11-28 boot ruling (NOT yet written — owner said Proxmox first on all rigs and Zeus, CT100 start at boot; record from memory/chat, exact words not on file).

## 3. Zeus / SER8 hardware — DONE today

- SER8 Windows now runs from the **Kingston 1 TB** (exact copy; all 4 partition hashes matched). The 2 TB WD SN850X moved into Zeus.
- **Zeus layout:** WD SN850X 2 TB (VG `wd`, p1+p5) = `wd-thin` 1.78 TiB: VM101 main (932G) + scratch (395G), ~32% used. Crucial 1 TB (VG `games`) = `crucial-games` 900 GiB: VM100 games 800G (~46%). Timetec 1 TB = Proxmox + `local-lvm` (13%) + thin LV `pve/backups` 750G ext4 mounted at **`/mnt/crucial-bk`** (name kept; on the Timetec now) holding `tfm-only-copy-20261204` (54G), `models` (22G, NFS export to VM101 rw and rigs ro, unchanged), `tfm-small-backup`, `zeus-host-config-20261205`.
- Verified: VM100 games compare identical twice; backups rsync checksum 0 differences (1,033,226 files); VM101 restarted 16:00 from WD; fstrim reclaimed space. Deleted (owner yes): 282 GB VM101 image of 2026-11-29; old copies after verification.
- **Zeus host config backup** (storage.cfg, fstab ± backup, exports, interfaces, hosts, VM100/101 confs, LVM vgcfgbackup of games/pve/wd, GPTs of all 3 drives, layout.txt, SHA256SUMS): `/mnt/crucial-bk/zeus-host-config-20261205/` and VM101 `~/distributed_prng_analysis/logs/zeus_host_config/` (ALL-OK hash check; goes to GitHub via state backup).
- Timetec SMART: media/data integrity errors = 1 (unchanged after heavy copies), 1% used, 60-74 °C under the GPUs (heatsink fitted). Slow sustained writes (~100 MB/s under mixed load). Watch the error count.
- VM100 autostart back on; ASMedia USB 05:00.0 back to VM100 after reboot. Zeus logs in /root (win_copy, vm100_move*, s3_copy_bk*, s67_finish*, vm101_move_scsi*, GPT backups).
- Rigs: powered on 12:52 via rigpower.py (owner said GPU PSUs on); 3×8 = 24 AMD GPUs; CT100 running on all; idle, no GPU job yet.

## 4. Models found (owner asked; personal, not touched)
Zeus library: Qwen3.6-35B-A3B-MTP Q4_K_M 22G. rig-6600c `/mnt/models`: Qwen3.6-35B-A3B-UD 20.6G, Huihui-Qwen3.6-35B-A3B-abliterated 19.7G, DeepSeek-R1-Distill-Qwen-14B 8.4G. VM101: DeepSeek-R1-Distill-Qwen-14B 8.4G (`~/distributed_prng_analysis/models/`), Qwen2.5-1.5B-Instruct, dad-voice project (`dad_voice_finetuned_v3` 30 checkpoints = 69.7 GB; Qwen3-TTS 1.7B/0.6B; dots.tts; XTTS v2; OmniVoice; Whisper large-v3 + faster-whisper), MuseTalk, SadTalker+GFPGAN, LivePortrait, TripoSR. ~128 GB on VM101. Lead suggested (owner's call) keeping only the best voice epochs locally, rest to Drive.

## 5. Pending owner items (not blocking run 1)
1. C15 guard: 8 questions (s103g). 2. Four families: 4 questions (s103m). 3. Selfplay: contract wording (E), Q3 release bound, Q5/Q6 for LL-12/14 (s103i plan order: S149 fix first). 4. Google Drive rclone setup (sign-in + password). 5. CLAUDE.md §3 boot text (s107d report §4) — owner edit. 6. `git worktree prune` (90 stale), backup script skip-not-abort, C14 retire 11 branch worktrees, B42 note to Beta, B43 mutant credit. 7. R1 backup patch (s105a/s106a version, keeps declaration+arms only) — lead applies to `~/bin/tfm_state_backup.sh` after A3-3 is resolved. 8. Landing set later: item 7 (s105a/s106a + fix pass), runbook docs (s107d/s108d), TODO rows (today's rulings; make_cut to land; storage note), C15, four families.

## 6. Rules carried (verbatim where quoted)
- Nothing committed/pushed/landed without the owner's yes; he types `land` (scripts/owner_land.py). No work branches. nohup, never tmux for jobs. Tell the owner before any GPU run. Opus for agents.
- Personal projects, ~/Downloads, key/.env files: "Do not touch" / "Leave them alone". "Don't stop telegram."
- Agent briefs: RULES header + HARD RULE (nothing outlives the turn); write only inside own folder incl. TMPDIR; ≤6 lanes (VM101 overloaded once today when agents ran many lanes); launch: mkdir folder, write brief via `echo <b64> | base64 -d | gunzip`, check sha256, `api-agent run --dir`.
- Pitfall seen today: `pkill -f <name>` over ssh can kill your own ssh command when the name is in it; kill by PID. A live disk mirror writes every block (needs target ≥ virtual size); offline moves keep thin sparseness.
- Terminal: VM101 Chrome deviceId 337d9ee9-…; tab http://127.0.0.1:7681 (hostname zeus-ubuntu-vm). Zeus host: `ssh root@192.168.3.128` from VM101.
- A send_later check-in from the old chat fires at 18:42; the new chat should do the follow-up and ignore the old chat.
