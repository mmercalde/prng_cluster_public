# TFM Session Handoff — 2026-12-08 (updated 21:38 PST; keep current, keep short)

Read CLAUDE.md first. Clone mmercalde/prng_cluster_public before asking Michael for files. Short, plain answers, one thing at a time. Every status list comes from the records with its source, never from memory.

**One lead per terminal.** Check `HISTTIMEFORMAT='%T ' history | tail` before typing. Absolute paths. The terminal drops non-ASCII (transfer files as gzip+base64). VM101 web terminal = tmux session `tfm` under ttyd (do not start other tmux sessions).

## T. SAVE TOKENS — ULTRA AND API CREDITS ARE BOTH LOW (owner 21:32-21:38)
Owner 21:34: "no my api's have burned out also-thats why I specifically asked for Gemini." Owner 21:36: "While I do want to utilize Gemini -and codex for review - I don't want to specifically use Gemini for everything." Owner 21:38 chose: **ask me per job**.
1. **Agent route: ask Michael per job.** Before each launch, name the job and the proposed route (Gemini `--route gemini`, Codex as reviewer, or a Claude agent `--route subscription`) and wait for his yes. He wants Gemini used, and Codex for review. Tonight the lead put most builds and all attacks on Claude subscription agents without asking (~$22 of Ultra usage) — do not repeat. Gemini cannot read other worktrees or ~/tfm_inbox: stage its inputs in /tmp (or logs/o2_inputs in the main tree) and have the brief `cp` them in; its reports go to /tmp and must be copied to ~/tfm_inbox.
2. **Read the terminal as text, not screenshots.** ttyd draws on a canvas, so get_page_text returns nothing and the lead fell back to screenshots/zooms (expensive). First thing next session, TEST reading the xterm buffer with the Chrome javascript tool, e.g. `const b=window.term.buffer.active; let o=[]; for(let i=Math.max(0,b.length-60);i<b.length;i++) o.push(b.getLine(i).translateToString(true)); o.join('\n')`. UNTESTED: `window.term` expected in ttyd but not confirmed. Screenshots only as a fallback.
3. Print less: `| tail`, `| cut -c1-160`, grep result lines; read only the parts of reports needed.
4. Keep the chat short; start a new chat early with the handoff.

## R. ZEUS REBOOT at ~21:40 (owner 21:10: "Stop. do not task the attack agents. Zeus needs to reboot.")
- **All agents finished before the reboot** (`api-agent status`: 0 running at 21:23). s164t done 21:05 ($2.13), s164v (Gemini) done ~21:09, s164r done 21:22 ($5.14, over its $5 cap by $0.14). **No attack agents tasked** (owner order) — re-attack of s164t/v/r is still owed, only when Michael says go (route per T1).
- **Files safe:** worktrees on VM101 disk (`/home/michael/.local/state/api-agents/worktrees/`), reports in ~/tfm_inbox. Everything from /tmp copied to **`/home/michael/tfm_inbox/tmp_rescue_20261208/`**: s157z/s161v/s162v/s164v reports, s163a attack copy, `s164v_in/`, `api-agent.bak_20261208` (launcher backup), `agytest/`. `sync` done.
- **Interrupted by the reboot — restart after:**
  1. Drive upload `~/tfm_inbox/gdrive_upload_20261208/upload.sh` (was on pass 4 of 6, rclone copy pass4_20261205). rclone copy skips files already on Drive. Restart with nohup.
  2. `~/tfm_inbox/step5_preserve_20261208/drive_step5.sh` (waited on old pid 883241; restart after upload.sh, or edit to wait on the new pid). Archive /home/michael/tfm_research_archive/step5_experiments_20261208.tar.zst is on disk, unaffected.
  3. `zeus_cleanup.sh` (deletes the Zeus Step 5 copy only after Drive log shows copy rc=0 and cryptcheck rc=0; the Zeus copy at /mnt/crucial-bk/tfm_research stays until then).
  4. Console servers on VM101 ports 7690 (main) and 7691 (O2 preview) and the SER8 tunnels.
  5. Check VM101 web terminal (ttyd) comes back.

## 0. State at 21:38
- **Main = `1b33964`** (`6557cae` B127 + `1b33964` Beta's O2 design package, both landed by Michael tonight). Nothing staged for land yet.
- **Rigs:** rig-6600 and 6600b off. **rig-6600c ON, Michael is using it: DO NOT TOUCH** (owner 17:10).
- **SER8 web terminal is automatic** (systemd user service `claude-ttyd`, linger on, login autostart; root ttyd on 0.0.0.0 disabled). SER8 tunnels `ssh -N -L` to VM101 ports 7690 and 7691.
- **O2 preview (real data)** on VM101 port 7691: `/home/michael/tfm_worktrees/o2preview` = main + lane T files (s161t) + lane V files (s161z); `nohup python3 observation_console/serve.py --port 7691 --cache /home/michael/tfm_observation_build`. Cache: 44 records, all original_verified, 1.7 MB. **Cache predates weight histograms (s163a A-4); rebuild after the s164 fixes pass.** Preview only, not landed.
- **Measured from the preview, not yet checked against the record (R-22/B116):** run06r2c NN — Optuna chose 191-147-89, the model built was 256-128-64.

## 1. Rulings tonight (logs/e2e_session/)
- `OWNER_RULING_step5_drive_20261208.txt` — Google Drive is the backup place; clean SER8/Zeus copies.
- `OWNER_RULING_lead_list_20261208.txt` — B109 = count the run's own new survivors; Run 3 closes the Step 0-6 test row; scraper 1992-1999 separate rebuild + dev data ends at first real sealed draw; B46 full list compacted; rig-6600c do not touch.
- `BETA_O2_PLAN_REVIEW_20261208.txt` — Beta NO OBJECTION on O2 plan v1 + contract (three clarifications, now in v1.1).
- `OWNER_RULING_console_nn_history_20261208.txt` — **NN history gap (row B128):** weight, gradient and activation history were never recorded during training, so the console shows "absent". Now: per-layer weight histograms from the saved model state (contract v1.3, 32 bins). Later (B128): record history during training.
- `OWNER_RULING_console_plain_language_20261208.txt` — **Console in plain language first, technical on request** (owner 20:03-20:04).
- `OWNER_RULING_receiver_firewall_20261208.txt` — **No firewall on SER8 for UDP 8089** (owner 20:15). Non-allow-listed sources are handled inside the receiver.
- Agent route per job (owner 21:34-21:38, section T1) — not yet written as a ruling file; write it next session.
- Pending to-do rows (not yet in master TODO): `TODO_ROWS_PENDING_20261208.md` (B128 appended).

## 2. Agents (reports in ~/tfm_inbox unless noted)
**Done, report not yet read by the lead:** s164t (histogram extractor + serve.py fix, s164t_REPORT.md), s164v (Gemini view fix, tmp_rescue_20261208/s164v_REPORT.md), s164r (receiver fix round 2, s164r_REPORT.md), s156a (four analyses), s157d (master TODO + O2_PROGRESS + M0 docs stage), s161b (B94 fix round; open wording question "clear model files too" vs the ruling).
**Gemini tonight:** s161z, s162v, s164v (lane V, the console page). Everything else was Claude.
**Attacks done tonight:** s163a (histograms, $2.60): no blocker, 4 major (A-1 view test red when really run; A-2 test bans a word the V-2 fix writes; A-3 serve.py v1.3 gate lets contract breaks through; A-4 real cache has no histograms but served fully trusted). s163b (receiver re-attack, $2.44): s160r blocker FIXED; 2 majors fixed, 1 partly fixed; new N1 FIFO hang, new N2 non-allow-listed starvation.
**Failed, owed a relaunch (route per T1):** s156b (B46 clean-up list, max turns, $3.54).
Tonight's Claude agent costs (subscription route): s160r $2.03, s161p $3.13, s161r $2.67, s162t $1.81, s163a $2.60, s163b $2.44, s164t $2.13, s164r $5.14, plus earlier.

## 3. Gemini build failures — fixed (doc `claude/GEMINI_BUILD_FAILURES_20261208.md`)
Fix in Michael's launcher `~/claude-api-agents` (**uncommitted; his repo; backup in tmp_rescue_20261208/api-agent.bak_20261208**): `bin/gemini_policy_hook.py` (PreToolUse "deny" for off-list actions, never allow, fails closed), wired in `gemini_exec()`; standing-line rule; `git check-ignore` allowed. Tests 156 passed. Proven live on s161z, s162v, s164v. Gemini cannot read other worktrees: stage its inputs in /tmp.

## 4. Observation Console O2 (B111/B126)
- Plan v1 + contract: project docs `claude/O2_IMPLEMENTATION_PLAN_v1_20261208.md`, `claude/O2_OBSERVATION_CONTRACT_v1_20261208.md`. Agent copy with v1.2 + v1.3 appended: `/home/michael/distributed_prng_analysis/logs/o2_inputs/`.
- Lanes (file ownership unchanged; route per job, T1): T ingest/**, serve.py; V static/**, o2_samples/**, tests/test_console_o2_view*; T4 ingest/proxmox_rrd.py; receiver ingest/metric_receiver.py + systemd unit.
- **Next (when Michael says go):** read s164 reports; re-attack; rebuild preview cache (CPU only); plain-language lane V job. **M1 owed:** fresh-copy proof, Beta (Codex) relay review, stage, owner `land`.
- **Proxmox telemetry:** Zeus PVE 9.2.3, no metric server yet. After receiver passes, **owner yes needed** to start the listener on SER8 and add `pvesh create /cluster/metrics/server/tfm-ser8 --type influxdb --influxdbproto udp --server <SER8 IP> --port 8089` on Zeus. Record format stays `tfm.proxmox_metric_line.v1`.

## 5. Step 5 preservation (B125)
Manifest done (42,957 files, sha 29f2c7e2). Archive 24,992,745,565 bytes on VM101 disk. Drive copy NOT done yet (see section R). Zeus copy verified 16:22, still present. SER8 copy deleted 16:46. Missing-measurements list: ~/tfm_inbox/s154a_MISSING_MEASUREMENTS.md. Final B125 report owed after the Drive check.

## 6. Next for the lead
1. Section T item 2 (test text reading), then section R restarts.
2. Read s164t/s164v/s164r; re-attack only when Michael says (route per T1); rebuild preview cache; plain-language job.
3. M1 proof, Beta relay, land.
4. Read s157d; stage docs land with B128 and tonight's rulings.
5. B94: settle s161b wording question; Beta; land.
6. Read s156a and report. Relaunch B46 list (route per T1).
7. Check NN 191-147-89 vs 256-128-64 against R-22/B116.
8. B109 build; rig code sync (owner yes before any rig).
9. Launcher changes uncommitted; give Michael commit commands if he wants.

## 7. Rules
--max-turns and --cap on every launch; ask Michael the route for every agent job; report any agent over ~60 min; no land while a Beta relay runs; nothing lands without his `land`; tell him before touching any rig; nohup, never tmux; short plain answers; do not repeat finished tests; backups go on Google Drive; save tokens (section T).
