# TFM Session Handoff — 2026-12-09 (rewritten 21:55 PST; keep short)

Read CLAUDE.md first. Clone mmercalde/prng_cluster_public before asking Michael for files. Short, plain answers, one thing at a time. Read the record before proposing; the master list row is the status, never keyword matching.

## T. Tools
- **VM101 terminal:** Chrome deviceId 337d9ee9-34bf-4c11-b6a3-c487c96374e1, tab "tmux … (zeus-ubuntu-vm)". Type with `window.term.paste(cmd)` + Enter KeyboardEvent on `.xterm-helper-textarea`; read `window.term.buffer.active`; replace `= & ?` in output (the tool blocks them); the javascript tool times out at 45 s and truncates near 1,200 chars, so read in slices. Echo a marker (MKxx) and slice after it.
- **SER8 terminal:** deviceId ccf1b0b0-8904-4982-933f-39d71d37fa77, same method.
- **Lead → VM101 files:** build text in JS with `String.raw` + `btoa` (no backticks or `${` in the text), or gzip+base64; always check md5 on VM101. One bad base64 transcription happened today.
- **Agents:** api-agent. Subscription route: the cap is NOT enforced (only the "anthropic" route passes --max-budget-usd, `bin/api-agent` ~1266); dollar figures there are would-have-cost, not billed. Gemini route: Google plan quota ran out twice today (12:21, 17:42; resets ~25-50 min later); Gemini briefs must forbid the UpdateSteps/ManageTask tools (they end the turn). Owner 18:03: attacks by **Claude subscription and Codex**; Codex only through `scripts/beta_relay.py`. Poll agents every ~10 min (today two finished unseen).
- **owner_land:** move identical untracked copies in the main tree aside first (NEW-EXISTS refusal); worktree names letters/digits/./- only; Michael types `land` himself.

## 0. State at 21:55
- **Main = `d01fa0c`.** Today's lands: `601aa61`, `d0ed7e5`, `f3e4dd7`, `088e0f0` (master list), `c15d1b0` (selfplay v1.1, contract wording v1.3), `87b643a` (selfplay v1.2, Beta courtesy review), `bfcc944` (O2 contract v1.3 on main), `d01fa0c` (O2 trust build).
- **Staged, waiting for Michael's `land`:** `~/tfm_worktrees/todoeod-20261209` — master list: B111 hash `d01fa0c`, B77 Drive backup DONE + local copies deleted, B104 Q3 parked, header line. Landing check pass. Command: `cd ~/distributed_prng_analysis && python3 scripts/owner_land.py --worktree todoeod-20261209 docs/TODO_CONSOLIDATED.md -m "Master to-do: 2026-12-09 evening — B111 d01fa0c, B77 Drive backup done, B104 Q3 parked"`.
- **Nothing running.** No agents, no uploads, no relay. Rigs: rig-6600c is Michael's (do not touch); others off.
- **Console preview** for Michael: SER8 http://127.0.0.1:7691 (and /training), served from `~/tfm_worktrees/o2land-20261209` (= `d01fa0c` code) with cache `~/tfm_observation_build_v13` (44 real records, all trusted). Port 7690 serves O1 from main.

## 1. Rulings today (logs/e2e_session/)
- `OWNER_RULING_open_questions_20261209.txt` (24 of 28); `OWNER_RULING_no_waiting_20261209.txt` (B32 D5-D7 = lead's recommendations, **confirmed 12:00**).
- Selfplay: `..._selfplay_separate_`, `..._selfplay_idle_any_resources_`, `..._selfplay_drawtimes_` (1:00 and 6:30 p.m. PT are Daily 3 **entry-close** times; draws follow; used as hand-back deadlines). D1-D3 decided; design doc v1.2 on main.
- `OWNER_RULING_q3_parked_no_scraper_20261209.txt` (13:49): Beta's selfplay Q3 thread parked until the live-draw scraper (6-P2) exists. Draft reply unsent.
- Backups (19:22-19:31): Google Drive is the only copy. Deleted Zeus `tfm-only-copy` (57 GB), SER8 `~/tfm_offsite` (40 GB), VM101 TFM-only copy, Step 5 archive and pieces, preserve archives (~103 GB). Kept: Zeus `models`, `zeus-host-config`, `tfm-small-backup`; SER8 `~/backups` (personal).
- 19:34: state-backup pruning — `~/bin/tfm_state_backup_prune.sh`, systemd drop-in `/etc/systemd/system/tfm-state-backup.service.d/prune.conf` (ExecStartPost, keeps newest 24 on Zeus).

## 2. Console O2 (B111)
Landed `d01fa0c` after Beta X-CONSOLE-O2-TRUST R1-R6 (R6 NO OBJECTION). Design R2: one shared validator `observation_console/o2_validate.py`, one server verdict, deny-by-default page, no trusted backfill, captions from checked values, rule 5 by meaning, split seed int in [0, 2**32) (lead's own fix for R5 Q2). Reports: `logs/e2e_session/o2_trust_20261209/`. **Left (B111 OPEN):** two s178a MINOR items (9 partly, 11); O2 acceptance O2-A..O2-I; SER8 cache copy step; proof ran the console suites only, not the repo's full list.

## 3. Owed
- Michael has a **Beta document** to share — next chat.
- Rig code sync (owner yes before any rig), then selfplay build (design doc v1.2 §16).
- Older: s156a report; B46 relaunch; B109 build; Proxmox telemetry commands; K2 (attack s166b, test_r19 update); full Step 1 suites for s167c (B123) in the venv.
- Today's console agent worktrees (s165-s179) can be cleaned after Michael's yes; keep reports.

## 4. Rules
Ask Michael before any agent while he is watching ("dont start any new agents once this work begins", 12:11) unless he has said proceed for that work; nothing lands without his `land`; tell him before any GPU run or rig; nohup, never tmux; backups go on Google Drive; read the record first.
