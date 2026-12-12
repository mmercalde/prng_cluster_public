# TFM session handoff 2026-12-10, addendum 29 (LIVE; adds to addenda 7-28)

20:30 PST. Main `513224a`, clean.

## Owner 20:11 (verbatim in the ruling file)
"yeah- i cant login tot he desktop either- when the crrent agents stop and fiish lets land(if we can) and reboot vm101"

**Plan until the reboot (lead):**
- Start NO new agent and NO relay. Two agents are still running: **s230a** (B109 fresh-copy proof) and **s231a** (attack on B94 round 2), both with the memory rule.
- When s230a ends: if the proof passes, give Michael the landing command for the B109 package (his yes). If it does not pass, nothing code-side lands tonight.
- When both have ended and Michael has landed (or declined): tell him "clear to reboot". Michael reboots VM101 himself (the lead does not hold his sudo password and no agent reboots a host).
- **Before the reboot, check:** no `api-agent _worker` process, no `beta_relay.py`, no `owner_land.py`; main clean; nothing needed in `/tmp` (it is lost on reboot; the memory rule is saved as `~/tfm_worktrees/_briefs/20261210/MEMORY_RULE.txt`; agent worktrees and run records are under `~/.local/state/api-agents/`, staging under `~/tfm_worktrees/`, all on disk).

**After the reboot (lead, via the SER8 browser, `ssh zeus`; or VM101's own web terminal if Michael restarts it):**
1. Confirm hostname, `git status` clean, HEAD.
2. Restart the lane watcher: `setsid nohup ~/bin/tfm_lane_watch.sh > /dev/null 2>&1 < /dev/null &`
3. Relays under the standing go (owner 19:12; "tonight"), one at a time, in this order as ready: B123, scraper R3, B94 round 2.
4. Relaunch the R1+R3 attack (was s222a) as s232a: `BRIEF_s222a.md` + MEMORY_RULE.txt.
5. Memory rule stays: at most two test-heavy agents at once.

## Ready and waiting for the relays (both read 20:20)
**B123 — s229a done.** `20261210-200641-s229a`: package applies cleanly on `513224a`, same five code files byte for byte; attack 6 copied in; request `docs/exchange/to_beta/X-B123-SETTINGS_R1_...md` final sha `211502f165f5de2a...`; three corrections made (limit 2, limit 6, Q3); new Q9 on the two rare cases; `PACKAGE_B123_FINAL.md`. Four git-ignored paths it names exist only in the main tree (two owner-ruling files, `optuna_studies/`, one more: see READY_s229a.md).
To send: clone main to `~/tfm_worktrees/b123-20261210`, apply s229a's `git diff` + untracked files, copy the request into main `docs/exchange/to_beta/`, stop watcher, `scripts/beta_relay.py --request ...` (model: `relay_b109_r1.sh` in the briefs folder; change the three names and the HEAD check). If main has moved since `513224a` (B109 landing), update the request's base commit first and recompute its hash.

**Scraper R3 — s233a done: send after two small edits to the reply.** `20261210-200650-s233a/docs/drafts/scraper_6p2/CONFIRM_REV8_s233a.md`. REV8 (sha starts `cae58551`) and the change table stay as they are. Edits in `X-6P2-SCRAPER_R3_ALPHA_REPLY_rev8.md` (in s226a's worktree `20261210-193912-s226a`): line 52 base commit -> current main at send time; line 33 `OWNER_RULING_item6_questions_20261130.txt:2` -> `logs/e2e_session/OWNER_RULING_item6_questions_20261130.txt:2`. Then recompute the reply's own hash where recorded. **14 untracked files must be placed in the main tree before the relay** (ten named in the reply, four cited only in REV8; the report lists them); remove the lead's copies after the relay as with R2, except the reply itself.

## Summaries saved on disk
`~/tfm_worktrees/_briefs/20261210/r_2933.txt` (Result sections of s229a and s233a).
