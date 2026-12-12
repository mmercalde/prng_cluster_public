# TFM session handoff 2026-12-10, addendum 28 (LIVE; adds to addenda 7-27)

20:25 PST.

## INCIDENT: out of memory on VM101 at 20:03:13
- VM101 has 21 GB of memory, no swap, 22 cores. The kernel's OOM killer fired (`journalctl -k`: "Out of memory: Killed process 3993 (chrome)"; global_oom in the gnome-session slice). The desktop session `:0` ended at 20:03 and with it Chrome, the `tfm` tmux session, the lane watcher and **three agents: s222a (attack on R1 builder + R3 guard), s227a (attack on B94 round 2), s228a (B109 fresh-copy proof)**. None left a report; their `status` files still say running; `/tmp/s228a` held 7.7 GB of scratch clones (removed by the lead).
- VM101 itself did not reboot (uptime 12:58 at 20:04). Linger is on; `setsid nohup` agents normally survive a logout, but these were killed in the session collapse.
- **Cause (lead's error):** too many test-heavy agents at once: a full proof told to use every core, beside two attack agents each running suites, beside documents agents.
- **Rule from now:** at most two test-heavy agents at a time; each brief carries the MEMORY RULE (at most 4 test processes, `free -g` before each lane, keep 8 GB available, scratch only under `/tmp/NAME`, delete at the end). Text in `/tmp/mem_rule.txt` on VM101 and appended to BRIEF_s230a/s231a.

## VM101 access changed
The VM101 Chrome (deviceId 337d9ee9...) is no longer connected. The lead now works through the **SER8 browser** (deviceId ccf1b0b0-8904-4982-933f-39d71d37fa77, tab 1418969864, http://127.0.0.1:7681, tmux session `ser8`, hostname SER8 confirmed) with `ssh zeus` (192.168.3.177 = zeus-ubuntu-vm) open in that terminal. Page helpers: `window.__vm(cmd, ms)` (refuses unless hostname is zeus-ubuntu-vm; prints WRONGHOST otherwise; do not end cmd with `&`), `window.__put(path, text)` (host-checked), `window.__raw` (unguarded; runs wherever the terminal is: SER8 if the ssh has dropped). Calls over about 40 s time out in the tool.
If the ssh session drops: `window.__send('ssh zeus' + String.fromCharCode(13))`.

## Landed by Michael 20:04
`513224a` exchange: X-B109-LIMITS R1 (REVIEW RECEIVED). **Main is `513224a`, clean.**

## Read at 20:10
- **s224a (short attack on the B123 break-8 change): ready for Beta once three text points in the request are corrected.** `20261210-192909-s224a/docs/drafts/step1_b123_20261210/ATTACK6_s224a.md` (sha `e6605bcf...`). Break 8 closed for +14, -12, half-hour zones and a resume in another zone; build 101, attack5 66 pass; no false refusals in six sets of 30 runs; none of the 124 real studies holds a run record yet. Still possible, both needing a look-alike trial with the same window and counts: clock set back -> wrong settings WITHOUT a warning; missing or damaged offset -> wrong settings WITH a warning.
- **s226a (REV8 corrections): done.** `20261210-193912-s226a`: REV8 sha starts `cae58551`; change table 106 rows (29 new) `abb24afc`; reply `4b3c2ec5` (base `a1f7597`); all 11 must-fix and 14 should-fix done; 76 gates each with unit and mutant; mutants 1-120. The two owner ruling files the reply cites are git-ignored and exist only in the main tree.

## Launched 20:18 (subscription, Opus, own worktrees)
| Agent | Job | Weight |
|---|---|---|
| s229a | documents: final B123 tree + request (three corrections from attack 6, base current main) | light |
| s230a | B109 fresh-copy proof, second try (brief of s228a + memory rule) | heavy |
| s231a | attack on the B94 round 2 package, second try (brief of s227a + memory rule) | heavy |
| s233a | confirm pass on corrected REV8 + reply | light |
**Held:** relaunch of the R1+R3 attack (was s222a; use `BRIEF_s222a.md` + memory rule, name s232a) until s230a has ended.

## Next
- s229a -> lead stages `~/tfm_worktrees/b123-20261210` from its worktree -> B123 relay (standing go; main is clean).
- s230a passes -> landing command for the B109 package to Michael (his yes needed).
- s231a -> final B94 tree + R2 reply -> relay.
- s233a -> apply its edits if any, place files in main, scraper R3 (last round).
- One relay at a time; during a relay no main-tree writes; stop and restart the watcher.
- Master list owed: B109 (Beta R1, proof), B129 (full before-switch-on list), B123, B94, the OOM incident and memory rule on B130.
