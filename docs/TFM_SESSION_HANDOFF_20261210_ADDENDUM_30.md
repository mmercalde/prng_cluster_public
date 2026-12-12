# TFM session handoff 2026-12-10, addendum 30 (LIVE; adds to addenda 7-29)

20:55 PST. Main `513224a`, clean. Still running: s230a (B109 fresh-copy proof), s231a (attack on B94 round 2). No new agent and no relay before the reboot (owner 20:11).

## Memory on VM101: measured, rule revised, swap added
- **Owner 20:34:** "I do not want us to handicap vm101 so that it takes forever to do these tasks."
- Measured 20:34: about 0.5 GB per test process (torch import); two agents at 4 processes each used 4.5 GB of 21 GB. The 20:15 rule (4 processes per agent) was too tight. The 20:03 crash came from three test-heavy agents each using all 22 cores (about 33 GB of demand).
- **Rule now** (`~/tfm_worktrees/_briefs/20261210/MEMORY_RULE.txt`, append it to every test-running brief): a total budget of about 24 test processes across all agents (about 12 GB), split by the lead in each brief; a proof running alone may use 16; default 10 if the lead states none; keep 6 GB available; scratch under `/tmp/NAME`, deleted at the end.
- **Owner 20:49:** "let's get that swap setup also". **Done 20:49:** 16 GB `/swapfile` (mode 600), active (`swapon --show`: 16G, used 0), line `/swapfile none swap sw 0 0` appended to `/etc/fstab` (line 15); previous fstab kept as `/etc/fstab.bak-20261210`. Swappiness left at 10. `sudo -n` works for michael on VM101 without a password. **After the reboot: check `swapon --show` and `free -g`.** With swap in place the budget can go up; re-measure before raising it.

## Reboot plan (unchanged from addendum 29)
When s230a and s231a have ended: read both; if the B109 proof passes give Michael the package landing command; after the landing is settled run the pre-reboot checks (no `api-agent _worker`, no `beta_relay.py`, no `owner_land.py`, main clean) and tell Michael "clear to reboot". He reboots. Then resume per addendum 29 "After the reboot" (watcher; relays B123, scraper R3, B94 round 2; relaunch the R1+R3 attack as s232a).

## Both rulings are in the ruling file verbatim (20:34, 20:49), with the lead's notes.
