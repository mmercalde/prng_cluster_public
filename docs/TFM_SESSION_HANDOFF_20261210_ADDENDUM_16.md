# TFM session handoff 2026-12-10, addendum 16 (LIVE; adds to addenda 7-15)

18:36 PST. Main `3f1d274`, clean.

## Owner 18:28 (verbatim in the ruling file, now 187 lines)
1. "Candidate pointer. The grade comes before the release, so grading reads the candidate. What I meant is: a pool sealed before the draw, graded against the draw before it is released."
2. "The scraper's timer only fetches and stages. The WATCHER loop runs the release. One process acts on a new draw."
"Your three lead settlements are fine. Make the one-line changes, then go for the scraper relay to Beta."

## Scraper relay: in preparation
- s215a (documents, launched 18:29) enters the two answers into REV7 and refreshes the R2 request; source is s213a's folder. Report will be `docs/drafts/scraper_6p2/READY_s215a.md` in its worktree, listing lines changed, final hashes and every path the request tells Beta to read.
- When s215a is done: lead reads the changes, copies the request into main `docs/exchange/to_beta/` under the protocol name, stops the lane watcher (`pkill -f tfm_lane_watch`), writes NOTHING else in the main tree (no board command, no ruling entry) until the relay ends, runs `scripts/beta_relay.py --request <file>` under nohup, tells Michael it is sent. Go already given (18:28). After the relay ends: restart the watcher (`setsid nohup ~/bin/tfm_lane_watch.sh > /dev/null 2>&1 < /dev/null &`), read the review, give Michael the `owner_land.py --exchange` command.
- A scheduled wake at 18:36 does this step.

## s211a done and read (fifth attack on B109, 15.9 min), board state `read`
Report: worktree `20261210-180821-s211a/docs/drafts/watcher_b109_20261210/ATTACK5_s211a.md`.
- Verdict: ready for Beta as a build that lands with the switch off; not ready to be switched on. Switch off equals main in 40 old + 51 new cases.
- Red tests sorted: 29 recorded-open (switch on), 0 that matter with the switch off, 11 out of date. The 3 red suites fail the same on clean main.
- New switch-on breaks: a run continued by hand settles a thin window silently; a halt for another reason settles a window if the same process runs twice; four smaller (one: a refused start archived as a completed request).
- Idle daemon: blocks every Step 1 start on that search with no time limit (49 of 49 refused in 20 s, clear text); a pass by hand does not lift it.
- Mutants: 10 of 15 caught; 3 of the 5 survivors show missing gates.
- Replacement tests: first fair; second is not a test of the same hazard (records a new cost, one extra halt).
- Cooldown: the record puts "N=3 and a cooldown of 3 graded draws" in the B129 approver switch; B109 has its own limit of 3; no record names or rules out a cooldown for B109 (ATTACK5 section 8). -> asked Michael 18:36 (lead recommends: cooldown in B129 only).
- Lead decision: fix round 5 before Beta, following the owner's 11:06 "so Beta reviews the code once". s216a launched 18:34 (`BRIEF_s216a.md`): the breaks, the idle-daemon block liftable by a person's hand run, missing gates, the second replacement test; no cooldown added. Then a sixth attack, then Beta.

## Running at 18:35
s209a (history builder + Step 3 guard), s212a (attack 5 B123), s214a (B94 winner-copy fix), s215a (REV7 edits), s216a (B109 fix round 5).
