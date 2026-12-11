# READY s225a: B109 package and Beta request, final (2026-12-10, base a1f7597)

## Prior record

The searches, governing documents, labels and what was not searched are at the top of the request and of `PACKAGE_B109_FINAL.md`. They are not repeated here.

## State

**The request is final and can be staged and sent.** Nothing was run, committed, pushed or launched, and no code was changed beyond applying the package. Nothing here measures hit rate.

| File | sha256 |
|---|---|
| **Request:** `docs/exchange/to_beta/X-B109-LIMITS_R1_ALPHA_REVIEW_REQUEST_watcher_loopback_limits.md` | `cc3bdd7273c6aea587692af552f1539ffd1fde2a693ce71045df162917e90a22` |
| `docs/drafts/watcher_b109_20261210/PACKAGE_B109_FINAL.md` | `290891fb82a773a07db066bdae6499fe3109376c39ae212f3103df8c8e422e1f` |
| `agents/watcher_agent.py` | `ae56091b46639a60d59ed7ae10d93280202f30cdb1bf04d09ebce08124d01eb6` |
| `utils/step1_search_ledger.py` | `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7` |
| `watcher_policies.json` | `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72` |
| `tests/test_watcher_b109_loopback.py` | `d9cf81af1ac2a6c60c7862ca97f4e8b646b66992cdf9a28460f46c45cf33360e` |
| Owner ruling file as read (234 lines, main tree) | `7ba50baf10cac0f820ea192e116449668966d6549a4e8499c22c15e0866f82cc` |

The other package hashes are in `PACKAGE_B109_FINAL.md` section 6.

## Before sending

1. Stage this worktree's whole change at `/home/michael/tfm_worktrees/b109-20261210`, on base `a1f7597`. The folder did not exist when I looked. The request is written as if it does.
2. If main moves before staging, the base commit and the to-do line numbers in the request need another look.

## Checks

- The code package applied cleanly on `a1f7597`. `git diff agents/watcher_agent.py` equals `watcher_agent_s216a.diff` byte for byte.
- All files of s216a (33), s220a (37) and s221a (36) were byte-equal to their work folders after copying. After that I edited only the request.
- Every hash in `READY_s216a.md` (26) and `ATTACK6_s220a.md` (17) matches, logs included.
- Every hash in the request (13) and in `PACKAGE_B109_FINAL.md` (40) was recomputed here and matches.
- Every repository path the request names exists in this worktree. The owner ruling files it names are git-ignored and exist in the main tree.
- No `[LEAD` is left in the request.

## For the lead to know

1. **The owner said 3 "inside a run". The build counts per chain of searches, also across restarts.** That is stricter. No owner line names the chain rule. The request says so, labels it NEW and asks about it in Q4.
2. **The exit code:** the brief says it is in neither switch-off comparison. That is true for the 40 and the 51. The sixth attack's own cases do compare the exit that `main()` raises inside the test process, but nobody compared the real command's exit status. The request says this, and Q9 asks.
3. **The replaced tests:** attack 5 judged only the round 4 replacement. The round 5 one came later, so only attack 6 judged it: accept it, but it does not prove the protection. The request says this.
4. **The open list has one addition:** gates for the six surviving mutants that the sixth attack marks as ones that matter.
5. **No evidence folder was copied.** s220a's evidence is in its git-ignored `logs/s220a/`, so it is not among its untracked files. `PACKAGE_B109_FINAL.md` section 6 gives the path, and the hashes are in `ATTACK6_s220a.md`.
6. `PACKAGE_s221a.md` and `READY_s221a.md` are kept as history. The request hash in `READY_s221a.md` is out of date.
7. The ruling file stamps the owner's answer 19:33 and the lead's questions 19:40. The request cites 19:33, as the brief does.

## `git status --porcelain -uall`

```
 M agents/watcher_agent.py
 M utils/step1_search_ledger.py
 M watcher_policies.json
?? docs/drafts/watcher_b109_20261210/ATTACK2_s187c.md
?? docs/drafts/watcher_b109_20261210/ATTACK3_s192a.md
?? docs/drafts/watcher_b109_20261210/ATTACK4_s197a.md
?? docs/drafts/watcher_b109_20261210/ATTACK5_s211a.md
?? docs/drafts/watcher_b109_20261210/ATTACK6_s220a.md
?? docs/drafts/watcher_b109_20261210/ATTACK_s182a.md
?? docs/drafts/watcher_b109_20261210/COMPANION_open_reasons.diff
?? docs/drafts/watcher_b109_20261210/PACKAGE_B109_FINAL.md
?? docs/drafts/watcher_b109_20261210/PACKAGE_s221a.md
?? docs/drafts/watcher_b109_20261210/READY_s180c.md
?? docs/drafts/watcher_b109_20261210/READY_s184b.md
?? docs/drafts/watcher_b109_20261210/READY_s189a.md
?? docs/drafts/watcher_b109_20261210/READY_s193a.md
?? docs/drafts/watcher_b109_20261210/READY_s201a.md
?? docs/drafts/watcher_b109_20261210/READY_s204a.md
?? docs/drafts/watcher_b109_20261210/READY_s216a.md
?? docs/drafts/watcher_b109_20261210/READY_s221a.md
?? docs/drafts/watcher_b109_20261210/READY_s225a.md
?? docs/drafts/watcher_b109_20261210/attack2_s187c.py
?? docs/drafts/watcher_b109_20261210/attack3_replacement_s216a.py
?? docs/drafts/watcher_b109_20261210/attack3_s192a.py
?? docs/drafts/watcher_b109_20261210/attack4_replacements_s204a.py
?? docs/drafts/watcher_b109_20261210/attack4_s197a.py
?? docs/drafts/watcher_b109_20261210/attack5_s211a.py
?? docs/drafts/watcher_b109_20261210/attack6_aux_s220a.py
?? docs/drafts/watcher_b109_20261210/attack6_s220a.py
?? docs/drafts/watcher_b109_20261210/attack_s182a.py
?? docs/drafts/watcher_b109_20261210/mutcheck2_s187c.py
?? docs/drafts/watcher_b109_20261210/mutcheck3_s192a.py
?? docs/drafts/watcher_b109_20261210/mutcheck4_s197a.py
?? docs/drafts/watcher_b109_20261210/mutcheck5_s211a.py
?? docs/drafts/watcher_b109_20261210/mutcheck6_s220a.py
?? docs/drafts/watcher_b109_20261210/watcher_agent_s184b.diff
?? docs/drafts/watcher_b109_20261210/watcher_agent_s189a.diff
?? docs/drafts/watcher_b109_20261210/watcher_agent_s193a.diff
?? docs/drafts/watcher_b109_20261210/watcher_agent_s204a.diff
?? docs/drafts/watcher_b109_20261210/watcher_agent_s216a.diff
?? docs/exchange/to_beta/X-B109-LIMITS_R1_ALPHA_REVIEW_REQUEST_watcher_loopback_limits.md
?? tests/test_watcher_b109_loopback.py
```
