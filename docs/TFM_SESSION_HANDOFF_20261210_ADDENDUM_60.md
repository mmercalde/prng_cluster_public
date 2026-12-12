# TFM session handoff 2026-12-10, addendum 60

Written 2026-12-11 at about 08:55 PST (`date` on VM101 read 08:53:50 two steps before). Follows addendum 59; where they differ, this governs. Main `336063b`, clean.

## Owner 08:53 (verbatim in the ruling file, with his 08:50 line)

"\"Not proven\" stops a default run. It does not only warn. A run that cannot show which draws it used does not count. Keep question 4 to Beta in the request as it is."

Follow-up he asked: when a rig dies mid-job, can localhost (or another machine whose copy is checked) re-score ALL of that rig's jobs for the run, not only the unfinished ones, so the run finishes proven? Small change or its own row? "Until it exists, the stop stands." And: "Agreed on holding the relay until the attack says ready."

## Lead's answer on the rig-death case (from reading the s255a package and the coordinator; nothing built or run)

- Today the coordinator re-runs only the jobs that FAILED, on localhost (`scripts_coordinator.py:966-968`, `:1300-1341`). Jobs the rig finished before it died keep their results, and the guard cannot re-read that rig's history copies afterwards, so the run is "not proven" (`copies_gone` or `no_answer`, package `run_step3_full_scoring.sh` after-jobs block, about `:864-1014`).
- What "re-score all" needs: (1) the run manifest records which job went to which node (today it holds only a count per node); (2) when a node's copies cannot be proven after the jobs, every result that node produced for this run is thrown away and not pulled; (3) all its jobs are scored again on localhost, whose copies are checked; (4) the after-jobs check runs again; (5) tests with a stand-in rig that dies at each point. It touches `scripts_coordinator.py` and the Step 3 script, both launch-path code (Beta before commit).
- **Not a small change: its own row, proposed B137.** It would also close row B135 (a dead rig's left-over result file is merged), because that rig's files are discarded.
- A smaller interim exists: the failure text already says a rig that does not answer at the start is left out, so a second Step 3 start runs without the dead rig. WATCHER starting Step 3 again once on exactly this failure would finish the run proven with no person, at the cost of scoring everything twice. It touches `agents/watcher_agent.py` (hand-landed) and must sit inside B109's retry limits. Not verified in code; put to Michael as the alternative.
- Row B137 goes in with the next master-list pass (after the relay; one unlanded thing at a time).

## Agents at 08:53 (from `ps`)

Running: s253a (B94), s254a (B123), s266a (console), s268a (one-dataset attack). s267a (REV9, 08:44 answers) ended; report not yet read.
