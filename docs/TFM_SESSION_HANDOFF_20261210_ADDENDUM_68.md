# TFM session handoff 2026-12-10, addendum 68

Written 2026-12-11 at 09:22 PST (`date` on VM101 read 09:22:00 one step before). Follows addendum 67; where they differ, this governs. Main `336063b`, clean.

## Owner 09:21 (verbatim in the ruling file)

- "Correct, B137 was sized; my line was out of date. Your reading is right: no interim, B137 goes ahead alone after the one-dataset package lands."
- "REV9: wait for the agent's report on both notes before anything changes on main." (The two notes: staged file names printed by landed code; who enforces the image and Drive timing. Agent s274a.)
- "Paste the five B137 design questions again when the attacks report, and I will answer them then."

## The five B137 questions to paste again (from SIZE_B137_s269a.md, with the agent's recommendations)

1. A rig on which other draws were seen: stop, or discard and re-score it too? Rec: stop (07:10 ruling; other draws mean a second run is writing there, not a dead rig).
2. Should B137 also cover `--step2-apply on`, when a dead rig's files never arrived? Rec: yes (same re-score call; without it a dead rig still halts those runs).
3. Re-score on localhost only, whatever number of rigs died? Rec: yes (the machine already checked twice; about 15 s a job; the 120-minute limit is near 480 jobs).
4. "The after-jobs check runs again": enough to read localhost and the two history files again, not the rigs already accepted? Rec: yes (those rigs were read after their last job; asking again would let a later death undo good results).
5. A Telegram text when a run finishes without a rig? Rec: yes, with the next WATCHER change (B137 writes the WARNING and the record; the text needs the hand-landed file).

## Running at 09:22 (from `ps`)

s268a (one-dataset attack), s271a (console attack), s272a (B94 attack), s273a (B123 attack), s274a (REV9). Next check by schedule at about 09:26.
