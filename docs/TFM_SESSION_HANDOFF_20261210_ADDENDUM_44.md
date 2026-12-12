# TFM session handoff 2026-12-10, addendum 44

Written 05:00 PST, 11 Dec 2026. Michael is asleep. Follows addendum 43; where they differ, this governs. Morning list: addendum 42, as changed by 43 and below.

## One agent finished (report read in full by the lead)

**s249a, one-dataset fix round 2.** Worktree `20261211-035822-s249a/docs/drafts/one_dataset_b2_20261210/` (`READY_s249a.md`, `package_s249a.diff`, `SHA256SUMS_s249a`, `optional_default_fail_s249a.diff`).
- B3: only rigs that were sent jobs are read after the jobs, 3 tries 5 s apart; a rig that got no job cannot fail the run. B4: "no answer" has its own text and record value; a pinned run still fails if a rig that ran jobs stays silent. B2: default-mode record says rig copies were not read again, `matched` is null. B6/B7: pinned run with no manifest or unwritable record ends exit 3. B8: both lost checks back.
- Tests in a fresh clone: package suites 60 and 79 passed; default mode against main 46 cases, 43 equal, 3 stop on both sides; the existing suites that run the script green. s247a's pinned file: 7 red (3 are B1/B5 left as briefed, 3 expect old wording or exit code, 1 is the dying-rig case below).
- **Optional diff, not applied:** default-mode mismatch fails. One script line, but it brings the whole pinned rule to normal runs: a silent rig or an unwritable record would then fail them too.
- Lead answer to the agent's question 2: a rig that dies during its jobs still fails a pinned run even when localhost redid the jobs (its bytes are unproven). Its claim that a leftover result file on that rig could overwrite localhost's copy is unverified; the attack checks it on the package and on main.
- Rule slips reported by the agent: about 9 test processes in two early batches (limit 6); some edits by script, not the Edit tool; one refused command (a commit in a scratch clone; it did not run).
- Real rigs not tested.

## Running

| Agent | Since | Job |
|---|---|---|
| s248a | 04:05 | B123 fix round 3 (no report yet) |
| s250a | 04:58 | Last attack on the one-dataset build (s249a) before it is offered to Beta: the sent-jobs list, the retry answers, the dying-rig overwrite, readers of `matched: null`, what the optional diff would newly fail |

## Added for Michael

- One-dataset, default-mode question now has its cost stated: yes means a silent rig or an unwritable record also fails normal runs. Lead still recommends yes (hash ruling H3), after the attack returns.

## Overnight rule

Land nothing, send no relay. B94 build not started. Next check about 05:45.
