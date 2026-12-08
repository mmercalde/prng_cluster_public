# LEAD-RECOMMENDS list, 2026-12-07 evening (task todoH)

Source: `docs/TODO_CONSOLIDATED.md` section 1, "Lead recommends", after the todoH update on main `d6b2e54`
(27 lines; 27 rows counted LEAD-RECOMMENDS in the section 1 table, where A5, B6, B22 and B94 count once each and the two §3(e) lines are separate rows).
Each row stays open until the owner answers; the why for each is in `docs/drafts/todo_recount_20261207/OWNER_QUESTIONS_TRIAGE.md`.
Rows that moved here tonight: A5, B6, B22, B94 (their owner questions were answered 19:33-19:44; the lead-recommends parts below remain).

Row | question | recommended answer
---|---|---
A4 | What to do with the Step 2 diagnostic harness? | Land as tracked diagnostic, seeds 0-2, no Beta round; Q1, Q5 overtaken by Step 2 runs under WATCHER.
A5 (part) | Q3 Optuna keying test; Q4 review route for the port? | Q3: one real Optuna keying test when ported. Q4: its own Beta request with the port.
A9 | Keep or retire the S173 first-fault hooks and S171 throttle? | Retire with a record; the branch stays on the private remote.
A10 | Land the per-phase capture now? | Keep it parked until a Stage 4 comparison needs the 10 fields.
A12 | Land loop overview v1.1? | Yes, with the appendix re-pinned to current main.
A17 | Send the LL-7/LL-8 closing note? | Yes, send it.
A24 | Build a separate dashboard Phase B? | No; fold the miner view into the Observation Console.
B1 | Step 2 launcher code push to hard-coded IPs and `--legacy-scoring`? | Delete the code push; fix or remove `--legacy-scoring` as one small item.
B2 | Should Step 2 accept a 0-row generation or all-rejected study? | No; Step 2 refuses both.
B4 | Keep inactive `max_offset` in Step 2's search while `best_offset` is 0? | Take it out; re-add when an offset is used.
B5 | Should the Step 2 config digest enter Step 5's `fingerprint_hash`? | Yes.
B6 (part) | `--dropout` override: record or refuse? | Record it, as R-22 R2 does.
B22 (part) | Chapter 14 Q2, Q5-Q7, dead-unit default, `training_health_log`? | Q2 move not delete; Q5, Q6 moot (retries 0); Q7 no TensorBoard; `always_negative_preact`; log on.
B33 | Real-time grader cutoff now? | No; it stays default off.
B47 | How to list the PSU and the card-run rule? | List the PSU as an owner HAND row; the card-run rule while VM100 is in use stays.
B50 | Keep the phone key? | Keep it; `authorized_keys.bak_20261202` reverses it.
B75 | Change 16 blocks / 1e-12? | Keep 16 blocks and 1e-12; G19 reads the same setting.
B87 | s109h WATCHER --no-llm questions Q1-Q4? | Q1 accept; Q2 keep Advisor skip under --no-llm; Q3 skip `stop()`; Q4 reword `info` description.
B93 | Item 7 Lane 1 questions Q1-Q4 (free keys, short calibration, uncommitted config, prefix)? | Q1 keep `[]`; Q2 refuse; Q3 refuse; Q4 add the dataset prefix.
B94 (part) | Q2 failed-family model files; Q3 line without `r2`; Q5 failure cause? | Q2 clear model files too; Q3 refuse a line without `r2`; Q5 record each family's cause.
B95 | What does WATCHER do when preflight raises? | Fail closed: halt and report.
B96 | Q2 ssh ConnectTimeout; Q3 who fixes the manifest? | Q2 add `ConnectTimeout` to both; Q3 an agent drafts the fix, the owner hand-lands it.
B99 | Meaning of a negative retry value; old run trees? | Below 0 means retries off; old run trees left as they are.
B115 | Observation Console O0 owner questions Q1-Q4? | Q1 recorder output only, no new GPU reads; Q2 host `/training`; Q3 durable record; Q4 aggregate only.
C15 | Land check C7 rule and disposition records? | Land C7 with s100r2 widened rule; audit reports count; /mnt/scratch scan at each landing.
§3(e) web dashboard auto-start | Build web dashboard auto-start? | Fold into the Observation Console on ser8.
§3(e) `run_status.json` push | Build the `run_status.json` push? | Fold into the Observation Console as a read source.
