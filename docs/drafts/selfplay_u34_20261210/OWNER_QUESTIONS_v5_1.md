# U-34 option (b), design note v5.1: owner questions, one batch (s344a, 2026-12-13)

Supersedes `OWNER_QUESTIONS_v5.md` (sha256 `03f4afe94a13617f827256e94848faa9edd6816c48e563609462ed802fe44c80`). Questions 1, 3 and 4 are
v5's, as written. Question 2 is split per re-attack R7 (`REATTACK_v5_s342a.md` section 4, R7).

## The batch

| # | Question | Recommended answer |
|---|---|---|
| 1 | Undurable checkpoint in allocation mode: stop the study, not fail the trial? | Yes, stop the study. The alternative (trial 2 starts with the tail in memory, gap recorded) stays a later flag, off by default |
| 2a | Option A covers every study-ending cause in the table below except row 6, each named? | Yes |
| 2b | A worker **died between trials**: end the study, cause named? | Yes (decision 3 as written; no alternative offered) |
| 2c | A worker **quarantined at registration**: end the study, cause named? | Yes for the first build. Alternative as a flag, off by default: retire the worker and continue with the confirmed cohort |
| 2d | A connection **unconfirmed at trial end**: end the study, cause named? | Yes for the first build. Alternative as a flag, off by default: send `trial_complete`, leave the check to the next admission |
| 3 | "Completed" in decision 1 = the coordinator's read-back of commit, delivery, clean-up and per-run provenance, before Step 1's ingest? | Yes |
| 4 | The CPU build starts on Michael's go after the R3 request, with Beta's R3 review informing it, not gating it? | Yes |

Until Michael answers, v5.1 follows the recommendations, which are what the design already says.

## Prior record

1. **Searches run.** s341a's searches, as listed in `DESIGN_NOTE_U34B_v5.md` / `_v5_1.md` Prior record 0 and in `OWNER_QUESTIONS_v5.md`.
   s344a, main `73e0f5d`, 2026-12-13: `/bin/grep -rl` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
   docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` for
   `unconfirmed at trial end`, `worker_quarantined`, `boundary_ack_timeout`, `provenance_write_failed`, `confirmed cohort`,
   `retire the quarantined`, `REATTACK\|s342a\|s344a`, `decoy`: no hits.
2. **Documents that decide or record the subject.** Owner 2026-12-11 07:28 decision 3: "First build: a failed commit ends the study, and a
   worker that dies between trials is not replaced. Both name the cause." (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:302-312`,
   git-ignored; quoted from v5, not re-read here). Owner 2026-12-13 16:33 and 16:58 (quoted from brief s344a). The D6.1 contract and Beta's
   resume review, as in `OWNER_QUESTIONS_v5.md` item 2. The re-attack that asked for the split: `REATTACK_v5_s342a.md` R7.
3. **Labels.** Questions 1, 3, 4: ALREADY RECORDED (`OWNER_QUESTIONS_v5.md`). 2b: ALREADY RECORDED (decision 3). 2c, 2d: NEW (R7). None of
   the recommended answers CHANGES A RULING; 2c's and 2d's alternatives would be new flags, off by default, and ask whether decision 3's
   "not replaced" also means "not continued without".
4. **Not searched.** The rigs and hosts, ser8 archives, the private repository, project files outside the repository; the git-ignored ruling
   files (not in this worktree).

## The questions in detail

### 1. Undurable checkpoint: stop the study, not fail the trial?

In allocation mode, if Step 1's forced flush leaves records pending (a failed or unvalidated checkpoint write), v5 does **not** fail the
trial and drops no candidate (the D6.1 contract holds), but it does not start trial 2: the allocation closes with the cause named
(v5 section 5 Q9 item 2; gate A15). The default route is unchanged and stays non-fatal.

- **Recommended answer:** yes, stop the study. Keep the flag-selectable alternative (trial 2 starts with the tail in memory and the gap
  recorded) as a later option, off by default.
- **Reason:** the D6.1 contract protects the trial and its candidates, which v5 keeps; starting another trial on top of an undurable
  checkpoint would widen the loss a crash could cause, for no gain in the first build.

### 2. (A) Does option A cover every study-ending cause, each named? [v5.1: split per R7]

Decision 3 names two causes: a failed commit and a worker that dies between trials. v5 ends the study, with the cause named in the close
report (v5 4.5), on these as well. v5's row 6 is now three rows, 6a-6c, and 6d keeps the stripe refusal:

| # | Cause | Where in v5.1 |
|---|---|---|
| 1 | The commit delivery failed, or the commit clean-up is not `done` (a committed trial whose follow-up failed) | 3.6, 4.5 |
| 2 | The per-run provenance file was not written or read back (`provenance_write_failed`; includes no staging folder; **[v5.1 R1]** includes a non-finite or unencodable value) | 3.6, 4.5 |
| 3 | The boundary tuple could not be reserved (`boundary_reserve_failed`) | 3.5, 3.6 |
| 4 | Step 1 refused the trial's provenance evidence (hash, parse, run id or content mismatch) | Q13 |
| 5 | A between-trial check failed: the checkpoint is not durable (question 1); a staging reservation is still held; a reader thread, executor or orphan fetch of the old coordinator is still alive; the listening socket changed | Q9 items 2-5, 7 |
| 6a | A worker **died between trials** | Q9 item 6 |
| 6b | A worker the allocation started was **quarantined at registration** (execution set or capability check) | 3.3, 3.6, 4.5 |
| 6c | A connection was **still unconfirmed when the trial ended** (its `trial_boundary` sent, no ack yet) | 3.5, 3.6, 4.5 |
| 6d | A worker refused a stripe sent before its boundary (`stripe_before_boundary`) | 3.1 |
| 7 | A worker did not confirm the boundary within its ack deadline, or confirmed it wrongly (`boundary_unconfirmed`), including a worker that missed a whole trial | 3.5 |
| 8 | A cancel | 4.1 |
| 9 | `open()` failed partway | 4.4 |

**2a. Rows 1-5, 6d, 7-9.**
- **Recommended answer:** yes, option A covers all of them for the first build, each with its named cause.
- **Reason:** each is a state in which the next trial's evidence or workers can no longer be shown clean; failing closed with the cause
  named is decision 3's own rule, and recovery from any of them (option B) is a later build.

**2b. Row 6a, a worker died between trials.**
- **Default (v5):** the study ends at the next `begin_trial()`; the close report names the worker (id, incarnation, host, pid), its exit
  code or signal, its own last stop cause if its log has one, and the log's sha256 (v5.1 4.5).
- **Alternative:** none offered. Decision 3 says in so many words that such a worker is not replaced.
- **Recommended answer:** yes, as decision 3 says.
- **Reason:** this is the owner's own rule, word for word; v5 only records the cause.

**2c. Row 6b, a worker quarantined at registration.**
- **Default (v5):** the quarantined connection gets no `trial_boundary` and no stripe; trial 1 goes ahead under today's admission rule
  without it; at trial end it gets `shutdown`, not `trial_complete`; the study ends at the next `begin_trial()` with
  `worker_quarantined: <reason>` (v5.1 3.3, 3.6, 4.5; gate A24).
- **Alternative, flag-selectable, off by default:** retire the quarantined worker (reap it, record the reason and its sha256-tracked log in
  the allocation record) and continue the study with the confirmed cohort. The retired slot is not refilled (decision 3).
- **Recommended answer:** yes, end the study, for the first build; keep the alternative as a flag, off.
- **Reason:** a quarantine is a configuration fact that repeats in every study, so ending the study makes a misconfigured card loud at
  trial 1 rather than quietly shrinking every study's cohort. The cost is study length, not hit rate. The flag becomes worth turning on
  if the run records show quarantines per study are common (measurement: count execution-set and capability quarantines per study in the
  existing miner run records; R7).

**2d. Row 6c, a connection unconfirmed at trial end.**
- **Default (v5):** a connection whose `trial_boundary` was sent but whose ack had not arrived when the trial ended (for example a Defect A
  reconnect in the trial's last `boundary_ack_timeout` seconds) gets `shutdown` with `unconfirmed at trial end`, and the study ends at the
  next `begin_trial()` (v5.1 3.5, 3.6).
- **Alternative, flag-selectable, off by default:** send that connection `trial_complete` and leave the boundary check to the next
  admission (3.5), which repeats it anyway; the worker reads frames in order, so it handles `trial_boundary` before the `trial_complete`.
- **Recommended answer:** yes, end the study, for the first build; keep the alternative as a flag, off.
- **Reason:** the default is the conservative one and never has a worker carry an unconfirmed boundary into the next trial; by reading
  the alternative is also safe, so it is a good first candidate for a flag once the serve-loop records show how often a reconnect lands
  in the last seconds of a trial (R7's measurement).

### 3. (B) What "completed" means in decision 1

v5 restarts a worker's 180 s recovery budget once per boundary, when the boundary tuple is minted: after the coordinator has read back
the commit, its delivery, its clean-up and the per-run provenance file as done. That is **before** Step 1 ingests the trial and writes its
checkpoint (v5 3.5). So a worker's budget can restart for a trial whose evidence Step 1 then refuses; in that case the allocation closes
and reaps the worker, so the restarted budget is never used in another trial. Beta R2 Q1 proposed this order.

- **Recommended answer:** yes, "completed" = the coordinator's read-back of commit, delivery, clean-up and per-run provenance.
- **Reason:** the worker must learn the boundary on the trial's end frame, which goes out before Step 1 can ingest; any later refusal
  closes the allocation, so the early restart can never carry a worker into a further trial.

### 4. (C) When the CPU build starts

v4 said the CPU build (v5 8.2 step 2) starts "once Q1, Q3 and Q5 are settled (Beta R2 Q6)". Beta's reviews are not binding.

- **Recommended answer:** the CPU build starts on Michael's go after this R3 request. Beta's R3 review of v5 informs that go and the build;
  it does not gate it. Beta's before-commit review (8.2 step 4) and the GPU and rig gates (steps 6, 7, 9a, 9) stay as they are.
- **Reason:** the owner is the final authority (`CLAUDE.md`), and his 16:33 and 16:58 rulings put the R3 request to him before Beta.

No other question is needed: every other attack item (s338a's B1, B2, G1-G7, N1-N9; s342a's R1-R6) is answered in v5 or v5.1 without an
owner decision (`CHANGES_v4_to_v5.md`, `CHANGES_v5_to_v5_1.md`).
