# U-34 option (b), design note v5: owner questions, one batch (s341a, 2026-12-13)

## Prior record

1. **Searches run.** As listed in `DESIGN_NOTE_U34B_v5.md`, Prior record 0 and 1 (this folder): `/bin/grep -rl` over
   `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
   docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` at main `73e0f5d`, for the v5 terms (`NEVER_STARTED`,
   `start unresolved`, `evicted_readers`, `unpromoted`, `stripe_before_boundary`, `allow_nan`, `s341a|s338a|ATTACK_v4`,
   `ack deadline|boundary_ack_deadline`, `worker_quarantined`, `RC_REMOTE`). No hit records any of these questions.
2. **Documents that decide or record the subject.**
   - Owner 2026-12-11 07:28, decisions 1-4 (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:302-312`, git-ignored; quoted in
     v5 "About this version"). Decision 1: "The 180-second recovery budget restarts after each completed trial." Decision 3: "First build: a
     failed commit ends the study, and a worker that dies between trials is not replaced. Both name the cause."
   - Owner 2026-12-13 16:33 and 16:58 (quoted from brief s341a): attack, then the R3 request to the owner before Beta; owner questions in
     one batch.
   - D6.1 checkpoint contract: `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79`; code STEP1:762-768; Beta: keep it "unless Michael changes it"
     (`docs/exchange/from_beta/X-STEP1-RESUME_R1_BETA_REVIEW.md:89`).
   - Beta's authority: `CLAUDE.md` opening paragraph (independent reviewer; reviews not binding; Michael is the final authority).
   - The attack that raised A, B and C: `ATTACK_v4_s338a.md` section 6 (this folder).
3. **Labels.** Question 1 is ALREADY RECORDED (v4 section 10, `DESIGN_NOTE_U34B_v4.md:882-888`). A, B and C are NEW (s338a section 6).
   None of the recommended answers CHANGES A RULING; each asks the owner to confirm a reading of his own words.
4. **Not searched.** The rigs and hosts, ser8 archives, the private repository, project files outside the repository; the git-ignored
   ruling files were not re-read in this worktree (they are not in it).

## The questions

Each has the lead's recommended answer and a one-line reason. Until Michael answers, v5 follows the recommendation, which is what v5
already says.

### 1. Undurable checkpoint: stop the study, not fail the trial?

In allocation mode, if Step 1's forced flush leaves records pending (a failed or unvalidated checkpoint write), v5 does **not** fail the
trial and drops no candidate (the D6.1 contract holds), but it does not start trial 2: the allocation closes with the cause named
(v5 section 5 Q9 item 2; gate A15). The default route is unchanged and stays non-fatal.

- **Recommended answer:** yes, stop the study. Keep the flag-selectable alternative (trial 2 starts with the tail in memory and the gap
  recorded) as a later option, off by default.
- **Reason:** the D6.1 contract protects the trial and its candidates, which v5 keeps; starting another trial on top of an undurable
  checkpoint would widen the loss a crash could cause, for no gain in the first build.

### 2. (A) Does option A cover every study-ending cause, each named?

Decision 3 names two causes: a failed commit and a worker that dies between trials. v5 ends the study, with the cause named in the close
report (v5 4.5), on these as well:

| # | Cause | Where in v5 |
|---|---|---|
| 1 | The commit delivery failed, or the commit clean-up is not `done` (a committed trial whose follow-up failed) | 3.6, 4.5 |
| 2 | The per-run provenance file was not written or read back (`provenance_write_failed`; includes no staging folder) | 3.6, 4.5 |
| 3 | The boundary tuple could not be reserved (`boundary_reserve_failed`) | 3.5, 3.6 |
| 4 | Step 1 refused the trial's provenance evidence (hash, parse, run id or content mismatch) | Q13 |
| 5 | A between-trial check failed: the checkpoint is not durable (question 1); a staging reservation is still held; a reader thread, executor or orphan fetch of the old coordinator is still alive; the listening socket changed | Q9 items 2-5, 7 |
| 6 | A worker is not alive at the next trial, for any reason: it died; it was quarantined at registration; it was still unconfirmed when the trial ended; it refused a stripe sent before its boundary | Q9 item 6, 3.3, 3.6, 3.1 |
| 7 | A worker did not confirm the boundary within its ack deadline, or confirmed it wrongly (`boundary_unconfirmed`), including a worker that missed a whole trial | 3.5 |
| 8 | A cancel | 4.1 |
| 9 | `open()` failed partway | 4.4 |

- **Recommended answer:** yes, option A covers all of them for the first build, each with its named cause.
- **Reason:** each is a state in which the next trial's evidence or workers can no longer be shown clean; failing closed with the cause
  named is decision 3's own rule, and recovery from any of them (option B) is a later build.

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

No other question is needed: every other attack item (B1, B2, G1-G7, N1-N9) is answered in v5 without an owner decision
(`CHANGES_v4_to_v5.md`).
