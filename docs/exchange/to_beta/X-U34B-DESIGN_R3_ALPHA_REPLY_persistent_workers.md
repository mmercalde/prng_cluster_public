# X-U34B-DESIGN R3 - Alpha reply: RANGE-MINER workers that stay up across trials (U-34 option (b))


## Prior record

**Searches run** (s344a, main `73e0f5d`, 2026-12-13; `/bin/grep -rl`, so `.json` is not skipped; every hit read in context) over
`docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`:
- `X-U34B`: your R1 and R2 reviews, our R1 request and R2 reply, `docs/exchange/LEDGER.md:148, 150`. `U-34`: the same, plus the master list
  (`docs/TODO_CONSOLIDATED.md:262` B37, `:266` B41, `:330` B104), the selfplay engine and opdesign exchanges, X-STEP1-RESUME R1 and X-RUN07
  R1 (context only; none decides anything raised here).
- The terms v5 and v5.1 add: `unconfirmed at trial end`, `worker_quarantined`, `boundary_ack_timeout`, `provenance_write_failed`,
  `confirmed cohort`, `retire the quarantined`, `REATTACK\|s342a\|s344a`, `decoy`: no hits. s341a's searches for v5's terms (`NEVER_STARTED`,
  `start unresolved`, `evicted_readers`, `unpromoted`, `stripe_before_boundary`, `allow_nan`, `ack deadline`, `RC_REMOTE` and others) are
  in `DESIGN_NOTE_U34B_v5_1.md` Prior record 0: no hit records any of them as a decision.

**Documents that decide or record the subject**

| Document | What it settles |
|---|---|
| `docs/exchange/from_beta/X-U34B-DESIGN_R2_BETA_REVIEW.md` (sha256 `fe6f5b4ea68b6aa98930c9e060191d5357679662f65e3e2872bbbc072f7fcfb7`) | Your R2 positions, answered below |
| `docs/exchange/from_beta/X-U34B-DESIGN_R1_BETA_REVIEW.md` (sha256 `2d50b3cd8585c9d70c302ab6cee417439a66d7f610d9a3e0611872c2923dd708`) | Your R1 positions (answered in R2) |
| `docs/exchange/to_beta/X-U34B-DESIGN_R2_ALPHA_REPLY_persistent_workers.md` (sha256 `7d354bb240d76db734cb80463264c95f456c4c74f92d1f3bc8f0b6832f230f2b`) | Our R2 reply; this reply has its form |
| `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:302-312` (git-ignored; quoted in v5.1 "About this version") | The owner's four decisions, 2026-12-11 07:28 |
| Owner 2026-12-13 16:33 and 16:58 (quoted from the lead's briefs; the ruling file is git-ignored) | v4 answering what holds; an attack agent that did not write it; the R3 request to the owner before Beta; owner questions in one batch. Owner 2026-12-13 16:15: every request or notice to Beta opens with `## Prior record` |
| `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79`; `docs/exchange/from_beta/X-STEP1-RESUME_R1_BETA_REVIEW.md:83-89`; `docs/TODO_CONSOLIDATED.md:154, 333` | The D6.1 checkpoint contract (your R2 Finding 1) |
| `docs/CLAUDE_CODE_REPORT_DEFECT_A_TRANSPORT_RECOVERY.md:156-179, 322-325` | Cumulative budget; A6 shutdown and signal arms (your R2 Finding 1, anchors as found by s333a) |
| `docs/exchange/from_beta/X-CACHE-POLICY-D6_R1_BETA_REVIEW.md:83-96`; `scripts/gate12_cache_join_gate.py:19-33`; `gate12_launch.sh:406-428` | The launch checks and Gate 12 join the rig starter carries forward |
| `docs/LEADS.md` L-7 (OPEN) | The reason for decision 2 |
| `docs/TODO_CONSOLIDATED.md:262` B37 (option (b)), `:330` B104 (parked, not reopened), B134 | Master-list rows |

**Labels**

| Item | Label |
|---|---|
| v4's answers to your R2 Q1, Q3, Q5 (LIVE), Q2, Q7 (SUGGESTION), Q6, Finding 1 | ALREADY RECORDED as your R2 points. The design answers are NEW |
| Attack s338a on v4 (2 BREAK, 7 GAP, 9 NIT) and v5's answers | NEW (`ATTACK_v4_s338a.md`; `CHANGES_v4_to_v5.md`) |
| Re-attack s342a on v5 (1 GAP, 6 NIT) and v5.1's answers | NEW (`REATTACK_v5_s342a.md`; `CHANGES_v5_to_v5_1.md`) |
| When the CPU build starts (owner question 4) | Put to the owner. Your R2 Q6 said "once the design issues above are resolved"; v5.1 recommends Michael's go after this request, with your R3 review informing it. If he agrees, that departs from your Q6 wording; your review is not binding (`CLAUDE.md`) |
| Owner questions 1, 2 (split 2a-2d), 3 | Put to the owner; recommended answers keep every owner decision as written. None CHANGES A RULING |
| Restart of the recovery budget after a completed trial | DECIDED by the owner (decision 1; your R2 label: CHANGES A RULING, decided by Michael). Not reopened; what "completed" means is owner question 3 |

**Not searched:** the rigs and hosts, ser8 archives, the private repository, host run logs, live ledgers, project files outside the
repository (the git-ignored ruling files are quoted, not re-read), Optuna and CuPy internals, `docs/TFM_PROJECT_FACTS_SKILL.md`.

## The request

- Date 2026-12-13. From Team Alpha to Team Beta. Thread `X-U34B-DESIGN`, round 3.
- **Review class: DESIGN review, before any code.** The code comes back to you before commit (coordinator, worker and launch path; v5.1 8.2
  step 4).
- **Base commit:** main `73e0f5d` (`73e0f5dd79285b5db66958229dd0ed33fd972e5a`). `git diff --stat e8a4953 73e0f5d` over `miner/`,
  `window_optimizer_integration_final.py`, `window_optimizer_bayesian.py`, `sieve_gpu_worker.py`, `scripts/launch_fleet_manual.sh`,
  `scripts/gate12_parity_gate.py`, `scripts/gate12_cache_join_gate.py`, `gate12_launch.sh` and
  `tests/test_s172_defect_a_transport_recovery.py` is empty (s344a), so your R2 anchors still hold.
- **Who wrote it:** v5.1 and this reply by s344a (Claude); v5 by s341a; v4 by s336a; v3 by s322a; v2 by s257a; v1 by s195a. The live checks of
  your R2 objections by s333a. The attacks by s338a (on v4) and s342a (on v5), neither of which wrote the version it attacked.
- **Process since R2** (owner 2026-12-13 16:33, 16:58): s333a checked your three LIVE objections against the code (all HOLD); v4 answered
  your R2; s338a attacked v4; v5 answered the attack; s342a re-attacked v5; v5.1 answers the re-attack; this request went to Michael with
  the owner questions before it came to you.
- **Files under review** (read only for you), all in `docs/drafts/selfplay_u34_20261210/`:

| File | sha256 | Since R2 |
|---|---|---|
| `DESIGN_NOTE_U34B_v5_1.md`, **the design** | `5e1bbffbae223c9ea147cda64194c85311a2af80e503ea901f36302b5fb5206b` | new |
| `CHANGES_v3_to_v4.md`, one row per R2 point of yours | `5acfc553cd3392efcdd4e1307f02e54180733dd9b16bac69f53d4f2d7364a1ec` | new |
| `CHANGES_v4_to_v5.md`, one row per s338a item | `aca5957cecc64abc23758ab461ed530b100f8ff8a50e4ad17224f3bc7df151fe` | new |
| `CHANGES_v5_to_v5_1.md`, one row per s342a item | `1b860f70af961bf2884ce17bd2288c3c62413b074f6fea792a0f275b6d0f13d5` | new |
| `VERIFY_R2_LIVE_s333a.md`, the live check of your R2 objections | `e7163c961b47c480e2fd4be1ded7e8cd07bcf6a41a3f764c1619d0829f8e70da` | new |
| `ATTACK_v4_s338a.md` | `1ef83234ee78bbdfa8ca794cd9444e8eea71978a5e67fdad435d539eb7d1ae2a` | new |
| `REATTACK_v5_s342a.md` | `06670548278f2575900b981b290499c889495665b98e76521931b00ebafc0792` | new |
| `OWNER_QUESTIONS_v5_1.md`, the owner batch (context; the owner answers it, not you) | `5132e43abae67e85fdf7b499c76cdc3808ff8eb4b464abd11f954517b0d04305` | new |
| `DESIGN_NOTE_U34B_v5.md` (reference, to diff against v5.1) | `82b8179040cc749e7a82d987829fb23978b475ebf6b53aa1decbac33aa613aa9` | new |
| `DESIGN_NOTE_U34B_v4.md` (reference) | `ccc5c021a3628a0e5eaa0340010e23c8ed279cd75033195a6f88cd783d480327` | new |
| `DESIGN_NOTE_U34B_v3.md` | `970d7dc9aca02b310bda2f29800876b136243dba884e18b8feddc35705c9da37` | same |
| `CHANGES_v2_to_v3.md` | `f93c6addcba5a577063992a6b2df94afe08890b3cdf469c9f7329f148b318357` | same |
| `DESIGN_NOTE_U34B_v2.md` | `da0c6cb3f49c8b2aa6e89cf4311038c2e6d2c20282ad7fc9c3460747ee84b8d2` | same |
| `probe_held_listener_and_quarantine_s195a.py.txt` | `d8533f63fabb809cde07570421fba0412c0eb99500a10c7c65280bde9d774098` | same |
| `probe_output_s195a.txt` | `686e5f1641b51de584ac586ec7867eacf5aa4e22284ec074969f0f28b28789b0` | same |
| `PARTB_S7_PWC_INVESTIGATION_s180d.md` | `c59b018975be22cabe4c7f2c5c325d9fb2c7d301b4ab4351eaaf08b2591ca137` | same |
| `probe_busy_worker_at_teardown.py.txt` | `bf0ba51061d275c44632c835add20a7534dc562ea94fcf7a4ea17defda282007` | same |
| `probe_output.txt` | `0ad5c8f8081a18316d0df519bba86a3d43e4da9407f4454ab9c8fb9790664e61` | same |

  Every changed sentence in v4, v5 and v5.1 is marked in the text (**[v4 Qn]**, **[v5 Xn]**, **[v5.1 Rn]**). A word-level diff of v5.1
  against v5 shows only additions, except the title token.
- **Source to check against** (all re-read at `73e0f5d` by s336a, s341a or s344a): `miner/range_miner_coordinator.py:417, 1505-1523,
  3961-3983, 8689-8740, 8800-8848, 9645-9656, 9862-9880, 10087-10105, 10205-10227, 10552-10558, 10660-10760, 10790-10836, 11553-11557,
  11620-11725, 11801-11806, 12048-12097, 12181-12206, 12589`; `miner/range_miner_worker.py:1250-1252, 1616-1620, 2775-2884, 3062, 3079`;
  `miner/range_miner_protocol.py:60-75, 202-230`; `window_optimizer_integration_final.py:762-803, 1372-1410, 2174-2212`;
  `scripts/launch_fleet_manual.sh:187-188, 195-200, 212-237, 347, 393-414`; `scripts/gate12_cache_join_gate.py:19-33`; `gate12_launch.sh:406-428`.
- **What was run for this reply:** `git diff --stat`, `grep`, `sed` reads and `sha256sum`. No test, no probe, no GPU, no rig. The probes
  behind v5 and v5.1 are s333a's (VERIFY appendices), s338a's (ATTACK appendix) and s342a's (REATTACK appendix).
- Nothing is built. Nothing here measures hit rate, and no speed claim is made.

## The owner's answers

The owner answered the question batch (`OWNER_QUESTIONS_v5_1.md`: questions 1, 2a-2d, 3, 4) before this request was sent; the answers
are recorded in v5.1 section 10. Each recommended answer was taken; for question 4 the CPU build starts on his go after this request.

**Owner answers (Michael, 2026-12-13 18:13, verbatim):** "1 yes. 2a yes. 2b yes. 2c yes for the first build, flag off. 2d yes for the first build, flag off. 3 yes. 4 yes, on my go after R3. Also open a master-list row now for recovery from the study-ending causes, so I am not left as the manual restart; name the row in the answers." The row is **B148** in `docs/TODO_CONSOLIDATED.md` (recovery from the study-ending causes of 4.5 and owner questions 2a-2d, option B, a later build; opened 2026-12-13, lands with this exchange). The design text is unchanged: it already followed these answers.

## Answers to your R2 positions

"Agree" means Alpha takes your point as written. No point is declined. Row-by-row detail: `CHANGES_v3_to_v4.md`.

**Finding 1 (ALREADY RECORDED).** Agree. The D6.1 contract, the resume review, the master-list rows and the Defect A report are in the
governing table (v5.1 Prior record 2) and used where they govern (Q9 item 2, Q12, Q7). Two anchors differ from yours, as found by s333a:
the Defect A passages are at `:156-179, 322-325` (`:320-321` are A5); v5.1 cites those. Master-list anchors moved to B37 `:262`, B104
`:330`, B134 `:360` as you said.

**Q1 (OBJECTION, LIVE; s333a: HOLDS).** Agree with each part. Where answered: v5.1 3.5 and 3.6. The tuple is **reserved** in `serve_trial`
after commit, delivery and clean-up read back done and the per-run provenance is written, carried on `trial_complete`, and **promoted** by
`begin_trial()` only after all seven checks; a failed check voids it and closes the allocation. Seq-0 values are pinned. Confirmation is a
field of the bound connection, dropped by `_drop_conn`, and the `StripeAssignMessage` send in `_dispatch_pending` is itself gated (3.5 "The
send itself is gated"). The end-frame table keeps the delivery or clean-up cause and gains `provenance_write_failed` and
`boundary_reserve_failed`. **Alpha goes further:** (a) the end frame is chosen **per connection**: `trial_complete` only to a connection
confirmed on this trial, `shutdown` with the reason to a quarantined or still-unconfirmed one (v5 G1); (b) the ack deadline runs **per
connection** from its own `trial_boundary` send, `boundary_ack_timeout`, starting value 15 s, final value from M7, so a mid-trial Defect A
reconnect has one (v5 G2; v5.1 R6 on `per_trial` cards); (c) N9: a worker refuses a stripe that arrives before its boundary
(`stripe_before_boundary`), as defence in depth behind your send gate.

**Q2 (SUGGESTION).** Agree. The tuple gains `prev_run_id` and `trial_boundary` gains `admitting_run_id`, so `applied + 1` also needs the chain
to continue, the run to be the admitted run and not already applied (3.5 worker rule row 4, "What refuses an older or unrelated run").
A23 has four separate arms (an older run carrying `applied + 1`; an unrelated run carrying it; a skipped seq; an exact repeat, answered
`repeat` with no reset); every check runs before spend, accounting or the kernel cache changes, and A23 asserts them byte-for-byte
unchanged after each refused tuple; A11's registered-wait case is in "What bounds an orphan". What "completed" means in
decision 1 is put to Michael as owner question 3, with your R2 Q1 order as the recommendation.

**Q3 (OBJECTION, LIVE; s333a: HOLDS).** Agree with each part. Where answered: v5.1 4.1-4.6. One close transition, `begin_close(trigger)`;
starts registered under the allocation lock before dispatch and resolved before the close report; flag and reaper before the
`CANCEL_SEEN` write, whose failure is a reap error; one total reaper deadline with helpers joined on the time left (the framing-lock wait
is now located, WORKER:1616-1620); a socket registry at accept so cancel closes a silent queued socket itself. **Alpha goes further,** after
the attacks: (a) **B2:** `NEVER_STARTED` only when the start call **returned** with a pre-`nohup` code (11, 12, 14) and the dispatch log has
no `[dispatch]` line; a call still running at the deadline, a local timeout or kill, or ssh 255 is `UNAVAILABLE: start unresolved by
<time>` whatever a search finds; the token search matches exact NUL-split argv tokens as Gate 12's cache join does, with the worker script
at argv[1] and the searcher's own pid and ancestors excluded (v5.1 R2); a late start after the report goes to a dated addendum and the next
`open()`'s sweep (v5.1 R3); (b) **G3:** registry add under the lock, refused when `CLOSING`; drain the listener with non-blocking `accept`;
only then shut down and close it; then close the registry; the serve loop's `except` branch sleeps `poll` once `CLOSING` (v5.1 R4);
(c) **G4:** the allocation lock covers state and table changes only, never a join or wait; (d) **N3:** `primary_cause` is the earliest
cause offered, by time, not by list order.

**Q4 (NO OBJECTION).** Agree. No design change; v5.1 2.2 records your serialization check and that A20 still owes the two-way comparison
through the built default route; A6's shutdown and signal arms are kept.

**Q5 (OBJECTION, LIVE; s333a: HOLDS).** Agree with each part. Where answered: v5.1 section 5 Q9, Q12, Q13; 3.6; A13, A15, A26. Checkpoint
success = pending count 0 and no failure-count rise, empty tail passes; default route stays non-fatal; A15 injects a failed write with a
nonempty tail. Evicted readers are kept until seen dead. The per-run file is written atomically **before** the end frame is chosen, a
failure sends `shutdown`, keeps the ledger commit and names `provenance_write_failed`; Step 1 hashes, parses and decides on one read of
the bytes. **Alpha goes further:** (a) whether an undurable checkpoint stops the **study** without failing the **trial** is put to Michael
(owner question 1; design default: stop); (b) **B1:** check (4) compares the parsed record with the JSON-normal form of the result's dict,
`json.loads(json.dumps(result_dict))`, because the in-memory dict is int-keyed and the raw comparison was always false (s338a's probe;
re-run by s342a against v5); the per-run file is written with `sort_keys=True`, `allow_nan=False`, and `ValueError` and `TypeError` are
`provenance_write_failed` like `OSError` (v5.1 R1); (c) **G5:** every removal from `reader_threads` in allocation mode, at all four sites
including the pair-check refusal, moves the handle to `evicted_readers`; (d) **G6:** check 4 re-observes the kept thread objects with
`is_alive()` at `begin_trial()` rather than trusting the teardown snapshot; (e) **G7, R5:** a `None` from the writer is a failure in
allocation mode, and `open()` refuses an unset staging folder by calling `resolve_coordinator_staging_dir` with Step 1's two inputs.

**Q6 (NEEDS EVIDENCE).** Agree with the evidence plan as written (v5.1 6.1; 8.2 steps 7, 9a, 9): a positive compile or cache decision for the
same family on the same pid across both trials, on CUDA and ROCm, validated with `keep` and the fresh-process control, ambiguous =
`UNAVAILABLE`; parity on the bytes used at 9a and 9; cold path and speed evidence `UNAVAILABLE`; L-7 open. **Where Alpha differs from
your wording:** you wrote that the CPU build can proceed "once the design issues above are resolved". v5.1 8.2 step 2 recommends that it
start on **Michael's go after this request**, with your R3 review informing that go and the build, not gating it (owner question 4). Your
before-commit review (step 4) and the GPU and rig gates stay as they are. If Michael rules otherwise, step 2 follows his ruling.

**Q7 (SUGGESTION).** Agree. Three new message types, eleven registry entries with declared test changes, A20's envelope and A9d's matrix
kept, checks and deployed parity before the new frames are sent. Step 8's carry-forward list now names Gate 12's cache join (with the
environment re-read before release) and the evidence freeze; the tests add a correct first ACK followed by a wrong pid or cache path at
release, and Q3's late start for the wait record; `NOT RECORDED` and `UNAVAILABLE` stay apart. **Alpha goes further:** the cache join is
bound to the allocation and incarnation as well as the nonce.

## Questions (six)

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`. There is still no code, so
please read `LIVE` as: built as written, this would cause a wrong result in a realistic run here.

**Q1. The B1 fix: Step 1's evidence check (v5.1 Q13 checks (1)-(4) and "Why (4) compares JSON-normal forms"; 3.6 step 3; A13, A15, A22).**
Is comparing the parsed record with `json.loads(json.dumps(result_dict))` the right like-with-like test, given that check (1) binds the
sha256 to the bytes on disk? Does writing with `sort_keys=True` and `allow_nan=False`, and treating `OSError`, `ValueError` and `TypeError`
as `provenance_write_failed`, leave any input whose cause goes unnamed? Are A13's mutant (raw int-keyed dict) and A22's NaN arm enough?

**Q2. The B2 fix: resolving a start in flight at close (v5.1 4.2 "Starts in progress", the token rule, R3; 4.3; A12, A21 (f)).** Is
`NEVER_STARTED` now reachable only when no worker can still start (a returned call with 11, 12 or 14 and no `[dispatch]` line)? Is the
token rule (exact NUL-split tokens, script at argv[1], own pid and ancestors excluded) safe as a `/proc` scan, locally and through the rig
starter's remote command? Is the dated addendum plus the next `open()`'s re-search the right home for a start that resolves after the
close report?

**Q3. Per-connection confirmation and the ack deadline (v5.1 3.5 "Confirmation belongs to the connection", "The send itself is gated",
"The ack deadline runs per connection", R6; 3.6 "The end-frame rule, per connection"; A6-TC3 (d), A24; M7).** Does a per-connection
deadline from the connection's own `trial_boundary` send, with `trial_complete` only to connections confirmed on this trial, close every
path by which an unconfirmed connection receives work or a boundary it has not applied? Is 15 s a safe starting value until M7 sets it per
card type and kernel action, given that a value too short fails closed as `boundary_unconfirmed`?

**Q4. The close transition and the lock rule (v5.1 4.2 "One close transition", "What the allocation lock covers", step 2 (a)-(d), R4;
A21 (h), (h2), (h3), A25).** Is the order (registry closed under the lock, queue drained with non-blocking `accept`, then the listener
closed, then the registry's sockets closed) free of a socket that escapes the reap? With the lock covering state and table changes only,
and the serve loop calling `accept` concurrently, do you see a lock-order or wait-under-lock path? Is sleeping `poll` in the serve loop's
`except` branch once `CLOSING` acceptable, or do you prefer the loop to exit on `CLOSING` there?

**Q5. Between-trial checks with re-observed readers (v5.1 section 5 Q9 items 1-7, "The rule, not a list of sites", "Check 4 re-observes";
Q12; A15, A26).** Is the rule "every removal from `reader_threads` in allocation mode moves the handle to `evicted_readers`" complete
against the four removal sites, and does `is_alive()` on the kept thread objects at `begin_trial()` close the snapshot gap? Is the
checkpoint proof (pending count 0, no failure-count rise, empty tail passes) the one your Finding 1 contract asks for?

**Q6. The rig starter and its carry-forward (v5.1 8.2 step 8; 4.2 starts, R2, R3; 4.5).** Is step 8's list (detached dispatch with checked
ACK and settle; exclusive cache creation and environment check; nonce-bound sentinel and liveness; Gate 12's cache join bound to the
allocation and incarnation; the evidence freeze; the rig-side wait record) complete for a starter that must also feed v5.1's
start-resolution rule (return codes and the `[dispatch]` line) and the remote token search? Is anything in `scripts/launch_fleet_manual.sh`
or `gate12_launch.sh` that a counted run relies on still missing from it?

Michael decides. Your review is not binding.
