# Changes, design note U-34 option (b), v4 to v5 (s341a, 2026-12-13)

## Prior record

As `DESIGN_NOTE_U34B_v5.md`, Prior record 0 (searches run by s341a at `73e0f5d`, their hits and labels; what was not searched). Input:
`ATTACK_v4_s338a.md` (sha256 below), written by an agent that did not write v4. Every row below is NEW (raised by s338a on v4); none
changes a ruling. Option (b), decisions 1-4 of 2026-12-11 07:28 and D3 are unchanged.

## Record

- Worktree `20261213-172607-s341a`, main `73e0f5d`. Copied unchanged from the s336a worktree: `DESIGN_NOTE_U34B_v4.md`,
  `CHANGES_v3_to_v4.md`, `VERIFY_R2_LIVE_s333a.md`; from the s338a worktree: `ATTACK_v4_s338a.md`. Each sha256 matched its source file,
  and the v4 and VERIFY hashes match the SHA256SUMS block of `CHANGES_v3_to_v4.md` (its content above `## SHA256SUMS` hashes to
  `297a359d...7e9eb9`, as recorded there).
- v5 is v4 with the changes below in place, each marked **[v5 Xn]** in the text. Design only: no code, no test, nothing launched, no
  tracked file edited, no commit.
- Section numbers are v5's (the same as v4's).

## One row per attack item

| Item | Attack (s338a) | Where v5 answers it | What v5 does |
|---|---|---|---|
| **B1** BREAK | Q5c check (4) compares the parsed file with the int-keyed in-memory dict; always false, every study ends after trial 1 | Q13 "Step 1 decides on the bytes it hashed" (check (4) and the "Why (4) compares JSON-normal forms" paragraph); 3.6 step 3; A13, A15 | (4) compares the parsed record with `json.loads(json.dumps(result_dict))`; the in-memory dict on the result is unchanged; per-run writer uses `allow_nan=False`. Canonical bytes not chosen (ties the check to `indent=2`; check (1) already binds the disk bytes). Mutant "(4) against the raw int-keyed dict" in A13 and A15; A13's trials dispatch at least one stripe and assert a non-empty `payload` |
| **B2** BREAK | `NEVER_STARTED` decided while the dispatch may still run; token matching rule unstated | 4.2 "Starts in progress" (resolution table, token-matching rule, code-collision note); 1 line 13; 4.3 row; A21 (f) | `NEVER_STARTED` only when the start call returned with a pre-`nohup` code 11, 12, 14 (`launch_fleet_manual.sh:187, 235-236`, used at `:394-395`, cache prep `:195-200`) and no `[dispatch]` line (`:408`, `:412`); 0, 13, 15 or the worker's own status = started; still running at the deadline, local timeout or kill, or ssh 255 = `UNAVAILABLE: start unresolved by <time>` whatever a search finds. Match by exact NUL-split argv tokens after `--allocation-id` and `--incarnation`, as `scripts/gate12_cache_join_gate.py:19-33`. A21 (f) arm: call still blocked at the deadline gives `UNAVAILABLE` |
| **G1** GAP | A bound, quarantined (unconfirmed) worker gets `trial_complete`, refuses it, exits; cause misnamed as death | 3.3 "Quarantine in allocation mode"; 3.6 "The end-frame rule, per connection" and table row 1; Q9 item 6; 4.5 new row; 4.6 new row; A24 | `trial_complete` only to confirmed connections; `shutdown` to quarantined and still-unconfirmed ones, with the reason on the trial result; the trial goes ahead under today's admission rule; the study ends at `begin_trial()` with `worker_quarantined: <reason>` or `unconfirmed at trial end` |
| **G2** GAP | No ack deadline for a mid-trial re-registration | 3.5 "The ack deadline runs per connection"; 4.3 new row; 8.3 M7; A24 mid-trial arm | Per connection, from the `trial_boundary` send; `boundary_ack_timeout`, starting value 15 s (= `serve_read_deadline`, COORD:9646), final value from new measurement M7. The admission window (COORD:417) keeps its trial-start role |
| **G3** GAP | Step 2 closes the listener and then accepts its queue; registry race | 4.2 step 2 (a)-(d); section 9 bullet; A21 (h2) | (a) registry add under the allocation lock, refused and closed at once when `CLOSING`; (b) drain with non-blocking `accept` until EAGAIN or the total deadline; (c) then shut down and close the listener; (d) close the registry. The serve loop's concurrent `accept` already catches `OSError` (COORD:9875-9876) |
| **G4** GAP | Which waits happen under the allocation lock | 4.2 "What the allocation lock covers"; A21 (h3) | The lock covers only state and table changes; every join and wait is outside it |
| **G5** GAP | The pair-check refusal is a fourth reader-eviction site | 3.3 (refusal paragraph); Q9 item 4 "The rule, not a list of sites"; Q12; A26 | Rule: every `reader_threads` removal in allocation mode moves the handle to `evicted_readers`; the refusal drops the socket like the duplicate path (COORD:11646-11666), so it is covered. A26 covers all four sites |
| **G6** GAP | Check 4 decides on a teardown snapshot | Q9 item 4 "Check 4 re-observes"; A26 arm | The coordinator hands the thread objects to the allocation (`keep_readers`); `begin_trial()` calls `is_alive()` on them; the snapshot stays as a record |
| **G7** GAP | No `staging_dir` gives a silent `None` | 3.6 step 3; A13 arm and mutant | `open()` refuses an allocation with no staging folder; in allocation mode the writer's `None` (COORD:10825-10827) is `provenance_write_failed` |
| **N1** NIT | `boundary_ack` field list leaves out the envelope `worker_id` | 2.2 `boundary_ack` row; A24 arm | Named: set to the worker's own id (default `""`, PROTO:63; drop rule COORD:11801-11806) |
| **N2** NIT | A21 (i) cannot be built as written (no held send lock on reaper-accepted sockets) | 4.2 step 2 closing note; 4.3 send row; A21 (i) | Retargeted: a reaper-accepted peer that never reads (blocked courtesy send) plus a black-holed remote command; the lock point stated as the reason the reaper sends on no other socket |
| **N3** NIT | "First" primary cause: time order or list order? | 4.2 "Primary cause kept"; A22 arm and mutant | Time order: earliest offer under the lock wins, never overwritten; the list is kinds, not priority |
| **N4** NIT | What `record_ingest` records with no checkpoint (empty first tail; `accumulator is None`, STEP1:1402) | Q9 item 2 "When no checkpoint exists"; 4.6 row; A15 arms and mutant | `null` sequence and digest, `pending: 0`, `checkpoint_note` `no_checkpoint_yet` or `no_accumulator`, `ok` true; a sequence that later turns `null` is a failure |
| **N5** NIT | COORD:1968-1975 and 8806 are the writers; the read-back is `get_trial` | 3.5 Reserve row; 4.5 delivery and clean-up rows; Q9 item 1 | Read-back cited as `get_trial` (COORD:1816-1821); the writers kept as writers |
| **N6** NIT | Reserved tuple never promoted or voided has no final state | 3.5 boundary table new row "Unpromoted at close"; A25 arm and mutant | Final state `unpromoted_at_close`, with the trigger, in the record and the close report |
| **N7** NIT | 8.2 step 2 waits on Beta "settling" Q1, Q3, Q5 | 6.1 "[v4 Q6]" paragraph; 8.2 steps 1 and 2; owner question C | Michael's go after the R3 request; Beta's R3 review informs, does not gate |
| **N8** NIT | The new SIGTERM handler changes Step 1's default SIGTERM | 4.1 "Request"; A25 arm and mutant | Installed only by `open()` (main thread only; recorded if not), previous handler restored by `close()`; no allocation, no handler (no handler exists in STEP1, BAYES or `window_optimizer.py` today, grep at `73e0f5d`) |
| **N9** NIT (optional) | No worker-side refusal of `stripe_assign` before the first `trial_boundary` | 3.1 "The worker refuses work before the boundary"; 4.5 row; Q12; A9d arm and mutant | Adopted: in allocation mode the worker refuses such a frame (WORKER:2882-2884 branch), computes nothing and exits with `stripe_before_boundary`; covers the old-coordinator cell of the Q3 matrix |
| Section 6, question A | The full list of study-ending causes under option A | `OWNER_QUESTIONS_v5.md` question 2; v5 section 10 | Listed in one table, with the recommended answer |
| Section 6, question B | What "completed" means in decision 1 | `OWNER_QUESTIONS_v5.md` question 3; v5 3.5 (decision-1 paragraph); section 10 | Put to the owner, with the recommended answer |
| Section 6, question C | When the CPU build starts | `OWNER_QUESTIONS_v5.md` question 4; 8.2 step 2 | As N7 |
| v4's own question (`v4:882-888`) | Undurable checkpoint: stop the study, not fail the trial | `OWNER_QUESTIONS_v5.md` question 1; v5 section 10 item 1 | Kept, with the recommended answer |
| Section 4 anchor sample | 61 anchors, none moved; N5 the only misdirected family | Section 9, last bullet | Every anchor v5 adds was re-read at `73e0f5d` and is listed there |

## Not done in v5

- No owner decision changed; no new owner decision taken. The four questions wait for Michael.
- No probe run in this session. B1's evidence is s338a's probe (its Appendix); v5's fix is by reading against that probe's output.
- Nothing about speed or hit rate.

## SHA256SUMS

The CHANGES line is the sha256 of this file **above** the `## SHA256SUMS` heading (a file cannot carry its own full hash). Check with
`sed '/^## SHA256SUMS/,$d' CHANGES_v4_to_v5.md | sha256sum`.

```text
82b8179040cc749e7a82d987829fb23978b475ebf6b53aa1decbac33aa613aa9  DESIGN_NOTE_U34B_v5.md
03f4afe94a13617f827256e94848faa9edd6816c48e563609462ed802fe44c80  OWNER_QUESTIONS_v5.md
ccc5c021a3628a0e5eaa0340010e23c8ed279cd75033195a6f88cd783d480327  DESIGN_NOTE_U34B_v4.md
5acfc553cd3392efcdd4e1307f02e54180733dd9b16bac69f53d4f2d7364a1ec  CHANGES_v3_to_v4.md
e7163c961b47c480e2fd4be1ded7e8cd07bcf6a41a3f764c1619d0829f8e70da  VERIFY_R2_LIVE_s333a.md
1ef83234ee78bbdfa8ca794cd9444e8eea71978a5e67fdad435d539eb7d1ae2a  ATTACK_v4_s338a.md
2b9014b915dc88c1b4a944c9528c6c36c4b4fc94e4fb032ef42a288cdcd5805a  CHANGES_v4_to_v5.md (content above the SHA256SUMS heading)
```
