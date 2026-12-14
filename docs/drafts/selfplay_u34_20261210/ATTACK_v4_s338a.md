# s338a · Attack on U-34 design note v4 (design only; written by someone other than v4's author)

## Prior record

**1. Searches run** (worktree at main `73e0f5d`, 2026-12-13). I used `/bin/grep -rl` so that `.json` files are not skipped. Scope:
`docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| Term | Files hit |
|---|---|
| `X-U34B` | the R1 and R2 requests and reviews; `docs/exchange/LEDGER.md` |
| `s338a\|ATTACK_v4` | none |
| `NEVER_STARTED` | none |
| `threshold_provenance_<run_id>\|per-run provenance` | only the X-U34B R1/R2 requests and reviews |
| `boundary_ack` | only the R2 request |
| `evicted_readers\|evicted reader` | only the R2 review |
| `json round\|int keys\|string keys` | X-SELFPLAY-NN R1 (request and review) and X-LL-SWITCHES (R1 request, R2 closing note). I read each hit in context. All are about other subjects; none concerns the provenance record |

Also read:
- v4 in full; `CHANGES_v3_to_v4.md`; `VERIFY_R2_LIVE_s333a.md`; Beta R2 in full.
- From v3, the sections v4 rewrites (through VERIFY's quotations and the v4 text).
- The R1 review, only where v4 cites it.
- The owner ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored; sha256 `d16e240d...dfd8b9`): the 2026-12-11 07:28 block (`:302-319`), 2026-12-13 16:33 (`:1146-1151`) and 2026-12-13 16:58.
- The code at every anchor sampled in section 4.

**2. Documents that already decide or record the subject.**
- Option (b) and decisions 1-4: owner 2026-12-11 07:28. I read them verbatim. v4's quote at `v4:95-101` matches.
- D3: `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:332`.
- The order for this round: owner 2026-12-13 16:33 ("An attack agent that did not write it, then the R3 request to me before it goes to Beta. Design only, no code."), and 16:58 ("Bring me the R3 request after the attack agent, with any owner questions in one batch").
- D6.1 non-fatal checkpoint contract: `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79`.
- Cumulative budget: `docs/CLAUDE_CODE_REPORT_DEFECT_A_TRANSPORT_RECOVERY.md:169-171`.
- B104 (Q3 parked): `docs/TODO_CONSOLIDATED.md:330`.

**3. Labels.** Every BREAK and GAP below is **NEW**: it was raised by this attack on v4, and the searches find none of them recorded. The Beta R2 items and the s333a sub-claims they test are **ALREADY RECORDED** (R2 review; VERIFY). Nothing here **CHANGES A RULING**. Section 6 lists points for the owner.

**4. Not searched.** The rigs and hosts, the ser8 archives, the private repository, project files outside the repository, FF, and Optuna and CuPy internals.

## Record

- Worktree `20261213-171102-s338a`, main `73e0f5d`. I copied the three inputs from the s336a folder unchanged. Their sha256 match the SHA256SUMS block of `CHANGES_v3_to_v4.md`:
  - `DESIGN_NOTE_U34B_v4.md`: `ccc5c021a3628a0e5eaa0340010e23c8ed279cd75033195a6f88cd783d480327`, match.
  - `VERIFY_R2_LIVE_s333a.md`: `e7163c961b47c480e2fd4be1ded7e8cd07bcf6a41a3f764c1619d0829f8e70da`, match.
  - `CHANGES_v3_to_v4.md`: the content above `## SHA256SUMS` hashes to `297a359debf52acbe6bd35ca8a0876b4a70b6d94d911abcd08183401cd7e9eb9`, match. The whole file is `5acfc553...a1ec`.
- I ran one CPU-only stub probe (Appendix). `TMPDIR` was unset, so it ran in a sibling folder of the worktree, `.../worktrees/s338a_probe.VHMd/`, outside the tracked tree. Its text and output are copied below so this record does not depend on that folder.
- No GPU, rig, network, worker or pipeline launch. No tracked file edited. No commit.
- `v4:N` means line N of `DESIGN_NOTE_U34B_v4.md` (sha above). Short names as v4 uses them: COORD, WORKER, PROTO, STEP1, BAYES.

## 1. Item table

Verdicts on v4's answers: **ANSWERED**, **PARTLY** or **NOT ANSWERED**. Each attack finding is marked BREAK, GAP or NIT and is explained in section 2.

| Item | v4 answer (lines) | Verdict | Attack result | Anchor |
|---|---|---|---|---|
| F1 governing references | Prior record rows `v4:38-41`; Q7 quotes DEFA `v4:628-630`; Q12 row `v4:698` | ANSWERED | none; all four anchors re-read, sec. 4 | DEFA:169-171, 322-325; D6.1:73-79; TODO:154,333 |
| Q1a mint vs publish | reserved / admissible / void `v4:295-317`; order `v4:405-410` | ANSWERED | **GAP G1** (a bound but unconfirmed worker is refused `trial_complete`, exits, and the cause is misnamed) | COORD:10706 loops all `fs_by_worker` |
| Q1a seq-0 pin | `v4:310`, `v4:349-354` | ANSWERED | none | COORD:10556 (`trial_number` -1) |
| Q1a §2.3 vs §2.2 | `v4:171-174`, `v4:197` | ANSWERED | none | — |
| Q1a failed check closes, no `trial_boundary` | `v4:314`, `v4:678-680` | ANSWERED | NIT N6 (reserved tuple never promoted or voided at close) | — |
| Q1a reserved tuple applied, then `repeat` | `v4:316-317`, `v4:385-391` | ANSWERED | none | — |
| Q1b confirmation per connection | `v4:363-366` | ANSWERED | none. Checked: `register_worker` makes a new object per REGISTER (COORD:3973, 3983); `_drop_conn` pops it only when the mapping still points at this socket (COORD:11549-11557) | COORD:3973, 3983, 11557 |
| Q1b gate the send | `v4:368-378` | ANSWERED | **GAP G2** (no ack deadline for a re-registration in the middle of a trial); NIT N1 (`worker_id` on `boundary_ack`) | COORD:12069-12097, 11801-11806 |
| Q1b tests | A6-TC3 (d)-(f), mutants (v)-(viii) `v4:803`; A24 `v4:823` | ANSWERED | none | — |
| Q1c end-frame table + provenance failure | `v4:415-427`, `v4:508-512` | ANSWERED | none | COORD:8705-8738 |
| Q2 older or unrelated run at `applied + 1` | row 4 `v4:330`, `v4:335-339` | ANSWERED | none by reading. The missed-whole-trial arithmetic checks out (`v4:345-347`) | — |
| Q2 separate tests | A23 `v4:822` | ANSWERED | none | — |
| Q2 refuse before any change | `v4:322-323` | ANSWERED | none | — |
| Q2 orphan bound includes A11 | `v4:393-396` | ANSWERED | none | — |
| Q3 one close transition | `v4:453-456` | ANSWERED | **GAP G4** (which waits happen under the allocation lock) | — |
| Q3a starts in progress | `v4:458-475` | **PARTLY** | **BREAK B2** (`NEVER_STARTED` decided while the dispatch may still be running) | `launch_fleet_manual.sh:393-414`; WORKER:2961 |
| Q3a tests | A21 (f) `v4:820`; A25 `v4:824` | ANSWERED | (f) should include B2's case | — |
| Q3b flag and reaper before `CANCEL_SEEN` | `v4:437-441` | ANSWERED | none | — |
| Q3b write failure is a reap error | `v4:439-440`, `v4:487-488`, `v4:580` | ANSWERED | none | — |
| Q3b total reaper deadline | `v4:477-484` | ANSWERED | NIT N2 (A21 (i) cannot be built as written) | WORKER:1616-1620 |
| Q3b framing lock (VERIFY: UNVERIFIED) | `v4:479-482` | ANSWERED | verified: blocking `with self._send_lock:` at WORKER:1620; COORD wraps accepted sockets in `MinerFramedSocket` at COORD:9878 (imported at COORD:58) | WORKER:1616-1620 |
| Q3b silent queued socket | `v4:489-496` | **PARTLY** | **GAP G3** (step 2 closes the listener and then accepts its queue; registry race) | COORD:9874-9880 |
| Q3c measures, `UNAVAILABLE`, owner match | `v4:502-505`, `v4:524-526` | ANSWERED | NIT N3 (primary cause on cancel) | — |
| Q4 REGISTER bytes | `v4:184-186` | ANSWERED | none | PROTO:67-72 |
| Q5a `ok` from checkpoint state | `v4:649-661` | ANSWERED | NIT N4 (digest when no checkpoint exists) | STEP1:783-787, 795, 845, 874, 887, 900-909 |
| Q5a default stays non-fatal | `v4:660`, `v4:698`, A15 | ANSWERED | none; owner question `v4:882-888` | — |
| Q5a A15 injection | `v4:813` | ANSWERED | none | — |
| Q5b evicted readers | `v4:667-672` | **PARTLY** | **GAP G5** (a possible fourth eviction site); **GAP G6** (stale liveness snapshot) | COORD:9903, 10095, 10226, 11666 |
| Q5b A26 | `v4:814` | ANSWERED | none | — |
| Q5b global zero-held, authorised clean-up | `v4:662`, `v4:682-684` | ANSWERED | none | COORD:1505-1523 |
| Q5c write before the end frame | `v4:400-413`, `v4:721-725` | ANSWERED | **GAP G7** (no `staging_dir` gives a silent `None`) | COORD:10821-10827 |
| Q5c own named cause | `v4:420`, `v4:509`, `v4:561`, A22 | ANSWERED | none | — |
| Q5c Step 1 decides on the bytes it hashed | `v4:727-733` | **PARTLY** | **BREAK B1** (check (4) refuses every real trial; probe) | COORD:9131-9160, 10816; Appendix |
| Q5c A13/A15 injections | `v4:811`, `v4:813` | ANSWERED | the B1 mutant is missing | — |
| Q6 kernel evidence | `v4:775-782` | ANSWERED | NIT N7 (who "settles" before step 2) | sieve_gpu_worker.py:124-133 |
| Q7 carry-forward, tests, three types | `v4:840` (8.2 step 8) | ANSWERED | none | `gate12_launch.sh:406-428`; `gate12_cache_join_gate.py:19-33` |

**s333a sub-claims (VERIFY summary table).**

| VERIFY claim | v4 | Verdict |
|---|---|---|
| Q1a tuple not minted when `trial_complete` is sent | 3.5 Reserve/Carry/Promote; 3.6 order | ANSWERED (G1) |
| §2.3 token vs §2.2 fields | `v4:171-174, 197` | ANSWERED |
| Seq-0 ACK values (HOLDS IN PART) | `v4:349-354` | ANSWERED |
| Q1b pre-claimed stripe sent before ACK (probe) | `v4:368-378` | ANSWERED (G2, N1) |
| Q3a start in flight vs reaper inventory | `v4:458-475` | PARTLY (B2) |
| Q3b `CANCEL_SEEN` before flag and reaper | `v4:437-441` | ANSWERED |
| Read deadline is local to the serve loop | `v4:489-496, 531` | PARTLY (G3) |
| Framing-lock wait (UNVERIFIED) | `v4:479-482` | ANSWERED, now verified |
| Q5a flush returns normally after a failure (probe) | `v4:649-661` | ANSWERED |
| Q5b evicted reader handles not joined | `v4:667-672` | PARTLY (G5, G6) |
| Q5c provenance written after the end frame | `v4:400-413` | ANSWERED |
| Q5c Step 1 checks the bytes it decides on (HOLDS IN PART) | `v4:727-733` | PARTLY (B1) |
| Finding 1, four documents | `v4:38-41` | ANSWERED |

## 2. Breaks and gaps, with the reasoning

### B1 · BREAK · Q5c check (4) refuses every real trial's evidence

**v4 says** (`v4:728-731`): STEP1 reads the per-run file once, then "(3) the parsed record's `run_id` ... equals the trial's run id; **(4) the parsed record equals the `threshold_provenance` dict on the trial result**". "Any miss refuses the trial's evidence before any candidate is ingested ... It fails the trial."

**The code:**
- `threshold_provenance()` builds `payload` and `effective` as `Dict[int, List[float]]`, keyed by integer phase (COORD:9132-9145).
- `serve_trial` puts that in-memory dict on the trial result: `"threshold_provenance": provenance` (COORD:10816).
- `run_trial_miner` returns the result object unchanged, with no serialisation (COORD:12705, 12713).
- `_write_threshold_provenance` writes it with `json.dump` (COORD:10831). JSON object keys are strings, so after `json.loads` the phases are `"1"`, `"2"`, and Python dict equality with the int-keyed original is `False`.

**Probe (Appendix):** with the real `threshold_provenance` and the real `_write_threshold_provenance`:
- in-memory keys `[1, 2]`, parsed keys `['1', '2']`;
- `parsed == in-memory dict: False`;
- `parsed == json round-trip of in-memory: True`.

**Effect.** In allocation mode every trial that dispatched at least one stripe has a non-empty `payload`, so check (4) fails on trial 1 of every study. Valid evidence is refused, nothing is ingested, and the study ends after one trial. A real run here would get this wrong every time. It is a false refusal, fail-closed, but it means the allocation route can never run a second trial.

**Fix (one sentence).** Compare like with like. Either put the read-back parsed record on the trial result, or compare against `json.loads(json.dumps(result_dict))`, or compare canonical bytes. The probe shows the file bytes equal `json.dumps(prov, indent=2, sort_keys=True)`. Add the mutant "check (4) compares against the raw int-keyed dict" to A13/A15. A13's loopback arms must dispatch at least one stripe, or (4) passes on an empty `payload` and hides the bug.

### B2 · BREAK · Q3a: `NEVER_STARTED` can be decided while the rig dispatch is still running

**v4 says** (`v4:469-473`): for a row still `starting`, the reaper waits for the start call up to the start-resolution deadline. "A lost dispatch response (failed, **timed out** or silent): the reaper looks for the worker by token ... Not found on a reachable host: `NEVER_STARTED`." The deadline must cover "the ssh connect timeout and the settle time (`launch_fleet_manual.sh:393,405`)".

**The ordering that breaks it.**
1. The rig dispatch is one `ssh -n -o BatchMode=yes -o ConnectTimeout=10` call, run in the background (`launch_fleet_manual.sh:393-414`). Its remote shell first does `${CACHE_PREP}mkdir -p ...`, then `nohup ... range_miner_worker.py ... &`, then sleeps the settle time.
2. `ConnectTimeout` bounds the TCP and SSH connect only. Authentication, remote shell start-up and `CACHE_PREP` are not bounded by it. On a rig under GPU-fault load, a slow sshd is the realistic case: two hosts went down under 8-GPU load on 2026-08-19 (project memory, `rig-ct100-four-cores-eight-gpus`).
3. The deadline passes with the ssh call still running. The reaper's token search, over a **second** ssh, runs before the first shell has reached `nohup`, finds nothing and records `NEVER_STARTED`.
4. The close report is written.
5. Killing the local ssh client does not stop the remote shell: `ssh -n` allocates no tty, so the remote side gets no SIGHUP. Seconds later the first shell starts the worker.
6. Under the starter's carry-forward (`v4:840`, "the complete nonce-bound sentinel ... before release") the worker prepares and warms its GPU first (WORKER:3050), then parks on the release sentinel for up to 900 s (`--release-deadline`, WORKER:2961; v4's own row `v4:538`).

**Effect.** The close report reads `NEVER_STARTED` while a worker holds a rig GPU for up to 15 minutes. This is the failure Q3a was raised to close, moved to the deadline boundary. A second matching problem: if the search matches the remote `bash -c '<script>'`, whose argv contains the token, it may kill the shell instead. Whether it does depends on the matching rule, and v4 does not give one.

**Fix (two sentences).** `NEVER_STARTED` only when the dispatch call has itself ended with the remote script's own pre-`nohup` failure status (the `RC_REMOTE_*` codes, defined at `launch_fleet_manual.sh:187-188, 235-236` and used at `:394-411`). A call still running at the deadline, or ended by a local timeout or kill, is `UNAVAILABLE: start unresolved by <time>`, whatever a search finds. Also say how the token search matches: by exact argv token, as in `gate12_cache_join_gate.py:19-33`. Add this arm to A21 (f): the start call is still blocked when the deadline passes, and the outcome must be `UNAVAILABLE`.

### G1 · GAP · A bound but unconfirmed worker is refused `trial_complete`, exits, and the cause is misnamed

- The end-frame loop sends to **every** entry of `fs_by_worker` (COORD:10706). That includes a worker that registered and was quarantined.
  - Today a quarantine can come from the cap check as well as the execution set: `status = "quarantined" if reason`, with `reason` from `admission_reason` or `cap_reason` (COORD:3961-3968).
  - v4 sends `trial_boundary` only after the quarantine check passes (`v4:356-357`), so that worker's admitted run stays empty.
- It then receives `trial_complete(seq 1, R1, ...)`. Row 4 fails (`run_id` is not its admitted run), so the frame is refused, "treated as `shutdown`" (`v4:215, 327`), and the worker exits.
- At `begin_trial()`, check 6 ("every worker in the table is alive", `v4:674`) fails. The close report says "a worker died between trials" (`v4:565`), not that the worker was quarantined at trial 1 and refused by design.
- Owner decision 3 requires the cause to be named.

**Needs a sentence:** in allocation mode, a connection that is bound but has no confirmed boundary gets `shutdown`, not `trial_complete`, at the end of the trial, and the allocation records it as quarantined, with the reason. Also say whether the trial goes ahead without a quarantined allocation worker, or whether the quarantine already ends the study at trial 1.

### G2 · GAP · No deadline for the ack after a re-registration in the middle of a trial

- `v4:380-381`: "no `boundary_ack` from an admitted worker within **the existing admission window** (COORD:417)" ends the study.
- That window is a trial-start window. A Defect A reconnect 200 s into a trial re-registers and is sent `trial_boundary` (`v4:356-357` applies to every registration). Measured from trial start, the window has already passed.
- Two readings, both bad:
  - it fails at once, so a reconnect the certified Defect A path would have recovered now ends the study;
  - it has no deadline, so the worker sits unconfirmed while its claimed stripe waits out the 300 s lease (COORD:626).

**Needs a sentence:** the ack deadline runs per connection, from the `trial_boundary` send, and has its value or a named measurement. A24 then needs a mid-trial arm.

### G3 · GAP · Step 2 closes the listener and then accepts its queue

`v4:489-496` (step 2), in order:
1. "Stop the listener: `shutdown(SHUT_RDWR)` then close."
2. Close the registered sockets.
3. "Connections still in the listener's queue are **accepted by the reaper itself**."

A closed listener cannot be accepted from. On Linux, closing a listening socket resets the connections in its queue. Section 9 (`v4:872-873`) says v4 does not rely on what the operating system does there, but step 2's order does exactly that.

Two races are also unspecified:
- The serve loop's own `accept` (COORD:9874) can take a socket after the reaper has walked the registry. The coordinator then adds that socket to the registry after the reaper's pass, and nothing closes it.
- The reaper and the serve loop accepting on the same listener at the same time.

The process reap in step 3 still ends those workers, so the effect is a lost courtesy frame and a socket left open, not a live worker. Hence GAP, not BREAK.

**Needs:** drain with non-blocking `accept` until `EAGAIN`, then shutdown and close; and a registry add made under the allocation lock that closes the socket at once when the state is `CLOSING`.

### G4 · GAP · Which waits happen under the allocation lock

- `begin_close` "runs under the allocation lock"; a later caller "joins the same reaper" (`v4:453-456`).
- The starter takes the same lock to check `OPEN` and add rows (`v4:464-466`). "On return" it updates its row (`v4:467`), which needs the lock too.
- The reaper "waits for the start call" (`v4:469`).

If a caller joins the reaper while holding the lock, or the reaper waits on a start while holding it, the starter cannot update its row. Every in-flight start then times out into B2's path, or the close deadlocks until the total deadline.

**Needs a sentence:** the lock is held only to change state and tables; every join and every wait happens outside it.

### G5 · GAP · Possibly a fourth reader-eviction site

v4 names three sites: EOF, read deadline and duplicate reject (`v4:667-672`; confirmed by `grep`: COORD:10095, 10226, 11666 are the only `reader_threads.pop` calls today).

v4 also adds a third close intent (`v4:705`; the test pin `tests/test_s172_attempt6_remediation.py:1165` holds two today), and the pair-check refusal now sits at the top of `_serve_register_frame` (`v4:268`). If that refusal closes the socket the way the duplicate path does (`_drop_conn` plus `reader_threads.pop`, COORD:11658-11666), it is a fourth eviction site that v4's list leaves out. A reader kept there and still alive would be seen by no join, which is Q5b again.

**Needs:** say what the refusal does to the socket and its reader, or state the rule as "every `reader_threads` removal in allocation mode moves the handle to `evicted_readers`". Add the refusal path to A26.

### G6 · GAP · Check 4 decides on a liveness snapshot taken at teardown

Check 4 reads the reader facts the coordinator "returns ... on the trial result" (`v4:666`). Those are taken at teardown, after joins of 1 s each (COORD:10724-10725). `begin_trial()` runs later, after Step 1's ingest and flush. Two ways it goes wrong:
- A reader alive at teardown and dead a moment later fails check 4 anyway and ends the study.
- The reverse cannot happen, so the snapshot is safe, but it is stale.

**Needs a sentence:** `begin_trial()` re-observes the handles (`is_alive()` on the kept objects, which the allocation can hold) rather than trusting the snapshot. If it does trust the snapshot, say so and accept the false stops.

### G7 · GAP · No `staging_dir` means the per-run write silently returns `None`

`_write_threshold_provenance` returns `None` with no error when `config.staging_dir` is empty (COORD:10825-10827). v4's allocation order (`v4:407-408`, `v4:721-724`) treats a write failure as `provenance_write_failed`, but does not say that "not configured" is a failure.

**Needs:** `open()` refuses an allocation with no `staging_dir`, or `None` counts as a write failure in allocation mode.

## 3. Nits

- **N1.** `boundary_ack`'s field list (`v4:169`) leaves out the envelope `worker_id`. The coordinator drops any frame whose `worker_id` is not the socket's bound id (COORD:11801-11806). An ack built with the default `""` (PROTO:63) would be dropped, and every admission would fail `boundary_unconfirmed`. Name the field.
- **N2.** A21 (i) asks for "a courtesy send stuck behind a held send lock". Under v4's own step 2 (`v4:494-496`), the reaper sends courtesy frames only on sockets it has just accepted itself, which no other thread holds. The arm cannot be built as written. Either retarget it (for example, a stuck remote command only) or say which socket's lock is held. The 4.3 row `v4:530` has the same point.
- **N3.** The primary cause is "the first of" a list whose first item is the trial's own terminal record (`v4:508-510`). If a cancel is followed by a terminal record from another class (for example, a lease-expiry loss written while the serve loop was stuck), say whether "first" means time order or list order. Otherwise a cancel can be reported as a worker loss.
- **N4.** `record_ingest` records the installed checkpoint's sequence and digest (`v4:657-659`). For a trial 1 with an empty tail and no earlier checkpoint, and on the `accumulator is None` branch (STEP1:1402), both are unset while `ok` is true. Say what is recorded.
- **N5.** COORD:1968-1975 and COORD:8806 (cited at `v4:311, 645`) are the ledger **writers** (`set_trial_commit_status`, `set_trial_commit_cleanup_status`). The read-back is `get_trial`. The anchors are right about the fields and point at the wrong side.
- **N6.** A reserved tuple that is never promoted or voided (the last trial ends normally, or Step 1 raises before `begin_trial()`) has no stated final state in the close report. Add `unpromoted at close`.
- **N7.** 8.2 step 2 (`v4:833`): the build starts "once Q1, Q3 and Q5 are settled (Beta R2 Q6)". Beta's reviews are not binding (CLAUDE.md). Under 16:33 and 16:58 the settling point is Michael's go after the R3 request. Say so.
- **N8.** Carried from v3, not from Beta R2. Step 1 installs no SIGTERM handler today (`grep` of STEP1, BAYES and `window_optimizer.py` finds none). The handler of `v4:433-434` changes Step 1's SIGTERM from "die" to "set an event". Say it is installed only when an allocation is open and restored at close, so the default route stays unchanged.
- **N9.** Defence in depth, optional. The worker has no rule refusing `stripe_assign` before its first `trial_boundary` on a session in allocation mode. v4 relies on the coordinator gate alone. One worker-side line would also cover the old-coordinator cell of the Q3 matrix (`v4:605`).

## 4. Anchor sample at `73e0f5d` (61 checked; all say what v4 says unless marked)

| Anchor | What is there | OK |
|---|---|---|
| COORD:417 | `DEFAULT_WORKER_ADMISSION_TIMEOUT = 180.0` | ✓ |
| COORD:626, 628-630 | `compute_lease_timeout = 300.0`; `phase5_abort_timeout: Optional[float] = None` | ✓ |
| COORD:1505-1523 | held reservations summed globally (`WHERE status='held'`, no run filter) | ✓ |
| COORD:1968-1975 | `set_trial_commit_status` (a writer) | ✓ (N5) |
| COORD:2049 | `INSERT OR REPLACE INTO workers` | ✓ |
| COORD:3973, 3983 | `conn = WorkerConnection(`; `self.connections[worker_id] = conn` (`register_worker`, called from `_serve_register` at 11714) | ✓ |
| COORD:4018-4020 | `get_stripe(run_id, stripe_id)` None, giving "unknown stripe" | ✓ |
| COORD:8593-8599 | hybrid reassignment, `schedule_pending_stripes(... exact_stripe_id)` | ✓ |
| COORD:8695 | `commit_event_id = f"{run_id}:commit"` | ✓ |
| COORD:8705-8710, 8718-8738 | `mark_trial_committed` before delivery; failed sink sets `failed` and returns, keeping reservations | ✓ |
| COORD:8806 | `set_trial_commit_cleanup_status(run_id, "done")` | ✓ (N5) |
| COORD:8832 | `submit_abort(...).result()` with no timeout | ✓ |
| COORD:8845-8847 | reservations retained on raise or timeout | ✓ |
| COORD:9158 | record carries `"run_id": run_id` | ✓ |
| COORD:9646 | `read_deadline = float(context.get("serve_read_deadline", 15.0))` local | ✓ |
| COORD:9648-9655 | `listen(max(8, expected_workers + 2))` only when `own_listen` | ✓ |
| COORD:9722-9723 | `_eligible()` over `wconn_by_worker`, not quarantined | ✓ |
| COORD:9729-9730 | `f"{run_id}__st{i}"` | ✓ |
| COORD:9874-9880, 9878 | `accept`; `cfs = MinerFramedSocket(csock)`; `fs_by_sock[csock]` | ✓ |
| COORD:9903 | `reader_threads[csock] = th` | ✓ |
| COORD:9936-9949 | admission drain calls `_serve_register_frame` | ✓ |
| COORD:10095, 10226, 11666 | the only three `reader_threads.pop` sites | ✓ (G5) |
| COORD:10106-10118 | message-path register calls `_serve_register_frame` | ✓ |
| COORD:10205-10227 | read-deadline scan inside the serve loop | ✓ |
| COORD:10257 | `eligible = _eligible()` | ✓ |
| COORD:10552, 10556 | the only call of `_dispatch_pending`; `context.get("trial_number", -1)` | ✓ |
| COORD:10593 | `process_lease_expiry(run_id, eligible)` | ✓ |
| COORD:10661-10667 | primary violation re-raised; abort failure logged | ✓ |
| COORD:10670 | `self.commit_trial(run_id)`; event dropped | ✓ |
| COORD:10706-10710 | end-frame loop over all `fs_by_worker` in `finally` | ✓ (G1) |
| COORD:10724-10725 | `th.join(timeout=1.0)` over `reader_threads` only | ✓ |
| COORD:10732-10738 | both executors `shutdown(wait=True)` | ✓ |
| COORD:10741-10745 | residual orphan fetch count, warning only | ✓ |
| COORD:10797-10799 | provenance built and written after teardown | ✓ |
| COORD:10816, 10828, 10834-10836 | dict on the result; basename `threshold_provenance.json`; `except OSError` returns `None` | ✓ (B1, G7) |
| COORD:11553-11557 | eviction guarded by `fs_by_worker.get(wid) is fs`; `self.connections.pop` | ✓ |
| COORD:11607-11611 | `rawsock.shutdown(SHUT_RDWR)` to wake the reader | ✓ |
| COORD:11620, 11673 | `_serve_register_frame`; `_serve_register` | ✓ |
| COORD:11718, 11720 | `worker_by_sock[rawsock] = ...`; `fs_by_worker[...] = fs_by_sock[rawsock]` | ✓ |
| COORD:11801-11806 | identity mismatch drops the frame | ✓ (N1) |
| COORD:12061-12097 | `_dispatch_pending`: no `_eligible`, `fs is None` test 12069-12071, record before send, `dispatched.add` inside the `try` | ✓ |
| COORD:12521 | `**kwargs` tail of `run_trial_miner` | ✓ |
| WORKER:1250-1252 | `_gpu_launch` | ✓ |
| WORKER:1277-1284 | lazy `_get_kernel(family)` | ✓ |
| WORKER:1616-1620 | `send_msg`, blocking `with self._send_lock:` | ✓ |
| WORKER:1790-1809 | budget read from `DEFAULT_WORKER_ADMISSION_TIMEOUT` | ✓ |
| WORKER:1918-1921 | "Cumulative, NOT per-episode" comment | ✓ |
| WORKER:2279-2280 | `create_connection` without a timeout | ✓ |
| WORKER:2634-2657 | `serve_forever` exit test | ✓ |
| WORKER:2718-2736 | `_abandon_assignment_no_replay` | ✓ |
| WORKER:2824-2845 | bounded connect, REGISTER residue, `settimeout(None)` | ✓ |
| WORKER:2961 | `--release-deadline` default 900.0 | ✓ (B2) |
| PROTO:62-72, 202-227, 263-265 | envelope defaults (`worker_id=""`), `asdict`; 8 types, unknown type raises `ValueError`, unknown keys filtered; `message_to_bytes` | ✓ |
| STEP1:762-768 | D6.1 non-fatal contract | ✓ |
| STEP1:783-787 | empty-tail return **before** the run-context check | ✓ |
| STEP1:795, 874, 887 | `_flush_failure_count += 1` on all three failure paths | ✓ |
| STEP1:845 | `_flush_sequence = _txn["checkpoint_sequence"]` after the transaction | ✓ |
| STEP1:900-909 | `_flush_pending_count` | ✓ |
| STEP1:1382-1409 | wall, `require_assembly` (1397), ingest (1400), forced flush | ✓ |
| STEP1:2179 | `_miner_result = run_trial_miner(` | ✓ |
| BAYES:117-151, 150 | `_record_checkpoint_durability`; `_CKPT_DURABLE_ATTR` | ✓ |
| `launch_fleet_manual.sh:393, 399-414` | `ConnectTimeout=10`; `nohup ... &`; settle sleep; pid printed; ssh backgrounded | ✓ (B2) |
| `gate12_launch.sh:406-428`; `gate12_cache_join_gate.py:19-33` | cache join; freeze with rc 97; NUL-split environ, exact argv token | ✓ |
| `sieve_gpu_worker.py:124-133`; `gate12_parity_gate.py:174-185` | module `_kernel_cache`; GOVERNED_FILES (no `miner/allocation.py`) | ✓ |
| tests: mp1 `:1407, :1440`; r1 `:2129, :2153`; phase2 `:122-124`; attempt6 `:1165`; admission_stall `:502`; defect_a `:1208` | pins as v4 describes (`_dispatch_pending` already declared; 8 types; two close intents; `{_serve_dispatch}`; A6 shutdown arm) | ✓ |
| `scripts/owner_land.py:86-87`; `agents/watcher_agent.py:3771-3780`; PWC:285, 1817-1822 | `miner/` hand-landed; SIGTERM, 1 s, SIGKILL; grace 15; kill and wait 10 | ✓ |
| DEFA:169-171, 322-325; D6.1:73-79; X-STEP1-RESUME R1:89; TODO:262, 330, 360; LEADS:507; X-CACHE-POLICY R2:96; OPDESIGN:332 | as cited | ✓ |

No anchor was found moved or wrong in substance. One anchor family points at the writer where the reader is meant (N5).

## 5. Owner decisions (option (b); 2026-12-11 07:28 items 1-4, re-read verbatim; D3; 16:33 and 16:58)

| Decision | v4 | Changed without saying so? |
|---|---|---|
| Option (b) | whole note | No |
| 1. Budget restarts after each completed trial; record the change and why | 3.5 (`v4:385-391`), Q7 (`v4:618-638`) | No silent change. v4 **interprets** "completed" as commit, delivery, clean-up **and per-run provenance** read back done, before Step 1's ingest and checkpoint (`v4:387-389`). v4 argues this; it does not put it to the owner (see 6, question B) |
| 2. Rig `per_trial`, 3080 Ti `keep`; L-7 as the reason | 6.1 | No |
| 3. Failed commit ends the study; dead worker not replaced; both name the cause | 3.4, 4.5 | No silent change. v4 adds **more** study-ending causes (provenance write, reserve, any of the seven checks, `boundary_unconfirmed`, a worker that missed a whole trial). All fail closed in the spirit of option A, but the owner has not seen the list as one item (6, question A). G1 shows one place where a cause would be misnamed, against "both name the cause" |
| 4. Own exchange after the queue; rig starter in the build order | 8.2 step 8 | No |
| D3: A6 gains the non-terminal `trial_complete`; `shutdown` keeps its meaning | `v4:695`, A6-TC1/2 | No. A refused `trial_complete` is handled as `shutdown` (`v4:215`), which keeps `shutdown`'s meaning |
| 16:33 order: verify, then v4, then attack, then R3 to Michael, then Beta; design only | `v4:29`, 8.2 step 1 | No. N7 is wording only |

## 6. Questions

**v4 asks one** (`v4:882-888`): does stopping the study, but not failing the trial, on an undurable checkpoint fit the D6.1 contract? The design default is stop, with a flag-selectable alternative offered. The question is well formed.

**Questions v4 should add to the one batch the owner asked for (16:58):**

- **A. The full list of study-ending causes.** Option A (decision 3) was ruled for "a failed commit" and "a worker that dies between trials". v4 also ends the study on:
  - a failed per-run provenance write;
  - a failed boundary reservation;
  - any of the seven between-trial checks (a held reservation, an undurable checkpoint, a live evicted reader, a changed listener);
  - a missing or wrong `boundary_ack`;
  - a worker that missed a whole trial.

  Does option A cover all of these for the first build, each naming its cause?
- **B. What "completed" means in decision 1.** v4 resets the budget when the coordinator has read back the commit, delivery, clean-up and per-run provenance as done. That is before Step 1 has ingested or checkpointed the trial. So a worker's budget can restart for a trial whose evidence Step 1 then refuses; the allocation then closes. Beta R2 Q1 proposed this order. It is still a reading of the owner's words, and he should confirm it.
- **C. When the CPU build may start** (N7). Is it Michael's go after the R3 request, rather than "once Q1, Q3, Q5 are settled" by Beta?

Before R3, B1 and B2 need a sentence each in the design (v5 or an erratum), and G1-G7 a sentence each. None of them needs an owner decision.

## Limits

This is a design attack. It makes no speed or hit-rate claim. Worker lifecycle, cancel timing, GPU and rig behaviour are **UNAVAILABLE** here. B1 is confirmed by a stub probe of the real record builder and writer. B2, G1-G7 and the nits are by reading v4 against the code at `73e0f5d`, because the code they concern is not built.

## Appendix · Probe B1 (`probe_q5c_roundtrip.py`, sha256 `88f1872877e57c8a1bc459af15f7c847f5fe7d1f6bc8d0deba991ee8e8b11cf4`)

```python
"""s338a probe Q5c(4): does the parsed per-run provenance file equal the
in-memory threshold_provenance dict that serve_trial puts on the trial result
(COORD:10797, 10816)? Real threshold_provenance + real _write_threshold_provenance,
stub self. CPU-only, no sockets, no GPU."""
import sys, os, json, types, hashlib
sys.path.insert(0, sys.argv[1])
from miner.range_miner_coordinator import RangeMinerCoordinator as RMC
staging = sys.argv[2]
recs = [{"phase": 1, "assigned": 0.25, "sub_effective": {0: 0.25}, "complete_effective": 0.25},
        {"phase": 2, "assigned": 0.3, "sub_effective": {0: 0.3}, "complete_effective": None}]
stub = types.SimpleNamespace(
    _current_assignment_records=lambda run_id: recs,
    ledger=types.SimpleNamespace(get_trial_context=lambda r: {}),
    config=types.SimpleNamespace(staging_dir=staging))
prov = RMC.threshold_provenance(stub, "R1", {"forward_threshold": 0.25, "reverse_threshold": 0.3}, validated=True)
print("in-memory payload keys:", list(prov["payload"].keys()), "types:", [type(k).__name__ for k in prov["payload"]])
path = RMC._write_threshold_provenance(stub, prov)
data = open(path, "rb").read()
print("file:", os.path.basename(path), "sha256:", hashlib.sha256(data).hexdigest()[:16])
parsed = json.loads(data)
print("parsed payload keys:", list(parsed["payload"].keys()))
print("parsed == in-memory dict:", parsed == prov)
canon = lambda o: json.dumps(o, indent=2, sort_keys=True).encode()
print("canonical bytes of in-memory == file bytes:", canon(prov) == data)
print("parsed == json round-trip of in-memory:", parsed == json.loads(json.dumps(prov)))
```

Run as `python3 -I probe_q5c_roundtrip.py <worktree> <scratch>/staging` in `~/venvs/torch`, rc 0. Output (sha256 `9c190dcbfb5f861043cc525ccefe71a00bbf1ac70d211cfd52017b996410b744`):

```text
in-memory payload keys: [1, 2] types: ['int', 'int']
file: threshold_provenance.json sha256: 5939411267df7a48
parsed payload keys: ['1', '2']
parsed == in-memory dict: False
canonical bytes of in-memory == file bytes: True
parsed == json round-trip of in-memory: True
```

Limit: the stub supplies the assignment records. The int phase key comes from the real builder (`phase = rec["phase"]`, COORD:9135; the ledger stores phase as an integer, `Dict[int, List[float]]` at COORD:9132; the ledger column is `phase INTEGER NOT NULL`, COORD:1230). Whether any live ledger returns phase as a string was not checked. If one did, the keys would already be strings and B1 would not occur on that path.
