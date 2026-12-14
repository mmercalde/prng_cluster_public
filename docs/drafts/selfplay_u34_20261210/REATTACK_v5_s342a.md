# s342a · Short re-attack of U-34 design note v5 (design only; written by someone other than v5's author)

## Prior record

**1. Searches run** (worktree `20261213-174021-s342a`, main `73e0f5d`, 2026-12-13). `/bin/grep -rl` (so `.json` is not skipped) over
`docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`:

| Term | Files hit |
|---|---|
| `s342a\|REATTACK_v5` | none |
| `boundary_ack_timeout` | none |
| `unconfirmed at trial end\|worker_quarantined` | none |
| `NEVER_STARTED` | none |
| `allow_nan` | `docs/TB_RULING_S177_KPI_GOVERNANCE.md`, `docs/PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md` (KPI event lines; unrelated, as v5 Prior record 0 already says) |
| `U-34` | `docs/TODO_CONSOLIDATED.md`; the X-U34B R1/R2 request and reviews; X-SELFPLAY-OPDESIGN R1, X-SELFPLAY-ENGINE R1, X-RUN07 R1 (context only) |

Also read: v5 sections 1, 2.2, 3.1, 3.3, 3.5, 3.6, 4.1, 4.2, 4.3, 4.5, 4.6, Q9, Q13, 6.1 (the N7 paragraph), 8.1 (A9d-A26), 8.2, 10;
`CHANGES_v4_to_v5.md` in full; `OWNER_QUESTIONS_v5.md` in full; `ATTACK_v4_s338a.md` in full. Code at `73e0f5d` at every anchor this report
cites.

**2. Documents that already decide or record the subject.**
- Option (b), decisions 1-4: owner 2026-12-11 07:28 (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:302-312`, git-ignored, not
  in this worktree; I used v5's and s338a's quotations, which agree). D3: `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:332`.
- Order of this round: owner 2026-12-13 16:33 and 16:58, as quoted by v5 Prior record 0 and s338a Prior record 2.
- The attack being re-checked: `ATTACK_v4_s338a.md` (this folder).
- D6.1: `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79`.

**3. Labels.** The s338a items are **ALREADY RECORDED** (s338a). The findings below marked R-n are **NEW** (raised here; the searches find
none of them). Nothing here **CHANGES A RULING**. R7 asks that an owner question be split; it does not change a decision.

**4. Not searched.** The rigs and hosts, ser8 archives, the private repository, project files outside the repository, the git-ignored
ruling files (not re-read), Optuna and CuPy internals.

## Record

- Copied unchanged into `docs/drafts/selfplay_u34_20261210/`: `DESIGN_NOTE_U34B_v5.md`, `CHANGES_v4_to_v5.md`, `OWNER_QUESTIONS_v5.md`
  (from the s341a worktree) and `ATTACK_v4_s338a.md` (from the s338a worktree). All match CHANGES' SHA256SUMS:
  - `DESIGN_NOTE_U34B_v5.md` `82b8179040cc749e7a82d987829fb23978b475ebf6b53aa1decbac33aa613aa9`, match.
  - `OWNER_QUESTIONS_v5.md` `03f4afe94a13617f827256e94848faa9edd6816c48e563609462ed802fe44c80`, match.
  - `ATTACK_v4_s338a.md` `1ef83234ee78bbdfa8ca794cd9444e8eea71978a5e67fdad435d539eb7d1ae2a`, match.
  - `CHANGES_v4_to_v5.md` above `## SHA256SUMS`: `2b9014b915dc88c1b4a944c9528c6c36c4b4fc94e4fb032ef42a288cdcd5805a`, match (whole file
    `aca5957c...f151fe`).
- One CPU-only stub probe (Appendix). `TMPDIR` was unset, so it ran in a sibling folder of the worktree,
  `.../worktrees/s342a_probe.OOY5/`, outside the tracked tree. Its text and output are copied below.
- No GPU, rig, network, worker or pipeline launch. No tracked file edited. No commit.
- `v5:N` = line N of `DESIGN_NOTE_U34B_v5.md`. Short names as v5: COORD, WORKER, PROTO, STEP1. LFM = `scripts/launch_fleet_manual.sh`.

## Summary

- **No BREAK.** Both s338a BREAKs are closed. B1's fixed check accepts a real record and refuses every wrong case I built (probe). B2's
  rule cannot record `NEVER_STARTED` while the dispatch shell can still reach `nohup`, and the exact-token rule cannot match the dispatch
  shell.
- s338a's 7 GAPs and 9 NITs: 16 CLOSED, 0 OPEN. G1 is CLOSED as a design item but opens R7 (an owner-question gap).
- **New: 1 GAP (R7), 6 NITs (R1-R6).** None needs a redesign; R7 needs owner question 2 split.

## 1. s338a items against v5

| Item | v5 text (quoted) | Verdict |
|---|---|---|
| **B1** BREAK | `v5:864-865` "(4) **[v5 B1: rewritten]** the parsed record equals the **JSON-normal form** of the `threshold_provenance` dict on the trial result, `json.loads(json.dumps(result_dict))`"; `v5:469` "written with `sort_keys=True` and `allow_nan=False`"; `v5:880-882` mutant and non-empty `payload` assertion | **CLOSED**, by probe (section 2). R1 is a NIT on the exception class |
| **B2** BREAK | `v5:170-171` "'Never started' only when the start call itself ended with a failure before the worker's launch line; a start call still running at the deadline is `UNAVAILABLE`"; table `v5:554-556`; matching rule `v5:558-566`; A21 (f) arms `v5:966` | **CLOSED** (section 3). R2, R3 are NITs |
| **G1** GAP | `v5:320-327` "At the end of the trial it gets **`shutdown`, not `trial_complete`** ... check 6 then finds a worker ... **and names the quarantine as the cause** (`worker_quarantined: <reason>`)"; `v5:474-478`; 4.5 row `v5:678`; Q9 item 6 `v5:806-808` | **CLOSED** as asked (cause named, trial goes ahead, study end stated). Opens R7 |
| **G2** GAP | `v5:433-439` "each connection's ack deadline starts when `trial_boundary` is sent on **that** connection ... `boundary_ack_timeout`, starting value 15 s ... final value from **M7**"; 4.3 row `v5:639`; A24 mid-trial arm | **CLOSED**. Its end-of-trial edge feeds R7 |
| **G3** GAP | `v5:584-599` (a) registry add "under the allocation lock ... An add made while the state is `CLOSING` is refused"; (b) "calls `accept` until it raises `BlockingIOError`"; (c) "**Then** `shutdown(SHUT_RDWR)` and close the listener"; (d) close the registry | **CLOSED**. Checked: the serve loop's `select` and `accept` already catch the errors a drained or closed listener gives (COORD:9867-9876, `except (OSError, ValueError)` and `except (socket.timeout, OSError)`). R4 is a NIT on what the loop does next |
| **G4** GAP | `v5:530-534` "The lock is held only to read or change the allocation's state and its tables ... Every join and every wait happens **outside** it" | **CLOSED** |
| **G5** GAP | `v5:316-318` "A refusal drops the socket the way the duplicate path does today ... a **fourth** reader-eviction site"; `v5:795-798` "**every** removal from `reader_threads` moves the handle to `evicted_readers`"; A26 "all four removal sites" | **CLOSED** |
| **G6** GAP | `v5:799-804` "Check 4 calls `is_alive()` on each kept object at `begin_trial()` ... the snapshot stays on the trial result as a record"; A26 arm | **CLOSED** |
| **G7** GAP | `v5:466-468` "in allocation mode that `None` is `provenance_write_failed`, not a skip. `open()` also refuses an allocation whose staging folder is not set" | **CLOSED**. R5 is a NIT on which value `open()` tests |
| **N1** | `v5:198` "**[v5 N1] the envelope `worker_id`, set to the worker's own id**" | **CLOSED** |
| **N2** | `v5:602-604` "Only the sockets the reaper accepted in (b), which no other thread has used, get a courtesy frame"; 4.3 row `v5:643` | **CLOSED** |
| **N3** | `v5:618-621` "**'First' means first in time, not first in this list:** ... set by the earliest offer and never overwritten" | **CLOSED** |
| **N4** | `v5:778-783` "`checkpoint_sequence: null`, `checkpoint_digest: null`, `pending: 0` and a `checkpoint_note` of `no_checkpoint_yet` or `no_accumulator`"; A15 arms | **CLOSED** |
| **N5** | `v5:358`, `v5:761` "read back with `get_trial` (COORD:1816-1821) **[v5 N5]**; the writers are COORD:1968-1975 and 8806" | **CLOSED** |
| **N6** | `v5:362` "**[v5 N6] Unpromoted at close** ... marks it `unpromoted_at_close`, with the trigger"; A25 arm | **CLOSED** |
| **N7** | 8.2 step 2 (`v5:979`) "**Michael's go**, after the R3 request ... Beta's R3 review informs it and does not gate it"; `v5:922-923` | **CLOSED** |
| **N8** | `v5:502-505` "The handler is installed by `open()` only, keeping the previous handler, and `close()` restores that previous handler"; A25 arm | **CLOSED** |
| **N9** | `v5:266-271` "the worker does not compute: it logs cause `stripe_before_boundary`, drops the frame and ends as on `shutdown`"; A9d arm | **CLOSED** |
| s338a section 6, A, B, C | `OWNER_QUESTIONS_v5.md` questions 2, 3, 4 | **CLOSED** as questions; R7 on question 2's framing |

## 2. B1 re-run against v5's chosen comparison (probe)

Real `threshold_provenance` (COORD:9106) and real `_write_threshold_provenance` (COORD:10821) at `73e0f5d`, stub `self`. The v5 per-run
writer is not built. Its bytes are emulated as the real writer's bytes (`indent=2, sort_keys=True`, COORD:10832) copied to
`threshold_provenance_<run_id>.json`. The sha256 is taken from the bytes read back, as v5 says (`v5:466`). v5's checks (1)-(5) are coded
exactly as `v5:861-865` states them.

| Case | Result | Expected by v5 |
|---|---|---|
| a. real record, right run (payload keys in memory `[1, 2]`, non-empty) | ACCEPT | accept |
| b. real record, wrong trial run id | REFUSE at (3) | refuse |
| c1. one byte changed on disk after the sha was taken | REFUSE at (1) | refuse |
| c2. one byte changed **before** the read-back (sha on the result is of the changed bytes) | REFUSE at (4) | refuse; this is the case only (4) catches |
| c3. whitespace-only change, sha of the changed bytes | ACCEPT | accept (content equal; (1) binds the bytes decided on) |
| d1. another run's valid file at this run's path, this run's sha | REFUSE at (1) | refuse |
| d2. another run's valid file **and its sha** on this run's result | REFUSE at (3) | refuse |
| d3. another run's whole result given to this trial | REFUSE at (3) | refuse |
| mutant: (4) against the raw int-keyed dict | REFUSE at (4) on the real record | the mutant must fail, and it does |

So v5's check accepts a real record and refuses a wrong run id, a changed byte and another run's valid record. The mutant v5 adds to A13
and A15 is detectable.

**R1 · NIT · `allow_nan=False` raises `ValueError`, and the writer catches only `OSError`.** The probe shows `json.dumps(...,
allow_nan=False)` on a NaN raises `ValueError`, not an `OSError`. Today's writer catches only `OSError` (COORD:10834). Today's writer
with the default `allow_nan` writes `NaN` without error (probe case n2). v5 says "a non-finite value is a write failure" (`v5:469`) but
not which exceptions the per-run writer turns into `provenance_write_failed`. If the build keeps `except OSError`, a `ValueError` escapes
`serve_trial` after `commit_trial` (COORD:10670). The end frame then comes from the `finally` (COORD:10706) and the study ends on an unnamed
exception. That breaks "both name the cause" for this one input. **Needs:** one clause naming `OSError`, `ValueError` and `TypeError` as
`provenance_write_failed`, and an A22 arm that injects a NaN threshold. How likely is a non-finite threshold? Not measured. The values
come from the ledger and from `float(ctx[...])` (COORD:9154-9157).

## 3. B2: the ssh dispatch timeline (LFM:393-414) against v5's rule

The remote script runs in this order:
1. `CACHE_PREP` (per_run only). It can exit 14 (`cache_refuse`, LFM:195-200).
2. `mkdir -p ... || exit 11`.
3. `cd ... || exit 12`.
4. `nohup python .../range_miner_worker.py ... &`.
5. `sleep $REMOTE_LAUNCH_SETTLE` (default 2, LFM:230).
6. Settle check. A dead worker produces `[dispatch] worker failed during dispatch: exited $rc` and `exit $rc`, with 0 mapped to 13
   (LFM:404-410).
7. `CACHE_POST`. It can `kill` the worker and exit 15.
8. `[dispatch] started pid=...` and `exit 0`.

The whole remote script is one `ssh -n ...` argument. Stdout and stderr go to `$DISPATCH_LOG`, and the call runs in the background
(LFM:413).

**Can `NEVER_STARTED` be recorded while a worker can still start?** No. Under v5, `NEVER_STARTED` needs the ssh call to have **returned**
with 11, 12 or 14 and the dispatch log to have **no** `[dispatch]` line (`v5:554`, `v5:562-566`).
- ssh returns a remote status only after the remote command has exited. The remote shell runs steps 1-3 strictly before step 4 and has no
  other child, so an exit at 11, 12 or 14 from steps 1-3 means `nohup` never ran in that shell.
- A worker that ran and itself exited 11, 12 or 14 during the settle passes that code through step 6. Step 6 also writes a `[dispatch]`
  line, so the second condition rules it out. The worker's own exit codes do not collide in any case (WORKER:3062 `SystemExit`, 3079
  `return 0`, 3083 `sys.exit(main())`; a segfault reports 139, not 11).
- Every case that s338a's B2 timeline used gives `UNAVAILABLE`, never `NEVER_STARTED` (`v5:556`): the call still running at the deadline,
  a local timeout or kill (124, 137 and the like), and ssh's 255.
- A remote script that is killed by a signal before step 4 gives ssh 255 (an `exit-signal`), so it is also `UNAVAILABLE`. That is
  fail-closed.

**Can the token search kill the remote shell instead of the worker?** No, under the exact-token rule (`v5:558-566`).
- The dispatch shell's argv is `bash -c '<script>'`, and the ids sit inside one long token.
- The `&` subshell before exec is a copy of that shell with the same argv.
- Between `nohup`'s exec and its own exec of python, the argv is `nohup python .../range_miner_worker.py ... --allocation-id X
  --incarnation n`. That does match, but it is the same pid that becomes the worker, so a signal there reaches the worker.
- The rule's citation checks out: `scripts/gate12_cache_join_gate.py:22-23` ("adjacent tokens, no substring or prefix match").

Two residual points, both NIT:
- **R2 · NIT · The search can match itself or a wrapper.** Gate 12 applies its rule to one **known** pid from a record. v5 applies it as a
  **scan** of `/proc`. The rule says only "one argv token ends in `miner/range_miner_worker.py`", in any position. A search helper whose
  own argv carries `--allocation-id X --incarnation n` and the worker path (for example, as a pattern argument) matches itself. A
  `timeout`/`nice` wrapper around the worker matches too. **Needs:** the script token at argv[1] (after the interpreter), and the scan
  excludes its own pid and ancestors. A21 (f) gets an arm with a decoy process carrying the same tokens.
- **R3 · NIT · What follows an `UNAVAILABLE` start is unstated.** By reading LFM and WORKER:2961, a dispatch shell that reaches `nohup`
  after the close report starts a worker. That worker warms its GPU and parks up to 900 s on the release sentinel, or ends on its Defect A
  budget against the closed port. The report says `UNAVAILABLE`, so nothing is hidden. But v5 does not say whether the next `open()` (A12's
  orphan sweep) re-checks the `UNAVAILABLE` starts of an earlier **closed** record, or what the starter writes when its call returns after
  the report. A12 covers a parent SIGKILL, not this case. A late worker cannot join a new allocation: the pair check refuses another
  allocation id (3.3). So the only cost is GPU contention on that card.

## 4. Did the fixes open anything new?

**Owner decisions.**

| Decision | v5 | Changed without saying so? |
|---|---|---|
| Option (b) | whole note | No |
| 1. Budget restarts after each completed trial | `v5:441-450`; owner question 3 | No. The reading is now put to the owner |
| 2. Rig `per_trial`, 3080 Ti `keep` | 6.1; `kernel_action` checked on the ack (`v5:408-409`) | No |
| 3. Failed commit ends the study; dead worker not replaced; both name the cause | 3.4, 4.5; owner question 2 | No silent change. v5 adds causes and lists them (question 2). R1 is one input where a cause would go unnamed. R7 asks that two causes be split out |
| 4. Own exchange after the queue; rig starter in the build order | 8.2 step 8 | No |
| D3: non-terminal `trial_complete`; `shutdown` keeps its meaning | 3.6; N9's worker exit "ends as on `shutdown`" | No. N9 adds a worker-side exit; it does not change what `shutdown` means |

**New orderings and causes, checked.**
- G1 and G2 make the end frame per connection (`v5:474-478`). This is a new ordering dependency: the end frame now depends on ack state
  at teardown. See R7.
- G3 takes the allocation lock on the serve-loop thread at accept. The reaper takes no coordinator lock, and under G4 nothing waits while
  holding the allocation lock, so I found no lock-order cycle by reading. That holds as long as the build never calls into the coordinator
  while it holds the allocation lock. This is worth one line in the build brief, not a finding.
- **R4 · NIT · After (c), the serve loop loses its poll sleep.** COORD:9655 sets `settimeout(poll)` on the shared listener once per
  trial. After the reaper closes the listener (`v5:595`), `select.select([listen_sock], ...)` on the closed socket object raises
  `ValueError` at once (fileno -1). That is caught (COORD:9867-9871), and `readable = []`. So each loop pass no longer blocks for `poll`,
  and the serve loop spins until it sees the cancel or the trial ends. The socket object's fileno is -1, so there is no fd-reuse hazard.
  The only cost is CPU between the close and the loop's exit; the size of that window is M1. **Needs:** one sentence accepting it, or a
  `CLOSING` check in that branch.
- **R5 · NIT · `open()`'s staging check must use the resolver.** `run_trial_miner` resolves the staging folder each trial with
  `resolve_coordinator_staging_dir(staging_dir, miner_output_dir)` (COORD:12589). That function fails closed when neither is set
  (COORD:12181-12206), so the coordinator's `config.staging_dir` is never empty on Step 1's route, and G7's `None` branch is reachable only
  by another caller. If `open()` tests Step 1's raw `coordinator.staging_dir` (STEP1:2209), it refuses the legal alias case where only
  `miner_output_dir` is set (rule 2). **Needs:** `open()` calls the same resolver with the same two inputs.
- **R6 · NIT · The 15 s ack start value is not argued for a `per_trial` card.** v5 argues 15 s because the ack "needs no GPU work"
  (`v5:436-437`). Under `per_trial` the ack follows emptying the kernel table and making a new cache folder (6.1). On a rig that is a
  filesystem `mkdir` on a CT under load (L-7 context). M7 already measures it "per card type, in `keep` and `per_trial`" (`v5:1003`), so
  this is covered. Until then, a too-short value would end studies as `boundary_unconfirmed`, fail-closed and named.

**R7 · GAP · Owner question 2 bundles two study-ending causes that v5's fixes created, with no alternative and no per-cause reason.**
- *What v5 decides.* G1 and G2 make two new things end the study after the trial in which they happen (`v5:323-327`, `v5:476-478`):
  (i) a worker the allocation started that is quarantined at registration; (ii) a connection whose `trial_boundary` was sent but whose ack
  had not arrived when the trial ended, for example a Defect A reconnect in the last `boundary_ack_timeout` seconds of a trial. Question 2
  folds both into row 6 ("A worker is not alive at the next trial, for any reason") and recommends one blanket "yes".
- *Why each needs its own line.*
  - (i) A quarantine comes from the execution set or from `_validate_caps` (COORD:3961-3968). For a worker the allocation itself started,
    both are configuration facts, so by reading they repeat in every study. One misconfigured card would then end every study after trial
    1. Option (b) would fall back to per-launch cost plus allocation overhead, and the only sign would be the named cause in each close
    report.
  - Decision 3 forbids **replacing** a dead worker. It does not obviously forbid **continuing without** a worker that never held work.
    Trial 1 already ran without it (`v5:322`).
  - (ii) The worker reads frames in order, so it would process `trial_boundary` before a `trial_complete` sent on the same socket. Sending
    `trial_complete` there would not skip the boundary check, which is repeated at the next admission anyway (3.5). The `shutdown` choice
    is conservative, not required for safety.
- *What it costs.* Study length and allocation overhead, not hit rate directly. How many trials a study runs per allocation is what
  option (b) exists to raise.
- *Measurement that would settle it.* Count capability and execution-set quarantines per study in the existing miner run records, and
  count Defect A reconnects in the last 15 s of a trial in the serve-loop records.
- *Proposal.* Keep v5's rule as the default. Split question 2 row 6 into "died" / "quarantined at registration" / "unconfirmed at trial
  end". For the second and third, offer the alternative as a flag-selectable setting, off by default: for (i), retire the quarantined
  worker (reap it, record the reason) and continue with the confirmed cohort; for (ii), send `trial_complete` to a connection whose
  `trial_boundary` was sent, and leave the check to the next admission. Give the reason for the recommended answer on each.

## 5. OWNER_QUESTIONS_v5.md

| Question | Clear? | Recommendation and reason? | Comment |
|---|---|---|---|
| 1. Undurable checkpoint: stop the study, not fail the trial | yes | yes, both | Well formed; the alternative is offered as a flag, off by default |
| 2. (A) Option A covers every study-ending cause | yes; the 9-row table is complete against 4.5 | yes, one blanket recommendation | **R7**: row 6 mixes a death with two causes v5's own fixes created. Split them, each with its own reason and the flag-selectable alternative |
| 3. (B) "Completed" in decision 1 | yes | yes; the reason (the end frame goes out before Step 1 can ingest; a later refusal closes the allocation) holds by reading `v5:441-450` | none |
| 4. (C) When the CPU build starts | yes | yes | none |

**Anything v5 decides silently?**
- R7, as above. It appears in the table, but there is no separate question for it.
- N9's worker-side exit (`stripe_before_boundary`) adds a cause, and row 6 lists it. It is defence in depth with no effect on the default
  route (`v5:271`). No question is needed.
- The new `boundary_ack_timeout` setting (15 s start value) is a number for M7 to set, not an owner decision.

Nothing else found.

## Ratings

| Id | Rating | One line |
|---|---|---|
| s338a B1, B2 | CLOSED | Probe and timeline confirm the fixes |
| s338a G1-G7, N1-N9 | CLOSED | Quoted in section 1 |
| R7 | GAP | Owner question 2 row 6 bundles quarantine and unconfirmed-at-end with death; split them with the alternative as a flag |
| R1 | NIT | Name `ValueError`/`TypeError` as `provenance_write_failed` (probe: `allow_nan=False` raises `ValueError`; COORD:10834 catches `OSError` only) |
| R2 | NIT | Token scan: script token at argv[1], exclude own pid and ancestors; decoy arm in A21 (f) |
| R3 | NIT | Say what follows an `UNAVAILABLE` start after the report (next `open()` sweep, late starter return) |
| R4 | NIT | Closed listener makes the serve loop's `select` fail at once; accept the spin or check `CLOSING` |
| R5 | NIT | `open()` checks staging through `resolve_coordinator_staging_dir`, not the raw attribute |
| R6 | NIT | 15 s ack start value is unargued for `per_trial` on a rig; M7 covers it |

No BREAK. Before the R3 request goes to the owner, R7 needs question 2 split. R1-R6 need a sentence each in v5 or an erratum.

## Limits

Design re-attack only; no speed or hit-rate claim. B1 is checked by a stub probe of the real builder and writer, with v5's checks coded
from its text. The v5 per-run writer is not built, so its bytes are emulated. B2, G1-G7, N1-N9 and R2-R7 are by reading v5 against the code
at `73e0f5d`. Rig ssh behaviour (exit-signal to 255, sshd under load) is by reading OpenSSH's documented behaviour, not measured here.

## Appendix · Probe (`probe_v5_check4.py`, sha256 `ffa1d384f13d4733a11a96f2efe042bf18ab1a2966a5eb52893f726509259053`)

```python
"""s342a probe: v5 Q13 checks (1)-(5) against the REAL threshold_provenance and
the REAL _write_threshold_provenance at 73e0f5d. Stub self, CPU only, no sockets.
The v5 per-run writer is not built; its bytes are emulated as the real writer's
bytes copied to threshold_provenance_<run_id>.json, plus allow_nan=False."""
import sys, os, json, types, hashlib, shutil, math
sys.path.insert(0, sys.argv[1])
from miner.range_miner_coordinator import RangeMinerCoordinator as RMC
scratch = sys.argv[2]

def make(run_id, thr, staging):
    recs = [{"phase": 1, "assigned": thr, "sub_effective": {0: thr}, "complete_effective": thr},
            {"phase": 2, "assigned": thr + 0.05, "sub_effective": {0: thr + 0.05}, "complete_effective": None}]
    stub = types.SimpleNamespace(
        _current_assignment_records=lambda r: recs,
        ledger=types.SimpleNamespace(get_trial_context=lambda r: {}),
        config=types.SimpleNamespace(staging_dir=staging))
    prov = RMC.threshold_provenance(stub, run_id,
        {"forward_threshold": thr, "reverse_threshold": thr + 0.05}, validated=True)
    compat = RMC._write_threshold_provenance(stub, prov)          # real writer
    per_run = os.path.join(staging, f"threshold_provenance_{run_id}.json")
    shutil.copyfile(compat, per_run)                               # v5 per-run name, same bytes
    sha = hashlib.sha256(open(per_run, "rb").read()).hexdigest()   # v5: sha of bytes read back
    return {"run_id": run_id, "threshold_provenance": prov,
            "provenance_path": per_run, "provenance_sha256": sha}

def v5_check(result, trial_run_id, mutant_raw=False):
    data = open(result["provenance_path"], "rb").read()            # read once
    if hashlib.sha256(data).hexdigest() != result["provenance_sha256"]:
        return "REFUSE (1) sha"
    try:
        parsed = json.loads(data)
    except ValueError:
        return "REFUSE (2) parse"
    if parsed.get("run_id") != trial_run_id:
        return "REFUSE (3) run_id"
    rhs = result["threshold_provenance"] if mutant_raw else \
        json.loads(json.dumps(result["threshold_provenance"]))
    if parsed != rhs:
        return "REFUSE (4) record"
    if parsed.get("validated") is not True:
        return "REFUSE (5) validated"
    return "ACCEPT"

s1 = os.path.join(scratch, "R1"); s2 = os.path.join(scratch, "R2")
r1 = make("R1", 0.25, s1); r2 = make("R2", 0.40, s2)
print("payload keys in memory:", list(r1["threshold_provenance"]["payload"]), "non-empty:", bool(r1["threshold_provenance"]["payload"]))
print("a. real record, right run           :", v5_check(r1, "R1"))
print("b. real record, wrong trial run id  :", v5_check(r1, "R9"))
# c1: one byte changed on disk after the sha was taken
c1 = dict(r1, provenance_path=os.path.join(scratch, "c1.json"))
b = bytearray(open(r1["provenance_path"], "rb").read()); i = b.index(b"0.25"); b[i + 3] = ord("6")
open(c1["provenance_path"], "wb").write(bytes(b))
print("c1. byte changed after sha taken    :", v5_check(c1, "R1"))
# c2: byte changed before the read-back, so the sha on the result matches the changed bytes
c2 = dict(c1, provenance_sha256=hashlib.sha256(bytes(b)).hexdigest())
print("c2. byte changed, sha of changed    :", v5_check(c2, "R1"))
# c3: whitespace-only change, sha of changed bytes (content equal)
w = open(r1["provenance_path"], "rb").read().replace(b"\n", b"\n ", 1)
c3 = dict(r1, provenance_path=os.path.join(scratch, "c3.json"), provenance_sha256=hashlib.sha256(w).hexdigest())
open(c3["provenance_path"], "wb").write(w)
print("c3. whitespace only, sha of changed :", v5_check(c3, "R1"))
# d1: R2's valid file at R1's path, R1's sha on the result
d1 = dict(r1, provenance_path=r2["provenance_path"])
print("d1. other run's file, own sha       :", v5_check(d1, "R1"))
# d2: R2's valid file and its sha on R1's result (path/sha swapped at write)
d2 = dict(r1, provenance_path=r2["provenance_path"], provenance_sha256=r2["provenance_sha256"])
print("d2. other run's file + its sha      :", v5_check(d2, "R1"))
# d3: R2's whole result handed to trial R1
print("d3. other run's whole result        :", v5_check(r2, "R1"))
print("m.  mutant (4) vs raw int-keyed dict:", v5_check(r1, "R1", mutant_raw=True))
# n: non-finite value under allow_nan=False -- which exception class?
bad = json.loads(json.dumps(r1["threshold_provenance"])); bad["payload"]["1"] = [float("nan")]
try:
    json.dumps(bad, indent=2, sort_keys=True, allow_nan=False); print("n. allow_nan=False: no error")
except Exception as e:
    print("n. allow_nan=False raises:", type(e).__name__, "| isinstance OSError:", isinstance(e, OSError))
print("n2. real writer today on NaN (allow_nan default):", end=" ")
stub = types.SimpleNamespace(config=types.SimpleNamespace(staging_dir=os.path.join(scratch, "N")))
p = RMC._write_threshold_provenance(stub, bad); print("wrote", "NaN" in open(p).read())
```

Run as `python3 -I probe_v5_check4.py <worktree> <probe dir>/scratch` in `~/venvs/torch`, rc 0, stderr empty of errors. Output (sha256
`d6f36dc747a5eb1fa40ba9ae589c0600cd8e453e4eb7e3e54be9b667f648524a`):

```text
payload keys in memory: [1, 2] non-empty: True
a. real record, right run           : ACCEPT
b. real record, wrong trial run id  : REFUSE (3) run_id
c1. byte changed after sha taken    : REFUSE (1) sha
c2. byte changed, sha of changed    : REFUSE (4) record
c3. whitespace only, sha of changed : ACCEPT
d1. other run's file, own sha       : REFUSE (1) sha
d2. other run's file + its sha      : REFUSE (3) run_id
d3. other run's whole result        : REFUSE (3) run_id
m.  mutant (4) vs raw int-keyed dict: REFUSE (4) record
n. allow_nan=False raises: ValueError | isinstance OSError: False
n2. real writer today on NaN (allow_nan default): wrote True
```

Limit: the stub supplies the assignment records, as in s338a's probe. The int phase keys come from the real builder (COORD:9132-9135).
