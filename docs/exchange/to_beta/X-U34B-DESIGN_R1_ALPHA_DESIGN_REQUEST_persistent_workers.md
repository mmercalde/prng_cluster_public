# X-U34B-DESIGN R1 - Alpha design request: RANGE-MINER workers that stay up across trials (U-34 option (b))

## Prior record

**Searches run** (s195a on `9d17f3a`, repeated by s257a on `6ccc4f3`, no new governing document): `grep -rln` for `allocation_id`,
`allocation.token`, `trial_complete`, `persistent worker` and `phase5_abort_timeout` over `docs/PROJECT_FILE_CATALOG.md`,
`docs/TB_RULING_*` (which includes `TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `miner/`, `tests/`, the fact file and the selfplay
operating design; `grep -n 'U-34\|B37\|B104'` and `grep -n 'warm'` over the master list and leads; `grep -rln 'cumulative across all
episodes\|per-episode reset'` over `docs miner tests`. The full list is in the design note.

**Documents that decide the subject:**
- Owner, 2026-12-07 19:33 item 12: option (b) (row B37, `docs/TODO_CONSOLIDATED.md:246`).
- Owner, 2026-12-09: gate A6 gains a non-terminal `trial_complete` outcome; explicit `shutdown` keeps its meaning (D3,
  `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:332`).
- Owner, 2026-12-11 07:28: the four decisions quoted below
  (`/home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:302-318`).
- The job and its order: the operating design, `:318`. The backend owns worker lifecycle:
  `docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:175-191`.
- Your earlier positions: `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md:42-48` and
  `docs/exchange/from_beta/X-SELFPLAY-OPDESIGN_R1_BETA_REVIEW.md` (Q2, Q4).
- Certified behaviour: `docs/TFM_PROJECT_FACTS_SKILL.md` 2.27, 2.32, 2.40, 2.50 and `:1409-1412`.
- `docs/LEADS.md` L-7 (`:507`, tally `:590-592`), OPEN.

**Labels:**

| Item | Label |
|---|---|
| Option (b), the frame, the allocation id, token reap | ALREADY RECORDED |
| A fourth session outcome in gate A6 | CHANGES A RULING, accepted by the owner 2026-12-09 (D3) |
| The recovery budget restarts after a completed trial | CHANGES A RULING, decided by the owner 2026-12-11 07:28 |
| Kernel rule, failed commit, dead worker, rig starter in the order | ALREADY RECORDED (same owner entry) |
| Token check before the worker id is bound; busy worker in a committed hybrid trial; the delivery error text is recorded nowhere | NEW |

**Not searched:** the rigs, ser8 archives, the private repository, host run logs, Optuna and CuPy internals.

## The owner's decisions, word for word (2026-12-11 07:28)

```
Persistent workers: yes to all four.
1. The 180-second recovery budget restarts after each completed trial.
   Record that this changes the certified cumulative rule, and why.
2. Rig workers recompile kernels every trial; the 3080 Ti keeps its
   kernels. Record the 4-of-4 warm / 0-of-8 cold fault lead as the
   reason.
3. First build: a failed commit ends the study, and a worker that dies
   between trials is not replaced. Both name the cause.
4. Send the design note to Beta as its own exchange, after the current
   queue. Include the rig starter in the build order.
```

These are decided. We ask whether the design carries them out soundly. If you see a problem with one, please say so; it goes to him.

**What changes a certified rule.** Two things.
1. *The recovery budget.* `docs/TFM_PROJECT_FACTS_SKILL.md:1883-1884` (2.32 section 14) says "positive-finite, cumulative across all
   episodes", because a per-episode reset would bring back the worker that never dies. The new rule: the budget restarts only on a
   `trial_complete` frame with the worker's own allocation id and a run id it has not seen. Why (the lead's note, not the owner's
   words): without it a healthy worker in a long study leaves once its small losses add up to 180 s; an orphan or a refused duplicate
   never receives that frame. Between two completed trials the budget is still cumulative, and 180 s is not redefined.
2. *Gate A6.* A fourth session outcome is added; its existing arms stay byte-identical.

**Parked, not asked.** Your selfplay Q3 thread (how long TFM may wait for a hand-back, and who holds the resource claim) stays parked by
the owner, 2026-12-09 13:49 (row B104, `docs/TODO_CONSOLIDATED.md:314`). **Nothing here depends on it.** The note designs the cancel and
reap mechanism only.

## Request

- Date 2026-12-11. From Team Alpha to Team Beta. Thread `X-U34B-DESIGN`, round 1.
- **Review class: DESIGN review, before any code.** Nothing is built. The code comes back to you before commit, because it is
  coordinator, worker and launch-path code.
- **Base commit:** `6ccc4f3` (the commit the design's anchors were read against).
- **Files under review** (read-only for you), all in `docs/drafts/selfplay_u34_20261210/`:

| File | sha256 |
|---|---|
| `DESIGN_NOTE_U34B_v2.md`, the design | `da0c6cb3f49c8b2aa6e89cf4311038c2e6d2c20282ad7fc9c3460747ee84b8d2` |
| `probe_held_listener_and_quarantine_s195a.py.txt` | `d8533f63fabb809cde07570421fba0412c0eb99500a10c7c65280bde9d774098` |
| `probe_output_s195a.txt` | `686e5f1641b51de584ac586ec7867eacf5aa4e22284ec074969f0f28b28789b0` |
| `PARTB_S7_PWC_INVESTIGATION_s180d.md`, the PWC investigation you asked for first | `c59b018975be22cabe4c7f2c5c325d9fb2c7d301b4ab4351eaaf08b2591ca137` |
| `probe_busy_worker_at_teardown.py.txt` | `bf0ba51061d275c44632c835add20a7534dc562ea94fcf7a4ea17defda282007` |
| `probe_output.txt` | `0ad5c8f8081a18316d0df519bba86a3d43e4da9407f4454ab9c8fb9790664e61` |

- **Source to check against:** `miner/range_miner_coordinator.py:1909-1975, 8689-8832, 9443-9760, 10560-10760, 11620-11790`;
  `miner/range_miner_worker.py:1790-1809, 1912-1922, 2262-2350, 2624-2925`; `miner/range_miner_protocol.py`;
  `window_optimizer_integration_final.py:1370-1400`; `tests/test_s172_defect_a_transport_recovery.py:1208-1335`.

**The design in short.** One allocation per Step 1 study, owned by the backend. It holds the listening socket open and starts
the workers once. Each trial still gets a new coordinator. A worker registers with an allocation id and a start number, and is
refused unless both are current. After a committed trial it gets `trial_complete`, drops its session and registers again.
After any other ending it gets `shutdown`, as today. Between trials everything must be clean or there is no next trial. Cancel
and reap use the same id. Without an allocation, behaviour is as today.

**What was run:** two CPU loopback probes, one run each, on `9d17f3a` (the miner files are the same bytes on `6ccc4f3`). (1) With the
socket held open for a 12 s gap, a worker with an 8 s recovery budget stayed alive and spent 1.0 s of it. (2) In the real
`_serve_register`, a worker refused by quarantine still holds its id, and the right worker is then rejected as a duplicate. The earlier
PWC investigation has its own probe, listed above.
**What was only read:** everything else. No GPU, no rig, no second trial on a surviving worker.
No hit rate is measured or claimed anywhere in this item, and no speed claim is made.

**The 14 questions of the PWC investigation, answered** (note section 5):

| # | Question | Answer | Still open |
|---|---|---|---|
| 1 | Who owns the pool, for how long | one allocation per Step 1 study, in the backend; Step 1 only opens and closes it | - |
| 2 | Trial-complete signal; the busy worker | a new frame after a commit; a busy worker loses the socket and ends in the same queue | read, not run (A6-TC3) |
| 3 | Mixed versions | extra fields are dropped; a worker without a token is refused by an allocation, so it never gets the new frame | - |
| 4 | Binding to the allocation | id and start number checked at registration, before the worker id is bound; execution-set check unchanged | - |
| 5 | Old and new worker, same id | the one with the current pair wins, in either order | - |
| 6 | Between trials | registers at once and waits in the held socket's queue; a separate idle timer | idle limit (M3) |
| 7 | Recovery budget | **DECIDED:** restarts at a completed trial. CHANGES A RULING | no gate for the restart yet (Q1 below) |
| 8 | Worker dead between trials | **DECIDED:** not replaced in the first build; the study ends and the cause is named | - |
| 9 | Clean before trial 2 | committed, clean-up `done`, zero reservations across all runs, executors closed, same socket, all workers alive | clearing old leftovers |
| 10 | Every exit reaches the reap | yes, or a named backstop | M1, M2, M4 |
| 11 | Release confirmed | close report: processes gone, socket closed, zero reservations | the claim itself: parked |
| 12 | Certified text that changes | gate A6 (new arms), section 14, some test pins; "long-lived" unchanged | - |
| 13 | Evidence per trial | provenance file per run id, with its sha256; the old name is still written | in this build or separate (Q7 below) |
| 14 | Measured before a speed claim | process starts, kernel launches per trial, idle time, work per hour, memory | M3, M5 |

**Allowed answers:** `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.
There is no code yet, so please read `LIVE` as: built as written, this would cause a wrong result in a realistic run here.

## Questions (seven)

**Q1. What must be proven before the CPU-loopback build starts, and what must the build itself prove?** (note 8.1, section 9.) Is there anything you want
shown before any code is written? Do the gates and their mutants prove what they claim, and is one missing? One gap we know of: A14
shows that the gap between trials costs no budget, but no gate drives the restart itself. We would add one: the budget restarts on a
`trial_complete` with the worker's own allocation id and a new run id; it does not restart on a repeated run id, on another
allocation's id, or on a plain reconnect. Is that enough to show that no worker can live for ever?

**Q2. The token check, placed before the worker id is bound** (note 3.3, probe 2). Is a stale worker with a listed id kept out in every
arrival order? Does this check, with the unchanged execution-set check after it, meet your requirement of frozen membership *and*
allocation identity before assignment? Is there a route around it?

**Q3. The busy worker in a committed hybrid trial** (note 3.1, 3.2). Does it always end idle, with no old result able to reach the next
trial? This was read, not run; is gate A6-TC3 the right proof? Is it sound to send `trial_complete` only after a commit and `shutdown`
after everything else? One case the note does not settle: the ledger says `committed` but delivery failed. No trial 2 follows either
way. Which frame should the worker get?

**Q4. The kernel rule on the rigs** (note 6.1). Decided: recompile every trial on the rigs, keep on the 3080 Ti, because of L-7 (warm
4 of 4 faulted, cold 0 of 8; a lead, still open). Not verified: that forgetting the kernel and changing the cache folder inside a
running process really recreates a cold start. A one-card check comes first. Is that check enough before a rig run, what should it
show, and what should the first rig run record?

**Q5. The build order with the rig starter** (note 8.2, 4.5). The rig starter (step 8) is built, attacked and reviewed by you after the
one-card run and before the fleet measurement. Is that the right place? What must it carry over from the operator script, and what must
it be able to report about a dead rig worker so that the cause can be named?

**Q6. Cancel, reap and the named cause** (note section 4, 3.4). Do all exit paths reach a close report or a named backstop? Is it right
that the reap does not wait for a hung abort, and that the staging space is then reported as still held? The unmeasured bounds are named
M1 to M4 and have no numbers. Is one missing? For a failed commit, is the ledger's terminal record plus the delivery error text the
right cause to name, and are A17 and A22 enough?

**Q7. Certified behaviour** (note section 7; Q9, Q12 and Q13 in section 5). Is anything certified changed that the note does not list?
Is the between-trial check complete, and is it right never to release a retained reservation to make room? Do you agree that
"long-lived" in `docs/PHASE7_PREREQUISITES.md:34-39` describes the run and not the worker process, and that one release barrier per study
satisfies its rule? Should the per-run provenance file be part of this build or separate?
