# X-U34B-CODE R1 - Alpha review request: CODE review before commit (U-34 option (b), RANGE-MINER workers that stay up across trials; row B37)

## Prior record

**Thread check.** No code thread on this subject. `ls docs/exchange/to_beta docs/exchange/from_beta | grep -i u34` lists only the design thread X-U34B-DESIGN R1 to R3. This request opens X-U34B-CODE.

**Searches run** (main at `5250961`, 2026-12-16, `grep -rlE`), each over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`:
- `U-34|U34B`: the master list, `docs/LEADS.md`, the X-U34B-DESIGN R1 to R3 requests and reviews, the X-SELFPLAY-OPDESIGN and X-SELFPLAY-ENGINE exchanges, `X-RUN07_R1`, `X-STEP1-RESUME_R1`, the ledger.
- `boundary_ack|dropped_after_accept|prior_kernel_action_failure|TrialBoundaryGate`: the master list and the X-U34B-DESIGN R2 and R3 requests. No hit for `dropped_after_accept` or `prior_kernel_action_failure` outside the package.
- Agent records read: `READY_s403a.md` in full; `ATTACK_s401a.md` sections 5, 7, 9, 10; `CHANGES_v5_1_to_v6.md` rows Q3, Q4a, Q4b.

**Documents that decide or record the subject**

| Document | What it settles |
|---|---|
| `docs/TODO_CONSOLIDATED.md` rows B37, B148 | U-34 open, option (b) chosen; recovery from the study-ending causes is a later row |
| `docs/exchange/from_beta/X-U34B-DESIGN_R3_BETA_REVIEW.md:41-46` | Your last positions: Q3 OBJECTION LIVE (a worker registering near the stage cutoff loses its ack window), Q4 OBJECTION LIVE (the reaper can stall on the first CLOSING write; an accepted socket awaiting registry insertion is outside its inventory) |
| `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v6.md` 3.5, 4.2 and `CHANGES_v5_1_to_v6.md` | The design answers to R3: the join rule, the record-writer thread, the accept fence |
| Owner, 2026-12-11 07:28 (row B37 note) | Recovery budget restarts per completed trial; rigs recompile per trial, the 3080 Ti keeps its kernels; first build: a failed commit ends the study and a dead worker is not replaced |
| Owner, 2026-12-16 12:18 PM | Fix round 2: F1 with a stated limit for the remaining instant, F2, F3, F5, N1, N2; L1 and L2 are limits; the retry-once at `trial_boundary` stays; a retried kernel failure is recorded in the coordinator's trial record with its cause |
| Owner, 2026-12-16 1:28 PM | A reconnecting worker counts as qualified at its new registration, the same rule as a first-time worker. The three cases where a retried kernel failure stays in the worker log only (worker replaced, study ends, ack ignored) are stated limits, with a new row to close them |
| `docs/TB_RULING_FIELD6_IMPLEMENTATION.md` section 2 (SR-1) | A coordinator change updates every affected historical `DECLARED_CHANGED` set, exactly, with provenance |

**Labels**

| Item | Label |
|---|---|
| Option (b), the owner's first-build answers, the R3 objections | ALREADY RECORDED |
| The code that carries them out, and the two fix rounds | NEW |
| The stated limits in the section below | NEW as measured or read results; the owner has accepted them as limits |
| Gate 22 red while the new test files count as changed; G-SCOPE red on main | ALREADY RECORDED (statuses) |

No CHANGES A RULING item. **Not searched:** the rig hosts, SER8 archives, the private repository, project files outside the repository.

## Request

- **Review class:** BEFORE COMMIT. Coordinator, worker and protocol code, and Step 1 code on the launch path that WATCHER runs.
- **Base commit:** `5250961f3a962200a52f982b7deb94511bf81078` (current main). The package was built and attacked on `c55b5bd`. Between the two, of the package's files only `window_optimizer_integration_final.py` changed on main (the d3 landing); the diff applies to `5250961` cleanly, with line offsets in that one file.
- **Where the work is:** `/home/michael/tfm_worktrees/u34-land-20261216`, a clone of `5250961` with no remote and the package applied, uncommitted. Read it there. `git diff` shows the seven changed files; the new files are untracked.
- **One thing that will move after your review.** B160 (Step 1 run identity) lands before this package. It touches the same file, and one hunk of this package (the three lines added at the top of the inner `optimize_window`, near `:3222` here) will be refitted to the new context. Nothing else in the package is affected. If the refit changes more than context, it comes back to you.
- **Files under review (sha256):**
  - `miner/allocation.py` (new, 2,223 lines) `97f80f7e0a325dfd2b135e26ee39c9a86eaa05be6b082dc04a0f9021f003730c`
  - `miner/range_miner_coordinator.py` `91695857e91c3587dcd622aebf9a1a79a1a87ad28540bd06f4c37e0057d8d807`
  - `miner/range_miner_protocol.py` `3e0a666ff00107ae7178ae6f271ecf5b3a13617bc9474dcecdf9364df1808e66`
  - `miner/range_miner_worker.py` `3f0a9eeab41a4cb62fcc9bd85d55ee1ab2ce63aabad774327e9d6520792ec6fc`
  - `window_optimizer_integration_final.py` `aa0eb73bb0c18a727807dca22e379cab1cd7b645708ecf67e404b64463d9c87a`
  - `tests/test_u34b_allocation.py` (new) `7969351058ea4d6328a1b205f9cd697e93af7c29965bf774790562723a5201b4`
  - `tests/test_u34b_worker.py` (new) `32c931de30bdcd6b091f1863ff1c4f7efe9ce9f03f7bc81cb692b1f8587de353`
  - `tests/test_u34b_step1.py` (new) `e4b1a7fc97621d29c93a8229cd3a647c0a671f09b4987555e244728f35e8324b`
  - `tests/attack_s385a/test_attack_s385a.py` (new) `9be55d6645b442ea79cde196c34471f78e4475085fc0c36b95c2855010856d46`
  - `tests/attack_s401a/test_attack_s401a.py` (new) `51623ec5194c38455c4c0629718ba2c00b3300111f6097afd000aa51442b451a`
  - `tests/test_s172_r1_drain_remedy.py` `ad42eb6aeb08e61d34a855223f152ab6f15f4ff61b92286a558fa93f4b0dffa6`
  - `tests/test_s172_mp1_drain_attribution.py` `b48ea848d8f4992ebd4deb61c1d187e219cfc694f6186a16b3e567963caa8522`
  - `tests/test_s172_phase4_coordinator.py` `c62563ac89412bba1861bd2e1299b8538dea9b07ef6cdd771e5cc36d7c9413aa`
- **Records**, in `docs/drafts/selfplay_u34_20261210/` of that tree: `DESIGN_NOTE_U34B_v6.md`, `CHANGES_v5_1_to_v6.md`, `READY_s398a.md`, `READY_s403a.md` (the last code round; its anchors are lines of the three `miner/` files above, which are byte-identical here), and the `EVIDENCE_*` files.
- **Who wrote what** (by the READY and ATTACK files in that folder): builds and fix rounds by s356a, s365a, s398a and s403a; attacks by s352a (the design), s385a and s401a, none of whom wrote the code. The owner ruled no third attack after s403a; the lead reran s403a's tests and mutants instead.

**What it is.** Allocation mode: one allocation per study keeps the RANGE-MINER workers up across trials, with a trial boundary that each connection must confirm, one close routine on a reaper thread, and records of each step. **It is off by default.** It is reached only when the Step 1 coordinator object carries `u34_allocation = True`; there is no CLI route yet (`window_optimizer_integration_final.py`, the block that opens at `:1320` in the diff).

**Evidence, with its limits.** CPU only. No GPU, no rig, no real kernel: the kernel action is scripted. Lead reruns on `c55b5bd` plus the package, 2026-12-16; nothing has been run on `5250961` yet (the landing proof is separate and has not started).

| Suite | Result |
|---|---|
| `tests/attack_s385a` | 6 passed |
| `tests/attack_s401a` | 11 passed, 1 xfailed (`test_1e`, limit L1) |
| `tests/test_u34b_allocation.py`, `test_u34b_worker.py`, `test_u34b_step1.py` | 42, 16 and 29 passed |
| `test_s172_r1_drain_remedy`, `test_s172_mp1_drain_attribution` (script form), base and package | 44/44 and 38/38 on both |
| `test_s172_phase4_coordinator` (script form) | 63/63 on base and with the new files untracked. With the new test files staged, Gate 22 is red (the known effect); not rerun by the lead in that form |
| Mutants (`EVIDENCE_s403a_mutants.py.txt`) | baseline 104 passed, 1 xfailed; 20 of 21 killed; MX4a survives (limit L2) |

Not rerun by the lead: the two-copies-at-once run of `test_u34b_step1.py` (s403a: 10 of 10 clean), and `tests/test_s172_admission_stall.py` (it runs in full in the landing proof).

**Stated limits (owner-accepted, 2026-12-16).**
- L1: an `empty` drain can expire an ack stamped within about 0.05 ms of its deadline (`test_1e` stays strict xfail).
- L2: the hand-off of the prepared folder from `_kernel_action_prepare` to `_kernel_action_run` is untested (mutant MX4a survives).
- F1 instant: between the close-report writer's re-read of the late flag (`miner/allocation.py:405-406`) and `job.done.set()` (`:355`), the reaper can return UNAVAILABLE while the file reads `landed_by_deadline`. Not measured.
- A retried kernel failure stays in the worker log only when (1) the worker process is replaced before the next boundary, (2) the study ends after the failing `trial_complete`, (3) the carrying ack is ignored by the gate or the connection drops after the worker's send. A new row closes these, case (1) first.
- `test_a25_close_routes_one_reaper_and_restores_sigterm` goes red under load (24 loops at once, 4 runs each: 24 of 96 red on `c55b5bd` plus the first package that holds the test; 20 of 96 on the final tree, by s403a). The test assumes its second `begin_close` lands while the reaper is still running. A test fix is a later row.

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence why), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1 - Off by default.** With `u34_allocation` absent or False, is every existing path unchanged: Step 1, the coordinator's `serve_trial`, the worker's one-trial life, and the protocol (every new message field has a default)?

**Q2 - Your R3 Q3, the join rule.** Does the code do what v6 3.5 says: the stage cutoff counts qualified registrations, each connection gets its own bounded ack window, lateness is decided by the frame's arrival stamp, and no connection's stamp expires another connection's window (`TrialBoundaryGate` in `miner/allocation.py`; the drain passes in `miner/range_miner_coordinator.py`)? Is your R3 Q3 objection closed?

**Q3 - Your R3 Q4, the close.** No file I/O under the allocation lock on the reaper's path to listener close, socket close and SIGTERM; one record-writer thread; the accept fence (state `OPEN`, one non-blocking accept, registry insert, all under the lock). Is your R3 Q4 objection closed, both halves?

**Q4 - The close report.** Three landings (`_settle_close_report`, `miner/allocation.py:394-414`) and the F1 instant above. Is the remaining instant fairly described, and is there another path by which the report can say `landed_by_deadline` after the reaper returned UNAVAILABLE?

**Q5 - An accepted connection that drops.** `note_drop` (`miner/allocation.py:1954-1976`) takes it out of the confirmed and qualified counts as `dropped_after_accept`. By the owner's ruling a worker that reconnects counts as qualified at its new registration, like a first-time worker. Does the code do exactly that, and can a dropped connection still be counted anywhere (cohort, dispatch, the cutoff reason)?

**Q6 - The kernel-action retry and its record.** A `kernel_action_failed` at `trial_complete` is retried once at the next `trial_boundary` and travels on the next `boundary_ack` as `prior_kernel_action_failure` into M7 and the allocation record (`miner/range_miner_worker.py:3200-3246`, `miner/allocation.py:1996-2034`, `:1114-1134`). Is there a fourth case, beyond the three stated, in which the failure reaches no record the coordinator keeps?

**Q7 - SR-1.** The coordinator changed (315 lines). Are the `DECLARED_CHANGED` sets in the three historical suites exact (no anchor moved, no subset logic), and does each added entry name U-34 as its owner?

**Q8 - The tests.** Does any test pass on a fact it does not check? Name any behaviour in Q2 to Q6 that no test or mutant would catch if it broke, beyond L2.

**Q9 - Anything else** that should hold this commit, with the switch off and with it on.
