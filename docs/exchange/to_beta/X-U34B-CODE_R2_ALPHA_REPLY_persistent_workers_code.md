# X-U34B-CODE R2 - Alpha reply: fix round 3 (s407a) and its attack (s408a), CODE review before commit (U-34 option (b); row B37)

## Prior record

**Thread check.** This continues X-U34B-CODE. R1 request: `docs/exchange/to_beta/X-U34B-CODE_R1_ALPHA_REVIEW_REQUEST_persistent_workers_code.md`. Your R1 review: `docs/exchange/from_beta/X-U34B-CODE_R1_BETA_REVIEW.md` (Q2, Q3, Q4, Q6, Q9 OBJECTION LIVE; "I would hold this package before commit"; "no independent hold on the existing switch-off route").

**Searches run.** The R1 request's searches stand (main `5250961`, 2026-12-16). Added since, each with its own Prior record that I read: `VERIFY_BETA_s405a.md` and `VERIFY_BETA_s406a.md` (your R1 claims checked one by one: 16 claims, all REAL, each with a strict-xfail test), `READY_s407a.md` (searches at lines 11-25), `ATTACK_s408a.md` (searches at lines 11-25). Lead, 2026-12-18, VM101: definition digests of `miner/range_miner_coordinator.py` commit by commit since `7b9184a` (only `80d2bb4` and `00e2ee7` touched it), and an AST comparison of the s407a tree against `7b9184a` and against `5250961`.

**Documents that decide or record the subject (added since R1)**

| Document | What it settles |
|---|---|
| Owner, 2026-12-16 2:34 PM | Eight items are fixed now (Q6a, Q6b, F4, Q3b, F2a, F2b, Q2c, Q2b). Q2a, Q3a, Q4a, Q4b, Q4c, F3 (both arms) and F5 go to a row "before U-34 is switched on" and stay strict xfail. Fix round 3 is the last: no fourth round |
| Owner, 2026-12-18 8:30 PM | Q3b, F4 and Q2b accepted as built. F4's late-cancel case (a cancel trigger arriving after the final snapshot stays in memory only) is a stated limit |
| Owner, 2026-12-18 9:34 PM | The s408a rulings in the "Known" section below. SR-1: main's own miss is fixed first as a test-only landing (row B171), and U-34's landing then adds its own provenance |
| `docs/TB_RULING_FIELD6_IMPLEMENTATION.md` section 2 (SR-1) | Unchanged |

**Labels**

| Item | Label |
|---|---|
| Your R1 objections and the owner's split of them (fix now / before switch-on) | ALREADY RECORDED |
| The s407a code (eight fixes) | NEW |
| Every s408a finding, 1 to 17 | ALREADY RECORDED: known, ruled, listed below. Please do not spend the review on them |

No CHANGES A RULING item. **Not searched:** the rig hosts, SER8 archives, the private repository, project files outside the repository.

## Request

- **Review class:** BEFORE COMMIT. Coordinator, worker and protocol code, and Step 1 code on the launch path that WATCHER runs.
- **Base commit of the tree you read:** `5250961f3a962200a52f982b7deb94511bf81078`. Main is now `59256bd` (B160, Step 1 run identity, landed 2026-12-18). The package has not been refitted onto `59256bd` yet: one hunk in `window_optimizer_integration_final.py` will move, as the R1 request said. If the refit changes more than context it comes back to you.
- **Where the work is:** `/home/michael/tfm_worktrees/u34-r2-20261218`: a clone of main with no remote, detached at `5250961`, with `package_s407a.diff` applied (it is cumulative: it contains s403a's round and s407a's) and the attack's files copied in. Nothing is committed there. Read it there; do not write to it or to the main tree.
- **Files under review (sha256, that tree):**
  - `miner/allocation.py` (2,398 lines) `2e5c9ea2084b696c13b9b09213e2b89c2f1389587bf1455895e5f911cf344ff0`
  - `window_optimizer_integration_final.py` `6452ea3dddc827b6b921a51f0456154783368552b7dac4e870cc78d941e147c8`
  - `miner/range_miner_coordinator.py` `91695857e91c3587dcd622aebf9a1a79a1a87ad28540bd06f4c37e0057d8d807` (byte-identical to R1)
  - `miner/range_miner_protocol.py` `3e0a666ff00107ae7178ae6f271ecf5b3a13617bc9474dcecdf9364df1808e66` (byte-identical to R1)
  - `miner/range_miner_worker.py` `3f0a9eeab41a4cb62fcc9bd85d55ee1ab2ce63aabad774327e9d6520792ec6fc` (byte-identical to R1)
  - `tests/test_u34b_allocation.py` `cc51b67d2837a348d43c8bdd8a44130929e0a951c82a4066e9a99a993064d564`
  - `tests/test_u34b_fix3_s407a.py` (new) `0e11b406bb9da193c40b333b514c45373f08e25d1d6c8c6fa85e5e0408b2e701`
  - `tests/verify_s405a/test_verify_s405a.py` `9d69152fcc73e1d1de61ec3b311442038bf7b46c22d00353f2892a969cbca030`
  - `tests/verify_s406a/test_verify_s406a.py` `0db84763d64558640a607782d68d130fe728caf6ba01c2b3742fb6260e516a0a`
  - `tests/attack_s408a/test_attack_s408a.py` `ad03153bdad4639969824fa6e9f5cbbbbe55ec30318710add0511d2b848c476c`
- **Records**, in `docs/drafts/selfplay_u34_20261210/` of that tree: `READY_s407a.md` (`a516c092541557e62fe8c6242a8f844d350097013c875cfd5ce05b5a396fb9f2`; its anchors are lines of this tree), `ATTACK_s408a.md` (`fdd212bde8aeb4b391de58dfb68a07381e34befd43cb1821394d7b93908e1c0d`), `VERIFY_BETA_s405a.md`, `VERIFY_BETA_s406a.md`, `EVIDENCE_s407a_*`.
- **Who wrote what:** fix round 3 by s407a. The checks of your R1 claims by s405a and s406a, and the attack by s408a; none of the three wrote the code.

## What changed since R1 (READY_s407a sections 1 to 8)

1. **Q6a** - a retried kernel failure is kept in one study-wide list that every record version and the close report carry.
2. **Q6b** - the failure is handed to the allocation at the ack, so a trial that raises keeps it.
3. **F4** - the reaper sets CLOSED, takes the final snapshot under the lock, waits for it with the time left, and only then queues the close report; the report says whether the final version landed.
4. **Q3b** - a cancel during `open()` before the listener is published makes `open()` refuse and dispose of the listener.
5. **F2a** - every refused `open()` unwinds fully (SIGTERM handler restored).
6. **F2b** - a failed worker start fails the open.
7. **Q2c** - cause order at the stage cutoff.
8. **Q2b** - text and the reported number only (a rename; no bound added).

The coordinator, the worker and the protocol did not change in this round.

## Known: s408a's findings and what the owner ruled (2026-12-18). Not for review

Lead reruns: the attack file gives 1 passed, 5 xfailed in three runs; with `--runxfail` the 5 fail; the six mutants survive 6 of 6; the F4 race probe gave 0 of 500 at the default switch interval and 1 of 300 at 1e-6.

| s408a item | What it is | Ruling |
|---|---|---|
| 1 BREAK (F4) | A record version snapshotted before the final CLOSED version can land after it | Row "before U-34 is switched on" (B169), strict-xfail test |
| 2 BREAK (F2a) | `KeyboardInterrupt` / `SystemExit` during `open()` leaves the allocation half open | B169 |
| 3 BREAK (Q3b) | The same, after the listener is published: it stays bound and accepting | B169 |
| 4 GAP (F2a) | A storage failure at the record folder, before the `try`, leaves the object OPEN with no record and no cause | B169 |
| 5 GAP (Q6) | A retried kernel failure whose ack arrives after the reaper's final snapshot reaches no file | B169, its own line. It is not B168's "study ends" case: there no ack exists |
| 6 GAP (Q2c) | A failed boundary send after the cutoff makes a shortage dated at the cutoff | B169, "intended reading to be ruled by the owner before the fix" |
| 7 GAP (tests) | Six mutants against the fixes survive the shipped tests | B169 |
| 8 GAP (tests) | The Q3b tests pass through garbage collection, not the fix | B169 |
| 9 GAP (SR-1) | `_dispatch_pending` and `run_trial_miner` are changed by U-34 and hidden under main's own undeclared names in `tests/test_s172_admission_stall.py` | Main's miss is fixed first (row B171: `validate_skip_delivery` added; `_dispatch_pending`, `build_stripe_assign_payload`, `run_trial_miner` changed; owner `00e2ee7`). U-34's landing then declares those two names plus its own three (`_serve_register_frame`, `serve_trial`, `_allocation_reserve_after_commit`) with U-34 as owner. That edit is not in the tree you read |
| 10, 17 NIT | Gate 22 lists the edited SR-1 file; G-SF-25 INCOMPLETE once under load | Statuses |
| 11 to 14 NIT | Report says `written: false` while the file holds CLOSED when the final version is late; no strict xfail pins `raises=`; nothing reports the Q2b number; one line of `_qualified_workers_at` never acts | B169 |
| 15 NIT | A few U-34 lines run with the switch off. One behaviour differs from main: a REGISTER carrying an `allocation_id` (only a U-34 worker sends one) is refused | Accepted as a stated limit in the U-34 record |
| 16 NIT | F2b: no break found | Nothing |

**Other stated limits, accepted by the owner:** L1, L2 and the F1 instant (R1); the three worker-log-only cases of a retried kernel failure (row B168); a cancel trigger arriving after the final snapshot stays in memory only (F4); a kill between the ack and the next record write leaves the Q6b entry in memory only.

**The plan this review serves.** U-34 lands switched off. Everything in B169 is fixed before it is switched on, and that work will come to you as its own round. The owner's condition for landing is that nothing reachable with the switch off is open.

## Evidence, with its limits

CPU only. No GPU, no rig, no real kernel: the kernel action is scripted. s407a's and s408a's runs are on `5250961` plus the package. Nothing has been run on `59256bd` yet; the landing proof is separate and has not started.

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence why), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1 - The switch-off route.** With `u34_allocation` absent or False, is every existing path unchanged on this tree, apart from the refusal of a REGISTER that carries an `allocation_id`? s408a's section 5 is the lead's basis. Is there any other difference from main that a run with the switch off can reach?

**Q2 - Q6a and Q6b (your R1 Q6).** Does the study-wide list close both loss paths you measured: the entry survives a later INGEST and the close, and survives a trial that raises after the carrying ack? Known and excluded: s408a item 5.

**Q3 - F4 (your R1 Q4).** Does the reaper's order (final snapshot under the lock, wait, then the report) remove the success marker that disagreed with the reaper's return? Known and excluded: s408a items 1 and 11, and the late-cancel limit.

**Q4 - Q3b, F2a, F2b (your R1 Q3 and Q9).** For an ordinary `Exception` and for a cancel during `open()`, does every refused open now unwind fully and dispose of the listener, and does a failed worker start fail the open? Known and excluded: `BaseException` (items 2, 3) and the storage failure before the `try` (item 4).

**Q5 - Q2c and Q2b (your R1 Q2).** Is the cause order at the stage cutoff now what v6 3.5 rows 1 to 4 say? Q2b is a rename and a reported number only: the pass limit you objected to (Q2a) is not fixed here and is in B169. Known and excluded: item 6.

**Q6 - Did round 3 break anything that R1 found sound?** Your R1 Q1, Q5 and Q7 were NO OBJECTION. Does anything in the s407a changes to `miner/allocation.py` or the one hunk in `window_optimizer_integration_final.py` change that?

**Q7 - The split.** Is anything now in B169 (Q2a, Q3a, Q4a, Q4b, Q4c, F3 both arms, F5, and s408a 1 to 8, 11 to 14) reachable with the switch off, so that it should hold a switched-off landing?

**Q8 - Anything else** that should hold this commit with the switch off, other than what is listed as known above.
