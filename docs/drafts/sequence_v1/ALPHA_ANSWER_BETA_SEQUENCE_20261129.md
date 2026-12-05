# TEAM ALPHA → TEAM BETA · Development sequence and critical path: the facts

**Date:** 2026-11-29 · **Reference HEAD:** `e29271d` (main, same as Beta's request)
**Status:** DRAFT answer by a Team Alpha task agent. It has not been read by the lead or the owner. It holds facts
and points to records. It proposes nothing and changes no order. Where the record does not decide something, it
says **OWNER DECISION OPEN**. Where no record was found, it says **UNVERIFIED**.

**Lead corrections (2026-11-29 17:15 PST). Read by the lead. These supersede the text below where they differ.**

1. **Item 4c is stopped, not in flight.** Agent s12l was stopped at 16:59 with the owner's yes: VM101 ran out of memory (16.06 of 16 GiB). It is relaunched with fewer parallel test lanes after VM101 moves from 16 to 24 GB.
2. **4c before the first counted `on` run is an owner ruling**, not only the lead's rule: owner "ok- resolved", 2026-11-29, now recorded in `logs/e2e_session/OWNER_RULING_item4c_and_offon_20261129.txt:1`.
3. **Step 2 off-versus-on walk-forward: decided.** The owner delegated it to the lead (17:13). It is the **first acceptance case of the item 7 standing walk-forward gate**, not a separate run. `--step2-apply` stays default off until it passes; item 4 closes when it passes. Same file, `:2`. Owner decision 1 in section 10 is therefore closed.


How to read the five states used below:

- **Implemented** = code exists in a tree (main, or an agent worktree).
- **Beta-reviewed** = a Beta review file exists in `docs/exchange/from_beta/` and a row in `docs/exchange/LEDGER.md`.
  Beta's reviews are not binding (CLAUDE.md, opening paragraph).
- **Owner-accepted** = an owner yes in `logs/e2e_session/OWNER_*` or in the commit message. Michael alone commits
  (CLAUDE.md §1 rule 1), so a commit on main is also his landing.
- **Committed** = hash on main; "on origin and public" was read from this machine's remote-tracking refs
  (`git branch -r --contains <hash>` shows `origin/main` and `public/main`). The refs were not re-fetched.
- **Operationally validated** = a real run on the fleet (rigs and/or VM101 with real data). Suites, proofs and
  synthetic tests do not count here.

---

## Prior record

### 1. Searches run

All from worktree `/mnt/scratch/tfm_worktrees/sub/20261129-164639-s16a_beta_sequence` (main `e29271d`) unless a
path says otherwise. The main tree `/home/michael/distributed_prng_analysis` was read only.

```
ls logs/e2e_session/ | grep -E 'OWNER_(RULING|DIRECTION|GO|CORRECTION)'        # main tree; 38 files listed, 14 read in full
/bin/grep -rln -- '<k>' docs/ logs/   for k in R-22 D-23 G11 LL-16 G7 'standing walk-forward' 'item 7' 'item 5'
/bin/grep -rln -E 'R-22|D-23|LL-16|G11' <main>/logs/e2e_session/
/bin/grep -n -E 'R-22|D-23|G11|G7|G8|G9|LL-16|Phase 3A|F6|fold|card pack|practice stream|replay|item [4-7]|walk-forward' docs/TODO_CONSOLIDATED.md
/bin/grep -rln -E 'ORDER OF WORK|order of work|several tree models per card' docs/
/bin/grep -rn -i -E 'item 4c|stale c2|c2 baseline|off.versus.on|off vs on' docs/drafts docs/exchange docs/TODO_CONSOLIDATED.md <main>/logs/e2e_session
/bin/grep -rln -E '01_sieve_on|00_base' docs/ logs/e2e_session/
/bin/grep -rn -i 'practice stream' <main>/logs/e2e_session/*.txt docs/TODO_CONSOLIDATED.md docs/research/chapter14/
tail docs/exchange/LEDGER.md; cat docs/exchange/DEFERRED.md; ls -t docs/exchange/{from,to}_beta
git -C <main> status --short                                                    # 6 untracked exchange files
git log --oneline -40; git branch -r --contains <hash>                          # 15 hashes checked
find / -name 'TFM_SESSION_HANDOFF_*'                                            # repo copies only
```

The scope rule in CLAUDE.md ("Prior record first") names `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`,
`docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`.
These sit inside the `docs/` keyword searches above. They were not read one by one, because this answer reports
sequence and status, and the sequence lives in the owner records and the TODO.

Agent worktrees read (not landed, read only): `~/tfm_worktrees/sub/20261129-124707-s11l_gradefix5b` (grading fix 5),
`20261129-161452-s12l_item4c` (prompt only), `20261129-105544-s15a_plan_item6`, `…-s15b_plan_r22`,
`…-s15c_plan_outcomelog`, `20261128-163254-s10a_item4` (item 4 plan).

### 2. Documents that decide, authorise, schedule or record the subject

| Record | What it holds |
|---|---|
| `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:23` | the numbered to-do list, 1-8 (owner "please do", 2026-11-26 16:07) |
| same file `:24-26` | item 5 wording and scope (16:08-16:11) |
| same file `:29-30` | item 1b added after LL-8 (17:16) |
| `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:2` | the build order of 2026-11-28 16:14 |
| same file `:1`, `:3` | Beta's loop overview is the current architecture reference; "smallest version of each link" |
| `logs/e2e_session/OWNER_RULING_item3_scope_20261127.txt` | item 3 = lane 1; lane 3 moves to item 6; NN judged by item 7 |
| `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt` | Step 5 old vmap path must refuse until Phase 3A research repairs it |
| `logs/e2e_session/OWNER_DIRECTION_nn_card_packing_20261127.txt` | no new build; research first |
| `logs/e2e_session/OWNER_DIRECTION_step0_before_item6_20261128.txt` | Step 0 package A is the first piece of item 6 |
| `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt` | Step 0 design built as written; landing refresh rule |
| `logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt` | item 4 first version; NN settings are the next piece |
| `logs/e2e_session/OWNER_RULING_grading_link_20261128.txt` | W2 inside the grading link; earliest sealed pool counts |
| `logs/e2e_session/OWNER_RULINGS_pending_list_20261124.txt:8`, `:25` | practice streams Q1 yes, Q2-Q5 not asked; 01_sieve_on vs 00_base is the next walk-forward run |
| `logs/e2e_session/OWNER_RULING_ll78_plan_20261126.txt:2-5` | unit W builds the trigger only; the queue half waits for real why-reports |
| `docs/TODO_CONSOLIDATED.md:117-122, :133-134, :172` | selfplay NN built; Phase 3A next; Chapter 14 research after item 7; Step 0 landed and two switches |
| `docs/research/chapter14/TFM_CHAPTER14_RESEARCH_PROPOSAL_v2_0.md:33, :312, :320` | research only; prerequisites |
| `docs/exchange/LEDGER.md` (rows to X-ITEM4-STEP2 R2) | every Beta round cited below |

### 3. Labels

Every item in this answer is **ALREADY RECORDED** (cited where it appears). This answer is a status report, not a
finding. Two things are **NEW** as written text only: the item-by-item reconciliation table in §1 and the gap register in
§7. They restate records; they decide nothing. Nothing here **CHANGES A RULING**.

### 4. What was not searched

The Zeus host and Proxmox hosts, the rigs, ser8 archives, the private repository's other branches (only
`origin/step2-repair` was touched, to confirm `930fa8b` is a WIP snapshot), Claude project files that are not in the
repository (for example `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`,
`claude/NOTE_NN_CARD_PACKING_PLAN_20261127.md`, and the session handoffs after 2026-11-21), and chat with the owner
that was not written to `logs/e2e_session/`.

---

## 1. Current numbered development chain

### 1.0 Two numberings exist. Both are owner records.

**(A) The to-do list, 2026-11-26 16:07 PST.** Recorded by the lead on the owner's "please do"
(`logs/e2e_session/OWNER_RULING_next_work_20261126.txt:22-23`), quoted:

> "ORDER OF WORK as recorded on the owner's "please do": 1 LL-7 and LL-8 (in work); 2 unit W; 3 selfplay with the
> neural net; 4 Step 2 repair; 5 several tree models per card in Step 5, as memory permits (…); 6 loop wiring;
> 7 walk-forward comparison; 8 practice streams. Separate track: scraper (6-P2)."

Item 1b was added after LL-8 at 17:16 (`:29-30`): Step 6 refuses a neural net without its training scaler.

**(B) The build order, 2026-11-28 16:14 PST** (`logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:2`),
quoted:

> "Michael: yes to this order, as the fastest way to a running program: 1 Step 5 guard; 2 Step 0 repair; 3 item 4
> (Step 2 settings reach Steps 3 and 5); 4 NEW: Step 6 writes the pool and Chapter 13 grades it; 5 item 6 loop wiring;
> 6 item 7 widened to the standing walk-forward gate on back draws; item 5 (trees in parallel) after."

and at 16:28 (`:3`): "we cannot code every detail upfront; much will be learned as the code runs; the diagram is
editable. Build the smallest version of each link that makes the loop run, then let runs drive changes."

Order (B) took over the remaining items of list (A) after items 1, 1b, 2 and 3 had landed. "Item N" below always
means list (A)'s number. "Order position N" means list (B).

Item 8 (practice streams) is not named in order (B). Where it sits now: **OWNER DECISION OPEN**.

### 1.1 Item-by-item status

| # (A) / pos (B) | Title and objective | Implemented | Beta-reviewed | Owner-accepted | Committed (origin + public) | Operationally validated |
|---|---|---|---|---|---|---|
| 1 / — | **LL-7 / LL-8.** LL-7: signed attribution by feature name, Chapter 13 tiers on the canonical input, positional rows refused. LL-8: observe-only attribution-cycle script (why-report input), checkpoint pin required, scaler gate | yes | X-LL7-LL8 R1, 2026-11-26 15:29 (LEDGER) | LL-7 17:22, LL-8 19:44 (`OWNER_RULING_next_work_20261126.txt:32-33`) | `43caf0b`, `a85adb1` (both refs) | none found. LL-8 is run by hand per block (`OWNER_RULINGS_pending_list_20261124.txt:28`, TODO-WHY-1); no real-data cycle record found: UNVERIFIED |
| 1b / — | **Step 6 refuses an NN without its scaler or y_mean/y_std**, instead of scoring it unnormalised | yes | X-1B-STEP6-NN R1, 2026-11-26 20:42 (Q1 deferred THEORETICAL, `DEFERRED.md`) | added to the order 17:16 (`:29-30`); landing by commit | `8128dcb` (both refs) | none |
| 2 / — | **Unit W.** Part 1 why-report runner (dormant) and failed-flag state; part 2 WATCHER starts the why-report by itself (switch off); part 3 the flag names its model (WATCHER run id per Step 5 dispatch) | yes | X-W1-RUNNER R1; X-W2-HOOK R1-R2; X-W3-BINDING R1-R2 (LEDGER) | part 3 "owner approved 2026-11-27" (`2b03fe8` message); parts 1-2 by commit | `689bc2b`, `14815a7`, `2b03fe8` (both refs) | none. Switch off by default (`14815a7` message) |
| 3 / — | **Selfplay trains the NN (lane 1)**: neural_net guard removed in selfplay, y-normalisation through Step 5's own trainer | yes | X-SELFPLAY-NN R1-R3; owner: no R4 (`OWNER_RULING_item3_no_beta_r4_20261128.txt`) | by commit; scope ruling `OWNER_RULING_item3_scope_20261127.txt` | `5c0e8d2` (both refs) | none found on the fleet |
| — / 1 | **Step 5 guard**: the old persistent-worker/vmap path refuses to start (kept, not removed) | yes | X-STEP5-VMAP-GUARD R1-R3 | `OWNER_DIRECTION_step5_old_vmap_path_20261127.txt`; code round yes `OWNER_RULING_guard_beta_code_round_20261128.txt` | `fcd2aeb` (both refs) | not applicable: it is a refusal |
| — / 2 | **Step 0 (TRSE) repair**, behaviour unchanged, first piece of item 6: F1 manifest, F2 freshness by input identity and separate history, F3 history kept, logger | yes | X-STEP0-TRSE-REPAIR R1-R3 | `OWNER_RULING_step0_build_20261128.txt`; `OWNER_DIRECTION_step0_before_item6_20261128.txt` | `435a46b` (both refs) | one landing refresh on VM101, real dataset: all four fields MATCH (`logs/e2e_session/step0_landing_refresh_20261129T025917Z/four_field_check.txt`). No fleet run |
| 4 / 3 | **Step 2 settings reach Steps 3 and 5** behind `--step2-apply` (default off). v1: Step 3 uses Step 2's seven scorer settings, Step 5 records the config and refuses mixed or applied rows under off. 4b: on-mode input binding (chunk sha256 and pin digest per job) | v1 and 4b yes; 4c in flight; piece C not started | X-ITEM4-STEP2 R1 (03:44), R2 (14:05); X-LANDING-STALL R1-R2 | scope `OWNER_RULING_item4_scope_20261128.txt`; landing by commit | `4135951`, `e29271d` (both refs) | none. Default off; no run with `--step2-apply on` found in `logs/` |
| — / 4 | **Grading link (NEW)**: Step 6 writes the sealed pool, Chapter 13 grades it; includes W2 (Step 6 reads Step 3's scored survivors) | in worktrees only (fixes 1-5) | X-GRADING-LINK R1, 2026-11-29 03:52: Q1 and Q4 OBJECTION (LIVE). R2 not sent | order (B) pos 4; `OWNER_RULING_grading_link_20261128.txt` | no | none |
| 6 / 5 | **Loop wiring**: Steps 1-6 as one loop under WATCHER | Step 0 repair only (see pos 2); plan written | none (X-ITEM6 R1 not sent) | in order (B); plan not yet put to the owner: UNVERIFIED | Step 0 part only | none |
| 7 / 6 | **Walk-forward**, widened to the standing walk-forward gate on back draws | driver and run-H wrappers exist (`50cd683`); gate itself not built | X-E2E-WF-VOTE R1 (driver); none for the gate | in order (B) | driver `50cd683`; gate no | none for the gate |
| 5 / after | **Step 5 trees in parallel**: as many tree models at once as fit (card memory or all cores) | no | none | scope `OWNER_RULING_next_work_20261126.txt:24-27` | no | none |
| 8 / not placed | **Practice streams**: draw streams from known generators with controlled masking, kept apart from real draws | no build found | none | Q1 yes (`OWNER_RULINGS_pending_list_20261124.txt:8`) | no | none |

### 1.2 Per item: sub-items, remaining work, dependencies, acceptance

**Item 1 (LL-7/LL-8).** Done: as above. Remaining: Finding 2(b) deferred to the Chapter 13 activation work (B15 /
LL-9); the canonical loader stays off real artifacts until then (`OWNER_RULING_ll78_plan_20261126.txt:2`).
Acceptance used at landing: Beta R1 fixes and fresh-copy proof (`a85adb1`, `43caf0b` messages). Beta outstanding:
none. Fleet: outstanding.

**Item 1b.** Done. Remaining: Beta R1 Q1 is a deferred THEORETICAL objection (`docs/exchange/DEFERRED.md`, X-1B row).
Beta outstanding: none. Fleet: outstanding.

**Item 2 (Unit W).** Done: parts 1-3. Remaining: the queue half of TODO-WHY-1 (WATCHER queues the suggested test
itself) waits until real why-reports are in (`OWNER_RULING_ll78_plan_20261126.txt:5`). Four W3 R2 objections are
deferred THEORETICAL (`DEFERRED.md`). Beta outstanding: none. Fleet: outstanding (switch off).

**Item 3 (selfplay NN, lane 1).** Done: lane 1. Moved out: lane 3 (`selfplay_proposer.py`,
`chapter_13_hit_validation.py`, the transforms field and `promote_lineage`; LL-12, LL-13, LL-14, CD-17) goes to item 6
(`OWNER_RULING_item3_scope_20261127.txt` decision 1). Gates NN-Q and NN-A are not used; the NN is judged by item 7
(decision 2). Next selfplay piece: Phase 3A research (§6). Beta outstanding: none. Fleet: outstanding.

**Order pos 1 (Step 5 guard).** Done. Remaining: the guarded path stays refused "until Phase 3A research repairs it"
(`OWNER_DIRECTION_step5_old_vmap_path_20261127.txt`). Two deferred THEORETICAL rows (`DEFERRED.md`). Beta
outstanding: none.

**Order pos 2 (Step 0 repair).** Done: F1, F2, F3, logger, landing refresh. Remaining, inside item 6: the two switches
and the recording of settings (TODO `:134`, see §4). F4 and F6 stay open (§4). Beta outstanding: none. Fleet: one
VM101 refresh only.

**Item 4 (order pos 3).** See §2.

**Grading link (order pos 4).** Sub-items built in worktrees: fixes 1-4 landed in no commit; fix 5 (s11l) answers
attack 3 B1 (torn grade-file line) and B2 (bind on the scored file's sha256 and row count)
(`~/tfm_worktrees/sub/20261129-124707-s11l_gradefix5b/docs/drafts/grading_v1/READY_GRADING_FIX5_20261129.md:1-12`;
no `.done` marker at the time of reading: still running). Remaining: fix 5 finished, attack, fresh-copy proof,
X-GRADING-LINK R2, owner yes, landing. Owner questions open: fix 5 §5 items 1-3 (§10). Dependency: item 4 landed
(done). Acceptance: Beta R1 Q1/Q4 answered; earliest sealed pool counts and later ones are superseded
(`OWNER_RULING_grading_link_20261128.txt`). Beta outstanding: **R2**. Fleet: outstanding.

**Item 6 (order pos 5).** See §4.

**Item 7 (order pos 6).** See §5.

**Item 5 (after).** Agreed scope, quoted (`OWNER_RULING_next_work_20261126.txt:27`): "(1) measure tree training on a
real survivor set both ways, on the card and on the processor with all cores; (2) use the faster, and run as many at
once as fit (cores or card memory); (3) every core used; tell the owner if VM101 needs more cores (8 assigned today,
nproc)." "No reinvention: reuse the existing subprocess-per-model path." Prior record named there:
`docs/PROPOSAL_PHASE3_CONCURRENT_TRIAL_BATCHING_v1_0.md` Phase 3B. Nothing built. Acceptance beyond the three
points: **OWNER DECISION OPEN**. Beta outstanding: none sent. Fleet: outstanding (step 1 is itself a measurement).

**Item 8 (practice streams).** Q1 yes ("today's loop may run on practice data"); Q2-Q5 "still to be asked"
(`OWNER_RULINGS_pending_list_20261124.txt:8`). Owner 2026-11-29: practice streams let TFM "learn HOW to learn"
(`docs/research/chapter14/NOTE_OWNER_SELFPLAY_CORRECTION_20261129.md:12`). Earlier task file:
`logs/e2e_session/TASK_MASK_PRACTICE.txt:2-3` (design note named there, `docs/drafts/masking_v1/`, not found in
the main tree: UNVERIFIED whether it was written elsewhere). Position, Q2-Q5: **OWNER DECISION OPEN**.

---

## 2. Item 4 and item 4b: closure status

- **Is item 4 closed?** No. Three pieces stay open:
  1. **Item 4c** (in flight, agent s12l, worktree `~/tfm_worktrees/sub/20261129-161452-s12l_item4c`, no `.done`
     marker): under `on`, the coordinator hashes the train and holdout history files, every job carries both hashes,
     the worker hashes the bytes it parses and refuses a mismatch; preload must not trust names or the `.ready`
     sentinel; Step 5 is tied to the current Step 3 aggregate sha256 (task prompt
     `~/tfm_worktrees/sub/20261129-161452-s12l_item4c.prompt.txt`, TASK and points 1-2). It answers Beta R2,
     `docs/exchange/from_beta/X-ITEM4-STEP2_R2_BETA_REVIEW.md:49` ("Before the first counted on run, verify the
     histories consumed by Step 3 on each scoring host, including any localhost retry"). Rule that 4c lands before
     the first counted `--step2-apply on` run: stated by the lead in this task's brief; no owner-ruling file line
     found: UNVERIFIED in `logs/e2e_session/`.
  2. **Piece C: the four NN settings** reach Step 5 ("the four NN settings are the next piece",
     `OWNER_RULING_item4_scope_20261128.txt:1`). The item 4 plan ties piece C to the Chapter 6 B3 refit fix
     ("Port 930fa8b's `nn_refit_mode best_trial` (the B3 fix, own switch) and the one starting candidate",
     `~/tfm_worktrees/sub/20261128-163254-s10a_item4/docs/drafts/item4_v1/PLAN_ITEM4_STEP2_REACH_20261128.md:168-172`;
     plan not in the repo). B3 is R-22 (`docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:176`). `930fa8b` is a WIP
     snapshot on `origin/step2-repair`, not landed. Not started.
  3. The **measurement** that settles item 4 (below).
- **Stale c2 test baseline?** Closed. c2 now uses fixed base `435a46b` and refuses a base that holds item 4
  (`docs/drafts/item4_v1/READY_TESTBASE_20261129.md:1`, results table `:63-73`), landed in `e29271d` (message:
  "Step 2 suites use fixed base 435a46b"). Beta R2 Q4's W7 red was rerun: both copies 108 of 108 gates, rc=0
  (`docs/drafts/item4_v1/i4b_proof_logs/A_WF2_CHAIN.txt`, `B_WF2_CHAIN.txt`), in `e29271d`.
- **Step 2 off-versus-on walk-forward: deferred to integrated loop validation?** The records name it as the
  measurement that settles item 4: "walk-forward on back draws, off vs on, on the same unseen draws and the same `k`"
  (`docs/drafts/item4_v1/READY_ITEM4B_20261129.md:237`; `READY_ITEM4_FIX1_20261128.md:193` calls it "(item 7
  gate)"). Whether it runs as part of item 7 or as a separate run before it: **OWNER DECISION OPEN**. Not run.
- **Next authorized item.** By order (B): the grading link (pos 4) is active, item 6 (pos 5) is next. Item 4c runs
  beside it. The order is authorized; the item 6 plan has not been reviewed or put to the owner (§4).

---

## 3. Item 5: exact scope

**Authoritative scope:** tree models in parallel in Step 5, as many at once as fit, on the card or on all processor
cores, whichever measures faster; reuse the subprocess-per-model path (`OWNER_RULING_next_work_20261126.txt:24-27`,
quoted in §1.2). Order (B) calls it "item 5 (trees in parallel)" and places it after item 7 (pos 6).

None of the following is in that record. Where each is recorded instead:

| Reference | In item 5? | Where it sits in the record |
|---|---|---|
| R-22 (winning NN architecture and patience reach the final fit) | No | item 4 piece C names the B3 = R-22 fix (§2); separate plan s15b `docs/drafts/r22_v1/PLAN_R22_NN_SETTINGS_20261129.md` in `~/tfm_worktrees/sub/20261129-105544-s15b_plan_r22` (not landed, not sent); Chapter 14 research lists it as a prerequisite (`TODO_CONSOLIDATED.md:122`). Which work package owns it: **OWNER DECISION OPEN** |
| Step 5 parameter propagation | No | same as R-22 (Unit A NN, Unit B trees R-23/I-7 in the s15b plan §2-§3) |
| Training manifest controls | No | registry repair and LL-1/2/3 declarations landed (`3216bc4`, `7e9c5ff`); G11 below |
| D-23 / G11 diagnostic parameter routing | No | D-23: `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:536`; G11: `docs/drafts/loop_v1/AUTONOMY_SWITCH_MAP_20261123.md:252` (owner, CHANGES A RULING if wired). Not in any numbered item: **OWNER DECISION OPEN** |
| G7-G9 / LL-16 parameter application and effective-value proof | No | switch map `:248-250`; plan LL-16 (`AUTONOMY_SWITCH_MAP_20261123.md:84`); TODO B12 row (`TODO_CONSOLIDATED.md:111`). Not in any numbered item: **OWNER DECISION OPEN** |
| Chapter 14 recommended settings reaching training | No | Chapter 14 research, after item 7 (`TODO_CONSOLIDATED.md:122`) |

Beta's v2.0 proposal says the same: these are "already recorded; this note must not create duplicate work packages"
(`docs/research/chapter14/TFM_CHAPTER14_RESEARCH_PROPOSAL_v2_0.md:33`).

---

## 4. Item 6: regime-driven pipeline renewal

**Landed:** the Step 0 repair, first piece (`435a46b`; §1.1 pos 2).

**Recorded remaining scope** (each with its record):

| Piece | Record | State |
|---|---|---|
| Step 0 switch (a): run Step 0 in front of an approved regime re-run; must really recompute; starts nothing by itself | `TODO_CONSOLIDATED.md:134` | not built; in plan s15a as `--regime-step0 off\|on` (`PLAN_ITEM6_LOOP_WIRING_20261129.md:202`) |
| Step 0 switch (b): Rule A cap off, honoured in both Rule A paths | `TODO_CONSOLIDATED.md:134` ("OWNER (using (b) changes the S122 Rule A policy)") | not built; plan `:203`. Using it: **OWNER DECISION OPEN** |
| Record per search: Step 0 settings, context identity, bounds that applied, search identity | `TODO_CONSOLIDATED.md:134` | not built |
| Lane 3 from item 3: proposer, hit validation, transforms field, `promote_lineage` (LL-12, LL-13, LL-14, CD-17) | `OWNER_RULING_item3_scope_20261127.txt` decision 1 | not built |
| One cycle per released draw: pin context, grade the sealed pool, decide, run approved steps, seal the next pool | plan s15a `:97-108` | plan only |
| WATCHER integration: new `--loop` mode, explicit step list (today both approval paths run `min..max`, so `[3,5,6]` also runs Step 4) | plan s15a `:113`, `:131-135` | plan only |
| Release rule C (grade first, then release) | `OWNER_RULING_next_work_20261126.txt:12` | ruled; not built |
| Regime-triggered Steps 1-3 renewal | CLAUDE.md learning loop point 5; `chapter_13_triggers.py:455` maps regime to `[1..6]` (plan s15a F7) | which step list: **OWNER DECISION OPEN** (plan s15a §8 Q1) |

**Remaining TRSE findings.** F6 (`recommended_window_size` loaded and dropped; Rule A's 32 is a literal, not
`rec_ws * 4`) is open: "F6 stays open" (`TODO_CONSOLIDATED.md:134`; `docs/TRSE_STEP0_AUDIT_v1.md:410`;
`docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md:179`). The 2026-08 fix proposal's question "F6 wire or
retire" is still "open — AWAITING RULING" (`RECORD_STEP0_TRSE_20261128.md:103`, citing
`docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md:158-167`). F4 (blocker on skip-bound work) is in the same open question.
**OWNER DECISION OPEN.**

**Plan state.** Plan s15a (`~/tfm_worktrees/sub/20261129-105544-s15a_plan_item6/docs/drafts/loop_v1/PLAN_ITEM6_LOOP_WIRING_20261129.md`,
untracked, 298 lines) is written. Not sent to Beta. Its four owner questions (`:275-288`): regime sequence, routine
sequence, who approves in the loop, data for the first loop run (replay start date). All **OWNER DECISION OPEN**.
Its lane A starts only after the grading link lands (`:292-293`).

**Dependency on item 5:** none in the record. Order (B) puts item 5 after item 7; plan s15a names no item 5 input.

**Live data:** the loop on live draws needs 6-P2 (the scraper, separate track; plan s15a F14).

---

## 5. Item 7: exact scope

**The record.**

- List (A), 2026-11-26: "7 walk-forward comparison" (`OWNER_RULING_next_work_20261126.txt:23`). Its first run was
  ruled on 2026-11-24: "the next walk-forward run is the comparison with and without per-seed sieve evidence
  (variant 01_sieve_on against 00_base). GPU go for it is still asked after the measured cost is reported"
  (`OWNER_RULINGS_pending_list_20261124.txt:25`). The wrappers exist (`docs/drafts/loop_v1/runH_commands/`, landed
  with the driver in `50cd683`); LL-2 landed in `7cac105`. No result of that run was found in `logs/` or `data/` of the
  main tree: UNVERIFIED whether it ran.
- Order (B), 2026-11-28: "item 7 widened to the standing walk-forward gate on back draws"
  (`OWNER_RULING_architecture_reference_20261128.txt:2`).
- Item 3 ruling: the NN "is judged like the tree models, by the walk-forward on unseen draws (to-do item 7)"
  (`OWNER_RULING_item3_scope_20261127.txt` decision 2).
- CLAUDE.md learning loop point 8: "Walk-forward on back draws is the gate. What selfplay finds is judged on historical
  draws it did not score itself on, against the current settings." Point 9: "WATCHER applies what passes. A person
  approves each change for now."

**Answers to Beta's sub-questions, from the record only:**

- *What connection does item 7 complete?* The gate link: a candidate setting (from selfplay or an operator) is judged
  on back draws against the current settings before WATCHER may apply it (CLAUDE.md points 7-9). This is the owner's
  intent. No item 7 plan or design document was found: its build scope is **OWNER DECISION OPEN**.
- *Does it establish the complete continuous loop?* Not by itself in the record. The loop also needs the grading link
  (pos 4), item 6 (pos 5), selfplay promotion (lane 3, in item 6), live draws (6-P2) and the apply step (G7-G9 /
  LL-16, unassigned). Which milestone the owner calls "loop complete": **OWNER DECISION OPEN**.
- *Selfplay promotion, walk-forward, WATCHER application?* Walk-forward: yes (by definition). Selfplay promotion: lane
  3 is in item 6, not 7 (`OWNER_RULING_item3_scope_20261127.txt`). WATCHER parameter application (G7-G9 / LL-16):
  not assigned to any item (§7).
- *Acceptance criteria:* none written. Beta's own suggestion for the gate is in `X-LOOP-OVERVIEW_R1_BETA_REVIEW.md`
  Q3 ("Reserve the historical outcomes before selfplay discovery. Replay the candidate and pinned active settings on
  the same eligible draw IDs…"). Not adopted by the owner: **OWNER DECISION OPEN**.
- *Gaps after item 7:* item 5, item 8, R-22, D-23/G11, G7-G9/LL-16, Phase 3A, F6, 6-P2, Chapter 14 research (§7).
- *Integrated validation after it:* no plan found. **OWNER DECISION OPEN**.

---

## 6. Selfplay development status

| Piece | State | Record |
|---|---|---|
| NN in selfplay (item 3 lane 1) | landed `5c0e8d2` | `TODO_CONSOLIDATED.md:117-118` |
| Phase 3A (vmap batching / NN card packing) | research step, not built. "Next: Phase 3A vmap batching, fold ids from the split first" | `TODO_CONSOLIDATED.md:119`; `docs/drafts/nn_card_packing_v1/NOTE_NN_CARD_PACKING_20261127.md:43-50` |
| Where Phase 3A sits in the sequence | not numbered. The note says: "position on the to-do list is the owner's decision" | note `:43`. **OWNER DECISION OPEN** |
| Fold-ID preparation | not built. Beta asked that the split's ID be passed to the launcher and results collected by that ID before ordered aggregation | `X-NN-CARD-PACK_R1_BETA_REVIEW.md` Q2(a); TODO `:119` |
| Two shapes to research | (a) several fold processes on one card; (b) one NN-only child training many networks | note `:46-48`; Beta R1 Q2 |
| Step 5 old persistent-worker/vmap path | refuses (`fcd2aeb`) until Phase 3A research repairs it | `OWNER_DIRECTION_step5_old_vmap_path_20261127.txt`; TODO `:172` |
| Parallel episode execution | no record of a build or a plan found: UNVERIFIED | — |
| Historical replay | the walk-forward driver replays back draws (`50cd683`; run-H wrappers). Beta: its `selfplay_window()` helper has only a self-test caller | `X-LOOP-OVERVIEW_R1_BETA_REVIEW.md` Q1 item 1 |
| Isolated synthetic practice streams | item 8; Q1 yes, Q2-Q5 open | §1.2 item 8 |
| Selfplay running continuously | intended; each invocation has a maximum episode count, and the Chapter 13 request writer has no tracked caller (Beta, audit B10) | `X-LOOP-OVERVIEW_R1_BETA_REVIEW.md` Q1 item 3 |

**Does selfplay infrastructure proceed independently or wait?** The card-packing note's order is "1. Land item 3
first" (done), then read-only research, design, build, measure on VM101 with the owner's go (`:45-50`). Owner
2026-11-27: "Yes don't build anything new … we would need to research how to implement"
(`OWNER_DIRECTION_nn_card_packing_20261127.txt`). Whether the research runs now, in parallel with order (B), or waits:
**OWNER DECISION OPEN**. CLAUDE.md says selfplay "is separate from the main code" (learning loop point 7); that is
intent, not a schedule.

---

## 7. Learning-loop gap register

| Reference | Known objective | Assigned item | Status |
|---|---|---|---|
| R-22 | Winning NN settings (architecture, patience) reach the final fit | none numbered. Named in item 4 piece C (as Ch6 B3) and in plan s15b; prerequisite of Ch14 research | **confirmed in current code** by planner s15b: best trial `[152,127,51]`, patience 29; final fit `[256,128,64]`, patience 15 (`docs/research/chapter14/NOTE_ALPHA_READ_v2_0_20261129.md:10`). Plan written, not sent, not landed. Assignment **OWNER DECISION OPEN** |
| D-23 / G11 | Step-scoped param filter (RETRY repeats failed params); Step 5 LLM whitelist hard-coded, not in `reinforcement.json` | none | recorded (`CHAPTER_CORRECTIONS_REPORT_20261111.md:536`; switch map `:252`, G11 "CHANGES A RULING if wired through"). **OWNER DECISION OPEN** |
| G7-G9 | Apply step writing a new run record (G7); record applied changes (G8); prove effect for every switch (G9) | none | recorded (switch map `:248-250`; `TODO_CONSOLIDATED.md:111`). G7 held by ruling S3. **OWNER DECISION OPEN** |
| LL-16 | Applier with recommended / approved-applied / effective values | none | plan item only (switch map `:84`); not built |
| Phase 3A | Selfplay NN batching / card packing; fold IDs first | none numbered | research not started; Beta X-NN-CARD-PACK R1 received (Q3 NEEDS EVIDENCE) |
| F6 | `recommended_window_size` dropped; Rule A literal 32 | item 6 (TRSE rows) | open; "wire or retire" awaiting ruling (§4) |
| Item 5 | Trees in parallel, as many as fit | 5 | not started; after item 7 |
| Item 6 | Regime-driven renewal / loop wiring | 6 | partial: Step 0 repair landed; plan s15a unsent |
| Item 7 | Standing walk-forward gate on back draws | 7 | not built; no plan; acceptance **OWNER DECISION OPEN** |

**Gaps Beta's table omits** (all recorded):

| Reference | Objective | Assigned | Status |
|---|---|---|---|
| Grading link (order pos 4) | Step 6 seals the pool; Chapter 13 grades it; W2 | order (B) pos 4 | active; fix 5 in flight; R2 not sent |
| Item 4c | History-file binding under `on` | item 4 | in flight (s12l) |
| Item 4 piece C | Four NN settings reach Step 5 (+ B3) | item 4 | not started |
| Item 8 | Practice streams | 8, not placed in order (B) | Q2-Q5 open |
| Lane 3 (LL-12, LL-13, LL-14, CD-17) | Selfplay proposer and promotion seam | item 6 | not built |
| 6-P2 scraper | Live draw ingestion | separate track | REV6 brief is a draft (`~/tfm_worktrees/_staging/scraper_check/rev6/`, per plan s15c `:11`); not built |
| Outcome-known log | Grade-before-release record of when an outcome is known | none numbered | plan s15c written (`PLAN_OUTCOME_KNOWN_LOG_20261129.md`), unsent; four owner questions `:227-245` |
| TODO-WHY-1 queue half | WATCHER queues the why-report's suggested test | after real why-reports | deferred by owner (`OWNER_RULING_ll78_plan_20261126.txt:5`) |
| LL-8 Finding 2(b) / B15 / LL-9 | Chapter 13 activation; canonical loader on real artifacts | none numbered | deferred (`OWNER_RULING_ll78_plan_20261126.txt:2`) |
| Post-Step-6 autonomy trigger; B3 vocabulary; B12; Bundle Factory Track 2; Phase 9B.3 heuristics; promotion seam; no opportunity trigger | self-learning rows | none numbered | `TODO_CONSOLIDATED.md` §(b), rows above `:117` |
| Release delay and counted test start date | rule C, counted test from an owner-picked date | owner | `OWNER_RULING_next_work_20261126.txt:12`. **OWNER DECISION OPEN** (date) |

---

## 8. Chapter 14 research readiness

The record: research only, "after item 7", and "Needs first: R-22 (winning NN settings reach the final fit),
D-23/G11, G7-G9/LL-16, items 6 and 7" (`docs/TODO_CONSOLIDATED.md:122`). Beta v2.0 says the same (`:320`).

| Kind | Prerequisite | State |
|---|---|---|
| Implementation | grading link (needed by item 6) | in flight |
| Implementation | item 6 | partial |
| Implementation | item 7 (the gate experiments are judged by) | not built |
| Implementation | R-22 | plan only |
| Implementation | D-23 / G11 | recorded, unassigned |
| Implementation | G7-G9 / LL-16 | recorded, unassigned |
| Integration validation | a live or replayed loop run judged by the gate | none planned in the record: **OWNER DECISION OPEN** |
| Owner decisions | assignment of R-22, D-23/G11, G7-G9/LL-16 to work packages; G11 changes a ruling; G7 held by ruling S3 | open |
| May stay deferred, by the record | item 5 (after item 7, not in the Ch14 list); item 8 (not in the list; but the owner calls practice streams a learning source, so whether Ch14 research needs them is **OWNER DECISION OPEN**); Phase 3A (not in the list); Chapter 14 Phases 4, 5, 8.5-8.7, 9 (TODO rows after `:122`) | — |

**When TFM has the infrastructure:** by the record, after items 6 and 7 and the four reference items above are done.
No date and no milestone name are recorded.

---

## 9. Canonical development record

- **The numbered sequence lives in two owner-record files**, not in a repository document:
  `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:22-30` (list A) and
  `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:2` (order B).
  **`logs/` is in `.gitignore`** (`.gitignore:92`, `logs/`), so **neither file is in the public repository.** This is
  why Beta could not find the list. A draft "Build order (owner)" section for `docs/TODO_CONSOLIDATED.md` is at
  `docs/drafts/sequence_v1/TODO_BUILD_ORDER_SECTION_DRAFT.md` (draft; owner lands it or not).
- **Owner records Beta has not seen** (all under the ignored `logs/e2e_session/`): the two above, plus
  `OWNER_RULING_item3_scope_20261127.txt`, `OWNER_RULING_item3_no_beta_r4_20261128.txt`,
  `OWNER_DIRECTION_step5_old_vmap_path_20261127.txt`, `OWNER_DIRECTION_nn_card_packing_20261127.txt`,
  `OWNER_DIRECTION_step0_before_item6_20261128.txt`, `OWNER_RULING_step0_build_20261128.txt`,
  `OWNER_RULING_item4_scope_20261128.txt`, `OWNER_RULING_grading_link_20261128.txt`,
  `OWNER_RULINGS_pending_list_20261124.txt`, `OWNER_RULING_ll78_plan_20261126.txt`, and the rest of the 38
  `OWNER_*` files. Beta has quoted some in its reviews (for example `X-ITEM4-STEP2_R2_BETA_REVIEW.md`, Finding 1),
  so Beta reads them on this machine; they are still not public.
- **Exchange files not yet on main** (untracked in the main tree, `git status`): `X-GRADING-LINK_R1` (request and
  review), `X-LOOP-OVERVIEW_R1` (request and review), `X-NN-CARD-PACK_R1` (request and review).
- **Latest session handoff in the repo:** `docs/TFM_SESSION_HANDOFF_20261121.md` and `…_20261121_ADDENDUM.md`.
  Later handoffs (CLAUDE.md §1 rule 8 puts them in the project documents) are not in the repo; their names and
  dates: UNVERIFIED.
- **Architecture reference:** Beta's `TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md`, owner 2026-11-28 16:05
  (`OWNER_RULING_architecture_reference_20261128.txt:1`). A copy is at `~/tfm_inbox/beta_docs/`; it is not in the
  repo. `docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md` is out of date (same line).

---

## 10. Summary

Facts are plain. Planned work is marked *planned*.

- **Last completed development item:** item 4b (order B pos 3, second piece), `e29271d`, 2026-11-29 16:11 PST, on
  origin and public. Last fully completed order-(B) position: pos 2, Step 0 repair (`435a46b`). Item 4 as a whole is
  not closed (§2).
- **Current active development item:** the grading link (order B pos 4): fix 5 in flight, agent s11l. Beside it,
  item 4c, agent s12l. Neither is landed.
- **Next authorized development item:** item 6 loop wiring (order B pos 5). The order is owner-approved; the plan
  (s15a) is *planned* for X-ITEM6 R1 after grading R2, and its four owner questions are open.
- **Remaining critical-path items:** grading link → item 6 → item 7 (standing gate); item 4c before the first
  counted `--step2-apply on` run (lead's rule; owner file UNVERIFIED). Then item 5 (after). Live draws need 6-P2.
- **Parallel development work:** item 4c (in flight); plans R-22 (s15b) and outcome-known log (s15c) written, unsent;
  Chapter 14 research record (docs only, `877cf60`); scraper 6-P2 (separate track). Phase 3A research: placement
  OWNER DECISION OPEN.
- **Outstanding Beta reviews:** X-GRADING-LINK **R2** (not sent; R1 Q1 and Q4 LIVE). *Planned, one relay at a time,
  after grading R2:* X-ITEM6 R1, X-R22 R1, X-OUTCOME-LOG R1 (lead's queue; not in a repo record: UNVERIFIED). Item 4c
  will need its own round (*planned*). X-NN-CARD-PACK R1 Q3 NEEDS EVIDENCE stands until Phase 3A research.
- **Outstanding owner decisions:**
  1. Step 2 off-versus-on walk-forward: part of item 7 or a separate run (§2).
  2. Grading fix 5: default of Step 5 `--record-training-input` (off binds Step 6 by row count only) (READY fix 5 §5 item 1).
  3. Grading fix 5: rule c, a new refusal of a scored Step 6 run with neither `training_input` nor `survivor_count` (§5 item 2); and §5 item 3.
  4. Step 0 switch (b) Rule A cap off changes the S122 policy (`TODO_CONSOLIDATED.md:134`).
  5. TRSE F6 (and F4): wire or retire (§4).
  6. Practice streams Q2-Q5, and item 8's place in order (B).
  7. Item 6 plan questions 1-4: regime sequence, routine sequence, who approves, replay start date.
  8. Item 7 build scope and acceptance criteria; what counts as "loop complete".
  9. Work-package owner of R-22, D-23/G11, G7-G9/LL-16; R-22 plan questions 1-3 (one or two switches, LightGBM `subsample`, NN `batch_size`).
  10. Phase 3A position and timing.
  11. Item 5 acceptance beyond the three agreed points.
  12. Outcome-known log plan questions 1-4; counted-test start date (rule C).
- **Outstanding live fleet validation:** **every item in this list.** No item 1, 1b, 2, 3, 4, 4b, the Step 5 guard
  or the grading link has had a live counted run on the fleet (no record found in `logs/` or `docs/`). The only real
  run is the Step 0 landing refresh on VM101 (four fields MATCH). The 01_sieve_on vs 00_base run: no result found,
  UNVERIFIED whether it ran.
- **Continuous learning-loop completion milestone:** not defined in the record. By order (B) the owner's stated target
  is "a running program" after pos 6 (item 7 gate). **OWNER DECISION OPEN** for the definition.
- **Chapter 14 research readiness milestone:** after items 6 and 7, R-22, D-23/G11 and G7-G9/LL-16
  (`TODO_CONSOLIDATED.md:122`). Three of those have no assigned item.
