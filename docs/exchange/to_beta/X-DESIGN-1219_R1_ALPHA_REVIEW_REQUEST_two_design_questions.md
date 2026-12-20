# X-DESIGN-1219 R1: Alpha review request, two design questions (B133 24 h / 48 h anchor; B128 part (c) gradient definition)

## Prior record

Searches run (main `8c9d9176441dad1de945a2ac3bce0d0266f045af`):
- `docs/TODO_CONSOLIDATED.md`: rows B133 (:383) and B128 (:378).
- `docs/exchange/`: X-6P2-SCRAPER R2/R3 (Q9(b), damaged seal), X-CH14-DIAG R1-R4, X-R22-FINALFIT R1-R3.
- `docs/CHAPTER_14_AUDIT.md`; `docs/research/console/O2_OBSERVATION_CONTRACT_v1.md`; the O2 design addendum section 5.3.
- Two Codex source maps, each verified by the lead against main:
  - cx-b133p2 (`B133_POINT2_MAP_cx.md`, base `f7546c4`);
  - cx-b128 (`B128_MAP_cx.md`, base `f7546c4`).
- `f7546c4..8c9d917` changes only docs, so their line numbers hold on main.

Documents that decide the subject:
- **B133 point 2.** The owner's rulings of 2026-12-19 12:06 PM ("Point 2: the wait is not silent or endless. A notice after a set time, then release as not counted, record it, and carry on. Both times are settings; start the notice at 24 hours and propose the release time.") and 12:14 PM ("B133 point 2: yes, 48 hours for the release, 24 for the notice, both as settings."). They are in the git-ignored ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`.
- **B128 (c).** Owner ruling 2026-12-09 08:46: new recording as a switch, default off, after O2 lands; build, attack, Beta (quoted in row B128 :378).

Labels:
- The two questions below are **NEW**: the anchor choice and the gradient definition.
- Everything else in the quoted block is **ALREADY RECORDED** as decided.
- **CHANGES A RULING:** none.

Not searched: the hosts, the SER8 archives, the private repository, and project files outside the repository.

## Why this comes to you

The owner (10:50 PM) has the advisor decide the day's design batch, and anything the advisor is unsure of goes to Beta before any build. The advisor's block, approved by the owner at 11:02 PM, quoted from the ruling file:

> 3. B133 24 h / 48 h: TO BETA, with two parts decided here. WATCHER re-runs the release check while a candidate waits: decided yes, because the owner's 12:06 PM rule (a wait is never silent or endless) cannot be met without it; it is loop behaviour, not new machinery. RELEASE_WAITING as its own notice code, scope, and "wait_timeout, never counted later": accepted. Beta decides only the anchor: (i) published_utc vs (iii) the key's scheduled draw time. Advisor's lean: (i).
> 6. B128 part (c): your recommendations accepted except the gradient definition, which goes TO BETA (epoch mean vs last batch; output vs parameter gradient). Built only after O2 lands, as ruled 12-09.
> Send items 3 and 6 to Beta as ONE request (new thread), with this block quoted. Nothing builds on 3 or 6 before Beta answers and the owner approves.

Nothing here measures hit rate. No code exists yet for either question.

## Q1. B133 point 2: from what time are the 24 h notice and the 48 h release counted?

**Decided, not under review:**
- WATCHER's loop re-runs the release check on each poll while a candidate waits.
- The notice has its own code, `RELEASE_WAITING`.
- The release at 48 h is not counted, with reason `wait_timeout`, and is never counted later.
- **Scope:** every not-ready grade wait on a new key, meaning `PENDING`, `ERROR_STALE`, `ERROR_SEAL_UNPROVEN` and no governing grade. A seal already found damaged keeps immediate release (owner 12-10 7:33 PM).

**Where it matters:**
- `scripts/stage_release.py:362-407` (`_release_checks`; today the UTC clock is read after the early "no grade" exit) and `:425-455` (`do_release`).
- `agents/watcher_loop.py:1479-1525,1942-1968` (`pin`, `run`): today it waits only for a new pointer and never re-enters release.

**The options:**
- **(i) The candidate's `published_utc`.**
  - It is written at stage time with the candidate's key and identity (`scripts/stage_release.py:305-335`).
  - It is already the anchor of the existing `release_delay_seconds` (`:399-407`).
  - It survives receipt-only and seal-file damage, because the candidate stays intact.
  - Limit: it marks staging, which can come before the first observed wait.
- **(iii) The key's scheduled draw time** (date and session mapped to UTC).
  - The owner chose this anchor for the scraper's own 24 h notices (REV9 F4: "count the 24 hours from the scheduled draw time, repeat once per further 24 hours").
  - No current code turns a key into a scheduled UTC time, so this needs a session-to-time table and its own source of truth.
- **(ii) The time release first refused** was also mapped: it needs a new durable first-wait record. The advisor did not keep it.

**Questions:**
- (a) Which anchor, (i) or (iii)? Or is either unsafe for unattended release?
- (b) Under the chosen anchor, can a wait be made to restart or to never reach 48 h? Think about restage, a new candidate for the same key, restarts and clock steps.
- (c) Is anything in the decided parts inconsistent with the chosen anchor?

## Q2. B128 part (c): the per-layer gradient definition for the new NN recording

**Decided, not under review:**
- Final fit only, in `train_single_trial.py:690-768` (`train_neural_net`).
- Full epoch rows as an additive field; the last-10 sample stays (`training_diagnostics.py:499-521`).
- Per-layer activation: train-phase mean, std and zero fraction of the Linear outputs, under their own field names.
- Weight snapshots: per-epoch, per-layer statistics (32-bin histogram and norms, as part (a)), not tensors.
- The O2 reader and validator change in the same package (`observation_console/o2_validate.py:118-130,967-1061`, closed vocabulary, 2 MiB record cap).

**Current hooks:**
- `NNDiagnostics._make_backward_hook` (`training_diagnostics.py:908-925`) records the L2 norm, mean and max-abs of each Linear layer's **output** gradient into a per-layer slot.
- Each backward pass overwrites that slot, and `on_round_end` (`:940-962,1006-1011`) samples it, so what is recorded today is effectively the **last batch** of the epoch.
- The forward and backward dictionaries share the key `mean` (`:898-902,916-919`).

**The options:**
- **Aggregation:**
  - (A1) each epoch's mean, over training batches, of the per-batch statistic;
  - (A2) the last batch only, as today.
- **Quantity:**
  - (Q1) the gradient with respect to each Linear layer's output (the existing hook);
  - (Q2) the gradient with respect to each layer's parameters (weight and bias `.grad`), read after `backward()` and before `optimizer.step()`.
- The lead recommended A1 with Q1. The advisor was unsure on both axes.

**Questions:**
- (a) Which aggregation and which quantity make the per-epoch history a faithful record of training for the O2 console's purpose (observing whether layers learn, saturate or die across epochs)? Answer for both axes.
- (b) Does either choice interfere with training? Think about hooks holding references, `retain_graph`, mixed precision, the early-stop restore at `train_single_trial.py:755-768`, and timing cost.
- (c) Anything about recording both (Q1 and Q2) under distinct names that you would object to?

## What we ask back

For each question: the option you would choose, any objection to the decided parts, and the measurement or test that would settle it if you cannot choose from the code. Your review is not binding; the owner decides.
