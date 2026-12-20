# X-DESIGN-1219 · R1 · Team Beta design review · 2026-12-19 PST

Base read `8c9d9176441dad1de945a2ac3bce0d0266f045af`. Initial `git status --porcelain` output

```text
?? docs/exchange/to_beta/X-DESIGN-1219_R1_ALPHA_REVIEW_REQUEST_two_design_questions.md
```

## Prior record

I checked the request at lines 3–31 against `docs/TODO_CONSOLIDATED.md:378,383,429`, the learning loop in `CLAUDE.md:43–74`, and the owner records below. I searched the scraper R2/R3, CH14-DIAG and R22-FINALFIT exchanges, rulings, proposals, chapter audits, TODO and wider docs for publication time, release delay, restaging, scheduled notices, timeout, gradient flow, last batch and `grad_output`. The five changes from `f7546c4` to this base are all under `docs/`.

1. **Finding 1 — ALREADY RECORDED.** Two governing references are missing from Alpha's list. `docs/DATASET_PUBLICATION_SCHEMA_v1.md:49–54,74–82` distinguishes content from publication and makes the version timestamp redundant with `published_utc`. `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md:232–238,279–284` already defines per-layer flow using output gradients, including **mean absolute** magnitude. The new decisions concern the wait policy and the new epoch series.
2. **ALREADY RECORDED.** In `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF below), see lines 111–124, 229–231, 448–456, 466, 2516–2517, 2530, 2699–2705, 2995–2999 and 3082–3097. The timeout is a separate item from B133 round 2. B179 remains separate too (RF:3074–3075). B128(c) stays switched off by default, after O2, with build, attack and review (`logs/e2e_session/OWNER_RULING_open_questions_20261209.txt:18–19`).
3. **NEW.** Recommendations and two isolated observations below. **CHANGES A RULING** — none.

I did not search hosts, live state, private repositories or external work folders. Alpha's two source maps were unavailable in the checkout. I checked main directly.

## Positions

| Question | Position | Severity |
|---|---|---|
| 1(a) Start time — (i) candidate publication | SUGGESTION | — |
| 1(b) Prevent a reset for the same waiting key | SUGGESTION | — |
| 1(c) Decided release behavior | NO OBJECTION | — |
| 2(a) Epoch history — A1 with Q1 | SUGGESTION | — |
| 2(b) Training isolation | SUGGESTION | — |
| 2(c) Separately named Q1 and Q2 | NO OBJECTION | — |

## Q1 · Start both clocks at candidate publication

**(a)** Choose **(i)**. A draw staged 60 hours late would already be past both thresholds under (iii), even if grading had its first opportunity seconds ago. REV9 F4 measures source lateness (RF:448–456,466). B133 measures the time a staged key has awaited disposition. Count downtime and time before the first poll. K3 stamps the version after intake and uses that instant for its existing delay (`scripts/stage_release.py:299–335,399–407`). This is evidence from the practice path (`:114–124`).

**(b)** A normal retry cannot refresh the timestamp. Under the stage lock, an outstanding candidate blocks another stage. A restart can reread the same pointer (`scripts/stage_release.py:282–295,425–440`). But a lost pointer followed by a new stage can stamp the same key again. Repeating that at hour 47 could postpone release indefinitely. Even identical dataset bytes can have a new version (`:305–335`).

**Measured in a temporary fixture.** I called `read_pointer` twice, changing only the manifest time from Dec 1 noon UTC to Dec 3 noon. Both resolved with identical version ID and dataset SHA-256, different manifest hashes and a 48-hour difference in returned time. Resolution checks filename, digest and content, then carries the manifest time through (`miner/dataset_authority.py:393–417,427–469`). This tests pointer resolution only. The grading publication check separately compares time and digest (`pool_contract.py:851–871`).

Use the **first verified publication for the outstanding stream, lineage and draw key**. Verify agreement with the exact version stamp and bind the pointer and dataset hashes. If same-key replacement is supported, persist the original publication at stage time and carry it forward. Check grades against the replacement's own version, digest and arm (`scripts/stage_release.py:384–394`). Otherwise enforce the single-candidate invariant through recovery as well. An orphan version file alone cannot prove the pointer was installed (`:322–335`). Surface missing or conflicting evidence for reconciliation. Never silently start a fresh wait or expire from a suspect timestamp.

Both choices depend on UTC. A backward step can prolong the wait indefinitely if repeated, and a forward step can cause irreversible early exclusion. Compare elapsed UTC with monotonic elapsed time within a boot, alert on disagreement or future publication, and verify clock health after restart before an irreversible timeout. Neither anchor guarantees elapsed time across an untrusted clock and reboot.

**(c)** The decisions fit (i). Evaluate age before today's missing-grade return (`scripts/stage_release.py:395–407`) and on unchanged-pointer polls (`agents/watcher_loop.py:1486–1489,1955–1961`). Recheck governing evidence under serialization with grading. Apply the proven-final and damage rulings first (RF:2700–2702). Only still-waiting keys get `RELEASE_WAITING` at age ≥24 h and permanent uncounted `wait_timeout` at ≥48 h. If the first poll crosses both, report the overdue notice and release in that poll. Keep independent integrity checks and the ordinary delay separate. Reject settings that would put the ordinary delay beyond the timeout.

**Acceptance test.** Use a fake clock just below and at both thresholds for each of the four wait states. Include a late backlog key, restart at 23 h, replacement at 47 h, clock steps, a final grade racing timeout, and a crash on either side of pointer replacement (`scripts/stage_release.py:410–422,440–455`). Require one durable disposition per key, preserved through replay and later receipt repair. A waiting key must never erase another key's valid grade.

## Q2 · Report the mean training-batch output gradient statistics

**(a)** Choose **A1 + Q1** for gradient flow. For each Linear output, compute L2 norm, mean absolute value and maximum absolute value of the batch loss gradient. Average each statistic equally over training batches in the epoch. Label the third as the **mean of batch maxima**. Record batch count, sizes including the tail, and loss reduction. Missing or nonfinite observations need an explicit gap or incomplete status. Full batch gives A1 = A2. Shuffling, a short tail and mean-reduced MSE make A2 sensitive to one batch (`train_single_trial.py:649–677,710–733`).

**Measured on CPU.** With a zeroed one-input Linear, unit inputs, mean MSE and targets `[1,-1,1,-1]` then `[0,0]`, the existing hook gave output norms 1 and 0. A1 gives 0.5. The stored last norm was 0. Both parameter gradients were zero in both batches through cancellation or zero error. Q1 measures flow. Q2 measures the signal available to the optimizer. Neither proves a weight change or a dead unit. Hidden Linear outputs precede normalization and activation (`models/wrappers/neural_net_wrapper.py:66–73`).

**(b)** Neither requires another backward pass or `retain_graph`. Reduce detached values immediately, return no replacement gradient, keep bounded scalar accumulators, and remove hooks in cleanup. Read Q2 after backward and before the step in both paths (`train_single_trial.py:713–733`). If loss scaling is added, correct Q1 by that backward's scale and read Q2 after unscaling. Mark skipped steps. The existing hook calls `.item()` for each statistic (`training_diagnostics.py:914–920`). A1 can reuse these reductions. Extra Q2 reductions cost time, so transfer new summaries once per epoch where possible.

Use a separate train-only accumulator. In the same probe, an eval forward set activation mean to 3 and the merged row showed 0. Validation runs before the snapshot, and gradient `mean` overwrites activation `mean` (`train_single_trial.py:735–750`, `training_diagnostics.py:891–925,951–962`). Exclude the CD-03 probe (`:793–814`). Keep the existing last-ten sample and health thresholds intact. The default detail stride of five and 500-row cap cannot promise complete history (`:390–391,516–521,940,1004–1011,1038–1048`). Mark terminal and restored-best states separately, accounting for zero-based rounds and one-based best epoch (`train_single_trial.py:745–768,795–803`).

**(c)** No objection to both. Give output, weight and bias gradients distinct series names and definitions. Keep the legacy scalar separate. Validate the complete record including histograms against 2 MiB and round-trip it through O2 (`observation_console/o2_validate.py:47,118–130,967–989,1051–1061`, `docs/research/console/O2_OBSERVATION_CONTRACT_v1.md:96–103,109–110`). If both cannot fit, favor Q1 and disclose the gap.

**Verification limits.** I ran the two temporary checks with the torch environment active and read the cited paths. End-to-end timeout behavior, training parity, overhead and serialized size are **UNAVAILABLE** for the proposed build. Compare off, Q1 and both on identical deterministic full and uneven mini-batches with early stopping. Check losses, parameter tensors, optimizer state, best epoch and restored predictions, then measure synchronized wall time, peak memory and record bytes. No pipeline, worker or live release ran. This review makes no hit-rate claim.
