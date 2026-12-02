# X-ITEM7-PLAN R1 - plan review: item 7, the standing walk-forward gate, plan v2

Sent by the Alpha lead 2026-12-01 09:30 PST. Drafted by agent s31a, with lead notes LN-1..LN-4 at the top of the plan.
Owner's word, 2026-12-01 08:58 PST: "Yes. Your new plan need to go before beta also"
(logs/e2e_session/OWNER_RULING_item7_plan_v2_beta_20261201.txt, git-ignored).

Review class: **plan review** (no code). The code that follows is before-commit class (walk-forward driver, harness
and shim are verifier/launch path for runs that count; the fleet launcher is launch path) and comes back as its own
requests, one per lane. Base: main `673bfad`. The plan was written at `62b3ad7`; the only commit since is the
to-do file brought current (LN-4). Not binding: Beta is an independent reviewer; Michael decides.

Under review: **PLAN** = `docs/drafts/item7_v1/PLAN_ITEM7_v2_20261201.md` (untracked, in the tree; sha256
`bcaf94c8c0a77091e8d277151bff4de1a5d8456cc20d0c796790c9eaef4ac263`). It replaces v1 (`docs/drafts/item7_v1/PLAN_ITEM7_v1_20261130.md`, in the tree for reference).

Also in the tree, not under review, cited by PLAN as agent reports (`docs/drafts/item7_v1/`):
`AUDIT_INSPECTED_RANGES_20261201.md`, `AUDIT_INSPECTED_RANGES_OLD_RUNS_20261201.md`,
`REPORT_SELFPLAY_SCORING_20261201.md`, `REPORT_GPU_POLICY_FOR_GATE_20261201.md`, `SWITCH_ON_LIST_DRAFT_20261201.md`.
The owner rulings PLAN quotes are in `logs/e2e_session/OWNER_RULING_item7_*_20261201.txt` (git-ignored, readable).

This is a plan for an instrument. It is not a hit-rate result. TFM's hit rate against `k/1000` on unseen draws is
not measured here. The owner's rulings in PLAN section A are his decisions and are not put to you as questions;
where you think a ruling leads to a wrong result in a realistic run, say so and it goes to him with both positions.

## Prior record

PLAN carries its own Prior record section (searches S1-S10, deciding documents, labels L1-L18, Not searched). It is
not repeated here. One search added by the lead for LN-2: `/bin/grep -nE "TRAIN_HISTORY|HOLDOUT_HISTORY" run_scorer_meta_optimizer.sh`
(hits `:142-143`). No earlier X-ITEM7 thread exists (`grep ITEM7 docs/exchange/LEDGER.md`: none).
Labels: LN-2 NEW; everything else as PLAN labels it. CHANGES A RULING: none by this request; PLAN section E lists
the records the owner's rulings supersede. Not searched: as PLAN; in addition the lead did not re-check the agent
reports' file:line anchors beyond those PLAN marks "re-checked".

## What the plan does

A proposed change (challenger) is run beside today's settings (incumbent) in a causal walk-forward on a held-back
slice of back draws, and passes only if it beats the incumbent AND `k/1000` at k = 100. Two slices by date,
A `[4402, 9428)` tested now and B `[9428, 14453)` sealed; 10 tries per slice; alpha 0.05 shared over the tries.
A pass is applied through a gate active-settings file the loop reads at each cycle start; every applied change is
recorded; rollback by command; one durable stop file. Three lanes in parallel: Lane 1 the gate on CPU (verification
build); Lane 2 the card and the fleet route under `docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md`; Lane 3 the live
route (real-draw fetcher calling K1, live workspace mode, counted-label switch, recorded pre-activation fixes).
Code defaults stay off. Item 7 is done at the first real test (Step 2 off versus on) on slice A with apply on.

## Questions

Allowed answers: `NO OBJECTION`  `OBJECTION` (with `LIVE` or `THEORETICAL`)  `SUGGESTION`  `NEEDS EVIDENCE`.

Q1. **Pass bar.** PLAN B.3 and Appendix A: the AND of two exact one-sided tests (Poisson-binomial against chance,
McNemar against the incumbent), each at alpha_i = 0.05/10, with n_min 1,000 pooled draws and session and k views
carrying no verdict. Is this a sound pass bar? Is there dependence between the two legs, or between tries on the
same slice, that breaks the simulated false-pass rate (PLAN BQ-2)?

Q2. **Slices.** PLAN B.2: A and B by date, B sealed, the inspection ledger seed, and the sieve-window rule G13
("graded draw after the sieve window end; slice not containing the window"; run I's window lies inside B). Is this
the right form of "draws the sieve never saw" and "a slice no challenger sees"? Walk-forward inside A trains on
earlier A blocks, the same for both arms (PLAN BQ-3, BQ-7). Do the read-only aggregates over `[0, 14454)` matter?

Q3. **Counted route.** PLAN B.7: the driver stays DEVELOPMENT-only; the gate collects each arm's sealed pools and
grades once with the grader in counted mode under a `GATE_RESULT` marker, stored only under `gate_state/`. Enough
separation from counted live grades, or does the grader need a third mode (PLAN BQ-1)?

Q4. **Retrain case.** PLAN B.6 case R and B.8: fresh versus stale at lag one origin, tested once; a pass makes
retraining standing with no further tries. Does this test the policy it then applies, given block length (default
600 draws) against Chapter 13's `retrain_after_n_draws` 10 (PLAN BQ-4, OQ-1)?

Q5. **Apply, rollback, stop, allowlist.** PLAN B.9-B.12 and gates G20-G27, G31: is anything left by which a change
could be applied without a PASS, without a record, with a key outside the allowlist, or while stopped; or by which
a try could be spent on an unappliable change?

Q6. **Lane 1 gates.** Are G01-G32 enough for Lane 1 to go to code, and is each one a real red on old code with a
mutant that proves it? Which gate is missing? Is one device per try (G29) necessary, or is a recorded device enough
(PLAN BQ-9)?

Q7. **Lane 2, card and fleet.** PLAN C Lane 2: 2a reads VM101's own card as outside the fleet policy; 2b puts every
fleet dispatch behind one launcher in the order G3 verify, G3 consume, G2 pre, volume, dispatch, G2 post, with
stop conditions and no relaunch. Correct reading of the policy, and enough for its section 7 once wall clock,
session record and counter integrity are built (PLAN BQ-5, BQ-6)? Are F01-F09 the right gates?

Q8. **Lane 3, live route.** PLAN C Lane 3 and gates H01-H13: which parts of the 6-P2 design are required before the
first live cycle and which may follow (PLAN BQ-8)? Is any recorded pre-activation row missing from 3.4?

Q9. **Switch-on sequence.** PLAN D steps 1-12: is the order safe, in particular step 3 (CPU verification on a
development range, no try spent on A or B) before step 10 (try 1 on A), and the live loop (step 6) before apply on
(step 9)? Is any step missing?

Q10. **Step 2 config and the slice (lead note LN-2).** The first challenger carries `step2_config`. Step 2 as
launched tunes on `train_history.json` (`run_scorer_meta_optimizer.sh:142-143`), which is `[0, 14454)` and contains
A and B. Must the gate re-run Step 2 per origin on `[0, T_i)`, or is a config tuned once on draws before 4402
enough, or is neither needed because both arms share the same survivors and history? What gate would prove it?
