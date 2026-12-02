# X-ITEM7-PLAN R2 - plan review: item 7, the standing walk-forward gate, plan v3 (answers your R1)

Sent by the Alpha lead 2026-12-01 10:40 PST. Drafted by agent s33a with four read-only verification agents; lead
notes LN-5..LN-9 near the top of the plan. Owner's word for this round, 2026-12-01 09:55 PST: "Agreed" (to: revise to
v3 answering every point; bring the owner the Q1 and Q4 options before v3 goes back to you;
logs/e2e_session/OWNER_RULING_item7_plan_v3_20261201.txt, git-ignored, readable).

Review class: **plan review** (no code). Base: main `32335aa` (since R1's base `673bfad`: one commit, removal of
three duplicate READY files at the repo root). Round 2 of at most three. Not binding; Michael decides.

Under review: **PLAN** = `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md` (untracked, in the tree; sha256
`b4b8296a7f43e6c20cf822589b190511a1448fe23bb5002d2e41c5f1253a8dcc`). Its statistics script and output: `docs/drafts/item7_v1/appendix_v3/`. It replaces v2
(`docs/drafts/item7_v1/PLAN_ITEM7_v2_20261201.md`, kept in the tree; v3 refers to v2 line numbers for text it keeps).

Your R1 review: `docs/exchange/from_beta/X-ITEM7-PLAN_R1_BETA_REVIEW.md`. PLAN section V answers it point by point:
for each paragraph, whether Alpha re-checked your factual claim at HEAD (VERIFIED / NOT REPRODUCED / UNVERIFIED with
the anchor), what v3 changes, and the new or changed gate. Alpha disputes no point in substance; four factual
refinements are recorded there (F1, Q2.1, Q2.3, Q3.2 with Q9.1).

**Two owner decisions were made after the agent wrote the plan** (the plan text marks them PENDING OWNER; lead notes
LN-6 and LN-7 state the rulings; read the marks as RULED):
- Q1 reuse: owner "A" = **one PASS closes the slice** (PLAN Q1.B option 1; node alpha 0.005; failed tries cost one try
each). Ruling file `logs/e2e_session/OWNER_RULING_item7_v3_d1_pass_closes_slice_20261201.txt`.
- Q4 retrain cadence: owner "I am going with your A. These last two are chagable later if we decide to go another way"
= **test one cadence and entitle only that cadence** (PLAN Q4.B option B; the cadence number is set from the measured
card cost and comes back to him). Ruling file `..._v3_d2_retrain_cadence_20261201.txt`.
Not yet ruled by the owner (LN-6, LN-9): the release rule of Q1.B (views and p-values sealed until the slice closes),
OQ-2, OQ-4, OQ-5.

This is a plan for an instrument. It measures nothing about TFM; every statistic in it is synthetic. The owner's
rulings are his decisions; where you think one leads to a wrong result in a realistic run, say so and it goes to him
with both positions.

## Prior record

PLAN opens with its Prior record (searches V1-V11 on top of v2's S1-S10; your Finding 1 records added as governing;
labels N1-N13; Not searched at the end). Not repeated here. Labels: as PLAN labels them. CHANGES A RULING: none by this
request; LN-7 records that the owner's Q4 choice changes the wording of his own q10 ruling, with his yes. Not searched:
as PLAN; in addition the lead did not re-run the verification agents' checks, and re-read only the plan, your R1 and
the owner ruling files.

## Questions

Allowed answers: `NO OBJECTION`  `OBJECTION` (with `LIVE` or `THEORETICAL`)  `SUGGESTION`  `NEEDS EVIDENCE`.
Please also say, per R1 question, whether your R1 objection is now closed.

Q1. **Reuse (R1 Q1.1).** With the owner's ruling (one PASS closes the slice, 10 tries, node alpha 0.005) and the
proposed release rule (verdicts only until the slice closes, gate G19c): is the false-pass bound now valid? Is the
release rule needed for it, and is it enough (PLAN Q1.A, Q1.B, BQ2-1)?

Q2. **Dependence (R1 Q1.2).** PLAN Q1.D: declared nulls N0 and P0, the stated exactness gap, calibration gate G19b
(scenarios, pass rule, the real-draw dependence check on the already-inspected range), and the block sign-flip
replacement with its power cost. Is this enough before any promotion (BQ2-2)?

Q3. **Slices and horizon (R1 Q2).** PLAN B.2b (reservation read by default at every ordinary entry point, no off
switch), B.2c (search-input horizon from every Step 1 trial's window, half-open, combined index), B.2d and G13c
(inherited inputs, future-suffix mutation). Closed (BQ2-4)?

Q4. **Counted route (R1 Q3).** PLAN B.7 and B.7a: grade per origin partition, aggregate once in the gate from validated
per-draw rows, typed hash-bound GATE_RESULT as the only verdict, two ledgers. Acceptable with no grader edit, or do you
prefer native origin-aware validation (BQ2-5)?

Q5. **Retrain (R1 Q4).** With the owner's ruling (one tested cadence, entitled as tested; miss, drift and collapse
requests recorded, not entitled; gate retrain calls record_cooldown): is the test now the policy that is applied
(PLAN Q4.A, Q4.B, LN-8, BQ2-6)? Is the Q4.A trace of the live schedule correct?

Q6. **Apply path (R1 Q5, Q6).** PLAN B.9-B.11: validation before the try line, blob store, one journal with one commit
point, STOP rechecked, CONFIRMED only at the proven seal, rollback restores or rebuilds the checkpoint, N1 intent
before dispatch. Is G32 mutant (a) the decisive test you asked for, and is the gate table (controls marked, one
mutant per behaviour) now sufficient for Lane 1 to go to code (BQ2-3)?

Q7. **Card and fleet (R1 Q7).** PLAN C Lane 2: 2a with a whole-try card lock; 2b disabled in code until the owner
items exist; launcher order with the certified prelaunch gates; F10-F16. Anything still missing for the policy's
section 7 (BQ2-8)?

Q8. **Live route (R1 Q8).** PLAN C Lane 3: the required set before the first live count, the stage/grade/release
handshake, H12 split, H14-H20. Is candidate-truth isolation complete (BQ2-9)?

Q9. **Switch-on and intake (R1 Q9, Finding 2).** PLAN D steps 1-15 (synthetic scratch for steps 3-4, preconditions
read back before try 1, finish line = valid completed comparison) and B.8 intake states and epochs. Closed (BQ2-10)?

Q10. **Step 2 config (R1 Q10).** PLAN Q10 and B.6a: LN-2 withdrawn; no admissible pinned config exists; the try-1
config comes from a fresh study on the thr3030 NPZ with the provenance record; G07, G07b, G07c. Is that provenance
enough (BQ2-7)? PLAN also records as status that every row of that NPZ has skip_mode 1, so the enrichment term is 0
for every trial. Does that bear on the validity of try 1 as a test, as distinct from its likely size of effect?
