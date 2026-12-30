# Checks behind two landings of 2026-12-29: Step 1's rows and the model pair (finisher)

The owner's words, 2026-12-29, 12:57 PM: "Complete the previously identified post-landing verification in isolated copies of the landed commit, including Gate 12 and Gate 22. Preserve the exact failure classifications in the proof record."

**The commits.** `963a0dd` (Step 1's rows, code, row B243) and `de88006` (the judged model beside a refit on all draws, code, row B235). Both landed by the owner's hand; tree, paths and both remotes compared with the staging: equal.

**How.** VM101, processor only, 1:07 to 1:15 PM, one file at a time, each commit in a clean clone of its own under `/mnt/scratch`; nothing ran in main's tree.

| Test file | `963a0dd` | `de88006` | Class |
|---|---|---|---|
| `tests/test_s172_phase4_coordinator.py` (its Gate 22 looks for uncommitted programs) | 63 of 63 | 63 of 63 | green |
| `tests/test_gate12_cleantree_admission.py` | 31 of 31 | 31 of 31 | green |
| `tests/test_step23_runtree_endpoints_proof.py` | 19 passed | 19 passed | green |
| `tests/test_s172_phase5_d1_engine.py` | red | red | **red as main**, not new |

**The one red, by name.** G1 to G15, G16a, G16b and NR of `test_s172_phase5_d1_engine`. On `7416438`, the commit before both landings, the same gates are red with the same text: the three logs are equal line for line once folder names and times are taken out (sha256 begin `ee6cf4ba461ed4e8`, `6d17dae894d9057f`, `07b07266f2c66b9d`). G1 to G16b stop at a stripe that no worker has claimed (`'claimed': False`); NR looks for "17/17 gates green" in the phase 3 test, which counts 18 today. Neither landing touches these programs. No repair is part of this set.

**What this settles.** The two reds of SER8's list that came from uncommitted copies (`ROWS_R4_RED_FILES_SER8.md`): `test_s172_phase4_coordinator` is green on the landed commit, `test_s172_phase5_d1_engine` is red as main. `W-NO-WEAKENING` of the Gate 12 file, red in the copy with the uncommitted rows, is green. **New reds: none.**

**The one case on the graphics card** stands in the model pair's own record (`docs/drafts/m1_model_pair_landing_set_20261229/PROOF_RECORD.md`): green, once, 1:01 PM.

**Not shown by any of this:** a real Step 1, 3, 5 or 6, a real retrain, anything on real draws, anything on hit rate.
