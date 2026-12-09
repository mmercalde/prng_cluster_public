# TEAM BETA → TEAM ALPHA — Step 5 Replicate Findings and Recommended Investigation

**Date:** December 8, 2026  
**Subject:** Post-R-22 training results and Chapter 14 research opportunities  
**Classification:** Research recommendations — no implementation authority or change to build order.

## 1. Neural network performance

The NN is showing encouraging relative performance:

- Positive R² in 10 of 11 experiments.
- Positive R² in all six POST-R-22 experiments.
- Winner in three of six POST experiments, compared with one of five PRE experiments.
- Median R² increased from +0.001601 to +0.002637.

The groups overlap, and unmatched splits prevent attributing these improvements specifically to R-22.

## 2. CatBoost — priority investigation

Beta inspected the exact POST source at `6b7f2c3`, `meta_prediction_optimizer_anti_overfit.py:1328–1333`.

The `tree_count` field represents the actual retained trees after CatBoost's best-model selection, rather than the configured iteration count.

However, the magnitude of the reduction is noteworthy:

| Run | Configured | Retained |
|---|---:|---:|
| Rerun | 524 | 155 |
| POST_1 | 619 | 50 |
| POST_2 | 374 | 37 |
| POST_3 | 625 | 5 |
| POST_4 | 234 | 6 |
| POST_5 | 350 | 21 |

**Recommended:** Load the archived PRE CatBoost checkpoints and recover their `tree_count_` values. Compare actual retained complexity, effective parameters, best iterations and validation curves across both groups.

Determine whether this behavior existed before R-22. Do not assume that best-model trimming represents a defect.

## 3. Neural network diagnostic investigation

Extract and compare the existing records from all eleven experiments:

- Optuna-selected versus effective architecture.
- Training and validation loss curves.
- Layer-specific gradient norms and activation health.
- Feature attribution and unused features.
- Best epoch and early-stopping behavior.
- Weight distributions, where retained.
- Effective learning rate, dropout and normalization settings.

Determine whether similar NN performance is being achieved through substantially different architectures or feature relationships.

Also investigate XGBoost's lower POST median and the missing chosen/built record (B121).

## 4. Feature and target limitations

Run 2c contained:

- 89 input features.
- 37 constant features (41.6%).
- 52 nonconstant features.
- A narrow target distribution.

Investigate whether the constant features result from the selected window geometry, feature definitions or another condition.

This is a Chapter 14 research opportunity, not grounds for prematurely modifying the feature schema.

## 5. Scientific Observation Console — SER8

These eleven completed experiments provide an excellent initial real-data collection for Phase O2 of the Observation Console.

Beta recommends preserving all available diagnostic records and checkpoints for historical comparison.

Of particular interest is a dynamic **Effective Neural Architecture** visualization supporting:

- Checkpoint-derived network topology.
- Selected versus effective architecture comparison.
- Layer-specific gradient and activation visualization.
- Side-by-side experiment comparison.
- Historical replay of training evolution, where recorded.
- Eventually, bounded live observation without interfering with training.

This extends our existing Console proposal. Missing measurements must be identified as unavailable rather than reconstructed or simulated as real data.

## 6. Recommended research sequence

1. Extract PRE CatBoost retained tree counts.
2. Compare CatBoost validation behavior.
3. Compare effective NN architectures across experiments.
4. Compare existing Chapter 14 diagnostic records.
5. Investigate XGBoost's effective configuration and retained rounds.
6. Conduct a controlled PRE/POST comparison using identical split indices, controlled random seeds and equivalent computational budgets.

Items 1–5 should initially be read-only investigations using existing artifacts, avoiding unnecessary GPU expenditure.

## 7. Governing research philosophy

TFM is functional mimicry, not PRNG state reversal or seed recovery. It is not attempting universal prediction.

Its purpose is to evolve continuously, discover windows of opportunity, recognize when useful predictive structure emerges and capitalize on those opportunities.

An unsuccessful training experiment is information for subsequent learning, not a verdict on TFM.

**Beta's recommendation:** Extract the scientific value from these eleven experiments before commissioning additional replicates. These records are precisely the type of evidence Chapter 14 and our Scientific Observation Console were designed to investigate.

Reconcile these recommendations against the existing master TODO before creating new work items. Preserve the current owner-approved development sequence.

**Team Beta**