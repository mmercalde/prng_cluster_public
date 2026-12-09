# Observation Console O2 - observation record contract v1 (2026-12-08)

Binding interface between lane T (producer: extractor and server) and lane V (consumer: browser views).
Changes go through the lead and bump `schema_version`. Based on Beta's addendum section 3.3.

## Files

- SER8 cache root: `~/tfm_observation_cache/` (VM101 build area: `/home/michael/tfm_observation_build/`).
- One record per experiment x model family: `records/<experiment_id>/<family>.json`.
- `cache_manifest.json`: `{"schema_version": "o2.v1", "built_at": ISO, "builder": "<script + git commit>",
  "records": [{"path": "...", "sha256": "...", "bytes": N}]}`.
- SAMPLE records: `observation_console/fixtures/o2_samples/` (lane V writes them to this contract first; labelled `classification: synthetic`, `sample: true`).

## Record (JSON object; all keys present; unknown values use a status block, never a bare null)

```json
{
  "schema_version": "o2.v1",
  "classification": "historical",
  "experiment_id": "POST_1",
  "family": "neural_net",
  "source_identity": {"run": "step5_replicates_20261208/POST_1", "code_commit": "6b7f2c3",
    "code_label": "POST", "trial": null, "checkpoint_file": "best_model.pth", "split_seed": 1},
  "data_identity": {"survivor_file_sha256": "...", "n_features": 89, "split": "train/val/test as recorded"},
  "time": {"measured_at": null, "artifact_completed_at": "ISO", "extracted_at": "ISO", "copied_at": null},
  "provenance": [{"role": "checkpoint", "source_path": "/mnt/scratch/...", "sha256": "...",
    "manifest_sha256": "...", "verified": true}],
  "configuration": {
    "selected":   {"value": {}, "status": "recorded", "source": "best_model.meta.json:hyperparameters"},
    "configured": {"value": {}, "status": "recorded", "source": "..."},
    "effective":  {"value": {}, "status": "recorded", "source": "checkpoint tensor shapes"},
    "retained":   {"value": {}, "status": "not_applicable", "reason": "..."}
  },
  "topology": {"status": "recorded", "evidence": "checkpoint_tensor_shapes",
    "layers": [{"name": "input", "width": 89}, {"name": "hidden_1", "width": 191, "linear_params_incl_bias": 17190,
      "activation": {"value": "leaky_relu", "status": "recorded", "source": "meta/config"},
      "normalization": {"value": null, "status": "not_recorded", "reason": "..."}},
      {"name": "output", "width": 1}]},
  "measurements": [
    {"name": "val_loss", "unit": "mse (normalized target)", "scope": "last 10 epochs (round_data_sample)",
     "points": [{"step": 41, "step_kind": "epoch", "value": 0.97, "valid": true}],
     "status": "recorded", "source": "diagnostics_outputs/.../neural_net_diagnostics.json"}
  ],
  "missing": [{"name": "gradient_history", "status": "not_recorded",
               "reason": "no recorder in this code version", "reference": "s154a list item 1"}]
}
```

## Vocabularies (words shown to the user; colour is never the only signal)

- `classification`: `synthetic` | `historical` | `live` (live unused until O3).
- Value `status`: `recorded` | `not_recorded` (family supports it, this run did not record it) |
  `not_applicable` (family has no such quantity) | `invalid` (present but fails a check; give `reason`) |
  `unverified` (provenance check failed; never shown in trusted views).
- Configuration stages: `selected` (Optuna choice), `configured` (passed to the trainer), `effective`
  (as built, from the model artifact), `retained` (after best-model trimming, e.g. CatBoost trees kept).
  No stage is inferred from another; PRE CatBoost shows selected 362/8, effective 200/8, retained 195.

## Rules for both lanes

1. A record whose any provenance `verified` is false, or whose cache sha256 does not match the manifest,
   is excluded from trusted views and comparisons (O2-D); the server lists it under "excluded" with the reason.
2. Historical records never read "stale"; freshness applies only to live channels (finding 3).
3. Points are only recorded samples; no interpolation; gaps stay gaps (O2-E).
4. Different experiments, families, trials and phases are never merged into one series.
5. No calibrated probability unless B118 evidence is attached (O2-H). No candidate-level production data.
6. Checkpoints are opened only by the extractor, with `torch.load(weights_only=True)` or the family's
   native loader (CatBoost `.cbm`, LightGBM/XGBoost text/JSON); never in serve.py, never per request.
7. Each record <= 2 MB; cache <= 100 MB; the server refuses larger files with a local error (O2-I).
