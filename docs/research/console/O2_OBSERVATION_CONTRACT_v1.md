# Observation Console O2 - observation record contract v1.1 (2026-12-08)

v1.1 (17:31): Team Beta's three clarifications of 17:29 (no objection to direction): (a) null rule reconciled
with the example, (b) series identity for every measurement, (c) original-artifact trust chain separate from
cache-copy verification. No scope change. `schema_version` stays `o2.v1` (records are additive-compatible).

Binding interface between lane T (producer: extractor and server) and lane V (consumer: browser views).
Changes go through the lead and bump `schema_version`. Based on Beta's addendum section 3.3.

## Files

- SER8 cache root: `~/tfm_observation_cache/` (VM101 build area: `/home/michael/tfm_observation_build/`).
- One record per experiment x model family: `records/<experiment_id>/<family>.json`.
- `cache_manifest.json`: `{"schema_version": "o2.v1", "built_at": ISO, "builder": "<script + git commit>",
  "records": [{"path": "...", "sha256": "...", "bytes": N}]}`.
- SAMPLE records: `observation_console/fixtures/o2_samples/` (lane V writes them to this contract first; labelled `classification: synthetic`, `sample: true`).

## Record (JSON object; all keys present)

Null rule (v1.1): a bare `null` is allowed ONLY as `"value": null` inside a status block whose `status` is not
`recorded` (and then `reason` is required). Every field that can be unknown is a status block
`{"value": ..., "status": ..., "reason": ...}`. No other `null` anywhere.

```json
{
  "schema_version": "o2.v1",
  "classification": "historical",
  "experiment_id": "POST_1",
  "family": "neural_net",
  "source_identity": {"run": "step5_replicates_20261208/POST_1", "code_commit": "6b7f2c3",
    "code_label": "POST", "checkpoint_file": "best_model.pth",
    "fit": {"value": "final_fit", "status": "recorded", "source": "..."},
    "trial": {"value": null, "status": "not_applicable", "reason": "final fit, not an Optuna trial"},
    "split_seed": {"value": 1, "status": "recorded", "source": "run command --split-seed"}},
  "data_identity": {"survivor_file_sha256": "...", "n_features": 89, "split": "train/val/test as recorded"},
  "time": {"measured_at": {"value": null, "status": "not_recorded", "reason": "no per-sample timestamps"},
    "artifact_completed_at": {"value": "ISO", "status": "recorded", "source": "file mtime"},
    "extracted_at": {"value": "ISO", "status": "recorded", "source": "extractor clock"},
    "copied_at": {"value": null, "status": "not_recorded", "reason": "filled by the SER8 copy step"}},
  "provenance": {
    "original_artifacts": [{"role": "checkpoint", "source_path": "/mnt/scratch/...", "sha256": "...",
      "trust_anchor": {"manifest": "STEP5_EXPERIMENTS_SHA256SUMS.txt", "manifest_sha256": "29f2c7e2...",
                       "listed_sha256": "...", "match": true}}],
    "original_verified": true,
    "extractor": {"script": "observation_console/ingest/extract_step5.py", "git_commit": "...", "script_sha256": "..."}},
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
     "series_identity": {"phase": "final_fit", "trial": {"value": null, "status": "not_applicable", "reason": "final fit"},
       "fold": {"value": null, "status": "not_applicable", "reason": "no CV in final fit"},
       "fit_id": "POST_1/neural_net/final_fit", "checkpoint_state": "restored_best"},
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

## Trust chain (v1.1: two separate checks, both required)

1. Original-artifact trust (extractor, on VM101): every source file the record uses is hashed and compared with
   the preservation manifest `STEP5_EXPERIMENTS_SHA256SUMS.txt` (built 2026-12-08 16:13 from the originals,
   manifest sha256 `29f2c7e26268789159e531b4ef05bf3ee59531ca15ee901c30b025cd865b27f7`, row B125). Result:
   `provenance.original_verified`. A file not in the manifest or with a different hash makes it false.
2. Cache-copy trust (server, on SER8): the record file's sha256 is compared with `cache_manifest.json`, whose own
   sha256 is written by the extractor next to it (`cache_manifest.json.sha256`) and checked after the copy.
   Result shown per record as `cache_verified` by the server; it is NOT written into the record.
A record is trusted only if both are true. The two results are shown separately; one never stands in for the other.

## Rules for both lanes

1. A record with `original_verified` false, or `cache_verified` false, is excluded from trusted views and
   comparisons (O2-D); the server lists it under "excluded" with which check failed and why.
2. Historical records never read "stale"; freshness applies only to live channels (finding 3).
3. Points are only recorded samples; no interpolation; gaps stay gaps (O2-E).
4. Different experiments, families, fits, trials, folds and phases are never merged into one series: every
   measurement carries `series_identity` (phase: `final_fit` | `optuna_trial` | `cv_fold`; trial; fold; `fit_id`;
   `checkpoint_state`: `terminal_epoch` | `restored_best` | `intermediate` | status block if unknown).
5. No calibrated probability unless B118 evidence is attached (O2-H). No candidate-level production data.
6. Checkpoints are opened only by the extractor, with `torch.load(weights_only=True)` or the family's
   native loader (CatBoost `.cbm`, LightGBM/XGBoost text/JSON); never in serve.py, never per request.
7. Each record <= 2 MB; cache <= 100 MB; the server refuses larger files with a local error (O2-I).

## Endpoints (v1.2, 18:35, lead; fixes attack finding V-1 / T-1)
- GET /api/o2/index -> list of records with experiment_id, family, trusted (both checks), and an excluded list with the failed check and reason.
- GET /api/o2/record/<experiment_id>/<family> -> one record plus the server-side cache_verified result. Names as lane T built them (serve.py:1042, :1048). Lane V fetches exactly these.

## Weight histograms (v1.3, 19:58, lead; owner 19:57)
Per layer with weights, inside topology.layers[i]: "weights": {"status": "recorded", "source": "checkpoint tensor <key>, saved state only (restored best epoch)", "tensor_key": "...", "count": N, "mean": x, "std": x, "min": x, "max": x, "l2_norm": x, "bins": [edges...], "counts": [...]} with 32 equal bins; bias stats the same under "bias". Saved state only: never labelled as a history. Missing -> status block with reason. Tree families: not_applicable.
