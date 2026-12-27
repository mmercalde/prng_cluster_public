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
   The folder `live/` at the top of the cache root belongs to the metric receiver. It is not part of the cache and does
   not count toward the 100 MB; the receiver has its own limits.

## Practice records (`o2.practice.v1`, l191a, 2026-12-25)

Finished records of synthetic practice runs, imported while the run goes on. They stand beside the records above, in
the folder `practice/`; `schema_version`, contract version, pinned manifest and rules of `records/` do not change.
`practice/` has the size limits of rule 7 for itself.

- Written by `observation_console/ingest/import_practice.py`, which reads the run's files only and never writes there.
  The experiments are described in `observation_console/ingest/practice_experiments.json`; class `synthetic` only.
- `practice/<experiment>/first.json`, `retrain-<id>.json`: one finished training each, with its four families; a retrain
  also holds WATCHER's decision and both models' hits. Once written, their bytes stay.
- `practice/<experiment>/progress.json`: the counts so far, the pool figures, and what was left out, by name and reason.
  New at every import.
- `practice/SOURCES_SHA256SUMS.txt`: the sha256 of each source file of the finished records. **Made at the import, not
  fixed in the code:** it shows that nothing changed since the import, not that the source was right before it.
  `practice/SHA256SUMS`: the fingerprints of all files in `practice/`; the server leaves out a file that does not match.
- Finished means: for the first training, a whole compare summary without `incomplete` that names an outcome of all four
  families; for a retrain, a final outcome in the approver's record (`completed`, `failed`, `prevented`, `interrupted`),
  no open step in its swap journal, and, if a comparison was made, a whole training folder.
- A part that is not there is `not_recorded` with its reason, never 0, and does not remove the rest of the record.
- Pool figures come from the run's own grades, per pool size, never added together. The estimated chance reads "Not
  yet calibrated" (rule 5). Practice, historical and live figures never share a chart.
- `practice/<experiment>/draw-<date>-<session>.json` (l209a): one draw that is released and whose sealed pools all have their
  grade. The sealed pools as they are (the authoritative record), the raw scores that Step 6 saved with them, the drawn
  number, and the ranking of all numbers where `--rankings` made it, marked `reconstructed`: by
  `scripts/diagnostics/e2e_vote_harness.py`, from files with the sums that the sealed record names, and kept only if its
  first votes are the sealed pools. An open draw is only named in `progress.json`, with its reason. A part that was
  `not_recorded` may be filled by a later import; everything else keeps its bytes.
- `practice/<experiment>/net-first.json`, `net-retrain-<id>.json` (l209a): layers and weight statistics (contract v1.3 blocks) of
  that training's neural net, from the model file whose sum the training's record names.
- `GET /api/o2/practice` returns the trainings and the counts; `GET /api/o2/practice/<kind>/<experiment>/<name>` one chosen
  record, kind `attribution`, `draw`, `net`, `first` or `retrain`. The page is `/training`. The production side stays totals only.
- `training_history` of a family (l232a): where the training ran with the full recording, the page draws every held round of that
  family in its fold, and for the neural net each layer's figures and weight histograms, one choice at a time. A step without a
  finite value stays open and is named; what was left out or refused stands there with its reason. A training without it keeps the
  last ten rounds and says so. The page calculates no figure; it places the 32 counts between the recorded smallest and largest value.
  `GET /api/o2/practice` carries of it only what the closed fold says; the fold asks for the whole training when it is opened (l234a).
- `practice/<experiment>/story.json` (l234a), the run's story, from the run's finished files: `cycles` (each cycle's draw, decision,
  child programs with start and end, Chapter 13's answer from the cycle's own `c13_result.json`), `requests` (each request with
  WATCHER's decision and, once its retrain is final, that retrain's programs, the steps of the switch, how many draws each model was
  made with, and the winner's R squared and settings), `verdicts` (Chapter 14's verdict made after the run, by the sum of the report
  it judges, with its own time; never shown as known during the training). Every entry has a list `missing`: what is not there, and
  why. The file is new at every import, but an entry with nothing missing stays as first imported, with the sums of its sources.
  A run imported before has none; the page says "not recorded at this import".
