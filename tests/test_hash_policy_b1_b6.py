#!/usr/bin/env python3
"""[hash policy B1-B6, task s47h; fix-up s53f after attack s50x, 2026-12-02] file hashes recorded
on the Step 0-6 path.

Owner ruling logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt: hashes are policy, added
as fields to records that already exist (survey SURVEY_FILE_HASH_20261202.md, group B, items B1-B6),
with the owner's yes of 11:20 (B5 in every survivor_source mode) and 11:56 (Step 1 fails when the
dataset bytes it read differ from the frozen digest; Step 6 refuses by name when the model file
Step 5 recorded is missing). Every gate runs the real code path, CPU only:

  B1  window_optimizer.run_bayesian_optimization (coordinator faked): agent_metadata.output_hashes
      holds the sha256 of train_history.json and holdout_history.json as they are on disk, and
      the two files are byte-identical to what json.dump(indent=2) wrote before.
  B2  same run: agent_metadata.inputs[0] keeps {"file", "required"} and adds "hash" of the dataset:
      the run's frozen digest when the dataset is frozen (hash_source run_freeze, and
      split_read_hash = sha256 of the bytes the split read, equal to it), else the sha256 of the
      bytes the split read (hash_source split_read, no split_read_hash key).
  W2  same run, frozen, the dataset file changed after the freeze, with the fake search running the
      REAL study-body writers (window_optimizer_bayesian.create_incremental_save_callback and
      finalize_incremental_output on a 1-trial Optuna study, as attack s56y p1_w2_leftovers.py):
      the child exits non-zero with Step1DatasetHashMismatchError (STEP1_DATASET_HASH_MISMATCH,
      "before dispatching the window search"); the coordinator is never constructed and
      optimize_window (where coverage is certified and the chunk linked) is never entered; no
      optimal_window_config.json is written, and earlier train/holdout history files are untouched.
      (R2 fix, Beta Q13 / s60x P2-1) same with the frozen file removed right after the freeze: the
      precheck's read raises FileNotFoundError at the same pre-dispatch boundary.
  W2R (attack s56y F1/F2, "no second read") frozen, and the fake search rewrites the dataset file
      while it "runs": Step 1 completes on the bytes checked before dispatch: train/holdout are the
      split of those bytes, inputs[0].hash = split_read_hash = the frozen digest, and the TRSE
      confirmed-window entry's dataset.sha256 is the frozen digest (not the file as it is now).
  B3  same run with a trse_context.json: the confirmed-window entry carries context_file_sha256 =
      sha256 of the context file, beside context_dataset_sha256.
  B4  Step 5 CLI (meta_prediction_optimizer_anti_overfit.py, lightgbm, 1 trial): the sidecar's
      data_context.lottery_data = {file, file_sha256 of --lottery-data}; training_input unchanged.
  B5  Step 6 CLI. scored sealed: no step5_identity (recorded, runs) / matching (runs) / foreign
      (refused). Foreign checkpoint also refused in scored unsealed, intersection unsealed and
      intersection sealed: exit 1, one refusal line identical across the four modes apart from the
      run folder, no canonical file, no ledger. Settings block (config_id_for input) unchanged.
  W3  Step 6 CLI, checkpoint file missing, sidecar records step5_identity.checkpoint_sha256:
      "STEP 6 REFUSED: no model was loaded", exit 1, nothing written; scored sealed and
      intersection, with and without --no-require-schema. With no step5_identity: exit code,
      canonical file (appended hash entries aside) and ledger equal to 75dc413's.
  W4  B5 refusal (foreign and missing) with an earlier canonical predictions/next_draw_prediction.json
      in place: moved unchanged to predictions/history/retired_after_refusal_*.
      (R2 fix, Beta Finding 2 / Q10) also truncated and wrong_format: the checkpoint bytes were
      replaced, the loader raises on them and the boundary check refuses by name with the same
      retirement (no traceback).
      (s58h) B5 also: a foreign value sharing 63 hex digits with the real sha256 is refused (MZ1); a
      matching run with an earlier canonical file in place does NOT retire it (MZ3). W3 also: a
      signal-gate-blocked sidecar that carries step5_identity keeps exit 3, no refusal (MZ2).
  B6  Step 6 CLI: agent_metadata.inputs keeps the two legacy entries unchanged and appends exactly
      {file, hash, required, role} per file read, in this order and count: step6_config,
      [upstream_config], survivors (forward or scored), [survivors_reverse], lottery_history,
      model_sidecar, model_checkpoint; hash = sha256 of that file; file relative to the working
      directory when under it, else absolute (W9).
      (R2 fix, Beta Finding 3 / Q17) the two config files from_json parsed (--config and the
      upstream prng_type/mod file, when it loads), hashed from the one read of their bytes; a
      config whose k changed records the changed bytes' sha and votes the changed k.
      Cases: intersection with --survivors-reverse, scored (hash = w2 binding scored_file_sha256),
      the changed-k config, intersection with the models folder outside the working directory;
      (s58h, attack s56y F4) --models-dir spelled through a symlink to the run folder: recorded
      relative (real paths).
  ENC (W5) every read the build changed from text to bytes (Step 1 split and TRSE context, Step 5
      --lottery-data, Step 6 sidecar, forward, reverse, history, and the two config reads of the
      R2 fix) goes through one helper per module;
      each helper, on 14 inputs in 2 locales, parses or raises exactly what 75dc413's text-mode
      json.load(open(p)) did, and returns the raw bytes / their sha256. 75dc413 is checked to
      have had those 9 text-mode reads. The helper site counts include the holdout read in Step 5
      and the three strict scored-input reads in Step 6
      (window_optimizer: _read_json_bytes, which parses with _parse_json_bytes; the split parses the
      pre-dispatch bytes with _parse_json_bytes). End to end (s58h, attack s56y MZ4): Step 6 with a
      BOM-prefixed --lottery-history, --survivors-forward, --survivors-reverse and model sidecar,
      each gives 75dc413's (exit code, canonical file written). Static (s58h, MZ4): each module has
      exactly 75dc413's json.load/json.loads calls minus the reads replaced plus the helper's one, so a site
      that calls the helper and parses the bytes again is red (a BOM input cannot show it: the helper
      raises before the reparse runs).

Mutants (run by `python3 tests/test_hash_policy_b1_b6.py`, after the gates, side by side): one
text change (or one ordered set of changes) each to a .src copy (never the .py); each must turn its
target gate red.

Run: python3 tests/test_hash_policy_b1_b6.py [--only B1,B5] [--no-mutants] [--jobs N]
     or pytest tests/test_hash_policy_b1_b6.py (gates only).
Work dir: logs/test_hash_policy_b1_b6/ (git-ignored). Never commits, never launches anything.
"""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""   # CPU only, set before anything imports torch
REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
WORK = REPO / "logs" / "test_hash_policy_b1_b6"
BASE = "75dc413"   # the text-mode reads (= d6b4235 for the three product files)
MUTANT = os.environ.get("HASH_MUTANT", "")
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", S88_FORCE_LGBM_CPU="1", PYTHONDONTWRITEBYTECODE="1",
           PYTHONPATH=str(REPO))
ENV.pop("HASH_MUTANT", None)

PG, WO, MPO = "prediction_generator.py", "window_optimizer.py", "meta_prediction_optimizer_anti_overfit.py"
_B5_MISMATCH_LINE = '    if ck_sha != want:\n        return (f"the model checkpoint loaded'
_B5_CALL = "        _b5_refusal = _b5_checkpoint_refusal(generator, _ck_path, _ck_sha)\n"
# R2 fix, Beta Finding 2 / Q10: the checkpoint-boundary check, before the loader
_B5_PRE_CMP = "                if _pre_ck_sha is not None and _pre_ck_sha != _want_pre:\n"
# R3 fix, attack s66x A1/A2: the boundary hash goes through _boundary_checkpoint_sha256
_B5_PRE_SHA = "                    _pre_ck_sha = _boundary_checkpoint_sha256(_pre_ck_path)\n"
_B5_BOUNDARY_REFUSAL = (
    "        return _checkpoint_boundary_refusal(logger, str(e))\n"
    "    except NNNormalisationError as e:\n")  # Strict W2 also calls the refusal helper.

# [R3 fix, attack s66x A3] a child that runs Step 6 with load_model_from_sidecar wrapped: on
# entry it replaces the checkpoint (which passed the boundary hash) with a loadable foreign file
# of other bytes, then calls the real loader. The post-load B5 comparison must refuse it.
B5_SWAP_CHILD = r'''
import json, os, sys
from pathlib import Path
src, real = sys.argv[1:3]
sys.argv = [real] + sys.argv[3:]
code = open(src).read()
g = {"__name__": "not_main", "__file__": real}
exec(compile(code, real + "@src", "exec"), g)
_orig_load = g["load_model_from_sidecar"]

def _swapped_load(models_dir, *a, **k):
    meta = json.loads((Path(models_dir) / "best_model.meta.json").read_text())
    from models.inference_bundle import resolve_checkpoint_path
    cp = Path(resolve_checkpoint_path(models_dir, meta))
    cp.write_bytes((Path(models_dir).parent / "foreign_best_model.txt").read_bytes())
    return _orig_load(models_dir, *a, **k)

g["load_model_from_sidecar"] = _swapped_load
sys.exit(g["main"]())
'''

# [R4 fix, attack s68x S1] a child that runs Step 6's main() with models.inference_bundle
# poisoned in sys.modules after the module loaded (how = "none": ModuleNotFoundError;
# "empty": ImportError). The import inside __init__ must refuse by name — not traceback
# through UnboundLocalError — with the same retirement and exit 1.
W4_IMPORT_CHILD = r'''
import sys, types, importlib.abc, importlib.machinery
src, real, how = sys.argv[1:4]
sys.argv = [real] + sys.argv[4:]
g = {"__name__": "not_main", "__file__": real}
exec(compile(open(src).read(), real + "@src", "exec"), g)
if how in ("none", "empty"):
    sys.modules["models.inference_bundle"] = (types.ModuleType("models.inference_bundle")
                                              if how == "empty" else None)
else:
    # [R5 fix, attack s70x H1] the module is found but its body fails while it runs: a
    # SyntaxError (a partial deploy) or a RuntimeError — not an ImportError
    sys.modules.pop("models.inference_bundle", None)
    import models
    if hasattr(models, "inference_bundle"):
        delattr(models, "inference_bundle")

    class _Broken(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path, target=None):
            if name == "models.inference_bundle":
                return importlib.machinery.ModuleSpec(name, self)
        def create_module(self, spec):
            return None
        def exec_module(self, m):
            if how == "syntax":
                raise SyntaxError("simulated partial deploy of models/inference_bundle.py")
            raise RuntimeError("simulated import-time failure in models/inference_bundle.py")
    sys.meta_path.insert(0, _Broken())
sys.exit(g["main"]())
'''

# [R4 fix, attack s68x S4] a child whose resolve_checkpoint_path returns a path that does not
# exist on its FIRST call (the boundary); the real rule serves the later calls (the post-load
# B5 re-read). The boundary's FileNotFoundError pass-through must keep the W3 path: the loader's
# own rule finds the real checkpoint and the run votes. MC2_fnf_refused removes the pass-through
# and refuses at the boundary instead.
W4_VANISH_CHILD = r'''
import sys
src, real = sys.argv[1:3]
sys.argv = [real] + sys.argv[3:]
g = {"__name__": "not_main", "__file__": real}
exec(compile(open(src).read(), real + "@src", "exec"), g)
import models.inference_bundle as ib
_orig_resolve = ib.resolve_checkpoint_path
_calls = {"n": 0}

def _vanish_first(models_dir, meta):
    _calls["n"] += 1
    if _calls["n"] == 1:
        return meta["checkpoint_path"] + ".vanished"
    return _orig_resolve(models_dir, meta)

ib.resolve_checkpoint_path = _vanish_first
sys.exit(g["main"]())
'''
_WO_PRECHECK = "    _lottery_raw, _split_read_sha, _frozen_sha = _step1_dataset_precheck(lottery_file, output_config)\n"
_WO_SPLIT_FALLBACK = ("    if _lottery_raw is None:   # not frozen and unreadable before dispatch: read here, as before\n"
                      "        lottery_data, _lottery_raw = _read_json_bytes(lottery_file)\n"
                      "        _split_read_sha = hashlib.sha256(_lottery_raw).hexdigest()\n"
                      "    else:\n        lottery_data = _parse_json_bytes(_lottery_raw)\n")

# name: (file, old text, new text, target gate, what it breaks)
MUTANTS = {
    "MB1_wrong": (WO, '_history_sha256[_hname] = "sha256:" + hashlib.sha256(_hbytes).hexdigest()',
                  '_history_sha256[_hname] = "sha256:" + hashlib.sha256(_lottery_raw).hexdigest()',
                  "B1", "history hash taken of the dataset bytes, not the file written"),
    "MB1_missing": (WO, 'optimal_config["agent_metadata"]["output_hashes"] = _history_sha256', 'pass',
                    "B1", "output_hashes not recorded"),
    "MB2_wrong": (WO, '    split_read_sha = hashlib.sha256(raw).hexdigest()\n',
                  '    split_read_sha = hashlib.sha256(raw[:-1]).hexdigest()\n',
                  "B2", "dataset hash not of the bytes the split read"),
    "MB2_reread": (WO, '        frozen_sha = _run_frozen_sha(lottery_file)\n', '        frozen_sha = None\n',
                   "B2", "frozen digest ignored (hash_source split_read under a freeze)"),
    "MW2_norecord": (WO, '_dataset_input["split_read_hash"] = "sha256:" + _split_read_sha', 'pass',
                     "B2", "split_read_hash not recorded next to the frozen digest"),
    "MW2_always": (WO, '    if _frozen_sha:\n        _dataset_input["split_read_hash"]',
                   '    if True:\n        _dataset_input["split_read_hash"]',
                   "B2", "split_read_hash also written without a freeze (unfrozen case changed)"),
    "MW2_nofail": (WO, "    if frozen_sha and frozen_sha != split_read_sha:", "    if False:",
                   "W2", "a dataset changed after the freeze is split and recorded"),
    # [s58h, attack s56y F1/F2] the check back where s53f had it: after the search, at the split
    "MW2_late": (WO, ((_WO_PRECHECK, "    _lottery_raw = _split_read_sha = _frozen_sha = None\n"),
                      (_WO_SPLIT_FALLBACK,
                       "    if _lottery_raw is None:\n"
                       "        _lottery_raw, _split_read_sha, _frozen_sha = _step1_dataset_precheck(lottery_file, output_config)\n"
                       "        lottery_data = _parse_json_bytes(_lottery_raw)\n")), None,
                 "W2", "(attack s56y F1/F2) dataset checked at the split, after the search wrote its files"),
    "MW2_reread_split": (WO, "        lottery_data = _parse_json_bytes(_lottery_raw)\n",
                         "        lottery_data, _lottery_raw = _read_json_bytes(lottery_file)\n",
                         "W2R", "the split reads the dataset file again (not the bytes checked)"),
    "MW2_trse_reread": (WO, "            _ds = _trse_ds_ident_b(_lottery_raw, lottery_file)\n",
                        "            _ds = __import__('trse_context_io').dataset_identity(lottery_file)\n",
                        "W2R", "(attack s56y (e)) the TRSE dataset identity re-reads the file"),
    "MB3_wrong": (WO, '"context_file_sha256":    hashlib.sha256(_ctx_raw).hexdigest(),',
                  '"context_file_sha256":    hashlib.sha256(open(lottery_file, "rb").read()).hexdigest(),',
                  "B3", "context hash taken of the dataset file"),
    "MB3_missing": (WO, '"context_file_sha256":    hashlib.sha256(_ctx_raw).hexdigest(),', '',
                    "B3", "context_file_sha256 not recorded"),
    "MB4_wrong": (MPO, '"file_sha256": hashlib.sha256(_lottery_raw).hexdigest()}',
                  '"file_sha256": hashlib.sha256(open(args.survivors, "rb").read()).hexdigest()}',
                  "B4", "lottery_data hash taken of the --survivors file"),
    "MB4_missing": (MPO, "    optimizer.data_context['lottery_data'] = {", "    _unused_b4 = {",
                    "B4", "lottery_data not recorded"),
    "MB5_nocheck": (PG, ((_B5_PRE_CMP, _B5_PRE_CMP.replace(
                              "if _pre_ck_sha is not None and _pre_ck_sha != _want_pre:", "if False:")),
                         (_B5_MISMATCH_LINE, _B5_MISMATCH_LINE.replace("if ck_sha != want:", "if False:"))),
                    None, "B5", "checkpoint check removed (boundary and post-load): a foreign checkpoint votes"),
    "MB5_wrong": (PG, "    return cp, file_sha256(cp)",
                  "    return cp, file_sha256(Path(models_dir) / 'best_model.meta.json')",
                  "B5", "checkpoint hash taken of the sidecar"),
    "MX2_sealonly": (PG, ((_B5_PRE_CMP, _B5_PRE_CMP.replace(
                               "if _pre_ck_sha is not None and _pre_ck_sha != _want_pre:", "if False:")),
                          (_B5_CALL, _B5_CALL.rstrip("\n") + " if args.seal_pool_ledger is not None else None\n")),
                     None, "B5", "(attack MX2) refusal only on sealed runs"),
    "MB5_scoredonly": (PG, ((_B5_PRE_CMP, _B5_PRE_CMP.replace(
                                 "if _pre_ck_sha is not None and _pre_ck_sha != _want_pre:", "if False:")),
                            (_B5_CALL,
                             _B5_CALL.rstrip("\n") + " if config.survivor_source == 'scored' else None\n")),
                       None, "B5", "refusal only with survivor_source scored (owner 11:20 not built)"),
    "MW3_skip": (PG, '    if generator.model is None:\n        return (f"no model was loaded',
                 '    if False:\n        return (f"no model was loaded',
                 "W3", "missing recorded checkpoint not refused (traceback / mean fallback)"),
    "MW3_all": (PG, "    if not isinstance(want, str):\n        return None\n",
                "    if not isinstance(want, str):\n        want = ''\n",
                "W3", "refusal also without step5_identity (today's behaviour changed)"),
    "MW4_noretire": (PG, "            _retire_canonical_prediction(logger)\n            logger.error(f\"STEP 6 REFUSED: {_b5_refusal}\")",
                     "            pass\n            logger.error(f\"STEP 6 REFUSED: {_b5_refusal}\")",
                     "W4", "earlier canonical file left in place on a B5 refusal"),
    "MB6_missing": (PG, "            ] + _read,", "            ],", "B6", "read files not listed"),
    # History has a dedicated digest shared by the strict seal and the input record.
    "MB6_wrong": (PG, '        _hash_inputs.append(("lottery_history", args.lottery_history, history_sha))',
                  '        _hash_inputs.append(("lottery_history", args.lottery_history, '
                  '_read_json_hashed(survivors_path)[1]))',
                  "B6", "history entry carries the survivors file's hash"),
    "MX1_dup": (PG, "            ] + _read,", "            ] + _read + _read,",
                "B6", "(attack MX1) hashed inputs listed twice"),
    "MX3_reverse": (PG, '_hash_inputs.append(("survivors_reverse", args.survivors_reverse, _sha))',
                    '_hash_inputs.append(("survivors_reverse", args.survivors_reverse, '
                    '_read_json_hashed(args.survivors_forward)[1]))',
                    "B6", "(attack MX3) reverse entry carries the forward file's hash"),
    "MB6_scored": (PG, 'args._w2_identity["training_input_binding"]["scored_file_sha256"]))',
                   'args._w2_identity["sidecar_sha256"]))',
                   "B6", "scored entry carries another hash than the W2 binding's scored_file_sha256"),
    "MW9_abs": (PG, "    return os.path.relpath(a, cwd) if under and a != cwd else a\n", "    return a\n",
                "B6", "(W9) absolute path for a file under the working directory"),
    "MW9_spelling": (PG, "    a = os.path.realpath(str(fp))\n    cwd = os.path.realpath(os.getcwd())\n",
                     "    a = os.path.abspath(str(fp))\n    cwd = os.path.abspath(os.getcwd())\n",
                     "B6", "(attack s56y F4) path spelling decides relative/absolute (s53f code)"),
    "MW9_rel": (PG, "    return os.path.relpath(a, cwd) if under and a != cwd else a\n",
                "    return os.path.relpath(a, cwd)\n",
                "B6", "(W9) relative ../ path for a file outside the working directory"),
    "MW5_pg": (PG, "    return json.loads(io.TextIOWrapper(io.BytesIO(raw)).read()), hashlib.sha256(raw).hexdigest()",
               "    return json.loads(raw), hashlib.sha256(raw).hexdigest()",
               "ENC", "Step 6 bytes parse (the s47h code): BOM/UTF-16 now accepted"),
    "MW5_pg_utf8": (PG, "    return json.loads(io.TextIOWrapper(io.BytesIO(raw)).read()), hashlib.sha256(raw).hexdigest()",
                    "    return json.loads(raw.decode('utf-8')), hashlib.sha256(raw).hexdigest()",
                    "ENC", "Step 6 always UTF-8 (differs from text mode in an ASCII locale)"),
    "MW5_wo": (WO, "    return json.loads(io.TextIOWrapper(io.BytesIO(raw)).read())\n",
               "    return json.loads(raw)\n", "ENC", "Step 1 bytes parse (the s47h code)"),
    "MW5_mpo": (MPO, "    return json.loads(io.TextIOWrapper(io.BytesIO(raw)).read()), raw",
                "    return json.loads(raw), raw", "ENC", "Step 5 bytes parse (the s47h code)"),
    # [s58h] attack s56y F3: the four B1-B6 V2 mutants that survived, now killed
    # [R2 fix] the boundary check refuses first, so MZ1 must weaken both comparisons
    "MZ1_B5_PREFIX": (PG, ((_B5_PRE_CMP, "                if (_pre_ck_sha or '')[:12] != _want_pre[:12]:\n"),
                           ("    if ck_sha != want:\n", "    if (ck_sha or '')[:12] != want[:12]:\n")),
                      None, "B5", "(attack s56y MZ1) B5 compares a 12-hex prefix, not the full sha256"),
    "MZ2_GATE_REFUSED": (PG, "    if getattr(generator, '_signal_gate_blocked', False):\n        return None\n",
                         "    if False:\n        return None\n",
                         "W3", "(attack s56y MZ2) signal-gate skip with step5_identity refused instead of exit 3"),
    "MZ3_RETIRE_ALWAYS": (PG, _B5_CALL, _B5_CALL + "        _retire_canonical_prediction(logger)\n",
                          "B5", "(attack s56y MZ3) every run moves the earlier canonical file to history"),
    "MZ4_FWD_REPARSE": (PG, "        survivors_forward = data if isinstance(data, list) else data.get('survivors', data)\n"
                            "        survivors_path = args.survivors_forward\n",
                        "        data = json.loads(open(args.survivors_forward, 'rb').read())\n"
                        "        survivors_forward = data if isinstance(data, list) else data.get('survivors', data)\n"
                        "        survivors_path = args.survivors_forward\n",
                        "ENC", "(attack s56y MZ4) forward site reparses the bytes after the helper"),
    # The parity case takes the off branch of the history read.
    "MW5_site": (PG, "            data, history_sha = _read_json_hashed(args.lottery_history)",
                 "            with open(args.lottery_history, 'rb') as _f:\n                _rb = _f.read()\n"
                 "            data, history_sha = json.loads(_rb), hashlib.sha256(_rb).hexdigest()",
                 "ENC", "one site bypasses the helper"),
    # R2 fix, Beta Q13 / s60x P2-1: a frozen dataset removed right after the freeze must fail
    # before dispatch; with the raise removed the split reads the missing file after the search
    "MW2_unreadable": (WO, "        if frozen_sha:\n            raise\n", "        if False:\n            raise\n",
                       "W2", "(R2 fix) an unreadable frozen dataset is split after dispatch instead of refused"),
    # R2 fix, Beta Finding 2 / Q10: the checkpoint boundary check before the loader
    # [R3 fix, attack s66x A7] the kill is rc -11, a segfault, on the CPU-forced env too
    "MT1_preload_hash": (PG, _B5_PRE_SHA, "                    _pre_ck_sha = None\n",
                         "W4", "(R2 fix) boundary hash removed: a truncated recorded checkpoint segfaults "
                         "(rc -11), on the CPU-forced env too"),
    "MT2_preload_compare": (PG, _B5_PRE_CMP, _B5_PRE_CMP.replace(
        "if _pre_ck_sha is not None and _pre_ck_sha != _want_pre:", "if False:"),
        "W4", "(R2 fix) boundary comparison removed: a truncated recorded checkpoint segfaults "
        "(rc -11), on the CPU-forced env too"),
    "MT3_no_retire": (PG, _B5_BOUNDARY_REFUSAL, "        return 1\n    except NNNormalisationError as e:\n",
                      "W4", "(R2 fix) the named boundary refusal is removed (plain rc 1): killed by the "
                      "missing STEP 6 REFUSED line; the earlier canonical file also stays in place"),
    # R3 fix, attack s66x A1/A2: a checkpoint that exists but cannot be hashed (unreadable, a
    # directory, a FIFO, any non-regular file) is refused by name; one mutant per case
    "MT4_blocking_open": (PG, '        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))\n',
                          "        fd = os.open(path, os.O_RDONLY)\n",
                          "W4", "(R3 fix, s66x A2) the boundary opens blocking again: a FIFO at the "
                          "checkpoint path blocks Step 6"),
    "MT5_unhashable": (PG, "    except (OSError, ValueError) as e:\n"
                          "        raise _CheckpointIdentityRefusal(\n"
                          '            f"the model checkpoint ({path}) could not be opened to hash "\n'
                          '            f"({type(e).__name__}: {e})")\n',
                       "    except (OSError, ValueError):\n"
                       "        raise\n",
                       "W4", "(R3 fix, s66x A1) the open-error refusal removed: the unreadable case is "
                       "refused with the verify wording instead of the open wording (the raw error is "
                       "PermissionError at _boundary_checkpoint_sha256's os.open, not in the loader)"),
    "MT6_noregcheck": (PG, "        if not stat.S_ISREG(os.fstat(fd).st_mode):\n", "        if False:\n",
                       "W4", "(R3 fix, s66x A1) the regular-file test removed: the directory case is "
                       "refused with the hash-read wording instead of the regular-file wording (the raw "
                       "error is IsADirectoryError at the boundary read, not in the loader)"),
    # [R4 fix, attack s68x S2] Beta Q14's MQ4 shape at the checkpoint: the regular-file test also
    # lets FIFOs through, so a FIFO checkpoint is hashed (and, with a live writer, drained)
    # instead of refused as a non-regular file
    "MC1_fifo_through": (PG, "        if not stat.S_ISREG(os.fstat(fd).st_mode):\n",
                         "        _m = os.fstat(fd).st_mode\n"
                         "        if not stat.S_ISREG(_m) and not stat.S_ISFIFO(_m):\n",
                         "W4", "(R4 fix, s68x S2) the checkpoint regular-file test also lets FIFOs through: "
                         "a FIFO checkpoint is refused by digest mismatch (and drained), not by name"),
    # [R4 fix, attack s68x S4] the FileNotFoundError pass-through removed: a checkpoint missing at
    # the open is refused at the boundary instead of keeping the W3 "no model was loaded" path
    "MC2_fnf_refused": (PG, "    except FileNotFoundError:\n        raise\n    except (OSError, ValueError) as e:\n",
                        "    except (OSError, ValueError) as e:\n",
                        "W4", "(R4 fix, s68x S4) the FileNotFoundError pass-through removed: a checkpoint "
                        "missing at the open is refused at the boundary instead of the W3 path"),
    # [R4 fix, attack s68x S1] the import refusal removed: an unimportable models.inference_bundle
    # is swallowed instead of refused by name
    "MS5_import_swallow": (PG, "                except Exception as e:\n"
                               "                    raise _CheckpointIdentityRefusal(\n"
                               '                        f"the model checkpoint ({checkpoint_path}) could not be verified: "\n'
                               '                        f"models.inference_bundle is not importable ({type(e).__name__}: {e})")\n',
                           "                except Exception:\n"
                           "                    pass\n",
                           "W4", "(R4 fix, s68x S1) the import refusal removed: an unimportable "
                           "models.inference_bundle is swallowed instead of refused by name"),
    # [R5 fix, attack s70x H1] the import catch narrowed back to ImportError (R4's shape): a
    # SyntaxError or RuntimeError while the module body runs escapes __init__ as a traceback and
    # the earlier canonical file stays in place
    "MS8_import_narrow": (PG, "                # SyntaxError from a partial deploy, a RuntimeError), not only ImportError\n"
                              "                except Exception as e:\n",
                          "                # SyntaxError from a partial deploy, a RuntimeError), not only ImportError\n"
                          "                except ImportError as e:\n",
                          "W4", "(R5 fix, s70x H1) the import catch narrowed back to ImportError: a SyntaxError "
                          "or RuntimeError importing models.inference_bundle tracebacks instead of the named "
                          "refusal"),
    # [R4 fix, attack s68x S3] the mid-hash read error refusal removed: proc_mem's EIO is refused
    # by the verify catch instead of the hash catch, so the refusal wording differs
    "MS6_hash_read_error": (PG, "    except OSError as e:\n"
                                "        raise _CheckpointIdentityRefusal(\n"
                                '            f"the model checkpoint ({path}) could not be hashed "\n'
                                '            f"({type(e).__name__}: {e})")\n',
                            "    except OSError:\n"
                            "        raise\n",
                            "W4", "(R4 fix, s68x S3) the mid-hash read error refusal removed: proc_mem's EIO "
                            "is refused with the verify wording instead of the hash wording"),
    # [R4 fix, attack s68x S3] the resolve/hash OSError refusal in __init__ removed: the locked
    # parent directory's PermissionError tracebacks
    "MS7_verify_oserror": (PG, "                except OSError as e:\n"
                               "                    # [R4 fix, attack s68x S3] any other error while resolving the recorded\n"
                               "                    # checkpoint (a locked parent directory's PermissionError) is refused by\n"
                               "                    # name with the same retirement and exit 1 as a digest mismatch\n"
                               "                    raise _CheckpointIdentityRefusal(\n"
                               '                        f"the model checkpoint ({checkpoint_path}) could not be verified "\n'
                               '                        f"({type(e).__name__}: {e})")\n',
                           "                except OSError:\n"
                           "                    raise\n",
                           "W4", "(R4 fix, s68x S3) the resolve/hash OSError refusal removed: the locked parent "
                           "directory's PermissionError tracebacks"),
    # R3 fix, attack s66x A3: the post-load B5 comparison, reached alone by the swapped-checkpoint
    # gate case (B5POST)
    "MB5_postload": (PG, "    if ck_sha != want:\n", "    if False:\n",
                     "B5POST", "(R3 fix, s66x A3) post-load comparison removed: a checkpoint swapped "
                     "after the boundary hash votes"),
    # R2 fix, Beta Finding 3 / Q17: the config files Step 6 parsed are B6 inputs
    "MB6_config_missing": (PG, 'list(getattr(config, "_config_hash_inputs", [])) + ', '',
                           "B6", "(R2 fix) config files not recorded as B6 inputs"),
    "MB6_upstream_missing": (PG, '        _config_hash_inputs.append(("upstream_config", upstream_config, _up_sha))',
                             '        pass',
                             "B6", "(R2 fix) upstream config not recorded as a B6 input"),
}


class GateFail(AssertionError):
    pass


def check(gate, cond, msg):
    if not cond:
        raise GateFail(f"{gate}: {msg}")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _unlock_tree(d):
    """[R5 fix, attack s70x H3] give the owner rwx on every directory under d (d included)
    before rmtree, so a leftover from a killed case (the W4 parent_noexec folder chmod 0, whose
    finally never ran) does not make every later run ERROR. Top-down: each directory is unlocked
    before the walk lists it. Symlinks are never followed or chmodded (chmod follows links)."""
    st = os.lstat(d)
    if not stat.S_ISDIR(st.st_mode):
        return
    os.chmod(d, stat.S_IMODE(st.st_mode) | 0o700)
    for root, dirs, _files in os.walk(d):
        for name in dirs:
            p = os.path.join(root, name)
            st = os.lstat(p)
            if stat.S_ISDIR(st.st_mode):
                os.chmod(p, stat.S_IMODE(st.st_mode) | 0o700)


def fresh(name):
    d = WORK / (MUTANT or "live") / name
    if d.exists():
        _unlock_tree(d)
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def src_text(rel):
    real = REPO / rel
    text = real.read_text()
    if MUTANT and MUTANTS[MUTANT][0] == rel:
        _, old, new, _, _ = MUTANTS[MUTANT]
        for o, n in (old if isinstance(old, tuple) else ((old, new),)):
            if text.count(o) != 1:
                raise RuntimeError(f"mutant {MUTANT}: anchor not found once in {rel}: {o[:60]!r}")
            text = text.replace(o, n)
    return text


def src_for(rel):
    """The source to execute for repo file rel: the .py, or a mutated .src copy under MUTANT."""
    if MUTANT and MUTANTS[MUTANT][0] == rel:
        p = WORK / "mut_src" / f"{rel}.{MUTANT}.src"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src_text(rel))
        return p
    return REPO / rel


def base_src(rel):
    p = WORK / (MUTANT or "live") / "base_src" / f"{rel}.{BASE}.src"
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(subprocess.run(["git", "-C", str(REPO), "show", f"{BASE}:{rel}"], capture_output=True,
                                    text=True, check=True).stdout)
    return p


BOOT = ("import sys; src=open(sys.argv[1]).read(); f=sys.argv[2]; sys.argv=[f]+sys.argv[3:]; "
        "import os; sys.path.insert(0, os.path.dirname(f)); g={'__name__':'__main__','__file__':f}; "
        "exec(compile(src, f+'@src', 'exec'), g)")


def run_cli(rel, args, cwd, timeout=1800, src=None, tag=""):
    cmd = [PY, "-c", BOOT, str(src or src_for(rel)), str(REPO / rel)] + [str(a) for a in args]
    # [R2 fix] errors="replace": a loader on a truncated model file prints raw bytes (LightGBM
    # [Fatal] lines echo the broken file's content); the refusal is still checked on the text
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, errors="replace",
                       timeout=timeout, env=ENV)
    (Path(cwd) / f"cli_{Path(rel).stem}{tag}.txt").write_text(
        f"rc {p.returncode}\nargv {args}\n--- stdout\n{p.stdout[-20000:]}\n--- stderr\n{p.stderr[-20000:]}\n")
    return p


# ---------------------------------------------------------------------------------------------
# Step 1 (B1, B2, W2, B3): the live run_bayesian_optimization, coordinator faked, in a child process
# argv: src_path real_path lottery ctx out_config freeze(0/1) change_after_freeze(0/1) [search]
# search: fake (optimize_window returns a dict), writers (s58h: also runs the real study-body writers,
# window_optimizer_bayesian incremental-save callback + finalize, on a 1-trial Optuna study, as attack
# s56y p1_w2_leftovers.py), change (s58h: rewrites the dataset's last draw while the search "runs").
# Markers: coordinator_constructed.marker, search_dispatched.marker (optimize_window entered: where
# the real search certifies coverage and links the chunk, window_optimizer_integration_final.py).
# On an exception the child prints RESULT and re-raises (exit 1, as window_optimizer.main does not
# catch it).
# ---------------------------------------------------------------------------------------------
S1_CHILD = r'''
import contextlib, io, json, os, sys, types
src, real, lottery, ctx, outcfg, freeze, change = sys.argv[1:8]
search = sys.argv[8] if len(sys.argv) > 8 else "fake"
res = {}
err = None
try:
    import database_system
    class _NoDB:
        def __init__(self, *a, **k): raise RuntimeError("test: DB disabled")
    database_system.DistributedPRNGDatabase = _NoDB
    if freeze == "1":
        from miner import dataset_authority as da
        fz = da.resolve_dataset_path(lottery)
        da.freeze_run_dataset(fz, run_label="hash_policy_b2")
        res["frozen_sha256"] = fz.sha256
        if change == "1":
            rows = json.loads(open(lottery).read())
            rows[-1]["draw"] = (rows[-1]["draw"] + 1) % 1000
            open(lottery, "w").write(json.dumps(rows))
        elif change == "rm":
            # [R2 fix, Beta Q13 / s60x P2-1] the frozen file removed right after the freeze:
            # the precheck's read must raise before the search is dispatched
            os.unlink(lottery)
    wo = types.ModuleType("window_optimizer")
    wo.__file__ = real
    sys.modules["window_optimizer"] = wo
    exec(compile(open(src).read(), real + "@src", "exec"), wo.__dict__)
    import window_optimizer_integration_final as WOIF
    results = {"strategy": "bayesian_optimization",
               "best_config": {"window_size": 7, "offset": 3, "skip_min": 0, "skip_max": 20,
                               "sessions": ["midday", "evening"],
                               "forward_threshold": 0.72, "reverse_threshold": 0.81},
               "best_result": {"forward_count": 10, "reverse_count": 9, "bidirectional_count": 5},
               "best_score": 5.0, "all_results": [], "iterations": 1}
    class _Fake:
        def __init__(self, *a, **k):
            open("coordinator_constructed.marker", "w").write("1")
        def optimize_window(self, **kw):
            open("search_dispatched.marker", "w").write("1")
            if search == "writers":
                import optuna, window_optimizer_bayesian as WOB
                optuna.logging.set_verbosity(optuna.logging.WARNING)
                st = optuna.create_study(direction="maximize")
                cb = WOB.create_incremental_save_callback(output_config_path=outcfg, total_trials=1)
                st.optimize(lambda t: float(t.suggest_int("window_size", 7, 7)), n_trials=1, callbacks=[cb])
                WOB.finalize_incremental_output(st, outcfg)
            elif search == "change":
                rows = json.loads(open(lottery).read())
                rows[-1]["draw"] = (rows[-1]["draw"] + 1) % 1000
                open(lottery, "w").write(json.dumps(rows))
            return results
    wo.MultiGPUCoordinator = _Fake
    wo.COORDINATOR_AVAILABLE = True
    WOIF.add_window_optimizer_to_coordinator = lambda *a, **k: None
    with contextlib.redirect_stdout(io.StringIO()):
        wo.run_bayesian_optimization(lottery_file=lottery, trials=1, output_config=outcfg,
                                     seed_count=1000, prng_type="java_lcg", trse_context_file=ctx)
    res["ok"] = True
except BaseException as e:
    import traceback
    res = dict(res, exc=f"{type(e).__name__}: {e}", exc_type=type(e).__name__,
               tb=traceback.format_exc()[-2000:])
    err = e
os.write(1, ("RESULT " + json.dumps(res) + "\n").encode())
if err is not None:
    raise err
'''


def make_draws(n=400):
    import datetime
    import random
    rs = random.Random(47)
    d0 = datetime.date(2001, 1, 1)
    return [{"date": (d0 + datetime.timedelta(days=i // 2)).isoformat(),
             "session": "midday" if i % 2 == 0 else "evening",
             "draw": rs.randrange(1000)} for i in range(n)]


def step1_run(name, freeze=False, with_ctx=True, change_after_freeze=False, expect_fail=False, search="fake",
              plant=None, change_mode=None):
    d = fresh(name)
    for k, v in (plant or {}).items():
        (d / k).write_bytes(v)
    blob = json.dumps(make_draws()).encode()
    ds = d / "data" / f"daily3-20261202T000000000000Z-{hashlib.sha256(blob).hexdigest()[:12]}.json"
    ds.parent.mkdir()
    ds.write_bytes(blob)
    ctx = d / "trse_context.json"
    if with_ctx:
        sys.path.insert(0, str(REPO))
        import trse_context_io as tcio
        ident = tcio.build_context_identity(tcio.dataset_identity(str(ds)), 5, 8, "1.15.1",
                                            "2026-12-02T00:00:00+00:00")
        ctx.write_text(json.dumps({"trse_version": "1.15.1", "current_regime": 2,
                                   "regime_type": "short_persistence", "regime_stable": True,
                                   "context_identity": ident}, indent=2))
    out = d / "optimal_window_config.json"
    p = subprocess.run([PY, "-c", S1_CHILD, str(src_for(WO)), str(REPO / WO), str(ds), str(ctx), str(out),
                        "1" if freeze else "0",
                        (change_mode if change_mode is not None else "1" if change_after_freeze else "0"),
                        search], cwd=str(d),
                       capture_output=True, text=True, timeout=600, env=ENV)
    res = None
    for ln in p.stdout.splitlines():
        if ln.startswith("RESULT "):
            res = json.loads(ln[7:])
    (d / "child.txt").write_text(f"rc {p.returncode}\n{p.stdout[-8000:]}\n{p.stderr[-8000:]}")
    if expect_fail:
        return d, ds, p, res
    if res is None or res.get("exc"):
        raise RuntimeError(f"Step 1 child failed: {res or p.stderr[-800:]}")
    return d, ds, ctx, json.loads(out.read_text()), res


def test_B1_history_hashes():
    d, ds, _, cfg, _ = step1_run("b1")
    oh = cfg["agent_metadata"].get("output_hashes")
    check("B1", isinstance(oh, dict), f"agent_metadata.output_hashes missing: {sorted(cfg['agent_metadata'])}")
    draws = [r["draw"] for r in json.loads(ds.read_text())]
    sp = int(len(draws) * 0.8)
    for name, part in (("train_history.json", draws[:sp]), ("holdout_history.json", draws[sp:])):
        f = d / name
        check("B1", f.is_file(), f"{name} not written")
        # the bytes are the ones json.dump(indent=2) wrote before this change
        buf = io.StringIO()
        json.dump(part, buf, indent=2)
        check("B1", f.read_bytes() == buf.getvalue().encode(), f"{name} bytes changed")
        check("B1", oh.get(name) == "sha256:" + sha(f),
              f"{name}: recorded {oh.get(name)} != file sha256:{sha(f)}")
    check("B1", set(oh) == {"train_history.json", "holdout_history.json"}, f"keys {sorted(oh)}")
    return {"output_hashes": {k: v[:19] for k, v in oh.items()}}


def test_B2_dataset_hash():
    out = {}
    for freeze in (False, True):
        _, ds, _, cfg, res = step1_run(f"b2_{int(freeze)}", freeze=freeze)
        inp = cfg["agent_metadata"]["inputs"]
        check("B2", len(inp) == 1, f"inputs {inp}")
        e = inp[0]
        check("B2", e.get("file") == str(ds) and e.get("required") is True,
              f"legacy file/required changed: {e}")
        check("B2", e.get("hash") == "sha256:" + sha(ds), f"hash {e.get('hash')} != sha256:{sha(ds)}")
        want_src = "run_freeze" if freeze else "split_read"
        check("B2", e.get("hash_source") == want_src, f"hash_source {e.get('hash_source')} != {want_src}")
        if freeze:
            check("B2", e["hash"] == "sha256:" + res["frozen_sha256"], "hash is not the frozen digest")
            check("B2", e.get("split_read_hash") == "sha256:" + sha(ds),
                  f"split_read_hash {e.get('split_read_hash')} != sha256 of the bytes read")
            check("B2", set(e) == {"file", "required", "hash", "hash_source", "split_read_hash"}, f"keys {sorted(e)}")
        else:
            check("B2", set(e) == {"file", "required", "hash", "hash_source"},
                  f"unfrozen entry keys changed: {sorted(e)}")
        out["frozen" if freeze else "not_frozen"] = sorted(e)
    return out


def test_W2_frozen_then_changed():
    earlier = {"train_history.json": b'["EARLIER RUN train"]', "holdout_history.json": b'["EARLIER RUN holdout"]'}
    d, ds, p, res = step1_run("w2", freeze=True, change_after_freeze=True, expect_fail=True, search="writers",
                              plant=earlier)
    check("W2", p.returncode != 0, f"rc {p.returncode}, want non-zero; result {res}")
    check("W2", res is not None and res.get("exc_type") == "Step1DatasetHashMismatchError",
          f"exception {(res or {}).get('exc')}")
    check("W2", "STEP1_DATASET_HASH_MISMATCH" in p.stderr and sha(ds) in p.stderr
          and res["frozen_sha256"] in p.stderr, f"named error text missing: {p.stderr[-500:]}")
    check("W2", "before dispatching the window search" in p.stderr, f"refusal not named as pre-dispatch: "
                                                                    f"{p.stderr[-500:]}")
    for f in ("coordinator_constructed.marker", "search_dispatched.marker"):
        check("W2", not (d / f).exists(), f"{f}: the search was set up or dispatched before the refusal")
    check("W2", not (d / "optimal_window_config.json").exists(),
          "optimal_window_config.json written by this run (the study-body writers ran before the refusal)")
    for f, b in earlier.items():
        check("W2", (d / f).read_bytes() == b, f"{f}: the earlier run's file was changed")
    # [R2 fix, Beta Q13 / s60x P2-1] the frozen dataset file removed right after the freeze: the
    # precheck's read raises before dispatch, with the same pre-dispatch boundary (no coordinator,
    # no dispatch marker, no output, earlier histories untouched)
    d, ds, p, res = step1_run("w2_removed", freeze=True, expect_fail=True, search="writers",
                              plant=earlier, change_mode="rm")
    check("W2", p.returncode != 0, f"removed: rc {p.returncode}, want non-zero; result {res}")
    check("W2", res is not None and res.get("exc_type") == "FileNotFoundError",
          f"removed: exception {(res or {}).get('exc')} (the precheck read must raise)")
    for f in ("coordinator_constructed.marker", "search_dispatched.marker"):
        check("W2", not (d / f).exists(), f"removed: {f}: the search was set up or dispatched before the refusal")
    check("W2", not (d / "optimal_window_config.json").exists(),
          "removed: optimal_window_config.json written by this run")
    for f, b in earlier.items():
        check("W2", (d / f).read_bytes() == b, f"removed: {f}: the earlier run's file was changed")
    return {"rc": p.returncode, "exc": res["exc_type"], "dispatched": False}


def test_W2R_no_second_read():
    """[s58h] frozen; the dataset file is rewritten while the (fake) search runs: Step 1 uses the bytes
    checked before dispatch for the split, the record and the TRSE identity, and does not read the file again."""
    d, ds, ctx, cfg, res = step1_run("w2r", freeze=True, search="change")
    frozen = res["frozen_sha256"]
    check("W2R", (d / "search_dispatched.marker").exists(), "the fake search did not run")
    check("W2R", sha(ds) != frozen, "the dataset file was not changed during the search")
    e = cfg["agent_metadata"]["inputs"][0]
    check("W2R", e.get("hash") == e.get("split_read_hash") == "sha256:" + frozen,
          f"hash {e.get('hash')} / split_read_hash {e.get('split_read_hash')} != frozen {frozen[:12]}")
    draws = [r["draw"] for r in make_draws()]
    sp = int(len(draws) * 0.8)
    for name, part in (("train_history.json", draws[:sp]), ("holdout_history.json", draws[sp:])):
        check("W2R", json.loads((d / name).read_text()) == part, f"{name} is not the split of the bytes checked")
    ent = json.loads((d / "trse_context_confirmed_windows.json").read_text())["entries"][-1]
    check("W2R", (ent.get("dataset") or {}).get("sha256") == frozen,
          f"TRSE entry dataset.sha256 {(ent.get('dataset') or {}).get('sha256')} != frozen {frozen[:12]}")
    return {"split_read_hash": e["split_read_hash"][:19], "file_now": sha(ds)[:12]}


def test_B3_context_hash():
    d, _, ctx, _, _ = step1_run("b3")
    hist = d / "trse_context_confirmed_windows.json"
    check("B3", hist.is_file(), "no confirmed-windows history written")
    e = json.loads(hist.read_text())["entries"][-1]
    check("B3", "context_dataset_sha256" in e, "context_dataset_sha256 gone")
    check("B3", e.get("context_file_sha256") == sha(ctx),
          f"context_file_sha256 {e.get('context_file_sha256')} != {sha(ctx)}")
    return {"context_file_sha256": e["context_file_sha256"][:12]}


# ---------------------------------------------------------------------------------------------
# Steps 5-6 fixture: tests/test_e2e_vote_harness.build_fixture (real Step 3 rows, LightGBM)
# ---------------------------------------------------------------------------------------------
_F = {}


def fixture():
    if "F" not in _F:
        spec = importlib.util.spec_from_file_location("tvh_fixture_hash", REPO / "tests" / "test_e2e_vote_harness.py")
        tvh = importlib.util.module_from_spec(spec)
        sys.modules["tvh_fixture_hash"] = tvh
        root = WORK / (MUTANT or "live") / "fixture"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            spec.loader.exec_module(tvh)
            F = tvh.build_fixture(root)
        ds = json.loads((F["fx"] / "dataset.json").read_text())
        mp = Path(F["models"]["lightgbm"]) / "best_model.meta.json"
        sc = json.loads(mp.read_text())
        dc = sc.setdefault("data_context", {})
        # as tests/test_grading_link.py F6(): windows ending at the last row, survivor_source
        dc["training_window"] = {"start_draw": 1, "end_draw": len(ds) - 20, "draw_count": len(ds) - 20}
        dc["holdout_window"] = {"start_draw": len(ds) - 19, "end_draw": len(ds), "draw_count": 20}
        sv = F["fx"] / "survivors_with_scores.json"
        dc["survivor_source"] = {"file": sv.name, "file_path": str(sv.resolve()),
                                 "survivor_count": len(F["rows"])}
        mp.write_text(json.dumps(sc, indent=2))
        F["last"] = (ds[-1]["date"], ds[-1]["session"])
        _F["F"] = F
    return _F["F"]


def test_B4_lottery_data_hash():
    F = fixture()
    d = fresh("b4")
    (d / "holdout_history.json").write_text(json.dumps(list(range(60))))  # [R1-6] holdout file Step 5 reads (cwd d)
    lot = d / "lottery.json"
    lot.write_text(json.dumps(list(range(300))))
    sv = F["fx"] / "survivors_with_scores.json"
    p = run_cli(MPO, ["--survivors", sv, "--lottery-data", lot, "--trials", "1", "--k-folds", "2",
                      "--holdout-draws", "60", "--study-name", "hash_b4", "--storage",
                      f"sqlite:///{d / 'optuna.db'}", "--model-type", "lightgbm", "--output-dir",
                      d / "models"], d)
    check("B4", p.returncode == 0, f"Step 5 rc {p.returncode}: {p.stderr[-600:]}")
    dc = json.loads((d / "models" / "best_model.meta.json").read_text())["data_context"]
    want = {"file": lot.name, "file_sha256": sha(lot)}
    check("B4", dc.get("lottery_data") == want, f"lottery_data {dc.get('lottery_data')} != {want}")
    check("B4", (dc.get("training_input") or {}).get("file_sha256") == sha(sv), "training_input moved")
    return {"lottery_data": dc["lottery_data"]["file_sha256"][:12], "fingerprint": dc.get("fingerprint_hash")}


def s6_dir(name, models_dir, outside=False):
    """A run folder with the fixture inputs and a copy of models_dir (inside the folder, or a
    sibling folder outside it with outside=True); checkpoint_path absolute to the copy.
    [R2 fix] optimal_window_config.json is copied too, so the upstream config load succeeds and
    its B6 entry is recorded."""
    F = fixture()
    d = fresh(name)
    for f in ("prediction_config.json", "optimal_window_config.json", "dataset.json",
              "survivors_with_scores.json"):
        shutil.copy(F["fx"] / f, d / f)
    m = (d.parent / f"{name}__models_outside") if outside else (d / "models")
    if m.exists():
        shutil.rmtree(m)
    shutil.copytree(models_dir, m)
    sc = json.loads((m / "best_model.meta.json").read_text())
    sc["checkpoint_path"] = str(m / Path(sc["checkpoint_path"]).name)
    (m / "best_model.meta.json").write_text(json.dumps(sc, indent=2))
    return d, m


def set_identity(m, ck_sha):
    sc = json.loads((m / "best_model.meta.json").read_text())
    sc["step5_identity"] = {"checkpoint_file": "best_model.txt", "checkpoint_sha256": ck_sha}
    (m / "best_model.meta.json").write_text(json.dumps(sc, indent=2))


def next_key(last):
    import datetime
    dt, sess = last
    if sess == "midday":
        return dt, "evening"
    return (datetime.date.fromisoformat(dt) + datetime.timedelta(days=1)).isoformat(), "midday"


def s6_args(m, source="scored", seal=True, reverse=None, extra=()):
    args = ["--config", "prediction_config.json", "--lottery-history", "dataset.json",
            "--models-dir", m, "--log-level", "WARNING"]
    if source == "scored":
        args += ["--survivor-source", "scored", "--survivors-scored", "survivors_with_scores.json"]
    else:
        args += ["--survivors-forward", "survivors_with_scores.json"]
        if reverse:
            args += ["--survivors-reverse", reverse]
    if seal:
        tgt = next_key(fixture()["last"])
        args += ["--seal-pool-ledger", "sealed.jsonl", "--target-date", tgt[0], "--target-session", tgt[1]]
    return args + list(extra)


def run_s6(d, m, source="scored", seal=True, reverse=None, extra=(), src=None, tag=""):
    return run_cli(PG, s6_args(m, source, seal, reverse, extra), d, timeout=600, src=src, tag=tag)


def run_s6_scored(d, m, seal=True):   # kept for the s50x reproducers
    return run_s6(d, m, "scored", seal)


def canon(d):
    return d / "predictions" / "next_draw_prediction.json"


def refusal_lines(p):
    return [ln for ln in p.stderr.splitlines() if ln.startswith("STEP 6 REFUSED:")]


def test_B5_checkpoint():
    F = fixture()
    out = {}
    # (a) no step5_identity: recorded, not checked
    d, m = s6_dir("b5_none", F["models"]["lightgbm"])
    ck = m / "best_model.txt"
    p = run_s6(d, m)
    check("B5", p.returncode == 0, f"no step5_identity: rc {p.returncode}: {p.stderr[-600:]}")
    rec = json.loads((d / "sealed.jsonl").read_text().splitlines()[0])
    w2 = rec.get("w2_input") or {}
    check("B5", w2.get("checkpoint_sha256") == sha(ck),
          f"w2_input.checkpoint_sha256 {w2.get('checkpoint_sha256')} != {sha(ck)}")
    check("B5", not any("checkpoint" in k for k in rec.get("settings", {})),
          f"settings gained a checkpoint key: {sorted(rec.get('settings', {}))}")
    out["none"] = "recorded"
    # (b) matching step5_identity: runs, scored sealed and intersection unsealed
    for source, seal in (("scored", True), ("intersection", False)):
        d, m = s6_dir(f"b5_match_{source}", F["models"]["lightgbm"])
        set_identity(m, sha(m / "best_model.txt"))
        canon(d).parent.mkdir(parents=True)   # [s58h, MZ3] an earlier canonical file: a run that votes
        canon(d).write_bytes(b'{"earlier_run": 1}')   # overwrites it and retires nothing
        p = run_s6(d, m, source, seal)
        check("B5", p.returncode == 0, f"matching step5_identity refused ({source}): rc {p.returncode}: "
                                       f"{p.stderr[-600:]}")
        check("B5", canon(d).is_file(), f"matching ({source}): no canonical file")
        check("B5", canon(d).read_bytes() != b'{"earlier_run": 1}', f"matching ({source}): canonical not rewritten")
        retired = sorted((d / "predictions" / "history").glob("retired_after_refusal_*"))
        check("B5", not retired, f"matching ({source}): a run that voted retired {[x.name for x in retired]}")
        out[f"match_{source}"] = "ran"
    # (c) step5_identity names another checkpoint: refused before the vote in every mode, sealed or
    # not, with the same exit code and the same message; nothing written
    lines = {}
    for source, seal in (("scored", True), ("scored", False), ("intersection", False), ("intersection", True)):
        key = f"{source}_{'sealed' if seal else 'unsealed'}"
        d, m = s6_dir(f"b5_mismatch_{key}", F["models"]["lightgbm"])
        set_identity(m, "0" * 64)
        p = run_s6(d, m, source, seal)
        check("B5", p.returncode == 1, f"mismatch {key}: rc {p.returncode} (want 1): {p.stderr[-300:]}")
        rl = refusal_lines(p)
        check("B5", len(rl) == 1 and rl[0].startswith("STEP 6 REFUSED: the model checkpoint"),
              f"mismatch {key}: refusal text {rl or p.stderr[-400:]}")
        check("B5", not canon(d).exists(), f"mismatch {key}: canonical file written")
        check("B5", not (d / "sealed.jsonl").exists(), f"mismatch {key}: ledger written")
        lines[key] = rl[0].replace(str(d), "<RUN>")
        out[f"mismatch_{key}"] = "refused"
    check("B5", len(set(lines.values())) == 1, f"refusal message differs between modes: {lines}")
    # [s58h, MZ1] a foreign value that agrees with the real sha256 on 63 of 64 hex digits is refused
    d, m = s6_dir("b5_mismatch_near", F["models"]["lightgbm"])
    real = sha(m / "best_model.txt")
    set_identity(m, real[:63] + ("1" if real[63] == "0" else "0"))
    p = run_s6(d, m, "intersection", False)
    rl = refusal_lines(p)
    check("B5", p.returncode == 1 and len(rl) == 1 and rl[0].startswith("STEP 6 REFUSED: the model checkpoint"),
          f"near-miss sha256 (63 digits equal): rc {p.returncode}, refusal {rl or p.stderr[-300:]}")
    out["mismatch_near"] = "refused"
    return out


def test_W3_missing_checkpoint():
    F = fixture()
    out = {}
    # (a) step5_identity recorded, checkpoint file missing: named refusal, exit 1, nothing written
    for source, seal in (("scored", True), ("intersection", False)):
        for nrs in (False, True):
            key = f"{source}_{'noreqschema' if nrs else 'default'}"
            d, m = s6_dir(f"w3_{key}", F["models"]["lightgbm"])
            set_identity(m, sha(m / "best_model.txt"))
            (m / "best_model.txt").unlink()
            p = run_s6(d, m, source, seal, extra=["--no-require-schema"] if nrs else [])
            check("W3", p.returncode == 1, f"{key}: rc {p.returncode} (want 1): {p.stderr[-400:]}")
            rl = refusal_lines(p)
            check("W3", len(rl) == 1 and rl[0].startswith("STEP 6 REFUSED: no model was loaded"),
                  f"{key}: refusal text {rl or p.stderr[-400:]}")
            check("W3", "Traceback" not in p.stderr, f"{key}: traceback instead of a named refusal")
            check("W3", not canon(d).exists() and not (d / "predictions" / "history").exists(),
                  f"{key}: prediction file written")
            check("W3", not (d / "sealed.jsonl").exists(), f"{key}: ledger written")
            out[key] = "refused"
    # (b) no step5_identity, checkpoint missing: exactly what 75dc413 did (exit, canonical, ledger)
    for nrs in (False, True):
        key = f"noident_{'noreqschema' if nrs else 'default'}"
        res = {}
        for who in ("base", "current"):
            d, m = s6_dir(f"w3_{key}_{who}", F["models"]["lightgbm"])
            (m / "best_model.txt").unlink()
            p = run_s6(d, m, "intersection", False, extra=["--no-require-schema"] if nrs else [],
                       src=base_src(PG) if who == "base" else None, tag=f"_{who}")
            obj = json.loads(canon(d).read_text()) if canon(d).is_file() else None
            if who == "current" and obj is not None:
                drop_appended(obj, ["step6_config", "upstream_config", "survivors_forward",
                                    "lottery_history", "model_sidecar"], d)
            res[who] = (p.returncode, json.dumps(_norm(obj, d), sort_keys=True),
                        (d / "sealed.jsonl").exists(), "STEP 6 REFUSED" in p.stderr)
        check("W3", res["base"] == res["current"],
              f"{key}: differs from {BASE}: exit {res['base'][0]}/{res['current'][0]}, canonical equal "
              f"{res['base'][1] == res['current'][1]}, ledger {res['base'][2]}/{res['current'][2]}, "
              f"refused {res['base'][3]}/{res['current'][3]}")
        out[key] = f"as {BASE} (exit {res['current'][0]})"
    # (c) [s58h, MZ2] signal-gate-blocked sidecar that carries step5_identity: the skip keeps exit 3,
    # no refusal (the exemption in _b5_checkpoint_refusal)
    d = fresh("w3_gate_blocked_ident")
    for f in ("prediction_config.json", "dataset.json", "survivors_with_scores.json"):
        shutil.copy(F["fx"] / f, d / f)
    m = d / "models"
    shutil.copytree(F["models"]["gate_blocked"], m)
    set_identity(m, "0" * 64)
    p = run_s6(d, m, "intersection", False)
    check("W3", p.returncode == 3 and not refusal_lines(p),
          f"gate-blocked with step5_identity: rc {p.returncode} (want 3), refusal {refusal_lines(p)}")
    out["gate_blocked_with_identity"] = "exit 3"
    return out


_VOLATILE = {"timestamp", "generated_at", "created_at", "run_id", "agent_run_id", "started_at",
             "completed_at", "duration_seconds", "pipeline_run_id", "timestamp_injected"}


def _norm(o, d=None):
    if isinstance(o, dict):
        return {k: _norm(v, d) for k, v in o.items() if k not in _VOLATILE}
    if isinstance(o, list):
        return [_norm(v, d) for v in o]
    if isinstance(o, str) and d is not None:
        return o.replace(str(d), "<RUN>")
    return o


def drop_appended(obj, roles, d):
    """Check, then remove, exactly the appended entries with these roles in this order."""
    inp = obj["agent_metadata"]["inputs"]
    tail = inp[2:]
    check("W3", [e.get("role") for e in tail] == roles, f"appended roles {[e.get('role') for e in tail]} != {roles}")
    obj["agent_metadata"]["inputs"] = inp[:2]


def test_W4_retire_on_refusal():
    F = fixture()
    out = {}
    # [R2 fix, Beta X-HASH-POLICY R1 Finding 2] truncated and wrong_format: the checkpoint bytes
    # were replaced, the loader raises on them, and the boundary check refuses by name with the
    # same retirement as a digest mismatch (no traceback, the earlier canonical file moved)
    for kind in ("foreign", "missing", "truncated", "wrong_format"):
        for source in ("intersection", "scored"):
            key = f"{kind}_{source}"
            d, m = s6_dir(f"w4_{key}", F["models"]["lightgbm"])
            if kind == "foreign":
                set_identity(m, "0" * 64)
            elif kind == "missing":
                set_identity(m, sha(m / "best_model.txt"))
                (m / "best_model.txt").unlink()
            elif kind == "truncated":
                set_identity(m, sha(m / "best_model.txt"))
                raw = (m / "best_model.txt").read_bytes()
                (m / "best_model.txt").write_bytes(raw[: len(raw) // 2])
            else:  # wrong_format
                set_identity(m, sha(m / "best_model.txt"))
                (m / "best_model.txt").write_text(json.dumps({"not": "a lightgbm model"}))
            old = canon(d)
            old.parent.mkdir(parents=True)
            earlier = json.dumps({"earlier_run": key}).encode()
            old.write_bytes(earlier)
            p = run_s6(d, m, source, source == "scored")
            check("W4", p.returncode == 1 and refusal_lines(p), f"{key}: rc {p.returncode}: {p.stderr[-300:]}")
            check("W4", "Traceback" not in p.stderr, f"{key}: traceback instead of a named refusal")
            if kind in ("truncated", "wrong_format"):
                check("W4", refusal_lines(p)[0].startswith("STEP 6 REFUSED: the model checkpoint")
                      and "is not the one Step 5 recorded" in refusal_lines(p)[0],
                      f"{key}: refusal text {refusal_lines(p) or p.stderr[-300:]}")
            check("W4", not old.exists(), f"{key}: the earlier canonical file is still in place")
            moved = sorted((d / "predictions" / "history").glob("retired_after_refusal_*_next_draw_prediction.json"))
            check("W4", len(moved) == 1 and moved[0].read_bytes() == earlier,
                  f"{key}: retired files {[x.name for x in moved]}")
            out[key] = "retired"
    # [R3 fix, attack s66x A1/A2] a checkpoint that exists but cannot be hashed — unreadable, a
    # directory, a FIFO — gets the same named STEP 6 REFUSED line, retirement and exit 1 as a
    # digest mismatch, in both modes, and the boundary never blocks (O_NONBLOCK open + regular-file
    # test before the hash). [R4 fix, attack s68x S2] each case checks the refusal's own wording,
    # not only the shared prefix: a digest-mismatch refusal (a boundary that hashed a FIFO, say)
    # would not pass
    for kind in ("unreadable", "directory", "fifo"):
        want_refusal = {"unreadable": "could not be opened to hash",
                        "directory": "is not a regular file",
                        "fifo": "is not a regular file"}[kind]
        for source in ("intersection", "scored"):
            key = f"{kind}_{source}"
            d, m = s6_dir(f"w4_{key}", F["models"]["lightgbm"])
            ck = m / "best_model.txt"
            set_identity(m, sha(ck))
            if kind == "unreadable":
                ck.chmod(0)
            elif kind == "directory":
                ck.unlink()
                ck.mkdir()
            else:
                ck.unlink()
                os.mkfifo(ck)
            old = canon(d)
            old.parent.mkdir(parents=True)
            earlier = json.dumps({"earlier_run": key}).encode()
            old.write_bytes(earlier)
            try:
                p = run_cli(PG, s6_args(m, source, source == "scored"), d, timeout=45, tag=f"_{kind}")
            except subprocess.TimeoutExpired:
                check("W4", False, f"{key}: the checkpoint boundary blocked (45 s)")
            if kind == "unreadable":
                ck.chmod(0o644)
            check("W4", p.returncode == 1 and refusal_lines(p), f"{key}: rc {p.returncode}: {p.stderr[-300:]}")
            check("W4", "Traceback" not in p.stderr, f"{key}: traceback instead of a named refusal")
            _rl0 = refusal_lines(p)[0]
            check("W4", _rl0.startswith("STEP 6 REFUSED: the model checkpoint") and want_refusal in _rl0,
                  f"{key}: refusal text {_rl0 or p.stderr[-300:]}")
            check("W4", not old.exists(), f"{key}: the earlier canonical file is still in place")
            moved = sorted((d / "predictions" / "history").glob("retired_after_refusal_*_next_draw_prediction.json"))
            check("W4", len(moved) == 1 and moved[0].read_bytes() == earlier,
                  f"{key}: retired files {[x.name for x in moved]}")
            out[key] = "refused"
    # [R4 fix, attack s68x S2] a FIFO with a live writer holding a small known payload while Step 6
    # runs: the boundary must refuse with the non-regular-file wording and must not drain the
    # writer's bytes (the queued payload must still be readable afterwards) — Beta Q14's shape at
    # the checkpoint
    for source in ("intersection", "scored"):
        key = f"fifo_writer_{source}"
        d, m = s6_dir(f"w4_{key}", F["models"]["lightgbm"])
        ck = m / "best_model.txt"
        set_identity(m, sha(ck))
        ck.unlink()
        os.mkfifo(ck)
        payload = b"live-writer payload: must stay queued"
        # a held read end lets the writer's open complete before Step 6 runs
        holder = os.open(str(ck), os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        wrote = {"n": 0}

        def _writer():
            try:
                w = os.open(str(ck), os.O_WRONLY)
                try:
                    wrote["n"] = os.write(w, payload)
                    while not wrote.get("done"):
                        time.sleep(0.005)
                finally:
                    os.close(w)
            except BaseException as e:   # recorded for the wait below, not printed by the thread
                wrote["err"] = f"{type(e).__name__}: {e}"

        t = threading.Thread(target=_writer, daemon=True)
        t.start()
        # [R5 fix, attack s70x H4] the wait has a deadline: a writer that died (its open or write
        # raised) or queued a short write fails the case instead of spinning forever
        _deadline = time.monotonic() + 30
        while wrote["n"] < len(payload):
            if not t.is_alive() or time.monotonic() > _deadline:
                wrote["done"] = True
                t.join(timeout=5)
                os.close(holder)
                check("W4", False, f"{key}: the fifo writer did not queue the payload "
                      f"({wrote['n']} of {len(payload)} bytes; writer "
                      f"{'dead' if not t.is_alive() else 'alive after 30 s'}; "
                      f"error {wrote.get('err')})")
            time.sleep(0.005)
        old = canon(d)
        old.parent.mkdir(parents=True)
        earlier = json.dumps({"earlier_run": key}).encode()
        old.write_bytes(earlier)
        try:
            try:
                p = run_cli(PG, s6_args(m, source, source == "scored"), d, timeout=45,
                            tag=f"_fifowriter_{source}")
            except subprocess.TimeoutExpired:
                check("W4", False, f"{key}: the checkpoint boundary blocked (45 s)")
        finally:
            wrote["done"] = True
            t.join(timeout=30)
        check("W4", p.returncode == 1 and refusal_lines(p), f"{key}: rc {p.returncode}: {p.stderr[-300:]}")
        check("W4", "Traceback" not in p.stderr, f"{key}: traceback instead of a named refusal")
        _rl0 = refusal_lines(p)[0]
        check("W4", _rl0.startswith("STEP 6 REFUSED: the model checkpoint")
              and "is not a regular file" in _rl0,
              f"{key}: refusal text {_rl0 or p.stderr[-300:]}")
        check("W4", not old.exists(), f"{key}: the earlier canonical file is still in place")
        moved = sorted((d / "predictions" / "history").glob("retired_after_refusal_*_next_draw_prediction.json"))
        check("W4", len(moved) == 1 and moved[0].read_bytes() == earlier,
              f"{key}: retired files {[x.name for x in moved]}")
        # open the read-back end BEFORE closing the holder: closing the last read end discards
        # the FIFO's buffered bytes (the B9 fifo_writer case's pattern)
        rb = os.open(str(ck), os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        os.close(holder)
        try:
            try:
                back = os.read(rb, 1 << 20)
            except BlockingIOError:
                back = b""
        finally:
            os.close(rb)
        check("W4", back == payload,
              f"{key}: the writer's bytes were drained ({len(back)} of {len(payload)} queued)")
        out[key] = "refused, writer's bytes not drained"
    # [R4 fix, attack s68x S3] recorded checkpoints that resolve but cannot be read or hashed:
    # proc_mem (a symlink to /proc/self/mem — S_ISREG, the read raises EIO) and parent_noexec (a
    # locked parent directory — resolve's exists() raises PermissionError). Both must be refused by
    # name with the same retirement and exit 1, in both modes
    for kind in ("proc_mem", "parent_noexec"):
        want_refusal = {"proc_mem": "could not be hashed",
                        "parent_noexec": "could not be verified"}[kind]
        for source in ("intersection", "scored"):
            key = f"{kind}_{source}"
            d, m = s6_dir(f"w4_{key}", F["models"]["lightgbm"])
            ck = m / "best_model.txt"
            set_identity(m, sha(ck))
            undo = None
            if kind == "proc_mem":
                ck.unlink()
                ck.symlink_to("/proc/self/mem")
            else:
                locked = d / "locked"
                locked.mkdir()
                (locked / "best_model.txt").write_bytes(ck.read_bytes())
                sc = json.loads((m / "best_model.meta.json").read_text())
                sc["checkpoint_path"] = str(locked / "best_model.txt")
                (m / "best_model.meta.json").write_text(json.dumps(sc, indent=2))
                locked.chmod(0)
                undo = lambda: locked.chmod(0o755)
            old = canon(d)
            old.parent.mkdir(parents=True)
            earlier = json.dumps({"earlier_run": key}).encode()
            old.write_bytes(earlier)
            try:
                p = run_cli(PG, s6_args(m, source, source == "scored"), d, timeout=60, tag=f"_{kind}")
            finally:
                if undo:
                    undo()
            check("W4", p.returncode == 1 and refusal_lines(p), f"{key}: rc {p.returncode}: {p.stderr[-300:]}")
            check("W4", "Traceback" not in p.stderr, f"{key}: traceback instead of a named refusal")
            _rl0 = refusal_lines(p)[0]
            check("W4", _rl0.startswith("STEP 6 REFUSED: the model checkpoint") and want_refusal in _rl0,
                  f"{key}: refusal text {_rl0 or p.stderr[-300:]}")
            check("W4", not old.exists(), f"{key}: the earlier canonical file is still in place")
            moved = sorted((d / "predictions" / "history").glob("retired_after_refusal_*_next_draw_prediction.json"))
            check("W4", len(moved) == 1 and moved[0].read_bytes() == earlier,
                  f"{key}: retired files {[x.name for x in moved]}")
            out[key] = "refused"
    # [R4 fix, attack s68x S4] the FileNotFoundError pass-through: a checkpoint that disappears
    # between resolve and open is not refused at the boundary — the loader's own rule finds the
    # real file and the run votes. MC2_fnf_refused removes the pass-through and refuses instead
    for source in ("intersection", "scored"):
        key = f"vanished_{source}"
        d, m = s6_dir(f"w4_{key}", F["models"]["lightgbm"])
        set_identity(m, sha(m / "best_model.txt"))
        p = subprocess.run([PY, "-c", W4_VANISH_CHILD, str(src_for(PG)), str(REPO / PG)]
                           + [str(a) for a in s6_args(m, source, source == "scored")],
                           cwd=str(d), capture_output=True, text=True, errors="replace",
                           timeout=600, env=ENV)
        (d / "cli_vanished.txt").write_text(
            f"rc {p.returncode}\n--- stdout\n{p.stdout[-20000:]}\n--- stderr\n{p.stderr[-20000:]}\n")
        check("W4", p.returncode == 0,
              f"{key}: a vanished boundary open refused or failed the run: rc {p.returncode}: {p.stderr[-400:]}")
        check("W4", not refusal_lines(p), f"{key}: a boundary refusal on a vanished open: {p.stderr[-400:]}")
        check("W4", canon(d).is_file(), f"{key}: no canonical file after the vote")
        out[key] = "voted (the loader's path kept)"
    # [R4 fix, attack s68x S1] an unimportable models.inference_bundle is refused by name with the
    # same retirement and exit 1, in both modes and for both poison shapes (ModuleNotFoundError
    # via None, ImportError via an empty module). [R5 fix, attack s70x H1] and for a module whose
    # body fails while it runs: SyntaxError (a partial deploy) and RuntimeError (MS8 narrows the
    # catch back to ImportError and goes red on these two)
    for how in ("none", "empty", "syntax", "runtime"):
        for source in ("intersection", "scored"):
            key = f"import_{how}_{source}"
            d, m = s6_dir(f"w4_{key}", F["models"]["lightgbm"])
            set_identity(m, sha(m / "best_model.txt"))
            old = canon(d)
            old.parent.mkdir(parents=True)
            earlier = json.dumps({"earlier_run": key}).encode()
            old.write_bytes(earlier)
            p = subprocess.run([PY, "-c", W4_IMPORT_CHILD, str(src_for(PG)), str(REPO / PG), how]
                               + [str(a) for a in s6_args(m, source, source == "scored")],
                               cwd=str(d), capture_output=True, text=True, errors="replace",
                               timeout=300, env=ENV)
            (d / "cli_import.txt").write_text(
                f"rc {p.returncode}\n--- stdout\n{p.stdout[-20000:]}\n--- stderr\n{p.stderr[-20000:]}\n")
            check("W4", p.returncode == 1 and refusal_lines(p), f"{key}: rc {p.returncode}: {p.stderr[-300:]}")
            check("W4", "Traceback" not in p.stderr, f"{key}: traceback instead of a named refusal")
            _rl0 = refusal_lines(p)[0]
            check("W4", _rl0.startswith("STEP 6 REFUSED: the model checkpoint")
                  and "models.inference_bundle is not importable" in _rl0,
                  f"{key}: refusal text {_rl0 or p.stderr[-300:]}")
            check("W4", not old.exists(), f"{key}: the earlier canonical file is still in place")
            moved = sorted((d / "predictions" / "history").glob("retired_after_refusal_*_next_draw_prediction.json"))
            check("W4", len(moved) == 1 and moved[0].read_bytes() == earlier,
                  f"{key}: retired files {[x.name for x in moved]}")
            out[key] = "refused"
    return out


def test_B5_postload_swap():
    """[R3 fix, attack s66x A3] the post-load B5 comparison, reached alone: the checkpoint passes
    the boundary hash, then a loadable foreign file (one leaf value edited) is swapped in before
    the loader reads it. The post-load re-hash refuses with the post-load wording, exit 1, and
    retires the earlier canonical file."""
    F = fixture()
    d, m = s6_dir("b5post_swap", F["models"]["lightgbm"])
    set_identity(m, sha(m / "best_model.txt"))
    txt = (m / "best_model.txt").read_text()
    i = txt.rfind("leaf_value=")
    j = txt.find("\n", i)
    vals = txt[i + len("leaf_value="):j].split(" ")
    vals[0] = repr(float(vals[0]) + 1.0)
    (d / "foreign_best_model.txt").write_text(txt[:i] + "leaf_value=" + " ".join(vals) + txt[j:])
    check("B5POST", sha(m / "best_model.txt") != sha(d / "foreign_best_model.txt"),
          "foreign checkpoint bytes equal the original")
    old = canon(d)
    old.parent.mkdir(parents=True)
    earlier = json.dumps({"earlier_run": "b5post"}).encode()
    old.write_bytes(earlier)
    p = subprocess.run([PY, "-c", B5_SWAP_CHILD, str(src_for(PG)), str(REPO / PG)]
                       + [str(a) for a in s6_args(m, "intersection", False)],
                       cwd=str(d), capture_output=True, text=True, errors="replace", timeout=600, env=ENV)
    (d / "cli_swapped.txt").write_text(
        f"rc {p.returncode}\n--- stdout\n{p.stdout[-20000:]}\n--- stderr\n{p.stderr[-20000:]}\n")
    check("B5POST", p.returncode == 1, f"swapped checkpoint: rc {p.returncode}: {p.stderr[-400:]}")
    rl = refusal_lines(p)
    check("B5POST", len(rl) == 1 and rl[0].startswith("STEP 6 REFUSED: the model checkpoint loaded"),
          f"post-load refusal text {rl or p.stderr[-400:]}")
    check("B5POST", "Traceback" not in p.stderr, f"traceback instead of a named refusal: {p.stderr[-400:]}")
    check("B5POST", not old.exists(), "the earlier canonical file is still in place")
    moved = sorted((d / "predictions" / "history").glob("retired_after_refusal_*_next_draw_prediction.json"))
    check("B5POST", len(moved) == 1 and moved[0].read_bytes() == earlier,
          f"retired files {[x.name for x in moved]}")
    check("B5POST", not (d / "sealed.jsonl").exists(), "ledger written on a refused run")
    return {"swap_after_boundary": "post-load refusal, earlier file retired"}


def entries_ok(inp, want, cwd):
    """want: [(role, path)] in order; the appended entries are exactly these, in this order and
    count, each {file, hash, required, role}, hash = sha256 of the file, file relative to cwd when
    the file is under it, else absolute."""
    legacy, read = inp[:2], inp[2:]
    check("B6", [e.get("role") for e in read] == [r for r, _ in want],
          f"appended roles {[e.get('role') for e in read]} != {[r for r, _ in want]} ({len(read)} entries)")
    cwd = Path(cwd).resolve()
    for e, (role, path) in zip(read, want):
        check("B6", set(e) == {"file", "hash", "required", "role"} and e["required"] is True,
              f"{role}: entry {e}")
        a = Path(path).resolve()
        exp = os.path.relpath(a, cwd) if cwd in a.parents else str(a)
        check("B6", e["file"] == exp, f"{role}: file {e['file']} != {exp}")
        check("B6", e["hash"] == "sha256:" + sha(path), f"{role}: hash {e['hash'][:20]} != sha of {path}")
    return legacy


def test_B6_step6_inputs():
    F = fixture()
    out = {}
    # [R2 fix, Beta X-HASH-POLICY R1 Finding 3] the two config files from_json parsed come first:
    # step6_config (--config), upstream_config (the inherited prng_type/mod file)
    # intersection with a reverse file (bytes differ from the forward file)
    d, m = s6_dir("b6_intersection", F["models"]["lightgbm"])
    rows = json.loads((d / "survivors_with_scores.json").read_text())
    (d / "reverse.json").write_text(json.dumps(rows))
    check("B6", sha(d / "reverse.json") != sha(d / "survivors_with_scores.json"), "reverse bytes equal forward")
    p = run_s6(d, m, "intersection", False, reverse="reverse.json")
    check("B6", p.returncode == 0, f"intersection rc {p.returncode}: {p.stderr[-600:]}")
    inp = json.loads(canon(d).read_text())["agent_metadata"]["inputs"]
    legacy = entries_ok(inp, [("step6_config", d / "prediction_config.json"),
                              ("upstream_config", d / "optimal_window_config.json"),
                              ("survivors_forward", d / "survivors_with_scores.json"),
                              ("survivors_reverse", d / "reverse.json"),
                              ("lottery_history", d / "dataset.json"),
                              ("model_sidecar", m / "best_model.meta.json"),
                              ("model_checkpoint", m / "best_model.txt")], d)
    check("B6", legacy == [{"file": str(m / "best_model.txt"), "required": True},
                           {"file": "survivors_with_scores.json", "required": True}],
          f"legacy entries changed: {legacy}")
    check("B6", len(inp) == 9, f"{len(inp)} entries, want 9")
    cfg_hash_orig = inp[2]["hash"]
    out["intersection_reverse"] = [e["file"] for e in inp[2:]]
    # scored: the scored entry is the W2 binding's scored_file_sha256
    d, m = s6_dir("b6_scored", F["models"]["lightgbm"])
    p = run_s6(d, m, "scored", True)
    check("B6", p.returncode == 0, f"scored rc {p.returncode}: {p.stderr[-600:]}")
    inp = json.loads(canon(d).read_text())["agent_metadata"]["inputs"]
    entries_ok(inp, [("step6_config", d / "prediction_config.json"),
                     ("upstream_config", d / "optimal_window_config.json"),
                     ("scored_survivors", d / "survivors_with_scores.json"),
                     ("lottery_history", d / "dataset.json"),
                     ("model_sidecar", m / "best_model.meta.json"),
                     ("model_checkpoint", m / "best_model.txt")], d)
    check("B6", len(inp) == 8, f"{len(inp)} entries, want 8")
    rec = json.loads((d / "sealed.jsonl").read_text().splitlines()[0])
    tib = (rec.get("w2_input") or {}).get("training_input_binding") or {}
    check("B6", inp[4]["hash"] == "sha256:" + str(tib.get("scored_file_sha256")),
          f"scored entry {inp[4]['hash'][:20]} != w2 binding {str(tib.get('scored_file_sha256'))[:12]}")
    out["scored"] = len(inp)
    # [R2 fix, Finding 3] a config whose k changed: the step6_config hash is of the bytes
    # actually parsed (the changed file), and the vote count follows the changed k
    d, m = s6_dir("b6_k", F["models"]["lightgbm"])
    cfg_p = d / "prediction_config.json"
    cfg = json.loads(cfg_p.read_text())
    check("B6", cfg.get("prediction", {}).get("k") == 20, "fixture config k moved")
    cfg["prediction"]["k"] = 5
    cfg_p.write_text(json.dumps(cfg, indent=2))
    p = run_s6(d, m, "intersection", False)
    check("B6", p.returncode == 0, f"k-changed rc {p.returncode}: {p.stderr[-600:]}")
    obj = json.loads(canon(d).read_text())
    inp = obj["agent_metadata"]["inputs"]
    e = inp[2]
    check("B6", e["role"] == "step6_config" and e["hash"] == "sha256:" + sha(cfg_p),
          f"step6_config entry {e} != sha of the changed bytes")
    check("B6", e["hash"] != cfg_hash_orig, "changing k did not change the recorded hash")
    check("B6", len(obj.get("predictions") or []) == 5,
          f"predictions {len(obj.get('predictions') or [])}, want k=5")
    check("B6", inp[3]["role"] == "upstream_config"
          and inp[3]["hash"] == "sha256:" + sha(d / "optimal_window_config.json"),
          f"upstream entry {inp[3]}")
    out["k_changed"] = f"{e['hash'][:12]}... (k=5, {len(obj.get('predictions') or [])} predictions)"
    # models folder outside the working directory: those two entries absolute
    d, m = s6_dir("b6_outside", F["models"]["lightgbm"], outside=True)
    p = run_s6(d, m, "intersection", False)
    check("B6", p.returncode == 0, f"outside rc {p.returncode}: {p.stderr[-600:]}")
    inp = json.loads(canon(d).read_text())["agent_metadata"]["inputs"]
    entries_ok(inp, [("step6_config", d / "prediction_config.json"),
                     ("upstream_config", d / "optimal_window_config.json"),
                     ("survivors_forward", d / "survivors_with_scores.json"),
                     ("lottery_history", d / "dataset.json"),
                     ("model_sidecar", m / "best_model.meta.json"),
                     ("model_checkpoint", m / "best_model.txt")], d)
    check("B6", os.path.isabs(inp[-1]["file"]) and not os.path.isabs(inp[2]["file"]),
          f"paths {[e['file'] for e in inp[2:]]}")
    out["outside"] = [e["file"] for e in inp[2:]]
    # [s58h, attack s56y F4] --models-dir spelled through a symlink to the run folder: the files are
    # under the working directory, so they are recorded relative (real paths compared)
    d, m = s6_dir("b6_linked", F["models"]["lightgbm"])
    link = d.parent / "b6_linked__link"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(d, target_is_directory=True)
    p = run_s6(d, link / "models", "intersection", False)
    check("B6", p.returncode == 0, f"linked rc {p.returncode}: {p.stderr[-600:]}")
    inp = json.loads(canon(d).read_text())["agent_metadata"]["inputs"]
    entries_ok(inp, [("step6_config", d / "prediction_config.json"),
                     ("upstream_config", d / "optimal_window_config.json"),
                     ("survivors_forward", d / "survivors_with_scores.json"),
                     ("lottery_history", d / "dataset.json"),
                     ("model_sidecar", link / "models" / "best_model.meta.json"),
                     ("model_checkpoint", m / "best_model.txt")], d)
    check("B6", not any(os.path.isabs(e["file"]) for e in inp[2:]), f"paths {[e['file'] for e in inp[2:]]}")
    out["linked"] = [e["file"] for e in inp[2:]]
    return out


# ---------------------------------------------------------------------------------------------
# ENC (attack W5): the bytes reads parse and fail exactly as 75dc413's text-mode reads
# ---------------------------------------------------------------------------------------------
# Step 6 strict mode adds helper sites for the scored rows, history and sidecar.
ENC_HELPERS = {PG: ("_read_json_hashed", 9), WO: ("_read_json_bytes", 2), MPO: ("_read_json_bytes", 2)}
# [s58h] helpers the helper above calls, cut with it, and their own call-site counts: window_optimizer's
# _read_json_bytes parses with _parse_json_bytes, which the split also calls on the pre-dispatch bytes
ENC_EXTRA = {WO: (("_parse_json_bytes", 2),)}
# [R1-9] json.load calls the build removed outright, not replaced by a helper: Step 5's
# stale best_model.meta.json sidecar fallback for r2 (L-16 score carry-over)
# Step 6's config peek already shares _load_main_config_section on main.
ENC_REMOVED = {PG: 1, MPO: 1}
# the text-mode reads at BASE (each a `with open(...)` line followed by a json.load line)
ENC_BASE_READS = {
    PG: [("with open(path, 'r') as f:", "data = json.load(f)"),
         ("with open(upstream_config, 'r') as f:", "upstream = json.load(f)"),
         ("with open(sidecar_path) as f:", "self.model_meta = json.load(f)"),
         ("with open(args.survivors_forward, 'r') as f:", "data = json.load(f)"),
         ("with open(args.survivors_reverse, 'r') as f:", "data = json.load(f)"),
         ("with open(args.lottery_history, 'r') as f:", "data = json.load(f)")],
    WO: [('with open(lottery_file, "r") as f:', "lottery_data = json.load(f)"),
         ("with open(_trse_path, 'r') as _f:", "_ctx = json.load(_f)")],
    MPO: [("with open(args.lottery_data) as f:", "lottery_data = json.load(f)")],
}
ENC_LOCALES = {"default": {},
               "ascii": {"LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}}


def enc_cases():
    import codecs
    obj = {"survivors": [{"seed": 1, "score": 0.5}], "draws": [{"draw": 7}]}
    txt = json.dumps(obj)
    pretty = json.dumps(obj, indent=1)
    na = dict(obj, note="café")
    return {
        "utf8_plain": txt.encode("utf-8"),
        "utf8_bom": codecs.BOM_UTF8 + txt.encode("utf-8"),
        "utf16_bom": txt.encode("utf-16"),
        "utf16le_nobom": txt.encode("utf-16-le"),
        "utf32_bom": txt.encode("utf-32"),
        "utf16be_nobom": txt.encode("utf-16-be"),
        "utf8_nonascii": json.dumps(na, ensure_ascii=False).encode("utf-8"),
        "latin1_nonascii": json.dumps(na, ensure_ascii=False).encode("latin-1"),
        "crlf_newlines": pretty.replace("\n", "\r\n").encode("utf-8"),
        "cr_newlines": pretty.replace("\n", "\r").encode("utf-8"),
        "raw_cr_in_string": (txt[:-1] + ', "note": "a\rb"}').encode("utf-8"),
        "escaped_cr_in_string": (txt[:-1] + ', "note": "a\\r\\nb"}').encode("utf-8"),
        "empty": b"",
        "not_json": b"{nope",
    }


def helper_source(rel):
    """The helper function's source text, cut from the (possibly mutated) module by AST."""
    text = src_text(rel)
    name = ENC_HELPERS[rel][0]
    tree = ast.parse(text)
    parts = []
    for nm, nsites in ENC_EXTRA.get(rel, ()) + ((name, None),):
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == nm]
        check("ENC", len(fn) == 1, f"{rel}: {len(fn)} top-level {nm}")
        parts.append(ast.get_source_segment(text, fn[0]))
        if nsites is not None:
            got = text.count(f"{nm}(") - 1
            check("ENC", got == nsites, f"{rel}: {nm}( called at {got} sites, want {nsites}")
    return "\n\n".join(parts), text.count(f"{name}(") - 1   # minus the def line


def json_parse_calls(text):
    """Number of json.load(...) / json.loads(...) calls in a module (AST)."""
    return sum(1 for x in ast.walk(ast.parse(text)) if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute)
               and x.func.attr in ("load", "loads") and isinstance(x.func.value, ast.Name) and x.func.value.id == "json")


def enc_child(spec_path, casesdir, outp):
    """Child process: run the base text-mode read and each helper on every case file."""
    spec = json.loads(Path(spec_path).read_text())

    def base_read(p):
        with open(p) as f:     # 75dc413: `with open(path[, 'r']) as f: json.load(f)`
            return json.load(f)

    loaders = {"base": lambda p: (base_read(p), None)}
    for rel, src in spec.items():
        g = {"json": json, "hashlib": hashlib}
        exec(compile(src, f"{rel}@helper", "exec"), g)   # extras first, then the helper (ENC_EXTRA)
        loaders[rel] = g[ENC_HELPERS[rel][0]]
    with open(os.devnull) as f:
        res = {"_encoding": {"open": f.encoding, "wrapper": io.TextIOWrapper(io.BytesIO()).encoding}}
    for cf in sorted(Path(casesdir).glob("*.json")):
        raw = cf.read_bytes()
        for ln, fn in loaders.items():
            try:
                v, extra = fn(str(cf))
                r = {"cls": "ok", "value": hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()[:16]}
                if ln != "base":   # the hash / bytes are of the raw file bytes
                    r["raw_ok"] = extra == raw if isinstance(extra, bytes) else extra == hashlib.sha256(raw).hexdigest()
            except Exception as e:
                r = {"cls": type(e).__name__, "value": None}
            res[f"{cf.stem}|{ln}"] = r
    Path(outp).write_text(json.dumps(res))


def test_ENC_text_mode_parity():
    g = fresh("enc")
    cases = g / "cases"
    cases.mkdir()
    allcases = enc_cases()
    for n, b in allcases.items():
        (cases / f"{n}.json").write_bytes(b)
    spec = {}
    for rel, (name, nsites) in ENC_HELPERS.items():
        base_text = base_src(rel).read_text()
        for a, b in ENC_BASE_READS[rel]:
            i = base_text.find(a)
            check("ENC", i >= 0 and base_text[i:].split("\n", 2)[1].strip() == b,
                  f"{BASE} {rel}: text-mode read {a!r} / {b!r} not found")
        src, calls = helper_source(rel)
        check("ENC", calls == nsites, f"{rel}: {name}( called at {calls} sites, want {nsites}")
        # [s58h, attack s56y MZ4] no parse beside the helpers: the module has the json.load/json.loads calls
        # BASE had, minus the reads replaced or consolidated, plus the helper's own parse.
        # An extra parse alongside the helper increases this count.
        want_parses = json_parse_calls(base_text) - len(ENC_BASE_READS[rel]) + 1 - ENC_REMOVED.get(rel, 0)
        got_parses = json_parse_calls(src_text(rel))
        check("ENC", got_parses == want_parses,
              f"{rel}: {got_parses} json.load/json.loads calls, want {want_parses} ({BASE} minus the "
              f"{len(ENC_BASE_READS[rel])} replaced reads plus the helper's one): a parse beside the helper")
        spec[rel] = src
    (g / "spec.json").write_text(json.dumps(spec))
    procs = {}
    for loc, lenv in ENC_LOCALES.items():
        o = g / f"{loc}.json"
        procs[loc] = (o, subprocess.Popen([PY, str(Path(__file__).resolve()), "--enc-child", str(g / "spec.json"),
                                           str(cases), str(o)], cwd=str(g), env=dict(ENV, **lenv),
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    lines, diffs, n = [], [], 0
    for loc, (o, pr) in procs.items():
        log, _ = pr.communicate(timeout=600)
        check("ENC", pr.returncode == 0 and o.exists(), f"child {loc} rc {pr.returncode}: {log[-400:]}")
        r = json.loads(o.read_text())
        enc = r["_encoding"]
        check("ENC", enc["open"] == enc["wrapper"], f"{loc}: open {enc['open']} != wrapper {enc['wrapper']}")
        if loc == "ascii":
            check("ENC", enc["open"].lower().replace("-", "") != "utf8", f"ascii pass is UTF-8 here ({enc['open']})")
        lines += [f"locale={loc} (text-mode encoding {enc['open']})",
                  "| case | " + " | ".join(ENC_HELPERS) + " |", "|" + "---|" * (len(ENC_HELPERS) + 1)]
        for case in allcases:
            b = r[f"{case}|base"]
            cells = []
            for rel in ENC_HELPERS:
                c = r[f"{case}|{rel}"]
                n += 1
                same = (b["cls"], b["value"]) == (c["cls"], c["value"]) and c.get("raw_ok", True)
                if not same:
                    diffs.append(f"{loc} {case} {rel}: base {b['cls']} new {c['cls']}"
                                 + ("" if c.get("raw_ok", True) else " (hash/bytes not of the raw file)"))
                cells.append(f"{b['cls']} / {c['cls']}" + ("" if same else " CHANGED"))
            lines.append(f"| {case} | " + " | ".join(cells) + " |")
        lines.append("")
    (g / "enc_table.md").write_text("\n".join(lines))
    check("ENC", not diffs, f"{len(diffs)} of {n} cells differ from {BASE}: " + "; ".join(diffs[:6]))
    # end to end: Step 6 with a BOM-prefixed input, exit code and canonical file as 75dc413; one case
    # per Step 6 read site (s58h, attack s56y MZ4: a site that calls the helper and then reparses)
    F = fixture()
    e2e = {}
    for site in ("lottery_history", "survivors_forward", "survivors_reverse", "sidecar"):
        rcs = {}
        for who in ("base", "current"):
            d, m = s6_dir(f"enc_bom_{site}_{who}", F["models"]["lightgbm"])
            target = {"lottery_history": d / "dataset.json", "survivors_forward": d / "survivors_with_scores.json",
                      "survivors_reverse": d / "reverse.json", "sidecar": m / "best_model.meta.json"}[site]
            if site == "survivors_reverse":
                shutil.copy(d / "survivors_with_scores.json", target)
            target.write_bytes(b"\xef\xbb\xbf" + target.read_bytes())
            p = run_s6(d, m, "intersection", False, reverse="reverse.json" if site == "survivors_reverse" else None,
                       src=base_src(PG) if who == "base" else None, tag=f"_{who}")
            rcs[who] = (p.returncode, canon(d).exists())
        check("ENC", rcs["base"] == rcs["current"], f"BOM {site}: {BASE} {rcs['base']} vs current {rcs['current']}")
        e2e[site] = rcs["current"]
    return (f"{n} cells ({len(allcases)} inputs x {len(ENC_HELPERS)} helpers x {len(ENC_LOCALES)} locales) equal "
            f"to {BASE}; 9 sites; BOM e2e (rc, canonical) as {BASE}: {e2e}")


GATES = {"B1": test_B1_history_hashes, "B2": test_B2_dataset_hash, "W2": test_W2_frozen_then_changed,
         "W2R": test_W2R_no_second_read,
         "B3": test_B3_context_hash, "B4": test_B4_lottery_data_hash, "B5": test_B5_checkpoint,
         "B5POST": test_B5_postload_swap,
         "W3": test_W3_missing_checkpoint, "W4": test_W4_retire_on_refusal, "B6": test_B6_step6_inputs,
         "ENC": test_ENC_text_mode_parity}


def run_gates(only):
    res = {}
    for g in only:
        try:
            res[g] = ("PASS", GATES[g]())
        except GateFail as e:
            res[g] = ("FAIL", str(e))
        except Exception as e:
            res[g] = ("ERROR", f"{type(e).__name__}: {e}")
    return res


def _run_mutant(name):
    gate = MUTANTS[name][3]
    p = subprocess.run([PY, __file__, "--only", gate, "--json"], capture_output=True, text=True,
                       env=dict(os.environ, HASH_MUTANT=name), timeout=3600)
    line = next((l for l in p.stdout.splitlines() if l.startswith("GATES ")), None)
    return json.loads(line[6:]).get(gate) if line else ("ERROR", p.stderr[-300:])


def main():
    import argparse
    if len(sys.argv) > 1 and sys.argv[1] == "--enc-child":
        enc_child(*sys.argv[2:5])
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(GATES))
    ap.add_argument("--no-mutants", action="store_true")
    ap.add_argument("--jobs", type=int, default=8, help="mutants run side by side")
    ap.add_argument("--json", action="store_true", help="(child) print gate results as JSON")
    a = ap.parse_args()
    only = [g for g in a.only.split(",") if g]
    res = run_gates(only)
    if a.json:
        print("GATES " + json.dumps(res))
        return 0
    bad = 0
    for g, (st, det) in res.items():
        print(f"{st:5} {g}  {det}", flush=True)
        bad += st != "PASS"
    if bad or a.no_mutants:
        print(f"gates: {len(res) - bad}/{len(res)} PASS")
        return 1 if bad else 0
    from concurrent.futures import ThreadPoolExecutor
    names = [n for n, m in MUTANTS.items() if m[3] in only]
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        results = dict(zip(names, ex.map(_run_mutant, names)))
    mut_bad = 0
    for name in names:
        r = results[name]
        red = r[0] == "FAIL"
        mut_bad += not red
        print(f"{'RED  ' if red else 'GREEN'} {name} -> {MUTANTS[name][3]} ({MUTANTS[name][4]}): {str(r[1])[:220]}")
    print(f"gates: {len(res)}/{len(res)} PASS; mutants red: {len(names) - mut_bad}/{len(names)}")
    return 1 if mut_bad else 0


if __name__ == "__main__":
    sys.exit(main())
