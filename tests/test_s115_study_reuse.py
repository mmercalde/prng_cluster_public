"""[S115 R1] A Step 5 Optuna study reopened by name is reused only when every COMPLETE trial replays under the
current search space; otherwise Step 5 refuses it with a WARNING, does not halt, and runs on a fresh study named
<old>_<UTC timestamp> (owner ruling 2026-12-07 07:37, OWNER_RULING_r22_r1_no_halt_20261207.txt).
[s122a] B-1: a stored DISTRIBUTION Optuna would refuse (changed categorical choices, changed log setting) also
goes to the fresh-study path, or Optuna raises ValueError on the first trial and Step 5 halts (s119a BREAK).
R-1: every Step 5 study name carries the _r22 package marker, so a pre-package-named study is never reopened.

Real Step 5 CLI (LightGBM, CPU, 2 trials, 2 folds), each scenario in its own copied code tree
(tests/s115_step5_tree.py). Every tree first runs once on a fresh study, then:
  compatible : runs again unchanged                                 -> reused True, the old study gets the trials
  missing    : a COMPLETE best trial without colsample_bytree added -> reused False, fresh study, run completes
  oor        : a COMPLETE best trial with n_estimators 900 (current range 100-500; Optuna only warns) -> as missing
  marker     : a study under the pre-package name (marked name minus _r22) holds an unreplayable trial; the
               marked study is reused, the pre-package one is never even consulted (R-1)
The B-1 distribution cases run the s119a repro in the tree (no model training): an old study whose stored
distributions changed is refused, a fresh study runs to completion, the old study is byte-identical:
  dist_log   : LightGBM learning_rate stored linear, current log   -> reused False, fresh study, optimize OK
  dist_cat   : NN batch_size stored [256, 512], current [256,512,1024] -> as dist_log
[s127a] The two R-22 R1 Q2 fixes, same repro harness:
  dist_fail  : NN study holding ONE FAIL trial (a crash mid-trial) with an incompatible stored batch_size
               distribution, ZERO COMPLETE trials -> refused, fresh study, old study byte-identical, no halt
               (the Q2(b) path: Optuna's own storage check inspects ALL stored trial params regardless of state)
  twice      : the dist_log old study refused TWICE back-to-back (same second) -> two distinct fresh studies,
               each completes, old study byte-identical, no DuplicatedStudyError (the Q2(a) name-collision fix)
[s129a] Beta X-R22-FINALFIT R1 Q2 (LIVE) and the two THEORETICAL paths:
  seed_change: run1 default split seed 42, run2 --split-seed 1125, same directory -> the stored trials were
               fitted on another split: reused False, fresh study, run completes, old study unchanged (Q2(a))
  seed_same  : run1 and run2 both --split-seed 1125 -> reused True (the control)
  journal    : the dist_cat NN study in a JOURNAL file (n_jobs 2, the multi-GPU NN route) -> refused, fresh journal
               study completes, the old journal file byte-identical (Q2(b))
  lookup_fail: the study-name lookup raises; the dist_log study is still found (by loading it) and refused,
               no halt (THEORETICAL 1)
  queued     : an NN study holding only a QUEUED request (enqueue_trial) batch_size 128, outside today's choices
               -> refused, no halt (THEORETICAL 2)
Mutants (strict: applied once, mutated line ran, credited check fails):
  RM1 replay check skipped                  (missing)    -> R3_incompatible_run_completes_on_fresh_study
  RM2 out-of-range values not counted       (oor)        -> R4_out_of_range_not_reused
  RM3 a compatible study is not reused      (compatible) -> R2_compatible_reused
  RM4 stored-distribution check skipped     (dist_log)   -> R5_dist_log_change_not_reused
  RM5 stored-distribution check skipped     (dist_cat)   -> R6_dist_cat_change_not_reused
  RM6 the _r22 marker dropped               (marker)     -> R7_marker_prepackage_study_not_reopened
  RM7 only COMPLETE trials checked          (dist_fail)  -> R8_fail_trial_incompatible_dist_not_reused
  RM8 fresh name one-second resolution      (twice)      -> R9_two_refusals_same_second_distinct_fresh_studies
  RM9 fit-identity check skipped            (seed_change)-> R10_seed_change_fresh_study
  RM10 trials not stamped with the identity (seed_same)  -> R11_same_seed_reused
  RM11 existing study opened by create_study(load_if_exists=True) (journal) -> R12_journal_refusal_old_journal_identical
  RM12 a study found after a failed lookup returned unchecked (lookup_fail) -> R13_lookup_failure_still_validated
  RM13 queued requests not checked          (queued)     -> R14_queued_request_checked
[s136a] Beta X-R22-FINALFIT R2 Q2 (LIVE): the fit identity also carries the effective CV fold count and the
effective NN dropout override, so a rerun under another --k-folds or --dropout does not reuse trials scored
under the old setting (warning + fresh study, no halt):
  folds_change  : LightGBM, run1 --k-folds 2, run2 --k-folds 3 -> reused False, reason names cv_folds 2 -> 3
  dropout_change: NN, run1 --dropout 0.3, run2 --dropout 0.4    -> reused False, reason names
                  nn_dropout_override 0.3 -> 0.4
  dropout_same  : NN, both --dropout 0.3                         -> reused True (the same-settings control;
                  `compatible` is the LightGBM one, identity cv_folds 2, nn_dropout_override None)
  RM14 cv_folds left out of the identity    (folds_change)  -> R15_folds_change_fresh_study
  RM15 dropout left out of the identity     (dropout_change)-> R16_dropout_change_fresh_study
"""
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

import s115_step5_tree as T

MPO = "meta_prediction_optimizer_anti_overfit.py"
CLI_KINDS = ("compatible", "missing", "oor", "marker", "seed_change", "seed_same",
             "folds_change", "dropout_change", "dropout_same")
# [s129a] Step 5 CLI extra args (run1, run2) per kind; others run both with none
# [s136a] T.step5_argv passes --k-folds 2 before `extra`, so a later --k-folds 3 wins (argparse: last one)
SEED_ARGS = {"seed_change": ((), ("--split-seed", "1125")),
             "seed_same": (("--split-seed", "1125"), ("--split-seed", "1125")),
             "folds_change": ((), ("--k-folds", "3")),
             "dropout_change": (("--dropout", "0.3"), ("--dropout", "0.4")),
             "dropout_same": (("--dropout", "0.3"), ("--dropout", "0.3"))}
# [s136a] Step 5 model per CLI kind (default lightgbm): --dropout reaches the trials only on the NN route
CLI_MODEL = {"dropout_change": "neural_net", "dropout_same": "neural_net"}
REPRO_KINDS = ("dist_log", "dist_cat", "dist_fail", "twice", "journal", "lookup_fail", "queued")
REPRO_MODEL = {"dist_log": "lightgbm", "dist_cat": "neural_net", "dist_fail": "neural_net", "twice": "lightgbm",
               "journal": "neural_net", "lookup_fail": "lightgbm", "queued": "neural_net"}
# sys.argv[4] is BOTH the old-space selector AND the kind dispatcher (the script's `if kind == "twice"`), so
# it must be the kind name itself; 'twice' selects the log old-space through the script's else branch.
REPRO_SPACE = {"dist_log": "log", "dist_cat": "cat", "dist_fail": "fail", "twice": "twice",
               "journal": "journal", "lookup_fail": "lookup_fail", "queued": "queued"}
REPRO_NAME = {"dist_log": "old_lgb", "dist_cat": "old_nn", "dist_fail": "old_fail", "twice": "old_twice",
              "journal": "old_journal", "lookup_fail": "old_lookup", "queued": "old_queued"}
EXPECTED_MSG = {"dist_log": "different log configuration", "dist_cat": "dynamic value space",
                "dist_fail": "dynamic value space", "twice": "different log configuration",
                "journal": "dynamic value space", "lookup_fail": "different log configuration",
                "queued": "(queued request)"}
CHECK_NAME = {"dist_log": "R5_dist_log_change_not_reused", "dist_cat": "R6_dist_cat_change_not_reused",
              "dist_fail": "R8_fail_trial_incompatible_dist_not_reused",
              "twice": "R9_two_refusals_same_second_distinct_fresh_studies",
              "journal": "R12_journal_refusal_old_journal_identical",
              "lookup_fail": "R13_lookup_failure_still_validated",
              "queued": "R14_queued_request_checked"}
Q2A_CHECK = "R9_two_refusals_same_second_distinct_fresh_studies"
Q2_REPRO = ("dist_fail", "twice", "journal", "lookup_fail", "queued")
Q2B_CHECK = "R8_fail_trial_incompatible_dist_not_reused"


# [s127a Q2(a)] the RM8 mutant target: the fixed fresh-name helper + retry loop (mpo:_s115_open_study), and its
# replacement — the pre-fix one-second-resolution name, forced to a constant when the mutant marker is present
# so the second refusal in the same second deterministically collides and raises DuplicatedStudyError.
_RM8_OLD = (
    "        from datetime import timezone as _tz\n"
    "        def _fresh_name(_attempt=0):\n"
    "            now = datetime.now(_tz.utc)\n"
    "            stamp = now.strftime('%Y%m%dT%H%M%S') + f\"{now.microsecond:06d}\"\n"
    "            return f\"{study_name}_{stamp}_p{os.getpid()}{('_a%d' % _attempt) if _attempt else ''}Z\"\n"
    "        reasons = []\n"
    "        if problems:\n"
    "            reasons.append(f\"{len(problems)} of {n_checked} stored trials cannot be replayed under the current \"\n"
    "                           f\"search space; first: {problems[0]}\")\n"
    "        if id_problems:\n"
    "            reasons.append(f\"{len(id_problems)} of {n_checked} stored trials were fitted on a different split \"\n"
    "                           f\"or training input; first: {id_problems[0]}\")\n"
    "        reason = \"; \".join(reasons)\n"
    "        self.logger.warning(\"=\" * 70)\n"
    "        self.logger.warning(f\"[S115] WARNING: reopened Optuna study {study_name!r} NOT reused: {reason}\")\n"
    "        new_storage, new_label = None, None\n"
    "        for attempt in range(10):\n"
    "            new_name = _fresh_name(attempt)\n"
    "            new_storage, new_label = self._step5_study_storage(new_name, n_jobs)\n"
    "            try:\n"
    "                study = _create(new_name, new_storage)\n"
    "                break\n"
    "            except optuna_mod.exceptions.DuplicatedStudyError:\n"
    "                self.logger.warning(f\"[S115] fresh-study name {new_name!r} already taken; rolling a new one\")\n"
    "        else:\n"
    "            # [s127a Q2(a)] unreachable in practice: each attempt's name carries the attempt index, so a\n"
    "            # DuplicatedStudyError cannot repeat; a broken storage would raise something else above.\n"
    "            raise RuntimeError(f\"[S115] could not create a fresh study after {study_name!r} was refused\")\n"
)
_RM8_NEW = (
    "        from datetime import timezone as _tz\n"
    "        new_name = f\"{study_name}_{datetime.now(_tz.utc).strftime('%Y%m%dT%H%M%SZ')}\" if not " + T.HIT + " else f\"{study_name}_ONESECZ\"\n"
    "        reason = \"; \".join(([f\"{len(problems)} of {n_checked} stored trials cannot be replayed under the \"\n"
    "                                 f\"current search space; first: {problems[0]}\"] if problems else []) +\n"
    "                               ([f\"{len(id_problems)} of {n_checked} stored trials were fitted on a \"\n"
    "                                 f\"different split or training input; first: {id_problems[0]}\"] if id_problems else []))\n"
    "        self.logger.warning(\"=\" * 70)\n"
    "        self.logger.warning(f\"[S115] WARNING: reopened Optuna study {study_name!r} NOT reused: {reason}\")\n"
    "        new_storage, new_label = self._step5_study_storage(new_name, n_jobs)\n"
    "        study = _create(new_name, new_storage)\n"
)
MUTANTS = {
    "RM1_replay_check_skipped": ((MPO, "        problems = self._s115_replay_problems(study)\n",
                                  f"        problems = [] if {T.HIT} else self._s115_replay_problems(study)\n"),
                                 "missing", "R3_incompatible_run_completes_on_fresh_study"),
    # [s129a] anchored with the next line: the queued-request branch has its own, deeper-indented copy
    "RM2_out_of_range_ignored": ((MPO, "                if out_of_range:\n                    problems.append(f\"trial {t.number}: {out_of_range[0]}\")\n",
                                  f"                if out_of_range and not {T.HIT}:\n                    problems.append(f\"trial {{t.number}}: {{out_of_range[0]}}\")\n"),
                                 "oor", "R4_out_of_range_not_reused"),
    "RM3_compatible_not_reused": ((MPO, "        if not problems and not id_problems:\n",
                                   f"        if not problems and not id_problems and not {T.HIT}:\n"),
                                  "compatible", "R2_compatible_reused"),
    # [s122a B-1] skip the stored-vs-current distribution comparison: both repro cases are reused and the first
    # trial's suggest_* raises ValueError (exactly the s119a break)
    "RM4_dist_check_skipped": ((MPO, "                for name, current in ft.distributions.items():\n",
                                f"                for name, current in ([] if {T.HIT} else ft.distributions.items()):\n"),
                               "dist_log", "R5_dist_log_change_not_reused"),
    "RM5_dist_check_skipped": ((MPO, "                for name, current in ft.distributions.items():\n",
                                f"                for name, current in ([] if {T.HIT} else ft.distributions.items()):\n"),
                               "dist_cat", "R6_dist_cat_change_not_reused"),
    # [s122a R-1] drop the marker: run1 then creates the study under the pre-package name, the pre-package
    # study IS consulted and refused
    "RM6_marker_dropped": ((MPO,
                            f"        study_name = f\"step5_{{self.model_type}}_{{feature_h}}_{{data_h}}{{_study_suffix}}{{STEP5_STUDY_MARKER}}\"\n",
                            f"        study_name = f\"step5_{{self.model_type}}_{{feature_h}}_{{data_h}}{{_study_suffix}}\" if {T.HIT} "
                            f"else f\"step5_{{self.model_type}}_{{feature_h}}_{{data_h}}{{_study_suffix}}{{STEP5_STUDY_MARKER}}\"\n"),
                           "marker", "R7_marker_prepackage_study_not_reopened"),
    # [s127a Q2(b)] only COMPLETE trials checked: the dist_fail study (one FAIL trial, zero COMPLETE) is reused
    # and the first suggest_* raises ValueError from Optuna's own storage check -> repro crashes, check red
    "RM7_only_complete_checked": ((MPO,
                                   "        for t in study.get_trials(deepcopy=False, states=None):\n"
                                   "            if not t.params:\n                # [s129a THEORETICAL 2]",
                                   f"        for t in study.get_trials(deepcopy=False, states=((optuna.trial.TrialState.COMPLETE,) if {T.HIT} else None)):\n"
                                   "            if not t.params:\n                # [s129a THEORETICAL 2]"),
                                  "dist_fail", Q2B_CHECK),
    # [s127a Q2(a)] the fresh name falls back to one-second resolution (no pid/microsecond, no retry): the
    # second refusal of the same study in the same second raises DuplicatedStudyError -> repro crashes, red
    "RM8_fresh_name_one_second": ((MPO, _RM8_OLD, _RM8_NEW), "twice", Q2A_CHECK),
    # [s129a Q2(a)] the fit-identity comparison skipped: a study whose trials were fitted on split seed 42 is
    # reused by a --split-seed 1125 run (Beta's stale-CV-winner case)
    "RM9_identity_check_skipped": ((MPO, "        id_problems = self._s115_identity_problems(study, identity)\n",
                                    f"        id_problems = [] if {T.HIT} else self._s115_identity_problems(study, identity)\n"),
                                   "seed_change", "R10_seed_change_fresh_study"),
    # [s129a Q2(a)] trials are not stamped: run2 with the SAME seed finds no identity and refuses (the control)
    "RM10_identity_not_stamped": ((MPO, "        if getattr(self, '_s115_identity', None) is not None:\n",
                                   f"        if getattr(self, '_s115_identity', None) is not None and not {T.HIT}:\n"),
                                  "seed_same", "R11_same_seed_reused"),
    # [s129a Q2(b)] the R1 opener: create_study(load_if_exists=True) on the existing study, which appends a
    # CREATE_STUDY record to the journal before it sees the duplicate name
    "RM11_existing_opened_by_create": ((MPO, "        if study is None:\n            study = _load(study_name, storage)\n",
                                        "        if study is None:\n            study = (optuna_mod.create_study(study_name=study_name, "
                                        "direction='maximize', sampler=sampler_cls(seed=42), storage=storage, "
                                        f"load_if_exists=True) if {T.HIT} else _load(study_name, storage))\n"),
                                       "journal", "R12_journal_refusal_old_journal_identical"),
    # [s129a THEORETICAL 1] the R1 behaviour after a failed lookup: the study found is handed back unchecked
    "RM12_lookup_found_unchecked": ((MPO, "        if not existed:\n            study = _create(study_name, storage)\n",
                                     f"        if study is not None and {T.HIT}:\n"
                                     "            self.study_reuse_record = {\"reopened_study\": None, \"reused\": None}\n"
                                     "            return study, study_name, storage, storage_label\n"
                                     "        if not existed:\n            study = _create(study_name, storage)\n"),
                                    "lookup_fail", "R13_lookup_failure_still_validated"),
    # [s129a THEORETICAL 2] a queued request (empty params) skipped like an empty persisted distribution
    "RM13_queued_unchecked": ((MPO, '                fixed = (t.system_attrs or {}).get("fixed_params")\n',
                               f'                fixed = None if {T.HIT} else (t.system_attrs or {{}}).get("fixed_params")\n'),
                              "queued", "R14_queued_request_checked"),
    # [s136a R2 Q2] each new identity field dropped (stamped and compared as None): the rerun under another
    # --k-folds / --dropout reuses the trials scored under the old setting (Beta's probes)
    "RM14_folds_not_in_identity": ((MPO, '"train_val_sha256": tv, "cv_folds": self._s115_effective_folds(),\n',
                                    f'"train_val_sha256": tv, "cv_folds": None if {T.HIT} else self._s115_effective_folds(),\n'),
                                   "folds_change", "R15_folds_change_fresh_study"),
    "RM15_dropout_not_in_identity": ((MPO, '"nn_dropout_override": self._s115_effective_dropout()}\n',
                                      f'"nn_dropout_override": None if {T.HIT} else self._s115_effective_dropout()}}\n'),
                                     "dropout_change", "R16_dropout_change_fresh_study"),
}


# [s122a B-1] the s119a repro (r1_repro.py, owner-referenced): an old study built under the pre-package search
# space, then _s115_open_study + one trial through the REAL suggest path. Fixed behaviour: reuse refused, fresh
# study created, optimize completes, the old study's db is byte-identical. Broken: reused, the first trial
# raises ValueError and a FAIL trial lands in the old study.
# [s127a Q2(b)] kind "fail": the old study holds ONE FAIL trial (simulated crash mid-trial) with a stored
# batch_size distribution the current space does not have, ZERO COMPLETE trials. Fixed behaviour: refused (the
# any-state check), fresh study completes, old db byte-identical, no halt.
# [s127a Q2(a)] kind "twice": the same incompatible old study is refused TWICE back-to-back (same second).
# Fixed behaviour: two distinct fresh studies, both complete, old db byte-identical. Broken (one-second names):
# the second refusal raises DuplicatedStudyError.
REPRO = r'''
import hashlib, json, logging, os, sys
sys.path.insert(0, sys.argv[1]); os.chdir(sys.argv[2])
os.makedirs("optuna_studies", exist_ok=True)
import optuna
from optuna.samplers import TPESampler
optuna.logging.set_verbosity(optuna.logging.ERROR)
import meta_prediction_optimizer_anti_overfit as M
o = object.__new__(M.AntiOverfitMetaOptimizer)
o.model_type = sys.argv[3]
o.logger = logging.getLogger("x")
logging.basicConfig(level=logging.WARNING)
# [s129a] the repro's own split/input identity; old trials carry it, so only the search-space check decides
o.split_record = {"seed": 42, "permutation_sha256": "0" * 64, "n_test": 48}
o.data_context = {"training_input": {"file_sha256": "1" * 64}}
IDENT = o._s115_fit_identity()
name = sys.argv[5]
kind = sys.argv[4]
journal = kind == "journal"
n_jobs = 2 if journal else 1
path = "optuna_studies/%s.%s" % (name, "log" if journal else "db")
def make_storage():
    if journal:
        from optuna.storages import JournalStorage
        from optuna.storages.journal import JournalFileBackend
        return JournalStorage(JournalFileBackend(path))
    return "sqlite:///" + path
st = optuna.create_study(study_name=name, direction="maximize", storage=make_storage())
def old_space(t):
    t.set_user_attr(M.AntiOverfitMetaOptimizer.S115_FIT_IDENTITY_ATTR, dict(IDENT))
    if kind in ("cat", "fail", "journal"):   # pre-package categorical choices, a subset of today's
        t.suggest_int("n_layers", 2, 2); t.suggest_int("layer_0", 64, 256); t.suggest_int("layer_1", 32, 64)
        t.suggest_float("dropout", .2, .6); t.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        t.suggest_categorical("batch_size", [256, 512]); t.suggest_int("epochs", 50, 200)
        t.suggest_int("patience", 10, 30)
        if kind == "fail":
            raise RuntimeError("simulated crash mid-trial")
    else:                      # log / twice / lookup_fail: pre-package learning_rate was linear, not log
        t.suggest_int("n_estimators", 100, 500); t.suggest_int("max_depth", 3, 12)
        t.suggest_float("learning_rate", 0.01, 0.3); t.suggest_float("subsample", .6, 1)
        t.suggest_float("colsample_bytree", .6, 1)
    return 0.5
if kind == "queued":
    # [s129a THEORETICAL 2] only a queued request, never run: empty params, the value in system_attrs
    st.enqueue_trial({"batch_size": 128})
else:
    st.optimize(old_space, n_trials=(1 if kind == "fail" else 3),
                catch=((RuntimeError,) if kind == "fail" else ()))
del st
before = hashlib.sha256(open(path, "rb").read()).hexdigest()
if kind == "lookup_fail":
    def _boom(*a, **k):
        raise RuntimeError("simulated study-name lookup failure")
    optuna.study.get_all_study_names = _boom
storage = make_storage()
# NOTE: the call's third return value is the FRESH study's storage; it must not overwrite `storage`, or the
# second call below would open the fresh study's db instead of refusing the same old study again (Q2(a)).
study, nm, fresh_storage, lbl = o._s115_open_study(optuna, TPESampler, name, storage, "", n_jobs)
rec1 = dict(o.study_reuse_record)
study2 = None
if kind == "twice":
    study2, nm2, storage2, lbl2 = o._s115_open_study(optuna, TPESampler, name, storage, "", n_jobs)
study.optimize(lambda t: (o._sample_hyperparameters(t), 0.1)[1], n_trials=1)
if study2 is not None:
    study2.optimize(lambda t: (o._sample_hyperparameters(t), 0.1)[1], n_trials=1)
after = hashlib.sha256(open(path, "rb").read()).hexdigest()
rec2 = dict(o.study_reuse_record)
def exists(nm):
    return os.path.exists("optuna_studies/%s.%s" % (nm, "log" if journal else "db"))
print("R122AJSON " + json.dumps({
    "record": rec2, "rec1": rec1, "old_unchanged": before == after, "old_sha_before": before, "old_sha_after": after,
    "new_study_exists": exists(rec2.get("new_study") or "NONE"),
    "new1_exists": exists(rec1.get("new_study") or "NONE"),
    "n_complete": len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))}))
'''


def studies(tree):
    return sorted((tree / "optuna_studies").glob("step5_*.db"))   # [s136a] any model (NN kinds)


def trial_rows(db):
    """(number, state, value, sorted params) of every trial, read-only."""
    con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    try:
        rows = con.execute("SELECT t.trial_id, t.number, t.state, v.value FROM trials t "
                           "LEFT JOIN trial_values v ON v.trial_id=t.trial_id ORDER BY t.number").fetchall()
        out = []
        for tid, num, state, val in rows:
            ps = sorted(con.execute("SELECT param_name, param_value FROM trial_params WHERE trial_id=?", (tid,)))
            out.append((num, state, val, ps))
        return out
    finally:
        con.close()


def inject(db, kind):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.load_study(study_name=db.stem, storage=f"sqlite:///{db}")
    bt = st.best_trial
    params, dists = dict(bt.params), dict(bt.distributions)
    if kind == "missing":
        params.pop("colsample_bytree"), dists.pop("colsample_bytree")
    else:
        params["n_estimators"] = 900
        dists["n_estimators"] = optuna.distributions.IntDistribution(100, 1000)
    # [s129a] the injected trial keeps the best trial's fit identity (same split and input), so only the
    # search-space check decides these two scenarios
    st.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=10.0,
                                           user_attrs=dict(bt.user_attrs)))


def old_study_for(tree, old_stem):
    """[s122a R-1] A study under the pre-package name (the marked name minus the _r22 marker) holding one
    COMPLETE trial whose stored learning_rate distribution is linear (log=False): current code samples it as
    log=True, so any run that consulted this study would have to refuse it (B-1)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    db = tree / "optuna_studies" / f"{old_stem}.db"
    st = optuna.create_study(study_name=old_stem, direction="maximize", storage=f"sqlite:///{db}",
                             load_if_exists=True)
    params = {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.8,
              "colsample_bytree": 0.8}
    dists = {"n_estimators": optuna.distributions.IntDistribution(100, 500),
             "max_depth": optuna.distributions.IntDistribution(3, 12),
             "learning_rate": optuna.distributions.FloatDistribution(0.01, 0.3),   # linear = pre-package
             "subsample": optuna.distributions.FloatDistribution(0.6, 1.0),
             "colsample_bytree": optuna.distributions.FloatDistribution(0.6, 1.0)}
    st.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=0.3))
    return db


def scenario(tree, s5, lot, kind):
    x1, x2 = SEED_ARGS.get(kind, ((), ()))
    model = CLI_MODEL.get(kind, "lightgbm")
    first = T.run_step5(tree, s5, lot, model=model, tag="run1", extra=x1)
    dbs1 = studies(tree)
    old_db = None
    if kind == "marker":
        old_db = old_study_for(tree, dbs1[0].stem[:-len("_r22")])
    elif kind in ("missing", "oor") and len(dbs1) == 1:   # [s129a] only these two inject a trial
        inject(dbs1[0], kind)
    before = trial_rows(dbs1[0]) if len(dbs1) == 1 else None
    before_old = trial_rows(old_db) if old_db is not None else None
    second = T.run_step5(tree, s5, lot, model=model, tag="run2", extra=x2)
    return {"kind": kind, "first": first, "second": second, "dbs1": dbs1, "before": before,
            "after_old": trial_rows(dbs1[0]) if len(dbs1) == 1 else None,
            "old_db": old_db, "before_old": before_old,
            "after_old_db": trial_rows(old_db) if old_db is not None else None, "dbs2": studies(tree)}


def repro_scenario(tree, kind):
    p = subprocess.run([sys.executable, "-B", "-c", REPRO, str(tree), str(tree), REPRO_MODEL[kind],
                        REPRO_SPACE[kind], REPRO_NAME[kind]], cwd=tree, env=T.env_for(tree),
                       capture_output=True, text=True, timeout=600)
    line = [l for l in p.stdout.splitlines() if l.startswith("R122AJSON ")]
    obs = json.loads(line[-1][len("R122AJSON "):]) if line else None
    return {"kind": kind, "rc": p.returncode, "obs": obs, "stderr": p.stderr}


def checks(o):
    f, s = o["first"], o["second"]
    rec1 = (f["meta"] or {}).get("optuna_study_reuse")
    rec2 = (s["meta"] or {}).get("optuna_study_reuse") or {}
    old = o["dbs1"][0].stem if len(o["dbs1"]) == 1 else None
    res = {"R0_fresh_study_records_reused_null": (f["rc"] == 0 and len(o["dbs1"]) == 1
                                                  and rec1 == {"reopened_study": None, "reused": None},
                                                  f"rc {f['rc']} dbs {[d.name for d in o['dbs1']]} record {rec1}")}
    ident2 = rec2.get("fit_identity") or {}
    side2 = (s["meta"] or {}).get("step5_split") or {}
    # [s129a] the reused record also names the fit identity it was checked against: this run's split
    ident_ok = (ident2.get("split_seed") == side2.get("seed") and side2.get("seed") is not None
                and ident2.get("permutation_sha256") == side2.get("permutation_sha256")
                and ident2.get("n_test") == side2.get("n_test")
                and isinstance(ident2.get("training_input_sha256"), str)
                and isinstance(ident2.get("train_val_sha256"), str))
    rec2_core = {k: v for k, v in rec2.items() if k != "fit_identity"}
    if o["kind"] in ("compatible", "seed_same", "dropout_same"):
        n_complete = sum(1 for r in (o["after_old"] or []) if r[1] == "COMPLETE")
        name = {"compatible": "R2_compatible_reused", "seed_same": "R11_same_seed_reused",
                "dropout_same": "R17_same_dropout_reused"}[o["kind"]]
        want_seed = 1125 if o["kind"] == "seed_same" else 42
        # [s136a] the identity names the effective settings: 2 folds, dropout override only on the NN route
        want_dropout = 0.3 if o["kind"] == "dropout_same" else None
        res[name] = (
            s["rc"] == 0 and rec2_core == {"reopened_study": old, "reused": True, "trials_checked": 2}
            and ident_ok and ident2.get("split_seed") == want_seed
            and ident2.get("cv_folds") == 2 and "nn_dropout_override" in ident2
            and ident2.get("nn_dropout_override") == want_dropout
            and o["dbs2"] == o["dbs1"] and n_complete == 4,
            f"rc {s['rc']} record {rec2} sidecar split {side2} dbs {[d.name for d in o['dbs2']]} "
            f"old-study COMPLETE trials {n_complete}")
        return res
    if o["kind"] == "marker":
        n_complete = sum(1 for r in (o["after_old"] or []) if r[1] == "COMPLETE")
        res["R7_marker_prepackage_study_not_reopened"] = (
            s["rc"] == 0 and rec2_core == {"reopened_study": old, "reused": True, "trials_checked": 2} and ident_ok
            and rec2["reopened_study"].endswith("_r22")
            and o["dbs2"] == sorted(o["dbs1"] + [o["old_db"]])
            and n_complete == 4 and o["before_old"] == o["after_old_db"] and len(o["before_old"] or []) == 1
            and (f["meta"] or {}).get("step5_study_marker") == "_r22"
            and (s["meta"] or {}).get("step5_study_marker") == "_r22",
            f"rc {s['rc']} record {rec2} dbs {[d.name for d in o['dbs2']]} marked COMPLETE {n_complete} "
            f"pre-package unchanged {o['before_old'] == o['after_old_db']} marker "
            f"{(s['meta'] or {}).get('step5_study_marker')}")
        return res
    new = [d for d in o["dbs2"] if d not in o["dbs1"]]
    new_rows = trial_rows(new[0]) if len(new) == 1 else []
    ffs = (s["meta"] or {}).get("final_fit_settings") or {}
    ok_new = (s["rc"] == 0 and rec2.get("reused") is False and rec2.get("reopened_study") == old
              and isinstance(rec2.get("new_study"), str) and rec2["new_study"].startswith(f"{old}_")
              and rec2["new_study"].endswith("Z") and len(new) == 1 and new[0].stem == rec2["new_study"]
              and sum(1 for r in new_rows if r[1] == "COMPLETE") == 2
              and o["before"] == o["after_old"]
              and "WARNING" in s["log"] and old in s["log"] and rec2["new_study"] in s["log"]
              and ffs.get("match") is True)
    detail = (f"rc {s['rc']} record {rec2} new dbs {[d.name for d in new]} old study unchanged "
              f"{o['before'] == o['after_old']} final_fit match {ffs.get('match')} log tail {s['log'][-300:]!r}")
    if o["kind"] == "missing":
        res["R3_incompatible_run_completes_on_fresh_study"] = (
            ok_new and "colsample_bytree" in rec2.get("reason", "") and rec2["reason"].startswith("1 of 3"), detail)
    elif o["kind"] == "seed_change":
        # [s129a Q2(a)] same directory, same data, split seed 42 -> 1125: both stored trials were fitted on the
        # other split; search space unchanged
        res["R10_seed_change_fresh_study"] = (
            ok_new and rec2.get("unreplayable_trials") == [] and len(rec2.get("identity_mismatched_trials") or []) == 2
            and rec2.get("reason", "").startswith("2 of 2 stored trials were fitted on a different split")
            and "split_seed 42 -> 1125" in rec2.get("reason", "") and ident_ok and side2.get("seed") == 1125
            and ((f["meta"] or {}).get("step5_split") or {}).get("seed") == 42, detail)
    elif o["kind"] in ("folds_change", "dropout_change"):
        # [s136a R2 Q2] same split and input, only the CV fold count / the NN dropout override changed: both
        # stored trials were scored under the old setting; search space unchanged
        name, field, want = {"folds_change": ("R15_folds_change_fresh_study", "cv_folds", "cv_folds 2 -> 3"),
                             "dropout_change": ("R16_dropout_change_fresh_study", "nn_dropout_override",
                                                "nn_dropout_override 0.3 -> 0.4")}[o["kind"]]
        mism = rec2.get("identity_mismatched_trials") or []
        res[name] = (
            ok_new and rec2.get("unreplayable_trials") == [] and len(mism) == 2
            and all(want in m and "split_seed" not in m and "train_val_sha256" not in m for m in mism)
            and rec2.get("reason", "").startswith("2 of 2 stored trials were fitted on a different split")
            and want in rec2.get("reason", "") and ident_ok and side2.get("seed") == 42
            and ident2.get(field) == (3 if field == "cv_folds" else 0.4), detail)
    else:
        res["R4_out_of_range_not_reused"] = (ok_new and "out of the range" in rec2.get("reason", ""), detail)
    return res


def checks_repro(o):
    rec = (o["obs"] or {}).get("record") or {}
    ok = (o["rc"] == 0 and o["obs"] is not None and rec.get("reused") is False
          and rec.get("reopened_study") == REPRO_NAME[o["kind"]]
          and isinstance(rec.get("new_study"), str) and rec["new_study"].startswith(REPRO_NAME[o["kind"]] + "_")
          and rec["new_study"].endswith("Z")
          and EXPECTED_MSG[o["kind"]] in rec.get("reason", "")
          and o["obs"].get("old_unchanged") is True
          and o["obs"].get("new_study_exists") is True
          and o["obs"].get("n_complete") == 1)
    return {CHECK_NAME[o["kind"]]: (ok, f"rc {o['rc']} record {rec} obs {o['obs']} stderr {o['stderr'][-400:]!r}")}


def checks_repro_q2(o):
    """[s127a] The Q2(a)/Q2(b) repro kinds: refusal with no halt, old study byte-identical; 'twice' additionally
    requires two DISTINCT fresh studies, both created and both run to completion."""
    obs = o["obs"]
    rec = (obs or {}).get("record") or {}
    rec1 = (obs or {}).get("rec1") or {}
    base = (o["rc"] == 0 and obs is not None and rec.get("reused") is False
            and rec.get("reopened_study") == REPRO_NAME[o["kind"]]
            and isinstance(rec.get("new_study"), str)
            and rec["new_study"].startswith(REPRO_NAME[o["kind"]] + "_")
            and rec["new_study"].endswith("Z")
            and EXPECTED_MSG[o["kind"]] in rec.get("reason", "")
            and obs.get("old_unchanged") is True and obs.get("new_study_exists") is True
            and obs.get("n_complete") == 1)
    if o["kind"] in ("dist_fail", "journal", "lookup_fail", "queued"):
        ok = base
    else:  # twice
        ok = (base and rec1.get("reused") is False and isinstance(rec1.get("new_study"), str)
              and rec1["new_study"] != rec["new_study"] and obs.get("new1_exists") is True)
    return {CHECK_NAME[o["kind"]]: (ok, f"rc {o['rc']} record {rec} rec1 {rec1} obs {obs} "
                                          f"stderr {o['stderr'][-400:]!r}")}


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("s115reuse")
    s5, lot = T.make_fixture(out)
    jobs = {f"base_{k}": ((), k) for k in CLI_KINDS + REPRO_KINDS}
    jobs.update({m: ((spec[0],), spec[1]) for m, spec in MUTANTS.items()})
    # [s129a] rerun support: S115_REUSE_ONLY=job1,job2 runs only those jobs (select the matching tests with -k)
    only = [j for j in os.environ.get("S115_REUSE_ONLY", "").split(",") if j]
    if only:
        jobs = {k: v for k, v in jobs.items() if k in only}

    def go(item):
        name, (muts, kind) = item
        tree = T.build_tree(out / name, muts)
        o = scenario(tree, s5, lot, kind) if kind in CLI_KINDS else repro_scenario(tree, kind)
        o["marks"] = T.marks(tree)
        return name, o

    # LightGBM takes every core per run (wf-selftest-lane-sizing memory) and ignores OMP_NUM_THREADS: measured
    # on VM101 a Step 5 CLI run takes 5s alone, 21s two-up and 128s three-up, so two is the throughput optimum.
    workers = 2
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(go, jobs.items()))


@pytest.mark.parametrize("kind", list(CLI_KINDS) + list(REPRO_KINDS))
def test_base(results, kind):
    o = results[f"base_{kind}"]
    res = checks(o) if kind in CLI_KINDS else (
        checks_repro_q2(o) if kind in Q2_REPRO else checks_repro(o))
    for k, (ok, d) in res.items():
        print(f"[{'PASS' if ok else 'FAIL'}] base_{kind} {k}: {d}")
    assert o["marks"] == 0
    assert all(ok for ok, _ in res.values()), {k: d for k, (ok, d) in res.items() if not ok}


@pytest.mark.parametrize("mutant", list(MUTANTS))
def test_mutant_killed_strict(results, mutant):
    o = results[mutant]
    credited = MUTANTS[mutant][2]
    res = checks(o) if MUTANTS[mutant][1] in CLI_KINDS else (
        checks_repro_q2(o) if MUTANTS[mutant][1] in Q2_REPRO else checks_repro(o))
    failed = [k for k, (ok, _) in res.items() if not ok]
    print(f"[MUTANT] {mutant}: marks {o['marks']} failed {failed} credited {credited}: {res[credited][1]}")
    assert o["marks"] > 0, "mutated line never ran"
    assert credited in failed, f"credited check {credited} did not fire; failed={failed}"
