#!/usr/bin/env python3
"""tests/test_selfplay_nn.py - item 3, lane 1: the neural net in selfplay (CPU-only gates and mutants).

Written 2026-11-27 (Team Alpha test agent) against main 33f21ea and the lead decisions D1-D7 that follow Beta's
X-SELFPLAY-NN R1 review. The suite runs against BOTH 33f21ea (build absent) and the build: a gate whose target
name does not exist yet SKIPS with the reason, and the summary counts the skips. The absent-is-today gates that
need no new code run and must pass on 33f21ea.

NO GPU. Every gate runs in a fresh interpreter with CUDA_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES and
ROCR_VISIBLE_DEVICES empty. G-DEVICE-NN changes the inherited mask only for spawns whose program is a FAKE (a
shell script that records its environment) or that are intercepted before exec, so no card is ever opened.
Fixtures are synthetic (seeded numpy). They test plumbing and scale handling, not signal; nothing here is
evidence about hit rate.

Reference code is PINNED: the 33f21ea blobs below (not `git show HEAD:`), extracted once per run with
`git archive` into <run>/pinned_root and verified by git blob sha before use.

Gates (assertion ids in brackets; a gate stops at its first failed id)
  G-DEFAULT        [DEF-TRAINER] [DEF-CONFIG] [DEF-NJOBS] [DEF-RUN] [DEF-ORIGIN] [DEF-NO-CHILD] [DEF-CLI-SAME]
                   defaults are three trees on the processor; the tracked config is unchanged; n_jobs 22 is NOT capped
                   under an effective CPU quota of 3; the orchestrator CLI on the tracked config, with a scratch active
                   policy and candidate + telemetry on, equals the pinned 33f21ea CLI (candidate, telemetry,
                   policy_history), spawns no fold child, creates no work folder; module origins proven
  G-TREE-IDENTITY  [TREE-REF-PIN] [TREE-IDENT]  reference source = the pinned 33f21ea blob (sha checked); tree
                   TrainingResult.to_dict() minus training_time_ms identical
  G-XY-DEFAULT     [XY-DEFAULT]  input_profile absent (and 'selfplay' when the field exists): X, y, names, dtypes equal
                   the pinned _survivors_to_xy on nested, flat, missing-feature and target-fallback fixtures
  G-XY-STEP5       [XYS-NAMES] [XYS-VALUES] [XYS-DTYPE] [XYS-TARGET] [XYS-MEMORY] [XYS-REFUSE]  input_profile='step5'
                   equals Step 5's own loader (four exclusions, ordered schema, nested-first target, zero-fill,
                   float32 X and y), from the in-memory rows (a decoy survivors file is never read)
  G-TST-DEFAULT    [TST-DIRECT] [TST-RESULT-KEYS] [TST-KEYS] [TST-CKPT] [TST-OMITTED] [TST-CLI] [TST-CLI-JSON]
                   [TST-CLI-CKPT] [TST-W3] [TST-CH14]  scale guard omitted: train_neural_net (direct) and the no-flag
                   train_single_trial.py CLI equal the pinned 33f21ea file (result dict, key sets, checkpoint
                   tensors and metadata, seeds and threads controlled); new record fields absent; the W3 + Chapter 14
                   CLI path (staged = public bytes, report names the staged sha) equal to pinned
  G-STEP6-SAME     [S6-GOOD] [S6-NEWCKPT] [S6-REFUSED]  Step 6's entry point (tests/ll6_step6_runner.py): a checkpoint
                   from the pinned trainer and one from the current trainer (guard omitted) give the same pool and
                   scores, also under the pinned prediction_generator; a value_constant checkpoint loads with no
                   refusal and 0 clamps; a stored scale below 1e-12 is still refused (exit 4) by both
  G-NO-SIDE-WRITES [NSW-RUN] [NSW-OUTSIDE] [NSW-SCRATCH] [NSW-CODE-ROOT] [NSW-NO-DIAG] [NSW-NO-W3] [NSW-SIBLING-NEG]
                   a real NN child (CPU) through the orchestrator CLI, scratch TMPDIR/XDG_CACHE_HOME/TORCH_HOME/
                   MPLCONFIGDIR, every python process audited (sys.addaudithook via a run-local sitecustomize): no write
                   outside the exact run subtree except the declared outputs; no diagnostics report or W3 staging even
                   inside it; a write to a sibling run folder is detected (negative control)
  G-NN-NORM        [NORM-SCALE]  S121 scale of NN predictions (verification switched off by rebinding _verify_nn_fold)
  G-NN-VERIFY      [VFY-SUCCESS] [VFY-YSTATS] [VFY-FIELDS] [VFY-PARAMS] [VFY-HASHES] [VFY-WRAPPER] [VFY-PERROW]
                   production path passes; y stats of the training fold; recorded effective params (seed,
                   dropout_override, batch_mode auto, normalize/leaky, scale_guard value_constant, near-constant off);
                   train AND validation input hashes; loaded wrapper y_mean/y_std; per-row parity with the trainer's
                   forward pass rebuilt from the checkpoint
  G-NN-VERIFY-NEG  [VNEG-REACH] [VNEG-COLSWAP] [VNEG-ROWPERM] [VNEG-SCALER] [VNEG-YSTAT] [VNEG-CLAMP] [VNEG-EXCLUDE]
                   [VNEG-INCOMPLETE]  tampers applied inside the fold child (rebinding production globals at import):
                   same-width column swap, row permutation, finite same-width scaler change (through
                   models.inference_bundle.load_nn_scaler), checkpoint-only target statistic, clamp count 1: each
                   fails NN-VERIFY; the NN is excluded, trees finish, the cause is recorded and the episode's
                   trees-plus-NN comparison is marked incomplete
  G-NN-R2-EDGE     [R2-CONST] [R2-TINY]  constant target and folds of 1-2 rows: finite metrics or a clean recorded
                   exclusion; never a NaN fitness, never an exception out of train_best
  G-ORIG-SCALE     [ORIG-MAGNITUDE] [ORIG-RECOMPUTE]
  G-ZERO-SCALE     [ZERO-SUCCESS] [ZERO-YGUARD]
  G-ISOLATION      [ISO-RC] [ISO-NO-TORCH] [ISO-NO-CUDA] [ISO-WORKER]  through the orchestrator CLI: the parent never
                   imports torch and maps no CUDA library; each NN fold ran in another pid
  G-SELECTABLE     [SEL-RF] [SEL-RC] [SEL-MODELS] [SEL-NN-RECORD] [SEL-COMPARABLE] [SEL-SAME-XY] [SEL-PROFILE-RECORD]
  G-SCALE-CONST    [CONST-FIXTURE] [CONST-SCALE] [CONST-ZERO] [CONST-TINY] [CONST-NEAR] [CONST-STEP6]
  G-SCALE-IDENT    [IDENT-TRAIN] [IDENT-RECORD]  explicit scale_guard='value_constant'
  G-SCALE-VERIFY   [SVERIFY-SUCCESS] [SVERIFY-FIELDS]
  G-SCALE-LEGACY   [LEGACY-IDENT] [TST-TREE-SRC] [LEGACY-REACH] [LEGACY-CLI]  option A: explicit legacy == pinned;
                   CLI: no flag -> no scale_guard key; explicit flags recorded
  G-DEVICE-NN      [DEVN-HELPER] [DEVN-NO-OVERWRITE] [DEVN-CARD-FIRST] [DEVN-TREES-CPU] [DEVN-CPU-FALLBACK]
                   [DEVN-CARD-FAIL] [DEVN-CPU-REFUSE]  the actual spawn with CUDA_VISIBLE_DEVICES unset, '', '1' and a
                   UUID: the inherited mask reaches the child unchanged; neural_net asks for the card first; no card
                   visible -> processor, threads = n_jobs, recorded; a selected card that fails is reported, not
                   silently replaced; a processor request with a (fake) visible card is refused
  G-SIG            [SIG-NAMES] [SIG-CALL]  the worker's names exist in train_neural_net; the worker's actual call
                   (spied in the child) binds, uses named controls, enable_diagnostics=False, value_constant, batch
                   auto, and passes no diagnostics_options and no binding
  G-PATHS          [PATHS-RC] [PATHS-ROOT] [PATHS-RUNID-UNIQUE] [PATHS-ABS] [PATHS-EXISTS]  two invocations, same
                   --run-id, non-default relative root resolved against --project-root (cwd elsewhere); fold spec
                   paths absolute; a fold folder that already exists is never reused or overwritten

Fix pass 2026-11-27 (lead rulings F1-F7 after the attack report; names as the lead gave them). A gate whose
new name is absent SKIPS; G-MASK-PARSE and G-SAFE-ID test changed behaviour of existing names and FAIL on the
build without the fix.
  G-NN-VERIFY-SCALER [VSC-SUCCESS] [VSC-CATCH] [VSC-REPORTED]  F2: the worker reports the stored scaler_mean /
                   scaler_scale and they equal fit_feature_scaler(training fold); a wrong fit-time scaler (train+val,
                   shifted, identity) fails NN-VERIFY with cause scaler_mismatch or input_hash_mismatch
  G-NN-ARM-RECORD  [ARM-RC] [ARM-RECORD] [ARM-CAND] [ARM-TELEMETRY] [ARM-READER]  F1: NN named and failing, no
                   --episode-record: <run folder>/episode_record.json; candidate and a telemetry entry carry nn_arm
                   (status 'incomplete', cause, device_fallback bool), run_storage_id, episode_record_path; the
                   Chapter 13 reader loads the candidate. Trees-only default: G-DEFAULT [DEF-NO-RECORD] [DEF-KEYS]
  G-MASK-PARSE     [MASK-PARSE]  F3: the caller's mask cut at the first entry that is not a card id
  G-SAFE-ID        [SAFE-ID]  F4: run_storage_id / episode_tag '../x', 'a/b', '..', '', '.', 'x/../y' -> ValueError
  G-NAMED-CARD     [NAMED-REACH] [NAMED-FAIL] [FALLBACK-EPISODE] [FALLBACK-FOLD]  F5 (tamper 'nocuda': no card
                   opened): mask '1' -> named_card_unavailable; unset -> processor, nn_arm device_fallback True
  G-CUDA-CACHE     [CACHE-SPAWN] [CACHE-IN-FOLD]  F6: child CUDA_CACHE_PATH (+ TMPDIR, XDG_CACHE_HOME,
                   MPLCONFIGDIR) inside its fold folder
  G-FOLD-CLEANUP   [F7-FAILED-KEEP] [F7-FAILED-CLEAN] [F7-KEEP-FLAG] [F7-NO-EMPTY-FOLDS]  F7

Second fix pass 2026-11-27 (lead rulings G1-G4 after Beta X-SELFPLAY-NN R2 Q1 and Q4; names as the lead gave
them). These gates FAIL on the first fix-pass code (no G1-G3 there); that is expected.
  G-NO-WINNER      [NOWIN-RECORD] [NOWIN-EPISODE] [NOWIN-TELEMETRY] [NOWIN-NO-CAND]  G1: neural_net alone, four
                   survivors over three folds (fold_too_small before any child): <run folder>/episode_record.json;
                   its 'episodes' list holds one entry with status 'no_winner' and nn_arm (status 'incomplete',
                   cause_code 'fold_too_small', cause, device_fallback bool); a telemetry entry carries nn_arm,
                   run_storage_id, episode_record_path; no candidate file
  G-NO-WINNER-ALL  [NOWALL-RECORD] [NOWALL-EPISODE] [NOWALL-TELEMETRY] [NOWALL-NO-CAND]  G1, every named family
                   failing: lightgbm,neural_net, lightgbm fit raising (tamper 'treefail'), the NN fold too small
  G-INPUT-FAIL     [INFAIL-RECORD] [INFAIL-EPISODE] [INFAIL-TELEMETRY] [INFAIL-NO-CAND] [INFAIL-PIN-EMITS]
                   [INFAIL-DEFAULT-NO-CAND]  G2: an empty survivors file with neural_net named: nn_arm 'incomplete',
                   cause_code 'input_failure' (never 'not_requested'), message in cause; record written; no
                   candidate. Trees-only default on the tracked config (min_fitness_threshold read live): the
                   pinned 33f21ea emits a candidate from the 'error' result (recorded), the code under test does not
  G-TRAINER-UNAVAIL [TRUN-RECORD] [TRUN-EPISODE] [TRUN-CAND] [TRUN-PIN-EMITS-MOCK] [TRUN-DEFAULT-NO-CAND]  G2: inner_episode_trainer import blocked (tamper
                   'notrainer'), neural_net named in the config file: nn_arm 'incomplete', cause_code
                   'trainer_unavailable'; record written; no candidate [TRUN-CAND]. [TRUN-PIN-EMITS-MOCK]
                   [TRUN-DEFAULT-NO-CAND] trees-only default (tracked config, no --model-types), trainer blocked:
                   the pinned 33f21ea writes a candidate with model_type 'mock' (recorded), the code under test
                   takes the mock path and writes none (lead guard, selfplay_orchestrator.py:737-740)
  G-RECORD-PATH    [RECPATH-ESCAPE] [RECPATH-NO-WRITE] [RECPATH-NESTED] [RECPATH-ABS]  G3: relative --episode-record
                   '../episode_record.json' and 'sub/../../x.json' -> ValueError naming the path, before any write,
                   nothing written outside the run folder; 'sub/rec.json' written under the run folder; an absolute
                   path still works

Third fix pass 2026-11-28 (lead rulings H1, H2 after attack2 B-1, A3, A4). These FAIL on landing set v2 as copied.
  G-CONFIG-FAIL    [CFGFAIL-RECORD] [CFGFAIL-EPISODE] [CFGFAIL-TELEMETRY] [CFGFAIL-NO-CAND] [CFGFAIL-DEFAULT-SAME]
                   H1: config file model_types lightgbm,neural_net with top_features_n 0: episodes entry status
                   'no_winner', nn_arm 'incomplete', cause_code 'config_failure', message in cause; record and
                   telemetry; no candidate. Trees-only default (tracked config; a bad top_features_n opts in, so the
                   build failure comes from tamper 'cfgbuildfail'): as landing set v2, the episode fails in run(), no
                   record, no candidate, exit 1
  G-CONFIG-NAMES   [CFGNAMES-EXIT] [CFGNAMES-ERROR] [CFGNAMES-BEFORE] [CFGNAMES-NO-RECORD] [CFGNAMES-NO-CAND]
                   [CFGNAMES-TRACKED]  H2: config file model_types [random_forest, neural_net], [lightgbm,
                   'neural_net '] (no strip) and trees-only [lightgbm, random_forest]: exit 1, an error line naming
                   the bad name, no episode started, no record or telemetry, no candidate; every tracked configs/*.json
                   model_types list passes the --model-types rule and configs/selfplay_config.json runs one episode
  G-EPISODE-RAISE  [EPRAISE-RECORD] [EPRAISE-EPISODE] [EPRAISE-TELEMETRY] [EPRAISE-NO-CAND] [EPRAISE-DEFAULT-SAME]
                   [EPRAISE-ONCE]  H4: lightgbm,neural_net named, tamper 'episoderaise' (train_best raises
                   RuntimeError): one episode 'no_winner', nn_arm 'incomplete', cause_code 'episode_exception', cause
                   names the exception; record in the run folder; telemetry linked; no candidate. Trees-only default,
                   same tamper: as landing set v2 ('Episode 1 failed', no record, no candidate). Tamper 'emitraise'
                   (candidate telemetry raises after the append): the episode appears once, not relabelled

Lead edit H5 2026-11-28 (attack3 B3-1, B3-3, B3-4).
  G-TELEMETRY-DOWN [TELEDOWN-TAMPER] [TELEDOWN-RECORD] [TELEDOWN-EPISODE] [TELEDOWN-NO-CAND]  B3-1:
                   lightgbm,neural_net named, two episodes, tamper 'teledown' (telemetry episode and emission writes
                   raise; train_best raises in episode 1; episode 2 ends the process, exit 3): the record on disk
                   after episode 1 holds it as 'no_winner', nn_arm 'incomplete'/'episode_exception', run_finished
                   false; no candidate
  G-INTERRUPT      [INTERRUPT-EXIT] [INTERRUPT-EPISODES] [INTERRUPT-UNFINISHED] [INTERRUPT-CAND]  B3-3: NN named,
                   two episodes, tamper 'interrupt2' (KeyboardInterrupt from train_best in episode 2): exit non-zero;
                   the record holds episode 1 and episode 2 ('no_winner', 'episode_exception'), run_finished false;
                   a candidate only from episode 1, and only if the record marks it is_candidate
  G-EMIT-FLAG      [EMITFLAG-FIRED] [EMITFLAG-RECORD] [EMITFLAG-FLAG]  B3-4: NN named, tamper 'emitraise' (the
                   policy-emission telemetry call raises after the candidate file is written): the record marks
                   that episode is_candidate true

Suite edit H6 2026-11-28 (Beta X-SELFPLAY-NN R3 Q2: a real Ctrl-C at the three publication boundaries). Each
tamper sends SIGINT to the orchestrator process (os.kill(os.getpid(), SIGINT)); KeyboardInterrupt is raised at
that call site. NN named (lightgbm,neural_net), 60 survivors, NOWIN_CFG. Expected to FAIL on landing set v5.
  G-SIGINT-RECORD  [SIGREC-FIRED] [SIGREC-EPISODES] [SIGREC-UNFINISHED]  Q2.1: two episodes, tamper 'sigrecord'
                   (audit hook: SIGINT immediately before the first os.replace onto episode_record.json whose tmp
                   holds two episodes): exit non-zero; the published record holds _ep001 and _ep002; the
                   candidate file on disk is episode 1's and the record marks episode 1 is_candidate true;
                   run_finished false
  G-SIGINT-SNAPSHOT [SIGSNAP-FIRED] [SIGSNAP-ONE-EVENT] [SIGSNAP-STATUS] [SIGSNAP-UNFINISHED]  Q2.2: one
                   episode, tamper 'sigsnap' (SIGINT in the first LearningTelemetry._update_snapshot after an
                   inner_episode log entry): exactly one inner_episode event per policy id; the record entry for
                   that policy id has the event's (status, nn_arm status, cause_code); run_finished false
  G-SIGINT-EMIT    [SIGEMIT-FIRED] [SIGEMIT-CAND] [SIGEMIT-FLAG] [SIGEMIT-SYNC] [SIGEMIT-UNFINISHED]  Q2.3: one episode, tamper
                   'sigemit' (SIGINT on entry to record_policy_emission, after the candidate file is written):
                   candidate on disk; the published record marks that episode is_candidate true; run_finished
                   false. Second run [SIGEMIT-SYNC], tamper 'sigflag' (SIGINT right after the candidate
                   os.replace, before the in-memory is_candidate line; only the H6 recovery can set the flag
                   there): the record marks the episode is_candidate true, exactly one policy_emission event for
                   the candidate policy id, run_finished false
Suite edit H6 gates 2026-11-28 (code H6 landed in the same set): M-H5-NO-BASEEXC re-anchored on the H6 call
_publish_on_interrupt(results, episode_num, e); one mutant per SIGINT gate: M-H6-NO-INTERRUPT-RECORD
(G-SIGINT-RECORD SIGREC-EPISODES), M-H6-NO-EVENT-GUARD (G-SIGINT-SNAPSHOT SIGSNAP-ONE-EVENT), M-H6-NO-FLAG-SYNC
(G-SIGINT-EMIT SIGEMIT-SYNC; at the sigemit point H5 has already set the flag, so the sync is only observable
at the sigflag point)
Suite edit H7 2026-11-28 (attack 4 B1, B2, B3). Real SIGINT tampers as in H6, NN named (lightgbm,neural_net), 60
survivors, NOWIN_CFG. Each tamper is bound to LearningTelemetry._append_to_log (and B2 also to the end-of-run
record replace); its '-bound' and fire markers must both appear [*-FIRED]. The signal may land at the call site or
be deferred past it (the stderr says which), but the run must end in KeyboardInterrupt, non-zero. A gate with two
runs runs both and prints GATE_PART_FAIL for each failing run; the first failure is the gate's. Expected to FAIL
on landing set v6.
  G-SIGINT-LOGWRITE [SIGLOG-FIRED] [SIGLOG-ONE-EVENT] [SIGLOG-AGREE] [SIGLOG-EMIT] [SIGLOG-UNFINISHED]  B1: one
                   episode, tamper 'sigloginner' (audit hook: SIGINT inside open() of the health log while the
                   inner_episode event is written): every parsed log line is whole; exactly one inner_episode event
                   for the interrupted policy id, and the record entry has its (status, nn_arm status, cause_code);
                   run_finished false. Second run, tamper 'siglogemit' (the same inside the policy_emission write):
                   the record marks the candidate's episode is_candidate true with exactly one policy_emission event
  G-SIGINT-STALE   [STALE-FIRED] [STALE-ONCE] [STALE-UNFINISHED]  B2: two episodes, tamper 'sigstale' (episode 2's
                   trained inner_episode write raises an ordinary OSError once; then SIGINT immediately before the
                   os.replace of the end-of-run record, tmp run_finished true): episodes 1 and 2 each appear exactly
                   once in the record; run_finished false
  G-SIGINT-COUNTERS [CNT-FIRED] [CNT-TRAINED] [CNT-EMITTED]  B3: one episode, tamper 'sigcntinner' (SIGINT on
                   entry to _append_to_log('inner_episode')), second run 'sigcntemit' (on entry for
                   'policy_emission'): learning_health_latest.json models_trained_total equals the trained
                   (status not no_winner) inner_episode events in the log, policies_emitted_total equals the
                   policy_emission events
Suite edit H7 gates 2026-11-28 (code H7 landed in the same set): one mutant per H7 gate: M-H7-STARTED-TRUSTED
(G-SIGINT-LOGWRITE SIGLOG-ONE-EVENT; has_logged returns True for a 'started' mark without reading the log),
M-H7-STALE-APPEND (G-SIGINT-STALE STALE-ONCE; the episode_id check in _publish_on_interrupt's append removed, and
the except-clause clear of _episode_in_flight removed with it: with the clear in place the stale result never
reaches that append, so the check alone does not run in this gate), M-H7-COUNT-ALWAYS (G-SIGINT-COUNTERS
CNT-TRAINED; _count_once always returns True)
Suite faults fixed in the same pass (attack 6): NSW counts only real creations (a mkdir on an existing folder is
'os.mkdir_exists'); relative --episode-record is read under the run folder (design line 160) or paths are
absolute; the mask rule is the F3 rule (unset = all cards allowed); M-GUARD is a FAIL at SEL-RC; M-NN-CPU-WITH-CARD
aims at the processor refusal and DEVN-CPU-REFUSE matches 'processor requested'; M-DIAG-ON is anchored to the
call line.

Mutants (MUTANTS below). Kinds: 'file' = one text edit in a COPY of the code root (anchor found exactly once,
or the regex matched exactly once); the copy is loaded AS the production module in the gate process and its
children (origin proven by path + sha in the origin log). 'wrap' = the production module attribute is rebound
in the gate process to a wrapper around the real object. 'test' = a test helper rebound (with a file edit).
A mutant is KILLED only if (a) it applied, (b) its MUTANT_HIT marker (JSON: the mutated file's sha) appears in
the gate's output or files, i.e. the mutated path ran, and (c) the gate failed at the credited assertion id,
with the clean gate green. A mutant whose credited gate SKIPPED on the clean tree is SKIPPED.

Run (CPU only, from the tree root):
  CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all [--parallel N]
        [--only G-A,G-B] [--no-mutants]
  python3 -B tests/test_selfplay_nn.py gate <NAME> --root <dir> --out <dir> [--mutant <name>]
Writes only under <tree>/data/selfplay_nn_v2_tests/run_<stamp>/. Code copies (mutant roots, pinned root, hooks)
are removed at the end (untracked .py files would trip the Phase-4 Gate 22).
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PINNED_COMMIT = '33f21ea0d31618b098d045859c3844ce2accca1a'
# git blob shas at 33f21ea (git rev-parse 33f21ea:<path>, read 2026-11-27); verified on every use
PINNED_BLOBS = {
    'inner_episode_trainer.py': '4f733da80fd9beb03b8bcebacabe0067b3637ad0',
    'train_single_trial.py': 'b09c9ff5407302dae7bdd8d940b32f9a986fef6c',
    'selfplay_orchestrator.py': 'd7da601bd313e65a637e05c4914d290452d325f2',
}
TRIO = ['lightgbm', 'xgboost', 'catboost']
NN_EPOCHS = 40
N_JOBS = 2
NO_GPU_ENV = {'CUDA_VISIBLE_DEVICES': '', 'HIP_VISIBLE_DEVICES': '', 'ROCR_VISIBLE_DEVICES': ''}
STEP5_EXCLUDED = ['score', 'confidence', 'holdout_hits', 'holdout_quality']
NEW_RECORD_KEYS = ('scale_guard', 'scaler_record', 'train_input_sha256', 'val_input_sha256')
# [S115 B1] keys the current trainer returns on every call, flag or no flag (R-22: train_single_trial.py
# 'effective_params', what the NN was built with). Set aside from the current side before the pinned comparison.
ALWAYS_NEW_RESULT_KEYS = ('effective_params',)


def _minus_always_new(r):
    return {k: v for k, v in r.items() if k not in ALWAYS_NEW_RESULT_KEYS} if isinstance(r, dict) else r
NEW_CKPT_KEYS = ('scale_guard', 'scaler_record')
TINYSTD_CONSTANTS = [2368592.75, 2368592.7, 0.1, 0.7310585786300049, 3.3333333333333335, 0.017]
TINYSTD_CONST_COLS = list(range(4, 4 + len(TINYSTD_CONSTANTS)))
TINYSTD_NEAR_COL = 10
TINYSTD_TINY_COL = 11
FAKE_UUID = 'GPU-11223344-5566-7788-99aa-bbccddeeff00'
W3_RID = 'w3-selfplay-nn-test'
W3_STARTED = '2026-11-27T00:00:00+00:00'
# record field names the build may use (D3 names the facts, not the identifiers)
DEV_REQ_KEYS = ('device_requested', 'requested_device')
DEV_ACT_KEYS = ('device_used', 'actual_device', 'device_actual')
DEV_REASON_KEYS = ('device_fallback_reason', 'fallback_reason', 'gpu_fallback_error', 'device_reason')
DEV_THREAD_KEYS = ('torch_threads', 'threads')
CLAMP_KEYS = ('step6_clamp_fired', 'n_clamped', 'clamp_count', 'load_nn_scaler_n_clamped')
WORK_FIELDS = ('fold_work_dir', 'subprocess_work_dir', 'fold_work_root', 'work_dir')


class GateFail(Exception):
    def __init__(self, gid, msg):
        super().__init__(f"[{gid}] {msg}")
        self.gid = gid


class GateSkip(Exception):
    pass


def check(cond, gid, msg):
    if not cond:
        raise GateFail(gid, msg)


def need(cond, what):
    if not cond:
        raise GateSkip(f"target missing: {what}")


def first_key(d, keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d:
            return d[k]
    return default


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    return sha256_bytes(Path(p).read_bytes())


def git_blob_sha(b):
    return hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()


def hit_code(name):
    return f"__import__('sys').stderr.write('MUTANT_HIT {name}\\n')"


def mark(name):
    sys.stderr.write(f"MUTANT_HIT {name}\n")
    sys.stderr.flush()


# ---------------------------------------------------------------------------
# run-local sitecustomize: audit hook, origin log, seeds, threads, tampers (child processes inherit PYTHONPATH)
# ---------------------------------------------------------------------------

HOOKS_SRC = r'''
# written by tests/test_selfplay_nn.py for one self-test run; removed at the end of the run
import os, sys
def _tfm_t_setup():
    import atexit, json, hashlib, functools
    env = os.environ
    audit, origin, tamper = env.get('TFM_T_AUDIT'), env.get('TFM_T_ORIGIN'), env.get('TFM_T_TAMPER', '')
    seed, threads = env.get('TFM_T_SEED'), env.get('TFM_T_THREADS')
    roots = [os.path.abspath(r) for r in env.get('TFM_T_ROOTS', '').split(os.pathsep) if r]
    st = {'busy': False}
    WF = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
    if audit:
        fd = os.open(audit, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        def log(kind, what):
            st['busy'] = True
            try:
                if isinstance(what, (str, bytes, os.PathLike)):
                    what = os.fsdecode(what)
                    if kind != 'spawn':
                        if not os.path.isabs(what):
                            what = os.path.join(os.getcwd(), what)
                        what = os.path.normpath(what)
                else:
                    what = repr(what)[:3000]
                os.write(fd, (json.dumps([os.getpid(), kind, what]) + '\n').encode())
            except Exception:
                pass
            finally:
                st['busy'] = False
        def hook(event, args):
            if st['busy']:
                return
            try:
                if event == 'open':
                    a = list(args) + [None, None, None]
                    path, mode, flags = a[0], a[1], a[2]
                    if path is None or isinstance(path, int):
                        return
                    if (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (isinstance(flags, int) and flags & WF):
                        log('write', path)
                elif event in ('os.rename', 'os.replace', 'os.symlink', 'os.link', 'shutil.copyfile', 'shutil.move'):
                    log(event, args[1])
                elif event == 'os.mkdir':
                    # the hook runs BEFORE the call: a mkdir on a folder that already exists creates
                    # nothing (mkdir(exist_ok=True) on an existing folder), so it is logged apart
                    a = list(args) + [None, None, None]
                    if not isinstance(a[0], int):
                        # CPython audits os.mkdir as (path, mode, dir_fd) with dir_fd -1 when none is given
                        exists = a[2] in (None, -1) and os.path.isdir(a[0])
                        log('os.mkdir_exists' if exists else 'os.mkdir', a[0])
                elif event in ('os.remove', 'os.rmdir', 'shutil.rmtree', 'os.truncate'):
                    if not isinstance(args[0], int):
                        log(event, args[0])
                elif event == 'subprocess.Popen':
                    a1 = args[1]
                    log('spawn', os.fsdecode(a1) if isinstance(a1, (str, bytes)) else ' '.join(map(str, a1)))
                elif event in ('os.posix_spawn', 'os.exec', 'os.system'):
                    log('spawn', repr(args)[:2000])
            except Exception:
                pass
        sys.addaudithook(hook)
    if origin:
        def dump():
            st['busy'] = True
            try:
                mods = {}
                for name, m in list(sys.modules.items()):
                    f = getattr(m, '__file__', None)
                    if not f:
                        continue
                    f = os.path.abspath(f)
                    if not any(f.startswith(r + os.sep) for r in roots):
                        continue
                    try:
                        with open(f, 'rb') as fh:
                            mods[name] = [f, hashlib.sha256(fh.read()).hexdigest()]
                    except Exception:
                        pass
                try:
                    with open('/proc/self/maps') as fh:
                        maps = fh.read()
                except Exception:
                    maps = ''
                cuda = sorted({l.split()[-1] for l in maps.splitlines()
                               if ('libcuda' in l or 'libnvidia' in l or 'libcudart' in l) and '/' in l})
                rec = {'pid': os.getpid(), 'ppid': os.getppid(), 'argv': [str(x) for x in sys.argv[:6]],
                       'torch_loaded': 'torch' in sys.modules, 'cuda_libs': cuda, 'origins': mods}
                fd2 = os.open(origin, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
                os.write(fd2, (json.dumps(rec) + '\n').encode())
                os.close(fd2)
            except Exception:
                pass
        atexit.register(dump)
    patches = {}
    def hit(m):
        try:
            sys.stderr.write('TAMPER_HIT %s\n' % m)
            sys.stderr.flush()
        except Exception:
            pass
    if seed or threads:
        def p_torch(mod):
            if seed:
                mod.manual_seed(int(seed))
            if threads:
                mod.set_num_threads(int(threads))
        patches.setdefault('torch', []).append(p_torch)
        if seed:
            import random
            random.seed(int(seed))
            patches.setdefault('numpy', []).append(lambda mod: mod.random.seed(int(seed)))
    if tamper == 'fakecuda':
        def p_fake(mod):
            hit('fakecuda')
            mod.cuda.is_available = lambda: True
            mod.cuda.device_count = lambda: 1
        patches.setdefault('torch', []).append(p_fake)
    if tamper == 'nocuda':
        # no card in the child even when its mask names one: torch reports no CUDA device and any CUDA
        # start-up raises, so no card is ever opened (F5 gates run with a mask that names a card)
        def p_nocuda(mod):
            hit('nocuda')
            def _blocked(*a, **k):
                raise RuntimeError('CUDA start-up blocked by the test (tamper nocuda)')
            mod.cuda.is_available = lambda: False
            mod.cuda.device_count = lambda: 0
            mod.cuda._lazy_init = _blocked
            mod.cuda.init = _blocked
        patches.setdefault('torch', []).append(p_nocuda)
    if tamper in ('colswap', 'rowperm', 'ystat'):
        def p_wrap(mod):
            C = mod.NeuralNetWrapper
            if tamper in ('colswap', 'rowperm'):
                orig = C.predict
                @functools.wraps(orig)
                def predict(self, X, *a, **k):
                    import numpy as np
                    if tamper == 'colswap':
                        X = np.array(X, copy=True)
                        X[:, [0, 1]] = X[:, [1, 0]]
                        hit('colswap')
                        return orig(self, X, *a, **k)
                    hit('rowperm')
                    return np.asarray(orig(self, X, *a, **k))[::-1].copy()
                C.predict = predict
            else:
                orig = C.load.__func__
                @functools.wraps(orig)
                def load(cls, *a, **k):
                    w = orig(cls, *a, **k)
                    if getattr(w, '_y_mean', None) is not None:
                        w._y_mean = float(w._y_mean) + 0.25 * float(w._y_std or 1.0)
                        hit('ystat')
                    return w
                C.load = classmethod(load)
        patches.setdefault('models.wrappers.neural_net_wrapper', []).append(p_wrap)
    if tamper in ('scaler', 'clamp1'):
        def p_scaler(mod):
            orig = mod.load_nn_scaler
            @functools.wraps(orig)
            def load_nn_scaler(*a, **k):
                out = orig(*a, **k)
                if isinstance(out, dict) and out.get('scaler_scale') is not None:
                    hit(tamper)
                    if tamper == 'scaler':
                        import numpy as np
                        s = np.array(out['scaler_scale'], copy=True)
                        s[0] = s[0] * np.float32(1.001)
                        out['scaler_scale'] = s
                    else:
                        out['n_clamped'] = 1
                return out
            mod.load_nn_scaler = load_nn_scaler
        patches.setdefault('models.inference_bundle', []).append(p_scaler)
    if tamper == 'sigspy':
        def p_sig(mod):
            import inspect
            orig = mod.train_neural_net
            sig = inspect.signature(orig)
            @functools.wraps(orig)
            def train_neural_net(*a, **k):
                bound_ok = True
                try:
                    sig.bind(*a, **k)
                except TypeError:
                    bound_ok = False
                kw = {kk: (vv if isinstance(vv, (bool, int, float, str, type(None))) else type(vv).__name__)
                      for kk, vv in k.items()}
                hit('sigspy')
                sys.stderr.write('SIGSPY ' + json.dumps({'n_positional': len(a), 'kwargs': kw, 'binds': bound_ok}) + '\n')
                sys.stderr.flush()
                return orig(*a, **k)
            mod.train_neural_net = train_neural_net
        patches.setdefault('train_single_trial', []).append(p_sig)
    if tamper == 'treefail':
        # G1 all-families-failed: every lightgbm fit raises in this process (trees train in the parent)
        def p_tree(mod):
            def fit(self, *a, **k):
                hit('treefail')
                raise RuntimeError('lightgbm fit blocked by the test (tamper treefail)')
            mod.LGBMRegressor.fit = fit
        patches.setdefault('lightgbm', []).append(p_tree)
    if tamper == 'notrainer':
        # G2 trainer_unavailable: importing inner_episode_trainer raises ImportError in this process
        import importlib.abc as _iabc
        class _NoTrainer(_iabc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name == 'inner_episode_trainer':
                    hit('notrainer')
                    raise ImportError('inner_episode_trainer blocked by the test (tamper notrainer)')
                return None
        sys.meta_path.insert(0, _NoTrainer())
    if tamper == 'cfgbuildfail':
        # H1 trees-only default: TrainerConfig raises for an episode build only (the caller of the dataclass
        # __init__ is not main(), whose up-front device check builds one first), on a config that opts into nothing
        def p_cfg(mod):
            orig = mod.TrainerConfig.__post_init__
            def post(self, _o=orig):
                if sys._getframe(2).f_code.co_name != 'main':
                    hit('cfgbuildfail')
                    raise ValueError('trainer config blocked by the test (tamper cfgbuildfail)')
                _o(self)
            mod.TrainerConfig.__post_init__ = post
        patches.setdefault('inner_episode_trainer', []).append(p_cfg)
    if tamper == 'episoderaise':
        # H4: train_best raises an exception no earlier path in the episode handles
        def p_raise(mod):
            def train_best(self, *a, **k):
                hit('episoderaise')
                raise RuntimeError('train_best blocked by the test (tamper episoderaise)')
            mod.InnerEpisodeTrainer.train_best = train_best
        patches.setdefault('inner_episode_trainer', []).append(p_raise)
    if tamper == 'emitraise':
        # H4: an exception AFTER the episode was appended (telemetry of the candidate emission raises)
        def p_emit(mod):
            def record_policy_emission(self, *a, **k):
                hit('emitraise')
                raise RuntimeError('policy emission telemetry blocked by the test (tamper emitraise)')
            mod.LearningTelemetry.record_policy_emission = record_policy_emission
        patches.setdefault('modules.learning_telemetry', []).append(p_emit)
    if tamper == 'teledown':
        # H5 B3-1: every telemetry episode/emission write raises; train_best raises in episode 1; episode 2 ends
        # the process at once (os._exit 3), so the record on disk is the one left after episode 1
        def p_tele(mod):
            def record_inner_episode(self, *a, **k):
                hit('teledown-tele')
                raise OSError('telemetry write blocked by the test (tamper teledown)')
            def record_policy_emission(self, *a, **k):
                hit('teledown-tele')
                raise OSError('telemetry write blocked by the test (tamper teledown)')
            mod.LearningTelemetry.record_inner_episode = record_inner_episode
            mod.LearningTelemetry.record_policy_emission = record_policy_emission
        patches.setdefault('modules.learning_telemetry', []).append(p_tele)
        def p_tdraise(mod):
            calls = [0]
            def train_best(self, *a, **k):
                calls[0] += 1
                if calls[0] == 1:
                    hit('teledown-train')
                    raise RuntimeError('train_best blocked by the test (tamper teledown)')
                hit('teledown-exit')
                sys.stderr.flush()
                sys.stdout.flush()
                atexit._run_exitfuncs()  # the origin log still gets written
                os._exit(3)
            mod.InnerEpisodeTrainer.train_best = train_best
        patches.setdefault('inner_episode_trainer', []).append(p_tdraise)
    if tamper == 'interrupt2':
        # H5 B3-3: the first train_best call runs as usual; the second (episode 2) raises KeyboardInterrupt
        def p_int(mod):
            orig = mod.InnerEpisodeTrainer.train_best
            calls = [0]
            @functools.wraps(orig)
            def train_best(self, *a, **k):
                calls[0] += 1
                if calls[0] == 1:
                    hit('interrupt2-pass')
                    return orig(self, *a, **k)
                hit('interrupt2-raise')
                raise KeyboardInterrupt('train_best interrupted by the test (tamper interrupt2)')
            mod.InnerEpisodeTrainer.train_best = train_best
        patches.setdefault('inner_episode_trainer', []).append(p_int)
    def _sigint(m):
        # H6 (Beta R3 Q2): a real Ctrl-C. The signal is sent to this process; the sleep is cut short and the
        # Python SIGINT handler raises KeyboardInterrupt here, in the main thread, at this call site.
        import signal, time
        hit(m)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(5)
        hit(m + '-not-interrupted')
    if tamper == 'sigrecord':
        # H6 R3 Q2.1: SIGINT immediately before the os.replace that first publishes a record holding two
        # episodes (episode 2). An audit hook, so it fires on any call path that publishes the record.
        sr = {'fired': False, 'busy': False}
        def sr_hook(event, args):
            # CPython audits os.replace under the event name 'os.rename' (probed on 3.10.12)
            if event not in ('os.rename', 'os.replace') or sr['fired'] or sr['busy']:
                return
            try:
                src, dst = os.fsdecode(args[0]), os.fsdecode(args[1])
            except Exception:
                return
            if os.path.basename(dst) != 'episode_record.json':
                return
            sr['busy'] = True
            try:
                with open(src) as fh:
                    n = len(json.load(fh).get('episodes') or [])
            except Exception:
                n = -1
            finally:
                sr['busy'] = False
            if n == 2:
                sr['fired'] = True
                _sigint('sigrecord')
        sys.addaudithook(sr_hook)
    if tamper == 'sigsnap':
        # H6 R3 Q2.2: SIGINT inside the first telemetry health snapshot that follows an inner_episode log entry
        def p_snap(mod):
            C = mod.LearningTelemetry
            o_app, o_snap = C._append_to_log, C._update_snapshot
            ss = {'after_ep': False, 'fired': False}
            @functools.wraps(o_app)
            def _append_to_log(self, record_type, *a, **k):
                r = o_app(self, record_type, *a, **k)
                if record_type == 'inner_episode':
                    ss['after_ep'] = True
                return r
            @functools.wraps(o_snap)
            def _update_snapshot(self, *a, **k):
                if ss['after_ep'] and not ss['fired']:
                    ss['fired'] = True
                    _sigint('sigsnap')
                return o_snap(self, *a, **k)
            C._append_to_log, C._update_snapshot = _append_to_log, _update_snapshot
        patches.setdefault('modules.learning_telemetry', []).append(p_snap)
    if tamper == 'sigemit':
        # H6 R3 Q2.3: SIGINT on entry to the policy-emission telemetry call (the candidate file is written
        # before it, selfplay_orchestrator.py _emit_candidate)
        def p_semit(mod):
            orig = mod.LearningTelemetry.record_policy_emission
            se = {'fired': False}
            @functools.wraps(orig)
            def record_policy_emission(self, *a, **k):
                if not se['fired']:
                    se['fired'] = True
                    _sigint('sigemit')
                return orig(self, *a, **k)
            mod.LearningTelemetry.record_policy_emission = record_policy_emission
        patches.setdefault('modules.learning_telemetry', []).append(p_semit)
    if tamper == 'sigflag':
        # H6 R3 Q2.3, flag-set point: SIGINT right AFTER the os.replace that publishes the candidate file and
        # before the in-memory is_candidate line (selfplay_orchestrator.py _emit_candidate). os.replace is looked
        # up on the os module at call time, so this wrapper sees that call; it fires once, only for that file.
        o_replace = os.replace
        sf = {'fired': False}
        @functools.wraps(o_replace)
        def _replace(src, dst, *a, **k):
            r = o_replace(src, dst, *a, **k)
            if not sf['fired'] and os.path.basename(os.fsdecode(dst)) == 'learned_policy_candidate.json':
                sf['fired'] = True
                _sigint('sigflag')
            return r
        os.replace = _replace
    if tamper in ('sigloginner', 'siglogemit', 'sigcntinner', 'sigcntemit'):
        # H7 (attack 4 B1, B3). Bound to LearningTelemetry._append_to_log: if the name is gone the wrapper is
        # never installed, the '-bound' marker and the fire marker never appear, and the gate fails at FIRED.
        #   sigcnt*: SIGINT on entry to _append_to_log for the named event type (before anything is logged).
        #   siglog*: SIGINT inside the open() of the health log while that event type is being written (an audit
        #            hook on 'open', so it fires on builtins.open and os.open alike), i.e. after any mark the
        #            method makes before its write and before the line is written.
        want = 'inner_episode' if tamper.endswith('inner') else 'policy_emission'
        lw = {'cur': None, 'fired': False}
        def p_lw(mod):
            C = mod.LearningTelemetry
            o_app = C._append_to_log
            hit(tamper + '-bound')
            @functools.wraps(o_app)
            def _append_to_log(self, record_type, *a, **k):
                data = a[0] if a else k.get('data')
                pid = data.get('policy_id') if isinstance(data, dict) else None
                if tamper.startswith('sigcnt') and record_type == want and not lw['fired']:
                    lw['fired'] = True
                    sys.stderr.write('H7_POLICY_ID %s\n' % pid)
                    _sigint(tamper)
                prev = lw['cur']
                lw['cur'] = (record_type, os.path.abspath(os.fspath(getattr(self, 'health_log_path', ''))), pid)
                try:
                    return o_app(self, record_type, *a, **k)
                finally:
                    lw['cur'] = prev
            C._append_to_log = _append_to_log
        patches.setdefault('modules.learning_telemetry', []).append(p_lw)
        if tamper.startswith('siglog'):
            def lw_hook(event, args):
                if event != 'open' or lw['fired'] or lw['cur'] is None or lw['cur'][0] != want:
                    return
                try:
                    path = os.path.abspath(os.fsdecode(args[0]))
                except Exception:
                    return
                if path != lw['cur'][1]:
                    return
                lw['fired'] = True
                sys.stderr.write('H7_POLICY_ID %s\n' % lw['cur'][2])
                _sigint(tamper)
            sys.addaudithook(lw_hook)
    if tamper == 'sigstale':
        # H7 (attack 4 B2), two episodes: the trained inner_episode write of episode 2 (the last) raises an
        # ordinary OSError once (the H4 path records it as episode_exception); then SIGINT immediately before the
        # os.replace that publishes the end-of-run record (tmp holds run_finished true). Bound to
        # LearningTelemetry._append_to_log and to the end-of-run replace; either missing -> its marker is absent.
        st2 = {'broke': False, 'fired': False, 'busy': False}
        def p_stale(mod):
            C = mod.LearningTelemetry
            o_app = C._append_to_log
            hit('sigstale-bound')
            @functools.wraps(o_app)
            def _append_to_log(self, record_type, *a, **k):
                data = a[0] if a else k.get('data')
                pid = data.get('policy_id') if isinstance(data, dict) else None
                if record_type == 'inner_episode' and not st2['broke'] and str(pid or '').endswith('_ep002'):
                    st2['broke'] = True
                    hit('sigstale-oserror')
                    raise OSError('health log write blocked by the test (tamper sigstale)')
                return o_app(self, record_type, *a, **k)
            C._append_to_log = _append_to_log
        patches.setdefault('modules.learning_telemetry', []).append(p_stale)
        def stale_hook(event, args):
            # CPython audits os.replace under the event name 'os.rename' (probed on 3.10.12)
            if event not in ('os.rename', 'os.replace') or not st2['broke'] or st2['fired'] or st2['busy']:
                return
            try:
                src, dst = os.fsdecode(args[0]), os.fsdecode(args[1])
            except Exception:
                return
            if os.path.basename(dst) != 'episode_record.json':
                return
            st2['busy'] = True
            try:
                with open(src) as fh:
                    fin = json.load(fh).get('run_finished')
            except Exception:
                fin = None
            finally:
                st2['busy'] = False
            if fin is True:
                st2['fired'] = True
                _sigint('sigstale')
        sys.addaudithook(stale_hook)
    if patches:
        import importlib.abc
        class _F(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name not in patches:
                    return None
                spec = None
                for f in sys.meta_path:
                    if f is self or not hasattr(f, 'find_spec'):
                        continue
                    try:
                        spec = f.find_spec(name, path, target)
                    except Exception:
                        spec = None
                    if spec is not None and spec.loader is not None:
                        break
                if spec is None or spec.loader is None:
                    return None
                fns = patches.pop(name)
                orig_exec = spec.loader.exec_module
                def exec_module(module, _o=orig_exec, _f=fns, _n=name):
                    _o(module)
                    for fn in _f:
                        try:
                            fn(module)
                        except Exception as e:
                            sys.stderr.write('TAMPER_ERROR %s %r\n' % (_n, e))
                spec.loader.exec_module = exec_module
                return spec
        sys.meta_path.insert(0, _F())
try:
    if any(k.startswith('TFM_T_') for k in os.environ):
        _tfm_t_setup()
except Exception as _e:
    sys.stderr.write('TFM_T_HOOK_ERROR %r\n' % (_e,))
try:
    _here = os.path.dirname(os.path.abspath(__file__))
    for _d in sys.path:
        if os.path.abspath(_d or '.') == _here:
            continue
        _c = os.path.join(_d or '.', 'sitecustomize.py')
        if os.path.isfile(_c):
            with open(_c) as _fh:
                exec(compile(_fh.read(), _c, 'exec'), {'__name__': 'sitecustomize_chained', '__file__': _c})
            break
except Exception:
    pass
'''


def hooks_dir():
    return Path(os.environ['TFM_T_HOOKS'])


def pinned_root():
    return Path(os.environ['TFM_T_PINNED_ROOT'])


def child_env(out, extra=None, audit=False, tamper=None, seed=None, threads=None):
    """Environment for a python child: CUDA hidden, hooks on PYTHONPATH, origin log under out."""
    env = dict(os.environ, **NO_GPU_ENV, PYTHONDONTWRITEBYTECODE='1')
    env.pop('TFM_T_TAMPER', None)
    env.pop('TFM_T_AUDIT', None)
    env.pop('TFM_T_SEED', None)
    env.pop('TFM_T_THREADS', None)
    if audit:
        env['TFM_T_AUDIT'] = str(Path(out) / 'audit.jsonl')
    if tamper:
        env['TFM_T_TAMPER'] = tamper
    if seed is not None:
        env['TFM_T_SEED'] = str(seed)
    if threads is not None:
        env['TFM_T_THREADS'] = str(threads)
    env.update(extra or {})
    return env


def run_py(args, cwd, out, name, env=None, timeout=1800):
    cwd = Path(cwd)
    cwd.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-B'] + [str(a) for a in args]
    p = subprocess.run(cmd, cwd=str(cwd), env=env or child_env(out), capture_output=True, text=True,
                       timeout=timeout)
    (Path(out) / f'{name}.cmd').write_text(json.dumps(cmd))
    (Path(out) / f'{name}.stdout').write_text(p.stdout)
    (Path(out) / f'{name}.stderr').write_text(p.stderr)
    return p


def read_jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows


def ref_source(rel):
    """Path of the reference (pinned 33f21ea) copy of rel, verified by git blob sha. [M-IDENTITY-HEAD rebinds this]"""
    p = pinned_root() / rel
    b = p.read_bytes()
    want = PINNED_BLOBS.get(rel)
    check(want is not None and git_blob_sha(b) == want, 'TREE-REF-PIN',
          f"reference {p} blob {git_blob_sha(b)} != pinned {want}")
    return p


def load_file_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def pinned_module(rel, name):
    p = ref_source(rel)
    check(git_blob_sha(p.read_bytes()) == PINNED_BLOBS[rel], 'TREE-REF-PIN', f"{rel} not the pinned blob")
    mod = load_file_module(name, p)
    print(f"ORIGIN-REF {name} {p} blob={git_blob_sha(p.read_bytes())}", flush=True)
    return mod


def print_origins(root):
    for name in ('inner_episode_trainer', 'selfplay_orchestrator', 'train_single_trial', 'selfplay_fold_worker',
                 'utils.nn_feature_scaler', 'models.inference_bundle', 'models.wrappers.neural_net_wrapper'):
        m = sys.modules.get(name)
        f = getattr(m, '__file__', None) if m else None
        if f:
            print(f"ORIGIN {name} {Path(f).resolve()} sha256={sha256_file(f)}", flush=True)


# ---------------------------------------------------------------------------
# fixtures (synthetic, seeded)
# ---------------------------------------------------------------------------

def fixture_xy(kind, n=300, nf=10, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, nf))
    z = X[:, 0] + 0.5 * X[:, 1] ** 2 - X[:, 2] * X[:, 3] + 0.3 * rng.normal(size=n)
    z = (z - z.mean()) / z.std()
    if kind == 's121':
        y = 0.274 + 0.002 * z
    elif kind == 'large':
        y = 5000.0 + 800.0 * z
    elif kind == 'constcol':
        X[:, 4] = 3.0
        y = 0.274 + 0.002 * z
    elif kind == 'consty':
        y = np.full(n, 0.5)
    elif kind == 'tinystd':
        X = np.concatenate([X, rng.normal(size=(n, 16 - nf))], axis=1) if nf < 16 else X
        for c, v in zip(TINYSTD_CONST_COLS, TINYSTD_CONSTANTS):
            X[:, c] = v
        X[:, TINYSTD_NEAR_COL] = 1000.0 + 1e-7 * rng.normal(size=n)
        X[:, TINYSTD_TINY_COL] = np.where(rng.random(n) < 0.5, 1.0, np.nextafter(1.0, 2.0))
        y = 0.274 + 0.002 * z
        nf = X.shape[1]
    else:
        raise ValueError(kind)
    return X, y, [f'f{i:02d}' for i in range(nf)]


def survivor_rows(kind='s121', n=300):
    X, y, names = fixture_xy(kind, n=n)
    rows = []
    for i in range(len(y)):
        feats = {k: float(v) for k, v in zip(names, X[i])}
        feats['score'] = float(X[i, 0] * 0.1)
        feats['confidence'] = 0.5
        rows.append({'seed': i, 'features': feats, 'holdout_hits': float(y[i]),
                     'holdout_quality': float(y[i] * 2.0), 'score': float(X[i, 0] * 0.1)})
    return rows


def write_rows(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rows))
    return Path(path)


def first_fold(X, y, k=3, rs=42):
    from sklearn.model_selection import KFold
    tr, va = next(iter(KFold(n_splits=k, shuffle=True, random_state=rs).split(X)))
    return X[tr], y[tr], X[va], y[va]


def all_folds(X, y, k=3, rs=42):
    from sklearn.model_selection import KFold
    return list(KFold(n_splits=k, shuffle=True, random_state=rs).split(X))


def scratch_policy(proj):
    import policy_transform as pt
    pol = {'policy_id': 'scratch_active_001', 'schema_version': '1.1.0', 'transforms': {
        'filter': {'enabled': True, 'field': 'features.f00', 'operator': 'gte', 'threshold': -1.0,
                   'min_survivors': max(int(pt.ABSOLUTE_MIN_SURVIVORS), 50)}}}
    ok, errs = pt.validate_policy_schema(pol)
    check(ok, 'DEF-RUN', f"scratch active policy invalid: {errs}")
    (Path(proj) / 'learned_policy_active.json').write_text(json.dumps(pol, indent=2))


# ---------------------------------------------------------------------------
# helpers on the code under test
# ---------------------------------------------------------------------------

def iet():
    import inner_episode_trainer
    return inner_episode_trainer


def nn_built(root):
    return (Path(root) / 'selfplay_fold_worker.py').is_file()


def need_nn(root, gid='NN-FORBIDDEN'):
    """Skip only when the build is absent. With selfplay_fold_worker.py in the tree, a neural_net that is
    still (or again) in FORBIDDEN_MODEL_TYPES is a FAILURE at gid, not a skip (attack 6a, M-GUARD)."""
    need(nn_built(root), "selfplay_fold_worker.py (the NN fold worker) not in the tree")
    m = iet()
    forb = getattr(m, 'FORBIDDEN_MODEL_TYPES', None)
    check(forb is None or 'neural_net' not in forb, gid,
          f"selfplay_fold_worker.py exists but neural_net is in FORBIDDEN_MODEL_TYPES {sorted(forb or ())}")


def cfg_fields(cls):
    return {f.name for f in dataclasses.fields(cls)}


def has_param(fn, name):
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def nn_cfg(out, **kw):
    m = iet()
    f = cfg_fields(m.TrainerConfig)
    base = dict(model_types=['neural_net'], n_jobs=N_JOBS, nn_options={'params': {'epochs': NN_EPOCHS}})
    if 'keep_subprocess_artifacts' in f:
        base['keep_subprocess_artifacts'] = True
    for wf in WORK_FIELDS:
        if wf in f:
            base[wf] = str(Path(out) / 'work')
            break
    base.update(kw)
    return m.TrainerConfig(**{k: v for k, v in base.items() if k in f})


def fold_records(r):
    md = getattr(r, 'model_details', None) or {}
    return md.get('folds') or []


def fold_dir(rec):
    wd = rec.get('work_dir') or rec.get('fold_dir')
    return Path(wd) if wd else None


def stable(obj):
    """Drop volatile fields (times, paths, pids) recursively, for run-to-run comparison."""
    vol = re.compile(r'(time|stamp|_at$|^created|duration|wall|_ms$|path|_dir$|^dir$|pid|hostname|rss|throughput)', re.I)
    if isinstance(obj, dict):
        return {k: stable(v) for k, v in sorted(obj.items()) if not vol.search(str(k))}
    if isinstance(obj, list):
        return [stable(v) for v in obj]
    if isinstance(obj, str):
        if re.match(r'^\d{4}-\d\d-\d\dT\d\d:\d\d', obj) or obj.startswith('/') or obj.startswith('LOW_THROUGHPUT'):
            return '<volatile>'
    return obj


def _s99f_generation(out, name):
    """[s99f, item 7 U4 reservation; port §6 P-C] Since item 7, selfplay refuses a survivors
    input whose producing generation is unknown (HORIZON_UNKNOWN, plan v3 §B.2b): the search
    that made the survivors must be shown not to have read a protected slice. These fixtures'
    survivors are synthetic, so each selfplay child is given a proper synthetic generation
    record (tests/fixtures/wf_gate/u4: provenance.json, a pinned Step 1 search record in the run's
    prng_analysis.db, the 200-row synthetic dataset it sieved, dated 2001 -- before every
    protected slice). Fixture data only; no gate here is changed. No real draw value."""
    sys.path.insert(0, str(REPO / 'tests' / 'fixtures' / 'wf_gate' / 'u4'))
    import u4_fixtures as fx
    base = Path(out) / f'_s99f_generation_{name}'
    if base.exists():
        gens = sorted((base / 'run' / '.s172_accumulator' / 'generations').iterdir())
        return gens[0], base / 'run' / 'daily3.json'
    run = fx.make_run(base / 'run', fx.make_rows(200))
    g = fx.add_generation(run, 'selfplay-nn-fixture', search_space=fx.pinned_space(1, 3, ['midday']))
    return g, run['dataset']


def orch_cli(root, cwd, out, name, args, env=None, timeout=2400):
    args = list(args)
    if ({'--survivors-generation-dir', '--survivors-dataset'} <= selfplay_flag_set(root)
            and '--survivors-generation-dir' not in args and '--survivors-dataset' not in args):
        g, ds = _s99f_generation(out, name)                               # [s99f] see above
        args += ['--survivors-generation-dir', str(g), '--survivors-dataset', str(ds)]
    return run_py([Path(root) / 'selfplay_orchestrator.py'] + list(args), cwd, out, name, env=env, timeout=timeout)


def find_json_key(obj, pred, path=''):
    """Yield (path, key, value) for every dict entry where pred(key, value)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if pred(k, v):
                yield (path, k, v)
            yield from find_json_key(v, pred, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from find_json_key(v, pred, f"{path}[{i}]")


def selfplay_flag_set(root):
    try:
        txt = (Path(root) / 'selfplay_orchestrator.py').read_text() + (Path(root) / 'inner_episode_trainer.py').read_text()
    except Exception:
        return set()
    return set(re.findall(r"""['"](--[a-z][a-z0-9-]+)['"]""", txt))


def work_root_args(root, value):
    flags = selfplay_flag_set(root)
    if '--fold-work-root' in flags:
        return ['--fold-work-root', str(value)]
    if '--subprocess-work-dir' in flags:
        return ['--subprocess-work-dir', str(value)]
    return []


def nn_cli_args(root, epochs=NN_EPOCHS, keep=True):
    flags = selfplay_flag_set(root)
    a = ['--nn-options', json.dumps({'params': {'epochs': epochs}})] if '--nn-options' in flags else []
    if keep and '--keep-subprocess-artifacts' in flags:
        a.append('--keep-subprocess-artifacts')
    return a


# ---------------------------------------------------------------------------
# G-DEFAULT
# ---------------------------------------------------------------------------

def _limit_cpus(k=3):
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, set(cpus[:k]))
    return len(os.sched_getaffinity(0))


def _def_cli_run(code_root, out, tag, cfg_path):
    run = Path(out) / f'def_{tag}'
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    write_rows(run / 'survivors.json', survivor_rows('s121', n=240))
    scratch_policy(run)
    env = child_env(out, audit=True, extra={'TFM_T_AUDIT': str(run / 'audit.jsonl'),
                                             'TFM_T_ORIGIN': str(run / 'origins.jsonl')})
    p = orch_cli(code_root, run, out, f'def_{tag}', ['--config', str(cfg_path), '--survivors', 'survivors.json',
                                                     '--single-episode', '--run-id', 'pinrun'], env=env)
    return run, p


def key_paths(obj, path=''):
    """Every key path in a JSON value (list items collapse to [])."""
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(f"{path}/{k}")
            out |= key_paths(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for v in obj:
            out |= key_paths(v, f"{path}[]")
    return out


def output_keys(run):
    """Key paths of the candidate, every telemetry file (by name) and every policy_history file."""
    run = Path(run)
    res = {'candidate': key_paths(json.loads((run / 'learned_policy_candidate.json').read_text())),
           'telemetry': set(), 'policy_history': set()}
    tdir = run / 'telemetry'
    for f in sorted(tdir.rglob('*')) if tdir.exists() else []:
        if f.is_file():
            vals = read_jsonl(f) if f.suffix == '.jsonl' else [json.loads(f.read_text())]
            for v in vals:
                res['telemetry'] |= {f"{f.name}:{k}" for k in key_paths(v)}
    hdir = run / 'policy_history'
    for f in sorted(hdir.glob('*')) if hdir.exists() else []:
        if f.is_file():
            res['policy_history'] |= key_paths(json.loads(f.read_text()))
    return res


def gate_default(root, out):
    m = iet()
    import selfplay_orchestrator as so
    tc, sc = m.TrainerConfig(), so.SelfplayConfig()
    check(tc.model_types == TRIO and sc.model_types == TRIO, 'DEF-TRAINER',
          f"defaults {tc.model_types} / {sc.model_types}")
    for obj in (tc, sc):
        if hasattr(obj, 'device_profile'):
            check(obj.device_profile == 'cpu', 'DEF-TRAINER', f"device_profile {obj.device_profile}")
    if hasattr(sc, 'input_profile'):
        check(sc.input_profile == 'selfplay', 'DEF-TRAINER', f"input_profile default {sc.input_profile!r}")
    if hasattr(sc, 'fold_work_root'):
        check(str(sc.fold_work_root) == 'data/selfplay_runs', 'DEF-TRAINER',
              f"fold_work_root default {sc.fold_work_root!r}")
    if hasattr(m, 'resolve_model_device'):
        for t in TRIO:
            check(m.resolve_model_device(tc, t) == 'cpu', 'DEF-TRAINER', f"{t} default device not cpu")
    cfg_path = Path(root) / 'configs' / 'selfplay_config.json'
    print('CONFIG_SHA', sha256_file(cfg_path), flush=True)
    cfg = json.loads(cfg_path.read_text())
    pin_cfg = pinned_root() / 'configs' / 'selfplay_config.json'
    check(cfg == json.loads(pin_cfg.read_text()) and cfg.get('model_types') == TRIO
          and cfg.get('device_profile', 'cpu') == 'cpu', 'DEF-CONFIG',
          f"tracked config differs from 33f21ea: model_types={cfg.get('model_types')}")
    quota = _limit_cpus(3)
    check(quota < 22, 'DEF-NJOBS', f"could not set an effective CPU quota below 22 (got {quota})")
    for obj in (m.TrainerConfig(n_jobs=22), so.SelfplayConfig(n_jobs=22),
                so.SelfplayConfig(**{k: v for k, v in cfg.items() if k in cfg_fields(so.SelfplayConfig)})):
        check(obj.n_jobs == 22, 'DEF-NJOBS', f"n_jobs 22 became {obj.n_jobs} under a quota of {quota} (cap must be off)")
    print(f"DEF-NJOBS quota={quota} n_jobs stays 22", flush=True)
    cur_run, pc = _def_cli_run(root, out, 'current', cfg_path)
    pin_run, pp = _def_cli_run(pinned_root(), out, 'pinned', pin_cfg)
    check(pc.returncode == 0 and pp.returncode == 0, 'DEF-RUN',
          f"exit current {pc.returncode} pinned {pp.returncode}: {pc.stderr[-800:]} | {pp.stderr[-400:]}")
    for run, code_root, rels in ((cur_run, Path(root), None), (pin_run, pinned_root(), PINNED_BLOBS)):
        parents = [r for r in read_jsonl(run / 'origins.jsonl') if any('selfplay_orchestrator.py' in a for a in r['argv'])]
        check(parents, 'DEF-ORIGIN', f"no origin record for the orchestrator in {run}")
        org = parents[0]['origins']
        for mod, key in (('inner_episode_trainer', 'inner_episode_trainer'), ('selfplay_orchestrator', '__main__')):
            check(key in org and Path(org[key][0]).resolve() == (code_root / f'{mod}.py').resolve(), 'DEF-ORIGIN',
                  f"{mod} loaded from {org.get(key)} not {code_root}")
            f = code_root / f'{mod}.py'
            check(org[key][1] == sha256_file(f), 'DEF-ORIGIN', f"{mod} sha differs from {f}")
            if rels:
                check(git_blob_sha(f.read_bytes()) == rels[f'{mod}.py'], 'DEF-ORIGIN', f"pinned {mod} not the 33f21ea blob")
        print(f"DEF-ORIGIN {run.name}: iet={org['inner_episode_trainer'][0]}", flush=True)
    for run in (cur_run, pin_run):
        spawns = [r for r in read_jsonl(run / 'audit.jsonl') if r[1] == 'spawn' and 'selfplay_fold_worker' in r[2]]
        check(not spawns, 'DEF-NO-CHILD', f"a fold child was spawned: {spawns[:2]}")
        made = [str(p) for p in run.rglob('*') if p.is_dir() and p.name in ('selfplay_runs', 'selfplay_subprocess_work')]
        check(not made, 'DEF-NO-CHILD', f"work folder created: {made}")

    def outputs(run):
        cand = json.loads((run / 'learned_policy_candidate.json').read_text())
        cand.pop('survivors_sha256', None)  # [hash policy B9, s48h] checked at DEF-KEYS below
        tele = {}
        for f in sorted((run / 'telemetry').rglob('*')) if (run / 'telemetry').exists() else []:
            if f.is_file():
                tele[f.name] = [stable(r) for r in read_jsonl(f)] if f.suffix == '.jsonl' else stable(json.loads(f.read_text()))
        hist = sorted(p.name for p in (run / 'policy_history').glob('*')) if (run / 'policy_history').exists() else []
        return stable(cand), tele, hist
    check((cur_run / 'learned_policy_candidate.json').exists(), 'DEF-RUN', "no candidate written by the current CLI")
    # F1, trees-only default: no episode record anywhere, and the KEYS of candidate, telemetry and
    # policy_history exactly as 33f21ea (raw, before stable() drops path-like keys such as episode_record_path)
    recs = [str(p) for p in cur_run.rglob('*') if p.is_file() and 'episode_record' in p.name]
    check(not recs, 'DEF-NO-RECORD', f"an episode record was written on the trees-only default: {recs[:3]}")
    kc, kp = output_keys(cur_run), output_keys(pin_run)
    # [hash policy B9, s48h 2026-12-02] the one added key: candidate and policy_history carry
    # survivors_sha256 = sha256 of the survivors bytes loaded; checked here, then set aside for 33f21ea
    _want = sha256_file(cur_run / 'survivors.json')
    _hist = sorted((cur_run / 'policy_history').glob('*.json'))
    for _f in [cur_run / 'learned_policy_candidate.json'] + _hist:
        check(json.loads(_f.read_text()).get('survivors_sha256') == _want, 'DEF-KEYS',
              f"{_f.name}: survivors_sha256 is not the sha256 of survivors.json")
    for part in ('candidate', 'policy_history'):
        kc[part].discard('/survivors_sha256')
    for part in kc:
        check(kc[part] == kp[part], 'DEF-KEYS', f"{part} keys differ from 33f21ea: extra {sorted(kc[part] - kp[part])[:8]} "
              f"missing {sorted(kp[part] - kc[part])[:8]}")
    print(f"DEF-KEYS candidate {len(kc['candidate'])} keys, telemetry {len(kc['telemetry'])}, "
          f"policy_history {len(kc['policy_history'])}: equal to 33f21ea", flush=True)
    oc, op = outputs(cur_run), outputs(pin_run)
    check(oc[0] == op[0], 'DEF-CLI-SAME', f"candidate differs: {json.dumps(oc[0])[:600]} vs {json.dumps(op[0])[:600]}")
    check(oc[1] == op[1], 'DEF-CLI-SAME', f"telemetry differs: {sorted(oc[1])} vs {sorted(op[1])}")
    check(oc[2] == op[2], 'DEF-CLI-SAME', f"policy_history differs: {oc[2]} vs {op[2]}")
    check(oc[0].get('parameters', {}).get('n_jobs') == 22, 'DEF-CLI-SAME',
          f"candidate n_jobs {oc[0].get('parameters')}")
    print(f"DEF-CLI-SAME model={oc[0].get('model_type')} fitness={oc[0].get('fitness')} (synthetic)", flush=True)


# ---------------------------------------------------------------------------
# G-TREE-IDENTITY
# ---------------------------------------------------------------------------

def gate_tree_identity(root, out):
    ref = ref_source('inner_episode_trainer.py')
    head = load_file_module('iet_pinned_33f21ea', ref)
    print(f"ORIGIN-REF iet_pinned {ref} blob={git_blob_sha(Path(ref).read_bytes())}", flush=True)
    new = iet()
    check(Path(new.__file__).resolve() == (Path(root) / 'inner_episode_trainer.py').resolve(), 'TREE-IDENT',
          f"module under test loaded from {new.__file__}")
    for kind in ('s121', 'large'):
        X, y, names = fixture_xy(kind)
        for mt in TRIO:
            a = head.InnerEpisodeTrainer(head.TrainerConfig(model_types=[mt], n_jobs=N_JOBS)).train(X, y, names, mt)
            b = new.InnerEpisodeTrainer(new.TrainerConfig(model_types=[mt], n_jobs=N_JOBS)).train(X, y, names, mt)
            da, db = a.to_dict(), b.to_dict()
            for d in (da, db):
                if d.get('metrics'):
                    d['metrics'].pop('training_time_ms', None)
            check(da['success'] and da == db, 'TREE-IDENT',
                  f"{mt}/{kind}: pinned {json.dumps(da)[:300]} != new {json.dumps(db)[:300]}")
            print(f"TREE-IDENT {mt}/{kind} val_r2={da['metrics']['val_r2']!r} identical", flush=True)


# ---------------------------------------------------------------------------
# G-XY-DEFAULT, G-XY-STEP5
# ---------------------------------------------------------------------------

def _xy_fixtures():
    nested = survivor_rows('s121', n=40)
    flat = [{'seed': r['seed'], 'a': r['features']['f00'], 'b': r['features']['f01'], 'score': r['score'],
             'holdout_hits': r['holdout_hits']} for r in nested[:20]]
    missing = [dict(r, features=dict(r['features'])) for r in nested[:20]]
    del missing[5]['features']['f03']
    fallback = [dict(r) for r in nested[:20]]
    for i, r in enumerate(fallback):
        r.pop('holdout_hits')
        if i % 2:
            r.pop('score')
            r['label'] = float(i)
    return {'nested': nested, 'flat': flat, 'missing': missing, 'fallback': fallback}


def _orch(so, out, **kw):
    decoy = write_rows(Path(out) / 'decoy_survivors.json', survivor_rows('large', n=12))
    cfg = so.SelfplayConfig(survivors_input=str(decoy), **kw)
    return so.SelfplayOrchestrator(cfg, run_id='xytest', dry_run=True)


def gate_xy_default(root, out):
    import numpy as np
    import selfplay_orchestrator as so
    pin = pinned_module('selfplay_orchestrator.py', 'so_pinned_33f21ea')
    variants = [{}]
    if 'input_profile' in cfg_fields(so.SelfplayConfig):
        variants.append({'input_profile': 'selfplay'})
    for kw in variants:
        o = _orch(so, out, **kw)
        for name, rows in _xy_fixtures().items():
            Xa, ya, na = pin.SelfplayOrchestrator._survivors_to_xy(object(), rows)
            Xb, yb, nb = o._survivors_to_xy(rows)
            check(na == nb and Xa.dtype == Xb.dtype and ya.dtype == yb.dtype and np.array_equal(Xa, Xb)
                  and np.array_equal(ya, yb), 'XY-DEFAULT',
                  f"{name} {kw}: names {na[:4]}/{nb[:4]} dtypes {Xa.dtype}/{Xb.dtype} {ya.dtype}/{yb.dtype}")
            print(f"XY-DEFAULT {name} {kw or 'absent'}: {Xb.shape} {Xb.dtype} identical", flush=True)


def _step5_fixture():
    rows = survivor_rows('s121', n=30)
    for r in rows:
        r['features']['holdout_quality'] = r['holdout_quality']
    rows[3]['features']['holdout_quality'] = 0.1      # nested conflicts with top level: nested wins
    rows[3]['holdout_quality'] = 0.9
    rows[4]['features'].pop('holdout_quality')        # nested absent -> top level
    rows[4]['holdout_quality'] = 0.77
    rows[6]['features'].pop('holdout_quality')        # absent everywhere -> 0.0
    rows[6].pop('holdout_quality')
    del rows[8]['features']['f03']                    # missing feature -> 0.0
    return rows


def gate_xy_step5(root, out):
    import numpy as np
    import selfplay_orchestrator as so
    need('input_profile' in cfg_fields(so.SelfplayConfig), "SelfplayConfig.input_profile")
    import meta_prediction_optimizer_anti_overfit as mpo
    rows = _step5_fixture()
    ref = write_rows(Path(out) / 'step5_ref.json', rows)
    Xr, yr, schema, _ = mpo.load_survivors_with_features(str(ref))
    o = _orch(so, out, input_profile='step5')
    Xb, yb, nb = o._survivors_to_xy(rows)
    check(list(nb) == list(schema['feature_names']) and not set(nb) & set(STEP5_EXCLUDED), 'XYS-NAMES',
          f"names {nb} vs Step 5 {schema['feature_names']}")
    check(Xb.shape == Xr.shape and np.array_equal(np.asarray(Xb, dtype=np.float64), np.asarray(Xr, dtype=np.float64)),
          'XYS-VALUES', f"X differs from Step 5's loader (shape {Xb.shape} vs {Xr.shape})")
    check(Xb.dtype == np.float32 and yb.dtype == np.float32, 'XYS-DTYPE', f"dtypes X {Xb.dtype} y {yb.dtype}")
    check(np.array_equal(yb, yr) and yb[3] == np.float32(0.1) and yb[4] == np.float32(0.77) and yb[6] == 0.0,
          'XYS-TARGET', f"targets {yb[:8]} vs Step 5 {yr[:8]}")
    check(Xb[8, nb.index('f03')] == 0.0, 'XYS-VALUES', "missing feature not zero-filled")
    check(len(Xb) == len(rows), 'XYS-MEMORY', f"{len(Xb)} rows: the decoy survivors file was read")
    try:
        bad = so.SelfplayConfig(input_profile='bogus')
        so.SelfplayOrchestrator(bad, run_id='x', dry_run=True)._survivors_to_xy(rows)
        raise GateFail('XYS-REFUSE', "input_profile='bogus' accepted")
    except (ValueError, KeyError):
        pass
    print(f"XYS ok: {len(nb)} names, float32, target holdout_quality nested-first", flush=True)


# ---------------------------------------------------------------------------
# G-TST-DEFAULT
# ---------------------------------------------------------------------------

def _seed(s=3):
    import numpy as np
    import torch
    torch.manual_seed(s)
    np.random.seed(s)


def _ckpt_equal(ca, cb):
    import numpy as np
    import torch
    diffs = []
    for k in ca:
        a, b = ca[k], cb.get(k)
        if k == 'state_dict':
            if set(a) != set(b) or not all(torch.equal(a[t], b[t]) for t in a):
                diffs.append('state_dict')
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype
                    and np.array_equal(a, b)):
                diffs.append(k)
        elif a != b and not (isinstance(a, float) and isinstance(b, float) and a != a and b != b):
            diffs.append(k)
    return diffs


TST_CALLS = []


def _tst_call(mod, X_tr, y_tr, X_va, y_va, save, **kw):
    TST_CALLS.append(sorted(kw))
    _seed(3)
    return mod.train_neural_net(X_tr, y_tr, X_va, y_va, {'epochs': NN_EPOCHS}, save_path=str(save),
                                normalize_features=True, use_leaky_relu=True, **kw)


def _same_value(a, b):
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return False   # NaN never counts as equal
    return a == b


def _tst_cli(script, cwd, out, name, extra=()):
    import numpy as np
    cwd = Path(cwd)
    cwd.mkdir(parents=True, exist_ok=True)
    X, y, _ = fixture_xy('tinystd', n=160)
    X_tr, y_tr, X_va, y_va = first_fold(X, y)
    np.savez(cwd / 'split.npz', X_train=X_tr.astype(np.float32), y_train=y_tr.astype(np.float32),
             X_val=X_va.astype(np.float32), y_val=y_va.astype(np.float32))
    args = [script, '--model-type', 'neural_net', '--data-path', cwd / 'split.npz', '--save-model',
            '--model-output-dir', cwd / 'models', '--params', json.dumps({'epochs': 8, 'hidden_layers': [16, 8]}),
            '--normalize-features', '--use-leaky-relu', '--trial-number', '1'] + list(extra)
    p = run_py(args, cwd, out, name, env=child_env(out, seed=11, threads=N_JOBS,
                                                   extra={'TFM_T_ORIGIN': str(Path(out) / 'origins.jsonl')}),
               timeout=900)
    lines = [l for l in p.stdout.splitlines() if l.startswith('{')]
    res = json.loads(lines[-1]) if lines else None
    return p, res, args


def gate_tst_default(root, out):
    import numpy as np
    import torch
    import train_single_trial as tst
    # one thread: exact pinned-vs-current equality must not depend on load or core count (lead 2026-11-27)
    torch.set_num_threads(1)
    pin = pinned_module('train_single_trial.py', 'tst_pinned_33f21ea')
    check(Path(tst.__file__).resolve() == (Path(root) / 'train_single_trial.py').resolve(), 'TST-DIRECT',
          f"train_single_trial under test loaded from {tst.__file__}")
    for kind in ('constcol', 's121', 'tinystd', 'consty'):
        X, y, _ = fixture_xy(kind, n=200)
        X_tr, y_tr, X_va, y_va = first_fold(X, y)
        n0 = len(TST_CALLS)
        ra = _tst_call(pin, X_tr, y_tr, X_va, y_va, Path(out) / f'pin_{kind}.pth')
        rb = _minus_always_new(_tst_call(tst, X_tr, y_tr, X_va, y_va, Path(out) / f'cur_{kind}.pth'))
        check(TST_CALLS[n0:] == [[], []], 'TST-OMITTED', f"extra keywords passed: {TST_CALLS[n0:]}")
        ca = torch.load(Path(out) / f'pin_{kind}.pth', map_location='cpu', weights_only=False)
        cb = torch.load(Path(out) / f'cur_{kind}.pth', map_location='cpu', weights_only=False)
        for k in ('train_mse', 'val_mse', 'train_mae', 'val_mae', 'r2', 'best_iteration', 'y_mean', 'y_std'):
            check(_same_value(ra.get(k), rb.get(k)), 'TST-DIRECT', f"{kind}: {k} pinned={ra.get(k)!r} current={rb.get(k)!r}")
        check(np.array_equal(ca.get('scaler_mean'), cb.get('scaler_mean'))
              and np.array_equal(ca.get('scaler_scale'), cb.get('scaler_scale'))
              and all(torch.equal(ca['state_dict'][t], cb['state_dict'][t]) for t in ca['state_dict']),
              'TST-DIRECT', f"{kind}: scaler or weights differ")
        check(set(ra) == set(rb) and not set(NEW_RECORD_KEYS) & set(rb), 'TST-RESULT-KEYS',
              f"{kind}: result keys differ: +{sorted(set(rb) - set(ra))} -{sorted(set(ra) - set(rb))}")
        for k in ra:
            if k != 'checkpoint_path':
                check(ra[k] == rb[k] or (isinstance(ra[k], float) and ra[k] != ra[k] and rb[k] != rb[k]),
                      'TST-DIRECT', f"{kind}: result {k} differs")
        check(set(ca) == set(cb) and not set(NEW_CKPT_KEYS) & set(cb), 'TST-KEYS',
              f"{kind}: checkpoint keys differ: +{sorted(set(cb) - set(ca))} -{sorted(set(ca) - set(cb))}")
        diffs = _ckpt_equal(ca, cb)
        check(not diffs, 'TST-CKPT', f"{kind}: checkpoint entries differ: {diffs}")
        print(f"TST-DIRECT {kind}: val_mse={rb['val_mse']!r} identical to 33f21ea", flush=True)
    # the actual no-flag CLI, and the W3 + Chapter 14 CLI, pinned vs current (seeds and threads controlled)
    runs = {}
    w3 = ['--enable-diagnostics', '--diagnostics-level', 'full', '--binding-run-id', W3_RID,
          '--binding-run-started-at', W3_STARTED, '--binding-model-id', 'nn-1']
    for side, script in (('pin', pinned_root() / 'train_single_trial.py'), ('cur', Path(root) / 'train_single_trial.py')):
        for mode, extra in (('plain', []), ('w3', w3)):
            runs[(side, mode)] = _tst_cli(script, Path(out) / f'cli_{side}_{mode}', out, f'cli_{side}_{mode}', extra)
    for key, (p, res, args) in runs.items():
        check(p.returncode == 0 and res and res.get('success'), 'TST-CLI', f"{key}: rc {p.returncode} {p.stderr[-600:]}")
        check(not any(str(a).startswith(('--scale-guard', '--near-constant')) for a in args), 'TST-OMITTED',
              f"{key}: a guard flag was passed")
    for mode in ('plain', 'w3'):
        ra, rb = runs[('pin', mode)][1], _minus_always_new(runs[('cur', mode)][1])
        check(set(ra) == set(rb) and not set(NEW_RECORD_KEYS) & set(rb), 'TST-CLI-JSON',
              f"{mode}: result JSON keys differ: +{sorted(set(rb) - set(ra))} -{sorted(set(ra) - set(rb))}")
        check(stable(ra) == stable(rb), 'TST-CLI-JSON', f"{mode}: result JSON differs: "
              f"{[k for k in ra if stable(ra.get(k)) != stable(rb.get(k))]}")
        pa = sorted((Path(out) / f'cli_pin_{mode}' / 'models').glob('*.pth'))
        pb = sorted((Path(out) / f'cli_cur_{mode}' / 'models').glob('*.pth'))
        check(len(pa) == 1 and len(pb) == 1, 'TST-CLI-CKPT', f"{mode}: checkpoints {pa} {pb}")
        ca = torch.load(pa[0], map_location='cpu', weights_only=False)
        cb = torch.load(pb[0], map_location='cpu', weights_only=False)
        check(set(ca) == set(cb) and not set(NEW_CKPT_KEYS) & set(cb) and not _ckpt_equal(ca, cb), 'TST-CLI-CKPT',
              f"{mode}: checkpoint differs: keys +{sorted(set(cb) - set(ca))} entries {_ckpt_equal(ca, cb)}")
        print(f"TST-CLI {mode}: result JSON and checkpoint identical to 33f21ea", flush=True)
    reps = {}
    for side in ('pin', 'cur'):
        d = Path(out) / f'cli_{side}_w3'
        st = d / 'diagnostics_outputs' / W3_RID / 'nn-1'
        pub = sorted((d / 'models').glob('*.pth'))
        check(st.is_dir() and (st / 'best_model.pth').exists() and pub, 'TST-W3', f"{side}: no staged pair in {st}")
        rep = json.loads((st / 'neural_net_diagnostics.json').read_text())
        check(sha256_file(st / 'best_model.pth') == sha256_file(pub[0]) == rep.get('checkpoint_sha256')
              and rep.get('diagnostics_run_id') == W3_RID and rep.get('binding_model_id') == 'nn-1', 'TST-W3',
              f"{side}: staged != public or the report names another sha")
        full = d / 'diagnostics_outputs' / 'training_diagnostics.json'
        check(full.exists() and full.read_bytes() == (st / 'neural_net_diagnostics.json').read_bytes(), 'TST-W3',
              f"{side}: canonical report != staged report")
        reps[side] = rep
    ka, kb = set(reps['pin']), set(reps['cur'])
    check(ka == kb, 'TST-CH14', f"Chapter 14 report keys differ: +{sorted(kb - ka)} -{sorted(ka - kb)}")
    drop = {'checkpoint_sha256'}
    sa = stable({k: v for k, v in reps['pin'].items() if k not in drop})
    sb = stable({k: v for k, v in reps['cur'].items() if k not in drop})
    check(sa == sb, 'TST-CH14', f"Chapter 14 report fields differ: {[k for k in sa if sa.get(k) != sb.get(k)][:10]}")
    print("TST-W3/CH14: staged = public, report names the staged sha, fields identical to 33f21ea", flush=True)


# ---------------------------------------------------------------------------
# G-STEP6-SAME
# ---------------------------------------------------------------------------

def _s6_run(pg_file, repo_root, F, out, tag, models_dir):
    cwd = Path(out) / 's6' / tag
    res = Path(out) / 's6' / f'{tag}.json'
    cwd.mkdir(parents=True, exist_ok=True)
    p = run_py([REPO / 'tests' / 'll6_step6_runner.py', '--pg-file', pg_file, '--repo-root', repo_root,
                '--models-dir', models_dir, '--survivors', F['fx'] / 'survivors_with_scores.json',
                '--history', F['fx'] / 'combined_history.json', '--cwd', cwd, '--out', res],
               Path(out) / 's6', out, f's6_{tag}', timeout=900)
    check(res.exists(), 'S6-GOOD', f"{tag}: runner wrote no result (rc {p.returncode}): {p.stderr[-500:]}")
    r = json.loads(res.read_text())
    r['log'] = '\n'.join(r.get('log_lines') or []) + p.stderr
    return r


def gate_step6_same(root, out):
    import numpy as np
    import torch
    sys.path.insert(1, str(REPO / 'tests'))
    import test_e2e_vote_harness as E2E
    import meta_prediction_optimizer_anti_overfit as mpo
    import train_single_trial as tst
    from models.inference_bundle import load_nn_scaler
    import logging
    pin = pinned_module('train_single_trial.py', 'tst_pinned_33f21ea')
    F = E2E.build_fixture(Path(out) / 'e2e')
    X, y, _, _ = mpo.load_survivors_with_features(str(F['fx'] / 'survivors_with_scores.json'))
    sidecar = json.loads((F['models']['nn'] / 'best_model.meta.json').read_text())
    params = {"hidden_layers": [16, 8], "dropout": 0.1, "epochs": 20, "learning_rate": 0.01, "batch_size": 16}

    def make(name, mod, edit=None, **kw):
        d = F['fx'] / f'models_s6_{name}'
        d.mkdir()
        torch.manual_seed(20261123)
        np.random.seed(20261123)
        mod.train_neural_net(X[:30], y[:30], X[30:], y[30:], dict(params), save_path=str(d / 'best_model.pth'),
                             normalize_features=True, **kw)
        if edit:
            ck = torch.load(d / 'best_model.pth', map_location='cpu', weights_only=False)
            edit(ck)
            torch.save(ck, d / 'best_model.pth')
        (d / 'best_model.meta.json').write_text(json.dumps(dict(sidecar, checkpoint_path=str(d / 'best_model.pth')), indent=2))
        return d
    d_pin, d_cur = make('pinned', pin), make('current', tst)
    r_pin_cur = _s6_run(Path(root) / 'prediction_generator.py', root, F, out, 'pinckpt_curpg', d_pin)
    r_cur_cur = _s6_run(Path(root) / 'prediction_generator.py', root, F, out, 'curckpt_curpg', d_cur)
    r_pin_pin = _s6_run(pinned_root() / 'prediction_generator.py', pinned_root(), F, out, 'pinckpt_pinpg', d_pin)
    for tag, r in (('pinckpt_curpg', r_pin_cur), ('curckpt_curpg', r_cur_cur), ('pinckpt_pinpg', r_pin_pin)):
        check(r['rc'] == 0 and r['result'] and r['result'].get('predictions'), 'S6-GOOD', f"{tag}: rc {r['rc']}")
    # [hash policy B6, s58h] Step 6 under test appends one {file, hash, required, role} entry per file it
    # read to agent_metadata.inputs (after the two legacy entries); 33f21ea's Step 6 does not. Checked here
    # (roles in order, keys, hash = sha256 of that file), then set aside so the pool/score comparison stands.
    for tag, r, md in (('pinckpt_curpg', r_pin_cur, d_pin), ('curckpt_curpg', r_cur_cur, d_cur)):
        inp = r['result']['agent_metadata']['inputs']
        want = [('survivors_forward', F['fx'] / 'survivors_with_scores.json'),
                ('lottery_history', F['fx'] / 'combined_history.json'),
                ('model_sidecar', md / 'best_model.meta.json'), ('model_checkpoint', md / 'best_model.pth')]
        tail = inp[2:]
        check([e.get('role') for e in tail] == [w[0] for w in want], 'S6-GOOD',
              f"{tag}: appended input roles {[e.get('role') for e in tail]}")
        for e, (role, fp) in zip(tail, want):
            check(set(e) == {'file', 'hash', 'required', 'role'} and e['hash'] == 'sha256:' + sha256_file(fp),
                  'S6-GOOD', f"{tag}: {role} entry {e}")
        r['result']['agent_metadata']['inputs'] = inp[:2]
    a, b, c = (stable(r['result']) for r in (r_pin_cur, r_cur_cur, r_pin_pin))
    check(a == b, 'S6-GOOD', f"current trainer's checkpoint gives another pool/scores: {[k for k in a if a.get(k) != b.get(k)]}")
    check(a == c, 'S6-GOOD', f"pinned Step 6 differs on the pinned checkpoint: {[k for k in a if a.get(k) != c.get(k)]}")
    print(f"S6-GOOD pool {r_cur_cur['result'].get('predictions')[:5]}... identical (synthetic)", flush=True)
    if has_param(tst.train_neural_net, 'scale_guard'):
        d_new = make('value_constant', tst, scale_guard='value_constant')
        r = _s6_run(Path(root) / 'prediction_generator.py', root, F, out, 'newckpt', d_new)
        nc = load_nn_scaler(str(d_new / 'best_model.pth'), logging.getLogger('s6t'))
        check(r['rc'] == 0 and 'REFUSED' not in r['log'] and nc.get('n_clamped') == 0, 'S6-NEWCKPT',
              f"value_constant checkpoint: rc {r['rc']} n_clamped {nc.get('n_clamped')}")
        print("S6-NEWCKPT value_constant checkpoint loads, 0 clamps", flush=True)
    else:
        print("S6-NEWCKPT not applicable (no scale_guard parameter yet)", flush=True)

    def tiny(ck):
        s = np.asarray(ck['scaler_scale']).copy()
        s[1] = 1e-13
        ck['scaler_scale'] = s
    d_tiny = make('tiny', tst, edit=tiny)
    for tag, pg, rr in (('tiny_curpg', Path(root) / 'prediction_generator.py', root),
                        ('tiny_pinpg', pinned_root() / 'prediction_generator.py', pinned_root())):
        r = _s6_run(pg, rr, F, out, tag, d_tiny)
        check(r['rc'] == 4 and 'STEP 6 REFUSED' in r['log'] and r['result'] is None, 'S6-REFUSED',
              f"{tag}: stored scale 1e-13 not refused (rc {r['rc']})")
    print("S6-REFUSED stored scale below 1e-12 refused (exit 4) by current and pinned Step 6", flush=True)


# ---------------------------------------------------------------------------
# G-NO-SIDE-WRITES
# ---------------------------------------------------------------------------

WRITE_KINDS = {'write', 'os.rename', 'os.replace', 'os.symlink', 'os.link', 'shutil.copyfile', 'shutil.move',
               'os.mkdir', 'os.remove', 'os.rmdir', 'shutil.rmtree', 'os.truncate'}


def audit_violations(log, allowed_prefixes, allowed_files, allowed_mkdirs=()):
    """Real writes outside the allowed set. 'os.mkdir_exists' (a mkdir on a folder that already existed,
    logged by the hook before the call) is not a write. allowed_mkdirs: exact folders whose CREATION is
    allowed (the fold root and its parents up to the project folder, which hold the run folder); a file
    written into one of them is still a violation."""
    bad = []
    for pid, kind, what in read_jsonl(log):
        if kind not in WRITE_KINDS or not isinstance(what, str):
            continue
        if what in allowed_files or what.startswith(('/dev/', '/proc/')):
            continue
        if kind == 'os.mkdir' and what in allowed_mkdirs:
            continue
        if any(what == p or what.startswith(p + os.sep) for p in allowed_prefixes):
            continue
        bad.append((pid, kind, what))
    return bad


def git_status(root):
    p = subprocess.run(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=all'],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return None
    return sorted(l for l in p.stdout.splitlines() if not l[3:].startswith('data/'))


def top_entries(root):
    r = Path(root)
    return sorted([p.name for p in r.iterdir()] + [f"models/{p.name}" for p in (r / 'models').rglob('*')])


def gate_no_side_writes(root, out):
    need_nn(root)
    import selfplay_orchestrator as so
    need('fold_work_root' in cfg_fields(so.SelfplayConfig), "SelfplayConfig.fold_work_root")
    out = Path(out)
    proj, scratch = out / 'proj', out / 'scratch'
    for d in ('tmp', 'cache', 'torch', 'mpl'):
        (scratch / d).mkdir(parents=True, exist_ok=True)
    proj.mkdir(parents=True, exist_ok=True)
    write_rows(proj / 'survivors.json', survivor_rows('s121', n=150))
    scratch_policy(proj)
    (proj / 'cfg.json').write_text(json.dumps({'max_episodes': 1, 'min_fitness_threshold': -1.0, 'k_folds': 3,
                                               'emit_candidates': True, 'policy_conditioned': True}))
    git0, top0 = git_status(root), top_entries(root)
    audit = out / 'audit.jsonl'
    env = child_env(out, extra={'TFM_T_AUDIT': str(audit), 'TFM_T_ORIGIN': str(out / 'origins.jsonl'),
                                'TMPDIR': str(scratch / 'tmp'), 'XDG_CACHE_HOME': str(scratch / 'cache'),
                                'TORCH_HOME': str(scratch / 'torch'), 'MPLCONFIGDIR': str(scratch / 'mpl')})
    p = orch_cli(root, proj, out, 'nsw', ['--config', 'cfg.json', '--survivors', 'survivors.json', '--run-id', 'nsw',
                                          '--model-types', 'neural_net', '--n-jobs', str(N_JOBS),
                                          '--episode-record', 'record.json'] + nn_cli_args(root, epochs=15)
                 + work_root_args(root, 'runs'), env=env)
    check(p.returncode == 0, 'NSW-RUN', f"orchestrator exit {p.returncode}: {p.stderr[-800:]}")
    runs = sorted(d for d in (proj / 'runs').iterdir() if d.is_dir()) if (proj / 'runs').exists() else []
    check(len(runs) == 1, 'NSW-RUN', f"expected one run folder under {proj / 'runs'}, got {runs}")
    sub = runs[0].resolve()
    # design line 160: a relative --episode-record goes under the run folder
    check((sub / 'record.json').is_file() and not (proj / 'record.json').exists(), 'NSW-RUN',
          f"relative --episode-record not written under the run folder {sub}")
    allowed_prefixes = [str(sub), str((proj / 'telemetry').resolve()), str((proj / 'policy_history').resolve())]
    allowed_files = {str((proj / f).resolve()) for f in ('learned_policy_candidate.json', 'learned_policy_candidate.tmp')}
    allowed_files |= {str(audit), str(out / 'origins.jsonl')}
    # creating the fold root (proj/runs) is allowed; it holds the run folder. Exact paths, so a sibling
    # run folder is still caught.
    allowed_mkdirs = {str(p) for p in sub.parents if p == proj.resolve() or proj.resolve() in p.parents}
    bad = audit_violations(audit, allowed_prefixes, allowed_files, allowed_mkdirs)
    check(not bad, 'NSW-OUTSIDE', f"{len(bad)} writes outside the run subtree {sub}: {bad[:6]}")
    left = [str(x) for x in scratch.rglob('*') if x.is_file()]
    check(not left, 'NSW-SCRATCH', f"files left in scratch temp/cache dirs: {left[:6]}")
    check(git_status(root) == git0 and top_entries(root) == top0, 'NSW-CODE-ROOT',
          "the code root changed (new top-level entry, models/ entry or git status line)")
    written = [w for _, k, w in read_jsonl(audit) if k in WRITE_KINDS and isinstance(w, str)]
    diag = [w for w in written if 'diagnostics' in Path(w).name or 'diagnostics_outputs' in w]
    check(not diag and not [x for x in sub.rglob('*diagnostics*')], 'NSW-NO-DIAG',
          f"a Chapter 14 report was written (even inside the run subtree): {diag[:4]}")
    w3 = [w for w in written if re.search(r'(binding|pending|w3_)', Path(w).name, re.I)]
    check(not w3, 'NSW-NO-W3', f"W3 staging or binding written: {w3[:4]}")
    # negative control: a write into a sibling run folder must be detected by the same check
    sib = proj / 'runs' / 'sibling_run' / 'x.txt'
    run_py(['-c', f"import os; os.makedirs({str(sib.parent)!r}, exist_ok=True); open({str(sib)!r}, 'w').write('x')"],
           proj, out, 'nsw_negative', env=env)
    bad2 = audit_violations(audit, allowed_prefixes, allowed_files, allowed_mkdirs)
    check(any(w == str(sib.resolve()) for _, _, w in bad2), 'NSW-SIBLING-NEG',
          f"the sibling-run write was not detected: {bad2[:4]}")
    check(any(k == 'os.mkdir' and w == str(sib.parent.resolve()) for _, k, w in bad2), 'NSW-SIBLING-NEG',
          f"the sibling-run folder creation was not detected: {bad2[:4]}")
    print(f"NSW ok: {len(written)} audited writes, all inside {sub} or declared outputs; sibling write detected",
          flush=True)


# ---------------------------------------------------------------------------
# NN gates
# ---------------------------------------------------------------------------

def _verify_off(m):
    need(hasattr(m, '_verify_nn_fold'), "inner_episode_trainer._verify_nn_fold (internal name)")
    real = m._verify_nn_fold
    m._verify_nn_fold = lambda *a, **k: {'verification': 'skipped by gate'}
    return real


def gate_nn_norm(root, out):
    import numpy as np
    need_nn(root)
    m = iet()
    real = _verify_off(m)
    try:
        for kind in ('s121', 'large'):
            X, y, names = fixture_xy(kind)
            r = m.InnerEpisodeTrainer(nn_cfg(Path(out) / kind)).train(X, y, names, 'neural_net')
            check(r.success, 'NORM-SCALE', f"{kind}: NN failed: {r.error}")
            rec = fold_records(r)[0]
            tr, va = all_folds(X, y)[0]
            with np.load(fold_dir(rec) / 'preds.npz') as pz:
                val_pred = pz['val_pred']
            sd = float(np.std(y[tr]))
            mean_err = abs(float(np.mean(val_pred)) - float(np.mean(y[va])))
            spread = float(np.std(val_pred)) / float(np.std(y[va]))
            print(f"NORM-SCALE {kind}: mean_err/std={mean_err / sd:.4f} spread_ratio={spread:.4f}", flush=True)
            check(mean_err <= 0.5 * sd, 'NORM-SCALE', f"{kind}: |mean(pred)-mean(y)| {mean_err:.6g} > 0.5 std")
            check(0.1 <= spread <= 2.0, 'NORM-SCALE', f"{kind}: std(pred)/std(y) = {spread:.4g}")
    finally:
        m._verify_nn_fold = real


def _wrapper_preds(ckpt, Xs):
    import numpy as np
    from models.wrappers.neural_net_wrapper import NeuralNetWrapper
    w = NeuralNetWrapper.load(str(ckpt), device='cpu')
    return w, np.asarray(w.predict(np.asarray(Xs, dtype=np.float32)), dtype=np.float64).reshape(-1)


def gate_nn_verify(root, out):
    import numpy as np
    need_nn(root)
    m = iet()
    X, y, names = fixture_xy('s121')
    cfg = nn_cfg(out)
    r = m.InnerEpisodeTrainer(cfg).train(X, y, names, 'neural_net')
    check(r.success, 'VFY-SUCCESS', f"NN failed: {r.error}")
    folds = fold_records(r)
    check(len(folds) == cfg.k_folds, 'VFY-YSTATS', f"{len(folds)} fold records")
    import torch
    from utils.nn_feature_scaler import transform
    for rec, (tr, va) in zip(folds, all_folds(X, y, cfg.k_folds, cfg.random_state)):
        t = rec['train_single_trial']
        check(np.isclose(t['y_mean'], np.mean(y[tr]), rtol=1e-9, atol=0)
              and np.isclose(t['y_std'], np.std(y[tr]), rtol=1e-9, atol=0), 'VFY-YSTATS',
              f"fold {rec.get('fold_index')}: recorded {t['y_mean']}/{t['y_std']}")
        for key, want in (('normalize_features', True), ('use_leaky_relu', True), ('scaler_shape', [X.shape[1]]),
                          ('checkpoint_validated', True), ('model_type', 'neural_net')):
            check(t.get(key) == want, 'VFY-FIELDS', f"{key}={t.get(key)!r}, want {want!r}")
        v = rec.get('verification') or {}
        check(v.get('metric_cross_check') == 'pass', 'VFY-FIELDS', f"no metric cross-check: {v}")
        check(first_key(v, CLAMP_KEYS, first_key(rec, CLAMP_KEYS)) == 0, 'VFY-FIELDS', f"clamp count not 0: {v}")
        opts = rec.get('nn_options') or {}
        for key, want in (('batch_mode', 'auto'), ('normalize_features', True), ('use_leaky_relu', True),
                          ('scale_guard', 'value_constant'), ('near_constant_rel_spread', None)):
            check(key in opts and opts[key] == want, 'VFY-PARAMS', f"nn_options {key}={opts.get(key, '<absent>')!r}")
        check('seed' in opts and opts['seed'] is not None and ('dropout_override' in opts or 'dropout' in opts)
              and 'params' in opts, 'VFY-PARAMS', f"seed/dropout_override/params not recorded: {sorted(opts)}")
        check(t.get('train_input_sha256') and t.get('val_input_sha256'), 'VFY-HASHES',
              "train and validation input hashes not recorded")
        wd = fold_dir(rec)
        cks = sorted(wd.glob('*.pth'))
        check(len(cks) == 1, 'VFY-WRAPPER', f"fold checkpoint not kept in {wd}: {cks}")
        ck = torch.load(cks[0], map_location='cpu', weights_only=False)
        Xs_va = transform(X[va], np.asarray(ck['scaler_mean']), np.asarray(ck['scaler_scale']))
        w, pred = _wrapper_preds(cks[0], Xs_va)
        sd = float(np.std(y[tr]))
        check(np.isfinite(w._y_mean) and np.isfinite(w._y_std) and w._y_std > 0
              and np.isclose(w._y_mean, np.mean(y[tr]), rtol=1e-6) and np.isclose(w._y_std, sd if sd >= 1e-8 else 1.0, rtol=1e-6),
              'VFY-WRAPPER', f"loaded wrapper y_mean/y_std {w._y_mean}/{w._y_std}")
        with np.load(wd / 'preds.npz') as pz:
            vp = pz['val_pred']
        check(vp.shape == (len(va),) and np.isfinite(vp).all() and np.allclose(vp, pred, rtol=1e-5, atol=1e-9),
              'VFY-PERROW', f"fold {rec.get('fold_index')}: worker val predictions differ per row from the "
              f"checkpoint's forward pass (max diff {np.max(np.abs(vp - pred)) if vp.shape == pred.shape else 'shape'})")
    print(f"VFY val_r2={r.metrics.val_r2:.4f} fitness={r.metrics.fitness:.4f} (synthetic)", flush=True)


def _tampered_train(m, out, tag, tamper, model_types=('neural_net',)):
    X, y, names = fixture_xy('s121', n=200)
    cfg = nn_cfg(Path(out) / tag, model_types=list(model_types))
    os.environ['TFM_T_TAMPER'] = tamper
    try:
        best, allr = m.InnerEpisodeTrainer(cfg).train_best(X, y, names)
    finally:
        os.environ.pop('TFM_T_TAMPER', None)
    return best, allr


def _tamper_hits(out, tag, mode):
    n = 0
    for f in (Path(out) / tag).rglob('*'):
        if f.is_file() and f.suffix not in ('.npz', '.pth') and f.stat().st_size < 50_000_000:
            try:
                n += f.read_text(errors='replace').count(f'TAMPER_HIT {mode}')
            except Exception:
                pass
    return n


def gate_nn_verify_neg(root, out):
    need_nn(root)
    m = iet()
    for mode, gid in (('colswap', 'VNEG-COLSWAP'), ('rowperm', 'VNEG-ROWPERM'), ('scaler', 'VNEG-SCALER'),
                      ('ystat', 'VNEG-YSTAT'), ('clamp1', 'VNEG-CLAMP')):
        best, allr = _tampered_train(m, out, mode, mode, model_types=('lightgbm', 'neural_net'))
        nn = allr['neural_net']
        check(_tamper_hits(out, mode, mode) > 0, 'VNEG-REACH',
              f"{mode}: the tamper never fired in the fold child (worker does not use the production reader?)")
        check((not nn.success) and 'NN-VERIFY' in str(nn.error), gid, f"{mode}: NN-VERIFY passed (success={nn.success})")
        check(best is not None and best.model_type == 'lightgbm' and best.success, 'VNEG-EXCLUDE',
              f"{mode}: selection did not exclude the failed NN: best={getattr(best, 'model_type', None)}")
        print(f"VNEG {mode}: failed closed: {str(nn.error)[:120]}", flush=True)
    # episode level: the comparison is marked incomplete, the cause kept
    out = Path(out)
    write_rows(out / 'ep' / 'survivors.json', survivor_rows('s121', n=150))
    env = child_env(out, tamper='clamp1')
    p = orch_cli(root, out / 'ep', out, 'vneg_episode',
                 ['--config', 'missing.json', '--survivors', 'survivors.json', '--single-episode', '--no-emit-candidate',
                  '--n-jobs', str(N_JOBS), '--model-types', 'lightgbm,neural_net',
                  '--episode-record', str(out / 'ep' / 'record.json')]  # absolute: a relative one goes under the run folder
                 + nn_cli_args(root, epochs=10) + work_root_args(root, 'runs'), env=env)
    check(p.returncode == 0 and (out / 'ep' / 'record.json').exists(), 'VNEG-INCOMPLETE',
          f"episode with a failing NN did not finish: rc {p.returncode} {p.stderr[-600:]}")
    rec = json.loads((out / 'ep' / 'record.json').read_text())
    marks = list(find_json_key(rec, lambda k, v: ('complete' in str(k).lower() and v is False)
                               or (isinstance(v, str) and v.lower() == 'incomplete')))
    causes = list(find_json_key(rec, lambda k, v: isinstance(v, str) and 'NN-VERIFY' in v))
    check(marks and causes, 'VNEG-INCOMPLETE', f"no incomplete mark {marks[:2]} or no recorded cause {causes[:1]}")
    print(f"VNEG-INCOMPLETE marked at {marks[0][0]}/{marks[0][1]}; cause kept", flush=True)


def gate_nn_r2_edge(root, out):
    import numpy as np
    need_nn(root)
    m = iet()
    for kind, n, gid in (('consty', 120, 'R2-CONST'), ('s121', 5, 'R2-TINY')):
        X, y, names = fixture_xy(kind, n=n)
        cfg = nn_cfg(Path(out) / kind, model_types=['lightgbm', 'neural_net'], nn_options={'params': {'epochs': 5}})
        try:
            best, allr = m.InnerEpisodeTrainer(cfg).train_best(X, y, names)
        except Exception as e:
            raise GateFail(gid, f"{kind} n={n}: train_best raised {type(e).__name__}: {e}")
        nn = allr['neural_net']
        if nn.success:
            mt = nn.metrics
            check(all(np.isfinite(v) for v in (mt.val_r2, mt.val_mse, mt.fitness)), gid,
                  f"{kind}: non-finite NN metrics r2={mt.val_r2} fitness={mt.fitness}")
        else:
            check(nn.error and str(nn.error).strip(), gid, f"{kind}: NN failed without a recorded cause")
        if best is not None and best.success and best.metrics:
            check(np.isfinite(best.metrics.fitness), gid, f"{kind}: selected fitness {best.metrics.fitness}")
        print(f"{gid} {kind} n={n}: nn success={nn.success} error={str(nn.error)[:100]}", flush=True)


def gate_orig_scale(root, out):
    import numpy as np
    need_nn(root)
    m = iet()
    X, y, names = fixture_xy('large')
    var_y = float(np.var(y))
    real = _verify_off(m)
    try:
        r = m.InnerEpisodeTrainer(nn_cfg(Path(out) / 'p1')).train(X, y, names, 'neural_net')
    finally:
        m._verify_nn_fold = real
    check(r.success, 'ORIG-MAGNITUDE', f"NN failed: {r.error}")
    ratio = r.metrics.val_mse / var_y
    print(f"ORIG-MAGNITUDE val_mse/var(y)={ratio:.4g}", flush=True)
    check(1e-3 <= ratio <= 10.0, 'ORIG-MAGNITUDE', f"val_mse/var(y) = {ratio:.3g}: not on the original scale")
    for rec, (tr, va) in zip(fold_records(r), all_folds(X, y)):
        with np.load(fold_dir(rec) / 'preds.npz') as p:
            val_mse = float(np.mean((p['val_pred'] - y[va]) ** 2))
        tm = rec['train_single_trial']['val_mse']
        check(np.isclose(val_mse, tm, rtol=1e-3), 'ORIG-RECOMPUTE', f"recomputed {val_mse} != train_single_trial {tm}")


def gate_zero_scale(root, out):
    need_nn(root)
    m = iet()
    X, y, names = fixture_xy('constcol')
    r = m.InnerEpisodeTrainer(nn_cfg(Path(out) / 'col')).train(X, y, names, 'neural_net')
    import numpy as np
    check(r.success and np.isfinite(r.metrics.val_mse), 'ZERO-SUCCESS', f"constant column: {r.error}")
    X, y, names = fixture_xy('consty')
    r = m.InnerEpisodeTrainer(nn_cfg(Path(out) / 'y')).train(X, y, names, 'neural_net')
    recs = fold_records(r)
    check(recs and all(rec['train_single_trial']['y_std'] == 1.0 for rec in recs), 'ZERO-YGUARD',
          f"constant target: success={r.success} error={r.error} y_std={[x['train_single_trial'].get('y_std') for x in recs]}")


def gate_isolation(root, out):
    need_nn(root)
    out = Path(out)
    write_rows(out / 'iso' / 'survivors.json', survivor_rows('s121', n=150))
    origins = out / 'iso_origins.jsonl'
    p = orch_cli(root, out / 'iso', out, 'iso',
                 ['--config', 'missing.json', '--survivors', 'survivors.json', '--single-episode', '--no-emit-candidate',
                  '--n-jobs', str(N_JOBS), '--model-types', 'lightgbm,neural_net',
                  '--episode-record', str(out / 'iso' / 'record.json')]  # absolute (design line 160)
                 + nn_cli_args(root, epochs=10) + work_root_args(root, 'runs'),
                 env=child_env(out, extra={'TFM_T_ORIGIN': str(origins)}))
    check(p.returncode == 0, 'ISO-RC', f"exit {p.returncode}: {p.stderr[-800:]}")
    recs = read_jsonl(origins)
    parent = [r for r in recs if any('selfplay_orchestrator.py' in a for a in r['argv'])]
    check(len(parent) == 1, 'ISO-NO-TORCH', f"parent origin record missing: {len(parent)}")
    check(not parent[0]['torch_loaded'], 'ISO-NO-TORCH', "torch is loaded in the orchestrator process")
    check(not parent[0]['cuda_libs'], 'ISO-NO-CUDA', f"CUDA libraries mapped in the parent: {parent[0]['cuda_libs']}")
    workers = [r for r in recs if any('selfplay_fold_worker' in a for a in r['argv'])]
    check(len(workers) >= 3 and all(w['pid'] != parent[0]['pid'] for w in workers), 'ISO-WORKER',
          f"{len(workers)} worker processes")
    rec = json.loads((out / 'iso' / 'record.json').read_text())
    folds = list(find_json_key(rec, lambda k, v: k == 'worker_pid'))
    check(folds and all(v != parent[0]['pid'] for _, _, v in folds), 'ISO-WORKER', "fold records lack worker pids")
    print(f"ISO ok: parent pid {parent[0]['pid']} no torch, no CUDA lib; {len(workers)} worker processes", flush=True)


def gate_selectable(root, out):
    need_nn(root, gid='SEL-RC')
    m = iet()
    import selfplay_orchestrator as so
    try:
        m.InnerEpisodeTrainer(m.TrainerConfig(model_types=['random_forest']))
        raise GateFail('SEL-RF', "random_forest accepted")
    except ValueError:
        pass
    out = Path(out)
    write_rows(out / 'survivors.json', survivor_rows('s121', n=200))
    prof = 'input_profile' in cfg_fields(so.SelfplayConfig)
    extra = ['--input-profile', 'step5'] if prof else []
    p = orch_cli(root, out, out, 'cli', ['--config', 'missing.json', '--survivors', 'survivors.json',
                                         '--single-episode', '--no-emit-candidate', '--n-jobs', str(N_JOBS),
                                         '--model-types', 'lightgbm,xgboost,catboost,neural_net',
                                         '--episode-record', str(out / 'record_cli.json')] + extra
                 + nn_cli_args(root) + work_root_args(root, 'runs'))
    check(p.returncode == 0, 'SEL-RC', f"exit {p.returncode}: {p.stderr[-1500:]}")
    rec = json.loads((out / 'record_cli.json').read_text())
    models = rec['episodes'][0]['inner_run_record']['models']
    check(sorted(models) == sorted(TRIO + ['neural_net']) and all(r['success'] for r in models.values()),
          'SEL-MODELS', f"{ {k: (v['success'], v['error']) for k, v in models.items()} }")
    nn = models['neural_net']
    check(len(nn['model_details']['folds']) == rec['config']['k_folds'], 'SEL-NN-RECORD', "NN fold records incomplete")
    fit = {}
    for name, r in models.items():
        pm = m.ProxyMetrics(**{k: v for k, v in r['metrics'].items() if k != 'top_features'})
        fit[name] = pm.fitness
    ep = rec['episodes'][0]
    best = max(fit, key=fit.get)
    check(ep['model_type'] == best and abs(ep['fitness'] - fit[best]) < 1e-12, 'SEL-COMPARABLE',
          f"episode best {ep['model_type']}/{ep['fitness']} != recomputed {best}/{fit[best]}")
    shapes = {(r['metrics']['n_samples'], r['metrics']['n_features']) for r in models.values()}
    check(len(shapes) == 1, 'SEL-SAME-XY', f"models saw different X shapes: {shapes}")
    n_samples = shapes.pop()[0]
    for f in nn['model_details']['folds']:
        check(f.get('n_train', 0) + f.get('n_val', 0) == n_samples, 'SEL-SAME-XY', f"NN fold rows {f.get('n_train')}+{f.get('n_val')}")
    if prof:
        hits = list(find_json_key(rec, lambda k, v: k == 'input_profile' and v == 'step5'))
        tgt = list(find_json_key(rec, lambda k, v: isinstance(v, str) and v == 'holdout_quality'))
        sch = list(find_json_key(rec, lambda k, v: isinstance(v, list) and v and all(isinstance(x, str) for x in v)
                                 and 'f00' in v and not set(v) & set(STEP5_EXCLUDED)))
        check(hits and tgt and sch, 'SEL-PROFILE-RECORD',
              f"episode record lacks the effective profile/target/schema: {bool(hits)} {bool(tgt)} {bool(sch)}")
    print(f"SEL ok: best={ep['model_type']} fitness={ep['fitness']:.4f} (synthetic); profile recorded={prof}", flush=True)


# ---------------------------------------------------------------------------
# scale guard gates
# ---------------------------------------------------------------------------

def _need_scaler(root):
    need((Path(root) / 'utils' / 'nn_feature_scaler.py').is_file(), "utils/nn_feature_scaler.py")


def _step6_load(ckpt):
    import logging
    from models.inference_bundle import load_nn_scaler
    return load_nn_scaler(str(ckpt), logging.getLogger('selfplay-nn-test'))


def gate_scale_const(root, out):
    import numpy as np
    import torch
    _need_scaler(root)
    from utils import nn_feature_scaler as nfs
    X, y, _ = fixture_xy('tinystd')
    X_tr, _, X_va, _ = first_fold(X, y)
    leg = X_tr.std(axis=0).astype(np.float32)
    n_resid = int(((leg != 0) & (leg < 1e-12))[TINYSTD_CONST_COLS].sum())
    check(n_resid >= 3, 'CONST-FIXTURE', f"only {n_resid} constant columns have residue std")
    mean, scale, rec = nfs.fit_feature_scaler(X_tr)
    for c, v in zip(TINYSTD_CONST_COLS, TINYSTD_CONSTANTS):
        check(scale[c] == np.float32(1.0) and mean[c] == np.float32(v), 'CONST-SCALE', f"col {c}: {mean[c]!r}/{scale[c]!r}")
    check(rec['n_constant_columns'] == len(TINYSTD_CONSTANTS), 'CONST-SCALE', f"record {rec}")
    for part, A in (('train', X_tr), ('val', X_va)):
        Z = nfs.transform(A, mean, scale)
        check(Z.dtype == np.float32 and np.all(Z[:, TINYSTD_CONST_COLS] == 0.0), 'CONST-ZERO', f"{part}: constant cols not 0")
    check(rec['n_near_constant_columns'] == 0 and rec['near_constant_rel_spread'] is None, 'CONST-NEAR', f"{rec}")
    check(scale[TINYSTD_TINY_COL] == 1.0 and bool((scale >= 1e-12).all()), 'CONST-TINY', f"tiny col {scale[TINYSTD_TINY_COL]!r}")
    _, scale_n, rec_n = nfs.fit_feature_scaler(X_tr, near_constant_rel_spread=1e-6)
    check(TINYSTD_NEAR_COL in rec_n['near_constant_columns'] and scale_n[TINYSTD_NEAR_COL] == 1.0, 'CONST-NEAR', f"{rec_n}")
    ck = Path(out) / 'const.pth'
    torch.save({'normalize_features': True, 'scaler_mean': mean, 'scaler_scale': scale}, ck)
    s6 = _step6_load(ck)
    check(s6['normalize_features'] and s6['n_clamped'] == 0 and np.array_equal(s6['scaler_scale'], scale)
          and np.array_equal(s6['scaler_mean'], mean), 'CONST-STEP6', f"Step 6's loader changed the arrays: {s6.get('n_clamped')}")
    print(f"CONST ok: {rec['n_constant_columns']} constant -> 0; Step 6 clamp fires on 0 columns", flush=True)


def gate_scale_ident(root, out):
    import numpy as np
    import torch
    import train_single_trial as tst
    _need_scaler(root)
    need(has_param(tst.train_neural_net, 'scale_guard'), "train_neural_net(scale_guard=...)")
    from utils import nn_feature_scaler as nfs
    torch.set_num_threads(N_JOBS)
    X, y, _ = fixture_xy('tinystd')
    X_tr, y_tr, X_va, y_va = first_fold(X, y)
    _seed(0)
    ck = Path(out) / 'ident.pth'
    r = tst.train_neural_net(X_tr, y_tr, X_va, y_va, {'epochs': NN_EPOCHS}, save_path=str(ck),
                             normalize_features=True, use_leaky_relu=True, scale_guard='value_constant')
    s6 = _step6_load(ck)
    s6_tr = (np.asarray(X_tr, dtype=np.float32) - s6['scaler_mean']) / s6['scaler_scale']
    s6_va = (np.asarray(X_va, dtype=np.float32) - s6['scaler_mean']) / s6['scaler_scale']
    check(r.get('train_input_sha256') == nfs.array_sha256(s6_tr) and r.get('val_input_sha256') == nfs.array_sha256(s6_va),
          'IDENT-TRAIN', "inputs fed in training differ from Step 6's inputs for the same rows")
    c = torch.load(ck, map_location='cpu', weights_only=False)
    check(r.get('scale_guard') == 'value_constant' and c.get('scale_guard') == 'value_constant'
          and r['scaler_record']['n_constant_columns'] == len(TINYSTD_CONSTANTS), 'IDENT-RECORD',
          f"scale_guard={r.get('scale_guard')} ckpt={c.get('scale_guard')}")


def gate_scale_verify(root, out):
    need_nn(root)
    m = iet()
    X, y, names = fixture_xy('tinystd')
    r = m.InnerEpisodeTrainer(nn_cfg(out)).train(X, y, names, 'neural_net')
    check(r.success, 'SVERIFY-SUCCESS', f"NN failed on the tiny-std fixture: {r.error}")
    for rec in fold_records(r):
        v = rec.get('verification') or {}
        check(v.get('scale_guard') == 'value_constant' and v.get('train_inputs_identical_to_step6', True)
              and first_key(v, CLAMP_KEYS) == 0, 'SVERIFY-FIELDS', f"fold {rec.get('fold_index')}: {v}")


def gate_scale_legacy(root, out):
    import numpy as np
    import torch
    import train_single_trial as tst
    need(has_param(tst.train_neural_net, 'scale_guard'), "train_neural_net(scale_guard=...)")
    # one thread: exact pinned-vs-current equality must not depend on load or core count (lead 2026-11-27)
    torch.set_num_threads(1)
    pin = pinned_module('train_single_trial.py', 'tst_pinned_33f21ea')
    for kind in ('constcol', 's121', 'tinystd'):
        X, y, _ = fixture_xy(kind)
        X_tr, y_tr, X_va, y_va = first_fold(X, y)
        ra = _tst_call(pin, X_tr, y_tr, X_va, y_va, Path(out) / f'lp_{kind}.pth')
        rb = _tst_call(tst, X_tr, y_tr, X_va, y_va, Path(out) / f'lc_{kind}.pth', scale_guard='legacy_zero_std')
        ca = torch.load(Path(out) / f'lp_{kind}.pth', map_location='cpu', weights_only=False)
        cb = torch.load(Path(out) / f'lc_{kind}.pth', map_location='cpu', weights_only=False)
        for k in ('train_mse', 'val_mse', 'r2', 'best_iteration', 'y_mean', 'y_std'):
            check(_same_value(ra[k], rb[k]), 'LEGACY-IDENT', f"{kind}: {k} {ra[k]!r} vs {rb[k]!r}")
        check(np.array_equal(ca['scaler_scale'], cb['scaler_scale']) and np.array_equal(ca['scaler_mean'], cb['scaler_mean'])
              and all(torch.equal(ca['state_dict'][t], cb['state_dict'][t]) for t in ca['state_dict']),
              'LEGACY-IDENT', f"{kind}: scaler or weights differ")
        check(rb.get('scale_guard') == 'legacy_zero_std', 'LEGACY-IDENT', f"recorded {rb.get('scale_guard')}")
    for fn in ('train_lightgbm', 'train_xgboost', 'train_catboost', 'train_random_forest'):
        check(inspect.getsource(getattr(pin, fn)) == inspect.getsource(getattr(tst, fn)), 'TST-TREE-SRC', f"{fn} differs")
    if nn_built(root):
        m = iet()
        X, y, names = fixture_xy('tinystd')
        r = m.InnerEpisodeTrainer(nn_cfg(Path(out) / 'reach', nn_options={
            'params': {'epochs': NN_EPOCHS}, 'scale_guard': 'legacy_zero_std'})).train(X, y, names, 'neural_net')
        check((not r.success) and 'NN-VERIFY' in str(r.error), 'LEGACY-REACH',
              f"legacy rule on the tiny-std fixture did not fail NN-VERIFY: {r.error}")
    for flag, want in ((['--scale-guard', 'legacy_zero_std'], 'legacy_zero_std'),
                       (['--scale-guard', 'value_constant'], 'value_constant'), ([], None)):
        p, res, _ = _tst_cli(Path(root) / 'train_single_trial.py', Path(out) / f'cli_{want}', out, f'lcli_{want}', flag)
        check(p.returncode == 0 and res and res.get('scale_guard') == want and (want or 'scale_guard' not in res),
              'LEGACY-CLI', f"CLI {flag}: rc={p.returncode} scale_guard={res.get('scale_guard') if res else None}")


# ---------------------------------------------------------------------------
# G-DEVICE-NN
# ---------------------------------------------------------------------------

FAKE_PY = r'''#!/bin/sh
spec=""; prev=""
for a in "$@"; do [ "$prev" = "--spec" ] && spec="$a"; prev="$a"; done
if [ "${CUDA_VISIBLE_DEVICES+x}" = x ]; then printf 'SET:%s' "$CUDA_VISIBLE_DEVICES"; else printf 'UNSET'; fi > "$TFM_T_MASKFILE"
[ -n "$spec" ] && cp "$spec" "$TFM_T_MASKFILE.spec.json"
env > "$TFM_T_MASKFILE.env"
exit 3
'''


class _SubprocessProxy(types.ModuleType):
    """Stands in for the subprocess module inside inner_episode_trainer: records env, never execs."""

    def __init__(self, real, maskfile):
        super().__init__('subprocess_proxy')
        self._real, self._maskfile = real, maskfile

    def __getattr__(self, k):
        return getattr(self._real, k)

    def _rec(self, args, kw):
        env = kw.get('env') or os.environ
        Path(self._maskfile).write_text(f"SET:{env['CUDA_VISIBLE_DEVICES']}" if 'CUDA_VISIBLE_DEVICES' in env else 'UNSET')
        Path(f"{self._maskfile}.env").write_text(''.join(f"{k}={v}\n" for k, v in env.items()))
        a = list(args[0]) if args else list(kw.get('args', []))
        if '--spec' in a:
            shutil.copy(a[a.index('--spec') + 1], f"{self._maskfile}.spec.json")
        raise RuntimeError('spawn intercepted by test')

    def run(self, *args, **kw):
        self._rec(args, kw)

    def Popen(self, *args, **kw):
        self._rec(args, kw)


def _probe_spawn(m, out, case, mask):
    out = Path(out) / f'mask_{case}'
    out.mkdir(parents=True, exist_ok=True)
    maskfile = out / 'mask.txt'
    saved = os.environ.get('CUDA_VISIBLE_DEVICES')
    if mask is None:
        os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = mask
    os.environ['TFM_T_MASKFILE'] = str(maskfile)
    X, y, names = fixture_xy('s121', n=60)
    proxy = None
    try:
        if 'python_executable' in cfg_fields(m.TrainerConfig):
            fake = out / 'fake_python.sh'
            fake.write_text(FAKE_PY)
            fake.chmod(0o755)
            cfg = nn_cfg(out, python_executable=str(fake))
            how = 'fake executable'
        else:
            proxy = _SubprocessProxy(m.subprocess, maskfile)
            m.subprocess = proxy
            cfg = nn_cfg(out)
            how = 'intercepted subprocess.run'
        try:
            m.InnerEpisodeTrainer(cfg).train(X, y, names, 'neural_net')
        except Exception:
            pass
    finally:
        if proxy is not None:
            m.subprocess = proxy._real
        os.environ.pop('TFM_T_MASKFILE', None)
        os.environ['CUDA_VISIBLE_DEVICES'] = '' if saved is None else saved
    got = maskfile.read_text() if maskfile.exists() else None
    spec = json.loads(Path(f"{maskfile}.spec.json").read_text()) if Path(f"{maskfile}.spec.json").exists() else None
    return got, spec, how


_MASK_ENTRY = re.compile(r'^(?:\d+|GPU-.+|MIG-.+)$')


def cuda_allowed(mask):
    """The cards a CUDA_VISIBLE_DEVICES value allows, parsed as CUDA does (lead ruling F3): None = unset (all
    cards); else the entries (spaces stripped) before the first one that is not a non-negative integer or a
    GPU-/MIG- id. [] = no card."""
    if mask is None:
        return None
    out = []
    for e in mask.split(','):
        e = e.strip()
        if not _MASK_ENTRY.match(e):
            break
        out.append(e)
    return out


def mask_verdict(base, dev, child, raised):
    """None when the child's mask obeys the rule for caller mask `base` and device `dev`, else the reason.
    child: the child's CUDA_VISIBLE_DEVICES (None = unset); raised: the helper raised ValueError."""
    allowed = cuda_allowed(base)
    if dev == 'cpu':
        if raised:
            return "processor request refused"
        return None if (child is not None and cuda_allowed(child) == []) else f"processor request: child mask {child!r} allows a card"
    n = int(dev.split(':')[1])
    if allowed is None:      # unset: all cards allowed; the child may stay unset or see 'N'
        if raised:
            return "unset mask refused"
        return None if child is None or cuda_allowed(child)[:1] == [str(n)] else f"unset mask: child got {child!r}, want unset or {str(n)!r}"
    if not allowed:          # no card in the caller's set: no card in the child, or a refusal
        if raised:
            return None
        if base.strip() == '' and child != base:
            return f"'' must stay '' (child got {child!r})"
        return None if child is not None and cuda_allowed(child) == [] else f"caller allows no card, child got {child!r}"
    if n >= len(allowed):    # out of range: refusal (or no card), never another card
        if raised:
            return None
        return None if child is not None and cuda_allowed(child) == [] else f"{dev} out of range of {allowed}, child got {child!r}"
    if raised:
        return f"{dev} within the allowed set {allowed} refused"
    got = cuda_allowed(child) if child is not None else None
    if not got or got[0] != allowed[n] or not set(got) <= set(allowed):
        return f"{dev} with caller mask {base!r}: child got {child!r}, want entry {n} ({allowed[n]!r}) first, within {allowed}"
    return None


def helper_mask(m, base, dev):
    env0 = {} if base is None else {'CUDA_VISIBLE_DEVICES': base}
    try:
        env, _ = m.subprocess_env_for_device(dev, 3, base_env=dict(env0))
    except ValueError:
        return None, True
    return env.get('CUDA_VISIBLE_DEVICES'), False


def gate_device_nn(root, out):
    need_nn(root)
    m = iet()
    if hasattr(m, 'subprocess_env_for_device'):
        for mask in (None, '', '1', FAKE_UUID):
            for dev in ('cuda:0', 'cpu'):
                try:
                    child, raised = helper_mask(m, mask, dev)
                except TypeError as e:
                    raise GateFail('DEVN-HELPER', f"subprocess_env_for_device({dev!r}) refused: {e}")
                why = mask_verdict(mask, dev, child, raised)
                check(why is None, 'DEVN-HELPER', f"{dev} with mask {mask!r}: {why}")
    else:
        print("DEVN-HELPER subprocess_env_for_device absent; spawn checks only", flush=True)
    for case, mask in (('unset', None), ('empty', ''), ('one', '1'), ('uuid', FAKE_UUID)):
        got, spec, how = _probe_spawn(m, out, case, mask)
        inh = 'UNSET' if mask is None else f'SET:{mask}'
        print(f"DEVN spawn mask {case}: inherited {inh} child saw {got} ({how})", flush=True)
        check(got is not None, 'DEVN-NO-OVERWRITE', f"mask {case}: no spawn recorded")
        child = None if got == 'UNSET' else got[4:]
        why = mask_verdict(mask, 'cuda:0', child, False)
        check(why is None, 'DEVN-NO-OVERWRITE', f"mask {case}: inherited {inh}, {why}")
        if spec is not None:
            req = str(first_key(spec, DEV_REQ_KEYS, ''))
            check(req.startswith('cuda') or req in ('gpu', 'auto', 'card'), 'DEVN-CARD-FIRST',
                  f"neural_net requested device {req!r}: the card is not asked first")
    tc = m.TrainerConfig(model_types=TRIO + ['neural_net'])
    if hasattr(m, 'resolve_model_device'):
        check(all(m.resolve_model_device(tc, t) == 'cpu' for t in TRIO), 'DEVN-TREES-CPU', "a tree defaults to a card")
    X, y, names = fixture_xy('s121', n=150)
    r = m.InnerEpisodeTrainer(nn_cfg(Path(out) / 'fallback', n_jobs=3)).train(X, y, names, 'neural_net')
    check(r.success, 'DEVN-CPU-FALLBACK', f"no card visible: NN failed: {r.error}")
    for rec in fold_records(r):
        act, why, thr = first_key(rec, DEV_ACT_KEYS), first_key(rec, DEV_REASON_KEYS), first_key(rec, DEV_THREAD_KEYS)
        req = str(first_key(rec, DEV_REQ_KEYS, ''))
        check(str(act).startswith('cpu') and why and thr == 3 and (req.startswith('cuda') or req in ('gpu', 'auto', 'card')),
              'DEVN-CPU-FALLBACK', f"fold record requested={req!r} actual={act!r} reason={why!r} threads={thr!r}")
    os.environ['TFM_T_TAMPER'] = 'fakecuda'
    try:
        r = m.InnerEpisodeTrainer(nn_cfg(Path(out) / 'cardfail')).train(X, y, names, 'neural_net')
    finally:
        os.environ.pop('TFM_T_TAMPER', None)
    check(_tamper_hits(out, 'cardfail', 'fakecuda') > 0, 'DEVN-CARD-FAIL', "the fake card never reached the child")
    check(not r.success and re.search(r'cuda|gpu|card', str(r.error), re.I), 'DEVN-CARD-FAIL',
          f"a failing (fake) card did not report a failure: success={r.success} error={r.error}")
    if 'model_devices' in cfg_fields(m.TrainerConfig):
        os.environ['TFM_T_TAMPER'] = 'fakecuda'
        try:
            r = m.InnerEpisodeTrainer(nn_cfg(Path(out) / 'cpureq', model_devices={'neural_net': 'cpu'})).train(
                X, y, names, 'neural_net')
        finally:
            os.environ.pop('TFM_T_TAMPER', None)
        # the processor refusal itself (selfplay_fold_worker.py, inproc == 'cpu' branch), not any later card error
        check(not r.success and re.search(r'processor requested', str(r.error)), 'DEVN-CPU-REFUSE',
              f"processor request with a visible (fake) card was not refused: {r.error}")
    print("DEVN ok", flush=True)


# ---------------------------------------------------------------------------
# G-SIG, G-PATHS
# ---------------------------------------------------------------------------

def gate_sig(root, out):
    need_nn(root)
    import train_single_trial as tst
    w = load_file_module('sfw_under_test', Path(root) / 'selfplay_fold_worker.py')
    names = getattr(w, 'EXPECTED_NN_PARAMS', None)
    need(names is not None, "selfplay_fold_worker.EXPECTED_NN_PARAMS")
    params = list(inspect.signature(tst.train_neural_net).parameters)
    check(set(names) <= set(params), 'SIG-NAMES', f"worker expects {sorted(set(names) - set(params))} not in {params}")
    m = iet()
    os.environ['TFM_T_TAMPER'] = 'sigspy'
    try:
        X, y, nm = fixture_xy('s121', n=120)
        r = m.InnerEpisodeTrainer(nn_cfg(Path(out) / 'spy', nn_options={'params': {'epochs': 5}})).train(X, y, nm, 'neural_net')
    finally:
        os.environ.pop('TFM_T_TAMPER', None)
    calls = []
    for f in (Path(out) / 'spy').rglob('*'):
        if f.is_file():
            for line in f.read_text(errors='replace').splitlines():
                if line.startswith('SIGSPY '):
                    calls.append(json.loads(line[7:]))
    check(r.success and calls, 'SIG-CALL', f"no spied call (success={r.success}, error={r.error})")
    for c in calls:
        kw = c['kwargs']
        check(c['binds'] and c['n_positional'] <= 5, 'SIG-CALL', f"call does not bind or passes controls by position: {c}")
        for k, want in (('enable_diagnostics', False), ('scale_guard', 'value_constant'), ('batch_mode', 'auto'),
                        ('normalize_features', True), ('use_leaky_relu', True), ('near_constant_rel_spread', None)):
            check(k in kw and kw[k] == want, 'SIG-CALL', f"{k}={kw.get(k, '<absent>')!r}, want {want!r}")
        check('dropout_override' in kw and 'save_path' in kw, 'SIG-CALL', f"named controls missing: {sorted(kw)}")
        check('diagnostics_options' not in kw and 'binding' not in kw, 'SIG-CALL', f"diagnostics/binding passed: {sorted(kw)}")
    print(f"SIG ok: {len(calls)} spied calls bind with named controls", flush=True)


def gate_paths(root, out):
    need_nn(root)
    import selfplay_orchestrator as so
    need('fold_work_root' in cfg_fields(so.SelfplayConfig), "SelfplayConfig.fold_work_root")
    out = Path(out)
    proj, cwd = out / 'proj', out / 'elsewhere'
    proj.mkdir(parents=True, exist_ok=True)
    cwd.mkdir(parents=True, exist_ok=True)
    write_rows(proj / 'survivors.json', survivor_rows('s121', n=90))
    for i in (1, 2):
        p = orch_cli(root, cwd, out, f'paths_{i}',
                     ['--config', 'missing.json', '--survivors', str(proj / 'survivors.json'), '--single-episode',
                      '--no-emit-candidate', '--n-jobs', str(N_JOBS), '--run-id', 'samelabel', '--project-root', str(proj),
                      '--model-types', 'neural_net'] + nn_cli_args(root, epochs=4) + work_root_args(root, 'rel_runs'))
        check(p.returncode == 0, 'PATHS-RC', f"invocation {i}: exit {p.returncode} {p.stderr[-600:]}")
    check((proj / 'rel_runs').is_dir() and not (cwd / 'rel_runs').exists(), 'PATHS-ROOT',
          f"relative root not resolved against --project-root (proj {(proj / 'rel_runs').exists()}, cwd {(cwd / 'rel_runs').exists()})")
    for base in (proj, cwd):
        check(not (base / 'data' / 'selfplay_runs').exists() and not (base / 'data' / 'selfplay_subprocess_work').exists(),
              'PATHS-ROOT', f"default work folder created under {base}")
    runs = sorted(d for d in (proj / 'rel_runs').iterdir() if d.is_dir())
    check(len(runs) == 2, 'PATHS-RUNID-UNIQUE', f"same --run-id twice gave {len(runs)} run folders: {[r.name for r in runs]}")
    for spec in (proj / 'rel_runs').rglob('spec.json'):
        s = json.loads(spec.read_text())
        rel = [(k, v) for _, k, v in find_json_key(s, lambda k, v: isinstance(v, str) and re.search(r'(path|dir|root)$', str(k))
                                                    and v and not os.path.isabs(v))]
        check(not rel, 'PATHS-ABS', f"{spec}: relative paths {rel}")
    # an existing fold folder: never reused or overwritten (clock frozen so names repeat)
    m = iet()
    X, y, names = fixture_xy('s121', n=90)
    cfg = nn_cfg(out / 'exists', nn_options={'params': {'epochs': 3}})
    real_time = m.time

    class _Frozen(types.ModuleType):
        def __getattr__(self, k):
            return getattr(real_time, k)
    fz = _Frozen('time_frozen')
    fz.time_ns = lambda: 1_700_000_000_000_000_000
    fz.time = lambda: 1_700_000_000.0
    m.time = fz
    try:
        r1 = m.InnerEpisodeTrainer(cfg).train(X, y, names, 'neural_net')
        snap = {str(f): sha256_file(f) for f in (out / 'exists').rglob('*') if f.is_file()}
        r2 = m.InnerEpisodeTrainer(cfg).train(X, y, names, 'neural_net')
    finally:
        m.time = real_time
    after = {f: sha256_file(f) for f in snap if Path(f).exists()}
    check(r1.success and after == snap, 'PATHS-EXISTS', "files of the first run changed or vanished after the second")
    check(r2.success or re.search(r'exist', str(r2.error), re.I), 'PATHS-EXISTS', f"second run: undefined failure {r2.error}")
    if r2.success:
        d1 = {str(fold_dir(x)) for x in fold_records(r1)}
        d2 = {str(fold_dir(x)) for x in fold_records(r2)}
        check(not d1 & d2, 'PATHS-EXISTS', f"a fold folder was reused: {d1 & d2}")
    print(f"PATHS ok: two run folders {[r.name for r in runs]}; second run on frozen clock success={r2.success}", flush=True)


# ---------------------------------------------------------------------------
# fix-pass gates (lead rulings F1-F7 and the attack 3b scaler gap, 2026-11-27). A gate whose new name is not
# in the tree SKIPS with the reason; F3 and F4 change existing behaviour (no new name) and FAIL on the build
# without the fix.
# ---------------------------------------------------------------------------

def _src(root, rel):
    try:
        return (Path(root) / rel).read_text()
    except Exception:
        return ''


def need_name(root, name, files=('inner_episode_trainer.py', 'selfplay_orchestrator.py', 'selfplay_fold_worker.py')):
    need(any(name in _src(root, f) for f in files), f"fix-pass name {name!r} not in {', '.join(files)}")


def _dicts(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _dicts(v)


def _failure_text(r):
    return str(getattr(r, 'error', '')) + ' ' + json.dumps(getattr(r, 'model_details', None) or {}, default=str)


SCALER_CAUSES = ('scaler_mismatch', 'input_hash_mismatch')


def _reported_scaler(fd):
    """The stored scaler the worker reports (F2): result.json keys scaler_mean/scaler_scale, or a side npz."""
    import numpy as np
    res = json.loads((fd / 'result.json').read_text()) if (fd / 'result.json').is_file() else {}
    for d in _dicts(res):
        if isinstance(d.get('scaler_mean'), list) and isinstance(d.get('scaler_scale'), list):
            return (np.asarray(d['scaler_mean'], dtype=np.float32), np.asarray(d['scaler_scale'], dtype=np.float32),
                    'result.json')
    for f in sorted(fd.glob('*.npz')):
        if f.name == 'fold_data.npz':
            continue
        with np.load(f) as z:
            if 'scaler_mean' in z.files and 'scaler_scale' in z.files:
                return (np.asarray(z['scaler_mean'], dtype=np.float32), np.asarray(z['scaler_scale'], dtype=np.float32),
                        f.name)
    return None, None, None


def gate_nn_verify_scaler(root, out):
    """F2 / attack 3b: NN-VERIFY checks the stored X scaler against the training fold (parent refit)."""
    import numpy as np
    need_nn(root)
    need_name(root, 'scaler_mismatch', ('inner_episode_trainer.py',))
    from utils import nn_feature_scaler as nfs
    m = iet()
    X, y, names = fixture_xy('s121', n=200)
    cfg = nn_cfg(Path(out) / 'vsc', nn_options={'params': {'epochs': 10}})
    r = m.InnerEpisodeTrainer(cfg).train(X, y, names, 'neural_net')
    if not r.success:
        hit = [c for c in SCALER_CAUSES if c in _failure_text(r)]
        check(not hit, 'VSC-CATCH', f"NN-VERIFY caught a wrong fit-time X scaler (cause {hit}): {str(r.error)[:300]}")
        raise GateFail('VSC-SUCCESS', f"NN failed for another reason: {str(r.error)[:400]}")
    for rec, (tr, va) in zip(fold_records(r), all_folds(X, y, cfg.k_folds, cfg.random_state)):
        fd = fold_dir(rec)
        mean, scale, where = _reported_scaler(fd)
        check(mean is not None, 'VSC-REPORTED',
              f"fold {rec.get('fold_index')}: worker reports no scaler_mean/scaler_scale in {fd}")
        want_m, want_s, _ = nfs.fit_feature_scaler(X[tr])
        check(np.array_equal(mean, np.asarray(want_m, dtype=np.float32))
              and np.array_equal(scale, np.asarray(want_s, dtype=np.float32)), 'VSC-REPORTED',
              f"fold {rec.get('fold_index')}: reported scaler ({where}) != fit_feature_scaler(training fold)")
    print(f"VSC ok: {len(fold_records(r))} folds, stored scaler equals the training-fold fit", flush=True)


def gate_nn_arm_record(root, out):
    """F1: a named NN that fails leaves its record in the run folder, and candidate + telemetry say so."""
    need_nn(root)
    need_name(root, 'episode_record_path', ('selfplay_orchestrator.py',))
    out = Path(out)
    proj = out / 'proj'
    proj.mkdir(parents=True, exist_ok=True)
    write_rows(proj / 'survivors.json', survivor_rows('s121', n=150))
    scratch_policy(proj)
    (proj / 'cfg.json').write_text(json.dumps({'max_episodes': 1, 'min_fitness_threshold': -1.0, 'k_folds': 3,
                                               'emit_candidates': True, 'policy_conditioned': True}))
    p = orch_cli(root, proj, out, 'arm', ['--config', 'cfg.json', '--survivors', 'survivors.json', '--run-id', 'arm',
                                          '--model-types', 'lightgbm,neural_net', '--n-jobs', str(N_JOBS)]
                 + nn_cli_args(root, epochs=10) + work_root_args(root, 'runs'), env=child_env(out, tamper='clamp1'))
    check(p.returncode == 0, 'ARM-RC', f"exit {p.returncode}: {p.stderr[-800:]}")
    runs = sorted(d for d in (proj / 'runs').iterdir() if d.is_dir()) if (proj / 'runs').exists() else []
    check(len(runs) == 1, 'ARM-RECORD', f"expected one run folder under {proj / 'runs'}: {runs}")
    run = runs[0].resolve()
    rec_path = run / 'episode_record.json'
    check(rec_path.is_file(), 'ARM-RECORD', f"no episode_record.json in the run folder {run} (no --episode-record given)")
    rec = json.loads(rec_path.read_text())
    arms = [d['nn_arm'] for d in _dicts(rec) if isinstance(d.get('nn_arm'), dict)]
    check(arms and all(a.get('status') == 'incomplete' for a in arms), 'ARM-RECORD',
          f"record nn_arm not 'incomplete': {arms[:2]}")
    cpath = proj / 'learned_policy_candidate.json'
    check(cpath.is_file(), 'ARM-CAND', "no candidate written")
    cand = json.loads(cpath.read_text())
    arm = cand.get('nn_arm')
    check(isinstance(arm, dict) and arm.get('status') == 'incomplete' and isinstance(arm.get('cause'), str)
          and arm['cause'].strip() and isinstance(arm.get('device_fallback'), bool), 'ARM-CAND',
          f"candidate nn_arm {arm!r}: want status 'incomplete', a cause, device_fallback bool")
    check(cand.get('run_storage_id') == run.name, 'ARM-CAND',
          f"candidate run_storage_id {cand.get('run_storage_id')!r} != {run.name!r}")
    erp = cand.get('episode_record_path')
    check(isinstance(erp, str) and os.path.isabs(erp) and Path(erp).resolve() == rec_path, 'ARM-CAND',
          f"candidate episode_record_path {erp!r} != {rec_path}")
    tele = []
    tdir = proj / 'telemetry'
    for f in sorted(tdir.rglob('*')) if tdir.exists() else []:
        if f.is_file():
            vals = read_jsonl(f) if f.suffix == '.jsonl' else [json.loads(f.read_text())]
            tele += [d for v in vals for d in _dicts(v) if isinstance(d.get('nn_arm'), dict)]
    good = [d for d in tele if d['nn_arm'].get('status') == 'incomplete' and d['nn_arm'].get('cause')
            and d.get('run_storage_id') == run.name and isinstance(d.get('episode_record_path'), str)
            and Path(d['episode_record_path']).resolve() == rec_path]
    check(good, 'ARM-TELEMETRY', f"no telemetry episode entry with nn_arm 'incomplete' + run_storage_id + "
          f"episode_record_path ({len(tele)} entries carry nn_arm)")
    # readers of the candidate tolerate the extra keys: chapter_13_acceptance.py:240-262 (dict.get per field),
    # agents/watcher_dispatch.py:215-217 (json.load only)
    import chapter_13_acceptance as c13
    sc = c13.SelfplayCandidate.from_file(str(cpath))
    check(sc.policy_id == cand.get('policy_id') and sc.model_type == cand.get('model_type'), 'ARM-READER',
          f"Chapter 13 reader: {sc.policy_id}/{sc.model_type}")
    print(f"ARM ok: record {rec_path.name} in {run.name}; candidate model={cand.get('model_type')} nn_arm "
          f"status={arm['status']} cause={arm['cause'][:60]!r}", flush=True)


MASK_PARSE_CASES = [('-1,0', 'cuda:1'), ('0,-1,1', 'cuda:2'), ('1,abc,2', 'cuda:1'), ('', 'cuda:1'), (' ', 'cuda:0'),
                    ('1,2', 'cuda:1'), (' 1 , 3 ', 'cuda:1'), (f'{FAKE_UUID},MIG-abc', 'cuda:1'), ('0,-1,1', 'cuda:0'),
                    ('1', 'cuda:0'), (None, 'cuda:2'), ('-1,0', 'cpu'), ('1,2', 'cpu')]


def gate_mask_parse(root, out):
    """F3: the caller's mask is parsed as CUDA does (cut at the first entry that is not a card id)."""
    need_nn(root)
    m = iet()
    need(hasattr(m, 'subprocess_env_for_device'), "inner_episode_trainer.subprocess_env_for_device")
    for base, dev in MASK_PARSE_CASES:
        child, raised = helper_mask(m, base, dev)
        why = mask_verdict(base, dev, child, raised)
        print(f"MASK {base!r} {dev}: allowed={cuda_allowed(base)} child={'ValueError' if raised else repr(child)}",
              flush=True)
        check(why is None, 'MASK-PARSE', f"caller {base!r} {dev}: {why}")


SAFE_ID_BAD = ['../x', 'a/b', '..', '', '.', 'x/../y']


def gate_safe_id(root, out):
    """F4: run_storage_id and episode_tag are each one safe path part, else ValueError at construction."""
    need_nn(root)
    m = iet()
    f = cfg_fields(m.TrainerConfig)
    need('run_storage_id' in f and 'episode_tag' in f, "TrainerConfig.run_storage_id / episode_tag")
    gen = m.generate_run_storage_id() if hasattr(m, 'generate_run_storage_id') else 'sp_20261127-a.1'
    m.TrainerConfig(run_storage_id=gen, episode_tag='e001')
    m.TrainerConfig(run_storage_id='A-z_0.9', episode_tag='e000')
    for field_name in ('run_storage_id', 'episode_tag'):
        for bad in SAFE_ID_BAD:
            try:
                m.TrainerConfig(**{field_name: bad})
            except ValueError:
                continue
            raise GateFail('SAFE-ID', f"TrainerConfig({field_name}={bad!r}) accepted")
    print(f"SAFE-ID ok: {len(SAFE_ID_BAD)} bad values refused for both fields; generated id {gen!r} accepted",
          flush=True)


def gate_named_card(root, out):
    """F5: a mask that names a card + no CUDA in the child fails 'named_card_unavailable'; an unset mask + no
    CUDA falls back to the processor and nn_arm['device_fallback'] is True. Tamper 'nocuda' keeps every card shut."""
    need_nn(root)
    need_name(root, 'named_card_unavailable', ('inner_episode_trainer.py', 'selfplay_fold_worker.py'))
    m = iet()
    out = Path(out)
    X, y, names = fixture_xy('s121', n=150)
    os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    os.environ['TFM_T_TAMPER'] = 'nocuda'
    try:
        r = m.InnerEpisodeTrainer(nn_cfg(out / 'named', nn_options={'params': {'epochs': 5}})).train(
            X, y, names, 'neural_net')
    finally:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ.pop('TFM_T_TAMPER', None)
    check(_tamper_hits(out, 'named', 'nocuda') > 0, 'NAMED-REACH', "the no-CUDA tamper never reached the child")
    check(not r.success and 'named_card_unavailable' in _failure_text(r), 'NAMED-FAIL',
          f"mask '1' + no CUDA in the child: success={r.success} error={str(r.error)[:300]}")
    # unset mask + no CUDA: processor fallback, recorded per fold and at episode level
    write_rows(out / 'fb' / 'survivors.json', survivor_rows('s121', n=120))
    env = child_env(out, tamper='nocuda')
    env.pop('CUDA_VISIBLE_DEVICES', None)
    rec_path = out / 'fb' / 'record.json'
    p = orch_cli(root, out / 'fb', out, 'fallback', ['--config', 'missing.json', '--survivors', 'survivors.json',
                                                     '--single-episode', '--no-emit-candidate', '--n-jobs', str(N_JOBS),
                                                     '--model-types', 'neural_net', '--episode-record', str(rec_path)]
                 + nn_cli_args(root, epochs=4) + work_root_args(root, 'runs'), env=env)
    check(p.returncode == 0 and rec_path.is_file(), 'FALLBACK-EPISODE', f"exit {p.returncode}: {p.stderr[-600:]}")
    rec = json.loads(rec_path.read_text())
    folds = [d for d in _dicts(rec) if d.get('model_type') == 'neural_net' and 'fold_index' in d]
    check(folds and all(str(first_key(d, DEV_ACT_KEYS)).startswith('cpu') and first_key(d, DEV_REASON_KEYS)
                        for d in folds), 'FALLBACK-FOLD',
          f"fold records {[(first_key(d, DEV_ACT_KEYS), first_key(d, DEV_REASON_KEYS)) for d in folds][:3]}")
    check(all(d.get('caller_cuda_visible_devices', 'x') is None for d in folds), 'FALLBACK-FOLD',
          f"the caller mask was not unset in the fallback run: {[d.get('caller_cuda_visible_devices') for d in folds][:3]}")
    arms = [d['nn_arm'] for d in _dicts(rec) if isinstance(d.get('nn_arm'), dict)]
    check(arms and all(a.get('status') == 'complete' and a.get('device_fallback') is True for a in arms),
          'FALLBACK-EPISODE', f"episode nn_arm {arms[:2]}: want status 'complete', device_fallback True")
    print(f"NAMED ok: named card -> {str(r.error)[:80]!r}; unset -> processor, device_fallback True", flush=True)


def _child_env_seen(maskfile):
    p = Path(f"{maskfile}.env")
    if not p.is_file():
        return None
    env = {}
    for line in p.read_text().splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            env[k] = v
    return env


def gate_cuda_cache(root, out):
    """F6: the child's CUDA_CACHE_PATH (and TMPDIR, XDG_CACHE_HOME, MPLCONFIGDIR) lie inside its fold folder."""
    need_nn(root)
    need_name(root, 'CUDA_CACHE_PATH', ('inner_episode_trainer.py',))
    m = iet()
    got, spec, how = _probe_spawn(m, out, 'cache', '')
    env = _child_env_seen(Path(out) / 'mask_cache' / 'mask.txt')
    check(env is not None and spec is not None, 'CACHE-SPAWN', f"no child spawn recorded ({how})")
    fold = Path(spec['out_dir']).resolve()
    for var in ('CUDA_CACHE_PATH', 'TMPDIR', 'XDG_CACHE_HOME', 'MPLCONFIGDIR'):
        v = env.get(var)
        check(v and fold in Path(v).resolve().parents, 'CACHE-IN-FOLD',
              f"child {var}={v!r} not inside the fold folder {fold}")
    print(f"CACHE ok: CUDA_CACHE_PATH={env['CUDA_CACHE_PATH']} inside {fold} ({how})", flush=True)


def gate_fold_cleanup(root, out):
    """F7: a failed NN fold keeps result.json and logs but not fold_data.npz (unless keep_failed_fold_data);
    a successful run leaves no empty <root>/<id>/folds/ folder."""
    need_nn(root)
    m = iet()
    need('keep_failed_fold_data' in cfg_fields(m.TrainerConfig), "TrainerConfig.keep_failed_fold_data")
    check(m.TrainerConfig().keep_failed_fold_data is False, 'F7-FAILED-CLEAN', "keep_failed_fold_data default is not False")
    out = Path(out)
    X, y, names = fixture_xy('s121', n=150)
    for tag, keep in (('f7fail', None), ('f7keep', True)):
        kw = {'keep_subprocess_artifacts': False, 'nn_options': {'params': {'epochs': 5}}}
        if keep is not None:
            kw['keep_failed_fold_data'] = keep
        os.environ['TFM_T_TAMPER'] = 'clamp1'
        try:
            r = m.InnerEpisodeTrainer(nn_cfg(out / tag, **kw)).train(X, y, names, 'neural_net')
        finally:
            os.environ.pop('TFM_T_TAMPER', None)
        check(not r.success and 'NN-VERIFY' in str(r.error), 'F7-FAILED-KEEP',
              f"{tag}: the clamp tamper did not fail the fold: {r.error}")
        failed = sorted({f.parent for f in (out / tag).rglob('result.json')})
        check(failed and all((d / 'worker_stderr.log').is_file() for d in failed), 'F7-FAILED-KEEP',
              f"{tag}: failed fold folder with result.json and logs not kept: {failed}")
        npz = [d for d in failed if (d / 'fold_data.npz').exists()]
        if keep:
            check(len(npz) == len(failed), 'F7-KEEP-FLAG', f"keep_failed_fold_data=True but fold_data.npz gone in {failed}")
        else:
            check(not npz, 'F7-FAILED-CLEAN', f"failed fold kept fold_data.npz (keep_failed_fold_data default): {npz}")
    proj = out / 'proj'
    write_rows(proj / 'survivors.json', survivor_rows('s121', n=90))
    p = orch_cli(root, proj, out, 'f7ok', ['--config', 'missing.json', '--survivors', 'survivors.json', '--single-episode',
                                           '--no-emit-candidate', '--n-jobs', str(N_JOBS), '--model-types', 'neural_net']
                 + nn_cli_args(root, epochs=4, keep=False) + work_root_args(root, 'runs'))
    check(p.returncode == 0, 'F7-NO-EMPTY-FOLDS', f"exit {p.returncode}: {p.stderr[-600:]}")
    runs = sorted(d for d in (proj / 'runs').iterdir() if d.is_dir()) if (proj / 'runs').exists() else []
    check(len(runs) == 1, 'F7-NO-EMPTY-FOLDS', f"expected one run folder: {runs}")
    left = sorted(x.name for x in (runs[0] / 'folds').iterdir()) if (runs[0] / 'folds').is_dir() else None
    check(not (runs[0] / 'folds').exists(), 'F7-NO-EMPTY-FOLDS', f"{runs[0] / 'folds'} left after a successful run: {left}")
    print("F7 ok: failed fold keeps result.json + logs, no fold_data.npz; the flag keeps it; no folds/ after success",
          flush=True)


# ---------------------------------------------------------------------------
# second fix pass: G1 (no winner), G2 (input + trainer failures), G3 (record path boundary)
# ---------------------------------------------------------------------------

def _g_run(root, out, tag, rows, cfg, extra_args, tamper=None, record=None, work_root=True):
    """One orchestrator CLI run in its own project folder <out>/<tag> (cwd), fold root 'runs' under it."""
    proj = Path(out) / tag
    if proj.exists():
        shutil.rmtree(proj)
    proj.mkdir(parents=True)
    write_rows(proj / 'survivors.json', rows)
    (proj / 'cfg.json').write_text(json.dumps(cfg))
    args = ['--config', 'cfg.json', '--survivors', 'survivors.json', '--run-id', tag] + list(extra_args)
    if record is not None:
        args += ['--episode-record', str(record)]
    args += work_root_args(root, 'runs') if work_root else []
    p = orch_cli(root, proj, out, tag, args, env=child_env(out, tamper=tamper))
    return proj, p


def _run_dirs(proj):
    r = Path(proj) / 'runs'
    return sorted(d.resolve() for d in r.iterdir() if d.is_dir()) if r.is_dir() else []


def _tele_entries(proj):
    """Every dict in the project's telemetry files that carries an nn_arm dict."""
    tele = []
    tdir = Path(proj) / 'telemetry'
    for f in sorted(tdir.rglob('*')) if tdir.exists() else []:
        if f.is_file():
            try:
                vals = read_jsonl(f) if f.suffix == '.jsonl' else [json.loads(f.read_text())]
            except Exception:
                continue
            tele += [d for v in vals for d in _dicts(v) if isinstance(d.get('nn_arm'), dict)]
    return tele


def _record_in_run(proj, p, gid):
    runs = _run_dirs(proj)
    check(len(runs) == 1, gid, f"expected one run folder under {Path(proj) / 'runs'}: {runs}; exit {p.returncode}: "
          f"{p.stderr[-600:]}")
    rec_path = runs[0] / 'episode_record.json'
    check(rec_path.is_file(), gid, f"no episode_record.json in the run folder {runs[0]}; exit {p.returncode}: "
          f"{p.stderr[-600:]}")
    return runs[0], rec_path, json.loads(rec_path.read_text())


def _episode_arm(rec, gid, status, cause_code):
    """The record's 'episodes' list holds exactly one entry; its status (when asked) and nn_arm are as ruled."""
    eps = rec.get('episodes')
    check(isinstance(eps, list) and len(eps) == 1, gid,
          f"record 'episodes' should hold one entry for the episode, got {eps if not isinstance(eps, list) else len(eps)}"
          f" (run_finished={rec.get('run_finished')})")
    ep = eps[0]
    if status is not None:
        check(ep.get('status') == status, gid, f"episode status {ep.get('status')!r}, want {status!r}")
    arm = ep.get('nn_arm')
    check(isinstance(arm, dict), gid, f"episode entry has no nn_arm dict: keys {sorted(ep)}")
    check(arm.get('status') == 'incomplete', gid, f"nn_arm status {arm.get('status')!r}, want 'incomplete': {arm}")
    check(arm.get('cause_code') == cause_code, gid, f"nn_arm cause_code {arm.get('cause_code')!r}, want {cause_code!r}")
    check(isinstance(arm.get('cause'), str) and arm['cause'].strip(), gid, f"nn_arm cause empty: {arm}")
    check(isinstance(arm.get('device_fallback'), bool), gid, f"nn_arm device_fallback not bool: {arm}")
    return ep, arm


def _tele_linked(proj, run, rec_path, gid, cause_code):
    tele = _tele_entries(proj)
    good = [d for d in tele if d['nn_arm'].get('status') == 'incomplete'
            and d['nn_arm'].get('cause_code') == cause_code
            and d.get('run_storage_id') == run.name and isinstance(d.get('episode_record_path'), str)
            and Path(d['episode_record_path']).resolve() == rec_path]
    check(good, gid, f"no telemetry entry with nn_arm 'incomplete'/{cause_code} + run_storage_id {run.name} + "
          f"episode_record_path {rec_path} ({len(tele)} entries carry nn_arm: "
          f"{[(d['nn_arm'].get('status'), d['nn_arm'].get('cause_code')) for d in tele][:3]})")
    bad = [d['nn_arm'] for d in tele if d['nn_arm'].get('status') == 'not_requested']
    check(not bad, gid, f"telemetry labels the named NN 'not_requested': {bad[:2]}")


def _no_candidate(proj, gid):
    c = Path(proj) / 'learned_policy_candidate.json'
    check(not c.exists(), gid, f"a candidate was written for an episode with no usable result: {c} "
          f"{c.read_text()[:300] if c.is_file() else ''}")


NOWIN_CFG = {'max_episodes': 1, 'min_fitness_threshold': -1.0, 'k_folds': 3, 'emit_candidates': True,
             'policy_conditioned': False}


def _gate_no_winner(root, out, models, tamper, pre):
    need_nn(root)
    out = Path(out)
    # 4 survivors over 3 folds: validation folds of 1-2 rows < NN_MIN_FOLD_ROWS (inner_episode_trainer.py:670,981-983)
    proj, p = _g_run(root, out, pre.lower(), survivor_rows('s121', n=4), NOWIN_CFG,
                     ['--model-types', models, '--n-jobs', str(N_JOBS)] + nn_cli_args(root, epochs=5), tamper=tamper)
    if tamper:
        check(f'TAMPER_HIT {tamper}' in p.stderr, f'{pre}-RECORD', f"tamper {tamper} never fired: {p.stderr[-600:]}")
    run, rec_path, rec = _record_in_run(proj, p, f'{pre}-RECORD')
    ep, arm = _episode_arm(rec, f'{pre}-EPISODE', 'no_winner', 'fold_too_small')
    _tele_linked(proj, run, rec_path, f'{pre}-TELEMETRY', 'fold_too_small')
    _no_candidate(proj, f'{pre}-NO-CAND')
    print(f"{pre} ok: {models}: record {rec_path.name} in {run.name}, episode status {ep.get('status')}, nn_arm "
          f"{arm['status']}/{arm['cause_code']}, telemetry linked, no candidate; exit {p.returncode}", flush=True)


def gate_no_winner(root, out):
    """G1: NN-only, every fold too small: the no-winner episode keeps its NN evidence; no candidate."""
    _gate_no_winner(root, out, 'neural_net', None, 'NOWIN')


def gate_no_winner_all(root, out):
    """G1: every named family fails (lightgbm fit raises, the NN fold is too small)."""
    _gate_no_winner(root, out, 'lightgbm,neural_net', 'treefail', 'NOWALL')


def _tracked_cfg(root):
    """configs/selfplay_config.json read live (no hardcoded threshold), one episode."""
    cfg = json.loads((Path(root) / 'configs' / 'selfplay_config.json').read_text())
    cfg['max_episodes'] = 1
    return cfg


def gate_input_fail(root, out):
    """G2: empty survivors file. NN named: incomplete/input_failure, record, no candidate. Trees-only default: no
    candidate from the 'error' result (33f21ea writes one under the tracked threshold)."""
    need_nn(root)
    out = Path(out)
    cfg = dict(_tracked_cfg(root), policy_conditioned=False)
    proj, p = _g_run(root, out, 'infail_nn', [], cfg,
                     ['--model-types', 'lightgbm,neural_net', '--n-jobs', str(N_JOBS)] + nn_cli_args(root, epochs=5))
    run, rec_path, rec = _record_in_run(proj, p, 'INFAIL-RECORD')
    ep, arm = _episode_arm(rec, 'INFAIL-EPISODE', None, 'input_failure')
    check('mpty' in arm['cause'] or 'survivors' in arm['cause'], 'INFAIL-EPISODE',
          f"cause does not carry the load message: {arm['cause']!r}")
    _tele_linked(proj, run, rec_path, 'INFAIL-TELEMETRY', 'input_failure')
    _no_candidate(proj, 'INFAIL-NO-CAND')
    # trees-only default, tracked config as committed (policy conditioning on, as tracked)
    dcfg = _tracked_cfg(root)
    pproj, pp = _g_run(pinned_root(), out, 'infail_pin', [], dcfg, [], work_root=False)
    pin_emits = (pproj / 'learned_policy_candidate.json').is_file()
    check(pin_emits, 'INFAIL-PIN-EMITS', f"pinned 33f21ea did not emit a candidate from the empty-file 'error' "
          f"result (threshold {dcfg.get('min_fitness_threshold')}); exit {pp.returncode}: {pp.stdout[-600:]}")
    if pin_emits:
        pc = json.loads((pproj / 'learned_policy_candidate.json').read_text())
        print(f"INFAIL pinned 33f21ea default: empty survivors -> candidate model_type={pc.get('model_type')!r} "
              f"fitness={pc.get('fitness')!r} under min_fitness_threshold={dcfg.get('min_fitness_threshold')}",
              flush=True)
    dproj, dp = _g_run(root, out, 'infail_default', [], dcfg, [], work_root=False)
    _no_candidate(dproj, 'INFAIL-DEFAULT-NO-CAND')
    print(f"INFAIL ok: NN named -> nn_arm {arm['status']}/{arm['cause_code']} ({arm['cause'][:60]!r}), record in "
          f"{run.name}, no candidate; trees-only default: no candidate (pinned emitted one); exits "
          f"{p.returncode}/{dp.returncode}", flush=True)


def gate_trainer_unavail(root, out):
    """G2: the trainer cannot be imported and neural_net is named: incomplete/trainer_unavailable, record written."""
    need_nn(root)
    out = Path(out)
    cfg = dict(NOWIN_CFG, model_types=['neural_net'])
    proj, p = _g_run(root, out, 'trun', survivor_rows('s121', n=60), cfg, [], tamper='notrainer')
    check('TAMPER_HIT notrainer' in p.stderr, 'TRUN-RECORD', f"tamper notrainer never fired: {p.stderr[-600:]}")
    run, rec_path, rec = _record_in_run(proj, p, 'TRUN-RECORD')
    ep, arm = _episode_arm(rec, 'TRUN-EPISODE', None, 'trainer_unavailable')
    _no_candidate(proj, 'TRUN-CAND')   # NN named: no candidate at all (lead mock gate 2026-11-28)
    # trees-only default: tracked config as committed, no --model-types, no lane-1 option (no fold work root).
    # 33f21ea returns the 'mock' result (fitness 0.5) and emits it (33f21ea selfplay_orchestrator.py:533-534,
    # 690-696); the code under test never emits from 'mock' (selfplay_orchestrator.py:737-740).
    dcfg = _tracked_cfg(root)
    pproj, pp = _g_run(pinned_root(), out, 'trun_pin', survivor_rows('s121', n=60), dcfg, [], tamper='notrainer',
                       work_root=False)
    check('TAMPER_HIT notrainer' in pp.stderr, 'TRUN-DEFAULT-NO-CAND',
          f"tamper notrainer never fired on the pinned run: {pp.stderr[-600:]}")
    pc_path = pproj / 'learned_policy_candidate.json'
    pin_mt = json.loads(pc_path.read_text()).get('model_type') if pc_path.is_file() else None
    # recorded fact, like INFAIL-PIN-EMITS: 33f21ea writes a 'mock' candidate on the trees-only default
    check(pin_mt == 'mock', 'TRUN-PIN-EMITS-MOCK', f"pinned 33f21ea trees-only default with the trainer blocked: "
          f"candidate model_type {pin_mt!r} (file {'present' if pc_path.is_file() else 'absent'}), want 'mock'; "
          f"exit {pp.returncode}: {pp.stdout[-600:]}")
    pc = json.loads(pc_path.read_text())
    print(f"TRUN pinned 33f21ea trees-only default, trainer blocked -> candidate model_type={pc.get('model_type')!r} "
          f"fitness={pc.get('fitness')!r} under min_fitness_threshold={dcfg.get('min_fitness_threshold')}", flush=True)
    dproj, dp = _g_run(root, out, 'trun_default', survivor_rows('s121', n=60), dcfg, [], tamper='notrainer',
                       work_root=False)
    check('TAMPER_HIT notrainer' in dp.stderr, 'TRUN-DEFAULT-NO-CAND',
          f"tamper notrainer never fired on the default run: {dp.stderr[-600:]}")
    check('using mock' in dp.stdout, 'TRUN-DEFAULT-NO-CAND',
          f"the default run did not take the mock path: {dp.stdout[-600:]}")
    _no_candidate(dproj, 'TRUN-DEFAULT-NO-CAND')
    print(f"TRUN ok: nn_arm {arm['status']}/{arm['cause_code']} ({arm['cause'][:60]!r}), record in {run.name}, "
          f"no candidate with the NN named; trees-only default: mock result, no candidate (pinned wrote a 'mock' "
          f"one); exits {p.returncode}/{pp.returncode}/{dp.returncode}", flush=True)


def gate_episode_raise(root, out):
    """H4: an exception that escapes an opted-in episode is kept as a no-winner episode (episode_exception), in the
    record and telemetry, never a candidate; an exception after the episode was appended does not add it twice;
    the trees-only default is unchanged (Episode 1 failed, no record, no candidate)."""
    need_nn(root)
    need_name(root, '_record_raised_episode')
    out = Path(out)
    models = ['--model-types', 'lightgbm,neural_net', '--n-jobs', str(N_JOBS)] + nn_cli_args(root, epochs=5)
    # 1. NN named, train_best raises
    proj, p = _g_run(root, out, 'epraise_nn', survivor_rows('s121', n=60), NOWIN_CFG, models, tamper='episoderaise')
    check('TAMPER_HIT episoderaise' in p.stderr, 'EPRAISE-RECORD',
          f"tamper episoderaise never fired: {p.stderr[-600:]}")
    run, rec_path, rec = _record_in_run(proj, p, 'EPRAISE-RECORD')
    ep, arm = _episode_arm(rec, 'EPRAISE-EPISODE', 'no_winner', 'episode_exception')
    check('RuntimeError' in arm['cause'] and 'episoderaise' in arm['cause'], 'EPRAISE-EPISODE',
          f"nn_arm cause does not name the exception: {arm['cause']!r}")
    _tele_linked(proj, run, rec_path, 'EPRAISE-TELEMETRY', 'episode_exception')
    _no_candidate(proj, 'EPRAISE-NO-CAND')
    # 2. trees-only default (tracked config, no lane-1 option), same tamper: as landing set v2
    dcfg = _tracked_cfg(root)
    dproj, dp = _g_run(root, out, 'epraise_default', survivor_rows('s121', n=60), dcfg, [], tamper='episoderaise',
                       work_root=False)
    check('TAMPER_HIT episoderaise' in dp.stderr, 'EPRAISE-DEFAULT-SAME',
          f"tamper episoderaise never fired on the default run: {dp.stderr[-600:]}")
    check('Episode 1 failed' in dp.stdout, 'EPRAISE-DEFAULT-SAME',
          f"the default run did not report 'Episode 1 failed': {dp.stdout[-600:]}")
    drecs = [str(f) for f in dproj.rglob('episode_record*.json')]
    check(not drecs, 'EPRAISE-DEFAULT-SAME', f"the trees-only default wrote an episode record: {drecs}")
    _no_candidate(dproj, 'EPRAISE-DEFAULT-SAME')
    # 3. NN named, the exception comes after the episode was appended (candidate telemetry raises): kept once
    tproj, tp = _g_run(root, out, 'epraise_late', survivor_rows('s121', n=60), NOWIN_CFG, models, tamper='emitraise')
    check('TAMPER_HIT emitraise' in tp.stderr, 'EPRAISE-ONCE',
          f"tamper emitraise never fired (no candidate emission reached): {tp.stdout[-600:]} {tp.stderr[-600:]}")
    trun, trec_path, trec = _record_in_run(tproj, tp, 'EPRAISE-ONCE')
    teps = trec.get('episodes')
    check(isinstance(teps, list) and len(teps) == 1, 'EPRAISE-ONCE',
          f"the episode raised after it was appended and should appear once; record holds "
          f"{teps if not isinstance(teps, list) else [(e.get('episode_id'), e.get('status')) for e in teps]}")
    tarm = teps[0].get('nn_arm') or {}
    check(teps[0].get('status') != 'no_winner' and tarm.get('cause_code') != 'episode_exception', 'EPRAISE-ONCE',
          f"the appended episode was relabelled: status {teps[0].get('status')!r}, nn_arm {tarm}")
    print(f"EPRAISE ok: train_best raised -> one episode {ep.get('status')}, nn_arm {arm['status']}/{arm['cause_code']} "
          f"({arm['cause'][:70]!r}), record in {run.name}, telemetry linked, no candidate; trees-only default: "
          f"'Episode 1 failed', no record, no candidate; raise after append: one episode "
          f"({teps[0].get('status')}); exits {p.returncode}/{dp.returncode}/{tp.returncode}", flush=True)


def gate_telemetry_down(root, out):
    """H5 B3-1: NN named, every telemetry write raises, episode 1 raises: the record written after that episode is
    on disk (the process is ended in episode 2 before run() could write it again) with the episode as no_winner
    episode_exception; no candidate."""
    need_nn(root)
    need_name(root, '_record_raised_episode')
    out = Path(out)
    models = ['--model-types', 'lightgbm,neural_net', '--n-jobs', str(N_JOBS)] + nn_cli_args(root, epochs=5)
    cfg = dict(NOWIN_CFG, max_episodes=2)
    proj, p = _g_run(root, out, 'teledown_nn', survivor_rows('s121', n=60), cfg, models, tamper='teledown')
    for m in ('teledown-train', 'teledown-tele', 'teledown-exit'):
        check(f'TAMPER_HIT {m}' in p.stderr, 'TELEDOWN-TAMPER',
              f"tamper point {m} never fired (exit {p.returncode}): {p.stdout[-400:]} {p.stderr[-600:]}")
    check(p.returncode == 3, 'TELEDOWN-TAMPER', f"want exit 3 from the episode-2 stop, got {p.returncode}: "
          f"{p.stderr[-600:]}")
    run, rec_path, rec = _record_in_run(proj, p, 'TELEDOWN-RECORD')
    ep, arm = _episode_arm(rec, 'TELEDOWN-EPISODE', 'no_winner', 'episode_exception')
    check(str(ep.get('episode_id', '')).endswith('_ep001'), 'TELEDOWN-EPISODE',
          f"episode id {ep.get('episode_id')!r}, want ..._ep001")
    check('RuntimeError' in arm['cause'] and 'teledown' in arm['cause'], 'TELEDOWN-EPISODE',
          f"nn_arm cause does not name the exception: {arm['cause']!r}")
    check(rec.get('run_finished') is False, 'TELEDOWN-EPISODE', f"run_finished {rec.get('run_finished')!r}, want "
          f"False (the record must be the one written after episode 1)")
    check(not ep.get('is_candidate'), 'TELEDOWN-NO-CAND', f"raised episode marked is_candidate: {ep.get('is_candidate')!r}")
    _no_candidate(proj, 'TELEDOWN-NO-CAND')
    print(f"TELEDOWN ok: telemetry down, train_best raised -> record after episode 1 in {run.name}: one episode "
          f"{ep.get('status')}, nn_arm {arm['status']}/{arm['cause_code']} ({arm['cause'][:70]!r}), run_finished "
          f"{rec.get('run_finished')}; no candidate; exit {p.returncode}", flush=True)


def gate_interrupt(root, out):
    """H5 B3-3: NN named, two episodes, KeyboardInterrupt in episode 2: the process ends non-zero; the record holds
    episode 1 and episode 2 (no_winner, episode_exception), run_finished false; a candidate only from episode 1."""
    need_nn(root)
    need_name(root, '_record_raised_episode')
    out = Path(out)
    models = ['--model-types', 'lightgbm,neural_net', '--n-jobs', str(N_JOBS)] + nn_cli_args(root, epochs=5)
    cfg = dict(NOWIN_CFG, max_episodes=2)
    proj, p = _g_run(root, out, 'interrupt_nn', survivor_rows('s121', n=60), cfg, models, tamper='interrupt2')
    for m in ('interrupt2-pass', 'interrupt2-raise'):
        check(f'TAMPER_HIT {m}' in p.stderr, 'INTERRUPT-EXIT',
              f"tamper point {m} never fired (exit {p.returncode}): {p.stdout[-400:]} {p.stderr[-600:]}")
    check(p.returncode != 0, 'INTERRUPT-EXIT', f"the interrupted run exited 0: {p.stdout[-600:]}")
    check('KeyboardInterrupt' in p.stderr, 'INTERRUPT-EXIT', f"no KeyboardInterrupt in stderr: {p.stderr[-600:]}")
    run, rec_path, rec = _record_in_run(proj, p, 'INTERRUPT-EPISODES')
    eps = rec.get('episodes')
    check(isinstance(eps, list) and len(eps) == 2, 'INTERRUPT-EPISODES',
          f"record should hold episodes 1 and 2, holds "
          f"{eps if not isinstance(eps, list) else [(e.get('episode_id'), e.get('status')) for e in eps]} "
          f"(run_finished={rec.get('run_finished')})")
    e1, e2 = eps
    check(str(e1.get('episode_id', '')).endswith('_ep001') and str(e2.get('episode_id', '')).endswith('_ep002'),
          'INTERRUPT-EPISODES', f"episode ids {e1.get('episode_id')!r}, {e2.get('episode_id')!r}")
    arm2 = e2.get('nn_arm') or {}
    check(e2.get('status') == 'no_winner' and arm2.get('status') == 'incomplete'
          and arm2.get('cause_code') == 'episode_exception' and 'KeyboardInterrupt' in str(arm2.get('cause')),
          'INTERRUPT-EPISODES', f"episode 2 status {e2.get('status')!r}, nn_arm {arm2}")
    check(rec.get('run_finished') is False, 'INTERRUPT-UNFINISHED',
          f"run_finished {rec.get('run_finished')!r}, want False")
    check(not e2.get('is_candidate'), 'INTERRUPT-CAND', f"episode 2 marked is_candidate {e2.get('is_candidate')!r}")
    c = proj / 'learned_policy_candidate.json'
    if e1.get('is_candidate'):
        check(c.is_file(), 'INTERRUPT-CAND', f"episode 1 is_candidate but no candidate file")
        ctext = c.read_text()
        check('_ep001' in ctext and '_ep002' not in ctext, 'INTERRUPT-CAND',
              f"candidate is not episode 1's: {ctext[:400]}")
    else:
        _no_candidate(proj, 'INTERRUPT-CAND')
    print(f"INTERRUPT ok: KeyboardInterrupt in episode 2 -> exit {p.returncode}; record in {run.name} holds "
          f"{[(e.get('episode_id'), e.get('status')) for e in eps]}, episode 2 nn_arm {arm2.get('status')}/"
          f"{arm2.get('cause_code')}, run_finished {rec.get('run_finished')}; episode 1 is_candidate "
          f"{e1.get('is_candidate')!r}, candidate file {'present' if c.is_file() else 'absent'}", flush=True)


def gate_emit_flag(root, out):
    """H5 B3-4: NN named, the policy-emission telemetry call raises after the candidate file is written: the record
    marks that episode is_candidate true."""
    need_nn(root)
    need_name(root, '_record_raised_episode')
    out = Path(out)
    models = ['--model-types', 'lightgbm,neural_net', '--n-jobs', str(N_JOBS)] + nn_cli_args(root, epochs=5)
    proj, p = _g_run(root, out, 'emitflag_nn', survivor_rows('s121', n=60), NOWIN_CFG, models, tamper='emitraise')
    check('TAMPER_HIT emitraise' in p.stderr, 'EMITFLAG-FIRED',
          f"tamper emitraise never fired (no candidate emission reached): {p.stdout[-600:]} {p.stderr[-600:]}")
    c = proj / 'learned_policy_candidate.json'
    check(c.is_file(), 'EMITFLAG-FIRED', f"no candidate file although the emission telemetry was reached")
    run, rec_path, rec = _record_in_run(proj, p, 'EMITFLAG-RECORD')
    eps = rec.get('episodes')
    check(isinstance(eps, list) and len(eps) == 1, 'EMITFLAG-RECORD',
          f"record should hold one episode: {eps if not isinstance(eps, list) else len(eps)}")
    check('is_candidate' in eps[0], 'EMITFLAG-RECORD', f"episode entry has no is_candidate key: {sorted(eps[0])}")
    check(eps[0].get('is_candidate') is True, 'EMITFLAG-FLAG',
          f"candidate file on disk but the record marks is_candidate {eps[0].get('is_candidate')!r} "
          f"(run_finished={rec.get('run_finished')})")
    print(f"EMITFLAG ok: emission telemetry raised after the candidate file -> record in {run.name} marks "
          f"{eps[0].get('episode_id')} is_candidate {eps[0].get('is_candidate')}; exit {p.returncode}", flush=True)


def _sig_models(root):
    return ['--model-types', 'lightgbm,neural_net', '--n-jobs', str(N_JOBS)] + nn_cli_args(root, epochs=5)


def _sig_fired(p, tamper, gid):
    """The tamper sent its SIGINT and the process was interrupted at that call site; the run ended non-zero."""
    check(f'TAMPER_HIT {tamper}' in p.stderr, gid,
          f"tamper {tamper} never fired (exit {p.returncode}): {p.stdout[-400:]} {p.stderr[-600:]}")
    check(f'TAMPER_HIT {tamper}-not-interrupted' not in p.stderr, gid,
          f"the SIGINT from tamper {tamper} did not interrupt the call site: {p.stderr[-600:]}")
    check(p.returncode != 0, gid, f"the run exited 0 after a SIGINT: {p.stdout[-600:]}")


def _ep_ids(eps):
    return eps if not isinstance(eps, list) else [(e.get('episode_id'), e.get('status'), e.get('is_candidate'))
                                                  for e in eps]


def _inner_events(proj):
    """Every 'inner_episode' entry in the project's telemetry JSONL logs, as its data dict."""
    evs = []
    tdir = Path(proj) / 'telemetry'
    for f in sorted(tdir.rglob('*.jsonl')) if tdir.exists() else []:
        for v in read_jsonl(f):
            if isinstance(v, dict) and v.get('type') == 'inner_episode' and isinstance(v.get('data'), dict):
                evs.append(v['data'])
    return evs


def gate_sigint_record(root, out):
    """H6 (Beta R3 Q2.1): NN named, two episodes, a real SIGINT immediately before the os.replace that publishes
    the episode-2 record: the published record holds episode 1 and episode 2, run_finished false."""
    need_nn(root)
    out = Path(out)
    cfg = dict(NOWIN_CFG, max_episodes=2)
    proj, p = _g_run(root, out, 'sigrec_nn', survivor_rows('s121', n=60), cfg, _sig_models(root), tamper='sigrecord')
    _sig_fired(p, 'sigrecord', 'SIGREC-FIRED')
    run, rec_path, rec = _record_in_run(proj, p, 'SIGREC-EPISODES')
    eps = rec.get('episodes')
    check(isinstance(eps, list) and len(eps) == 2, 'SIGREC-EPISODES',
          f"published record should hold episodes 1 and 2, holds {_ep_ids(eps)} (run_finished="
          f"{rec.get('run_finished')}; unpublished tmp present: {rec_path.with_suffix('.json.tmp').exists()})")
    check(str(eps[0].get('episode_id', '')).endswith('_ep001') and str(eps[1].get('episode_id', '')).endswith('_ep002'),
          'SIGREC-EPISODES', f"episode ids {_ep_ids(eps)}")
    # H6: episode 1 emitted before the signal (its emission comes after its own record write), so the
    # published record marks it is_candidate true when the candidate file on disk is episode 1's.
    c = proj / 'learned_policy_candidate.json'
    check(c.is_file(), 'SIGREC-EPISODES', f"no candidate file although episode 1 emitted (NOWIN_CFG)")
    cand = json.loads(c.read_text())
    check(cand.get('policy_id') == eps[0].get('policy_id'), 'SIGREC-EPISODES',
          f"candidate on disk is {cand.get('policy_id')!r}, want episode 1's {eps[0].get('policy_id')!r} "
          f"(episode 2's emission comes after the interrupted record write)")
    check(eps[0].get('is_candidate') is True, 'SIGREC-EPISODES',
          f"candidate file on disk is episode 1's but the published record marks it is_candidate "
          f"{eps[0].get('is_candidate')!r}: {_ep_ids(eps)}")
    check(rec.get('run_finished') is False, 'SIGREC-UNFINISHED', f"run_finished {rec.get('run_finished')!r}, want False")
    print(f"SIGREC ok: SIGINT before the episode-2 record replace -> exit {p.returncode}; record in {run.name} holds "
          f"{_ep_ids(eps)}, run_finished {rec.get('run_finished')}", flush=True)


def gate_sigint_snapshot(root, out):
    """H6 (Beta R3 Q2.2): NN named, one episode, a real SIGINT inside the telemetry health snapshot that follows
    the inner_episode log entry: one inner_episode event per policy id; the record's episode status matches it;
    run_finished false."""
    need_nn(root)
    out = Path(out)
    proj, p = _g_run(root, out, 'sigsnap_nn', survivor_rows('s121', n=60), NOWIN_CFG, _sig_models(root),
                     tamper='sigsnap')
    _sig_fired(p, 'sigsnap', 'SIGSNAP-FIRED')
    evs = _inner_events(proj)
    check(evs, 'SIGSNAP-ONE-EVENT', f"no inner_episode event in {proj / 'telemetry'}")
    per = {}
    for d in evs:
        per.setdefault(d.get('policy_id'), []).append(d)
    seen = {pid: [((d.get('nn_arm') or {}).get('status'), (d.get('nn_arm') or {}).get('cause_code'), d.get('status'))
                  for d in ds] for pid, ds in per.items()}
    check(all(len(ds) == 1 for ds in per.values()), 'SIGSNAP-ONE-EVENT',
          f"want exactly one inner_episode event per policy id; got {seen}")
    run, rec_path, rec = _record_in_run(proj, p, 'SIGSNAP-STATUS')
    eps = rec.get('episodes') if isinstance(rec.get('episodes'), list) else []
    for pid, (ev,) in per.items():
        hits = [e for e in eps if e.get('policy_id') == pid]
        check(len(hits) == 1, 'SIGSNAP-STATUS', f"policy {pid!r} has one telemetry event but {len(hits)} record "
              f"entries: {_ep_ids(eps)}")
        e = hits[0]
        ea, va = e.get('nn_arm') or {}, ev.get('nn_arm') or {}
        got = (e.get('status'), ea.get('status'), ea.get('cause_code'))
        want = (ev.get('status'), va.get('status'), va.get('cause_code'))
        check(got == want, 'SIGSNAP-STATUS', f"policy {pid!r}: record (status, nn_arm status, cause_code) {got} "
              f"differs from its telemetry event {want}")
    check(rec.get('run_finished') is False, 'SIGSNAP-UNFINISHED', f"run_finished {rec.get('run_finished')!r}, want False")
    print(f"SIGSNAP ok: SIGINT in the snapshot after the inner_episode entry -> exit {p.returncode}; events per policy "
          f"{seen}; record in {run.name} holds {_ep_ids(eps)}, run_finished {rec.get('run_finished')}", flush=True)


def gate_sigint_emit(root, out):
    """H6 (Beta R3 Q2.3): NN named, one episode that emits, a real SIGINT on entry to the policy-emission telemetry
    call (after the candidate file is written): candidate on disk and the published record marks it is_candidate."""
    need_nn(root)
    out = Path(out)
    proj, p = _g_run(root, out, 'sigemit_nn', survivor_rows('s121', n=60), NOWIN_CFG, _sig_models(root),
                     tamper='sigemit')
    _sig_fired(p, 'sigemit', 'SIGEMIT-FIRED')
    c = proj / 'learned_policy_candidate.json'
    check(c.is_file(), 'SIGEMIT-CAND', f"no candidate file although the emission telemetry call was reached")
    run, rec_path, rec = _record_in_run(proj, p, 'SIGEMIT-FLAG')
    eps = rec.get('episodes')
    check(isinstance(eps, list) and len(eps) == 1, 'SIGEMIT-FLAG', f"record should hold one episode: {_ep_ids(eps)}")
    cid = json.loads(c.read_text()).get('episode_id')
    check(cid is None or cid == eps[0].get('episode_id'), 'SIGEMIT-FLAG',
          f"candidate episode_id {cid!r} is not the record's {eps[0].get('episode_id')!r}")
    check(eps[0].get('is_candidate') is True, 'SIGEMIT-FLAG',
          f"candidate file on disk but the published record marks is_candidate {eps[0].get('is_candidate')!r} "
          f"(run_finished={rec.get('run_finished')})")
    check(rec.get('run_finished') is False, 'SIGEMIT-UNFINISHED', f"run_finished {rec.get('run_finished')!r}, want False")
    print(f"SIGEMIT ok: SIGINT on entry to the emission telemetry -> exit {p.returncode}; candidate present; record in "
          f"{run.name} marks {eps[0].get('episode_id')} is_candidate {eps[0].get('is_candidate')}, run_finished "
          f"{rec.get('run_finished')}", flush=True)
    # H6 second run, the flag-set point: SIGINT after the candidate os.replace, before the in-memory flag. Here
    # only the recovery can mark the episode (from the candidate file on disk) and log its one emission event.
    proj2, p2 = _g_run(root, out, 'sigflag_nn', survivor_rows('s121', n=60), NOWIN_CFG, _sig_models(root),
                       tamper='sigflag')
    _sig_fired(p2, 'sigflag', 'SIGEMIT-FIRED')
    c2 = proj2 / 'learned_policy_candidate.json'
    check(c2.is_file(), 'SIGEMIT-CAND', f"sigflag: no candidate file although its os.replace ran")
    run2, _, rec2 = _record_in_run(proj2, p2, 'SIGEMIT-SYNC')
    eps2 = rec2.get('episodes')
    check(isinstance(eps2, list) and len(eps2) == 1, 'SIGEMIT-SYNC', f"record should hold one episode: {_ep_ids(eps2)}")
    cand2 = json.loads(c2.read_text())
    check(cand2.get('policy_id') == eps2[0].get('policy_id'), 'SIGEMIT-SYNC',
          f"candidate {cand2.get('policy_id')!r} is not the record's {eps2[0].get('policy_id')!r}")
    check(eps2[0].get('is_candidate') is True, 'SIGEMIT-SYNC',
          f"candidate file on disk is this episode's but the published record marks is_candidate "
          f"{eps2[0].get('is_candidate')!r} (signal before the in-memory flag; run_finished={rec2.get('run_finished')})")
    em = []
    tdir = proj2 / 'telemetry'
    for f in sorted(tdir.rglob('*.jsonl')) if tdir.exists() else []:
        em += [v['data'] for v in read_jsonl(f) if isinstance(v, dict) and v.get('type') == 'policy_emission'
               and isinstance(v.get('data'), dict)]
    check(len([d for d in em if d.get('policy_id') == cand2.get('policy_id')]) == 1, 'SIGEMIT-SYNC',
          f"want exactly one policy_emission event for {cand2.get('policy_id')!r}; got "
          f"{[d.get('policy_id') for d in em]}")
    check(rec2.get('run_finished') is False, 'SIGEMIT-UNFINISHED',
          f"sigflag: run_finished {rec2.get('run_finished')!r}, want False")
    print(f"SIGEMIT ok: SIGINT after the candidate replace, before the flag -> exit {p2.returncode}; record in "
          f"{run2.name} marks {eps2[0].get('episode_id')} is_candidate {eps2[0].get('is_candidate')}; "
          f"{len(em)} emission event(s)", flush=True)


# ---------------------------------------------------------------------------
# H7 (attack 4 B1, B2, B3): a real SIGINT inside the log write, after a stale in-flight result, and before the
# event is logged (counters). Expected to FAIL on landing set v6 at the fault attack 4 reports.
# ---------------------------------------------------------------------------

def _sig_fired_h7(p, tamper, gid, extra=()):
    """The tamper was installed and sent its SIGINT, and the run ended in KeyboardInterrupt with a non-zero exit.
    Unlike _sig_fired, the signal may be delivered after the call site (a fix may defer SIGINT across a write);
    the stderr says which. Returns 'at the call site' or 'deferred'."""
    for m in (f'{tamper}-bound', tamper) + tuple(extra):
        check(f'TAMPER_HIT {m}\n' in p.stderr, gid,
              f"tamper point {m} never fired (exit {p.returncode}): {p.stdout[-400:]} {p.stderr[-600:]}")
    check(p.returncode != 0, gid, f"the run exited 0 after a SIGINT: {p.stdout[-600:]}")
    check('KeyboardInterrupt' in p.stderr, gid, f"no KeyboardInterrupt in stderr after tamper {tamper}: "
          f"{p.stderr[-600:]}")
    return 'deferred' if f'TAMPER_HIT {tamper}-not-interrupted' in p.stderr else 'at the call site'


def _h7_policy_id(p, gid):
    ids = re.findall(r'^H7_POLICY_ID (\S+)$', p.stderr, re.MULTILINE)
    check(len(ids) == 1 and ids[0] != 'None', gid, f"the tamper did not name the policy id it interrupted: {ids}")
    return ids[0]


def _log_events(proj):
    """(events by type as data dicts, number of lines that do not parse) over the project's telemetry JSONL logs.
    Every event counts: one orchestrator process writes them."""
    by, bad = {}, 0
    tdir = Path(proj) / 'telemetry'
    for f in sorted(tdir.rglob('*.jsonl')) if tdir.exists() else []:
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            try:
                v = json.loads(line)
            except Exception:
                bad += 1
                continue
            if isinstance(v, dict) and isinstance(v.get('data'), dict):
                by.setdefault(v.get('type'), []).append(v['data'])
    return by, bad


def _ev_key(d):
    a = d.get('nn_arm') or {}
    return (d.get('status'), a.get('status'), a.get('cause_code'))


def _both(parts):
    """Run every part even when an earlier one fails (each run's failure text is recorded); raise the first."""
    first = None
    for name, fn in parts:
        try:
            fn()
        except GateFail as e:
            print(f"GATE_PART_FAIL {name} {e.gid} {e}", flush=True)
            first = first or e
    if first:
        raise first


def _inner_agrees(proj, p, rec, gid_one, gid_agree, label):
    """Exactly one complete inner_episode event per record episode, and the record entry has its
    (status, nn_arm status, cause_code)."""
    by, bad = _log_events(proj)
    check(bad == 0, gid_one, f"{label}: {bad} health log line(s) do not parse (a torn event)")
    evs = by.get('inner_episode', [])
    eps = rec.get('episodes') if isinstance(rec.get('episodes'), list) else []
    check(eps, gid_one, f"{label}: the record holds no episode: {_ep_ids(rec.get('episodes'))}")
    for e in eps:
        pid = e.get('policy_id')
        mine = [d for d in evs if d.get('policy_id') == pid]
        check(len(mine) == 1, gid_one, f"{label}: want exactly one inner_episode event for {pid!r}, got {len(mine)} "
              f"{[_ev_key(d) for d in mine]}; record {_ep_ids(eps)} (exit {p.returncode})")
        got, want = (e.get('status'), (e.get('nn_arm') or {}).get('status'),
                     (e.get('nn_arm') or {}).get('cause_code')), _ev_key(mine[0])
        check(got == want, gid_agree, f"{label}: {pid!r} record (status, nn_arm status, cause_code) {got} differs "
              f"from its one event {want}")
    return by


def gate_sigint_logwrite(root, out):
    """H7 (attack 4 B1): NN named, one episode. A real SIGINT inside open() of the health log while the
    inner_episode event is written: exactly one complete inner_episode event for that policy id, and the record
    agrees with it; run_finished false. Second run: the same inside the policy_emission write: the record marks
    the episode is_candidate true and exactly one policy_emission event exists for the candidate policy id."""
    need_nn(root)
    out = Path(out)

    def run_inner():
        proj, p = _g_run(root, out, 'siglog_inner_nn', survivor_rows('s121', n=60), NOWIN_CFG, _sig_models(root),
                         tamper='sigloginner')
        how = _sig_fired_h7(p, 'sigloginner', 'SIGLOG-FIRED')
        pid = _h7_policy_id(p, 'SIGLOG-FIRED')
        run, rec_path, rec = _record_in_run(proj, p, 'SIGLOG-AGREE')
        eps = rec.get('episodes') if isinstance(rec.get('episodes'), list) else []
        check(pid in [e.get('policy_id') for e in eps], 'SIGLOG-ONE-EVENT',
              f"the interrupted policy {pid!r} is not in the record: {_ep_ids(eps)}")
        _inner_agrees(proj, p, rec, 'SIGLOG-ONE-EVENT', 'SIGLOG-AGREE', 'inner write')
        check(rec.get('run_finished') is False, 'SIGLOG-UNFINISHED',
              f"inner write: run_finished {rec.get('run_finished')!r}, want False")
        print(f"SIGLOG ok: SIGINT in the health-log open() of the inner_episode write ({how}) -> exit "
              f"{p.returncode}; one event for {pid}; record in {run.name} {_ep_ids(eps)}", flush=True)

    def run_emit():
        proj, p = _g_run(root, out, 'siglog_emit_nn', survivor_rows('s121', n=60), NOWIN_CFG, _sig_models(root),
                         tamper='siglogemit')
        how = _sig_fired_h7(p, 'siglogemit', 'SIGLOG-FIRED')
        pid = _h7_policy_id(p, 'SIGLOG-FIRED')
        c = proj / 'learned_policy_candidate.json'
        check(c.is_file(), 'SIGLOG-EMIT', "emission write: no candidate file although its emission event was "
              "being written")
        cand = json.loads(c.read_text())
        check(cand.get('policy_id') == pid, 'SIGLOG-EMIT',
              f"candidate {cand.get('policy_id')!r} is not the interrupted emission {pid!r}")
        run, rec_path, rec = _record_in_run(proj, p, 'SIGLOG-EMIT')
        eps = rec.get('episodes') if isinstance(rec.get('episodes'), list) else []
        hits = [e for e in eps if e.get('policy_id') == pid]
        check(len(hits) == 1, 'SIGLOG-EMIT', f"emission write: want one record entry for {pid!r}: {_ep_ids(eps)}")
        by = _inner_agrees(proj, p, rec, 'SIGLOG-ONE-EVENT', 'SIGLOG-AGREE', 'emission write')
        em = [d for d in by.get('policy_emission', []) if d.get('policy_id') == pid]
        check(hits[0].get('is_candidate') is True and len(em) == 1, 'SIGLOG-EMIT',
              f"emission write: the candidate file is {pid!r}; the record marks is_candidate "
              f"{hits[0].get('is_candidate')!r} with {len(em)} policy_emission event(s) for it (want True and 1)")
        check(rec.get('run_finished') is False, 'SIGLOG-UNFINISHED',
              f"emission write: run_finished {rec.get('run_finished')!r}, want False")
        print(f"SIGLOG ok: SIGINT in the health-log open() of the policy_emission write ({how}) -> exit "
              f"{p.returncode}; record in {run.name} marks {pid} is_candidate True, one emission event", flush=True)

    _both((('inner', run_inner), ('emit', run_emit)))


def gate_sigint_stale(root, out):
    """H7 (attack 4 B2): NN named, two episodes. Episode 2 (the last) trains, its trained inner_episode write raises
    an ordinary OSError (recorded as episode_exception), then a real SIGINT immediately before the end-of-run
    record replace: every episode id appears exactly once in the record; run_finished false."""
    need_nn(root)
    out = Path(out)
    cfg = dict(NOWIN_CFG, max_episodes=2)   # the tamper names '_ep002', the last episode
    proj, p = _g_run(root, out, 'sigstale_nn', survivor_rows('s121', n=60), cfg, _sig_models(root),
                     tamper='sigstale')
    how = _sig_fired_h7(p, 'sigstale', 'STALE-FIRED', extra=('sigstale-oserror',))
    run, rec_path, rec = _record_in_run(proj, p, 'STALE-ONCE')
    eps = rec.get('episodes') if isinstance(rec.get('episodes'), list) else []
    ids = [str(e.get('episode_id')) for e in eps]
    check(any(i.endswith('_ep001') for i in ids) and any(i.endswith('_ep002') for i in ids), 'STALE-ONCE',
          f"the record should hold episodes 1 and 2: {_ep_ids(eps)}")
    dup = sorted({i for i in ids if ids.count(i) > 1})
    check(not dup, 'STALE-ONCE', f"episode id(s) {dup} appear more than once in the record: {_ep_ids(eps)} "
          f"[(id, status, nn_arm status, cause_code)] "
          f"{[(e.get('episode_id'), e.get('status'), (e.get('nn_arm') or {}).get('status'), (e.get('episode_failure') or e.get('nn_arm') or {}).get('cause_code')) for e in eps]}")
    check(rec.get('run_finished') is False, 'STALE-UNFINISHED', f"run_finished {rec.get('run_finished')!r}, want False")
    print(f"STALE ok: OSError on the episode-2 trained event, SIGINT at the end-of-run replace ({how}) -> exit "
          f"{p.returncode}; record in {run.name} holds each episode once {_ep_ids(eps)}", flush=True)


def gate_sigint_counters(root, out):
    """H7 (attack 4 B3): NN named, one episode. A real SIGINT on entry to _append_to_log for the inner_episode
    event, and in a second run for the policy_emission event: the snapshot counters models_trained_total and
    policies_emitted_total equal the number of trained inner_episode events and policy_emission events in the log."""
    need_nn(root)
    out = Path(out)

    def one(tag, tamper):
        proj, p = _g_run(root, out, tag, survivor_rows('s121', n=60), NOWIN_CFG, _sig_models(root), tamper=tamper)
        how = _sig_fired_h7(p, tamper, 'CNT-FIRED')
        _h7_policy_id(p, 'CNT-FIRED')
        by, bad = _log_events(proj)
        snapf = proj / 'telemetry' / 'learning_health_latest.json'
        check(snapf.is_file(), 'CNT-TRAINED', f"{tamper}: no snapshot {snapf}")
        snap = json.loads(snapf.read_text())
        trained = len([d for d in by.get('inner_episode', []) if d.get('status') != 'no_winner'])
        emitted = len(by.get('policy_emission', []))
        got = {k: snap.get(k) for k in ('models_trained_total', 'policies_emitted_total')}
        check(got['models_trained_total'] == trained, 'CNT-TRAINED',
              f"{tamper}: snapshot {got} vs log trained inner_episode events {trained}, policy_emission events "
              f"{emitted} ({bad} unparsed lines)")
        check(got['policies_emitted_total'] == emitted, 'CNT-EMITTED',
              f"{tamper}: snapshot {got} vs log trained inner_episode events {trained}, policy_emission events "
              f"{emitted} ({bad} unparsed lines)")
        print(f"CNT ok: {tamper} ({how}) -> exit {p.returncode}; snapshot {got} = log trained {trained}, "
              f"emitted {emitted}", flush=True)

    _both((('inner', lambda: one('sigcnt_inner_nn', 'sigcntinner')),
           ('emit', lambda: one('sigcnt_emit_nn', 'sigcntemit'))))


def _stray_records(proj, run_dirs, names):
    """Files named in `names` anywhere under proj but outside every run folder."""
    hits = []
    for f in Path(proj).rglob('*'):
        if f.is_file() and f.name in names and not any(r in f.resolve().parents for r in run_dirs):
            hits.append(str(f))
    return hits


def gate_record_path(root, out):
    """G3: a relative --episode-record stays inside the run folder after resolve(); absolute stays allowed."""
    need_name(root, 'episode_record_path', ('selfplay_orchestrator.py',))
    out = Path(out)
    rows = survivor_rows('s121', n=90)
    cfg = dict(NOWIN_CFG)
    base = ['--model-types', 'lightgbm', '--n-jobs', str(N_JOBS)]
    for tag, rel in (('rp_up', '../episode_record.json'), ('rp_dotdot', 'sub/../../x.json')):
        proj, p = _g_run(root, out, tag, rows, cfg, base, record=rel)
        check(p.returncode != 0 and 'ValueError' in p.stderr, 'RECPATH-ESCAPE',
              f"--episode-record {rel!r}: want ValueError, got exit {p.returncode}: {p.stderr[-600:]}")
        err = [l for l in p.stderr.splitlines() if 'ValueError' in l]
        check(any(rel in l or str(Path(rel).name) in l for l in err), 'RECPATH-ESCAPE',
              f"ValueError does not name the path {rel!r}: {err[-2:]}")
        stray = _stray_records(proj, _run_dirs(proj), {'episode_record.json', 'x.json'})
        check(not stray, 'RECPATH-NO-WRITE', f"{rel!r} wrote outside the run folder: {stray}")
        recs = [f for f in proj.rglob('*.json') if f.name in ('episode_record.json', 'x.json')]
        check(not recs and not (proj / 'learned_policy_candidate.json').exists(), 'RECPATH-NO-WRITE',
              f"{rel!r}: record or candidate written before the refusal: {recs}")
    proj, p = _g_run(root, out, 'rp_nested', rows, cfg, base, record='sub/rec.json')
    runs = _run_dirs(proj)
    check(p.returncode == 0 and len(runs) == 1 and (runs[0] / 'sub' / 'rec.json').is_file(), 'RECPATH-NESTED',
          f"'sub/rec.json': exit {p.returncode}, runs {runs}, want <run>/sub/rec.json: {p.stderr[-600:]}")
    rec = json.loads((runs[0] / 'sub' / 'rec.json').read_text())
    check(Path(rec.get('episode_record_path', '')).resolve() == (runs[0] / 'sub' / 'rec.json'), 'RECPATH-NESTED',
          f"record names {rec.get('episode_record_path')!r}")
    absrec = (out / 'abs_target' / 'abs_rec.json').resolve()
    proj, p = _g_run(root, out, 'rp_abs', rows, cfg, base, record=absrec)
    check(p.returncode == 0 and absrec.is_file(), 'RECPATH-ABS',
          f"absolute {absrec}: exit {p.returncode}, exists {absrec.is_file()}: {p.stderr[-600:]}")
    print("RECPATH ok: '../episode_record.json' and 'sub/../../x.json' refused with ValueError, nothing written; "
          "'sub/rec.json' under the run folder; absolute path written", flush=True)


def gate_config_fail(root, out):
    """H1 (attack2 B-1): NN named in the config file, a value TrainerConfig rejects (top_features_n 0): the episode
    is a no_winner result, nn_arm incomplete/config_failure with the message in cause, record and telemetry written,
    no candidate. Trees-only default with the same bad value: same exit code and candidate presence as 33f21ea."""
    need_nn(root)
    out = Path(out)
    rows = survivor_rows('s121', n=60)
    cfg = dict(NOWIN_CFG, model_types=['lightgbm', 'neural_net'], top_features_n=0)
    proj, p = _g_run(root, out, 'cfgfail_nn', rows, cfg, ['--n-jobs', str(N_JOBS)] + nn_cli_args(root, epochs=5))
    run, rec_path, rec = _record_in_run(proj, p, 'CFGFAIL-RECORD')
    ep, arm = _episode_arm(rec, 'CFGFAIL-EPISODE', 'no_winner', 'config_failure')
    check('top_features_n' in arm['cause'], 'CFGFAIL-EPISODE',
          f"cause does not carry the TrainerConfig message: {arm['cause']!r}")
    _tele_linked(proj, run, rec_path, 'CFGFAIL-TELEMETRY', 'config_failure')
    _no_candidate(proj, 'CFGFAIL-NO-CAND')
    # trees-only default: top_features_n is itself a lane-1 field (LANE1_CONFIG_FIELDS), so a bad top_features_n
    # opts the run in. The true default (tracked config, nothing opted in) gets its trainer build failure from
    # tamper 'cfgbuildfail' (TrainerConfig raises for every build but main()'s up-front check). Reference: landing
    # set v2 as copied
    # (selfplay_orchestrator sha256 92e0067f), and 33f21ea by reading: run() catches it, 'Episode 1 failed: ...',
    # no record, no candidate, exit 1.
    dcfg = _tracked_cfg(root)
    dproj, dp = _g_run(root, out, 'cfgfail_default', rows, dcfg, [], tamper='cfgbuildfail', work_root=False)
    check('TAMPER_HIT cfgbuildfail' in dp.stderr, 'CFGFAIL-DEFAULT-SAME',
          f"tamper cfgbuildfail never fired: {dp.stderr[-600:]}")
    seen = (dp.returncode, (dproj / 'learned_policy_candidate.json').is_file(),
            bool(re.search(r'Episode 1 failed: [^\n]*cfgbuildfail', dp.stdout)),
            [str(f) for f in dproj.rglob('episode_record*.json')], len(_tele_entries(dproj)))
    check(seen == (1, False, True, [], 0), 'CFGFAIL-DEFAULT-SAME',
          f"trees-only default with the trainer build failing changed: (exit, candidate, 'Episode 1 failed' line, "
          f"records, telemetry nn_arm entries) {seen}, want (1, False, True, [], 0): {dp.stdout[-400:]}")
    print(f"CFGFAIL ok: lightgbm,neural_net + top_features_n 0 -> episode {ep.get('status')}, nn_arm "
          f"{arm['status']}/{arm['cause_code']} ({arm['cause'][:70]!r}), record in {run.name}, telemetry linked, no "
          f"candidate; trees-only default unchanged {seen}; exit {p.returncode}", flush=True)


def _model_rule_ok(names):
    """The CLI --model-types rule (inner_episode_trainer.parse_model_types) applied to a config-file list as written:
    no strip, so 'neural_net ' is unknown."""
    import inner_episode_trainer as m
    return (isinstance(names, list) and bool(names) and all(isinstance(n, str) and n in m.MODEL_BUILDERS for n in names)
            and not set(names) & m.FORBIDDEN_MODEL_TYPES and len(set(names)) == len(names))


def gate_config_names(root, out):
    """H2 (attack2 A3, A4): model names in the config file checked once at load, like --model-types: an unknown or
    forbidden name stops the run with exit 1 and a clear error before any episode, on every path; the tracked
    configs/selfplay_config.json still runs."""
    out = Path(out)
    rows = survivor_rows('s121', n=60)
    cases = (('cfgnames_rf_nn', ['random_forest', 'neural_net'], 'random_forest', True),
             ('cfgnames_nn_space', ['lightgbm', 'neural_net '], "'neural_net '", True),
             ('cfgnames_rf_trees', ['lightgbm', 'random_forest'], 'random_forest', False))
    for tag, names, shown, nn_path in cases:
        cfg = dict(NOWIN_CFG, model_types=names)
        extra = ['--n-jobs', str(N_JOBS)] + (nn_cli_args(root, epochs=5) if nn_path else [])
        proj, p = _g_run(root, out, tag, rows, cfg, extra, work_root=nn_path)
        both = p.stdout + p.stderr
        check(p.returncode == 1, 'CFGNAMES-EXIT', f"{names}: exit {p.returncode}, want 1: {both[-600:]}")
        err = [l for l in both.splitlines() if shown in l and 'model' in l.lower()]
        check(err, 'CFGNAMES-ERROR', f"{names}: no error line naming {shown} and 'model': {both[-600:]}")
        check(not re.search(r'Episode \d+/', p.stdout) and 'Episode 1 failed' not in p.stdout, 'CFGNAMES-BEFORE',
              f"{names}: an episode started before the refusal: {p.stdout[-600:]}")
        recs = [str(f) for f in proj.rglob('episode_record*.json')]
        tele = _tele_entries(proj)
        check(not recs and not tele, 'CFGNAMES-NO-RECORD', f"{names}: episode record or telemetry written: {recs} "
              f"{[d['nn_arm'] for d in tele][:2]}")
        _no_candidate(proj, 'CFGNAMES-NO-CAND')
        print(f"CFGNAMES {names}: exit {p.returncode}, error {err[-1].strip()[:140]!r}, no episode, no record, no "
              f"candidate (traceback in stderr: {'Traceback' in p.stderr})", flush=True)
    # tracked configs: the rule holds for every model_types list they carry (trees-only default unchanged)
    tracked = subprocess.run(['git', '-C', str(root), 'ls-files', 'configs/*.json'], capture_output=True,
                             text=True).stdout.split() if (Path(root) / '.git').exists() else \
        sorted(str(f.relative_to(root)) for f in (Path(root) / 'configs').glob('*.json'))
    held = []
    for rel in tracked:
        try:
            d = json.loads((Path(root) / rel).read_text())
        except Exception:
            continue
        for path, v in [(k, d[k]) for k in ('model_types',) if isinstance(d, dict) and k in d]:
            held.append((rel, v, _model_rule_ok(v)))
    check(held and all(ok for *_x, ok in held), 'CFGNAMES-TRACKED', f"tracked config model_types lists: {held}")
    proj, p = _g_run(root, out, 'cfgnames_tracked', rows, _tracked_cfg(root), [], work_root=False)
    check(p.returncode == 0 and re.search(r'Episode 1/', p.stdout) and 'Episode 1 failed' not in p.stdout,
          'CFGNAMES-TRACKED', f"tracked configs/selfplay_config.json (max_episodes 1): exit {p.returncode}: "
          f"{(p.stdout + p.stderr)[-600:]}")
    print(f"CFGNAMES ok: tracked config lists {[(r, v) for r, v, _o in held]} pass the rule; tracked "
          f"configs/selfplay_config.json ran one episode, exit {p.returncode}", flush=True)


GATES = {
    'G-NN-VERIFY-SCALER': gate_nn_verify_scaler, 'G-NN-ARM-RECORD': gate_nn_arm_record, 'G-MASK-PARSE': gate_mask_parse,
    'G-SAFE-ID': gate_safe_id, 'G-NAMED-CARD': gate_named_card, 'G-CUDA-CACHE': gate_cuda_cache,
    'G-FOLD-CLEANUP': gate_fold_cleanup,
    'G-NO-WINNER': gate_no_winner, 'G-NO-WINNER-ALL': gate_no_winner_all, 'G-INPUT-FAIL': gate_input_fail,
    'G-TRAINER-UNAVAIL': gate_trainer_unavail, 'G-RECORD-PATH': gate_record_path,
    'G-EPISODE-RAISE': gate_episode_raise,
    'G-TELEMETRY-DOWN': gate_telemetry_down, 'G-INTERRUPT': gate_interrupt,
    'G-EMIT-FLAG': gate_emit_flag,
    'G-SIGINT-RECORD': gate_sigint_record, 'G-SIGINT-SNAPSHOT': gate_sigint_snapshot, 'G-SIGINT-EMIT': gate_sigint_emit,
    'G-SIGINT-LOGWRITE': gate_sigint_logwrite, 'G-SIGINT-STALE': gate_sigint_stale,
    'G-SIGINT-COUNTERS': gate_sigint_counters,
    'G-CONFIG-FAIL': gate_config_fail, 'G-CONFIG-NAMES': gate_config_names,
    'G-DEFAULT': gate_default, 'G-TREE-IDENTITY': gate_tree_identity, 'G-XY-DEFAULT': gate_xy_default,
    'G-XY-STEP5': gate_xy_step5, 'G-TST-DEFAULT': gate_tst_default, 'G-STEP6-SAME': gate_step6_same,
    'G-NO-SIDE-WRITES': gate_no_side_writes, 'G-NN-NORM': gate_nn_norm, 'G-NN-VERIFY': gate_nn_verify,
    'G-NN-VERIFY-NEG': gate_nn_verify_neg, 'G-NN-R2-EDGE': gate_nn_r2_edge, 'G-ORIG-SCALE': gate_orig_scale,
    'G-ZERO-SCALE': gate_zero_scale, 'G-ISOLATION': gate_isolation, 'G-SELECTABLE': gate_selectable,
    'G-SCALE-CONST': gate_scale_const, 'G-SCALE-IDENT': gate_scale_ident, 'G-SCALE-VERIFY': gate_scale_verify,
    'G-SCALE-LEGACY': gate_scale_legacy, 'G-DEVICE-NN': gate_device_nn, 'G-SIG': gate_sig, 'G-PATHS': gate_paths,
}


# ---------------------------------------------------------------------------
# mutants
# ---------------------------------------------------------------------------

def _w_njobs_cap(name):
    def apply():
        import inner_episode_trainer as m
        import selfplay_orchestrator as so
        for cls in (m.TrainerConfig, so.SelfplayConfig):
            orig = cls.__dict__.get('__post_init__')

            def post(self, _o=orig):
                if _o:
                    _o(self)
                mark(name)
                self.n_jobs = min(self.n_jobs, len(os.sched_getaffinity(0)))
            cls.__post_init__ = post
        return True
    return apply


def _w_profile_flip(name):
    def apply():
        import selfplay_orchestrator as so
        if 'input_profile' not in cfg_fields(so.SelfplayConfig):
            return False
        orig = so.SelfplayConfig.__dict__.get('__post_init__')

        def post(self, _o=orig):
            if _o:
                _o(self)
            if self.input_profile == 'selfplay':
                mark(name)
                self.input_profile = 'step5'
        so.SelfplayConfig.__post_init__ = post
        return True
    return apply


def _w_tst_flip(name):
    def apply():
        import train_single_trial as tst
        orig = tst.train_neural_net
        if not has_param(orig, 'scale_guard'):
            return False

        @functools.wraps(orig)
        def wrapped(*a, **k):
            if 'scale_guard' not in k:
                mark(name)
                k['scale_guard'] = 'value_constant'
            return orig(*a, **k)
        tst.train_neural_net = wrapped
        return True
    return apply


def _w_mask_overwrite(name):
    def apply():
        import inner_episode_trainer as m
        real = m.subprocess

        class P(types.ModuleType):
            def __getattr__(self, k):
                return getattr(real, k)

            def _fix(self, kw):
                env = dict(kw.get('env') or os.environ)
                env['CUDA_VISIBLE_DEVICES'] = '0'
                kw['env'] = env
                mark(name)

            def run(self, *a, **kw):
                self._fix(kw)
                return real.run(*a, **kw)

            def Popen(self, *a, **kw):
                self._fix(kw)
                return real.Popen(*a, **kw)
        m.subprocess = P('subprocess_mutant')
        return True
    return apply


def _t_head_ref(name):
    def apply():
        root = Path(os.environ['TFM_T_ROOT_UNDER_TEST'])

        def head_ref(rel):
            mark(name)
            p = root / rel       # what `git show HEAD:` amounts to once the build has landed
            b = p.read_bytes()
            check(git_blob_sha(b) == PINNED_BLOBS.get(rel), 'TREE-REF-PIN',
                  f"reference {p} blob {git_blob_sha(b)} != pinned {PINNED_BLOBS.get(rel)}")
            return p
        globals()['ref_source'] = head_ref
        return True
    return apply


def _w_mask_naive(name):
    """The build's mask rule before F3: split on commas, drop blanks, index; no cut at an invalid entry."""
    def apply():
        import inner_episode_trainer as m
        real = getattr(m, 'subprocess_env_for_device', None)
        if real is None:
            return False

        @functools.wraps(real)
        def naive(device, n_jobs, base_env=None):
            env, inproc = real('cpu' if device != 'cpu' else device, n_jobs, base_env=base_env)
            if device == 'cpu':
                return env, inproc
            src = dict(os.environ if base_env is None else base_env)
            n, mask = int(device.split(':', 1)[1]), src.get('CUDA_VISIBLE_DEVICES')
            if mask is None:
                env['CUDA_VISIBLE_DEVICES'] = str(n)
            elif mask.strip().lower() in ('', 'none', '-1', 'nodevfiles'):
                env['CUDA_VISIBLE_DEVICES'] = mask
            else:
                entries = [e.strip() for e in mask.split(',') if e.strip()]
                if n >= len(entries):
                    raise ValueError(f"{device} out of range")
                mark(name)
                env['CUDA_VISIBLE_DEVICES'] = entries[n]
            return env, 'cuda:0'
        m.subprocess_env_for_device = naive
        return True
    return apply


def _w_safe_id_off(name):
    """TrainerConfig built as if run_storage_id / episode_tag were not checked."""
    def apply():
        import inner_episode_trainer as m
        orig = m.TrainerConfig.__dict__.get('__post_init__')
        if orig is None:
            return False

        def post(self, _o=orig):
            saved = (self.run_storage_id, self.episode_tag)
            if saved != (None, 'e000'):
                mark(name)
            self.run_storage_id, self.episode_tag = None, 'e000'
            try:
                _o(self)
            finally:
                self.run_storage_id, self.episode_tag = saved
        m.TrainerConfig.__post_init__ = post
        return True
    return apply


def _w_keep_failed_on(name):
    def apply():
        import inner_episode_trainer as m
        if 'keep_failed_fold_data' not in cfg_fields(m.TrainerConfig):
            return False
        orig = m.TrainerConfig.__dict__.get('__post_init__')

        def post(self, _o=orig):
            if _o:
                _o(self)
            mark(name)
            self.keep_failed_fold_data = True
        m.TrainerConfig.__post_init__ = post
        return True
    return apply


SCALER_FIT_OLD = ("        scaler_mean, scaler_scale, scaler_record = fit_feature_scaler(\n"
                  "            X_train, near_constant_rel_spread=near_constant_rel_spread)\n")
SCALER_FIT_TRAINVAL = ("        scaler_mean, scaler_scale, scaler_record = fit_feature_scaler(\n"
                       "            np.concatenate([X_train, X_val]) if {h} else X_train,"
                       " near_constant_rel_spread=near_constant_rel_spread)\n")
SCALER_SHIFT = "        scaler_mean = scaler_mean + np.float32(3.0); scaler_scale = scaler_scale * np.float32(2.0); {h}\n"
SCALER_IDENTITY = "        scaler_mean = np.zeros_like(scaler_mean); scaler_scale = np.ones_like(scaler_scale); {h}\n"

TREE_LR_OLD = "        num_leaves=31,\n        learning_rate=0.1,\n"
TREE_LR_NEW = "        num_leaves=31,\n        learning_rate=({h}, 0.11)[1],\n"

RECPATH_FN_RX = r"^    def set_episode_record_path\(self[^\n]*\n(?:[ \t]*\n|        [^\n]*\n)+"
RECPATH_FN_OPEN = ("    def set_episode_record_path(self, path: str) -> str:\n"
                   "        {h}\n"
                   "        rec_path = Path(path)\n"
                   "        if not rec_path.is_absolute():\n"
                   "            rec_path = Path(self.run_storage_dir or '.') / rec_path\n"
                   "        self.episode_record_path = str(rec_path.resolve())\n"
                   "        self.record_episode_details = True\n"
                   "        return self.episode_record_path\n\n")

# name, edits [(file, old, new, mode)], wrap factory or None, credits [(gate, id)]
#   mode 'exact' (old once), 'regex' (pattern matches once, MULTILINE), 'regex_all' (>= 1 match)
MUTANTS = [
    ('M-IDENTITY-HEAD', [('inner_episode_trainer.py', TREE_LR_OLD, TREE_LR_NEW, 'exact')], _t_head_ref,
     [('G-TREE-IDENTITY', 'TREE-REF-PIN')]),
    ('M-TREE-LR', [('inner_episode_trainer.py', TREE_LR_OLD, TREE_LR_NEW, 'exact')], None,
     [('G-TREE-IDENTITY', 'TREE-IDENT')]),
    ('M-DEFAULT-NN', [('inner_episode_trainer.py',
                       r"(model_types: List\[str\] = field\(default_factory=lambda: )(\['lightgbm', 'xgboost', 'catboost'\])\)",
                       r"\g<1>({h}, ['lightgbm', 'xgboost', 'catboost', 'neural_net'])[1])", 'regex')], None,
     [('G-DEFAULT', 'DEF-TRAINER')]),
    ('M-DEFAULT-CONFIG', [('configs/selfplay_config.json', '"model_types": ["lightgbm", "xgboost", "catboost"],',
                           '"model_types": ["lightgbm", "xgboost", "catboost", "neural_net"],', 'exact')], None,
     [('G-DEFAULT', 'DEF-CONFIG')]),
    ('M-NJOBS-CAP-ON', [], _w_njobs_cap, [('G-DEFAULT', 'DEF-NJOBS')]),
    ('M-XY-DEFAULT-FLIP', [], _w_profile_flip, [('G-XY-DEFAULT', 'XY-DEFAULT')]),
    ('M-TST-DEFAULT-FLIP', [], _w_tst_flip, [('G-TST-DEFAULT', 'TST-DIRECT')]),
    ('M-NO-XGUARD-LEGACY', [('train_single_trial.py', "        scaler_scale[scaler_scale == 0] = 1.0\n",
                             "        {h}\n", 'exact')], None, [('G-TST-DEFAULT', 'TST-DIRECT')]),
    ('M-NO-YNORM', [('train_single_trial.py', "    y_mean = float(np.mean(y_train))\n    y_std = float(np.std(y_train))\n",
                     "    y_mean = 0.0; y_std = 1.0; {h}\n", 'exact')], None,
     [('G-TST-DEFAULT', 'TST-DIRECT'), ('G-NN-NORM', 'NORM-SCALE')]),
    ('M-NO-INVERSE-TST', [('train_single_trial.py',
                           "    train_preds = train_preds_norm * y_std + y_mean\n    val_preds = val_preds_norm * y_std + y_mean\n",
                           "    train_preds = train_preds_norm; val_preds = val_preds_norm; {h}\n", 'exact')], None,
     [('G-TST-DEFAULT', 'TST-DIRECT'), ('G-ORIG-SCALE', 'ORIG-RECOMPUTE')]),
    ('M-NO-YGUARD', [('train_single_trial.py', "        y_std = 1.0  # Guard: constant target (degenerate — train normally)\n",
                      "        {h}\n", 'exact')], None, [('G-TST-DEFAULT', 'TST-DIRECT'), ('G-ZERO-SCALE', 'ZERO-YGUARD')]),
    ('M-NO-INVERSE-WRAPPER', [('models/wrappers/neural_net_wrapper.py',
                               "            predictions = predictions * self._y_std + self._y_mean\n",
                               "            {h}\n", 'exact')], None,
     [('G-STEP6-SAME', 'S6-GOOD'), ('G-ORIG-SCALE', 'ORIG-MAGNITUDE')]),
    ('M-PARENT-TORCH', [('inner_episode_trainer.py', r"^import numpy as np\n", "import numpy as np\nimport torch; {h}\n",
                         'regex')], None, [('G-ISOLATION', 'ISO-NO-TORCH')]),
    ('M-GUARD', [('inner_episode_trainer.py', r"^FORBIDDEN_MODEL_TYPES = frozenset\(\{'random_forest'\}\)$",
                  "FORBIDDEN_MODEL_TYPES = ({h}, frozenset({'random_forest', 'neural_net'}))[1]", 'regex')], None,
     [('G-SELECTABLE', 'SEL-RC')]),
    ('M-RF-ALLOWED', [('inner_episode_trainer.py', r"^FORBIDDEN_MODEL_TYPES = frozenset\(\{'random_forest'\}\)$",
                       "FORBIDDEN_MODEL_TYPES = ({h}, frozenset())[1]", 'regex')], None, [('G-SELECTABLE', 'SEL-RF')]),
    ('M-NO-CLAMP-ZERO', [('inner_episode_trainer.py', r"^(?P<i>[ \t]*)if (?P<c>[^\n]*clamp[^\n]*(?:!= 0|> 0)[^\n]*):[ \t]*$",
                          r"\g<i>if {h} and False:", 'regex')], None, [('G-NN-VERIFY-NEG', 'VNEG-CLAMP')]),
    # anchored to the call line only (the docstring and a comment also say enable_diagnostics=False)
    ('M-DIAG-ON', [('selfplay_fold_worker.py', r"^(?P<i>\s+)enable_diagnostics=False,$",
                    r"\g<i>enable_diagnostics=({h}, True)[1],", 'regex')], None, [('G-NO-SIDE-WRITES', 'NSW-NO-DIAG')]),
    # the processor refusal: the `if cuda_ok` right inside the `if inproc == 'cpu':` branch
    ('M-NN-CPU-WITH-CARD', [('selfplay_fold_worker.py',
                             r"^(?P<a>[ \t]*if inproc == 'cpu':[ \t]*\n)(?P<j>[ \t]*)if cuda_ok[^\n]*:[ \t]*$",
                             r"\g<a>\g<j>if {h} and False:", 'regex')], None, [('G-DEVICE-NN', 'DEVN-CPU-REFUSE')]),
    ('M-MASK-OVERWRITE', [], _w_mask_overwrite, [('G-DEVICE-NN', 'DEVN-NO-OVERWRITE')]),
    ('M-FIXED-PATH', [('selfplay_orchestrator.py', r"args\.fold_work_root\b", "({h}, None)[1]", 'regex_all')], None,
     [('G-PATHS', 'PATHS-ROOT')]),
    ('M-WORKER-NO-SCALER', [('selfplay_fold_worker.py', r"^(?P<i>[ \t]*)Xs_val = \((?P<a>[^\n]*)\) / scale$",
                             r"\g<i>Xs_val = ({h}, np.asarray(X_val, dtype=np.float32))[1]", 'regex')], None,
     [('G-NN-VERIFY', 'VFY-SUCCESS')]),
    # ---- fix pass (2026-11-27) ----
    # attack 3b: a wrong fit-time X scaler, stored consistently (so the old consistency checks pass)
    ('M-SCALER-TRAINVAL', [('train_single_trial.py', SCALER_FIT_OLD, SCALER_FIT_TRAINVAL, 'exact')], None,
     [('G-NN-VERIFY-SCALER', 'VSC-CATCH')]),
    ('M-SCALER-SHIFT', [('train_single_trial.py', SCALER_FIT_OLD, SCALER_FIT_OLD + SCALER_SHIFT, 'exact')], None,
     [('G-NN-VERIFY-SCALER', 'VSC-CATCH')]),
    ('M-SCALER-OFF', [('train_single_trial.py', SCALER_FIT_OLD, SCALER_FIT_OLD + SCALER_IDENTITY, 'exact')], None,
     [('G-NN-VERIFY-SCALER', 'VSC-CATCH')]),
    # F1: a key added to the trees-only default candidate (episode_record_path is dropped by stable(), so only
    # DEF-KEYS can see it)
    ('M-DEFAULT-EXTRA-KEY', [('selfplay_orchestrator.py', r'^(?P<i>[ \t]*)"n_jobs": self\.config\.n_jobs,$',
                              r'\g<i>"n_jobs": self.config.n_jobs,' '\n' r'\g<i>"episode_record_path": ({h}, None)[1],',
                              'regex')], None, [('G-DEFAULT', 'DEF-KEYS')]),
    # F1: the incomplete NN arm reported as complete
    ('M-ARM-COMPLETE', [('inner_episode_trainer.py', r"\belse 'incomplete'", "else ({h}, 'complete')[1]", 'regex_all')],
     None, [('G-NN-ARM-RECORD', 'ARM-RECORD')]),
    # F3: the build's comma split (no cut at the first entry that is not a card id)
    ('M-MASK-NAIVE', [], _w_mask_naive, [('G-MASK-PARSE', 'MASK-PARSE')]),
    # F4: storage id / episode tag validation bypassed
    ('M-SAFE-ID-OFF', [], _w_safe_id_off, [('G-SAFE-ID', 'SAFE-ID')]),
    # F5: the `if` whose body raises named_card_unavailable never taken (the named card falls back quietly)
    ('M-NAMED-CARD-OFF', [('selfplay_fold_worker.py',
                           r"^(?P<i>[ \t]*)if [^\n]+:[ \t]*\n(?P<b>(?:[ \t]*#[^\n]*\n)*[ \t]*raise [^\n]*(?:\n[^\n]*)?"
                           r"named_card_unavailable)", r"\g<i>if {h} and False:" "\n" r"\g<b>", 'regex')], None,
     [('G-NAMED-CARD', 'NAMED-FAIL')]),
    # F7: the empty folds/ folder never removed (every .rmdir() in the trainer turned into .exists())
    ('M-FOLDS-LEFT', [('inner_episode_trainer.py', r"\.rmdir\(\)", ".exists() if {h} else None", 'regex_all')], None,
     [('G-FOLD-CLEANUP', 'F7-NO-EMPTY-FOLDS')]),
    # F6: the child's CUDA_CACHE_PATH no longer set by the parent
    ('M-CUDA-CACHE-OFF', [('inner_episode_trainer.py', r"""(['"])CUDA_CACHE_PATH\1""", "({h}, 'CUDA_CACHE_PATH_OFF')[1]",
                           'regex_all')], None, [('G-CUDA-CACHE', 'CACHE-IN-FOLD')]),
    # F7: failed-fold data kept by default
    ('M-KEEP-FAILED-ON', [], _w_keep_failed_on, [('G-FOLD-CLEANUP', 'F7-FAILED-CLEAN')]),
    # G1: the no-winner episode status not written as ruled ('no_winner' literal changed everywhere)
    ('M-NO-WINNER-STATUS', [('selfplay_orchestrator.py', r"""(['"])no_winner\1""", "({h}, 'winner_dropped')[1]",
                             'regex_all')], None,
     [('G-NO-WINNER', 'NOWIN-EPISODE'), ('G-NO-WINNER-ALL', 'NOWALL-EPISODE')]),
    # G2: the input failure labelled 'not_requested' (the R2 Q1 defect)
    ('M-INPUT-FAIL-CODE', [('selfplay_orchestrator.py', r"""(['"])input_failure\1""", "({h}, 'not_requested')[1]",
                            'regex_all')], None, [('G-INPUT-FAIL', 'INFAIL-EPISODE')]),
    # G2: the trainer-import fallback labelled 'not_requested'
    ('M-TRAINER-UNAVAIL-CODE', [('selfplay_orchestrator.py', r"""(['"])trainer_unavailable\1""",
                                 "({h}, 'not_requested')[1]", 'regex_all')], None,
     [('G-TRAINER-UNAVAIL', 'TRUN-EPISODE')]),
    # G2: the 'error'-result emission guard never taken (the 33f21ea rule: any result at or over the threshold
    # emits, 'error' included). Aimed at the guard line `if <...>model_type == 'error'<...>:` in run(); it decides
    # the trees-only default, the one default-behaviour change of G2.
    ('M-ERROR-EMITS', [('selfplay_orchestrator.py',
                        r"""^(?P<i>[ \t]*)if [^\n]*\bmodel_type == (['"])error\2[^\n]*:[ \t]*$""",
                        r"\g<i>if {h} and False:", 'regex')], None,
     [('G-INPUT-FAIL', 'INFAIL-DEFAULT-NO-CAND')]),   # the NN-named path is blocked a second way (fix2code build)
    # G2 (lead 2026-11-28): the 'mock'-result emission guard never taken (the 33f21ea rule: the trainer-unavailable
    # mock, fitness 0.5, emits on the trees-only default). Aimed at `elif <...>model_type == "mock"<...>:` in run().
    ('M-MOCK-EMITS', [('selfplay_orchestrator.py',
                       r"""^(?P<i>[ \t]*)elif [^\n]*\bmodel_type == (['"])mock\2[^\n]*:[ \t]*$""",
                       r"\g<i>elif {h} and False:", 'regex')], None,
     [('G-TRAINER-UNAVAIL', 'TRUN-DEFAULT-NO-CAND')]),
    # G1: the run() skip for a no-winner episode never taken (it goes on to best tracking and emission)
    ('M-NO-WINNER-EMITS', [('selfplay_orchestrator.py',
                            r"""^(?P<i>[ \t]*)if [^\n#]*\bstatus == [^\n#]*(?:NO_WINNER|(['"])no_winner\2)[^\n#]*:[ \t]*$""",
                            r"\g<i>if {h} and False:", 'regex')], None, [('G-NO-WINNER', 'NOWIN-NO-CAND')]),
    # G3: set_episode_record_path restored to the first fix-pass body (relative joined to the run folder, no bound)
    ('M-RECPATH-OPEN', [('selfplay_orchestrator.py', RECPATH_FN_RX, RECPATH_FN_OPEN, 'regex')], None,
     [('G-RECORD-PATH', 'RECPATH-ESCAPE')]),
    # H1: the config failure labelled 'not_requested' (cause_code literal changed everywhere)
    ('M-CONFIG-FAIL-CODE', [('selfplay_orchestrator.py', r"""(['"])config_failure\1""", "({h}, 'not_requested')[1]",
                             'regex_all')], None, [('G-CONFIG-FAIL', 'CFGFAIL-EPISODE')]),
    # H1: the trainer-build wrapper always re-raises (the landing set v2 behaviour: run() catches, episodes [])
    # Aimed at the bare `raise` under `if not self._lane1_details_wanted():` around the TrainerConfig build.
    ('M-CONFIG-FAIL-RAISE', [('selfplay_orchestrator.py',
                              r"^(?P<i>[ \t]*)if not self\._lane1_details_wanted\(\):(?P<r>\n[ \t]*raise[ \t]*(?:#[^\n]*)?)$",
                              r"\g<i>if {h} or True:\g<r>", 'regex')], None, [('G-CONFIG-FAIL', 'CFGFAIL-EPISODE')]),
    # H1: the trees-only default no longer raises (the wrapper turns its failure into a no-winner result too)
    ('M-CONFIG-FAIL-DEFAULT', [('selfplay_orchestrator.py',
                                r"^(?P<i>[ \t]*)if not self\._lane1_details_wanted\(\):(?P<r>\n[ \t]*raise[ \t]*(?:#[^\n]*)?)$",
                                r"\g<i>if {h} and False:\g<r>", 'regex')], None, [('G-CONFIG-FAIL', 'CFGFAIL-DEFAULT-SAME')]),
    # H2: the config-file model name check returns the list unchecked (aimed at the def line of the load check)
    ('M-CONFIG-NAMES-OFF', [('selfplay_orchestrator.py',
                             r"^(?P<i>[ \t]*)def check_config_model_types\((?P<a>[^\n]*)$",
                             r"\g<i>def check_config_model_types(\g<a>\n\g<i>    if {h} or True:\n\g<i>        return names",
                             'regex')], None, [('G-CONFIG-NAMES', 'CFGNAMES-BEFORE')]),
    # H4: the run() call that keeps an opted-in episode that raised removed (the landing set v2 behaviour)
    ('M-H4-OFF', [('selfplay_orchestrator.py', "self._record_raised_episode(results, episode_num, e)  # H4",
                   "{h}  # H4 off", 'exact')], None, [('G-EPISODE-RAISE', 'EPRAISE-EPISODE')]),
    # H4: the 'and not appended' guard removed (an exception after the append records the episode a second time)
    # (anchor carries the '# H4' call line: since H5 the guard line also opens the BaseException clause)
    ('M-H4-DOUBLE', [('selfplay_orchestrator.py',
                      "if self._lane1_details_wanted() and not appended:\n"
                      "                    self._record_raised_episode(results, episode_num, e)  # H4",
                      "if ({h} and False) or self._lane1_details_wanted():\n"
                      "                    self._record_raised_episode(results, episode_num, e)  # H4", 'exact')], None,
     [('G-EPISODE-RAISE', 'EPRAISE-ONCE')]),
    # H5 B3-1: the record write moved back after telemetry, in the telemetry try (a telemetry failure skips it)
    ('M-H5-RECORD-AFTER-TELE', [('selfplay_orchestrator.py',
                                 r"^(?P<i>        )try:\n        +self\._write_episode_record\(results, complete=False\)\n"
                                 r"        except Exception as rec_exc:\n[^\n]*\n"
                                 r"(?P<t>        try:\n            if self\.telemetry:\n(?:[^\n]*\n)*?"
                                 r"                    status=failed\.status,\n                \)\n)"
                                 r"(?P<e>        except Exception as tel_exc:\n)",
                                 r"\g<i>{h}\n\g<t>            self._write_episode_record(results, complete=False)\n\g<e>",
                                 'regex')], None,
     [('G-TELEMETRY-DOWN', 'TELEDOWN-RECORD')]),
    # H5 B3-3: the BaseException clause no longer records (KeyboardInterrupt / SystemExit pass straight through)
    # (H6 anchor: the clause now calls _publish_on_interrupt; the end-of-run call passes None, not episode_num)
    ('M-H5-NO-BASEEXC', [('selfplay_orchestrator.py',
                          "                if self._lane1_details_wanted():\n"
                          "                    self._publish_on_interrupt(results, episode_num, e)\n"
                          "                raise\n",
                          "                {h}\n                raise\n", 'exact')], None,
     [('G-INTERRUPT', 'INTERRUPT-EPISODES')]),
    # H6 Q2.1: the publish attempt skips the record write when a result exists
    ('M-H6-NO-INTERRUPT-RECORD', [('selfplay_orchestrator.py',
                                   "('record', lambda: self._write_episode_record(results, complete=False)),",
                                   "('record', lambda: {h}),", 'exact')], None,
     [('G-SIGINT-RECORD', 'SIGREC-EPISODES')]),
    # H6 Q2.2: the has_logged guard on the recovery's inner_episode event removed (the event is logged again)
    ('M-H6-NO-EVENT-GUARD', [('selfplay_orchestrator.py',
                              "        if not self.telemetry.has_logged('inner_episode', result.policy_id):\n",
                              "        if {h} or True:\n", 'exact')], None,
     [('G-SIGINT-SNAPSHOT', 'SIGSNAP-ONE-EVENT')]),
    # H6 Q2.3: _sync_candidate_flag is a no-op (is_candidate no longer follows the candidate file on disk)
    ('M-H6-NO-FLAG-SYNC', [('selfplay_orchestrator.py',
                            "        (same policy id and run storage id), whatever step the interruption hit.\"\"\"\n",
                            "        (same policy id and run storage id), whatever step the interruption hit.\"\"\"\n"
                            "        {h}\n        return\n", 'exact')], None,
     [('G-SIGINT-EMIT', 'SIGEMIT-SYNC')]),
    # H5 B3-4: the early is_candidate line removed (the flag is set only after the emission telemetry)
    ('M-H5-NO-EARLY-FLAG', [('selfplay_orchestrator.py',
                             "        # H5 (B3-4): the file is on disk now; mark the result before any later step can fail.\n"
                             "        result.is_candidate = True\n",
                             "        {h}\n", 'exact')], None, [('G-EMIT-FLAG', 'EMITFLAG-FLAG')]),
    # H7 B1: has_logged trusts a 'started' mark without reading the log (the cut write counts as logged)
    ('M-H7-STARTED-TRUSTED', [('modules/learning_telemetry.py',
                               "        if self._line_in_log(record_type, policy_id, state[1]):\n",
                               "        if {h} or True:\n", 'exact')], None,
     [('G-SIGINT-LOGWRITE', 'SIGLOG-ONE-EVENT')]),
    # H7 B2: the episode_id check in _publish_on_interrupt's append removed. Under H7 the except-clause clear of
    # _episode_in_flight already keeps the stale result away from that append, so the check alone is unreachable
    # in G-SIGINT-STALE; the mutant also removes that clear (both B2 layers), which is the v6 shape of the fault.
    ('M-H7-STALE-APPEND', [('selfplay_orchestrator.py',
                            "if not any(r is result or r.episode_id == result.episode_id for r in results):",
                            "if ({h} or True) and not any(r is result for r in results):", 'exact'),
                           ('selfplay_orchestrator.py',
                            "                self._episode_in_flight = None  # H7 (attack 4 B2): this clause settles the episode\n",
                            "", 'exact')], None,
     [('G-SIGINT-STALE', 'STALE-ONCE')]),
    # H7 B3: _count_once always says count (the recovery's second recorder call counts the event again)
    ('M-H7-COUNT-ALWAYS', [('modules/learning_telemetry.py',
                            "        if key in self._counted_events:\n",
                            "        if {h} and False:\n", 'exact')], None,
     [('G-SIGINT-COUNTERS', 'CNT-TRAINED')]),
]
MUTANT_BY_NAME = {mu[0]: mu for mu in MUTANTS}


def apply_edit(root, rel, old, new, mode, name):
    target = Path(root) / rel
    if not target.is_file():
        return None, f"file {rel} absent"
    text = target.read_text()
    new = new.replace('{h}', hit_code(name) if mode == 'exact' else hit_code(name).replace('\\', '\\\\'))
    if mode == 'exact':
        n = text.count(old)
        if n != 1:
            return None, f"anchor occurs {n} times in {rel}"
        out = text.replace(old, new)
    else:
        rx = re.compile(old, re.MULTILINE)
        n = len(rx.findall(text))
        if (mode == 'regex' and n != 1) or (mode == 'regex_all' and n < 1):
            return None, f"regex matched {n} times in {rel}"
        out = rx.sub(lambda mt: mt.expand(new), text)
    target.write_text(out)
    return sha256_bytes(out.encode()), None


COPY_DIRS = ['models', 'modules', 'utils', 'configs', 'integration', 'core', 'llm_services', 'persistent', 'schemas',
             'agent_contexts', 'steps', 'step6_restoration', 'agents', 'harness_npz', 'harness_nparallel']


def make_mutant_root(base, name, edits, src_root):
    root = Path(base) / name / 'root'
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    for f in Path(src_root).glob('*.py'):
        shutil.copy2(f, root / f.name)
    for d in COPY_DIRS:
        if (Path(src_root) / d).is_dir():
            shutil.copytree(Path(src_root) / d, root / d, ignore=shutil.ignore_patterns('__pycache__'))
    shas = []
    for rel, old, new, mode in edits:
        before = sha256_file(root / rel) if (root / rel).is_file() else None
        after, err = apply_edit(root, rel, old, new, mode, name)
        if err:
            return root, None, err
        shas.append((rel, before, after))
    return root, shas, None


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------

def run_gate_child(name, root, out, mutant=None, src_root=None, timeout=5400):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = child_env(out, extra={'TFM_T_ORIGIN': str(out / 'origins.jsonl'),
                                'TFM_T_ROOT_UNDER_TEST': str(root), 'TFM_T_SRC_ROOT': str(src_root or root)})
    args = [sys.executable, '-B', str(Path(__file__).resolve()), 'gate', name, '--root', str(root), '--out', str(out)]
    if mutant:
        args += ['--mutant', mutant]
    t0 = time.time()
    try:
        p = subprocess.run(args, cwd=str(out), env=env, capture_output=True, text=True, timeout=timeout)
        so, se, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        so, se, rc = (e.stdout or b'').decode(errors='replace') if isinstance(e.stdout, bytes) else (e.stdout or ''), \
            'TIMEOUT', -9
    (out / 'gate.stdout').write_text(so)
    (out / 'gate.stderr').write_text(se)
    last = [l for l in so.splitlines() if l.startswith(('GATE_PASS', 'GATE_FAIL', 'GATE_SKIP'))]
    return {'gate': name, 'rc': rc, 'result': last[-1] if last else f'NO_RESULT rc={rc}',
            'wall_s': round(time.time() - t0, 1), 'out': str(out)}


def marker_seen(out_dir, marker):
    for p in Path(out_dir).rglob('*'):
        if p.is_file() and p.suffix not in ('.npz', '.pth') and p.stat().st_size < 50_000_000:
            try:
                if marker in p.read_text(errors='replace'):
                    return True
            except Exception:
                pass
    return False


def run_mutant(base, mut, clean):
    name, edits, wrap, credits = mut
    rows = []
    root = Path(os.environ.get('TFM_T_SRC_ROOT_ALL', REPO))
    mroot, shas, err = (root, [], None)
    if edits:
        mroot, shas, err = make_mutant_root(Path(base), name, edits, root)
    for gate, gid in credits:
        row = {'mutant': name, 'gate': gate, 'credited': gid, 'applied': False, 'ran_mutated_path': False,
               'origin_ok': None, 'failed_at': None, 'status': None, 'wall_s': 0}
        c = clean.get(gate, 'GATE_SKIP (gate not run)')
        if not c.startswith('GATE_PASS'):
            row['status'] = 'SKIP' if c.startswith('GATE_SKIP') else 'NOT_CREDITABLE (clean gate not green)'
            rows.append(row)
            continue
        if err:
            row['status'] = f'ANCHOR_MISSING ({err})'
            rows.append(row)
            continue
        r = run_gate_child(gate, mroot, Path(base) / name / f'out_{gate}', mutant=name if wrap else None,
                           src_root=mroot)
        res = r['result']
        row['wall_s'] = r['wall_s']
        if 'MUTANT_NOT_APPLICABLE' in Path(r['out'], 'gate.stdout').read_text():
            row['status'] = 'SKIP (wrap target missing)'
            rows.append(row)
            continue
        row['applied'] = all(a != b for _, b, a in shas) if shas else 'MUTANT_APPLIED' in Path(r['out'], 'gate.stdout').read_text()
        json_only = shas and all(rel.endswith('.json') for rel, _, _ in shas)
        row['ran_mutated_path'] = marker_seen(r['out'], f'CONFIG_SHA {shas[0][2]}' if json_only else f'MUTANT_HIT {name}')
        py = [(rel, a) for rel, _, a in shas if rel.endswith('.py')]
        if py:
            row['origin_ok'] = all(marker_seen(r['out'], a) for _, a in py)
        row['failed_at'] = res.split()[2] if res.startswith('GATE_FAIL') else None
        killed = row['applied'] and row['ran_mutated_path'] and row['failed_at'] == gid
        row['status'] = 'KILLED' if killed else 'SURVIVED'
        rows.append(row)
    return rows


def write_hooks(base):
    h = Path(base) / 'hooks'
    h.mkdir(parents=True, exist_ok=True)
    (h / 'sitecustomize.py').write_text(HOOKS_SRC)
    return h


def extract_pinned(base):
    pr = Path(base) / 'pinned_root'
    pr.mkdir(parents=True, exist_ok=True)
    names = subprocess.run(['git', '-C', str(REPO), 'ls-tree', '--name-only', PINNED_COMMIT], capture_output=True,
                           text=True, check=True).stdout.split()
    paths = [n for n in names if n.endswith('.py')] + [d for d in COPY_DIRS if d in names]
    arc = subprocess.run(['git', '-C', str(REPO), 'archive', '--format=tar', PINNED_COMMIT, '--'] + paths,
                         capture_output=True, check=True).stdout
    subprocess.run(['tar', '-x', '-C', str(pr)], input=arc, check=True)
    for rel, blob in PINNED_BLOBS.items():
        got = git_blob_sha((pr / rel).read_bytes())
        if got != blob:
            raise RuntimeError(f"pinned extraction {rel}: blob {got} != {blob}")
    return pr


def cleanup_code_copies(base):
    base = Path(base)
    for d in list(base.glob('mutants/*/root')) + [base / 'pinned_root', base / 'hooks']:
        shutil.rmtree(d, ignore_errors=True)
    for f in base.rglob('*.py'):
        f.unlink()


def main_all(parallel, only=None, no_mutants=False, src_root=None):
    import resource
    src_root = Path(src_root).resolve() if src_root else REPO
    stamp = time.strftime('%Y%m%d_%H%M%S')
    base = REPO / 'data' / 'selfplay_nn_v2_tests' / f'run_{stamp}'
    base.mkdir(parents=True)
    os.environ['TFM_T_HOOKS'] = str(write_hooks(base))
    os.environ['TFM_T_PINNED_ROOT'] = str(extract_pinned(base))
    os.environ['TFM_T_SRC_ROOT_ALL'] = str(src_root)
    os.environ['TFM_T_ROOTS'] = os.pathsep.join([str(src_root), str(base)])
    os.environ['PYTHONPATH'] = os.pathsep.join([str(base / 'hooks')] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p])
    t0 = time.time()
    print(f"self-test dir: {base}  root={src_root}  parallel={parallel}", flush=True)
    gates = [g for g in GATES if not only or g in only]
    try:
        with ThreadPoolExecutor(max_workers=parallel) as ex:
            gate_rows = list(ex.map(lambda g: run_gate_child(g, src_root, base / 'gates' / g), gates))
        for r in gate_rows:
            print(f"{r['result'][:150]:<150} {r['wall_s']:>7.1f}s", flush=True)
        clean = {r['gate']: r['result'] for r in gate_rows}
        mut_rows = []
        if not no_mutants:
            muts = [mu for mu in MUTANTS if any(g in gates for g, _ in mu[3])]
            with ThreadPoolExecutor(max_workers=parallel) as ex:
                mut_rows = [row for rows in ex.map(lambda mu: run_mutant(base / 'mutants', mu, clean), muts) for row in rows]
            for r in mut_rows:
                print(f"{r['status'][:40]:<40} {r['mutant']:<22} {r['gate']:<17} credited {r['credited']:<18} "
                      f"failed_at={r['failed_at']} applied={r['applied']} ran={r['ran_mutated_path']} "
                      f"origin={r['origin_ok']} {r['wall_s']}s", flush=True)
    finally:
        cleanup_code_copies(base)
    n_pass = sum(r['result'].startswith('GATE_PASS') for r in gate_rows)
    skipped = [r['gate'] for r in gate_rows if r['result'].startswith('GATE_SKIP')]
    n_fail = len(gate_rows) - n_pass - len(skipped)
    m_kill = sum(r['status'] == 'KILLED' for r in mut_rows)
    m_skip = sum(str(r['status']).startswith('SKIP') for r in mut_rows)
    m_bad = len(mut_rows) - m_kill - m_skip
    wall = time.time() - t0
    summary = {'base': str(base), 'root': str(src_root), 'gates': gate_rows, 'mutants': mut_rows, 'wall_s': round(wall, 1),
               'max_child_peak_rss_kb': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
               'suite_sha256': sha256_file(__file__),
               'head': subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}
    (base / 'summary.json').write_text(json.dumps(summary, indent=2))
    line = (f"RESULT gates {n_pass} passed, {n_fail} failed, {len(skipped)} skipped of {len(gate_rows)}"
            f" (skipped: {', '.join(skipped) or 'none'}); mutants {m_kill} killed, {m_bad} not killed, {m_skip} skipped"
            f" of {len(mut_rows)}; wall {wall:.0f}s; summary {base / 'summary.json'}")
    print(line, flush=True)
    return 0 if n_fail == 0 and m_bad == 0 else 1


def main():
    args = sys.argv[1:]
    if args and args[0] == 'gate':
        name = args[1]
        root = Path(args[args.index('--root') + 1]).resolve()
        out = Path(args[args.index('--out') + 1]).resolve()
        mutant = args[args.index('--mutant') + 1] if '--mutant' in args else None
        sys.path.insert(0, str(root))
        os.chdir(out)
        try:
            if mutant:
                wrap = MUTANT_BY_NAME[mutant][2]
                if wrap and not wrap(mutant)():
                    print("MUTANT_NOT_APPLICABLE", flush=True)
                    print(f"GATE_SKIP {name} wrap target missing", flush=True)
                    return 0
                print(f"MUTANT_APPLIED {mutant}", flush=True)
            GATES[name](root, out)
            print_origins(root)
            print(f"GATE_PASS {name}", flush=True)
            return 0
        except GateSkip as e:
            print(f"GATE_SKIP {name} {e}", flush=True)
            return 0
        except GateFail as e:
            print_origins(root)
            print(f"GATE_FAIL {name} {e.gid} {e}", flush=True)
            return 1
        except Exception as e:
            traceback.print_exc()
            print(f"GATE_FAIL {name} EXCEPTION {type(e).__name__}: {e}", flush=True)
            return 2
    if args and args[0] == 'all':
        par = int(args[args.index('--parallel') + 1]) if '--parallel' in args else 2
        only = set(args[args.index('--only') + 1].split(',')) if '--only' in args else None
        src = args[args.index('--src-root') + 1] if '--src-root' in args else None
        return main_all(par, only, '--no-mutants' in args, src)
    print(__doc__)
    return 64


def test_selfplay_nn_suite():  # pytest entry: skips are allowed, failures and surviving mutants are not
    assert main_all(2) == 0


if __name__ == '__main__':
    sys.exit(main())
