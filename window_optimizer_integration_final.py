#!/usr/bin/env python3
# S115 N2: guarded optuna import — pruning only fires if optuna present
try:
    import optuna as _optuna_module
    _OPTUNA_AVAILABLE = True
except ImportError:
    _optuna_module = None
    _OPTUNA_AVAILABLE = False
"""
Window Optimizer Integration - WITH VARIABLE SKIP SUPPORT
==========================================================
Version: 3.1
Date: 2026-02-22

CHANGELOG:
  v3.1 (2026-02-22) - S104 FIX: Restore 7 missing intersection fields
    Fields lost during S103 rewrite: intersection_count, intersection_ratio,
    forward_only_count, reverse_only_count, survivor_overlap_ratio,
    bidirectional_selectivity, intersection_weight.
    Formulas restored from v2.0 backup (bak_20260221_pre_s103).
    Variable names updated to match v3.0 naming (forward_records not forward_survivors).
    Applied to both constant skip and variable skip (hybrid) blocks.

  v3.0 (2026-02-21) - S103 FIX: Preserve per-seed match rates from sieve
    CRITICAL BUG FIX: extract_survivors_from_result() was discarding per-seed
    match_rate computed by the GPU kernel and returning only seed integers.
    The accumulator then stamped trial-level aggregate counts onto every survivor,
    making all quality fields (intersection_ratio, bidirectional_selectivity,
    survivor_overlap_ratio, score) identical for all seeds in the same trial.

    FIX:
    - extract_survivors_from_result() renamed to extract_survivor_records()
      Returns List[Dict] with {seed, match_rate} per survivor, not List[int]
    - Accumulator now stores forward_match_rate and reverse_match_rate per seed
    - score field is now the per-seed bidirectional match rate (avg fwd+rev)
    - Trial-level counts retained as context fields (forward_count, etc.)
    - Deduplication updated to use per-seed score (match rate) not trial count

  v2.0 (2025-11-15) - Added variable skip support (test_both_modes flag)
  v1.0 (2025-10-01) - Initial integration

ACCUMULATES ALL BIDIRECTIONAL SURVIVORS WITH RICH METADATA
Saves ALL survivors from ALL trials with window metadata for temporal diversity
"""

from typing import Dict, Any, List, Tuple
from pathlib import Path
import json
import os
from window_optimizer import WindowConfig, TestResult
from utils.step1_run_identity import checkpoint_step1_run_id, is_step1_run_id, new_step1_run_id


_PARTITION_HISTORY_ATTR = "step1_trial_history"


def _backfill_partition_trial_history(database, study):
    """Replay completed, attributed trials from a shared Optuna study."""
    submitted = 0
    skipped = 0
    for trial in study.trials:
        origin = trial.user_attrs.get(_PARTITION_HISTORY_ATTR) or {}
        if trial.state.name != "COMPLETE" or not is_step1_run_id(origin.get("run_id")):
            skipped += 1
            continue
        params = dict(trial.params, time_of_day=origin["time_of_day"])
        params.setdefault("forward_threshold", 0.49)
        params.setdefault("reverse_threshold", 0.49)
        database.write_step1_trial(
            run_id=origin["run_id"],
            study_name=study.study_name,
            trial_number=trial.number,
            prng_type=origin["prng_type"],
            seed_range_start=origin["seed_range_start"],
            seed_range_end=origin["seed_range_end"],
            params=params,
            trial_score=float(trial.value or 0.0),
            forward_survivors=0,
            reverse_survivors=0,
            bidirectional_survivors=int(trial.value or 0),
        )
        submitted += 1
    return submitted, skipped

# S134: Lazy imports for persistent worker path — only loaded when flag is set
try:
    from sieve_filter import load_draws_from_daily3
except ImportError:
    load_draws_from_daily3 = None  # will be imported inside _get_residues_for_config fallback

try:
    from persistent_worker_coordinator import run_trial_persistent
except ImportError:
    run_trial_persistent = None  # only needed when --use-persistent-workers is set

try:
    from zmq_sqlite_coordinator import run_trial_zmq_sqlite
except ImportError:
    run_trial_zmq_sqlite = None  # only needed when --use-zmq-sqlite is set

# [S172 Phase 1] RANGE-MINER runner — optional import so this module keeps working
# on hosts without the miner/ package. Enabling --use-range-miner without the
# package raises ImportError inside the gate below, matching the PWC/ZMQ pattern.
try:
    # [S172 §4.3] The admission-timeout DEFAULT is imported from the miner rather
    # than restated here: one authority for the value, so the call site below can
    # honour a coordinator override without ever baking a literal.
    from miner import DEFAULT_WORKER_ADMISSION_TIMEOUT, run_trial_miner
except ImportError:
    run_trial_miner = None
    DEFAULT_WORKER_ADMISSION_TIMEOUT = None

# [S172 Phase-5 D6] The miner candidate-ingress adapter. Imported under the SAME
# guard shape as the runner above (a host without miner/ keeps working); the
# _use_miner gate below raises if the package is missing, so a silent no-ingress
# path is impossible.
try:
    from miner.step1_ingress import (
        MinerIngressError,
        build_assembling_sink,
        certified_paths,
        ingest_assembly,
        require_assembly,
        resolve_assembly_backend,
    )
except ImportError:
    MinerIngressError = None
    build_assembling_sink = None
    certified_paths = None
    ingest_assembly = None
    require_assembly = None
    resolve_assembly_backend = None


def _repository_state(repo_root=None) -> Tuple[str, bool]:
    """[S172 Phase-5 D3.5 §7.3] Return (commit_sha, working_tree_clean).

    Lives HERE, in the caller, and deliberately NOT inside `utils/run_finalizer`:
    the finalizer's D3.5 §12 F15 gate asserts at source level that it spawns no
    subprocess at all, so the two provenance facts arrive as explicit arguments
    on its frozen public signature instead.

    A certified generation must record `repository_tree_clean=True` — the first
    certified production baseline must not claim a commit SHA while running
    uncommitted source. Reporting the truth here is what lets the finalizer
    refuse; this helper never "cleans up" the answer.
    """
    import subprocess as _subprocess_d3_5
    root = repo_root or os.path.dirname(os.path.abspath(__file__))
    commit = _subprocess_d3_5.run(
        ["git", "-C", root, "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True).stdout.strip()
    porcelain = _subprocess_d3_5.run(
        ["git", "-C", root, "status", "--porcelain"],
        check=True, capture_output=True, text=True).stdout
    return commit, (porcelain.strip() == "")


def extract_survivor_records(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract survivor records (seed + match_rate) from coordinator result.

    v3.0: Returns full records [{seed, match_rate}, ...] instead of [int, ...]
    The sieve GPU kernel computes match_rate per seed - this must be preserved
    as it is the primary per-seed quality signal for downstream ML.

    Args:
        result: Dictionary containing job results from coordinator

    Returns:
        List of dicts: [{'seed': int, 'match_rate': float}, ...]
        Deduped by seed, keeping highest match_rate per seed.
    """
    records = {}  # seed -> best match_rate record

    if 'results' in result:
        for job_result in result['results']:
            # Format 1a: Survivors directly in job result
            if 'survivors' in job_result:
                for survivor in job_result['survivors']:
                    seed = survivor.get('seed', survivor.get('id'))
                    if seed is not None:
                        rate = float(survivor.get('match_rate', 0.0))
                        if seed not in records or rate > records[seed]['match_rate']:
                            records[seed] = {'seed': seed, 'match_rate': rate}

            # Format 1b: Survivors grouped by PRNG family
            if 'per_family' in job_result:
                for family, family_data in job_result['per_family'].items():
                    if 'survivors' in family_data:
                        for survivor in family_data['survivors']:
                            seed = survivor.get('seed', survivor.get('id'))
                            if seed is not None:
                                rate = float(survivor.get('match_rate', 0.0))
                                if seed not in records or rate > records[seed]['match_rate']:
                                    records[seed] = {'seed': seed, 'match_rate': rate}

    return list(records.values())


# Keep old name as alias for any callers that used it for seed-only access
def extract_survivors_from_result(result: Dict[str, Any]) -> List[int]:
    """
    Legacy compatibility wrapper - returns seed integers only.
    New code should use extract_survivor_records() to preserve match_rate.
    """
    return [r['seed'] for r in extract_survivor_records(result)]


# ============================================================================
# [S172 THRESHOLD-REPAIR] Canonical directional-threshold resolution
#
# Beta Ruling 24 items 1-2, Priority-0. Optuna samples forward_threshold /
# reverse_threshold and stores them on the WindowConfig
# (window_optimizer_bayesian.py:445-452 for Route A, this file's :1835-1841 for
# Route B), but BOTH call sites discarded them before run_bidirectional_test:
#
#   Route A  test_config(... ft=bounds.default_forward_threshold ...)  — the
#            sampled value was never read; the signature default won.
#   Route B  _local_test(... forward_threshold=_local_bounds.default_* ...) —
#            the sampled value was in scope on `cfg`, on the adjacent line, and
#            was overwritten by an explicit assignment.
#
# Every trial therefore filtered at the configured default while the study
# recorded the sampled value. Route A was fixed in 3fdf434 (2026-04-30) and
# silently reverted in 2389b61 (2026-07-07) when this file was overwritten from
# a stale copy; Route B was never covered by that fix at all.
#
# The repair puts BOTH routes through this one function, so there is a single
# authority for "what threshold does this trial run at" and no downstream
# reinterpretation — the same shape the miner uses at
# miner/range_miner_coordinator.py:3410-3419. A future stale-copy overwrite of
# either call site changes observable behaviour and reds
# tests/test_s172_threshold_propagation.py, which executes the live source of
# both call sites rather than matching text against them.
# ============================================================================

_THRESHOLD_DIRECTION_ATTR = {
    'forward': 'forward_threshold',
    'reverse': 'reverse_threshold',
}


class ThresholdResolutionError(ValueError):
    """No directional threshold could be resolved for a trial. Fail closed."""


def resolve_directional_threshold(config, direction, explicit=None, default=None):
    """
    Resolve ONE trial's forward/reverse match threshold, once, in the parent.

    Precedence: explicit caller argument > config attribute > supplied default.

    `is None` is the ONLY fallback trigger. 0.0 is a legitimate threshold and
    must never be silently replaced — the `getattr(...) or default` form used by
    s172_threshold_patch.py FIX 2 would replace it, so this does not reuse that
    shape. Raises rather than inventing a value when nothing resolves.
    """
    if direction not in _THRESHOLD_DIRECTION_ATTR:
        raise ThresholdResolutionError(
            f"unknown threshold direction {direction!r} "
            f"(expected one of {sorted(_THRESHOLD_DIRECTION_ATTR)})"
        )
    if explicit is not None:
        return float(explicit)
    value = getattr(config, _THRESHOLD_DIRECTION_ATTR[direction], None)
    if value is not None:
        return float(value)
    if default is None:
        raise ThresholdResolutionError(
            f"no {direction} threshold available: config carries none and no "
            f"default was supplied — refusing to invent one"
        )
    return float(default)


# ============================================================================
# S134: PERSISTENT WORKER HELPERS
# These are only called when use_persistent_workers=True.
# The original run_bidirectional_test path never calls these.
# ============================================================================

def _get_residues_for_config(config, dataset_path: str):
    """
    Load draw residues from dataset file for the given window config.
    Mirrors what sieve_filter.py does internally via load_draws_from_daily3().
    """
    if load_draws_from_daily3 is not None:
        return load_draws_from_daily3(
            path        = dataset_path,
            window_size = config.window_size,
            offset      = config.offset,
        )
    # Fallback: load manually
    import json as _json
    with open(dataset_path) as f:
        data = _json.load(f)
    draws = data if isinstance(data, list) else data.get("draws", [])
    n = len(draws)
    start = max(0, min(int(config.offset), n - config.window_size))
    end   = start + config.window_size
    window = draws[start:end]
    return [int(e.get("full_state", e["draw"])) if isinstance(e, dict) else int(e)
            for e in window]


def _miner_residues_for_config(config, dataset_path: str):
    """[S172 Phase-5 D6 correction] The RANGE-MINER path's residue derivation —
    SHARED AUTHORITY with the worker (Team Beta §4).

    `_get_residues_for_config` above never passes `sessions`, while the miner
    worker rebuilds its window WITH the session filter applied
    (`miner.range_miner_worker.load_residue_window`). For a both-sessions trial
    the filter is a no-op and the two agreed by luck; for a single-session trial
    (`sessions=['midday']` / `['evening']`) they diverged, the coordinator stamped
    a residue_sha256 the worker could not reproduce, and EVERY stripe failed the
    Blocker-6 residue check.

    The fix is not a second, session-aware copy of the derivation here — it is to
    call the SAME function the worker calls, with the session selection as an
    explicit input. One implementation of the session filter exists in the miner;
    this is a consumer of it, not a peer.

    Deliberately a separate function from `_get_residues_for_config`: the PWC and
    ZMQ call sites are out of scope for this correction pass and keep their
    existing derivation byte-for-byte.
    """
    from miner.range_miner_worker import load_residue_window
    return load_residue_window(dataset_path, config.window_size,
                               config.sessions, config.offset)


# ─────────────────────────────────────────────────────────────────────────────
# [S152] Incremental NPZ flush — write survivors to disk as-found
# ─────────────────────────────────────────────────────────────────────────────
import os as _os_flush
import numpy as _np_flush

# Flush threshold: flush NPZ after this many NEW bidi survivors accumulate.
# Override via env: PRNG_FLUSH_EVERY=1 to flush after every chunk.
_FLUSH_EVERY = int(_os_flush.environ.get("PRNG_FLUSH_EVERY", "10"))

# Tracks how many survivors were present at the last flush (module-level state,
# reset to 0 at process start — safe because each run is a fresh process).
_flush_last_count = 0

import sys as _sys_flush
import hashlib as _hashlib_flush
import socket as _socket_flush
import time as _time_flush
import uuid as _uuid_flush

# ═════════════════════════════════════════════════════════════════════════════
# [S172 Phase-5 D6.2] WHAT THIS IS — AND WHAT IT IS NOT
# ═════════════════════════════════════════════════════════════════════════════
# This is the CANONICAL 24-FIELD ACCUMULATOR CHECKPOINT. D6.1's predecessor was
# a NON-AUTHORITATIVE FOUR-FIELD SNAPSHOT under `s172-d6.1-four-field-v1`, and
# that is exactly why the S166 in-memory clear had to stay disabled: the D3.5
# finalizer consumes the in-memory list and requires all 24
# CANONICAL_RECORD_FIELDS, and four cannot make 24.
#
# D6.1 repaired WRITING (it never once succeeded), VISIBILITY (every failure was
# swallowed), PER-FILE ATOMIC REPLACEMENT and ISOLATION (it was aimed at paths
# it does not own). D6.2 keeps all four of those properties and adds the three
# that make the clear safe:
#   * the complete 24-field canonical state, so the state is reconstructible;
#   * two SEPARATE identities — `canonical_state_digest` (shared, content only)
#     and `member_content_digest` (per member, identity included) — so a mixed
#     pair and a tampered identity block are distinguishable failures;
#   * a run-id-only resume path, so a resumed run supplies the finalizer
#     COMPLETE 24-field input rather than the truncated stump left in memory.
#
# THE ASYMMETRIC ARCHITECTURE IS BINDING (REV5 §0, settled):
#   MEMBER A IS A MARKER / COMPATIBILITY STUB. It carries `seed`, `score` and
#   its identity block, nothing more. IT IS NEVER AN ACCUMULATOR BACKUP and no
#   path here describes or consumes it as one.
#   MEMBER B IS THE SOLE RECOVERY PAYLOAD. Loss or corruption of B is
#   unrecoverable and fails closed regardless of A.
#
# The schema, both digests, the CSR `sessions` encoding, the run-id grammar, the
# nine-row recovery matrix and reconciliation all live in `utils/checkpoint_d6_2`
# — a shared module, so the same executable definitions serve the flush, the
# resume path and the gates. `_CHECKPOINT_SCHEMA_VERSION` is imported from there
# and is NOT restated here: one authority for the marker that tells the D6.1
# four-field format apart from this one.
#
# Winner selection is STILL not decided here. Reconciliation ends in the frozen
# `_select_l2_winners`, imported from `utils.run_finalizer` and never forked.
#
# SCOPE, stated so it cannot be over-read: D6.2
# does not restore the optimizer execution cursor.
# A resumed run recovers the accumulated CANONICAL STATE and
# continues optimization under its own trial namespace; where the SEARCH had got
# to remains entirely Optuna's, and nothing here claims otherwise.
#
# PARALLELISM SCOPE (BOUNDED REPAIR §2), stated in both directions so it cannot
# be over-read OR under-read:
#   * D6.2 checkpoint recovery AND the S166 in-memory clear are certified ONLY
#     for the default single-Optuna-trial path, `n_parallel == 1`. A
#     `--resume-checkpoint` request with `n_parallel > 1` is REJECTED as the
#     first executable statement of `optimize_window`, above the NP2 block —
#     before study creation, worker launch, the [NP2-KILL] SSH to every rig, any
#     other fleet action, and any candidate admission.
#   * THAT PATH STILL DISTRIBUTES EACH SIEVE TRIAL ACROSS THE FULL GPU CLUSTER.
#     The limit is on Optuna parallelism, not on fleet use.
#   * NO NP2 CLAIM IS MADE. Not resume, not accumulator clearing. The forked
#     partition workers carry no installed D6.2 run context, and concurrent
#     partition writers cannot safely share the present checkpoint member pair;
#     that needs a separate transaction design.
# ═════════════════════════════════════════════════════════════════════════════

from utils.checkpoint_d6_2 import (                              # [S172 D6.2]
    CHECKPOINT_SCHEMA_VERSION as _CHECKPOINT_SCHEMA_VERSION,
    IDENTITY_KEYS as _CHECKPOINT_IDENTITY_KEYS,
    MEMBER_A_NAME as _CHECKPOINT_ALL_NAME,
    MEMBER_B_NAME as _CHECKPOINT_BINARY_NAME,
    CHECKPOINT_DIRNAME as _CHECKPOINT_DIRNAME,
    CheckpointError as _CheckpointError,
    CheckpointRecoveryError as _CheckpointRecoveryError,
    ROW_B_INVALID as _CHECKPOINT_ROW_B_INVALID,
    RunContext as _CheckpointRunContext,
    build_run_context_digest as _build_run_context_digest,
    recover_checkpoint as _recover_checkpoint,
    reconcile as _reconcile_candidates,
    resolve_checkpoint_dir as _resolve_checkpoint_dir,
    run_context_components as _run_context_components,
    validate_new_raw_records as _validate_new_raw_records,
    validate_run_id as _validate_checkpoint_run_id,
    write_transaction as _write_checkpoint_transaction,
)

# ── [S172 Phase-5 D6.1] snapshot namespace and path conditions ───────────────
# The snapshot MUST NOT write to `bidirectional_survivors_all.npz` /
# `bidirectional_survivors_binary.npz`. Since D3.5 those two names are
# COMPATIBILITY SYMLINKS OWNED BY THE FINALIZER
# (`utils.run_finalizer._bootstrap_root_aliases`, run_finalizer.py:1400-1404),
# pointing into `.s172_accumulator/current/`. The finalizer FAILS CLOSED if a
# regular file appears at either path — "the historical root artifacts were
# removed under Ruling F, so something wrote outside the finalizer".
#
# This was invisible while the S152 write was broken (D1 below): the flush
# never actually replaced anything. Repairing the write WITHOUT relocating the
# target would have replaced both symlinks with regular four-field files, and
# the very next `finalize_run` would have raised PublicationError — permanently
# breaking generation publication. Verified by reproduction in D6.1.
#
# Beta's path conditions, each enforced below and gated:
#   1. Git-ignored (`.gitignore`: `.s172_checkpoint/`).
#   2. NOT dependent on the process CWD — resolved from a stable root
#      (`PRNG_CHECKPOINT_ROOT`, else this module's own directory). `os.chdir`
#      during a run must not move or fork the snapshot.
#   3. RUN-ISOLATED — `.s172_checkpoint/<run_id>/`, so consecutive or
#      concurrent runs cannot collide.
#   4. Temp and destination on the SAME FILESYSTEM (same directory), so
#      `os.replace` keeps its atomicity.
#   5. NEVER resolves to either finalizer-owned alias — checked at runtime,
#      fail-closed, not merely by naming convention.
#   6. The schema version above is carried in the artifact itself.
#
# [D6.2] The three names above are IMPORTED from `utils/checkpoint_d6_2` with the
# rest of the schema, so the flush and the resume path cannot drift apart about
# which files a checkpoint consists of.
_CHECKPOINT_TMP_SUFFIX  = ".flush-{pid}.tmp"
_CHECKPOINT_ROOT_ENV    = "PRNG_CHECKPOINT_ROOT"
_CHECKPOINT_RUN_ID_ENV  = "PRNG_CHECKPOINT_RUN_ID"
_CHECKPOINT_COMPLETE = "step1_complete"

# The two names this snapshot may never resolve to, at any depth.
_FINALIZER_ALIAS_NAMES = ("bidirectional_survivors_all.npz",
                          "bidirectional_survivors_binary.npz")

# ── [S172 Phase-5 D6.1/D6.2] transaction identity (Beta blocker) ─────────────
# A crash between the two `os.replace` calls leaves a MIXED pair. Comparing
# seed sets does NOT detect that, and D6.1's first report wrongly claimed it
# did. Beta's counterexample: old pair holds seed 42 @ 0.40; the new
# transaction holds seed 42 @ 0.90; a crash after replacing member A leaves
# A=0.90 / B=0.40 with IDENTICAL seed sets {42}. Seed-set comparison reports
# agreement across two different transactions. The same hole exists whenever
# only the match rates change.
#
# Both members therefore carry a TRANSACTION IDENTITY, and both temporary
# artifacts are produced from ONE transaction descriptor built before either is
# written. Detection compares identity, not content shape.
#
# [D6.2] The identity block is now the eleven `IDENTITY_KEYS` imported above.
# D6.1's single `four_field_content_digest` has become TWO SEPARATE IDENTITIES —
# `canonical_state_digest` (shared, content only, no identity field) and
# `member_content_digest` (per member, covering every identity field including
# the state digest, and excluding only itself). Classification of a pair is no
# longer a local helper: `utils.checkpoint_d6_2.recover_checkpoint` implements
# the nine-row mixed-pair matrix, and the flush's own post-write check is
# `validate_installed_pair`.

# ── [S172 Phase-5 D6.2] the S166 in-memory clear is ENABLED ──────────────────
# S166 added `accumulator["bidirectional"] = []` after the flush, justified by a
# comment asserting the survivors were already safely persisted. THE GUARANTEE
# WAS DOUBLY FALSE: the write always failed (D6.1/D1) *and* four fields could
# never have backed it (D6.1/D4), because the D3.5 finalizer consumes the
# in-memory list and requires all 24 CANONICAL_RECORD_FIELDS.
#
# D6.2 makes the guarantee true rather than merely re-asserting it. The
# checkpoint now carries the complete canonical state, the state is validated
# through the three walls `finalize_run` applies before L2, BOTH members are
# read back and validated after installation, and the finalizer is fed the
# reconstructed cumulative state instead of whatever happens to be left in
# memory. Only then does the clear run.
#
# The ORDERING remains the contract and remains gated: the clear may only ever
# run strictly AFTER both replaces have returned AND after the installed pair
# validates, so no candidate is ever dropped on a path where the checkpoint did
# not land. A failure anywhere retains every candidate in memory.
_FLUSH_CLEAR_IN_MEMORY = True

# ── [S172 Phase-5 D6.1] failure observability (D2) ───────────────────────────
# The pre-D6.1 helper funnelled every failure into one indistinguishable stdout
# "Warning:", which is precisely why a total, permanent outage went unnoticed.
_flush_success_count = 0
_flush_failure_count = 0
_flush_last_error    = None
_flush_sequence      = 0
_flush_state_digest  = None   # [U-34 (b)] the installed checkpoint's digest

# Stable run identity, fixed at import so every flush in one process agrees.
_FLUSH_RUN_ID_DEFAULT = (f"{_socket_flush.gethostname()}-{_os_flush.getpid()}"
                         f"-{int(_time_flush.time())}")


def _flush_run_id() -> str:
    """Stable run identity — used BOTH in the path and in every member's
    identity block, so a snapshot can always be attributed to its run."""
    return _os_flush.environ.get(_CHECKPOINT_RUN_ID_ENV) or _FLUSH_RUN_ID_DEFAULT


def _flush_checkpoint_root() -> str:
    """The snapshot root — deliberately NOT `os.getcwd()`.

    Beta condition 2: a run that chdirs mid-flight must not move or fork its
    snapshot. `PRNG_CHECKPOINT_ROOT` wins when set (this is also how the gates
    keep their writes inside a temp dir); otherwise the root is THIS MODULE's
    directory, which is fixed for the life of the process.
    """
    _root = _os_flush.environ.get(_CHECKPOINT_ROOT_ENV)
    if _root:
        return _os_flush.path.abspath(_root)
    return _os_flush.path.dirname(_os_flush.path.abspath(__file__))


def _flush_checkpoint_dir() -> str:
    """`<stable root>/.s172_checkpoint/<run_id>/` — run-isolated (condition 3).

    [D6.2] Resolved through the SAME `resolve_checkpoint_dir` the resume path
    uses, so the write side and the read side cannot disagree about where a
    checkpoint lives, and so the run-id grammar (addendum §3: single component,
    no separator, no `.`/`..`) plus the realpath containment check apply to the
    WRITER too — not only to an operator-supplied selector. There is no
    newest-directory discovery here or anywhere below it.
    """
    return _resolve_checkpoint_dir(_flush_checkpoint_root(), _flush_run_id())


def _flush_assert_not_alias(path: str) -> None:
    """Beta condition 5 — fail closed, never merely by naming convention.

    Checks the resolved basename AND the realpath against both finalizer-owned
    aliases, so a symlinked snapshot directory cannot smuggle a write onto
    `.s172_accumulator/current/`.
    """
    if _os_flush.path.basename(path) in _FINALIZER_ALIAS_NAMES:
        raise RuntimeError(
            f"snapshot target {path!r} uses a finalizer-owned alias name; the "
            f"finalizer fails closed on a regular file at those paths")
    _real = _os_flush.path.realpath(path)
    for _alias in _FINALIZER_ALIAS_NAMES:
        _alias_real = _os_flush.path.realpath(
            _os_flush.path.join(_flush_checkpoint_root(), _alias))
        if _real == _alias_real:
            raise RuntimeError(
                f"snapshot target {path!r} resolves to the finalizer-owned "
                f"alias {_alias!r}")


def _flush_assert_same_filesystem(tmp_path: str, final_path: str) -> None:
    """Beta condition 4 — `os.replace` is only atomic within one filesystem."""
    _tdir = _os_flush.path.dirname(tmp_path) or "."
    _fdir = _os_flush.path.dirname(final_path) or "."
    if _os_flush.path.abspath(_tdir) != _os_flush.path.abspath(_fdir):
        raise RuntimeError(
            f"temp {tmp_path!r} and destination {final_path!r} are in "
            f"different directories — os.replace would not be atomic")
    if _os_flush.stat(_tdir).st_dev != _os_flush.stat(_fdir).st_dev:
        raise RuntimeError(
            f"temp {tmp_path!r} and destination {final_path!r} are on "
            f"different filesystems — os.replace would not be atomic")


# ═════════════════════════════════════════════════════════════════════════════
# [S172 Phase-5 D6.2] THE RUN CONTEXT — resolved ONCE at run start, then frozen
# ═════════════════════════════════════════════════════════════════════════════
# The flush can no longer be a pure function of the accumulator. It must:
#   * run the three walls `finalize_run` applies before L2 over every NEWLY
#     observed raw record (REV5 §7.2) — and two of those walls need the run's
#     declared seed interval and run identity;
#   * stamp `run_context_digest` into both members (§4.3);
#   * maintain the CUMULATIVE canonical state across flushes, because the clear
#     is now enabled and memory holds only what arrived since the last flush.
#
# All of that is exactly the information a resumed run must be able to verify it
# is resuming, so it is one object, installed once, and never re-derived
# mid-run. A flush with NO installed context FAILS CLOSED and clears nothing: an
# absent context is not a neutral "unknown", it means nobody established what
# this run is, and clearing memory against an unverifiable checkpoint is the
# precise failure D6.2 exists to prevent.
_flush_run_context = None


def _install_flush_run_context(context) -> None:
    """Install this process's D6.2 run context. Once per run."""
    global _flush_run_context, _flush_sequence, _flush_last_count
    _flush_run_context = context
    _flush_sequence = int(getattr(context, "sequence", 0))
    _flush_last_count = 0


def _active_flush_run_context():
    """The installed run context, or None. Never discovers one."""
    return _flush_run_context


def _clear_flush_run_context() -> None:
    """Drop the context — for harnesses and for a process that genuinely starts
    a new run in-process. Never called mid-run on the certifying path."""
    global _flush_run_context
    _flush_run_context = None


def _flush_next_checkpoint_id() -> str:
    """A fresh transaction id. ONE descriptor per transaction, built before
    either temp is written and stamped on BOTH members — that identity is what
    makes an interrupted replacement detectable at all."""
    return _uuid_flush.uuid4().hex


def _flush_tmp_name(final_path: str) -> str:
    """The temp target for `final_path`, in the SAME directory (so `os.replace`
    is a same-filesystem atomic rename).

    [D6.1 / D1] The pre-repair code built `<final> + ".flush.tmp"` and passed
    that NAME to `np.savez_compressed`, which appends `.npz` when the name
    lacks one — numpy wrote `...flush.tmp.npz`, and the following
    `os.replace("...flush.tmp", ...)` raised FileNotFoundError into a broad
    `except`. The helper has therefore been a silent no-op since S152.

    The name deliberately still has NO `.npz` tail: the suffix rewrite is
    defeated by the WRITE MECHANISM (an open file handle — see
    `_flush_write_npz`), not by the spelling of the name. Gating it that way is
    strictly stronger, because the property then holds for ANY future temp
    name, including one that reintroduces this exact bug.
    """
    return final_path + _CHECKPOINT_TMP_SUFFIX.format(pid=_os_flush.getpid())


def _flush_write_npz(tmp_path: str, arrays: dict) -> None:
    """Write a COMPLETE, fsynced temp file. Never touches a final name.

    `savez_compressed` is handed an OPEN FILE HANDLE, so numpy writes to
    exactly `tmp_path`: the implicit-`.npz` logic applies only to a string
    filename, never to a file object.

    The fsync is not decoration. `os.replace` is atomic with respect to the
    DIRECTORY ENTRY, but without fsync a power-loss crash can leave the renamed
    file truncated or zero-length — "atomic" without durability is not a
    checkpoint, and durability is the point of D6.1.
    """
    with open(tmp_path, "wb") as _fh:
        _np_flush.savez_compressed(_fh, **arrays)
        _fh.flush()
        _os_flush.fsync(_fh.fileno())


def _flush_fsync_dir(dir_path: str) -> None:
    """Persist the renames themselves, not just the file contents."""
    _fd = _os_flush.open(dir_path, _os_flush.O_RDONLY)
    try:
        _os_flush.fsync(_fd)
    finally:
        _os_flush.close(_fd)


def _flush_remove_temps(*paths) -> None:
    """Requirement 5: temps are removed on EVERY path, success and failure."""
    for _p in paths:
        try:
            _os_flush.unlink(_p)
        except FileNotFoundError:
            pass
        except OSError as _ue:
            print(f"[S152-FLUSH] Warning: could not remove temp {_p}: {_ue}",
                  file=_sys_flush.stderr)


def _flush_purge_stale_temps(dir_path: str) -> int:
    """Remove temp debris left behind by a CRASHED run (crash point (a)).

    A process killed mid-write cannot run its own `finally`, so its orphans are
    collected by the next flush. Only temps whose embedded pid is NO LONGER
    ALIVE are removed: `optimize_window` can run partition workers in parallel
    against one CWD, and a blind `*.tmp` sweep would delete a live sibling's
    in-flight temp. Returns the number removed.
    """
    import glob as _glob
    import re as _re_flush
    _pat = _re_flush.compile(r"\.flush-(\d+)\.tmp$")
    _n = 0
    for _p in _glob.glob(_os_flush.path.join(dir_path, "*.tmp")):
        _m = _pat.search(_p)
        if _m is None:
            continue
        _pid = int(_m.group(1))
        try:
            _os_flush.kill(_pid, 0)
            continue          # owner still alive — not ours to remove
        except ProcessLookupError:
            pass              # owner is gone: genuine orphan
        except OSError:
            continue          # e.g. EPERM — someone else's live process
        try:
            _os_flush.unlink(_p)
            _n += 1
        except OSError:
            pass
    return _n


def _flush_npz_incremental(accumulator: dict, label: str = "",
                           force: bool = False) -> None:
    """
    Write the CANONICAL 24-FIELD accumulator checkpoint, then clear what it
    persisted.

    [B107 2026-12-07] `force=True` bypasses the `_FLUSH_EVERY` cadence
    threshold for the PENDING tail: the end of each objective and the trial-end
    callback pass it, so each trial ATTEMPTS to checkpoint its tail before COMPLETE
    (B39 removed the S149 per-trial write). The records are durable only after a
    successful validated write; on a failure the D2 contract below keeps them in
    memory and the study body records the trial as undurable
    (`_flush_pending_count`, Q5 s132a). The un-forced cadence rule itself is unchanged, and
    a forced flush with nothing pending since the last flush still writes
    nothing.

    [D6.2] THE BINDING ORDER (§8), and the clear is the LAST step:

        construct cumulative canonical state
        write both temporary artifacts
        fsync/close as required
        validate both temporary artifacts
        replace destination A
        replace destination B
        validate the installed pair
        only then clear the flushed in-memory entries

    A failure at ANY step leaves every candidate in memory. A mutant that clears
    between the two replaces must fail, and does: the clear is textually and
    causally after `_write_checkpoint_transaction` returns, and that function
    only returns after re-reading BOTH installed members from disk.

    [D6.2] THREE PROTECTIONS BEFORE ANY CLEAR (§7.2). Every NEWLY OBSERVED raw
    record passes the walls `finalize_run` applies before L2, in its order:
    `_validate_raw_candidates` -> `_validate_candidate_coverage` ->
    `_validate_candidate_identity`. They are IMPORTED, not duplicated. This must
    happen BEFORE reconciliation, because reconciliation compacts losers away
    and a malformed LOSING candidate must fail the run rather than vanish during
    selection.

    [D6.2] MEMBER ASYMMETRY. Member A is a MARKER / COMPATIBILITY STUB carrying
    `seed`, `score` and its identity block. It is not an accumulator backup, it
    is never merged from, and nothing here reads it as a source of state. Member
    B is the sole recovery payload. The pre-D6.2 "merge the prior member A from
    disk" step is GONE — with the clear enabled the cumulative state lives in the
    run context, seeded from member B on resume, so member A never has to be
    read back as data.

    [D6.1, retained] SEQUENTIAL-ATOMIC WITH SELF-REPAIR, and
    explicitly NOT jointly atomic. Both temps are written to completion first, then the two
    `os.replace` calls run back-to-back. Each file INDIVIDUALLY is always either
    its complete prior content or its complete new content. The PAIR is not
    atomic: a crash between the two replaces leaves member A new and member B
    old. That mixed state is detected by TRANSACTION IDENTITY, never by
    comparing seed sets, and `recover_checkpoint`'s nine-row matrix decides what
    it means. True joint atomicity needs a directory swap or a manifest, which
    is out of scope — so this documents the property the code actually keeps
    instead of claiming one it cannot.

    [D6.1, retained] COMPRESSION IS CORRECT HERE AND IS NOT GOVERNED BY D5
    §6.7.A. That ban applies to the CERTIFIED ARTIFACT written by the miner NPZ
    writer, where D5 enforces it with `_assert_stored_uncompressed` and mutant
    M6a (which reds on `compress_type=8`). The checkpoint is written under a
    different name in a different directory and is never consumed by Steps 2-6.
    Do NOT "harmonize" the two — making this uncompressed buys nothing, and
    making the artifact compressed reds D5's M6a.

    [D6.1, retained] FAILURE CONTRACT (D2) — non-fatal to the trial, never
    silent:
      * WRITE FAILURE (`OSError`) — loud ERROR on stderr with a traceback,
        counted in `_flush_failure_count`, and ALL candidates retained.
      * UNEXPECTED (any other exception, including every `CheckpointError` and
        `AccumulatorConsistencyError`) — loud UNEXPECTED ERROR on stderr with a
        traceback, counted, and ALL candidates retained.

    [B123 d4, s414a; owner 2026-12-19 08:49, P1 option B; s424a, owner
    2026-12-19 11:18 AM, option (b)] ONE EXCEPTION TO D2: a flush into a
    checkpoint folder that was taken under the folder lock (by this process or
    by the process it was forked from) runs the lock self-check before writing: (i) this
    process is the process that took the lock, and (ii) `checkpoint.lock` at the
    path is still the file it locked. If either fails, the flush is NOT a D2
    failure: it writes nothing, prints the REFUSED line with B148 cause
    checkpoint_folder_lock_lost (or checkpoint_lock_storage_error) and the
    PROCESS ENDS at once, non-zero (utils/checkpoint_folder_lock.py
    stop_unless_held). Every other flush failure keeps the D2 contract above.
    """
    global _flush_last_count, _flush_success_count, _flush_failure_count
    global _flush_last_error, _flush_sequence, _flush_state_digest

    # [B107 2026-12-07] a FORCED flush (trial end) bypasses the cadence
    # threshold: each trial attempts to checkpoint its tail before COMPLETE.
    # The un-forced cadence rule itself is unchanged.
    bidi = accumulator.get("bidirectional", [])
    current_count = len(bidi)

    new_since_last = current_count - _flush_last_count
    if new_since_last < _FLUSH_EVERY:
        if not force:
            return  # not enough new survivors yet
    if new_since_last <= 0:
        # Nothing arrived since the last flush — nothing to write, forced or
        # not. This must sit before the run-context check, or every trial-end
        # callback with an empty tail would fail closed loudly.
        return

    _ctx = _active_flush_run_context()
    if _ctx is None:
        # FAIL CLOSED, LOUDLY, AND CLEAR NOTHING. An absent context is not a
        # neutral "unknown": it means no run identity, no declared seed
        # interval and no `run_context_digest`, so the three walls cannot run
        # and a written checkpoint could never be verified on resume.
        _flush_failure_count += 1
        _flush_last_error = RuntimeError("no D6.2 run context installed")
        print(f"[S172-D6.2-CHECKPOINT] ERROR: no run context is installed, so "
              f"the canonical checkpoint cannot be written or verified "
              f"(non-fatal to the trial; ALL {current_count:,} candidates "
              f"retained in memory, NOTHING cleared). "
              f"`_install_flush_run_context` must run at run start.",
              file=_sys_flush.stderr)
        return

    _ckpt_dir   = _ctx.checkpoint_dir
    _ACCUM_NPZ, _BINARY_NPZ = _ctx.member_paths()
    _tmp        = _flush_tmp_name(_ACCUM_NPZ)
    _tmp_bin    = _flush_tmp_name(_BINARY_NPZ)

    try:
        # Beta path conditions 4 and 5, checked BEFORE anything is written.
        _flush_assert_not_alias(_ACCUM_NPZ)
        _flush_assert_not_alias(_BINARY_NPZ)
        # [B123 d4, O1; s414a P1 option B, gap 3] the self-check, before anything is written,
        # for a folder taken under the lock by this process or by the process it was forked
        # from (a forked child holds nothing and fails check i). Lost -> the process ends here,
        # non-zero, having written nothing (NOT the D2 tier). A context installed without the
        # lock (the D6.2 unit harness) is not checked here; the trial start and the publication
        # of a run check unconditionally.
        if _flush_folder_requires_lock(_ckpt_dir):
            _verify_checkpoint_folder_lock(_ckpt_dir, where="checkpoint flush")

        _os_flush.makedirs(_ckpt_dir, exist_ok=True)
        _flush_assert_same_filesystem(_tmp, _ACCUM_NPZ)
        _flush_assert_same_filesystem(_tmp_bin, _BINARY_NPZ)
        _flush_purge_stale_temps(_ckpt_dir)

        # ── §7.2 THE THREE WALLS, over every NEWLY OBSERVED raw record ───────
        # Before reconciliation, because reconciliation compacts losers away.
        _new_records = list(bidi)
        _validate_new_raw_records(
            _new_records,
            seed_start=_ctx.seed_start,
            seed_end_exclusive=_ctx.seed_end_exclusive,
            prng_base=_ctx.prng_base,
            skip_modes_executed=_ctx.skip_modes_executed)

        # ── §8 step 1: construct the cumulative canonical state ──────────────
        # Replay normalization, then the frozen `_select_l2_winners`. This is
        # NOT a second winner policy: step 2 collapses a bit-identical 24-field
        # replay, step 3 raises on a same-key/different-content collision, and
        # only step 4 selects — through the imported L2 key, never a local one.
        _cumulative = _reconcile_candidates(_ctx.cumulative, _new_records)

        # ── §8 steps 2-7: write, validate, replace A, replace B, validate ────
        _txn = _write_checkpoint_transaction(
            _ctx, _cumulative,
            checkpoint_id=_flush_next_checkpoint_id(),
            write_npz=_flush_write_npz,
            replace=_os_flush.replace,
            fsync_dir=_flush_fsync_dir,
            tmp_name=_flush_tmp_name)
        _flush_sequence = _txn["checkpoint_sequence"]
        # [U-34 (b), v6 Q9 item 2] kept beside the sequence for record_ingest
        _flush_state_digest = _txn["canonical_state_digest"]

        # ── §8 step 8: ONLY NOW is the on-disk pair complete and verified ────
        _flush_last_count     = current_count
        _flush_success_count += 1

        if _FLUSH_CLEAR_IN_MEMORY:
            # [S166 / D6.2] The POSITION is the contract and is gated: the clear
            # runs strictly AFTER both replaces have returned AND after the
            # installed pair has been read back and validated, so no candidate
            # is ever dropped on a path where the checkpoint did not land. What
            # is cleared is now recoverable — that is the whole of D6.2.
            accumulator["bidirectional"] = []
            _flush_last_count = 0

        _tag = f" [{label}]" if label else ""
        print(
            f"[S172-D6.2-CHECKPOINT]{_tag} canonical checkpoint written: "
            f"{_txn['logical_candidate_count']:,} canonical records "
            f"(+{new_since_last} raw this flush, threshold={_FLUSH_EVERY}, "
            f"seq={_txn['checkpoint_sequence']}, "
            f"state={_txn['canonical_state_digest'][:12]}…, "
            f"cleared={'yes' if _FLUSH_CLEAR_IN_MEMORY else 'no'})"
        )

    except OSError as _fe:
        # WRITE FAILURE tier — recoverable in kind (ENOSPC, EACCES, EIO), but
        # never silent. ALL candidates stay in memory.
        import traceback as _tb_flush
        _flush_failure_count += 1
        _flush_last_error = _fe
        print(f"[S172-D6.2-CHECKPOINT] ERROR: checkpoint write FAILED "
              f"(non-fatal to the trial; ALL {current_count:,} candidates "
              f"retained in memory, NOTHING cleared): {_fe!r}",
              file=_sys_flush.stderr)
        _tb_flush.print_exc(file=_sys_flush.stderr)

    except Exception as _fe:
        # UNEXPECTED tier — a contract or programming error, not a disk
        # condition. Loudest of the three, still non-fatal to the trial. Every
        # CheckpointError and every AccumulatorConsistencyError lands here.
        import traceback as _tb_flush
        _flush_failure_count += 1
        _flush_last_error = _fe
        print(f"[S172-D6.2-CHECKPOINT] UNEXPECTED ERROR: canonical checkpoint "
              f"raised {type(_fe).__name__} (non-fatal to the trial; ALL "
              f"{current_count:,} candidates retained in memory, NOTHING "
              f"cleared): {_fe!r}", file=_sys_flush.stderr)
        _tb_flush.print_exc(file=_sys_flush.stderr)

    finally:
        # Requirement 5 — temps removed on EVERY path, success and failure.
        _flush_remove_temps(_tmp, _tmp_bin)


def _flush_folder_requires_lock(checkpoint_dir) -> bool:
    """[B123 d4; s414a gap 3] True when `checkpoint_dir` was taken under the folder lock by this
    process or by a process this one was forked from (utils/checkpoint_folder_lock.py
    folder_requires_lock): the flush then runs the self-check. s409a checked only folders whose
    held entry was this pid's, so a forked child skipped the check. Read-only; never opens the
    lock file."""
    from utils.checkpoint_folder_lock import folder_requires_lock
    return folder_requires_lock(checkpoint_dir)


def _flush_pending_count(accumulator: dict) -> int:
    """[Q5 s132a, Beta X-STEP1-RESUME R1 Q5] How many records in `accumulator` are
    NOT yet in a successfully written and validated checkpoint: 0 after a successful
    flush (cleared, or counted into `_flush_last_count`), >0 after a failed one (the
    D6 failure contract keeps every record in memory) or when no flush ran. Read-only.
    The B107 forced flush is an ATTEMPT; this is how the study body learns whether
    the attempt made the trial's records durable before Optuna marks it COMPLETE."""
    if accumulator is None:
        return 0
    return max(0, len(accumulator.get("bidirectional", [])) - _flush_last_count)


def _checkpoint_finalizer_input(accumulator: dict) -> list:
    """The COMPLETE 24-field candidate list `finalize_run` must receive (§8).

    With the clear enabled, `accumulator['bidirectional']` is only the tail that
    has arrived since the last checkpoint — the truncated stump. The finalizer's
    input is the cumulative canonical state reconciled with that tail, which is
    what makes "the finalizer still receives complete 24-field input via the
    resume path" a property of the code rather than a claim about it.

    With NO context installed nothing was ever cleared, so the raw list IS the
    complete input and is returned unchanged.

    §4.5 wording, deliberately: the finalizer's `raw_candidate_count` becomes
    *the records supplied to the finalizer by the resumed execution* — neither
    the original process's raw count nor a cumulative count across all
    pre-compaction observations. NO SIDECAR-FIELD PARITY IS CLAIMED.
    """
    _tail = list(accumulator.get("bidirectional", []))
    _ctx = _active_flush_run_context()
    if _ctx is None:
        return _tail
    # The same three walls, over the records that never reached a checkpoint —
    # otherwise a malformed loser in the tail could vanish in reconciliation
    # instead of failing the run.
    _validate_new_raw_records(
        _tail,
        seed_start=_ctx.seed_start,
        seed_end_exclusive=_ctx.seed_end_exclusive,
        prng_base=_ctx.prng_base,
        skip_modes_executed=_ctx.skip_modes_executed)
    return _reconcile_candidates(_ctx.cumulative, _tail)


def _take_checkpoint_folder_lock(checkpoint_dir, *, run_id, role):
    """[B123 d4, row B166] The per-checkpoint-folder lock (utils/checkpoint_folder_lock.py): held
    until this process ends; refuses at once, naming the holder, with a named B148 cause
    (CheckpointFolderBusyError, or CheckpointRootNotLocalError for a non-local root). Never
    caught on the Step 1 path, so the run exits non-zero (owner 2026-12-14 13:58 items 1-5).
    Step 1 stopped. B148 policy calls for owner escalation without automatic retry [s550a, Beta
    R5 Q7]. A second take in this process runs the self-check (O1)."""
    from utils.checkpoint_folder_lock import take_checkpoint_folder_lock
    holder = take_checkpoint_folder_lock(checkpoint_dir, run_id=run_id, role=role)
    print(f"[B123-D4-LOCK] checkpoint folder held by this process until it ends: "
          f"dir={checkpoint_dir} run_id={run_id} role={role} pid={holder.get('pid')} "
          f"filesystem={holder.get('filesystem')}")
    return holder


def _verify_checkpoint_folder_lock(checkpoint_dir, *, where):
    """[B123 d4, owner 2026-12-18 21:45 O1; s414a, owner 2026-12-19 08:49 P1 option B] The
    self-check, fail closed: unless this process still holds the lock of `checkpoint_dir`
    (utils/checkpoint_folder_lock.py, verify_checkpoint_folder_held, checks i-ii), it prints
    `[B123-D4-LOCK] <where>: REFUSED B148_CAUSE=...` and ENDS THE PROCESS at once, non-zero
    (stop_unless_held, os._exit): no handler, `finally`, Optuna tell or ledger record runs after
    it. `where` names the write it guards."""
    from utils.checkpoint_folder_lock import stop_unless_held
    stop_unless_held(checkpoint_dir, where=where)


def _fresh_checkpoint_run_id(fresh_run_id: str = "", fresh_label: str = "") -> str:
    """[B160, factored by d4] The checkpoint id of a fresh run: `<label>--step1_<hex>` when a
    label is configured, else `step1_<hex>` (or the legacy `_flush_run_id()` when no Step 1 id is
    given). One function, so the early lock of a fresh n_parallel > 1 run and
    `_prepare_checkpoint_run_context` name the same folder."""
    _label = fresh_label or os.environ.get(_CHECKPOINT_RUN_ID_ENV)
    if fresh_run_id and _label:
        fresh_run_id = f"{_validate_checkpoint_run_id(_label)}--{fresh_run_id}"
    return _validate_checkpoint_run_id(fresh_run_id or _flush_run_id())


class CheckpointResumeError(RuntimeError):
    """[S172 D6.2] A resume request cannot be honoured. Always fail-closed.

    Distinct from `utils.checkpoint_d6_2.CheckpointError`: that family covers
    the artifact (schema, identity, recovery), this one covers the REQUEST —
    an unusable combination of controls, or a trial namespace that would
    manufacture corruption.
    """


def _checkpoint_dataset_identity(dataset_path: str):
    """The run's dataset IDENTITY and DIGEST for `run_context_digest` (§4.3).

    Prefers the P0.5 frozen identity, which is the run's authority: resolved
    once at run start, immutable, and carrying the version id the pointer
    manifest published. Falls back to deriving the digest from the file itself
    only when this process never froze one (a harness, a direct call) — never to
    a default, and never to a value that would make two different datasets look
    like one.

    Returns `(version_id, filename, sha256)`. The ABSOLUTE PATH IS DELIBERATELY
    NOT A COMPONENT: §4.3 excludes a mutable path, and the path is not part of
    what makes two runs the same run — the digest is.
    """
    from miner.dataset_authority import get_frozen_dataset, sha256_file
    _frozen = get_frozen_dataset()
    if _frozen is not None and _os_flush.path.abspath(dataset_path) == _frozen.path:
        return _frozen.version_id, _frozen.filename, _frozen.sha256
    return (None, _os_flush.path.basename(dataset_path),
            sha256_file(dataset_path))


def _checkpoint_execution_set_id():
    """The frozen execution set's `set_id`, or the CANONICAL NULL (§4.3).

    `active_execution_set()` is the CONSUMER api and every call counts as a
    consumer read — including a `None` read, which is the case that matters
    (Beta's freeze-after-read retraction). Both production entry points freeze
    before reaching here, so `None` means "inapplicable", never "not yet".
    """
    try:
        from execution_set import active_execution_set
    except ImportError:                                     # pragma: no cover
        return None
    _set = active_execution_set()
    return None if _set is None else _set.set_id()


def _select_checkpoint_run_id(selector: str) -> str:
    """Resolve an exact run ID or the single unfinished checkpoint under a label."""
    if not selector:
        return ""
    root = _flush_checkpoint_root()
    exact = Path(_resolve_checkpoint_dir(root, selector))
    if exact.exists():
        return selector

    prefix = f"{selector}--"
    matches = []
    known_label = selector == os.environ.get(_CHECKPOINT_RUN_ID_ENV)
    for entry in exact.parent.glob(f"{prefix}step1_*"):
        if not is_step1_run_id(entry.name[len(prefix):]):
            continue
        directory = Path(_resolve_checkpoint_dir(root, entry.name))
        known_label = True
        if ((directory / _CHECKPOINT_ALL_NAME).exists()
                or (directory / _CHECKPOINT_BINARY_NAME).exists()):
            if not (directory / _CHECKPOINT_COMPLETE).exists():
                matches.append(entry.name)
    if len(matches) > 1:
        raise CheckpointResumeError(
            f"checkpoint label {selector!r} matches multiple unfinished checkpoints: "
            + ", ".join(sorted(matches)))
    if matches:
        return matches[0]
    # Preserve the missing-checkpoint refusal for an explicit modern run ID.
    return selector if checkpoint_step1_run_id(selector) and not known_label else ""


def _prepare_checkpoint_run_context(*, dataset_path: str, prng_base: str,
                                    skip_modes_executed, seed_start: int,
                                    seed_count: int, resume_checkpoint: str,
                                    resume_study: bool, skip_delivery_on: bool = False,
                                    fresh_run_id: str = "", fresh_label: str = "",
                                    defer_resume_writes: bool = False):
    """Build the D6.2 run context, honouring §4.4's combination matrix.

    Returns `(context, resume_record_ordinal_floor_or_None)` — the second value
    is the maximum PERSISTED RECORD ORDINAL recovered from the checkpoint
    (`trial_number` in the canonical record domain, 1-based). It is NOT an
    Optuna trial number and has no arithmetic relationship to one; its sole
    consumer is the process-local record counter in `optimize_window`
    (BOUNDED REPAIR §1.3.2).

    §4.4 — THE TRIAL-NUMBER COLLISION. `trial_number` is part of the replay key
    `(seed, trial_number, skip_mode)`. A checkpoint-only resume with a FRESH
    Optuna study restarts trial numbering, so a new record can collide with a
    recovered one on the same key with different canonical contents — which
    §6.1 correctly raises as corruption. A RESTART WOULD MANUFACTURE CORRUPTION,
    so that combination is rejected here, BEFORE a single new candidate can be
    admitted:

        resume_checkpoint  resume_study   behaviour
        ------------------------------------------------------------------
        no                 no             normal fresh run
        no                 yes            existing Optuna behaviour, unchanged
        yes                yes            continue, with the persisted record
                                          ordinal continuing above the
                                          recovered maximum (the counter in
                                          `optimize_window`), and the resumed
                                          Optuna study PROVEN to have been
                                          loaded rather than silently created
                                          fresh (BOUNDED REPAIR §1.3.5)
        yes                no             MUST NOT begin new trials -> rejected
                                          with a specific error, because this
                                          codebase has no reconstruct/finalize-
                                          only surface to offer instead

    "Independent controls" means neither argument aliases or implicitly enables
    the other. It does NOT mean every combination may continue optimization —
    and nothing here silently turns one control on because the other was set.
    """
    _version_id, _filename, _sha = _checkpoint_dataset_identity(dataset_path)
    _commit, _clean = _repository_state()
    _components = _run_context_components(
        dataset_version_id=_version_id,
        dataset_filename=_filename,
        dataset_sha256=_sha,
        repository_commit=_commit,
        prng_base=prng_base,
        skip_modes_executed=tuple(skip_modes_executed),
        seed_start=int(seed_start),
        seed_count=int(seed_count),
        execution_set_id=_checkpoint_execution_set_id(),
    )
    if skip_delivery_on:
        # [SKIP-DELIVERY SWITCH] the arm is part of the run's identity ONLY when on, so a
        # baseline digest is unchanged and recovery refuses the other arm's checkpoint
        # (utils/checkpoint_d6_2.py _require_context; Beta R1 Q2)
        _components = dict(_components, **{SKIP_DELIVERY_CHECKPOINT_KEY: SKIP_DELIVERY_ON})
    _digest = _build_run_context_digest(_components)

    if not resume_checkpoint:
        # Each optimizer invocation has its own checkpoint. Keep a configured
        # checkpoint label as a prefix so it cannot merge fresh invocations.
        _run_id = _fresh_checkpoint_run_id(fresh_run_id, fresh_label)
        _fresh_dir = _resolve_checkpoint_dir(_flush_checkpoint_root(), _run_id)
        # [B123 d4, row B166] owner 2026-12-14 13:58 item 2: a fresh run locks its folder too,
        # before anything is written there; refused at once when another process holds it
        # (item 1). A fresh n_parallel > 1 run took it before its partition phase already
        # (optimize_window); this second take reuses the fd and runs the self-check (O1).
        _take_checkpoint_folder_lock(_fresh_dir, run_id=_run_id, role="fresh")
        _ctx = _CheckpointRunContext(
            run_id=_run_id,
            checkpoint_dir=_fresh_dir,
            run_context_digest=_digest, prng_base=prng_base,
            skip_modes_executed=tuple(skip_modes_executed),
            seed_start=int(seed_start), seed_count=int(seed_count),
            components=_components)
        print(f"[S172-D6.2-CHECKPOINT] fresh run context: run_id={_run_id} "
              f"context={_digest[:12]}… dir={_ctx.checkpoint_dir}")
        return _ctx, None

    # ---- resume requested --------------------------------------------------
    if not resume_study:
        # Row 4. Rejected BEFORE optimization, with a specific error.
        raise CheckpointResumeError(
            f"resume_checkpoint={resume_checkpoint!r} was requested with "
            f"resume_study=False. A checkpoint-only resume MUST NOT begin new "
            f"trials: a fresh Optuna study restarts trial numbering, and "
            f"trial_number is part of the replay key (seed, trial_number, "
            f"skip_mode), so a new record would collide with a recovered one "
            f"under the same key with different canonical contents — a restart "
            f"would MANUFACTURE the corruption §6.1 raises. Reconstructing or "
            f"finalizing the recovered accumulator without optimizing is not "
            f"offered here because no such surface exists in this entrypoint; "
            f"pass --resume-study together with --resume-checkpoint, and the "
            f"resumed study must begin above the recovered trial namespace."
        )

    _run_id = _validate_checkpoint_run_id(resume_checkpoint)
    _dir = _resolve_checkpoint_dir(_flush_checkpoint_root(), _run_id)
    # [B123 d4, row B166] owner 2026-12-14 13:58 items 1-3: the resume holds the folder before
    # recovery reads it, so recovery, the repaired pair, the provenance, every flush, every row
    # binding and the publication run under the lock, which is held until the process ends
    _take_checkpoint_folder_lock(_dir, run_id=_run_id, role="resume")
    _outcome = _recover_checkpoint(_dir, run_id=_run_id,
                                   run_context_digest=_digest)

    _ctx = _CheckpointRunContext(
        run_id=_run_id, checkpoint_dir=_dir, run_context_digest=_digest,
        prng_base=prng_base, skip_modes_executed=tuple(skip_modes_executed),
        seed_start=int(seed_start), seed_count=int(seed_count),
        components=_components,
        # §4.6 — the NEXT sequence exceeds the highest STRUCTURALLY VALID
        # sequence observed in either member, including a discarded newer A
        # marker. `write_transaction` increments, so the context carries
        # `next - 1`.
        sequence=int(_outcome.next_sequence) - 1,
        cumulative=[dict(r) for r in _outcome.records],
        resume_provenance=_outcome.provenance(), repair_pair=_outcome.repair_pair)

    # [BOUNDED REPAIR §1.3.1] The maximum recovered RECORD ORDINAL. Named for
    # what it is: `trial_number` is a canonical RECORD field, 1-based, produced
    # by the process-local counter in `optimize_window` — never `trial.number`.
    _record_ordinal_floor = max(
        (int(r["trial_number"]) for r in _outcome.records), default=None)
    print(f"[S172-D6.2-CHECKPOINT] RESUMED run_id={_run_id} "
          f"row={_outcome.row} records={len(_outcome.records):,} "
          f"state={_outcome.canonical_state_digest[:12]}… "
          f"next_sequence={_outcome.next_sequence} "
          f"resume_record_ordinal_floor={_record_ordinal_floor}")
    print(f"[S172-D6.2-CHECKPOINT] the optimizer execution cursor is NOT "
          f"restored — D6.2 does not claim it (REV5 §0).")

    if not defer_resume_writes:
        _persist_checkpoint_resume(_ctx)
    return _ctx, _record_ordinal_floor


def _persist_checkpoint_resume(context):
    _install_flush_run_context(context)
    if checkpoint_step1_run_id(context.run_id):
        # An exact ID can reopen a finished run. Clearing its marker allows
        # label recovery if this new attempt is interrupted.
        Path(context.checkpoint_dir, _CHECKPOINT_COMPLETE).unlink(missing_ok=True)
    if context.repair_pair:
        # §5 — a fresh pair is installed and validated BEFORE optimization
        # continues. Rows 1, 2, 4 and 5 all reach here; row 6 (a consistent
        # same-transaction pair) does not, because there is nothing to repair.
        _install_repaired_checkpoint_pair(context, {})
    _write_resume_provenance(context)


#: §4.5 — where the durable resumed-run provenance is persisted. A sibling of
#: the checkpoint members inside the run-isolated directory, so it travels with
#: the thing it describes and is removed with it; never a finalizer-owned path.
_RESUME_PROVENANCE_NAME = "resume_provenance.json"


def _write_resume_provenance(context) -> None:
    """§4.5 — record the resumed-run provenance DURABLY, at minimum:
    recovered checkpoint run id · checkpoint id and sequence ·
    `canonical_state_digest` · recovered canonical-record count.

    Written with the same fsync-then-atomic-replace discipline as the members,
    because provenance that can be lost by a crash is not provenance. It is
    ALSO echoed into the finalizer's post-success summary by `optimize_window`,
    so a reader of the certified generation can find it without knowing the
    checkpoint directory exists.
    """
    if context.resume_provenance is None:
        return
    _path = _os_flush.path.join(context.checkpoint_dir,
                                _RESUME_PROVENANCE_NAME)
    _tmp = _flush_tmp_name(_path)
    _payload = dict(context.resume_provenance)
    _payload["run_context_digest"] = context.run_context_digest
    _payload["run_context_components"] = context.components
    try:
        with open(_tmp, "w", encoding="utf-8") as _fh:
            json.dump(_payload, _fh, indent=2, sort_keys=True)
            _fh.flush()
            _os_flush.fsync(_fh.fileno())
        _os_flush.replace(_tmp, _path)
        _flush_fsync_dir(context.checkpoint_dir)
    finally:
        _flush_remove_temps(_tmp)
    print(f"[S172-D6.2-CHECKPOINT] resume provenance written: {_path}")


def _install_repaired_checkpoint_pair(context, accumulator: dict) -> None:
    """§5 — recovery installs and validates a FRESH PAIR before optimization
    continues, sequenced per §4.6.

    Called only on the resume path. It writes the recovered state straight back
    out as a complete, validated transaction, which is what repairs a mixed pair
    (row 2, 4 and 5) rather than leaving the run to trust a half-installed one.
    It does NOT clear anything: the accumulator is empty at this point and there
    is nothing this transaction has persisted on its behalf.
    """
    _os_flush.makedirs(context.checkpoint_dir, exist_ok=True)
    _path_a, _path_b = context.member_paths()
    _flush_assert_not_alias(_path_a)
    _flush_assert_not_alias(_path_b)
    _tmp_a, _tmp_b = _flush_tmp_name(_path_a), _flush_tmp_name(_path_b)
    try:
        _flush_assert_same_filesystem(_tmp_a, _path_a)
        _flush_assert_same_filesystem(_tmp_b, _path_b)
        _txn = _write_checkpoint_transaction(
            context, context.cumulative,
            checkpoint_id=_flush_next_checkpoint_id(),
            write_npz=_flush_write_npz, replace=_os_flush.replace,
            fsync_dir=_flush_fsync_dir, tmp_name=_flush_tmp_name)
    finally:
        _flush_remove_temps(_tmp_a, _tmp_b)
    print(f"[S172-D6.2-CHECKPOINT] repaired pair installed and validated at "
          f"sequence {_txn['checkpoint_sequence']} "
          f"({_txn['logical_candidate_count']:,} canonical records)")


# ─────────────────────────────────────────────────────────────────────────────
# END [S152] incremental flush helper
# ─────────────────────────────────────────────────────────────────────────────

def _build_test_result_from_pw(pw_result: dict, accumulator, config,
                                prng_base: str, trial_number: int,
                                optuna_trial=None):
    """
    Convert a PWC / ZMQ `step1_trial_populations_v2` result into a TestResult
    and update the accumulator with canonical per-mode candidate records.

    Mirrors the accumulator logic in the original run_bidirectional_test path —
    and as of S172 Phase-5 D3.25 that docstring is finally TRUE. The legacy
    sieve path appends the two modes INDEPENDENTLY at two separate sites
    (:686 constant, :788 variable) with per-mode maps and per-mode aggregates.
    This adapter used to union them (`for seed in bidi_constant | bidi_variable`)
    into ONE record labelled variable, which destroyed the constant candidate of
    any cross-mode seed before the L2 competition boundary, stamped constant-mode
    rates and constant-biased aggregates onto variable records, and emitted a
    string `skip_range` plus a fabricated scalar `"all"` sessions.

    Ordering is trial-major, mode-minor (trial N constant, then trial N
    variable), matching legacy. It is deterministic and decides no winner —
    D3.5's explicit L2 key remains authoritative.

    NOTE the deliberate asymmetry: `TestResult.bidirectional_count` still
    exposes the COMBINED constant+variable total as run telemetry, but that
    value is never copied into a record's mode-specific `bidirectional_count`.
    """
    from window_optimizer import TestResult
    from utils.canonical_records import (
        CanonicalRecordContractError,
        normalize_trial_populations,
        validate_trial_populations,
    )

    # ---- D3.25-A adapter ingress wall [C4] --------------------------------
    # Independent of the producer's own egress validation, and FIRST: nothing
    # below may touch the accumulator until the result is proven well-formed,
    # so a malformed or test-mutated result fails before even one candidate is
    # appended (G4). Two boundaries is what makes either meaningful — deleting
    # one must be caught while the other stays intact (G11).
    validate_trial_populations(pw_result, origin="adapter-ingress")

    # Direct subscript, never `.get(name, {})`: a missing v2 field is a contract
    # violation, not an empty population. (validate_trial_populations has
    # already proven every one of these keys is present.)
    fwd_map_constant = pw_result["forward_map_constant"]
    rev_map_constant = pw_result["reverse_map_constant"]
    fwd_map_variable = pw_result["forward_map_variable"]
    rev_map_variable = pw_result["reverse_map_variable"]
    bidi_constant    = pw_result["bidirectional_constant"]
    bidi_variable    = pw_result["bidirectional_variable"]

    # Telemetry only — these four lists never inform a canonical record, and no
    # map is ever reconstructed from one (REV3 §0.3, binding: PWC builds them
    # from the raw survivor sequence, ZMQ from map keys).
    fwd_records   = pw_result.get("forward_records", [])
    rev_records   = pw_result.get("reverse_records", [])
    fwd_h_records = pw_result.get("forward_records_hybrid", [])
    rev_h_records = pw_result.get("reverse_records_hybrid", [])

    total_bidi = len(bidi_constant) + len(bidi_variable)

    if accumulator is not None:
        # The adapter reads the mandatory WindowConfig attributes DIRECTLY and
        # passes validated values down — `normalize_trial_populations` never
        # receives a config object and performs no attribute lookup [C2].
        # `sessions` is a required WindowConfig field (window_optimizer.py:86),
        # so its absence is a malformed substitute object and fails closed here
        # rather than being fabricated into the legacy scalar "all".
        try:
            _sessions = config.sessions
        except AttributeError as _exc:
            raise CanonicalRecordContractError(
                f"trial {trial_number}: config {type(config).__name__} has no "
                f"'sessions'. WindowConfig declares it as a required field; the "
                f"legacy `getattr(config, 'sessions', 'all')` fallback that "
                f"silently invented a session name is removed (D3.25 §3.4)."
            ) from _exc

        constant_records, variable_records = normalize_trial_populations(
            fwd_map_constant, rev_map_constant,
            fwd_map_variable, rev_map_variable,
            window_size  = config.window_size,
            offset       = config.offset,
            skip_min     = config.skip_min,
            skip_max     = config.skip_max,
            sessions     = _sessions,
            trial_number = trial_number,
            prng_base    = prng_base,
        )
        # Trial-major, mode-minor. A seed present in BOTH modes yields TWO
        # records carrying their own mode's rates and aggregates; D1/D2
        # established that cross-mode duplication is legitimate.
        accumulator['bidirectional'].extend(constant_records)
        accumulator['bidirectional'].extend(variable_records)

        # [S166-ACCUM] Count only — full objects not retained for forward/reverse.
        accumulator['forward_count'] = accumulator.get('forward_count', 0) + len(fwd_records) + len(fwd_h_records)
        accumulator['reverse_count'] = accumulator.get('reverse_count', 0) + len(rev_records) + len(rev_h_records)

        # [S152] Flush survivors to disk as-found (incremental, threshold-gated).
        # [B107 BREAK-2 2026-12-07, attack s126c BREAK 2] FORCED here, at the
        # end of the objective's accumulator work, BEFORE the objective
        # returns: Optuna marks the trial COMPLETE only after the objective
        # returns, and a kill -9 after that point must not leave a COMPLETE
        # trial with its 1-9 pending records only in memory. The trial-end
        # callback runs even later (after the slow best-config and survivor
        # writes), so it cannot be the only protection.
        _flush_npz_incremental(accumulator, label=f"chunk/trial-{trial_number}",
                               force=True)

    return TestResult(
        config             = config,
        forward_count      = len(fwd_map_constant),
        reverse_count      = len(rev_map_constant),
        bidirectional_count= total_bidi,
        iteration          = trial_number,
    )


# ============================================================================
# [U-34 (b), design v6 2.1 STEP1 row, 3.6, Q9, Q13] ALLOCATION MODE, OFF BY
# DEFAULT. Reached only when the Step 1 coordinator object carries
# `u34_allocation = True` (no CLI route yet; the attribute is the switch). With
# the attribute absent or False none of these functions runs and every call below
# is byte-for-byte today's.
# ============================================================================
_U34_REQUIRED_SETTINGS = ("record_root", "reaper_deadline_s", "idle_limit_s", "workers")


class U34AllocationRefused(RuntimeError):
    """Allocation mode was asked for and cannot be honoured (a setting is
    missing, or Step 1's decided-on provenance bytes fail Q13 (1)-(5))."""


def _u34_open_allocation(coordinator, n_parallel: int):
    """Open the study's allocation (v6 1 lines 1-2) and start its local workers.
    Returns None when the switch is off. Every setting is REQUIRED (no hidden
    default): the reaper deadline is M4's number and the idle limit M3's, neither
    measured yet (v6 4.3); the worker set and the record root are the
    operator's. `open()` itself refuses `n_parallel > 1` and a staging folder the
    coordinator's resolver refuses (`OPEN_FAILED: no staging_dir`)."""
    if not getattr(coordinator, 'u34_allocation', False):
        return None
    import socket as _socket_u34
    import sys as _sys_u34
    import time as _time_u34
    from miner.allocation import Allocation, AllocationReaders
    if not getattr(coordinator, 'use_range_miner', False):
        raise U34AllocationRefused("allocation mode needs the RANGE-MINER backend "
                                   "(use_range_miner)")
    s = dict(getattr(coordinator, 'u34_allocation_settings', None) or {})
    missing = [k for k in _U34_REQUIRED_SETTINGS if not s.get(k)]
    if missing:
        raise U34AllocationRefused(
            f"allocation mode settings missing (no defaults): {missing}")
    rec_dir = _os_flush.path.join(
        s['record_root'], f"alloc_{_time_u34.strftime('%Y%m%dT%H%M%SZ', _time_u34.gmtime())}"
                          f"_{_os_flush.getpid()}_{_uuid_flush.uuid4().hex[:6]}")
    # [s398a X5, s352a G6] step 5's ledger read and the reader census, bound to
    # the allocation once it exists (both run on the reaper's bounded helpers).
    readers = AllocationReaders()
    alloc = Allocation(
        rec_dir, reaper_deadline_s=float(s['reaper_deadline_s']),
        host=getattr(coordinator, 'miner_host', '0.0.0.0'),
        port=int(getattr(coordinator, 'miner_port', 5700)),
        staging_reader=readers.staging, reader_census=readers.census,
        **{k: s[k] for k in ("boundary_ack_timeout_s", "boundary_ack_timeout_by_card",
                             "grace_s", "start_resolution_deadline_s") if k in s})
    readers.alloc = alloc
    host = _socket_u34.gethostname()
    specs = []
    for w in s['workers']:
        gid = int(w['gpu_id'])
        specs.append({"worker_id": f"{host}:gpu{gid}", "incarnation": 1, "host": host,
                      "card": w.get("card", ""), "slot": f"{host}:gpu{gid}",
                      "kernel_action": w.get("kernel_action", "keep")})
    alloc.open(workers=specs, n_parallel=n_parallel,
               staging_dir=getattr(coordinator, 'staging_dir', None),
               miner_output_dir=getattr(coordinator, 'miner_output_dir', None),
               sweep=True)
    try:
        worker_py = _os_flush.path.join(_os_flush.path.dirname(
            _os_flush.path.abspath(__file__)), "miner", "range_miner_worker.py")
        connect = s.get('connect_host', '127.0.0.1')
        for w, spec in zip(s['workers'], specs):
            argv = [_sys_u34.executable, worker_py, "--host", connect,
                    "--port", str(alloc.listener.getsockname()[1]),
                    "--gpu-id", str(int(w['gpu_id'])),
                    "--allocation-id", alloc.allocation_id, "--incarnation", "1",
                    "--kernel-action", spec["kernel_action"],
                    "--idle-limit", str(float(s['idle_limit_s']))] + list(w.get("extra_args", []))
            env = dict(_os_flush.environ, **{str(k): str(v) for k, v in (w.get("env") or {}).items()})
            row = alloc.start_local_worker(
                spec["worker_id"], argv, slot=spec["slot"], env=env,
                log_path=_os_flush.path.join(rec_dir, f"worker_gpu{int(w['gpu_id'])}.log"))
            if getattr(row, "state", None) == "start_failed":
                # [s407a F2b] v6 4.4: a worker whose start failed fails the open
                # (OPEN_FAILED, the spawn error named); the workers started
                # before it are reaped by the close below; no trial is admitted.
                raise U34AllocationRefused(
                    f"worker {spec['worker_id']} start failed (start "
                    f"{row.start_id}, {row.resolution}): {row.error}")
    except BaseException as exc:
        # v6 4.4 row 4: the same close routine on what started, then re-raise.
        alloc.begin_close(f"OPEN_FAILED: start: {type(exc).__name__}: {exc}")
        alloc.close("open_failed")
        raise
    return alloc


def _u34_close_allocation(alloc):
    """STEP1's `finally` (v6 2.1). The close outcome is kept on the object."""
    if alloc is None:
        return None
    return alloc.close("step1_close")


def _u34_decide_provenance(miner_result: dict) -> Tuple[dict, str]:
    """v6 Q13 [v4 Q5c, v5 B1, v6 Q1]: read the per-run provenance file ONCE and
    decide only on those bytes: (1) sha256 equals the trial result's; (2) they
    parse; (3) the record's run_id is the trial's; (4) the parsed record equals
    the JSON-normal form of the in-memory dict, under the writer's strict encoding
    (`sort_keys=True, allow_nan=False`); (5) is left to the existing wall, which
    reads `validated` from the PARSED record. Every refusal names the file path,
    the run id and the failing operation. Returns (parsed record, sha256)."""
    run_id = miner_result.get("run_id")
    ap = miner_result.get("allocation") or {}
    path = ap.get("provenance_path")

    def _refuse(op, detail):
        raise U34AllocationRefused(
            f"per-run provenance refused: file {path!r}, run {run_id!r}, "
            f"operation {op}: {detail}")
    # v6 A22: the causes stay apart at the Step 1 ingress boundary. The trial's
    # own ending is named first, never replaced by a provenance message.
    if not miner_result.get("committed"):
        raise U34AllocationRefused(
            f"trial {run_id!r} not committed: state {miner_result.get('state')!r}; "
            f"the trial's own terminal record is the cause")
    if ap.get("cause"):
        c = ap["cause"]
        raise U34AllocationRefused(
            f"trial {run_id!r} committed, then {c.get('kind')}: {c.get('detail')} "
            f"(event {c.get('event_id')}); the ledger commit is kept")
    if not path:
        _refuse("read", "no per-run provenance path on the trial result")
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        _refuse("read", f"{type(exc).__name__}: {exc}")
    sha = _hashlib_flush.sha256(data).hexdigest()
    if sha != ap.get("provenance_sha256"):
        _refuse("sha256", f"bytes hash {sha}, trial result names "
                          f"{ap.get('provenance_sha256')}")
    try:
        parsed = json.loads(data)
    except ValueError as exc:
        _refuse("parse", f"{type(exc).__name__}: {exc}")
    if not isinstance(parsed, dict) or parsed.get("run_id") != run_id:
        _refuse("run_id", f"record names {parsed.get('run_id') if isinstance(parsed, dict) else parsed!r}")
    try:
        normal = json.loads(json.dumps(miner_result.get("threshold_provenance"),
                                       sort_keys=True, allow_nan=False))
    except (ValueError, TypeError) as exc:
        _refuse("normalize", f"{type(exc).__name__}: {exc}")
    if parsed != normal:
        _refuse("compare", "parsed record differs from the trial result's record")
    if parsed.get("validated") is not True:
        _refuse("validated", f"validated is {parsed.get('validated')!r}, not True")
    return parsed, sha


def _u34_record_ingest(alloc, run_id: str, accumulator, failures_before: int,
                       decided_sha: str, error: str = None):
    """v6 Q9 item 2 [v4 Q5a, v5 N4, v6 Q5]: `ok` from the checkpoint state, not
    from the flush returning: pending 0 AND no new flush failure AND each
    installed member read and hashed from disk."""
    if accumulator is None:
        return alloc.record_ingest(run_id, error is None, pending=0,
                                   checkpoint_note="no_accumulator",
                                   decided_provenance_sha256=decided_sha, error=error)
    pending = _flush_pending_count(accumulator)
    rose = _flush_failure_count != failures_before
    ok = error is None and pending == 0 and not rose
    why = error or (f"flush failures rose by {_flush_failure_count - failures_before}"
                    if rose else (f"{pending} record(s) pending" if pending else None))
    seq = int(_flush_sequence or 0) or None
    members, note = {}, None
    ctx = _active_flush_run_context()
    if seq is None:
        note = "no_checkpoint_yet"
    elif ctx is None:
        ok, why = False, why or "no run context to name the installed members"
    else:
        for p in ctx.member_paths():
            try:
                members[p] = _sha256_file_flush(p)
            except OSError as exc:
                ok, why = False, why or f"member {p} not hashed: {exc}"
    return alloc.record_ingest(
        run_id, ok, checkpoint_sequence=seq,
        checkpoint_digest=(_flush_state_digest if seq is not None else None),
        pending=pending, member_sha256=members, checkpoint_note=note,
        decided_provenance_sha256=decided_sha, error=why)


def _sha256_file_flush(path: str) -> str:
    h = _hashlib_flush.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_test_result_from_miner(miner_result: dict, accumulator, config,
                                   prng_base: str, trial_number: int,
                                   optuna_trial=None, phase5_sink=None,
                                   keep_screen_records: bool = False):
    """
    TestResult for the RANGE-MINER path — candidate ingress is D6's, not D3.25's.

    D3.25 corrects the PWC/ZMQ candidate ingress and gives those two backends a
    versioned four-map contract. The miner is NOT one of those producers: it
    already builds canonical 24-field records inside the Phase-5 assembly
    engine, and D6 appends its `canonical_records_constant` /
    `canonical_records_variable` straight off the stored `MinerTrialAssembly`
    WITHOUT rerunning normalization (D3.25 REV3 §4).

    So this call site is detached from `_build_test_result_from_pw` rather than
    fed a v2-shaped result: routing miner output through the PWC/ZMQ contract is
    exactly what §4 forbids, and pushing a `serve_trial` dict through the new
    ingress wall would fail closed for the wrong reason.

    [S172 Phase-5 D6] THE GAP IS NOW CLOSED. Pre-D6 this function read
    `serve_trial`'s dict with `.get(..., set()/{})` — and `serve_trial` returns
    run/stripe/manifest state and none of the population keys, so every count
    was zero and nothing was accumulated. D6 stops reading the serve dict for
    populations entirely and reads the STORED `MinerTrialAssembly` instead,
    fetched from the Phase-5 sink by `run_id`:

        * candidates come from `canonical_records_constant` / `_variable`
          straight off the assembly, with NO re-normalization and without
          touching the PWC/ZMQ D3.25 ingress (that routing is what REV3 §4
          forbids — the miner is not a `step1_trial_populations_v2` producer);
        * the two directional counters advance by the assembly's REAL
          `directional_counts`, not by `+0`;
        * an absent assembly RAISES (`MinerIngressError`) rather than
          reproducing the old, indistinguishable-from-empty zero;
        * the threshold-gated flush stays exactly where it was, called once per
          trial after the append — so flush cadence does not shift, which is the
          invariant this docstring carried through D3.25.

    The returned `TestResult` shape is unchanged: the same four fields Step 1
    already consumes, computed the same way `_build_test_result_from_pw`
    computes them (constant maps for the two directional counts, constant +
    variable for bidirectional). Only the values become real.

    Certification status (REV3 §4):
        PWC/ZMQ both-mode canonical candidate output   certified at D3.25
        miner  both-mode run-level candidate output    certified at D6
    """
    from window_optimizer import TestResult

    if require_assembly is None or ingest_assembly is None:
        raise ImportError(
            "miner.step1_ingress not found — the RANGE-MINER path cannot "
            "ingest candidates. D6 refuses to fall back to the pre-D6 "
            "no-candidate/+0 behaviour, which is indistinguishable from a real "
            "empty trial."
        )

    # [S172 D6 correction, Beta commit ruling] THRESHOLD-PROVENANCE WALL.
    # Checked BEFORE candidate ingress and BEFORE any accumulator mutation, so a
    # trial whose kernel filter is unproven cannot contribute a single candidate,
    # let alone reach finalize_run. The parent's fail-closed gate normally aborts
    # such a trial inside serve_trial, so reaching here unvalidated means the
    # gate was bypassed entirely — which is exactly the case that must not
    # silently proceed. An ABSENT flag is NOT a neutral "unknown": it means the
    # physical evidence was never checked, so it is refused like a False.
    _prov = miner_result.get("threshold_provenance") if isinstance(
        miner_result, dict) else None
    if not (isinstance(_prov, dict) and _prov.get("validated") is True):
        raise MinerIngressError(
            "RANGE-MINER trial reached candidate ingress without a VALIDATED "
            "threshold provenance record "
            f"(threshold_provenance={_prov!r}). D6 refuses to ingest candidates, "
            "mutate the accumulator or certify a generation for a trial whose "
            "effective sieve threshold was never proven to match the requested "
            "one — that is the whole claim D6 makes."
        )

    # Fail closed NEXT: nothing touches the accumulator until this trial is
    # proven to have a committed assembly (mirrors the PWC/ZMQ adapter's
    # ingress-wall-before-append ordering, without sharing its wall).
    _assembly = require_assembly(phase5_sink, miner_result,
                                 trial_number=trial_number)

    _counts = ingest_assembly(_assembly, accumulator)

    if accumulator is not None:
        # [S152] Same call, same place, same cadence as every other backend.
        # [B107 BREAK-2 2026-12-07] FORCED like the other end-of-objective
        # builders: the miner path is the same end-of-objective accumulator
        # mutation, and a COMPLETE miner trial must have its pending records on
        # disk before the objective returns.
        _flush_npz_incremental(accumulator, label=f"chunk/trial-{trial_number}",
                               force=True)

    _tr = TestResult(
        config             = config,
        forward_count      = _counts.forward_constant,
        reverse_count      = _counts.reverse_constant,
        bidirectional_count= _counts.bidirectional_total,
        iteration          = trial_number,
    )
    if keep_screen_records:
        # [STEP1 CHEAP SCREEN] the trial's own records, as the assembly holds them (the same
        # lists ingest_assembly appended, miner/step1_ingress.py:219-220); read-only use.
        _tr.screen_records = (list(_assembly.canonical_records_constant)
                              + list(_assembly.canonical_records_variable))
    return _tr


# ============================================================================
# [STEP1-SEARCH stage 1] S7 credit evidence, S8 chunk/link, S9 study ownership
# Brief: docs/CLAUDE_CODE_INSTRUCTIONS_STEP1_SEARCH_RECORD_STAGE1_20261114.md
# The finalizer and the coverage ledger are NOT edited: every gate here sits in the
# caller, before `finalize_run` and before `record_certified_coverage`.
# ============================================================================
class Step1NoCreditError(RuntimeError):
    """S7: the chunk earned no credit. Nothing was published as certified and no
    coverage row was written. The attempt is in the non-certifying record."""


class Step1ChunkBudgetError(RuntimeError):
    """S8: the chunk's study has already met its budget; it would run zero trials."""


class Step1SearchPreflightError(RuntimeError):
    """S4/S9 in the child: the presented run does not match the open search."""


def _step1_required_phases(prng_base: str, test_both_modes: bool):
    """The sieve phases a trial must finish over the whole interval: 1/2 (constant
    forward/reverse) always, 3/4 (variable) when both modes run. Mirrors the executed-mode
    derivation of `_skip_modes_d3_5` and miner `workflow_stages_for`."""
    if test_both_modes and not prng_base.endswith('_hybrid'):
        return (1, 2, 3, 4)
    return (1, 2)


def _step1_unaccounted_route_evidence(route, why):
    """[Beta X-STEP1-SEARCH-CODE R1 Q1, LIVE] A route that cannot establish, at the trial,
    that it completed the whole interval is REFUSED CERTIFICATION in stage 1: it carries
    no swept interval at all, so S7 grants no credit. Manufacturing the interval from the
    arguments handed to the route was the defect."""
    return {"route": route, "source": f"no completion evidence: {why}",
            "swept_intervals": {}, "certification_refused": True}


# [PWC-STAGE3] PWC Step-1 evidence and walls. Rulings: docs/PWC_BACKUP_OWNER_RULINGS_20261119.md
# (2: PWC earns credit; 3: no seed-start refusal; default rule: PWC does what RANGE-MINER
# does). Used only by the `if _use_pw:` branch of run_bidirectional_test.
class PwcTrialIncompleteError(RuntimeError):
    """[PWC-STAGE3, Beta X-PWC-STAGE2B R1 Q5] A PWC trial whose chunk coverage is not
    complete is refused BEFORE its populations reach the accumulator or Optuna sees a
    score, as RANGE-MINER refuses a trial with no committed assembly
    (miner/step1_ingress.py `require_assembly`, MinerIngressError)."""


class PwcThresholdProvenanceError(RuntimeError):
    """[PWC-STAGE3] A PWC pass whose threshold record does not prove the requested
    threshold was used, refused before ingress, as RANGE-MINER refuses a trial without
    a validated threshold provenance record (`_build_test_result_from_miner`)."""


_PWC_TRIAL_COMPLETION_SCHEMA = "pwc_trial_completion_v1"   # persistent_worker_coordinator.py:667


def _pwc_required_passes(prng_base, test_both_modes):
    return tuple(str(p) for p in _step1_required_phases(prng_base, test_both_modes))


def _pwc_require_complete_trial(pw_result, prng_base, test_both_modes, trial_number):
    """Fail closed unless every pass the trial requires ran, on TCP, and is complete."""
    comp = pw_result.get("pwc_completion") if isinstance(pw_result, dict) else None
    if not isinstance(comp, dict) or comp.get("schema") != _PWC_TRIAL_COMPLETION_SCHEMA:
        raise PwcTrialIncompleteError(
            f"PWC trial {trial_number}: no {_PWC_TRIAL_COMPLETION_SCHEMA} record "
            f"(got {type(comp).__name__}); a result without completion accounting is "
            f"not a complete trial")
    if pw_result.get("pwc_trial_complete") is not True or comp.get("trial_complete") is not True:
        raise PwcTrialIncompleteError(
            f"PWC trial {trial_number}: chunk coverage incomplete (passes "
            f"{comp.get('incomplete_passes')}); refused before the accumulator and "
            f"before Optuna scores it")
    passes = comp.get("passes") or {}
    for ph in _pwc_required_passes(prng_base, test_both_modes):
        p = passes.get(ph) or {}
        acc = p.get("accounting") or {}
        if p.get("status") != "complete":
            raise PwcTrialIncompleteError(
                f"PWC trial {trial_number}: required pass {ph} is {p.get('status')!r}")
        if acc.get("transport") != "tcp":
            raise PwcTrialIncompleteError(
                f"PWC trial {trial_number}: pass {ph} ran on {acc.get('transport')!r}, "
                f"not TCP; only the TCP route reports what it swept and used")
    return comp


def _pwc_require_threshold_provenance(comp, prng_base, test_both_modes, trial_number):
    for ph in _pwc_required_passes(prng_base, test_both_modes):
        rec = ((comp.get("passes") or {}).get(ph) or {}).get("accounting", {}).get("threshold")
        if not (isinstance(rec, dict) and rec.get("agree") is True and rec.get("verified") is True):
            raise PwcThresholdProvenanceError(
                f"PWC trial {trial_number}: pass {ph} has no verified threshold record "
                f"({rec!r}); refused before ingress")


def _step1_pwc_sweep_evidence(pw_result, prng_base, test_both_modes):
    """[PWC-STAGE3 ruling 2] The interval each required PWC pass ACTUALLY swept, from
    PWC's own completion record (`swept_intervals` holds complete passes only). Returns
    None (no credit) unless the trial is complete, every required pass ran on TCP and
    has a verified threshold record. `credit_decision` is not edited."""
    try:
        comp = _pwc_require_complete_trial(pw_result, prng_base, test_both_modes, -1)
        _pwc_require_threshold_provenance(comp, prng_base, test_both_modes, -1)
    except (PwcTrialIncompleteError, PwcThresholdProvenanceError):
        return None
    swept = comp.get("swept_intervals") or {}
    out = {}
    for ph in _pwc_required_passes(prng_base, test_both_modes):
        iv = swept.get(ph)
        if not (isinstance(iv, (list, tuple)) and len(iv) == 2):
            return None
        out[ph] = [int(iv[0]), int(iv[1])]
    return {"route": "pwc", "source": "pwc_completion.swept_intervals",
            "swept_intervals": out}


def _step1_legacy_jobs_complete(result):
    """(ok, why) for one legacy `execute_distributed_analysis` result: ok only if the
    coordinator's metadata shows at least one planned job, every planned job successful and
    no permanently failed job (coordinator.py:2193-2222)."""
    if not isinstance(result, dict):
        return False, f"no result dict ({type(result).__name__})"
    md = result.get("metadata")
    if not isinstance(md, dict):
        return False, "result carries no metadata"
    total, ok_n, failed = md.get("total_jobs"), md.get("successful_jobs"), md.get("failed_jobs")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (total, ok_n, failed)):
        return False, f"job accounting incomplete: total={total!r} ok={ok_n!r} failed={failed!r}"
    if total < 1:
        return False, f"no job was planned (total_jobs={total})"
    if failed != 0 or ok_n != total or result.get("failed_jobs"):
        return False, (f"jobs not all successful: total={total} successful={ok_n} "
                       f"failed={failed} failed_list={len(result.get('failed_jobs') or [])}")
    return True, "all planned jobs successful"


def _step1_ledger_rows_via_copy(path, run_id):
    """This run's stripe rows from a ledger whose `-wal` is non-empty, WITHOUT opening
    SQLite on the original (binding addendum §A item 4). Copies `<db>` and `<db>-wal`
    with plain file reads into a fresh private temporary directory, requires both
    sources unchanged (inode, size, mtime_ns) across the copy, and queries the copy.
    Returns the rows, or None (UNAVAILABLE -> no credit) if the source moved during the
    copy or the copy cannot be read. Removing the scratch directory is best effort
    (`rmtree(ignore_errors=True)` in a `finally`; a killed process leaves it behind).

    A copy taken while the source is stable is a consistent image of every committed
    transaction. SQLite's WAL recovery on the copy excludes the rest by two separate
    mechanisms: frames after the last commit frame are ignored for want of a committed
    transaction boundary (they can carry valid salts and checksums), and frames left
    over from an older WAL generation fail salt/checksum validation."""
    import shutil as _sh
    import sqlite3 as _sq
    import tempfile as _tf
    srcs = (path, path + "-wal")

    def _stamp():
        out = []
        for p in srcs:
            st = os.stat(p)
            out.append((st.st_ino, st.st_size, st.st_mtime_ns))
        return out

    scratch = _tf.mkdtemp(prefix="step1_credit_evidence_")
    try:
        before = _stamp()
        for p in srcs:
            _sh.copyfile(p, os.path.join(scratch, os.path.basename(p)))
        after = _stamp()
        if before != after:
            print(f"   [STEP1-SEARCH S7] miner sweep evidence UNAVAILABLE: {path} or its "
                  f"-wal changed during the evidence copy ({before} -> {after}) — no "
                  f"credit")
            return None
        copy = os.path.join(scratch, os.path.basename(path))
        con = _sq.connect(f"file:{copy}?mode=ro", uri=True)
        try:
            rows = con.execute(
                "SELECT phase, seed_start, seed_count, state FROM stripes WHERE run_id=? "
                "ORDER BY phase, seed_start", (run_id,)).fetchall()
        finally:
            con.close()
        print(f"   [STEP1-SEARCH S7] miner sweep evidence read from a stable copy of "
              f"{path} and its non-empty -wal ({before[1][1]} bytes); the original was "
              f"not opened")
        return rows
    finally:
        _sh.rmtree(scratch, ignore_errors=True)


def _step1_miner_sweep_evidence(miner_result, coordinator):
    """The interval each miner phase ACTUALLY swept, read from the trial's own ledger
    stripe rows (no edit under miner/). A phase counts only if every one of its stripes
    is `done` and the stripes tile one contiguous interval. Returns None when no such
    evidence can be read — which then earns no credit (S7 fails closed)."""
    import sqlite3 as _sq
    try:
        from miner.range_miner_coordinator import resolve_coordinator_staging_dir
        run_id = (miner_result or {}).get("run_id")
        if not run_id or not (miner_result or {}).get("committed"):
            return None
        base = resolve_coordinator_staging_dir(
            getattr(coordinator, 'staging_dir', None),
            getattr(coordinator, 'miner_output_dir', None), warn=False)
        path = os.path.join(base, "miner_ledger.db")
        if not os.path.exists(path):
            return None
        # [Binding addendum §A, docs/CLAUDE_CODE_INSTRUCTIONS_BINDING_ADDENDUM_BETA_R1_
        # 20261113.md] A plain `mode=ro` open of this WAL-mode ledger creates `-shm`
        # (and `-wal`) beside it, or rewrites an existing `-shm`. So:
        #   * `-journal` non-empty -> a rollback transaction is in flight: UNAVAILABLE.
        #   * `-wal` absent or empty -> `immutable=1` on the ledger itself, which is
        #     truthful (no uncheckpointed pages) and creates nothing (§A item 3).
        #   * `-wal` non-empty -> an immutable read would be stale, and any other open
        #     of the original writes sidecars. Open NOTHING on the original: copy the
        #     database and its `-wal` byte-for-byte into a private scratch directory,
        #     require the source unchanged across the copy, and read the COPY (§A item
        #     4). The `-shm` is not copied, so SQLite rebuilds the WAL index from the
        #     WAL's own checksummed frames — the committed state, not a hint.
        # [STEP1-CREDIT-WAL, docs/CLAUDE_CODE_INSTRUCTIONS_STEP1_CREDIT_WAL_20261115.md]
        # A non-empty `-wal` is normal after a run: it outlives the coordinator whenever
        # a read-only observer (the gate12 sampler) is connected at the coordinator's
        # last close, and a read-only last closer can neither checkpoint nor delete it.
        _jp = path + "-journal"
        if os.path.exists(_jp) and os.path.getsize(_jp) > 0:
            print(f"   [STEP1-SEARCH S7] miner sweep evidence UNAVAILABLE: {_jp} is "
                  f"non-empty ({os.path.getsize(_jp)} bytes); a rollback transaction "
                  f"is in flight — no credit")
            return None
        _wp = path + "-wal"
        if not (os.path.exists(_wp) and os.path.getsize(_wp) > 0):
            con = _sq.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
            try:
                rows = con.execute(
                    "SELECT phase, seed_start, seed_count, state FROM stripes WHERE "
                    "run_id=? ORDER BY phase, seed_start", (run_id,)).fetchall()
            finally:
                con.close()
        else:
            rows = _step1_ledger_rows_via_copy(path, run_id)
            if rows is None:
                return None
    except Exception as _e:                      # evidence unreadable -> no evidence
        print(f"   [STEP1-SEARCH S7] miner sweep evidence unreadable: {_e}")
        return None
    by_phase = {}
    for ph, s, n, st in rows:
        by_phase.setdefault(int(ph), []).append((int(s), int(n), st))
    swept = {}
    for ph, items in by_phase.items():
        if any(st != "done" for _, _, st in items):
            continue
        cur, ok = items[0][0], True
        for s, n, _ in items:
            if s != cur:
                ok = False
                break
            cur = s + n
        if ok:
            swept[str(ph)] = [items[0][0], cur]
    return {"route": "range_miner", "run_id": run_id,
            "source": "miner ledger stripe rows (state done, contiguous) for this run_id",
            "swept_intervals": swept}


def _step1_storage_url(study_name: str) -> str:
    """The same storage the study body opens (window_optimizer_bayesian, path fix)."""
    import window_optimizer_bayesian as _wob
    return f"sqlite:///{_wob._OPTUNA_STORAGE_BASE}/optuna_studies/{study_name}.db"


def _step1_study_complete_count(study_name: str):
    """COMPLETE trials of a named study, or None if the study does not exist. Mirrors the
    resume branch's relative existence check (window_optimizer_bayesian.py)."""
    if not study_name or not os.path.exists(f"optuna_studies/{study_name}.db"):
        return None
    import optuna as _op
    st = _op.load_study(study_name=study_name, storage=_step1_storage_url(study_name))
    return sum(1 for t in st.trials if t.state.name == "COMPLETE")


def _step1_budget_preflight(*, resume_study, study_name, max_iterations):
    """S8. [s120a option i, owner ruling 2026-12-07] `max_iterations` is the number of
    NEW trials this run adds to the study: a resumed study with k COMPLETE trials runs
    max_iterations more (total k + max_iterations), so a met budget no longer refuses.
    The M1 protection (a chunk that ran ZERO objective calls still published and
    certified the interval — docs/CLAUDE_CODE_REPORT_STEP1_SEARCH_RECORD_STAGE1.md) is
    kept for the one case that can still run no trial: N <= 0, refused BEFORE dispatch,
    fresh or resumed. A named resume still loads its study here, so an unreadable or
    locked store refuses before dispatch instead of surfacing at trial time."""
    # [RISK-6 2026-12-07, attack s126c RISK 6] a non-integer trial count is
    # REFUSED, never truncated: `int(1.9)` would read as "adds 1" while Optuna's
    # n_trials=1.9 runs 2 (the same truncation S145 R1 C.2 closed elsewhere).
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise Step1ChunkBudgetError(
            f"S8: --trials is {max_iterations!r}, not an integer trial count; "
            f"truncating it would silently change how many trials this run adds. "
            f"Refused before dispatch.")
    n = max_iterations
    if n <= 0:
        raise Step1ChunkBudgetError(
            f"S8: this run would add {n} trial(s) to the study (--trials {max_iterations!r}). "
            f"A run that runs no trial sweeps nothing and must not publish or certify (M1); "
            f"refused before dispatch.")
    if resume_study and study_name:
        done = _step1_study_complete_count(study_name)
        if done is not None:
            print(f"   [STEP1-SEARCH] study {study_name!r} holds {done} COMPLETE trial(s); "
                  f"this run adds {n} (total {done + n}).")


def _step1_search_preflight(*, step1_search_id, prng_base, test_both_modes, seed_start,
                            seed_count, max_iterations, resume_study, study_name,
                            n_parallel):
    """S4/S6/S9 in the child, BEFORE any study or dispatch. Returns the search context,
    or None for a run outside any search (no step1_search_id)."""
    if not step1_search_id:
        return None
    from database_system import DistributedPRNGDatabase as _DB
    from utils.seed_coverage_ledger import canonical_coverage_identity as _cci
    from miner.dataset_authority import get_frozen_dataset as _gfd
    led = _DB().step1_search_ledger()
    rec = led.get_search(step1_search_id)
    if rec is None:
        raise Step1SearchPreflightError(f"step1_search_id {step1_search_id!r} names no search")
    # [Beta R1 Q5] a stranded link (published, pending recorded, link write failed) is
    # repaired before anything else; the cursor below then no longer names that chunk, so
    # it is never re-run.
    _repaired = led.repair_pending_links(step1_search_id)
    if _repaired:
        print(f"   [STEP1-SEARCH] repaired {len(_repaired)} stranded link(s): "
              f"{[r['coverage_id'][:16] for r in _repaired]}")
    state = led.search_state(step1_search_id)
    if state != "open":
        raise Step1SearchPreflightError(f"search {step1_search_id} is {state}, not open")
    base, modes = _cci(prng_base, test_both_modes=test_both_modes)
    probs = []
    if base != rec.prng_base:
        probs.append(f"prng_base presented={base} recorded={rec.prng_base}")
    if sorted(modes) != sorted(rec.required_modes):
        probs.append(f"modes presented={sorted(modes)} recorded={list(rec.required_modes)}")
    fz = _gfd()
    if fz is None:
        probs.append("dataset: this process froze no dataset; the search was opened on "
                     f"{rec.dataset_version_id}")
    elif (fz.sha256 != rec.dataset_sha256 or (fz.version_id or "") != rec.dataset_version_id):
        probs.append(f"dataset presented={fz.version_id} ({fz.sha256}) recorded="
                     f"{rec.dataset_version_id} ({rec.dataset_sha256})")
    cur = led.cursor(rec)
    if cur.is_complete:
        probs.append("the search has no gap; nothing to run")
    else:
        if int(seed_start) != cur.next_seed_start:
            probs.append(f"seed_start presented={int(seed_start)} search first gap="
                         f"{cur.next_seed_start}")
        want = min(rec.chunk_seeds, rec.range_end_exclusive - int(seed_start))
        if int(seed_count) != want:
            probs.append(f"seed_count presented={int(seed_count)} recorded chunk={want}")
    if int(max_iterations) != rec.trials_per_chunk:
        probs.append(f"trials presented={int(max_iterations)} recorded="
                     f"{rec.trials_per_chunk}")
    if int(n_parallel) != 1:
        probs.append(f"n_parallel presented={n_parallel}; a search chunk is certified for "
                     f"n_parallel == 1 only (per-trial evidence, D6.2)")
    bound = led.study_bound_to(step1_search_id)
    if resume_study and study_name:
        try:
            led.assert_study_usable(step1_search_id, study_name)
        except Exception as e:
            probs.append(str(e))
    elif bound is not None:
        probs.append(f"search {step1_search_id} owns study {bound!r}; this run would create "
                     f"a fresh study (resume_study={resume_study}, study_name={study_name!r})")
    if probs:
        raise Step1SearchPreflightError(
            f"refusing step1_search_id={step1_search_id} before dispatch: " + "; ".join(probs))
    return {"ledger": led, "record": rec,
            "interval": (int(seed_start), int(seed_start) + int(seed_count))}


def _attach_step1_screen_record(results, plan):
    """[STEP1 CHEAP SCREEN] `plan` None (the default objective) leaves `results` untouched."""
    if plan is not None and isinstance(results, dict):
        results['step1_screen'] = plan.run_record()
    return results


def _attach_window_anchor_domain_record(results, domain):
    """[WINDOW-ANCHOR BRIEF II] Put the resolved anchor domain's run record on the results
    dict. `domain` None (the bounded run) leaves `results` untouched."""
    if domain is not None and isinstance(results, dict):
        results['window_anchor_domain'] = domain.run_record()
    return results


SKIP_DELIVERY_SEARCH_KEY = "constant_skip_delivery"      # utils/step1_search_ledger.py
SKIP_DELIVERY_STUDY_ATTR = "constant_skip_delivery"      # Optuna study user attribute
SKIP_DELIVERY_CHECKPOINT_KEY = "constant_skip_delivery"  # D6.2 run-context component
SKIP_DELIVERY_ON = "trial_range"


def _skip_delivery_on(coordinator):
    """The run's switch through the ONE validator (miner.range_miner_coordinator.
    validate_skip_delivery): an absent attribute and `False` are off, `True` is on, any
    other value is refused before any study or dispatch."""
    from miner.range_miner_coordinator import validate_skip_delivery, MinerMetadataError
    try:
        return validate_skip_delivery(getattr(coordinator, 'deliver_skip_range', False),
                                      where="Step 1 child")
    except MinerMetadataError as exc:
        raise Step1SearchPreflightError(str(exc)) from exc


def _step1_skip_delivery_preflight(search_ctx, deliver_on, resume_study=False,
                                   study_name=''):
    """[SKIP-DELIVERY SWITCH] Switched-on trials never share a search, a study or (see
    `_prepare_checkpoint_run_context`) a checkpoint with baseline trials
    (docs/drafts/miner_skip_switch_v1/PLAN.md §4; Beta X-MINER-SKIP-SWITCH R1 Q2).
    Raises Step1SearchPreflightError BEFORE any study is created or loaded and before any
    checkpoint is recovered; refuses, never adopts."""
    recorded = None
    if search_ctx is not None:
        space = search_ctx["record"].search_space or {}
        recorded = space.get(SKIP_DELIVERY_SEARCH_KEY) if isinstance(space, dict) else None
    if deliver_on and search_ctx is None:
        raise Step1SearchPreflightError(
            "--deliver-skip-range needs a Step 1 search (--step1-search-id) opened with "
            "deliver_skip_range: true, so its trials get a study of their own")
    if deliver_on and recorded != SKIP_DELIVERY_ON:
        raise Step1SearchPreflightError(
            f"--deliver-skip-range: search {search_ctx['record'].search_id} was opened "
            f"without it (search_space.{SKIP_DELIVERY_SEARCH_KEY}={recorded!r}); open a "
            f"separate search with deliver_skip_range: true")
    if not deliver_on and recorded is not None:
        raise Step1SearchPreflightError(
            f"search {search_ctx['record'].search_id} was opened with "
            f"deliver_skip_range ({SKIP_DELIVERY_SEARCH_KEY}={recorded!r}); a baseline "
            f"run may not add trials to it")
    # the study: an existing study carries its arm as a user attribute, set on the
    # first trial of a switched study (_skip_delivery_study_check); a legacy or baseline
    # study has none
    if deliver_on and resume_study and not study_name:
        raise Step1SearchPreflightError(
            "--deliver-skip-range with --resume-study but no --study-name: automatic "
            "selection could pick a baseline study; name the switched study or start fresh")
    if resume_study and study_name and os.path.exists(f"optuna_studies/{study_name}.db"):
        import optuna as _op
        tag = (_op.load_study(study_name=study_name,
                              storage=_step1_storage_url(study_name)).user_attrs or {}
               ).get(SKIP_DELIVERY_STUDY_ATTR)
        if deliver_on and tag != SKIP_DELIVERY_ON:
            raise Step1SearchPreflightError(
                f"--deliver-skip-range: study {study_name!r} was not created by a "
                f"switched-on run ({SKIP_DELIVERY_STUDY_ATTR}={tag!r}); a switched search "
                f"never adopts a baseline or legacy study")
        if not deliver_on and tag is not None:
            raise Step1SearchPreflightError(
                f"study {study_name!r} belongs to a switched-on run "
                f"({SKIP_DELIVERY_STUDY_ATTR}={tag!r}); a baseline run may not resume it")


def _skip_delivery_study_check(study, deliver_on, trial_number):
    """[SKIP-DELIVERY SWITCH] The backstop at the first trial, before its sieve, for the
    study the optimizer actually opened (this also covers automatic resume selection).
    On: a fresh study is tagged; an untagged study with earlier trials is refused. Off:
    a tagged study is refused; nothing is written."""
    tag = (study.user_attrs or {}).get(SKIP_DELIVERY_STUDY_ATTR)
    if deliver_on:
        if tag == SKIP_DELIVERY_ON:
            return
        earlier = [t for t in study.trials if t.number < int(trial_number)]
        if tag is None and not earlier:
            study.set_user_attr(SKIP_DELIVERY_STUDY_ATTR, SKIP_DELIVERY_ON)
            return
        raise Step1SearchPreflightError(
            f"--deliver-skip-range: study {study.study_name!r} holds {len(earlier)} trial(s) "
            f"of another arm ({SKIP_DELIVERY_STUDY_ATTR}={tag!r}); refused before the sieve")
    if tag is not None:
        raise Step1SearchPreflightError(
            f"study {study.study_name!r} belongs to a switched-on run "
            f"({SKIP_DELIVERY_STUDY_ATTR}={tag!r}); a baseline run may not add trials to it")


SESSION_OPTIONS_STUDY_ATTR = "step1_session_index_range"


def _session_options_conflict(study, offered, trial_number=None):
    """[s956a] _session_options_study_check's rule, answering only (writes nothing): why the study may not
    continue under `offered`, else None. trial_number None: every trial is earlier (study selection)."""
    offered = list(offered) if offered else None
    tag = (study.user_attrs or {}).get(SESSION_OPTIONS_STUDY_ATTR)
    earlier = [t for t in study.trials if trial_number is None or t.number < int(trial_number)]
    if tag == offered or (tag is None and not earlier):
        return None
    return (f"study {study.study_name!r} was searched with session_idx {tag or 'all'} offered "
            f"({len(earlier)} earlier trial(s)), and this run's dataset offers {offered or 'all'}; a "
            f"study is continued only under the session sets it was opened with")


def _session_options_study_check(study, offered, trial_number):
    """[s935a B2] session_idx indexes SearchBounds.session_options; the dataset decides which of
    them are offered (`offered`: [first, last], None when all are). A study opened under one offer
    is not continued under another: at the first trial, before its sieve, a fresh study is tagged
    with a narrowed offer, and a study whose tag differs is refused. A study with all sets offered
    carries no tag, so every study made before this resumes on a dataset that holds every set."""
    why = _session_options_conflict(study, offered, trial_number)
    if why:
        raise Step1SearchPreflightError(why + ". Refused before the sieve")
    if (study.user_attrs or {}).get(SESSION_OPTIONS_STUDY_ATTR) != offered:
        study.set_user_attr(SESSION_OPTIONS_STUDY_ATTR, offered)


SKIP_DELIVERY_ROOT_MARKER = os.path.join(".s172_accumulator", "skip_delivery_arm")


def _step1_skip_delivery_root_arm(deliver_on, output_root=None, create=False):
    """[SKIP-DELIVERY SWITCH] ONE OUTPUT ROOT PER ARM (Beta X-MINER-SKIP-SWITCH R1 finding 2,
    R3 Q2). The finalizer merges whatever generation is current in the output root, and a
    generation becomes current BEFORE its coverage and link rows exist
    (docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md §2.3), so no rule that reads the
    link can know a generation's arm in time. The arm is therefore a property of the ROOT:
    a switched run marks `<root>/.s172_accumulator/skip_delivery_arm` (ignored by git,
    never read by the finalizer) before its first trial, and every generation ever
    published there is switched. Reads no SQLite at all, so no WAL can make it stale.

      on : marker present   -> must say trial_range
           marker absent    -> a current generation means a baseline root: refused;
                               an empty root is marked (only when `create`); at the
                               pre-publication recheck (`create=False`) it is refused
      off: marker present   -> refused (a switched root)
           marker absent    -> nothing read but the marker's existence, nothing written:
                               exactly as before
    Called at preflight (create=True) and again immediately before finalize_run, against
    the root whose current generation the finalizer is about to merge.

    SCOPE OF THE ISOLATION CLAIM (Beta X-MINER-SKIP-SWITCH-2 R1 Q2; owner path: state the
    limit, no lock): it holds for SEPARATE output roots per arm with ONE publisher at a
    time, as Stage 4 ran (docs/drafts/pwc_backup_stage4_v1/SESSION_RUNBOOK.md). Two Step 1
    publishers overlapping in one initially unmarked root are NOT isolated: the finalizer
    selects its merge parent from `current` independently of this check. Any backup or
    restore of the root must carry the marker; a root restored without it admits off."""
    root = output_root or os.getcwd()
    marker = os.path.join(root, SKIP_DELIVERY_ROOT_MARKER)
    current = os.path.join(root, ".s172_accumulator", "current")
    if not deliver_on:
        if os.path.lexists(marker):
            raise Step1SearchPreflightError(
                f"the output root {root} belongs to the switched-on arm ({marker}); a baseline "
                f"run may not publish into it. Use a separate output root per arm, one publisher "
                f"at a time (the switch's isolation holds only so)")
        return
    if os.path.lexists(marker):
        with open(marker, encoding="utf-8") as fh:
            arm = fh.read().strip()
        if arm != SKIP_DELIVERY_ON:
            raise Step1SearchPreflightError(f"{marker} says {arm!r}, not {SKIP_DELIVERY_ON!r}")
        return
    if os.path.lexists(current):
        raise Step1SearchPreflightError(
            f"--deliver-skip-range: the output root {root} already holds a generation "
            f"published without the switch; the finalizer would merge it. Use a separate, "
            f"empty output root for the switched arm, one publisher at a time")
    if not create:
        raise Step1SearchPreflightError(
            f"--deliver-skip-range: {marker} is missing at publication; the root was not "
            f"marked for the switched arm")
    print(f"[SKIP-DELIVERY] marking {root} as the switched-on arm's output root. Isolation "
          f"holds only with a separate output root per arm and ONE publisher at a time: no "
          f"baseline Step 1 may publish into this root while this run is live. Any backup or "
          f"restore of this root must carry {SKIP_DELIVERY_ROOT_MARKER}.", flush=True)
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    tmp = f"{marker}.tmp-{os.getpid()}"
    with open(tmp, "x", encoding="utf-8") as fh:
        fh.write(SKIP_DELIVERY_ON + "\n")
    os.replace(tmp, marker)


def _step1_skip_delivery_exact_pin(deliver_on, pinned, trials, resume_study, skip_min, skip_max):
    """[SKIP-DELIVERY SWITCH] Beta X-MINER-SKIP-SWITCH-2 R2 Q4: a switched run that cannot
    sample (THE rule, utils.step1_search_ledger.skip_delivery_can_sample) consumes its pin
    EXACTLY: returns [skip_min, skip_max], checked by the one validator, for the study
    body (window_optimizer_bayesian.py) to draw as single-point distributions. Every
    other run, and every off run, returns None and the study body is unchanged."""
    if not deliver_on:
        return None
    from utils.step1_search_ledger import skip_delivery_can_sample
    if skip_delivery_can_sample(pinned, trials, resume_study):
        return None
    from miner.range_miner_coordinator import validate_skip_delivery, MinerMetadataError
    try:
        validate_skip_delivery(True, skip_min, skip_max, where="Step 1 child (exact pin)")
    except MinerMetadataError as exc:
        raise Step1SearchPreflightError(str(exc)) from exc
    return [int(skip_min), int(skip_max)]


def _step1_skip_delivery_bounds_check(deliver_on, pinned=False, trials=None,
                                     resume_study=False):
    """[SKIP-DELIVERY SWITCH] Before any study is opened or loaded: a switched run that can
    sample checks the full sampling domains under THE rule search open uses
    (utils.step1_search_ledger.skip_delivery_can_sample / validate_skip_sampling_domains;
    Beta X-MINER-SKIP-SWITCH-2 R1 Q4), so the two cannot disagree. Returns the CHECKED
    SearchBounds object, which the caller hands to the sampler; off returns None and the
    caller loads its bounds exactly as before."""
    if not deliver_on:
        return None
    from window_optimizer import SearchBounds as _SB
    from miner.range_miner_coordinator import MinerMetadataError
    from utils.step1_search_ledger import skip_delivery_can_sample, validate_skip_sampling_domains
    try:
        b = _SB.from_config()            # [B123 s359a] raises past 0..2^31-2 (s363a): same error class
    except _sb_out_of_range_error() as exc:
        raise Step1SearchPreflightError(str(exc)) from exc
    if skip_delivery_can_sample(pinned, trials, resume_study):
        try:
            validate_skip_sampling_domains(b.min_skip_min, b.max_skip_min, b.min_skip_max,
                                           b.max_skip_max, where="Step 1 child (sampling bounds)")
        except MinerMetadataError as exc:
            raise Step1SearchPreflightError(str(exc)) from exc
    return b


def _sb_out_of_range_error():
    from window_optimizer import SkipBoundsOutOfRangeError
    return SkipBoundsOutOfRangeError


def _step1_sampler_skip_bounds_int32_check(deliver_on):
    """[B123 s359a, owner 2026-12-12 16:24 item 3: "skip bounds from distributed_config.json
    above 2^31-1 are refused, as F5"] With the skip-delivery switch OFF (the default), the sampler
    takes its skip bounds from SearchBounds.from_config() with no other check; this loads them
    once, before any study is opened or loaded and before any coordinator exists, so that a bound
    outside 0..2^31-2 (s363a F3) (SearchBounds.check_skip_bounds, the one check) is refused here and not
    after the study opens. With the switch on, _step1_skip_delivery_bounds_check already loads and
    checks them (0..255 for a run that samples). Returns None; raises Step1SearchPreflightError."""
    if deliver_on:
        return None
    from window_optimizer import SearchBounds as _SB
    try:
        _SB.from_config()
    except _sb_out_of_range_error() as exc:
        raise Step1SearchPreflightError(str(exc)) from exc
    return None


class Step1ChunkState:
    """The per-process chunk state: which trials ran here, their evidence, the chunk-open."""

    def __init__(self, search_ctx, prng_base, test_both_modes, seed_start, seed_count,
                 max_iterations, checkpoint_run_id):
        self.search_ctx = search_ctx
        self.prng_base = prng_base
        self.required = _step1_required_phases(prng_base, test_both_modes)
        self.interval = (int(seed_start), int(seed_start) + int(seed_count))
        self.max_iterations = int(max_iterations)
        self.checkpoint_run_id = checkpoint_run_id
        self.seen = []                    # Optuna trial numbers this process ran
        self.evidence = {}                # trial number -> sweep evidence
        self.record_failures = {}         # [B123] row ordinal -> why its run record is not stored
        self.record_failure_trials = {}   # [B123 s379a] row ordinal -> its Optuna trial number
        self.b123_marked = False          # [B123 s313a] the study's STEP1_RUN_RECORDS_FROM_ATTR is set
        # [B123 s326a, L-H] this run's identity, sealed into each of its run records and bound to
        # each of its row numbers in the checkpoint folder (`checkpoint_dir`, set with the id)
        from window_optimizer_bayesian import b123_new_run_identity
        self.run_identity = b123_new_run_identity()
        self.checkpoint_dir = None
        self.study_name = None
        self.chunk = None

    def before_trial(self, optuna_trial):
        """Called before the trial's sieve. The first call writes the chunk-open event
        (S8) and enforces study ownership (S9) — both before any sieve of this chunk."""
        if optuna_trial is None:
            return
        n = int(optuna_trial.number)
        self.seen.append(n)
        if self.study_name is None:
            self.study_name = optuna_trial.study.study_name
            _skip_delivery_study_check(optuna_trial.study,
                                       getattr(self, "skip_delivery_on", False), n)
            _session_options_study_check(optuna_trial.study,                    # [s935a B2]
                                         getattr(self, "session_tag", None), n)
            # [WINDOW-ANCHOR BRIEF II] same arm separation for the anchor domain
            from utils.window_anchor_domain import anchor_domain_study_check
            anchor_domain_study_check(optuna_trial.study,
                                      getattr(self, "anchor_domain_tag", None), n)
            # [STEP1 CHEAP SCREEN] same arm separation for the objective
            from utils.step1_screen import screen_study_check
            screen_study_check(optuna_trial.study, getattr(self, "screen_tag", None), n)
            if self.search_ctx is not None:
                prior = sum(1 for t in optuna_trial.study.trials if t.number < n)
                self.chunk = self.search_ctx["ledger"].chunk_open(
                    search_id=self.search_ctx["record"].search_id,
                    seed_start=self.interval[0], seed_end_exclusive=self.interval[1],
                    study_name=self.study_name, study_trials_at_open=prior,
                    budget_target=self.max_iterations,
                    checkpoint_run_id=self.checkpoint_run_id or "")
        if not self.b123_marked:
            # [B123 s313a, L-B] before this run's first run record, after the study checks above
            # (a refused start marks nothing): the study says from which trial on its trials store
            # a run record, so that a record lost later is seen as lost. A mark that cannot be
            # stored raises: no sieve runs, and the next trial would try again.
            from window_optimizer_bayesian import b123_mark_study
            b123_mark_study(optuna_trial.study, n)
            self.b123_marked = True

    def after_trial(self, optuna_trial, result):
        if optuna_trial is None:
            return
        ev = getattr(result, "step1_sweep_evidence", None)
        if ev is not None:
            self.evidence[int(optuna_trial.number)] = ev

    def trial_states(self):
        if not self.seen or not self.study_name:
            return {}
        import optuna as _op
        st = _op.load_study(study_name=self.study_name,
                            storage=_step1_storage_url(self.study_name))
        mine = set(self.seen)
        return {t.number: t.state.name for t in st.trials if t.number in mine}

    def counts(self, states):
        c = {"complete": 0, "pruned": 0, "fail": 0, "other": 0}
        for s in states.values():
            c[{"COMPLETE": "complete", "PRUNED": "pruned", "FAIL": "fail"}.get(s, "other")] += 1
        return c

    def record_uncredited(self, code, detail):
        # [B123 d4, s550a; Beta R5 Q3] the ownership check at entry, before the ledger or the
        # database is even constructed: a run that lost its checkpoint folder's lock writes no
        # search-ledger row, whatever failure brought it here (e.g. an OSError in the trial-end
        # callback, after the last check). Lost: the process ends here (stop_unless_held). Outside
        # the `try` below, whose `except Exception` must not decide this. No folder: no check.
        if self.checkpoint_dir:
            _verify_checkpoint_folder_lock(self.checkpoint_dir,
                                           where="search ledger non-certifying record")
        try:
            if self.search_ctx is not None:
                led = self.search_ctx["ledger"]
                sid = self.search_ctx["record"].search_id
            else:
                from database_system import DistributedPRNGDatabase as _DB
                led, sid = _DB().step1_search_ledger(), None
            return led.record_uncredited(
                search_id=sid, chunk_id=(self.chunk or {}).get("chunk_id"),
                prng_base=self.prng_base, seed_start=self.interval[0],
                seed_end_exclusive=self.interval[1], reason_code=code, reason_detail=detail)
        except Exception as e:                   # the refusal must still surface
            print(f"   [STEP1-SEARCH] could not write the non-certifying record: {e}")
            return None


def run_bidirectional_test(coordinator,
                           config: WindowConfig,
                           dataset_path: str,
                           seed_start: int,
                           seed_count: int,
                           prng_base: str = 'java_lcg',
                           test_both_modes: bool = False,
                           forward_threshold: float = 0.01,
                           reverse_threshold: float = 0.01,
                           trial_number: int = 0,
                           accumulator: Dict[str, List] = None,
                           optuna_trial=None,
                           enable_pruning: bool = False) -> TestResult:  # S115 M2, [S145-R1]
    """
    Run forward + reverse sieve and ACCUMULATE survivors with metadata.

    v3.0: Survivors now carry per-seed forward_match_rate and reverse_match_rate
    from the GPU sieve kernel. These are genuine quality signals (0.0-1.0) that
    vary per seed, enabling downstream ML feature discrimination.

    NEW IN V2.0: Optionally tests BOTH constant and variable skip patterns.
    """

    # ========================================================================
    # [S172 Phase 4] RANGE-MINER PATH — activated by use_range_miner=True
    # Mutually exclusive with --use-persistent-workers and --use-zmq-sqlite
    # (enforced at argparse in window_optimizer.py). Placed at the top of the
    # cascade so miner selection wins unambiguously; PWC/ZMQ paths follow.
    # run_trial_miner drives the real coordinator server (serve_trial); it derives
    # a UNIQUE run_id per trial and resolves the workflow stages from
    # prng_base + test_both_modes. Coexistence with PWC/ZMQ holds — this gate is
    # behind use_range_miner and touches neither.
    # ========================================================================
    _use_miner = getattr(coordinator, 'use_range_miner', False)
    if _use_miner:
        if run_trial_miner is None:
            raise ImportError(
                "miner/ package not found — cannot use --use-range-miner. "
                "Ensure miner/__init__.py and miner/range_miner_coordinator.py "
                "are deployed to the project root."
            )
        # ----------------------------------------------------------------
        # [S172 Phase-5 D6] The Phase-5 sink, built around the CONFIGURED
        # assembly backend. Pre-D6 this call passed no `phase5_sink`, so the
        # coordinator's L6 boundary was wired to None and the trial performed
        # no Phase-5 assembly at all — which is why there was never anything
        # to ingest.
        #
        # Backend selection is a coordinator attribute so it follows the same
        # §12.4 precedence as every other knob. `assembly_backend=None` (the
        # normal case) resolves to `serial_reference` inside
        # `resolve_assembly_backend`; `process_sharded` is selectable by
        # explicit name + pool_size (via `assembly_backend_options`) and is
        # NEVER the default — Phase 6 owns its promotion.
        #
        # One sink per trial: the coordinator, ledger and run_id are per-trial
        # too, and the sink's retained-manifest retry contract (§4.0) is
        # scoped to exactly that lifetime.
        # ----------------------------------------------------------------
        if build_assembling_sink is None or resolve_assembly_backend is None:
            raise ImportError(
                "miner.step1_ingress not found — cannot use --use-range-miner. "
                "Without D6's ingress adapter the miner path would run, append "
                "no candidates and report +0, which is indistinguishable from "
                "a real empty trial."
            )
        # [MINER SEED-START R2] The interval this trial will sweep is checked BEFORE
        # anything is built or dispatched: 0 <= seed_start and
        # seed_start + seed_count <= 2^32, through the S145 domain wall and the
        # finalizer's single SEED_DOMAIN_EXCLUSIVE_MAX (imported, never restated).
        # The CLI and WATCHER already apply the same wall to the whole request; this
        # is the per-trial check at the hop that now carries the start to the miner.
        from utils.seed_coverage_ledger import (
            assert_seed_domain_preflight as _s145_trial_wall)
        _s145_trial_wall(seed_start, seed_count,
                         context=f"run_bidirectional_test miner trial {trial_number}")
        _miner_backend = resolve_assembly_backend(
            getattr(coordinator, 'assembly_backend', None),
            **(getattr(coordinator, 'assembly_backend_options', None) or {}),
        )
        _miner_sink = build_assembling_sink(_miner_backend)
        # [U-34 (b)] None unless Step 1 opened an allocation for this study.
        _u34 = getattr(coordinator, '_u34_allocation_obj', None)
        if _u34 is not None:
            _u34.begin_trial()     # v6 Q9: the seven checks; promote, or void + close
        _miner_result = run_trial_miner(
            coordinator_cfg        = getattr(coordinator, 'config_file', 'distributed_config.json'),
            config                 = config,
            trial_number           = trial_number,
            prng_base              = prng_base,
            # D6 correction: session-aware, shared with the worker's own
            # derivation (see _miner_residues_for_config). The pre-D6 call to
            # _get_residues_for_config dropped config.sessions and broke every
            # single-session trial on the residue_sha256 check.
            residues               = _miner_residues_for_config(config, dataset_path),
            # [MINER SEED-START R1] The start travels with the size. Before this the
            # miner was handed `total_seeds` alone and swept [0, seed_count) whatever
            # seed_start was (stage-1 report §6); run_trial_miner now REQUIRES it.
            seed_start             = seed_start,
            total_seeds            = seed_count,
            forward_threshold      = forward_threshold,
            reverse_threshold      = reverse_threshold,
            test_both_modes        = test_both_modes,
            dataset_path           = dataset_path,
            worker_pool_size       = getattr(coordinator, 'worker_pool_size', 8),
            seed_cap_nvidia        = getattr(coordinator, 'seed_cap_nvidia', 5_000_000),
            seed_cap_amd           = getattr(coordinator, 'seed_cap_amd',    2_000_000),
            # Defect 6: hybrid caps, window params, staging + bind must be wired —
            # not left to defaults (which would silently use Phase 1 / window 1 /
            # loopback bind and drop sessions/offset).
            seed_cap_nvidia_hybrid = getattr(coordinator, 'seed_cap_nvidia_hybrid', 2_500_000),
            seed_cap_amd_hybrid    = getattr(coordinator, 'seed_cap_amd_hybrid',    1_000_000),
            miner_stripe_size      = getattr(coordinator, 'miner_stripe_size', 67_108_864),
            miner_substripes       = getattr(coordinator, 'miner_substripes', 8),
            miner_output_dir       = getattr(coordinator, 'miner_output_dir', None),
            staging_dir            = getattr(coordinator, 'staging_dir', None),
            # [S172 STAGING-CAPACITY AMENDMENT §1.3, Beta §4] hop 3 for BOTH
            # high-waters. These are now ASSIGNED on the coordinator by
            # window_optimizer.py (hop 2) from the manifest/CLI, so this read is no
            # longer the production source — it is the last hop of a governed route.
            #
            # The old literals were the defect: `512` here never matched the
            # committed dataclass default (4096 at `8bbe79e`, itself a run-enabling
            # wall-move), so the number the file ceiling actually took in production
            # corresponded to no reviewed value at all. The defaults below now mean
            # "the route supplied nothing", and for files that is `None`, which is
            # the DERIVE contract (§1.2) rather than a silent constant.
            staging_high_water_bytes = getattr(coordinator, 'staging_high_water_bytes', 16 * 1024 ** 3),
            staging_high_water_files = getattr(coordinator, 'staging_high_water_files', None),
            compute_lease_timeout  = getattr(coordinator, 'compute_lease_timeout', 300.0),
            staging_timeout        = getattr(coordinator, 'staging_timeout', 600.0),
            # [S172-BP §3, Beta C] The four staging-capacity controls, read off the
            # coordinator exactly like every other knob on this call. Before this
            # they lived ONLY in CoordinatorConfig, so an operator could not change
            # the deferred bound, staging concurrency or the capacity timeout
            # without editing source — the same three-hop gap (§2.15) the
            # staging_dir dead read had. Defaults here MATCH CoordinatorConfig's,
            # so nothing changes for a run that sets nothing:
            #   staging_deferred_max=None => the DERIVED bound (§2), not a constant.
            staging_workers          = getattr(coordinator, 'staging_workers', 4),
            staging_queue_depth      = getattr(coordinator, 'staging_queue_depth', 2),
            staging_deferred_max     = getattr(coordinator, 'staging_deferred_max', None),
            staging_capacity_timeout = getattr(coordinator, 'staging_capacity_timeout', 600.0),
            # Production bind must be reachable by REMOTE rigs (0.0.0.0), not
            # loopback. Tests inject 127.0.0.1 / a pre-bound listen_sock.
            miner_host             = getattr(coordinator, 'miner_host', '0.0.0.0'),
            miner_port             = getattr(coordinator, 'miner_port', 5700),
            node_allowlist         = getattr(coordinator, 'node_allowlist', None),
            # Resolved WindowConfig window params. Blocker 2b: DIRECT attribute
            # access, no getattr default — window_size/offset/sessions/skip_min/
            # skip_max are REQUIRED constructor fields of WindowConfig (no defaults;
            # window_optimizer.py:85-89), so a malformed substitute object raises
            # AttributeError loudly instead of silently coercing a missing field to
            # 1/0/None and letting present-but-wrong metadata reach Phase 5.
            window_size            = config.window_size,
            sessions               = config.sessions,
            # [WINDOW-ANCHOR BRIEF I §2.2 — MINER INGRESS, SCOPE DISCLOSED]
            # `run_trial_miner` carries a `**kwargs` tail, so after the rename an
            # `offset=` here would be SILENTLY SWALLOWED — the §2.7 instance-7
            # shape (the four staging controls accepted and never applied). The
            # run then fails closed downstream on a missing window_anchor, which
            # is safe but leaves the miner path undriveable, so the two kwargs
            # move here with the coordinator.
            #
            # BOUNDED DELIBERATELY: `WindowConfig.offset` is NOT renamed and the
            # Optuna surface is NOT touched — both are Brief II (§3 firewall).
            # At THIS call site `config.offset` has always meant the residue
            # window's start index, so it is the window_anchor; the name catches
            # up in Brief II.
            window_anchor          = config.offset,
            # v1 policy pin, stated EXPLICITLY by the caller. The parameter
            # defaults to None precisely so production has to say 0 rather than
            # inherit it — a pinned field that defaults silently records a phase
            # nobody chose. build_stripe_assign_payload re-checks it.
            generator_phase        = 0,
            # D0 seam: the skip bounds were the one WindowConfig pair still dropped
            # here (window_size/offset/sessions were wired, skip_min/skip_max were
            # not) — thread them from the resolved WindowConfig so every published
            # miner manifest carries the real skip range, never a run_trial_miner
            # default. WindowConfig always defines both (window_optimizer.py:88-89).
            skip_min               = config.skip_min,
            skip_max               = config.skip_max,
            # Correction-3 production-timeout: a real multi-billion-seed scan far
            # exceeds any fixed 30s. Default UNBOUNDED (None) so the production path
            # runs until a terminal state; an explicit config value still binds.
            serve_timeout          = getattr(coordinator, 'serve_timeout', None),
            # [S172 §4.3 admission liveness, Beta Ruling 1] The serve timeout above
            # stays UNBOUNDED; this bounds only the pre-assignment wait for the
            # expected worker pool, so a fleet that never comes up (or a loss that
            # crosses the threshold before a stage is assigned) fails explicitly
            # with run/stage/expected/eligible instead of hanging forever. Resolved
            # from the coordinator like every other knob on this call — never baked
            # in here — defaulting to the miner's own 180s constant (the PWC
            # readiness window) rather than a literal repeated at this call site.
            worker_admission_timeout = getattr(
                coordinator, 'worker_admission_timeout',
                DEFAULT_WORKER_ADMISSION_TIMEOUT),
            # [S172 Phase-5 D6] the L6 Phase-5 boundary — assembly happens on
            # the coordinator's commit, and the result is fetched below by
            # run_id. Passing None here is what made this path inert.
            phase5_sink            = _miner_sink,
            # [SKIP-DELIVERY SWITCH] passed ONLY when on, so a baseline call is unchanged
            **({"deliver_skip_range": True} if _skip_delivery_on(coordinator) else {}),
            # [U-34 (b)] passed ONLY in allocation mode, so a baseline call is unchanged
            **({"allocation": _u34} if _u34 is not None else {}),
        )
        if _u34 is not None:
            # v6 Q13 [v4 Q5c]: hand the result over, then decide on the bytes read
            # once from the per-run file; the wall below reads `validated` from
            # the PARSED record. A refusal ends the trial before any ingest.
            _u34.note_trial_result(_miner_result)
            _u34_parsed, _u34_sha = _u34_decide_provenance(_miner_result)
            _miner_result = dict(_miner_result, threshold_provenance=_u34_parsed)
            _u34_f0 = _flush_failure_count
        if _miner_result.get("pruned"):
            return TestResult(
                config              = config,
                forward_count       = 0,
                reverse_count       = 0,
                bidirectional_count = 0,
                iteration           = trial_number,
            )
        # D3.25 §4: the miner is NOT a `step1_trial_populations_v2` producer, so
        # it no longer shares the PWC/ZMQ adapter. D6 wires the miner's own
        # already-canonical records in, off the sink's stored assembly.
        _miner_tr = _build_test_result_from_miner(_miner_result, accumulator, config,
                                                  prng_base, trial_number, optuna_trial,
                                                  phase5_sink=_miner_sink,
                                                  **({'keep_screen_records': True}
                                                     if getattr(coordinator, '_step1_screen_on', False)
                                                     else {}))
        if _u34 is not None:
            # v6 Q9 item 2: after the wall, the assembly check and the forced flush
            _u34_record_ingest(_u34, _miner_result.get("run_id"), accumulator,
                               _u34_f0, _u34_sha)
        # [STEP1-SEARCH S7] what this trial actually swept, read from the miner's own
        # stripe rows — NOT the requested interval (see _step1_miner_sweep_evidence).
        _miner_tr.step1_sweep_evidence = _step1_miner_sweep_evidence(
            _miner_result, coordinator)
        return _miner_tr
    # ========================================================================
    # END RANGE-MINER PATH — original path continues unchanged below
    # ========================================================================

    # ========================================================================
    # S134: PERSISTENT WORKER PATH — activated by use_persistent_workers=True
    # Zero changes to the original path below. This is a purely additive gate.
    # WATCHER compatible — transparent, same output files produced.
    # ========================================================================
    _use_pw = getattr(coordinator, 'use_persistent_workers', False)
    if _use_pw:
        # [PWC-STAGE3 ruling 3] The seed-start refusal that stood here is removed: PWC
        # partitions [seed_start, seed_start + seed_count) since Stage 1 (S2) and is
        # handed seed_start below, as the miner branch hands it to run_trial_miner.
        if run_trial_persistent is None:
            raise ImportError("persistent_worker_coordinator.py not found — cannot use --use-persistent-workers")
        # [S163-KARG-FIX1] Hops 5→8: pass pwc_host and pwc_port so PersistentWorkerCoordinator
        # binds the partition-correct port — not always defaulting to 5600.
        _pw_result = run_trial_persistent(
            coordinator_cfg   = getattr(coordinator, 'config_file', 'distributed_config.json'),
            config            = config,
            trial_number      = trial_number,
            prng_base         = prng_base,
            residues          = _get_residues_for_config(config, dataset_path),
            total_seeds       = seed_count,
            forward_threshold = forward_threshold,
            reverse_threshold = reverse_threshold,
            test_both_modes   = test_both_modes,
            dataset_path      = dataset_path,
            worker_pool_size  = getattr(coordinator, 'worker_pool_size', 8),
            seed_cap_nvidia   = getattr(coordinator, 'seed_cap_nvidia', 5_000_000),
            seed_cap_amd      = getattr(coordinator, 'seed_cap_amd',    2_000_000),
            pwc_transport     = getattr(coordinator, 'pwc_transport', 'tcp'),
            pwc_host          = getattr(coordinator, 'pwc_host', '0.0.0.0'),  # [S163-KARG-FIX1] hop 5
            pwc_port          = getattr(coordinator, 'pwc_port', 5600),       # [S163-KARG-FIX1] hop 5
            node_allowlist    = getattr(coordinator, 'node_allowlist', None), # [S163-KARG-PWC] hop 6
            seed_start        = seed_start,                                   # [PWC-STAGE3 ruling 3]
            # [PWC-STAGE3] the dial address rig workers use; no default (PWC refuses unset)
            pwc_coordinator_address = getattr(coordinator, 'pwc_coordinator_address', None),
        )
        # [PWC-STAGE3, Beta X-PWC-STAGE2B R1 Q5] Fail closed BEFORE anything reaches the
        # accumulator or Optuna: an incomplete trial raises, as RANGE-MINER's does
        # (require_assembly -> MinerIngressError, via _build_test_result_from_miner).
        # A `pruned` result has no complete passes, so it is refused here too.
        _pw_comp = _pwc_require_complete_trial(_pw_result, prng_base, test_both_modes,
                                               trial_number)
        # [PWC-STAGE3] threshold provenance wall, as the miner's (:1330-1346)
        _pwc_require_threshold_provenance(_pw_comp, prng_base, test_both_modes, trial_number)
        # Build TestResult from persistent worker result
        _pw_tr = _build_test_result_from_pw(_pw_result, accumulator, config,
                                            prng_base, trial_number, optuna_trial)
        # [PWC-STAGE3 ruling 2] what the trial actually swept, from PWC's own per-pass
        # completion record — NOT the requested interval (as the miner's evidence).
        _pw_tr.step1_sweep_evidence = _step1_pwc_sweep_evidence(
            _pw_result, prng_base, test_both_modes)
        return _pw_tr
    # ========================================================================
    # END PERSISTENT WORKER PATH — original path continues unchanged below
    # ========================================================================

    # ========================================================================
    # [S158D] ZMQ-SQLITE PATH — activated by use_zmq_sqlite=True
    # Zero changes to original path. Purely additive gate.
    # ========================================================================
    _use_zmq = getattr(coordinator, 'use_zmq_sqlite', False)
    if _use_zmq:
        # [MINER SEED-START R5, owner decision 2026-11-14] ZMQ partitions from a fixed
        # 0 (zmq_sqlite_coordinator.py:831). Refused before the session coordinator
        # is created or anything is dispatched; a no-op at seed_start == 0.
        from window_optimizer import (
            assert_step1_route_seed_start_supported as _route_start_guard)
        _route_start_guard(seed_start, route="zmq",
                           context=f"run_bidirectional_test trial {trial_number}")
        if run_trial_zmq_sqlite is None:
            raise ImportError(
                "zmq_sqlite_coordinator.py not found — cannot use --use-zmq-sqlite"
            )
        # S159E: session-scoped coordinator — created once, reused across all trials
        # Workers stay connected between trials; sockets never close mid-optimization
        if not hasattr(coordinator, '_zmq_session_coord') or coordinator._zmq_session_coord is None:
            from zmq_sqlite_coordinator import ZMQSQLiteCoordinator as _ZMQSC
            coordinator._zmq_session_coord = _ZMQSC(
                config_file      = getattr(coordinator, 'config_file', 'distributed_config.json'),
                seed_cap_amd     = getattr(coordinator, 'seed_cap_amd',    2_000_000),
                seed_cap_nvidia  = getattr(coordinator, 'seed_cap_nvidia', 5_000_000),
                worker_pool_size = getattr(coordinator, 'worker_pool_size', 8),
            )
            print(f'[S159E] Created new ZMQ session coordinator for trial {trial_number}')
        else:
            print(f'[S159E] Reusing existing ZMQ session coordinator for trial {trial_number}')
        _zmq_result = run_trial_zmq_sqlite(
            coordinator_cfg   = getattr(coordinator, 'config_file', 'distributed_config.json'),
            config            = config,
            trial_number      = trial_number,
            prng_base         = prng_base,
            residues          = _get_residues_for_config(config, dataset_path),
            total_seeds       = seed_count,
            forward_threshold = forward_threshold,
            reverse_threshold = reverse_threshold,
            test_both_modes   = test_both_modes,
            dataset_path      = dataset_path,
            worker_pool_size  = getattr(coordinator, 'worker_pool_size', 8),
            seed_cap_nvidia   = getattr(coordinator, 'seed_cap_nvidia', 5_000_000),
            seed_cap_amd      = getattr(coordinator, 'seed_cap_amd',    2_000_000),
            session_coord     = coordinator._zmq_session_coord,
        )
        if _zmq_result.get("pruned"):
            return TestResult(
                config              = config,
                forward_count       = 0,
                reverse_count       = 0,
                bidirectional_count = 0,
                iteration           = trial_number,
            )
        _zmq_tr = _build_test_result_from_pw(
            _zmq_result, accumulator, config, prng_base, trial_number, optuna_trial
        )
        # [STEP1-SEARCH S7] ZMQ is handed total_seeds only and partitions from 0
        # (zmq_sqlite_coordinator.py:831-832).
        _zmq_tr.step1_sweep_evidence = _step1_unaccounted_route_evidence(
            "zmq", "run_trial_zmq_sqlite's result carries no per-trial completion accounting "
                   "to this layer, and it is handed total_seeds only with a partition origin "
                   "of 0 (zmq_sqlite_coordinator.py:831-832)")
        return _zmq_tr
    # ========================================================================
    # END ZMQ-SQLITE PATH
    # ========================================================================

    # ========================================================================
    # HELPER: Args Class for Coordinator
    # ========================================================================
    class Args:
        def __init__(self):
            self.target_file = dataset_path
            self.method = 'residue_sieve'
            self.seed_start = seed_start
            self.seeds = seed_count
            self.window_size = config.window_size
            self.offset = config.offset
            self.skip_min = config.skip_min
            self.skip_max = config.skip_max
            self.threshold = forward_threshold
            self.resume_policy = 'restart'
            self.max_concurrent = 26
            self.analysis_type = 'statistical'
            self.draw_match = None

            if set(config.sessions) == {'midday', 'evening'}:
                self.session_filter = 'both'
            elif 'midday' in config.sessions:
                self.session_filter = 'midday'
            else:
                self.session_filter = 'evening'

    print(f"\n  Testing: {config.description()}")

    # ========================================================================
    # PART 1: CONSTANT SKIP TEST (Always runs)
    # ========================================================================

    print(f"    Running FORWARD sieve ({prng_base}) [CONSTANT SKIP]...")
    forward_args = Args()
    forward_args.step_name = f"Forward Sieve ({prng_base})"
    forward_args.prng_type = prng_base

    forward_result = coordinator.execute_distributed_analysis(
        forward_args.target_file,
        f'results/window_opt_forward_{config.window_size}_{config.offset}_t{trial_number}.json',  # S115 M3
        forward_args,
        forward_args.seeds,
        1000,
        8,
        50
    )

    # v3.0: Extract full records with per-seed match_rate
    forward_records = extract_survivor_records(forward_result)
    print(f"      Forward: {len(forward_records):,} survivors")

    # S115 M2: prune dead trials (forward==0) before expensive reverse sieve
    # [S145-R1] Gate on enable_pruning — when False, always run reverse sieve
    if optuna_trial is not None and enable_pruning:
        if not _OPTUNA_AVAILABLE:
            print("      ⚠️  optuna_trial passed but Optuna not installed — pruning disabled.")
        elif len(forward_records) == 0:
            print(f"      ✂️  PRUNED  trial={optuna_trial.number}  "
                  f"window={config.window_size}  offset={config.offset}  "
                  f"skip={config.skip_min}-{config.skip_max}  forward_count=0")
            raise _optuna_module.exceptions.TrialPruned()

    print(f"    Running REVERSE sieve ({prng_base}_reverse) [CONSTANT SKIP]...")
    reverse_args = Args()
    reverse_args.prng_type = prng_base + "_reverse"  # e.g. java_lcg_reverse
    reverse_args.threshold = reverse_threshold
    reverse_args.step_name = f"Reverse Sieve ({prng_base})"

    reverse_result = coordinator.execute_distributed_analysis(
        reverse_args.target_file,
        f'results/window_opt_reverse_{config.window_size}_{config.offset}_t{trial_number}.json',  # S115 M3
        reverse_args,
        reverse_args.seeds,
        1000,
        8,
        50
    )

    reverse_records = extract_survivor_records(reverse_result)
    print(f"      Reverse: {len(reverse_records):,} survivors")

    # Build lookup dicts: seed -> match_rate
    forward_map = {r['seed']: r['match_rate'] for r in forward_records}
    reverse_map = {r['seed']: r['match_rate'] for r in reverse_records}

    forward_set = set(forward_map.keys())
    reverse_set = set(reverse_map.keys())
    bidirectional_constant = forward_set & reverse_set

    print(f"      ✨ Bidirectional (constant): {len(bidirectional_constant):,} survivors")

    # Update dashboard
    if hasattr(coordinator, "_progress_writer") and coordinator._progress_writer:
        best_so_far = getattr(coordinator, "_best_bidirectional", 0)
        if len(bidirectional_constant) > best_so_far:
            coordinator._best_bidirectional = len(bidirectional_constant)
            best_so_far = len(bidirectional_constant)
        acc_fwd = accumulator.get('forward_count', 0) if accumulator else 0
        acc_rev = accumulator.get('reverse_count', 0) if accumulator else 0
        acc_bid = len(accumulator['bidirectional']) if accumulator else 0
        coordinator._progress_writer.update_trial_stats(
            trial_num=trial_number,
            forward_survivors=len(forward_records),
            reverse_survivors=len(reverse_records),
            bidirectional=len(bidirectional_constant),
            best_bidirectional=best_so_far,
            config_desc=config.description(),
            accumulated_forward=acc_fwd,
            accumulated_reverse=acc_rev,
            accumulated_bidirectional=acc_bid
        )

    # ========================================================================
    # ACCUMULATE CONSTANT SKIP SURVIVORS WITH METADATA
    # v3.0: Per-seed match rates stored individually, not trial aggregates
    # ========================================================================
    if accumulator is not None:
        # Trial-level context (same for all seeds in this trial)
        # v3.1: Compute trial-level intersection statistics
        _union_size = len(forward_set | reverse_set)
        metadata_base = {
            'window_size': config.window_size,
            'offset': config.offset,
            'skip_min': config.skip_min,
            'skip_max': config.skip_max,
            'skip_range': config.skip_max - config.skip_min,
            'sessions': config.sessions,
            'trial_number': trial_number,
            'prng_base': prng_base,
            'skip_mode': 'constant',
            'prng_type': prng_base,
            # Trial-level counts
            'forward_count': len(forward_records),
            'reverse_count': len(reverse_records),
            'bidirectional_count': len(bidirectional_constant),
            # v3.1: Restored intersection fields (were in v2.0, lost in S103 rewrite)
            'intersection_count': len(bidirectional_constant),
            'intersection_ratio': len(bidirectional_constant) / max(_union_size, 1),
            'forward_only_count': len(forward_set - reverse_set),
            'reverse_only_count': len(reverse_set - forward_set),
            'survivor_overlap_ratio': len(bidirectional_constant) / max(len(forward_set), 1),
            'bidirectional_selectivity': len(forward_set) / max(len(reverse_set), 1),
            'intersection_weight': len(bidirectional_constant) / max(len(forward_set) + len(reverse_set), 1),
        }

        # [S166-ACCUM] Stop accumulating full forward/reverse objects — RAM bomb.
        # Only bidirectional objects are load-bearing (NPZ + Steps 2-6).
        # Preserve counts for dashboard, logging, and output JSON contract.
        accumulator['forward_count'] = accumulator.get('forward_count', 0) + len(forward_records)
        accumulator['reverse_count'] = accumulator.get('reverse_count', 0) + len(reverse_records)

        for seed in bidirectional_constant:
            fwd_rate = forward_map[seed]
            rev_rate = reverse_map[seed]
            accumulator['bidirectional'].append({
                'seed': seed,
                'forward_match_rate': fwd_rate,             # v3.0: per-seed
                'reverse_match_rate': rev_rate,             # v3.0: per-seed
                'score': (fwd_rate + rev_rate) / 2.0,      # v3.0: per-seed avg
                **metadata_base
            })

    # ========================================================================
    # PART 2: VARIABLE SKIP TEST (Only if test_both_modes=True)
    # ========================================================================
    # [S124] Track variable-skip bidirectional count separately so Optuna score
    # reflects BOTH constant AND variable survivors.
    _variable_bidi_count = 0  # stays 0 when test_both_modes=False
    if test_both_modes and not prng_base.endswith('_hybrid'):
        prng_hybrid = f"{prng_base}_hybrid"

        print(f"\n    🔄 TESTING VARIABLE SKIP MODE...")
        print(f"    Running FORWARD sieve ({prng_hybrid}) [VARIABLE SKIP]...")

        forward_args_hybrid = Args()
        forward_args_hybrid.prng_type = prng_hybrid
        forward_args_hybrid.step_name = f"Forward Sieve ({prng_hybrid}) [VARIABLE]"

        forward_result_hybrid = coordinator.execute_distributed_analysis(
            forward_args_hybrid.target_file,
            f'results/window_opt_forward_hybrid_{config.window_size}_{config.offset}_t{trial_number}.json',  # S115 M3
            forward_args_hybrid,
            forward_args_hybrid.seeds,
            1000, 8, 50
        )

        forward_records_hybrid = extract_survivor_records(forward_result_hybrid)
        print(f"      Forward (variable): {len(forward_records_hybrid):,} survivors")

        # [S147 Q0] Gate: skip hybrid reverse if hybrid forward = 0
        # SKIP not prune — constant-skip results preserved.
        if not forward_records_hybrid:
            print(f"      Hybrid forward zero survivors — skipping hybrid reverse (Q0 gate)")
            reverse_records_hybrid = []
        else:
            print(f"    Running REVERSE sieve ({prng_hybrid}_reverse) [VARIABLE SKIP]...")
            reverse_args_hybrid = Args()
            reverse_args_hybrid.threshold = reverse_threshold
            reverse_args_hybrid.step_name = f"Reverse Sieve ({prng_hybrid}) [VARIABLE]"
            reverse_args_hybrid.prng_type = prng_hybrid + "_reverse"  # e.g. java_lcg_hybrid_reverse

            reverse_result_hybrid = coordinator.execute_distributed_analysis(
                reverse_args_hybrid.target_file,
                f'results/window_opt_reverse_hybrid_{config.window_size}_{config.offset}_t{trial_number}.json',  # S115 M3
                reverse_args_hybrid,
                reverse_args_hybrid.seeds,
                1000, 8, 50
            )

            reverse_records_hybrid = extract_survivor_records(reverse_result_hybrid)
            print(f"      Reverse (variable): {len(reverse_records_hybrid):,} survivors")

        forward_map_hybrid = {r['seed']: r['match_rate'] for r in forward_records_hybrid}
        reverse_map_hybrid = {r['seed']: r['match_rate'] for r in reverse_records_hybrid}
        forward_set_hybrid = set(forward_map_hybrid.keys())
        reverse_set_hybrid = set(reverse_map_hybrid.keys())
        bidirectional_variable = forward_set_hybrid & reverse_set_hybrid
        _variable_bidi_count = len(bidirectional_variable)   # [S124] wire into Optuna score

        print(f"      ✨ Bidirectional (variable): {len(bidirectional_variable):,} survivors")

        if accumulator is not None:
            # v3.1: Compute trial-level intersection statistics (variable skip)
            _union_size_hybrid = len(forward_set_hybrid | reverse_set_hybrid)
            metadata_base_hybrid = {
                'window_size': config.window_size,
                'offset': config.offset,
                'skip_min': config.skip_min,
                'skip_max': config.skip_max,
                'skip_range': config.skip_max - config.skip_min,
                'sessions': config.sessions,
                'trial_number': trial_number,
                'prng_base': prng_base,
                'skip_mode': 'variable',
                'prng_type': prng_hybrid,
                # Trial-level counts
                'forward_count': len(forward_records_hybrid),
                'reverse_count': len(reverse_records_hybrid),
                'bidirectional_count': len(bidirectional_variable),
                # v3.1: Restored intersection fields (were in v2.0, lost in S103 rewrite)
                'intersection_count': len(bidirectional_variable),
                'intersection_ratio': len(bidirectional_variable) / max(_union_size_hybrid, 1),
                'forward_only_count': len(forward_set_hybrid - reverse_set_hybrid),
                'reverse_only_count': len(reverse_set_hybrid - forward_set_hybrid),
                'survivor_overlap_ratio': len(bidirectional_variable) / max(len(forward_set_hybrid), 1),
                'bidirectional_selectivity': len(forward_set_hybrid) / max(len(reverse_set_hybrid), 1),
                'intersection_weight': len(bidirectional_variable) / max(len(forward_set_hybrid) + len(reverse_set_hybrid), 1),
            }

            # [S166-ACCUM] Count only — no full object accumulation for forward/reverse.
            accumulator['forward_count'] = accumulator.get('forward_count', 0) + len(forward_records_hybrid)
            accumulator['reverse_count'] = accumulator.get('reverse_count', 0) + len(reverse_records_hybrid)

            for seed in bidirectional_variable:
                fwd_rate = forward_map_hybrid[seed]
                rev_rate = reverse_map_hybrid[seed]
                accumulator['bidirectional'].append({
                    'seed': seed,
                    'forward_match_rate': fwd_rate,
                    'reverse_match_rate': rev_rate,
                    'score': (fwd_rate + rev_rate) / 2.0,
                    **metadata_base_hybrid
                })

    # ========================================================================
    # PRINT ACCUMULATOR STATUS
    # ========================================================================
    if accumulator is not None:
        print(f"      📊 Accumulated totals:")
        print(f"         Forward: {accumulator.get('forward_count', 0)} total (count only)")
        print(f"         Reverse: {accumulator.get('reverse_count', 0)} total (count only)")
        print(f"         Bidirectional: {len(accumulator['bidirectional'])} total")
        # [B107 legacy route, attack s128b RISK 1] FORCED here, at the end of the
        # legacy objective's accumulator work and before it returns, like the PW/ZMQ
        # and miner builders: this route never flushed at all, so a kill -9 after
        # Optuna marked the trial COMPLETE (and before the trial-end callback) lost
        # the trial's records. Nothing below this point touches the accumulator.
        _flush_npz_incremental(accumulator, label=f"chunk/trial-{trial_number}",
                               force=True)

    # [S124] Combined bidirectional score: constant + variable skip survivors
    _total_bidi = len(bidirectional_constant) + _variable_bidi_count
    _legacy_tr = TestResult(
        config=config,
        forward_count=len(forward_records),
        reverse_count=len(reverse_records),
        bidirectional_count=_total_bidi,   # constant + variable (S124)
        iteration=trial_number
    )
    # [STEP1-SEARCH S7] The legacy coordinator is handed Args.seed_start/Args.seeds
    # (coordinator.py:2316 reads seed_start). Phases 1-2 always ran to here; phase 3 ran
    # when variable skip ran; phase 4 ran ONLY if the forward variable sieve returned
    # survivors (it is skipped otherwise, above) — so a both-modes trial whose forward
    # variable sieve was empty does NOT show phase 4 finished, and earns no credit.
    # [Beta X-STEP1-SEARCH-CODE R1 Q1, LIVE] A phase counts ONLY on the coordinator's own
    # completion accounting for that call (coordinator.py:2193-2222): at least one planned
    # job, every planned job successful, no permanently failed job. Returning is NOT
    # evidence — a call whose jobs all failed permanently returns normally with no survivors.
    _legacy_phase_results = {1: forward_result, 2: reverse_result}
    if test_both_modes and not prng_base.endswith('_hybrid'):
        _legacy_phase_results[3] = locals().get('forward_result_hybrid')
        if locals().get('forward_records_hybrid'):
            _legacy_phase_results[4] = locals().get('reverse_result_hybrid')
    _legacy_done, _legacy_why = {}, {}
    for _p, _res in _legacy_phase_results.items():
        _ok, _why = _step1_legacy_jobs_complete(_res)
        if _ok:
            _legacy_done[str(_p)] = [int(seed_start), int(seed_start) + int(seed_count)]
        else:
            _legacy_why[str(_p)] = _why
    _legacy_tr.step1_sweep_evidence = {
        "route": "legacy",
        "source": ("coordinator job accounting per phase (total_jobs>0, successful_jobs == "
                   "total_jobs, failed_jobs == 0) over the plan that partitions "
                   "[Args.seed_start, Args.seed_start + Args.seeds) (coordinator.py:2310-2316)"),
        "swept_intervals": _legacy_done,
        "incomplete_phases": _legacy_why,
    }
    return _legacy_tr


def _b123_store_run_record(optuna_trial, ordinal, chunk, make):
    """[B123] Store `make()` as the trial's run record and return it; None when that failed.

    The record only says where rows came from, so a failure is never the trial's: it is kept in
    `chunk.record_failures`, and the sieve, its sweep evidence and the S7 credit go on as without
    the record. The settings file then lists the rows of this ordinal as unavailable, with the
    reason. After a failure nothing more is stored for the trial."""
    if ordinal in chunk.record_failures:
        return None
    from window_optimizer_bayesian import STEP1_RUN_RECORD_ATTR, b123_error_text, b123_print
    try:
        record = make()
        optuna_trial.set_user_attr(STEP1_RUN_RECORD_ATTR, record)
        return record
    except Exception as e:
        why = (f"the run record of study trial {optuna_trial.number} (row number {ordinal}) could "
               f"not be stored: {b123_error_text(e)}")
        chunk.record_failures[ordinal] = why
        # [B123 s379a, R3] which Optuna trial this failure accounts for: the ordinal is not it
        chunk.record_failure_trials[ordinal] = int(optuna_trial.number)
    b123_print(f"⚠️  [B123] {why}; the run goes on and these settings will read unavailable")
    return None


def _b123_bind_row_number(chunk, ordinal, optuna_trial):
    """[B123 s326a, L-H] Before the trial's run record and its sieve: write into the checkpoint
    folder that the rows of `ordinal` are this run's (`chunk.run_identity`). Returns None; raises
    when it cannot be written, which _b123_store_run_record turns into a record failure: the rows
    of this row number then read unavailable, and the sieve goes on as without a record."""
    from window_optimizer_bayesian import step1_row_run_binding, write_row_run_binding
    write_row_run_binding(chunk.checkpoint_dir, step1_row_run_binding(
        checkpoint_run_id=chunk.checkpoint_run_id, record_trial_number=ordinal,
        run_identity=chunk.run_identity, study_name=optuna_trial.study.study_name))
    return None


def _b123_record_published_trials(results, artifact, chunk):
    """[B123] After a publication: write the settings file of this generation's new
    contributors and put the generation id in `results`. Not fatal: the generation is already
    committed. Without a whole file optimal_window_config.json says that those settings are
    unavailable (`settings_source`), and why the write failed (`settings_file_write_error`)."""
    results["published_generation_id"] = artifact.generation_id
    import window_optimizer_bayesian as _wob
    try:
        # the trials and the recorded sha256 come from one copy of the study file
        _sha, _attrs, _trials, _sides = _wob.read_study_snapshot(
            _step1_storage_url(chunk.study_name)[len("sqlite:///"):])
        path = _wob.write_published_trials_record(
            artifact, _trials, chunk.seen, study_name=chunk.study_name, study_file_sha256=_sha,
            own_study_sidecars_sha256=_sides,       # [B123 s313a] Beta R2 Finding 2
            study_attrs=_attrs,
            checkpoint_run_id=chunk.checkpoint_run_id,
            checkpoint_dir=chunk.checkpoint_dir,     # [B123 s326a, L-H] the row-number bindings
            record_failures=chunk.record_failures,
            record_failure_trial_numbers=chunk.record_failure_trials)
        message = f"   [B123] settings file: {path}"
    except Exception as e:
        results["settings_file_write_error"] = why = _wob.b123_error_text(e)
        message = (f"⚠️  [B123] settings file NOT written completely ({why}); the "
                   f"settings of this generation's new trials will read unavailable")
    _wob.b123_print(message)


def add_window_optimizer_to_coordinator():
    """
    Add window optimization method to coordinator.
    Monkey-patches MultiGPUCoordinator with optimize_window().
    """
    from coordinator import MultiGPUCoordinator
    from window_optimizer import (WindowOptimizer, SearchBounds,
                                   RandomSearch, GridSearch,
                                   BayesianOptimization, EvolutionarySearch,
                                   BidirectionalCountScorer,
                                   ScreenScorer,                 # [STEP1 CHEAP SCREEN]
                                   require_supported_strategy)   # [S178 P0-2]

    def optimize_window(self,
                        dataset_path: str,
                        seed_start: int = 0,
                        seed_count: int = 10_000_000,
                        prng_base: str = 'java_lcg',
                        test_both_modes: bool = False,
                        strategy_name: str = 'bayesian',
                        max_iterations: int = 50,
                        output_file: str = 'window_optimization.json',
                        resume_study: bool = False,
                        study_name: str = '',
                        n_parallel: int = 1,
                        enable_pruning: bool = False,
                        trse_context_file: str = 'trse_context.json',  # S123 TRSE thread
                        warm_start_window: int = None,    # [S166] explicit warm-start
                        warm_start_offset: int = None,
                        warm_start_skip_min: int = None,
                        warm_start_skip_max: int = None,
                        warm_start_fwd_thresh: float = None,
                        warm_start_rev_thresh: float = None,
                        warm_start_session_idx: int = None,
                        resume_checkpoint: str = '',   # [S172 D6.2] hop 3 of 3
                        step1_search_id: str = '',     # [STEP1-SEARCH stage 1] hop 3 of 3
                        derived_anchor_domain: bool = False,   # [WINDOW-ANCHOR II] hop 3 of 3
                        anchor_holdout_guard: bool = False,    # [WINDOW-ANCHOR II] hop 3 of 3
                        step1_objective: str = 'bidirectional_count',  # [SCREEN] hop 3 of 3
                        screen_config: str = None,                     # [SCREEN] hop 3 of 3
                        step1_sampler: str = 'optuna_bayesian',   # [STEP1 SAMPLER] hop 3 of 3
                        step1_sampler_seed: int = None,           # [STEP1 SAMPLER] hop 3 of 3
                        session_index_range=None,    # [s935a B2] hop 3: the offered session sets
                        rule_a_cap: str = 'on'):     # [ITEM 6 LANE C] Step 0 switch b, hop 3 of 3
        # `resume_checkpoint` accepts an exact run ID or a checkpoint label.
        # Empty means no resume. It is resolved exclusively beneath
        # `.s172_checkpoint/<run_id>/`, with no absolute path, no `..`, no
        # newest-directory discovery at any layer, and no mutable path in
        # `run_context_digest`. Addendum §3 adds the grammar wall: a single
        # opaque component, because path confinement alone would still let
        # `foo/bar` behave like a handle — the exact two-API ambiguity §4.1
        # exists to close.
        #
        # THIS IS HOP 3 OF 3 (§4.2). Adding the parameter alone leaves the
        # resume path dead, which is the `Advisor -> strategy_recommendation.json
        # -> WATCHER` pattern and the TRSE F1 manifest drift. The other two:
        #   hop 1  agent_manifests/window_optimizer.json -> default_params
        #          (WATCHER's step-scoped filter DROPS an undeclared key —
        #           agents/watcher_agent.py:1312 `if key in allowed_params`)
        #   hop 2  window_optimizer.py -> coordinator.optimize_window(...) kwargs
        #
        # ── [S172 D6.2 BOUNDED REPAIR §2] D6.2 IS SCOPED TO n_parallel == 1 ──
        # THIS REJECTION MUST REMAIN THE FIRST EXECUTABLE STATEMENT OF THIS
        # METHOD. `_prepare_checkpoint_run_context` — where the §4.4 combination
        # matrix, the run-context digest and the checkpoint recovery all live —
        # runs roughly 600 lines BELOW, after the `n_parallel > 1` block has
        # already created the shared Optuna study, SSH'd every AMD rig
        # ([NP2-KILL]), cleaned TCP ports and forked its partition processes.
        # On that path a checkpoint resume would be validated only AFTER the
        # fleet had been driven and the study mutated.
        #
        # The forked partition workers also carry NO installed D6.2 run context,
        # so their flush attempts cannot clear the in-memory accumulator and the
        # S166 OOM protection is not real there; and concurrent partition
        # writers cannot safely share the single checkpoint member pair, which
        # needs a separate transaction design. D6.2 therefore makes NO NP2
        # claim of any kind — not resume, not accumulator clearing.
        #
        # The scope limit is on OPTUNA PARALLELISM ONLY. The certified
        # `n_parallel == 1` path still distributes every sieve trial across the
        # full GPU cluster through the coordinator.
        if resume_checkpoint and int(n_parallel) > 1:
            raise CheckpointResumeError(
                f"resume_checkpoint={resume_checkpoint!r} was requested with "
                f"n_parallel={n_parallel}. S172 D6.2 checkpoint recovery and "
                f"the S166 in-memory clear are certified ONLY for the default "
                f"single-Optuna-trial path (n_parallel == 1); that path still "
                f"distributes each sieve trial across the full GPU cluster. "
                f"Under n_parallel > 1 the resume would be validated only "
                f"AFTER study creation, the [NP2-KILL] SSH to every rig, port "
                f"cleanup and the partition fork; the forked workers would "
                f"carry no installed D6.2 run context, so their flushes could "
                f"not clear memory; and concurrent partition writers cannot "
                f"safely share one checkpoint member pair. Rejected here, "
                f"before study creation, worker launch, any fleet action or "
                f"any candidate admission — no process was started. Re-run "
                f"with --n-parallel 1 to use --resume-checkpoint.")
        # [STEP1-SEARCH stage 1] Pre-dispatch checks, placed directly after the D6.2 NP2
        # rejection (which must stay the first executable statement) and before any
        # study creation, fork, fleet action or sieve:
        #   S4/S6/S9 — the presented run must match the open search it names;
        #   S8      — [s120a option i] --trials means the trials this run ADDS: a run that
        #             would add none (N <= 0) sweeps nothing and (measured, M1 run B) would
        #             still certify the interval: refused before dispatch.
        _s1_search_ctx = _step1_search_preflight(
            step1_search_id=step1_search_id, prng_base=prng_base,
            test_both_modes=test_both_modes, seed_start=seed_start, seed_count=seed_count,
            max_iterations=max_iterations, resume_study=resume_study,
            study_name=study_name, n_parallel=n_parallel)
        _s1_skip_delivery_on = _skip_delivery_on(self)
        # [ITEM 6 LANE C, Step 0 switch b] the one validator, then the search check: a search
        # opened with the cap off carries search_space.rule_a_cap = "off"; the other setting
        # is refused here, before any study, fork or sieve. Default 'on' with a search that
        # has no key passes, and nothing is printed or recorded.
        from utils.rule_a_cap import (validate_rule_a_cap as _rac_validate,
                                      search_mismatch as _rac_search_mismatch)
        rule_a_cap = _rac_validate(rule_a_cap, where="optimize_window")
        if _s1_search_ctx is not None:
            _rac_why = _rac_search_mismatch(_s1_search_ctx["record"].search_space or {},
                                            rule_a_cap, _s1_search_ctx["record"].search_id)
            if _rac_why:
                raise Step1SearchPreflightError(_rac_why)
        # [B123 s359a] switch off: the sampler's skip bounds, 0..2^31-2 (s363a), before any study
        _step1_sampler_skip_bounds_int32_check(_s1_skip_delivery_on)
        # the bounds first: before the named-study check loads any store
        _s1_pinned = None not in (warm_start_window, warm_start_offset, warm_start_skip_min,
                                  warm_start_skip_max, warm_start_fwd_thresh,
                                  warm_start_rev_thresh, warm_start_session_idx)
        _s1_skip_bounds = _step1_skip_delivery_bounds_check(
            _s1_skip_delivery_on, pinned=_s1_pinned,
            trials=max_iterations, resume_study=resume_study)
        _s1_skip_exact_pin = _step1_skip_delivery_exact_pin(
            _s1_skip_delivery_on, _s1_pinned, max_iterations, resume_study,
            warm_start_skip_min, warm_start_skip_max)
        _step1_skip_delivery_preflight(_s1_search_ctx, _s1_skip_delivery_on,
                                       resume_study=resume_study, study_name=study_name)
        if _s1_pinned and session_index_range and not (                    # [s935a B2]
                session_index_range[0] <= warm_start_session_idx <= session_index_range[1]):
            raise Step1SearchPreflightError(
                f"warm_start_session_idx={warm_start_session_idx} names a session set this run's "
                f"dataset does not hold; it offers session_idx {list(session_index_range)}. "
                f"No study was opened and no sieve was started")
        _step1_skip_delivery_root_arm(_s1_skip_delivery_on, create=True)
        # [WINDOW-ANCHOR BRIEF II] the setting's one validator and its fail-closed edges,
        # before any study is created or loaded and before any dispatch. Off: the only effect
        # is that a search opened WITH the setting refuses a bounded run (precedent: the
        # skip-delivery switch); pre-existing searches carry no key.
        from utils.window_anchor_domain import (
            validate_derived_anchor_domain as _wad_validate,
            validate_anchor_holdout_guard as _wad_validate_guard,
            anchor_domain_tag as _wad_tag,
            anchor_domain_search_check as _wad_search_check,
            WindowAnchorDomainError as _WADError)
        _s1_anchor_derived = _wad_validate(derived_anchor_domain, where="optimize_window")
        _s1_anchor_guard = _wad_validate_guard(anchor_holdout_guard, _s1_anchor_derived,
                                               where="optimize_window")
        _s1_anchor_tag = _wad_tag(_s1_anchor_derived, _s1_anchor_guard)
        # Bound HERE, at function level, before any branch: every later read is
        # `_wad_domain is not None`, so no path can reach it unbound (lead point 1).
        _wad_domain = None
        if _s1_anchor_derived:
            _wad_why = []
            if not getattr(self, 'use_range_miner', False):
                _wad_why.append("only the RANGE-MINER route validates the derived domain "
                                "end to end (ZMQ/legacy jobs clamp at sieve_filter.py:184; "
                                "PWC is an owner question)")
            if strategy_name != 'bayesian':
                _wad_why.append(f"strategy {strategy_name!r} does not use the Optuna objective")
            if int(n_parallel) != 1:
                _wad_why.append(f"n_parallel={n_parallel}: the NP2 objective is a second "
                                f"sampling site and is not migrated")
            if resume_checkpoint:
                _wad_why.append("resume_checkpoint: the D6.2 run context does not carry the "
                                "anchor-domain arm")
            if _wad_why:
                raise _WADError("--derived-anchor-domain refused before any study or "
                                "dispatch: " + "; ".join(_wad_why))
        if _s1_search_ctx is not None:
            _wad_search_check(_s1_search_ctx["record"].search_space or {}, _s1_anchor_tag,
                              _s1_search_ctx["record"].search_id)
        _checkpoint_selector = resume_checkpoint
        resume_checkpoint = _select_checkpoint_run_id(_checkpoint_selector)
        if resume_checkpoint and resume_study:
            _resume_dir = _resolve_checkpoint_dir(_flush_checkpoint_root(), resume_checkpoint)
            if (resume_checkpoint != _checkpoint_selector
                    and Path(_resume_dir, _CHECKPOINT_COMPLETE).exists()):
                raise CheckpointResumeError(
                    f"checkpoint {resume_checkpoint!r} finished while selecting "
                    f"label {_checkpoint_selector!r}")
        _step1_budget_preflight(resume_study=resume_study, study_name=study_name,
                                max_iterations=max_iterations)
        _s1_chunk = Step1ChunkState(_s1_search_ctx, prng_base, test_both_modes,
                                    seed_start, seed_count, max_iterations, None)
        _s1_chunk.skip_delivery_on = _s1_skip_delivery_on
        # [s935a B2] the offered session sets are part of the study's identity (None: all of them)
        _s1_chunk.session_tag = list(session_index_range) if session_index_range else None
        _s1_chunk.anchor_domain_tag = _s1_anchor_tag      # [WINDOW-ANCHOR BRIEF II]
        # [STEP1 CHEAP SCREEN] validated here, before any study or dispatch. Default: nothing
        # is set, and the scorer below is BidirectionalCountScorer() as before.
        from utils.step1_screen import (validate_step1_objective as _s1o_validate,
                                        load_screen_config as _s1o_load,
                                        Step1ScreenError as _S1SErr)
        _s1_objective = _s1o_validate(step1_objective, where="optimize_window")
        _s1_screen_plan = None
        _s1_screen_cfg = None
        if _s1_objective != 'bidirectional_count':
            if not (_s1_anchor_derived and _s1_anchor_guard):
                raise _S1SErr(f"step1_objective={_s1_objective!r} needs derived_anchor_domain "
                              f"and anchor_holdout_guard; refused before any study or dispatch")
            _s1_screen_cfg, _ = _s1o_load(screen_config)
        elif screen_config:
            raise _S1SErr("screen_config given with step1_objective='bidirectional_count' "
                          "(refused rather than ignored)")
        # [STEP1 SAMPLER] validated here, before any study or dispatch. Default: nothing is
        # set, and the strategy's inner entrypoint stays the OptunaBayesianSearch it built.
        from utils.step1_sampler import (validate_step1_sampler as _s1s_validate,
                                         step1_sampler_refusals as _s1s_why_fn,
                                         build_sampler_entrypoint as _s1s_build,
                                         sampler_run_record as _s1s_run_record,
                                         Step1SamplerError as _S1SamErr)
        _s1_sampler = _s1s_validate(step1_sampler, step1_sampler_seed, where="optimize_window")
        _s1s_why = _s1s_why_fn(_s1_sampler, step1_objective=_s1_objective,
                               strategy_name=strategy_name, resume_study=resume_study,
                               step1_search_id=step1_search_id)
        if _s1s_why:
            raise _S1SamErr(f"step1_sampler={_s1_sampler!r} refused before any study or "
                            f"dispatch: " + "; ".join(_s1s_why))
        # S115 M1/M4: Partition map (IPs from distributed_config.json)
        # P0: localhost+192.168.3.120 (10 GPUs, ~141 TFLOPS)
        # P1: 192.168.3.154+192.168.3.162 (16 GPUs, ~142 TFLOPS)
        # M5: imbalance documented — TFLOPS near-equal; logged per trial
        _PARALLEL_PARTITIONS = {
            0: ['localhost', '192.168.3.120'],
            1: ['192.168.3.154', '192.168.3.162'],
        }
        _partition_coordinators = {}

        def _get_partition_coordinator(idx):
            if idx not in _partition_coordinators:
                from coordinator import MultiGPUCoordinator as _MCC
                coord = _MCC(
                    config_file=getattr(self, 'config_file', 'distributed_config.json'),
                    node_allowlist=_PARALLEL_PARTITIONS[idx % len(_PARALLEL_PARTITIONS)],
                    seed_cap_nvidia=5_000_000,
                    seed_cap_amd=2_000_000,
                )
                coord.load_configuration()
                coord.create_gpu_workers()
                _partition_coordinators[idx] = coord
                print(f"   🔀 Partition {idx} coordinator ready: {_PARALLEL_PARTITIONS[idx % len(_PARALLEL_PARTITIONS)]}")
            return _partition_coordinators[idx]

        def _shutdown_partition_coordinators():
            for c in _partition_coordinators.values():
                try: c.ssh_pool.cleanup_all()
                except Exception: pass
            _partition_coordinators.clear()

        # ====================================================================
        # S125 Bug B fix: multiprocessing dispatcher for n_parallel > 1
        # Each Process owns one partition and its own isolated CUDA/ROCm context.
        # Both share the same SQLite Optuna DB via RDBStorage(timeout=20s).
        # Replaces the broken n_jobs=N threading approach (shared CUDA context).
        # ====================================================================
        _step1_run_id = "" if resume_checkpoint else new_step1_run_id()
        if n_parallel > 1 and not resume_checkpoint:
            # [B123 d4, row B166; owner 2026-12-18 21:45 O2] the fresh folder is known here
            # (B160's id), so the lock is taken BEFORE the partition phase: before the shared
            # study, the [NP2-KILL] fleet step and the fork. The partition children are forked
            # after it and hold nothing (the at-fork hook closes their copy of the lock's
            # fd; utils/checkpoint_folder_lock.py).
            # `_prepare_checkpoint_run_context` takes the same folder again below (same fd).
            # Resume with n_parallel > 1 is refused at the top of this method.
            _np2_fresh_id = _fresh_checkpoint_run_id(_step1_run_id, _checkpoint_selector)
            _take_checkpoint_folder_lock(
                _resolve_checkpoint_dir(_flush_checkpoint_root(), _np2_fresh_id),
                run_id=_np2_fresh_id, role="fresh-before-partitions")
        if n_parallel > 1:
            # [U-34 (b)] with the switch on, Allocation.open() refuses n_parallel > 1
            # (v6 8.2) and raises here; with it off this returns None and does nothing.
            _u34_open_allocation(self, n_parallel)
            import multiprocessing as _mp
            import time as _mptime

            # [S140b-NP2] Build warm_start_params from DB
            # Read directly — trial_history_context not in optimize_window scope
            _warm_start_params = None
            try:
                from database_system import DistributedPRNGDatabase as _DBNP2
                _db_np2 = _DBNP2()
                _best_np2 = _db_np2.get_best_step1_params(prng_base, limit=1)
                if _best_np2:
                    _bp_np2 = _best_np2[0]
                    if all(_bp_np2.get(k) is not None for k in
                           ['window_size','offset','skip_min','skip_max',
                            'forward_threshold','reverse_threshold']):
                        _warm_start_params = {
                            'window_size':       int(_bp_np2['window_size']),
                            'offset':            int(_bp_np2['offset']),
                            'skip_min':          int(_bp_np2['skip_min']),
                            'skip_max':          int(_bp_np2['skip_max']),
                            'forward_threshold': float(_bp_np2['forward_threshold']),
                            'reverse_threshold': float(_bp_np2['reverse_threshold']),
                        }
            except Exception as _e_np2:
                print(f'   [n_parallel] warm_start DB lookup failed: {_e_np2}')

            def _partition_worker(partition_idx, allowlist, config_file_w,
                                   dataset_path_w, seed_start_w, seed_count_w,
                                   prng_base_w, test_both_modes_w,
                                   storage_url, study_name_w, trials_for_worker,
                                   result_queue, temp_file,
                                   warm_start_params=None,        # [S140b-NP2]
                                   use_persistent_workers_w=False,  # [S163-KARG-FIX1] hop 3
                                   pwc_transport_w='tcp',           # [S163-KARG-FIX1] hop 3
                                   pwc_min_workers_w=1,             # [S163-KARG-FIX1] hop 3 — permissive for partition
                                   worker_pool_size_w=8,            # [S163-KARG-FIX1] hop 3
                                   seed_cap_nvidia_w=5_000_000,     # [S163-KARG-FIX1] hop 3
                                   seed_cap_amd_w=2_000_000,        # [S163-KARG-FIX1] hop 3
                                   pwc_host_w='0.0.0.0',           # [S163-KARG-FIX1] hop 3
                                   pwc_port_w=5600):               # [S163-KARG-FIX1] hop 3
                # Runs in a separate process; has its own CUDA context.
                import sys as _sys
                _sys.path.insert(0, '/home/michael/distributed_prng_analysis')  # S137: hardcoded, fork-safe
                try:
                    from coordinator import MultiGPUCoordinator as _WMCC
                    from window_optimizer_integration_final import run_bidirectional_test as _wbt
                    # [S172 THRESHOLD-REPAIR R2] same canonical resolver the
                    # single-process route uses — this worker is a separate
                    # process and re-imports the module, so there is exactly one
                    # implementation, not a partition-local copy.
                    from window_optimizer_integration_final import (
                        resolve_directional_threshold as _resolve_dt,
                    )
                    from window_optimizer import (
                        WindowConfig, SearchBounds, BidirectionalCountScorer,
                    )
                    import optuna as _opt2

                    _opt2.logging.set_verbosity(_opt2.logging.WARNING)

                    # [S163-KARG-FIX1] Isolated coordinator — inherit parent runtime flags.
                    # Constructor only accepts config_file, node_allowlist, seed_caps.
                    # Transport/runtime flags set as attributes after construction (TB ruling).
                    _wcoord = _WMCC(
                        config_file=config_file_w,
                        node_allowlist=allowlist,
                        seed_cap_nvidia=seed_cap_nvidia_w,  # inherit from parent (not hardcoded)
                        seed_cap_amd=seed_cap_amd_w,        # inherit from parent (not hardcoded)
                    )
                    # Hops 3→4: set transport/runtime attributes post-construction
                    _wcoord.use_persistent_workers = use_persistent_workers_w
                    _wcoord.pwc_transport          = pwc_transport_w
                    _wcoord.pwc_min_workers        = pwc_min_workers_w
                    _wcoord.worker_pool_size       = worker_pool_size_w
                    _wcoord.pwc_host               = pwc_host_w
                    _wcoord.pwc_port               = pwc_port_w
                    _wcoord.load_configuration()
                    _wcoord.create_gpu_workers()

                    _local_acc = {'forward': [], 'reverse': [], 'bidirectional': []}
                    _local_bounds = SearchBounds.from_config()
                    # [ITEM 6 LANE C, Step 0 switch b] the ceiling just before Rule A
                    _rule_a_pre_max_w = _local_bounds.max_window_size

                    # S139B: Apply TRSE Rule A in partition worker path
                    # Mirrors OptunaBayesianSearch.search() lines 380-406
                    # Passive: no-op if context absent, stale, or confidence low
                    try:
                        # [Step 0 repair 2026-11-28, F2] the one shared loader prints
                        # this path's own messages (log_prefix) for no context, a bad
                        # read and an old version, and refuses a context of another
                        # dataset. The version test below is kept as a guard.
                        from trse_context_io import load_accepted_context as _trse_load_ctx
                        _trse_path = trse_context_file if trse_context_file else 'trse_context.json'
                        _trse_ctx = _trse_load_ctx(_trse_path, log_prefix=f"[TRSE][P{partition_idx}]")
                        if _trse_ctx is not None:
                            _trse_ver = _trse_ctx.get('trse_version', '0.0.0')
                            _vmaj, _vmin = int(_trse_ver.split('.')[0]), int(_trse_ver.split('.')[1])
                            if (_vmaj, _vmin) >= (1, 15):
                                _regime_type   = _trse_ctx.get('regime_type', 'unknown')
                                _type_conf     = _trse_ctx.get('regime_type_confidence', 0.0)
                                _regime_stable = _trse_ctx.get('regime_stable', False)
                                _w3_w8_ratio   = _trse_ctx.get('w3_w8_ratio', None)
                                print(f"\n[TRSE][P{partition_idx}] Context loaded — "
                                      f"regime_type={_regime_type} "
                                      f"type_conf={_type_conf:.3f} "
                                      f"stable={_regime_stable} "
                                      f"w3_w8_ratio={_w3_w8_ratio}")
                                if (_regime_type == 'short_persistence'
                                        and _type_conf >= 0.70
                                        and _regime_stable):
                                    _old_max = _local_bounds.max_window_size
                                    _new_max = max(_local_bounds.min_window_size + 1,
                                                   min(32, _local_bounds.max_window_size))
                                    _local_bounds.max_window_size = _new_max
                                    print(f"[TRSE][P{partition_idx}] Rule A ACTIVE: "
                                          f"short_persistence (conf={_type_conf:.3f}) → "
                                          f"window_size ceiling {_old_max} → {_new_max}")
                                else:
                                    print(f"[TRSE][P{partition_idx}] Rule A SKIPPED: "
                                          f"type={_regime_type} conf={_type_conf:.3f} "
                                          f"stable={_regime_stable}")
                            else:
                                print(f"[TRSE][P{partition_idx}] Context version "
                                      f"{_trse_ver} < 1.15 — skipping bounds narrowing")
                    except Exception as _trse_e:
                        print(f"[TRSE][P{partition_idx}] Context load failed "
                              f"(non-fatal): {_trse_e}")

                    _tctr = {'n': 0}
                    # [ITEM 6 LANE C, Step 0 switch b] off only: put back the ceiling Rule A
                    # set above (its text is unchanged); `rule_a_cap` is optimize_window's
                    # validated setting (this worker is a fork child of that call)
                    if rule_a_cap == 'off':
                        from utils.rule_a_cap import lift_rule_a_cap as _rac_lift_w
                        _rac_lift_w(_local_bounds, _rule_a_pre_max_w,
                                    f"[TRSE][P{partition_idx}]")

                    def _local_test(cfg, optuna_trial=None):
                        _tctr['n'] += 1
                        return _wbt(
                            coordinator=_wcoord,
                            config=cfg,
                            dataset_path=dataset_path_w,
                            seed_start=seed_start_w,
                            seed_count=seed_count_w,
                            prng_base=prng_base_w,
                            test_both_modes=test_both_modes_w,
                            # [S172 THRESHOLD-REPAIR R2] Route B (--n-parallel > 1).
                            # These two lines used to read
                            # `_local_bounds.default_forward_threshold` /
                            # `default_reverse_threshold`, explicitly discarding the
                            # sampled values that _worker_obj had just put on `cfg`
                            # (:1835-1841 below, in scope, on the adjacent line).
                            # 3fdf434 never covered this route. Same single authority
                            # as Route A.
                            forward_threshold=_resolve_dt(
                                cfg, 'forward', None,
                                _local_bounds.default_forward_threshold),
                            reverse_threshold=_resolve_dt(
                                cfg, 'reverse', None,
                                _local_bounds.default_reverse_threshold),
                            trial_number=_tctr['n'],
                            accumulator=_local_acc,
                            optuna_trial=optuna_trial,
                        )

                    _local_bounds.session_index_range = (       # [s935a B2] the offered sets
                        _s1_chunk.session_tag and tuple(_s1_chunk.session_tag))
                    _pstorage = _opt2.storages.RDBStorage(
                        url=storage_url,
                        engine_kwargs={"connect_args": {"timeout": 20}}
                    )
                    _pstudy = _opt2.load_study(
                        study_name=study_name_w,
                        storage=_pstorage,
                    )

                    def _worker_obj(trial):
                        ws  = trial.suggest_int('window_size',
                                                _local_bounds.min_window_size,
                                                _local_bounds.max_window_size)
                        off = trial.suggest_int('offset',
                                                _local_bounds.min_offset,
                                                _local_bounds.max_offset)
                        si  = trial.suggest_int('session_idx',      # [s935a B2]
                                                *_local_bounds.session_indices())
                        skn = trial.suggest_int('skip_min',
                                                _local_bounds.min_skip_min,
                                                _local_bounds.max_skip_min)
                        skx = trial.suggest_int('skip_max',
                                                max(skn, _local_bounds.min_skip_max),
                                                _local_bounds.max_skip_max)
                        ft  = trial.suggest_float('forward_threshold',
                                                  _local_bounds.min_forward_threshold,
                                                  _local_bounds.max_forward_threshold)
                        rt  = trial.suggest_float('reverse_threshold',
                                                  _local_bounds.min_reverse_threshold,
                                                  _local_bounds.max_reverse_threshold)
                        cfg = WindowConfig(
                            window_size=ws, offset=off,
                            sessions=_local_bounds.offered_session(si),   # [s935a B2]
                            skip_min=skn, skip_max=skx,
                            forward_threshold=round(ft, 2),
                            reverse_threshold=round(rt, 2),
                        )
                        trial.set_user_attr(_PARTITION_HISTORY_ATTR, {
                            "run_id": _step1_run_id,
                            "prng_type": prng_base_w,
                            "seed_range_start": seed_start_w,
                            "seed_range_end": seed_start_w + seed_count_w - 1,
                            "time_of_day": ",".join(cfg.sessions),
                        })
                        result = _local_test(cfg, optuna_trial=trial)
                        result.iteration = trial.number
                        score = float(result.bidirectional_count)
                        trial.set_user_attr("result_dict", result.to_dict())
                        print(f"   [P{partition_idx}] Trial {trial.number}: "
                              f"{cfg.description()} score={score:.0f}")
                        # [S142-C] _worker_obj trial history writes removed per TB ruling.
                        # Canonical step1_trial_history is written by backfill from
                        # the shared Optuna study after all partition workers complete.
                        return score

                    _pstudy.optimize(_worker_obj, n_trials=trials_for_worker, n_jobs=1)

                    # S138: Write accumulator to temp file (avoids 2.4GB pipe deadlock)
                    import json as _json
                    with open(temp_file, 'w') as _tf:
                        _json.dump(_local_acc, _tf)
                    result_queue.put({
                        'partition': partition_idx,
                        'status': 'ok',
                        'temp_file': temp_file,
                    })
                except Exception:
                    import traceback as _tb
                    result_queue.put({
                        'partition': partition_idx,
                        'status': 'error',
                        'error': _tb.format_exc(),
                    })

            # ----------------------------------------------------------------
            # Determine shared Optuna study name + storage URL
            # ----------------------------------------------------------------
            # [STEP1 SAMPLER] fix pass 2 (Beta R1 Q1): this route's workers are TPE. A named
            # study carrying a sampler identity (the random control) is refused before any
            # trial; automatic selection skips such studies. Reads only. Fix pass 4 (attack
            # s92x #3): a store that exists but cannot be read (locked, damaged) is never handed
            # to the workers as legacy: named, refused before any worker starts; automatic,
            # refused as well since 2026-12-29 (owner): utils/step1_sampler.default_resume_pick.
            from utils.step1_sampler import (default_resume_pick as _s1s_mp_pick, driver_error as _s1s_mp_why,
                                             Step1SamplerError as _s1s_mp_err)
            _s1s_mp_url = (lambda _n: "sqlite:////home/michael/distributed_prng_analysis/"
                                      f"optuna_studies/{_n}.db")
            if resume_study and study_name:
                _mp_study_name = _s1s_mp_pick(study_name, (), _s1s_mp_url)
                _mp_storage_url = (
                    "sqlite:////home/michael/distributed_prng_analysis/"
                    f"optuna_studies/{_mp_study_name}.db"
                )
                print(f"   [n_parallel] Workers RESUME study: {_mp_study_name}")
            elif resume_study:
                try:
                    _mp_names = os.listdir("optuna_studies")  # [Beta R3 Q1] read once: glob answers [] for a failed read
                except FileNotFoundError:
                    _mp_names = []
                except OSError as _e:  # [s992a] said as with one worker
                    raise _s1s_mp_err("automatic resume refused before any worker starts: the folder optuna_studies "
                                      f"could not be read ({_s1s_mp_why(_e)}); no other study is taken or opened in "
                                      "its place; nothing was written to a study") from _e
                _mp_dbs = sorted(
                    [f"optuna_studies/{_n}" for _n in _mp_names if _n.startswith("window_opt_") and _n.endswith(".db")],
                    key=os.path.getmtime, reverse=True
                )
                _s1s_mp_first = _s1s_mp_pick("", [
                    os.path.splitext(os.path.basename(_d))[0] for _d in _mp_dbs], _s1s_mp_url)
                _mp_dbs = [_d for _d in _mp_dbs if _s1s_mp_first is not None and
                           os.path.splitext(os.path.basename(_d))[0] == _s1s_mp_first]
                if _mp_dbs:
                    _mp_study_name = os.path.splitext(os.path.basename(_mp_dbs[0]))[0]
                    _mp_storage_url = (
                        "sqlite:////home/michael/distributed_prng_analysis/"
                        f"optuna_studies/{_mp_study_name}.db"
                    )
                    print(f"   [n_parallel] Workers RESUME most recent: {_mp_study_name}")
                else:
                    _mp_study_name = f"window_opt_{int(_mptime.time())}"
                    # [STEP1 SAMPLER] fix pass 5 (Beta X-RANDOM-SCREEN R2 Q1): selection above
                    # may have skipped a store (tagged, unreadable) that has this very name (the
                    # same second); the fallback never takes an existing store's name. With no
                    # clash the name is exactly the one above, as at f66b534.
                    _s1s_mp_base, _s1s_mp_k = _mp_study_name, 0
                    while os.path.exists(f"optuna_studies/{_mp_study_name}.db"):
                        _s1s_mp_k += 1
                        _mp_study_name = f"{_s1s_mp_base}_{_s1s_mp_k}"
                    _mp_storage_url = (
                        "sqlite:////home/michael/distributed_prng_analysis/"
                        f"optuna_studies/{_mp_study_name}.db"
                    )
                    print(f"   [n_parallel] No DB found -- fresh: {_mp_study_name}")
            else:
                _mp_study_name = f"window_opt_{int(_mptime.time())}"
                _mp_storage_url = (
                    "sqlite:////home/michael/distributed_prng_analysis/"
                    f"optuna_studies/{_mp_study_name}.db"
                )
                print(f"   [n_parallel] Fresh study: {_mp_study_name}")

            # Create study + warm-start if fresh
            if not os.path.exists(f"optuna_studies/{_mp_study_name}.db"):
                import optuna as _osetup
                import warnings as _ws2
                from optuna.samplers import TPESampler as _TPS
                _setup_storage = _osetup.storages.RDBStorage(
                    url=_mp_storage_url,
                    engine_kwargs={"connect_args": {"timeout": 20}}
                )
                with _ws2.catch_warnings():
                    _ws2.filterwarnings('ignore', message='.*multivariate.*')
                    _setup_sampler = _TPS(n_startup_trials=3, multivariate=True)
                _setup_study = _osetup.create_study(
                    study_name=_mp_study_name,
                    storage=_setup_storage,
                    direction='maximize',
                    sampler=_setup_sampler,
                    load_if_exists=True,
                )
                _session_options_study_check(_setup_study, _s1_chunk.session_tag,   # [s935a B2]
                                             len(_setup_study.trials))
                if len(_setup_study.trials) == 0:
                    # [S140b-NP2] Dynamic warm-start with fallback
                    _ws_trial = dict(_warm_start_params) if _warm_start_params else {}
                    if _ws_trial:
                        _setup_study.enqueue_trial(_ws_trial)
                        print(
                            f"   [n_parallel] Warm-start enqueued "
                            f"(W{_ws_trial.get('window_size')}_"
                            f"O{_ws_trial.get('offset')}_"
                            f"S{_ws_trial.get('skip_min')}-"
                            f"{_ws_trial.get('skip_max')})"  # [S140b-NP2]
                        )
                    else:
                        _setup_study.enqueue_trial({
                            'window_size': 8, 'offset': 43,
                            'skip_min': 5, 'skip_max': 56,
                            'forward_threshold': 0.49, 'reverse_threshold': 0.49
                        })
                        print("   [n_parallel] Warm-start fallback enqueued (W8_O43_S5-56)")
                print(f"   [n_parallel] Study ready: {_mp_study_name} "
                      f"({len(_setup_study.trials)} trials)")

            # ----------------------------------------------------------------
            # Divide trials and launch worker processes
            # ----------------------------------------------------------------
            # S137: Initialize accumulator, bounds, optimizer so they exist in n_parallel path
            # [S166-ACCUM] forward/reverse are now counts not lists
            survivor_accumulator = {'forward_count': 0, 'reverse_count': 0, 'bidirectional': []}
            bounds = SearchBounds.from_config()      # S137-D: needed for session_options after best trial
            optimizer = WindowOptimizer(self, dataset_path)  # S137-E: needed for save_results

            # [s120a option i] max_iterations is the trials this run ADDS (S138B's old
            # `max_iterations - _existing_complete` ceiling read the retired per-run budget
            # meaning). The existing count is still queried for the record, never subtracted.
            try:
                import optuna as _ocount
                _count_storage = _ocount.storages.RDBStorage(
                    url=_mp_storage_url,
                    engine_kwargs={"connect_args": {"timeout": 20}}
                )
                _count_study = _ocount.load_study(
                    study_name=_mp_study_name,
                    storage=_count_storage,
                )
                _existing_complete = len([
                    t for t in _count_study.trials
                    if t.state == _ocount.trial.TrialState.COMPLETE
                ])
                print(f"   [n_parallel] Existing complete trials: {_existing_complete}")
            except Exception as _ce:
                print(f"   [n_parallel] Could not query existing trials: {_ce} -- assuming 0")
                _existing_complete = 0

            _remaining_trials = int(max_iterations)   # [s120a option i] trials this run adds
            print(f"   [n_parallel] Trial attempts this run adds: up to {_remaining_trials} "
                  f"(study already holds {_existing_complete} COMPLETE; projected "
                  f"COMPLETE after: at most {_existing_complete + _remaining_trials}, "
                  f"only if every attempt completes)")

            if _remaining_trials == 0:
                # S8 refuses N <= 0 upstream, before this branch; kept as a wall.
                print(f"   [n_parallel] No trials to add -- skipping workers")
                _trials_per_worker = [0] * n_parallel
            else:
                _trials_per_worker = [_remaining_trials // n_parallel] * n_parallel
                for _ri in range(_remaining_trials % n_parallel):
                    _trials_per_worker[_ri] += 1

            if _remaining_trials == 0:
                print(f"\n   [n_parallel] No workers launched — no trials to add")
            else:
                print(f"\n{'='*60}")
                print(f"LAUNCHING {n_parallel} PARTITION WORKERS (multiprocessing.Process)")
                for _pi in range(n_parallel):
                    print(f"   P{_pi}: {_PARALLEL_PARTITIONS[_pi]}  -> {_trials_per_worker[_pi]} trials")
                print(f"   Study: {_mp_study_name}")
            print(f"{'='*60}\n")

            try:
                _mp.set_start_method('fork', force=True)  # S137: fork avoids pickle on local fn
            except RuntimeError:
                pass  # already set in this process

            # [S163-KARG-KILL] Kill all stale pwc_worker_service processes on ALL rigs
            # BEFORE forking partition processes. Without this, stale workers from prior
            # runs reconnect to whichever TCP port comes up first, causing cross-partition
            # contamination (P1's workers connecting to P0's port 5600).
            # Must be done in parent before fork — each partition's S156 only sees its own nodes.
            print(f"\n[NP2-KILL] Killing stale pwc_worker_service on all AMD rigs before fork...")
            import subprocess as _pre_kill_sp
            _all_rig_ips = ['192.168.3.120', '192.168.3.154', '192.168.3.162']
            for _rig_ip in _all_rig_ips:
                try:
                    _pre_kill_sp.run(
                        ['ssh', '-q', '-o', 'StrictHostKeyChecking=no',
                         f'michael@{_rig_ip}',
                         'pkill -9 -f pwc_worker_service 2>/dev/null; echo ok'],
                        capture_output=True, timeout=10
                    )
                    print(f"   [NP2-KILL] {_rig_ip}: stale workers killed")
                except Exception as _kill_e:
                    print(f"   [NP2-KILL] {_rig_ip}: kill failed (non-fatal): {_kill_e}")
            import time as _pre_kill_time
            _pre_kill_time.sleep(2)  # allow processes to die before fork
            print(f"[NP2-KILL] Pre-fork cleanup complete")

            # [S163-KARG-PORT] Kill any zombie processes holding TCP ports 5600-5601
            # kill -9 does not close sockets immediately — zombies hold ports across runs
            import subprocess as _port_kill_sp
            for _port in range(5600, 5600 + n_parallel):
                try:
                    _fuser = _port_kill_sp.run(
                        ['fuser', '-k', f'{_port}/tcp'],
                        capture_output=True, timeout=5
                    )
                    print(f"   [NP2-PORT] fuser -k {_port}/tcp: done")
                except Exception as _pe:
                    pass  # fuser may not be installed — non-fatal
            import time as _port_wait
            _port_wait.sleep(1)  # allow sockets to release
            print(f"[NP2-PORT] Port cleanup complete\n")

            _rq = _mp.Queue()
            _procs = []
            for _pi in range(n_parallel):
                # [S163-KARG-FIX1] Hops 1→2: capture parent transport flags before fork.
                # Port is distinct per partition: P0=5600, P1=5601 (TB-approved scheme).
                _pwc_port_base = getattr(self, 'pwc_port', 5600)
                _proc = _mp.Process(
                    target=_partition_worker,
                    args=(
                        _pi,
                        _PARALLEL_PARTITIONS[_pi],
                        getattr(self, 'config_file', 'distributed_config.json'),
                        dataset_path, seed_start, seed_count,
                        prng_base, test_both_modes,
                        _mp_storage_url, _mp_study_name,
                        _trials_per_worker[_pi],
                        _rq,
                        f'/tmp/partition_{_pi}_survivors_{_step1_run_id}.json',
                        _warm_start_params,                              # [S140b-NP2]
                        getattr(self, 'use_persistent_workers', False),  # [S163-KARG-FIX1] hop 2
                        getattr(self, 'pwc_transport', 'tcp'),           # [S163-KARG-FIX1] hop 2
                        1,                                               # pwc_min_workers — permissive for partition
                        getattr(self, 'worker_pool_size', 8),            # [S163-KARG-FIX1] hop 2
                        getattr(self, 'seed_cap_nvidia', 5_000_000),     # [S163-KARG-FIX1] hop 2
                        getattr(self, 'seed_cap_amd', 2_000_000),        # [S163-KARG-FIX1] hop 2
                        getattr(self, 'pwc_host', '0.0.0.0'),           # [S163-KARG-FIX1] hop 2
                        _pwc_port_base + _pi,                           # [S163-KARG-FIX1] hop 2 — P0=5600, P1=5601
                    ),
                    daemon=False,
                )
                _proc.start()
                _procs.append(_proc)
                print(f"   Started Process-{_pi} (pid={_proc.pid}) -> {_PARALLEL_PARTITIONS[_pi]}")

            # Collect status from queue (lightweight — no accumulator payload)
            _collected = 0
            _partition_status = {}
            while _collected < n_parallel:
                try:
                    _res = _rq.get(timeout=7200)
                    _pi = _res['partition']
                    _partition_status[_pi] = _res
                    if _res['status'] == 'ok':
                        print(f"\n   Process-{_pi} signaled OK (survivors in temp file)")
                    else:
                        print(f"\n   Process-{_pi} ERROR:")
                        print(_res.get('error', 'unknown error'))
                    _collected += 1
                except Exception as _qe:
                    print(f"   Queue timeout/error: {_qe}")
                    break

            for _proc in _procs:
                _proc.join(timeout=60)
                if _proc.is_alive():
                    print(f"   Process {_proc.pid} still alive -- terminating")
                    _proc.terminate()

            # S138: Read temp files and merge survivors into accumulator
            import json as _json2
            import os as _os2
            for _pi in range(n_parallel):
                _tf_path = f'/tmp/partition_{_pi}_survivors_{_step1_run_id}.json'
                if _os2.path.exists(_tf_path):
                    print(f"   Process-{_pi} complete -- merging survivors from temp file")
                    try:
                        with open(_tf_path, 'r') as _tf:
                            _res_acc = _json2.load(_tf)
                        for _k in ('forward', 'reverse', 'bidirectional'):
                            survivor_accumulator[_k].extend(_res_acc.get(_k, []))
                        print(f"      Merged: fwd={len(_res_acc.get('forward',[]))} "                              f"rev={len(_res_acc.get('reverse',[]))} "                              f"bid={len(_res_acc.get('bidirectional',[]))}")
                        _os2.remove(_tf_path)
                    except Exception as _tfe:
                        print(f"   ⚠️  Failed to read temp file {_tf_path}: {_tfe}")
                else:
                    print(f"   ⚠️  Process-{_pi} temp file missing: {_tf_path}")

            print(f"\n   All partition workers complete.")
            print(f"      Forward:       {survivor_accumulator.get('forward_count', 0)} (count only)")
            print(f"      Reverse:       {survivor_accumulator.get('reverse_count', 0)} (count only)")
            print(f"      Bidirectional: {len(survivor_accumulator['bidirectional'])}")

            # Load best result from study for results dict
            import optuna as _ofin
            _fin_storage = _ofin.storages.RDBStorage(
                url=_mp_storage_url,
                engine_kwargs={"connect_args": {"timeout": 20}}
            )
            _fin_study = _ofin.load_study(
                study_name=_mp_study_name, storage=_fin_storage
            )
            _best_t = _fin_study.best_trial
            print(f"\n   Best trial: #{_best_t.number}  score={_best_t.value:.1f}")

            from window_optimizer import WindowConfig as _WC2
            _bp = _best_t.params
            _si_list = (bounds.session_options
                        if hasattr(bounds, 'session_options')
                        else [['midday'], ['evening']])
            _best_cfg2 = _WC2(
                window_size=_bp['window_size'],
                offset=_bp['offset'],
                sessions=_si_list[_bp.get('session_idx', 0)],
                skip_min=_bp['skip_min'],
                skip_max=_bp['skip_max'],
                forward_threshold=round(_bp.get('forward_threshold', 0.49), 2),
                reverse_threshold=round(_bp.get('reverse_threshold', 0.49), 2),
            )
            results = {
                'strategy': 'optuna_bayesian_parallel',
                'best_config': _best_cfg2.to_dict(),
                'best_result': {
                    'config': _best_cfg2.to_dict(),
                    'bidirectional_count': int(_best_t.value or 0),
                    'forward_count': 0,
                    'reverse_count': 0,
                },
                'best_score': _best_t.value or 0,
                'all_results': [],
                'iterations': len(_fin_study.trials),
                'optuna_study': {
                    'best_trial': _best_t.number,
                    'best_value': _best_t.value,
                    'best_params': _best_t.params,
                }
            }
            if rule_a_cap == 'off':   # [ITEM 6 LANE C] recorded only when off
                from utils.rule_a_cap import run_record as _rac_record
                results['rule_a_cap'] = _rac_record('partition')
            optimizer.save_results(results, output_file)

            # [S142-B] Replaying tagged trials also recovers history if an
            # earlier parent stopped before backfilling this study.
            print(f"\n   [TRIAL_HISTORY] Backfilling from shared study ({len(_fin_study.trials)} trials)...")
            try:
                from database_system import DistributedPRNGDatabase as _DBFILL
                _fill_written, _fill_skipped = _backfill_partition_trial_history(
                    _DBFILL(), _fin_study)
                print(f"   [TRIAL_HISTORY] Backfill complete: "
                      f"{_fill_written} submitted, {_fill_skipped} skipped (incomplete or unbound)")
            except Exception as _fill_e:
                print(f"   [TRIAL_HISTORY] Backfill failed (non-fatal): {_fill_e}")

            # Falls through to the dedup+save survivor block below
            # (that block reads survivor_accumulator directly, not 'results')
            print(f"\n[NP2] EXIT NP2 PATH — entering shared dedup+save survivor block")

        # [S142-B] NP2 terminal flag — prevents single-process search from running
        _np2_complete = n_parallel > 1  # True when NP2 block ran above

        print(f"\n{'='*80}")
        print(f"WINDOW OPTIMIZATION WITH SURVIVOR ACCUMULATION")
        print(f"Dataset: {dataset_path}")
        print(f"PRNG: {prng_base}")
        if test_both_modes:
            print(f"Mode: TESTING BOTH CONSTANT AND VARIABLE SKIP")
        else:
            print(f"Mode: CONSTANT SKIP ONLY")
        print(f"Seed range: {seed_start:,} → {seed_start + seed_count:,}")
        print(f"Strategy: {strategy_name}")
        print(f"Max iterations: {max_iterations}")
        print(f"{'='*80}\n")

        # [S142-B] Skip single-process search when NP2 already ran
        if not _np2_complete:
            print(f"[SINGLE] ENTER SINGLE-PROCESS SEARCH PATH")
        else:
            print(f"[NP2] Single-process search path SKIPPED (n_parallel={n_parallel})")

        if not _np2_complete:
            survivor_accumulator = {
                'forward': [],
                'reverse': [],
                'bidirectional': []
            }

        # ════════════════════════════════════════════════════════════════════
        # [S172 Phase-5 D6.2] RUN CONTEXT + RESUME — before the first trial
        # ════════════════════════════════════════════════════════════════════
        # Resolved ONCE here and frozen, because everything below depends on it:
        # the three finalizer walls the flush runs, the `run_context_digest`
        # stamped into both members, and the cumulative canonical state the
        # finalizer is ultimately fed. Nothing here is re-derived mid-run.
        _skip_modes_d6_2 = (
            ('constant', 'variable')
            if (test_both_modes and not prng_base.endswith('_hybrid'))
            else ('constant',)
        )
        _d6_2_context, _d6_2_resume_record_ordinal_floor = \
            _prepare_checkpoint_run_context(
                dataset_path=dataset_path,
                prng_base=prng_base,
                skip_modes_executed=_skip_modes_d6_2,
                seed_start=int(seed_start),
                seed_count=int(seed_count),
                resume_checkpoint=resume_checkpoint,
                resume_study=resume_study,
                skip_delivery_on=_s1_skip_delivery_on,
                fresh_run_id=_step1_run_id,
                fresh_label=_checkpoint_selector if not resume_checkpoint else "",
                defer_resume_writes=bool(resume_checkpoint
                                         and checkpoint_step1_run_id(resume_checkpoint)),
            )
        _resumed_step1_run_id = (
            checkpoint_step1_run_id(_d6_2_context.run_id) if resume_checkpoint else None
        )
        if _resumed_step1_run_id:
            _step1_run_id = _resumed_step1_run_id
        _checkpoint_dir = (getattr(_d6_2_context, "checkpoint_dir", None)
                           if not _np2_complete else None)
        if not _resumed_step1_run_id:
            _install_flush_run_context(_d6_2_context)
        _s1_chunk.checkpoint_run_id = _d6_2_context.run_id   # [STEP1-SEARCH S8]
        # [B123 d4, O1] the folder whose lock the trial start and the publication check
        _d4_lock_dir = getattr(_d6_2_context, "checkpoint_dir", None)
        # [s414a, P1] the run's writes outside the folder (Optuna storage, the trial-end files,
        # the trial history, the row bindings) are guarded against it from here on
        from utils.checkpoint_folder_lock import set_run_folder as _d4_set_run_folder
        _d4_set_run_folder(_d4_lock_dir)
        # [B123 s326a, L-H] where this run binds its row numbers; a context without a folder (a
        # stand-in) leaves None: every binding then fails and the rows read unavailable
        _s1_chunk.checkpoint_dir = getattr(_d6_2_context, "checkpoint_dir", None)

        if not _np2_complete:
            optimizer = WindowOptimizer(self, dataset_path)
            # [SKIP-DELIVERY SWITCH] on: the bounds object checked at preflight is the one
            # the sampler uses; off: loaded exactly as before
            bounds = _s1_skip_bounds if _s1_skip_bounds is not None else SearchBounds.from_config()
            bounds.session_index_range = _s1_chunk.session_tag and tuple(_s1_chunk.session_tag)  # [s935a B2]
            # [S172 D6.2 §4.4] The record's `trial_number` comes from THIS
            # counter (see `test_config` below), not from `trial.number`. It is
            # a process-local RECORD ORDINAL, 1-based, that restarts at 1 every
            # fresh run, and it is the value that lands in the replay key
            # `(seed, trial_number, skip_mode)`. On a resume it therefore has to
            # CONTINUE above the recovered maximum rather than restart, or the
            # first new trial would collide with recovered trial 1 under a
            # different canonical content — the corruption §4.4 forbids
            # manufacturing.
            #
            # This is NOT "offsetting or rewriting an Optuna trial number": no
            # Optuna number is read, written or shifted here. It is the local
            # record ordinal resuming its own history instead of pretending the
            # recovered trials never happened, and it does not restore the
            # optimizer execution cursor (REV5 §0) — where the SEARCH is remains
            # entirely Optuna's.
            #
            # [BOUNDED REPAIR §1.3.2] THIS IS THE FLOOR'S ONLY CONSUMER. The
            # value is a RECORD ORDINAL, which is why it is named one: the old
            # name (`_resume_trial_floor`) asserted a relationship to Optuna
            # trial numbers that does not exist, and that false name is what
            # produced the off-by-one that rejected every normal resume. It is
            # never forwarded to the study body and never compared against
            # `trial.number`.
            # [s935a B1] and above every row number of the generation this run merges into (the
            # finalizer below takes the root's current generation): a run that adds to a cumulative
            # generation, fresh, by --resume-study or by a checkpoint, never repeats a row number
            from window_optimizer_bayesian import step1_generation_row_floor as _s1_gen_floor
            _s1_generation_floor = _s1_gen_floor(Path.cwd())
            trial_counter = {'count': int(_d6_2_resume_record_ordinal_floor or 0)}
            trial_counter['count'] = max(trial_counter['count'], _s1_generation_floor)
            if _s1_generation_floor:
                print(f"[s935a] the current generation's highest row number is "
                      f"{_s1_generation_floor}; this run numbers its rows from "
                      f"{trial_counter['count'] + 1}")
            if _d6_2_resume_record_ordinal_floor:
                print(f"[S172-D6.2-CHECKPOINT] record trial ordinal begins "
                      f"above the recovered namespace: next trial_number = "
                      f"{trial_counter['count'] + 1}")

        def test_config(config,
                        ss=seed_start, sc=seed_count,
                        ft=None, rt=None,
                        optuna_trial=None):  # S115 M2, [S172 THRESHOLD-REPAIR R1]
            # [S172 THRESHOLD-REPAIR R1] Route A (single-process, --n-parallel 1,
            # the default). `ft`/`rt` used to be BOUND AT DEF TIME to
            # bounds.default_forward_threshold / default_reverse_threshold, so the
            # sampled values riding on `config` were never read and every trial ran
            # at 0.30/0.30 while the study recorded the suggestion. Resolution now
            # happens at CALL time, config first — one authority, see
            # resolve_directional_threshold above. The caller
            # (window_optimizer.py:481-482) passes `config` positionally and needs
            # no change: the values are already on the object it hands over, and
            # adding a parallel ft/rt argument there would create a second
            # authority for the same quantity.
            ft = resolve_directional_threshold(config, 'forward', ft, bounds.default_forward_threshold)
            rt = resolve_directional_threshold(config, 'reverse', rt, bounds.default_reverse_threshold)
            # [B123 d4, O1] before this trial binds a row number, runs its sieve or flushes: the
            # run still holds its checkpoint folder, else it stops here (fail closed; not caught)
            if _d4_lock_dir:
                _verify_checkpoint_folder_lock(_d4_lock_dir, where="trial start")
            trial_counter['count'] += 1
            # S115 M1/M5: route to partition coordinator
            if optuna_trial is not None and n_parallel > 1:
                _part = optuna_trial.number % n_parallel
                _coord = _get_partition_coordinator(_part)
                print(f"   🔀 Trial {optuna_trial.number} → Partition {_part} ({_PARALLEL_PARTITIONS[_part]})")
            else:
                _coord = self
            # [STEP1-SEARCH S8/S9] chunk-open + study ownership before this trial's sieve.
            _s1_chunk.before_trial(optuna_trial)
            if optuna_trial is not None:   # [B123] row ordinal -> trial, with this run's settings
                from window_optimizer_bayesian import step1_run_record, step1_run_record_finished
                _b123_ordinal = trial_counter['count']
                # every route flushes before it returns, and a flush replaces this list by an
                # empty one: keep hold of the list this trial's rows are appended to
                _b123_rows = survivor_accumulator['bidirectional']
                _b123_record = _b123_store_run_record(
                    optuna_trial, _b123_ordinal, _s1_chunk, lambda: _b123_bind_row_number(
                        _s1_chunk, _b123_ordinal, optuna_trial) or step1_run_record(
                        config, record_trial_number=_b123_ordinal, seed_start=ss,
                        seed_count=sc, test_both_modes=test_both_modes,
                        forward_threshold=ft, reverse_threshold=rt,
                        checkpoint_run_id=_s1_chunk.checkpoint_run_id,
                        run_identity=_s1_chunk.run_identity))
            _s1_result = run_bidirectional_test(
                coordinator=_coord,   # S125: was 'self' -- dead routing var fixed (Bug A)
                config=config,
                dataset_path=dataset_path,
                seed_start=ss,
                seed_count=sc,
                prng_base=prng_base,
                test_both_modes=test_both_modes,
                forward_threshold=ft,
                reverse_threshold=rt,
                trial_number=trial_counter['count'],
                accumulator=survivor_accumulator,
                optuna_trial=optuna_trial,         # S119 Gap5
                enable_pruning=enable_pruning      # [S145-R1] closure var
            )
            if optuna_trial is not None:   # [B123] and the counts its rows carry, per skip mode
                _b123_store_run_record(
                    optuna_trial, _b123_ordinal, _s1_chunk, lambda: step1_run_record_finished(
                        _b123_record, [*_b123_rows, *survivor_accumulator['bidirectional']],
                        _s1_result))
            # [STEP1-SEARCH S7] what this trial swept, as its route reports it.
            _s1_chunk.after_trial(optuna_trial, _s1_result)
            return _s1_result

        optimizer.test_configuration = test_config

        strategy_map = {
            'random': RandomSearch(),
            'grid': GridSearch(
                window_sizes=[512, 768, 1024],
                offsets=[0, 100],
                skip_ranges=[(0, 20), (0, 50)]
            ),
            'bayesian': BayesianOptimization(n_initial=3, enable_pruning=enable_pruning, n_parallel=n_parallel),  # S115 wire-up
            'evolutionary': EvolutionarySearch(population_size=10)
        }

        # [S178 P0-2] Fail closed. This was `strategy_map.get(strategy_name,
        # RandomSearch())`, which made the UNCALLABLE RandomSearch the silent
        # default for any unrecognised strategy name — the same "a request
        # becomes a different algorithm" anti-pattern as the Optuna fallback.
        # require_supported_strategy raises StrategyContractError on both an
        # unknown name and a known-but-uncallable one; the instance still comes
        # from strategy_map so the per-strategy construction args are preserved.
        require_supported_strategy(strategy_name)
        strategy = strategy_map[strategy_name]
        strategy._survivor_accumulator = survivor_accumulator  # [S149]
        # [S172 D6.2 §4.4 / BOUNDED REPAIR §1.3] What crosses the S149 attribute
        # seam is a BOOLEAN — "a checkpoint resume is in force" — and NOT the
        # recovered record-ordinal floor. `f7583bc` forwarded the floor and the
        # study body compared `trial.number` against it; the floor is a 1-based
        # record ordinal and `trial.number` is Optuna's 0-based number, so every
        # normal resume was rejected. The floor's only consumer is
        # `trial_counter` above, in this layer, where the quantity it measures
        # actually lives.
        #
        # Deliberately NOT a new entry in `OPTIMIZE_FORWARDED_KWARGS`: that
        # tuple is AST-gated against the live `strategy.search(...)` call and is
        # also what `strategy_contract_gap` measures the three gated strategies
        # against, so widening it would change an unrelated contract. The flag
        # is read and ENFORCED in the Optuna study body (the loaded-study wall,
        # §1.3.5) — it is not an advisory that dies in an override dict.
        strategy._d6_2_require_loaded_study = bool(resume_checkpoint)
        # [ITEM 6 LANE C, Step 0 switch b] set ONLY when off, so a default run's strategy
        # object is unchanged (BayesianOptimization.search forwards it to the study body)
        if rule_a_cap == 'off':
            strategy._rule_a_cap = 'off'
        # [WINDOW-ANCHOR BRIEF II] set ONLY when on, so a bounded run's strategy object is
        # unchanged and the objective takes its original branch. Resolved ONCE, from the
        # dataset the run sieves, against the run's frozen digest when one exists.
        if _s1_anchor_derived and not _np2_complete:
            from utils.window_anchor_domain import (resolve_anchor_domain as _wad_resolve,
                                                    load_window_anchor_bounds as _wad_bounds)
            from miner.dataset_authority import get_frozen_dataset as _wad_gfd
            from window_optimizer import step1_holdout_split_point as _wad_split
            _wad_frozen = _wad_gfd()
            _wad_domain = _wad_resolve(
                dataset_path, bounds.session_options,
                window_size_min=bounds.min_window_size,
                window_size_max=bounds.max_window_size,
                bounded_anchor_max=bounds.max_offset,
                anchor_bounds=_wad_bounds(),
                expected_sha256=None if _wad_frozen is None else _wad_frozen.sha256,
                holdout_guard=_s1_anchor_guard,
                holdout_split_point_fn=_wad_split)
            if _s1_screen_cfg is not None:
                # [STEP1 CHEAP SCREEN] resolved once, from the same dataset and frozen digest;
                # the anchor domain is narrowed so every selection block fits (never clamped)
                import dataclasses as _s1_dc
                from utils.step1_screen import build_screen_plan as _s1o_build
                _s1_screen_plan = _s1o_build(
                    _s1_objective, _s1_screen_cfg, dataset_path, bounds.session_options,
                    split_point_fn=_wad_split,
                    expected_sha256=None if _wad_frozen is None else _wad_frozen.sha256)
                _wad_domain = _s1_dc.replace(_wad_domain,
                                             anchor_max_hook=_s1_screen_plan.anchor_max)
                _s1_chunk.screen_tag = _s1_screen_plan.tag()
                self._step1_screen_on = True
                print(f"   [STEP1 SCREEN] objective {_s1_objective} ON (DEVELOPMENT): "
                      f"{json.dumps(_s1_screen_plan.run_record(), sort_keys=True)}")
            strategy._window_anchor_domain = _wad_domain
            print(f"   [WINDOW-ANCHOR] derived anchor domain ON: "
                  f"{json.dumps(_wad_domain.run_record(), sort_keys=True)}")
        if _s1_anchor_derived and _wad_domain is None and not _np2_complete:
            # fail closed: the switch is on and no domain was resolved for the search below
            raise _WADError("--derived-anchor-domain is on but no anchor domain was resolved "
                            "before the search; refused before any trial")
        if _s1_screen_cfg is not None and _s1_screen_plan is None:
            # [STEP1 CHEAP SCREEN] fail closed: a screen objective with no resolved plan
            raise _S1SErr(f"step1_objective={_s1_objective!r} is on but no screen plan was "
                          f"resolved before the search; refused before any trial")
        if _s1_screen_cfg is not None:
            # [DISCOVERY BOUNDARY] s95a, owner 2026-12-04 04:02: a screen run reads only
            # [0, end_exclusive) of the history configs/discovery_boundary.json names. Every
            # traced reader is checked here, before the sampler swap and the search; no switch.
            from utils.discovery_boundary import enforce_screen_run as _db_enforce
            _db_rec = _db_enforce(_s1_screen_plan, _wad_domain, trse_context_file)
            _s1_chunk.screen_tag += (f"|dataset_sha256={_db_rec['dataset_sha256']}"   # [s95c]
                                     f"|boundary_sha256={_db_rec['settings_sha256']}")
            strategy._step1_screen_study_tag = _s1_chunk.screen_tag   # [s95f] Beta R1 Q4
            _s1_screen_plan.discovery_boundary = {k: _db_rec[k] for k in (   # [s95e] E1
                "end_exclusive", "settings_sha256", "dataset_sha256", "settings_file")}
            print(f"   [DISCOVERY BOUNDARY] screen run inside [0, {_db_rec['end_exclusive']}): "
                  f"{json.dumps(_db_rec, sort_keys=True)}")
        if _s1_sampler != 'optuna_bayesian':
            # [STEP1 SAMPLER] placed AFTER every Brief II and screen refusal above (domain,
            # holdout guard, screen plan with its reserved blocks and repeated date/session
            # check), so each fires first. Fail closed if the screen plan is absent.
            if _s1_screen_plan is None:
                raise _S1SamErr(f"step1_sampler={_s1_sampler!r} is on but no screen plan was "
                                f"resolved before the search; refused before any trial")
            strategy.optuna_search = _s1s_build(_s1_sampler, step1_sampler_seed,
                                                getattr(strategy, 'optuna_search', None))
            print(f"   [STEP1 SAMPLER] {_s1_sampler} ON (seed {step1_sampler_seed}): "
                  f"{type(strategy.optuna_search).__name__}")

        # [RISK-2 s129b, attack s128b RISK 2] the run's study identity — dataset sha256,
        # PRNG, seed range — taken from the D6.2 run context frozen above (one source,
        # not re-derived), set on the INNER search object that runs the study (after any
        # sampler swap above, so it is the object the study body actually reads). The
        # two sampler wrappers forward it: a fresh study records it, and the unnamed
        # `--resume-study` auto-pick resumes only a study whose recorded identity matches
        # and refuses, by name, one that differs or recorded none. Named resumes and
        # WATCHER (which forces a fresh study when no name is given) are unchanged.
        if not _np2_complete and getattr(strategy, 'optuna_search', None) is not None:
            from window_optimizer_bayesian import _STUDY_IDENTITY_SEAM as _s1_ident_seam
            _s1_ident_comp = _d6_2_context.components
            setattr(strategy.optuna_search, _s1_ident_seam, {
                "dataset_identity": _s1_ident_comp["dataset"]["sha256"],
                "prng_base": _s1_ident_comp["prng_base"],
                "seed_start": _s1_ident_comp["seed_start"],
                "seed_end_exclusive": _s1_ident_comp["seed_end"],
            })

        # [S140b] trial history context — flows to Optuna callback
        _trial_history_ctx = {
            'run_id':       _step1_run_id,
            'study_name':   study_name,
            'prng_type':    prng_base,
            'seed_start':   seed_start,
            'seed_end':     seed_start + seed_count,
            'n_parallel_gt1': n_parallel > 1,  # [S142] guard: NP2 owns writes
            # [S166] explicit warm-start params — override DB lookup
            'warm_start_window':     warm_start_window,
            'warm_start_offset':     warm_start_offset,
            'warm_start_skip_min':   warm_start_skip_min,
            'warm_start_skip_max':   warm_start_skip_max,
            'warm_start_fwd_thresh': warm_start_fwd_thresh,
            'warm_start_rev_thresh': warm_start_rev_thresh,
            'warm_start_session_idx': warm_start_session_idx,  # [S166] required by Optuna
        }
        if _resumed_step1_run_id:
            _trial_history_ctx['resume_step1_run'] = True
            _trial_history_ctx['persist_checkpoint_resume'] = lambda: _persist_checkpoint_resume(
                _d6_2_context)
        elif resume_checkpoint:
            _trial_history_ctx['legacy_checkpoint_uri'] = Path(
                _d6_2_context.checkpoint_dir).resolve().as_uri()
        if _s1_skip_exact_pin is not None:
            # [SKIP-DELIVERY SWITCH] only a switched run that cannot sample carries it
            _trial_history_ctx['skip_delivery_exact_pin'] = _s1_skip_exact_pin

        if not _np2_complete:  # [S142-B] skip single-process search for NP2
            from window_optimizer_bayesian import CheckpointStudyBindingRefusal
            # [U-34 (b)] one allocation per study, closed in the `finally` below
            # (v6 2.1). None, and no change, unless the switch is on.
            _u34_study = _u34_open_allocation(self, n_parallel)
            if _u34_study is not None:
                self._u34_allocation_obj = _u34_study
            try:
                results = optimizer.optimize(
                    strategy=strategy,
                    bounds=bounds,
                    max_iterations=max_iterations,
                    scorer=(BidirectionalCountScorer() if _s1_screen_plan is None
                            else ScreenScorer(_s1_screen_plan)),     # [STEP1 CHEAP SCREEN]
                    seed_start=seed_start,
                    seed_count=seed_count,
                    resume_study=resume_study,              # S116-Bug5 confirmed
                    study_name=study_name,                  # S116-Bug5 confirmed
                    trse_context_file=trse_context_file,    # S123 TRSE thread
                    trial_history_context=_trial_history_ctx  # [S140b]
                )
            except CheckpointStudyBindingRefusal:
                raise
            except Exception as _s1_search_exc:
                # [STEP1-SEARCH S7] a search that raised earns no credit; the attempt is
                # recorded as non-certifying, and the exception is re-raised unchanged.
                _s1_chunk.record_uncredited(
                    "search_raised", f"{type(_s1_search_exc).__name__}: {_s1_search_exc}")
                raise
            finally:
                if _u34_study is not None:
                    self.u34_close_outcome = _u34_close_allocation(_u34_study)
                    self._u34_allocation_obj = None
            # [s414a, P1] the end of the trials: before the results file, the diagnostics, the
            # search ledger's credit records and the publication
            if _d4_lock_dir:
                _verify_checkpoint_folder_lock(_d4_lock_dir, where="end of trials")

            # [WINDOW-ANCHOR BRIEF II] the record is attached BEFORE the save, so the saved
            # results file and optimal_window_config.json both carry it (lead point 2)
            if _s1_sampler != 'optuna_bayesian':
                # [STEP1 SAMPLER] the study's own record must name the sampler and seed
                # asked for; a missing record is refused too (utils/step1_sampler.py)
                _s1s_rec = _s1s_run_record(results, _s1_sampler, step1_sampler_seed)
                # [STEP1 SAMPLER] fix pass 3 (attack s92x #9): optimal_window_config.json stays
                # in_progress here, carrying the study's verified record. It is marked complete
                # only by run_bayesian_optimization (hop 2), after the validated final config is
                # written. A direct optimize_window call with no hop 2 leaves it in_progress.
            _attach_step1_screen_record(results, _s1_screen_plan)   # [STEP1 CHEAP SCREEN]
            # [ITEM 6 LANE C] recorded only when off. Placed before the anchor-domain attach
            # so the two certified lines (attach, then save) stay adjacent (fix s28a: M12).
            if rule_a_cap == 'off':
                from utils.rule_a_cap import run_record as _rac_record
                _rac_inner = getattr(strategy, 'optuna_search', strategy)
                results['rule_a_cap'] = _rac_record(
                    'single', getattr(_rac_inner, '_rule_a_cap_record', None))
            _attach_window_anchor_domain_record(results, _wad_domain)
            optimizer.save_results(results, output_file)

        print(f"\n{'='*80}")
        print("OPTIMIZATION COMPLETE")
        best = results.get('best_config', {})
        # [S145-R1] Guard: best_config empty when all trials pruned
        if best and 'window_size' in best:
            print(f"  Window size: {best['window_size']}")
            print(f"  Offset: {best['offset']}")
            print(f"  Sessions: {', '.join(best.get('sessions', []))}")
            print(f"  Skip range: [{best['skip_min']}, {best['skip_max']}]")
            print(f"  Bidirectional survivors: {results['best_result'].get('bidirectional_count', 0):,}")
        else:
            print(f"  ⚠️  All trials pruned — no survivors found in this seed range")
            print(f"  Coverage tracker will advance seed_start on next run")
        print(f"{'='*80}\n")

        # ====================================================================
        # SAVE ALL ACCUMULATED SURVIVORS WITH METADATA
        # ====================================================================
        print(f"\n{'='*80}")
        print("SAVING ALL ACCUMULATED SURVIVORS WITH METADATA")
        print(f"{'='*80}")

        # ====================================================================
        # [S172 Phase-5 D3.5] The inline NPZ-accumulator block that used to sit
        # here is REPLACED by the shared finalizer `utils.run_finalizer`, which
        # every backend (legacy in-process sieve, PWC, ZMQ and — via D6 — the
        # range miner) now goes through.
        #
        # [§10] The legacy `deduplicate_survivors` helper is REMOVED, not merely
        # bypassed. It selected by `lexsort((-scores, seeds))` — seed ascending,
        # score descending, with NO trial_number and NO skip_mode key — and its
        # output fed BOTH `bidirectional_survivors.json` and the NPZ path, so
        # the JSON and the canonical NPZ could disagree about the winner for the
        # same seed. Winner selection is now solely the finalizer's explicit L2
        # key (canonical float32 score -> lowest trial_number -> constant before
        # variable, and only as a tiebreak WITHIN one trial), and the canonical
        # NPZ generation is authoritative.
        # ====================================================================
        from pathlib import Path as _Path_d3_5
        from utils.run_finalizer import (
            ALL_NPZ_NAME as _ALL_NPZ_NAME_d3_5,
            BINARY_NPZ_NAME as _BINARY_NPZ_NAME_d3_5,
            finalize_run as _finalize_run_d3_5,
        )

        # The raw current-run candidates, exactly as the backends appended them.
        # They are NOT pre-deduplicated: the finalizer validates EVERY raw
        # candidate through D3 before L2, so a malformed LOSING candidate fails
        # the run instead of vanishing during selection (D3.5 §3 [B2]).
        #
        # [S172 D6.2 §8] With the S166 clear ENABLED, this list is only the tail
        # that arrived since the last checkpoint — the TRUNCATED STUMP. The
        # finalizer's input is the cumulative canonical state reconstructed from
        # the checkpoint, reconciled with that tail, which is what makes "the
        # finalizer still receives complete 24-field input via the resume path"
        # a property of the code. `_checkpoint_finalizer_input` also runs the
        # same three walls over the tail, so a malformed LOSING candidate in it
        # fails the run rather than vanishing during reconciliation.
        _raw_candidates_d3_5 = _checkpoint_finalizer_input(survivor_accumulator)
        # [s414a, P1] before the diagnostics files (outside the swallow wrapper below)
        if _d4_lock_dir:
            _verify_checkpoint_folder_lock(_d4_lock_dir, where="diagnostics")

        # --------------------------------------------------------------------
        # NON-CANONICAL DIAGNOSTICS — this try/except is allowed to swallow.
        # Nothing canonical happens inside it. That separation is the binding
        # correction of D3.5 §11 [B4]: the previous code ran the whole NPZ
        # accumulator inside a broad `except Exception` that printed a warning,
        # shelled out to `convert_survivors_to_binary.py` and then returned
        # SUCCESS — so a rejected prior or a failed publication still looked
        # like a good run.
        # --------------------------------------------------------------------
        try:
            _fwd_count = survivor_accumulator.get('forward_count', 0)
            _rev_count = survivor_accumulator.get('reverse_count', 0)
            _bid_count = len(_raw_candidates_d3_5)

            print(f"\n[CANDIDATES] fwd={_fwd_count:,} (count only)  "
                  f"rev={_rev_count:,} (count only)  "
                  f"raw bidirectional candidates={_bid_count:,}")

            # [S166-ACCUM] forward/reverse full objects are not retained, so
            # these two files have been summary-only for several sessions.
            for _diag_name, _diag_count in (('forward_survivors.json', _fwd_count),
                                            ('reverse_survivors.json', _rev_count)):
                with open(_diag_name, 'w') as f:
                    json.dump({
                        "survivor_count": _diag_count,
                        "note": (f"Full survivors omitted — objects not retained; "
                                 f"see {_ALL_NPZ_NAME_d3_5}"),
                    }, f, indent=2)
                print(f"⚠️  {_diag_name}: summary only ({_diag_count:,}) — "
                      f"canonical NPZ carries the full data")

            # Telemetry only, over RAW candidates. This prints no winner and
            # decides nothing.
            if _raw_candidates_d3_5:
                sample = _raw_candidates_d3_5[0]
                print(f"\n📊 Sample raw candidate:")
                print(f"   seed: {sample['seed']}")
                print(f"   forward_match_rate: {sample.get('forward_match_rate', 'MISSING')}")
                print(f"   reverse_match_rate: {sample.get('reverse_match_rate', 'MISSING')}")
                print(f"   score: {sample.get('score', 'MISSING')}")
                print(f"   window_size: {sample['window_size']}, trial: {sample['trial_number']}")

            if test_both_modes:
                constant_count = sum(1 for s in _raw_candidates_d3_5
                                     if s.get('skip_mode') == 'constant')
                variable_count = sum(1 for s in _raw_candidates_d3_5
                                     if s.get('skip_mode') == 'variable')
                print(f"\n📈 Raw candidate skip-mode distribution:")
                print(f"   Constant skip: {constant_count} candidates")
                print(f"   Variable skip: {variable_count} candidates")

        except Exception as e:
            print(f"⚠️  Error writing non-canonical survivor diagnostics: {e}")
            import traceback
            traceback.print_exc()

        # --------------------------------------------------------------------
        # CANONICAL FINALIZATION — deliberately OUTSIDE every swallow wrapper.
        #
        # A finalizer rejection (bad prior, broken provenance chain, failed
        # publication) MUST propagate out of `optimize_window`. There is no
        # fallback writer and no subprocess conversion: if canonical
        # finalization fails, the previously certified generation stays current
        # and this function does not return `results` (D3.5 §11, gate F31).
        # --------------------------------------------------------------------
        # --------------------------------------------------------------------
        # [STEP1-SEARCH S7] THE CREDIT GATE — before anything is published.
        #
        # Nothing is published as certified, and no coverage row is written, unless at
        # least one trial in state COMPLETE ran IN THIS CHUNK (this process), finished
        # every required phase, and swept an interval EQUAL to the requested one (owner
        # ruling 2026-11-14 item 2a: the RANGE-MINER, PWC and ZMQ routes sweep from 0).
        # Zero survivors from a completed sweep IS credited. The finalizer and the
        # coverage ledger are not edited; the gate sits here, in the caller.
        # Measured (M1 run B): before this gate a chunk with ZERO objective calls was
        # published and certified.
        # --------------------------------------------------------------------
        from utils.step1_search_ledger import credit_decision as _s1_credit_decision
        # [s414a, P1] before the credit gate writes the search ledger (record_uncredited)
        if _d4_lock_dir:
            _verify_checkpoint_folder_lock(_d4_lock_dir, where="credit gate")
        try:
            _s1_states = _s1_chunk.trial_states()
        except Exception as _s1_state_exc:
            _s1_chunk.record_uncredited(
                "trial_state_unreadable", f"{type(_s1_state_exc).__name__}: {_s1_state_exc}")
            raise Step1NoCreditError(
                f"S7: the chunk's trial states could not be read ({_s1_state_exc}); no "
                f"credit, nothing published") from _s1_state_exc
        _s1_ok, _s1_code, _s1_detail, _s1_credited = _s1_credit_decision(
            requested_interval=_s1_chunk.interval,
            required_phases=_s1_chunk.required,
            evidence_by_trial=_s1_chunk.evidence,
            trial_states=_s1_states)
        if not _s1_ok:
            _s1_chunk.record_uncredited(_s1_code, _s1_detail)
            print(f"\n❌ [STEP1-SEARCH S7] NO CREDIT ({_s1_code}): {_s1_detail}")
            print("   Nothing was published as certified and no coverage row was written; "
                  "the attempt is in the non-certifying record.")
            raise Step1NoCreditError(f"S7 no credit ({_s1_code}): {_s1_detail}")
        print(f"   [STEP1-SEARCH S7] credited: {_s1_detail}")

        _repo_commit_d3_5, _repo_clean_d3_5 = _repository_state()
        # [B123 d4, O1] the self-check before the publication: a run that lost its folder's lock
        # publishes nothing (fail closed; not caught)
        if _d4_lock_dir:
            _verify_checkpoint_folder_lock(_d4_lock_dir, where="publication")

        # From RUN CONFIGURATION, never inferred from survivor rows — an
        # executed mode may legitimately produce zero survivors (D3.5 §8a). The
        # `_hybrid` guard mirrors the variable-skip gate at the sieve call site.
        _skip_modes_d3_5 = (
            ('constant', 'variable')
            if (test_both_modes and not prng_base.endswith('_hybrid'))
            else ('constant',)
        )

        # [SKIP-DELIVERY SWITCH] the arm, rechecked against the root whose current
        # generation the finalizer merges (Beta R3 Q2)
        _step1_skip_delivery_root_arm(_s1_skip_delivery_on)
        _artifact_d3_5 = _finalize_run_d3_5(
            _raw_candidates_d3_5,
            output_root=_Path_d3_5.cwd(),
            run_id=_trial_history_ctx['run_id'],
            prng_base=prng_base,
            skip_modes_executed=_skip_modes_d3_5,
            seed_start=int(seed_start),
            seed_count=int(seed_count),
            repository_commit=_repo_commit_d3_5,
            repository_tree_clean=_repo_clean_d3_5,
        )
        # [B123 d4, s550a; Beta R5 Q4] the self-check after the finalizer returns and before the
        # published-trial settings pair (step1_published_trials/<generation>.json and its sha256
        # file): a run that lost its lock during the publication writes neither. The committed
        # generation stays as the finalizer left it.
        if _d4_lock_dir:
            _verify_checkpoint_folder_lock(_d4_lock_dir,
                                           where="published-trial settings file")
        # [B123] directly after the publication, before anything that may raise
        _b123_record_published_trials(results, _artifact_d3_5, _s1_chunk)

        print(f"\n[S172 D3.5][GENERATION PUBLISHED] "
              f"{_artifact_d3_5.final_row_count:,} rows now current")
        print(f"   Generation:   {_artifact_d3_5.generation_id}")
        print(f"   Directory:    {_artifact_d3_5.generation_dir}")
        print(f"   Raw candidates: {_artifact_d3_5.raw_candidate_count:,}")
        print(f"   L2 winners:     {_artifact_d3_5.l2_winner_count:,}")
        print(f"   Prior rows:     {_artifact_d3_5.prior_row_count:,}")
        print(f"   Artifact sha256: {_artifact_d3_5.artifact_sha256}")
        print(f"   Sidecar  sha256: {_artifact_d3_5.sidecar_sha256}")
        print(f"   Parent generation: {_artifact_d3_5.parent_generation_id}")
        print(f"✅ {_BINARY_NPZ_NAME_d3_5} now resolves to the certified "
              f"generation ({_artifact_d3_5.final_row_count:,} seeds, 22 fields)")

        # [S145] BIND CERTIFIED COVERAGE TO THIS PUBLICATION.
        #
        # Team Beta ruling "S145 / SEED-DOMAIN SWEEP TERMINUS AND COVERAGE
        # AUTHORITY" §5, verbatim: "Starting a run is not coverage. Receiving
        # all GPU results is not coverage. Writing a provisional DB row is not
        # coverage. The canonical retained artifact is the evidence wall."
        #
        # This is the ONLY producer of certified coverage, and it sits AFTER
        # `finalize_run` returned a RunArtifactResult. Every failure mode of the
        # finalizer raises and returns no result, so a failed publication cannot
        # reach this line and cannot create an interval.
        #
        # IT RAISES ON FAILURE, and that is deliberate. The generation is
        # already published and stays published; what fails is the coverage
        # record. Swallowing that would leave the cursor silently wrong and the
        # next run silently re-sweeping — the exact defect class this amendment
        # closes. The write is idempotent (content-addressed coverage_id), so a
        # retry after the cause is fixed is safe. Precedent for failing loudly
        # after a committed action: the finalizer's own
        # PublicationDurabilityError.
        from database_system import DistributedPRNGDatabase as _DBM_s145
        from miner.dataset_authority import get_frozen_dataset as _frozen_ds_s145

        # [R1 Blocker A] EVERY coverage field is derived from the artifact
        # inside the ledger — run_id, prng_base, skip_modes_executed, the seed
        # range, the artifact digest, the generation and the repository commit.
        # Nothing here can substitute a value the artifact does not attest;
        # there is no parameter for it. The only two inputs are the run-scoped
        # frozen dataset digest (provenance, per Beta NOT a partition key) and
        # the optional study name.
        if _d4_lock_dir:   # [B123 d4, s424a] after the publication too (owner 11:18 AM)
            _verify_checkpoint_folder_lock(_d4_lock_dir, where='coverage record (prng_analysis.db)')
        _s145_coverage = _DBM_s145().record_certified_coverage(
            _artifact_d3_5,
            dataset_sha256=_frozen_ds_s145().sha256,
            # [STEP1-SEARCH, Beta R2 Q2] a search chunk records its Optuna study as the
            # door's provenance field, so a link lost after this commit is reconstructible
            # (Step1SearchLedger._reconstruct_links). Unchanged outside a search.
            study_identity=(_s1_chunk.study_name if _s1_search_ctx is not None
                            else (str(locals().get('_mp_study_name') or '') or None)),
        )
        print(f"   [S145 COVERAGE] certified "
              f"[{_s145_coverage.seed_start:,}, "
              f"{_s145_coverage.seed_end_exclusive:,}) for "
              f"{_s145_coverage.prng_base} "
              f"modes={{{_s145_coverage.skip_modes_executed}}} "
              f"— coverage_id {_s145_coverage.coverage_id[:16]}")

        # [STEP1-SEARCH S8] THE LINK — after a credited publication only. Every interval/
        # family/mode/generation field is derived from the witness and the history row
        # inside the ledger; this call passes the two objects, never their values. If it
        # fails, it RAISES: the generation and the history row stay as published, the
        # search does not advance (its cursor counts linked chunks only), and a retry with
        # the same witness is idempotent.
        if _s1_search_ctx is not None:
            _s1_link_args = dict(
                search_id=_s1_search_ctx["record"].search_id,
                chunk_id=(_s1_chunk.chunk or {}).get("chunk_id"),
                artifact=_artifact_d3_5, coverage=_s145_coverage,
                trial_counts=_s1_chunk.counts(_s1_states))
            # [Beta R1 Q5] the durable pending record FIRST, so that a link failure below
            # is repairable by a fresh process (Step1SearchLedger.repair_pending_links, run
            # by the next scheduling lookup) with no new trial and no new generation.
            if _d4_lock_dir:   # [B123 d4, s424a] after the publication too (owner 11:18 AM)
                _verify_checkpoint_folder_lock(_d4_lock_dir, where='search ledger pending and link (prng_analysis.db)')
            _s1_search_ctx["ledger"].record_link_pending(**_s1_link_args)
            _s1_link = _s1_search_ctx["ledger"].record_chunk_link(**_s1_link_args)
            print(f"   [STEP1-SEARCH LINK] coverage {_s145_coverage.coverage_id[:16]} -> "
                  f"search {_s1_link['search_id'][:20]} chunk {_s1_link['chunk_id'][:20]}")

        # [S172 Phase-5 D3.5 §10] `bidirectional_survivors.json` is a
        # POST-SUCCESS SUMMARY of the generation that was just certified. It is
        # NO LONGER the canonical Steps 2-6 input, and it is no longer produced
        # by an independent score-only deduplication that could disagree with
        # the NPZ. Steps 2-6 consume the canonical NPZ.
        if _d4_lock_dir:   # [B123 d4, s424a] after the publication too (owner 11:18 AM)
            _verify_checkpoint_folder_lock(_d4_lock_dir, where='post-success bidirectional_survivors.json')
        with open('bidirectional_survivors.json', 'w') as f:
            json.dump({
                "note": (f"Post-success summary of the certified generation. "
                         f"The canonical Steps 2-6 input is "
                         f"{_BINARY_NPZ_NAME_d3_5}; this file decides no "
                         f"winner and is not independently deduplicated."),
                "generation_id":       _artifact_d3_5.generation_id,
                "generation_dir":      str(_artifact_d3_5.generation_dir),
                "run_id":              _artifact_d3_5.run_id,
                "prng_base":           _artifact_d3_5.prng_base,
                "skip_modes_executed": list(_artifact_d3_5.skip_modes_executed),
                "seed_start":          _artifact_d3_5.seed_start,
                "seed_count":          _artifact_d3_5.seed_count,
                "seed_end_exclusive":  _artifact_d3_5.seed_end_exclusive,
                "raw_candidate_count": _artifact_d3_5.raw_candidate_count,
                "l2_winner_count":     _artifact_d3_5.l2_winner_count,
                "prior_row_count":     _artifact_d3_5.prior_row_count,
                "final_row_count":     _artifact_d3_5.final_row_count,
                "artifact_sha256":     _artifact_d3_5.artifact_sha256,
                "sidecar_sha256":      _artifact_d3_5.sidecar_sha256,
                "created_at":          _artifact_d3_5.created_at,
                # [S172 D6.2 §4.5] Resumed-run provenance, echoed here so a
                # reader of the certified generation finds it without knowing
                # the checkpoint directory exists. `raw_candidate_count` above
                # is "the records supplied to the finalizer by the resumed
                # execution" — neither the original process's raw count nor a
                # cumulative count across all pre-compaction observations.
                # NO SIDECAR-FIELD PARITY IS CLAIMED.
                "d6_2_checkpoint_run_id":  _d6_2_context.run_id,
                "d6_2_run_context_digest": _d6_2_context.run_context_digest,
                "d6_2_resume_provenance":  _d6_2_context.resume_provenance,
            }, f, indent=2)
        print(f"✅ bidirectional_survivors.json written as a post-success summary")

        print(f"{'='*80}\n")

        if _d4_lock_dir:   # [B123 d4, s424a] after the publication too (owner 11:18 AM)
            _verify_checkpoint_folder_lock(_d4_lock_dir, where='results file (save_bidirectional_sieve_results)')
        try:
            from integration.sieve_integration import save_bidirectional_sieve_results
            save_bidirectional_sieve_results(
                forward_survivors=[],
                reverse_survivors=[],
                intersection=[],
                config={
                    'prng_type': prng_base,
                    'seed_start': seed_start,
                    'seed_end': seed_start + seed_count,
                    'total_seeds': seed_count,
                    'window_size': best.get('window_size', 0),
                    'offset': best.get('offset', 0),
                    'skip_min': best.get('skip_min', 0),
                    'skip_max': best.get('skip_max', 0),
                    'forward_threshold': best.get('forward_threshold', 0.01),
                    'reverse_threshold': best.get('reverse_threshold', 0.01),
                    'dataset': dataset_path,
                    'sessions': best.get('sessions', [])
                },
                run_id=f"window_opt_{prng_base}_{strategy_name}"
            )
        except Exception as e:
            print(f"Note: New results format unavailable: {e}")

        if _checkpoint_dir and checkpoint_step1_run_id(_d6_2_context.run_id):
            _complete_marker = Path(_checkpoint_dir, _CHECKPOINT_COMPLETE)
            _complete_marker.parent.mkdir(parents=True, exist_ok=True)
            # [B123 d4, s424a] the marker is written only by the process that still holds the
            # folder's lock file: the check is the statement right before the write (owner
            # 11:18 AM; the window left is measured in READY_s424a)
            if _d4_lock_dir:
                _verify_checkpoint_folder_lock(_d4_lock_dir, where="step1_complete marker")
            _complete_marker.touch()
            _flush_fsync_dir(_checkpoint_dir)
        return results

    _orig_optimize_window = optimize_window
    def optimize_window(self, *args, **kwargs):
        # S159E TB guardrail: single final shutdown in outer finally
        try:
            return _orig_optimize_window(self, *args, **kwargs)
        finally:
            _zmq_sc = getattr(self, '_zmq_session_coord', None)
            if _zmq_sc is not None:
                try:
                    _zmq_sc.shutdown()
                    print('[S159E] ZMQ session coordinator shut down cleanly')
                except Exception as _e:
                    print(f'[S159E] ZMQ session coordinator shutdown error (non-fatal): {_e}')
                finally:
                    self._zmq_session_coord = None

    MultiGPUCoordinator.optimize_window = optimize_window
    print("✅ Window optimizer integrated into MultiGPUCoordinator")
