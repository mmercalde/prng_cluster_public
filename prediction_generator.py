#!/usr/bin/env python3
"""
Prediction Generator - Pipeline Component
==========================================

Whitepaper-Compliant Implementation:
- Integrates with survivor_scorer.py
- Generates Top-K predictions from forward/reverse sieves
- ML/AI ready with 62-feature extraction
- GPU-accelerated via CuPy
- Part of reinforcement learning pipeline

Author: Distributed PRNG Analysis System
Date: January 2, 2026
Version: 6.1 (Signal Gate Fix)

v6.1 Changes:
- CRITICAL FIX: Check signal_quality BEFORE loading model
- Handles degenerate sidecar (checkpoint_path: null)
- Exit code 3 for PREDICTION_SKIPPED
- _signal_gate_blocked flag for early exit

v6.0 Changes:
- P0: Signal Quality Gate from sidecar (v2.1 autonomy design)
- P0: Per-survivor skip handling (read from survivor metadata)
- P1: Feature schema enforcement (fail if sidecar missing schema)
- P1: Global feature handling resolved (removed dead code path)

EXIT CODES:
  0 - Success (predictions generated)
  1 - Error (exception)
  2 - No model found  
  3 - Signal gate blocked (PREDICTION_SKIPPED)
"""

import sys
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
from dataclasses import dataclass, field
import json
import hashlib  # [hash policy B5/B6]
import os  # [hash policy B6]
import stat  # [R3 fix, attack s66x A1/A2] regular-file test at the checkpoint boundary
import contextlib  # [s124b R1] one-open config reads (_open_config_checked)
import signal
import threading
from datetime import datetime
from tempfile import TemporaryDirectory

import numpy as np
from integration.metadata_writer import inject_agent_metadata

# GPU acceleration
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = np
    GPU_AVAILABLE = False

# Import survivor_scorer from pipeline
try:
    sys.path.insert(0, str(Path(__file__).parent))
    from survivor_scorer import SurvivorScorer
    SURVIVOR_SCORER_AVAILABLE = True
except ImportError as e:
    print(f"ERROR: Cannot import survivor_scorer: {e}")
    print("Make sure survivor_scorer.py is in the same directory!")
    sys.exit(1)

# Multi-Model Architecture v3.1.2 imports
try:
    from models.model_factory import load_model_from_sidecar
    from models.feature_schema import validate_feature_schema_hash, get_feature_schema_with_hash
    MULTI_MODEL_AVAILABLE = True
except ImportError:
    MULTI_MODEL_AVAILABLE = False

# GlobalStateTracker - GPU-neutral module (Step 6 Restoration v2.2)
from models.global_state_tracker import GlobalStateTracker, GLOBAL_FEATURE_COUNT, GLOBAL_FEATURE_NAMES


# ============================================================================
# CONFIGURATION
# ============================================================================
class _ConfigRefusal(Exception):
    """[s117a A6/S5] a config that was named exists but is not a regular file, or cannot be
    read or parsed as the config it should be; Step 6 refuses (exit 1, earlier pool retired)
    instead of voting with silently changed settings. Only absence (FileNotFoundError) keeps
    today's behaviour."""


def _load_main_config_section(path):
    """[s133a, Beta X-STEP6-OPEN-ITEMS R1 Q1] the main config's one read, parse and shape check,
    shared by from_json and the early survivor_source peek (_peek_config_survivor_source), so
    both refuse the same config with the same reason. Returns (the section from_json reads,
    sha256 of the bytes). FileNotFoundError (absence) passes through; a config that exists but
    cannot be read or parsed, or is not the shape from_json reads, raises _ConfigRefusal."""
    try:
        data, sha = _read_json_hashed(path, "config")
    except FileNotFoundError:
        raise
    except _ConfigRefusal:
        raise
    except Exception as e:
        raise _ConfigRefusal(
            f"config {path!r} cannot be read or parsed ({type(e).__name__}: {e})") from e
    if not isinstance(data, dict):
        raise _ConfigRefusal(
            f"config {path!r} is not a JSON object (type {type(data).__name__})")
    config_data = data.get('prediction', data)
    if not isinstance(config_data, dict):
        raise _ConfigRefusal(
            f"config {path!r} 'prediction' section is not a JSON object "
            f"(type {type(config_data).__name__})")
    return config_data, sha


@contextlib.contextmanager
def _open_config_checked(path, role):
    """[s124b R1, attack s122c risk 1] open a named config for reading with the checkpoint
    boundary's pattern (_boundary_checkpoint_sha256): one O_NONBLOCK open, the OPEN fd fstat'ed
    and refused by name when it is not a regular file (a FIFO, a socket, a device or a
    directory — never opened blocking, never drained), the bytes read from that same fd. The
    check and the read are the same open, so a FIFO swapped in after any earlier check cannot
    block Step 6. Absence (FileNotFoundError) is left to the caller's absence rule."""
    if not isinstance(path, (str, os.PathLike)):
        raise _ConfigRefusal(f"{role} {path!r} is not a path; Step 6 refuses to open it")
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as e:
        raise _ConfigRefusal(f"{role} {path!r} cannot be opened ({type(e).__name__}: {e})") from e
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            kind = ("FIFO" if stat.S_ISFIFO(st.st_mode) else
                    "directory" if stat.S_ISDIR(st.st_mode) else
                    "socket" if stat.S_ISSOCK(st.st_mode) else
                    "non-regular file")
            note = " (a FIFO would block the open)" if kind == "FIFO" else ""
            raise _ConfigRefusal(f"{role} {path!r} is a {kind}; Step 6 refuses to open it{note}")
        with open(fd, "rb", closefd=False) as f:
            yield f
    except _ConfigRefusal:
        raise
    except OSError as e:
        raise _ConfigRefusal(f"{role} {path!r} cannot be read ({type(e).__name__}: {e})") from e
    finally:
        os.close(fd)


@dataclass
class PredictionConfig:
    """
    Configuration for prediction generation
    
    Whitepaper Section 4: Machine Learning Integration
    All parameters aligned with agent_manifests/prediction.json v1.6.0
    """
    # === Pool Parameters ===
    pool_size: int = 20
    min_confidence: float = 0.5
    k: int = 10
    confidence_threshold: float = 0.7
    
    # === Ensemble Methods ===
    ensemble_methods: List[str] = field(default_factory=lambda: [
        'weighted_average',
        'confidence_weighted',
        'feature_weighted'
    ])
    ensemble_mode: str = 'weighted'
    
    # === Feature Configuration ===
    feature_weights: Dict[str, float] = field(default_factory=dict)
    use_global_features: bool = False  # v6.0: Disabled until properly wired
    
    # === PRNG Parameters (inherited from optimal_window_config.json) ===
    prng_type: str = 'java_lcg'
    mod: int = 1000
    default_skip: int = 0  # v6.0: Renamed from 'skip' - only used as fallback
    
    # === Dual-sieve ===
    use_dual_sieve: bool = True
    forward_weight: float = 0.5
    bidirectional_bonus: float = 1.5
    
    # === Temporal Parameters ===
    temporal_decay: float = 0.98
    recency_window: int = 30
    drift_sensitivity: float = 0.3
    
    # === Survivor Filtering ===
    min_survivor_history: int = 10
    skip_mode_preference: str = 'adaptive'
    
    # === Output Configuration ===
    save_predictions: bool = True
    predictions_dir: str = 'results/predictions'
    log_level: str = 'INFO'
    explanation_verbosity: str = 'standard'
    
    # === Model Configuration ===
    models_dir: str = "models/reinforcement"
    require_feature_schema: bool = True  # v6.0: Enforce feature schema
    schema_check: str = 'off'  # [LL-1] 'off' (default, unchanged) | 'warn' | 'fail'
    # [W2, owner 2026-11-27 + 2026-11-28] 'intersection' (default, today's path) | 'scored'
    # (Step 3's survivors_with_scores.json rows, stored features, no intersection, Step 3 skip rule)
    survivor_source: str = 'intersection'
    
    # === Input Files ===
    survivors_forward_file: str = ""
    survivors_reverse_file: str = ""
    lottery_history_file: str = ""
    upstream_config_file: str = "optimal_window_config.json"
    
    @classmethod
    def from_json(cls, path: str) -> 'PredictionConfig':
        """Load from JSON config with upstream config inheritance.

        [hash policy B6, Beta X-HASH-POLICY R1 Finding 3] each config file that loads is hashed
        from the one read of its bytes (parsed and hashed together, _read_json_hashed); the
        instance carries them in _config_hash_inputs as (role, path, sha256) and main() records
        them as B6 inputs. Roles: step6_config (--config, or its default), upstream_config.
        [s117a A6/S5] a named config that is not a regular file, or that exists but cannot be
        read or parsed, raises _ConfigRefusal (main() refuses, exit 1). Only a config that is
        genuinely absent keeps today's behaviour: FileNotFoundError passes through here and
        main() falls back to the code defaults (attacks s66x/s68x; Beta X-HASH-POLICY R2 Q8).
        [s125b, owner ruling 2026-12-07] the two named-but-absent spellings — a dangling symlink
        (os.open follows it to nothing, FileNotFoundError) and an empty value — keep today's
        defaults and exit 0 too, and add one stdout line naming the setting, the value given and
        why it counts as absent (_log_absent_config_reason); only a genuinely absent config
        prints nothing new.
        [s124b R1, attack s122c risk 1] the read below is the one-open checkpoint pattern
        (role given to _read_json_hashed): the regular-file check and the read are the same
        open, so a FIFO swapped in after any earlier check is refused by name instead of
        blocking the open."""
        config_data, _main_sha = _load_main_config_section(path)
        _config_hash_inputs = [("step6_config", path, _main_sha)]

        # Try to inherit PRNG params from upstream config
        upstream_config = config_data.get('upstream_config_file', 'optimal_window_config.json')
        upstream_prng = {}
        _b161_upstream = None  # [B161] the published_* fields of the one read below
        try:
            upstream, _up_sha = _read_json_hashed(upstream_config, "upstream config")
            if not isinstance(upstream, dict):
                raise ValueError(f"not a JSON object (type {type(upstream).__name__})")
            upstream_prng = {
                'prng_type': upstream.get('prng_type'),
                'mod': upstream.get('mod'),
            }
            _config_hash_inputs.append(("upstream_config", upstream_config, _up_sha))
            _b161_upstream = {"sha256": _up_sha,
                              "published": {k: upstream.get(k) for k in _B161_CONFIG_KEYS}}
        except FileNotFoundError:
            # [s125b, owner ruling 2026-12-07] an upstream config named as a dangling symlink or
            # an empty value keeps today's behaviour (no inheritance, the run's own settings,
            # exit 0) and adds the one absent-reason line; a genuinely absent upstream (the
            # setting not given, a plain missing path) prints nothing new.
            _log_absent_config_reason("upstream_config_file", upstream_config)
        except _ConfigRefusal:
            raise
        except Exception as e:
            raise _ConfigRefusal(
                f"upstream config {upstream_config!r} cannot be read or parsed "
                f"({type(e).__name__}: {e})") from e
        
        # Build PRNG settings with inheritance
        prng_section = config_data.get('prng', {})
        prng_type = prng_section.get('prng_type') or upstream_prng.get('prng_type') or 'java_lcg'
        mod = prng_section.get('mod') or upstream_prng.get('mod') or 1000
        default_skip = prng_section.get('skip', prng_section.get('default_skip', 0))
        
        cfg = cls(
            pool_size=config_data.get('pool_size', 20),
            min_confidence=config_data.get('min_confidence', 0.5),
            k=config_data.get('k', 10),
            confidence_threshold=config_data.get('confidence_threshold', 0.7),
            ensemble_methods=config_data.get('ensemble_methods', [
                'weighted_average', 'confidence_weighted', 'feature_weighted'
            ]),
            ensemble_mode=config_data.get('ensemble_mode', 'weighted'),
            feature_weights=config_data.get('feature_weights', {}),
            use_global_features=config_data.get('use_global_features', False),
            prng_type=prng_type,
            mod=mod,
            default_skip=default_skip,
            use_dual_sieve=config_data.get('use_dual_sieve', True),
            forward_weight=config_data.get('forward_weight', 0.5),
            bidirectional_bonus=config_data.get('bidirectional_bonus', 1.5),
            temporal_decay=config_data.get('temporal_decay', 0.98),
            recency_window=config_data.get('recency_window', 30),
            drift_sensitivity=config_data.get('drift_sensitivity', 0.3),
            min_survivor_history=config_data.get('min_survivor_history', 10),
            skip_mode_preference=config_data.get('skip_mode_preference', 'adaptive'),
            save_predictions=config_data.get('output', {}).get('save_predictions', True),
            predictions_dir=config_data.get('output', {}).get('predictions_dir', 'results/predictions'),
            log_level=config_data.get('output', {}).get('log_level', 'INFO'),
            explanation_verbosity=config_data.get('explanation_verbosity', 'standard'),
            models_dir=config_data.get('models_dir', 'models/reinforcement'),
            require_feature_schema=config_data.get('require_feature_schema', True),
            schema_check=config_data.get('schema_check', 'off'),  # [LL-1]
            survivor_source=config_data.get('survivor_source', 'intersection'),  # [W2]
            survivors_forward_file=config_data.get('survivors_forward_file', ''),
            survivors_reverse_file=config_data.get('survivors_reverse_file', ''),
            lottery_history_file=config_data.get('lottery_history_file', ''),
            upstream_config_file=upstream_config
        )
        cfg._config_hash_inputs = _config_hash_inputs
        cfg._b161_upstream = _b161_upstream
        return cfg
    
    def to_dict(self) -> Dict:
        """Export config to dict for serialization/logging"""
        return {
            'pool_size': self.pool_size,
            'min_confidence': self.min_confidence,
            'k': self.k,
            'confidence_threshold': self.confidence_threshold,
            'ensemble_mode': self.ensemble_mode,
            'use_global_features': self.use_global_features,
            'prng_type': self.prng_type,
            'mod': self.mod,
            'default_skip': self.default_skip,
            'use_dual_sieve': self.use_dual_sieve,
            'forward_weight': self.forward_weight,
            'bidirectional_bonus': self.bidirectional_bonus,
            'temporal_decay': self.temporal_decay,
            'recency_window': self.recency_window,
            'drift_sensitivity': self.drift_sensitivity,
            'min_survivor_history': self.min_survivor_history,
            'skip_mode_preference': self.skip_mode_preference,
            'explanation_verbosity': self.explanation_verbosity,
            'models_dir': self.models_dir,
            'require_feature_schema': self.require_feature_schema,
            # [LL-1] listed only when set, so default output is unchanged
            **({'schema_check': self.schema_check} if self.schema_check != 'off' else {}),
            # [W2] listed only when set, so default output is unchanged
            **({'survivor_source': self.survivor_source}
               if self.survivor_source != 'intersection' else {}),
        }


def setup_logging(config: PredictionConfig) -> logging.Logger:
    """Setup logging"""
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


# ============================================================================
# PREDICTION GENERATOR
# ============================================================================

class NNNormalisationError(RuntimeError):
    """[1b, owner 2026-11-26 17:16] Step 6 refuses a neural_net it cannot feed the way
    the net was trained: the input scaler (scaler_mean/scaler_scale) or the output
    un-scaling (y_mean/y_std) is absent, unusable, or the wrong width.

    Deliberately NOT a FileNotFoundError: __init__ swallows those and would go on to
    the mean fallback. CLI exit code: EXIT_NN_NORMALISATION_REFUSED.
    """


EXIT_NN_NORMALISATION_REFUSED = 4  # 3 = signal gate (below); any non-zero fails the step in WATCHER
EXIT_SEAL_REFUSED = 5  # [grading link] --seal-pool-ledger set and the pool cannot be sealed


class _CheckpointIdentityRefusal(Exception):
    """[hash policy B5-F2, Beta X-HASH-POLICY R1 Finding 2] the checkpoint bytes at the factory's
    path are not the ones the sidecar records (step5_identity.checkpoint_sha256): refused by
    name, with the same retirement as a digest mismatch. Raised at the checkpoint boundary,
    before the loader reads the file; the post-load B5 check stays as the second line."""


def _boundary_checkpoint_sha256(path, *, copy_to=None):
    """[hash policy B5-F2, attack s66x A1/A2] sha256 of the checkpoint bytes at the boundary. The
    B9 emit check's pattern (selfplay_orchestrator.py:1461-1489): O_NONBLOCK open, regular-file
    test, then the hash — so a FIFO, a device or a socket at the checkpoint path is refused by
    name (never opened blocking, never drained) and a directory or an unreadable file is refused
    the same way instead of a loader traceback. FileNotFoundError is raised unchanged: a
    checkpoint missing between resolve and open keeps the W3 "no model was loaded" path.
    [R4 fix, attack s68x S3] a read error while hashing a regular file (an OSError mid-hash,
    e.g. EIO) is refused by name too — the same refusal family as the open error, not a
    traceback."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as e:
        raise _CheckpointIdentityRefusal(
            f"the model checkpoint ({path}) could not be opened to hash "
            f"({type(e).__name__}: {e})")
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _CheckpointIdentityRefusal(
                f"the model checkpoint ({path}) is not a regular file; Step 6 refuses to "
                f"load a checkpoint it cannot hash")
        h = hashlib.sha256()
        with open(fd, "rb", closefd=False) as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                if copy_to is not None:
                    try:
                        copy_to.write(chunk)
                    except OSError as e:
                        raise _CheckpointIdentityRefusal(
                            f"could not write the private copy of {path} ({e.strerror or e})") from e
                h.update(chunk)
    except OSError as e:
        raise _CheckpointIdentityRefusal(
            f"the model checkpoint ({path}) could not be hashed "
            f"({type(e).__name__}: {e})")
    finally:
        os.close(fd)
    return h.hexdigest()


@contextlib.contextmanager
def _verified_checkpoint_copy(path, expected_sha256):
    """Keep the verified file private through both weight and scaler loading."""
    pending_signals = []
    can_interrupt = False

    def raise_signal(signum):
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + signum)

    def interrupt(signum, _frame):
        if not pending_signals:
            pending_signals.append(signum)
            if can_interrupt:
                raise_signal(signum)

    with contextlib.ExitStack() as cleanup:
        # Defer the default interrupts during folder creation and removal.
        # Leave any disposition already set by an embedder in place.
        if threading.current_thread() is threading.main_thread():
            for sig, default in ((signal.SIGINT, signal.default_int_handler),
                                 (signal.SIGTERM, signal.SIG_DFL)):
                if signal.getsignal(sig) == default:
                    cleanup.callback(signal.signal, sig, default)
                    signal.signal(sig, interrupt)
        try:
            folder = cleanup.enter_context(
                TemporaryDirectory(prefix=".step6-checkpoint-", dir=os.getcwd()))
        except OSError as e:
            raise _CheckpointIdentityRefusal(
                f"could not create the private copy of {path} ({e.strerror or e})") from e
        try:
            can_interrupt = True
            if pending_signals:
                raise_signal(pending_signals[0])
            copy_path = Path(folder) / Path(path).name
            try:
                with copy_path.open("xb") as dest:
                    sha = _boundary_checkpoint_sha256(path, copy_to=dest)
            except FileNotFoundError:
                raise
            except OSError as e:
                raise _CheckpointIdentityRefusal(
                    f"could not write the private copy of {path} ({e.strerror or e})") from e
            if expected_sha256 is not None and sha != expected_sha256:
                raise _CheckpointIdentityRefusal(
                    f"the model checkpoint ({path}, sha256 {sha[:12]}...) and its sidecar "
                    f"are from different generations (step5_identity.checkpoint_sha256 "
                    f"{expected_sha256[:12]}...)")
            yield str(copy_path), sha
        finally:
            # Defer before ExitStack enters __exit__, so a signal cannot skip its callbacks.
            can_interrupt = False
    if pending_signals:
        raise_signal(pending_signals[0])


class PredictionGenerator:
    """
    Generate Top-K predictions from survivor pools
    
    Whitepaper Compliance:
    - Section 1: Dual-sieve methodology
    - Section 2: Reinforcement signals from prediction quality
    - Section 4: ML feature integration (62 features)
    - Section 5: Forward-reverse-ML ensemble
    
    v6.0 Autonomy Compliance:
    - Signal quality gate from sidecar (does NOT recompute)
    - Per-survivor skip handling (respects hypothesis)
    - Feature schema enforcement (fails if missing)
    - Clean exit on degenerate signal (WATCHER decides recovery)
    """

    def __init__(self, config: PredictionConfig, logger: logging.Logger):
        sidecar_input = vars(config).pop("_step6_sidecar_input", None)
        strict_inputs = sidecar_input is not None
        self._consumed_checkpoint = (None, None)
        self.config = config
        self.logger = logger
        
        # Initialize survivor scorer (Whitepaper Section 4.1)
        self.scorer = SurvivorScorer(
            prng_type=config.prng_type,
            mod=config.mod
        )
        
        self.logger.info("PredictionGenerator initialized (v6.1)")
        self.logger.info(f"  PRNG: {config.prng_type}, mod={config.mod}")
        self.logger.info(f"  Pool size: {config.pool_size}, Top-K: {config.k}")
        self.logger.info(f"  Dual-sieve: {config.use_dual_sieve}")
        self.logger.info(f"  GPU: {GPU_AVAILABLE}")
        self.logger.info(f"  Feature schema required: {config.require_feature_schema}")

        # Model loading (Step 6 v6.1 - Signal Gate Fix)
        self.model = None
        self.model_meta = None
        self.model_checkpoint_path = None
        self.parent_run_id = None
        self.feature_names = None
        self._signal_gate_blocked = False
        self._signal_gate_result = None
        # Category B: scaler defaults (set properly after model load for NN)
        self._scaler_mean = None
        self._scaler_scale = None
        self._normalize_features = False
        self._scaler_absent_reason = None  # [1b] why load_nn_scaler returned no scaler
        self._scaler_n_clamped = 0         # [1b] stored scale values the loader's clamp replaced
        self.model_checkpoint_resolved = None  # [1b] resolved checkpoint source for diagnostics

        if MULTI_MODEL_AVAILABLE:
            # === STEP 1: Load sidecar metadata FIRST (no model yet) ===
            sidecar_path = Path(config.models_dir) / "best_model.meta.json"
            
            if strict_inputs:
                self.model_meta, self.model_meta_sha256 = sidecar_input
            else:
                if not sidecar_path.exists():
                    self.logger.error(f"Sidecar not found: {sidecar_path}")
                    raise FileNotFoundError(f"Required sidecar missing: {sidecar_path}")
                # [hash policy B6] parsed and hashed from one read
                self.model_meta, self.model_meta_sha256 = _read_json_hashed(sidecar_path)

            self.logger.info(f"  Sidecar loaded: {sidecar_path}")
            
            # === STEP 2a: Extract parent_run_id FIRST (before gate check) ===
            agent_meta = self.model_meta.get('agent_metadata', {})
            if strict_inputs and not isinstance(agent_meta, dict):
                raise _CheckpointIdentityRefusal("model sidecar agent_metadata must be an object")
            self.parent_run_id = agent_meta.get('run_id', None)
            if self.parent_run_id:
                self.logger.info(f"  Parent run ID: {self.parent_run_id}")
            
            # === STEP 2b: Check signal gate BEFORE model load ===
            sq = self.model_meta.get("signal_quality", {})
            if strict_inputs and not isinstance(sq, dict):
                raise _CheckpointIdentityRefusal("model sidecar signal_quality must be an object")
            prediction_allowed = sq.get("prediction_allowed", True)
            signal_status = sq.get("signal_status", "unknown")
            
            if sq:
                self.logger.info(f"  Signal quality: {signal_status}")
                self.logger.info(f"  Prediction allowed: {prediction_allowed}")
            else:
                self.logger.warning("  No signal_quality in sidecar (legacy model)")
            
            # === STEP 3: Gate if signal is degenerate ===
            if not prediction_allowed:
                self.logger.warning("=" * 60)
                self.logger.warning("SIGNAL QUALITY GATE - EARLY BLOCK")
                self.logger.warning("=" * 60)
                self.logger.warning(f"  Status: {signal_status}")
                self.logger.warning(f"  Model was not trained (degenerate signal)")
                self.logger.warning(f"  checkpoint_path: {self.model_meta.get('checkpoint_path')}")
                self.logger.warning("=" * 60)
                self.logger.warning("Skipping model load - no valid model exists")
                self.logger.warning("WATCHER AGENT will decide recovery action")
                self.logger.warning("=" * 60)
                
                # Store gate status for generate_predictions to handle
                self._signal_gate_blocked = True
                self._signal_gate_result = {
                    "status": "PREDICTION_SKIPPED",
                    "reason": signal_status,
                    "signal_quality": sq,
                    "data_context": self.model_meta.get("data_context", {}),
                    "explanation": "Model training skipped due to degenerate signal",
                    "recovery_authority": "WATCHER_AGENT",
                    "timestamp": datetime.now().isoformat()
                }
                return  # Exit __init__ without loading model
            
            # === STEP 4: Signal OK - now load model ===
            checkpoint_path = self.model_meta.get("checkpoint_path")
            if checkpoint_path is None and not strict_inputs:
                raise ValueError("checkpoint_path is null but prediction_allowed is True - sidecar inconsistent")
            # [s117a H2 + non-path checkpoint] refuse a checkpoint_path the loader cannot open as
            # spelled, before any read, whether or not the sidecar records step5_identity: a
            # non-str (an int, a list) raises a TypeError inside resolve/load, and a str not
            # encodable as UTF-8 (lone surrogates from a JSON \udcff escape naming a file with a
            # raw non-UTF-8 byte) passes the boundary (os.open encodes with surrogateescape and
            # hashes the right file) and then fails in the loader's strict UTF-8 encode
            # (UnicodeEncodeError). Both are refused by name with the same retirement and exit 1
            # as the checkpoint boundary refusals.
            if not isinstance(checkpoint_path, str):
                raise _CheckpointIdentityRefusal(
                    f"the model sidecar's checkpoint_path ({checkpoint_path!r}) is not a path "
                    f"(type {type(checkpoint_path).__name__}); Step 6 refuses to load a "
                    f"checkpoint it cannot verify")
            try:
                checkpoint_path.encode("utf-8")
            except UnicodeEncodeError:
                raise _CheckpointIdentityRefusal(
                    f"the model sidecar's checkpoint_path ({checkpoint_path!r}) is not UTF-8 "
                    f"encodable; Step 6 refuses to load a checkpoint it cannot open as spelled")
            if not checkpoint_path:
                # [s124b R2, attack s122c risk 2] an empty checkpoint_path looks like the
                # working directory to the resolve rule (Path("")), then fails in the loader:
                # refused by name like the other checkpoints the loader cannot open, whether
                # or not the sidecar records step5_identity.
                raise _CheckpointIdentityRefusal(
                    f"the model sidecar's checkpoint_path ({checkpoint_path!r}) is an empty "
                    f"path; Step 6 refuses to load a checkpoint it cannot open as spelled")

            # [hash policy B5-F2, Beta X-HASH-POLICY R1 Finding 2] the checkpoint boundary: hash
            # the bytes the factory will load, BEFORE the loader reads them, and refuse when they
            # are not the ones the sidecar records. A truncated or wrong-format replacement is
            # refused by name (with the same retirement as a digest mismatch) instead of a loader
            # traceback or crash, and the post-load B5 check never runs on it. The signal-gate
            # skip returned above and never reaches this.
            # [R3 fix, attack s66x A1/A2] a checkpoint that exists but cannot be hashed (unreadable,
            # a directory, a FIFO, any non-regular file) gets the same named refusal instead of a
            # loader traceback or block; _boundary_checkpoint_sha256 never opens it blocking.
            # A checkpoint the factory's rule cannot find (BundleError) keeps the W3 path: the
            # loader's FileNotFoundError leads to the "no model was loaded" refusal.
            # [R4 fix, attack s68x S1/S3] an unimportable models.inference_bundle and any other
            # resolve/hash OSError (a locked parent directory, a mid-hash read error) get the
            # same named refusal, retirement and exit 1; only FileNotFoundError keeps the W3 path.
            # [s124b R2, attack s122c risk 2] the boundary hash runs whether or not the sidecar
            # records step5_identity: without one, a FIFO, a device, a directory or an unreadable
            # file at checkpoint_path is still refused by name with the same retirement and
            # exit 1, instead of blocking the loader or a loader traceback. Only the digest
            # comparison stays gated on the recorded sha256.
            _pre_ck_path = None
            _pre_ck_sha = None
            _s5id = self.model_meta.get("step5_identity")
            _want_pre = _s5id.get("checkpoint_sha256") if isinstance(_s5id, dict) else None
            if strict_inputs and isinstance(_s5id, dict) and "checkpoint_sha256" in _s5id \
                    and not _b161_is_sha256(_want_pre):
                raise _CheckpointIdentityRefusal(
                    "model sidecar requires step5_identity.checkpoint_sha256")
            # [R4 fix, attack s68x S1] the import sits in its own try: the BundleError
            # clauses below are only evaluated once it succeeded, so an ImportError
            # reaches the named refusal instead of UnboundLocalError
            try:
                from models.inference_bundle import BundleError, resolve_checkpoint_path
            # [R5 fix, attack s70x H1] any exception while the module body runs (a
            # SyntaxError from a partial deploy, a RuntimeError), not only ImportError
            except Exception as e:
                raise _CheckpointIdentityRefusal(
                    f"the model checkpoint ({checkpoint_path}) could not be verified: "
                    f"models.inference_bundle is not importable ({type(e).__name__}: {e})")
            try:
                _pre_ck_path = resolve_checkpoint_path(config.models_dir, self.model_meta)
                if not strict_inputs:
                    _pre_ck_sha = _boundary_checkpoint_sha256(_pre_ck_path)
            except _CheckpointIdentityRefusal:
                raise
            except (BundleError, FileNotFoundError) as e:
                if strict_inputs:
                    raise _CheckpointIdentityRefusal(f"model checkpoint cannot be resolved: {e}") from e
                # a missing checkpoint keeps the W3 "no model was loaded" path
                _pre_ck_path = None
                _pre_ck_sha = None
            except OSError as e:
                # [R4 fix, attack s68x S3] any other error while resolving the recorded
                # checkpoint (a locked parent directory's PermissionError) is refused by
                # name with the same retirement and exit 1 as a digest mismatch
                raise _CheckpointIdentityRefusal(
                    f"the model checkpoint ({checkpoint_path}) could not be verified "
                    f"({type(e).__name__}: {e})")
            if _pre_ck_sha is not None and isinstance(_want_pre, str) and _pre_ck_sha != _want_pre:
                raise _CheckpointIdentityRefusal(
                    f"the model checkpoint ({_pre_ck_path}, sha256 {_pre_ck_sha[:12]}...) "
                    f"is not the one Step 5 recorded (sidecar "
                    f"step5_identity.checkpoint_sha256 {_want_pre[:12]}...); the model file "
                    f"and its sidecar are from different generations")

            private_path = None
            try:
                if strict_inputs:
                    checkpoint_input = _verified_checkpoint_copy(_pre_ck_path, _want_pre)
                else:
                    checkpoint_input = contextlib.nullcontext((None, None))
                with checkpoint_input as (private_path, private_sha):
                    load_options = {"metadata": self.model_meta, "checkpoint_path": private_path} \
                        if strict_inputs else {}
                    self.model, _ = load_model_from_sidecar(
                        models_dir=config.models_dir,
                        device="cuda" if GPU_AVAILABLE else "cpu",
                        **load_options
                    )
                    model_type_loaded = self.model_meta.get('model_type', 'unknown')
                    source = f" from {_pre_ck_path}" if strict_inputs else ""
                    self.logger.info(f"  Model loaded: {model_type_loaded}{source}")
                    self.model_checkpoint_path = checkpoint_path
                    if model_type_loaded == 'neural_net':
                        # [1b] Read the scaler from the file the weights came from.
                        if private_path is None:
                            from models.inference_bundle import resolve_checkpoint_path
                            self.model_checkpoint_resolved = resolve_checkpoint_path(
                                config.models_dir, self.model_meta)
                        else:
                            self.model_checkpoint_resolved = _pre_ck_path
                        try:
                            self._load_nn_scaler(private_path or self.model_checkpoint_resolved)
                        except Exception as e:
                            detail = str(e)
                            if strict_inputs:
                                detail = detail.replace(private_path, _pre_ck_path)
                            raise self._nn_refusal(
                                "the input scaler could not be read from the checkpoint "
                                f"({type(e).__name__}: {detail}).")
                if strict_inputs:
                    # Keep the public source path for provenance and the digest of the copy.
                    self._consumed_checkpoint = (_pre_ck_path, private_sha)

                # v6.0: Extract and validate feature schema
                fs = self.model_meta.get("feature_schema", {})
                self.feature_names = fs.get("per_seed_feature_names", fs.get("feature_names", []))
                
                if self.feature_names:
                    self.logger.info(f"  Feature schema: {len(self.feature_names)} features")
                elif config.require_feature_schema:
                    raise ValueError("Feature schema required but not found in sidecar!")
                else:
                    self.logger.warning("  No feature schema in sidecar - using alphabetical fallback (UNSAFE)")

                # [1b] a neural_net is scored only with its training normalisation
                if model_type_loaded == 'neural_net':
                    self._require_nn_normalisation()
                    
            except NNNormalisationError as e:
                self.logger.error("=" * 60)
                self.logger.error("STEP 6 REFUSED - NEURAL NET NORMALISATION")
                self.logger.error("=" * 60)
                for line in str(e).splitlines():
                    self.logger.error(f"  {line}")
                self.logger.error("=" * 60)
                raise
            except _CheckpointIdentityRefusal:
                raise
            except Exception as e:
                if strict_inputs:
                    detail = str(e)
                    if private_path is not None:
                        detail = detail.replace(private_path, _pre_ck_path)
                    raise _CheckpointIdentityRefusal(
                        f"model checkpoint ({_pre_ck_path}) could not be loaded "
                        f"({type(e).__name__}: {detail})") from e
                if isinstance(e, FileNotFoundError):
                    self.logger.warning(f"  Model not found: {e}")
                else:
                    self.logger.error(f"  Model loading failed: {e}")
                    raise

    # =========================================================================
    # SIGNAL QUALITY GATE (v6.0 - Team Beta Approved)
    # =========================================================================
    
    def _load_nn_scaler(self, checkpoint_path: str):
        """
        Category B Phase 3: Load scaler parameters from NN checkpoint.
        
        Args:
            checkpoint_path: Resolved checkpoint or verified copy used by the model loader.
        
        [LL-6] The body moved, unchanged, to models.inference_bundle.load_nn_scaler
        so Step 6 and the Chapter 13 attribution path read the scaler with ONE
        function. Same rules, same log lines, same resulting attributes.
        """
        from models.inference_bundle import load_nn_scaler
        sc = load_nn_scaler(checkpoint_path, self.logger)
        if sc["normalize_features"]:
            self._scaler_mean = sc["scaler_mean"]
            self._scaler_scale = sc["scaler_scale"]
            self._normalize_features = True
        self._scaler_absent_reason = sc.get("reason")
        self._scaler_n_clamped = int(sc.get("n_clamped", 0) or 0)
        # [B150 r2 s475a] Step 5 --nn-nan-fill on: fill as training did; absent (off, older checkpoint): no fill
        self._nan_fill = sc.get("nan_fill")
        self._nan_fill_zero_columns = list(sc.get("nan_fill_zero_columns") or [])
        self._b150_scaler_read = sc   # [B150 s512a] what the checkpoint held, for nan_fill_problem

    def _nn_refusal(self, what: str) -> "NNNormalisationError":
        meta = self.model_meta or {}
        return NNNormalisationError(
            f"neural_net refused: {what}\n"
            f"checkpoint_path (as written in the sidecar): {self.model_checkpoint_path}\n"
            f"checkpoint file read: {getattr(self, 'model_checkpoint_resolved', None)}\n"
            f"sidecar: {Path(self.config.models_dir) / 'best_model.meta.json'}\n"
            "Step 6 does not score a neural net on inputs or outputs it was not trained on. "
            "Retrain the net in Step 5 (input and target normalisation are saved in the "
            "checkpoint), or point the sidecar at the checkpoint that holds them."
            + (f"\nsidecar model_type: {meta.get('model_type')}" if meta else ""))

    def _require_nn_normalisation(self):
        """
        [1b, owner 2026-11-26 17:16: "lets make production quality code"]
        Refuse a neural_net unless Step 6 can apply the normalisation the net was
        trained with. Replaces the best-effort rule (warn, then score unscaled).
        Same conditions as the walk-forward harness's lead rule of 2026-11-23
        (scripts/diagnostics/e2e_vote_harness.py, check_nn_normalisation):
          - the input scaler was loaded from the checkpoint;
          - its width equals the sidecar's feature count (when the sidecar names features);
          - its values are finite;
          - the wrapper loaded y_mean and y_std, finite, y_std > 0
            (models/wrappers/neural_net_wrapper.py: predict() un-scales only when present).
        Called for model_type == 'neural_net' only. Tree models never reach it.
        """
        import math
        from models.inference_bundle import SCALER_ABSENT_REASONS
        m, sc = self._scaler_mean, self._scaler_scale
        if not self._normalize_features or m is None or sc is None:
            why = SCALER_ABSENT_REASONS.get(self._scaler_absent_reason,
                                            f"no scaler loaded ({self._scaler_absent_reason})")
            raise self._nn_refusal(f"the input scaler was not loaded: {why}.")
        # [B150 s512a, Beta R1 Q3] a sidecar that declares --nn-nan-fill on needs the fill policy and the zero-column
        # list from the checkpoint read
        from models.inference_bundle import nan_fill_problem
        _nf_why = nan_fill_problem(self.model_meta, getattr(self, '_b150_scaler_read', None) or {})
        if _nf_why:
            raise self._nn_refusal(_nf_why + ".")
        n_clamped = getattr(self, "_scaler_n_clamped", 0)
        if n_clamped:
            # checked on what the checkpoint STORES: training replaces a zero scale with 1.0
            # before it saves (train_single_trial.py), so a stored value below 1e-12 is damage
            # or a scale the loader's clamp would not reproduce; 1.0 in its place is not the
            # training transform
            raise self._nn_refusal(
                f"the checkpoint's scaler_scale holds {n_clamped} value(s) below 1e-12 "
                "(zero, negative or damaged); the net was not trained with such a scale.")
        if getattr(m, "ndim", 1) != 1 or getattr(sc, "ndim", 1) != 1:
            raise self._nn_refusal("the input scaler arrays are not one-dimensional.")
        names = self.feature_names or []
        if names and (len(m) != len(names) or len(sc) != len(names)):
            raise self._nn_refusal(
                f"the input scaler has {len(m)} mean / {len(sc)} scale values but the sidecar "
                f"names {len(names)} features.")
        if not (np.all(np.isfinite(m)) and np.all(np.isfinite(sc))):
            raise self._nn_refusal("the input scaler holds values that are not finite.")
        ym = getattr(self.model, "_y_mean", None)
        ys = getattr(self.model, "_y_std", None)
        if ym is None or ys is None:
            absent = " and ".join(n for n, v in (("y_mean", ym), ("y_std", ys)) if v is None)
            raise self._nn_refusal(
                f"the checkpoint has no y_mean/y_std pair (missing: {absent}), so predictions "
                "cannot be put back on the training target's scale.")
        try:
            usable = math.isfinite(float(ym)) and math.isfinite(float(ys)) and float(ys) > 0
        except (TypeError, ValueError):
            usable = False
        if not usable:
            raise self._nn_refusal(f"y_mean/y_std are not usable: {ym!r}/{ys!r}.")
        self.logger.debug(f"  [1b] NN normalisation present: scaler {len(m)} features, "
                         f"y_mean={float(ym):.6f} y_std={float(ys):.6f}")

    def _get_signal_explanation(self, status: str) -> str:
        """
        Human-readable explanation for signal status.
        """
        explanations = {
            "degenerate": "All targets identical. Model learned trivial solution. No forward generalization detected.",
            "sparse": "Very few non-zero targets (<0.1%). Signal too sparse for reliable predictions.",
            "below_baseline": "Signal below random baseline. Hypothesis likely incorrect.",
            "no_data": "No training samples available. Cannot make predictions.",
            "unknown": "Signal quality not declared by Step 5. Sidecar may be outdated."
        }
        return explanations.get(status, f"Unrecognized signal status: {status}")

    def _check_signal_gate(self) -> Optional[Dict]:
        """
        Preflight signal quality gate.
        
        Architectural Rule (Team Beta v2.1):
            "Learning steps declare signal quality; execution steps act only on 
             declared usable signals; control agents decide recovery."
        
        Step 6 consumes signal_quality from sidecar.
        Step 6 does NOT recompute - trusts Step 5's assessment.
        WATCHER AGENT decides recovery actions.
        
        Returns:
            None if prediction is allowed
            Dict with skip result if prediction is blocked
        """
        if not self.model_meta:
            self.logger.warning("No model metadata available - skipping signal gate")
            return None
        
        sq = self.model_meta.get("signal_quality")
        
        if sq is None:
            self.logger.warning("No signal_quality in sidecar - assuming usable (legacy model)")
            return None
        
        # Use explicit boolean gate (Team Beta Refinement #2)
        prediction_allowed = sq.get("prediction_allowed", True)
        signal_status = sq.get("signal_status", "unknown")
        
        if not prediction_allowed:
            self.logger.warning("=" * 60)
            self.logger.warning("SIGNAL QUALITY GATE BLOCKED")
            self.logger.warning("=" * 60)
            self.logger.warning(f"  Status: {signal_status}")
            self.logger.warning(f"  Target: {sq.get('target_name', 'unknown')}")
            self.logger.warning(f"  Unique values: {sq.get('unique_target_values', '?')}")
            self.logger.warning(f"  Variance: {sq.get('target_variance', '?')}")
            self.logger.warning(f"  Non-zero ratio: {sq.get('nonzero_ratio', '?')}")
            self.logger.warning(f"  Sample count: {sq.get('sample_count', '?')}")
            self.logger.warning(f"  Derived by: {sq.get('derived_by', '?')}")
            self.logger.warning("=" * 60)
            self.logger.warning("WATCHER AGENT will decide recovery action")
            self.logger.warning("=" * 60)
            
            return {
                "status": "prediction_skipped",
                "reason": signal_status,
                "prediction_allowed": False,
                "diagnostics": sq,
                "explanation": self._get_signal_explanation(signal_status),
                "recovery_authority": "WATCHER_AGENT",
                "timestamp": datetime.now().isoformat()
            }
        
        # Signal is usable
        self.logger.info(f"Signal quality gate PASSED: {signal_status}")
        self.logger.info(f"  Confidence: {sq.get('signal_confidence', '?')}")
        self.logger.info(f"  Non-zero ratio: {sq.get('nonzero_ratio', '?')}")
        return None

    # =========================================================================
    # PER-SURVIVOR SKIP EXTRACTION (v6.0 - P0 Fix)
    # =========================================================================
    
    def _get_survivor_skip(self, survivor: Union[int, Dict], fallback_skip: int) -> int:
        """
        Extract skip value from survivor metadata.
        
        Each survivor may have been discovered with a DIFFERENT skip value.
        Using a single global skip will generate wrong predictions.

        [W2] survivor_source 'scored': the one Step 3 rule,
        holdout_quality.get_survivor_skip(features) (skip_best, then skip_min, else 0).
        A variable-skip row votes with one skip value (S2.7 shortcut, TODO #6).

        [fix 3] Called unbound with self=None (utils/step1_screen.py:299,
        scripts/diagnostics/e2e_step5_ranker.py:181) or on a stub with no config: that is
        the default 'intersection' rule, today's behaviour.
        """
        _cfg = getattr(self, 'config', None)
        if getattr(_cfg, 'survivor_source', 'intersection') == 'scored':
            from holdout_quality import get_survivor_skip
            feats = survivor.get('features', {}) if isinstance(survivor, dict) else {}
            return get_survivor_skip(feats if isinstance(feats, dict) else {})
        if isinstance(survivor, dict):
            # Try multiple possible locations for skip
            skip = survivor.get('skip')
            if skip is not None:
                return int(skip)
            
            metadata = survivor.get('metadata', {})
            skip = metadata.get('skip')
            if skip is not None:
                return int(skip)
            
            features = survivor.get('features', {})
            skip = features.get('skip_hypothesis')
            if skip is not None:
                return int(skip)
        
        return fallback_skip

    # =========================================================================
    # MAIN PREDICTION METHOD
    # =========================================================================

    def generate_predictions(
        self,
        survivors_forward: List[Union[int, Dict]],
        lottery_history: List[int],
        survivors_reverse: Optional[List[Union[int, Dict]]] = None,
        k: Optional[int] = None
    ) -> Dict:
        """
        Generate Top-K predictions from survivors
        
        v6.1 Compliance:
        - Early signal gate check (blocked in __init__)
        - Signal quality gate (blocks if degenerate)
        - Per-survivor skip handling
        - Feature schema enforcement
        """
        k = k or self.config.k
        self._last_pool = None  # [grading link] filled by _build_prediction_pool
        
        # =====================================================================
        # v6.1: EARLY SIGNAL GATE CHECK (blocked during __init__)
        # =====================================================================
        if self._signal_gate_blocked:
            self.logger.warning("=" * 60)
            self.logger.warning("PREDICTION_SKIPPED - Signal gate blocked during init")
            self.logger.warning("=" * 60)
            
            if self.config.save_predictions:
                self._save_predictions(self._signal_gate_result)
            return self._signal_gate_result
        # =====================================================================
        
        # =====================================================================
        # SIGNAL QUALITY GATE (Team Beta Approved v2.1)
        # =====================================================================
        skip_result = self._check_signal_gate()
        if skip_result:
            if self.config.save_predictions:
                self._save_predictions(skip_result)
            return skip_result
        # =====================================================================
        
        self.logger.info(f"Generating {k} predictions from {len(survivors_forward)} survivors")
        
        # Dual-sieve methodology
        method = 'forward_only'
        working_survivors = survivors_forward
        scored = getattr(self.config, 'survivor_source', 'intersection') == 'scored'
        
        if scored:
            # [W2] Step 3's scored rows: Step 3's input was already the bidirectional set
            # (agent_manifests/full_scoring.json), and compute_dual_sieve_intersection would
            # coerce dict rows to integers. No intersection, stored features only.
            method = 'scored_rows'
            self.logger.info(f"Survivor source: scored ({len(survivors_forward)} rows, no intersection)")
        elif survivors_reverse and self.config.use_dual_sieve:
            self.logger.info(f"Dual-sieve mode: {len(survivors_reverse)} reverse survivors")
            method = 'dual_sieve'
            
            intersection_result = self.scorer.compute_dual_sieve_intersection(
                survivors_forward, survivors_reverse
            )
            
            if intersection_result["intersection"]:
                self.logger.info(f"Using intersection: {len(intersection_result['intersection'])} survivors")
                working_survivors = intersection_result["intersection"]
            else:
                self.logger.warning("No intersection! Using forward survivors only")
        
        # Build prediction pool
        self.logger.info("Building prediction pool...")
        
        pool_result = self._build_prediction_pool(
            survivors=working_survivors,
            lottery_history=lottery_history,
            pool_size=self.config.pool_size
        )
        
        predictions_list = pool_result.get('predictions', [])
        
        if not predictions_list:
            self.logger.warning("No predictions generated!")
            return {
                'predictions': [],
                'confidence_scores': [],
                'metadata': {
                    'error': 'No predictions generated',
                    'method': method
                }
            }
        
        self.logger.info(f"Pool generated {len(predictions_list)} predictions")
        
        # Process predictions and compute confidence scores
        import math
        
        pool_predictions = pool_result.get('predictions', [])
        pool_scores = pool_result.get('confidence_scores', [])
        
        predictions = []
        raw_scores = []
        
        for i, pred in enumerate(pool_predictions[:k]):
            if isinstance(pred, dict):
                predictions.append(int(pred.get('next_prediction', pred.get('prediction', 0))))
                raw_scores.append(float(pred.get('raw_score', pred.get('confidence', 0.0))))
            else:
                predictions.append(int(pred))
                if i < len(pool_scores):
                    raw_scores.append(float(pool_scores[i]))
        
        n = min(len(predictions), len(raw_scores))
        predictions = predictions[:n]
        raw_scores = raw_scores[:n]
        
        # Compute score statistics
        score_stats = {}
        confidences = []
        normalized = []
        
        if raw_scores:
            n_scores = len(raw_scores)
            mn, mx = min(raw_scores), max(raw_scores)
            mean_score = sum(raw_scores) / n_scores
            var = sum((x - mean_score) ** 2 for x in raw_scores) / max(1, n_scores - 1)
            std = math.sqrt(var)
            
            score_stats = {
                'raw_min': float(mn),
                'raw_max': float(mx),
                'raw_mean': float(mean_score),
                'raw_std': float(std),
                'raw_unique': len(set(raw_scores))
            }
            
            if score_stats['raw_unique'] == 1 or std < 1e-9:
                self.logger.warning('Model outputs are constant; confidence set to 0.5 for all')
            
            if mx > 0:
                normalized = [x / mx for x in raw_scores]
            else:
                normalized = [0.0] * len(raw_scores)
            
            eps = 1e-12
            if std < 1e-9 or abs(mx - mn) < eps:
                confidences = [0.5] * len(raw_scores)
            else:
                def sigmoid(z):
                    z = max(-20.0, min(20.0, z))
                    return 1.0 / (1.0 + math.exp(-z))
                confidences = [sigmoid((x - mean_score) / (std + eps)) for x in raw_scores]
        else:
            self.logger.warning('No raw scores from pool - using neutral confidence')
            confidences = [0.5] * len(predictions)
            normalized = [0.5] * len(predictions)
            raw_scores = [0.0] * len(predictions)
        
        # Build result
        result = {
            'status': 'success',
            'predictions': predictions,
            'raw_scores': raw_scores,
            'confidence_scores': confidences,
            'confidence_scores_normalized': normalized,
            'metadata': {
                'method': method,
                'pool_size': self.config.pool_size,
                'k': k,
                'forward_count': len(survivors_forward),
                'reverse_count': len(survivors_reverse) if survivors_reverse else 0,
                'intersection_count': len(working_survivors),
                'prng_type': self.config.prng_type,
                'mod': self.config.mod,
                'default_skip': self.config.default_skip,
                'dual_sieve': self.config.use_dual_sieve,
                'gpu_available': GPU_AVAILABLE,
                'model_type': pool_result.get('model_type', 'unknown'),
                'feature_count': pool_result.get('total_features', 0),
                'timestamp': datetime.now().isoformat(),
                'score_stats': score_stats,
                'version': '6.0',
                # [W2] listed only when set, so default output is unchanged
                **({'survivor_source': 'scored'} if scored else {}),
            }
        }
        
        if self.config.save_predictions:
            self._save_predictions(result)
        
        return result

    def _empty_pool_result(self) -> Dict:
        """Return empty result structure."""
        return {
            "predictions": [],
            "confidence_scores": [],
            "survivor_count": 0,
            "pool_size": 0,
            "mean_confidence": 0.0,
            "model_type": None,
            "total_features": 0
        }

    def _build_prediction_pool(
        self,
        survivors: List[Union[int, Dict]],
        lottery_history: List[int],
        pool_size: int = 10
    ) -> Dict:
        """
        Build prediction pool using trained model.
        
        v6.0 Changes:
        - Per-survivor skip handling
        - Feature schema enforcement
        - Removed unused global_values parameter
        """
        if not survivors:
            return self._empty_pool_result()

        # v6.0: Enforce feature schema
        if self.config.require_feature_schema and not self.feature_names:
            self.logger.error("Feature schema required but not available!")
            raise ValueError(
                "Feature schema required in sidecar for prediction. "
                "Set require_feature_schema=False to allow unsafe fallback."
            )

        # [LL-1] schema check (off by default): the sidecar's names must hash to
        # its own hash and be present in every input row (no silent 0.0 fill).
        if getattr(self.config, 'schema_check', 'off') != 'off':
            from models.feature_manifest import check_rows_against_schema
            _fs = (getattr(self, 'model_meta', None) or {}).get("feature_schema", {})
            # the hash belongs to feature_names; a legacy per_seed_feature_names
            # list has no hash of its own, so its hash test is skipped (recorded)
            _exp = (_fs.get("feature_schema_hash")
                    if list(self.feature_names or []) == list(_fs.get("feature_names", []))
                    else "n/a:per_seed_feature_names")
            self.schema_check_report = check_rows_against_schema(
                self.feature_names, _exp,
                (s for s in survivors if isinstance(s, dict)),
                mode=self.config.schema_check, logger=self.logger)

        # Build feature matrix with per-survivor skip tracking
        X_list = []
        survivor_data = []
        
        for survivor in survivors:
            if isinstance(survivor, dict):
                seed = survivor["seed"]
                features = survivor.get("features", {})
            elif isinstance(survivor, (int, np.integer)):
                seed = int(survivor)
                features = self.scorer.extract_ml_features(
                    seed, lottery_history, 
                    skip=self._get_survivor_skip(survivor, self.config.default_skip)
                )
            else:
                self.logger.warning(f"Skipping invalid survivor type: {type(survivor)}")
                continue

            survivor_skip = self._get_survivor_skip(survivor, self.config.default_skip)

            if self.feature_names:
                row = [float(features.get(name, 0.0)) for name in self.feature_names]
            else:
                row = [float(v) for k, v in sorted(features.items()) 
                       if k not in ("score", "confidence", "seed", "skip")]

            X_list.append(row)
            survivor_data.append((seed, survivor_skip, survivor))

        if not X_list:
            return self._empty_pool_result()

        X = np.array(X_list, dtype=np.float32)
        self.logger.debug(f"Feature matrix shape: {X.shape}")

        # Category B: Apply scaler normalization ONLY for neural_net
        # Fix 3A-4: explicit model_type gate prevents accidental cross-model normalization
        # [1b] a loaded neural_net is never scored unscaled: no scaler or a width
        # mismatch refuses here (it used to warn and score the raw matrix).
        if self.model is not None and (self.model_meta or {}).get("model_type") == "neural_net":
            if (not getattr(self, '_normalize_features', False)
                    or self._scaler_mean is None or self._scaler_scale is None):
                raise self._nn_refusal("the input scaler is not loaded at scoring time.")
            if X.shape[1] != len(self._scaler_mean):
                raise self._nn_refusal(
                    f"the feature matrix has {X.shape[1]} columns but the input scaler has "
                    f"{len(self._scaler_mean)}.")
            _b150_raw = X
            X = (X - self._scaler_mean) / self._scaler_scale
            if getattr(self, '_nan_fill', None):   # [B150 r2] Step 5 --nn-nan-fill on: fill as training did
                from utils.nn_nan_fill import fill_scaled
                X, _b150_filled = fill_scaled(_b150_raw, X, self._nan_fill,
                                              getattr(self, '_nan_fill_zero_columns', None))
                if _b150_filled:
                    self.logger.warning(f"[B150] NN NaN fill: {_b150_filled} input cell(s) set to the train mean "
                                        f"(0 after scaling), as in training")
            self.logger.debug(f"[CAT-B] Applied input normalization to {X.shape[0]} samples")

        # Score using model or fallback
        if self.model is not None:
            predicted_quality = self.model.predict(X)
            model_type = self.model_meta.get("model_type", "unknown")
        else:
            self.logger.warning("No model loaded - using mean fallback")
            predicted_quality = np.mean(X, axis=1)
            model_type = "fallback_mean"

        # Rank and generate predictions
        ranked_idx = np.argsort(predicted_quality)[::-1]
        predictions = []
        confidences = []
        _pool_seeds, _pool_skips = [], []
        next_idx = len(lottery_history)
        aligned = _places_of([row for _, _, row in survivor_data], self.model_meta) is not None   # sequence_alignment

        for idx in ranked_idx[:pool_size]:
            seed, survivor_skip, survivor = survivor_data[idx]
            quality = float(predicted_quality[idx])
            
            # v6.0: Use per-survivor skip for sequence generation
            if aligned:     # the output at the survivor's own place for the next draw (utils/sequence_alignment.py)
                from utils.sequence_alignment import votes_at
                survivor_skip = survivor["sequence_alignment"]["continuation"]["gap"]
                seq = {next_idx: int(votes_at([survivor], [next_idx])[0, 0])}
            else:
                seq = self.scorer._generate_sequence(seed, next_idx + 1, skip=survivor_skip)
            
            if aligned or len(seq) > next_idx:
                predictions.append(int(seq[next_idx]))
                confidences.append(quality)
                _pool_seeds.append(int(seed))
                _pool_skips.append(int(survivor_skip))
            else:
                self.logger.warning(f"Sequence too short for seed {seed} with skip {survivor_skip}")

        # [grading link] the full ranked pool (pool_size votes), read by the sealed-pool writer
        self._last_pool = {"predictions": list(predictions), "seeds": _pool_seeds,
                           "skips": _pool_skips, "model_type": model_type}

        return {
            "predictions": predictions,
            "confidence_scores": confidences,
            "survivor_count": len(survivors),
            "pool_size": len(predictions),
            "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
            "model_type": model_type,
            "total_features": X.shape[1] if len(X_list) > 0 else 0
        }

    def extract_features_batch(
        self,
        survivors: List[int],
        lottery_history: List[int],
        forward_survivors: Optional[List[int]] = None,
        reverse_survivors: Optional[List[int]] = None
    ) -> List[Dict]:
        """Extract ML features for batch of survivors"""
        self.logger.info(f"Extracting features for {len(survivors)} survivors...")
        
        features_list = []
        
        for survivor in survivors:
            if isinstance(survivor, dict):
                seed = survivor["seed"]
                skip = self._get_survivor_skip(survivor, self.config.default_skip)
            else:
                seed = int(survivor)
                skip = self.config.default_skip
            
            features = self.scorer.extract_ml_features(
                seed=seed,
                lottery_history=lottery_history,
                forward_survivors=forward_survivors,
                reverse_survivors=reverse_survivors,
                skip=skip
            )
            features_list.append(features)
        
        self.logger.info(f"Extracted {len(features_list)} feature sets")
        return features_list

    def _save_predictions(self, result: Dict):
        """Save predictions to JSON with agent metadata
        
        Canonical output: predictions/next_draw_prediction.json
        Archive (optional): predictions/history/predictions_YYYYMMDD_HHMMSS.json
        
        Per Team Beta ruling (2026-01-28): WATCHER only validates canonical path.
        """
        # Canonical output path (WATCHER contract)
        canonical_dir = Path("predictions")
        canonical_dir.mkdir(parents=True, exist_ok=True)
        canonical_path = canonical_dir / "next_draw_prediction.json"
        
        # Archive path (for history, not orchestration)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        history_dir = canonical_dir / "history"
        history_dir.mkdir(parents=True, exist_ok=True)
        history_path = history_dir / f"predictions_{timestamp}.json"
        
        filepath = canonical_path  # For downstream compatibility

        avg_conf = 0.5
        if result.get('confidence_scores'):
            avg_conf = sum(result['confidence_scores']) / len(result['confidence_scores'])

        num_predictions = len(result.get('predictions', []))
        
        status = result.get('status', 'unknown')
        if status == 'prediction_skipped':
            reasoning = f"Prediction skipped: {result.get('reason', 'unknown')}"
        else:
            reasoning = f"Generated {num_predictions} predictions with avg confidence {avg_conf:.4f}"

        if self._consumed_checkpoint[1] is not None:
            step5_identity = self.model_meta.get("step5_identity")
            if not isinstance(step5_identity, dict) or "checkpoint_sha256" not in step5_identity:
                reasoning += ". The model sidecar has no Step 5 checkpoint SHA-256."

        # [hash policy B6] the files this run actually read, each with its sha256, after the two
        # legacy entries (kept unchanged). Set by main(); an in-process caller adds nothing.
        # [R2 fix, Finding 3] the first entries are the config files from_json parsed
        # (step6_config, then upstream_config when it loaded), hashed from the same bytes.
        _read = [{"file": _input_path_for_record(fp), "hash": "sha256:" + sha, "required": True, "role": role}
                 for role, fp, sha in (getattr(self, '_hash_inputs', None) or []) if sha]
        result = inject_agent_metadata(
            result,
            inputs=[
                {"file": self.model_checkpoint_path or "models/reinforcement/best_model.meta.json", "required": True},
                {"file": "survivors_with_scores.json", "required": True}
            ] + _read,
            outputs=[str(filepath)],
            parent_run_id=self.parent_run_id,
            pipeline_step=6,
            follow_up_agent=None,
            confidence=avg_conf,
            suggested_params=None,
            reasoning=reasoning
        )

        # Save canonical (WATCHER validates this)
        with open(filepath, 'w') as f:
            json.dump(result, f, indent=2)
        self.logger.info(f"Saved predictions to {filepath}")
        
        # Save to history archive (non-contractual)
        with open(history_path, 'w') as f:
            json.dump(result, f, indent=2)
        self.logger.debug(f"Archived to {history_path}")


# ============================================================================
# CLI INTERFACE
# ============================================================================
def _places_of(rows, model_meta=None, sessions=None):
    """The places that Step 3 gave these survivors (utils/sequence_alignment.py), or None: sequence_alignment is off.
    ValueError: a place that is damaged or does not fit the model's record or the history's sessions."""
    context = (model_meta or {}).get("data_context") or {}
    if "sequence_alignment" in context or any(isinstance(r, dict) and "sequence_alignment" in r for r in rows):
        from utils.sequence_alignment import places_for
        return places_for(rows, context, sessions)


def _places_here(rows, history_rows):
    """For Step 6's own run: _places_of, and the rows must be what this folder is set up with (sequence_alignment).
    A folder where nothing names the setting and rows without a place: None. ValueError: refused."""
    sessions = None
    if history_rows and all(isinstance(r, dict) and "session" in r for r in history_rows):
        sessions = {r["session"] for r in history_rows}
    places = _places_of(rows, sessions=sessions)
    from utils.sequence_alignment import setting_of
    aligned = setting_of(".") == "practice"
    if aligned and places is None:
        raise ValueError("this practice keeps each survivor's place on the draws (sequence_alignment) and these "
                         "survivors carry none")
    if places is not None and not aligned:
        raise ValueError("these survivors carry a place on the draws (sequence_alignment) and this folder is not "
                         "set up with it")
    return places


def _retire_canonical_prediction(logger):
    """[1b] After a refusal: move predictions/next_draw_prediction.json (an EARLIER run's
    output) into predictions/history/, unchanged. Returns the new path, or None when there
    was no canonical file. The canonical path is the one _save_predictions writes."""
    canonical = Path("predictions") / "next_draw_prediction.json"
    if not canonical.exists():
        return None
    history_dir = canonical.parent / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = history_dir / f"retired_after_refusal_{stamp}_next_draw_prediction.json"
    canonical.replace(target)
    logger.error(f"STEP 6 REFUSED: the earlier {canonical} was moved to {target}; "
                 "it is not this run's output")
    return target


def _checkpoint_boundary_refusal(logger, reason):
    """[hash policy B5-F2, Beta X-HASH-POLICY R1 Finding 2] the refusal for a checkpoint that
    fails at the boundary check: the same retirement, refusal line and exit code as a B5 digest
    mismatch (an earlier run's canonical file is moved aside, as the [1b] refusal does)."""
    _retire_canonical_prediction(logger)
    logger.error(f"STEP 6 REFUSED: {reason}")
    print(f"STEP 6 REFUSED: {reason}", file=sys.stderr)
    return 1


def _config_refusal(reason):
    """[s117a A6/S5] the refusal for a named config that cannot be read or parsed: the earlier
    canonical prediction (if any) is retired unchanged, one refusal line on stderr, exit 1 —
    the same family as the checkpoint refusals. Runs before setup_logging, so the module logger
    (lastResort handler) carries the retirement line. Only absence keeps today's defaults."""
    _retire_canonical_prediction(logging.getLogger(__name__))
    print(f"STEP 6 REFUSED: {reason}", file=sys.stderr, flush=True)
    return 1


def _log_absent_config_reason(setting, value):
    """[s125b, owner ruling 2026-12-07
    (logs/e2e_session/OWNER_RULING_step6_absent_config_log_20261207.txt)] one stdout line for a
    named config setting that came back absent: it names the setting, the value given and why it
    counts as absent — an empty value, or a dangling symlink (the os.open that raised
    FileNotFoundError followed the link to nothing). Behaviour is unchanged: defaults, exit 0,
    the same pool as main. A genuinely absent setting (never given: a plain missing path) prints
    nothing."""
    if value == "":
        reason = "empty value"
    elif isinstance(value, str) and os.path.islink(value):
        reason = "dangling link"
    else:
        return
    print(f"Warning: {setting} {value!r} counts as absent ({reason}); treated as not given")


def _read_json_hashed(path, role=None):
    """[hash policy B6] (parsed JSON, sha256 hex) from one read of the file's bytes.
    [hash policy W5] Parsed exactly as the text-mode json.load(open(path)) it replaces: an
    io.TextIOWrapper over the same bytes (locale encoding, strict errors, universal newlines), so
    the same files load and the same errors are raised; the hash is taken on the raw bytes.
    When role is supplied (config, or strict scored rows, history and model sidecar), the bytes
    are read through _open_config_checked so the regular-file check and read share one open."""
    import io
    if role is None:
        with open(path, 'rb') as f:
            raw = f.read()
    else:
        with _open_config_checked(path, role) as f:
            raw = f.read()
    return json.loads(io.TextIOWrapper(io.BytesIO(raw)).read()), hashlib.sha256(raw).hexdigest()


def _input_path_for_record(fp):
    """[hash policy W9] the path written into agent_metadata.inputs: relative to the working
    directory when the file is under it (schemas/results_schema_v1.json agent_metadata
    _path_convention), else absolute. [attack s56y F4] Both sides are real paths (symlinks
    resolved), so one file gets one spelling whatever path spelled it."""
    a = os.path.realpath(str(fp))
    cwd = os.path.realpath(os.getcwd())
    try:
        under = os.path.commonpath([a, cwd]) == cwd
    except ValueError:
        under = False
    return os.path.relpath(a, cwd) if under and a != cwd else a


def _loaded_checkpoint_sha256(generator, models_dir):
    """[hash policy B5] (path, sha256) of the checkpoint file the generator loaded, found by the
    factory's own rule (models/inference_bundle.resolve_checkpoint_path); (None, None) when no
    model was loaded (signal gate, model not found). The hash is a separate read of that file."""
    if generator is None or getattr(generator, 'model', None) is None or not generator.model_meta:
        return None, None
    from models.inference_bundle import resolve_checkpoint_path
    from utils.training_input import file_sha256
    cp = resolve_checkpoint_path(models_dir, generator.model_meta)
    return cp, file_sha256(cp)


def _b5_checkpoint_refusal(generator, ck_path, ck_sha):
    """[hash policy B5, W3] The refusal reason, or None. Applies only when the sidecar records
    step5_identity.checkpoint_sha256 (a sidecar without it keeps the earlier behaviour exactly):
      - no model was loaded although the signal gate allowed one (the checkpoint file Step 5
        recorded is missing): refused, by name, instead of the traceback or the mean-fallback vote;
      - the checkpoint loaded hashes to another value: refused."""
    meta = getattr(generator, 'model_meta', None)
    s5 = meta.get("step5_identity") if isinstance(meta, dict) else None
    want = s5.get("checkpoint_sha256") if isinstance(s5, dict) else None
    if not isinstance(want, str):
        return None
    if getattr(generator, '_signal_gate_blocked', False):
        return None
    if generator.model is None:
        return (f"no model was loaded, but the sidecar records the checkpoint Step 5 wrote "
                f"(step5_identity.checkpoint_sha256 {want[:12]}..., checkpoint_path "
                f"{meta.get('checkpoint_path')!r}); the model file is missing, so Step 6 will not "
                f"vote without it")
    if ck_sha != want:
        return (f"the model checkpoint loaded ({ck_path}, sha256 "
                f"{(ck_sha or 'not computed')[:12]}...) is not the one Step 5 recorded "
                f"(sidecar step5_identity.checkpoint_sha256 {want[:12]}...); the model "
                f"file and its sidecar are from different generations")
    return None


def _load_scored_rows(path, *, with_sha256=False):
    """[W2] survivors_with_scores.json: a list, or {"survivors": [...]}. Every row must be a dict
    with an integer 'seed' and a 'features' dict (stored Step 3 features; no re-extraction).
    Raises ValueError naming the first bad row."""
    if with_sha256:
        data, sha = _read_json_hashed(path, "scored survivors")
    else:
        with open(path, 'r') as f:
            data = json.load(f)
    rows = data if isinstance(data, list) else (data.get('survivors') if isinstance(data, dict) else None)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"scored survivors {path}: expected a non-empty list of rows")
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"scored survivors row {i}: type {type(r).__name__}, expected dict")
        if 'seed' not in r:
            raise ValueError(f"scored survivors row {i}: no 'seed'")
        if isinstance(r['seed'], bool):
            raise ValueError(f"scored survivors row {i}: seed {r['seed']!r} is not an integer")
        try:
            int(r['seed'])
        except (TypeError, ValueError):
            raise ValueError(f"scored survivors row {i}: seed {r['seed']!r} is not an integer")
        if not isinstance(r.get('features'), dict):
            raise ValueError(f"scored survivors row {i} (seed {r['seed']}): no 'features' dict")
    return (rows, sha) if with_sha256 else rows


def _w2_training_input_binding(n_rows, dc, scored_path, *, scored_sha256=None):
    """[grading fix 5, attack-3 B2] survivor_source scored: bind the scored rows to the input the
    model was trained on, whatever step2_apply is (the Step 2 check in _w2_input_identity is kept
    for the on case).
      a. data_context.training_input (Step 5 --record-training-input on, the default since grading
         fix 6, utils/training_input.py): the scored file's sha256 and its row count must equal
         the record's.
      b. no training_input (Step 5 --record-training-input off, or a model from before fix 6):
         data_context.survivor_source.survivor_count
         (written by every Step 5 since v3.1, compute_data_context) must equal the row count.
         This is a count only; the seal says so ('survivor_count_only') and a warning is printed.
      c. neither: refused (the model's training input cannot be shown).
    Returns the binding record; raises ValueError with the refusal reason."""
    from utils.training_input import SCHEMA as TI_SCHEMA, file_sha256
    fsha = scored_sha256
    if fsha is None:
        try:
            fsha = file_sha256(scored_path)
        except (OSError, TypeError) as e:
            raise ValueError(f"scored survivors file {scored_path!r} cannot be read for its sha256: {e}")
    ti = dc.get("training_input")
    if ti is not None:
        if not isinstance(ti, dict) or ti.get("schema") != TI_SCHEMA \
                or not isinstance(ti.get("file_sha256"), str) \
                or not isinstance(ti.get("rows"), int) or isinstance(ti.get("rows"), bool):
            raise ValueError(f"model sidecar data_context.training_input is not a {TI_SCHEMA} "
                             "record (file_sha256, rows)")
        if fsha != ti["file_sha256"] or n_rows != ti["rows"]:
            raise ValueError(
                f"the scored rows ({n_rows} rows, file sha256 {fsha[:12]}...) are not the input "
                f"the model was trained on ({ti['rows']} rows, file sha256 "
                f"{ti['file_sha256'][:12]}..., sidecar data_context.training_input); the rows and "
                f"the model are from different generations")
        return {"binding": "training_input", "rows": n_rows, "scored_file_sha256": fsha,
                "model_file_sha256": ti["file_sha256"]}
    ss = dc.get("survivor_source")
    cnt = ss.get("survivor_count") if isinstance(ss, dict) else None
    if not isinstance(cnt, int) or isinstance(cnt, bool):
        raise ValueError("model sidecar data_context records neither training_input nor "
                         "survivor_source.survivor_count; the scored rows cannot be bound to the "
                         "model's training input")
    if cnt != n_rows:
        raise ValueError(
            f"the scored rows ({n_rows} rows) are not the input the model was trained on "
            f"({cnt} rows, sidecar data_context.survivor_source.survivor_count); the rows and the "
            f"model are from different generations")
    fp = ss.get("file_path")
    try:
        path_match = isinstance(fp, str) and Path(fp).resolve() == Path(scored_path).resolve()
    except OSError:
        path_match = False
    print("WARNING: [grading fix 5] the model sidecar has no data_context.training_input; the "
          "scored rows are bound by row count only (survivor_source.survivor_count). Step 5 "
          "--record-training-input on binds them by file sha256", file=sys.stderr, flush=True)
    return {"binding": "survivor_count_only", "rows": n_rows, "scored_file_sha256": fsha,
            "model_file_path": fp if isinstance(fp, str) else None, "file_path_match": path_match}


def _w2_input_identity(rows, sidecar_path, n_history, scored_path=None, step2_sink=None, *,
                       sidecar_input=None, scored_sha256=None):
    """[grading fix 4, F6] survivor_source scored: the scored rows and the model must come from
    one generation, and the model's training/label history must end before the target.
      1. Step 2 identity of the rows: all unstamped (step2_apply off) or all one
         metadata.step2 (config_sha256, applied true) (utils/step2_config.check_row_stamps).
      2. Step 2 identity the model recorded: sidecar data_context.step2.config_sha256 (item 4,
         meta_prediction_optimizer_anti_overfit.py), or none (step2_apply off).
      3. They must be equal (a same-schema foreign file with another stamp is refused).
      4. Label history end: data_context.holdout_window.end_draw (else training_window.end_draw),
         a 1-based draw count; it must be <= n_history, the draws before the target.
      5. [fix 5, attack-3 B2] the rows are the model's training input, Step 2 on or off
         (_w2_training_input_binding: data_context.training_input, else survivor_count).
    [B161] step2_sink (a dict) receives {"sha256": of the sidecar bytes parsed here, "step2": its
    data_context.step2 or None}; the returned record is unchanged.
    Returns the record written into each seal; raises ValueError with the refusal reason."""
    import io
    from utils.step2_config import ROW_KEY, Step2ConfigError, check_row_stamps
    try:
        stamps = check_row_stamps(rows, "on")
    except Step2ConfigError as e:
        raise ValueError(f"scored rows: {e}")
    row_ident = None
    if stamps["stamped"]:
        rec = (rows[0].get("metadata") or {}).get(ROW_KEY) or {}
        if not isinstance(rec, dict) or rec.get("applied") is not True \
                or not isinstance(rec.get("config_sha256"), str):
            raise ValueError(f"scored rows: metadata.{ROW_KEY} is not an applied Step 2 stamp")
        row_ident = rec["config_sha256"]
    sp = Path(sidecar_path)
    if sidecar_input is not None:
        meta, _meta_sha = sidecar_input
    else:
        if not sp.is_file():
            raise ValueError(f"model sidecar {sp} is missing; the model's Step 2 identity and label "
                             "history cannot be checked")
        try:
            # [B161] one read, parsed as read_text() gave it (locale encoding) and hashed
            _raw = sp.read_bytes()
            meta = json.loads(io.TextIOWrapper(io.BytesIO(_raw)).read())
            _meta_sha = hashlib.sha256(_raw).hexdigest()
        except (OSError, ValueError) as e:
            raise ValueError(f"model sidecar {sp} cannot be read: {e}")
    dc = meta.get("data_context") if isinstance(meta, dict) else None
    dc = dc if isinstance(dc, dict) else {}
    s2 = dc.get("step2")
    if step2_sink is not None:
        step2_sink.update({"sha256": _meta_sha, "step2": s2})
    model_ident = None
    if s2 is not None:
        if not isinstance(s2, dict) or not isinstance(s2.get("config_sha256"), str):
            raise ValueError("model sidecar data_context.step2 has no config_sha256")
        model_ident = s2["config_sha256"]
    if row_ident != model_ident:
        raise ValueError(
            f"the scored rows' Step 2 identity ({row_ident!r}) is not the one the model recorded "
            f"({model_ident!r}, sidecar data_context.step2); the rows and the model are from "
            f"different generations")
    end, which = None, None
    for w in ("holdout_window", "training_window"):
        win = dc.get(w)
        if isinstance(win, dict) and isinstance(win.get("end_draw"), int) \
                and not isinstance(win.get("end_draw"), bool):
            end, which = win["end_draw"], w
            break
    if end is None:
        raise ValueError("model sidecar data_context has no holdout_window/training_window "
                         "end_draw; the model's label history cannot be shown to end before the "
                         "target")
    if end > n_history:
        raise ValueError(f"the model's label history ends at draw {end} ({which}), but the "
                         f"history before the target has {n_history} draws; the model may have "
                         f"seen the target")
    binding = (_w2_training_input_binding(len(rows), dc, scored_path) if scored_sha256 is None
               else _w2_training_input_binding(len(rows), dc, scored_path, scored_sha256=scored_sha256))
    return {"scored_rows_step2_config_sha256": row_ident,
            "training_input_binding": binding,
            "model_step2_config_sha256": model_ident,
            "model_label_end_draw": end, "model_label_end_field": which,
            "history_draws_before_target": n_history,
            "sidecar_sha256": (_meta_sha if sidecar_input is not None
                               else __import__("pool_contract").sha256_file(sp)),
            "rows_stamped": stamps["stamped"], "rows": stamps["rows"]}


# [B161] The Step 1 generation a sealed pool was built from (row B161; owner 2026-12-19 12:06 PM).
B161_SCHEMA = "tfm.e2e.pool_step1_generation.v1"
_B161_CONFIG_KEYS = ("published_generation_id", "published_artifact_sha256",
                     "published_sidecar_sha256", "published_generation_error", "published_trials")


def _b161_is_sha256(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _b161_contributors(trials):
    """(contributors, None) from the config's published_trials, or (None, why not)."""
    def is_int(v):
        return isinstance(v, int) and not isinstance(v, bool)
    if not isinstance(trials, list) or not trials:
        return None, "published_trials in the upstream config is empty or not a list"
    out = []
    for i, t in enumerate(trials):
        if not isinstance(t, dict):
            return None, f"published_trials[{i}] is not an object"
        if not isinstance(t.get("run_id"), str) or not t["run_id"]:
            return None, f"published_trials[{i}] has no run_id"
        c = {"generation_id": t.get("generation_id"),
             "generation_artifact_sha256": t.get("generation_artifact_sha256"),
             "run_id": t["run_id"],
             "trial_number": t.get("trial_number"),       # Optuna's number: the join key
             "study_name": t.get("study_name"),
             "row_trial_number": t.get("row_trial_number"),  # per-process ordinal: never a key
             "rows": t.get("rows_in_published_generation")}
        if not (isinstance(c["generation_id"], str) and c["generation_id"]
                and _b161_is_sha256(c["generation_artifact_sha256"])
                and is_int(c["rows"]) and c["rows"] > 0
                and (c["trial_number"] is None or is_int(c["trial_number"]))
                and (c["study_name"] is None or isinstance(c["study_name"], str))
                and (c["row_trial_number"] is None or is_int(c["row_trial_number"]))):
            return None, f"published_trials[{i}] is malformed"
        out.append(c)
    return out, None


def _step1_generation_record(config, sidecar):
    """[B161] The step1_generation object of every record of this run (OWNER P1-P5).
    'bound' only when the upstream config's published_artifact_sha256 equals the model sidecar's
    data_context.step2.survivors_npz_sha256; else 'none' with the reason. config carries
    from_json's one read of the config; sidecar is _w2_input_identity's step2_sink (scored source
    only). Reads no file, never raises for a bad value, never stops the seal."""
    up = getattr(config, "_b161_upstream", None)
    pub = up["published"] if up else {}
    sidecar = sidecar or {}
    s2 = sidecar.get("step2")
    s2 = s2 if isinstance(s2, dict) else None
    want = pub.get("published_artifact_sha256")
    bound = s2.get("survivors_npz_sha256") if s2 else None
    contributors, reason = None, None
    if config.survivor_source != "scored":
        reason = "intersection source: the pool is not built from the Step 2-bound rows"
    elif up is None:
        reason = f"no upstream config was read ({config.upstream_config_file!r})"
    elif pub["published_generation_error"] is not None:
        reason = ("the upstream config has a published_generation_error: "
                  f"{str(pub['published_generation_error'])[:200]}")
    elif not (isinstance(pub["published_generation_id"], str) and pub["published_generation_id"]
              and _b161_is_sha256(want) and _b161_is_sha256(pub["published_sidecar_sha256"])):
        reason = "the upstream config names no published generation (published_* null or malformed)"
    elif s2 is None:
        reason = "no Step 2 binding (the model sidecar has no data_context.step2)"
    elif not _b161_is_sha256(bound):
        reason = "no Step 2 binding (data_context.step2 has no survivors_npz_sha256)"
    elif want != bound:
        reason = (f"the two generation values disagree: config published_artifact_sha256 {want}, "
                  f"sidecar data_context.step2.survivors_npz_sha256 {bound}")
    else:
        contributors, reason = _b161_contributors(pub["published_trials"])
    ok = reason is None
    pin = s2.get("pin_digest") if s2 else None
    return {"schema": B161_SCHEMA, "state": "bound" if ok else "none", "reason": reason,
            "generation_id": pub["published_generation_id"] if ok else None,
            "generation_artifact_sha256": want if ok else None,
            "generation_sidecar_sha256": pub["published_sidecar_sha256"] if ok else None,
            "step2_bound_artifact_sha256": bound if ok else None,
            "step2_pin_digest": pin if ok and isinstance(pin, str) else None,
            "upstream_config_sha256": up["sha256"] if up else None,
            "model_sidecar_sha256": sidecar.get("sha256"),
            "contributors": contributors if ok else [],
            "rows_total": sum(c["rows"] for c in contributors) if ok else None}


def _git_state():
    """(HEAD commit, tracked tree dirty) of the tree this file is in; (None, None) if unknown."""
    import subprocess
    here = str(Path(__file__).resolve().parent)
    try:
        head = subprocess.run(['git', '-C', here, 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, timeout=10)
        st = subprocess.run(['git', '-C', here, 'status', '--porcelain', '--untracked-files=no'],
                            capture_output=True, text=True, timeout=10)
        if head.returncode != 0 or st.returncode != 0:
            return None, None
        return head.stdout.strip() or None, bool(st.stdout.strip())
    except Exception:
        return None, None


def _seal_records(args, config, result, generator, history_rows, history_path, survivors_path,
                  *, consumed_digests=None):
    """[grading link] Build the tfm.e2e.pool.v1 records for this run (one per --seal-k).
    Signal-gate skip -> abstain 'signal_gate'; empty pool -> abstain 'empty_pool'.
    The pool of record k is the first k votes of the ranked pool (pool_size votes)."""
    import pool_contract as PC
    import re as _re
    status = result.get('status')
    skipped = status in ('prediction_skipped', 'PREDICTION_SKIPPED')
    last_pool = getattr(generator, '_last_pool', None) if generator is not None else None
    pool_full = list((last_pool or {}).get('predictions') or [])
    if not skipped and status == 'success' and not pool_full:
        raise RuntimeError("status success but no stored pool; refusing to seal")
    sidecar = Path(config.models_dir) / "best_model.meta.json"
    commit, dirty = _git_state()
    scored = config.survivor_source == 'scored'
    skip_rule = ("holdout_quality.get_survivor_skip(features): skip_best, skip_min, else 0"
                 if scored else
                 "prediction_generator._get_survivor_skip: skip, metadata.skip, "
                 f"features.skip_hypothesis, else default_skip={config.default_skip}")
    if getattr(args, "_places", None):
        skip_rule = "sequence_alignment: " + args._places[0]["continuation"]["rule"]
    hist_name = Path(history_path).name
    # pointer-named immutable version (miner/dataset_authority.py VERSION_FILENAME_RE)
    m = _re.match(r"^daily3-\d{8}T\d{12}Z-[0-9a-f]{12}\.json$", hist_name)
    version_id = hist_name[:-len('.json')] if m else None
    dataset_sha = (PC.sha256_file(history_path) if consumed_digests is None
                   else consumed_digests["history"])
    # [B161] one object, the same on every record of this run; 'none' never stops the seal
    generation = _step1_generation_record(config, getattr(args, '_b161_sidecar', None))
    if generation["state"] == "none":
        msg = f"[B161] step1_generation none: {generation['reason']}"
        logging.getLogger(__name__).warning(msg)
        print(msg, file=sys.stderr)
    recs = []
    for K in args.seal_k:
        settings = {
            "survivor_source": config.survivor_source,
            "survivors_sha256": (PC.sha256_file(survivors_path) if consumed_digests is None
                                 else consumed_digests["scored"]),
            "survivors_reverse_sha256": (PC.sha256_file(args.survivors_reverse)
                                         if (not scored and args.survivors_reverse) else None),
            "sidecar_sha256": ((PC.sha256_file(sidecar) if sidecar.is_file() else None)
                               if consumed_digests is None else consumed_digests["sidecar"]),
            "pool_size": config.pool_size,
            "seal_k": K,
            "skip_rule": skip_rule,
            "prng_type": config.prng_type,
            "mod": config.mod,
            "use_dual_sieve": config.use_dual_sieve,
            "schema_check": config.schema_check,
            "source_commit": commit,
            "source_tree_dirty": dirty,
        }
        common = dict(arm_id=f"step6_k{K}", settings=settings, dataset_sha256=dataset_sha,
                      history_rows=history_rows, target_date=args.target_date,
                      target_session=args.target_session, k_requested=K,
                      dataset_version_id=version_id)
        meta = result.get('metadata') or {}
        # [grading fix 4, F6] the scored-input and model identity checked before the vote
        w2x = ({"w2_input": args._w2_identity}
               if getattr(args, '_w2_identity', None) is not None else {})
        w2x["step1_generation"] = generation  # [B161]
        if skipped:
            recs.append(PC.build_pool_record(
                pool=[], abstain=True, abstain_reason="signal_gate",
                extra={"abstain_detail": str(result.get('reason')), "method": None, **w2x},
                **common))
        elif not pool_full:
            recs.append(PC.build_pool_record(
                pool=[], abstain=True, abstain_reason="empty_pool",
                extra={"abstain_detail": str(meta.get('error')), "method": meta.get('method'),
                       **w2x},
                **common))
        else:
            recs.append(PC.build_pool_record(
                pool=pool_full[:K], abstain=False,
                extra={"pool_seeds": list(last_pool['seeds'][:K]),
                       "pool_skips": list(last_pool['skips'][:K]),
                       "model_type": last_pool.get('model_type'),
                       "method": meta.get('method'), **w2x}, **common))
    return recs


def _peek_config_survivor_source(path):
    """[grading fix 4, F7] survivor_source named by the config file (None if the config is
    absent: then the code default 'intersection' applies, as before).
    [s124b R1, attack s122c risk 1] the read is the one-open checkpoint pattern, so a FIFO
    swapped in after any earlier check is refused by name (_ConfigRefusal, caught in main)
    instead of blocking the peek.
    [s133a, Beta X-STEP6-OPEN-ITEMS R1 Q1] a config that exists but cannot be read or parsed is
    refused here too (_load_main_config_section, the same reason from_json gives), no longer
    read as None: the peek runs before the required-path check, and None sent the config-only
    'scored' route to an argparse exit 2 that left the earlier canonical pool in place."""
    try:
        section, _sha = _load_main_config_section(path)
    except FileNotFoundError:
        return None
    return section.get('survivor_source')


def main():
    """CLI interface for Step 6 Prediction Generation"""
    import argparse
    parser = argparse.ArgumentParser(
        description='Step 6: Prediction Generator v6.0 - Generate predictions from trained model'
    )
    
    parser.add_argument('--config', type=str, 
                       default='prediction_generator_config.json',
                       help='Path to config JSON file')
    parser.add_argument('--survivors-forward', type=str, required=False,
                       help='Path to forward survivors JSON')
    parser.add_argument('--survivors-reverse', type=str,
                       help='Path to reverse survivors JSON')
    parser.add_argument('--lottery-history', type=str, required=False,
                       help='Path to lottery history JSON')
    parser.add_argument('--models-dir', type=str, default='models/reinforcement',
                       help='Directory containing best_model.meta.json')
    parser.add_argument('--parent-run-id', type=str, default=None,
                       help='Parent run ID for lineage')
    parser.add_argument('--no-require-schema', action='store_true',
                       help='Allow prediction without feature schema (UNSAFE)')
    parser.add_argument('--schema-check', choices=['off', 'warn', 'fail'], default=None,
                       help="[LL-1] check the sidecar feature schema against the input rows "
                            "(no zero-fill). Default: the config's value, else 'off'")
    parser.add_argument('--survivor-source', choices=['intersection', 'scored'], default=None,
                       help="[W2] 'intersection' (code default, today's path: --survivors-forward/"
                            "--survivors-reverse, dual-sieve intersection) or 'scored' (Step 3's "
                            "--survivors-scored rows, stored features, no intersection, Step 3 skip "
                            "rule). Default: the config's value, else 'intersection'")
    parser.add_argument('--strict-inputs', choices=['on', 'off'], default='off',
                        help='In scored mode, verify and reuse the exact inputs consumed')
    parser.add_argument('--survivors-scored', type=str, default=None,
                       help='[W2] Step 3 scored survivors (survivors_with_scores.json); '
                            'required by --survivor-source scored')
    parser.add_argument('--seal-pool-ledger', type=str, default=None,
                       help="[grading link] append this run's pool as tfm.e2e.pool.v1 records to "
                            "this JSONL ledger (append-only; e.g. predictions/sealed_pools.jsonl). "
                            "Off by default (nothing written). Needs --target-date/--target-session")
    parser.add_argument('--target-date', type=str, default=None,
                       help='[grading link] the draw this pool forecasts, YYYY-MM-DD (declared, '
                            'never inferred)')
    parser.add_argument('--target-session', choices=['midday', 'evening'], default=None,
                       help='[grading link] session of the target draw')
    parser.add_argument('--seal-k', type=int, nargs='+', default=None,
                       help='[grading link] one sealed record per k (the first k votes of the '
                            'pool); default: pool_size. Each k once, in [1, pool_size]')
    parser.add_argument('--k', type=int, help='Number of top predictions')
    parser.add_argument('--pool-size', type=int, help='Size of candidate pool')
    parser.add_argument('--output-dir', type=str, help='Directory for output')
    parser.add_argument('--log-level', type=str,
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    parser.add_argument('--test', action='store_true', help='Run self-test')
    parser.add_argument('--dry-run', action='store_true', help='Show config only')
    
    args = parser.parse_args()
    
    if args.test:
        print("="*70)
        print("PREDICTION GENERATOR v6.0 - SELF TEST")
        print("="*70)
        config = PredictionConfig()
        config.require_feature_schema = False
        logger = setup_logging(config)
        try:
            generator = PredictionGenerator(config, logger)
            print("✅ Generator initialized successfully")
            print(f"   Version: 6.0")
            print(f"   Signal gate: enabled")
            print(f"   Per-survivor skip: enabled")
        except Exception as e:
            print(f"❌ Initialization failed: {e}")
            return 1
        print("\n✅ All tests passed!")
        return 0
    
    # [s124b R1, attack s122c risk 1] a non-regular --config (a FIFO, a device, a directory) is
    # refused by name from the reads themselves: the peek below and from_json both read through
    # the one-open checkpoint pattern (_open_config_checked), so a FIFO swapped in after any
    # earlier check cannot block Step 6. Absence is left for from_json's FileNotFoundError rule
    # (defaults, as today).
    #
    # [grading fix 4, F7] the source that decides the required paths is the EFFECTIVE one: the
    # flag, else the config's survivor_source. With no flag, a config that names 'scored' defers
    # the check until the config is loaded (below); every other case fails here as before.
    try:
        _src_hint = args.survivor_source or _peek_config_survivor_source(args.config)
    except _ConfigRefusal as e:
        return _config_refusal(str(e))
    if _src_hint == 'scored':  # [W2]
        if args.survivor_source == 'scored' and (not args.survivors_scored or not args.lottery_history):
            parser.error("--survivor-source scored needs --survivors-scored and --lottery-history")
    elif not args.survivors_forward or not args.lottery_history:
        parser.error("--survivors-forward and --lottery-history required (or use --test)")
    if args.seal_pool_ledger is not None:  # [grading link]
        import pool_contract as _PC
        if not args.target_date or not args.target_session:
            parser.error("--seal-pool-ledger needs --target-date and --target-session")
        if not _PC.valid_target(args.target_date, args.target_session):
            parser.error(f"--target-date {args.target_date!r} is not a valid YYYY-MM-DD date")
    elif args.target_date or args.target_session or args.seal_k:
        parser.error("--target-date/--target-session/--seal-k need --seal-pool-ledger")
    
    try:
        config = PredictionConfig.from_json(args.config)
    except FileNotFoundError as e:
        # [s117a A6] a config that is genuinely absent keeps today's behaviour: the code
        # defaults, exit 0, and today's stdout warning line, byte for byte (pinned by
        # s1_defaults; the ll6 runner's no_config.json and its stdio comparison; the
        # harness note scripts/diagnostics/e2e_vote_harness.py:45-46). A config that was
        # named but cannot be read or parsed refuses below — never a silent default vote.
        # [s125b, owner ruling 2026-12-07] a --config that was named as a dangling symlink or an
        # empty value keeps the same defaults and exit 0, and adds one stdout line naming the
        # setting, the value given and why it counts as absent; a genuinely absent config (the
        # setting not given, a plain missing path) prints nothing new beyond this warning.
        _log_absent_config_reason("--config", args.config)
        print(f"Warning: Could not load config: {e}")
        config = PredictionConfig()
    except _ConfigRefusal as e:
        return _config_refusal(str(e))
    except Exception as e:
        return _config_refusal(f"config {args.config!r} cannot be read or parsed "
                               f"({type(e).__name__}: {e})")
    
    if args.k is not None:
        config.k = args.k
    if args.pool_size is not None:
        config.pool_size = args.pool_size
    if args.output_dir is not None:
        config.predictions_dir = args.output_dir
    if args.log_level is not None:
        config.log_level = args.log_level
    if args.models_dir:
        config.models_dir = args.models_dir
    if args.no_require_schema:
        config.require_feature_schema = False
    if args.schema_check is not None:  # [LL-1]
        config.schema_check = args.schema_check
    if args.survivor_source is not None:  # [W2]
        config.survivor_source = args.survivor_source
    if config.survivor_source not in ('intersection', 'scored'):
        parser.error(f"survivor_source {config.survivor_source!r} not in intersection|scored")
    if config.survivor_source == 'scored' and (not args.survivors_scored or not args.lottery_history):
        # [grading fix 4, F7] checked on the effective source, after the config is loaded
        parser.error("survivor_source 'scored' (from the config) needs --survivors-scored and "
                     "--lottery-history")
    if config.survivor_source == 'intersection' and (not args.survivors_forward
                                                     or not args.lottery_history):
        parser.error("--survivors-forward and --lottery-history required (or use --test)")
    if config.survivor_source == 'intersection' and args.survivors_scored:  # fix 1 (N7)
        parser.error("--survivors-scored is read only with survivor_source 'scored'; the source "
                     "is 'intersection' (flag or config), so the scored file would be ignored. "
                     "Drop --survivors-scored or pass --survivor-source scored")
    if args.seal_pool_ledger is not None:  # [grading link]
        if args.seal_k is None:
            args.seal_k = [config.pool_size]
        bad = [K for K in args.seal_k if K < 1 or K > config.pool_size]
        if bad or len(set(args.seal_k)) != len(args.seal_k):
            parser.error(f"--seal-k {args.seal_k}: each k once, in [1, pool_size={config.pool_size}]")
    
    strict_inputs = args.strict_inputs == 'on' and config.survivor_source == 'scored'
    if args.strict_inputs == 'on' and not strict_inputs:
        print(f"WARNING: --strict-inputs on does not cover survivor_source "
              f"{config.survivor_source!r}; continuing without strict input checks", file=sys.stderr)

    if args.dry_run:
        print("="*70)
        print("DRY RUN - Configuration (v6.0)")
        print("="*70)
        for k, v in config.to_dict().items():
            print(f"  {k}: {v}")
        return 0
    
    logger = setup_logging(config)
    logger.info("=== Prediction Generator v6.1 Started ===")
    scored_sha = None
    sidecar_input = None
    
    if config.survivor_source == 'scored':  # [W2]
        if args.survivors_forward or args.survivors_reverse:
            logger.info("[W2] survivor_source scored: --survivors-forward/--survivors-reverse "
                        "are not read")
        try:
            if strict_inputs:
                survivors_forward, scored_sha = _load_scored_rows(args.survivors_scored, with_sha256=True)
            else:
                survivors_forward = _load_scored_rows(args.survivors_scored)
        except (OSError, ValueError, _ConfigRefusal) as e:
            if strict_inputs:
                return _checkpoint_boundary_refusal(logger, f"scored survivors: {e}")
            logger.error(f"STEP 6 REFUSED: {e}")
            print(f"STEP 6 REFUSED: {e}", file=sys.stderr)
            return 1
        survivors_path = args.survivors_scored
        # [hash policy B6] the scored file's sha256 is the W2 binding's scored_file_sha256 (set
        # below, after _w2_input_identity); no further read of the file for this record
        _hash_inputs = []
    else:
        data, _sha = _read_json_hashed(args.survivors_forward)
        survivors_forward = data if isinstance(data, list) else data.get('survivors', data)
        survivors_path = args.survivors_forward
        _hash_inputs = [("survivors_forward", args.survivors_forward, _sha)]
    
    survivors_reverse = None
    if args.survivors_reverse and config.survivor_source != 'scored':
        data, _sha = _read_json_hashed(args.survivors_reverse)
        survivors_reverse = data if isinstance(data, list) else data.get('survivors', data)
        _hash_inputs.append(("survivors_reverse", args.survivors_reverse, _sha))
    
    try:
        if strict_inputs:
            data, history_sha = _read_json_hashed(args.lottery_history, "history")
            if not isinstance(data, (list, dict)):
                raise ValueError("expected a list of draws")
        else:
            data, history_sha = _read_json_hashed(args.lottery_history)
        _hash_inputs.append(("lottery_history", args.lottery_history, history_sha))
        lottery_history = data if isinstance(data, list) else data.get('draws', data)
        if strict_inputs and not isinstance(lottery_history, list):
            raise ValueError("expected a list of draws")
        history_rows = lottery_history  # [grading link] kept with date/session for the record
        if lottery_history and isinstance(lottery_history[0], dict):
            lottery_history = [d['draw'] for d in lottery_history]

    except (OSError, ValueError, KeyError, TypeError, _ConfigRefusal) as e:
        if strict_inputs:
            return _checkpoint_boundary_refusal(logger, f"history: {e}")
        raise

    try:
        args._places = _places_here(survivors_forward, history_rows)
    except ValueError as e:
        return _checkpoint_boundary_refusal(logger, str(e))

    if args.seal_pool_ledger is not None:  # [grading link] refuse before any work
        if not isinstance(history_rows, list) or not all(
                isinstance(r, dict) and 'date' in r and 'session' in r for r in history_rows):
            msg = "--seal-pool-ledger needs history rows with date and session"
            logger.error(f"STEP 6 SEAL REFUSED: {msg}")
            print(f"STEP 6 SEAL REFUSED: {msg}", file=sys.stderr)
            return EXIT_SEAL_REFUSED
        if any((r['date'], r['session']) == (args.target_date, args.target_session)
               for r in history_rows):
            msg = (f"target ({args.target_date}, {args.target_session}) is already in the history "
                   "(not a forecast)")
            logger.error(f"STEP 6 SEAL REFUSED: {msg}")
            print(f"STEP 6 SEAL REFUSED: {msg}", file=sys.stderr)
            return EXIT_SEAL_REFUSED
        # fix 1 (B2): Step 6 votes seq[len(history)], the draw right after its history, so the
        # declared target must be that draw (midday -> same date evening -> next date midday)
        import pool_contract as _PC
        _last = _PC.latest_draw_key(history_rows)
        _sessions = {r['session'] for r in history_rows} if args._places else _PC.SESSIONS     # one: _places_here
        _want = _PC.next_draw_key(_last, _sessions)
        if (args.target_date, args.target_session) != _want:
            msg = (f"target ({args.target_date}, {args.target_session}) is not the draw that "
                   f"follows the history (latest draw {_last}; the next draw is {_want})")
            logger.error(f"STEP 6 SEAL REFUSED: {msg}")
            print(f"STEP 6 SEAL REFUSED: {msg}", file=sys.stderr)
            return EXIT_SEAL_REFUSED
    
    if config.survivor_source == 'scored':  # [grading fix 4, F6] refuse before any work
        args._b161_sidecar = {}  # [B161] filled from the one parse of the sidecar
        sidecar_path = Path(config.models_dir) / "best_model.meta.json"
        try:
            w2_options = {}
            if strict_inputs:
                if not MULTI_MODEL_AVAILABLE:
                    raise ValueError("model factory is unavailable")
                sidecar_input = _read_json_hashed(sidecar_path, "model sidecar")
                if not isinstance(sidecar_input[0], dict):
                    raise ValueError("model sidecar must be a JSON object")
                w2_options = {"sidecar_input": sidecar_input, "scored_sha256": scored_sha}
            args._w2_identity = _w2_input_identity(
                survivors_forward, sidecar_path, len(lottery_history),
                scored_path=args.survivors_scored, step2_sink=args._b161_sidecar, **w2_options)
        except (OSError, ValueError, _ConfigRefusal) as e:
            if strict_inputs:
                return _checkpoint_boundary_refusal(logger, str(e))
            if not isinstance(e, ValueError):
                raise
            logger.error(f"STEP 6 REFUSED: {e}")
            print(f"STEP 6 REFUSED: {e}", file=sys.stderr)
            return 1
        # [hash policy B6] reuse the W2 binding's hash of the scored file (no third hash)
        _hash_inputs.insert(0, ("scored_survivors", args.survivors_scored,
                                args._w2_identity["training_input_binding"]["scored_file_sha256"]))

    logger.info(f"Loaded {len(survivors_forward)} forward survivors")
    logger.info(f"Loaded {len(lottery_history)} lottery draws")
    
    generator = None
    try:
        if strict_inputs:
            config._step6_sidecar_input = sidecar_input
        generator = PredictionGenerator(config, logger)

        # [hash policy B5] the checkpoint actually loaded, by sha256. With survivor_source scored it
        # goes into the W2 identity. In every survivor_source mode, sealed or not (owner 2026-12-02
        # 11:20), it must equal the sidecar's step5_identity.checkpoint_sha256 when the sidecar
        # records one; otherwise refused before the vote, exit 1, nothing written.
        try:
            if strict_inputs:
                _ck_path, _ck_sha = generator._consumed_checkpoint
            else:
                _ck_path, _ck_sha = _loaded_checkpoint_sha256(generator, config.models_dir)
        except Exception as e:
            _ck_path, _ck_sha = None, None
            logger.warning(f"[hash policy B5] loaded checkpoint not hashed: {type(e).__name__}: {e}")
        if getattr(args, '_w2_identity', None) is not None:
            args._w2_identity["checkpoint_sha256"] = _ck_sha
        _b5_refusal = _b5_checkpoint_refusal(generator, _ck_path, _ck_sha)
        if _b5_refusal is not None:
            # [hash policy W4] an earlier run's canonical file is moved aside, as the [1b] refusal does
            _retire_canonical_prediction(logger)
            logger.error(f"STEP 6 REFUSED: {_b5_refusal}")
            print(f"STEP 6 REFUSED: {_b5_refusal}", file=sys.stderr)
            return 1
        # [hash policy B6, Beta X-HASH-POLICY R1 Finding 3] the config files this run parsed
        # (from_json's one-read hash) come first, in read order; then the input files below
        generator._hash_inputs = list(getattr(config, "_config_hash_inputs", [])) + _hash_inputs + [
            ("model_sidecar", Path(config.models_dir) / "best_model.meta.json",
             getattr(generator, 'model_meta_sha256', None)),
            ("model_checkpoint", _ck_path, _ck_sha)]

        if args.parent_run_id:
            generator.parent_run_id = args.parent_run_id

        try:
            _places_of(survivors_forward, generator.model_meta)     # sequence_alignment: the rows fit the model
        except ValueError as e:
            return _checkpoint_boundary_refusal(logger, str(e))
        result = generator.generate_predictions(
            survivors_forward,
            lottery_history,
            survivors_reverse,
            k=config.k
        )
    except _CheckpointIdentityRefusal as e:
        # [hash policy B5-F2, Beta X-HASH-POLICY R1 Finding 2] the checkpoint bytes are not the
        # ones Step 5 recorded (truncated, wrong-format or foreign): the same refusal and
        # retirement as a B5 digest mismatch
        return _checkpoint_boundary_refusal(logger, str(e))
    except NNNormalisationError as e:
        # [1b] no prediction file is written; WATCHER sees a failed step. An earlier
        # run's canonical file is moved to predictions/history/ so that nothing can
        # take it for this run's output (WATCHER's freshness check goes by file times).
        _retire_canonical_prediction(logger)
        logger.error("STEP 6 REFUSED (exit %d): %s", EXIT_NN_NORMALISATION_REFUSED,
                     str(e).splitlines()[0])
        print(f"STEP 6 REFUSED: {e}", file=sys.stderr)
        return EXIT_NN_NORMALISATION_REFUSED
    
    if args.seal_pool_ledger is not None:  # [grading link] after the canonical file
        try:
            import pool_contract as _PC
            seal_options = {}
            if strict_inputs:
                seal_options["consumed_digests"] = {
                    "scored": scored_sha, "sidecar": sidecar_input[1],
                    "history": history_sha,
                }
            recs = _seal_records(args, config, result, generator, history_rows,
                                 args.lottery_history, survivors_path, **seal_options)
            # [grading fix 4, F1] durable seal: records fsynced, then their receipts
            _PC.append_sealed(args.seal_pool_ledger, recs)
            logger.info(f"[grading link] sealed {len(recs)} record(s) to {args.seal_pool_ledger} "
                        f"for ({args.target_date}, {args.target_session})")
        except Exception as e:
            logger.error(f"STEP 6 SEAL FAILED: {type(e).__name__}: {e}")
            print(f"STEP 6 SEAL FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            return EXIT_SEAL_REFUSED

    # v6.1: Handle signal gate exit code
    if result.get('status') in ['prediction_skipped', 'PREDICTION_SKIPPED']:
        logger.warning("=" * 60)
        logger.warning("PREDICTION_SKIPPED")
        logger.warning("=" * 60)
        logger.warning(f"Reason: {result.get('reason')}")
        logger.warning(f"Signal: {result.get('signal_quality', {}).get('signal_status', '?')}")
        logger.warning(f"Fingerprint: {result.get('data_context', {}).get('fingerprint_hash', '?')}")
        logger.warning("=" * 60)
        logger.warning("WATCHER AGENT should consume this and decide recovery")
        logger.warning("=" * 60)
        return 3  # Signal gate exit code
    else:
        logger.info("=== PREDICTIONS ===")
        for i, (num, conf) in enumerate(zip(result['predictions'], result['confidence_scores']), 1):
            logger.info(f"{i}. {num:03d} (confidence: {conf:.4f})")
    
    logger.info("=== Complete ===")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
