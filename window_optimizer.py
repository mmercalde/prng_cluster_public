#!/usr/bin/env python3
"""
Window Optimizer - WITH VARIABLE SKIP SUPPORT
==============================================
Version: 2.0
Date: 2025-11-15

NEW IN V2.0:
- Added --test-both-modes flag to test constant AND variable skip patterns
- Survivors now tagged with skip_mode metadata for ML feature engineering
- Backward compatible: defaults to constant skip only (original behavior)

Usage modes:
1. Bayesian Optimization - constant skip only (original):
   python3 window_optimizer.py --strategy bayesian --lottery-file lottery.json --trials 50

2. Bayesian Optimization - BOTH constant AND variable skip (NEW!):
   python3 window_optimizer.py --strategy bayesian --lottery-file lottery.json --trials 50 --test-both-modes

3. Run with existing optimal config:
   python3 window_optimizer.py --config-file optimal_window_config.json --lottery-file lottery.json

The key feature: This runs REAL sieves on all 26 GPUs!
"""

import hashlib  # [hash policy B1-B3]
import json
import os
from datetime import datetime
import inspect
import re
import sys
import argparse
import random
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
from integration.metadata_writer import inject_agent_metadata


class _MappingAttrView:
    """
    Attribute view over a plain dict.

    [S178 P0-3] ADAPTER ONLY. The single threshold authority,
    `window_optimizer_integration_final.resolve_directional_threshold()`, reads
    its config by attribute. Some call sites here hold a JSON dict instead of a
    `WindowConfig`. This wraps the dict so that ONE resolver can serve both —
    it performs no resolution, holds no defaults, and invents nothing. Missing
    keys raise `AttributeError`, so `getattr(view, name, None)` yields `None`
    and the resolver's `is None` fallback rule applies unchanged (0.0 survives).
    """

    __slots__ = ('_mapping',)

    def __init__(self, mapping: Dict[str, Any]):
        object.__setattr__(self, '_mapping', mapping)

    def __getattr__(self, name):
        try:
            return object.__getattribute__(self, '_mapping')[name]
        except KeyError:
            raise AttributeError(name)

# ============================================================================
# CONFIG LOADER - Single Source of Truth for Search Bounds
# ============================================================================
def load_search_bounds_from_config(config_path: str = "distributed_config.json") -> dict:
    """
    Load search bounds from distributed_config.json.
    Returns dict with all bounds, using safe defaults if config missing.
    """
    defaults = {
        "window_size": {"min": 2, "max": 50},   # S139: 500→50, short-term temporal confirmed
        "offset": {"min": 0, "max": 100},
        "skip_min": {"min": 0, "max": 10},
        "skip_max": {"min": 10, "max": 250},     # S139: 500→250, matches distributed_config.json
        "forward_threshold": {"min": 0.40, "max": 0.75, "default": 0.50},
        "reverse_threshold": {"min": 0.40, "max": 0.75, "default": 0.50}
    }
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        bounds = config.get("search_bounds", {})
        # Merge with defaults (config values override defaults)
        for key in defaults:
            if key in bounds:
                defaults[key].update(bounds[key])
        return defaults
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"⚠️  Could not load search_bounds from {config_path}: {e}")
        print(f"   Using default bounds")
        return defaults


# ============================================================================
# DATA STRUCTURES (Required by window_optimizer_integration_final.py)
# ============================================================================

@dataclass
class WindowConfig:
    """
    Complete window and skip configuration for sieve execution.
    
    Attributes:
        window_size: Size of the temporal window (number of draws)
        offset: Time offset from current draw
        sessions: Which lottery sessions to include ('midday', 'evening', or both)
        skip_min: Minimum skip value for variable skip PRNGs
        skip_max: Maximum skip value for variable skip PRNGs
    """
    window_size: int
    offset: int
    sessions: List[str]
    skip_min: int
    skip_max: int
    forward_threshold: float = 0.40
    reverse_threshold: float = 0.45

    def __hash__(self):
        """Make config hashable for use in sets/dicts"""
        return hash((self.window_size, self.offset, tuple(self.sessions),
                    self.skip_min, self.skip_max, self.forward_threshold, self.reverse_threshold))

    def description(self) -> str:
        """Human-readable description of config"""
        sess = '+'.join(self.sessions)
        return f"W{self.window_size}_O{self.offset}_{sess}_S{self.skip_min}-{self.skip_max}_FT{self.forward_threshold}_RT{self.reverse_threshold}"

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)

class SkipBoundsOutOfRangeError(ValueError):
    """[B123 s359a] A sampler skip bound is not a whole number from 0 to 2^31-2 (s363a F3)."""


# [B123 s359a] the four sampler skip bounds SearchBounds.check_skip_bounds checks
_SKIP_BOUND_FIELDS = ('min_skip_min', 'max_skip_min', 'min_skip_max', 'max_skip_max')


@dataclass
class SearchBounds:
    """
    Search space boundaries for optimization.
    Values loaded from distributed_config.json via from_config() classmethod.
    """
    # Defaults (overridden by from_config)
    min_window_size: int = 2
    max_window_size: int = 50    # S139: 500→50, short-term temporal confirmed
    min_offset: int = 0
    max_offset: int = 100
    min_skip_min: int = 0
    max_skip_min: int = 10
    min_skip_max: int = 10
    max_skip_max: int = 250
    # Threshold bounds - LOW for discovery, not filtering
    min_forward_threshold: float = 0.40
    max_forward_threshold: float = 0.75
    min_reverse_threshold: float = 0.40
    max_reverse_threshold: float = 0.75
    # Defaults
    default_forward_threshold: float = 0.50
    default_reverse_threshold: float = 0.50
    session_options: List[List[str]] = None
    # [s935a B2] (first, last) index of session_options the sampler may draw; None: all of them
    session_index_range: Optional[tuple] = None

    def session_indices(self):
        """[s935a B2] (first, last) index the samplers draw session_idx from; every set by default."""
        return tuple(self.session_index_range or (0, len(self.session_options) - 1))

    def offer_sessions_held(self, rows):
        """[s935a B2] Offer only the session sets whose sessions all occur in the dataset `rows`.
        session_options keeps its order, so session_idx means the same set in every study; the
        offered sets are a range of it. Rows without a session leave every set offered, as before.
        Returns the range when it narrows the offer, else None; raises when no set is held."""
        held = {r["session"] for r in rows if isinstance(r, dict) and isinstance(r.get("session"), str)} \
            if isinstance(rows, list) else set()
        ok = [i for i, o in enumerate(self.session_options) if set(o) <= held]
        if held and (not ok or ok != list(range(ok[0], ok[-1] + 1))):
            raise ValueError(
                f"the dataset holds the sessions {sorted(held)}; the session sets {self.session_options} "
                f"offer {[self.session_options[i] for i in ok]}, which is not one unbroken run of "
                f"session_idx. No study was opened and no sieve was started.")
        narrowed = held and ok != list(range(len(self.session_options)))
        self.session_index_range = (ok[0], ok[-1]) if narrowed else None
        return self.session_index_range

    def offered_session(self, session_idx):
        """[s935a B2] The session set of a drawn or pinned session_idx; one not offered is refused."""
        lo, hi = self.session_indices()
        if not (isinstance(session_idx, int) and lo <= session_idx <= hi):
            raise ValueError(f"session_idx {session_idx!r} is not offered: this run offers session_idx "
                             f"{lo} to {hi}, {self.session_options[lo:hi + 1]}, the sets its dataset holds")
        return self.session_options[session_idx]

    @classmethod
    def from_config(cls, config_path: str = "distributed_config.json") -> 'SearchBounds':
        """Create SearchBounds from config file."""
        cfg = load_search_bounds_from_config(config_path)
        return cls(
            min_window_size=cfg["window_size"]["min"],
            max_window_size=cfg["window_size"]["max"],
            min_offset=cfg["offset"]["min"],
            max_offset=cfg["offset"]["max"],
            min_skip_min=cfg["skip_min"]["min"],
            max_skip_min=cfg["skip_min"]["max"],
            min_skip_max=cfg["skip_max"]["min"],
            max_skip_max=cfg["skip_max"]["max"],
            min_forward_threshold=cfg["forward_threshold"]["min"],
            max_forward_threshold=cfg["forward_threshold"]["max"],
            min_reverse_threshold=cfg["reverse_threshold"]["min"],
            max_reverse_threshold=cfg["reverse_threshold"]["max"],
            default_forward_threshold=cfg["forward_threshold"].get("default", 0.50),
            default_reverse_threshold=cfg["reverse_threshold"].get("default", 0.50)
        ).check_skip_bounds(config_path)

    def check_skip_bounds(self, source: str = "the search bounds") -> 'SearchBounds':
        """[B123 s359a, owner 2026-12-12 13:57 item 3 and 16:24 item 3: "skip bounds from
        distributed_config.json above 2^31-1 are refused"] THE one check of the four sampler skip
        bounds. Each must be a whole number (not a bool) from 0 to _B123_SKIP_BOUND_MAX: the GPU
        worker passes a sampled skip to the kernel as a 32-bit signed integer
        (sieve_gpu_worker.py:214, cp.int32), where a larger value would wrap silently.
        [s363a, owner 2026-12-14 08:13 F3, amending 12-12 16:24 item 3: "ceiling to 2^31-2 in
        check_skip_bounds"] The kernel loops `for (int skip = skip_min; skip <= skip_max; skip++)`
        (prng_registry.py:421, :478, :530 and siblings) never end at skip_max = 2^31-1, so the
        ceiling is 2^31-2. Raises SkipBoundsOutOfRangeError naming every bad bound; returns self
        when all four are usable. Today's distributed_config.json (skip_min 0..10, skip_max
        10..250) passes unchanged."""
        most = _B123_SKIP_BOUND_MAX
        bad = [f"{k}={getattr(self, k)!r}" for k in _SKIP_BOUND_FIELDS
               if not (isinstance(getattr(self, k), int) and not isinstance(getattr(self, k), bool)
                       and 0 <= getattr(self, k) <= most)]
        if bad:
            raise SkipBoundsOutOfRangeError(
                f"{source}: skip bound {', '.join(bad)} refused: each skip bound must be a whole "
                f"number from 0 to {most}: the sieve worker passes it as a 32-bit signed integer, "
                f"and the kernel's skip loop does not end at {most + 1}. No study was opened "
                f"and no sieve was started.")
        return self

    def __post_init__(self):
        """Initialize session options if not provided"""
        if self.session_options is None:
            self.session_options = [
                ['midday', 'evening'],  # Both sessions
                ['midday'],              # Midday only
                ['evening']              # Evening only
            ]


    def validate_baseline_in_bounds(self, baseline_path: str = "baselines/baseline_window_thresholds.json") -> bool:
        """
        Validate that baseline thresholds are within search bounds.
        Team Beta mandate: baseline must always be reachable.
        """
        import os
        if not os.path.exists(baseline_path):
            print(f"⚠️ Baseline file not found: {baseline_path}")
            return True  # No baseline = no constraint
        
        import json
        with open(baseline_path) as f:
            baseline = json.load(f)
        
        fwd = baseline.get('forward_threshold', 0.50)
        rev = baseline.get('reverse_threshold', 0.50)
        skip = baseline.get('skip_max', 200)
        
        errors = []
        if not (self.min_forward_threshold <= fwd <= self.max_forward_threshold):
            errors.append(f"forward_threshold {fwd} not in [{self.min_forward_threshold}, {self.max_forward_threshold}]")
        if not (self.min_reverse_threshold <= rev <= self.max_reverse_threshold):
            errors.append(f"reverse_threshold {rev} not in [{self.min_reverse_threshold}, {self.max_reverse_threshold}]")
        if skip > self.max_skip_max:
            errors.append(f"skip_max {skip} exceeds max {self.max_skip_max}")
        
        if errors:
            print("❌ BASELINE VALIDATION FAILED:")
            for e in errors:
                print(f"   {e}")
            raise ValueError("Baseline thresholds outside search bounds - fix config before proceeding")
        
        print("✅ Baseline validation passed - baseline is reachable within search bounds")
        return True

    def random_config(self) -> WindowConfig:
        """Generate random config within bounds (for random search)"""
        skip_min = random.randint(self.min_skip_min, self.max_skip_min)
        skip_max = random.randint(skip_min, self.max_skip_max)

        return WindowConfig(
            window_size=random.randint(self.min_window_size, self.max_window_size),
            offset=random.randint(self.min_offset, self.max_offset),
            sessions=random.choice(self.session_options[self.session_indices()[0]:
                                                         self.session_indices()[1] + 1]),
            skip_min=skip_min,
            skip_max=skip_max,
            forward_threshold=round(random.uniform(self.min_forward_threshold, self.max_forward_threshold), 2),
            reverse_threshold=round(random.uniform(self.min_reverse_threshold, self.max_reverse_threshold), 2)
        )

    def is_valid(self, config: WindowConfig) -> bool:
        """Check if config is within bounds"""
        return (self.min_window_size <= config.window_size <= self.max_window_size and
                self.min_offset <= config.offset <= self.max_offset and
                self.min_skip_min <= config.skip_min <= self.max_skip_min and
                config.skip_min <= config.skip_max <= self.max_skip_max and
                self.min_forward_threshold <= config.forward_threshold <= self.max_forward_threshold and
                self.min_reverse_threshold <= config.reverse_threshold <= self.max_reverse_threshold and
                config.sessions in self.session_options)

@dataclass
class TestResult:
    """
    Result from testing a window configuration.
    
    Contains counts of survivors from forward, reverse, and bidirectional sieves.
    Note: When test_both_modes=True, these counts are for constant skip only.
    Variable skip counts are tracked separately in the accumulator.
    """
    config: WindowConfig
    forward_count: int
    reverse_count: int
    bidirectional_count: int
    iteration: int

    @property
    def precision(self) -> float:
        """Precision: bidirectional / forward"""
        return self.bidirectional_count / self.forward_count if self.forward_count > 0 else 0

    @property
    def recall(self) -> float:
        """Recall: bidirectional / reverse"""
        return self.bidirectional_count / self.reverse_count if self.reverse_count > 0 else 0

    def to_dict(self) -> Dict:
        """Convert to serializable dict"""
        return {
            'config': self.config.to_dict(),
            'forward_count': self.forward_count,
            'reverse_count': self.reverse_count,
            'bidirectional_count': self.bidirectional_count,
            'precision': self.precision,
            'recall': self.recall,
            'iteration': self.iteration
        }

# ============================================================================
# SCORING FUNCTIONS
# ============================================================================

class ScoringFunction(ABC):
    """Base class for scoring functions that evaluate window configurations"""

    @abstractmethod
    def score(self, result: TestResult) -> float:
        """Score a test result. Higher is better."""
        pass

    @abstractmethod
    def name(self) -> str:
        """Return name of scoring function"""
        pass

class BidirectionalCountScorer(ScoringFunction):
    """
    Score based on count of bidirectional survivors.
    
    This is the simplest scoring function - more bidirectional survivors = better.
    The rationale: seeds that survive both forward and reverse sieves are
    more likely to be temporally stable and produce good predictions.
    """
    def score(self, result: TestResult) -> float:
        return float(result.bidirectional_count)

    def name(self) -> str:
        return "bidirectional_count"


class ScreenScorer(ScoringFunction):
    """[STEP1 CHEAP SCREEN] --step1-objective screen_rank | screen_hits (default off).

    Scores a trial by its OWN survivors' unlearned Step 6 pools on a selection block after
    its sieve window (utils/step1_screen.py; design
    docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md). The trial's records arrive on
    the TestResult as `screen_records` (RANGE-MINER ingress, only when the screen is on).
    A result with survivors but no records is refused; a pruned or empty trial scores 0
    (empty pools: exact p = 1, no rank spread). DEVELOPMENT evidence only."""

    def __init__(self, plan):
        self.plan = plan

    def score(self, result: TestResult) -> float:
        from utils.step1_screen import Step1ScreenError
        records = getattr(result, 'screen_records', None)
        if records is None:
            if int(result.bidirectional_count) != 0:
                raise Step1ScreenError(
                    f"screen: trial {result.iteration} has {result.bidirectional_count} "
                    f"survivors but no records reached the scorer (refused, not scored as 0)")
            records = []
        cfg = result.config
        value, rec = self.plan.score(records, int(cfg.offset), int(cfg.window_size),
                                     list(cfg.sessions))
        result.screen_record = rec
        return value

    def name(self) -> str:
        return self.plan.objective

# ============================================================================
# SEARCH STRATEGIES
# ============================================================================

class StrategyContractError(RuntimeError):
    """
    [S178 P0-2] A requested search strategy cannot honour the optimizer's call
    convention, or cannot be provided at all. Raised instead of substituting a
    different algorithm behind the same request.
    """


# The keyword arguments `WindowOptimizer.optimize` forwards to `strategy.search`.
# Kept beside the strategies so the gate below reads like the call site it guards;
# `tests/test_chapter1_p0_corrections.py` proves this tuple equals the kwargs of
# the LIVE `strategy.search(...)` call, extracted from the AST of
# `WindowOptimizer.optimize`. A text anchor would not have caught 2389b61.
OPTIMIZE_FORWARDED_KWARGS = (
    'resume_study', 'study_name', 'trse_context_file', 'trial_history_context',
)


class SearchStrategy(ABC):
    """
    Base class for search strategies.

    STALE (audit db9782a, conflict C-3): the abstract signature below is the
    pre-S116 convention. The real convention adds OPTIMIZE_FORWARDED_KWARGS —
    see `WindowOptimizer.optimize`. Because this ABC was never updated, no
    signature check caught that three of the four strategies could not be
    called. `strategy_contract_gap()` now checks the concrete classes instead.
    """

    @abstractmethod
    def search(self,
               objective_function: Callable[[WindowConfig], TestResult],
               bounds: SearchBounds,
               max_iterations: int,
               scorer: ScoringFunction) -> Dict[str, Any]:
        """Run the search strategy"""
        pass

    @abstractmethod
    def name(self) -> str:
        """Return name of strategy"""
        pass

class RandomSearch(SearchStrategy):
    """Random search baseline - samples configs uniformly at random"""
    def search(self, objective_function, bounds, max_iterations, scorer):
        print(f"\n{'='*80}")
        print(f"🎲 RANDOM SEARCH")
        print(f"Max iterations: {max_iterations}")
        print(f"{'='*80}\n")

        results = []
        best_result = None
        best_score = float('-inf')

        for i in range(max_iterations):
            config = bounds.random_config()
            result = objective_function(config)
            result.iteration = i
            score = scorer.score(result)
            results.append(result)

            if score > best_score:
                best_score = score
                best_result = result
                print(f"✨ NEW BEST [{i+1}/{max_iterations}]: {config.description()}")
                print(f"   Bidirectional: {result.bidirectional_count}, Score: {score:.2f}\n")
            else:
                print(f"   [{i+1}/{max_iterations}] {config.description()}: {result.bidirectional_count}")

        return {
            'strategy': self.name(),
            'best_config': best_result.config.to_dict() if best_result else {},
            'best_result': best_result.to_dict() if best_result else {},
            'best_score': best_score,
            'all_results': [r.to_dict() for r in results],
            'iterations': len(results)
        }

    def name(self) -> str:
        return "random_search"

class GridSearch(SearchStrategy):
    """Grid search - not used in integrated mode"""
    def __init__(self, window_sizes=None, offsets=None, skip_ranges=None):
        self.window_sizes = window_sizes or [512, 768, 1024]
        self.offsets = offsets or [0, 100]
        self.skip_ranges = skip_ranges or [(0, 20), (0, 50)]

    def search(self, objective_function, bounds, max_iterations, scorer):
        # Placeholder - not used in integrated mode
        return {}

    def name(self) -> str:
        return "grid_search"

class BayesianOptimization(SearchStrategy):
    """
    Bayesian optimization using Optuna TPE.
    
    This is the recommended strategy - it learns from previous trials
    to intelligently explore the search space.
    """
    def __init__(self, n_initial=5, enable_pruning=False, n_parallel=1):  # S115 R3
        self.n_initial = n_initial
        self.enable_pruning = enable_pruning
        self.n_parallel = n_parallel
        self.optuna_search = None

        # Try to use real Optuna implementation
        if BAYESIAN_AVAILABLE:
            try:
                from window_optimizer_bayesian import OptunaBayesianSearch
                self.optuna_search = OptunaBayesianSearch(
                    n_startup_trials=n_initial, seed=None,
                    enable_pruning=enable_pruning, n_parallel=n_parallel)  # S115 R3
            except Exception as e:
                print(f"⚠️  Could not initialize Optuna: {e}")

    def search(self, objective_function, bounds, max_iterations, scorer,
               resume_study: bool = False, study_name: str = '',
               trse_context_file: str = 'trse_context.json',
               trial_history_context: dict = None):  # [S140b]
        """Run Bayesian optimization"""
        if self.optuna_search:
            # [S152] Wire _survivor_accumulator through to OptunaBayesianSearch
            # BayesianOptimization.search() delegates immediately — accumulator must
            # be copied onto the inner search object or getattr(self,...) finds None.
            if hasattr(self, '_survivor_accumulator'):
                self.optuna_search._survivor_accumulator = self._survivor_accumulator
            # [S172 D6.2 §4.4, BOUNDED REPAIR §1.3] Same seam, same reason: this
            # class delegates immediately, so a value left on the outer strategy
            # would never be seen by the study body that has to ENFORCE it.
            #
            # What travels is a BOOLEAN — "a checkpoint resume is in force" —
            # not the record-ordinal floor. The floor is consumed only by the
            # persisted record counter in the integration layer; forwarding it
            # here is what let it be compared against `trial.number`.
            if hasattr(self, '_d6_2_require_loaded_study'):
                self.optuna_search._d6_2_require_loaded_study = \
                    self._d6_2_require_loaded_study
            # [WINDOW-ANCHOR BRIEF II] same seam, same reason; present only when the
            # derived anchor domain is on, so a bounded run's inner object is unchanged.
            if hasattr(self, '_window_anchor_domain'):
                self.optuna_search._window_anchor_domain = self._window_anchor_domain
            # [ITEM 6 LANE C, Step 0 switch b] same seam, same reason; present only when
            # --rule-a-cap off, so a default run's inner object is unchanged.
            if hasattr(self, '_rule_a_cap'):
                self.optuna_search._rule_a_cap = self._rule_a_cap
            if hasattr(self, '_step1_screen_study_tag'):
                # [s95f SCREEN RESUME CHECK] Beta X-DISCOVERY-BOUNDARY R1 Q4: same seam; set only
                # on a screen run, so the study body can check a resumed study before any trial
                self.optuna_search._step1_screen_study_tag = self._step1_screen_study_tag
            # [s95f end]
            # Use real Optuna implementation
            return self.optuna_search.search(objective_function, bounds, max_iterations, scorer,
                                             resume_study=resume_study, study_name=study_name,
                                             trse_context_file=trse_context_file,
                                             trial_history_context=trial_history_context)
        else:
            # [S178 P0-2] FAIL CLOSED — was: RandomSearch().search(...).
            #
            # Team Beta: silently serving uniform random sampling for a
            # requested TPE search is "semantic substitution, not graceful
            # degradation". The operator asked for Bayesian optimization; the
            # study, step1_trial_history and optimal_window_config.json would
            # all have recorded the run as Bayesian while a different algorithm
            # chose every point. Refuse instead.
            raise StrategyContractError(
                "WINDOW_OPTIMIZER_BAYESIAN_UNAVAILABLE: Bayesian optimization was "
                "requested but OptunaBayesianSearch could not be constructed "
                "(optuna missing, or window_optimizer_bayesian failed to import). "
                "Refusing to substitute random search for a requested TPE search — "
                "that would record a Bayesian run that never happened. "
                "Install optuna, or request a supported strategy explicitly. "
                "No sieve was launched and no parameter was changed."
            )

    def name(self) -> str:
        return "bayesian_optimization"

class EvolutionarySearch(SearchStrategy):
    """Evolutionary algorithm - not used in integrated mode"""
    def __init__(self, population_size=10, mutation_rate=0.2):
        self.population_size = population_size
        self.mutation_rate = mutation_rate

    def search(self, objective_function, bounds, max_iterations, scorer):
        # Placeholder - not used in integrated mode
        return {}

    def name(self) -> str:
        return "evolutionary"


# ============================================================================
# [S178 P0-2] SEARCH-STRATEGY CALLING CONTRACT
# ============================================================================
# Three of the four documented strategies raised TypeError on their FIRST call
# — after the 26-GPU coordinator had already been constructed. `optimize()`
# forwards OPTIMIZE_FORWARDED_KWARGS; only BayesianOptimization.search accepts
# them. The siblings still declare the pre-S116 four-positional convention, and
# the stale SearchStrategy ABC is why no signature check caught it
# (audit db9782a, conflict C-3).
#
# Per the standing rule (tfm-project-facts §0.4) the three are NOT deleted.
# All four strategies were clearly meant to run; §6.4 of the chapter
# distinguishes "placeholder" from "working", a distinction that would be
# pointless if none ran. This is code rot, and the remedy is to bring the
# signatures up to the calling convention — at which point the gate below
# clears itself, because it is derived from LIVE signatures rather than from a
# hardcoded list of broken names.

STRATEGY_CLASSES = {
    'random':       RandomSearch,
    'grid':         GridSearch,
    'bayesian':     BayesianOptimization,
    'evolutionary': EvolutionarySearch,
}


def strategy_contract_gap(strategy_cls) -> tuple:
    """
    Which of OPTIMIZE_FORWARDED_KWARGS `strategy_cls.search` cannot accept.

    Returns a sorted tuple of missing keyword names; empty tuple means the
    strategy is callable by `WindowOptimizer.optimize`. A `**kwargs` catch-all
    counts as accepting everything.
    """
    params = inspect.signature(strategy_cls.search).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return ()
    return tuple(sorted(k for k in OPTIMIZE_FORWARDED_KWARGS if k not in params))


def require_supported_strategy(strategy_name: str) -> type:
    """
    Resolve a strategy name to its class, failing closed on both an unknown name
    and a known-but-uncallable strategy.

    An unknown name previously fell through to `RandomSearch()` at
    `window_optimizer_integration_final.py`'s strategy_map — which made the
    broken RandomSearch the default for every typo. Same anti-pattern as the
    Optuna fallback: a request silently becoming a different algorithm.
    """
    cls = STRATEGY_CLASSES.get(strategy_name)
    if cls is None:
        raise StrategyContractError(
            f"WINDOW_OPTIMIZER_STRATEGY_UNKNOWN: {strategy_name!r} is not a known "
            f"search strategy (known: {', '.join(sorted(STRATEGY_CLASSES))}). "
            f"Refusing to fall back to random search."
        )
    gap = strategy_contract_gap(cls)
    if gap:
        raise StrategyContractError(
            f"WINDOW_OPTIMIZER_STRATEGY_UNSUPPORTED: --strategy {strategy_name} "
            f"cannot be run. {cls.__name__}.search() does not accept "
            f"{', '.join(gap)}, which WindowOptimizer.optimize() forwards, so it "
            f"would raise TypeError on the first trial — after the coordinator was "
            f"built. Use --strategy bayesian. Per tfm-project-facts §0.4 this "
            f"strategy is GATED, NOT deleted: bring {cls.__name__}.search() up to "
            f"the calling convention and this gate clears itself."
        )
    return cls


# ============================================================================
# MAIN OPTIMIZER CLASS
# ============================================================================

class WindowOptimizer:
    """
    Main optimizer class that coordinates the search process.
    
    This class doesn't run sieves directly - it delegates to the
    integration layer (window_optimizer_integration_final.py) which
    runs real sieves via the coordinator.
    """

    def __init__(self, coordinator, dataset_path: str):
        self.coordinator = coordinator
        self.dataset_path = dataset_path
        self.test_cache = {}
        self.test_configuration_func = None

    def test_configuration(self, config: WindowConfig, seed_start: int = 0,
                          seed_count: int = 10_000_000,
                          optuna_trial=None) -> TestResult:  # S119
        """
        Test a configuration.
        This will be overridden by the integration layer to run real sieves.
        Thresholds are now taken from config.forward_threshold and config.reverse_threshold.
        """
        if self.test_configuration_func:
            return self.test_configuration_func(config, seed_start, seed_count,
                                                optuna_trial=optuna_trial)  # S119

        # Fallback placeholder (should never be called in integrated mode)
        return TestResult(
            config=config,
            forward_count=0,
            reverse_count=0,
            bidirectional_count=0,
            iteration=0
        )

    def optimize(self, strategy: SearchStrategy, bounds: SearchBounds,
                max_iterations: int = 50, scorer: ScoringFunction = None,
                seed_start: int = 0, seed_count: int = 10_000_000,
                resume_study: bool = False, study_name: str = '',
                trse_context_file: str = 'trse_context.json',
                trial_history_context: dict = None) -> Dict[str, Any]:  # [S140b]
        """
        Run optimization using the provided strategy.
        
        The strategy will call self.test_configuration() for each trial,
        which in turn calls run_bidirectional_test() from the integration layer.
        """
        if scorer is None:
            scorer = BidirectionalCountScorer()

        def objective(config: WindowConfig, optuna_trial=None) -> TestResult:  # S118
            return self.test_configuration(config, seed_start, seed_count,
                                           optuna_trial=optuna_trial)  # S118

        return strategy.search(objective, bounds, max_iterations, scorer,
                              resume_study=resume_study, study_name=study_name,
                              trse_context_file=trse_context_file,
                              trial_history_context=trial_history_context)  # [S140b]

    def save_results(self, results: Dict[str, Any], output_path: str):
        """Save optimization results to JSON file"""
        output_dir = Path(output_path).parent
        if output_dir and not output_dir.exists():
            output_dir.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)

# ============================================================================
# IMPORTS (After data classes to avoid circular import issues)
# ============================================================================

# Import coordinator for real sieve execution
try:
    from coordinator import MultiGPUCoordinator
    COORDINATOR_AVAILABLE = True
except ImportError:
    COORDINATOR_AVAILABLE = False
    print("⚠️  Warning: coordinator.py not found")

# Import Bayesian optimization
try:
    from window_optimizer_bayesian import OptunaBayesianSearch
    BAYESIAN_AVAILABLE = True
except ImportError:
    BAYESIAN_AVAILABLE = False
    print("⚠️  Warning: Optuna Bayesian optimization not available")

# Import the integration layer that runs real sieves
# IMPORTANT: This must come AFTER WindowConfig/TestResult definitions

# ============================================================================
# MAIN FUNCTIONS
# ============================================================================

# [WINDOW-ANCHOR BRIEF II] Step 1's train/holdout split, named once so the holdout guard
# (utils/window_anchor_domain.py) reads the same split the files are written from. The
# value and the formula are the ones this file has always used (`int(len * 0.8)`).
STEP1_TRAIN_FRACTION = 0.8


def step1_holdout_split_point(n_records: int) -> int:
    """Combined-record index of the first holdout record: train = [:split], holdout = [split:]."""
    return int(n_records * STEP1_TRAIN_FRACTION)


class Step1DatasetHashMismatchError(RuntimeError):
    """[hash policy W2, owner 2026-12-02 11:56] The dataset bytes Step 1 read before dispatching the
    window search (and later splits into train/holdout) are not the run's frozen dataset
    (miner.dataset_authority freeze)."""


def _parse_json_bytes(raw):
    """[hash policy W5] JSON parsed from bytes exactly as the text-mode json.load(open(path)) it
    replaces: an io.TextIOWrapper over the same bytes (locale encoding, strict errors, universal
    newlines), so the same files load and the same errors are raised."""
    import io
    return json.loads(io.TextIOWrapper(io.BytesIO(raw)).read())


def _read_json_bytes(path):
    """[hash policy B1-B3, W5] (parsed JSON, the raw bytes) from one read of the file, parsed by
    _parse_json_bytes; a hash is taken on the raw bytes."""
    with open(path, 'rb') as f:
        raw = f.read()
    return _parse_json_bytes(raw), raw


def _step1_dataset_precheck(lottery_file, output_config):
    """[hash policy W2; attack s56y F1/F2] Read the dataset bytes once, BEFORE the window search is
    dispatched, and compare their sha256 with the run's frozen digest. Returns
    (raw bytes, sha256 hex of them, frozen sha256 hex or None); the split later parses these same
    bytes, so the recorded split_read_hash is the hash of the bytes checked and used.

    Frozen and different: Step1DatasetHashMismatchError, before any search, coverage record, chunk
    link, incremental config or history file exists. Frozen and unreadable: the OSError is raised
    here. Not frozen and unreadable (a harness that fakes the coordinator with a path that does
    not exist): (None, None, None), and the split reads the file where it always did."""
    try:
        from miner.dataset_authority import run_frozen_dataset_sha256 as _run_frozen_sha
        frozen_sha = _run_frozen_sha(lottery_file)
    except Exception:
        frozen_sha = None
    try:
        with open(lottery_file, 'rb') as f:
            raw = f.read()
    except OSError:
        if frozen_sha:
            raise
        return None, None, None
    split_read_sha = hashlib.sha256(raw).hexdigest()
    if frozen_sha and frozen_sha != split_read_sha:
        raise Step1DatasetHashMismatchError(
            f"STEP1_DATASET_HASH_MISMATCH: the dataset bytes Step 1 read before dispatching the "
            f"window search ({lottery_file}, sha256 {split_read_sha}) are not the run's frozen "
            f"dataset (sha256 {frozen_sha}); the file changed after the freeze. Refused before the "
            f"window search, its coverage record and chunk link, {output_config}, "
            f"train_history.json and holdout_history.json are written")
    return raw, split_read_sha, frozen_sha


class Step1RouteStartUnsupportedError(RuntimeError):
    """A Step 1 route that cannot sweep from a non-zero seed_start was asked to."""


def assert_step1_route_seed_start_supported(seed_start, *, route="",
                                            use_persistent_workers=False,
                                            use_zmq_sqlite=False, context=""):
    """[MINER SEED-START R4/R5] Refuse, BEFORE DISPATCH, a Step 1 run whose route
    cannot sweep from `seed_start`.

    Replaces G-MINER-START (stage 1, owner ruling 2026-11-14 item 2a), which refused
    the RANGE-MINER route at any non-zero start because the miner swept from 0. The
    miner now carries the start into its stripes (run_trial_miner `seed_start` ->
    serve_trial -> assign_stripes `base_start`), so the miner route is NOT refused.

    PWC and ZMQ still partition from a fixed 0: each is handed `total_seeds` only
    (persistent_worker_coordinator.py:1276, zmq_sqlite_coordinator.py:831). Owner
    decision 2026-11-14: a Step 1 run on either route with seed_start != 0 refuses
    before any dispatch, naming the reason. Neither coordinator file is edited; at
    seed_start == 0 this is a no-op and both routes are unchanged. The legacy
    coordinator reads Args.seed_start and is not refused.

    Two callers name the route: the child's entry (`run_bayesian_optimization`, and
    `run_with_config` for every planned iteration) passes the two route flags; the
    per-trial check in `run_bidirectional_test` passes `route=` for the branch it is in.
    The S7 interval guard (credit only when swept == requested) is separate and
    unchanged.
    """
    # [PWC-STAGE3 ruling 3, owner 2026-11-19] PWC is no longer refused: it partitions
    # [seed_start, seed_start + seed_count) since PWC Stage 1 (S2) and the integration
    # hands it seed_start. `use_persistent_workers` and route="pwc" are still accepted
    # so no caller changes; for PWC this is a no-op. ZMQ is unchanged.
    if route:
        use_zmq_sqlite = use_zmq_sqlite or route == "zmq"
    if seed_start != 0 and use_zmq_sqlite:
        name = "ZMQ"
        raise Step1RouteStartUnsupportedError(
            f"STEP1_ROUTE_START_UNSUPPORTED ({context}): refusing a {name} ({name.lower()}) "
            f"Step 1 run at seed_start={seed_start}. The {name} route is handed "
            f"total_seeds only and partitions from 0, so it would sweep [0, seed_count) "
            f"while the run is labelled [{seed_start}, ...). Refused before dispatch. "
            f"Use the RANGE-MINER route (--use-range-miner), which carries the start.")


def run_bayesian_optimization(
    lottery_file: str,
    trials: int,
    output_config: str,
    seed_count: int = 10_000_000,
    seed_start: int = 0,                   # [S140] coverage tracker base
    prng_type: str = 'java_lcg',
    test_both_modes: bool = False,
    strategy_name: str = 'bayesian',  # 'bayesian' or 'random'
    resume_study: bool = False,
    study_name: str = '',
    enable_pruning: bool = False,     # S115 R3
    n_parallel: int = 1,              # S115 M1
    trse_context_file: str = 'trse_context.json',  # S121 Step 0 context
    use_persistent_workers: bool = False,   # S134
    use_zmq_sqlite: bool = False,            # S158D
    pwc_transport: str = 'tcp',            # S162 TCP-PWC default
    pwc_min_workers: int = 24,             # S162 readiness gate
    worker_pool_size: int = 8,             # S134
    seed_cap_nvidia: int = 5_000_000,      # S137
    seed_cap_amd: int = 2_000_000,         # S137
    warm_start_window: int = None,         # [S166] explicit warm-start
    warm_start_offset: int = None,
    warm_start_skip_min: int = None,
    warm_start_skip_max: int = None,
    warm_start_fwd_thresh: float = None,
    warm_start_rev_thresh: float = None,
    warm_start_session_idx: int = None,    # [S166] session index for Optuna enqueue
    use_range_miner: bool = False,          # [S172 Phase 1]
    miner_stripe_size: int = 67_108_864,    # [S172 Phase 1]
    miner_substripes: int = 8,              # [S172 Phase 1]
    miner_output_dir: str = None,           # [S172 Phase 1] DEPRECATED alias (Part B §1.1)
    staging_dir: str = None,                # [S172 Staging Part B] CANONICAL, hop 2 of 3
    # [S172-BP §3, Beta C] the four staging-capacity controls, hop 2 of 3.
    staging_workers: int = 4,
    staging_queue_depth: int = 2,
    staging_deferred_max: int = None,       # None => the DERIVED bound (§2)
    staging_capacity_timeout: float = 600.0,
    # [S172 STAGING-CAPACITY AMENDMENT §1.3, Beta §4] BOTH high-waters, hop 2 of 3.
    # files: None => DERIVE the whole-trial retention requirement (§1.2).
    staging_high_water_files: int = None,
    staging_high_water_bytes: int = 16 * 1024 ** 3,
    resume_checkpoint: str = '',            # [S172 Phase-5 D6.2] hop 2 of 3
    step1_search_id: str = '',              # [STEP1-SEARCH stage 1] hop 2 of 3
    pwc_coordinator_address: str = None,    # [PWC-STAGE3] dial address; PWC only
    *,
    deliver_skip_range: bool = False,       # [SKIP-DELIVERY SWITCH] hop 2 of 3; keyword-only
    derived_anchor_domain: bool = False,    # [WINDOW-ANCHOR BRIEF II] hop 2 of 3; keyword-only
    anchor_holdout_guard: bool = False,     # [WINDOW-ANCHOR BRIEF II] hop 2 of 3; keyword-only
    step1_objective: str = 'bidirectional_count',  # [STEP1 CHEAP SCREEN] hop 2 of 3
    screen_config: Optional[str] = None,           # [STEP1 CHEAP SCREEN] hop 2 of 3
    rule_a_cap: str = 'on',                        # [ITEM 6 LANE C] Step 0 switch b, hop 2 of 3
    step1_sampler: str = 'optuna_bayesian',        # [STEP1 SAMPLER] hop 2 of 3
    step1_sampler_seed: Optional[int] = None,      # [STEP1 SAMPLER] hop 2 of 3
) -> Dict[str, Any]:
    """
    Run Bayesian optimization to find optimal window parameters
    AND generate survivors during the process.
    
    NEW IN V2.0: Supports test_both_modes parameter!
    
    This is the INTEGRATED approach - optimization runs real sieves across
    all 26 GPUs and accumulates survivors with rich metadata.
    
    Args:
        lottery_file: Path to lottery data JSON
        trials: Number of Bayesian optimization trials
        output_config: Where to save optimal_window_config.json
        seed_count: Number of seeds to test per trial
        prng_type: Base PRNG name (e.g., 'java_lcg')
        test_both_modes: If True, test BOTH constant and variable skip (NEW!)
        
    Returns:
        Dictionary with optimization results
    """
    # [S145] PRE-DISPATCH SEED-DOMAIN WALL — the CLI entry point.
    #
    # Team Beta ruling "S145 / SEED-DOMAIN SWEEP TERMINUS AND COVERAGE
    # AUTHORITY" §7. The WATCHER path applies this same wall before it spawns
    # Step 1; this is the OTHER entry point. A direct
    # `python3 window_optimizer.py --seed-start ...` invocation does not pass
    # through WATCHER, and without this it would run a full sieve across the
    # fleet and only be refused by the finalizer at publication — the expensive
    # after-the-GPU-work rejection §7 exists to eliminate.
    #
    # THE FIRST STATEMENT OF THE FUNCTION BODY, deliberately, and gated: not one
    # call of any kind may execute ahead of it. That is not a claim in a comment
    # — G-DOMAIN-PREFLIGHT walks this function's live AST and reds if any Call
    # node appears at a lower line number.
    #
    # It shares the finalizer's single SEED_DOMAIN_EXCLUSIVE_MAX (§1); this
    # module defines no domain constant of its own.
    from utils.seed_coverage_ledger import (
        assert_seed_domain_preflight as _s145_domain_wall,
        SeedDomainPreflightError as _S145DomainError,
    )
    # [R1 C.2] Values reach the wall in their AUTHORITATIVE FORM — no `int(...)`
    # coercion. `wall(True)` rejects, but `int(True) -> 1` would be accepted,
    # and `int(1.9) -> 1` would silently truncate a malformed request into a
    # legal one, defeating `_require_int`'s contract.
    try:
        _s145_domain_wall(seed_start, seed_count,
                          context=f"window_optimizer CLI {prng_type}")
    except _S145DomainError as _s145_err:
        print(f"\n❌ {_s145_err}")
        print("   Refused BEFORE dispatch: no fleet work assignment, no sieve "
              "execution, no staging, no coverage mutation.")
        raise

    # [SKIP-DELIVERY SWITCH] the one validator, right after the S145 wall (which must stay
    # the first statement) and before any coordinator exists: True or False only; None,
    # "true", 1, ... are refused, never read as off (Beta X-MINER-SKIP-SWITCH R3 Q4)
    from miner.range_miner_coordinator import validate_skip_delivery as _vsd
    _vsd(deliver_skip_range, where="run_bayesian_optimization")
    # [WINDOW-ANCHOR BRIEF II] the setting's one validator, same placement and rule
    from utils.window_anchor_domain import (validate_derived_anchor_domain as _vad,
                                            validate_anchor_holdout_guard as _vag)
    _vad(derived_anchor_domain, where="run_bayesian_optimization")
    _vag(anchor_holdout_guard, derived_anchor_domain is True, where="run_bayesian_optimization")
    # [STEP1 CHEAP SCREEN] the setting's one validator; a screen needs both Brief II settings
    from utils.step1_screen import (validate_step1_objective as _v1o,
                                    Step1ScreenError as _S1SErr)
    _v1o(step1_objective, where="run_bayesian_optimization")
    if step1_objective != 'bidirectional_count' and not (
            derived_anchor_domain is True and anchor_holdout_guard is True):
        raise _S1SErr(f"step1_objective={step1_objective!r} needs derived_anchor_domain and "
                      f"anchor_holdout_guard (the selection block lies in the train region)")
    # [ITEM 6 LANE C, Step 0 switch b] the setting's one validator, same placement and rule
    from utils.rule_a_cap import validate_rule_a_cap as _vrac
    _vrac(rule_a_cap, where="run_bayesian_optimization")
    # [STEP1 SAMPLER] the setting's one validator and refusals, same placement and rule
    from utils.step1_sampler import (validate_step1_sampler as _v1s,
                                     step1_sampler_refusals as _v1s_why,
                                     sampler_run_record as _s1s_run_record,
                                     Step1SamplerError as _S1SamErr)
    _v1s(step1_sampler, step1_sampler_seed, where="run_bayesian_optimization")
    _s1s_why = _v1s_why(step1_sampler, step1_objective=step1_objective,
                        strategy_name=strategy_name, resume_study=resume_study,
                        step1_search_id=step1_search_id)
    if _s1s_why:
        raise _S1SamErr(f"step1_sampler={step1_sampler!r} refused before any study or "
                        f"dispatch: " + "; ".join(_s1s_why))

    # [MINER SEED-START R4/R5] G-MINER-START is replaced: the RANGE-MINER route now
    # carries seed_start and is not refused; PWC and ZMQ, which partition from 0, are
    # refused at a non-zero start (owner decision 2026-11-14). Before the coordinator
    # exists, as G-MINER-START was.
    assert_step1_route_seed_start_supported(
        seed_start, use_persistent_workers=use_persistent_workers,
        use_zmq_sqlite=use_zmq_sqlite, context=f"window_optimizer CLI {prng_type}")

    # [hash policy W2; attack s56y F1/F2] the dataset is read once HERE, before the coordinator
    # exists and before the window search is dispatched; a frozen run whose file changed after
    # the freeze stops now (Step1DatasetHashMismatchError), so no search, coverage record, chunk
    # link, incremental config or history file is written. The split below uses these bytes.
    _lottery_raw, _split_read_sha, _frozen_sha = _step1_dataset_precheck(lottery_file, output_config)
    # [s935a B2] the same bytes, parsed once here and again used by the split below: the sampler
    # is offered only the session sets this dataset holds (None: all of them, the call as before)
    _lottery_data = None if _lottery_raw is None else _parse_json_bytes(_lottery_raw)
    _session_range = SearchBounds().offer_sessions_held(_lottery_data)

    if not COORDINATOR_AVAILABLE:
        print("❌ Error: coordinator.py not available")
        print("   Cannot run sieves without coordinator")
        sys.exit(1)

    # Lazy import to avoid circular dependency
    try:
        from window_optimizer_integration_final import (
            add_window_optimizer_to_coordinator, run_bidirectional_test,
            resolve_directional_threshold, ThresholdResolutionError,   # [S178 P0-3]
        )
        integration_available = True
    except ImportError as e:
        integration_available = False
        print(f"⚠️  Warning: window_optimizer_integration_final.py import failed: {e}")

    if not integration_available:
        print("❌ Error: window_optimizer_integration_final.py not available")
        print("   This provides the integration between optimizer and coordinator")
        sys.exit(1)

    print("\n" + "="*80)
    print("BAYESIAN WINDOW OPTIMIZATION WITH REAL SIEVES")
    print("="*80)
    print(f"Lottery file: {lottery_file}")
    print(f"Trials: {trials}")
    print(f"Seed count: {seed_count:,}")
    print(f"PRNG type: {prng_type}")
    if test_both_modes:
        print(f"Mode: TESTING BOTH CONSTANT AND VARIABLE SKIP")  # NEW!
        print(f"  - Will test {prng_type} (constant)")
        print(f"  - Will test {prng_type}_hybrid (variable)")
    else:
        print(f"Mode: CONSTANT SKIP ONLY (original behavior)")
    print(f"Output: {output_config}")
    print("="*80 + "\n")

    # Initialize coordinator
    print("🔧 Initializing 26-GPU coordinator...")
    coordinator = MultiGPUCoordinator(config_file="distributed_config.json", resume_policy="restart")

    # S134: wire persistent worker flags onto coordinator so integration gate can read them
    coordinator.use_persistent_workers = use_persistent_workers
    coordinator.use_zmq_sqlite = use_zmq_sqlite
    coordinator.pwc_transport   = pwc_transport    # S162
    coordinator.pwc_min_workers = pwc_min_workers  # S162
    if use_persistent_workers:
        # [PWC-STAGE3] set only on a PWC run, so a RANGE-MINER or legacy coordinator
        # carries exactly the attributes it carried before
        coordinator.pwc_coordinator_address = pwc_coordinator_address
    if use_zmq_sqlite:
        print(f"   [S158D] ZMQ-SQLite coordinator ENABLED")
    coordinator.worker_pool_size        = worker_pool_size
    if use_persistent_workers:
        print(f"   [S134] Persistent worker mode ENABLED (pool_size={worker_pool_size} per rig)")
    # S137: wire seed cap flags onto coordinator so integration final can read them
    coordinator.seed_cap_nvidia = seed_cap_nvidia
    coordinator.seed_cap_amd    = seed_cap_amd

    # [S172 Phase 1] Wire miner flags onto coordinator so the integration-final gate
    # (window_optimizer_integration_final.py:_use_miner) can read them.
    coordinator.use_range_miner   = use_range_miner
    if deliver_skip_range is True:
        # [SKIP-DELIVERY SWITCH] set ONLY when on: a baseline coordinator is unchanged
        coordinator.deliver_skip_range = True
        print("   [SKIP-DELIVERY] ON: RANGE-MINER phases 1-2 sieve each trial's own "
              "[skip_min, skip_max] (baseline: [0, 16])")
    coordinator.miner_stripe_size = miner_stripe_size
    coordinator.miner_substripes  = miner_substripes
    coordinator.miner_output_dir  = miner_output_dir
    # [S172 Staging Part B §1.1] hop 2 of the three-hop route (§2.15): the CANONICAL
    # coordinator staging path. Previously `getattr(coordinator, 'staging_dir', None)`
    # at window_optimizer_integration_final.py:1466 was a DEAD READ — nothing in the
    # tree ever assigned this attribute outside tests/, so every miner-backed WATCHER
    # run resolved staging to None and died at the first sub-stripe result.
    coordinator.staging_dir       = staging_dir
    # [S172-BP §3, Beta C] hop 2 of the route for the four staging-capacity
    # controls. window_optimizer_integration_final.py reads each of these off the
    # coordinator (`getattr(coordinator, 'staging_workers', 4)` etc.); without the
    # assignment here every one of those is a DEAD READ — the identical defect
    # shape Part B closed for staging_dir, and the reason the 64-deep deferred
    # queue could only ever be changed by editing source.
    coordinator.staging_workers          = staging_workers
    coordinator.staging_queue_depth      = staging_queue_depth
    coordinator.staging_deferred_max     = staging_deferred_max
    coordinator.staging_capacity_timeout = staging_capacity_timeout
    # [S172 STAGING-CAPACITY AMENDMENT §1.3, Beta §4] hop 2 for BOTH high-waters.
    # These were the last two staging controls still reaching the coordinator only
    # through a `getattr(..., <literal>)` default at
    # window_optimizer_integration_final.py:1467-1468 — and that literal had already
    # gone stale (512 there vs the committed dataclass default), so the production
    # source of the file ceiling was a number that matched nothing.
    coordinator.staging_high_water_files = staging_high_water_files
    coordinator.staging_high_water_bytes = staging_high_water_bytes
    if use_range_miner:
        print(f"   [S172 Phase 1] RANGE-MINER backend ENABLED "
              f"(stripe={miner_stripe_size}, substripes={miner_substripes})")
        # Part B §1.1: worker-local OUTPUT keeps its documented auto-detect;
        # COORDINATOR STAGING has no implicit fallback and is reported separately.
        # The old single line printed "auto (/dev/shm/...)" on a run whose staging
        # was unset, which made a broken configuration read as an auto-detected one.
        print(f"   [S172 Phase 1] Worker output dir (auto-detect allowed): "
              f"{miner_output_dir or 'auto (/dev/shm/prng/miner/ if writable, else ~/miner_output/)'}")
        print(f"   [S172 Part B] Coordinator staging_dir (canonical, NO auto-detect): "
              f"{staging_dir or 'NOT SET — run will fail closed before dispatch'}")
        print(f"   [S172-BP] Staging capacity: workers={staging_workers} "
              f"queue_depth={staging_queue_depth} "
              f"deferred_max="
              f"{staging_deferred_max if staging_deferred_max is not None else 'DERIVED'} "
              f"capacity_timeout={staging_capacity_timeout}s")
        print(f"   [S172-CAP] Staging high-water: files="
              f"{staging_high_water_files if staging_high_water_files is not None else 'DERIVED (whole-trial retention)'} "
              f"bytes={staging_high_water_bytes} (runtime-enforced; no "
              f"authoritative max shard-size contract exists to derive it from)")

    # Add window optimizer to coordinator (this adds the optimize_window method)
    add_window_optimizer_to_coordinator()

    # Run optimization (this will run real sieves and accumulate survivors)
    print("\n🚀 Starting Bayesian optimization with real sieve execution...\n")

    results = coordinator.optimize_window(
        dataset_path=lottery_file,
        seed_start=seed_start,             # [S140] from coverage tracker
        seed_count=seed_count,
        prng_base=prng_type,
        test_both_modes=test_both_modes,  # NEW: Pass through to integration layer
        strategy_name=strategy_name,
        max_iterations=trials,
        output_file='window_optimization_results.json',
        resume_study=resume_study,
        study_name=study_name,
        enable_pruning=enable_pruning,  # S115 wire-up
        n_parallel=n_parallel,          # S115 wire-up
        trse_context_file=trse_context_file,  # S121 Step 0 context
        warm_start_window=warm_start_window,      # [S166]
        warm_start_offset=warm_start_offset,
        warm_start_skip_min=warm_start_skip_min,
        warm_start_skip_max=warm_start_skip_max,
        warm_start_fwd_thresh=warm_start_fwd_thresh,
        warm_start_rev_thresh=warm_start_rev_thresh,
        warm_start_session_idx=warm_start_session_idx,  # [S166]
        # [S172 Phase-5 D6.2] HOP 2 OF 3. Without this explicit kwarg the value
        # never reaches the method, and adding the parameter to
        # `optimize_window` alone would leave the resume path dead — the
        # `Advisor -> strategy_recommendation.json -> WATCHER` dead-chain
        # pattern. Hop 1 is the manifest's `default_params`; hop 3 is the
        # `optimize_window` signature.
        resume_checkpoint=resume_checkpoint,
        # [STEP1-SEARCH stage 1] HOP 2 OF 3 — without this explicit kwarg the value
        # never reaches optimize_window (hop 3).
        step1_search_id=step1_search_id,
        # [WINDOW-ANCHOR BRIEF II] HOP 2 OF 3, passed ONLY when on so a bounded run's call
        # is the same call as before
        **({'derived_anchor_domain': True} if derived_anchor_domain is True else {}),
        **({'anchor_holdout_guard': True} if anchor_holdout_guard is True else {}),
        # [STEP1 CHEAP SCREEN] HOP 2 OF 3, passed ONLY when not the default
        **({'step1_objective': step1_objective, 'screen_config': screen_config}
           if step1_objective != 'bidirectional_count' else {}),
        # [ITEM 6 LANE C, Step 0 switch b] HOP 2 OF 3, passed ONLY when off, so a default
        # run's call is the same call as before
        **({'rule_a_cap': 'off'} if rule_a_cap == 'off' else {}),
        # [STEP1 SAMPLER] HOP 2 OF 3, passed ONLY when not the default
        **({'step1_sampler': step1_sampler, 'step1_sampler_seed': step1_sampler_seed}
           if step1_sampler != 'optuna_bayesian' else {}),
        # [s935a B2] HOP 2 OF 2, passed ONLY when the dataset narrows the offered session sets
        **({'session_index_range': _session_range} if _session_range else {}),
    )

    from utils.checkpoint_folder_lock import guard_run_write as _d4_guard_wo   # [B123 d4, s424a]
    _d4_guard_wo('exhaustive_progress (prng_analysis.db)')   # lock check after the publication (owner 11:18 AM)
    # [S140] SEED COVERAGE WRITE-BACK — log this run's range to exhaustive_progress
    # Runs once per Step 1 completion. Enables WATCHER to advance seed_start next run.
    try:
        from database_system import DistributedPRNGDatabase as _DBM
        _db = _DBM()
        _best_result = results.get('best_result', {})
        _survivors = _best_result.get('bidirectional_survivors', [])
        _best_seed = None
        if _survivors and isinstance(_survivors[0], dict):
            _best_seed = _survivors[0].get('seed', None)
        elif _survivors and isinstance(_survivors[0], int):
            _best_seed = _survivors[0]
        _db.update_exhaustive_progress(
            search_id=f'step1_{prng_type}_{int(seed_start)}',
            prng_type=prng_type,
            mapping_type='bidirectional',
            seed_range_start=seed_start,
            seed_range_end=seed_start + seed_count,
            seeds_completed=seed_count,
            best_score=results.get('best_score'),
            best_seed=_best_seed
        )
        print(f'   [COVERAGE] Logged range {seed_start:,} → {seed_start + seed_count:,} '
              f'for {prng_type} (best_seed={_best_seed})')
    except Exception as _e:
        print(f'   [COVERAGE] Write-back failed (non-fatal): {_e}')

    # Save optimal config for downstream use
    best_config = results['best_config']

    # Extract survivor counts from results (nested in best_result)
    best_result = results.get('best_result', {})
    forward_count = best_result.get('forward_count', 0)
    reverse_count = best_result.get('reverse_count', 0)
    bidirectional_count = best_result.get('bidirectional_count', 0)
    
    # [B123] the top-level window fields describe the newest trial that contributed survivors to
    # the generation ON DISK, not this run's best. best_config / best_result stay this run's own
    # (the TRSE entry and the confidence below are about this run).
    from window_optimizer_bayesian import (b123_error_text, b123_print,
                                           describe_published_generation, published_window_fields)
    _unreadable = {}
    try:
        _published = describe_published_generation()
    except Exception as _e:
        # The generation is already published: failing here would lose this file and
        # train_history.json, and a retry would publish again. Say so in the file instead.
        _published = {'published_generation_id': results.get('published_generation_id'),
                      'published_trials': []}
        _unreadable = {'published_generation_error': b123_error_text(_e)}
        b123_print(f"⚠️  [B123] the published generation could not be described: "
                   f"{b123_error_text(_e)}")
    _published_fields = published_window_fields(_published)
    _this_run_contributed = None if _unreadable else any(
        t['generation_id'] == results.get('published_generation_id')
        for t in _published['published_trials'])
    _described_config = (_published['published_trials'][0] if _published_fields
                         else best_config)

    optimal_config = {
        'window_size': best_config['window_size'],
        'offset': best_config['offset'],
        'skip_min': best_config['skip_min'],
        'skip_max': best_config['skip_max'],
        'sessions': best_config['sessions'],
        'prng_type': prng_type,
        'test_both_modes': test_both_modes,  # NEW: Record whether we tested both modes
        'seed_count': seed_count,
        'optimization_score': results['best_score'],
        # Survivor counts for watcher evaluation
        'forward_count': forward_count,
        'reverse_count': reverse_count,
        'bidirectional_count': bidirectional_count
    } if not _published_fields else {
        # [B123] every one of these comes from ONE trial: the newest that contributed survivors
        # to the generation on disk (its own run's seed_count and skip mode included)
        'prng_type': prng_type, **_published_fields}
    optimal_config.update(
        window_fields_describe=('newest_published_trial' if _published_fields
                                else 'best_trial_of_run_published_generation_unreadable'
                                if _unreadable else 'best_trial_of_run_not_published'),
        **_published, **_unreadable,
        this_run_contributed_survivors=_this_run_contributed,
        latest_trial=results.get('latest_trial'),
        **{k: results[k] for k in ('settings_file_write_error',) if k in results},  # why it failed
    )
    # [WINDOW-ANCHOR BRIEF II] recorded only when on; a bounded run's file is unchanged.
    # `offset` above keeps its legacy name and means window_anchor.
    if derived_anchor_domain is True:
        _wad = results.get('window_anchor_domain')
        optimal_config['window_anchor_domain'] = _wad if _wad is not None else {'mode': 'derived'}
    # [STEP1 CHEAP SCREEN] recorded only when on
    if step1_objective != 'bidirectional_count':
        optimal_config['step1_screen'] = results.get('step1_screen') or {
            'objective': step1_objective}
    # [ITEM 6 LANE C, Step 0 switch b] recorded only when off; a default run's file is unchanged
    if rule_a_cap == 'off':
        optimal_config['rule_a_cap'] = results.get('rule_a_cap') or {
            'setting': 'off', 'switch': '--rule-a-cap off'}
    # [STEP1 SAMPLER] recorded only when not the default; a default run's file is unchanged.
    # The record is the study body's own sampler metadata (class, module, seed, label).
    # A missing or mismatched record is refused; no fallback label is written (fix s90df #5).
    if step1_sampler != 'optuna_bayesian':
        optimal_config['step1_sampler'] = _s1s_run_record(results, step1_sampler,
                                                          step1_sampler_seed)

    # === MERGE INCREMENTAL OUTPUT FIELDS (Patch 2026-01-18) ===
    # Preserve fields from incremental saves (crash recovery data)
    if Path(output_config).exists():
        try:
            with open(output_config, 'r') as f:
                existing = json.load(f)
            # Preserve incremental tracking fields
            # [Q1 s132a] the this-run scope label, attempts and the labelled study-wide
            # counts travel with completed_trials / total_trials so the final file keeps
            # one consistent scope (Beta X-STEP1-RESUME R1 Q1)
            incremental_fields = ['status', 'completed_trials', 'total_trials', 
                                  'trial_count_scope', 'attempted_trials',
                                  'study_completed_trials', 'study_finished_trials_before_run',
                                  'best_trial_number', 'best_value', 'best_bidirectional_count',
                                  'last_updated', 'last_trial_number', 'last_trial_value']
            for field in incremental_fields:
                if field in existing:
                    optimal_config[field] = existing[field]
            # Mark as complete since we finished successfully
            optimal_config['status'] = 'complete'
            optimal_config['completed_at'] = datetime.now().isoformat()
        except (json.JSONDecodeError, IOError):
            pass  # If file is corrupt, just use new config
    # === END MERGE ===

    # === [S178 P0-3] D-4: METADATA REPORTS WHAT EXECUTED — IT DOES NOT INVENT ===
    #
    # This block used to emit `best_config.get('forward_threshold', 0.72)` and
    # `... .get('reverse_threshold', 0.81)`. Those literals were a SECOND
    # threshold authority, independent of the configuration actually requested
    # and executed — the sixth instance of the dual-authority pattern, in the
    # very file repaired at 8a55a68. 0.81 also exceeded the live governance
    # ceiling of 0.75, but Team Beta ruled the ceiling violation the SYMPTOM;
    # the defect is dual authority.
    #
    # Resolution goes through the single authority,
    # resolve_directional_threshold() — no second resolution path. `explicit`
    # and `default` are deliberately left unset so that the ONLY source is the
    # winning trial's own config: `is None` is the sole fallback trigger, so a
    # legitimate 0.0 survives, and when nothing resolves the resolver raises
    # rather than inventing. On a raise the field is OMITTED. It is never
    # replaced by a constant and never clamped into range.
    _best_config_view = _MappingAttrView(_described_config)
    _executed_thresholds = {}
    for _direction in ('forward', 'reverse'):
        try:
            _executed_thresholds[_direction] = resolve_directional_threshold(
                _best_config_view, _direction)
        except ThresholdResolutionError as _err:
            print(f"⚠️  [D-4] no authoritative executed {_direction} threshold "
                  f"for the winning trial — OMITTING the field rather than "
                  f"substituting a value: {_err}")

    # Provenance (observed/executed) and proposal (recommendation to the next
    # step) are separate concerns and separate fields. They currently carry the
    # same numbers because no governed threshold RECOMMENDER exists — inventing
    # a recommendation is precisely the defect being repaired here. When one is
    # introduced it writes `suggested_params`; `executed_thresholds` must keep
    # reporting what the sieve actually ran.
    if _executed_thresholds:
        optimal_config['executed_thresholds'] = {
            **{f"{_d}_threshold": _v for _d, _v in _executed_thresholds.items()},
            'source': ('newest_published_trial' if _published_fields
                       else 'winning_trial_window_config'),
            'resolver': 'window_optimizer_integration_final.resolve_directional_threshold',
        }

    _suggested_params = {
        "window_size": _described_config['window_size'],
        "k_folds": 5,
    }
    for _direction, _value in _executed_thresholds.items():
        _suggested_params[f"{_direction}_threshold"] = _value

    # Create train/holdout split from lottery data
    # [hash policy B1] written BEFORE the config, so the config can carry the sha256 of the bytes
    # written. [W2; attack s56y F1/F2] The split parses the bytes read and checked against the
    # frozen digest before dispatch (_step1_dataset_precheck): no second read of the dataset.
    print("\n📊 Splitting lottery data for train/holdout...")
    if _lottery_raw is None:   # not frozen and unreadable before dispatch: read here, as before
        lottery_data, _lottery_raw = _read_json_bytes(lottery_file)
        _split_read_sha = hashlib.sha256(_lottery_raw).hexdigest()
    else:
        lottery_data = _lottery_data   # [s935a B2] parsed once, before dispatch
    if isinstance(lottery_data, list) and len(lottery_data) > 0:
        if isinstance(lottery_data[0], dict) and "draw" in lottery_data[0]:
            full_history = [d["draw"] for d in lottery_data]
        else:
            full_history = lottery_data
    else:
        full_history = lottery_data
    split_point = step1_holdout_split_point(len(full_history))   # == int(len * 0.8)
    # [ITEM 7 U4] slice reservation, read by default with no flag (plan v3 B.2b): the holdout
    # [split, N) is a label range for Steps 2-3 and is refused if it overlaps a sealed slice
    # or the active slice; the dataset is bound to the reserved one first. Train is not a
    # label range and is not checked. Nothing is written before the check passes.
    from utils.gate_reservation import check_range as _gr_check_range
    _gr_check_range(int(split_point), int(len(full_history)), purpose="step1_split",
                    dataset_path=lottery_file)
    # [ITEM 7 U4 end]
    train_data = full_history[:split_point]
    holdout_data = full_history[split_point:]
    _history_sha256 = {}
    from utils.checkpoint_folder_lock import guard_run_write as _d4_guard_wo   # [B123 d4, s424a]
    _d4_guard_wo('train_history.json and holdout_history.json')   # lock check after the publication (owner 11:18 AM)
    for _hname, _hdata in (("train_history.json", train_data), ("holdout_history.json", holdout_data)):
        _hbytes = json.dumps(_hdata, indent=2).encode("utf-8")   # the bytes json.dump wrote
        with open(_hname, "wb") as f:
            f.write(_hbytes)
        _history_sha256[_hname] = "sha256:" + hashlib.sha256(_hbytes).hexdigest()
    print(f"✅ Saved {len(train_data)} training draws to train_history.json")
    print(f"✅ Saved {len(holdout_data)} holdout draws to holdout_history.json")

    # [hash policy B2] the dataset input carries its sha256: the run's frozen digest when this path
    # is the frozen one, else the sha256 of the bytes the split above read. [W2] With a freeze, the
    # sha256 of the bytes the split read is recorded next to it (equal, or the run stopped before
    # the window search was dispatched).
    _dataset_input = {"file": lottery_file, "required": True}
    _dataset_input["hash"] = "sha256:" + (_frozen_sha or _split_read_sha)
    _dataset_input["hash_source"] = "run_freeze" if _frozen_sha else "split_read"
    if _frozen_sha:
        _dataset_input["split_read_hash"] = "sha256:" + _split_read_sha

    # Inject agent_metadata for pipeline chaining
    run_id = f"step1_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(str(results)) % 100000:05d}"
    optimal_config = inject_agent_metadata(
        optimal_config,
        inputs=[_dataset_input],
        outputs=["optimal_window_config.json", "bidirectional_survivors.json",
                 "train_history.json", "holdout_history.json"],
        pipeline_step=1,
        follow_up_agent="scorer_meta_agent",
        confidence=min(0.95, results['best_score'] * 10) if results['best_score'] > 0 else 0.5,
        suggested_params=_suggested_params,
        reasoning=f"Optimization found {results.get('survivors_count', 'N/A')} survivors with score {results['best_score']:.4f}"
    )
    optimal_config["run_id"] = run_id
    # [hash policy B1] sha256 of the two history files as written above (Steps 2-5 read them)
    optimal_config["agent_metadata"]["output_hashes"] = _history_sha256

    from utils.checkpoint_folder_lock import guard_run_write as _d4_guard_wo   # [B123 d4, s424a]
    _d4_guard_wo('final optimal_window_config.json')   # lock check after the publication (owner 11:18 AM)
    with open(output_config, 'w') as f:
        json.dump(optimal_config, f, indent=2)

    print(f"\n✅ Optimal configuration saved to: {output_config}")
    if step1_sampler != 'optuna_bayesian':
        # [STEP1 SAMPLER] fix pass 3 (attack s92x #9): under the random control the study body and
        # optimize_window (hop 3) leave optimal_window_config.json in_progress with its verified
        # record. It is marked complete only now, after the validated final config was written
        # above, and only if it carries exactly the record that config carries. A default run
        # never reaches this line (the study body finalized it, as before).
        # Fix pass 5 (Beta X-RANDOM-SCREEN R2 Finding 1): when --output IS the standard path,
        # the write above already published the complete config with this record (status
        # complete from the merge above), so it is published once and not reopened here.
        # With an alternate --output, the provisional standard-path file is marked complete by
        # an atomic replace (finalize_incremental_output), so a failed write leaves it as it was.
        if os.path.realpath(output_config) != os.path.realpath("optimal_window_config.json"):
            from window_optimizer_bayesian import finalize_incremental_output as _s1s_fin
            from utils.checkpoint_folder_lock import guard_run_write as _d4_guard_wo   # [B123 d4, s424a]
            _d4_guard_wo('optimal_window_config.json complete mark')   # lock check after the publication (owner 11:18 AM)
            _s1s_fin(None, "optimal_window_config.json",
                     expected_sampler_record=optimal_config['step1_sampler'])

    # [S121] Feed winning window back as a confirmed_windows entry.
    # Builds a regime→window lookup table over multiple runs.
    # Passive: never raises, never blocks pipeline if trse_context.json is absent.
    # [Step 0 repair 2026-11-28, F2/F3] the entry goes to the separate history file
    # beside the context (trse_context_io.history_path_for); the context itself is
    # only read here, never written, so Step 1 cannot refresh Step 0.
    try:
        _trse_path = trse_context_file if trse_context_file else 'trse_context.json'
        if os.path.exists(_trse_path) and bidirectional_count > 0:
            from trse_context_io import (
                RECORD_KIND as _TRSE_KIND, STEP1_SOURCE as _TRSE_SRC,
                append_history_entry as _trse_append,
                carry_legacy_windows as _trse_carry,
                context_matches as _trse_matches,
                dataset_identity_from_bytes as _trse_ds_ident_b,
                history_path_for as _trse_hist_for,
            )
            _ctx, _ctx_raw = _read_json_bytes(_trse_path)   # [hash policy B3] hashed and parsed from one read
            _entry = {
                "window_size":            best_config['window_size'],
                "offset":                 best_config['offset'],
                "skip_min":               best_config['skip_min'],
                "skip_max":               best_config['skip_max'],
                "bidirectional_survivors": bidirectional_count,
                "optimization_score":     results['best_score'],
                "regime_at_time":         _ctx.get('current_regime'),
                "regime_type":            _ctx.get('regime_type', 'unknown'),
                "regime_stable":          _ctx.get('regime_stable', False),
                "timestamp":              datetime.now().isoformat()
            }
            # What this entry is, and which draws and which context it came from.
            # [attack s56y (e)] the identity of the bytes checked before dispatch, not a new read
            _ds = _trse_ds_ident_b(_lottery_raw, lottery_file)
            _ok, _why = _trse_matches(_ctx, _ds)
            _cid = _ctx.get('context_identity') if isinstance(_ctx.get('context_identity'), dict) else {}
            _entry.update({
                "source":                 _TRSE_SRC,
                "record_kind":            _TRSE_KIND,
                "dataset":                _ds,
                "context_generated_utc":  _cid.get('generated_utc'),
                "context_dataset_sha256": (_cid.get('dataset') or {}).get('sha256'),
                "context_file_sha256":    hashlib.sha256(_ctx_raw).hexdigest(),  # [hash policy B3]
                "context_accepted":       _ok,
                "context_refusal_reason": None if _ok else _why,
            })
            _hist_path = _trse_hist_for(_trse_path)
            from utils.checkpoint_folder_lock import guard_run_write as _d4_guard_wo   # [B123 d4, s424a]
            _d4_guard_wo('TRSE confirmed-window history')   # lock check after the publication (owner 11:18 AM)
            _trse_carry(_trse_path, _hist_path)
            # Keep last 50 confirmed entries — avoids unbounded growth (cap in append_history_entry)
            _trse_append(_hist_path, _entry)
            print(f"   [TRSE] Confirmed window W{best_config['window_size']}_O{best_config['offset']} "
                  f"({bidirectional_count} survivors) logged to {_hist_path}")
    except Exception as _e:
        print(f"   [TRSE] confirmed_windows update failed (non-fatal): {_e}", flush=True)

    # [B123 d4, s424a] the last check of the run: a lock file replaced after the last write's
    # check still ends the run non-zero, with the REFUSED line (nothing is written after this)
    from utils.checkpoint_folder_lock import guard_run_write as _d4_guard_wo   # [B123 d4, s424a]
    _d4_guard_wo('end of the Step 1 run')
    return results


def _s145_plan_iterations(iterations):
    """Validate the plan's iteration count (S145 R1 Blocker C).

    Raises the wall's own error type so the caller's single `except
    SeedDomainPreflightError` arm covers the whole plan validation, and so a
    malformed `iterations` is refused with the same fail-closed vocabulary as a
    malformed seed range. `bool` is rejected for the same reason the wall
    rejects it: `True == 1` in Python.
    """
    from utils.seed_coverage_ledger import SeedDomainPreflightError
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise SeedDomainPreflightError(
            f"seed_domain_preflight [run_with_config plan]: iterations must be "
            f"a Python int, got {iterations!r} ({type(iterations).__name__})."
        )
    if iterations <= 0:
        raise SeedDomainPreflightError(
            f"seed_domain_preflight [run_with_config plan]: iterations "
            f"{iterations} must be strictly positive."
        )
    return iterations


class IncompletePublishedSettingsError(ValueError):
    """A Step 1 settings file was given to --config-file, but it does not hold every setting."""


def _b123_check_window_fields(config, config_file, session_options):
    """[B123 s285a point 6] Any --config-file, also one written by hand: a window field that is
    there must be one the sieve can run, or the run is refused before any coordinator exists, with
    a message naming the field. An absent field keeps its default, as before. `session_options` are
    the governed session sets (SearchBounds.session_options)."""
    if not isinstance(config, dict):
        raise IncompletePublishedSettingsError(
            f"{config_file} cannot be used with --config-file: it is not a JSON object. "
            f"No sieve was started.")

    def whole(v, least, most=None):
        return (isinstance(v, int) and not isinstance(v, bool) and v >= least
                and (most is None or v <= most))
    # [B123 s326a, attack s320a F5] the GPU worker passes each skip bound to the kernel as a
    # 32-bit signed integer (sieve_gpu_worker.py:214, cp.int32(skip_min), cp.int32(skip_max)); a
    # larger value would wrap silently (2**32+5 -> 5, 2**31+5 -> negative), so it is refused here.
    # [s367a, owner 2026-12-14 08:53: "the --config-file route must use the same 2^31-2 ceiling"]
    # the ceiling is check_skip_bounds' shared _B123_SKIP_BOUND_MAX: the kernel loop
    # `skip <= skip_max; skip++` (prng_registry.py:421) does not end at 2^31-1
    most = _B123_SKIP_BOUND_MAX
    _why = (f'a whole number from 0 to {most}: the sieve worker passes it as a 32-bit signed '
            f'integer, and the kernel\'s skip loop does not end at {most + 1}')
    rules = (('window_size', 1, None, 'a whole number of at least 1'),
             ('offset', 0, None, 'a whole number of at least 0'),
             ('skip_min', 0, most, _why),
             ('skip_max', 0, most, _why))
    bad = [f"{k}={config[k]!r} (must be {what})" for k, least, top, what in rules
           if k in config and not whole(config[k], least, top)]
    # [B123 s313a, Beta R2 Q3] the pair is resolved ONCE, with the defaults the sieve call uses
    # for an absent bound, and the resolved pair is what is checked and what run_with_config
    # dispatches: a lone skip_min above the default maximum (or a lone skip_max below the default
    # minimum) is refused here, never sent to the sieve as an empty range
    skip_pair = _b123_resolve_skip_pair(config)
    if not bad and skip_pair[0] > skip_pair[1]:
        absent = [f"{k} absent, so the default {d} was used" for k, d in
                  zip(('skip_min', 'skip_max'), _B123_SKIP_DEFAULTS) if k not in config]
        bad.append(f"skip_min={skip_pair[0]!r} is above skip_max={skip_pair[1]!r}"
                   + (f" ({'; '.join(absent)})" if absent else ""))
    known = {s for option in session_options for s in option}
    sessions = config.get('sessions')
    if 'sessions' in config and not (
            isinstance(sessions, list) and sessions and len(set(map(repr, sessions))) == len(sessions)
            and all(isinstance(s, str) and s in known for s in sessions)):
        bad.append(f"sessions={sessions!r} (must be a list of distinct names from "
                   f"{sorted(known)})")
    if bad:
        raise IncompletePublishedSettingsError(
            f"{config_file} cannot be used with --config-file: {'; '.join(bad)}. "
            f"No sieve was started.")
    return skip_pair


# [B123 s313a] the (skip_min, skip_max) run_with_config has always used for an absent skip bound
_B123_SKIP_DEFAULTS = (0, 50)
# [B123 s326a, attack s320a F5] the int32 cast limit: sieve_gpu_worker.py:214 casts each bound
# with cp.int32, and nothing above this survives the cast
_B123_SKIP_INT32_MAX = 2 ** 31 - 1
# [s363a, owner 2026-12-14 08:13 F3; s367a, owner 08:53] the largest skip bound accepted on both
# Step 1 routes, check_skip_bounds (sampler bounds) and _b123_check_window_fields (the
# --config-file pair): the kernel loop `skip <= skip_max; skip++` (prng_registry.py:421) does not
# end at INT32_MAX
_B123_SKIP_BOUND_MAX = _B123_SKIP_INT32_MAX - 1


def _b123_resolve_skip_pair(config):
    """[B123 s313a, Beta R2 Q3] THE one place that turns a --config-file into the skip pair the
    sieve gets: each bound from the config, an absent one from _B123_SKIP_DEFAULTS. Validation of
    the resolved pair is _b123_check_window_fields'; the caller dispatches exactly what it returns."""
    return tuple(config.get(k, d) for k, d in zip(('skip_min', 'skip_max'), _B123_SKIP_DEFAULTS))


# What a Step 1 file of main writes as `executed_thresholds` beside the thresholds
# (window_optimizer.py, the D-4 block of the optimal-config writer).
_B123_EXECUTED_SOURCES = ('winning_trial_window_config', 'newest_published_trial')
_B123_EXECUTED_RESOLVER = 'window_optimizer_integration_final.resolve_directional_threshold'


def _b123_executed_record(config, config_file):
    """[B123 s285a point 6] The `executed_thresholds` record of a Step 1 file, checked: {direction:
    threshold} of the directions it records; {} when the config has no such record (written by
    hand). The record is intact only when it has exactly the shape the writer gives it: a dict
    with `source` and `resolver` as written, nothing else but the two thresholds, and each
    threshold that is there a number from 0 to 1. Anything else is damage, and the run is refused
    (owner, 2026-12-10 23:55: never guess past damage). The file has no sha256 of its own, so a
    threshold changed to another possible one cannot be seen."""
    if 'executed_thresholds' not in config:
        return {}
    from window_optimizer_bayesian import b123_is_threshold
    record = config['executed_thresholds']
    names = ('forward_threshold', 'reverse_threshold')
    if not (isinstance(record, dict) and set(record) <= {*names, 'source', 'resolver'}
            and record.get('source') in _B123_EXECUTED_SOURCES
            and record.get('resolver') == _B123_EXECUTED_RESOLVER
            and all(b123_is_threshold(record[k]) for k in names if k in record)):
        raise IncompletePublishedSettingsError(
            f"{config_file} cannot be used with --config-file: its executed_thresholds record is "
            f"damaged ({record!r:.200}), so the thresholds its sieve ran cannot be known. "
            f"No sieve was started.")
    return {k.split('_')[0]: float(record[k]) for k in names if k in record}


def _b123_config_for_reuse(config, config_file):
    """[B123] The executed thresholds that a Step 1 file recorded, {} for a config without them.

    A Step 1 file says with `window_fields_describe` which trial its window fields describe. When
    that trial's settings could not be proven they are null in the file, on purpose. Such a file
    cannot be replayed: this raises and names what is missing and why, so nothing is replaced by a
    default. S178 D-4: `executed_thresholds` is what the sieve ran, separate from a proposal.

    s285a point 6: a Step 1 file written by main (no `window_fields_describe`) that records
    executed thresholds is replayed at them when that record is intact, and refused when it is
    damaged; a direction it does not record, with no threshold of its own in the file, is refused
    too: the code cannot tell what ran. A threshold written in the config itself wins, as before."""
    if not isinstance(config, dict):
        return {}
    if 'window_fields_describe' not in config:
        recorded = _b123_executed_record(config, config_file)
        if not recorded and 'executed_thresholds' not in config:
            return {}
        from window_optimizer_bayesian import b123_is_threshold
        unknown = [d for d in ('forward', 'reverse')
                   if d not in recorded and not b123_is_threshold(config.get(f'{d}_threshold'))]
        if unknown:
            raise IncompletePublishedSettingsError(
                f"{config_file} cannot be used with --config-file: its executed_thresholds record "
                f"has no {' and no '.join(f'{d}_threshold' for d in unknown)}, so the threshold its "
                f"sieve ran cannot be known. Add the threshold to a copy of the file if you know "
                f"it. No sieve was started.")
        return recorded
    _b123_executed_record(config, config_file)

    from window_optimizer_bayesian import b123_is_threshold

    def number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    missing = [k for k in ('window_size', 'offset', 'skip_min', 'skip_max')
               if not number(config.get(k))]
    sessions = config.get('sessions')
    if not (isinstance(sessions, list) and sessions and all(isinstance(s, str) for s in sessions)):
        missing.append('sessions')
    executed, recorded = config.get('executed_thresholds'), {}
    for direction in ('forward', 'reverse'):
        value = executed.get(f'{direction}_threshold') if isinstance(executed, dict) else None
        if b123_is_threshold(value):
            recorded[direction] = float(value)
        elif value is not None or not b123_is_threshold(config.get(f'{direction}_threshold')):
            missing.append(f'executed {direction}_threshold')
        own = config.get(f'{direction}_threshold')      # wins over the recorded one
        if own is not None and not b123_is_threshold(own):
            missing.append(f'top-level {direction}_threshold')
    if missing:
        newest = (config.get('published_trials') or [{}])[0]
        why = newest.get('settings_unavailable_reason') or (
            f"the file describes {config['window_fields_describe']!r} and has "
            f"status {config.get('status')!r}")
        raise IncompletePublishedSettingsError(
            f"{config_file} cannot be used with --config-file: it has no usable "
            f"{', '.join(missing)}. Reason: {why}. Nothing was started. Add the missing settings to "
            f"a copy of the file if you know them, or run a new window search.")
    return recorded


def run_with_config(
    config_file: str,
    lottery_file: str,
    max_seeds: int,
    iterations: int,
    output_survivors: str = 'bidirectional_survivors.json',
    output_train: str = 'train_history.json',
    output_holdout: str = 'holdout_history.json',
    use_persistent_workers: bool = False,   # [S170-PARITY] use_persistent_workers
    pwc_transport: str = 'tcp',             # [S170-PARITY] use_persistent_workers
    seed_cap_amd: int = 2_000_000,          # [S170-PARITY-2] execution sizing
    seed_cap_nvidia: int = 5_000_000,       # [S170-PARITY-2] execution sizing
    worker_pool_size: int = 8,              # [S170-PARITY-2] execution sizing
    min_workers: int = 1,                   # [S170-PARITY-2] execution sizing
    pwc_coordinator_address: str = None,    # [PWC-STAGE3] dial address; PWC only
) -> Dict[str, Any]:
    """
    Run sieves with an existing optimal configuration.

    This mode is for when you already have optimal_window_config.json
    and just want to generate survivors with those parameters.
    """

    # [S145 R1 BLOCKER C] WHOLE-PLAN PRE-DISPATCH SEED-DOMAIN WALL.
    #
    # This is the THIRD execution path. `run_with_config` invokes
    # `run_bidirectional_test` directly in a loop, so it never passes through
    # WATCHER or `run_bayesian_optimization` and the pre-R1 wall did not cover
    # it — the report's claim of "both entry points" was too broad.
    #
    # VALIDATING ONLY THE FIRST CHUNK IS INSUFFICIENT. The loop sweeps
    # `[iteration * max_seeds, +max_seeds)`, so at `max_seeds = 2^30` with
    # `iterations = 5` the first four intervals are legal and THE FIFTH escapes
    # [0, 2^32). §7 exists to refuse that before the first GPU iteration rather
    # than after ~4 billion seeds of work.
    #
    # THE FIRST STATEMENT OF THE FUNCTION BODY, gated: no call may execute ahead
    # of it, and no `run_bidirectional_test` may execute before the ENTIRE plan
    # validates. Values are passed in their authoritative form — no `int(...)`
    # coercion (R1 C.2).
    from utils.seed_coverage_ledger import (
        assert_seed_domain_preflight as _s145_domain_wall,
        SeedDomainPreflightError as _S145DomainError,
    )
    try:
        # (1) Type-gate `max_seeds` THROUGH THE WALL before any arithmetic uses
        #     it. seed_start=0 is always legal, so this call can only fail on
        #     `max_seeds` itself — which is what stops a str/float/bool reaching
        #     the multiplication below and producing a nonsense plan.
        _s145_domain_wall(0, max_seeds, context="run_with_config plan sizing")
        _s145_iterations = _s145_plan_iterations(iterations)
        # (2) EVERY interval the loop will generate, not just the first.
        for _s145_i in range(_s145_iterations):
            _s145_domain_wall(
                _s145_i * max_seeds, max_seeds,
                context=(f"run_with_config plan iteration "
                         f"{_s145_i + 1}/{_s145_iterations}"),
            )
    except _S145DomainError as _s145_err:
        print(f"\n❌ {_s145_err}")
        print(f"   The REQUESTED PLAN was refused as a whole before any "
              f"iteration ran: max_seeds={max_seeds!r} x iterations="
              f"{iterations!r}. No fleet work assignment, no sieve execution, "
              f"no staging, no coverage mutation.")
        raise

    # [MINER SEED-START R5] The WHOLE plan, before the coordinator exists: iteration i
    # sweeps [i * max_seeds, (i+1) * max_seeds), so on PWC every iteration after the
    # first has a non-zero start that PWC cannot honour (it partitions from 0). The
    # plan is refused as a whole rather than after iteration 1 has already run.
    for _rs_i in range(_s145_iterations):
        assert_step1_route_seed_start_supported(
            _rs_i * max_seeds, use_persistent_workers=use_persistent_workers,
            context=f"run_with_config plan iteration {_rs_i + 1}/{_s145_iterations}")

    # [B106 2026-12-07] FAIL CLOSED BEFORE ANY WRITE OR FLEET WORK.
    # This route later shells out to convert_survivors_to_binary.py, whose
    # default output name is `<output_survivors stem>_binary.npz` in the
    # process cwd. Since D3.5 the two root names
    # `bidirectional_survivors_all.npz` / `bidirectional_survivors_binary.npz`
    # are compatibility symlinks OWNED BY THE FINALIZER
    # (utils.run_finalizer._bootstrap_root_aliases): writing through the link
    # corrupts the certified generation inside .s172_accumulator/current/, and
    # writing a regular file in a clean root makes the next finalize_run raise
    # PublicationError. The refusal is resolved BEFORE the coordinator exists,
    # so no sieve runs and nothing is written. (WATCHER and the step manifests
    # never pass --config-file, so this changes no production path.)
    from convert_survivors_to_binary import (
        FinalizerAliasRefusal as _FinalizerAliasRefusal,
        assert_not_finalizer_alias as _assert_not_finalizer_alias,
    )
    _converter_output_npz = Path(output_survivors).parent / (
        f"{Path(output_survivors).stem}_binary.npz")
    try:
        _assert_not_finalizer_alias(_converter_output_npz)
    except _FinalizerAliasRefusal as _alias_refusal:
        print(f"\n❌ {_alias_refusal}")
        print("   The --config-file route refuses to convert survivors at a "
              "finalizer-owned path; nothing was written and no sieve ran.")
        raise

    if not COORDINATOR_AVAILABLE:
        print("❌ Error: coordinator.py not available")
        sys.exit(1)

    # Lazy import to avoid circular dependency
    try:
        from window_optimizer_integration_final import (
            add_window_optimizer_to_coordinator, run_bidirectional_test,
            resolve_directional_threshold, ThresholdResolutionError,   # [S178 P0-3]
        )
        integration_available = True
    except ImportError as e:
        integration_available = False
        print(f"⚠️  Warning: window_optimizer_integration_final.py import failed: {e}")

    if not integration_available:
        print("❌ Error: window_optimizer_integration_final.py not available")
        sys.exit(1)

    print("\n" + "="*80)
    print("RUNNING SIEVES WITH OPTIMAL CONFIGURATION")
    print("="*80)

    # Load config
    with open(config_file, 'r') as f:
        config = json.load(f)
    # [B123] before any coordinator exists: a config with settings missing is refused, and the
    # thresholds its file recorded as executed are the ones this run uses (None: not recorded)
    _recorded_thresholds = _b123_config_for_reuse(config, config_file)
    # [B123 s313a, Beta R2 Q3] the resolved and validated skip pair; the same pair is dispatched
    _skip_min, _skip_max = _b123_check_window_fields(
        config, config_file, SearchBounds.from_config().session_options)

    # NEW: Check if config has test_both_modes set
    test_both_modes = config.get('test_both_modes', False)

    print(f"Config file: {config_file}")
    print(f"Lottery file: {lottery_file}")
    print(f"Max seeds: {max_seeds:,}")
    print(f"Iterations: {iterations}")
    if test_both_modes:
        print(f"Mode: BOTH CONSTANT AND VARIABLE SKIP")
    else:
        print(f"Mode: CONSTANT SKIP ONLY")
    print(f"\nConfiguration:")
    print(f"  Window size: {config.get('window_size', 1024)}")
    print(f"  Offset: {config.get('offset', 100)}")
    print(f"  Skip range: [{_skip_min}, {_skip_max}]")
    print(f"  Sessions: {config.get('sessions', ['midday', 'evening'])}")
    print(f"  PRNG: {config.get('prng_type', 'java_lcg')}")
    print("="*80 + "\n")

    # Initialize coordinator
    print("🔧 Initializing coordinator...")
    coordinator = MultiGPUCoordinator(config_file="distributed_config.json", resume_policy="restart")

    # Add integration
    add_window_optimizer_to_coordinator()

    # [S170-PARITY] propagate persistent worker / transport — match Bayesian path
    # (lines 614-616). Without these, --config-file mode silently downgrades to
    # legacy SSH distribution regardless of CLI flags.
    coordinator.use_persistent_workers = use_persistent_workers
    coordinator.pwc_transport          = pwc_transport
    if use_persistent_workers:
        coordinator.pwc_coordinator_address = pwc_coordinator_address   # [PWC-STAGE3]

    # [S170-PARITY-2] propagate execution sizing — match Bayesian/PWC path
    # Without these, --config-file mode silently falls back to default chunk caps
    # such as seed_cap_amd=2_000_000 despite CLI --seed-cap-amd 100000.
    coordinator.seed_cap_amd           = seed_cap_amd
    coordinator.seed_cap_nvidia        = seed_cap_nvidia
    coordinator.worker_pool_size       = worker_pool_size
    coordinator.min_workers            = min_workers

    # === [S178 P0-3] D-4: ONE threshold authority for this run ===
    #
    # Was: the WindowConfig below received NO thresholds (so it silently carried
    # the dataclass defaults 0.40/0.45) while the sibling kwargs on
    # run_bidirectional_test said `config.get('forward_threshold', 0.72)` /
    # `... 0.81`. Two authorities for one quantity in a single call, and 0.81
    # exceeded the live governance ceiling of 0.75.
    #
    # Now resolved ONCE, in the parent, through the single authority, and the
    # same value is placed on the WindowConfig and passed to the backend.
    # Precedence explicit > config > default; `is None` is the sole fallback
    # trigger, so a config carrying 0.0 keeps 0.0. The `default` is the governed
    # configuration value from distributed_config.json — not a magic constant —
    # and if the config file supplies neither and search_bounds is unreadable,
    # resolve_directional_threshold raises and the run fails closed rather than
    # sieving at an invented threshold.
    _bounds = SearchBounds.from_config()
    _config_view = _MappingAttrView(config)
    # [B123] recorded executed thresholds take the place of the governed default, never of a
    # threshold written in the config itself
    _forward_threshold = resolve_directional_threshold(
        _config_view, 'forward',
        default=_recorded_thresholds.get('forward', _bounds.default_forward_threshold))
    _reverse_threshold = resolve_directional_threshold(
        _config_view, 'reverse',
        default=_recorded_thresholds.get('reverse', _bounds.default_reverse_threshold))
    # [B123] whatever the source, and for a config written by hand too: the values the sieve gets
    from window_optimizer_bayesian import b123_is_threshold
    for _name, _value in (('forward_threshold', _forward_threshold),
                          ('reverse_threshold', _reverse_threshold)):
        if not b123_is_threshold(_value) or isinstance(config.get(_name), bool):
            raise IncompletePublishedSettingsError(
                f"{config_file} cannot be used with --config-file: the sieve would run at "
                f"{_name}={_value!r}, and a threshold is a number from 0 to 1. No sieve was started.")
    print(f"  Thresholds (resolved): forward={_forward_threshold}, "
          f"reverse={_reverse_threshold}")

    # Create WindowConfig object
    window_config = WindowConfig(
        window_size=config.get('window_size', 1024),
        offset=config.get('offset', 100),
        sessions=config.get('sessions', ['midday', 'evening']),
        skip_min=_skip_min,                 # [B123 s313a] the validated pair, as resolved
        skip_max=_skip_max,
        forward_threshold=_forward_threshold,
        reverse_threshold=_reverse_threshold,
    )

    # Run the sieves with accumulator
    print("\n🚀 Running sieves...\n")

    accumulator = {
        'forward': [],
        'reverse': [],
        'bidirectional': []
    }

    for iteration in range(iterations):
        print(f"\n--- Iteration {iteration + 1}/{iterations} ---")

        result = run_bidirectional_test(
            coordinator=coordinator,
            config=window_config,
            dataset_path=lottery_file,
            seed_start=iteration * max_seeds,
            seed_count=max_seeds,
            prng_base=config.get('prng_type', 'java_lcg'),
            test_both_modes=test_both_modes,  # NEW: Pass through from config
            forward_threshold=_forward_threshold,   # [S178 P0-3] same resolution
            reverse_threshold=_reverse_threshold,   # as window_config above
            trial_number=iteration,
            accumulator=accumulator
        )

    # Deduplicate and save survivors
    print("\n" + "="*80)
    print("SAVING SURVIVORS")
    print("="*80)

    def deduplicate(survivor_list):
        """Keep survivor with highest score for each unique seed"""
        seed_map = {}
        for survivor in survivor_list:
            seed = survivor['seed']
            if seed not in seed_map or survivor['score'] > seed_map[seed]['score']:
                seed_map[seed] = survivor
        return list(seed_map.values())

    forward_deduped = deduplicate(accumulator['forward'])
    reverse_deduped = deduplicate(accumulator['reverse'])
    bidirectional_deduped = deduplicate(accumulator['bidirectional'])

    # Save survivors
    with open('forward_survivors.json', 'w') as f:
        json.dump(sorted(forward_deduped, key=lambda x: x['seed']), f, indent=2)

    with open('reverse_survivors.json', 'w') as f:
        json.dump(sorted(reverse_deduped, key=lambda x: x['seed']), f, indent=2)

    with open(output_survivors, 'w') as f:
        json.dump(sorted(bidirectional_deduped, key=lambda x: x['seed']), f, indent=2)

    print(f"✅ Saved {len(forward_deduped):,} forward survivors")
    print(f"✅ Saved {len(reverse_deduped):,} reverse survivors")
    print(f"✅ Saved {len(bidirectional_deduped):,} bidirectional survivors to {output_survivors}")

    # Convert to NPZ binary format (required by Step 2)
    from subprocess import run, CalledProcessError
    try:
        run(
            ["python3", "convert_survivors_to_binary.py", output_survivors],
            check=True
        )
        print(f"✅ Converted to {output_survivors.replace('.json', '_binary.npz')}")
    except CalledProcessError as e:
        print(f"❌ NPZ conversion failed: {e}")
        raise RuntimeError("Step 1 incomplete - NPZ conversion required for Step 2")


    # Split lottery data for train/holdout
    print("\n📊 Splitting lottery data...")
    with open(lottery_file, 'r') as f:
        lottery_data = json.load(f)
        if isinstance(lottery_data, list) and len(lottery_data) > 0:
            if isinstance(lottery_data[0], dict) and 'draw' in lottery_data[0]:
                full_history = [d['draw'] for d in lottery_data]
            else:
                full_history = lottery_data
        else:
            full_history = lottery_data

    split_point = step1_holdout_split_point(len(full_history))   # == int(len * 0.8)
    train_data = full_history[:split_point]
    holdout_data = full_history[split_point:]

    with open(output_train, 'w') as f:
        json.dump(train_data, f, indent=2)

    with open(output_holdout, 'w') as f:
        json.dump(holdout_data, f, indent=2)

    print(f"✅ Saved {len(train_data)} training draws to {output_train}")
    print(f"✅ Saved {len(holdout_data)} holdout draws to {output_holdout}")
    print("="*80 + "\n")

    return {
        'forward_count': len(forward_deduped),
        'reverse_count': len(reverse_deduped),
        'bidirectional_count': len(bidirectional_deduped),
        'iterations': iterations
    }


def _locked_step1_dataset(parser, dataset_path):
    """Verify the named version against the record handed down by WATCHER."""
    from miner import dataset_authority as authority

    def refuse(reason):
        parser.error(f"DATASET_AUTHORITY_P0_5: STEP1_MANIFEST_{reason}")

    record = os.environ.get("TFM_STEP1_PARENT_FROZEN_DATASET")
    if not record:
        refuse("PIN_INVALID missing_lock")
    manifest_digest = os.environ.get("TFM_STEP1_PARENT_MANIFEST_SHA256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", manifest_digest):
        refuse("PIN_INVALID digest")
    try:
        locked = authority.FrozenDataset(**json.loads(record))
    except (TypeError, ValueError, RecursionError):
        refuse("PIN_INVALID malformed_lock")
    if locked.manifest_sha256 != manifest_digest:
        refuse("MISMATCH manifest_digest")

    path = Path(os.path.abspath(dataset_path))
    if authority.VERSION_FILENAME_RE.fullmatch(path.name) is None:
        refuse("PIN_INVALID dataset_name")
    dataset_folder = Path(__file__).resolve().parent
    try:
        if path.parent.resolve() != dataset_folder or path.resolve().parent != dataset_folder:
            refuse("PIN_INVALID dataset_folder")
    except (OSError, RuntimeError):
        refuse("PIN_INVALID dataset_folder")
    if str(path) != locked.path:
        refuse("PIN_INVALID dataset_path")
    if (locked.filename != path.name or locked.version_id != path.stem
            or locked.dataset_logical_name != "daily3"
            or locked.manifest_path != str(path.parent / authority.POINTER_MANIFEST_NAME)):
        refuse("MISMATCH dataset_labels")
    try:
        with authority._open_named_version(str(path), locked.manifest_path) as dataset:
            raw = dataset.read()
    except FileNotFoundError:
        refuse("VERSION_MISSING")
    except (OSError, authority.DatasetIdentityError):
        refuse("VERSION_DAMAGED")
    try:
        draws = json.loads(raw)
    except (ValueError, RecursionError):
        refuse("VERSION_DAMAGED")
    if hashlib.sha256(raw).hexdigest() != locked.sha256:
        refuse("MISMATCH dataset_digest")
    if not isinstance(draws, list):
        refuse("VERSION_DAMAGED")
    if (type(locked.size_bytes) is not int or locked.size_bytes != len(raw)
            or type(locked.record_count) is not int or locked.record_count != len(draws)):
        refuse("MISMATCH dataset_size_or_count")
    return locked


def _verify_locked_step1_fleet(locked, *, run_label, execution_set, miner_backed, require_fleet):
    """Run the P0.5 fleet and provenance checks for an already verified version."""
    from miner import dataset_authority as authority

    frozen = authority.freeze_run_dataset(locked, run_label=run_label)
    nodes = authority.load_provisioning_nodes()
    if nodes or not execution_set.remote_execution:
        records = authority.fleet_preflight(frozen, execution_set.dataset_verification_targets())
        status = authority.FLEET_STATUS_PASS
    else:
        records = []
        manifest_path = authority.default_provisioning_manifest_path()
        status = authority.resolve_absent_fleet_status(
            nodes,
            manifest_path=manifest_path,
            miner_backed=miner_backed,
            remote_execution=execution_set.remote_execution,
            require_fleet=require_fleet,
            context=run_label,
        )
        authority.logger.warning(
            "[P0.5] provisioning manifest %s at %s — per-node dataset "
            "verification did NOT run for %s. Recorded as %s.",
            "missing" if nodes is None else "declares no nodes",
            manifest_path, frozen.dataset_logical_name, status,
        )
    authority.write_run_provenance(run_label, frozen, records, fleet_status=status)
    return frozen


def main():
    parser = argparse.ArgumentParser(
        description='Window Optimizer - WITH VARIABLE SKIP SUPPORT (V2.0)'
    )

    # Mode selection
    # [S178 P0-2] The three non-bayesian names are RETAINED as choices so that
    # requesting one produces the specific WINDOW_OPTIMIZER_STRATEGY_UNSUPPORTED
    # diagnostic (naming the signature mismatch) rather than argparse's generic
    # "invalid choice". They are gated, not deleted — see require_supported_strategy.
    parser.add_argument('--strategy', type=str, choices=['bayesian', 'random', 'grid', 'evolutionary'],
                       help='Optimization strategy. Only "bayesian" is functional; '
                            'random/grid/evolutionary FAIL CLOSED (their search() does not '
                            'accept the kwargs optimize() forwards — they would raise '
                            'TypeError on the first trial).')
    parser.add_argument('--config-file', type=str,
                       help='Run with existing optimal config (skips optimization)')

    # Common parameters
    parser.add_argument('--lottery-file', type=str, required=True,
                       help='Path to lottery data JSON file')
    parser.add_argument('--require-parent-manifest', action='store_true',
                        help='Internal, set by WATCHER.')

    # Bayesian mode parameters
    parser.add_argument('--trials', type=int, default=50,
                       help='Number of NEW Optuna trial attempts this run adds, fresh or '
                            'resumed (a pruned attempt uses one without completing)')
    parser.add_argument('--output', type=str, default='optimal_window_config.json',
                       help='Output path for optimal config (Bayesian mode)')

    # Config mode parameters
    parser.add_argument('--max-seeds', type=int, default=10_000_000,
                       help='Max seeds per iteration (config mode)')
    parser.add_argument('--iterations', type=int, default=1,
                       help='Number of sieve iterations (config mode)')
    parser.add_argument('--output-survivors', type=str, default='bidirectional_survivors.json',
                       help='Output file for bidirectional survivors')
    parser.add_argument('--output-train', type=str, default='train_history.json',
                       help='Output file for training data')
    parser.add_argument('--output-holdout', type=str, default='holdout_history.json',
                       help='Output file for holdout data')

    # PRNG type
    parser.add_argument('--prng-type', type=str, default='java_lcg',
                       help='PRNG type to use (any from prng_registry)')

    # [S178 P0-1] Threshold override flags — DECLARED BUT UNWIRED. See the
    # fail-closed gate after parse_args(); passing either aborts the run.
    parser.add_argument('--forward-threshold', type=float, default=None,
                       help='UNWIRED — passing this ABORTS the run '
                            '(WINDOW_OPTIMIZER_THRESHOLD_OVERRIDE_UNWIRED). It reaches '
                            'no sieve and never has. Set thresholds via '
                            'distributed_config.json search_bounds, or let Optuna sample.')
    parser.add_argument('--reverse-threshold', type=float, default=None,
                       help='UNWIRED — passing this ABORTS the run '
                            '(WINDOW_OPTIMIZER_THRESHOLD_OVERRIDE_UNWIRED). See '
                            '--forward-threshold.')

    # NEW: Variable skip testing flag
    parser.add_argument('--resume-study', action='store_true',
                       help='Resume an Optuna study DB instead of starting fresh. '
                            'Skips warm-start enqueue if the study already has trials. '
                            'Default: False (fresh study every run).')
    parser.add_argument('--study-name', type=str, default='',
                       help='Optuna study DB name to resume (e.g. window_opt_1772507547). '
                            'Empty string, serial runs (--n-parallel 1) = auto-select the most '
                            'recent eligible study holding a COMPLETE trial whose recorded '
                            'dataset / PRNG / seed-range identity matches this run and that no '
                            'named resume under another identity has marked mixed; the run '
                            'refuses (naming each study) if studies were checked and none '
                            'matches, and starts fresh if there was none to check. '
                            '--n-parallel > 1 auto-selects by sampler record only (no identity '
                            'check). A named study is resumed as given. '
                            'Only used when --resume-study is set.')
    parser.add_argument('--resume-checkpoint', type=str, default='',
                       help='[S172 D6.2] Resume from a canonical 24-field '
                            'accumulator checkpoint by run ID or configured label '
                            '(PRNG_CHECKPOINT_RUN_ID). Use one component matching '
                            '[A-Za-z0-9._-]+ beneath .s172_checkpoint/. A label '
                            'selects its single unfinished checkpoint, refuses multiple '
                            'matches, or starts a fresh run when none match. '
                            'Empty = no checkpoint resume. Recovery requires --resume-study: '
                            'a checkpoint-only resume '
                            'with a fresh study would restart trial numbering '
                            'and manufacture a replay-key collision, so it is '
                            'rejected before optimization.')
    # [STEP1-SEARCH stage 1] hop 2 of 3. Set by WATCHER from the one open search; the
    # manifest declares it (hop 1) and optimize_window receives it (hop 3).
    parser.add_argument('--step1-search-id', type=str, default='',
                       help='[STEP1-SEARCH] The Step 1 search this chunk belongs to. Set '
                            'by WATCHER from the open search; empty = a run outside any '
                            'search (history only, no search link).')
    parser.add_argument('--test-both-modes', action='store_true',
                       help='Test BOTH constant and variable skip patterns (NEW!)')
    # S115 R3: pruning + parallelism flags
    parser.add_argument('--enable-pruning', action='store_true', default=False,
                       help='Enable forward_count==0 pruning (~1.7x speedup alone).')
    parser.add_argument('--n-parallel', type=int, default=1,
                       help='Parallel partitions: 1=serial (default), 2=dual-partition split.')
    parser.add_argument('--trse-context', type=str, default='trse_context.json',
                       help='[S121] TRSE regime context file (Step 0 output). '
                            'If present and regime stable, narrows Step 1 search bounds. '
                            'Default: trse_context.json. Pass empty string to disable.')
    parser.add_argument('--use-persistent-workers', action='store_true', default=False,
                       help='[S134] Use persistent worker engine instead of subprocess sieve. '
                            'Workers stay alive across all 4 sieve passes per trial.')
    parser.add_argument('--use-zmq-sqlite', action='store_true', default=False,
                        help='Use ZMQ+SQLite coordinator (S158D — no persistent SSH pipes)')
    parser.add_argument('--pwc-transport', default='tcp',
                       help='[S162] PWC transport: ssh | tcp. tcp=10x faster, '
                            '26-GPU validated at 2.24M sps. (default: tcp)')
    parser.add_argument('--pwc-coordinator-address', type=str, default=None,
                       help='[PWC-STAGE3] Address the PWC TCP rig workers dial back to '
                            '(this coordinator, e.g. the dev box). No default: a PWC run '
                            'with rigs refuses without it, as the miner launcher requires '
                            'its coordinator host.')
    parser.add_argument('--min-workers', type=int, default=24,
                       help='[S162] Minimum workers reaching ready state before dispatch. '
                            'Default 24 = full 3-rig AMD cluster.')
    parser.add_argument('--worker-pool-size', type=int, default=8,
                       help='[S134] Number of persistent workers to spawn per rig (default: 8).')
    parser.add_argument('--seed-cap-nvidia', type=int, default=5_000_000,
                       help='[S137] Max seeds per job chunk for NVIDIA GPUs (default: 5000000).')
    parser.add_argument('--seed-cap-amd', type=int, default=2_000_000,
                       help='[S137] Max seeds per job chunk for AMD GPUs (default: 2000000).')
    parser.add_argument('--seed-start', type=int, default=0,
                       help='[S140] Starting seed for search range. Set automatically by '
                            'WATCHER coverage tracker to advance into unexplored seed space. '
                            'Default 0.')
    parser.add_argument('--warm-start-window', type=int, default=None,
                       help='[S166] Warm-start: enqueue this window_size as trial 0.')
    parser.add_argument('--warm-start-offset', type=int, default=None,
                       help='[S166] Warm-start: enqueue this offset as trial 0.')
    parser.add_argument('--warm-start-skip-min', type=int, default=None,
                       help='[S166] Warm-start: skip_min for trial 0.')
    parser.add_argument('--warm-start-skip-max', type=int, default=None,
                       help='[S166] Warm-start: skip_max for trial 0.')
    parser.add_argument('--warm-start-fwd-thresh', type=float, default=None,
                       help='[S166] Warm-start: forward_threshold for trial 0.')
    parser.add_argument('--warm-start-rev-thresh', type=float, default=None,
                       help='[S166] Warm-start: reverse_threshold for trial 0.')
    parser.add_argument('--warm-start-session-idx', type=int, default=None,
                       help='[S166] Warm-start: session_idx for trial 0 (0=midday+evening, 1=midday, 2=evening).')

    # ── [RESOLVED EXECUTION SET] the run's fleet, declared not discovered ──
    parser.add_argument('--rig-profile', default=None,
                       choices=['baremetal', 'proxmox'],
                       help='Which boot target the rigs are on for THIS run. Every '
                            'machine is a boot-selector: bare Ubuntu on its original '
                            'address, or Proxmox with the workload in CT100 at a '
                            'different one (CLAUDE.md §3). Both topologies are '
                            'retained; this picks which endpoints enter the resolved '
                            'execution set. Default: default_profile in '
                            'rig_profiles_config.json.')
    parser.add_argument('--execution-set-nodes', default=None,
                       help='Comma-separated logical node ids (e.g. "localhost" or '
                            '"rrig6600,rrig6600b") to run against. Naming a subset is '
                            'how a PARTIAL fleet is declared — explicitly, and frozen '
                            'before the run. A partial set is never inferred from which '
                            'workers happen to answer, and a named node that does not '
                            'exist is an error, never a silent drop. Default: the full '
                            'declared fleet.')

    # [S172 Phase 1] RANGE-MINER backend (mutually exclusive with --use-persistent-workers
    # and --use-zmq-sqlite). Phase 1 is scaffolding-only; enabling this flag will import
    # miner.range_miner_coordinator.run_trial_miner which raises NotImplementedError until
    # Phases 2-5 land. See docs/PROPOSAL_S172_RANGE_MINER_v1_4_4.md.
    parser.add_argument('--use-range-miner', action='store_true', default=False,
                        help='[S172] Use RANGE-MINER stripe backend (opt-in, mutex vs PWC/ZMQ)')
    parser.add_argument('--deliver-skip-range', action='store_true', default=False,
                        help='[SKIP-DELIVERY SWITCH] RANGE-MINER phases 1-2 sieve the '
                             "trial's own [skip_min, skip_max] instead of the baseline "
                             '[0, 16]. Off by default; needs --use-range-miner and a '
                             'Step 1 search opened with deliver_skip_range: true')
    parser.add_argument('--derived-anchor-domain', action='store_true', default=False,
                        help='[WINDOW-ANCHOR BRIEF II] Optuna samples the window anchor over '
                             'the domain derived from the data after the session filter, '
                             '[min, N_filtered - window_size] (search_bounds.window_anchor, '
                             'default min 0, no cap), instead of search_bounds.offset; every '
                             'trial, sampled or pinned, is validated, never clamped. Off by '
                             'default; needs --use-range-miner, --strategy bayesian, '
                             '--n-parallel 1, no --resume-checkpoint, no --config-file')
    parser.add_argument('--anchor-holdout-guard', action='store_true', default=False,
                        help='[WINDOW-ANCHOR BRIEF II] with --derived-anchor-domain only: cap '
                             'the anchor so the whole sieve window ends before the first '
                             'holdout record of the Step 1 train/holdout split for that '
                             'session filter (validated, never clamped). Off by default')
    parser.add_argument('--step1-objective', default='bidirectional_count',
                        choices=['bidirectional_count', 'screen_rank', 'screen_hits'],
                        help='[STEP1 CHEAP SCREEN] what Optuna maximises. Default '
                             'bidirectional_count (survivor count, today). screen_hits / '
                             'screen_rank score each trial by its own unlearned Step 6 pools on '
                             'a selection block after its window (exact null of the pinned '
                             'grader; development evidence). Needs --derived-anchor-domain, '
                             '--anchor-holdout-guard and --screen-config')
    parser.add_argument('--rule-a-cap', default='on', choices=['on', 'off'],
                        help='[ITEM 6 LANE C, Step 0 switch b] on (default, today): TRSE Rule A '
                             'may narrow the window_size ceiling to 32. off: Rule A is not '
                             'applied in either Step 1 path (single-process and n_parallel '
                             'partitions); the run records that it was off. A Step 1 search '
                             'opened with one setting refuses the other. Using off on a counted '
                             'run is the owner\'s call (changes the S122 Rule A policy)')
    parser.add_argument('--screen-config', default=None,
                        help='[STEP1 CHEAP SCREEN] JSON of screen settings (schema '
                             'tfm.step1_screen.v1; grader_path and grader_sha256 required; other '
                             'keys default as utils/step1_screen.py SCREEN_DEFAULTS)')
    # [STEP1 SAMPLER] named --optuna-sampler, not --step1-sampler: a --step1-s... name would
    # make the accepted abbreviation --step1-s (of --step1-search-id) ambiguous (fix s90df #11;
    # gate G-ABBREV). dest keeps the internal name step1_sampler.
    parser.add_argument('--optuna-sampler', dest='step1_sampler', default='optuna_bayesian',
                        choices=['optuna_bayesian', 'optuna_random_control'],
                        help='[STEP1 SAMPLER] the Optuna sampler of the --strategy bayesian '
                             'study route. Default optuna_bayesian (TPE, today). '
                             'optuna_random_control: uniform RandomSampler over the same '
                             'declared bounds; screen runs only (a screen --step1-objective), '
                             'needs --optuna-sampler-seed; refused with --resume-study and '
                             '--step1-search-id. Utils: utils/step1_sampler.py')
    parser.add_argument('--optuna-sampler-seed', dest='step1_sampler_seed', type=int,
                        default=None,
                        help='[STEP1 SAMPLER] the RandomSampler seed (0..2**32-1), recorded as '
                             'sampler_seed; read only with --optuna-sampler '
                             'optuna_random_control')
    parser.add_argument('--miner-stripe-size', type=int, default=67_108_864,
                        help='[S172 §6.2] Seeds per stripe per GPU (default 64M)')
    parser.add_argument('--miner-substripes', type=int, default=8,
                        help='[S172 §6.2] Sub-stripe count per stripe (default 8; sized to fit watchdog)')
    # [S172 Phase 1] Infrastructure-neutral output path — configurable to support LXC ramdisk
    # bind-mounts (/dev/shm/prng/miner/), VM disk paths, and bare-metal all identically.
    # None means "auto-detect: /dev/shm/prng/miner/ if writable else ~/miner_output/".
    parser.add_argument('--miner-output-dir', type=str, default=None,
                        help='[S172] Miner NPZ output directory (default: /dev/shm/prng/miner/ '
                             'if writable, else ~/miner_output/)')
    # [S172 Staging Part B §1.1] CANONICAL coordinator staging directory.
    #
    # ⚠ OPTIONAL BY DESIGN — `--use-range-miner` alone stays sufficient. The path is
    # DECLARED IN THE MANIFEST (agent_manifests/window_optimizer.json default_params),
    # not supplied per run; WATCHER emits this flag from the manifest via args_map.
    # This is hop 2 of the three-hop route (§2.15): adding only the signature would
    # give a parameter that exists, accepts a value, and never receives one from
    # production.
    #
    # Coordinator staging is NOT worker output: different ownership, lifetime and
    # capacity. There is NO implicit /dev/shm auto-detect here (Part B §1.1 rule 5,
    # PROHIBITED) — an unset value fails closed BEFORE dispatch.
    parser.add_argument('--staging-dir', type=str, default=None,
                        help='[S172 Part B] Coordinator staging directory (canonical, '
                             'absolute, disk-backed). No auto-detect: unset fails closed '
                             'before dispatch. Normally supplied by the manifest.')
    # [S172-BP §3, Beta C] The four staging-capacity controls. All OPTIONAL and all
    # DECLARED IN THE MANIFEST (default_params + args_map), because WATCHER's
    # step-scoped filter drops any key the manifest does not declare
    # (agents/watcher_agent.py:1290-1314) — adding only the signature would give
    # parameters that exist, accept values and never receive one from production.
    # Values stay at today's defaults: Beta explicitly did NOT rule new numbers.
    parser.add_argument('--staging-workers', type=int, default=4,
                        help='[S172-BP] Bounded staging-executor size (default 4).')
    parser.add_argument('--staging-queue-depth', type=int, default=2,
                        help='[S172-BP] Extra staging admission slots beyond the '
                             'executor size; the admission bound is '
                             '(staging_workers + staging_queue_depth) (default 2).')
    parser.add_argument('--staging-deferred-max', type=int, default=None,
                        help='[S172-BP] OPERATOR OVERRIDE of the DERIVED deferred-queue '
                             'bound (conservative burst + resume margin). Unset = '
                             'derived, which is the production shape. A value below '
                             'the derived bound logs a WARNING naming both.')
    parser.add_argument('--staging-capacity-timeout', type=float, default=600.0,
                        help='[S172-BP] Bounded wait, in seconds, measured from the '
                             'OLDEST paused connection OR a staging-executor '
                             'reservation wait, after which the trial is '
                             'terminated with a coordinator_staging_capacity_timeout '
                             'reason (never the worker retry matrix). Default 600.')
    # [S172 STAGING-CAPACITY AMENDMENT §1.3, Beta §4] BOTH high-waters routed the
    # same way as the four controls above. Declared in the manifest's
    # default_params too, because WATCHER's step-scoped filter drops any key the
    # manifest does not declare (agents/watcher_agent.py:1290-1314).
    parser.add_argument('--staging-high-water-files', type=int, default=None,
                        help='[S172-CAP] OPERATOR CEILING on retained staged files. '
                             'UNSET = DERIVE the whole-trial retention requirement '
                             '(sum over planned phases and stripes of the max '
                             'expected sub-stripes over eligible workers) — the '
                             'production shape. A value BELOW the derived '
                             'requirement FAILS THE TRIAL CLOSED before the first '
                             'stripe is dispatched, because nothing is released '
                             'until a successful commit.')
    parser.add_argument('--staging-high-water-bytes', type=int,
                        default=16 * 1024 ** 3,
                        help='[S172-CAP] Retained-BYTES ceiling for staged shards. '
                             'RUNTIME-ENFORCED ONLY: no authoritative maximum '
                             'shard-size contract exists in the tree, so no '
                             'pre-dispatch byte requirement is derived (Beta §4.1 — '
                             'a guessed byte bound is worse than an explicitly '
                             'runtime-only one). Default 16 GiB.')

    args = parser.parse_args()
    require_parent_manifest = getattr(args, "require_parent_manifest", False)
    if require_parent_manifest and any(
            "--require-parent-manifest".startswith(option)
            for option in sys.argv[1:]
            if option.startswith("--") and option not in ("--", "--require-parent-manifest")):
        parser.error("--require-parent-manifest must be spelled in full")
    locked_dataset = (_locked_step1_dataset(parser, args.lottery_file)
                      if require_parent_manifest else None)

    # ========================================================================
    # [S178 P0-1] DEAD DIMENSION D-4 — the threshold override flags fail closed
    # ========================================================================
    # `--forward-threshold` / `--reverse-threshold` were declared above and
    # `args.forward_threshold` / `args.reverse_threshold` were NEVER referenced
    # after parse_args(). An operator passing one received a SILENT NO-OP on a
    # run that reported success — the fifth dead dimension and the first
    # operator-facing one (audit db9782a §4, D-4). The chapter advertised them
    # as "Override Optuna optimization"; that override does not exist.
    #
    # They are KEPT IN ARGPARSE rather than deleted, deliberately. Deletion
    # would make them "unrecognized arguments" — also a nonzero failure, but a
    # diagnostic that says "you misspelled a flag" when the truth is "this
    # capability is unwired". Keeping the declaration preserves the record of
    # operator intent (tfm-project-facts §0.4: absence of an implementation is
    # not evidence of absent intent) and lets the failure name the real cause.
    #
    # CONDITION UNDER WHICH THEY MAY RETURN — all four, or not at all:
    #   1. they feed the SINGLE resolve_directional_threshold() authority
    #      established at 8a55a68 (window_optimizer_integration_final.py:210-236)
    #      as its `explicit` argument. They must NOT create parallel threshold
    #      state alongside WindowConfig / SearchBounds / the config file;
    #   2. 0.0 is preserved — `is None` is the sole fallback trigger, never
    #      truthiness (`getattr(...) or default` silently destroys 0.0);
    #   3. requested / payload / effective are recorded separately, per the D6
    #      read-back pattern (miner/range_miner_coordinator.py:1644-1652);
    #   4. this gate is deleted in the SAME change that wires them, never before.
    #
    # This runs before the backend mutex and long before MultiGPUCoordinator is
    # constructed, so nothing is allocated and no sieve is launched.
    _unwired_flags = [
        flag for flag, value in (
            ('--forward-threshold', args.forward_threshold),
            ('--reverse-threshold', args.reverse_threshold),
        ) if value is not None
    ]
    if _unwired_flags:
        parser.error(
            "WINDOW_OPTIMIZER_THRESHOLD_OVERRIDE_UNWIRED: "
            f"{', '.join(_unwired_flags)} reaches no sieve — it never has (dead "
            "dimension D-4). Honouring it would be a silent no-op on a run that "
            "reports success, so the run is refused instead. Set thresholds via "
            "distributed_config.json -> search_bounds, or let Optuna sample them. "
            "See docs/CHAPTER_1_WINDOW_OPTIMIZER.md §10.1."
        )

    # ========================================================================
    # [S178 P0-2] Unsupported search strategies fail closed
    # ========================================================================
    # `random`, `grid` and `evolutionary` raise TypeError on their first call,
    # AFTER the 26-GPU coordinator has been constructed. Fail here instead,
    # naming the cause (signature mismatch). Derived from live signatures, so
    # repairing a strategy clears this gate with no edit here.
    if args.strategy:
        try:
            require_supported_strategy(args.strategy)
        except StrategyContractError as _err:
            parser.error(str(_err))

    # [S172 Phase 1] Mutex validation: exactly one backend may be selected.
    _backends = [
        ('use_persistent_workers', args.use_persistent_workers),
        ('use_zmq_sqlite',         args.use_zmq_sqlite),
        ('use_range_miner',        args.use_range_miner),
    ]
    _enabled = [name for name, val in _backends if val]
    if len(_enabled) > 1:
        parser.error(
            f"only one of --use-persistent-workers, --use-zmq-sqlite, "
            f"--use-range-miner may be set (got: {', '.join('--' + n.replace('_','-') for n in _enabled)})"
        )

    if getattr(args, 'deliver_skip_range', False) and not args.use_range_miner:
        parser.error("--deliver-skip-range applies to the RANGE-MINER route only "
                     "(--use-range-miner); PWC already sends the trial's skip range")
    if getattr(args, 'deliver_skip_range', False):
        # [SKIP-DELIVERY SWITCH] the one validator (miner.range_miner_coordinator); a
        # pinned pair is checked HERE, before any search, study or dispatch
        from miner.range_miner_coordinator import (
            validate_skip_delivery as _vsd, MinerMetadataError as _MME)
        _pins = (getattr(args, 'warm_start_skip_min', None),
                 getattr(args, 'warm_start_skip_max', None))
        try:
            _vsd(True, *_pins, where="--deliver-skip-range") if _pins != (None, None) \
                else _vsd(True, where="--deliver-skip-range")
        except _MME as _e:
            parser.error(str(_e))
        if getattr(args, 'config_file', None):
            parser.error("--deliver-skip-range is not carried by the --config-file route; "
                         "refused rather than dropped (use the Bayesian search route with "
                         "a Step 1 search opened with deliver_skip_range: true)")

    if getattr(args, 'rule_a_cap', 'on') == 'off' and getattr(args, 'config_file', None):
        # [ITEM 6 LANE C] the --config-file route runs no Rule A; refused rather than ignored
        parser.error("--rule-a-cap off is not carried by the --config-file route (it runs no "
                     "TRSE Rule A); refused rather than ignored")
    if getattr(args, 'anchor_holdout_guard', False) and not getattr(args, 'derived_anchor_domain', False):
        parser.error("--anchor-holdout-guard caps the derived domain only; it needs "
                     "--derived-anchor-domain (refused rather than ignored)")
    if getattr(args, 'derived_anchor_domain', False):
        # [WINDOW-ANCHOR BRIEF II] the same edges optimize_window enforces, here so a refused
        # run stops before fleet or dataset verification; --config-file never reaches it
        _wad_why = []
        if getattr(args, 'config_file', None):
            _wad_why.append("--config-file (that route takes its window from the file)")
        if not args.use_range_miner:
            _wad_why.append("a route other than --use-range-miner")
        if getattr(args, 'strategy', 'bayesian') != 'bayesian':
            _wad_why.append(f"--strategy {args.strategy}")
        if int(getattr(args, 'n_parallel', 1)) != 1:
            _wad_why.append(f"--n-parallel {args.n_parallel}")
        if getattr(args, 'resume_checkpoint', ''):
            _wad_why.append("--resume-checkpoint")
        if _wad_why:
            parser.error("--derived-anchor-domain is refused with: " + "; ".join(_wad_why))
    if getattr(args, 'step1_objective', 'bidirectional_count') != 'bidirectional_count':
        # [STEP1 CHEAP SCREEN] refused before fleet or dataset verification
        if not (getattr(args, 'derived_anchor_domain', False)
                and getattr(args, 'anchor_holdout_guard', False)):
            parser.error(f"--step1-objective {args.step1_objective} needs "
                         f"--derived-anchor-domain and --anchor-holdout-guard")
        if not getattr(args, 'screen_config', None):
            parser.error(f"--step1-objective {args.step1_objective} needs --screen-config")
    elif getattr(args, 'screen_config', None):
        parser.error("--screen-config is read only with a screen --step1-objective "
                     "(refused rather than ignored)")
    if (getattr(args, 'step1_sampler', 'optuna_bayesian') != 'optuna_bayesian'
            or getattr(args, 'step1_sampler_seed', None) is not None):
        # [STEP1 SAMPLER] refused before fleet or dataset verification; the Brief II and
        # screen edges above have already run for the same argv
        from utils.step1_sampler import (validate_step1_sampler as _v1s,
                                         step1_sampler_refusals as _v1s_why,
                                         Step1SamplerError as _S1SamErr)
        try:
            _v1s(args.step1_sampler, args.step1_sampler_seed, where="--optuna-sampler")
        except _S1SamErr as _e:
            parser.error(str(_e))
        _s1s_why = _v1s_why(args.step1_sampler,
                            step1_objective=getattr(args, 'step1_objective', 'bidirectional_count'),
                            strategy_name=args.strategy,
                            resume_study=getattr(args, 'resume_study', False),
                            step1_search_id=getattr(args, 'step1_search_id', ''),
                            config_file=getattr(args, 'config_file', None))
        if _s1s_why:
            parser.error(f"--optuna-sampler {args.step1_sampler} is refused with: "
                         + "; ".join(_s1s_why))
    if not getattr(args, 'config_file', None):
        # [B123 s359a, owner 2026-12-12 16:24 item 3] the sampler's skip bounds from
        # distributed_config.json, 0..2^31-2 (s363a) (SearchBounds.check_skip_bounds, the one check),
        # refused here, before fleet or dataset verification and before MultiGPUCoordinator.
        # (The --config-file route loads the same bounds, also checked, in run_with_config
        # before its coordinator.) The child's optimize_window preflight checks them again.
        try:
            SearchBounds.from_config()
        except SkipBoundsOutOfRangeError as _e:
            parser.error(str(_e))

    # ========================================================================
    # [RESOLVED EXECUTION SET] RUN-START FLEET AUTHORITY — resolve once, freeze
    # ========================================================================
    # PLACEMENT IS THE CONTRACT (Beta): after backend selection — the mutex
    # immediately above is where the backend becomes a fact — and after rig
    # profile selection, but BEFORE dataset verification (the P0.5 gate is the
    # next block), BEFORE GPU verification, BEFORE MultiGPUCoordinator is
    # constructed (:756 / :1079, both reached from the strategy branches far
    # below) and before any dispatch. Every one of those is a consumer, so all
    # of them must run against a set that already exists and can no longer
    # change.
    #
    # Six mechanisms used to answer "what is the fleet?" differently, on two
    # disjoint address sets, and three of them structurally could not pass in
    # the current boot state. They are all still here, none deleted — they now
    # read this.
    #
    # `remote_execution` is NOT passed to the dataset gate as a flag any more:
    # it is DERIVED from the set (`any node not local`), which is what stops it
    # from ever becoming a bypass. A run whose set includes rigs performs remote
    # execution and cannot declare otherwise; a run whose set is one local node
    # does not, and says so truthfully.
    from execution_set import (
        resolve_execution_set as _resolve_xset,
        freeze_execution_set as _freeze_xset,
        ExecutionSetError as _XSetError,
    )
    if args.use_range_miner:
        _xset_backend = 'miner'
    elif args.use_persistent_workers:
        _xset_backend = 'pwc'
    elif args.use_zmq_sqlite:
        _xset_backend = 'zmq'
    else:
        _xset_backend = 'legacy'
    # [ADMISSION BINDING — Beta, admission-binding brief §1] CORRECTION. This
    # block previously read "Recorded, never re-imposed: ... not so that anything
    # downstream is overridden by it." That is no longer true, and it was the
    # defect: the set recorded one admission count while the miner's
    # `_serve_clients()` derived `expected_workers` independently from
    # `worker_pool_size`, so a local two-GPU set still waited for eight workers
    # the set had already declared could not exist.
    #
    # What is passed here is the REQUEST. The resolver clamps it to the worker
    # identities the set actually contains
    #     effective = min(requested, selected worker identities)
    # records BOTH (`requested_admission_count` and the effective
    # `admission_count`), puts both in `set_id`, and logs the clamp visibly. On
    # the miner path `expected_workers` now comes FROM that effective count
    # (miner/range_miner_coordinator.py `_execution_set_expected_workers`), so
    # `worker_pool_size` is the request and no longer a parallel authority.
    #
    # The PWC's `min_workers` is unchanged in behaviour — it is recorded in the
    # set (and clamped for the record) but the PWC still reads its own value;
    # binding it is not in this brief's scope.
    _xset_admission = (args.worker_pool_size if _xset_backend == 'miner'
                       else args.min_workers if _xset_backend == 'pwc'
                       else None)
    _xset_declared = None
    if args.execution_set_nodes:
        _xset_declared = [p.strip() for p in args.execution_set_nodes.split(',')
                          if p.strip()]
    try:
        _xset = _freeze_xset(_resolve_xset(
            backend=_xset_backend,
            invoked_by='window_optimizer.main',
            rig_profile=args.rig_profile,
            declared_nodes=_xset_declared,
            admission_count=_xset_admission,
        ))
    except _XSetError as _xset_err:
        parser.error(f"EXECUTION_SET: {_xset_err}")
    print(f"📌 [EXEC-SET] {_xset.describe()}")
    if getattr(args, 'step1_objective', 'bidirectional_count') != 'bidirectional_count':
        # [s95f DISCOVERY BOUNDARY ENTRY ADMISSION] Beta X-DISCOVERY-BOUNDARY R1 Q2, R3 Q1: a
        # screen run's --lottery-file is admitted here, against configs/discovery_boundary.json,
        # BEFORE the P0.5 gate below (which resolves the alias and counts rows) and every later
        # reader: alias/pointer by name and a wrong size by os.stat (file not opened), then the
        # sha256 of exactly size_bytes raw bytes. Nothing is decoded.
        from utils.discovery_boundary import (admit_prefix_file as _dba_admit,
                                              DiscoveryBoundaryError as _DBAErr)
        try:
            _dba_rec = _dba_admit(args.lottery_file)
        except _DBAErr as _dba_err:
            parser.error(f"DISCOVERY_BOUNDARY_ADMISSION: {_dba_err}")
        print(f"📌 [DISCOVERY BOUNDARY] admitted at the entry point: "
              f"{json.dumps(_dba_rec, sort_keys=True)}")
    # [s95f end]

    # ========================================================================
    # [S172 Phase 6-P0.5] RUN-START DATASET AUTHORITY GATE
    # ========================================================================
    # Requirements 1-8 of the P0.5 brief converge on this one place, because it
    # is the last point at which nothing has been allocated: it runs after the
    # backend mutex and BEFORE MultiGPUCoordinator is constructed, before any
    # spool, before the first stripe assignment, before a single worker is
    # dispatched. Everything this gate refuses, it refuses for free.
    #
    #   * the pointer manifest daily3_current.json is resolved (req 1) and
    #     validated — a target outside the version grammar, a traversal, an
    #     absolute path or the bare alias itself is refused (req 8);
    #   * the resulting identity — manifest/version, ABSOLUTE path, sha256, size
    #     and record count — is frozen for the whole run (req 2), and every later
    #     consumer reads the freeze rather than the pointer, so a scrape landing
    #     mid-run cannot alter a run in progress (req 7);
    #   * args.lottery_file is REPLACED with the frozen absolute immutable path,
    #     so what gets dispatched is never the bare, mutable daily3.json (req 3)
    #     and never depends on any child process's CWD;
    #   * the fleet is verified per node, with each digest re-derived ON THE
    #     TARGET (req 5), and a failure raises here — before dispatch (req 4);
    #   * the frozen values are written to run provenance (req 6).
    #
    # Failure is `parser.error`, matching the S178 P0-1/P0-2 gates above: a run
    # that cannot establish which dataset it is running against does not start.
    from miner import dataset_authority as _dsauth
    from miner.range_miner_worker import DatasetProvisioningError as _DatasetProvErr

    #
    # [Beta P0.5 closure ruling] A MINER-BACKED run additionally hard-fails when
    # the provisioning manifest is missing, unreadable, invalid or empty: with no
    # manifest the system cannot establish which worker datasets must be
    # verified, and recording UNAVAILABLE and proceeding violates the authority
    # boundary. That ruling is untouched — it is what still runs whenever no
    # execution set is frozen.
    #
    # [RESOLVED EXECUTION SET] With a set frozen (always, on this path), the
    # verification TARGETS come from the set and `remote_execution` is DERIVED
    # from it rather than asserted here. The pre-set comment said `True` was
    # unconditional because both sieve entry points construct the 26-GPU
    # MultiGPUCoordinator, so no window-optimizer run was fleet-free — that was
    # exactly right at the time, and it is precisely what the resolver changes:
    # the coordinator's node list is now filtered to the set, so a run whose set
    # is one local node genuinely drives one local node. This IS Beta's Q1
    # refinement, and it arrives the way Beta required — through the shared
    # resolver, with no special-casing of P0.5 and no weakening of
    # `require_fleet`. `remote_execution=False` still means "no fleet", never
    # "skip the fleet": a one-node set still verifies that node and still
    # refuses if it fails.
    _p05_label = (f"window_opt_{args.prng_type}_"
                  f"{args.strategy or 'config'}_{os.getpid()}")
    # A marked child already has WATCHER's verified identity. The ordinary
    # resolver also examines the live pointer for explicit paths, so use the
    # same P0.5 fleet checks directly on the locked record.
    miner_backed = bool(getattr(args, 'use_range_miner', False))
    require_fleet = bool(getattr(args, 'use_persistent_workers', False))
    try:
        if locked_dataset is not None:
            _p05_frozen = _verify_locked_step1_fleet(
                locked_dataset,
                run_label=_p05_label,
                execution_set=_xset,
                miner_backed=miner_backed,
                require_fleet=require_fleet,
            )
        else:
            _p05_frozen = _dsauth.run_start_dataset_gate(
                args.lottery_file,
                run_label=_p05_label,
                miner_backed=bool(getattr(args, 'use_range_miner', False)),
                remote_execution=_xset.remote_execution,
                execution_set=_xset,
                # [PWC-STAGE3] PWC also fails closed without a provisioning manifest.
                require_fleet=bool(getattr(args, 'use_persistent_workers', False)),
            )
    except (_dsauth.DatasetAuthorityError, _DatasetProvErr) as _p05_err:
        if require_parent_manifest and isinstance(_p05_err, _dsauth.DatasetAuthorityError):
            parser.error(f"DATASET_AUTHORITY_P0_5: STEP1_MANIFEST_UNVERIFIED gate_error: {_p05_err}")
        parser.error(f"DATASET_AUTHORITY_P0_5: {_p05_err}")
    except (OSError, ValueError) as _p05_err:
        if not require_parent_manifest:
            raise
        parser.error(f"DATASET_AUTHORITY_P0_5: STEP1_MANIFEST_UNVERIFIED gate_error: {_p05_err}")

    if _p05_frozen.path != os.path.abspath(args.lottery_file):
        print(f"📌 [P0.5] dataset pointer resolved: {args.lottery_file} → "
              f"{_p05_frozen.path}")
    print(f"📌 [P0.5] dataset FROZEN for this run: {_p05_frozen.describe()}")
    args.lottery_file = _p05_frozen.path
    if getattr(args, 'step1_objective', 'bidirectional_count') != 'bidirectional_count':
        # [s95f DISCOVERY BOUNDARY ENTRY ADMISSION] the file P0.5 froze is the file admitted
        if (_p05_frozen.path != _dba_rec['admitted_path']
                or str(_p05_frozen.sha256).lower() != _dba_rec['admitted_sha256']):
            parser.error(f"DISCOVERY_BOUNDARY_ADMISSION: P0.5 froze {_p05_frozen.path} "
                         f"(sha256 {_p05_frozen.sha256}), not the admitted "
                         f"{_dba_rec['admitted_path']} (sha256 {_dba_rec['admitted_sha256']}); "
                         f"refused")
    # [s95f end]

    # Check mode
    if args.strategy == 'bayesian':
        # BAYESIAN OPTIMIZATION MODE
        if not BAYESIAN_AVAILABLE:
            print("❌ Error: Optuna not available for Bayesian optimization")
            print("   Install with: pip install optuna")
            sys.exit(1)

        results = run_bayesian_optimization(
            lottery_file=args.lottery_file,
            trials=args.trials,
            output_config=args.output,
            seed_count=args.max_seeds if args.max_seeds else 10_000_000,
            seed_start=getattr(args, 'seed_start', 0),                              # S140
            prng_type=args.prng_type,
            test_both_modes=args.test_both_modes,
            resume_study=getattr(args, 'resume_study', False),
            study_name=getattr(args, 'study_name', ''),
            enable_pruning=getattr(args, 'enable_pruning', False),
            n_parallel=getattr(args, 'n_parallel', 1),
            trse_context_file=getattr(args, 'trse_context', 'trse_context.json'),
            use_persistent_workers=getattr(args, 'use_persistent_workers', False),  # S134
            use_zmq_sqlite=getattr(args, 'use_zmq_sqlite', False),                      # S158D
            pwc_transport=getattr(args, 'pwc_transport', 'tcp'),                    # S162
            pwc_min_workers=getattr(args, 'min_workers', 24),                       # S162
            pwc_coordinator_address=getattr(args, 'pwc_coordinator_address', None),  # PWC-STAGE3
            worker_pool_size=getattr(args, 'worker_pool_size', 8),                  # S134
            seed_cap_nvidia=getattr(args, 'seed_cap_nvidia', 5_000_000),            # S137
            seed_cap_amd=getattr(args, 'seed_cap_amd', 2_000_000),                  # S137
            warm_start_window=getattr(args, 'warm_start_window', None),             # S166
            warm_start_offset=getattr(args, 'warm_start_offset', None),
            warm_start_skip_min=getattr(args, 'warm_start_skip_min', None),
            warm_start_skip_max=getattr(args, 'warm_start_skip_max', None),
            warm_start_fwd_thresh=getattr(args, 'warm_start_fwd_thresh', None),
            warm_start_rev_thresh=getattr(args, 'warm_start_rev_thresh', None),
            warm_start_session_idx=getattr(args, 'warm_start_session_idx', None),
            # [S172 Phase 1]
            use_range_miner=getattr(args, 'use_range_miner', False),
            deliver_skip_range=getattr(args, 'deliver_skip_range', False),  # SKIP-DELIVERY
            derived_anchor_domain=getattr(args, 'derived_anchor_domain', False),  # WINDOW-ANCHOR II
            anchor_holdout_guard=getattr(args, 'anchor_holdout_guard', False),    # WINDOW-ANCHOR II
            step1_objective=getattr(args, 'step1_objective', 'bidirectional_count'),  # SCREEN
            screen_config=getattr(args, 'screen_config', None),                       # SCREEN
            # [STEP1 SAMPLER] passed ONLY when not the default, so a default call is unchanged
            **({'step1_sampler': args.step1_sampler,
                'step1_sampler_seed': args.step1_sampler_seed}
               if getattr(args, 'step1_sampler', 'optuna_bayesian') != 'optuna_bayesian'
               else {}),
            rule_a_cap=getattr(args, 'rule_a_cap', 'on'),                 # ITEM 6 LANE C switch b
            miner_stripe_size=getattr(args, 'miner_stripe_size', 67_108_864),
            miner_substripes=getattr(args, 'miner_substripes', 8),
            miner_output_dir=getattr(args, 'miner_output_dir', None),
            # [S172 Staging Part B] hop 2 of 3 — CLI end of the canonical route.
            staging_dir=getattr(args, 'staging_dir', None),
            # [S172-BP §3] hop 2 of 3 — CLI end of the capacity-control route.
            staging_workers=getattr(args, 'staging_workers', 4),
            staging_queue_depth=getattr(args, 'staging_queue_depth', 2),
            staging_deferred_max=getattr(args, 'staging_deferred_max', None),
            staging_capacity_timeout=getattr(args, 'staging_capacity_timeout', 600.0),
            # [S172 STAGING-CAPACITY AMENDMENT §1.3] hop 2 of 3 for BOTH high-waters.
            staging_high_water_files=getattr(args, 'staging_high_water_files', None),
            staging_high_water_bytes=getattr(
                args, 'staging_high_water_bytes', 16 * 1024 ** 3),
            # [S172 Phase-5 D6.2] the operator route's CLI end of hop 2.
            resume_checkpoint=getattr(args, 'resume_checkpoint', ''),
            # [STEP1-SEARCH stage 1] hop 2 of 3, CLI end.
            step1_search_id=getattr(args, 'step1_search_id', ''),
        )

        print("\n✅ Bayesian optimization complete!")
        print(f"   Best score: {results['best_score']:.2f}")
        if args.test_both_modes:
            print(f"   Survivors generated for BOTH constant and variable skip")
        else:
            print(f"   Survivors generated for constant skip only")

    elif args.strategy == 'random':
        # RANDOM SEARCH MODE
        print("\n🎲 Running Random Search optimization...")
        print(f"   Trials: {args.trials}")
        print(f"   PRNG: {args.prng_type}")
        
        # Use same infrastructure as bayesian but with RandomSearch strategy
        results = run_bayesian_optimization(
            lottery_file=args.lottery_file,
            trials=args.trials,
            output_config=args.output,
            seed_count=args.max_seeds if args.max_seeds else 10_000_000,
            prng_type=args.prng_type,
            test_both_modes=args.test_both_modes,
            resume_study=getattr(args, 'resume_study', False),
            study_name=getattr(args, 'study_name', ''),
            strategy_name='random'  # Override to use RandomSearch
        )
        print("\n✅ Random search complete!")
        print(f"   Best score: {results['best_score']:.2f}")
    
    elif args.strategy == 'grid':
        # GRID SEARCH MODE
        print("\n📊 Running Grid Search optimization...")
        print(f"   Trials: {args.trials}")
        print(f"   PRNG: {args.prng_type}")
        
        results = run_bayesian_optimization(
            lottery_file=args.lottery_file,
            trials=args.trials,
            output_config=args.output,
            seed_count=args.max_seeds if args.max_seeds else 10_000_000,
            prng_type=args.prng_type,
            test_both_modes=args.test_both_modes,
            resume_study=getattr(args, 'resume_study', False),
            study_name=getattr(args, 'study_name', ''),
            strategy_name='grid'
        )
        print("\n✅ Grid search complete!")
        print(f"   Best score: {results['best_score']:.2f}")
    
    elif args.strategy == 'evolutionary':
        # EVOLUTIONARY SEARCH MODE
        print("\n🧬 Running Evolutionary Search optimization...")
        print(f"   Trials: {args.trials}")
        print(f"   PRNG: {args.prng_type}")
        
        results = run_bayesian_optimization(
            lottery_file=args.lottery_file,
            trials=args.trials,
            output_config=args.output,
            seed_count=args.max_seeds if args.max_seeds else 10_000_000,
            prng_type=args.prng_type,
            test_both_modes=args.test_both_modes,
            resume_study=getattr(args, 'resume_study', False),
            study_name=getattr(args, 'study_name', ''),
            strategy_name='evolutionary'
        )
        print("\n✅ Evolutionary search complete!")
        print(f"   Best score: {results['best_score']:.2f}")
        
    elif args.config_file:
        # RUN WITH EXISTING CONFIG MODE
        if not Path(args.config_file).exists():
            print(f"❌ Error: Config file not found: {args.config_file}")
            sys.exit(1)

        results = run_with_config(
            config_file=args.config_file,
            lottery_file=args.lottery_file,
            max_seeds=args.max_seeds,
            iterations=args.iterations,
            output_survivors=args.output_survivors,
            output_train=args.output_train,
            output_holdout=args.output_holdout,
            # [S170-PARITY] CLI passthrough — same defaults as Bayesian call site
            use_persistent_workers=getattr(args, 'use_persistent_workers', False),
            pwc_transport=getattr(args, 'pwc_transport', 'tcp'),
            # [S170-PARITY-2] CLI execution sizing passthrough
            seed_cap_amd=getattr(args, 'seed_cap_amd', 2_000_000),
            seed_cap_nvidia=getattr(args, 'seed_cap_nvidia', 5_000_000),
            worker_pool_size=getattr(args, 'worker_pool_size', 8),
            min_workers=getattr(args, 'min_workers', 1),
            pwc_coordinator_address=getattr(args, 'pwc_coordinator_address', None),  # PWC-STAGE3
        )

        print("\n✅ Sieve execution complete!")
        print(f"   Bidirectional survivors: {results['bidirectional_count']:,}")

    else:
        print("❌ Error: Must specify either --strategy bayesian OR --config-file")
        print("\nUsage examples:")
        print("  1. Bayesian optimization - constant skip only (original):")
        print("     python3 window_optimizer.py --strategy bayesian --lottery-file lottery.json --trials 50")
        print("\n  2. Bayesian optimization - BOTH modes (NEW!):")
        print("     python3 window_optimizer.py --strategy bayesian --lottery-file lottery.json --trials 50 --test-both-modes")
        print("\n  3. Run with existing config:")
        print("     python3 window_optimizer.py --config-file optimal_window_config.json --lottery-file lottery.json")
        sys.exit(1)


if __name__ == '__main__':
    main()
