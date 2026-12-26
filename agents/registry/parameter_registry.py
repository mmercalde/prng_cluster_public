#!/usr/bin/env python3
"""
Parameter Registry - Script parameter bounds for AI agents.

Enables LLM introspection of legal parameter bounds, allowing
AI agents to make informed decisions about parameter adjustments.

Version: 3.2.0
"""

from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional, Union
from enum import Enum


class ParamType(str, Enum):
    """Parameter data types."""
    INT = "int"
    FLOAT = "float"
    STRING = "string"
    BOOL = "bool"
    LIST = "list"
    CHOICE = "choice"


class ParameterSpec(BaseModel):
    """
    Specification for a single configurable parameter.
    
    Defines the name, type, bounds, and description of a parameter
    that can be adjusted by AI agents.
    """
    
    name: str = Field(
        ...,
        description="Parameter name (matches CLI arg without dashes)"
    )
    
    param_type: ParamType = Field(
        default=ParamType.STRING,
        description="Data type of the parameter"
    )
    
    description: str = Field(
        default="",
        description="Human-readable description"
    )
    
    # Bounds for numeric types
    min_value: Optional[float] = Field(
        default=None,
        description="Minimum allowed value (for int/float)"
    )
    
    max_value: Optional[float] = Field(
        default=None,
        description="Maximum allowed value (for int/float)"
    )
    
    # Choices for enum types
    choices: List[Any] = Field(
        default_factory=list,
        description="Allowed values (for choice type)"
    )
    
    # Default value
    default: Optional[Any] = Field(
        default=None,
        description="Default value if not specified"
    )
    
    # Metadata
    required: bool = Field(
        default=False,
        description="Whether this parameter is required"
    )
    
    affects_runtime: bool = Field(
        default=False,
        description="Whether changing this affects runtime significantly"
    )
    
    cli_flag: str = Field(
        default="",
        description="CLI flag format (e.g., '--trials')"
    )
    
    def validate_value(self, value: Any) -> tuple[bool, Optional[str]]:
        """
        Check if value is within legal bounds.
        
        Args:
            value: Value to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if value is None and not self.required:
            return True, None
        
        if value is None and self.required:
            return False, f"{self.name} is required"
        
        if self.param_type == ParamType.INT:
            if not isinstance(value, int):
                try:
                    value = int(value)
                except (ValueError, TypeError):
                    return False, f"{self.name} must be an integer"
            
            if self.min_value is not None and value < self.min_value:
                return False, f"{self.name}={value} below minimum {self.min_value}"
            
            if self.max_value is not None and value > self.max_value:
                return False, f"{self.name}={value} above maximum {self.max_value}"
        
        elif self.param_type == ParamType.FLOAT:
            if not isinstance(value, (int, float)):
                try:
                    value = float(value)
                except (ValueError, TypeError):
                    return False, f"{self.name} must be a number"
            
            if self.min_value is not None and value < self.min_value:
                return False, f"{self.name}={value} below minimum {self.min_value}"
            
            if self.max_value is not None and value > self.max_value:
                return False, f"{self.name}={value} above maximum {self.max_value}"
        
        elif self.param_type == ParamType.CHOICE:
            if self.choices and value not in self.choices:
                return False, f"{self.name}={value} not in allowed choices {self.choices}"
        
        elif self.param_type == ParamType.BOOL:
            if not isinstance(value, bool):
                if str(value).lower() not in ('true', 'false', '0', '1', 'yes', 'no'):
                    return False, f"{self.name} must be a boolean"
        
        return True, None
    
    def to_dict(self) -> Dict[str, Any]:
        """Return parameter spec as clean dict for LLM context."""
        result = {
            "name": self.name,
            "type": self.param_type.value,
        }
        
        if self.cli_flag:
            result["cli_flag"] = self.cli_flag
        
        if self.min_value is not None:
            result["min"] = self.min_value
        
        if self.max_value is not None:
            result["max"] = self.max_value
        
        if self.choices:
            result["choices"] = self.choices
        
        if self.default is not None:
            result["default"] = self.default
        
        if self.description:
            result["description"] = self.description
        
        if self.affects_runtime:
            result["affects_runtime"] = True
        
        return result
    
    def to_prompt_line(self) -> str:
        """DEPRECATED: Use to_dict() instead."""
        import json
        return json.dumps(self.to_dict())


class ScriptParameterRegistry(BaseModel):
    """
    Registry of parameters for a specific script.
    
    Contains all configurable parameters that an AI agent
    can adjust when recommending retries.
    """
    
    script_name: str = Field(
        ...,
        description="Name of the script file"
    )
    
    description: str = Field(
        default="",
        description="Description of what the script does"
    )
    
    parameters: List[ParameterSpec] = Field(
        default_factory=list,
        description="List of configurable parameters"
    )
    
    def get_param(self, name: str) -> Optional[ParameterSpec]:
        """
        Get parameter spec by name.
        
        Args:
            name: Parameter name (with or without dashes)
            
        Returns:
            ParameterSpec or None
        """
        # Normalize name
        clean_name = name.lstrip('-').replace('-', '_')
        
        for p in self.parameters:
            p_clean = p.name.lstrip('-').replace('-', '_')
            if p_clean == clean_name:
                return p
        
        return None
    
    def validate_adjustments(self, adjustments: Dict[str, Any]) -> List[str]:
        """
        Validate a set of parameter adjustments.
        
        Args:
            adjustments: Dict of param_name -> new_value
            
        Returns:
            List of error messages (empty if all valid)
        """
        errors = []
        
        for name, value in adjustments.items():
            spec = self.get_param(name)
            
            if spec is None:
                errors.append(f"Unknown parameter: {name}")
                continue
            
            is_valid, error = spec.validate_value(value)
            if not is_valid:
                errors.append(error)
        
        return errors
    
    def to_context_dict(self) -> Dict[str, Any]:
        """Return registry as clean dict for LLM context."""
        return {
            "script": self.script_name,
            "description": self.description,
            "parameters": [p.to_dict() for p in self.parameters]
        }
    
    def to_prompt_section(self) -> str:
        """DEPRECATED: Use to_context_dict() instead."""
        import json
        return json.dumps(self.to_context_dict(), indent=2)


# ════════════════════════════════════════════════════════════════════════════════
# PRE-DEFINED REGISTRIES FOR ALL PIPELINE SCRIPTS
# ════════════════════════════════════════════════════════════════════════════════

PARAMETER_REGISTRIES: Dict[str, ScriptParameterRegistry] = {
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 1: Window Optimizer
    # ══════════════════════════════════════════════════════════════════════
    "window_optimizer.py": ScriptParameterRegistry(
        script_name="window_optimizer.py",
        description="Bayesian window optimization for bidirectional sieve analysis",
        parameters=[
            # DROPPED 2026-11-24 (owner ruling #7): window_size --window-size (row 1 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            # DROPPED 2026-11-24 (owner ruling #7): offset --offset (row 2 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            # DROPPED 2026-11-24 (owner ruling #7): skip_min --skip-min (row 3 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            # DROPPED 2026-11-24 (owner ruling #7): skip_max --skip-max (row 4 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            ParameterSpec(
                name="trials",
                cli_flag="--trials",
                param_type=ParamType.INT,
                description="Number of Optuna optimization trials",
                min_value=3,
                max_value=500,
                default=50,
                affects_runtime=True
            ),
            ParameterSpec(
                name="max_seeds",
                cli_flag="--max-seeds",
                param_type=ParamType.INT,
                description="Maximum seeds to test per trial",
                min_value=100000,
                max_value=10000000000,
                default=10000000,
                affects_runtime=True
            ),
            ParameterSpec(
                name="prng_type",
                cli_flag="--prng-type",
                param_type=ParamType.CHOICE,
                description="PRNG algorithm to analyze",
                choices=["java_lcg", "mt19937", "xorshift32", "xorshift64", "pcg32", "lcg64"],
                default="java_lcg"
            ),
            ParameterSpec(
                name="strategy",
                cli_flag="--strategy",
                param_type=ParamType.CHOICE,
                description="Optimization search strategy",
                choices=["bayesian", "grid", "random", "evolutionary"],
                default="bayesian"
            ),
            ParameterSpec(
                name="test_both_modes",
                cli_flag="--test-both-modes",
                param_type=ParamType.BOOL,
                description="Test both constant and variable skip modes",
                default=False,
                affects_runtime=True
            ),
        ]
    ),
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 2: Scorer Meta Optimizer
    # ══════════════════════════════════════════════════════════════════════
    # DROPPED 2026-11-24 (owner ruling #7): registry "scorer_meta_optimizer.py" (n_trials, threshold_min, threshold_max, k_folds, distributed): every spec stale; see docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 3: Full Scoring
    # ══════════════════════════════════════════════════════════════════════
    # DROPPED 2026-11-24 (owner ruling #7): registry "full_scoring.py" (batch_size, distributed): every spec stale; see docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 4: ML Meta Optimizer / Adaptive Meta Optimizer
    # ══════════════════════════════════════════════════════════════════════
    "adaptive_meta_optimizer.py": ScriptParameterRegistry(
        script_name="adaptive_meta_optimizer.py",
        description="Optimize ML model architecture using Optuna",
        parameters=[
            # DROPPED 2026-11-24 (owner ruling #7): trials --trials (row 12 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            # DROPPED 2026-11-24 (owner ruling #7): min_layers --min-layers (row 13 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            # DROPPED 2026-11-24 (owner ruling #7): max_layers --max-layers (row 14 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            ParameterSpec(
                name="mode",
                cli_flag="--mode",
                param_type=ParamType.CHOICE,
                description="Optimization mode",
                choices=["quick", "full", "deep"],
                default="full"
            ),
        ]
    ),
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 5: Anti-Overfit Training
    # ══════════════════════════════════════════════════════════════════════
    "meta_prediction_optimizer_anti_overfit.py": ScriptParameterRegistry(
        script_name="meta_prediction_optimizer_anti_overfit.py",
        description="K-fold anti-overfit model training",
        parameters=[
            ParameterSpec(
                name="trials",
                cli_flag="--trials",
                param_type=ParamType.INT,
                description="Optuna trials for training optimization",
                min_value=10,
                max_value=200,
                default=50,
                affects_runtime=True
            ),
            ParameterSpec(
                name="k_folds",
                cli_flag="--k-folds",
                param_type=ParamType.INT,
                description="Number of cross-validation folds",
                min_value=3,
                max_value=20,
                default=5
            ),
            ParameterSpec(
                name="apply_compare_k_folds",
                cli_flag="--apply-compare-k-folds",
                param_type=ParamType.BOOL,
                description="[B119] Pass the parent CV fold request to every Step 5 compare child",
                default=False,
                affects_runtime=True
            ),
            # DROPPED 2026-11-24 (owner ruling #7): epochs --epochs (row 15 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            # DROPPED 2026-11-24 (owner ruling #7): dropout_min --dropout-min (row 16 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            # DROPPED 2026-11-24 (owner ruling #7): dropout_max --dropout-max (row 17 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            # DROPPED 2026-11-24 (owner ruling #7): distributed --distributed (row 18 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            ParameterSpec(
                name='exclude_features',
                cli_flag='--exclude-features',
                param_type=ParamType.STRING,
                description='[LL-3] comma list replacing the default exclude list (score,confidence,holdout_hits,holdout_quality)',
                # generated by switch_check.py from meta_prediction_optimizer_anti_overfit.py:3134 (main)
            ),
            ParameterSpec(
                name='include_feature_groups',
                cli_flag='--include-feature-groups',
                param_type=ParamType.STRING,
                description='[LL-3] comma list of models/feature_manifest.json groups or aliases to train on; all others dropped. Default: all',
                # generated by switch_check.py from meta_prediction_optimizer_anti_overfit.py:3137 (main)
            ),
            ParameterSpec(
                name='exclude_feature_groups',
                cli_flag='--exclude-feature-groups',
                param_type=ParamType.STRING,
                description='[LL-3] comma list of manifest groups or aliases to drop (e.g. global,dead). Default: none',
                # generated by switch_check.py from meta_prediction_optimizer_anti_overfit.py:3140 (main)
            ),
            ParameterSpec(
                name='allow_target_columns_as_features',
                cli_flag='--allow-target-columns-as-features',
                param_type=ParamType.BOOL,
                description='[LL-3] let an --exclude-features list omit score, confidence, holdout_hits or holdout_quality (default off: refused); recorded in the sidecar',
                default=False,
                # generated by switch_check.py from meta_prediction_optimizer_anti_overfit.py:3143 (main)
            ),
            # [W3 2026-11-27] flag-to-model binding request. Registry before manifest (owner ruling
            # 2026-11-25). Design: docs/drafts/unit_w/DESIGN_FLAG_MODEL_BINDING_20261127_REV2.md 4.5.
            ParameterSpec(
                name='binding_run_id',
                cli_flag='--binding-run-id',
                param_type=ParamType.STRING,
                description='[W3] run id of this Step 5 dispatch; set by WATCHER only (it always overwrites any '
                            'value), never proposed by an LLM. Absent = no binding, today\'s behaviour',
            ),
            ParameterSpec(
                name='binding_run_started_at',
                cli_flag='--binding-run-started-at',
                param_type=ParamType.STRING,
                description='[W3] start of this Step 5 dispatch, UTC ISO; set by WATCHER only, never proposed by an LLM',
            ),
            # [CH14-DIAG level] owner ruling 2026-11-30 evening item 1 (closes 2026-11-23 item 3).
            # Type, choices and default equal the argparse call (meta_prediction_optimizer_anti_overfit.py
            # --diagnostics-level). Acts only with --enable-diagnostics; training is identical at every level.
            ParameterSpec(
                name='diagnostics_level',
                cli_flag='--diagnostics-level',
                param_type=ParamType.CHOICE,
                description='[CH14-DIAG] Chapter 14 report content: legacy (CLI default) or full (named features, '
                            'NN gradient probe, tree reports, column classes, winner pointer). The learning loop '
                            'passes full',
                choices=['legacy', 'full'],
                default='legacy',
            ),
            # [B128 c] owner 2026-12-09 8:46 AM: "as a switch, default off". Default equals the argparse call.
            ParameterSpec(
                name='training_curves',
                cli_flag='--training-curves',
                param_type=ParamType.BOOL,
                description='[B128 c] Chapter 14 report of the final fit records every round (all four families), and '
                            'for the neural net the gradient and activation figures and the weight statistics of each '
                            'layer and epoch. Needs diagnostics_level full; the training is the same on and off',
                default=False,
            ),
            # [B150 r2 s475a] owner ruling 2026-12-20 (12:00 PM block) Q1 (b): "It sits behind a registered setting,
            # default on." Type, choices and default equal the argparse call (meta_prediction_optimizer_anti_overfit.py
            # --nn-nan-fill). neural_net only; the tree families are unchanged at both values.
            ParameterSpec(
                name='nn_nan_fill',
                cli_flag='--nn-nan-fill',
                param_type=ParamType.CHOICE,
                description='[B150] neural_net input scaler: on (default) = NaN-safe train-fold mean and std, '
                            'NaN/Infinity cells filled with the train mean (0 after scaling), counts per column per '
                            'fold in the sidecar nn_nan_fill; off = the legacy scaler (a NaN cell makes the fit NaN)',
                choices=['on', 'off'],
                default='on',
            ),
            # [B150 r2 s481a] Beta condition 3 (2026-12-20 12:30 PM block): a column filled above this fraction of a
            # fold's train or validation rows raises the named warning B150_NN_FILL_ABOVE_FRACTION in the sidecar's
            # nn_nan_fill block (and the log), never silently. Equal to the argparse call (--nn-nan-fill-warn-fraction).
            ParameterSpec(
                name='nn_nan_fill_warn_fraction',
                cli_flag='--nn-nan-fill-warn-fraction',
                param_type=ParamType.FLOAT,
                description='[B150] neural_net, --nn-nan-fill on: a column whose filled cells exceed this fraction '
                            'of a fold\'s train or validation rows is named in nn_nan_fill.warnings '
                            '(B150_NN_FILL_ABOVE_FRACTION); 1.0 never warns',
                min_value=0.0,
                max_value=1.0,
                default=0.5,
            ),
        ]
    ),
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 6: Prediction
    # ══════════════════════════════════════════════════════════════════════
    "prediction_generator.py": ScriptParameterRegistry(
        script_name="prediction_generator.py",
        description="Generate prediction pool from trained model",
        parameters=[
            ParameterSpec(
                name="pool_size",
                cli_flag="--pool-size",
                param_type=ParamType.INT,
                description="Number of predictions to generate",
                min_value=10,
                max_value=1000,
                default=200
            ),
            # DROPPED 2026-11-24 (owner ruling #7): confidence_threshold --confidence-threshold (row 19 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            # DROPPED 2026-11-24 (owner ruling #7): diversity_weight --diversity-weight (row 20 of docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md)
            ParameterSpec(
                name='schema_check',
                cli_flag='--schema-check',
                param_type=ParamType.CHOICE,
                description="[LL-1] check the sidecar feature schema against the input rows (no zero-fill). Default: the config's value, else 'off'",
                choices=['off', 'warn', 'fail'],
                # generated by switch_check.py from prediction_generator.py:999 (main)
            ),
        ]
    ),
    "full_scoring_worker.py": ScriptParameterRegistry(
        script_name="full_scoring_worker.py",
        description="Step 3 worker: scores each survivor; run by run_step3_full_scoring.sh through scripts_coordinator.py",
        parameters=[
            ParameterSpec(
                name='per_seed_sieve_features',
                cli_flag='--per-seed-sieve-features',
                param_type=ParamType.CHOICE,
                description="[LL-2] 'on' merges the NPZ per-seed forward_matches/reverse_matches as two features (schema v2). Default 'off' = unchanged.",
                choices=['off', 'on'],
                default='off',
                # generated by switch_check.py from full_scoring_worker.py:570 (main)
            ),
            ParameterSpec(
                name='fallback_metadata_merge',
                cli_flag='--fallback-metadata-merge',
                param_type=ParamType.CHOICE,
                description="[LL-2] sequential-fallback merge list: 'legacy6' (default, unchanged) or 'shared' (the batch path's 18 names; F-PARITY).",
                choices=['legacy6', 'shared'],
                default='legacy6',
                # generated by switch_check.py from full_scoring_worker.py:573 (main)
            ),
        ]
    ),
    "scripts_coordinator.py": ScriptParameterRegistry(
        script_name="scripts_coordinator.py",
        description="Steps 2-3 job coordinator; its B137 re-score (--continue-manifest) is run by run_step3_full_scoring.sh",
        parameters=[
            ParameterSpec(
                name='rescore_margin_s',
                cli_flag='--rescore-margin-s',
                param_type=ParamType.FLOAT,
                description="[B137; owner 2026-12-19 19:28, points 1-2] seconds the re-score's stop comes before the Step 3 time left is used up, so its record and the one ERROR line, or the tail after a re-score that ended in time (second check, merge, Phase 6), come before WATCHER's kill. Also taken off the time left in the fit check. run_step3_full_scoring.sh --rescore-margin-s passes it on; unset = this default (measured parts: READY_s444a).",
                min_value=0.0,
                max_value=1800.0,
                default=180.0,
                affects_runtime=True,
                # registered by s444a (B137 fix round 2); read by scripts_coordinator.py rescore_margin_s()
            ),
        ]
    ),
}


# ════════════════════════════════════════════════════════════════════════════════
# LOOKUP FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════════

def get_registry(script_name: str) -> Optional[ScriptParameterRegistry]:
    """
    Get parameter registry for a script.
    
    Args:
        script_name: Name of the script (with or without .py)
        
    Returns:
        ScriptParameterRegistry or None
    """
    # Normalize name
    if not script_name.endswith('.py'):
        script_name = f"{script_name}.py"
    
    return PARAMETER_REGISTRIES.get(script_name)


def get_registry_for_agent(agent_name: str) -> Optional[ScriptParameterRegistry]:
    """
    Get parameter registry based on agent name.
    
    Maps agent names to their corresponding scripts.
    
    Args:
        agent_name: Name of the agent
        
    Returns:
        ScriptParameterRegistry or None
    """
    # Normalize
    agent_name = agent_name.lower().strip()
    
    # Direct mapping
    agent_to_script = {
        # Step 1
        "window_optimizer_agent": "window_optimizer.py",
        "window_optimizer": "window_optimizer.py",
        
        # Step 2
        "scorer_meta_agent": "scorer_meta_optimizer.py",
        "scorer_meta_optimizer": "scorer_meta_optimizer.py",
        "scorer_meta": "scorer_meta_optimizer.py",
        
        # Step 3
        "full_scoring_agent": "full_scoring.py",
        "full_scoring": "full_scoring.py",
        
        # Step 4
        "ml_meta_agent": "adaptive_meta_optimizer.py",
        "ml_meta_optimizer": "adaptive_meta_optimizer.py",
        "ml_meta": "adaptive_meta_optimizer.py",
        "adaptive_meta_optimizer": "adaptive_meta_optimizer.py",
        
        # Step 5
        "anti_overfit_agent": "meta_prediction_optimizer_anti_overfit.py",
        "reinforcement_agent": "meta_prediction_optimizer_anti_overfit.py",
        "anti_overfit": "meta_prediction_optimizer_anti_overfit.py",
        
        # Step 6
        "prediction_agent": "prediction_generator.py",
        "prediction": "prediction_generator.py",
    }
    
    script = agent_to_script.get(agent_name)
    if script:
        return get_registry(script)
    
    # Fuzzy match
    for key, script in agent_to_script.items():
        if key in agent_name or agent_name in key:
            return get_registry(script)
    
    return None


def list_all_registries() -> List[str]:
    """Get list of all registered script names."""
    return list(PARAMETER_REGISTRIES.keys())
