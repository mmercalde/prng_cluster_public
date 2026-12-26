"""N1 typed allowlist for the WATCHER-applied-values record (item 6, lane N).

Owner ruling logs/e2e_session/OWNER_RULING_watcher_applied_record_20261130.txt:1 ("never a draw value").
Plan docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md section 3.10.

Each allowed (step, key) has one type. The record writes a value only if it has that exact Python type
and falls inside the bounds declared HERE. These bounds are this registry's own declaration: they cover
the manifests' default_params and their parameter_bounds (a test checks every manifest default passes).
A key that is not here is written as "<unlisted>" with its sha256 and no value.

Types:
  int, float     : real int (not bool) / int-or-float, finite, min <= v <= max
  bool           : real bool
  enum           : one of the listed values (exact type)
  pattern        : a str matching the anchored regex (ids WATCHER makes, not free text)
  sha256_id      : a str of prefix + 64 lowercase hex
  draw_date      : a str YYYY-MM-DD that is a real calendar date (a draw key, never a draw value)
  draw_session   : "midday" | "evening" (a draw key)
  path           : written as {"path_sha256", "file_sha256"}, never as text
  opaque         : the key name is allowed, the value is never written

This file only declares data. Importing it has no side effect.
"""

PRNG_TYPES = (
    "java_lcg", "java_lcg_hybrid", "java_lcg_hybrid_reverse", "java_lcg_reverse",
    "lcg32", "lcg32_hybrid", "lcg32_hybrid_reverse", "lcg32_reverse",
    "minstd", "minstd_hybrid", "minstd_hybrid_reverse", "minstd_reverse",
    "mt19937", "mt19937_hybrid", "mt19937_hybrid_reverse", "mt19937_reverse",
    "pcg32", "pcg32_hybrid", "pcg32_hybrid_reverse", "pcg32_reverse",
    "philox4x32", "philox4x32_hybrid", "philox4x32_hybrid_reverse", "philox4x32_reverse",
    "sfc64", "sfc64_hybrid", "sfc64_hybrid_reverse", "sfc64_reverse",
    "xorshift128", "xorshift128_hybrid", "xorshift128_hybrid_reverse", "xorshift128_reverse",
    "xorshift32", "xorshift32_hybrid", "xorshift32_hybrid_reverse", "xorshift32_reverse",
    "xorshift64", "xorshift64_hybrid", "xorshift64_hybrid_reverse", "xorshift64_reverse",
    "xoshiro256pp", "xoshiro256pp_hybrid", "xoshiro256pp_hybrid_reverse", "xoshiro256pp_reverse",
)


def _i(lo, hi):
    return {"t": "int", "min": lo, "max": hi}


def _f(lo, hi):
    return {"t": "float", "min": lo, "max": hi}


def _e(*values):
    return {"t": "enum", "values": tuple(values)}


B = {"t": "bool"}
P = {"t": "path"}
O = {"t": "opaque"}
NAME = {"t": "pattern", "re": r"(?:[A-Za-z][A-Za-z0-9_.-]{0,63})?"}
S1_SEARCH_ID = {"t": "sha256_id", "prefix": "s1s-"}
S5_RUN_ID = {"t": "pattern", "re": r"s5-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}"}
ISO_UTC = {"t": "pattern", "re": r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:\+00:00|Z)"}
PWC_ADDR = {"t": "pattern", "re": r"(?:tcp|ipc)://[A-Za-z0-9_./:-]{1,120}"}
DRAW_DATE = {"t": "draw_date"}
DRAW_SESSION = {"t": "draw_session"}

_STEP1_PIN = {
    "warm_start_window": _i(1, 4096), "warm_start_offset": _i(0, 1000000),
    "warm_start_skip_min": _i(0, 1000000), "warm_start_skip_max": _i(0, 1000000),
    "warm_start_fwd_thresh": _f(0.0, 1.0), "warm_start_rev_thresh": _f(0.0, 1.0),
    "warm_start_session_idx": _i(0, 16), "warm_start_session": _e("midday", "evening", "both"),
}

# Step 5 keys WATCHER's retry rules and the LLM policy may offer (wa _build_retry_params,
# wa _is_within_policy_bounds defaults).
_STEP5_RETRY = {
    "normalize_features": B, "use_leaky_relu": B,
    "dropout": _f(0.0, 0.9), "dropout_override": _f(0.0, 0.9),
    "nn_activation": _e(0, 1, 2), "learning_rate": _f(1e-6, 0.1),
    "n_estimators": _i(50, 2000), "max_depth": _i(3, 15),
}

REGISTRY = {
    0: {
        "lottery_data": P, "output": P, "k_clusters": _i(1, 64), "recommended_window_size": _i(1, 512),
        # [ITEM6 sync] lane C switch a manifest key (owner hand-lands trse.json fragment)
        "force": B,
    },
    1: {
        "lottery_file": P, "strategy": _e("bayesian", "random", "grid", "evolutionary"),
        "max_seeds": _i(1, 1 << 33), "prng_type": _e(*PRNG_TYPES), "output": P,
        "test_both_modes": B, "resume_study": B, "window_trials": _i(1, 100000), "study_name": NAME,
        "trse_context": P, "enable_pruning": B, "n_parallel": _i(1, 256),
        "use_persistent_workers": B, "worker_pool_size": _i(1, 256),
        "seed_cap_nvidia": _i(1, 1 << 32), "seed_cap_amd": _i(1, 1 << 32),
        "seed_start": _i(0, 1 << 32), "use_zmq_sqlite": B, "pwc_transport": _e("tcp", "ipc"),
        "pwc_coordinator_address": PWC_ADDR, "min_workers": _i(1, 256), "use_range_miner": B,
        "deliver_skip_range": B, "derived_anchor_domain": B, "anchor_holdout_guard": B,
        "miner_stripe_size": _i(1, 1 << 33), "miner_substripes": _i(1, 1024), "miner_output_dir": P,
        "staging_dir": P, "staging_workers": _i(1, 256), "staging_queue_depth": _i(1, 1024),
        "staging_deferred_max": _i(0, 1 << 32), "staging_capacity_timeout": _f(0.0, 604800.0),
        "staging_high_water_files": _i(0, 1 << 32), "staging_high_water_bytes": _i(0, 1 << 50),
        "resume_checkpoint": P, "step1_search_id": S1_SEARCH_ID,
        "window_size": _i(1, 4096), "offset": _i(0, 1000000), "skip_min": _i(0, 1000000),
        "skip_max": _i(0, 1000000), "forward_threshold": _f(0.0, 1.0), "reverse_threshold": _f(0.0, 1.0),
        "seed_count": _i(1, 1 << 33), "search_strategy": _e("bayesian", "random", "grid", "evolutionary"),
        **_STEP1_PIN,
        # [ITEM6 sync] lane C switch b (owner hand-lands window_optimizer.json fragment); lane D's
        # explicit local-only execution set (workspace clone delta; node names, value not shown)
        "rule_a_cap": _e("on", "off"), "execution_set_nodes": O,
    },
    2: {
        "trials": _i(1, 100000), "survivors": P, "train_history": P, "holdout_history": P,
        "study_name": NAME, "study_db": P, "output": P, "sample_size": _i(1, 1 << 32),
        "chunk_size": _i(1, 1000000), "scorer_trials": _i(1, 100000),
        "match_weight": _f(0.0, 10.0), "residue_weight": _f(0.0, 10.0), "temporal_weight": _f(0.0, 10.0),
        "min_score_threshold": _f(0.0, 1.0),
        # [B35 B8/P1] owner 2026-12-22 3:12 PM, 2.5: the pin setting's type now (strict bool); its
        # ParameterSpec registers with B34 (agents/registry/parameter_registry.py is not changed here).
        "step2_config_pin": B,
    },
    3: {
        "survivors": P, "config": P, "train_history": P, "holdout_history": P,
        "chunk_size": _i(1, 1000000), "jobs_file": P, "prng_type": _e(*PRNG_TYPES),
        "mod": _i(2, 1000000), "batch_size": _i(1, 65536), "output_file": P,
        "feature_extraction_depth": _i(1, 1024), "score_precision": _i(1, 16), "parallel_workers": _i(1, 256),
        # item 6 manifest keys (lane E; owner hand-lands): typed where the plan names a type.
        "step2_apply": B, "step2_config": P,
        # [s444a] B137 re-score margin (owner 2026-12-19 19:28, point 2); bounds as parameter_registry.py.
        "rescore_margin_s": _f(0.0, 1800.0),
    },
    4: {
        "window_results": P, "lottery_data": P, "mode": {"t": "pattern", "re": r"[a-z_]{1,32}"}, "apply": B,
    },
    5: {
        "survivors": P, "lottery_data": P, "compare_models": B, "trials": _i(1, 100000), "output_dir": P,
        "enable_diagnostics": B, "diagnostics_level": _e("legacy", "full"),
        "training_curves": B,  # [B128 c] acts at diagnostics_level full
        "nn_nan_fill": _e("on", "off"),  # [B150 r2 s475a] registered setting, default on (owner 2026-12-20)
        "nn_nan_fill_warn_fraction": _f(0.0, 1.0),  # [B150 r2 s481a] Beta condition 3, default 0.5
        "model_type": _e("neural_net", "xgboost", "lightgbm", "catboost", "random_forest"),
        "persistent_workers": B, "enable_vmap": B, "k_folds": _i(3, 20),
        "apply_compare_k_folds": B,
        "exclude_features": O, "include_feature_groups": O, "exclude_feature_groups": O,
        "allow_target_columns_as_features": B, "binding_run_id": S5_RUN_ID, "binding_run_started_at": ISO_UTC,
        "train_history": P, "holdout_history": P, "step2_apply": B, "step2_config": P, "step3_binding": P,
        **_STEP5_RETRY,
    },
    6: {
        "config": P, "survivors_forward": P, "survivors_reverse": P, "lottery_history": P,
        "k": _i(1, 1000), "pool_size": _i(1, 1000), "models_dir": P, "schema_check": O,
        # item 6 manifest keys (lane E; owner hand-lands).
        "seal_pool_ledger": P, "target_date": DRAW_DATE, "target_session": DRAW_SESSION,
        "survivors_scored": P, "seal_k": O, "survivor_source": O,
        "strict_inputs": _e("on", "off"),  # [item 50] Step 6 reads and hashes the same bytes
    },
}


def spec_for(step, key):
    """The type spec of (step, key), or None if the key is not allowlisted for that step."""
    try:
        return REGISTRY.get(int(step), {}).get(key)
    except (TypeError, ValueError):
        return None
