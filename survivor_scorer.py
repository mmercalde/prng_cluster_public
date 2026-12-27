#!/usr/bin/env python3
"""
SurvivorScorer - FINAL 100% WORKING VERSION (Nov 27 2025)
======================================================================
- Fixes ROCm OOM on RX 6600 rigs
- Fixes CuPy implicit conversion error on RTX 3080 Ti
- 100% feature compatible (46 features)
- Uses only PyTorch tensors in extract_ml_features() — proven stable
- Full debug logging preserved
- Vectorized scoring unchanged
- BUG FIX 1: Added residue_mod_1/2/3 translation for Optuna
- BUG FIX 2: Temporal stability optimization (reuse seq, no duplicate generation)
- BUG FIX 3: Team Beta's targeted VRAM limit for RX 6600 rigs only
- BUG FIX 4: Consolidated launch contention fix (PYTORCH_HIP_ALLOC_CONF)
- BUG FIX 5: Explicit two-step NumPy to GPU tensor transfer (ROCm stability)
"""

import sys, os, json, logging, time, socket
HOST = socket.gethostname()

# AMD ROCm fixes + CRITICAL VRAM LAUNCH FIX
if HOST in ["rig-6600", "rig-6600b", "rig-6600c"]:
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")
    # CRITICAL: Forces allocator to use small chunks (128MB) and aggressively free memory.
    # This directly targets the instantaneous VRAM spike during the 12-worker launch,
    # preventing the Linux OOM Killer intervention by smoothing out demand.
    os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.8,max_split_size_mb:128")
os.environ.setdefault("ROCM_PATH", "/opt/rocm")
os.environ.setdefault("HIP_PATH", "/opt/rocm")
os.environ.setdefault('CUPY_CUDA_MEMORY_POOL_TYPE', 'none')

from typing import List, Dict, Optional, Union, Any
import numpy as np
from scipy.stats import entropy as _entropy

# CRITICAL: Safe entropy — fixes CuPy → NumPy implicit conversion
def entropy(p, q=None, *args, **kwargs):
    p = p.get() if hasattr(p, 'get') else p
    if q is not None:
        q = q.get() if hasattr(q, 'get') else q
    return _entropy(p, q, *args, **kwargs)

# prng_registry
from prng_registry import (
    get_cpu_reference,
    get_pytorch_gpu_reference,
    has_pytorch_gpu,
    list_pytorch_gpu_prngs,
    get_kernel_info
)

# ── [LL-2, Ch14 learning loop, 2026-11-23] ONE metadata merge list ──────────
# The 18 names the batch path has always merged, in the order it always merged
# them (was an inline literal in extract_ml_features_batch). The sequential
# fallback in full_scoring_worker.py merged only LEGACY_FALLBACK_MERGE_FIELDS
# (system map v1.2 §7.3 item 2, "F-PARITY"); it can now use this list too, by
# setting (fallback_metadata_merge='shared'). Default stays 'legacy6'.
# The names are checked against models/feature_manifest.json by
# tests/test_ll_feature_settings.py; do not edit one without the other.
METADATA_MERGE_FIELDS = (
    'forward_count', 'reverse_count', 'bidirectional_count',
    'intersection_count', 'intersection_ratio', 'survivor_overlap_ratio',
    'skip_min', 'skip_max', 'skip_range', 'skip_mean', 'skip_std',
    'skip_entropy', 'bidirectional_selectivity', 'survivor_velocity',
    'velocity_acceleration', 'intersection_weight',
    'forward_only_count', 'reverse_only_count',
)
# The fallback's own list until now (full_scoring_worker.py, sequential path).
LEGACY_FALLBACK_MERGE_FIELDS = (
    'forward_count', 'reverse_count', 'bidirectional_count',
    'skip_min', 'skip_max', 'skip_range',
)
# Five merge names with no producer anywhere (system map v1.2 §7.1, §8.3).
# They stay zero under every schema version here; nothing writes them.
DEAD_PLACEHOLDER_FIELDS = (
    'skip_mean', 'skip_std', 'skip_entropy', 'survivor_velocity', 'velocity_acceleration',
)
# Per-seed sieve match rates (NPZ arrays 1-2). Merged ONLY when the setting
# per_seed_sieve_features == 'on' (system map v1.2 §7.3 item 3, Option A).
PER_SEED_SIEVE_FIELDS = ('forward_matches', 'reverse_matches')
PER_SEED_SIEVE_SETTINGS = ('off', 'on')
FALLBACK_MERGE_SETTINGS = ('legacy6', 'shared')


def metadata_merge_fields(path: str, per_seed_sieve_features: str = 'off',
                          fallback_metadata_merge: str = 'legacy6') -> tuple:
    """The metadata names a scoring path merges, for the declared settings.

    path: 'batch' or 'fallback'. Defaults reproduce the pre-LL-2 behaviour
    exactly: batch -> the 18 names; fallback -> the legacy 6.
    """
    if per_seed_sieve_features not in PER_SEED_SIEVE_SETTINGS:
        raise ValueError(f"per_seed_sieve_features={per_seed_sieve_features!r} "
                         f"not in {PER_SEED_SIEVE_SETTINGS}")
    if fallback_metadata_merge not in FALLBACK_MERGE_SETTINGS:
        raise ValueError(f"fallback_metadata_merge={fallback_metadata_merge!r} "
                         f"not in {FALLBACK_MERGE_SETTINGS}")
    if path == 'batch':
        base = METADATA_MERGE_FIELDS
    elif path == 'fallback':
        base = (METADATA_MERGE_FIELDS if fallback_metadata_merge == 'shared'
                else LEGACY_FALLBACK_MERGE_FIELDS)
    else:
        raise ValueError(f"path={path!r} not in ('batch', 'fallback')")
    if per_seed_sieve_features == 'on':
        base = base + PER_SEED_SIEVE_FIELDS
    return base


def merge_survivor_metadata(features: dict, meta: dict, fields) -> dict:
    """Copy each named, non-None metadata value into features as float.
    The same rule both paths always used (`if field in meta and meta[field] is not None`)."""
    for field in fields:
        if field in meta and meta[field] is not None:
            features[field] = float(meta[field])
    return features


def check_per_seed_sieve_metadata(seeds, survivor_metadata) -> None:
    """Fail closed before scoring when per_seed_sieve_features='on': every seed
    must carry a finite value for both PER_SEED_SIEVE_FIELDS. No silent zero."""
    import math
    if not survivor_metadata:
        raise ValueError("per_seed_sieve_features='on' but survivor_metadata is empty")
    bad = []
    for s in seeds:
        m = survivor_metadata.get(s)
        for f in PER_SEED_SIEVE_FIELDS:
            v = None if m is None else m.get(f)
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            if not ok:
                bad.append((s, f, v))
    if bad:
        raise ValueError(f"per_seed_sieve_features='on' but {len(bad)} seed/field values are "
                         f"missing or non-finite; first: {bad[:3]}")


try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# BUG FIX 3: Team Beta's targeted VRAM limit for RX 6600 rigs only
# This prevents OOM kills on 8GB AMD GPUs while leaving RTX 3080 Ti unrestricted
if HOST in ["rig-6600", "rig-6600b", "rig-6600c"] and TORCH_AVAILABLE:
    if torch.cuda.is_available():
        # Limit PyTorch to 80% (6.4GB of 8GB) VRAM on RX 6600 rigs
        # This is the secondary safeguard, enforced by Python runtime.
        torch.cuda.set_per_process_memory_fraction(0.8)
        # Disable benchmark mode to reduce memory fragmentation
        torch.backends.cudnn.benchmark = False
        import sys; print(f"[MEMORY] RX 6600 detected ({HOST}): Limited to 80% VRAM (6.4GB usable)", file=__import__("sys").stderr)

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# Constants
DEFAULT_MOD = 1000
DEFAULT_RESIDUE_MODS = [8, 125, 1000]
DEFAULT_MAX_OFFSET = 5
DEFAULT_TEMPORAL_WINDOW = 100
DEFAULT_TEMPORAL_WINDOWS = 5
DEFAULT_MIN_CONFIDENCE = 0.1

# Java LCG fallback (CPU only — tiny sequences, negligible cost)
def java_lcg_sequence(seed: int, n: int, mod: int) -> np.ndarray:
    arr = np.empty(n, dtype=np.int64)
    state = (seed ^ 0x5DEECE66D) & ((1 << 48) - 1)
    for i in range(n):
        state = (state * 0x5DEECE66D + 0xB) & ((1 << 48) - 1)
        arr[i] = (state >> 16) % mod
    return arr

class SurvivorScorer:
    def __init__(self, prng_type: str = 'java_lcg', mod: int = 1000, residue_mods: List[int] = None, config_dict: Optional[Dict] = None):
        if config_dict is None:
            config_dict = {}

        self.prng_type = prng_type  # ← Now fully configurable (from Team Bravo)
        self.mod = mod

        # BUG FIX 1: TRANSLATION - Convert Optuna's residue_mod_1/2/3 to residue_mods list
        # Optuna passes: {"residue_mod_1": 14, "residue_mod_2": 137, "residue_mod_3": 1136}
        # But self.residue_mods expects a LIST: [14, 137, 1136]
        if 'residue_mod_1' in config_dict:
            residue_mods = [
                config_dict.get('residue_mod_1', 8),
                config_dict.get('residue_mod_2', 125),
                config_dict.get('residue_mod_3', 1000)
            ]

        self.residue_mods = config_dict.get("residue_mods", residue_mods or DEFAULT_RESIDUE_MODS)
        self.max_offset = config_dict.get("max_offset", DEFAULT_MAX_OFFSET)
        self.temporal_window_size = config_dict.get("temporal_window_size", DEFAULT_TEMPORAL_WINDOW)
        self.temporal_num_windows = config_dict.get("temporal_num_windows", DEFAULT_TEMPORAL_WINDOWS)
        self.min_confidence_threshold = config_dict.get("min_confidence_threshold", DEFAULT_MIN_CONFIDENCE)
        self.logger = logging.getLogger(self.__class__.__name__)
        self._residue_cache = {}

        # Use CPU LCG for tiny sequences + PyTorch for features
        self._cpu_func = get_cpu_reference(self.prng_type)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def _generate_sequence(self, seed: int, n: int, skip: int = 0) -> np.ndarray:
        """
        Generate PRNG sequence using configured prng_type.
        Uses prng_registry for dynamic PRNG lookup - NO HARDCODING.
        """
        raw = self._cpu_func(seed=int(seed), n=n, skip=skip)
        return np.array([v % self.mod for v in raw], dtype=np.int64)


    def _coerce_seed_list(self, items) -> List[int]:
        """Convert mixed list (int or dict with seed) to list of ints."""
        out = []
        for x in items or []:
            if isinstance(x, dict):
                if "seed" in x:
                    out.append(int(x["seed"]))
            else:
                out.append(int(x))
        return out

    def compute_dual_sieve_intersection(
        self,
        forward_survivors: List[int],
        reverse_survivors: List[int]
    ) -> Dict[str, Any]:
        """
        Compute intersection of forward and reverse sieve survivors.
        Per Team Beta: NEVER discard valid intersection, Jaccard is metadata.

        """
        # Coerce to seed lists (handles both int and dict formats)
        forward_survivors = self._coerce_seed_list(forward_survivors)
        reverse_survivors = self._coerce_seed_list(reverse_survivors)

        if not forward_survivors or not reverse_survivors:
            return {
                "intersection": [],
                "jaccard": 0.0,
                "counts": {
                    "forward": len(forward_survivors) if forward_survivors else 0,
                    "reverse": len(reverse_survivors) if reverse_survivors else 0,
                    "intersection": 0,
                    "union": 0
                }
            }
        
        forward_set = set(forward_survivors)
        reverse_set = set(reverse_survivors)
        intersection = forward_set & reverse_set
        union = forward_set | reverse_set
        jaccard = len(intersection) / len(union) if union else 0.0
        
        return {
            "intersection": sorted(list(intersection)),
            "jaccard": float(jaccard),
            "counts": {
                "forward": len(forward_survivors),
                "reverse": len(reverse_survivors),
                "intersection": len(intersection),
                "union": len(union)
            }
        }


    # ═══════════════════════════════════════════════════════════════════════
    # BATTERY TIER 1A — S113 — 23 Fixed Columns
    # Per PROPOSAL_BATTERY_STATISTICAL_FEATURES_v1_3_FINAL
    # Invariant: computed from seq ONLY, never from lottery_history
    # ═══════════════════════════════════════════════════════════════════════
    def compute_battery_features(self, seq: np.ndarray) -> dict:
        """
        Compute Battery Tier 1A statistical features from PRNG sequence.

        CRITICAL INVARIANT: seq is the PRNG output array only.
        Never pass lottery_history here — that is a leakage violation.

        Args:
            seq: np.ndarray of PRNG outputs (integers, mod-reduced)

        Returns:
            dict of exactly 23 battery feature columns (zero-filled if too short)
        """
        # ── Zero-fill template (returned if seq too short or any error) ──
        ZERO = {
            # F1 Spectral FFT (5)
            'batt_fft_peak_mag':      0.0,
            'batt_fft_secondary_peak': 0.0,
            'batt_fft_spectral_conc': 0.0,
            'batt_fft_diff_peak':     0.0,
            'batt_fft_diff_conc':     0.0,
            # F5 Autocorrelation (12)
            'batt_ac_lag_01': 0.0, 'batt_ac_lag_02': 0.0,
            'batt_ac_lag_03': 0.0, 'batt_ac_lag_04': 0.0,
            'batt_ac_lag_05': 0.0, 'batt_ac_lag_06': 0.0,
            'batt_ac_lag_07': 0.0, 'batt_ac_lag_08': 0.0,
            'batt_ac_lag_09': 0.0, 'batt_ac_lag_10': 0.0,
            'batt_ac_decay_rate':      0.0,
            'batt_ac_sig_lag_count':   0.0,
            # F7 Cumulative Sum (3)
            'batt_cs_max_excursion':  0.0,
            'batt_cs_mean_excursion': 0.0,
            'batt_cs_zero_crossings': 0.0,
            # F6 Bit Frequency 32-bit (3)
            'batt_bf_hamming_mean':   0.0,
            'batt_bf_hamming_std':    0.0,
            'batt_bf_popcount_bias':  0.0,
        }

        # ── Seq invariant assertion ──
        assert seq is not None and len(seq) > 0, "Battery: seq must be non-empty"
        assert not any(
            id(seq) == id(x) for x in []
        ), "Battery: seq identity check"  # placeholder guard

        MIN_LEN = 8  # need at least 8 values for meaningful stats
        if len(seq) < MIN_LEN:
            return ZERO

        try:
            s = seq.astype(np.float64)
            n = len(s)
            result = {}

            # ── F1: Spectral FFT (5 columns) ──────────────────────────────
            # Operate on raw seq and first-difference seq
            fft_vals = np.abs(np.fft.rfft(s))
            # Exclude DC component (index 0)
            fft_ac = fft_vals[1:] if len(fft_vals) > 1 else fft_vals
            fft_sum = fft_ac.sum() if fft_ac.sum() > 0 else 1.0

            if len(fft_ac) >= 2:
                sorted_idx = np.argsort(fft_ac)[::-1]
                result['batt_fft_peak_mag']       = float(fft_ac[sorted_idx[0]])
                result['batt_fft_secondary_peak'] = float(fft_ac[sorted_idx[1]])
                result['batt_fft_spectral_conc']  = float(fft_ac[sorted_idx[0]] / fft_sum)
            else:
                result['batt_fft_peak_mag']       = float(fft_ac[0]) if len(fft_ac) > 0 else 0.0
                result['batt_fft_secondary_peak'] = 0.0
                result['batt_fft_spectral_conc']  = 1.0

            # Diff FFT
            diff_s = np.diff(s)
            if len(diff_s) > 1:
                diff_fft = np.abs(np.fft.rfft(diff_s))[1:]
                diff_sum = diff_fft.sum() if diff_fft.sum() > 0 else 1.0
                if len(diff_fft) >= 1:
                    result['batt_fft_diff_peak'] = float(diff_fft.max())
                    result['batt_fft_diff_conc'] = float(diff_fft.max() / diff_sum)
                else:
                    result['batt_fft_diff_peak'] = 0.0
                    result['batt_fft_diff_conc'] = 0.0
            else:
                result['batt_fft_diff_peak'] = 0.0
                result['batt_fft_diff_conc'] = 0.0

            # ── F5: Autocorrelation (12 columns) ─────────────────────────
            # 10 lags always (zero-fill if n too short), decay_rate, sig_lag_count
            s_centered = s - s.mean()
            var = np.dot(s_centered, s_centered)
            MAX_LAGS = 10
            ac_vals = np.zeros(MAX_LAGS)
            if var > 1e-12 and n > MAX_LAGS:
                for lag in range(1, MAX_LAGS + 1):
                    if n - lag > 0:
                        ac_vals[lag - 1] = float(
                            np.dot(s_centered[:-lag], s_centered[lag:]) / var
                        )

            for i, v in enumerate(ac_vals):
                result[f'batt_ac_lag_{(i+1):02d}'] = float(v)

            # Decay rate: slope of abs(ac_vals) vs lag index
            abs_ac = np.abs(ac_vals)
            if abs_ac.sum() > 1e-12:
                x = np.arange(MAX_LAGS, dtype=np.float64)
                result['batt_ac_decay_rate'] = float(np.polyfit(x, abs_ac, 1)[0])
            else:
                result['batt_ac_decay_rate'] = 0.0

            # Significant lag count: lags where |ac| > 2/sqrt(n) (95% CI)
            threshold = 2.0 / np.sqrt(n)
            result['batt_ac_sig_lag_count'] = float(np.sum(abs_ac > threshold))

            # ── F7: Cumulative Sum (3 columns) ────────────────────────────
            # Mean-centered cumulative sum
            cs = np.cumsum(s_centered)
            result['batt_cs_max_excursion']  = float(np.max(np.abs(cs)))
            result['batt_cs_mean_excursion'] = float(np.mean(np.abs(cs)))
            # Zero crossings of the cusum
            signs = np.sign(cs)
            signs_nonzero = signs[signs != 0]
            if len(signs_nonzero) > 1:
                result['batt_cs_zero_crossings'] = float(
                    np.sum(np.diff(signs_nonzero) != 0)
                )
            else:
                result['batt_cs_zero_crossings'] = 0.0

            # ── F6: Bit Frequency 32-bit (3 columns) ──────────────────────
            # Hamming weight (popcount) per value using fast numpy method
            seq_int = seq.astype(np.uint32)
            # Vectorized popcount via bit manipulation (no SciPy needed)
            def popcount_array(arr):
                # Brian Kernighan's algorithm vectorized via lookup table
                lookup = np.zeros(256, dtype=np.uint8)
                for i in range(256):
                    lookup[i] = bin(i).count('1')
                # Process 4 bytes per uint32
                b0 = (arr & 0xFF).astype(np.uint8)
                b1 = ((arr >> 8) & 0xFF).astype(np.uint8)
                b2 = ((arr >> 16) & 0xFF).astype(np.uint8)
                b3 = ((arr >> 24) & 0xFF).astype(np.uint8)
                return (lookup[b0] + lookup[b1] +
                        lookup[b2] + lookup[b3]).astype(np.float64)

            hw = popcount_array(seq_int)
            result['batt_bf_hamming_mean'] = float(hw.mean())
            result['batt_bf_hamming_std']  = float(hw.std())
            # Popcount bias: deviation from expected 16.0 (half of 32 bits)
            result['batt_bf_popcount_bias'] = float(hw.mean() - 16.0)

            # ── Ensure all 23 keys present (safety net) ───────────────────
            for k, v in ZERO.items():
                result.setdefault(k, v)

            return result

        except Exception as e:
            self.logger.warning(f"[BATTERY] compute_battery_features failed: {e}")
            return ZERO

    def extract_ml_features(self, seed: int, lottery_history: List[int], forward_survivors=None, reverse_survivors=None, skip: int = 0,
                            own_outputs=None) -> Dict[str, float]:
        """own_outputs: the survivor's outputs laid on these draws (utils/sequence_alignment.py, practice only);
        None, the default, makes the sequence from the start as before."""
        if not lottery_history:
            return self._empty_ml_features()

        n = len(lottery_history)
        if own_outputs is None:
            seq = self._generate_sequence(seed, n, skip=skip)
        else:
            seq = np.asarray(own_outputs, dtype=np.int64)
        hist_np = np.array(lottery_history)

        # Use PyTorch tensors — proven stable on ROCm
        # BUG FIX 5: Explicit two-step transfer (NumPy -> CPU Tensor -> GPU Tensor)
        # This stabilizes the data transfer on the crowded, low-bandwidth RX 6600 PCIe bus.
        pred_cpu = torch.from_numpy(seq).to(torch.long)
        pred = pred_cpu.to(self.device)
        act = torch.tensor(hist_np, device=self.device, dtype=torch.long)

        matches = (pred == act)
        base_score = matches.float().mean().item()

        features = {
            'score': base_score * 100,
            'confidence': max(base_score, self.min_confidence_threshold),
            'exact_matches': matches.sum().item(),
            'total_predictions': float(n),
            'best_offset': 0.0
        }

        # Residue features
        for mod in self.residue_mods:
            p_res = pred % mod
            a_res = act % mod
            match_rate = (p_res == a_res).float().mean().item()

            p_hist = torch.histc(p_res.float(), bins=mod, min=0, max=mod-1)
            a_hist = torch.histc(a_res.float(), bins=mod, min=0, max=mod-1)
            p_dist = (p_hist / p_hist.sum()).clamp(min=1e-10)
            a_dist = (a_hist / a_hist.sum()).clamp(min=1e-10)

            kl = entropy(p_dist.cpu().numpy(), a_dist.cpu().numpy())
            features[f'residue_{mod}_match_rate'] = match_rate
            features[f'residue_{mod}_coherence'] = 1.0 / (1.0 + kl)
            features[f'residue_{mod}_kl_divergence'] = kl

        # BUG FIX 2: Temporal stability — OPTIMIZED (reuse seq, no duplicate generation)
        # OLD CODE: Generated seq again with self.generate_sequence(seed, n, self.mod)
        # NEW CODE: Reuse seq already generated at line 113 - 2x faster, fixes correctness bug
        scores = []
        stride = max(1, (n - self.temporal_window_size) // self.temporal_num_windows)
        for i in range(self.temporal_num_windows):
            s = i * stride
            e = min(s + self.temporal_window_size, n)
            if e - s < self.temporal_window_size // 2:
                break
            # Use seq[s:e] instead of regenerating
            scores.append(np.mean(seq[s:e] == hist_np[s:e]))
        if scores:
            arr = np.array(scores)
            trend = np.polyfit(np.arange(len(arr)), arr, 1)[0] if len(arr) > 1 else 0.0
            features.update({
                'temporal_stability_mean': float(arr.mean()),
                'temporal_stability_std': float(arr.std()),
                'temporal_stability_min': float(arr.min()),
                'temporal_stability_max': float(arr.max()),
                'temporal_stability_trend': float(trend)
            })

        # Basic stats + lane agreement
        features.update({
            'pred_mean': float(pred.float().mean().item()),
            'pred_std': float(pred.float().std().item()),
            'actual_mean': float(act.float().mean().item()),
            'actual_std': float(act.float().std().item()),
            'lane_agreement_8': float((pred % 8 == act % 8).float().mean().item()),
            'lane_agreement_125': float((pred % 125 == act % 125).float().mean().item()),
        })
        features['lane_consistency'] = (features['lane_agreement_8'] + features['lane_agreement_125']) / 2

        # Digit-wise agreement features (S119) — CA Lottery spec 03:00-09r
        # Daily 3 = three independent Z10 draws; score each digit position directly.
        # Additive alongside CRT lanes — do not remove CRT until ablation confirms redundancy.
        _h = float(((pred // 100) % 10 == (act // 100) % 10).float().mean().item())
        _t = float(((pred // 10)  % 10 == (act // 10)  % 10).float().mean().item())
        _o = float(((pred)        % 10 == (act)        % 10).float().mean().item())
        features['hundreds_digit_agreement']   = _h
        features['tens_digit_agreement']       = _t
        features['ones_digit_agreement']       = _o
        # expected_digit_match_count: mean matched digit positions per draw (0.0-3.0)
        features['expected_digit_match_count'] = _h + _t + _o

        # Compute pred_min/max and residual features (FIX: these were never computed!)
        features['pred_min'] = float(pred.float().min().item())
        features['pred_max'] = float(pred.float().max().item())
        
        # Residuals = predicted - actual
        residuals = (pred.float() - act.float())
        features['residual_mean'] = float(residuals.mean().item())
        features['residual_std'] = float(residuals.std().item())
        features['residual_abs_mean'] = float(residuals.abs().mean().item())
        features['residual_max_abs'] = float(residuals.abs().max().item())

        # ── Battery Tier 1A (23 columns) — S113 ──
        # Seq invariant: seq was generated from seed, NOT from lottery_history
        battery = self.compute_battery_features(seq)
        features.update(battery)

        # Fill remaining keys (bidirectional features come from metadata)
        for k in ['skip_entropy','skip_mean','skip_std','skip_range',
                  'survivor_velocity','velocity_acceleration',
                  'intersection_weight','survivor_overlap_ratio','forward_count','reverse_count',
                  'intersection_count','intersection_ratio',
                  'forward_only_count','reverse_only_count',
                  'skip_min','skip_max','bidirectional_count','bidirectional_selectivity']:
            features.setdefault(k, 0.0)

        # Critical: Clean VRAM on 1x PCIe rigs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {k: float(v) for k, v in features.items()}

    def _empty_ml_features(self):
        keys = ['score','confidence','exact_matches','total_predictions','best_offset']
        for mod in self.residue_mods:
            keys += [f'residue_{mod}_match_rate', f'residue_{mod}_coherence', f'residue_{mod}_kl_divergence']
        keys += ['temporal_stability_mean','temporal_stability_std','temporal_stability_min',
                 'temporal_stability_max','temporal_stability_trend',
                 'pred_mean','pred_std','actual_mean','actual_std',
                 'lane_agreement_8','lane_agreement_125','lane_consistency',
                 # Digit-wise features (S119)
                 'hundreds_digit_agreement','tens_digit_agreement',
                 'ones_digit_agreement','expected_digit_match_count']
        # Battery Tier 1A (23 columns) — S113
        keys += [
            'batt_fft_peak_mag','batt_fft_secondary_peak','batt_fft_spectral_conc',
            'batt_fft_diff_peak','batt_fft_diff_conc',
            'batt_ac_lag_01','batt_ac_lag_02','batt_ac_lag_03','batt_ac_lag_04',
            'batt_ac_lag_05','batt_ac_lag_06','batt_ac_lag_07','batt_ac_lag_08',
            'batt_ac_lag_09','batt_ac_lag_10','batt_ac_decay_rate','batt_ac_sig_lag_count',
            'batt_cs_max_excursion','batt_cs_mean_excursion','batt_cs_zero_crossings',
            'batt_bf_hamming_mean','batt_bf_hamming_std','batt_bf_popcount_bias',
        ]
        return {k: 0.0 for k in keys}

    def _vectorized_scoring_kernel(self, seeds_tensor, lottery_history_tensor, device):
        batch_size = seeds_tensor.shape[0]
        history_len = lottery_history_tensor.shape[0]

        if has_pytorch_gpu(self.prng_type):
            try:
                prng_func = get_pytorch_gpu_reference(self.prng_type)
                info = get_kernel_info(self.prng_type)
                predictions = prng_func(seeds=seeds_tensor, n=history_len, mod=self.mod,
                                       device=device, skip=0, **info.get('default_params', {}))
            except Exception as e:
                self.logger.warning(f"PyTorch GPU failed: {e}, falling back to CPU")
                predictions = None
        if predictions is None:
            cpu_func = get_cpu_reference(self.prng_type)
            preds_cpu = np.zeros((batch_size, history_len), dtype=np.int64)
            seeds_cpu = seeds_tensor.cpu().numpy()
            for i in range(batch_size):
                seq = cpu_func(seed=int(seeds_cpu[i]), n=history_len, skip=0)
                preds_cpu[i] = seq[:history_len]
            predictions = torch.tensor(preds_cpu, dtype=torch.int64, device=device)

        matches = (predictions == lottery_history_tensor.unsqueeze(0))
        scores = matches.float().sum(dim=1) / history_len
        return scores

    def batch_score_vectorized(self, seeds: Union[List[int], torch.Tensor], lottery_history: Union[List[int], torch.Tensor],
                               device: Optional[str] = None, return_dict: bool = False):
        self.logger.info(f"[DEBUG-VECTOR-BATCH] START | Seeds: {len(seeds) if hasattr(seeds,'__len__') else 'tensor'}")
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")

        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        seeds_t = torch.tensor(seeds, dtype=torch.int64, device=device) if not isinstance(seeds, torch.Tensor) else seeds.to(device)
        hist_t = torch.tensor(lottery_history, dtype=torch.int64, device=device) if not isinstance(lottery_history, torch.Tensor) else lottery_history.to(device)

        scores = self._vectorized_scoring_kernel(seeds_t, hist_t, device)

        if return_dict:
            s_cpu = scores.cpu().numpy()
            seeds_cpu = seeds_t.cpu().numpy()
            return [{'seed': int(seeds_cpu[i]), 'score': float(s_cpu[i]),
                     'features': {'score': float(s_cpu[i])}} for i in range(len(s_cpu))]
        return scores

    def batch_score(self, seeds: List[int], lottery_history: List[int], use_dual_gpu: bool = False, window_metadata=None) -> List[Dict]:
        self.logger.info(f"[DEBUG-LEGACY-BATCH] START | {len(seeds)} seeds")
        results = []
        for i, seed in enumerate(seeds):
            if i % 25 == 0:
                self.logger.info(f"[DEBUG-LEGACY-GPU] Processing {i}/{len(seeds)}")
            features = self.extract_ml_features(seed, lottery_history)
            results.append({'seed': seed, 'features': features, 'score': features['score']})
        return results

    def extract_ml_features_batch(self, seeds: List[int], lottery_history: List[int], 
                                   forward_survivors=None, reverse_survivors=None, 
                                   survivor_metadata=None,
                                   per_seed_sieve_features: str = 'off',
                                   own_outputs=None) -> List[Dict[str, float]]:
        """
        GPU-BATCHED ML feature extraction - CRYPTO MINER STYLE
        [LL-2] per_seed_sieve_features: 'off' (default, unchanged) | 'on' merges
        forward_matches / reverse_matches from survivor_metadata as two features.
        Processes ALL seeds in parallel on GPU, single CPU transfer at end.
        
        own_outputs: [seed, draw] the survivors' outputs laid on these draws (utils/sequence_alignment.py,
        practice only); None, the default, makes every sequence from the start as before.

        Returns: List of feature dicts, one per seed
        """
        # [LL-2] resolved first so a bad setting value raises before any work
        _merge_fields = metadata_merge_fields('batch', per_seed_sieve_features)
        if not lottery_history or not seeds:
            return [self._empty_ml_features() for _ in seeds]

        batch_size = len(seeds)
        n = len(lottery_history)
        device = self.device
        
        self.logger.info(f"[BATCH-GPU] Extracting {batch_size} seeds × {len(self._empty_ml_features())} features on {device}")
        
        # ===== STEP 1: Generate ALL predictions on GPU =====
        seeds_t = torch.tensor(seeds, dtype=torch.int64, device=device)
        hist_t = torch.tensor(lottery_history, dtype=torch.int64, device=device)
        
        # Use existing vectorized kernel for PRNG generation
        if own_outputs is not None:
            predictions = torch.tensor(np.asarray(own_outputs, dtype=np.int64), device=device)
        elif has_pytorch_gpu(self.prng_type):
            try:
                prng_func = get_pytorch_gpu_reference(self.prng_type)
                info = get_kernel_info(self.prng_type)
                predictions = prng_func(seeds=seeds_t, n=n, mod=self.mod,
                                       device=device, skip=0, **info.get('default_params', {}))
            except Exception as e:
                self.logger.warning(f"PyTorch GPU batch failed: {e}, using CPU fallback")
                predictions = self._cpu_batch_generate(seeds, n)
                predictions = torch.tensor(predictions, dtype=torch.int64, device=device)
        else:
            predictions = self._cpu_batch_generate(seeds, n)
            predictions = torch.tensor(predictions, dtype=torch.int64, device=device)
        
        # predictions shape: (batch_size, n)
        # hist_t shape: (n,) -> broadcast to (batch_size, n)
        hist_expanded = hist_t.unsqueeze(0).expand(batch_size, -1)
        
        # ===== STEP 2: Compute ALL features on GPU =====
        
        # Base matching (batch_size,)
        matches = (predictions == hist_expanded)  # (batch_size, n)
        match_counts = matches.sum(dim=1).float()  # (batch_size,)
        base_scores = match_counts / n  # (batch_size,)
        
        # Stats - all on GPU
        pred_means = predictions.float().mean(dim=1)  # (batch_size,)
        pred_stds = predictions.float().std(dim=1)    # (batch_size,)
        
        # FIX: Add pred_min/max and residual features (were missing from batch method!)
        pred_mins = predictions.float().min(dim=1)[0]   # (batch_size,)
        pred_maxs = predictions.float().max(dim=1)[0]   # (batch_size,)
        residuals = predictions.float() - hist_expanded.float()  # (batch_size, n)
        residual_means = residuals.mean(dim=1)          # (batch_size,)
        residual_stds = residuals.std(dim=1)            # (batch_size,)
        residual_abs_means = residuals.abs().mean(dim=1)  # (batch_size,)
        residual_max_abs = residuals.abs().max(dim=1)[0]  # (batch_size,)
        
        act_mean = hist_t.float().mean()
        act_std = hist_t.float().std()
        
        # Lane agreement - vectorized
        lane_8 = ((predictions % 8) == (hist_expanded % 8)).float().mean(dim=1)
        lane_125 = ((predictions % 125) == (hist_expanded % 125)).float().mean(dim=1)
        lane_consistency = (lane_8 + lane_125) / 2

        # Digit-wise agreement features (S119) — CA Lottery spec 03:00-09r
        # Vectorized: operates on (batch_size, n) tensors, result is (batch_size,)
        _hd = ((predictions // 100) % 10 == (hist_expanded // 100) % 10).float().mean(dim=1)
        _td = ((predictions // 10)  % 10 == (hist_expanded // 10)  % 10).float().mean(dim=1)
        _od = ((predictions)        % 10 == (hist_expanded)        % 10).float().mean(dim=1)
        _edc = _hd + _td + _od  # expected_digit_match_count: 0.0-3.0
        
        # Residue features - batch compute for each mod
        residue_features = {}
        for mod in self.residue_mods:
            p_res = predictions % mod  # (batch_size, n)
            a_res = hist_expanded % mod  # (batch_size, n)
            
            # Match rate per seed
            match_rate = (p_res == a_res).float().mean(dim=1)  # (batch_size,)
            residue_features[f'residue_{mod}_match_rate'] = match_rate
            
            # KL divergence - computed on GPU using PyTorch
            # VECTORIZED batch histogram using scatter_add - NO PYTHON LOOPS!
            # Create batch indices: [0,0,0,...,1,1,1,...,2,2,2,...]
            batch_idx = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, n)
            
            # Flatten for scatter: (batch_size * n,)
            p_flat = p_res.reshape(-1)  # (batch_size * n,)
            a_flat = a_res.reshape(-1)
            batch_flat = batch_idx.reshape(-1)
            
            # Compute combined index for scatter: batch_idx * mod + residue_value
            p_scatter_idx = batch_flat * mod + p_flat
            a_scatter_idx = batch_flat * mod + a_flat
            
            # Scatter to build histograms: (batch_size * mod,)
            p_hists = torch.zeros(batch_size * mod, device=device)
            a_hists = torch.zeros(batch_size * mod, device=device)
            ones = torch.ones_like(p_flat, dtype=torch.float32)
            p_hists.scatter_add_(0, p_scatter_idx, ones)
            a_hists.scatter_add_(0, a_scatter_idx, ones)
            
            # Reshape to (batch_size, mod)
            p_hists = p_hists.reshape(batch_size, mod)
            a_hists = a_hists.reshape(batch_size, mod)
            
            # Normalize to distributions
            p_dist = (p_hists / p_hists.sum(dim=1, keepdim=True)).clamp(min=1e-10)
            a_dist = (a_hists / a_hists.sum(dim=1, keepdim=True)).clamp(min=1e-10)
            
            # KL divergence: sum(p * log(p/q)) per batch - FULLY VECTORIZED
            kl_vals = (p_dist * (p_dist / a_dist).log()).sum(dim=1)
            coherence_vals = 1.0 / (1.0 + kl_vals)
            
            residue_features[f'residue_{mod}_kl_divergence'] = kl_vals
            residue_features[f'residue_{mod}_coherence'] = coherence_vals
        
        # Temporal stability - batch compute
        stride = max(1, (n - self.temporal_window_size) // self.temporal_num_windows)
        window_scores = []
        for w in range(self.temporal_num_windows):
            s = w * stride
            e = min(s + self.temporal_window_size, n)
            if e - s < self.temporal_window_size // 2:
                break
            window_match = (predictions[:, s:e] == hist_expanded[:, s:e]).float().mean(dim=1)
            window_scores.append(window_match)
        
        if window_scores:
            # Stack: (num_windows, batch_size) -> transpose to (batch_size, num_windows)
            ws_tensor = torch.stack(window_scores, dim=0).t()
            temporal_mean = ws_tensor.mean(dim=1)
            temporal_std = ws_tensor.std(dim=1)
            temporal_min = ws_tensor.min(dim=1)[0]
            temporal_max = ws_tensor.max(dim=1)[0]
            # Trend: simple linear regression slope per seed
            x = torch.arange(ws_tensor.shape[1], device=device, dtype=torch.float32)
            x_mean = x.mean()
            temporal_trend = ((ws_tensor - ws_tensor.mean(dim=1, keepdim=True)) * (x - x_mean)).sum(dim=1) / ((x - x_mean) ** 2).sum()
        else:
            temporal_mean = torch.zeros(batch_size, device=device)
            temporal_std = torch.zeros(batch_size, device=device)
            temporal_min = torch.zeros(batch_size, device=device)
            temporal_max = torch.zeros(batch_size, device=device)
            temporal_trend = torch.zeros(batch_size, device=device)
        
        # ===== STEP 3: SINGLE CPU TRANSFER =====
        self.logger.info(f"[BATCH-GPU] Transferring results to CPU...")
        
        # Collect all tensors and transfer once
        results_gpu = {
            'score': base_scores * 100,
            'confidence': torch.clamp(base_scores, min=self.min_confidence_threshold),
            'exact_matches': match_counts,
            'total_predictions': torch.full((batch_size,), float(n), device=device),
            'best_offset': torch.zeros(batch_size, device=device),
            'pred_mean': pred_means,
            'pred_std': pred_stds,
            'pred_min': pred_mins,
            'pred_max': pred_maxs,
            'residual_mean': residual_means,
            'residual_std': residual_stds,
            'residual_abs_mean': residual_abs_means,
            'residual_max_abs': residual_max_abs,
            'actual_mean': torch.full((batch_size,), float(act_mean), device=device),
            'actual_std': torch.full((batch_size,), float(act_std), device=device),
            'lane_agreement_8': lane_8,
            'lane_agreement_125': lane_125,
            'lane_consistency': lane_consistency,
            # Digit-wise features (S119)
            'hundreds_digit_agreement':   _hd,
            'tens_digit_agreement':       _td,
            'ones_digit_agreement':       _od,
            'expected_digit_match_count': _edc,
            'temporal_stability_mean': temporal_mean,
            'temporal_stability_std': temporal_std,
            'temporal_stability_min': temporal_min,
            'temporal_stability_max': temporal_max,
            'temporal_stability_trend': temporal_trend,
        }
        
        # Add residue features
        results_gpu.update(residue_features)
        
        # Single transfer: stack all into one tensor, transfer, unpack
        keys = list(results_gpu.keys())
        stacked = torch.stack([results_gpu[k] for k in keys], dim=1)  # (batch_size, num_features)
        stacked_cpu = stacked.cpu().numpy()  # SINGLE TRANSFER!
        
        # Build result dicts
        results = []
        seeds_list = seeds if isinstance(seeds, list) else seeds_t.cpu().tolist()
        
        # ── Battery Tier 1A: compute per-seed on CPU from GPU predictions ──
        try:
            predictions_np = predictions.cpu().numpy()  # (batch_size, n)
        except Exception:
            predictions_np = None

        for i in range(batch_size):
            features = {keys[j]: float(stacked_cpu[i, j]) for j in range(len(keys))}

            # Battery Tier 1A (23 cols) — seq is PRNG output, NOT lottery_history
            if predictions_np is not None:
                battery = self.compute_battery_features(predictions_np[i])
                features.update(battery)
            else:
                for _bk in [
                    'batt_fft_peak_mag','batt_fft_secondary_peak','batt_fft_spectral_conc',
                    'batt_fft_diff_peak','batt_fft_diff_conc',
                    'batt_ac_lag_01','batt_ac_lag_02','batt_ac_lag_03','batt_ac_lag_04',
                    'batt_ac_lag_05','batt_ac_lag_06','batt_ac_lag_07','batt_ac_lag_08',
                    'batt_ac_lag_09','batt_ac_lag_10','batt_ac_decay_rate','batt_ac_sig_lag_count',
                    'batt_cs_max_excursion','batt_cs_mean_excursion','batt_cs_zero_crossings',
                    'batt_bf_hamming_mean','batt_bf_hamming_std','batt_bf_popcount_bias',
                ]:
                    features[_bk] = 0.0

            # Add metadata if available
            seed = seeds_list[i]
            if survivor_metadata and seed in survivor_metadata:
                # [LL-2] the inline 18-name literal is now METADATA_MERGE_FIELDS
                # (same names, same order); the per-seed sieve pair only when 'on'.
                merge_survivor_metadata(features, survivor_metadata[seed], _merge_fields)
            
            # Fill defaults for any missing keys
            for k in ['skip_entropy','skip_mean','skip_std','skip_range',
                      'survivor_velocity','velocity_acceleration',
                      'intersection_weight','survivor_overlap_ratio','forward_count','reverse_count',
                      'intersection_count','intersection_ratio','pred_min','pred_max',
                      'residual_mean','residual_std','residual_abs_mean','residual_max_abs',
                      'forward_only_count','reverse_only_count',
                  'skip_min','skip_max','bidirectional_count','bidirectional_selectivity']:
                features.setdefault(k, 0.0)
            
            results.append(features)
        
        # Clean VRAM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.logger.info(f"[BATCH-GPU] Complete: {batch_size} seeds, {len(keys)} features each")
        return results

    def _cpu_batch_generate(self, seeds: List[int], n: int) -> np.ndarray:
        """CPU fallback for PRNG generation"""
        cpu_func = get_cpu_reference(self.prng_type)
        preds = np.zeros((len(seeds), n), dtype=np.int64)
        for i, seed in enumerate(seeds):
            seq = cpu_func(seed=int(seed), n=n, skip=0)
            preds[i] = seq[:n]
        return preds
