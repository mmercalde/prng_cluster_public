"""
miner/range_miner_worker.py
===========================
S172 RANGE-MINER Phase 3 — per-GPU worker daemon (rev-4; rev-3 Team Beta APPROVED,
rev-4 adds the Phase-4-driven Stage-0 dataset_sha256 patch to ResidueResolver —
pending Beta re-review).

Spec: docs/PROPOSAL_S172_RANGE_MINER_v1_4_4.md (frozen at 1f6c0c5) §5.3, §5.4,
§6.8, §11, §12.4.  Fix brief: docs/S172_PHASE3_FIX_BRIEF.md.
Team Alpha implementation. Do not commit/push from the sandbox.

rev-3 addresses Team Beta's five release-blockers:
  B1  Per-assignment residue window resolution keyed by dataset CONTENT identity
      (not a stale process-lifetime `self.draws`).
  B2  Real atomic spool transport with a byte-exact schema, size-based (not
      count-based) inline/spool selection under the frame cap.
  B3  Exception-safe FULL GPU cleanup (try/finally) after every sub-stripe.
  B4  Real non-Java hybrid builders (Route B) for all 6 covered families, with
      variant-aware handshake capability advertisement + a STOP condition.
  B5  Blocking tests for every dangerous path (in the harness).

TERMINOLOGY (WINDOW-ANCHOR BRIEF I) — the kernels' trailing `int32 offset`
argument carries `generator_phase`: the DEVICE-side count of generator-state
advances before the first comparison. It is NOT the residue window's start
index. That is `window_anchor`, it lives on the HOST in `load_residue_window`,
and it reaches no kernel argument on any variant. The kernel parameter is still
spelled `offset` below because the kernel ABI is frozen byte-for-byte and these
are verbatim signature transcriptions; "NO phase arg" marks a variant that
cannot carry a generator_phase at all.

AUDITED ABIs — every hybrid kernel signature below was read from the LIVE
`prng_registry.py` (kernel_source strings), NOT extrapolated:

  Forward-hybrid common 13-element prefix (all families):
    seeds, residues, survivors, match_rates, skip_sequences, strategy_ids,
    survivor_count, int32(n_seeds), int32(k), strategy_max_misses,
    strategy_tolerances, int32(n_strategies), float32(threshold)
  Family-specific FORWARD tails (verified):
    java_lcg_hybrid     : uint64 a, uint64 c                       -> 15, NO phase arg
    lcg32_hybrid        : uint32 a, uint32 c, uint32 m, int32 off  -> 17
    minstd_hybrid       : uint32 a, uint32 m_val                   -> 15, NO phase arg
    pcg32_hybrid        : uint64 increment, int32 offset           -> 15
    xorshift32_hybrid   : int32 shift_a, shift_b, shift_c          -> 16, NO phase arg
    xorshift128_hybrid  : int32 dummy1, dummy2, dummy3             -> 16, NO phase arg
  REVERSE hybrids (ALL families identical — constants hardcoded in-kernel):
    <13-prefix>, int32(offset)                                     -> 14
  CONSTANT-skip ABIs (11-element `_constant_prefix`, then the family tail, then
  the trailing int32 that carries generator_phase). Counted from the builders
  below and cross-checked against prng_registry.py — these arities CORRECT
  v1.1 §3, which claims "13 (lcg32: 16)" for all six forward-constant variants
  and is wrong for five of them (Brief I §0 C-1):
    pcg32       : uint64 increment                     + int32 -> 13  (:466)
    java_lcg    : uint64 a, uint64 c                   + int32 -> 14  (:959)
    minstd      : uint32 a, uint32 m_val               + int32 -> 14  (:1086)
    lcg32       : uint32 a, uint32 c, uint32 m         + int32 -> 15  (:518)
    xorshift32  : int32 shift_a, shift_b, shift_c      + int32 -> 15  (:409)
    xorshift128 : int32 dummy1, dummy2, dummy3         + int32 -> 15  (:1219)
  REVERSE constant (ALL six identical — generator params hardcoded in-kernel):
    <11-prefix>, int32(offset)                                     -> 12
  seed_type is uint64 ONLY for java_lcg; the other five are uint32 (read from
  each family's registry config — never assumed).

Constant kernels reproduce sieve_gpu_worker.py:208-306 (Beta-approved rev-1).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import os
import signal
import socket
import struct
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from miner.range_miner_protocol import (
    DEFAULT_MINER_PORT,
    HEADER_SIZE,
    MAX_FRAME_BYTES,
    MinerBaseMessage,
    MinerHeartbeatMessage,
    MinerShutdownMessage,
    MinerStatusMessage,
    RegisterMessage,
    StripeAssignMessage,
    StripeCompleteMessage,
    StripeErrorMessage,
    SubStripeResultMessage,
    BoundaryAckMessage,
    from_dict,
    message_to_bytes,
)

logger = logging.getLogger(__name__)

# ===========================================================================
# Family coverage (base-family level — §5.3, brief "Counts" box)
# ===========================================================================
COVERED_FAMILIES = frozenset(
    {"java_lcg", "lcg32", "minstd", "pcg32", "xorshift128", "xorshift32"}
)
# UNCOVERED: registered but no kernel-arg builder -> NotImplementedError at dispatch.
UNCOVERED_FAMILIES = frozenset(
    {"mt19937", "philox4x32", "sfc64", "xorshift64", "xoshiro256pp"}
)

_VARIANT_SUFFIXES = ("_hybrid_reverse", "_hybrid", "_reverse")

# B4 (Beta clarification 3): advertise EXACT concrete variants, validated against
# BOTH KERNEL_REGISTRY and a working builder branch — NOT a base x 4-suffix
# cross-product (which re-creates the over-claiming defect).
SUPPORTED_VARIANTS: Dict[str, frozenset] = {
    base: frozenset(
        {base, f"{base}_reverse", f"{base}_hybrid", f"{base}_hybrid_reverse"}
    )
    for base in COVERED_FAMILIES
}


# ===========================================================================
# WINDOW-ANCHOR BRIEF I §2.1(c) — per-variant generator-phase capability matrix
# ===========================================================================
# `generator_phase` is the DEVICE-side generator pre-advance. It is delivered
# through the trailing int32 the kernel calls `offset`, on every variant whose
# ABI has one. Four forward hybrids have NO such argument, so a nonzero phase is
# not merely unused there — it is undeliverable, and pretending otherwise would
# silently run a different experiment than the one requested.
#
# ENUMERATED DELIBERATELY, NEVER COMPUTED FROM A SUFFIX RULE. The set is
# irregular: `lcg32_hybrid` and `pcg32_hybrid` carry a phase argument while the
# other four forward hybrids do not. Any rule that reproduces this membership
# today would mis-generalize the moment ABI-v2 lands (DEP-ABI-V2, recorded and
# NOT built). Verified against the live builders above and the kernel signatures
# in prng_registry.py.
PHASE_CAPABLE_VARIANTS: frozenset = frozenset({
    # forward constant — all 6 families, trailing int32
    "java_lcg", "lcg32", "minstd", "pcg32", "xorshift32", "xorshift128",
    # reverse constant — all 6, params hardcoded in-kernel, trailing int32
    "java_lcg_reverse", "lcg32_reverse", "minstd_reverse",
    "pcg32_reverse", "xorshift32_reverse", "xorshift128_reverse",
    # the two phase-capable forward hybrids
    "lcg32_hybrid",            # inline int32, position 17 of 17
    "pcg32_hybrid",            # trailing int32, position 15 of 15
    # reverse hybrid — all 6, trailing int32
    "java_lcg_hybrid_reverse", "lcg32_hybrid_reverse", "minstd_hybrid_reverse",
    "pcg32_hybrid_reverse", "xorshift32_hybrid_reverse", "xorshift128_hybrid_reverse",
})

# The four covered variants with NO phase input. Stated as data rather than
# derived as a complement, so a variant added to neither set is a loud KeyError
# in the consistency check below instead of a silent demotion.
PHASE_INCAPABLE_VARIANTS: frozenset = frozenset({
    "java_lcg_hybrid", "minstd_hybrid", "xorshift32_hybrid", "xorshift128_hybrid",
})

# Expected kernel-arg ARITY per concrete variant, measured from the builders and
# cross-checked against prng_registry.py kernel signatures. Consumed by G-CAP-1.
#
# NOTE — this table corrects the design of record. PROPOSAL_WINDOW_ANCHOR_
# GENERATOR_PHASE_SEPARATION_v1_1.md §3 states "forward constant, all 6 families
# | 13 (lcg32: 16)". That is wrong for five of the six: the forward-constant
# arity is 11 (_constant_prefix) + the family tail + 1 (trailing int32), and the
# family tails differ in length. Brief I §0 C-1 carries the correction.
EXPECTED_KERNEL_ARITY: Dict[str, int] = {
    # forward constant: 11 + family tail + 1
    "java_lcg": 14, "lcg32": 15, "minstd": 14,
    "pcg32": 13, "xorshift32": 15, "xorshift128": 15,
    # reverse constant: 11 + 1 (no family tail — constants live in the kernel)
    "java_lcg_reverse": 12, "lcg32_reverse": 12, "minstd_reverse": 12,
    "pcg32_reverse": 12, "xorshift32_reverse": 12, "xorshift128_reverse": 12,
    # forward hybrid: 13 + family tail (+1 where a phase arg exists)
    "java_lcg_hybrid": 15, "lcg32_hybrid": 17, "minstd_hybrid": 15,
    "pcg32_hybrid": 15, "xorshift32_hybrid": 16, "xorshift128_hybrid": 16,
    # reverse hybrid: 13 + 1
    "java_lcg_hybrid_reverse": 14, "lcg32_hybrid_reverse": 14,
    "minstd_hybrid_reverse": 14, "pcg32_hybrid_reverse": 14,
    "xorshift32_hybrid_reverse": 14, "xorshift128_hybrid_reverse": 14,
}

# Structural consistency, asserted at import: the two capability sets partition
# exactly the 24 covered variants, and the arity table covers the same 24.
_ALL_COVERED_VARIANTS: frozenset = frozenset(
    v for vs in SUPPORTED_VARIANTS.values() for v in vs
)
assert PHASE_CAPABLE_VARIANTS | PHASE_INCAPABLE_VARIANTS == _ALL_COVERED_VARIANTS, (
    "phase capability sets do not partition the covered variants"
)
assert not (PHASE_CAPABLE_VARIANTS & PHASE_INCAPABLE_VARIANTS), (
    "a variant is declared both phase-capable and phase-incapable"
)
assert frozenset(EXPECTED_KERNEL_ARITY) == _ALL_COVERED_VARIANTS, (
    "EXPECTED_KERNEL_ARITY does not cover exactly the 24 covered variants"
)


def base_family(family_name: str) -> str:
    """Map a resolved variant name to its base family (longest suffix first)."""
    for suffix in _VARIANT_SUFFIXES:
        if family_name.endswith(suffix):
            return family_name[: -len(suffix)]
    return family_name


def is_hybrid_family(family_name: str) -> bool:
    return "_hybrid" in family_name


def is_reverse_family(family_name: str) -> bool:
    return family_name.endswith("_reverse")


# ===========================================================================
# Declarative kernel-arg elements
# ===========================================================================

@dataclass(frozen=True)
class BufferArg:
    name: str
    dtype: str  # 'uint32' | 'uint64' | 'float32' | 'int32' | 'uint8'


@dataclass(frozen=True)
class ScalarArg:
    value: Union[int, float]
    dtype: str  # 'int32' | 'uint32' | 'uint64' | 'float32'


KernelArg = Union[BufferArg, ScalarArg]


@dataclass
class BuildContext:
    family_name: str
    hybrid: bool
    reverse: bool
    seed_dtype: str           # 'uint32' | 'uint64' (from kernel config seed_type)
    n_seeds: int
    k: int
    skip_min: int
    skip_max: int
    threshold: float
    generator_phase: int
    params: Dict[str, Any]
    n_strategies: int = 0
    hybrid_threshold: float = 0.0


# ---------------------------------------------------------------------------
# Shared arg fragments
# ---------------------------------------------------------------------------

def _constant_prefix(ctx: BuildContext) -> List[KernelArg]:
    """Constant-skip prefix — sieve_gpu_worker.py:210-216 (+ :200-203 dtypes)."""
    return [
        BufferArg("seeds", ctx.seed_dtype),
        BufferArg("residues", "uint32"),
        BufferArg("survivors", ctx.seed_dtype),
        BufferArg("match_rates", "float32"),
        BufferArg("best_skips", "uint8"),
        BufferArg("survivor_count", "uint32"),
        ScalarArg(ctx.n_seeds, "int32"),
        ScalarArg(ctx.k, "int32"),
        ScalarArg(ctx.skip_min, "int32"),
        ScalarArg(ctx.skip_max, "int32"),
        ScalarArg(ctx.threshold, "float32"),
    ]


def _hybrid_prefix(ctx: BuildContext) -> List[KernelArg]:
    """Forward/reverse hybrid common 13-element prefix (AUDITED, all families)."""
    return [
        BufferArg("seeds", ctx.seed_dtype),
        BufferArg("residues", "uint32"),
        BufferArg("survivors", ctx.seed_dtype),
        BufferArg("match_rates", "float32"),
        BufferArg("skip_sequences", "uint32"),
        BufferArg("strategy_ids", "uint32"),
        BufferArg("survivor_count", "uint32"),
        ScalarArg(ctx.n_seeds, "int32"),
        ScalarArg(ctx.k, "int32"),
        BufferArg("strategy_max_misses", "int32"),
        BufferArg("strategy_tolerances", "int32"),
        ScalarArg(ctx.n_strategies, "int32"),
        ScalarArg(ctx.hybrid_threshold, "float32"),
    ]


def _generator_phase_tail(ctx: BuildContext) -> List[KernelArg]:
    """The trailing int32 the KERNEL calls `offset` and this design calls
    `generator_phase` — UNCHANGED position, UNCHANGED dtype.

    [WINDOW-ANCHOR BRIEF I §2.1(b)] The kernel ABI is frozen byte-for-byte for
    all 44 registry entries; only the host-side NAME of the value moved. This
    tail carries the device-side generator pre-advance and never the residue
    window's start index — that is `window_anchor`, which lives on the host and
    reaches no kernel argument at all."""
    return [ScalarArg(ctx.generator_phase, "int32")]


def _reverse_hybrid_tail(ctx: BuildContext) -> List[KernelArg]:
    """ALL reverse hybrids: 13-prefix + int32(generator_phase) = 14 args
    (constants hardcoded in-kernel). Same frozen slot as _generator_phase_tail."""
    return [ScalarArg(ctx.generator_phase, "int32")]


# ---------------------------------------------------------------------------
# Per-family builders — 4 variants each (constant, _reverse, _hybrid,
# _hybrid_reverse). NOTE: forward and reverse CONSTANT kernels do NOT share arg
# layout — every fixed-skip reverse kernel hardcodes its generator params in the
# kernel body, so the reverse-constant ABI is `_constant_prefix + int32(offset)`
# = 12 args with NO family tail (registry-verified, same pattern as the reverse
# hybrids). Only the FORWARD constant branch carries the family-specific tail.
# ---------------------------------------------------------------------------

def build_java_lcg(ctx: BuildContext) -> List[KernelArg]:
    if ctx.hybrid:
        args = _hybrid_prefix(ctx)
        if ctx.reverse:
            return args + _reverse_hybrid_tail(ctx)            # 14
        # forward: uint64 a, c — ABI-critical, NO offset (:1007)
        return args + [
            ScalarArg(ctx.params.get("a", 25214903917), "uint64"),
            ScalarArg(ctx.params.get("c", 11), "uint64"),
        ]                                                       # 15
    if ctx.reverse:
        # java_lcg_reverse_sieve: params hardcoded in-kernel -> 12 args (verified)
        return _constant_prefix(ctx) + _generator_phase_tail(ctx)
    # forward constant: uint64 a, c + generator_phase
    return (
        _constant_prefix(ctx)
        + [
            ScalarArg(ctx.params.get("a", 25214903917), "uint64"),
            ScalarArg(ctx.params.get("c", 11), "uint64"),
        ]
        + _generator_phase_tail(ctx)
    )


def build_lcg32(ctx: BuildContext) -> List[KernelArg]:
    if ctx.hybrid:
        args = _hybrid_prefix(ctx)
        if ctx.reverse:
            return args + _reverse_hybrid_tail(ctx)            # 14
        # forward: uint32 a, c, m AND trailing int32 offset (:2191) -> 17
        return args + [
            ScalarArg(ctx.params.get("a", 1664525), "uint32"),
            ScalarArg(ctx.params.get("c", 1013904223), "uint32"),
            ScalarArg(ctx.params.get("m", 0xFFFFFFFF), "uint32"),
            ScalarArg(ctx.generator_phase, "int32"),
        ]
    if ctx.reverse:
        # lcg32_reverse_sieve: a,c,m hardcoded in-kernel -> 12 args (verified)
        return _constant_prefix(ctx) + _generator_phase_tail(ctx)
    # forward constant: uint32 a, c, m + generator_phase
    return (
        _constant_prefix(ctx)
        + [
            ScalarArg(ctx.params.get("a", 1664525), "uint32"),
            ScalarArg(ctx.params.get("c", 1013904223), "uint32"),
            ScalarArg(ctx.params.get("m", 0xFFFFFFFF), "uint32"),
        ]
        + _generator_phase_tail(ctx)
    )


def build_minstd(ctx: BuildContext) -> List[KernelArg]:
    if ctx.hybrid:
        args = _hybrid_prefix(ctx)
        if ctx.reverse:
            return args + _reverse_hybrid_tail(ctx)            # 14
        # forward: uint32 a, m_val — NO offset (:1138) -> 15
        return args + [
            ScalarArg(ctx.params.get("a", 48271), "uint32"),
            ScalarArg(ctx.params.get("m", 2147483647), "uint32"),
        ]
    if ctx.reverse:
        # minstd_reverse_sieve: a,m hardcoded in-kernel -> 12 args (verified)
        return _constant_prefix(ctx) + _generator_phase_tail(ctx)
    # forward constant: uint32 a, m + generator_phase
    return (
        _constant_prefix(ctx)
        + [
            ScalarArg(ctx.params.get("a", 48271), "uint32"),
            ScalarArg(ctx.params.get("m", 2147483647), "uint32"),
        ]
        + _generator_phase_tail(ctx)
    )


def build_pcg32(ctx: BuildContext) -> List[KernelArg]:
    if ctx.hybrid:
        args = _hybrid_prefix(ctx)
        if ctx.reverse:
            return args + _reverse_hybrid_tail(ctx)            # 14
        # forward: uint64 increment, int32 offset (:2095) -> 15
        return args + [
            ScalarArg(ctx.params.get("increment", 1442695040888963407), "uint64"),
            ScalarArg(ctx.generator_phase, "int32"),
        ]
    if ctx.reverse:
        # pcg32_reverse_sieve: increment hardcoded in-kernel -> 12 args (verified)
        return _constant_prefix(ctx) + _generator_phase_tail(ctx)
    # forward constant: uint64 increment + generator_phase
    return (
        _constant_prefix(ctx)
        + [ScalarArg(ctx.params.get("increment", 1442695040888963407), "uint64")]
        + _generator_phase_tail(ctx)
    )


def build_xorshift32(ctx: BuildContext) -> List[KernelArg]:
    if ctx.hybrid:
        args = _hybrid_prefix(ctx)
        if ctx.reverse:
            return args + _reverse_hybrid_tail(ctx)            # 14
        # forward: int32 shift_a, b, c — NO offset (:864) -> 16
        return args + [
            ScalarArg(ctx.params.get("shift_a", 13), "int32"),
            ScalarArg(ctx.params.get("shift_b", 17), "int32"),
            ScalarArg(ctx.params.get("shift_c", 5), "int32"),
        ]
    if ctx.reverse:
        # xorshift32_reverse_sieve: shifts hardcoded in-kernel -> 12 args (verified)
        return _constant_prefix(ctx) + _generator_phase_tail(ctx)
    # forward constant: int32 shift_a, b, c + generator_phase
    return (
        _constant_prefix(ctx)
        + [
            ScalarArg(ctx.params.get("shift_a", 13), "int32"),
            ScalarArg(ctx.params.get("shift_b", 17), "int32"),
            ScalarArg(ctx.params.get("shift_c", 5), "int32"),
        ]
        + _generator_phase_tail(ctx)
    )


def build_xorshift128(ctx: BuildContext) -> List[KernelArg]:
    if ctx.hybrid:
        args = _hybrid_prefix(ctx)
        if ctx.reverse:
            return args + _reverse_hybrid_tail(ctx)            # 14
        # forward: int32 dummy1, dummy2, dummy3 — NO offset (:1276) -> 16
        return args + [
            ScalarArg(0, "int32"), ScalarArg(0, "int32"), ScalarArg(0, "int32"),
        ]
    if ctx.reverse:
        # xorshift128_reverse_sieve: dummies hardcoded in-kernel -> 12 args (verified)
        return _constant_prefix(ctx) + _generator_phase_tail(ctx)
    # forward constant: int32 dummy1, dummy2, dummy3 + generator_phase
    return (
        _constant_prefix(ctx)
        + [ScalarArg(0, "int32"), ScalarArg(0, "int32"), ScalarArg(0, "int32")]
        + _generator_phase_tail(ctx)
    )


kernel_args_builders: Dict[str, Callable[[BuildContext], List[KernelArg]]] = {
    "java_lcg": build_java_lcg,
    "lcg32": build_lcg32,
    "minstd": build_minstd,
    "pcg32": build_pcg32,
    "xorshift128": build_xorshift128,
    "xorshift32": build_xorshift32,
}


def resolve_builder(family_name: str) -> Callable[[BuildContext], List[KernelArg]]:
    """Look up the builder by base family. Uncovered families raise
    NotImplementedError (naming the family) BEFORE any GPU work (§11.I)."""
    base = base_family(family_name)
    builder = kernel_args_builders.get(base)
    if builder is None:
        raise NotImplementedError(
            f"S172: no kernel-args builder for base family {base!r} "
            f"(requested family_name={family_name!r}). Registered but UNCOVERED — "
            f"no kernel launched. Covered: {sorted(COVERED_FAMILIES)}."
        )
    return builder


# ---------------------------------------------------------------------------
# Materialization — apply EXACTLY the tagged dtype at launch time
# ---------------------------------------------------------------------------

_SCALAR_WRAPPERS: Dict[str, Callable[[Any, Union[int, float]], Any]] = {
    "int32": lambda xp, v: xp.int32(v),
    "uint32": lambda xp, v: xp.uint32(v),
    "uint64": lambda xp, v: xp.uint64(v),
    "float32": lambda xp, v: xp.float32(v),
}


def materialize_kernel_args(
    arg_list: List[KernelArg], buffers: Dict[str, Any], xp: Any
) -> Tuple[Any, ...]:
    out: List[Any] = []
    for a in arg_list:
        if isinstance(a, BufferArg):
            try:
                out.append(buffers[a.name])
            except KeyError:
                raise KeyError(f"missing buffer {a.name!r} for kernel arg list")
        elif isinstance(a, ScalarArg):
            wrap = _SCALAR_WRAPPERS.get(a.dtype)
            if wrap is None:
                raise ValueError(f"unknown scalar dtype {a.dtype!r}")
            out.append(wrap(xp, a.value))
        else:  # pragma: no cover — defensive
            raise TypeError(f"unexpected kernel arg element: {a!r}")
    return tuple(out)


# ===========================================================================
# B4 — variant-aware capability advertisement + STOP condition
# ===========================================================================

class VariantStopCondition(Exception):
    """Beta-mandated STOP: a declared variant is unusable/incomplete. Carries a
    proposed Route-A erratum rather than silently narrowing capability."""


class GeneratorPhaseUnsupportedError(Exception):
    """[WINDOW-ANCHOR BRIEF I §2.1(d)] A nonzero `generator_phase` was requested
    on a variant whose kernel ABI has no phase argument.

    DELIBERATELY NOT `VariantStopCondition`. That exception means *the variant
    itself is broken* — absent from KERNEL_REGISTRY, malformed, or missing a
    builder — and its remedy is a Route-A erratum from Beta. Here the variant is
    healthy and correctly registered; the REQUEST is unsatisfiable. Reusing the
    type would (i) prescribe the wrong remedy, and (ii) make G-CAP-2 and G-CAP-3
    indistinguishable by exception type, since G-CAP-2 asserts
    VariantStopCondition for uncovered variants.

    DELIBERATELY NOT a `ResidueError` either: nothing about the residue window is
    at fault. It is instead wired explicitly into the worker's non-retryable
    tuple, because the default classification is retryable and a capability
    mismatch is deterministic — retrying it on another worker fails identically
    while burning the one certified hybrid retry."""


def _validate_variant(variant: str, registry: Dict[str, Any]) -> None:
    """A concrete variant is valid iff it exists in KERNEL_REGISTRY with a
    kernel_name + kernel_source AND its base family has a working builder branch.
    Any failure raises VariantStopCondition (do NOT silently drop the variant)."""
    cfg = registry.get(variant)
    if cfg is None:
        raise VariantStopCondition(
            f"STOP: variant {variant!r} absent from KERNEL_REGISTRY. Propose a "
            f"Route-A erratum for this variant (Beta owns the ruling)."
        )
    if not cfg.get("kernel_name") or not cfg.get("kernel_source"):
        raise VariantStopCondition(
            f"STOP: variant {variant!r} malformed (missing kernel_name/"
            f"kernel_source). Propose a Route-A erratum."
        )
    base = base_family(variant)
    if base not in kernel_args_builders:
        raise VariantStopCondition(
            f"STOP: variant {variant!r} has no builder branch for base {base!r}."
        )


def assert_generator_phase_supported(variant: str, generator_phase: int) -> None:
    """Fail loud if `generator_phase` cannot be delivered to `variant`'s kernel.

    [WINDOW-ANCHOR BRIEF I §2.1(d)] Sits on the same seam as `resolve_builder`
    and `_validate_variant`: called BEFORE the lazy cupy import, before kernel
    compilation, before device acquisition and before any allocation. It RAISES;
    it never clamps to 0, because a clamp would run a different experiment than
    the one requested and record it as the requested one.

    Phase 0 is always deliverable — it is the ABI-frozen v1 pin, and on a variant
    with no phase argument it is also the only physically truthful value."""
    phase = int(generator_phase)
    if phase == 0:
        return
    if variant in PHASE_CAPABLE_VARIANTS:
        return
    incapable = variant in PHASE_INCAPABLE_VARIANTS
    raise GeneratorPhaseUnsupportedError(
        f"generator_phase={phase} requested for variant {variant!r}, which has "
        f"NO generator-phase argument in its kernel ABI"
        + (" (one of the four no-phase forward hybrids: "
           f"{sorted(PHASE_INCAPABLE_VARIANTS)})" if incapable
           else " (variant is not in the phase-capable set)")
        + ". The value cannot be delivered to the device, and it is NOT emulated "
          "by altering the window_anchor, the skip range, the seed or the residue "
          "slice — those are different quantities. Independent phase on these "
          "variants is recorded as DEP-ABI-V2 and is NOT built. No kernel was "
          "launched."
    )


# The v1 release pin. `generator_phase` is carried explicitly everywhere so the
# phase that ran is RECORDED rather than inferred, and in v1 the only permitted
# value is 0. Not an Optuna dimension, not WATCHER-registered. Raising this is
# DEP-ABI-V2 and is a ruling, not an edit.
GENERATOR_PHASE_V1_PIN = 0


def assert_generator_phase_permitted(variant: str, generator_phase: int) -> None:
    """v1 POLICY pin at the worker execution seam. Runs AFTER
    `assert_generator_phase_supported` — see GeneratorPhaseNotPermittedError for
    why the order is load-bearing.

    This is the worker-side half of a two-layer pin; the coordinator enforces the
    same value at its public assign-payload validation. Both layers exist because
    the seams have different reach: the coordinator's covers everything that goes
    out as an assignment, the worker's covers anything that arrives by any route."""
    phase = int(generator_phase)
    if phase != GENERATOR_PHASE_V1_PIN:
        raise GeneratorPhaseNotPermittedError(
            f"generator_phase={phase} refused for variant {variant!r}: v1 pins the "
            f"device-side generator phase to exactly {GENERATOR_PHASE_V1_PIN}. This "
            f"variant's kernel ABI CAN carry a phase — capability is not the "
            f"objection — but v1 policy permits only the pinned value on the "
            f"production path. Nonzero phase is reachable in-process through the "
            f"builder for arg-capture testing (AC1/G-SEP-2); it is not reachable "
            f"through an assignment. Independent nonzero phase is DEP-ABI-V2: "
            f"recorded, NOT built.")


def supported_variants() -> List[str]:
    """Sorted union of successfully VALIDATED concrete variants. Raises
    VariantStopCondition if any declared variant is unusable — it must not
    silently disappear from the handshake (Beta clarification 3)."""
    from prng_registry import KERNEL_REGISTRY  # CPU-safe import (no cupy at top)
    out: set = set()
    for base, variants in SUPPORTED_VARIANTS.items():
        for v in variants:
            _validate_variant(v, KERNEL_REGISTRY)
            out.add(v)
    return sorted(out)


# ===========================================================================
# Per-family VRAM caps (§12.4, TB Q2)
# ===========================================================================

@dataclass(frozen=True)
class VramCaps:
    """Constant + (tighter) hybrid seed caps, per backend. Spec §7 default_params.
    NOTE: the two *_hybrid caps are NOT yet in the WATCHER manifest (v1.8.0);
    Phase 4 (coordinator) / Phase 7 (WATCHER soak) MUST wire them. Until then the
    daemon sources them from argparse defaults."""
    amd: int = 2_000_000
    nvidia: int = 5_000_000
    amd_hybrid: int = 1_000_000
    nvidia_hybrid: int = 2_500_000


def select_seed_cap(backend: str, family_name: str, caps: VramCaps) -> int:
    """Hybrid phase uses the tighter cap (extra skip_sequences_gpu alloc)."""
    hybrid = is_hybrid_family(family_name)
    if backend == "rocm":
        return caps.amd_hybrid if hybrid else caps.amd
    if backend == "cuda":
        return caps.nvidia_hybrid if hybrid else caps.nvidia
    raise ValueError(f"unknown backend {backend!r} (expected 'rocm' | 'cuda')")


# ===========================================================================
# Sub-stripe partitioning
# ===========================================================================

@dataclass(frozen=True)
class SubStripe:
    sub_index: int
    seed_start: int
    seed_count: int


def partition_stripe(seed_start: int, seed_count: int, cap: int) -> List[SubStripe]:
    if cap <= 0:
        raise ValueError(f"cap must be positive, got {cap}")
    if seed_count < 0:
        raise ValueError(f"seed_count must be non-negative, got {seed_count}")
    subs: List[SubStripe] = []
    n = (seed_count + cap - 1) // cap
    for i in range(n):
        start = seed_start + i * cap
        count = min(cap, seed_start + seed_count - start)
        subs.append(SubStripe(sub_index=i, seed_start=start, seed_count=count))
    return subs


# ===========================================================================
# B1 — per-assignment residue window resolution (content-identity keyed)
# ===========================================================================

class GeneratorPhaseNotPermittedError(Exception):
    """[WINDOW-ANCHOR BRIEF I — v1 POLICY PIN, TB ruling 2026-08-21] A
    `generator_phase` other than the v1 pin reached the worker execution seam.

    DISTINCT FROM `GeneratorPhaseUnsupportedError`, and the distinction is
    load-bearing, not cosmetic:

        capability  — CAN this variant's kernel ABI carry a phase at all?
                      A property of the ABI. Answered by PHASE_CAPABLE_VARIANTS.
        policy      — DOES v1 permit a nonzero value on the production path?
                      A property of the release. Answered by GENERATOR_PHASE_V1_PIN.

    A variant can be fully phase-capable and still refused here. The two guards
    are ORDERED capability-then-policy at the seam so each is exercised by its own
    gate: a nonzero phase on `java_lcg_hybrid` stops at capability (G-CAP-3), and a
    nonzero phase on `lcg32_hybrid` clears capability and stops here (G-SEP-3). If
    policy ran first it would reject nonzero on EVERY variant, G-CAP-3 would go
    green without the capability guard ever executing, and the gate would be
    passing on a fact it does not check."""


class ResidueError(Exception):
    """Base for non-retryable residue-window failures -> stripe_error(retryable=False)."""


class ResidueResolutionError(ResidueError):
    """Payload lacks the fields to resolve the window (and no residue reference)."""


class ResidueVerificationError(ResidueError):
    """Loaded residues do not match the coordinator-provided residue_sha256."""


class DatasetProvisioningError(ResidueError):
    """The dataset this stripe needs is absent or unreadable ON THIS NODE.

    [S172 Phase 6-P0.5 — Beta, P0 ruling §3 correction]

    A missing dataset is **not** semantically a residue error, and it must not be
    flattened into an undifferentiated `ResidueError`: that would preserve the
    control flow at the cost of the operational category, leaving "this node was
    never provisioned" indistinguishable from "these residues do not verify".
    The two have different operators, different causes and different fixes.

    It nonetheless subclasses `ResidueError` because the coordinator's failure
    matrix routes the residue hierarchy to `stripe_error(retryable=False)`, and a
    provisioning fault is genuinely non-retryable — retrying a stripe against a
    node that has no dataset produces the same failure more slowly. So: keep the
    control flow, keep the category.

    Two obligations wherever this is raised, both from the ruling:
      * **chain the original exception** (`raise … from exc`) — the underlying
        `FileNotFoundError`/`OSError` is the evidence and must not be discarded;
      * name the **absolute path and the node** — the failure is per-node by
        nature, and a message that omits which node it happened on is not
        actionable on a three-rig fleet.

    Before P0.5 this surfaced as a bare `FileNotFoundError` from `_sha256_file`,
    raised mid-run, unclassified, two layers deep inside a worker. The
    fail-before-dispatch fleet check in `miner/dataset_authority.py` is what
    should normally prevent this from ever being reached; this class is the
    backstop for the case that slips past it.
    """


def sha256_residues(residues: List[int]) -> str:
    """Canonical residue-sequence fingerprint (contract for coordinator-supplied
    `residue_sha256`): sha256 over compact JSON of the int list."""
    body = json.dumps([int(x) for x in residues], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _node_identity() -> str:
    """This worker's node name, for per-node failure messages.

    `socket.gethostname()` deliberately: CT100 is created with the rig's
    canonical hostname so that the hostname IS the coordinator identity
    (`docs/S172_INFRASTRUCTURE_INTERFACE_v1_0.md`).
    """
    try:
        return socket.gethostname()
    except Exception:                                     # pragma: no cover
        return "<unknown-host>"


def _dataset_absent(path: str, exc: BaseException, what: str) -> "DatasetProvisioningError":
    """Build the classified, chained, node-naming provisioning error (P0.5 §3)."""
    return DatasetProvisioningError(
        f"dataset unavailable on node {_node_identity()!r}: {what} "
        f"{os.path.abspath(path)!r} ({type(exc).__name__}: {exc}). "
        f"This node was not provisioned with the run's frozen dataset, or the "
        f"file was removed after provisioning. See "
        f"docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md §2-§4."
    )


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    try:
        f = open(path, "rb")
    except FileNotFoundError as exc:
        # [S172 Phase 6-P0.5] was a bare FileNotFoundError escaping mid-run,
        # unclassified. Beta's §3 correction: classify, chain, name path + node.
        raise _dataset_absent(path, exc, "cannot hash missing dataset") from exc
    except OSError as exc:
        raise _dataset_absent(path, exc, "cannot read dataset") from exc
    with f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_LEGACY_OFFSET_KEY = "offset"


def reject_legacy_offset_key(payload: Dict[str, Any], *, where: str) -> None:
    """[WINDOW-ANCHOR BRIEF I §2.1(f)] HARD REJECT of the retired `offset` key.

    Called before any hashing, loading, assignment or GPU work. There is NO
    mapping to either successor field and there never will be one on this path:
    the historical scalar drove BOTH the host-side record slice AND the
    device-side generator pre-advance, so which of the two a sender meant is not
    recoverable from the value. Guessing would silently pick one and record the
    run as though the operator had chosen it."""
    if _LEGACY_OFFSET_KEY in (payload or {}):
        raise ResidueResolutionError(
            f"{where}: payload carries the RETIRED key 'offset'. The "
            f"window-anchor / generator-phase separation replaced it with two "
            f"independent REQUIRED keys — 'window_anchor' (which observed records "
            f"form the residue window; host-side) and 'generator_phase' (how many "
            f"generator advances precede the first comparison; device-side). "
            f"'offset' is NOT mapped to either, not read as a fallback, and not "
            f"accepted alongside them. See "
            f"docs/PROPOSAL_WINDOW_ANCHOR_GENERATOR_PHASE_SEPARATION_v1_1.md §4.1."
        )


def _require_int_key(payload: Dict[str, Any], key: str, *, where: str) -> int:
    """Required-key read with NO default. A `.get(key, 0)` here is precisely the
    defect class this brief extinguishes: it turned an omitted field into a
    silent, plausible-looking zero that no artifact could distinguish from a
    deliberate zero."""
    payload = payload or {}
    if key not in payload:
        raise ResidueResolutionError(
            f"{where}: payload lacks REQUIRED key {key!r}. Refusing to substitute "
            f"a default — under the window-anchor separation every trial records "
            f"the anchor and the phase that actually ran, so an omitted field is "
            f"a caller defect, not a zero."
        )
    value = payload[key]
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ResidueResolutionError(
            f"{where}: required key {key!r} is not an integer (got {value!r})."
        ) from exc


def require_window_anchor(payload: Dict[str, Any], *, where: str) -> int:
    """THE reader for `window_anchor` — the host-side residue-window start index."""
    return _require_int_key(payload, "window_anchor", where=where)


def require_generator_phase(payload: Dict[str, Any], *, where: str) -> int:
    """THE reader for `generator_phase` — the device-side generator pre-advance."""
    return _require_int_key(payload, "generator_phase", where=where)


def load_residue_window(
    path: str, window_size: int, sessions: Optional[list], window_anchor: int
) -> List[int]:
    """THE canonical residue-window derivation for the RANGE-MINER path.

    Loads a residue window from disk with NO pathname cache (mirrors the parse in
    sieve_gpu_worker.load_draws_cached but always reads fresh, so a changed file
    is never served from a stale cache — Beta clarification 1).

    [S172 D6 correction — shared authority, Beta §4] `sessions` is a first-class
    INPUT, applied here and ONLY here. Both sides of the assignment consume this
    one function:

      * the WORKER, through ResidueResolver's default loader, to rebuild the
        window it will sieve;
      * the COORDINATOR side, through
        window_optimizer_integration_final._miner_residues_for_config, to build
        the residues whose sha256 is stamped into the assignment payload.

    Before this fix the parent derived residues WITHOUT the session filter while
    the worker derived them WITH it, so any single-session trial (`sessions=
    ['midday']` or `['evening']`) produced two different ordered windows and every
    stripe died on the residue_sha256 check. Do NOT reintroduce a second
    session-filter implementation on either side — the asymmetry is only
    impossible while exactly one function owns the filter.
    """
    try:
        f = open(path, "r")
    except FileNotFoundError as exc:
        # [S172 Phase 6-P0.5] Same classification as _sha256_file. In the worker
        # the digest check reaches the file first, so this is normally
        # unreachable; the COORDINATOR side calls this function directly
        # (window_optimizer_integration_final._miner_residues_for_config), and
        # there it is the first touch.
        raise _dataset_absent(path, exc, "cannot load residue window from") from exc
    except OSError as exc:
        raise _dataset_absent(path, exc, "cannot read dataset") from exc
    with f:
        data = json.load(f)
    if sessions:
        data = [e for e in data if e.get("session") in sessions]
    n = len(data)
    if n < window_size:
        raise ResidueResolutionError(
            f"dataset {path!r} has only {n} entries, need window_size {window_size}"
        )
    # [WINDOW-ANCHOR BRIEF I §2.1(e)] THE SILENT CLAMP IS REMOVED.
    # `window_anchor` says which observed records form the window and nothing
    # else. An anchor outside the derived domain is a caller defect; saturating
    # it produced a window the caller never asked for and recorded it as though
    # they had. `derived_max` is computed on the POST-session-filter count, so a
    # single-session trial can never address past the end of its own sequence.
    derived_max = n - window_size
    anchor = int(window_anchor)
    if anchor < 0 or anchor > derived_max:
        raise ResidueResolutionError(
            f"window_anchor {anchor} is outside the derived domain "
            f"[0, {derived_max}] — dataset={path!r}, "
            f"sessions={sorted(sessions) if sessions else 'ALL'}, "
            f"N_filtered={n}, window_size={window_size}. "
            f"derived_max = N_filtered - window_size, computed AFTER the session "
            f"filter. The anchor is validated, never clamped."
        )
    start = anchor
    window = data[start:start + window_size]
    return [int(entry.get("full_state", entry["draw"])) for entry in window]


# Pre-D6 private name kept as an alias — same object, so a monkeypatch or a
# reference through either name reaches the one canonical implementation.
_load_window_fresh = load_residue_window


class ResidueResolver:
    """Resolves the residue window per ASSIGNMENT, keyed by dataset CONTENT
    identity — never process-lifetime `self.draws` (B1). Cache key:
      (dataset_reference, dataset_sha256, window_size, canonical_sessions,
       window_anchor, generator_phase)
    A coordinator-provided `residue_sha256` takes precedence for keying AND is
    verified against the loaded sequence (mismatch -> ResidueVerificationError).

    ASSIGNMENT CONTRACT (v3 clarification — resolution (a), Beta-approved choice):
    Phase 4's `stripe_assign.payload` ALWAYS supplies the window-defining fields
    (`dataset`/`dataset_path`/`dataset_reference` + `window_size` + the two
    REQUIRED window-anchor fields `window_anchor` and `generator_phase`, plus
    optional `sessions`/`residue_sha256`). The retired key `offset` is HARD
    REJECTED, never mapped. There is intentionally NO bare
    residue-reference path (no `residue_path` / inline residues) — the current
    coordinator direction sends the dataset+window, so an alternate path would be
    dead code. `resolve()` fails CLEARLY with `ResidueResolutionError` if those
    fields are absent, rather than falling back to any stale window (see guard)."""

    def __init__(
        self,
        # Positional contract: (path, window_size, sessions, window_anchor).
        # The 4th positional is the HOST-side residue-window start index; it is
        # NOT generator_phase, which never reaches this loader at all.
        loader: Optional[Callable[[str, int, Optional[list], int], List[int]]] = None,
        file_hasher: Optional[Callable[[str], str]] = None,
    ) -> None:
        # Shared authority (D6): the worker's default loader IS the canonical
        # session-aware derivation the coordinator side also calls.
        self._loader = loader or load_residue_window
        self._file_hasher = file_hasher or _sha256_file
        self._cache: Dict[tuple, List[int]] = {}

    def resolve(self, payload: Optional[Dict[str, Any]]) -> List[int]:
        payload = payload or {}
        dataset = (
            payload.get("dataset_reference")
            or payload.get("dataset_path")
            or payload.get("dataset")
        )
        window_size = payload.get("window_size")
        sessions = payload.get("sessions")
        residue_sha = payload.get("residue_sha256")

        # [WINDOW-ANCHOR BRIEF I §2.1(f)] Schema wall FIRST — before the dataset
        # guard, before hashing, before loading. A payload on the retired schema
        # must not reach any later stage where its rejection could be mistaken
        # for a different fault.
        reject_legacy_offset_key(payload, where="ResidueResolver.resolve")
        window_anchor = require_window_anchor(
            payload, where="ResidueResolver.resolve")
        generator_phase = require_generator_phase(
            payload, where="ResidueResolver.resolve")

        if not dataset or window_size is None:
            raise ResidueResolutionError(
                "assignment payload lacks dataset/window_size to resolve the "
                "residue window and no usable residue reference was provided; "
                "refusing to run against stale data (B1)."
            )

        # sessions MUST be canonicalized before entering the key (sorted tuple).
        canonical_sessions = tuple(sorted(sessions)) if sessions else ()
        # CONTENT fingerprint — never key on pathname alone. Reused below for both
        # the Blocker-6 integrity check AND the cache key (hash the file once).
        dataset_sha = self._file_hasher(dataset)

        # Blocker-6 (TB binding ruling — Option C): dataset_sha256 is MANDATORY on
        # every assignment and MUST match the locally computed content hash. Both
        # checks gate the method BEFORE any cache return and BEFORE residue loading,
        # so a cached window can never bypass a later hash mismatch. Both failures
        # are non-retryable (ResidueError -> stripe_error(retryable=False)). Plain
        # `!=` — this is an integrity identifier, not a secret.
        expected_dataset_sha = payload.get("dataset_sha256")
        if not expected_dataset_sha:
            raise ResidueResolutionError(
                "assignment payload missing mandatory dataset_sha256"
            )
        if dataset_sha != expected_dataset_sha:
            raise ResidueVerificationError(
                f"dataset_sha256 mismatch: payload={expected_dataset_sha}, "
                f"computed={dataset_sha}"
            )

        if residue_sha:
            key: tuple = ("residue_sha256", residue_sha, window_size,
                          canonical_sessions, window_anchor, generator_phase)
        else:
            key = (dataset, dataset_sha, window_size, canonical_sessions,
                   window_anchor, generator_phase)

        if key in self._cache:
            return self._cache[key]

        residues = self._loader(
            dataset, window_size, list(canonical_sessions) or None, window_anchor
        )
        if residue_sha is not None:
            got = sha256_residues(residues)
            if got != residue_sha:
                raise ResidueVerificationError(
                    f"residue_sha256 mismatch: payload={residue_sha}, computed={got}"
                )
        self._cache[key] = residues
        return residues


# ===========================================================================
# B3 — exception-safe full GPU cleanup (replicates sieve_gpu_worker:78-94)
# ===========================================================================

def _best_effort_gpu_cleanup() -> None:
    """gc + torch sync/empty_cache + CuPy default & pinned pool free_all_blocks.
    Each step guarded so a missing torch/cupy never crashes cleanup. Called after
    EVERY sub-stripe, success or exception."""
    try:
        import gc
        gc.collect()
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


# ===========================================================================
# [X-MINER-NO-TORCH] --cleanup-torch: ONE flag, default = today's behaviour
# ===========================================================================
# per_substripe (default): `_best_effort_gpu_cleanup` above, byte-unchanged — gc,
#     torch.cuda.synchronize/empty_cache, both CuPy pool frees, after every
#     sub-stripe. On the ROCm rigs the torch call maps a SECOND HIP/HSA runtime
#     (torch wheel, HIP 6.3) beside CuPy's (/opt/rocm 6.4.3) in the same process
#     (docs/CLAUDE_CODE_REPORT_RIG_GPU_FAULT.md T4.11 (1)).
# off: the worker process never imports torch (a meta-path blocker is installed
#     before any GPU import) and the cleanup is CuPy-only: gc, a device-wide
#     synchronize on CuPy's runtime, both CuPy pool frees. A self-check fails
#     closed if torch, a torch-wheel runtime library, or a second copy of
#     libamdhip64 / libhsa-runtime64 / libcudart is mapped while the flag is off.
CLEANUP_TORCH_MODES = ("per_substripe", "off")
_CLEANUP_TORCH_MODE = "per_substripe"
_FIRST_CLEANUP_CHECKED = False
_RUNTIME_LIB_KEYS = ("libamdhip64", "libhsa-runtime64", "libhsakmt", "libcudart")


class CleanupTorchSelfCheckError(RuntimeError):
    """[X-MINER-NO-TORCH] fail-closed: --cleanup-torch off, but a second runtime is mapped."""


class _TorchImportBlocker:
    """Meta-path finder that refuses every `torch` / `torch.*` import (mode off)."""
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("range_miner_worker --cleanup-torch off: torch import blocked")
        return None


def configure_cleanup_torch(mode: str) -> None:
    """Set the mode ONCE at start-up, before any GPU import. Mode off installs the torch
    import blocker and fails closed if torch is already in the process."""
    global _CLEANUP_TORCH_MODE
    if mode not in CLEANUP_TORCH_MODES:
        raise ValueError(f"--cleanup-torch must be one of {CLEANUP_TORCH_MODES}, got {mode!r}")
    _CLEANUP_TORCH_MODE = mode
    if mode == "off":
        if "torch" in sys.modules:
            raise CleanupTorchSelfCheckError(
                "[NO-TORCH] --cleanup-torch off but torch is already imported in this process")
        if not any(isinstance(f, _TorchImportBlocker) for f in sys.meta_path):
            sys.meta_path.insert(0, _TorchImportBlocker())


def _cupy_only_gpu_cleanup() -> None:
    """Mode off: gc + CuPy device synchronize + CuPy default & pinned pool frees.
    Same best-effort guarding as `_best_effort_gpu_cleanup`; never imports torch."""
    try:
        import gc
        gc.collect()
    except Exception:
        pass
    try:
        import cupy as cp
        # Device-wide barrier on CuPy's OWN runtime (what torch.cuda.synchronize() is on
        # torch's runtime). The result path already blocks on `.get()`; this is the
        # explicit barrier before the pool frees.
        cp.cuda.runtime.deviceSynchronize()
    except Exception:
        pass
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def runtime_identity(maps_text: Optional[str] = None) -> Dict[str, Any]:
    """Runtime libraries mapped in THIS process (read-only /proc/self/maps)."""
    live = maps_text is None
    if live:
        try:
            with open("/proc/self/maps") as f:
                maps_text = f.read()
        except OSError:
            maps_text = ""
    libs: Dict[str, set] = {k: set() for k in _RUNTIME_LIB_KEYS}
    for ln in maps_text.splitlines():
        parts = ln.split()
        if len(parts) < 6:
            continue
        path = parts[-1]
        for key in _RUNTIME_LIB_KEYS:
            if key in os.path.basename(path):
                libs[key].add(os.path.realpath(path) if live else path)
    flat = sorted(p for v in libs.values() for p in v)
    return {"libs": {k: sorted(v) for k, v in libs.items()},
            "torch_wheel_libs": [p for p in flat if "/site-packages/torch/" in p],
            "torch_imported": "torch" in sys.modules}


def runtime_selfcheck(stage: str, maps_text: Optional[str] = None) -> Dict[str, Any]:
    """Log the mode and the mapped runtime files; in mode off, FAIL CLOSED on a second
    runtime. Raises CleanupTorchSelfCheckError (the worker then exits / fails the work)."""
    ident = runtime_identity(maps_text)
    logger.info("[NO-TORCH] cleanup_torch=%s stage=%s torch_imported=%s runtimes=%s",
                _CLEANUP_TORCH_MODE, stage, ident["torch_imported"],
                json.dumps({k: v for k, v in ident["libs"].items() if v}, sort_keys=True))
    if _CLEANUP_TORCH_MODE == "off":
        problems = []
        if ident["torch_imported"]:
            problems.append("torch is imported")
        if ident["torch_wheel_libs"]:
            problems.append(f"torch-wheel runtime mapped: {ident['torch_wheel_libs']}")
        for key in ("libamdhip64", "libhsa-runtime64", "libcudart"):
            if len(ident["libs"][key]) > 1:
                problems.append(f"{len(ident['libs'][key])} copies of {key} mapped: {ident['libs'][key]}")
        if problems:
            logger.error("[NO-TORCH] FAIL CLOSED at %s: %s", stage, "; ".join(problems))
            raise CleanupTorchSelfCheckError(f"[NO-TORCH] fail closed at {stage}: " + "; ".join(problems))
    return ident


def _gpu_cleanup_dispatch() -> None:
    """The ONE cleanup call site used by SieveExecutor.execute's finally. The default mode
    calls the module global `_best_effort_gpu_cleanup` exactly as before."""
    global _FIRST_CLEANUP_CHECKED
    if _CLEANUP_TORCH_MODE == "off":
        _cupy_only_gpu_cleanup()
    else:
        _best_effort_gpu_cleanup()
    if not _FIRST_CLEANUP_CHECKED:
        _FIRST_CLEANUP_CHECKED = True
        runtime_selfcheck("after_first_cleanup")


# ===========================================================================
# GPU execution
# ===========================================================================

class ThresholdContractError(Exception):
    """[S172 D6] The assignment payload's threshold fields contradict each other.

    NON-RETRYABLE: a contradictory pair is a coordinator-side contract violation,
    not a transient fault, and retrying it would filter at a value nobody asked
    for. See build_stripe_assign_payload's THRESHOLD CONTRACT."""


@dataclass
class SubStripeOutcome:
    survivors: List[tuple]
    count: int
    # [S172 D6] The threshold the KERNEL was actually launched with and the host
    # post-filter actually applied for this sub-stripe — the `effective` leg of
    # the requested/payload/effective provenance triple. Never re-derived
    # downstream; set from the same local the kernel arg was built from.
    effective_threshold: Optional[float] = None


def _load_strategies(strategies_data: Optional[list]) -> list:
    """Replicate sieve_gpu_worker.py:239-249 strategy resolution."""
    if strategies_data:
        return strategies_data
    try:
        from hybrid_strategy import get_all_strategies
        return [
            s.to_dict() if hasattr(s, "to_dict") else s
            for s in get_all_strategies()
        ]
    except ImportError:
        return [{"max_consecutive_misses": 3, "skip_tolerance": 5}]


class SieveExecutor:
    """Real GPU executor. Resolves the builder (coverage guard) and the residue
    window (B1) BEFORE any allocation; wraps all GPU work in try/finally so the
    FULL cleanup runs on success AND exception (B3)."""

    def __init__(self, resolver: ResidueResolver, device_index: int = 0):
        self.resolver = resolver
        self.device_index = device_index

    # The single mockable "kernel entry" (brief gate: no launch on uncovered).
    def _gpu_launch(self, kernel, blocks: int, threads: int, kernel_args: tuple) -> None:
        kernel((blocks,), (threads,), kernel_args)

    def execute(
        self, assign: StripeAssignMessage, seed_start: int, seed_count: int
    ) -> SubStripeOutcome:
        # (1) Coverage guard FIRST — uncovered families raise here, no GPU/residue.
        builder = resolve_builder(assign.family_name)
        # (1b) [WINDOW-ANCHOR BRIEF I §2.1(d)/(g)] Generator-phase capability
        # guard, on the SAME seam as the coverage guard: before the lazy cupy
        # import, before _get_kernel compiles anything, before device
        # acquisition, before any allocation. Read ONCE here against the resolved
        # concrete variant and reused for BuildContext below, so this path has
        # exactly one canonical read of the field and no downstream
        # reinterpretation.
        reject_legacy_offset_key(assign.payload, where="SieveExecutor.execute")
        generator_phase = require_generator_phase(
            assign.payload, where="SieveExecutor.execute")
        # ORDER IS LOAD-BEARING (TB ruling 2026-08-21): capability FIRST, then
        # policy. Reversed, the policy pin would reject nonzero on every variant
        # and G-CAP-3 would never exercise the capability guard at all.
        assert_generator_phase_supported(assign.family_name, generator_phase)
        assert_generator_phase_permitted(assign.family_name, generator_phase)
        # (2) Per-assignment residue window (B1) — raises ResidueError (non-retryable).
        residues = self.resolver.resolve(assign.payload)

        # (3) Lazy GPU imports (guarded so this module imports on a CPU-only box).
        import cupy as cp
        from sieve_gpu_worker import _get_kernel, coerce_threshold

        family = assign.family_name
        payload = assign.payload or {}
        kernel, config = _get_kernel(family)
        seed_type = config.get("seed_type", "uint32")
        seed_dtype = "uint64" if seed_type == "uint64" else "uint32"
        xp_seed_dtype = cp.uint64 if seed_dtype == "uint64" else cp.uint32

        default_params = dict(config.get("default_params", {}))
        custom_params = payload.get("params") or {}
        if custom_params:
            default_params.update(custom_params)

        skip_min, skip_max = tuple(payload.get("skip_range", [0, 16]))
        # [S172 D6] The worker does NOT choose a threshold and does NOT know
        # about forward/reverse — the parent resolved the directional value from
        # the §6.8 phase table and put it in the payload
        # (build_stripe_assign_payload). The 0.25 default below survives ONLY for
        # legacy pre-D6 payloads that carry no threshold field at all; a
        # newly-generated D6 payload that relies on it is a defect, caught by the
        # D6 threshold gate, not by silent fallback here.
        threshold = coerce_threshold(payload.get("min_match_threshold", None), 0.25)
        # Contract re-validation (Beta §2): if the payload carries BOTH keys they
        # MUST be identical — the miner launches one kernel with one threshold
        # per stripe, so a contradictory pair means one of the two would be
        # silently discarded depending on skip mode. Fail closed instead.
        _mmt_raw = payload.get("min_match_threshold", None)
        _p2t_raw = payload.get("phase2_threshold", None)
        if _mmt_raw is not None and _p2t_raw is not None:
            if coerce_threshold(_p2t_raw, threshold) != threshold:
                raise ThresholdContractError(
                    f"contradictory thresholds in stripe payload: "
                    f"min_match_threshold={_mmt_raw!r} vs phase2_threshold="
                    f"{_p2t_raw!r}. A miner stripe runs ONE kernel with ONE "
                    f"threshold; refusing to filter at a value the parent did "
                    f"not unambiguously request.")
        # generator_phase was read and capability-checked at (1b) above.
        hybrid = is_hybrid_family(family)
        reverse = is_reverse_family(family)

        k = len(residues)
        n_seeds = seed_count
        survivors_out: List[tuple] = []

        seeds_gpu = survivors_gpu = match_rates_gpu = best_skips_gpu = None
        survivor_count_gpu = residues_gpu = strategy_ids_gpu = skip_sequences_gpu = None
        strategy_max_misses = strategy_tolerances = None
        try:
            with cp.cuda.Device(self.device_index):
                residues_gpu = cp.array(
                    residues[::-1] if reverse else residues, dtype=cp.uint32
                )
                seeds_gpu = cp.arange(
                    seed_start, seed_start + n_seeds, dtype=xp_seed_dtype
                )
                survivors_gpu = cp.zeros(n_seeds, dtype=xp_seed_dtype)
                match_rates_gpu = cp.zeros(n_seeds, dtype=cp.float32)
                survivor_count_gpu = cp.zeros(1, dtype=cp.uint32)

                buffers: Dict[str, Any] = {
                    "seeds": seeds_gpu,
                    "residues": residues_gpu,
                    "survivors": survivors_gpu,
                    "match_rates": match_rates_gpu,
                    "survivor_count": survivor_count_gpu,
                }

                n_strategies = 0
                hybrid_threshold = threshold
                if hybrid:
                    strategies_data = _load_strategies(payload.get("strategies"))
                    n_strategies = len(strategies_data)
                    strategy_max_misses = cp.array(
                        [s["max_consecutive_misses"] for s in strategies_data],
                        dtype=cp.int32,
                    )
                    strategy_tolerances = cp.array(
                        [s["skip_tolerance"] for s in strategies_data], dtype=cp.int32
                    )
                    strategy_ids_gpu = cp.zeros(n_seeds, dtype=cp.uint32)
                    skip_sequences_gpu = cp.zeros(n_seeds * k, dtype=cp.uint32)
                    buffers.update(
                        {
                            "strategy_max_misses": strategy_max_misses,
                            "strategy_tolerances": strategy_tolerances,
                            "strategy_ids": strategy_ids_gpu,
                            "skip_sequences": skip_sequences_gpu,
                        }
                    )
                    # See build_stripe_assign_payload (range_miner_coordinator.py)
                    # for the constant-vs-hybrid key contract: `phase2_threshold`
                    # is a legacy PWC name for THIS kernel's single threshold, NOT
                    # a second stage — there is no stage-2 filter here. Which key
                    # feeds the kernel is decided by skip mode, not by stage, and
                    # D6 pins the two keys equal at the parent.
                    phase2_raw = payload.get("phase2_threshold", None)
                    hybrid_threshold = (
                        coerce_threshold(phase2_raw, threshold)
                        if phase2_raw is not None
                        else threshold
                    )
                else:
                    best_skips_gpu = cp.zeros(n_seeds, dtype=cp.uint8)
                    buffers["best_skips"] = best_skips_gpu

                ctx = BuildContext(
                    family_name=family, hybrid=hybrid, reverse=reverse,
                    seed_dtype=seed_dtype, n_seeds=n_seeds, k=k,
                    skip_min=skip_min, skip_max=skip_max, threshold=threshold,
                    generator_phase=generator_phase, params=default_params,
                    n_strategies=n_strategies, hybrid_threshold=hybrid_threshold,
                )
                arg_list = builder(ctx)
                kernel_args = materialize_kernel_args(arg_list, buffers, cp)

                threads = 256
                blocks = (n_seeds + threads - 1) // threads
                self._gpu_launch(kernel, blocks, threads, kernel_args)

                count = min(int(survivor_count_gpu[0].get()), n_seeds)
                if count > 0:
                    if hybrid:
                        s_arr = survivors_gpu[:count].get().tolist()
                        r_arr = match_rates_gpu[:count].get().tolist()
                        sid_arr = strategy_ids_gpu[:count].get().tolist()
                        ss_raw = (
                            skip_sequences_gpu[: count * k].get()
                            .reshape(count, k).tolist()
                        )
                        for seed, rate, sid, ss in zip(s_arr, r_arr, sid_arr, ss_raw):
                            if rate >= hybrid_threshold:
                                survivors_out.append(
                                    (int(seed), float(rate), int(sid), list(ss))
                                )
                    else:
                        s_arr = survivors_gpu[:count].get().tolist()
                        r_arr = match_rates_gpu[:count].get().tolist()
                        k_arr = best_skips_gpu[:count].get().tolist()
                        for seed, rate, skip in zip(s_arr, r_arr, k_arr):
                            if rate >= threshold:
                                survivors_out.append(
                                    (int(seed), float(rate), None, [int(skip)])
                                )
            # [S172 D6] The EFFECTIVE threshold is read off the very local the
            # kernel arg was built from (ctx.hybrid_threshold for hybrid kernels,
            # ctx.threshold for constant ones) and the host post-filter compared
            # against — not recomputed from the payload, which would only prove
            # the payload agrees with itself.
            return SubStripeOutcome(
                survivors=survivors_out, count=len(survivors_out),
                effective_threshold=float(
                    hybrid_threshold if hybrid else threshold))
        finally:
            # [S154] explicit per-array del (guarded) + FULL best-effort cleanup —
            # runs after EVERY sub-stripe, success OR exception (B3). Replicates the
            # proven worker's teardown (sieve_gpu_worker.py:331-348): drop references
            # then free the CuPy pools. `del <name>` on a local rebinds-away that
            # name; NameError is swallowed exactly as the live worker does.
            try: del seeds_gpu
            except NameError: pass
            try: del survivors_gpu
            except NameError: pass
            try: del match_rates_gpu
            except NameError: pass
            try: del best_skips_gpu
            except NameError: pass
            try: del survivor_count_gpu
            except NameError: pass
            try: del residues_gpu
            except NameError: pass
            try: del strategy_ids_gpu
            except NameError: pass
            try: del skip_sequences_gpu
            except NameError: pass
            try: del strategy_max_misses
            except NameError: pass
            try: del strategy_tolerances
            except NameError: pass
            try: del buffers, kernel_args, arg_list
            except NameError: pass
            _gpu_cleanup_dispatch()


# ===========================================================================
# B2 — spool transport (byte-exact schema; size-based inline/spool)
# ===========================================================================

SUBSTRIPE_SCHEMA_VERSION = "s172_substripe_v1"

# Inline only if the COMPLETE framed SubStripeResultMessage is <= 48 MiB. This
# leaves a full 16 MiB of headroom under the protocol's 64 MiB hard frame cap
# (MAX_FRAME_BYTES) for the JSON envelope + length prefix, so a message that
# measures under the limit can never overflow the wire (B2 defect B).
INLINE_BYTE_LIMIT = 48 * 1024 * 1024


def build_substripe_payload_bytes(
    stripe_id: str, sub_index: int, seed_start: int, seed_count: int,
    survivors: list,
) -> Tuple[dict, bytes]:
    """Canonical spool/inline payload (Beta clarification 2 — Phase 5 reads these
    exact bytes). Hash/size are ALWAYS taken over `payload_bytes`, never over a
    reconstructed object."""
    payload_obj = {
        "schema_version": SUBSTRIPE_SCHEMA_VERSION,
        "stripe_id": stripe_id,
        "sub_index": sub_index,
        "seed_start": seed_start,
        "seed_count": seed_count,
        "survivors": survivors,
    }
    payload_bytes = json.dumps(
        payload_obj, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return payload_obj, payload_bytes


def resolve_miner_output_dir(cli_value: Optional[str] = None) -> str:
    """--miner-output-dir / auto-detect /dev/shm/prng/miner -> ~/miner_output
    (S172_INFRASTRUCTURE_INTERFACE §5). Creates the dir."""
    if cli_value:
        d = cli_value
    elif os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        d = "/dev/shm/prng/miner"
    else:
        d = os.path.expanduser("~/miner_output")
    os.makedirs(d, exist_ok=True)
    return d


def spool_payload_atomic(
    out_dir: str, stripe_id: str, sub_index: int, sha256: str, payload_bytes: bytes
) -> str:
    """Atomic write: temp file in the SAME dir -> fsync -> os.replace to final.
    The WORKER removes its abandoned temp file on failure; the final spool file
    remains until the coordinator verifies + collects it (Beta clarification 2)."""
    os.makedirs(out_dir, exist_ok=True)
    final = os.path.join(out_dir, f"{stripe_id}_sub{sub_index}_{sha256[:16]}.json")
    tmp = f"{final}.tmp.{os.getpid()}.{sub_index}"
    try:
        with open(tmp, "wb") as f:
            f.write(payload_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return final


# ===========================================================================
# Framed socket — wire-identical to persistent/pwc_transport_tcp.FramedSocket
# ===========================================================================

class MinerFramedSocket:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self._send_lock = threading.Lock()
        self._recv_lock = threading.Lock()
        # ----- [H1/H2 §A · R1-A] PER-THREAD SEND ACCOUNTING ------------------
        # THE R1-A REPAIR, AND THE DEFECT IT REPLACES IS WORTH STATING.
        #
        # The first revision kept ONE socket-wide cumulative counter and had
        # `handle_stripe` subtract a snapshot taken at STRIPE_BEGIN. That delta
        # isolates a TIME INTERVAL, not this stripe's sends — and the heartbeat
        # thread shares this socket and this lock. Beta's counter-example:
        #
        #     mining thread     executing a GPU kernel for 250 s
        #     heartbeat thread  takes the send lock, coordinator stops reading,
        #                       heartbeat blocks in _sendall for 200 s
        #     reported          compute_s ~250 s · send_block_s ~200 s
        #                       ...which was the HEARTBEAT's send time, attributed
        #                       to a stripe that had not sent a single byte.
        #
        # Accounting is therefore keyed by THREAD IDENTITY. The stripe reads the
        # slot of the thread that is executing it; the heartbeat's syscall time
        # lands in its own slot and is reported SEPARATELY, never folded in.
        #
        # TWO COMPONENTS, KEPT SEPARATELY VISIBLE (Beta R1-A, second half):
        #   send_syscall_s    time inside the `_sendall` loop — blocked on the WIRE
        #   send_lock_wait_s  time waiting to ACQUIRE `_send_lock` — blocked behind
        #                     another thread that is itself blocked on the wire
        # Both are coordinator-side send-path obstruction; a discriminator built
        # on syscall time alone would miss the second entirely, which is why the
        # stripe reports their SUM as `stripe_send_stall_s` and both parts too.
        #
        # Nothing is emitted from this class: it accumulates, the stripe
        # instrument reads deltas, and the §15 no-high-rate-noise bar is
        # untouched.
        self._acct_lock = threading.Lock()
        self._acct_by_thread: Dict[int, Dict[str, Any]] = {}

    @staticmethod
    def _new_acct_slot() -> Dict[str, Any]:
        return {
            "send_calls": 0,
            "send_syscall_s": 0.0,
            "send_syscall_max_s": 0.0,
            "send_lock_wait_s": 0.0,
            "send_lock_wait_max_s": 0.0,
            "bytes_sent": 0,
        }

    def send_accounting(self, thread_id: Optional[int] = None) -> Dict[str, Any]:
        """A snapshot of ONE thread's send accounting — the calling thread by
        default, or the named thread.

        Copied under the lock so a reader can never observe a half-updated tuple
        of counters. A thread that has never sent returns a zeroed slot, which is
        a true statement about that thread rather than an absence."""
        tid = threading.get_ident() if thread_id is None else int(thread_id)
        with self._acct_lock:
            slot = self._acct_by_thread.get(tid)
            return dict(slot) if slot is not None else self._new_acct_slot()

    def send_accounting_all(self) -> Dict[str, Any]:
        """The socket-wide roll-up plus the per-thread breakdown. Context only —
        no stripe figure is ever derived from the roll-up, which is precisely the
        R1-A defect."""
        with self._acct_lock:
            per = {tid: dict(s) for tid, s in self._acct_by_thread.items()}
        total = self._new_acct_slot()
        for s in per.values():
            for k in ("send_calls", "send_syscall_s", "send_lock_wait_s",
                      "bytes_sent"):
                total[k] += s[k]
            total["send_syscall_max_s"] = max(total["send_syscall_max_s"],
                                              s["send_syscall_max_s"])
            total["send_lock_wait_max_s"] = max(total["send_lock_wait_max_s"],
                                                s["send_lock_wait_max_s"])
        return {"total": total, "by_thread": per, "thread_count": len(per)}

    def send_msg(self, msg: MinerBaseMessage) -> None:
        data = message_to_bytes(msg)
        _tid = threading.get_ident()
        _wait_t0 = time.perf_counter()
        with self._send_lock:
            _wait = time.perf_counter() - _wait_t0
            _send_t0 = time.perf_counter()
            try:
                self._sendall(data)
            finally:
                # In the `finally` deliberately: a send that dies mid-frame on a
                # dead peer BLOCKED for however long it blocked, and that time is
                # exactly what a transport-loss forensic needs. Charging it only
                # on success would erase the measurement in the failure case.
                _syscall = time.perf_counter() - _send_t0
                with self._acct_lock:
                    a = self._acct_by_thread.get(_tid)
                    if a is None:
                        a = self._new_acct_slot()
                        self._acct_by_thread[_tid] = a
                    a["send_calls"] += 1
                    a["send_syscall_s"] += _syscall
                    a["send_lock_wait_s"] += _wait
                    a["bytes_sent"] += len(data)
                    if _syscall > a["send_syscall_max_s"]:
                        a["send_syscall_max_s"] = _syscall
                    if _wait > a["send_lock_wait_max_s"]:
                        a["send_lock_wait_max_s"] = _wait

    def recv_msg(self) -> MinerBaseMessage:
        with self._recv_lock:
            header = self._recvall(HEADER_SIZE)
            if len(header) < HEADER_SIZE:
                raise ConnectionError("socket closed while reading header")
            (size,) = struct.unpack(">I", header)
            if size > MAX_FRAME_BYTES:
                raise ValueError(f"oversized message: {size} bytes")
            body = self._recvall(size)
            if len(body) != size:
                raise ConnectionError("socket closed while reading body")
            return from_dict(json.loads(body.decode("utf-8")))

    def _sendall(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            sent = self.sock.send(view)
            if sent <= 0:
                raise ConnectionError("socket send failed")
            view = view[sent:]

    def _recvall(self, n: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < n:
            chunk = self.sock.recv(n - len(chunks))
            if not chunk:
                break
            chunks.extend(chunk)
        return bytes(chunks)

    def close(self) -> None:
        # [DEFECT A] shutdown BEFORE close, for the same reason the coordinator's
        # `_drop_conn` does it (Defect 6 C3): a bare close() on a socket with a
        # concurrent BLOCKED recv may defer both the wake-up and the peer's FIN.
        # The worker's control loop is normally parked in `recv_msg`, so without
        # this a signal-driven `shutdown()` could leave the daemon blocked in a
        # read on an already-closed fd instead of exiting — the SIGNAL leg of §10.
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except Exception:
            pass


# ===========================================================================
# GPU metadata / cold-start warm
# ===========================================================================

@dataclass
class GpuInfo:
    backend: str      # 'rocm' | 'cuda'
    gpu_name: str
    vram_bytes: int


def detect_gpu(device_index: int) -> GpuInfo:
    import cupy as cp
    rt = cp.cuda.runtime
    backend = "rocm" if getattr(rt, "is_hip", False) else "cuda"
    with cp.cuda.Device(device_index):
        try:
            props = rt.getDeviceProperties(device_index)
            name = props["name"]
            gpu_name = name.decode() if isinstance(name, bytes) else str(name)
        except Exception:
            gpu_name = f"{backend}:device{device_index}"
        vram_bytes = int(cp.cuda.Device(device_index).mem_info[1])
    return GpuInfo(backend=backend, gpu_name=gpu_name, vram_bytes=vram_bytes)


def warm_gpu(device_index: int) -> None:
    """Cold-start GPU safety (interface §2.5): warm THIS daemon's single GPU.
    Cross-GPU 'sequential/pairs, never all at once' sequencing is the SPAWNER's
    job — a per-GPU daemon owns exactly one device."""
    import cupy as cp
    with cp.cuda.Device(device_index):
        a = cp.arange(1024, dtype=cp.uint32)
        _ = int((a + 1).sum().get())
        del a
        cp.cuda.Stream.null.synchronize()


# ===========================================================================
# The daemon
# ===========================================================================

ExecutorFn = Callable[[StripeAssignMessage, int, int], SubStripeOutcome]


# ===========================================================================
# [DEFECT A] TRANSPORT-SESSION RECOVERY — Beta Gate-12 attempt-2 ruling §§10-14
# ===========================================================================
# The defect: `serve_forever` exited at ONE point for THREE different causes —
# an explicit `shutdown` frame, a signal, and a bare transport loss — so a
# permitted worker that lost its session could never re-register, and a later
# stage's admission was permanently short (attempt-2's 23/25). The coordinator
# already holds the useful half (`_drop_conn` evicts the dead socket's identity;
# `_serve_register` accepts the same identity on a NEW socket once evicted, and
# rejects a duplicate that races the eviction). The missing seam was worker-side.
#
# §10 three-way session state machine. THE LOAD-BEARING DISCRIMINATOR is
# `self._stop.is_set()` at the moment the transport exception is caught:
#   _stop SET   -> a `shutdown` frame (`_dispatch`) or a signal (`_handle_sig`)
#                  already fired. Exit. NO reconnect. (gate A6)
#   _stop CLEAR -> genuine transport loss. Close the dead session, reconnect
#                  under a bounded backoff, re-register the SAME identity, and
#                  resume an IDLE service loop. (gate A1)
STOP_CAUSE_EXPLICIT_SHUTDOWN = "explicit_shutdown"   # `shutdown` frame
STOP_CAUSE_SIGNAL = "signal"                         # SIGTERM / SIGINT
SESSION_END_TRANSPORT_LOSS = "transport_loss"        # recoverable
SESSION_END_IDENTITY_REFUSED = "identity_refused"    # §13 fail-closed
# [U-34 (b), design v6 3.1, 3.5] allocation mode only. `trial_complete` ends the
# SESSION, not the daemon (it never sets `_stop`); every other new cause is a stop
# and, like the two above, non-recoverable (only a transport loss recovers).
SESSION_END_TRIAL_COMPLETE = "trial_complete"
STOP_CAUSE_TRIAL_COMPLETE_REFUSED = "trial_complete_refused"
STOP_CAUSE_BOUNDARY_REFUSED = "boundary_refused"
STOP_CAUSE_STRIPE_BEFORE_BOUNDARY = "stripe_before_boundary"
STOP_CAUSE_IDLE_LIMIT = "idle_limit"
# [s398a X4] the kernel action (the per_trial cache folder) failed. A local disk
# error, never a transport loss: the worker stops (no reconnect) and, on a
# trial_boundary, says so in its boundary_ack (outcome of the same name), so the
# cause reaches the coordinator's gate record and the allocation's close report.
STOP_CAUSE_KERNEL_ACTION_FAILED = "kernel_action_failed"


class KernelActionFailed(OSError):
    """[s398a X4] Raised by `_apply_boundary` when the kernel action fails, BEFORE
    any state changed. An OSError subclass so the cause (errno, path) is kept;
    `_dispatch` catches it by name, so it never reaches the transport handler."""
KERNEL_ACTIONS = ("keep", "per_trial")

# [H1/H2 §A] How many stripe-lifecycle events the worker keeps IN PROCESS. The
# log is the record of authority; this list only serves in-process gates, and an
# unbounded one over a 50-trial soak is a leak inside an instrument.
STRIPE_EVENT_RETENTION = 4096

# The RECEIVE-side transport surface. Identical to the tuple the certified loop
# already caught, so classification does not widen what counts as a transport
# failure on the read path: unexpected EOF and framing failures arrive as
# ConnectionError / ValueError from MinerFramedSocket.recv_msg, and socket faults
# as OSError (ConnectionError is itself an OSError subclass; both are named for
# intent, as before).
TRANSPORT_EXCEPTIONS = (ConnectionError, ValueError, OSError)

# The SEND-side surface, deliberately NARROWER — ValueError is excluded.
# `_dispatch` was previously outside any guard, so widening it needs care: on the
# write path a ValueError is NOT a dead socket, it is `message_to_bytes` refusing
# an oversized frame, i.e. a payload-contract violation. Recovering from that
# would reconnect the worker and swallow a real defect, so it stays uncaught and
# keeps propagating exactly as it does today.
SEND_TRANSPORT_EXCEPTIONS = (ConnectionError, OSError)

# §14 backoff shape. Bounded and DERIVED from the recovery budget rather than
# invented: the per-attempt ceiling is a twelfth of the budget, so at the 180 s
# anchor the ceiling is 15 s and at least a dozen attempts fit inside the bound
# (1+2+4+8 then 15 s steps). The budget itself is the authority; these only
# shape the spacing of attempts underneath it.
RECONNECT_BACKOFF_INITIAL_S = 1.0
RECONNECT_BACKOFF_BUDGET_DIVISOR = 12.0


def default_recovery_budget_s() -> float:
    """§14 RECONNECT BOUND — a POSITIVE FINITE run-scoped bound, DERIVED from the
    existing liveness contract rather than invented.

    The anchor is `DEFAULT_WORKER_ADMISSION_TIMEOUT` (the coordinator's
    `worker_admission_timeout` / `_tcp_wait_ready` authority): a worker whose
    recovery exceeds the window the coordinator would wait for it cannot help
    this trial anyway. The constant is READ, never redefined and never changed —
    it is on Beta's §25 no-touch list.

    Imported lazily and NOT at module scope on purpose: `miner/__init__.py`
    imports the coordinator, and the coordinator imports THIS module at its
    line 55, so a module-level `from miner.range_miner_coordinator import ...`
    here would resolve against a half-initialised coordinator (the constant is
    defined below that import) and raise ImportError. At call time the package
    is fully loaded.
    """
    from miner.range_miner_coordinator import DEFAULT_WORKER_ADMISSION_TIMEOUT
    return float(DEFAULT_WORKER_ADMISSION_TIMEOUT)


@dataclass
class SessionOutcome:
    """Why one transport session ended, and what was in flight when it did."""
    cause: str
    exc_class: Optional[str] = None
    exc_text: Optional[str] = None
    assignment_active: bool = False
    stripe_id: str = ""
    sub_index: int = -1

    @property
    def recoverable(self) -> bool:
        return self.cause == SESSION_END_TRANSPORT_LOSS


class WorkerIdentityChanged(RuntimeError):
    """§13 frozen-cohort wall: a re-registration whose capability identity is not
    byte-identical to the one the cohort was frozen against. Fail closed."""


class SessionReleaseTimeout(RuntimeError):
    """[ATTEMPT-6 §8.4.2] The per-host release token for THIS run's nonce did not
    appear within the declared deadline.

    A distinct type, because "the barrier expired" and "the identity drifted" are
    different operator problems: this one means the 25/25 sentinel gate has not
    passed (or the harness never got as far as writing the token), and the correct
    response is to look at the gate's own refusal, never to start the worker
    without the barrier."""


# §13 IDENTITY = exactly the fields the frozen cohort was admitted on. Enumerated
# rather than taken as "every field of RegisterMessage", because the envelope also
# carries PER-MESSAGE metadata: `timestamp` necessarily differs between the first
# registration and any reconnect, so comparing the whole dataclass would fail
# closed on every recovery and silently re-create the no-reconnect defect wearing
# a §13 costume. `message_type`/`protocol_version` are framing, not identity.
IDENTITY_FIELDS = (
    "worker_id",       # {hostname}:gpu{gpu_id} — the admission key
    "hostname",        # node identity
    "gpu_id",          # device identity within the node
    "gpu_name",
    "backend",         # rocm | cuda
    "vram_bytes",
    "capabilities",    # supported_variants + seed_caps (the capability signature)
)


def identity_projection(msg: RegisterMessage) -> Dict[str, Any]:
    """The §13 comparison surface of a REGISTER frame."""
    return {k: getattr(msg, k) for k in IDENTITY_FIELDS}


class RangeMinerWorker:
    def __init__(
        self,
        host: str,
        port: int,
        gpu_id: int,
        caps: VramCaps,
        *,
        device_index: Optional[int] = None,
        executor: Optional[ExecutorFn] = None,
        gpu_info: Optional[GpuInfo] = None,
        hostname: Optional[str] = None,
        heartbeat_interval: float = 30.0,
        default_stripe_seeds: int = 67_108_864,
        miner_output_dir: Optional[str] = None,
        recovery_budget_s: Optional[float] = None,
        reconnect_enabled: bool = True,
        allocation_id: Optional[str] = None,
        incarnation: Optional[int] = None,
        kernel_action: str = "keep",
        idle_limit_s: Optional[float] = None,
        kernel_cache_root: Optional[str] = None,
    ) -> None:
        self.host = host
        self.port = port
        self.gpu_id = gpu_id
        self.device_index = device_index if device_index is not None else gpu_id
        self.caps = caps
        self._executor = executor
        self.gpu_info = gpu_info
        self.hostname = hostname or socket.gethostname()
        self.worker_id = f"{self.hostname}:gpu{gpu_id}"
        self.heartbeat_interval = heartbeat_interval
        self.default_stripe_seeds = default_stripe_seeds
        self.miner_output_dir = miner_output_dir or resolve_miner_output_dir(None)

        self.conn: Optional[MinerFramedSocket] = None
        self._stop = threading.Event()
        self._hb_thread: Optional[threading.Thread] = None
        self._send_guard = threading.Lock()

        self.state = "idle"
        self.current_stripe_id = ""
        self.current_sub_index = -1
        self.progress = 0.0
        self.stripes_done = 0
        self.stripes_error = 0

        # ----- [DEFECT A] transport-session recovery state (§§10-15) --------
        # `_stop_cause` records WHY the stop flag was raised, first-writer wins,
        # so an explicit shutdown and a signal stay distinguishable (§10) instead
        # of collapsing into the one exit the defect was made of.
        self._stop_cause: Optional[str] = None
        self.reconnect_enabled = reconnect_enabled
        # §14: a POSITIVE FINITE run-scoped bound. Resolution of the default is
        # deferred to first use so the derivation is read at runtime, not baked.
        self._recovery_budget_s: Optional[float] = (
            None if recovery_budget_s is None else float(recovery_budget_s))
        # Cumulative, NOT per-episode: total wall time this worker has ever spent
        # inside recovery. A per-episode budget would reset on every session and
        # re-create the immortal orphan §14 forbids (a duplicate-rejection
        # ping-pong would retry for ever). Productive time is never charged.
        self._recovery_spent_s = 0.0
        self.reconnect_attempts_total = 0
        self.session_generation = 1
        self.session_events: List[Dict[str, Any]] = []
        # ----- [H1/H2 §A] stripe-lifecycle accounting ------------------------
        # A SECOND emission class, at STRIPE granularity (32 stripes per stage,
        # not 34 frames each), sibling to `_emit_session_event` and deliberately
        # NOT an extension of it: §15 was scoped to session transitions and did
        # exactly what it was scoped to do (forensic §4.1).
        #
        # `_stripe_acct` is the LIVE accounting for the stripe currently inside
        # `handle_stripe`; `_last_stripe_acct` retains the most recent finished
        # one. BOTH are carried on the session-end record, and that is the point:
        # on the `explicit_shutdown` path `assignment_active_at_loss` is
        # structurally always False (forensic §4.2, VIR-2 vacuous), so the
        # session end needs a field that can actually vary. `_last_stripe_acct`
        # is that field — it carries the terminal stripe's compute/send split.
        self.stripe_events: List[Dict[str, Any]] = []
        self._stripe_acct: Optional[Dict[str, Any]] = None
        self._last_stripe_acct: Optional[Dict[str, Any]] = None
        # §13: the identity the cohort was frozen against, captured at the FIRST
        # registration and re-sent verbatim on every reconnect.
        self._identity_frame: Optional[Dict[str, Any]] = None
        # ----- [U-34 (b), design v6 2.2, 3.1, 3.5, 6.1] allocation mode -------
        # The token `(allocation_id, incarnation)` is fixed for the life of the
        # process (v6 2.2: IDENTITY_FIELDS does NOT gain it). No token = every
        # path below is today's; none of these fields is read.
        if bool(allocation_id) != (incarnation is not None):
            raise ValueError("allocation_id and incarnation must be given TOGETHER")
        self.allocation_id: str = allocation_id or ""
        self.incarnation: int = int(incarnation) if incarnation is not None else 0
        if kernel_action not in KERNEL_ACTIONS:
            raise ValueError(f"kernel_action must be one of {KERNEL_ACTIONS}")
        self.kernel_action = kernel_action
        if self.allocation_id and not (idle_limit_s is not None and idle_limit_s > 0
                                       and math.isfinite(idle_limit_s)):
            # v6 3.1: the idle limit is a setting with no number yet (M3).
            raise ValueError("idle_limit_s (POSITIVE FINITE) is required with an "
                             "allocation token; M3 sets its value")
        self.idle_limit_s = idle_limit_s
        # Implementation choice (s365a): per_trial folders are made under this
        # root; default = the parent of CUPY_CACHE_DIR if set, else the spool dir.
        _cc = os.environ.get("CUPY_CACHE_DIR", "")
        self.kernel_cache_root = kernel_cache_root or (
            os.path.dirname(os.path.abspath(_cc)) if _cc else self.miner_output_dir)
        self.cache_dir: str = _cc
        # v6 3.5 seq-0 values, pinned.
        self.applied_tuple: Dict[str, Any] = {
            "allocation_id": self.allocation_id, "boundary_seq": 0, "run_id": "",
            "trial_number": -1, "prev_run_id": ""}
        self.applied_run_ids: List[str] = []
        self.resets_for_seq = 0
        self.kernel_action_seq = 0
        self.kernel_actions_run = 0          # count, for the gates
        self.admitted_run_id = ""
        self.boundary_acked = False          # per SESSION; cleared at every REGISTER
        self.boundary_log: List[Dict[str, Any]] = []
        self._session_end_cause: Optional[str] = None
        self._idle_gen = 0
        self._idle_timer: Optional[threading.Timer] = None
        self._idle_lock = threading.Lock()

    # ----- [DEFECT A] §15 observability ------------------------------------
    def _emit_session_event(self, kind: str, **fields: Any) -> Dict[str, Any]:
        """Record one session-lifecycle fact. Structured fields carry machine
        truth (the harness and any future forensic read off `session_events`),
        the log line carries the diagnostic prose. Emitted ONLY on session
        transitions — never per heartbeat, per §15's no-high-rate-noise bar."""
        event = {
            "event": kind,
            "worker_id": self.worker_id,
            "session_generation": self.session_generation,
            **fields,
        }
        self.session_events.append(event)
        logger.warning("[MINER-SESSION] %s %s", kind, json.dumps(event, default=str,
                                                                 sort_keys=True))
        return event

    # ----- [H1/H2 §A] stripe-lifecycle observability ------------------------
    def _emit_stripe_event(self, kind: str, **fields: Any) -> Dict[str, Any]:
        """Record one STRIPE-lifecycle fact. Four records per stripe, never one
        per sub-stripe and never one per frame — the rate is 4 x (stripes this
        worker is handed), which for the gate-12 geometry is 4 x 4 per stage.

        The tag is `[MINER-STRIPE]`, deliberately NOT `[MINER-SESSION]`: the
        sentinel and liveness gates locate their records by substring, and a
        stripe record must never be mistakable for a session record by a `grep`.
        For the same reason no field here ever carries the run nonce."""
        event = {
            "event": kind,
            "worker_id": self.worker_id,
            "session_generation": self.session_generation,
            **fields,
        }
        self.stripe_events.append(event)
        # Bounded retention: the log is the record of authority, this list is a
        # convenience for in-process gates. An unbounded list over a 50-trial
        # soak is a leak, and a leak inside an instrument is the instrument
        # becoming the defect.
        if len(self.stripe_events) > STRIPE_EVENT_RETENTION:
            del self.stripe_events[:-STRIPE_EVENT_RETENTION]
        logger.warning("[MINER-STRIPE] %s %s", kind, json.dumps(event, default=str,
                                                                sort_keys=True))
        return event

    def _heartbeat_thread_id(self) -> Optional[int]:
        """The heartbeat thread's identity, or `None` if it has not started.

        `None` means UNOBSERVED — the heartbeat's send time cannot be read — and
        must never be reported as a heartbeat that sent nothing."""
        th = self._hb_thread
        if th is None:
            return None
        return th.ident

    def _charge_stripe_send(self) -> None:
        """[R1-A] Fold THE STRIPE'S OWN EXECUTION THREAD's send counters into the
        live stripe's totals, as a delta against the baseline taken at
        STRIPE_BEGIN.

        The thread identity is captured at STRIPE_BEGIN and read back from the
        accounting rather than re-derived from `threading.get_ident()` here: a
        snapshot taken on the session-end path must charge the thread that
        EXECUTED the stripe, not whichever thread happens to be asking.

        Reading DELTAS rather than resetting the socket's counters is what lets
        the heartbeat thread share one socket with the mining thread without
        either instrument corrupting the other — a reset would silently discard
        whatever the other thread had accumulated but not yet read.

        The heartbeat's own syscall time is charged too, into its OWN field, so
        it is visible and provably NOT part of the stripe's number."""
        acct = self._stripe_acct
        if acct is None:
            return
        base = acct.get("_send_base")
        tid = acct.get("_send_tid")
        if base is None or tid is None or self.conn is None:
            return
        now = self.conn.send_accounting(thread_id=tid)
        syscall = round(now["send_syscall_s"] - base["send_syscall_s"], 6)
        lock_wait = round(now["send_lock_wait_s"] - base["send_lock_wait_s"], 6)
        acct["stripe_send_syscall_s"] = syscall
        acct["stripe_send_lock_wait_s"] = lock_wait
        # Beta R1-A: BOTH components stay visible AND their sum is the quantity
        # the H1/H2 verdict reasons over. Waiting for a lock held by a thread
        # that is itself blocked on the wire is coordinator-side send-path
        # obstruction just as much as blocking in the syscall is, and a
        # discriminator built on syscall time alone would miss it entirely.
        acct["stripe_send_stall_s"] = round(syscall + lock_wait, 6)
        acct["stripe_send_syscall_max_s"] = round(now["send_syscall_max_s"], 6)
        acct["stripe_send_lock_wait_max_s"] = round(
            now["send_lock_wait_max_s"], 6)
        acct["stripe_send_calls"] = now["send_calls"] - base["send_calls"]
        # The heartbeat thread's syscall time over the same interval — reported,
        # and NOT charged to the stripe. This is the field that makes the R1-A
        # separation checkable from the record itself rather than trusted.
        hb_tid = self._heartbeat_thread_id()
        hb_base = acct.get("_hb_base")
        if hb_tid is None:
            acct["heartbeat_send_syscall_s"] = None
        else:
            hb_now = self.conn.send_accounting(thread_id=hb_tid)
            _b = hb_base or self.conn._new_acct_slot()
            acct["heartbeat_send_syscall_s"] = round(
                hb_now["send_syscall_s"] - _b["send_syscall_s"], 6)

    def _close_stripe(self, outcome: str, **extra: Any) -> None:
        """Retire the live stripe accounting and emit `STRIPE_END`.

        Called on EVERY exit path out of `handle_stripe` — normal completion and
        both failure classes — so a stripe that produced records but no
        `STRIPE_END` is itself a finding rather than an ambiguity."""
        acct = self._stripe_acct
        if acct is None:
            return
        self._charge_stripe_send()
        acct["outcome"] = outcome
        acct["total_s"] = round(time.perf_counter() - acct["began_mono"], 6)
        # The residual the two decision rules do NOT explain: elapsed time that
        # is neither kernel execution nor send-path stall. A large residual is a
        # THIRD finding — neither H1 nor H2 — and it must stay visible rather
        # than being absorbed into whichever term happens to be bigger.
        # [R1-A] Subtracts the STALL (syscall + lock wait), not the syscall term
        # alone: charging lock-wait time to the residual would report
        # coordinator-side obstruction as "unexplained".
        _stall = acct.get("stripe_send_stall_s")
        acct["unattributed_s"] = (
            None if _stall is None
            else round(max(0.0, acct["total_s"] - acct["compute_s"] - _stall), 6))
        for _k in ("_send_base", "_send_tid", "_hb_base"):
            acct.pop(_k, None)
        self._last_stripe_acct = dict(acct)
        self._stripe_acct = None
        fields = {k: v for k, v in acct.items() if k != "began_mono"}
        # `extra` last, so a caller-supplied fact always wins over the
        # accumulator's value for the same name rather than raising on a
        # duplicate keyword and taking the stripe path down with it.
        fields.update(extra)
        fields["mono"] = time.perf_counter()
        self._emit_stripe_event("STRIPE_END", **fields)

    def stripe_accounting_snapshot(self) -> Dict[str, Any]:
        """What the worker can say about stripe work at THIS instant.

        `inflight` is non-null only while `handle_stripe` has not returned;
        `last` is the most recently finished stripe. Both are `None` before the
        worker has ever been assigned anything — `None` meaning UNOBSERVED, never
        a zero that would read as a measurement (VIR-5)."""
        def _public(d: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            return None if d is None else {k: v for k, v in d.items()
                                           if not k.startswith("_")}
        if self._stripe_acct is not None:
            # Refresh the live stripe's send charge so a snapshot taken WHILE a
            # worker is blocked reports the blockage as it stands, not as it was
            # at the last completed send. This is the read that matters: it is
            # taken on the session-end path, i.e. exactly when a worker has just
            # stopped being blocked.
            self._charge_stripe_send()
        return {
            "inflight": _public(self._stripe_acct),
            "last": _public(self._last_stripe_acct),
        }

    # ----- [ATTEMPT-6 §1.6 / §8.4] startup sentinel + release barrier ---------
    def prepare(self) -> None:
        """Resolve the GPU and warm it, idempotently.

        A HOIST, NOT A CHANGE. `register()`'s existing lazy initialisation stays
        exactly where it is and stays idempotent, so every existing caller and
        gate that calls `register()` directly is byte-unaffected. The hoist exists
        because the startup sentinel must be emitted AFTER executor construction
        and kernel-module import — i.e. with the process's streams in the state a
        real session event will find them in. A sentinel emitted before the
        imports that might perturb the streams proves nothing about the channel
        that was silent."""
        if self.gpu_info is None:
            self.gpu_info = detect_gpu(self.device_index)
            warm_gpu(self.device_index)
            runtime_selfcheck("after_warm_gpu")

    def emit_startup_sentinel(self, run_nonce: str,
                              log_path: Optional[str] = None) -> Dict[str, Any]:
        """[ATTEMPT-6 A2] PROVE THE SESSION-LOG CHANNEL, THROUGH THE CHANNEL.

        Across attempts 4 and 5 NO rig-worker session event was observably emitted
        on the production logging surface: all 24 rig logs in the attempt-5 bundle
        are byte-identical 138-byte files carrying only three
        `[sieve_worker] Compiled kernel:` lines, while the identical code emitted
        correctly on the Zeus-local worker in the same run. Buffering was REFUTED
        by a positive control. THE CAUSE REMAINS UNRESOLVED — this is not a claim
        that the code never executed.

        A sentinel does not need to know why the channel was silent. It needs to
        prove, BEFORE the run commits any GPU-seconds or freezes a cohort, that a
        record written through THE SAME CALL PATH the session events use arrives
        somewhere the operator can read. Whatever broke it — an environment
        difference, a stream replacement, a redirect that did not survive, a
        launch that produced a different file than the one collected — a sentinel
        that fails closed catches all of them without naming any of them.

        IT ROUTES THROUGH `_emit_session_event`, and that is the whole point: a
        sentinel that `print()`s, or that uses a different logger, exercises a
        channel that was never in question. Note the inverse is equally wrong —
        the generic emitter stays GENERIC; nothing sentinel-specific is pushed
        into it.

        THE RESIDUAL, STATED PLAINLY: this proves the channel was live at startup.
        It does NOT prove the channel stays live for the next four hours. What it
        converts is "unobserved, cause unknown" into "observed at T0, so any later
        silence is a CHANGE rather than a permanent condition" — which is what a
        diagnosis needs, and it is the honest limit of what a preflight asserts."""
        info = self.gpu_info
        return self._emit_session_event(
            "SESSION_SENTINEL",
            run_nonce=run_nonce,
            pid=os.getpid(),
            hostname=self.hostname,
            log_path=log_path,
            python=sys.executable,
            backend=(None if info is None else info.backend),
            gpu_name=(None if info is None else info.gpu_name),
            device_index=self.device_index,
            gpu_id=self.gpu_id,
        )

    def await_session_release(self, release_path: str, run_nonce: str,
                              deadline_s: float, poll_s: float = 0.5) -> None:
        """[ATTEMPT-6 §8.4.2] THE BARRIER: no REGISTER until the harness has
        certified 25/25 sentinel delivery.

        A sentinel VERIFIED AFTER REGISTER proves the channel was alive for a run
        that has already committed GPU-seconds — an intention, not an enforced
        ordering property. Before this there was no gate of any kind between
        process start and REGISTER: `main()` was `connect(); register();
        serve_forever()`, `register()` ends in a bare send, and the coordinator
        sends no registration acknowledgement, so nothing worker-side was waiting
        on anything.

        The release token is PER HOST — the four hosts share no filesystem — and
        its CONTENT is the run nonce, so a stale file from an earlier run cannot
        release this one. That is the same failure mode the stale-nonce arm of the
        sentinel probe exists for, and it applies to the release file too.

        FAILS CLOSED: on deadline expiry it emits `SESSION_RELEASE_TIMEOUT` and
        raises. It NEVER proceeds unreleased and it never falls back to "assume
        released".

        Delivering the release over the miner protocol instead was REJECTED: it
        needs a protocol change, it puts the worker on the coordinator's socket
        BEFORE the gate has passed — weakening the very property being enforced —
        and it re-opens the `IDENTITY_FIELDS` hazard the `RegisterMessage`-echo
        rejection already records."""
        if not (deadline_s > 0.0 and math.isfinite(deadline_s)):
            raise ValueError(
                "release_deadline must be a POSITIVE FINITE number of seconds "
                f"(got {deadline_s!r}); an absent or infinite deadline turns the "
                "barrier into an unbounded park with no terminal state")
        started = time.time()
        self._emit_session_event(
            "SESSION_RELEASE_WAIT", run_nonce=run_nonce,
            release_path=release_path, deadline_s=deadline_s)
        while True:
            try:
                with open(release_path, "r", encoding="utf-8") as fh:
                    content = fh.read().strip()
            except OSError:
                content = None
            if content is not None:
                if content == run_nonce:
                    self._emit_session_event(
                        "SESSION_RELEASED", run_nonce=run_nonce,
                        release_path=release_path,
                        waited_s=round(time.time() - started, 3))
                    return
                # A file whose content is some OTHER run's nonce is a stale
                # release and is NOT a release. Reported once per poll would be
                # noise; it is reported when the deadline expires, below.
            waited = time.time() - started
            if waited >= deadline_s:
                self._emit_session_event(
                    "SESSION_RELEASE_TIMEOUT", run_nonce=run_nonce,
                    release_path=release_path, waited_s=round(waited, 3),
                    observed=content)
                raise SessionReleaseTimeout(
                    f"no release token for run nonce {run_nonce!r} appeared at "
                    f"{release_path!r} within {deadline_s}s (observed "
                    f"{content!r}); refusing to REGISTER — the 25/25 worker-log "
                    f"sentinel gate has not passed, and a worker that registers "
                    f"anyway destroys the ordering property the gate exists to "
                    f"enforce")
            if self._stop.wait(min(poll_s, max(0.0, deadline_s - waited))):
                self._emit_session_event(
                    "SESSION_RELEASE_ABORTED", run_nonce=run_nonce,
                    release_path=release_path,
                    waited_s=round(time.time() - started, 3))
                raise SessionReleaseTimeout(
                    "worker was stopped while waiting for the session release "
                    f"token at {release_path!r}")

    def recovery_budget_s(self) -> float:
        """§14 bound, validated POSITIVE FINITE exactly as the coordinator
        validates `worker_admission_timeout` itself."""
        if self._recovery_budget_s is None:
            self._recovery_budget_s = default_recovery_budget_s()
        budget = self._recovery_budget_s
        if not (budget > 0.0 and math.isfinite(budget)):
            raise ValueError(
                "recovery_budget_s must be a POSITIVE FINITE number of seconds "
                f"(got {budget!r})")
        return budget

    # ----- connection / handshake ------------------------------------------
    def connect(self, timeout: Optional[float] = None) -> None:
        """[DEFECT A R2 §15-B] Establish ONE session socket.

        `timeout` is the RECOVERY DEADLINE, and only the recovery caller passes
        it. Without it `socket.create_connection` blocks in the OS connect for as
        long as the kernel allows: a *refused* route returns immediately (which
        is why the original A8 passed), but a BLACK-HOLED route blocks for
        minutes, and while blocked this worker cannot inspect
        `_recovery_spent_s`, `remaining` or `_stop`. That made the §14 budget
        bookkeeping rather than an enforced wall-clock bound.

        With `timeout` set, the OS connect is capped at what is left of the
        recovery budget and a `socket.timeout` (an `OSError`, so already inside
        `TRANSPORT_EXCEPTIONS`) is an ordinary failed recovery attempt: charged,
        backed off, retried while budget remains.

        The socket is returned CARRYING that timeout on purpose — `_recover_session`
        re-uses it to bound the REGISTER send (§15-C) and clears it back to
        blocking before the restored session is served, so the certified session
        loop never gains a socket timeout. The first-startup path passes nothing
        and keeps its original unbounded behaviour byte-for-byte.
        """
        if timeout is None:
            sock = socket.create_connection((self.host, self.port))
        else:
            sock = socket.create_connection((self.host, self.port), timeout=timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.conn = MinerFramedSocket(sock)

    def _build_register_message(self) -> RegisterMessage:
        info = self.gpu_info
        assert info is not None, "gpu_info must be resolved before register"
        return RegisterMessage(
            worker_id=self.worker_id,
            hostname=self.hostname,
            gpu_id=self.gpu_id,
            gpu_name=info.gpu_name,
            backend=info.backend,
            vram_bytes=info.vram_bytes,
            capabilities={
                # EXACT concrete variants (B4) — validated, not base x suffix.
                "supported_variants": supported_variants(),
                "seed_caps": dataclasses.asdict(self.caps),
            },
            # [U-34 (b), v6 2.2] only with a token; PROTO `to_dict` drops both
            # keys when `allocation_id` is empty, so no-token bytes are today's.
            **({"allocation_id": self.allocation_id, "incarnation": self.incarnation}
               if self.allocation_id else {}),
        )

    def register(self) -> None:
        if self.gpu_info is None:
            self.gpu_info = detect_gpu(self.device_index)
            warm_gpu(self.device_index)
            runtime_selfcheck("after_warm_gpu")
        msg = self._build_register_message()
        # [DEFECT A §13] FROZEN COHORT REMAINS AUTHORITY. The first registration
        # freezes the identity this worker was admitted under — worker_id, node
        # identity, gpu/device identity, backend, VRAM, supported variants, seed
        # caps. Every reconnect re-sends THAT frame verbatim, and an identity that
        # has drifted fails closed instead of re-registering as something else.
        # No cohort expansion, and no reconnect that quietly changes what the
        # coordinator admitted.
        frame = identity_projection(msg)
        if self._identity_frame is None:
            self._identity_frame = frame
        elif frame != self._identity_frame:
            changed = sorted(
                k for k in set(frame) | set(self._identity_frame)
                if frame.get(k) != self._identity_frame.get(k))
            self._emit_session_event(
                "IDENTITY_REFUSED", changed_fields=changed,
                reason="capability identity differs from the frozen registration")
            raise WorkerIdentityChanged(
                f"reconnect identity for {self.worker_id} differs from the frozen "
                f"cohort registration in {changed}; refusing to re-register "
                f"(Beta §13 — the frozen cohort remains authority)")
        if self.allocation_id:
            # v6 3.5: confirmation belongs to the session; a new REGISTER starts
            # unacknowledged.
            self.boundary_acked = False
        self._send(msg)
        if self.allocation_id:
            # v6 3.1 [v3 Q1]: the idle timer starts at EVERY allocation-mode
            # REGISTER, whatever led to it.
            self._idle_arm()

    # ----- [U-34 (b), v6 3.1] idle timer: its own clock, never a socket timeout
    def _idle_arm(self) -> None:
        with self._idle_lock:
            if self._idle_timer is not None:
                self._idle_timer.cancel()
            self._idle_gen += 1
            gen = self._idle_gen
            t = threading.Timer(float(self.idle_limit_s), self._idle_expired, args=(gen,))
            t.daemon = True
            t.name = f"miner-idle-g{gen}"
            self._idle_timer = t
        t.start()

    def _idle_disarm(self) -> None:
        with self._idle_lock:
            self._idle_gen += 1
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None

    def idle_armed(self) -> bool:
        with self._idle_lock:
            return self._idle_timer is not None

    def _idle_expired(self, gen: int) -> None:
        with self._idle_lock:
            if gen != self._idle_gen:
                return
            self._idle_timer = None
        self._emit_session_event("IDLE_LIMIT", idle_limit_s=self.idle_limit_s,
                                 allocation_id=self.allocation_id)
        self.shutdown(cause=STOP_CAUSE_IDLE_LIMIT)

    # ----- send helper (serialized) ----------------------------------------
    def _send(self, msg: MinerBaseMessage) -> None:
        assert self.conn is not None, "not connected"
        with self._send_guard:
            self.conn.send_msg(msg)

    # ----- heartbeat -------------------------------------------------------
    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_interval):
            try:
                self._send(
                    MinerHeartbeatMessage(
                        worker_id=self.worker_id,
                        stripes_done=self.stripes_done,
                        stripes_error=self.stripes_error,
                        current_stripe_id=self.current_stripe_id,
                        busy=(self.state == "mining"),
                    )
                )
            except Exception:
                break

    # ----- stripe handling -------------------------------------------------
    def _executor_for(self) -> ExecutorFn:
        if self._executor is not None:
            return self._executor
        raise RuntimeError("no executor configured")

    def handle_stripe(self, assign: StripeAssignMessage) -> None:
        """Partition a stripe, run each sub-stripe, stream results. A sub-stripe
        failure emits a well-formed stripe_error and stops THIS stripe; the daemon
        stays alive (TB Q3: retry is the coordinator's job)."""
        self.state = "mining"
        self.current_stripe_id = assign.stripe_id
        self.progress = 0.0
        t0 = time.time()

        backend = self.gpu_info.backend if self.gpu_info else "cuda"
        cap = select_seed_cap(backend, assign.family_name, self.caps)
        seed_count = assign.seed_count or self.default_stripe_seeds
        subs = partition_stripe(assign.seed_start, seed_count, cap)
        executor = self._executor_for()

        # ---- [H1/H2 §A] STRIPE LIFECYCLE, OPENED --------------------------
        # `perf_counter` for every duration and `time.time()` only as a WALL
        # LABEL: a clock step must not be able to manufacture or destroy a
        # measured interval, and every decision rule below is a duration.
        _mono0 = time.perf_counter()
        # [R1-A] THE STRIPE IS OWNED BY THE THREAD EXECUTING IT. The baseline is
        # this thread's slot, and the identity is stored so every later charge —
        # including one taken from the session-end path — reads the same slot.
        _send_tid = threading.get_ident()
        _send_base = (self.conn.send_accounting(thread_id=_send_tid)
                      if self.conn is not None else None)
        _hb_tid = self._heartbeat_thread_id()
        _hb_base = (self.conn.send_accounting(thread_id=_hb_tid)
                    if (self.conn is not None and _hb_tid is not None) else None)
        acct: Dict[str, Any] = {
            "stripe_id": assign.stripe_id,
            "family_name": assign.family_name,
            "sub_count": len(subs),
            "began_wall": t0,
            "began_mono": _mono0,
            # Cumulative, in-loop. `compute_s` is time inside the executor;
            # `send_s` is wall time inside `_send`. Under H1 `compute_s` grows;
            # under H2 `stripe_send_stall_s` does. They cannot both be small
            # while the stripe takes 300 s — a third outcome, named in the
            # report and reported as `unattributed_s`.
            "compute_s": 0.0,
            "send_s": 0.0,
            "subs_computed": 0,
            "subs_sent": 0,
            "compute_done": False,
            "send_done": False,
            "outcome": None,
            # [R1-A] THREAD-OWNED SEND-PATH STALL, in its two components and
            # their sum. `None` = no socket to read a baseline from, so this is
            # UNOBSERVED for this stripe. Never 0.0 (VIR-5).
            "stripe_send_syscall_s": (None if _send_base is None else 0.0),
            "stripe_send_lock_wait_s": (None if _send_base is None else 0.0),
            "stripe_send_stall_s": (None if _send_base is None else 0.0),
            "stripe_send_syscall_max_s": (None if _send_base is None else 0.0),
            "stripe_send_lock_wait_max_s": (None if _send_base is None else 0.0),
            "stripe_send_calls": (None if _send_base is None else 0),
            # The heartbeat thread's syscall time over this stripe's interval —
            # REPORTED so the separation is checkable, and NEVER added in.
            # `None` = the heartbeat thread has not started, i.e. UNOBSERVED.
            "heartbeat_send_syscall_s": (None if _hb_base is None else 0.0),
            "_send_base": _send_base,
            "_send_tid": _send_tid,
            "_hb_base": _hb_base,
        }
        self._stripe_acct = acct
        _charge_send = self._charge_stripe_send
        self._emit_stripe_event(
            "STRIPE_BEGIN", stripe_id=assign.stripe_id,
            family_name=assign.family_name, sub_count=len(subs),
            seed_start=assign.seed_start, seed_count=seed_count,
            wall=t0, mono=_mono0)

        survivors_total = 0
        # [S172 D6] Effective-threshold provenance for the stripe roll-up. Every
        # sub-stripe of one stripe runs the same kernel with the same threshold,
        # so a disagreement is a real defect — collected as a set and reported,
        # never averaged or silently reduced to the first value seen.
        effective_seen: List[float] = []
        for sub in subs:
            self.current_sub_index = sub.sub_index
            _c0 = time.perf_counter()
            try:
                outcome = executor(assign, sub.seed_start, sub.seed_count)
            except (NotImplementedError, ResidueError, ThresholdContractError,
                    GeneratorPhaseUnsupportedError,
                    GeneratorPhaseNotPermittedError) as e:
                # Non-retryable: uncovered family, unresolved/mismatched window,
                # or [BRIEF I] a generator_phase the variant's ABI cannot carry.
                # The last is deterministic — another worker would fail
                # identically — so it must never consume the one certified
                # hybrid retry.
                acct["compute_s"] = round(
                    acct["compute_s"] + (time.perf_counter() - _c0), 6)
                self._fail_stripe(assign, sub, e, retryable=False)
                return
            except Exception as e:
                acct["compute_s"] = round(
                    acct["compute_s"] + (time.perf_counter() - _c0), 6)
                self._fail_stripe(assign, sub, e, retryable=True)
                return
            acct["compute_s"] = round(
                acct["compute_s"] + (time.perf_counter() - _c0), 6)
            acct["subs_computed"] += 1
            if acct["subs_computed"] >= len(subs) and not acct["compute_done"]:
                # [H1/H2 §A decision rule] EVERY KERNEL FOR THIS STRIPE HAS
                # RETURNED. Emitted from inside the loop, after the LAST
                # executor call, because compute and send interleave per
                # sub-stripe — there is no separate compute phase to sit after.
                acct["compute_done"] = True
                _charge_send()
                self._emit_stripe_event(
                    "STRIPE_COMPUTE_DONE", stripe_id=assign.stripe_id,
                    compute_s=acct["compute_s"],
                    subs_computed=acct["subs_computed"],
                    sub_count=len(subs),
                    send_s=acct["send_s"],
                    stripe_send_stall_s=acct["stripe_send_stall_s"],
                    mono=time.perf_counter())

            survivors_total += outcome.count
            eff = getattr(outcome, "effective_threshold", None)
            if eff is not None:
                effective_seen.append(float(eff))
            _s0 = time.perf_counter()
            try:
                self._send(self._build_sub_result(assign, sub, outcome))
            finally:
                # In the `finally`: a send that dies mid-frame blocked for
                # however long it blocked, and erasing that on the failure path
                # would remove the measurement exactly when it matters most.
                acct["send_s"] = round(
                    acct["send_s"] + (time.perf_counter() - _s0), 6)
                _charge_send()
            acct["subs_sent"] += 1
            if acct["subs_sent"] >= len(subs) and not acct["send_done"]:
                # [H1/H2 §A decision rule · R1-A] THE LAST SUB-STRIPE RESULT IS
                # OFF THE WORKER. `stripe_send_stall_s` is the cumulative
                # seconds THIS STRIPE'S EXECUTION THREAD spent unable to make
                # send progress — inside the syscall, or waiting for the lock
                # behind a thread that is itself inside the syscall. It is the
                # field that separates "still computing" from "blocked writing
                # to a coordinator that is not reading", and the heartbeat's own
                # syscall time is reported beside it rather than inside it.
                acct["send_done"] = True
                self._emit_stripe_event(
                    "STRIPE_SEND_DONE", stripe_id=assign.stripe_id,
                    substripes_sent=acct["subs_sent"],
                    send_s=acct["send_s"],
                    stripe_send_stall_s=acct["stripe_send_stall_s"],
                    stripe_send_syscall_s=acct["stripe_send_syscall_s"],
                    stripe_send_lock_wait_s=acct["stripe_send_lock_wait_s"],
                    stripe_send_syscall_max_s=acct["stripe_send_syscall_max_s"],
                    stripe_send_lock_wait_max_s=acct[
                        "stripe_send_lock_wait_max_s"],
                    heartbeat_send_syscall_s=acct["heartbeat_send_syscall_s"],
                    compute_s=acct["compute_s"],
                    mono=time.perf_counter())
            self.progress = (sub.sub_index + 1) / len(subs) if subs else 1.0

        self.stripes_done += 1
        self.state = "idle"
        self.current_sub_index = -1
        distinct_eff = sorted(set(effective_seen))
        if len(distinct_eff) > 1:
            # Not silently reduced: a stripe whose sub-stripes filtered at
            # different thresholds is a defect, and the roll-up must not paper
            # over it by reporting one of them as "the" effective value.
            logger.error(
                "stripe %s sub-stripes filtered at DIFFERENT thresholds %r — "
                "reporting no single effective value (S172 D6 provenance)",
                assign.stripe_id, distinct_eff)
        try:
            self._send(
                StripeCompleteMessage(
                    worker_id=self.worker_id,
                    stripe_id=assign.stripe_id,
                    substripes_done=len(subs),
                    survivors_total=survivors_total,
                    elapsed_s=round(time.time() - t0, 3),
                    effective_threshold=(distinct_eff[0]
                                         if len(distinct_eff) == 1 else None),
                )
            )
        finally:
            # [H1/H2 §A] STRIPE_END on the completion path, in a `finally` so a
            # StripeComplete that dies on a dead socket still retires the
            # accounting — that failure is precisely the case whose send-block
            # figure a forensic needs.
            self._close_stripe("complete", survivors_total=survivors_total,
                               elapsed_s=round(time.time() - t0, 3))

    def _fail_stripe(self, assign, sub, exc, *, retryable: bool) -> None:
        self.stripes_error += 1
        self.state = "idle"
        self.current_sub_index = -1
        try:
            self._send(
                StripeErrorMessage(
                    worker_id=self.worker_id,
                    stripe_id=assign.stripe_id,
                    sub_index=sub.sub_index,
                    error=str(exc),
                    traceback=traceback.format_exc(),
                    retryable=retryable,
                )
            )
        finally:
            # [H1/H2 §A] Same discipline on the failure path: the accounting is
            # retired whether or not the error frame reached the coordinator.
            self._close_stripe("failed", retryable=retryable,
                               failed_sub_index=sub.sub_index,
                               exc_class=type(exc).__name__)

    def _build_sub_result(
        self, assign: StripeAssignMessage, sub: SubStripe, outcome: SubStripeOutcome
    ) -> SubStripeResultMessage:
        """Size-based inline/spool (B2). Hash/size are over the canonical
        payload_bytes; inline carries the SAME logical payload_obj."""
        payload_obj, payload_bytes = build_substripe_payload_bytes(
            assign.stripe_id, sub.sub_index, sub.seed_start, sub.seed_count,
            outcome.survivors,
        )
        sha = hashlib.sha256(payload_bytes).hexdigest()
        size = len(payload_bytes)

        candidate = SubStripeResultMessage(
            worker_id=self.worker_id,
            stripe_id=assign.stripe_id,
            sub_index=sub.sub_index,
            seed_start=sub.seed_start,
            seed_count=sub.seed_count,
            survivor_count=outcome.count,
            inline=payload_obj,
            size_bytes=size,
            sha256=sha,
            # [S172 D6] provenance rides the result envelope, NOT the canonical
            # payload_bytes — the spool/inline byte schema and its sha256 are
            # unchanged (D5 contract untouched).
            effective_threshold=getattr(outcome, "effective_threshold", None),
        )
        # Size-based (NOT count-based) inline/spool, WITHOUT framing a known-large
        # candidate (B2 v3): if the payload alone already meets the ceiling, spool
        # straight away — never call message_to_bytes on it (encode_frame raises a
        # ValueError past MAX_FRAME_BYTES, which would abort stripe handling). Only
        # frame to measure when the payload is safely small; a framing ValueError
        # is itself a "must spool" signal, not a failure.
        should_spool = len(payload_bytes) >= INLINE_BYTE_LIMIT
        if not should_spool:
            try:
                should_spool = len(message_to_bytes(candidate)) > INLINE_BYTE_LIMIT
            except ValueError:
                should_spool = True
        if not should_spool:
            return candidate

        # Spool: write the exact payload_bytes atomically, clear inline.
        spool_path = spool_payload_atomic(
            self.miner_output_dir, assign.stripe_id, sub.sub_index, sha, payload_bytes
        )
        candidate.inline = None
        candidate.spool_path = spool_path
        return candidate

    # ----- control loop ----------------------------------------------------
    def serve_forever(self) -> None:
        """[DEFECT A §10] Serve transport SESSIONS, not one socket.

        A session ends for exactly one of three causes, and they no longer share
        an exit: an explicit `shutdown` frame and a signal both end the daemon,
        while a transport loss with `_stop` clear is recovered. See
        `_run_session` for the classification and `_recover_session` for §§11-14.
        """
        assert self.conn is not None, "call connect() + register() first"
        try:
            while True:
                outcome = self._run_session()
                if outcome.cause == SESSION_END_TRIAL_COMPLETE:
                    # [U-34 (b), v6 3.1] the session ended on an accepted
                    # `trial_complete`: the bounded post-completion dial, then
                    # serve the next session. `_stop` was never set.
                    if self._post_completion_dial():
                        continue
                    return
                if outcome.recoverable and self.allocation_id:
                    # v6 3.1: recovery re-arms the timer at its REGISTER.
                    self._idle_disarm()
                if not outcome.recoverable:
                    # EXPLICIT SHUTDOWN or SIGNAL (or a §13 identity refusal):
                    # exit, NO reconnect. This is the branch A6 gates.
                    self._emit_session_event(
                        "SESSION_END", classification=outcome.cause,
                        exc_class=outcome.exc_class,
                        reconnect_attempted=False,
                        assignment_active_at_loss=outcome.assignment_active,
                        # [H1/H2 §A] THE FIELD THAT CAN ACTUALLY VARY HERE.
                        # `assignment_active_at_loss` is structurally always
                        # False on this path (forensic §4.2): `_run_session` is
                        # serial, so a `shutdown` frame is dequeued only after
                        # `handle_stripe` has returned and set `idle`. The stripe
                        # accounting is not subject to that constraint — `last`
                        # carries the terminal stripe's compute/send split, which
                        # is exactly the quantity attempt 6 could not recover.
                        stripe_accounting=self.stripe_accounting_snapshot())
                    return
                if not self._recover_session(outcome):
                    return
        finally:
            self.shutdown()

    def _run_session(self) -> SessionOutcome:
        """Run ONE transport session to its end and classify why it ended."""
        self._start_heartbeat()
        while not self._stop.is_set():
            conn = self.conn
            if conn is None:
                # shutdown() ran concurrently (signal path closes the socket and
                # clears the handle); that is a stop, never a transport loss.
                break
            try:
                msg = conn.recv_msg()
            except TRANSPORT_EXCEPTIONS as e:
                return self._classify_session_end(e)
            if self.allocation_id:
                # v6 3.1: the first frame from a coordinator stops the idle timer.
                self._idle_disarm()
            try:
                self._dispatch(msg)
            except SEND_TRANSPORT_EXCEPTIONS as e:
                # The loss surfaced on a SEND — the socket died while this worker
                # was streaming results for an ACTIVE assignment. Before Defect A
                # this propagated straight out of `serve_forever` as an uncaught
                # traceback; it is the same transport loss and is classified as
                # one. What happens to the abandoned assignment is F1/F2's call,
                # never this worker's (§11).
                return self._classify_session_end(e)
            if self._session_end_cause is not None:
                # [U-34 (b), v6 3.1] one new outcome: an accepted trial_complete.
                cause, self._session_end_cause = self._session_end_cause, None
                return SessionOutcome(cause=cause)
        return SessionOutcome(
            cause=self._stop_cause or STOP_CAUSE_EXPLICIT_SHUTDOWN,
            assignment_active=(self.state == "mining"),
            stripe_id=self.current_stripe_id,
            sub_index=self.current_sub_index,
        )

    def _classify_session_end(self, exc: BaseException) -> SessionOutcome:
        """THE §10 DISCRIMINATOR. A transport exception alone does not authorise a
        reconnect — `_stop` must also be clear. If `_stop` is set, a `shutdown`
        frame or a signal already decided this daemon is finished, and the dying
        socket is a CONSEQUENCE of that decision, not a reason to re-register."""
        cause = (self._stop_cause or STOP_CAUSE_EXPLICIT_SHUTDOWN
                 if self._stop.is_set() else SESSION_END_TRANSPORT_LOSS)
        return SessionOutcome(
            cause=cause,
            exc_class=type(exc).__name__,
            exc_text=str(exc),
            assignment_active=(self.state == "mining"),
            stripe_id=self.current_stripe_id,
            sub_index=self.current_sub_index,
        )

    def _start_heartbeat(self) -> None:
        """Bind a heartbeat thread to the CURRENT session. `_heartbeat_loop`
        breaks out when its send fails, so a recovered session needs a live
        thread again; a thread that survived the loss keeps serving the new
        socket and is not duplicated."""
        if self._hb_thread is not None and self._hb_thread.is_alive():
            return
        self._hb_thread = threading.Thread(
            target=self._heartbeat_loop,
            name=f"miner-heartbeat-g{self.session_generation}", daemon=True)
        self._hb_thread.start()

    # ----- [DEFECT A §§11-14] session recovery ------------------------------
    def _abandon_assignment_no_replay(self, outcome: SessionOutcome) -> None:
        """§11 NO STALE-WORK REPLAY. Reconnect is TRANSPORT recovery, not
        ASSIGNMENT recovery. The in-flight assignment is dropped here and nowhere
        remembered: this worker does not re-send the `SubStripeResult` whose write
        failed, does not resume the stripe from private state, does not declare
        the old assignment complete, and does not create a retry for itself. The
        certified F1/F2 machinery alone decides the abandoned assignment —
        constant-phase loss is terminal, a hybrid first loss earns the one
        certified retry on an alternate worker, a hybrid second loss is terminal.
        The worker comes back IDLE and waits for new dispatch."""
        self.state = "idle"
        self.current_stripe_id = ""
        self.current_sub_index = -1
        self.progress = 0.0
        if outcome.assignment_active:
            self._emit_session_event(
                "ASSIGNMENT_ABANDONED", stripe_id=outcome.stripe_id,
                sub_index=outcome.sub_index, replayed=False,
                authority="F1/F2 decides the abandoned assignment (Beta §11)")

    def _close_dead_session(self) -> None:
        """Drop the dead socket WITHOUT setting `_stop` (which `shutdown()` would
        do) and without opening a second one — §12's one-live-socket rule."""
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def _backoff_delay(self, attempt: int) -> float:
        ceiling = max(RECONNECT_BACKOFF_INITIAL_S,
                      self.recovery_budget_s() / RECONNECT_BACKOFF_BUDGET_DIVISOR)
        return min(RECONNECT_BACKOFF_INITIAL_S * (2 ** max(0, attempt - 1)), ceiling)

    def _recover_session(self, outcome: SessionOutcome) -> bool:
        """Re-establish ONE session for the SAME identity. True if serving may
        resume, False if the daemon must exit (bound exhausted, stop raised, or a
        §13 identity refusal). Gates A1/A3/A4/A5/A7/A8."""
        self._abandon_assignment_no_replay(outcome)
        self._emit_session_event(
            "TRANSPORT_LOSS", classification=SESSION_END_TRANSPORT_LOSS,
            exc_class=outcome.exc_class, exc_text=outcome.exc_text,
            assignment_active_at_loss=outcome.assignment_active,
            stripe_id_at_loss=outcome.stripe_id,
            # [H1/H2 §A] On the TRANSPORT_LOSS path `assignment_active_at_loss`
            # is genuinely informative (the loss can surface mid-`_dispatch`),
            # and `inflight` is non-null here — so this record carries both the
            # live stripe's accumulated block time and the last finished one.
            stripe_accounting=self.stripe_accounting_snapshot(),
            recovery_spent_s=round(self._recovery_spent_s, 3))
        self._close_dead_session()

        if not self.reconnect_enabled:
            # A2's control: the fix disabled. The worker exits exactly as it did
            # before Defect A, so admission is short and the certified
            # `worker_admission_timeout` decides the trial — untouched.
            self._emit_session_event("RECONNECT_DISABLED", reconnect_attempted=False)
            return False

        budget = self.recovery_budget_s()
        attempt = 0
        while True:
            if self._stop.is_set():
                # A shutdown frame or signal landed mid-recovery: stop wins.
                self._emit_session_event(
                    "RECONNECT_ABANDONED", reason=self._stop_cause or "stop_set",
                    attempt=attempt)
                return False
            remaining = budget - self._recovery_spent_s
            if remaining <= 0.0:
                # §14 exhaustion: exit cleanly. No immortal orphan that could
                # attach to a later, unrelated trial. Gate A8.
                self._emit_session_event(
                    "RECONNECT_EXHAUSTED", attempts=attempt,
                    recovery_budget_s=budget,
                    recovery_spent_s=round(self._recovery_spent_s, 3),
                    reconnect_success=False)
                return False

            delay = min(self._backoff_delay(attempt + 1), remaining)
            waited_from = time.monotonic()
            stopped = self._stop.wait(delay)
            self._recovery_spent_s += time.monotonic() - waited_from
            if stopped:
                self._emit_session_event(
                    "RECONNECT_ABANDONED", reason=self._stop_cause or "stop_set",
                    attempt=attempt)
                return False

            # [DEFECT A R2 §15-A] POST-BACKOFF EXHAUSTION RE-CHECK. The wait above
            # is itself charged, so a remaining allowance that the backoff has
            # just consumed leaves nothing to spend on another attempt. Without
            # this the loop would proceed into a fresh `connect()` with a
            # remaining budget of zero — a boundary violation on its own, and the
            # first half of what made §14 accounting rather than enforcement.
            # Gate A8-B1.
            remaining = budget - self._recovery_spent_s
            if remaining <= 0.0:
                self._emit_session_event(
                    "RECONNECT_EXHAUSTED", attempts=attempt,
                    recovery_budget_s=budget,
                    recovery_spent_s=round(self._recovery_spent_s, 3),
                    reconnect_success=False)
                return False

            attempt += 1
            self.reconnect_attempts_total += 1
            t0 = time.monotonic()
            try:
                # §15-B: the recovery connect is BOUNDED by what is left of the
                # budget, so a black-holed route cannot block past the deadline.
                self.connect(timeout=remaining)
                # §15-C: connection AND registration together stay inside the one
                # allowance — the REGISTER send does not earn a fresh unlimited
                # blocking interval just because `connect()` returned near the
                # deadline. The residual is what the connect did not use.
                register_allowance = remaining - (time.monotonic() - t0)
                if register_allowance <= 0.0:
                    raise socket.timeout(
                        "recovery deadline reached after connect, before REGISTER")
                assert self.conn is not None
                self.conn.sock.settimeout(register_allowance)
                self.register()
                # RESTORE ORDINARY BLOCKING BEHAVIOUR before the session is
                # served. A lingering socket timeout would make the certified read
                # loop raise `socket.timeout` on any quiet interval, and that
                # exception is classified as a TRANSPORT LOSS — an idle worker
                # would reconnect in a loop. The deadline binds recovery ONLY; the
                # restored session must behave exactly as a first session does.
                self.conn.sock.settimeout(None)
            except WorkerIdentityChanged:
                # §13 fail-closed. Not retryable: the identity, not the socket,
                # is what the coordinator refused. Gate A7.
                self._recovery_spent_s += time.monotonic() - t0
                self._close_dead_session()
                self._emit_session_event(
                    "SESSION_END", classification=SESSION_END_IDENTITY_REFUSED,
                    reconnect_attempted=True, attempt=attempt,
                    reconnect_success=False)
                return False
            except TRANSPORT_EXCEPTIONS as e:
                # §12: a coordinator that rejects the duplicate registration
                # races the eviction of the old socket and simply drops this new
                # one, so the refusal ARRIVES as a transport failure. It is a
                # retryable session-establishment condition: back off and try the
                # SAME identity again. Never force-replace, never hold a second
                # live socket. Gate A5.
                self._recovery_spent_s += time.monotonic() - t0
                self._close_dead_session()
                self._emit_session_event(
                    "RECONNECT_FAILED", attempt=attempt,
                    attempts_total=self.reconnect_attempts_total,
                    exc_class=type(e).__name__, exc_text=str(e),
                    reconnect_success=False,
                    recovery_spent_s=round(self._recovery_spent_s, 3))
                continue

            self._recovery_spent_s += time.monotonic() - t0
            self.session_generation += 1
            self._emit_session_event(
                "RECONNECTED", attempt=attempt,
                attempts_total=self.reconnect_attempts_total,
                reconnect_success=True, resumed_state="idle",
                recovery_spent_s=round(self._recovery_spent_s, 3))
            return True

    # ----- [U-34 (b), design v6 3.1, 3.5, 6.1] the trial boundary ----------
    def _post_completion_dial(self) -> bool:
        """v6 3.1 [v3 Q1]: the dial after an accepted `trial_complete`, BOUNDED by
        what is left of the recovery budget (after the boundary's reset), with
        REGISTER under the residue, then the socket timeout cleared (as
        `_recover_session` does). Its own small routine: `_recover_session` stays
        byte-identical. The dial and REGISTER are charged; a failure is ordinary
        Defect A recovery."""
        self._close_dead_session()
        if self._stop.is_set():
            return False
        budget = self.recovery_budget_s()
        remaining = budget - self._recovery_spent_s
        t0 = time.monotonic()
        try:
            if remaining <= 0.0:
                raise socket.timeout("no recovery allowance left for the "
                                     "post-completion dial")
            self.connect(timeout=remaining)
            allowance = remaining - (time.monotonic() - t0)
            if allowance <= 0.0:
                raise socket.timeout("recovery deadline reached after the "
                                     "post-completion connect, before REGISTER")
            assert self.conn is not None
            self.conn.sock.settimeout(allowance)
            self.register()
            self.conn.sock.settimeout(None)
        except WorkerIdentityChanged:
            self._recovery_spent_s += time.monotonic() - t0
            self._close_dead_session()
            self._emit_session_event(
                "SESSION_END", classification=SESSION_END_IDENTITY_REFUSED,
                reconnect_attempted=True, reconnect_success=False,
                after=SESSION_END_TRIAL_COMPLETE)
            return False
        except TRANSPORT_EXCEPTIONS as e:
            self._recovery_spent_s += time.monotonic() - t0
            self._close_dead_session()
            self._emit_session_event(
                "POST_COMPLETION_DIAL_FAILED", exc_class=type(e).__name__,
                exc_text=str(e), recovery_spent_s=round(self._recovery_spent_s, 3))
            if self.allocation_id:
                self._idle_disarm()
            return self._recover_session(SessionOutcome(
                cause=SESSION_END_TRANSPORT_LOSS, exc_class=type(e).__name__,
                exc_text=str(e)))
        self._recovery_spent_s += time.monotonic() - t0
        self.session_generation += 1
        self._emit_session_event(
            "POST_COMPLETION_REGISTERED", reconnect_success=True,
            recovery_spent_s=round(self._recovery_spent_s, 3))
        return True

    def _boundary_verdict(self, msg: Any) -> Tuple[str, str]:
        """v6 3.5 the worker's rule, rows 1-5. PURE: changes nothing. Returns
        (outcome, why) with outcome in applied/repeat/refused."""
        if not self.allocation_id:
            return "refused", "worker has no allocation token"
        aid = getattr(msg, "allocation_id", None)
        if aid != self.allocation_id:                                     # row 1
            return "refused", f"another allocation_id {aid!r}"
        seq = getattr(msg, "boundary_seq", None)
        run_id = getattr(msg, "run_id", None)
        prev = getattr(msg, "prev_run_id", None)
        tn = getattr(msg, "trial_number", None)
        if (not isinstance(seq, int) or isinstance(seq, bool) or seq < 0     # row 2
                or not isinstance(run_id, str) or not isinstance(prev, str)
                or not isinstance(tn, int) or isinstance(tn, bool)
                or (seq > 0 and not run_id)):
            return "refused", "malformed boundary tuple"
        if self.state != "idle":
            # `current_stripe_id` is NOT tested: `handle_stripe` leaves the last
            # finished stripe's id there with state `idle`; the apply clears it.
            return "refused", (f"not idle (state {self.state!r}, stripe "
                               f"{self.current_stripe_id!r})")
        tup = {"allocation_id": aid, "boundary_seq": seq, "run_id": run_id,
               "trial_number": tn, "prev_run_id": prev}
        ap = self.applied_tuple
        if seq == ap["boundary_seq"]:
            if tup == ap:                                                 # row 3
                return "repeat", ""
            return "refused", "applied seq with a different tuple"        # row 5
        if seq == ap["boundary_seq"] + 1:
            if prev != ap["run_id"]:
                return "refused", f"prev_run_id {prev!r} does not continue {ap['run_id']!r}"
            if run_id != self.admitted_run_id:
                return "refused", (f"run_id {run_id!r} is not the admitted run "
                                   f"{self.admitted_run_id!r}")
            if run_id in self.applied_run_ids:
                return "refused", f"run_id {run_id!r} already applied"
            return "applied", ""                                          # row 4
        return "refused", f"seq {seq} vs applied {ap['boundary_seq']}"   # row 5

    def _kernel_action_prepare(self, seq: int) -> Optional[str]:
        """[s398a X4] The one step of the kernel action that can fail: make the
        NEW empty per_trial cache folder. Runs before any state change; changes no
        worker state (a failure raises `KernelActionFailed`, nothing recorded)."""
        if self.kernel_action != "per_trial":
            return None
        folder = os.path.join(
            self.kernel_cache_root,
            f"u34_{self.allocation_id}_i{self.incarnation}_s{seq}_{os.getpid()}_"
            f"{os.urandom(4).hex()}")
        try:
            os.makedirs(folder, exist_ok=False)
        except OSError as e:
            raise KernelActionFailed(
                e.errno, f"per_trial cache folder not made under "
                f"{self.kernel_cache_root!r}: {type(e).__name__}: {e}") from e
        return folder

    def _kernel_action_run(self, seq: int) -> None:
        """v6 6.1: `keep` changes nothing; `per_trial` empties the in-memory kernel
        table (only if the sieve module is already loaded: never imported here)
        and points CUPY_CACHE_DIR at a NEW empty folder. [s398a X4] the folder is
        the one `_kernel_action_prepare` made for this seq (made here if none
        was prepared); the one-shot slot is consumed."""
        prepared = getattr(self, "_prepared_kernel_folder", None)
        self._prepared_kernel_folder = None
        if self.kernel_action == "per_trial":
            folder = (prepared[1] if prepared is not None and prepared[0] == seq
                      else self._kernel_action_prepare(seq))
            sgw = sys.modules.get("sieve_gpu_worker")
            if sgw is not None and isinstance(getattr(sgw, "_kernel_cache", None), dict):
                sgw._kernel_cache.clear()
            os.environ["CUPY_CACHE_DIR"] = folder
            self.cache_dir = folder
        self.kernel_action_seq = seq
        self.kernel_actions_run += 1

    def _apply_boundary(self, msg: Any) -> None:
        """Row 4 apply, once, AFTER every check passed (v6 3.5).
        [s398a X4] The fallible step of the kernel action (the cache folder) runs
        BEFORE any state change: a failed attempt leaves the recovery budget, the
        applied tuple and the counters as they were, and raises
        `KernelActionFailed`. The rest of the action (no failure path) commits at
        its original place."""
        seq = int(msg.boundary_seq)
        folder = self._kernel_action_prepare(seq)     # [s398a X4] may raise; nothing changed
        self._prepared_kernel_folder = (seq, folder)  # consumed by _kernel_action_run
        self._recovery_spent_s = 0.0                  # decision 1 (Q7)
        self.resets_for_seq = 1
        self._last_stripe_acct = None
        self.current_stripe_id = ""                   # idle, no assignment left
        self.current_sub_index = -1
        self.progress = 0.0
        self._kernel_action_run(int(msg.boundary_seq))
        self.applied_tuple = {k: getattr(msg, k) for k in (
            "allocation_id", "boundary_seq", "run_id", "trial_number", "prev_run_id")}
        self.applied_run_ids.append(msg.run_id)

    def _on_boundary_frame(self, msg: Any) -> str:
        outcome, why = self._boundary_verdict(msg)
        if outcome == "applied":
            try:
                self._apply_boundary(msg)
            except KernelActionFailed as e:              # [s398a X4] recorded, re-raised
                self.boundary_log.append({
                    "frame": msg.message_type, "outcome": STOP_CAUSE_KERNEL_ACTION_FAILED,
                    "why": str(e), "boundary_seq": getattr(msg, "boundary_seq", None),
                    "run_id": getattr(msg, "run_id", None),
                    "resets_for_seq": self.resets_for_seq,
                    "kernel_action_seq": self.kernel_action_seq})
                self._emit_session_event(
                    "KERNEL_ACTION_FAILED", frame=msg.message_type, why=str(e),
                    boundary_seq=getattr(msg, "boundary_seq", None),
                    kernel_cache_root=self.kernel_cache_root)
                raise
        self.boundary_log.append({"frame": msg.message_type, "outcome": outcome,
                                  "why": why, "boundary_seq": getattr(msg, "boundary_seq", None),
                                  "run_id": getattr(msg, "run_id", None),
                                  "resets_for_seq": self.resets_for_seq,
                                  "kernel_action_seq": self.kernel_action_seq})
        self._emit_session_event("BOUNDARY", frame=msg.message_type, outcome=outcome,
                                 why=why, boundary_seq=getattr(msg, "boundary_seq", None))
        return outcome

    def _dispatch(self, msg: MinerBaseMessage) -> None:
        mtype = msg.message_type
        if mtype == "stripe_assign" and self.allocation_id and not self.boundary_acked:
            # v6 3.1 [v5 N9]: no work before an acknowledged boundary. Compute
            # nothing, drop the frame, end as on `shutdown` (zero reconnects).
            self._emit_session_event(
                "STRIPE_REFUSED", cause=STOP_CAUSE_STRIPE_BEFORE_BOUNDARY,
                stripe_id=getattr(msg, "stripe_id", ""))
            self._set_stop_cause(STOP_CAUSE_STRIPE_BEFORE_BOUNDARY)
            self._stop.set()
        elif mtype == "trial_complete":
            # v6 3.1 / 3.5: accepted -> end the SESSION (never `_stop`); refused
            # or no token -> treated as `shutdown`, nothing changed first.
            try:
                _tc_ok = self._on_boundary_frame(msg) in ("applied", "repeat")
            except KernelActionFailed as _kaf:
                # [s403a L3] keep the fact for the next boundary_ack: the
                # coordinator writes it into the retrying trial's record.
                self._pending_kernel_failure = {
                    "frame": msg.message_type, "worker_id": self.worker_id,
                    "incarnation": self.incarnation,
                    "boundary_seq": getattr(msg, "boundary_seq", None),
                    "run_id": getattr(msg, "run_id", None),
                    "why": str(_kaf), "failed_wall": time.time()}
                # [s398a X4] nothing was applied and the budget is untouched. The
                # coordinator reads nothing more on this session, so a stop here
                # would reach no record. The session ends as after an accepted
                # trial_complete; the next trial's trial_boundary re-offers the
                # same tuple (row 4), the action runs once more, and if it fails
                # again the worker stops with the named cause IN its boundary_ack.
                # Never a transport loss.
                _tc_ok = True
            if _tc_ok:
                self._session_end_cause = SESSION_END_TRIAL_COMPLETE
            else:
                self._set_stop_cause(STOP_CAUSE_TRIAL_COMPLETE_REFUSED)
                self._stop.set()
        elif mtype == "trial_boundary":
            try:
                outcome = self._on_boundary_frame(msg)
            except KernelActionFailed:
                # [s398a X4] named stop, reported in the ack (allocation.py
                # ACK_OUTCOME_KERNEL_ACTION_FAILED; the gate's reason names it).
                outcome = STOP_CAUSE_KERNEL_ACTION_FAILED
            if outcome in ("applied", "repeat"):
                self.admitted_run_id = msg.admitting_run_id      # type: ignore[attr-defined]
                self.boundary_acked = True
            self._send(BoundaryAckMessage(
                worker_id=self.worker_id, allocation_id=self.allocation_id,
                incarnation=self.incarnation,
                boundary_seq=int(self.applied_tuple["boundary_seq"]),
                run_id=self.applied_tuple["run_id"],
                admitting_run_id=getattr(msg, "admitting_run_id", ""),
                outcome=outcome, resets_for_seq=self.resets_for_seq,
                kernel_action=self.kernel_action,
                kernel_action_seq=self.kernel_action_seq,
                cache_dir=self.cache_dir, state=self.state,
                current_stripe_id=self.current_stripe_id, pid=os.getpid(),
                prior_kernel_action_failure=dict(
                    getattr(self, "_pending_kernel_failure", None) or {})))
            # [s403a L3] carried once, on this ack, whatever its outcome.
            self._pending_kernel_failure = None
            if outcome == "refused":
                self._set_stop_cause(STOP_CAUSE_BOUNDARY_REFUSED)
                self._stop.set()
            elif outcome == STOP_CAUSE_KERNEL_ACTION_FAILED:      # [s398a X4]
                self._set_stop_cause(STOP_CAUSE_KERNEL_ACTION_FAILED)
                self._stop.set()
        elif mtype == "stripe_assign":
            self.handle_stripe(msg)  # type: ignore[arg-type]
        elif mtype == "shutdown":
            # [DEFECT A §10] EXPLICIT SHUTDOWN. Recording the cause is what keeps
            # this distinguishable from a transport loss; the socket dying right
            # after this frame must NOT be recovered. Gate A6.
            self._set_stop_cause(STOP_CAUSE_EXPLICIT_SHUTDOWN)
            self._stop.set()
        elif mtype == "status":
            self._send(
                MinerStatusMessage(
                    worker_id=self.worker_id,
                    state=self.state,
                    current_stripe_id=self.current_stripe_id,
                    sub_index=self.current_sub_index,
                    progress=self.progress,
                    stats={
                        "stripes_done": self.stripes_done,
                        "stripes_error": self.stripes_error,
                    },
                )
            )

    def _set_stop_cause(self, cause: str) -> None:
        """First writer wins — the cause that actually stopped the daemon, not the
        last teardown to run. `serve_forever`'s `finally: shutdown()` must never
        overwrite the real reason with a generic one."""
        if self._stop_cause is None:
            self._stop_cause = cause

    def shutdown(self, cause: Optional[str] = None) -> None:
        if cause is not None:
            self._set_stop_cause(cause)
        self._stop.set()
        if self.conn is not None:
            self.conn.close()
            self.conn = None


# ===========================================================================
# CLI
# ===========================================================================

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="S172 RANGE-MINER Phase 3 — per-GPU worker daemon"
    )
    p.add_argument("--host", required=True, help="coordinator host")
    p.add_argument("--port", type=int, default=DEFAULT_MINER_PORT)
    p.add_argument("--gpu-id", type=int, required=True,
                   help="logical GPU id (worker_id = {hostname}:gpu{gpu_id})")
    p.add_argument("--device-index", type=int, default=None,
                   help="cupy device index to bind (default = gpu-id; on ROCR-"
                        "remapped rigs the spawner sets ROCR_VISIBLE_DEVICES=0)")
    p.add_argument("--miner-output-dir", default=None,
                   help="spool dir; default auto-detect /dev/shm/prng/miner -> "
                        "~/miner_output (S172_INFRASTRUCTURE_INTERFACE §5)")
    p.add_argument("--heartbeat-interval", type=float, default=30.0)
    # Per-family VRAM caps (§12.4, TB Q2). Defaults = spec §7.
    # NOTE: the two *_hybrid caps are NOT yet in the WATCHER manifest (v1.8.0);
    # Phase 4/7 must wire them. Until then they come from these flags.
    p.add_argument("--seed-cap-nvidia", type=int, default=5_000_000)
    p.add_argument("--seed-cap-amd", type=int, default=2_000_000)
    p.add_argument("--seed-cap-nvidia-hybrid", type=int, default=2_500_000)
    p.add_argument("--seed-cap-amd-hybrid", type=int, default=1_000_000)
    # [ATTEMPT-6 §8.4.2] the startup sentinel and the pre-REGISTER barrier.
    # All three are OPTIONAL so every existing invocation — the gates, a manual
    # single-worker smoke run — is byte-unaffected; the gate-12 launch harness
    # supplies all three, and RXP-3's ordering arms are what make the harness's
    # use of them enforced rather than advisory.
    p.add_argument("--run-nonce", default=None,
                   help="opaque run-scoped token emitted in SESSION_SENTINEL and "
                        "required as the CONTENT of the session-release file")
    p.add_argument("--session-release-file", default=None,
                   help="per-host path the launch harness writes AFTER the 25/25 "
                        "sentinel gate passes; the worker parks here and will not "
                        "REGISTER until it contains this run's nonce")
    p.add_argument("--release-deadline", type=float, default=900.0,
                   help="fail-closed bound on the release wait, in seconds")
    p.add_argument("--cleanup-torch", choices=CLEANUP_TORCH_MODES, default="per_substripe",
                   help="[X-MINER-NO-TORCH] per_substripe (default, today's behaviour) or off "
                        "(torch never imported; CuPy-only cleanup; fail-closed self-check)")
    p.add_argument("--sentinel-log-path", default=None,
                   help="the worker's own resolved log destination, recorded in "
                        "SESSION_SENTINEL so the harness probe and the daemon "
                        "agree on WHICH file was supposed to receive it")
    # [U-34 (b), design v6 2.2, 3.1, 6.1] allocation mode. All absent = today.
    p.add_argument("--allocation-id", default=None,
                   help="allocation token, with --incarnation (a PAIR); fixed for "
                        "the life of the process")
    p.add_argument("--incarnation", type=int, default=None,
                   help="start number of this worker in its allocation")
    p.add_argument("--kernel-action", choices=KERNEL_ACTIONS, default="keep",
                   help="what applying a trial boundary does to compiled kernels "
                        "(v6 6.1: per_trial on the rigs, keep on the 3080 Ti)")
    p.add_argument("--idle-limit", type=float, default=None,
                   help="seconds a registered allocation worker waits with no "
                        "coordinator frame before exiting (REQUIRED with "
                        "--allocation-id; M3 sets it)")
    p.add_argument("--kernel-cache-root", default=None,
                   help="parent folder of the per_trial cache folders (default: "
                        "parent of CUPY_CACHE_DIR, else the miner output dir)")
    return p.parse_args(argv)


def configure_worker_logging(stream=None) -> logging.Handler:
    """[H1/H2 §B] PUT A TIMESTAMP ON EVERY WORKER LOG LINE.

    THIS IS A PRECONDITION, NOT A NICETY. The worker configures no logging at
    all today, so `logger.warning` falls through to `logging.lastResort` — a
    bare `StreamHandler` on stderr with NO formatter — and every record it
    writes is the message and nothing else. That is why all 24 attempt-6 rig
    logs carry no timestamps of any kind, why the only wall-clock anchors in the
    bundle were a `waited_s` duration and a release-token mtime, and why the
    forensic could bound the blind window only to '≈13:26:48 → ≈13:32:16'
    (forensic §3.4). Every §A record is unanchorable without this, and so are
    the four session events that already exist.

    UTC, ISO-8601, milliseconds — not local time. The coordinator log, the
    ledger and the sampler TSV are correlated against these lines across four
    machines, and a local-time rig log cannot be joined to any of them without a
    zone assumption nobody records.

    The format PREFIXES; it does not restructure. `gate12_sentinel_gate.py` and
    `gate12_worker_liveness_gate.py` locate records by substring `grep` and
    extract the payload with `line.find('{')` — a prefix carrying no brace
    leaves both intact, which is why the timestamp is added in front of the
    existing message rather than folded into the JSON.

    Idempotent, and it never displaces an existing configuration: a caller that
    has already installed handlers on the root logger (a harness, a gate, an
    embedding process) keeps them."""
    root = logging.getLogger()
    if root.handlers:
        return root.handlers[0]
    handler = logging.StreamHandler(sys.stderr if stream is None else stream)
    fmt = logging.Formatter(
        fmt="%(asctime)s.%(msecs)03dZ %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S")
    # UTC, explicitly. `logging.Formatter.converter` defaults to localtime.
    fmt.converter = time.gmtime
    handler.setFormatter(fmt)
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    return handler


def main(argv: Optional[List[str]] = None) -> int:
    # FIRST statement, before the executor is constructed and before any module
    # in the closure can install a handler of its own — `basicConfig`-style
    # configuration is first-writer-wins, so ordering is the property.
    configure_worker_logging()
    args = _parse_args(argv)
    # [X-MINER-NO-TORCH] before the executor is built and before any GPU import.
    configure_cleanup_torch(args.cleanup_torch)
    caps = VramCaps(
        amd=args.seed_cap_amd,
        nvidia=args.seed_cap_nvidia,
        amd_hybrid=args.seed_cap_amd_hybrid,
        nvidia_hybrid=args.seed_cap_nvidia_hybrid,
    )
    device_index = args.device_index if args.device_index is not None else args.gpu_id
    # [U-34 (b)] the token is a PAIR and the idle limit comes with it; half a
    # pair fails closed, like the nonce pair below.
    if bool(args.allocation_id) != (args.incarnation is not None):
        raise SystemExit("--allocation-id and --incarnation must be supplied TOGETHER")
    if args.allocation_id and args.idle_limit is None:
        raise SystemExit("--idle-limit is required with --allocation-id (M3 sets it)")
    _alloc_kw: Dict[str, Any] = (
        {"allocation_id": args.allocation_id, "incarnation": args.incarnation,
         "kernel_action": args.kernel_action, "idle_limit_s": args.idle_limit,
         "kernel_cache_root": args.kernel_cache_root}
        if args.allocation_id else {})

    # B1: NO process-lifetime draws preload. The residue window is resolved per
    # assignment from the payload (content-identity keyed).
    executor = SieveExecutor(resolver=ResidueResolver(), device_index=device_index)

    worker = RangeMinerWorker(
        host=args.host, port=args.port, gpu_id=args.gpu_id, caps=caps,
        device_index=device_index, executor=executor.execute,
        heartbeat_interval=args.heartbeat_interval,
        miner_output_dir=resolve_miner_output_dir(args.miner_output_dir),
        **_alloc_kw,
    )

    def _handle_sig(signum, frame):  # noqa: ARG001
        # [DEFECT A §10] SIGNAL — a stop, never a transport loss. Naming the cause
        # is what stops the reconnect branch from firing on a real teardown (A6).
        worker.shutdown(cause=STOP_CAUSE_SIGNAL)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    # [ATTEMPT-6 §8.4.2] ORDER IS THE PROPERTY, AND IT IS ENFORCED HERE.
    #   prepare -> sentinel -> BARRIER -> connect -> register -> serve
    # The GPU is resolved and warmed FIRST so the sentinel exercises the streams
    # in the state a real session event will find them in; the barrier sits
    # BETWEEN the sentinel and the first byte sent to the coordinator, so a run
    # cannot freeze a cohort, admit and dispatch while the harness is still
    # reading logs. With no nonce supplied the sequence degrades to exactly the
    # pre-amendment behaviour, which is what keeps every existing gate valid.
    # The two barrier arguments are a PAIR, and a half-supplied pair fails closed
    # rather than degrading silently into "sentinel emitted, barrier skipped" —
    # which would look correct in the log and enforce nothing.
    if bool(args.run_nonce) != bool(args.session_release_file):
        raise SystemExit(
            "--run-nonce and --session-release-file must be supplied TOGETHER: "
            "the nonce identifies this run in the sentinel AND is the required "
            "content of the release token, so supplying one without the other "
            "would emit an unverifiable sentinel or park on an unidentifiable "
            "release")
    if args.run_nonce:
        worker.prepare()
        worker.emit_startup_sentinel(args.run_nonce,
                                     log_path=args.sentinel_log_path)
        if args.session_release_file:
            worker.await_session_release(
                args.session_release_file, args.run_nonce,
                args.release_deadline)
    worker.connect()
    worker.register()
    worker.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
