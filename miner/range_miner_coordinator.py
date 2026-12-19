"""
range_miner_coordinator.py — S172 RANGE-MINER stripe coordinator

Phase 4 implementation (staged). This module owns the durable stripe/shard
ledger, the stripe state machine, macro-stripe partitioning, and the L8
completion-reconciliation predicate. Later stages layer identity/fencing
(Stage 2), the staging pipeline (Stage 3), and the retry matrix + trial
lifecycle + Phase5Sink (Stage 4) on top of this core.

`run_trial_miner(...)` stays importable with its existing signature so the
integration gate at window_optimizer_integration_final.py:_use_miner can import
it symmetrically with run_trial_persistent (PWC) and run_trial_zmq_sqlite (ZMQ).
It is wired to drive the coordinator in Stage 5.

INFRASTRUCTURE-NEUTRAL DESIGN (S172_INFRASTRUCTURE_INTERFACE_v1_0):
  Workers are identified by their registered worker_id ('{hostname}:gpu{id}')
  and reached at the NODE CONFIG's SSH address — never a parsed hostname
  (Binding Decision A). Staged shards land in a configurable staging_dir.

Architecture note (v1.4.5 §3.A): a worker partitions ONE assigned macro-stripe
into MANY GPU-safe sub-stripes and emits one SubStripeResultMessage per
sub-stripe THEN one StripeCompleteMessage. The ledger is therefore SHARD-level
(keyed by (run_id, stripe_id, attempt, sub_index)), never one-row-per-stripe.
Phase 4 MUST NOT assemble the 22 arrays, dedup, order, or run the contract wall
(that is Phase 5).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import inspect
import itertools
import json
import logging
import math
import os
import re
import select
import socket
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("range_miner_coordinator")

# Family/cap logic + the CANONICAL substripe serialization are shared with the
# Phase-3 worker — reuse rather than re-derive. Importing build_substripe_payload_bytes
# guarantees Phase 4's inline normalization is byte-identical to what the worker
# spools (Blocker 4); expected_substripes uses the SAME select_seed_cap logic the
# worker partitions with (Blocker 7, range_miner_worker.py:467-474).
from miner import dataset_authority
from miner.range_miner_worker import (
    SUBSTRIPE_SCHEMA_VERSION,
    MinerFramedSocket,
    VramCaps,
    build_substripe_payload_bytes,
    is_hybrid_family,
    select_seed_cap,
    sha256_residues,
)
from miner.range_miner_protocol import (
    DEFAULT_MINER_PORT,
    MinerShutdownMessage,
    StripeAssignMessage,
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def compute_dataset_sha256(path: str) -> str:
    """Streaming sha256 of the dataset file — the coordinator computes the
    mandatory `dataset_sha256` itself (mirrors range_miner_worker._sha256_file so
    the worker's Blocker-6 equality check compares like against like)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_dataset_sha256(dataset_path: str) -> str:
    """The dataset digest for this assignment — RUN-scoped, not trial-scoped.

    [S172 Phase 6-P0.5 §2.1 — the freeze is the point of the freeze]

    Before P0.5 the coordinator derived `dataset_sha256` by hashing the file
    every time `serve_trial` was entered, i.e. once **per Optuna trial**. Nothing
    was wrong with any individual derivation; the defect was the scope. A scrape
    landing between two trials of one study changed the bytes under the run, and
    trial N+1 simply hashed the new file and carried on. Every downstream check
    stayed self-consistent against a different dataset from trial N's, and no
    error was raised anywhere — the study was split across two datasets and the
    only surviving evidence was two different digests in two NPZ files that
    nobody compares.

    So the digest is now taken from the run-start freeze when the path being
    assigned IS the frozen path. A pointer that moves mid-run cannot reach this
    function's answer, which is requirement 7.

    Falls back to hashing when this process has no freeze (a harness driving
    `serve_trial` directly) or when the path is not the frozen one (a genuinely
    different dataset). The fallback is the pre-P0.5 behaviour exactly, so no
    existing caller changes meaning — it simply stops being the only behaviour.
    """
    frozen_sha = dataset_authority.run_frozen_dataset_sha256(dataset_path)
    if frozen_sha is not None:
        return frozen_sha
    return compute_dataset_sha256(dataset_path)


def event_id_for(
    run_id: str, stripe_id: str, attempt: int, sub_index: int, staging_generation: int
) -> str:
    """Immutable unique id for a shard-attempt-generation — the L5 fencing key AND
    the L6 ack key on every ShardReadyManifest. Derived (not random) so it is
    stable across a resume and unique per (run, stripe, attempt, sub, generation)."""
    return f"{run_id}:{stripe_id}:a{attempt}:s{sub_index}:g{staging_generation}"

# ---------------------------------------------------------------------------
# Stripe states (Blocker 5 state machine)
#   pending -> claimed -> staging -> done
#                             \-> failed
#   plus cancelled (whole-trial abort, L3 / Stage 4)
# ---------------------------------------------------------------------------
ST_PENDING = "pending"
ST_CLAIMED = "claimed"
ST_STAGING = "staging"
ST_DONE = "done"
ST_FAILED = "failed"
ST_CANCELLED = "cancelled"


# ---------------------------------------------------------------------------
# [F2 TERMINAL OBSERVABILITY — Beta §11] THE terminal record.
#
# ONE construction, THREE surfaces. Beta: *"Do not construct three independent
# reason strings."* Every terminal path builds exactly one `TerminalRecord`; that
# single object is what
#   (1) `mark_trial_aborted` persists — in the SAME UPDATE as the state change,
#   (2) `abort_trial` puts on the `Phase5Sink.abort_trial(event)` event, and
#   (3) `abort_trial` logs at ERROR level.
# There is no path that formats a reason twice, so the three surfaces cannot
# disagree by construction rather than by review.
#
# `reason` is prose for a human. `terminal_class` is the machine field, and it is
# RECORDED AT THE SITE THAT KNOWS — never inferred downstream from the prose,
# which is the failure mode Beta named explicitly.
# ---------------------------------------------------------------------------
TC_COMPUTE_LEASE_EXPIRY = "compute_lease_expiry"
TC_STRIPE_ERROR = "stripe_error"
TC_STAGING_CAPACITY_TIMEOUT = "staging_capacity_timeout"
TC_STAGING_CAPACITY_INVARIANT = "staging_capacity_invariant"
TC_STAGING_SIZING_FAILURE = "staging_sizing_failure"
TC_WORKER_ADMISSION_TIMEOUT = "worker_admission_timeout"
TC_NO_ELIGIBLE_WORKER = "no_eligible_worker"
TC_THRESHOLD_PROVENANCE = "threshold_provenance_violation"
TC_SERVE_TIMEOUT = "serve_trial_timeout"
TC_EXPLICIT_ABORT = "explicit_abort"
TC_COORDINATOR_ERROR = "coordinator_error"
# [ATTEMPT-6 §8.2.1 — R1.2, Beta-certified] PERSISTENT LOCAL INGRESS SATURATION.
# A coordinator/INFRASTRUCTURE capacity failure, not a worker transport fault, so
# it terminates the TRIAL and never sheds a worker (§8.2.2). Named in the existing
# `TC_<UPPER_SNAKE> = "<lower_snake>"` convention above — read, not invented.
TC_INBOUND_SATURATION_TIMEOUT = "inbound_saturation_timeout"


@dataclass(frozen=True)
class TerminalRecord:
    """The authoritative description of why a trial terminated (F2).

    Immutable so that the object handed to the ledger, to the sink event and to
    the logger is provably the same value on all three — a mutable record could
    be edited between surfaces and reintroduce exactly the divergence this type
    exists to prevent."""
    terminal_class: str
    reason: str
    stripe_id: Optional[str] = None
    worker_id: Optional[str] = None
    attempt: Optional[int] = None

    def as_event_fields(self) -> Dict[str, Any]:
        """The projection carried on the TrialAbort event (surface 2)."""
        return {
            "terminal_class": self.terminal_class,
            "terminal_reason": self.reason,
            "terminal_stripe_id": self.stripe_id,
            "terminal_worker_id": self.worker_id,
            "terminal_attempt": self.attempt,
        }

    def log_line(self) -> str:
        """The single human-readable rendering (surface 3). Derived from the same
        fields the other two surfaces carry, never re-composed from scratch."""
        where = " ".join(
            f"{k}={v!r}" for k, v in (
                ("stripe", self.stripe_id), ("worker", self.worker_id),
                ("attempt", self.attempt)) if v is not None)
        return (f"class={self.terminal_class}"
                + (f" {where}" if where else "")
                + f" reason={self.reason}")


class LeaseInvariantError(RuntimeError):
    """[F1 §3] A second compute-active claim was attempted for a worker that
    already holds one.

    Raised, never silently refused. A silent refusal would let a regression that
    restores bulk claim look like correct behaviour (the ledger would simply
    decline the extra claims), which is precisely what G-F1-ONE-ACTIVE has to be
    able to detect. Under the amended scheduler this is unreachable: the only
    caller asks for a claim solely for a worker it has just established is
    compute-idle."""

# ---------------------------------------------------------------------------
# [ATTEMPT-6 PART A §1.3 / §8.3.2 — Beta-certified] READER-EXIT CAUSE PROVENANCE
#
# Every termination of `_conn_reader_loop` retains a machine-readable cause FROM
# THE BRANCH THAT ACTUALLY TERMINATED THAT READER, and that cause survives into
# the coordinator-side records. Before this amendment all nine exits were
# indistinguishable at the point of drop and none logged anything, so attempt 5's
# two lost sessions could only be described as "the coordinator performed the
# final close; the antecedent is UNRESOLVED".
#
# THESE ARE CONSTANTS, NOT PROSE. Beta's F2 framing is binding: structured fields
# carry machine truth, prose carries diagnostic detail. A gate asserts on the
# constant, never on a sentence.
#
# `READER_EXIT_UNCLASSIFIED` IS THE FAIL-CLOSED DEFAULT and must stay that way. A
# default of TRANSPORT_ERROR would re-create today's defect wearing a reason
# field — the R1.1 lesson in its purest form: a gate that encodes the defect as
# expected behaviour turns green and proves nothing.
# ---------------------------------------------------------------------------
RX_SHUTDOWN_STOP = "SHUTDOWN_STOP"
RX_SHUTDOWN_STOP_WHILE_PAUSED = "SHUTDOWN_STOP_WHILE_PAUSED"
RX_TRANSPORT_ERROR = "TRANSPORT_ERROR"
RX_PROTOCOL_FRAME_INVALID = "PROTOCOL_FRAME_INVALID"
RX_DECODE_ERROR = "DECODE_ERROR"
RX_CAPACITY_TIMEOUT_BARRIER = "CAPACITY_TIMEOUT_BARRIER"
RX_CAPACITY_TIMEOUT_PAUSED = "CAPACITY_TIMEOUT_PAUSED"
RX_INFRASTRUCTURE_TERMINAL_EXIT = "INFRASTRUCTURE_TERMINAL_EXIT"
RX_READER_INTERNAL_ERROR = "READER_INTERNAL_ERROR"
RX_READER_EXIT_UNCLASSIFIED = "READER_EXIT_UNCLASSIFIED"
# Defect A §15's own rule, applied to a second field: an unmeasured value is
# UNOBSERVED and never a plausible-looking zero or a synthesized reason.
RX_UNOBSERVED = "UNOBSERVED"

# The complete taxonomy. RXP-1 arm 5 enumerates the `RX_*` constants from LIVE
# source by AST and fails if any declared class has no injection arm, so adding a
# class without gating it reds immediately.
READER_EXIT_REASONS = frozenset({
    RX_SHUTDOWN_STOP, RX_SHUTDOWN_STOP_WHILE_PAUSED, RX_TRANSPORT_ERROR,
    RX_PROTOCOL_FRAME_INVALID, RX_DECODE_ERROR, RX_CAPACITY_TIMEOUT_BARRIER,
    RX_CAPACITY_TIMEOUT_PAUSED, RX_INFRASTRUCTURE_TERMINAL_EXIT,
    RX_READER_INTERNAL_ERROR, RX_READER_EXIT_UNCLASSIFIED, RX_UNOBSERVED,
})

# ---------------------------------------------------------------------------
# [ATTEMPT-6 §8.3 — R1.3, three ORTHOGONAL provenance facts]
#
# `drop_origin` — who decided the session ends.
# `coordinator_close_intent` — WHY the coordinator closed, when it did.
# `reader_exit_reason` — what the reader OBSERVED.
#
# They are never collapsed into one another (`CLOSED_BY_COORDINATOR:<intent>` is
# withdrawn) and no record asserts causation between them: a marker proves the
# coordinator INTENDED to close, never that its `shutdown()` produced the
# exception the reader observed.
#
# `eof_reap` IS DELIBERATELY ABSENT (R2.2). An EOF-triggered `_drop_conn` is
# mechanical socket cleanup BECAUSE the reader already terminated — the
# consequence of a reader exit, not an independent coordinator decision — and
# giving it an intent value contradicts the canonical reader-originated shape.
# RXP-1 arm 9 asserts its absence from live source.
#
# `shutdown` is RESERVED AND UNWRITTEN AT HEAD (§8.3.2b): the teardown path does
# not call `_drop_conn` at all (it sets `reader_stop` then shuts the sockets down
# directly), so no site writes it. Beta's "explicit shutdown — coordinator
# intent, where applicable" is satisfied by the `reader_stop` discriminator,
# which is stronger than a marker because it is set BEFORE the shutdown rather
# than beside it.
# ---------------------------------------------------------------------------
DROP_ORIGIN_COORDINATOR = "coordinator"
DROP_ORIGIN_READER = "reader"
CLOSE_INTENT_READ_DEADLINE = "read_deadline"
CLOSE_INTENT_DUP_REJECT = "dup_reject"
CLOSE_INTENT_SHUTDOWN = "shutdown"          # reserved; no site writes it (§8.3.2b)
# The intents a live site may actually write today.
COORDINATOR_CLOSE_INTENTS = frozenset({
    CLOSE_INTENT_READ_DEADLINE, CLOSE_INTENT_DUP_REJECT,
})


@dataclass(frozen=True)
class ReaderExit:
    """[ATTEMPT-6 §1.4 hop 1] ONE reader termination, as a value.

    Immutable for the same reason `TerminalRecord` is: the object the reader
    logs, the object that rides the eof tuple and the object `_drop_conn` folds
    into `WORKER_DISCONNECTED` are provably the same value on all three
    surfaces.

    `coordinator_close_intent` is the intent AS OBSERVED AT THE INSTANT OF THE
    EXIT — it is emphatically not back-filled later, and a `None` here is
    evidence of ordering (the coordinator had not decided yet), never a lost
    fact: §8.3.2c's race is covered by `CONNECTION_CLOSE_INTENT`, which
    `_drop_conn` emits on its own account."""
    reason: str
    connection_id: Optional[str] = None
    exc_class: Optional[str] = None
    at: Optional[float] = None
    held_envelope_discarded: bool = False
    drop_origin: str = DROP_ORIGIN_READER
    coordinator_close_intent: Optional[str] = None
    saturation_spent_s: Optional[float] = None

    def as_fields(self) -> Dict[str, Any]:
        """The additive projection carried on every surface (same keys, one
        construction), so a grep or a parser sees one vocabulary."""
        return {
            "connection_id": self.connection_id,
            "reader_exit_reason": self.reason,
            "reader_exit_exc_class": self.exc_class,
            "reader_exit_at": self.at,
            "held_envelope_discarded": self.held_envelope_discarded,
            "drop_origin": self.drop_origin,
            "coordinator_close_intent": self.coordinator_close_intent,
        }


class ConnState:
    """[ATTEMPT-6 §8.3.3] Per-connection state owned jointly by the serve loop
    and that connection's reader thread.

    NOT a process-global map keyed by socket — that is the shape that leaks. The
    lifetime is (the serve loop's dict entry) UNION (the reader thread's own
    reference): the dict entry is popped on exactly the three lines that already
    pop `conn_meta`/`reader_threads`, and because the reader holds its own
    reference, popping does not race the reader's read. There is no sweep, no
    TTL, and no socket-keyed residue that can outlive a connection.

    `connection_id` IS A GENUINELY RUN-SCOPED TOKEN assigned when the connection
    is accepted — deliberately NOT `rawsock.fileno()` and NOT `id(rawsock)`, both
    of which are reused during a long process. Correlation across
    `READER_EXIT` / `CONNECTION_CLOSE_INTENT` / `WORKER_DISCONNECTED` is the
    whole point of the R3.4 evidence model, and a reused identity silently
    destroys it.

    `inbound_saturation_spent_s` IS THE ONE SATURATION-ACCOUNTING AUTHORITY for
    this connection (R2.1). It is created here at 0.0 and NOWHERE ELSE, written
    only by `charge_inbound_saturation`, and is MONOTONICALLY NON-DECREASING for
    the life of the connection: a successful delivery neither resets nor reduces
    it, because `S` was accepted as cumulative rather than per-episode and "the
    last put succeeded" is not evidence that ingress has recovered."""

    __slots__ = ("connection_id", "close_intent", "close_intent_at",
                 "inbound_saturation_spent_s", "lock")

    def __init__(self, connection_id: str) -> None:
        self.connection_id = connection_id
        self.close_intent: Optional[str] = None
        self.close_intent_at: Optional[float] = None
        self.inbound_saturation_spent_s = 0.0
        self.lock = threading.Lock()

    # -- close intent, FIRST-WRITER-WINS ------------------------------------
    def record_close_intent(self, intent: Optional[str],
                            at: Optional[float] = None) -> bool:
        """Record why the coordinator is closing this socket. Returns True iff
        THIS call was the writer.

        First-writer-wins is the same rule and the same reason as Defect A's
        `_stop_cause`: a second `_drop_conn` on the same socket (an eof arriving
        after a coordinator drop) must not rewrite the original intent."""
        if intent is None:
            return False
        with self.lock:
            if self.close_intent is not None:
                return False
            self.close_intent = intent
            self.close_intent_at = at
            return True

    def observed_close_intent(self) -> Tuple[Optional[str], Optional[float]]:
        with self.lock:
            return self.close_intent, self.close_intent_at


# Shard staging lifecycle (Stage 3 completes the transitions).
SH_PENDING = "pending"     # result recorded; local file not yet materialized
SH_STAGED = "staged"       # local file written, not yet hash-verified
SH_VERIFIED = "verified"   # local size + sha256 verified
SH_FAILED = "failed"

# ---------------------------------------------------------------------------
# [§4.3 ADMISSION LIVENESS — Beta Ruling 1] How long a stage may wait for its
# expected worker pool to be ADMITTED before the trial fails explicitly.
#
# This is NOT a run/serve timeout and must never be confused with one:
#   * ADMISSION (this value)  — bounded. It covers only the interval in which a
#     stage has not yet been assigned and the eligible pool is short. It is armed
#     once per STAGE and is never reset by worker churn.
#   * EXECUTION (serve_timeout) — UNBOUNDED by default (None), by Beta's earlier
#     correction. Once a stage is assigned, dispatch, lease expiry and completion
#     evaluation run regardless of the current eligible count and regardless of
#     how long the scan takes.
#
# 180s matches the PWC readiness window (persistent_worker_coordinator.py:826
# and :864, `_tcp_wait_ready(expected=..., timeout_s=180.0)`) so the miner and PWC
# agree on how long a fleet may take to come up.
# ---------------------------------------------------------------------------
DEFAULT_WORKER_ADMISSION_TIMEOUT = 180.0


# ---------------------------------------------------------------------------
# [ATTEMPT-6 PART B] THE FOUR BOUNDED-SERVICE CONFIG TERMS AND THEIR QUANTA.
#
# Every one of them is validated FAIL-CLOSED at entry to `serve_trial`, in the
# same place and the same shape as `worker_admission_timeout` above — the values
# that would restore the defect (None / 0 / negative / inf, and for `A_max`
# anything that is not an integer >= 1) are refused there rather than honoured
# into an unbounded drain or a starved admission queue.
# ---------------------------------------------------------------------------
# `D` — the monotonic drain budget (M-1). The certified structural claim is
# `drain contribution <= D + one in-flight message runtime`: the deadline is
# tested BEFORE each message is taken, so at most one message can start just
# under it and overrun. 0.25 s is the design's declared default (§2.4 / §8.5.1).
DEFAULT_DRAIN_BUDGET_SECONDS = 0.25
# The retained SECONDARY ceiling (§2.4 M-1). THE BOUND IS THE DEADLINE; THE COUNT
# IS A GUARD — it keeps a pathological zero-cost-message flood from spinning the
# drain without ever crossing the deadline. It is neither lowered (a bare
# lowering of the 256 is explicitly forbidden) nor deleted.
DRAIN_COUNT_GUARD = 256
# `D_adm` — the admission-service budget (§8.6.3). One tenth of `D`: the control
# plane concedes at most ~10% of a drain budget to registration service per
# iteration.
DEFAULT_ADMISSION_DRAIN_BUDGET_SECONDS = DEFAULT_DRAIN_BUDGET_SECONDS / 10.0
# `A_max` — a count cap on dispositions per iteration. NOT redundant with
# `D_adm`: `D_adm` bounds wall time, `A_max` bounds LEDGER WRITES, and a warm
# SQLite page cache would otherwise let one iteration perform an unbounded number
# of them inside a small `D_adm`. It is a MAXIMUM, never a guaranteed service
# rate (R3.2): the deadline is tested only from the SECOND disposition, so one
# disposition per turn is the progress FLOOR.
DEFAULT_ADMISSION_MAX_DISPOSITIONS = 8
# `S` — the CUMULATIVE per-connection inbound-saturation budget (§8.2.4).
# DERIVED from the admission window immediately above, exactly as Defect A §14's
# recovery budget is derived from it — read here, never redefined.
DEFAULT_INBOUND_SATURATION_BUDGET_SECONDS = DEFAULT_WORKER_ADMISSION_TIMEOUT
# Retry GRANULARITY, not a bound. The bound is `S`. A quantum exists only so
# `reader_stop` and the terminal state are re-inspected between attempts — the
# same reason the pause loop waits in 50 ms slices rather than unboundedly.
INBOUND_PUT_QUANTUM_S = 0.25
EOF_PUT_QUANTUM_S = 0.25

# ---------------------------------------------------------------------------
# [H1/H2 §§C-E] frame-arrival instrumentation
# ---------------------------------------------------------------------------
# The attribute a decoded frame carries from its reader thread to the drain. It
# is set with `object.__setattr__` on the message instance and is NEVER
# serialised: `message_to_bytes` builds its payload from `dataclasses.fields()`,
# which does not see an attribute that is not a declared field, so the wire
# format and every sha256 over it are untouched. The leading underscore keeps it
# out of any `vars()`-style projection that filters private names.
#
# ⚠ DELIBERATELY NOT NAMED `RX_*`. That prefix is a RESERVED NAMESPACE in this
# module: `test_s172_attempt6_remediation.py`'s RXP-1 arm 5 enumerates every
# module-scope `RX_*` assignment from the live AST and requires each to be a
# declared reader-exit reason class with its own fault-injection arm. The first
# draft of this constant was `RX_ARRIVAL_ATTR` and that certified gate caught it
# immediately — correctly, since an attribute name is not an exit class. The
# gate is right; the name was wrong. Do not rename this back.
FRAME_ARRIVAL_ATTR = "_h1h2_rx_monotonic"

# [R2-1] The frame's RECONCILIATION IDENTITY. Enqueue is recorded by the reader
# thread and dequeue by the serve thread; once `Queue.put()` returns, the two
# bookkeeping calls can execute in EITHER order, and the consumer routinely wins
# when occupancy is low. A token lets each side record its own half against a
# stable identity, so the pair commutes and the inventory is exactly-once
# regardless of which thread gets there first.
FRAME_TOKEN_ATTR = "_h1h2_rx_token"

# Process-unique, monotonic, and taken under an explicit lock. `next()` on an
# `itertools.count` happens to be atomic in CPython today, but "a comment
# asserting a concurrency property is a claim, not a proof" — one uncontended
# lock acquire per frame is free next to a socket decode, and it holds by
# construction rather than by interpreter accident.
_FRAME_TOKEN_LOCK = threading.Lock()
_FRAME_TOKEN_SEQ = itertools.count(1)


def _next_frame_token() -> int:
    with _FRAME_TOKEN_LOCK:
        return next(_FRAME_TOKEN_SEQ)

# §7 D's period for the active-stripe accounting. ONE record per tick carrying
# every active stripe — not one record per stripe, which at 25 workers would be
# 2.5 lines/second for the whole run and would breach the very bar §15 set.
ACTIVE_STRIPE_REPORT_INTERVAL_S = 10.0

# [MP-1 DRAIN ATTRIBUTION] The periodic serve-loop attribution window. Same
# period, same reasoning and the SAME no-high-rate-noise bar as the tick above:
# ONE record per window carrying every phase delta and every connection row, not
# one record per phase or per connection.
#
# WHY A WINDOW AT ALL, WHEN A TERMINAL SUMMARY ALREADY EXISTS. The `[S172-SL]
# summary` line reports TOTALS AND MAXIMA over a whole trial. Attempt 7's second
# question — "what GREW over the run" — is not answerable from either: a total
# hides the trajectory and a maximum names one instant. A build-up is a
# derivative, and a derivative needs a series. This is that series, at 0.1
# lines/second.
SERVE_LOOP_WINDOW_INTERVAL_S = 10.0

# [MP-1] The serve-loop SUB-PHASES measured through the thread-keyed phase
# stack rather than through a `_sl.start()/stop()` pair at a serve-loop call
# site — because both of them are entered from INSIDE `_serve_dispatch`, several
# frames below the loop, and both can also run on threads that are not the serve
# loop at all (`_pump_deferred` is called from the staging executor's completion
# callback). Declared here as data so that adding one is a visible decision.
SERVE_LOOP_SUBPHASES = ("staging", "pump")

# [R1-C] THE OBSERVATION-STATUS VOCABULARY FOR THIS INSTRUMENT, and it is
# load-bearing in exactly the way §2.10's `UNAVAILABLE` / `NOT_APPLICABLE` split
# is. Every accounting record carries one of these, and the rule is absolute:
#
#     OK              the read succeeded; counts are measurements
#     UNAVAILABLE     the read was ATTEMPTED and could not complete; every
#                     count-shaped field is None, never 0
#     NO_OBSERVATION  the read succeeded but this instrument has never seen the
#                     subject at all — a real and different fact from "seen, and
#                     the counters are zero"
#
# "We could not measure it" is not "we measured nothing", and a zero is a
# measurement. NO UNAVAILABLE PATH MAY RENDER COUNT-SHAPED.
OBS_OK = "OK"
OBS_UNAVAILABLE = "UNAVAILABLE"
OBS_NO_OBSERVATION = "NO_OBSERVATION"


# ---------------------------------------------------------------------------
# [RESOLVED EXECUTION SET] consumer seam for the registration path.
# ---------------------------------------------------------------------------
# One named function, so the membership decision has a single site that can be
# observed — and reverted, which is what G-MUTANT does. Lazy and defensive: the
# miner package must stay importable standalone (it deploys to the rigs), and
# with no set frozen every worker is admitted, i.e. exactly the Phase-4
# behaviour every existing loopback gate was written against.
def _execution_set_admission(worker_id):
    try:
        from execution_set import is_admitted_worker
    except ImportError:
        return True, None
    return is_admitted_worker(worker_id)


def _execution_set_expected_workers(context_pool_size):
    """`expected_workers` for THIS run — from the frozen set when there is one.

    [ADMISSION BINDING — Beta, admission-binding brief §1] The set already
    recorded an admission count, but `serve_trial` derived `expected_workers`
    independently from `context["worker_pool_size"]`. Two frozen facts about the
    same run, free to disagree, and they did: a local two-GPU set still waited
    for the default eight workers — six of which the set itself declared could
    never connect, because a worker outside the set is refused admission by
    `_execution_set_admission` above. The trial then spent its whole bounded
    admission window (180s, unchanged) failing to meet a threshold that was
    unmeetable by construction.

    The set is now the authority. `worker_pool_size` keeps its meaning and stays
    the REQUEST the set was resolved from — it just stops being a second answer
    to the same question. With no set frozen (harnesses, direct calls, every
    pre-existing Phase-4 loopback gate) the context value is returned unchanged.

    Returns `(expected_workers, source)`; `source` is recorded in the log so the
    binding is readable off a run rather than assumed from this docstring.
    """
    try:
        from execution_set import admission_expectation
    except ImportError:
        return int(context_pool_size), "context(execution_set unavailable)"
    return admission_expectation(int(context_pool_size), consumer="miner")


# ---------------------------------------------------------------------------
# Coordinator configuration (L4 — injectable, NOT module constants)
# ---------------------------------------------------------------------------
@dataclass
class CoordinatorConfig:
    """All Phase-4 tunables are injectable config, never buried constants (L4).

    The four seed caps mirror the worker's VramCaps tiers. Hybrid workflow
    phases (3/4) use the tighter *_hybrid cap. staging_* bound Zeus-local
    staging capacity (§15); lease/timeouts drive the state machine.
    """
    seed_cap_nvidia: int = 5_000_000
    seed_cap_amd: int = 2_000_000
    seed_cap_nvidia_hybrid: int = 2_500_000
    seed_cap_amd_hybrid: int = 1_000_000
    miner_stripe_size: int = 67_108_864
    staging_high_water_bytes: int = 16 * 1024 ** 3
    # [S172 STAGING-CAPACITY AMENDMENT §1.2, Beta §3 — binding]
    #   None -> DERIVE the whole-trial requirement (the production shape)
    #   int  -> an explicit operator ceiling; still legal, but one BELOW the
    #           derived requirement FAILS CLOSED before the first stripe is
    #           dispatched (`preflight_trial_retention`). A warning is explicitly
    #           insufficient: within a trial nothing is released before a
    #           successful commit, so an under-sized ceiling deadlocks rather
    #           than degrades.
    #
    # This REPLACES THE MEANING of the committed 4096 (`8bbe79e`). That value was a
    # run-enabling wall-move after the 2026-08-07 gate-12 trial deadlocked; it moved
    # the wall without deriving it.
    #
    # [R1 §3, Beta correction] The real 2026-08-07 geometry, for the record:
    #   max_seeds = 1,073,741,824 / miner_stripe_size 67,108,864 = 16 macro-stripes
    #   per stage; stage 0 = 504 files, stage 1 = 524 files, total 1,028 against a
    #   512 ceiling. 1,028 is therefore an OBSERVED two-stage count for a 16-stripe
    #   run — NOT a bound, and NOT evidence about the number of planned stripes.
    # DO NOT reinstate a constant here, and do not hardcode 1,028.
    staging_high_water_files: Optional[int] = None
    staging_dir: Optional[str] = None
    compute_lease_timeout: float = 300.0
    staging_timeout: float = 600.0
    # L7: initial bound for the synchronous Phase5Sink.abort_trial() call. None
    # falls back to staging_timeout (either is acceptable per Beta).
    phase5_abort_timeout: Optional[float] = None
    # serve_trial() framed-TCP server bind target (§8 miner default port 5700).
    # Loopback host for the acceptance gate; set 0.0.0.0 in production.
    miner_host: str = "127.0.0.1"
    miner_port: int = DEFAULT_MINER_PORT
    spool_root: str = "/var/spool/miner"   # default node spool root (Decision A)
    staging_workers: int = 4               # bounded staging executor size (Defect 4)
    # Defect 2 (C3): the staging admission bound is (staging_workers +
    # staging_queue_depth). enqueue_staging acquires one slot BEFORE the payload is
    # retained, so the number of in-flight (queued + active) inline payloads — and
    # thus their RAM — is bounded, not just the number of active threads.
    staging_queue_depth: int = 2
    # Defect 1c (C4): the deferred queue (sub-stripes waiting on capacity/slots) is
    # bounded by COUNT and by retained BYTES (the byte bound reuses
    # staging_high_water_bytes).
    #
    # [S172-BP §2, Beta A — binding] THE CONSTANT 64 IS DELETED. Its meaning was
    # never a statement about memory: 64 inline entries retain ~10 KB against a
    # 16 GiB byte cap, so the count cap fired while the byte cap could not (Alpha's
    # deferred-queue note §2.3). The runtime bound is now DERIVED from the resolved
    # execution set, stripe geometry, phase and per-worker VRAM caps
    # (`staging_burst_bound_conservative` + the resume margin) — never a
    # hand-maintained constant.
    #
    # This field survives ONLY as an OPTIONAL OPERATOR OVERRIDE:
    #   None  -> use the derived bound (the production shape)
    #   int   -> force that bound; if it is BELOW the derived bound a WARNING names
    #            both numbers, because the operator is re-arming the condition the
    #            derivation exists to remove.
    staging_deferred_max: Optional[int] = None
    # [S172-BP §1.5, Beta §1 + gate 11] The ONE permitted trial-terminal path for a
    # coordinator capacity WAIT. Measured from the OLDEST currently-paused
    # connection's pause-entry time; on expiry the coordinator calls fail_trial
    # DIRECTLY with a `coordinator_staging_capacity_timeout:` reason. The event
    # never enters the phase-specific worker retry matrix — a capacity wait is a
    # coordinator/infrastructure condition, not a stripe failure state (§0).
    # Default 600.0 = the same class as staging_timeout; FLAGGED FOR BETA (§1.5).
    staging_capacity_timeout: float = 600.0
    # Defect 4 (C4): a hung fetch whose thread never returns is tracked here; the
    # registry is bounded and, when the cap is exceeded, surfaces a capacity error
    # rather than silently accumulating daemon threads across a soak.
    staging_orphan_fetch_max: int = 8


# ---------------------------------------------------------------------------
# Worker record (Stage 2 fleshes out registration validation; Stage 1 uses a
# plain record the harness constructs directly)
# ---------------------------------------------------------------------------
@dataclass
class WorkerRecord:
    worker_id: str
    backend: str                       # "rocm" | "cuda"
    seed_caps: Dict[str, int]          # advertised {amd,nvidia,amd_hybrid,nvidia_hybrid}
    hostname: str = ""
    spool_root: str = ""
    ssh_address: str = ""
    ssh_user: str = ""


# ---------------------------------------------------------------------------
# Node identity (Binding Decision A) — the coordinator reaches a worker at the
# NODE CONFIG's SSH address/user, NEVER a hostname parsed out of worker_id.
# ---------------------------------------------------------------------------
@dataclass
class NodeConfig:
    """Configured node record for a worker's host. Transfers (Stage 3) use
    ssh_address/ssh_user from HERE; remote spool paths must live under
    spool_root (gate 17)."""
    hostname: str = ""
    spool_root: str = ""
    ssh_address: str = ""
    ssh_user: str = ""


@dataclass
class WorkerConnection:
    """Server-side binding of ONE registered worker's TCP connection
    (Decision A). The connection carries the bound worker identity + node
    record and, per assigned stripe, the ATTEMPT it was handed. L1 pairs that
    recorded attempt with the ledger's authoritative current_attempt so a
    delayed message from a superseded assignment is detectable without any
    per-message `attempt` field (which the protocol does not carry)."""
    worker_id: str
    hostname: str
    backend: str
    seed_caps: Dict[str, int]
    supported_variants: frozenset
    node_config: NodeConfig
    quarantined: bool = False
    quarantine_reason: Optional[str] = None
    # stripe_id -> the attempt this connection was assigned (L1 authority pair)
    assignment_attempts: Dict[str, int] = field(default_factory=dict)

    def record_assignment(self, stripe_id: str, attempt: int) -> None:
        self.assignment_attempts[stripe_id] = attempt


def spool_path_within_root(spool_root: str, spool_path: str) -> bool:
    """True iff spool_path is a normalized absolute path strictly under
    spool_root. normpath collapses `..` so a traversal like
    `<root>/../../etc/x` resolves outside the root and is rejected (gate 17)."""
    if not spool_root or not spool_path:
        return False
    root = os.path.normpath(spool_root)
    p = os.path.normpath(spool_path)
    if not os.path.isabs(root) or not os.path.isabs(p):
        return False
    return p.startswith(root.rstrip(os.sep) + os.sep)


def advertised_effective_cap(
    backend: str, family_name: str, seed_caps: Dict[str, int]
) -> int:
    """The worker's advertised sub-stripe cap for this concrete variant.

    Mirrors range_miner_worker.select_seed_cap() (hybrid phases take the tighter
    cap) but sourced from the worker's REGISTER advertisement rather than local
    argparse — the coordinator must size expected_substripes with the SAME cap
    the worker will use to partition (Blocker 7)."""
    caps = VramCaps(
        amd=seed_caps["amd"],
        nvidia=seed_caps["nvidia"],
        amd_hybrid=seed_caps["amd_hybrid"],
        nvidia_hybrid=seed_caps["nvidia_hybrid"],
    )
    return select_seed_cap(backend, family_name, caps)


# ---------------------------------------------------------------------------
# Macro-stripe partitioner (Blocker 7)
# ---------------------------------------------------------------------------
def partition_macro_stripes(
    total_seeds: int, macro_size: int, base_start: int = 0
) -> List[Tuple[int, int, int]]:
    """Contiguous macro-stripes over [base_start, base_start+total_seeds).

    Returns (stripe_index, seed_start, seed_count) with NO gap/overlap. A
    macro-stripe MAY exceed one GPU cap — the WORKER partitions it into GPU-safe
    sub-stripes at runtime (Blocker 7: macro sizing != sub-stripe sizing)."""
    if macro_size <= 0:
        raise ValueError(f"macro_size must be positive, got {macro_size}")
    if total_seeds < 0:
        raise ValueError(f"total_seeds must be non-negative, got {total_seeds}")
    out: List[Tuple[int, int, int]] = []
    cursor = base_start
    remaining = total_seeds
    idx = 0
    while remaining > 0:
        count = min(macro_size, remaining)
        out.append((idx, cursor, count))
        cursor += count
        remaining -= count
        idx += 1
    return out


def expected_substripes_for(seed_count: int, effective_cap: int) -> int:
    """ceil(seed_count / effective_cap) — the count the worker will report as
    StripeComplete.substripes_done (L8)."""
    if effective_cap <= 0:
        raise ValueError(f"effective_cap must be positive, got {effective_cap}")
    if seed_count <= 0:
        return 0
    return math.ceil(seed_count / effective_cap)


# ---------------------------------------------------------------------------
# [S172-BP §2 — Beta A, binding] THE DERIVED STAGING BURST BOUND
#
# Two PURE functions (no I/O, no coordinator state) so both are unit-testable in
# isolation and neither can drift from the cap logic the worker actually
# partitions with: both resolve caps through `advertised_effective_cap`, which is
# the coordinator's existing single cap path (it wraps the worker's own
# `select_seed_cap`, range_miner_worker.py:472-479), NOT a second phase->cap table.
#
# ⚠ 116 vs 136 — BETA SINGLED THIS DISTINCTION OUT; PRESERVE IT.
#   116 = the EXACT count for the recorded heterogeneous 2026-08-05 assignment
#         (34 + 14 + 34 + 34): three ROCm stripes at cap 2,000,000 and one CUDA
#         stripe at cap 5,000,000, each over stripe_span 67,108,864.
#   136 = the CONSERVATIVE PRE-ASSIGNMENT bound for the same geometry: four
#         simultaneously admitted stripe slots, each sized by the WORST (tightest
#         cap => largest sub-stripe count) worker eligible for that slot, i.e.
#         4 x 34 = 136 when any AMD worker is eligible.
# They are different quantities answering different questions. The RUNTIME uses
# the conservative one, because the assignment is not yet known when capacity must
# already be sized. The exact one is the audit/forensic quantity.
# ---------------------------------------------------------------------------

# Workflow phases 3 and 4 are the hybrid (variable-skip) phases; 1 and 2 are
# constant. Hybrid takes the TIGHTER seed cap (an extra skip_sequences_gpu
# allocation), so it produces MORE sub-stripes per stripe — which is why the
# phase, not just the backend, drives the bound.
_HYBRID_WORKFLOW_PHASES = (3, 4)


def phase_family_probe(phase: int, family_name: Optional[str] = None) -> str:
    """The concrete variant NAME whose hybrid-ness matches `phase`.

    Cap resolution must go through `advertised_effective_cap` (one path, shared
    with the worker). That function keys on a family NAME, not on a phase, so a
    phase-driven caller needs a name whose `is_hybrid_family()` answer matches the
    phase. An explicit `family_name` always wins — a real assignment knows its own
    variant and must not be re-derived from the phase.
    """
    if family_name:
        return family_name
    return "_probe_hybrid" if int(phase) in _HYBRID_WORKFLOW_PHASES else "_probe"


def applicable_seed_cap(
    backend: str, seed_caps: Dict[str, int], phase: int,
    family_name: Optional[str] = None,
) -> int:
    """The seed cap a worker with `seed_caps` will partition with in `phase`.

    Delegates to `advertised_effective_cap` so the bound and the coordinator's own
    `expected_substripes_for` sizing (:364, used by assign_stripes) can never
    diverge — the defect class Beta named in §2.
    """
    return advertised_effective_cap(
        backend, phase_family_probe(phase, family_name), seed_caps)


def _coerce_worker_cap_record(worker: Any, caps: Optional[Dict[str, int]]) -> Tuple[str, Dict[str, int]]:
    """(backend, seed_caps) for one worker record, tolerating the three shapes the
    coordinator actually holds: a WorkerConnection / WorkerRecord (attributes), a
    plain mapping, or a (backend, seed_caps) pair. A worker that advertises no caps
    falls back to the CENTRALLY-resolved `caps` — never to a literal."""
    if isinstance(worker, (tuple, list)) and len(worker) == 2:
        backend, wcaps = worker[0], worker[1]
    elif isinstance(worker, dict):
        backend, wcaps = worker.get("backend"), worker.get("seed_caps")
    else:
        backend = getattr(worker, "backend", None)
        wcaps = getattr(worker, "seed_caps", None)
    if not backend:
        raise ValueError(f"worker record carries no backend: {worker!r}")
    resolved = dict(wcaps) if wcaps else dict(caps or {})
    if not resolved:
        raise ValueError(
            f"worker {backend!r} advertises no seed_caps and no central caps were "
            f"supplied — the bound cannot be derived from nothing")
    return str(backend), resolved


def cohort_capability_signature(worker: Any) -> str:
    """[S172 STAGING-CAPACITY R2 §4] The capability signature frozen per worker at
    retention preflight, and re-checked when a frozen identity RECONNECTS.

    It covers exactly the advertisements that can change the derived retention
    ceiling or a worker's stage membership — nothing else, so an irrelevant
    reconnect difference cannot evict a legitimate worker from its own trial:

      * `backend`            -> selects which cap tier `applicable_seed_cap` reads
      * `seed_caps`          -> the cap values the conservative bound maxes over
      * `supported_variants` -> decides WHICH stages the worker is eligible for

    `supported_variants = None` is preserved distinctly from the empty set: a
    WorkerRecord that advertises nothing is treated as eligible for everything by
    `can_assign_variant`, and collapsing that into `[]` would silently change the
    contract on reconnect.
    """
    variants = getattr(worker, "supported_variants", None)
    caps = getattr(worker, "seed_caps", None) or {}
    payload = {
        "backend": str(getattr(worker, "backend", "") or ""),
        "seed_caps": {str(k): int(v) for k, v in sorted(caps.items())},
        "supported_variants": (None if variants is None
                               else sorted(str(v) for v in variants)),
    }
    return _sha256_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def staging_burst_bound_exact(assignments: Any) -> int:
    """EXACT staging-request burst for a KNOWN assignment (§2, the 116 quantity).

        sum over actual (stripe_span, worker) assignments of
            ceil(stripe_span / applicable_seed_cap(worker, phase))

    `assignments` is an iterable of mappings, each describing ONE assigned stripe:
        stripe_span / seed_count   — the stripe's seed span            (required)
        effective_cap              — the already-resolved cap          (optional)
        backend + seed_caps        — resolve the cap from the worker   (optional)
        phase / workflow_phase     — the workflow phase                (optional)
        family_name                — the concrete variant              (optional)
    `effective_cap`, when present, is used verbatim: `assign_stripes` already
    records it per assignment (:2007) from the very same `advertised_effective_cap`
    call, so consuming it is reuse, not a second derivation.

    Recorded 2026-08-05 assignment => 34 + 14 + 34 + 34 = 116.
    """
    total = 0
    for row in assignments:
        if isinstance(row, dict):
            span = row.get("stripe_span", row.get("seed_count"))
            cap = row.get("effective_cap")
            if cap is None:
                backend, wcaps = _coerce_worker_cap_record(row, row.get("seed_caps"))
                cap = applicable_seed_cap(
                    backend, wcaps,
                    row.get("phase", row.get("workflow_phase", 1)),
                    row.get("family_name"))
        else:
            raise TypeError(
                f"staging_burst_bound_exact expects mappings per assignment, "
                f"got {type(row).__name__}")
        if span is None:
            raise ValueError(f"assignment carries no stripe_span/seed_count: {row!r}")
        total += expected_substripes_for(int(span), int(cap))
    return total


def staging_burst_bound_conservative(
    slots: Any, eligible_workers: Any, phase: int,
    caps: Optional[Dict[str, int]] = None,
    family_name: Optional[str] = None,
) -> int:
    """CONSERVATIVE pre-assignment burst bound (§2, the 136 quantity).

        sum over simultaneously admitted stripe slots of
            max over workers eligible for that slot of
                ceil(stripe_span / applicable_seed_cap(worker, phase))

    This is the bound the RUNTIME uses, because capacity must be sized BEFORE the
    round-robin decides which worker gets which stripe. Taking the max per slot is
    what makes it safe for every assignment the scheduler could still choose.

    `slots` is either
      * a sequence of per-slot stripe SPANS — the honest shape, because the last
        macro-stripe from `partition_macro_stripes` may be shorter than
        `miner_stripe_size`; or
      * an int slot COUNT, which then REQUIRES a uniform span supplied as the
        single-element sequence `[span] * n` by the caller. An int with no spans is
        refused rather than paired with an invented stripe size.
    `eligible_workers` are worker records (WorkerConnection / WorkerRecord / dict /
    (backend, seed_caps) pair). `caps` is the centrally-resolved cap mapping used
    only for a worker that advertises none.

    Four slots of 67,108,864 with any AMD worker (cap 2,000,000) eligible
    => 4 x ceil(67,108,864 / 2,000,000) = 4 x 34 = 136.
    """
    if isinstance(slots, int) and not isinstance(slots, bool):
        raise TypeError(
            "staging_burst_bound_conservative(slots=...) needs the per-slot stripe "
            "SPANS, not a bare count — pass [stripe_span] * n so the bound is "
            "derived from real geometry rather than an assumed stripe size")
    spans = [int(s) for s in slots]
    workers = list(eligible_workers)
    if not workers:
        raise ValueError(
            "staging_burst_bound_conservative requires at least one eligible worker")
    per_worker_caps = [
        applicable_seed_cap(b, c, phase, family_name)
        for b, c in (_coerce_worker_cap_record(w, caps) for w in workers)
    ]
    total = 0
    for span in spans:
        # max over eligible workers == the TIGHTEST cap, which yields the LARGEST
        # sub-stripe count for that slot.
        total += max(expected_substripes_for(span, cap) for cap in per_worker_caps)
    return total


def trial_retention_files_required(
    workflow_stages: Any, stripe_spans: Any, eligible_by_stage: Any,
    caps: Optional[Dict[str, int]] = None,
) -> Tuple[int, List[Dict[str, Any]]]:
    """[S172 STAGING-CAPACITY AMENDMENT §1.2, Beta §3] THE DERIVED WHOLE-TRIAL
    FILE-RETENTION REQUIREMENT.

        trial_retention_files_required =
            sum over every planned workflow phase
                sum over every planned stripe
                    max( expected_substripes ) over workers eligible for that
                                                stripe/phase

    WHY A WHOLE-TRIAL QUANTITY, not the per-stage burst bound: within a trial no
    file may be released before a successful commit (§1.1). Therefore the file
    high-water must retain THE ENTIRE PLANNED TRIAL BY CONSTRUCTION — every stage's
    output coexists on disk until the trial ends.

    This REUSES `staging_burst_bound_conservative` per stage rather than restating
    the inner max-over-eligible-workers arithmetic. That function already computes
    exactly the inner two sums for one phase, resolving caps through
    `advertised_effective_cap` — the coordinator's single cap path, shared with the
    worker. A second derivation here is precisely the drift Beta named in §2.

    ⚠ DO NOT HARDCODE the observed 1,028. That figure is stages 0 and 1 of the
    2026-08-07 sixteen-stripe production run (504 + 524) hitting the 512 ceiling —
    an OBSERVED count for one geometry, not a bound. Beta: *"The whole point of this
    amendment is that the answer comes from the execution geometry."*

    [S172 STAGING-CAPACITY R1, Beta §4 BLOCKER B] ELIGIBILITY IS PER STAGE.
    `eligible_by_stage` maps `(family_name, phase)` -> the workers eligible for THAT
    concrete variant. It is NOT one collection reused across every stage: the
    Phase-4 contract requires a worker to advertise the EXACT concrete variant
    before assignment (`can_assign_variant`), so eligibility is family/phase
    dependent BY CONSTRUCTION and each stage must be sized by the population that
    can actually run it.

    A planned stage with NO eligible worker raises rather than contributing 0 — a
    stage nobody can run must never be sized as free.

    Returns `(total, per_stage)` where `per_stage` carries the audit detail the
    §5 preflight record persists. The caller must not recompute it (Beta: *"No
    parallel second derivation"*).

    `workflow_stages` is the planned [(family_name, phase), ...]; `stripe_spans` the
    per-stripe seed spans from the real macro-stripe partition (so a short final
    stripe is not rounded up to miner_stripe_size).
    """
    stages = [(f, p) for f, p in workflow_stages]
    if not stages:
        raise ValueError(
            "trial_retention_files_required requires at least one planned "
            "workflow stage — a trial with no stages retains nothing and the "
            "bound would silently be 0")
    spans = [int(s) for s in stripe_spans]
    if not spans:
        raise ValueError(
            "trial_retention_files_required requires the planned stripe spans — "
            "an empty partition would derive a 0-file requirement, which would "
            "pass any operator value")
    total = 0
    per_stage: List[Dict[str, Any]] = []
    for family_name, phase in stages:
        key = (family_name, int(phase))
        if key not in eligible_by_stage:
            raise ValueError(
                f"no eligible-worker set was resolved for planned stage "
                f"{key!r} — every planned stage must be resolved BEFORE the "
                f"retention preflight, not inherited from another stage")
        workers = list(eligible_by_stage[key])
        if not workers:
            raise ValueError(
                f"planned stage {key!r} has NO eligible worker advertising that "
                f"concrete variant — the stage cannot run, and sizing it as 0 "
                f"files would let the trial start and then strand")
        stage_files = staging_burst_bound_conservative(
            spans, workers, phase, caps=caps, family_name=family_name)
        total += stage_files
        per_stage.append({
            "family_name": str(family_name),
            "phase": int(phase),
            "eligible_worker_count": len(workers),
            "eligible_worker_ids": sorted(
                str(getattr(w, "worker_id", w)) for w in workers),
            "files": int(stage_files),
        })
    return total, per_stage


# ---------------------------------------------------------------------------
# L8 completion-reconciliation predicate (pure — no I/O)
# ---------------------------------------------------------------------------
@dataclass
class CompletionCheck:
    """Structured result of the L8 predicate so gates can assert each condition
    independently (gate 35 breaks one at a time)."""
    substripes_match: bool
    seed_sum_match: bool
    survivor_sum_match: bool
    coverage_ok: bool
    all_verified: bool
    reasons: List[str] = field(default_factory=list)

    @property
    def reconciled(self) -> bool:
        """The four L8 accounting invariants (independent of staging status)."""
        return (
            self.substripes_match
            and self.seed_sum_match
            and self.survivor_sum_match
            and self.coverage_ok
        )

    @property
    def is_complete(self) -> bool:
        """A stripe may transition to `done` (reconciled AND every shard staged
        + hash-verified). Publish (Phase5Sink) is layered in Stage 4."""
        return self.reconciled and self.all_verified


def _coverage_exact(stripe_start: int, stripe_count: int, shards: List[Dict[str, Any]]) -> bool:
    """Sub-stripe seed ranges must tile [stripe_start, stripe_start+stripe_count)
    with no gap and no overlap."""
    ordered = sorted(shards, key=lambda s: s["seed_start"])
    cursor = stripe_start
    for s in ordered:
        if s["seed_count"] <= 0:
            return False
        if s["seed_start"] != cursor:   # gap (>) or overlap (<)
            return False
        cursor += s["seed_count"]
    return cursor == stripe_start + stripe_count


def evaluate_stripe_completion(
    stripe: Dict[str, Any], shards: List[Dict[str, Any]]
) -> CompletionCheck:
    """L8: a stripe is complete ONLY when ALL of:
      StripeComplete.substripes_done == expected_substripes == count(distinct sub_index)
      sum(shard.seed_count)     == stripe.seed_count
      sum(shard.survivor_count) == StripeComplete.survivors_total
      exact contiguous coverage (no gap/overlap)
      every shard staged + hash-verified
    Any mismatch → NOT complete (feeds the failure/retry path, Blocker 3)."""
    reasons: List[str] = []

    expected = stripe.get("expected_substripes")
    substripes_done = stripe.get("substripes_done")
    distinct = len({s["sub_index"] for s in shards})

    substripes_match = (
        stripe.get("stripe_complete_seen", False)
        and substripes_done is not None
        and expected is not None
        and substripes_done == expected == distinct
    )
    if not substripes_match:
        reasons.append(
            f"substripe count mismatch: complete_seen="
            f"{stripe.get('stripe_complete_seen', False)} "
            f"substripes_done={substripes_done} expected={expected} distinct={distinct}"
        )

    seed_sum = sum(s["seed_count"] for s in shards)
    seed_sum_match = seed_sum == stripe.get("seed_count")
    if not seed_sum_match:
        reasons.append(
            f"seed_count sum {seed_sum} != stripe.seed_count {stripe.get('seed_count')}"
        )

    survivor_sum = sum(s["survivor_count"] for s in shards)
    survivor_sum_match = survivor_sum == stripe.get("survivors_total")
    if not survivor_sum_match:
        reasons.append(
            f"survivor sum {survivor_sum} != survivors_total {stripe.get('survivors_total')}"
        )

    coverage_ok = _coverage_exact(
        stripe.get("seed_start", 0), stripe.get("seed_count", 0), shards
    )
    if not coverage_ok:
        reasons.append("sub-stripe coverage is not exact (gap or overlap)")

    all_verified = bool(shards) and all(
        s["staging_status"] == SH_VERIFIED for s in shards
    )
    if not all_verified:
        reasons.append("not every shard is staged + hash-verified")

    return CompletionCheck(
        substripes_match=substripes_match,
        seed_sum_match=seed_sum_match,
        survivor_sum_match=survivor_sum_match,
        coverage_ok=coverage_ok,
        all_verified=all_verified,
        reasons=reasons,
    )


# ---------------------------------------------------------------------------
# Durable ledger — SQLite sole-writer (adapted from zmq_sqlite_coordinator.py:
# _write_lock + WAL). Do NOT reuse MAX_ATTEMPTS or the one-row job_results table.
# ---------------------------------------------------------------------------
class MinerLedger:
    """Stripe + shard tables. Zeus is the SOLE writer: every write is taken
    under self._write_lock, WAL mode allows concurrent readers. Result
    cardinality is SHARD-level, keyed (run_id, stripe_id, attempt, sub_index)."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._write_lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._write_lock:
            with self._conn() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS stripes (
                        run_id              TEXT NOT NULL,
                        stripe_id           TEXT NOT NULL,
                        seed_start          INTEGER NOT NULL,
                        seed_count          INTEGER NOT NULL,
                        state               TEXT NOT NULL DEFAULT 'pending',
                        claimed_by          TEXT,
                        current_attempt     INTEGER NOT NULL DEFAULT 0,
                        staging_generation  INTEGER NOT NULL DEFAULT 0,
                        expected_substripes INTEGER,
                        lease_expires_at    REAL,
                        phase               INTEGER NOT NULL DEFAULT 0,
                        family_name         TEXT NOT NULL DEFAULT '',
                        phase_degraded      INTEGER NOT NULL DEFAULT 0,
                        stripe_complete_seen INTEGER NOT NULL DEFAULT 0,
                        substripes_done     INTEGER,
                        survivors_total     INTEGER,
                        -- [S172 elapsed_s persistence, Beta R4] The WORKER-REPORTED
                        -- stripe service time. NULLABLE and NULL-by-default: a
                        -- completion that carried no measurement stores NULL, never
                        -- 0.0, so "not reported" stays distinguishable from a real
                        -- zero. Never written from a coordinator-side clock (see
                        -- record_stripe_complete).
                        elapsed_s           REAL,
                        created_at          REAL NOT NULL,
                        PRIMARY KEY (run_id, stripe_id)
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS shards (
                        run_id               TEXT NOT NULL,
                        stripe_id            TEXT NOT NULL,
                        attempt              INTEGER NOT NULL,
                        sub_index            INTEGER NOT NULL,
                        worker_id            TEXT NOT NULL,
                        seed_start           INTEGER NOT NULL,
                        seed_count           INTEGER NOT NULL,
                        survivor_count       INTEGER NOT NULL DEFAULT 0,
                        remote_spool_path    TEXT,
                        local_staged_path    TEXT,
                        size_bytes           INTEGER,
                        sha256               TEXT,
                        staging_status       TEXT NOT NULL DEFAULT 'pending',
                        created_at           REAL NOT NULL,
                        verified_at          REAL,
                        -- SC1: durable remote-deletion status (Decision B)
                        remote_delete_status   TEXT NOT NULL DEFAULT 'none',
                        remote_delete_attempts INTEGER NOT NULL DEFAULT 0,
                        remote_delete_error    TEXT,
                        remote_deleted_at      REAL,
                        -- L2: Phase-5 acknowledgement + local-cleanup seam
                        phase5_status        TEXT NOT NULL DEFAULT 'none',
                        phase5_enqueued_at   REAL,
                        phase5_acked_at      REAL,
                        local_cleanup_status TEXT NOT NULL DEFAULT 'none',
                        local_deleted_at     REAL,
                        PRIMARY KEY (run_id, stripe_id, attempt, sub_index)
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS workers (
                        worker_id               TEXT PRIMARY KEY,
                        hostname                TEXT NOT NULL DEFAULT '',
                        backend                 TEXT NOT NULL DEFAULT '',
                        seed_caps_json          TEXT NOT NULL DEFAULT '{}',
                        supported_variants_json TEXT NOT NULL DEFAULT '[]',
                        spool_root              TEXT NOT NULL DEFAULT '',
                        ssh_address             TEXT NOT NULL DEFAULT '',
                        ssh_user                TEXT NOT NULL DEFAULT '',
                        status                  TEXT NOT NULL DEFAULT 'eligible',
                        quarantine_reason       TEXT,
                        registered_at           REAL NOT NULL
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS reservations (
                        reservation_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_id            TEXT NOT NULL UNIQUE,
                        run_id              TEXT NOT NULL,
                        stripe_id           TEXT NOT NULL,
                        attempt             INTEGER NOT NULL,
                        sub_index           INTEGER NOT NULL,
                        staging_generation  INTEGER NOT NULL,
                        size_bytes          INTEGER NOT NULL,
                        status              TEXT NOT NULL DEFAULT 'held',
                        temp_path           TEXT,
                        staged_path         TEXT,
                        created_at          REAL NOT NULL,
                        released_at         REAL
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS trials (
                        run_id                 TEXT PRIMARY KEY,
                        trial_number           INTEGER,
                        state                  TEXT NOT NULL DEFAULT 'running',
                        abort_event_id         TEXT,
                        abort_cleanup_status   TEXT NOT NULL DEFAULT 'none',
                        commit_event_id        TEXT,
                        commit_delivery_status TEXT NOT NULL DEFAULT 'none',
                        -- [S172 STAGING-CAPACITY AMENDMENT §1.1] Durable cleanup
                        -- status for the SUCCESS path. Deliberately NOT reusing
                        -- `abort_cleanup_status`: the two lifecycles terminate
                        -- differently and a reviewer reading 'abort_cleanup=done'
                        -- on a committed trial would be reading a lie. 'none'
                        -- until a successful commit discharges the reservations.
                        commit_cleanup_status  TEXT NOT NULL DEFAULT 'none',
                        -- [F2 TERMINAL OBSERVABILITY, Beta §11] The AUTHORITATIVE
                        -- terminal record. Written in the SAME UPDATE as the
                        -- state transition (mark_trial_aborted), so a crash can
                        -- never leave state='aborted' with a NULL reason on a
                        -- path that possessed one. `finalized_at` already carries
                        -- terminal TIME; these carry terminal IDENTITY.
                        -- Fields that do not apply to a class stay NULL — a
                        -- coordinator-scoped terminal has no stripe or worker.
                        -- The class is RECORDED, never inferred later from prose.
                        terminal_class         TEXT,
                        terminal_reason        TEXT,
                        terminal_stripe_id     TEXT,
                        terminal_worker_id     TEXT,
                        terminal_attempt       INTEGER,
                        created_at             REAL NOT NULL,
                        finalized_at           REAL
                    )
                """)
                # [S172 STAGING-CAPACITY R1, Beta §5 — REQUIRED] The RETENTION
                # PREFLIGHT PLAN: the planned geometry the admissibility decision
                # was derived from, persisted BEFORE first dispatch.
                #
                # Beta ruled this mandatory, citing the 816/1,028 confusion as its
                # own evidence. A refused trial creates NO stripe rows, so without
                # this table a post-mortem of the most important case — the trial
                # that was refused — has nothing at all to read.
                #
                # A new TABLE, so an existing ledger needs no ALTER: `CREATE TABLE
                # IF NOT EXISTS` is itself the migration.
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS preflight_plans (
                        run_id                TEXT PRIMARY KEY,
                        schema_version        TEXT NOT NULL,
                        created_at            REAL NOT NULL,
                        total_seeds           INTEGER NOT NULL,
                        miner_stripe_size     INTEGER NOT NULL,
                        macro_stripe_count    INTEGER NOT NULL,
                        stripe_spans_json     TEXT NOT NULL,
                        stripe_spans_sha256   TEXT NOT NULL,
                        stages_json           TEXT NOT NULL,
                        per_stage_json        TEXT NOT NULL,
                        caps_json             TEXT NOT NULL,
                        execution_set_sha256  TEXT NOT NULL,
                        required_files        INTEGER NOT NULL,
                        high_water_mode       TEXT NOT NULL,
                        configured_files      INTEGER,
                        resolved_files        INTEGER,
                        admitted              INTEGER NOT NULL
                    )
                """)
                # D0: trial-GLOBAL immutable context, persisted ONCE per run_id
                # before any stripe work. Adjacent to `trials` (not the mutable
                # lifecycle row) precisely because it must NEVER change after trial
                # creation — write-once via INSERT OR IGNORE, no UPDATE path — and
                # must survive a coordinator restart so a manifest can be rebuilt
                # identically from the durable ledger alone (gate D0-4). sessions is
                # stored as JSON.
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS trial_context (
                        run_id             TEXT PRIMARY KEY,
                        trial_number       INTEGER,
                        window_size        INTEGER,
                        window_anchor_val  INTEGER,
                        generator_phase    INTEGER,
                        sessions_json      TEXT,
                        skip_min           INTEGER,
                        skip_max           INTEGER,
                        prng_base          TEXT,
                        forward_threshold  REAL,
                        reverse_threshold  REAL,
                        dataset_sha256     TEXT,
                        residue_sha256     TEXT,
                        created_at         REAL NOT NULL
                    )
                """)
                # [WINDOW-ANCHOR BRIEF I §2.2 / G-MIGRATE] DELIBERATELY NOT the
                # additive idiom used immediately below. An ALTER TABLE ADD COLUMN
                # is right when a column is genuinely NEW and NULL is a truthful
                # value for old rows. It is WRONG here: `offset_val` holds a
                # historical value that drove BOTH the host record slice AND the
                # device pre-advance, so which successor it meant is not
                # recoverable from it. Re-keying it to either field would fabricate
                # provenance for a trial nobody re-ran.
                #
                # CREATE TABLE IF NOT EXISTS above is a no-op against a
                # pre-separation ledger, so without this wall a resumed run_id
                # would either die on a bare KeyError inside a projection or —
                # worse — INSERT OR IGNORE against the old shape and then fail the
                # canonical comparison with the generic "conflicting immutable
                # trial context" message, sending the next reader hunting a config
                # conflict that does not exist. Fail loud, naming the change.
                tc_cols = {
                    r["name"] for r in
                    conn.execute("PRAGMA table_info(trial_context)").fetchall()
                }
                _legacy = "offset_val" in tc_cols
                _absent = [c for c in ("window_anchor_val", "generator_phase")
                           if c not in tc_cols]
                if tc_cols and (_legacy or _absent):
                    raise MinerMetadataError(
                        f"trial_context ledger at {self.db_path!r} predates the "
                        f"window-anchor / generator-phase separation "
                        f"(legacy 'offset_val' present: {_legacy}; missing "
                        f"{_absent!r}). The single scalar `offset` was SPLIT into "
                        f"`window_anchor` (host-side: which observed records form "
                        f"the residue window) and `generator_phase` (device-side: "
                        f"advances before the first comparison). The retired column "
                        f"is NOT migrated, NOT re-keyed and NOT reinterpreted, "
                        f"because which of the two a historical value meant cannot "
                        f"be recovered from the value. Use a new ledger, or resume "
                        f"against one written after the separation. See "
                        f"docs/PROPOSAL_WINDOW_ANCHOR_GENERATOR_PHASE_SEPARATION"
                        f"_v1_1.md §4.1.")
                # [S172 elapsed_s persistence, Beta R4] ADDITIVE migration for a
                # ledger created before the column existed. `CREATE TABLE IF NOT
                # EXISTS` is a no-op on an existing DB, so a pre-R4 miner_ledger.db
                # would otherwise never gain the column and every write would raise.
                # ADD COLUMN with no DEFAULT backfills existing rows as NULL, which
                # is exactly the ruled semantics ("old rows may remain NULL").
                # Idempotent: guarded on the live table shape, never on a version
                # counter nobody maintains.
                stripe_cols = {
                    r["name"] for r in
                    conn.execute("PRAGMA table_info(stripes)").fetchall()
                }
                if "elapsed_s" not in stripe_cols:
                    conn.execute("ALTER TABLE stripes ADD COLUMN elapsed_s REAL")
                # [S172 STAGING-CAPACITY AMENDMENT §1.1] same additive shape for the
                # success-path cleanup status.
                trial_cols = {
                    r["name"] for r in
                    conn.execute("PRAGMA table_info(trials)").fetchall()
                }
                if "commit_cleanup_status" not in trial_cols:
                    conn.execute(
                        "ALTER TABLE trials ADD COLUMN commit_cleanup_status "
                        "TEXT NOT NULL DEFAULT 'none'")
                # [F2 TERMINAL OBSERVABILITY] Same additive shape, same idiom:
                # guarded on the LIVE table shape, never on a version counter
                # nobody maintains. ADD COLUMN with no DEFAULT backfills existing
                # rows as NULL, which is the correct semantics — a trial that
                # terminated before this amendment genuinely has no recorded
                # class, and NULL says exactly that rather than inventing one.
                for _f2_col, _f2_type in (
                    ("terminal_class", "TEXT"),
                    ("terminal_reason", "TEXT"),
                    ("terminal_stripe_id", "TEXT"),
                    ("terminal_worker_id", "TEXT"),
                    ("terminal_attempt", "INTEGER"),
                ):
                    if _f2_col not in trial_cols:
                        conn.execute(
                            f"ALTER TABLE trials ADD COLUMN {_f2_col} {_f2_type}")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_stripe_state "
                    "ON stripes (run_id, state)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_stripe_lease "
                    "ON stripes (run_id, state, lease_expires_at)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_res_status "
                    "ON reservations (status)"
                )
                conn.commit()

    # ----- staging reservations (L2 + §15) ----------------------------------
    def reserve(
        self,
        run_id: str,
        stripe_id: str,
        attempt: int,
        sub_index: int,
        staging_generation: int,
        size_bytes: int,
        high_water_bytes: int,
        high_water_files: int,
        now: Optional[float] = None,
    ) -> Optional[int]:
        """Reserve capacity BEFORE transfer. Capacity is a Zeus-local resource
        shared across all runs, so held bytes/files are summed GLOBALLY. Grants
        only if BOTH marks hold; otherwise returns None (back-pressure). A held
        reservation counts until it is explicitly released (ack + local delete,
        or a failure-path cleanup) — never on mere enqueue."""
        now = time.time() if now is None else now
        with self._write_lock:
            with self._conn() as conn:
                agg = conn.execute(
                    "SELECT COALESCE(SUM(size_bytes),0) AS b, COUNT(*) AS n "
                    "FROM reservations WHERE status='held'"
                ).fetchone()
                held_bytes, held_files = agg["b"], agg["n"]
                if held_bytes + size_bytes > high_water_bytes:
                    return None
                if held_files + 1 > high_water_files:
                    return None
                event_id = event_id_for(
                    run_id, stripe_id, attempt, sub_index, staging_generation)
                try:
                    cur = conn.execute(
                        """INSERT INTO reservations
                           (event_id, run_id, stripe_id, attempt, sub_index,
                            staging_generation, size_bytes, status, created_at)
                           VALUES (?,?,?,?,?,?,?, 'held', ?)""",
                        (event_id, run_id, stripe_id, attempt, sub_index,
                         staging_generation, size_bytes, now),
                    )
                except sqlite3.IntegrityError:
                    # Defect 2 defense-in-depth: UNIQUE(event_id) already holds a
                    # reservation for this immutable event (a duplicate result that
                    # slipped past the _serve_dispatch guard). Do NOT create a
                    # second reservation for one logical shard — return None.
                    return None
                conn.commit()
                return cur.lastrowid

    def get_reservation_by_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM reservations WHERE event_id=?", (event_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def release_reservation(self, reservation_id: int, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        with self._write_lock:
            with self._conn() as conn:
                cur = conn.execute(
                    "UPDATE reservations SET status='released', released_at=? "
                    "WHERE reservation_id=? AND status='held'",
                    (now, reservation_id),
                )
                conn.commit()
                return cur.rowcount == 1

    def set_reservation_paths(
        self, reservation_id: int, temp_path: Optional[str] = None,
        staged_path: Optional[str] = None,
    ) -> None:
        sets, vals = [], []
        if temp_path is not None:
            sets.append("temp_path=?"); vals.append(temp_path)
        if staged_path is not None:
            sets.append("staged_path=?"); vals.append(staged_path)
        if not sets:
            return
        vals.append(reservation_id)
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    f"UPDATE reservations SET {', '.join(sets)} WHERE reservation_id=?",
                    vals,
                )
                conn.commit()

    def get_reservation(self, reservation_id: int) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM reservations WHERE reservation_id=?", (reservation_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def held_bytes(self) -> int:
        with self._conn() as conn:
            return conn.execute(
                "SELECT COALESCE(SUM(size_bytes),0) FROM reservations WHERE status='held'"
            ).fetchone()[0]

    def held_files(self) -> int:
        with self._conn() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM reservations WHERE status='held'"
            ).fetchone()[0]

    # ----- shard staging-status setters -------------------------------------
    def set_shard_staging_status(
        self, run_id: str, stripe_id: str, attempt: int, sub_index: int, status: str
    ) -> bool:
        with self._write_lock:
            with self._conn() as conn:
                cur = conn.execute(
                    "UPDATE shards SET staging_status=? "
                    "WHERE run_id=? AND stripe_id=? AND attempt=? AND sub_index=?",
                    (status, run_id, stripe_id, attempt, sub_index),
                )
                conn.commit()
                return cur.rowcount == 1

    def mark_shard_enqueued(
        self, run_id: str, stripe_id: str, attempt: int, sub_index: int,
        now: Optional[float] = None,
    ) -> None:
        now = time.time() if now is None else now
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    "UPDATE shards SET phase5_status='enqueued', phase5_enqueued_at=? "
                    "WHERE run_id=? AND stripe_id=? AND attempt=? AND sub_index=?",
                    (now, run_id, stripe_id, attempt, sub_index),
                )
                conn.commit()

    def mark_shard_acked(
        self, run_id: str, stripe_id: str, attempt: int, sub_index: int,
        now: Optional[float] = None,
    ) -> None:
        now = time.time() if now is None else now
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    "UPDATE shards SET phase5_status='acked', phase5_acked_at=? "
                    "WHERE run_id=? AND stripe_id=? AND attempt=? AND sub_index=?",
                    (now, run_id, stripe_id, attempt, sub_index),
                )
                conn.commit()

    def mark_shard_local_deleted(
        self, run_id: str, stripe_id: str, attempt: int, sub_index: int,
        now: Optional[float] = None,
    ) -> None:
        now = time.time() if now is None else now
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    "UPDATE shards SET local_cleanup_status='deleted', local_deleted_at=? "
                    "WHERE run_id=? AND stripe_id=? AND attempt=? AND sub_index=?",
                    (now, run_id, stripe_id, attempt, sub_index),
                )
                conn.commit()

    def set_remote_delete(
        self, run_id: str, stripe_id: str, attempt: int, sub_index: int,
        status: str, error: Optional[str], deleted_at: Optional[float],
    ) -> None:
        """SC1: durable remote-deletion status. attempts increments on every try."""
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    """UPDATE shards
                       SET remote_delete_status=?,
                           remote_delete_attempts=remote_delete_attempts+1,
                           remote_delete_error=?, remote_deleted_at=?
                       WHERE run_id=? AND stripe_id=? AND attempt=? AND sub_index=?""",
                    (status, error, deleted_at, run_id, stripe_id, attempt, sub_index),
                )
                conn.commit()

    def get_shard(
        self, run_id: str, stripe_id: str, attempt: int, sub_index: int
    ) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM shards WHERE run_id=? AND stripe_id=? "
                "AND attempt=? AND sub_index=?",
                (run_id, stripe_id, attempt, sub_index),
            ).fetchone()
        return dict(row) if row is not None else None

    def set_stripe_fields(self, run_id: str, stripe_id: str, **fields: Any) -> None:
        """Small typed UPDATE for stripe columns (phase_degraded, claimed_by, ...)."""
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        vals = list(fields.values()) + [run_id, stripe_id]
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    f"UPDATE stripes SET {cols} WHERE run_id=? AND stripe_id=?", vals)
                conn.commit()

    # ----- [R1 §5] retention preflight provenance --------------------------
    PREFLIGHT_PLAN_SCHEMA_VERSION = "s172_preflight_plan_v1"

    def record_preflight_plan(self, run_id: str, detail: Dict[str, Any]) -> None:
        """Persist the retention preflight plan for `run_id`.

        ⚠ EVERY value is taken from `detail`, the record the preflight itself
        derived and consumed. The only computation here is two SHA-256 digests OVER
        those values, so the row cannot disagree with the decision it documents
        (Beta §5: *"No parallel second derivation"*).

        `INSERT OR REPLACE`: the preflight is latched once per trial, so in practice
        one row is written per run; REPLACE keeps the row describing the decision
        actually in force if a run_id is ever re-preflighted."""
        spans_json = json.dumps(detail["stripe_spans"], separators=(",", ":"))
        # The eligible execution set, per stage, as an immutable digest PLUS the
        # backend/cap data needed to re-derive the bound (Beta §5 allows either;
        # per_stage_json carries the identities, so the digest binds them).
        exec_set_repr = json.dumps(
            {"per_stage": detail["per_stage"], "caps": detail["caps"]},
            sort_keys=True, separators=(",", ":"))
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO preflight_plans
                       (run_id, schema_version, created_at, total_seeds,
                        miner_stripe_size, macro_stripe_count, stripe_spans_json,
                        stripe_spans_sha256, stages_json, per_stage_json,
                        caps_json, execution_set_sha256, required_files,
                        high_water_mode, configured_files, resolved_files,
                        admitted)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (run_id,
                     self.PREFLIGHT_PLAN_SCHEMA_VERSION,
                     time.time(),
                     int(detail["total_seeds"]),
                     int(detail["miner_stripe_size"]),
                     int(detail["stripe_count"]),
                     spans_json,
                     _sha256_bytes(spans_json.encode("utf-8")),
                     json.dumps(detail["stages"], separators=(",", ":")),
                     json.dumps(detail["per_stage"], separators=(",", ":")),
                     json.dumps(detail["caps"], sort_keys=True,
                                separators=(",", ":")),
                     _sha256_bytes(exec_set_repr.encode("utf-8")),
                     int(detail["required_files"]),
                     str(detail["mode"]),
                     (None if detail.get("configured_files") is None
                      else int(detail["configured_files"])),
                     (None if detail.get("resolved_files") is None
                      else int(detail["resolved_files"])),
                     1 if detail.get("admitted") else 0),
                )
                conn.commit()

    def get_preflight_plan(self, run_id: str) -> Optional[Dict[str, Any]]:
        """The persisted plan, with its JSON columns decoded — the post-mortem
        read path, and what the gate asserts against."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM preflight_plans WHERE run_id=?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        out = dict(row)
        for col, key in (("stripe_spans_json", "stripe_spans"),
                         ("stages_json", "stages"),
                         ("per_stage_json", "per_stage"),
                         ("caps_json", "caps")):
            out[key] = json.loads(out[col])
        out["admitted"] = bool(out["admitted"])
        return out

    def total_expected_substripes(self) -> int:
        """[S172 STAGING-CAPACITY AMENDMENT §1.2] Sum of `expected_substripes` over
        every stripe the ledger currently records that is not cancelled.

        This is the §1.2 formula applied to the work ACTUALLY ADMITTED rather than
        to a planned trial: each stripe's `expected_substripes` was recorded from
        the assigned worker's own advertised cap (`assign_stripes`), so the sum is
        the number of files that stripe set can produce and must retain. Used only
        by the no-preflight fallback in `effective_high_water_files`."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(COALESCE(expected_substripes, 0)), 0) AS n "
                "FROM stripes WHERE state != ?", (ST_CANCELLED,),
            ).fetchone()
        return int(row["n"] or 0)

    def held_reservations(
        self, run_id: str, stripe_id: Optional[str] = None,
        attempt: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """All still-held reservations for a run (optionally narrowed to one
        stripe/attempt) — the set to release on attempt cleanup or trial abort."""
        q = "SELECT * FROM reservations WHERE status='held' AND run_id=?"
        params: List[Any] = [run_id]
        if stripe_id is not None:
            q += " AND stripe_id=?"; params.append(stripe_id)
        if attempt is not None:
            q += " AND attempt=?"; params.append(attempt)
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(q, params).fetchall()]

    # ----- trial lifecycle (Blocker 2, L3) ----------------------------------
    def create_trial(
        self, run_id: str, trial_number: int, now: Optional[float] = None
    ) -> None:
        now = time.time() if now is None else now
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    """INSERT OR IGNORE INTO trials
                       (run_id, trial_number, state, created_at)
                       VALUES (?,?, 'running', ?)""",
                    (run_id, trial_number, now),
                )
                conn.commit()

    def get_trial(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM trials WHERE run_id=?", (run_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def set_trial_context(
        self, run_id: str, ctx: Dict[str, Any], now: Optional[float] = None
    ) -> None:
        """D0 / Blocker 1: persist the trial-GLOBAL immutable context ONCE per run_id
        via COMPARE-AND-INSERT under the write lock in a single transaction.

          first write           -> insert;
          identical replay      -> idempotent no-op (row unchanged, no raise);
          CONFLICTING re-serve   -> raise MinerMetadataError, ORIGINAL row unchanged.

        `INSERT OR IGNORE` is NO LONGER relied on to enforce immutability (it prevents
        *mutation* but silently accepts a *conflicting* context); it survives only as
        the concurrency-safe insert primitive INSIDE the transaction — a losing
        concurrent (cross-process) insert is then detected by re-reading and comparing,
        so a race resolves to identical->no-op or conflict->raise, never a silent
        divergence where new work runs one config while manifests publish another.

        The read-compare-insert is transactionally protected (self._write_lock AND one
        DB transaction) so two concurrent initializations of the same run_id cannot
        race between the get and the insert. Comparison is SEMANTIC (the same field set
        get_trial_context returns, round-tripped through the same JSON encode/decode)
        so an identical replay compares equal regardless of key spacing or numeric
        string form. Mandatory trial-global/provenance fields must be present and
        non-None, else this fails closed BEFORE any stripe work rather than letting an
        incomplete `{}` reach Phase 5 later. sessions is JSON-encoded (None → [])."""
        now = time.time() if now is None else now
        missing = [k for k in _TRIAL_GLOBAL_FIELDS
                   if k != "sessions" and ctx.get(k) is None]
        missing += [k for k in _PROVENANCE_FIELDS if not ctx.get(k)]
        if missing:
            raise MinerMetadataError(
                f"trial_context for {run_id!r} missing mandatory field(s) {missing!r}; "
                f"refusing to persist an incomplete immutable context (fail-closed)."
            )
        sessions = ctx.get("sessions")
        sessions_json = json.dumps(sessions if sessions is not None else [])
        new_canon = _canonicalize_trial_context(ctx)
        with self._write_lock:
            with self._conn() as conn:
                existing = conn.execute(
                    "SELECT * FROM trial_context WHERE run_id=?", (run_id,)
                ).fetchone()
                if existing is None:
                    # Concurrency-safe insert primitive; a losing concurrent insert is
                    # caught by the re-read + compare below (never assume our row won).
                    conn.execute(
                        """INSERT OR IGNORE INTO trial_context
                           (run_id, trial_number, window_size, window_anchor_val,
                            generator_phase, sessions_json,
                            skip_min, skip_max, prng_base, forward_threshold,
                            reverse_threshold, dataset_sha256, residue_sha256, created_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (run_id, int(ctx["trial_number"]), int(ctx["window_size"]),
                         int(ctx["window_anchor"]), int(ctx["generator_phase"]),
                         sessions_json,
                         int(ctx["skip_min"]), int(ctx["skip_max"]), str(ctx["prng_base"]),
                         float(ctx["forward_threshold"]), float(ctx["reverse_threshold"]),
                         str(ctx["dataset_sha256"]), str(ctx["residue_sha256"]), now),
                    )
                    existing = conn.execute(
                        "SELECT * FROM trial_context WHERE run_id=?", (run_id,)
                    ).fetchone()
                existing_canon = _canonicalize_trial_context(
                    _trial_context_row_to_ctx(existing))
                if existing_canon != new_canon:
                    # Conflict: leave the original row untouched (INSERT OR IGNORE is a
                    # no-op when a row exists) and fail closed BEFORE any stripe work.
                    raise MinerMetadataError(
                        f"conflicting immutable trial context for run_id={run_id!r}: a "
                        f"different window_size/window_anchor/generator_phase/skip/prng_base/"
                        f"threshold/provenance "
                        f"was already persisted; refusing to mutate (fail-closed)."
                    )
                conn.commit()

    def get_trial_context(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Reconstruct the trial-global immutable context from the durable ledger.
        Returns None when none was persisted (a bare unit-test path)."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM trial_context WHERE run_id=?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return _trial_context_row_to_ctx(row)

    def mark_trial_aborted(
        self, run_id: str, abort_event_id: str, now: Optional[float] = None,
        terminal: Optional["TerminalRecord"] = None,
    ) -> bool:
        """Persist the terminal abort. Defect 5: terminal transitions happen ONLY
        from state='running', so committed and aborted are mutually exclusive — a
        COMMITTED trial can NEVER be flipped to aborted. Returns True only for the
        FIRST transition to aborted (exactly one abort event); a trial already
        aborted returns False and keeps its original event id.

        [F2 ATOMICITY, Beta §11] The terminal record is written by THIS statement,
        not by a follow-up UPDATE. One statement, one commit, one rowcount: a
        crash cannot interleave between "the trial is aborted" and "this is why",
        so `state='aborted' AND terminal_class IS NULL` is unreachable for any
        path that possessed a record. A path that genuinely has none (a bare-API
        abort in a unit test) writes NULLs, which is an honest absence rather than
        a fabricated class."""
        now = time.time() if now is None else now
        with self._write_lock:
            with self._conn() as conn:
                cur = conn.execute(
                    """UPDATE trials
                       SET state='aborted', abort_event_id=?,
                           abort_cleanup_status='pending', finalized_at=?,
                           terminal_class=?, terminal_reason=?,
                           terminal_stripe_id=?, terminal_worker_id=?,
                           terminal_attempt=?
                       WHERE run_id=? AND state='running'""",
                    (abort_event_id, now,
                     None if terminal is None else terminal.terminal_class,
                     None if terminal is None else terminal.reason,
                     None if terminal is None else terminal.stripe_id,
                     None if terminal is None else terminal.worker_id,
                     None if terminal is None else terminal.attempt,
                     run_id),
                )
                conn.commit()
                return cur.rowcount == 1

    def set_trial_cleanup_status(self, run_id: str, status: str) -> None:
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    "UPDATE trials SET abort_cleanup_status=? WHERE run_id=?",
                    (status, run_id),
                )
                conn.commit()

    def set_trial_commit_cleanup_status(self, run_id: str, status: str) -> None:
        """[S172 STAGING-CAPACITY AMENDMENT §1.1] Durable record that a SUCCESSFUL
        commit discharged its trial-owned reservations and staged files."""
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    "UPDATE trials SET commit_cleanup_status=? WHERE run_id=?",
                    (status, run_id),
                )
                conn.commit()

    def set_trial_commit_status(self, run_id: str, status: str) -> None:
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    "UPDATE trials SET commit_delivery_status=? WHERE run_id=?",
                    (status, run_id),
                )
                conn.commit()

    def mark_trial_committed(
        self, run_id: str, commit_event_id: str, now: Optional[float] = None
    ) -> bool:
        """Defect 5: commit is a terminal transition ONLY from state='running'
        (mutually exclusive with abort — an aborted trial can NEVER become
        committed, and a committed one stays committed). Records the immutable
        commit event id + a durable 'pending' delivery status. Returns True on the
        FIRST commit transition."""
        now = time.time() if now is None else now
        with self._write_lock:
            with self._conn() as conn:
                cur = conn.execute(
                    """UPDATE trials
                       SET state='committed', commit_event_id=?,
                           commit_delivery_status='pending', finalized_at=?
                       WHERE run_id=? AND state='running'""",
                    (commit_event_id, now, run_id),
                )
                conn.commit()
                return cur.rowcount == 1

    def all_stripes(self, run_id: str) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM stripes WHERE run_id=? ORDER BY stripe_id", (run_id,)
            ).fetchall()]

    def expired_claimed_stripes(
        self, run_id: str, now: float
    ) -> List[Dict[str, Any]]:
        """Stripes whose COMPUTE lease has expired (state='claimed'). staging
        stripes are excluded — they have their own timeout (Blocker 5)."""
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(
                """SELECT * FROM stripes
                   WHERE run_id=? AND state=? AND lease_expires_at IS NOT NULL
                     AND lease_expires_at < ? ORDER BY stripe_id""",
                (run_id, ST_CLAIMED, now),
            ).fetchall()]

    def cancel_active_stripes(self, run_id: str) -> None:
        """Mark every pending/claimed/staging stripe cancelled (whole-trial abort).
        done/failed/cancelled are left as-is."""
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    """UPDATE stripes SET state=?
                       WHERE run_id=? AND state IN (?,?,?)""",
                    (ST_CANCELLED, run_id, ST_PENDING, ST_CLAIMED, ST_STAGING),
                )
                conn.commit()

    # ----- worker registry (Decision A + Blocker 7 quarantine) --------------
    def upsert_worker(
        self,
        worker_id: str,
        hostname: str,
        backend: str,
        seed_caps: Dict[str, int],
        supported_variants: List[str],
        node_config: "NodeConfig",
        status: str,
        quarantine_reason: Optional[str],
        now: Optional[float] = None,
    ) -> None:
        """Durably record a registration + its eligibility. A quarantined worker
        is registered-but-ineligible and remains visible here (never silently
        dropped, never a silently-picked cap)."""
        now = time.time() if now is None else now
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO workers
                       (worker_id, hostname, backend, seed_caps_json,
                        supported_variants_json, spool_root, ssh_address,
                        ssh_user, status, quarantine_reason, registered_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (worker_id, hostname, backend,
                     json.dumps(seed_caps, sort_keys=True),
                     json.dumps(list(supported_variants)),
                     node_config.spool_root, node_config.ssh_address,
                     node_config.ssh_user, status, quarantine_reason, now),
                )
                conn.commit()

    def get_worker(self, worker_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM workers WHERE worker_id=?", (worker_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    # ----- stripe lifecycle -------------------------------------------------
    def add_stripe(
        self,
        run_id: str,
        stripe_id: str,
        seed_start: int,
        seed_count: int,
        family_name: str,
        phase: int,
        now: Optional[float] = None,
    ) -> None:
        now = time.time() if now is None else now
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    """INSERT INTO stripes
                       (run_id, stripe_id, seed_start, seed_count, state,
                        phase, family_name, created_at)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (run_id, stripe_id, seed_start, seed_count, ST_PENDING,
                     phase, family_name, now),
                )
                conn.commit()

    def claim_stripe(
        self,
        run_id: str,
        stripe_id: str,
        worker_id: str,
        attempt: int,
        expected_substripes: int,
        lease_expires_at: float,
    ) -> bool:
        """pending|failed -> claimed. Records the assignment attempt (L1 authority)
        and the expected sub-stripe count (L8). Returns True on transition.

        [F1 §3/§5 + §10] TWO invariants are enforced HERE, in the ledger, rather
        than by the caller checking first:

        1. ONE COMPUTE-ACTIVE CLAIM PER WORKER. A worker that already holds a
           stripe in `claimed` for this run cannot receive a second one.

           ⚠ THE PRECISE CLAIM, and it is narrower than an earlier revision of
           this docstring said (corrected per Beta §10, F1/F2 R1 §D). The existing
           -active SELECT and the claim UPDATE are NOT one SQL statement — they
           are two statements. What serializes them is the coordinator process's
           ledger `_write_lock`, held across both:

               _write_lock
                   -> SELECT an existing compute-active claim for this worker
                   -> if none: UPDATE the requested stripe
                      (the §10 terminal-state guard is embedded in that UPDATE)

           So: WITHIN ONE COORDINATOR PROCESS, the ledger write lock serializes
           the existing-active check and the subsequent claim update. That is the
           whole guarantee. This does NOT claim protection against an independent
           external writer or a second coordinator process — enforcing it against
           those would need database-level enforcement, which is outside F1 and
           deliberately not implemented. It is consistent with the S172
           certification boundary already on record: one active trial per
           coordinator process.

           A violation RAISES (`LeaseInvariantError`) instead of returning False —
           see that class for why silence would defeat G-F1-ONE-ACTIVE.
           `staging` deliberately does NOT count: a stripe whose compute finished
           has released the worker's compute slot (§5), and its lease is already
           NULL.

        2. NO CLAIM AFTER TERMINATION. Once the trial row is `aborted` or
           `committed`, no row may leave `pending` again — otherwise a scheduler
           pass racing the abort could re-arm work that `cancel_active_stripes`
           has already cancelled, which is exactly the post-termination claim
           §10 forbids. Expressed as NOT EXISTS rather than "require running" so
           that the bare-API paths (unit tests that never create a trial row)
           keep working: absence of a trial row is not termination.
        """
        with self._write_lock:
            with self._conn() as conn:
                busy = conn.execute(
                    """SELECT stripe_id FROM stripes
                       WHERE run_id=? AND claimed_by=? AND state=?
                         AND stripe_id<>?""",
                    (run_id, worker_id, ST_CLAIMED, stripe_id),
                ).fetchone()
                if busy is not None:
                    raise LeaseInvariantError(
                        f"worker {worker_id!r} already holds compute-active stripe "
                        f"{busy['stripe_id']!r} for run {run_id!r}; refusing to "
                        f"claim {stripe_id!r} as a second concurrent compute "
                        f"assignment. A queued stripe must stay `pending` with no "
                        f"lease until the worker is compute-idle (F1 §3/§5).")
                cur = conn.execute(
                    """UPDATE stripes
                       SET state=?, claimed_by=?, current_attempt=?,
                           expected_substripes=?, lease_expires_at=?,
                           stripe_complete_seen=0, substripes_done=NULL,
                           survivors_total=NULL
                       WHERE run_id=? AND stripe_id=? AND state IN (?,?)
                         AND NOT EXISTS (SELECT 1 FROM trials t
                                         WHERE t.run_id=?
                                           AND t.state IN ('aborted','committed'))""",
                    (ST_CLAIMED, worker_id, attempt, expected_substripes,
                     lease_expires_at, run_id, stripe_id, ST_PENDING, ST_FAILED,
                     run_id),
                )
                conn.commit()
                return cur.rowcount == 1

    def renew_lease(
        self, run_id: str, stripe_id: str, worker_id: str, new_expiry: float
    ) -> bool:
        """Heartbeats renew leases ONLY while `claimed` and only for the bound
        worker (Blocker 5). A `staging` stripe's lease is never renewed."""
        with self._write_lock:
            with self._conn() as conn:
                cur = conn.execute(
                    """UPDATE stripes SET lease_expires_at=?
                       WHERE run_id=? AND stripe_id=? AND state=? AND claimed_by=?""",
                    (new_expiry, run_id, stripe_id, ST_CLAIMED, worker_id),
                )
                conn.commit()
                return cur.rowcount == 1

    def reclaim_expired_leases(
        self, run_id: str, now: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Reclaim expired COMPUTE leases. Applies ONLY to state='claimed'
        (Blocker 5: `staging` has its own timeout and is never compute-reclaimed,
        so a stripe whose GPU work finished is not duplicately reassigned).

        Fences the superseded assignment by bumping staging_generation (L5) and
        clearing claim fields back to pending. The phase-specific fail-vs-retry
        policy (Blocker 3) is applied by the coordinator in Stage 4; here we only
        surface + requeue the expired compute claims."""
        now = time.time() if now is None else now
        reclaimed: List[Dict[str, Any]] = []
        with self._write_lock:
            with self._conn() as conn:
                rows = conn.execute(
                    """SELECT stripe_id, claimed_by, current_attempt,
                              staging_generation
                       FROM stripes
                       WHERE run_id=? AND state=? AND lease_expires_at IS NOT NULL
                         AND lease_expires_at < ?""",
                    (run_id, ST_CLAIMED, now),
                ).fetchall()
                for row in rows:
                    conn.execute(
                        """UPDATE stripes
                           SET state=?, claimed_by=NULL, lease_expires_at=NULL,
                               staging_generation=staging_generation+1
                           WHERE run_id=? AND stripe_id=?""",
                        (ST_PENDING, run_id, row["stripe_id"]),
                    )
                    reclaimed.append(dict(row))
                conn.commit()
        return reclaimed

    def set_stripe_state(
        self, run_id: str, stripe_id: str, state: str
    ) -> None:
        with self._write_lock:
            with self._conn() as conn:
                conn.execute(
                    "UPDATE stripes SET state=? WHERE run_id=? AND stripe_id=?",
                    (state, run_id, stripe_id),
                )
                conn.commit()

    # ----- shard-level results (Blocker 1) ----------------------------------
    def record_substripe_result(
        self,
        run_id: str,
        stripe_id: str,
        attempt: int,
        sub_index: int,
        worker_id: str,
        seed_start: int,
        seed_count: int,
        survivor_count: int,
        remote_spool_path: Optional[str] = None,
        size_bytes: Optional[int] = None,
        sha256: Optional[str] = None,
        now: Optional[float] = None,
    ) -> bool:
        """Insert ONE shard row keyed (run_id, stripe_id, attempt, sub_index).
        A duplicate (attempt, sub_index) is REJECTED (not overwritten) — a worker
        must never emit the same sub_index twice; overwriting would silently mask
        a coverage/accounting corruption. Returns True if inserted, False if a
        duplicate was rejected or the stripe is not in an accepting state."""
        now = time.time() if now is None else now
        with self._write_lock:
            with self._conn() as conn:
                st = conn.execute(
                    "SELECT state FROM stripes WHERE run_id=? AND stripe_id=?",
                    (run_id, stripe_id),
                ).fetchone()
                if st is None or st["state"] not in (ST_CLAIMED, ST_STAGING):
                    return False
                dup = conn.execute(
                    """SELECT 1 FROM shards
                       WHERE run_id=? AND stripe_id=? AND attempt=? AND sub_index=?""",
                    (run_id, stripe_id, attempt, sub_index),
                ).fetchone()
                if dup is not None:
                    return False
                conn.execute(
                    """INSERT INTO shards
                       (run_id, stripe_id, attempt, sub_index, worker_id,
                        seed_start, seed_count, survivor_count,
                        remote_spool_path, size_bytes, sha256,
                        staging_status, created_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (run_id, stripe_id, attempt, sub_index, worker_id,
                     seed_start, seed_count, survivor_count,
                     remote_spool_path, size_bytes, sha256, SH_PENDING, now),
                )
                conn.commit()
                return True

    def record_stripe_complete(
        self,
        run_id: str,
        stripe_id: str,
        attempt: int,
        worker_id: str,
        substripes_done: int,
        survivors_total: int,
        elapsed_s: Optional[float] = None,
    ) -> bool:
        """StripeComplete arrived: the GPU is free but transfers may still run,
        so claimed -> staging (Blocker 5), NOT straight to done. Stores the two
        authoritative reconciliation inputs (substripes_done, survivors_total).
        Clears the compute lease so the stripe is not compute-reclaimed while
        staging. Returns True on transition.

        [S172 elapsed_s persistence, Beta R4] `elapsed_s` is the WORKER-REPORTED
        stripe service time, persisted verbatim. It is NEVER synthesized here: a
        coordinator-side `time.time()` would measure arrival-to-arrival, a
        different quantity, and substituting it would silently relabel the
        measurement. `None` (a peer that reported nothing) stores NULL, not 0.0.

        ⚠ MEASUREMENT CAVEAT (Beta R4, binding on every consumer of this column):
        this is stripe SERVICE TIME. It is sufficient for per-stripe and per-worker
        rate calculations and for sizing work. It is NOT aggregate cluster
        wall-clock throughput — concurrent workers' intervals OVERLAP. DO NOT
        reconstruct fleet throughput by summing or averaging per-stripe seeds/sec;
        any fleet-level figure needs an overlap-aware makespan denominator.

        Idempotent by construction, inherited rather than added: the UPDATE is
        guarded on `state=ST_CLAIMED`, which the first call clears to ST_STAGING.
        A replayed stripe_complete therefore matches zero rows and cannot
        double-write `elapsed_s` (or any other field)."""
        with self._write_lock:
            with self._conn() as conn:
                cur = conn.execute(
                    """UPDATE stripes
                       SET state=?, stripe_complete_seen=1,
                           substripes_done=?, survivors_total=?,
                           elapsed_s=?,
                           lease_expires_at=NULL
                       WHERE run_id=? AND stripe_id=? AND state=?
                         AND claimed_by=? AND current_attempt=?""",
                    (ST_STAGING, substripes_done, survivors_total,
                     None if elapsed_s is None else float(elapsed_s),
                     run_id, stripe_id, ST_CLAIMED, worker_id, attempt),
                )
                conn.commit()
                return cur.rowcount == 1

    def mark_shard_verified(
        self,
        run_id: str,
        stripe_id: str,
        attempt: int,
        sub_index: int,
        local_staged_path: Optional[str] = None,
        size_bytes: Optional[int] = None,
        sha256: Optional[str] = None,
        now: Optional[float] = None,
    ) -> bool:
        """Mark a shard locally staged + hash-verified. In Stage 1 this is the
        minimal staging stub the harness drives directly; Stage 3 fills the real
        fetch/verify pipeline behind an injectable adapter and calls this."""
        now = time.time() if now is None else now
        sets = ["staging_status=?", "verified_at=?"]
        vals: List[Any] = [SH_VERIFIED, now]
        if local_staged_path is not None:
            sets.append("local_staged_path=?")
            vals.append(local_staged_path)
        if size_bytes is not None:
            sets.append("size_bytes=?")
            vals.append(size_bytes)
        if sha256 is not None:
            sets.append("sha256=?")
            vals.append(sha256)
        vals.extend([run_id, stripe_id, attempt, sub_index])
        with self._write_lock:
            with self._conn() as conn:
                cur = conn.execute(
                    f"""UPDATE shards SET {', '.join(sets)}
                        WHERE run_id=? AND stripe_id=? AND attempt=? AND sub_index=?""",
                    vals,
                )
                conn.commit()
                return cur.rowcount == 1

    # ----- reads ------------------------------------------------------------
    def get_stripe(self, run_id: str, stripe_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM stripes WHERE run_id=? AND stripe_id=?",
                (run_id, stripe_id),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_shards(
        self, run_id: str, stripe_id: str, attempt: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            if attempt is None:
                rows = conn.execute(
                    """SELECT * FROM shards WHERE run_id=? AND stripe_id=?
                       ORDER BY attempt, sub_index""",
                    (run_id, stripe_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT * FROM shards
                       WHERE run_id=? AND stripe_id=? AND attempt=?
                       ORDER BY sub_index""",
                    (run_id, stripe_id, attempt),
                ).fetchall()
        return [dict(r) for r in rows]

    def stripes_by_state(self, run_id: str, state: str) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM stripes WHERE run_id=? AND state=? ORDER BY stripe_id",
                (run_id, state),
            ).fetchall()
        return [dict(r) for r in rows]

    # ----- F1 scheduler queries --------------------------------------------
    def compute_busy_worker_ids(self, run_id: str) -> set:
        """[F1 §3] The worker identities that currently hold a COMPUTE-ACTIVE
        claim for this run — i.e. exactly the workers that may not be handed
        another stripe.

        `staging` is excluded deliberately and this is the §5 rule in one place:
        a stripe whose `StripeComplete` has been accepted no longer occupies its
        worker's compute slot, so the worker is schedulable again while its shards
        are still being staged asynchronously."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT DISTINCT claimed_by FROM stripes
                   WHERE run_id=? AND state=? AND claimed_by IS NOT NULL""",
                (run_id, ST_CLAIMED),
            ).fetchall()
        return {r["claimed_by"] for r in rows}

    def pending_stripes(
        self, run_id: str, stage_prefix: Optional[str] = None,
        *, exact_stripe_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """[F1 §4] The coordinator-owned backlog: rows created for the stage but
        not yet handed to a worker. Ordered by `seed_start` so scheduling is
        deterministic and a replay of the same run produces the same handoffs.

        [F1/F2 R1 BLOCKER A — TWO SELECTORS, NEVER ONE] There are two genuinely
        different questions a caller can ask, and they are now different
        parameters:

          * `stage_prefix`     — LIKE-scoped. "every pending row of THIS STAGE."
            A multi-family workflow's later stages have no rows yet, but a caller
            must never be able to reach across stages even so.
          * `exact_stripe_id`  — IDENTITY. "this one stripe, if it is pending."

        They are mutually exclusive and the caller must SAY WHICH. Nothing here
        inspects the shape of the string to guess what was meant: at the gate-12
        geometry a complete stripe id `run__st0_s1` passed as a prefix ALSO
        matches `run__st0_s10 … s19`, so a caller intending one stripe silently
        selected eleven, and an unrelated sibling could be claimed and reported
        as the reassignment of the failed one."""
        if stage_prefix is not None and exact_stripe_id is not None:
            raise ValueError(
                "pending_stripes accepts stage_prefix OR exact_stripe_id, never "
                "both: they are different questions (LIKE-scoped stage vs stripe "
                "identity) and answering one while the caller meant the other is "
                "the F1/F2 R1 Blocker-A defect.")
        args: List[Any] = [run_id, ST_PENDING]
        if exact_stripe_id is not None:
            selector = " AND stripe_id = ?"
            args.append(exact_stripe_id)
        elif stage_prefix:
            selector = " AND stripe_id LIKE ?"
            args.append(stage_prefix.replace("%", "") + "%")
        else:
            selector = ""
        sql = ("SELECT * FROM stripes WHERE run_id=? AND state=?" + selector
               + " ORDER BY seed_start, stripe_id")
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(sql, tuple(args)).fetchall()]


# ---------------------------------------------------------------------------
# Transfer adapter (Binding Decision B) — coordinator-owned; no new protocol
# message. fetch_remote() pulls a remote spool file to a Zeus-local temp path;
# delete_remote() releases the remote spool AFTER local verification. The harness
# injects a stub; the real adapter (scp/ssh via the NODE CONFIG's address/user)
# lands with the multi-rig work.
# ---------------------------------------------------------------------------
class TransferAdapter:
    def fetch_remote(self, node_config: "NodeConfig", remote_path: str,
                     local_temp_path: str) -> None:
        raise NotImplementedError

    def delete_remote(self, node_config: "NodeConfig", remote_path: str) -> None:
        raise NotImplementedError


class Phase5Sink:
    """Injected Phase-5 interface (L6). Phase 4 hands provisional shard manifests
    and trial lifecycle events across this boundary; the harness injects a stub,
    Phase 5 implements it for real.

    abort_trial() is SYNCHRONOUS (L7 — Team Beta binding ruling, Option A): a
    successful return GUARANTEES Phase 5 has stopped/finished all reads for the
    trial, references no trial-owned staged path, has discarded all provisional
    shards + partial assembly, and will harmlessly ignore later stale manifests.
    There is deliberately NO TrialAbortAck / async callback / abort-timeout state
    machine (the async variant is not approved for Phase 4)."""

    def publish_shard(self, manifest: Dict[str, Any]) -> None:
        raise NotImplementedError

    def commit_trial(self, event: Dict[str, Any]) -> None:
        raise NotImplementedError

    def abort_trial(self, event: Dict[str, Any]) -> None:
        raise NotImplementedError


class StagingError(Exception):
    """Staging misconfiguration or precondition failure (no staging_dir/adapter,
    unknown stripe, escaped spool path)."""


class StagingConfigurationError(StagingError):
    """[S172 Staging Part B, Beta binding ruling §2] The coordinator's staging
    CONFIGURATION is invalid: missing, conflicting, non-absolute, unwritable or
    capacity-invalid.

    NON-RETRYABLE, and deliberately NARROW. A configuration defect is permanent —
    retrying it burns a Q3 retry budget and surfaces downstream as a misleading
    `MinerIngressError` naming thresholds, which is what made the 2026-08-04
    diagnosis take an hour.

    ⚠ This subtype exists so the classification change can be bounded to exactly
    these conditions. `StagingError` itself, and every transient transfer,
    filesystem and capacity-PRESSURE condition (StagingBackPressure,
    StagingHashMismatch, StagingTimeout), KEEP their existing retryable
    classification and their existing Blocker-3 matrix rows.
    """


class StagingRetentionSizingError(StagingConfigurationError):
    """[S172 STAGING-CAPACITY AMENDMENT §1.2] The file high-water cannot retain the
    whole planned trial.

    A `StagingConfigurationError` on purpose: this is a permanent, operator-visible
    sizing defect, never a transient capacity condition. Retrying it would burn a Q3
    budget against a bound that cannot change mid-trial. Raised BEFORE the first
    stripe is dispatched, so a trial that cannot possibly fit never starts —
    Beta was explicit that a warning is insufficient here."""


class StagingPreflightProvenanceError(StagingConfigurationError):
    """[S172 STAGING-CAPACITY R2 §5-A] The retention preflight plan could not be
    durably persisted for a trial that would otherwise have been ADMITTED.

    A `StagingConfigurationError` for the same reason the sizing error is: it is a
    permanent coordinator/infrastructure condition, so it must not consume a Q3
    retry or be charged to a worker. Raised BEFORE the ceiling is installed, before
    the cohort is frozen and before the first `StripeAssign`, so a trial that
    cannot record its own safety decision performs no partial execution.

    Deliberately distinct from `StagingRetentionSizingError`: the sizing refusal
    means "this trial cannot fit", this means "this trial cannot be audited". They
    have different owners and different remedies, and §5-B requires that a
    provenance failure never masks a sizing refusal."""


class TrialAborted(Exception):
    """A lifecycle action was attempted on a terminally-aborted trial
    (e.g. TrialCommit after TrialAbort)."""


class StagingBackPressure(Exception):
    """Reservation denied: granting it would exceed a Zeus-local high-water mark."""


class StagingHashMismatch(Exception):
    """Staged/transferred bytes do not match the advertised size+sha256 (§15).
    The sub-stripe fails to the retry path; delete_remote is NOT invoked."""


class StagingTimeout(Exception):
    """A staging task (fetch/verify/rename) exceeded staging_timeout (Defect 4).
    Its file is removed and reservation released, then the stripe is routed
    through the phase-specific matrix."""


class ThresholdProvenanceError(Exception):
    """[S172 D6, Beta commit ruling] The physical evidence that the requested
    sieve threshold reached the kernel is missing, mismatched or internally
    inconsistent for a D6-generated assignment.

    NON-RECOVERABLE for the trial: raised by the parent BEFORE commit, so a run
    whose kernel filter is unproven can never reach Phase-5 assembly, candidate
    ingress, accumulator mutation or `finalize_run`. It is the completion of the
    threshold correctness fix — without it D6 could certify a generation after
    having observed that the effective threshold was absent or wrong.

    Carries the PRIMARY diagnostic. Abort/cleanup failures that follow must never
    replace or obscure it (the D5 REV2 §7 primary-exception discipline)."""


class MinerMetadataError(Exception):
    """D0 fail-closed: a manifest would publish to Phase 5 with an absent or empty
    mandatory metadata field (or an unresolvable workflow phase). The publish is
    ABORTED — no `{}` trial_metadata is ever handed to Phase 5 (§0.5, gate D0-6)."""


# ---------------------------------------------------------------------------
# D0 — trial-metadata seam (Phase-4 correction, [TB-R3, TB-R1 seam])
#
# Every ShardReadyManifest published to Phase 5 must carry a complete, immutable
# trial_metadata projection so Phase 5 can populate the NPZ window/anchor/skip/
# trial/prng fields WITHOUT re-deriving identity from spool contents. The projection
# is reconstructed durably from the ledger (trial_context row + the stripe's own
# persisted phase/family_name), so it survives a coordinator restart and is
# identical across every one of a run's manifests where trial-global.
# ---------------------------------------------------------------------------

# Trial-GLOBAL immutable fields (identical across every manifest of one run_id).
_TRIAL_GLOBAL_FIELDS = (
    "trial_number", "window_size", "window_anchor", "generator_phase",
    "sessions", "skip_min", "skip_max",
    "prng_base", "forward_threshold", "reverse_threshold",
)
# Provenance (non-NPZ) fields carried for auditability, also trial-global.
_PROVENANCE_FIELDS = ("dataset_sha256", "residue_sha256")
# Phase/stripe-SPECIFIC fields (correct per stripe, derived from the ledger).
_PHASE_SPECIFIC_FIELDS = (
    "workflow_phase", "family_name", "prng_type", "direction", "skip_mode",
    "threshold_used",
)

# The minimum mandatory manifest metadata (§ "Mandatory manifest metadata"). Every
# published shard MUST carry all of these (non-empty) or publication fails closed.
MANDATORY_MANIFEST_METADATA = (
    "trial_number", "window_size", "window_anchor", "generator_phase",
    "sessions", "skip_min", "skip_max",
    "prng_base", "prng_type", "family_name", "direction", "skip_mode",
    "workflow_phase", "forward_threshold", "reverse_threshold",
)
# Provenance fields are also required on the manifest (retained separately, non-NPZ).
_MANDATORY_PROVENANCE = ("dataset_sha256", "residue_sha256")

# String-identity fields whose EMPTY string is as invalid as absence.
_NON_EMPTY_STRING_FIELDS = frozenset({
    "prng_base", "prng_type", "family_name", "direction", "skip_mode",
    "dataset_sha256", "residue_sha256",
})

# Mandatory keys the raw serve `context` MUST supply to build the immutable trial
# context (Blocker 2: no numeric/family fallback may substitute for a missing field).
# sessions is intentionally excluded — it is optional and normalized None -> [].
_SERVE_CONTEXT_REQUIRED = (
    "trial_number", "window_size", "window_anchor", "generator_phase",
    "skip_min", "skip_max",
    "prng_base", "forward_threshold", "reverse_threshold",
)


def _trial_context_row_to_ctx(row: Any) -> Dict[str, Any]:
    """Map a durable `trial_context` row to the SAME semantic dict get_trial_context
    returns (12 trial-global + provenance), so an existing row and a fresh ctx can be
    canonicalized and compared field-for-field (Blocker 1)."""
    d = dict(row)
    return {
        "trial_number":      d["trial_number"],
        "window_size":       d["window_size"],
        "window_anchor":     d["window_anchor_val"],
        "generator_phase":   d["generator_phase"],
        "sessions":          json.loads(d["sessions_json"]),
        "skip_min":          d["skip_min"],
        "skip_max":          d["skip_max"],
        "prng_base":         d["prng_base"],
        "forward_threshold": d["forward_threshold"],
        "reverse_threshold": d["reverse_threshold"],
        "dataset_sha256":    d["dataset_sha256"],
        "residue_sha256":    d["residue_sha256"],
    }


def _canonicalize_trial_context(ctx: Dict[str, Any]) -> str:
    """Canonical SEMANTIC form of a trial context for the immutability comparison
    (Blocker 1). Each field is coerced to the SAME type the durable row stores
    (int / float / str; sessions as a decoded list; None sessions -> []), then the
    whole dict is round-tripped through a sorted-key JSON encode so an identical
    replay compares EQUAL regardless of JSON key spacing or numeric string form.
    Comparison is by VALUE, never raw row bytes."""
    sessions = ctx.get("sessions")
    return json.dumps(
        {
            "trial_number":      int(ctx["trial_number"]),
            "window_size":       int(ctx["window_size"]),
            "window_anchor":     int(ctx["window_anchor"]),
            "generator_phase":   int(ctx["generator_phase"]),
            "sessions":          sessions if sessions is not None else [],
            "skip_min":          int(ctx["skip_min"]),
            "skip_max":          int(ctx["skip_max"]),
            "prng_base":         str(ctx["prng_base"]),
            "forward_threshold": float(ctx["forward_threshold"]),
            "reverse_threshold": float(ctx["reverse_threshold"]),
            "dataset_sha256":    str(ctx["dataset_sha256"]),
            "residue_sha256":    str(ctx["residue_sha256"]),
        },
        sort_keys=True,
    )


def build_trial_context_from_serve(
    context: Dict[str, Any], dataset_sha256: str, residue_sha256: str
) -> Dict[str, Any]:
    """Blocker 2 fail-closed seam: project the durable trial-context dict from the raw
    serve `context` with NO fallback substitution for any mandatory field.

    The pre-fix serve path substituted concrete values (family_name for a missing
    prng_base; 0 / -1 / 0.0 for missing numerics) BEFORE the mandatory-field guard,
    turning a missing field into apparently-present-but-semantically-malformed
    metadata that slipped through. Here every mandatory field is required-key access;
    a missing key (or a None/empty prng_base) raises MinerMetadataError BEFORE any
    stripe assignment/dispatch, so a missing mandatory field can never reach Phase 5
    as present-but-wrong metadata. dataset_sha256/residue_sha256 are coordinator-
    computed and passed in (not defaulted)."""
    missing = [k for k in _SERVE_CONTEXT_REQUIRED if context.get(k) is None]
    if missing:
        raise MinerMetadataError(
            f"serve context missing mandatory field(s) {sorted(missing)!r}; refusing "
            f"to build an immutable trial context with fallback substitutes (fail-closed)."
        )
    prng_base = context["prng_base"]          # required-key access, no family fallback
    if prng_base is None or (isinstance(prng_base, str) and prng_base.strip() == ""):
        raise MinerMetadataError(
            "prng_base missing/empty in trial context (fail-closed; no family_name fallback)."
        )
    return {
        "trial_number":      int(context["trial_number"]),
        "window_size":       int(context["window_size"]),
        "window_anchor":     int(context["window_anchor"]),
        "generator_phase":   int(context["generator_phase"]),
        "sessions":          context.get("sessions"),
        "skip_min":          int(context["skip_min"]),
        "skip_max":          int(context["skip_max"]),
        "prng_base":         prng_base,
        "forward_threshold": float(context["forward_threshold"]),
        "reverse_threshold": float(context["reverse_threshold"]),
        "dataset_sha256":    dataset_sha256,
        "residue_sha256":    residue_sha256,
    }


def workflow_phase_semantics(phase: int) -> Tuple[str, str]:
    """§6.8 workflow table → the (direction, skip_mode) identity of a workflow
    phase. EXPLICIT strings, derived from the phase number via the shared table —
    NOT inferred downstream from a numeric phase, and NOT hardcoded to any one base
    family (the same table holds for every prng_base). Hard-fails on an unknown
    phase (fail-closed, gate D0-3).

      1 → forward/constant   2 → reverse/constant
      3 → forward/variable   4 → reverse/variable
    """
    table = {
        1: ("forward", "constant"),
        2: ("reverse", "constant"),
        3: ("forward", "variable"),
        4: ("reverse", "variable"),
    }
    try:
        return table[int(phase)]
    except (KeyError, ValueError, TypeError):
        raise MinerMetadataError(
            f"unknown workflow phase {phase!r}: expected 1..4 (§6.8). Cannot resolve "
            f"direction/skip_mode — refusing to publish a manifest with inferred "
            f"identity."
        )


# [SKIP-DELIVERY SWITCH] (docs/drafts/miner_skip_switch_v1/PLAN.md; owner 2026-11-21
# 09:54 PST "sounds resonalble", 16:54 PST "yes"). The worker records each constant
# candidate's winning skip in a uint8 `best_skips` slot (miner/range_miner_worker.py
# :1382), so a delivered bound above 255 would serialize wrongly (Beta X-SKIP-F1 R1 Q4).
CONSTANT_SKIP_DELIVERY_MAX = 255
SKIP_DELIVERY_PARAM = "deliver_skip_range"


def validate_skip_delivery(value: Any, *pair: Any, where: str) -> bool:
    """THE one validator of the skip-delivery switch, used by every entry point: the
    CLI (window_optimizer.py), WATCHER params and search open
    (utils/step1_search_ledger.presented_configuration), the Step 1 child
    (window_optimizer_integration_final.py), the volume estimator
    (utils/survivor_volume_estimator.validate_geometry) and the coordinator
    (run_trial_miner, build_stripe_assign_payload). Beta X-MINER-SKIP-SWITCH R1 Q4.

    `value` is the switch: exactly `True` or `False`. A caller passes `False` when the
    key is ABSENT, so absent and false are the same off state; anything else (None, "",
    "true", 1, ...) is REFUSED, never read as off. When on and a `pair` (skip_min,
    skip_max) is given, it must be plain ints with 0 <= skip_min <= skip_max <= 255:
    the worker records each constant candidate's winning skip in a uint8 `best_skips`
    slot (miner/range_miner_worker.py:1382). Off, the pair is not examined, so the
    baseline is unchanged. Returns the switch. Raises MinerMetadataError."""
    if value is not True and value is not False:
        raise MinerMetadataError(
            f"{where}: {SKIP_DELIVERY_PARAM} must be a bool (true or false); got "
            f"{value!r} ({type(value).__name__}). Refused, never read as off.")
    if not value or not pair:
        return value
    if len(pair) != 2:
        raise MinerMetadataError(f"{where}: expected (skip_min, skip_max), got {pair!r}")
    skip_min, skip_max = pair
    for name, v in (("skip_min", skip_min), ("skip_max", skip_max)):
        if isinstance(v, bool) or not isinstance(v, int):
            raise MinerMetadataError(
                f"{where}: {name} must be a plain int to be delivered (got {v!r}, "
                f"{type(v).__name__}); nothing was created or dispatched")
    if not 0 <= skip_min <= skip_max <= CONSTANT_SKIP_DELIVERY_MAX:
        raise MinerMetadataError(
            f"{where}: delivered skip range [{skip_min}, {skip_max}] is outside "
            f"0 <= skip_min <= skip_max <= {CONSTANT_SKIP_DELIVERY_MAX} (best_skips is "
            f"uint8); nothing was created or dispatched")
    return value


def derive_trial_metadata(
    trial_ctx: Dict[str, Any], stripe: Dict[str, Any]
) -> Dict[str, Any]:
    """Build the ONE immutable trial_metadata projection for a shard's manifest from
    the durable ledger: trial-GLOBAL fields from the persisted `trial_context` row,
    phase-SPECIFIC fields from the stripe's own persisted `phase`/`family_name`.

    Direction / skip_mode come from workflow_phase_semantics (the §6.8 table via the
    resolved base — never hardcoded to Java LCG). prng_type is the canonical
    encoding key (`prng_base` for constant, `prng_base + '_hybrid'` for variable),
    matching utils/prng_encoding's contract; direction is carried as its own
    explicit field, not folded into prng_type. threshold_used is the forward or
    reverse threshold selected by direction.

    Raises MinerMetadataError (fail-closed) if the phase is unresolvable. Field
    presence/emptiness is enforced separately by validate_trial_metadata so the
    single failure point covers both this path and a hand-built manifest.
    """
    phase = stripe.get("phase")
    family_name = stripe.get("family_name")
    direction, skip_mode = workflow_phase_semantics(phase)
    prng_base = trial_ctx.get("prng_base")
    prng_type = prng_base if skip_mode == "constant" else f"{prng_base}_hybrid"
    threshold_used = (trial_ctx.get("forward_threshold") if direction == "forward"
                      else trial_ctx.get("reverse_threshold"))
    meta: Dict[str, Any] = {
        # trial-global (identical across the run's manifests)
        "trial_number":      trial_ctx.get("trial_number"),
        "window_size":       trial_ctx.get("window_size"),
        "window_anchor":     trial_ctx.get("window_anchor"),
        "generator_phase":   trial_ctx.get("generator_phase"),
        "sessions":          trial_ctx.get("sessions"),
        "skip_min":          trial_ctx.get("skip_min"),
        "skip_max":          trial_ctx.get("skip_max"),
        "prng_base":         prng_base,
        "forward_threshold": trial_ctx.get("forward_threshold"),
        "reverse_threshold": trial_ctx.get("reverse_threshold"),
        # phase/stripe-specific (correct per stripe)
        "workflow_phase":    int(phase) if phase is not None else None,
        "family_name":       family_name,
        "prng_type":         prng_type,
        "direction":         direction,
        "skip_mode":         skip_mode,
        "threshold_used":    threshold_used,
        # provenance (non-NPZ)
        "dataset_sha256":    trial_ctx.get("dataset_sha256"),
        "residue_sha256":    trial_ctx.get("residue_sha256"),
    }
    return meta


def validate_trial_metadata(meta: Dict[str, Any]) -> None:
    """Fail-closed gate (§0.5, gate D0-6): a manifest may NOT publish to Phase 5
    unless every mandatory field is present and non-empty. A missing key, a None
    value, or an empty string in an identity/provenance field RAISES
    MinerMetadataError before publication — the coordinator never emits a `{}` (or
    partially-populated) trial_metadata to the sink. Numeric 0 / -1 are legitimate
    values (window_anchor 0, generator_phase 0, skip_min 0, trial_number -1)
    and pass."""
    required = list(MANDATORY_MANIFEST_METADATA) + list(_MANDATORY_PROVENANCE)
    missing = [k for k in required if k not in meta or meta[k] is None]
    if missing:
        raise MinerMetadataError(
            f"manifest trial_metadata missing mandatory field(s) {missing!r}; "
            f"refusing to publish to Phase 5 (fail-closed)."
        )
    empty = [k for k in _NON_EMPTY_STRING_FIELDS
             if k in meta and isinstance(meta[k], str) and meta[k].strip() == ""]
    if empty:
        raise MinerMetadataError(
            f"manifest trial_metadata has empty identity field(s) {empty!r}; "
            f"refusing to publish to Phase 5 (fail-closed)."
        )


@dataclass
class StagingTask:
    """Immutable identity carried by every async staging task/callback (L5):
    (run_id, stripe_id, attempt, sub_index, staging_generation). The callback
    re-checks this against the live ledger before ANY rename/ledger-update/
    enqueue/delete_remote so a superseded attempt's completion cannot publish."""
    reservation_id: int
    run_id: str
    stripe_id: str
    attempt: int
    sub_index: int
    staging_generation: int
    kind: str                          # 'inline' | 'remote'
    temp_path: str
    staged_path: str
    expected_size: int
    expected_sha256: str
    payload_bytes: Optional[bytes] = None
    remote_spool_path: Optional[str] = None
    node_config: Optional[NodeConfig] = None


class ServeLoopTiming:
    """[F1 LEASE-ORIGIN REPAIR — serve-loop instrumentation, Beta-AUTHORIZED
    2026-08-11] Duration and high-water accounting for one `serve_trial` loop.

    WHY IT EXISTS, AND WHAT IT IS NOT. Gate-12 attempt 4 shows a single serve-loop
    iteration whose captured clock was **272.3 s** old by the time it reached the
    scheduler, and the coordinator log is empty across the whole interval
    (19:15:42.900 -> 19:22:52.014). The initiating cause of that delay is NOT
    recoverable from any artifact the run produced — the worker logs are 90 bytes
    each. This exists so the NEXT occurrence is diagnosable. It is emphatically
    NOT a redesign of the scheduler, and it does not compensate for the delay: the
    lease-origin defect is fixed at the boundary where a lease becomes
    authoritative, which is a correctness question, and this is an observability
    question that happens to share a symptom.

    BEHAVIOUR MUST NOT CHANGE, so:
      * every clock read is `time.perf_counter()` — MONOTONIC, and deliberately
        NOT `time.time()`. It can never be mistaken for a lease origin, it cannot
        be perturbed by (or perturb) a gate that controls the wall clock, and a
        step of the system clock cannot manufacture a spurious high-water.
        [R1.3, Beta 2026-08-12] THAT CLAIM IS ABOUT THE INSTRUMENT AS WIRED, not
        only about this class. The first implementation computed the iteration's
        clock age at the CALL SITE as `time.time() - now` and passed the number
        in, so the instrument as a whole did read the wall clock and the gate —
        which inspected only this class — could not see it. The age is now derived
        from the monotonic mark this object already holds (`_last_top`), and the
        loop's `now` survives ONLY as the wall-time LABEL (`loop_now_age_at`) that
        lets a reader find the instant in the coordinator log. No production
        wall-clock read exists anywhere for instrumentation.
      * nothing here is read by any decision path. It accumulates and it prints.
      * `stop()` and `summary()` cannot raise on a caller error — an instrument
        that can kill a trial is worse than no instrument (the §4 Alpha guard Beta
        approved for the back-pressure summary, applied to a second summary).

    Following the `[S172-BP] summary` idiom (`log_staging_backpressure_summary`):
    ONE structured, grep-stable terminal record per trial, carrying totals and
    MAXIMA rather than a per-iteration log that would bury the signal it exists to
    surface — at attempt 4's 0.1 s poll a per-iteration line is ~4,300 records per
    stage."""

    # The loop's own phases, in execution order. `iteration` is measured top-of-
    # loop to top-of-loop — PLUS an explicit terminal close, see
    # `close_current_iteration` — so it accounts for EVERY path through the body,
    # including the `continue`s that skip the rest of it AND the final iteration,
    # which by construction has no next top-of-loop to close it.
    # [ATTEMPT-6 §8.6.3] `admission` is the bounded registration-service turn. It
    # is TOP-LEVEL, not nested inside `drain`: it happens outside the inbound
    # drain entirely, and charging it to `msg` (which IS nested in `drain`) would
    # break the partition `unattributed_total` is a residual over.
    SEGMENTS = ("iteration", "accept", "drain", "msg", "deadline",
                "stage_setup", "schedule", "dispatch", "expiry", "advance",
                "admission", "staging", "pump")
    # [R1.2, Beta 2026-08-12] SEGMENTS THAT ARE MEASURED INSIDE ANOTHER SEGMENT.
    # `msg` is timed inside `drain`, so subtracting both from the iteration total
    # charged message-dispatch time TWICE and `unattributed_total` was not the
    # "loop time inside no named segment" the record claims. Attribution now
    # subtracts the TOP-LEVEL segments only; the nested totals are still reported,
    # they are just not part of the residual arithmetic. Declared as data rather
    # than hardcoded into `metrics()` so that adding a nested segment is a
    # one-line, visible decision instead of a silent double-count.
    NESTED_SEGMENTS = ("msg", "staging", "pump")

    # ----------------------------------------------------------------------
    # [MP-1 DRAIN ATTRIBUTION] THE ATTRIBUTION IS THREE LEVELS DEEP, AND EVERY
    # LEVEL SUMS TO ITS PARENT WITH A NAMED REMAINDER. There is no level at
    # which time simply goes missing.
    #
    #   L1  iteration = accept + admission + drain + deadline + stage_setup
    #                 + schedule + dispatch + expiry + advance + LOOP_REMAINDER
    #   L2  drain     = msg + DRAIN_REMAINDER
    #   L3  msg       = staging + pump + MSG_REMAINDER
    #
    # `staging` and `pump` are EXCLUSIVE (self) times taken from the coordinator's
    # thread-keyed phase stack, which is why L3 partitions exactly even though
    # `_pump_deferred` is reachable from INSIDE `enqueue_staging` on the same
    # thread: the nested pump's time is already removed from `staging`'s
    # exclusive figure, so subtracting both cannot double-count. Inclusive
    # figures are reported separately by the coordinator and are never used in
    # this arithmetic.
    #
    # THE REMAINDER IS A BUCKET WITH A NAME, NEVER A SILENT GAP (R1.2's lesson,
    # applied per iteration instead of once per run): the pre-MP-1 instrument
    # computed ONE residual over the WHOLE trial, so a single iteration that
    # spent all its time outside every named phase was averaged into ~4,300
    # others and disappeared. Each level now carries its own per-iteration
    # residual TOTAL, MAXIMUM and the wall-clock instant of that maximum.
    LEVEL1_SEGMENTS = ("accept", "admission", "drain", "deadline",
                       "stage_setup", "schedule", "dispatch", "expiry",
                       "advance")
    LEVEL2_PARENT = "drain"
    LEVEL2_CHILDREN = ("msg",)
    LEVEL3_PARENT = "msg"
    LEVEL3_CHILDREN = ("staging", "pump")

    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self._last_top: Optional[float] = None
        self._last_top_wall: Optional[float] = None
        self.iterations = 0
        self.total: Dict[str, float] = {k: 0.0 for k in self.SEGMENTS}
        self.count: Dict[str, int] = {k: 0 for k in self.SEGMENTS}
        self.maximum: Dict[str, float] = {k: 0.0 for k in self.SEGMENTS}
        # The wall-clock instant at which the worst iteration STARTED, so a future
        # reader can jump straight to that point in the coordinator log rather
        # than knowing only that a bad iteration happened somewhere.
        self.max_iteration_at: Optional[float] = None
        # THE DIAGNOSTIC THAT NAMES THE DEFECT'S PRECONDITION: how stale the
        # iteration's shared `now` already was when the scheduler ran. This is the
        # quantity that was 272.3 s in attempt 4. It stays observable AFTER the
        # repair precisely so the underlying delay cannot hide behind the fix.
        self.loop_now_age_max = 0.0
        self.loop_now_age_at: Optional[float] = None
        self.exit_seconds: Optional[float] = None
        # ------------------------------------------------------------------
        # [ATTEMPT-6 §8.5.2 / M-4] THE TWO RESIDUALS, MADE NAMEABLE.
        #
        # `K_i` — the COMPOSITE control block for one iteration (deadline +
        # stage_setup + schedule + dispatch + expiry + advance). A composite
        # maximum is NOT derivable from six independent per-segment maxima, and
        # the composite is the quantity the recurrence actually names: without it
        # a single 200-second expiry pass appears only as `expiry_max=200.0`, with
        # no instant, no stage and no counts.
        #
        # `drain_stop_*` — WHY each drain ended. A drain that stops on the deadline
        # in normal operation says `D` is too small for the geometry; a drain that
        # NEVER stops on the deadline says FAIR-1/FAIR-2 are not exercising
        # anything. Without these counters both failure modes are invisible and a
        # gate can go green on an untouched code path.
        #
        # NO NEW CLOCK READ IS INTRODUCED ANYWHERE IN THIS CLASS: `stop()` already
        # takes exactly one `perf_counter()` reading and now RETURNS the elapsed
        # value, so the serve loop composes `K_i` from readings that were already
        # being taken. The monotonic-only property and the scripted-clock gates
        # that pin it are therefore untouched.
        # ------------------------------------------------------------------
        self.control_block_max = 0.0
        self.control_block_at: Optional[float] = None
        self.control_block_total = 0.0
        self.control_block_count = 0
        self.slow_control_events = 0
        self.slow_msg_events = 0
        self.drain_stop_counts: Dict[str, int] = {
            "empty": 0, "deadline": 0, "count_guard": 0}
        self.admission_dispositions_max = 0
        # ------------------------------------------------------------------
        # [MP-1] PER-ITERATION ATTRIBUTION STATE.
        #
        # `_iter` is the CURRENT iteration's per-segment accumulator, reset at
        # every `tick()` and read once when that iteration is closed. It exists
        # because the run-scoped residual cannot answer "which iteration lost
        # the time" — and `_close_iteration` reads it with NO CLOCK READ OF ITS
        # OWN, which is load-bearing: `test_s172_f1_lease_origin` drives this
        # class through a scripted monotonic clock and asserts the script is
        # consumed exactly, so an extra read here would red a certified gate
        # while changing nothing about the measurement.
        self._iter: Dict[str, float] = {k: 0.0 for k in self.SEGMENTS}
        self.remainder_total: Dict[str, float] = {
            "loop": 0.0, "drain": 0.0, "msg": 0.0}
        self.remainder_max: Dict[str, float] = {
            "loop": 0.0, "drain": 0.0, "msg": 0.0}
        self.remainder_max_at: Dict[str, Optional[float]] = {
            "loop": None, "drain": None, "msg": None}
        # A NEGATIVE REMAINDER IS A MEASUREMENT DEFECT, NOT A ZERO. It means the
        # children summed to MORE than the parent, i.e. the nesting declaration
        # above no longer matches the wiring. Clamping alone would hide exactly
        # that, so every clamp is counted and reported; a non-zero value here
        # invalidates the level it belongs to and must be read as such.
        self.remainder_negative: Dict[str, int] = {
            "loop": 0, "drain": 0, "msg": 0}
        # The FULL per-segment breakdown of the single worst iteration — the one
        # artifact that answers "where did that iteration's time go" without
        # requiring the reader to correlate nine independent maxima that may
        # each come from a different iteration.
        self.iteration_max_parts: Dict[str, float] = {}
        # ---- drain-pass census (the servicing-order evidence) --------------
        # Per drain pass: how many frames it took, how many DISTINCT connections
        # it serviced, and how many connections were live at the time. The
        # primary hypothesis — "each pass could service only the head of the
        # connection set" — is exactly the statement
        # `distinct_conns_serviced << connections_live`, sustained. Without
        # these three numbers that hypothesis is not falsifiable from any record
        # the coordinator emits.
        self.drain_passes = 0
        self.drain_frames_total = 0
        self.drain_pass_frames_max = 0
        self.drain_pass_conns_max = 0
        self.drain_pass_conns_min: Optional[int] = None
        self.drain_pass_live_max = 0
        # Passes that serviced FEWER distinct connections than were live. A
        # count, not a ratio: a ratio of two maxima taken at different instants
        # is not a measurement of anything.
        self.drain_passes_partial = 0
        # ---- window accumulators (the build-up series) ---------------------
        # Deltas since the last window, reset by `take_window()`. Kept as their
        # own dict rather than derived by differencing the cumulative totals,
        # because differencing requires the reader to hold the previous record
        # and a dropped log line would then silently corrupt the series.
        self._win: Dict[str, Any] = {}
        self._reset_window()

    # -- measurement -------------------------------------------------------
    def _reset_window(self) -> None:
        """[MP-1] Zero the window accumulators. Never reads a clock — the window
        CLOCK belongs to the coordinator's rate limiter (`time.monotonic`), and
        this class is pinned to `perf_counter` only."""
        self._win = {
            "iterations": 0,
            "segments": {k: 0.0 for k in self.SEGMENTS},
            "segment_max": {k: 0.0 for k in self.SEGMENTS},
            "remainder": {"loop": 0.0, "drain": 0.0, "msg": 0.0},
            "remainder_max": {"loop": 0.0, "drain": 0.0, "msg": 0.0},
            "drain_passes": 0,
            "drain_frames": 0,
            "drain_pass_conns_max": 0,
            "drain_pass_conns_min": None,
            "drain_pass_live_max": 0,
            "drain_passes_partial": 0,
            "drain_stop": {"empty": 0, "deadline": 0, "count_guard": 0},
        }

    def take_window(self) -> Dict[str, Any]:
        """[MP-1] Hand out the accumulated window and start a fresh one.

        Returns a DETACHED copy (R3-1: `dict(x)` alone is not a snapshot — the
        nested per-segment maps would come back as shared references and the
        caller would serialize live objects while the next window mutated them).
        The reset is part of the same call precisely so the series cannot
        double-count a window that was emitted twice."""
        try:
            out = {
                "iterations": self._win["iterations"],
                "segments": dict(self._win["segments"]),
                "segment_max": dict(self._win["segment_max"]),
                "remainder": dict(self._win["remainder"]),
                "remainder_max": dict(self._win["remainder_max"]),
                "drain_passes": self._win["drain_passes"],
                "drain_frames": self._win["drain_frames"],
                "drain_pass_conns_max": self._win["drain_pass_conns_max"],
                "drain_pass_conns_min": self._win["drain_pass_conns_min"],
                "drain_pass_live_max": self._win["drain_pass_live_max"],
                "drain_passes_partial": self._win["drain_passes_partial"],
                "drain_stop": dict(self._win["drain_stop"]),
            }
            self._reset_window()
            return out
        except Exception:                                        # noqa: BLE001
            return {}

    def tick(self, wall_now: Optional[float] = None) -> None:
        """Top of the loop. Closes out the previous iteration's wall time."""
        mark = time.perf_counter()
        if self._last_top is not None:
            self._close_iteration(mark - self._last_top,
                                  at=self._last_top_wall)
        self._reset_iteration()
        self._last_top = mark
        self._last_top_wall = wall_now
        self.iterations += 1

    def _reset_iteration(self) -> None:
        for k in self._iter:
            self._iter[k] = 0.0

    def _close_iteration(self, seconds: float,
                         at: Optional[float] = None) -> None:
        """[MP-1] Record one closed iteration AND reconcile its three levels.

        NO CLOCK READ. Every input is a value `_record` already accumulated for
        this iteration, so this is pure arithmetic over numbers that were
        measured when they happened. That property is what lets the scripted-
        clock gates keep asserting an exact read count."""
        self._record("iteration", seconds, at=at)
        try:
            l1_named = sum(self._iter[s] for s in self.LEVEL1_SEGMENTS)
            self._reconcile("loop", seconds, l1_named, at)
            self._reconcile(
                "drain", self._iter[self.LEVEL2_PARENT],
                sum(self._iter[s] for s in self.LEVEL2_CHILDREN), at)
            self._reconcile(
                "msg", self._iter[self.LEVEL3_PARENT],
                sum(self._iter[s] for s in self.LEVEL3_CHILDREN), at)
            self._win["iterations"] += 1
            for k in self.SEGMENTS:
                v = self._iter[k]
                self._win["segments"][k] += v
                if v > self._win["segment_max"][k]:
                    self._win["segment_max"][k] = v
        except Exception:                                        # noqa: BLE001
            pass

    def _reconcile(self, level: str, parent: float, children: float,
                   at: Optional[float]) -> None:
        """One level's named remainder for ONE iteration."""
        residual = parent - children
        if residual < 0.0:
            self.remainder_negative[level] += 1
            residual = 0.0
        self.remainder_total[level] += residual
        self._win["remainder"][level] += residual
        if residual > self.remainder_max[level]:
            self.remainder_max[level] = residual
            self.remainder_max_at[level] = at
        if residual > self._win["remainder_max"][level]:
            self._win["remainder_max"][level] = residual

    def note_subphase(self, segment: str, seconds: float) -> None:
        """[MP-1] Record an already-measured EXCLUSIVE sub-phase delta taken from
        the coordinator's thread-keyed phase stack.

        Separate from `stop()` because the measurement did not happen here and
        there is no start mark to subtract: the serve loop reads the delta of
        its OWN thread's exclusive accumulator across one `dispatch_inbound_
        result` call. A negative delta is impossible for a monotonically
        accumulating counter and is clamped rather than trusted."""
        try:
            self._record(segment, max(0.0, float(seconds)))
        except Exception:                                        # noqa: BLE001
            pass

    def note_drain_pass(self, frames: int, distinct_connections: int,
                        connections_live: Optional[int]) -> None:
        """[MP-1 §B] ONE drain pass's servicing census.

        `connections_live` is `None` when the live set could not be read — and
        it stays `None`, because a pass that serviced 3 of an UNKNOWN number of
        connections is not evidence of anything and must never be counted as a
        partial pass (VIR-5: unobservable is not clean)."""
        try:
            self.drain_passes += 1
            self._win["drain_passes"] += 1
            f = int(frames)
            self.drain_frames_total += f
            self._win["drain_frames"] += f
            if f > self.drain_pass_frames_max:
                self.drain_pass_frames_max = f
            c = int(distinct_connections)
            if c > self.drain_pass_conns_max:
                self.drain_pass_conns_max = c
            if (self.drain_pass_conns_min is None
                    or c < self.drain_pass_conns_min):
                self.drain_pass_conns_min = c
            if c > self._win["drain_pass_conns_max"]:
                self._win["drain_pass_conns_max"] = c
            if (self._win["drain_pass_conns_min"] is None
                    or c < self._win["drain_pass_conns_min"]):
                self._win["drain_pass_conns_min"] = c
            if connections_live is not None:
                live = int(connections_live)
                if live > self.drain_pass_live_max:
                    self.drain_pass_live_max = live
                if live > self._win["drain_pass_live_max"]:
                    self._win["drain_pass_live_max"] = live
                if c < live:
                    self.drain_passes_partial += 1
                    self._win["drain_passes_partial"] += 1
        except Exception:                                        # noqa: BLE001
            pass

    def close_current_iteration(self) -> None:
        """[R1.1, Beta 2026-08-12] CLOSE THE ITERATION THAT IS CURRENTLY OPEN.
        Idempotent, and it is the whole reason the instrument can see the event it
        was built for.

        `tick()` records an iteration only when the NEXT one begins. On terminal
        exit there is no next `tick()`, so the iteration that ITSELF ended the
        trial — the exact class of event this exists to diagnose — was absent from
        `iteration_total`, `iteration_max`, `max_iteration_at` and therefore from
        `unattributed_total`. **Attempt 4's anomalous 272.3 s iteration WAS the
        terminal iteration**: the instrumentation as first built would have missed
        the event it was built for, and the gate covering it encoded the same
        wrong expectation and turned green.

        Called as the FIRST statement of `serve_trial`'s `finally`, before the exit
        timer starts, so `iteration` covers the loop and `exit_seconds` covers the
        teardown with neither overlapping the other. Idempotency is structural —
        the open mark is cleared — so a second call records nothing and does not
        even read the clock. A later `tick()` simply opens a new iteration."""
        try:
            if self._last_top is None:
                return
            self._close_iteration(time.perf_counter() - self._last_top,
                                  at=self._last_top_wall)
            self._reset_iteration()
            self._last_top = None
            self._last_top_wall = None
        except Exception:                                        # noqa: BLE001
            pass

    @staticmethod
    def start() -> float:
        return time.perf_counter()

    def stop(self, segment: str, started: float) -> Optional[float]:
        """[ATTEMPT-6] Now RETURNS the elapsed seconds it just recorded (or None
        on a caller error), so the serve loop can compose the per-iteration
        control-block total and detect a slow message WITHOUT taking a second
        clock reading. Additive: every existing caller ignores the value."""
        try:
            elapsed = time.perf_counter() - started
            self._record(segment, elapsed)
            return elapsed
        except Exception:                                        # noqa: BLE001
            return None

    def note_control_block(self, seconds: float,
                           at: Optional[float] = None) -> None:
        """Record one iteration's COMPOSITE `K_i`. `seconds` is summed by the
        caller from values `stop()` already returned — no clock read here."""
        try:
            self.control_block_total += float(seconds)
            self.control_block_count += 1
            if seconds > self.control_block_max:
                self.control_block_max = float(seconds)
                self.control_block_at = at
        except Exception:                                        # noqa: BLE001
            pass

    def note_drain_stop(self, reason: str) -> None:
        try:
            if reason in self.drain_stop_counts:
                self.drain_stop_counts[reason] += 1
                # [MP-1] the same fact, windowed, so "the drain started ending
                # on its deadline halfway through the run" is readable as a
                # series instead of only as a run total.
                self._win["drain_stop"][reason] += 1
        except Exception:                                        # noqa: BLE001
            pass

    def note_admission_dispositions(self, n: int) -> None:
        try:
            if n > self.admission_dispositions_max:
                self.admission_dispositions_max = int(n)
        except Exception:                                        # noqa: BLE001
            pass

    def note_loop_now_age(self, wall_now: Optional[float] = None) -> None:
        """How stale the iteration's shared `now` already was when the scheduler
        ran — the quantity that was 272.3 s in attempt 4.

        [R1.3, Beta 2026-08-12] THE AGE IS DERIVED HERE, FROM THE MONOTONIC MARK
        THIS OBJECT ALREADY TOOK AT THE TOP OF THE ITERATION. The caller no longer
        computes it, because the only way for a caller to compute it was
        `time.time() - now`, which put a wall-clock read into production purely to
        feed an instrument and made the monotonic-only claim false as wired. Since
        `now = time.time()` is the first statement of the loop body and `tick()`
        is the second, `perf_counter() - _last_top` measures the same interval,
        monotonically, and cannot be moved by a system-clock step.

        `wall_now` is the loop's `now` retained ONLY as a LABEL, so a reader can
        jump to that instant in the coordinator log. It is never arithmetic."""
        try:
            if self._last_top is None:
                return
            age = time.perf_counter() - self._last_top
            if age > self.loop_now_age_max:
                self.loop_now_age_max = float(age)
                self.loop_now_age_at = wall_now
        except Exception:                                        # noqa: BLE001
            pass

    def _record(self, segment: str, seconds: float,
                at: Optional[float] = None) -> None:
        if segment not in self.total:
            return
        self.total[segment] += seconds
        self.count[segment] += 1
        # [MP-1] the SAME value into the current iteration's accumulator, so the
        # per-iteration reconciliation reads exactly the numbers the run totals
        # are built from. One recording site, two scopes — never two sites.
        if segment in self._iter:
            self._iter[segment] += seconds
        if seconds > self.maximum[segment]:
            self.maximum[segment] = seconds
            if segment == "iteration":
                self.max_iteration_at = at
                # [MP-1] THE WORST ITERATION'S FULL BREAKDOWN, captured at the
                # moment it becomes the worst. Nine independent per-segment
                # maxima can each come from a DIFFERENT iteration, so they
                # cannot be added up and read as a profile of any single one —
                # which is precisely the mistake a reader makes when the profile
                # is the thing they want.
                parts = dict(self._iter)
                parts["iteration"] = seconds
                parts["remainder_loop"] = max(
                    0.0, seconds - sum(self._iter[s]
                                       for s in self.LEVEL1_SEGMENTS))
                self.iteration_max_parts = parts

    # -- reporting ---------------------------------------------------------
    def metrics(self) -> Dict[str, Any]:
        elapsed = time.perf_counter() - self._t0
        m: Dict[str, Any] = {
            "loop_seconds": elapsed,
            "iterations": self.iterations,
            "loop_now_age_max": self.loop_now_age_max,
            "loop_now_age_at": self.loop_now_age_at,
            "max_iteration_at": self.max_iteration_at,
            "exit_seconds": self.exit_seconds,
        }
        for seg in self.SEGMENTS:
            m[f"{seg}_total"] = self.total[seg]
            m[f"{seg}_max"] = self.maximum[seg]
            m[f"{seg}_count"] = self.count[seg]
        # Whatever the loop spent OUTSIDE every measured segment. A large residual
        # is itself the finding: it says the delay is not in any phase this
        # instrument names, which is a different investigation from a named phase
        # being slow, and the two must not be confusable.
        #
        # [R1.2, Beta 2026-08-12] THE SUBTRACTION IS OVER NON-OVERLAPPING TOP-LEVEL
        # SEGMENTS ONLY. `msg` is timed INSIDE `drain`; subtracting both charged
        # message dispatch twice and drove the residual toward zero exactly when
        # the loop was busiest with messages — i.e. it under-reported unexplained
        # time in the case the instrument exists to detect. Nested totals remain
        # reported (`msg_total`, `msg_max`, `msg_count`); they are simply not part
        # of the residual, because a residual is only meaningful over a partition.
        named = sum(self.total[s] for s in self.SEGMENTS
                    if s != "iteration" and s not in self.NESTED_SEGMENTS)
        m["unattributed_total"] = max(0.0, self.total["iteration"] - named)
        # [ATTEMPT-6 §8.5.2 / M-4] additive series; nothing above is altered.
        m["control_block_max"] = self.control_block_max
        m["control_block_at"] = self.control_block_at
        m["control_block_total"] = self.control_block_total
        m["control_block_count"] = self.control_block_count
        m["slow_control_events"] = self.slow_control_events
        m["slow_msg_events"] = self.slow_msg_events
        m["drain_stop_empty"] = self.drain_stop_counts["empty"]
        m["drain_stop_deadline"] = self.drain_stop_counts["deadline"]
        m["drain_stop_count_guard"] = self.drain_stop_counts["count_guard"]
        # The vacuity signal FAIR-1/FAIR-2 assert on: a drain that never reached
        # its budget proves nothing about a budget.
        m["drain_deadline_hits"] = self.drain_stop_counts["deadline"]
        m["admission_dispositions_max_per_iteration"] = (
            self.admission_dispositions_max)
        # ------------------------------------------------------------------
        # [MP-1] THE THREE-LEVEL RECONCILIATION, and the drain-pass census.
        # Additive: nothing above is altered, and `unattributed_total` keeps its
        # certified definition and its certified value.
        #
        # `loop_remainder_total` and `unattributed_total` are the SAME quantity
        # computed two different ways — one as a per-iteration sum, one as a
        # run-total subtraction — and their agreement is a cross-check a gate
        # asserts. They can differ ONLY by clamped negative residuals, which is
        # why `remainder_negative_loop` is reported beside them rather than
        # being quietly absorbed.
        for level in ("loop", "drain", "msg"):
            m[f"{level}_remainder_total"] = self.remainder_total[level]
            m[f"{level}_remainder_max"] = self.remainder_max[level]
            m[f"{level}_remainder_max_at"] = self.remainder_max_at[level]
            m[f"remainder_negative_{level}"] = self.remainder_negative[level]
        m["iteration_max_parts"] = dict(self.iteration_max_parts)
        m["drain_passes"] = self.drain_passes
        m["drain_frames_total"] = self.drain_frames_total
        m["drain_pass_frames_max"] = self.drain_pass_frames_max
        m["drain_pass_conns_max"] = self.drain_pass_conns_max
        m["drain_pass_conns_min"] = self.drain_pass_conns_min
        m["drain_pass_live_max"] = self.drain_pass_live_max
        m["drain_passes_partial"] = self.drain_passes_partial
        # THE PER-FRAME COST OF THE DRAIN, which is the quantity the 2.5x
        # question is actually about. `None` when no frame was drained — a rate
        # with no denominator is UNOBSERVED, never zero (VIR-5), and a zero here
        # would read as "the drain was free" on a run where it never ran.
        m["drain_seconds_per_frame"] = (
            None if not self.drain_frames_total
            else self.total["drain"] / self.drain_frames_total)
        m["msg_seconds_per_frame"] = (
            None if not self.count["msg"]
            else self.total["msg"] / self.count["msg"])
        return m


class PhaseCharge:
    """[MP-1 DRAIN ATTRIBUTION] ONE re-entrant, THREAD-KEYED phase charge.

    WHY THIS EXISTS RATHER THAN A `_sl.start()/stop()` PAIR. The two sub-phases
    MP-1 must name — `staging` (the serve loop's synchronous turn inside
    `enqueue_staging`) and `pump` (`_pump_deferred`) — are entered from inside
    `_serve_dispatch`, several frames below the loop that owns the
    `ServeLoopTiming` object, and `pump` additionally runs on the STAGING
    EXECUTOR's completion callback thread, which has no serve-loop object at
    all. A start/stop pair at a serve-loop call site cannot reach either.

    THREAD ATTRIBUTION IS THE POINT (design constraint 5, R1-A's rule). The same
    phase name is charged by more than one thread, and summing them would
    manufacture a serve-loop cost out of work the serve loop never did — the
    worker-side mirror of that error is exactly what R1-A fixed when a
    heartbeat thread's 200 s send was being charged to a mining thread's stripe.
    Every charge is keyed by `threading.get_ident()` and labelled with the
    thread's name, so the serve loop's share is READ, never inferred.

    EXCLUSIVE TIME IS WHAT MAKES THE PARTITION SUM. `_pump_deferred` is
    reachable from inside `enqueue_staging` on the same thread (failfast ->
    `_on_staging_failed` -> `_pump_deferred`), so charging both INCLUSIVELY and
    then subtracting both from `msg` would double-count the nested pump and
    drive the residual negative — the R1.2 defect, one level down. Each frame
    therefore reports:

        inclusive  = wall time between enter and exit
        exclusive  = inclusive - (time spent in phases nested INSIDE it)

    and `msg = staging_exclusive + pump_exclusive + msg_remainder` holds by
    construction under every nesting.

    IT CANNOT PERTURB WHAT IT OBSERVES. It touches no ledger state, calls no
    decision path, and every method is wrapped so that a caller error, a missing
    thread-local or a clock anomaly degrades to "no charge" instead of raising
    into a production path. `__exit__` always returns False, so it never
    swallows the exception of the block it wraps."""

    __slots__ = ("_coord", "_name", "_frame")

    def __init__(self, coord: Any, name: str) -> None:
        self._coord = coord
        self._name = name
        self._frame: Optional[list] = None

    def __enter__(self) -> "PhaseCharge":
        try:
            stack = self._coord._phase_stack()
            # [name, started_perf, seconds_charged_by_nested_children]
            self._frame = [self._name, time.perf_counter(), 0.0]
            stack.append(self._frame)
        except Exception:                                        # noqa: BLE001
            self._frame = None
        return self

    def __exit__(self, *exc: Any) -> bool:
        try:
            frame = self._frame
            self._frame = None
            if frame is None:
                return False
            stack = self._coord._phase_stack()
            # Pop OUR frame by identity, not by position: a nested charge that
            # failed to push (the degraded path above) must not cause this exit
            # to pop somebody else's frame and corrupt the parent's child total.
            if stack and stack[-1] is frame:
                stack.pop()
            elif frame in stack:
                stack.remove(frame)
            inclusive = time.perf_counter() - frame[1]
            exclusive = inclusive - frame[2]
            if stack:
                stack[-1][2] += inclusive
            self._coord._charge_phase(self._name, inclusive, exclusive)
        except Exception:                                        # noqa: BLE001
            pass
        return False


# ---------------------------------------------------------------------------
# Coordinator (Stage-1 core + Stage-2 identity + Stage-3 staging)
# ---------------------------------------------------------------------------
class RangeMinerCoordinator:
    """Owns the ledger, config, and the stripe state machine. Stage 2 adds
    connection-bound identity + registration validation + L1 fencing; Stage 3
    the staging pipeline; Stage 4 the retry matrix + trial lifecycle +
    Phase5Sink. This class deliberately performs NO Phase-5 assembly."""

    def __init__(
        self,
        config: CoordinatorConfig,
        ledger: MinerLedger,
        transfer: Optional[TransferAdapter] = None,
        phase5_sink: Optional["Phase5Sink"] = None,
    ):
        self.config = config
        self.ledger = ledger
        self.transfer = transfer
        # Injected Phase-5 interface (L6). None -> the coordinator still tracks the
        # bounded queue + lifecycle; sink calls are simply skipped in that case.
        self.phase5_sink = phase5_sink
        # worker_id -> live WorkerConnection (Decision A binding)
        self.connections: Dict[str, WorkerConnection] = {}
        # [DEFECT A §15] worker_id -> how many times it has completed a REGISTER
        # handshake in the CURRENT trial, so the observability record can say
        # REGISTERED vs RECONNECTED. Run-scoped: cleared at each serve_trial, so a
        # later trial's first registration is never mislabelled a reconnect. It is
        # a record-keeping counter ONLY — nothing reads it to decide eligibility,
        # which stays with the frozen execution set.
        self._registration_generation: Dict[str, int] = {}
        # Manifests published to Phase 5 this run (attempt-scoped, Blocker 2).
        # Test-inspectable; the real handoff is phase5_sink.publish_shard.
        self.enqueued: List[Dict[str, Any]] = []
        # Injectable final-rename primitive so the atomic-write-failure path is
        # exercisable (gate 36); production default is os.replace.
        self._atomic_replace = os.replace
        # [S172 D6] Threshold provenance (Beta §3) AND the parent-side
        # fail-closed gate over it (Beta's commit ruling). Three legs, recorded
        # separately and never reconciled by assumption:
        #   requested — WindowConfig.forward/reverse_threshold (trial context)
        #   payload   — what build_stripe_assign_payload actually emitted
        #   effective — what the kernel actually filtered at, reported BACK by
        #               the worker off the real executor
        # ONE registry, keyed run_id -> (stripe_id, attempt), feeds BOTH the
        # audit record and the validator, so reported and enforced cannot drift.
        self._assignment_provenance: Dict[str, Dict[tuple, Dict[str, Any]]] = {}
        self._provenance_lock = threading.RLock()
        # Defect 4: a BOUNDED staging executor separate from the abort-cleanup one,
        # so blocking fetch/verify/rename runs OFF the socket dispatch loop.
        self._staging_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._cleanup_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        # Defect 4/5: serialize lifecycle mutations (finalize/publish/matrix/commit)
        # so concurrent staging-executor + dispatch threads cannot double-publish or
        # race a terminal transition. RLock: a thread may re-enter its own section.
        self._lifecycle_lock = threading.RLock()
        # Defect 2 (C3): a bounded admission semaphore so the number of retained
        # in-flight staging payloads (queued + active) is capped, not just active
        # threads. Sized to (staging_workers + staging_queue_depth), created lazily.
        self._staging_sem: Optional[threading.BoundedSemaphore] = None
        # Defect 3 (C3): stripe-level admission. `_admitted` maps a live attempt to
        # its committed high-water footprint (files, bytes) so a NEW attempt is only
        # admitted when its WHOLE attempt still fits alongside the committed ones —
        # an admitted attempt is then guaranteed to be able to stage all its
        # sub-stripes (no self-inflicted capacity deadlock). `_deferred` holds
        # sub-stripes whose attempt could not be admitted yet; they resume
        # (nonblocking) when capacity frees, instead of timing out into the matrix.
        self._admission_lock = threading.Lock()
        self._admitted: Dict[Tuple[str, str, int], Dict[str, int]] = {}
        self._deferred: List[tuple] = []
        # [S172-BP §1.2] PER-CONNECTION PAUSE STATE. `_paused_connections` maps a
        # connection key (the raw socket) to its pause record; insertion order IS
        # the FIFO resume order (Beta B.3 fairness). A paused connection holds AT
        # MOST ONE already-decoded envelope, in the reader thread — never here.
        #
        # This is deliberately PER CONNECTION and never global: pausing one reader
        # must not touch another connection's reader, the accept loop, or the serve
        # loop. The serve loop stays single-threaded and reads this state only for
        # the §1.4 lease exemption and the §1.5 capacity timeout.
        self._pause_lock = threading.Lock()
        self._paused_connections: "OrderedDict[Any, Dict[str, Any]]" = OrderedDict()
        # [S172 STAGING-CAPACITY AMENDMENT §1.4, Beta §5] STAGING-EXECUTOR
        # RESERVATION WAITS — the second capacity blocker class.
        #
        # `_paused_connections` observes only the READER side. A staging worker
        # looping in `StagingBackPressure` inside `_run_staging_job` pauses NO
        # connection, so with this registry absent the bounded timeout could not
        # see it at all: the 2026-08-07 run sat ~19 minutes against a 600 s bound
        # because `staging_capacity_timeout_expired()` read an empty pause registry
        # and truthfully answered "nothing is waiting".
        #
        # Deliberately under THE SAME `_pause_lock`, not a second lock: the timeout
        # decision is "oldest blocker across BOTH classes", and that has to be one
        # atomic read or the two registries can race and each look younger than the
        # bound while their true oldest exceeds it.
        self._staging_reservation_waits: "OrderedDict[Any, Dict[str, Any]]" = \
            OrderedDict()
        # [S172-BP AMENDMENT F1] INGRESS RESUME CREDIT. A wake must CONSUME the
        # capacity observation that produced it, or one freed slot satisfies the
        # check repeatedly and wakes the whole paused fleet. At most ONE credit is
        # outstanding at a time; it is granted either by a capacity-release event
        # (`_grant_resume_credit`) or taken by the FIFO-head reader's own defensive
        # poll (`_try_self_resume`). `_resume_credit_holder` is the connection key
        # that owns the outstanding credit, so clearing is attributable and
        # idempotent.
        #
        # [S172-BP AMENDMENT F1-R — WHERE THE RESERVATION ENDS]
        # Round 1 cleared the credit at `inbound.put`. That is INGRESS, not
        # consumption: the freed staging slot is consumed only when the serve loop
        # later dispatches that envelope into `enqueue_staging`, and in the gap the
        # envelope is in `inbound` while the slot is still physically free — so the
        # next FIFO-head reader finds credits == 0 and `staging_can_accept()` true
        # ON THE SAME SLOT. Two wakes, one slot. The credit therefore now rides
        # WITH the envelope and is released at DISPOSITION by the single-threaded
        # serve path (Beta F1-R §4 i-iv): admission acquired, retained in the
        # bounded deferred queue, rejected by the existing identity/attempt/dedup/
        # terminal fence, or connection/trial terminated with the envelope
        # discarded. `_resume_credit_worker` / `_resume_credit_since` exist only so
        # the §4 metrics can report WHO holds an outstanding reservation and for
        # how long — they are never read by the credit arithmetic itself.
        #
        # [S172-BP AMENDMENT F1-R2a — THE CREDIT IS A TOKEN, NOT A SOCKET]
        # Round 2 released the reservation on `rawsock is holder` alone. That
        # identity admits the WRONG envelope: an OLDER, UNCREDITED result from the
        # credit-holder's own connection — one that was already sitting in
        # `inbound` before the pause ever happened — dispatches FIRST, is rejected
        # by the existing fence (so it consumes no capacity at all), and its
        # `finally` clears the credit. The credited envelope is still queued, the
        # slot is still physically free, and the next FIFO head wakes on it: F1's
        # two-wakes-one-slot defect, re-entered through an earlier arrival rather
        # than a later one. "The first result after resume" was never the right
        # identity — it excludes LATER traffic, not EARLIER traffic.
        # `_resume_credit_id` is therefore a monotonically increasing token minted
        # at GRANT, carried ON the envelope through `inbound`, and matched EXACTLY
        # at disposition. `_resume_credit_seq` only ever increases, so a token is
        # unique for the lifetime of the coordinator and can never be confused
        # with a later grant to the same socket.
        self._resume_credits_outstanding: int = 0
        self._resume_credit_holder: Any = None
        self._resume_credit_worker: Optional[str] = None
        self._resume_credit_since: Optional[float] = None
        self._resume_credit_id: Optional[int] = None
        self._resume_credit_seq: int = 0
        # [S172-BP AMENDMENT F2] LEASE-EXEMPTION RESUME GRACE. worker_id -> the
        # absolute time until which `process_lease_expiry` still skips that
        # worker's stripes AFTER its connection has left `_paused_connections`.
        # The window exists because a resumed reader DEREGISTERS FIRST, delivers
        # its held envelope, and only later delivers the heartbeat that was queued
        # behind it: without the grace, a pause of up to
        # `staging_capacity_timeout` (600 s) against a `compute_lease_timeout` of
        # 300 s leaves the stripe expirable in exactly that window. Written by the
        # reader thread under `_pause_lock` — a coordinator dict, NEVER the ledger,
        # so the reader rule ("touches NO ledger state") is preserved.
        self._capacity_resume_grace: Dict[str, float] = {}
        # Latched once the §1.5 bounded capacity timeout is observed, so the reader
        # threads and the serve loop cannot disagree about whether it fired.
        self._capacity_timeout_latched_at: Optional[float] = None
        # [S172-BP AMENDMENT F3] The TRIGGERING evidence, captured in the same
        # critical section that sets the latch. A reader can observe the latch,
        # deregister and exit before the serve loop builds the terminal reason, so
        # reading the LIVE registry then can truthfully report "0 connections
        # paused (none)" about a timeout that paused workers caused.
        self._capacity_timeout_snapshot: Optional[Dict[str, Any]] = None
        # [S172-BP §2] The DERIVED deferred bound for the current stage, set by
        # `derive_staging_deferred_bound` at stage setup. None => nothing derived
        # yet (a bare-API/gate call), in which case the accessor derives on demand
        # from live config + registered workers rather than falling back to a
        # constant.
        self._derived_deferred_bound: Optional[int] = None
        self._derived_bound_detail: Dict[str, Any] = {}
        self._fallback_bound_cache: Dict[Tuple[int, int], int] = {}
        # [S172 STAGING-CAPACITY AMENDMENT §1.2] The FILE high-water actually in
        # force, resolved ONCE per trial by `preflight_trial_retention` before the
        # first stripe is dispatched. None => no preflight has run yet, in which
        # case `effective_high_water_files()` falls back to the configured value.
        self._resolved_high_water_files: Optional[int] = None
        self._retention_preflight_detail: Dict[str, Any] = {}
        # [S172 STAGING-CAPACITY R2 §4] THE FROZEN ASSIGNABLE COHORT, per run:
        #   run_id -> {(family_name, phase) -> {worker_id: capability_signature}}
        #
        # Set ONCE, at a SUCCESSFUL retention preflight, from the very stage sets
        # the ceiling was derived over. It exists to hold the invariant the whole
        # preflight is for:
        #
        #   actual worker used by trial ⊆ population used to derive the ceiling
        #
        # A worker that registers after the freeze is a legitimate daemon and may
        # serve a LATER trial; it simply cannot alter the execution geometry of a
        # trial whose safety bound is already certified and persisted. Beta
        # rejected both alternatives — re-preflighting mid-trial, and padding the
        # bound for hypothetical fleet members.
        self._frozen_cohorts: Dict[str, Dict[Tuple[str, int], Dict[str, str]]] = {}
        # The run whose cohort the retry path should consult. `serve_trial` serves
        # ONE run at a time, so this is unambiguous; it exists because
        # `_pick_other_worker` cannot be given a run_id without editing the
        # AST-frozen matrix plumbing (see that method).
        self._active_cohort_run_id: Optional[str] = None
        # [S172-BP AMENDMENT F5] which of the three bounds a `_defer_locked`
        # refusal tripped: derived count / operator-override count / retained-bytes
        # high-water. The §1.6 invariant reason must name it — the three are
        # different defects with different owners.
        self._last_defer_refusal: Optional[str] = None
        # [S172-BP §4] Structured, grep-stable metrics. Every emission carries the
        # `[S172-BP]` prefix so gate_s172_prod_shape.py and operators can extract
        # the series from a raw run log.
        self._bp_lock = threading.Lock()
        self._bp: Dict[str, Any] = {
            "inbound_qsize_high_water": 0,
            "deferred_high_water": 0,
            "paused_now": 0,
            "paused_high_water": 0,
            "pause_events": 0,
            "pause_seconds_total": 0.0,
            "pause_seconds_max": 0.0,
            "staging_jobs_completed": 0,
            "capacity_timeout_terminations": 0,
            "capacity_invariant_terminations": 0,
            "trial_started_at": None,
            # [ATTEMPT-6 Q-4 / §8.2.3 / §8.6] Additive series, same `[S172-BP]`
            # idiom and the same grep-stable line. Saturation is measured
            # READER-SIDE — where it is felt — rather than sampled once per
            # iteration where it is not.
            "inbound_saturation_seconds_total": 0.0,
            "inbound_saturation_events": 0,
            "emergency_events_total": 0,
            "emergency_events_acted_on": 0,
            "admission_queue_high_water": 0,
            "admission_dispositions_total": 0,
            "admission_dispositions_max_per_iteration": 0,
            # [R-1 DRAIN REMEDY] THE FALSIFIER FOR R-1'S COMPLEXITY GUARANTEE.
            # The claim is that the pump's lock-held ledger cost is driven by
            # LIVE DISTINCT ATTEMPTS (+ admitted-attempt frames + dead entries
            # examined) rather than by the deferred population, which grows with
            # the backlog. It is NOT "bounded by distinct attempts <= 25" —
            # R2-2; see `_pump_deferred`'s docstring for the truthful bound.
            # `deferred_high_water` reports the POPULATION and cannot test the
            # claim at all. Without these two the acceptance run could show
            # every timing field improving and still not say whether the
            # guarantee held or the workload simply never stressed it.
            #
            #   deferred_distinct_attempts_high_water — the K in the bound
            #   pump_liveness_probes_high_water       — the fresh
            #       `_attempt_live_locked` calls one pass made, i.e. LITERALLY
            #       half the liveness ledger reads (each call is get_stripe +
            #       get_trial). The pre-patch pump probed once per ENTRY; R-1
            #       probes once per distinct LIVE key plus once per dead entry.
            #
            # Both are HIGH-WATERS OVER PUMP PASSES and are therefore LOWER
            # BOUNDS on the true resident maxima: `enqueue_staging` can add
            # entries between passes, and nothing observes the population at
            # that instant. A lower bound REFUTES the guarantee outright if it
            # exceeds the cohort; it corroborates rather than proves when small.
            # Stated here so the acceptance report cannot over-read a low value.
            #
            # [FIELD-6 OBSERVABILITY REPAIR — Beta constraint 3] THE SENTINEL IS
            # `None`, NOT `0`. `None` means NO PUMP PASS HAS REACHED THE
            # INSTRUMENT — pinned UNOBSERVED — and it is emitted on the
            # `[S172-BP] summary` line as the literal `UNOBSERVED`. A `0`
            # default conflates "never measured" with "measured a maximum of
            # zero", and Gate-12 attempt 9 proved that ambiguity matters: the
            # fields were never persisted, so a reader could not tell whether
            # the pump had been exercised at all. The dict keeps `None`
            # (JSON-safe null); only the log line substitutes the literal.
            # See `_pump_deferred`'s update block for the None-aware max, and
            # `log_staging_backpressure_summary` for the dict<->line mapping.
            "deferred_distinct_attempts_high_water": None,
            "pump_liveness_probes_high_water": None,
        }
        # ----- [H1/H2 §§C-E] per-stripe receive accounting --------------------
        # Its OWN lock, deliberately not `_bp_lock`: this map is written from the
        # serve loop (dispatch, scheduling) AND from staging-completion callbacks
        # off the dispatch thread, and folding it into the back-pressure lock
        # would put an instrument in the path of a certified concurrency
        # property for no reason.
        self._stripe_rx_lock = threading.Lock()
        self._stripe_rx: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._deferred_since: Dict[Tuple[str, str, int, int], float] = {}
        self._active_acct_last: Optional[float] = None
        # §7 D's suggested period. One record per tick, not one per stripe.
        self.active_stripe_report_interval_s = ACTIVE_STRIPE_REPORT_INTERVAL_S
        # ----- [MP-1 DRAIN ATTRIBUTION] ---------------------------------------
        # (a) THE THREAD-KEYED PHASE STACK. Its own lock for the same reason
        #     `_stripe_rx_lock` has one: the accumulator is written from the
        #     serve loop AND from the staging executor's completion callback,
        #     and folding an instrument into `_bp_lock` would put it inside a
        #     certified concurrency property for no reason. The STACK itself is
        #     thread-local and needs no lock at all — only the shared totals do.
        self._phase_lock = threading.Lock()
        self._phase_local = threading.local()
        self._phase_totals: Dict[Tuple[int, str], Dict[str, Any]] = {}
        # (b) THE PER-CONNECTION DRAIN SERVICE REGISTRY. Written ONLY by the
        #     serve thread inside the drain (single writer by construction), but
        #     locked anyway so `drain_service_census` can hand out a DETACHED
        #     snapshot under the R3-1 rule rather than serializing live rows.
        self._drain_conn_lock = threading.Lock()
        self._drain_conn: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._drain_pass_seq = 0
        # (c) THE DRAIN'S MESSAGE-CLASS CENSUS — under the SAME lock and the
        #     same single-writer discipline, because it is the same event.
        #     It exists to close the ONE question Beta left explicitly open on
        #     the attempt-7 forensic: `heartbeats_accepted = 0` run-wide.
        self._drain_class_total: Dict[str, int] = {}
        self._drain_class_window: Dict[str, int] = {}
        self._serve_window_last: Optional[float] = None
        self.serve_loop_window_interval_s = SERVE_LOOP_WINDOW_INTERVAL_S
        # The staging-job counter as of the previous window, so the window can
        # report a DELTA. `None` = no window has been taken yet, which is not
        # the same fact as "zero jobs completed since the last one".
        self._serve_window_staging_jobs: Optional[int] = None
        # [ATTEMPT-6 binding detail 1] RUN-SCOPED CONNECTION CORRELATION TOKEN.
        # A monotonically increasing counter, never a file descriptor and never
        # `id(sock)`: both are reused during a long process, and a reused identity
        # silently destroys the correlation the three-record evidence model is
        # made of.
        self._conn_seq_lock = threading.Lock()
        self._conn_seq = 0
        # [§8.6.3] the REGISTER disposition fence's token registry. Bounded by the
        # connections accepted during one trial and cleared at trial teardown;
        # a waiter removes its own token when it observes the disposition.
        self._admission_token_seq = 0
        self._admission_disp_lock = threading.Lock()
        self._admission_disposed: set = set()
        # `S`, resolved and fail-closed validated ONCE at entry to `serve_trial`.
        # None here means "no serve_trial has run yet", in which case the accessor
        # returns the derived default rather than a fabricated zero.
        self._inbound_saturation_budget_s: Optional[float] = None
        # Defect 4 (C4): tracked registry of timed-out ('abandoned') fetch daemon
        # threads whose TransferAdapter did not honor cancellation, so permanent
        # network hangs cannot accumulate untracked threads across a 50-trial soak.
        self._orphan_lock = threading.Lock()
        self._orphan_fetch_threads: List[Tuple[str, threading.Thread]] = []

    def _staging_exec(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._staging_executor is None:
            workers = max(2, int(getattr(self.config, "staging_workers", 4)))
            self._staging_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="miner-staging")
        return self._staging_executor

    def _staging_slots(self) -> threading.BoundedSemaphore:
        if self._staging_sem is None:
            workers = max(2, int(getattr(self.config, "staging_workers", 4)))
            depth = max(0, int(getattr(self.config, "staging_queue_depth", 2)))
            self._staging_sem = threading.BoundedSemaphore(workers + depth)
        return self._staging_sem

    # ----- registration + identity (Decision A, Blocker 7, L4) --------------
    def _central_caps(self) -> Dict[str, int]:
        """The centrally-resolved cap config (§7 WATCHER manifest / §6 6-level
        precedence, resolved into CoordinatorConfig) that advertised caps are
        validated against — never a value silently picked from the worker."""
        return {
            "amd": self.config.seed_cap_amd,
            "nvidia": self.config.seed_cap_nvidia,
            "amd_hybrid": self.config.seed_cap_amd_hybrid,
            "nvidia_hybrid": self.config.seed_cap_nvidia_hybrid,
        }

    def _validate_caps(self, seed_caps: Dict[str, Any]) -> Optional[str]:
        """Validate ALL FOUR advertised caps against central config. Missing key,
        non-positive value, or mismatch -> a quarantine reason string; None = OK."""
        if not isinstance(seed_caps, dict):
            return "capabilities.seed_caps missing or not a dict"
        for key, expected in self._central_caps().items():
            if key not in seed_caps:
                return f"missing seed_cap '{key}'"
            val = seed_caps[key]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                return f"non-positive/invalid seed_cap '{key}': {val!r}"
            if val != expected:
                return f"seed_cap '{key}'={val} != central config {expected}"
        return None

    def register_worker(
        self,
        *,
        worker_id: str,
        hostname: str,
        backend: str,
        capabilities: Optional[Dict[str, Any]],
        node_config: NodeConfig,
        now: Optional[float] = None,
        admission_reason: Optional[str] = None,
    ) -> WorkerConnection:
        """Bind a worker's connection and validate its advertised capabilities.
        A cap inconsistency quarantines the worker (registered-but-ineligible,
        durably visible in the workers table) rather than dropping it or picking
        a value. Returns the bound (possibly quarantined) connection.

        [RESOLVED EXECUTION SET — G-NO-INFERENCE] `admission_reason`, when the
        caller supplies one, is a refusal decided BEFORE this worker said
        anything about itself: it is not in the run's frozen execution set.
        Beta: *unknown miner workers must not become eligible merely because they
        connected.* It is deliberately expressed as a QUARANTINE and not as a
        dropped connection, because quarantine is the mechanism this coordinator
        already has for registered-but-ineligible, and it leaves a durable row
        naming the refusal instead of an unexplained disconnect. It composes with
        the capability check rather than replacing it — a worker can be both
        unlisted and misconfigured, and the record should say so."""
        capabilities = capabilities or {}
        seed_caps = capabilities.get("seed_caps") or {}
        variants = capabilities.get("supported_variants") or []
        cap_reason = self._validate_caps(seed_caps)
        if admission_reason and cap_reason:
            reason = f"{admission_reason} ALSO: {cap_reason}"
        else:
            reason = admission_reason or cap_reason
        status = "quarantined" if reason else "eligible"
        self.ledger.upsert_worker(
            worker_id, hostname, backend, seed_caps, variants, node_config,
            status, reason, now,
        )
        conn = WorkerConnection(
            worker_id=worker_id,
            hostname=hostname,
            backend=backend,
            seed_caps=dict(seed_caps),
            supported_variants=frozenset(variants),
            node_config=node_config,
            quarantined=bool(reason),
            quarantine_reason=reason,
        )
        self.connections[worker_id] = conn
        return conn

    def can_assign_variant(self, worker: Any, family_name: str) -> bool:
        """A stripe of `family_name` may be assigned only to an eligible worker
        that advertises that EXACT concrete variant (Blocker 7). WorkerRecord
        (Stage-1 direct use) carries no advertisement and is treated as eligible."""
        if getattr(worker, "quarantined", False):
            return False
        variants = getattr(worker, "supported_variants", None)
        if variants is None:
            return True
        return family_name in variants

    # ----- message-acceptance gate (Decision A + L1 stale-attempt fencing) --
    def accept_stripe_message(
        self,
        conn: WorkerConnection,
        run_id: str,
        stripe_id: str,
        msg_worker_id: str,
        permitted_states,
    ) -> Tuple[bool, Optional[str]]:
        """Accept a stripe-flow message ONLY when ALL hold (L1):
          connection.worker_id == message.worker_id       (Decision A)
          ledger.claimed_by     == message.worker_id
          ledger.current_attempt == the connection's recorded assignment attempt
          the stripe state permits that message type
        A reject touches NO ledger state — the caller logs and drops it."""
        if conn.worker_id != msg_worker_id:
            return (False, f"worker_id {msg_worker_id!r} != bound connection "
                           f"{conn.worker_id!r}")
        if conn.quarantined:
            return (False, f"worker {conn.worker_id} is quarantined: "
                           f"{conn.quarantine_reason}")
        stripe = self.ledger.get_stripe(run_id, stripe_id)
        if stripe is None:
            return (False, f"unknown stripe {run_id}/{stripe_id}")
        if stripe["claimed_by"] != msg_worker_id:
            return (False, f"stale: stripe claimed_by {stripe['claimed_by']!r} "
                           f"!= {msg_worker_id!r}")
        recorded = conn.assignment_attempts.get(stripe_id)
        if recorded is None or stripe["current_attempt"] != recorded:
            return (False, f"stale: ledger attempt {stripe['current_attempt']} "
                           f"!= connection attempt {recorded}")
        if stripe["state"] not in permitted_states:
            return (False, f"state {stripe['state']!r} does not permit this message")
        return (True, None)

    def validate_spool_path(self, conn: WorkerConnection, spool_path: str) -> bool:
        """Gate 17: a remote spool path must live under the worker's configured
        spool root (path-normalized, `..`-guarded)."""
        return spool_path_within_root(conn.node_config.spool_root, spool_path)

    # ----- assignment (Blocker 7) ------------------------------------------
    def assign_stripes(
        self,
        run_id: str,
        family_name: str,
        phase: int,
        total_seeds: int,
        workers: List[WorkerRecord],
        base_start: int = 0,
        attempt: int = 0,
        now: Optional[float] = None,
        stripe_prefix: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Partition total_seeds into contiguous macro-stripes and claim each to
        a worker (round-robin). expected_substripes is recorded from the assigned
        worker's ADVERTISED cap for the concrete variant (Blocker 7) — the macro
        size (config.miner_stripe_size) MAY exceed one GPU cap.

        stripe_prefix defaults to run_id; serve_trial passes a per-STAGE prefix
        (`{run_id}__st{n}`) so a multi-family workflow's stages never collide on
        stripe IDs (Defect 6).

        [F1/F2 R1 BLOCKER A] `stripe_prefix` here is a STAGE prefix and nothing
        else. It is used to CONSTRUCT stripe ids (`{prefix}_s{idx}`) and is
        forwarded to the scheduler as `stage_prefix=`, never as an exact stripe
        selector. A complete stripe id is not a legal value."""
        if not workers:
            raise ValueError("assign_stripes requires at least one worker")
        # [F1 LEASE-ORIGIN REPAIR] The caller's `now` is preserved AS GIVEN before
        # it is defaulted, because the two consumers below want different things
        # from it. `now` (defaulted) timestamps the CREATION of the stripe rows,
        # which is what `add_stripe` has always recorded and is unchanged.
        # `injected_now` is the LEASE seam and is forwarded to the scheduler still
        # None when production did not supply one, so the initial handoff stamps
        # each lease from its own claim rather than from this method's entry —
        # which is this method's entry plus however long the whole planned
        # geometry took to insert (all 32 rows at the gate-12 shape). A test that
        # injects a clock still gets that clock on both paths.
        injected_now = now
        now = time.time() if now is None else now
        prefix = stripe_prefix or run_id
        macro = partition_macro_stripes(
            total_seeds, self.config.miner_stripe_size, base_start
        )
        # Defect 2 (C4): FILTER the scheduling pool to workers that advertise the
        # EXACT concrete variant (and are not quarantined) BEFORE round-robin —
        # round-robin only across COMPATIBLE workers, so a java_lcg stripe is never
        # blindly handed to a pcg32-only worker and stranded `pending` forever.
        # [S172 STAGING-CAPACITY R2 §4] Exact-variant support AND membership of the
        # trial's FROZEN COHORT. `cohort_eligible` applies `can_assign_variant`
        # first and can only narrow the pool further, so the Blocker-7 contract is
        # unchanged; what it adds is that a worker which joined after the retention
        # ceiling was certified cannot receive a stripe for THIS trial. Before the
        # freeze exists (no preflight ran) it is the identical predicate.
        compatible = self.cohort_filter(run_id, family_name, phase, workers)
        assignments: List[Dict[str, Any]] = []
        for _i, (idx, seed_start, seed_count) in enumerate(macro):
            stripe_id = f"{prefix}_s{idx}"
            # [F1 §4] CREATE THE WHOLE GOVERNED GEOMETRY. Every planned stripe row
            # exists from stage setup — for gate 12 all 32 — because the retention
            # preflight, the burst bound and the saturation evidence are all
            # whole-stage quantities. What changes is that a row is born
            # `pending / claimed_by NULL / lease_expires_at NULL` and STAYS that
            # way until a worker is actually free to run it.
            self.ledger.add_stripe(
                run_id, stripe_id, seed_start, seed_count, family_name, phase, now
            )
            record: Dict[str, Any] = {
                "stripe_id": stripe_id, "seed_start": seed_start,
                "seed_count": seed_count, "worker_id": None,
                "attempt": attempt, "expected_substripes": None,
                "effective_cap": None, "claimed": False,
            }
            # No compatible worker in the pool -> refuse (pending). serve_trial turns
            # this into an EXPLICIT trial failure (never an indefinite strand).
            if not compatible:
                record["refused_reason"] = (
                    f"no eligible worker (cannot serve variant {family_name!r})")
            assignments.append(record)
        if not compatible:
            return assignments
        # [F1 §5] The initial handoff goes through the SAME scheduler that every
        # later handoff uses. There is deliberately no second claiming path here:
        # one code path stamps compute leases, so "the lease begins at the real
        # handoff to an idle worker" is a property of the program's shape rather
        # than of two call sites agreeing. At W idle workers and N planned stripes
        # this claims min(W, N) and leaves the rest as backlog.
        placed = self.schedule_pending_stripes(
            run_id, family_name, phase, workers,
            stage_prefix=prefix, attempt=attempt, now=injected_now)
        by_id = {p["stripe_id"]: p for p in placed}
        for record in assignments:
            p = by_id.get(record["stripe_id"])
            if p is not None:
                record.update({
                    "worker_id": p["worker_id"],
                    "attempt": p["attempt"],
                    "expected_substripes": p["expected_substripes"],
                    "effective_cap": p["effective_cap"],
                    "claimed": True,
                })
        return assignments

    def schedule_pending_stripes(
        self,
        run_id: str,
        family_name: str,
        phase: int,
        workers: List[Any],
        *,
        stage_prefix: Optional[str] = None,
        exact_stripe_id: Optional[str] = None,
        attempt: int = 0,
        now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """[F1 §5 — THE ACTIVE-LEASE SCHEDULER] Hand pending stripes to workers
        that are eligible, in the frozen cohort, and CURRENTLY COMPUTE-IDLE.

        [F1/F2 R1 BLOCKER A] THE SELECTOR IS EXPLICIT AND KEYWORD-ONLY.
        `stage_prefix` is the LIKE-scoped stage question used by normal stage
        scheduling; `exact_stripe_id` is stripe IDENTITY, used by the hybrid
        immediate-placement path, which means exactly one row and must never be
        able to touch a lexical sibling. Passing both is a `ValueError`; passing
        neither means the whole run's backlog, which is the legacy default.
        Keyword-only on purpose: the two are indistinguishable positionally, and
        it was precisely a positional-shaped confusion between them (a complete
        stripe id handed to a prefix parameter) that let `run__st0_s1`'s retry
        claim `run__st0_s10` and report it as a reassignment of `s1`.

        This is the ONLY place in the coordinator that creates a compute lease,
        and that is the whole point of the amendment. Because a lease is stamped
        `claim_now + compute_lease_timeout` at the instant the stripe is handed to
        an idle worker, the lease measures the worker's service of THAT stripe —
        not how long the stripe waited in a queue the worker could not yet reach.

        [F1 LEASE-ORIGIN REPAIR, Beta ruling 2026-08-11] `claim_now` IS READ
        IMMEDIATELY BEFORE EACH `claim_stripe`, not once at entry to this method.
        The pre-repair body resolved `now` once here and stamped every lease of
        the pass from that one value, and the production maintenance caller handed
        it the enclosing serve-loop iteration's timestamp — captured once per
        iteration and never refreshed. In gate-12 attempt 4 that iteration's clock
        was 272.3 s old by the time the scheduler ran, so `st1_s30`/`st1_s31` were
        claimed at ~19:21:46 carrying `lease_expires_at = 19:22:13.373838`
        (= 19:17:13.373838 + 300.0): **~26 s of a nominal 300 s lease, ~91% of the
        budget consumed at birth.** Both produced zero shards and the constant-mode
        matrix correctly failed the trial — on a lease that had never actually been
        granted.

        The governing property is therefore enforced at the only place that can
        enforce it literally: *a newly claimed compute stripe receives its full
        configured compute lease measured from the actual claim operation,
        regardless of how old the enclosing serve-loop iteration is* — and it keeps
        holding even if some future operation inside this scheduler becomes slow,
        because the read is per-claim rather than per-pass. Two late stripes placed
        in the same pass get two different origins, which is exactly what attempt
        4's identical-to-the-microsecond pair of leases proves did not happen.

        `now` REMAINS as the injected-clock seam for tests: passing an explicit
        timestamp still yields deterministic lease arithmetic. PRODUCTION NEVER
        PASSES IT — the maintenance call in `serve_trial` and the initial handoff
        in `assign_stripes` both leave it None so every lease is stamped from its
        own claim. Nothing else about the pass changes: the cohort filter, the
        compute-idle filter, the not-the-prior-claimer rule and the one-active
        invariant are all untouched, and `now` never had any other consumer inside
        this method.

        Three filters, in order, and each is load-bearing:
          * FROZEN COHORT (§9) — `cohort_filter` is the same predicate initial
            assignment used before this amendment, so dynamic one-at-a-time
            handoff does NOT reopen worker eligibility. A worker that registered
            after the retention preflight froze the cohort is skipped here exactly
            as it was skipped there.
          * COMPUTE-IDLE (§3) — a worker already holding a `claimed` stripe is not
            a candidate. `staging` does not disqualify: compute and staging
            genuinely overlap, and Beta's §5 says not to wait for staging.
          * NOT THE PRIOR CLAIMER — a stripe requeued by the hybrid retry path
            retains `claimed_by` as the worker that just failed it, so the
            scheduler cannot hand it straight back. See
            `_handle_stripe_failure_locked` for why the requeue keeps that field.

        Returns one record per stripe actually handed off (possibly empty). The
        caller never needs to know how many: `_dispatch_pending` sends assignments
        for whatever is in `claimed`, so an empty return simply means "no capacity
        freed this pass"."""
        pending = self.ledger.pending_stripes(
            run_id, stage_prefix, exact_stripe_id=exact_stripe_id)
        if not pending:
            return []
        busy = self.ledger.compute_busy_worker_ids(run_id)
        idle = [w for w in self.cohort_filter(run_id, family_name, phase, workers)
                if getattr(w, "worker_id", None) not in busy]
        if not idle:
            return []
        placed: List[Dict[str, Any]] = []
        for row in pending:
            if not idle:
                break
            prior = row["claimed_by"]
            pick = next((w for w in idle
                         if getattr(w, "worker_id", None) != prior), None)
            if pick is None:
                # Every free worker is the one that just failed this stripe. Leave
                # it pending; a different worker freeing up will take it. This is a
                # WAIT, never a failure — the terminal "no alternate eligible
                # worker" decision belongs to the matrix and has already been made
                # by the time a stripe is requeued.
                continue
            idle.remove(pick)
            cap = advertised_effective_cap(
                pick.backend, family_name, pick.seed_caps)
            expected = expected_substripes_for(row["seed_count"], cap)
            # A requeued stripe carries its own advanced attempt; a fresh one uses
            # the caller's. Reading it from the ROW keeps the ledger authoritative
            # rather than trusting a parameter that has travelled further.
            row_attempt = (int(row["current_attempt"])
                           if row["claimed_by"] is not None else int(attempt))
            # [F1 LEASE-ORIGIN REPAIR] THE LEASE ORIGIN IS READ HERE, one line
            # above the claim that consumes it, and nowhere else. Deliberately
            # inside the loop: the invariant is per-lease, so it must survive a
            # slow pass as well as a stale caller. `now is None` is the production
            # shape; an explicit `now` is the test seam and is honoured verbatim.
            claim_now = time.time() if now is None else now
            claimed = self.ledger.claim_stripe(
                run_id, row["stripe_id"], pick.worker_id, row_attempt, expected,
                claim_now + self.config.compute_lease_timeout,
            )
            if not claimed:
                # The only ways this returns False are a concurrent state change
                # or a terminal trial (the §10 guard). Neither is this scheduler's
                # to resolve: put the worker back and let the next pass re-read
                # authoritative state.
                idle.append(pick)
                continue
            # L1: the connection records the attempt it was handed, paired against
            # the ledger's authoritative current_attempt on every later message.
            if hasattr(pick, "record_assignment"):
                pick.record_assignment(row["stripe_id"], row_attempt)
            placed.append({
                "stripe_id": row["stripe_id"],
                "seed_start": row["seed_start"],
                "seed_count": row["seed_count"],
                "worker_id": pick.worker_id,
                "attempt": row_attempt,
                "expected_substripes": expected,
                "effective_cap": cap,
                "claimed": True,
            })
        return placed

    # ----- completion (Blocker 1 + L8) -------------------------------------
    def evaluate_stripe(self, run_id: str, stripe_id: str) -> CompletionCheck:
        """Run the L8 predicate over the CURRENT attempt's shards."""
        stripe = self.ledger.get_stripe(run_id, stripe_id)
        if stripe is None:
            raise KeyError(f"unknown stripe {run_id}/{stripe_id}")
        shards = self.ledger.get_shards(
            run_id, stripe_id, stripe["current_attempt"]
        )
        return evaluate_stripe_completion(stripe, shards)

    def finalize_stripe(self, run_id: str, stripe_id: str, now: Optional[float] = None,
                        eligible_provider=None) -> CompletionCheck:
        """Transition staging -> done ONLY when the L8 predicate fully holds.
        Blocker 2: publish that attempt's manifests to Phase 5 (provisional trial
        input) as part of completion, BEFORE the done transition — so an
        incomplete/failed attempt publishes nothing.

        Defect 4 (C3): distinguish "incomplete, still waiting" from
        "complete-but-invalid." When StripeComplete has arrived and ALL expected
        shards are present (substripes_match) but the accounting does NOT reconcile
        (seed_count sum, survivor sum, or coverage is structurally wrong), that is a
        DEFINITIVE reconciliation failure — route it through the phase-specific
        matrix EXACTLY ONCE rather than leaving the stripe parked in `staging`
        until the global trial timeout. A stripe that is merely missing shards, or
        whose shards are still being staged/verified (reconciled but not all
        verified), is NOT definitive — it keeps waiting."""
        # Lifecycle-locked (Defect 4/5): a staging-executor thread and the dispatch
        # thread may both reach finalize for the same stripe; serialize so the
        # publish + done transition (or the single matrix routing) happen exactly once.
        with self._lifecycle_lock:
            stripe = self.ledger.get_stripe(run_id, stripe_id)
            if stripe is None:
                raise KeyError(f"unknown stripe {run_id}/{stripe_id}")
            check = self.evaluate_stripe(run_id, stripe_id)
            if stripe["state"] != ST_STAGING:
                return check
            if check.is_complete:
                self.publish_attempt(run_id, stripe_id, stripe["current_attempt"], now)
                self.ledger.set_stripe_state(run_id, stripe_id, ST_DONE)
            elif (eligible_provider is not None
                  and check.substripes_match and not check.reconciled):
                # Definitive structural failure: every expected shard is present but
                # the totals/coverage do not reconcile. Feed the retry matrix once.
                # Routing requires the eligible-worker set, so it fires ONLY when the
                # real lifecycle (serve dispatch / staging-job completion) drives
                # finalize — a bare predicate call (eligible_provider=None) still just
                # evaluates + does the done transition, leaving the stripe in staging.
                self._on_staging_failed(
                    run_id, stripe_id, retryable=True,
                    eligible_provider=eligible_provider,
                    reason="StripeComplete reconciliation failed (structural mismatch): "
                           + "; ".join(check.reasons))
            return check

    def publish_attempt(
        self, run_id: str, stripe_id: str, attempt: int, now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Blocker 2: hand this attempt's verified shard manifests to Phase 5 as
        provisional trial input (committed only by a later TrialCommit; discarded
        by TrialAbort). Called only when the whole attempt reconciles. Marks each
        shard enqueued; the reservation stays HELD until Phase 5 acks + local
        delete (L2)."""
        now = time.time() if now is None else now
        stripe = self.ledger.get_stripe(run_id, stripe_id)
        # D0 (Blocker 1, REV3): reconstruct the immutable trial_metadata projection
        # DURABLY from the ledger — the trial-global `trial_context` row (persisted
        # once per run_id, before any stripe work) + this stripe's own persisted
        # phase/family_name. It survives a restart and is identical across the run's
        # manifests where trial-global. The durable row MUST exist before any publish:
        # a completely-absent `trial_context` row now FAILS CLOSED here, instead of the
        # old `... if trial_ctx is not None else None` fallback that let _build_manifest
        # emit `trial_metadata: {}` and leak an empty manifest to Phase 5. (The interim
        # `_finalize_stage` manifest keeps its own no-metadata `{}` shape but is NEVER
        # published to Phase 5 — publish_shard is reached only from this method.)
        trial_ctx = self.ledger.get_trial_context(run_id)
        if trial_ctx is None:
            raise MinerMetadataError(
                f"missing durable trial context for run_id={run_id!r}; "
                "refusing Phase 5 publication"
            )
        trial_metadata = derive_trial_metadata(trial_ctx, stripe)
        manifests: List[Dict[str, Any]] = []
        for sh in self.ledger.get_shards(run_id, stripe_id, attempt):
            if sh["staging_status"] != SH_VERIFIED:
                continue
            res = self.ledger.get_reservation_by_event(
                event_id_for(run_id, stripe_id, attempt, sh["sub_index"],
                             stripe["staging_generation"]))
            event_id = res["event_id"] if res else event_id_for(
                run_id, stripe_id, attempt, sh["sub_index"],
                stripe["staging_generation"])
            manifest = self._build_manifest(
                event_id, run_id, stripe, attempt, sh["sub_index"],
                sh["local_staged_path"], sh["size_bytes"], sh["sha256"],
                trial_metadata=trial_metadata)
            if self.phase5_sink is not None:
                self.phase5_sink.publish_shard(manifest)
            self.ledger.mark_shard_enqueued(run_id, stripe_id, attempt, sh["sub_index"], now)
            self.enqueued.append(manifest)
            manifests.append(manifest)
        return manifests

    # ----- staging pipeline (Blocker 4, Decision B, L2, L5, L8) -------------
    def _staged_path(
        self, run_id: str, stripe_id: str, attempt: int, sub_index: int,
        staging_generation: int, sha256: str,
    ) -> str:
        """Defect 1: the staged (and derived temp) path is ATTEMPT/GENERATION-
        PRIVATE. Identity comes from the immutable task key
        (run_id, stripe_id, attempt, sub_index, staging_generation), NOT the sha —
        so a re-dispatched attempt covering the same seed range (same sha) can
        NEVER collide on one file with the superseded attempt. A stale callback can
        therefore only ever remove a path uniquely owned by its own task key."""
        staging_dir = self.config.staging_dir
        if not staging_dir:
            # [Part B §2] NON-RETRYABLE: a missing staging path is a permanent
            # CONFIGURATION defect, not a transient staging condition. Retrying it
            # burned a Q3 retry and surfaced downstream as MinerIngressError naming
            # thresholds — the wrong subsystem entirely.
            #
            # In production this is now unreachable: run_trial_miner resolves and
            # validates staging BEFORE build_coordinator. It remains as a
            # defence-in-depth backstop for callers that construct a coordinator
            # directly (harnesses via build_coordinator), which is exactly the
            # surface every previously-certified miner run used.
            raise StagingConfigurationError(
                "config.staging_dir is not set (coordinator staging is unconfigured; "
                "see Part B §1.1 — staging_dir is canonical and has no implicit "
                "/dev/shm fallback)")
        os.makedirs(staging_dir, exist_ok=True)
        safe_run = re.sub(r"[^A-Za-z0-9._-]", "_", str(run_id))
        name = (f"{safe_run}__{stripe_id}_a{attempt}_s{sub_index}"
                f"_g{staging_generation}_{sha256[:16]}.json")
        return os.path.join(staging_dir, name)

    def _cleanup_file(self, path: Optional[str]) -> None:
        if not path:
            return
        try:
            os.remove(path)
        except OSError:
            pass

    def _attempt_active(
        self, run_id: str, stripe_id: str, attempt: int, staging_generation: int
    ) -> bool:
        """L5 liveness: the attempt is still the current one AND the staging
        generation has not been fenced AND the trial is not aborted/cancelled."""
        st = self.ledger.get_stripe(run_id, stripe_id)
        if st is None or st["state"] == ST_CANCELLED:
            return False
        return (st["current_attempt"] == attempt
                and st["staging_generation"] == staging_generation)

    def reserved_bytes(self) -> int:
        """Bytes currently reserved-or-staged (held reservations, global)."""
        return self.ledger.held_bytes()

    def reserved_files(self) -> int:
        """Files currently reserved-or-staged (held reservations, global)."""
        return self.ledger.held_files()

    def reserve_capacity(
        self, run_id: str, stripe_id: str, attempt: int, sub_index: int,
        staging_generation: int, size_bytes: int, now: Optional[float] = None,
    ) -> Optional[int]:
        """Public reserve wrapper: returns a reservation_id or None (back-pressure)."""
        return self.ledger.reserve(
            run_id, stripe_id, attempt, sub_index, staging_generation, size_bytes,
            self.config.staging_high_water_bytes,
            self.effective_high_water_files(), now,
        )

    def _fail_and_release(
        self, reservation_id: int, path_to_remove: Optional[str],
        now: Optional[float] = None,
    ) -> None:
        """L8 order: remove the temp/staged file FIRST, THEN release capacity, so
        the byte/file mark can never account a file that no longer exists and no
        reservation leaks. Idempotent (release only touches a still-held row)."""
        self._cleanup_file(path_to_remove)
        self.ledger.release_reservation(reservation_id, now)

    def _write_bytes_atomic(self, temp_path: str, staged_path: str, payload_bytes: bytes) -> None:
        """Mirror spool_payload_atomic: temp in the SAME dir -> fsync -> replace,
        via the injectable rename primitive (gate 36 atomic-write-failure)."""
        with open(temp_path, "wb") as f:
            f.write(payload_bytes)
            f.flush()
            os.fsync(f.fileno())
        self._atomic_replace(temp_path, staged_path)

    def _build_manifest(
        self, event_id: str, run_id: str, stripe: Dict[str, Any], attempt: int,
        sub_index: int, staged_path: str, size: int, sha256: str,
        trial_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """The ONE uniform ShardReadyManifest shape (Blocker 4 / L6) for inline AND
        remote shards. event_id is the immutable L6 ack key.

        D0: when `trial_metadata` is supplied (the publish path, once a trial_context
        row exists), it is a COMPLETE immutable projection — it is validated
        fail-closed (a missing/empty mandatory field raises MinerMetadataError, never
        a `{}` leak), and its provenance shas are also lifted to top-level manifest
        fields. The interim `_finalize_stage` manifest (not published to Phase 5)
        still calls with no metadata and keeps the legacy `{}` shape."""
        manifest = {
            "event_id": event_id,
            "run_id": run_id,
            "stripe_id": stripe["stripe_id"],
            "workflow_phase": stripe["phase"],
            "attempt": attempt,
            "sub_index": sub_index,
            "local_spool_path": staged_path,
            "expected_size": size,
            "expected_sha256": sha256,
            "trial_metadata": trial_metadata if trial_metadata is not None else {},
        }
        if trial_metadata is not None:
            validate_trial_metadata(trial_metadata)
            # Provenance (non-NPZ) retained as top-level manifest fields too.
            manifest["dataset_sha256"] = trial_metadata["dataset_sha256"]
            manifest["residue_sha256"] = trial_metadata["residue_sha256"]
        return manifest

    def _finalize_stage(
        self, task: StagingTask, actual_bytes: bytes, now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Shared verify → (fence) → atomic rename → publish core for inline and
        remote shards. Returns {"status": "verified"|"stale", ...}."""
        now = time.time() if now is None else now
        size = len(actual_bytes)
        sha = _sha256_bytes(actual_bytes)

        # Verify size + sha256 over the ACTUAL bytes (§15). Mismatch: remove temp
        # FIRST, release capacity; delete_remote is NEVER invoked (gate 15).
        if size != task.expected_size or sha != task.expected_sha256:
            self._fail_and_release(task.reservation_id, task.temp_path, now)
            self.ledger.set_shard_staging_status(
                task.run_id, task.stripe_id, task.attempt, task.sub_index, SH_FAILED)
            raise StagingHashMismatch(
                f"{task.stripe_id}/sub{task.sub_index}: bytes size={size} sha={sha} "
                f"!= advertised size={task.expected_size} sha={task.expected_sha256}")

        # Materialize the staged file atomically (temp -> fsync -> replace).
        try:
            if task.kind == "inline":
                self._write_bytes_atomic(task.temp_path, task.staged_path, actual_bytes)
            else:
                self._atomic_replace(task.temp_path, task.staged_path)
        except Exception:
            self._fail_and_release(task.reservation_id, task.temp_path, now)
            self.ledger.set_shard_staging_status(
                task.run_id, task.stripe_id, task.attempt, task.sub_index, SH_FAILED)
            raise

        # L5 fence: BEFORE any ledger update / enqueue / delete_remote, re-check
        # the attempt is still active. A stale completion deletes its OWN staged
        # file, releases ONLY its own reservation, and publishes nothing.
        # Defect 1 invariant: task.staged_path is attempt/generation-PRIVATE (see
        # _staged_path), so the rename above wrote onto THIS task's own file and
        # this delete removes ONLY that file — it can never clobber or delete a
        # live sibling attempt's staged file (Beta's `attempt1_file_after_stale_finish`).
        if not self._attempt_active(
            task.run_id, task.stripe_id, task.attempt, task.staging_generation
        ):
            self._fail_and_release(task.reservation_id, task.staged_path, now)
            return {"status": "stale", "reservation_id": task.reservation_id}

        # Verified + HELD in the bounded queue. The shard is NOT yet published to
        # Phase 5 — Blocker 2 publishes an attempt's manifests only when the whole
        # attempt is verified + StripeComplete + L8-reconciled (see publish_attempt),
        # so a later same-attempt failure leaves nothing published (gate 7). The
        # remote spool IS released now (Decision B: only after local verify).
        self.ledger.set_reservation_paths(task.reservation_id, staged_path=task.staged_path)
        self.ledger.mark_shard_verified(
            task.run_id, task.stripe_id, task.attempt, task.sub_index,
            local_staged_path=task.staged_path, size_bytes=size, sha256=sha, now=now)
        stripe = self.ledger.get_stripe(task.run_id, task.stripe_id)
        event_id = event_id_for(
            task.run_id, task.stripe_id, task.attempt, task.sub_index,
            task.staging_generation)
        manifest = self._build_manifest(
            event_id, task.run_id, stripe, task.attempt, task.sub_index,
            task.staged_path, size, sha)
        if task.kind == "remote":
            self._delete_remote(task, now)
        return {
            "status": "verified",
            "reservation_id": task.reservation_id,
            "event_id": event_id,
            "staged_path": task.staged_path,
            "manifest": manifest,
            "size": size,
            "sha256": sha,
        }

    def stage_inline_shard(
        self, run_id: str, stripe_id: str, attempt: int, sub_index: int,
        seed_start: int, seed_count: int, survivors: list,
        expected_size: int, expected_sha256: str, now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Blocker 4: normalize an inline result to the SAME canonical
        s172_substripe_v1 bytes the worker would spool, verify, atomically write
        Zeus-local, enqueue the SAME path-manifest as a remote spool."""
        now = time.time() if now is None else now
        stripe = self.ledger.get_stripe(run_id, stripe_id)
        if stripe is None:
            raise StagingError(f"unknown stripe {run_id}/{stripe_id}")
        gen = stripe["staging_generation"]
        _, payload_bytes = build_substripe_payload_bytes(
            stripe_id, sub_index, seed_start, seed_count, survivors)
        size = len(payload_bytes)
        sha = _sha256_bytes(payload_bytes)
        # advertised inline metadata must agree with the canonical bytes
        if size != expected_size or sha != expected_sha256:
            self.ledger.set_shard_staging_status(run_id, stripe_id, attempt, sub_index, SH_FAILED)
            raise StagingHashMismatch(
                f"inline {stripe_id}/sub{sub_index}: canonical size={size} sha={sha} "
                f"!= advertised size={expected_size} sha={expected_sha256}")
        rid = self.reserve_capacity(run_id, stripe_id, attempt, sub_index, gen, size, now)
        if rid is None:
            raise StagingBackPressure(f"cannot reserve {size} bytes for inline shard")
        staged = self._staged_path(run_id, stripe_id, attempt, sub_index, gen, sha)
        temp = f"{staged}.tmp.{os.getpid()}"
        self.ledger.set_reservation_paths(rid, temp_path=temp)
        task = StagingTask(
            reservation_id=rid, run_id=run_id, stripe_id=stripe_id, attempt=attempt,
            sub_index=sub_index, staging_generation=gen, kind="inline",
            temp_path=temp, staged_path=staged, expected_size=size,
            expected_sha256=sha, payload_bytes=payload_bytes)
        return self._finalize_stage(task, payload_bytes, now)

    def _adapter_supports_timeout(self) -> bool:
        """True iff the TransferAdapter's fetch_remote accepts a `timeout` — i.e. the
        transfer can cancel itself natively (ssh ConnectTimeout etc.) so no orphan
        thread is ever left behind."""
        try:
            return "timeout" in inspect.signature(self.transfer.fetch_remote).parameters
        except (TypeError, ValueError):
            return False

    def _call_fetch(self, node_config, remote_path, temp_path, timeout) -> None:
        """Defect 4 (C4): PREFER native TransferAdapter cancellation — pass `timeout`
        when the adapter accepts it so the transfer itself aborts and its thread
        returns. Adapters that don't accept a timeout fall back to the reserve-before-
        launch orphan registry (Defect 2 C5)."""
        if self._adapter_supports_timeout():
            self.transfer.fetch_remote(node_config, remote_path, temp_path, timeout=timeout)
        else:
            self.transfer.fetch_remote(node_config, remote_path, temp_path)

    def _reserve_orphan_slot(self, key: str, th: threading.Thread) -> bool:
        """Defect 2 (C5): RESERVE an orphan-thread slot BEFORE a non-cancellable
        fetch thread is started. Prunes finished threads, then admits only if the
        LIVE count is below cap. Returns False if the budget is exhausted — the
        caller must then NOT start the thread and fail the job with a capacity error,
        so a hung transport never spawns yet another zombie thread. (Old C4 bug: the
        thread was started BEFORE the cap check, so refused fetches still leaked live
        threads.)"""
        cap = max(1, int(getattr(self.config, "staging_orphan_fetch_max", 8)))
        with self._orphan_lock:
            self._orphan_fetch_threads = [
                (k, t) for (k, t) in self._orphan_fetch_threads if t.is_alive()]
            if len(self._orphan_fetch_threads) >= cap:
                return False
            self._orphan_fetch_threads.append((key, th))
            return True

    def _release_orphan_slot(self, th: threading.Thread) -> None:
        """Release a reserved slot for a fetch thread that COMPLETED in time (not an
        orphan); also drop any finished threads."""
        with self._orphan_lock:
            self._orphan_fetch_threads = [
                (k, t) for (k, t) in self._orphan_fetch_threads
                if t is not th and t.is_alive()]

    def account_orphan_fetches(self, join_timeout: float = 0.0) -> int:
        """Defect 4 (C4): shutdown accounting for tracked orphan fetch threads —
        prune finished ones, briefly join, and return the residual live count. Called
        from serve_trial's finally; safe to call directly from a harness."""
        with self._orphan_lock:
            threads = list(self._orphan_fetch_threads)
        for _k, t in threads:
            if t.is_alive() and join_timeout > 0:
                t.join(join_timeout)
        with self._orphan_lock:
            self._orphan_fetch_threads = [
                (k, t) for (k, t) in self._orphan_fetch_threads if t.is_alive()]
            live = len(self._orphan_fetch_threads)
        return live

    def _fetch_with_timeout(self, node_config, remote_path, temp_path, timeout):
        """Bound a (possibly blocking) fetch_remote by staging_timeout, with TRACKED
        cleanup of a late/abandoned write (Defect 1 C3) AND a TRACKED registry of
        never-returning fetch threads (Defect 4 C4).

        The fetch runs on a daemon thread joined with `timeout`. On expiry we mark
        the fetch ABANDONED and raise StagingTimeout — but we do NOT merely rely on
        the daemon disappearing: (1) the fetch thread's own finally removes any temp
        artifact it wrote (temp_path is attempt/generation-PRIVATE, so it can only
        remove THIS task's own file); (2) the abandoned thread is recorded in the
        bounded orphan registry so permanent hangs cannot accumulate threads across a
        soak. A tiny lock serializes the abandon-vs-complete decision."""
        box: Dict[str, Any] = {}
        lock = threading.Lock()
        # phase: 'running' -> 'done' (fetch finished in time) | 'abandoned' (timed out)
        state = {"phase": "running"}

        def _run():
            try:
                self._call_fetch(node_config, remote_path, temp_path, timeout)
                box["ok"] = True
            except Exception as e:  # noqa: BLE001
                box["err"] = e
            finally:
                with lock:
                    if state["phase"] == "abandoned":
                        # The caller already timed out, cleaned up the reservation
                        # and (a possibly-absent) temp file, and moved on. Any bytes
                        # this late fetch just wrote are an orphan — remove them now.
                        self._cleanup_file(temp_path)
                    else:
                        state["phase"] = "done"

        th = threading.Thread(target=_run, name="miner-fetch", daemon=True)
        # Defect 2 (C5): if the adapter cannot cancel, RESERVE an orphan slot BEFORE
        # starting the thread. If the live orphan budget is exhausted, do NOT start
        # the thread — fail the job with a capacity error so a hung transport
        # surfaces as capacity pressure instead of spawning another zombie thread.
        native = self._adapter_supports_timeout()
        reserved = False
        if not native:
            if not self._reserve_orphan_slot(remote_path, th):
                raise StagingError(
                    "orphan fetch-thread budget exhausted (too many hung transfers) "
                    "— refusing to launch another: transport capacity error "
                    "(staging_orphan_fetch_max)")
            reserved = True
        th.start()
        th.join(timeout)
        with lock:
            timed_out = state["phase"] != "done"
            if timed_out:
                state["phase"] = "abandoned"
        if reserved and not timed_out:
            # completed in time -> NOT an orphan; release its reserved slot.
            self._release_orphan_slot(th)
        if timed_out:
            # The reserved slot is KEPT (this thread is now an orphan, still alive);
            # the reserve-before-launch guard bounds the LIVE thread count at cap.
            raise StagingTimeout(
                f"fetch_remote exceeded staging_timeout={timeout}s for {remote_path}")
        if "err" in box:
            raise box["err"]

    def begin_remote_stage(
        self, conn: WorkerConnection, run_id: str, stripe_id: str, attempt: int,
        sub_index: int, remote_spool_path: str, expected_size: int,
        expected_sha256: str, now: Optional[float] = None,
        fetch_timeout: Optional[float] = None,
    ) -> StagingTask:
        """Reserve capacity BEFORE the transfer, then fetch the remote spool to a
        Zeus-local temp path (Decision B). Returns the StagingTask; the caller
        drives finish_remote_stage() (split so the fence race is exercisable).
        `fetch_timeout` (Defect 4) bounds a blocking fetch → StagingTimeout."""
        now = time.time() if now is None else now
        if self.transfer is None:
            raise StagingError("no transfer adapter configured")
        if not self.validate_spool_path(conn, remote_spool_path):
            raise StagingError(
                f"spool path {remote_spool_path!r} escapes worker spool root")
        stripe = self.ledger.get_stripe(run_id, stripe_id)
        if stripe is None:
            raise StagingError(f"unknown stripe {run_id}/{stripe_id}")
        gen = stripe["staging_generation"]
        rid = self.reserve_capacity(
            run_id, stripe_id, attempt, sub_index, gen, expected_size, now)
        if rid is None:
            raise StagingBackPressure(
                f"cannot reserve {expected_size} bytes for {stripe_id}/sub{sub_index}")
        staged = self._staged_path(
            run_id, stripe_id, attempt, sub_index, gen, expected_sha256)
        temp = f"{staged}.tmp.{os.getpid()}"
        self.ledger.set_reservation_paths(rid, temp_path=temp)
        task = StagingTask(
            reservation_id=rid, run_id=run_id, stripe_id=stripe_id, attempt=attempt,
            sub_index=sub_index, staging_generation=gen, kind="remote",
            temp_path=temp, staged_path=staged, expected_size=expected_size,
            expected_sha256=expected_sha256, remote_spool_path=remote_spool_path,
            node_config=conn.node_config)
        try:
            if fetch_timeout is None:
                self.transfer.fetch_remote(conn.node_config, remote_spool_path, temp)
            else:
                self._fetch_with_timeout(
                    conn.node_config, remote_spool_path, temp, fetch_timeout)
        except Exception:
            # fetch failed / timed out: remove any temp FIRST, release capacity
            # (gate 36 / L8 order), then the caller routes through the matrix.
            self._fail_and_release(rid, temp, now)
            self.ledger.set_shard_staging_status(run_id, stripe_id, attempt, sub_index, SH_FAILED)
            raise
        return task

    def finish_remote_stage(
        self, task: StagingTask, now: Optional[float] = None
    ) -> Dict[str, Any]:
        """Read the fetched temp bytes and run the shared verify/fence/publish
        core. A fence that fired between begin and finish yields status 'stale'."""
        with open(task.temp_path, "rb") as f:
            actual = f.read()
        return self._finalize_stage(task, actual, now)

    def stage_remote_shard(
        self, conn: WorkerConnection, run_id: str, stripe_id: str, attempt: int,
        sub_index: int, remote_spool_path: str, expected_size: int,
        expected_sha256: str, now: Optional[float] = None,
        fetch_timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Convenience: begin + finish with no interleaving (happy path)."""
        task = self.begin_remote_stage(
            conn, run_id, stripe_id, attempt, sub_index, remote_spool_path,
            expected_size, expected_sha256, now, fetch_timeout=fetch_timeout)
        return self.finish_remote_stage(task, now)

    # ----- stripe-level admission (Defect 3 C3) -----------------------------
    def _attempt_live_locked(self, run_id, stripe_id, attempt) -> bool:
        """True iff (run,stripe,attempt) is still the CURRENT, non-terminal attempt
        (so its staging should keep waiting for capacity rather than being routed to
        the matrix or dropped). Read-only; caller may hold _admission_lock."""
        stripe = self.ledger.get_stripe(run_id, stripe_id)
        if stripe is None or stripe["state"] in (ST_DONE, ST_FAILED, ST_CANCELLED):
            return False
        if stripe["current_attempt"] != attempt:
            return False
        trial = self.ledger.get_trial(run_id)
        if trial is not None and trial["state"] in ("committed", "aborted"):
            return False
        return True

    def _prune_admitted_locked(self) -> None:
        """De-commit admission budgets whose attempt is terminal or superseded.
        A DONE attempt is de-committed even though its reservations are still held
        (they are published and WILL be acked → capacity frees), so a newly-admitted
        attempt may proceed and simply wait (nonblocking) for that capacity."""
        dead = []
        for key in self._admitted:
            run_id, stripe_id, attempt = key
            stripe = self.ledger.get_stripe(run_id, stripe_id)
            if (stripe is None
                    or stripe["state"] in (ST_DONE, ST_FAILED, ST_CANCELLED)
                    or stripe["current_attempt"] != attempt):
                dead.append(key)
        for key in dead:
            self._admitted.pop(key, None)

    def _attempt_need_files(self, stripe) -> int:
        """The attempt's FILE footprint: one staging file per expected sub-stripe.
        (Correction 6: there is NO byte estimate here — the BYTE decision is driven
        entirely by ACTUAL advertised sizes, never a static INLINE_BYTE_LIMIT.)"""
        expected = stripe.get("expected_substripes") or 1
        return max(1, int(expected))

    def _attempt_exceeds_highwater(self, stripe) -> Optional[str]:
        """A reason string if the attempt's FILE footprint cannot fit the configured
        file high-water even on an otherwise-empty coordinator — a capacity/config
        error to surface IMMEDIATELY (fail fast). None = it can fit.

        Correction 6: this is a FILES-only sanity guard. The BYTE decision lives
        entirely in enqueue_staging, driven by ACTUAL advertised sizes
        (_attempt_actual_bytes / the per-shard check) — never a static per-file
        estimate, which is simultaneously too large for tiny inline results and too
        small for large remote spools."""
        need_files = self._attempt_need_files(stripe)
        hw_files = self.effective_high_water_files()
        if need_files > hw_files:
            return (f"attempt needs {need_files} staging files but high-water is "
                    f"{hw_files} (staging_high_water_files)")
        return None

    def _attempt_actual_bytes(self, run_id, stripe_id, attempt) -> int:
        """Defect 1 (C5): the SUM of the attempt's shards' ADVERTISED size_bytes so
        far (inline payload size or remote spool size — the real bytes each shard
        will occupy while staged). The whole attempt's shards are held simultaneously
        until the attempt publishes + is acked, so this sum is the attempt's true
        byte footprint against the byte high-water."""
        return sum(int(sh.get("size_bytes") or 0)
                   for sh in self.ledger.get_shards(run_id, stripe_id, attempt))

    def _try_admit_locked(self, run_id, stripe_id, attempt) -> bool:
        """Correction 6 — ONE coherent admission byte-model via SERIALIZED
        attempt-level staging (Beta's recommended approach A).

        Admit an attempt ONLY if it is already admitted, OR no OTHER attempt is
        currently holding partial staging capacity (`self._admitted` empty). At most
        ONE attempt actively stages at a time; a second attempt DEFERS (bounded) and
        resumes when the first completes + publishes and its capacity is released via
        the ack path. Because only one attempt stages at a time, its shards — each
        reserved by its ACTUAL advertised size_bytes (the C5 per-shard guard) — can
        never be starved by another attempt's partial occupancy, so two attempts can
        never circular-wait. `_admitted` is now a PURE SERIALIZATION GATE (a live
        attempt key → True), never a static-byte-estimate budget. The BYTE decision
        (single shard > high-water, or an admitted attempt's ACCUMULATED actual bytes
        > high-water → fail fast) lives entirely in enqueue_staging on real sizes.
        Caller MUST hold _admission_lock."""
        key = (run_id, stripe_id, attempt)
        if key in self._admitted:
            return True
        if self._admitted:
            # a DIFFERENT attempt is actively staging — serialize: defer this one.
            return False
        if self.ledger.get_stripe(run_id, stripe_id) is None:
            return False
        self._admitted[key] = True
        return True

    def _entry_bytes(self, entry) -> int:
        """Retained coordinator RAM for a deferred entry: an inline result holds its
        full payload; a remote result holds only small metadata (the payload stays
        on the remote spool / the wire, not in coordinator RAM)."""
        kind, msg = entry[0], entry[6]
        if kind == "inline":
            return int(getattr(msg, "size_bytes", 0) or 0)
        return 0

    def _deferred_retained_bytes(self) -> int:
        return sum(self._entry_bytes(e) for e in self._deferred)

    # ==================================================================
    # [S172-BP] Coordinator staging back-pressure: derived bound (§2),
    # per-connection pause/resume (§1), bounded capacity timeout (§1.5),
    # metrics (§4).
    #
    # THE CLASSIFICATION LAW (§0, Beta D — binding):
    #   Coordinator staging back-pressure is a WAITING STATE, not a stripe
    #   failure state. No capacity-wait event may enter the phase-specific
    #   worker retry matrix. The ONE permitted trial-terminal path for
    #   capacity is the bounded timeout of §1.5, which calls fail_trial
    #   DIRECTLY — never handle_stripe_failure.
    # ==================================================================

    def _resume_margin(self) -> int:
        """The documented bounded margin covering the transition window and
        ALREADY-DECODED messages (Beta: *"a documented bounded margin for
        transition and already-decoded messages"*).

        DEFAULT = the live connection count, because that is exactly how many
        envelopes can be in flight past the capacity check at once: each reader
        holds at most one decoded envelope (§1.2), so N connections can contribute
        at most N entries between the check and the enqueue. It doubles as the
        HYSTERESIS gap — pause at the bound, resume at `bound - margin` — which is
        what stops pause/resume thrash from a queue hovering at its limit.
        """
        return max(1, len(self.connections))

    def _derive_bound_from_current_state(self) -> int:
        """Best-effort derivation for a caller that never went through stage
        setup (a bare-API or gate call). Still DERIVED from live config and the
        currently-registered workers — never a constant. One slot of the
        configured macro-stripe size, phase 1.

        ⚠ [S172-BP AMENDMENT F5] THIS IS NOT A PRODUCTION FALLBACK. It survives
        ONLY for bare-API / gate contexts where no stage derivation was ever
        attempted. It answers a DIFFERENT question — one macro-stripe, phase 1 —
        and can therefore be MATERIALLY SMALLER than the stage derivation it used
        to catch (multi-stripe stages, hybrid caps), which is precisely how a
        sizing failure silently re-armed the undersized-queue condition. EVERY
        production stage now installs its bound at setup or FAILS CLOSED via
        `fail_trial(coordinator_staging_sizing: ...)` (serve_trial's stage-setup
        block); no production path reaches this method after a failed derivation.

        Memoized on (connection count, macro-stripe size) because a PAUSED reader
        re-reads the bound every 50 ms; the inputs only change when the fleet or
        the geometry does, and both are in the key."""
        key = (len(self.connections), int(self.config.miner_stripe_size))
        cached = self._fallback_bound_cache.get(key)
        if cached is not None:
            return cached
        workers = [w for w in self.connections.values()
                   if not getattr(w, "quarantined", False)] or \
                  list(self.connections.values())
        if not workers:
            # Nothing registered: the tightest CENTRALLY-CONFIGURED cap is still a
            # real derivation of "how many sub-stripes one stripe can produce".
            caps = self._central_caps()
            tightest = min(v for v in caps.values() if v > 0)
            burst = expected_substripes_for(
                int(self.config.miner_stripe_size), int(tightest))
        else:
            burst = staging_burst_bound_conservative(
                [int(self.config.miner_stripe_size)], workers, 1,
                caps=self._central_caps())
        bound = burst + self._resume_margin()
        self._fallback_bound_cache[key] = bound
        return bound

    def derive_staging_deferred_bound(
        self, stripe_spans, eligible_workers, phase: int,
        family_name: Optional[str] = None,
    ) -> int:
        """[§2] Compute and INSTALL the stage's derived deferred bound from the
        RESOLVED execution set, stripe geometry, phase and per-worker caps:

            staging_deferred_bound = burst_bound_conservative + resume_margin

        Called at stage setup (immediately after assign_stripes), so capacity is
        sized against what the stage will actually produce rather than against a
        number somebody typed."""
        margin = self._resume_margin()
        burst = staging_burst_bound_conservative(
            stripe_spans, eligible_workers, phase, caps=self._central_caps(),
            family_name=family_name)
        bound = burst + margin
        self._derived_deferred_bound = bound
        self._derived_bound_detail = {
            "burst_bound_conservative": burst,
            "resume_margin": margin,
            "bound": bound,
            "slots": len(list(stripe_spans)),
            "phase": int(phase),
            "family_name": family_name,
            "eligible_workers": len(list(eligible_workers)),
        }
        logger.info(
            "[S172-BP] derived_bound stage phase=%s family=%s slots=%d "
            "eligible_workers=%d burst_conservative=%d resume_margin=%d bound=%d",
            phase, family_name, self._derived_bound_detail["slots"],
            self._derived_bound_detail["eligible_workers"], burst, margin, bound)
        return bound

    def staging_deferred_bound(self) -> int:
        """The bound in force RIGHT NOW.

        `config.staging_deferred_max` is an OPTIONAL OPERATOR OVERRIDE of the
        derived value (None => derived). An override BELOW the derived bound logs a
        WARNING naming both numbers — it re-arms the very condition the derivation
        removes, so it must never be silent."""
        derived = self._derived_deferred_bound
        if derived is None:
            derived = self._derive_bound_from_current_state()
        override = getattr(self.config, "staging_deferred_max", None)
        if override is None:
            return max(1, int(derived))
        override = max(1, int(override))
        if override < derived:
            logger.warning(
                "[S172-BP] operator override staging_deferred_max=%d is BELOW the "
                "derived bound %d (burst_conservative + resume_margin) — the "
                "deferred queue can now saturate before back-pressure has absorbed "
                "the burst; detail=%s",
                override, derived, self._derived_bound_detail)
        return override

    # ----- §1.2 the derived whole-trial FILE retention bound ----------------
    def resolve_eligible_by_stage(
        self, workflow_stages: Any, candidate_workers: Any,
    ) -> Dict[Tuple[str, int], List[Any]]:
        """[S172 STAGING-CAPACITY R1, Beta §4 BLOCKER B] Resolve the eligible set
        for EVERY planned stage, before the retention preflight.

        Uses `can_assign_variant` — the SAME exact-variant rule `assign_stripes`
        applies when it builds its `compatible` pool (`:2451`) — so the population
        each stage is sized against is the population that stage will actually be
        assigned to. Resolving once and reusing one collection across stages is
        what Beta refused: a worker advertising only `java_lcg_hybrid` belongs to
        the hybrid stages' sets and to no other.
        """
        candidates = list(candidate_workers)
        out: Dict[Tuple[str, int], List[Any]] = {}
        for family_name, phase in workflow_stages:
            out[(str(family_name), int(phase))] = [
                w for w in candidates if self.can_assign_variant(w, family_name)
            ]
        return out

    # ----- [R2 §4] the frozen assignable cohort ----------------------------
    def freeze_trial_cohort(
        self, run_id: str,
        eligible_by_stage: Dict[Tuple[str, int], List[Any]],
    ) -> Dict[Tuple[str, int], Dict[str, str]]:
        """Freeze the per-stage worker identities (and their capability
        signatures) that the retention ceiling was derived over.

        Called ONLY on a successful preflight, from the SAME `eligible_by_stage`
        the derivation consumed — so the frozen cohort cannot describe a different
        population from the one the persisted plan documents."""
        frozen: Dict[Tuple[str, int], Dict[str, str]] = {}
        for (family_name, phase), workers in eligible_by_stage.items():
            frozen[(str(family_name), int(phase))] = {
                str(getattr(w, "worker_id", w)): cohort_capability_signature(w)
                for w in workers
            }
        self._frozen_cohorts[str(run_id)] = frozen
        self._active_cohort_run_id = str(run_id)
        logger.info(
            "[S172-CAP] cohort frozen run=%s stages=%s",
            run_id, {f"{f}/{p}": sorted(ids) for (f, p), ids in frozen.items()})
        return frozen

    def frozen_trial_cohort(
        self, run_id: str,
    ) -> Optional[Dict[Tuple[str, int], Dict[str, str]]]:
        """The frozen cohort for `run_id`, or None if no preflight froze one."""
        return self._frozen_cohorts.get(str(run_id))

    def cohort_eligible(
        self, run_id: str, family_name: str, phase: int, worker: Any,
    ) -> bool:
        """[R2 §4] THE ONE eligibility predicate every per-trial worker selection
        must pass: exact-variant support AND membership of the frozen cohort.

        Ordering matters — `can_assign_variant` first, so the Phase-4 exact-variant
        contract is never weakened by anything here; the freeze can only ever
        REMOVE candidates, never add one.

        Returns True unconditionally when no cohort was frozen for this run. That
        is the bare-API/gate path (no preflight ran), and it keeps this predicate a
        strict refinement of the pre-R2 behaviour rather than a second, divergent
        eligibility rule.
        """
        if not self.can_assign_variant(worker, family_name):
            return False
        frozen = self._frozen_cohorts.get(str(run_id))
        if frozen is None:
            return True
        stage = frozen.get((str(family_name), int(phase)))
        if stage is None:
            # Not a stage this trial planned: nothing was certified for it.
            return False
        wid = str(getattr(worker, "worker_id", worker))
        expected_sig = stage.get(wid)
        if expected_sig is None:
            # A LATE JOINER. It may register and serve a subsequent trial; it may
            # not enter one whose ceiling was derived without it.
            return False
        # A frozen identity that RECONNECTED re-enters only if the advertisements
        # the ceiling depended on are unchanged.
        return expected_sig == cohort_capability_signature(worker)

    def cohort_filter(
        self, run_id: str, family_name: str, phase: int, workers: Any,
    ) -> List[Any]:
        """`workers` intersected with the frozen cohort for this trial/stage."""
        return [w for w in workers
                if self.cohort_eligible(run_id, family_name, phase, w)]

    def trial_retention_requirement(
        self, workflow_stages: Any, total_seeds: int, candidate_workers: Any,
        eligible_by_stage: Optional[Dict[Tuple[str, int], List[Any]]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        """The §1.2 derived file requirement for the WHOLE planned trial, plus the
        detail record that makes it auditable and durably reproducible (§5).

        The stripe spans come from the REAL macro-stripe partition, so the last
        (possibly short) stripe is counted at its true span rather than rounded up
        to `miner_stripe_size`.

        [R1 §4] `candidate_workers` is the connected, non-quarantined pool; the
        per-stage eligible sets are resolved from it unless a caller supplies them
        (gates inject asymmetric sets directly). Every number in the returned
        detail comes from THIS derivation — nothing downstream recomputes it."""
        macro = partition_macro_stripes(
            int(total_seeds), int(self.config.miner_stripe_size), 0)
        spans = [int(count) for (_idx, _start, count) in macro]
        stages = [(str(f), int(p)) for f, p in workflow_stages]
        if eligible_by_stage is None:
            eligible_by_stage = self.resolve_eligible_by_stage(
                stages, candidate_workers)
        required, per_stage = trial_retention_files_required(
            stages, spans, eligible_by_stage, caps=self._central_caps())
        detail = {
            "required_files": required,
            "stages": stages,
            "stage_count": len(stages),
            "per_stage": per_stage,
            "stripe_spans": spans,
            "stripe_count": len(spans),
            "candidate_workers": len(list(candidate_workers)),
            # retained for continuity of the existing metrics/report surface: the
            # stage-0 population size. The BINDING numbers are per_stage.
            "eligible_workers": (per_stage[0]["eligible_worker_count"]
                                 if per_stage else 0),
            "miner_stripe_size": int(self.config.miner_stripe_size),
            "total_seeds": int(total_seeds),
            "caps": dict(self._central_caps()),
        }
        return required, detail

    def effective_high_water_files(self) -> int:
        """The FILE high-water in force right now — never None.

        Resolution order, and the order is the contract:
          1. the value `preflight_trial_retention` resolved for THIS trial;
          2. an explicit operator value from config (legal, and already proven
             >= the derived requirement by the preflight);
          3. neither — the bare-API/gate path, which derives on demand from live
             config and the currently-registered workers.

        ⚠ BRANCH 3 IS NOT A PRODUCTION SOURCE, and that is what keeps it legal
        under §1.3's "no silent fallback may remain the only production source".
        `serve_trial` runs `preflight_trial_retention` ABOVE `assign_stripes`, so
        every production reservation is made against a value resolved in branch 1
        or 2. Branch 3 exists only for callers that never had a trial plan — it
        reuses `_derive_bound_from_current_state`, the SAME on-demand derivation
        the deferred bound already uses, rather than a second invented rule, and
        it is still derived from live geometry and caps, never a constant.

        Branch 3 takes the LARGER of two honest derivations, because each answers a
        question the other cannot:
          * `_derive_bound_from_current_state()` — one macro-stripe against the
            tightest registered cap; the right answer before any stripe exists;
          * `ledger.total_expected_substripes()` — the §1.2 formula applied to the
            stripes actually admitted, using each stripe's own recorded
            `expected_substripes`; the right answer once work is admitted, and the
            one the first form under-answers when several stripes are in flight.
        Taking the max is what stops the fallback from silently under-sizing the
        way the on-demand deferred-bound derivation does (the F5 hazard)."""
        if self._resolved_high_water_files is not None:
            return int(self._resolved_high_water_files)
        configured = getattr(self.config, "staging_high_water_files", None)
        if configured is not None:
            return int(configured)
        return max(1,
                   int(self._derive_bound_from_current_state()),
                   int(self.ledger.total_expected_substripes()))

    def preflight_trial_retention(
        self, run_id: str, workflow_stages: Any, total_seeds: int,
        candidate_workers: Any,
        eligible_by_stage: Optional[Dict[Tuple[str, int], List[Any]]] = None,
    ) -> Dict[str, Any]:
        """[§1.2, binding] Resolve and ENFORCE the file high-water for this trial,
        BEFORE the first stripe is dispatched.

        `staging_high_water_files = None` means DERIVE. An explicit operator value
        stays legal, but one BELOW the derived requirement raises
        `StagingRetentionSizingError` — a warning is explicitly insufficient (Beta
        §3), because within a trial nothing is released until commit, so an
        under-sized ceiling cannot be recovered from once stripes are in flight.
        That is the shape of the 2026-08-07 deadlock: a 16-macro-stripe production
        run whose stages 0 and 1 alone needed 504 + 524 = 1,028 files against a
        512 ceiling, with no route out.

        [R1 §5] The resolved plan is PERSISTED before dispatch, from the very values
        this method consumed — never a second derivation for logging.

        [R2 §4] On success the stage-specific worker identities are FROZEN as this
        trial's assignable cohort.

        [R2 §5] Persistence is NOT optional telemetry. A trial cannot satisfy both
        "the plan must be durably persisted before dispatch" and "if persistence
        fails, dispatch anyway", so a provenance write failure on the ADMIT path is
        terminal (`StagingPreflightProvenanceError`). On the REFUSAL path the sizing
        refusal stays primary and the provenance failure is attached as secondary
        evidence — an audit-write failure may not override a safety refusal, but an
        inability to create the mandatory audit record does prevent a would-be
        admission."""
        stages = [(str(f), int(p)) for f, p in workflow_stages]
        # Resolve ONCE, here, so the derivation, the persisted plan and the frozen
        # cohort all describe the identical population (the anti-drift
        # single-derivation design — unchanged, and now also load-bearing for §4).
        if eligible_by_stage is None:
            eligible_by_stage = self.resolve_eligible_by_stage(
                stages, candidate_workers)
        required, detail = self.trial_retention_requirement(
            stages, total_seeds, candidate_workers,
            eligible_by_stage=eligible_by_stage)
        configured = getattr(self.config, "staging_high_water_files", None)
        if configured is None:
            resolved, mode = required, "derived"
        else:
            resolved, mode = int(configured), "operator"
            if resolved < required:
                detail.update({"configured_files": resolved, "mode": mode,
                               "resolved_files": None, "admitted": False})
                self._retention_preflight_detail = detail
                # Persist the REFUSAL too: a trial that never started is exactly
                # the case a post-mortem cannot reconstruct from stripe rows,
                # because there are none.
                #
                # [R2 §5-B] THE SIZING REFUSAL IS PRIMARY. If this write fails the
                # trial is still refused for sizing, with the same terminal
                # classification; the provenance failure rides along as secondary
                # evidence and NEVER becomes the reason. No cohort is frozen — a
                # refused trial has no assignable population.
                _prov_error = self._persist_preflight_plan(
                    run_id, detail, fail_closed=False)
                _secondary = ("" if _prov_error is None else
                              f" [secondary: the refusal record could not be "
                              f"persisted — {_prov_error}]")
                raise StagingRetentionSizingError(
                    f"staging_high_water_files={resolved} cannot retain the whole "
                    f"planned trial, which requires {required} file(s): "
                    f"{detail['stage_count']} planned stage(s) x "
                    f"{detail['stripe_count']} planned stripe(s), sized per stage "
                    f"by the tightest cap among that stage's eligible workers "
                    f"({', '.join(str(s['files']) for s in detail['per_stage'])} "
                    f"files per stage). Within a trial NOTHING is released before a "
                    f"successful commit, so this trial would deadlock rather than "
                    f"slow down. Raise staging_high_water_files to >= {required}, "
                    f"or leave it unset to derive it.{_secondary}")
        detail.update({"configured_files": configured, "mode": mode,
                       "resolved_files": resolved, "admitted": True})
        # [R2 §5-A] PERSIST BEFORE ANYTHING BECOMES EFFECTIVE. The ceiling is not
        # installed and no cohort is frozen until the mandatory audit record is
        # durable, so a failure here leaves the coordinator in exactly the state it
        # was in before the preflight ran — nothing to unwind.
        self._persist_preflight_plan(run_id, detail, fail_closed=True)
        self._resolved_high_water_files = resolved
        self._retention_preflight_detail = detail
        # [R2 §4] Freeze the cohort from the SAME stage sets the ceiling was derived
        # over. Everything after this point intersects against it.
        self.freeze_trial_cohort(run_id, eligible_by_stage)
        logger.info(
            "[S172-CAP] retention preflight run=%s mode=%s required=%d resolved=%d "
            "stages=%d stripes=%d per_stage=%s",
            run_id, mode, required, resolved, detail["stage_count"],
            detail["stripe_count"],
            [(s["family_name"], s["phase"], s["eligible_worker_count"], s["files"])
             for s in detail["per_stage"]])
        return detail

    def _persist_preflight_plan(
        self, run_id: str, detail: Dict[str, Any], fail_closed: bool,
    ) -> Optional[str]:
        """[S172 STAGING-CAPACITY R1, Beta §5 — REQUIRED] Durably record the
        planned geometry the retention decision was made from.

        Beta ruled this mandatory, citing the 816/1,028 confusion as its own
        evidence: a derived safety decision that determines admissibility needs
        durable provenance, and a post-mortem must not have to reconstruct what the
        coordinator believed from surviving stripe rows.

        ⚠ WRITTEN FROM `detail` — the SAME object `preflight_trial_retention` just
        consumed. Nothing here recomputes a requirement, a span or an eligible set
        (Beta: *"No parallel second derivation"*). This method's only arithmetic is
        a digest OVER those values.

        [S172 STAGING-CAPACITY R2 §5 — CORRECTED] `fail_closed` selects the two
        ruled behaviours, and the split exists because the two cases are NOT
        symmetric:

          * `fail_closed=True`  (the trial would be ADMITTED) — raise
            `StagingPreflightProvenanceError`. The durable plan is not optional
            telemetry; a would-be admission that cannot create its mandatory audit
            record must not dispatch.
          * `fail_closed=False` (the trial is ALREADY REFUSED for sizing) — return
            the error string for the caller to attach as SECONDARY evidence. A
            failure to write the audit record may not override a safety refusal,
            and must not mask its root classification.

        Returns None on success, or the error description when `fail_closed=False`.

        ⚠ The previous revision swallowed BOTH cases and admitted the trial anyway.
        Beta ruled that contradicts the requirement it was implementing."""
        try:
            self.ledger.record_preflight_plan(run_id, detail)
            return None
        except Exception as e:                                # noqa: BLE001
            desc = f"{type(e).__name__}: {e}"
            if fail_closed:
                logger.error(
                    "[S172-CAP] PREFLIGHT PROVENANCE WRITE FAILED for run=%s — the "
                    "trial is REFUSED rather than dispatched without its mandatory "
                    "retention record: %s", run_id, desc)
                raise StagingPreflightProvenanceError(
                    f"unable to durably persist retention plan for run {run_id!r}: "
                    f"{desc}. The plan is a required pre-dispatch record, not "
                    f"telemetry — a trial whose retention decision cannot be "
                    f"audited does not start.") from e
            logger.error(
                "[S172-CAP] could not persist the retention preflight REFUSAL "
                "record for run=%s (the sizing refusal STANDS and remains the "
                "terminal cause; this is secondary evidence only): "
                "%s", run_id, desc)
            return desc

    # ----- §1.2 the capacity gate the reader consults ----------------------
    def staging_can_accept(self) -> bool:
        """True iff a staging slot is free OR the deferred queue is below
        `bound - resume_margin` (the hysteresis low-water).

        Read WITHOUT `_admission_lock` on purpose: Beta permits an approximate
        lock-free read here precisely because §2's bound carries an explicit
        per-connection margin covering the decode race this read can lose. The
        semaphore probe is acquire-then-immediately-release, so it never holds a
        slot away from a real staging submission for more than the probe itself."""
        sem = self._staging_slots()
        if sem.acquire(blocking=False):
            sem.release()
            return True
        bound = self.staging_deferred_bound()
        return len(self._deferred) < max(0, bound - self._resume_margin())

    # ----- §1.2 pause registry (per connection, FIFO) ----------------------
    def register_paused_connection(
        self, conn_key: Any, worker_id: Optional[str], now: Optional[float] = None,
    ) -> threading.Event:
        """Register `conn_key` as COORDINATOR-INITIATED PAUSED and hand back the
        event its reader waits on. Idempotent: a re-register returns the existing
        event and keeps the ORIGINAL pause-entry time, so §1.5's oldest-pause clock
        cannot be reset by a retry."""
        now = time.time() if now is None else now
        with self._pause_lock:
            rec = self._paused_connections.get(conn_key)
            if rec is None:
                rec = {"event": threading.Event(), "since": now,
                       "worker_id": worker_id}
                self._paused_connections[conn_key] = rec
                paused_now = len(self._paused_connections)
                ids = [r["worker_id"] for r in self._paused_connections.values()]
            else:
                rec["event"].clear()
                paused_now = len(self._paused_connections)
                ids = [r["worker_id"] for r in self._paused_connections.values()]
        with self._bp_lock:
            self._bp["pause_events"] += 1
            self._bp["paused_now"] = paused_now
            self._bp["paused_high_water"] = max(
                self._bp["paused_high_water"], paused_now)
        logger.info(
            "[S172-BP] pause worker=%s deferred=%d bound=%d paused_now=%d "
            "paused_ids=%s", worker_id, len(self._deferred),
            self.staging_deferred_bound(), paused_now, ids)
        return rec["event"]

    def deregister_paused_connection(
        self, conn_key: Any, now: Optional[float] = None, reason: str = "resume",
    ) -> Optional[float]:
        """Leave the paused set; returns this pause's duration in seconds.

        [S172-BP AMENDMENT F2] On a `reason == "resume"` exit the worker is given a
        RESUME GRACE of `compute_lease_timeout` seconds. The exemption of §1.4 only
        covered LIVE membership in `_paused_connections`, and a resuming reader
        deregisters BEFORE it delivers the held envelope and long before it reaches
        the heartbeat queued behind that envelope — so between deregistration and
        the first processed heartbeat the stripe's compute lease (300 s) is
        expirable although the coordinator itself caused every second of the
        silence (a pause may legitimately run to `staging_capacity_timeout`, 600 s).
        The grace is a COORDINATOR DICT written under `_pause_lock`; NO LEDGER
        MUTATION happens on the reader thread, so the reader rule stands. It is
        cleared the moment a real `renew_lease` succeeds (the bridge is no longer
        needed), on connection drop, and at trial-terminal cleanup; if it simply
        expires with no heartbeat, normal expiry handling resumes because the skip
        stops matching — which is what keeps it bounded and narrow."""
        now = time.time() if now is None else now
        grace_until = None
        with self._pause_lock:
            rec = self._paused_connections.pop(conn_key, None)
            paused_now = len(self._paused_connections)
            if (rec is not None and reason == "resume"
                    and rec.get("worker_id") is not None):
                grace_until = now + float(self.config.compute_lease_timeout)
                self._capacity_resume_grace[rec["worker_id"]] = grace_until
        if rec is None:
            return None
        if grace_until is not None:
            logger.info(
                "[S172-BP] resume_grace worker=%s until=%.3f "
                "(compute_lease_timeout=%.1fs) — the heartbeat that renews this "
                "worker's lease is still queued behind the envelope it just "
                "delivered", rec.get("worker_id"), grace_until,
                float(self.config.compute_lease_timeout))
        held = max(0.0, now - rec["since"])
        with self._bp_lock:
            self._bp["paused_now"] = paused_now
            self._bp["pause_seconds_total"] += held
            self._bp["pause_seconds_max"] = max(
                self._bp["pause_seconds_max"], held)
        logger.info(
            "[S172-BP] %s worker=%s pause_seconds=%.3f deferred=%d bound=%d "
            "paused_now=%d", reason, rec.get("worker_id"), held,
            len(self._deferred), self.staging_deferred_bound(), paused_now)
        return held

    def paused_worker_ids(self) -> frozenset:
        """Worker identities whose connection is in COORDINATOR-INITIATED pause.
        Consumed by the §1.4 lease exemption."""
        with self._pause_lock:
            return frozenset(
                r["worker_id"] for r in self._paused_connections.values()
                if r["worker_id"] is not None)

    def paused_connection_count(self) -> int:
        with self._pause_lock:
            return len(self._paused_connections)

    # ----- F1 the ingress resume credit ------------------------------------
    def _grant_resume_credit(self) -> Optional[Any]:
        """[S172-BP AMENDMENT F1] Grant AT MOST ONE wake per invocation, and make
        that wake CONSUME the capacity observation it was granted on.

        The pre-amendment `_resume_paused_connections` set one event, re-checked
        `staging_can_accept()` and looped — but a wake consumed nothing, so ONE
        freed slot satisfied the check on every iteration and released the whole
        paused fleet. Here the grant reserves the observation: while a credit is
        outstanding no further grant is issued, by this method or by a reader's own
        defensive poll (`_try_self_resume`).

        Returns the conn_key that was credited, or None. `_resume_paused_connections`
        is exactly one call to this — the while-loop is DELETED. Liveness is
        PER-EVENT, not per-loop: every capacity-release event (`_on_done` ->
        `_pump_deferred` -> `finally`) grants at most one, and the FIFO head's 50 ms
        self-grant covers the case where no further release event arrives.

        The documented resume margin (§1.2) is UNCHANGED and remains the final
        backstop for the decode race — nothing here is resized.
        """
        with self._pause_lock:
            if self._resume_credits_outstanding != 0:
                return None
            target_key = None
            target = None
            for key, rec in self._paused_connections.items():
                if not rec["event"].is_set():
                    target_key, target = key, rec
                    break
            if target is None:
                return None
            # Checked INSIDE `_pause_lock` so the observation and the credit are
            # taken together. Safe: `staging_can_accept()` never takes this lock,
            # and its semaphore probe is acquire-then-immediately-release.
            if not self.staging_can_accept():
                return None
            self._resume_credits_outstanding += 1
            self._resume_credit_holder = target_key
            worker_id = target["worker_id"]
            self._resume_credit_worker = worker_id
            self._resume_credit_since = time.time()
            # [S172-BP AMENDMENT F1-R2a] MINT THE TOKEN BEFORE THE WAKE. The woken
            # reader reads it back (`resume_credit_id_for`) and attaches it to the
            # envelope it delivers, so minting has to be complete — and recorded in
            # the pause record the reader owns — before `event.set()` releases it.
            self._resume_credit_seq += 1
            cid = self._resume_credit_seq
            self._resume_credit_id = cid
            target["credit_id"] = cid
            target["event"].set()
        logger.info(
            "[S172-BP] resume_signal worker=%s deferred=%d bound=%d "
            "credits_outstanding=1 credit_id=%d", worker_id, len(self._deferred),
            self.staging_deferred_bound(), cid)
        return target_key

    def _try_self_resume(self, conn_key: Any) -> bool:
        """[S172-BP AMENDMENT F1] The paused reader's 50 ms defensive poll, as a
        HEAD-ONLY SELF-GRANT.

        The bare `if self.staging_can_accept()` escape it replaces was a second
        thundering-herd door: EVERY paused reader could self-release on the same
        observation, with no grant involved at all. This preserves the lost-wakeup
        protection the poll exists for — the FIFO-oldest paused connection can
        always escape when capacity truly exists and no grant is in flight — while
        making it impossible for a non-head reader to ride someone else's
        observation. On success this connection TAKES the credit itself, so it is
        indistinguishable downstream from a granted wake.

        The event-wait remains the primary path; the poll cadence is unchanged.
        """
        with self._pause_lock:
            if self._resume_credits_outstanding != 0:
                return False
            head = next(iter(self._paused_connections), None)
            if head is None or head is not conn_key:
                return False
            if not self.staging_can_accept():
                return False
            self._resume_credits_outstanding += 1
            self._resume_credit_holder = conn_key
            rec = self._paused_connections[conn_key]
            worker_id = rec["worker_id"]
            self._resume_credit_worker = worker_id
            self._resume_credit_since = time.time()
            # [S172-BP AMENDMENT F1-R2a] Same mint, same order as the granted path
            # — a self-granted credit is indistinguishable downstream, and that
            # includes carrying a token.
            self._resume_credit_seq += 1
            cid = self._resume_credit_seq
            self._resume_credit_id = cid
            rec["credit_id"] = cid
            rec["event"].set()
        logger.info(
            "[S172-BP] self_resume worker=%s deferred=%d bound=%d "
            "credits_outstanding=1 credit_id=%d — FIFO head took the credit on "
            "its own capacity observation", worker_id, len(self._deferred),
            self.staging_deferred_bound(), cid)
        return True

    def _release_resume_credit(self, conn_key: Any, delivered: bool,
                               disposition: str = "dispatch") -> bool:
        """[S172-BP AMENDMENT F1/F1-R] Clear the outstanding credit held by
        `conn_key`.

        THE RESERVATION ENDS AT DISPOSITION (Beta F1-R §4 i-iv), NEVER AT INGRESS
        — `inbound.put` MOVES the envelope, it does not CONSUME the slot. The four
        dispositions, and the one caller of each:

          (i)   `enqueue_staging` acquired admission          }  the serve loop's
          (ii)  the envelope was retained in `_deferred`       }  post-dispatch
          (iii) the identity/attempt/dedup/terminal fence      }  `finally`
                rejected it                                    }
          (iv)  the connection or the trial terminated and the envelope was
                discarded — the serve loop's `eof` handling, the already-dropped
                socket skip, and the trial-terminal cleanup.

        The reader's own exit clear survives for ONE case only: a wake that
        delivered NOTHING (see `_conn_reader_loop`'s `finally`). A wake that DID
        deliver hands the clear to the serve loop; clearing it at reader exit is
        precisely the round-1 defect, one thread further along.

        Idempotent, and only the holder can clear it. `disposition` is LOG-ONLY —
        it names which of the four ended the reservation and is read by nothing.

        [S172-BP AMENDMENT F1-R2a] THIS IS NOW THE FORCE-CLEAR PATH ONLY, keyed on
        HOLDER STATE. It is correct for the dispositions where no future
        disposition can exist — eof before the envelope was disposed of, the
        reaped-socket discard (holder identity still decides, per Beta 6.1's
        rider), reader-exit-undelivered — because there the credited envelope will
        never be dispatched by anyone, so the slot it reserves is genuinely free
        again. The DISPATCH disposition does NOT come through here: an ordinary
        dispatch of an UNCREDITED envelope from the holder's socket must not clear
        anything (F1-R2a), which is what `_release_resume_credit_exact` enforces."""
        with self._pause_lock:
            if self._resume_credit_holder is not conn_key:
                return False
            cleared_id = self._resume_credit_id
            self._resume_credit_holder = None
            self._resume_credit_worker = None
            self._resume_credit_since = None
            self._resume_credit_id = None
            self._resume_credits_outstanding = max(
                0, self._resume_credits_outstanding - 1)
        logger.info("[S172-BP] resume_credit_cleared delivered=%s disposition=%s "
                    "credit_id=%s credits_outstanding=%d", delivered, disposition,
                    cleared_id, self._resume_credits_outstanding)
        return True

    def _release_resume_credit_exact(self, conn_key: Any, credit_id: Optional[int],
                                     delivered: bool,
                                     disposition: str = "dispatch") -> bool:
        """[S172-BP AMENDMENT F1-R2a] Clear at disposition ONLY for the EXACT
        envelope the credit was granted for.

        Both halves of the identity are required and neither is sufficient:

          * `credit_id is not None` — an envelope that carries NO token was never
            credited. An older, uncredited result of the holder's, queued in
            `inbound` before the pause even began, dispatches first and is fence-
            rejected without consuming any capacity; under round 2's socket-only
            test its `finally` cleared the credit while the credited envelope was
            still queued and the slot still free, and the next FIFO head woke on
            that same slot. It NEVER clears now.
          * `credit_id == self._resume_credit_id` — tokens are minted from a
            monotonic sequence, so a stale token from an earlier grant to the same
            socket cannot release a later one.
          * `conn_key is self._resume_credit_holder` — kept, so a token can only
            ever be redeemed against the connection it was granted to.

        Returns True only when the reservation was actually ended by THIS call."""
        with self._pause_lock:
            if credit_id is None:
                return False
            if credit_id != self._resume_credit_id:
                return False
            if self._resume_credit_holder is not conn_key:
                return False
            self._resume_credit_holder = None
            self._resume_credit_worker = None
            self._resume_credit_since = None
            self._resume_credit_id = None
            self._resume_credits_outstanding = max(
                0, self._resume_credits_outstanding - 1)
        logger.info("[S172-BP] resume_credit_cleared delivered=%s disposition=%s "
                    "credit_id=%s credits_outstanding=%d", delivered, disposition,
                    credit_id, self._resume_credits_outstanding)
        return True

    def clear_any_resume_credit(self, disposition: str = "trial_terminal") -> bool:
        """[S172-BP AMENDMENT F1-R] Disposition (iv), trial-terminal arm: drop ANY
        outstanding reservation regardless of who holds it.

        Unconditional by design — at trial-terminal there is no envelope left to
        dispose of and no reader that could ever clear it, so an outstanding credit
        would only be a leak into the next trial's accounting."""
        with self._pause_lock:
            if self._resume_credit_holder is None and \
                    self._resume_credits_outstanding == 0:
                return False
            worker = self._resume_credit_worker
            cleared_id = self._resume_credit_id
            self._resume_credit_holder = None
            self._resume_credit_worker = None
            self._resume_credit_since = None
            self._resume_credit_id = None
            self._resume_credits_outstanding = 0
        logger.info("[S172-BP] resume_credit_cleared delivered=unknown "
                    "disposition=%s worker=%s credit_id=%s "
                    "credits_outstanding=0", disposition, worker, cleared_id)
        return True

    def resume_credits_outstanding(self) -> int:
        with self._pause_lock:
            return self._resume_credits_outstanding

    def holds_resume_credit(self, conn_key: Any) -> bool:
        """True while `conn_key` still owns an UNDISPOSED reservation."""
        with self._pause_lock:
            return self._resume_credit_holder is conn_key

    def resume_credit_id(self) -> Optional[int]:
        """[S172-BP AMENDMENT F1-R2a] The token of the outstanding reservation, or
        None when none is outstanding. The pre-decode barrier compares against
        THIS: a barrier releases when the coordinator's current token is no longer
        the one the waiting reader delivered — whether that happened by exact
        disposition or by a force-clear."""
        with self._pause_lock:
            return self._resume_credit_id

    def resume_credit_id_for(self, conn_key: Any) -> Optional[int]:
        """[S172-BP AMENDMENT F1-R2a] The token `conn_key` currently holds, or
        None. Read by the woken reader to stamp the envelope it is about to
        deliver, and by the gates to assert on the EXACT reservation rather than on
        a count that cannot distinguish one grant from the next."""
        with self._pause_lock:
            if self._resume_credit_holder is not conn_key:
                return None
            return self._resume_credit_id

    def resume_credit_state(self, now: Optional[float] = None) -> Tuple[
            Optional[str], Optional[float]]:
        """(worker_id, age_seconds) of the outstanding reservation; (None, None)
        when clear. §4 metrics only."""
        now = time.time() if now is None else now
        with self._pause_lock:
            if self._resume_credit_holder is None:
                return None, None
            since = self._resume_credit_since
            return self._resume_credit_worker, (
                None if since is None else max(0.0, now - since))

    def _await_exact_credit_clear(self, credit_id: int, reader_stop) -> bool:
        """[S172-BP AMENDMENT F1-R2b] THE PRE-DECODE BARRIER's wait.

        Block this reader until the reservation identified by `credit_id` — the one
        it delivered — has been disposed of, whether by the dispatch seam's exact
        clear or by any force-clear path. Identity is the TOKEN, not the socket:
        the reader is waiting for ITS OWN envelope to be disposed of, and a socket
        test cannot tell that from some later grant.

        Round 2 ran this wait AFTER `recv_msg` returned. By then the connection
        owned TWO decoded envelopes — the credited one already in `inbound` and the
        next one in the reader's local — which breaks the one-decoded-envelope-per-
        connection bound the §1.2 resume margin is derived from. Called from the
        TOP of the loop instead, the next frame stays ON THE WIRE, where TCP
        back-pressure parks the worker's `_sendall` harmlessly (§1.1).

        Returns True when the reservation has cleared and the loop may decode
        again; False when the reader must exit — on `reader_stop` or the latched
        §1.5 capacity timeout. Exiting here holds NOTHING: the credited envelope
        was already delivered to `inbound`, so nothing is discarded and nothing is
        routed to the matrix. Cadence (50 ms), stop handling and the no-ledger-state
        rule are identical to the pause loop's.

        This cannot wedge: dispatch is single-threaded and unconditional, and every
        terminal path — eof, reaped socket, trial-terminal — clears the reservation
        on the serve side."""
        while not reader_stop.is_set():
            if self.resume_credit_id() != credit_id:
                return True
            if self.staging_capacity_timeout_expired():
                return False
            time.sleep(0.05)
        return False

    def _resume_paused_connections(self) -> None:
        """[§1.2 resume trigger] Exactly ONE grant per capacity-release event
        (F1). Called AFTER `_pump_deferred` at every capacity-release point, so the
        deferred queue gets first claim on a freed slot and a resumed reader does
        not immediately re-pause."""
        self._grant_resume_credit()

    # ----- F2 the lease-exemption resume grace -----------------------------
    def capacity_resume_grace(self, now: Optional[float] = None) -> Dict[str, float]:
        """Worker identities still inside their post-resume grace window, PRUNING
        expired entries in the same pass (F2 item 3)."""
        now = time.time() if now is None else now
        with self._pause_lock:
            for wid in [w for w, until in self._capacity_resume_grace.items()
                        if until <= now]:
                del self._capacity_resume_grace[wid]
            return dict(self._capacity_resume_grace)

    def clear_capacity_resume_grace(self, worker_id: Optional[str]) -> bool:
        """Drop one worker's grace entry. Called when `renew_lease` succeeds (the
        real lease is renewed, so the bridge is no longer needed) and when the
        worker's connection is dropped."""
        if worker_id is None:
            return False
        with self._pause_lock:
            return self._capacity_resume_grace.pop(worker_id, None) is not None

    def clear_all_capacity_resume_grace(self) -> int:
        """Trial-terminal cleanup: no grace outlives its trial (F2 item 5)."""
        with self._pause_lock:
            n = len(self._capacity_resume_grace)
            self._capacity_resume_grace.clear()
        return n

    def _release_capacity(self) -> None:
        """The named capacity-release sequence: pump the deferred queue, which then
        resumes paused readers in its `finally` (§1.2 ordering).

        Deliberately a THIN ALIAS for `_pump_deferred` rather than a second
        release path: putting the resume inside the pump is what let every
        pre-existing capacity-release caller — `_release_admission`,
        `_on_staging_failed`, `_submit_with_slot`'s completion callback, the
        staging-job success tail — become a resume point WITHOUT any out-of-scope
        method being edited (§0)."""
        self._pump_deferred()

    # ----- §1.4 staging-executor reservation waits (the 2nd blocker class) --
    def register_staging_reservation_wait(
        self, run_id: str, stripe_id: str, attempt: int, sub_index: int,
        worker_id: Optional[str] = None, now: Optional[float] = None,
    ) -> Any:
        """[§1.4] Record that a staging-executor job is blocked on reservation
        capacity. Idempotent and KEEPS THE ORIGINAL entry time on re-register, for
        the same reason the pause registry does: the §1.4 clock measures how long
        the OLDEST blocker has waited, and a spin loop re-entering every 20 ms must
        not reset it (that would make the bound unreachable by construction)."""
        now = time.time() if now is None else now
        key = (run_id, stripe_id, int(attempt), int(sub_index))
        with self._pause_lock:
            rec = self._staging_reservation_waits.get(key)
            if rec is None:
                self._staging_reservation_waits[key] = {
                    "since": now, "run_id": run_id, "stripe_id": stripe_id,
                    "attempt": int(attempt), "sub_index": int(sub_index),
                    "worker_id": str(worker_id) if worker_id else None,
                }
        return key

    def clear_staging_reservation_wait(self, key: Any) -> None:
        """[§1.4] The job reserved, or gave up. Idempotent."""
        with self._pause_lock:
            self._staging_reservation_waits.pop(key, None)

    def staging_reservation_wait_count(self) -> int:
        with self._pause_lock:
            return len(self._staging_reservation_waits)

    def _capacity_blockers_locked(self) -> List[Dict[str, Any]]:
        """Every current capacity blocker, both classes, as one list.

        MUST be called with `_pause_lock` held — that is what makes "oldest across
        both classes" a single consistent observation."""
        out: List[Dict[str, Any]] = []
        for rec in self._paused_connections.values():
            out.append({
                "blocker_class": "reader_pause",
                "since": rec["since"],
                "worker_id": rec.get("worker_id"),
                "run_id": None, "stripe_id": None,
                "attempt": None, "sub_index": None,
            })
        for rec in self._staging_reservation_waits.values():
            out.append({
                "blocker_class": "staging_reservation",
                "since": rec["since"],
                "worker_id": rec.get("worker_id"),
                "run_id": rec.get("run_id"), "stripe_id": rec.get("stripe_id"),
                "attempt": rec.get("attempt"), "sub_index": rec.get("sub_index"),
            })
        return out

    # ----- §1.5 the bounded capacity timeout -------------------------------
    def staging_capacity_timeout_expired(self, now: Optional[float] = None) -> bool:
        """True once the OLDEST capacity blocker has waited longer than
        `staging_capacity_timeout`. LATCHED: once observed it stays true, so a
        reader thread and the serve loop can never disagree about whether the
        bounded wait was exceeded.

        [S172 STAGING-CAPACITY AMENDMENT §1.4, Beta §5] A capacity wait is now

            reader-side pause  OR  staging-executor reservation wait

        This WIDENS THE OBSERVER, NOT THE CLASSIFICATION LAW. The reader-side
        timeout keeps its exact previous meaning and the terminal reason is still a
        coordinator/infrastructure condition that never enters the retry matrix —
        the only change is that a blocker which paused no connection is no longer
        invisible to the bound."""
        if self._capacity_timeout_latched_at is not None:
            return True
        limit = float(getattr(self.config, "staging_capacity_timeout", 600.0) or 0.0)
        if limit <= 0:
            return False
        now = time.time() if now is None else now
        with self._pause_lock:
            # Re-checked under the lock: two reader threads and the serve loop can
            # all reach here, and exactly one of them must take the snapshot.
            if self._capacity_timeout_latched_at is not None:
                return True
            blockers = self._capacity_blockers_locked()
            oldest_rec = min(blockers, key=lambda r: r["since"], default=None)
            oldest = oldest_rec["since"] if oldest_rec is not None else None
            if oldest is None or (now - oldest) <= limit:
                return False
            self._capacity_timeout_latched_at = now
            # [S172-BP AMENDMENT F3] TIMEOUT EVIDENCE SNAPSHOT, taken in the SAME
            # critical section as the oldest-pause read that decided the timeout.
            # A reader can observe the latch, deregister and exit before the serve
            # loop builds the terminal reason; reading the live registry then
            # truthfully reports "0 connections paused (none)" about a timeout that
            # paused workers caused. The count and identities in the terminal
            # reason must be the TRIGGERING ones.
            #
            # [S172 STAGING-CAPACITY AMENDMENT §1.4] The snapshot now describes ONE
            # capacity-block EPISODE spanning both blocker classes, and must name
            # the ACTUAL TRIGGERING BLOCKER even if its thread has since exited —
            # which is exactly the F3 pattern, extended to the executor side (a
            # staging job that gives up and returns clears its wait record, and
            # reading the live registry afterwards would attribute the timeout to
            # nothing at all).
            self._capacity_timeout_snapshot = {
                "latched_at": now,
                "oldest_since": oldest,
                "paused_count": len(self._paused_connections),
                "worker_ids": sorted(
                    str(r["worker_id"]) for r in
                    self._paused_connections.values()),
                # --- §1.4 episode fields ---
                "blocker_class": oldest_rec["blocker_class"],
                "trigger": dict(oldest_rec),
                "staging_reservation_wait_count":
                    len(self._staging_reservation_waits),
                "blocker_count": len(blockers),
                "reserved_files": self.reserved_files(),
                "reserved_bytes": self.reserved_bytes(),
                "high_water_files": self._high_water_files_for_report(),
                "high_water_bytes": int(self.config.staging_high_water_bytes),
                "derived_required_files":
                    self._retention_preflight_detail.get("required_files"),
            }
        return True

    def _high_water_files_for_report(self) -> Optional[int]:
        """The file ceiling for evidence/reporting. Never raises: a terminal
        snapshot must not be able to mask the termination it is describing (the
        G-SUMMARY-NO-MASK discipline)."""
        try:
            return int(self.effective_high_water_files())
        except Exception:                                     # noqa: BLE001
            return None

    def capacity_timeout_snapshot(self) -> Optional[Dict[str, Any]]:
        """The F3 evidence snapshot, or None if the timeout never latched."""
        with self._pause_lock:
            snap = self._capacity_timeout_snapshot
            return dict(snap) if snap is not None else None

    def staging_capacity_timeout_reason(self, now: Optional[float] = None) -> str:
        """The §1.5 terminal reason string. Leads with the ROOT CAUSE (the Part B
        convention) and is explicitly a COORDINATOR/INFRASTRUCTURE condition, so a
        reader of the terminal report is never pointed at a worker.

        [S172-BP AMENDMENT F3] The count and identities come from the SNAPSHOT
        taken when the latch was set. The live registry is consulted ONLY when the
        timeout never latched (there is then nothing to attribute)."""
        now = time.time() if now is None else now
        limit = float(getattr(self.config, "staging_capacity_timeout", 600.0) or 0.0)
        trigger_phrase = ""
        with self._pause_lock:
            snap = self._capacity_timeout_snapshot
            if snap is not None:
                n = int(snap["paused_count"])
                ids = list(snap["worker_ids"])
                held = max(0.0, float(snap["latched_at"])
                           - float(snap["oldest_since"]))
                # [§1.4] Name the TRIGGERING blocker and its class explicitly. A
                # reader-pause timeout and an executor reservation wait are
                # different infrastructure conditions with different remedies, and
                # a terminal report that does not distinguish them sends the
                # operator to the wrong side of the coordinator.
                trig = snap.get("trigger") or {}
                cls = snap.get("blocker_class", "unknown")
                where = ""
                if trig.get("stripe_id") is not None:
                    where = (f" at {trig.get('run_id')}/{trig.get('stripe_id')}"
                             f" attempt={trig.get('attempt')}"
                             f" sub={trig.get('sub_index')}")
                if trig.get("worker_id"):
                    where += f" worker={trig['worker_id']}"
                trigger_phrase = (
                    f"; triggering blocker class={cls}{where}"
                    f"; blockers at latch: {snap.get('blocker_count')} "
                    f"({n} reader_pause, "
                    f"{snap.get('staging_reservation_wait_count')} "
                    f"staging_reservation)"
                    f"; reservations held: files={snap.get('reserved_files')} "
                    f"bytes={snap.get('reserved_bytes')}"
                    f"; high_water files={snap.get('high_water_files')} "
                    f"bytes={snap.get('high_water_bytes')}"
                    f"; derived_required_files="
                    f"{snap.get('derived_required_files')}")
            else:
                n = len(self._paused_connections)
                ids = sorted(str(r["worker_id"]) for r in
                             self._paused_connections.values())
                held = None
        oldest_phrase = ("" if held is None
                         else f"; oldest pause held {held:.1f}s at the latch")
        return (f"coordinator_staging_capacity_timeout: staging did not release "
                f"capacity within {limit:.1f}s; {n} connections paused "
                f"({', '.join(ids) if ids else 'none'})"
                f"{oldest_phrase}{trigger_phrase}")

    # ----- §4 metrics ------------------------------------------------------
    def note_inbound_occupancy(self, qsize: int) -> None:
        with self._bp_lock:
            self._bp["inbound_qsize_high_water"] = max(
                self._bp["inbound_qsize_high_water"], int(qsize))

    def note_admission_queue_occupancy(self, qsize: int) -> None:
        """[ATTEMPT-6 §8.6.6] Admission-channel depth high-water. The channel is a
        `SimpleQueue` and has no full state, so this is an observability series
        and never a bound."""
        with self._bp_lock:
            self._bp["admission_queue_high_water"] = max(
                self._bp["admission_queue_high_water"], int(qsize))

    # ======================================================================
    # [H1/H2 §§C-E] FRAME ARRIVAL, QUEUE RESIDENCY AND PER-STRIPE ATTRIBUTION
    # ======================================================================
    # THE OTHER HALF OF THE DECISION. The worker-side instrument (§A) says what
    # the worker did; this says what happened to its output. Neither alone
    # decides H1 vs H2 — under H2 the worker is inside `handle_stripe` and not
    # computing, and the coordinator must be able to say whether frames from that
    # stripe ARRIVED. Today it cannot: `SLOW_MSG` is threshold-gated at 0.25 s and
    # per-frame, so it is a sample of slow processing, never an inventory of
    # arrivals — which is why `st1_s29/s30/s31` appear ZERO times in the
    # attempt-6 coordinator log and why that zero means nothing (forensic §5.1,
    # VIR-5: an absence of measurement is not an absence of traffic).
    #
    # NOTHING HERE EMITS PER FRAME. Residency is ACCUMULATED per stripe and
    # emitted once at a stripe lifecycle boundary; the periodic accounting emits
    # ONE record per tick carrying every active stripe, not one record per
    # stripe. Control flow, lease, scheduling and acceptance semantics are
    # untouched — every method below is a pure accumulator or a pure reader.

    @staticmethod
    def stamp_frame_arrival(msg, at: Optional[float] = None) -> None:
        """[§C] Stamp ONE decoded frame with the monotonic instant it was decoded
        by its reader thread, AND with a process-unique frame token.

        The stamp RIDES ON THE ENVELOPE, exactly as the F1-R2a credit token does,
        and for the same reason: one producer, one place it can be forgotten. The
        `inbound` tuple keeps its five fields — widening it would change a shape
        that certified gates in two suites unpack positionally, for no gain, and
        the envelope is already the established carrier.

        `perf_counter`, never `time.time()`: residency is a DURATION, and a
        system-clock step must not be able to manufacture or destroy one.

        [R2-1] THE TOKEN IS WHAT MAKES THE QUEUE INVENTORY ORDER-INDEPENDENT.
        Enqueue is recorded by the reader thread and dequeue by the serve thread,
        and after `Queue.put()` returns there is NO ordering guarantee between
        the producer's bookkeeping and the consumer's. The token gives each frame
        an identity both sides can reconcile against, so the pair commutes."""
        if msg is None:
            return
        try:
            object.__setattr__(msg, FRAME_ARRIVAL_ATTR,
                               time.perf_counter() if at is None else float(at))
            object.__setattr__(msg, FRAME_TOKEN_ATTR, _next_frame_token())
        except (AttributeError, TypeError):
            # A message type that refuses attributes leaves the frame UNSTAMPED,
            # and an unstamped frame reports residency `None` below. It never
            # reports 0.0 — an unmeasurable residency is UNOBSERVED, and a zero
            # would read as "processed instantly", inverting the finding.
            pass

    @staticmethod
    def frame_token(msg) -> Optional[int]:
        """The frame's reconciliation identity, or `None` if it was never
        stamped. An untokened frame cannot participate in the exactly-once
        inventory and is counted separately rather than being allowed to distort
        it — the same UNOBSERVED discipline, applied to a count."""
        return getattr(msg, FRAME_TOKEN_ATTR, None)

    @staticmethod
    def frame_queue_residency(msg, at: Optional[float] = None) -> Optional[float]:
        """[§C] `processed_at - arrived_at` for one frame, or `None` if the frame
        was never stamped.

        `None` is the load-bearing return. Benches that inject envelopes straight
        into the drain never pass through a reader, so they have no arrival
        instant and must report UNOBSERVED rather than a fabricated zero (VIR-5;
        the same lesson the concurrency sampler was corrected for in §2.28)."""
        t0 = getattr(msg, FRAME_ARRIVAL_ATTR, None)
        if t0 is None:
            return None
        return max(0.0, (time.perf_counter() if at is None else float(at)) - t0)

    def _stripe_rx_slot(self, run_id: str, stripe_id: str) -> Dict[str, Any]:
        """The per-stripe receive accumulator, created on first touch.

        Keyed `(run_id, stripe_id)` and NOT by attempt: a retried stripe's
        deferral and residency history is the same diagnostic question, and the
        attempt is recorded on each observation instead."""
        key = (run_id, stripe_id)
        slot = self._stripe_rx.get(key)
        if slot is None:
            slot = {
                "run_id": run_id,
                "stripe_id": stripe_id,
                "worker_id": None,
                "claimed_at": None,
                # How the claim instant was obtained. `exact` = read from the
                # scheduler's own handoff record. `reconciled` = this stripe was
                # already `claimed` the first time the accounting saw it, so the
                # instant is WHEN IT WAS FIRST OBSERVED, not when it was
                # claimed. The retry placement inside
                # `_handle_stripe_failure_locked` — a NO-TOUCH surface — is the
                # path that produces the reconciled case. Recording the
                # difference is the point: a reconciled age is a LOWER BOUND and
                # must never be read as a measurement of the same quality.
                "claim_precision": None,
                # ---- [R1-B] ARRIVED vs ACCEPTED, and they are DIFFERENT -----
                # The first revision counted only acceptance. Beta's
                # counter-example: the reader receives, decodes and enqueues 34
                # frames in milliseconds; the serve loop is 500+ frames behind
                # and never dequeues them within 300 s; the lease expires with no
                # accepted progress. The frames ARRIVED. Nothing accepted them.
                # Under the acceptance-only counter that reads identically to
                # "the worker sent nothing" — i.e. H2 wearing H1's clothes — and
                # the worker does not rescue it either, because a socket that
                # absorbs all 34 frames quickly leaves the worker's own send
                # stall SMALL. The enqueue inventory is what separates them.
                "frames_enqueued": 0,
                "frames_dequeued": 0,
                # [R2-1] Token -> arrival stamp, for frames whose ENQUEUE was
                # recorded and whose DEQUEUE was not. Keyed by token rather than
                # held as a FIFO of bare stamps: the two recorders are different
                # threads in an unordered race, and a positional structure cannot
                # reconcile a consumer that arrived first.
                "pending": {},
                # [R2-1] Tokens whose DEQUEUE was recorded before their enqueue
                # bookkeeping ran. Cleared by the matching enqueue. A token never
                # sits in both maps.
                "early_dequeued": set(),
                # How often the consumer's dequeue bookkeeping actually beat the
                # producer's enqueue bookkeeping. Diagnostic in its own right —
                # it measures how often the R2-1 race fires in production — and
                # it is what stops the inversion gate from being vacuous: an arm
                # that claims to drive the race must be able to prove it did.
                "early_dequeue_events": 0,
                # Frames that reached the inventory with no token — unreconcilable
                # by construction, so counted where they can be SEEN rather than
                # distorting an inventory that claims to be exactly-once.
                "frames_untokened": 0,
                "last_enqueued_at": None,
                # ---- [R1-D] ACCEPTANCE BY MESSAGE CLASS --------------------
                # A single `frames_received` is too coarse: heartbeat and
                # sub_stripe_result BOTH renew the lease but mean different
                # things, and the forensic must be able to ask independently
                # whether actual RESULT PAYLOAD progress reached acceptance.
                "frames_received": 0,
                "heartbeats_accepted": 0,
                "heartbeats_renewed": 0,
                "subresults_accepted": 0,
                "terminal_frames_accepted": 0,
                # ---- [R2-2] THREE CLOCKS, AND THEY MEAN DIFFERENT THINGS ----
                # The first revision drove the public lease-progress age from a
                # single clock touched by EVERY accepted frame — including a
                # heartbeat the ledger REFUSED to renew, and including terminal
                # frames. That states "the lease was renewed just now" on the
                # strength of a frame that renewed nothing, which is the very
                # error R1-E exists to stop: inferring lease history from
                # evidence that did not measure renewal.
                #
                #   last_accepted_frame_at      ANY accepted frame
                #   last_renewing_progress_at   ONLY a renewal the LEDGER granted
                #   last_subresult_at           accepted sub-result payload
                #
                # The public `age_since_last_accepted_progress_s` keeps the §7 D
                # name and is driven from the SECOND clock.
                "last_accepted_frame_at": None,
                "last_renewing_progress_at": None,
                "last_subresult_at": None,
                # `None` until a STAMPED frame is seen. A stripe whose frames all
                # arrived unstamped reports UNOBSERVED residency, never zero.
                "residency_count": 0,
                "residency_sum_s": None,
                "residency_max_s": None,
                "residency_last_s": None,
                # [§E] per-stripe deferral attribution. `deferred_high_water` is a
                # single run-scoped scalar with no attribution at all, so "its
                # frames were deferred" is unfalsifiable for any named stripe.
                "frames_deferred": 0,
                "deferred_seconds_total": 0.0,
                "deferred_open": 0,
            }
            self._stripe_rx[key] = slot
        return slot

    def expired_claimed_stripes_for_report(
            self, run_id: str, now: Optional[float] = None) -> Dict[str, Any]:
        """[§C · R1-C] The stripe ids whose compute lease has expired, READ-ONLY,
        WITH AN EXPLICIT STATUS.

        A pure read of the same ledger query `process_lease_expiry` makes, so the
        serve loop can emit a summary for each BEFORE the matrix runs without
        editing that method — it is a NO-TOUCH surface (FAIR-3/2), and an
        instrument does not get to supersede a certified pin.

        ⚠ THE R1-C REPAIR. The first revision returned `[]` on a failed read.
        Operationally that is harmless — nothing is emitted either way — but
        diagnostically it is indistinguishable from a SUCCESSFUL query that found
        nothing expired, which is the exact class this whole battery exists to
        eliminate. The two outcomes are now named:

            successful query, none expired -> OK          expired_count = 0
            failed query                   -> UNAVAILABLE expired_count = None

        NO UNAVAILABLE PATH MAY RENDER COUNT-SHAPED."""
        try:
            ids = [st["stripe_id"] for st in
                   self.ledger.expired_claimed_stripes(
                       run_id, time.time() if now is None else now)]
        except Exception as exc:                                 # noqa: BLE001
            return {"status": OBS_UNAVAILABLE, "expired_count": None,
                    "stripe_ids": None, "error": f"{type(exc).__name__}: {exc}"}
        return {"status": OBS_OK, "expired_count": len(ids),
                "stripe_ids": ids, "error": None}

    def note_stripe_claimed(self, run_id: str, stripe_id: str,
                            worker_id: Optional[str],
                            precision: str = "exact") -> None:
        """[§D] A compute lease was created for this stripe. Recorded so
        `age_since_claim` is a measured quantity rather than one reconstructed
        from `lease_expires_at - compute_lease_timeout`, which is
        `max(claim, last accepted progress)` and therefore cannot separate the
        two (forensic §2)."""
        with self._stripe_rx_lock:
            slot = self._stripe_rx_slot(run_id, stripe_id)
            slot["worker_id"] = worker_id
            slot["claimed_at"] = time.monotonic()
            slot["claim_precision"] = precision
            slot["frames_received"] = 0
            slot["heartbeats_accepted"] = 0
            slot["heartbeats_renewed"] = 0
            slot["subresults_accepted"] = 0
            slot["terminal_frames_accepted"] = 0
            slot["last_accepted_frame_at"] = None
            slot["last_renewing_progress_at"] = None
            slot["last_subresult_at"] = None
            slot["residency_count"] = 0
            slot["residency_sum_s"] = None
            slot["residency_max_s"] = None
            slot["residency_last_s"] = None
            # `frames_enqueued`/`frames_dequeued`/`pending` are NOT reset:
            # a frame that arrived before this claim is still a frame the
            # coordinator is holding, and zeroing the inventory at claim would
            # erase exactly the backlog the §C instrument exists to see.

    @staticmethod
    def frame_stripe_id(msg) -> Optional[str]:
        """The stripe a frame CLAIMS to belong to, for arrival accounting only.

        ⚠ THIS IS AN OBSERVATION, NEVER AN AUTHORITY. Defect 3's rule stands
        unchanged: the receiving socket's BOUND identity decides what a frame is
        allowed to do, and that decision is made in `_serve_dispatch` exactly as
        before. This helper is used only to say *which stripe's mailbox a frame
        appeared to be addressed to* on the arrival side, where the bound
        identity is not yet resolved. A spoofed frame can therefore inflate one
        stripe's `frames_enqueued`; it can never inflate an ACCEPTED counter, and
        the two are reported separately so the difference is visible."""
        if msg is None:
            return None
        mt = getattr(msg, "message_type", None)
        if mt == "heartbeat":
            sid = getattr(msg, "current_stripe_id", None)
        else:
            sid = getattr(msg, "stripe_id", None)
        return sid or None

    def note_stripe_frame_enqueued(self, run_id: str, stripe_id: Optional[str],
                                   arrived_mono: Optional[float] = None,
                                   token: Optional[int] = None) -> None:
        """[R1-B · R2-1] A frame for this stripe was DECODED AND ACCEPTED ONTO
        `inbound`. This is ARRIVAL, a different event from acceptance, and the
        gap against `frames_dequeued` IS the coordinator-side backlog.

        ⚠ R2-1: THIS CALL AND ITS DEQUEUE PARTNER RUN ON DIFFERENT THREADS AND
        MAY EXECUTE IN EITHER ORDER. The reader records enqueue *after*
        `inbound.put()` returns, and from that instant the serve thread may
        already have taken the envelope and recorded its dequeue. The previous
        implementation appended to a FIFO of stamps and popped the head, so a
        consumer that won the race popped an empty list, recorded nothing, and
        the producer then appended — leaving

            enqueued=1 · dequeued=0 · pending=1

        for a frame that had already been processed. **That manufactures the
        exact H2b signature this instrument exists to prove**, and it is MOST
        likely at LOW occupancy, when the serve thread can take a newly inserted
        envelope immediately — so the phantom could persist indefinitely.

        The repair is a per-frame TOKEN with idempotent, order-independent
        reconciliation. Each side records its own half against the token:

            E arrives first  -> token parked in `pending`; D later removes it
            D arrives first  -> token parked in `early_dequeued`; E later clears it

        Either interleaving converges on `enqueued=1 · dequeued=1 · pending=0`.
        Nothing depends on scheduling order after `Queue.put()` returns.

        ⚠ [R3-2] NO GENERAL IDEMPOTENCE IS CLAIMED, and the R2 report was wrong
        to claim it. The parked-token checks below suppress a duplicate ONLY
        WHILE THE TOKEN IS STILL PARKED ON ONE SIDE. After a token has fully
        reconciled it is in neither collection, so a duplicate would be treated
        as a fresh event:

            E -> D -> duplicate D   =>  enqueued=1 dequeued=2 early={token}
            D -> E -> duplicate E   =>  enqueued=2 dequeued=1 pending={token}

        The correctness of the inventory therefore rests on SINGLE-CALL
        DISCIPLINE, not on idempotence: exactly one enqueue-accounting call per
        successful `put()` and exactly one dequeue-accounting call per `get()`.
        That is a structural property of the two call sites and it is PROVEN by
        gate `R3-2` over the live AST — not asserted here."""
        if not stripe_id:
            return
        with self._stripe_rx_lock:
            slot = self._stripe_rx_slot(run_id, stripe_id)
            if token is None:
                # UNTOKENED: cannot be reconciled, so it is counted where it can
                # be SEEN rather than being allowed to distort an inventory that
                # claims to be exactly-once. In production every frame is stamped
                # by the reader, so a non-zero value here is itself a finding.
                slot["frames_untokened"] += 1
                return
            if token in slot["early_dequeued"]:
                # The consumer got here first. Reconcile now: the frame is
                # accounted at both ends and is NOT pending.
                slot["early_dequeued"].discard(token)
                slot["frames_enqueued"] += 1
                slot["last_enqueued_at"] = time.monotonic()
                return
            if token in slot["pending"]:
                # Suppresses a duplicate ONLY while the token is still parked.
                # This is NOT general idempotence — see the docstring and the
                # structural single-call proof in gate R3-2.
                return
            slot["pending"][token] = (
                time.monotonic() if arrived_mono is None else arrived_mono)
            slot["frames_enqueued"] += 1
            slot["last_enqueued_at"] = time.monotonic()

    def note_stripe_frame_dequeued(self, run_id: str, stripe_id: Optional[str],
                                   token: Optional[int] = None) -> None:
        """[R1-B · R2-1] A frame for this stripe left `inbound` and reached the
        drain. Order-independent against its enqueue partner — see
        `note_stripe_frame_enqueued` for why that is load-bearing."""
        if not stripe_id:
            return
        with self._stripe_rx_lock:
            slot = self._stripe_rx_slot(run_id, stripe_id)
            if token is None:
                return                      # untokened: counted at enqueue only
            if token in slot["pending"]:
                del slot["pending"][token]
                slot["frames_dequeued"] += 1
                return
            if token in slot["early_dequeued"]:
                # Parked-case duplicate suppression only; NOT idempotence.
                return
            # THE CONSUMER WON THE RACE. Record the dequeue now and park the
            # token so the producer's later enqueue reconciles against it instead
            # of creating a pending frame that has already been processed.
            slot["early_dequeued"].add(token)
            slot["early_dequeue_events"] += 1
            slot["frames_dequeued"] += 1

    def note_stripe_frame_accepted(self, run_id: str, stripe_id: str,
                                   worker_id: Optional[str],
                                   residency_s: Optional[float],
                                   kind: str = "subresult",
                                   renewed: Optional[bool] = None) -> None:
        """[§C · R1-D] One frame for this stripe reached processing AND passed the
        identity/fence checks. Accumulated, never emitted here — the emission is
        once, at the stripe's lifecycle boundary.

        `kind` splits the classes that R1-D requires be answerable separately:
        heartbeat and sub_stripe_result BOTH renew the lease, so a combined
        counter cannot answer *"did actual result payload progress reach
        acceptance?"* — which is the question that decides whether a stripe was
        alive or merely being kept alive.

        ⚠ [R2-2] THIS METHOD NEVER TOUCHES THE LEASE-PROGRESS CLOCK. Acceptance
        is not renewal: a heartbeat can pass the identity fence and still be
        refused by `renew_lease`'s own WHERE clause, and a terminal frame renews
        nothing by construction. Only `note_stripe_renewing_progress` — called
        from the one place that has the LEDGER's answer — moves that clock."""
        with self._stripe_rx_lock:
            slot = self._stripe_rx_slot(run_id, stripe_id)
            if worker_id is not None:
                slot["worker_id"] = worker_id
            slot["frames_received"] += 1
            now = time.monotonic()
            if kind == "heartbeat":
                slot["heartbeats_accepted"] += 1
                if renewed:
                    slot["heartbeats_renewed"] += 1
            elif kind == "terminal":
                slot["terminal_frames_accepted"] += 1
            else:
                slot["subresults_accepted"] += 1
                slot["last_subresult_at"] = now
            # ANY accepted frame moves THIS clock, and only this one.
            slot["last_accepted_frame_at"] = now
            if residency_s is None:
                return
            slot["residency_count"] += 1
            slot["residency_last_s"] = round(residency_s, 6)
            slot["residency_sum_s"] = round(
                (slot["residency_sum_s"] or 0.0) + residency_s, 6)
            if residency_s > (slot["residency_max_s"] or 0.0):
                slot["residency_max_s"] = round(residency_s, 6)

    def note_stripe_renewing_progress(self, run_id: str,
                                      stripe_id: Optional[str]) -> None:
        """[R2-2] THE LEASE-PROGRESS CLOCK, AND THE ONLY THING THAT MOVES IT.

        Called from exactly the two places that hold the LEDGER'S OWN ANSWER —
        `_renew_active_lease` returned True, meaning `renew_lease`'s WHERE clause
        matched and a new expiry was written. Nothing else may call it.

        The distinction is the whole of R2-2, and it is the same error R1-E was
        raised for, one level in:

            heartbeat accepted   YES        -> `last_accepted_frame_at` moves
            lease renewed        NO         -> `last_renewing_progress_at` does NOT

        "Passed the identity fence" is NOT synonymous with "renewed the lease".
        A stripe whose heartbeats are all being refused — wrong attempt, wrong
        state, a `staging` stripe with no compute lease — would otherwise report
        a lease-progress age of ~0 while its lease burned down untouched, which
        is precisely the false statement the instrument exists to prevent."""
        if not stripe_id:
            return
        with self._stripe_rx_lock:
            slot = self._stripe_rx_slot(run_id, stripe_id)
            slot["last_renewing_progress_at"] = time.monotonic()

    def note_stripe_frame_deferred(self, run_id: str, stripe_id: str,
                                   attempt: int, sub_index: int) -> None:
        """[§E] One frame for this stripe entered `_deferred`."""
        with self._stripe_rx_lock:
            slot = self._stripe_rx_slot(run_id, stripe_id)
            slot["frames_deferred"] += 1
            slot["deferred_open"] += 1
            self._deferred_since[(run_id, stripe_id, attempt, sub_index)] = (
                time.monotonic())

    def note_stripe_frame_released(self, run_id: str, stripe_id: str,
                                   attempt: int, sub_index: int) -> None:
        """[§E] A deferred frame left `_deferred` — resumed or dropped. Charged
        against the stripe so `deferred_seconds_total` is attributable, which the
        run-scoped `deferred_high_water` scalar can never be."""
        key = (run_id, stripe_id, attempt, sub_index)
        with self._stripe_rx_lock:
            since = self._deferred_since.pop(key, None)
            if since is None:
                return
            slot = self._stripe_rx_slot(run_id, stripe_id)
            slot["deferred_seconds_total"] = round(
                slot["deferred_seconds_total"] + (time.monotonic() - since), 6)
            slot["deferred_open"] = max(0, slot["deferred_open"] - 1)

    def stripe_rx_snapshot(self, run_id: str,
                           stripe_id: str) -> Optional[Dict[str, Any]]:
        """A DETACHED copy of one stripe's receive accounting, or `None` if the
        coordinator has never observed anything for it.

        ⚠ [R3-1] `dict(slot)` ALONE IS NOT A SNAPSHOT. It copies the outer
        mapping only, so the two mutable concurrency structures came back as
        SHARED REFERENCES:

            snap["pending"]        is slot["pending"]         # same dict
            snap["early_dequeued"] is slot["early_dequeued"]  # same set

        The lock was then released and `emit_stripe_rx_summary` /
        `active_stripe_accounting` called `len()` and `min(...values())` on live
        objects while the reader and serve threads added and removed tokens.
        Two consequences, both real: a record could mix scalar counters read at
        T0 with pending state read at T1 — an "atomic" record that never existed
        — and `min(dict.values())` could raise `RuntimeError: dictionary changed
        size during iteration`.

        **The lock protected mutation and not the read.** That is the same class
        as a gate whose falsifier exceeds its reach, and it is especially bad
        here: this diagnostic exists SPECIFICALLY to observe a concurrent
        producer/consumer path, so the one structure it must report faithfully is
        the one it was handing out live.

        Every mutable member is now detached while the lock is still held."""
        with self._stripe_rx_lock:
            slot = self._stripe_rx.get((run_id, stripe_id))
            if slot is None:
                return None
            snap = dict(slot)
            snap["pending"] = dict(slot["pending"])
            snap["early_dequeued"] = set(slot["early_dequeued"])
            return snap

    def emit_stripe_rx_summary(self, run_id: str, stripe_id: str,
                               disposition: str) -> Optional[Dict[str, Any]]:
        """[§C/§E] THE ONE EMISSION PER STRIPE. Called at a stripe lifecycle
        boundary — accepted completion, or a terminal decision — never per frame.

        `age_since_last_accepted_progress` is reported as `None` when no frame was
        ever accepted, and the caller must read that as "no progress was ever
        accepted for this stripe", which is a materially different fact from an
        age of zero.

        [R1-C] A stripe this instrument has NEVER SEEN emits a record with
        `status = NO_OBSERVATION` and every count `None`, rather than emitting
        nothing. Silence would be indistinguishable from a stripe that was
        observed and had zero of everything — and for a stripe that just expired,
        "the coordinator never recorded a claim for it" is itself a finding."""
        now = time.monotonic()
        snap = self.stripe_rx_snapshot(run_id, stripe_id)
        if snap is None:
            record = {
                "event": "STRIPE_RX_SUMMARY",
                "status": OBS_NO_OBSERVATION,
                "run_id": run_id,
                "stripe_id": stripe_id,
                "worker_id": None,
                "disposition": disposition,
                "frames_enqueued": None,
                "frames_dequeued": None,
                "frames_pending": None,
                "frames_untokened": None,
                "early_dequeue_events": None,
                "frames_received": None,
                "heartbeats_accepted": None,
                "heartbeats_renewed": None,
                "subresults_accepted": None,
                "terminal_frames_accepted": None,
                "residency_count": None,
                "residency_sum_s": None,
                "residency_max_s": None,
                "residency_mean_s": None,
                "oldest_pending_age_s": None,
                "frames_deferred": None,
                "deferred_seconds_total": None,
                "age_since_claim_s": None,
                "claim_precision": None,
                "age_since_last_accepted_progress_s": None,
                "age_since_last_accepted_frame_s": None,
                "age_since_last_subresult_s": None,
            }
            logger.warning("[H1H2] stripe_rx %s",
                           json.dumps(record, default=str, sort_keys=True))
            return record
        pending = snap["pending"]
        record = {
            "event": "STRIPE_RX_SUMMARY",
            "status": OBS_OK,
            "run_id": run_id,
            "stripe_id": stripe_id,
            "worker_id": snap["worker_id"],
            "disposition": disposition,
            # [R1-B] ARRIVAL, separately from acceptance. `frames_enqueued > 0`
            # with `subresults_accepted == 0` is the coordinator-side backlog,
            # stated rather than inferred.
            "frames_enqueued": snap["frames_enqueued"],
            "frames_dequeued": snap["frames_dequeued"],
            "frames_pending": len(pending),
            "frames_untokened": snap["frames_untokened"],
            "early_dequeue_events": snap["early_dequeue_events"],
            "oldest_pending_age_s": (
                None if not pending else round(now - min(pending.values()), 3)),
            # [R1-D] acceptance, by class.
            "frames_received": snap["frames_received"],
            "heartbeats_accepted": snap["heartbeats_accepted"],
            "heartbeats_renewed": snap["heartbeats_renewed"],
            "subresults_accepted": snap["subresults_accepted"],
            "terminal_frames_accepted": snap["terminal_frames_accepted"],
            "residency_count": snap["residency_count"],
            "residency_sum_s": snap["residency_sum_s"],
            "residency_max_s": snap["residency_max_s"],
            "residency_mean_s": (
                None if not snap["residency_count"] or snap["residency_sum_s"] is None
                else round(snap["residency_sum_s"] / snap["residency_count"], 6)),
            "frames_deferred": snap["frames_deferred"],
            "deferred_seconds_total": snap["deferred_seconds_total"],
            "age_since_claim_s": (
                None if snap["claimed_at"] is None
                else round(now - snap["claimed_at"], 3)),
            "claim_precision": snap.get("claim_precision"),
            # [R2-2] KEEPS THE §7 D NAME, DRIVEN FROM THE RENEWING CLOCK.
            # `None` here with a live `age_since_last_accepted_frame_s` is a real
            # and important state: frames are being accepted and NONE of them is
            # renewing the lease.
            "age_since_last_accepted_progress_s": (
                None if snap["last_renewing_progress_at"] is None
                else round(now - snap["last_renewing_progress_at"], 3)),
            "age_since_last_accepted_frame_s": (
                None if snap["last_accepted_frame_at"] is None
                else round(now - snap["last_accepted_frame_at"], 3)),
            # [R1-D] the payload question, answerable on its own: a stripe kept
            # alive by heartbeats alone has a live progress age and NO subresult
            # age, and those are different states.
            "age_since_last_subresult_s": (
                None if snap["last_subresult_at"] is None
                else round(now - snap["last_subresult_at"], 3)),
        }
        logger.warning("[H1H2] stripe_rx %s",
                       json.dumps(record, default=str, sort_keys=True))
        return record

    def active_stripe_accounting(self, run_id: str) -> Dict[str, Any]:
        """[§D · R1-C] The stripes holding a live compute lease, built from the
        LEDGER (the authority on which stripes are claimed) joined to this
        coordinator's receive accounting — WITH AN EXPLICIT STATUS.

        ⚠ THE R1-C REPAIR, AND ALPHA'S OWN GATE WAS COMPLICIT IN THE DEFECT.
        The first revision caught the ledger exception and returned `[]`, so the
        tick computed `active_count = len([]) = 0` and published a count-shaped
        record asserting an empty fleet from a read that never completed. The
        gate that claimed to prove otherwise (`D3`) asserted `bad == []` — it
        checked the collapse instead of catching it. **That was the eleventh
        recorded instance of a check passing on a fact it does not verify, and
        it was inside the battery written to eliminate that class.**

            successful read, no active stripes -> OK          active_count = 0
            failed read                        -> UNAVAILABLE active_count = None

        NO UNAVAILABLE PATH MAY RENDER COUNT-SHAPED."""
        try:
            rows = [s for s in self.ledger.all_stripes(run_id)
                    if s["state"] == ST_CLAIMED]
        except Exception as exc:                                 # noqa: BLE001
            return {"status": OBS_UNAVAILABLE, "active_count": None,
                    "stripes": None,
                    "error": f"{type(exc).__name__}: {exc}"}
        # RECONCILE FIRST. A stripe claimed by the retry placement inside
        # `_handle_stripe_failure_locked` (NO-TOUCH, FAIR-3/2) never passes the
        # scheduler's return value, so it would otherwise appear here with a
        # null claim age forever — an instrument with a permanent blind spot on
        # exactly the retried stripes. It is adopted on first sighting and
        # LABELLED `reconciled`, so its age reads as the lower bound it is
        # rather than as a measurement it is not.
        for s in rows:
            if self.stripe_rx_snapshot(run_id, s["stripe_id"]) is None:
                self.note_stripe_claimed(run_id, s["stripe_id"],
                                         s["claimed_by"], precision="reconciled")
        now = time.monotonic()
        wall = time.time()
        out: List[Dict[str, Any]] = []
        for s in rows:
            snap = self.stripe_rx_snapshot(run_id, s["stripe_id"])
            lease = s["lease_expires_at"]
            out.append({
                "stripe_id": s["stripe_id"],
                "worker_id": s["claimed_by"],
                "attempt": s["current_attempt"],
                "age_since_claim_s": (
                    None if (snap is None or snap["claimed_at"] is None)
                    else round(now - snap["claimed_at"], 3)),
                "claim_precision": (None if snap is None
                                    else snap.get("claim_precision")),
                "age_since_last_accepted_progress_s": (
                    None if (snap is None
                             or snap["last_renewing_progress_at"] is None)
                    else round(now - snap["last_renewing_progress_at"], 3)),
                "age_since_last_accepted_frame_s": (
                    None if (snap is None
                             or snap["last_accepted_frame_at"] is None)
                    else round(now - snap["last_accepted_frame_at"], 3)),
                # The quantity that was invisibly decaying for five minutes in
                # attempt 6. Derived from the ledger's own durable field against
                # wall time, because that is the clock the expiry itself uses.
                "lease_remaining_s": (
                    None if lease is None else round(lease - wall, 3)),
                # [R1-B] arrival and acceptance, side by side, per tick. A row
                # whose `frames_enqueued` climbs while `subresults_accepted`
                # stays put IS the coordinator-side backlog, visible as it
                # happens rather than reconstructed afterwards.
                "frames_enqueued": (None if snap is None
                                    else snap["frames_enqueued"]),
                "frames_dequeued": (None if snap is None
                                    else snap["frames_dequeued"]),
                "frames_pending": (None if snap is None
                                   else len(snap["pending"])),
                "oldest_pending_age_s": (
                    None if (snap is None or not snap["pending"])
                    else round(now - min(snap["pending"].values()), 3)),
                "frames_received": (None if snap is None
                                    else snap["frames_received"]),
                # [R1-D] the classes kept apart.
                "heartbeats_accepted": (None if snap is None
                                        else snap["heartbeats_accepted"]),
                "subresults_accepted": (None if snap is None
                                        else snap["subresults_accepted"]),
                "age_since_last_subresult_s": (
                    None if (snap is None or snap["last_subresult_at"] is None)
                    else round(now - snap["last_subresult_at"], 3)),
                "frames_deferred": (None if snap is None
                                    else snap["frames_deferred"]),
                "residency_max_s": (None if snap is None
                                    else snap["residency_max_s"]),
            })
        out.sort(key=lambda r: r["stripe_id"])
        return {"status": OBS_OK, "active_count": len(out), "stripes": out,
                "error": None}

    def maybe_emit_active_stripe_accounting(
            self, run_id: str, *, stage_idx: Optional[int] = None,
            now: Optional[float] = None, force: bool = False) -> Optional[Dict[str, Any]]:
        """[§D] THE PERIODIC RECORD, ONE LINE PER TICK.

        §7's specification says "one line per active stripe"; this emits ONE
        record per tick carrying ALL active stripes as an array. That is the same
        information at a twenty-fifth of the line rate, and it keeps a 25-worker
        fleet inside the no-high-rate-noise bar instead of adding 2.5 lines/second
        for the whole run.

        Monotonic interval, so a clock step cannot suppress or duplicate a tick.
        Returns the record, or `None` if the interval has not elapsed.

        [R1-C] The status and the counts come STRAIGHT FROM the accounting call
        and are never recomputed here. `active_count` is not `len(...)` of
        anything: on an UNAVAILABLE read there is no list to take a length of,
        and computing one is precisely how a failed read became an empty
        fleet."""
        mono = time.monotonic() if now is None else float(now)
        if not force and self._active_acct_last is not None:
            if mono - self._active_acct_last < self.active_stripe_report_interval_s:
                return None
        self._active_acct_last = mono
        acct = self.active_stripe_accounting(run_id)
        record = {
            "event": "ACTIVE_STRIPES",
            "status": acct["status"],
            "run_id": run_id,
            "stage_idx": stage_idx,
            "active_count": acct["active_count"],
            "stripes": acct["stripes"],
            "error": acct.get("error"),
        }
        logger.warning("[H1H2] active_stripes %s",
                       json.dumps(record, default=str, sort_keys=True))
        return record

    # =====================================================================
    # [MP-1 DRAIN ATTRIBUTION] — READ-ONLY OBSERVATION OF THE SERVE LOOP
    #
    # Nothing below is read by any decision path. Every method accumulates or
    # reports; none of them touches the ledger, the matrix, the lease, the
    # scheduler or a queue. The attempt-7 forensic established WHAT happened
    # (45 frames enqueued, 0 dequeued, for 296 s) and could not establish WHY,
    # because the coordinator emits no record of how a serve-loop iteration
    # spends its time or of which connections a drain pass actually reaches.
    # =====================================================================
    def _phase_stack(self) -> list:
        """This thread's phase stack. Thread-local, so no lock: a stack is only
        ever pushed and popped by the thread that owns it, and sharing one
        across threads is the bug rather than the feature."""
        stack = getattr(self._phase_local, "stack", None)
        if stack is None:
            stack = []
            self._phase_local.stack = stack
        return stack

    def _charge_phase(self, name: str, inclusive: float,
                      exclusive: float) -> None:
        """THE ONE WRITER of `_phase_totals`, keyed `(thread_ident, phase)`.

        The thread NAME is stored beside the counters because a bare ident is
        an opaque integer in a log line, and a forensic reader has to be able to
        say "this pump time was the staging executor's, not the serve loop's"
        without correlating against anything."""
        try:
            tid = threading.get_ident()
            key = (tid, name)
            with self._phase_lock:
                slot = self._phase_totals.get(key)
                if slot is None:
                    slot = {"thread_id": tid,
                            "thread_name": threading.current_thread().name,
                            "phase": name, "inclusive_s": 0.0,
                            "exclusive_s": 0.0, "calls": 0}
                    self._phase_totals[key] = slot
                slot["inclusive_s"] += float(inclusive)
                slot["exclusive_s"] += float(exclusive)
                slot["calls"] += 1
        except Exception:                                        # noqa: BLE001
            pass

    def phase_charge(self, name: str) -> "PhaseCharge":
        """The instrumentation seam. `with self.phase_charge('staging'): ...`"""
        return PhaseCharge(self, name)

    def phase_exclusive_snapshot(
        self, names: Tuple[str, ...], thread_id: Optional[int] = None,
    ) -> Dict[str, float]:
        """The EXCLUSIVE cumulative seconds this thread has charged to each of
        `names`, in ONE lock acquisition.

        One acquisition, not one per name: the serve loop reads this twice per
        drained frame, and two independent reads of a two-name pair would be two
        transactions whose values could straddle a charge — the §2.28 sampler
        lesson (a sample is not a measurement if its parts come from different
        instants), applied before it can repeat here."""
        tid = threading.get_ident() if thread_id is None else thread_id
        try:
            with self._phase_lock:
                return {n: float((self._phase_totals.get((tid, n))
                                  or {}).get("exclusive_s", 0.0))
                        for n in names}
        except Exception:                                        # noqa: BLE001
            return {n: 0.0 for n in names}

    def phase_attribution(self) -> List[Dict[str, Any]]:
        """Every (thread, phase) charge, DETACHED, sorted for a stable record.

        [R3-1] `list(self._phase_totals.values())` alone is not a snapshot — the
        rows would come back as live dicts and the caller would serialize them
        while another thread was still adding to them."""
        try:
            with self._phase_lock:
                rows = [dict(v) for v in self._phase_totals.values()]
        except Exception as exc:                                 # noqa: BLE001
            return [{"status": OBS_UNAVAILABLE,
                     "error": f"{type(exc).__name__}: {exc}"}]
        for r in rows:
            r["status"] = OBS_OK
        rows.sort(key=lambda r: (r.get("phase") or "", r.get("thread_id") or 0))
        return rows

    # ----- per-connection drain service (the servicing-order evidence) -----
    def note_drain_service(self, connection_id: Optional[str],
                           worker_id: Optional[str], *, position: int,
                           pass_seq: int) -> None:
        """[MP-1 §B] ONE frame left `inbound` and was serviced by the drain.

        `position` is the frame's 1-based index WITHIN ITS DRAIN PASS. That is
        the field the late-index question turns on: `inbound` is one FIFO shared
        by every connection, so a connection that is only ever reached at high
        positions is a connection the pass runs out of budget before it gets to,
        and a connection whose positions are uniformly distributed is not being
        starved by ORDER at all — it is being starved by RATE. Those are
        different defects with different remedies, and no record the coordinator
        emitted before this one could tell them apart.

        AN UNRESOLVABLE CONNECTION IS A NAMED BUCKET, NEVER A DROPPED FRAME. A
        frame whose socket has already been popped from `conn_state` has no
        connection id; it is charged to `UNOBSERVED` so the per-connection
        counts still sum to the pass's frame count. A silently discarded frame
        would make the census under-report exactly during a disconnect, which is
        when it matters."""
        try:
            key = connection_id or RX_UNOBSERVED
            with self._drain_conn_lock:
                slot = self._drain_conn.get(key)
                if slot is None:
                    slot = {
                        "connection_id": key,
                        "resolved": bool(connection_id),
                        "worker_id": worker_id,
                        "first_pass": pass_seq,
                        "last_pass": None,
                        "frames_total": 0, "frames_window": 0,
                        "passes_total": 0, "passes_window": 0,
                        "position_sum": 0, "position_count": 0,
                        "position_min": None, "position_max": None,
                        "position_min_total": None,
                        "position_max_total": None,
                        "last_position": None,
                    }
                    self._drain_conn[key] = slot
                if worker_id is not None:
                    slot["worker_id"] = worker_id
                slot["frames_total"] += 1
                slot["frames_window"] += 1
                if slot["last_pass"] != pass_seq:
                    slot["passes_total"] += 1
                    slot["passes_window"] += 1
                    slot["last_pass"] = pass_seq
                p = int(position)
                slot["last_position"] = p
                slot["position_sum"] += p
                slot["position_count"] += 1
                for lo, hi in (("position_min", "position_max"),
                               ("position_min_total", "position_max_total")):
                    if slot[lo] is None or p < slot[lo]:
                        slot[lo] = p
                    if slot[hi] is None or p > slot[hi]:
                        slot[hi] = p
        except Exception:                                        # noqa: BLE001
            pass

    def note_drain_frame_class(self, message_type: Optional[str], *,
                               stripe_id: Optional[str]) -> None:
        """[MP-1] THE DRAIN'S MESSAGE-CLASS CENSUS — the instrument that closes
        (or explicitly re-opens) `heartbeats_accepted = 0` run-wide.

        WHY IT IS NOT ALREADY ANSWERABLE. Every existing heartbeat counter is
        keyed by STRIPE, and a heartbeat reaches a stripe's counters only if it
        carries a `current_stripe_id`:

          * `frame_stripe_id()` returns the heartbeat's `current_stripe_id`, so
            an EMPTY one makes `note_stripe_frame_enqueued` return before it
            counts anything;
          * `note_stripe_frame_dequeued` returns on the same condition;
          * `_serve_dispatch`'s heartbeat branch guards its accounting with
            `if _hb_stripe:`.

        A HEARTBEAT WITH NO STRIPE ID IS THEREFORE INVISIBLE TO THE ENTIRE H1/H2
        INVENTORY — arrival, dequeue and acceptance alike — and reads exactly
        like a heartbeat that was never sent. That is the third instance in this
        arc of an absence and a zero being indistinguishable, and it is why the
        attempt-7 forensic could state the zero and not explain it.

        This census is taken at DEQUEUE, keyed only by message class, so it is
        independent of stripe identity by construction. The three candidate
        readings it separates:

          heartbeat == 0 at the drain          -> heartbeats never reached the
                                                  drain: the SAME starvation,
                                                  no second defect
          heartbeat > 0, all without a stripe  -> a SECOND, independent
                                                  measurement defect, unrelated
                                                  to the drain
          heartbeat > 0 with stripe ids, and
          `heartbeats_accepted` still 0        -> the identity fence in
                                                  `_serve_dispatch` dropped
                                                  them (it logs a WARNING per
                                                  drop, so the count is already
                                                  recoverable from the log)

        Counts only. It reads nothing, decides nothing and is not consulted by
        the heartbeat path it observes."""
        try:
            mt = message_type or "unknown"
            keys = [mt]
            if mt == "heartbeat":
                keys.append("heartbeat_with_stripe" if stripe_id
                            else "heartbeat_without_stripe")
            with self._drain_conn_lock:
                for k in keys:
                    self._drain_class_total[k] = (
                        self._drain_class_total.get(k, 0) + 1)
                    self._drain_class_window[k] = (
                        self._drain_class_window.get(k, 0) + 1)
        except Exception:                                        # noqa: BLE001
            pass

    def drain_frame_class_census(self, *, window: bool = True) -> Dict[str, Any]:
        """A DETACHED copy of the class census. `window=True` returns the
        window-scoped counts (reset by `reset_drain_service_window`), `False`
        the run totals."""
        try:
            with self._drain_conn_lock:
                counts = dict(self._drain_class_window if window
                              else self._drain_class_total)
        except Exception as exc:                                 # noqa: BLE001
            return {"status": OBS_UNAVAILABLE, "counts": None,
                    "error": f"{type(exc).__name__}: {exc}"}
        return {"status": OBS_OK, "counts": counts, "error": None}

    def next_drain_pass(self) -> int:
        """The monotonically increasing drain-pass ordinal. Serve-thread only."""
        self._drain_pass_seq += 1
        return self._drain_pass_seq

    def drain_service_census(
        self, live_connection_ids: Optional[List[str]] = None, *,
        window: bool = True,
    ) -> Dict[str, Any]:
        """[MP-1 §B] THE CENSUS, AND ITS ZEROES ARE MEASURED ZEROES.

        The whole content of the late-index finding is a claim of the form
        *"connection X was never serviced"*, and an instrument that reports only
        the connections it saw can never state that — the claim would rest on an
        ABSENCE, which is the class this arc has sixteen recorded instances of.
        The census is therefore built from the LIVE CONNECTION SET and not from
        the service registry: a live connection with no service record emits a
        row with `frames_window = 0`, status `OK`. That zero is a measurement.

        THE THREE-VALUED CONTRACT (§2.10's vocabulary, this instrument's copy):

            OK              this connection was enumerated and its counters are
                            measurements — INCLUDING when they are zero
            UNAVAILABLE     the live set could not be read; `live_count` is
                            `None`, never 0, and rows carry `live = None`
            NO_OBSERVATION  frames were serviced whose connection identity could
                            not be resolved at all (the `UNOBSERVED` bucket)

        Positions on a never-serviced connection are `None`, not 0: position 0
        would read as "serviced first in the pass", the exact inverse of the
        truth."""
        status = OBS_OK if live_connection_ids is not None else OBS_UNAVAILABLE
        live = (None if live_connection_ids is None
                else list(dict.fromkeys(live_connection_ids)))
        try:
            with self._drain_conn_lock:
                observed = {k: dict(v) for k, v in self._drain_conn.items()}
        except Exception as exc:                                 # noqa: BLE001
            return {"status": OBS_UNAVAILABLE, "live_count": None,
                    "serviced_count": None, "unserviced_count": None,
                    "connections": None,
                    "error": f"{type(exc).__name__}: {exc}"}
        rows: List[Dict[str, Any]] = []
        for cid in (live or []):
            slot = observed.pop(cid, None)
            rows.append(self._census_row(cid, slot, live=True, window=window))
        # Rows for connections the registry knows about but the live set no
        # longer holds. They are kept and LABELLED `live=False` rather than
        # dropped: a connection that was serviced and then disconnected is part
        # of the pass history the window is describing.
        for cid, slot in observed.items():
            rows.append(self._census_row(
                cid, slot, live=(None if live is None else False),
                window=window))
        rows.sort(key=lambda r: r["connection_id"])
        serviced = sum(1 for r in rows
                       if (r["frames_window"] if window else r["frames_total"]))
        return {
            "status": status,
            "live_count": (None if live is None else len(live)),
            "serviced_count": serviced,
            "unserviced_count": (None if live is None
                                 else max(0, len(live) - serviced)),
            "connections": rows,
            "error": None,
        }

    @staticmethod
    def _census_row(connection_id: str, slot: Optional[Dict[str, Any]], *,
                    live: Optional[bool], window: bool) -> Dict[str, Any]:
        if slot is None:
            # ENUMERATED, NEVER SERVICED. This is the row the late-index claim
            # is made of, and it is an observation with zeroes — not a silence.
            return {"connection_id": connection_id, "status": OBS_OK,
                    "live": live, "worker_id": None,
                    "frames_window": 0, "frames_total": 0,
                    "passes_window": 0, "passes_total": 0,
                    "position_min": None, "position_max": None,
                    "position_mean": None, "last_position": None,
                    "last_pass": None}
        n = slot["position_count"]
        return {
            "connection_id": connection_id,
            "status": (OBS_OK if slot.get("resolved", True)
                       else OBS_NO_OBSERVATION),
            "live": live,
            "worker_id": slot["worker_id"],
            "frames_window": slot["frames_window"],
            "frames_total": slot["frames_total"],
            "passes_window": slot["passes_window"],
            "passes_total": slot["passes_total"],
            "position_min": (slot["position_min"] if window
                             else slot["position_min_total"]),
            "position_max": (slot["position_max"] if window
                             else slot["position_max_total"]),
            "position_mean": (None if not n
                              else round(slot["position_sum"] / n, 3)),
            "last_position": slot["last_position"],
            "last_pass": slot["last_pass"],
        }

    def reset_drain_service_window(self) -> None:
        """Zero the window-scoped counters. Called by the window emitter AFTER
        the census has been built, never before — otherwise the record would
        describe a window it had already erased."""
        try:
            with self._drain_conn_lock:
                for slot in self._drain_conn.values():
                    slot["frames_window"] = 0
                    slot["passes_window"] = 0
                    slot["position_sum"] = 0
                    slot["position_count"] = 0
                    slot["position_min"] = None
                    slot["position_max"] = None
                self._drain_class_window = {}
        except Exception:                                        # noqa: BLE001
            pass

    def maybe_emit_serve_loop_window(
        self, run_id: str, timing: Optional["ServeLoopTiming"], *,
        stage_idx: Optional[int] = None,
        live_connection_ids: Optional[List[str]] = None,
        inbound_qsize: Optional[int] = None,
        now: Optional[float] = None, force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """[MP-1] THE PERIODIC ATTRIBUTION RECORD — one line per window.

        Rate-limited on a MONOTONIC interval, exactly like the active-stripe
        tick, so a clock step cannot suppress or duplicate a window and the
        serve loop's iteration rate (12,300 iterations in one attempt-5 stage)
        cannot turn this into a flood. At 25 connections this is ONE record per
        10 s carrying ~25 rows: inside §15's no-high-rate-noise bar, and the
        only shape in which a BUILD-UP is visible at all.

        MUST NEVER RAISE — same standing guard as the two summaries. An
        instrument that can kill a trial is worse than no instrument."""
        try:
            mono = time.monotonic() if now is None else float(now)
            if not force and self._serve_window_last is not None:
                if (mono - self._serve_window_last
                        < self.serve_loop_window_interval_s):
                    return None
            elapsed = (None if self._serve_window_last is None
                       else mono - self._serve_window_last)
            self._serve_window_last = mono
            win = timing.take_window() if timing is not None else {}
            census = self.drain_service_census(live_connection_ids)
            classes = self.drain_frame_class_census(window=True)
            classes_run = self.drain_frame_class_census(window=False)
            self.reset_drain_service_window()
            with self._bp_lock:
                jobs = int(self._bp["staging_jobs_completed"])
                qhw = int(self._bp["inbound_qsize_high_water"])
            jobs_delta = (None if self._serve_window_staging_jobs is None
                          else jobs - self._serve_window_staging_jobs)
            self._serve_window_staging_jobs = jobs
            record = {
                "event": "SERVE_LOOP_WINDOW",
                "run_id": run_id,
                "stage_idx": stage_idx,
                # `None` on the FIRST window: there is no previous mark to
                # measure from, and a fabricated 0.0 would make every rate in
                # the first record infinite.
                "window_seconds": (None if elapsed is None
                                   else round(elapsed, 3)),
                "iterations": win.get("iterations"),
                "phases": {k: round(v, 6)
                           for k, v in (win.get("segments") or {}).items()},
                "phase_max": {k: round(v, 6)
                              for k, v in (win.get("segment_max")
                                           or {}).items()},
                "remainder": {k: round(v, 6)
                              for k, v in (win.get("remainder") or {}).items()},
                "remainder_max": {k: round(v, 6) for k, v
                                  in (win.get("remainder_max") or {}).items()},
                "drain": {
                    "passes": win.get("drain_passes"),
                    "frames": win.get("drain_frames"),
                    "passes_partial": win.get("drain_passes_partial"),
                    "conns_serviced_max": win.get("drain_pass_conns_max"),
                    "conns_serviced_min": win.get("drain_pass_conns_min"),
                    "conns_live_max": win.get("drain_pass_live_max"),
                    "stop": win.get("drain_stop"),
                },
                "connections": census,
                # [MP-1] the message-class census, WINDOW and RUN side by side.
                # The run total is carried on every record deliberately: a
                # forensic reader who has one window line must be able to answer
                # "did any heartbeat reach the drain at ANY point in this run"
                # without holding every earlier line.
                "frame_classes": classes,
                "frame_classes_run": classes_run,
                "staging_jobs_delta": jobs_delta,
                "staging_jobs_total": jobs,
                "inbound_qsize": inbound_qsize,
                "inbound_qsize_high_water": qhw,
                "phase_attribution": self.phase_attribution(),
            }
            logger.warning("[S172-SL] window %s",
                           json.dumps(record, default=str, sort_keys=True))
            return record
        except Exception:                                        # noqa: BLE001
            logger.exception(
                "[S172-SL] the serve-loop attribution window could not be "
                "emitted for run %s; this is instrumentation only and the "
                "trial's own state is unchanged", run_id)
            return None

    # ----- [ATTEMPT-6 §8.2] inbound saturation: ONE accumulator, one writer ----
    def next_connection_id(self, run_id: Optional[str] = None) -> str:
        """[binding detail 1] A genuinely RUN-SCOPED correlation token, assigned
        when a connection is accepted.

        Deliberately NOT `rawsock.fileno()` and NOT `id(rawsock)`. Both are reused
        during a long process, and correlation across `READER_EXIT`,
        `CONNECTION_CLOSE_INTENT` and `WORKER_DISCONNECTED` is the whole point of
        the §8.3.2d evidence model — a reused identity destroys it silently, which
        is the failure mode this design exists to remove rather than reproduce in
        a new field."""
        with self._conn_seq_lock:
            self._conn_seq += 1
            seq = self._conn_seq
        return f"{run_id or 'run'}:conn{seq}"

    def charge_inbound_saturation(self, state: Optional["ConnState"],
                                  seconds: float, *, kind: str,
                                  conn: Any = None) -> float:
        """THE ONE WRITER of `ConnState.inbound_saturation_spent_s`, and the ONE
        charging seam for `S` (§8.2.4a).

        `S` measures exactly one thing: HOW LONG THIS CONNECTION HAS BEEN UNABLE
        TO HAND WORK TO A FULL BOUNDED `inbound`. The test that classifies any
        future waiter is *did this wait happen because a bounded queue refused the
        item?* Only `inbound` is bounded — the admission channel is a
        `SimpleQueue` and cannot refuse — so nothing downstream of a successful
        `admission.put` is ingress saturation BY CONSTRUCTION. The staging pause,
        the pre-decode credit barrier, the REGISTER disposition fence,
        admission-queue residence and registration ledger time are therefore all
        EXCLUDED: charging a SERVICE delay to an INGRESS budget would manufacture
        an `inbound_saturation_timeout` on a coordinator whose `inbound` was never
        full, inverting the very classification the terminal exists to establish.

        `seconds` IS MEASURED MONOTONIC ELAPSED WAIT, not the configured quantum
        (binding detail 3): a scheduler-delayed `put` really does wait longer than
        its timeout argument, and a budget accounted in nominal quanta would
        under-count exactly when the coordinator is most loaded.

        MONOTONICALLY NON-DECREASING. A successful delivery neither resets nor
        reduces the accumulator — `S` is cumulative, not per-episode, and "the
        last put succeeded" is not evidence that ingress has recovered. There is
        exactly one creation site (`ConnState.__init__`, at 0.0) and exactly one
        assignment site (here)."""
        charged = max(0.0, float(seconds))
        spent = charged
        if state is not None:
            with state.lock:
                state.inbound_saturation_spent_s = (
                    state.inbound_saturation_spent_s + charged)
                spent = state.inbound_saturation_spent_s
        with self._bp_lock:
            self._bp["inbound_saturation_seconds_total"] += charged
            self._bp["inbound_saturation_events"] += 1
        # TRANSITION-ONLY at WARNING, exactly as Defect A §15 emits session
        # events: the FIRST charge on a connection is the fact an operator needs
        # ("this connection has begun waiting on a full ingress queue"), and at a
        # 0.25 s quantum against a 180 s budget a per-charge warning would be up
        # to ~720 lines per connection — the high-rate noise the `[S172-BP]`/
        # `[S172-SL]` idiom exists to avoid. `spent == charged` IS the first
        # charge, derived from the accumulator rather than from a new flag. Every
        # subsequent charge is still recorded, at DEBUG and in the two counters.
        record = {
            "event": "INBOUND_SATURATION",
            "kind": kind,
            "connection_id": (state.connection_id if state is not None
                              else RX_UNOBSERVED),
            "charged_s": round(charged, 6),
            "spent_s": round(spent, 6),
        }
        if spent == charged:
            logger.warning("[S172-BP] inbound_saturation_begin %s",
                           json.dumps(record, default=str, sort_keys=True))
        else:
            logger.debug("[S172-BP] inbound_saturation %s",
                         json.dumps(record, default=str, sort_keys=True))
        return spent

    def inbound_saturation_budget_s(self, configured: Optional[float] = None) -> float:
        """`S`, validated POSITIVE FINITE in the same shape as
        `worker_admission_timeout`. `serve_trial` resolves it once at entry and
        stores it; a bare-API caller (a gate, a direct reader) gets the derived
        default."""
        raw = (self._inbound_saturation_budget_s if configured is None
               else configured)
        if raw is None:
            raw = DEFAULT_INBOUND_SATURATION_BUDGET_SECONDS
        budget = float(raw)
        if not (budget > 0.0 and math.isfinite(budget)):
            raise ValueError(
                "inbound_saturation_budget_seconds must be a POSITIVE FINITE "
                f"number of seconds (got {raw!r})")
        return budget

    def inbound_saturation_terminal_reason(self, event: Dict[str, Any]) -> str:
        """The §8.2.1 terminal reason string. Leads with the ROOT CAUSE in the
        Part-B convention `staging_capacity_timeout_reason` already uses, and
        names the blocked SITE — a reader blocked delivering a result, a reader
        blocked delivering its own reasoned EOF, and a bare terminal that names
        neither are three different diagnostics."""
        return (
            f"coordinator_inbound_saturation_timeout: local ingress did not "
            f"drain within {event.get('budget_s')}s; blocked_site="
            f"{event.get('where')}; connection_id={event.get('connection_id')}; "
            f"worker_id={event.get('worker_id')}; "
            f"spent={event.get('spent_s')}s; "
            f"inbound_qsize={event.get('inbound_qsize')}/"
            f"{event.get('inbound_maxsize')}; "
            f"reader_exit_reason={event.get('reader_exit_reason')}")

    def raise_infrastructure_terminal(
        self, emergency, terminal_class: str, *, where: str,
        state: Optional["ConnState"] = None, spent: Optional[float] = None,
        exit_record: Optional["ReaderExit"] = None, budget_s: Optional[float] = None,
        worker_id: Optional[str] = None, inbound=None,
    ) -> Dict[str, Any]:
        """[§8.2.3] Request a TRIAL-LEVEL infrastructure terminal from a reader
        thread, over the emergency control channel.

        The channel is a `queue.SimpleQueue`: `put` is unbounded and NEVER BLOCKS,
        so there is no `Full` to handle and no second saturation to reason about.
        This is deliberately not "a bounded queue that cannot be full for a
        legitimate reason" — that argument was withdrawn once already and is not
        re-used; the structure simply has no full state, and CARD-1/2/3 bound how
        many events can ever exist:

          CARD-1  each emit site is immediately followed by `return` from the
                  reader's exit path -> AT MOST ONE EVENT PER READER THREAD;
          CARD-2  reader threads are 1:1 with accepted connections;
          CARD-3  the serve loop consumes the channel first and the FIRST event
                  fail-closes the trial, so at most ONE event is ever acted on.

        THIS METHOD DOES NOT TERMINATE ANYTHING ITSELF. It touches no ledger
        state, calls no matrix path and calls no `fail_trial` — the reader rule
        ("it touches NO ledger state; all dispatch stays single-threaded on the
        serve loop") is preserved exactly. The serve loop is what fail-closes."""
        event = {
            "event": "EMERGENCY_TERMINAL_REQUEST",
            "terminal_class": terminal_class,
            "where": where,
            "connection_id": (state.connection_id if state is not None
                              else RX_UNOBSERVED),
            "worker_id": worker_id if worker_id is not None else RX_UNOBSERVED,
            "spent_s": (None if spent is None else round(float(spent), 6)),
            "budget_s": budget_s,
            "at": time.time(),
            "inbound_qsize": (None if inbound is None else inbound.qsize()),
            "inbound_maxsize": (None if inbound is None
                                else getattr(inbound, "maxsize", None)),
            "reader_exit_reason": (None if exit_record is None
                                   else exit_record.reason),
            "reader_exit": (None if exit_record is None
                            else exit_record.as_fields()),
        }
        with self._bp_lock:
            self._bp["emergency_events_total"] += 1
        logger.error("[MINER-SESSION] EMERGENCY_TERMINAL_REQUEST %s",
                     json.dumps(event, default=str, sort_keys=True))
        if emergency is not None:
            emergency.put(event)
        return event

    def staging_backpressure_metrics(self, now: Optional[float] = None) -> Dict[str, Any]:
        now = time.time() if now is None else now
        with self._bp_lock:
            out = dict(self._bp)
        started = out.pop("trial_started_at", None)
        elapsed = max(1e-9, now - started) if started else None
        out["elapsed_seconds"] = elapsed
        out["staging_jobs_per_sec"] = (
            out["staging_jobs_completed"] / elapsed if elapsed else None)
        out["derived_bound"] = self._derived_deferred_bound
        # [ALPHA REVIEW FIX, amendment round] THE TERMINAL SUMMARY MUST NEVER
        # RAISE. `staging_deferred_bound()` falls back to the on-demand derivation
        # when no stage bound was installed — and the one production path where
        # that is true at trial-terminal time is precisely an F5 sizing failure,
        # where the SAME malformed cap record that failed stage setup would now
        # raise HERE and mask the honest `coordinator_staging_sizing` termination
        # (the F3 disease, relocated to the reporting layer). Reporting degrades;
        # it never overwrites the terminal truth.
        try:
            out["bound_in_force"] = self.staging_deferred_bound()
        except Exception as _bound_exc:  # noqa: BLE001
            out["bound_in_force"] = None
            out["bound_in_force_error"] = (
                f"{type(_bound_exc).__name__}: {_bound_exc}")
        out["derived_bound_detail"] = dict(self._derived_bound_detail)
        out["deferred_now"] = len(self._deferred)
        out["paused_now"] = self.paused_connection_count()
        # [S172-BP AMENDMENT F3] the TRIGGERING evidence, not the live registry —
        # the same snapshot the terminal reason is built from.
        snap = self.capacity_timeout_snapshot()
        out["capacity_timeout_snapshot"] = snap
        out["paused_at_capacity_timeout"] = (
            int(snap["paused_count"]) if snap else 0)
        out["capacity_timeout_worker_ids"] = (
            list(snap["worker_ids"]) if snap else [])
        # [S172-BP AMENDMENT F1/F2] credit + grace occupancy
        out["resume_credits_outstanding"] = self.resume_credits_outstanding()
        # [S172-BP AMENDMENT F1-R §8.4] WHO holds the undisposed reservation and
        # for how long. The credit now spans reader -> serve-loop disposition, so
        # "outstanding" alone can no longer distinguish a healthy in-flight handoff
        # from a wedged one; both are None while it is clear.
        _credit_worker, _credit_age = self.resume_credit_state(now)
        out["resume_credit_holder_worker"] = _credit_worker
        out["resume_credit_age_s"] = _credit_age
        # [S172-BP AMENDMENT F1-R2a §7.5] WHICH reservation, not just whether one
        # exists — the token that the grant log, the clear log and the delivered
        # envelope all carry, so a wedged handoff is traceable to one grant.
        out["resume_credit_id"] = self.resume_credit_id()
        out["capacity_resume_grace_now"] = len(self.capacity_resume_grace(now))
        return out

    def log_staging_backpressure_summary(
        self, run_id: str, now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """The trial-terminal summary line (§4). One structured, grep-stable
        `[S172-BP] summary` record carrying every required series.

        [FIELD-6 OBSERVABILITY REPAIR] THE DICT<->LINE MAPPING FOR THE TWO R-1
        FALSIFIER FIELDS: the returned dict carries the raw value — an `int`
        when a pump pass was observed, JSON-safe `None` when none was — while
        the LOG LINE carries the integer or the literal string `UNOBSERVED`
        (the `staging_jobs_per_sec=n/a` precedent for non-numeric emission in
        this same record). The line is the artifact a production run persists;
        the dict rides the in-memory result only, which is exactly why Gate-12
        attempt 9 left both fields unobserved."""
        m = self.staging_backpressure_metrics(now)
        logger.info(
            "[S172-BP] summary run=%s inbound_qsize_high_water=%d "
            "deferred_high_water=%d derived_bound=%s bound_in_force=%s "
            "paused_high_water=%d pause_events=%d pause_seconds_total=%.3f "
            "pause_seconds_max=%.3f staging_jobs_completed=%d "
            "staging_jobs_per_sec=%s capacity_timeout_terminations=%d "
            "capacity_invariant_terminations=%d "
            "inbound_saturation_seconds_total=%.3f inbound_saturation_events=%d "
            "emergency_events_total=%d emergency_events_acted_on=%d "
            "admission_queue_high_water=%d admission_dispositions_total=%d "
            "admission_dispositions_max_per_iteration=%d "
            "deferred_distinct_attempts_high_water=%s "
            "pump_liveness_probes_high_water=%s",
            run_id, m["inbound_qsize_high_water"], m["deferred_high_water"],
            m["derived_bound"], m["bound_in_force"], m["paused_high_water"],
            m["pause_events"], m["pause_seconds_total"], m["pause_seconds_max"],
            m["staging_jobs_completed"],
            ("%.3f" % m["staging_jobs_per_sec"]) if m["staging_jobs_per_sec"]
            is not None else "n/a",
            m["capacity_timeout_terminations"],
            m["capacity_invariant_terminations"],
            # [ATTEMPT-6] additive series, same grep-stable line.
            m["inbound_saturation_seconds_total"],
            m["inbound_saturation_events"],
            m["emergency_events_total"], m["emergency_events_acted_on"],
            m["admission_queue_high_water"], m["admission_dispositions_total"],
            m["admission_dispositions_max_per_iteration"],
            # [FIELD-6 OBSERVABILITY REPAIR] additive, at the END of the same
            # grep-stable line — the `[ATTEMPT-6] additive series` precedent
            # directly above. `UNOBSERVED` is emitted for the `None` sentinel;
            # an integer (including a legitimate observed 0) is emitted as
            # itself. `deferred_high_water=` does NOT match
            # `deferred_distinct_attempts_high_water=`, so every existing grep
            # over this line keeps its meaning.
            ("UNOBSERVED"
             if m["deferred_distinct_attempts_high_water"] is None
             else m["deferred_distinct_attempts_high_water"]),
            ("UNOBSERVED"
             if m["pump_liveness_probes_high_water"] is None
             else m["pump_liveness_probes_high_water"]))
        return m

    def log_serve_loop_timing_summary(
        self, run_id: str, timing: Optional["ServeLoopTiming"],
    ) -> Optional[Dict[str, Any]]:
        """[F1 LEASE-ORIGIN REPAIR] The trial-terminal serve-loop timing record —
        ONE structured, grep-stable `[S172-SL] summary` line, emitted for every
        terminal state exactly like `[S172-BP] summary`.

        `_max` is the number that matters: a 4.5-minute stall shows up as one
        outlier iteration, and a mean over ~4,300 iterations would erase it.
        `loop_now_age_max` is the age of the iteration's shared clock at the
        scheduling pass — the direct measurement of what made attempt 4's leases
        stale, kept live after the repair so a recurrence of the DELAY is still
        visible even though it can no longer corrupt a lease. [R1.3] It is
        measured monotonically inside `ServeLoopTiming`; `loop_now_age_at` is the
        wall-clock LABEL for the same instant and is never arithmetic.
        `unattributed` is the loop time inside no named segment — [R1.2] a
        residual over the NON-OVERLAPPING top-level segments, with nested `msg`
        (timed inside `drain`) excluded from the subtraction so dispatch time is
        not charged twice. [R1.1] `iteration` includes the TERMINAL iteration,
        closed in `serve_trial`'s `finally` before this record is built; without
        that, an iteration that ends the trial is invisible here.

        MUST NEVER RAISE (§4 Alpha guard, Beta-approved for the back-pressure
        summary): this runs on the terminal path of every trial, including failing
        ones, and an instrument that masks a primary terminal reason with its own
        traceback is a defect of exactly the kind the F2 work removed."""
        if timing is None:
            return None
        try:
            m = timing.metrics()
            logger.info(
                "[S172-SL] summary run=%s loop_seconds=%.3f iterations=%d "
                "iteration_max=%.3f iteration_max_at=%s loop_now_age_max=%.3f "
                "loop_now_age_at=%s accept_max=%.3f drain_max=%.3f msg_max=%.3f "
                "deadline_max=%.3f stage_setup_max=%.3f schedule_max=%.3f "
                "dispatch_max=%.3f expiry_max=%.3f advance_max=%.3f "
                "drain_total=%.3f msg_total=%.3f schedule_total=%.3f "
                "dispatch_total=%.3f expiry_total=%.3f advance_total=%.3f "
                "unattributed_total=%.3f exit_seconds=%s "
                "admission_max=%.3f admission_total=%.3f "
                "control_block_max=%.3f control_block_at=%s "
                "drain_stop_empty=%d drain_stop_deadline=%d "
                "drain_stop_count_guard=%d drain_deadline_hits=%d "
                "slow_msg_events=%d slow_control_events=%d "
                "admission_dispositions_max_per_iteration=%d "
                "staging_total=%.3f staging_max=%.3f pump_total=%.3f "
                "pump_max=%.3f loop_remainder_total=%.3f "
                "loop_remainder_max=%.3f drain_remainder_total=%.3f "
                "msg_remainder_total=%.3f remainder_negative_loop=%d "
                "remainder_negative_drain=%d remainder_negative_msg=%d "
                "drain_passes=%d drain_frames_total=%d "
                "drain_pass_frames_max=%d drain_pass_conns_max=%d "
                "drain_pass_conns_min=%s drain_pass_live_max=%d "
                "drain_passes_partial=%d drain_seconds_per_frame=%s "
                "msg_seconds_per_frame=%s",
                run_id, m["loop_seconds"], m["iterations"],
                m["iteration_max"],
                ("%.3f" % m["max_iteration_at"])
                if m["max_iteration_at"] is not None else "n/a",
                m["loop_now_age_max"],
                ("%.3f" % m["loop_now_age_at"])
                if m["loop_now_age_at"] is not None else "n/a",
                m["accept_max"], m["drain_max"], m["msg_max"], m["deadline_max"],
                m["stage_setup_max"], m["schedule_max"], m["dispatch_max"],
                m["expiry_max"], m["advance_max"],
                m["drain_total"], m["msg_total"], m["schedule_total"],
                m["dispatch_total"], m["expiry_total"], m["advance_total"],
                m["unattributed_total"],
                ("%.3f" % m["exit_seconds"])
                if m["exit_seconds"] is not None else "n/a",
                # [ATTEMPT-6 §8.5.2 / M-4] additive series on the same line.
                m["admission_max"], m["admission_total"],
                m["control_block_max"],
                ("%.3f" % m["control_block_at"])
                if m["control_block_at"] is not None else "n/a",
                m["drain_stop_empty"], m["drain_stop_deadline"],
                m["drain_stop_count_guard"], m["drain_deadline_hits"],
                m["slow_msg_events"], m["slow_control_events"],
                m["admission_dispositions_max_per_iteration"],
                # [MP-1] additive series, same grep-stable line, appended at the
                # end exactly as the attempt-6 series was — the certified
                # parsers read by field name and are unaffected.
                m["staging_total"], m["staging_max"],
                m["pump_total"], m["pump_max"],
                m["loop_remainder_total"], m["loop_remainder_max"],
                m["drain_remainder_total"], m["msg_remainder_total"],
                m["remainder_negative_loop"], m["remainder_negative_drain"],
                m["remainder_negative_msg"],
                m["drain_passes"], m["drain_frames_total"],
                m["drain_pass_frames_max"], m["drain_pass_conns_max"],
                ("%d" % m["drain_pass_conns_min"])
                if m["drain_pass_conns_min"] is not None else "n/a",
                m["drain_pass_live_max"], m["drain_passes_partial"],
                ("%.6f" % m["drain_seconds_per_frame"])
                if m["drain_seconds_per_frame"] is not None else "n/a",
                ("%.6f" % m["msg_seconds_per_frame"])
                if m["msg_seconds_per_frame"] is not None else "n/a")
            # [MP-1] THE WORST ITERATION'S PROFILE, as its own structured
            # record. It does not go on the summary line because it is a MAP,
            # and flattening a map into a `k=v` line is how a reader ends up
            # adding nine maxima that came from nine different iterations.
            logger.warning(
                "[S172-SL] iteration_profile %s",
                json.dumps({
                    "event": "SERVE_LOOP_ITERATION_PROFILE",
                    "run_id": run_id,
                    "iteration_max": round(m["iteration_max"], 6),
                    "iteration_max_at": m["max_iteration_at"],
                    "parts": {k: round(v, 6)
                              for k, v in m["iteration_max_parts"].items()},
                    "remainder_max": {
                        lvl: round(m[f"{lvl}_remainder_max"], 6)
                        for lvl in ("loop", "drain", "msg")},
                    "remainder_max_at": {
                        lvl: m[f"{lvl}_remainder_max_at"]
                        for lvl in ("loop", "drain", "msg")},
                    "phase_attribution": self.phase_attribution(),
                    "frame_classes_run": self.drain_frame_class_census(
                        window=False),
                }, default=str, sort_keys=True))
            return m
        except Exception:                                        # noqa: BLE001
            logger.exception(
                "[S172-SL] serve-loop timing summary could not be emitted for run "
                "%s; this is instrumentation only and the trial's own terminal "
                "reason stands unchanged", run_id)
            return None

    def _defer_locked(self, entry) -> bool:
        """Defect 1c (C4): bounded add to `_deferred` — both a COUNT cap and a
        retained-BYTES cap (staging_high_water_bytes). Returns False if adding
        would exceed either bound.

        [S172-BP §2] The COUNT cap is now the DERIVED bound
        (`staging_deferred_bound()`), not the deleted constant 64. With a bound of
        (conservative burst + margin) and the §1 reader pause holding traffic on
        the wire, a False return is MATHEMATICALLY UNREACHABLE — §1.6 treats it as
        a sizing INVARIANT violation, never as a matrix event.
        [S172-BP AMENDMENT F5, Beta item-3 ratification detail] A refusal records
        WHICH bound tripped in `_last_defer_refusal`, because the §1.6 invariant
        reason must distinguish the three cases — a derived-count trip is a SIZING
        defect, an operator-override-count trip is an OPERATOR decision that
        re-armed the condition, and a retained-bytes trip is a RAM ceiling that
        the count derivation does not govern at all. Written under the caller's
        `_admission_lock`, read by `enqueue_staging` on the same thread.
        Caller MUST hold _admission_lock."""
        max_count = self.staging_deferred_bound()
        max_bytes = int(self.config.staging_high_water_bytes)
        add_bytes = self._entry_bytes(entry)
        if len(self._deferred) + 1 > max_count:
            self._last_defer_refusal = (
                "operator_override_count_bound"
                if getattr(self.config, "staging_deferred_max", None) is not None
                else "derived_count_bound")
            return False
        if self._deferred_retained_bytes() + add_bytes > max_bytes:
            self._last_defer_refusal = "retained_bytes_high_water"
            return False
        self._last_defer_refusal = None
        self._deferred.append(entry)
        with self._bp_lock:
            self._bp["deferred_high_water"] = max(
                self._bp["deferred_high_water"], len(self._deferred))
        return True

    def _release_admission(self, run_id, stripe_id, attempt) -> None:
        """De-commit one attempt's admission budget (attempt failed/cleaned/
        superseded) and pump any deferred sub-stripes now that capacity may fit.
        [S172-BP §1.2] `_pump_deferred` is now the capacity-release point, so this
        resumes paused readers too — with this method left byte-identical."""
        with self._admission_lock:
            self._admitted.pop((run_id, stripe_id, attempt), None)
        self._pump_deferred()

    # ----- async staging (Defect 4: OFF the dispatch loop) ------------------
    def enqueue_staging(self, kind, wconn, run_id, stripe_id, attempt, sub_index,
                        msg, eligible_provider):
        """Admit + submit a staging job so fetch/verify/rename (and inline
        write+fsync) never run on the socket dispatch loop.

        Defect 1a (C4): this is NONBLOCKING on the dispatch thread. Admission and a
        bounded staging slot are attempted WITHOUT waiting; if no slot is free the
        work is DEFERRED (bounded, D1c) and resumed off the dispatch thread by
        _pump_deferred when a slot/capacity frees. The dispatch thread returns
        immediately in every branch:
          - the attempt cannot fit high-water at all (D1b)  -> fail fast (matrix)
          - admitted AND a slot is free                     -> submit
          - admitted-but-no-slot / not-yet-admittable       -> defer (bounded)
          - deferred bound reached                           -> back-pressure (matrix)"""
        fut: concurrent.futures.Future = concurrent.futures.Future()
        action = None
        reason = None
        with self._admission_lock:
            stripe = self.ledger.get_stripe(run_id, stripe_id)
            # Defect 1 (C5): the BYTE guard uses ACTUAL advertised sizes, not the
            # inline ceiling — a remote spool can far exceed 48 MiB. A single shard
            # bigger than the byte high-water, or an attempt whose accumulated
            # advertised bytes exceed it, can NEVER all stage at once → fail fast
            # (never admit-then-loop on StagingBackPressure).
            hw_bytes = int(self.config.staging_high_water_bytes)
            shard_bytes = int(getattr(msg, "size_bytes", 0) or 0)
            attempt_bytes = self._attempt_actual_bytes(run_id, stripe_id, attempt)
            if shard_bytes > hw_bytes:
                reason = (f"shard advertises {shard_bytes} bytes > byte high-water "
                          f"{hw_bytes} (staging_high_water_bytes) — cannot ever fit")
            elif attempt_bytes > hw_bytes:
                reason = (f"attempt accumulated {attempt_bytes} advertised bytes > "
                          f"byte high-water {hw_bytes} (staging_high_water_bytes)")
            elif stripe is not None:
                reason = self._attempt_exceeds_highwater(stripe)
            if reason is not None:
                action = "failfast"
            else:
                admitted = self._try_admit_locked(run_id, stripe_id, attempt)
                # NONBLOCKING slot acquire (never waits on the dispatch thread).
                if admitted and self._staging_slots().acquire(blocking=False):
                    action = "submit"
                else:
                    entry = (kind, wconn, run_id, stripe_id, attempt, sub_index,
                             msg, eligible_provider, fut)
                    action = "deferred" if self._defer_locked(entry) else "backpressure"
                    if action == "deferred":
                        # [H1/H2 §E] PER-STRIPE DEFERRAL ATTRIBUTION.
                        # `deferred_high_water` is one run-scoped scalar, so
                        # "its frames were deferred" is unfalsifiable for any
                        # NAMED stripe. Counted here and charged on release, so
                        # a specific stripe's deferral history is a measurement.
                        # The entry tuple keeps its nine fields — the timing map
                        # is keyed alongside it rather than widening a shape a
                        # certified gate unpacks positionally.
                        self.note_stripe_frame_deferred(
                            run_id, stripe_id, attempt, sub_index)
        # Act OUTSIDE the admission lock; still nonblocking on the dispatch thread.
        if action == "submit":
            return self._submit_with_slot(kind, wconn, run_id, stripe_id, attempt,
                                          sub_index, msg, eligible_provider)
        if action == "deferred":
            return fut
        if action == "failfast":
            # D1b: capacity/config error the operator must fix — surfaced now,
            # NOT admitted to wait forever. Non-retryable (retry won't shrink it).
            self._on_staging_failed(run_id, stripe_id, False, eligible_provider,
                                    f"attempt cannot fit staging high-water: {reason}")
            if not fut.done():
                fut.set_result(None)
            return fut
        # [S172-BP §0 + §1.6] THE ONE REMOVED CALL SITE.
        #
        # This branch used to be
        #     self._on_staging_failed(run_id, stripe_id, True, eligible_provider,
        #                             "staging deferred queue full — dispatch back-pressure")
        # which charged a COORDINATOR-SIDE TRANSIENT CAPACITY CONDITION to a
        # worker's stripe as a fault, through the phase-specific retry matrix. On a
        # constant phase (every TFM run) the matrix's very next test is
        # `if phase in (1, 2): fail_trial(...)` (:3059-3066), so `retryable=True`
        # was inert and the trial died — which is exactly what killed the first
        # production-shape run past staging on 2026-08-05.
        #
        # Beta D, binding: coordinator staging back-pressure is a WAITING STATE,
        # not a stripe failure state. The wait now happens at the reader
        # (`_conn_reader_loop`, §1), keeping the payload on the wire / at the
        # worker, and NO capacity-wait event enters the matrix.
        #
        # Reaching HERE after §2's derived bound (>= conservative burst + margin)
        # means the SIZING was wrong, not that a worker failed. Log the full
        # arithmetic and terminate via a DIRECT fail_trial with an infrastructure
        # reason — never `handle_stripe_failure`, never the matrix.
        # ⚠ FLAGGED FOR BETA (§1.6): this disposition is Alpha's reading of "an
        # invariant, not a matrix event"; Beta may amend it.
        detail = self._derived_bound_detail or {}
        # [S172-BP AMENDMENT F5, Beta item-3] WHICH bound tripped, as one of three
        # explicit phrases. They are different defects: the derived-count bound is
        # a SIZING failure (Alpha's), the operator-override count is a decision
        # somebody made against the warning, and the retained-bytes high-water is a
        # RAM ceiling the count derivation does not govern. A single undifferentiated
        # "the deferred queue overflowed" sends all three to the wrong owner.
        _TRIP_PHRASES = {
            "derived_count_bound":
                "the DERIVED COUNT bound (burst_conservative + resume_margin) was "
                "exceeded — the stage sizing was wrong",
            "operator_override_count_bound":
                "the OPERATOR OVERRIDE COUNT bound (staging_deferred_max) was "
                "exceeded — an explicit override below the derived bound re-armed "
                "this condition",
            "retained_bytes_high_water":
                "the RETAINED-BYTES HIGH-WATER (staging_high_water_bytes) was "
                "exceeded — retained coordinator RAM, not the count bound",
        }
        tripped = self._last_defer_refusal
        trip_phrase = _TRIP_PHRASES.get(
            tripped, "the tripped bound could not be determined")
        arithmetic = (
            f"bound_tripped={tripped!r} ({trip_phrase}) "
            f"deferred={len(self._deferred)} bound_in_force="
            f"{self.staging_deferred_bound()} derived_bound="
            f"{self._derived_deferred_bound!r} override="
            f"{getattr(self.config, 'staging_deferred_max', None)!r} "
            f"resume_margin={self._resume_margin()} "
            f"burst_conservative={detail.get('burst_bound_conservative')!r} "
            f"slots={detail.get('slots')!r} phase={detail.get('phase')!r} "
            f"eligible_workers={detail.get('eligible_workers')!r} "
            f"retained_bytes={self._deferred_retained_bytes()} "
            f"byte_high_water={int(self.config.staging_high_water_bytes)} "
            f"staging_workers={getattr(self.config, 'staging_workers', None)!r} "
            f"staging_queue_depth="
            f"{getattr(self.config, 'staging_queue_depth', None)!r}")
        logger.error(
            "[S172-BP] CAPACITY INVARIANT VIOLATED at %s/%s — the deferred queue "
            "overflowed although the reader pause should have made that "
            "unreachable. This is a SIZING defect, not a worker fault: %s",
            run_id, stripe_id, arithmetic)
        with self._bp_lock:
            self._bp["capacity_invariant_terminations"] += 1
        _inv_reason = (f"coordinator_staging_capacity_invariant: deferred staging "
                       f"queue overflowed at {stripe_id}; {arithmetic}")
        self.fail_trial(
            run_id, reason=_inv_reason,
            terminal=TerminalRecord(
                terminal_class=TC_STAGING_CAPACITY_INVARIANT,
                reason=_inv_reason, stripe_id=stripe_id))
        if not fut.done():
            fut.set_result(None)
        return fut

    def _submit_with_slot(self, kind, wconn, run_id, stripe_id, attempt, sub_index,
                          msg, eligible_provider):
        """A bounded admission slot is ALREADY held by the caller. Submit the staging
        job; on completion release the slot AND pump deferred work so a freed slot
        resumes a waiting sub-stripe. NEVER acquires/blocks here (Defect 1a C4)."""
        try:
            fut = self._staging_exec().submit(
                self._run_staging_job, kind, wconn, run_id, stripe_id, attempt,
                sub_index, msg, eligible_provider)
        except BaseException:
            self._staging_slots().release()
            raise

        def _on_done(_f):
            self._staging_slots().release()
            with self._bp_lock:
                self._bp["staging_jobs_completed"] += 1
            # a slot just freed — resume deferred work, and (inside the pump, §1.2)
            # any paused reader, in that order.
            self._pump_deferred()
        fut.add_done_callback(_on_done)
        return fut

    def _pump_deferred(self) -> None:
        """Resume deferred sub-stripes whose attempt can now be admitted AND a slot
        is free. Runs OFF the dispatch thread (staging-completion callback / matrix /
        ack). Dead attempts (terminal/superseded) are dropped. The slot is acquired
        NONBLOCKING under the admission lock; the submit happens outside it.

        [S172-BP §1.2 resume trigger] This IS the capacity-release point. Every
        caller that already pumped (`_release_admission`, `_submit_with_slot`'s
        completion callback, `_on_staging_failed`, the staging-job success tail)
        therefore also resumes paused readers — WITHOUT any of those out-of-scope
        methods being edited. Ordering is what Beta asked for: already-retained
        deferred payloads claim a freed slot FIRST, and only then is a paused
        reader allowed to add another.

        [MP-1 DRAIN ATTRIBUTION] Charged to `pump`, KEYED BY THE THREAD THAT DID
        THE WORK. This method runs on the staging executor's completion callback
        for most of a run, on the matrix/ack paths for some of it, and on the
        SERVE LOOP itself when it is reached from `enqueue_staging`'s failfast
        branch — and it holds `_admission_lock` across a full scan of
        `_deferred` with a ledger liveness query per entry. Summing the three
        threads' contributions would manufacture a serve-loop cost out of work
        the serve loop never did; only the serve thread's own charge belongs in
        the `msg` partition, and the executor's is reported separately in
        `phase_attribution`. The charge rides the EXISTING `finally`, so no
        control flow, no ordering and no `_resume_paused_connections` guarantee
        is touched.

        [R-1 DRAIN REMEDY] THE ONE CHANGE: `_attempt_live_locked` is evaluated
        ONCE PER DISTINCT `(run_id, stripe_id, attempt)` KEY per pass instead of
        once per ENTRY. Nothing else moves — the iteration order, the selection
        policy, the `_try_admit_locked` call per live entry, the nonblocking slot
        acquire, the `still`/`released` bookkeeping, the charge outside the lock
        and the `finally` resume are all unchanged.

        ⚠ THE COST BOUND, STATED TRUTHFULLY (R2-2, updated for R-3). This is
        NOT "bounded by distinct attempts". Dead entries are deliberately
        re-probed, the admitted attempt's frames re-probe after each grant, and
        R-3's end-of-pass capacity sweep re-probes each retained key once:

            probes per pass = frames of the ONE admitted attempt
                            + 2 x (live NON-ADMITTED attempts with retained
                                   frames)              <- 1 in the loop,
                                                           1 in the R-3 sweep
                            + dead entries examined in that pass

        measured as an exact identity by gate G8b.

        ⚠ DO NOT SAY EVERY TERM IS INDEPENDENT OF THE DEFERRED POPULATION —
        dead entries plainly are a population term, and G8g exists to
        demonstrate it. The accurate statement is narrower and stronger,
        because it says exactly what was and was not optimized:

            THE PATHOLOGICAL GROWTH TERM — REPEATED FRAMES OF LIVE
            NON-ADMITTED ATTEMPTS — IS REMOVED. Admitted-attempt frames and the
            dead-entry purge REMAIN POPULATION-SENSITIVE BY DELIBERATE
            CORRECTNESS DESIGN.

        That removed term is what the MP-1 runaway overwhelmingly was.

        WHY THIS IS THE CAUSE AND NOT A SYMPTOM (the MP-1 run, `c403a37`).
        `_deferred` holds SUB-STRIPE frames; a stripe attempt contributes
        `expected_substripes` of them (34-68 at the gate-12 geometry). Liveness
        is a property of the ATTEMPT, so the old loop asked the ledger the same
        question up to 68 times per attempt per pass — and `MinerLedger._conn`
        OPENS A NEW SQLITE CONNECTION AND RUNS THREE PRAGMAS PER QUERY
        (`:1207-1213`), so each ask is a database open, not a cached cursor.
        `_attempt_live_locked` makes UP TO two of them — `get_stripe`, then
        `get_trial` ONLY IF the stripe row is non-terminal, because it returns
        at its first read when the row is already done/failed/cancelled. So a
        probe costs 1 read on a terminal stripe and 2 otherwise, and the pass
        cost was up to 2 x len(_deferred) connection opens WITH
        `_admission_lock` HELD, while the serve loop needed that same lock once
        per sub-result. The backlog the pump exists to drain is therefore what
        made the pump slow: 3,640 thread-seconds of `pump` exclusive across four
        staging threads over a 969 s wall clock, per-frame message cost 0.005 s
        -> 2.14 s. Positive feedback.

        The distinct-key count is bounded by the number of stripe attempts with
        frames in flight — at most the frozen cohort size — while the entry count
        grows with the backlog. Keying the observation to the attempt therefore
        removes the term that grows, and leaves a term bounded by the topology.

        WHY THE MEMO IS ONE-DIRECTIONAL, AND WHY THAT IS THE WHOLE SAFETY
        ARGUMENT. Only a LIVE observation is reused. A key observed DEAD is never
        recorded, so no drop ever rests on a REUSED observation. R-3's
        end-of-pass sweep deliberately retires every retained frame of a key on
        ONE fresh negative probe; what holds per-entry is that the observation
        behind it is never reused.
        That is what makes "no deferred entry is lost" hold by construction
        rather than by an argument about whether liveness can un-terminal itself
        (`claim_stripe` admits `failed -> claimed`, so it can; this design does
        not depend on it not happening).

        WHY NO ATTEMPT GAINS STAGING AUTHORITY FROM A REUSED OBSERVATION.
        Authority is `self._admitted[key] = True`, written at exactly one place —
        `_try_admit_locked`, which is BYTE-IDENTICAL after this change, is still
        called for every live entry, still runs under this lock, and still
        guards the grant with its OWN fresh `self.ledger.get_stripe(...)`.
        Within one lock hold `_admitted` can only grow (it shrinks in
        `_prune_admitted_locked`, called once at pass start, and in
        `_release_admission`, which needs this lock), so for any key the grant
        can only occur at its FIRST examination in the pass — and the first
        examination is always the fresh one.

        [R-2] AND WHY NO FRAME STAGES ON A REUSED OBSERVATION EITHER — the
        stronger property, which the first cut of this patch did NOT have.
        Granting authority to K discards K from the memo (see the loop), giving:

            INVARIANT.  At the top of any iteration, `_key in live_keys`
                        implies `_try_admit_locked(_key)` has not returned True
                        anywhere earlier in this pass.

        because the only `add` sits immediately after a fresh live probe and the
        only `discard` sits immediately after a True from `_try_admit_locked`.

            COROLLARY.  A memo hit can NEVER reach `ready`.
                        A memo hit means some earlier entry of K probed live and
                        then called `_try_admit_locked(K)`; had that returned
                        True, K would have been discarded, so it returned False;
                        it returns False only while `_admitted` holds a
                        DIFFERENT key; `_admitted` never shrinks and never gains
                        a second key inside one lock hold; so it returns False
                        for this entry too, and the entry goes to `still`.

        THEREFORE EVERY FRAME THAT STAGES IS DECIDED BY A FRESH, UNDER-LOCK
        `_attempt_live_locked` IN ITS OWN ITERATION — byte-identically to the
        predecessor. The memo now only ever spares a probe for a frame that was
        going to be RETAINED regardless.

        THE ONE REMAINING DIVERGENCE, STATED RATHER THAN GLOSSED. A memo-hit
        frame of a NON-admitted attempt that dies mid-pass is RETAINED here and
        DROPPED by the predecessor; the next pump re-probes it fresh and drops
        it. No frame stages, no authority is granted, no entry is lost — it is
        one pass of garbage-collection latency, in the conservative direction.
        Closing it as well would require probing every entry, which is the
        predecessor.

        WHAT THIS DELIBERATELY DOES NOT DO. It does not release
        `_admission_lock` mid-pass to move the remaining ledger reads outside it:
        that would make the pump two critical sections instead of one, and the
        re-validation needed to close the resulting TOCTOU is itself a lock-held
        ledger read, so the cost is traded, not removed — while the F1 resume
        credit, the `_admitted` serialization and the certified single-pass
        disposition would all have to be re-argued across a window that does not
        exist today. It does not stop the scan at the first admissible entry: the
        scan admits EVERY frame of the ONE admitted attempt that a free slot can
        take, and it garbage-collects dead entries past that point, so first-fit
        would both under-submit and leak. It does not coalesce pump calls: the
        `finally` here is the F1 capacity-release point and a dropped pump is a
        dropped resume credit."""
        _mp1 = PhaseCharge(self, "pump")
        _mp1.__enter__()
        try:
            ready: List[tuple] = []
            with self._admission_lock:
                self._prune_admitted_locked()
                if not self._deferred:
                    return
                still: List[tuple] = []
                released: List[tuple] = []
                # Keys OBSERVED LIVE in THIS pass. Positive observations only —
                # see the one-directional argument above. Pass-scoped: it is
                # created here and dies with the lock hold, so there is no cache
                # to invalidate and no state that outlives the critical section.
                live_keys: set = set()
                # [R-1] MEASUREMENT ONLY, and structurally so: `seen_keys` and
                # `probes` are written here and READ NOWHERE INSIDE THIS LOCK.
                # They appear in no condition, so no disposition can depend on
                # them; they leave the critical section as two plain integers.
                seen_keys: set = set()
                probes = 0
                for entry in self._deferred:
                    (_k, _w, run_id, stripe_id, attempt, _s, _m, _e, fut) = entry
                    _key = (run_id, stripe_id, attempt)
                    seen_keys.add(_key)
                    if _key not in live_keys:
                        probes += 1
                        if not self._attempt_live_locked(run_id, stripe_id,
                                                         attempt):
                            if not fut.done():
                                fut.set_result(None)
                            released.append((run_id, stripe_id, attempt, _s))
                            continue
                        live_keys.add(_key)
                    if self._try_admit_locked(run_id, stripe_id, attempt):
                        # [R-2] AUTHORITY INVALIDATES THE MEMO. THE MOMENT
                        # `_try_admit_locked` says True, NOTHING ELSE WILL EVER
                        # RE-READ THE LEDGER FOR THIS KEY IN THIS PASS: its
                        # `if key in self._admitted: return True` fast path
                        # makes no query, so from here on the memo would be the
                        # ONLY liveness evidence behind every later frame of the
                        # same attempt. Dropping the key forces the next frame
                        # to probe fresh — which is exactly what the predecessor
                        # does — so the staging decision matches by
                        # construction rather than by argument.
                        #
                        # ⚠ IT IS DISCARDED HERE, NOT AFTER A SUCCESSFUL
                        # SUBMISSION, AND THE DIFFERENCE IS LOAD-BEARING.
                        # `_submit_with_slot`'s `_on_done` callback calls
                        # `self._staging_slots().release()` WITHOUT
                        # `_admission_lock`, on another staging-executor thread,
                        # so a slot can free WHILE THIS PASS IS RUNNING. Under a
                        # discard-on-submission rule the history below stages a
                        # dead attempt with zero fresh reads:
                        #     E1: probe LIVE, memo; admit -> True; slot BUSY
                        #         -> still     (no submission, so no discard)
                        #         <<< another thread releases a slot >>>
                        #         <<< a concurrent writer marks the attempt dead >>>
                        #     E2: memo hit -> probe SKIPPED; admit -> fast-path
                        #         True, no read; slot now FREE -> STAGES
                        # The predecessor re-probes at E2 and drops it.
                        live_keys.discard(_key)
                        if self._staging_slots().acquire(blocking=False):
                            ready.append(entry)   # slot held for this entry
                            released.append((run_id, stripe_id, attempt, _s))
                        else:
                            still.append(entry)
                    else:
                        still.append(entry)
                # [R-3] END-OF-PASS CAPACITY RE-PROBE — ONE PROBE PER RETAINED
                # KEY, NOT PER RETAINED ENTRY.
                #
                # WHY IT EXISTS. R-2 left one divergence and called it "GC
                # latency in the conservative direction". It is not harmless,
                # because `_deferred` is a BOUNDED CAPACITY SURFACE. Measured:
                # with the store at its derived bound of 69, an attempt that
                # dies after its first frame was memoized leaves R-2 holding 69
                # entries where the predecessor holds 62 — and the very next
                # `_defer_locked` REFUSES with `derived_count_bound`, which is
                # the `coordinator_staging_capacity_invariant:` path and FAILS
                # THE TRIAL. The predecessor accepts the same frame. That is a
                # trial-fatal disposition change on the exact bounded-storage
                # surface this work was required to preserve.
                #
                # WHAT IT DOES. Every key still in `live_keys` is a key whose
                # positive was reused and which therefore has retained frames
                # (a key that granted was discarded at the grant). Re-probe each
                # ONCE — O(distinct retained attempts), never O(entries) — and
                # release the frames of any that died during the pass.
                #
                # IT IS A NO-OP UNDER QUIESCENCE, which is why every existing
                # differential gate is unaffected: with no concurrent ledger
                # writer the memo was exact, so nothing here is stale and
                # `stale` is empty. It bites only in the interleaving it exists
                # for.
                #
                # IT CANNOT DROP A FRAME THAT WOULD LATER STAGE. A key this
                # sweep finds dead cannot revive at the same attempt: the
                # scheduler claims only from `pending_stripes`, which selects
                # `state = ST_PENDING` alone, so a terminal stripe is never
                # re-claimed, and a requeued one carries an ADVANCED attempt,
                # which leaves this key dead by `current_attempt != attempt`.
                # The predecessor reaches the identical terminal disposition on
                # its next pass; this reaches it before the lock is released,
                # which is what the capacity surface requires.
                #
                # THE RESIDUAL, STATED: the predecessor RETAINS the frame it
                # examined before the death and drops the rest; this drops all
                # of them. It therefore retains <= the predecessor, never more —
                # the direction that cannot manufacture a capacity refusal.
                if live_keys:
                    probes += len(live_keys)
                    stale = {k for k in live_keys
                             if not self._attempt_live_locked(*k)}
                    if stale:
                        kept: List[tuple] = []
                        for entry in still:
                            (_k2, _w2, _r2, _s2, _a2, _sub2, _m2, _e2,
                             fut2) = entry
                            if (_r2, _s2, _a2) in stale:
                                if not fut2.done():
                                    fut2.set_result(None)
                                released.append((_r2, _s2, _a2, _sub2))
                            else:
                                kept.append(entry)
                        still = kept
                self._deferred = still
            # [R-1] THE FALSIFIER FOR THIS PATCH'S COMPLEXITY GUARANTEE.
            #
            # The guarantee is that the pump's lock-held ledger cost is bounded
            # by the number of DISTINCT ATTEMPTS with deferred frames — at most
            # the frozen cohort, because F1 permits one compute-active claim per
            # worker — rather than by the deferred POPULATION, which grows with
            # the backlog. `deferred_high_water` reports the population and
            # cannot test that claim at all, so before this the guarantee was
            # unfalsifiable on a production run, which is not an acceptance
            # criterion. The two numbers it is actually made of are emitted:
            #
            #   probes <= liveness reads <= 2*probes + grant-read contribution
            #       (`_attempt_live_locked` short-circuits after `get_stripe`
            #        when the stripe row is already terminal, so a probe is 1
            #        read there and 2 otherwise; `_try_admit_locked` adds its
            #        own guard read on the pass that grants. G8e drives BOTH
            #        endpoints — the all-dead arm reaches `reads == probes`.)
            #
            # The pre-patch pump probed once per ENTRY. This one probes once per
            # distinct LIVE key, PLUS once per dead entry (a negative is never
            # reused — that is what would let a revived attempt's frames be
            # dropped), PLUS once per frame of the admitted attempt after each
            # grant (R-2: authority invalidates the memo). So the truthful bound
            # is `live distinct attempts + admitted-attempt frames + dead
            # entries examined`, NOT "distinct attempts <= cohort": a purge pass
            # over hundreds of dead entries is O(N) by deliberate safety design.
            #
            # ⚠ BOTH ARE LOWER BOUNDS and a report must not round that off: they
            # are maxima over PUMP PASSES, and `enqueue_staging` can grow
            # `_deferred` between passes with nothing sampling it there. A value
            # ABOVE the cohort size REFUTES the bound outright; a small value
            # CORROBORATES it rather than proving it.
            #
            # OUTSIDE `_admission_lock`, on two plain locals: the instrument
            # adds no callee, no lock and no ledger read to the critical section
            # this patch exists to shorten, and `_bp_lock` is never nested
            # inside `_admission_lock` on an instrument's account. Wrapped,
            # because an instrument may never raise into a production path —
            # the same rule `_charge_phase` follows.
            #
            # INLINE RATHER THAN A NAMED METHOD, deliberately: MP-1's certified
            # `gate_e2_ast_scope_proof` asserts the module's ADDED-definition
            # set exactly, so any new `def` here reds a certified gate. See the
            # R-1 report's note on that constraint.
            # [FIELD-6 OBSERVABILITY REPAIR — Beta constraint 3, and THE TRAP]
            # The seeds are now `None` (the UNOBSERVED sentinel), so the former
            # `int(self._bp[...])` before `max()` would raise `TypeError` on the
            # FIRST pass of every run — and the blanket `except` below would
            # swallow it silently, leaving both fields `None` forever so that
            # every future run falsely reported UNOBSERVED. The update is
            # therefore None-aware: a `None` current value is REPLACED by the
            # observation; otherwise it is `max`ed. It stays under `_bp_lock`,
            # stays wrapped (an instrument may never raise into a production
            # path), and stays INLINE — no new `def` in this module, per MP-1's
            # certified `gate_e2_ast_scope_proof`.
            #
            # A pass that reaches here always carries `len(seen_keys) >= 1` and
            # `probes >= 1`: the early `return` above fires when `_deferred` is
            # empty, so the instrument is never reached with nothing to measure.
            # A recorded `0` is consequently unreachable from this call site —
            # but the None-aware form does not special-case zero away, because
            # zero would be an OBSERVATION and `None` is the absence of one.
            try:
                with self._bp_lock:
                    _prev_k = self._bp["deferred_distinct_attempts_high_water"]
                    _obs_k = len(seen_keys)
                    self._bp["deferred_distinct_attempts_high_water"] = (
                        _obs_k if _prev_k is None else max(int(_prev_k), _obs_k))
                    _prev_p = self._bp["pump_liveness_probes_high_water"]
                    _obs_p = int(probes)
                    self._bp["pump_liveness_probes_high_water"] = (
                        _obs_p if _prev_p is None else max(int(_prev_p), _obs_p))
            except Exception:                                    # noqa: BLE001
                pass
            # [H1/H2 §E] Charged OUTSIDE `_admission_lock` and BOTH classes of
            # departure — resumed and dropped-as-dead — because a frame that left
            # `_deferred` by dying still spent that time deferred, and omitting
            # the drop case would under-report exactly the pathological runs.
            for _r, _s_id, _att, _sub in released:
                self.note_stripe_frame_released(_r, _s_id, _att, _sub)
            for entry in ready:
                (kind, wconn, run_id, stripe_id, attempt, sub_index, msg, elig,
                 fut) = entry
                try:
                    real = self._submit_with_slot(kind, wconn, run_id, stripe_id,
                                                  attempt, sub_index, msg, elig)
                except BaseException as e:  # noqa: BLE001
                    if not fut.done():
                        fut.set_exception(e)
                    continue
                self._chain_future(real, fut)
        finally:
            self._resume_paused_connections()
            # [MP-1] AFTER the certified resume, so `pump` covers everything the
            # pump actually does — including the resume it exists to trigger.
            _mp1.__exit__(None, None, None)

    @staticmethod
    def _chain_future(src: "concurrent.futures.Future",
                      dst: "concurrent.futures.Future") -> None:
        def _done(f):
            if dst.done():
                return
            exc = f.exception()
            if exc is not None:
                dst.set_exception(exc)
            else:
                dst.set_result(f.result())
        src.add_done_callback(_done)

    def _run_staging_job(self, kind, wconn, run_id, stripe_id, attempt, sub_index,
                         msg, eligible_provider):
        """Runs on the staging executor. For an ADMITTED attempt, reserves (with a
        nonblocking back-pressure WAIT + resume — never a timeout/reassign for
        self-inflicted capacity starvation, Defect 3 C3), fetches/writes, verifies,
        renames, marks verified — then completes the stripe. A genuine failure
        (fetch/IO error, fetch StagingTimeout, hash mismatch) is routed through the
        phase-specific matrix (never a bare log)."""
        # [S172 STAGING-CAPACITY AMENDMENT §1.4] the executor-side capacity-wait
        # registration for THIS job, if it ever blocks. Cleared on every exit path.
        _cap_wait_key = None
        try:
            while True:
                try:
                    if kind == "inline":
                        survivors = (getattr(msg, "inline", None) or {}).get("survivors", [])
                        self.stage_inline_shard(
                            run_id, stripe_id, attempt, sub_index, msg.seed_start,
                            msg.seed_count, survivors, msg.size_bytes, msg.sha256)
                    else:
                        self.stage_remote_shard(
                            wconn, run_id, stripe_id, attempt, sub_index, msg.spool_path,
                            msg.size_bytes, msg.sha256,
                            fetch_timeout=self.config.staging_timeout)
                    break
                except StagingBackPressure:
                    # Defect 3 (C3): an admitted attempt's sub-stripe that cannot reserve
                    # yet WAITS and resumes (nonblocking, off the dispatch loop) until
                    # capacity frees — it is NOT timed out into the retry matrix (that is
                    # for genuine worker failure, not self-inflicted starvation). Bail
                    # ONLY if the attempt is superseded / the stripe cancelled / the
                    # trial terminal, in which case its admission budget is de-committed.
                    #
                    # [S172 STAGING-CAPACITY AMENDMENT §1.4, Beta §5] THIS LOOP WAS
                    # THE INVISIBLE BLOCKER. It pauses no connection, so before this
                    # registration the bounded capacity timeout read an empty pause
                    # registry and truthfully answered "nothing is waiting" while
                    # this thread spun — the 2026-08-07 run sat ~19 minutes against a
                    # 600 s bound. Registering here makes the wait OBSERVABLE to the
                    # existing §1.5 clock. It does NOT add a second terminal path:
                    # the serve loop's one permitted `fail_trial` now simply sees a
                    # blocker it previously could not, which is what keeps this a
                    # widening of the observer rather than of the classification law.
                    if _cap_wait_key is None:
                        _cap_wait_key = self.register_staging_reservation_wait(
                            run_id, stripe_id, attempt, sub_index,
                            worker_id=getattr(wconn, "worker_id", None))
                    if not self._attempt_live_locked(run_id, stripe_id, attempt):
                        self._release_admission(run_id, stripe_id, attempt)
                        return None
                    time.sleep(0.02)
                    continue
                except StagingHashMismatch:
                    # Defect 5 (C3): an advertised-bytes hash mismatch is a FAILED
                    # sub-stripe that feeds the one-retry path (approved brief), NOT a
                    # trial-aborting non-retryable failure. retryable=True lets the
                    # phase-specific matrix decide: constant phases (1/2) still fail
                    # CLOSED, a hybrid stripe (3/4) gets its single retry to a DIFFERENT
                    # worker (phase_degraded). Marking it non-retryable wrongly aborted
                    # a hybrid trial on attempt 0.
                    self._on_staging_failed(run_id, stripe_id, True, eligible_provider,
                                            "hash mismatch on advertised bytes")
                    return None
                except StagingTimeout:
                    self._on_staging_failed(run_id, stripe_id, True, eligible_provider,
                                            "staging timeout")
                    return None
                except StagingConfigurationError as e:
                    # [Part B §2] Caught BEFORE the generic handler below. A staging
                    # CONFIGURATION defect (missing / conflicting / non-absolute /
                    # unwritable / capacity-invalid) is PERMANENT -> retryable=False,
                    # which routes to the matrix's existing non-retryable row and does
                    # NOT consume a Q3 retry.
                    #
                    # ⚠ NARROW BY CONSTRUCTION: only this subtype is reclassified.
                    # StagingError itself, StagingBackPressure, StagingHashMismatch and
                    # StagingTimeout keep their existing classifications above, and the
                    # generic transient handler below is unchanged.
                    #
                    # The reason string leads with the ROOT CAUSE so the terminal report
                    # names staging configuration, not a downstream MinerIngressError.
                    self._on_staging_failed(
                        run_id, stripe_id, False, eligible_provider,
                        f"staging configuration error (non-retryable): {e}")
                    return None
                except Exception as e:  # noqa: BLE001 — transient fetch/IO -> retryable
                    self._on_staging_failed(run_id, stripe_id, True, eligible_provider, str(e))
                    return None
        finally:
            # [§1.4] The wait record is cleared on EVERY exit — success, break,
            # each `return None`, and any propagating exception. A leaked record
            # would be a permanently-aging blocker that eventually trips the
            # bounded timeout for a job that finished long ago, which is a worse
            # failure than the one this registry exists to catch. `finally` is what
            # makes that hold by construction rather than by enumerating the exits.
            if _cap_wait_key is not None:
                self.clear_staging_reservation_wait(_cap_wait_key)
        # success -> try to complete the stripe (idempotent, lifecycle-locked).
        # Defect 4 (C3): pass the eligible provider so a definitive reconciliation
        # failure discovered when the final shard verifies is routed to the matrix.
        self.finalize_stripe(run_id, stripe_id, eligible_provider=eligible_provider)
        # Defect 3 (C3): if this shard's attempt just reached a terminal stripe state
        # (done / matrix-failed), its admission budget can be de-committed so any
        # deferred sub-stripes waiting on capacity resume.
        self._pump_deferred()
        return True

    def _on_staging_failed(self, run_id, stripe_id, retryable, eligible_provider, reason):
        logger.warning("staging failed %s/%s (retryable=%s): %s",
                       run_id, stripe_id, retryable, reason)
        eligible = eligible_provider() if callable(eligible_provider) else []
        self.handle_stripe_failure(run_id, stripe_id, retryable=retryable,
                                   eligible_workers=eligible)
        # Defect 3 (C3): the failed attempt is superseded (reassigned) or the trial
        # failed — de-commit its admission budget and resume deferred sub-stripes.
        self._pump_deferred()

    def _delete_remote(self, task: StagingTask, now: Optional[float] = None) -> None:
        """Invoke remote release ONLY after successful local verification
        (Decision B). A failure is recorded durably (SC1) and NEVER invalidates
        the already-verified shard."""
        now = time.time() if now is None else now
        try:
            self.transfer.delete_remote(task.node_config, task.remote_spool_path)
            self.ledger.set_remote_delete(
                task.run_id, task.stripe_id, task.attempt, task.sub_index,
                status="deleted", error=None, deleted_at=now)
        except Exception as e:
            self.ledger.set_remote_delete(
                task.run_id, task.stripe_id, task.attempt, task.sub_index,
                status="failed", error=str(e), deleted_at=None)

    def retry_remote_delete(
        self, node_config: NodeConfig, run_id: str, stripe_id: str, attempt: int,
        sub_index: int, remote_spool_path: str, now: Optional[float] = None,
    ) -> str:
        """Idempotent SC1 retry of a failed remote deletion. Already-deleted is a
        no-op; success/failure updates status durably. Never duplicates the shard."""
        now = time.time() if now is None else now
        shard = self.ledger.get_shard(run_id, stripe_id, attempt, sub_index)
        if shard is not None and shard["remote_delete_status"] == "deleted":
            return "deleted"
        try:
            self.transfer.delete_remote(node_config, remote_spool_path)
            self.ledger.set_remote_delete(
                run_id, stripe_id, attempt, sub_index,
                status="deleted", error=None, deleted_at=now)
            return "deleted"
        except Exception as e:
            self.ledger.set_remote_delete(
                run_id, stripe_id, attempt, sub_index,
                status="failed", error=str(e), deleted_at=None)
            return "failed"

    # ----- L2 acknowledgement + capacity release ---------------------------
    def ack_shard(
        self, run_id: str, stripe_id: str, attempt: int, sub_index: int,
        now: Optional[float] = None,
    ) -> None:
        """Stubbed Phase-5 ack (L6 keys this by event_id in Stage 4). Mere ack
        does NOT release capacity."""
        self.ledger.mark_shard_acked(run_id, stripe_id, attempt, sub_index, now)

    def release_after_ack(
        self, run_id: str, stripe_id: str, attempt: int, sub_index: int,
        reservation_id: int, now: Optional[float] = None,
    ) -> bool:
        """Capacity releases ONLY after Phase 5 has acked AND the local staged
        file is deleted (L2). Returns True if released, False if not yet acked."""
        now = time.time() if now is None else now
        shard = self.ledger.get_shard(run_id, stripe_id, attempt, sub_index)
        if shard is None or shard["phase5_status"] != "acked":
            return False
        self._cleanup_file(shard["local_staged_path"])
        self.ledger.mark_shard_local_deleted(run_id, stripe_id, attempt, sub_index, now)
        released = self.ledger.release_reservation(reservation_id, now)
        # Defect 3 (C3): capacity just freed — resume any deferred sub-stripes.
        self._pump_deferred()
        return released

    # ----- failure-path cleanup primitives (L8, gate 36) -------------------
    def cleanup_reservation(
        self, reservation_id: int, mark_shard_failed: bool = True,
        now: Optional[float] = None,
    ) -> None:
        """Remove a reservation's temp/staged file FIRST, then release capacity
        (staging-timeout / stale-callback / trial-abort). No reservation leak."""
        now = time.time() if now is None else now
        res = self.ledger.get_reservation(reservation_id)
        if res is None:
            return
        self._cleanup_file(res.get("staged_path") or res.get("temp_path"))
        if mark_shard_failed:
            self.ledger.set_shard_staging_status(
                res["run_id"], res["stripe_id"], res["attempt"], res["sub_index"],
                SH_FAILED)
        self.ledger.release_reservation(reservation_id, now)

    # ----- L6 event-id ack (idempotent capacity release) -------------------
    def ack_by_event_id(self, event_id: str, now: Optional[float] = None) -> bool:
        """Phase 5 acks a shard by its immutable event_id (L6). Idempotent: the
        reservation releases EXACTLY once (a duplicate ack finds it already
        released and is a no-op); an ack for event A never touches event B's
        reservation (lookup is keyed solely by event_id)."""
        now = time.time() if now is None else now
        res = self.ledger.get_reservation_by_event(event_id)
        if res is None or res["status"] != "held":
            return False
        self.ledger.mark_shard_acked(
            res["run_id"], res["stripe_id"], res["attempt"], res["sub_index"], now)
        self._cleanup_file(res["staged_path"])
        self.ledger.mark_shard_local_deleted(
            res["run_id"], res["stripe_id"], res["attempt"], res["sub_index"], now)
        released = self.ledger.release_reservation(res["reservation_id"], now)
        # Defect 3 (C3): capacity just freed — resume any deferred sub-stripes.
        self._pump_deferred()
        return released

    # ----- attempt-scoped cleanup (Blocker 2) ------------------------------
    def cleanup_attempt(
        self, run_id: str, stripe_id: str, attempt: int, now: Optional[float] = None,
    ) -> None:
        """Invalidate + remove ALL of a failed attempt's local shards and release
        their reservations (Blocker 2). Publish is attempt-scoped and happens only
        at completion, so a failed attempt has published nothing — no Phase-5
        discard is needed here; the stripe is retried WHOLE."""
        now = time.time() if now is None else now
        for res in self.ledger.held_reservations(run_id, stripe_id, attempt):
            self._cleanup_file(res.get("staged_path") or res.get("temp_path"))
            self.ledger.release_reservation(res["reservation_id"], now)
        for sh in self.ledger.get_shards(run_id, stripe_id, attempt):
            self.ledger.set_shard_staging_status(
                run_id, stripe_id, attempt, sh["sub_index"], SH_FAILED)
        # Defect 3 (C3): the attempt's budget is de-committed + deferred work resumes.
        self._release_admission(run_id, stripe_id, attempt)

    # ----- retry matrix (Blocker 3) ----------------------------------------
    def _pick_other_worker(
        self, workers: List[Any], exclude_worker_id: str, family_name: str
    ) -> Optional[Any]:
        """[S172 STAGING-CAPACITY R2 §4] The retry matrix's reassignment is a
        SECOND per-trial eligibility calculation, so it is frozen-cohort bound too.
        Without this the invariant

            actual worker used by trial ⊆ population the ceiling was derived over

        would hold for the initial assignment and quietly fail on the retry path,
        which is the harder failure to see.

        ⚠ THE COHORT CHECK LIVES HERE, NOT AT THE CALL SITE, DELIBERATELY.
        `_handle_stripe_failure_locked`, `handle_stripe_failure` and
        `_on_staging_failed` are held AST-IDENTICAL to `4b1aad6` by
        `G-MATRIX-DIFF-a` — the retry matrix and its surviving callers are
        explicitly out of scope for this amendment. Threading `run_id`/`phase`
        through the caller would have modified protected source; resolving the
        frozen stage from `family_name` inside this (unprotected) helper achieves
        the same restriction and leaves the matrix plumbing untouched.

        The stage is resolved by family because `workflow_stages_for` emits a
        DISTINCT concrete family per stage (`java_lcg`, `java_lcg_reverse`,
        `java_lcg_hybrid`, `java_lcg_hybrid_reverse`), so a family names its stage
        unambiguously. If several frozen stages ever shared a family, a worker
        frozen for ANY of them is accepted — the union, which is the conservative
        direction for a restriction.
        """
        frozen = (self._frozen_cohorts.get(self._active_cohort_run_id)
                  if self._active_cohort_run_id else None)
        stage_sigs: Dict[str, str] = {}
        if frozen is not None:
            for (fam, _ph), sigs in frozen.items():
                if fam == str(family_name):
                    stage_sigs.update(sigs)
        for w in workers:
            if getattr(w, "worker_id", None) == exclude_worker_id:
                continue
            if not self.can_assign_variant(w, family_name):
                continue
            if frozen is not None:
                wid = str(getattr(w, "worker_id", w))
                expected = stage_sigs.get(wid)
                if expected is None or expected != cohort_capability_signature(w):
                    # a post-freeze joiner, or a reconnect whose relevant
                    # advertisements changed: not assignable to THIS trial
                    continue
            return w
        return None

    def handle_stripe_failure(
        self, run_id: str, stripe_id: str, retryable: bool,
        eligible_workers: List[Any], now: Optional[float] = None,
        lease_expiry: bool = False,
    ) -> Dict[str, Any]:
        """Blocker 3 retry matrix, implemented EXACTLY (workflow phase 1-4, §6.8):
          - retryable=False              -> fail trial immediately (retry NOT consumed)
          - workflow phase 1/2 (constant)-> fail trial immediately (fail closed)
          - phase 3/4 (hybrid) 1st retryable failure -> reassign ONCE to a DIFFERENT
            eligible worker, phase_degraded=True
          - phase 3/4 2nd retryable failure          -> fail trial
          - lease expiry                              -> same phase-specific policy
        No MAX_ATTEMPTS. Returns a dict describing the action taken."""
        now = time.time() if now is None else now
        # Lifecycle-locked (Defect 4/5): serialize matrix decisions against
        # finalize/commit/other-failure calls from the staging + dispatch threads.
        with self._lifecycle_lock:
            return self._handle_stripe_failure_locked(
                run_id, stripe_id, retryable, eligible_workers, now, lease_expiry)

    def _handle_stripe_failure_locked(
        self, run_id, stripe_id, retryable, eligible_workers, now, lease_expiry,
    ) -> Dict[str, Any]:
        stripe = self.ledger.get_stripe(run_id, stripe_id)
        if stripe is None:
            raise KeyError(f"unknown stripe {run_id}/{stripe_id}")
        # Defect 4/5: a late staging failure can arrive after the trial is already
        # terminal (committed/aborted) or the stripe already settled — do nothing.
        trial = self.ledger.get_trial(run_id)
        if trial is not None and trial["state"] in ("committed", "aborted"):
            return {"action": "noop", "reason": "trial already terminal"}
        if stripe["state"] in (ST_DONE, ST_FAILED, ST_CANCELLED):
            return {"action": "noop", "reason": f"stripe already {stripe['state']}"}
        phase = stripe["phase"]
        attempt = stripe["current_attempt"]

        # ANY explicit non-retryable failure -> fail trial, retry NOT consumed.
        # (Lease expiry is treated as a retryable condition routed through the
        # phase policy below, per the matrix.)
        # [F2] The class is decided HERE, where the caller's `lease_expiry` flag is
        # still in scope — the one place that actually knows whether this was a
        # dead worker or a reported error. Downstream never re-derives it from the
        # prose, which is the inference Beta forbids.
        failed_worker = stripe["claimed_by"]
        _cls = TC_COMPUTE_LEASE_EXPIRY if lease_expiry else TC_STRIPE_ERROR

        if not retryable and not lease_expiry:
            self.fail_trial(
                run_id, reason=f"{stripe_id}: non-retryable failure", now=now,
                terminal=TerminalRecord(
                    terminal_class=TC_STRIPE_ERROR,
                    reason=(f"stripe {stripe_id} reported a NON-RETRYABLE failure "
                            f"on worker {failed_worker!r} attempt {attempt} "
                            f"(phase {phase}); the matrix fails the trial without "
                            f"consuming a retry"),
                    stripe_id=stripe_id, worker_id=failed_worker, attempt=attempt))
            return {"action": "fail_trial", "reason": "non_retryable"}

        # Constant workflow phases fail closed.
        if phase in (1, 2):
            self.fail_trial(
                run_id, reason=f"{stripe_id}: constant-phase failure", now=now,
                terminal=TerminalRecord(
                    terminal_class=_cls,
                    reason=(f"stripe {stripe_id} on worker {failed_worker!r} "
                            f"attempt {attempt} "
                            + ("exceeded its compute lease with no valid "
                               "heartbeat or active-stripe progress"
                               if lease_expiry else
                               "reported a retryable failure")
                            + f"; workflow phase {phase} is CONSTANT-MODE, which "
                              f"fails the trial immediately and never retries "
                              f"(retry-to-another-worker exists for hybrid "
                              f"phases 3/4 only)"),
                    stripe_id=stripe_id, worker_id=failed_worker, attempt=attempt))
            return {"action": "fail_trial", "reason": "constant_phase"}

        # Hybrid workflow phases: one retry then fail.
        if attempt == 0:
            # Blocker 2: clean up the failed attempt's local shards BEFORE retry.
            self.cleanup_attempt(run_id, stripe_id, attempt, now)
            # The TERMINAL decision is unchanged (F1 §8: the matrix is untouched):
            # "is there any alternate eligible cohort worker at all?" — deliberately
            # NOT "is one free right now". Busy-ness is a scheduling question and a
            # transient one; making it terminal would turn every saturated hybrid
            # retry into a trial failure, which would be a far worse regression
            # than the defect being repaired.
            other = self._pick_other_worker(
                eligible_workers, failed_worker, stripe["family_name"])
            if other is None:
                self.fail_trial(
                    run_id, reason=f"{stripe_id}: no alternate eligible worker",
                    now=now,
                    terminal=TerminalRecord(
                        terminal_class=TC_NO_ELIGIBLE_WORKER,
                        reason=(f"stripe {stripe_id} needs reassignment away from "
                                f"{failed_worker!r} but no other worker in the "
                                f"frozen cohort can serve variant "
                                f"{stripe['family_name']!r}"),
                        stripe_id=stripe_id, worker_id=failed_worker,
                        attempt=attempt))
                return {"action": "fail_trial", "reason": "no_alternate_worker"}
            # Fence the superseded assignment (staging_generation++ — L5) and
            # requeue the WHOLE stripe as attempt 1.
            #
            # [F1 §5] The requeue does NOT claim. Claiming here would hand the
            # stripe to `other` whether or not `other` is compute-idle, and at
            # saturation it never is — which would re-create the exact defect this
            # amendment removes, one stripe deep, on the retry path. So the stripe
            # returns to the backlog and the scheduler places it on the next idle
            # alternate.
            #
            # `claimed_by` is deliberately RETAINED as the worker that just failed,
            # instead of being nulled. On a `pending` row it is inert everywhere
            # (dispatch, lease expiry and completion all read `claimed`), and it is
            # the durable record of which worker the scheduler must not choose —
            # which is how `_pick_other_worker`'s "a DIFFERENT worker" guarantee
            # survives the handoff being deferred. See `schedule_pending_stripes`.
            self.ledger.set_stripe_fields(
                run_id, stripe_id, phase_degraded=1, state=ST_PENDING,
                claimed_by=failed_worker, current_attempt=1, lease_expires_at=None,
                staging_generation=stripe["staging_generation"] + 1)
            #
            # [F1/F2 R1 BLOCKER A] EXACT IDENTITY, not a prefix. This call means
            # "place THIS stripe if an alternate is free", and it used to pass a
            # complete stripe id into a LIKE-scoped prefix parameter. At the
            # gate-12 32-stripe geometry `run__st0_s1%` also matches
            # `run__st0_s10 … s19`, so with every legitimate alternate busy and
            # the prior claimer idle the failed stripe was correctly skipped
            # while an unrelated PENDING sibling was claimed instead — and the
            # non-empty result was then reported below as
            # `action="reassigned", worker_id=<sibling's worker>` for a stripe
            # that had not been reassigned at all.
            placed = self.schedule_pending_stripes(
                run_id, stripe["family_name"], phase, eligible_workers,
                exact_stripe_id=stripe_id, attempt=1, now=now)
            if placed:
                return {"action": "reassigned", "worker_id": placed[0]["worker_id"],
                        "attempt": 1, "phase_degraded": True}
            # Every alternate is busy this instant. The stripe is queued, not lost:
            # the serve loop schedules on every pass, so the first alternate to go
            # compute-idle takes it — with a FRESH lease, which is the whole point.
            return {"action": "requeued", "worker_id": None,
                    "attempt": 1, "phase_degraded": True}

        # Second hybrid failure -> fail trial.
        self.fail_trial(
            run_id, reason=f"{stripe_id}: hybrid second failure", now=now,
            terminal=TerminalRecord(
                terminal_class=_cls,
                reason=(f"stripe {stripe_id} failed a SECOND time on worker "
                        f"{failed_worker!r} at attempt {attempt} (phase {phase}); "
                        f"the hybrid matrix allows one reassignment and this "
                        f"exhausts it"),
                stripe_id=stripe_id, worker_id=failed_worker, attempt=attempt))
        return {"action": "fail_trial", "reason": "hybrid_second_failure"}

    def process_lease_expiry(
        self, run_id: str, eligible_workers: List[Any], now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Apply the phase-specific matrix to every expired COMPUTE lease
        (state='claimed'). staging leases are never here (Blocker 5).

        [S172-BP §1.4 — LEASE EXEMPTION, REQUIRED BY BETA'S OWN GATES 1-2 AND
        FLAGGED FOR RATIFICATION]
        The back-pressure ruling is SILENT on leases; its gates are not satisfiable
        without this. Heartbeats are the ONLY compute-lease renewal path
        (`_serve_dispatch` :4275-4282, `compute_lease_timeout = 300.0` at :225) and
        they ride the SAME ordered TCP stream as results. A connection paused by
        the coordinator therefore stops delivering renewals, and this scan would
        route the resulting expiry into the matrix with `lease_expiry=True` — which
        SKIPS the non-retryable branch and lands squarely on the constant-phase
        `fail_trial` (:3059-3066). Any pause longer than 300s would red Beta gates
        1-2 through that door.

        So a stripe whose claiming worker's connection is in COORDINATOR-INITIATED
        pause is SKIPPED: the coordinator caused the silence and knows it. The
        exemption is narrow by construction —
          * membership in `_paused_connections` is the only qualifier, and only the
            coordinator ever writes it;
          * the pause is itself bounded by §1.5, so no stripe can be exempt
            forever;
          * an UNPAUSED worker's genuine silence still expires normally.
        On resume, the queued heartbeats process and renewal restarts.

        [S172-BP AMENDMENT F2 — THE RESUME GRACE]
        Live membership in `_paused_connections` is NOT sufficient. A resuming
        reader deregisters FIRST, then delivers its held envelope, and only later
        reaches the heartbeat that was queued behind it on the same ordered TCP
        stream. In that window the worker is unpaused, its lease has been expired
        for as long as the pause ran (up to `staging_capacity_timeout` = 600 s
        against `compute_lease_timeout` = 300 s), and its renewal is still in
        flight — so this scan would route the stripe into the matrix for a silence
        the coordinator itself caused. A worker with a LIVE grace entry is
        therefore skipped too. Expired grace entries are pruned in the same pass,
        so an entry that outlives its bound with no heartbeat simply stops
        matching and normal expiry handling resumes.
        """
        now = time.time() if now is None else now
        paused = self.paused_worker_ids()
        grace = self.capacity_resume_grace(now)
        out = []
        for st in self.ledger.expired_claimed_stripes(run_id, now):
            if st["claimed_by"] in paused:
                logger.info(
                    "[S172-BP] lease_exempt stripe=%s worker=%s — expiry SKIPPED: "
                    "the coordinator paused this connection for staging capacity, "
                    "so the missing heartbeat is coordinator-caused (bounded by "
                    "staging_capacity_timeout=%.1fs)",
                    st["stripe_id"], st["claimed_by"],
                    float(getattr(self.config, "staging_capacity_timeout", 600.0)))
                continue
            if st["claimed_by"] in grace:
                logger.info(
                    "[S172-BP] lease_grace stripe=%s worker=%s — expiry SKIPPED: "
                    "this connection resumed from a coordinator-initiated pause "
                    "and its renewing heartbeat is still queued behind the "
                    "envelope it was holding; grace until=%.3f now=%.3f",
                    st["stripe_id"], st["claimed_by"],
                    grace[st["claimed_by"]], now)
                continue
            out.append(self.handle_stripe_failure(
                run_id, st["stripe_id"], retryable=True,
                eligible_workers=eligible_workers, now=now, lease_expiry=True))
        return out

    # ----- trial lifecycle (Blocker 2, L3, L7) -----------------------------
    def commit_trial(self, run_id: str, now: Optional[float] = None) -> Dict[str, Any]:
        """All stripes done -> TrialCommit. Defect 5: terminal + mutually exclusive
        with abort (refused with TrialAborted once aborted). Immutable event_id
        `{run_id}:commit`, durable delivery status, deliver AFTER the terminal
        decision, idempotent by event_id (a duplicate delivery is a no-op)."""
        now = time.time() if now is None else now
        commit_event_id = f"{run_id}:commit"
        deliver = False
        with self._lifecycle_lock:
            trial = self.ledger.get_trial(run_id)
            if trial is not None and trial["state"] == "aborted":
                raise TrialAborted(f"trial {run_id} is aborted; TrialCommit prohibited")
            if trial is not None and trial["state"] == "committed":
                event_id = trial["commit_event_id"] or commit_event_id
                # already committed: re-deliver ONLY if a prior delivery failed
                deliver = trial["commit_delivery_status"] != "done"
            else:
                if not self.ledger.mark_trial_committed(run_id, commit_event_id, now):
                    raise TrialAborted(
                        f"trial {run_id} is aborted; TrialCommit prohibited")
                event_id = commit_event_id
                deliver = True
        event = {"event_type": "trial_commit", "run_id": run_id, "event_id": event_id}

        # ================== PHASE 1 — DELIVERY (durable) ==================
        # [S172 STAGING-CAPACITY R1, Beta §2 BLOCKER A] DELIVERY AND CLEANUP ARE
        # TWO INDEPENDENT DURABLE PHASES. `commit_delivery_status` records ONLY
        # that the sink returned successfully. It is NOT evidence that the
        # reservation sweep finished — see phase 2.
        if deliver:
            try:
                if self.phase5_sink is not None:
                    self.phase5_sink.commit_trial(event)
                self.ledger.set_trial_commit_status(run_id, "done")
                event["delivery"] = "done"
            except Exception as e:  # noqa: BLE001 — durable + retryable
                self.ledger.set_trial_commit_status(run_id, "failed")
                event["delivery"] = "failed"
                event["error"] = str(e)
                # [§1.1, Beta Option C] ASSEMBLY FAILED: retain manifests, staged
                # files AND reservations. The event_id stays retryable and a
                # repaired retry re-enters this branch (delivery_status != "done"),
                # so the sweep below happens exactly once, on the attempt that
                # actually succeeded. D1.1's failed-commit retry contract depends
                # on this retention — releasing here would delete the spools the
                # retry has to re-read.
                event["released_reservations"] = 0
                event["staged_files_deleted"] = 0
                event["cleanup"] = "retained"
                return event
        else:
            # Delivery is ALREADY durable. THE SINK IS NOT CALLED A SECOND TIME —
            # but this is emphatically NOT a reason to return: see phase 2.
            event["delivery"] = "done"

        # ================== PHASE 2 — CLEANUP (durable, RESUMABLE) ==========
        # [S172 STAGING-CAPACITY R1, Beta §2 BLOCKER A — the defect this fixes]
        #
        # The submitted revision treated `commit_delivery_status == done` as proof
        # that cleanup had also happened, and RETURNED on that branch before the
        # sweep. That stranded reservations across a crash:
        #
        #     sink commit returns  -> delivery_status = done
        #     release reservation 1
        #     PROCESS CRASHES              (2..N still held, cleanup != done)
        #     restart, same commit event
        #     delivery_status == done -> old code returned here
        #     -> reservations 2..N were NEVER discharged
        #
        # `ack_by_event_id` being idempotent is NECESSARY BUT NOT SUFFICIENT if the
        # recovery path never calls it. The gating question is therefore
        # `commit_cleanup_status`, never `commit_delivery_status`.
        #
        # Re-read from the LEDGER rather than trusting the pre-lock snapshot: on a
        # restart this process has no in-memory history at all, and that is exactly
        # the path that must work.
        trial_row = self.ledger.get_trial(run_id)
        if (trial_row or {}).get("commit_cleanup_status") == "done":
            # Both phases are durably complete: a genuine duplicate. Release
            # nothing, delete nothing, re-read no spool. Reported explicitly so a
            # gate can assert the absence rather than infer it.
            event["duplicate"] = True
            event["cleanup"] = "already_done"
            event["released_reservations"] = 0
            event["staged_files_deleted"] = 0
            return event

        # Delivery is done and cleanup is not: either this is the first pass, or a
        # previous pass died partway through the sweep. Both take the same code
        # path — that is what makes recovery a property of the design rather than a
        # separate repair routine nobody exercises.
        event["cleanup"] = "done" if deliver else "resumed"

        # [S172 STAGING-CAPACITY AMENDMENT §1.1, Beta Option C — binding]
        # RELEASE OCCURS ONLY AFTER THE SINK'S SUCCESSFUL COMMIT RETURN.
        #
        # Pre-amendment `commit_trial` released nothing, so a trial that SUCCEEDED
        # held its whole file/byte reservation for the life of the coordinator.
        # The failed 2026-08-07 run requested EIGHT trials: even sized for one whole
        # trial, a success path that frees nothing ratchets across trials until the
        # next one deadlocks. That is why G-SEQUENTIAL-TRIAL-REUSE is mandatory.
        #
        # This is NOT incremental assembly and NOT a mid-trial ack (Beta §2.1
        # explicitly refuses both): every trial-owned reservation is discharged in
        # one pass, after the terminal success.
        #
        # `ack_by_event_id` is REUSED rather than a second release path being
        # written beside it (it had zero production callers). It is keyed solely by
        # the reservation's immutable event_id and refuses any row not still
        # `held`, so a row discharged by an earlier partial sweep is a no-op on
        # resume, and it marks the shard acked and locally-deleted rather than
        # merely dropping the reservation. `held_reservations` returns only rows
        # still held, so the resumed sweep naturally sees exactly the remainder.
        released = 0
        for res in self.ledger.held_reservations(run_id):
            if self.ack_by_event_id(res["event_id"], now):
                released += 1
        self.ledger.set_trial_commit_cleanup_status(run_id, "done")
        # Capacity is now free; wake anything parked on it. `ack_by_event_id` pumps
        # per release, so this is the zero-reservation case only — kept for parity
        # with the abort discharge, which ends the same way.
        self._pump_deferred()
        event["released_reservations"] = released
        event["staged_files_deleted"] = released
        logger.info(
            "[S172-CAP] trial %s commit cleanup %s — released %d trial-owned "
            "reservation(s), deleted %d staged file(s); held_files=%d held_bytes=%d",
            run_id, event["cleanup"], released, released,
            self.reserved_files(), self.reserved_bytes())
        return event

    def fail_trial(
        self, run_id: str, reason: str = "", now: Optional[float] = None,
        terminal: Optional[TerminalRecord] = None,
    ) -> Dict[str, Any]:
        """Terminal trial failure -> whole-trial abort routed OFF the dispatch loop
        via the cleanup executor (Defect 5), waiting for the synchronous discharge
        to complete. Never runs the abort discharge on the dispatcher.

        [F2] `terminal` is the authoritative record; `reason` is retained as the
        legacy prose for callers and gates that only ever passed a string. When a
        caller supplies only prose, the record is built here with an EXPLICIT
        `coordinator_error` class — the class is never parsed out of the prose."""
        return self.submit_abort(run_id, reason, now, terminal).result()

    def abort_trial(
        self, run_id: str, reason: str = "", now: Optional[float] = None,
        terminal: Optional[TerminalRecord] = None,
    ) -> Dict[str, Any]:
        """Whole-trial terminal abort (L3) with the L7 synchronous discharge
        (Team Beta binding — Option A). Order (run off the dispatch loop, see
        submit_abort): persist trial=aborted -> fence all active assignments ->
        synchronously call Phase5Sink.abort_trial() -> ONLY on its successful
        return remove staged files + release reservations + complete bookkeeping.

        On raise/timeout: the trial stays terminally aborted, TrialCommit stays
        prohibited, staged files + reservations are RETAINED (never deleted merely
        because delivery was attempted), cleanup_status becomes 'failed', and the
        call is retried idempotently. Idempotent by (event_id, run_id).

        D1.0 terminal-race correction [TB-D1-C1]: the terminal decision is made by
        CAS-RESULT DISAMBIGUATION PLUS A TERMINAL-STATE RE-READ, using the ledger's
        existing atomic `UPDATE ... WHERE state='running'` transitions — NOT a
        lock. The pre-D1.0 code early-returned on `committed` from a possibly STALE
        pre-read and then treated a False from mark_trial_aborted as
        "already aborted, retry the discharge", so a commit that won the atomic race
        in between still got its sink assembly cleared, tombstoned, and its staged
        spools deleted. `False` is now disambiguated: False-because-COMMITTED
        refuses; False-because-already-ABORTED retries the discharge idempotently.

        NO `_lifecycle_lock` is acquired here (Team Beta binding [TB-D1-DL]):
        `fail_trial` = `submit_abort(...).result()` is called from
        `_handle_stripe_failure_locked` while the caller ALREADY holds
        `_lifecycle_lock`, so acquiring it on the cleanup-executor thread would
        deadlock permanently (RLock is reentrant only for the same thread). The
        ledger methods' own internal `_write_lock` is unaffected."""
        now = time.time() if now is None else now
        # [F2] ONE construction, from here down. Every surface below reads THIS
        # object; nothing re-formats the reason. A caller that passed only prose
        # gets an explicitly-classed record rather than an inferred one.
        if terminal is None:
            terminal = TerminalRecord(
                terminal_class=TC_COORDINATOR_ERROR,
                reason=reason or "terminal abort with no reason supplied")
        # [F2 §7 — R2] ONCE A TerminalRecord EXISTS, `terminal.reason` IS THE SOLE
        # REASON AUTHORITY FOR THE ABORT EVENT.
        #
        # The legacy `reason` key stays on the event for compatibility, but it is
        # DERIVED here rather than carried from the caller — and it is derived
        # BEFORE the first/non-first divergence below, so both deliveries of one
        # `event_id` are built from the same canonical record. Previously this
        # assignment existed only on the non-first path, which left a caller whose
        # prose differed from the record's reason emitting the SAME event_id twice
        # with two different payloads: `reason` = the caller's string on the first
        # delivery and `terminal.reason` on the replay. F2's rule is not "the five
        # terminal_* fields agree" — it is that ONE canonical terminal decision
        # feeds every durable and externally visible representation.
        #
        # The non-first branch re-assigns `terminal`, `reason` and
        # `abort_event_id` from the WINNING durable record; that reconstruction is
        # unchanged and remains authoritative over this line.
        reason = terminal.reason
        self.ledger.create_trial(run_id, -1, now)
        trial = self.ledger.get_trial(run_id)
        if trial is not None and trial["state"] == "committed":
            # Defect 5: committed is terminal + mutually exclusive with abort —
            # a committed trial can NEVER be flipped to aborted.
            return {"event": None, "cleanup": "refused", "first": False,
                    "refused": "already_committed"}
        abort_event_id = f"{run_id}:abort"
        if trial is not None and trial["state"] == "aborted":
            first = False
        else:
            first = self.ledger.mark_trial_aborted(
                run_id, abort_event_id, now, terminal=terminal)
            if not first:
                # The read above may now be stale. Determine which terminal
                # transition actually won the atomic state='running' race.
                trial = self.ledger.get_trial(run_id)
                if trial is not None and trial["state"] == "committed":
                    return {"event": None, "cleanup": "refused", "first": False,
                            "refused": "already_committed"}
                if trial is None or trial["state"] != "aborted":
                    raise RuntimeError(
                        f"unexpected terminal transition for {run_id!r}")
        if not first:
            # [F2 §7 — R1 BLOCKER B] THE FIRST DURABLE TERMINAL TRANSITION OWNS
            # TERMINAL IDENTITY PERMANENTLY.
            #
            # Two ways to arrive here: the trial was ALREADY aborted when we
            # read it, or `mark_trial_aborted` returned False because another
            # abort won the atomic `state='running'` transition after our read.
            # Both are the same fact — someone else's record is the canonical
            # one — and in both the local `terminal` is still THIS caller's
            # proposal. Leaving it in place produced a reachable divergence:
            # ledger and ERROR log carried A while a replayed sink event carried
            # a contradictory B, which is exactly the canonical-record claim F2
            # exists to make. The later caller's proposed class/reason is NOT
            # authoritative; the durable row is. Re-read rather than reuse the
            # row above, because the row above may predate the winning write.
            durable = self.ledger.get_trial(run_id)
            terminal = self._terminal_from_trial_row(durable)
            reason = terminal.reason
            if durable is not None and durable["abort_event_id"]:
                abort_event_id = durable["abort_event_id"]
        if first:
            # [F2 LOG PARITY, Beta §11] THE synchronous ERROR record, emitted from
            # the one canonical terminal event, gated on `first` so an idempotent
            # re-abort cannot double-log. This is the line whose absence produced
            # five minutes of coordinator silence on 2026-08-09: the constant-phase
            # branch built a precise reason and nothing ever printed it. Emitted
            # from the SAME `terminal` object the ledger row and the sink event
            # carry, so the three cannot diverge.
            logger.error("[F1/F2] TRIAL TERMINAL run=%s %s",
                         run_id, terminal.log_line())
            # fence every still-active assignment (L3): pending/claimed/staging -> cancelled
            #
            # [F1 §10] `pending` was already in this transition's state list, and
            # that is now load-bearing rather than incidental: replacing bulk claim
            # with coordinator-owned backlog means a terminal trial routinely holds
            # substantial PENDING work, and none of it may remain runnable. The
            # companion half of the guarantee is in `claim_stripe`, which refuses
            # to move any row out of `pending` once the trial row is terminal — so
            # a scheduler pass racing this cleanup cannot re-arm a cancelled row.
            self.ledger.cancel_active_stripes(run_id)
        event = {"event_type": "trial_abort", "run_id": run_id,
                 "event_id": abort_event_id, "reason": reason,
                 **terminal.as_event_fields()}
        try:
            if self.phase5_sink is not None:
                self.phase5_sink.abort_trial(event)   # SYNCHRONOUS (Option A)
            # Success guaranteed: Phase 5 holds no trial-owned path. ONLY NOW may we
            # delete remaining staged files + release reservations (L7 / gate 34).
            for res in self.ledger.held_reservations(run_id):
                self._cleanup_file(res.get("staged_path") or res.get("temp_path"))
                self.ledger.release_reservation(res["reservation_id"], now)
            self.ledger.set_trial_cleanup_status(run_id, "done")
            # Defect 3 (C3): the trial's stripes are cancelled — de-commit every
            # admission budget and resolve/drop any deferred sub-stripes.
            self._pump_deferred()
            return {"event": event, "cleanup": "done", "first": first}
        except Exception as e:
            # RETAIN files + reservations; cleanup failed; retried idempotently.
            self.ledger.set_trial_cleanup_status(run_id, "failed")
            return {"event": event, "cleanup": "failed", "error": str(e), "first": first}

    @staticmethod
    def _terminal_from_trial_row(
        row: Optional[Dict[str, Any]]
    ) -> TerminalRecord:
        """[F2 §7 — R1 BLOCKER B] Rebuild the canonical terminal identity from the
        DURABLE row, for any caller that did not win the first terminal
        transition.

        The reconstruction is total: every outward surface of a losing/idempotent
        abort is built from what came back out of this function, so the later
        caller's proposed class, reason, stripe, worker and attempt have no route
        to the event, the log or the return value.

        A durable row with `terminal_class IS NULL` is an HONEST ABSENCE, not an
        invitation to substitute the caller's proposal — it means the first
        transition genuinely persisted no record (the bare-API path
        `mark_trial_aborted` allows). The reconstruction says exactly that
        instead, because "the earlier transition recorded nothing" and "the
        earlier transition recorded what I am proposing now" are different
        facts."""
        if row is None or row["terminal_class"] is None:
            return TerminalRecord(
                terminal_class=TC_COORDINATOR_ERROR,
                reason=("trial was already terminally aborted by an earlier "
                        "transition that persisted no terminal record; this "
                        "later caller's proposed class/reason is NOT "
                        "authoritative (F2 §7)"))
        return TerminalRecord(
            terminal_class=row["terminal_class"],
            reason=row["terminal_reason"] or "",
            stripe_id=row["terminal_stripe_id"],
            worker_id=row["terminal_worker_id"],
            attempt=row["terminal_attempt"])

    def _executor(self) -> concurrent.futures.ThreadPoolExecutor:
        if getattr(self, "_cleanup_executor", None) is None:
            self._cleanup_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="miner-cleanup")
        return self._cleanup_executor

    def submit_abort(
        self, run_id: str, reason: str = "", now: Optional[float] = None,
        terminal: Optional[TerminalRecord] = None,
    ) -> "concurrent.futures.Future":
        """Route the synchronous abort discharge onto the cleanup executor so it
        NEVER runs inside the socket receive/dispatch loop (L7 dispatch-thread
        requirement). Returns a Future; the caller waits for successful completion."""
        return self._executor().submit(
            self.abort_trial, run_id, reason, now, terminal)

    # ----- threshold provenance + parent-side enforcement (S172 D6) --------
    #
    # Beta's ruling: the three provenance conditions may NOT be merely detected
    # and recorded. D6 must FAIL CLOSED on them, because otherwise a trial could
    # be certified after the parent observed that the effective threshold was
    # missing, mismatched or inconsistent — which would hollow out the central D6
    # claim that the requested threshold physically reached execution.
    #
    # ONE registry is the single source of truth for BOTH the audit record and
    # the enforcement gate, so what is reported and what is enforced can never
    # drift apart. Keyed run_id -> (stripe_id, attempt).

    def _prov_record(self, run_id: str, stripe_id: str, attempt) -> Dict[str, Any]:
        """Get-or-create the provenance record for one (stripe, attempt).
        Caller MUST hold _provenance_lock."""
        return self._assignment_provenance.setdefault(run_id, {}).setdefault(
            (str(stripe_id), int(attempt)),
            {"stripe_id": str(stripe_id), "attempt": int(attempt), "phase": None,
             "assigned": None, "d6_generated": False,
             "sub_effective": {}, "complete_effective": None,
             "complete_seen": False})

    def record_assignment_threshold(self, run_id: str, stripe_id: str, attempt,
                                    phase, assigned, *,
                                    d6_generated: bool = True) -> None:
        """Record the threshold this assignment CARRIED, and — explicitly, not
        implicitly — whether it is a D6-generated assignment.

        `d6_generated` is the legacy distinction Beta required be made in code:
        a D6-generated assignment MUST come back with provenance, and absent
        provenance on one is a VIOLATION, not a legacy case. Optional schema
        fields make legacy absence *representable*; they do not make provenance
        optional for a D6 run. Every assignment `build_stripe_assign_payload`
        produces is D6-generated by construction (it cannot emit a payload
        without a resolved threshold), so in the current serve path this flag is
        always True; it exists so that any future explicitly-recognised legacy
        work has a defined, visible place to be marked — never a silent default.
        """
        with self._provenance_lock:
            rec = self._prov_record(run_id, stripe_id, attempt)
            rec["assigned"] = None if assigned is None else float(assigned)
            rec["phase"] = None if phase is None else int(phase)
            rec["d6_generated"] = bool(d6_generated)

    def record_substripe_effective(self, run_id: str, stripe_id: str, attempt,
                                   sub_index, value) -> None:
        """Record what the kernel ACTUALLY filtered at for one sub-stripe.

        A `None` is stored AS None — never dropped. Dropping it would turn a
        missing value into a silently shorter list, i.e. into apparent agreement;
        the whole point of this leg is that absence stays visible to the
        validator."""
        with self._provenance_lock:
            rec = self._prov_record(run_id, stripe_id, attempt)
            rec["sub_effective"][int(sub_index)] = (
                None if value is None else float(value))

    def record_stripe_complete_effective(self, run_id: str, stripe_id: str,
                                         attempt, value) -> None:
        """Record the stripe-level roll-up the worker reported on StripeComplete."""
        with self._provenance_lock:
            rec = self._prov_record(run_id, stripe_id, attempt)
            rec["complete_seen"] = True
            rec["complete_effective"] = None if value is None else float(value)

    def _current_assignment_records(self, run_id: str) -> List[Dict[str, Any]]:
        """The provenance records for each stripe's CURRENT attempt only.

        A superseded attempt (one the retry matrix moved past) is deliberately
        excluded: its results were discarded, so holding the trial to them would
        fail a run that actually recovered correctly."""
        with self._provenance_lock:
            records = dict(self._assignment_provenance.get(run_id, {}))
        out: List[Dict[str, Any]] = []
        for (stripe_id, attempt), rec in sorted(records.items()):
            stripe = self.ledger.get_stripe(run_id, stripe_id)
            if stripe is not None and int(stripe["current_attempt"]) != attempt:
                continue
            out.append(dict(rec, sub_effective=dict(rec["sub_effective"])))
        return out

    def threshold_provenance(self, run_id: str,
                             trial_ctx: Optional[Dict[str, Any]] = None,
                             validated: Optional[bool] = None
                             ) -> Dict[str, Any]:
        """The three-leg audit record for `run_id`:

            {"requested": {"forward": f, "reverse": r},
             "payload":   {phase: [values...]},
             "effective": {phase: [values...]},
             "phase_direction": {phase: "forward"|"reverse"},
             "validated": bool}

        This is the mechanism that makes a "threshold adaptation applied" claim
        checkable against physical reality: `requested` is what the tuner asked
        for, `payload` is what the parent transmitted, `effective` is what the
        GPU filtered at. Never assume the three agree — `validate_threshold_
        provenance` compares them and fails the trial when they do not.

        `validated` records whether the parent's fail-closed gate PASSED for this
        run. Downstream consumers (candidate ingress, accumulator mutation,
        finalization) must refuse a run whose provenance is not validated: an
        absent or False flag is not a neutral "unknown", it means the physical
        evidence was never checked.
        """
        ctx = trial_ctx if trial_ctx is not None else (
            self.ledger.get_trial_context(run_id) or {})
        payload: Dict[int, List[float]] = {}
        effective: Dict[int, List[float]] = {}
        for rec in self._current_assignment_records(run_id):
            phase = rec["phase"]
            if phase is None:
                continue
            if rec["assigned"] is not None:
                payload.setdefault(phase, []).append(rec["assigned"])
            for value in rec["sub_effective"].values():
                if value is not None:
                    effective.setdefault(phase, []).append(value)
            if rec["complete_effective"] is not None:
                effective.setdefault(phase, []).append(rec["complete_effective"])
        payload = {p: sorted(set(v)) for p, v in payload.items()}
        effective = {p: sorted(set(v)) for p, v in effective.items()}
        directions = {}
        for p in sorted(set(payload) | set(effective)):
            try:
                directions[p] = workflow_phase_semantics(p)[0]
            except MinerMetadataError:      # pragma: no cover — unreachable
                directions[p] = "unknown"
        requested = {}
        if ctx.get("forward_threshold") is not None:
            requested["forward"] = float(ctx["forward_threshold"])
        if ctx.get("reverse_threshold") is not None:
            requested["reverse"] = float(ctx["reverse_threshold"])
        return {"run_id": run_id, "requested": requested, "payload": payload,
                "effective": effective, "phase_direction": directions,
                "validated": bool(validated)}

    def validate_threshold_provenance(self, run_id: str) -> List[Dict[str, Any]]:
        """FAIL-CLOSED parent-side gate over every D6-generated assignment.

        Beta's five conditions, all enforced here (the fifth — the
        constant/hybrid equality invariant — is enforced earlier and unchanged,
        at payload construction and again on worker receipt):

          1. `effective_threshold` MUST be present;
          2. it MUST equal the threshold assigned in the payload;
          3. all sub-stripes of a stripe MUST report the SAME effective value;
          4. the stripe-complete value MUST agree with the sub-stripe consensus.

        Called BEFORE `commit_trial`, so it precedes Phase-5 assembly, candidate
        ingress, accumulator mutation and `finalize_run`. A violating trial can
        therefore never reach certification.

        Returns the validated records on success. Raises ThresholdProvenanceError
        listing EVERY violation found — the first one does not mask the rest.
        """
        records = self._current_assignment_records(run_id)
        if not records:
            raise ThresholdProvenanceError(
                f"run {run_id!r}: no threshold provenance was recorded for any "
                f"assignment. A D6 trial cannot be certified without physical "
                f"evidence that the requested threshold reached execution.")

        violations: List[str] = []
        for rec in records:
            sid, att = rec["stripe_id"], rec["attempt"]
            tag = f"{sid}#attempt{att}"
            if not rec["d6_generated"]:
                # Explicitly recognised legacy work: absence is permitted HERE and
                # only here. This branch is unreachable from the current serve
                # path (see record_assignment_threshold).
                continue
            assigned = rec["assigned"]
            if assigned is None:
                violations.append(
                    f"{tag}: D6-generated assignment with NO assigned threshold "
                    f"recorded")
                continue

            subs = rec["sub_effective"]
            if not subs:
                violations.append(
                    f"{tag}: NO sub-stripe reported an effective threshold "
                    f"(assigned {assigned}). Absent provenance on a D6-generated "
                    f"assignment is a violation, not a legacy case.")
                continue

            missing = sorted(i for i, v in subs.items() if v is None)
            if missing:
                violations.append(
                    f"{tag}: sub-stripe(s) {missing} reported no effective "
                    f"threshold (assigned {assigned}) — the kernel filter is "
                    f"unverified for those sub-stripes")

            present = [v for v in subs.values() if v is not None]
            distinct = sorted(set(present))
            if len(distinct) > 1:
                violations.append(
                    f"{tag}: sub-stripes DISAGREE on the effective threshold "
                    f"{distinct} — one stripe filtered at more than one value")

            for idx, value in sorted(subs.items()):
                if value is not None and value != assigned:
                    violations.append(
                        f"{tag}: sub-stripe {idx} filtered at {value} but was "
                        f"assigned {assigned} — the kernel did not use the "
                        f"requested threshold")

            if not rec["complete_seen"]:
                violations.append(
                    f"{tag}: no stripe_complete provenance was reported, so the "
                    f"stripe-level effective value cannot be reconciled with the "
                    f"sub-stripe consensus")
            else:
                complete = rec["complete_effective"]
                if complete is None:
                    violations.append(
                        f"{tag}: stripe_complete reported NO effective threshold "
                        f"(sub-stripe consensus {distinct})")
                elif complete != assigned:
                    violations.append(
                        f"{tag}: stripe_complete reports {complete} but the "
                        f"assigned threshold was {assigned}")
                elif len(distinct) == 1 and complete != distinct[0]:
                    violations.append(
                        f"{tag}: stripe_complete reports {complete} but the "
                        f"sub-stripe consensus is {distinct[0]}")

        if violations:
            raise ThresholdProvenanceError(
                f"run {run_id!r}: {len(violations)} threshold-provenance "
                f"violation(s) — refusing to commit a trial whose kernel filter "
                f"is unproven:\n  - " + "\n  - ".join(violations))
        return records

    # ----- assignment payload contract (ties Blocker 6 / Stage 0) ----------
    def build_stripe_assign_payload(
        self, dataset_path: str, window_size: int, sessions, window_anchor: int,
        residues, dataset_sha256: Optional[str] = None,
        *, phase: int, forward_threshold: float, reverse_threshold: float,
        generator_phase: int, skip_range: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        """Every StripeAssignMessage.payload MUST carry `dataset`, `dataset_sha256`
        (coordinator-computed), `window_size`, `sessions`, `window_anchor`,
        `generator_phase`,
        `residue_sha256` (computed via the SAME sha256_residues the worker uses),
        and — since the D6 correction — the RESOLVED directional sieve threshold.
        dataset_sha256 and residue_sha256 are NEVER optional — the worker's
        Blocker-6 check rejects an assignment lacking dataset_sha256.

        THRESHOLD CONTRACT (S172 D6 correction; Beta §1/§2)
        --------------------------------------------------
        `phase`, `forward_threshold` and `reverse_threshold` are REQUIRED
        keyword-only arguments with NO defaults, so it is structurally impossible
        to build a D6 payload that omits the threshold and lets the worker fall
        back to its legacy hardcoded 0.25. The direction comes from the §6.8
        phase table via `workflow_phase_semantics` (phases 1,3 -> forward;
        2,4 -> reverse), which itself fails closed on an unknown phase — the
        worker never chooses a direction and never re-reads the trial config.

        The payload emits TWO threshold keys, and D6 pins them EQUAL. This is not
        a first-stage/second-stage cascade — it is what the executor actually
        needs, read from the live kernel arg builders rather than inferred from
        the field names:

          * constant-skip stripes (phases 1,2) run `_constant_prefix`, whose only
            threshold scalar is `ctx.threshold`, sourced from the payload's
            `min_match_threshold` (range_miner_worker.py `_constant_prefix` ->
            `ScalarArg(ctx.threshold, "float32")`; host post-filter `rate >=
            threshold`).
          * hybrid/variable stripes (phases 3,4) run `_hybrid_prefix`, whose only
            threshold scalar is `ctx.hybrid_threshold`, sourced from the payload's
            `phase2_threshold` when present (`ScalarArg(ctx.hybrid_threshold,
            "float32")`; host post-filter `rate >= hybrid_threshold`).
            `ctx.threshold` is NEVER passed to a hybrid kernel.

        So each stripe launches exactly ONE kernel with exactly ONE threshold
        scalar, and which payload key feeds it is decided by SKIP MODE, not by
        stage. `phase2_threshold` is a legacy PWC name for "the hybrid kernel's
        single threshold", not a second pass. Emitting both keys with the same
        resolved directional value is therefore the only assignment under which
        the Optuna-tuned per-direction threshold reaches the kernel in all four
        §6.8 phases. The equality is asserted here and re-validated by the worker
        (`ThresholdContractError`) so a contradictory pair can never pass
        silently.

        ⚠️ THE `phase2_threshold` NAMING TRAP — READ BEFORE "FIXING" THIS
        ----------------------------------------------------------------
        The name says "phase 2". It does NOT mean a second pass, a second stage,
        or a stricter follow-up filter. **There is no stage-2 filter in the
        miner.** The name is historical: it comes from the legacy PWC / Step-1
        job schema (`phase1_threshold` / `phase2_threshold` in the old
        `job_sieve_*.json` shape), where "phase 2" meant the hybrid/variable-skip
        run — a DIFFERENT KERNEL, not a later stage of the same one. The miner
        inherited only the key name, through
        `sieve_gpu_worker.py`'s hybrid branch.

        The facts above were established by READING the executor
        (`range_miner_worker.py`: `_constant_prefix`, `_hybrid_prefix`,
        `BuildContext`, and the two host post-filters), NOT by inferring meaning
        from the field names. In particular: `ctx.threshold` NEVER reaches a
        hybrid kernel, and `ctx.hybrid_threshold` never reaches a constant one.
        Each is the sole threshold argument of its own kernel ABI.

        So: **do NOT add a second-stage path, and do NOT "relax" or "correct" the
        equality invariant on the assumption that `phase2_threshold` is supposed
        to be a later, stricter stage.** Making the two values differ would not
        create a two-stage filter — it would simply mean constant-skip and
        variable-skip stripes of the SAME trial silently filtered at different
        thresholds, which is the class of defect this whole correction pass
        exists to close. If a genuine multi-stage sieve is ever wanted, it needs
        a new kernel ABI and its own separately governed config field; it must
        not be smuggled in by re-interpreting this key.
        """
        if not dataset_path:
            raise ValueError("dataset is mandatory in a stripe assignment")
        if residues is None:
            raise ValueError("residues are mandatory to compute residue_sha256")
        if dataset_sha256 is None:
            # [S172 P0.5] run-scoped, not per-call — see resolve_dataset_sha256.
            dataset_sha256 = resolve_dataset_sha256(dataset_path)
        if not dataset_sha256:
            raise ValueError("dataset_sha256 is mandatory in a stripe assignment")
        # Direction resolution — the §6.8 shared table, fail-closed on an unknown
        # phase. The parent resolves; the worker consumes.
        direction, _skip_mode = workflow_phase_semantics(phase)
        if direction == "forward":
            resolved_threshold = float(forward_threshold)
        elif direction == "reverse":
            resolved_threshold = float(reverse_threshold)
        else:  # pragma: no cover — workflow_phase_semantics already fails closed
            raise MinerMetadataError(
                f"unresolvable sieve direction {direction!r} for phase {phase!r}")
        # [WINDOW-ANCHOR BRIEF I — v1 POLICY PIN, TB ruling 2026-08-21]
        # THE PUBLIC ASSIGN-PAYLOAD VALIDATION. `generator_phase` is mandatory
        # (keyword-only, no default — the signature enforces presence) AND
        # pinned to exactly 0 for v1. This is a POLICY pin and is deliberately
        # SEPARATE from the worker's per-variant CAPABILITY table: capability
        # says whether an ABI COULD carry a phase, policy says whether v1
        # PERMITS a value. A variant can be fully capable and still refused
        # here. Keeping them separate is what lets each gate exercise its own
        # guard instead of one masking the other.
        if int(generator_phase) != 0:
            raise MinerMetadataError(
                f"generator_phase={generator_phase!r} refused: v1 pins the "
                f"device-side generator phase to exactly 0 on the public "
                f"assignment path. It is not an Optuna dimension and is not "
                f"WATCHER-tunable. It is nonetheless MANDATORY, not defaulted, "
                f"so every payload and artifact RECORDS the phase that ran "
                f"rather than leaving it to be inferred. Independent nonzero "
                f"phase is DEP-ABI-V2: recorded, NOT built.")
        payload = {
            "dataset": dataset_path,
            "dataset_sha256": dataset_sha256,
            "window_size": window_size,
            "sessions": sessions,
            "window_anchor": window_anchor,
            "generator_phase": int(generator_phase),
            "residue_sha256": sha256_residues(residues),
            # ---------------------------------------------------------------
            # SINGLE THRESHOLD CHOKEPOINT (S172 D6). forward_threshold/
            # reverse_threshold reach the kernel ONLY through this payload,
            # direction-resolved per stripe via the §6.8 phase table. Optuna
            # flows through here today. The agent autonomy application path
            # (watcher_policies.json `parameter_application` -> a
            # `reduce_threshold` proposal, TODO_SELFPLAY_AND_LLM_AUTONOMY.md
            # Part B) is DECLARED but NOT BUILT; when it is built it MUST set
            # these same fields here. Do NOT add a second threshold path — a
            # bypass reintroduces the D6 disconnect and lets governance log
            # phantom threshold changes.
            #
            # INVARIANT NOTE (documentation, not enforcement): every threshold
            # source — Optuna today, WATCHER parameter application later, any
            # future tuner — must pass through this one chokepoint. There is no
            # second place in the miner where a sieve threshold may be chosen.
            # ---------------------------------------------------------------
            "min_match_threshold": resolved_threshold,   # constant kernels
            "phase2_threshold": resolved_threshold,      # hybrid kernels
        }
        # The contract asserted at construction (Beta §2): a contradictory pair
        # never leaves the parent. The worker re-validates on receipt.
        if payload["min_match_threshold"] != payload["phase2_threshold"]:
            raise MinerMetadataError(
                "min_match_threshold and phase2_threshold must be identical in a "
                f"D6 stripe payload (got {payload['min_match_threshold']!r} vs "
                f"{payload['phase2_threshold']!r}); the miner runs ONE kernel with "
                "ONE threshold per stripe — see the threshold contract above.")
        # [SKIP-DELIVERY SWITCH] Off (None, the default): no key, so the payload is
        # byte-identical to the baseline and the worker keeps its [0, 16]
        # (miner/range_miner_worker.py:1293). On: the trial's own pair, for the
        # CONSTANT phases only — the hybrid kernels take no skip bound (phases 3-4
        # stay byte-identical either way).
        if skip_range is not None and _skip_mode == "constant":
            lo, hi = tuple(skip_range)
            validate_skip_delivery(True, lo, hi, where="build_stripe_assign_payload")
            payload["skip_range"] = [int(lo), int(hi)]
        return payload

    # ----- real framed-TCP serve loop (Beta-required Phase-4 deliverable) ---
    def _resolve_node_config(self, worker_id: str, hostname: str,
                             node_allowlist) -> NodeConfig:
        """Decision A: the node record comes from CONFIG (the node allowlist),
        never a hostname parsed off the wire. Transfers (Stage 3) use its SSH
        address/user. Falls back to the configured spool_root when a node is not
        separately described (the loopback gate uses inline results, so the SSH
        fields are unused there)."""
        rec = None
        if isinstance(node_allowlist, dict):
            rec = node_allowlist.get(worker_id) or node_allowlist.get(hostname)
        if isinstance(rec, dict):
            return NodeConfig(
                hostname=hostname,
                spool_root=rec.get("spool_root", self.config.spool_root),
                ssh_address=rec.get("ssh_address", ""),
                ssh_user=rec.get("ssh_user", ""))
        return NodeConfig(hostname=hostname, spool_root=self.config.spool_root,
                          ssh_address="", ssh_user="")

    def serve_trial(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Single-trial framed-TCP coordinator server. Binds/listens, accepts
        worker connections over the Phase-2 MinerFramedSocket framing, and wires
        the already-verified handlers together: register_worker (Decision A) ->
        assign_stripes (Blocker 7) -> per-message accept_stripe_message (L1 fence)
        -> record/stage/finalize (Blockers 1/2/4, L8) / handle_stripe_failure
        (Blocker 3 matrix) / process_lease_expiry -> commit_trial or (on terminal
        failure, via the matrix) abort_trial (L3/L7). Runs one trial to a terminal
        state and returns a real result dict. NEVER raises NotImplementedError.

        Testability: pass a pre-bound+listening `context['listen_sock']` (bind
        port 0) so a harness can drive real loopback workers on an ephemeral port;
        otherwise binds config.miner_host:miner_port. The bound address is stashed
        on self.bound_addr."""
        run_id = context["run_id"]
        # [§4.3 ADMISSION LIVENESS — Beta Ruling 1] ADMISSION IS BOUNDED EVEN
        # THOUGH EXECUTION IS NOT. `serve_timeout` stays None by Beta's earlier
        # correction (a multi-billion-seed scan exceeds any wall clock), so before
        # this repair there was NO finite bound on "waiting for the fleet to show
        # up": fewer than expected_workers daemons meant the loop accepted
        # connections forever with no assignment, no dispatch, no error and no
        # timeout. This bounds ONLY the wait for admission, never the work. 180s
        # matches the existing PWC readiness window
        # (persistent_worker_coordinator.py:826 and :864,
        # `_tcp_wait_ready(..., timeout_s=180.0)`), so the two backends agree on
        # how long a fleet is allowed to take to come up.
        #
        # RESOLVED AND VALIDATED FIRST, before the dataset digest, the trial
        # context or the listening socket: a misconfigured admission window is a
        # liveness defect, so it must be refused before the run can start waiting.
        _admission_raw = context.get("worker_admission_timeout",
                                     DEFAULT_WORKER_ADMISSION_TIMEOUT)
        try:
            worker_admission_timeout = float(_admission_raw)
        except (TypeError, ValueError):
            # Notably None, which by analogy with serve_timeout=None would read as
            # "disable the bound" — the one meaning this knob must never carry.
            worker_admission_timeout = float("nan")
        # FAIL CLOSED on a value that would restore the defect. None/0/negative/inf
        # are exactly the shapes that turn the bounded admission wait back into the
        # silent hang this repair exists to remove, so they are refused HERE rather
        # than honoured into an unreachable failure matrix.
        if not (worker_admission_timeout > 0.0
                and math.isfinite(worker_admission_timeout)):
            raise ValueError(
                "worker_admission_timeout must be a POSITIVE FINITE number of "
                f"seconds (got {context.get('worker_admission_timeout')!r}) for "
                f"run {run_id!r}. A non-positive, absent-by-None or infinite "
                "admission window reinstates the §4.3 silent hang: the trial would "
                "wait for a fleet that never arrives with no assignment, no "
                "dispatch and no terminal failure. Bound the ADMISSION wait; "
                "execution stays unbounded via serve_timeout=None."
            )
        # [ATTEMPT-6 PART B] THE FOUR BOUNDED-SERVICE TERMS, RESOLVED AND
        # FAIL-CLOSED VALIDATED IN THE SAME PLACE AND THE SAME SHAPE AS THE
        # ADMISSION WINDOW ABOVE — before the dataset digest, before the trial
        # context, before the listening socket. R3 declares them fail-closed
        # validated; this is where that becomes true in code rather than in prose.
        def _positive_finite(name, raw, why):
            try:
                value = float(raw)
            except (TypeError, ValueError):
                value = float("nan")            # notably None
            if not (value > 0.0 and math.isfinite(value)):
                raise ValueError(
                    f"{name} must be a POSITIVE FINITE number of seconds (got "
                    f"{raw!r}) for run {run_id!r}. {why}")
            return value

        drain_budget = _positive_finite(
            "drain_budget_seconds",
            context.get("drain_budget_seconds", DEFAULT_DRAIN_BUDGET_SECONDS),
            "None/0/negative/inf are exactly the values that restore the "
            "unbounded cumulative drain: attempt 5 spent 940.9 s inside ONE "
            "iteration with no time term anywhere, so the control plane — lease "
            "expiry, admission, dispatch, stage advance — did not run.")
        admission_drain_budget = _positive_finite(
            "admission_drain_budget_seconds",
            context.get("admission_drain_budget_seconds",
                        DEFAULT_ADMISSION_DRAIN_BUDGET_SECONDS),
            "An unbudgeted priority drain moves monopolization one queue upward: "
            "the registration channel would then be able to starve the control "
            "plane, and a reconnect storm is a legal input.")
        inbound_saturation_budget = _positive_finite(
            "inbound_saturation_budget_seconds",
            context.get("inbound_saturation_budget_seconds",
                        DEFAULT_INBOUND_SATURATION_BUDGET_SECONDS),
            "`S` bounds how long a reader may wait on a full bounded `inbound`. "
            "Unbounded, a wedged coordinator grows memory without limit; zero "
            "restores the ungoverned single-shot shed this repair removes.")
        self._inbound_saturation_budget_s = inbound_saturation_budget
        # `A_max` — [binding detail 2] AN INTEGER >= 1, OR FAIL CLOSED. The
        # progress proof requires AT LEAST ONE eligible disposition attempt per
        # admission turn; `A_max = 0` would silently restore admission starvation
        # while every other term still looked correctly configured.
        _amax_raw = context.get("admission_max_dispositions",
                                DEFAULT_ADMISSION_MAX_DISPOSITIONS)
        if isinstance(_amax_raw, bool) or not isinstance(_amax_raw, int):
            _amax_ok = False
        else:
            _amax_ok = _amax_raw >= 1
        if not _amax_ok:
            raise ValueError(
                f"admission_max_dispositions must be an INTEGER >= 1 (got "
                f"{_amax_raw!r}) for run {run_id!r}. The progress floor of the "
                f"admission service is ONE disposition per turn whenever the "
                f"channel is non-empty; a value below 1 — or a float, or None — "
                f"silently restores admission starvation, which is the condition "
                f"the whole registration-priority mechanism exists to remove.")
        admission_max_dispositions = int(_amax_raw)
        # Attribution thresholds for the two residuals the recurrence names. They
        # default to `D`, so an event that could plausibly breach the bound names
        # itself the first time it happens rather than becoming the next
        # 940-second mystery.
        msg_slow_threshold = float(
            context.get("msg_slow_threshold", drain_budget))
        k_slow_threshold = float(
            context.get("k_slow_threshold", drain_budget))
        family_name = context.get("family_name") or context.get("prng_base") or ""
        phase = int(context.get("phase", context.get("workflow_phase", 1)))
        total_seeds = int(context["total_seeds"])
        # [MINER SEED-START R1] The origin of every stripe this trial creates. Read
        # from the context with NO default and checked BEFORE the dataset digest, the
        # trial context and the listening socket, so a context that does not carry
        # the start (a caller that bypassed run_trial_miner) is refused instead of
        # being partitioned from 0. It reaches the one place stripes are created,
        # `assign_stripes(..., base_start=...)` below; retries, lease expiry and
        # re-placement re-claim those same rows and never re-partition.
        base_start = context.get("seed_start")
        if (isinstance(base_start, bool) or not isinstance(base_start, int)
                or base_start < 0):
            raise ValueError(
                f"serve_trial: context['seed_start'] must be an explicit non-negative "
                f"int (got {base_start!r}) for run {run_id!r}; stripes are never "
                f"partitioned from a defaulted origin.")
        residues = context["residues"]
        dataset_path = context["dataset_path"]

        # dataset_sha256 is coordinator-resolved ONCE and reused for every assign.
        # [S172 Phase 6-P0.5 §2.1] "ONCE" used to mean once per TRIAL — serve_trial
        # is entered once per Optuna trial, so this line re-hashed the file between
        # trials and a mid-study scrape silently split the study across two
        # datasets. It now resolves from the RUN-START FREEZE when this path is the
        # frozen one, so the identity is fixed for the whole run and a pointer that
        # moves mid-run cannot change it (requirement 7).
        dataset_sha256 = resolve_dataset_sha256(dataset_path)

        # D0 (Blocker 2 + REV4): persist the trial-GLOBAL immutable context ONCE per
        # run_id — BEFORE any window_size/window_anchor coercion, stripe
        # assignment, or
        # dispatch. build_trial_context_from_serve projects it with NO fallback
        # substitution: a missing mandatory field (prng_base / skip_min / skip_max /
        # window_size / window_anchor / generator_phase / thresholds) fails
        # closed HERE with MinerMetadataError,
        # never as a fabricated 1/0/family_name AND never as a raw int(None) TypeError
        # in the window-param coercions below (REV4: those coercions previously ran
        # first and crashed on an omitted value instead of failing closed cleanly).
        # dataset_sha256 (just computed) and residue_sha256 (the SAME sha256_residues
        # the assign payload uses) are COPIED, not recomputed. Every published manifest
        # is reconstructed from this row + the stripe's persisted phase/family_name, so
        # trial-global metadata is identical across the run and immutable after
        # creation. Compare-and-insert, so a restart's re-serve with an identical
        # context is idempotent and a conflicting one fails closed.
        trial_ctx = build_trial_context_from_serve(
            context, dataset_sha256, sha256_residues(residues))
        self.ledger.set_trial_context(run_id, trial_ctx)

        # Trial-global window params come from the VALIDATED projection (already
        # int-coerced and guaranteed non-None by the guard above) — NEVER re-fabricated
        # from raw context via int(context.get(..., 1/0)).
        window_size = trial_ctx["window_size"]
        sessions = trial_ctx["sessions"]
        window_anchor = trial_ctx["window_anchor"]
        generator_phase = trial_ctx["generator_phase"]
        # [ADMISSION BINDING] Still ONE binding of expected_workers, still never
        # reduced dynamically, still derived from the pool size the caller
        # requested — but the frozen execution set, when one exists, is now the
        # authority over that request instead of a second opinion beside it.
        # See `_execution_set_expected_workers` for the defect this closes. The
        # 180s admission window, serve_timeout=None and the Blocker-3 matrix are
        # untouched: what changes is the NUMBER the window waits for, not the
        # window, and not what happens when it expires.
        # NOTE exactly ONE `context.get("worker_pool_size", ...)` read, here.
        # The §4.3 liveness gate counts worker_pool_size CODE sites to prove its
        # unit semantics did not change; a second read for logging would move
        # that count. The requested value is echoed by
        # `execution_set.admission_expectation`, which has it in hand anyway.
        expected_workers, _admission_source = _execution_set_expected_workers(
            int(context.get("worker_pool_size", 1) or 1))
        logger.info("[ADMISSION] run %s: expected_workers=%d (source=%s)",
                    run_id, expected_workers, _admission_source)
        node_allowlist = context.get("node_allowlist")
        poll = float(context.get("serve_poll", 0.1))
        # Production-timeout correction (Beta): the serve/trial timeout is UNBOUNDED
        # by default (a real multi-billion-seed scan far exceeds any fixed 30s), and
        # enforced ONLY when explicitly configured. A None timeout means run until a
        # terminal state; the gates inject their own short timeout.
        _timeout_raw = context.get("serve_timeout", None)
        trial_timeout = None if _timeout_raw is None else float(_timeout_raw)
        # Defect 6 (C3): a per-connection read deadline. A connection that connects
        # but never completes a full frame (silent, or header + partial body) is
        # dropped after this many seconds so it can never wedge registration /
        # dispatch / the timeout loop. Registered workers are exempt (they may idle).
        read_deadline = float(context.get("serve_read_deadline", 15.0))

        listen_sock = context.get("listen_sock")
        # [U-34 (b), design v6] ALLOCATION MODE, OFF BY DEFAULT: the context key is
        # absent on every existing route, so `_alloc` is None and every line below
        # behaves as before. With an allocation, the trial serves on the
        # allocation's held, NON-BLOCKING listener (the accept fence, v6 4.2 step 2
        # (a)); the coordinator never imports miner/allocation.py (v6 2.1) and only
        # calls methods on the object it is handed.
        _alloc = context.get("allocation")
        if _alloc is not None:
            listen_sock = _alloc.listener
        own_listen = listen_sock is None
        if own_listen:
            listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listen_sock.bind((self.config.miner_host, self.config.miner_port))
            listen_sock.listen(max(8, expected_workers + 2))
        if _alloc is None:
            listen_sock.settimeout(poll)
        self.bound_addr = listen_sock.getsockname()
        _gate = (None if _alloc is None else _alloc.trial_gate(
            run_id, expected_workers, worker_admission_timeout,
            frame_stamp_attr=FRAME_ARRIVAL_ATTR))
        self._alloc_gate = _gate
        _reserved: Optional[Dict[str, Any]] = None
        self._alloc_trial_result: Dict[str, Any] = {}

        fs_by_sock: Dict[Any, MinerFramedSocket] = {}     # rawsock -> framed
        worker_by_sock: Dict[Any, str] = {}               # rawsock -> worker_id
        wconn_by_worker: Dict[str, WorkerConnection] = {}
        fs_by_worker: Dict[str, MinerFramedSocket] = {}
        registered: List[str] = []
        dispatched: set = set()
        # Defect 6 (C3): each accepted connection gets its OWN reader thread doing
        # blocking frame reads into a bounded inbound queue; the serve loop only ever
        # DRAINS that queue (never a blocking recv on the dispatch thread), so one
        # slow/silent/partial connection cannot stall the others, the assignment
        # logic, or the timeout loop. conn_meta tracks liveness for the read deadline.
        import queue as _queue
        inbound: "_queue.Queue" = _queue.Queue(maxsize=1024)
        # [ATTEMPT-6 §8.2.3] THE EMERGENCY CONTROL CHANNEL. `SimpleQueue`, not
        # `Queue`: `put` is unbounded and never blocks, so there is no `Full` to
        # handle and no second saturation to reason about. Consumed at the TOP of
        # the loop, in the same band as the other trial-terminal tests.
        emergency: "_queue.SimpleQueue" = _queue.SimpleQueue()
        # [ATTEMPT-6 §8.6.3] THE ADMISSION CHANNEL. Also a `SimpleQueue`, and for
        # the same reason: bounding it would reintroduce a `Full` case on the
        # control path. Nothing is ever dropped — an undrained REGISTER simply
        # waits for the next iteration's bounded service turn.
        admission: "_queue.SimpleQueue" = _queue.SimpleQueue()
        reader_stop = threading.Event()
        reader_threads: Dict[Any, threading.Thread] = {}
        conn_meta: Dict[Any, Dict[str, Any]] = {}   # rawsock -> {connect, registered}
        # [ATTEMPT-6 §8.3.3] rawsock -> ConnState. Created on the same line as
        # `conn_meta[csock]` and popped on the same three lines, so
        # `|conn_state| == |conn_meta|` holds by construction and a forgotten pop
        # reds a gate instead of leaking.
        conn_state: Dict[Any, "ConnState"] = {}
        # Defect 6: the workflow's family/phase STAGES. `family_name`/`phase`
        # overrides (used by the gate) collapse to one stage; otherwise the trial
        # runs all stages resolved from prng_base + test_both_modes.
        workflow_stages = context.get("workflow_stages") or [(family_name, phase)]
        stage_idx = 0
        stage_assigned = False
        # [DEFECT A §15] REGISTERED-vs-RECONNECTED is a within-trial distinction.
        self._registration_generation = {}
        # [S172 STAGING-CAPACITY AMENDMENT §1.2] the whole-trial retention preflight
        # is a TRIAL-scoped decision, so it is latched here, not per stage.
        retention_preflighted = False
        # [§4.3] Admission-window state. `admission_stage_idx` is the STAGE the
        # current window belongs to, and is the ONLY thing that can re-arm it —
        # which is how "reset only at a genuine new-stage boundary" is enforced
        # structurally rather than by convention. Nothing in the connect/register/
        # drop/quarantine paths touches these two names, so a worker connecting,
        # disconnecting or flapping cannot extend the window.
        admission_stage_idx: Optional[int] = None
        admission_started_at: Optional[float] = None
        # [S172 D6] set ONLY by the fail-closed provenance gate below.
        # Default False: a run that never reached the gate is NOT validated,
        # and downstream refuses it. Absence is never neutral.
        provenance_validated = False
        # [ATTEMPT-6 M-2] Did the PREVIOUS drain end knowing more inbound was
        # waiting? False at entry — an unstarted loop knows of no backlog, so the
        # first iteration takes the ordinary idle poll.
        backlog_known = False
        start = time.time()
        # [S172-BP §4] the trial clock the staging-throughput series is measured
        # against (jobs completed / elapsed).
        with self._bp_lock:
            self._bp["trial_started_at"] = start

        def _eligible():
            if _gate is not None:
                # v6 3.5 [v6 Q3]: in allocation mode the CONFIRMED set, judged on
                # the connection each worker id is currently bound to.
                return [w for w in wconn_by_worker.values()
                        if not w.quarantined and w.worker_id in fs_by_worker
                        and _gate.is_confirmed(fs_by_worker[w.worker_id].sock)]
            return [w for w in wconn_by_worker.values() if not w.quarantined]

        def _terminal() -> bool:
            trial = self.ledger.get_trial(run_id)
            return trial is not None and trial["state"] in ("committed", "aborted")

        def _stage_prefix(i):
            return f"{run_id}__st{i}"

        # [F1 LEASE-ORIGIN REPAIR] Serve-loop instrumentation. Non-behavioural:
        # monotonic clock only, no decision path reads it, and it is emitted once
        # at trial terminal beside the `[S172-BP] summary` it is modelled on.
        _sl = ServeLoopTiming()
        # [ATTEMPT-6 §8.5.2] the per-iteration control-block parts. Every value is
        # one that `stop()` ALREADY measured and now returns, so the composite adds
        # no clock read of its own and the instrument stays monotonic-only.
        _k_parts: Dict[str, float] = {}
        _k_at: Optional[float] = None

        def _emit_control_block():
            """Record one iteration's composite `K_i`, and — on a crossing — ONE
            structured record naming the DOMINANT segment.

            `K_i` must not become the next invisible residual: the design bounds
            `D` and `D_adm` by construction and leaves `M_i`, `K_i` and `m_i` as
            measured runtimes, so the honest treatment of an unbounded term is to
            make every breach name itself. Same idiom as the slow-message record —
            loud once, never per-iteration."""
            if not _k_parts:
                return
            composite = sum(_k_parts.values())
            _sl.note_control_block(composite, at=_k_at)
            if composite > k_slow_threshold:
                _sl.slow_control_events += 1
                dominant = max(_k_parts.items(), key=lambda kv: kv[1])
                logger.warning(
                    "[S172-SL] slow_control %s",
                    json.dumps({
                        "event": "SLOW_CONTROL",
                        "run_id": run_id,
                        "composite_s": round(composite, 6),
                        "threshold_s": k_slow_threshold,
                        "dominant_segment": dominant[0],
                        "dominant_s": round(dominant[1], 6),
                        "parts": {k: round(v, 6) for k, v in _k_parts.items()},
                        "stage_idx": stage_idx,
                        "stage_assigned": stage_assigned,
                        "at": _k_at,
                    }, default=str, sort_keys=True))

        try:
            while not _terminal():
                now = time.time()
                _sl.tick(now)
                # [ATTEMPT-6 §8.5.2] CLOSE THE PREVIOUS ITERATION'S COMPOSITE
                # `K_i` — for exactly the reason `tick()` closes the previous
                # iteration here rather than at the bottom: the body has many
                # `continue`s, and a composite recorded at the bottom would be
                # missing from precisely the iterations that took an early exit.
                # A composite maximum is NOT derivable from six independent
                # per-segment maxima, and the composite is the term the recurrence
                # names, so without it a single 200-second expiry pass would appear
                # only as `expiry_max=200.0` with no instant and no counts.
                _emit_control_block()
                _k_parts = {}
                _k_at = now
                # [U-34 (b), v6 4.2 step 2 (c) [v6 Q4b]] allocation mode only: on
                # CLOSING the loop stops calling select/accept and leaves through
                # `fail_trial` with the ORIGINAL cause (the first close trigger).
                if _gate is not None and _gate.closing():
                    _trig = _alloc.first_trigger() or "allocation_closing"
                    self.fail_trial(
                        run_id, reason=f"allocation closing: {_trig}",
                        terminal=TerminalRecord(
                            terminal_class=_trig,
                            reason=f"allocation {_alloc.allocation_id} closing: {_trig}"))
                    continue
                # [ATTEMPT-6 §8.2.3] THE EMERGENCY CHANNEL, FIRST — in the same
                # band as the other trial-terminal tests and before the capacity
                # timeout below. CARD-3: the FIRST event fail-closes the trial, so
                # `_terminal()` is true on the next pass and at most ONE event is
                # ever ACTED ON; residual events are drained and counted at
                # teardown, never discarded silently.
                #
                # `fail_trial` is called WITHOUT `now=` deliberately: the six
                # shared-clock consumers of this loop's `now` are an audited set
                # (the F1 lease-origin repair computes them from source), and a
                # terminal raised by a reader thread is timestamped by
                # `fail_trial`'s own clock rather than by an iteration clock that
                # may be older than the event it is describing.
                try:
                    _emerg = emergency.get_nowait()
                except _queue.Empty:
                    _emerg = None
                if _emerg is not None:
                    with self._bp_lock:
                        self._bp["emergency_events_acted_on"] += 1
                    _emerg_reason = self.inbound_saturation_terminal_reason(_emerg)
                    logger.error("[S172-BP] emergency_terminal run=%s %s",
                                 run_id, _emerg_reason)
                    self.fail_trial(
                        run_id, reason=_emerg_reason,
                        terminal=TerminalRecord(
                            terminal_class=_emerg.get(
                                "terminal_class", TC_INBOUND_SATURATION_TIMEOUT),
                            reason=_emerg_reason,
                            worker_id=(_emerg.get("worker_id")
                                       if _emerg.get("worker_id") != RX_UNOBSERVED
                                       else None)))
                    continue

                if trial_timeout is not None and now - start > trial_timeout:
                    # Defect 5: terminal abort routed OFF the dispatch loop.
                    self.fail_trial(
                        run_id, reason="serve_trial timeout",
                        terminal=TerminalRecord(
                            terminal_class=TC_SERVE_TIMEOUT,
                            reason=(f"serve_trial exceeded its configured "
                                    f"serve_timeout of {trial_timeout}s "
                                    f"(elapsed {now - start:.1f}s)")))
                    continue

                # [S172-BP §1.5] THE BOUNDED CAPACITY TIMEOUT — the ONE permitted
                # trial-terminal path for a capacity wait. Called DIRECTLY, never
                # through handle_stripe_failure / the matrix, because the terminal
                # reason must be a coordinator/infrastructure condition (Beta §1).
                # Measured from the OLDEST currently-paused connection's entry
                # time, so a long queue of short pauses cannot trip it.
                if self.staging_capacity_timeout_expired(now):
                    _reason = self.staging_capacity_timeout_reason(now)
                    logger.error("[S172-BP] capacity_timeout run=%s %s",
                                 run_id, _reason)
                    with self._bp_lock:
                        self._bp["capacity_timeout_terminations"] += 1
                    self.fail_trial(
                        run_id, reason=_reason, now=now,
                        terminal=TerminalRecord(
                            terminal_class=TC_STAGING_CAPACITY_TIMEOUT,
                            reason=_reason))
                    continue

                # --- accept new connections (no blocking read on the loop) ---
                # [ATTEMPT-6 M-2] THE ACCEPT POLL IS FOLDED INTO THE SAME BUDGET.
                # The accept `select` blocked the FULL poll on essentially every
                # iteration of attempt 5 (accept_total ~= 1230 s / 12,300
                # iterations ~= 100.0 ms, which is `serve_poll` exactly), so
                # cutting the drain short without this multiplies a fixed ~100 ms
                # cost across many more iterations — ~30% of ingestion throughput,
                # which is how an operator ends up raising `D` until the bound
                # stops being a bound. The loop now blocks for `poll` exactly when
                # it has nothing to do, which is the only time blocking was ever
                # the point: when the PREVIOUS drain ended on its deadline (or on
                # the count guard) the loop already knows more inbound is waiting.
                _t = _sl.start()
                _accept_timeout = 0.0 if backlog_known else poll
                try:
                    readable, _, _ = select.select([listen_sock], [], [],
                                                   _accept_timeout)
                except (OSError, ValueError):
                    readable = []
                    if _gate is not None and _gate.closing():
                        time.sleep(poll)   # v6 [v5.1 R4] fallback: never spin
                if readable:
                    if _gate is None:
                        try:
                            csock, _ = listen_sock.accept()
                        except (socket.timeout, OSError):
                            csock = None
                    else:
                        # v6 4.2 step 2 (a) THE ACCEPT FENCE: state check, one
                        # non-blocking accept and the registry insert, under the
                        # allocation lock; the wrap after it.
                        csock = _alloc.fence_accept(listen_sock)
                        if csock is not None and not _alloc.prepare_accepted(csock):
                            csock = None   # [s352a G7] closed by the reaper
                    if csock is not None:
                        cfs = MinerFramedSocket(csock)
                        fs_by_sock[csock] = cfs
                        conn_meta[csock] = {"connect": now, "registered": False}
                        # [ATTEMPT-6 binding detail 1] The run-scoped correlation
                        # token is assigned HERE, when the connection is accepted,
                        # and is carried by every record this connection produces.
                        _cstate = ConnState(self.next_connection_id(run_id))
                        conn_state[csock] = _cstate
                        th = threading.Thread(
                            target=self._conn_reader_loop,
                            # [S172-BP §1.2] worker_by_sock lets the reader name
                            # the identity it is pausing, which is what the §1.4
                            # lease exemption keys on. Read-only from the reader.
                            args=(cfs, csock, inbound, reader_stop, worker_by_sock),
                            # [ATTEMPT-6] The ConnState is passed BY REFERENCE,
                            # exactly as `worker_by_sock` already is, so the
                            # reader's lifetime holds its own reference and
                            # popping the dict cannot race the reader's read.
                            kwargs={"conn_state": _cstate,
                                    "emergency": emergency,
                                    "admission": admission,
                                    "run_id": run_id,
                                    "saturation_budget_s":
                                        inbound_saturation_budget},
                            name="miner-conn-reader", daemon=True)
                        reader_threads[csock] = th
                        th.start()
                _sl.stop("accept", _t)

                # --- bounded ADMISSION service (§8.6.3) -----------------------
                # Drained AFTER the emergency channel and BEFORE the budgeted
                # inbound drain, with its OWN bounded service discipline of
                # exactly the same structural shape — so the property is proved
                # once and reused rather than invented twice.
                #
                # BOTH DIRECTIONS ARE BOUNDED, and that is the whole point:
                #   REGISTER cannot be starved by result backlog  <- P-1 + channel
                #   REGISTER priority cannot starve the control plane <- D_adm+A_max
                #
                # THE DEADLINE IS TESTED ONLY FROM THE SECOND DISPOSITION (R3.2).
                # Testing it first guarantees no progress at all: one registration
                # whose ledger write exceeds `D_adm` leaves the deadline already
                # expired at the next turn's first test, and the channel would be
                # serviced at FEWER than one disposition per turn. `A_max` is a
                # MAXIMUM, never a guaranteed service rate; ONE disposition is the
                # progress FLOOR, and the turn's contribution is
                # `<= D_adm + at most one overrun registration` — deliberately the
                # same shape as the data drain's `D + one in-flight message`.
                _t = _sl.start()
                _adm_deadline = time.perf_counter() + admission_drain_budget
                _adm_done = 0
                while _adm_done < admission_max_dispositions:
                    if _adm_done > 0 and time.perf_counter() >= _adm_deadline:
                        break
                    try:
                        _adm_token, _adm_sock, _adm_msg = admission.get_nowait()
                    except _queue.Empty:
                        break
                    try:
                        if _adm_sock in fs_by_sock:
                            self._serve_register_frame(
                                _adm_msg, _adm_sock, node_allowlist, fs_by_sock,
                                worker_by_sock, wconn_by_worker, fs_by_worker,
                                registered, conn_meta, reader_threads,
                                stage_idx=stage_idx, stage_assigned=stage_assigned,
                                eligible_fn=_eligible, conn_state_by_sock=conn_state)
                    finally:
                        # The fence releases on DISPOSITION — including the
                        # already-reaped case, which is a disposition too. A
                        # reader parked on a token nobody will ever dispose of is
                        # the wedge this `finally` exists to make impossible.
                        self.note_register_disposition(_adm_token)
                    _adm_done += 1
                if _adm_done:
                    with self._bp_lock:
                        self._bp["admission_dispositions_total"] += _adm_done
                        self._bp["admission_dispositions_max_per_iteration"] = max(
                            self._bp["admission_dispositions_max_per_iteration"],
                            _adm_done)
                    _sl.note_admission_dispositions(_adm_done)
                _sl.stop("admission", _t)

                # --- drain complete frames from the bounded inbound queue ---
                # [S172-BP §4] inbound-queue occupancy high-water, sampled at the
                # moment of maximum backlog (before the drain).
                # [ATTEMPT-6 Q-4] …and AGAIN inside the drain, per message. During
                # attempt 5's 940.971 s iteration this sample was taken exactly
                # ONCE: the reported 979 was the depth at that top-of-loop instant
                # and the gap to the hard 1024 was unmeasured for 940 seconds.
                _t = _sl.start()
                self.note_inbound_occupancy(inbound.qsize())
                # [ATTEMPT-6 M-1] THE MONOTONIC DRAIN DEADLINE replaces the pure
                # count bound. `perf_counter`, never `time.time()`: a system-clock
                # step must not be able to manufacture or destroy a turn. The 256
                # count is RETAINED as a secondary ceiling — it costs nothing, it
                # keeps a pathological zero-cost-message flood from spinning the
                # drain without ever crossing the deadline, and deleting it would
                # be gratuitous. THE BOUND IS THE DEADLINE; THE COUNT IS A GUARD.
                _drain_deadline = time.perf_counter() + drain_budget
                drained = 0
                _drain_stop = "empty"
                # [MP-1 §B] THIS PASS'S SERVICING CENSUS. `_pass_seq` is the
                # pass ordinal a per-connection row records so "serviced in 3 of
                # the last 100 passes" is a measurement rather than a guess;
                # `_pass_conns` is the set of DISTINCT connections this pass
                # reached, which is the direct test of the primary hypothesis
                # (a pass that services only the head of the connection set).
                # `len(conn_state)` is the live set at the START of the pass —
                # read once, so a connection accepted mid-pass cannot make the
                # denominator move underneath the numerator.
                _pass_seq = self.next_drain_pass()
                _pass_conns: set = set()
                _pass_live = len(conn_state)
                # [s352a G1, s398a X1] allocation mode: the latest arrival stamp
                # dequeued this pass PER CONNECTION (never one max over all
                # connections: readers' puts interleave out of stamp order).
                _pass_max_arr: Dict[Any, float] = {}
                while True:
                    if drained >= DRAIN_COUNT_GUARD:
                        _drain_stop = "count_guard"
                        break
                    _remaining = _drain_deadline - time.perf_counter()
                    if _remaining <= 0.0:
                        _drain_stop = "deadline"
                        break
                    try:
                        # [S172-BP AMENDMENT F1-R2a] the credit token rides with
                        # the envelope; `None` for every ordinary message.
                        # [ATTEMPT-6 §1.4 hop 1] FIVE fields: the fifth is the
                        # reader-exit record, `None` on every ordinary message
                        # exactly as the credit token is on every non-credited one.
                        #
                        # [R2.3] THE FIRST GET RESPECTS THE REMAINING BUDGET. With
                        # `D` below `poll` and an empty queue the old
                        # `timeout=poll if drained == 0 else 0` blocked ~0.10 s
                        # having handled NO message at all — a wait that is neither
                        # `D` nor "one in-flight message", so the structural claim
                        # was false for every `D < poll`. The CLOCK enforces the
                        # property now; a `D >= poll` config relationship was
                        # rejected because a relationship holds by inference and
                        # needs a validator a future edit can weaken, whereas a
                        # monotonic read holds by construction.
                        # `max(0.0, …)` because `Queue.get` rejects a negative
                        # timeout and the deadline can be fractionally past by the
                        # time this line runs.
                        if drained == 0:
                            _get_timeout = (0.0 if backlog_known
                                            else min(poll, max(0.0, _remaining)))
                        else:
                            _get_timeout = 0.0
                        kind, rawsock, msg, credit_id, reader_exit = inbound.get(
                            timeout=_get_timeout)
                    except _queue.Empty:
                        _drain_stop = "empty"
                        break
                    drained += 1
                    self.note_inbound_occupancy(inbound.qsize())
                    if _gate is not None:
                        _arr = getattr(msg, FRAME_ARRIVAL_ATTR, None)
                        if _arr is not None and (rawsock not in _pass_max_arr
                                                 or _arr > _pass_max_arr[rawsock]):
                            _pass_max_arr[rawsock] = _arr
                    # [MP-1 §B] PER-CONNECTION DRAIN SERVICE, recorded on the
                    # SAME line band as the dequeue counter and for the same
                    # reason: the envelope has demonstrably left `inbound`, and
                    # every disposition below — fence, already-reaped, dispatch
                    # — is a disposition of a frame this connection's slot WAS
                    # serviced for. Counting it only on the accepted path would
                    # make a connection whose frames are all fenced look
                    # unserviced, which is the opposite of the truth.
                    _mp1_cs = conn_state.get(rawsock)
                    _mp1_cid = (None if _mp1_cs is None
                                else _mp1_cs.connection_id)
                    _pass_conns.add(_mp1_cid or RX_UNOBSERVED)
                    self.note_drain_service(
                        _mp1_cid, worker_by_sock.get(rawsock),
                        position=drained, pass_seq=_pass_seq)
                    # [MP-1] …and the frame's CLASS, keyed by nothing but the
                    # class. `kind == "eof"` is a reader-generated envelope, not
                    # a protocol message, and is counted as its own class so it
                    # cannot inflate any message count. This is the census that
                    # closes `heartbeats_accepted = 0`: a heartbeat carrying no
                    # `current_stripe_id` is invisible to every stripe-keyed
                    # counter in the H1/H2 inventory, and reads exactly like a
                    # heartbeat that was never sent.
                    self.note_drain_frame_class(
                        "eof" if kind == "eof"
                        else getattr(msg, "message_type", None),
                        stripe_id=(None if kind == "eof"
                                   else self.frame_stripe_id(msg)))
                    # [R1-B] DEQUEUE, counted the instant the envelope leaves
                    # `inbound` — BEFORE the identity fence, the already-reaped
                    # check and the dispatch, because all three are dispositions
                    # of a frame that has demonstrably left the queue. Counting
                    # it only on the accepted path would leave a fenced frame
                    # permanently "pending" and manufacture a backlog.
                    if kind == "msg":
                        self.note_stripe_frame_dequeued(
                            run_id, self.frame_stripe_id(msg),
                            token=self.frame_token(msg))
                    if kind == "eof":
                        # [S172-BP AMENDMENT F1-R] disposition (iv): the connection
                        # terminated. `inbound` is FIFO, so a credited envelope that
                        # was actually delivered has ALREADY been dispatched (and
                        # cleared) above this eof — this therefore only fires for
                        # the undispatched-and-gone case, where nothing else will
                        # ever dispose of the reservation.
                        self._release_resume_credit(rawsock, delivered=False,
                                                    disposition="eof")
                        # Defect 3 (C5): a disconnected worker is evicted from the
                        # eligible pool (wconn_by_worker / connections / registered).
                        # [ATTEMPT-6] `reader_exit` is the record the reader built
                        # AT ITS OWN EXIT and put on this eof — so
                        # `WORKER_DISCONNECTED` states the cause instead of leaving
                        # it to be reconstructed 12 hours later from ledger row
                        # shapes. No close intent is passed: an eof-triggered drop
                        # is the CONSEQUENCE of a reader exit, never an independent
                        # coordinator decision to terminate the session.
                        self._drop_conn(rawsock, fs_by_sock, worker_by_sock,
                                        fs_by_worker, wconn_by_worker, registered,
                                        stage_idx=stage_idx,
                                        stage_assigned=stage_assigned,
                                        eligible_fn=_eligible,
                                        conn_state=conn_state.get(rawsock),
                                        reader_exit=reader_exit)
                        conn_meta.pop(rawsock, None)
                        _ev_th = reader_threads.pop(rawsock, None)
                        _ev_cs = conn_state.pop(rawsock, None)
                        if _gate is not None:
                            # v6 3.5 row 3; Q9 item 4 (evicted reader kept, A26)
                            _gate.note_drop(rawsock, "eof")
                            _alloc.discard_socket(rawsock)
                            _alloc.note_evicted_reader(
                                getattr(_ev_cs, "connection_id", None), _ev_th, "eof")
                        continue
                    if rawsock not in fs_by_sock:
                        # [S172-BP AMENDMENT F1-R] disposition (iv) again: the
                        # socket was already reaped, so this envelope is discarded
                        # here rather than dispatched. Same fact, earlier line.
                        if getattr(msg, "message_type", None) == "sub_stripe_result":
                            self._release_resume_credit(
                                rawsock, delivered=True, disposition="conn_dropped")
                        continue   # connection already dropped (reaped/closed)
                    if msg.message_type == "register":
                        # [ATTEMPT-6 §8.6.5] ONE CODE PATH, NOT TWO. The block that
                        # used to be inline here is EXTRACTED — not copied — into
                        # `_serve_register_frame`, so the drain path and the
                        # admission path cannot develop a divergence. A gate asserts
                        # `_serve_register` has exactly one caller.
                        self._serve_register_frame(
                            msg, rawsock, node_allowlist, fs_by_sock,
                            worker_by_sock, wconn_by_worker, fs_by_worker,
                            registered, conn_meta, reader_threads,
                            stage_idx=stage_idx, stage_assigned=stage_assigned,
                            eligible_fn=_eligible, conn_state_by_sock=conn_state,
                            timing=_sl, segment="msg")
                    elif (_gate is not None
                          and msg.message_type == "boundary_ack"):
                        # v6 3.5: allocation mode only. Judged by the frame's
                        # ARRIVAL stamp, on the socket it arrived on.
                        _gate.note_ack(rawsock, worker_by_sock.get(rawsock), msg)
                    else:
                        # Defect 3: the RECEIVING socket's bound identity is
                        # authoritative — pass it, never trust msg.worker_id alone.
                        # [S172-BP AMENDMENT F1-R] through the disposition-bounded
                        # seam: `_serve_dispatch` runs unchanged, and the ingress
                        # reservation is released only AFTER it returns.
                        # [MP-1] THE SUB-PHASE DELTAS, read off THIS THREAD'S
                        # exclusive accumulators across the dispatch. The charge
                        # itself happens far below (`_serve_dispatch` ->
                        # `enqueue_staging`, `_pump_deferred`), so the loop
                        # cannot time it directly; it reads what its own thread
                        # spent there and records it as a nested segment of
                        # `msg`. Exclusive, so a pump nested inside staging is
                        # counted once and `msg` still partitions exactly.
                        _ph0 = self.phase_exclusive_snapshot(
                            SERVE_LOOP_SUBPHASES)
                        _tm = _sl.start()
                        self.dispatch_inbound_result(
                            msg, rawsock, run_id, worker_by_sock.get(rawsock),
                            wconn_by_worker, _eligible, credit_id)
                        _m_elapsed = _sl.stop("msg", _tm)
                        _ph1 = self.phase_exclusive_snapshot(
                            SERVE_LOOP_SUBPHASES)
                        for _pn in SERVE_LOOP_SUBPHASES:
                            _sl.note_subphase(_pn, _ph1[_pn] - _ph0[_pn])
                        # [ATTEMPT-6 M-3] `M_max` BECOMES ATTRIBUTABLE. Before this,
                        # the terminal summary said a message somewhere took 5.974 s
                        # and nothing else — the recurrence's third term was a number
                        # with no identity. One structured record per crossing, loud
                        # once and never per-iteration, so THE NEXT TIME THE BOUND IS
                        # BREACHED, THE BREACH NAMES ITSELF.
                        if (_m_elapsed is not None
                                and _m_elapsed > msg_slow_threshold):
                            _sl.slow_msg_events += 1
                            logger.warning(
                                "[S172-SL] slow_msg %s",
                                json.dumps({
                                    "event": "SLOW_MSG",
                                    "run_id": run_id,
                                    "seconds": round(_m_elapsed, 6),
                                    "threshold_s": msg_slow_threshold,
                                    "message_type": getattr(
                                        msg, "message_type", None),
                                    "worker_id": worker_by_sock.get(rawsock),
                                    "stripe_id": getattr(msg, "stripe_id", None),
                                    "sub_index": getattr(msg, "sub_index", None),
                                    "inbound_qsize": inbound.qsize(),
                                    "stage_idx": stage_idx,
                                }, default=str, sort_keys=True))
                _sl.stop("drain", _t)
                # [ATTEMPT-6 M-4] WHY THE DRAIN STOPPED, counted. A drain that stops
                # on the deadline in normal operation says `D` is too small for the
                # geometry; a drain that NEVER stops on the deadline says the
                # fairness gates are not exercising anything.
                _sl.note_drain_stop(_drain_stop)
                # [MP-1 §B] …AND HOW FAR THAT PASS REACHED. `_pass_live` is the
                # denominator; `RX_UNOBSERVED` is excluded from the numerator
                # because an unresolvable frame is not evidence that a NAMED
                # connection was reached.
                _sl.note_drain_pass(
                    drained,
                    len(_pass_conns - {RX_UNOBSERVED}),
                    _pass_live)
                # [M-2] The loop knows there is more inbound waiting iff this drain
                # ended on a bound rather than on an empty queue.
                backlog_known = _drain_stop in ("deadline", "count_guard")
                if _gate is not None:
                    _gate.note_drain_pass(_drain_stop, _pass_max_arr)   # [s352a G1, s398a X1]
                # [MP-1] THE PERIODIC ATTRIBUTION WINDOW. Emitted HERE — after
                # the drain, on the main path of every iteration that reaches
                # it — rather than inside the MAINTENANCE block, so the series
                # does not develop a hole in exactly the states where a stage is
                # not assigned and the loop is doing something else. Self
                # rate-limited on a monotonic interval; the call is cheap and
                # returns None on every iteration but one in a hundred.
                # The live connection ids are read from `conn_state`, which the
                # serve thread owns, and are what makes an UNSERVICED connection
                # a measured zero instead of an absence.
                self.maybe_emit_serve_loop_window(
                    run_id, _sl, stage_idx=stage_idx,
                    live_connection_ids=[cs.connection_id
                                         for cs in conn_state.values()],
                    inbound_qsize=inbound.qsize())

                # --- read deadline: drop unregistered connections that never
                # completed a frame (silent or partial), so they cannot wedge the
                # loop or hold the timeout hostage (Defect 6 C3) ---
                _t = _sl.start()
                for rawsock, meta in list(conn_meta.items()):
                    if meta["registered"]:
                        continue
                    if now - meta["connect"] > read_deadline:
                        logger.warning(
                            "dropping connection that never completed a frame "
                            "within %.1fs read deadline (Defect 6)", read_deadline)
                        # [ATTEMPT-6 §8.3] A COORDINATOR DECISION, and it now says
                        # so. `_drop_conn` records the intent and emits
                        # `CONNECTION_CLOSE_INTENT` before it touches an identity
                        # map — which is what keeps the fact alive in the ordering
                        # where the reader failed independently first and
                        # `WORKER_DISCONNECTED` is never emitted at all.
                        self._drop_conn(rawsock, fs_by_sock, worker_by_sock,
                                        fs_by_worker, wconn_by_worker, registered,
                                        stage_idx=stage_idx,
                                        stage_assigned=stage_assigned,
                                        eligible_fn=_eligible,
                                        conn_state=conn_state.get(rawsock),
                                        close_intent=CLOSE_INTENT_READ_DEADLINE)
                        conn_meta.pop(rawsock, None)
                        _ev_th = reader_threads.pop(rawsock, None)
                        _ev_cs = conn_state.pop(rawsock, None)
                        if _gate is not None:
                            _gate.note_drop(rawsock, CLOSE_INTENT_READ_DEADLINE)
                            _alloc.discard_socket(rawsock)
                            _alloc.note_evicted_reader(
                                getattr(_ev_cs, "connection_id", None), _ev_th,
                                CLOSE_INTENT_READ_DEADLINE)
                _k_parts["deadline"] = _sl.stop("deadline", _t) or 0.0

                # --- staged assignment of the workflow (Defect 6 multi-family) ---
                # [§4.3 ADMISSION LIVENESS REPAIR — Beta Ruling 1]
                # The pre-repair guard here was
                #     if len(eligible) >= expected_workers and stage_idx < len(...):
                # which put assign_stripes, _dispatch_pending, process_lease_expiry
                # AND the stage advance behind ONE threshold test. With
                # serve_timeout=None that made the Blocker-3 failure matrix
                # unreachable in exactly the situation it exists for: a worker loss
                # that dropped the pool below expected_workers silently stopped
                # lease expiry from being processed, so the dead worker's stripes
                # stayed `claimed` with an expired lease nobody looked at and the
                # trial neither completed nor failed (FLEET_STATE_REQUIREMENTS_v1
                # §4.3).
                #
                # The threshold test is NOT removed — it is MOVED to where it
                # belongs, and given a bound:
                #   * ADMISSION  — reaching expected_workers is a precondition for
                #     ASSIGNING a stage, and is now bounded by
                #     worker_admission_timeout. Failure to reach it is an explicit
                #     fail_trial, not a hang.
                #   * MAINTENANCE — once a stage IS assigned, dispatch, lease
                #     expiry and completion evaluation run unconditionally, so a
                #     mid-run loss reaches the matrix and the matrix decides
                #     (constant phase -> immediate trial failure; hybrid -> the one
                #     reassignment), and finished work still commits.
                # expected_workers is NOT reduced dynamically, worker_pool_size
                # keeps its current meaning, and the matrix itself is untouched.
                if _gate is not None and stage_idx < len(workflow_stages):
                    # v6 3.5 [v6 Q3] the join rule, allocation mode only: the stage
                    # cutoff on QUALIFIED registrations, each one's own ack window,
                    # earliest cause wins on one monotonic clock. "wait" keeps the
                    # stage unassigned; "proceed" leaves `_eligible()` (the
                    # confirmed set) at or above expected_workers, so the bounded
                    # admission block below is reached unchanged and passes.
                    _gd = _gate.decide(stage_idx, stage_assigned)
                    if _gd.kind == "fail":
                        self.fail_trial(
                            run_id, reason=_gd.reason,
                            terminal=TerminalRecord(
                                terminal_class=_gd.terminal_class,
                                reason=_gd.reason, worker_id=_gd.worker_id))
                        continue
                    if _gd.kind == "wait":
                        continue
                eligible = _eligible()
                if stage_idx < len(workflow_stages):
                    fam, ph = workflow_stages[stage_idx]
                    if not stage_assigned:
                        # ---- ADMISSION (bounded) -------------------------------
                        # Arm the window for THIS stage. The identity test is the
                        # enforcement of "reset only at a genuine new-stage
                        # boundary": the window can only be re-armed when stage_idx
                        # actually changes, so churn below the threshold cannot
                        # extend it.
                        if admission_stage_idx != stage_idx:
                            admission_stage_idx = stage_idx
                            admission_started_at = now
                        if len(eligible) < expected_workers:
                            waited = now - admission_started_at
                            if waited > worker_admission_timeout:
                                # Terminal, explicit, and diagnosable: run id,
                                # stage, expected count and eligible count, so
                                # WATCHER gets something to react to instead of an
                                # indefinitely silent trial. fail_trial routes the
                                # abort off the dispatch loop and marks the trial
                                # aborted, which leaves provenance_validated False
                                # -> the integration adapter refuses ingress and
                                # the failure propagates terminally.
                                self.fail_trial(
                                    run_id,
                                    reason=(
                                        f"worker admission timeout: run {run_id!r} "
                                        f"stage {stage_idx} (family {fam!r}, phase "
                                        f"{ph}) expected {expected_workers} eligible "
                                        f"worker(s), {len(eligible)} admitted after "
                                        f"{waited:.1f}s "
                                        f"(worker_admission_timeout="
                                        f"{worker_admission_timeout:.1f}s)"),
                                    now=now,
                                    terminal=TerminalRecord(
                                        terminal_class=TC_WORKER_ADMISSION_TIMEOUT,
                                        reason=(
                                            f"stage {stage_idx} (family {fam!r}, "
                                            f"phase {ph}) expected "
                                            f"{expected_workers} eligible "
                                            f"worker(s); {len(eligible)} admitted "
                                            f"after {waited:.1f}s "
                                            f"(worker_admission_timeout="
                                            f"{worker_admission_timeout:.1f}s)")))
                            # Short pool and the window is still open (or the trial
                            # is now terminal): this stage is NOT assigned, so there
                            # is nothing to dispatch and no lease to maintain. Keep
                            # accepting registrations.
                            continue
                        # Defect 2 (C4): if NO eligible worker supports this stage's
                        # variant, FAIL THE TRIAL EXPLICITLY — never strand stripes
                        # `pending` forever (which, with the now-unbounded timeout,
                        # would hang the trial).
                        # [R2 §4] Uses the SAME cohort-aware predicate assignment
                        # will use, so this guard and `assign_stripes` can never
                        # disagree — otherwise a stage whose only candidates are
                        # post-freeze joiners would pass here and then strand every
                        # stripe `pending`, which is precisely what this guard
                        # exists to prevent.
                        if not any(self.cohort_eligible(run_id, fam, ph, w)
                                   for w in eligible):
                            self.fail_trial(
                                run_id,
                                reason=f"no eligible worker supports variant {fam!r}",
                                terminal=TerminalRecord(
                                    terminal_class=TC_NO_ELIGIBLE_WORKER,
                                    reason=(f"no worker in the frozen cohort "
                                            f"advertises variant {fam!r} for stage "
                                            f"{stage_idx} (phase {ph}); "
                                            f"{len(eligible)} worker(s) eligible")))
                            continue
                        # [S172 STAGING-CAPACITY AMENDMENT §1.2] TRIAL RETENTION
                        # PREFLIGHT — resolve and enforce the FILE high-water for
                        # the WHOLE planned trial.
                        #
                        # Placed HERE, above assign_stripes, so a trial that cannot
                        # possibly fit creates no stripe rows, claims no stripe,
                        # sends ZERO StripeAssign and generates zero result traffic.
                        # It runs ONCE per trial (not per stage) because the
                        # requirement is a whole-trial quantity: nothing is released
                        # before a successful commit, so every stage's files coexist.
                        # It runs at the FIRST stage because that is the earliest
                        # point at which the eligible set is known — admission has
                        # already completed above.
                        if not retention_preflighted:
                            try:
                                self.preflight_trial_retention(
                                    run_id, workflow_stages, total_seeds, eligible)
                            except StagingRetentionSizingError as _ret_exc:
                                # [R2 §5-B] The SIZING refusal stays primary even
                                # when the refusal record could not be written; any
                                # provenance failure rides inside `_ret_exc` as
                                # secondary evidence and never becomes the reason.
                                logger.error(
                                    "[S172-CAP] TRIAL RETENTION PREFLIGHT FAILED "
                                    "CLOSED — run=%s stages=%r total_seeds=%d "
                                    "eligible=%d: %s",
                                    run_id, workflow_stages, total_seeds,
                                    len(eligible), _ret_exc)
                                self.fail_trial(
                                    run_id,
                                    reason=(f"coordinator_staging_retention_sizing: "
                                            f"{_ret_exc}"),
                                    now=now,
                                    terminal=TerminalRecord(
                                        terminal_class=TC_STAGING_SIZING_FAILURE,
                                        reason=(f"coordinator_staging_retention_"
                                                f"sizing: {_ret_exc}")))
                                continue
                            except StagingPreflightProvenanceError as _prov_exc:
                                # [R2 §5-A] A would-be ADMISSION that cannot record
                                # its own retention decision does not dispatch. This
                                # is a coordinator/infrastructure terminal: direct
                                # fail_trial, never the worker retry matrix, and it
                                # happens before the ceiling is installed, before
                                # the cohort is frozen and before any StripeAssign.
                                logger.error(
                                    "[S172-CAP] TRIAL RETENTION PREFLIGHT FAILED "
                                    "CLOSED ON PROVENANCE — run=%s stages=%r "
                                    "total_seeds=%d eligible=%d: %s",
                                    run_id, workflow_stages, total_seeds,
                                    len(eligible), _prov_exc)
                                self.fail_trial(
                                    run_id,
                                    reason=(f"coordinator_staging_preflight_"
                                            f"provenance: {_prov_exc}"),
                                    now=now,
                                    terminal=TerminalRecord(
                                        terminal_class=TC_STAGING_SIZING_FAILURE,
                                        reason=(f"coordinator_staging_preflight_"
                                                f"provenance: {_prov_exc}")))
                                continue
                            retention_preflighted = True
                        _t = _sl.start()
                        _stage_assignments = self.assign_stripes(
                            run_id, fam, ph, total_seeds, eligible, base_start=base_start,
                            stripe_prefix=_stage_prefix(stage_idx))
                        # [S172-BP §2] SIZE THE DEFERRED BOUND FROM THE RESOLVED
                        # EXECUTION SET — at stage setup, from real geometry, phase
                        # and per-worker caps. Never a hand-maintained constant.
                        # The CONSERVATIVE bound is used because capacity has to be
                        # sized for any assignment the round-robin could still
                        # produce; the spans come from the assignments themselves,
                        # so a short final macro-stripe is not rounded up to
                        # miner_stripe_size.
                        #
                        # [S172-BP AMENDMENT F5] A SIZING FAILURE FAILS CLOSED.
                        # The pre-amendment handler swallowed the exception and let
                        # `staging_deferred_bound()` fall back to
                        # `_derive_bound_from_current_state` — ONE macro-stripe,
                        # phase 1 — which answers a different question and can be
                        # MATERIALLY SMALLER than the stage derivation that just
                        # failed (multi-stripe stages, hybrid caps). That silently
                        # re-armed the very undersized-queue condition this work
                        # exists to remove. The inputs are materialized ONCE at
                        # entry and any derivation exception terminates the trial
                        # DIRECTLY — never the matrix, never a smaller implicit
                        # bound, and BEFORE any result traffic for this stage
                        # (`_dispatch_pending` is below the `continue`).
                        try:
                            _stripe_spans = [int(a["seed_count"])
                                             for a in _stage_assignments]
                            _eligible_records = list(eligible)
                            _exact_rows = [
                                {"stripe_span": a["seed_count"],
                                 "effective_cap": a["effective_cap"],
                                 "phase": ph, "family_name": fam}
                                for a in _stage_assignments
                                if a.get("effective_cap")]
                            self.derive_staging_deferred_bound(
                                _stripe_spans, _eligible_records, ph,
                                family_name=fam)
                            # The EXACT bound for the assignment that was actually
                            # made — logged beside the conservative one so the
                            # 116-vs-136 distinction is visible in every run log,
                            # not only in the tests.
                            # [F1] `claimed`/`queued` are logged beside the bounds
                            # because the EXACT bound is now the burst of the
                            # stripes actually handed out at stage setup, which
                            # under the active-lease scheduler is min(idle workers,
                            # planned stripes) rather than the whole stage. Without
                            # these two counts the `exact` figure would look like a
                            # regression against the pre-amendment logs instead of
                            # the intended consequence of the backlog existing. The
                            # CONSERVATIVE bound is unchanged and still sized over
                            # every planned stripe, so nothing in force shrank.
                            logger.info(
                                "[S172-BP] burst_exact stage=%d family=%s phase=%s "
                                "exact=%d conservative=%d claimed=%d queued=%d",
                                stage_idx, fam, ph,
                                staging_burst_bound_exact(_exact_rows),
                                self._derived_bound_detail.get(
                                    "burst_bound_conservative"),
                                sum(1 for a in _stage_assignments if a.get("claimed")),
                                sum(1 for a in _stage_assignments
                                    if not a.get("claimed")))
                        except Exception as _sizing_exc:      # noqa: BLE001
                            logger.exception(
                                "[S172-BP] STAGING SIZING FAILED CLOSED at stage "
                                "%d — run=%s family=%s phase=%s assignments=%d "
                                "eligible=%d spans=%r caps=%r: the staging "
                                "deferred bound could not be derived, so the "
                                "trial is terminated rather than run on the "
                                "on-demand (one-macro-stripe, phase-1) "
                                "derivation, which can be materially smaller",
                                stage_idx, run_id, fam, ph,
                                len(_stage_assignments), len(eligible),
                                [a.get("seed_count") for a in _stage_assignments],
                                self._central_caps())
                            _sizing_reason = (
                                f"coordinator_staging_sizing: could not derive the "
                                f"staging deferred bound for stage {stage_idx} "
                                f"(family {fam!r}, phase {ph}) — "
                                f"{type(_sizing_exc).__name__}: {_sizing_exc}")
                            self.fail_trial(
                                run_id, reason=_sizing_reason, now=now,
                                terminal=TerminalRecord(
                                    terminal_class=TC_STAGING_SIZING_FAILURE,
                                    reason=_sizing_reason))
                            continue
                        _k_parts["stage_setup"] = _sl.stop("stage_setup", _t) or 0.0
                        stage_assigned = True
                    # ---- MAINTENANCE (unbounded, threshold-free) ---------------
                    # Everything below runs for an ASSIGNED stage regardless of the
                    # current eligible count. `eligible` is still passed to
                    # process_lease_expiry because the matrix needs the CURRENT pool
                    # to pick a reassignment target — a shrunken (even empty) pool is
                    # a legitimate input that the matrix already handles (hybrid with
                    # no alternate -> fail_trial). It is no longer a gate on whether
                    # the matrix runs at all.
                    # [F1 §5] THE HANDOFF PASS. Every maintenance iteration offers
                    # the stage's pending backlog to whichever cohort workers are
                    # compute-idle right now. This is what turns "24 stripes with
                    # no lease" into work: a worker whose StripeComplete was
                    # accepted becomes idle here and takes its next stripe with a
                    # FRESH lease stamped at this instant.
                    #
                    # Deliberately ABOVE `_dispatch_pending`: the scheduler moves
                    # rows into `claimed`, and `_dispatch_pending` sends an assign
                    # for whatever is in `claimed`. Ordering them this way means a
                    # stripe handed off on this pass is also dispatched on this
                    # pass, so a freed worker never idles a whole poll interval.
                    #
                    # Deliberately BELOW the terminal check at the top of the loop
                    # and paired with `claim_stripe`'s own terminal guard (§10):
                    # a trial that aborted earlier in this iteration cannot have
                    # cancelled rows re-armed here.
                    # [F1 LEASE-ORIGIN REPAIR, Beta ruling 2026-08-11] `now=` IS
                    # DELIBERATELY NOT PASSED. `now` is the enclosing iteration's
                    # clock, captured once at the top of the loop and never
                    # refreshed; injecting it here made every lease created on this
                    # pass age with the iteration instead of starting at the
                    # handoff. In attempt 4 that iteration was 272.3 s old when it
                    # reached this line and the two stripes it placed were born
                    # with ~26 s of a 300 s lease left. The scheduler now reads its
                    # own clock immediately before each claim. The loop's `now` is
                    # UNCHANGED and still serves its five non-lease consumers (the
                    # serve timeout, the capacity timeout, the connection read
                    # deadline, the admission window and the failure-record
                    # timestamps) — none of which is a lease origin.
                    # [F1 LEASE-ORIGIN REPAIR] The staleness of the shared loop
                    # clock, measured AT the scheduling pass — the exact quantity
                    # that was 272.3 s in attempt 4. Read-only, monotonic-free of
                    # the lease path, and kept after the repair so the underlying
                    # delay stays visible rather than being silently absorbed.
                    # [R1.3] `now` is passed as the wall-time LABEL ONLY. The age
                    # itself is derived inside the instrument from its own
                    # monotonic mark: adding `time.time()` here put a production
                    # wall-clock read in the loop solely to feed an instrument that
                    # claims to be monotonic-only.
                    _sl.note_loop_now_age(now)
                    _t = _sl.start()
                    _placed = self.schedule_pending_stripes(
                        run_id, fam, ph, eligible,
                        stage_prefix=_stage_prefix(stage_idx))
                    _k_parts["schedule"] = _sl.stop("schedule", _t) or 0.0
                    # [H1/H2 §D] THE CLAIM INSTANT, RECORDED AS ITSELF.
                    # Read from the scheduler's OWN RETURN VALUE, which is one
                    # record per stripe actually handed off. `schedule_pending_
                    # stripes` is a NO-TOUCH surface pinned by the attempt-6
                    # remediation's FAIR-3/2 AST proof, and an instrument is not
                    # a reason to supersede a certified pin — the return value
                    # already carries exactly the fact this needs.
                    #
                    # WHY A DEDICATED RECORD AT ALL: the ledger's
                    # `lease_expires_at - compute_lease_timeout` is
                    # `max(claim, last accepted progress)` (forensic §2), so it
                    # cannot separate "claimed 300 s ago and never spoke" from
                    # "spoke 300 s ago". Those are the two different questions
                    # attempt 6 needed answered and could answer neither.
                    for _p in (_placed or ()):
                        self.note_stripe_claimed(
                            run_id, _p["stripe_id"], _p["worker_id"])
                    _t = _sl.start()
                    self._dispatch_pending(
                        run_id, fam, ph, fs_by_worker, dispatched, dataset_path,
                        dataset_sha256, window_size, sessions, window_anchor,
                        generator_phase, residues,
                        context.get("trial_number", -1),
                        trial_ctx["forward_threshold"],
                        trial_ctx["reverse_threshold"])
                    _k_parts["dispatch"] = _sl.stop("dispatch", _t) or 0.0
                    # [H1/H2 §C/§E] THE RECORD ATTEMPT 6 DID NOT HAVE, and it is
                    # emitted BEFORE the matrix can act. In a constant phase
                    # `handle_stripe_failure` fails the trial and cancels every
                    # remaining stripe, so a summary emitted afterwards would be
                    # describing a trial that is already over.
                    #
                    # Placed HERE rather than inside `process_lease_expiry`,
                    # which is a NO-TOUCH surface pinned by FAIR-3/2. The read
                    # is the same one the expiry pass makes and it mutates
                    # nothing. Note the disposition wording: these stripes are
                    # OFFERED to the matrix, which may still exempt them under
                    # the §1.4 pause exemption or the F2 resume grace — so the
                    # record states an observed expiry, never a decision.
                    # [R1-C] The status is READ, not inferred from an empty list.
                    # An UNAVAILABLE expiry query emits its own record rather
                    # than silently behaving like "nothing expired" — those are
                    # different facts and only one of them is a measurement.
                    _exp = self.expired_claimed_stripes_for_report(run_id, now)
                    if _exp["status"] != OBS_OK:
                        logger.warning(
                            "[H1H2] expiry_query %s",
                            json.dumps({"event": "EXPIRY_QUERY",
                                        "status": _exp["status"],
                                        "run_id": run_id,
                                        "stage_idx": stage_idx,
                                        "expired_count": _exp["expired_count"],
                                        "error": _exp.get("error")},
                                       default=str, sort_keys=True))
                    else:
                        for _ex in _exp["stripe_ids"]:
                            self.emit_stripe_rx_summary(
                                run_id, _ex, "lease_expired_offered_to_matrix")
                    _t = _sl.start()
                    self.process_lease_expiry(run_id, eligible)
                    _k_parts["expiry"] = _sl.stop("expiry", _t) or 0.0
                    # [H1/H2 §D] PERIODIC ACTIVE-STRIPE ACCOUNTING, 10 s.
                    # Placed AFTER expiry so a tick reports the pool the matrix
                    # has already acted on, never a stripe that was expired
                    # microseconds earlier. Self-rate-limited on a monotonic
                    # interval, so the serve loop's iteration rate — 12,300
                    # iterations in attempt 5 — cannot turn this into a flood.
                    #
                    # THIS IS WHAT MAKES THE FAILURE APPROACH OBSERVABLE. Attempt
                    # 6 emitted NOTHING between 13:27:14 and 13:32:15; under this
                    # record `lease_remaining_s` on `st1_s29/s30/s31` would have
                    # been visibly decaying through ~30 consecutive ticks, and
                    # `frames_received` would have said whether anything at all
                    # arrived from them while it decayed.
                    self.maybe_emit_active_stripe_accounting(
                        run_id, stage_idx=stage_idx)
                    # advance to the next stage once THIS stage's stripes are done
                    _t = _sl.start()
                    sp = _stage_prefix(stage_idx) + "_s"
                    stage_stripes = [s for s in self.ledger.all_stripes(run_id)
                                     if s["stripe_id"].startswith(sp)]
                    _k_parts["advance"] = _sl.stop("advance", _t) or 0.0
                    if stage_stripes and all(s["state"] == ST_DONE for s in stage_stripes):
                        stage_idx += 1
                        stage_assigned = False
                        if stage_idx >= len(workflow_stages):
                            # [S172 D6, Beta commit ruling] FAIL-CLOSED THRESHOLD
                            # PROVENANCE GATE. Deliberately placed HERE — before
                            # commit_trial, therefore before Phase-5 assembly,
                            # before candidate ingress, before accumulator
                            # mutation and before finalize_run. A trial whose
                            # kernel filter is unproven must never reach
                            # certification, so this runs while refusing is still
                            # possible.
                            try:
                                self.validate_threshold_provenance(run_id)
                            except ThresholdProvenanceError as primary:
                                # PRIMARY-EXCEPTION DISCIPLINE (D5 REV2 §7): the
                                # violation is the diagnostic that matters. The
                                # abort below may itself fail (cleanup, transport,
                                # a sink error); it must never replace or obscure
                                # the original. Nothing is chained onto `primary`
                                # and nothing is raised in its place.
                                logger.error(
                                    "threshold provenance violation for run %s — "
                                    "aborting the trial, NOT committing: %s",
                                    run_id, primary)
                                try:
                                    # Best-effort audit artifact FIRST, so the
                                    # evidence survives even if the abort fails.
                                    self._write_threshold_provenance(
                                        self.threshold_provenance(
                                            run_id, trial_ctx, validated=False))
                                except Exception:       # noqa: BLE001
                                    logger.exception(
                                        "could not persist the provenance record "
                                        "for the violating run (primary violation "
                                        "is preserved)")
                                try:
                                    self.abort_trial(
                                        run_id,
                                        reason=f"threshold provenance violation: "
                                               f"{primary}",
                                        terminal=TerminalRecord(
                                            terminal_class=TC_THRESHOLD_PROVENANCE,
                                            reason=(f"threshold provenance "
                                                    f"violation: {primary}")))
                                except Exception:       # noqa: BLE001
                                    logger.exception(
                                        "abort/cleanup ALSO failed while handling a "
                                        "threshold provenance violation; the "
                                        "PRIMARY violation below is preserved and "
                                        "re-raised unchanged")
                                raise primary
                            provenance_validated = True
                            try:
                                self.commit_trial(run_id)
                            except TrialAborted:
                                pass
                            if _gate is not None:
                                # v6 3.6 steps 2-4, allocation mode only, BEFORE
                                # the end frame: read back the commit, write and
                                # read back the per-run provenance, reserve.
                                _ar = self._allocation_reserve_after_commit(
                                    _alloc, run_id, trial_ctx, context)
                                _reserved = _ar.get("reserved")
                                self._alloc_trial_result.update(_ar)
                                # Q9 item 7: this line runs before the teardown's
                                # end-frame loop, so a sha256 here was written
                                # and read back before any end frame.
                                self._alloc_trial_result[
                                    "provenance_written_before_end_frame"] = bool(
                                        _ar.get("provenance_sha256"))
        finally:
            # [R1.1] CLOSE THE TERMINAL ITERATION FIRST — before the exit timer,
            # before any teardown. The iteration that ends the trial has no next
            # top-of-loop to close it, so without this the longest iteration a run
            # ever had could be missing from `iteration_max`/`unattributed_total`
            # precisely when it is the one that mattered (attempt 4's 272.3 s
            # iteration WAS the terminal one). Idempotent and non-raising.
            _sl.close_current_iteration()
            # [ATTEMPT-6 §8.5.2] …and the terminal iteration's composite `K_i`,
            # for the same reason and in the same place: the iteration that ENDS
            # the trial has no next top-of-loop to close it, and that is exactly
            # the iteration a forensic reader opens first.
            _emit_control_block()
            # [F1 LEASE-ORIGIN REPAIR] LOOP EXIT is a measured segment too: the
            # teardown below joins reader threads and drains BOTH executors with
            # `wait=True`, so a slow terminal is a real and separately diagnosable
            # condition rather than something a reader has to infer from the gap
            # between the last loop record and the summary line. It starts AFTER
            # the close above, so `iteration` and `exit_seconds` never overlap.
            _exit_t0 = time.perf_counter()
            # [MP-1] THE FINAL WINDOW, FORCED. Without it the last partial
            # window — which on a failing trial is the one containing the
            # terminal event — is discarded, and the series would end silently
            # before the thing it exists to describe. Placed INSIDE the exit
            # timer, so its own cost is attributed to teardown rather than
            # becoming unmeasured time between two segments that are certified
            # not to overlap; and BEFORE `conn_state.clear()`, so the live set
            # is still readable and the census can still show a measured zero.
            self.maybe_emit_serve_loop_window(
                run_id, _sl, stage_idx=stage_idx,
                live_connection_ids=[cs.connection_id
                                     for cs in conn_state.values()],
                inbound_qsize=inbound.qsize(), force=True)
            for wid, cfs in list(fs_by_worker.items()):
                try:
                    if _gate is None:
                        cfs.send_msg(MinerShutdownMessage(worker_id=wid))
                    else:
                        # v6 3.6 [v5 G1, G2]: per connection; trial_complete only
                        # to a confirmed connection when a tuple was reserved.
                        _ef, _why = _gate.end_frame(wid, cfs.sock, _reserved)
                        self._alloc_trial_result.setdefault("end_frames", {})[wid] = {
                            "frame": _ef.message_type, "reason": _why}
                        cfs.send_msg(_ef)
                except Exception:
                    pass
            # Defect 6 (C3): stop every per-connection reader thread and shutdown +
            # close its socket (shutdown wakes a reader blocked in recv AND sends the
            # peer a prompt FIN), then join briefly.
            reader_stop.set()
            for cfs in fs_by_sock.values():
                try:
                    cfs.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    cfs.close()
                except Exception:
                    pass
            for th in list(reader_threads.values()):
                th.join(timeout=1.0)
            if own_listen:
                try:
                    listen_sock.close()
                except Exception:
                    pass
            # Drain in-flight staging jobs FIRST (they may route through the matrix
            # -> submit_abort), then the abort-cleanup executor.
            if self._staging_executor is not None:
                self._staging_executor.shutdown(wait=True)
                self._staging_executor = None
            if self._cleanup_executor is not None:
                self._cleanup_executor.shutdown(wait=True)
                self._cleanup_executor = None
            # Defect 4 (C4): account for any tracked orphan fetch threads on shutdown
            # (prune finished, briefly join, report residual live count).
            residual = self.account_orphan_fetches(join_timeout=0.5)
            if residual:
                logger.warning("%d orphan fetch thread(s) still live at shutdown "
                               "(hung transport)", residual)
            if _alloc is not None:
                # [U-34 (b), v6 Q9 item 4 [v5 G6]] ALLOCATION MODE ONLY: the reader
                # thread objects go to the allocation (re-observed at begin_trial),
                # and the teardown facts go on the trial result as a record.
                _alloc.keep_readers(run_id, [
                    (getattr(conn_state.get(_s), "connection_id", None), _th)
                    for _s, _th in reader_threads.items()])
                self._alloc_trial_result["teardown"] = {
                    "executors_shut_down": (self._staging_executor is None
                                            and self._cleanup_executor is None),
                    "orphan_fetch_residual": residual,
                    "readers_alive_at_teardown": sum(
                        1 for _th in reader_threads.values() if _th.is_alive()),
                }
                self._alloc_trial_result["ledger_db_path"] = self.ledger.db_path
            # [S172-BP AMENDMENT F2] trial-terminal cleanup: no resume grace
            # outlives its trial. Anything still here bridges a renewal for a
            # trial that no longer exists.
            _dropped_grace = self.clear_all_capacity_resume_grace()
            if _dropped_grace:
                logger.info("[S172-BP] resume_grace_cleared_at_terminal count=%d "
                            "run=%s", _dropped_grace, run_id)
            # [S172-BP AMENDMENT F1-R] disposition (iv), trial-terminal arm. Any
            # reservation still outstanding here belongs to an envelope that will
            # never be dispatched, on a trial that no longer exists.
            if self.clear_any_resume_credit(disposition="trial_terminal"):
                logger.info("[S172-BP] resume_credit_cleared_at_terminal run=%s",
                            run_id)
            # [ATTEMPT-6 §8.2.3 CARD-3] RESIDUAL EMERGENCY EVENTS ARE DRAINED AND
            # COUNTED, NEVER DISCARDED SILENTLY. At most one is ever ACTED ON (the
            # first one fail-closes the trial); the rest are real observations by
            # other readers of the same condition and are reported as such.
            _residual_emergency = []
            while True:
                try:
                    _residual_emergency.append(emergency.get_nowait())
                except _queue.Empty:
                    break
                except Exception:                                # noqa: BLE001
                    break
            if _residual_emergency:
                logger.warning(
                    "[S172-BP] emergency_residual run=%s count=%d classes=%s",
                    run_id, len(_residual_emergency),
                    sorted({e.get("terminal_class") for e in _residual_emergency}))
            # The reader threads have been joined above, so no fence can still be
            # waiting on a token; the registry is per-trial and is cleared here
            # rather than being allowed to accumulate across trials.
            with self._admission_disp_lock:
                self._admission_disposed.clear()
            # [§8.3.3] `|conn_state| == |conn_meta|` holds through the run because
            # the two are created and popped on the same lines; the whole-dict
            # clear happens AFTER the reader join, so no reader's reference is
            # pulled out from under it.
            conn_state.clear()
            if _gate is not None:
                for _s in list(fs_by_sock.keys()):
                    _alloc.discard_socket(_s)
                self._alloc_trial_result["m7"] = list(_gate.m7)
                self._alloc_gate = None
            _sl.exit_seconds = time.perf_counter() - _exit_t0

        trial = self.ledger.get_trial(run_id)
        stripes = {s["stripe_id"]: {
            "state": s["state"], "phase_degraded": bool(s["phase_degraded"]),
            "claimed_by": s["claimed_by"], "current_attempt": s["current_attempt"],
            "survivors_total": s["survivors_total"],
        } for s in self.ledger.all_stripes(run_id)}
        # [S172 D6] The three-leg threshold audit record. Returned to the caller
        # AND written next to the staged output, so the question "what did the
        # kernel actually filter at?" is answerable from the run's own artifacts
        # rather than from the config that was requested.
        provenance = self.threshold_provenance(
            run_id, trial_ctx, validated=provenance_validated)
        self._write_threshold_provenance(provenance)
        # [S172-BP §4] the trial-terminal metrics summary — emitted for EVERY
        # terminal state (committed or aborted), and returned on the result so it
        # is observable on the run rather than only in the log.
        bp_metrics = self.log_staging_backpressure_summary(run_id)
        # [F1 LEASE-ORIGIN REPAIR] The serve-loop timing record, emitted beside the
        # back-pressure summary for every terminal state and returned on the result
        # so it is observable on the run and not only in the log.
        sl_metrics = self.log_serve_loop_timing_summary(run_id, _sl)
        _result = {
            "run_id": run_id,
            "state": trial["state"] if trial else "unknown",
            "committed": bool(trial and trial["state"] == "committed"),
            "workers_registered": list(registered),
            "stripes": stripes,
            "manifests": list(self.enqueued),
            "bound_addr": self.bound_addr,
            "threshold_provenance": provenance,
            "staging_backpressure": bp_metrics,
            "serve_loop_timing": sl_metrics,
        }
        if _alloc is not None:
            # v6 3.6 [v4]: whether the record built before teardown equals the one
            # built after it is checked here, not assumed.
            _pre = self._alloc_trial_result.get("provenance_record")
            if _pre is not None:
                self._alloc_trial_result["provenance_before_after_equal"] = (
                    json.dumps(_pre, sort_keys=True, default=str)
                    == json.dumps(provenance, sort_keys=True, default=str))
            _result["allocation"] = dict(self._alloc_trial_result)
        return _result

    def _allocation_reserve_after_commit(self, allocation, run_id: str,
                                         trial_ctx: Dict[str, Any],
                                         context: Dict[str, Any]) -> Dict[str, Any]:
        """[U-34 (b), design v6 3.6 steps 2-4] ALLOCATION MODE ONLY.

        2. read the commit back from the ledger with `get_trial`: `committed`,
           `commit_delivery_status = done`, `commit_cleanup_status = done`;
        3. write `threshold_provenance_<run_id>.json` atomically (temp file, fsync,
           rename) with `sort_keys=True, allow_nan=False`, read it back and take the
           sha256 of the bytes on disk; OSError, ValueError and TypeError alike are
           `provenance_write_failed` naming the exception [v5.1 R1]; no staging dir
           is a failure, not a skip [v5 G7];
        4. reserve the boundary tuple on the object handed in.
        Any failure leaves `reserved` None, so every end frame is `shutdown`; the
        ledger commit is never touched. The cause is offered to the allocation."""
        out: Dict[str, Any] = {"reserved": None, "cause": None}

        def _fail(kind: str, detail: str) -> Dict[str, Any]:
            out["cause"] = {"kind": kind, "detail": detail, "run_id": run_id,
                            "event_id": f"{run_id}:commit",
                            "trial_number": context.get("trial_number", -1)}
            allocation.offer_cause(kind, detail, run_id=run_id,
                                   event_id=f"{run_id}:commit")
            return out

        trial = self.ledger.get_trial(run_id) or {}
        out["ledger"] = {k: trial.get(k) for k in (
            "state", "commit_delivery_status", "commit_cleanup_status")}
        if trial.get("state") != "committed":
            return _fail("trial_not_committed", f"ledger state {trial.get('state')!r}")
        if trial.get("commit_delivery_status") != "done":
            return _fail("commit_delivery_failed",
                         f"commit_delivery_status {trial.get('commit_delivery_status')!r}")
        if trial.get("commit_cleanup_status") != "done":
            return _fail("commit_cleanup_not_done",
                         f"commit_cleanup_status {trial.get('commit_cleanup_status')!r}")
        staging = getattr(self.config, "staging_dir", None)
        if not staging:
            return _fail("provenance_write_failed", "no staging_dir configured")
        path = os.path.join(staging, f"threshold_provenance_{run_id}.json")
        try:
            record = self.threshold_provenance(run_id, trial_ctx, validated=True)
            data = json.dumps(record, indent=2, sort_keys=True,
                              allow_nan=False).encode("utf-8")
            os.makedirs(staging, exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
            with open(path, "rb") as fh:
                back = fh.read()
            if back != data:
                raise OSError(f"read-back of {path} differs from the bytes written")
        except (OSError, ValueError, TypeError) as exc:
            return _fail("provenance_write_failed",
                         f"{path}: {type(exc).__name__}: {exc}")
        out["provenance_path"] = path
        out["provenance_sha256"] = hashlib.sha256(back).hexdigest()
        out["provenance_record"] = record
        try:
            out["reserved"] = allocation.reserve_boundary(
                run_id, int(context.get("trial_number", -1)))
        except Exception as exc:                      # noqa: BLE001
            return _fail("boundary_reserve_failed", f"{type(exc).__name__}: {exc}")
        return out

    def _write_threshold_provenance(self, provenance: Dict[str, Any]) -> Optional[str]:
        """Persist the threshold audit record beside the staged output. Best
        effort: an unwritable staging dir must never fail a completed trial, but
        the failure is logged rather than swallowed silently."""
        staging = getattr(self.config, "staging_dir", None)
        if not staging:
            return None
        path = os.path.join(staging, "threshold_provenance.json")
        try:
            os.makedirs(staging, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(provenance, fh, indent=2, sort_keys=True)
            return path
        except OSError as e:
            logger.warning("could not write threshold provenance to %s: %s", path, e)
            return None

    def _emit_reader_exit(self, state: Optional["ConnState"], reason: str, *,
                          exc_class: Optional[str] = None,
                          held_envelope_discarded: bool = False,
                          worker_id: Optional[str] = None) -> "ReaderExit":
        """[ATTEMPT-6 §1.4 / §11.1] THE READER_EXIT RECORD, emitted AT THE EXIT
        ITSELF — at the instant it happens, before any queueing.

        This is deliberately not left to `WORKER_DISCONNECTED`. That record is
        emitted by the SERVE LOOP, up to a full drain later — in attempt 5 the gap
        was 940 seconds plus 1.46 — and F-2's standing lesson from the attempt-1
        forensics is that a terminal decision leaving no execution record is not
        observable. The reason therefore exists at the moment of the decision,
        independently of whether the eof survives its journey.

        The close intent is read HERE, as observed at this instant, and is never
        back-filled later: a `None` is evidence of ordering, not a lost fact
        (§8.3.2c's race is carried by `CONNECTION_CLOSE_INTENT` instead)."""
        intent, _intent_at = (state.observed_close_intent() if state is not None
                              else (None, None))
        record = ReaderExit(
            reason=reason,
            connection_id=(state.connection_id if state is not None
                           else RX_UNOBSERVED),
            exc_class=exc_class,
            at=time.time(),
            held_envelope_discarded=bool(held_envelope_discarded),
            drop_origin=(DROP_ORIGIN_COORDINATOR if intent is not None
                         else DROP_ORIGIN_READER),
            coordinator_close_intent=intent,
            saturation_spent_s=(None if state is None
                                else state.inbound_saturation_spent_s),
        )
        payload = {"event": "READER_EXIT", "worker_id": (
            worker_id if worker_id is not None else RX_UNOBSERVED)}
        payload.update(record.as_fields())
        payload["inbound_saturation_spent_s"] = record.saturation_spent_s
        logger.warning("[MINER-SESSION] READER_EXIT %s",
                       json.dumps(payload, default=str, sort_keys=True))
        return record

    def _deliver_reader_eof(self, inbound, rawsock, state, exit_record,
                            reader_stop, *, emergency=None, budget_s=None,
                            worker_id=None) -> bool:
        """[ATTEMPT-6 §8.1.3 — E-1] THE REASONED EOF, ON THE SAME FIFO, WITH
        BOUNDED RETRY. Replaces `inbound.put(("eof", …), timeout=0.5)` guarded by
        `except Exception: pass`, which held three separate defects:

          1. a 0.5 s timeout on a queue the reader had just been unable to write
             to with a 1.0 s one;
          2. a bare `except Exception: pass` — the reasoned EOF disappeared with
             no record of its disappearance;
          3. the eof is the ONLY thing that reaps a REGISTERED connection (the
             read-deadline branch `continue`s on `meta["registered"]`), so a lost
             eof left a zombie: reader gone, socket open, identity still counted
             by `_eligible()`, and nothing anywhere connecting the later failure
             to local queue saturation.

        THE EOF STAYS ON `inbound`, and a separate control queue is REJECTED
        (Q-3). `_drop_conn` pops `fs_by_sock`, so a control queue drained ahead of
        `inbound` would reap the socket first and every envelope this reader had
        already delivered — and the coordinator had already credited — would fall
        into the `rawsock not in fs_by_sock` discard. The FIFO property is relied
        upon by the drain and says so in its own comment.

        NO LOCAL BUDGET IS INITIALISED (R2.1). `state.inbound_saturation_spent_s`
        is THE accumulator and already carries whatever this connection spent
        delivering ordinary envelopes; a fresh `spent = 0.0` here would be exactly
        the per-episode reset this design says it avoids.

        Returns True iff the eof was delivered."""
        import queue as _queue
        budget = (self.inbound_saturation_budget_s() if budget_s is None
                  else float(budget_s))
        entry = ("eof", rawsock, None, None, exit_record)
        while True:
            if reader_stop.is_set():
                # E0 semantics, unchanged: at shutdown the eof is SUPPRESSED by
                # design — the serve loop is tearing every connection down anyway.
                return False
            put_t0 = time.perf_counter()
            try:
                inbound.put(entry, timeout=EOF_PUT_QUANTUM_S)
                return True
            except _queue.Full:
                spent = self.charge_inbound_saturation(
                    state, time.perf_counter() - put_t0, kind="eof", conn=rawsock)
                if spent >= budget:
                    self.raise_infrastructure_terminal(
                        emergency, TC_INBOUND_SATURATION_TIMEOUT,
                        where="reader_eof", state=state, spent=spent,
                        exit_record=exit_record, budget_s=budget,
                        worker_id=worker_id, inbound=inbound)
                    return False
            except Exception as exc:                              # noqa: BLE001
                # NEVER `pass`. A non-`Full` failure here is a genuine bug and
                # must reach `threading.excepthook` rather than vanishing.
                logger.error(
                    "[MINER-SESSION] READER_EOF_UNDELIVERABLE %s",
                    json.dumps({
                        "event": "READER_EOF_UNDELIVERABLE",
                        "connection_id": (state.connection_id if state is not None
                                          else RX_UNOBSERVED),
                        "exc_class": type(exc).__name__,
                        "exc": str(exc),
                        "reader_exit_reason": getattr(exit_record, "reason", None),
                    }, default=str, sort_keys=True))
                raise

    def _admission_token(self) -> str:
        """[§8.6.3] One opaque token per REGISTER handed to the admission channel.
        The per-connection fence waits on THIS token — identity, never socket:
        a socket test cannot tell one disposition from a later one, which is the
        F1-R2a lesson applied to the registration path."""
        with self._conn_seq_lock:
            self._admission_token_seq += 1
            return f"adm{self._admission_token_seq}"

    def note_register_disposition(self, token: Optional[str]) -> None:
        """Serve-loop side of the fence: this REGISTER has been disposed of."""
        if token is None:
            return
        with self._admission_disp_lock:
            self._admission_disposed.add(token)

    def _await_register_disposition(self, token: str, reader_stop) -> bool:
        """[§8.6.3] THE PER-CONNECTION REGISTER FENCE.

        Structurally identical to `_await_exact_credit_clear`: same token idiom,
        same `reader_stop` honouring, same capacity/terminal escape, same 50 ms
        cadence, and it touches NO ledger state. After putting its REGISTER on the
        admission channel the reader decodes nothing else until the serve loop has
        disposed of it — which is what makes P-REG's "no later frame of this
        connection is even decoded" true rather than asserted.

        IT IS NOT CHARGED TO `S` (R3.1), and that exclusion is structural rather
        than a rule someone has to remember: once a REGISTER has entered the
        admission `SimpleQueue` the frame is ACCEPTED, so waiting for
        `_serve_register_frame` to dispose of it is a DISPOSITION wait, not an
        INGRESS wait. Charging it would let a slow registration ledger write
        manufacture an `inbound_saturation_timeout` on a coordinator whose
        `inbound` was never full — inverting the classification that terminal
        exists to establish."""
        while not reader_stop.is_set():
            with self._admission_disp_lock:
                if token in self._admission_disposed:
                    self._admission_disposed.discard(token)
                    return True
            if self.staging_capacity_timeout_expired():
                return False
            time.sleep(0.05)
        return False

    def _conn_reader_loop(self, cfs, rawsock, inbound, reader_stop,
                          worker_by_sock=None, *, conn_state=None,
                          emergency=None, admission=None, run_id=None,
                          saturation_budget_s=None) -> None:
        """Defect 6 (C3): per-connection reader. Does BLOCKING full-frame reads (so
        a legitimately slow but complete frame is never corrupted) and feeds each
        complete message to the bounded coordinator queue. It touches NO ledger
        state — all dispatch stays single-threaded on the serve loop. On EOF / a
        malformed or oversized frame / socket error (including the serve loop
        closing the socket at shutdown or on the read deadline), it enqueues one
        'eof' and exits. A full queue (coordinator overloaded) also drops the
        connection rather than growing memory without bound.

        [S172-BP §1.1 — WHERE THE PAUSE LIVES, AND WHY]
        The capacity gate is HERE, per connection, and not in `enqueue_staging`.
        By the time `enqueue_staging` discovers saturation the payload has ALREADY
        been decoded into coordinator RAM, so the only remaining choices are
        "retain it" or "throw it away" — which is how a coordinator capacity wait
        ended up charged to a worker's stripe as a fault. Gating at the reader
        keeps every SUBSEQUENT payload on the wire / at the worker, which is the
        property C4 §1c named correct: the worker's `_sendall`
        (range_miner_worker.py:1120-1126) is a blocking loop with NO socket
        timeout, so a full TCP buffer simply parks that worker's mining thread
        mid-`_send`, harmlessly, until the coordinator reads again.

        ONLY `sub_stripe_result` is gated. `register` / `heartbeat` /
        `stripe_complete` / `stripe_error` pass through when THEY are the decoded
        frame. TCP is ordered, so frames queued BEHIND a held result stay on the
        wire — that is the point of the design, and it is precisely why the §1.4
        lease exemption has to exist.

        At most ONE already-decoded envelope is held per connection (Beta:
        *"retaining at most one bounded pending envelope per connection is
        acceptable"*), and it is held in this thread's local — never in
        `_deferred`, never in a second queue.

        [ATTEMPT-6 PART A — EVERY EXIT NOW CARRIES ITS OWN CAUSE]
        The nine ways control leaves the loop below were previously
        indistinguishable: eight `break` statements and the loop condition, none
        of which recorded anything, so a disconnect could only ever be described
        as "the coordinator performed the final close; the antecedent is
        UNRESOLVED". Each exit now assigns `exit_reason` from the branch that
        ACTUALLY terminated this reader, and the classes are module constants so a
        gate asserts on the constant rather than on a sentence:

          E0 loop condition, `reader_stop` set between iterations SHUTDOWN_STOP
          E1 credit barrier aborted by `reader_stop`                SHUTDOWN_STOP
          E2 credit barrier aborted by the capacity timeout   CAPACITY_TIMEOUT_BARRIER
          E3 `recv_msg` transport failure                          TRANSPORT_ERROR
          E4 `recv_msg` frame/length/type violation          PROTOCOL_FRAME_INVALID
          E5 `recv_msg` body decode failure                            DECODE_ERROR
          E6 `reader_stop` set while PAUSED           SHUTDOWN_STOP_WHILE_PAUSED
          E7 capacity timeout while PAUSED               CAPACITY_TIMEOUT_PAUSED
          E8 `inbound` saturated past `S`         INFRASTRUCTURE_TERMINAL_EXIT

        `READER_EXIT_UNCLASSIFIED` IS THE INITIAL VALUE, and it is fail-closed on
        purpose: a tenth exit added without a label reports it and RXP-1 reds on
        the very next run, where a default of TRANSPORT_ERROR would re-create
        today's defect wearing a reason field.

        [E3 UNDER STOP IS SHUTDOWN_STOP] A reader woken by the teardown's
        `cfs.sock.shutdown()` arrives in the transport handler with an `OSError`
        and would otherwise report a transport fault for an ORDERLY shutdown. The
        discriminator is `reader_stop.is_set()` AT THE MOMENT THE EXCEPTION IS
        CAUGHT — Defect A §10's certified rule, applied here.

        [E8 IS NOT A SHED] Persistent local ingress saturation is a coordinator
        capacity failure, not a worker transport fault. The reader charges the
        wait to `S`, and on exhaustion requests a TRIAL terminal over the
        emergency channel; it never evicts an identity and never routes anything
        to the matrix. Shedding one legitimate worker would leave the run alive
        with 24 of 25 identities and kill it minutes later as a lease expiry or an
        admission shortfall — which is attempt 5's and attempt 2's shape, an
        outcome whose reported terminal names a consequence rather than a cause.

        [P-1, §8.6.3 — FIRST-FRAME REGISTER PRIORITY, D2 RULED] A connection's
        FIRST DECODED APPLICATION FRAME, when it is a REGISTER, takes the
        admission channel instead of `inbound`, then parks at the register fence
        until the serve loop has disposed of it. The condition is READER-LOCAL
        (`is_first_frame`, snapshot-then-cleared unconditionally at the decode),
        which is strictly stronger than reading `worker_by_sock` — the serve loop
        mutates that, so a reconnect could race the eviction and be
        misclassified. The admission route is therefore reachable AT MOST ONCE
        per connection and only on frame 1; no earlier frame exists to overtake,
        and the fence prevents any later frame overtaking it. Everything else
        goes to the inbound FIFO.
        """
        import queue as _queue
        pending_envelope = None
        # [S172-BP AMENDMENT F1-R] Does the reservation this reader was woken on
        # still belong to this thread at exit? Reset at every PAUSE ENTRY (a new
        # wake cycle, a new reservation) and set once the held envelope reaches
        # `inbound` — from that instant the clear belongs to the serve loop's
        # disposition, never to this thread.
        credit_delivered = False
        # [S172-BP AMENDMENT F1-R2b] The TOKEN of a reservation this thread has
        # already handed to the serve loop, and therefore the thing the PRE-DECODE
        # BARRIER at the top of the loop waits on. None whenever this connection
        # owes the serve loop nothing.
        delivered_credit_id = None
        # [ATTEMPT-6 §1.3] THE FAIL-CLOSED DEFAULT. Never a plausible-looking one.
        exit_reason = RX_READER_EXIT_UNCLASSIFIED
        exit_exc_class = None
        held_envelope_discarded = False
        internal_exc = None
        # [§8.2.2] set only when `S` is exhausted delivering an ordinary envelope;
        # the emergency request is raised once, at the tail, with the real record.
        saturation_exhausted_where = None
        saturation_spent = None
        # [§8.3.3] ONE ConnState per connection. A bare-API caller (a gate, a
        # direct reader) that supplies none gets one here, so "one saturation
        # accumulator per connection" holds for every caller rather than only for
        # the serve loop's.
        state = (conn_state if conn_state is not None
                 else ConnState(self.next_connection_id(run_id)))
        saturation_budget = self.inbound_saturation_budget_s(saturation_budget_s)
        # [§8.6.3 / D2 RULED] P-1 condition (2): FIRST FRAME, reader-local and
        # therefore race-free. Consumed unconditionally by the first decoded
        # application frame of this connection, whatever that frame turns out to
        # be, so the admission route is reachable AT MOST ONCE per connection.
        # It is never reset to True anywhere in this function — there is no
        # second first frame.
        first_frame = True
        try:
            while not reader_stop.is_set():
                # ---- PRE-DECODE BARRIER (Beta F1-R2b §4.2) -------------------
                # BEFORE `recv_msg`, never after. While our credited envelope is
                # still undisposed, the next frame must stay ON THE WIRE: decoding
                # it here would give this ONE connection two decoded envelopes at
                # once (the credited one in `inbound`, this one in our local),
                # which is exactly the bound the §1.2 resume margin is derived
                # from. It also re-serves the §4-tail rule — one result per
                # reservation — from the correct side of the decode.
                #
                # Heartbeats and completions queued behind the result are held on
                # the wire too, and Beta §4.2 ACCEPTS that: the interval is short,
                # the RATIFIED resume grace (F2) already covers the lease across
                # exactly this window, and TCP ordering makes selective bypass
                # impossible in any case.
                if delivered_credit_id is not None:
                    if not self._await_exact_credit_clear(delivered_credit_id,
                                                          reader_stop):
                        # shutdown or the latched §1.5 capacity timeout. Nothing is
                        # held here — the credited envelope is already delivered —
                        # so this exit discards nothing and routes nothing.
                        # [ATTEMPT-6 E1/E2] The barrier has exactly TWO outcomes and
                        # both are named: which one it was is decided by
                        # `reader_stop`, the same discriminator Defect A §10
                        # certified, so the two are never collapsed into one class.
                        exit_reason = (RX_SHUTDOWN_STOP if reader_stop.is_set()
                                       else RX_CAPACITY_TIMEOUT_BARRIER)
                        break
                    delivered_credit_id = None

                # Ordinary frames carry NO token. Only the envelope a wake was
                # granted for is stamped, on the resume path below.
                put_credit_id = None
                try:
                    msg = cfs.recv_msg()
                except (ConnectionError, ValueError, OSError) as _exc:
                    # [ATTEMPT-6 E3/E4/E5] ONE handler, THREE worlds, and they are
                    # now told apart. `reader_stop` first (an orderly teardown is
                    # not a transport fault, §11.1 arm 10); then the two ValueError
                    # sub-worlds, because `json.JSONDecodeError` and
                    # `UnicodeDecodeError` are both ValueErrors and a body that
                    # fails to decode is a DIFFERENT fact from a frame whose length
                    # prefix or message_type violates the protocol.
                    exit_exc_class = type(_exc).__name__
                    if reader_stop.is_set():
                        exit_reason = RX_SHUTDOWN_STOP
                    elif isinstance(_exc, (json.JSONDecodeError, UnicodeDecodeError)):
                        exit_reason = RX_DECODE_ERROR
                    elif isinstance(_exc, ValueError):
                        exit_reason = RX_PROTOCOL_FRAME_INVALID
                    else:
                        exit_reason = RX_TRANSPORT_ERROR
                    break
                except Exception as _exc:  # noqa: BLE001 — decode drops the conn
                    exit_exc_class = type(_exc).__name__
                    exit_reason = RX_DECODE_ERROR
                    break

                # [H1/H2 §C] ARRIVAL, STAMPED THE INSTANT THE FRAME EXISTS.
                # Immediately after the decode and before ANY branch can hold,
                # pause, route or discard it, so the stamp measures time in the
                # coordinator rather than time in whichever path was taken. A
                # frame held at the pause below therefore accrues residency, and
                # that is correct: the worker is blocked on the wire behind it.
                self.stamp_frame_arrival(msg)

                # [P-1 / D2 RULED] ELIGIBILITY IS CONSUMED BY THE DECODE, NOT BY
                # THE ADMISSION ROUTE. Snapshot-then-clear, unconditionally, the
                # instant a frame exists — before any branch can decide what to
                # do with it. Every subsequent frame of this connection therefore
                # sees `is_first_frame` false no matter which path the first one
                # took, and the admission route is consumable exactly once.
                is_first_frame = first_frame
                first_frame = False

                # [S172-BP AMENDMENT F4] REGISTERED WORKERS ONLY. The pause
                # condition tested message type + capacity but not IDENTITY, so an
                # unregistered socket sending a well-formed `sub_stripe_result`
                # under saturation acquired pause state (`worker_id=None`),
                # consumed the one-envelope allowance, joined the oldest-pause
                # clock that §1.5 measures, and was held BEFORE the serve loop's
                # identity rejection could ever see it. `worker_by_sock` is written
                # only at registration (`_serve_register`), so it IS the
                # bound-worker predicate. An unbound result under saturation is NOT
                # paused and NOT held: it flows to `inbound` unchanged and dies in
                # the EXISTING serve-loop identity/protocol rejection, exactly as
                # it did pre-amendment. No new rejection logic is added here — the
                # point is to stop intercepting the message before the existing
                # guard.
                bound_worker_id = (worker_by_sock.get(rawsock)
                                   if worker_by_sock is not None else None)
                gated_result = (getattr(msg, "message_type", None)
                                == "sub_stripe_result"
                                and bound_worker_id is not None)

                # [S172-BP AMENDMENT F1-R2b] The round-2 POST-decode §4-tail gate
                # stood here (`holds_resume_credit` + `_await_resume_credit_clear`).
                # It is DELETED, not moved-and-kept: waiting here is what let the
                # connection hold a second decoded envelope. The barrier at the top
                # of the loop enforces the same one-result-per-reservation rule
                # before anything is decoded.

                if gated_result and not self.staging_can_accept():
                    # ---- PAUSE (per connection, never global) ----------------
                    credit_delivered = False
                    delivered_credit_id = None
                    pending_envelope = msg
                    resume_event = self.register_paused_connection(
                        rawsock, bound_worker_id)
                    released = False
                    # [ATTEMPT-6 E6/E7] TWO materially different antecedents reach
                    # the one outer exit below — `reader_stop` during the pause and
                    # the latched capacity timeout — and before this amendment they
                    # were indistinguishable there. The inner loop records which.
                    pause_abort_reason = None
                    while not reader_stop.is_set():
                        if resume_event.wait(0.05):
                            released = True
                            break
                        if self.staging_capacity_timeout_expired():
                            pause_abort_reason = RX_CAPACITY_TIMEOUT_PAUSED
                            # §1.5: the trial is (being) terminated by the serve
                            # loop with a coordinator/infrastructure reason. This
                            # reader observes it, DISCARDS the held envelope and
                            # exits — it never routes anything to the matrix.
                            break
                        # Defensive re-check, [S172-BP AMENDMENT F1] now a
                        # HEAD-ONLY SELF-GRANT. A capacity release that happened
                        # between our gate read and the registration would
                        # otherwise leave this reader waiting for an event nobody
                        # will set again — the decode race the documented resume
                        # margin (§1.2) covers, unchanged and still the final
                        # backstop. The bare `staging_can_accept()` escape this
                        # replaces let EVERY paused reader self-release on ONE
                        # observation; `_try_self_resume` succeeds only for the
                        # FIFO-oldest paused connection, only when no grant is in
                        # flight, and TAKES the credit itself.
                        if self._try_self_resume(rawsock):
                            released = True
                            break
                    self.deregister_paused_connection(
                        rawsock,
                        reason="resume" if released else "pause_aborted")
                    if not released:
                        pending_envelope = None
                        held_envelope_discarded = True
                        exit_reason = (pause_abort_reason
                                       or RX_SHUTDOWN_STOP_WHILE_PAUSED)
                        break
                    # [S172-BP AMENDMENT F1-R2a] READ BACK OUR OWN TOKEN. It was
                    # minted into this connection's pause record before the event
                    # was set, so the credited envelope can carry it to the serve
                    # loop and be disposed of by EXACT identity there. None here
                    # means the reservation was already force-cleared (trial
                    # terminal, say) — the envelope then carries no token and
                    # clears nothing, which is correct: there is nothing left to
                    # clear.
                    put_credit_id = self.resume_credit_id_for(rawsock)
                    # ---- RESUME: deliver the held envelope, exactly once ------
                    # It was NEVER dispatched while paused: record_substripe_result
                    # runs only when the serve loop processes it AFTER resume, so
                    # the existing dedup insert and the existing L1
                    # accept_stripe_message fence govern it unchanged. No second
                    # dedup layer is added (§1.3). If the attempt was superseded or
                    # cancelled while paused (staging_generation moved), that fence
                    # drops it here — which is correct, and is Beta gate 7.
                    msg = pending_envelope
                    pending_envelope = None

                # ---- P-1: FIRST-FRAME REGISTER PRIORITY (§8.6.3) -------------
                # M-1/M-2 guarantee the serve loop gets TURNS; they say nothing
                # about a frame's POSITION. A REGISTER behind a full result FIFO
                # waits `maxsize x M_i` — ~34x the admission timeout at attempt 5's
                # observed `msg_max` — so a reconnecting worker could exhaust its
                # §14 recovery budget with Defect A's repair working perfectly.
                #
                # The fast path is taken ONLY on a connection's FIRST FRAME, and
                # every condition is reader-local: no earlier frame of this
                # connection was ever decoded, so nothing can be overtaken
                # (P-REG), and a LATER register gets no priority at all — it goes
                # on `inbound` and reaches `_serve_register`'s existing
                # reject_rebind / idempotent-"ok" branches unchanged.
                #
                # [D2 RULED — Beta, 2026-08-13] The predicate was
                # `envelopes_delivered == 0`, a LITERAL reading of R3 condition
                # (2) ("this reader has delivered zero envelopes to `inbound`").
                # R3's own adjacent proof says admission route (a) occurs AT MOST
                # ONCE PER CONNECTION, and its binding explanatory text calls it a
                # first REGISTER on a new/unbound socket. The architectural
                # invariant controls over the defective proxy wording: P-1 is
                # FIRST-FRAME REGISTER PRIORITY, not "REGISTER priority until the
                # connection happens to deliver something to inbound." Under the
                # delivery counter, REGISTER #2 sent back-to-back with NO
                # intervening result still read zero and took the admission
                # channel a second time. FAIR-6 arm 7 could not detect this — its
                # `REGISTER -> result -> REGISTER` sequence necessarily increments
                # the counter before the second REGISTER — so arm 13 exists.
                #
                # NOT keyed on `worker_by_sock`: the serve loop mutates that, so a
                # reconnect could race the eviction and be misclassified. The
                # original race-avoidance reason for reader-local state stands.
                if (admission is not None
                        and is_first_frame
                        and getattr(msg, "message_type", None) == "register"
                        and put_credit_id is None
                        and delivered_credit_id is None):
                    _adm_token = self._admission_token()
                    # `SimpleQueue.put` is unbounded and never blocks: there is no
                    # `Full` case on the control path, by construction.
                    admission.put((_adm_token, rawsock, msg))
                    self.note_admission_queue_occupancy(admission.qsize())
                    if not self._await_register_disposition(_adm_token,
                                                            reader_stop):
                        exit_reason = (RX_SHUTDOWN_STOP if reader_stop.is_set()
                                       else RX_CAPACITY_TIMEOUT_BARRIER)
                        break
                    continue

                # ---- INBOUND DELIVERY, RETRIED WITHIN `S` (§8.2.2) -----------
                # The pre-amendment policy was a SINGLE-SHOT SHED: one 1.0 s
                # timeout and the connection was dropped. That policy was never
                # chosen — it fell out of a `timeout=` argument — and it makes a
                # legitimate worker disappear because local ingress was
                # transiently saturated. The wait is now declared, bounded and
                # CUMULATIVE, and its exhaustion terminates the TRIAL rather than
                # shedding the worker.
                _delivered_ok = False
                while not _delivered_ok:
                    _put_t0 = time.perf_counter()
                    try:
                        # [S172-BP AMENDMENT F1-R2a] THE TOKEN RIDES ON THE
                        # ENVELOPE. One producer, one place the stamp can be
                        # forgotten: ordinary frames carry `None` (reset at the top
                        # of every iteration), the credited envelope carries the
                        # token read back above.
                        # [ATTEMPT-6 §1.4 hop 1] The fifth field is the reader-exit
                        # record and is `None` on every ordinary message, exactly as
                        # the credit token is.
                        inbound.put(("msg", rawsock, msg, put_credit_id, None),
                                    timeout=INBOUND_PUT_QUANTUM_S)
                        _delivered_ok = True
                        # [R1-B] ARRIVAL, COUNTED AT THE PUT THAT SUCCEEDED.
                        # Not before the try (a `Full` retry would double-count)
                        # and not at decode (a frame held at the pause has not
                        # entered the queue yet). This is the counter whose gap
                        # against `frames_dequeued` IS the coordinator-side
                        # backlog — the thing that looked identical to "the
                        # worker sent nothing" until R1.
                        # [R2-1] the TOKEN travels with the frame, so this
                        # call and the drain's dequeue can execute in either
                        # order and still reconcile exactly once.
                        self.note_stripe_frame_enqueued(
                            run_id, self.frame_stripe_id(msg),
                            getattr(msg, FRAME_ARRIVAL_ATTR, None),
                            token=self.frame_token(msg))
                    except _queue.Full:
                        # MEASURED elapsed wait, not the nominal quantum: a
                        # scheduler-delayed put really does wait longer than its
                        # timeout argument, and a budget accounted in nominal
                        # quanta under-counts exactly when the coordinator is most
                        # loaded (binding detail 3).
                        _spent = self.charge_inbound_saturation(
                            state, time.perf_counter() - _put_t0,
                            kind="result", conn=rawsock)
                        if reader_stop.is_set():
                            exit_reason = RX_SHUTDOWN_STOP
                            break
                        if _spent >= saturation_budget:
                            # The emergency REQUEST is raised once, at the tail of
                            # this method, so it carries THE reader-exit record
                            # rather than a second construction of the same fact —
                            # the `TerminalRecord` discipline (one object, three
                            # surfaces) applied to the reader's own exit.
                            exit_reason = RX_INFRASTRUCTURE_TERMINAL_EXIT
                            saturation_exhausted_where = "reader_result"
                            saturation_spent = _spent
                            break
                if not _delivered_ok:
                    held_envelope_discarded = True
                    break
                if put_credit_id is not None:
                    # From here the barrier owes this token a disposition before
                    # this connection may decode anything else.
                    delivered_credit_id = put_credit_id
                # [S172-BP AMENDMENT F1-R] THE RESERVATION RIDES WITH THE ENVELOPE.
                # Round 1 called `_release_resume_credit(..., delivered=True)` HERE.
                # That was ingress, not consumption: the staging slot this wake was
                # granted on is still physically free until the serve loop dispatches
                # this envelope into `enqueue_staging`, so clearing here let the next
                # FIFO head take a second wake on the SAME slot. The clear now
                # belongs to the serve loop's disposition (F1-R §4 i-iv); all this
                # thread records is that the hand-off has happened.
                credit_delivered = True
            else:
                # [ATTEMPT-6 E0] THE LOOP CONDITION ITSELF. A reader whose global
                # stop was set between iterations leaves with no `break` at all,
                # and — uniquely — its eof is suppressed below. That is correct at
                # shutdown, and it is exactly why the path is named as its own
                # class rather than left as an unlabelled fall-through.
                exit_reason = RX_SHUTDOWN_STOP
        except Exception as _exc:                                # noqa: BLE001
            # The catch-all for a raise from the reader's OWN body. It is recorded
            # and re-raised below — after the exit record and the reasoned EOF — so
            # the connection is still reaped AND a genuine bug still reaches
            # `threading.excepthook` instead of vanishing.
            internal_exc = _exc
            exit_reason = RX_READER_INTERNAL_ERROR
            exit_exc_class = type(_exc).__name__
            logger.exception(
                "[MINER-SESSION] READER_INTERNAL_ERROR connection_id=%s",
                state.connection_id)
        finally:
            # A held envelope belongs to a trial that is terminal or a connection
            # that is going away; dropping it is the documented disposition (§1.5).
            pending_envelope = None
            # ORDER IS LOAD-BEARING: deregister FIRST, then clear the credit. A
            # grant can only target a connection that is still in
            # `_paused_connections`, so once this conn has left the registry no
            # grant can land on it — whereas clearing first would leave a window in
            # which a grant lands on a record about to be removed and the credit is
            # never cleared by anyone, wedging the whole paused fleet.
            #
            # [S172-BP AMENDMENT F1-R] AND THE CLEAR IS NOW CONDITIONAL. A wake that
            # delivered NOTHING must still not reserve the observation forever — but
            # a wake that DID deliver has handed its reservation to the serve loop,
            # and clearing it here would reopen the exact window F1-R closes (the
            # envelope is in `inbound`, the slot is still free, and the next FIFO
            # head would wake on it). For a delivered wake the disposition paths own
            # the clear: dispatch, eof, already-dropped socket, or trial-terminal.
            self.deregister_paused_connection(rawsock, reason="reader_exit")
            if not credit_delivered:
                self._release_resume_credit(rawsock, delivered=False,
                                            disposition="reader_exit_undelivered")
        # ---- THE EXIT RECORD, AT THE EXIT (§1.4) -----------------------------
        _worker_id = (worker_by_sock.get(rawsock)
                      if worker_by_sock is not None else None)
        exit_record = self._emit_reader_exit(
            state, exit_reason, exc_class=exit_exc_class,
            held_envelope_discarded=held_envelope_discarded,
            worker_id=_worker_id)
        # ---- THE INFRASTRUCTURE TERMINAL, IF `S` WAS EXHAUSTED (§8.2.2) ------
        # Raised HERE, outside every loop and immediately before this thread ends,
        # so CARD-1 holds structurally: at most ONE emergency event per reader
        # thread, for the lifetime of that thread.
        if saturation_exhausted_where is not None:
            self.raise_infrastructure_terminal(
                emergency, TC_INBOUND_SATURATION_TIMEOUT,
                where=saturation_exhausted_where, state=state,
                spent=saturation_spent, exit_record=exit_record,
                budget_s=saturation_budget, worker_id=_worker_id,
                inbound=inbound)
        elif not reader_stop.is_set():
            # ---- THE REASONED EOF, ORDERED BEHIND OUR OWN ENVELOPES ----------
            # P-ORD: this thread is the sole producer of this connection's
            # envelopes, it issued every `inbound.put` sequentially from one thread
            # of control, `queue.Queue` is FIFO and the drain consumes strictly in
            # `get` order — so `_drop_conn` (reached only from the eof branch) runs
            # after every one of this connection's envelopes has been dispatched.
            self._deliver_reader_eof(
                inbound, rawsock, state, exit_record, reader_stop,
                emergency=emergency, budget_s=saturation_budget,
                worker_id=_worker_id)
        if internal_exc is not None:
            raise internal_exc

    def _drop_conn(self, rawsock, fs_by_sock, worker_by_sock, fs_by_worker,
                   wconn_by_worker=None, registered=None, *,
                   stage_idx=None, stage_assigned=None, eligible_fn=None,
                   conn_state=None, close_intent=None,
                   reader_exit=None) -> None:
        """Drop a connection and EVICT its worker identity from every structure the
        eligible pool is built from (Defect 3 C5): fs_by_worker, wconn_by_worker,
        self.connections, registered — so a worker whose socket is gone is never
        handed NEW stripes. Identity is evicted ONLY if THIS dropped socket is the
        one currently bound to the worker_id, so a fenced replacement that legitimately
        rebound the same worker_id to a DIFFERENT live socket is NOT evicted.

        [DEFECT A §15] The eviction used to be SILENT, which is the whole reason
        attempt 2 could not name the two workers it lost — the trial reported
        "23 admitted" and nothing anywhere said which two were missing or when.
        `WORKER_DISCONNECTED` now brackets the drop with the worker_id, the stage
        it happened in, and the eligible count AFTER the eviction, so a future
        23/25 names its two IDs directly instead of being reconstructed
        indirectly. `stage_idx`/`stage_assigned`/`eligible_fn` come from the serve
        loop that owns them; where a caller cannot supply one it is reported as
        UNOBSERVED and never as a zero (a zero eligible pool is a real and very
        different fact from an unmeasured one).

        [ATTEMPT-6 §8.3.1 / §8.3.2c] THE CLOSE INTENT IS RECORDED **AND EMITTED**
        AS THE FIRST STATEMENT, BEFORE THE FIRST IDENTITY-MAP MUTATION.

        Before `shutdown()` would not have been enough. The chronology is:
        `fs_by_sock.pop` (:first) -> eviction -> `WORKER_DISCONNECTED` -> only THEN
        `rawsock.shutdown(SHUT_RDWR)`, which is the earliest instant the reader can
        wake. So on a coordinator-initiated drop the disconnect record is emitted
        BEFORE the reader can observe anything, and a later reader log cannot
        retroactively become part of an already-emitted event.

        And a marker alone is not enough either (R3.4). The read-deadline scan runs
        AFTER the inbound drain in the same iteration, so this ordering is
        reachable: a reader takes an INDEPENDENT transport error, emits its
        `READER_EXIT` with a null intent (the marker does not exist yet), the serve
        loop then reaches the scan and calls `_drop_conn` — where `wid is None`,
        so no `WORKER_DISCONNECTED` is emitted at all. The coordinator would have
        known something and written it nowhere: attempt 5's condition in miniature.
        `CONNECTION_CLOSE_INTENT` is therefore emitted on its own account, on ANY
        non-null intent, WHETHER OR NOT A WORKER IS BOUND.

        It is NOT merged with `READER_EXIT` and it claims NO causation: a marker
        proves the coordinator INTENDED to close, never that its `shutdown()`
        produced the exception the reader observed. Three records, correlated by
        `connection_id`; any subset may exist, and which subset exists is itself
        the chronology."""
        # ---- STEP 0: the coordinator's own decision, before anything else ----
        _conn_id = (conn_state.connection_id if conn_state is not None
                    else RX_UNOBSERVED)
        if close_intent is not None:
            if conn_state is not None:
                # FIRST-WRITER-WINS, the same rule and reason as Defect A's
                # `_stop_cause`: a second `_drop_conn` on the same socket must not
                # rewrite the original intent.
                conn_state.record_close_intent(close_intent, time.time())
            logger.warning(
                "[MINER-SESSION] CONNECTION_CLOSE_INTENT %s",
                json.dumps({
                    "event": "CONNECTION_CLOSE_INTENT",
                    "connection_id": _conn_id,
                    "coordinator_close_intent": close_intent,
                    "at": time.time(),
                    # `<known>` or UNOBSERVED — NEVER a fabricated null identity.
                    "worker_id": worker_by_sock.get(rawsock, RX_UNOBSERVED),
                    "stage_idx": stage_idx,
                }, default=str, sort_keys=True))
        fs = fs_by_sock.pop(rawsock, None)
        wid = worker_by_sock.pop(rawsock, None)
        identity_evicted = False
        if wid is not None:
            # Only evict the worker_id's identity if the mapping still points at THIS
            # socket (guards the fenced-replacement case from Defect 3 C4).
            if fs is None or fs_by_worker.get(wid) is fs:
                fs_by_worker.pop(wid, None)
                if wconn_by_worker is not None:
                    wconn_by_worker.pop(wid, None)
                self.connections.pop(wid, None)
                if registered is not None and wid in registered:
                    registered.remove(wid)
                # [S172-BP AMENDMENT F2] No grace outlives its connection. The
                # grace bridges a renewal that is in flight ON THIS CONNECTION;
                # once the connection is gone there is nothing in flight, and the
                # worker's silence is genuine again.
                self.clear_capacity_resume_grace(wid)
                identity_evicted = True
            # [DEFECT A §15] Emitted AFTER the eviction so the count is the pool the
            # next admission check will actually see. `identity_evicted=False` is the
            # fenced-replacement case: this socket died but the worker_id is live on
            # a DIFFERENT socket, so the pool did not shrink — recorded as the
            # distinct fact it is rather than logged as a lost worker.
            if eligible_fn is None:
                eligible_after, obs_status = None, "UNOBSERVED"
            else:
                eligible_after, obs_status = len(eligible_fn()), "OBSERVED"
            # [ATTEMPT-6 §1.4 hop 3] The provenance fields are ADDITIVE — same
            # logger, same `[MINER-SESSION]` prefix, same sorted-JSON shape — so
            # every existing grep and parser keeps working. Where the drop was not
            # reader-initiated the reader's fields read UNOBSERVED and NEVER a
            # synthesized transport reason: Defect A §15's own rule, applied to a
            # second field.
            _record = {
                "event": "WORKER_DISCONNECTED",
                "worker_id": wid,
                "stage_idx": stage_idx,
                "stage_assigned": stage_assigned,
                "identity_evicted": identity_evicted,
                "obs_status": obs_status,
                "eligible_count_after_drop": eligible_after,
            }
            if reader_exit is not None:
                _record.update(reader_exit.as_fields())
            else:
                _record.update({
                    "connection_id": _conn_id,
                    "reader_exit_reason": RX_UNOBSERVED,
                    "reader_exit_exc_class": None,
                    "reader_exit_at": None,
                    "held_envelope_discarded": RX_UNOBSERVED,
                    "drop_origin": (DROP_ORIGIN_COORDINATOR
                                    if close_intent is not None
                                    else RX_UNOBSERVED),
                    "coordinator_close_intent": close_intent,
                })
            logger.warning(
                "[MINER-SESSION] WORKER_DISCONNECTED %s",
                json.dumps(_record, default=str, sort_keys=True))
        # Defect 6 (C3): shutdown BEFORE close so a reader thread blocked in recv on
        # this socket is woken (recv returns EOF) AND the peer promptly sees the FIN
        # — a bare close() on a socket with a concurrent blocked recv may defer both.
        try:
            rawsock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        if fs is not None:
            try:
                fs.close()
            except Exception:
                pass

    def _serve_register_frame(self, msg, rawsock, node_allowlist, fs_by_sock,
                              worker_by_sock, wconn_by_worker, fs_by_worker,
                              registered, conn_meta, reader_threads, *,
                              stage_idx=None, stage_assigned=None,
                              eligible_fn=None, conn_state_by_sock=None,
                              timing=None, segment=None) -> str:
        """[ATTEMPT-6 §8.6.5] THE ONE REGISTER-HANDLING PATH.

        This block used to live inline in the serve loop's drain. P-1 gives a
        connection's FIRST REGISTER a second route in (the admission channel), and
        two copies of a registration handler are two things that can diverge — so
        the block is EXTRACTED, not copied, and both routes call this. A gate
        asserts by AST that `_serve_register` has exactly ONE caller in the
        module, which is this method.

        `_serve_register` itself is BYTE-UNCHANGED: only its call site moved.

        [U-34 (b), design v6 3.3, 3.5] ALLOCATION MODE ONLY (`self._alloc_gate` is
        None on every existing route): (1) BEFORE any bind, the pair check, and
        [s352a N1] a refusal while the allocation is CLOSING; a refusal drops the
        socket the way the duplicate path does and its reader handle goes to the
        allocation's evicted list (the fourth eviction site, v6 [v5 G5]);
        (2) after a NEW binding that is not quarantined, `trial_boundary` is sent on
        this connection and the send recorded. A REFUSAL is an UNBOUND socket and
        takes the duplicate path's own `_drop_conn` call (one site, the intent
        named); a FAILED SEND is a transport loss on a BOUND socket, so the
        coordinator only shuts the socket down and the existing reader-EOF path
        drops it (no new coordinator-side drop of a bound socket; attempt-6 RXP-1/8)."""
        _gate = getattr(self, "_alloc_gate", None)
        _refusal = None
        if _gate is not None:
            _was_bound = worker_by_sock.get(rawsock) is not None
            if not _was_bound:
                _refusal = _gate.register_refusal(msg)
        elif (getattr(msg, "allocation_id", "")
              and worker_by_sock.get(rawsock) is None):
            # [U-34 (b), v6 Q3 matrix, A9c] a worker WITH a token at a coordinator
            # with NO allocation is refused before any bind. No existing worker
            # sends the key (PROTO drops it when empty), so today's peers never
            # reach this branch.
            _refusal = (f"worker {msg.worker_id!r} carries allocation "
                        f"{msg.allocation_id!r}; this coordinator has no allocation")
        _tm = None if (timing is None or segment is None) else timing.start()
        if _refusal is not None:
            logger.warning("[ALLOC] REGISTER refused before bind: %s", _refusal)
            status = "reject_allocation"
        else:
            status = self._serve_register(
                msg, rawsock, node_allowlist, fs_by_sock, worker_by_sock,
                wconn_by_worker, fs_by_worker, registered, eligible_fn=eligible_fn)
        if _tm is not None:
            timing.stop(segment, _tm)
        meta = conn_meta.get(rawsock)
        if status == "ok":
            if meta is not None:
                meta["registered"] = True
        elif status in ("reject_dup_worker", "reject_allocation"):
            # a second socket for an already-live worker_id — drop it.
            # It was never bound, so the guard leaves the ORIGINAL
            # worker's identity intact (Defect 3 C4/C5).
            # [ATTEMPT-6 §8.3] A COORDINATOR DECISION: the intent is recorded and
            # emitted before the first identity-map mutation. Note that this
            # socket is UNBOUND by construction (`_serve_register` returns this
            # status before the binding), so no `WORKER_DISCONNECTED` can be
            # emitted for it — which is precisely why `CONNECTION_CLOSE_INTENT`
            # has to be a record of its own rather than a field on that one.
            # [U-34 (b)] "reject_allocation" (v6 3.3): refused BEFORE any bind,
            # so it is unbound by construction too; the fourth eviction site.
            _cs = (None if conn_state_by_sock is None
                   else conn_state_by_sock.get(rawsock))
            self._drop_conn(rawsock, fs_by_sock, worker_by_sock,
                            fs_by_worker, wconn_by_worker, registered,
                            stage_idx=stage_idx,
                            stage_assigned=stage_assigned,
                            eligible_fn=eligible_fn,
                            conn_state=_cs,
                            close_intent=(CLOSE_INTENT_DUP_REJECT
                                          if status == "reject_dup_worker"
                                          else "allocation_refused"))
            conn_meta.pop(rawsock, None)
            _ev_th = reader_threads.pop(rawsock, None)
            if conn_state_by_sock is not None:
                conn_state_by_sock.pop(rawsock, None)
            if _gate is not None:
                _gate.alloc.discard_socket(rawsock)
                _gate.alloc.note_evicted_reader(
                    getattr(_cs, "connection_id", None), _ev_th, status)
        # reject_rebind: leave the socket bound to its ORIGINAL id
        # (already registered); ignore the stray REGISTER frame.
        if (_gate is not None and status == "ok" and not _was_bound
                and rawsock not in _gate.conns):
            _wc = wconn_by_worker.get(msg.worker_id)
            if _wc is not None and not _wc.quarantined:
                _ok, _err = True, None
                try:
                    fs_by_sock[rawsock].send_msg(_gate.boundary_message(msg.worker_id))
                except Exception as exc:              # noqa: BLE001
                    _ok, _err = False, f"{type(exc).__name__}: {exc}"
                _gate.note_boundary_sent(rawsock, msg, _ok, _err)
                if not _ok:
                    # v6 3.5 row 3: a transport loss; never retried on this
                    # connection. The reader wakes, exits, and its EOF drops it.
                    try:
                        rawsock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    return "boundary_send_failed"
            elif _wc is not None and _wc.quarantined:
                _gate.alloc.note_quarantine(msg.worker_id, _wc.quarantine_reason)
        return status

    def _serve_register(self, msg, rawsock, node_allowlist, fs_by_sock,
                        worker_by_sock, wconn_by_worker, fs_by_worker,
                        registered, *, eligible_fn=None) -> str:
        """Bind ONE worker to this socket. Returns a status:
          "ok"               — registered (or a benign re-send of the SAME id)
          "reject_rebind"    — a REGISTER arrived on an already-bound socket claiming
                               a DIFFERENT id; the socket stays bound to the original
          "reject_dup_worker"— this worker_id is already live on ANOTHER socket

        Defect 3 (C4): a socket registers exactly once, and at most one live socket
        maps to any worker_id — no `[A,B]` rebind, no two sockets sharing an id."""
        already = worker_by_sock.get(rawsock)
        if already is not None:
            if already == msg.worker_id:
                return "ok"   # idempotent re-send of the same identity — harmless
            logger.warning(
                "REGISTER on already-bound socket (bound=%s, new=%s) — rejecting "
                "rebind (Defect 3), socket stays bound to %s",
                already, msg.worker_id, already)
            return "reject_rebind"
        existing_fs = fs_by_worker.get(msg.worker_id)
        if existing_fs is not None and existing_fs is not fs_by_sock.get(rawsock):
            logger.warning(
                "worker_id %s already connected on another live socket — rejecting "
                "the duplicate registration (Defect 3)", msg.worker_id)
            return "reject_dup_worker"
        node = self._resolve_node_config(msg.worker_id, msg.hostname, node_allowlist)
        # [RESOLVED EXECUTION SET — G-NO-INFERENCE] The defect Beta named lived
        # exactly here: `_resolve_node_config` FILTERS NOTHING (it falls back to
        # the configured spool root for an undescribed hostname), there was no
        # expected-membership list anywhere, and the only count in the system was
        # `expected_workers` — so a worker from any host became eligible by the
        # single act of dialling in, and a pool assembled from strangers could
        # satisfy the admission threshold. Membership is now decided against the
        # set that was frozen BEFORE the run started. `expected_workers`,
        # `worker_pool_size`, the bounded-admission window and the Blocker-3
        # matrix are all untouched — an unlisted worker simply never enters
        # `_eligible()`, which is what "must not become eligible" means.
        _admitted, _admission_reason = _execution_set_admission(msg.worker_id)
        if not _admitted:
            logger.warning("[EXEC-SET] %s", _admission_reason)
        wconn = self.register_worker(
            worker_id=msg.worker_id, hostname=msg.hostname, backend=msg.backend,
            capabilities=msg.capabilities, node_config=node,
            admission_reason=_admission_reason)
        worker_by_sock[rawsock] = msg.worker_id
        wconn_by_worker[msg.worker_id] = wconn
        fs_by_worker[msg.worker_id] = fs_by_sock[rawsock]
        if msg.worker_id not in registered:
            registered.append(msg.worker_id)
        if wconn.quarantined:
            logger.warning("worker %s registered but quarantined: %s",
                           msg.worker_id, wconn.quarantine_reason)
        # [DEFECT A §15] The other half of the bracket. A first registration and a
        # RE-registration after a transport loss are the same code path here (which
        # is correct — the frozen cohort, not the socket's history, decides
        # eligibility), but they are very different events to read afterwards, so
        # the record names which one it was and how big the pool is now.
        self._registration_generation[msg.worker_id] = (
            self._registration_generation.get(msg.worker_id, 0) + 1)
        generation = self._registration_generation[msg.worker_id]
        if eligible_fn is None:
            eligible_after, obs_status = None, "UNOBSERVED"
        else:
            eligible_after, obs_status = len(eligible_fn()), "OBSERVED"
        event = "WORKER_REGISTERED" if generation == 1 else "WORKER_RECONNECTED"
        logger.warning(
            "[MINER-SESSION] %s %s", event,
            json.dumps({
                "event": event,
                "worker_id": msg.worker_id,
                "registration_generation": generation,
                "quarantined": wconn.quarantined,
                "obs_status": obs_status,
                "eligible_count_after_register": eligible_after,
            }, default=str, sort_keys=True))
        return "ok"

    def dispatch_inbound_result(self, msg, rawsock, run_id, bound_worker_id,
                                wconn_by_worker, eligible_provider,
                                credit_id: Optional[int] = None) -> None:
        """[S172-BP AMENDMENT F1-R] The serve loop's DISPOSITION-BOUNDED dispatch of
        one decoded envelope.

        `_serve_dispatch` is called verbatim and is NOT modified; the only thing
        added is the `finally` that ends the ingress reservation once the envelope
        has been definitively disposed of. The `finally` covers dispositions (i),
        (ii) and (iii) in one place precisely because they are indistinguishable
        from out here — accepted into staging, retained in the deferred queue, or
        dropped by the existing fence, the envelope is in all three cases no longer
        pending, which is the whole content of the invariant.

        [S172-BP AMENDMENT F1-R2a] IT FIRES ON THE EXACT CREDITED ENVELOPE, AND
        NOTHING ELSE. Round 2 argued that the credited envelope is "by construction
        the first `sub_stripe_result` the connection delivers after its resume" and
        cleared on `rawsock is holder`. That reasoning covers LATER traffic only. An
        OLDER result of the same connection's — already sitting in `inbound` before
        the pause began — arrives FIRST, is dropped by the existing identity/
        attempt/dedup/terminal fence (consuming no capacity whatsoever), and under
        the socket-only test its `finally` released the credit while the credited
        envelope was still queued behind it on a still-free slot. The token the
        envelope carries is the identity: an envelope with `credit_id is None` is
        UNCREDITED and clears nothing, no matter which socket it came in on.

        This is a SEAM, not a second dispatch path: the serve loop calls it instead
        of calling `_serve_dispatch` directly, so the clear cannot be forgotten at
        one call site, and a gate can drive the REAL disposition sequence rather
        than modelling it."""
        try:
            self._serve_dispatch(msg, run_id, bound_worker_id, wconn_by_worker,
                                 eligible_provider)
        finally:
            if getattr(msg, "message_type", None) == "sub_stripe_result":
                self._release_resume_credit_exact(
                    rawsock, credit_id, delivered=True, disposition="dispatch")

    def _serve_dispatch(self, msg, run_id, bound_worker_id, wconn_by_worker,
                        eligible_provider) -> None:
        """Route ONE inbound stripe-flow message received on a socket whose bound
        identity is `bound_worker_id`.

        Defect 3: the bound identity — NOT msg.worker_id — is authoritative. A
        message whose worker_id != the receiving socket's bound id is a spoof and
        is dropped BEFORE resolving any connection or touching the ledger.
        Every accepted stripe-flow message then passes accept_stripe_message (L1).
        Defect 4: staging runs OFF this dispatch loop (bounded staging executor)."""
        mt = msg.message_type
        msg_worker_id = getattr(msg, "worker_id", None)
        # Defect 3: connection-bound identity enforced at dispatch.
        if bound_worker_id is None or msg_worker_id != bound_worker_id:
            logger.warning(
                "identity mismatch (Decision A): socket bound=%r but msg.worker_id=%r"
                " — dropping %s, no ledger mutation", bound_worker_id, msg_worker_id, mt)
            return
        wconn = wconn_by_worker.get(bound_worker_id)
        if wconn is None:
            return

        if mt == "heartbeat":
            # [F1 §6] Heartbeat remains valid, and is now ONE OF TWO liveness
            # sources rather than the only one. Same predicate as progress.
            _hb_renewed = self._renew_active_lease(
                wconn, run_id, getattr(msg, "current_stripe_id", None),
                bound_worker_id, source="heartbeat")
            # [R1-D] A HEARTBEAT IS AN ACCEPTED, LEASE-RENEWING FRAME, and it is
            # counted as its own class. This is the counter that would have
            # settled the question R1-E withdrew: a heartbeat renews the lease
            # WITHOUT producing a shard row, so `lease_expires_at - timeout` is
            # only a claim time if no heartbeat was accepted after the claim —
            # which nothing in attempt 6 recorded either way.
            _hb_stripe = getattr(msg, "current_stripe_id", None)
            if _hb_stripe:
                self.note_stripe_frame_accepted(
                    run_id, _hb_stripe, bound_worker_id,
                    self.frame_queue_residency(msg),
                    kind="heartbeat", renewed=bool(_hb_renewed))
                # [R2-2] THE CLOCK MOVES ONLY IF THE LEDGER SAID YES. A
                # heartbeat that passed the identity fence and was then refused
                # by `renew_lease`'s WHERE clause renewed NOTHING, and must not
                # refresh the lease-progress age.
                if _hb_renewed:
                    self.note_stripe_renewing_progress(run_id, _hb_stripe)
            return
        if mt not in ("sub_stripe_result", "stripe_complete", "stripe_error"):
            return

        ok, reason = self.accept_stripe_message(
            wconn, run_id, msg.stripe_id, bound_worker_id, (ST_CLAIMED, ST_STAGING))
        if not ok:
            logger.warning("L1 fence dropped %s for %s: %s", mt, msg.stripe_id, reason)
            return
        # [H1/H2 §C] QUEUE RESIDENCY, ATTRIBUTED TO A NAMED STRIPE. Measured
        # here — after the L1 fence, so a spoofed or fenced frame cannot pollute
        # a legitimate stripe's ACCEPTED series, and before any staging work, so
        # the figure is arrival-to-processing and not arrival-to-completion.
        # Accumulated only; the emission is once, at the stripe boundary below.
        # [R1-D] the class is carried: `stripe_complete` and `stripe_error` are
        # terminal frames, not payload progress, and conflating them with
        # sub-results would make a stripe that delivered nothing but its own
        # completion look like it had progressed.
        self.note_stripe_frame_accepted(
            run_id, msg.stripe_id, bound_worker_id,
            self.frame_queue_residency(msg),
            kind=("subresult" if mt == "sub_stripe_result" else "terminal"))
        stripe = self.ledger.get_stripe(run_id, msg.stripe_id)
        attempt = stripe["current_attempt"]

        # [S172 D6] Provenance leg 3 of 3: the EFFECTIVE threshold, reported by
        # the worker off the real executor. Recorded per (stripe, attempt) —
        # sub-stripe values individually, so a disagreement between them stays
        # visible, and the stripe roll-up separately, so it can be reconciled
        # against their consensus. A None is recorded AS None, never dropped:
        # a missing value must not shorten the list into apparent agreement.
        if mt == "sub_stripe_result":
            self.record_substripe_effective(
                run_id, msg.stripe_id, attempt, msg.sub_index,
                getattr(msg, "effective_threshold", None))
        elif mt == "stripe_complete":
            self.record_stripe_complete_effective(
                run_id, msg.stripe_id, attempt,
                getattr(msg, "effective_threshold", None))

        if mt == "sub_stripe_result":
            # Defect 2: a duplicate (attempt, sub_index) is dropped BEFORE staging,
            # so it can never spawn a second reservation for one logical shard.
            inserted = self.ledger.record_substripe_result(
                run_id, msg.stripe_id, attempt, msg.sub_index, bound_worker_id,
                msg.seed_start, msg.seed_count, msg.survivor_count,
                remote_spool_path=(msg.spool_path or None),
                size_bytes=msg.size_bytes, sha256=msg.sha256)
            if not inserted:
                logger.warning("duplicate sub-stripe result %s/%s dropped",
                               msg.stripe_id, msg.sub_index)
                return
            # [F1 §6] PROGRESS IS LIVENESS. The result was accepted by the L1
            # fence AND newly inserted, so it is genuine forward progress on this
            # active attempt — renew. Placed AFTER `inserted` deliberately: a
            # replayed sub-stripe is not progress, and letting a duplicate renew
            # would make a stuck worker look alive by retransmitting.
            _sr_renewed = self._renew_active_lease(
                wconn, run_id, msg.stripe_id, bound_worker_id,
                source="sub_stripe_result")
            # [R2-2] Bound to the ACTUAL certified renewal RESULT, not to having
            # reached this line. The insert succeeded and the fence passed, but
            # `renew_lease` re-tests `state='claimed' AND claimed_by=worker` in
            # the same statement that writes the expiry — and it can still say no.
            if _sr_renewed:
                self.note_stripe_renewing_progress(run_id, msg.stripe_id)
            # Defect 4: stage OFF the dispatch loop (fetch/verify/rename/fsync in
            # the bounded staging executor).
            # [MP-1 DRAIN ATTRIBUTION] `enqueue_staging` runs SYNCHRONOUSLY ON
            # THE SERVE LOOP and takes `_admission_lock`, which the staging
            # executor's `_pump_deferred` also holds while it iterates the whole
            # deferred list. That makes this call the one place inside `msg`
            # where the drain can be blocked by work another thread is doing,
            # and it was previously invisible: it lived inside `msg_total` with
            # no sub-attribution at all. Charged, never altered — the call and
            # its arguments are unchanged.
            if msg.inline is not None:
                with self.phase_charge("staging"):
                    self.enqueue_staging("inline", wconn, run_id, msg.stripe_id,
                                         attempt, msg.sub_index, msg,
                                         eligible_provider)
            elif msg.spool_path:
                if self.transfer is None:
                    # Defect 4: a spooled result with no transfer adapter is a
                    # CONFIGURATION error — fail the stripe, do NOT silently ignore.
                    logger.error("spooled result but no transfer adapter configured "
                                 "— failing stripe %s (config error)", msg.stripe_id)
                    self.handle_stripe_failure(
                        run_id, msg.stripe_id, retryable=False,
                        eligible_workers=eligible_provider())
                    return
                with self.phase_charge("staging"):
                    self.enqueue_staging("remote", wconn, run_id, msg.stripe_id,
                                         attempt, msg.sub_index, msg,
                                         eligible_provider)
            else:
                logger.error("malformed result (neither inline nor spool) %s/%s "
                             "— failing stripe", msg.stripe_id, msg.sub_index)
                self.handle_stripe_failure(
                    run_id, msg.stripe_id, retryable=False,
                    eligible_workers=eligible_provider())
        elif mt == "stripe_complete":
            # [S172 elapsed_s persistence, Beta R4] the worker's own measurement is
            # threaded through verbatim; this call site used to drop it on the floor.
            self.ledger.record_stripe_complete(
                run_id, msg.stripe_id, attempt, bound_worker_id,
                msg.substripes_done, msg.survivors_total,
                elapsed_s=getattr(msg, "elapsed_s", None))
            # [H1/H2 §C/§E] THE STRIPE LIFECYCLE BOUNDARY — one emission, here.
            # Everything accumulated for this stripe since its claim is reported
            # exactly once: how many frames were accepted, how long each waited
            # between arrival and processing, and how much of that was deferral.
            # Emitted BEFORE `finalize_stripe`, which may terminate the trial.
            self.emit_stripe_rx_summary(run_id, msg.stripe_id, "stripe_complete")
            # Defect 4 (C3): a StripeComplete whose totals do not reconcile is a
            # definitive failure routed through the matrix, not a park in staging.
            _sc_check = self.finalize_stripe(run_id, msg.stripe_id,
                                             eligible_provider=eligible_provider)
            # [L-4 STAGING-ADMISSION STALL REPAIR] A stripe can reach `done` on two
            # paths, and before this only one of them resumed deferred work. The
            # staging-job path finalizes and then pumps (`_run_staging_job` tail).
            # THIS path finalizes and did not: when a stripe's last staging job
            # finished BEFORE its StripeComplete was processed, the stripe became
            # `done` here, its key stayed in `_admitted` (pruned only inside the
            # pump), every later attempt deferred behind it, and nothing pumped
            # again — an indefinite wait under serve_timeout=None (docs/LEADS.md L-4).
            #
            # The repair makes that state unreachable rather than recovering from
            # it later: whenever this finalize leaves the stripe complete, the pump
            # is HANDED to the staging executor — the thread pool that already runs
            # it from every staging-job completion. It is never called here: the
            # pump holds `_admission_lock` across a scan of `_deferred` with ledger
            # reads, and running it on the dispatch thread is exactly the contention
            # MP-1 measured. `submit` only enqueues. It is issued AFTER the finalize
            # returns, so `done` is already written when the pump's prune reads it.
            # The pump itself is unchanged: retained deferred payloads still claim a
            # freed slot before a paused reader is resumed, and admission is still
            # granted only by `_try_admit_locked` on a fresh liveness probe.
            if _sc_check.is_complete:
                try:
                    self._staging_exec().submit(self._pump_deferred)
                except RuntimeError as _sc_e:
                    # Only an executor already shut down (trial teardown) refuses.
                    logger.warning(
                        "[L-4] could not hand the staging pump to the executor after "
                        "%s/%s completed: %s", run_id, msg.stripe_id, _sc_e)
        elif mt == "stripe_error":
            self.emit_stripe_rx_summary(run_id, msg.stripe_id, "stripe_error")
            self.handle_stripe_failure(
                run_id, msg.stripe_id, retryable=msg.retryable,
                eligible_workers=eligible_provider())

    def _renew_active_lease(
        self, wconn, run_id: str, stripe_id: Optional[str], worker_id: str,
        source: str, now: Optional[float] = None,
    ) -> bool:
        """[F1 §6] THE renewal predicate. One construction, both liveness sources.

        Beta calls the scope distinction load-bearing:
            *progress on THIS active attempt renews THIS active attempt* —
            NOT *any traffic from the host keeps everything it owns alive.*

        Every forbidden case is rejected by a named branch, and all but two are
        rejected by machinery that already existed and is already gated:

        | forbidden                | rejected by                                  |
        |--------------------------|----------------------------------------------|
        | wrong worker             | `accept_stripe_message` — `conn.worker_id !=` |
        |                          | `msg_worker_id`, and `claimed_by != worker`  |
        | wrong stripe             | `accept_stripe_message` — unknown stripe /   |
        |                          | `claimed_by` mismatch                        |
        | stale attempt            | `accept_stripe_message` — ledger              |
        |                          | `current_attempt` vs the CONNECTION's         |
        |                          | recorded assignment attempt                  |
        | late result, prior attempt | same attempt check; the retry path also    |
        |                          | re-claims to a DIFFERENT worker              |
        | not compute-active       | permitted-states `(ST_CLAIMED,)` — a         |
        |                          | `staging` stripe has no compute lease        |
        | invalid/rejected result  | caller: only reached when the L1 fence passed |
        |                          | AND `record_substripe_result` newly inserted  |
        | `status` frame           | caller: `_serve_dispatch` returns before any  |
        | `register`               | renewal for every type outside the two above  |

        The final authority is `renew_lease` itself, whose WHERE clause re-tests
        `state='claimed' AND claimed_by=worker` in the same statement that writes
        the new expiry — so even a caller that reasoned wrongly cannot extend the
        lease of a stripe the worker does not currently own."""
        if not stripe_id:
            return False
        ok, why = self.accept_stripe_message(
            wconn, run_id, stripe_id, worker_id, (ST_CLAIMED,))
        if not ok:
            logger.debug(
                "[F1] lease renewal REFUSED (%s) worker=%s stripe=%s: %s",
                source, worker_id, stripe_id, why)
            return False
        now = time.time() if now is None else now
        renewed = self.ledger.renew_lease(
            run_id, stripe_id, worker_id,
            now + self.config.compute_lease_timeout)
        # [S172-BP §1.4/F2 — the RESUME GRACE, unchanged and deliberately kept]
        # This is the certified back-pressure protection, NOT this amendment's F2.
        # It solves a different problem (coordinator-CAUSED silence must not enter
        # the worker-failure matrix) and the two are complementary: the grace
        # bridges a pause, and the first real renewal after resume ends it. Gated
        # on the LEDGER's own answer, so a renew that did not land leaves the
        # bridge up until its own bound.
        if renewed and self.clear_capacity_resume_grace(worker_id):
            logger.info(
                "[S172-BP] resume_grace_cleared worker=%s stripe=%s "
                "— renew_lease succeeded via %s", worker_id, stripe_id, source)
        return renewed

    def _dispatch_pending(self, run_id, family_name, phase, fs_by_worker,
                          dispatched, dataset_path, dataset_sha256, window_size,
                          sessions, window_anchor, generator_phase, residues,
                          trial_number,
                          forward_threshold, reverse_threshold) -> None:
        """Send a StripeAssignMessage for every CLAIMED stripe not yet dispatched
        for its current (worker, attempt) — covers initial assignment AND matrix
        reassignment (which re-claims to a DIFFERENT worker at attempt+1).

        [S172 D6] The trial's requested forward/reverse thresholds are threaded in
        from the persisted trial context and handed to the ONE chokepoint
        (`build_stripe_assign_payload`), which direction-resolves them per stripe.
        They are REQUIRED here — no getattr default, no `or 0.25`."""
        for stripe in self.ledger.all_stripes(run_id):
            if stripe["state"] != ST_CLAIMED:
                continue
            wid = stripe["claimed_by"]
            attempt = stripe["current_attempt"]
            key = (stripe["stripe_id"], wid, attempt)
            if key in dispatched:
                continue
            fs = fs_by_worker.get(wid)
            if fs is None:
                continue
            # [U-34 (b), v6 3.5 [v4 Q1b]] THE SEND GATE, allocation mode only: the
            # connection about to be used must be boundary-confirmed; [s352a N1]
            # and nothing is sent once the allocation is CLOSING. A skipped stripe
            # stays CLAIMED, out of `dispatched`, with no threshold record.
            _gate = getattr(self, "_alloc_gate", None)
            if _gate is not None and not _gate.dispatch_allowed(fs.sock):
                continue
            payload = self.build_stripe_assign_payload(
                dataset_path, window_size, sessions, window_anchor, residues,
                dataset_sha256=dataset_sha256, phase=phase,
                forward_threshold=forward_threshold,
                reverse_threshold=reverse_threshold,
                generator_phase=generator_phase,
                # [SKIP-DELIVERY SWITCH] set by run_trial_miner only when the switch is
                # on; absent -> None -> the baseline payload.
                skip_range=(getattr(self, "_constant_skip_delivery", None) or {}).get(run_id))
            # Provenance leg 2 of 3: what the payload ACTUALLY carried, recorded
            # per (stripe, attempt) and marked D6-generated EXPLICITLY — this
            # assignment now owes the parent an effective-threshold report, and
            # its absence will fail the trial closed before commit.
            self.record_assignment_threshold(
                run_id, stripe["stripe_id"], attempt, phase,
                payload["min_match_threshold"], d6_generated=True)
            try:
                fs.send_msg(StripeAssignMessage(
                    worker_id=wid, stripe_id=stripe["stripe_id"],
                    trial_number=trial_number, prng_type=family_name,
                    family_name=family_name, seed_start=stripe["seed_start"],
                    seed_count=stripe["seed_count"], phase=phase, attempt=attempt,
                    payload=payload))
                dispatched.add(key)
            except Exception as e:
                logger.warning("dispatch to %s failed: %s", wid, e)


# ===========================================================================
# Integration entry point
# ===========================================================================
def workflow_stages_for(prng_base: str, test_both_modes: bool):
    """§6.8 test-both-modes workflow → the ordered (family, phase) STAGES a trial
    runs (Defect 6). CONSTANT IS ALWAYS BIDIRECTIONAL — phases 1 (forward) and 2
    (reverse) run for every trial, exactly as legacy Step 1 does ("PART 1:
    CONSTANT SKIP TEST (Always runs)", window_optimizer_integration_final.py:561+).
    The HYBRID PAIR (phases 3/4, variable skip) runs ONLY when test_both_modes.

    D1.0 correction [TB-D1-B1]: the pre-D1.0 `test_both_modes=False` branch
    returned the forward-constant stage ALONE, so such a trial executed no P2
    reverse pass and could never produce a constant bidirectional population."""
    if test_both_modes:
        return [(prng_base, 1),
                (f"{prng_base}_reverse", 2),
                (f"{prng_base}_hybrid", 3),
                (f"{prng_base}_hybrid_reverse", 4)]
    return [(prng_base, 1),
            (f"{prng_base}_reverse", 2)]


# ---------------------------------------------------------------------------
# [S172 Staging Part B] Coordinator staging resolution + startup validation
#
# Beta's binding ruling: the production coordinator must NOT auto-detect
# /dev/shm/prng/miner. Worker-local OUTPUT keeps its documented
# `null -> /dev/shm/prng/miner` auto-detect (resolve_miner_output_dir(),
# range_miner_worker.py) — coordinator STAGING is a different thing, with
# different ownership, lifetime and capacity, and `null` is INVALID at the
# production boundary.
#
# Why: coordinator staging is local to the Zeus/VM101 box and receives payloads
# pulled from EVERY worker's spool. On tmpfs those bytes are RAM. The default
# staging_high_water_bytes (16 GiB) exceeds both /dev/shm (7.78 GiB) and total
# RAM (15.9 GiB, swap 0) on VM101 — so the admission control that exists to
# prevent an OOM could not bind before the OOM occurred.
# ---------------------------------------------------------------------------

#: Filesystem types that are RAM-backed, not disk-backed. Coordinator staging on
#: any of these is refused for the approved Phase-7 configuration.
_RAM_BACKED_FSTYPES = frozenset({"tmpfs", "ramfs", "devtmpfs"})

#: Operational headroom demanded ON TOP OF the configured high-water mark:
#: 10% of the high-water, never less than 1 GiB. Staging is not the only writer
#: to the filesystem (ledger DB, provenance records, the run's own artifacts), so
#: a filesystem sized to EXACTLY the high-water is not a safe configuration.
_STAGING_HEADROOM_FLOOR_BYTES = 1024 ** 3


def _staging_headroom_bytes(high_water_bytes: int) -> int:
    """Operational headroom required above the configured high-water mark."""
    return max(_STAGING_HEADROOM_FLOOR_BYTES, int(high_water_bytes) // 10)


def _filesystem_type_for(path: str) -> Optional[str]:
    """Filesystem type backing `path`, via the longest matching /proc/mounts
    mount point. Returns None if it cannot be determined — an UNDETERMINED
    filesystem is never reported as disk-backed (VIR-5: unobservable is not
    clean)."""
    try:
        with open("/proc/mounts", "r") as fh:
            entries = []
            for line in fh:
                parts = line.split()
                if len(parts) >= 3:
                    # /proc/mounts octal-escapes spaces etc. in the mount point.
                    mount_point = parts[1].encode().decode("unicode_escape")
                    entries.append((mount_point, parts[2]))
    except OSError:
        return None
    real = os.path.realpath(path)
    best_mp, best_type = None, None
    for mount_point, fstype in entries:
        if real == mount_point or real.startswith(
                mount_point.rstrip("/") + "/") or mount_point == "/":
            if best_mp is None or len(mount_point) > len(best_mp):
                best_mp, best_type = mount_point, fstype
    return best_type


def resolve_coordinator_staging_dir(
    staging_dir: Optional[str],
    miner_output_dir: Optional[str],
    *,
    warn: bool = True,
) -> str:
    """[Part B §1.1] Resolve the CANONICAL coordinator staging directory.

    `staging_dir` is canonical. `miner_output_dir` is a TEMPORARY
    backward-compatible alias. The five rules, implemented exactly:

      1. only `staging_dir` set                  -> use it
      2. only an explicit `miner_output_dir` set -> populate `staging_dir`,
                                                    with a deprecation warning
      3. both set and they DIFFER                -> FAIL CLOSED
      4. neither set                             -> FAIL CLOSED
      5. any implicit /dev/shm fallback           -> PROHIBITED (never reached:
                                                    rule 4 fails first, and no
                                                    auto-detect is called here)

    Rule 5 is enforced by CONSTRUCTION, not by a check: this function contains no
    fallback candidate at all. `resolve_miner_output_dir()` is deliberately NOT
    called — that resolver remains correct for its own subject (worker-local
    output) and is left untouched.

    Raises StagingConfigurationError (non-retryable) for rules 3 and 4.
    """
    canonical = (staging_dir or "").strip() or None
    alias = (miner_output_dir or "").strip() or None

    if canonical and alias:
        if os.path.abspath(canonical) != os.path.abspath(alias):
            raise StagingConfigurationError(
                "[Part B §1.1 rule 3] conflicting coordinator staging configuration: "
                f"staging_dir={canonical!r} and miner_output_dir={alias!r} differ. "
                "staging_dir is canonical; remove the deprecated miner_output_dir "
                "alias or set both to the same path.")
        return canonical                                    # rule 1 (identical)

    if canonical:
        return canonical                                    # rule 1

    if alias:                                               # rule 2
        if warn:
            logger.warning(
                "[Part B §1.1 rule 2] DEPRECATED: coordinator staging resolved from "
                "miner_output_dir=%r. `staging_dir` is the canonical field; "
                "miner_output_dir is a temporary backward-compatible alias and the "
                "production manifest must populate staging_dir.", alias)
        return alias

    # rule 4 — and, by construction, rule 5.
    raise StagingConfigurationError(
        "[Part B §1.1 rule 4] coordinator staging is not configured: neither "
        "`staging_dir` (canonical) nor `miner_output_dir` (deprecated alias) is "
        "set. There is NO implicit /dev/shm fallback for coordinator staging "
        "(rule 5, PROHIBITED) — worker-local output auto-detect is a different "
        "subject and is unaffected. Declare `staging_dir` in "
        "agent_manifests/window_optimizer.json default_params.")


def validate_coordinator_staging_dir(
    path: str,
    high_water_bytes: int,
    *,
    require_disk_backed: bool = True,
) -> Dict[str, Any]:
    """[Part B §1.3] Validate the resolved coordinator staging location BEFORE
    any dispatch or reservation accounting. Returns a dict of measured evidence.

    Checks, in order — each raising StagingConfigurationError (non-retryable):
      - absolute
      - creatable and writable
      - supports temp-write and ATOMIC RENAME (PROVEN by writing and renaming,
        never inferred from the filesystem type)
      - disk-backed (refused on tmpfs/ramfs/devtmpfs)
      - does not advertise a high-water LARGER than usable capacity
      - has capacity for the configured high-water PLUS operational headroom

    Beta: "Admission control cannot be represented as an OOM safeguard when the
    configured mark exceeds the filesystem that must hold the staged data."

    ⚠ KNOWN LIMITATION — THIN PROVISIONING IS INVISIBLE FROM INSIDE THE GUEST.
    os.statvfs() reports the GUEST filesystem's view. On VM101 the backing store
    is a THIN-PROVISIONED Proxmox local-lvm pool that is OVERSUBSCRIBED
    (measured 2026-08-04: pool 816.21 GiB total, 67.80% used, ~263 GiB actually
    free; vm-101-disk-1 alone is 932 GiB provisioned at 52.20% consumed; total
    provisioned across VMs is 1,188 GiB against an 816 GiB pool). VM101's
    guest-visible ~427 GiB free therefore OVERSTATES the real backing by roughly
    164 GiB.

    This check cannot see that, and must not be read as proving the bytes are
    physically available. Host thin-pool exhaustion would present here as a WRITE
    FAILURE on a filesystem the guest believes has space — not as a capacity
    rejection at startup. The 16 GiB high-water is comfortable against the ~263
    GiB really free, which is why it stands; the limitation is recorded because
    the guarantee is narrower than the number suggests.
    """
    if not path or not os.path.isabs(path):
        raise StagingConfigurationError(
            f"[Part B §1.3] coordinator staging_dir must be ABSOLUTE, got {path!r}")

    try:
        os.makedirs(path, exist_ok=True)
    except OSError as e:
        raise StagingConfigurationError(
            f"[Part B §1.3] coordinator staging_dir {path!r} is not creatable: {e}") from e
    if not os.path.isdir(path):
        raise StagingConfigurationError(
            f"[Part B §1.3] coordinator staging_dir {path!r} is not a directory")
    if not os.access(path, os.W_OK | os.X_OK):
        raise StagingConfigurationError(
            f"[Part B §1.3] coordinator staging_dir {path!r} is not writable")

    # --- atomic-rename PROOF: write, fsync, rename, verify, unlink ----------
    probe_tmp = os.path.join(path, f".s172_staging_probe_{os.getpid()}_{uuid.uuid4().hex[:8]}.tmp")
    probe_dst = probe_tmp[:-4] + ".committed"
    payload = b"s172-staging-part-b-atomic-rename-probe"
    try:
        with open(probe_tmp, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.rename(probe_tmp, probe_dst)          # same-directory atomic rename
        with open(probe_dst, "rb") as fh:
            if fh.read() != payload:
                raise StagingConfigurationError(
                    f"[Part B §1.3] atomic-rename probe on {path!r} produced wrong bytes")
    except StagingConfigurationError:
        raise
    except OSError as e:
        raise StagingConfigurationError(
            f"[Part B §1.3] coordinator staging_dir {path!r} does not support "
            f"temp-write + atomic rename: {e}") from e
    finally:
        for p in (probe_tmp, probe_dst):
            try:
                os.unlink(p)
            except OSError:
                pass

    # --- disk-backed --------------------------------------------------------
    fstype = _filesystem_type_for(path)
    if require_disk_backed:
        if fstype is None:
            raise StagingConfigurationError(
                f"[Part B §1.3] cannot determine the filesystem backing {path!r}; "
                "an UNDETERMINED filesystem is not reported as disk-backed (VIR-5)")
        if fstype in _RAM_BACKED_FSTYPES:
            raise StagingConfigurationError(
                f"[Part B §1.3] coordinator staging_dir {path!r} is on {fstype!r}, "
                "which is RAM-backed. Coordinator staging must be DISK-BACKED for "
                "the approved Phase-7 configuration: it receives payloads pulled "
                "from every worker's spool, so RAM-backed staging converts a "
                "staging high-water into host memory pressure.")

    # --- capacity -----------------------------------------------------------
    st = os.statvfs(path)
    total_bytes = st.f_blocks * st.f_frsize
    avail_bytes = st.f_bavail * st.f_frsize
    high_water_bytes = int(high_water_bytes)
    headroom = _staging_headroom_bytes(high_water_bytes)

    if high_water_bytes > avail_bytes:
        raise StagingConfigurationError(
            f"[Part B §1.3] capacity-invalid configuration: "
            f"staging_high_water_bytes={high_water_bytes} "
            f"({high_water_bytes / 1024**3:.2f} GiB) EXCEEDS the usable capacity of "
            f"{path!r} ({avail_bytes} B = {avail_bytes / 1024**3:.2f} GiB available, "
            f"fstype={fstype}). Admission control cannot be represented as an OOM "
            f"safeguard when the configured mark exceeds the filesystem that must "
            f"hold the staged data. Lower staging_high_water_bytes or stage elsewhere.")

    if high_water_bytes + headroom > avail_bytes:
        raise StagingConfigurationError(
            f"[Part B §1.3] insufficient operational headroom on {path!r}: "
            f"high_water={high_water_bytes / 1024**3:.2f} GiB + "
            f"headroom={headroom / 1024**3:.2f} GiB exceeds "
            f"{avail_bytes / 1024**3:.2f} GiB available (fstype={fstype})")

    evidence = {
        "staging_dir": path,
        "fstype": fstype,
        "disk_backed": fstype not in _RAM_BACKED_FSTYPES if fstype else False,
        "total_bytes": total_bytes,
        "available_bytes": avail_bytes,
        "high_water_bytes": high_water_bytes,
        "headroom_bytes": headroom,
        "atomic_rename_proven": True,
    }
    logger.info(
        "[S172 Part B] coordinator staging VALIDATED: %s (fstype=%s, disk-backed, "
        "avail=%.2f GiB, high_water=%.2f GiB, headroom=%.2f GiB, atomic-rename proven)",
        path, fstype, avail_bytes / 1024**3, high_water_bytes / 1024**3,
        headroom / 1024**3)
    return evidence


def build_coordinator(
    *,
    staging_dir: Optional[str] = None,
    seed_cap_nvidia: int = 5_000_000,
    seed_cap_amd: int = 2_000_000,
    seed_cap_nvidia_hybrid: int = 2_500_000,
    seed_cap_amd_hybrid: int = 1_000_000,
    miner_stripe_size: int = 67_108_864,
    staging_high_water_bytes: int = 16 * 1024 ** 3,
    # [§1.2] None => derive the whole-trial requirement; see CoordinatorConfig.
    staging_high_water_files: Optional[int] = None,
    compute_lease_timeout: float = 300.0,
    staging_timeout: float = 600.0,
    # [S172-BP §3, Beta C] The four staging-capacity controls, wired end to end.
    # Before this work they existed ONLY in the dataclass — the identical shape to
    # the `staging_dir` dead read Part B closed, and the reason a badly-sized
    # deferred queue could be changed only by an in-source edit. Values stay at
    # today's defaults: Beta did NOT rule a new number ("tune after measurement").
    staging_workers: int = 4,
    staging_queue_depth: int = 2,
    staging_deferred_max: Optional[int] = None,
    staging_capacity_timeout: float = 600.0,
    miner_host: str = "127.0.0.1",
    miner_port: int = DEFAULT_MINER_PORT,
    db_path: Optional[str] = None,
    transfer: Optional[TransferAdapter] = None,
    phase5_sink: Optional[Phase5Sink] = None,
) -> "RangeMinerCoordinator":
    """Construct a coordinator + its durable ledger from resolved config. Factory
    shared by run_trial_miner() (production) and the harness (plumbing tests)."""
    config = CoordinatorConfig(
        seed_cap_nvidia=seed_cap_nvidia,
        seed_cap_amd=seed_cap_amd,
        seed_cap_nvidia_hybrid=seed_cap_nvidia_hybrid,
        seed_cap_amd_hybrid=seed_cap_amd_hybrid,
        miner_stripe_size=miner_stripe_size,
        staging_high_water_bytes=staging_high_water_bytes,
        staging_high_water_files=staging_high_water_files,
        staging_dir=staging_dir,
        compute_lease_timeout=compute_lease_timeout,
        staging_timeout=staging_timeout,
        staging_workers=staging_workers,
        staging_queue_depth=staging_queue_depth,
        staging_deferred_max=staging_deferred_max,
        staging_capacity_timeout=staging_capacity_timeout,
        miner_host=miner_host,
        miner_port=miner_port,
    )
    if db_path is None:
        base = staging_dir or "."
        db_path = os.path.join(base, "miner_ledger.db")
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    ledger = MinerLedger(db_path)
    return RangeMinerCoordinator(config, ledger, transfer=transfer,
                                 phase5_sink=phase5_sink)


def run_trial_miner(
    coordinator_cfg: str,
    config,
    trial_number: int,
    prng_base: str,
    residues,
    total_seeds: int,
    forward_threshold: float,
    reverse_threshold: float,
    test_both_modes: bool,
    dataset_path: str,
    # D0 (Blocker 2, REV3): skip bounds flow from the resolved WindowConfig at the
    # _use_miner call site (they were dropped before) so every published manifest
    # carries the real skip_min/skip_max. FAIL-CLOSED default: None (not 0). An
    # OMITTED skip is no longer fabricated into a valid-looking 0 at the entry point
    # BEFORE build_trial_context_from_serve's missing-field guard sees it — the None
    # flows through the serve `context` unchanged and the guard raises
    # MinerMetadataError. A caller that legitimately needs zero must pass
    # skip_min=0, skip_max=0 EXPLICITLY (the real _use_miner call site already threads
    # config.skip_min/config.skip_max, so production is unaffected).
    skip_min: Optional[int] = None,
    skip_max: Optional[int] = None,
    # D0 (Blocker, REV4): window_size/window_anchor are ALSO mandatory
    # _SERVE_CONTEXT_REQUIRED metadata (REV3 fixed skip_min/skip_max; these two
    # still fabricated 1/0 from kwargs.get). Same fail-closed shape as skip: an
    # Optional=None passthrough so an OMITTED value reaches
    # build_trial_context_from_serve's missing-field guard as None (rejected)
    # instead of a fabricated 1/0. The real _use_miner call site passes
    # config.window_size/config.offset (the latter now passed as window_anchor;
    # WindowConfig's own field is renamed in Brief II), so production is
    # unchanged. (sessions stays
    # kwargs-optional below: it is NOT in _SERVE_CONTEXT_REQUIRED and normalizes
    # None -> [].)
    window_size: Optional[int] = None,
    window_anchor: Optional[int] = None,
    # [WINDOW-ANCHOR BRIEF I] Same REV4 fail-closed shape, same reason:
    # Optional=None so an OMITTED value reaches
    # build_trial_context_from_serve's missing-field guard as None and is
    # REJECTED, instead of being fabricated as a plausible 0. v1 pins the
    # value to 0, but the caller must SAY 0 — a pinned field that DEFAULTS
    # silently records a phase nobody chose.
    generator_phase: Optional[int] = None,
    # [MINER SEED-START, brief 2026-11-14 R1] Step 1's seed_start: the first seed of
    # the interval this trial sweeps, [seed_start, seed_start + total_seeds). Before
    # this parameter existed the start was never handed to the miner at all — an
    # offered `seed_start=` fell into the `**kwargs` tail below (the §2.7 instance-7
    # shape) and the stripes covered [0, total_seeds) whatever Step 1 asked for
    # (docs/CLAUDE_CODE_REPORT_STEP1_SEARCH_RECORD_STAGE1.md §6). Same REV4
    # fail-closed shape as the window fields above: Optional=None so an OMITTED start
    # is REFUSED below, never fabricated as 0. A caller sweeping from 0 says 0.
    seed_start: Optional[int] = None,
    worker_pool_size: int = 8,
    seed_cap_nvidia: int = 5_000_000,
    seed_cap_amd: int = 2_000_000,
    seed_cap_nvidia_hybrid: int = 2_500_000,
    seed_cap_amd_hybrid: int = 1_000_000,
    miner_stripe_size: int = 67_108_864,
    miner_substripes: int = 8,
    miner_output_dir: str = None,
    staging_high_water_bytes: int = 16 * 1024 ** 3,
    # [§1.2] None => derive the whole-trial requirement; see CoordinatorConfig.
    staging_high_water_files: Optional[int] = None,
    staging_dir: str = None,
    compute_lease_timeout: float = 300.0,
    staging_timeout: float = 600.0,
    # [S172-BP §3, Beta C] hop 3 of the configuration route for the four staging
    # capacity controls. `staging_deferred_max=None` means USE THE DERIVED BOUND
    # (§2) — it is an operator OVERRIDE, not a value production is expected to set.
    staging_workers: int = 4,
    staging_queue_depth: int = 2,
    staging_deferred_max: Optional[int] = None,
    staging_capacity_timeout: float = 600.0,
    miner_host: str = "127.0.0.1",
    miner_port: int = DEFAULT_MINER_PORT,
    node_allowlist=None,
    transfer: Optional[TransferAdapter] = None,
    phase5_sink: Optional[Phase5Sink] = None,
    listen_sock=None,
    _serve=None,
    # [SKIP-DELIVERY SWITCH] Off by default: phases 1-2 keep the worker's [0, 16]
    # exactly as before. On: they sieve the trial's own [skip_min, skip_max]
    # (docs/drafts/miner_skip_switch_v1/PLAN.md). KEYWORD-ONLY, so no existing
    # positional slot moves (Beta X-MINER-SKIP-SWITCH R1 finding 4).
    *,
    deliver_skip_range: bool = False,
    # [U-34 (b), design v6 2.1] The allocation Step 1 opened for the study. OFF BY
    # DEFAULT: None puts nothing on the context, so every route is today's.
    # Keyword-only and explicit because of the **kwargs tail.
    allocation=None,
    **kwargs,
) -> Dict[str, Any]:
    """
    Stripe-based Step 1 backend (S172 RANGE-MINER).

    Signature mirrors run_trial_persistent (persistent_worker_coordinator.py:
    run_trial_persistent) for drop-in integration at
    window_optimizer_integration_final.py:_use_miner gate.

    L4 config wiring: the two hybrid caps and the five staging-resource knobs are
    explicit parameters (NOT buried module constants) and fold into a
    CoordinatorConfig under the 6-level precedence (§12.4/§7:
    CLI > JSON config > WATCHER default_params > WATCHER parameter_bounds.default
    > coordinator constructor defaults > argparse defaults). The values arriving
    here are the RESOLVED result of that precedence; explicit args win.

    This builds the CoordinatorConfig + durable ledger + coordinator, creates the
    trial, and drives it to a terminal state via the REAL default serve path
    (`RangeMinerCoordinator.serve_trial`, a framed-TCP server over the Phase-2
    protocol — Team Beta's binding requirement). `_serve` stays an injectable seam
    for tests. Only the real worker FLEET / CT100 keys remain Phase-6/7; a
    coordinator server binding to loopback workers is in scope and default.
    """
    # [MINER SEED-START R1/R2] FIRST, before the staging directory, the ledger, the
    # trial row or any socket: the start must be an explicit non-negative int. None
    # (omitted), a bool (`True` is an int in Python) and a float are refused, never
    # coerced — `int(1.9)` would silently move the sweep. The upper bound
    # (seed_start + total_seeds <= 2^32) is the S145 domain law; it is applied by the
    # Step-1 caller with the finalizer's own constant
    # (window_optimizer_integration_final.run_bidirectional_test), because importing
    # that constant here would widen this module's import closure, which the rig
    # parity gate governs (scripts/gate12_parity_gate.py GOVERNED_FILES).
    if (isinstance(seed_start, bool) or not isinstance(seed_start, int)
            or seed_start < 0):
        raise ValueError(
            f"run_trial_miner: seed_start must be an explicit non-negative int (got "
            f"{seed_start!r}). The miner sweeps [seed_start, seed_start + total_seeds); "
            f"an omitted start is refused rather than read as 0, because reading it as "
            f"0 is how a non-zero Step 1 request was swept from 0. Nothing was created "
            f"or dispatched.")
    # [SKIP-DELIVERY SWITCH] Validated as early as the seed start, before anything
    # exists. Off: nothing new is checked, so the baseline is unchanged.
    _skip_delivery = None
    if validate_skip_delivery(deliver_skip_range, skip_min, skip_max,
                              where="run_trial_miner"):
        _skip_delivery = (int(skip_min), int(skip_max))
        _hyp = _skip_delivery[1] - _skip_delivery[0] + 1
        logger.info("[SKIP-DELIVERY] ON: phases 1-2 sieve skip %s (baseline [0, 16])",
                    list(_skip_delivery))
        if _hyp > 17:
            logger.warning(
                "[SKIP-DELIVERY] %d skip hypotheses per seed against the baseline's 17 "
                "(%.2fx); phase 1-2 time, lease renewal gaps and survivor volume were "
                "measured only at [0, 16] — measure them for this geometry",
                _hyp, _hyp / 17.0)
    # [S172 Staging Part B §1.1/§1.3, Beta binding ruling] Resolve the canonical
    # coordinator staging directory and VALIDATE it HERE — before build_coordinator,
    # before the ledger exists, before the trial is created, and therefore before
    # any worker dispatch or reservation accounting.
    #
    # This replaces `staging_dir or miner_output_dir` (Defect 6's half-fix, which
    # was written for the case where miner_output_dir is SET; production supplies
    # null, so it resolved to None and every miner-backed run died at the first
    # sub-stripe with `config.staging_dir is not set`).
    #
    # P0.5's dataset authority is the precedent: FAIL BEFORE FIRST WORKER DISPATCH,
    # naming the resolved path and the reason. A misconfiguration that only surfaces
    # after 25 workers registered and 16 stripes computed is the defect twice over.
    staging_dir_resolved = resolve_coordinator_staging_dir(staging_dir, miner_output_dir)
    staging_evidence = validate_coordinator_staging_dir(
        staging_dir_resolved, staging_high_water_bytes)
    base_dir = staging_dir_resolved
    coordinator = build_coordinator(
        staging_dir=staging_dir_resolved,
        seed_cap_nvidia=seed_cap_nvidia,
        seed_cap_amd=seed_cap_amd,
        seed_cap_nvidia_hybrid=seed_cap_nvidia_hybrid,
        seed_cap_amd_hybrid=seed_cap_amd_hybrid,
        miner_stripe_size=miner_stripe_size,
        staging_high_water_bytes=staging_high_water_bytes,
        staging_high_water_files=staging_high_water_files,
        compute_lease_timeout=compute_lease_timeout,
        staging_timeout=staging_timeout,
        # [S172-BP §3] the four capacity controls reach CoordinatorConfig here.
        staging_workers=staging_workers,
        staging_queue_depth=staging_queue_depth,
        staging_deferred_max=staging_deferred_max,
        staging_capacity_timeout=staging_capacity_timeout,
        miner_host=miner_host,
        miner_port=miner_port,
        transfer=transfer,
        phase5_sink=phase5_sink,
        # base_dir is now the VALIDATED absolute staging path (never "."), so the
        # ledger can no longer land in an arbitrary CWD.
        db_path=os.path.join(base_dir, "miner_ledger.db"),
    )
    # Defect 6: a UNIQUE run_id per trial — NEVER the raw config filename (which
    # would repeat stripe IDs across trials and collide on the PK at trial 2).
    stem = os.path.splitext(os.path.basename(str(coordinator_cfg)))[0] or "trial"
    run_id = f"{stem}_t{trial_number}_{uuid.uuid4().hex[:8]}"
    coordinator.ledger.create_trial(run_id, trial_number)
    if _skip_delivery is not None:
        # read by _dispatch_pending for this run only
        coordinator._constant_skip_delivery = {run_id: _skip_delivery}

    # Defect 6: resolve the workflow's family/phase STAGES. An explicit
    # family_name/workflow_phase override (used by the serve-path gate) collapses
    # to a single stage; otherwise test_both_modes drives all four §6.8 families.
    if "family_name" in kwargs or "workflow_phase" in kwargs or "phase" in kwargs:
        fam = kwargs.get("family_name", prng_base)
        ph = int(kwargs.get("phase", kwargs.get("workflow_phase", 1)))
        workflow_stages = [(fam, ph)]
    else:
        workflow_stages = workflow_stages_for(prng_base, test_both_modes)

    context = {
        "run_id": run_id,
        "trial_number": trial_number,
        "prng_base": prng_base,
        "family_name": workflow_stages[0][0],
        "phase": workflow_stages[0][1],
        "workflow_stages": workflow_stages,
        "residues": residues,
        "total_seeds": total_seeds,
        "seed_start": seed_start,            # [MINER SEED-START] the sweep's origin
        "dataset_path": dataset_path,
        "forward_threshold": forward_threshold,
        "reverse_threshold": reverse_threshold,
        "skip_min": skip_min,
        "skip_max": skip_max,
        "test_both_modes": test_both_modes,
        "worker_pool_size": worker_pool_size,
        "miner_substripes": miner_substripes,
        "node_allowlist": node_allowlist,
        "window_size": window_size,          # REV4: fail-closed passthrough (no `or 1`)
        "sessions": kwargs.get("sessions"),  # intentionally optional (None -> [])
        "window_anchor": window_anchor,      # REV4 shape: fail-closed (no `or 0`)
        "generator_phase": generator_phase,  # pinned 0, but never DEFAULTED to 0
        "staging_dir": staging_dir_resolved,
        # [Part B §1.3] Measured startup-validation evidence, carried on the
        # context so the resolved path, filesystem type, capacity and the
        # atomic-rename proof are OBSERVABLE on the run rather than only logged.
        "staging_validation": staging_evidence,
        "miner_host": miner_host,
        "miner_port": miner_port,
        "listen_sock": listen_sock,
        "serve_poll": kwargs.get("serve_poll", 0.1),
        # Production-timeout correction (Beta): default UNBOUNDED — a real scan far
        # exceeds any fixed 30s. The serve loop enforces a timeout only when one is
        # explicitly configured (the gates inject their own short value).
        "serve_timeout": kwargs.get("serve_timeout", None),
        "serve_read_deadline": kwargs.get("serve_read_deadline", 15.0),
        # [§4.3 admission liveness] BOUNDED admission, UNBOUNDED execution. This is
        # deliberately a separate knob from serve_timeout above and does not weaken
        # it: it bounds only the pre-assignment wait for expected_workers. Beta
        # Ruling 1; default DEFAULT_WORKER_ADMISSION_TIMEOUT (180s, the PWC
        # readiness window).
        "worker_admission_timeout": kwargs.get(
            "worker_admission_timeout", DEFAULT_WORKER_ADMISSION_TIMEOUT),
        # [ATTEMPT-6 PART B] The four bounded-service terms, threaded on the SAME
        # `kwargs.get(..., DEFAULT_*)` route `worker_admission_timeout` uses and
        # validated FAIL-CLOSED at entry to `serve_trial`. They are deliberately
        # NOT added to the WATCHER manifest: the declared defaults govern
        # production, and a manifest key added without hops 1-2 of the three-hop
        # route would be a parameter that exists, accepts a value and never
        # receives one — the dead-chain shape this project already has four
        # instances of.
        "drain_budget_seconds": kwargs.get(
            "drain_budget_seconds", DEFAULT_DRAIN_BUDGET_SECONDS),
        "admission_drain_budget_seconds": kwargs.get(
            "admission_drain_budget_seconds",
            DEFAULT_ADMISSION_DRAIN_BUDGET_SECONDS),
        "admission_max_dispositions": kwargs.get(
            "admission_max_dispositions", DEFAULT_ADMISSION_MAX_DISPOSITIONS),
        "inbound_saturation_budget_seconds": kwargs.get(
            "inbound_saturation_budget_seconds",
            DEFAULT_INBOUND_SATURATION_BUDGET_SECONDS),
    }
    for _attr_key in ("msg_slow_threshold", "k_slow_threshold"):
        if _attr_key in kwargs:
            context[_attr_key] = kwargs[_attr_key]
    if allocation is not None:
        context["allocation"] = allocation
    # Default: the REAL serve loop (bound method, takes context). Injected test
    # serve keeps the (coordinator, context) shape.
    if _serve is None:
        result = coordinator.serve_trial(context)
    else:
        result = _serve(coordinator, context)
    if _skip_delivery is not None and isinstance(result, dict):
        # visible on the run record only when on; off leaves the result untouched
        result["constant_skip_delivery"] = {
            "requested": [skip_min, skip_max], "effective": list(_skip_delivery),
            "phases": [1, 2]}
    return result
