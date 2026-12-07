"""TEST DOUBLE of agents/walk_forward_gate_apply.py (U3, brief §2.4), for U2's tests only.
Records calls; writes ENTITLEMENT through the journal as the contract says. Never imported by
production code."""
import json
from pathlib import Path

DOUBLE = True
CALLS = []


def _io():
    from agents import walk_forward_gate_io as io
    return io


def reconcile(paths, cfg):
    CALLS.append(("reconcile",))
    return {"double": True, "open_decisions": 0}


def apply_pass(paths, cfg, try_ended):
    CALLS.append(("apply_pass", try_ended.get("try_index")))
    io = _io()
    if cfg["apply"] != "on":
        raise io.GateError("APPLY_OFF", "apply is off (double)")
    return {"double": True, "intent_for": try_ended.get("try_index")}


def rollback(paths, cfg, *, reason):
    CALLS.append(("rollback", reason))
    return {"double": True, "rolled_back": None, "reason": reason}


def record_entitlement(paths, cfg, **fields):
    CALLS.append(("record_entitlement", fields.get("state")))
    io = _io()
    with io.journal_lock(paths, timeout_s=cfg["lock_timeout_s"]):
        return io.journal_append(paths, dict({"type": "ENTITLEMENT"}, **fields))
