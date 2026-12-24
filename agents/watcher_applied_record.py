"""N1: durable, append-only record of the parameter values WATCHER applies (item 6, lane N).

Owner ruling logs/e2e_session/OWNER_RULING_watcher_applied_record_20261130.txt:1-3.
Plan docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md section 3.10; gates section 6.2 (N01-N13);
Beta X-ITEM6-PLAN R1 Q7/Q8, R2 Q5, R3 Q5; X-OUTCOME-K125 R1 Finding 2 (sync on a deduplicated retry).

Switch: watcher_agent.py --applied-record off|on (default off). Off: watcher_agent never imports this
module, never opens a file, never writes a line. Nothing in TFM reads this record to decide.

One row per offer and per non-default (or changed) setting of a dispatched step:
  * Point R (_build_retry_params) records each retry offer IN MEMORY (health rule, LLM proposal) with its
    policy disposition. It writes nothing.
  * Point A (run_step, after the argv is built) resolves every offer and every non-default key against
    the built argv and holds the rows.
  * The rows are written right after Popen returns (applied: true only where the value is effective in
    argv), or with disposition launch_failed when Popen raises (arm_launch was called, launched was not),
    or blocked:<reason> when the step stops before launch (no argv_sha256).
  * launch_id is made once per run_step dispatch (= one child launch attempt; run_step launches at most
    one child). A blocked attempt keeps its id; child_pid and applied say whether a child started.

[ITEM7 U3] Gate-applied launches (agents/walk_forward_gate_apply, brief 3.3; plan v3 B.10):
  * source "gate" is a setting source; a row of a gate-applied key carries source_ref "gate:<decision_id>"
    (set_param_sources({key: "gate:<id>"})). Rows without source_ref (every row before this change) read
    as before; readers that do not know the field ignore it.
  * set_gate_launch(<decision_id>) puts the recorder in gate launch mode: arm_launch (just before Popen)
    writes the step's rows with disposition launch_intent, plus one marker row, durably, BEFORE the child
    starts. If that write fails (lock_timeout included) arm_launch raises N1GateLaunchRefused and WATCHER
    starts no child (fail closed). Non-gate launches are unchanged: rows after Popen, a timeout is logged.

Never a draw value. Provenance first, then type:
  * value          : written only if the row's source is a setting source (operator, loop_context,
                     step1_pin, watcher_internal, health_retry_rule, manifest_default), or the source is
                     llm_proposal AND the row is applied. Source unknown, or an LLM value that did not reach
                     argv (outcome-derived), is written null with value_redacted true, whatever its type.
  * old_value      : the previous EFFECTIVE value. Written only if the source of that previous value was a
                     setting source or an applied LLM value; at attempt 0 it is the manifest default.
                     A previous value of unknown origin is written null.
  * manifest_default: provenance is the manifest WATCHER loaded (a committed setting). Written only if it
                     passes the type and bounds of watcher_applied_types; otherwise null.
  Then every written value must pass its declared type and bounds; paths are written only as
  {"path_sha256", "file_sha256"}; unlisted keys as "<unlisted>" + key_sha256; reasons are a fixed enum.

Crash safety: record_id and batch_id are fixed when the batch is built; a write retry of the same batch
reuses them. Under an flock bounded by a timeout, the writer closes an open tail, reads the ids already in
the file, writes only the missing rows in one write, then ALWAYS fsyncs the file and its directory (also
when nothing was missing) and only then returns a (record_id, byte offset) for every row. Sync errors
propagate. Readers skip an open tail and closed torn rows, and count both.
"""

import datetime as _dt
import errno as _errno
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import time
import uuid
from pathlib import Path

try:
    from agents import watcher_applied_types as _types
except ImportError:  # loaded by path in a harness
    import watcher_applied_types as _types  # type: ignore

logger = logging.getLogger(__name__)

SCHEMA = "tfm.watcher.applied.v2"
FILE_NAME = "watcher_applied_params.jsonl"
TORN_CLOSER = b"#N1-TORN\n"
DEFAULT_LOCK_TIMEOUT_S = 5.0
FILE_SHA256_CAP_BYTES = 64 * 1024 * 1024
LOCK_POLL_S = 0.02

SETTING_SOURCES = frozenset({"operator", "loop_context", "step1_pin", "watcher_internal",
                             "health_retry_rule", "manifest_default", "gate"})
GATE_REF_RE = re.compile(r"gate:[A-Za-z0-9_.-]{1,96}")
SOURCES = SETTING_SOURCES | {"llm_proposal", "unknown"}

DISPOSITIONS = frozenset({
    "in_argv", "suppressed_flag", "filtered:not_declared", "filtered:empty", "filtered:internal_only",
    "filtered:not_routed", "validated_not_applied", "bounds", "superseded", "unresolved", "launch_failed",
    "launch_intent",
})
EFFECTIVE = frozenset({"in_argv", "suppressed_flag"})
BLOCK_REASONS = frozenset({
    "execution_set", "preflight_hard_failure", "dataset_authority_p0_5", "freshness_hard_failure",
    "freshness_skip", "step1_search_lookup_failed", "step1_no_open_search", "step1_search_complete",
    "step1_search_mismatch", "seed_domain_preflight", "step1_search_id_not_routed",
    "step2_pin_not_routed",
    "step1_unauthorized_warm_start_pin", "step1_partial_warm_start_pin", "exception", "other",
})
REASONS = frozenset({"not_allowlisted", "type_mismatch", "out_of_bounds", "unapplied_llm_value",
                     "unknown_provenance", "opaque", "not_resolved"})
ERROR_CODES = frozenset({"lock_timeout", "dir_create_failed", "open_failed", "write_failed",
                         "fsync_failed", "dir_fsync_failed", "read_failed", "internal_error"})


class N1GateLaunchRefused(RuntimeError):
    """[ITEM7 U3] The intent rows of a gate-applied launch were not made durable before Popen."""

    def __init__(self, code, step=None):
        super().__init__(f"N1_LOCK_TIMEOUT: {code}" if code == "lock_timeout" else f"N1_GATE_INTENT_FAILED: {code}")
        self.code = "N1_LOCK_TIMEOUT" if code == "lock_timeout" else "N1_GATE_INTENT_FAILED"
        self.n1_code = code
        self.step = step


class AppliedRecordError(Exception):
    """A write of the record failed. `code` is from ERROR_CODES; no path or exception text is kept."""

    def __init__(self, code, err=None):
        super().__init__(code)
        self.code = code
        self.errno_name = _errno.errorcode.get(getattr(err, "errno", None) or -1) if err is not None else None


# ── small helpers ────────────────────────────────────────────────────────────

def _sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _utc_now():
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _same(a, b):
    """Equality that keeps bool apart from int (True != 1)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    try:
        return type(a) is type(b) and a == b or (
            isinstance(a, (int, float)) and isinstance(b, (int, float)) and a == b)
    except Exception:
        return False


def _file_sha256(path_text):
    try:
        p = Path(path_text)
        if not p.is_file() or p.stat().st_size > FILE_SHA256_CAP_BYTES:
            return None
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def typed_value(spec, value):
    """(ok, representation, reason). ok False -> the field is written null, reason from REASONS."""
    if value is None:
        return True, None, None
    t = spec["t"]
    if t == "opaque":
        return False, None, "opaque"
    if t == "bool":
        return (True, value, None) if isinstance(value, bool) else (False, None, "type_mismatch")
    if t == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return False, None, "type_mismatch"
        return (True, value, None) if spec["min"] <= value <= spec["max"] else (False, None, "out_of_bounds")
    if t == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, None, "type_mismatch"
        if not math.isfinite(float(value)):
            return False, None, "out_of_bounds"
        return (True, value, None) if spec["min"] <= value <= spec["max"] else (False, None, "out_of_bounds")
    if t == "enum":
        for v in spec["values"]:
            if _same(v, value):
                return True, value, None
        return False, None, "type_mismatch"
    if t in ("pattern", "sha256_id", "draw_date", "draw_session", "path"):
        if not isinstance(value, str):
            return False, None, "type_mismatch"
    if t == "pattern":
        return (True, value, None) if re.fullmatch(spec["re"], value) else (False, None, "type_mismatch")
    if t == "sha256_id":
        if value == "":
            return True, "", None
        ok = re.fullmatch(re.escape(spec["prefix"]) + r"[0-9a-f]{64}", value)
        return (True, value, None) if ok else (False, None, "type_mismatch")
    if t == "draw_date":
        try:
            if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
                _dt.date.fromisoformat(value)
                return True, value, None
        except ValueError:
            pass
        return False, None, "type_mismatch"
    if t == "draw_session":
        return (True, value, None) if value in ("midday", "evening") else (False, None, "type_mismatch")
    if t == "path":
        if value == "":
            return True, None, None
        return True, {"path_sha256": _sha256_text(value), "file_sha256": _file_sha256(value)}, None
    return False, None, "type_mismatch"


def value_permitted(source, applied):
    """The provenance rule (R3 Q5). True if a value of this origin may be written at all."""
    if source in SETTING_SOURCES:
        return True
    if source == "llm_proposal":
        return applied is True
    return False


# ── the durable writer ───────────────────────────────────────────────────────

def _fsync_file(fd):
    os.fsync(fd)


def _fsync_dir(dir_path):
    """Directory fsync that REPORTS failure (unlike pool_contract._fsync_dir, F36)."""
    fd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def lock_path(path):
    return Path(str(path) + ".lock")


def _acquire(lock_file, timeout_s):
    try:
        fd = os.open(str(lock_file), os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as e:
        raise AppliedRecordError("open_failed", e)
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() >= deadline:
                os.close(fd)
                raise AppliedRecordError("lock_timeout")
            time.sleep(LOCK_POLL_S)
        except OSError as e:
            os.close(fd)
            raise AppliedRecordError("open_failed", e)


def _scan(data):
    """{record_id: offset} of complete valid rows (first wins), count of closed torn rows, open-tail bytes."""
    ids, torn, pos = {}, 0, 0
    n = len(data)
    while pos < n:
        nl = data.find(b"\n", pos)
        if nl < 0:
            return ids, torn, n - pos
        line = data[pos:nl]
        row = None
        try:
            row = json.loads(line.decode("utf-8"))
        except Exception:
            row = None
        if isinstance(row, dict) and row.get("schema") == SCHEMA and isinstance(row.get("record_id"), str):
            ids.setdefault(row["record_id"], pos)
        else:
            torn += 1
        pos = nl + 1
    return ids, torn, 0


def append_batch(path, rows, lock_timeout_s=DEFAULT_LOCK_TIMEOUT_S):
    """Append the rows not already in the file. Returns a dict:
       refs        : [(record_id, offset)] for EVERY row of `rows`, in order (identical for rows already there)
       written     : rows written by this call
       tails_closed: open tails closed by this call
       torn_seen   : closed torn rows met in the file
    Raises AppliedRecordError on any failure; nothing is swallowed. Each row must carry its record_id."""
    path = Path(path)
    d = path.parent
    created = []
    try:
        probe = d
        while not probe.exists():
            created.append(probe)
            probe = probe.parent
        d.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise AppliedRecordError("dir_create_failed", e)
    lfd = _acquire(lock_path(path), lock_timeout_s)
    try:
        existed = path.exists()
        try:
            fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
        except OSError as e:
            raise AppliedRecordError("open_failed", e)
        try:
            try:
                size = os.fstat(fd).st_size
                tails = 0
                if size:
                    last = os.pread(fd, 1, size - 1)
                    if last != b"\n":
                        _write_all(fd, TORN_CLOSER)
                        tails = 1
                data = _read_all(fd)
            except AppliedRecordError:
                raise
            except OSError as e:
                raise AppliedRecordError("read_failed", e)
            have, torn, open_tail = _scan(data)
            end = len(data)
            blob, new_refs, written = bytearray(), {}, 0
            seen_now = set()
            for r in rows:
                rid = r["record_id"]
                if rid in have or rid in seen_now:
                    continue
                line = (_canon(r) + "\n").encode("ascii")
                new_refs[rid] = end + len(blob)
                blob += line
                seen_now.add(rid)
                written += 1
            if blob:
                try:
                    _write_all(fd, bytes(blob))
                except OSError as e:
                    raise AppliedRecordError("write_failed", e)
            try:
                _fsync_file(fd)
            except OSError as e:
                raise AppliedRecordError("fsync_failed", e)
        finally:
            os.close(fd)
        try:
            _fsync_dir(d)
            for c in created:
                _fsync_dir(c.parent)
        except OSError as e:
            raise AppliedRecordError("dir_fsync_failed", e)
        refs = [(r["record_id"], have.get(r["record_id"], new_refs.get(r["record_id"]))) for r in rows]
        return {"refs": refs, "written": written, "tails_closed": tails, "torn_seen": torn,
                "existed": existed}
    finally:
        try:
            fcntl.flock(lfd, fcntl.LOCK_UN)
        finally:
            os.close(lfd)


def _write_all(fd, b):
    view = memoryview(b)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def _read_all(fd):
    out, off = bytearray(), 0
    while True:
        chunk = os.pread(fd, 1 << 20, off)
        if not chunk:
            return bytes(out)
        out += chunk
        off += len(chunk)


def read_records(path):
    """(rows, stats). Skips an open tail and closed torn rows; counts both. No lock (append-only)."""
    p = Path(path)
    if not p.is_file():
        return [], {"open_tail": 0, "closed_torn": 0}
    data = p.read_bytes()
    rows, torn, pos = [], 0, 0
    while pos < len(data):
        nl = data.find(b"\n", pos)
        if nl < 0:
            return rows, {"open_tail": 1, "closed_torn": torn}
        try:
            row = json.loads(data[pos:nl].decode("utf-8"))
        except Exception:
            row = None
        if isinstance(row, dict) and row.get("schema") == SCHEMA and isinstance(row.get("record_id"), str):
            row["_offset"] = pos
            rows.append(row)
        else:
            torn += 1
        pos = nl + 1
    return rows, {"open_tail": 0, "closed_torn": torn}


# ── ids and rows ─────────────────────────────────────────────────────────────

def record_id_for(run_id, cycle_id, step, attempt, launch_id, ident, disposition):
    return _sha256_text(_canon([run_id, cycle_id, step, attempt, launch_id, ident, disposition]))


def batch_id_for(record_ids):
    return _sha256_text(_canon(sorted(record_ids)))


class _Offer:
    __slots__ = ("offer_id", "source", "key", "value", "pre")

    def __init__(self, offer_id, source, key, value, pre):
        self.offer_id, self.source, self.key, self.value, self.pre = offer_id, source, key, value, pre


class _Dispatch:
    def __init__(self, step, attempt, launch_id, offers, cycle_id):
        self.step, self.attempt, self.launch_id, self.cycle_id = step, attempt, launch_id, cycle_id
        self.offers = offers
        self.items = None          # resolved rows (pre-serialisation) once point A ran
        self.argv_sha256 = None
        self.effective = None      # {key: (value, source)} if launched
        self.done = False
        self.armed = False         # _run_step_streaming reached Popen
        self.llm_incomplete = False
        self.final, self.defaults = {}, {}
        self.error = None
        self.refs = None


class AppliedRecorder:
    """Per-WATCHER-process N1 state. Every public hook catches its own errors: an N1 failure never
    changes argv, the step or its result (it only sets applied_record_error)."""

    def __init__(self, record_dir, lock_timeout_s=DEFAULT_LOCK_TIMEOUT_S, run_id=None):
        self.path = Path(record_dir) / FILE_NAME
        self.lock_timeout_s = float(lock_timeout_s)
        self.run_id = run_id or "wr-%s-%s" % (_dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                                             uuid.uuid4().hex[:8])
        self.cycle_id = None
        self.param_sources = {}
        self.param_source_refs = {}  # [ITEM7 U3] key -> "gate:<decision_id>"
        self.gate_decision = None    # [ITEM7 U3] set_gate_launch
        self.in_dispatch = False
        self._ctx = None
        self._pending = {}         # step -> [_Offer] from point R, consumed by the next dispatch of step
        self._building = None      # [_Offer] while _build_retry_params runs
        self._llm_open = False     # an LLM proposal loop started and has not finished
        self._attempts = {}        # (cycle_id, step) -> next attempt
        self._prev = {}            # (cycle_id, step) -> {key: (value, source)} of the last launch
        self._unconfirmed = []     # [rows] whose write has not been confirmed; resubmitted first
        self.refs = []             # [(record_id, offset, cycle_id)] confirmed
        self.errors = []

    # loop hooks (lane A) -------------------------------------------------------------------------
    def set_cycle(self, cycle_id):
        self.cycle_id = cycle_id

    def set_param_sources(self, mapping):
        m = dict(mapping or {})
        # [ITEM7 U3] "gate:<decision_id>" is source gate with that source_ref (before: an unknown
        # value was dropped here and the key read as operator)
        self.param_source_refs = {k: v for k, v in m.items()
                                  if isinstance(v, str) and GATE_REF_RE.fullmatch(v)}
        self.param_sources = {k: ("gate" if k in self.param_source_refs else v) for k, v in m.items()
                              if v in SETTING_SOURCES or k in self.param_source_refs}

    def set_gate_launch(self, decision_id):
        """[ITEM7 U3] None = off. While set, every launch writes durable intent rows before Popen."""
        self.gate_decision = decision_id or None

    def refs_for_cycle(self, cycle_id):
        return [rid for rid, _off, cid in self.refs if cid == cycle_id]

    # point R ---------------------------------------------------------------------------------------
    def begin_retry(self, step=5):
        try:
            self._building = []
            self._pending[step] = self._building
            self._llm_open = False
        except Exception as e:  # pragma: no cover
            self._internal(e)

    def offer_health(self, suggestions, retry_params):
        try:
            if self._building is None:
                return
            s = suggestions or {}
            rp = retry_params or {}
            for flag, key in (("model_type", "model_type"), ("increase_regularization", "dropout"),
                              ("normalize_features", "normalize_features"),
                              ("use_leaky_relu", "use_leaky_relu")):
                if s.get(flag) and key in rp:
                    self._add("health_retry_rule", key, rp[key], "offered")
        except Exception as e:
            self._internal(e)

    def offer_llm(self, proposals, within_bounds, declared):
        try:
            if self._building is None:
                return
            for p in proposals or ():
                key, val = getattr(p, "parameter", None), getattr(p, "proposed_value", None)
                try:
                    ok = bool(within_bounds(key, val))
                except Exception:
                    ok = False
                if not ok:
                    pre = "bounds"
                elif declared is None:
                    pre = "unknown"
                elif key in declared:
                    pre = "offered"
                else:
                    pre = "validated_not_applied"
                self._add("llm_proposal", key, val, pre)
            self._llm_open = True
        except Exception as e:
            self._internal(e)

    def llm_done(self):
        """WATCHER's proposal loop finished. If it never does (a proposal raised in the bounds check and the
        refinement was abandoned), offers that did not reach argv resolve as `unresolved`, not `superseded`."""
        self._llm_open = False

    def _add(self, source, key, value, pre):
        n = len(self._building)
        self._building.append(_Offer("%s:%d" % (source, n), source, key, value, pre))

    # dispatch wrapper (run_step) -------------------------------------------------------------------
    def dispatch(self, fn, agent, step, params, **kw):
        ctx = None
        try:
            k = (self.cycle_id, step)
            attempt = self._attempts.get(k, 0)
            self._attempts[k] = attempt + 1
            self._building = None
            ctx = _Dispatch(step, attempt, "ln-" + uuid.uuid4().hex, self._pending.pop(step, []), self.cycle_id)
            ctx.llm_incomplete = bool(self._llm_open) and any(o.source == "llm_proposal" for o in ctx.offers)
            self._llm_open = False
        except Exception as e:
            self._internal(e)
        self._ctx = ctx
        self.in_dispatch = True
        res, raised = None, True
        try:
            res = fn(agent, step, params, **kw)
            raised = False
        finally:
            self.in_dispatch = False
            self._ctx = None
            if ctx is not None and not ctx.done:
                self._finish_unlaunched(ctx, None if raised else res, raised)
        if ctx is not None and ctx.error and isinstance(res, dict):
            res["applied_record_error"] = dict(ctx.error)
        return res

    # point A ---------------------------------------------------------------------------------------
    def build_rows(self, step, default_params, final_params, caller_params, cmd, manifest_data, pin):
        ctx = self._ctx
        if ctx is None or ctx.step != step:
            return
        try:
            ctx.items = self._resolve(ctx, default_params or {}, final_params or {}, caller_params or {},
                                      list(cmd or []), manifest_data or {}, pin or {})
            ctx.argv_sha256 = _sha256_text(_canon([str(t) for t in (cmd or [])]))
            ctx.final = dict(final_params or {})
            ctx.defaults = dict(default_params or {})
        except Exception as e:
            ctx.items = None
            self._internal(e, ctx)

    def _resolve(self, ctx, defaults, final, caller, cmd, manifest, pin):
        declared = set(defaults)
        positional = manifest.get("arg_style", "named") == "positional"
        p2c = {}
        for action in manifest.get("actions", []) or []:
            for cli, name in (action.get("args_map", {}) or {}).items():
                p2c[name] = cli
        for cli, name in (manifest.get("args_map", {}) or {}).items():
            p2c[name] = cli
        pos_args = list(manifest.get("positional_args", []) or [])
        flag_args = list(manifest.get("flag_args", []) or [])

        def where(key, value):
            if key not in declared:
                return "filtered:not_declared"
            if positional:
                if key in pos_args:
                    exp = [str(final[a]) for a in pos_args if a in final]
                    return "in_argv" if cmd[2:2 + len(exp)] == exp else "unresolved"
                if key in flag_args:
                    flag = "--" + key.replace("_", "-")
                    if value:
                        return "in_argv" if flag in cmd else "unresolved"
                    return "suppressed_flag" if flag not in cmd else "unresolved"
                bfa = manifest.get("bool_flag_args") or {}   # [B35 B8/P1] exactly True -> its tokens
                if key in bfa:
                    toks = [str(t) for t in bfa[key]]
                    hit = any(cmd[i:i + len(toks)] == toks for i in range(len(cmd)))
                    if value is True:
                        return "in_argv" if hit else "unresolved"
                    return "suppressed_flag" if not hit else "unresolved"
                return "filtered:not_routed"
            flag = "--" + p2c.get(key, key.replace("_", "-"))
            if isinstance(value, bool):
                if value:
                    return "in_argv" if flag in cmd else "filtered:internal_only"
                return "suppressed_flag" if flag not in cmd else "unresolved"
            if value is None or value == "":
                return "filtered:empty"
            idx = [i for i, t in enumerate(cmd) if t == flag]
            if any(i + 1 < len(cmd) and cmd[i + 1] == str(value) for i in idx):
                return "in_argv"
            return "filtered:internal_only" if not idx else "unresolved"

        prev = self._prev.get((ctx.cycle_id, ctx.step))
        items, covered = [], set()
        last_live = {}
        for o in ctx.offers:
            if o.pre in ("offered", "unknown"):
                last_live[o.key] = o
        for o in ctx.offers:
            if o.pre in ("bounds", "validated_not_applied"):
                disp = o.pre
            elif o.key not in declared:
                disp = "filtered:not_declared"
            elif last_live.get(o.key) is o and o.key in final and _same(final[o.key], o.value):
                disp = where(o.key, o.value)
                covered.add(o.key)
            elif ctx.llm_incomplete and o.source == "llm_proposal":
                disp = "unresolved"
            else:
                disp = "superseded"
            items.append(self._item(o.offer_id, o.source, o.key, o.value, disp, defaults, prev))
            if o.source == "gate":
                items[-1]["source_ref"] = self.param_source_refs.get(o.key)
        for key, v in final.items():
            if key in covered:
                continue
            d = defaults.get(key)
            old = prev.get(key, (d, "manifest_default"))[0] if prev is not None else d
            if _same(v, d) and _same(v, old):
                continue
            if key in pin:
                src = "step1_pin"
            elif key in caller and _same(caller[key], v):
                src = self.param_sources.get(key, "operator")
            elif _same(v, d):
                src = "manifest_default"
            else:
                src = "watcher_internal"
            it = self._item(None, src, key, v, where(key, v), defaults, prev)
            if src == "gate":
                it["source_ref"] = self.param_source_refs.get(key)
            items.append(it)
        return items

    @staticmethod
    def _item(offer_id, source, key, value, disp, defaults, prev):
        if prev is not None and key in prev:
            old, old_src = prev[key]
        elif key in defaults:
            old, old_src = defaults[key], "manifest_default"
        else:
            old, old_src = None, "absent"
        return {"offer_id": offer_id, "source": source if source in SOURCES else "unknown", "key": key,
                "value": value, "old": old, "old_src": old_src,
                "has_default": key in defaults, "default": defaults.get(key), "disp": disp,
                "source_ref": None}

    # launch hooks (_run_step_streaming) ------------------------------------------------------------
    def arm_launch(self, step):
        """Called just before Popen. If Popen raises, the dispatch wrapper writes the rows launch_failed.
        [ITEM7 U3] In gate launch mode the intent rows are written here, durably, first; a failure raises
        N1GateLaunchRefused and the caller starts no child."""
        ctx = self._ctx
        if ctx is not None and ctx.step == step:
            ctx.armed = True
        if self.gate_decision:
            self._gate_intent(ctx, step)

    def _gate_intent(self, ctx, step):
        if ctx is None or ctx.step != step:
            raise N1GateLaunchRefused("internal_error", step)
        ref = "gate:%s" % self.gate_decision
        try:
            items = ctx.items if ctx.items is not None else self._offer_items(ctx, "unresolved")
            items = [dict(it, disp="launch_intent") for it in items]
            marker = self._item("gate_intent", "gate", "gate_launch_intent", None, "launch_intent", {}, None)
            marker["source_ref"] = ref
            rows = self._serialise(ctx, items + [marker], launched=False, pid=None, argv_sha=ctx.argv_sha256)
            for r in rows:
                if r.get("disposition") == "launch_intent" and r.get("source_ref") is None and \
                        r.get("source") == "gate":
                    r["source_ref"] = ref
            res = append_batch(self.path, rows, self.lock_timeout_s)
        except AppliedRecordError as gerr:   # (named apart from _write's handler: N1 mutant anchor N07)
            self._fail(ctx, gerr.code, gerr.errno_name)
            raise N1GateLaunchRefused(gerr.code, step)
        except Exception as e:
            self._internal(e, ctx)
            raise N1GateLaunchRefused("internal_error", step)
        for rid, off in res["refs"]:
            self.refs.append((rid, off, ctx.cycle_id))
        ctx.intent_refs = res["refs"]

    def launched(self, step, pid):
        ctx = self._ctx
        if ctx is None or ctx.step != step or ctx.done:
            return
        try:
            ctx.done = True
            items = ctx.items if ctx.items is not None else self._offer_items(ctx, "unresolved")
            rows = self._serialise(ctx, items, launched=True, pid=pid, argv_sha=ctx.argv_sha256)
            if ctx.items is not None:
                eff = {}
                srcs = {it["key"]: it["source"] for it in ctx.items if it["disp"] in EFFECTIVE}
                for key, v in getattr(ctx, "final", {}).items():
                    eff[key] = (v, srcs.get(key, "manifest_default" if _same(v, ctx.defaults.get(key))
                                         else self._prev_src(ctx, key)))
                self._prev[(ctx.cycle_id, ctx.step)] = eff
            self._write(ctx, rows)
        except Exception as e:
            self._internal(e, ctx)

    def _prev_src(self, ctx, key):
        prev = self._prev.get((ctx.cycle_id, ctx.step)) or {}
        return prev.get(key, (None, "unknown"))[1]

    def launch_failed(self, step):
        ctx = self._ctx
        if ctx is None or ctx.step != step or ctx.done:
            return
        try:
            ctx.done = True
            items = ctx.items if ctx.items is not None else self._offer_items(ctx, "unresolved")
            items = [dict(it, disp="launch_failed") for it in items]
            rows = self._serialise(ctx, items, launched=False, pid=None, argv_sha=ctx.argv_sha256)
            self._write(ctx, rows)
        except Exception as e:
            self._internal(e, ctx)

    def _finish_unlaunched(self, ctx, res, raised):
        if ctx.armed:
            self._ctx = ctx
            try:
                self.launch_failed(ctx.step)
            finally:
                self._ctx = None
            return
        try:
            ctx.done = True
            if raised:
                reason = "exception"
            elif isinstance(res, dict) and res.get("skipped") and res.get("success"):
                reason = "freshness_skip"
            elif isinstance(res, dict) and res.get("blocked_by") in BLOCK_REASONS:
                reason = res["blocked_by"]
            else:
                reason = "other"
            items = ctx.items if ctx.items is not None else self._offer_items(ctx, None)
            if not items:
                return
            items = [dict(it, disp="blocked:" + reason) for it in items]
            rows = self._serialise(ctx, items, launched=False, pid=None, argv_sha=None)
            self._write(ctx, rows)
        except Exception as e:
            self._internal(e, ctx)

    def _offer_items(self, ctx, disp):
        out = []
        for o in ctx.offers:
            d = o.pre if o.pre in ("bounds", "validated_not_applied") else (disp or "unresolved")
            it = self._item(o.offer_id, o.source, o.key, o.value, d, {}, None)
            it["old_src"] = "not_resolved"
            it["has_default"] = None
            out.append(it)
        return out

    # serialisation (the redaction rule lives here) -------------------------------------------------
    def _serialise(self, ctx, items, launched, pid, argv_sha):
        now = _utc_now()
        rows = []
        for it in items:
            disp = it["disp"]
            applied = bool(launched and disp in EFFECTIVE)
            key = it["key"]
            key_text = key if isinstance(key, str) else repr(key)
            spec = _types.spec_for(ctx.step, key) if isinstance(key, str) else None
            red = {}
            if spec is None:
                out_key, v, ov, md = "<unlisted>", None, None, None
                red = {"value": "not_allowlisted", "old_value": "not_allowlisted",
                       "manifest_default": "not_allowlisted"}
            else:
                out_key = key
                v = self._field(spec, it["value"], value_permitted(it["source"], applied),
                                "unapplied_llm_value" if it["source"] == "llm_proposal" else "unknown_provenance",
                                red, "value")
                if it["old_src"] == "absent":
                    ov = None
                elif it["old_src"] == "not_resolved":
                    ov = None
                    red["old_value"] = "not_resolved"
                else:
                    ov = self._field(spec, it["old"], value_permitted(it["old_src"], True),
                                     "unknown_provenance", red, "old_value")
                if it["has_default"] is None:
                    md = None
                    red["manifest_default"] = "not_resolved"
                elif it["has_default"]:
                    md = self._field(spec, it["default"], True, "unknown_provenance", red, "manifest_default")
                else:
                    md = None
            ident = it["offer_id"] or ("key:" + _sha256_text(key_text))
            rid = record_id_for(self.run_id, ctx.cycle_id, ctx.step, ctx.attempt, ctx.launch_id, ident, disp)
            reason = sorted(set(red.values()))[0] if red else None
            if spec is None:
                reason = "not_allowlisted"
            rows.append({
                "schema": SCHEMA, "record_id": rid, "batch_id": None, "launch_id": ctx.launch_id,
                "run_id": self.run_id, "cycle_id": ctx.cycle_id, "step": ctx.step, "attempt": ctx.attempt,
                "offer_id": it["offer_id"], "key": out_key, "key_sha256": _sha256_text(key_text),
                "value": v, "old_value": ov, "manifest_default": md,
                "value_redacted": bool(red), "redactions": red or None,
                "source": it["source"], "disposition": disp, "applied": applied, "reason": reason,
                "time_utc": now, "argv_sha256": argv_sha, "child_pid": pid if launched else None,
            })
            if it.get("source_ref"):     # [ITEM7 U3] only on gate rows: other rows keep their bytes
                rows[-1]["source_ref"] = it["source_ref"]
        bid = batch_id_for([r["record_id"] for r in rows])
        for r in rows:
            r["batch_id"] = bid
        return rows

    @staticmethod
    def _field(spec, value, permitted, deny_reason, red, name):
        if not permitted:
            if value is not None:
                red[name] = deny_reason
            return None
        ok, rep, why = typed_value(spec, value)
        if not ok:
            red[name] = why
            return None
        return rep

    # write with resubmission -----------------------------------------------------------------------
    def _write(self, ctx, rows):
        if not rows:
            ctx.refs = []
            return
        self._unconfirmed.append(rows)
        try:
            while self._unconfirmed:
                batch = self._unconfirmed[0]
                res = append_batch(self.path, batch, self.lock_timeout_s)
                self._unconfirmed.pop(0)
                for rid, off in res["refs"]:
                    self.refs.append((rid, off, batch[0]["cycle_id"]))
                if batch is rows:
                    ctx.refs = res["refs"]
        except AppliedRecordError as e:
            self._fail(ctx, e.code, e.errno_name)

    def _fail(self, ctx, code, errno_name=None):
        err = {"code": code if code in ERROR_CODES else "internal_error", "errno": errno_name,
               "run_id": self.run_id, "cycle_id": getattr(ctx, "cycle_id", self.cycle_id),
               "step": getattr(ctx, "step", None), "attempt": getattr(ctx, "attempt", None)}
        if ctx is not None:
            ctx.error = err
        self.errors.append(err)
        logger.error("[N1] applied-record write failed: code=%s errno=%s run_id=%s cycle_id=%s step=%s attempt=%s",
                     err["code"], err["errno"], err["run_id"], err["cycle_id"], err["step"], err["attempt"])

    def _internal(self, exc, ctx=None):
        self._fail(ctx if ctx is not None else self._ctx, "internal_error", type(exc).__name__)
