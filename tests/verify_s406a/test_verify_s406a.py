"""s406a: verification of Beta's X-U34B-CODE R1 objections Q6 (a, b) and Q9
findings 2a, 2b, 3 (two arms), 4 and 5, on the U-34 staging tree
(5250961 + package_s403a.diff).

Verification only. No production file is changed. Each REAL claim is a test that
asserts what the design note (DESIGN_NOTE_U34B_v6.md) or the owner's rulings
require and FAILS on this tree; it is marked xfail(strict=True) with the claim in
the reason, so the file exits 0 and `--runxfail` shows each failure.

Real temporary record files, real loopback sockets, real child processes. No GPU,
no rig, no worker fleet, no pipeline.
"""
import gc
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
import traceback
import types
import uuid

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tests"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import miner.allocation as A                                   # noqa: E402
import miner.range_miner_coordinator as COORD                  # noqa: E402
import miner.range_miner_protocol as P                         # noqa: E402
from test_u34b_allocation import (_alloc, _AllocWorker,        # noqa: E402
                                  _run_trial_async)
from test_u34b_step1 import (_Between, _dummy_worker_path,     # noqa: E402
                             _write_record, _new_alloc)
import window_optimizer_integration_final as STEP1               # noqa: E402

MEASURE_DIR = os.environ.get("S406A_MEASURE_DIR", "/tmp/s406a/measure")
WHY = "[Errno 20] per_trial cache folder not made under '/x': NotADirectoryError"
_PROCS = []


@pytest.fixture(autouse=True)
def _kill_procs():
    yield
    for p in _PROCS:
        try:
            p.kill()
            p.wait(5)
        except Exception:                                      # noqa: BLE001
            pass
    _PROCS.clear()


def _measure(name, data):
    os.makedirs(MEASURE_DIR, exist_ok=True)
    with open(os.path.join(MEASURE_DIR, name + ".json"), "w") as f:
        json.dump(data, f, indent=1, sort_keys=True, default=str)


def _prior():
    return {"frame": "trial_complete", "worker_id": "fakehost:gpu0", "incarnation": 1,
            "boundary_seq": 0, "run_id": "R0", "why": WHY, "failed_wall": 1765000000.0}


class _CarryingWorker(_AllocWorker):
    """The fake worker of test_u34b_allocation, whose boundary_ack carries the
    earlier trial_complete kernel failure (`prior_kernel_action_failure`), as the
    real worker does after a retried failure (range_miner_worker.py:3232-3246)."""

    def _loop(self):
        try:
            self.fs.sock.settimeout(0.5)
            while not self._stop.is_set():
                try:
                    msg = self.fs.recv_msg()
                except socket.timeout:
                    continue
                except (ConnectionError, ValueError, OSError):
                    break
                self.frames.append(msg.message_type)
                if msg.message_type == "trial_boundary":
                    self.boundary = msg
                    self.fs.send_msg(P.BoundaryAckMessage(
                        worker_id=self.worker_id, allocation_id=msg.allocation_id,
                        incarnation=self.inc, boundary_seq=msg.boundary_seq,
                        run_id=msg.run_id, admitting_run_id=msg.admitting_run_id,
                        outcome="repeat", resets_for_seq=0, kernel_action="keep",
                        kernel_action_seq=0, state="idle", current_stripe_id="",
                        pid=os.getpid(), prior_kernel_action_failure=_prior()))
                elif msg.message_type == "stripe_assign":
                    self.assigns_received.append((msg.stripe_id, msg.attempt))
                    self._respond(msg)
                elif msg.message_type in ("shutdown", "trial_complete"):
                    self.end = msg
                    break
        except Exception:                                      # noqa: BLE001
            self.err = traceback.format_exc()


def _files_holding_failure(record_dir):
    """Which JSON files in the record folder hold the retried failure (by its
    reason text, which only the carrying ack brings)."""
    out = {}
    for n in sorted(os.listdir(record_dir)):
        p = os.path.join(record_dir, n)
        if os.path.isfile(p) and n.endswith(".json"):
            out[n] = WHY in open(p, encoding="utf-8").read()
    return out


def _wait_last(a):
    job = a.record_versions[-1]["job"]
    assert job.done.wait(5) and job.ok, job.error
    return job


def _carrying_trial(tmp_path, a):
    holder = _run_trial_async(tmp_path, a)
    w = _CarryingWorker(a.listener.getsockname()[1], "fakehost", 0, a)
    w.connect_register()
    w.start_loop()
    holder["thread"].join(30.0)
    w._t.join(5.0)
    w.stop()
    return holder


# ===========================================================================
# Q6a
# ===========================================================================
# [s407a] strict xfail removed: fixed in U-34 fix round 3. Claim was:
# "Q6a REAL: the retried kernel failure is written only into the allocation "
# "record version TRIAL_RESULT; the next version (INGEST) overwrites the same "
# "file with a snapshot that omits it, and after close neither JSON file holds "
# "it (allocation.py:79,964-977,1118-1134,1164-1166,1590,1661-1673)"))
def test_q6a_retried_failure_kept_on_disk_after_ingest_trial_and_close(tmp_path):
    a = _alloc(tmp_path, reaper_deadline_s=3.0)
    a.open(workers=[{"worker_id": "fakehost:gpu0"}])
    stages = {}
    try:
        holder = _carrying_trial(tmp_path, a)
        assert "err" not in holder, holder.get("err")
        res = holder["result"]
        assert res["state"] == "committed", res["state"]
        rows = [r for r in res["allocation"]["m7"] if r.get("prior_kernel_action_failure")]
        assert rows and rows[-1]["prior_kernel_action_failure"]["why"] == WHY, \
            res["allocation"]["m7"]
        # Step 1's hand-off (window_optimizer_integration_final.py:2542)
        a.note_trial_result(res)
        _wait_last(a)
        stages["after_TRIAL_RESULT"] = _files_holding_failure(a.record_dir)
        a.record_ingest(res["run_id"], True, checkpoint_note="no_accumulator",
                        decided_provenance_sha256=res["allocation"]["provenance_sha256"])
        _wait_last(a)
        stages["after_INGEST"] = _files_holding_failure(a.record_dir)
        # another trial: promote, reserve, hand over a result with no failure
        a.promote_reserved()
        a.reserve_boundary("R_next", 6)
        a.note_trial_result({"run_id": "R_next", "state": "committed",
                             "allocation": {"m7": []}})
        _wait_last(a)
        stages["after_another_trial"] = _files_holding_failure(a.record_dir)
    finally:
        out = a.close()
    stages["after_close"] = _files_holding_failure(a.record_dir)
    stages["close_report"] = out.get("close_report")
    _measure("q6a", stages)
    assert stages["after_TRIAL_RESULT"].get(A.RECORD_FILE) is True, stages   # precondition
    for st in ("after_INGEST", "after_another_trial", "after_close"):
        assert any(stages[st].values()), (st, stages)


# ===========================================================================
# Q6b
# ===========================================================================
# [s407a] strict xfail removed: fixed in U-34 fix round 3. Claim was:
# "Q6b REAL: after an accepted carrying ack, a threshold-provenance exception "
# "is re-raised (range_miner_coordinator.py:10716-10718,10755); the finally copies "
# "M7 to the coordinator's scratch (:10913) but no result is built (:10925-10959) "
# "and Step 1 never calls note_trial_result (window_optimizer_integration_final.py:"
# "2417,2542): the failure reaches neither the allocation nor any file"))
def test_q6b_raised_trial_keeps_retried_failure(tmp_path, monkeypatch):
    def _raise(self, run_id):
        raise COORD.ThresholdProvenanceError(f"s406a injected violation for {run_id}")
    monkeypatch.setattr(COORD.RangeMinerCoordinator, "validate_threshold_provenance",
                        _raise)
    a = _alloc(tmp_path, reaper_deadline_s=3.0)
    a.open(workers=[{"worker_id": "fakehost:gpu0"}])
    facts = {}
    try:
        holder = _carrying_trial(tmp_path, a)
        facts["raised"] = (holder.get("err") or "").strip().splitlines()[-1:]
        facts["result_returned"] = "result" in holder
        scratch = holder["coord"]._alloc_trial_result.get("m7") or []
        facts["scratch_m7_holds_failure"] = any(
            (r.get("prior_kernel_action_failure") or {}).get("why") == WHY for r in scratch)
        facts["scratch_m7_outcomes"] = [r.get("outcome") for r in scratch]
        # Step 1: run_trial_miner raised at :2417, so :2542 is never reached.
    finally:
        out = a.close()
    facts["files_after_close"] = _files_holding_failure(a.record_dir)
    facts["alloc_last_result"] = a._last_result
    facts["close_report"] = out.get("close_report")
    _measure("q6b", facts)
    assert "ThresholdProvenanceError" in " ".join(facts["raised"]), facts   # precondition
    assert facts["result_returned"] is False, facts                        # precondition
    assert facts["scratch_m7_holds_failure"] is True, facts                # precondition
    assert "accepted" in facts["scratch_m7_outcomes"], facts               # precondition
    assert any(facts["files_after_close"].values()), facts


# ===========================================================================
# Q9 Finding 2a: a refused open(n_parallel=2), real process, real handler
# ===========================================================================
_PROBE_2A = textwrap.dedent(r"""
    import gc, json, os, signal, sys, threading, time
    sys.path.insert(0, sys.argv[1])
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import miner.allocation as A
    import window_optimizer_integration_final as STEP1
    out = {}
    before = signal.getsignal(signal.SIGTERM)
    out["handler_before"] = repr(before)
    class C: pass
    c = C()
    c.u34_allocation = True
    c.use_range_miner = True
    c.miner_host = "127.0.0.1"
    c.miner_port = 0
    c.u34_allocation_settings = {"record_root": sys.argv[2], "reaper_deadline_s": 2,
                                 "idle_limit_s": 5, "workers": [{"gpu_id": 0}]}
    try:
        STEP1._u34_open_allocation(c, 2)
        out["raised"] = None
    except Exception as exc:
        out["raised"] = f"{type(exc).__name__}: {exc}"
    time.sleep(1.5)                      # well past one observer period
    allocs = [o for o in gc.get_objects() if isinstance(o, A.Allocation)]
    out["n_allocations"] = len(allocs)
    a = allocs[0]
    out["state"] = a.state
    after = signal.getsignal(signal.SIGTERM)
    out["handler_after"] = repr(after)
    out["handler_restored"] = after == before
    out["threads_alive"] = sorted(t.name for t in threading.enumerate() if t.is_alive())
    rec = json.load(open(os.path.join(a.record_dir, A.RECORD_FILE)))
    out["record_label"], out["record_state"] = rec.get("label"), rec.get("state")
    rep_p = os.path.join(a.record_dir, A.CLOSE_REPORT_FILE)
    out["close_report_on_disk"] = os.path.exists(rep_p)
    # [s407a] changed (READY_s407a F2a): the facts are printed BEFORE the probe
    # signals itself. With the handler restored to SIG_DFL the SIGTERM now ends
    # the process, so a print placed after it (as in s406a) never ran.
    print("S406A_JSON " + json.dumps(out), flush=True)
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(0.5)
    print("S406A_SURVIVED_SIGTERM", flush=True)  # reached only if SIGTERM did not end us
""")


# [s407a] strict xfail removed: fixed in U-34 fix round 3. Claim was:
# "Q9 F2a REAL: a refused open (n_parallel=2) through Step 1 leaves the "
# "allocation CLOSING, the SIGTERM handler replaced and the observer and writer "
# "threads alive; open() unwinds with begin_close+join_close only "
# "(allocation.py:796-809,847-850); state CLOSED, writer join and handler restore "
# "happen only in close() (:1564-1577); Step 1 calls open outside any cleanup "
# "(window_optimizer_integration_final.py:1377-1381,3334,4267)"))
def test_q9_2a_refused_open_unwinds_fully(tmp_path):
    script = tmp_path / "probe_2a.py"
    script.write_text(_PROBE_2A)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, str(script), _ROOT, str(tmp_path / "rec")],
                       capture_output=True, text=True, timeout=120, env=env, cwd=_ROOT)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("S406A_JSON ")]
    facts = json.loads(line[-1][len("S406A_JSON "):]) if line else {}
    facts["returncode"] = p.returncode
    _measure("q9_2a", facts)
    assert line, (p.returncode, p.stdout[-2000:], p.stderr[-2000:])
    assert facts["raised"] and "n_parallel" in facts["raised"], facts    # precondition
    assert facts["state"] == A.ALLOC_CLOSED, facts
    assert facts["handler_restored"] is True, facts
    assert "alloc-cancel-observer" not in facts["threads_alive"], facts
    assert "alloc-record-writer" not in facts["threads_alive"], facts
    # [s407a] added: the restored SIG_DFL handler ends the probe on its own SIGTERM
    assert p.returncode == -signal.SIGTERM, facts
    assert "S406A_SURVIVED_SIGTERM" not in p.stdout, facts


# ===========================================================================
# Q9 Finding 2b: a spawn raising OSError
# ===========================================================================
# [s407a] strict xfail removed: fixed in U-34 fix round 3. Claim was:
# "Q9 F2b REAL: a worker spawn raising OSError gives a start_failed row "
# "(allocation.py:1508-1517) that Step 1 ignores (window_optimizer_integration_"
# "final.py:1393-1396); _u34_open_allocation returns the allocation and the first "
# "begin_trial() admits a trial (allocation.py:1178-1185) instead of OPEN_FAILED"))
def test_q9_2b_spawn_oserror_fails_the_open(tmp_path, monkeypatch):
    import subprocess as _sp

    def _no_spawn(*a, **k):
        raise OSError(24, "s406a injected: Too many open files")
    monkeypatch.setattr(_sp, "Popen", _no_spawn)
    stg = tmp_path / "stg"
    stg.mkdir()
    c = types.SimpleNamespace(
        u34_allocation=True, use_range_miner=True, miner_host="127.0.0.1", miner_port=0,
        staging_dir=str(stg), miner_output_dir=None,
        u34_allocation_settings={"record_root": str(tmp_path / "rec"),
                                 "reaper_deadline_s": 2, "idle_limit_s": 5,
                                 "workers": [{"gpu_id": 0}]})
    facts = {}
    alloc = None
    try:
        alloc = STEP1._u34_open_allocation(c, 1)
        facts["open"] = "returned"
    except Exception as exc:                                  # noqa: BLE001
        facts["open"] = f"raised {type(exc).__name__}: {exc}"
    if alloc is not None:
        facts["starts"] = {k: {"state": r.state, "error": r.error,
                               "resolution": r.resolution}
                           for k, r in alloc.starts.items()}
        facts["state_after_open"] = alloc.state
        try:
            facts["first_begin_trial"] = alloc.begin_trial()
        except Exception as exc:                              # noqa: BLE001
            facts["first_begin_trial"] = f"raised {type(exc).__name__}: {exc}"
        alloc.close()
    _measure("q9_2b", facts)
    assert facts["open"].startswith("raised"), facts


# ===========================================================================
# Q9 Finding 3: one process clears two unresolved slots; a search error clears one
# ===========================================================================
def _sibling_with_unresolved(root, aid, slots):
    me = A.read_proc_identity(os.getpid())
    starts = {f"st{i}": {"start_id": f"st{i}", "worker_id": s, "incarnation": 1,
                         "host": "local", "slot": s, "state": "starting", "pid": None,
                         "proc_start": None, "error": None,
                         "resolution": "UNAVAILABLE: start unresolved by 1.000"}
              for i, s in enumerate(slots)}
    rec = {"label": "CLOSING", "allocation_id": aid, "state": "CLOSING",
           "owner_pid": os.getpid(), "owner_start": me[1],      # owner live: no orphan reap
           "workers": {s: {"worker_id": s, "incarnation": 1} for s in slots},
           "starts": starts}
    _write_record(os.path.join(str(root), "old"), rec,
                  report={"starts": {k: {"resolution": v["resolution"]}
                                     for k, v in starts.items()}})


def _spawn_token_proc(tmp, aid):
    path = _dummy_worker_path(tmp)
    argv = [sys.executable, path, "--allocation-id", aid, "--incarnation", "1"]
    p = subprocess.Popen(argv)
    _PROCS.append(p)
    end = time.time() + 5
    while time.time() < end:
        ident = A.read_proc_identity(p.pid)
        if ident and ident[0][:2] == argv[:2]:
            break
        time.sleep(0.02)
    return p


@pytest.mark.xfail(strict=True, reason=(
    "Q9 F3 REAL: one live process with the token (allocation id, incarnation 1) "
    "resolves TWO unresolved starts on two slots as REAPED: _sweep_one reuses every "
    "earlier match of the same incarnation for each start (allocation.py:1410-1423); "
    "every local worker has incarnation 1 (window_optimizer_integration_final.py:"
    "1372-1376,1390); the next open() then starts on a slot v6 [v6 Q2c] (iii) "
    "keeps refused"))
def test_q9_3_one_process_does_not_clear_two_slots(tmp_path):
    root = tmp_path / "recroot"
    aid = "s406a" + uuid.uuid4().hex
    _sibling_with_unresolved(root, aid, ["h:gpu0", "h:gpu1"])
    p = _spawn_token_proc(tmp_path, aid)
    a = _new_alloc(root)
    facts = {}
    try:
        a.open(workers=[{"worker_id": "h:gpu0", "slot": "h:gpu0"},
                        {"worker_id": "h:gpu1", "slot": "h:gpu1"}], sweep=True)
        facts["open"] = "succeeded"
    except A.AllocationError as exc:
        facts["open"] = f"refused: {exc}"
    adds = A._read_addenda(os.path.join(str(root), "old"))
    facts["addendum_starts"] = [s for ad in adds for s in ad.get("starts", [])]
    facts["reaped_pids"] = [r.get("pid") for ad in adds for r in ad.get("reaped", [])]
    facts["token_proc_pid"] = p.pid
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        pass
    facts["token_proc_exited"] = p.poll() is not None
    a.close()
    _measure("q9_3", facts)
    assert facts["open"].startswith("refused") and "unresolved start" in facts["open"], facts


@pytest.mark.xfail(strict=True, reason=(
    "Q9 F3 (search error) REAL: when /proc cannot be listed reap_by_token returns "
    "[{'search': 'UNAVAILABLE: ...'}] (allocation.py:555-558); _sweep_one adds that "
    "row to `found` unfiltered (:1416-1418) and records the start REAPED (:1420), "
    "so a failed search clears the slot; v6 [v6 Q2c] (i) says even an empty search "
    "does not"))
def test_q9_3b_search_error_does_not_resolve(tmp_path, monkeypatch):
    root = tmp_path / "recroot"
    aid = "s406a" + uuid.uuid4().hex
    _sibling_with_unresolved(root, aid, ["h:gpu0"])
    real_listdir = os.listdir

    def _listdir(path="."):
        if path == "/proc":
            raise PermissionError(13, "s406a injected: /proc not readable")
        return real_listdir(path)
    monkeypatch.setattr(os, "listdir", _listdir)
    a = _new_alloc(root)
    facts = {}
    try:
        a.open(workers=[{"worker_id": "h:gpu0", "slot": "h:gpu0"}], sweep=True)
        facts["open"] = "succeeded"
    except A.AllocationError as exc:
        facts["open"] = f"refused: {exc}"
    monkeypatch.setattr(os, "listdir", real_listdir)
    adds = A._read_addenda(os.path.join(str(root), "old"))
    facts["addendum_starts"] = [s for ad in adds for s in ad.get("starts", [])]
    a.close()
    _measure("q9_3b", facts)
    assert facts["open"].startswith("refused") and "unresolved start" in facts["open"], facts


# ===========================================================================
# Q9 Finding 4: the record file and the close report disagree
# ===========================================================================
# [s407a] strict xfail removed: fixed in U-34 fix round 3. Claim was:
# "Q9 F4 REAL: the CLOSING snapshot holds a shallow copy of the boundary list "
# "(allocation.py:962); when it lands before the reaper marks the reserved tuple "
# "unpromoted_at_close (:1666-1670) no later record version is written (close() "
# "stops the writer before CLOSED, :1567-1573), so allocation_record.json ends "
# "CLOSING with the tuple 'reserved' while close_report.json says "
# "unpromoted_at_close (v6 A25: 'in the record and the close report')"))
def test_q9_4_record_agrees_with_close_report(tmp_path):
    holder = {}

    def staging_reader(run_ids):          # step 5 of the reaper; waits for CLOSING
        for v in list(holder["a"].record_versions):
            if v["label"] == "CLOSING":
                v["job"].done.wait(5)
        return {"held_by_run": {}}
    a = _alloc(tmp_path, staging_reader=staging_reader)
    holder["a"] = a
    a.open(workers=[])
    a.reserve_boundary("R1", 1)
    out = a.close()
    rec = json.load(open(os.path.join(a.record_dir, A.RECORD_FILE)))
    rep = json.load(open(os.path.join(a.record_dir, A.CLOSE_REPORT_FILE)))
    facts = {"close_report": out.get("close_report"),
             "record_label": rec.get("label"), "record_state": rec.get("state"),
             "record_boundary_states": [b["state"] for b in rec["boundary"]],
             "report_boundary_states": [b["state"] for b in rep["boundary"]],
             "in_memory_state": a.state}
    _measure("q9_4", facts)
    assert facts["report_boundary_states"][-1] == "unpromoted_at_close", facts   # precondition
    assert facts["record_boundary_states"] == facts["report_boundary_states"], facts


# ===========================================================================
# Q9 Finding 5: the record writer keeps every finished job
# ===========================================================================
@pytest.mark.xfail(strict=True, reason=(
    "Q9 F5 REAL (count, not exhaustion): RecordWriter._pending keeps every job ever "
    "submitted, with its full snapshot payload, after it is written "
    "(allocation.py:288-302,313-355: appended in submit, never removed); "
    "RecordWriter.completed also grows by one per write (:349-353)"))
def test_q9_5_writer_drops_finished_jobs(tmp_path):
    import sqlite3
    import tracemalloc
    tracemalloc.start()
    b = _Between(tmp_path)
    b.hand_over()
    b.a.begin_trial()
    w = b.a.writer

    def sample():
        _wait_last(b.a)
        with w._pending_lock:
            jobs = list(w._pending)
        return {"pending_jobs": len(jobs),
                "pending_done": sum(1 for j in jobs if j.done.is_set()),
                "unflushed": len(w.unflushed()),
                "completed_list": len(w.completed),
                "record_versions": len(b.a.record_versions),
                "boundary_entries_in_pending": sum(len(j.payload.get("boundary") or [])
                                                   for j in jobs),
                "pending_payload_bytes": sum(len(A._canonical(j.payload)) for j in jobs)}
    series = {}
    for i in range(2, 102):                    # 100 reserve/result/ingest/promote cycles
        rid = f"R{i}"
        COORD.MinerLedger(b.db).create_trial(rid, i)
        with sqlite3.connect(b.db) as c:
            c.execute("UPDATE trials SET state='committed', commit_delivery_status='done',"
                      " commit_cleanup_status='done' WHERE run_id=?", (rid,))
        b.a.reserve_boundary(rid, i)
        b.a.keep_readers(rid, [])
        res = json.loads(json.dumps(b.result))
        res["run_id"] = rid
        b.a.note_trial_result(res)
        b.a.record_ingest(rid, True, checkpoint_note="no_accumulator",
                          decided_provenance_sha256=b.sha)
        b.a.begin_trial()
        if i - 1 in (1, 10, 50, 100):
            series[str(i - 1)] = sample()
    # heap held ONLY by the writer's lists of finished jobs: traced bytes before
    # and after dropping them (record_versions, capped at 64, keeps its jobs)
    gc.collect()
    held = tracemalloc.get_traced_memory()[0]
    with w._pending_lock:
        kept = list(w._pending)
        w._pending[:] = [j for j in kept if not j.done.is_set()]
    n_completed = len(w.completed)
    w.completed.clear()
    del kept
    gc.collect()
    series["heap_bytes_freed_by_dropping_finished_jobs"] = (
        held - tracemalloc.get_traced_memory()[0])
    series["completed_entries_dropped"] = n_completed
    tracemalloc.stop()
    b.a.close()
    _measure("q9_5", series)
    last = series["100"]
    assert last["pending_jobs"] == last["unflushed"], series
