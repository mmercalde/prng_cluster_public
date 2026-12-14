# s333a · Verification of Beta's three LIVE objections on X-U34B-DESIGN R2 (Q1, Q3, Q5)

Brief s333a, item 1 of the owner ruling of 2026-12-13 16:33 ("First, verify Beta's three LIVE objections (Q1, Q3, Q5) against
the code at file:line; report which hold before changing the design"). Design only. No code was changed. Nothing was committed.
v4 is not written here.

## Prior record

**1. Searches run** (worktree at main `73e0f5d`, 2026-12-13, `/bin/grep -rl` so `.json` is not skipped). Scope:
`docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. Terms and hits:

| Term | Files hit |
|---|---|
| `X-U34B` | the R1 and R2 request and review; `docs/exchange/LEDGER.md:148,150` |
| `U-34` | `docs/TODO_CONSOLIDATED.md` (B37 `:262`, B41 `:266`); selfplay engine, opdesign, step1-resume and run07 exchanges; the U-34 exchanges |
| `boundary_seq\|trial_boundary\|boundary_ack` | only the R2 request and the R2 review |
| `_dispatch_pending` | `docs/PROJECT_FILE_CATALOG.md:240` (fleet-state finding: dispatch behind one lock); `X-MINER-SKIP-SWITCH_R1` request `:73,91` (payload arity); R2 review |
| `CANCEL_SEEN\|cancel observer` | R1 review `:76` (Beta asked for the observer); R2 request; R2 review |
| `record_ingest` | only the R2 request and the R2 review |
| `s333a` | none |

Each hit was read in context. Also read: the R2 review in full; the R2 request `:14-41,119-128,177,193-197`; v3 `:40-50,103-307,309-395,
420-511,560-630`; the four Finding 1 documents at the passages below; `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:101,332`.

**2. What already decides or records the subject.**
- Option (b), decisions 1-4 (budget restart, kernel action, option A, rig starter): owner 2026-12-11 07:28, recorded in v3 Q7 `:442-457`,
  Q8 `:459`, 3.4 `:254`, 8.2 `:607`; the owner file itself is in git-ignored `logs/` (see 4).
- The D6.1 nonfatal checkpoint failure contract: `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79`; code `window_optimizer_integration_final.py:762-768`.
- B107 forced flush is an attempt, durable only after a validated write: `docs/exchange/from_beta/X-STEP1-RESUME_R1_BETA_REVIEW.md:83-89`;
  `docs/TODO_CONSOLIDATED.md:333`.
- The cumulative recovery budget and the A6 shutdown/signal arms: `docs/CLAUDE_CODE_REPORT_DEFECT_A_TRANSPORT_RECOVERY.md:156-179,322-325`.
- Beta's R1 request for a cancel observer: `docs/exchange/from_beta/X-U34B-DESIGN_R1_BETA_REVIEW.md:76`.

**3. Labels for what this report raises.**

| Item | Label |
|---|---|
| Q1a: the tuple `trial_complete` carries is not minted when it is sent | NEW (v3 design review; Beta R2 Q1) |
| Q1b: `_dispatch_pending` sends a pre-claimed stripe on an unconfirmed re-registered socket | NEW (Beta R2 Q1). The dispatch path itself is ALREADY RECORDED as code (`PROJECT_FILE_CATALOG.md:240`) |
| Q3a: an in-flight worker start is outside the reaper's inventory | NEW (Beta R2 Q3) |
| Q3b: `CANCEL_SEEN` is written before the flag and the reaper | NEW (v3's own ordering, `v3:317-318`); the observer itself is ALREADY RECORDED (R1 `:76`) |
| Q5a: the forced flush returns normally after a failed write | ALREADY RECORDED (`TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79`; `X-STEP1-RESUME_R1_BETA_REVIEW.md:87`). Its effect on `record_ingest` is NEW |
| Q5b: evicted reader handles leave the joined map | NEW (Beta R2 Q5) |
| Q5c: provenance write order against the end frame | NEW (Beta R2 Q5); the best-effort default write is ALREADY RECORDED (Part B `:148-153`) |
| Finding 1 | ALREADY RECORDED (all four documents exist and say what Beta says) |

Nothing here CHANGES A RULING.

**4. Not searched.** The host and rigs; ser8 archives; the private repository; project files not in the repository; `logs/e2e_session/`
(git-ignored, absent from this worktree), so the owner ruling files, including 16:33 and 2026-12-11 07:28, were not re-read here. The
16:33 ruling is quoted from the brief.

## Record

- Worktree: main `73e0f5d`. `git diff --stat e8a4953 73e0f5d` over `miner/range_miner_coordinator.py`, `window_optimizer_integration_final.py`,
  `window_optimizer_bayesian.py`, `scripts/launch_fleet_manual.sh` is empty (re-checked here), so the line numbers below are those Beta read.
- Inputs (sha256): R2 review `fe6f5b4ea68b6aa98930c9e060191d5357679662f65e3e2872bbbc072f7fcfb7`; R2 request `7d354bb240d76db734cb80463264c95f456c4c74f92d1f3bc8f0b6832f230f2b`; v3 `970d7dc9aca02b310bda2f29800876b136243dba884e18b8feddc35705c9da37`.
  The first two match `docs/exchange/LEDGER.md:150`.
- Two CPU-only stub probes, run in `~/venvs/torch`. `TMPDIR` was unset, so they ran in `/tmp/s333a_probe.9E0E/` (outside the worktree).
  Their full text and output are copied into this report (Appendix) so the record does not depend on `/tmp`. No GPU, no rig, no
  network, no worker or pipeline launch, no tracked file edited.

## Q1 · Boundary and end frame

### Q1a. The fast path needs a boundary tuple before the design creates it. **HOLDS.**

What v3 says:
- `trial_complete` carries `allocation_id`, `run_id`, `trial_number`, `boundary_seq` (`v3:146`). It does not say whose run or which seq.
- The boundary record holds the seq, run and trial "of the last trial that passed the between-trial check"; "`begin_trial()` advances it
  only after the check passes" (`v3:263-265`).
- `trial_complete` is sent at the end of `serve_trial`; only **then** "the between-trial check (Q9) decides whether trial 2 starts" (`v3:298-300`).
- One of the seven checks is Step 1's ingest and checkpoint, recorded by `record_ingest()` (`v3:465-466`).

What the code shows:
- Today the end frame goes out inside coordinator teardown: `cfs.send_msg(MinerShutdownMessage(worker_id=wid))`
  (`miner/range_miner_coordinator.py:10706-10710`).
- Step 1 ingests and flushes only after the coordinator has returned: `_miner_result = run_trial_miner(...)`
  (`window_optimizer_integration_final.py:2179`), then `ingest_assembly` and `_flush_npz_incremental(..., force=True)` (`:1397-1409`).

So when `trial_complete` is sent, the boundary record still holds the trial-before (seq 0, empty run at trial 1). The tuple for the
just-finished trial does not exist yet. Under the worker's rule (`v3:272-274`) the frame then reads one of two ways, both wrong:
- it carries the current record (seq 0) with trial 1's `run_id`: "the applied seq with another `run_id`" → `refused` (`v3:274`), and
  a refused `trial_complete` is "treated as `shutdown`" (`v3:185`). The worker exits instead of re-registering. (Derived by reading;
  the code does not exist.)
- it carries seq 1: that seq is not yet minted and may never be, if a check fails. A worker could reset its budget for a boundary the
  allocation never publishes, against the safety argument at `v3:290-293`.

Either way, the fast path at `v3:184,218` and A6-TC3 arm (a) (`v3:567`) is not specified to work. The admission path (`trial_boundary`)
is not affected: it is sent after `begin_trial()`.

Smaller points in Beta's Q1 text, checked:
- **§2.3 against §2.2: HOLDS.** §2.3 says `trial_boundary` and `boundary_ack` "carry" the token `(allocation_id, incarnation)` (`v3:167`).
  §2.2 lists no `incarnation` on `trial_boundary` (`v3:147`); only `boundary_ack` has it (`v3:148`).
- **Seq-0 ACK values: HOLDS IN PART.** `resets_for_seq` = 0 at seq 0 is pinned (`v3:282`), and a fresh worker starts at seq 0 with an
  empty run (`v3:276`). The `run_id` the seq-0 `trial_boundary` and ACK carry (empty, or trial 1's own run) is not pinned, and the
  `repeat` rule needs "same `run_id`" (`v3:273`).

**What v4 needs.** Mint the next tuple when commit, delivery and clean-up read back done; put that tuple on `trial_complete`; mark it
admissible only after all seven checks; say a failed check closes the allocation with no `trial_boundary` for that tuple. Pin the seq-0
values and fix the §2.3 wording.

### Q1b. A reconnect reaches the send path through a previously claimed stripe before its ACK. **HOLDS.** Probe-confirmed.

What v3 says: confirmation is enforced only through `_eligible()`: the coordinator "marks the connection unconfirmed. `_eligible()` ...
leaves unconfirmed workers out" (`v3:280`; also `v3:243-244`).

What the code shows:
- `_eligible()` is used for admission counts and claims (`miner/range_miner_coordinator.py:9722-9723,10257`).
- `_dispatch_pending` does not call it. It walks every `CLAIMED` row and sends on whatever socket `fs_by_worker` holds for the claimant:
  `fs = fs_by_worker.get(wid)` ... `fs.send_msg(StripeAssignMessage(...))` (`:12061-12094`).
- A failed send does not mark the key: `dispatched.add(key)` sits inside the `try`, after the send (`:12095-12097`). The next pass retries.
- Registration fills `fs_by_worker` before any ACK could exist: `fs_by_worker[msg.worker_id] = fs_by_sock[rawsock]` (`:11720`).
- A dropped connection evicts the identity maps (`:11553-11559`) but does not touch the stripe. The stripe stays `CLAIMED` to that worker
  until lease expiry, `compute_lease_timeout = 300.0` (`:626`; expiry at `:10593`). The recovery budget is 180 s
  (`docs/CLAUDE_CODE_REPORT_DEFECT_A_TRANSPORT_RECOVERY.md:158-160`), so a reconnect within the lease is reachable.

Sequence: stripe claimed to `w1` while `w1` was confirmed → send fails (socket already dead) → EOF drops `w1` → `w1` recovers and
re-registers → `fs_by_worker[w1]` = new socket → next `_dispatch_pending` sends the stripe on the new socket before `boundary_ack`.

Probe (Appendix A) called the real `RangeMinerCoordinator._dispatch_pending` with a stub ledger holding one `CLAIMED` stripe:
pass 1 on a failing socket sent 0 and left `dispatched` empty; pass 2 with a new, unconfirmed socket in `fs_by_worker` sent one
`stripe_assign` for that stripe. Limit: a stub; the full drop/re-register cycle was not driven. A10 (`v3:572`) does not cover this; it
tests a late result on a confirmed connection.

**What v4 needs.** Gate the `StripeAssignMessage` send itself on confirmation held by the bound connection (dropped on disconnect), not
only `_eligible()`. Add to A6-TC3/A24 a claimed, undispatched stripe plus a reconnect whose ACK is delayed; the mutant is the send
without the gate.

## Q3 · Cancel and reap

### Q3a. A worker start in flight can finish after the reaper has taken its inventory. **HOLDS** (by reading; the code does not exist).

What v3 says:
- Reap matches the token "**and**, for local workers, whose pid and start time are in the worker table" (`v3:169`).
- Cancel during `open()`: the observer "stops further starts and reaps what started" (`v3:379`). "What started" is not defined for a start
  that has begun but not returned.
- A21 and A25 (`v3:583,587`) test cancel and failure during partial startup, but neither holds a start across the first reap pass.

What the code shows (today's rig launch, which the starter carries forward per `v3:603`): the remote worker is started with `nohup ... &`
(`scripts/launch_fleet_manual.sh:399-403`), then the script sleeps `REMOTE_LAUNCH_SETTLE` (`:405`) and only then prints the pid (`:412`).
The whole ssh call runs in the background (`:413-414`). For that window the worker is alive on the rig with no pid on the Step 1 side.
A local start has the same gap until the start call returns a pid; until then the worker is not in the table and `v3:169` will not match it.

Effect: a worker alive after the close report. The backstop is the idle limit (`v3:379`), which has no number yet (M3, `v3:366,616`).
A close report could read clean while that worker is up.

**What v4 needs.** Register each start as "starting" before it is dispatched; resolve each one against the closing allocation (late
pid or ACK, or a lost dispatch response) before the close report. A21/A25 hold one start across the first reap pass, then release it.

### Q3b. `CANCEL_SEEN` is written before the flag is set and the reaper starts. **HOLDS** (by reading).

`v3:317-318`: "(1) writes `CANCEL_SEEN` with the time to the record file; (2) sets the allocation's cancel flag; (3) starts the reaper
thread at once". The record file is written "atomically (temp file, fsync, rename)" (`v3:407`), so the write can block on fsync or raise.
v3 does not say that a failed write still sets the flag and starts the reaper. Its own bound counts the write in the reap-start time:
"observer period plus one record write" (`v3:356`).

**What v4 needs.** Set the flag and start the reaper first; write `CANCEL_SEEN` after, and make a write failure a recorded `reap_error`
that cannot stop the reap. M6 then measures request to reaper start without a disk write in it.

### Q3, other points (Beta did not mark these LIVE; checked briefly)
- The 15 s unregistered-read deadline is a local of the coordinator's serve loop (`miner/range_miner_coordinator.py:9646`), applied in
  that loop (`:10205-10227`). An allocation-owned cancel cannot rely on it. HOLDS.
- "A socket send timeout alone leaves the framing lock wait outside it": the `send_msg` implementation was not located in this pass.
  UNVERIFIED.

## Q5 · Trial 2 preconditions and provenance

### Q5a. The forced flush returns normally after a failed write. **HOLDS.** Probe-confirmed (one branch).

v3 has Step 1 call `allocation.record_ingest(run_id, ok, record_sha256)` "after ... the forced flush (STEP1:1400-1409)" (`v3:465-466`).
It does not say how `ok` is derived.

The code: `_flush_npz_incremental` is "non-fatal to the trial" by contract (`window_optimizer_integration_final.py:762-768`). Its
no-context branch returns after counting the failure (`:790-803`). Its `except OSError` (`:870-880`) and `except Exception` (`:882-893`)
both log and fall through; neither re-raises. The function returns `None` in every case (`:696`). The pending tail is readable:
`_flush_pending_count` is ">0 after a failed one" (`:900-909`), and Step 1 already records it per trial
(`window_optimizer_bayesian.py:117-151`, `_CKPT_DURABLE_ATTR` at `:150`).

Probe (Appendix B): with no run context installed, a forced flush of two records returned normally (`None`), the failure count rose by 1,
and `_flush_pending_count` was 2. Limit: the `OSError` and validation branches were confirmed by reading, not by probe.

So "called after the flush returned" would record success while trial 1's tail is only in memory. This is the recorded contract, not a
bug (`docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79`; `X-STEP1-RESUME_R1_BETA_REVIEW.md:87-89`).

**What v4 needs.** Derive `ok` from the installed, validated checkpoint and `_flush_pending_count(acc) == 0` (an empty tail is a
legitimate pass). Keep the nonfatal default route. A15 injects a failed write with a nonempty tail and requires no trial 2.

### Q5b. Reader handles of evicted sockets leave the map that teardown joins. **HOLDS** (by reading).

v3's check 4: "every reader thread is no longer alive" (`v3:468-470`), from what the coordinator returns. The code adds readers at
`reader_threads[csock] = th` (`miner/range_miner_coordinator.py:9903`) and removes them on three paths: EOF (`:10095`), read deadline
(`:10226`), duplicate reject (`:11666`). Teardown joins only `list(reader_threads.values())` (`:10724-10725`). A reader whose socket was
evicted is no longer in the map, so neither the join nor any count built from that map sees it. On the EOF path the reader has
already posted its exit, so it is near its end; on the deadline and duplicate paths it is woken by `rawsock.shutdown` (`:11611`). That it
does exit is by reading; nothing records it.

**What v4 needs.** Keep evicted reader handles in a separate list until each thread is observed dead; check 4 counts both. A test holds
an evicted reader alive and proves the boundary refuses trial 2.

### Q5c. Provenance write order against the end frame. **HOLDS** for the order; **HOLDS IN PART** for the Step 1 check.

Order: the end frame is sent in teardown (`miner/range_miner_coordinator.py:10706-10710`). The provenance file is written after teardown
(`:10797-10799`), best effort: `except OSError` logs a warning and returns `None` (`:10834-10836`). The commit happened earlier, at
`:10670`. v3 says a failed per-run write "fails the trial" in allocation mode (`v3:509`) and that `trial_complete` goes only after a full
commit (`v3:300`). It does not place the per-run write before `trial_complete`. If the order stays as today, `trial_complete` is already
out and the trial is already `committed` when the write fails, so "fails the trial" cannot be done as written; the failure must be a
study-level stop that keeps the ledger commit.

Step 1 check: v3 already has Step 1 check the per-run file "by run id and sha256 before ingest", refusing on a missing file or mismatch
(`v3:507-508`). Beta's addition, that the check be made on the same bytes used for the ingress decision, is not stated in v3. That part
holds.

**What v4 needs.** In allocation mode, write the per-run file atomically before choosing the end frame; a failure sends `shutdown`,
keeps the ledger commit, and is its own named cause (add it to 4.2's primary-cause list and A22). Step 1 hashes the bytes it decides on.
A13/A15 inject a writer failure, a removed record and another run's valid record.

## Summary table

| Claim | Beta | Verdict | Anchor |
|---|---|---|---|
| Q1a fast-path tuple not minted when `trial_complete` is sent | LIVE | HOLDS | `v3:146,263-265,298-300`; COORD:10706-10710; STEP1:1397-1409,2179 |
| Q1 §2.3 token claim vs §2.2 fields | part of Q1 | HOLDS | `v3:147,148,167` |
| Q1 seq-0 ACK values | part of Q1 | HOLDS IN PART | `v3:273,276,282` |
| Q1b send to a pre-claimed stripe before ACK | LIVE | HOLDS (probe) | COORD:11720, 12061-12097, 626, 11553-11559; `v3:280` |
| Q3a in-flight start vs reaper inventory | LIVE | HOLDS (reading) | `v3:169,379,583,587`; `launch_fleet_manual.sh:399-414` |
| Q3b `CANCEL_SEEN` before flag and reaper | LIVE | HOLDS (reading) | `v3:317-318,356,407` |
| Q3 read deadline is serve-loop local | not LIVE | HOLDS | COORD:9646,10205-10227 |
| Q3 framing-lock wait outside send timeout | not LIVE | UNVERIFIED | `send_msg` not located |
| Q5a flush returns normally after failure | LIVE | HOLDS (probe, one branch) | STEP1:762-768,790-803,870-893,900-909; `v3:465-466` |
| Q5b evicted reader handles not joined | LIVE | HOLDS (reading) | COORD:9903,10095,10226,11666,10724-10725; `v3:468-470` |
| Q5c provenance written after end frame | LIVE | HOLDS | COORD:10670,10706-10710,10797-10799,10834-10836; `v3:300,509` |
| Q5c Step 1 checks the bytes it decides on | part of Q5 | HOLDS IN PART | `v3:507-508` |

All three LIVE objections hold. None is refuted. Two of the six claims were confirmed by a stub probe; the rest by reading, because the
code they concern is not built.

## Finding 1 · Governing references

All four documents exist and say what Beta says.

| Document | Beta's lines | Found at | What it says |
|---|---|---|---|
| `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md` | 73-79 | 73-79 | "Exception contract — non-fatal, three visible tiers" ... "All candidates retained on every failure path." |
| `docs/exchange/from_beta/X-STEP1-RESUME_R1_BETA_REVIEW.md` | 83-89 | 83-89 | Q5: "The before-COMPLETE guarantee is conditional on a successful write"; injected `ENOSPC`, Optuna recorded COMPLETE with the tail only in memory (`:87`); "Describe B107 as a forced pre-COMPLETE checkpoint **attempt**" (`:89`) |
| `docs/TODO_CONSOLIDATED.md` | 154, 333 | 154, 333 | `:154` lists the D6.1 contract as a governing record an earlier prior record omitted; `:333` is B107 (landed `70dedf8`) |
| `docs/CLAUDE_CODE_REPORT_DEFECT_A_TRANSPORT_RECOVERY.md` | 158-179, 320-324 | 156-179, 322-325 | §14: the budget "is **cumulative across the worker's life**, not per-episode" (`:169-171`); A6 explicit shutdown, signal and stop-defended rows are at `:322-325` (`:320-321` are A5) |

v3's prior record does not cite the D6.1 return or the Defect A report (`v3:40-50`; `/bin/grep` finds neither name in v3 or the R2
request). It names `X-STEP1-RESUME_R1` only as a keyword hit that "decides nothing new" (`v3:46`), not its Q5 passage. v3 quotes the
cumulative rule from FF, "not re-read" (`v3:449-450`). The operating design does cite the Defect A report for A6
(`docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:332`). Finding 1 HOLDS: v4's governing table should add these four.

## Appendix A · Probe Q1b (`probe_q1_dispatch.py`, sha256 `d831fcccf00c4cd9e7529b232e2bb863da96e7a57e8ff1c02cdbda84ea0aaa58`)

```python
"""s333a probe Q1b: does the real _dispatch_pending send a previously CLAIMED,
undispatched stripe on a socket that registration put into fs_by_worker,
with no eligibility / confirmation check? CPU-only stub, no sockets."""
import sys, types
sys.path.insert(0, sys.argv[1])
from miner.range_miner_coordinator import RangeMinerCoordinator, ST_CLAIMED

class FakeFS:
    def __init__(self, name, fail=False):
        self.name, self.fail, self.sent = name, fail, []
    def send_msg(self, m):
        if self.fail:
            raise OSError("broken pipe (stub)")
        self.sent.append(m)

class FakeLedger:
    def __init__(self, rows): self.rows = rows
    def all_stripes(self, run_id): return self.rows

stub = types.SimpleNamespace(
    ledger=FakeLedger([{"stripe_id": "R__st0_s0", "state": ST_CLAIMED,
                        "claimed_by": "w1", "current_attempt": 1,
                        "seed_start": 0, "seed_count": 10}]),
    build_stripe_assign_payload=lambda *a, **k: {"min_match_threshold": 0.25},
    record_assignment_threshold=lambda *a, **k: None,
    _constant_skip_delivery=None)
dp = RangeMinerCoordinator._dispatch_pending
args = lambda fsmap, disp: (stub, "R", "java_lcg", "constant", fsmap, disp,
                            "ds", "sha", 8, 1, 0, 0, [], 1, 0.25, 0.25)
dispatched = set()
old = FakeFS("old_socket", fail=True)
dp(*args({"w1": old}, dispatched))
print("pass1 old socket: sent", len(old.sent), "dispatched", sorted(dispatched))
# old socket dropped (_drop_conn pops fs_by_worker), worker re-registers:
# _serve_register sets fs_by_worker[w1] = new socket (COORD:11720). No ACK yet.
new = FakeFS("new_socket_unconfirmed")
dp(*args({"w1": new}, dispatched))
print("pass2 new socket: sent", len(new.sent),
      [(m.message_type, m.stripe_id, m.attempt) for m in new.sent],
      "dispatched", sorted(dispatched))
```

Output (sha256 `2d26cfb68037f3597b7709e8ac5655968182c0890b21f1ead2c919cc8418cddb`), run as `python3 probe_q1_dispatch.py <worktree>`:

```text
dispatch to w1 failed: broken pipe (stub)
pass1 old socket: sent 0 dispatched []
pass2 new socket: sent 1 [('stripe_assign', 'R__st0_s0', 1)] dispatched [('R__st0_s0', 'w1', 1)]
```

## Appendix B · Probe Q5a (`probe_q5_flush.py`, sha256 `2d41dfc24cb771139be6c581cd4eba038eead6f194c36440add3768371dbffbc`)

```python
"""s333a probe Q5a: does the real forced flush return normally when the
checkpoint cannot be written, leaving records pending? CPU-only, no files."""
import sys
sys.path.insert(0, sys.argv[1])
import window_optimizer_integration_final as wi
print("run context installed:", wi._active_flush_run_context() is not None, flush=True)
acc = {"bidirectional": [{"seed": 1}, {"seed": 2}]}
before = wi._flush_failure_count
r = wi._flush_npz_incremental(acc, label="chunk/trial-1", force=True)
print("flush returned normally:", True, "return value:", r, flush=True)
print("failure count delta:", wi._flush_failure_count - before, flush=True)
print("last error:", repr(wi._flush_last_error), flush=True)
print("_flush_pending_count after:", wi._flush_pending_count(acc), flush=True)
```

Output (sha256 `deddf320005501ea958fc05272c47212b8fa1309b3fbbf29622322cf9c4ed33c`):

```text
run context installed: False
[S172-D6.2-CHECKPOINT] ERROR: no run context is installed, so the canonical checkpoint cannot be written or verified (non-fatal to the trial; ALL 2 candidates retained in memory, NOTHING cleared). `_install_flush_run_context` must run at run start.
flush returned normally: True return value: None
failure count delta: 1
last error: RuntimeError('no D6.2 run context installed')
_flush_pending_count after: 2
```

## Limits

This is a design check. It makes no speed or hit-rate claim. GPU, rig, cancellation timing and real worker lifecycle behaviour are
UNAVAILABLE here. Q1a, Q3a, Q3b, Q5b and Q5c concern code that is not built; their verdicts are by reading v3 against the current code.
