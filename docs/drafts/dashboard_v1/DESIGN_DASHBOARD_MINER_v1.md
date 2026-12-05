# DESIGN — Web Dashboard RANGE-MINER Integration (Phase A)

**Author:** Claude Code (Team Alpha) · **Date:** 2026-08-10 · **Host:** VM101
**Brief:** `~/dashboard_work/CCODE_BRIEF_DASHBOARD_MINER_INTEGRATION_v1_0.md` (v1.0)
**Status:** Phase A investigation complete. **No repo file was read-modified, created or deleted.**
**Run state during investigation:** Gate-12 attempt 3 `distributed_config_t1_d606edbe` EXECUTING
(coordinator pid 30444, sampler pid 30397, watcher pid 30402). All access read-only.

---

## 0. The falsifiable question, answered

> *What is the minimal additive seam through which the dashboard can render miner run state, and
> what does each surface authoritatively provide?*

**Answer: the seam is one new route pair (`/miner` + `/api/miner`) reading ONE surface — the
SQLite miner ledger, opened `mode=ro` — plus an optional post-run log scrape.**

The investigation produced a result that **changes the shape of the design from what the brief
anticipated**, and it is stated first because everything downstream depends on it:

> **The WATCHER log is NOT a live surface.** It is block-buffered and, during the attempt-3 run,
> sat **byte-frozen at 14,432 bytes for 31+ minutes** while the run was demonstrably progressing.
> `[MINER-SESSION]` and `[S172-BP]` records therefore **cannot be rendered live** during a run.
> The ledger can, and was proven live by measured delta over the same interval.

Brief item 4 asks for "recent session events" on the live view. **That is not deliverable from the
log while a run is in flight**, and §4.4 proposes what to do instead rather than shipping a panel
that silently shows stale data.

---

## 1. Declared surfaces (VIR-6)

**Searched — code:** `web_dashboard.py` · `agents/watcher_agent.py` · `miner/range_miner_coordinator.py` ·
`miner/range_miner_worker.py` · `scripts/gate12_concurrency_sampler.py` · `progress_monitor.py` ·
`coordinator.py` · `persistent_worker_coordinator.py` · `agent_manifests/window_optimizer.json`.

**Searched — docs/ and governance trail (VIR-6 addendum):** `/bin/grep -rln -i dashboard docs/*.md`
(20+ hits enumerated) · `docs/TB_RULING*.md` and `docs/PROPOSAL*.md` grepped for `dashboard` ·
`docs/PROPOSAL_Unified_Agent_Context_Framework_v3_2_3.md` §"Dashboard Display" (:858) and
§"Part 3: Web Dashboard Integration" (:2022) read directly — the latest of that lineage per
skill §3 / catalog §6.3 ("read the last one only").

**Searched — live host:** running process table · `/proc/<pid>/fd` · `/proc/<pid>/environ` ·
`ss -ltnp` · live ledger via `file:…?mode=ro` · `/tmp/cluster_progress.json` · `logs/`.

**NOT searched / unavailable:**
- **Rig-side worker logs** (`/tmp/minerlogs/gpu*.log` on `.122`/`.156`/`.164`) — not consulted; a
  run is in flight and the brief scopes investigation to the coordinator side. Any claim about
  worker-local emission is therefore **[UNVERIFIED]**.
- **`docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md`** — appears in the dashboard grep hit list, not
  opened. It may carry design rationale for the GPU/worker display model. **Read before Phase B**
  (§0.4 standing rule: absence of a rationale in what I read is not absence of a rationale).
- **No TB ruling governing the dashboard was found.** The dashboard is operator convenience with
  no certifying authority; the only governance located is the framework proposal above, which
  documents `/features` as the additive-tab precedent. **This is a statement about what I found,
  not a claim that none exists.**

---

## 2. The dashboard as-built

### 2.1 Structure

Single-file Flask app, **2,259 lines**, no `templates/` directory — every page is a
`render_template_string` over a module-level string constant.

| fact | anchor |
|---|---|
| `app = Flask(__name__)` | `web_dashboard.py:62` |
| serves `0.0.0.0:5002`, `debug=False` | `web_dashboard.py:2259` |
| **not currently running** (`ss -ltnp` shows no :5002 listener; no `web_dashboard` process) | live check 2026-08-10 18:00 |

### 2.2 Route table (complete, 13 routes)

| route | handler | line | context source |
|---|---|---|---|
| `/` | `overview` | 1943 | `get_common_context()` |
| `/workers` | `workers` | 1951 | `get_common_context()` |
| `/stats` | `stats` | 1958 | `get_common_context()` |
| `/plots` | `plots` | 1965 | `get_common_context()` + Optuna study DBs |
| `/features` | `features` | 2033 | **file-existence probes, no common context** |
| `/settings` | `settings` | 2090 | `get_common_context()` |
| `/api/progress` | `api_progress` | 2097 | `read_progress()` |
| `/health` | `health` | 2105 | static |
| `/plot/<plot_type>` | `full_plot` | 2111 | Optuna |
| `/api/settings` (GET/POST) | `api_settings` | 2163 | settings file |
| `/api/settings/reset` (POST) | `api_settings_reset` | 2188 | settings file |
| `/api/clear-progress` (POST) | `api_clear_progress` | 2198 | progress file |
| `/api/export-history` | `api_export_history` | 2209 | history file |
| `/shutdown` (POST) | `shutdown` | 2225 | — |

### 2.3 The refresh model — **per-request, no server-side poller**

There is **no background thread, no scheduler, no cache**. Every page recomputes its context
inside the request. "Auto-refresh" is a **full-page browser reload**:

```
web_dashboard.py:601   {'<meta http-equiv="refresh" content="2">' if auto_refresh else ''}
```

`base_template(content, active_tab, auto_refresh=True)` (`:593`) defaults to **2-second full page
reloads**. `/plots` and `/features` opt out (`auto_refresh=False`).

**Design consequence:** a `/miner` tab that inherits the default would open a SQLite connection and
run two queries **every 2 seconds per open browser tab**. §4.5 sets this deliberately, not by
inheritance.

### 2.4 The nav bar — the exact additive seam

```
web_dashboard.py:620-629
  <div class="nav-tabs">
    Overview | Workers | Stats | Plots | Settings | 🎯 Features
  </div>
```

`/features` (`:628`) is the **documented precedent** for an additive tab
(`PROPOSAL_Unified_Agent_Context_Framework_v3_2_3.md:2022-2050`: "Route Added / Navigation Tab /
Auto-Detection … Handles missing files gracefully"). **One line at `:629` adds the tab; one route
function adds the page.** No existing route, template constant, or context key is touched.

### 2.5 ⚠ FINDING F-B — the existing live data path is already degenerate under a miner run

This is **not** a defect I am asked to fix, and I propose no fix. It is recorded because it
determines what "zero disturbance to existing routes" actually costs (nothing) and why the miner
tab is worth building.

`get_common_context()` (`:1358`) reads these keys from the progress file:

```
web_dashboard.py:1366   nodes           = state.get("nodes", {})
web_dashboard.py:1367   total_seeds     = state.get("total_seeds", 1)
web_dashboard.py:1368   seeds_completed = state.get("seeds_completed", 0)
```

The WATCHER writer emits **seven keys, and none of those three**:

```
agents/watcher_agent.py:2394-2403  _write_progress_atomic →
  {step, step_name, jobs_completed, total_jobs, elapsed_seconds, finished, timestamp}
agents/watcher_agent.py:2406       progress_file = "/tmp/cluster_progress.json"
```

The rich `nodes` schema belongs to the **PWC path** (`progress_monitor.py:133-140` consumes it;
producer side is `coordinator.py`, PWC-era). Under a range-miner WATCHER run nothing writes it.

**Measured live, 2026-08-10:**

```
/tmp/cluster_progress.json   158 bytes, mtime 17:28:40  (run start; 31 min stale at 18:00)
{"step":1,"step_name":"Window Optimizer","jobs_completed":0,"total_jobs":0,
 "elapsed_seconds":0.0,"finished":false,"timestamp":1786408120.89}
```

It is stale because the file is only rewritten when a `PROGRESS_PATTERNS` regex matches
(`agents/watcher_agent.py:2321-2331`: `[n/m]`, `Iteration n/m`, `Job n/m`) — the miner coordinator's
output stream matches none of them.

**So today, with attempt 3 mid-flight, the dashboard would render:** Workers `0`, GPUs `0`,
Seeds/sec `0`, Total Seeds `1`, Progress `0%`, and `/workers` → *"No worker data available"*.
Step name and "Running" are the only truthful cells.

**Two consequences for this design:**
1. The additive requirement is trivially satisfiable — there is no live miner data in the existing
   paths to disturb.
2. **The `/miner` tab is not a duplicate view.** It is the only surface that would show a
   range-miner run at all.

---

## 3. The surfaces, and what each authoritatively provides

### 3.1 The miner ledger — **the only live surface** (authoritative for stripe state)

**Path derivation (no hardcoding, rule #1).** Reuse the sampler's derivation verbatim:

```
scripts/gate12_concurrency_sampler.py:167-188   default_ledger_path()
  → agent_manifests/window_optimizer.json  default_params.staging_dir
  → os.path.join(staging, "miner_ledger.db")
```

Confirmed against the **production** join, which is what makes the derivation correct rather than
merely conventional:

```
miner/range_miner_coordinator.py:8252   db_path=os.path.join(base_dir, "miner_ledger.db")
miner/range_miner_coordinator.py:8121   db_path = os.path.join(base, "miner_ledger.db")
```

Live values measured 2026-08-10:

```
default_params.staging_dir = '/home/michael/miner_staging'    (top-level key: None; args_map: None)
⇒ ledger = /home/michael/miner_staging/miner_ledger.db        10,031,104 bytes, WAL mode
```

**⚠ The repo-root `miner_ledger.db` is STALE** — 98,304 bytes, mtime **2026-08-04**, and it holds
other runs' history (skill §2.31). The derivation above never reaches it. The dashboard must
**never** fall back to a CWD-relative path; a missing manifest key is `UNAVAILABLE`, not a guess.
Adopt the sampler's `FORBIDDEN_DB_NAMES` guard and `assert_is_ledger` shape
(`gate12_concurrency_sampler.py:108-113`, `:190-199`, `:246-254`).

**Live schema — 7 tables, richer than the brief's list.** `stripes` DDL confirmed field-by-field
against the brief; the brief's `…` conceals 8 further columns:

```sql
stripes(run_id, stripe_id, seed_start, seed_count, state, claimed_by,
        current_attempt, staging_generation, expected_substripes, lease_expires_at,
        phase, family_name, phase_degraded, stripe_complete_seen, substripes_done,
        survivors_total, elapsed_s, created_at,  PRIMARY KEY (run_id, stripe_id))
```

Also present and **useful to the design**: `shards`, `workers`, `reservations`, `trials`,
`preflight_plans`, `trial_context`. Indexes: `idx_stripe_state (run_id, state)`,
`idx_stripe_lease`, `idx_res_status`.

**State vocabulary is defined in production, read it — never restate it:**

```
miner/range_miner_coordinator.py:130-135
  ST_PENDING='pending' ST_CLAIMED='claimed' ST_STAGING='staging'
  ST_DONE='done' ST_FAILED='failed' ST_CANCELLED='cancelled'
```

**Occupancy semantics are governed and must not be re-derived.** The production authority is:

```
miner/range_miner_coordinator.py:2067-2082   MinerLedger.compute_busy_worker_ids(run_id)
  SELECT DISTINCT claimed_by FROM stripes WHERE run_id=? AND state='claimed' AND claimed_by IS NOT NULL
```

`staging` is **deliberately excluded** — post-F1, `StripeComplete` frees the compute slot while
shards stage asynchronously (skill §2.27, §2.28). A dashboard that counted `claimed + staging` as
"busy" would overstate occupancy — the exact pre-F1 sampler defect. **`pending` is a real backlog
state post-F1** and must be displayed as such.

**⚠ FINDING F-C — the `workers` table is NOT run-scoped.** Its DDL has **no `run_id` column**;
`worker_id` is the PRIMARY KEY and rows accumulate across runs. Live now: `25 | eligible`. That
number *happens* to equal attempt 3's frozen cohort, which is exactly what makes it dangerous.
**It cannot answer "eligible for THIS run" and must never be rendered as the frozen-cohort count.**
The frozen cohort lives in the execution set, not the ledger (skill §2.12b). The dashboard renders
`workers` as a **global registry**, explicitly labelled, or not at all.

**Liveness — PROVEN by measured delta, not assumed** (this is the VIR-1 evidence that the ledger is
a live surface):

| clock | phase-3 stripe census (`run_id=…d606edbe`) |
|---|---|
| 17:59:40 | `claimed 13 · staging 14 · pending 3 · done 2` |
| 18:00:42 | `claimed 6 · staging 23 · pending 0 · done 3` |

A `mode=ro` reader sees committed WAL transactions immediately. **Over the same 62 seconds the
WATCHER log did not gain one byte.**

### 3.2 Current-run determination — traced, not guessed (brief item 2)

`run_id` is constructed **per trial** in the coordinator:

```
miner/range_miner_coordinator.py:8255-8257
  stem = os.path.splitext(os.path.basename(str(coordinator_cfg)))[0] or "trial"
  run_id = f"{stem}_t{trial_number}_{uuid.uuid4().hex[:8]}"       # Defect 6: UNIQUE per trial
```

→ `distributed_config_t1_d606edbe`. It is **random per trial**, so it cannot be predicted or
reconstructed by any consumer; it must be **read** from the ledger.

**The sampler's method does not transfer.** `discover_run_id` (`:255-273`) latches
`created_at >= sampler_start` — deliberately, so the sampler proves it was armed before the first
stripe existed. **A long-lived dashboard has no such start epoch** and must not borrow that query.

**Live census showing why an unscoped read is wrong** — three runs share the ledger:

```
distributed_config_t1_d606edbe   96 stripes   (attempt 3, running)
distributed_config_t1_abc63f71   96 stripes   (attempt 2, aborted worker_admission_timeout)
distributed_config_t1_689f3cd9   64 stripes   (attempt 1, aborted)
```

An unscoped `COUNT(*) FROM stripes` returns **256** and is meaningless.

**Proposed determination — the `trials` table, ordered, with staleness reported separately:**

```sql
SELECT run_id, trial_number, state, created_at, finalized_at,
       terminal_class, terminal_reason
  FROM trials ORDER BY created_at DESC LIMIT 1;
```

Live: `distributed_config_t1_d606edbe | 1 | running | 1786408123.68 | (null) | (null)`.

**⚠ `state='running'` is NOT proof of liveness.** Per skill §2.24, if the coordinator dies mid-trial
the run is *interrupted, not resumable* — and the row stays `running` forever. The dashboard must
therefore report **two independent facts** and never collapse them:

- `trials.state` — the durable trial state as recorded;
- **freshness** — `now − MAX(created_at)` over that run's `stripes`/`shards`, rendered as an age.

A run whose newest row is an hour old is displayed as `state=running (STALE 1h)`, never as "live".
The dashboard **asserts no liveness verdict** — it shows the two measurements and lets the operator
read them. (Attempt 2's failure mode is precisely a run that looked alive and was not.)

**Run header metadata — available and worth rendering**, from two more tables:

```
preflight_plans:  total_seeds 2147483648 · miner_stripe_size 67108864 · macro_stripe_count 32
                  stages_json [["java_lcg",1],["java_lcg_reverse",2],
                               ["java_lcg_hybrid",3],["java_lcg_hybrid_reverse",4]]
                  required_files 6528 · high_water_mode derived · resolved_files 6528 · admitted 1
trial_context:    window_size 22 · offset_val 0 · sessions ["evening"] · skip 7..229
                  prng_base java_lcg · fwd/rev threshold 0.47/0.47 · dataset_sha256 5136481…
```

`stages_json` is the **authoritative family→phase mapping** — the dashboard must read it rather
than hardcode "phase 3 = hybrid forward". Note `stripes.phase` is **1-based** (live values 1, 2, 3).

### 3.3 ⚠ FINDING F-A — the event log surfaces are NOT live

**Where the records are emitted:**

| record | anchor | level |
|---|---|---|
| `[MINER-SESSION] WORKER_DISCONNECTED {json}` | `miner/range_miner_coordinator.py:7432-7441` | WARNING |
| `[MINER-SESSION] WORKER_REGISTERED\|WORKER_RECONNECTED {json}` | `miner/range_miner_coordinator.py:7521-7530` | WARNING |
| `[MINER-SESSION] {kind} {json}` (worker-side) | `miner/range_miner_worker.py:1389` | WARNING |
| `[S172-BP] summary run=… (13 fields)` | `miner/range_miner_coordinator.py:4859-4880` | INFO |

The payload is `json.dumps(..., sort_keys=True)` on one line — **genuinely grep-stable and
machine-parseable**. Confirmed live in the attempt-3 log, e.g.:

```
2026-08-10 17:29:15,706 - range_miner_coordinator - WARNING - [MINER-SESSION] WORKER_REGISTERED
{"eligible_count_after_register": 11, "event": "WORKER_REGISTERED", "obs_status": "OBSERVED",
 "quarantined": false, "registration_generation": 1, "worker_id": "rrig6600b:gpu1"}
```

**Where they land — and why that breaks live rendering:**

```
miner/range_miner_coordinator.py:47   logger = logging.getLogger("range_miner_coordinator")
                                      → NO FileHandler anywhere in the module
/proc/30444/fd/1,2  → pipe:[191597]           (coordinator writes to a PIPE)
/proc/30402/fd/1,2  → logs/gate12_20260810_172831.log   (WATCHER owns the file)
```

WATCHER captures the pipe and re-emits line-by-line — that part is fine:

```
agents/watcher_agent.py:2301-2306  Popen(stdout=PIPE, stderr=STDOUT, bufsize=1, env PYTHONUNBUFFERED=1)
agents/watcher_agent.py:2354       output = process.stdout.readline()
agents/watcher_agent.py:2359       print(line)   # Stream to terminal
```

**But WATCHER's own stdout is block-buffered.** `PYTHONUNBUFFERED=1` is set on the **child's** env
(`:2296`), not WATCHER's. Verified on the live process:

```
/proc/30402/cmdline  → python3 agents/watcher_agent.py …      (no -u)
/proc/30402/environ  → PYTHONUNBUFFERED absent
```

**Measured consequence:**

```
logs/gate12_20260810_172831.log   14,432 bytes   mtime 17:29:18
… still 14,432 bytes at 18:00:42  (31 min later, run progressing, 96 stripe rows written)
```

The log contains **11 registration events** — it stops mid-handshake, at worker 11 of 25 — because
the remaining output is sitting in WATCHER's userspace buffer. It will flush when the buffer fills
or the process exits.

**Therefore:**
- `[MINER-SESSION]` events are a **post-run** surface. A live "recent session events" panel would
  show a frozen, arbitrarily-truncated prefix — a silent lie of exactly the class VIR-5 forbids.
- `[S172-BP] summary` is **doubly** post-run: it is emitted **once, at trial-terminal**, for every
  terminal state (`miner/range_miner_coordinator.py:7135-7138`, inside trial finalization). The
  in-process `staging_backpressure_metrics()` (`:4808`) is not reachable out-of-process, and the
  metrics are returned on the result dict — not written to any file the dashboard can read.

This is an **observation about the launch invocation**, not a defect claim against WATCHER, and I
propose no change to it: the launch idiom is governed (skill §8, `> log 2>&1`) and **attempt 3 is
mid-flight**. Phase B works within it.

---

## 4. Proposed design

### 4.1 Shape — one module, two routes, zero edits to existing paths

```
web_dashboard.py
  + import miner_ledger_view            (new module, read-only, no coordinator import)
  + one nav-tab line at :629
  + @app.route('/miner')      def miner()      → base_template(MINER_CONTENT, "miner", auto_refresh=False)
  + @app.route('/api/miner')  def api_miner()  → jsonify(miner_ledger_view.snapshot())
  + MINER_CONTENT template constant
```

**Nothing else is touched.** `get_common_context()`, `read_progress()`, `base_template`'s signature,
every existing route, template and API response stay byte-identical. `/miner` does **not** call
`get_common_context()` — it has no use for the PWC-shaped context, and staying out of it guarantees
the existing paths cannot regress. (`/features` already establishes this precedent, `:2033`.)

**Put the ledger logic in a NEW module, not in `web_dashboard.py`.** It keeps the seam auditable,
lets Phase B unit-test the reader without a Flask app, and keeps the 2,259-line file's diff to
~4 lines plus one template constant.

**No coordinator import.** `miner/range_miner_coordinator.py` is ~8,000 lines and constructing
`MinerLedger` opens a read-write connection and can run `CREATE TABLE IF NOT EXISTS`
(`:1098` context). The dashboard **re-implements the two SELECTs against the frozen state
vocabulary** and cites `:2067` as the authority it mirrors — the same choice the certified sampler
made (`gate12_concurrency_sampler.py:284-300`).

> **Judgement call flagged for review.** Mirroring beats importing here *because* the import has
> side effects, but it does duplicate a query. The mitigation is a comment naming `:2067` as the
> authority and a Phase-B gate asserting the dashboard's census equals `compute_busy_worker_ids`
> semantics on a fixture. If Michael or Beta prefers a shared read-only helper extracted from the
> coordinator, that is the structurally stronger option (owner rule, skill §7) — but it **touches a
> production file** and is out of this brief's additive scope.

### 4.2 `/api/miner` response contract

```jsonc
{
  "obs_status": "OBSERVED",              // OBSERVED | UNAVAILABLE   (never a silent empty table)
  "obs_reason": null,                    // populated iff UNAVAILABLE
  "ledger_path": "/home/michael/miner_staging/miner_ledger.db",
  "ledger_source": "manifest:default_params.staging_dir",   // provenance, never a guessed path
  "sampled_at": 1786410042.1,

  "run": {
    "run_id": "distributed_config_t1_d606edbe",
    "trial_number": 1,
    "state": "running",                  // trials.state — DURABLE, not a liveness claim
    "freshness_s": 3.4,                  // now − MAX(created_at) over this run's rows
    "freshness_status": "FRESH",         // FRESH | STALE | UNOBSERVED  (threshold in config)
    "created_at": 1786408123.68,
    "finalized_at": null,
    "terminal_class": null, "terminal_reason": null
  },

  "plan": {                              // preflight_plans — null if no row
    "total_seeds": 2147483648, "miner_stripe_size": 67108864, "macro_stripe_count": 32,
    "stages": [["java_lcg",1],["java_lcg_reverse",2],
               ["java_lcg_hybrid",3],["java_lcg_hybrid_reverse",4]],
    "required_files": 6528, "high_water_mode": "derived", "resolved_files": 6528, "admitted": 1
  },

  // Values below are a REAL measured sample of attempt 3 at 18:02:05, not illustrative
  "census": {                            // per (phase, state); zero-filled ONLY for states the plan implies
    "by_phase": [
      {"phase":1,"family":"java_lcg","pending":0,"claimed":0,"staging":0,
       "done":32,"failed":0,"cancelled":0,"survivors_total":0},
      {"phase":2,"family":"java_lcg_reverse","pending":0,"claimed":0,"staging":0,
       "done":32,"failed":0,"cancelled":0,"survivors_total":0},
      {"phase":3,"family":"java_lcg_hybrid","pending":0,"claimed":2,"staging":24,
       "done":6,"failed":0,"cancelled":0,"survivors_total":721}
    ],
    "totals": {"pending":0,"claimed":2,"staging":24,"done":70,"failed":0,"cancelled":0}
  },

  "occupancy": {                         // mirrors compute_busy_worker_ids — 'claimed' ONLY
    "compute_active": 2,
    "active_worker_ids": ["rrig6600:gpu2","rrig6600b:gpu5"],   // shape only; identities not sampled
    "queued_pending": 0
  },

  "workers_registry": {                  // GLOBAL registry — NOT run-scoped (F-C). Labelled as such.
    "scope": "GLOBAL_NOT_RUN_SCOPED",
    "by_status": {"eligible": 25}
  },

  "session_events": {                    // F-A: post-run only, and it says so
    "obs_status": "UNAVAILABLE",
    "obs_reason": "coordinator log is block-buffered; not a live surface while the run is in flight",
    "events": []
  },
  "staging_backpressure": {              // trial-terminal only (coordinator:7138)
    "obs_status": "UNAVAILABLE",
    "obs_reason": "[S172-BP] summary is emitted once at trial-terminal",
    "metrics": null
  }
}
```

**`UNOBSERVED`/`UNAVAILABLE` is never `0`.** Every numeric field is `null` when its read did not
happen — the Beta R2 rule the sampler was corrected into (`gate12_concurrency_sampler.py:315-330`,
skill §2.28). A locked ledger renders "could not read", never "nothing is running".

### 4.3 Rendering

Run header (run_id, state + freshness badge, plan geometry) · a **per-phase stripe table** with the
six states as columns · an occupancy tile (`compute_active` / `queued_pending`, with the
`staging≠busy` rule stated in the panel so an operator does not mis-read it) · the global worker
registry in a visually separated, explicitly labelled block · two `UNAVAILABLE` cards for session
events and BP metrics that **name why**.

### 4.4 Session events — what to do instead (brief item 4, revised)

The brief asks for "recent session events". Since the live log is unreadable (F-A), Phase B ships
the honest version:

- **During a run:** the panel renders `UNAVAILABLE` with the buffering reason. It does **not** show
  a stale prefix.
- **After a run:** an explicit **"Load session events"** control parses the run's log file for
  `[MINER-SESSION]` / `[S172-BP] summary` lines (one-line JSON, grep-stable per §3.3) and renders
  them, stamped with the log file's mtime so the operator sees what vintage they are looking at.
- **Log-file discovery is operator-supplied or derived from an explicit config key — never
  guessed.** `logs/gate12_*.log` is a launch-time naming convention, not a contract; nothing in the
  coordinator or WATCHER declares it.

> **A cheaper, better fix exists and is NOT proposed here:** launching WATCHER with `python3 -u`
> would make the log a live surface and this whole limitation disappears. That is a **launch-idiom
> change** touching governed procedure (skill §8) during an in-flight certified attempt. Recorded
> for Michael/Beta as a separate decision; **out of scope for this brief.**

### 4.5 Configuration — no hardcoding (rule #1)

| knob | source | default |
|---|---|---|
| ledger path | `agent_manifests/window_optimizer.json` → `default_params.staging_dir` + `"miner_ledger.db"` | derived; `UNAVAILABLE` if the key is absent — **never a guessed path** |
| poll interval | `DEFAULT_SETTINGS` / `/api/settings` (existing mechanism, `web_dashboard.py:67-88`) | **10 s**, not the 2 s page default |
| staleness threshold | same settings file | 120 s |
| sqlite timeout | module constant, mirrors sampler | 5.0 s (`gate12_concurrency_sampler.py:203`) |

**Refresh:** `/miner` uses `auto_refresh=False` and a small `fetch('/api/miner')` on an interval, so
the page does not full-reload and the poll rate is decoupled from the 2 s default (§2.3). At 10 s
that is ~2 short read transactions per interval — negligible beside the sampler's own 2 s cadence
already running against the same WAL.

### 4.6 Connection discipline (non-negotiable, mirrors the certified sampler)

```python
sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)   # :203
conn.isolation_level = None                                       # :208-212
with read_snapshot(conn):   # BEGIN DEFERRED … COMMIT             # :215-244
    ...both SELECTs...
```

**`read_snapshot` is required, not tidy.** A census and an occupancy set read in autocommit are two
independent read transactions; a stripe transitioning between them yields a panel whose halves
describe different instants — and the interesting window is exactly when transitions occur
(`gate12_concurrency_sampler.py:217-243`). `BEGIN IMMEDIATE` is unavailable on `mode=ro`.
Connections are **short-lived, opened and closed per request** — never held across requests, never
a transaction left open.

### 4.7 Explicit non-goals (restating the brief, plus what investigation added)

- **No writes anywhere.** No table creation, no `PRAGMA` change, no file written outside the
  dashboard's existing settings/history files (which `/miner` does not touch).
- **No coordinator import** — see §4.1.
- **No changes to existing routes, templates, context builders, or the progress-file contract.**
  F-B is recorded, **not fixed**, in this brief.
- **No sampler replacement.** The TSV + verdict remain the **certification evidence**; the dashboard
  is operator convenience with **zero certifying authority**. Nothing rendered here may be cited in
  a Gate-12 or soak evidence package. This is stated in the page footer, not only in this document.
- **No liveness verdict.** The dashboard reports `trials.state` and freshness; it never concludes
  "the run is healthy".
- **No PWC/ZMQ change.** Both remain flag-selectable oracles; their data paths are untouched.

---

## 5. Verification plan (VIR-1/2/3/5)

| control | method | pass criterion |
|---|---|---|
| **Execution proof (VIR-1)** | `/api/miner` census vs an independent `sqlite3` CLI query at the same moment | per-`(phase,state)` counts equal; a differing count fails the gate |
| **Clean control (VIR-2)** | point the reader at a valid ledger holding a **completed** run | terminal counts render, `state` + `terminal_class` shown, no `UNAVAILABLE` |
| **Fault injection — absent** | ledger path does not exist | `obs_status=UNAVAILABLE` with reason; **HTTP 200** with the marker, never a 500 or an empty table |
| **Fault injection — not a ledger** | point at a SQLite file with no `stripes` table | `UNAVAILABLE`, mirroring `assert_is_ledger` (`:246-254`) |
| **Fault injection — locked/unreadable** | `chmod 000` a **copy** in a scratch dir | `UNAVAILABLE`, **every numeric field `null`, none `0`** |
| **Fault injection — forbidden name** | path basename in `FORBIDDEN_DB_NAMES` | refused before `connect()` |
| **Read-only proof** (brief item 5) | in-test, on the live connection, attempt `CREATE TABLE _probe(x)` | raises `sqlite3.OperationalError` — *"attempt to write a readonly database"*. **This is the proof; ledger mtime is not evidence** (a mode=ro reader cannot change it, so an unchanged mtime proves nothing) |
| **Detector independence (VIR-2)** | the mutation: force the census query to `state IN ('claimed','staging')` | the occupancy gate must **red** — proves it measures the F1 rule and is not vacuous |
| **UNOBSERVED ≠ 0 (VIR-5)** | assert every `LEDGER_FIELDS` analogue is `null` in the locked-db case | no field is `0` |
| **Multi-run scoping** | fixture ledger with 3 runs (mirrors live: 256 stripes across 3 runs) | totals equal the newest run's 96, never 256 |
| **Existing routes unaffected** | `GET /`, `/workers`, `/stats`, `/settings`, `/api/progress`, `/health` before and after the diff | byte-identical responses for identical inputs |
| **No repo-tree write** | `git status --porcelain` before/after a dashboard session | **unchanged** — also keeps Gate 22 clean (skill §7, memory: Gate-22 untracked-`.py` sensitivity) |

**Phase-B smoke test runs against the finished attempt-3 ledger** — real data, terminal run, zero
risk to a live certified attempt, as the brief directs.

**⚠ Phase-B gates must not be committed as stray untracked `.py` files while a Gate-22-sensitive
suite may run** — the phase-4 coexistence gate builds `changed_py` from `git status --porcelain`
and reds on any untracked `.py` (skill §7; Beta **rejected** widening the allowlist, §2.33). Commit
them with the change or hold them outside the tree.

---

## 6. Open items and `[UNVERIFIED]` markers

1. **`docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md` not read** — appears in the dashboard grep hit
   list. **Read before Phase B**; it may carry the rationale for the `nodes`/GPU display model and
   therefore bear on F-B. *(§0.4: absence of a rationale in what I read is not absence of one.)*
2. **Worker-side `[MINER-SESSION]` emission (`range_miner_worker.py:1389`) — [UNVERIFIED] as a
   dashboard surface.** Worker logs live on the CTs at `/tmp/minerlogs/gpu*.log`; not examined this
   session. If they are line-buffered they could be a live surface, but they are **remote**, and
   SSH-per-poll from a Flask request is a design I am not proposing.
3. **F-B (progress-file schema mismatch) is recorded, not diagnosed and not fixed.** Whether the
   miner path *should* populate `nodes`/`seeds_completed` is a separate question with a real
   producer/consumer trace behind it. **Not in this brief's scope.** No claim is made that it is a
   defect.
4. **`python3 -u` for the WATCHER launch** — would make the log live and delete the §4.4
   limitation. Governance-adjacent (skill §8 launch idiom); **for Michael/Beta, not for Phase B.**
5. **Whether an operator-visible run view needs Beta review at all.** My reading: no — it is
   read-only, non-certifying, imports no production module, and touches no governed artifact. But
   the brief says *"Beta review if any production-adjacent seam turns out to be touched."*
   **The `mirror-vs-import` decision in §4.1 is the one place that could become production-adjacent**
   (if the shared-helper option is preferred). **Michael's call before Phase B.**

---

## 7. Compliance record

**Mid-run constraint — honoured.**
- **Zero writes inside `~/distributed_prng_analysis`.** `git status --porcelain` at session start
  and after investigation is unchanged: `?? miner_ledger.db-shm`, `?? miner_ledger.db-wal`,
  `?? optimal_window_config.json.stale_1786149572` — all three pre-existing.
- Coordinator, workers, sampler (30397), watcher (30402), the concurrency TSV and every
  `logs/gate12_*` file were **read only**.
- Every ledger access used `file:/home/michael/miner_staging/miner_ledger.db?mode=ro` via
  short-lived `sqlite3` CLI invocations. No transaction held open. The stale repo-root ledger was
  **stat'd, never opened**.
- All output written to `~/dashboard_work/`.

```
Verification-integrity controls (VIR-1…6):
- execution proof:      live process table, /proc/<pid>/fd + /proc/<pid>/environ, ss -ltnp,
                        two time-separated ledger samples with a measured delta, stat mtimes
- clean control:        ledger reads succeeded and returned changing data (17:59:40 vs 18:00:42)
- fault-injection:      NOT PERFORMED in Phase A (read-only investigation; a running certified
                        attempt is not a fault-injection target). Specified in §5 for Phase B.
- completion sentinel:  every claim in §§2-3 carries a file:line or a timestamped measurement
- unavailable-observer: F-A and F-C state what CANNOT be observed rather than reporting a zero;
                        the design carries the same rule into the API contract
- audit claim scope:    the dashboard's as-built data model, the miner ledger, and the coordinator
                        event-log surfaces on VM101 — NOT the rigs, NOT the worker-local logs
- searched surfaces:    §1 (code, docs/ + governance trail, live host)
- unavailable surfaces: §1 (rig worker logs, CHAPTER_9, any TB ruling not surfaced by the greps)
- governance trail searched: docs/TB_RULING*.md, docs/PROPOSAL*.md grepped for "dashboard";
                        PROPOSAL_Unified_Agent_Context_Framework_v3_2_3 §858/§2022 read
- chapters searched:    CHAPTER_* grepped for "dashboard"; CHAPTER_9 identified, NOT read (§6.1)
```

**Phase B is NOT started and no repo file will be touched until Michael declares attempt 3 terminal
and evidence gathered.**
