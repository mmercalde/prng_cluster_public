# CLAUDE CODE REPORT — PWC BACKUP, STEP 1 (PWC's own files only, before Run 4)

## Prior record

**Searches run** (worktree `/home/michael/tfm_worktrees/pwc-step1` at `976a6db`, 2026-11-14;
`/bin/grep`, because the shell `grep` skips `*.json`). The Stage A governance search
(`docs/CLAUDE_CODE_REPORT_PWC_BACKUP_STAGE_A.md`, "Prior record") is carried by reference. The
Stage A report was read in full this session. These searches were added for what this step raises:

```
S="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*.md docs/TB_RULING_REQUEST_*.md docs/PROPOSAL_*.md
   docs/CHAPTER_*.md docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md"
/bin/grep -lIiE "PWC_HOST|PWC_PORT"                                   $S ; /bin/grep -rlIiE ... docs/exchange/
/bin/grep -lIiE "pwc_parity|PWC parity|parity pin.{0,40}PWC|PWC.{0,40}parity"   (same scope)
/bin/grep -lIiE "stable envelope|STABLE_ENVELOPE|pool 6.{0,30}50"                (same scope)
/bin/grep -lIiE "pwc_protocol"                                                   (same scope)
/bin/grep -lIiE "reset_for_new_trial|session-scoped PWC|Phase B"                 (same scope)
/bin/grep -lIiE "failed_chunks|completion accounting"                            (same scope)
/bin/grep -rln "reset_for_new_trial|verify_pool_ready|_check_slot_clean" --include=*.py .
/bin/grep -rnE "192\.168\.3\.177|coordinator[-_]host|--coordinator" scripts/launch_fleet_manual.sh gate12_launch.sh ...
```

Hits were read, not counted. `PWC_HOST|PWC_PORT`, the parity pin and the envelope: **no hit**
in any governing document. `pwc_protocol`: only the catalog (`:485-486`, unrelated fixes) and
v1.4.4. `failed_chunks`: only Beta's R1 Q1 (`docs/exchange/from_beta/X-STEP1-SEARCH-CODE_R1_BETA_REVIEW.md`)
and an unrelated LLM proposal. Lifecycle: `docs/PROPOSAL_PWC_LIFECYCLE_FIX_S156_v2_0.md` (read
`:128-350` this session). No `*.py` implements its Phase B or C.

**Documents that already decide, authorise, schedule or record the subject:**

| Document | What it settles |
|---|---|
| `docs/CLAUDE_CODE_INSTRUCTIONS_PWC_BACKUP_STEP1_20261114.md` | This work, S1–S8, the tests, this report, the review |
| `docs/CLAUDE_CODE_REPORT_PWC_BACKUP_STAGE_A.md` P1, P3, P4, P5 | The gaps (P3), the envelope source (P4), the risk split (P5), the ruling status (P1) |
| `docs/ROCm_Saturation_Report_S172.md:15-35` | The envelope rows S5 encodes |
| `docs/SESSION_CHANGELOG_20260425_S170.md:210-227` | The silent-downgrade class S4 targets (PARITY-1, PARITY-2) |
| `docs/exchange/from_beta/X-STEP1-SEARCH-CODE_R1_BETA_REVIEW.md` Q1; `..._R2_BETA_REVIEW.md` | PWC carries no completion accounting to the trial, and earns no credit. Credit is **not** changed here |
| `docs/CLAUDE_CODE_INSTRUCTIONS_MINER_SEED_START_20261114.md` R2, R5 | The `[0, 2³²)` interval rule; the owner-decided PWC/ZMQ non-zero-start refusal, built by another session in `window_optimizer.py`. Not touched |
| `docs/PROPOSAL_PWC_LIFECYCLE_FIX_S156_v2_0.md` Phase B/C (Beta: APPROVED WITH MODIFICATIONS, 2026-03-25) | The per-run PWC fleet is already designed and approved, with its owner placed in the integration layer (`:132-134`). Never implemented |
| `docs/TFM_PROJECT_FACTS_SKILL.md` §2.50 `:2529-2541` | "Any change that raises per-trial launch count is a change to this constraint" |
| `scripts/launch_fleet_manual.sh:147`, `:171`; `gate12_launch.sh:263` | The miner takes the coordinator address as a required operator argument with no default; Run 4's launcher passes `192.168.3.177` |

**Labels for what this report raises:**

| Item | Label |
|---|---|
| S1–S8 as built | ALREADY RECORDED (the brief; Stage A P3 gaps 1, 2, 3/5b, 6a, 6b, 6c, 6f) |
| **The rig worker reads its dial target only from `PWC_HOST`/`PWC_PORT`, and the launch script exported neither.** The `--host 192.168.3.127` argument Stage A cites at `:756` was never read; the effective target was the worker's own fallback `.127:5600`, **and the rigs ignored the coordinator's port** | **NEW** (corrects Stage A 6a, which located the defect in the argument) |
| **`window_optimizer_integration_final.py:58` imports `persistent_worker_coordinator` at module scope** (catching `ImportError` only), so the PWC file is *loaded*, though not executed, in every Step-1 process, including Run 4 | **NEW.** Stage A P5 says only that the miner does not import it |
| The envelope's small chunks raise the number of chunks, and so job dispatches and kernel launches, per trial | NEW as a juxtaposition. §2.50 is ALREADY RECORDED |
| S7 edits `persistent/pwc_protocol.py`, which two committed tripwires freeze by `git status` | NEW as a conflict. The brief orders S7. **CHANGES** what those gates assert (§5) — owner |
| Making a PWC result count | **CHANGES A RULING** (Beta 2026-07-31; Beta X-STEP1-SEARCH-CODE R1 Q1 / R2). **Not done.** Owner, after Run 4 |

**Not searched:** VM101's live state outside the two directories checked in §4; what is
deployed on the rigs (no SSH, by rule); ser8; the private repository; the project PDFs.

---

**Base commit:** `976a6dba60685925e8c3f82475be9d29a0cff0ba`. **Worktree:**
`/home/michael/tfm_worktrees/pwc-step1`, detached. **Nothing committed, pushed, branched or
tagged.** No fleet, GPU, SSH to any rig, or engine run. Every run was CPU-only
(`CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1`).

**Yardstick.** TFM is judged by prediction-pool hit rate against `k/1000` on unseen draws. This
step judges nothing about PWC's predictive value. It makes PWC's output *accountable*: every
pass says whether it covered its interval, at the threshold it was asked for. That is what a
later step needs before PWC output could feed Steps 2–6 the way the miner's does.

## For the owner, in plain words

**Owner decisions, 2026-11-14 (after Beta R1):**
- Round 1 stands; the boundary violation is recorded in §10.
- Beta's suggestions and both findings are applied (§3, §5, §10).
- Round 2 waits until RANGE-MINER's review (`X-MINER-START_R1_BETA_REVIEW.md`) exists and no
  relay is running.
- **No fleet test. This PWC code is landed after Run 4, not before.**

**What PWC can do now that it could not do before**

1. **Say whether a pass finished.** Every pass reports chunks planned, dispatched,
   completed, failed, timed out, never dispatched and missing. It also reports the intervals it
   really covered. A pass with any gap is marked incomplete. Before, a failed chunk was logged
   and the pass came back looking whole. The trial result carries this per phase and direction,
   plus `pwc_trial_complete`.
2. **Start anywhere in `[0, 2³²)`.** `seed_start` partitions `[seed_start, seed_start + n)`.
   At 0 the jobs are byte-identical to today's, which is tested against `HEAD`.
3. **Reach the coordinator from VM101.** The rig workers now dial the address you give
   (`pwc_coordinator_address`, no default) and the coordinator's real port. Before, they
   always dialled `192.168.3.127:5600`, the frozen bare-metal Zeus.
4. **Refuse what the record says crashes.** A run with more workers per rig or bigger chunks
   than the recorded stable points (6 at ≤50K, 8 at ≤25K) refuses before any worker is
   spawned, naming both numbers.
5. **Refuse a wrong threshold.** On the TCP route the worker echoes the threshold it used. A
   constant pass where the request, the job and the worker disagree refuses.
6. **Refuse silent defaults.** An unset or misspelt transport, a missing config file, or missing
   sessions/skip bounds now refuse. They used to become legacy SSH, an empty fleet, or "both
   sessions / skip 0–147".
7. **Have its rig bytes checked.** `scripts/pwc_parity_gate.py` compares the 13 files the TCP
   rig worker runs (4 for the SSH route) against each rig. Every failure is REFUSE.

**What it still cannot do**

- **Earn credit or publish.** The Step-1 credit gate still refuses PWC. That needs your ruling
  (two Beta rulings change) and an integration-file edit after Run 4.
- **Run hybrid.** The quarantine is unchanged and still raises.
- **Be launched through `window_optimizer.py` / WATCHER.** The caller does not pass the new
  dial address, and the manifest's pool 8 / 2,000,000 cap lies outside the envelope, so a PWC
  run through the pipeline **now refuses at startup** (before: it would have dialled `.127`).
  Step 2 items 2–3 fix this. Any real PWC test before then would call `run_trial_persistent`
  directly (§9), and none is to be run: the owner has ruled no fleet test, with landing after
  Run 4.
- **Prove the threshold on the SSH route.** `sieve_gpu_worker.py` does not echo it, so
  those passes are recorded "unverified", not refused (step 2 item 6).
- **Keep its fleet alive between trials.** Unchanged (design note, §7).

### The step 2 list (ordered so it can be briefed directly)

Every item needs a file outside this step's allowed list.

| # | File : lines | Change | Why |
|---|---|---|---|
| 1 | **No edit needed to land.** `tests/test_s172_phase4_coordinator.py` gate 22 (`:1626-1629`, `:2417-2423`) and `tests/test_s172_threshold_propagation.py` G-MINER-UNCHANGED (`:544-551`) | **Record the two reds now; re-run both on your committed, clean tree.** Do **not** widen gate 22's allowlist and do not remove the protocol freeze: `docs/TB_RULING_FIELD6_IMPLEMENTATION.md` §4 (`:112-120`, "Do not widen Gate 22's allowlist") and `docs/TB_RULING_RUN4_ROUTING_PATCH_REVIEW_R2_APPROVED.md:145-151` ("rerun any commit-sensitive clean-tree/Gate-22 check without widening allowlists"). Registering this step's **new** files (`scripts/pwc_parity_gate.py`, `tests/test_pwc_backup_step1.py`) is permitted but optional under the D1.1 standing rule (`docs/SESSION_CHANGELOG_20260723_PHASE5_D1_1.md:59-63`); exempting the modified existing files is not that rule. S7 needs no further permission: the brief orders that one line (`:81`). G-MINER-UNCHANGED will still be red on the clean tree for its separate, pre-existing D6 reason (§1). Source: Beta X-PWC-BACKUP R1 Finding 1 | Both predicates read dirty paths, so the reds are commit-state transitional evidence, not defects |
| 2 | `window_optimizer_integration_final.py:1865-1883` (the PWC call) | Pass `seed_start=seed_start` (in scope at `:1650`) and `pwc_coordinator_address=getattr(coordinator, 'pwc_coordinator_address', None)`, **with no default value** | Without the address every PWC-TCP run refuses at startup. Without the start every PWC run sweeps from 0. Owner R5 (another session) refuses a non-zero start for PWC; once this lands, whether R5 stays is your call |
| 3 | `window_optimizer.py` Bayesian path `:852-863` **and** `run_with_config` `:1296-1303` (both, the S170 parity rule); the args plumbing `:1910-1914`, `:2028-2032`; `agent_manifests/window_optimizer.json:262-270`; WATCHER's pass-through | A `--pwc-coordinator-address` setting with no default, mirroring the miner's required `<coordinator_host>` (`scripts/launch_fleet_manual.sh:147`, `:171`). On VM101 its value is `192.168.3.177` (CLAUDE.md §3), still DHCP, so check it live before a run. Also PWC-only sizing keys (e.g. `pwc_worker_pool_size`, `pwc_seed_cap_amd`) read only in the PWC branch, because `worker_pool_size`/`seed_cap_amd` are also read by the miner (`window_optimizer_integration_final.py:1733-1735`; Stage A P5). The getattr defaults at `:1876-1881` (8, 5M, 2M, 'tcp', '0.0.0.0', 5600) are the S170-PARITY-2 shape and should be explicit reads | No committed file holds the coordinator's own LAN address (`rig_profiles_config.json`'s local node is `localhost` under both profiles). The manifest's pool 8 / 2M sits outside the envelope |
| 4 | `window_optimizer_integration_final.py:1885-1903` | **Only after your credit ruling:** replace `_step1_unaccounted_route_evidence("pwc", …)` with a PWC builder that reads `_pw_result["pwc_completion"]`: `swept_intervals` (`{"1": [s, e], "2": [s, e]}`, complete passes only), `incomplete_passes`, and per pass `passes[ph]["accounting"]["threshold"]` for provenance. A `pruned` forward-zero result (`:1885`) should also be read against `pwc_trial_complete`, because a forward pass with zero survivors *because chunks failed* is not a zero | Credit is a ruling change (Beta 2026-07-31; R1 Q1 / R2) |
| 5 | Brief II scope (`sieve_filter.py`, `sieve_gpu_worker.py`) | The anchor-versus-phase split (Stage A 4c/5a). Until then, a counted PWC trial should be held to `offset = 0` | ALREADY RECORDED; unchanged |
| 6 | `sieve_gpu_worker.py:363-377` (slim_v1 result) | Echo `min_match_threshold`, so SSH-route constant passes become verified, not just agreeing. Parity-pinned and loaded by the miner, so after Run 4 with a 30/30 parity re-pass | S6 on the SSH route |
| 7 | `window_optimizer_integration_final.py` (session scope), per `PROPOSAL_PWC_LIFECYCLE_FIX_S156_v2_0.md:130-154` | Per-run PWC fleet (§7) | Launch-per-trial |

---

## 1. First-step output

```
pgrep -af beta_relay.py      -> only the pgrep's own shell (no relay running)
git rev-parse HEAD           -> 976a6dba60685925e8c3f82475be9d29a0cff0ba
git status --porcelain       -> (empty, main tree)
git worktree add --detach /home/michael/tfm_worktrees/pwc-step1 HEAD  -> HEAD is now at 976a6db
source ~/venvs/torch/bin/activate -> /home/michael/venvs/torch/bin/python3, Python 3.10.12
```

Stage A was read in full (552 lines). The miner-start worktree was not read or touched.

**Baseline at `976a6db`** (sequential, CPU; logs `data/pwc_step1/baseline_*.log`):

| Suite | Baseline |
|---|---|
| `tests/test_s172_phase2_protocol.py` | 6/6 |
| `tests/test_s172_phase5_d3_25_candidate_ingress.py` | 13/13 |
| `tests/test_s172_threshold_propagation.py` | GATES 3/5 (G-KERNEL **UNAVAILABLE**, no GPU; **G-MINER-UNCHANGED FAIL already at base**: its D6 sub-harness positive control fails on `build_stripe_assign_payload() missing … 'generator_phase'`, unrelated to PWC); MUTANTS 3/3 |
| `tests/test_s172_resolved_execution_set.py` | 34/34 |
| `tests/test_s172_phase4_coordinator.py` | 63/63 |

## 2. Each item

`persistent_worker_coordinator.py` (PWC) line numbers are in the worktree.

**S1 — completion accounting.**
- Authorities: `_chunk_outcome` (PWC `:476`), `build_pwc_trial_completion` (`:510`),
  `PWC_PHASES` (credit-gate numbering 1–4).
- In `run_sieve_pass`: one locked snapshot of the results (`:1976-1977`); cancelled futures
  are `not_dispatched` (`:1978`); per-chunk outcome (`:1995-2023`); the invariant that
  outcomes sum to planned (`:2032`).
- `complete` needs **both** conditions: every chunk completed, and the completed intervals tile
  the request (`:2029-2031`).
- A chunk whose worker reports a different `seed_range` is a failure, and its survivors are
  dropped (`:489-497`).
- New result fields `seed_start`, `seed_end`, `pass_complete`, `pwc_pass_accounting` (`:2093-2096`,
  also in the >100K summary file, `:2119-2120`). No field removed.
- `run_trial_persistent` records each pass (`:2315`, `:2361`, `:2412`, `:2441`). Both return
  paths carry `pwc_completion` and `pwc_trial_complete` (`:2340`, `:2497`). A pass with no
  accounting is `unaccounted`, which is incomplete. ERROR logs on an incomplete pass and an
  incomplete trial.
- **What step 2 reads:** `_pw_result["pwc_completion"]["swept_intervals"]`, already in the
  `{phase: [start, end]}` shape `credit_decision` compares (`utils/step1_search_ledger.py:1044-1095`).

**S2 — seed start.**
- `validate_pwc_seed_interval` (`:272`): integers, not bool; `0 ≤ start`; `end ≤ 2³²`
  (`PWC_SEED_SPACE_END`, `:264`, source: miner-seed-start brief R2).
- Called before the fleet is built (`:2222`) and before chunking (`:1670`).
- The partition starts at `_req_start` (`:1736`). `chunk_size` still depends on
  `total_seeds` only, so `seed_start = 0` cuts identical chunks.
- The caller is not changed.

**S3 — coordinator address.**
- One setting, `pwc_coordinator_address` (constructor and `run_trial_persistent` keyword), no
  default. `validate_pwc_coordinator_address` (`:308`) refuses unset, empty, wildcard,
  `localhost` and loopback, naming the setting. It runs in `_startup_refusals` (`:818`), which
  is called first in `startup()` (`:852`), before the S156 SSH reap.
- The launch script exports `PWC_HOST`/`PWC_PORT` (`:1166-1167`). The `--host/--port` arguments
  now carry the same values, for forensics only.
- Worker side: `_required_env` (`persistent/pwc_worker_service.py:757`). `__main__` reads both
  through it (`:775-776`) and exits 2, naming the variable, before any connection.
- Where the value should come from: step 2 item 3.

**S4 — no silent fallback.** Every place found in the PWC files:

| Place | Was | Now |
|---|---|---|
| `pwc_transport` default `"ssh"` (`__init__`, `run_trial_persistent`, CLI) | silently the legacy transport | default `None`; `validate_pwc_transport` (`:340`) refuses unset/unknown at startup; CLI `--pwc-transport` required (`:2517`) |
| `persistent/pwc_transport_base.py:38`, `:57-64` `build_transport` | any unknown value, **or an omitted argument** (default `"ssh"`), → `None` → SSH path | no default (omitted = `TypeError`, Beta R1 Q3); `"ssh"` → `None`; anything else raises |
| Rig worker `PWC_HOST`/`PWC_PORT` fallbacks (`.127`, 5600) | silent | refuse (S3) |
| `_load_config` (`:680-687`) | logged and continued with zero nodes | raises `PwcSettingRefused` naming the file |
| `worker_pool_size` / `seed_cap_amd` / `seed_cap_nvidia` defaults 8 / 2M / 5M | silent | still applied, because callers and a committed test (`tests/test_s172_resolved_execution_set.py:710-716`) construct without them, but each is named in a WARNING, and S5 refuses any run they would size outside the record. CLI `--seed-cap-amd` required |
| `run_sieve_pass` `sessions`/`skip_range` `None` → `['midday','evening']` / `[0,147]` in `dispatch_chunk` | silent | refuse before chunking (`:1675-1679`) |
| `run_trial_persistent` `hasattr(config, …)` fallbacks at each of the 4 passes | silent | refuse before the fleet is built if the config lacks a field (`:2227-2232`) |
| Rig launch script exported no `PWC_PORT` | rigs dialled 5600 whatever was bound | exported (`:1167`) |
| **Not changed, listed:** `min_workers=1` | owner ruling 2026-08-04 (skill §2.11) | unchanged |
| **Not changed:** `pwc_host="0.0.0.0"` | a bind address, not a dial target | unchanged |
| **Not changed:** legacy dict-list result path, `match_rate` default 0.5 (`_dispatch_to_tcp`, `_dispatch_local_sieve`) | a data default, not a setting; reached only by a legacy-format worker | listed |
| **Not changed:** `_execution_set_nodes` `ImportError` → all nodes (`:105-110`) | by design a lazy no-op | listed |
| **Not changed:** a failed launch-script write or launch → `continue` | logged at ERROR, not silent | listed; the ready gate and S1 then account for it |
| **Outside the allowed files:** the integration call site's getattr defaults `:1876-1881` | S170-PARITY-2 shape | step 2 item 3 |

**S5 — the stable envelope.**
- `PWC_STABLE_ENVELOPE` (`:379`): `(6, 50,000)` (`ROCm_Saturation_Report_S172.md:31`) and
  `(8, 25,000)` (`:33`), from P4's "repeatable envelope". Deliberately not encoded:
  - 6 / 100K: "per operator history", no run cited (`:32`);
  - 8 / 100K: S162 clean but S172 crashed (`:35`), and P4 adjudicates neither;
  - 8 / 50K: crashed (`:34`).
- **This differs from the brief's prior-record wording** ("6 workers with chunks up to 100K").
  The brief says "from P4 only", and P4 marks 100K as uncited, so the conservative row was
  encoded. Raised for you.
- "Inside" means dominated by a row (fewer-or-equal workers *and* smaller-or-equal chunk).
  That is an inference from the report's "concurrency-driven, modulated by chunk size"
  (`:19`). It admits pool 4 at 50K and pool 7 at 25K, which no run measured.
- Checked in `_startup_refusals` (`:833-847`), before any worker is spawned, on upper bounds:
  - per-rig pool = `min(worker_pool_size, configured gpu_count)`, which the live probe can only
    lower;
  - chunk = `seed_cap_amd`, bounded by `planned_total_seeds`.
- Re-checked with exact values at the dispatch site (`:1729-1730`), using the per-rig counts
  recorded at launch (`:973`, `:1215`). No override flag.

**S6 — directional thresholds, constant passes.**
- `dispatch_chunk` records the threshold the job dict *carried* (`:1822`). The dispatchers carry
  the worker's echo (`:1469-1470` SSH, `:1550-1551` TCP, `:1606-1607` local).
- `pwc_threshold_record` (`:416`) gives requested, payload, effective and unreported.
  `assert_pwc_threshold_contract` (`:441`) runs at `:2064`, before the result is built
  (`:2081`) or written (`:2107`).
- Disagreement refuses. A worker that does not echo is counted and marked `verified: false`
  with a WARNING, not refused, because refusing would end the SSH route (see "still cannot do").
- The hybrid call sites are unchanged and still raise at `run_sieve_pass`'s first statement
  after `is_hybrid`.

**S7.** `persistent/pwc_protocol.py:26`: `worker_id: str = ""`. One line. It imports, and
`from_dict` round-trips. No production module imports it (Stage A 6f), and the TCP worker's
derived closure does not include it.

**S8.** `scripts/pwc_parity_gate.py`, 588 lines:
- Self-contained. It imports nothing from `gate12_parity_gate.py`, only `preflight_check` (for
  the vocabulary) and `execution_set` (backend `pwc`), as gate12 does.
- Pins per transport (`:107`): tcp has 13 files, rooted at `persistent/pwc_worker_service.py`;
  ssh has 4, rooted at `sieve_gpu_worker.py`. Each is cross-checked against an AST closure that
  **also adds the parent-package `__init__.py` files** (`_parent_package_inits`). gate12's
  derivation does not add them, and `python -m persistent.pwc_worker_service` executes
  `persistent/__init__.py`.
- Every failure ends in REFUSE (`evaluate` `:414`, `run_gate` `:472`):
  - mismatch, missing file, wrong hostname, UNAVAILABLE, ERROR, unknown status;
  - uncovered closure, dirty local tree, git unavailable, resolver error, unknown transport;
  - any exception;
  - **zero rigs**, where gate12 would pass 0/0.
- `--nodes` declares a partial fleet explicitly (execution-set semantics, unknown name = error).
  `--transport` is required.
- Runner and resolver are injectable. **Never run against a rig.**

## 3. Tests

`tests/test_pwc_backup_step1.py` (new, 841 lines): **GATES 23/23 PASS · MUTANTS 17/17 killed ·
CONTAINMENT PASS**, twice after the Beta R1 fixes (logs `data/pwc_step1/r1fix_run1.log`,
`r1fix_run2.log`). Before those fixes it was 22/22 and 16/16. The added gate and mutant are
G-S4-FACTORY and M-S4c (Beta R1 Q3).

**Containment (Beta R1 Finding 2, now fixed).**
- **What was wrong:** the first version said every file it wrote went under `test_out`. In fact
  the trial gates wrote `results/window_opt_{forward,reverse}_8_0_t1.json` relative to the
  working directory, which was the worktree root.
- **Where those files went:** into the worktree's `results/` only. The main tree's `results/`
  had neither file. I removed my two stray files from the worktree.
- **What the suite does now:** it runs from a fresh temporary directory created inside
  `data/pwc_step1/test_out/` (under `data/`, per CLAUDE.md rule 7), and a final CONTAINMENT
  check asserts that the repository's own `results/` listing is unchanged.

How the suite runs:
- **Worker:** a fake TCP worker that echoes what `sieve_filter.execute_sieve_job` echoes.
- **Intercepted for every `startup()` test:** `subprocess.run`/`Popen`, `progress_display` and
  the transport factory, so the S156 reap, the probe, the Zeus `pkill` and the script writes are
  recorded, never run.
- **The only real subprocesses:** the worker with `PWC_HOST`/`PWC_PORT` unset, which exits 2;
  the protocol import; and `git show HEAD:…` for the byte-equality baseline.
- **Kill rule for a mutant:** the edit applies once, the same detector passes on the live
  module, and fails *with its own `AssertionError`* on the mutant. M-S7's expected kill is the
  import `TypeError`. Any other exception is reported as an unattributable kill.

| Brief case | Gate(s) | Mutant shown red |
|---|---|---|
| S1 failed chunk / timed-out chunk / clean pass | G-S1-FAILED, G-S1-TIMEOUT, G-S1-CLEAN; also G-S1-ABORT (pass-progress abort: 1 completed, 4 timed out, 3 never dispatched), G-S1-RANGE, G-S1-TRIAL, G-S1-UNACCOUNTED | M-S1a completeness forced true; M-S1b timeout counted complete; M-S1c unaccounted = complete; M-S1d trial ignores accounting |
| S2 at 0 (byte-equal) / 2³¹ / endpoints | G-S2-ZERO-BYTE-EQUAL (job dicts vs `HEAD`'s `run_sieve_pass`, 3 shapes), G-S2-2^31, G-S2-ENDPOINTS (end = 2³² accepted; 2³²+1, −1, bool refused; trial refuses before the fleet) | M-S2a partition from 0; M-S2b end check removed |
| S3 unset / set | G-S3-UNSET (None, "", 0.0.0.0, 127.0.0.1, localhost; no subprocess before the refusal), G-S3-SET (4 launch scripts export `PWC_HOST=192.168.3.177`, `PWC_PORT=5600`, no `.127`), G-S3-WORKER | M-S3a startup check skipped; M-S3b worker fallback restored |
| S4 | G-S4-TRANSPORT, G-S4-FACTORY (omitted transport → `TypeError`), G-S4-FIELDS | M-S4a unknown transport accepted; M-S4c factory default `"ssh"` restored; M-S4b sessions/skip fallback restored |
| S5 inside / edge / outside | G-S5-ENVELOPE (6/50,000 and 8/25,000 pass; 6/50,001, 8/25,001, 7/25,001, 9/1, 8/50,000, 6/100,000 refuse; refused through the real `startup()` with no subprocess; dispatch-site refusal with no job sent) | M-S5a envelope admits all; M-S5b startup check skipped |
| S6 agree / disagree | G-S6-AGREE (fwd 0.4, rev 0.45 verified; unreported → unverified), G-S6-DISAGREE, G-S6-HYBRID-QUARANTINE | M-S6 refusal removed |
| S7 import | G-S7-IMPORT | M-S7 default removed → `TypeError` |
| S8 equal / one differing / unreachable | G-S8-GATE (also truncated, hostname, dirty, zero rigs, resolver error, unknown transport), G-S8-CLOSURE-FLEET (narrowed pin refuses; committed fleet resolves to .122/.156/.164 and a declared two-node set, **not probed**) | M-S8a zero rigs pass; M-S8b UNAVAILABLE not refused |

**Regression after the change** (sequential; logs `data/pwc_step1/final_*.log`, re-run after the
Beta R1 fixes with identical results, `data/pwc_step1/r1fix_*.log`):

| Suite | Base → now | Why |
|---|---|---|
| phase2 protocol | 6/6 → 6/6 | |
| D3.25 | 13/13 → 13/13 | One fix on the way: the trial-incomplete log first called `.error` on the D3.25 fake's logger, which has only `warning`/`info`. It now logs through the module's named logger |
| threshold propagation | 3/5 → 3/5; mutants 3/3 → 3/3 | G-PWC-HYBRID still PASS (quarantine intact). **G-MINER-UNCHANGED is still red, now at its first assertion:** `['persistent/pwc_protocol.py']` is in its `frozen_files` (`tests/test_s172_threshold_propagation.py:550-551`). G-KERNEL still UNAVAILABLE. Its job-dict extractor, which compiles the live `dispatch_chunk`, was driven on CPU and still yields 0.73 / 0.31 |
| resolved execution set | 34/34 → 34/34 | `p.worker_pool_size == 8` still holds via the warned legacy default |
| phase4 coordinator | 63/63 → **62/63** | **Gate 22 red:** unexpected changed `.py` = `persistent/pwc_worker_service.py`, `persistent/pwc_transport_base.py`, `persistent/pwc_protocol.py`, `scripts/pwc_parity_gate.py`, `tests/test_pwc_backup_step1.py`; also its explicit `pwc_protocol.py` freeze (`:2422`) |

## 4. Live-state check

- `~/distributed_prng_analysis/optuna_studies/`: no study file changed. After the relay, the
  listing differs only in the `..` entry: the main repo directory's mtime moved to 15:21:41,
  when the relay wrote the review and the ledger.
- `~/worker_log_snapshots/worker_heartbeats` listing digest: identical.
- Main tree `git status --porcelain`: empty until the review. Afterwards it shows only the
  relay's own outputs: the request (`to_beta/`), Beta's reply (`from_beta/`) and
  `docs/exchange/LEDGER.md`. There is also an ignored `.claude/scheduled_tasks.lock`, written by
  this session (§10). Nothing else was written outside the worktree.
- Inside the worktree, the suite's first runs wrote two `results/` files at the worktree root
  (Finding 2, above). They are removed, and the suite now writes only under `data/pwc_step1/`.
  `data/` is untracked and not for landing.

## 5. The two tripwires

Both read `git status`, so both are red on this dirty worktree and their dirty-path condition
goes away once the files are committed. Their comments freeze `pwc_protocol.py`:
- G-MINER-UNCHANGED keeps it "byte-identical"
  (`tests/test_s172_threshold_propagation.py:572-574`, comment).
- Gate 22 says "a pwc_protocol edit would still be out-of-scope drift"
  (`tests/test_s172_phase4_coordinator.py:2418-2423`).

The brief orders the S7 line explicitly (`:81`), so no further permission is needed to land it
(Beta R1 Finding 1). **Per recorded rulings these reds are transitional: record them, then
re-run both checks on the committed clean tree, and do not widen gate 22's allowlist**
(`docs/TB_RULING_FIELD6_IMPLEMENTATION.md:112-120`;
`docs/TB_RULING_RUN4_ROUTING_PATCH_REVIEW_R2_APPROVED.md:145-151`). This is not a promise
that both will pass then: G-MINER-UNCHANGED's D6 sub-harness was already red at base, for an
unrelated reason. My first version of this section proposed registering the modified files.
That was wrong, and Beta's Finding 1 corrected it.

## 6. What touches anything RANGE-MINER or Run 4 loads

- **No file under `miner/`, no parity-pinned file and no Run-4 launch file was edited.**
  (`git diff --stat`: the four PWC files only; plus two new files.)
- **Correction to Stage A P5:** `window_optimizer_integration_final.py:58` imports
  `persistent_worker_coordinator` at module scope, catching `ImportError` only. **So the edited
  PWC file is loaded by Run 4's launch process.**
  - Its import-time effect is definitions only.
  - Verified: the integration module imports and binds the new `run_trial_persistent`.
  - The miner branch (`:1680`) is reached before the PWC branch (`:1859`) and calls nothing
    in this file.
  - A future syntax or import-time error in this file would break Run 4's launch.
- **`scripts/pwc_parity_gate.py` reads** `preflight_check.py` and `execution_set.py`; it changes
  neither.

## 7. Design note — keeping PWC workers alive across the trials of one run (6d)

The design already exists: `PROPOSAL_PWC_LIFECYCLE_FIX_S156_v2_0.md` Phase B/C. Beta approved it
with modifications on 2026-03-25. It was never implemented (no `reset_for_new_trial`,
`verify_pool_ready` or `_check_slot_clean` in any `*.py`).

**What it takes inside the PWC file:**
1. `run_trial_persistent` accepts an optional, already-started `pwc=`. It neither constructs
   nor shuts it down; ownership stays with the caller.
2. `reset_for_new_trial()`:
   - checks fleet health (TCP: `ready_count()` against the launched per-rig counts, which
     `_effective_pool_by_host` now records);
   - clears per-trial progress;
   - never re-runs the S156 reap or the launch;
   - refuses if the pool shrank below what the trial's envelope check assumed.
3. An explicit shutdown reap (proposal C3).
4. Re-validation of the envelope per trial, because `planned_total_seeds` can change between
   trials.

`startup()` is already idempotent (`_started`). The TCP transport is already per-coordinator.
**The proposal places ownership in the integration layer (`:132-134`)**, so the session-scope
half is step 2 item 7 (`window_optimizer_integration_final.py`), not this file.

**Does it remove the launch-storm shape? Partly, and the split matters:**
- **It removes the per-trial fleet storm:** the S156 `pkill` on every rig, a live probe and one
  SSH launch per GPU, 24 ROCm inits, and a 60 s + 180 s barrier, every trial (`:458-510`,
  `:659-849` at base).
- **It does not touch per-chunk dispatch,** which §2.50 names: "~17K kernel launches/trial",
  against RANGE-MINER's ~52.
- **The envelope makes that count larger.** At 1.07B seeds on 26 workers, the 50,000 cap gives
  about 21,400 chunks per pass, against about 535 at the manifest's 2,000,000. Each chunk is one
  job and one kernel launch per pass.
- So the envelope this step encodes is the recorded *stable* point, **and** it is the
  high-launch-count side of §2.50 ("any change that raises per-trial launch count is a change to
  this constraint"). The record shows those settings survived; it does not show why.
- A per-run fleet with workers that pull larger leases while keeping the GPU kernel launch
  small would be the miner's shape. That is a worker-side redesign (`sieve_filter.py`), not a
  lifecycle change.

## 8. Beta's last position per question

From `docs/exchange/from_beta/X-PWC-BACKUP_R1_BETA_REVIEW.md` (round 1; the review file is the
record):

| Q | Beta R1 | What was done |
|---|---|---|
| 1 Failed/missing chunk looking complete | NO OBJECTION | — |
| 2 Zero origin / non-zero partition | NO OBJECTION | Beta's wording kept: the zero-origin *job dicts and chunk boundaries* are preserved, not all old startup behaviour (startup now refuses what it used to accept, §2 S4/S5) |
| 3 Address / silent fallback | SUGGESTION | **Adopted (in scope):** `build_transport` now requires `pwc_transport` (`persistent/pwc_transport_base.py:38`); G-S4-FACTORY plus mutant M-S4c |
| 4 Envelope | NO OBJECTION | Beta's caution kept: rows dominated by a recorded point (pool 4/50K, 7/25K) are an inference, not measured runs (§2 S5) |
| 5 Allowed files / RANGE-MINER loading | NO OBJECTION | Beta confirms the correction: Run 4's launch process imports the changed coordinator (§6) |
| 6 Quarantine / no credit | NO OBJECTION | — |
| 7 Parity failures refuse | NO OBJECTION | Beta injected nine more failure cases; all REFUSE |
| 8 Missed governing record | SUGGESTION (Finding 1) | **Adopted:** step-2 item 1 and §5 reworded. The reds are transitional; re-run on the clean committed tree; do not widen gate 22 |
| Finding 2 (harness containment) | SUGGESTION | **Adopted:** §3 |

**Round 2** (`docs/exchange/from_beta/X-PWC-BACKUP_R2_BETA_REVIEW.md`, reply
`docs/exchange/to_beta/X-PWC-BACKUP_R2_ALPHA_REPLY.md`; relay verdict REVIEW RECEIVED, exit 0):

| R2 question | Beta R2 |
|---|---|
| 1 Factory residual closed | NO OBJECTION |
| 2 Harness containment and report accuracy | NO OBJECTION |
| 3 Step-2 item 1 / §5 match the recorded rulings | NO OBJECTION |
| 4 R1 Q1, Q2, Q4, Q5, Q6, Q7 unchanged | NO OBJECTION (all remain NO OBJECTION) |

**Beta's last position: NO OBJECTION on every question. No LIVE objection. No new findings.
Nothing unresolved.**

Two limits Beta states:
- It ran the worker-entry-point subprocess controls only as an AST check plus
  `_required_env`, and calls the two subprocess gates **UNAVAILABLE** to it under
  `AGENTS.md` §4.3.
- Clean-tree closure is UNAVAILABLE before commit.

## 9. A fleet test — NOT TO BE RUN (owner decision, 2026-11-14)

**Owner decision: no fleet test. This PWC code is landed after Run 4, not before.** The
procedure below is kept only as the reference for whenever you choose to schedule it after
landing. It was not run, and nothing in it has been deployed.

**Do not run it during, or overlapping, any RANGE-MINER run.** It shares the rigs. PWC's
startup `pkill`s `pwc_worker_service` and `sieve_gpu_worker` on every rig it targets
(`:1121-1126`).

**What it shows:** step 1's PWC-TCP route, constant-skip only, inside the envelope, on two rigs,
from VM101: the address reaches the rigs, every pass is accounted complete, and the thresholds
are verified.

**Preconditions** (each read-only except the deploy, which is yours):
1. Step 1 committed. In the tree you launch from, `git status --porcelain` is empty for the 13
   tcp-governed files.
2. VM101's address is `192.168.3.177` now (`ip -4 addr show`; it is DHCP, CLAUDE.md §3).
3. Deploy the 13 tcp-governed files (`scripts/pwc_parity_gate.py`, `GOVERNED_FILES["tcp"]`) to
   rrig6600 (`192.168.3.122`) and rrig6600b (`192.168.3.156`), into `script_path`
   `/home/michael/distributed_prng_analysis`, with no PWC workers running. `mkdir -p` the
   `core/`, `integration/`, `persistent/` directories first.
4. `python3 scripts/pwc_parity_gate.py --transport tcp --rig-profile proxmox --nodes rrig6600 rrig6600b`
   → must print `PASS`.
5. The dataset: the rigs read `daily3.json` relative to `script_path`. `sha256sum` it on
   both rigs and on VM101; the three must match. `[UNVERIFIED]` that it is present on the rigs.

**The command** (VM101, as `michael`; `nohup`, never `tmux`; output under `data/`, and the
working directory there so PWC's `results/` JSONs do not land in the live `results/`):

```bash
mkdir -p ~/distributed_prng_analysis/data/pwc_fleet_test_step1/results
cd ~/distributed_prng_analysis/data/pwc_fleet_test_step1
cat > driver.py <<'PY'
import json, os, sys
REPO = os.path.expanduser("~/distributed_prng_analysis")
sys.path.insert(0, REPO)
from execution_set import resolve_execution_set, freeze_execution_set
from window_optimizer import WindowConfig
import persistent_worker_coordinator as PWC
freeze_execution_set(resolve_execution_set(
    backend="pwc", invoked_by="pwc_step1_fleet_test", rig_profile="proxmox",
    declared_nodes=["rrig6600", "rrig6600b"]))
sb = json.load(open(os.path.join(REPO, "distributed_config.json")))["search_bounds"]
cfg = WindowConfig(window_size=sb["window_size"]["default"], offset=0,
                   sessions=["midday", "evening"],
                   skip_min=sb["skip_min"]["min"], skip_max=sb["skip_max"]["min"])
out = PWC.run_trial_persistent(
    coordinator_cfg=os.path.join(REPO, "distributed_config.json"), config=cfg,
    trial_number=1, prng_base="java_lcg", residues=[], total_seeds=10_000_000,
    forward_threshold=sb["forward_threshold"]["default"],
    reverse_threshold=sb["reverse_threshold"]["default"],
    test_both_modes=False, dataset_path="daily3.json",
    worker_pool_size=6, seed_cap_amd=50_000, pwc_transport="tcp", pwc_port=5600,
    pwc_coordinator_address=sys.argv[1], seed_start=0, min_workers=12)
c = out["pwc_completion"]
print(json.dumps({"pwc_trial_complete": out["pwc_trial_complete"],
                  "swept_intervals": c["swept_intervals"],
                  "passes": {p: {k: (v["accounting"] or {}).get(k) for k in
                                 ("planned", "dispatched", "completed", "failed",
                                  "timed_out", "not_dispatched", "missing", "complete")}
                             | {"threshold": (v["accounting"] or {}).get("threshold")}
                             for p, v in c["passes"].items() if v["accounting"]},
                  "bidirectional_constant": len(out["bidirectional_constant"])},
                 indent=1, default=str))
PY
nohup python3 -u driver.py 192.168.3.177 > fleet_test.log 2>&1 &
echo $! > fleet_test.pid
```

**What it must show:**
- `READY GATE PASSED: 12/12`, with `min_workers=12` passed explicitly so a short fleet fails.
- Each rig's `/tmp/pwc_tcp_worker_192_168_3_*_gpu*.log` shows a connection to
  `192.168.3.177:5600`.
- Passes 1 and 2 (planned 200 each: 10,000,000 / min(833,333, 50,000)):
  `planned = dispatched = completed = 200`, `failed = timed_out = not_dispatched = missing = 0`,
  `complete: true`.
- Thresholds: `requested = payload = effective = [0.3]` (the configured defaults today) and
  `verified: true`, both directions.
- `pwc_trial_complete: true` and `swept_intervals == {"1": [0, 10000000], "2": [0, 10000000]}`.
- No rig fault: host-side `dmesg` on the Proxmox hosts and netconsole quiet (yours to read; the
  CTs cannot see the kernel log).

**How long:** an estimate, `[UNVERIFIED]`. Startup is about 2–4 min (reap, probe, 12 launches,
≤60 s online, ROCm warm-up ≤180 s). Compute is about 20M seed-evaluations at S161's ~93K
s/s/GPU (2.24M on 24 GPUs, Stage A P7) over 12 GPUs, so about 20 s plus per-chunk overhead for
400 chunks. **Expect under 10 minutes; stop it at 15** (`kill $(cat fleet_test.pid)`, then on
each rig `pkill -f pwc_worker_service` by hand).

**Expected peak RSS on VM101:** under 1 GiB `[estimate]`. At W12/T0.30 the config's own note
gives ~5 forward survivors per 200K (`distributed_config.json` `search_bounds.window_size`), so
roughly 250 per pass.

**What it does not show:** credit, publication, hybrid, three rigs, a multi-trial soak, or any
hit rate.

## 10. Beta review and the round-1 boundary violation

- **Request:** `docs/exchange/to_beta/X-PWC-BACKUP_R1_ALPHA_REVIEW_REQUEST_pwc_step1.md`.
- **Reply:** `docs/exchange/from_beta/X-PWC-BACKUP_R1_BETA_REVIEW.md`.
- **Relay log:** `logs/beta_relay/X-PWC-BACKUP_R1.log` (main tree); 428.6 s.

**Verdict: BOUNDARY VIOLATION (exit 3). The cause was this session, not Beta.**
- The one change the relay found outside `from_beta/` was a new git-ignored file,
  `.claude/scheduled_tasks.lock`.
- Its content names this Claude Code session (`"sessionId":"0dbec23e-ec9f-4cda-a05b-0020731e555f"`).
  It was created at 15:14:34, during the run, when this session scheduled a fallback wake-up.
  The harness writes that lock into the main tree.
- It is ignored through `.git/info/exclude:8`.
- Per RELAY_PROTOCOL §3 the session stopped and reported. Nothing was reverted. **The lock file
  is left in place by owner instruction ("Remove nothing from the main tree yourself").**

**Owner decisions:**
- **Round 1 stands.**
- From here on this session waits with a plain shell sleep loop, with no scheduled wake-ups or
  background timers.

**Round 2** carried the fixes above. It started only once the owner's condition held:
`X-MINER-START_R1_BETA_REVIEW.md` existed (16:09:42; that relay's verdict was REVIEW RECEIVED,
exit 0, and the lock file's mtime was unchanged at 15:14:34) and no relay was running. The
wait was a foreground shell sleep loop. The R2 relay ran 16:10–16:15, verdict **REVIEW RECEIVED
(exit 0)**, with no boundary change. Positions are in §8. Two of the three allowed rounds are
used; no third is needed.

## 11. Not verified

- Anything on a rig: deployed bytes, the dataset there, whether a rig worker connects to `.177`.
  No SSH, by rule.
- That the old `.127:5600` behaviour actually occurred in a run from VM101: shown by reading
  (`persistent/pwc_worker_service.py:759-760` at base, and no `PWC_HOST`/`PWC_PORT` export at base `persistent_worker_coordinator.py:748-760`) and by
  the captured launch script. Not executed against a rig.
- The SSH transport end to end (only its refusals and the envelope were exercised).
- The pass-abort accounting under a real stuck worker. Exercised with `JOB_TIMEOUT_S = 0.25`
  and sleeping fake chunks.
- The fleet-test timings and RSS (§9). Estimates; the test is not to be run before landing.

## 12. Landing list

Not committed. **To be landed after Run 4, not before (owner decision, 2026-11-14).** For Michael:

| File | Status | sha256 |
|---|---|---|
| `persistent_worker_coordinator.py` | modified | `7498226cf7b942eb4cbe7ef8765a647aa5023adfd189486a487d03aef1b481c3` |
| `persistent/pwc_protocol.py` | modified (1 line) | `b99d8486fc0028e9d908c0aad1b5e591d4629233d1ac475f1d859816a79db205` |
| `persistent/pwc_transport_base.py` | modified | `504ad46f9b6e95c46ea64f6ed2a16d48eb2f84ad4325ea4017ac68929254c68e` |
| `persistent/pwc_worker_service.py` | modified | `a5a488222252d37f4225fee72b6253192e7fbdae4d964f75a3ba049bccaca1e7` |
| `scripts/pwc_parity_gate.py` | new | `c1dfa6867ec4431561c9186f7f1ae37161d719a3f0adc21e0df13f45d4ac1f17` |
| `tests/test_pwc_backup_step1.py` | new | `99c5f2a26e9d5fe4a5890e481eb99f5e77d13b8701ef9b562bf0cb3d7fc95368` |
| `docs/CLAUDE_CODE_REPORT_PWC_BACKUP_STEP1.md` | new (this file) | printed in the session reply; a file cannot hold its own digest |

`data/pwc_step1/` in the worktree holds logs only and is not for landing.
`SESSION_CHANGELOG_*` is not written; the brief names this report as the deliverable.
