# DESIGN · s81b · Step 3 off-arm stale-chunk fix · 2026-12-03

Team Alpha task agent s81b, worktree at `e67ea98`. No commit, no push, no launch, no GPU, no ssh, no
network. Coordinator-path code (Beta before commit). This note is a design, not a record of results.

## Prior record

### 1. Searches run (this worktree, `/bin/grep`, read-only)

Scope `SC` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`; exchange scope
`docs/exchange/`.

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -l -i "stale chunk"` | `SC` → 1 hit (`TODO_CONSOLIDATED.md`, read) |
| S2 | `/bin/grep -l -i -E "chunk sha|chunk-sha256|scoring_chunks"` | `SC` → `TODO_CONSOLIDATED.md`, `PROPOSAL_S172_RANGE_MINER_v1_4_4.md` (unrelated), `CHAPTER_4_FULL_SCORING.md` (read §4-5), others unrelated |
| S3 | `/bin/grep -l -i "step2-apply"` | `SC` → `TODO_CONSOLIDATED.md` (read) |
| S4 | `/bin/grep -rln -i -E "stale chunk|chunk.{0,4}sha256|chunk copy"` | `docs/exchange/` → `X-ITEM4-STEP2_R1/R2_BETA_REVIEW.md` (read Q2/Q4 and answers), `to_beta/X-ITEM4-STEP2_R2_ALPHA_REVIEW_REQUEST_code.md` (read), `sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md` (read), `LEDGER.md` (read the thread rows) |
| S5 | `ls docs/drafts/item4_v1/`; read the headers and §2/§5 of `READY_ITEM4B_20261129.md`, `READY_ITEM4B_FIX1_20261129.md`, `ATTACK_ITEM4B_20261129.md`, `ATTACK_ITEM4B_FIX1_20261129.md` | the item 4b on-arm record |
| S6 | `/bin/grep -n -i "hash polic"` | `docs/TODO_CONSOLIDATED.md:67` (read); `docs/exchange/from_beta/X-HASH-POLICY_R1/R2_BETA_REVIEW.md`, `to_beta/X-HASH-POLICY_R1_ALPHA_REVIEW_REQUEST_code.md` (read) |
| S7 | Read in full: `CLAUDE.md`, `AGENTS.md`; `RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` section 3; `REPORT_STEP0_6_READINESS_CHECK_20261203.md` row 4; the fault lines in `run_step3_full_scoring.sh`, `generate_step3_scoring_jobs.py`, `full_scoring_worker.py`, `scripts_coordinator.py`, `utils/step2_config.py`, `ramdisk_preload.sh` (all re-read at `e67ea98` this session) | code |
| S8 | `/bin/grep -rn "OWNER_RULING.*20261203\|stale"` over `logs/e2e_session/` listing in the main tree | host, read-only; the 2026-12-03 11:29 ruling file (quoted in the task) |

### 2. Documents that decide, authorise, schedule or record this subject

| Document | What it records |
|---|---|
| `docs/TODO_CONSOLIDATED.md:74` | The fault row: mechanism, fix options ("leave the rig out of dispatch when its copy fails, or check chunk bytes in off mode"), coordinator-path, Beta before commit, OPEN |
| `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md` Q2, Q4 | Beta recorded the mechanism and asked, for the on arm, "bind the job to its generated chunk bytes and verify those bytes at the reader. A failed transfer needs to stop dispatch for that copy"; reproduced the stale-chunk acceptance |
| `docs/exchange/from_beta/X-ITEM4-STEP2_R2_BETA_REVIEW.md:28-29,43` | Q1/Q2/Q3 NO OBJECTION: the on-arm binding, failed-transfer drop and off parity, as built |
| `docs/drafts/item4_v1/READY_ITEM4B_20261129.md`, `READY_ITEM4B_FIX1_20261129.md`, `ATTACK_ITEM4B_20261129.md`, `ATTACK_ITEM4B_FIX1_20261129.md` | Item 4b (on arm): `run_step3_full_scoring.sh:421-442` drops the node whose chunk copy fails and builds `step3_dispatch_nodes.json`; jobs carry `--chunk-sha256` + pin digest; the worker refuses other bytes; the aggregate refuses missing/stale/foreign results. Off untouched by ruling ("Q3 off parity") |
| `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` section 3 | Fault CONFIRMED by reading; P02c/P15b/P15c as no-code mitigations; "A fix ... is coordinator-path code: Beta before commit. Not part of these runs" |
| `docs/drafts/item7_v1/REPORT_STEP0_6_READINESS_CHECK_20261203.md` row 4 | Same fault as row 4, labelled NEW (no prior TODO row then) |
| `docs/TODO_CONSOLIDATED.md:67`; `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt`; `X-HASH-POLICY_R1/R2` | The file-hash policy: trace files by hash, never by name/size/date; hash what is read, reuse a recorded digest where one exists (the on-arm helpers `utils/step2_config.sha256_file`/`sha256_bytes`/`verify_chunk_bytes` are the reuse surface here) |
| Owner ruling 2026-12-03 11:29 PST (verbatim in the task) | "have the stale-chunk fix in before run 1 as well ... So this fix lands BEFORE run 1 of the Step 0-6 tests. All three runs then use the same code." |
| `docs/exchange/LEDGER.md` | Thread X-ITEM4-STEP2 status; no s81b thread exists |

### 3. Labels

| Item | Label |
|---|---|
| The fault and its mechanism | ALREADY RECORDED (Beta R1 Q2; `TODO_CONSOLIDATED.md:74`; runbook section 3; readiness row 4) |
| The on-arm fix (drop node + chunk binding + aggregate refusal) | ALREADY RECORDED (item 4b + fix 1; Beta R2 NO OBJECTION) |
| Extending the on-arm behaviour to the off arm, and the off aggregate's NPZ comparison | NEW (implementation; the TODO row names exactly these fix options) |
| Reusing `utils/step2_config.py` helpers and the hash-policy rule | ALREADY RECORDED (hash policy) |
| Owner's 2026-12-03 11:29 ruling to land before run 1 | ALREADY RECORDED (ruling file) |
| Anything that changes a ruling | none |

### 4. Not searched

The rigs and CTs, the Proxmox hosts, deployed rig files (no ssh); the ser8 archives; the private
repository; project files outside the repository; `logs/` beyond the 2026-12-03 ruling listing; test
suites were not run at design time.

---

## Design

Fault (confirmed by reading at `e67ea98`; the TODO row's anchors hold): off mode copies chunks with
`scp ... 2>/dev/null || true` (`run_step3_full_scoring.sh:444`) and prints success (`:447`); only the
ramdisk filter drops nodes (`:406-408`); chunk names repeat from 0 (`generate_step3_scoring_jobs.py:232`);
the worker checks chunk bytes only under on (`full_scoring_worker.py:638-652`); the coordinator checks
output shape only (`scripts_coordinator.py:1232-1272`); the aggregate compares nothing with the NPZ
(`:668-680`). A rig scoring an older chunk of the same name puts wrong rows into Step 5 with no error.

### Options

**A. Copy the on arm's three guards to the off arm** (implemented). (1) Shell: the off copy keeps its
error text; a failed copy drops the node for dispatch and pull, one WARNING naming the node, and the
dispatch config excludes it (the on arm's `step3_dispatch_nodes.json` builder, reused). (2) Generator:
every off job carries `--chunk-sha256` (no pin — off has no Step 2 pin); the worker verifies the bytes
it reads and refuses with a named error, so the existing retry-on-localhost path re-runs the job on the
fresh local bytes. (3) Aggregate: off compares the scored rows' sorted seeds with the NPZ's (row count
and seed set) and refuses with a named message before writing. On arm unchanged; no default flag
changes; no Step 2 change. Cost: ~3 files + the off-side of the dispatch builder; hash policy respected
by reusing `utils/step2_config` helpers (`sha256_file`, `verify_chunk_bytes`). Risk: a rig holding the
old `full_scoring_worker.py` rejects the new argument and every job there fails loudly, then retries on
localhost — safe-fail, not silent (runbook U-25 already flags CT code version as an owner check).

**B. Hash the remote chunk over ssh in the shell before dispatch.** No job-format change, but one extra
ssh+sha256 per node per run and a new shell-side check path; does not protect against a swap after the
check, and the worker-side check of A is stronger (what is checked is what is read). Rejected.

**C. Drop the off arm's reuse of names (per-run chunk dir).** Fixes the stale-name hazard but changes
path layout on every node and every job, and leaves the silent-copy-failure hole (a failed copy still
scores nothing / mis-scores by absence). Rejected: larger diff, weaker than A.

Chosen: **A**. Tests: a new suite `tests/test_s81b_stale_chunk_off.py` (stub scp drops the node; stale
remote chunk fails the job with the named error; short/foreign scored set refuses the aggregate; on arm
unchanged; a good off run passes end to end), plus updates to the three item-4 suites whose off-vs-baseline
identity gates must now assert "off changed exactly in the s81b ways" instead of "off unchanged".
