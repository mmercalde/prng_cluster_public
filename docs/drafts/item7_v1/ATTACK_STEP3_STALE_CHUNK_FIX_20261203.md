# ATTACK · s84x · Step 3 off-arm stale-chunk fix (agent s81b) · 2026-12-03

Team Alpha attack agent s84x, worktree `/home/michael/.local/state/api-agents/worktrees/20261203-123435-s84x_stalechunkattack`
at `e67ea98`. I did not write the fix. No commit, no push, no pipeline launch, no GPU, no ssh, no ping, no network.
Synthetic seeds only; no draw value was read. Coordinator-path code: Beta reviews before commit.

Patch under attack: `/home/michael/.local/state/api-agents/worktrees/20261203-113103-s81b_stalechunkfix/docs/drafts/item7_v1/step3_stale_chunk_fix.patch`,
sha256 `89cd78295812dbaf9edbfe2602b7cc808ddf495795f02ad18ed2749ba799c6b5` (matches the sha256 the READY note gives).
It applies cleanly to `e67ea98` (`git apply --check`, then applied in this worktree and in scratch clones).

## Prior record

### 1. Searches run (this worktree, `/bin/grep`, read-only)

Scope `SC` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`; exchange scope `docs/exchange/`.

| # | Command | Hits (read) |
|---|---|---|
| S1 | `/bin/grep -l -i -E "stale chunk"` on `SC` and `-rl` on `docs/exchange/` | `TODO_CONSOLIDATED.md:74`; `from_beta/X-ITEM4-STEP2_R1/R2_BETA_REVIEW.md`; `LEDGER.md`; `to_beta/X-STEP1-SEARCH-CODE_R2_ALPHA_REPLY.md` |
| S2 | `"retry.{0,20}localhost"` | `CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:438` (failed jobs retried once, on localhost); `PROPOSAL_STEP2_OBJECTIVE_FUNCTION_v1_3_0.md` (unrelated) |
| S3 | `"e2e_step3_selftest"` | `to_beta/X-HASH-POLICY_R2…`, `X-LL-SWITCHES_R1…`, `X-E2E-WF-VOTE_R1…`, `X-ITEM4C_R1…`, `X-STEP23-BATCH_R1…` (each lists it as a suite run at landing) |
| S4 | `"rd_correct_cache_off_identical_to_start"`, `"step5_off_identical"` | none in `SC`; `to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:227` lists `G0.step5_off_identical` |
| S5 | `"old worker\|CT.{0,20}worker version\|P02b"` | Beta reviews of other threads (unrelated); `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:151, :338 (U-25), :413-424 (P02b)` |
| S6 | Read: `CLAUDE.md`, the patch, s81b's `DESIGN_…` and `READY_…` (after forming my own view of the code), s82r's reproducer and REPRO note | — |

### 2. Documents that already decide or record this subject

| Document | What it records |
|---|---|
| `docs/TODO_CONSOLIDATED.md:74` | The fault row (OPEN). Fix options: drop the rig when its copy fails, or check chunk bytes in off mode. Until the fix lands, runbook check P15b compares the scored seed set with the NPZ after Step 3 |
| `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md` Q2; `…R2…` | Mechanism recorded by Beta; on-arm fix (item 4b) NO OBJECTION |
| `RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` P02b, U-25 | The owner checks the CTs' worker file hashes before the runs; whether old CT copies run today's off jobs is open (U-25) |
| `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:438` | Failed jobs are retried once, on localhost |
| Owner ruling 2026-12-03 11:29 (quoted in s81b's DESIGN) | The fix lands before run 1 of the Step 0-6 tests |

### 3. Labels for the items this report raises

| Item | Label |
|---|---|
| #1 `e2e_step3_selftest` H3/M6 red with the patch | NEW |
| #2 item4c `G0.rd_correct_cache_off_identical_to_start` red with the patch | NEW |
| #3 aggregate checks only the seed set | NEW (the TODO row asked for count + seeds; the patch claims "rows or seeds") |
| #4 old CT worker: the coordinator's record | NEW detail; the risk itself is ALREADY RECORDED (runbook P02b, U-25) |
| #5 the NPZ is re-read by name | NEW (hash policy, `TODO_CONSOLIDATED.md:67`, ALREADY RECORDED as the rule) |
| #6-#9 test gaps | NEW |
| #10-#12 | NEW (MINOR) |
| #13 item4c `G0.step5_off_identical` red on base | NEW (pre-existing; not caused by the patch) |
| Anything that changes a ruling | none |

### 4. Not searched

The rigs and CTs (no ssh), the Proxmox hosts, ser8 archives, the private repository, project files outside the
repository, `logs/` of the main tree, and s81b's `logs/s81b_evidence/` (its logs were not re-read; I re-ran the suites).

---

## Findings, worst first

Run every demonstration from this worktree's root with the patch applied, torch venv, `CUDA_VISIBLE_DEVICES=`.
Evidence logs (copied out of `/tmp`): `docs/drafts/item7_v1/attack_s84x_evidence/` with `SHA256SUMS`.

| # | file:line (patched tree) | class | what I did | what happened | smallest fix |
|---|---|---|---|---|---|
| 1 | `run_step3_full_scoring.sh:728-748`; `scripts/diagnostics/e2e_step3_selftest.py:207-222` | **BREAKS** (an existing suite goes red; a good run's aggregate refused) | Ran `scripts/diagnostics/e2e_step3_selftest.py --workers 3` on an unpatched clone of `e67ea98` and on a patched clone. Demo: `bash tests/attack_s84x/a5_existing_suites_red.sh <patch>`; mechanism alone: `a1_aggregate_attacks.py` case A1.8 | Base **18/18, rc 0**. Patched **16/18, rc 1**: `H3 parity with launcher AGGREGATE_EOF` FAIL (`ran=False`) and `M6 mutant agg_sort_ascending caught by parity` FAIL. H3 runs the launcher's heredoc in a folder with no NPZ and no `SURVIVORS_FILE`, so the new check refuses: `cannot check the scored rows against the NPZ: Survivor file not found`. The suite is on the landing lists of five earlier threads (S3). s81b did not run it and the patch does not touch it | The patch must update `parity()`: copy the harness fixture's NPZ into `work` and pass `SURVIVORS_FILE` (do not skip the check). Add `e2e_step3_selftest` to the fix's suite list |
| 2 | `tests/test_item4c_history_binding.py:1244-1251` (`sc_rd`, "ident") | **BREAKS** (an existing gate goes red) | Ran `test_item4c_history_binding.py --only-gates` on base and patched clones, side by side; then `--only-gates --rd-only` in both (in `a5_…sh`) | `G0.rd_correct_cache_off_identical_to_start`: base PASS (11/11 rd gates), patched **FAIL** (`stdout equal False; aggregate equal True; coordinator argv equal True`). This gate compares the whole off stdout with the start state's, and s81b gave it no `[s81b]` set-aside (it did for `sc_off`). Full gate runs: base 61/62, patched 60/62. The READY note's item4c row still reads `PLACEHOLDER_item4c`, so the suite's result was never recorded | Give this gate the same checked set-aside as `sc_off` (drop the `[s81b]` lines from both sides, then require the two marker lines in the new output). Fill in the READY row from a real run |
| 3 | `run_step3_full_scoring.sh:735-737` | **GAP** (weaker than claimed) | `python3 -B tests/attack_s84x/a1_aggregate_attacks.py`: A1.1 rows with this run's seeds but other score, features and metadata; A1.2 one result file holding the whole seed set with other content | Both **rc 0**. `survivors_with_scores.json` was written with rows that are not the rows this run scored (`score 99.0, features {'f': -7.0}`). Only the multiset of seeds is compared, not the rows. The claim says the aggregate refuses when "scored rows or seeds differ". Same seeds with other metadata is the stale-chunk shape the s81b suite's fixtures use (chunk 0 of A and B share seeds), so against that case the worker's hash check is the only guard. The aggregate is no second, independent guard | Per chunk, not per run: check each `scoring_chunks/chunk_NNNN.json` against the `chunk_sha256` already recorded for its job in `scoring_jobs.json`, then require that result `chunk_NNNN.json`'s seed list equal that chunk's seed list, in order. Or stamp off rows with the chunk digest (the on arm's `BINDING_KEY`) and reuse `check_aggregate`'s chunk rule |
| 4 | `scripts_coordinator.py:1300-1340` (`_retry_on_localhost`), `:1328`; `full_scoring_worker.py` at `e67ea98` `:640-652` | **GAP** (claim (c) only partly true) | A2: ran the `e67ea98` worker and the `435a46b` worker (from `git archive`) on a patched off job: `bash tests/attack_s84x/a2_old_worker.sh`. A3: the real `ScriptsCoordinator` with `_execute_job` and the two ssh pre-flight helpers stubbed in-process (rig = rc 1 with the old worker's stdout, localhost = 0.3 s of work): `python3 -B tests/attack_s84x/a3_retry_trace.py` | Worker at `e67ea98` (the HEAD-era worker a CT holds if it tracks main): **rc 1**, `Step 2 chunk refused: --chunk-sha256/--step2-pin-digest need --scorer-config-json`. It is not refused at argparse as the READY says, and in an off run the text names Step 2. Only the pre-item-4 worker fails at argparse (rc 2). Coordinator: the refusal shows only as `[DEBUG] STDOUT` lines. After the retry the failed result is **deleted** (`:1328`), so the manifest says `jobs_failed 0, failures []` and the rig row says `successful 0, failed 0`. The coordinator exits 0 and the aggregate prints no warning. The retries run **one at a time** (0 overlapping pairs). A fleet of old CTs therefore puts all of Step 3, one job at a time, on localhost, against WATCHER's default 120-minute step timeout (`watcher_agent.py:282`). It does finish correctly on localhost (fresh bytes, rows scored) | One WARNING line after Phase 3 (shell, read from the manifest): name every node that was given jobs and finished none. Better, in the coordinator: keep retried failures in the manifest (`retried_on_localhost: [...]`). Fix the READY wording. Runbook P02b (CT worker hashes) remains the pre-run guard |
| 5 | `run_step3_full_scoring.sh:731-734` | **MINOR (hash policy)** | A1.7a/b: the NPZ name re-pointed (symlink) between generation and aggregate | Same seeds, other metadata: **rc 0** (the rows match the old bytes; the check reads the NPZ again by name at Phase 5). Other seeds: a good run's rows are **refused**. This run's chunk digests are already recorded in `scoring_jobs.json`, and the check does not reuse them | Same fix as #3: check against the recorded `chunk_sha256` values, not a second read of the NPZ by name |
| 6 | `tests/test_s81b_stale_chunk_off.py` (gates G3, G7-G9, G4) | **WEAKENED TEST** (no gate exists) | `bash tests/attack_s84x/a4_surviving_mutants.sh <patch>`: three one-line mutants, each in a scratch clone, then the s81b suite `--only-gates` | All three **SURVIVED** (16/16 gates green). M1: compare seed **sets**, not sorted lists (a duplicated chunk result then passes; A1.4 shows the real code refuses it). M2: drop `rm -f step3_dispatch_nodes.json` (a dispatch config left by an earlier run then decides a healthy off run's nodes). M3: the off worker verifies the bytes, then parses the file again by name (a window opens between check and read) | Add G7b (one chunk's rows duplicated, count changed: must refuse), G3b (leave a stale `step3_dispatch_nodes.json` in place before a healthy off run: must dispatch with `distributed_config.json`), G4b (after the hash check, swap the file before the parse: rows must come from the checked bytes) |
| 7 | `tests/test_item4b_input_binding.py` `sc_down_node` "off" (G0.down_node_off_unchanged → G0.down_node_off_drops_node) | **WEAKENED TEST** | Read the diff | The old gate compared the down-node off run with `4135951` on stdout, stderr, the ssh/scp call log, the coordinator's argv, config, assignment and runs, the result rows and the aggregate. The new gate checks the config, the exclusion, no downnode runs or pulls, binding, and only that rows and `survivors_with_scores.json` **exist** (`bool(rows)`, `sv.is_file()`). Nothing compares the down-node off run's rows or aggregate with a reference, and s81b's G11 compares seeds only. Mutants `CM_worker_binding_ungated`, `CM_fix_dispatch_ungated` and `CM_fix_pull_ungated` were deleted, not re-aimed | Compare `survivors_with_scores.json` (timestamps stripped) with that of a clean off run where every node copies, and the ssh/scp call log for the nodes that were not dropped with the baseline's |
| 8 | `test_item4b_input_binding.py` `s81b_lines_out`; `test_item4c_history_binding.py:1755-1761` `s81b_side` | **WEAKENED TEST** (small) | Read | Every stdout line that contains `[s81b]` is dropped on both sides before the compare, and only one or two marker lines are required to be present. A wrong change visible only on such a line is hidden: for example, `[s81b] dispatch nodes: …; left out: [...]` in a run where nothing should be left out. s81b's G3 covers that particular case | Compare the removed lines with an exact expected list, not just check that the markers are present |
| 9 | `tests/test_s50c_c5_c1.py:107-111` | **WEAKENED TEST** (small) | Read | The C5 mutant (Phase 5 picks the directory newest by name) is now refused by the s81b NPZ check before C5's own assertion runs, and the regex accepts either message. That mutant no longer exercises C5's own detection | Run the mutant with the NPZ that matches the wrongly picked directory, so the s81b check passes and C5's assertion must fire |
| 10 | `full_scoring_worker.py:637-667` | **ON-ARM CHANGE** (not reachable) | A2, last case: the same job with `--chunk-sha256` and neither `--scorer-config-json` nor `--step2-pin-digest`, on the base worker and the patched worker; grep of the repo for the old texts | Base: refused, rc 1. Patched: scored, rc 0 (it takes the off branch). A pin-only half-bound job is still refused, but the text changed from `Step 2 chunk refused …` to `off-mode chunk refused …`. `bind_jobs` always adds both arguments, so the real generator cannot make this job. Grep: nothing greps the old half-bound text. `test_item4b`'s run stub keys on `Step 2 chunk refused` only for on jobs that carry a delivery, and that text is unchanged | None needed for the pipeline. Note it in the READY |
| 11 | `run_step3_full_scoring.sh:735` | MINOR | A1.5a/b/c | String seeds pass, and float seeds pass after truncation (`11.9` counts as `11`). Both are written as given. Hex strings are refused. The real worker always emits ints | Require `type(seed) is int` before the compare |
| 12 | `run_full_scoring.sh:31-69`; `run_step3_full_scoring_v2.sh:47-95`; `agent_manifests/full_scoring.json:26` + `agents/agent_core.py:237` | MINOR (GAP, legacy paths) | grep for every producer of Step 3 jobs | WATCHER (`watcher_agent.py:317`), Chapter 13 (`chapter_13_triggers.py:748`) and `complete_whitepaper_workflow_with_meta_optimizer_v3.py:321` all run `run_step3_full_scoring.sh`, so they get the fix. Old producers remain: `generate_full_scoring_jobs.py` + `coordinator.py` (no binding), `_v2.sh` (binds through the generator, but has its own aggregate without the check), and the `agents/` manifest framework names the old generator. The worker scores an unbound job, as before. I did not check whether `agents/agent_core.py` is reachable today | Have the off worker refuse a job without `--chunk-sha256` once the CTs are updated, or mark the old scripts retired |
| 13 | `tests/test_item4c_history_binding.py:1777-1791` | pre-existing, not the patch | Item4c gates on base and patched | `G0.step5_off_identical` (`data_context+feature_schema equal False`) is red on **base** `e67ea98` too. Not caused by s81b; reported so it is not blamed on the fix | Separate item |

## What I tried that held

- **The worker parses the checked bytes.** On the off branch, `json.loads(step2_chunk_bytes)` is parsed. The file is not opened a second time (`full_scoring_worker.py:722-723`). `_survivors_from_data` is the same body as `load_survivors_with_metadata`.
- **Stale or partial chunks on a rig.** A stale chunk with the same seeds and other bytes, an `scp` that returns 0 but writes nothing or a short file, and a partial copy followed by a failure: the first two end in a missing file or a hash mismatch, so the job is refused and retried on localhost, where the fresh bytes are. A failing `scp` drops the node (s81b G1, G4, G11 green in my lane). A chunk index above this run's count is never named by a job.
- **The localhost retry reads fresh bytes.** Localhost reads the chunks the generator has just written, from the launch tree (path mapping `scripts_coordinator.py:578-600`). Under `config` mapping, a stale main-tree chunk is refused by its hash, the job fails, and set -e stops the run. That is loud, and no wrong rows result.
- **A dropped node's results.** Pull excludes it (`run_step3_full_scoring.sh:551-557`). Results folders are named per run, by the second, so an old file cannot be in this run's folder unless the coordinator fails, and then set -e stops the shell first.
- **Two files for one chunk.** They cannot coexist by name in one run folder. A duplicate or extra chunk (A1.3, A1.4) is refused, because the comparison is a sorted multiset.
- **Rows with no seed.** The reader skips them before the check, and they are not merged (A1.6). Rows with an `error` key are the known gap, set aside as instructed.
- **Generator and aggregate read the NPZ the same way.** Both use `utils.survivor_loader.load_survivors` on the same `--survivors` path, including the JSON form (A1.9). The worker emits one row per input seed (`zip(seeds, all_features)`), so an NPZ with repeated seeds stays equal as a multiset.
- **Good runs.** Healthy off: s81b G3, G9 and item4b G0 are green, and so is item4c `G0.shell_full_off_identical`. Healthy on: item4b **34/34** gates on the patched tree. Zero remote nodes: the copy loop does not run and the off path is unchanged (by reading). Every node dropped: localhost only (G1). One chunk: nothing depends on the count (by reading). Empty NPZ: the generator stops with `No survivor seeds found` (`generate_step3_scoring_jobs.py:201-202`), as on base.
- **On arm.** `rm -f step3_dispatch_nodes.json` sits just before the on-arm builder, which always rewrites the file, so nothing changes. The on-arm dispatch print and reason strings are unchanged when apply is on. The on aggregate skips the new block (`_step2_summary` is set). Item4b on-arm gates and s81b G10.* are green.
- **Hash computation.** `bind_off_chunks` hashes the chunk file as written, with the on arm's `sha256_file`. It is the only digest, so nothing recorded is recomputed. Nothing compares by name, size or date, except #5.
- **Callers.** WATCHER, Chapter 13 and the whitepaper workflow all reach Step 3 through `run_step3_full_scoring.sh`, the patched path.

## Suites I ran (CPU, scratch clones, at most two at once)

| Suite | Base `e67ea98` | Patched |
|---|---|---|
| `scripts/diagnostics/e2e_step3_selftest.py --workers 3` | 18/18, rc 0 | **16/18, rc 1** (H3, M6) |
| `tests/test_item4c_history_binding.py --only-gates` | 61/62, rc 1 (`G0.step5_off_identical`) | **60/62, rc 1** (+ `G0.rd_correct_cache_off_identical_to_start`) |
| `tests/test_s81b_stale_chunk_off.py` (full) | — | 16/16 gates, 8/8 mutants, rc 0 |
| `tests/test_item4b_input_binding.py --only-gates` | — | 34/34, rc 0 |

My first full item4c run on the patched lane was ended by a SIGTERM (rc 143) during its mutant phase at 12:56:13. I could not tell where the signal came from. I re-ran with `--only-gates`. The item4c mutants were not re-run. Log: `lane_4c_run1_killed.log`.

## What I could not check without a rig

- The real `scp` failure modes and their stderr text on a CT. Whether the WARNING keeps that text.
- What the CTs actually hold: which `full_scoring_worker.py` (runbook P02b/U-25), and so which of A2's two failure modes a real run would hit.
- How long a localhost-only Step 3 takes on real survivor counts, and whether it fits WATCHER's step timeout (#4).
- A remote job that times out but keeps running, then writes its output after the localhost retry; the Phase 4 pull would then overwrite the retry's file. By reading, both come from the same checked bytes, so the rows should match. Not run.
- Whether `agents/agent_core.py` (#12) is reachable on the live box.

## Demonstrations (`tests/attack_s84x/`)

| Script | Command | Shows |
|---|---|---|
| `agg_lib.py` | (helper) | Cuts the patched `AGGREGATE_EOF` heredoc and runs it on synthetic results and NPZ |
| `a1_aggregate_attacks.py` | `CUDA_VISIBLE_DEVICES= python3 -B tests/attack_s84x/a1_aggregate_attacks.py` | #3, #5, #11, #1 (mechanism), and what held |
| `a2_old_worker.sh` | `bash tests/attack_s84x/a2_old_worker.sh` | #4 (worker side), #10 |
| `a3_retry_trace.py` | `python3 -B tests/attack_s84x/a3_retry_trace.py` | #4 (coordinator: serial retry, manifest erased) |
| `a4_surviving_mutants.sh` | `bash tests/attack_s84x/a4_surviving_mutants.sh <patch>` | #6 |
| `a5_existing_suites_red.sh` | `bash tests/attack_s84x/a5_existing_suites_red.sh <patch>` | #1, #2 (base vs patched) |

Scripts that need the patch take its path. All of them write only to `mktemp` scratch folders and clones, never to this worktree.
