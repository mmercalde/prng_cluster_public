# ATTACK · Item 4b + fix 1 · Step 2 "on": chunk/pin binding and the down-node filter · 2026-11-29

Team Alpha attack agent s12k. I did not write this code. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261129-131058-s12k_item4bfix1attack` (= `/home/michael/tfm_worktrees/sub/…`), on main
`dd49f64` (later than `4135951`; `dd49f64` changes docs only) plus the item-4b + fix-1 set. Nothing was committed, pushed or
launched. No pipeline, WATCHER, relay, rig or ssh was used. `CUDA_VISIBLE_DEVICES=""` was set on every python command.
TMPDIR was `/mnt/scratch/tmp_s12k/tmp`. Only synthetic draws were used. The main tree was only read (`git clone` of it,
`ls`, `cat`). Every python run happened inside a private tmpfs over `/dev/shm` (user and mount namespace,
`attack_s12k/shmjail.sh.txt`). Host `/dev/shm/prng` was absent before and after (`attack_s12k/host_shm_before.txt` =
`host_shm_after.txt`, sha256 `cdfbd411…`).

## Prior record

### 1. Searches run

Scope `SC` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` in this worktree (= main `dd49f64`).

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rln -i -E "step3_dispatch_nodes\|duplicate node\|duplicate hostname\|listed twice\|is_localhost\|127\.0\.0\.1"` | SC |
| S2 | `/bin/grep -rln -i -E "item 4b\|item4b\|fix 1.*down node\|down node"` | SC |
| S3 | `/bin/grep -n -i -E "item 4b\|item4b\|dispatch_nodes"` | `docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` |
| S4 | `ls … \| grep -i -E "item4\|4b"` | worktree and main tree `docs/exchange/from_beta/`; main tree `logs/e2e_session/` |
| S5 | Read in full: READY 4b, READY 4b fix 1, READY TESTBASE §landing list, the earlier attack (s12h), Beta R1 Q2 and Q4 | as named below |

### 2. Documents that decide or record the subject

- Beta R1 Q4: "A failed transfer needs to stop dispatch for that copy or route the job to a verified one"; Q2: a stale chunk
  at a reused path is scored and stamped (`docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md`, Answers Q2, Q4).
- READY 4b §5 (carried items) and READY 4b fix 1 §2-§5 (`docs/drafts/item4_v1/READY_ITEM4B_20261129.md`,
  `docs/drafts/item4_v1/READY_ITEM4B_FIX1_20261129.md`).
- Earlier attack s12h: B-1 (one down node stops every on run), N-a…N-e
  (`/home/michael/tfm_worktrees/sub/20261129-082858-s12h_item4battack/docs/drafts/item4_v1/ATTACK_ITEM4B_20261129.md` §2-§4).
- READY TESTBASE landing list holds the two test files that FILES.txt carries and fix-1 §7 does not
  (`docs/drafts/item4_v1/READY_TESTBASE_20261129.md:79-84`).
- Owner scope for item 4: `logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt` (main tree). Unchanged here.
- S1 hits read: `docs/PROPOSAL_FINAL_ROCm_HIP_Init_Fix_v2_1.md:49`, `docs/PROPOSAL_Job_Batching_Pipeline_Stability_v2.md:157`,
  `docs/PROPOSAL_PWC_LIFECYCLE_FIX_S156_v2_0.md:85,182,244,279` (code quotes of `is_localhost`),
  `docs/exchange/to_beta/X-PWC-STAGE1_R1_ALPHA_REVIEW_REQUEST_real_world_scope.md:171` (PWC test on 127.0.0.1). None is this
  subject. S2 and S3: no hits, so item 4b, fix 1 and duplicate-node handling are not in TODO, BACKLOG or LEADS.

### 3. Labels

| Item | Label |
|---|---|
| F-1 duplicate entry, first push fails: node dropped from dispatch but still pulled | NEW |
| F-2 dead clause `not in down` (no gate can kill its removal) | NEW |
| F-3 stub coordinator does not model ssh, the Phase-4 pull, or the real per-entry run loop | NEW (extends s12h N-d) |
| F-4 a node that passes scp but fails later stops the run instead of rerouting | ALREADY RECORDED (READY fix 1 §5 "Down = the chunk scp failed") |
| F-5 dropped nodes are recorded only in a git-ignored, overwritten file | NEW |
| F-6 fix-1 §7 landing list omits the two testbase test files | NEW (the files are in READY TESTBASE :81-82) |
| F-7 fix-1 proof ran its 8 suites one at a time | NEW as a note; the proof predates the use-every-core rule (`dd49f64`, 11:02) |
| Histories not bound; TOCTOU re-read; old aggregate left in place; N5; run-dir mtime vs name (s12h N-a) | ALREADY RECORDED (READY 4b §5; s12h N-a, N-c). Status, not findings |
| Anything that CHANGES A RULING | None |

### 4. Not searched

The host outside VM 101, ser8 archives, the private repository, project files not in the repository, the rigs, the live
fleet, other agents' sessions.

---

## 1. Setup and checks

- Copied with `cp -p` every file in `~/tfm_worktrees/_land_item4b_v1/FILES.txt` except `FILES.txt`. All 5 production files and
  `tests/test_item4b_input_binding.py` match READY fix 1 §7 sha256 (`79442f49…`, `d31f5419…`, `8cff3662…`, `a4690197…`,
  `c7bdf366…`, `086376bd…`); READY 4b matches `97a58cf9…`; all 19 `fix4b1_logs/` files match §7. The two test files not in §7
  match READY TESTBASE :81-82 (`e175144b…`, `47ccf0e4…`).
- **I re-ran the 4b suite myself** (clean clone of main at `dd49f64` + the set, private `/dev/shm`): **34/34 gates, 30/30
  mutants, 424 s** (`attack_s12k/item4b_suite.txt`, sha256 `24bef7f5…`). That matches READY fix 1 §3.
- Repros ran **at the same time as the suite**, in a second clone, 7 scenarios in parallel (`attack_s12k/repro_fix1.py.txt`,
  results `attack_s12k/repro_results.json.txt`, sha256 `87fb0c1b…`). They reuse the suite's own fixture, stub coordinator
  (real `load_config`, `load_jobs` and `assign_jobs_to_nodes`) and real worker, with my own ssh/scp stubs.

## 2. Findings

| # | Class | Finding | Where |
|---|---|---|---|
| F-1 | 3 | A host listed twice whose first chunk push fails and second works lands in both `STEP2_GOOD_NODES` and `STEP2_DOWN_NODES`. The filter drops it from dispatch (`excluded ['flaky']`), but the pull loop uses `STEP2_GOOD_NODES`, so Phase 4 still pulls from it. stdout says both "no jobs go to flaky" and "✓ Chunks distributed to flaky". The node holds a good copy (its second push worked) and is still dropped. **Harmless:** the node runs no job, there is nothing in its run dir for this run, and anything pulled must pass `check_aggregate`. Rows and aggregate are correct (rc 0, 40 rows, sidecar pin B) | `run_step3_full_scoring.sh:249-254`, `:274-275`, `:319-322`; repro R1 |
| F-2 | 2 | The clause `and n["hostname"] not in down` matters only when a host is listed twice (F-1). Mutant M1 removes it. All 4 fix-1 on gates still pass, so the mutant **survives**. On the R1 config the mutant gives the flaky node a job. That is safe because its copy is good and the worker checks the bytes. No gate pins which way the duplicate case should go | `run_step3_full_scoring.sh:275`; repro M1, M1_on_R1 |
| F-3 | 2 | **The stub coordinator differs from the real one in 4 ways, and each one hides a path:** (a) it never uses ssh, so a node with ssh down and scp up "runs" its job (repro R4: `sshfail` gets job 0001, rc 0). On the real coordinator the ssh run and the `_check_output` ssh fail, and the job goes to the localhost retry (`scripts_coordinator.py:896-899`, `:1043-1050`, `:1068-1111`), which I did not run. (b) It writes every result into the local run dir, and the stub scp fails every pull (`tests/test_item4b_input_binding.py:764`), so no gate pulls a real result from a good node. (c) It runs `assign.items()` once per hostname (`:803`). The real loop runs `assignments[node.hostname]` once per config **entry** (`scripts_coordinator.py:537`, `:723-733`; batched path `:662-663`), so a host listed twice runs its jobs twice at once in both off and on, which is pre-existing and unchanged. (d) It retries when rc≠0 **or** there is no output (`:807`). The real coordinator decides on the file alone (`scripts_coordinator.py:916`). For a refusal (rc 1, no file) the two agree | test `:750-817`; coordinator as cited |
| F-4 | 1 | A node that takes the chunks but then drops (job ssh fails) has its job retried on localhost (read, not run). If it drops after scoring, when the pull runs, the result is missing and the on aggregate refuses (rc 1). That is a clean stop, not wrong input. Fix 1 covers only "down at transfer", as READY fix 1 §5 says | `run_step3_full_scoring.sh:330-331`; `utils/step2_config.py` `check_aggregate` "result … missing" |
| F-5 | 1 | The record of which nodes were dropped lives only in `step3_dispatch_nodes.json`. That file is git-ignored, rewritten on every on run, and not copied into the aggregate sidecar. With the committed bare-metal addresses and the rigs on Proxmox (CLAUDE.md §3), an on run goes to localhost alone, and the only notice is a stdout WARNING. This does not change rows. It does change which hardware scored them (ROCm rig vs CUDA localhost), and the arm's record cannot show that later | `run_step3_full_scoring.sh:265-281`, `:500-512` |
| F-6 | 1 | READY fix 1 §7 says "changed and new vs `4135951`", but it leaves out `tests/test_item4_step2_reach.py` and `tests/test_step2_worker_c2.py`, which FILES.txt carries and which differ from `4135951`. Their sha256 are in READY TESTBASE :81-82 and match. The lead's landing list should name both | FILES.txt; `git diff 4135951 --stat -- tests/` |
| F-7 | 1 | The fix-1 proof ran its 8 suites one after another (`fix4b1_logs/run_suites.sh.txt:2`). The use-every-core rule landed later the same day (`dd49f64`, 11:02). The lead's fresh-copy proof must use parallel lanes | CLAUDE.md "API-credit agents" |
| F-8 | 1 | A config entry `127.0.0.1` is "remote" to the shell (only `localhost` is skipped, `run_step3_full_scoring.sh:93`, `:274`) and "localhost" to the coordinator (`scripts_coordinator.py:221-222`). The shell would then scp the chunks onto themselves. Under on, a damaged chunk is refused by the worker and by `check_aggregate`'s local re-hash. This is pre-existing and not changed by fix 1. Read, not run | as cited |

**No class 4.** No stale, foreign, partial or other-pin chunk or result was scored, aggregated or trained on without a clean
refusal in any case I built. No job went to a node whose push failed. No good node was dropped, except the duplicate case
in F-1.

## 3. What held (tried, no break)

- **All remotes down (R2).** Under on, the dispatch config is `[localhost]`, `excluded ['downa','downb']`, both jobs run on
  localhost, nothing is pulled, rc 0, 40 rows, sidecar pin B. Under off, the new files equal `4135951` on stdout, stderr, the
  ssh/scp call log, the coordinator log, rows and aggregate.
- **localhost listed twice (R3)** and **a good remote listed twice (R5).** Under on, the dispatch config keeps every entry,
  exactly as off, and the result is correct. Off equals `4135951` on every compared field. The real coordinator runs the
  duplicated entry's jobs twice (F-3c), which is pre-existing and the same in both modes.
- **Off unchanged.** G0.down_node_off_unchanged passes in my run. My R1/R2/R3/R5 off runs are equal to `4135951` on all 8
  fields (`equal_vs_4135951` in the results). Under off the shell writes no dispatch file (`no_dispatch_file: true`). The only
  off-path text change is `STEP2_APPLY="$STEP2_APPLY"` added to the aggregate environment (`run_step3_full_scoring.sh:350`).
  The variable is always set (`:87`), and the off aggregate runs nothing new (`:399`).
- **Stale copy on the reroute target.** G1.reroute_target_stale_refused passes: the worker refuses (rc 1, "Step 2 chunk
  refused", no file), the localhost retry scores the fresh bytes, and the rows equal the clean run's. The worker hashes the
  same bytes it parses (`full_scoring_worker.py:633-640`, `:669-672`).
- **The filter's other branches.** Down hosts are never in the coordinator config (R1, R2, suite G1.down_node_gets_no_jobs).
  Down hosts are never pulled unless they are also good (F-1). A failed heredoc stops the shell (`set -e`, `:41`; it is a
  plain command). The real `load_config` reads only `nodes`, so the extra `step2_dispatch` key is ignored
  (`scripts_coordinator.py:432-447`).
- **Gates and mutants test what they claim.** I read each fix-1 mutant against its gate. Each one changes the behaviour that
  its gate checks (READY fix 1 §3 table). They are killed in my run too. The one gap is F-2.

## 4. Repros (class 3 and up)

Run from the worktree root, CPU only, inside a private `/dev/shm`:

    A=/mnt/scratch/tmp_s12k; L=<clean clone of main + the item-4b set>
    CUDA_VISIBLE_DEVICES="" TMPDIR=$A/tmp $A/bin/shmjail \
      python3 -B -u docs/drafts/item4_v1/attack_s12k/repro_fix1.py.txt "$L" R1_dup_flaky,M1_dead_clause,M1_on_R1

(Save the `.py.txt` as `.py` outside the tree first. It writes only under `$L/logs/attack_s12k/`.)

**F-1 (R1).** Config `[localhost, flaky, stubnode, flaky]`. The stub scp fails the first push to `flaky*` and passes the rest.
Result under on: `coord_config_hosts ['localhost','stubnode']`, `excluded ['flaky']`, `pull_hosts ['stubnode','flaky']`,
stdout lines "chunk transfer to flaky failed … no jobs go to flaky" and "✓ Chunks distributed to flaky", rc 0, rows correct
(`repro_results.json.txt`, `R1_dup_flaky.on`).

**F-2 (M1).** Text change in `run_step3_full_scoring.sh`:
` or (n["hostname"] in good and n["hostname"] not in down)]` → ` or (n["hostname"] in good)]`.
`sc_down_node(..., ("on","stale"))` on the mutant gives 4/4 gates PASS (`M1_dead_clause.survived: true`). On the R1 config the
mutant keeps `flaky` in dispatch and it runs job 0001 from its good second copy, rc 0 (`M1_on_R1`).

A suggested fix, flag-free because it is on-only: decide each host once. For example, mark a host down if any of its pushes
failed and drop it from `STEP2_GOOD_NODES` too, or skip a host already handled. Add a duplicate-entry gate that kills M1.
Either rule (drop it or keep it) is safe for rows, because the worker checks the bytes. The gate should fix which rule
applies.

## 5. Hit rate

None of this is a hit-rate result. F-1 and F-2 cannot change rows. F-5 affects whether an on/off pair can be told apart by
the hardware that scored it. The measurement that settles item 4 is unchanged: walk-forward on back draws, off vs on, at
the same `k`, against `k/1000`.

## 6. Evidence and data/

`docs/drafts/item4_v1/attack_s12k/` (sha256):

    24bef7f58d2901df423b410b748778d4aac26e2b76a34a511055506347b55e9e  item4b_suite.txt
    07699e1dc9f9d904d88e3d7989fbe79c74ff7fe1c8ffc2341d4e690cad10bf2d  repro_fix1.py.txt
    87fb0c1be3a0a9d3f53ca88bd81bb7350e9e43317d947fef9aadc1c7c2bf6cac  repro_results.json.txt
    d6ee5a844199793d6a6e0b41adf556fee2ccbc4f5b26a56967ea68bddb77d138  repro_stdout.txt
    79b30c6211178f84fca0b0afd11c2d4b2143f4f701db041c5b7c6b43345339f2  shmjail.sh.txt
    cdfbd411fa3ad2df87be8cf574ff65b9cbcca2d34db194374f4346139ab840c0  host_shm_before.txt
    cdfbd411fa3ad2df87be8cf574ff65b9cbcca2d34db194374f4346139ab840c0  host_shm_after.txt

The suite and repro scratch stayed in the clones under `/mnt/scratch/tmp_s12k/lane_*/logs/`. In this worktree, `data/` did not
exist at the end. No `.py` is under `data/`, and none is untracked in the tree (the repro is stored as `.py.txt`).

**Verdict: no BREAK. Item 4b + fix 1 holds under attack. There is one class-3 finding (F-1: a host listed twice whose first
push fails is pulled after it is dropped, which is harmless) and two test gaps (F-2: a dead-clause mutant survives; F-3:
the stub coordinator does not model ssh, the pull, or the per-entry run loop).**
