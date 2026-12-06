# READY — Step 2/3 use-time ramdisk re-check, Steps 2-6 preflight inputs, cleanup GPU probe (2026-12-05)

**This is a restart after a crash.** The first run of this task died at about 23:08 on 2026-12-05
when the Zeus host lost power. On restart (2026-12-05 23:20) I checked the folder: every file that
run wrote was whole (`py_compile` and `bash -n` clean, ends intact), s109c's three hashes still
matched, and the report had two unfilled tables. The earlier test results were discarded (kept
apart in `tmp/results_precrash/`, not used). They also showed a regression the first run had not
dealt with: three Step 3 suites went red because of my re-check (section "Fix made after the
restart"). Every result in this report comes from runs made after the restart.

Task s109f-step2-recheck. Team Alpha agent. Work folder `/home/michael/tfm_worktrees/s109f`
(a shared clone of main at `1637ebe`, with s109c's three files laid on top). Nothing was committed
or pushed. No rig was contacted; every test uses fake `ssh`/`scp`/`python3` shims. No GPU, no
pipeline run.

## Prior record

**Searches run** (clone at `1637ebe`):

```
grep -rln -e <pattern> docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* \
  docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange
patterns: "use-time\|use time"   "verify_ramdisk_files\|ramdisk_verified_only"   "STEP_INPUTS"
          "verify_gpu_health_after_cleanup"   "Missing inputs"   "RemoveIPC\|linger"
          "item4c.*identical\|shell_full_off_identical"   (added after the restart)
```

Re-run after the restart (2026-12-05 ~23:50, same clone): same hits as below.

| document | what it says | bearing |
|---|---|---|
| s109c report `/home/michael/tfm_worktrees/s109c/docs/drafts/item7_v1/READY_PREFLIGHT_CLEANUP_R11_R12_R13_20261205.md` :122-134, :225-235, :257-259 | Step 2 copies need a use-time check (script or worker); findings F-1 and F-3 | this task |
| `logs/e2e_session/OWNER_RULING_s109c_3q_20261205.txt` (main tree) | linger before Steps 1-3; unreadable linger blocks; add a use-time re-check of the Step 2 CT copies → s109f | this task, point 3 |
| `docs/CHAPTER_3_ALIGNMENT_AUDIT.md:304`, `:1025` | `STEP_INPUTS[2]` names `bidirectional_survivors.json` | ALREADY RECORDED; fixed here |
| `docs/exchange/to_beta/X-STEP2-REPAIR_R1_ALPHA_REVIEW_REQUEST_c1_c2.md:20` | ramdisk copies trusted on existence | already closed by the preload's sha256 re-read; this task adds the later re-read |
| `docs/exchange/to_beta/X-STEP23-BATCH_R1_ALPHA_REVIEW_REQUEST_code.md:102`, `:132` | B-1: dispatch only to nodes the preload verified | the lists this re-check updates |
| `use time` hit in `X-LL7-LL8_R1_BETA_REVIEW.md:50`; linger hits in PWC exchange docs | unrelated wording | not related |
| `verify_gpu_health_after_cleanup`, `Missing inputs` | no hits in the searched set | — |
| `docs/exchange/to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:225-226` | item4c gate `G0.shell_full_off_identical`: full off run through the real preload, stdout/stderr/rows/aggregate/ramdisk equal | ALREADY RECORDED gate; this build changes off-mode stdout (section Tests, question 0) |

**Labels:** Q3 re-check: ALREADY RECORDED (owner ruling, s109c Q3). F-1: ALREADY RECORDED (Ch3 audit
:304 for the Step 2 name; s109c F-1 for the SOFT class). F-3: ALREADY RECORDED (s109c F-3).
New in this report: the run-1 shape reached dispatch through the code-push `scp` sessions too (below);
the Step 3 gap; and two manifest/script mismatches (Steps 5 and 6, section F-1).

**Not searched:** the rigs and Proxmox hosts, ser8, the private repo, `~/dashboard_work/`, `logs/`
other than the run-1 / run06r1b logs named below.

## s109c's three files, laid on `1637ebe`

Copied from `/home/michael/tfm_worktrees/s109c`; sha256 checked against its "Files to land" table
before any edit (command run: `sha256sum preflight_check.py gpu_cleanup.py tests/test_preflight_cleanup_r1_fixes.py`):
`758caf3c…07dee0`, `9b18d84e…39ed3b`, `231ebc80…a888c` — all three match. `preflight_check.py` and
`gpu_cleanup.py` were then edited by me (final hashes below); s109c's test file is unchanged.

## Changes

### Q3 — use-time re-check of the ramdisk copies (Step 2 and Step 3)

**Why it was needed (measured).** Run 1: the preload printed `✓ Preloaded (3 files)` for all four
nodes with no WARNING (`~/run06r1_20261205/logs/gate12_20261205_192947.log:455-466`), so every copy
verified right after copying (`ramdisk_preload.sh` `_ramdisk_mark` → `verify_ramdisk_files`). Step 2
then failed with 75 results whose `survivors_sha256` was None (`:1797`, `:1927`). Between the preload
and dispatch the script also runs one `scp` per node for the code push
(`run_scorer_meta_optimizer.sh:258-264`) — more ssh sessions that open and close. The re-check
therefore runs **after** the code push, immediately before `scripts_coordinator.py`.

**What was built.** One shell function `ramdisk_use_recheck`, inlined byte-identical in both scripts
between `# >>> s109f ramdisk_use_recheck` and `# <<< s109f ramdisk_use_recheck`
(`run_scorer_meta_optimizer.sh:274-431`, `run_step3_full_scoring.sh:518-675`; identity pinned by
test R-SAME, and `cmp` of the two extracted blocks after the last edit: identical):

- For each node in `_RAMDISK_VERIFIED_NODES` (localhost included), **one** probe (`ssh NODE "CMD"`,
  or a local shell for localhost) re-reads `.ready` and the sha256 of every copy in `$RAMDISK_DIR`;
  each digest is compared with the source file here (`_ramdisk_recheck_node`, from `:333` in Step 2).
- A node is refused when: the reply is incomplete (ssh failure, or no end marker); the directory is
  gone; `.ready` is gone; or any copy is missing or has other bytes. One WARNING per refused node
  names the node and every bad file, ending `no jobs go to <node>`; digests appear as 12 hex only,
  never file contents (test R-NODATA).
- A refused node moves from `_RAMDISK_VERIFIED_NODES` to `_RAMDISK_DOWN_NODES`. Those are the lists
  every existing consumer already obeys — the dispatch config (`ramdisk_dispatch_config`),
  `TFM_STEP23_VERIFIED_NODES` for `scripts_coordinator.py` and the Step 2 collection, the Step 3
  Phase 4 pull — so "same rules as the existing verified-node list" holds without new plumbing.
- localhost refused, or no node left → return 1, and the caller exits 3 before dispatch
  (Step 2 `:432-435` with `EXIT_INPUT_REFUSED`; Step 3 `:676-684`). Same rule as `preload_ramdisk`.
- Every line it prints carries the tag `[s109f ramdisk re-check]`, so a suite can set those lines
  aside by one string (needed by item4c, below).
- It runs only behind the real `ramdisk_preload.sh` (Step 2 `:386-389`, Step 3 `:630-633`): if
  `verify_ramdisk_files` is not defined it prints a `[NOTE] … use-time re-check skipped` line and
  changes nothing. The real preload defines that function (`ramdisk_preload.sh:96`) and its own
  `preload_ramdisk` calls it (`:198`, `:223`), so in a real run a preload without it fails before
  this point. See "Fix made after the restart".
- The reply is parsed in bash, without pipes, because both scripts run under `set -o pipefail`,
  where an early-exiting reader (`grep -q`, `awk … exit`) can fail a pipeline and refuse a good node
  (test R-PIPEFAIL, 40 files).

**Step 3.** The same gap exists: off-mode jobs read `/dev/shm/prng/step3/train_history.json` and
`holdout_history.json` (`generate_step3_scoring_jobs.py:240-241`), and between the preload
(`run_step3_full_scoring.sh:143-147`) and dispatch come Phase 2's ssh/scp per node. The re-check
covers the four files the preload took, off mode only, after the dispatch-config block and before
Phase 3 (`:508-684`). On mode is not re-checked: its jobs read the on-only history dir and the
chunks, which the worker checks by hash (the script's own comment, `:408-415` before the edit).

**Two design choices made to keep other owners' suites green** (found by the before/after runs):
1. The function is **inlined**, not a sourced file. My first version sourced a new
   `ramdisk_recheck.sh`; `tests/test_step2_launcher_c1.py` builds its sandbox from a fixed file list
   and went 22/22 → 9/22 (`No such file or directory`). Inlined, the harness runs the real re-check
   against its stub's copies.
2. The probe uses the preload's own call shape `ssh NODE "CMD"` (as `verify_ramdisk_files`). With
   `-o BatchMode=yes -o ConnectTimeout=10` in front, the same suite's fake `ssh` function (it drops one
   argument) misread the call and refused its stub node (K-RD-REMOTE-STALE red). **Cost:** the probe
   has no connect timeout of its own, the same as every ssh in `ramdisk_preload.sh`.

**Worker (`scorer_trial_worker.py`): not changed.** It already records `survivors_sha256` = None when
the file cannot be read (`scorer_trial_worker.py:556-566`, `:664`), and the collection gate already
refuses those results (`run_scorer_meta_optimizer.sh` collection block, "STEP2 SURVIVORS HASH
MISMATCH") — that is what stopped run 1 at exit 4. The re-check moves the stop from after 100 trials
to before dispatch, and keeps the run going on the nodes whose copies are intact.

### Fix made after the restart: the re-check skips behind a preload stub

**Measured (post-restart lanes, `tmp/results_precrash/` excluded; first after-run 2026-12-05
23:21).** With the re-check as the first run left it, three Step 3 off-mode suites owned by others
were red only on my tree: `test_item4b_input_binding` (G0.transfer_fail_off_drops_node,
G0.down_node_off_drops_node: rc 3, no dispatch), `test_s81b_stale_chunk_off` (25/29) and
`test_step3_stale_chunk_repro` (9/15, Case C shell rc 3). Cause: those suites replace
`ramdisk_preload.sh` with a stub whose `preload_ramdisk` copies nothing (e.g.
`tests/test_step3_stale_chunk_repro.py:92-99`, `tests/test_item4b_input_binding.py:95-103`) and
whose fake `ssh` answers with nothing, so the re-check correctly found no copies and refused every
node. In those fake worlds there is nothing to re-read.

**Fix.** The gate on `verify_ramdisk_files` described above. Chosen over changing other owners'
stubs. Its cost: a preload that does not define `verify_ramdisk_files` turns the re-check off with
a NOTE instead of a refusal. The real preload cannot run its own `preload_ramdisk` without it, and
mutant M-SKIPALL shows the segment and block arms notice a skip that should not happen.

**Text change for item4c.** The `✓` line now carries the tag (it did not before), so all re-check
output can be set aside by one string.

### F-1 — Steps 2-6 preflight inputs (`preflight_check.py`)

`STEP_INPUTS` (`preflight_check.py:430-438`, rationale `:407-429`) now lists what each step's command
really opens, checked against the scripts and run06r1b's EXEC CMD lines
(`/home/michael/run06r1b_20261205/logs/gate12_20261205_195135.log:442`, `:1991`, `:2459`, `:2585`, `:6488`):

| step | before (`1637ebe`) | now | evidence |
|---|---|---|---|
| 2 | `bidirectional_survivors.json`, `optimal_window_config.json` | NPZ, `train_history.json`, `holdout_history.json` | script exits 1 if any is missing (Validation loop) and preloads them; manifest `scorer_meta.json` same three |
| 3 | NPZ, `optimal_scorer_config.json` | + `train_history.json`, `holdout_history.json` | `preload_ramdisk` of all four under `set -e` (`run_step3_full_scoring.sh:68`, `:143`); manifest same four |
| 4 | `survivors_with_scores.json` | `optimal_window_config.json`, `train_history.json` | EXEC CMD `--window-results`, `--lottery-data`; `adaptive_meta_optimizer.py:9` "does NOT consume survivors_with_scores.json"; manifest same two |
| 5 | `survivors_with_scores.json` | + `train_history.json` | `meta_prediction_optimizer_anti_overfit.py:3362`, `:3364` (`required=True`) |
| 6 | — | — (kept empty, see below) | |

A missing input now fails with `Primary input missing: Step N inputs not found: [...]`
(`:609-614`, prefix `STEP_INPUT_FAILURE_PREFIX` `:117`). "primary input missing" is in WATCHER's
`PREFLIGHT_HARD_FAILURES` (`agents/watcher_agent.py:465`), so the step is **blocked**; before, the text
`Missing inputs: …` matched no hard keyword and WATCHER continued (SOFT). No WATCHER edit was needed
(test I-HARD runs WATCHER's real `_run_preflight_check` + `classify_preflight_failure`).

**Step 6 kept empty, on purpose.** I first listed `models/reinforcement/best_model.meta.json`.
That turned the certified gate `G7-GATING-UNCHANGED` red (`tests/test_preflight_gpu_probe.py:274-311`,
12/12 → 11/12), whose fixture uses Step 6 as "the step with no input files". Nothing is lost by leaving
it empty: WATCHER already blocks any step HARD when a manifest `required_inputs` file is missing
(`check_output_freshness`, `agents/watcher_agent.py:983-986`, applied `:2160-2170`), and Step 6's
manifest list is a superset. Step 6's survivor input also depends on `survivor_source` (scored vs
intersection, `prediction_generator.py:1607-1652`), so no single static list is right.

**Manifest mismatches found (reported, not changed — manifests are not mine):**
- `agent_manifests/reinforcement.json` `required_inputs` includes `reinforcement_engine_config.json`;
  Step 5's command does not take it and `meta_prediction_optimizer_anti_overfit.py` does not name it
  (`grep -c` = 0). WATCHER's freshness check will block Step 5 if that file is missing although Step 5
  does not need it. The file is **Step 6's** `--config` (run06r1b log `:6488`), and there it is
  optional: `prediction_generator.py:1622-1626` prints a warning and uses defaults if it cannot load.
- `agent_manifests/prediction.json` requires `forward_survivors.json` and `optimal_window_config.json`
  in every mode; in `--survivor-source scored` (run06r1b's mode, log `:6488`) the forward file is not
  read, and the upstream config is optional (`prediction_generator.py:161-170`, missing → defaults).

### F-3 — `gpu_cleanup.verify_gpu_health_after_cleanup` uses the preflight probe

`gpu_cleanup.py:347-403`: the `bash -lc "… rocm-smi … 2>/dev/null | grep -c … || echo 0"` command is
replaced by `preflight_check._build_gpu_probe_script()` (one ssh argument, `BatchMode=yes`) and
`_parse_gpu_probe()`. The result gains `status` (OK / UNAVAILABLE / ERROR) and `reason`; `gpu_count`
is a number only for OK, otherwise **None, never 0**; `healthy` only for OK with ≥1 GPU. Still advisory:
`post_batch_cleanup` returns True and only warns, now with the status (`:441-443`); the CLI prints
`UNAVAILABLE (reason)` instead of `0 GPUs` (`_health_text` `:406-410`, used `:507`). WATCHER does not
call this function (s109c report :233-234), so no pipeline behaviour changes.

## Tests

New suite `tests/test_step2_recheck_inputs_s109f.py`: 31 behavioural arms + 11 mutants. Fakes: PATH
shims for `ssh` (maps each host to a temp folder and runs only the re-check probe or the GPU probe;
any other remote command is logged and answered 0, so no real cleanup or mkdir runs), `scp` (logs
only) and `python3` (records the `scripts_coordinator.py` call, passes everything else to the real
interpreter). The Step 2 and Step 3 arms run the **real script text** between two markers (code push →
dispatch; allow-list → Phase 3) with `TFM_RIG_PROFILE=config`.

Run: `source ~/venvs/torch/bin/activate; TMPDIR=$PWD/tmp python3 -u tests/test_step2_recheck_inputs_s109f.py`
→ **`RESULT: 42/42`, `COMPLETION SENTINEL: PASS`** (final-text lane, `tmp/results2/final_test_step2_recheck_inputs_s109f.log`).
New since the restart: arm R-STUB (block loaded without `verify_ramdisk_files`: NOTE printed, rc 0,
lists unchanged, a deleted copy not refused).

Mutants (each must be applied, run, and turn its arm red; an exception is not a detection):

| mutant | arm turned red | how it showed |
|---|---|---|
| M-NOCMP — digest comparison removed | R-DIFF | changed copy kept, D=[] |
| M-NOREADY — `.ready` test removed | R-NOREADY | node kept |
| M-NOEND — end-marker test removed | R-TRUNC | truncated reply accepted |
| M-NOMOVE — refused node not added to the down list | R-MISSING | D=[] |
| M-SKIPALL — gate always skips | R-MISSING | node with the deleted copy kept, no WARNING |
| M-NOGATE — gate removed | R-STUB | the stub world refused a node, no NOTE |
| M-S2-BASE — Step 2 segment as at `1637ebe` | S2-MISSING | the CT with the deleted copy still dispatched |
| M-S3-BASE — Step 3 segment as at `1637ebe` | S3-MISSING | same |
| M-OLD-INPUTS — `STEP_INPUTS` as at `1637ebe` | I-STEPS | steps 2/3/4 lists differ |
| M-SOFTTEXT — failure text back to `Missing inputs` | I-HARD | WATCHER class SOFT for 2-5 |
| M-OLD-VERIFY — `verify_gpu_health_after_cleanup` as at `1637ebe` | G-NOBIN | `gpu_count=0` for no binary |

**Before / after.** Before = `tmp/base`, a worktree of `1637ebe` with s109c's three files (hashes
checked: `758caf3c…`, `9b18d84e…`, `231ebc80…`). After = this tree with the gate but before the `✓`
tag (`tmp/results/`). Final = this tree, final text, hashes below (`tmp/results2/`). Same venv,
3 lanes, one suite at a time per lane, `TMPDIR` and `--basetemp` inside my folder.

| suite | before | after | final |
|---|---|---|---|
| test_step2_recheck_inputs_s109f (new) | — | 42/42 | **42/42** |
| test_preflight_cleanup_r1_fixes (s109c) | 29/29 | 29/29 | 29/29 |
| test_preflight_gpu_probe | rc 0 | rc 0 | rc 0 |
| test_gate12_gpu_gate | rc 0 | rc 0 | rc 0 |
| test_s172_resolved_execution_set | PASS | PASS | PASS |
| test_step2_launcher_c1 | PASS | PASS | PASS |
| test_s57f_step23_fixup | 25 passed | 25 passed | 25 passed |
| test_s50c_c5_c1 | 8 passed | 8 passed | 8 passed |
| test_s43r_ramdisk_dispatch_profile | 2 passed | 2 passed | 2 passed |
| test_step2_b17_results_tree | 16 passed | 16 passed | 16 passed |
| test_item4_step2_reach | rc 0 | rc 0 | rc 0 |
| test_item4b_input_binding | 34/34 + 32/32 mut | 34/34 + 32/32 | 34/34 + 32/32 |
| test_s81b_stale_chunk_off | 29/29 + 19/19 mut | 29/29 + 19/19 | 29/29 + 19/19 |
| test_step3_stale_chunk_repro | 15/15 | 15/15 | 15/15 |
| test_item4c_history_binding | **68/68** + 41/41 red-on-base + 61/61 mut | **66/68** | **66/68** |
| item4c, probe copy with the set-aside below | — | — | **68/68** + 41/41 + 61/61 |

**The one red: item4c's two "off output unchanged" gates.** `G0.shell_full_off_identical` and
`G0.rd_correct_cache_off_identical_to_start` (`tests/test_item4c_history_binding.py:1798`, `:1266`)
require the Step 3 off-mode stdout to be byte-identical to the base, apart from the `[s81b]` lines
they already set aside (`:1260`, `:1781`). Rows, aggregate, ramdisk files and coordinator argv
were all equal; only stdout differed. The re-check runs in off mode **on purpose** (off mode is
where the CTs read `/dev/shm/prng/step3`), so its lines are new off-mode output. To show they are the
only difference, I ran a copy of the suite in a throwaway worktree (`tmp/probe`, not landed) with one
change: those two set-aside filters also drop lines containing `[s109f ramdisk re-check]`. Result:
**68/68, red-on-base 41/41, mutants 61/61** (`tmp/results2/probe_test_item4c_history_binding.log`).
I did not edit item4c's suite (not mine). The proposed change for its owner, in both places:

```
- if "[s81b]" not in l
+ if "[s81b]" not in l and "[s109f ramdisk re-check]" not in l
```

(s81b's precedent also checks its removed lines against an exact list; an owner may want the same
for these. Not done in the probe.)

**Not run:** `tests/test_s172_phase4_coordinator.py` (Gate 22 reads `git status --porcelain`; the
uncommitted files make it red until committed — the standing rule is to commit, never widen the
allowlist; s109c report :202-206 says the same). Worker-side suites that only mention
`_best_effort_gpu_cleanup` (`test_miner_no_torch`, `test_s172_phase3_worker`,
`test_rig_seam_probe_controller`) — that function is in the miner worker, not in `gpu_cleanup.py`.

## Files to land (and only these)

| file | sha256 (final) | at `1637ebe` |
|---|---|---|
| `preflight_check.py` (s109c + mine) | `0376fd13a362bb44b987ee7d5f0059ee894cbb0deeca0e52cc16952f5ba34230` | `cfbde94c71b66d07a613b4ef49dbc38088efdb4005d28899e5846c2f2c346730` |
| `gpu_cleanup.py` (s109c + mine) | `95cdea12881dff277b0d558935c51f3c0c99a873f8c4814385a4564fc2f7206e` | `369011d89fe93f35c59d20a312f70ac5778796d287719012f56acf5675f9a711` |
| `tests/test_preflight_cleanup_r1_fixes.py` (s109c, unchanged) | `231ebc80c0eee6a5ff65de77c17af10fc42f9751d39b7991df625f08705a888c` | — |
| `run_scorer_meta_optimizer.sh` | `514ddfb447d0488aba18feb11eb4ab9b8f05e6c67e41dd39d83056e0d6b3d241` | `8a02f1fe9a20b1477455684da2c678115ecf9b8726ba5ea53143ade84b3121a9` |
| `run_step3_full_scoring.sh` | `2ad9c887a92552b33d21ded532f09e2d5b4cde56b2fe1f02e35e0d589756693e` | `e7f55cbefaa4e97c6276ffffdabf1a10672b0d0e4c4d41ab6922f88b0267f731` |
| `tests/test_step2_recheck_inputs_s109f.py` (new) | `c0f39a80735fd86a5a3eea49dc510c0e9396b555d0c4b2b82d765fc4fee56e8f` | — |
| this report | — | — |

s109c's report travels with these (its own file). `preflight_check.py` and `gpu_cleanup.py` replace
s109c's versions (`758caf3c…`, `9b18d84e…`); land these, not those. **Landing these as they stand
turns item4c's two gates red** until its owner applies the set-aside above (or the lead does it in
the same landing). `scorer_trial_worker.py` was not changed.

Do not land `tmp/` (worktrees `tmp/base` and `tmp/probe`, suite scratch, logs). Both are registered
as git worktrees of my clone only; nothing points at the main tree.

**Proposed text for `docs/TODO_CONSOLIDATED.md`** (not edited by me):

> | R1-1 follow-up / s109c F-1 / F-3 (code) | Step 2 and Step 3 (off) re-read every node's `/dev/shm/prng/step2|3` copies by sha256 just before dispatch (after the code push / chunk copy); a node with a missing or changed copy gets a WARNING and no jobs, localhost or no-node-left stops with exit 3. Preflight `STEP_INPUTS` for Steps 2-5 now name the files each step opens; a missing one blocks HARD (`Primary input missing`). `gpu_cleanup` GPU verify uses the preflight probe (UNAVAILABLE, never 0). `docs/drafts/item7_v1/READY_STEP2_RECHECK_INPUTS_20261205.md` | READY to land with s109c's files together with the item4c set-aside (42/42 new; 13 touched suites unchanged before/after; item4c 66/68 → 68/68 with the two-line set-aside, report). Open: manifest `required_inputs` for Steps 5 and 6 (report F-1); first real reading of the re-check on the CTs at run 2. |

## Text for the WATCHER owner (not changed by me)

1. **No WATCHER change is required** for F-1: the new failure text carries the hard keyword
   `primary input missing`.
2. Optional, for clarity: add `"missing inputs"` to `PREFLIGHT_HARD_FAILURES`
   (`agents/watcher_agent.py:460-466`) so any future preflight text of the old shape also blocks.
3. Manifests: drop `reinforcement_engine_config.json` from `agent_manifests/reinforcement.json`
   `required_inputs` if Step 5 really does not read it (owner of the manifests / Step 5 to confirm);
   make Step 6's `required_inputs` follow `survivor_source` (scored: `survivors_with_scores.json`;
   intersection: `forward_survivors.json`) or drop the mode-dependent files from the static list.
4. s109c's suggestion still stands: log `result["status"]` and `result["nodes_unavailable"]` next to
   the cleanup count (`agents/watcher_agent.py:2047-2048`).

## UNVERIFIED

- That the re-check probe works on the real CTs (bash, `sha256sum`, `printf %q` quoting of
  `/dev/shm/prng/step2`). Tested only through the fake ssh, which runs the command in a local bash.
  **First real reading: run 2's Step 2 log**, which should show `✓ [s109f ramdisk re-check] Step 2: <CT>: 3 copies match the source files` for each CT and no `[NOTE] … skipped` line.
- The residual window. The probe is itself an ssh session. If a CT's user has no linger, closing the
  probe's session can remove the copies again after they were re-read. The guard for that cause is
  s109c's preflight linger check (blocks on `no` and on unreadable). The worker's `survivors_sha256`
  + collection gate remain the last line for Step 2; Step 3 off has no worker-side hash of the
  histories (its chunks are hashed), so there the re-check plus linger are the guards.
- Timing: one extra ssh per node per Step 2 / Step 3 run (not measured on the fleet). With no
  connect timeout (same as the preload), an unreachable node can delay the probe until ssh's own
  timeout; the preload would already have hit that node first.
- That `logind` RemoveIPC is the mechanism of run 1 (taken from the fix list, as in s109c).
- The Step 2/3 segment tests run with `TFM_RIG_PROFILE=config`; the proxmox map path inside
  `ramdisk_dispatch_config` is existing code, exercised by `test_s43r_ramdisk_dispatch_profile.py`
  and the step23 suites in the table, not by my arms.

## Questions for the owner

0. **Item4c's off-identity gates.** The Step 3 re-check runs in off mode, so it adds tagged lines to
   off-mode output. Land with the two-line set-aside in `tests/test_item4c_history_binding.py`
   (owner of that suite, or the lead in the same landing), or keep off-mode stdout identical by
   moving the re-check's success lines to stderr or a log? I recommend the set-aside: it follows
   s81b's precedent, and the lines are what run 2 needs to show.

1. **Step 6 preflight inputs:** keep `STEP_INPUTS[6]` empty (WATCHER's manifest check already
   blocks), or list the sidecar and have the owner of `tests/test_preflight_gpu_probe.py` move G7's
   fixture to a step with no inputs (e.g. Step 0)?
2. **Probe connect timeout:** accept the preload's convention (`ssh NODE "CMD"`, no timeout), or add
   `-o ConnectTimeout` to both the preload and the re-check together, with the fake-ssh helpers in
   `tests/test_step2_launcher_c1.py` updated by their owner?
3. **Step 5 / Step 6 manifests:** who corrects `required_inputs` (section F-1)?
