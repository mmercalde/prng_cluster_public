# PROOF: final hash-policy landing patch on main 71fc169

Agent s72p, 2026-12-03. Team Alpha proof. Worktree
`/home/michael/.local/state/api-agents/worktrees/20261203-011900-s72p_hashfinalproof` (HEAD `71fc169`,
clean apart from this folder). Lanes under `/mnt/scratch/s72p_lanes/`. No code was changed.

## Prior record

### 1. Searches run

Read only, in the main tree `~/distributed_prng_analysis` at `71fc169`:

```
SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"
/bin/grep -rli -E "HASH_LAND_FINAL|HASH_LAND_ON_71fc169|HASH_R5_FIX|s72p|s70p" $SC     # no hits (rc 1)
/bin/grep -rli -E "X-HASH-POLICY|hash.policy" $SC                                       # 4 hits, below
/bin/grep -n -i hash docs/TODO_CONSOLIDATED.md ; sed -n 51p docs/TODO_CONSOLIDATED.md
/bin/grep -n -i hash docs/exchange/LEDGER.md
```

Also read: s71f `READY_HASH_R5_FIX_20261203.md` (in full); the owner ruling
`logs/e2e_session/OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` (main tree, read only);
CLAUDE.md.

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Landing this chain if verified | `logs/e2e_session/OWNER_RULING_hash_chain_and_headpin_land_20261202.txt`: "Yes, if you have verified the wo rk I authorize you to land" (typo as in the file). Its Alpha note: only Michael commits, through `scripts/owner_land.py` |
| Beta round 1 on the hash policy | `docs/exchange/LEDGER.md:107` (X-HASH-POLICY R1, REVIEW RECEIVED; Q10 OBJECTION (LIVE)); `docs/exchange/from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md`; request `docs/exchange/to_beta/X-HASH-POLICY_R1_ALPHA_REVIEW_REQUEST_code.md` (hits; not re-read here) |
| R5 fix contents, FOR BETA list, recorded-not-fixed items | s71f READY §1-§6 |
| C4: Step 6 re-reads after the check | `docs/TODO_CONSOLIDATED.md:51`, open |
| Input patch 1 (R2+R3+R4 and earlier hash patches on 71fc169) | s70p worktree `docs/drafts/hash_policy_v1/land71/` (no tracked record found; s70p's full-suite proof still running per the task) |

### 3. Labels

| Item | Label |
|---|---|
| One combined patch on 71fc169 (input 1 + R5 fix), its apply proof and three-suite run | NEW (proof only) |
| R5 fix H1, H3, H4 | ALREADY RECORDED (s71f READY §1-§3) |
| H2, S5, A4/C4, A6, non-path TypeError | ALREADY RECORDED, not fixed (s71f READY §6 items 6-10; TODO :51) |
| The e2e suite's LightGBM wrapper logs `backend: gpu` (observation below) | NEW as an observation; same count in s71f's lane B log |
| Anything that changes a ruling | None |

### 4. Not searched

The host beyond the named reads; ser8 archives; the private repository; project files outside the
repository; rigs. The s70p full-suite proof was not read (still running). No GPU/OpenCL run asked for.

---

## 1. Apply table

Clone 1: `git clone --shared ~/distributed_prng_analysis /mnt/scratch/s72p_lanes/build`,
`git checkout --detach 71fc169` (HEAD `71fc1693b0d5…`, 0 changed files before apply).
Log `logs/setup_build.log` sha256 `575ff237cbe88243711836d4d718a07b3f6993833870b24055ca5782b2448aeb`.

| Order | Patch | sha256 | `git apply --check` | `git apply` |
|---|---|---|---|---|
| 1 | s70p `land71/HASH_LAND_ON_71fc169_20261202.patch` | `494bc60863839f067569f4c26cb1d8baeb87d3e43eba351ee0d9ac2c8371d509` | rc 0 | rc 0, no warnings |
| 2 | s71f `r5fix/HASH_R5_FIX_20261203.patch` | `4b0efb0d43f865143db4f24ed32691833c6aa8bca95e9da4dec3f4a25b3ffb07` (matches the task's `4b0efb0d`) | rc 0 | rc 0, no warnings |

Both applied cleanly. No hand-merge.

**Output patch.** The two new test files were marked with `git add -N` in clone 1, then
`git diff --binary 71fc169 > HASH_LAND_FINAL_71fc169_20261203.patch`.

- File: `docs/drafts/hash_policy_v1/final71/HASH_LAND_FINAL_71fc169_20261203.patch`
- sha256 `16cbc6de49e9b3e523b1a45af987e967f674d9d0fd2eacf8c9184e65c2830747`, 258,011 bytes
- 19 files, 3623 insertions, 109 deletions:

| File | + | - |
|---|---|---|
| `adaptive_meta_optimizer.py` | 44 | 9 |
| `chapter_13_diagnostics.py` | 61 | 27 |
| `draw_ingestion_daemon.py` | 28 | 9 |
| `meta_prediction_optimizer_anti_overfit.py` | 17 | 3 |
| `prediction_generator.py` | 248 | 28 |
| `scripts/diagnostics/e2e_vote_harness.py` | 10 | 0 |
| `selfplay_orchestrator.py` | 51 | 2 |
| `tests/test_1b_step6_nn_refusal.py` | 3 | 1 |
| `tests/test_ch14_diag_land_defaults.py` | 3 | 0 |
| `tests/test_e2e_vote_harness.py` | 108 | 0 |
| `tests/test_grading_code_gates.py` | 38 | 2 |
| `tests/test_grading_link.py` | 45 | 0 |
| `tests/test_hash_fields_b7_b9_b10_b11.py` (new) | 1111 | 0 |
| `tests/test_hash_policy_b1_b6.py` (new) | 1665 | 0 |
| `tests/test_item4_step2_reach.py` | 3 | 0 |
| `tests/test_item4c_history_binding.py` | 3 | 0 |
| `tests/test_ll6_inference_bundle.py` | 51 | 2 |
| `tests/test_selfplay_nn.py` | 25 | 0 |
| `window_optimizer.py` | 109 | 26 |

None of these is in the owner-by-hand set (`watcher_agent.py`, `agent_manifests/`, `miner/`,
`gate12_launch.sh`). Note: this list is wider than s71f READY's landing list (5 files). The extra
14 files come from input patch 1 ("the earlier hash patches"); this proof does not re-review them.

**Second-clone apply proof.** Clone 2: `/mnt/scratch/s72p_lanes/proof`, same clone and checkout,
HEAD `71fc1693b0d5…`. `git apply --check` rc 0, `git apply` rc 0, 17 modified + 2 new files. All 19
files `cmp`-equal to clone 1. Log `logs/setup_proof.log` sha256
`a7d3b48a096858fce4f3c09a81a2c4a47b6a235d7105ffb2925b4799357890cd`.

Cross-check: `prediction_generator.py`, `tests/test_hash_policy_b1_b6.py` and
`tests/test_e2e_vote_harness.py` in clone 2 are `cmp`-equal to s71f's worktree copies (the R5 files).

## 2. Results table

All in clone 2, side by side, once each. `source ~/venvs/torch/bin/activate`,
`CUDA_VISIBLE_DEVICES=""`, `nohup`, each with its own WORK/out folder. Waits on PIDs. Load average
was about 90-98 at launch (other agents running). Logs in `/mnt/scratch/s72p_lanes/logs/`, copies
with the same sha256 in this worktree's git-ignored `logs/s72p_lanes/`.

| Suite | WORK / out | Gates | Mutants | rc / time | Log sha256 |
|---|---|---|---|---|---|
| `tests/test_hash_policy_b1_b6.py --jobs 8` | `proof/logs/test_hash_policy_b1_b6` (fixed in the suite, inside clone 2) | **12/12 PASS** (B1 B2 W2 W2R B3 B4 B5 B5POST W3 W4 B6 ENC) | **54/54 red** (incl. MS5, MS8) | started 01:19:35, PID gone by 01:38:54 (about 19 min) | `c09e0e115ed55903f689ae243ae473bc5fb58667465099b71e925be7e3707a7b` |
| `tests/test_e2e_vote_harness.py --out-root /mnt/scratch/s72p_lanes/e2e_out2` | `e2e_out2` | **16/16 pass** | **18/18 killed** (incl. M27) | 178.8 s | `f53a0aab146bfa8bf1e800986b29d2314edae1e6f847065b60fad855b7771cd6` |
| `tests/test_hash_fields_b7_b9_b10_b11.py --out /mnt/scratch/s72p_lanes/fields_out` | `fields_out` | **7/7 PASS** | **41/41 KILLED** (incl. MQ4, MQ5, MG1, MG2) | "RESULT: ALL PASS, ALL MUTANTS KILLED" | `1ce0ce1e9ebef72627ea05b05d3493c80519c51e4a27921afa5e8fcceae4b3f1` |

Details:

- b1_b6 W4 has 30 cases (parsed from log line 10), the same count as s71f lane A. All 30 report a
  result. They include `import_syntax_*`, `import_runtime_*` (R5 H1), `import_none_*`,
  `import_empty_*`, `fifo_writer_*`, `parent_noexec_*`. Final line (log line 96):
  `gates: 12/12 PASS; mutants red: 54/54`. 54 lines start `RED `; none `GREEN`/survived.
- `MS8_import_narrow` red on W4 (log line 84); `MS5_import_swallow` red on W4 (log line 80).
- e2e G6CK (log line 158): `subprocess, import_syntax: [H6] FAIL-CLOSED exit 2`,
  `subprocess, import_runtime: [H6] FAIL-CLOSED exit 2`, plus in-process, subprocess and control.
  Last line: `[selftest] gates 16/16 pass, mutants 18/18 killed, 178.8s`.
- After the runs, clone 2 still shows only the 19 patched files in `git status --short`.

## 3. Failures and deviations

1. **e2e first attempt refused to start.** I had pre-created `/mnt/scratch/s72p_lanes/e2e_out`.
   The suite requires its `--out-root` not to exist (`tests/test_e2e_vote_harness.py:1533`,
   `mkdir(exist_ok=False)`), so it exited with `FileExistsError` before any gate. Log kept as
   `logs/e2e_attempt1_outroot_exists.log`, sha256
   `07545b26f3cae3c06f02370015ca48e5d8912c505795aec575ca27c7da891a39`. I removed the empty folder
   and re-ran once with a new path `e2e_out2`. The result in §2 is that re-run. This was my setup
   error, not a code failure. The e2e run therefore started about 2.5 min after the other two.
2. **Observation (not a failure).** The e2e log has 33 lines
   `LightGBM initialized with backend: gpu, device_id: 1` on model loads. `CUDA_VISIBLE_DEVICES=""`
   does not hide OpenCL. The wrapper picks `gpu` when a device string is passed
   (`models/wrappers/lightgbm_wrapper.py:152-157`). The log has no training lines and no
   "OpenCL GPU backend verified working" line. Whether an OpenCL context was opened is UNVERIFIED.
   s71f's lane B log (`/mnt/scratch/s71f_lanes/logs/laneB_e2e.log`) has the same 33 lines, so this
   is the suite's existing behaviour, not new in this patch.

No gate failed. No mutant survived.

## 4. Not done

- No Beta or Gemini relay. Nothing committed or pushed. Nothing written in the main tree.
- The other suites touched by the patch (`test_1b_step6_nn_refusal`, `test_ch14_diag_land_defaults`,
  `test_grading_code_gates`, `test_grading_link`, `test_item4_step2_reach`,
  `test_item4c_history_binding`, `test_ll6_inference_bundle`, `test_selfplay_nn`) were not run here.
  That is s70p's full-suite proof (still running; not read).
- These are plumbing gates. Nothing here measures TFM's hit rate. No verdict about TFM.
