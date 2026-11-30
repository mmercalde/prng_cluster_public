# READY · Item 4b · Step 2 "on": each job is bound to its chunk bytes and its pin · 2026-11-29

Team Alpha task agent s12g. Worktree `/mnt/scratch/tfm_worktrees/sub/20261129-041051-s12g_item4b`
(= `/home/michael/tfm_worktrees/sub/…`), on main `435a46b` plus the item-4 landing set. Nothing was committed,
pushed or launched. No pipeline, WATCHER, relay, rig or ssh was used. No GPU (`CUDA_VISIBLE_DEVICES=""` on every
python command). TMPDIR was `/mnt/scratch/tmp_item4b/tmp`. Only synthetic data was used. The main tree was only read.
Every suite ran inside a private `/dev/shm` (user and mount namespace, `fix4b_logs/shmjail.sh.txt`). Section 6
covers what happened to the host `/dev/shm/prng`.

## Prior record

### 1. Searches run

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rln -i -E "chunk_sha256\|chunk-sha256\|chunk binding\|stale chunk\|pin_digest\|pin digest\|step2_binding"` | `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (worktree = main `435a46b`) |
| S2 | `/bin/grep -rln -i -E "scp .*\|\| true\|chunk transfer\|failed transfer"` | same scope |
| S3 | `ls` of main tree `docs/exchange/from_beta/`, `docs/exchange/to_beta/`, `logs/e2e_session/` for `item4`/`step2`; read `OWNER_RULING_item4_scope_20261128.txt` | main tree, read only |
| S4 | `/bin/grep -n -i -E "item 4b\|item4b"` and `"item 4\b\|step2_apply"` | `docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` |
| S5 | `/bin/grep -n -i -E "R6\|shared\|ramdisk\|/dev/shm"` | main tree `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md` |
| S6 | Read Beta X-ITEM4-STEP2 R1 in full (Q2, Q4, finding 2); `READY_ITEM4_FIX1_20261128.md` §7; `READY_ITEM4_FIX2_20261129.md` §1-2 | as named |

### 2. Documents that decide or record the subject

- Owner scope: Step 3 uses Step 2's seven scorer settings behind `step2_apply`, default off. Step 5 records
  the settings it trained on (`logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt:1`).
- Beta R1 Q2 (OBJECTION, LIVE): a stale chunk at a reused path is scored and stamped with today's config. Q4
  asks for chunk-byte binding verified at the reader, a stop or reroute on a failed transfer, a pin digest on the
  aggregate and on the Step 5 record, and an A-then-B acceptance fixture
  (main tree `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md`, Positions table, Q2, Q4).
- N1: a pin identity is not bound to the rows (`READY_ITEM4_FIX1_20261128.md` §7, first bullet). Beta reproduced it (Q2, ¶2).
- The shared `/dev/shm/prng/step3` dir is "already loaded" by file name only (`MAP_E2E_THIN_PATH_20261122.md:94`,
  `:159`). This is the history-staging risk that Beta's Q4 asks to "check on the same path".
- Beta finding 2 (the reach suite writes the host ramdisk) is fixed in test code by s12f
  (`READY_ITEM4_FIX2_20261129.md` §2).
- S1: one hit, `docs/exchange/to_beta/X-STEP1-SEARCH-CODE_R2_ALPHA_REPLY.md:117`. Read: it is a Step 1 search
  chunk, not this subject. S2 and S4 had no hits, so item 4b is not scheduled in TODO, BACKLOG or LEADS.

### 3. Labels

| Item | Label |
|---|---|
| B1 chunk binding (worker verifies bytes, transfer failure stops dispatch, aggregate refuses missing/stale/foreign results) | ALREADY RECORDED as a gap (Beta R1 Q2, Q4); the code is NEW |
| B2 pin binding (rows, aggregate sidecar, Step 5 record; Step 5 refuses another pin with equal config bytes) | ALREADY RECORDED (N1, FIX1 §7; Beta R1 Q2 ¶2, Q4); the code is NEW |
| History files at `/dev/shm/prng/step3` checked by name only | ALREADY RECORDED (`MAP_E2E_THIN_PATH_20261122.md:159`); not fixed here |
| A second session wrote the host `/dev/shm/prng/step3` at 04:43:52 (section 6) | ALREADY RECORDED by s12f (`READY_ITEM4_FIX2_20261129.md` Prior record 3); confirmed here independently |
| Anything that CHANGES A RULING | None |

### 4. Not searched

The host outside VM 101, ser8 archives, the private repository, project files not in the repository, the rigs,
and other agents' sessions. For those, only on-disk timestamps were read (section 6).

---

## 1. Setup

- At 04:11 I copied every file in `~/tfm_worktrees/_land_item4_v1/FILES.txt` (except FILES.txt) with `cp -p`. All 16
  code/test/doc files and all 26 `fix1_logs/` files match the sha256 in `READY_ITEM4_FIX1_20261128.md` §8.
- **The landing set changed after my copy.** At 04:12 s12f put FIX2 into `_land_item4_v1`. FIX2 changes only
  `tests/test_item4_step2_reach.py` (`593c18fe…`, preload redirect) and adds `READY_ITEM4_FIX2_20261129.md` and
  `fix2_logs/`. Its production files have the FIX1 sha256 (checked: the five source files in `_land_item4_v1` equal FIX1 §8).
  At the end I copied the FIX2 suite and docs in byte for byte. I did not edit the suite. I ran both versions
  (section 4).

## 2. What changed (all on the `step2_apply on` path)

The binding goes in its own row key, `metadata.step2_binding`. `metadata.step2` keeps exactly its item-4 shape
`{config_sha256, applied}`, so the reach suite's exact-stamp gate still holds.

**Shared checks, `utils/step2_config.py`** (section "item 4b binding", `:458` onward):
- `bind_jobs` (`:481`): generator side. It hashes each chunk file as written and appends
  `--chunk-sha256 <h> --step2-pin-digest <d>` to the job args. It also sets the job fields `chunk_sha256` and `step2_pin_digest`.
- `check_binding_args` (`:496`) and `verify_chunk_bytes` (`:506`): worker side. Both args must be present and 64-hex.
  The bytes read must hash to the job's sha.
- `binding_record` (`:515`): `{pin_digest, chunk_sha256}` on each row.
- `check_row_bindings` (`:520`): Step 5 side. Every row must carry the supplied pin's digest and a well-formed chunk sha.
- `check_aggregate` (`:548`): Step 3 aggregate side, before anything is written. It checks:
  - one pin digest across all jobs;
  - each job's args carry its own sha;
  - the local chunk still hashes to it;
  - the result file is present;
  - every row carries the job's `{pin, chunk}`;
  - the result seeds are the chunk's seeds;
  - no `chunk_*.json` result file belongs to no job.

**Generator, `generate_step3_scoring_jobs.py:425-436`:** after `generate_jobs` returns, and only under on, it
calls `bind_jobs(jobs, pinned.digest)` (`:430`). `generate_jobs` keeps its signature, so the e2e harness
signature check (`scripts/diagnostics/e2e_step3_harness.py:214-217`) is untouched.

**Worker, `full_scoring_worker.py`:**
- New args `--chunk-sha256` and `--step2-pin-digest` (`:600`, `:603`).
- At `:622-640`, before any work: if a delivery or either binding arg is present, the job must be fully bound.
  Binding args without `--scorer-config-json` are refused (`:631`). The worker reads the chunk bytes once (`:634`),
  verifies them (`:635`), and on a mismatch prints `Step 2 chunk refused`, exits 1 and writes no rows.
- It parses those same verified bytes (`:670`, via `_survivors_from_data`, `:186`, split out of
  `load_survivors_with_metadata`, `:176-183`, same logic). So there is no gap between the check and the read.
- It stamps `metadata.step2_binding` on every row (`:756-760`).

**Shell, `run_step3_full_scoring.sh`:**
- Phase 2, on only (`:240-245`): a failed `scp` prints `chunk transfer to <node> failed … stopping before dispatch`
  and exits 3. Off keeps `2>/dev/null || true`.
- Aggregate heredoc: it gets `STEP2_APPLY`. On only (`:357-370`), it runs `check_aggregate` before anything is
  written. A refusal exits 1, so `survivors_with_scores.json` is not written. On success it writes
  `survivors_with_scores.step2_binding.json`, holding `pin_digest`, `config_sha256`, per-chunk sha and row counts, and
  `aggregate_sha256` (`:461-473`).

**Step 5, `meta_prediction_optimizer_anti_overfit.py:3298-3319`:** after `check_scored_rows`, it calls
`check_row_bindings(…, pinned.digest)` (`:3307`). On refusal it exits 1 before fitting, as the item-4 checks do.
The record adds `rows_pin_digest` and `rows_bound_chunks` (`:3317-3318`), and `pin_digest` was already there. These
are added inside `data_context['step2']` after the fingerprint, so `fingerprint_hash` is unchanged.

**Off:** no off job carries the new args. No off code path calls the new functions. The aggregate checks only run
under `STEP2_APPLY == "on"`. This is gated (G0.*, section 3).

## 3. Gates: `tests/test_item4b_input_binding.py` (new)

**Result: 29/29 gates, 21/21 mutants KILLED, rc 0** (226 s standalone; 239 s in the chain; `fix4b_logs/suites/item4b.txt`).

**Fixture (Beta's acceptance fixture).**
- There are two synthetic NPZs, A and B, with 40 seeds each. Chunk 0 has the **same seeds** in A and B with other
  metadata, so only the bytes differ.
- The pins for A and B are built by the test from the documented format. They bind **equal config bytes**
  (`config_sha256 cd782b43…`) and have **different digests** (`442f9fee…` and `cae4e177…`). Gate P1 checks this.
- A is generated, staged, scored and aggregated. Then B is generated in the same tree, but its staging "fails",
  so A's bytes stay at the remote chunk path (gate P.fixture).
- In every run tree the ramdisk preload is a stub. The remote base and history paths are remapped into scratch.

| Gate | What it shows |
|---|---|
| G0.gen_off_identical | off: jobs file, both chunks and stdout equal the `435a46b` files; no `--chunk-sha256` |
| G0.worker_off_identical | off: 40 worker rows equal `435a46b`'s (timestamp removed); no binding key |
| G0.aggregate_off_identical | off: aggregate heredoc output bytes and stdout equal `435a46b`'s; no sidecar |
| G0.shell_off_identical | off `--dry-run`: stdout, jobs and chunks equal `435a46b`'s |
| G0.transfer_fail_off_unchanged | off with a failing scp: dispatch is still reached (today's behaviour) |
| G1.gen_binds | on: each job's `--chunk-sha256` = sha256 of its chunk file, `--step2-pin-digest` = pin B |
| G1.stale_chunk_worker_refuses | B's jobs on A's bytes: both rc 1, "chunk refused", no rows written |
| G1.aggregate_refuses_missing_all | no results: refused, "missing", nothing written |
| G1.aggregate_refuses_stale_results | A's results under B's jobs: refused before writing |
| G1.aggregate_refuses_stale_chunk0 | A's chunk-0 result (same seeds) + B's good chunk 1: refused by the row binding alone |
| G1.aggregate_refuses_partial | B's chunk 1 only (chunk 0's worker refused): refused, nothing written |
| G1.aggregate_refuses_extra_result | the bound results + a `chunk_0009.json` no job names: refused (control passes) |
| G1.aggregate_refuses_wrong_seeds | a bound result missing one row: refused |
| G1.step5_refuses_stale_aggregate | A's aggregate given to Step 5 with config + pin B (equal config bytes): rc 1, "pin digest", no `models/`, no study |
| G1.pass_with_B_bytes | B's bytes staged: workers rc 0, aggregate rc 0, Step 5 on rc 0 with sidecar |
| G1.worker_refuses_half_bound | delivery without binding, and binding without delivery: both refused, no rows |
| G1.transfer_fail_stops_dispatch | on, stub scp fails: rc 3, the stub coordinator never runs |
| G1.transfer_ok_dispatches | on, stub scp succeeds: dispatch reached |
| G2.rows_carry_pin_digest | 40 rows: `step2_binding` = {pin B, own chunk sha}; `metadata.step2` shape unchanged |
| G2.aggregate_carries_pin_digest | sidecar: pin B digest, config sha, `aggregate_sha256` = the written file, chunk shas = the jobs' |
| G2.step5_record_carries_pin_digest | `data_context.step2.pin_digest` = `rows_pin_digest` = pin B; `rows_bound_chunks` 2 |
| G2.step5_refuses_other_pin_same_config (N1) | B's rows, Step 5 given config + pin A, config bytes equal: refused before fit |
| G2.step5_refuses_unbound_rows | item-4 rows (stamp, no binding) under on: refused before fit |
| P0, P1, P.fixture, Z.worktree_unchanged, Z.dev_shm_prng_unchanged, Z.no_py_under_data | preconditions and hygiene |

**Mutants (each is one text change in a scratch copy; all KILLED, and each for the gate's own reason):**

| Mutant | Change | Gate turned red |
|---|---|---|
| CM_gen_no_bind | `bind_jobs(...)` → `pass` | G1.gen_binds (args x0) |
| CM_gen_bind_off_too | binding not gated on on | G0.gen_off_identical (off generator crashes) |
| CM_worker_no_verify | `verify_chunk_bytes(...)` → `pass` | G1.stale_chunk_worker_refuses (rc 0, rows written) |
| CM_worker_binding_ungated | worker binding branch `if True:` | G0.worker_off_identical (off refused) |
| CM_worker_binding_optional | binding checked only if all args given | G1.worker_refuses_half_bound (rc 0, rows) |
| CM_worker_no_row_binding | no `step2_binding` stamp | G2.rows_carry_pin_digest |
| CM_shell_scp_swallowed | on branch `{ scp … \|\| true; }` | G1.transfer_fail_stops_dispatch (dispatched) |
| CM_shell_on_gate_everywhere | scp stop applied under off too | G0.transfer_fail_off_unchanged |
| CM_agg_no_check | aggregate check `if False:` | G1.aggregate_refuses_partial (20 rows written) |
| CM_agg_no_check_stale | same | G1.aggregate_refuses_stale_results |
| CM_agg_check_off_too | check runs under off | G0.aggregate_off_identical |
| CM_agg_no_row_binding | row binding compare off | G1.aggregate_refuses_stale_chunk0 (written) |
| CM_agg_missing_ok | missing result → `continue` | G1.aggregate_refuses_partial (written) |
| CM_agg_extra_ok | extra-file check off | G1.aggregate_refuses_extra_result |
| CM_agg_no_seed_check | seed compare off | G1.aggregate_refuses_wrong_seeds |
| CM_agg_sidecar_no_pin | sidecar drops `pin_digest` | G2.aggregate_carries_pin_digest |
| CM_s5_no_pin_check | Step 5 skips `check_row_bindings` | G2.step5_refuses_other_pin_same_config (fit ran) |
| CM_s5_no_pin_check_stale | same | G1.step5_refuses_stale_aggregate (fit ran) |
| CM_s5_binding_any_pin | pin compare dropped | G2.step5_refuses_other_pin_same_config |
| CM_s5_unbound_ok | rows with no binding pass | G2.step5_refuses_unbound_rows |
| CM_s5_record_no_pin | `rows_pin_digest` not recorded | G2.step5_record_carries_pin_digest |

The first full run had 20 of 21 kills. One mutant was miswritten: `! scp || true` still takes the error branch.
Some mutant runs also overwrote shared test state, so a few kills came for the wrong reason. Both are fixed in the
suite. The run above is the clean one.

## 4. Other suites (one at a time, each in a private `/dev/shm`; script `fix4b_logs/run_suites.sh.txt`)

Found with `/bin/grep -rlE "meta_prediction_optimizer_anti_overfit|step2_config|full_scoring_worker|generate_step3_scoring_jobs|run_step3_full_scoring"` over `tests scripts` (`*.py`).

| Suite | Result |
|---|---|
| `tests/test_item4_step2_reach.py` (FIX1 version `2a34f13f`) | 74/74 gates, 25/25 mutants, rc 0, 240 s |
| `tests/test_item4_step2_reach.py` (FIX2 version `593c18fe`, the landing one) | **80/80 gates, 27/27 mutants, rc 0**, 204 s; host `/dev/shm/prng/step3` listing unchanged across the run (`suites/reach_fix2.txt`) |
| `tests/test_step2_launcher_c1.py` | 18/18 cases, 14/14 mutants, rc 0 |
| `tests/test_step2_worker_c2.py` | 10/10 gates, 10/10 mutants, rc 0 |
| `tests/test_step5_old_vmap_guard.py` (pytest) | 33 passed, rc 0 |
| `tests/test_prng_encoding.py` | rc 0 |
| `tests/test_ll_feature_settings.py` | 51/51, 15/15, rc 0 |
| `tests/test_benching_switch.py` | 30 passed, rc 0 |
| `tests/test_ch14_diag_wave1.py` / `wave2.py` | 37 / 37 passed, rc 0 |
| `tests/test_ch14_diag_land_defaults.py` | first run rc 124: it hit my 2400 s limit at load ~30 (3 PASS, 0 FAIL at the cut). Rerun alone with a 5400 s limit: **87/87, 9/9, rc 0, 1118 s** (`suites/ch14_land_rerun.txt`) |
| `tests/test_flag_model_binding.py` | 60 passed, rc 0 |
| `tests/test_ll6_inference_bundle.py` | 14/14, 13/13, rc 0 |
| `tests/test_ll8_attribution_cycle.py` | 30/30, 23/23, rc 0 |
| `tests/test_registry_ll_register.py` | 9/9, rc 0 |
| `tests/test_why_report_runner.py` | 35/35, 11/11, rc 0 |
| `tests/test_e2e_vote_harness.py` | 15/15, 17/17, rc 0 |
| `tests/test_selfplay_nn.py all` | 46/46, 59/59, rc 0 |
| `scripts/diagnostics/e2e_step3_selftest.py` | 18/18, rc 0 |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | **108/108, rc 0, 3885 s** |
| `tests/phase6/wall_ab_gate.py` | NOT RUN: it needs a real GPU (`:23`, `:570`) |

## 5. Limits and carried items

- **History files are not bound.** `train_history.json` and `holdout_history.json` are still read from
  `/dev/shm/prng/step3` by name. A stale copy there would score B's chunk against old histories. This is
  ALREADY RECORDED (`MAP_E2E_THIN_PATH_20261122.md:159`). It is not fixed here. The same binding pattern
  (sha in the job, checked at the reader) would cover it. That is a separate piece.
- **Reroute was not built.** On a failed transfer the whole on run stops (exit 3) rather than routing the job
  to a verified copy. The worker check is the second wall.
- The aggregate re-reads the result files after `check_aggregate` (small TOCTOU window, same process). Step 5
  re-checks every row's binding, so a swap in that window is refused at Step 5. That claim is from reading the code;
  no test covers that window.
- A refused aggregate leaves any older `survivors_with_scores.json` in place. A refused run exits nonzero
  (`set -e`). If Step 5 is then pointed at the old file, its rows must still carry the supplied pin's digest. A pin
  binds its NPZ sha, so rows from another generation are refused. Rows from the same pin and NPZ are the same data
  by construction. That last point is UNVERIFIED for non-deterministic chunking; chunking here is deterministic
  (`chunk_list`).
- **Rig deploy is needed.** Workers on rigs need the new `full_scoring_worker.py` and `utils/step2_config.py`.
  A rig with the old worker would reject the unknown `--chunk-sha256` (argparse), so an on run against stale rig code
  fails closed. UNVERIFIED on a rig.
- Carried from FIX1 §7, unchanged: N2, N3, N5 (error rows are stamped too, now also with the binding), N6, N7, N8,
  and `run_trial` ignores `use_legacy_scoring`.
- No attack agent has reviewed this build yet (CLAUDE.md "API-credit agents"). That is the lead's step before a Beta round.

None of this is a hit-rate result. It makes an on/off comparison attributable to the declared inputs. The
measurement that settles item 4 is walk-forward on back draws, off vs on, on the same unseen draws and the same `k`,
against `k/1000`.

## 6. `/dev/shm/prng`

- Before my runs (04:21): `/dev/shm/prng/step3` was empty, mtime 04:09:46 (`fix4b_logs/shm_before.txt`).
- After (07:29): it holds the reach suite's synthetic fixtures (4 files and `.ready`), all at 04:43:52
  (`fix4b_logs/shm_after.txt`). The NPZ sha is `00991883…`, the reach suite's fixture, and the config is the item-4
  fixture `cd782b43…`.
- **Not written by this session.** Every one of my suites ran in a private tmpfs `/dev/shm` (checked: inside the jail
  `/dev/shm/prng` does not exist). My reach run ended at 04:39:23. The write is 4 s after another session's reach-suite
  run dir was created at 04:43:50 (`/mnt/scratch/tfm_scratch_gradefix4/moved_out/logs/test_item4_step2_reach`,
  worktree `20261129-041025-s11i_gradefix4`, which holds the unfixed suite). s12f reports the same
  (`READY_ITEM4_FIX2_20261129.md` Prior record 3).
- I did not touch the directory: no writes, no deletes. Cleaning it is for the lead or owner. It holds only synthetic
  fixtures and a `.ready` sentinel. A live Step 3 preload would see `.ready` and these file names and skip loading, by name
  (`ramdisk_preload.sh:104-112`, the recorded by-name check).

`data/` was moved out at the end to `/mnt/scratch/tmp_item4b/data_moved/data/`. No `.py` remains under `data/`.
Suite scratch under `logs/` is git-ignored.

## 7. Landing file list (sha256; changed and new in this pass only)

Changed in this pass (on top of the item-4 landing set):

    79442f492b4537aef6a09d1f5e7335c6c85b8f3d79c8c1726ecf2357d72acd5d  full_scoring_worker.py
    d31f5419cb9e43d0e89d3112862b7e549e925c537326507d98d03b21a7949355  generate_step3_scoring_jobs.py
    8cff3662a03b3bb6499b76cf636270659356197faefed9d88c8e5d9e3708fde1  meta_prediction_optimizer_anti_overfit.py
    6fe5200981ad06cd8811db717c549969b14ea33af8a90a6232d975f2c2dfaa02  run_step3_full_scoring.sh
    c7bdf366e330bacdd6dac9cab13b9467518d80b81dfcf5fe1e43b48dcdbb546b  utils/step2_config.py

New:

    67b9607bb54064ab021bf42d65889c08a1ee0522c0fdec367e557026552476fa  tests/test_item4b_input_binding.py
    (this file)                                                        docs/drafts/item4_v1/READY_ITEM4B_20261129.md

Not changed here: `tests/test_item4_step2_reach.py` = the landing set's FIX2 copy (`593c18fe…`). All other landing
files equal `_land_item4_v1`.

Evidence `docs/drafts/item4_v1/fix4b_logs/` (new):

    059a6b7991d27001b52438506f8e15c5f08eaa71a89c1ea473b3e29adadc8cda  run_suites.sh.txt
    7adeb10f209b825d53c54e99d717ec6aa166241bfaa35cc1eb60e21802eb739b  shm_after.txt
    1dea6bdf01f2cadd919ab2f98a46e00466aa6d4e5d08fdaddfe68bad36fd9287  shm_before.txt
    79b30c6211178f84fca0b0afd11c2d4b2143f4f701db041c5b7c6b43345339f2  shmjail.sh.txt
    544ea2b36ff71a9b12637c9fab3bd13a83c7cf0bfbc5e14082b46e3c8dbf6845  suites/benching.txt
    32a03a6f4dbbd47d385f083c2d56579dc7d126b866ce174a59b844312d0291fd  suites/c1.txt
    7b0f67b72fdb67ddda4292e15db1d2170b57a2ca6b33e180938830bf6334c369  suites/c2.txt
    c6c83ff90de8af921fdc4fca102d657c78a94a59d20db69d8df558039e47bb9f  suites/ch14_land_rerun.txt
    05ae6bdfa8445050eae9cef1e49c8b3e7c46053e9b5ccd6791f2d939d9a13515  suites/ch14_land.txt
    e9d9880b50945e5109305f1695f67743d9fba616afb6c5ca36fbb060a72912dc  suites/ch14_w1.txt
    6be5d8bd74015f07c6f9749b430f1993da8af49affb019d1366ce4db6ca500f9  suites/ch14_w2.txt
    4a61631eb59de406177cf2d7fdde229fcd728df70db161861a9a21571ea33082  suites/e2e_step3.txt
    e1cbd78ddd0de98d44c5e559a9519be9cc4d0fcb5b8a166a55c75f7b4a91fcba  suites/e2e_wf.txt
    7f10eec11d9a93d503b4218cea51853fd682ee323f782c5c6ed03c9add8924cf  suites/flag_bind.txt
    7b19bad44875fb24b89c8c2790839d1bc820fe8328a073f7e03d02c7b15bfd6f  suites/item4b.txt
    73de475ff5843332d8f5404fef48aaade1bcfa6bf9b133d4b5628a194c6ab6ac  suites/ll6.txt
    a5ffff450375703d9f0c63b8ec8b6c7539e6b9c37502acec0a5db7ded2eb502b  suites/ll8.txt
    7a5564c9e8ff2a83873acb6f128368473691ee9e5f251949cf2c90a769445993  suites/ll_fs.txt
    e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  suites/nohup.txt
    5638f11507ae27b33f857e03f02a444113c829a70b9a2f740ec263f686125905  suites/prng_enc.txt
    e8ee73690f6a0a4dbf56feb00cb6afc569bb5a616df8ca3f8a0d11fb4fda121a  suites/reach.txt
    53b610167548f91f9b7151c2d814e087dd2c5548dfe3d3884f4b34d17f5f225d  suites/reach_fix2.txt
    32fd450a327ef2f180d0d7d43db439061f14f2c679fdbf39a06e1e8e591cfe73  suites/registry.txt
    62c971e013f6072dc9fb1b00160de2753e7263f131feeb9b37c6fabc859c3e48  suites/selfplay_nn.txt
    7c0507794ce3689bae2d09925893b22a9252b5c947e1633fd6251bf108baf25f  suites/summary.txt
    33a8601dd6ed25c96708c0e113ec036a1a1bee54398497eb5674d2b3b069123b  suites/vmap_guard.txt
    2a96b423ff1efe56b47b22472a1e3e39a7f014cfcc8576d63457aa0241d6d543  suites/vote.txt
    02cca4c75eb0e21ce935ac721f52f4d6b7ccc6152fe54427221dafe54354f64e  suites/why_runner.txt
