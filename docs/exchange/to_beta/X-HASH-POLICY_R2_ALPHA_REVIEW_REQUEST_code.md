# X-HASH-POLICY R2 — Team Alpha pre-commit code review request

2026-12-03 PST. Round 2 of thread X-HASH-POLICY. It answers Beta's R1 review
(`docs/exchange/from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md`; ledger `docs/exchange/LEDGER.md:107`, REVIEW
RECEIVED, Q10 OBJECTION (LIVE)). Drafted by s73b; full-suite section filled and reviewed by Alpha.

Review class: **BEFORE COMMIT**. Step 1 (`window_optimizer.py`), Step 6 (`prediction_generator.py`), the
Step 5 sidecar reader, the selfplay emit, Chapter 13 diagnostics, the ingestion flag and `ml_meta`. These
are the launch path and the records for runs that count (CLAUDE.md "Beta reviews").

Base: main `71fc169` (`71fc1693b0d5a53b63d2d74597e8355b3a36f803`). R1's base was `d6b4235`. Since then
main gained `2b71e40` (the Step 2-3 batch V2) and `71fc169` (the WATCHER hand-down).
Main moved again on 2026-12-03 03:13 to `abb7bc2` (two test pins and one TODO line). The candidate also
applies there: `git apply --check` rc 0 (see "Full-suite proof").

Candidate: one patch, `HASH_LAND_FINAL_71fc169_20261203.patch`, sha256
`16cbc6de49e9b3e523b1a45af987e967f674d9d0fd2eacf8c9184e65c2830747` (258,011 bytes, 19 files), in
`~/.local/state/api-agents/worktrees/20261203-011900-s72p_hashfinalproof/docs/drafts/hash_policy_v1/final71/`.
Built by s72p from the s70p land patch (`494bc608…d509`) plus the s71f R5 fix (`4b0efb0d…fb07`). sha256
re-checked by s73b. s73b applied it to a fresh `git clone --shared` at `71fc169`
(`/mnt/scratch/s73b/tree`): `git apply --check` rc 0, `git apply` rc 0, 17 modified and 2 new files.
The table gives each file's sha256 after that apply. **All file:line anchors below are in that tree.**
"R1" means the file's hash equals the R1 table. "changed" means it differs. "new" means the file was not in
the R1 candidate.

| sha256 | file | vs R1 |
|---|---|---|
| 82b004b674dcb277b6bfd5a9ab555366b88dd26f9ce5b423049f09e8097dd6b4 | adaptive_meta_optimizer.py | R1 |
| 7cbad2a864ac85737a2894ed0f48e24fa25caa80424bc9a37fe7393f2cb85d2c | chapter_13_diagnostics.py | R1 |
| 9be36a062fd5ff16366b77d5a51aa5a5ea6f1c8c7436889f4b45c577727904d4 | draw_ingestion_daemon.py | R1 |
| 9cfd65d7b8998f7de2382b3ee718d3c53cc97bc99daad1bba3fa0c0d5365d498 | meta_prediction_optimizer_anti_overfit.py | R1 |
| f16a25839821cc76b0ffd79e13b597a45ef87fcad28d82b69af59ff2f1ca6859 | prediction_generator.py | changed |
| 3f2574f924ad839a1103e9c63a0c45c928fdcad449b59167452069290174f919 | scripts/diagnostics/e2e_vote_harness.py | new |
| ecdd3bc41ed486d404744f1d9fdd584563b33e7fd28b90a0e6232cf6f8293b51 | selfplay_orchestrator.py | R1 |
| 8c6b4a2f740afe1e6e3c8f10d98656f2f9a8980aae620ee7669a10b6ff99003c | tests/test_1b_step6_nn_refusal.py | R1 |
| 4c64b52d1510c9b53537472f598f249760218a00e97dc8e15272a9366952a1db | tests/test_ch14_diag_land_defaults.py | R1 |
| c1b16327264095b396e7f999900a319f77b17337bc9e855d509a253bafe98d6d | tests/test_e2e_vote_harness.py | new |
| 43decf987ed2114162c587164e44ee5de4266b7f1b6421fa83e899729204e916 | tests/test_grading_code_gates.py | changed |
| 11de609fdbf865dc5f0104a5a5c765aa817b692144409a8c1c7babbcae714cd1 | tests/test_grading_link.py | changed |
| 73093289538f45b92a4f294460ae957e69c0ea80fac5b5dff13ed6286db7f6be | tests/test_hash_fields_b7_b9_b10_b11.py | changed (new file) |
| 26d110ded3039d066e037c25809dac73dece304f1a41bf8c7fa30efc62c10eaf | tests/test_hash_policy_b1_b6.py | changed (new file) |
| 89e53343976a021db6881b628ab189e94709d38b75c2ae4460e9071a305726f3 | tests/test_item4c_history_binding.py | R1 |
| 049c91974bf2d3a10dc4720f5790c9e6365bd361a72acf3f0ed1d4cbff58ac5e | tests/test_item4_step2_reach.py | R1 |
| e44229ac5d7bbafb0e5762170dc6f6ef43453c902563c1c6f9291f19108a8fad | tests/test_ll6_inference_bundle.py | R1 |
| b151bb75a4d3a165321405c92948516b6d06728335f02f2ead590a8864969e45 | tests/test_selfplay_nn.py | R1 |
| 9595e2daf2c37b597290b852c5dcb9e0ec9f40a2b44b9e58b477438e9e472273 | window_optimizer.py | R1 |

No file is in the owner-by-hand set (`agents/watcher_agent.py`, `agent_manifests/`, `miner/`,
`gate12_launch.sh`).

## Owner authority (verbatim, `~/distributed_prng_analysis/logs/e2e_session/`, read only)

- `OWNER_RULING_file_hash_policy_20261202.txt:3` (07:48): "it should be apolicy as hash's can be traced
  and fo an automated learning code being able to trace files is important".
- Same file `:10` (07:55): "the wording is correct BUT i dont want a complete rewrite of the entire code to
  implment it. task an agent to check". `:14` (09:47): "yes, if your plan fixes the major issues do it".
- Same file `:18-20` (10:57): Q1 "yes", Q2 "yes", Q3 "Fail". `:23` (10:59): "yes-- proceed". `:24` (11:20):
  Step 6 refuses a mismatched checkpoint in intersection mode, "YES". `:25` (11:16): one TODO line per open
  hash item, "agreed". `:27` (11:56): "yes" to (1) Step 1 fails on changed dataset bytes and (2) Step 6
  named refusal for a missing recorded model.
- `OWNER_RULING_hash_chain_and_headpin_land_20261202.txt:1` (21:21): "Yes, if you have verified the wo rk I
  authorize you to land". Context in the same file (`:2`, Alpha's words): the go covered an attack agent on
  HASH_R2_FIX, a fresh-copy rerun at 71fc169 with and without the hash patches, "then the X-HASH-POLICY R2
  request to Beta if both clean". `:3`: only Michael commits, through `scripts/owner_land.py`.

## Prior record

**Searches run** (2026-12-03, main tree `~/distributed_prng_analysis` at `71fc169`, read only). Scope
`SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"`:

| # | Command | Hits (read) |
|---|---|---|
| S1 | `/bin/grep -rli -E "X-HASH-POLICY\|hash.polic" $SC` | the R1 request and review, `LEDGER.md` (row `:107`), `X-STEP23-BATCH_R1_ALPHA_REVIEW_REQUEST_code.md` (the shared landing order) |
| S2 | `/bin/grep -rli -E "HASH_R[2-5]\|HASH_LAND_FINAL\|_CheckpointIdentityRefusal\|_boundary_checkpoint_sha256\|B5POST\|G6CK" $SC` | none. The R2-R5 work is uncommitted drafts |
| S3 | `/bin/grep -n -i hash docs/TODO_CONSOLIDATED.md`; `sed -n 51p` | `:43`, `:46`, `:58` (other items, landed or recorded); `:51` C4, Step 6 re-reads after the check, OPEN, a precondition of counted use. No row for the hash-policy open items owed under the 11:16 "agreed" |
| S4 | `ls docs/exchange/to_beta docs/exchange/from_beta \| grep -i hash` | only the R1 request and R1 review. No R2 file exists |
| S5 | `/bin/grep -n -i -E "segfault\|lightgbm.*opencl\|backend: gpu" docs/LEADS.md docs/BACKLOG.md docs/TODO_CONSOLIDATED.md` | none |
| S6 | `/bin/grep -n -E "RUNTIME_DATASET\|CONTRACT_SELFPLAY_CHAPTER13" docs/PROJECT_FILE_CATALOG.md` | `:346` (provisioning contract; its static `expected_sha256` superseded, `:942`), `:350` (selfplay / Chapter 13 authority, RATIFIED) |

Read in full this session: the R1 request and the R1 review; `RELAY_PROTOCOL.md`; `AGENTS.md` §5; the two
ruling files; the R2-R5 READY reports (s64f, s67f, s69f, s71f); the three attack reports (s66x, s68x,
s70x); the s72p proof. The two documents in Beta's Finding 1 were found in the catalog (S6). Their text
was **not** re-read here.

**Labels.**

| Item | Label |
|---|---|
| Beta Finding 2 / Q10 fix (checkpoint boundary check) | ALREADY RECORDED as a finding (R1 review). NEW as code |
| Beta Finding 3 / Q17 fix (B6 records the config files) | ALREADY RECORDED as a finding. NEW as code |
| Q13 and Q14 gates | ALREADY RECORDED as suggestions (R1 review). NEW as tests |
| Attack findings A1-A7, S1-S6, H1-H4 | ALREADY RECORDED in the three attack reports. Fixes NEW as code |
| H2, S5, A4/C4, A6, the non-path TypeError | ALREADY RECORDED (C4: `TODO_CONSOLIDATED.md:51`; the rest: s71f READY §6 items 6-10). Not fixed |
| LightGBM "backend: gpu" log lines | ALREADY RECORDED as an observation (s72p §3.2) |
| Anything that changes a ruling | None |

**Not searched:** the host beyond the ruling files and the named scratch trees; ser8 archives; the private
repository; rigs and Proxmox hosts; project files not in the repository; live run state.

## Answers to R1

Gate and mutant names are in `tests/test_hash_policy_b1_b6.py` (abbreviated `B16`) unless named. "s72p"
logs are in `/mnt/scratch/s72p_lanes/logs/`, run on this exact patch: `b1_b6.log` `c09e0e115ed55903f689ae243ae473bc5fb58667465099b71e925be7e3707a7b`,
`e2e.log` `f53a0aab146bfa8bf1e800986b29d2314edae1e6f847065b60fad855b7771cd6`, `fields.log`
`1ce0ce1e9ebef72627ea05b05d3493c80519c51e4a27921afa5e8fcceae4b3f1` (sha256 re-checked by s73b).

| R1 item | Beta | What changed | Where (patched tree) | Gate / mutant | Log |
|---|---|---|---|---|---|
| Finding 1 (prior record missed two contracts) | ALREADY RECORDED | This prior record cites both (S6). Not re-read | `docs/PROJECT_FILE_CATALOG.md:346,350` | — | — |
| Q1 G17, Q2 S5, Q4 B4 allowances, Q5 DEF-KEYS, Q7 M7, Q8 seal digest, Q9 exit 1, Q11, Q12, Q16 | NO OBJECTION | Nothing in these. Files R1-identical except as noted. Seal digest at `prediction_generator.py:1763-1764` | `tests/test_grading_link.py:1502-1506`; `tests/test_grading_code_gates.py:582-602`; `tests/test_selfplay_nn.py:1225-1232`; `window_optimizer.py:767-772` | unchanged | s72p (b1_b6 only); others: see Q10 below |
| Q3 G19 / s1_defaults | NO OBJECTION | The exact role lists gain `step6_config`, `upstream_config` first (Finding 3 fix) | `tests/test_grading_link.py:1447`; `tests/test_grading_code_gates.py:463` | G19, s1_defaults | s64f `C_grading_link.log` `eb35a8ae…c36616`, `E_code_gates.log` `7f77cbc3…c3fdf` (R2 code, base `d6b4235`) |
| Q6 G-STEP6-SAME, ll6 set-aside | NO OBJECTION | Unchanged. Their Step 6 runs pass a config that never exists, so no config entry is recorded | `tests/ll6_step6_runner.py:71`; `tests/test_ll6_inference_bundle.py:274` | G-STEP6-SAME, ll6 G2 | s64f `D_selfplay_nn.log` `f962158d…17026`, `B_ll6.log` `e2e00302…46680` |
| **Q10 / Finding 2** | **OBJECTION LIVE** | Step 6 hashes the checkpoint **before the loader** and refuses a mismatch by name, with retirement, exit 1, both modes. The R3-R5 fixes widen this to any checkpoint it cannot hash | `prediction_generator.py:275` (refusal class), `:282-312` (non-blocking hash), `:443-481` (boundary), `:1204-1211` (retire + refusal), `:1788-1792` (main) | W4 cases `truncated`, `wrong_format`, `foreign`, `missing` (`B16:1012`); MT1 `:333`, MT2 `:336`, MT3 `:340` | s72p b1_b6: 12/12, 54/54 |
| Q13 (P2-1) | SUGGESTION | Added: the frozen dataset removed after the freeze | `B16:550` (child), `:707-719` (case) | W2; MW2_unreadable `B16:329`, anchored at `window_optimizer.py:767-768` | s72p b1_b6 |
| Q14 (P2-2) | SUGGESTION | Added: a live-writer FIFO whose bytes match the digest. The check must return null and leave the bytes queued | `tests/test_hash_fields_b7_b9_b10_b11.py:764` (child), `:860-877` (case) | B9_SOURCE_KINDS; MQ4_FIFO_HASH `:1050` (killed only by this case), MQ5_DRAIN `:1041` | s72p fields: 7/7, 41/41 |
| Q15 (carry items; keep the signal-gate skip) | SUGGESTION | Carried. The boundary runs after the signal gate's return | gate `prediction_generator.py:387-422` (returns at `:422`), boundary from `:429` | W3 `gate_blocked_with_identity` exits 3 (`B16:980`); MW3_skip `:266`, MZ2_GATE_REFUSED `:312` | s72p b1_b6 |
| Q17 / Finding 3 | SUGGESTION | B6 now records the two config files, hashed from the one read that is parsed | `prediction_generator.py:146-214` (`from_json`), `:1214` (`_read_json_hashed`), `:1774` (prepended to B6) | B6 (`B16:1319`, case `b6_k` `:1364`: changing `k` changes hash and vote count); MB6_config_missing `:425`, MB6_upstream_missing `:427` | s72p b1_b6 |

The R1 NO OBJECTION rows were not re-run on this patch except through the three s72p suites. The other
suites (`test_grading_link`, `test_grading_code_gates`, `test_selfplay_nn`, `test_ll6_inference_bundle`,
`test_1b_step6_nn_refusal`, `test_ch14_diag_land_defaults`, `test_item4_step2_reach`,
`test_item4c_history_binding`) ran last on R2 code (s64f) or not at all. They are the s70p full-suite proof.

## What changed since R1, round by round

**Why the check moved.** On this box a truncated LightGBM checkpoint kills Step 6 with a segfault (rc -11).
s66x measured this on the CPU-forced suite env too, not only on OpenCL (s66x A7.3). A handler that waits for
the loader's exception cannot help. So R2 checks the bytes before the loader. Beta's R1 probe saw a
traceback, not a segfault. Why the two differ is UNVERIFIED.

**R2 (s64f).** The boundary check, Finding 3's config entries, the Q13 and Q14 cases. Four B5 mutants became
two-site mutants (MB5_nocheck, MX2_sealonly, MB5_scoredonly, MZ1_B5_PREFIX), because the boundary now
refuses first.
*Attack s66x found:* A1 an unreadable or directory checkpoint still gave a traceback and kept the old pool;
A2 a FIFO checkpoint hung Step 6; A3 no gate proved the post-load check; A4 a swap between hash and load
segfaults (C4); A5 the e2e harness died on the new refusal with a traceback; A6 a bad upstream config drops
the whole config; A7 wording.

**R3 (s67f).** The boundary hash uses the B9 emit pattern: non-blocking open, regular-file test
(`prediction_generator.py:282-312`). Unreadable, directory and FIFO are refused by name (W4; MT4, MT5, MT6).
New gate B5POST swaps in a loadable foreign file after the boundary hash (`B16:1263-1297`; MB5_postload
`:421`). The harness maps the refusal to its `[H6] FAIL-CLOSED` exit 2
(`scripts/diagnostics/e2e_vote_harness.py:693-713`; G6CK `tests/test_e2e_vote_harness.py:487`; M27 `:1457-1467`).
MQ4 added to the B9 table.
*Attack s68x found:* S1 an unimportable `models.inference_bundle` became `UnboundLocalError` (an R3
regression); S2 the W4 FIFO case passed by a digest mismatch, not the regular-file refusal; S3 a mid-hash EIO
and a locked parent folder still gave tracebacks; S4 no gate on the FileNotFoundError pass-through; S5 a FIFO
config hangs Step 6; S6 wording and a duplicate M26 label.

**R4 (s69f).** The import sits in its own try. Every OSError at the boundary is refused by name; only
FileNotFoundError keeps the W3 path. W4 checks each refusal's own wording and adds a live-writer FIFO case,
proc_mem, parent_noexec, vanished and import cases (`B16:1050-1258`; MS5, MS6, MS7, MC1, MC2).
*Attack s70x found:* H1 a SyntaxError or RuntimeError while importing still gave a traceback (R2 had refused
it); H2 a non-UTF-8 checkpoint name passes the boundary and fails in LightGBM; H3 a killed test can leave a
mode-000 folder that blocks later runs; H4 the FIFO writer wait had no deadline.

**R5 (s71f).** The import catch is `except Exception` (`prediction_generator.py:451-458`; W4 `import_syntax_*`,
`import_runtime_*`; MS8 `B16:389`). G6CK case (b2) checks the harness on the same shapes. `fresh()` unlocks
leftovers (`B16:446-468`). The FIFO wait fails after 30 s or a dead writer. No attack ran on R5 itself.
s72p then proved the combined patch on `71fc169` (Evidence).

## Recorded, not fixed

1. **H2.** A checkpoint name with a non-UTF-8 byte passes the boundary (`os.open`,
   `prediction_generator.py:293`) and LightGBM then raises `UnicodeEncodeError`: rc 1, traceback, old pool
   kept. Same on every version (s70x r1 `surrogate_path`). Contrived.
2. **S5.** A FIFO given as `--config` or the upstream config hangs Step 6. `_read_json_hashed` opens
   blocking (`prediction_generator.py:1214`). Same before R2 (s68x, s70x: 30 s timeouts).
3. **A4 / C4** (`TODO_CONSOLIDATED.md:51`, OPEN). Step 6 re-reads the checkpoint after the boundary hash.
   A truncated swap in that gap segfaults (rc -11). A loadable foreign swap is refused by the post-load check
   (B5POST). Re-measured on R4 by s70x, intersection mode only.
4. **A6.** `PredictionConfig.from_json` catches only FileNotFoundError and JSONDecodeError for the upstream
   read (`prediction_generator.py:161-170`). Any other error drops the whole config, and the run votes with
   default `k`, exit 0. B6 then records no config entry. Pre-existing. It changes the pool, so it bears on
   hit rate; the size of that is unmeasured.
5. **Non-path `checkpoint_path`** (an int) still gives a `TypeError` traceback, old pool kept. Same on every
   version.
6. **LightGBM "backend: gpu".** The s72p e2e log has 33 lines `LightGBM initialized with backend: gpu`
   (count re-checked by s73b). `CUDA_VISIBLE_DEVICES=""` does not hide OpenCL. The wrapper picks `gpu` when
   a device string is passed (`models/wrappers/lightgbm_wrapper.py:152-157`). Whether an OpenCL context
   opens is **UNVERIFIED**. s71f's lane B log has the same count, so it is not new in this patch.

The owner's 11:16 "agreed" asks one TODO line per open hash item. S3 found none for items 1, 2, 4, 5. Owed
by the lead.

## Evidence

**s72p proof on this patch** (2026-12-03; two clones at `71fc169`, both `git apply` rc 0, all 19 files
`cmp`-equal; setup logs `575ff237…448aeb`, `a7d3b48a…7890cd`). CPU only, side by side, load about 90-98:

| Suite | Gates | Mutants | Log sha256 |
|---|---|---|---|
| `test_hash_policy_b1_b6.py --jobs 8` | 12/12 PASS (W4 30 cases) | 54/54 red | `c09e0e115ed55903f689ae243ae473bc5fb58667465099b71e925be7e3707a7b` |
| `test_e2e_vote_harness.py` | 16/16 | 18/18 killed (M27; G6CK b2) | `f53a0aab146bfa8bf1e800986b29d2314edae1e6f847065b60fad855b7771cd6` |
| `test_hash_fields_b7_b9_b10_b11.py` | 7/7 PASS | 41/41 killed (MQ4, MQ5) | `1ce0ce1e9ebef72627ea05b05d3493c80519c51e4a27921afa5e8fcceae4b3f1` |

One e2e start refused because its `--out-root` existed (`07545b26…891a39`). No gate ran. Rerun once.

**Earlier round logs** (full sha256 re-checked by s73b): s67f `A_b1_b6.log`
`6f8a1ef656d68a39036cd89d2219a19b72c513566490fc741cef95457f239c6a` (12/12, 48/48); s69f `laneA_b1b6.log`
`782ecb8a5cc3815007560e39377853045343dbef44e454037137edc1f9f1b45a` (12/12, 53/53); s71f `laneA_b1b6.log`
`9d25876f0253efc4b667029fd2c1b2d855066dcc2ef49aa2fbae6c426342525b` (12/12, 54/54); s71f harness on R4 vs R5
`e0c8e3cd…0e09d6` (rc 1, traceback) vs `75d1b9e9…74e325` (rc 2, `[H6] FAIL-CLOSED`).

## Full-suite proof (s70p)

Filled by Alpha from s70p's report, read in full: `PROOF_HASH_LAND_71fc169_20261202.md`, sha256
`314da8dfa1014101540a25ff15caa0aab4d20de6dbd73f091f2a7ee96c71a4cf`, in
`~/.local/state/api-agents/worktrees/20261202-235539-s70p_hashland71proof/docs/drafts/hash_policy_v1/land71/`.
The agent ended with status success and no permission denials (its `result.json`).

**What this proof covers, and what it does not.** s70p ran the R2-R4 land patch
`HASH_LAND_ON_71fc169_20261202.patch`, sha256
`494bc60863839f067569f4c26cb1d8baeb87d3e43eba351ee0d9ac2c8371d509`. It did **not** run the candidate
above. The candidate is that patch plus the s71f R5 fix. Alpha compared the two patched trees
(`/mnt/scratch/s73b/tree` against `/mnt/scratch/s70p_lanes/lane_A`, `cmp` over the candidate's 19 files,
2026-12-03 05:25): 16 files are byte-identical and 3 differ: `prediction_generator.py`,
`tests/test_e2e_vote_harness.py`, `tests/test_hash_policy_b1_b6.py`. For those three files the only runs on
the candidate's bytes are the three s72p suites (Evidence). No full-suite run exists on the candidate.

**How it ran.** Lane A = fresh clone of `71fc169` + the land patch. Lane B = fresh clone of clean `71fc169`.
CPU only (`CUDA_VISIBLE_DEVICES=""`). The full s60p/s68p suite list ran in both lanes, A and B of each suite
at the same time. Deviation, stated in the report: four clone pairs, not two, one suite at a time per clone.
Load reached about 167. Main run 2026-12-02 23:59 to 2026-12-03 04:29; reruns to 05:06. Guards: the main
tree's `git status` was empty before and after; its HEAD moved `71fc169` to `abb7bc2` during the run (the
owner's landing of the test pins, not s70p).

**Per-suite results** (s70p section 3, copied unchanged). `rerun:` rows are fresh per-suite clones.
`abb7bc2:` rows are on current main, A = `abb7bc2` + the land patch, B = clean `abb7bc2`.

| Suite | A (71fc169 + patch) | B (clean 71fc169) | Wall A / B (s) | Log sha256 A / B (first 16) |
|---|---|---|---|---|
| `s172_miner_seed_start` | rc 1: GATES 6/10, MUTANTS 10/10 (no pointer manifest) | rc 1: GATES 6/10, MUTANTS 10/10 (no pointer manifest) | 60 / 66 | `2e4ef63d8432f2c3` / `01ae964dc5fdab97` |
| `s172_p05_dataset_authority` | rc 1: 25/37, RESULT: FAIL (no pointer manifest) | rc 1: 25/37, RESULT: FAIL (no pointer manifest) | 8 / 7 | `73bae9ae983b20e3` / `1d0057d4065d7fcc` |
| `miner_skip_switch` | rc 0: 32/32 gates PASS; 48/48 mutants KILLED | rc 0: 32/32 gates PASS; 48/48 mutants KILLED | 69 / 68 | `bfc97d082c7f2b35` / `11f1f357ae44ad5a` |
| `pwc_backup_stage3` | rc 1: GATES 9/14 PASS; MUTANTS 12/28 killed; RESULT: FAIL | rc 1: GATES 9/14 PASS; MUTANTS 12/28 killed; RESULT: FAIL | 5 / 5 | `6ce0d028d076a527` / `aa7cf60ccee4981a` |
| `step1_search_record_stage1` | rc 1: GATES 4/39, MUTANTS 32/33 (no pointer manifest) | rc 1: GATES 4/39, MUTANTS 32/33 (no pointer manifest) | 5 / 5 | `7c6d4d080816b6fb` / `231f91436ce8d3f1` |
| `seed_domain_cursor_amendment` | rc 1: 37/41 (no pointer manifest) | rc 1: 37/41 (no pointer manifest) | 15 / 12 | `4a68c56323968130` / `0f200b3bba7a4bcf` |
| `i4b` | rc 0: SUMMARY gates 34/34 mutants 30/30 in 426 s | rc 0: SUMMARY gates 34/34 mutants 30/30 in 428 s | 427 / 429 | `6bd7d601b7ee71ad` / `78954d00e332f0c4` |
| `s172_miner_seed_start_d` | rc 1: GATES 9/10  MUTANTS 10/10 detected; COMPLETION SENTINEL: FAIL | rc 1: GATES 9/10  MUTANTS 10/10 detected; COMPLETION SENTINEL: FAIL | 390 / 385 | `9d44a904a6d307dd` / `1a7a3c4f0e1cf9fc` |
| `i4` | rc 0: 80/80 gates pass; 333 s | rc 0: 80/80 gates pass; 332 s | 334 / 334 | `5a94bcf593bd2701` / `e6cc5cd2f0e48a53` |
| `c1` | rc 0: 22/22 cases PASS; 18/18 mutants KILLED; RESULT: PASS | rc 0: 22/22 cases PASS; 18/18 mutants KILLED; RESULT: PASS | 109 / 109 | `eb6c7dd00f6e360b` / `0ce61ce905719e68` |
| `st23_build` | rc 1: 1 failed, 72 passed | rc 1: 1 failed, 72 passed | 13 / 13 | `c53924df97c21703` / `d513176d89667d13` |
| `st23_auto` | rc 0: 21 passed | rc 0: 21 passed | 8 / 8 | `4774b09defba68a0` / `7eb3de3451baf66a` |
| `b17` | rc 0: 16 passed | rc 0: 16 passed | 22 / 22 | `87ff3e93ba99ef47` / `cb63d9be1449cc25` |
| `s57f` | rc 0: 25 passed | rc 0: 25 passed | 13 / 13 | `868c7eab8bafebba` / `cf171eeb8ad27f11` |
| `s172_p05_dataset_authority_d` | rc 0: 37/37 checks green (without the live-fleet gate); RESULT: PASS | rc 0: 37/37 checks green (without the live-fleet gate); RESULT: PASS | 13 / 14 | `7ef37592de16c385` / `09b7e94cc1fe87fd` |
| `pwc_backup_stage3_d` | rc 1: GATES 9/14 PASS; MUTANTS 12/28 killed; RESULT: FAIL | rc 1: GATES 9/14 PASS; MUTANTS 12/28 killed; RESULT: FAIL | 3 / 4 | `6ce0d028d076a527` / `aa7cf60ccee4981a` |
| `step1_search_record_stage1_d` | rc 0: GATES 39/39  MUTANTS 33/33 detected; COMPLETION SENTINEL: PASS | rc 0: GATES 39/39  MUTANTS 33/33 detected; COMPLETION SENTINEL: PASS | 35 / 36 | `46eeca5bfa132c0b` / `e1a3c4983c50ab73` |
| `seed_domain_cursor_amendment_d` | rc 0: 41/41 checks green; COMPLETION SENTINEL: PASS | rc 0: 41/41 checks green; COMPLETION SENTINEL: PASS | 12 / 12 | `d80c8fc9bece6a9e` / `12a2eee5bf90ef7b` |
| `i4c` | rc 1: gates 62/68, red-on-base 35/41, mutants 61/61 | rc 1: gates 62/68, red-on-base 35/41, mutants 61/61 | 1512 / 1513 | `08adfc3e062baad3` / `1f6c6f11f7848e67` |
| `grading_link_mutants` | rc 0: 85 KILLED, 0 survived | rc 0: 85 KILLED, 0 survived | 6230 / 6230 | `093861a91218d144` / `093861a91218d144` |
| `wf_selftest` | rc 0: 108 gates pass | rc 0: 108 gates pass | 6249 / 6249 | `079b6af9edd5ba12` / `7f3e5e684afe6492` |
| `ll8_attribution_cycle` | rc 0: 30/30 gates, 23/23 mutants killed | rc 0: 30/30 gates, 23/23 mutants killed | 1271 / 1271 | `c5d0dc56519efa61` / `73468c4724a0b1bb` |
| `selfplay_nn` | rc 0: 46/46 gates; 59 mutants killed, 0 not killed | rc 0: 46/46 gates; 59 mutants killed, 0 not killed | 1722 / 1726 | `145030bc726b83ad` / `24098e1a7313d4e2` |
| `grading_link` | rc 0: 62 passed, 0 failed | rc 0: 62 passed, 0 failed | 669 / 674 | `5079d63abc32aca1` / `8112631f15224702` |
| `why_report_runner` | rc 0: 35/35 gates, 11/11 mutants killed | rc 0: 35/35 gates, 11/11 mutants killed | 557 / 557 | `20f39a4833006c1a` / `b08dc0ff3d358fb4` |
| `i6_laneA_mut` | rc 0: MUTANTS 51/51 killed | rc 0: MUTANTS 51/51 killed | 548 / 548 | `34d31d03b20e0c56` / `fff3842de5d4d053` |
| `ch14_wave1_mutants` | rc 0: 25/25 killed | rc 0: 25/25 killed | 289 / 290 | `eee075cc0dbd31d8` / `3c28cfdcd93be75e` |
| `step0_trse_repair` | rc 0: 44/44 passed | rc 0: 44/44 passed | 554 / 557 | `0b98be7e7d7e4fa1` / `6eb06aeda259b777` |
| `step0_switches_item6c` | rc 0: 16/16 passed; COMPLETION SENTINEL: PASS | rc 0: 16/16 passed; COMPLETION SENTINEL: PASS | 148 / 150 | `164af84fc23e43c5` / `8c0cdcc3fbde56b3` |
| `e2e_step3_selftest` | rc 0: 18/18 gates passed | rc 0: 18/18 gates passed | 120 / 118 | `30be7302ef6a3e81` / `7c7e8f4623eda1d1` |
| `i6_entry` | rc 1: 10/12 PASS (E09, E28 NOT_BUILT) | rc 1: 10/12 PASS (E09, E28 NOT_BUILT) | 286 / 285 | `8c33f198de823450` / `990ca17a12c18b9c` |
| `step1_screen` | rc 0: GATES 16/16, MUTANTS 15/15 | rc 0: GATES 16/16, MUTANTS 15/15 | 95 / 96 | `853d7347d32fba9d` / `f964ce0832f288df` |
| `i6_laneA` | rc 0: 30 passed, 0 failed | rc 0: 30 passed, 0 failed | 58 / 57 | `d5260d3a1c5cc3d6` / `e735851820a05045` |
| `ll_feature_settings` | rc 0: 51/51 gates pass; mutants killed 15/15 | rc 0: 51/51 gates pass; mutants killed 15/15 | 131 / 133 | `1e96c53cff5478fe` / `0807fa9d863979b1` |
| `why_flags_mutants` | rc 0: 25 ok (clean pass + mutants killed) | rc 0: 25 ok (clean pass + mutants killed) | 32 / 31 | `cffd934e4025a99e` / `cffd934e4025a99e` |
| `chapter1_p0` | rc 0: 12/12 checks green (6 gates + 6 mutants) | rc 0: 12/12 checks green (6 gates + 6 mutants) | 25 / 24 | `59bf2bf984f0b9c2` / `aa191cc2a8deadeb` |
| `outcome_known_k125` | rc 0: 11 passed, 0 failed | rc 0: 11 passed, 0 failed | 6 / 7 | `caa7088dc382ffcb` / `fc96f22090175827` |
| `i6_c13_G` | rc 0: 10 passed, 0 failed | rc 0: 10 passed, 0 failed | 14 / 14 | `af9bdf38633ced71` / `384b00089140477b` |
| `i6_diaglevel_mut` | rc 0: MUTANTS 3/3 killed | rc 0: MUTANTS 3/3 killed | 0 / 0 | `2013dff10f250c4a` / `2013dff10f250c4a` |
| `todo_landing_check` | rc 0: mutants: 14/14 killed (gates green) | rc 0: mutants: 14/14 killed (gates green) | 14 / 14 | `1950784de9901261` / `1950784de9901261` |
| `window_anchor_b2` | rc 0: GATES 18/18, MUTANTS 12/12 | rc 0: GATES 18/18, MUTANTS 12/12 | 104 / 107 | `3fd54bc8b3d24018` / `58396d5ae697519a` |
| `i6_wiring` | rc 1: 5/10 PASS (SETUP: IsADirectoryError) | rc 1: 5/10 PASS (SETUP: IsADirectoryError) | 53 / 53 | `43d1b1f7d35b07d8` / `fb4d402dc2bd480c` |
| `ch14_single` | rc 0: 87/87 gates pass; mutants killed 9/9 | rc 0: 87/87 gates pass; mutants killed 9/9 | 9674 / 9706 | `ab14c361e06b8d7b` / `7da5011d8a7be492` |
| `e2e_vote_ordering` | rc 0: gates 6/6, mutants 3/3 killed | rc 0: gates 6/6, mutants 3/3 killed | 48 / 48 | `511a69d34252a509` / `61911a064d57ae80` |
| `bench_switch_mutants` | rc 0: 21 ok (clean pass + mutants killed) | rc 0: 21 ok (clean pass + mutants killed) | 86 / 84 | `5194a1d60e471457` / `5194a1d60e471457` |
| `benching_switch` | rc 1: 1 failed, 29 passed | rc 1: 1 failed, 29 passed | 29 / 31 | `ef338976967dc0b2` / `e490c21e0e37ced2` |
| `ch14_wave2_mutants` | rc 0: 36/36 killed | rc 0: 36/36 killed | 69 / 70 | `5be730849d0d9647` / `1b596614f7635829` |
| `step2_worker_c2` | rc 0: 10/10 gates PASS; 10/10 mutants KILLED; RESULT: PASS | rc 0: 10/10 gates PASS; 10/10 mutants KILLED; RESULT: PASS | 1 / 1 | `e5969e343e850b17` / `b056e2c23685149d` |
| `root_pg_script` | rc 1: 12 test(s) failed | rc 1: 12 test(s) failed | 3 / 4 | `6b9289d444d4f637` / `671213d7e6b21c1b` |
| `i6_k3_mut` | rc 0: MUTANTS 22/22 KILLED | rc 0: MUTANTS 22/22 KILLED | 10 / 10 | `186688accd0d5074` / `17bb06b7cbc08e68` |
| `s43r_profile` | rc 0: 2 passed | rc 0: 2 passed | 2 / 2 | `69bed9b563f72afa` / `799a2f287f36968e` |
| `ll7_signed_attribution` | rc 0: 16/16 gates, 10/10 mutants killed | rc 0: 16/16 gates, 10/10 mutants killed | 713 / 713 | `f5d4be35c8a8413f` / `913aa75904ca7a45` |
| `i6_entry_mut` | rc 1: MUTANTS killed 3/12 (9 NOT_REACHED: workspace SETUP error) | rc 1: MUTANTS killed 3/12 (9 NOT_REACHED: workspace SETUP error) | 22 / 22 | `f1b1f2354d8a2424` / `1eff579076c63fe1` |
| `why_report_auto` | rc 0: 23/23 gates, 21/21 mutants killed | rc 0: 23/23 gates, 21/21 mutants killed | 242 / 244 | `799dd4551e809383` / `4d01eede4f2700dc` |
| `hash_fields` | rc 0: 7/7 gates PASS, 41/41 mutants KILLED | suite file absent at 71fc169 (B cannot run it) | 89 / 0 | `26ec86b1e3412f55` / `-` |
| `step5_old_vmap_guard` | rc 0: 33 passed | rc 0: 33 passed | 162 / 162 | `a4abcf445f5051fd` / `8d4c85df1ecdddcd` |
| `i6_wiring_mut` | rc 1: MUTANTS killed 11/13 (SETUP error) | rc 1: MUTANTS killed 11/13 (SETUP error) | 45 / 45 | `19af70cf31d8a9c1` / `d108beb69143ace4` |
| `e2e_vote_ll5` | rc 0: gates 3/3, mutants 3/3 killed | rc 0: gates 3/3, mutants 3/3 killed | 35 / 36 | `6e287d15c9109bcc` / `483005e8435d6b57` |
| `i6_c13_G_mut` | rc 0: MUTANTS 17/17 killed | rc 0: MUTANTS 17/17 killed | 29 / 28 | `5183e4c61a3d72bc` / `fe4ab65e4fb0eafc` |
| `watcher_safety` | rc 0: 21/21 PASS; COMPLETION SENTINEL: PASS | rc 0: 21/21 PASS; COMPLETION SENTINEL: PASS | 2 / 2 | `90d7e5bfddf2d739` / `907af6f0b436d196` |
| `g2_grade_scope_fix` | rc 0: 23 passed | rc 0: 23 passed | 5 / 5 | `132d37ccd392f70f` / `7eeb40cc032b275b` |
| `registry` | rc 1: 1 failed, 13 passed | rc 1: 1 failed, 13 passed | 3 / 3 | `77a7af27fe351d3c` / `e89eed64252dcfb9` |
| `outcome_known_k125_mutants` | rc 0: MUTANTS 15/15 killed | rc 0: MUTANTS 15/15 killed | 13 / 13 | `a886c818095edd4f` / `f1c47406f11b651d` |
| `i6_k3` | rc 0: GATES 13/13 PASS; CONTROL PASS (1) | rc 0: GATES 13/13 PASS; CONTROL PASS (1) | 5 / 5 | `de8995c3cc7e101c` / `2485933dae02df8e` |
| `st23_proof` | rc 0: 19 passed | rc 0: 19 passed | 31 / 31 | `f9482ab5a29a1dc6` / `1a64661bb8e8d5d1` |
| `prove_unchanged_outside` | rc 0: 49/49 passed | rc 0: 49/49 passed | 1 / 1 | `dde8f4e57ea9f658` / `dde8f4e57ea9f658` |
| `rerun:benching_switch` | rc 0: 30 passed | rc 0: 30 passed | 27 / 30 | `ac85eac706d1ea10` / `d64570e00ffaa64a` |
| `rerun:i6_wiring_mut` | rc 0: MUTANTS killed 13/13 | rc 0: MUTANTS killed 13/13 | 115 / 115 | `76126f63babac24d` / `6299ce7f3d171c55` |
| `rerun:i6_wiring` | rc 0: 10/10 PASS | rc 0: 10/10 PASS | 116 / 116 | `0e28c1437cc2ab10` / `5781db063695aa9b` |
| `rerun:i6_entry` | rc 1: 10/12 PASS (E09, E28 NOT_BUILT) | rc 1: 10/12 PASS (E09, E28 NOT_BUILT) | 306 / 307 | `4db20613d82912db` / `1569ba8f961b24d4` |
| `rerun:i6_entry_mut` | rc 1: MUTANTS killed 11/12 (M_E43G_JOURNAL survives) | rc 1: MUTANTS killed 11/12 (M_E43G_JOURNAL survives) | 582 / 584 | `81840b6561754afd` / `0fbd35910b2089fe` |
| `ch14_compare` | rc 0: 30/30 gates pass; mutants killed 2/2 | rc 0: 30/30 gates pass; mutants killed 2/2 | 13367 / 13359 | `a41a6a829f27d41d` / `9ff887859b506b85` |
| `ch14_diag_wave1` | rc 0: 37 passed | rc 0: 37 passed | 180 / 180 | `634dcfe392288bd8` / `bb9faef822e1c320` |
| `hash_b1_b6` | rc 0: 12/12 gates PASS; mutants red 53/53 | suite file absent at 71fc169 (B cannot run it) | 532 / 0 | `4d17686c7108bbf9` / `-` |
| `rerun:s172_miner_seed_start_q` | rc 1: GATES 9/10  MUTANTS 10/10 detected; COMPLETION SENTINEL: FAIL | rc 0: GATES 10/10  MUTANTS 10/10 detected; COMPLETION SENTINEL: PASS | 389 / 397 | `331e631499cd7861` / `b6ef5ce76446731a` |
| `ll6_inference_bundle` | rc 0: 14/14 gates pass; mutants killed 13/13 | rc 0: 14/14 gates pass; mutants killed 13/13 | 267 / 267 | `11a023d56679daf1` / `45611993f2073b3a` |
| `e2e_vote_harness` | rc 0: gates 16/16, mutants 18/18 killed | rc 0: gates 15/15, mutants 17/17 killed | 141 / 133 | `b44d739afb64cfa5` / `8cc67bb23bddd20c` |
| `ch14_diag_wave2` | rc 0: 37 passed | rc 0: 37 passed | 34 / 34 | `781e8c8fe1fcf574` / `c5806ec0e3dd11d3` |
| `1b_step6_nn_refusal` | rc 0: 8/8 gates, 9/9 mutants killed | rc 0: 8/8 gates, 9/9 mutants killed | 46 / 46 | `029c3858261a0f34` / `a17560eb2a39bda3` |
| `flag_model_binding` | rc 0: 60 passed | rc 0: 60 passed | 53 / 54 | `6e123aaad9d16fec` / `f28c2118326e2123` |
| `grading_code_gates` | rc 0: RESULT: ALL PASS, ALL MUTANTS KILLED | rc 0: RESULT: ALL PASS, ALL MUTANTS KILLED | 31 / 32 | `1a4d79aac68f4c99` / `63b2bcaa60e86ccf` |
| `why_report_flags` | rc 0: 32 passed | rc 0: 32 passed | 2 / 2 | `4cc6b49d016d91bb` / `8613d1a9cd32f232` |
| `switch_check` | rc 0: 20 passed | rc 0: 20 passed | 1 / 1 | `ff765c4a6524cacc` / `b02e2daa970bafa7` |
| `prng_encoding` | rc 0: 8/8 gates green | rc 0: 8/8 gates green | 0 / 0 | `5638f11507ae27b3` / `5638f11507ae27b3` |
| `i6_applied_record` | rc 0: 44 passed | rc 0: 44 passed | 58 / 58 | `5ad08bd464316d22` / `cb2f3c034900213a` |
| `i6_diaglevel` | rc 0: 3 passed, 0 failed | rc 0: 3 passed, 0 failed | 0 / 0 | `12222cea6e2a5457` / `12222cea6e2a5457` |
| `s50c_c5_c1` | rc 0: 8 passed | rc 0: 8 passed | 2 / 2 | `1852d276d3a1f2ba` / `2963c080eaf15eb3` |
| `rerun:s172_miner_seed_start_q2` | rc 0: GATES 10/10  MUTANTS 10/10 detected; COMPLETION SENTINEL: PASS | rc 0: GATES 10/10  MUTANTS 10/10 detected; COMPLETION SENTINEL: PASS | 393 / 368 | `558c2a7acb5aac35` / `579565b434fc81bc` |
| `abb7bc2:st23_build` | rc 0: 73 passed | rc 0: 73 passed | 11 / 11 | `cdcde7ec0d004776` / `ec98acad44a80ace` |
| `abb7bc2:i4c` | rc 0: gates 68/68, red-on-base 41/41, mutants 61/61 | rc 0: gates 68/68, red-on-base 41/41, mutants 61/61 | 1382 / 1382 | `6feb03807205f3df` / `013122021cb0fa46` |

**A/B differences.** s70p compared the failing-line set of every suite, A against B, after removing clone
paths, hex digests and timings. Every red suite has the same failing set in A and B. The count lines differ
in these rows only:

1. `e2e_vote_harness`: A 16/16 gates and 18/18 mutants; B 15/15 and 17/17. R3 adds gate G6CK and mutant M27.
2. `hash_b1_b6` and `hash_fields` exist only in A (new files in the patch): 12/12 gates, 53/53 mutants red;
   7/7 gates, 41/41 mutants killed.
3. `ch14_single`: same counts (87/87, 9/9); one detail line differs. It prints the best trial's learning
   rate. s70p found the same two trials with the same parameters in both lanes, and trial scores that differ
   from run to run inside one lane. Its reading: training-score variation, not the patch. The patch's change
   to `meta_prediction_optimizer_anti_overfit.py` reads the data file once and records its sha256.
4. `rerun:s172_miner_seed_start_q`: **A red 9/10, B green 10/10.** This is the one paired run where A is red
   and B is not. Gate G-E2E timed out (`serve_trial_timeout`, 300 s) with load 17 to 40 on the box. In the
   first run, under load, both lanes were red 9/10 with the same timeout. In the quiet rerun (`_q2`, load
   1.6 to 2.9) both lanes passed 10/10 gates and 10/10 mutants. s70p's reading: the recorded load-sensitive
   red P1. Limit: three paired runs, and only the quiet pair ran without other load.

**Reds in both lanes, same failing set** (not A-only):

- P1 `s172_miner_seed_start` G-E2E under load (item 4 above). P2 the dataset-authority suites without the
  git-ignored `daily3*.json` (green with the data files, A = B). P3 `test_registry_ll_register.py`
  `test_ll_argv_behaviour`, 1 failed, 13 passed. P4 root `test_prediction_generator.py`, 12 failed
  (`docs/TODO_CONSOLIDATED.md:48`). P5 `test_loop_entry_replay.py` 10/12 (E09, E28 NOT_BUILT) and mutants
  11/12. P6 `test_pwc_backup_stage3.py` gates 9/14, mutants 12/28. P1-P6 were in the R1 request.
- P7 `test_item4c_history_binding.py` 62/68, 35/41, 61/61 and P8 `test_step23_runtree_endpoints_build.py`
  1 failed, 72 passed, at `71fc169`: both tests read `HEAD` as the pre-batch reference. Main `abb7bc2` pins
  them to `d6b4235`. On `abb7bc2`: item 4c 68/68, 41/41, 61/61 and Step 2-3 73 passed, in A and in B. For P8
  s70p did not trace the exact path that differs (UNVERIFIED).
- D1, D2 (run layout, not code): `i6_wiring`, `i6_wiring_mut`, `i6_entry_mut` and `benching_switch` were red
  in both lanes in shared clones and passed in fresh per-suite clones (`i6_entry_mut` 11/12 = P5).

**Current main.** Main is now `abb7bc2`. The land patch applies there with one offset (s70p). The candidate
`16cbc6de...0747`: `git apply --check` rc 0 on `abb7bc2` (Alpha, 2026-12-03 03:14 and again 05:25). The
anchors in this request are in the `71fc169` tree; `abb7bc2` changes two test files and one TODO line.

**UNVERIFIED without the fleet:** a real WATCHER Step 1 run through the precheck; Step 6 on the real
OpenCL backend. These are plumbing gates. Nothing here measures TFM's hit rate against `k/1000`.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS
EVIDENCE`.

1. **Q10 / Finding 2.** Does the boundary check (`prediction_generator.py:443-481`, W4 truncated and
   wrong_format cases, MT1-MT3) close your LIVE objection?
2. **Widened refusal.** The boundary also refuses unreadable, directory, FIFO, mid-hash OSError, locked
   parent and failed-import checkpoints with the same refusal, retirement and exit 1. FileNotFoundError keeps
   W3. Any objection?
3. **Two checks.** The digest is checked at the boundary and again after load. B5POST gates the post-load
   site alone (MB5_postload). Four B5 mutants weaken both sites. Is that the right test form?
4. **Finding 3.** B6 now records `step6_config` and `upstream_config` from the parsed bytes
   (`prediction_generator.py:146-214,1774`). The G19 and s1_defaults role lists grew to match. Any objection?
5. **Q13.** Does the removed-after-freeze case (`B16:707-719`, MW2_unreadable) meet your suggestion?
6. **Q14.** Does the live-writer FIFO case with MQ4 (`tests/test_hash_fields_b7_b9_b10_b11.py:860-877,1050`)
   meet your suggestion?
7. **Harness.** The e2e harness now exits 2 with `[H6] FAIL-CLOSED` on a checkpoint refusal, not rc 1 with
   a traceback (`scripts/diagnostics/e2e_vote_harness.py:693-713`). Any objection?
8. **Recorded, not fixed.** May H2, S5, A4/C4, A6 and the non-path TypeError stay open as recorded items,
   with TODO lines owed by the lead?
9. **"backend: gpu".** Does the UNVERIFIED LightGBM observation need anything before commit?
10. **R1 positions.** Do the role-list and base changes alter any R1 NO OBJECTION (Q1-Q9, Q11, Q12, Q16)?
11. **Anything else** that should stop this patch landing on `71fc169`, given the attack rounds, the s72p
    proof and the s70p proof?
