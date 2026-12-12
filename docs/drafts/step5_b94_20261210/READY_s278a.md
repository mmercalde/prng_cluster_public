# s278a: B94 final round 3 reply, ready for the lead, 2026-12-11

The reply is finished except for one marked gap, `[LEAD: staging folder]`. Gate W11 passes 6 of 6 with the package and 6 of 6 on clean main. No code was changed. Nothing was committed, pushed or launched. No GPU, rig or network was used. Nothing here measures pool hit rate.

**The reply:** `docs/exchange/to_beta/X-B94-COMPARE_R3_ALPHA_REPLY_step5_failed_family_package.md`
**sha256 with the gap still open:** `c258cf98ab7563a8f0769395073c90cc88a4d36fbd9d86874f59f2d55de93050`. Filling the gap changes it.

## Prior record

**Searches run** are in the reply, "Prior record": those of s253a and s272a, and one of mine on `336063b` (`/bin/grep -rlE "left-over child|late child|step5_identity|outlives"`, four exchange files, not opened). For W11 I also ran `/bin/grep` for `skipsw_run_thr3030`, `2026-02-26` and `W11` over `docs/`, `configs/` and `scripts/`.

| Document | What it settles |
|---|---|
| Owner ruling file `OWNER_RULING_four_track_lanes_20261209.txt`, 2026-12-11 07:10 and 08:20 | Option D with the regrade fix, attack, Beta's last round; the exit fix comes after B94 |
| `docs/exchange/from_beta/X-B94-COMPARE_R2_BETA_REVIEW.md` | What round 3 must answer |
| `ATTACK_s272a.md` | The three corrections |
| `docs/CLAUDE_CODE_REPORT_RANGE_MINER_VM101_READS.md:202`, `docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:200-202` | The released dataset: sha256 `51364816...`, last draw 2026-02-26 |
| `docs/drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md:324` | B15: model files copied without a hash check |

| Item | Label |
|---|---|
| The three corrections, and limits 9 and 10 | ALREADY RECORDED (attack s272a) |
| W11's result with the package | NEW |
| Overlap case where the older run's pair replaces the newer one's (reply limit 3, last bullet) | NEW, by reading only |

No CHANGES A RULING item. **Not searched:** `docs/TODO_CONSOLIDATED.md` (off limits for this task), the host, ser8, the private repository, the rigs.

## 1. What I changed in the draft, and why

| Change | Why |
|---|---|
| Base commit is `336063b`; every line number re-read there with the package applied | The brief. The package's files are the same on both bases |
| Which families record `step5_identity` (limit 4) | The draft was wrong. Checked in the code and in the sidecars of the five real runs |
| Left-over child: three timings, what catches each and what does not (limit 2) | The draft had only the last timing |
| Overlapping runs (limit 3) | Missing. I added one more case I found by reading |
| The changed judge hides 1,846 cases; the original judge also gives 0 in all five rows | The draft gave no number. 525+120+504+118+469+110 = 1,846 in `old_judge_sweep.txt` |
| No regular test for Q6 when no family wins (limit 9); `--regrade` side effect (limit 10) | The brief |
| Cut-off sidecar of the only successful child (limit 11) | The attack found it. This is the last round, so it is stated too |
| Attack section, second test column, W11 result | Filled in |
| To-do rows named without line numbers | I was not allowed to open the list, so I could not check them |
| Q4 also covers limit 3; new Q6 on whether limit 2 may wait | The brief, and the new limit |

`READY_s253a.md` section 5 (last bullet) and `DRAFT_R3_REPLY_s253a.md` still hold the wrong `step5_identity` statement. I left both as they are because their hashes are recorded. The reply says it replaces them.

## 2. Gate W11

| Tree | Result |
|---|---|
| `336063b` with the package | 6 of 6, 8.3 s |
| Clean `336063b` | 6 of 6, 8.2 s |

- **Was it allowed?** Yes. The gate opens `~/skipsw_run_thr3030/daily3.json`. Before opening it I checked its size and the records: the launch scripts pin sha256 `51364816...`, which is the released version ending 2026-02-26. Its real sha256 matches. No draw value was printed.
- **How:** `probe_s278a/run_w11_s278a.py` calls the self-test's own function `w11_wrappers`, unmodified, with the self-test's own defaults. The launch is a stub, so nothing is trained.
- **It ran twice per tree.** The first time I put the base folder under `/tmp`, which the driver refuses. That gave 1 of 6 on both trees and tested nothing.
- **Still for the landing proof:** section W in one piece with W11 on. So far it is 102 gates (s253a) plus these 6, in separate runs on different bases.

## 3. Files to land

Apply `package_s253a.diff` (sha256 `4128562adc55bca1c144634677d8c350f5061842ea0f03b8543873db3fe240d5`) on `336063b` or later. It holds the 14 code and test files below and s253a's records.

| File | sha256 |
|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | `b2c438c98b2e8a213db9c3ce1b24498c52b825912ec8f2bc6098e299893d7cd1` |
| `scripts/diagnostics/e2e_step5_shim.py` | `61342ee085395b4027437b17138d88f3ac992f6b6285459dc5966e1be7a8186f` |
| `training_health_check.py` | `d2e0cca52f195230a9cc216c14ca917bbd942a975ff8def761fed37c6d20ba28` |
| `tests/test_b94_compare_failure_paths.py` | `ba52601008ab3e58ab16c50dff1af6c60dbbf07f4052e9afa8b752ead89d32fa` |
| `tests/test_b94_held_sidecar.py` | `97ffaa68b6905848c0e36eb59c133122cb20a572a26c917c62145ef04a31b9cc` |
| `tests/test_b94_pair_restore.py` | `43dd9093ad36465270ccbfbfed0a655fb8807df3812d202b883b03370a623b65` |
| `tests/test_benching_switch.py` | `931085718576d90a7b094bcf7299eb003a08cd1f42c751ad3c4654fccc9d5bb7` |
| `tests/test_ch14_diag_land_defaults.py` | `30c0e5e6639f32f6e083733529d0dd5ccc567f6cb61351c16f5c081f28b24f19` |
| `tests/test_ch14_diag_wave1.py` | `b165b7520bd6d7da4ca568844eb08f53275d417dae1d3aba1eb4488c4c7b3b94` |
| `tests/test_ch14_diag_wave2.py` | `25e5d7ef23c6532365dc6b7af7de8658004bafd6649250e95be2addc00e2b00f` |
| `tests/test_flag_model_binding.py` | `7925d8c161ca524aa811c4fca05f9c0400783f899441d06631b8486d3530875d` |
| `tests/test_r19_score_carryover.py` | `efe41f045d73be73d173f81f6eb53456e384097552c337705833e2e2485cd870` |
| `tests/test_s115_step5_split_seed.py` | `55249b1a8ed900f9730118db44362fea3e81b189fa7f5241943f35bfad71f990` |
| `tests/test_step5_old_vmap_guard.py` | `5c29d9543cbb7aca95dd69b8985d3bfb73644aa0e4030e25fa0f90517ca3e8eb` |

**Records that the diff does not hold.** They are in this worktree and must be copied too: `package_s253a.diff`, `SHA256SUMS_s253a`, `ATTACK_s272a.md`, `SHA256SUMS_s272a`, `probe_s272a/`, `probe_s278a/`, this file, `SHA256SUMS_s278a` (all in `docs/drafts/step5_b94_20261210/`), and the reply itself.

**Hand-landed list: none of these files is on it.** Checked against `scripts/owner_land.py:86-87` and `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`).

## 4. Proposed text for the master list

**Note on row B23:** "`docs/drafts/step5_rerun_20261208/compare_step5.py` prints `winner_best_effort` and the family scores (`:104-118`) without saying when a summary is marked `incomplete`, so a stopped run reads like a finished one. Make it print that state when the tool is next used (Beta X-B94-COMPARE R2 Q2)."

**New row, only if Beta lets it wait (reply Q6):** "Step 5 compare: a left-over child of a dead run can put its model file under the new run's sidecar. If it writes between the new child's exit and the archive step, Step 5 itself publishes the mixed pair and exits 0. Step 6 refuses it by hash when the sidecar holds `step5_identity`: all four families with WATCHER's settings, but not the trees in a hand run without `--diagnostics-level full`. Needs WATCHER to die and a second start, or a start by hand. THEORETICAL by Alpha's reading. Fix, about five lines: after archiving a successful child, compare the archived model's sha256 with the sidecar's and stop if they differ. That does not cover a write after publication. Belongs with survey B15 (row B35). Include the overlap of two whole runs. Source: `ATTACK_s272a.md` section 2, A1 and A2."

## 5. For the lead

1. Fill `[LEAD: staging folder]` in the reply.
2. Before sending, check the to-do rows the reply names: B23, B35, B94, B136.
3. The landing proof still has to run `test_ch14_diag_land_defaults.py` and the whole walk-forward self-test on the landing base.

## 6. Rules

- **Off-limits file.** Three of my shell commands tried to read `docs/TODO_CONSOLIDATED.md`. I had overlooked that it is on the brief's off-limits list. All were refused, so nothing from it was read, and I did not try another route.
- **Process limit.** The W11 runs peaked at 4 processes, the limit, counting the runner and the shell (sampled every 0.05 s). Nothing else was run as a test.
- **Documents only.** No code file was edited after the package was applied.
