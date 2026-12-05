# READY: fixup of the two s60p-charged test reds, R1 and R2 (s62f, 2026-12-02)

## Prior record

**1. Searches run** (this worktree, HEAD `d6b4235` + the three patches). Scope
`SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md"`,
plus `docs/exchange` searched separately with `-r`:

```
for P in "test_ll6_inference_bundle|step6_cli_default_output_identical_to_base" \
         "test_why_report_flags|test_argv_builders_unchanged" \
         "drop_hash_policy_inputs|hash policy B6|hash-policy" \
         "WATCHER_HANDDOWN_V2|hand_down_rig_profile|WATCHER V2"; do
  /bin/grep -l -i -E -- "$P" $SC; /bin/grep -rl -i -E -- "$P" docs/exchange; done
/bin/grep -rn -i -E "drop_hash_policy_inputs|hash policy B6" docs/drafts/hash_policy_v1/
/bin/grep -rln -i -E "WATCHER_HANDDOWN_V2|hand_down" docs/drafts/step06_v1/
/bin/grep -n -i -E "ll6|why_report_flags|hash polic" docs/TODO_CONSOLIDATED.md
```

Also read: `CLAUDE.md` and `AGENTS.md` (in full), the s60p proof
`PROOF_STEP23_AND_HASH_20261202.md` §4 (R1, R2), s58h `READY_HASH_POLICY_COMBINED_20261202.md`
(in s58h's worktree, outside the repo) §3 and "FOR BETA" 3/6, s57f `READY_STEP23_BATCH_20261202.md`
(in the tree, `docs/drafts/step06_v1/`) lines 91-95 and 315-331, and the owner ruling
`~/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt` (read only).

**2. Documents found that decide, authorise, schedule or record the subject**

| Subject | Where |
|---|---|
| R1 and R2 charged to the build: what fails, the fix form demanded, the targets | s60p `PROOF_STEP23_AND_HASH_20261202.md` §4 R1 (ll6: "the same checked set-aside as `drop_hash_policy_inputs`"), §4 R2 (why-flags: "register the WATCHER V2 lines in this test's allowance"); targets 14/14 + 13/13, 32 passed |
| The set-aside form (drop only exactly the expected roles, in order and count, each `{file, hash, required, role}` with a `sha256:`+64-hex hash; anything else stays and fails) | s58h `READY_HASH_POLICY_COMBINED_20261202.md` "FOR BETA" 3 (`drop_hash_policy_inputs` in G19/`s1_defaults`); the ll6 suite is not on s58h's run or owed list (s60p §4 R1) |
| WATCHER V2 hand-down = 44 added lines, 0 removed, in `agents/watcher_agent.py`, patch `WATCHER_HANDDOWN_V2_20261202.patch` (sha256 `17da80f2…d3acc`) | s57f `READY_STEP23_BATCH_20261202.md:95`, `:315-321` |
| The whole batch's owner ruling ("lets fix the two known step 2-3 faults- first.") | `OWNER_RULING_step23_faults_first_20261201.txt` (main tree `logs/`, read only) |
| The two touched tests are Beta-reviewed | `docs/exchange/from_beta/X-LL6-BUNDLE_R1_BETA_REVIEW.md`; `X-BENCHING-SWITCH_R1_BETA_REVIEW.md`; `X-W2-HOOK_R1/R2_BETA_REVIEW.md`; `X-W3-BINDING_R2_BETA_REVIEW.md` (searches above) |
| `WATCHER V2` in CHAPTER 10/12 hits | version-string matches only ("WATCHER v2.0.0", `watcher_agent.py:12`); read, not this subject |

**3. Labels for what this report raises**

| Item | Label |
|---|---|
| R1 fix (ll6 checked set-aside + presence check) | ALREADY RECORDED as owed (s60p §4 R1); the change itself is NEW (a change to a Beta-reviewed test) |
| R2 fix (WATCHER V2 lines registered in the argv-builder allowance) | ALREADY RECORDED as owed (s60p §4 R2); the change itself is NEW (a change to a Beta-reviewed test and to an owner-by-hand file's guard) |
| ALSO search list (suites comparing Step 6 output / agent_metadata with a base run, or diffing `agents/watcher_agent.py` against a base revision) | NEW (search result, §5) |
| Run results | NEW (measurements, §4) |
| Changes a ruling | none |

**4. Not searched:** the host beyond the reads named here; ser8 archives; the private repository; project files
outside the repository; `docs/drafts/` beyond the folders named above. The hash-policy records live in s58h's
worktree (`/mnt/scratch/tfm_worktrees/sub/20261202-131235-s58h_hashcombine/`), outside the repo; they were read
there, as s60p did.

---

## 1. What changed (tests only)

### R1 — `tests/test_ll6_inference_bundle.py`, gate `LL6.step6_cli_default_output_identical_to_base`

- `:273-303` — new helpers, copied from the other comparison suites (`tests/test_grading_link.py:1431`,
  `tests/test_grading_code_gates.py:430`): `_HASH_POLICY_KEYS`, `HASH_POLICY_ROLES`
  (`survivors_forward, lottery_history, model_sidecar, model_checkpoint` — the roles Step 6's CLI default run
  appends, verified at `prediction_generator.py:1578-1657` and in the red-run artifact), `drop_hash_policy_inputs`
  (verbatim), and `require_hash_policy_inputs` (the presence check this suite needs).
- `:588-591` — in the G2 loop, before the flatten: when the Step 6 code under test carries the B6 appending
  (`"[hash policy B6]" in pg_file.read_text()`, where `pg_file` is the file the runner executed), the patched
  side must carry the entries with exactly the expected roles, or the gate fails; then only those entries are
  dropped before the compare. A tree without the B6 code appends nothing and must equal the baseline exactly,
  as before. Every other difference still fails the comparison.
- `:612-613` — `hp_present` joined into `fam_ok` and reported as `hash_policy_inputs_present` in the detail.

Nothing else in the gate changed: the baseline runs, the volatile-key control, the log control, the stdio check
and the mutants are untouched.

### R2 — `tests/test_why_report_flags.py`, `test_argv_builders_unchanged`

- `:514-568` — `WATCHER_V2_MARK` and `WATCHER_V2_PLUS`: the 44 '+' lines of
  `WATCHER_HANDDOWN_V2_20261202.patch` (sha256 prefix `17da80f2`), exact text taken from that patch, with a
  comment naming the patch and the prefix. The patch file is not in this tree, so the lines are recorded
  verbatim.
- `:631-634` — in the diff-allowance section, after the Step 0 block: when the mark line is in the diff, each
  registered line must be present in `rest` (checked, "WATCHER V2 hand-down line not added as recorded") and
  only those lines are removed; any line not in an allowed patch still fails the count.
- `:636-638` — the whole-file count assertion subtracts the 44 when the patch is installed.

The number 9 is untouched. On a tree without the WATCHER V2 patch the registration is inert (mark absent), so
the clean tree stays exactly as before.

## 2. Results

Environment: `~/venvs/torch/bin/activate`, `CUDA_VISIBLE_DEVICES=""`, nothing else set in the shell. Logs in
`<worktree>/logs/`; sha256 next to each.

| Suite | Tree | Result | Wall | Log (sha256) |
|---|---|---|---|---|
| `tests/test_ll6_inference_bundle.py` | patched (`d6b4235` + 3 patches + this fixup) | **14/14 gates, 13/13 mutants killed, rc 0**; the 4 mutants that lost credit (`scaler_log_changed`, `scaler_flag_dropped`, `clamp_threshold_changed`, `step6_flag_not_set`) kill again with `unmutated={…: True}` | 215 s | `logs/s62f_ll6_patched2.log` (`117c5eb8…53998c`) |
| `tests/test_why_report_flags.py` (pytest) | patched | **32 passed** | 2 s | `logs/s62f_why_flags_patched.log` (`ed47d8a7…eea994`) |
| `tests/why_flags_mutants.py` | patched | **25/25 ok** (clean pass + 25 killed) | 32 s | `logs/s62f_why_flags_mutants.log` (`dddbb7b4…86d4a2ff`) |
| `tests/test_why_report_flags.py` (pytest) | clean `d6b4235` + this fixup only | **32 passed** (the WATCHER V2 registration is inert without the patch) | 2 s | `/mnt/scratch/s62f_fixup/clean_tree/logs/clean_why_flags.log` (`85c0e6b5…c7416e`) |
| `tests/test_ll6_inference_bundle.py` | clean `d6b4235` + this fixup only | **14/14 gates, 13/13 mutants killed, rc 0** (the presence check is inert where the B6 code is absent, so the pre-B6 tree stays green) | 207 s | `/mnt/scratch/s62f_fixup/clean_tree/logs/clean_ll6.log` (`155b2b44…472d6f`) |

- First patched ll6 run: 13/14 gates — the one red was `LL6.no_write_outside_out`, because I ran the
  why-report suites in the same tree while ll6 was running. My own artifacts, not the suite's. The rerun
  (above) ran ll6 alone and the no-write gate is green (`changes: []`). Log: `logs/s62f_ll6_patched.log`
  (`9df6dd27…72a733`), kept as the record of the collision.
- The failing set of the red run matched s60p's R1 exactly (`/agent_metadata/inputs[2..]/…` differ); with the
  fixup those keys are absent from the differ list and `hash_policy_inputs_present` is True for all four
  families.

## 3. Apply proof

Fresh clone at `d6b4235` (`/mnt/scratch/s62f_fixup/patched_ref`), then in order:

1. `STEP23_BATCH_V2_20261202.patch` (`22523545…4c20`) — `git apply` rc 0 (the one recorded whitespace warning).
2. `WATCHER_HANDDOWN_V2_20261202.patch` (`17da80f2…3acc`) — rc 0, clean.
3. `HASH_POLICY_COMBINED_20261202.patch` (`3c9dacca…edcf`) — rc 0, clean.
4. `PROOF_FIXUP_R1_R2_20261202.patch` — `git apply` rc 0, clean.

After step 4, `diff -q` of both changed test files against this worktree: identical. The worktree itself was
built by applying the same three patches (sha256 checked first) to its own `d6b4235` checkout, then the same
fixup edits; the scratch clone proves the chain.

## 4. The fixup patch

- `docs/drafts/proof_20261202/fixup_v1/PROOF_FIXUP_R1_R2_20261202.patch` — tests only, two files,
  +113 −4. Diff against the patched state (the three patches applied), not against `d6b4235`.
- sha256: `19528ea402b601720aef1f16dbdf017e37030a62f7ce10f0c6ad62e10ba3b6ab`.

## 5. The search the task asked for (ALSO, report only; nothing changed)

Suites in `tests/` and `scripts/` that compare Step 6 output or `agent_metadata` with a base run, or that diff
`agents/watcher_agent.py` against a base revision, and whether each already handles the B6 entries / the
WATCHER V2 lines.

**Step 6 output / agent_metadata vs a base run**

| Suite (file:line) | Handles B6? |
|---|---|
| `tests/test_ll6_inference_bundle.py:533-571` | Fixed here (R1). |
| `tests/test_ll7_signed_attribution.py:493-517` (`LL7.step6_cli_pool_output_identical_to_base`) | No set-aside needed: all three runs execute the same tree `prediction_generator.py` (only the attribution modules come from base), so the B6 entries are written identically on both sides. Green 16/16 on A (s60p). |
| `tests/test_grading_link.py:1431` (`drop_hash_policy_inputs`), used at `:1683` with `G19_ROLES` | Yes, by the checked set-aside (s53f W7). |
| `tests/test_grading_code_gates.py:430` (`drop_hash_policy_inputs`), used at `:462` (`s1_defaults`, 4 roles) | Yes. |
| `tests/test_selfplay_nn.py:1557-1570` (`gate_step6_same`) | Yes: checks the four appended roles/keys/hashes against sha256 of the files, then sets `inputs` back to the two legacy entries before the pool/score comparison (s58h "FOR BETA" 6). |
| `tests/test_hash_policy_b1_b6.py:46` (B6 gate) | Owns the entries: gates their presence and exact shape; not a base comparison. |
| `tests/test_e2e_vote_harness.py:206,710` | Runs the real Step 6 CLI but asserts votes/schema, never compares `agent_metadata.inputs` with a base. Unaffected; green 15/15 on A. |
| `tests/test_1b_step6_nn_refusal.py:398-411` | Uses `next_draw_prediction.json` only for the refusal path (writes a stale file first). No base comparison. Unaffected; green 8/8 on A. |
| `tests/test_chapter1_p0_corrections.py:616-659` | Asserts Step **1** `agent_metadata` (`suggested_params`, `pipeline_step`). Not Step 6. Unaffected; green 12/12 on A. |
| `tests/test_flag_model_binding.py:542` | Asserts Step **5** `agent_metadata.run_id`. Not Step 6. Unaffected; green 60 passed on A. |
| `tests/test_why_report_auto.py:766` | Writes its own synthetic `agent_metadata`. Unaffected; green 23/23 on A. |
| `tests/test_s172_phase4_coordinator.py:1954` | A comment only. Unaffected. |
| `tests/test_hash_fields_b7_b9_b10_b11.py` | Compares the json loader readers against BASE, not Step 6 output. Unaffected; green 7/7 on A. |
| `scripts/` | No suite compares Step 6 output or `agent_metadata` with a base (`compare_engine_outputs.py` compares Step 1 engine bundles). |

**`agents/watcher_agent.py` diffed against a base revision**

| Suite (file:line) | Handles the WATCHER V2 lines? |
|---|---|
| `tests/test_why_report_flags.py:45, 544-585` | Fixed here (R2). |
| `tests/test_why_report_auto.py:944-948` (`owner_state`), `:953-1011` (`W2.owner_patch`) | Tolerates them: the owner-file state accepts base / base+W2 patch / +W3 / "W2 hunks present" proved by reverse-apply, so the 44 added lines elsewhere in the file do not disturb the W2/W3 hunks. Green 23/23 on A. |
| `tests/test_watcher_safety_repairs.py:88, 227, 310, 384, 439` (BASE `741822b`) | Compares only `evaluate_results` and `main` function sources vs `git show`. The V2 lines are outside those functions. Unaffected; green 21/21 on A. |
| `tests/test_watcher_followup_repairs.py:93, 292, 363` (BASE `b6cb789`) | Compares only the `run_pipeline` method source. Unaffected (method-level; not run in s60p). |
| `tests/test_watcher_loop_lane_a.py:49, 1258-1262` (BASELINE_REV `2eb65de`) | Executes the OLD watcher source for the behavior comparison; no whole-file text diff of the current file. Unaffected; green 30 passed on A. |
| `tests/test_watcher_applied_record.py:55, 795-797, 883-891` (BASE_COMMIT `2eb65de`) | Asserts the applied-record logic FAILS on the old watcher; the current file is not diffed against it. Unaffected; green 44 passed on A. |
| `tests/test_flag_model_binding.py:88, 118, 1330` (BASE_REV `14815a7`) | Loads the base watcher to compare driver behavior (argvs/health/results) with the base manifest; no file-text diff. Unaffected; green 60 passed on A. |
| `tests/test_pwc_backup_stage3.py:52, 620-644` (BASE `b2efdef`, `G-WATCHER-FLEET`) | Does NOT set the V2 lines aside: it parses the whole current `agents/watcher_agent.py` AST minus the `require_fleet` keyword and requires AST-identity with base. The gate was already red on clean `d6b4235` for recorded reasons (s60p P6, source anchors stale), so the 44 lines land inside an already-red gate and change no verdict. Not changed (report only). |
| `tests/test_registry_ll_register.py:309` | Diffs `agent_manifests/reinforcement.json`, not `watcher_agent.py`. Its red is pre-existing (s60p P3). Unaffected by the V2 lines. |
| `tests/test_miner_skip_switch.py:1116-1117` | Asserts a 9-line study-continuity rule string occurs exactly once in HEAD's `watcher_agent.py` (a text anchor, not a base diff). The V2 patch does not touch that text. Unaffected; green 32/32 on A. |
| `tests/test_switch_check.py:101, 191-197` and `scripts/diagnostics/switch_check.py` | Synthetic parity text anchors for a scratch harness (the WATCHER entry is a synthetic snippet, not the real file). Not a base diff of the real file. Unaffected; green 20 passed on A. |
| `scripts/owner_land.py:86` and `tests/test_owner_land.py` | Parity of the hand-landed files LIST (names), not contents vs a base. Unaffected. |
| `tests/fixtures/l5_fresh_process_probe.py:29-62` (BASE `7b9184a`, run by `tests/test_s172_small_repairs_part3.py:46`) | Probe fixture: git-shows the old watcher for the L-5 mutant arm. No diff of the current file. Unaffected. |
| `tests/capture_run4_clean_control.py:24-50` | Run-4 capture fixture: refuses unless HEAD == the fixture base commit and the target is unmodified. Not a current-vs-base comparison. Unaffected. |
| `tests/test_s172_run4_routing_patch.py:140, 163-165` | Hashes `b11b6fd`'s watcher against a captured control digest; two historical states, not the current tree. Unaffected. |
| `tests/test_step0_trse_repair.py:49, 100, 442, 652` (BASE `5c0e8d2`) | Behavioral comparison of Step 0 between control and live tree; no watcher text diff. Unaffected; green 44/44 on A. |
| `tests/test_loop_wiring.py:45, 484-508` (LOOP_BASE_REV `2eb65de`) | Checks out the base in a scratch clone and compares loop outcomes; no file diff. Unaffected; green 10/10 on A. |
| Out of scope by reading: `tests/test_benching_switch.py:48` (BASE_FILES are the two reader files), `tests/test_g2_grade_scope_fix.py:37, 53` (git-shows `training_health_check.py`), `tests/test_why_report_runner.py:60, 378` (git-shows `why_report_flags.py`). |
| The new WATCHER V2 owners: `tests/test_step23_runtree_endpoints_build.py:984`, `tests/test_s43r_ramdisk_dispatch_profile.py`, `tests/test_s50c_c5_c1.py` — they gate the hand-down behavior itself, not a base diff. Green on A. |

## 6. Rules kept

- No commit, no push, no pipeline, no GPU job, no ssh, no Beta or Gemini relay. Nothing written in
  `~/distributed_prng_analysis`, `~/miner_staging`, `/dev/shm/prng` or any `~/skipsw_run_*`.
- Edits are tests only: the two files named above. No product code, no `agents/watcher_agent.py`, no
  `distributed_config.json`.
- The patched `agents/watcher_agent.py` and `prediction_generator.py` were read for anchors and roles
  (`agents/watcher_agent.py:2056, 3099-3157`; `prediction_generator.py:1051-1052, 1573-1657`) and not edited.
- These are plumbing faults in test guards. Nothing here says anything about TFM's hit rate.
