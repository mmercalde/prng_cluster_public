# READY: Step 2-3 faults fix-up (B16, O-6), s38f, 2026-12-01

Agent s38f, worktree `/mnt/scratch/tfm_worktrees/sub/20261201-211317-s38f_step23fixup`, HEAD `75dc413`. Nothing committed,
nothing pushed, no pipeline, GPU or rig job, no ssh, no relay. Owner ruling for this work (main tree, read only):
`logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`, verbatim: "lets fix the two known step 2-3 faults- first."
Its effect line: "Nothing lands without the owner yes."

These are plumbing faults (where Step 3 localhost jobs read and write; which addresses Steps 2-3 reach). Nothing here says
anything about TFM's hit rate.

## Prior record

**Searches run** this session, `/bin/grep -rl -- PATTERN` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`; hit lines then
read with `/bin/grep -n`:

| Pattern | Files hit |
|---|---|
| `B16` | CHAPTER_13_AUDIT, CHAPTER_13_LIVE_FEEDBACK_LOOP, CHAPTER_14_AUDIT, CHAPTER_14_TRAINING_DIAGNOSTICS, CHAPTER_CORRECTIONS_REPORT_20261111, TODO_CONSOLIDATED. Only `TODO_CONSOLIDATED.md:60` is this subject; `:404` is TODO_SELFPLAY B16-B19, another item with the same label |
| `O-6` | CHAPTER_4_AUDIT, CHAPTER_4_FULL_SCORING, CHAPTER_9_AUDIT, CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE, TODO_CONSOLIDATED |
| `TFM_RIG_PROFILE` | none |
| `step23_endpoints` | none |
| `s36a\|s37x\|s38f` | none |
| `job-base\|job_base` | none |
| `local-tree\|local_tree` | none |
| `filter_config_nodes` | none |

**Documents that already record the subject:**
- `docs/TODO_CONSOLIDATED.md:60`: blockers (1) Step 3 from a run tree reads the main tree's `scoring_chunks/` (B16) and (2) Steps 2-3
  use the bare-metal addresses (O-6), both ALREADY RECORDED there.
- `docs/CHAPTER_9_AUDIT.md:162`: O-6, "not labelled BROKEN"; no document says Steps 2-3 should consume the resolved set.
- `docs/CHAPTER_9_AUDIT.md:42`: `rig_profiles_config.json` `default_profile: "proxmox"`, resolved by `execution_set.py`.
- Outside the scope, the inputs to this task: the s36a build report `docs/drafts/step06_v1/READY_STEP23_FAULTS_20261201.md` and the
  s37x attack report `docs/drafts/step06_v1/ATTACK_STEP23_FAULTS_20261201.md` (section 8 fixes 1-5 are what this fix-up applies).

**Labels:**

| Item in this report | Label |
|---|---|
| W1 fix (import `step23_endpoints` only on request) | ALREADY RECORDED as a weakness (attack report W1, section 8 fix 1); the fix is NEW |
| W5 fix (absolute `--job-base`; flag unmapped localhost paths) | ALREADY RECORDED (attack W5, fix 2); fix NEW |
| W6 fix (no double mapping in a nested run tree) | ALREADY RECORDED (attack W6, fix 2); fix NEW |
| W2 fix (one NOTICE line on `auto` fallback) | ALREADY RECORDED (attack W2, fix 3); fix NEW |
| W4 fix (shell scripts pin the resolved profile name) | ALREADY RECORDED (attack W4, fix 4); fix NEW |
| W7 fix (dropped config nodes at WARNING) | ALREADY RECORDED (attack W7, fix 5); fix NEW |
| A1 (opt-in: no variable = config addresses, proof 5 reds without the variable) | ALREADY RECORDED (attack A1, s36a P5); left unchanged, owner's call |
| B17, N1, P1 (ramdisk cache), W3, the WATCHER diff (P5) | ALREADY RECORDED (s36a report, attack report); not touched |
| Anything that changes a ruling | none |

**Not searched:** the host beyond the one owner ruling file and read-only `ls -la` of the main tree's `optuna_studies/` and
`full_scoring_results/` (section 3); the rigs and Proxmox hosts; ser8 archives; the private repository; project files not in the
repository (session handoffs); `docs/drafts/` beyond the files named.

## 0. Result

| Fix | Where (this worktree) | Test (build test file) | Mutant, and why it goes red |
|---|---|---|---|
| W1 | `scripts_coordinator.py:1377-1418` | `test_w1_import_only_when_profile_requested` (`:460-482`) | `:485`: an unconditional `import step23_endpoints` put back: `ModuleNotFoundError`, rc 1 != 0 |
| W5a | `scripts_coordinator.py:205-220`, `:449` | `test_w5_relative_job_base_refused` (`:495`) | `:506`: check removed: "DID NOT RAISE LocalTreeError" |
| W5b | `scripts_coordinator.py:508-512`, `:574-600`, `:767-777` | `test_w5_unmapped_localhost_path_flagged` (`:512-539`) | `:542`: no flag: the WARNING line is absent from the banner |
| W6 | `scripts_coordinator.py:561-562` | `test_w6_nested_run_tree_not_mapped_twice` (`:550-571`) | `:589`: the s36a mapper: `.../runs/T1/runs/T1/scoring_chunks/c.json` |
| W2 | `scripts_coordinator.py:519-525`, `:569-572` | `test_w2_auto_fallback_notice` (`:597-619`) | `:622`: silent fallback: 0 NOTICE lines, 1 expected |
| W4 | `run_step3_full_scoring.sh:98-113`, `run_scorer_meta_optimizer.sh:89-104`, `step23_endpoints.py:34`, `:182-188` | `test_w4_shell_pins_resolved_profile[both scripts]`, `test_w4_profile_cli` (`:644-679`) | `:682`: the `export` line removed: `PIN=default`, and after the map flip the next consumer gets `.120/.154` |
| W7 | `step23_endpoints.py:130-146`, `:124` (call in `repoint`), `:163-164` | `test_w7_dropped_nodes_warned`, `test_w7_cli_prints_warning` (`:692-728`) | `:731`: `logger.warning` -> `logger.info`: 0 WARNING records |

Line numbers read this session. Build test file: **37 passed** (the 19 s36a tests, unchanged, plus 18 new). Proof file
(`tests/test_step23_runtree_endpoints_proof.py`, copied unchanged from s36b): **19 passed** with `TFM_RIG_PROFILE=default`;
**5 failed, 14 passed** with no variable, the same five `*_configured_proxmox` reds the attack report section 1 explains (A1, the
opt-in design, kept as instructed). Each mutant was also run once with its `pytest.raises` removed (a scratch copy of the test file
outside the worktree) to read its failure message; the messages are the ones in the table, so each goes red for the reason it targets.

## 1. The fixes

**W1.** `main()` no longer imports `step23_endpoints` first. It checks `args.rig_profile` and `TFM_RIG_PROFILE` for a non-empty
value (`scripts_coordinator.py:1383`); only then it imports the module and calls `requested_profile` (which still decides, as in
s36a). With neither, nothing is imported, so a `scripts_coordinator.py` without the helper beside it runs (test: copied alone into a
temp tree, `--dry-run`, rc 0). With the variable and no helper it stops with `ERROR: ... step23_endpoints.py cannot be imported`, rc 2
(`:1384-1390`), not a traceback. The construction of `ScriptsCoordinator` is now inside the same `try` as `run()` (`:1403-1418`), so
the W5 refusal exits rc 2 with an `ERROR:` line. **Landing list:** `step23_endpoints.py` must land with `scripts_coordinator.py`
(the variable path needs it).

**W5.** (a) `_checked_job_base` (`:210-220`) refuses a relative `--job-base` with `LocalTreeError`; unset or `""` stays "the
localhost node's configured path", as before. (b) Under an effective `launch` whose tree differs from the configured localhost path,
`_unmapped_localhost_paths` (`:574-600`) lists each localhost job value that, after mapping, still resolves (`os.path.realpath`, so
a symlink counts, attack case B2b) under the configured tree and not under the launch tree. The banner prints one line
`WARNING: N localhost job(s) still name the configured tree ...; first: job <id> <path>` and logs up to five at WARNING
(`:767-777`). It flags; it does not refuse (the task says "flag"). With the committed generator and config, job paths are written
against the same string as the default job base, so nothing prints (test: the correctly written job set prints no such line).

**W6.** `_map_path_for_node` returns a value unchanged when it already equals the launch tree or lies under it (`:561-562`),
before the job-base test. Base paths still map once (test asserts both).

**W2.** When `auto` would pick `launch` (run-scoped jobs, no `--preserve-paths`) but the start directory has no
`distributed_worker.py`, it still falls back to `config` as in s36a, and now prints one line (`:569-572`):
`NOTICE: --local-tree auto: <cwd> is not a TFM tree (no distributed_worker.py); localhost jobs run in the configured tree <path>`.
Not printed when started from the configured tree itself (realpath compared, `:523-524`), under `--preserve-paths`, or with an
explicit `--local-tree`. This is a new stdout line, at HEAD absent, in exactly the case attack B1 describes (a hand run or partial
tree). The committed Step 3 shell starts the coordinator in its own tree, which has `distributed_worker.py`, so its output does
not change (item 4c `G0.shell_full_off_identical` passes, section 2).

**W4.** Each entry script resolves once and exports the resolved name before the first consumer (the ramdisk preload):
`run_step3_full_scoring.sh:98-113` (after the item 4c binding-removal block, which must stay first; before `source
ramdisk_preload.sh`), `run_scorer_meta_optimizer.sh:89-104` (before its preload source). A new helper subcommand
`step23_endpoints.py profile` prints the resolved profile name, or an empty line when nothing is asked (`step23_endpoints.py:182-188`).
`TFM_RIG_PROFILE=default` becomes e.g. `proxmox` for the rest of the run, with one `[INFO] ... pinned for this run` line; every later
consumer (preload node list, Phase 2 remote list, the item 4b map-back, `scripts_coordinator.py`, the Step 2 push and collection)
inherits the name, so a `default_profile` edit mid-run no longer splits the run. An unresolvable value stops the script, rc 2.
Unset: the block does nothing (test asserts `PIN=unset`). `ramdisk_preload.sh` itself is not changed by this fix-up: it is sourced
(exporting there would pin the owner's interactive shell) and it already resolves once per source. The WATCHER side (export the
frozen set's name, s36a P5) is not touched (`agents/watcher_agent.py` out of scope).

**W7.** `repoint` now calls `_warn_dropped` (`step23_endpoints.py:124`, `:138-146`): config nodes not in the resolved set (the
same test `filter_config_nodes` applies, `execution_set.py:906-913`, which still logs each at INFO and is not edited) are named in
one WARNING. The CLI configures `WARNING: %(message)s` on stderr when no handler exists (`:163-164`), so the shell scripts' stdout
(captured into node lists) is unchanged and the warning shows on the console. Test: a config with `192.168.3.200` and no map entry
gives exactly one WARNING naming it with `profile=proxmox`; nothing dropped gives none; unset variable gives no stderr at all.

## 2. Suites (side by side, five processes at once, torch venv, `CUDA_VISIBLE_DEVICES=""`, outputs `logs/s38f/`, git-ignored)

| Suite | Result | Log sha256 |
|---|---|---|
| `tests/test_item4_step2_reach.py --out logs/s38f/item4` | **80/80 gates pass**, 456 s | `bd485c45…0b80` |
| `tests/test_item4b_input_binding.py --out logs/s38f/item4b` | **SUMMARY gates 34/34 mutants 30/30**, 589 s | `dc490c2b…bc657` |
| `tests/test_item4c_history_binding.py --out logs/s38f/item4c --baseline-rev d1dfa3f` (full suite; it takes the flag, `:1543`) | **SUMMARY gates 55/55 red-on-base 35/35 mutants 54/54**, 1858 s; `G0.step5_off_identical` PASS, `G0.shell_full_off_identical` PASS, `Z.worktree_unchanged` PASS | `8a52f8cb…2f33d` |
| `tests/test_step2_launcher_c1.py` | **18/18 cases PASS; 14/14 mutants KILLED**, RESULT: PASS | `652b7442…e998` |
| `tests/test_e2e_vote_harness.py --out-root logs/s38f/vote` | **gates 15/15 pass, mutants 17/17 killed**, 304.4 s | `af755e4e…6f49` |

Guards: `git status --porcelain` equal before and after the suites (`logs/s38f/git_status_before.txt` against a fresh read); the
main tree's `optuna_studies/` and `full_scoring_results/` listings (`ls -la`, read only) equal before and after
(`logs/s38f/main_*_before.txt`). The c1 suite's log shows Optuna "A new study created in RDB"; the main tree's `optuna_studies/`
listing did not change, so it went elsewhere (where: UNVERIFIED, not looked for). This report was written after every suite had
exited.

Two comment-only edits after the suites: `step23_endpoints.py:132` (`execution_set.py:907-912` corrected to `:906-913`) and
`scripts_coordinator.py:1381-1382` (wording of the W1 comment). Build test
file and proof file re-run after it: 37 passed; 19 passed with `TFM_RIG_PROFILE=default`. The five suites were not re-run for a
comment.

## 3. Not done, on purpose

- **A1 (opt-in).** No variable = the config's addresses, as at `75dc413`. The owner's call.
- **B17, the ramdisk cache (N1, P1), W3, `agents/watcher_agent.py`, `agent_manifests/`, `execution_set.py`,
  `distributed_config.json`:** not touched.
- Not run: the full suite list (the lead's fresh-copy proof), anything with ssh, a GPU, a rig or WATCHER.

## 4. Landing list and patch

Tracked files changed (s36a build + this fix-up): `scripts_coordinator.py`, `run_step3_full_scoring.sh`,
`run_scorer_meta_optimizer.sh`, `ramdisk_preload.sh` (s36a only). New files: `step23_endpoints.py` (must land with the coordinator,
W1), `tests/test_step23_runtree_endpoints_build.py`, `tests/test_step23_runtree_endpoints_proof.py`, and in
`docs/drafts/step06_v1/`: `READY_STEP23_FAULTS_20261201.md` (s36a), `ATTACK_STEP23_FAULTS_20261201.md`,
`attack_step23_repro.py`, `attack_step23_drive_g0_off.py` (s37x), this report.

Combined patch for the lead's proof: `docs/drafts/step06_v1/STEP23_FIXUP_COMBINED_20261201.patch` = `git diff` of the four tracked
files plus each new file above except this report, as `git diff --no-index /dev/null <file>`. Its sha256 and the check that it
applies to a clean `75dc413` export are in section 5.

## 5. Patch check

- File: `docs/drafts/step06_v1/STEP23_FIXUP_COMBINED_20261201.patch`, sha256
  `8b6cee096792590ae84cda749847d8f673d65baceefee245c422db38f12daacf`, 11 `diff --git` sections (4 tracked + 7 new files).
- Check: `git archive 75dc413 | tar -x` into a scratch directory outside the repository, `git apply --check` then `git apply`:
  applied (one whitespace warning: `attack_step23_drive_g0_off.py` ends in a blank line, as in its source). Each of the 11 files
  then compared with `cmp` against this worktree: all identical; executable bits kept (`run_step3_full_scoring.sh` `-rwxrwxr-x`
  in both).
- To apply in a fresh copy at `75dc413`: `git apply docs/drafts/step06_v1/STEP23_FIXUP_COMBINED_20261201.patch` (then copy this
  report and the patch itself, which the patch does not contain).

## Questions for the owner

1. A1: keep Steps 2-3 opt-in (`TFM_RIG_PROFILE` on the WATCHER launch line, or the s36a WATCHER diff P5), or resolve the map's
   default with no variable? Unchanged here.
2. W5: the unmapped-path check flags and continues. Refusing instead is a one-line change; it would stop a hand run with a wrong
   `--job-base`. Which do you want?
