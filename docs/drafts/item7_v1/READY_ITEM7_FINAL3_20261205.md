# READY: item 7 Lane 1, the owner's three answers built (s105a, 2026-12-05)

Task `s105a-item7-final3`. Folder `/home/michael/tfm_worktrees/s105a` (resolves to `/mnt/scratch/tfm_worktrees/s105a`).
The clone is at `1637ebe`, with s104a's uncommitted changes laid on top of it. Nothing was committed or pushed. No GPU
was used (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` were empty in every run), and no
pipeline was run. `~/bin/tfm_state_backup.sh` was not edited.

Governing rulings, both read in full (`sha256sum` run here):

- `logs/e2e_session/OWNER_RULING_item7_3q_20261205.txt`, `84d78ca11eb12d4c3adfcb40e2a5ebf4a0977931cfe40ad590c326654c253f02`.
  This is the one built here.
- `logs/e2e_session/OWNER_RULING_item7_19q_20261205.txt`, `3ed677a5467480732de1ada4a86c7260d9533836c1e693dcefef809586730ab6`.
  It still governs everything s104a built.

## Prior record

**Searches run.** `grep -rlI` over this clone's `docs/`, `CLAUDE.md` and `AGENTS.md`:

| Searched for | Result |
|---|---|
| `block_signflip` | 8 files, all under `docs/drafts/item7_v1/`. One finding matters now: U2 READY open point 5 (`READY_ITEM7_U2_20261201.md:139`) says "`block_signflip`'s sign-flip p-values have no independent recompute; the recompute covers the binomial legs only". See K3. |
| `skipped_draws` | Only s104a's READY (R8, and its question 2). |
| `continue_only_masked` | s104a's READY, FIX READY and the brief amendments. None of them is about the skip counter. |
| `tfm_gate_state`, `sealed per-try` | Only s104a's READY and its R1 patch. |
| `tfm_state_backup` | 21 files. These are backup records and audits. None mentions the gate folder except s104a's. |
| `chooser` | Brief `:313` (G19c), plan v3 `:390-404`, `:727`, and U2 READY D2 (`:10`, "The journal and the exit code are readable by the chooser"). |

**Documents read** (only the sections needed):

- both rulings;
- s104a's READY: §1-§8 and Appendix A (`/home/michael/tfm_worktrees/s104a/docs/drafts/item7_v1/READY_ITEM7_OWNER_ANSWERS_20261205.md`,
  sha256 `c5ff2340435a41c28c4d300f699668bb5cb2c6a1665b602697f4faa4177f264e`);
- U2 READY's open points (`:133-141`);
- FIX2 §3's test table rows for W and G (`:200-201`);
- the backup script: `:72-78` (paths), `:195-300` (collection, main-tree rule), `:300-410` (worktrees) and `:530-545`
  (manifests, README).

**Labels:**

| Item | Label |
|---|---|
| 3q-1, 3q-2, 3q-3 code, tests, patch and mutants (below) | NEW |
| K1: `per_draw_exact` cannot pass the 8 scenarios. Measured again here at the committed settings. | ALREADY RECORDED (U2 READY `:97-115`; s104a question 1) |
| K3: with `block_signflip` committed, the paired leg that decides a try has no independent recompute | ALREADY RECORDED (U2 READY `:139`). It matters more now: it was an option, and it is now the committed test. Question 1. |
| K4: the committed config names no real-arm pools, so the committed calibration refuses `CALIBRATION_MISSING` until it does | ALREADY RECORDED (s99f4 X2-5, stats test `test_G19b…`). This is a fact for the owner, not a defect. |

**Not searched:** Beta's exchange folder; Zeus; SER8; the backup snapshot tree `~/tfm_state_backup` and its git remote.

## 1. Base check

- **Clone.** `git clone -q --shared /home/michael/distributed_prng_analysis /mnt/scratch/tfm_worktrees/s105a` gave HEAD
  `1637ebe541b4565453e7d3737334711d1edb505c`, the same as s104a's HEAD (`git -C s104a rev-parse HEAD`).
- **The s104a set has 104 paths.** `git -C s104a status --short -uall`, with `.proof/` left out, lists 15 modified
  tracked files and 89 untracked files.
  - The 89 are s99f's 78, plus s104a's new test, report and the 9 files in `owner_answers_s104a/`.
  - Both lists are in `docs/drafts/item7_v1/final3_s105a/` (`s104a_tracked.txt`, `s104a_untracked.txt`,
    `base_paths.txt`).
- **How it was laid on.**
  - Tracked files: `git -C s104a diff 1637ebe` was saved to `final3_s105a/s104a_tracked.diff` (sha256
    `f10bc0fb01aa2113b415a8c7f5deacea493e36e1aaf6b0324cf06ea67c8e09c2`). `git apply --check` passed, then `git apply`.
  - Untracked files: `cp -p` of each path.
- **Check against s104a's working tree.** The sha256 of all 104 files was taken in s104a's tree
  (`final3_s105a/base_sha256_s104a.txt`). `sha256sum -c --quiet` in this tree reported no mismatch: **104 of 104 equal**.
  - s104a's Appendix A holds the hashes of the files as taken from s99f, before s104a's edits. The working tree is the
    authority the task names, so the check was made against it.
- **The frozen base for the before runs.** `.proof/base_tree` is an rsync of the tree as laid on. The three files I had
  already edited by then were copied back from s104a. The same `sha256sum -c` gave `BASE_OK` there too.

## 2. The three changes

Line numbers are in this tree.

### 3q-1: `block_signflip` is the committed pass test

**Code and config (3 lines of behaviour):**

- `configs/walk_forward_gate.json:32`: `"pass_test": "block_signflip"` (was `per_draw_exact`).
- `agents/walk_forward_gate_apply.py:84-86`: U3's fallback for an absent `pass_test` is now `block_signflip`, so U3 and
  the committed config cannot disagree. This is the s99f3 `incumbent_settings` lesson. U3 has no reader of that
  fallback today (`setting(cfg, "pass_test")` is never called; U3 uses the declared pass test, `:690`), so this only
  makes the two agree. The allowed values still include `per_draw_exact`.
- Unchanged, and still in force:
  - the loader requires all 8 scenarios (`agents/walk_forward_gate.py:327-334`, s104a F1);
  - `calibration_for` counts a record only with all 8 passed (`:1576-1584`);
  - `per_draw_exact` stays a registered value (`agents/walk_forward_gate_stats.py:47`, `walk_forward_gate.py:207`).

**Calibration at the committed settings.** Test `tests/test_walk_forward_gate_final3_s105a.py::test_s105a_3q1_calibration_at_the_committed_settings`.

- What it uses:
  - The real harness (`run_calibration`) at the committed geometry. That geometry is `planned_geometry` on slice A with
    the committed `wf.base_args`: 8 blocks `[628, 628, 630, 628, 628, 628, 628, 628]`.
  - Every calibration key copied from the committed config: replicates **20,000**, seed **20261201**, rule
    `upper95_le_node_alpha`, node alpha 0.005, the 8 required and 2 report-only scenarios, k 100, n_min 1000.
  - The two values that are not committed values: a sandbox state root, and synthetic real-arm pools (K4).
- Result per scenario, at 20,000 replicates each. Rule: upper 95 ≤ 0.005. Copies of both records are in
  `final3_s105a/calibration_*_record.txt`.

| Scenario (required) | block_signflip rate / upper95 | per_draw_exact rate / upper95 |
|---|---|---|
| N0 | 0.00025 / 0.00053 | 0.00115 / 0.00163 |
| one_true_leg_paired | 0.00275 / 0.00344 | 0.00485 / **0.00574 FAIL** |
| one_true_leg_chance | 0.00080 / 0.00121 | 0.00440 / **0.00525 FAIL** |
| repeat_rho_0.01 | 0.00010 / 0.00031 | 0.00170 / 0.00226 |
| repeat_rho_0.05 | 0.00030 / 0.00059 | 0.00200 / 0.00260 |
| cross_origin_correlation | 0.00010 / 0.00031 | 0.00025 / 0.00053 |
| session_heterogeneity | 0.00000 / 0.00015 | 0.00030 / 0.00059 |
| real_arm_regenerated | 0.00020 / 0.00046 | 0.00135 / 0.00186 |
| record `passed` | **True**; the promotion check finds it | **False**; the promotion check refuses `CalibrationMissing` |

- The two report-only scenarios: `block_signflip` beta_block_case 0 / 0.00015 and adaptive_overlap_composite
  0.00210 / 0.00272. Under `per_draw_exact` they are 0.334 and 0.018 (not required).
- s104a's numbers for `per_draw_exact` (0.00617, 0.00520) came from blocks `6×628 + 2×629`. The geometry here is the
  one the gate itself plans from the committed config, so the numbers differ a little. The conclusion is the same.
- Both arms of the test ran in 130 s together (all cores).

**Other tests:**

- `…::test_s105a_3q1_committed_pass_test_is_block_signflip_and_per_draw_exact_stays_selectable`. The committed value
  is `block_signflip`, and the 8 are required. `per_draw_exact` is registered in stats and in the loader, U3 admits it,
  and a config naming it loads.
- `…::test_s105a_3q1_committed_geometry_admits_a_block_signflip_pass`. 8 blocks, so `_refuse_impossible_pass` does not
  refuse: 2^-8 ≤ 0.005.
- `tests/test_walk_forward_gate_blind.py:782` and `:873`. The shipped-default row is now `block_signflip`, and
  `per_draw_exact` moved to the accepted alternates.

**Test fixtures this forced.** Each keeps the assertion it had before.

- Measured before the change: with only the config changed, 62 tests went red, all `NO_POSSIBLE_PASS: block_signflip
  with 2 origins`. That is 13 core, 13 core-real, 13 attack, 21 blind, 1 s104a and the 1 e2e real try (logs
  `.proof/res/probe1__*`, `after__tests_test_walk_forward_gate_e2e.log`).
- Their synthetic tries have 2 origins, where `block_signflip` can never pass. They test the try machinery, not the
  pass test.
- Each fixture now names `per_draw_exact` explicitly, with a comment:
  - `tests/fixtures/wf_gate/u2/harness.py:145-149` (Sandbox);
  - `tests/test_walk_forward_gate_blind.py:425-428` (`make_cfg`; an override still wins);
  - `tests/test_walk_forward_gate_e2e.py:403-406` (the real try's config).
- After that, every count equals the base (§3).

### 3q-2: the skip counter in the masked journal shape

**What the chooser can read**, traced in code:

- the journal, including every TRY_ENDED line;
- `status()` (`agents/walk_forward_gate.py:457-482`);
- the service log (`_log`, `:152`, which writes the published value only);
- the exposure ledger;
- the CLI's printed result (`scripts/walk_forward_gate.py:218`: try index, published, after).

Of these, only the TRY_ENDED line carried `skipped_draws`. The sealed `gate_result.json` (try folder mode 0700) and
`--read-sealed` are outside the chooser's view. `--read-sealed` journals `SLICE_EXPOSURE_READ` first.

**Change.** `agents/walk_forward_gate.py:1638-1655` (`_end_try`).

- The TRY_ENDED line is built first.
- `skipped_draws` is added only when the shape is not `continue_only_masked` (`if not _masked(cfg)`, `:1652-1653`).
- Under the masked shape the key is absent, not null.
- `_end_try` is the only writer of TRY_ENDED, so both routes follow the shape: `run_try` (`:1792`) and reconcile from
  a sealed result (`:1877-1878`).
- The sealed record is unchanged in both shapes: `gr["skipped_draws"]` at `:1787`, written at `:1791`.

**Tests** (`tests/test_walk_forward_gate_blind.py:1558-1658`, 8 cases). They use the three R8 scenarios:
INSUFFICIENT with 307 skips, ERROR with 1, clean with 0.

- `test_s105a_3q2_masked_shape_keeps_the_counter_out_of_the_chooser_view[insufficient|error|clean]`.
  - The TRY_ENDED line has no `skipped_draws`.
  - The journal's raw bytes contain no `skipped`, and neither do `status()`, `service.log` or the exposures.
  - The journal verdict equals the published value.
  - `gate_result.json` carries the exact counter.
- `test_s105a_3q2_default_shape_still_journals_the_counter[…]`. Under `brief`, the line's counter equals the sealed one.
- `test_s105a_3q2_reconcile_after_a_crash_follows_the_shape[masked|brief]`. `_end_try` is made to crash once, after
  `gate_result.json` is sealed. Reconcile then ends the try: masked gives no key and CONTINUE; brief gives the sealed
  counter and INSUFFICIENT.
- s104a's three R8 tests (default shape) pass unchanged.

**What the masked shape still lets the chooser see:** the published value, and the verdict (`_journal_verdict`).
Under `verdict_release: full` with the masked shape, the verdict is four-valued anyway. The counter is still left out
there, as the ruling's literal reading (question 2).

### 3q-3: the backup patch (rewritten; the script is not edited)

**The gate's per-try paths** (file:line):

| What | Path (under `state_root`) | Written / read at |
|---|---|---|
| tries root | `tries/` | `agents/walk_forward_gate_io.py:285` |
| one try's folder, mode 0700 ("sealed scope (Q1)") | `tries/<slice>/<i>/` | `_try_dir` `agents/walk_forward_gate.py:388-389`; created `:751-752` |
| declaration (input; mode 0444; its sha256 is in TRY_DECLARED) | `tries/<slice>/<i>/declaration.json` | `:753-754`; read by U3 `walk_forward_gate_apply.py:700-701`, U4 `utils/gate_reservation.py:529` |
| arms file (input, made from the declaration) | `tries/<slice>/<i>/arms_file.json` | `:1730-1731` |
| **sealed result** | `tries/<slice>/<i>/gate_result.json` | `:1791` (run_try), `:1888` (reconcile); read `:1865`, `:1914` (read_sealed), `walk_forward_gate_io.py:1045`, `walk_forward_gate_apply.py:701` |
| **sealed result** (kept by reconcile) | `tries/<slice>/<i>/gate_result.pre_reconcile_<time>.json` | `:1880-1882` |
| **sealed child output** (wf stdout) | `tries/<slice>/<i>/wf.log` | `:1738` |
| **sealed grades** (per-draw rows, summaries, grader logs) | `tries/<slice>/<i>/grade/<arm>/origin_<j>/` | `:1241` |
| a crashed try's folder | `tries/<slice>/orphans/<i>_<time>/` | `:747-750` |
| wf out-dir (pools; also sealed, mode 0700) | `<repo>/data/wf_gate/<slice>/try_<i>/`, **not under `state_root`** | `:1723-1731`. The backup's main-tree rule already leaves it out: `data/wf_gate/` is git-ignored (`.gitignore:191`, `git check-ignore -v`), and the script groups ignored `data/` as one excluded directory (`tfm_state_backup.sh:290-295`) |

**The patch.** `docs/drafts/item7_v1/owner_answers_s104a/R1_tfm_state_backup_gate_state.patch`, replacing s104a's at
the same path. sha256 `6d82c170fbb1e09d62f9fff224d93458f5aaa743dc8807860c270660b7127450`. It is written against the
live script, sha256 `8522f250add97b34d545b4d72c2319dd1b02c5328fff957bd6ab9a00a740487e`; that hash is unchanged.

- **New section `# 2b.`** after `~/tfm_inbox` (hunk `@@ -241,6 +241,44 @@`). It walks `~/tfm_gate_state` and saves
  every file to `gate_state/<rel>`, except these:
  - Under `tries/`, a file is saved only if it sits directly in a try folder (`tries/<slice>/<i>/`, or
    `tries/<slice>/orphans/<x>/`) and is named `declaration.json` or `arms_file.json`. Everything else under `tries/`
    is withheld.
  - This is a keep-list, so a result file a later gate version adds is withheld by default.
- **What is saved:** the journal, journal head, locks, STOP history, `active.json`, `blobs/`, `checkpoints/`,
  `staging/`, `calibration/` and the ledgers.
- **Withheld results are not listed one by one.** One `MANIFEST_EXCLUDED` line names `~/tfm_gate_state/tries/` with
  size `-1` and the reason "gate sealed per-try results (owner 3q-3): not saved in either copy; names, sizes and count
  withheld".
  - Why: the manifest goes to both copies, and a result file's size, or the number of grade files, could tell an ERROR
    try from a FAIL. This is my precaution, not something the ruling names.
- **README line added** (hunk `@@ -534,6 +572,7 @@`): `gate_state/ = ~/tfm_gate_state/ except the sealed per-try
  results (…)`. s104a had listed this as optional.

**Checks.**

- On a copy in `tmp/r1/`, `patch -p1 --dry-run` and then `patch -p1` applied it. The result is byte-equal to the hand
  edit (`cmp`).
- The embedded Python (`<<'PY'`, lines 69-790) parses (`ast.parse`), and `bash -n` passes.
- **The rule on real gate state.** `final3_s105a/r1_patch_check_test.py`, 3 cases, all passed.
  - Each case runs a real gate try with the blind suite's scenario (insufficient, error, clean) and copies its state
    folder into a fake home. It adds an orphan folder as `declare_try` makes one.
  - It then executes only the patch's `# 2b.` block, taken from the patched script.
  - Saved under `tries/`: exactly the four `declaration.json` and `arms_file.json` files, in the try and in the orphan.
  - Withheld: `gate_result.json`, `wf.log` and every `grade/` file. Everything outside `tries/` is saved.
  - There is exactly one excluded line, and it names no result.
  - Listings: `final3_s105a/listing_{insufficient,error,clean}.txt`. They hold paths only.
- The live script was not edited, and its sha256 is unchanged (above).

### Mutants (`final3_s105a/mutants_s105a.py`; each is one exact replacement in a lane copy; result `final3_s105a/mutants_result.txt`)

**15 of 15 killed.**

| Mutant | Killed by |
|---|---|
| M-Q1a committed `pass_test` back to `per_draw_exact` | final3 committed test; blind `test_config_shipped_defaults[pass_test]` |
| M-Q1b `per_draw_exact` dropped from `PASS_TESTS` | final3 committed test |
| M-Q1c U3 fallback left at `per_draw_exact` | final3 committed test |
| M-Q1d calibration passes whatever the rate | final3 calibration `[per_draw_exact]` |
| M-Q1e replicate floor off in `calibration_for` | stats `G19b` |
| M-Q2a counter journaled in the masked shape too | 4 masked tests |
| M-Q2b counter left out in every shape | 4 default/brief tests; s104a R8 (3) |
| M-Q2c sealed record loses the counter in the masked shape | 4 masked tests |
| M-Q2d reconcile drops the sealed counter | reconcile `[brief]` |
| M-R8a (s104a's, re-anchored to the new line) counter not journaled | s104a R8 (3); 3q-2 default (3) |
| M-R1a keep-list holds `gate_result.json` | R1 check (3) |
| M-R1b sealed check off | R1 check (3) |
| M-R1c orphan folders not handled | R1 check (3) |
| M-R1d keep-list file kept at any depth | R1 check (3) |
| M-R1e withheld results named in the manifest | R1 check (3) |

## 3. Tests

**How they ran.**

- CPU only, all cores, one lane copy per suite (`.proof/run.sh`, s104a's runner pointed at this folder).
- "Base" is `.proof/base_tree`, which is s104a's tree. "After" is this tree.
- Logs are in `.proof/res/{base,after,after2}__*.log`, and the summary is in `.proof/res/summary.tsv`.
- The machine load average was 35-120 during the runs, so the times below are long.

| Suite | Base | After |
|---|---|---|
| test_walk_forward_gate_blind | 218 passed | 226 passed (+8 3q-2) |
| test_walk_forward_gate_core | 28 | 28 |
| core, `WF_GATE_U2_REAL_UNITS=1` | 28 | 28 |
| test_walk_forward_gate_stats | 19 | 19 |
| test_walk_forward_gate_apply | 77 + 1 skip | 77 + 1 skip |
| test_walk_forward_gate_loop_hook | 17 | 17 |
| six attack files, one process | 169 + 1 xfail (P-9) | 169 + 1 xfail (P-9) |
| test_walk_forward_gate_s99f3 | 5 | 5 |
| test_gate_reservation | 27 | 27 |
| test_search_horizon | 11 | 11 |
| test_step2_provenance | 13 | 13 |
| attack2_item7, one process | 77 + 1 skip | 77 + 1 skip |
| test_walk_forward_gate_owner_s104a | 15 | 15 |
| test_walk_forward_gate_e2e (10 tests, one process) | 10 passed (1061 s) | 10 passed (436 s). The first after run was 9 + 1 failed (the real try's 2-origin config, `NO_POSSIBLE_PASS`); fixed (§2), rerun `after2`. |
| test_walk_forward_gate_final3_s105a (new) | — | 4 passed (calibration at 20,000 replicates × 2 pass tests) |
| **e2e_walk_forward_selftest `--sections G --g-hooks real --g-workers 8`** | **83 of 83 gates pass (1122 s)** | **83 of 83 gates pass (1341 s)** |
| **e2e_walk_forward_selftest `--sections W`** | **108 of 108 gates pass (2088 s)**, run `base2` | **108 of 108 gates pass (1428 s)**, run `after2` |
| R1 rule on real gate state (`r1_patch_check_test.py`) | — | 3 passed |
| s105a mutants | — | 15 of 15 killed |

- **W and G ran in full on both trees.** s104a could not run them. Two W runs did not finish, and both are replaced by
  complete reruns:
  - The first base W hit its 4000 s cap (rc 124) with 28 gates printed, all PASS (`base__SELFTEST_W.log`). Its
    leftover children were killed at once.
  - The first after W was stopped by me at 22 gates printed, all PASS (`after__SELFTEST_W.stopped_partial.log`). It
    was on track to hit its own 5000 s cap under the same load.
  - The complete pair is `base2` and `after2`, run side by side under the same load.
- **Which tree each self-test ran.**
  - `after2` W ran on the final tree. The only later changes are to this report.
  - The after G lane was copied before `tests/test_walk_forward_gate_e2e.py` was edited (§2). G does not read that
    file. `diff -rq` of the final tree against that lane shows only that file and the `docs/` evidence files.
  - The after gate suites ran after the last code edit. The e2e suite was rerun (`after2`) after its own fix.
- Suites not run (not touched, and not gate suites): test_selfplay_nn, test_why_report_flags, test_discovery_boundary,
  test_hash_fields_b7_b9_b10_b11, test_loop_entry_replay, test_selfplay_trend_record, test_c13_lineage_ll13 and
  e2e_step3_selftest. s104a's numbers for them stand.

## 4. Files to land, with sha256

**119 paths.** The list is every path that differs from `1637ebe`: `git diff --name-only`, plus
`git ls-files -o --exclude-standard`. They are:

- s104a's 104 paths. 97 are unchanged here. 7 changed: 6 here, and the R1 patch rewritten in place.
- The new test file.
- 13 evidence files in `final3_s105a/`.
- This report.

"vs s104a" compares each file with `/home/michael/tfm_worktrees/s104a`.

- `owner_answers_s104a/landing_paths.txt` and `landing_sha256.txt` are s104a's record of its own landing. They are
  kept unchanged, so for the 7 files changed here their hashes are now history. This table governs.
- `final3_s105a/` (base lists, s104a diff, calibration records, R1 listings, mutant runner and results, R1 check
  script) is provenance. Whether it lands is the owner's call, as with s104a's `owner_answers_s104a/`.
- Not to land: `.proof/` (lanes, logs, base copy) and `tmp/`. Both are excluded in `.git/info/exclude`.

| Path | vs s104a | sha256 |
|---|---|---|
| `agents/walk_forward_gate_apply.py` | CHANGED | `90c486e1ad2a5a254ced09eb33e5b1bce3a5a84bcd76db18fe16a84dd3dc15e7` |
| `agents/walk_forward_gate_io.py` | same | `e08c61020655d72b463c3a6c6918b209d924dcf3d7c63fb1f035190f6272ff86` |
| `agents/walk_forward_gate.py` | CHANGED | `a04f34b500d386c1608dc21998ce155ba30d38f0c27963c7206755d7aa01d4d0` |
| `agents/walk_forward_gate_stats.py` | same | `128c7f0c3bf44cf378eeef97b58a9297e29c219493c4463c3a5cc991ea9babd5` |
| `agents/watcher_agent.py` | same | `53afd367566b20cd455a0d7d478b9433b9493d49c99b11bb7e81102a98a83501` |
| `agents/watcher_applied_record.py` | same | `468ab04b3c0ad9130821570207089022fad0f9cd25a785b15233970e0e09f899` |
| `agents/watcher_loop.py` | same | `c82e281e658ebdf07759b601255b3ba296386f26fffac4e4e7ddfc89880b33bc` |
| `configs/walk_forward_gate.json` | CHANGED | `78b254833951cd42dfb32fb08d184175205cbde39ff287b6ca33dbac9bc891e2` |
| `docs/drafts/item7_v1/BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md` | same | `970a006c4477c4c5f023944d406a0a9b37ad14a8e95e2128d3d294cf172caecc` |
| `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` | same | `3897b100afd2d43aa838858fe7ec237700d392ba3200054a3fde246f84659fb7` |
| `docs/drafts/item7_v1/final3_s105a/base_paths.txt` | NEW | `9f92a50a3e271cd5aa0ae5765490887656ced7372a563f7025743219589fd2eb` |
| `docs/drafts/item7_v1/final3_s105a/base_sha256_s104a.txt` | NEW | `77209d39bec6268dafb729caff775aa3792a0ce862a6d00fffe600d10587b07e` |
| `docs/drafts/item7_v1/final3_s105a/calibration_block_signflip_record.txt` | NEW | `ce70e26f312e1c20190164d2b62e43e3c3a1e01e333a9b47c0ee648e61cb5677` |
| `docs/drafts/item7_v1/final3_s105a/calibration_per_draw_exact_record.txt` | NEW | `58365a14d7e3f25559bbde7c51c780aab18dbd56ec6e582c46478edde2fd1fa3` |
| `docs/drafts/item7_v1/final3_s105a/listing_clean.txt` | NEW | `9231bfa112704aba6f9d2cb894059ee81d8a5fac3eeb9e47d782d10a5d61387f` |
| `docs/drafts/item7_v1/final3_s105a/listing_error.txt` | NEW | `97b4d240dea26be11cd37fc197b0c59a14a51dbd3a2070406b7f116b75b6079f` |
| `docs/drafts/item7_v1/final3_s105a/listing_insufficient.txt` | NEW | `0da5f943faf4015c14faa65255c5e0673040677031be10df88e85f18e3cf9e31` |
| `docs/drafts/item7_v1/final3_s105a/mutants_result.txt` | NEW | `933cc61289528ef8ee4f685c73fe056ef5ac05811bf533195a75f49343bc9ea1` |
| `docs/drafts/item7_v1/final3_s105a/mutants_s105a.py` | NEW | `48a21ff048a165815ec17c279c6ec22a497df50941244d63b55de1e9822311c8` |
| `docs/drafts/item7_v1/final3_s105a/r1_patch_check_test.py` | NEW | `4bdda2f8c4d7df874a408b78d15e1fbd43f39095076b634cb7bb8015b4643ee8` |
| `docs/drafts/item7_v1/final3_s105a/s104a_tracked.diff` | NEW | `f10bc0fb01aa2113b415a8c7f5deacea493e36e1aaf6b0324cf06ea67c8e09c2` |
| `docs/drafts/item7_v1/final3_s105a/s104a_tracked.txt` | NEW | `3b763fb56b80c8f74e411c11d4bd7f3a2d9d5d23323844cf0ab73d825433080d` |
| `docs/drafts/item7_v1/final3_s105a/s104a_untracked.txt` | NEW | `664738633ec8e8317ab4641b2275ce3e23f1f2cecbe89c39762a0c0d8daccf13` |
| `docs/drafts/item7_v1/owner_answers_s104a/landing_paths.txt` | same | `3b9190331c8e5dd4a6af31575e2b92473b28aaeb0d2fefff2d2dae54b550e2a0` |
| `docs/drafts/item7_v1/owner_answers_s104a/landing_sha256.txt` | same | `b997c5ec73d688405e801a614b1749e7054752e1b68bfaac01aaf8b8b35e8bf1` |
| `docs/drafts/item7_v1/owner_answers_s104a/landing_table.md` | same | `8c7756042bb118844cbdfecadd571183b7afb8923c065deb003058b4e531bdae` |
| `docs/drafts/item7_v1/owner_answers_s104a/R1_tfm_state_backup_gate_state.patch` | CHANGED | `6d82c170fbb1e09d62f9fff224d93458f5aaa743dc8807860c270660b7127450` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_files.txt` | same | `faa5698c5fea238863d2d70b2a7c165d8c6ad9610e08fc502955bdfa274a0593` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_sha256.txt` | same | `4aea8de79a1858b447ca5fbb18ae108c1507afc097241bd6b4f10aacb220b7f2` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_table.md` | same | `07fa0dc103d6fde0df50a083d82088577123c3cad57cdb2bae8503ea766b01dc` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_tracked.diff` | same | `b5c6ecde25826a3085a0337cae1be5cbd47c2ca772f99e2226826772ba9661fa` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_untracked.txt` | same | `3b6e6344e57f75a4241268278d2cbc1c0bfb22a262dede66d4c06c518bfda5da` |
| `docs/drafts/item7_v1/port_s97a/FIX1_test_gate_reservation.patch` | same | `e40d1f8b154779e692ba2309c1988e93191e717e3187a03e93afc38ee9b38cb4` |
| `docs/drafts/item7_v1/port_s97a/TODO_PATCH_A1_ITEM7_20261204.patch` | same | `3f69b1f648046e7d38a73df12132fba29862742553b9bfec536f3dfe75a73e01` |
| `docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch` | same | `5af1a40a19ea5bc2d8ad2f584581fee413bca9f35e8db4fabdb7e788bea9d301` |
| `docs/drafts/item7_v1/READY_ITEM7_FINAL3_20261205.md` | NEW (this report) | take at landing (`sha256sum`) |
| `docs/drafts/item7_v1/READY_ITEM7_FIX_20261204.md` | same | `eeef12467a3827273849a5984ebe430e218c440c212c789acd162a3e0a7a8198` |
| `docs/drafts/item7_v1/READY_ITEM7_FIX2_20261205.md` | same | `61fe43f75c6027a41dc7dd0bcb8df046c325a65aab53802ade3dd1896977376c` |
| `docs/drafts/item7_v1/READY_ITEM7_OWNER_ANSWERS_20261205.md` | same | `c5ff2340435a41c28c4d300f699668bb5cb2c6a1665b602697f4faa4177f264e` |
| `docs/drafts/item7_v1/READY_ITEM7_PORT_20261204.md` | same | `bceed88e7f7b321ec68508739c1666c3f50287bdd6aa50f856c6b4449fff2031` |
| `docs/drafts/item7_v1/READY_ITEM7_T_20261201.md` | same | `7cb0a3a1d2217c590dc09dbe8a1efe549cd5c196b039d6ccff47c694e1a13982` |
| `docs/drafts/item7_v1/READY_ITEM7_U1_DRIVER_20261201.md` | same | `9d30e1585dd6a22a18d3c2c41bddec941f33c029966f4eea532fc0c98bec1d63` |
| `docs/drafts/item7_v1/READY_ITEM7_U2_20261201.md` | same | `20887e21e5aa942173211e254ffdaf51ed3c4bfd912b4e2c574a6a4949d6a9e4` |
| `docs/drafts/item7_v1/READY_ITEM7_U3_20261201.md` | same | `aca8199ed092356418cee69100394afbe147a0185e44bdce5139ce340da45ceb` |
| `docs/drafts/item7_v1/READY_ITEM7_U4_20261201.md` | same | `199ceb8304c06d035e4b028a3cfb5223bceadeeef87151c1e0a86bf4617f8b15` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane1.txt` | same | `75a4affe1ca3604c2df1d79d49f071cb9d5725360ad357e20e25ba463f2b1c88` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane2.txt` | same | `4009a4b5ae1d60cc666056e61dec03baa7c0bdd656b6dc9ea22f79beedaf3d68` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane3.txt` | same | `5feb87bcbf92a7aa3c279475524d01911be138286ca5602be1d1ceaf57d54829` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane4.txt` | same | `068fbeaa43ebdde3d2f18437a2c36bfdd8cf86f829a2edc15f15057c0df9a3a1` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_after_accepted.txt` | same | `61d972fc119f4fb9c39313cba75c639f8eab9438d3671f344a36354f016a08b5` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_closed.txt` | same | `213d9f4a5b662f756a0df8ec6b9a1909e31f648e431c797b707e34c75468e30a` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_no_rehash.txt` | same | `00e79654c60c06b933505793cd6c6a8d52e91274a83357ac2b3129cf4dc1290e` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_overwrite.txt` | same | `c3f32876c63a23872cb59df1b9c2086e15c78ddc56177906a07285b9b60561e2` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_chain_check.txt` | same | `2bddff84cf76c172c62fc706d5b0d217046bf93ffc68ecea1ed3b8ac6348cb5e` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_root_check.txt` | same | `ff4713d1c9d405eec230e9d1437eb24888882f1ba4a7b91081340d1e6f3ba520` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_pretty_json.txt` | same | `f0c81ac9178a04985e81e14f2bd4296152f1e90d51321984e725a7f945161f0d` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_stop_takes_journal_lock.txt` | same | `5b4c9c92058038a428bae8f11df72a7a1885d810fac1494d6fab7413eac1b538` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_NONE.txt` | same | `65f18dc05c41273c5207184b940362d1a7db9489aab84fa65fc34bb993810f43` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_active_unchecked.txt` | same | `3335cd1968a26ae8786236b6d755e85ec2750b69e727b9db95c6afee47575771` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_closed_interval.txt` | same | `97e2b8bbec80deb969a139aa0210b7a5489a39d1c5d5a82e3da76b5290b55eea` |
| `docs/drafts/item7_v1/t_blind_evidence/SHA256SUMS_prefix.txt` | same | `cbcd07af7827d6de58c626cd8ac8911bb1194722aa957f1ff793207b301ac364` |
| `.gitignore` | same | `d8b54118ea1dd8254e81f8f8ba0c72dc3598e4d4029a5ddeb5d157edf0bbfa5b` |
| `scripts/diagnostics/e2e_build_run_copy.py` | same | `5b97f8d5f16248d76c6077426363db1a429e9f53936e453592466fba552db170` |
| `scripts/diagnostics/e2e_step2_local.py` | same | `79f74d8355c4055427412fac394a37b46bb4e7c0017dddf5f37daebcf5e4d2ee` |
| `scripts/diagnostics/e2e_step3_harness.py` | same | `d887457d0b0b749883d309f20bf1a8700ac4c95c1ce02cf3e9a99b69e663936e` |
| `scripts/diagnostics/e2e_step5_shim.py` | same | `78a96a5142d15f1b715c7e7d43e76a0093361cb82da30b5d22616a4e287a282e` |
| `scripts/diagnostics/e2e_walk_forward.py` | same | `93f94342360c113e2f9b6de9bc11222649bf8b8ece307fb89a8a59c30ad6e90c` |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | same | `d61d4766ad74d048fc0523fee33e466848dd92e36d189a73f4dec2e79a2fed89` |
| `scripts/walk_forward_gate.py` | same | `8a59fa0374d24c43b5ace6d67cf6692ab8ac85e89b3025c2f205ac1fdf0c0e8f` |
| `selfplay_orchestrator.py` | same | `f8e8057d19bf2520fe782d4dceb699c40c1e5c381e5d628953c833594ec8003d` |
| `tests/attack2_item7/test_gate_core.py` | same | `a666f5b845075533d298192d19a31a941b642b2a2c1babaa8e94f90a311b95bc` |
| `tests/attack2_item7/test_io_apply.py` | same | `70ad5198576d1c4e81d5b761c3b251ed8d54f47f706dfd59faf0d637f95df446` |
| `tests/attack2_item7/test_res_leak.py` | same | `5af6d787595cfddf7539e6ffa86c24438cd7aeb5906275f9aa6e3d743a9f3abc` |
| `tests/fixtures/wf_gate/attack/attack_wf.py` | same | `85ac1430a8c291ef5614fea61baadbdf2df8b9ed2118773f9c6ec03fe0c62189` |
| `tests/fixtures/wf_gate/blind/fake_grader.py` | same | `2f44c0d950ba2bb600faeb0cf136266e0f1821f32920ad981bed011320a0b2d0` |
| `tests/fixtures/wf_gate/blind/fake_wf.py` | same | `90756697c4754b4139c9e63c6d362c37102751b88666e6c11e7c27a57a310bc9` |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_io.py` | same | `0dc31c1f240e33742ed869f04430f1f182337151d4077beefdfc8b2967e363f7` |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_reservation.py` | same | `15de498b42f8f6e5ed0d95e2406a245e024ae4076d23b910f28811e56cdda6eb` |
| `tests/fixtures/wf_gate/blind/selfcheck/selfcheck_plugin.py` | same | `b12659b16859e037c1c43c319e28f953ee01c3e43a838b426577756c2f082545` |
| `tests/fixtures/wf_gate/blind/wfgb_common.py` | same | `eb24cf1282bf3cc23c9c55352301c0f18fd879f07e0db0b3c177c62bf04a9999` |
| `tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt` | same | `43c0ae6e266dbf1ea0db6e4c5a16329d1532fae16c1dd2219414ef24579be2be` |
| `tests/fixtures/wf_gate/u2/cli_with_doubles.py` | same | `91f41e85df26368c2ea11da2b961b0fe86ef647a639c95e8bb794cd32ceaf6be` |
| `tests/fixtures/wf_gate/u2/doubles/gate_reservation.py` | same | `2962ce77b5e5267b920aec3bd1fdb646fa1b086b2b0c0fcb76075095a43cd38c` |
| `tests/fixtures/wf_gate/u2/doubles/search_horizon.py` | same | `56df61e39c9adc136a2cffc098efa60649ed5035aa5438243352b28863607db1` |
| `tests/fixtures/wf_gate/u2/doubles/step2_provenance.py` | same | `58c247cacd78ef77a6957878dc4b290cdc2c25221a6142c98d94823f4e0777df` |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_apply.py` | same | `149e5e387e789d5cb5eb0f62707ffc4155c13d98f62f1954d31395c62db1a8a2` |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_io.py` | same | `2cc2427b5236811d8b5cdee79b149404d80c8bc088352857d3dd7250b96d08ce` |
| `tests/fixtures/wf_gate/u2/fake_wf.py` | same | `542eca3f10a03cfa066226550262f110cb7c0f020d2033d9ebc77f30c3e7d040` |
| `tests/fixtures/wf_gate/u2/harness.py` | CHANGED | `937dfa4d3690aa14f65992835cc0e81c955de5250fe78ab44833d30e5abb0c95` |
| `tests/fixtures/wf_gate/u2/run_mutants.py` | same | `05424cd2d1103a8ccdead2ddff9e91349d2e4f4a8cab2e9a98ad888465bd5187` |
| `tests/fixtures/wf_gate/u2/unit_isolation.py` | same | `c54108b464985569597d6f5df9a617228eff0843044e727e4e72fc80d836bd74` |
| `tests/fixtures/wf_gate/u3/u3_doubles.py` | same | `cd6b073dc73841285c706b9c2794499b539fc1b0cee106f44a3d9860d6459281` |
| `tests/fixtures/wf_gate/u4/u4_fixtures.py` | same | `8265e94922a147d5a6496b5baec69210e06ee461a5646ff3ad94d67aa5e17c45` |
| `tests/test_discovery_boundary.py` | same | `89d6a3325cb5010076970ddb961bffebd0145c46245990c431fee0d2539c43f9` |
| `tests/test_gate_reservation.py` | same | `22a7d0904f949c3e24427d26b1f5c8aeaaeb3f37112f35d62ba8a91b1db3d888` |
| `tests/test_search_horizon.py` | same | `23911f5748de613779537e5724c5d82519cf83d117c1b894dd46901bc647b68a` |
| `tests/test_selfplay_nn.py` | same | `3e0a1d89545dbeb27c1c91d901a8a70d8e5c4bb38ff43caf1a541e9e5237436a` |
| `tests/test_step2_provenance.py` | same | `9666d33beccf442fd00e6ae4fe66cfb28c5e5a6f72d6dec6e3e677fd5515a008` |
| `tests/test_walk_forward_gate_apply.py` | same | `a98f53cad7d9c3e36a18650509a71e6477b31a7e1adb071909bc126e902d3b4a` |
| `tests/test_walk_forward_gate_attack_apply.py` | same | `7c4866bb82ba5c985ce023428641bfae24ea28cc719b87df2ba5941f03d744dc` |
| `tests/test_walk_forward_gate_attack_bar.py` | same | `c436c840ced62ff02af06c450fb4717fe34d1109887e87bb296dc8ad09ac1630` |
| `tests/test_walk_forward_gate_attack_failopen.py` | same | `549c51cabcda8a1218bfa40c7955d5545fe4750f1c33ec0bd0da7fdd6d02cde1` |
| `tests/test_walk_forward_gate_attack_leak.py` | same | `affcd94a7f1ce11f17f6f4073a60ff94a8cd66e212919658643d40cde89d4b2a` |
| `tests/test_walk_forward_gate_attack_res.py` | same | `1e94113348e500f8af7db8c59aa0e6f1ae1f327f1cfd01c86545cdb824a84a7f` |
| `tests/test_walk_forward_gate_attack_stats.py` | same | `66f9b36d16704dd0603d131816731df7a41037d5c31dce213a55a1b45bd6adde` |
| `tests/test_walk_forward_gate_blind.py` | CHANGED | `132dadc0523f05ce9f051adf8c5d7fe45dc41dff3e33dfd02c8583cb28894c88` |
| `tests/test_walk_forward_gate_core.py` | same | `6522927a9bd13e68a51c79feb5f94ae45390c3e8ae195466edd7d3244905f3cd` |
| `tests/test_walk_forward_gate_e2e.py` | CHANGED | `6b9fc39c48e1566be5569b889838d1ff3668a1f89264f2271da95c8fee448233` |
| `tests/test_walk_forward_gate_final3_s105a.py` | NEW | `079a833495d5bc66a60281f3c5d65b08b0a96e0095a7a6998fe5464622d41f68` |
| `tests/test_walk_forward_gate_loop_hook.py` | same | `fcbbafee9656f7df043d97c677b1b751b870d112c02a7718389ce024b973c32b` |
| `tests/test_walk_forward_gate_owner_s104a.py` | same | `b934a1a46490e0ff19641c719aef9624dde44c61c3fe02abf0962ee566b86f59` |
| `tests/test_walk_forward_gate_s99f3.py` | same | `78a1c75a3afef423f9e2a1caebb0b922b23f29c52b57ac9ae029392dc533f470` |
| `tests/test_walk_forward_gate_stats.py` | same | `020e70e0a0b2e5c337b869b2ea2b3e1c81c0b38349e4da230fa99f1c95a12990` |
| `tests/test_why_report_flags.py` | same | `8e9513e9ef9dbe62db22511be617bd93bda62832874af2142d18c1210529195e` |
| `utils/gate_reservation.py` | same | `00ca62c3321c7f3a9c6ffe57cc5c9893cbf6fb289b65895a151ab46f801b6f85` |
| `utils/search_horizon.py` | same | `89ca1243dd2493bea355e446cc844872697d04c7a9af303510e7c54950da46ef` |
| `utils/step1_screen.py` | same | `9116a1edf494607c5019e0a8ccc9d7e4c1d0454fa8c853f449dd853300ad911d` |
| `utils/step2_provenance.py` | same | `0be333441edbc695e328932d35c0fffa0ce4f6a7baa710474812d076df268e91` |
| `window_optimizer.py` | same | `83d1a325c61be4a5f71edbe02d94648b540bee74a248956b507171fb34946e2d` |

## 5. UNVERIFIED and side effects

- **K3 (question 1):** under the committed `block_signflip`, G19's independent recompute does not check the paired
  leg's sign-flip p, or the sign-flip part of the chance leg. The cross-check (`agents/walk_forward_gate.py:1368-1377`)
  compares the paired p only for `per_draw_exact`, and `recompute_exact` (`walk_forward_gate_stats.py:271-280`) is
  binomial only. Whether `block_signflip_p` is right is covered by the stats suite's own tests only. I did not read
  those tests for exactness (UNVERIFIED).
- **K4:** the committed config's `calibration_real_arm_pools` is null. So `--calibrate` under the committed config
  refuses `CALIBRATION_MISSING` before journaling (s99f4 X2-5), and promotion stays refused until the owner names the
  real arms' pools file. The "passes all 8" result above used synthetic pools for that one scenario.
- The backup patch was proven on copies only. How the live script behaves with a real `~/tfm_gate_state` is
  UNVERIFIED: the folder does not exist (`ls` gives "No such file or directory"), and the script was not run.
- Copy 2 of the backup (the snapshot repo's remote) is still UNVERIFIED as the private state-backup repo (s104a §6;
  not opened here).
- **Stray writes outside my folder:** `/tmp/pytest-of-michael/pytest-{0,1,2}/test_g22_control_without_optio{0,current}`.
  These are three empty folders, 40 KB, created at 16:09:56 and 16:31:21-16:31:22, which is during my G self-test
  runs. `test_g22_control_without_option_byte_identical_context` is in `tests/test_walk_forward_gate_loop_hook.py:223`.
  Which process ran it without `--basetemp` is UNVERIFIED; the G self-test is the likely source by the times. They hold
  no file. Per the rules they were not deleted.
- **Process handling.**
  - One suite batch was started by mistake under a 10-minute background cap. I stopped its xargs. The six suites it had
    already started finished on their own, with results recorded. The other 22 jobs were rerun under nohup and
    completed.
  - Three background wait loops were stopped by the tool's cap. They only waited and wrote nothing.
  - The first base W's `timeout` killed only the parent, which left `e2e_step5_shim.py` children running. I found them
    and killed them (`pkill` on the lane path).
- **At the end, nothing started here is running.** Every process was checked by its working directory: none is in
  this folder except this agent itself, and `pgrep` finds no `run.sh`, self-test or pytest process.
- Test runs may have sent Telegram reminders (allowed).

## 6. Proposed TODO row text (for the agent editing `docs/TODO_CONSOLIDATED.md`; not edited here)

> Item 7 Lane 1, owner's 3 answers built (s105a, 2026-12-05). Report `docs/drafts/item7_v1/READY_ITEM7_FINAL3_20261205.md`. 3q-1: committed pass_test = block_signflip; at the committed geometry (8 blocks), 20,000 replicates and seed 20261201 it passes all 8 required scenarios (max upper95 0.00344), while per_draw_exact still fails 2 (0.00574, 0.00525) and stays selectable. 3q-2: under journal_verdict_shape continue_only_masked the TRY_ENDED line carries no skipped_draws (default shape and gate_result.json keep it). 3q-3: R1 backup patch rewritten to keep ~/tfm_gate_state except tries/ results (keeps declaration.json, arms_file.json); waiting for the owner to apply it. Mutants 15/15 killed; W 108/108 and G 83/83 on both base and after trees. Open: no independent recompute for the block_signflip p (U2 open point 5); real-arm pools must be named before calibration can run under the committed config.

## 7. Questions for the owner

1. **Independent recompute for `block_signflip` (K3).** The committed test's deciding p-value has no second,
   independent computation. `per_draw_exact` had one.
   - My recommendation is to add one, in exact integer arithmetic, and refuse the try if the two disagree, as the gate
     already does for the binomial legs. At 8 blocks that means counting over the 2^8 sign flips of the per-block
     integer differences.
   - Build it now, or leave it recorded?
2. **Masked shape with `verdict_release: full`.** Built as the ruling reads: under `continue_only_masked` the journal
   never carries the counter. Under `full` release the four-valued verdict is in the journal anyway, so the counter
   would tell the chooser nothing new there. Keep it out in that case too (as built), or put it back for `full`?
3. **Backup keep-list.** The patch keeps `declaration.json` and `arms_file.json` from each try folder. Both are inputs
   written before any child runs. It withholds everything else there, and records the withheld results as one manifest
   line with no names, sizes or count. Is keeping those two inputs what you want, or should the whole `tries/` folder be
   withheld?
