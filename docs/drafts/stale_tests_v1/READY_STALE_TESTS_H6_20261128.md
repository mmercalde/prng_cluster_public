# READY: stale-suite fixes, fix pass H6 (Beta X-SELFPLAY-NN R3 Q4 and Finding 1)

Date 2026-11-28. Team Alpha task agent, item 3 lane 1, fix pass H6. Worktree
`/home/michael/tfm_worktrees/sub/20261128-083048-s3x_h6stale` on main `33f21ea`, with landing set v5
copied in byte for byte. All six sha256 prefixes from the brief matched before any edit. CPU only
(`CUDA_VISIBLE_DEVICES=""`). Nothing committed, nothing pushed, no pipeline, no WATCHER, no relay.

## Prior record

1. Searches run:
   - `/bin/grep -rlE "import_module\(name|is-ancestor 2b03fe8|W1 \(689bc2b|X-SELFPLAY-NN_R3"` over
     `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
     docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/` in this worktree.
     One hit: `docs/drafts/stale_tests_v1/READY_STALE_TESTS_20261127.md`, and that hit is my own H6 correction.
   - Read directly: `/home/michael/distributed_prng_analysis/docs/exchange/from_beta/X-SELFPLAY-NN_R3_BETA_REVIEW.md`
     (Findings 1, Q4), the owner ruling
     `/home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_item3_no_beta_r4_20261128.txt`, and
     `git show 689bc2b` (W1).
   - Neither file is in this worktree; both are in the main tree only.
2. Found: the R3 review raises all three items (Finding 1; Q4 bullets 2 and 3). The owner ruled one fix pass with
   no Beta R4 ("fix all of that in one pass, then repeat the fresh-copy proof- do NOT pass beta again.").
3. Labels: (1) LL-8 keyword import, (2) registry W3 form by ancestry, (3) W1 attribution. All three are
   ALREADY RECORDED (R3 Q4 and Finding 1) and fixed here under the owner ruling. None CHANGES A RULING.
4. Not searched: the host, ser8 archives, the private repository, and project files not in the repository.

## Change 1: LL-8 in-process loader matcher (R3 Q4 bullet 2)

File `tests/test_ll8_attribution_cycle.py`.
- `:1031-1056` new `AC_LOADERS` and `AC_LOADER_PROBES`. Each loader is listed with the parameter that names the
  module or file:
  - module-name loaders `import_module(name)`, `__import__(name)`, `run_module(mod_name)`;
  - path loaders `run_path(path_name)`, `spec_from_file_location(name, location)`,
    `SourceFileLoader(fullname, path)`, `load_source(name, pathname)`.
- `:1059-1098` `ac_imports()`. The call check now reads the named parameters both positionally and by keyword.
  A literal may be a constant, an f-string with no fields, or constants joined by `+` (`lit()` at `:1073`). The
  docstring states the supported limit: a name built at run time is not seen by the matcher. The `git grep` path
  check still catches any such file unless it is one of the two W1 files.
- `:966-967` negative control. All 13 probes in `AC_LOADER_PROBES` are added in turn to the runner's text, and each
  one must be caught. The probes include `importlib.import_module(name="attribution_cycle")` and the keyword form
  with `package=`. `:978-985` the gate fails if any probe is missed; the detail line prints `caught n/13 missed [...]`.
- The W1 allowance is not widened. It is the same two paths (`:952`). Naming the file is still allowed there, and
  loading it in-process is not. A subprocess argv that names the path is still clean.
- Probe run (`logs/h6stale/ll8_matcher_probes.log`): v5 caught 2 of 13 (`import_module_pos`, `dunder_import_pos`),
  and `import_module_kw` was False, which reproduces Beta. H6 caught 13 of 13. Both W1 files as they stand are
  False under v5 and H6. Clean controls stay False under H6: `import_module(name="test_ll8_attribution_cycle")`, a
  subprocess argv naming the script, and a plain string.

## Change 2: registry W3 form chosen by ancestry (R3 Q4 bullet 3)

File `tests/test_registry_ll_register.py`.
- `:283-312` pins `PART3_COMMIT` (`E2E_PART3_COMMIT`, default `3216bc4`, registry repair part 3) and `W3_COMMIT`
  (`E2E_W3_COMMIT`, default `2b03fe8`). They are used as follows:
  - `_descends()` (`:292`) runs `git merge-base --is-ancestor`. Any return code other than 0 or 1 fails the gate,
    so an unresolved pin fails closed.
  - `_check_head_manifest()` (`:301`) builds the expected bytes from the owner output plus the W3 additions when
    the code commit descends from W3. The expected bytes never depend on the bytes under test.
- `:412-439` in `test_ll_argv_behaviour`:
  - The check is now required when the code commit descends from part 3. Before, it ran only if HEAD declared an
    LL key, so it also read the bytes under test. The old key test stays as an alternative trigger, which keeps the
    earlier behaviour for a pre-part-3 commit.
  - A W3 descendant must carry both keys.
  - A built-in negative control runs on every W3-descendant run and writes no file. It checks three copies of the
    real bytes: `binding_run_id` removed, `binding_run_started_at` removed, and both removed. Each must fail.
- `:34-37` the docstring lists the two new env pins.
- Pre-W3 fixture case kept: `E2E_CODE_COMMIT=3216bc4 ... --only test_ll_argv_behaviour` gives
  `PASS test_ll_argv_behaviour` / `1/1 passed in 0.7s; ... code=3216bc4` (`logs/h6stale/registry_pre_w3_3216bc4.log`).
- External control by run, in-process, `show()` wrapped for HEAD `reinforcement.json`
  (`logs/h6stale/registry_external_controls.log`):

  | file | current bytes | one key removed | both keys removed |
  | --- | --- | --- | --- |
  | v5 (`732089abd6aa`) | PASS | FAIL | **PASS** (Beta's finding reproduced) |
  | H6 (`5fedc208329b`) | PASS | FAIL | FAIL |

## Change 3: W1 attribution (R3 Finding 1)

- Gate comment `tests/test_ll8_attribution_cycle.py:948-952`: it now says W1 (`689bc2b`, Unit W part 1), cites
  `689bc2b:scripts/diagnostics/why_report_runner.py:32-35,:82` and `689bc2b:tests/test_why_report_runner.py:366,:530`,
  and renames the tuple `w3_allowed` to `w1_allowed`. I checked by `git show 689bc2b:...`: the runner's lines 32-35
  name `scripts/diagnostics/attribution_cycle.py` as a CHILD process, and line 82 sets
  `LL8 = REPO / "scripts" / "diagnostics" / "attribution_cycle.py"`.
- `docs/drafts/stale_tests_v1/READY_STALE_TESTS_20261127.md`:
  - `:1-7` new title and a correction note. LL-8 is from W1; W03 and the binding keys are from W3.
  - Inline `corrected H6` markers at `:25`, `:38-39`, `:67`.
  - The rest is kept as the 2026-11-27 record.

## Result lines (one run of each suite)

- Registry: `9/9 passed in 1.7s; ... code=HEAD`, with
  `A-LL-ARGV agent_manifests/reinforcement.json: HEAD descends from W3 2b03fe8; current bytes pass; controls caught
  ['both_removed', 'one_removed_run_id', 'one_removed_started_at']` (`logs/h6stale/registry_HEAD.log`).
- LL-8: `LL-8 self-test: 30/30 gates, 23/23 mutants killed, 293.0 s, RSS 609 MB (largest child 618 MB) -> PASS`,
  rc=0. It includes `[PASS] LL8.nothing_imports_attribution_cycle ... loader forms caught 13/13 missed [], as-is
  clean True` (`logs/h6stale/ll8.log`).
- The first LL-8 run was 29/30, rc=1, and the failure was my own placement error, not variance. The only red gate
  was `LL8.no_write_outside_out: ['data: data/h6stale/ll8.log changed']`, because I put the console log under
  `data/`. The target gate passed in that run too (`logs/h6stale/ll8_run1_logplacement.log`). The rerun logged to
  `logs/h6stale/`.
- ch14 wave 2 mutants: `36/36 killed in 33.0s (jobs=2)`, rc=0 (`logs/h6stale/ch14_wave2_mutants.log`). That file is
  unchanged from v5 (cmp equal).

## Scope checks

- Only the three named files were edited. These are cmp-equal to v5: `selfplay_orchestrator.py`,
  `modules/learning_telemetry.py`, `tests/test_selfplay_nn.py`, `train_single_trial.py` and
  `tests/ch14_wave2_mutants.py`.
- No production code changed, so the trees-only default is untouched by this lane.
- `git diff --quiet -- agents/watcher_agent.py agent_manifests watcher_policies.json miner` gives rc 0.
- The suites copy .py files into their output folders. I deleted those under `data/h6stale/`, and
  `find data -name "*.py" | wc -l` now gives 0.

## sha256

```
344c7afc06028af87274681b91c20f9f7ad2109ced9ce49b83a1a10a99de013a  tests/test_ll8_attribution_cycle.py
5fedc208329b0ba37893738b6e7bd5261dc485fd1ca63f2de82778ce33521173  tests/test_registry_ll_register.py
4d8fcddffe6458e550b6625d0f9074de68990bb1797fcbd683d1f199761722ba  docs/drafts/stale_tests_v1/READY_STALE_TESTS_20261127.md
ec269aefa8f09b3047e975d73255757b217618601bd13c4566345e2f9d403b24  logs/h6stale/ll8.log
84b1ba02bdad61a5c30717e75c3c2882b3904b359f599653ac249b84dd0f052d  logs/h6stale/ll8_run1_logplacement.log
e868d8e49933a30ac1aaa7e4ade2dbc016d130fb07098297759579f0a3a4f9ac  logs/h6stale/ll8_matcher_probes.log
2dda51c53d46ca354c009e365013532ccc3ea266d20b8a38ca833e969e97afee  logs/h6stale/registry_HEAD.log
4f7e17bfd8b600b96ebb4ee5734e4ca35216b8f8857bb134350bd88241008ffb  logs/h6stale/registry_pre_w3_3216bc4.log
f2496b49f2cae618fda422a6ffe58763757715809f4ded21218443705107116c  logs/h6stale/registry_external_controls.log
d68046d3e30efd3d49ab2f75c2590639bc3197511505e70311c9e29e5e1acfc9  logs/h6stale/ch14_wave2_mutants.log
```

## Limits

- The matcher sees literal names only (stated in `ac_imports`). A name computed at run time inside one of the two
  W1 files is not caught by any check here. In any other file the `git grep` path check still catches it.
- The registry ancestry check needs the pinned commits in the clone. A shallow clone without `2b03fe8` fails
  closed; it does not pass.
- No attack agent has reviewed these edits. The owner ruled no Beta R4. The lead's fresh-copy proof runs the full
  list.
- Pool hit rate is not touched or measured.
