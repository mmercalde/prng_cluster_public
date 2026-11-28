# READY: three stale tests repaired after Unit W (LL-8 after W1 689bc2b; W03 and A-LL-ARGV after W3 2b03fe8)

> **Corrected in fix pass H6, 2026-11-28** (Beta X-SELFPLAY-NN R3 Finding 1 and Q4). The LL-8 mismatch came from W1
> (`689bc2b`), not W3: `689bc2b:scripts/diagnostics/why_report_runner.py:32-35,82` and
> `689bc2b:tests/test_why_report_runner.py:366,530` already named LL-8. W3 is the source of the W03 anchor change and
> the two binding keys only. Fix 1 and Fix 3 part 2 below were also changed in H6; see
> `docs/drafts/stale_tests_v1/READY_STALE_TESTS_H6_20261128.md`. The text below is otherwise the 2026-11-27 record.

Date: 2026-11-27 (runs ended just after midnight, 2026-11-28). Team Alpha task agent. Worktree on main `33f21ea`.
CPU only (`CUDA_VISIBLE_DEVICES=""`). Nothing committed, nothing pushed, no pipeline, no WATCHER, no relay.
Only three test files changed (`git status --short`: the three `M` lines plus untracked `data/`).

## Prior record

1. Searches run:
   - `/bin/grep -rlE "nothing_imports_attribution_cycle|W03_cd07_stale_counts_toward_skip|A-LL-ARGV"` over
     `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
     docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` in this worktree. One hit:
     `docs/exchange/to_beta/X-REGISTRY-REPAIR_R2_ALPHA_CLOSING_NOTE.md:37,40`.
   - The brief's sources, read directly: Beta Q5
     (`/home/michael/distributed_prng_analysis/docs/exchange/from_beta/X-SELFPLAY-NN_R2_BETA_REVIEW.md:63-65`), the W3
     closing note (`docs/exchange/to_beta/X-W3-BINDING_R2_ALPHA_CLOSING_NOTE.md`), the owner patch
     (`docs/drafts/unit_w/W3_OWNER_LAND.patch`, quoted in `docs/drafts/unit_w/READY_W3_20261127.md:98,120-121`).
2. What I found:
   - Beta Q5 names all three failures as baseline failures from W3 (corrected H6: LL-8's is from W1, `689bc2b`) and asks for a repair "under the separate item" that
     keeps the behavioural assertions (`X-SELFPLAY-NN_R2_BETA_REVIEW.md:65`).
   - A-LL-ARGV was set up by the registry repair (`X-REGISTRY-REPAIR_R2_ALPHA_CLOSING_NOTE.md:40`). One of its checks is
     that HEAD's manifests equal the owner command output byte for byte.
3. Labels: fixes (1), (2) and (3) are the repair that Q5 asks for, so all three are ALREADY RECORDED (Q5:65). None of
   them CHANGES A RULING.
4. Not searched: the host, ser8 archives, the private repository, and project files that are not in the repository.

## Fix 1: tests/test_ll8_attribution_cycle.py, gate LL8.nothing_imports_attribution_cycle

- Change at `tests/test_ll8_attribution_cycle.py:948-952`. A tuple `w3_allowed` holds exactly
  `scripts/diagnostics/why_report_runner.py` and `tests/test_why_report_runner.py`. These are removed from the tracked
  `git grep` hits by exact path, next to the two files that were already allowed. A comment gives the reason and the
  W3 commit (corrected H6: the commit is W1 `689bc2b`; the tuple is now `w1_allowed`).
- Why: W1 (corrected H6; this said W3) runs LL-8 on purpose as a child process (`scripts/diagnostics/why_report_runner.py:33-35`, `:92`), and the
  runner's test names it (Beta Q5 cites `tests/test_why_report_runner.py:366,530`).
- Unchanged: any other tracked .py that names it still fails, the untracked check is unchanged, and the Step 6 import
  probe is unchanged.

## Fix 2: tests/ch14_wave2_mutants.py, mutant W03_cd07_stale_counts_toward_skip

- Change at `tests/ch14_wave2_mutants.py:37-43`. The new anchor is the three lines
  `action, _w3_overridden = 'PROCEED_WITH_NOTE', True` / `if action == 'grade':` / `return None`
  (`training_health_check.py:1013-1015`). They are adjacent in today's code and appear exactly once (the runner
  enforces count == 1 at `tests/ch14_wave1_mutants.py:157-159`).
- The mutant: `if {HIT} or action == 'grade':`. This is the same break as before. The marker fires and
  `_stale_result` returns None, so a stale report is graded. Same test node, same credit tag `CD07_STALE`.
- Why: W3 put the strict override (`training_health_check.py:1010-1013`) between the settings read and the `if`. The
  old two-line anchor at 14815a7 (`training_health_check.py:953-954` there) no longer matched.
- Proof that the mutant is applied, runs and is killed: `KILLED  W03_cd07_stale_counts_toward_skip  rc=1 hits=1
  tag=True 0.9s` (`data/stale_tests_v1/w2_mutants.log`). "Applied": the build step raises if the anchor count is not
  1. "Runs": hits=1. "Killed": rc=1 with the credited tag.

## Fix 3: tests/test_registry_ll_register.py, gate A-LL-ARGV

- Change, part 1: a constant `W3_MANIFEST_ADDITIONS` at `tests/test_registry_ll_register.py:271-281`. It holds the
  owner patch's hunk 1 for `agent_manifests/reinforcement.json` as one exact text replacement:
  `"allow_target_columns_as_features": false` gains a comma, then `"binding_run_id": null` and
  `"binding_run_started_at": null` follow. Sources: `docs/drafts/unit_w/W3_OWNER_LAND.patch` and
  `READY_W3_20261127.md:98,120-121`. The closing note says that patch landed unchanged
  (`X-W3-BINDING_R2_ALPHA_CLOSING_NOTE.md:9`). The result matches `git show 2b03fe8 -- agent_manifests/` and
  `agent_manifests/reinforcement.json:184-189`.
- Change, part 2, at `:386-393` (replaced in H6: Beta R3 Q4 showed a manifest missing both keys passed; the W3 form is
  now chosen by `git merge-base --is-ancestor 2b03fe8`, not by the keys present). When HEAD declares both binding keys, the expected text is the owner command output
  with that replacement applied. The anchor must appear exactly once, or the gate fails. Then the byte-for-byte
  comparison with HEAD runs as before.
- Kept: the fragment check, the default-argv check and the reach checks are untouched. Any other drift still fails
  the byte comparison.

## Result lines (one run of each suite)

- Registry: `14 passed, 4 warnings in 2.22s` (`data/stale_tests_v1/registry.log`).
- Wave 2 mutants: `36/36 killed in 35.8s (jobs=2)`, `rc=0` (`data/stale_tests_v1/w2_mutants.log`, out
  `data/stale_tests_v1/w2_mutants/`).
- LL-8: `LL-8 self-test: 30/30 gates, 23/23 mutants killed, 523.3 s, RSS 654 MB (largest child 646 MB) -> PASS`,
  `rc=0`, with `[PASS] LL8.nothing_imports_attribution_cycle tracked .py naming it: []; ... Step 6 import probe: []`
  (`docs/drafts/stale_tests_v1/ll8_run2.log`, out `data/stale_tests_v1/ll8_run2`).
- LL-8 needed a second run, and I caused the first failure. Run 1 got 29/30, `rc=1`. The one red gate was
  `LL8.no_write_outside_out`, which named `data/stale_tests_v1/ll8.log changed` and `neg_registry.log new`. I had put the
  console log under `data/` and written the registry negative log there while the run was going. The target gate
  passed in run 1 too. Run 2 wrote its log under `docs/drafts/`, and nothing else ran at the same time. Run 1 log:
  `docs/drafts/stale_tests_v1/ll8_run1_selfinflicted.log`.

## Negative checks

- Registry (`data/stale_tests_v1/neg_registry.log`): in-process, `show()` was wrapped so that HEAD's
  `reinforcement.json` gets one extra key, `extra_drift_key`, after the W3 keys. Control:
  `control (HEAD as is): PASSED`. Negative: `negative (HEAD manifest + extra_drift_key): FAILED: [A-LL-ARGV]
  agent_manifests/reinforcement.json at HEAD declares the keys but differs from the owner command's output plus the
  W3 (2b03fe8) additions`.
- LL-8: a scratch clone of 33f21ea under `data/stale_tests_v1/neg_clone` (deleted afterwards), with the fixed test
  copied in, run with `--only LL8.baseline_precondition,LL8.nothing_imports_attribution_cycle --no-mutants`.
  - Control: `3/3 gates ... -> PASS` (`docs/drafts/stale_tests_v1/neg_ll8_control.log`).
  - Negative: I added `scripts/neg_extra_caller.py`, which calls `scripts/diagnostics/attribution_cycle.py`, and ran
    `git add` on it in the clone. Result: `[FAIL] LL8.nothing_imports_attribution_cycle tracked .py naming it:
    ['scripts/neg_extra_caller.py']`, `2/3 gates -> FAIL`, rc=1 (`docs/drafts/stale_tests_v1/neg_ll8_extra_file.log`).

## Cleanup

The LL-8 and mutant suites copy or symlink .py files into their output folders. I deleted 20764 such files and links
under `data/stale_tests_v1/`. `find data -name "*.py"` now gives 0. No tracked or production file changed.

## sha256

```
79b7d07b1c5963d98c635a34099f639455b7790f57f474d4b5e45d10cb3392e5  tests/test_ll8_attribution_cycle.py
087cf3c143cda45b3a95b205e2a9483b50b6dae0286ec93105df801d00ca9e4d  tests/ch14_wave2_mutants.py
732089abd6aaf2f69e93f3c25bc41508174cc0369f7988b1e8709081120aeda5  tests/test_registry_ll_register.py
```

## Limits

- Only the three suites were run, plus test_registry_repair. The full list is for the lead's fresh-copy proof.
- No attack agent has reviewed these edits, and there has been no Beta round.
- Pool hit rate is not touched or measured.
