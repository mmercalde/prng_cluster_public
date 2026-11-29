# READY — flags-gate fix for the Step 0 repair (2026-11-28)

Team Alpha task agent. Test fix only. Nothing committed, pushed or launched. No GPU, no ssh, no relay.

## Prior record

**Searches run** (from the worktree root, on the tree at fcd2aeb + the Step 0 set; `/bin/grep` so `.json` is not skipped):

```
/bin/grep -rln -i "test_argv_builders_unchanged\|why_report_flags.*step 0\|flagsgate" \
  docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* \
  docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/
/bin/grep -rn -i "why_report_flags\|argv_builders" docs/drafts/step0_repair_v1/ docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
grep -n -i -A6 "finding 2" /home/michael/distributed_prng_analysis/docs/exchange/from_beta/X-STEP0-TRSE-REPAIR_R2_BETA_REVIEW.md   (read only)
ls /home/michael/tfm_worktrees/sub/20261128-174725-s13a_w2gatefix/docs/drafts/step0_repair_v1/
```

**Documents found**

- `docs/drafts/unit_w/READY_W2_20261127.md:397,413,540,580,705`: the W2 one-line allowance in this same test (lead decision 4(a)(i)).
- `docs/drafts/unit_w/READY_W3_20261127.md:83`: the W3 allowance in this same test.
- `docs/drafts/loop_v1/READY_BENCHING_PACKAGE_20261126.md:149`: where the gate came from (run_step the same as 933a4a0).
- `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt` (main tree, read only; the worktree has no copy): the owner says build the Step 0 design, then Beta reviews it.
- `docs/exchange/from_beta/X-STEP0-TRSE-REPAIR_R2_BETA_REVIEW.md:55` (main tree, read only), Finding 2: "Resolve the effective Step 0 input, output and analysis parameters once for freshness and dispatch." The run_step blocks this gate now allows are the answer to that finding.
- `.../s13a_w2gatefix/docs/drafts/step0_repair_v1/READY_W2GATE_FIX_20261128.md`: the first gate fix (tests/test_why_report_auto.py). It is copied in here and not changed.
- The searches found no record in TODO, BACKLOG or LEADS of this test failing.

**Labels**

- That the gate fails on the Step 0 set: ALREADY RECORDED in the task brief (proof logs `/home/michael/tfm_worktrees/_proof/s0v1_A_logs/A_why_report_flags.log`, `A_why_flags_mutants.log`). No repo document records it.
- The allowance: NEW. It is a test change only. It follows the W2 and W3 pattern above and changes no ruling.

**Not searched:** the host, ser8 archives, the private repository, project files outside the repository.

## Setup

- Worktree at main `fcd2aeb`. Every file in `/home/michael/tfm_worktrees/_land_step0_v2/FILES.txt` (47) was copied in, and `cmp` found every one byte-identical. `tests/test_why_report_auto.py` was copied from `.../20261128-174725-s13a_w2gatefix` and is also byte-identical.
- To test fcd2aeb alone: `git clone --shared` of the repo into `/mnt/scratch/tfm_worktrees/_tmp_s13b/base_fcd2aeb` at `fcd2aeb`, plus the fixed test (`cmp` says it is the same file).
- For the mutants: a second clone, `.../_tmp_s13b/s0_clone`, at fcd2aeb plus the Step 0 set and both tests. The mutants edit only that clone.
- TMPDIR and basetemp were both under `/mnt/scratch/tfm_worktrees/_tmp_s13b`, outside the worktree. No `.py` file was left under `data/`.

## The cause

`agents/watcher_agent.py` run_step gains three blocks: Step 0 resolved once (`:2116-2136`), Step 0 freshness by context identity (`:2144-2147`), and Step 0 dispatching that one result (`:2237-2242`). Before the fix, `tests/test_why_report_flags.py` allowed only the W3 block and the W2 line, so it failed at `:410`. When CODE_ROOT is the worktree, the whole-file count (`assert len(rest) == 9`) would also have failed. The Step 0 set adds 167 lines (1 + 135 + 21 + 4 + 6 in the `git diff -U0 fcd2aeb` hunks).

## The fix (tests/test_why_report_flags.py only)

- `:375-449`: the allowance is keyed on `S0_MARK`, the comment line `# [Step 0 fix pass 3, Beta R2 findings 2 and 3] Step 0's dataset, output and params`. Each of the three blocks is held word for word, as a (repair text, base text) pair.
- `:487-489`: when the mark is in run_step, each block must appear exactly once and word for word, or the test fails with "Step 0 block not word for word". Each block is put back to its base text. After that, every other line of run_step must still equal base (`assert new == base`).
- `:512-520`: the whole-file count. If the mark is among the added lines, the Step 0 lines are taken out of the count, and each one must actually be there. They are the constant `STEP0_IDENTITY_PARAM_KEYS`, the source of `Step0InvocationError`, `resolve_step0_invocation` and `check_step0_context_identity`, 9 blank lines, and the added lines of the three blocks. The 9 original lines are still required, and the total must still add up.
- Limit: the three new module-level objects are matched with `inspect.getsource`, so this gate accepts any text inside them. They are new code, not the argv builder, and `tests/test_step0_trse_repair.py` covers their behaviour. The 9 blank lines can stand in for any blank lines.

Diff (`docs/drafts/step0_repair_v1/flagsgate_test_diff.patch.txt`, against fcd2aeb):

```diff
@@ -372,6 +372,83 @@ W2_RUN_STEP_LINE = ...
+# [Step 0 repair 2026-11-28; owner ruling logs/e2e_session/OWNER_RULING_step0_build_20261128.txt; Beta
+# X-STEP0-TRSE-REPAIR R2 Finding 2] the Step 0 repair resolves Step 0's input, output and params ONCE in
+# run_step, for the freshness check and the dispatch both. Its run_step change is these three blocks,
+# word for word, keyed on S0_MARK; (repair text, base text). Any other edit to run_step still fails.
+S0_MARK = "        # [Step 0 fix pass 3, Beta R2 findings 2 and 3] Step 0's dataset, output and params\n"
+S0_RUN_STEP_BLOCKS = ( ...three (repair, base) pairs, word for word; see the patch file... )
+S0_MODULE_LINE = 'STEP0_IDENTITY_PARAM_KEYS = ("k_clusters", "recommended_window_size")'
+S0_MODULE_OBJECTS = ("Step0InvocationError", "resolve_step0_invocation", "check_step0_context_identity")
+S0_MODULE_BLANKS = 9
+def _s0_run_step_undo(new): ...      # count == 1 per block, else fail; replace with base text
+def _s0_added_lines(W): ...          # the '+' lines the repair adds against BASE_REV
@@ -407,6 +484,9 @@ def test_argv_builders_unchanged(W, W_base):
             new.remove(W2_RUN_STEP_LINE)
+        if name == "run_step" and S0_MARK in new:
+            # [Step 0 repair 2026-11-28] its three run_step blocks, word for word, back to base text
+            new = _s0_run_step_undo(new)
         assert new == base, name
@@ -429,9 +509,15 @@
+        s0_on = ("+" + S0_MARK.rstrip("\n")) in added   # [Step 0 repair 2026-11-28] its own lines, all of them
+        s0_plus = _s0_added_lines(W) if s0_on else []
+        for l in s0_plus:
+            assert l in rest, ("Step 0 repair line not added as recorded", l)
+            rest.remove(l)
         assert len(rest) == 9, rest
-        assert len(added) in ((9 + len(w2) - w2_replaced + len(w3_plus),) if w3_on else (9, 9 + len(w2))), added
+        assert len(added) - len(s0_plus) in ((9 + len(w2) - w2_replaced + len(w3_plus),) if w3_on
+                                             else (9, 9 + len(w2))), added
```

The full diff is in the patch file.

## Results

| Run | fcd2aeb alone | fcd2aeb + Step 0 set |
|---|---|---|
| `pytest -q tests/test_why_report_flags.py` (whole file) | 32 passed, rc=0 | 32 passed, rc=0 |
| `tests/why_flags_mutants.py` | unmutated PASS, 25/25 ok, rc=0 | unmutated PASS, 25/25 ok, rc=0 |
| argv mutants (`flagsgate_argv_mutants.py.txt`, one edit per mutant to `agents/watcher_agent.py`, `test_argv_builders_unchanged`) | clean PASS; the 6 argv/retry mutants KILLED; the 8 Step 0 anchors N/A (not in that tree); 15/15 ok | clean PASS; all 14 KILLED; 15/15 ok |

The 14 mutants on the Step 0 set, all KILLED:

- Inside the blocks: the manifest index, the P0.5 error text, the Step 0 condition in the freshness call, an extra param in Step 0's final_params, and `if True:` in place of `if _step0_inv is not None:`. Each fails with "Step 0 block not word for word".
- Outside the blocks: a new line after the dispatch block, and the Step 0 mark dropped. Each fails with `AssertionError: run_step`.
- The argv builder: `cmd.extend`, the bool flag, the positional arg, the interpreter, and the None/empty skip. Each fails with `AssertionError: run_step`.
- `_build_retry_params`: dropout changed. Fails with `AssertionError: _build_retry_params`.
- A new module-level line: fails the 9-line count.

Logs are not re-run here: `flagsgate_argv_mutants_fcd2aeb_plus_step0.txt` and `flagsgate_argv_mutants_fcd2aeb_alone.txt`.

The before-fix failure on the Step 0 set is the proof log `A_why_report_flags.log` (`:410 AssertionError: run_step`, 1 failed, 31 passed). This session did not rerun the unfixed test.

## sha256

```
d92303d4d7d71aae5adad3c44c735d9cfeb01781993b8be379701fcadbed33c9  tests/test_why_report_flags.py
3d5302e1feb9da871ebcd6552c1e5c87055e35734b1bb8fb30ea489da3e43afa  docs/drafts/step0_repair_v1/flagsgate_test_diff.patch.txt
bdb9bf0414533215ec28c3607998b8fcb675540b3da6c3f2a3ef3b44a605d9f7  docs/drafts/step0_repair_v1/flagsgate_argv_mutants.py.txt
354262d490df76c6614f774046ea2f3802d6b67d905b45dd6038c6adc4652cc0  docs/drafts/step0_repair_v1/flagsgate_argv_mutants_fcd2aeb_plus_step0.txt
0a9355bbb8f3a06fbd6f2327810e757d98916671513b0c70e8bd76092399984a  docs/drafts/step0_repair_v1/flagsgate_argv_mutants_fcd2aeb_alone.txt
492edc7283ea972de5f44f7e8163cecad55e4b1d7aa8baaf91ae3457b683fbec  docs/drafts/step0_repair_v1/flagsgate_full_flags_fcd2aeb_plus_step0.log.txt
a7335b3feae5a4b72c3b39282516f6902b55d6c4b857bc2e1b2847adc3c1b321  docs/drafts/step0_repair_v1/flagsgate_full_flags_fcd2aeb_alone.log.txt
38a0c585b72b62c95c0b33d6b4ffe3a9c9456f8e9e4680a46245a62eab52e1d9  docs/drafts/step0_repair_v1/flagsgate_why_flags_mutants_fcd2aeb_plus_step0.log.txt
38a0c585b72b62c95c0b33d6b4ffe3a9c9456f8e9e4680a46245a62eab52e1d9  docs/drafts/step0_repair_v1/flagsgate_why_flags_mutants_fcd2aeb_alone.log.txt
```

The two `why_flags_mutants` logs hash the same because the runner prints no paths and both runs gave the same result.

## For the land set

Add `tests/test_why_report_flags.py` (sha above) to the Step 0 FILES list, next to `tests/test_why_report_auto.py`. Nothing else changed: `git diff fcd2aeb --stat` shows only the 47 copied-in files, the copied auto test, and this test.
