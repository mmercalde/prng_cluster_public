# FIX s241a: the B109 lines are registered in `tests/test_why_report_flags.py` (2026-12-11)

**Result: the red test from the B109 proof is green again.** One file changed, `tests/test_why_report_flags.py`. The four package files keep the bytes Team Beta reviewed.

**This edit is outside the bytes Beta reviewed.** Beta has not seen it.

Nothing here measures hit rate.

## Prior record

**Searches:** `/bin/grep -rlE "test_argv_builders_unchanged|test_why_report_flags|why_flags_mutants"` over `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/PROJECT_FILE_CATALOG.md`, `docs/exchange`, `docs/drafts`; `/bin/grep -rln "B109" docs --include=*.md`; `git log` of the test file. Most hits are old suite lists and were read as matching lines only.

| Item | Label |
|---|---|
| The test goes red with B109 | ALREADY RECORDED: `PROOF_s234a.md`, D1 |
| Registering a WATCHER patch in this test | ALREADY RECORDED practice: `docs/drafts/item7_v1/READY_ITEM7_PORT_20261204.md:212`; commits `ccb1d75` (s109b), `c265d3c` (item 7 U3), `2b71e40` (WATCHER V2) |
| The B109 registration | NEW |

**Not searched:** the host, ser8, the private repository, project files outside the repository.

## What changed

| File | sha256 before | sha256 after |
|---|---|---|
| `tests/test_why_report_flags.py` | `3f73df2b0f8d87690174eaadb77e049f074469fe731534e54b771f8881eef89b` | `0364c5a3723bac4ae1c94ee3af19b1231203f0b7c6e0c29856d3f2302ff208d6` |

- It follows the s109b way: the allowed lines are read from the patch file, and the patch is undone before the older undos run.
- The patch file is `watcher_agent_s216a.diff` in this folder. **It must land with the package**, or the test is red.
- The allowed lines are exactly the 794 lines B109 adds. Measured: the diff of `agents/watcher_agent.py` against the test's base commit grows by those 794 lines and no others. Undoing the patch gives main's file back, the whole file, byte for byte.
- It is stricter than the s109b entry in three ways: the patch file is named by its sha256, each changed block must be found exactly once and whole, and every B109 line must be present.
- `_s109b_hunks` now shares its parsing code with B109 through `_patch_hunks`. The parsing itself is unchanged.

## What B109 does to the command builders (by reading, and by comparing each method with main)

- `run_step` (`agents/watcher_agent.py:2491-3160`): one added line, `:2950`, `self._step1_search_id = _s1_rec.search_id`. No line removed.
- The command is built at `:2997-3074` and logged at `:3109`. Both are unchanged. Nothing in `run_step` reads the new value.
- `_build_retry_params` (`:3309`), `_get_max_training_retries` (`:3596`) and `_run_step_streaming` (`:3688`): identical to main.
- Outside the builders, `run_pipeline` changes how `run_step` is called (`:4346-4347`): with the loop-back switch on, Step 1 may first settle an unfinished window instead of running. With the switch off, as shipped, the call has the same arguments as before. This test does not guard the switch-on path.

## Results

| Run | Result |
|---|---|
| Old test, plain main `345da3d` | 32 passed |
| Old test, package | 31 passed, 1 failed: `test_argv_builders_unchanged`, `StopIteration` at `:541` |
| New test, package | 32 passed |
| New version of `test_argv_builders_unchanged`, plain main without the package | passed |
| `tests/why_flags_mutants.py`, full, package | 25 of 25 |
| `tests/test_watcher_b109_loopback.py` | 219 passed |

I did not rerun `why_flags_mutants.py` on the package with the old test; the proof has that result (24 of 25).

## Mutants of the updated test

Each was made in a scratch clone, and the unmutated package passed before and after. All nine were killed.

| Mutant | Stopped by |
|---|---|
| **A1** command builder: the value after a flag is changed (`cmd.extend([f"--{cli_key}", str(value) + "0"])`) | `run_step` differs from base |
| A2 an extra `cmd.append("--x")` carrying the `[B109]` tag | `run_step` differs from base |
| A3 `["python3", script]` becomes `["python3", "-O", script]` | `run_step` differs from base |
| A4 the B109 line in `run_step` sets a parameter instead | block not as recorded |
| A5 the B109 line in `run_step` moved to just before the command is logged | block not as recorded |
| A6 one added line in `_build_retry_params` | `_build_retry_params` differs from base |
| A7 an unregistered `[B109]` line elsewhere in the file | block not as recorded |
| A8 the B109 line in `run_step` removed | block not as recorded |
| A9 a line added to the code and to the patch file | patch file hash |

## Limit

A later change to a line inside a B109 block, or next to one, turns this test red until it is registered too. The s109b entry behaves the same way.

## The diff

```diff
diff --git a/tests/test_why_report_flags.py b/tests/test_why_report_flags.py
index 44da0e3..aa3ce71 100644
--- a/tests/test_why_report_flags.py
+++ b/tests/test_why_report_flags.py
@@ -515,8 +515,12 @@ S109B_MARK = "[R1-4]"
 
 
 def _s109b_hunks():
+    return _patch_hunks(S109B_PATCH.read_text().splitlines() if S109B_PATCH.is_file() else [])
+
+
+def _patch_hunks(lines):
     hunks, cur = [], None
-    for l in (S109B_PATCH.read_text().splitlines() if S109B_PATCH.is_file() else []):
+    for l in lines:
         if l.startswith("@@"):
             cur = ([], [])
             hunks.append(cur)
@@ -533,10 +537,41 @@ def _s109b_plus():
             if l.startswith("+") and not l.startswith("+++")]
 
 
+# [B109 2026-12-11, registered s241a] WATCHER loop-back limits (docs/drafts/watcher_b109_20261210/PACKAGE_B109_FINAL.md):
+# its own lines, read from its patch file (agents/watcher_agent.py against 345da3d), handled as the s109b patch above.
+# The file is named by hash, and each hunk must be found in the code once, whole and in place.
+B109_PATCH = WORKTREE / "docs" / "drafts" / "watcher_b109_20261210" / "watcher_agent_s216a.diff"
+B109_SHA256 = "4474c9b080b0178659714434636602d252bf909c4107f7aaf5bae21e21ca1427"
+B109_MARK = "[B109]"
+
+
+def _b109_patch_lines():
+    import hashlib
+    raw = B109_PATCH.read_bytes()
+    assert hashlib.sha256(raw).hexdigest() == B109_SHA256, ("not the registered B109 patch", str(B109_PATCH))
+    return raw.decode().splitlines()
+
+
+def _b109_plus():
+    return [l for l in _b109_patch_lines() if l.startswith("+") and not l.startswith("+++")]
+
+
+def _b109_undo(text):
+    """The lines of agents/watcher_agent.py with the B109 hunks reverse-applied (unchanged when not installed)."""
+    if not any(B109_MARK in l for l in text):
+        return text
+    for old, new in reversed(_patch_hunks(_b109_patch_lines())):
+        at = [i for i in range(len(text) - len(new) + 1) if text[i:i + len(new)] == new]
+        assert len(at) == 1, ("B109 hunk not in the code as recorded", len(at), new[:8])
+        text[at[0]:at[0] + len(new)] = old
+    return text
+
+
 def _s109b_method(name):
-    """The WatcherAgent method `name` as it was before the s109b patch (its hunks reverse-applied)."""
+    """The WatcherAgent method `name` as it was before the s109b patch (its hunks reverse-applied), and before
+    the B109 patch that landed on top of it."""
     import ast
-    text = (CODE_ROOT / "agents" / "watcher_agent.py").read_text().split("\n")
+    text = _b109_undo((CODE_ROOT / "agents" / "watcher_agent.py").read_text().split("\n"))
     for old, new in reversed(_s109b_hunks()):
         k = next(i for i in range(len(text) - len(new) + 1) if text[i:i + len(new)] == new)
         text[k:k + len(new)] = old
@@ -703,6 +738,10 @@ def test_argv_builders_unchanged(W, W_base):
                 if l in rest:
                     rest.remove(l)
                     s109b_n += 1
+        b109_plus = _b109_plus() if any(B109_MARK in l for l in added) else []   # [B109] its own lines, all of them
+        for l in b109_plus:
+            assert l in rest, ("B109 line not added as recorded", l)
+            rest.remove(l)
         u3_on = ("+" + ITEM7_U3_MARK) in added   # [ITEM7 U3] its own lines, all of them (owner-by-hand)
         for l in (ITEM7_U3_PLUS if u3_on else []):
             assert l in rest, ("item 7 U3 line not added as recorded", l)
@@ -710,7 +749,7 @@ def test_argv_builders_unchanged(W, W_base):
         assert len(rest) == 9, rest            # 7-line import block (with comment, blank line) + 2 calls
         w2_replaced = len([l for l in w3_minus if "+" + l[1:] in w2])   # W2 lines the W3 patch rewrites
         assert len(added) - len(s0_plus) - len(n1_plus) - len(a6_plus) - (len(WATCHER_V2_PLUS) if wv2_on else 0) \
-            - s109b_n - (len(ITEM7_U3_PLUS) if u3_on else 0) \
+            - s109b_n - len(b109_plus) - (len(ITEM7_U3_PLUS) if u3_on else 0) \
             in ((9 + len(w2) - w2_replaced + len(w3_plus),) if w3_on
                 else (9, 9 + len(w2))), added
 
```
