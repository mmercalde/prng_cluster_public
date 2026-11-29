# READY: W2.owner_patch gate fix (test only), 2026-11-28

Team Alpha task agent. Nothing committed or pushed. No pipeline, WATCHER, relay, GPU job, rig or ssh.
Every python command ran with `CUDA_VISIBLE_DEVICES=""`.

## Prior record

**Searches run** (in the worktree, main `fcd2aeb` plus the Step 0 landing set):

```
/bin/grep -rln "W2.owner_patch\|same_owner\|owner_patch" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* \
  docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md \
  docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/step0_repair_v1 docs/drafts/unit_w
```

**Documents found** (read at the cited lines):

- `docs/exchange/from_beta/X-W2-HOOK_R2_BETA_REVIEW.md:84`: Beta R2 Q7. The gate printed `same_owner` but did not
  use it to pass. Beta asked for replay as a pre-landing gate and a direct check of the installed WATCHER.
- `docs/drafts/unit_w/READY_W2_20261127.md:32`, `docs/exchange/to_beta/X-W2-HOOK_R2_ALPHA_CLOSING_NOTE.md:19`: the
  Q7 fix. The gate now needs `same_owner`, and `W2.installed_hook` was added.
- `docs/drafts/unit_w/READY_W3_20261127.md:80-81`: W3 added a third allowed state, "W2 plus the W3 patch".
- No hits in the TB rulings, proposals, chapters, audits, TODO, BACKLOG, LEADS or `docs/drafts/step0_repair_v1`.
  That means no record covers the Step 0 landing breaking this gate.

**Labels:**

| Item | Label |
|---|---|
| Gate fails on fcd2aeb + Step 0 set only because whole-file equality is pinned | NEW (proof log `/home/michael/tfm_worktrees/_proof/s0v1_A_logs/A_why_report_auto.log:18`) |
| Fourth allowed state: every W2 hunk present, checked by reverse apply | NEW. It loosens the Q7 fix's "exactly the patched scratch files" (READY_W2:32) to "every W2 hunk present". That came from Beta review, not an owner ruling, so it changes no ruling. Beta may want to see it. |
| `W2.installed_hook` (post-landing check of the installed hook) | ALREADY RECORDED (READY_W2:32), unchanged |

**Not searched:** the host, ser8 archives, the private repository, and project files that are not in the repository.

## Problem

The fresh-copy proof fails `W2.owner_patch` on fcd2aeb plus the Step 0 set:
`tree owner files: changed, same as the patched scratch: False, same as it plus the W3 patch: False -> MISMATCH`
(`/home/michael/tfm_worktrees/_proof/s0v1_A_logs/A_why_report_auto.log:18`). The Step 0 set edits
`agents/watcher_agent.py`. The gate wanted the whole file to equal base+W2(+W3). So any later owner edit turned it red.

## Fix

The gate now also passes when the tree's owner files carry every W2 hunk. The new check is
`tests/test_why_report_auto.py:981-1000`. It copies the tree's two owner files into a dir outside any repo
(`GIT_CEILING_DIRECTORIES`). There it runs `git apply -R` on W3 and then on W2, or on W2 alone when W3 is not
installed. `git apply` needs exact context and does no fuzz. A missing or changed W2 hunk makes both reverses fail.
The existing states (base, exact W2, exact W2+W3) are unchanged and checked first. The detail line now prints
`W2 hunks present (reverse apply): <bool>` (`:1017`). I updated the gate's docstring line to match (`:38-43`).
Nothing else changed.

### Diff (`git diff fcd2aeb -- tests/test_why_report_auto.py`)

```diff
@@ -38,7 +38,9 @@ Gates
   W2.owner_patch               PRE-LANDING: the patch applies to 5f6c192 in a scratch clone; WATCHER imports there;
                                test_benching_switch and test_why_report_flags pass there; AND the tree's own owner
                                files are either exactly 5f6c192 (patch not installed) or exactly the patched
-                               scratch files (same_owner True). Any third state is red (decision 6)
+                               scratch files (same_owner True), or carry every W2 hunk (W3 reversed, then W2
+                               reversed with git apply -R, exact context; later owner edits elsewhere allowed).
+                               Any other state is red (decision 6)
@@ -976,7 +978,26 @@ def g_owner_patch(m, d):
         if subprocess.run(["git", "apply", str(w3p)], cwd=str(w3d), capture_output=True,
                           env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(w3d.parent))).returncode == 0:
             same_owner_w3 = all(sha(w3d / f) == sha(REPO / f) for f in OWNER_FILES)
-    owner_ok = st == "base" or same_owner or same_owner_w3
+    # [2026-11-28] a fourth allowed state: the tree's owner files carry every W2 hunk (and, when it is there, every
+    # W3 hunk), with later owner edits elsewhere in the file (the Step 0 landing edits agents/watcher_agent.py).
+    # Checked by reversing: W3 then W2 with git apply -R (exact context, no fuzz), or W2 alone (W3 not installed).
+    # A missing or changed W2 hunk makes both reverses fail.
+    hunks_present = False
+    if not (same_owner or same_owner_w3) and st != "base":
+        rvd = d / "w2_reverse_check"
+        inc = [f"--include={f}" for f in OWNER_FILES]
+        renv = dict(os.environ, GIT_CEILING_DIRECTORIES=str(rvd.parent))
+
+        def _rev(*patches):
+            if rvd.exists():
+                shutil.rmtree(rvd)
+            for f in OWNER_FILES:
+                (rvd / f).parent.mkdir(parents=True, exist_ok=True)
+                shutil.copy2(REPO / f, rvd / f)
+            return all(subprocess.run(["git", "apply", "-R", *inc, str(pp)], cwd=str(rvd), capture_output=True,
+                                      env=renv).returncode == 0 for pp in patches)
+        hunks_present = (w3p.is_file() and _rev(w3p, PATCH)) or _rev(PATCH)
+    owner_ok = st == "base" or same_owner or same_owner_w3 or hunks_present
@@ -993,7 +1014,8 @@ def g_owner_patch(m, d):
     return ok, (f"apply --check rc 0; files {changed}; tree owner files: {st}, same as the patched scratch: "
-                f"{same_owner}, same as it plus the W3 patch: {same_owner_w3} -> {'ok' if owner_ok else 'MISMATCH'}; "
+                f"{same_owner}, same as it plus the W3 patch: {same_owner_w3}, W2 hunks present (reverse apply): "
+                f"{hunks_present} -> {'ok' if owner_ok else 'MISMATCH'}; "
```

**sha256 of the fixed `tests/test_why_report_auto.py`:**
`354d76bd86d6cb0288a448034b4dc2e5c3eaa7b4cc6a347b1f613ff663b010a8`

## Evidence

Three clones of fcd2aeb were made under `/mnt/scratch/tfm_worktrees/sub/w2gate_runs/`, each holding the fixed test
file. `TMPDIR` was outside the worktree. The Step 0 set was copied byte for byte from
`/home/michael/tfm_worktrees/_land_step0_v2/FILES.txt` (checked with `cmp`).

**Gate alone** (`--only W2.owner_patch`):

| Tree | Result | Path taken | Log (sha256) |
|---|---|---|---|
| fcd2aeb alone | PASS | same as W2+W3: True | `w2gate_only_base.log.txt:1` (cbe0d1cd…10a8) |
| fcd2aeb + Step 0 set | PASS | W2 hunks present: True | `w2gate_only_step0.log.txt:1` (c881d0b7…c2c9) |
| **Mutant**: fcd2aeb + Step 0 set, with the W2 hunk `@@ -1032` line `self._step5_output_dir = None  # [W2 2026-11-27] ...` removed from `agents/watcher_agent.py` | **FAIL** | W2 hunks present: False -> MISMATCH | `w2gate_only_mutant.log.txt:1` (35cf42c6…ad04) |

With `--only`, the script exits 1 even when the gate passes. The cause is that the 21 mutants need the clean results
of gates that were not run (`w2gate_only_base.log.txt`, last line). This is not a gate failure.

**Whole suite** (`tests/test_why_report_auto.py`, no `--only`):

| Tree | Summary | Log (sha256) |
|---|---|---|
| fcd2aeb alone (clone) | `COMPLETION SENTINEL: PASS (23/23 gates, 0 skipped, 21/21 mutants killed)`, rc 0 | `w2gate_full_fcd2aeb_alone.log.txt:46-47` (c5e15042…ab87) |
| fcd2aeb + Step 0 set (this worktree) | `COMPLETION SENTINEL: PASS (23/23 gates, 0 skipped, 21/21 mutants killed)`, rc 0 | `w2gate_full_fcd2aeb_plus_step0.log.txt:46-47` (7ce830ea…7481) |

All logs are in `docs/drafts/step0_repair_v1/`. Full `sha256sum`:

```
c5e150424d295852e3e2e1b521d71636ee0ced4be4b1bf60147b5386aa56ab87  w2gate_full_fcd2aeb_alone.log.txt
7ce830ea8bd31dacbec9a58b7fc85d7bf29baf46c1b83b87e4e1d03bf94c7481  w2gate_full_fcd2aeb_plus_step0.log.txt
cbe0d1cd7dcae72ffe01ddceb38fc8f7d7849e47bdc1d1d5db7ad6b6bdd4fad5  w2gate_only_base.log.txt
35cf42c65df7458cf74b64c4722f1e5943a41a679416cc85a19cdd066eebad04  w2gate_only_mutant.log.txt
c881d0b7c60d6d6250e0fd609952630f0b7d08213e54dc82c0df65deb480c2c9  w2gate_only_step0.log.txt
```

The worktree's `data/` dir was made by this run and has been removed, so no `.py` is
left under `data/`.

## Limits

- `git apply -R` allows line offsets. A hunk could match an identical block somewhere else in the file. Each W2 `+`
  line carries a `[W2 ...]` tag, which makes that unlikely. Whether any such duplicate block exists is UNVERIFIED.
- When W3 is installed but one W3 hunk is missing, the W2-alone reverse can still pass. This gate is about W2.
  Whether W3 hunk presence is checked by another gate is UNVERIFIED.
- Only one mutant was run (one W2 hunk). All hunks go through the same mechanism.
- The landing set for the proof must now add `tests/test_why_report_auto.py` (sha256 above).
