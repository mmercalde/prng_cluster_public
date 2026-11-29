# READY: Step 0 (TRSE) repair, fix pass 1 (attack breaks E1, A3, A4, A5, A8; notes N1, N2)

Team Alpha build agent (fixes), 2026-11-28. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261128-122026-s6d_step0fix1` at `5c0e8d2`, with the s6a build files copied in
byte for byte. **Nothing committed or pushed. No pipeline, WATCHER, or real Step 0/Step 1 run on the main tree. No
GPU (`CUDA_VISIBLE_DEVICES=""` on every python command), no rigs, no ssh, no relay.** The main tree was only read:
its `trse_context.json`, `daily3.json`, `daily3_current.json` and version file were copied into `data/`. No draw
values printed. Attack names used here: the attack's E1 = brief's B1, A3 = B2, A4 = B3, A5 = B4, A8 = B5, N2 = n1,
N1 = n2.

## Prior record

### Searches run

1. Reused, not redone: the build report's Prior record (`READY_STEP0_CODE_20261128.md:9-62`), the design's
   (`/home/michael/tfm_worktrees/_review/step0_design_v1.md:7-70`) and the attack's
   (`ATTACK_STEP0_REPAIR_20261128.md`, "Prior record", s6c worktree), which covers `pipefail`,
   `confirmed_windows`, `lost update|read-modify-write`, `S137: hardcoded|fork-safe`.
2. Added for this pass, `/bin/grep -rIlE '<pattern>'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*
   docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md
   docs/BACKLOG.md docs/LEADS.md docs/exchange/` and the main tree's `docs/exchange/`:
   - `flock|advisory lock`: `TB_RULING_S178_KPI_GOVERNANCE.md:319`, `TB_RULING_S179_IMPLEMENTATION_AUTH.md:190`,
     `PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md:428`, `..._v1_2_ADDENDUM.md:249`, Beta rig reviews
     (`X-RIG-GPU-FAULT_R3_BETA_REVIEW.md:85`, `X-RIG-GPU-PROBE_R1_BETA_REVIEW.md:154`). Read: all are about the KPI
     ledger or the rig recorder. None is about this history file. They show `fcntl.flock(LOCK_EX)` is the pattern
     already used and reviewed in the project.
   - `carried_from|legacy_carried`, `step0_landing_refresh|landing refresh`, `canonical JSON`: no hits.

### Documents that decide or record this subject

| Doc | Where | What |
|---|---|---|
| owner ruling (main) `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt` | items 1-5 | F2-A + F3-A; cap 50; four-field landing check; "the live file is replaced only if" all four match; Beta after the build |
| design `step0_design_v1.md` | 3.2 (`:269-293`), 3.3, 4 | names and signatures kept here |
| build report `READY_STEP0_CODE_20261128.md` | "Interface changes" items 1-6 | the s6a additions kept here |
| attack report `ATTACK_STEP0_REPAIR_20261128.md` (s6c) | E1, A3, A4, A5, A8, N1, N2, N4 | the breaks fixed here |

### Labels

| Item | Label |
|---|---|
| B1 runbook stop rules enforced by commands (new `scripts/step0_landing_refresh.py`) | NEW (fix for attack E1) |
| B2 truthful kept/trimmed counts, timestamp-order merge | NEW (attack A3) |
| B3 whole-entry dedup | NEW (attack A4) |
| B4 tags under `carried_from` | NEW (attack A5); changes the entry shape the build report item 5 described (not a ruling) |
| B5 history lock | NEW as a fix; the lost update is old (at `5c0e8d2` too, attack A8) |
| n1 exact param compare | NEW (attack N2) |
| n2 fork child import path | NEW as a record; the S137 path line is old code, not changed |
| cap 50, four-field rule, one refresh at landing | ALREADY RECORDED (owner ruling items 3, 4) |
| Anything that changes a ruling | none |

### Not searched

The host outside the trees under `/home/michael/tfm_worktrees` and `/mnt/scratch`; ser8 archives; the private
repository; project files not in the repo (including `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`).

## For the test agent first: what changed in the interface

Every name and signature of design 3.2 and of the s6a additions is kept. Changes:

1. **Carried entry shape (B4).** A carried entry is now the old entry, unchanged, plus **one** key
   `carried_from` = `{source: "legacy_trse_context", record_kind, dataset: null, context_generated_utc: null,
   context_dataset_sha256: null, context_accepted: null, context_refusal_reason: null}`. The seven tags are no
   longer top-level keys. If the old entry already has `carried_from`, the tag goes under `carried_from_1`
   (then `_2`, ...). An entry that is not a JSON object is kept as `{carried_value: <it>, carried_from: {...}}`.
   Step 1 entries are unchanged (`source: step1_write_back` etc. stay top-level). **s6b's
   `tests/test_step0_trse_repair.py:898` (`e.get("source") == "legacy_trse_context"`) will no longer find carried
   entries; it should read `e["carried_from"]["source"]`.** Its `:902-903` check (`hit[0].get(k) is None`) still
   holds, because the keys are absent at top level. Not run by me (not my suite).
2. **History file marker.** `legacy_carried_timestamps` is replaced by `legacy_carried_keys` (sha256 of the
   entry's canonical JSON plus `#<copy number>`). New optional counter `legacy_trimmed_by_cap`.
3. **`carry_legacy_windows` return value (B2).** Still an `int` (a `CarryResult`, subclass of `int`). Its value
   is now the carried entries **still in the file after the cap** (`kept`), not the number added. Attributes:
   `kept`, `trimmed`, `trimmed_existing`, `already_carried`, `added` (= kept + trimmed), `summary()`. On the live
   data (empty history) the value is 20, as before.
4. **New names:** `history_lock_path(history_path)` → `<history>.lock`; `LEGACY_TAG_KEY = "carried_from"`;
   `CarryResult`. Private: `_history_lock`, `_legacy_keys`, `_tagged`, `_ts_key`, `_canonical`.
5. **`context_matches` params (n1):** exact compare, same type and value. A caller `k_clusters` of `5.9`, `5.0`,
   `"5"` or `True` no longer matches a stored `5`.
6. New lock file beside the history: `trse_context_confirmed_windows.json.lock`, created on first write, never
   removed. `.gitignore` gains `*_confirmed_windows.json.lock` (it is not a `.json`, so `*.json` did not cover it).

## Breaks

### B1 (attack E1). Runbook stop rules were prose only

**Cause.** Every check was piped into `tee`, so the shell saw `tee`'s exit 0; the exit codes were only echoed;
preconditions were `a && echo` / `a || echo` lists; the replace checked nothing before it (old runbook `:84`,
`:95`, `:111`, `:123`, `:135`, `:45-46`, `:74`, `:144-146`).

**Fix.** A script, `scripts/step0_landing_refresh.py`, does every step in one process. Why a script and not shell
lines: in one process each check is an `if` that exits (`check`, `scripts/step0_landing_refresh.py:86`), so no
failure can be lost to a pipe or a list, and the swap can be guarded by state the earlier steps hold (sha256 of
the live file and of the candidate). The runbook is rewritten around it, with `set -euo pipefail` at the top of
its one command block (in a subshell, so a stop does not close the owner's terminal), and it states it must run
right after the landing commit and before any WATCHER `--start-step 0` run (covers attack N4, brief n3).
- Preconditions: files present, module imported from this tree, **no history file yet** (`:144`), no
  `watcher_agent.py|window_optimizer.py|trse_step0.py` process with its cwd in the tree (`running_in_tree`,
  `:92`), new evidence folder.
- Inputs from live sources only: dataset via `dataset_authority.resolve_dataset_path("daily3.json")`, sha256 must
  equal the pointer's; `k_clusters`/`recommended_window_size` from the manifest, must be `int`.
- Step 0 into a candidate in the evidence folder; exit 0, candidate present, candidate identity names the
  pointer's sha256, record count, last draw and the manifest params.
- **Four-field compare** (`:219-232`): `regime_type`, `regime_type_confidence`, `regime_stable`, `n_draws`; same
  key, same type, same value; any difference exits 1.
- **Carry and verify before the swap** (`:234-253`): history entry count = the live file's `confirmed_windows`
  count (20), kept = 20, trimmed = 0 (`:245`), every entry equal to its live entry plus the tag (`:246`).
- **Swap last and atomic** (`:255-275`): live sha256 still the starting one, candidate sha256 still the checked
  one, temp file in the tree with the live mode bits, fsync, `os.replace` (`:267`), directory fsync.
- After a stop: exit 1, and the script checks the live file is byte-identical and says so (`:315`). If the
  carry had already made the history file, it is moved to `history.not_landed.json` in the evidence folder
  (`:310`), so the tree is as before and a rerun is not blocked. Exit 3 only if a read-only after-check fails
  after the swap.

**Reproduction.** Scratch trees under `data/step0_fix1/` with copies of the code, `miner/`, the manifest and the
four main-tree files (`data/step0_fix1/mktree.sh`).

Before (the old runbook's blocks via the attack's `rb_extract.sh`, copied as
`data/step0_fix1/rb_extract_old_runbook.sh`, run with `bash -e`, s6a code):

| Case | Check output | Live context |
|---|---|---|
| `regime_type_confidence` 0.8 in the live copy | `CHECK_EXIT=1` | **replaced** (`297928c24f53…` → `aab33e609ac6…`) |
| history path is a directory (failed carry) | `IsADirectoryError`, `CARRY_EXIT=1` | **replaced** (`c5c5d6e17da3…` → `2e6802ecc3ac…`) |

Logs `data/step0_fix1/rb_before/conf_differs.log` (`1dfd9fd98bd7…`), `carry_fail.log` (`81ba2eccdd8c…`).

After (the new runbook's command block, extracted from the file with only the `cd` line changed,
`data/step0_fix1/rb_new_extract.sh`; summary `data/step0_fix1/rb_final/SUMMARY.txt`, `32f564a67b99…`):

| Case | Exit | Live context | History entries | Stop line |
|---|---|---|---|---|
| base (all good) | 0 | replaced, = candidate (`d8dda58d634a…`) | **20** | none; `RESULT: DONE` |
| one field different (`regime_type_confidence` 0.8) | 1 | **byte-identical** | none | four fields |
| failed carry (tree read-only, lock file cannot be made) | 1 | **byte-identical** | none | `PermissionError` |
| carry made but wrong (a non-object entry added) | 1 | **byte-identical** | none (moved to evidence) | entry equality |
| history path already exists | 1 | byte-identical | — | precondition |
| no pointer | 1 | byte-identical | none | `PointerResolutionError` |
| Step 0 fails (`k_clusters` 0 in the manifest) | 1 | byte-identical | none | Step 0 exit (`Step 0 exit 1`) |

Also measured with an earlier build of the script (same checks; only the stop wording later changed to
`check failed: ...`): a rerun on the swapped base tree stops at the history precondition, live unchanged; a
process named `trse_step0.py` running with its cwd in the tree stops it, live unchanged. In base the carry line
reads `20 confirmed_windows entries carried: kept 20, trimmed by the 50-entry cap 0`, all four fields MATCH
(`short_persistence`, `0.8275`, `True`, `18068`), cut-off `2026-02-26 midday`, loader accepts, Rule A inputs
ACTIVE.

### B2 (attack A3). Carry into a full history reported entries as carried that the cap removed

**Cause.** `hist["entries"] = (added + hist["entries"])[-HISTORY_CAP:]` (s6a `trse_context_io.py:357`) put the
legacy entries in front, so the cap cut them first, and the function returned `len(added)`.

**Fix.** `trse_context_io.py:415-468`. New legacy entries are stable-sorted by timestamp and merged into the
history's own order (`:448-457`; entries without a timestamp count as oldest); then the cap keeps the newest 50,
as before (`:462`). The return value is a `CarryResult` (`:388`) whose int value is the entries still in the file;
`trimmed` and `trimmed_existing` say what the cap cut; `legacy_trimmed_by_cap` is counted in the file. Step 0
prints `summary()` (`trse_step0.py:889-891`).

**Reproduction** `data/step0_fix1/scripts/fix1_history.pyt <module dir> <scratch> <live context copy>`:

| Check | Before (s6a module) | After |
|---|---|---|
| 50 newer entries in history, carry 20 | returned **20**, 0 in file | returned 0, `trimmed=20`, 0 in file |
| 50 older entries in history, carry 20 | returned 20, **0** in file | 20 in file, 20 oldest trimmed, newest 50 left |
| merge order by timestamp | not sorted | sorted |

Logs `data/step0_fix1/repro/fix1_history_BEFORE.log` (`c5f0c33f7848…`), `fix1_history_AFTER.log`
(`159960ac2156…`, `RESULT: ALL PASS`). The attack's A3 line still prints BREAK under its own expectation (it
expects the 20 kept); with its Step 1 timestamps `s1-*`, which sort after the ISO legacy dates, "keep the newest
50" trims all 20, and the return value now says 0 (`data/step0_fix1/repro/a_history_shape_AFTER.log`,
`d092d464eaba…`). That is the cap rule as ruled (owner item 3), reported truthfully.

### B3 (attack A4). Dedup on `timestamp` dropped entries

**Cause.** The key was `entry.get("timestamp")`, and `None` was a key (s6a `:334-341`).
**Fix.** `_legacy_keys` (`trse_context_io.py:345`): sha256 of the canonical JSON (sorted keys, compact) plus the
copy number of that content, so even two byte-equal entries are both kept. Keys are stored in
`legacy_carried_keys`; the check is `:442`.
**Reproduction.** Six entries (two share a timestamp, two have none, two are exact copies): before `carried 3 of
6`; after `carried 6 of 6, second 0`. Attack A4 (4 entries): before `carried 2 of 4`
(`data/step0_fix1/repro/a_history_BEFORE.log`, `e36e015378f0…`), after `carried 4 of 4`.

### B4 (attack A5). Carry overwrote an entry's own keys

**Cause.** `rec.update({... "source": ..., "dataset": None, ...})` (s6a `:343-351`).
**Fix.** `_tagged` (`trse_context_io.py:361`): tags under one new key `carried_from` (`LEGACY_TAG_KEY`, `:358`),
next free `carried_from_<n>` if the entry already has one.
**Reproduction.** Entry with `dataset`, `source`, `carried_from` all `"orig"`: before `dataset=None
source='legacy_trse_context'`; after all three `'orig'`, tag under `carried_from_1`. Attack A5: before BREAK,
after HELD (`a_history_shape_AFTER.log`). On the live 20 entries: each history entry minus `carried_from` equals
its live entry (fix1 A1, and the base dry run).

### B5 (attack A8). Concurrent writers lost entries

**Cause.** Read, change, `os.replace` with no lock (s6a `:317-367`; the same read-modify-write existed at
`5c0e8d2` on `trse_context.json`).
**Fix.** `fcntl.flock(LOCK_EX)` on the sidecar `history_lock_path(h)` = `<history>.lock`
(`trse_context_io.py:321-339`), held across the whole read-modify-write in `carry_legacy_windows` (`:439`) and
`append_history_entry` (`:474`). The lock file is never deleted (deleting it would let two writers lock different
files).
**Reproduction.** Attack's 6 writers × 5 appends: before **5 of 30** kept (this run; the attack measured 6), after
**30 of 30** (attack script, `a_history_shape_AFTER.log`, and fix1). Mixed: 4 concurrent carries + 4×5 appends:
before 0 legacy, 5 appends; after 20 legacy, 20 appends, no duplicate. A read-only history directory still raises
(`PermissionError`, now at the lock file) and leaves no temp file.

## Notes

### n1 (attack N2). Param compare truncated

`_same_value` used `int(a) == int(b)`. Now `type(a) is type(b) and a == b` (`trse_context_io.py:144-147`).
Reproduction: fix1 `5->True, 5.9->False, 5.0->False, '5'->False, True->False` (before: 5.9, 5.0, `'5'` all True).
Attack c_identity D4 (WATCHER with caller `k_clusters` 5.9): before BREAK (`is_fresh=True`, s6c
`data/attack/c_identity.log`), after HELD (`is_fresh=False`, `data/step0_fix1/repro/c_identity_AFTER.log`,
`f5f2361bf183…`, 12 held, 0 break). Effect of a mismatch: Step 0 recomputes (it does not skip), the same as for
any other param change.

### n2 (attack N1). Which `trse_context_io` a partition child loads

Read: the partition worker is a nested function run by `multiprocessing.Process` with start method `fork`
(`window_optimizer_integration_final.py:3275`, `:3324-3325`). Its first lines are `import sys as _sys` and
`_sys.path.insert(0, '/home/michael/distributed_prng_analysis')  # S137: hardcoded, fork-safe` (`:2961-2962`, in
`git show HEAD` at the same line, so old code, not changed). It then does `from trse_context_io import ...`
(`:3010`). A fork child reuses any module already in the parent's `sys.modules`; only a module not yet imported
is looked up on `sys.path`, where the main tree is now first.

Measured (`data/step0_fix1/scripts/n2_fork_import.pyt`, log `data/step0_fix1/repro/n2_fork_import.log`,
`bee0e117b0ee…`): after importing `window_optimizer`, `window_optimizer_bayesian` and
`window_optimizer_integration_final`, the parent has **not** loaded `trse_context_io`. With the main-tree path
first, a fork child loaded **this worktree's** copy, because the main tree has no `trse_context_io.py` today
(checked with `ls`). With a stand-in directory holding a `trse_context_io.py` put first in the same way, the child
loaded the stand-in. So:
- **Before landing**, a worktree or proof clone tests its own copy (the main tree has none).
- **After landing**, a worktree, run tree or proof clone at another path whose partition children import
  `trse_context_io` fresh will load the **main tree's** copy. While the two are equal this is harmless. A later
  change to `trse_context_io.py` tested in a worktree through the partition path would test the wrong module.
  The same S137 line already does this for `coordinator` and any other module the parent has not imported.
  Whether the parent of a real partition run imports `trse_context_io` before the fork (for example through
  another path) was not traced by execution [UNVERIFIED by execution: no partition run].
- Not changed (the line is not new in this change). A fix would be a separate, owner-approved item.

## Rule A unchanged

`git diff -U0` against `5c0e8d2`, hunk headers only:

```
window_optimizer_bayesian.py:  @@ -39,0 +40,4 @@  @@ -41,2 +44,0 @@  @@ -44,12 +46 @@  @@ -58,0 +50 @@
window_optimizer_integration_final.py:  @@ -3006,2 +3006,5 @@  @@ -3009,3 +3012,2 @@  @@ -3041,3 +3042,0 @@
```

The bayesian Rule A block is at old `:645-693` and the partition block at old `:3015-3037`: no hunk touches them.
Both files are byte-identical to the s6a build (`cmp`), so this pass did not touch them. Extracted from the file
text, against `git show HEAD:`: bayesian block (`# [S121] TRSE Step 0` to `No context found`) 49 lines,
identical; partition block (`_regime_type   = ` to `Rule A SKIPPED`) 21 lines, identical
(`data/step0_fix1/repro/rule_a_bytes.log`, `35754cf0c99f…`). Attack b_rulea rerun after the fix: 39 held, 0
break, same verdicts as the attack's run (`data/step0_fix1/repro/b_rulea_AFTER.log`, `b20420c4aba4…`). Attack
f_writeback rerun: a failed write-back still prints the non-fatal line, the context is unchanged, history 20 → 21
(`f_writeback_AFTER.log`, `569f6c1b526b…`).

## Files, sha256

Before = as copied from s6a (`data/step0_fix1/sha256_before.txt`); after = now (`data/step0_fix1/sha256_after.txt`).

| File | Before | After |
|---|---|---|
| `trse_context_io.py` (new) | `47a7fcfc71fcbca9b7072b3bbf71bf233b9a9abbd8eb71a8149639ef026dc55b` | `0a298083913e17bf449eb39eca6c7e104072bdd648b90efbb3b6d810dd5bec1c` |
| `trse_step0.py` | `d46d72b4a29d13675e553a8f76efb6bc9851bfcd24e3bd4b2e1fa9bdeb583085` | `9ecf2acd7c9eedafb2ecb00d36bc2c368b8d4b3730ee2af841bfb6d911ff1307` |
| `scripts/step0_landing_refresh.py` (new) | — | `564778bc2911d521532ea537d387eae756eadc71041308314a043a27d3de72a1` |
| `.gitignore` | `09429f54a64991ec1046b5eff80db33b2ce14bd5a264120b9edb27c31e92e564` (HEAD) | `4b79553e7c95d1d697989b570c66e141c8fe422845a41bba1b732429d9119e7e` |
| `docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.md` | `c37e2d28847d76f9d6bab52987b4b0a47d95f6ae67fe6d489977fb42c021f90d` | `e72cbff1d2824481cde835b977ac5cb8b8e0381f6bdb17f23e259a2c4ffcd57e` |
| `window_optimizer.py` | `32a372579085d2eb29b3440f031e830896110b1b200cfb85cbd0673ac5b872ec` | unchanged |
| `window_optimizer_bayesian.py` | `c0f5dec9805e417ee3e0abda5cba86edcf0e3ae53983a4b1343a4ebb12423ad6` | unchanged |
| `window_optimizer_integration_final.py` | `37c2b7b4107587fe9eb503d9d859396f067ad11931ca62deb35248b00647aa09` | unchanged |
| `agents/watcher_agent.py` (owner-landed) | `c5c5229fecdf8716cbc3697c5ef9b780d592c141aa70929ebd3aba366e4cda11` | unchanged |
| `agent_manifests/trse.json` (owner-landed) | `d668087ad9838f663874b0889fec019fd427bfcfe376051b3accb8efbd948352` | unchanged |
| `docs/drafts/step0_repair_v1/READY_STEP0_CODE_20261128.md` | `64b515c6…` | unchanged (its item 5 is now out of date; see the interface section above) |
| `docs/drafts/step0_repair_v1/DOC_UPDATES_STEP0_20261128.md` | `050a3e34…` | unchanged |

## Suites run

`py_compile` on `trse_context_io.py`, `trse_step0.py`, `window_optimizer.py`, `window_optimizer_bayesian.py`,
`window_optimizer_integration_final.py`, `agents/watcher_agent.py`, `scripts/step0_landing_refresh.py`: OK.
`agent_manifests/trse.json` parses. The five suites s6a ran, one after another, as `python3 -u tests/<name>.py`,
`~/venvs/torch`, `CUDA_VISIBLE_DEVICES=""`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=data/step0_fix1/suites/tmp`.
Logs in `data/step0_fix1/suites/`.

| Suite | Result |
|---|---|
| `tests/test_watcher_safety_repairs.py` | PASS (`COMPLETION SENTINEL: PASS`) |
| `tests/test_step1_screen.py` | PASS |
| `tests/test_window_anchor_brief2.py` | PASS |
| `tests/test_miner_skip_switch.py` | PASS (`RESULT: PASS`) |
| `tests/test_chapter1_p0_corrections.py` | **FAIL, 11/12**, only M2 red (`re-permit --strategy random`), with copies of the three dataset files at the root for the run (removed after; `git status` shows none). The same 11/12 with M2 red that s6a measured at HEAD with the same data (`READY_STEP0_CODE_20261128.md`, suites section), so not from this change. HEAD control not rerun by me. |

Not run: s6b's `tests/test_step0_trse_repair.py` (not my suite; see the interface section for its `:898`).

## Not done, open

- The owner's real landing refresh: still to be done, by the new runbook, right after the commit.
- `READY_STEP0_CODE_20261128.md` item 5 and the s6b test at `:898` describe the old entry shape.
- n2 left as found (old S137 line). Attack N3 (context below v1.15 with a matching identity reads fresh) and N5
  are not changed.
- Scratch: `data/step0_fix1/` (logs, scratch trees, `.pyt` scripts, `mktree.sh`, extracted runbook shell files)
  and `data/attack/` (copies of the attack's `.pyt` scripts and inputs, run outputs). `find data -name '*.py'`
  is empty; no symlinks. The worktree has new untracked files `scripts/step0_landing_refresh.py` and
  `trse_context_io.py` (Gate 22 reds on untracked `.py` until they are committed).
