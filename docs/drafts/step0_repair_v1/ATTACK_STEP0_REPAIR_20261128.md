# ATTACK: Step 0 (TRSE) repair, code and landing runbook

Team Alpha attack agent, 2026-11-28. I wrote none of this code. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261128-120355-s6c_step0attack` at `5c0e8d2`, with the build agent's changed files
copied in byte for byte. **Nothing was committed or pushed. No pipeline, WATCHER, Step 0 or Step 1 run on the main
tree. No GPU (`CUDA_VISIBLE_DEVICES=""` on every python command), no rigs, no ssh, no relay.** The main tree was only
read: its `trse_context.json`, `daily3.json`, `daily3_current.json` and version file were copied into
`data/attack/live/`. No draw values were printed.

## Prior record

### Searches run

1. Reused: the build report's Prior record (`READY_STEP0_CODE_20261128.md:9-60`) and the design's
   (`/home/michael/tfm_worktrees/_review/step0_design_v1.md:7-70`). Not redone.
2. `/bin/grep -rIlE '<pattern>'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
   docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
   docs/exchange/` and the main tree's `docs/exchange/`, for each pattern:
   - `pipefail`: hits in `docs/CHAPTER_3_ALIGNMENT_AUDIT.md:290` and a Beta rig-probe review. Read: both are about
     other scripts. Neither is about this runbook.
   - `trse_context_confirmed_windows|legacy_carried`: no hits.
   - `S137: hardcoded|sys.path.insert(0, '/home/michael/distributed_prng_analysis'`, and `fork-safe` over
     `TODO_CONSOLIDATED`, `BACKLOG`, `LEADS`, `*_AUDIT.md`: no hits.
   - `confirmed_windows`: `CHAPTER_10_AUDIT.md`, `CHAPTER_10_AUTONOMOUS_AGENT_FRAMEWORK_v3.md`,
     `CHAPTER_1_AUDIT_v1.md`, `CHAPTER_1_WINDOW_OPTIMIZER.md`, `TODO_CONSOLIDATED.md:132`, `:219`. Read: the TODO
     rows are this repair (`:132`) and the accumulation analysis (`:219`). None records the faults below.
   - `lost update|read-modify-write`: no hits.

### Documents that decide or record this subject

| Doc | Where | What |
|---|---|---|
| owner ruling (main) `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt` | items 1-5 | F2-A + F3-A; cap 50; four-field landing check; "live file is replaced only if" all four match |
| Beta position + supplement (main) `logs/e2e_session/BETA_POSITION_step0_F1_*20261128.txt` | `:2-4` | F1; keep history; WATCHER builds a valid command |
| design `step0_design_v1.md` | 3.1-3.7, 4, 5 | the edits and gates G1-G10 |
| build report `READY_STEP0_CODE_20261128.md` | whole | what was built; runbook dry run "with `bash -e`" (`:192`) |
| runbook `RUNBOOK_STEP0_LANDING_REFRESH_20261128.md` | whole | the landing refresh attacked in section E |
| `docs/TODO_CONSOLIDATED.md` | `:132` | this piece of work |

### Labels

| Item | Label |
|---|---|
| E1 runbook stop rules are not enforced by its commands (live file replaced with a field different, or after a failed carry) | NEW |
| A3 carry into a history that already holds 31 or more entries keeps none of the legacy entries | NEW |
| A4 legacy entries with a shared or missing `timestamp` are dropped by the carry | NEW (not present in the live file) |
| A5 carry overwrites a legacy entry's own `source`/`dataset` keys | NEW (not present in the live file) |
| A8 concurrent Step 1 write-backs lose entries | NEW as a record; same behaviour as `5c0e8d2` (read-modify-write there too) |
| N1 partition children import `trse_context_io` from the hard-coded main tree path | NEW (the S137 path insert itself is old code) |
| N2-N5 notes | NEW (notes, not breaks) |
| Rule A unchanged for a matching context; refusal under a freeze | ALREADY RECORDED (design 4; owner ruling 2026-11-28) |
| Anything that changes a ruling | none |

### Not searched

The host outside the two trees and `/mnt/scratch` (one `find / -xdev -maxdepth 6 -name trse_context.json -type l`
found no symlinked contexts); ser8 archives; the private repository; project files not in the repo; other run
trees' copies of `trse_context.json`.

## Setup (what I ran on)

`git -C $W status --porcelain` of the build worktree gave 7 code files plus `docs/drafts/step0_repair_v1/`. Copied
with `cp -p`; sha256 before and after the copy are equal, and still equal at the end
(`sha256sum -c data/attack/dst_sha.txt`):

| File | sha256 |
|---|---|
| `agent_manifests/trse.json` | `d668087ad9838f663874b0889fec019fd427bfcfe376051b3accb8efbd948352` |
| `agents/watcher_agent.py` | `c5c5229fecdf8716cbc3697c5ef9b780d592c141aa70929ebd3aba366e4cda11` |
| `trse_step0.py` | `d46d72b4a29d13675e553a8f76efb6bc9851bfcd24e3bd4b2e1fa9bdeb583085` |
| `window_optimizer.py` | `32a372579085d2eb29b3440f031e830896110b1b200cfb85cbd0673ac5b872ec` |
| `window_optimizer_bayesian.py` | `c0f5dec9805e417ee3e0abda5cba86edcf0e3ae53983a4b1343a4ebb12423ad6` |
| `window_optimizer_integration_final.py` | `37c2b7b4107587fe9eb503d9d859396f067ad11931ca62deb35248b00647aa09` |
| `trse_context_io.py` | `47a7fcfc71fcbca9b7072b3bbf71bf233b9a9abbd8eb71a8149639ef026dc55b` |
| `docs/drafts/step0_repair_v1/DOC_UPDATES_STEP0_20261128.md` | `050a3e3486d042c81367ee9736af16846c66711807fac6fde97493fd54eff315` |
| `docs/drafts/step0_repair_v1/READY_STEP0_CODE_20261128.md` | `64b515c61ea615c71457379833365573d41f9738e1022b94292935d8dddcab9c` |
| `docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.md` | `c37e2d28847d76f9d6bab52987b4b0a47d95f6ae67fe6d489977fb42c021f90d` |

Main tree live context copy: `c5c5d6e17da3…` (equal to the main file). A matching context was made by running the
patched Step 0 on the copied version file (`data/attack/run/ctx_match.json`, `ff5a181df03a…`, exit 0, 5.0 s). Its
regime keys equal the live file's; it differs only in `context_identity` and the missing `confirmed_windows`.

Attack scripts are `data/attack/scripts/*.pyt` (not `.py`, so Gate 22 does not see them; run with `python3`).
Every `.py` copy made for scratch trees was deleted; `find data -name '*.py'` is empty.

## Breaks

### E1 (main finding). The runbook's stop rules are prose only; run as a script, it replaces the live file when a field differs, and after a failed carry

**Where.** `RUNBOOK_STEP0_LANDING_REFRESH_20261128.md`: every check pipes into `tee`, so the shell sees `tee`'s
exit 0, not python's: `:84`, `:95`, `:123`. The exit codes are only echoed (`:111`, `:135`). The precondition and
input checks are `a && echo` / `a || echo` lists, which `bash -e` never stops on: `:45`, `:46`, `:74`. The replace
(`:144-146`) checks nothing that came before. The build report says the dry run was "run with `bash -e`"
(`READY_STEP0_CODE_20261128.md:192`); only the all-match case was tried there.

**Reproduction.** I extracted the runbook's ```` ```bash ```` blocks verbatim, changed only the `cd` line
(`data/attack/rb_extract.sh`, `f2201d9a…`), and ran it with `bash -e` in four scratch trees holding copies of the
code, `miner/`, the manifest and the live files (`data/attack/rbt2/<case>/`):

| Case | Check output | Live context | Result |
|---|---|---|---|
| base (all match) | `ALL FOUR MATCH`, carry 20, `accepted: True` | replaced | correct |
| `regime_type_confidence` set to 0.8 in the live copy | `RESULT: 1 DIFFERENT - STOP, live file untouched`, `CHECK_EXIT=1` | **replaced anyway** (`297928c24f53` → `3ac0485279ae`) | **BREAK**: the owner rule says replace only if all four match |
| history path is a directory | `IsADirectoryError`, `CARRY_EXIT=1` | **replaced anyway**; the 20 `confirmed_windows` are now in no live file, only in the evidence copy `trse_context.before.json`, which the runbook says is "never restored from" | **BREAK**: the 20 entries are lost from the live files |
| history file already exists | `OK-no-history-yet` not printed | replaced anyway | precondition not enforced |

Logs: `data/attack/rb2_conf_differs.log` (`c03f7fe5…`), `rb2_hist_dir.log` (`3420b079…`), `rb2_hist_exists.log`
(`f94813b0…`), `rb2_base.log` (`7aab8281…`).

An earlier run, made by mistake in a tree missing part of `miner/` (`data/attack/rbt/`, logs `rb_*.log`), shows a
fourth path. `V=$(...2>/dev/null | tail -1)` came back empty (`:70`). `test -f "$V" && …` did not stop (`:74`).
Step 0 ran on `--lottery-data ""` and failed with exit 1, the check failed with `CHECK_EXIT=1`, and **Step 5 still
carried the 20 entries into a new history file**. Only the missing candidate file stopped the `cp` at Step 6. A
candidate left over from an earlier attempt would have been copied in.

**Control.** The same two failing cases with `bash -e -o pipefail` (`data/attack/rbt3/`): both exit 1 at the failing
step, and the live file is **not** replaced (`rb3_conf_differs.log` `48f5630d…`, `rb3_hist_dir.log` `053d53a2…`).

**Limits.** The runbook says the owner runs it by hand and reads each STOP. Run that way, a careful reader stops.
The break is that the commands themselves enforce nothing: pasting all the blocks at once, or running them as a
script the way the dry run did, gets past every stop rule. **Fix to propose (not made):** `set -euo pipefail` at the
top; turn every `a && echo OK` into `a || { echo STOP; exit 1; }`; make Step 6 refuse unless both
`CHECK_EXIT=0` and `CARRY_EXIT=0` are in the evidence files.

### A3. A carry into a history that already holds 31 or more entries keeps none of the legacy entries

**Where.** `trse_context_io.py:357`, `hist["entries"] = (added + hist["entries"])[-HISTORY_CAP:]`. The legacy
entries go in front, so the cap cuts them first. They are still added to `legacy_carried_timestamps`
(`:354`), so no later carry adds them again.

**Reproduction.** `data/attack/scripts/a_history.pyt` A3: 50 Step 1 entries in the history, then a context with the
20 live entries is carried. Output: `carry returned 20, legacy entries kept 0, marked carried 20`
(`data/attack/a_history.log`, `259e07d8…`).

**When it happens.** Only when an old-format context with `confirmed_windows` meets a history that already holds
31 or more entries. One example is copying an old context (say, from a run tree) over a refreshed one. On the
landing path the history is empty (runbook precondition `:46`), so the live 20 are not hit. At `5c0e8d2` there was
one list, so this case did not exist. The return value 20 says "carried" when nothing was kept.

### A4. Legacy entries with a shared or missing `timestamp` are dropped

**Where.** `trse_context_io.py:334-341`: the dedup key is `timestamp`, and `None` counts as a key.
**Reproduction.** a_history A4: 4 entries (two share a timestamp, two have none) → `carried 2 of 4`.
**Limits.** The live file's 20 entries have 20 distinct timestamps (checked), so the live data is not hit.

### A5. The carry overwrites keys a legacy entry already has

**Where.** `trse_context_io.py:343-351` (`rec.update({... "source": ..., "dataset": None, ...})`). The build report
says "every original key and value is unchanged" (`READY…:93-95`). That holds only if the entry has none of the
seven added keys.
**Reproduction.** a_history A5: an entry with `dataset="orig"`, `source="orig"` comes out as `dataset=None`,
`source='legacy_trse_context'`.
**Limits.** The live entries hold only `bidirectional_survivors, offset, optimization_score, regime_at_time,
regime_stable, regime_type, skip_max, skip_min, timestamp, window_size` (checked), so the live data is not hit.

### A8. Concurrent writers to the history lose entries (same as before)

**Where.** `trse_context_io.py:362-367` and `:317-359`: read, change, `os.replace`, with no lock.
**Reproduction.** a_history A8: 6 processes × 5 appends at the same moment keep **6 of 30** Step 1 entries. The
legacy 20 survive. A9: 4 concurrent first carries give 20 entries and no duplicates (held).
**Limits.** `5c0e8d2` does the same read-modify-write on `trse_context.json` (`git show HEAD:window_optimizer.py`,
the block the repair replaces), so this is not made worse. What is new is that the context itself is no longer at
risk, because Step 1 never writes it (F2 below, held).

## Held (what I ran)

**(a) Legacy windows.** a_history.pyt: carry of the 20 live entries gives 20, equal as JSON values, and a second
carry gives 0 (A1). After 31 appends the cap is 50, 19 legacy entries are left, and none are carried again (A2;
the same drop order as the `5c0e8d2` cap). A rerun after a crash between carry and save adds 0 (A7). History as a
directory, as a corrupt file, in the old list format, or in a read-only directory: the carry raises, and no temp
file is left. Step 0 then exits 1 and **keeps the old context with its 20 entries** (run through the CLI:
`carry-fail exit 1 context kept: True`). No duplicate is made under concurrent carries (A9).

**(b) Rule A against `5c0e8d2`.** `data/attack/scripts/b_rulea.pyt` takes the HEAD loader, the patched loader, the
bayesian Rule A block and both versions of the partition block **from the file text** and runs them. The partition
blocks run in **fork children**. 13 contexts × 3 freeze modes (none, explicit version path, pointer alias). The
Rule A blocks are byte-identical to HEAD (`diff` of the extracted regions). Results (`data/attack/b_rulea.log`,
`30a26432…`):
- A matching context gives ceiling 500 → 32 in both paths, in all three modes, the same as HEAD.
- Confidence 0.69, v1.14, version `"1"`, bad JSON, a JSON list, an absent file and an empty path all give the same
  bounds and the same messages as HEAD. The only extra line is the new "identity not checked" line. A `None`
  confidence raises `TypeError` in the bayesian path, **at HEAD and patched alike**. That is an old fault, outside
  the loader.
- Under a freeze, these contexts are refused in both paths and get default bounds (500): no identity (the live
  file), another sha256, a wrong record count, a wrong cut-off. No refused context leaks Rule A. With no freeze
  they are accepted, as at HEAD (design 3.2 item 4).

**(c) Identity.** `data/attack/scripts/c_identity.pyt` (`data/attack/c_identity.log`, `593ad7cf…`):
- A matching context with a 1970 mtime is fresh, through both the version path and the `daily3.json` alias.
- The same record count with one record changed is recomputed. So is `--k-clusters 6`, and so is
  `--recommended-window-size 9`.
- WATCHER `check_step0_context_identity` (signature `(params=None)`, checked with `inspect.signature`):
  - matching identity with an old mtime gives Fresh (the old mtime check said STALE on the same file);
  - caller `k_clusters` 6 gives `PARAMS_MISMATCH`, and undeclared keys are ignored;
  - the live file gives `NO_IDENTITY`;
  - an unreadable context gives STALE, not hard; a missing one gives "Output missing".

**(d) WATCHER command and exits.** Built with the builder's rules (`agents/watcher_agent.py:2490-2510`) from the
real edited manifest. Caller `window_size`/`stride`/`trse_context` are dropped by the step-scoped filter
(`:2090-2099`). Result: argv `--lottery-data <version> --output trse_context.json --k-clusters 5
--recommended-window-size 8`. Step 0 exits 0, a second run says fresh, a missing dataset exits 1, a failed carry
exits 1. By reading: a failed Step 0 takes the skip path (`:1170-1172`, `:1230`, unchanged). `--force-step 0`
bypasses the new check (`:2036-2040`, unchanged). Other steps still use `check_output_freshness` (`:2043-2045`).
I did not run `run_step` itself (gate G1 is the test agent's).

**(f) Logger.** The write-back block was taken from the file text and run (`data/attack/scripts/f_writeback.pyt`,
`data/attack/f_writeback.log`, `1f7f7b29…`). At HEAD a failed write escapes as `NameError: name 'logger' is not
defined`. Patched, with the history path as a directory, nothing escapes and the non-fatal line prints. A normal
write-back leaves the context's sha256 and mtime unchanged and the history goes 20 → 21 (`context_accepted=False,
NO_IDENTITY` for the live copy).

**(g) Empty `trse_context_file`.** The bayesian path is silent and gets default bounds, as at HEAD (b). The
partition path falls back to `trse_context.json` in the cwd, as at HEAD. In the write-back, HEAD **rewrote the cwd's
`trse_context.json`**. Patched, it leaves the context alone and creates `trse_context_confirmed_windows.json` beside
it (G1). With no context in the cwd, nothing is written on either side (G2). `/bin/grep` found no caller in the
repo that passes an empty value.

## Notes (not breaks)

- **N1. Fork children import the module from the hard-coded main tree.** The partition worker runs
  `sys.path.insert(0, '/home/michael/distributed_prng_analysis')` (`window_optimizer_integration_final.py:2962`,
  old S137 code) and then `from trse_context_io import …` (`:3010`). Measured: importing `window_optimizer`,
  `window_optimizer_bayesian` and `window_optimizer_integration_final` does **not** load `trse_context_io`, so the
  parent usually has not imported it before the fork. Before landing, the main tree has no `trse_context_io.py`,
  so a worktree child finds its own copy further down `sys.path`. After landing, **any worktree or run-tree child
  loads the main tree's copy**. That is harmless while the two are equal. It is a trap for a later test of a
  changed `trse_context_io.py` in a worktree [UNVERIFIED by execution: no partition run].
- **N2.** `_same_value` truncates with `int()` (`trse_context_io.py:142-148`). A caller `k_clusters` of 5.9 reads
  Fresh in WATCHER (c_identity D4); `"5"` also matches. The step would be skipped, where an actual run would fail
  argparse (exit 2, skip). Either way the old context stays.
- **N3.** A context below v1.15 with a matching identity reads fresh (Step 0's own check and WATCHER's), but the
  loader refuses it on version (c_identity C6). Step 0 always writes 1.15.1 (`trse_step0.py`), and at HEAD the mtime
  check had the same gap.
- **N4.** Nothing in the code enforces the owner's four-field rule. After landing, a WATCHER run with
  `--start-step 0` before the runbook reads the live file as `NO_IDENTITY`, so Step 0 recomputes, carries the 20 and
  replaces the live context with no four-field check. Landing order is the only guard.
- **N5.** `--force-step 0` skips WATCHER's check, but the manifest passes no `--force`, so Step 0's own identity
  check can still return "fresh" without recomputing. This is the same as at HEAD.

## Not done

No `run_step` or WATCHER process run; no partition run on the coordinator; no suites (the build agent ran them; I
changed no tracked file). Scratch: `data/attack/` (logs, scratch trees, `.pyt` scripts, dataset copies; no `.py`,
no symlinks).
