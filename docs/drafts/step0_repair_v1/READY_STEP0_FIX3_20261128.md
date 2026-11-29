# READY: Step 0 (TRSE) repair, fix pass 3 (Beta R2 findings 2-5, Q1.3, Q5; attack 3 N2, N3)

Team Alpha build agent, 2026-11-28. Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-152946-s6i_step0fix3`, on
`5c0e8d2` plus the FIX2 landing set. **Nothing was committed or pushed. No pipeline, WATCHER or real Step 0/Step 1
run touched the main tree. No relay was run. No GPU (`CUDA_VISIBLE_DEVICES=""` on every python command). No rigs, no
ssh.** The main tree was only read. Its `optuna_studies/` listing and the sha256 of `trse_context.json`,
`daily3.json` and `daily3_current.json` were the same before and after the runs (`data/fix3/logs/main_before.txt` =
`main_after.txt`, `284ad0a3…`). Every repro dataset is synthetic. No draw values were printed.

## Prior record

### Searches run

1. Reused, not redone: the Prior record sections of `READY_STEP0_FIX2_20261128.md` (searches 1-3), attack 3
   (`ATTACK3_STEP0_REPAIR_20261128.md`, searches 1-2), and Alpha's R2 reply
   (`docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R2_ALPHA_REPLY.md`, S1-S5).
2. Added, in the main tree, scope
   `SCOPE="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/"`:
   - S1 `/bin/grep -rIlE 'context_lock|context lock|undo-interrupted|undo_interrupted|Interrupted run|resolve_step0_invocation|Step0InvocationError' $SCOPE`: no hits.
   - S2 `/bin/grep -rIlE 'X-STEP0-TRSE-REPAIR' $SCOPE logs/e2e_session`: 6 files, the R1/R2 request, reply and
     reviews, `docs/exchange/DEFERRED.md:28` and `docs/exchange/LEDGER.md:85-86`. All read.
   - S3 `/bin/grep -rIlE 'retire[ds]?.{0,40}(window_size|stride)|(window_size|stride).{0,40}retire' $SCOPE docs/TRSE_INTEGRATION_PLAN_S121.md`: no hits (the note did not exist).
   - S4 `/bin/grep -rInE 'get_step_io_from_manifest' $SCOPE`: `docs/CHAPTER_12_ADDENDUM_PHASE1_v1_1_2.md:56-58,183-185`,
     `docs/PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_0.md:120`, `_v1_1.md:357`, `docs/CHAPTER_3_ALIGNMENT_AUDIT.md:1014`.
     Read: they describe the helper; none decides its behaviour on a bad pointer.
   - S5 `ls logs/e2e_session | /bin/grep -iE 'step0|trse'`: the 4 files the R2 reply lists.
3. Read in full: `X-STEP0-TRSE-REPAIR_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md`, `_R2_ALPHA_REPLY.md`,
   `from_beta/X-STEP0-TRSE-REPAIR_R2_BETA_REVIEW.md`, `ATTACK3_STEP0_REPAIR_20261128.md`, `READY_STEP0_FIX2_20261128.md`,
   `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:45-79`, `docs/DATASET_PUBLICATION_SCHEMA_v1.md:23-31,98-115`,
   `docs/CLAUDE_CODE_INSTRUCTIONS_PHASE_6_P0_5_IMPLEMENTATION.md:40-60,80-92`, main
   `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt` (items 1-5).

### Documents that decide or record this subject

| Doc | Where | What |
|---|---|---|
| Beta R2 review | Findings 1-5, Q1.3, Q5 | the items fixed here |
| `docs/exchange/DEFERRED.md` | `:28` | R2 Q4 (finding 4) deferred as THEORETICAL; the lead asked for it fixed here |
| owner ruling | `OWNER_RULING_step0_build_20261128.txt` items 1-5 | design as written; four-field landing refresh; Beta after the build |
| runtime dataset contract | `:45-79` | freeze at run start; absolute version path; fail before dispatch |
| publication schema | `:23-31,98-115` | pointer replaced atomically; version files immutable |
| P0.5 brief | `:40-60` (items 1-8, 2.1), `:80-92` (section 4) | resolve once; dispatch the absolute path; preflight and dispatch must use one resolution |
| attack 3 | N1, N2, N3 | N1's checksum idea is replaced by item 3; N2 is item 5; N3 is item 2 |
| `DOC_UPDATES_STEP0_20261128.md` | item 7 (`:50-69`) | the drafted S121 retirement note, applied as item 6 |

### Labels

| Item | Label |
|---|---|
| 1. One resolved Step 0 invocation for freshness and dispatch (Beta F2) | ALREADY RECORDED as a finding (Beta R2 F2); the fix is NEW |
| 2. Clean P0.5 refusal on a bad pointer on Step 0's path (Beta F3, attack 3 N3) | ALREADY RECORDED (Beta R2 F3; attack 3 N3); fix NEW |
| 3. Context lock, Step 0 carry→replace and landing carry→undo (Beta F4) | ALREADY RECORDED (Beta R2 F4; DEFERRED `:28`); fix NEW. Replaces attack 3 N1's checksum idea |
| 4. Pointer recheck before the swap (Beta F5) | ALREADY RECORDED (Beta R2 F5); fix NEW |
| 5. Interrupted-run message, `--undo-interrupted`, runbook section (attack 3 N2) | ALREADY RECORDED (attack 3 N2; Beta R2 Q4); fix NEW |
| 6. S121 retirement note (Beta Q1.3) | ALREADY RECORDED (`DOC_UPDATES_STEP0_20261128.md` item 7) |
| 7. New gates (Beta Q5) | ALREADY RECORDED (Beta R2 Q5); gates NEW |
| Generic (non-Step 0) path raises on a bad pointer | ALREADY RECORDED (Beta R2 F3: "Base's generic freshness path shares this behavior"); recorded, not changed |
| Success check reads the manifest's `success_condition`, not an output override | NEW note; base behaviour, not changed |
| chapter1 suite 11/12 (M2) | ALREADY RECORDED (FIX2 Runs; READY_STEP0_SYNC section 5). A status |
| Anything that changes a ruling | none |

### Not searched

The host outside `/home/michael/tfm_worktrees`, `/mnt/scratch` and the main tree; ser8 archives; the private repository;
project files that are not in the repository (including `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`); chat
with the owner. The design `step0_design_v1.md` was not reread.

## Set-up

- Copied all 38 files in `/home/michael/tfm_worktrees/_land_step0_v1/FILES.txt` with `cp -p`. sha256 before (base
  or ABSENT), source and after are in `fix3_copyin_sha256.txt`: 38/38 source = after.
- Repros and mutants ran in clones outside the repo, under `/mnt/scratch/tfm_worktrees/sub/s6i_scratch/`:
  `before` (5c0e8d2 + the FIX2 code files, with this pass's test file copied in to drive it), `clone` (5c0e8d2 + this
  pass; takes the mutants), `control` (clean 5c0e8d2, for chapter1). All three can be deleted.

## The fixes

Repro script `fix3_repro_beta_cases.pyt.txt` (run with `python3 -I -B <script> <tree>`), output
`fix3_repro_outputs.txt`. "Before" is the FIX2 code; "after" is this pass.

### 1. WATCHER judged one Step 0 input/output and dispatched another (Beta F2, LIVE)

- **Cause.** FIX2 `check_step0_context_identity` (`_land_step0_v1/agents/watcher_agent.py:1003`) took the output and
  input from `get_step_io_from_manifest(0)` (`:1015`) and always compared against the frozen pointer dataset
  (`:1045`). Caller overrides reached only the two analysis params. `run_step` built the command from a separate
  merge (`:2133` on), so `lottery_data` and `output` overrides went into argv but not into the check.
- **Fix.**
  - New `resolve_step0_invocation(params, manifest_path)` (`agents/watcher_agent.py:1016`) resolves Step 0's
    invocation once: manifest `default_params`, caller params for declared keys, `output_file` dropped, as
    `run_step` merges; then the P0.5 freeze (`:1060`) before any freshness decision, and the P0.5 rewrite of every
    dataset key to the frozen absolute path; dataset and output paths made absolute against `REPO_ROOT` (`:1069`).
  - `check_step0_context_identity(params=None, invocation=None)` (`:1085`) now reads the context at the
    invocation's output and compares it with the invocation's dataset: the frozen identity when that is the frozen
    file, else `dataset_identity` of the explicit file (`:1124`), as `trse_step0.py` itself does.
  - `run_step` resolves it once for Step 0 (`:2120-2137`), passes it to the check (`:2146`) and builds the command
    from the same `final_params` (`:2241`). The later P0.5 block still runs (fleet check, provenance); on this
    already-frozen absolute path it changes nothing.
- **Before/after** (`fix3_repro_outputs.txt`, F2 rows):

| Beta case | Before | After |
|---|---|---|
| 1. explicit dataset B, A context | skipped, 0 dispatches | dispatched once, argv dataset = B |
| 2. explicit dataset B, B context | dispatched (WATCHER said stale) | skipped, 0 dispatches |
| 3. output override to a missing file | skipped | dispatched once, argv output = that file |

- **Changed on purpose:** the dispatched `--output` is now the absolute path the check read (`<REPO_ROOT>/trse_context.json`),
  not the bare `trse_context.json`. G1 now asserts that. The dataset was already absolute.

### 2. A bad pointer gave a traceback on Step 0's freshness path (Beta F3, attack 3 N3)

- **Cause.** FIX2's check called `get_step_io_from_manifest(0)`, which freezes through `p05_resolve_dataset_path`
  (`agents/watcher_agent.py:962`) and raises `PointerResolutionError`; the check caught only `ValueError`.
- **Fix.** Step 0's path no longer calls `get_step_io_from_manifest`. The resolver wraps the freeze and rewrite in
  `except Exception` (`:1065`) and raises `Step0InvocationError(p05=True)`. `run_step` returns the same P0.5 block as
  the later gate, `blocked_by: dataset_authority_p0_5`, error `DATASET_AUTHORITY_P0_5: …` (`:2127-2133`), before the
  force check, so a forced Step 0 gets it too. Called alone, the check returns
  `(False, "HARD: DATASET_AUTHORITY_P0_5: …", True)` and does not raise.
- **Before/after** (F3 rows; no prefreeze, WATCHER resolves the pointer itself): missing pointer and non-JSON pointer,
  before: `PointerResolutionError` out of `run_step`; after: `blocked_by=dataset_authority_p0_5`, 0 dispatches. The
  gate also covers a pointer with missing fields and a pointer naming a missing version file, forced and not.
- **Recorded, not changed (generic path).** For the other steps, `check_output_freshness` → `get_step_io_from_manifest`
  still raises `PointerResolutionError` on all four bad pointers (G5-pointer detail line:
  `{'missing': 'PointerResolutionError', 'notjson': …, 'nofields': …, 'novfile': …}`). Same as base (Beta R2 F3).

### 3. Step 0 could carry, then replace the context inside the landing's carry-to-undo gap (Beta F4)

- **Cause.** Step 0 held only the history lock, and only inside the carry (`trse_context_io.py` `_history_lock`). FIX2
  `trse_step0.py:905` carried and `:915` replaced with nothing held between. The landing's undo then moved the
  history out after that Step 0 had replaced the legacy context.
- **Fix.**
  - New `context_lock_path` / `context_write_lock` (`trse_context_io.py:362,368`): an exclusive flock on
    `<context>.lock`, a separate file from the history lock (the carry takes the history lock inside it). Created on
    first use, never removed. Git-ignored (`.gitignore:51`, `trse_context*.json.lock`).
  - Step 0 holds it from its carry through its replace (`trse_step0.py:907-919`).
  - The landing takes it first (`scripts/step0_landing_refresh.py:470`, `take_context_lock` `:241`, 60 s), before it
    reads the live context or the history precondition, and releases it last, after the undo (`:696`). This is wider
    than "carry through undo": it also stops a Step 0 that carried before the landing started from being undone by it
    (that case now stops at the history precondition). The busy check also watches the context lock (a waiting Step 0
    holds it open).
- **Before/after** (F4 row; a real Step 0 started after the landing's carry, at the swap's temp file; the landing then
  stops): before: that Step 0 finished inside the gap, tree history **none**, evidence 20, live context 0 entries
  (Beta's result). After: it waited on the context lock, then carried and replaced after the undo: **tree history
  20**, evidence 20, live context 0.
- Attack 3 N1's checksum recheck was not added (replaced by this, as the brief says).

### 4. A pointer move during candidate analysis was caught only after the swap (Beta F5)

- **Cause.** FIX2 compared the candidate with the pointer read at the start and re-resolved only after the replace
  (`_land_step0_v1/scripts/step0_landing_refresh.py:462`).
- **Fix.** `pointer_identity(root)` (`:263`) reads `daily3_current.json` fresh (no freeze). Just before `os.replace`,
  after the temp copy check, it must equal the first read on `sha256`, `record_count`, `version_id`, `filename`,
  `last_draw` (`:603-611`; first read `:510`). Else `STOP` before the swap, exit 1, temp file removed, undo runs. The
  after-swap refreeze (`:633`) stays, so a move after this line still gives exit 3.
- **Before/after** (F5 row, pointer advanced after the Step 0 child returned): before: exit 3, live replaced, the
  stop was the after-check; after: exit 1, `STOP check failed: pointer still names the dataset Step 0 used, just before
  the swap (then …005Z-…, now …009Z-…)`, live byte-identical, history in the evidence folder. Gate L-ptr also drives a
  move after the swap: exit 3, 20 entries kept.

### 5. Interrupted run: message and runbook (attack 3 N2, Beta Q4)

- **Cause.** After a SIGKILL or an exit 3, a rerun said only "if it exists a Step 0 or Step 1 write ran since
  landing" (FIX2 `:318`), the wrong cause. The runbook had no killed-run case.
- **Fix.**
  - When the history file exists at the precondition, the rerun logs what the newest
    `logs/e2e_session/step0_landing_refresh_*` run left (`last_landing_state`, `:271`; call `:474-476`): no RESULT
    line = killed, with the exact `--undo-interrupted <folder>` command; exit 3 = "landing is done but not verified …
    do not rerun".
  - New `--undo-interrupted EVIDENCE_DIR` (`:420`, `undo_interrupted` `:304`). Under the context lock it changes
    nothing (exit 1, `UNDO REFUSED`) unless that run's `refresh.log` has no RESULT line, the live context still has
    that run's `before.sha256`, and the history file exists. Then it uses the same `undo_this_run` (history lock;
    only all-carried files) and writes `UNDO_INTERRUPTED.txt`.
  - The exit-3 RESULT line now says the landing is done but not verified and not to rerun (`:690-692`). The docstring
    covers SIGKILL and the locks.
  - Runbook: new paragraph on the two guards (`RUNBOOK_…:73`), exit table rows (`:103-104`), stop rules, and the new
    section "Interrupted run" (`:126`): the four states, how to tell them apart (`sha256sum` against
    `before.sha256` / `candidate.sha256`, `grep RESULT`), and the exact command for each.
- **Before/after** (gate L-kill): before: the rerun message names the wrong cause and there is no undo command
  (`data/fix3/logs/before_run.txt`, L-kill FAIL); after: SIGKILL after the carry → rerun names the killed run and the
  command → `--undo-interrupted` exit 0 → plain rerun exit 0 with 20 entries; it refuses a finished run and a
  replaced context; after exit 3 the rerun says done-not-verified and stops.

### 6. S121 retirement note (Beta Q1.3)

- `docs/TRSE_INTEGRATION_PLAN_S121.md:75-80`: the dated note drafted in `DOC_UPDATES_STEP0_20261128.md` item 7,
  word for word, under the §2.B block. `:14`: "(superseded 2026-11-28: freshness is by `context_identity`, not
  mtime)". The plan is otherwise unchanged. Citations checked: `trse_step0.py:110-114` is `SCALES`;
  `agent_manifests/window_optimizer.json:262` is Step 1's `trse_context`. Added to the landing list.

### 7. Gates (Beta Q5)

New, in `tests/test_step0_trse_repair.py` (listed in `GATES` at the end):

| Gate | Binds |
|---|---|
| G5-override (`:2088`) | Beta cases 1-3, a relative output override read by the check, a forced run's argv with the absolute output; each arm checks the decision and the argv |
| G5-pointer (`:2156`) | missing, non-JSON, missing-fields and missing-version-file pointer, no prefreeze, forced and not: P0.5 block, 0 dispatches, no traceback; a good pointer freezes and skips; records the generic helper |
| L-ptr (`:2183`) | pointer move before the swap: exit 1, live identical, 20 to evidence; after the swap: exit 3, 20 kept |
| L-lock (`:2208`) | Beta's interleaving with a real Step 0 started at the swap's temp file; 20 entries stay in the tree |
| L-span (`:2328`) | Step 0's context lock is held at its carry and at its replace, free after |
| L-kill (`:2242`) | SIGKILL and exit-3 messages, `--undo-interrupted` and its two refusals, rerun |

Harness changes: `WATCH_CHILD` accepts `-` for no prefreeze and an optional probe (`:434`); `expected_argv` takes the
output (`:596`); G1 expects the absolute output; `LAND_CHILD` gains `ptr_before`, `ptr_after`, `step0_in_gap`,
`sigkill`. No existing gate was loosened.

## Mutant table

Runner `fix3_mutant_runner.py.txt`; results `fix3_mutants_result.txt` (three runs; the last run of each mutant
counts). The clone was restored byte for byte after each run.

| Mutant (a weaker fix) | Result | Killed by |
|---|---|---|
| W1 freshness ignores the caller's dataset | KILLED | G5-override |
| W2 command not built from the resolved invocation | KILLED | G1, G5-override |
| W3 freshness reads the manifest output, not the override | KILLED | G5-override |
| W4 an explicit dataset judged by the frozen identity | KILLED | G5-override |
| W5 resolver catches only `ValueError` | KILLED | G5-pointer |
| W6 P0.5 failure returned as a freshness hard failure | KILLED | G5-pointer |
| W7 invocation resolved only when not forced | KILLED | G5-override |
| W8 output not made absolute | KILLED | G1, G5-override |
| W9 dataset not P0.5-rewritten before the check | KILLED | G1, G5-override |
| L1 Step 0 takes no context lock | KILLED | L-lock, L-span |
| L1b Step 0 replaces after releasing the lock | KILLED (run 3; **survived** L-lock alone in runs 1-2, so L-span was added) | L-span |
| L2 landing opens the lock but never locks it | KILLED | L-lock |
| L3 landing releases the lock right after the carry | KILLED (run 2; **survived** run 1, when the gate started the outside Step 0 inside the carry; the hook was moved to the swap) | L-lock |
| L4 no pointer recheck | KILLED | L-ptr |
| L5 recheck reuses the first read | KILLED | L-ptr |
| L6 rerun does not say what the last run left | KILLED | L-kill |
| L7 `--undo-interrupted` skips the live = before check | KILLED | L-kill |
| L8 `--undo-interrupted` skips the RESULT-line check | KILLED | L-kill |
| L9 exit-3 rerun not named done-not-verified | KILLED | L-kill |
| L10 context lock = history lock file (two flocks, deadlock) | KILLED | L1, L-lock (ERROR: child timeouts) |

**20 of 20 applied mutants killed.** L1b cannot hurt the landing (the landing holds the lock from its start, so a
Step 0 that carried earlier stops it at the history precondition); it still breaks the stated rule, so it has a gate.

## Runs

| Suite | Result |
|---|---|
| `tests/test_step0_trse_repair.py`, full, final | **44/44 PASS** (43 gates + HYGIENE), `COMPLETION SENTINEL: PASS`. `fix3_suite_run_44of44.txt` (`e11b0d99…`). First full run before the last test edits: 43/43 (`data/fix3/logs/suite_full_run1.txt`) |
| `tests/test_watcher_safety_repairs.py` | COMPLETION SENTINEL: PASS (`3cd79dd4…`) |
| `tests/test_step1_screen.py` | COMPLETION SENTINEL: PASS (`783310ce…`) |
| `tests/test_window_anchor_brief2.py` | COMPLETION SENTINEL: PASS (`7def9075…`) |
| `tests/test_miner_skip_switch.py` | 32/32 gates PASS; 48/48 mutants KILLED; RESULT: PASS (`cd5d5fff…`) |
| `tests/test_chapter1_p0_corrections.py` | with copies of the three dataset files at the root (removed after): **11/12, only M2 red**; clean 5c0e8d2 control: same verdict lines (diffed). Status, ALREADY RECORDED (`78b1cd12…`, control `bdc5d518…`) |

The five suites ran one after another (`data/fix3/logs/five_suites.sh.txt`). They left caches, `logs/`,
`dataset_provenance/` and `prng_analysis.db` in the worktree (all git-ignored); I removed them before the final run.

- **Rule A byte-identical to 5c0e8d2.** The three window optimizer files are byte-identical to the FIX2 set (not
  touched); G9-diff PASS in the final run.
- **Names and signatures.** All kept. `check_step0_context_identity(params=None, invocation=None)` gains one optional
  keyword; `run_step`, `main(argv=None)`, `running_in_tree(root, watched=())`, `undo_this_run`, `move_file` unchanged.
  New: `resolve_step0_invocation`, `Step0InvocationError`, `STEP0_IDENTITY_PARAM_KEYS`, `context_lock_path`,
  `context_write_lock`, `take_context_lock`, `pointer_identity`, `POINTER_IDENTITY_KEYS`, `last_landing_state`,
  `undo_interrupted`, flags `--undo-interrupted` and `--lock-timeout` (hidden; tests).
- `find data -name '*.py'` is empty; no symlinks under `data/`.

## Notes (not changed)

1. **Success check vs output override.** `evaluate_results` checks the manifest's `success_condition`
   (`trse_context.json`, `agents/watcher_agent.py:1286-1295`), not an overridden output. With an output override, a
   good Step 0 run is judged on the default file. Base behaviour; Step 0 is `skip_on_fail`. Not in this pass's scope.
2. **Generic path.** Item 2's recorded base behaviour for the other steps.
3. **Step 0's lock open can fail** (unwritable output directory): Python error, exit 1, context not written; before,
   `save_context` would have failed the same way.

## Open, for the lead

1. **This code changed after attack 3.** CLAUDE.md asks for an attack agent that did not write the code before the
   next Beta round. Changed: WATCHER Step 0 path, `trse_step0.py` lock, `trse_context_io.py` lock, landing script
   (lock, pointer recheck, interrupted run).
2. `/home/michael/tfm_worktrees/_land_step0_v1/FILES.txt` was not edited. The list below adds
   `docs/TRSE_INTEGRATION_PLAN_S121.md`, this report and six `fix3_*` files.
3. A new lock file `trse_context.json.lock` will appear in the main tree on the first Step 0 or landing run.

## Landing file list (sha256 now)

Owner-by-hand files (owner_land): `agents/watcher_agent.py`, `agent_manifests/trse.json`.

| File | Status | sha256 |
|---|---|---|
| `agent_manifests/trse.json` | as FIX2 | `d668087ad9838f663874b0889fec019fd427bfcfe376051b3accb8efbd948352` |
| `agents/watcher_agent.py` | CHANGED this pass | `5319a6bdb232e79a4217f7df949b213632216b96fd3c160b72e59ecdfcf1a49c` |
| `docs/drafts/step0_repair_v1/ATTACK2_STEP0_REPAIR_20261128.md` | as FIX2 | `f66f7f0eac65a5961419b8129a46fadb63a0dbf6efb5d33f4a8f16e5e6f15a80` |
| `docs/drafts/step0_repair_v1/ATTACK3_STEP0_REPAIR_20261128.md` | as FIX2 | `43e3773d76643c0436dc97920c7d7ff7fe061bddad19fd5e88a7a5bbc2cfce69` |
| `docs/drafts/step0_repair_v1/ATTACK_STEP0_REPAIR_20261128.md` | as FIX2 | `a619e45fed06f6ca486dd560a33904fbbf726061a5b5fb5bd0c08a782199a3b8` |
| `docs/drafts/step0_repair_v1/DOC_UPDATES_STEP0_20261128.md` | as FIX2 | `050a3e3486d042c81367ee9736af16846c66711807fac6fde97493fd54eff315` |
| `docs/drafts/step0_repair_v1/fix2_copyin_sha256.txt` | as FIX2 | `2d19f8ccdb3f011297f6623389eb3c1298fdb9327776b859031a006055c62de5` |
| `docs/drafts/step0_repair_v1/fix2_mutant_runner.sh.txt` | as FIX2 | `3392bb303c822efe3510187abdf373b0f9bab4fcb866b72c8d334dc0fceb48f7` |
| `docs/drafts/step0_repair_v1/fix2_mutants_result.txt` | as FIX2 | `42bf021e206f6e73e47bd968b62e0de6864bae3ab8c4652b054c503e70170761` |
| `docs/drafts/step0_repair_v1/fix2_repro_mktree.pyt.txt` | as FIX2 | `e4749863bfc20b16478c1a1984d7da205dd4e5323f8af1afc612709d357656fd` |
| `docs/drafts/step0_repair_v1/fix2_repro_outputs.txt` | as FIX2 | `932d2fa7f288c790831e20984474f4c5894476bef8c865cea0e6c919e1f03de2` |
| `docs/drafts/step0_repair_v1/fix2_repro_r1_step0_one_read.pyt.txt` | as FIX2 | `e77f91ba3e148f4e993691c510fdcd1d86030822b31b0bae392cd37e8b0e2bb2` |
| `docs/drafts/step0_repair_v1/fix2_repro_r4_busy.sh.txt` | as FIX2 | `450179c8f365b6a75e7c7656a28ff7262e9e60c919125cced647742f417a714a` |
| `docs/drafts/step0_repair_v1/fix2_repro_r_land.pyt.txt` | as FIX2 | `a3ab0423071d5cdc4772811e88875d518f3856cb0ae582a28e1d5038cc71bd54` |
| `docs/drafts/step0_repair_v1/fix2_repro_run_landing_repros.sh.txt` | as FIX2 | `9c18b90524400a580615b9515a00a8d3b4a914788031f5e06629492e1718bbd0` |
| `docs/drafts/step0_repair_v1/fix2_suite_run_38of38.txt` | as FIX2 | `f70a3044493afbe850e613d40478a8083ec2e85dca1dab6142fab3fd40433257` |
| `docs/drafts/step0_repair_v1/mutant_runner.py.txt` | as FIX2 | `c34d435e8d76e9f2d46784034d7f1c97e64a2dd6dbf2d907e5103db3b539be87` |
| `docs/drafts/step0_repair_v1/mutant_runner_sync.py.txt` | as FIX2 | `4105653b8a4bfa747e12ee54f7c1f814239f8796d205b6f9a18e59112940b0e7` |
| `docs/drafts/step0_repair_v1/mutants_result.txt` | as FIX2 | `97a4f53adc4493017ba8b5164c5cbb70495c515350e586319a4f12815b45355c` |
| `docs/drafts/step0_repair_v1/READY_STEP0_CODE_20261128.md` | as FIX2 | `64b515c61ea615c71457379833365573d41f9738e1022b94292935d8dddcab9c` |
| `docs/drafts/step0_repair_v1/READY_STEP0_FIX1_20261128.md` | as FIX2 | `fbb2026c9250652cda117651659d8a5ed35352a2f44c9397f4ab48bce73fd8c1` |
| `docs/drafts/step0_repair_v1/READY_STEP0_FIX2_20261128.md` | as FIX2 | `b85d2e366da57262a1d55c07e26cb85af6870a3a6dcaace7f59751fe193c3671` |
| `docs/drafts/step0_repair_v1/READY_STEP0_SYNC_20261128.md` | as FIX2 | `a4d1eba3120263fc88bc5e8b4f7f9e9098a2067128b4ba85d8e81ffa88031170` |
| `docs/drafts/step0_repair_v1/READY_STEP0_TESTS_20261128.md` | as FIX2 | `5587e4972d953b19c7ad4e60736ea41bfeaa7b1f5522f436be0154ee94d14a83` |
| `docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.md` | CHANGED this pass | `feb4c10ad00dbdc45df91cd0b3629e21cfbcd55fcf8dc7864243dfe3823579cb` |
| `docs/drafts/step0_repair_v1/sync_copyin_sha256.txt` | as FIX2 | `914a26287e40b08906670693f11ff990a92b4b24f2cc7c6fd423ef268a0b6f9f` |
| `docs/drafts/step0_repair_v1/sync_mutants_result.txt` | as FIX2 | `e4ee1d78585b6e8baad31827dba3f775957011041fa68ab9db4f4f2421153a8d` |
| `docs/drafts/step0_repair_v1/sync_rule_a_bytes.txt` | as FIX2 | `f4a6f01f62a9d0ff5ff665229f8828965d30ea825cd649b27075c5531ea52cb8` |
| `docs/drafts/step0_repair_v1/sync_run_fixed_30of30.txt` | as FIX2 | `1976e61779993a2f9839c9be67d40ada9d484af5c289a3e0de1da74f551a5433` |
| `docs/drafts/step0_repair_v1/sync_run_on_5c0e8d2_3of30.txt` | as FIX2 | `eb2a2246043b0f0a830c5f90e7b74bf4ce2e14dfc447e46ab288591eaf278139` |
| `.gitignore` | CHANGED this pass | `113b444595b4d2f946c0208daa59bff4b4fdfef5183add03aa3db1d786963f70` |
| `scripts/step0_landing_refresh.py` | CHANGED this pass | `07c1bf1c79af76873ac9f7536795e0613a603eeb0bcee070dd5fc6a50401f266` |
| `tests/test_step0_trse_repair.py` | CHANGED this pass | `74a71d8cd4ccbb488a88934f6881584fef14bee3de2c4da244e588423ee4b23c` |
| `trse_context_io.py` | CHANGED this pass | `b6a216ccda8f7e6bb3fb967f2c5465a11d9c47e8eece131505e7fd2d2c0eadb4` |
| `trse_step0.py` | CHANGED this pass | `41e3cb8789a6eb51d02c51d69d3b87e41fa00d284a3f53f0652c86fec057d457` |
| `window_optimizer_bayesian.py` | as FIX2 | `c0f5dec9805e417ee3e0abda5cba86edcf0e3ae53983a4b1343a4ebb12423ad6` |
| `window_optimizer_integration_final.py` | as FIX2 | `37c2b7b4107587fe9eb503d9d859396f067ad11931ca62deb35248b00647aa09` |
| `window_optimizer.py` | as FIX2 | `32a372579085d2eb29b3440f031e830896110b1b200cfb85cbd0673ac5b872ec` |
| `docs/TRSE_INTEGRATION_PLAN_S121.md` | tracked file, modified; new to the landing list (Beta Q1.3) | `6cd01e899484b3afb4fbe1cde5652f2ae76efd3768399e1e1dc7051faecaa66b` |
| `docs/drafts/step0_repair_v1/fix3_copyin_sha256.txt` | new this pass | `73c6aaa2cac43c43265bd74c02e01705975715252b1a57165268c65868a263c7` |
| `docs/drafts/step0_repair_v1/fix3_mutant_runner.py.txt` | new this pass | `b1839134fd216acd9a504bbd6c9727aa2d2dfd5a6ab4c76b6418c40975ddd028` |
| `docs/drafts/step0_repair_v1/fix3_mutants_result.txt` | new this pass | `67252fca7fa960c05b1244b5bd4586540a1c18d4ee70e386cb1e01b0ceeb6154` |
| `docs/drafts/step0_repair_v1/fix3_repro_beta_cases.pyt.txt` | new this pass | `5b0a608969a8ab56fa05e6e9ca4e7b5903a37ccd8736bf69617a37875421ea07` |
| `docs/drafts/step0_repair_v1/fix3_repro_outputs.txt` | new this pass | `310bdaece419a5265e98adfc8002b1050ba107e161052f34ed106bd26b203b5d` |
| `docs/drafts/step0_repair_v1/fix3_suite_run_44of44.txt` | new this pass | `e11b0d995db8a2f77dc27a316f6e76995274898434f000498fc5320142a008f7` |
| `docs/drafts/step0_repair_v1/READY_STEP0_FIX3_20261128.md` | new (this report) | (not self-hashed) |

Not for landing: `data/fix3/` (logs, sha256 above in the Runs table) and the scratch clones.
