# READY: Step 0 (TRSE) repair, code (first piece of to-do item 6)

Team Alpha build agent, 2026-11-28. Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-114533-s6a_step0code`,
HEAD `5c0e8d2`. **Nothing was committed or pushed. No pipeline, WATCHER, Step 0 or Step 1 run against the
main tree. No GPU (`CUDA_VISIBLE_DEVICES=""` on every python command), no rigs, no ssh, no relay.** The
main tree was only read. Build of design `/home/michael/tfm_worktrees/_review/step0_design_v1.md` section 3.1
to 3.7 (F2-A with F3-A), per the owner rulings of 2026-11-28 given in the brief.

## Prior record

### Searches run

1. Reused: the design's Prior record (`step0_design_v1.md:7-70`) and the record
   `docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md:9-28` (catalog, `TB_RULING_*`, `docs/exchange/`
   in both trees, `LEADS`, `BACKLOG`, `TODO_CONSOLIDATED`, `*_AUDIT.md`, `docs/drafts/**`, owner rulings, git
   history). Not redone.
2. `/bin/grep -rIlE 'trse_context_io|context_identity|trse_context_confirmed_windows|check_step0_context_identity|load_accepted_context'`
   over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
   docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` and the main tree's
   `docs/exchange/`: no hits.
3. `/bin/grep -rIlE 'step0|Step 0 \(TRSE\)|trse'` over both `docs/exchange/`: no hits.
   `ls logs/e2e_session | grep -i 'step0|trse'` (main): the two Beta position files and
   `OWNER_DIRECTION_step0_before_item6_20261128.txt`.
4. `git diff --stat f0d99df 5c0e8d2 -- trse_step0.py window_optimizer.py window_optimizer_bayesian.py
   window_optimizer_integration_final.py agents/watcher_agent.py agent_manifests/ miner/dataset_authority.py
   tests/test_chapter1_p0_corrections.py chapter_13_triggers.py`: empty (no code drift).
5. Line checks of every file:line the design cites (section "Drift" below).
6. `/bin/grep -rIln "confirmed_windows" docs --include=*.md`; `grep -n` over `docs/TRSE_INTEGRATION_PLAN_S121.md`
   for `window_size`, `stride` (for the doc note).
7. `/bin/grep -rIln "re-permit --strategy random\|mutant still gated random" docs logs`;
   `/bin/grep -rIn test_chapter1_p0_corrections docs/*.md` (for the M2 failure).

### Documents that decide or record this subject

| Doc | Where | What |
|---|---|---|
| design `step0_design_v1.md` | section 3, 4, 5 | the edits built here; gates G1-G10 |
| `docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md` | 3.1-3.3, 4 | F1 (a); F2 separate artifact; F3 in the same pass |
| (main) `logs/e2e_session/BETA_POSITION_step0_F1_20261128.txt` | `:2-3` | NO OBJECTION to removing the three keys; script unchanged for F1 |
| (main) `logs/e2e_session/BETA_POSITION_step0_F1_supplement_20261128.txt` | `:3-4` | do not remove `trse_context` from Step 1; document the retirement of the two controls (S121 plan) |
| `docs/TODO_CONSOLIDATED.md` | `:132`, `:133`, `:70`, `:211`, `:219` | this piece; the two switches (not here); logger; `confirmed_windows` analysis |
| `docs/CLAUDE_CODE_REPORT_RUN4_LAUNCH_PREP.md` | `:211` | `test_chapter1_p0_corrections` 11/12, mutant M2 (known status) |
| owner rulings 2026-11-28 | build brief | F2-A + F3-A in one landing; 50 cap; old run trees left; behaviour same; Rule A byte-identical; no hit-rate test; switches out; one landing refresh with a four-field check |

### Labels

| Item | Label |
|---|---|
| F1, F2-A, F3-A, identity block, logger, entry labelling | ALREADY RECORDED (design 3.1-3.7; owner ruling 2026-11-28) |
| Landing refresh runbook | ALREADY RECORDED (owner ruling 2026-11-28; design 7 Q1) |
| Retirement note for `window_size`, `stride` | ALREADY RECORDED as a Beta condition (supplement `:4`); listed in `DOC_UPDATES_STEP0_20261128.md` |
| Interface additions (below: `log_prefix`, `params`, extra helpers and reasons, `legacy_carried_timestamps`) | NEW (build detail, within the design) |
| Dry-run result: Step 0 on the current version reproduces every regime key of the live context | NEW (measured on copies) |
| `test_chapter1_p0_corrections` M2 red | ALREADY RECORDED (`CLAUDE_CODE_REPORT_RUN4_LAUNCH_PREP.md:211`) |
| No `OWNER_RULING_*.txt` holds the 2026-11-28 Step 0 rulings yet (main `logs/e2e_session/`) | NEW (CLAUDE.md §1 rule 8; for the lead) |
| Anything that changes a ruling | none |

### Not searched

The host outside the two trees; ser8 archives; the private repository; project files not in the repo
(including `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`); Beta output not in `docs/exchange/from_beta/`;
other run trees' copies of `trse_context.json`.

## Interface changes the test agent must know (said first, as the brief asks)

Every name and positional signature of design 3.2 is kept. Additions only:

1. `load_accepted_context(path, log_prefix=None)`: **one optional keyword added.** `None` gives the bayesian
   path's messages exactly; a prefix such as `"[TRSE][P0]"` gives the partition path's messages exactly
   (`No context found — running with default bounds`, `Context version X < 1.15 — skipping bounds narrowing`,
   `Context load failed (non-fatal): ...`). Needed because the two old loaders print different text, and the
   owner asked for no change in behaviour.
2. `check_step0_context_identity(params=None)` in WATCHER: **one optional argument added**, so the identity
   check uses the same Step 0 params `run_step` will pass (manifest `default_params`, caller params for declared
   keys only). Called as `check_step0_context_identity(params)` for step 0 only
   (`agents/watcher_agent.py:2043-2045`).
3. Extra helper `frozen_dataset_identity(frozen)` (same shape as `dataset_identity`, from a `FrozenDataset`;
   reads first/last draw from the frozen file when the freeze carries none).
4. `context_matches` returns `(True, "MATCH")` on a match; one extra reason `RECORD_COUNT_MISMATCH` (reached
   only when sha256 matches but the count does not, i.e. a corrupted block). A block that is absent or has
   no `dataset` dict gives `NO_IDENTITY`.
5. `carry_legacy_windows` returns the number of entries added and raises on read or write errors. Carried
   entries are the old entry **plus** the keys `source: legacy_trse_context`, `record_kind`, and
   `dataset`, `context_generated_utc`, `context_dataset_sha256`, `context_accepted`,
   `context_refusal_reason` all null; every original key and value is unchanged. The history file also
   keeps `legacy_carried_timestamps` (outside the capped list), so a carry stays idempotent after the
   50-cap drops old entries. Without that list, every Step 1 write-back before the first refresh would
   re-add the legacy entries once the cap had dropped them.
6. New Step 1 entries carry `source: step1_write_back` besides the design's fields.

## Drift found (design at `f0d99df` against `5c0e8d2`)

- **Code: none.** All six code files, `miner/dataset_authority.py`, `chapter_13_triggers.py` and
  `tests/test_chapter1_p0_corrections.py` are unchanged between the two commits (search 4). Every code
  file:line I checked holds: `trse_step0.py:110-114`, `:221-227`, `:709`, `:784-800`, `:807-817`,
  `:824-844`, `:868`; `window_optimizer.py:1208-1237`, `:1660-1663`, `:2079-2099`, `:2121`;
  `window_optimizer_bayesian.py:36-58`, `:645-693`; `window_optimizer_integration_final.py:3002-3046`,
  `:3276`; `agents/watcher_agent.py:413`, `:424`, `:499`, `:914-997`, `:1116-1118`, `:1151-1185`,
  `:1981-2042`, `:2401-2450`, `:3846`, `:3976`; `miner/dataset_authority.py:228-251`, `:626-629`;
  `agent_manifests/trse.json:12-13`, `:17-21`; `agent_manifests/window_optimizer.json:262`;
  `agents/pipeline/pipeline_step_context.py:68-70`; `chapter_13_triggers.py:296`, `:455`;
  `tests/test_chapter1_p0_corrections.py:416-431`.
- **Small:** `run_pipeline` starts at `agents/watcher_agent.py:3035` (design `:3036`, the second line of the
  signature).
- **Docs (moved by commit `18e4347`):** `docs/TODO_CONSOLIDATED.md` logger table row `:209` → **`:211`**;
  Rules B and C `:216` → **`:218`**; `confirmed_windows` analysis `:217` → **`:219`**; new rows `:132`, `:133`.
  `docs/PIPELINE_BEHAVIOUR_MODEL.md` F1/F2 bullets are `:199-203` (design `:199-201`).
  `docs/PROJECT_FILE_CATALOG.md:259` holds.
- The `TODO_CONSOLIDATED.md:211` row's own citation `window_optimizer.py:1084` is stale (the call was at
  `:1237`). Listed in the doc note.

## What was built (design section, file, where)

| Design | File:line (worktree) | What |
|---|---|---|
| 3.1 F1 | `agent_manifests/trse.json:14-19` (`default_params`) | `window_size`, `stride`, `trse_context` removed; four params kept; `skip_on_fail` and everything else unchanged |
| 3.2 | `trse_context_io.py` (new, 367 lines) | `dataset_identity`, `build_context_identity`, `context_matches`, `load_accepted_context`, `history_path_for`, `carry_legacy_windows`, `append_history_entry`, `write_json_atomic` (+ `frozen_dataset_identity`). Stdlib only; looks up `miner.dataset_authority` in `sys.modules` (not imported), so a process that never froze a dataset is reported as "identity not checked"; version grammar imported from `miner/dataset_authority.py:77` |
| 3.3 | `trse_step0.py` | `:825-855` freshness by identity; `:878-882` `context_identity` added; `:884-896` carry before save (on carry failure: exit 1, context **not** overwritten); `:795-801` `save_context` via `write_json_atomic`, same printed line. Argparse unchanged |
| 3.4 | `window_optimizer.py:1208-1259` | same trigger and ten fields; context only read; carry then append to `history_path_for(_trse_path)`; entry gains `source`, `record_kind`, `dataset`, `context_generated_utc`, `context_dataset_sha256`, `context_accepted`, `context_refusal_reason`; printed line names the history file; `logger.warning` → flushed `print`. Cap 50 kept (in `append_history_entry`) |
| 3.5 | `window_optimizer_bayesian.py:35-50` | `_load_trse_context` a thin call, same signature; import failure prints today's "Could not load context" line |
| 3.6 | `window_optimizer_integration_final.py:3005-3014`, `:3042` | inline load replaced by the shared loader with `log_prefix=f"[TRSE][P{partition_idx}]"`; empty-path fallback to `trse_context.json` kept; old version test kept as a guard; absent-file `else` removed (the loader prints the same line); `except` unchanged |
| 3.7 | `agents/watcher_agent.py:1003-1054` new `check_step0_context_identity`; `:2041-2045` used for step 0 only | same triple and hard failures as `check_output_freshness`; compares with `p05_freeze_dataset()`; `--force-step 0` still bypasses (`:2036-2040`); nothing else changed |

**Rule A text:** `git diff -U0` hunks are at `window_optimizer_bayesian.py` old `:39-58` only and
`window_optimizer_integration_final.py` old `:3006-3011` and `:3041-3043` only. A byte comparison against
`git show HEAD:` of the bayesian block (`# [S121] TRSE Step 0 — Load regime context` to the `No context
found` line, 49 lines) and the partition Rule A block (`_regime_type = ...` to the `Rule A SKIPPED` print,
23 lines) gives **identical** for both (measured).

## Files changed, sha256

| File | sha256 |
|---|---|
| `trse_context_io.py` (new) | `47a7fcfc71fcbca9b7072b3bbf71bf233b9a9abbd8eb71a8149639ef026dc55b` |
| `trse_step0.py` | `d46d72b4a29d13675e553a8f76efb6bc9851bfcd24e3bd4b2e1fa9bdeb583085` |
| `window_optimizer.py` | `32a372579085d2eb29b3440f031e830896110b1b200cfb85cbd0673ac5b872ec` |
| `window_optimizer_bayesian.py` | `c0f5dec9805e417ee3e0abda5cba86edcf0e3ae53983a4b1343a4ebb12423ad6` |
| `window_optimizer_integration_final.py` | `37c2b7b4107587fe9eb503d9d859396f067ad11931ca62deb35248b00647aa09` |
| `agents/watcher_agent.py` (owner-landed) | `c5c5229fecdf8716cbc3697c5ef9b780d592c141aa70929ebd3aba366e4cda11` |
| `agent_manifests/trse.json` (owner-landed) | `d668087ad9838f663874b0889fec019fd427bfcfe376051b3accb8efbd948352` |
| `docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.md` | `c37e2d28847d76f9d6bab52987b4b0a47d95f6ae67fe6d489977fb42c021f90d` |
| `docs/drafts/step0_repair_v1/DOC_UPDATES_STEP0_20261128.md` | `050a3e3486d042c81367ee9736af16846c66711807fac6fde97493fd54eff315` |

`git diff --stat`: 6 files, 140 insertions, 43 deletions, plus the new module. WATCHER is on the launch path,
a before-commit Beta review class (CLAUDE.md "Beta reviews"). Per CLAUDE.md, an attack agent that did not
write this code should go over it before any Beta round.

## Suites run and results

`py_compile` on all six changed `.py` files: OK. `agent_manifests/trse.json` parses.

The five named suites are script suites (no pytest functions; each has a `__main__` sentinel), so they were
run as `python3 -u tests/<name>.py` with `~/venvs/torch`, `CUDA_VISIBLE_DEVICES=""`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` under `data/step0_repair_suites/tmp` (in place of pytest's
`--basetemp`; `-p no:cacheprovider` does not apply). Run one after another. Logs in `data/step0_repair_suites/`.

| Suite | Result |
|---|---|
| `tests/test_watcher_safety_repairs.py` | **PASS** (sentinel PASS; R-1 still finds `skip_on_fail: true` in the real edited `trse.json`) |
| `tests/test_step1_screen.py` | **PASS** |
| `tests/test_window_anchor_brief2.py` | **PASS** |
| `tests/test_miner_skip_switch.py` | **PASS** (`RESULT: PASS`) |
| `tests/test_chapter1_p0_corrections.py` | **FAIL, 11/12 with data; the same at HEAD.** See below |

`test_chapter1_p0_corrections.py`, measured:
- In this worktree as checked out: 6 red (`G-FLAG-FAILCLOSED`, `G-STRATEGY-FAILCLOSED`, `G-METADATA-PROVENANCE`,
  M1, M2, M3), all `FileNotFoundError: 'daily3.json'` or "never reached run_bayesian_optimization": the tree
  has no dataset files (gitignored `*.json`; the suite opens `daily3.json` from the tree root,
  `tests/test_chapter1_p0_corrections.py:431`). **Control, `git archive HEAD` copy, no data: the same 6 red.**
- With copies of `daily3.json`, `daily3_current.json` and the version file placed at the worktree root for
  the run (removed afterwards): 11/12, only **M2** ("mutant still gated random — the mutation did not take").
  **Control, HEAD copy with the same data: the same 11/12, M2 red.** So M2 is not from this change. It is a
  recorded status (`docs/CLAUDE_CODE_REPORT_RUN4_LAUNCH_PREP.md:211`). Likely cause, by reading only: the
  mutant disables the gate at `window_optimizer.py:1910`, but `window_optimizer_integration_final.py:2714` and
  `:3654` gate the strategy again [UNVERIFIED by execution].

### Smoke checks (mine, not a suite; synthetic data under `data/step0_repair_smoke/`)

- Step 0 on a 2,400-record synthetic set with a legacy context holding 3 `confirmed_windows`: exit 0;
  3 entries carried to `trse_context_confirmed_windows.json`, tagged `legacy_trse_context`; the new context
  has `context_identity` and no `confirmed_windows`; mode bits kept (664 → 664). Second run, same args:
  "fresh", no rewrite. Different `--k-clusters`: recomputed; history still 3 (no double carry).
- Loader: empty and absent paths silent (bayesian) or the partition line; no freeze → "identity not checked",
  accepted; freeze of a different dataset → `context refused (DATASET_SHA_MISMATCH)` in both styles; matching
  freeze → accepted; version 1.14 and broken JSON → today's lines in each style.
- `check_step0_context_identity` with stubbed IO: matching params → Fresh; other params → `PARAMS_MISMATCH`;
  an undeclared caller key is ignored; other dataset → `DATASET_SHA_MISMATCH`; missing input → HARD.
- History: 20 legacy carried, second carry 0; after 60 appends, cap 50; a carry after the cap adds 0.

### Landing runbook dry run (measured, on copies)

The runbook's commands, extracted from the file and run with `bash -e` in a scratch tree under `data/` holding
copies of the main tree's `daily3.json`, `daily3_current.json`, version file and `trse_context.json` (main tree
only read): Step 0 exit 0 (4.05 s); **all four fields match** (`short_persistence`, `0.8275`, `True`,
`18068`); candidate identity sha256 `513648160d35…`, 18,068 records, cut-off 2026-02-26 midday; carry
20 = 20, equal as JSON values; after the replace Step 0 reports fresh and the sha256 is unchanged; the loader
with the pointer-frozen dataset accepts; Rule A inputs give ACTIVE as before. Beyond the four fields, every key
of the candidate except `timestamp` and `elapsed_seconds` equals the live file (the live file has
`confirmed_windows` extra, the candidate `context_identity`). Evidence: `data/step0_repair_suites/runbook_dryrun_evidence/`.
This is a dry run on copies. The owner's refresh of the live file is still to be done.

## Not done here, and open

- `tests/test_step0_trse_repair.py` (gates G1-G10) is the test agent's. G1 (argv through WATCHER's real
  command builder, which is inline in `run_step`) was not run by me.
- Docs: listed, not edited (`DOC_UPDATES_STEP0_20261128.md`).
- The two switches, F4, F6, Rules B and C, any hit-rate test: out of scope (owner ruling 2026-11-28).
- Empty `--trse-context ""` still falls back to `trse_context.json` in the partition path and the write-back
  (design "Out of scope"; unchanged).
- `check_step0_context_identity` reads the manifest from `REPO_ROOT/agent_manifests` as
  `get_step_io_from_manifest` does, not from `self.config.manifests_dir` as `run_step`'s param load does. They
  are the same directory by default.
- For the lead: no `logs/e2e_session/OWNER_RULING_*.txt` holds the 2026-11-28 Step 0 rulings yet (CLAUDE.md
  §1 rule 8).
- Scratch: `data/step0_repair_smoke/`, `data/step0_repair_suites/` (logs and dry-run evidence, no `.py`, no
  symlinks; the HEAD control copy and mutant temp files were deleted so Gate 22 does not see stray `.py`).
  `__pycache__` dirs from `py_compile` are gitignored.
