# READY s95a: discovery-boundary refusal for the Step 1 cheap screen

Team Alpha (Claude), worktree `/mnt/scratch/tfm_worktrees/s95a`, base `549b73a`. 2026-12-04.
Nothing committed or pushed. No pipeline, rig, GPU or relay was used.

## Prior record

**Searches run** (worktree at `549b73a`):

```
grep -rlis "discovery boundary\|discovery_boundary\|\[0, 4402)" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* \
  docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md \
  docs/BACKLOG.md docs/LEADS.md docs/exchange/
grep -rn "TODO-SCREEN-3\|selection_end_max check" docs/TODO_CONSOLIDATED.md docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md
grep -n "4402\|#4\|04:02" /home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt
```

Hits: `docs/TODO_CONSOLIDATED.md`, `docs/exchange/to_beta/X-RANDOM-SCREEN_R1_ALPHA_REVIEW_REQUEST_random_sampler_screen.md`,
`docs/exchange/from_beta/X-RANDOM-SCREEN_R1_BETA_REVIEW.md`, `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md`.
No hit in the catalog, rulings, proposals, chapters, audits, backlog or leads.

**Documents that decide or record the subject:**
- Owner ruling, 04:02 "#4 i agree": discovery reads `[0, 4402)` only. `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:8-12`.
- `docs/TODO_CONSOLIDATED.md:98`, row "Discovery boundary": DECIDED, "Not enforced in code yet: no discovery play reads real history until a refusal exists".
- `docs/TODO_CONSOLIDATED.md:93` (cheap screen), `:96` (random sampler through the screen), `:164` (B25, TODO-SCREEN-2..7).
- `docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md` §10.2 (TODO-SCREEN-3: the WF driver has no `selection_end_max` check).
- `docs/drafts/item7_v1/PLAN_ITEM7_v2_20261201.md:160-166, 183-184` (slices A `[4402, 9428)` tested, B `[9428, 14453)` sealed; `[3808, 4402)` development data).
- Beta X-SELFPLAY-DESIGN R1 Q4 (two enforced boundaries; "Discovery has no read path to reserved values, full-history copies, caches or gate artifacts") and R2 Q3 (boundary before every real-history discovery read; "The screen loader parses the supplied dataset before applying its block bounds").

**Labels for what this document raises:**
- The refusal itself: `ALREADY RECORDED` as decided and not built (TODO :98). This is the build.
- The settings file and its identity check: `NEW` (implements the ruling; no number changed).
- The Step 0 (TRSE) context refusal for screen runs: `NEW`. It follows Beta R1 Q4 "inherited artifacts". It changes no ruling.
- The readers listed as not bound (split write, full-file parse): `ALREADY RECORDED` in substance by Beta R1 Q4 and R2 Q3. Here they are stated against the code.
- TODO-SCREEN-3: `ALREADY RECORDED` (B25). Not answered by this build (see below).

**Not searched:** the host, ser8 archives, the private repository, project files outside the repository.

## What changed

| File | Change |
|---|---|
| `utils/discovery_boundary.py` (new) | `load_settings` :54, `resolve_settings` :86, `trace_reachable` :109, `check_trse_context` :142, `enforce_screen_run` :165 |
| `configs/discovery_boundary.json` (new) | `end_exclusive` 4402; history `daily3.json` sha256 `513648160d35…68f6`, 18,068 rows; rows 0 and 4401 named by date/session; ruling file, date, owner words |
| `window_optimizer_integration_final.py:3786-3793` | One guarded block: `if _s1_screen_cfg is not None:` call `enforce_screen_run`, print one line. After the screen plan and hooked domain are built, before the sampler swap and `optimizer.optimize(...)` |
| `tests/test_discovery_boundary.py` (new) | 17 gates, 28 mutants |
| `tests/test_step1_random_screen.py:2521-2535, 2547` | `_discovery_boundary_fixture`: its 2,000-row synthetic fixture gets its own boundary file (end 1600, the fixture's split) through `TFM_DISCOVERY_BOUNDARY_EXTRA`. Without it, its screen gates are refused, as they should be |

**Landing note.** `.gitignore:41` ignores `*.json`. The settings file must be added with `git add -f configs/discovery_boundary.json`. Without it a fresh clone refuses every screen run (fail closed).

## How it works

- Runs only when Step 1 has a screen objective. Both arms (bayesian TPE and the random sampler) pass the same call. No switch turns it off.
- The committed file governs every history it names. The env variable `TFM_DISCOVERY_BOUNDARY_EXTRA` may name a second file for a history the committed file does not name (test fixtures). It cannot widen the committed file: when the committed file names the loaded history, the extra file is not read (gate G-NO-RELAX).
- Identity is sha256 plus record count of the loaded file, taken from the screen plan. The anchor domain must carry the same sha256.
- Refusals name the index and the limit, e.g. `selection block [4303, 4403) of anchor 4203, window_size 10, sessions ['evening', 'midday'] reaches draw index 4402, outside [0, 4402)`.

## Reader coverage

| # | Reader | Where it reads | Bound? | How |
|---|---|---|---|---|
| 1 | Sieve window (miner residues `filtered[a : a+w]`) | `miner/range_miner_worker.py:930-932`, per trial | **Bound** | Every window size × session option of the hooked domain traced at its highest anchor; last combined index must be < end |
| 2 | Anchors (Optuna sample and the enqueued warm-start pin) | `window_optimizer_bayesian.py:609-612` `check_window_choice` before the sieve | **Bound** | Same trace; anchor < 0 refused |
| 3 | Selection block and graded draws (labels) | `utils/step1_screen.py` `check_block`, `draw_value` | **Bound** | `selection_end_max` ≤ end, and every traced block end ≤ end |
| 4 | Survivor records scored by the screen | derived from reader 1 | **Bound** | through reader 1 |
| 5 | Step 0 context, Rule A window ceiling | `window_optimizer_bayesian.py:705-730` | **Bound** | If the file on the search's path exists, its recorded `record_count` must be ≤ end. Unreadable or no identity: refused. Operator passes `--trse-context ''` |
| 6 | n_parallel > 1 route | — | Covered by the existing Brief II refusal (`window_optimizer_integration_final.py:2863`) before the boundary. The boundary itself is not on that route |
| 7 | Screen plan parses the whole file into memory (`_draws`) | `utils/step1_screen.py:448` | **Not bound** | Values are read only through `draw_value` (reader 3), but the full history is in the process |
| 8 | Anchor-domain count proof: `load_residue_window(…, n-1)` loads the last filtered row; value discarded | `utils/window_anchor_domain.py:314` | **Not bound** | Runs before the boundary check |
| 9 | sha256 of the whole file (dataset precheck, plan, domain) | several | **Not bound** | Bytes hashed, no value used. Identity needs it |
| 10 | Post-search train/holdout split: writes `train_history.json` `[0, 14454)` and `holdout_history.json` `[14454, 18068)` | `window_optimizer.py:1288-1315` (hop 2, after the search) | **NOT BOUND** | A full-history copy, slices A and B included. It does not choose the window. Beta R1 Q4 names exactly this kind of copy |
| 11 | Post-search TRSE confirmed-window append (reads the context, falls back to `trse_context.json` when the path is `''`) | `window_optimizer.py:1366-1415` | Not bound | Reads context fields, not draws; after the search |
| 12 | Resumed bayesian screen study (TPE learns from earlier trial values) | `screen_study_check` | Partly | The study tag binds the screen settings sha (which holds `selection_end_max`), not the dataset sha or the boundary file. The random arm never resumes |
| 13 | Warm-start values from the operator | CLI | Partly | The window is checked (reader 2); where the numbers came from is not |
| 14 | Hop 2 work before hop 3 (dataset precheck, coordinator set-up) | `window_optimizer.py` `run_bayesian_optimization` | Not a draw reader | The refusal is before any study, trial or sieve, but after coordinator set-up |

**TODO-SCREEN-3 is not the same check.** TODO-SCREEN-3 asks the walk-forward driver to refuse a grade range that starts before a screen study's `selection_end_max`. This build is on the screen side: it caps `selection_end_max` at the boundary. The WF driver was not edited. TODO-SCREEN-3 stays open.

## What a real screen run now needs

- A screen config with `selection_end_max` set to an int ≤ 4402, and `confirmation_blocks` starting at or after it. The default `"holdout_split"` (14454 on the real file) is refused.
- `--trse-context ''`, or a Step 0 context built on ≤ 4402 rows.
- `configs/discovery_boundary.json` present and naming the loaded file.

## Gates and mutants

Proof: three suites side by side, each in its own `git clone --shared` lane at `549b73a` plus the changed files (`/tmp/s95a_lanes`). CPU only, synthetic fixtures.

| Suite | Gates | Mutants |
|---|---|---|
| `tests/test_discovery_boundary.py` | **17/17** | **28/28 detected** |
| `tests/test_step1_screen.py` | 16/16 | 15/15 |
| `tests/test_step1_random_screen.py` | 23/23 | 64/64 |

New gates: G-COMMITTED, G-INSIDE (largest selection index read = 4401 exactly), G-EDGE (block ending at 4402 passes; reading 4402 refused), G-SELEND (4403 refused; default 4800 refused), G-WINDOW, G-WS-MAX, G-SESSIONS, G-ANCHOR-MIN, G-SETTINGS (missing, unreadable, directory, wrong schema, bad end ×3, end past history, missing sha/count, other sha256, other count, no matching file, missing extra file), G-NO-RELAX, G-PLAN-DOMAIN, G-TRSE, G-OW-BAYES, G-OW-RANDOM, G-OW-TRSE, G-OW-NP2, G-NONSCREEN.

G-NONSCREEN proves the non-screen run unchanged three ways. (a) The boundary is sabotaged to raise and the committed file is pointed at nothing; a plain run still reaches the search with `BidirectionalCountScorer`. (b) The three Step 1 files differ from `549b73a` only by the 8-line guarded block (two of them are byte-identical). (c) Plain and screen `optimize_window` runs capture identically under base and live code, in child processes.

Mutants: 22 on `utils/discovery_boundary.py` (each check off or off by one, ranges truncated, identity always true, record count dropped, missing file tolerated, extra file allowed to widen, schema, end type, TRSE horizon and unreadable, plan/domain sha) and 6 on the call site (call removed, either arm skipped, called on non-screen runs, TRSE path dropped, identity mismatch tolerated). A mutant counts as detected when its credited gate goes red. Four went red on a different assertion than the one aimed at: M10 and M22 at SET-schema, M6 and M21 as an unexpected exception (M21 lets a JSON error through as itself, so the run still stops, but not with the named refusal).

## Not done

- Readers 7, 8, 10 and 11 above are not bound. The strongest fix for 7, 8 and 10 is Beta's: discovery gets a verified prefix file and never the full one. The settings file would then need an entry for that prefix file (its sha256 and 4402 rows). Owner or lead decision.
- ~~When `daily3.json` grows, its sha256 changes and every screen run is refused until the settings file names the new history.~~
  **Corrected in fix pass 3 (Beta R1 Q5).** That sentence was written before the prefix file existed and is wrong for this
  build. When the canonical history grows by appending rows, the prefix tool is **not** refused. It cuts the identical
  4402-row prefix (same bytes, same sha256), reports `source_matches_settings: false` (the settings file's `source_history`
  is now stale provenance), and the run admits that prefix as before. What is refused is a **changed prefix**: a source whose
  first 4402 rows differ gives another sha256, and the tool writes nothing. Gate: G-TOOL-GROWTH.
- TODO-SCREEN-2, -3, -4, -5, -6, -7 untouched.
- No attack pass, no Beta round. Before-commit class: this is the Step 1 launch path.
- No real-draw, GPU or rig run. Selfplay's own reader (`selfplay_window`, replay path) is not covered. This build is the Step 1 screen only.
- `TFM_DISCOVERY_BOUNDARY_EXTRA` is a test seam. It cannot widen the bound for the history the committed file names. It is still a second path worth a reviewer's eye.

## Disclosure

While checking row positions I printed the draw values at rows 0, 4401 and 4402 of the real `daily3.json` to my terminal. No test, fixture or code reads the real history.

## sha256 of changed files

```
38c1c52ebe448ab8d2b2d29b41856d649408548a4df82aa1d869dc0ea0b23b74  utils/discovery_boundary.py
4a812ddd88b1aac4272ec99339a550a4a7fd5133bb8f5d32c46a1afd28c5bf37  configs/discovery_boundary.json
e178911122716fb5b02e934051210336519b6a89c7f78747390d4976c1d730d8  window_optimizer_integration_final.py
fa4c79f42aeeb512d53c01edd733c034d717ce126c092af2e67066ea6326b76d  tests/test_step1_random_screen.py
c14434d998eeba3a55242bf65afcb949c2f03d8c4e5c846d65f9c71badc5f89c  tests/test_discovery_boundary.py
```

---

## Fix pass 1 (s95c)

Team Alpha (Claude), task s95c-boundary-fix, same worktree, base `549b73a`, 2026-12-04. Nothing committed or pushed.
No pipeline, rig, GPU or relay was used.

### Prior record (for this pass)

Inputs read: this READY; `/mnt/scratch/tfm_worktrees/s95b/docs/drafts/item6_v1/CHECK_SCREEN_TRIAL_READINESS_20261204.md`
§2 (B-2); `RUNBOOK_SCREEN_TRIAL_1_DRAFT_20261204.md` §1-4 (P03); `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R1_BETA_REVIEW.md`
Q4 and `X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md` Q3; `miner/dataset_authority.py:68-128, 229-476` (pointer resolution).
No new search of the record: the subject is the s95a build. Labels: the prefix-only rule is the **lead's decision for this
task**, and it implements Beta R1 Q4 point 1 and R2 Q3 point 2 (`ALREADY RECORDED`). The prefix tool is `NEW`. It implements
runbook draft P03 as a committed tool. The study binding is `NEW` (READY reader 12). No ruling is changed, and 4402 is unchanged.
Not searched: the host, ser8 archives, the private repository, project files outside the repository.

### What changed

| File | Change |
|---|---|
| `utils/discovery_boundary.py` | `SCHEMA` v2 (:53; a v1 file is refused). `PREFIX_TOOL` :57. `load_settings` :66: reads the bytes once and records their sha256 (:100). Catches `OSError`, `ValueError` (JSON, UTF-8) and `RecursionError` (:75), so every unreadable or malformed file gets the named refusal (M21). Validates the optional `source_history` (:93-98). `resolve_settings`: committed `draw_history` match :115; committed `source_history` match :117, provenance only, returned so the prefix check refuses it; the extra file is refused when its history has more rows than its own `end_exclusive` (:122). `enforce_screen_run`: **refuses `record_count > end_exclusive`** (:210), naming the tool; the returned record adds `settings_sha256` and `dataset_sha256`. |
| `configs/discovery_boundary.json` | v2. `draw_history` = the prefix: `tfm_discovery_prefix_0_4402.json`, sha256 `a682d322e6f01864b3dd1502d3ee914aa22c7005d0938316d908d0f6e83f77d6`, 4402 rows, row 0 = 2000-01-01 evening, row 4401 = 2007-06-12 midday, `made_by` the tool. `source_history` (provenance only) = `daily3-20260801T145551443433Z-513648160d35.json`, sha256 `513648160d35…68f6`, 18,068 rows, first row outside = index 4402, 2007-06-13 evening. No draw value. Still needs `git add -f` (`.gitignore:41`). |
| `scripts/make_discovery_prefix.py` (new) | Resolves the canonical history through `miner.dataset_authority.resolve_pointer` (default `<repo>/daily3_current.json`; sha256, size and count re-derived). Reads `end_exclusive` and the boundary rows from the settings file. Checks: enough rows; rows 0, end-1 and end by (date, session); exactly date/session/draw keys; (date, session) order; no repeated key; serialisation round trip. Bytes = `json.dumps(rows)` (the P03 bytes: deterministic). Refuses, writing nothing, unless the sha256 equals `draw_history.sha256`. Writes through an `O_EXCL` temp file with fsync, read-back, `chmod 0444`, then `os.link` (fails if OUT exists), so it never overwrites. Prints sha256s, counts and row keys only. |
| `window_optimizer_integration_final.py:3792-3793` | Two lines inside the existing guarded block: the screen study tag gets `\|dataset_sha256=…\|boundary_sha256=…` (reader 12). The block is now 10 lines. Nothing else changed in the three Step 1 files. |
| `tests/test_step1_random_screen.py:2521-2536` | Fixture boundary file: schema v2, `end_exclusive` = its row count (2000). The old 1600 is refused by point 1. |
| `tests/test_discovery_boundary.py` | Trace gates call `trace_reachable` directly on F6, because the whole call now refuses F6 first. Settings and plan gates run on the synthetic 4402-row prefix P. New gates and mutants below. |

**One run on real data.** I ran the tool once against the live pointer
(`/home/michael/distributed_prng_analysis/daily3_current.json`) into `/tmp/s95c_prefix/`. The first run had a placeholder
in the settings file, so it refused and printed the prefix sha256. The second run wrote the file: sha256 `a682d322…77d6`,
4402 rows, last (2007-06-12, midday), first outside (2007-06-13, evening). The source matched the settings file. A third
run gave the same sha256 into a second path. A rerun into an existing path was refused. That run exposed a bug: the
cleanup `chmod` hit the linked inode and left mode 644. It is fixed and gated (TOOL-mode, mutant T4), and a rerun gave
mode 0444. All copies were deleted. No draw value was printed.

### Reader table, updated

| # | Reader | Before | Now |
|---|---|---|---|
| 1-4 | sieve window, anchors, selection/graded draws, scored survivors | Bound (trace) | **Bound twice**: the loaded file has ≤ 4402 rows, and the trace still runs (defence in depth; on a prefix it cannot fire except through `selection_end_max`) |
| 5 | Step 0 context (Rule A) | Bound | Bound (unchanged) |
| 6 | n_parallel > 1 | Existing Brief II refusal | Unchanged |
| 7 | Screen plan parses the whole file | **Not bound** | **Bound**: the whole file is the prefix |
| 8 | Anchor-domain count proof loads the last row | **Not bound** | **Bound**: the last row is 4401 |
| 9 | sha256 of the whole file | Not bound | **Bound**: the prefix's bytes |
| 10 | Post-search `train_history.json` / `holdout_history.json` | **NOT BOUND** (slices A and B copied) | **Bound**: split of the prefix, `[0, 3521)` / `[3521, 4402)` (runbook §1). Slices A and B are not in the process |
| 11 | Post-search TRSE confirmed-window append | Not bound | **Not bound** (unchanged; reads context fields, falls back to `trse_context.json` when the path is `''`) |
| 12 | Resumed bayesian screen study | Partly | **Bound**: the tag holds the dataset sha256 and the boundary settings sha256. A resume on another dataset or boundary file is refused by `screen_study_check` at the first trial, before its sieve. A study created before this pass (old tag) is refused on resume |
| 13 | Operator warm-start values | Partly | Partly (unchanged) |
| 14 | Hop 2 set-up before hop 3 | Not a draw reader | Unchanged; it now sees only the prefix |

### Gates and mutants

Proof: three suites side by side, each in its own `git clone --shared` lane at `549b73a` plus the six changed files
(`/tmp/s95c_lanes/{db2,screen,rscreen}`). CPU only, synthetic fixtures. The first boundary lane found two stale fixtures
(G-OW-BAYES/RANDOM's tight file went through the seam, which now refuses it; G-OW-TRSE's 2000-row context is no longer
past an end of 2000). They were moved to the committed path and to 2001 rows, and the lane was rerun in a fresh clone.

| Suite | Gates | Mutants |
|---|---|---|
| `tests/test_discovery_boundary.py` | **21/21** | **47/47 detected** |
| `tests/test_step1_screen.py` | 16/16 | 15/15 |
| `tests/test_step1_random_screen.py` | 23/23 | 64/64 |

New gates: **G-PREFIX** (point 1: 6000 rows refused naming the tool; the source history named as provenance refused the same
way, with the extra file unread; 4403 rows refused; 4402 passes). **G-SEAM** (point 6: an extra file naming 6000 rows with
end 4402 refused; a missing or garbage extra file is not read when the committed file names the loaded history).
**G-STUDY** (point 4: the tag carries both sha256s, at runtime through `optimize_window`; an Optuna study tagged on one
refuses another boundary file or dataset). **G-TOOL** (point 3, through a synthetic pointer: sha256 = settings, rows
equal, mode 0444, one link, no temp left, same bytes twice, never overwrites (CLI and `write_new`), the report keys only;
refuses a wrong sha256, a wrong boundary row, too few rows, out of order and a repeat, writing nothing). G-SETTINGS adds v1
schema, bad `source_history` ×3 and five malformed files (not UTF-8, 200,000-deep nesting, a list, empty, `draw_history`
not an object), each as committed and as extra. `refused()` now turns any other exception into a failed assertion, so
M21 is credited on SET-unreadable. G-COMMITTED checks the v2 values and that the file holds no draw field.
G-NONSCREEN is kept: the block is now 10 lines, the other two Step 1 files are byte-identical to `549b73a`, and the plain
and screen captures are identical under base and live code.

New mutants (19): M23 (RecursionError not caught), P1-P3 (prefix check off, `end+1`, `>=`), P4 (source match off), P5
(v1 accepted), P6 (source validation off), S1 (seam rows check off), S2 (extra read before the committed file), S3
(settings sha256 blank), W7 (tag line removed), W8 (boundary sha256 dropped from the tag), T1-T7 (order, repeat, sha256,
read-only mode, boundary rows, row count, non-deterministic bytes). All 19 went red on the assertion aimed at. Four
older mutants went red on another assertion of their credited gate: M10 and M22 at SET-malformed-utf8, M6 as an unexpected
exception, W1 at OWB-inside.

### Still not bound, or not done

- Readers 11 and 13 above. Selfplay's own reader (`selfplay_window`, replay) and the walk-forward driver (TODO-SCREEN-3,
  and -2, -4..-7) are untouched.
- The prefix file itself is made by an operator with the tool. Nothing yet runs the tool in the trial runbook in place of
  P03. They write the same bytes (`json.dumps`), so P03's output has the same sha256.
- When `daily3.json` grows, the prefix sha256 does not change, because historical rows are immutable. The settings file
  stays valid. Only `source_history` becomes stale provenance, and the tool reports `source_matches_settings: false`.
- The study binding refuses at the first trial of a resume, after the study is loaded. It does not refuse at load. A
  load-time check would sit in `window_optimizer_bayesian.py:789-836` next to `resume_identity_conflict`, a wider change
  to a file G-NONSCREEN holds byte-identical.
- No attack agent, no Beta round. Before-commit class (the Step 1 launch path).

### sha256 of changed files (after this pass)

```
4ee6758e654ce748f38eba6d3af673af350cbbab1a5e1fd06eaf973e18511c99  utils/discovery_boundary.py
f9c721a4ef1b3810f0f27abda44d361c017e6c4982fb4d7ac47039e2fa4588c8  configs/discovery_boundary.json
9bd13ab134b21a0000fe89cae1099367599d35224e89167468fe99afe6461e59  window_optimizer_integration_final.py
13dd0fe85fd5b0c4392c4bb18119f4188d05c9351a5c1e1d6d849c96c3aaa646  tests/test_step1_random_screen.py
a267266119a4b4a701b77d436c5fe07e23dc9e83d14849886cb15ca277fa2c9f  tests/test_discovery_boundary.py
c3dcfc4bdb0b4de4a1c6afb9ba45d37faa308a710d57c9b0c6887d831dbb1459  scripts/make_discovery_prefix.py
```

---

## Fix pass 2 (s95e)

Team Alpha (Claude), task s95e-boundary-fix2, same worktree, base `549b73a`, 2026-12-04. Nothing committed or pushed.
No pipeline, rig, GPU or relay was used. No real-draw value is in any test, fixture, log or message. This is the last
fix pass before review: the owner's rule allowed one attack round (s95x), and there is no second one.

### Prior record (for this pass)

Inputs read in full: `docs/drafts/item6_v1/ATTACK_s95x_DISCOVERY_BOUNDARY_20261204.md` and
`tests/attack_s95x/probe_s95x.py`. Both are copied into this worktree unchanged (sha256 `7be16328…`, `1120ebb7…`, the same
as in s95x). No new search of the record: the subject is this build. The attack's own Prior record labels every item
`NEW` (A1-A3, B1, C1, D1-D3, E1). This pass changes no ruling and leaves 4402 alone.
Not searched: the host, ser8 archives, the private repository, project files outside the repository.

### Per attack item

| Item | Was | Now | What changed |
|---|---|---|---|
| A1-A3 env seam (LIVE) | BREAK | **HELD** | `utils/discovery_boundary.py`: `EXTRA_ENV` and the whole extra-file branch of `resolve_settings` (:109) are removed. The docstring section "THE ONLY SOURCE" (:33) says so. The module reads no environment, argv or flag. `SETTINGS_PATH` (:53) is the only file it reads. Tests set that module attribute inside their own process: `committed_at`/`setup` in the boundary suite, and `_discovery_boundary_fixture` (`tests/test_step1_random_screen.py:2535`) in the random-screen suite. Mutant children run that `main()`. The one child that runs a screen without `main()` calls the fixture itself (`_DEFAULT_OW_CHILD`, :989). No production entry point sets the attribute. |
| B1 plan hash-then-parse | BREAK | **HELD** | `utils/step1_screen.py:440-445` `build_screen_plan`: one `open(..., "rb").read()`, then a sha256 of those bytes and `json.loads` of the same bytes. `sha256_file` is no longer called there. It still exists, and its other callers are unchanged. For a valid UTF-8 file the result is identical to the old `json.load` (all three suites pass). Non-screen runs never call `build_screen_plan`. |
| B2 worker per-trial hash | HELD | HELD | Unchanged code. The rerun probe prints `BREAK` for B2, and that is an artefact of the fix. The probe swaps the file inside its patched `sha256_file`, which the plan no longer calls. The swap never happens, and the worker correctly accepts the unswapped prefix. With the swap actually done, the worker refuses the file (checked by hand, and now gated as `ONEREAD-worker`). The probe's B1 `HELD` is vacuous for the same reason. G-PLAN-ONE-READ is the gate that does the swap. |
| C1 pruned-only resume | BREAK | **HELD** | `utils/step1_screen.py:504-512` `screen_study_check`: an untagged study is refused if it holds any trial that is COMPLETE or PRUNED, or any trial carrying intermediate values. It used to be refused only for COMPLETE trials. The current trial has no values when the check runs, because the check runs before its sieve. Called only on screen runs. |
| D1 tool OUT inside the repo | BREAK | **HELD** | `scripts/make_discovery_prefix.py`: `git_work_tree_of` :112 and `refuse_in_work_tree` :124 refuse any OUT whose folder, or a parent of it, holds `.git` (a folder or a file, with symlinks resolved). The check runs in `main` before the source is read (:191) and again in `write_new` (:152). |
| D2/D3 temp left by a killed run | INFO | fixed | The temp file is created mode 0600 (:157), always outside any work tree because OUT is. `_clean_stale_tmp` (:131) removes `OUT.tmp.<pid>` files whose pid is not running at the start of the next `write_new` (:155). The probe's D3 still prints `INFO`: it kills once and does not run again, and its text "mode 0644" is fixed wording. G-TOOL-REPO shows mode 0600 and the cleanup. D2 (the temp name is not git-ignored) no longer matters, because the folder cannot be in a repository. |
| D4 | HELD | HELD | Unchanged. |
| E1 saved record | INFO (gap) | **HELD** | `window_optimizer_integration_final.py:3794-3795` (inside the guarded block) sets `_s1_screen_plan.discovery_boundary` = {end_exclusive, settings_sha256, dataset_sha256, settings_file}. `ScreenPlan.run_record` (`utils/step1_screen.py:203-207`) adds it as `discovery_boundary` only when it is set. Its output is otherwise unchanged. `results['step1_screen']` therefore carries it into `window_optimization_results.json`, and hop 2 copies the same dict into `optimal_window_config.json` (`window_optimizer.py:1207`, unchanged). Nothing outside screen-guarded code was touched. |

**Probe rerun on final bytes** (`S95A_SCRATCH=/tmp/s95e/probe2`): A1, A2a, A2b, A3, B1, C1, D1, D4 and E1 are HELD.
D2 and D3 are INFO. B2 shows "BREAK", which is the artefact explained above.

### Gates and mutants

Fresh-copy proof: three `git clone --shared` lanes at `549b73a`, plus the eight files below (`/tmp/s95e_lanes2/{db,screen,rscreen}`),
run side by side on CPU with synthetic fixtures only.

| Suite | Gates | Mutants |
|---|---|---|
| `tests/test_discovery_boundary.py` | **24/24** | **56/56 detected** |
| `tests/test_step1_screen.py` | 16/16 | 15/15 |
| `tests/test_step1_random_screen.py` | 23/23 | 64/64 |

- **G-NO-ENV** (A1-A3). (a) An AST check finds no `environ`, `getenv`, `argv`, `argparse` or `putenv` anywhere in the module.
  (b) A recording stand-in for `os.environ` sees zero keys read or listed during the boundary call.
  (c) Two crossings are refused: F6 plus one newline (the same 6000 rows under other bytes), and the relabelled 4402-row non-prefix.
  They are refused with widening settings files exported under twelve variable names, including the old one. This holds in process
  and in child processes that really inherit the variables, with the same outcome as when none is set. The 4402-row prefix still passes.
- **G-PLAN-ONE-READ** (B1). The dataset is replaced with `os.replace` the moment the plan's read of it closes. The plan's sha256 and its
  draws are both the first file's. The swap is asserted to have happened, and the worker refuses the swapped file.
- **G-STUDY-PRUNED** (C1). Refused: a study with two PRUNED trials carrying intermediate values (the attack's case), and a FAIL trial
  with intermediate values. Accepted and tagged: a fresh study with only its current trial and an enqueued pin.
- **G-TOOL-REPO** (D1-D3). Refused through both the CLI and `write_new`, with nothing written: this repo, a name without `.json`, a
  symlink into the repo, and another work tree whose `.git` is a file. A SIGKILLed run leaves one 0600 temp file, which the next run
  removes. A temp file owned by a live pid is left alone.
- **E1** is asserted in G-OW-BAYES and G-OW-RANDOM (`{tag}-record`). The saved results carry the exact record, and hop 2's copy line
  is present. That copy is checked by text, not by running hop 2.
- **Changed gates.** G-SEAM is removed: its subject is gone. G-SETTINGS loses the extra-file arm and SET-extra-missing. G-NO-RELAX now
  exports the old variable naming a wider file. G-COMMITTED checks the default `SETTINGS_PATH` in a fresh `python -I` process.
  G-TOOL writes to a `mkdtemp` folder outside any work tree.
- **G-NONSCREEN and G-DEFAULT-OW (random-screen suite).** The guarded block is now 12 lines. The other two Step 1 files are byte-identical
  to `549b73a`. The plain capture is identical under base and live code, with no boundary record. In the screen capture, live code
  carries `step1_screen.discovery_boundary` and base code does not. That is the intended E1 change. The key is popped and checked, and
  the rest is identical.
- **Mutants.** Removed: M22, S1 and S2, whose seam code is gone. Added (12): N1 (old seam back), N2 (a seam under another name), N3
  (`SETTINGS_PATH` from the environment), N4 (a seam hidden from the name scan; caught by the read recorder), R1 (two reads again), C1
  and C2 (COMPLETE only; no intermediate-values clause), E1 (`run_record` drops the record), W9 (block does not set the record), T8
  (work-tree check off), T9 (no stale-temp cleanup), T10 (temp 0644). All went red on the assertion aimed at.
- **First proof run.** C3 and T10 survived. C3 showed that the clause excluding the current trial was redundant, because the current
  trial has no values at check time. The clause was removed with its mutant. T10 survived because the kill child loads the unmutated
  file from disk; an in-process mode spy was added. The proof was rerun on the final bytes above.

### Still open

- NOENV-A1 and NOENV-child have no mutant of their own. Every seam mutant goes red earlier, on NOENV-ast or NOENV-reads. A seam that
  read `/proc/self/environ` would get past both of those in process. Only the child check would catch it, and the child check does not
  load mutants.
- The tool's `--settings` flag still chooses the file the tool checks against. It cannot change what a run reads: a run reads only
  `SETTINGS_PATH`, and a prefix the committed file does not name is refused.
- A folder made a work tree only through `GIT_DIR`/`GIT_WORK_TREE` or `core.worktree`, with no `.git` entry, is not detected.
- Other two-open readers named by the attack are unchanged: the worker hashes at `range_miner_worker.py:1005` and loads at `:1034`
  (narrowed by its per-trial residue cross-check), and the domain, P0.5 and the coordinator residues each reopen the path. Worker code
  is a before-commit review class and was out of scope.
- The study check still refuses at the first trial of a resume, not when the study loads (unchanged from fix pass 1).
- Readers 11 and 13, selfplay's reader, TODO-SCREEN-2..7, and no Beta round (as in fix pass 1).
- `configs/discovery_boundary.json` still needs `git add -f`.

### sha256 of changed files (after this pass)

```
4b4ce9279fddf665bf673b3ecf8eecdb2ce77d8fb162fde113df04943d3a82ed  utils/discovery_boundary.py
f9c721a4ef1b3810f0f27abda44d361c017e6c4982fb4d7ac47039e2fa4588c8  configs/discovery_boundary.json   (unchanged this pass)
a08780c388ac21f6716bf1f18eab54d729a8ef63d83b8cb0551ea3f6342edbf3  window_optimizer_integration_final.py
2d1e475adfd5fc80ec645b3110201f735b314796a67b780182d07a60d40c15b2  tests/test_step1_random_screen.py
e31f60759cb0a78092567d69355e54ebd81b4c5bf2b061ce7f6b38ab1690a766  tests/test_discovery_boundary.py
3da12f930a6847391e64647821c941a35cb6c15d23cd532b11290e5298abc527  scripts/make_discovery_prefix.py
1c2db148b70f3ce6483bcee8ddee3a1769ec6c3ee7472fa29de6177750e24ba8  utils/step1_screen.py                (new to the change set)
1120ebb7e5a0da2d2995d2ce5eabbdf8788fcfdae31c7275fae219ade4245c15  tests/attack_s95x/probe_s95x.py      (copied unchanged)
7be163284f83d7ad45d93a33f9ace631fe42a47d63e7038aa44bb1f0493f0f59  docs/drafts/item6_v1/ATTACK_s95x_DISCOVERY_BOUNDARY_20261204.md (copied unchanged)
```

## Fix pass 3 (s95f)

Team Alpha (Claude), task s95f-boundary-fix3, same worktree, base `549b73a`, 2026-12-04. Nothing committed or pushed.
No pipeline, rig, GPU or relay was used. No real-draw value is in any test, fixture, log or message. The real draw
history was not opened. This is the last fix pass; there is no further attack round.

### Prior record (for this pass)

Input read in full: `docs/exchange/from_beta/X-DISCOVERY-BOUNDARY_R1_BETA_REVIEW.md` (in the main tree, read only).
Beta's own Prior record covers the search for this round. Its Finding 1 (item 7 v3 plan :186-220; Step 1 search-record
proposal v1.1) is `ALREADY RECORDED`. Q2, Q4 and the Q5 correction are review findings on this build: `NEW`, no ruling
changed. Item 4 (the pre-launch check) answers Beta Q6, "check its actual boundary admission before launch": `NEW`.
Beta's Finding 2 (3 startup trials, not 5) is about the s95b runbook draft and is **not** handled here.
Not searched: the host, ser8 archives, the private repository, project files outside the repository.

### Per Beta question

| Q | Beta | What changed (file:line) or why not |
|---|---|---|
| Q1 | NO OBJECTION | Nothing. |
| Q2 | OBJECTION, LIVE | **Entry admission.** `utils/discovery_boundary.py:190` `admit_prefix_file` hashes the raw bytes of `--lottery-file` (binary reads in 1 MB chunks, nothing decoded) and refuses unless the sha256 is `draw_history.sha256` in `SETTINGS_PATH`, still the only source. It also refuses the publication alias `daily3.json` and the pointer `daily3_current.json` by name **before reading anything**, because P0.5 would swap in a different file than the one hashed. The names come from `miner.dataset_authority`; nothing under `miner/` was edited. The refusal says whether the file is the full source history or just not the prefix. `window_optimizer.py:2236-2252`: `main()` calls it on a screen objective only, right after the execution set is frozen and **before the P0.5 gate**, which is the first code that opens the file. A refusal goes through `parser.error`, so the exit code is 2. `window_optimizer.py:2321-2332`, after P0.5: the file P0.5 froze must be the admitted path and sha256, or the run is refused. The later check in `optimize_window` (`enforce_screen_run`) is unchanged. |
| Q3 | NO OBJECTION | Nothing. |
| Q4 | OBJECTION, LIVE | **Resume check before any trial.** `utils/step1_screen.py:497` `screen_resume_conflict` applies `screen_study_check`'s rule without writing anything. `window_optimizer_bayesian.py:812-831` runs it in the study-selection loop, right after `optuna.load_study` and before `create_study`, the warm start or `optimize`. **Named resume:** it records the refusal and leaves the loop. `:860-869` then raises `Step1ScreenError` ("refused before any trial ... Nothing was appended"). It is raised outside the per-candidate `try`, because that block's broad `except` would otherwise report it as "could not load". **Automatic selection:** the mismatched study is skipped. To pass the tag in: `window_optimizer_integration_final.py:3794` (inside the guarded boundary block, now 13 lines) sets `strategy._step1_screen_study_tag` to the final screen tag. `window_optimizer.py:501-507` forwards it to the inner Optuna object the same way as the anchor domain. `screen_study_check` still runs on the first trial. |
| Q5 | SUGGESTION | READY text corrected in place. The old "Not done" bullet is struck through, with the right statement under it: append-only growth gives the same prefix and `source_matches_settings: false`, and a changed prefix is what gets refused. Fix pass 1 already said this correctly. The new gate is G-TOOL-GROWTH. |
| Q6 | SUGGESTION | Item 4: `scripts/check_discovery_admission.py` (new), described below. Updating the s95b runbook draft to use it is not done here; that draft is not in this worktree. |
| Q7 | SUGGESTION | No change. The limits Beta lists stand as recorded. |

**Pre-launch check (item 4).** `scripts/check_discovery_admission.py --lottery-file <prefix> --step1-objective screen_hits --screen-config <cfg> [--trse-context '']`.
It runs on CPU only, with no study, no sieve and no fleet, and writes no file. It uses the run's own functions in the run's
order: `admit_prefix_file`, then the derived anchor domain with the holdout guard, the screen plan, the plan's anchor
hook, and `enforce_screen_run`. It prints one JSON record (admission, boundary record, anchor-domain record, the screen
study tag the run will use) and exits 0. On any refusal it prints `REFUSED` with the message and exits 1. Run it from the
tree the launch runs from, because the run and this check both read `distributed_config.json` from the working folder.
It does not check the P0.5 publication or provisioning gate, the fleet or the study.

### Gates and mutants

New gates in `tests/test_discovery_boundary.py` (28 in total, was 24):

- **G-ENTRY-ADMIT** (Q2). `window_optimizer.main()` runs in process, in the ordinary entry order. The fleet is stubbed. P0.5 is replaced by the real path resolver (`resolve_dataset_path`, which resolves the alias and counts rows). Hop 2 is stopped. A read/decode recorder wraps `open`, `io.open`, `json.load` and `json.loads` and records the P0.5 and hop-2 calls. For the 6000-row source history and a 4403-row history, the only event before the refusal is one binary open by `utils/discovery_boundary.py`: no decode, no P0.5, no hop 2. The alias is refused with **zero** opens of the alias, its pointer or its version file, even when the alias holds the prefix bytes. Positive control: the prefix is admitted first, then P0.5 reads and decodes it, then hop 2 is reached. If P0.5 freezes a different file from the one admitted, the run is refused.
- **G-RESUME-SCREEN** (Q4). This uses the real study body (`BayesianOptimization` → `OptunaBayesianSearch`, TPE, synthetic draws, stub sieve). The objective calls `screen_study_check` first, as `before_trial` does. A named resume of a study tagged for another boundary file, and of an untagged count study, is refused. The study's rows are identical before and after (numbers, states, params, values, attribute names, intermediate values), the sieve is called 0 times and no trial is asked for. Automatic selection skips both and starts a fresh study. A matching named resume adds exactly one COMPLETE trial per launch, on launches 2-30 of one study (30 launches in all), and the tag never changes.
- **G-TOOL-GROWTH** (Q5). An append-only source (6000 + 50 rows) gives byte-identical prefix output, `source_matches_settings: false`, and the entry admission accepts it. Changing one row inside [0, 4402) makes the tool refuse, and nothing is written.
- **G-ADMIT-CHECK** (item 4). The check script's boundary record, anchor-domain record and screen tag equal what `optimize_window` produced on the same inputs. It exits 1 with `REFUSED` for the source history (at the entry admission), a narrower boundary file (at the boundary check), and a Step 0 context past the end. The CLI refuses a non-prefix file with exit 1.
- **G-NONSCREEN extended.** `window_optimizer.py` and `window_optimizer_bayesian.py` now differ from `549b73a` only by blocks ending in `# [s95f end]`. Each block's guard is a screen objective or the screen study tag, and the gate checks this: 3 blocks and 2 blocks. A plain CLI run never calls the admission, which is sabotaged to raise if called, and hands P0.5 and hop 2 the path as before. In the screen capture, live code's strategy carries `_step1_screen_study_tag` and base code's does not. The tag is popped and checked, and the rest is identical. The random-screen suite's `G-DEFAULT-OW` gets the same pop (`tests/test_step1_random_screen.py:1062`). `G-OW-BAYES` and `G-OW-RANDOM` check that the tag is on the strategy.

New mutants (18; 74 in total, was 56). Each goes red on its credited gate:
Q2a moves the admission after P0.5 (two-edit mutant; red: P0.5 and a binary read by miner code come before the refusal);
Q2b sha check off; Q2c alias/pointer refusal off; Q2d post-P0.5 identity check off; Q2e admission unguarded (red at
NS-cli-not-called); Q4a resume block off (red: Optuna appended a FAIL trial; this is Beta's finding replayed); Q4b auto
skip off; Q4c conflict always true (the 30-launch arm fails); Q4d seam not forwarded; Q4e tag not set by the integration
layer; Q4f refusal recorded but not raised; Q4g untagged-count clause off; Q5a tool refused on a stale source; A1 check
script skips the admission; A2 skips the boundary check; A3 exit 0 on refusal; A4 ignores `--trse-context`; A5 drops
the holdout guard. A5 survived at first because the boundary record does not show the guard. The script now prints the
anchor-domain record and the gate compares it with the run's, so A5 goes red. The suite's mutant runner now accepts a
list of edits per mutant (`apply_mutant`).

**Proof.** Lanes: one `git clone --shared` per suite at `549b73a`, plus the working-tree files copied in and checked by
sha256. 22 lanes ran at once, CPU only, with `CUDA_VISIBLE_DEVICES=""`.

- **Run 1.** 30 suites plus the attack probe. That is the 3 named suites and every suite that imports a changed module
  or runs `window_optimizer.py` as a child. Excluded: the Zeus GPU smoke, the zero-control capture script, and
  `tests/phase6/{sampler_control_arm,wall_ab_gate}.py`, which need a GPU or a certified generation. Results:
  - 15 suites passed. Discovery boundary 28/28 gates and 74/74 mutants. Random screen 23/23 and 64/64.
  - `tests/test_step1_screen.py` had 16/16 gates but **14/15 mutants**. S12 was NOT APPLIED: the line
    `    if existing != run_tag:` in my new `screen_resume_conflict` doubled S12's anchor. **Caused by this pass.** Fixed
    by writing it `if run_tag != existing:` (`utils/step1_screen.py:510`), which has the same meaning.
  - 14 other suites failed. A scan afterwards found every mutant anchor that targets a changed file in any suite matches
    exactly once.
- **Run 2 (after the fix, final bytes).** The 4 suites that read `utils/step1_screen.py`. This repeats suites, against
  the one-run rule, because the file changed after run 1:

  | Suite | Gates | Mutants |
  |---|---|---|
  | `tests/test_discovery_boundary.py` | **28/28** | **74/74** |
  | `tests/test_step1_screen.py` | **16/16** | **15/15** |
  | `tests/test_step1_random_screen.py` | **23/23** | **64/64** |
  | `tests/test_grading_link.py` | pass | — |

- **The 14 other run-1 failures.** These were checked with a base control: the same suites on a clean `549b73a`
  clone, with nothing of this build.
  - **11 fail on base as well.** 10 have the identical set of failing gates. The causes: the clone has no `daily3.json`
    or pointer (P0.5, search-record, seed-start), no GPU (window-anchor brief I), stale miner payload fields (D6
    threshold, production adapter, threshold propagation), host fleet and GPU counts (admission binding), the fixed
    Optuna store path (D6.2 checkpoint), and stage3's frozen-hunk checks.
  - `miner_seed_start` had two extra failures under load, both "run did not commit". Rerun alone while the machine was
    idle, its failure set equals base.
  - `staging_partb` (G-VAL-6, disk headroom) and `staging_backpressure` (G5, shard count) failed under the 22-lane load.
    Rerun alone they pass (24/24, rc 0).
  - `test_gate12_cleantree_admission` W-NO-WEAKENING requires `.gitignore` and `window_optimizer_integration_final.py`
    to be byte-identical to HEAD. Both files have been changed by this build since s95a, so it fails until the build is
    committed. It passes on base.
- The attack probe ran twice by mistake (listed twice). Both runs exited 0.

### Still open

- Entry admission is in the CLI `main()` only. A direct Python call of `run_bayesian_optimization` or `optimize_window`
  skips it, and only the later check applies (Beta's objection named the ordinary CLI). WATCHER launches the CLI.
- There is a short gap between the admission's read and P0.5's read of the same path. A file swapped in that gap is
  caught by the post-P0.5 identity check when P0.5's sha256 differs. P0.5 itself may still have counted the rows of the
  swapped file, and the post-P0.5 check fires after that.
- The other two-open readers (worker hash and load, domain, coordinator residues) are unchanged and recorded in fix pass 2.
- A named store with zero COMPLETE trials still falls back to a fresh study. A tag mismatch on it is now refused by name
  before that fallback; a matching one behaves as before.
- Beta Finding 2 (runbook budget: 3 startup trials, up to 27 adaptive) and the runbook update for Q6 (add the check
  script and identify the candidate) belong to the s95b draft. Not done here.
- G-TOOL and G-TOOL-REPO need a temp folder outside any git work tree. On a host with `/tmp/.git` (Beta's sandbox) they
  stop at that precondition. Here `/tmp` has none.
- TODO-SCREEN-2..7, selfplay's reader and walk-forward enforcement are as before. No Beta round on this pass.
  Before-commit class (the Step 1 launch path).

### sha256 of changed files (after this pass)

```
64d1b7c84fda49947344243833efebd3b9da22f029c345e49150103520c17671  utils/discovery_boundary.py
a7e32312d3443319563e2b5d4a3ee745664ea490fc937f83ca0976c3a5907798  utils/step1_screen.py
d81384b9ef0cc35e123bab3a85ef6295db1c1942317f59ef9563ae5d8bd7c389  window_optimizer.py                   (new to the change set)
c7979d66d406ccb8a7b3f4d3af14dd9cef23cd1298f1479bcad24a2338a8e9ad  window_optimizer_bayesian.py          (new to the change set)
e623f98f10884bc43c6b6a018af824260f135a217035774cf1ef668832db66e0  window_optimizer_integration_final.py
b5e461aaae6f05cc745ae3aed451b684bd0df7fabb5fc3e2dccf8a3e95d8b97d  scripts/check_discovery_admission.py  (new file)
62f40e9a488073ebb09a6804aaabddcb03f7b713d1fe67e460eeb2f4707608af  tests/test_discovery_boundary.py
0670262e70c27d700deb062be77f9d52d6acea9845d495fbbf51adb751ef8193  tests/test_step1_random_screen.py
f9c721a4ef1b3810f0f27abda44d361c017e6c4982fb4d7ac47039e2fa4588c8  configs/discovery_boundary.json        (unchanged this pass)
3da12f930a6847391e64647821c941a35cb6c15d23cd532b11290e5298abc527  scripts/make_discovery_prefix.py      (unchanged this pass)
ecb98f2dcea82aa82fa3b7134aebd0542950ea345e8528934acb7ee7a88ba850  .gitignore                            (unchanged this pass; exception kept)
```

This READY file changes with each pass and carries no hash of itself. Proof logs: `/tmp/s95f_proof/`, `/tmp/s95f_proof2/`
(final bytes), `/tmp/s95f_basectl/` (base control), `/tmp/s95f_proof3/` and `/tmp/s95f_proof4/` (idle reruns).

## Fix pass 4 (s95g)

Team Alpha (Claude), task s95g-boundary-fix4, same worktree, base `549b73a`, 2026-12-04. Nothing committed or pushed.
No pipeline, rig, GPU or relay was used. No real draw value is in any test, fixture, log or message. The real
published history was read once, in memory, by the prefix tool's own `build_prefix` (the trusted preparation step), to
get the prefix's byte size; nothing was written from it, and only its sha256, size and row count were printed.

### Prior record (for this pass)

**Searches run** (main tree at `166d911`, read only; worktree docs at `549b73a`):
`grep -l -i <pattern>` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`, and `grep -rl -i` over
`docs/exchange/`, for the patterns `size_bytes`, `discovery_boundary`, `admit_prefix_file\|entry admission`,
`mutant credit\|UNAVAILABLE\|false credit`; `grep -n -i mutant` in `docs/exchange/RELAY_PROTOCOL.md` and `AGENTS.md`;
`grep -n -i "discovery boundary"` in `docs/TODO_CONSOLIDATED.md`.

**Documents that govern this pass:**
- `docs/exchange/from_beta/X-DISCOVERY-BOUNDARY_R3_BETA_REVIEW.md` (read in full): Q1 OBJECTION LIVE; Finding 2.
- `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:45-79` (Beta's Finding 1, read): the run's dataset identity is
  resolved at run start from the pointer and frozen (path, sha256, **size and record count**), every node verifies
  against that frozen value, a failed verification stops before dispatch, and `daily3.json` is a legacy alias. This
  pass does not change P0.5 or that contract: the entry admission still runs before P0.5 and only refuses, and P0.5
  still resolves, freezes and verifies the prefix path it is given. The settings file's `size_bytes` names the
  derivative (the prefix), not the publication, so the contract's note that `expected_sha256` is not a static value
  for the publication is not touched.
- `docs/TODO_CONSOLIDATED.md:100` (Discovery boundary row, owner 04:02 "#4 i agree"); `:181` (screen trial 1 waits on
  this landing).
- `docs/TODO_CONSOLIDATED.md:85` (hash test follow-ups: a mutant credited to a case other than the one it targets, in
  another suite). Same class as Finding 2, other suite; not changed here.
- The earlier passes of this READY file and `X-DISCOVERY-BOUNDARY_R1/R2` reviews and requests.

**Labels.** Item 1 (size refusal before any open): `NEW` (Beta R3 Q1 on this build). Item 2 (byte-read gate): `NEW`.
Item 3 (strict mutant credit): `NEW` (Beta labels Finding 2 NEW); the same class in the hash suite is `ALREADY RECORDED`
at `TODO_CONSOLIDATED.md:85` and is not touched. The boundary `[0, 4402)` and the trusted-preparation-step design:
`ALREADY RECORDED` (owner ruling above; Beta X-SELFPLAY-DESIGN R1 Q4). `CHANGES A RULING`: none.

**Not searched:** the host beyond these paths, ser8 archives, the private repository, project files outside the
repository, past chats.

### Item 1 (Beta R3 Q1): over-limit files refused with nothing opened

- **Schema name kept `tfm.discovery_boundary.v2`.** Reason: v2 has never landed in a commit, so the only v2 files
  without the field are this build's own drafts and test scratch. `draw_history.size_bytes` is now **required** (int
  ≥ 1): a file without it is refused by `load_settings` (`utils/discovery_boundary.py:96-99`), so no v2 file without a
  size is ever accepted.
- **`admit_prefix_file`** (`utils/discovery_boundary.py:198-269`), in order:
  1. alias/pointer refused by name (`:223-229`): "Refused by name: the file was not opened".
  2. `os.stat` (no open) (`:230-234`); not a regular file (`:236-239`) or `st_size != size_bytes` (`:240-244`):
     "Refused on size: the file was not opened and no byte of it was read".
  3. only then `open`; at most `size_bytes + 1` bytes are read (`:247-254`, so a file that grew after the stat is
     still bounded) and hashed. Refused unless exactly `size_bytes` bytes were read and the sha256 matches
     (`:260-266`): "Refused after hashing: N bytes were read in binary and hashed; nothing was decoded".
  The old wording "before any row is read" and "before the file is read" is gone. The old message that named "the
  full source history" by sha256 is gone too, because the full history is no longer hashed; it is now a size refusal.
  The admission record gains `admitted_size_bytes`.
- **`configs/discovery_boundary.json:9`**: `"size_bytes": 257537`. Source: `scripts/make_discovery_prefix.py`'s
  `build_prefix`, run in memory from this worktree against `/home/michael/distributed_prng_analysis/daily3_current.json`
  (read only) with the committed settings. It returned prefix sha256 `a682d322...77d6` (the settings value), 4402 rows,
  257,537 bytes, and `source_matches_settings: true`. I did not call `main()`, because its output path must be outside
  any git work tree and this task allows writing only in this worktree. No prefix file exists on this box. Rerun with
  the size check in place, it returns the same values.
- **`scripts/make_discovery_prefix.py:108-111`**: refuses when the prefix's byte size is not `draw_history.size_bytes`
  ("nothing written"; the report with the computed size and sha256 is printed). Report key `prefix_size_bytes` (`:104`).
  Docstring `:22-24`.
- **`scripts/check_discovery_admission.py:14-17`**: it already calls `admit_prefix_file`; only the docstring changed.
- **`window_optimizer.py:2240-2244`**: comment only, inside the `[s95f]` guarded block (G-NONSCREEN still passes).
- **Measured on real paths** (in memory, real settings): `admit_prefix_file` on the real published version file and on
  `daily3.json` refused both (size; name), with **0** opens of either file recorded.
- **Fixtures:** `tests/test_discovery_boundary.py` `write_settings` (`:213-220`) fills `size_bytes` from the file
  `sha_of` hashed (`:200-206`); `_tool_settings` gives the prefix's size; the explicit `draw_history` overrides in
  G-SETTINGS carry one. `tests/test_step1_random_screen.py:2565` adds `size_bytes`.

### Item 2: G-ENTRY-ADMIT now counts bytes (`tests/test_discovery_boundary.py:1472-1593`)

The recorder (`_Counted` `:1282`, `_Recorder` `:1338`) now also wraps `os.open` and `os.read` and counts every byte
read from a watched file object (`read`, `read1`, `readline(s)`, `readinto`, iteration), per opener. Results on the final
bytes, all in the ordinary CLI entry order:

| Case | Result |
|---|---|
| explicit published version file (synthetic publication, 6000 rows) | refused on size, **0 opens, 0 bytes**, no decode, no P0.5, no hop 2 |
| 6000-row source history | the same |
| renamed copy of the publication (`tfm_discovery_prefix_0_4402.json`) | the same |
| 4403-row file | the same |
| alias (holding the prefix bytes) and pointer | refused by name, **0 opens**, 0 bytes |
| same size as the prefix, one value changed | one open by `utils/discovery_boundary.py`, exactly `size_bytes` bytes hashed, refused, **no decode**, no P0.5 |
| the prefix (positive control) | admitted after `size_bytes` bytes hashed; then P0.5 reads and decodes it; hop 2 reached |
| P0.5 freezes another file | refused (as before) |
| file grows after the stat (stat patched) | at most `size_bytes + 1` bytes read, refused, nothing decoded |

Each refusal message is checked for what it must say and what it must not claim (ENTRY-msg-size, -msg-name, -msg-hash).
G-ADMIT-CHECK: the check script's refusal of the source history records 0 opens and 0 bytes (`:1804`). G-SETTINGS gains
four size cases (`:509-517`). G-TOOL gains TOOL-size (`:975`).

New mutants (9): Q1a size check off; Q1b size check moved after the hash (two edits); Q1c hash refusal claims "not
opened"; Q1d size refusal claims a hash; Q1e `size_bytes` not required; Q1f unbounded hash read; Q1g name refusal claims
a hash; T11 tool size check off; A6 the check script reads the file before admitting. Each is DETECTED on its named
assertion. Q2b now targets the sha check through the same-size case (ENTRY-same-size), because the full history no
longer reaches the hash.

### Item 3 (Beta R3 Finding 2): strict mutant credit

`classify` (`:2132`): a mutant is **DETECTED** only when the credited gate's first red line is its named assertion (or one
listed for it; none needed a list). A fixture precondition or environment failure is **UNAVAILABLE**: a new
`precondition()` raises `Unavailable` (`:161-168`); the TOOL-outside check now uses it, and a timeout is UNAVAILABLE.
A passing gate is SURVIVED. Anything else (another assertion, an unexpected exception, no line for the gate) is
**UNEXPECTED**. Every status but DETECTED, and any UNAVAILABLE gate, fails the run. The rule is self-tested on fixed text
before the mutants run (`_self_test_classify`, `:2182`). Demonstrated: with `TMPDIR` inside a git work tree, Q5a and T3
came back UNAVAILABLE (red `[TOOL-outside]`), not DETECTED. Q2c no longer depends on that precondition: G-ENTRY-ADMIT now
builds its fixtures in the suite's scratch folder.

**Status changes under the new rule: 7 of the 74 earlier mutants** (the s95f log, and my first strict run, except Q4f
as noted):

| Mutant | Was (s95f) | Red line | Fix | Now |
|---|---|---|---|---|
| M6 | DETECTED | UNEXPECTED: the positive edge trace raised outside `refused()` | gate: the positive case's refusal is caught and asserted as EDGE-4401-pass (`:405-411`) | DETECTED on EDGE-4401-pass |
| Q4b | DETECTED | UNEXPECTED: automatic selection resumed a mismatched study and the per-trial check raised | gate: that call is wrapped and asserted as RESUME-auto-skip (`:1670-1677`) | DETECTED |
| Q4c | DETECTED | UNEXPECTED: the matching named resume raised | gate: each launch is wrapped and asserted as RESUME-match-30 | DETECTED |
| Q4f | DETECTED | UNEXPECTED in s95f; DETECTED on my first strict run | cause: with the refusal not raised, the fallback fresh study could take the same timestamp name as the study made in the same second. Gate: 1.1 s pause before each named attempt, and any other exception asserted as the named failure | DETECTED |
| W1 | DETECTED | OWB-inside (KeyError from a bare stub record) | **mutant corrected**: the old stub crashed the positive run and never reached the refusal it names. Now the refusal is swallowed and a full stub record is returned | DETECTED on OWB-refused |
| W2, W3 | DETECTED | OWR-tag-seam / OWB-tag-seam, then OWR-record / OWB-record | gate: the tag-seam and saved-record checks moved after the refusal checks, all kept (`:780`, `:792-803`). Skipping the whole boundary block is now caught by the refusal it removes; Q4e (seam line only), E1 and W9 (record only) still land on -tag-seam and -record | DETECTED on -refused |

Q2a's expected name was changed from ENTRY-before-read to ENTRY-zero-read because this pass replaced that assertion.
No gate assertion was removed or loosened. The G-OW record and seam checks moved later and still run on the same
capture.

### Proof (final bytes)

One `git clone --shared` per suite at `549b73a`, with all 14 working-tree files copied in and checked by sha256 (all
four lanes matched the worktree). The four lanes ran at once with `CUDA_VISIBLE_DEVICES=""`. Logs: `/tmp/s95g_proof/logs/`.

| Suite | Gates | Mutants |
|---|---|---|
| `tests/test_discovery_boundary.py` | **28/28** | **83/83 DETECTED** (0 UNEXPECTED, 0 UNAVAILABLE) |
| `tests/test_step1_screen.py` | **16/16** | **15/15** |
| `tests/test_step1_random_screen.py` | **23/23** | **64/64** |
| `tests/test_grading_link.py` | **62 passed, 0 failed** | — |

After the proof only this READY file changed, and none of the four suites reads it. The worktree was rechecked
against the proof's sha256 list and matched.

### Still open, not done, not checked

- `tests/attack_s95x/probe_s95x.py` was not rerun (not on this task's list). It calls `write_settings` and
  `_tool_settings`, which now supply `size_bytes`, and it does not call `admit_prefix_file`.
- The wider suite matrix of fix pass 3 was not rerun. `test_gate12_cleantree_admission` W-NO-WEAKENING still fails
  until the build is committed, as recorded in fix pass 3.
- The mutant runners of the other suites (`test_step1_screen.py`, `test_step1_random_screen.py`) still use their own
  credit rule. Item 3 changed this suite only.
- The real prefix file was not written (no output path outside a git work tree is allowed by this task). The
  `size_bytes` value comes from the tool's in-memory build on the real history, and the sha256 matched the settings.
- Between the stat and the open, the path could be replaced by another file of exactly `size_bytes` bytes. That file
  is opened and at most `size_bytes + 1` bytes are read and hashed, then refused on the sha256. P0.5 and the
  post-P0.5 identity check are unchanged.
- The open points recorded in fix pass 3 still stand: entry admission in the CLI only, the gap between admission and
  P0.5, and the other two-open readers. Real-prefix P0.5, worker ingress and GPU scoring were not run.
  Nothing here measures hit rate against `k/1000`.
- No attack round and no Beta round on this pass. Before-commit class (Step 1 launch path).

### sha256 of changed files (after this pass)

```
19e13ae3a448876956cb45bdd4b03ed09f1f9554a132a73ad62b4653bf93d7ea  utils/discovery_boundary.py
2891f3a4ea6bf8d02be6928dfb9fa5f20f6317574455ebb5e4005445ec83cb81  configs/discovery_boundary.json
097a1a21f58d7cb4baa7b0968d9eec236d2ce06aa1106bd10d49f3bebe93e92e  scripts/make_discovery_prefix.py
ea7318b91f5eb11a96afe9673ef37561348c29b13cae345bb3c9d9ec29f776a5  scripts/check_discovery_admission.py
218c3a40c7e6aa7322a82be4dfe25abfd97872371a937d1cf8fd2e7783d744b1  window_optimizer.py                   (comment only)
095323422dc43e99c3b027ba4fc6c46f0d144a2c6219944bacfa44f1694f3720  tests/test_discovery_boundary.py
fc62ce1955baeee5c03103b8b14f9923f986daf4aa6dcd894cfa00e3aec91752  tests/test_step1_random_screen.py
a7e32312d3443319563e2b5d4a3ee745664ea490fc937f83ca0976c3a5907798  utils/step1_screen.py                 (unchanged this pass)
c7979d66d406ccb8a7b3f4d3af14dd9cef23cd1298f1479bcad24a2338a8e9ad  window_optimizer_bayesian.py          (unchanged this pass)
e623f98f10884bc43c6b6a018af824260f135a217035774cf1ef668832db66e0  window_optimizer_integration_final.py (unchanged this pass)
ecb98f2dcea82aa82fa3b7134aebd0542950ea345e8528934acb7ee7a88ba850  .gitignore                            (unchanged this pass)
```
