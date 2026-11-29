# READY: Step 0 (TRSE) repair tests (G1 to G10 and the parity rows)

Team Alpha task agent (tests), 2026-11-28. First piece of to-do item 6. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261128-114534-s6b_step0test` at `5c0e8d2`. Nothing was committed,
pushed or launched. No GPU (`CUDA_VISIBLE_DEVICES=""` on every python), no rigs, no ssh. No real draw data
was used; every dataset is synthetic random digits made at run time and never printed. The main tree was
read, not written (the suite checks this, gate HYGIENE). Files written by this agent: `tests/test_step0_trse_repair.py`
and this directory.

## Prior record

### Searches run (worktree unless marked (main) = `/home/michael/distributed_prng_analysis`)

1. `/bin/grep -n -i "trse\|step 0 \|step0" docs/PROJECT_FILE_CATALOG.md`
2. `/bin/grep -l -i "trse\|confirmed_windows" docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`
3. `/bin/grep -rl -i "trse\|step0" docs/exchange/` and the same over (main) `docs/exchange/`
4. `/bin/grep -n -i trse docs/TODO_CONSOLIDATED.md docs/BACKLOG.md`
5. `ls tests | grep -i "trse\|step0"`; `/bin/grep -rln "trse_context_io\|test_step0_trse" --include=*.py --include=*.md .` and (main) `docs/`
6. `ls docs/drafts | grep -i step0` in both trees
7. Read: the design `~/tfm_worktrees/_review/step0_design_v1.md` (whole, sections 3 to 5 closely); the record
   `docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md`; (main) `logs/e2e_session/BETA_POSITION_step0_F1_20261128.txt`,
   `BETA_POSITION_step0_F1_supplement_20261128.txt`, `OWNER_DIRECTION_step0_before_item6_20261128.txt`.
8. Read, code: `trse_step0.py:620-880`; `window_optimizer.py:765-805`, `:1040-1260`; `window_optimizer_bayesian.py:25-60`,
   `:431-540`, `:620-740`; `window_optimizer_integration_final.py:2820-3060`; `agents/watcher_agent.py:290-330`, `:405-500`,
   `:895-1000`, `:1919-2560`; `miner/dataset_authority.py:194-260`, `:477-660`, `:1198-1232`; harness precedents
   `tests/test_watcher_safety_repairs.py:1-320`, `tests/test_chapter1_p0_corrections.py:370-450`,
   `tests/test_s172_threshold_propagation.py:200-420`, `tests/test_step1_screen.py:200-275`.

### Documents that decide, authorise, schedule or record this subject

| Doc | Where | What it holds |
|---|---|---|
| design v1 (`~/tfm_worktrees/_review/step0_design_v1.md`) | sections 3, 4, 5 | the interface, parity rows and gates these tests implement |
| `docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md` | whole | the prior record the design rests on |
| `docs/TODO_CONSOLIDATED.md` | `:132` | this repair scheduled as the first piece of item 6 (F1, F2, F3, identity, logger; "no Step 0 hit-rate test") |
| `docs/TODO_CONSOLIDATED.md` | `:70`, `:211` | undefined `logger` in the write-back handler |
| `docs/TODO_CONSOLIDATED.md` | `:133` | the two Step 0 switches, later work, not tested here |
| (main) `logs/e2e_session/BETA_POSITION_step0_F1_20261128.txt`, `_supplement_` | `:1-3` | Beta conditions: keep supported params and `skip_on_fail`; WATCHER builds a valid command; artifact written; Step 1 reads it; keep `trse_context` in the Step 1 manifest; no hit-rate test |
| (main) `logs/e2e_session/OWNER_DIRECTION_step0_before_item6_20261128.txt` | `:1-3` | Step 0 settled before item 6 |
| `docs/TRSE_STEP0_AUDIT_v1.md`, `docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md` | via the design's prior record | F1 to F6; fix proposal (catalog `:259` AWAITING RULING) |
| `docs/exchange/from_beta/X-MINER-SKIP-SWITCH-2_R3_BETA_REVIEW.md` | `:72` | mentions the TRSE ceiling lower bound `min_window_size + 1` only; not about this repair |

### Labels

| Item raised here | Label |
|---|---|
| Tests for G1 to G10 and section 4 parity | ALREADY RECORDED (design section 5; `TODO_CONSOLIDATED.md:132`) |
| History cap of 50 test | ALREADY RECORDED (owner ruling relayed in the brief; design Q3) |
| Carry stays a no-op after the cap evicts carried entries (design point 1 below) | NEW |
| `FrozenDataset.last_draw` is None on the explicit paths (design point 2) | NEW as a written fact |
| Partition no-context / old-version messages fall outside the byte-identical block (design point 3) | NEW as a written fact; no behaviour change proposed |
| Any change to Rules B or C, `skip_on_fail`, or a hit-rate test | none proposed |

### Not searched

The host outside the two trees; ser8 archives; the private repository; project files not in the repository;
chat with the owner; Beta output not yet in `docs/exchange/from_beta/`; the build agent's worktree (not visible
to this agent; its code was not read).

---

## 1. What was built

`tests/test_step0_trse_repair.py` (sha256 `2a46be56...44f25`), a standalone script in the repo's gate style
(one line per gate, `COMPLETION SENTINEL: PASS` only if all pass). Run:
`CUDA_VISIBLE_DEVICES="" python3 -u tests/test_step0_trse_repair.py` (54 s on unpatched code, 5 min on a full build;
pass gate ids as arguments to run a subset, e.g. `G4 G4-cap`).

How each path is driven (no hand-copied expected values):

- **Control** = the `5c0e8d2` files loaded by `git show` into a temp source dir (`tests/test_step0_trse_repair.py:100-125`).
  **Patched** = copies of the live files in another temp dir, so Optuna studies land in temp, not in the repo
  (`window_optimizer_bayesian.py` builds storage from its own file dir; memory note and `:712`).
- **WATCHER**: the real `WatcherAgent.run_step(0, params)`; the command builder is inline in `run_step`
  (`agents/watcher_agent.py:2378-2450`), so there is no separate builder to call. Stubbed: `_run_step_streaming`
  (captures argv; no subprocess), `_run_preflight_check`, `_ensure_execution_set`, `_find_results`,
  `_run_post_step_cleanup`, and in `miner.dataset_authority` the fleet lookup and provenance writer. `REPO_ROOT`
  points at a temp root holding a copy of the **real live** `agent_manifests/trse.json`. Signatures are read with
  `inspect.signature` and checked (`WATCH_CHILD`, `:403-468`; `g1_command`, `:580`).
- **Bayesian Rule A**: `OptunaBayesianSearch.search` with a stub objective, `SearchBounds` 6..50 (`BAYES_CHILD`, `:263`).
- **Partition Rule A**: the statements of `_partition_worker` between `_local_bounds = SearchBounds.from_config()`
  and `_tctr = {'n': 0}` (both kept by design 3.6), taken by AST from each side's source, run in a
  **fork child** of a parent that froze the dataset (`PART_CHILD`, `:303`; `_partition_block`, `:471`). The child
  reports that it sees the freeze.
- **Step 1 write-back**: the live `run_bayesian_optimization` with only the coordinator and the DB faked
  (precedent `tests/test_chapter1_p0_corrections.py:385-436`) (`WB_CHILD`, `:358`).
- **Step 0**: the real `trse_step0.py` run as a subprocess, about 2 s on 1,200 synthetic draws.
- The dataset is frozen with the real `freeze_for_run` on a synthetic version-named file
  (`daily3-<stamp>Z-<sha12>.json`, case 2 of `miner/dataset_authority.py:532-564`). Dataset B has the same
  length and dates as A and other digits, so a check on length alone cannot tell them apart.

## 2. Gate-to-test map

| Gate (design 5) / parity row (design 4) | Test (`tests/test_step0_trse_repair.py`) | Weaker build it was made to catch (mutant) |
|---|---|---|
| G1 WATCHER builds an accepted command | `g1_command` `:580`: exact argv `--lottery-data <frozen abs path> --output trse_context.json --k-clusters 5 --recommended-window-size 8`, then `trse_step0.parse_args` | M1 (one key left): caught |
| G2 artifact written | `g2_artifact` `:609`: exit 0, `evaluate_file_exists` true, `context_identity` present | covered with G7 |
| G3 three keys removed | `g3_manifest` `:631`: `default_params` equal to BASE minus the three keys, order kept; every other key equal to BASE; `skip_on_fail` true; Step 1 manifest equal to BASE (Beta condition) | M1: caught |
| G4 write-back cannot refresh Step 0 | `g4_writeback` `:663`: context sha256 and mtime_ns unchanged (legacy and identity contexts); history beside it; schema, meaning text, `record_kind`, `dataset`, `context_*` fields; refusal reason recorded for a B context; trigger unchanged (0 survivors, no context); ten fields equal to BASE's appended entry | M2 (history plus old write): caught; M3 (rewrite then `os.utime` back): caught by sha |
| History cap 50 (owner) | `g4_cap50` `:726`: 50 kept, oldest dropped, order kept, new entry last; `append_history_entry` alone caps too | M12 (no cap): caught |
| G5 freshness by identity | `g5_watcher_freshness` `:757` via `run_step`: no identity + new mtime runs; identity match + old mtime skips; B identity + new mtime runs (`DATASET_SHA_MISMATCH`); manifest `k_clusters` change runs (`PARAMS_MISMATCH`); caller override runs; `--force-step 0` still bypasses. `g5_script_freshness` `:812`: the script's own check, same rows. `g5_context_matches_unit` `:848`: every reason string | M4 (function added, `run_step` still on mtime): caught; M5 (params ignored): caught in 3 gates; M6 (caller override ignored): caught |
| G6 history survives a refresh | `g6_refresh_keeps_history` `:883`: Step 0 `--force` on a context with 20 legacy entries; 20 carried as equal JSON values, tagged `legacy_trse_context`, identity fields null; refreshed context has no `confirmed_windows`; second refresh leaves the history byte-equal | M7 (no tag): caught; M17 (no carry): caught |
| Carry idempotent | `g6_carry_idempotent` `:914` (carry twice equals once; write-back carries once then appends; context untouched); `g6_carry_after_cap_eviction` `:936` (design point 1) | M8 (keyed only on timestamps in history): caught |
| G7 identity is right | `g7_identity` `:964`: sha256 of file bytes, record_count = `n_draws`, size, cutoff = last record, `generated_utc` = `timestamp`, params, version, schema; alias and version path give the same sha; the alias gets no guessed `version_id` | M11 (sha of re-serialised JSON): caught; M16 (guessed version_id): caught |
| G8 failure keeps the fallback | `g8_failure_skip` `:1005` (runner rc 1 then `evaluate_results` gives proceed/skip_on_fail; the real script on an unreadable file exits 1 and leaves the old context); `g8_refused_bayesian` `:1024` and `g8_refused_partition` `:1049` (fork child): B context and no-identity context under a run frozen on A are refused (`DATASET_SHA_MISMATCH` / `NO_IDENTITY`), bounds stay [6, 50]; absent gives today's message | M9 (count only, the owner-Q1 weak option): caught in 3 gates; M10 (partition keeps inline loader): caught; M18 (no-identity accepted): caught |
| G9 parity, bayesian | `g9_parity_bayesian` `:1082`: absent, empty, v1.14, match Rule-A-true (32), match conf 0.6, match unstable: bounds and every `[TRSE]` line equal to BASE (Rules B and C lines included); no freeze: bounds equal, exactly one extra line naming identity | M14 (32 to 33): caught |
| G9 parity, partition (fork child) | `g9_parity_partition` `:1104`: same cases, bounds and Rule A lines equal to BASE; empty path still falls back to `./trse_context.json` (kept, design Out of scope) | M15 (message reworded): caught |
| One shared loader | `g9_shared_loader` `:1126`: both paths call `trse_context_io.load_accepted_context` (wrapped before import) | M10: caught |
| Step 0 regime fields | `g9_step0_fields` `:1137`: BASE and patched Step 0 `--force` on the same data; key set = BASE + `context_identity`; every field except `timestamp`, `elapsed_seconds` equal | — |
| Diff shape | `g9_diff_shape` `:1163`: bayesian Rule A/B/C block byte-identical to BASE; partition Rule A block byte-identical after dedent; partition inline loader gone | M14, M15: caught |
| G10 logger | `g10_logger` `:1186`: context read-only and history path a directory; Step 1 does not stop, prints `confirmed_windows update failed (non-fatal)` on stdout, writes the split; AST: no read of an undefined `logger` | M13 (`logging` warning, off stdout): caught |
| Harness self-check | `h_control_reproduces_base` `:1214`: BASE reproduces F1 (exit 2, "unrecognized arguments") and applies Rule A to any v1.15 context in both paths | — |
| Hygiene | `snapshot_repo` `:1229`: `git status --porcelain --ignored` and (main) `trse_context.json` / `optuna_studies/` equal before and after | — |

**Test of the tests.** I had no build to run against, so I wrote a throwaway reference build of design
sections 3.1 to 3.7 in a scratch clone at `5c0e8d2` outside this worktree. It was not landed and is not a
candidate. Kept for audit as `shadow_reference_build_NOT_FOR_LANDING.diff.txt`. The suite gives **23/23 PASS** on it
(`run_on_shadow_reference.log`). The 18 mutants above were each applied to it in turn, and **18/18 were caught by the gates
named for them** (`mutants_result.txt`, runner `mutant_runner.py.txt`). The first pass caught M11 and M16 only because
G7 had no G2 output when run alone. G7 now builds its own output, and the rerun catches both for the real reason.

## 3. Red on today's code (`5c0e8d2`, unpatched): 3/23 pass

Log: `run_on_5c0e8d2_unpatched.log` (sha256 `fc17ad9a...a202`). No red is a typo or a harness fault. Each one is
a missing module or the behaviour the repair changes:

| Gate | Result today | Reason |
|---|---|---|
| H0 | PASS | harness self-check (BASE reproduces F1 and Rule A on any context) |
| G1 | FAIL | argv carries `--window-size 400 --stride 50 ... --trse-context trse_context.json` (F1) |
| G2 | FAIL | Step 0 output has no `context_identity` |
| G3 | FAIL | `default_params` still has the three keys |
| G4 | FAIL | Step 1 write-back rewrote `trse_context.json` (F2) |
| G4-cap, G5-unit, G6-idem, G6-evict, G7, G9-bayes, G9-part, G9-loader | FAIL | `ModuleNotFoundError: trse_context_io` (the new module, design 3.2) |
| G5 | FAIL | a context with no identity and a new mtime is "Fresh" by mtime and skipped |
| G5-script | FAIL | `trse_step0.py` calls the same context fresh by mtime |
| G6 | FAIL | no history after `--force`; the refreshed context holds 0 of the 20 `confirmed_windows` (F3) |
| G8 | PASS | the skip path is unchanged behaviour and must stay green (Beta condition) |
| G8-bayes | FAIL | bayesian Rule A applied a context built on another dataset: bounds [6, 32] |
| G8-part | FAIL | partition Rule A (fork child) applied a no-identity context under a frozen run: [6, 32] |
| G9-step0 | FAIL | Step 0 output has no `context_identity` (other fields equal BASE) |
| G9-diff | FAIL | the partition path still has its own inline loader and version guard |
| G10 | FAIL | `NameError: name 'logger' is not defined` stops Step 1 (`window_optimizer.py:1237`) |
| HYGIENE | PASS | repo and main tree unchanged |

The G9 parity checks (bounds and lines equal to BASE) pass on unchanged code by construction, since today's code
is BASE. Inside G9-bayes and G9-part they are guards for the patch. The parts of G9 that bind the new structure are
the shared-loader check, the diff-shape check and the identity-note check.

## 4. Design points that could not be tested as written

1. **Carry against the 50 cap (design 2 F3-A, 3.2 item 6).** "Keyed on the entry `timestamp`, so a second carry
   adds nothing" stops being true once the cap pushes carried entries out. The next Step 1 run on the same
   legacy context would carry them back and push newer entries out. Mutant M8 shows this happens. `g6_carry_after_cap_eviction`
   requires carry to stay a no-op after the first time. The reference build met it by recording carried timestamps
   in the history file. **The build agent needs some marker of this kind.** It is a NEW point, and it is the owner's
   call if a different reading is wanted.
2. **`last_draw` on the frozen dataset (design 3.2 item 4).** `FrozenDataset.first_draw`/`last_draw` are filled
   only on the pointer path (`miner/dataset_authority.py:470-471`). On the explicit-version path that WATCHER's children
   use (`:532-564`) and on the explicit path (`:566-583`) they are None. So "compare its `sha256`, `record_count` and
   `last_draw`" has no `last_draw` to compare in Step 1 under WATCHER. The tests freeze through that real explicit path.
   They do not force a choice (recompute the cutoff from `frozen.path`, or skip the cutoff when None). The cutoff
   compare is pinned only in `context_matches` (`g5_context_matches_unit`).
3. **Partition messages outside the byte-identical block.** Design 3.6 replaces `:3038-3046`, which holds the
   partition path's "version < 1.15" and "No context found" lines. So those two lines can change. Bayesian
   lines are checked exactly in every case. Partition no-context cases check bounds and require no Rule A line.
4. **Names not fixed by the design.** These are inside the `dataset` block apart from `sha256`, `record_count` and `version_id`.
   The size key is accepted under any name containing "size", and the first record is checked by value. Also not fixed:
   the key for the refusal reason in a history entry (any field holding `DATASET_SHA_MISMATCH` is accepted), the wording
   of the "identity not checked" line (one extra `[TRSE]` line containing "identity"), and the reason string when only
   `record_count` differs (only False is required).
5. **`check_step0_context_identity` signature.** The design does not fix it. The test passes `params=` if the function
   takes it. Either way, the caller override row is checked through `run_step`, which is what counts.
6. **G2 "under `data/`" and G8 "unreadable dataset through WATCHER".** Data is made in a temp dir so the repo is not written.
   Through WATCHER the Step 0 failure is the stubbed runner's rc 1, because WATCHER may not launch a subprocess in tests.
   The real script's exit 1 on an unreadable file is a separate arm of G8.
7. **Not in this suite.** The main-tree parity check at landing (one Step 0 refresh on the real dataset and a four-field
   compare, design section 4 last paragraph) is an owner action on real data. So is the R-1 suite
   `tests/test_watcher_safety_repairs.py`, which this agent did not touch or run. It is for the lead's full-list run.

## 5. Files

| File | sha256 |
|---|---|
| `tests/test_step0_trse_repair.py` | `2a46be564b7c8f940e104524954173bf330476842518192db1c7a5640ac44f25` |
| `docs/drafts/step0_repair_v1/run_on_5c0e8d2_unpatched.log` | `fc17ad9a0089dea8f87a0dcc9fe4200c3e748fda11b4653050fdb9254707a202` |
| `docs/drafts/step0_repair_v1/run_on_shadow_reference.log` | `43f026b5f1a11d8eb94c9e8231bd608f6b7560c81346d5ceb71d204c6da4033b` |
| `docs/drafts/step0_repair_v1/mutants_result.txt` | `97a4f53adc4493017ba8b5164c5cbb70495c515350e586319a4f12815b45355c` |
| `docs/drafts/step0_repair_v1/mutant_runner.py.txt` | `c34d435e8d76e9f2d46784034d7f1c97e64a2dd6dbf2d907e5103db3b539be87` |
| `docs/drafts/step0_repair_v1/shadow_reference_build_NOT_FOR_LANDING.diff.txt` | `110e2524d6060ccbf8dd6da433f9a28c0ef0a79ebb3d877b435a651835e4748c` |

The scratch clones `/mnt/scratch/tfm_worktrees/sub/20261128-s6b_shadow_ref` and `.../20261128-s6b_mutants` are outside
the repo and are not needed now that their output is copied here. They are left for the lead to delete.
