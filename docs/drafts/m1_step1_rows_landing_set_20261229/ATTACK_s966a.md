**BREAK 0 · GAP 1 · NIT 2. The package can go on with the 3-line correction for the GAP (`proposed_s966a.diff`, tried), or with that GAP stated as a limit. The owner decides.**

# ATTACK_s966a: a short read of s956a, the second fix round on Step 1's rows

Base: `e305c197` (first command printed `e305c19`). Code at e305c19 equals the code at 7c29423, the package's base: `git diff --stat 7c29423 e305c19` outside `docs/` and `*.md` is empty.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s966a_inputs` returned 0, so every input matched.
Proof and scratch folders: `/tmp/s966a_trees/{main,pkg,r1,fix,plantA,plantB}`, `/tmp/s966a_bin`, `/tmp/s966a_logs`. All are removed at the end of this job, after the logs were copied to `logs/` here.
The package diff `package_step1_rows_r2.diff` applied cleanly (`git apply --check`) on a `git archive e305c19` tree. Point 2 of READY (the partition store) is not in it, as the brief says.

## Prior record

**Searches run** on 2026-12-28 in this worktree at e305c19. Scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| `grep -rlE <pattern> $S` | Found |
|---|---|
| `X-M1-STEP1-ROWS` | Beta's R1 review (`docs/exchange/from_beta/X-M1-STEP1-ROWS_R1_BETA_REVIEW.md`), the R1 request, `LEDGER.md`, three other requests that cite it |
| `_session_options_conflict\|step1_session_index_range` | none (the code is not on main) |
| `COMPLETE trial\|no COMPLETE\|_candidate_completed` | `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:254` ("A chunk that used its budget without a COMPLETE trial is closed as uncredited"), and X-STEP1-RESUME R1/R3 (attempt budget). None of them decides how a named study with no COMPLETE trial is treated. |
| `resume_provenance` | Beta R1 review only |
| `refused before any trial` | `X-RANDOM-SCREEN_R2_ALPHA_REVIEW_REQUEST_random_sampler_fixes.md:55` (the named-refused / automatic-skipped form) |
| `s956a\|s966a` | none in the tree, apart from this folder |

**Read:** in `~/s966a_inputs/in/`, Beta's R1 review (whole), `delta_since_r1.diff`, `package_step1_rows_r2.diff` (whole), `READY_s956a.md`. In the package tree, at their lines: `window_optimizer_bayesian.py:2255-2460`, `window_optimizer_integration_final.py:1095-1320, 2263-2290, 2452-2468, 3460-3480, 4195-4250, 4485-4505, 4918-4932`, `window_optimizer.py:160-200, 1058-1070`, `utils/sequence_alignment.py:298-312, 385-415`, and `agents/watcher_agent.py:3490-3530`.

**Labels**

| Item | Label |
|---|---|
| G1: a named study with no COMPLETE trial is now refused, where main and R1 open a fresh study | NEW. READY lists it in its table of stops; nothing justifies it. |
| N1: on the legacy checkpoint road, a refused resume leaves `resume_provenance.json` | ALREADY RECORDED (READY limit 1). Confirmed here by a run. |
| N2: an automatic pick under a checkpoint resume skips by set and ends in D6.2's "no study loaded" error | NEW (a matter of wording only). READY point 6 describes the order. |
| The untagged older study on a one-session dataset is refused when named and skipped by the automatic pick | ALREADY RECORDED (READY limit 5, R1 limits) |
| CHANGES A RULING | none |

**Not searched:** the hosts, the ser8 archives, the private repository, project files outside the repository, live studies, run folders and practice runs. I did not search them: the brief forbids reading them.

## Findings

### G1 (GAP). A named study with no COMPLETE trial and other session sets is now refused. Main and R1 open a fresh study.
- **Where:** `window_optimizer_bayesian.py:2319-2323` (package). The named raise comes before `if _candidate_completed > 0:` (`:2359`). Main's `else` branch (`:2395`, "trials — skipping") skips such a study, and the run goes on with a fresh study.
- **Inputs:** a one-session dataset, `--resume-study --study-name X`, where X is an untagged study (made as main makes them) holding only one FAIL trial, or only one PRUNED trial.
- **What happens:**
  - Package: `Step1SearchPreflightError: resume of study 'window_opt_failonly' refused before any trial: … (1 earlier trial(s)) …`. The run stops, and a person must change the study name.
  - R1 tree (the package minus `delta_since_r1.diff`): the study is skipped, a fresh study is opened, and the run goes on.
  - Main: the same skip, by reading the code.
- **Who meets it:**
  - An operator, or WATCHER with a `study_name` in its parameters (`agents/watcher_agent.py:3514-3519`), naming a study whose trials all failed or were pruned. The proposal (`:254`) records such a chunk as a real case: "closed as uncredited".
  - The study's sets must also differ from the dataset's. In practice that means an untagged study (made before this package) on a one-session dataset, or a study tagged under another dataset.
  - Rare. But where main went on by itself, a person is now needed.
- **How shown:** run. `test_s966a_probes.py::test_probe_named_study_without_complete_trial_opens_fresh_as_main[FAIL|PRUNED]`:
  - red on the package (`logs/probes_pkg.log`)
  - green on R1 (`logs/probes_r1.log`)
  - green with the correction (`logs/probes_fix.log`)
- **Smallest correction** (`proposed_s966a.diff`, 3 lines moved): raise the named refusal inside `if _candidate_completed > 0:`, before the identity block. The refusal still comes before `_persist_resume()`, the mixed mark and the first `ask`. A study with no COMPLETE trial is skipped again, as on main.
  - With the correction applied: s956a 6 passed, s935a 17 passed, s947a 21 passed, and all 7 probes pass (`logs/fix_*.log`, `logs/probes_fix.log`).
  - Beta's two probes stay green. Their studies hold a COMPLETE trial.

### N1 (NIT, stated limit, confirmed). The legacy road writes `resume_provenance.json` before a refusal.
- **Where:** `window_optimizer_integration_final.py:1267-1268, 1272-1286`.
- **Inputs:** a finished pre-B160 run (harness `legacy_checkpoint=True`, run ID `kamrui-…`), an untagged study, and a one-session dataset; then `--resume-checkpoint <that id>` with the named study.
- **What happens:** refused (`Step1SearchPreflightError`). In the checkpoint folder only `resume_provenance.json` changed. No `step1_complete` marker existed before or after, and the label answer is unchanged.
- **READY's reason is true at the lines:**
  - `unlink` runs only for a Step 1 run ID (`:1274-1277`), and the end marker is written only for one (`:4923`).
  - Label selection looks only at `<label>--step1_*` folders (`:1105-1118`).
  - So a legacy refusal reopens no finished run and changes no label answer.
- **What is left:** a provenance file for a resume that did not happen. In production no program reads that file; only `tests/test_s172_d6_2_checkpoint_reconciliation.py:1832` and the s956a test name it. Main writes the same file for the same command and then goes on.
- **How shown:** run (`test_probe_legacy_checkpoint_refusal_writes`, the `LEGACY dir:` line in `logs/probes_pkg.log`).
- **Correction:** none proposed. Moving it changes D6.2 order, which READY explains.

### N2 (NIT, reading). An automatic pick under a checkpoint resume ends in the D6.2 message.
- **Where:** `window_optimizer_bayesian.py:2377-2379`, then `:2437-2448`.
- **Inputs:** `--resume-checkpoint <step1 id>` with automatic selection, where the bound study's sets differ.
- **What happens:**
  - The study is skipped with its one line.
  - No other candidate is bound, so `_resume` stays False and the D6.2 RuntimeError "NO existing Optuna study was loaded" stops the run.
  - That refusal is correct. Its words do not give the session reason; only the skip line above it does.
- **Correction:** none needed. Possibly a word in the message.

## The questions

1. **Is anything written before the refusal?** Beta's two probes are green on the package (`test_s956a_session_refusal_order`: 6 passed). By my runs:
   - **Named study:** nothing is appended and the study is not marked mixed.
   - **Exact Step 1 checkpoint ID:** marker, provenance and folder bytes are unchanged (package test probe 1). The resume writes wait until after selection: `defer_resume_writes` (`I:4211-4212`) and `_persist_resume()` (`B:2450-2454`).
   - **Label:** it resolves to the exact ID first (`I:3466`), so it takes the same road.
   - **WATCHER's loop-back naming a study:** it sets `resume_study=True` with that name (`watcher_agent.py:3514-3519`), so it is the named case, refused before anything is written.
   - **Legacy road:** see N1. Its reason is true, and it does not damage a finished run.
2. **Legitimate recovery:**
   - **Same dataset after a crash, and the next seed range:** the same offer, so no conflict (package tests `test_matching_*`; s935a 17 passed).
   - **A study made before this package, on a dataset holding every session:** tag None and offer None, so it goes on (the conflict rule, `I:2271-2272`).
   - **The practice loop on a one-session dataset:**
     - A study tagged by this package goes on.
     - An untagged older study with trials is refused when named and skipped by the automatic pick. That is the recorded s935a rule (READY limit 5).
     - I read no practice run, so I cannot say whether such a study is named there.
   - **WATCHER's retry:** a refusal now writes nothing, so a retry finds the study as it was.
   - **New against main:** G1. A named study whose trials are all FAIL or PRUNED is refused, where main opens a fresh study. A person is then needed where none was before. The correction is above.
3. **Automatic selection:** the skip is a `continue`. The loop goes on to older candidates (`test_probe_auto_skips_newer_other_sets_and_resumes_older_matching`: the newer untagged study is skipped and the older matching one is resumed). With no candidate left it opens a fresh study (package test). It does not go on by itself in two cases:
   - when another candidate was refused on identity (RISK-3 refuses the whole pick, unchanged);
   - under a checkpoint resume (N2).
   Both are refusals that existed before this package.
4. **The import inside the loop:**
   - **No circle:** a process that imports only `window_optimizer_bayesian` can import it (0.61 s, first import).
   - **No new cost in a real run:** `window_optimizer.run_bayesian_optimization` imports the module first (`window_optimizer.py:1063`), so in the loop it is a lookup in `sys.modules`.
   - **The same pattern already exists:** `B:127`, `B:1748`.
   - **The same classes:** `test_probe_import_in_loop_is_the_same_module_object` shows that `Step1SearchPreflightError` and `_session_options_conflict` are the module's own objects.
   - **Child processes:** the module has no `__main__` block, so a child cannot hold a second copy of it. The import runs only under `resume_study`.
5. **The two savings:**
   - **The threshold loop:** `_variable` is pure (`A:298-312`). The early stop matched the loop without it in 2000 random cases (`test_probe_threshold_loop_break_is_equivalent`). s947a's threshold-only case is green.
   - **The floor:** on a real two-run generation of the harness, the `trial_number` read with `keys=("trial_number",)` equals the default read element for element, and `step1_generation_row_floor` returns its maximum (`test_probe_floor_read_same_as_default_keys`).
   - **The limit READY states:** a generation missing other columns no longer stops at the floor read.
6. **By the owner's own question:**
   - **No duplicate:** the rule is now one function (`_session_options_conflict`), and the first-trial check uses it.
   - **No performance restriction:** both savings are the same in result.
   - **One unnecessary restriction:** G1. This round turned main's "skip and open fresh" into a refusal for a named study with no COMPLETE trial. It is three lines to undo.
   - **The temporary limitations** are the legacy road (N1, stated) and R1's limits, unchanged.
7. **Planted faults, both caught:**
   - **plantA:** the `continue` after the automatic skip line taken out (`logs/plantA.diff`). Red: `test_automatic_selection_skips_a_study_of_other_sets_with_one_line` and my automatic probe.
   - **plantB:** selection asked with `offered=None` instead of the bounds' range (`logs/plantB.diff`). Red: 4 of 6 in s956a (both matching resumes, probe 1, the automatic skip), and 2 probes.

## Tests run (package tree, each file alone, foreground, 3G scope, no swap, nothing killed)

Every command started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, ran under `timeout 540` and `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0`, with the torch venv first on `PATH` (`/tmp/s966a_bin/run1.sh`). The package tree got a private git folder through `gitenv16.sh` (HEAD e305c197); nothing was exported.

**Grep before running:** I grepped all six files for absolute paths into the repository and for real dataset, pointer, ledger and seal paths. Every hit stays inside `tmp_path` or a made-up folder. The one exception is `distributed_config.json`, which is the tree's own copy, named relative to the tree. So all six ran.

| File | Result |
|---|---|
| `test_s956a_session_refusal_order` | 6 passed |
| `test_s935a_row_number_sessions` | 17 passed |
| `test_s947a_row_identity` | 21 passed |
| `test_sequence_alignment_s909a` | 124 passed (139 s) |
| `test_step1_b123_d4_s409a_lock` | 59 passed (79 s) |
| `test_step1_b123_published_trial_config`, 4 parts by test ID | 143 + 124 + 133 + 130 = 530 passed |
| `test_s966a_probes` (mine) | package: 5 passed, 2 red (G1); with the correction: 7 passed; R1: G1 green (its other probes need R2 code) |

The first attempt at part 00 did not start: test IDs with spaces were split by the shell. It was rerun with quoted IDs and passed.

**Not run:**
- `test_hash_fields_b7_b9_b10_b11` is left to the lead, as ordered.
- Nothing on the forbidden list was run.
- No other test file was run.

**Not tried:** concurrent writers, the partition road (out of this package), a real run, practice-run studies, devices, rigs. Nothing here measures hit rate.

## Files here
- `ATTACK_s966a.md`: this report.
- `proposed_s966a.diff`: G1's correction, against the package tree.
- `test_s966a_probes.py`: my probes.
- `logs/`: every log above, the plant diffs and the b123 parts.
- `SHA256SUMS`.

The last command of the job, `git config --get core.worktree` in this worktree, answered nothing (rc 1). `git status --porcelain` shows only this folder. The temporary folders under `/tmp/s966a_*` are removed.
