# s754a: item 49, a read by a non-author

ITEM 49 READ: BREAK 0, GAP 3, NIT 5; applies on HEAD yes; ready for the finisher yes, after GAP-1 and GAP-2 (both are fixed in the finisher's to-do edit and READY; no code or hunk changes)

## Prior record

**Searches run** (this worktree, HEAD `684a012`), with `/bin/grep -rlE` / `-rhcE` and the pattern
`item 49|B204|survivor_source|survivors_scored|add_keys_value`:

| Scope | Files hit | Lines |
|---|---|---|
| `docs/PROJECT_FILE_CATALOG.md` | 0 | 0 |
| `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*` | 0 | 0 |
| `docs/PROPOSAL_*` | 1 | 1 |
| `docs/CHAPTER_*` | 5 | 6 |
| `docs/*_AUDIT.md` | 1 | 1 |
| `docs/TODO_CONSOLIDATED.md` | 1 | 7 |
| `docs/BACKLOG.md`, `docs/LEADS.md` | 0 | 0 |
| `docs/exchange/` | 11 | 23 |

I also searched for readers (point 2): `survivor_source|survivors_scored|survivor-source|survivors-scored`, then
`default_params`, then `agent_manifests/prediction.json|"prediction.json"|STEP_MANIFESTS`, then
`manifest_fragments|agent_manifests`, all across every `.py`, `.sh`, `.json`, `.yml`, `.md` file outside `docs/`.
I used `/bin/grep` because the shell's `grep` skips git-ignored `*.json`. I read the hits in the to-do list, in the
v1.4a handoff (`docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:92`) and in
`docs/exchange/to_beta/X-B35-PIN-DEFAULT_R1_ALPHA_REVIEW_REQUEST_step2_pin_by_default.md:157-179`. I only counted the
other exchange, chapter, proposal and audit hits.

| Item raised here | Label |
|---|---|
| Item 49 itself: use `survivor_source=scored` and a `survivors_scored` path on the pipeline route | ALREADY RECORDED: handoff `:92`; row B204 (`docs/TODO_CONSOLIDATED.md:488` at HEAD) |
| B202's test turns red and must be updated | ALREADY RECORDED: row B202 and row B204; Beta request X-B35-PIN-DEFAULT R1 `:179` |
| The workspace maker refuses its own fragment unless the fragment changes | ALREADY RECORDED in s745a's READY (its NEW); confirmed here |
| GAP-1: the to-do check fails on row B222's "this commit" | NEW |
| GAP-2: the READY's base `7495239` is not HEAD `684a012` | NEW (rule: CLAUDE.md "Base sha", point 4) |
| GAP-3: some Step 6 refusals and the hand-run forward-file case are not stated as limits | NEW |
| NIT-1 to NIT-5 | NEW |

CHANGES A RULING: none.

**Not searched:** VM101, SER8, the rigs, the private repository, `logs/` (owner rulings, including `RULING_1512.txt` and
the advisor ruling the row cites), project files outside the repository. The advisor ruling of 2026-12-23 9:17 PM that
the row cites is not in the repository, so I did not check it.

**Inputs:** in `~/s754a_inputs`, `sha256sum -c --quiet SHA256SUMS_lead` printed nothing, exit 0. **STOPPED-MEMORY:** none.
No test, no repository program and no python file of the repository was run. Nothing was blocked or refused.
I applied the hunks in a `git archive HEAD` tree at `/tmp/s754a_tree.P3YA` (with its own `git init`). That tree has
been removed.

---

## 1. The three hunks against HEAD `684a012`

- `git apply --check -v item49.diff hunk_b35_test.diff hunk_loop_workspace_fragment.diff`: all three check clean. Then
  `git apply` and `sha256sum -c after_sha256.txt`: **all three files OK**. `after_sha256.txt` is right for this HEAD.
- `git diff --stat 7495239 HEAD` is empty for the three target files and for `agents/`, `prediction_generator.py` and
  `scripts/make_loop_workspace.py`. Between the READY's base and HEAD, only `docs/TODO_CONSOLIDATED.md` changed (B222 and
  the B202 hash, `684a012`), plus item 5's new files and exchange files (`c7f34e3`).
- What changed, compared with HEAD:
  - `agent_manifests/prediction.json:189-190`: `null` → `"scored"` and `"survivors_with_scores.json"`. Nothing else.
  - `tests/test_b35_step2_pin_default.py`: 5 lines added after `:434`. Nothing else.
  - `docs/drafts/item6_v1/manifest_fragments/prediction.default_params.json`: the two keys move from `add_keys_null`
    to a new `add_keys_value` with the same two values. The file is still valid JSON; `add_keys_null` keeps 4 keys.
- That is exactly what the READY says.

## 2. Every reader of the two values and of `default_params`

**Programs that read the two values from Step 6's manifest.** Each one, and what changes for it:

| Reader | What changes | In s745a's table? |
|---|---|---|
| `agents/watcher_agent.py:2612-2635` (run_step merge), `:3080-3105` (argv; None or `''` skipped) | the pipeline command gains `--survivor-source scored --survivors-scored survivors_with_scores.json` | yes |
| `agents/watcher_dispatch.py:358` `dispatch_learning_loop` → `run_step(step)` | the same as the pipeline route | yes |
| `agents/watcher_loop.py:1592` (`_params`), `:1720`, `:1836` (update `survivors_scored` only, over `:1592`) | argv unchanged; the loop always passes both values | yes |
| `agents/walk_forward_gate_apply.py:1355` (`params_update` = `survivors_scored`, `models_dir`) | none: it overlays the loop's own params | **no** (no change) |
| `agents/watcher_applied_record.py:637-643` | `survivor_source` row dropped when it equals the default | yes. See NIT-5: the key is typed `O` (opaque) at `agents/watcher_applied_types.py:146`, so that row never carried the value |
| `agents/watcher_applied_types.py:145-146` | none | yes |
| `scripts/make_loop_workspace.py:172-184`, `:241-262` | refuses without the fragment hunk; accepts with it (point 3) | yes |
| `scripts/diagnostics/switch_check.py:378-395` | its report shows the new defaults; reports only | yes |
| `scripts/diagnostics/why_report_runner.py:95`, `:172` | reads `models_dir` only; none | **no** (no change) |
| `agents/watcher_loop.py:1580` | reads `config` only; none | **no** (no change) |
| `preflight_check.py:424` | comment only; Step 6 has no preflight inputs (`:437`) | **no** (no change) |
| `agents/step_runner/*`, `agents/agent_core.py:245` | generic `default_params` mergers; no live caller found (only a usage print at `agent_core.py:536`) | **no** (not reached) |
| root `watcher_agent.py:1204-1221` | the stale old copy of WATCHER; no live caller looked for beyond the grep | **no** (not reached) |

**Tests that read the Step 6 manifest or the fragment:**

| Test | What it does with them | Run by s745a? |
|---|---|---|
| `tests/test_b35_step2_pin_default.py:431-435` | byte comparison; the hunk covers it | yes |
| `tests/test_registry_ll_register.py:282`, `:399-438` | compares `git show HEAD:` bytes with the owner command's output (see NIT-4) | yes; it did not see the change |
| `tests/test_watcher_loop_lane_a.py:391`, `:995-999` (forces the six keys back to null), `:1405` | built to hold either form | yes, 30 passed |
| `tests/test_watcher_applied_record.py:291` | rewrites the manifest copy | yes |
| `tests/test_b35_attack_s566a.py:295`, `test_watcher_safety_repairs.py:174`, `test_watcher_followup_repairs.py:175` | WATCHER's manifests | yes |
| `tests/fixtures/loop_replay/loop_harness.py:388-402` → `tests/test_loop_entry_replay.py`, `tests/test_loop_wiring.py` | workspace with the fragments and `--overlay-uncommitted` (default True) | **owed** (READY says so) |
| `tests/test_why_report_runner.py:279` | copies the manifest; reads `models_dir` only | owed (READY says so) |
| `tests/test_step2_recheck_inputs_s109f.py:712` | the manifest name map | owed (READY says so) |
| `tests/test_why_report_flags.py`, `tests/test_why_report_auto.py:152` | hash every manifest before and after a run; unchanged by content | listed or not affected |

The step order in `make_loop_workspace.py` matters for the owed loop tests. The overlay of uncommitted files is copied
first (`:219-235`) and the fragments are merged after (`:238-268`). So in an uncommitted proof tree, the clone gets the
new manifest before the new fragment is merged: equal values, accepted. Without the overlay, the clone would have
HEAD's nulls and the new fragment would be refused. The harness defaults to the overlay, so the owed run should be green.
This is a prediction from reading the code, not a measurement.

**Apart from the four "no" rows above, which need no change, the table misses no reader whose behaviour changes.**

## 3. The fragment's new form, `add_keys_value`

`scripts/make_loop_workspace.py:241-262` (HEAD):

```
if fn.endswith(".default_params.json"):
    ...
    if not rel.startswith("agent_manifests/") or not os.path.isfile(target) or \
            not isinstance(frag.get("add_keys_null"), dict):
        raise Refused(...)
    _merge_default_params(stage, target, frag["add_keys_null"], deltas, ...)
    vals = frag.get("add_keys_value", {})
    if not isinstance(vals, dict):
        raise Refused(...)
    if vals:
        _merge_default_params(stage, target, vals, deltas, ...)
```

`_merge_default_params` (`:172-184`) skips a key that is already present with an equal value and refuses one that has a
different value. After the change: `add_keys_null` still holds a dict (4 keys), and `add_keys_value` holds `scored` and
`survivors_with_scores.json`. Those equal the new manifest, so nothing is added and nothing is refused. This is as the
READY says, and it matches s745a's `demo_other_output.txt` (2). The fragment README already describes this form
(`docs/drafts/item6_v1/manifest_fragments/README.md:17-18`, `:38`).

**A workspace made before this landing** is a clone at an earlier commit with its own `agent_manifests/prediction.json`,
where both values are null. Nothing re-checks a workspace's manifests against the source: `clone_delta` is read by no
program outside `make_loop_workspace.py`. Its Step 6 argv does not change, because the loop passes both values
(`watcher_loop.py:1592`). The only difference is the applied-values record: an old workspace still lists the
`survivor_source` row and a new one does not (NIT-5). A new `create` from the landed main gives the new form.

## 4. The routes by which Step 6 starts

Every route that builds Step 6's command on current output **without** passing `survivor_source` used to run
`intersection` on `forward_survivors.json`. That file is summary-only for every Step 1 run
(`window_optimizer_integration_final.py:4592-4603`, "[S166-ACCUM]"), so the earlier Step 6 failed at the int parse
(s745a demo). I found no route on current output where WATCHER's Step 6 worked before and is refused now.

| Route | Does the change act? | Before → after |
|---|---|---|
| WATCHER pipeline `run_pipeline` → `run_step(6, params)` (`watcher_agent.py:4266`, `:5622`) | yes | intersection on a summary file (exit 1) → scored |
| Loop-back search (B109, `_loopback_continue`, `:3973`) | yes, through `run_pipeline` | same as above |
| Approved request (`watcher_agent.py:5024-5027` `run_pipeline(start, end)`, no params) | yes | same as above |
| `dispatch_learning_loop` (`watcher_dispatch.py:279`, `:358`) | yes | same as above |
| Person: `--run-pipeline --params '{...}'` | yes | intersection-only → **exit 2** (stated limit); `survivors_scored` null or `''` with it → as before |
| Restart from Step 6 (`--start-step 6`) | yes | scored; refusals in GAP-3 |
| Learning loop (`watcher_loop._params`) and gate mode (`_run_steps_gate`, `walk_forward_gate_apply.py:1355`) | no | argv token for token |
| Freshness skip (`check_output_freshness(6)`, `watcher_agent.py:2637-2647`) | no | still skipped when the prediction is newer; stated limit (`--force-step` or a new Step 3/5) |
| Scored file missing | no | WATCHER blocks HARD before and after (it is in `required_inputs`, `prediction.json:8`); stated |

**The refusals the READY names, and whether each is stated as a limit:**

- Intersection-only by hand, exit 2 (`prediction_generator.py:1962-1965`): stated in the READY and the row.
- Scored file missing in Step 6, exit 1 (`:1989-1993`): in the table; WATCHER blocks first. Stated.
- Model from another scored file (`:1507-1511`, `:1521-1525`): stated ("different runs ... now refuses").
- Labels after the history (`:1603-1606`): in the table only. Stated in substance under "different runs".
- An earlier prediction file left in place on a refusal: stated.

Not stated: see GAP-3.

## 5. The changed test

`tests/test_b35_step2_pin_default.py:431-440` after the hunk. It reads `ffdec6d:agent_manifests/prediction.json`, whose
lines 189-190 are `"survivor_source": null,` / `"survivors_scored": null`, the same bytes as HEAD (`git diff ffdec6d HEAD
-- agent_manifests/` touches only `scorer_meta.json`). It asserts that the old two-line block occurs exactly once,
replaces it with the new two lines, and then compares **all bytes** of the working file with the result.

- It holds exactly these two values: any other value, spacing, key order or extra key fails the byte comparison.
- It still catches any other change to `prediction.json`, and to `full_scoring.json` and `reinforcement.json`, which go
  through the same loop without the replacement.
- The `step2_apply` and `bool_flag_args` checks (`:426-429`) and the gate's `apply == "off"` check are untouched.
- The `count == 1` check is on a fixed old commit, so it is always true. It is a guard against a wrong anchor, not
  against drift. That is acceptable.
- Like the other 13 tests in this file, it needs `ffdec6d` in git history: a full clone (owner limit of 6:30 PM, row B202).

## 6. The to-do row and the landing commands, line by line

**Row (`todo_row_s745a.txt`):**
- "Replaces row B204 (`docs/TODO_CONSOLIDATED.md:486` at 7495239)": at HEAD the row is at `:488` (NIT-2). The row text
  being replaced is unchanged since 7495239.
- `agent_manifests/prediction.json:189-190`: correct.
- "Before, it read the miner's summary-only `forward_survivors.json`": the summary-only file comes from
  `window_optimizer_integration_final.py:4594`, not only on the miner route (NIT-2, wording).
- "DONE this commit": allowed by C2 for a row changed by the landing.
- Limits named: intersection by hand, and the applied record. The READY's other limits are not named (different runs
  refuse; freshness skip; earlier prediction left in place). See GAP-3 and NIT-2.

**Commands:**

| Line | Finding |
|---|---|
| `cd /home/michael/distributed_prng_analysis` | full path; good |
| `D=docs/drafts/m1_item49_s745a` | relative, but only after the `cd`; acceptable. The lead must put the folder there first, as the READY says |
| `(cd $D && sha256sum -c --quiet SHA256SUMS)` | no stop written; `--quiet` prints only failures. A stop line is wanted (GAP-1) |
| `git diff --stat 7495239 HEAD -- <3 files>` "must print nothing" | prints nothing at `684a012` (checked). It compares commits only, not the working tree; `git apply --check` covers that |
| `git apply --check ...`, `git apply ...` | clean on HEAD (checked) |
| `sha256sum -c $D/after_sha256.txt` | three OK on HEAD (checked); no stop written (GAP-1) |
| `python3 scripts/todo_landing_check.py` | **will print `FAIL C2 line 499`** unless the lead's edit also fills B222's hash. No stop written (GAP-1) |
| `git add agent_manifests/prediction.json tests/test_b35_step2_pin_default.py docs/TODO_CONSOLIDATED.md $D` | complete for the change. Nothing in `$D` is ignored (`git check-ignore --no-index` printed only the fragment) |
| `git add -f docs/drafts/item6_v1/manifest_fragments/prediction.default_params.json` | the file is tracked and matches `.gitignore:41 *.json`. `git add` of a tracked file needs no `-f`; harmless (NIT-3) |
| `git status --short` | no expected output written (NIT-3). It should show exactly 3 `M` lines plus `docs/TODO_CONSOLIDATED.md` and the `A` lines of `$D` |
| `git commit -m ...`, `git push origin main`, `git push public main` | owner's hand; both remotes. Good |

---

## Findings

### BREAK

None.

### GAP

**GAP-1: the landing's to-do check will fail, and the commands have no stops** (`docs/TODO_CONSOLIDATED.md:499`, `:5`;
READY "Landing" block; `scripts/todo_landing_check.py:172-185`).
At HEAD, row B222 says "DONE this commit (2026-12-24)", and line 5 says "Brought current 2026-12-24 at this commit".
C2 fails any row that says "this commit" and was not changed by the landing. `todo_row_s745a.txt` replaces only B204, so
`python3 scripts/todo_landing_check.py` prints `FAIL C2 line 499: row says 'this commit' but was not changed by this
landing`. The same was true at the READY's base `7495239` for row B202.
Fix, in the lead's to-do edit:
- In B222, "DONE this commit" → "DONE `684a012`".
- On line 5, "at this commit" → "at `684a012`", and a new "Brought current ... at this commit" line for B204.
- In the READY: stop lines after `sha256sum -c` ("prints OK three times; stop otherwise") and after the to-do check
  ("no FAIL line; stop otherwise").
Only the commit, which the owner makes, comes after these steps, so nothing lands in error. But as written, the owner
will hit a FAIL with no instruction.

**GAP-2: the READY's base is not main** (READY `Base: 74952394c6...`; HEAD `684a012`).
The rule (CLAUDE.md, "Base sha" point 4) says a READY whose base differs from the brief's is refused. Measured here: the
three hunks apply on `684a012`, `after_sha256.txt` holds, and nothing that reads these values changed between the two
commits (section 1). So only a restatement is needed, not a rebuild: the finisher's record should say "Base `684a012`",
and the `git diff --stat 7495239 HEAD` guard can stay as it is or name `684a012`.

**GAP-3: some refusals and one hand-run change are not stated as limits** (READY "Stated limits"; `prediction_generator.py:1516-1520`,
`:1588-1591`, `:1599-1602`, `:1567-1569`, `:1985-1987`).
With `scored` now the default on every WATCHER route except the loop, Step 6 also refuses (exit 1, "STEP 6 REFUSED")
when:
- the model's sidecar records neither `training_input` nor `survivor_source.survivor_count`, which means a model from
  before Step 5 v3.1;
- the sidecar has no `holdout_window`/`training_window` `end_draw`;
- the sidecar file is missing;
- the scored rows carry an applied Step 2 stamp and the model does not, or the other way round.

A person who passes their own `survivors_forward` (for example an old list-form file) with no `survivor_source` used to
get `intersection` on that file. Now they silently get `scored`, and their file is only logged as "not read"
(`:1985-1987`). On current output none of these worked before, because the forward file is a summary. They act on old run
folders and on hand runs. These should be added to the READY's limits and the row's limit sentence, or the finisher can
record them as limits. The decision is the owner's.

### NIT

**NIT-1: stale text in the fragment** (`docs/drafts/item6_v1/manifest_fragments/prediction.default_params.json:22`, `:15-20`).
`why_null_is_byte_identical` still says "no caller passes these keys today, so argv is unchanged until the loop fills
them". After the change, two of the keys are not null and the pipeline argv changes. The `cli_flags_reached` line
numbers (`prediction_generator.py:1371`, `:1376`, ...) are stale: the flags are now at `:1840`, `:1845`. That part was
stale before this change. No program reads these fields.

**NIT-2: the row's wording** (`todo_row_s745a.txt`):
- "`:486` at 7495239": the row is at `:488` at HEAD.
- "the miner's summary-only `forward_survivors.json`": every Step 1 run writes it summary-only
  (`window_optimizer_integration_final.py:4594`).
- The row names two limits. The READY's "different runs refuse" and "freshness skip" limits are not in the row.

**NIT-3: commands** (READY "Landing"): the `-f` in `git add -f` is not needed for a tracked file; `git status --short`
has no expected output written.

**NIT-4: `tests/test_registry_ll_register.py` never sees this change** (`:399-438`; `scripts/proof_main_reds.json:6-13`).
The test compares `git show HEAD:` manifests with the owner command's output (`579dbb7` + `schema_check`). It checks
`reinforcement.json` first, which is already red and listed, so `prediction.json` is never reached. That comparison
would already fail at HEAD: since `579dbb7`, item 6 added `seal_pool_ledger` and five more keys. After landing, the
test's one listed failure is the same, so no new red name appears. A green result there says nothing about item 49.
The READY states this partly ("it did not see this change").

**NIT-5: the applied-values record differs by workspace age** (`agents/watcher_applied_record.py:637-643`;
`agents/watcher_applied_types.py:146`).
A workspace made before the landing keeps null defaults, so its loop records still list `survivor_source`; a workspace
made after does not. The row is typed `O` (opaque), so it held only the key name, never the value. The record loses
less than the READY's limit suggests, but the two record shapes will coexist until old workspaces are retired.

---

## Answers to the six questions, in short

1. Yes, all three apply on `684a012`; they change exactly what the READY says; `after_sha256.txt` is right.
2. No reader whose behaviour changes is missing. Missing from the table but unaffected: `walk_forward_gate_apply.py:1355`,
   `watcher_loop.py:1580`, `why_report_runner.py:172`, `preflight_check.py:424`, `agents/step_runner/*`, `agent_core.py:245`.
3. Yes, `make_loop_workspace.py:241-262` reads `add_keys_value` after `add_keys_null`, with equal values skipped. An
   older workspace keeps null defaults; its Step 6 argv is unchanged; its record differs (NIT-5).
4. The change acts on the pipeline, loop-back, approved-request, `dispatch_learning_loop`, hand and restart routes. It
   does not act on the loop, gate mode or a freshness skip. The only route where Step 6 worked before and is refused now
   on current output is the intersection-only hand run, which is stated. The other refusals are in GAP-3.
5. Yes: it holds exactly the two values, and the byte comparison still catches any other change.
6. The row is right apart from NIT-2. The `git add` list is complete. The to-do check will fail on B222 unless the
   lead's edit fills `684a012` (GAP-1). The base must be restated (GAP-2).

Nothing here measures hit rate. No seed or candidate was looked for.
