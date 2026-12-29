**BREAK 0 · GAP 0 · NIT 2 — the package can go on.** Q1 (Beta R2) is closed for every form tried, through the one shared road all three callers use.

# ATTACK s938a: items 52 + 53, fourth round (a short read of the delta since R2)

Base: `99976d3` (checked first: `git rev-parse --short=7 HEAD` = `99976d3`). Package: `package_item52_53.diff`, sum `7bddaab015fa8f1d…` (checked), applied cleanly with `git apply` to a `git archive HEAD` tree. HEAD has no program change since `9691f25`; `git diff --stat 9691f25 HEAD -- '*.py' '*.json'` was empty.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s938a_inputs` returned rc 0 with no output, so every file matched.
Proof and scratch folders: `/tmp/s938a_t/` (trees `new`, `old`, `mut`, the private git index and objects, and the work folders). It was removed at the end of this job.

## Prior record

**Searches run** (in the worktree at `99976d3`):
- `grep -rlI -e <pat> docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, with these patterns: `grade_draw_time`; `object_pairs_hook\|repeated name\|names twice\|duplicate key`; `ITEM52\|item 52\|items 52`.
- Code: `grep -rn "load_json_safe"`, `grep -rn "stream_draw_times\|DRAW_TIME_SWITCH\|grade_draw_time"`, `grep -rn "load_sealed_grading(\|grade_sealed_ledger("`, and patches of `json.loads` or `load_json_safe` across `*.py` in the package tree.

**Documents found:**
- `docs/exchange/from_beta/X-M1-ITEM52_R1_BETA_REVIEW.md` and `X-M1-ITEM52_R2_BETA_REVIEW.md`, plus the R1 and R2 requests in `docs/exchange/to_beta/`. R2 Q1 is the subject of this round.
- `docs/exchange/DEFERRED.md:82-83` records the R1 Q4 and R2 Q2 exemption limits as deferred.
- `docs/exchange/from_beta/X-NOTICE-WRITER_R1_BETA_REVIEW.md:68` covers repeated names in another input, and Beta cites it.
- `docs/TODO_CONSOLIDATED.md:551` (B150, NaN/Infinity) matched on a keyword only. I read it, and it does not concern this subject.

**Labels:**
- Q1 closure: ALREADY RECORDED as the open question (Beta R2 Q1). This report gives its status.
- NIT 1 (the same value written twice now stops): NEW.
- NIT 2 (the KE10 "twice elsewhere" case does not check the recorded sum): NEW.
- Beta R2 Q2, Q4 and the ledger-link alias: ALREADY RECORDED (R2 review; `DEFERRED.md:83`). I do not disagree that they are stated limits.
- Nothing here CHANGES A RULING.

**Not searched:** the host, the ser8 archives, the private repository, project files outside the repository, and `logs/e2e_session/` owner-ruling files.

## The delta read (8 program lines, `chapter_13_diagnostics.py`)

- `load_json_safe(..., pairs=None)` passes `object_pairs_hook=pairs` to `json.loads` (`chapter_13_diagnostics.py:135,153`).
- `_said_once` maps a name that appears twice in one object to `None` (`:291-294`).
- `stream_draw_times` is the only caller that passes it (`:311`). A `None` block or `None` mode then fails the existing check at `:313-314`, which raises before anything is graded.

## Q1: is it closed? Yes, for everything tried

**One road.** Every non-test caller of the grader reaches the switch through `load_sealed_grading` → `stream_draw_times` (`chapter_13_diagnostics.py:407`):
- the loop, through `chapter_13_orchestrator.py` run with `--pool-source sealed` (`agents/watcher_loop.py:1519-1528`);
- the diagnostics main (`:1476`);
- the pre-release preview (`:1397`).

The repository has no other reader of `grade_draw_time` (grep, all `*.py`/`*.json`/`*.sh`). The one other program caller of `pool_contract.grade_sealed_ledger` is `scripts/practice/random_control.py:123`, a practice side stream, which is exempt by design. I did not exercise it.

**Probes** (`probes/probe_q1.py`, log `logs/probe_q1_new.log`). They run on KE10's own made-up late stream: seal at 09:00:01 against a draw at 09:00:00, with the same helpers `fresh`, `_late_stream`, `_draw_cfg` and `grade_due`. Each fault ran with `all_new_draws` False and True. It had to raise and name `watcher_policies.json`, write no grade line, and give `ERROR_NOT_FROZEN` with `counted_due` false once a single "on" was put back.

| Form of "twice" | Result |
|---|---|
| `mode` escaped `\u006dode`, "on" first / "on" last | refused ×2, then ERROR_NOT_FROZEN |
| block name escaped `\u0067rade_draw_time` beside the plain one | refused ×2, then ERROR_NOT_FROZEN |
| both names fully or partly escaped | refused ×2, then ERROR_NOT_FROZEN |
| both at once (mode twice inside a block that is itself twice) | refused ×2, then ERROR_NOT_FROZEN |
| mode three times (on, off, off) | refused ×2, then ERROR_NOT_FROZEN |
| tabs, CR LF and blank lines between the tokens | refused ×2, then ERROR_NOT_FROZEN |
| the block three times, one of them a string | refused ×2, then ERROR_NOT_FROZEN |
| "on","on" and "off","off" | refused ×2 (see NIT 1), then ERROR_NOT_FROZEN |
| byte order mark + twice | refused (JSONDecodeError, "cut short or damaged") |
| UTF-16 + twice | refused (UnicodeDecodeError, "cut short or damaged") |
| a single "on" at its place, with a duplicate only in a sub-block of the switch | ERROR_NOT_FROZEN (correct; my probe first filed it under "must raise", which explains the 2 "BAD" lines in the log) |
| "on" only in another block, "off" at the switch's own place | GRADED_HIT (correct: the switch's own place says off) |

The test file itself (`tests/test_stage_release_k3.py`, package tree): GATES 17/17 PASS, and KE10 passes with all 12 fault cases and the "twice elsewhere" case. KX0 is CRASH with `AttributeError: module 'pool_contract_baseline' has no attribute 'key_grade_lines'`. The tree without the package gives the same text (`logs/k3_new.log:19`, `logs/k3_old.log:17`), so it is not caused by the package.

## Q2: does the delta stop anything it should not? No, apart from NIT 1

**A file with the switch written once:**
- single on → ERROR_NOT_FROZEN; single off → GRADED_HIT; no block → GRADED_HIT;
- the shipped `watcher_policies.json` with its block set to on → ERROR_NOT_FROZEN;
- duplicate names elsewhere (top level, another block, a sub-block of the switch) → the same results as without them.

All of these are in `logs/probe_q1_new.log`.

**Every other caller of `load_json_safe`** passes no `pairs`. They are in `chapter_13_diagnostics.py` at lines 204, 206, 226, 236, 618, 630, 687, 1500 and 1685, and `chapter_13_orchestrator.py:53` imports it. CPython's `json.loads` takes the same default-decoder path when `object_pairs_hook is None`.

Measured (`probes/probe_q2.py`, `logs/probe_q2.log`): the old and new `load_json_safe` were compared on 9 made-up files under three default settings. The files were: plain, duplicates, damaged, BOM, UTF-16, NaN, a list holding duplicates, the shipped policy file, and a missing file. Across 27 cases the results, error type and error text, and `sha_sink` contents were identical (`Q2 DIFFS=0`).

**Replacements or wrappers:**
- `tests/test_chapter13_previous_result.py:448` replaces `load_json_safe` with `broken(*a, **k)`. It accepts the new argument, and that test only calls `load_previous_diagnostics`, which does not reach `stream_draw_times`.
- The mutation table in `tests/test_hash_fields_b7_b9_b10_b11.py:1071,1073` matches source lines the delta did not change.
- The `json.loads` patches in `tests/test_owner_notice*.py` are for another module and use `(s, *a, **k)`.

Nothing else replaces or wraps it.

## Q3: the record

`sums[path] = hashlib.sha256(raw)`, where `raw` is the same bytes object that was decoded and parsed (`chapter_13_diagnostics.py:144-155`). The hook changes only the parse, not the bytes. Measured: for every single-switch case above, `draw_time_policy.sha256` equals the sha256 of the file's bytes, including the files with duplicate names elsewhere.

## Q4: planted fault

I made a fault of my own in a copy of the package tree (`logs/planted_fault.diff`). `_said_once` drops a repeated name instead of mapping it to `None`: `{k: v for k, v in pairs if names.count(k) == 1}`. With this fault, a repeated block disappears, the switch reads as absent ("off"), and the late seal would count.

KE10 caught it: `KE10 BEHAVIOUR [KE10] block twice, off last: graded without the switch`, `GATES 0/1 PASS` (`logs/k3_mut_KE10.log`).

## Findings

**NIT 1: the same value written twice now stops grading.** `chapter_13_diagnostics.py:291-294,313`.
- Input: `{"grade_draw_time": {"mode": "off"}, "grade_draw_time": {"mode": "off"}}`, or `"mode": "on", "mode": "on"`.
- What happens: before the delta it graded (off) or checked the draw times (on). Now it raises "...must be 'off' or 'on', written once; nothing is graded" and nothing is graded until the file is fixed.
- How shown: run (`logs/probe_q1_new.log`, rows "on on" and "off off").
- My view: this is a stop that names the file and the fix, never a wrong count, and it is consistent with "a name twice says nothing". No change proposed; it is noted so it is a known behaviour.

**NIT 2: the new KE10 "twice elsewhere" case checks only the state.** `tests/test_stage_release_k3.py:1258-1263`.
- What it misses: the case does not check that `draw_time_policy.sha256` is the sum of the file with the duplicates.
- How shown: reading. My probe checked it and it matches.
- Smallest correction, if wanted: add `and blk["draw_time_policy"]["sha256"] == sha256_bytes((d / "watcher_policies.json").read_bytes())` to that check. This is optional, so there is no diff file.

## Tried and found right
Everything in the Q1–Q4 sections above.

## Not tried
- The full loop and the orchestrator as a subprocess. I relied on the shared function, which I read; these runs are on VM101.
- `scripts/practice/random_control.py:123`, which is practice and exempt.
- Locales other than the box default for `_text_mode_str`.
- Every test file other than `test_stage_release_k3`, and every forbidden file.
- Beta's Q2, Q4 and the ledger-link alias, which are known and stated limits.

**Memory:** every run used `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0`, one at a time in the foreground. No process was killed.

**Path grep:** `tests/test_stage_release_k3.py` has no absolute path into `/home/michael/distributed_prng_analysis` and no real dataset, pointer, ledger or seal path. Its `WORK` folder was pointed at `/tmp` through `K3_SELFTEST_DIR`.

**Git:** `git show 2eb65de:pool_contract.py` was needed by the test. I used `probes/genv.sh` (the `gitenv15.sh` pattern), with a private index and object folder in `/tmp/s938a_t` and no commit or clone.

## Logs
`logs/k3_new.log`, `logs/k3_old.log`, `logs/k3_mut_KE10.log`, `logs/probe_q1_new.log`, `logs/probe_q2.log`, `logs/planted_fault.diff`; probes in `probes/`. The sums are in `SHA256SUMS`.
