# READY: `--no-llm` in WATCHER dispatch, and per-step "passed" texts follow `notifications.info` (s109h), 2026-12-05

Work folder `/home/michael/tfm_worktrees/s109h` (`/mnt/scratch/tfm_worktrees/s109h`), clone of `1637ebe`, with
s109b's set laid on top first. Nothing committed or pushed. No LLM server, Telegram, GPU or pipeline was used.

## Prior record

**Searches run** (clone of `1637ebe`, read-only):

- `grep -rln -i "<pattern>" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
  for: `notifications.info\|classes.info\|info_on_complete\|Class C`; `ensure_running`; `no-llm\|use_llm`; `first 500\|[:500]\|500 char`.
- `grep -rln -i "addendum 14"` over `docs`, `logs`, `logs/e2e_session` of the main repo: **no hit**.
- Read: `logs/e2e_session/OWNER_RULING_s109b_5q_20261205.txt` (whole, 7 lines); s109b's report
  `READY_WATCHER_FIXES_R14_R15_R17_B21_20261205.md` sections Prior record, What was done, Changes, R1-7 table, Files to land, Questions.

| Item | Record | Label |
|---|---|---|
| Per-step pass texts follow `notifications.info`, switch on | `OWNER_RULING_s109b_5q_20261205.txt` item 2 | ALREADY DECIDED (owner 22:15); this change carries it out |
| Three ungated `ensure_running()` in `agents/watcher_dispatch.py` | s109b report, R1-7 table and NEW row; ruling item 3 | ALREADY DECIDED; carried out here |
| A fourth LLM start reached from `watcher_dispatch.py`: Strategy Advisor | no hit (s109b's table lists only the three) | NEW (found here, gated, see question 2) |
| `--no-llm` sets `use_llm=False` | `docs/CHAPTER_10_AUDIT.md:304` (C29) | ALREADY RECORDED (mode) |
| `ensure_running()` is the lifecycle's real start call | `docs/CHAPTER_13_IMPLEMENTATION_PROGRESS_v3_0.md:132` | status only |
| `notifications.classes.info` / `info_on_complete` | no doc hit; the 4 `Class C` hits are unrelated (`class` constructor text) | no prior record of the switch |
| Addendum 14: dispatch keeps 500 chars, a REFUSED line can be lost | no file found (search above); text taken from the brief | UNVERIFIED source; answered below |

**CHANGES A RULING:** none. The S1 boundary (`docs/CHAPTER_14_AUDIT.md:246-251`, via s109b) is untouched.

**Not searched:** the host outside the work folder, the main repo and s109b's folder; ser8; the private repository.

## What was done, in short

1. Every LLM server start in `agents/watcher_dispatch.py` now checks the run's `config.use_llm` (off under `--no-llm`):
   the three sites s109b found, plus the Strategy Advisor call, which starts the server itself.
2. s109b's per-step "passed" texts (`[WATCHER][OK]` / `[WATCHER][NOTE]`) are sent only when
   `notifications.classes.info.enabled` is `true` in the run's `watcher_policies.json`; that key is set to `true`.
   CRITICAL / DEGRADED texts are not gated (tested).
3. 35 new tests, 15 of 15 new mutants killed; s109b's 17 mutants rerun on the final code: 17 of 17 killed.
   All touched suites green before and after.

## s109b's set, laid on `1637ebe` first

`sha256sum -c` in `/home/michael/tfm_worktrees/s109b` against the 7 sha256 in its report: **7 OK**. Copied, then
`sha256sum -c` in my folder: 7 OK. Fixtures: 26 files, `sha256sum -c` against the 26 lines in its report: 0 mismatches.
Its two proposed test diffs applied with `git apply` (owner ruling item 1: they land with the set).

## Changes (file:line in the work folder)

### `agents/watcher_dispatch.py` (owner's file, lands by hand) — patch `docs/drafts/item7_v1/S109H_watcher_dispatch.patch`

How dispatch gets the config: `agents/watcher_agent.py:532` imports `bind_to_watcher`, `:4753` calls
`bind_to_watcher(WatcherAgent)`, so `dispatch_*` run as `WatcherAgent` methods and `self.config` is the agent's
`WatcherConfig`; `main()` builds it with `use_llm=not args.no_llm` (`watcher_agent.py:4456`). The standalone CLI
uses `WatcherConfig(use_llm=False)` (`watcher_dispatch.py:929`). Same source s109b used (`watcher_agent.py:3036`, `config.use_llm`).

| Line | What |
|---|---|
| `:112-118` | `_llm_enabled(self)`: `bool(getattr(self.config, "use_llm", False))`. Default off when the key is missing, as the file's existing evaluation gates (`:257`, `:413`, `:522`, `getattr(self.config, 'use_llm', False)`) |
| `:239-244` | `dispatch_selfplay` `finally`: restart only when `_llm_enabled`; otherwise logs "Not restarting LLM server: LLM disabled (--no-llm)" (was `:231-233`) |
| `:327-329` | `dispatch_learning_loop`: one log line when the LLM is off |
| `:371` | restart after a step returned no result (was `:357-358`) |
| `:388` | restart inside `F2_STEP_FAILED` (was `:374-375`) |
| `:394` | restart before evaluation (was `:380-381`) |
| `:542-548` | `process_chapter_13_request`, `selfplay_retrain`: Strategy Advisor skipped when the LLM is off. `StrategyAdvisor.analyze()` calls `lifecycle.ensure_running()` (`parameter_advisor.py:803-812`, the call at `:809`) and may call the backup LLM (`:839-850`) |

Unchanged on purpose: the `stop()` calls (`:171` before selfplay, `:354` before GPU-heavy loop steps) — stopping is not a start
(see question 3). The evaluation calls were already gated.

### `agents/watcher_agent.py` (inside s109b's R1-4 lines only) — delta `docs/drafts/item7_v1/S109H_delta_over_s109b_watcher_agent.diff`

| Line | What |
|---|---|
| `:235-245` | `info_texts_enabled()`: reads `notifications.classes.info.enabled` from `watcher_policies.json` in the working directory (the run tree), each time, as `_notify_complete` (`:1947-1950`) and `_get_max_training_retries` (`:3263`) read it. `true` only when the value is the JSON `true`; off when the file is missing, unreadable or the key absent |
| `:3662` | Steps 1-4, 6 pass text: `... and not _health_follows and info_texts_enabled()` |
| `:3762-3763` | Step 5 pass text (after its health PROCEED): `if info_texts_enabled():` around s109b's send line |

The send lines s109b's mutants match were kept byte-identical (the Step 5 one is only indented), so its runner still applies.
s109b's patch file `S109B_WATCHER_FIXES_watcher_agent.patch` was regenerated (`git diff 1637ebe -- agents/watcher_agent.py`):
`tests/test_why_report_flags.py` reverse-applies its hunks, so it must match the final file.

### `watcher_policies.json` — delta `docs/drafts/item7_v1/S109H_delta_over_s109b_watcher_policies.diff`

- `:193` `notifications.classes.info.enabled`: `false` → `true`. Only that key. The switch is read only at
  `watcher_agent.py:235-245` (grep for `"classes"` / `info_on_complete` over all `*.py`: no other reader).
- Left as is: `info_on_complete: false` (`:198`, gates the "PIPELINE COMPLETE" text, `watcher_agent.py:1950`),
  and the description `"Pipeline completed cleanly -- optional"` (`:194`), now too narrow (question 1).

### s109b's test file (3 lines) — `docs/drafts/item7_v1/S109H_EDIT_s109b_test_watcher_fixes.diff`

`run_dir(..., policies=False)` copies the repo policy into the temp run tree when asked; its two pipeline drives that
expect pass texts ask for it. Without this, 3 of s109b's tests fail by design (no policy file → switch off).

## Addendum 14 (500 characters of a step's output)

- **WATCHER pipeline steps (`run_step`)**: no longer holds for the Telegram text. `run_step` still keeps
  `result.stderr[:500]` as `error` (`watcher_agent.py:2784` log, `:2793` field), but stderr is always empty there (merged into
  stdout, s109b report) and s109b added `reason_lines` from the last 200 output lines (`:2787-2789`), logged one per line
  and used by the escalation text. Tested by s109b (`test_r14_run_step_failure_keeps_step_reason`, Step 6 REFUSED line kept).
- **Learning-loop dispatch**: calls the same `run_step`, so the reason lines reach the WATCHER log; but the dispatch's own
  failure log shows `error[:200]` (`watcher_dispatch.py:381-383`), which is empty, and drops `reason_lines`. Dispatch sends no Telegram.
- **Selfplay dispatch**: **still holds.** `watcher_dispatch.py:211-212` logs only the *first* 500 chars of selfplay's
  stderr, and none of its stdout. A REFUSED line near the end is lost from the log.
- Not changed (not one line next to my edits). Proposed fix, for the owner's hand-landing:
  - `:209-212`: `for _rl in W.step_reason_lines((result.stdout or '') + '\n' + (result.stderr or '')): logger.error(f"[{run_id}] selfplay reason: {_rl}")`
    (import `step_reason_lines` lazily from `agents.watcher_agent`, as `STEP_MANIFESTS` is at `:303`).
  - `:381-383`: add `reason={results.get('reason_lines')}` to the F2 log line.

## Tests

Commands (TMPDIR and `--basetemp` under `tmp/`): `python3 -m pytest -q -p no:cacheprovider --basetemp=... <files>`;
`python3 tests/test_watcher_safety_repairs.py`; `python3 tests/test_watcher_followup_repairs.py` (the two script suites
that load `agents/watcher_dispatch.py`). Logs: `tmp/before/`, `tmp/after/`.

| Suite | Before (s109b set on `1637ebe`) | After |
|---|---|---|
| pytest `test_watcher_fixes_r14_r15_r17_b21.py` + `test_why_report_flags.py` + `test_watcher_applied_record.py` | 109 passed | 109 passed (with the new file: 144 passed) |
| `tests/test_watcher_dispatch_nollm_notify.py` (new) | — | 35 passed |
| `tests/test_watcher_safety_repairs.py` | 21/21 PASS, rc 0 | 21/21 PASS, rc 0 |
| `tests/test_watcher_followup_repairs.py` | 17/17 PASS, rc 0 | 17/17 PASS, rc 0 |

### New tests (`tests/test_watcher_dispatch_nollm_notify.py`, 35)

Fakes: counting `FakeLifecycle` (`stop` / `ensure_running`), a recording Telegram `Popen`, stubbed `subprocess.run`,
bundle factory, `_evaluate_step_via_bundle`, decision log and `parameter_advisor` module.

- Gate: `config.use_llm` True / False / missing / no config; `--no-llm` wiring to the bound methods of a real `WatcherAgent`.
- Learning loop, `use_llm` off vs on: success (0 vs 2 starts, stops unchanged at 2), no result (0 vs 1), `success=False` (0 vs 1), log line.
- Selfplay: rc 0, rc 1, crash × off/on (0 vs 1 start).
- Chapter 13 `selfplay_retrain`: advisor not created when off; created and run when on.
- Source scan: each of the 4 `ensure_running()` calls has `_llm_enabled(self)` within 4 lines above.
- Switch: on in the repo policy, neighbours unchanged; reader on 7 inputs (missing, bad JSON, empty, false, `"true"`, true, only `info_on_complete`).
- Pipeline drives: Steps 3-4 pass texts on 2 / off 0; Step 5 health pass text on 1 / off 0; with the switch off the Step 5
  RETRY DEGRADED text and a Step 2 failure escalation text are still sent.

### Mutants

`python3 tests/s109h_dispatch_nollm_notify_mutants.py --work tmp/mut_h --out tmp/mut_h.json` (copy:
`docs/drafts/item7_v1/S109H_mutants_s109h.json.txt`): base 35 passed; **15 of 15 killed** — D1-D4 each restart site ungated,
D5 advisor ungated, D6 gate always on, D7 gate default on, D8 gate reads another key, N1 reader always on, N2 reader
truthy (`"true"`), N3 reader reads `info_on_complete`, N4 / N5 each pass-text gate removed, N6 policy switch back off,
N7 DEGRADED text wrongly gated too.

`python3 tests/s109b_watcher_fixes_mutants.py --work tmp/mut_b` on the final code (copy:
`S109H_mutants_s109b_rerun.json.txt`): base 33 passed; **17 of 17 killed**.

## Files to land (final versions, sha256 in the work folder)

| File | sha256 | From / kind |
|---|---|---|
| `agents/watcher_dispatch.py` | `3a6fbc4dc4f0c5d0305e7ac0880153064c04dbdb3cea8989a32e5b126f633a91` | s109h; owner's file, by hand (main: `9d54452d…`) |
| `agents/watcher_agent.py` | `5af140fc0162a2549206216e620b52e2012274c9ca63b53bbc50be11f25bf3c4` | s109b + s109h (s109b alone: `133d5fe4…`) |
| `watcher_policies.json` | `187451b5da13c2697394613842202cdd05a82b7a9f4511ccf43cc214b6832d0c` | s109b + s109h (s109b alone: `08718b03…`); tracked though `*.json` is ignored |
| `tests/test_watcher_fixes_r14_r15_r17_b21.py` | `8b3c806809e2d2ee701d4a7a77c0d65c0ff02853122f1f4e9fee2e6f0368fce2` | s109b + 3-line s109h edit (s109b alone: `aaa22ff5…`) |
| `tests/s109b_watcher_fixes_mutants.py` | `86041a86d79f5178d713f4d03000515c0ff0323c52a693ab667f977a33713cdc` | s109b, unchanged |
| `tests/test_why_report_flags.py` | `d4268148186ff0e166c00d0e729a7e5ccf27e62eb9ee1f86163744de733d165a` | main + s109b's proposed diff (main: `ff272055…`) |
| `tests/test_watcher_applied_record.py` | `43c6aba0a36eaf9614ed52021f5d5a438c36e460888c3075c0060f61404b001a` | main + s109b's proposed diff (main: `381b64d0…`) |
| `tests/test_watcher_dispatch_nollm_notify.py` | `f0b6caf5c4f358318a8c45c113fe1a6e640d1941291e82d0d262d53faee2b3ae` | s109h, new |
| `tests/s109h_dispatch_nollm_notify_mutants.py` | `481648ebf57d5a435a889d72baa89d9d34b154b57bcd7e4ad4ab0edef52a7f0d` | s109h, new |
| `tests/fixtures/run06r1b_20261205/` (26 files) | as listed in s109b's report; 0 mismatches | s109b, unchanged |
| `docs/drafts/item7_v1/S109B_WATCHER_FIXES_watcher_agent.patch` | `55dfb4df2e0021cdc02e8e291e564cebf9214c22e54feef6269f0b2e352fe1d5` | regenerated against the final `watcher_agent.py` (s109b's: `9349b19a…`); read by `test_why_report_flags.py` |
| `docs/drafts/item7_v1/S109B_PROPOSED_test_why_report_flags.diff` | `939507a0d8561bbdd9c86fec335f3467c4159a82c0639d7dac531a5355e221dd` | s109b, unchanged (applied) |
| `docs/drafts/item7_v1/S109B_PROPOSED_test_watcher_applied_record.diff` | `f257adea078da016a5eb406acf32cd6a51ae284fb356dd13137d8d221e7ff66b` | s109b, unchanged (applied) |
| `docs/drafts/item7_v1/READY_WATCHER_FIXES_R14_R15_R17_B21_20261205.md` | `68b356c03ab42ab34a0b9554499621f75320745c65dc6ab169d404248cec5a8a` | s109b report, unchanged |
| `docs/drafts/item7_v1/S109H_watcher_dispatch.patch` | `92477c84732434fefb19ad2fbab35e65c631e661a6b94823b7088a4c056dd6e4` | `git diff 1637ebe -- agents/watcher_dispatch.py` |
| `docs/drafts/item7_v1/S109H_delta_over_s109b_watcher_agent.diff` | `fbdd1ef10825ca5e89652ffa887dde9671cb3f463900db8506d939734920072c` | review aid |
| `docs/drafts/item7_v1/S109H_delta_over_s109b_watcher_policies.diff` | `3e981548dbe80d1c6b2c398a07a7b771f66b9e424de1a6c7605c83d94b6f1bc9` | review aid |
| `docs/drafts/item7_v1/S109H_EDIT_s109b_test_watcher_fixes.diff` | `4ed7daf05e42b4a90e30c283a8c18d21e771f8de7d302363974c75613a533f9b` | review aid |
| `docs/drafts/item7_v1/S109H_mutants_s109h.json.txt` | `95cadf710ee414880997c5afe34b53e942be0a399cba939f1f6d52cf7d23a3e6` | mutant results |
| `docs/drafts/item7_v1/S109H_mutants_s109b_rerun.json.txt` | `cc8118a39ec03d1b5f5bfc3d8d9f012bbb707d43ddac9a65377549687c9e1b58` | mutant results |
| `docs/drafts/item7_v1/READY_DISPATCH_NOLLM_NOTIFY_20261205.md` | (this file) | report |

`tmp/` holds test temp dirs and logs only; not for landing.

## Proposed to-do rows (text for `docs/TODO_CONSOLIDATED.md`; not edited)

- **R1-7 (dispatch):** `DONE (s109h, lands by hand with owner yes): agents/watcher_dispatch.py gates every LLM server start on config.use_llm (--no-llm): selfplay restart, the three learning-loop restarts, and the Strategy Advisor (which starts the server itself). READY_DISPATCH_NOLLM_NOTIFY_20261205.md.`
- **R1-4 (pass texts):** `DONE (s109h): per-step passed texts follow watcher_policies.json notifications.classes.info.enabled (owner 22:15 q2); switch set true.`
- **NEW (fix, proposed):** `agents/watcher_dispatch.py:211-212 selfplay failure logs only the first 500 chars of stderr and no stdout; a REFUSED line near the end is lost. Learning-loop failure log (:381-383) drops run_step's reason_lines. Fix text in READY_DISPATCH_NOLLM_NOTIFY_20261205.md (Addendum 14 section).`

## UNVERIFIED

- Addendum 14's own text was not found (search above); its content is taken from the brief.
- No real WATCHER, dispatch, LLM server or Telegram send was run; all from tests with fakes.
- Real run trees hold their own `watcher_policies.json` copy (s109b report: run06r1b holds the `1637ebe` copy). A run tree
  copied before this lands keeps `info.enabled: false` and so gets no pass texts. Not checked how run trees are seeded.
- What `lifecycle.stop()` does when WATCHER did not start the server: read `llm_lifecycle.py:166-200` only
  (it looks up a server process by `_find_server_process`, not read further).

## Questions

1. **Reading of my file list.** The brief says not to edit `agents/watcher_agent.py` beyond what s109b changed, unless the
   switch lives there. The switch lives in `watcher_policies.json`, yet the pass texts are sent from `watcher_agent.py`. I
   read "beyond what s109b changed" as allowing a change to s109b's own pass-text lines, and kept to them (one helper in
   s109b's R1-4 block, two gate conditions). I also edited 3 lines of s109b's test file. Is that acceptable, or should it
   go back to s109b?
2. **Strategy Advisor under `--no-llm`.** It was a fourth LLM start reached from `watcher_dispatch.py` (not in s109b's
   list). I skip it entirely when the LLM is off, so a `selfplay_retrain` request runs without advisor overrides. Its
   heuristic fallback cannot be called without the LLM start unless `parameter_advisor.py` (not my file) gets a no-LLM
   switch. Keep the skip, or add that switch?
3. **`stop()` under `--no-llm`.** The learning loop still stops the LLM server before GPU-heavy steps and now does not
   restart it. Before, a server that was running ended up running again. Should `stop()` also be skipped under `--no-llm`?
4. Should the `info` description in `watcher_policies.json:194` ("Pipeline completed cleanly -- optional") be updated to
   say it now also gates the per-step passed texts? It was left as is because only the key was in scope.
5. Apply the Addendum 14 fix proposed above (dispatch failure logs)?
