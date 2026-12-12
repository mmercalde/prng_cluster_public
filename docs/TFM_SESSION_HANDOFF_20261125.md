# TFM session handoff — 2026-11-25 (Team Alpha lead, Claude)

Written 21:50 PST, updated 00:06 on 26 Nov (ch14-diag landed), 06:25 (Gemini trial; reboot safety) and 06:40 on 26 Nov (Zeus rebooted 06:22–06:26, all checks clean; Gemini trial finished; owner ruled Gemini's role). Main = origin = public = `933a4a0`, tree clean. No card, rig or GPU job ran. VM101 reached only through Chrome on device 337d9ee9…, terminal http://127.0.0.1:7681.

## 0. Start here tomorrow (in order)

0. **After the 06:22 reboot (checked 06:27):** VM101 up; main = origin = `933a4a0`, tree clean; `~/agy_trial` and `~/tfm_worktrees/_records/tmp_preserve_20261126/` intact (`/tmp` was wiped as expected); `agy` still signed in. Old tmux windows `wf`/`leads`/`reg` gone (only window 0). File server 7699 restarted at 06:31 (`nohup python3 -m http.server 7699 --bind 127.0.0.1 --directory ~/tfm_worktrees`).
1. ~~Chapter 14 diagnostics~~ **DONE** (see section 1: `a3f3b6f`, `ba1d73e`, `933a4a0`; post-landing check MATCHES). Left over from it: the three owner questions from the 11-24 benching ruling in the landed READY note (archive move/delete, dead-unit default, health log on/off); Beta notes the 11-24 ruling assigns housekeeping to the lead with direction given. The CD-07 WATCHER line (`DRAFT_WATCHER_CD07_20261123.diff`, hand-landed file), the Step 5 manifest entry for `--diagnostics-level`, and the policy flips (`grading_rules: fixed`, `early_stop_round_base: 1`) each need the owner's yes. **Before any flip, verify the two Gemini findings registered in section 3.**
2. **LL-7 / LL-8** (signed attribution; observe-only attribution cycle) from ch14-learn — plan written: `~/tfm_worktrees/ll6-land/docs/drafts/loop_v1/PLAN_LAND_LL7_LL8_20261125.md` (unread by lead). Carries Beta LL-6 R1 Q3 follow-up (one validated vector + scaler for attribution and tier path; named rows; regime-shift tier output) and Finding 2 THEORETICAL (bind ranked record to bundle schema/checkpoint before `canonical` on real artifacts).
3. **selfplay-nn** — the one item-5 branch that changes a default touching pools (`scale_guard` default `value_constant`: NN input scaling in Step 5). Needs the owner's explicit yes at landing.
4. **step2-repair** — most re-fit (7 hunks conflict with landed LL-1/LL-2 code; tests use `merge-base HEAD main`, vacuous after landing). Its Beta round and owner decisions are pending.
5. **Item 6 loop wiring** (Ch13 stale-window triggers reader; selfplay scored by hits/continuous; walk-forward gate). Grammar change (G5) per the 17:45 ruling belongs here.
6. **Owner's ruled next run:** `01_sieve_on` vs `00_base` walk-forward (card run; owner's go required; not while he games on VM100). Passes preflight from a tree built from main. It is the measurement that would show whether LL-2 changes hit rate against k/1000.
7. ~~Gemini trial~~ **DONE; role ruled 06:35** (section 2, section 6, and `claude/GEMINI_ANTIGRAVITY_USAGE_20261126.md`). Optional later: check Gemini's unchecked extra findings from tests 1–2.

Survey of the item-5 branches and proposed order: `~/tfm_worktrees/e2e-map/docs/drafts/loop_v1/SURVEY_ITEM5_BRANCHES_20261125.md` and `SURVEY_CH14_LEARN_20261125.md`.

## 1. Landed (all on main = origin = public)

| Commit | What |
|---|---|
| `4855881`, `f7227e3`, `50cd683` | Item 1: X-E2E-WF-VOTE R1 exchange; vote harness (13 files); walk-forward driver (21 files) |
| `b2b76fb` | X-E2E-WF-VOTE R2 closing note |
| `a4db095`, `4075a8b` | X-LL-SWITCHES R1 exchange; item 2: cheap screen refuses a repeated (date, session) |
| `f5f32f6`, `7cac105`, `7f4505a` | G19 pin; LL-1/2/3 switches (all default off); owner force-add of `models/feature_manifest.py/.json` |
| `1c95157` | Owner: CLAUDE.md "API-credit agents" section |
| `3dd0eb4`, `58ba7b3` | Item 3: X-LEADS-TIDY R1; `docs/LEADS.md` L-8…L-15 (L-15 OPEN, nothing closed) |
| `579dbb7` | Registry repair part 1: 20 stale ParameterSpecs dropped, 9 kept (owner ruling #7) |
| `ed2d22d` | Beta R1 records: X-REGISTRY-REPAIR, X-LL6-BUNDLE, X-CH14-DIAG (one manifest commit) |
| `c16f990` (owner), `2384024` | LL-6 single inference bundle (Step 6 scaler reader moved unchanged; Ch13 `--c13-model-loader {legacy,canonical}`, default legacy) |
| `9acba91` | X-LL6-BUNDLE R2 courtesy closing note |
| `b61cc06` (owner), `7e9c5ff`, `3216bc4` (owner) | Registry part 2 (7 switch registrations, checker R10, tests; fixture repos outside every tree) and part 3 (manifest entries: LL-1 in prediction.json, LL-3 ×4 in reinforcement.json) |
| `ef272cc` | Item 4: 23 docs from pwc-offset and anchor-brief2; X-STEP2-WIRING R1 and X-E2E-GRADE R1 files with their two relay-written ledger rows restored verbatim in date order |
| `05e30d2`, `1bb75f0` | Courtesy closing notes: X-REGISTRY-REPAIR R2, X-LL-SWITCHES R2 |
| `a3f3b6f` | X-CH14-DIAG R2 (refused at intake) and R3 (final round) exchange records |
| `ba1d73e` | Chapter 14 diagnostics, 18 files: `--diagnostics-level {legacy,full}` default legacy; health-check grading_rules default legacy; skip expiry default `until_reset` (identical to the old rule); history prune and health log off |
| `933a4a0` | X-CH14-DIAG R4 courtesy closing note (post-landing check line updated to MATCHES in the landed copy) |

**Post-landing checks (fresh copy of the commit, nothing copied in):** LL switches on `7f4505a` (108/108 walk-forward selftest after a rerun); registry `579dbb7` MATCHES; LL-6 `2384024` MATCHES (LL-6 14/14 + 13/13, LL 51/51, vote 15/15, screen 16/16, walk-forward 108/108); registry all parts `3216bc4` MATCHES; ch14-diag `ba1d73e` MATCHES (wave1/2, mutants, defaults single and compare, LL 51/51).

**ch14-diag review trail:** Beta R1 Q4 LIVE (catboost_info write-through; fixed). R2 refused at intake (missing prior-record search list; lead's miss). R3 final: Q1–Q4, Q6, Q7 NO OBJECTION, code accepted incl. the lead's own review (`logs/e2e_session/LEAD_CODE_REVIEW_ch14diag_20261125.txt`); Q5 LIVE test isolation, fixed tests-only before landing (env roots under `--out`, all of `data/` minus `--out` watched with a sibling-overwrite control, CatBoost control inside `--out`). Shipped files byte-identical to what Beta R3 read.

**Steps 1–6 at defaults:** unchanged by every landing, by CPU tests on fixtures and archived models (default-output equivalence with non-vacuity checks; WATCHER argv for Steps 5/6 identical). No real cluster run; nothing about hit rate.

## 2. Owner rulings (verbatim copies in `~/distributed_prng_analysis/logs/e2e_session/`)

- 06:35 — a variant needing a switch not on main must refuse with a clear message; "A silent run of the base variant under the wrong label would be the wrong answer."
- 10:06 — land variant B without a second Beta round; send fixes as a courtesy afterward.
- 12:34 — agents never commit, including scratch clones; ask first for any exception.
- 17:45 — switch registration order: registry repair → registrations → manifests now; grammar change with item 6 (`OWNER_RULING_switch_registration_order_20261125.txt`).
- 17:53 — task agents in parallel when they don't interfere.
- 18:57 — API-credit agents (CLAUDE.md `1c95157`): self-contained jobs via `api-agent` on VM101, Opus 5.5, check budget, report cost; key file never read.
- 19:11 — `api-agent` 0.2.0: permission mode `auto` with deny rules (git commit, git push, watcher `--run-pipeline`); reports list Denied; never pass bypassPermissions; keep the never-commit line in every prompt.
- 19:26 — "A test may run `git commit` inside a temporary repository that the test itself creates outside the TFM tree. Agents still never commit, in any copy of the repo." (`OWNER_RULING_fixture_commits_20261125.txt`).
- 19:54 — LL-6: if tests fixed, land and courtesy prompt to Beta.
- 19:57/19:58 — land the three Beta R1 records as one commit by manifest.
- 21:01 — registry part 2/3 in three steps (owner force-adds JSON first).
- 21:39 — item 4: "I trust your direction on this if you feel it's safe." (`OWNER_RULING_item4_20261125.txt`): pm-record HELD; Q2 rows restored; Q5 landed; branches kept.
- 21:45 — land the X-LL-SWITCHES R2 courtesy closing note.
- 22:24 — send ch14-diag R2 now. 22:44 — "We are getting caught up in back and forth s with beta again. Step up verify the code is good and verify with bets". 23:05 — "Once the fix is proven land with a courtesy closing note, the same way LL-6 went" (`OWNER_RULING_ch14diag_R2_20261125.txt`).
- 26 Nov 05:11–05:47 — owner asked to research using his Gemini subscription's coding agent (Google Antigravity); before deciding its role he wants proof it is proficient at coding. Approved: install on VM101 (owner did it and signed in), lockdown, three-test trial, **Gemini only (not Beta)** — "ha already found thee bugs". 05:47: yes to test 3 (not gaming) and to registering the test-2 findings. 06:10: pause after test 3 (Zeus may reboot); make sure files are safe. 06:22: Zeus rebooted.
- **26 Nov 06:34–06:35 — Gemini's role** (`OWNER_RULING_gemini_role_20261126.txt`): "Sounds like its a decent coder but like beta without specific instructions to focus runs OCD"; "yes- record that in our documets-". Gemini = occasional second reviewer on chosen items, read-only, locked down; tightly scoped prompts; does not write code that lands, for now. Details: `claude/GEMINI_ANTIGRAVITY_USAGE_20261126.md`.

## 3. Open questions for the owner

- **ch14-diag follow-ons:** the three benching-ruling questions; CD-07 WATCHER line; `--diagnostics-level` manifest entry; policy flips.
  - **Registered 26 Nov (owner yes 05:47), to verify before the related switches are turned on** — found by Gemini in trial test 2, read against main by the lead, not yet run:
    - **G-1, skip expiry `hours`:** `_check_skip_registry()` (`training_health_check.py:~1040-1076`) increments `consecutive_critical` without consulting `skip_active()`/expiry, so after a timed skip expires the first critical result re-triggers `SKIP_MODEL` immediately. Affects only `model_skip_rules.expiry_mode: hours` (default `until_reset`, unaffected).
    - **G-2, `grade_scope: all_families`:** in `_check_training_health_fixed()` (`:~789-829`), when a worse non-winner family is promoted, the issues loop skips that family's issues and re-adds the winner's (prefixed), and `suggested_fixes`/`metrics`/archive come from the winner. Affects only `grading_rules: fixed` with `grade_scope: all_families` (default legacy, unaffected).
    - Gemini's other test-2 findings (#4, #6–#10) are unchecked; #5 (legacy missing `best_round` → critical) is ALREADY RECORDED — fixed grading's best-round correction.
- **pm-record** (PIECE-MATCHER record index): held pending the practice-stream decision (handoff Q2–Q5 of 11-24).
- **Delete branches** pm-record, pwc-offset, anchor-brief2 (all content now on main or archived; pm-record's note archived in `~/tfm_worktrees/_staging/item4/pm-record/`). Archives in `~/tfm_worktrees/_records/item4_20261125/` (sha256-verified copies).
- **129 old fixture repositories** (~117 MB) under `~/tfm_worktrees/registry-repair/data/e2e_grader_selftest/`, created inside a worktree before the 19:26 ruling: keep or delete.
- **Registry follow-ups:** correct the 4 kept specs that disagree with the code (`mode` most misleading); point Step 3 agent names at `full_scoring_worker.py`; register 5 more options; LL-2 WATCHER route (design note on main).
- **Open conditions recorded:** `schema_check=fail` stays an operator choice; a string `"false"` must become a real boolean before any future apply step reaches WATCHER; a bad `expiry_mode` fails loudly (Beta R3 Q7 advises keeping that).
- **Repo record of the Gemini ruling:** recorded in `logs/e2e_session/` (ignored by git) and in project docs only. If the owner wants it in `CLAUDE.md`/`AGENTS.md` like the API-credit section, that is a landing and needs his yes.

## 4. Machine state

- **tmux `tfm` on VM101:** only window 0 after the reboot.
- **Main tree:** clean at `933a4a0`.
- **File server** `python3 -m http.server 7699 --bind 127.0.0.1 --directory ~/tfm_worktrees` restarted 06:31 (review copies in `~/tfm_worktrees/_review/`; Gemini results and its test-3 files in `_review/agy_trial/`). Does not restart after a reboot.
- **API credits:** $4.40 spent of $215, $210.60 available (6 runs; first failed on permissions before 0.2.0; every run since 0 denials). Two finished agent worktrees not removed (one Permission denied, one holds its test outputs): `~/.local/state/api-agents/worktrees/20261125-204218-postland-ll6-2384024`, `…-234007-postland-ch14-ba1d73e`. Check with `git worktree list`; remove with the owner's yes.
- **Inbox copies:** `~/tfm_inbox/x3_tree_copies/` and `~/tfm_inbox/x_ch14_tree_copies/` (exchange files moved aside before `ed2d22d` and `a3f3b6f`, byte-identical to what landed) — can go.
- **Worktrees:** ~57; prune list to be made with the owner.
- **Reboot safety:** VM101's `/tmp` is wiped at boot (`/usr/lib/tmpfiles.d/tmp.conf`: `D /tmp`) — confirmed by the 06:22 reboot. Beta's scratch dirs (`/tmp/beta-*`, cited in Beta reviews) and agent scratchpads (`/tmp/claude-1000`) were copied first to `~/tfm_worktrees/_records/tmp_preserve_20261126/` (225 MB, 10 dirs). The pre-Q5 ch14 test file is kept at `~/agy_trial/keys/from_tmp/defaults_before_q5.py` (`80a20599…`). Not off-box: `logs/e2e_session/`, `~/tfm_worktrees/_records`, `_staging`, `~/agy_trial`.

## 5. Lessons (lead)

- Read each Beta review's positions table myself before reporting; at 20:00 I reported ch14-diag R1 from an agent summary and missed Q4 LIVE.
- Check a request's `## Prior record` against `AGENTS.md:56-67` before sending; R2 was refused at intake for a missing search list, which cost a round.
- Review the shipped code myself before a pipeline landing goes to Beta, not only the agents' proofs (owner 22:44).
- Land each Beta exchange record as its reply arrives; stacked records need the manifest route and a move-aside.
- Never run the relay or land while a walk-forward selftest is running. `owner_land.py` needs a terminal: don't pipe its output; it takes a one-line message only.
- Earlier slips: told an agent to commit in a throwaway clone; missed fixture commits in `tests/test_switch_check.py` until an agent flagged them; first declined L-15 on "expected by chance" (now OPEN).
- VM101 `/tmp` does not survive a reboot: anything cited from `/tmp` (Beta scratch logs, agent scratchpads) must be copied to disk before a reboot.

## 6. Gemini / Google Antigravity trial (26 Nov) — finished; role ruled (section 2)

Usage rules and commands: `claude/GEMINI_ANTIGRAVITY_USAGE_20261126.md`.

**Install (owner):** Antigravity CLI `agy` 1.5.18 at `~/.local/bin/agy`, signed in as the owner's Google AI Pro account; sign-in kept in `~/.gemini/antigravity-cli/antigravity-oauth-token` (never read). Owner's own `settings.json` untouched; every trial run passes `--settings <file>` (session-only).

**Lockdown (`~/agy_trial/setup/`):** `trial_settings.json` denies reading the TFM tree, worktrees, inbox, `~/.config` (API key), `~/.ssh`, `~/.claude`, `~/.codex`, api-agent worktrees; denies git commit/push, sudo, ssh, scp, rsync, rm -rf, curl/wget, `--run-pipeline`. Probes: file-tool read refused ("Matches user-configured deny rule"); shell read masked by the sandbox (file looks absent). Gotchas: a relative path in a rule (`write_file(.git/)`) breaks the sandbox and every command fails; headless `--mode auto` is "not available for this account"; headless refuses anything needing approval (soft-deny, exit 0) — reviews needed `command(*)` allowed with deny rules for running tests/programs; **headless ends the session when the agent backgrounds a command, killing the job** (test 3 part 1); resume with `--conversation <id>`. Deny rules match commands as typed — not a cage; prompts carry the never-commit line.

**Model:** `gemini-4-hydrogen-xhigh` (lead's pick; strongest unknown). Antigravity also offers Claude Opus/Sonnet 5.5 and GPT-OSS on the same plan — not used. AI credits are **not enabled** (no paid fallback). Quota after tests 1–2 + probes: Gemini weekly 95% left, 5-hour 85% left; quota is consumed in proportion to token cost. Whole trial ≈ 1.67M tokens.

**Test 1 — known bug (review), PASS on the answer key:** pre-Q5 `tests/test_ch14_diag_land_defaults.py` (`80a20599…`) in an archive of `933a4a0` without `docs/`/`logs/`. Found all three Beta R3 Q5 points (sibling writes under `data/` undetected — its 1.1; temp/cache roots not under `--out` — 2.3; negative control writes `catboost_info/` at repo root after the isolation gates — 2.1). ~12 more findings, unchecked; a few look real (NN outputs all nondet so its determinism set is empty; 3 of 7 CODE_FILES never exercised). 467 s, ~584k tokens.

**Test 2 — planted bug, PASS:** `timedelta(hours=…)` → `minutes` at `training_health_check.py:924` (key in `~/agy_trial/keys/t2_plant.diff`). Ranked #1, high confidence, correct trigger input. Of 9 others: #2, #3 look real (registered as G-1, G-2 in section 3); #5 ALREADY RECORDED; rest unchecked. 278 s, ~109k tokens.

**Test 3 — coding, gates pass and reproduced; weaker than the landed fix on two points:** git copy at `2384024` (depth-1 fetch, no commits made) with the pre-Q5 LL-6 test files (`ed703f2f`, `77a910d2`), `docs/` removed, git-history commands denied, full command log via `--output-format stream-json` (`~/agy_trial/t3/out_part1.jsonl`, `out.jsonl`). Part 1 (653 s, ~299k tokens): investigation incl. strace, no edits, ended when it backgrounded a probe. Resumed (`f03da213-…`) foreground-only: 1674 s, ~674k tokens, 0 denials. Result: +736/−278 lines (`~/agy_trial/results/t3_gemini.diff`, `t3.md`). Its run 13/13 gates, 11/11 mutants; **lead's independent rerun 13/13, 11/11, EXIT=0** (`t3_lead_check.log`).
- Better than ours: a Python audit hook (in-process and via injected `sitecustomize.py`) also catches files created and deleted during the run — the part Beta said a before/after comparison cannot see; four-case negative control with real CLI runs, a non-Python shell write, and named-file checks.
- Worse: (1) **Step 6 log comparison still compares 0 lines** — every runner `result.json` in its run has `log_lines` length 0 (root logger reset to WARNING by the import; capture installed before it); our landed fix found and fixed this; Gemini kept it and did not notice. (2) Snapshots all of `/tmp`, `/var/tmp`, home dirs and the whole repo incl. `.git` — any concurrent writer (Beta's `/tmp/beta-*` is not in its ignore list, other agents) would turn the gate red: **inferred, not run**. (3) Injects `sitecustomize.py` into every child via `PYTHONPATH`. (4) Size and cost (~970k tokens, ~39 min). Not asked, so not counted: Beta's other Q5 items (real handoff gate, wrong-checkpoint mutant).

Results: `~/agy_trial/results/` (t1.md, t2.md, t3.md, t3_gemini.diff, t3_lead_check.log), also `~/tfm_worktrees/_review/agy_trial/` (file server 7699).
