# TFM Session Handoff — 2026-12-07 — Addendum 20 (written 16:40 PST)

Supersedes Addendum 19. Read CLAUDE.md first (now includes "Keep agent context small"). Clone mmercalde/prng_cluster_public before asking Michael for files.

## 0. State at hand-off
- **Main = `af03612`** (Land 3), pushed to origin and public, tree clean. Land 3 = CLAUDE.md "Keep agent context small" + B43 test overlay fixes (3 files) + B9 hash-fields fixture fix. Hashes verified on main: CLAUDE.md 7eb9e898, test_hash_fields_b7_b9_b10_b11.py 55214ad5, test_s172_run4_routing_patch.py 0a232842, test_s172_window_anchor_brief_i.py 3f0d4410, ..._mutants.py e0ffd081.
- **IN FLIGHT at 16:39:** Michael is running the claude-api-agents 0.4.0 commit (Gemini route) in ~/claude-api-agents: files already copied in via cp+mv (rename, so running bash workers keep the old inode); unittest was running (156 tests); then git add/commit/push and `api-agent --help | head -1` should print `api-agent 0.4.0`. CHECK: `git -C ~/claude-api-agents log -1 --oneline`. If the tests failed, nothing was committed and the 6 files sit modified in ~/claude-api-agents (source: worktree 20261207-160358-s132b).
- ~/.local/bin/api-agent is a symlink to ~/claude-api-agents/bin/api-agent: the launcher repo IS the live launcher. Never overwrite its files in place while agents run (bash reads scripts incrementally); write file.new and mv.
- Rigs are OFF. Nothing touches them until Run 3.

## 1. Running now (all on the Claude subscription route, all capped)
| agent | worktree (~/.local/state/api-agents/worktrees/) | job | caps |
|---|---|---|---|
| s134a | 20261207-162925-s134a | R-22 round 2: continue from the STOPPED s129a's unfinished edits (20261207-141118-s129a: 7 files +853/-47, docs/drafts/r22_v2/), fix Beta R1 LIVE Q1 (clamped dropout), Q2a (reuse bound to split digest + test rows + training-input sha256), Q2b (journal refusal byte-identical), Q4 (G01 must fail on changed split digest; Ch14 comparator explicit), Q5 (shim compare mode); write X-R22-FINALFIT_R2_ALPHA_REPLY.md | 100 turns, $5 |
| s134b | 20261207-162927-s134b | Step 1 round 3: Beta R2 LIVE Q5 (recovery record wrongly says trials lost after a checkpoint write failure), Q6 (R2 progress fields break the random-screen gate); write X-STEP1-RESUME_R3_ALPHA_REPLY.md | 60 turns, $3 |
| Beta relay | from 20261207-161626-s133a | Step 6 round 2 review (X-STEP6-OPEN-ITEMS_R2_ALPHA_REPLY.md); log ~/tfm_inbox/beta_step6_r2_relay.log | — |
- A checkup timer (send_later, trigger trig_01SV85KEEtBy6V6zTFYUqhBr) fires ~16:48 PST; each checkup reschedules itself while anything runs. Owner wants checkup timers on all running work.
- **No TFM land while any beta_relay runs** (agent worktrees share git refs with main; a land changes refs and spoils the relay snapshot). Check `pgrep -fa beta_relay`.

## 2. Packages and where they stand
| package | latest worktree | status | next |
|---|---|---|---|
| R-22 (Step 5 final-fit settings; split seed; study reuse no-halt; _r22 study marker; LightGBM subsample_freq 1; CatBoost iterations/depth) | s127a (12 files, Beta R1) -> s129a stopped -> s134a | Beta R1 (14:10): 4 LIVE (Q1,Q2,Q4,Q5), Q3/Q6/Q7/Q8 no objection; 2 THEORETICAL in Q2 | s134a done -> copy R1 request+review into its worktree -> beta_relay with R2 reply (round 2 of 3) -> owner land -> Step 5 rerun on run06r2c data in a FRESH copy, compare four families |
| Step 1 (B106 alias guard, B107 trial-end flush, Run 3 option i: --trials = trials ADDED per run, study identity on auto-pick resume) | s117b+s120a -> s124a merge -> s127b -> s129b (R1) -> s132a (R2) -> s134b (R3) | R1: 3 LIVE fixed; R2 (16:24): Q1/Q2/Q3 cleared, LIVE Q5, Q6; Q4 THEORETICAL; Q7 SUGGESTION | s134b done -> beta_relay R3 (LAST round) -> owner land; owner hand-lands agent_manifests/window_optimizer.json wording (in s127b/s132a reports); watcher_agent.py untouched |
| Step 6 (H2/S5/A6, non-blocking config open, pre-load boundary check, absent-config log line per ruling) | s117a -> s124b -> s125b (R1) -> s133a (R2) | R1: Q1 LIVE fixed by s133a; Q3 THEORETICAL; Q4 suggestion adopted (test only). run06r2c pool identical to main | Beta R2 verdict -> if clean, stage 3 files from s133a for owner land |
| Gemini route (claude-api-agents 0.4.0) | s130a + s132b | built, 156 tests OK, attacked (s131a), sandbox verified live (s132b) | commit in progress by Michael (above), then trial |

## 3. Gemini: decisions and facts
- Owner ruling 14:14 "lets do it." (logs/e2e_session/OWNER_RULING_gemini_coder_20261207.txt): Gemini may BUILD in its own worktree under the same rules as other build agents; code lands only after attack + Beta + owner land; never commits/pushes/launches runs/touches rigs. Supersedes the 26 Nov "writes no code that lands" line only; relay review role unchanged. CLAUDE.md "Gemini reviews" section is now stale -> docs land.
- Why: offload work off Michael's Claude allowance (14:10 "i need to offload your work so that i dont run out of claude credits").
- Route: `api-agent run --route gemini` (not in default ROUTE_ORDER; owner decides). Per-run lockdown file. agy sandbox measured (s132b): network blocked (curl, python urllib, ssh), ~/.bash_history and ~/claude-api-agents hidden, ~/.config and ~/.ssh empty, main repo .git read-only from a worktree, writes outside worktree read-only, commit fails, background processes killed. The command deny list is literal-text only and NOT a barrier (s131a BREAK); README says so. Result marking fixed: a stderr "rate limit" word no longer turns a real answer into unavailable.
- Relay quirks: headless agy auto-denies any tool not pre-allowed (first B43 review died that way, UNAVAILABLE; second try worked, 500 s, 485k tokens).
- Standard Gemini CLI (`gemini -p`) is NOT installed on VM101 (`sudo snap install gemini`); intended for bulk reading of copies only.
- **Trial (owner yes 16:35):** after the 0.4.0 commit, run 3 builds on --route gemini, original briefs only, no answers shown: (1) B9 fixture fix (reference s122d, tests/test_hash_fields_b7_b9_b10_b11.py 55214ad5, 7/7 gates 41/41 mutants), (2) Step 6 absent-config log line (reference s125b + ruling), (3) B106 guard holes (reference s127b/s128b). Compare: tests + strict mutants, stays in brief, file:line accuracy, honest reporting; then ONE capped Claude attack over all three. Gemini quota only + ~$3 Claude. If it passes: builds to Gemini first, Claude for attacks/lead.

## 4. Run 3 (owner decisions accepted 12:39; ruling OWNER_RULING_run3_decisions_b109_high_20261207.txt)
1 continuing search: series of one-trial runs adding to one Step 1 study (option i); 2 --trials 1 per run, 3 runs (~75 min); 3 WATCHER-assigned next seed gap (starts 2,415,919,104), 268,435,456 seeds per run; 4 run 2c dataset cut (3,615 records, sha 6a4d1a9c); 5 pins 3a — CONFIRMED by s126c: only the first run of the series uses the pins (window_optimizer_bayesian.py:925, utils/step1_search_ledger.py:152-160), later runs sample; 6 survivor cap one-off in words (cap file unchanged); 7 B109 halt accepted for Run 3 (lead records, clears flag after owner decides); 8 mid-series halt: stop, record, owner decides.
- Order agreed 12:35: finish R-22 completely (Beta, land, Step 5 rerun), then Run 3. Run 3 also needs the Step 1 package landed.
- Before launch: rigs on, netconsole re-arm, cap one-off recorded, lead clears halt flag right before launch and logs it; owner launches. Optional Gemini runbook review (owner "#2 yes" 08:11): draft at worktree 20261207-122910-s126e docs/drafts/run3_v1/RUN3_RUNBOOK_DRAFT_20261207.md.
- Runbook note (s127b Risk 4): a crashed resumed run re-issued with the same --trials N runs N more trials, not the remainder.
- During Run 3: agents (Gemini if trial passed) list every unplaced master-TODO row and mark which today's landed work closes (CPU only).

## 5. Docs land (owed; with Michael's yes)
Draft by s126d in worktree 20261207-122907-s126d (docs/TODO_CONSOLIDATED.md). Must also add: B109 HIGH (owner 12:42: "needs to be high (not necesarily next) ... it certainly must work as we designed" — too few survivors sends WATCHER back to Step 1 for a new window search; CLAUDE.md:55; TODO :275); Step 5 study identity / run-history row under LL-15/LL-16 pointing to the Ch14 trial-level part (owner: "dont forget"); land 3 done (af03612); B43 done; B9 fixed; Gemini coder ruling and CLAUDE.md "Gemini reviews" update; Step 6/Step 1/R-22 final statuses; R-2/R-4 (s119a); Beta THEORETICAL items (R-22 Q2 two, Step 1 Q4, Step 6 Q3); pre-existing reds (production_adapter MinerMetadataError fixture drift, test_discovery_boundary G-NONSCREEN pin 549b73a, test_pwc_backup_stage3 pin b2efdef, todo_landing_check C4, BOUNDARY negative_control in fresh clone); Step 1 progress JSON total vs completed (s120a Q2, now Beta R1 Q1 area); Gemini F1 prior-record docs list (s128a report); unseeded Step 5 split note; Observation Console status. Run scripts/todo_landing_check.py.

## 6. After Run 3
Fix pre-existing test reds (after Step 1 lands; they overlap its files); B109 (HIGH); rig code sync + after-run rows; selfplay LL-12/LL-14 (needs Michael's four B44 answers); B37 (b) persistent workers; Observation Console O1 on SER8 (rows B110-B115, on the master TODO since 04582e3 — needs owner yes; "instrumentation" = this console).

## 7. Owner rulings today (logs/e2e_session/)
r22_r1_no_halt; r22_package_finish; agent_limit_removed; gemini_r22_and_builds ("#2 yes" 08:11: Gemini for B43 and Run 3 runbook); run3_option_i; step6_absent_config_log (10:21: absent stays absent AND logs a message); run3_decisions_b109_high (12:42); gemini_coder (14:14); claudemd_agent_context_next_land (14:21, done in land 3).

## 8. Budget and cost lessons
- DeepSeek ~$2.81 left (below floor), Anthropic API credits $4 of $215 left (below the $5 per-agent cap): both routes unavailable. All Claude agents now run on the subscription (Michael's Ultra allowance).
- DeepSeek today: 481M tokens / 3,548 requests ≈ 135k tokens per request, mostly cache; $18.93. Cause: agents re-send the whole growing conversation every step (tool defs + CLAUDE.md + everything read: full test logs, full result files, 4,000-line files). Fix landed in CLAUDE.md ("Keep agent context small").
- **Lead mistakes today, do not repeat:** (a) launched agents without --max-turns/--cap although CLAUDE.md:349 required it; s129a ran 2h13m uncapped before the lead stopped it at Michael's prompt; s129b/s130a cost ~$7.5 each. (b) Running agents cannot be messaged (api-agent has no message command; --no-session-persistence); when a rule changes, decide at once stop+relaunch vs finish, and tell Michael. (c) Held finished work instead of landing promptly. (d) Reported the Observation Console as missing because the word "instrumentation" was not in the TODO; it is rows B110-B115. (e) Staging folder names for owner_land.py must match ^[A-Za-z0-9][A-Za-z0-9.-]*$ (no underscores; scripts/owner_land.py:102) — use a link like ~/tfm_worktrees/land3stage. (f) test_hash_fields needs --out outside /tmp and outside the repo.
- Every launch: --max-turns and --cap; one or two fixes per agent; logs to files and read summaries only; exact file:line in briefs; checkup timer while anything runs; stop any agent over ~60 min and tell Michael.

## 9. Useful paths
Briefs ~/tfm_inbox/<name>_brief.txt; results ~/.local/state/api-agents/worktrees/<stamp>-<name>.result.json; relay logs ~/tfm_inbox/beta_*_relay.log, gemini_b43_relay*.log; Gemini review of B43 in worktree 20261207-094159-s123a docs/exchange/from_gemini/X-B43-TESTFIX_R1_GEMINI_REVIEW.md; ruling files logs/e2e_session/; reading a long file through the browser: copy to /tmp/lead_read and serve with `python3 -m http.server 7711 --bind 127.0.0.1` (7699 is taken), read with get_page_text, then kill the server.
