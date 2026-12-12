# TFM Session Handoff — 2026-12-07 — Addendum 21 (written 20:55 PST)

Supersedes Addendum 20 and its 17:05 update. Read CLAUDE.md first. Clone mmercalde/prng_cluster_public before asking Michael for files. Short, plain answers; Michael pushes back on long ones.

## 0. State at hand-off
- **Main = `d6b2e54`** (Land 6, R-22), or the next commit if Michael has landed **land7stage** (master to-do update; see §2). Check `git log -1 --oneline` on VM101.
- Lands today, in order: `af03612` (Land 3), `f2da380` (Land 4, Step 6 open items), `031e2a6` (master to-do recount), `d6b2e54` (Land 6, R-22, Beta X-R22-FINALFIT R1-R3, R3 no objection), then land7 (to-do: today's answers) if done.
- **Nothing is running.** No agent, no Beta relay, no test. Rigs OFF. No checkup timer is pending: set a new 15-min one at session start if anything is launched.
- The lead's file server on port 7711 is stopped.

## 1. Next in the build order (agreed)
1. **Step 5 rerun** on run06r2c data with the landed R-22 code, in a FRESH copy (`~/run06r2c_20261206` read-only), compare the four families with the pre-R-22 result. VM101 3080 Ti + CPU only, no rigs. **Waits on Michael's go ("I will advise", 20:10).**
2. **Step 1 land** (B106 alias guard, B107 trial-end flush, Run 3 option i). Package = the 16 files of worktree `20261207-162927-s134b` (sha list in its `docs/exchange/to_beta/X-STEP1-RESUME_R3_ALPHA_REPLY.md:155-170`) **except** `tests/test_step1_random_screen.py`, which comes from worktree `20261207-171502-s135a` (sha256 `59e41be5b7bb…`, Beta R3 Finding 2 fix; lead verified 24/24 gates, 70/70 mutants incl. Q6c, sentinel PASS, log `~/tfm_inbox/lead_s135a_verify/suite.log`). Beta X-STEP1-RESUME R3: no LIVE (Q1 THEORETICAL, Q2 no objection). Exchange files R1-R3 + LEDGER rows are in s134b's worktree (LEDGER there is af03612-based: diff against main and land only added rows). Owner also hand-lands the `agent_manifests/window_optimizer.json` wording (s127b/s132a reports). Not staged yet: stage after the Step 5 rerun (order agreed 12:35).
3. **Run 3** (rulings `OWNER_RULING_run3_decisions_b109_high_20261207.txt`, `run3_option_i`): rigs on (tell Michael first), netconsole re-arm, one-off survivor cap recorded, lead clears halt flag right before launch and logs it, Michael launches. 3 one-trial runs, ~75 min.
4. After Run 3: four post-sweep analyses on its output (CPU; sets B109's "too few survivors" number); **B109 + B94 together (HIGH)**: Step 5 exits non-zero when every family fails and WATCHER loops back to a new window search; pre-existing reds; rig code sync; selfplay LL-12/LL-14 + B44 build (owner answers Q1-Q4 recorded); B37(b) persistent workers; item 6 lane 3 port; item 5 (trees in parallel) later.
5. Small fixes unlocked by the owner's 20:34 "yes to all" (rows now OPEN, waits on NONE): B2, B4, B5 (Step 2 refusals/digest), B87, B93, B94 Q2/Q3/Q5, B95, B96, B99, C15, land A4 (Step 2 harness) and A12 (loop overview). Good Gemini build candidates (each with a Claude attack after).

## 2. To-do (master list) status
- `031e2a6`: full recount of all 405 rows (todoA-D status files, todoE apply, todoF check 39/39 HOLD, todoG triage). Notes in `docs/drafts/todo_recount_20261207/`.
- **land7stage** (`~/tfm_worktrees/land7stage` -> worktree `20261207-203458-todoI`): applies owner answers batch 1/2, the 27 lead-recommends ("yes to all"), B7 Q6, R-22 landed, Gemini result, watchdog correction, B94/B109 link. Result: 406 rows, 298 open, **0 owner questions, 0 lead-recommends open**, 128 waiting on nothing. TODO sha256 `5e83153f…`, landing check rc 0. Land command was given to Michael at 20:52.
- Lesson (owner 18:46): update the list **from the 12-04 audit forward by what landed or was ruled** — never re-audit every row. And (20:33): when an agent reports an owner question, answer it if low-stakes (say so) or bring it to Michael the same day. No new backlog.

## 3. Owner rulings today (all in `logs/e2e_session/`)
r22_r1_no_halt; r22_package_finish; agent_limit_removed; gemini_r22_and_builds; run3_option_i; step6_absent_config_log; run3_decisions_b109_high; gemini_coder; claudemd_agent_context_next_land; **b44_selfplay_questions** (17:30: Q1 trees win, Q2 NN on CPU multicore now coded for GPU, Q3 500-char fix yes, Q4 every family failing is NOT a stop, selfplay restarts and keeps searching); **gemini_trial_result** (19:21: "Agreed on Gemini" — builds may go to Gemini, each followed by a Claude attack; route order unchanged); **owner_questions_batch1** (19:33) and **batch2** (19:42-19:44); **lead_recommends** (20:34 "Yes to all"; B7 Q6 read as included — evening draws a separate stream for setting comparisons only, never pooled; Michael may correct).
Notable answers: PA Pick 3 sweep RETIRED; B32 parked but kept documented; a single LL-2 win is never dismissed (lead, retest next block); B26: holdout guard on, window size [6,50] refused in both modes, rename later as one migration, derived domain allowed on PWC too (PWC is the backup), selfplay AND Chapter 14 may propose windows, WATCHER applies after the gate; node watchdog alerts only, may restart the worker process inside the CT, never reboots a host. **All rigs and Zeus are Proxmox only; no Ubuntu on the hosts** (CLAUDE.md §3 boot text is stale, B100).

## 4. Parallel tracks for the next chat (Michael 20:53: start these next)
These do not touch Steps 1-6 and must not delay the build order.
- **Observation Console on SER8** (the "instrumentation"; rows B110-B115; proposal `docs/research/console/TFM_SCIENTIFIC_OBSERVATION_CONSOLE_PROPOSAL_v1_0.md`, Beta v1.0; owner ruling 2026-11-30 `OWNER_RULING_observation_console_20261130.txt`: REQUIRED separate research track, SER8 host, reads copied finished files). O0 questions answered 20:34 (B115): recorder output only, no new GPU reads; host `/training`; durable record; aggregate only. **Next: O1 on SER8.** Fold Chapter 14 Phase 4 charts, the dashboard auto-start and the `run_status.json` push into the Console (owner yes 20:34). SER8 web terminal: Chrome, http://127.0.0.1:7681, deviceId ccf1b0b0-8904-4982-933f-39d71d37fa77; confirm hostname before typing.
- **Scraper 6-P2** (dataset ends 2026-02-26, blocks live ingestion and the gate's first real try). REV5 reviewed by Beta X-6P2-SCRAPER R1 (`95fa8fa`), LIVE objections Q3-Q10; REV6 (answering Beta) was approved 2026-11-26 14:03 but is a draft outside the repo — find it (search ~/tfm_worktrees, /mnt/scratch, SER8), put it in the repo, send R2. Owner rulings 2026-11-26: rolling release for new draws (graded against sealed pools first, released after a delay); backlog since Feb 2026 is development data; all draws back to 1992 go in, no ball/computer tag. Then live draw ingestion (`draw_ingestion_daemon.py`) after the scraper (owner 19:33).
- **Chapter 14 remaining**: Phases 8.4-8.7 and Phase 9 (real data on Zeus); CD-14..CD-20 (B19); diagnostic-guided learning line after item 7.

## 5. Gemini (now a build route)
- `api-agent run --route gemini --worktree <repo> ...`; launch with `PATH=/home/michael/venvs/torch/bin:$PATH` so `python3` is the torch venv (owner added `GEMINI_READ_PATHS+=("$HOME/venvs/torch")` to `~/.config/anthropic/agents.conf` at 17:42; probe VENV OK).
- Sandbox rules learned: one simple command per step; no `&&`, `;`, `|`, `source`, `df`, `git cat-file`, `git -C <other>`, `git clone` (each refusal ends the session). agy backgrounds long test runs itself and the session then ends ("cut off"): give Gemini short suites, or the lead runs its tests after. `--max-turns`/`--cap` are ignored on this route (120-min agy timeout); watch the 60-min rule by checkups. A status "done" can be an interim message: read the result.
- Trial (s137a attack, `docs/drafts/gemini_trial_20261207/ATTACK_s137a.md` in worktree `20261207-185843-s137a`): g1 holds, better than landed fix; g2 holds, equal; g3 fix better than Claude's, but stale hash pin (`tests/test_miner_skip_switch.py:291`) and a false "no refusals" line.
- The lead's session may not edit the agent sandbox config or route around a Gemini sandbox refusal; Michael does those by hand.

## 6. Lessons today
- A stopped agent leaves its test lanes running (s129a, s134a): after stopping, find children by cwd (`readlink /proc/<pid>/cwd`) and kill them; patterns by path can miss relative command lines.
- On the subscription route `--cap` does nothing; `--max-turns` is the only limit and tokens come from Michael's allowance.
- Agents run long suites themselves: prefer the lead running a 30-60 min suite in a fresh clone (nohup) over keeping an agent alive while it waits.
- `pgrep -fa beta_relay` matches every agent (deny rules contain the word): use `ps -eo cmd | grep -c '[b]eta_relay.py'`.
- Test reds seen in fresh clones: `BOUNDARY.negative_control_has_a_sibling_file` (pre-existing); `BOUNDARY.nothing_outside_out_changed` lists `/tmp/matplotlib-*` when other jobs import matplotlib on the box.

## 7. Cleanup owed (ask before deleting)
Staging links `~/tfm_worktrees/land5stage`, `land7stage`; clones `~/tfm_worktrees/r22r3stage`, `~/tfm_worktrees/r22v_reuse`, `~/tfm_worktrees/r22v_ch14c`; `/tmp/gemtrial_base`, `/tmp/lead_read`; `~/tfm_inbox/gtrial_g1_out`, `~/tfm_inbox/lead_s135a_verify`; today's agent worktrees (s129a, s134a, s134b, s135a, s136a/b, s137a, s138a, todoA-I, g1-g3 runs, gprobe) — keep s134b and s135a until Step 1 lands. Earlier list (Addendum 20 update) still applies.

## 8. Owner hand edits owed
CLAUDE.md "Gemini reviews" section (now stale: Gemini builds too); CLAUDE.md §3 boot text (Proxmox only); `.gitignore` lines (outcome-known log); `agent_manifests/window_optimizer.json` wording with the Step 1 land.
