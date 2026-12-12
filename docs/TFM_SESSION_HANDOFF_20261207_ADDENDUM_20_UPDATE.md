# Addendum 20 — update 17:05 PST (read with Addendum 20; this supersedes its §0 state line)

- **Main = `f2da380`** (Land 4: Step 6 open items), pushed to origin and public, clean. Hashes verified on main: prediction_generator.py a4322b3e, tests/test_step6_open_items_h2_s5_a6.py 8c6097bd, tests/test_grading_code_gates.py 1db5588a. Step 6 Beta thread closed (R2 clean; Q3 THEORETICAL -> docs land).
- claude-api-agents 0.4.0 COMMITTED and pushed: `12ed355` (156 tests OK). Gemini route live (`--route gemini`, not in default ROUTE_ORDER).
- **Step 1 round 3 sent to Beta 17:04** (relay from worktree 20261207-162927-s134b; log ~/tfm_inbox/beta_step1_r3_relay.log). LAST round: a LIVE objection stops the thread and goes to Michael with both positions. **No land while this relay runs** (`pgrep -fa beta_relay`). Clean -> stage the Step 1 package from s134b for Michael's land, plus his hand-land of agent_manifests/window_optimizer.json wording (in s127b/s132a reports).
- **R-22: s134a still running** (started 16:29; cap 100 turns, $5). When done: copy the R1 request + review from worktree 20261207-141118-s129a (or 20261207-124806-s127a) into its worktree, beta_relay with X-R22-FINALFIT_R2_ALPHA_REPLY.md (round 2 of 3). Only after the Step 1 relay has finished, or in parallel (different worktrees are fine for relays; only lands must wait).
- Next for the new session: Gemini 3-task trial (Addendum 20 §3), then R-22 land -> Step 5 rerun -> Step 1 land -> Run 3.
- Test-runner reminders: tests/test_hash_fields_b7_b9_b10_b11.py and tests/test_grading_code_gates.py both REQUIRE `--out DIR` (outside /tmp and outside the repo, e.g. ~/tfm_inbox/<name>_out).

## Items the main handoff did not state
- **Checkup timers belong to the old chat.** No timer is pending in the old chat after 17:00. The new session must set its own 15-minute checkup timer at start.
- **Open owner decisions (not yet asked):** (1) put `gemini` into the default ROUTE_ORDER after the trial, or keep it opt-in; (2) install the standard Gemini CLI (`sudo snap install gemini`) for bulk reading of copies; (3) the four B44 selfplay questions; (4) Observation Console O1 on SER8.
- **Cleanup owed (ask before deleting):** git worktrees ~/tfm_worktrees/next_land_claudemd (+ link land3stage) and ~/tfm_worktrees/land4stage; /tmp/land3_*, /tmp/land4_*; ~/tfm_inbox/land3_hf_out/, ~/tfm_inbox/land4_gr_out/. Keep the stopped s129a worktree (20261207-141118-s129a) until s134a has finished and its result is checked.
- When copying request + review files into a new worktree before a relay round, copy only (never edit or move files in from_beta/).
