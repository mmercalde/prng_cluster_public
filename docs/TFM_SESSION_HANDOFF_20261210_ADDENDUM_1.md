# TFM session handoff 2026-12-10, addendum 1 (09:50 PST)

Corrects and completes `claude/TFM_SESSION_HANDOFF_20261210.md` (written 09:35). Where the two differ, this governs.

## 1. State

- Main = `1d6e2f1`, clean, nothing staged. Landed today by Michael: `2ca1340`, `6601982`, `1d6e2f1`.
- **Nothing is running.** The handoff says s191a, s192a and s192b are running. All three have finished.
- No check-in is scheduled. Schedule one whenever agents are launched.
- The lane watcher `~/bin/tfm_lane_watch.sh` is running on VM101. It must be restarted after any VM101 start.
- API credits: about $4 of $215 left, renew 12-23. Every `api-agent` job must pass `--route subscription`, or non-attack jobs fall to DeepSeek, which is paused.

## 2. Fact file (skill) copies

- Repo copy `docs/TFM_PROJECT_FACTS_SKILL.md`: 3,301 lines, sha256 starts `cc8dadf683f1f40e`.
- VM101 installed copy: Michael copied it 09:32; sha256 measured equal to the repo.
- Claude settings copy: Michael saved the update at 09:46 (five edits; dialog showed 3,306 to 3,296 lines). **Not verified by the lead**: the old session could not see the saved copy. New session check: the loaded skill should contain `SUPERSEDED 2026-12-10` twice and section 6 should say "Proxmox only".

## 3. Agent results not in the handoff

All three reports are in their worktrees under `~/.local/state/api-agents/worktrees/` and run folders under `~/.local/state/api-agents/runs/`. Board states for all three are **not yet set** (`~/bin/tfm_lane_board.py state <name> read`).

**s191a, approval map and plan (finished; summary read, full plan NOT read).** Plan: `docs/drafts/autonomy_approvals_20261210/PLAN_s191a.md` in worktree `20261210-092354-s191a`. Summary as reported by the agent, not yet checked by the lead:
- Nothing reads the `requires_approval` flag in `chapter_13_triggers.py`; changing it does nothing.
- The real wait is WATCHER's poll at `agents/watcher_agent.py:4183`; only `watcher_agent.py --approve` runs a request.
- Files in `watcher_requests/` already run with no person and no cooldown; the cooldown never starts after a WATCHER-executed run.
- The default-grading hit-rate trigger fires on every miss.
- Proposal: a `trigger_approver` block in `watcher_policies.json`, per action, default `person`, with repairs (one run at a time, request out of its single slot, each run in its own process, working cooldown, a limit on self-started runs in a row).
- Order proposed: land B109, then retrain (3-5-6), then full rerun (1-6).
- Six owner questions in section 5 of the plan.
- **Owner ruling 09:23: bring these to Michael one at a time, before any code.**

**s192a, third attack on B109 (finished; headline read, rest NOT read).** Not ready for Beta. Worst break: when every model family fails, Step 5 exits 0, WATCHER records a pass and resets the count (6 loop-backs seen with the limit set to 2). Also a silent stop if WATCHER dies before judging a complete search. This crosses the B94 lane: Step 5 must exit non-zero (code 3) when every family fails (B94 Q4) before B109's counting is right.

**s192b, attack on B123 round 2 (finished; NOT read).**

## 4. Next, in order

1. Read s192b, the rest of s192a, and the full s191a plan. Set the three board states.
2. Bring Michael the s191a owner questions one at a time.
3. B109: fix round 3, re-attack, Beta before commit, Michael hand-applies `agents/watcher_agent.py`.
4. B94: apply `proposed_land_defaults_s187a.diff`, Beta relay (Gemini wrote part of it, so Beta before landing; tell Michael first), fresh-copy proof, land.
5. B123: fix or Beta, depending on s192b.

Lead-owed and waiting-on-Michael lists in the handoff are unchanged.

## 5. Rules carried forward

Handoff section 4 rules stand: ask before any agent unless Michael has said proceed for that work; nothing lands without his `land`; tell him before any GPU run or rig; nohup, never tmux; read the record first. Opus 5.5 for agents. Do not touch Michael's personal files, `~/Downloads`, key or `.env` files on VM101, or rig-6600c.
