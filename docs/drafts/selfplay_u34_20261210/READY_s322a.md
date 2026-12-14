# READY s322a: U-34 (b) design note v3 and the R2 reply (2026-12-12, finished about 10:30 PST)

Worktree `/home/michael/.local/state/api-agents/worktrees/20261212-102013-s322a`, base main `e8a4953`. Documents only. Nothing committed,
nothing built, no test, probe, GPU, rig, ssh or network. Nothing here measures hit rate.

## Prior record
- Searches: as in v3 Prior record 1 and the R2 reply's Prior record (`/bin/grep -rln` for `X-U34B`, `U-34`, the new frame names,
  per-run provenance, cancel observer and pid-plus-start-time terms over the catalog, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`,
  `*_AUDIT.md`, master list, BACKLOG, LEADS and `docs/exchange/`). Only `U-34` hit; read in context; nothing new decides the subject.
- Documents that decide: Beta R1 review; owner 2026-12-11 07:28 (`OWNER_RULING_four_track_lanes_20261209.txt:302-319`); B37 (`:258`), B104
  (`:326`), B134 (`:356`) of `docs/TODO_CONSOLIDATED.md`; OPDESIGN `:318`, `:332-336`; Part B `:148-153`, `:175-191`; `AGENTS.md:101-105`;
  `CLAUDE.md:158`; `X-CACHE-POLICY-D6_R1_BETA_REVIEW.md:83-96`; L-7.
- Labels: every Beta point ALREADY RECORDED (Beta R1); the design answers are NEW; no CHANGES A RULING beyond the owner's decided ones.
  One item for the lead to watch: the budget-restart **trigger** is made exact (once per confirmed boundary). The owner's rule is unchanged,
  and R2 Q2 asks Beta whether it reads otherwise.
- Not searched: host, rigs, ser8, private repo, host logs, CuPy/Optuna internals, `docs/TFM_PROJECT_FACTS_SKILL.md` (off limits).

## What I wrote (all in `docs/drafts/selfplay_u34_20261210/` of this worktree)

| File | sha256 | Lines |
|---|---|---|
| `DESIGN_NOTE_U34B_v3.md` | `970d7dc9aca02b310bda2f29800876b136243dba884e18b8feddc35705c9da37` | 630 |
| `CHANGES_v2_to_v3.md` | `f93c6addcba5a577063992a6b2df94afe08890b3cdf469c9f7329f148b318357` | 116 |
| `X-U34B-DESIGN_R2_ALPHA_REPLY_persistent_workers.md` (the lead moves it to `docs/exchange/to_beta/`) | `2e6f21a27a3ff62f3aff22a4fdb3dfa8ab955c8242d470d01339f9895a561576` | - |
| `READY_s322a.md` (this file) | not self-hashed | - |

The ten input files of the main tree's `docs/drafts/selfplay_u34_20261210/` (v1, v2, CHANGES v1→v2, READY_s257a, INV, PLAN, two probes,
two outputs) are copied here byte-identical (`cmp` of the sorted sha256 lists: identical), so the folder lands whole. The hashes the R2 reply
lists for them equal the R1 request's.

## The design answers, in short
- **Q3 (LIVE):** a new `trial_boundary` frame at every admission and a `boundary_ack` reply; `boundary_seq`; the worker applies a boundary once
  (budget reset, accounting cleared, kernel action) and no stripe goes out before the ack; a missing or wrong ack ends the study, cause
  `boundary_unconfirmed`. `trial_complete` only when commit, delivery and clean-up are all done; `shutdown` otherwise. v2's "all three end in
  the same state" is corrected.
- **Q6 (LIVE):** a cancel observer thread, started first in `open()`, starts the reaper directly; the coordinator keeps the trial row;
  `primary_cause` set once; separate facts in the close report; M6 (request to reaper start); partial `open()` failure; pid-plus-start-time
  backstop.
- **Q7 (LIVE):** REGISTER omits the allocation keys with no allocation; A20 byte-compares both ways; seven preconditions before trial 2,
  including Step 1's recorded ingest and stopped readers; per-run provenance in this build.
- Q1, Q2, Q5, Finding 1 folded in; Q4 evidence placed at step 7 (one card) and new step 9a (one rig card, ROCm).
- New gates A9d, A23 (budget restart), A24 (missing ack), A25 (partial open). Message types: eight → eleven.
- Disagreements with Beta: none. Two places Alpha goes further: the idle timer starts at every allocation-mode REGISTER (not only after
  `trial_complete`); both of Beta's Q3 options are taken (confirm, and fail the study on a miss).

## Checks I ran
- `git diff --stat 6ccc4f3 e8a4953` over the cited code files: empty.
- Re-read every Beta anchor I used and every new anchor in v3 (sed by line). Ten of my own first-draft line numbers were off by one to five
  lines and were corrected (listed in CHANGES "Other changes").
- sha256 of inputs and outputs.

## What I could not verify (UNVERIFIED)
- Beta's serialisation run (Q7): verified by reading `to_dict` = `asdict` only; not rerun (the brief allows no workload).
- That overriding `RegisterMessage.to_dict` moves no pinned protocol gate.
- Facts-file anchors (2.27, 2.32 section 14, 2.40, 2.50, `:1409-1412`): quoted from v2; the file is off limits to me.
- CuPy behaviour (cache folder change, emptied kernel table, where compile is decided).
- Anchors in v2 sections that v3 keeps as "unchanged from v2" and that Beta did not cite (for example PWC lines, `agents/watcher_agent.py:3771-3780`,
  COORD:8593-8599, COORD:12521) were not re-read by me; the code is the same bytes as `6ccc4f3`, where s257a read them.
- The starting values 0.5 s (observer period) and 2 s (send timeout) are design choices, not measurements.
- Whether `tests/test_s172_admission_stall.py:502-520` is green today (carried from v2).

## Limits and housekeeping
- Peak process count: 3 (the shell plus one pipeline). Limit 4. Memory: 16 GB available at start.
- No `/tmp/s322a` folder was created; one scratch pair of files in `/tmp` (`/tmp/a`, `/tmp/b`, hash lists) was removed in the same command.
- Main tree not touched (read only). No other agent's worktree read.
- For the lead: the R1 request and review are untracked in the main tree; the R2 reply's "Files under review" table assumes this folder
  lands with them. The build touches `miner/`, so it is a hand landing (`scripts/owner_land.py:86-87`).
