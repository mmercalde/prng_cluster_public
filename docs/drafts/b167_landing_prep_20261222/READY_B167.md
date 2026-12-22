# READY B167: the `test_a25` load race, landing package (s533a, TEST-ONLY)

Base: 2ae040cc9d070ab981d22f1045c8b561102753df
Base check: worktree HEAD read as the first command; it matched. Base 2ae040c, main 2ae040c.
Proof and scratch folders: VM101 `~/s533a_scratch/` (clones `base`, `new`, `m4`, `m5`, `m6`, `fresh`; `logs/`, `bt/`,
`collect/`) and the agent worktree `~/.local/state/api-agents/worktrees/20261222-101112-s533a`. Kamrui, SER8: none.

## Prior record

Searches (this worktree at `2ae040c`): `/bin/grep -lE 'B167|test_a25'` over `docs/PROJECT_FILE_CATALOG.md`,
`docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`; `/bin/grep -rlE` the same over `docs/exchange/` and
`docs/drafts/`. Hits, each read at the line:
- `docs/TODO_CONSOLIDATED.md:420`, row B167: OPEN, "a race in the test ... Work: fix the test".
- `docs/exchange/to_beta/X-U34B-CODE_R1_ALPHA_REVIEW_REQUEST_persistent_workers_code.md:78`: the red, 24 of 96.
- `docs/drafts/selfplay_u34_20261210/ATTACK_s408a.md:31`: named as B167.
- `docs/exchange/to_beta/X-U34B-CODE_R2_ALPHA_REPLY_persistent_workers_code.md:14`: owner 2026-12-18 8:30 PM, F4's
  late-cancel case (a trigger after the final snapshot stays in memory only) is a stated limit.
- Inputs `~/b167_land_inputs/` (`sha256sum -c SHA256SUMS_lead`: 7 OK): `READY_s425a.md`, `ATTACK_s473a.md`,
  `RULINGS_b167.txt`. Ruling: `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:3418` (block
  "2026-12-20 12:00 PM", `:3402`), Q7: "Land s425a with s473a's two deterministic tests and F3's `entered` assertion."
  `:4313` (block 2026-12-22 10:05 AM, `:4285`) names this landing prep as a slot candidate.

Labels: the race, s425a's fix, s473a's tests and findings: **ALREADY RECORDED** (above). The F3 assertion: ordered by
Q7, built here: **NEW** code, not a new finding. The test_u34b_step1 omission (Tests, below): **NEW**, NIT.
Three stale "this commit" rows in the to-do list (Tests): **NEW** as a note; same red in BASE.
Not searched: the host, ser8 archives, the private repository, project files outside the repository.

## What lands

`package_s533a.diff`: `tests/test_u34b_allocation.py` (sha256 `13fe1679…3072`) and `docs/TODO_CONSOLIDATED.md`
(`588cb2d6…0d06`; the to-do part is `todo_edit.diff`). Checked in a fresh `git clone --shared` at BASE
(`~/s533a_scratch/fresh`): `git apply --check`, then `git apply`, both files `cmp`-identical to the tested NEW clone.
No file under `miner/` changes. Paths: `landing_paths.txt`.

1. s425a (`package_s425a.diff`): a25 passes a gated clock; the reaper (thread `alloc-reaper`,
   `miner/allocation.py:1638`) is held at its first clock read (`t0 = self.clock()`, `:1675`) until the second
   `begin_close` has returned.
2. s473a's two tests (`package_s473a_tests.diff`): a25b holds the reaper at the reader census (`:1745-1747`) and adds
   the cancel there; a25c calls `begin_close` after `close()` and asserts no second reaper.
3. F3 (s533a): `_gated_clock` sets `entered` before it waits. Before the second `begin_close` the test asserts
   `_gate_engaged(r1)`: it waits on `entered` in 0.05 s steps and returns False as soon as the reaper has ended
   without entering the gate (bound 60 s). Message: "s425a reaper gate never engaged: the reaper did not enter
   _gated_clock (thread name 'alloc-reaper', Allocation.clock); the test is no longer gated (B167 F3)". The 0.05 s
   steps are a poll on events; the outcome does not depend on timing (an engaged reaper cannot end: it is held).

Base files: `miner/allocation.py` and `tests/test_u34b_allocation.py` at BASE are byte-identical to s473a's base
`53e19fc` (sha256 `2e5c9ea2…4ff0`, `cc51b67d…d564`; `git diff --stat 53e19fc HEAD` empty for both). Both diffs applied
clean; the result is `f7c883e9…154fbb`, the hash s473a quotes (`ATTACK_s473a.md:145`). Since `53e19fc`, `miner/`
changed only in `miner/dataset_authority.py`, which neither file imports (`grep` empty).

## Tests (VM101, two test processes at most; logs `~/s533a_scratch/logs/`)

| Run | BASE | NEW |
|---|---|---|
| `tests/test_u34b_allocation.py`, whole | 42 passed | 44 passed |
| `tests/test_u34b_step1.py` | 29 passed | 29 passed |
| `tests/test_u34b_fix3_s407a.py` | 14 passed | 14 passed |
| `attack_lead_q4/test_beta_r2_q4_reaper_start.py` | 1 passed, 2 xfailed | same |
| `attack_s385a`, `attack_s401a`, `attack_s408a` | 6; 11 + 1 xfailed; 1 + 5 xfailed | same |
| `verify_s405a`, `verify_s406a` | 6 + 5 xfailed; 5 + 3 xfailed | same |
| `test_s172_phase4_coordinator.py` (script) | 63/63 checks green | 63/63 |
| `attack_s408a/probe_f4_race.py 3` (import check only) | DISAGREE 0 of 3 | same |
| a25, a25b, a25c, 20 runs each, two at once (NEW) | — | 0/20, 0/20, 0/20 red |
| `scripts/todo_landing_check.py --base 2ae040c…` | rc 1: C2 rows B78, B192, C25 | rc 1: the same 3; note B167 |

- `tests/test_u34b_step1.py` imports from the test file (`:37`) and was not in s473a's list (`ATTACK_s473a.md:109-118`).
  It is run here and is in the proof list.
- The three C2 reds are rows the U2 landing `92813f9` left at "this commit". Not touched (brief: nothing else).
- The 20-run repeats ran on a near-idle machine (load 1m under 4). Not a load test; the brief forbade the load loops.

## Mutants (scratch clones only, `~/s533a_scratch/m4|m5|m6`; diffs `m4.diff`, `m5.diff`, `m6.diff`; maker `mkmut.py`)

M4: `begin_close` starts a reaper from CLOSED too. M5: the reaper copies `triggers` at its start and reports that copy.
M6: the reaper thread is named `alloc-reaper-x`. Each with the NEW test file; 10 runs, two at once.

| Mutant | a25 (NEW) | a25b | a25c |
|---|---|---|---|
| M4 | 0/10 red | 0/10 | **10/10** ("a trigger after close() routed a second reaper") |
| M5 | 0/10 | **10/10** (the B167 message) | 0/10 |
| M6 | **10/10**, all with the gate message, ~1.2 s per run | — | — |

M4 and M5 are still caught by s473a's tests, as s473a measured. M6 now fails at once with the gate message; s473a
measured 21 of 48 red with the B167 message before F3 (`ATTACK_s473a.md:92`).

## s473a's load table (s473a's measurement, not repeated)

`ATTACK_s473a.md:70-78`: base `53e19fc` a25 45/96 red (N=24) and 99/192 (N=48), all with the B167 message; with
s425a's package 0/96, 0/192, 0/384 (N=24, 48, 96); a25b and a25c 0/192 each at N=48. Shared machine, load 6 to 40.

## Corrected citations (s473a F4, checked at BASE)

- READY_s425a §2: `close()` returns the outcome at `miner/allocation.py:1671`. `:1651-1653` join the reaper and copy
  `close_outcome`. The close path goes `:886` → `:1650` (`begin_close`).
- The outcome's `triggers` is at `:1799`; `:1795` is the close-report submit.
- The final snapshot: the lock opens at `:1762`, state CLOSED at `:1767`, the copy `rep["triggers"]` at `:1771`.
- Unchanged and right: `:673` (clock argument), `:886`, `:976`, `:1629-1631`, `:1638`, `:1675`.

## Limits

- F3 catches a gate that does not engage. It does not catch a gate that engages at a later clock read than `t0`.
- a25b depends on the reader census being the last hook before the final snapshot (`:1745-1747`), as s473a states.
- a25c does not assert where the late trigger lands: the owner's stated limit (2026-12-18 8:30 PM).
- Real callers racing (observer `:976` against open failure `:886`) not exercised; read only.
- One machine, one Python (`~/venvs/torch`). Groups B and C of the proof list were collected, not run.
- Proof list and runner: `PROOF_LIST_B167.md`, `run_b167_proof.sh` (`bash -n` clean; not run).

Stopped on: the folder written and `SHA256SUMS` made. Nothing committed, pushed or launched.
