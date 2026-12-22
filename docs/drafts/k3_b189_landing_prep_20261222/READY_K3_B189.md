# READY: K3 digits (row B198) and row B189, landed together (s531a, 2026-12-22)

Base: 2ae040cc9d070ab981d22f1045c8b561102753df
Main at prep: 2ae040cc9d070ab981d22f1045c8b561102753df (worktree HEAD checked first; equal).
This record stands in for `READY_cx_k3d.md` and `READY_cx_b189.md`. Proof and scratch: see the last section.

## Prior record

Searches, run on BASE with `git grep -l -e <q> 2ae040c -- docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*
docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md
docs/LEADS.md docs/exchange/`, for q in `B189 B197 B198 STREAM_ID_RE INTAKE_SOURCE_RE _lineage_ok cx-k3d cx-b189
s485a s529a 'K3 digits' 'ASCII digit'`. Hits read:
- `docs/TODO_CONSOLIDATED.md:439`: row B189, OPEN, not built (owner 2026-12-20 3:26 PM item 2, 4:48 PM).
- `docs/TODO_CONSOLIDATED.md:159`: K1 notes; `INTAKE_SOURCE_RE` named as K3's source check (N5). The newline form is not recorded.
- `docs/TODO_CONSOLIDATED.md:438` (B188, GAP-C `[0-9]` in U1) and `:441` (B191, `miner/dataset_authority.py:80`): twins, not this row.
- `docs/exchange/to_beta/X-U2-DRAW-SOURCE_R1_ALPHA_REVIEW_REQUEST_draw_source_decide.md:34`: a search line only.
- `B197`, `B198`, `_lineage_ok`, `cx-k3d`, `cx-b189`, `s529a`, `K3 digits`: no hits. The K3 digits row has no row on main.

| Item | Label |
|---|---|
| B189 fix, `.fullmatch` | ALREADY RECORDED, row B189 (`TODO_CONSOLIDATED.md:439`); built on the owner's 8:35 AM yes (RF:4266) |
| K3 digits fix, `[0-9]` | ALREADY RULED (RF:3577, a new row for K3); NEW as a master-list row, B198 |
| `INTAKE_SOURCE_RE` newline | NEW as row B197 (RF:4307); found by s485a GAP-2 and s529a GAP-1 |
| Landing order: this pair first, B193 refitted | ALREADY RULED, RF:4312 (supersedes "lands third", RF:4266) |

Not searched: the host, ser8 archives, the private repository, project files outside the repository, the owner
ruling file itself (only the lines in `RULINGS_k3b189.txt` were read).

## What each row was

- **B198, K3 digits.** `_lineage_ok` used `\d{{3}}`. In a Python `str` pattern `\d` matches any Unicode decimal digit,
  so `read_pointer` took a practice lineage such as `practice-k3t-L١٢٣`. The K3 twin of U1 BREAK-2.
- **B189.** `STREAM_ID_RE` ends in `$` and was used with `.match`. `$` also matches before a final newline, so
  `guard_root` took a stream id `k3t\n`. Pre-existing (s485a GAP-2).

## What was built (final anchors, on BASE + package)

- `scripts/stage_release.py:118`: `STREAM_ID_RE.match` → `STREAM_ID_RE.fullmatch` (Codex cx-b189). Pattern `:87`, refusal `:119`.
- `scripts/stage_release.py:133`: `L\d{{3}}` → `L[0-9]{{3}}` (Codex cx-k3d). Its one caller: `read_pointer`, `:143`.
- `tests/test_k3_lineage_ascii_digits.py` (Codex, as shipped, sha256 `85d0ccc7…a2ee8`, equal to its READY).
- `tests/test_b189_stream_id_newline.py` (Codex, as shipped, `f30323e5…ca0d`, equal to its READY).
- `tests/test_k3_lineage_ascii_digits_s485a.py` (s485a): the strict xfail on `test_a5_*` removed (two lines above
  `:84`); nothing else changed. sha256 `573fe0f5…438b`, equal to s529a's edited copy.
- `tests/test_b189_attack_s529a.py` (s529a's `tests_s529a.py`). Changed lines only: docstring `:22-23` (was one line:
  "Drop the mark if fixed." → "Row B197 holds it; drop the mark when B197 is fixed."), and the xfail reason `:141` gains
  "; held by row B197". Its two strict xfails (`test_t9`, `:139-143`) stay. No change was needed for its place in
  `tests/`: the repo root is on `sys.path` through `tests/__init__.py`, and it ran as is.
- `docs/TODO_CONSOLIDATED.md`: `todo_edit.diff` (rows B189, B197, B198; one "Brought current" line).

## Rulings (RF = line in `OWNER_RULING_four_track_lanes_20261209.txt`, as given in `RULINGS_k3b189.txt`)

- RF:3555, 3577: `[0-9]` in K3 gets its own row; a non-ASCII digit test red on main and green after; a Claude attack.
- RF:3590, 3605: the resolver's `\d` at `miner/dataset_authority.py:80` is its own row (B191), not K3's.
- RF:3635-3639 (12-20 3:26 PM item 2): K3 ruled; NIT-1 is a limit; then the landing proof, list and runner to the owner first.
- RF:3693: GAP-4 note (see Limits). RF:3708: rows named that day are written, not built.
- RF:4261-4266 (12-22 8:35 AM item 4): B189 on Codex 1. Review class (Beta before commit or not) is the lead's line; not restated here.
- RF:4307 (item 7): B189 GAP-1 → row B197; GAP-2 ship the attack's tests; GAP-3 the landing proof runs the files naming `stage_release`.
- RF:4312 (item 1): this landing prep; the pair lands first if ready before B193's third round ends; B193 is refitted.
- Owner ruling quoted in the brief: `test_a1_*` to `test_a4_*` ship; GAP-2's test ships as an ordinary test.

## Suites (s531a, BASE and NEW, each file in its own process, two at a time, CPU only)

BASE = `2ae040c` plus the four new test files; NEW = BASE + package. `--basetemp` and `TMPDIR` under
`~/s531a_scratch/runs/<side>/<file>/`. `test_practice_streams.py` and `test_stage_release_k3.py` in script form.

| File | BASE | NEW |
|---|---|---|
| `tests/attack_s439a/test_attack_s439a.py` | 172 passed, 6 skipped | same |
| `tests/attack_s445a/test_attack_s445a.py` | 238 passed, 2 xfailed | same |
| `tests/test_attack_s474a.py` | 11 passed, 2 xfailed | same |
| `tests/test_attack_s490a.py` | 4 passed, 2 xfailed | same |
| `tests/test_attack_s495a.py` | 6 passed | same |
| `tests/test_attack_s503a.py` | 7 passed, 1 xfailed | same |
| `tests/test_b189_attack_s529a.py` | 9 failed, 48 passed, 2 xfailed | 57 passed, 2 xfailed |
| `tests/test_b189_stream_id_newline.py` | 1 failed (`[trailing-lf]`), 12 passed | 13 passed |
| `tests/test_k3_lineage_ascii_digits.py` | 120 failed, 4 passed | 124 passed |
| `tests/test_k3_lineage_ascii_digits_s485a.py` | 18 failed (a1 3, a2 12, a3 2, a5 1), 6 passed | 24 passed |
| `tests/test_practice_streams.py` (script) | 33/33 gates pass | same |
| `tests/test_seal_damaged_b133.py` | 56 passed | same |
| `tests/test_stage_release_k3.py` (script) | gates 13/13, control KX0 CRASH | same |
| `tests/test_u1_attack_s476a.py` | 113 passed, 2 xfailed | same |
| `tests/test_walk_forward_gate_core.py` | 28 passed | same |

15 files (`grep -rl stage_release tests/` on NEW; 11 on BASE by `git grep -l`). NEW reds: only KX0, the known main
red (`pool_contract_baseline` has no `key_grade_lines`, `tests/test_stage_release_k3.py:1089`). Every BASE-only red is
a case the two fixes close. Groups B and C of the proof list were not run (only `todo_landing_check`, below).

## Mutants (s531a, on the combined tree; one mutant per copy; logs `~/s531a_scratch/mutants/`)

| Mutant | Shipped test | Attack tests |
|---|---|---|
| K1 `[0-9]` → `\d` at `:133` (K3 revert) | K3 shipped: KILLED, 120 failed | s485a: KILLED, 17 failed (a5 passes: B189 is in) |
| C1 `.fullmatch` → `.match` at `:118` | B189 shipped: KILLED, 1 | s529a: KILLED, 9 |
| C2 drop `^` at `:87` | KILLED, 10 | KILLED, 53 |
| C3 `{0,63}` → `{0,127}` at `:87` | KILLED, 10 | KILLED, 53 |
| S2 drop `isinstance` at `:118` | survives | KILLED, 4 |
| S6 NFKC fold at `:118` | survives | KILLED, 2 |
| S9 `type(...) is not str` at `:118` | survives | KILLED, 1 |

`scripts/stage_release.py` in NEW rechecked after the run: `8379afb9…cae4`, unchanged.

## The attacks

- **s485a (K3, 2026-12-20):** F1 no break. GAP-1 and GAP-3: closed by `test_a1_*` to `test_a4_*`, shipped. GAP-2: is
  row B189, landed here; `test_a5_*` is now an ordinary test. GAP-4: see Limits. NIT-1: a limit.
- **s529a (B189, 2026-12-22):** no break. GAP-1 → row B197 (open; the two strict xfails hold it). GAP-2: closed by
  `tests/test_b189_attack_s529a.py`, shipped. GAP-3: the proof runs every file naming `stage_release` (15 without B193).
  NIT-1, NIT-2: limits.

## Limits, by name

- **s485a NIT-1:** Codex's K3 test calls `_lineage_ok` only and builds no pointer; `test_a2_*` covers `read_pointer`.
- **s485a GAP-4:** Codex's K3 evidence was kept on VM101 and was deleted in the owner's 12-21 clean-up; no path is
  cited for it. The evidence is s485a's rerun (`ATTACK_s485a.md`, "READY claims rerun", "Mutants") and s531a's above.
- **s529a NIT-1:** READY_cx_b189's "unverified" loader gate and 23 walk-forward cases pass (measured again above).
- **s529a NIT-2:** `scripts/make_loop_workspace.py --stream-id` (the WATCHER lane id) has no grammar; B189 does not cover it.
- B197 is open: `INTAKE_SOURCE_RE` (`pool_contract.py:707`, `.match` at `:763`) still takes a source ending in a
  newline. Not reachable today; built before the scraper intake is wired with an outside source.
- `miner/dataset_authority.py:80` is row B191, untouched.

## Landing check, package check

- `scripts/todo_landing_check.py` on scratch clones: BASE rc 1, C2 on rows B78, B192, C25; NEW (`--base 2ae040c…
  --include-untracked`) rc 1, the same three rows, plus notes "hash to fill in" for B189 and B198. No NEW-only red.
- `package_s531a.diff` in a fresh clone of BASE: `git apply --check` and `git apply` rc 0; all six paths equal to the
  worktree by `cmp`; `git diff --check` clean.

## Proof and scratch folders to remove at landing

- Kamrui (this machine): `~/s531a_scratch/` (clones `base`, `new`, `fresh`, `todochk`, `b193fit`, `b193base`;
  mutants; logs); this agent worktree `~/.local/state/api-agents/worktrees/20261222-101105-s531a`; `~/s529a_scratch/`
  (s529a's, present here). The inputs folder `~/k3b189_inputs/` is the lead's.
- s485a's `~/s485a_scratch/`: not on this machine; on the machine s485a ran on (not checked).
- Codex: `/tmp/b189_scratch/` and `/tmp/k3d_scratch/` are not on this machine; their own sandboxes (not checked).
