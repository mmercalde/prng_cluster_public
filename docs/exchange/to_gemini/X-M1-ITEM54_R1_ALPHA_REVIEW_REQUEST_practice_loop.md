# X-M1-ITEM54 R1 - Alpha review request to Gemini: item 54, practice draws connected to the loop

Drafted by one Team Alpha agent (Claude, s790a), 2026-12-24, which wrote none of the code. Codex built the package (cx-lh54); a Claude agent attacked it (l080a: BREAK 0, GAP 7, NIT 6). **Five files; two are new.**

Practice draws are made up by a generator. They are not real history, and this is not selfplay.

## Prior record

**Searches run** 2026-12-24 on main `4128f4f`; document line numbers are of that commit. Record set: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/` and `docs/drafts/`.

- S1 `/bin/grep -rlE 'ITEM54|item 54|run_practice_loop|lh54|l080a' <the record set>`: nothing.
- S2 `/bin/grep -n 'practice\|K6' docs/TODO_CONSOLIDATED.md`: the rows below.
- S3 `git log 36c0a3b..4128f4f -- <the changed files>` and the list of all files those four commits change: none is a changed file or one it imports.

| Document | What it holds |
|---|---|
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:95` | Item 54: "Reuse the existing practice library, publisher, workspace builder and replay/loop machinery. Inspect the built patch; retain only the missing connection. Do not create another generator or scorer." `:121`: stage A, routine controlled practice |
| `docs/TODO_CONSOLIDATED.md:243` | Practice streams: the library is on main, nothing calls it; the release of one draw at a time (K6) and the runner (PRAC-3) are open |
| `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:224` | When a cycle carries `DISPATCH_DEMONSTRATION` |

| Item | Label |
|---|---|
| The connection, reuse of the library | ALREADY RECORDED (first two rows) |
| The attack's findings | ALREADY RECORDED in `ATTACK_l080a.md`; NEW to the master list |
| The package | NEW |

Nothing here is CHANGES A RULING. **Not searched:** the live hosts, SER8, the private repository, project files outside the repository, `logs/` (the owner's ruling file; the yes below is quoted from item 9's request; the ruling file itself was not read), and the logs behind the READY and the attack.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items, items 25 and 52 (2026-12-23 10:31 AM). **Item 54 is not one of them. The advisor, not the owner, named item 54 for this route** (the lead's brief for this request, s790a). No yes of the owner that names item 54 is quoted here.
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- **Review class:** BEFORE COMMIT. The package changes WATCHER's loop. Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit

- **Base: `e2219096c9e1f5b960b53daab9c188436b73d878`**
- That is `4128f4f` plus four documents under `docs/exchange/`, no code: `git diff --stat`, lead, 2026-12-24 1:40 PM).
- That line is the only place that names the base. This review copy is a clone of main at that commit, with `package_lh54.diff` applied and nothing committed. The build script refuses any other head and checks every sha256 below before and after the package is applied.
- Built on `36c0a3b`, attacked on `d563a51`. On `4128f4f` it applies with no whitespace error and gives the hashes below. No test was run on `4128f4f`.

### Files in the copy

| File | + / − | Lines after | sha256 on the base (before) | sha256 in this copy (after) |
|---|---|---|---|---|
| `agents/watcher_loop.py` | 172 / 16 | 2367 | `47984dd5a59d8248ebb767e346f692a324967d5dc22901f3f115fda00dc9cb3f` | `6899541f3ba4f641965c107f139041d5eca5d78c48bf252c882aa92abe678d0d` |
| `scripts/make_loop_workspace.py` | 27 / 10 | 610 | `cd2e51998ad2da83e91ceb82a38f3b8a5d7a00a62fe4b9912994c130478666a1` | `f6e9759ec301453adf33f64ecc887a782df2a5338c7f90fa77e9abec378b3f11` |
| `scripts/practice/run_practice_loop.py` | 703 / 0 | 703 | — (new) | `ad2a10ef1bc4381d62227aedbd7b9fe4a76269232a01342b052e6336e56def98` |
| `tests/test_practice_loop_item54.py` | 777 / 0 | 777 | — (new) | `ed4627cb61aa34fd423720753b48ce4d8033354b1c2cae4951864b6ccd23e26b` |
| `tests/test_practice_streams.py` | 28 / 7 | 1235 | `84fc7109d4d5f02479dc27878e5933e85e3e4624d55fcbe2901271bd6f2ab8b7` | `74b006f2dede94163702ae3f2209e46b20f2a15c32c9bcba269363a33be223d2` |

| Record in `docs/drafts/item54_gemini_r1_20261224/` | What it is | sha256 |
|---|---|---|
| `package_lh54.diff` | The diff under review. Read this first | `cac81842363ad26b8008684bd824dfb258fe67d64a017ee0a39c2005d61da7cf` |
| `READY_lh54.md` | The builder's report (Codex) | `5d9e3fb36c9d24e397c3fc378de8a4f2f5e2a95fe9c2f4e73848a66baa5c22a7` |
| `ATTACK_l080a.md` | The last attack (Claude agent) | `3ebe7b60cb03c73d7e03d9450eef324c9586e6c7585077947a72b20c7d4b469e` |

Please reach your own answers from the code first; the attack is one reader's opinion.

## What the package does

- **Set-up** (`scripts/practice/run_practice_loop.py:194-290`): makes the stream with main's generator in a private folder, builds an offline workspace, imports a checkpoint, publishes the first rows. The rest stays in the private vault.
- **Run** (`:643-668`, `:511-640`), per draw: the learner seals (`:332-364`), main's stage tool brings in the next draw, Chapter 13 grades, the stage tool releases. `practice_phase.json` records where it is.
- **The loop** (`agents/watcher_loop.py`): with a practice marker it runs only for the bound request (`:1276-1296`) and accepts the grade already written before release (`:365-400`, `:1066-1075`).
- **Restart** (`run_practice_loop.py:433-498`): finishes a version-file link that a kill interrupted.
- **Histories:** the learner uses main's pinned mode (`:363`).

## The attack's findings

1. GAP 1, open: a kill while Chapter 13 writes its own result leaves a two-name file, and a person must remove one name before the run goes on; no draw is lost.
2. GAP 2, a limit: the first approved retrain in a practice workspace is stopped before Step 3 by main's own check of the input files (`agents/watcher_agent.py:2446-2460`, `preflight_check.py:434-437`); its own package fixes that, comes next and is not under review here.
3. GAP 3, open: 15 of 21 planted faults in the last round's lines are not noticed by the package's tests.
4. GAP 4, stated: the learner can read the private path from its parent's command line and open the next draw before the seal.
5. GAP 5, stated: with default generator settings the stream can be rebuilt from the workspace.
6. GAP 6, stated: practice watches `<workspace>/STOP`, approval watches `/tmp/agent_halt`, and a stopped run can report a missing seal.
7. GAP 7, stated: 17 of the attack before's 24 planted faults are still not noticed.
8. NIT 1, open: each kill in the link window leaves one unused version file.
9. NIT 2, by main's rule: the runner's cycles never carry `DISPATCH_DEMONSTRATION`.
10. NIT 3, open: a restart while Chapter 13 is still finishing can be refused once.
11. NIT 4, main's: the history split can put an evening draw in the train file and the same date's midday draw in the holdout file.
12. NIT 5, open: the builder's logs were not given to the attacker.
13. NIT 6, stated: the "nothing else starts the generator" test looks at fewer files than before.

## Other limits

- Steps 3, 5 and 6 were stand-ins in every test; Chapter 13's grading was real.
- By main's rules a kill can leave "child unknown" or "partial seal", which a person settles (9 of 108 kills).
- A power cut that loses unsynced data was not tested.

## Proof

CPU only, made-up draws. `tests/test_practice_loop_item54.py`: 23 of 23 (builder on `36c0a3b`; l080a on `d563a51`). l080a: main and package equal in 757 records without the new option; 108 kills and 92 full-disk cases, none lost or graded twice; `tests/test_practice_streams.py` 33 of 33; `tests/test_watcher_loop_lane_a.py` 30 of 30.

## Scope

In: the five files. Out: the generator, the stage tool, the next package (finding 2), the real stream, any hit rate. TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. Nothing in this package or its tests measures that. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Can a practice run read or write a real path?** `scripts/practice/run_practice_loop.py:34-81` (paths, tree), `:124-127`, `:293-322` (receivers), `:332-343` (the learner's folder and environment), `:501-508` (grading); `agents/watcher_loop.py:1276-1296`; for approval `:2355-2363` and `agents/watcher_agent.py:481`.

**Q2. Can real draws enter a practice workspace?** `run_practice_loop.py:147-187` (the generator's settings and checks), `:210-236` (the scored rows, sidecar and model the caller supplies, and what the proof file binds), `:286-290` with `scripts/make_loop_workspace.py:208` (the workspace is a clone of the checkout), `:316-320` and `:454-465` (import and publish).

**Q3. Can a practice result be taken for a real one?** The marker and lineage (`run_practice_loop.py:249-258`, `:325-329`), the seal checked in `live` shape (`:423`), the grade reused by the loop (`agents/watcher_loop.py:365-400`, `:1066-1075`), the labels (`:1641-1645`). Who reads these files, and what tells them it is practice?

**Q4. What happens at a kill between two writes?** `run_practice_loop.py:546`, `:569`, `:579`, `:602`, `:624-625`, `:638`, and the repair `:433-498`. Is a draw lost, graded twice or released ungraded? Can the repair remove a file it should not?

**Q5. Does anything change for an ordinary or replay run?** `agents/watcher_loop.py:1295-1296`, `:1404`, `:1510`, `:2020-2049`; `scripts/make_loop_workspace.py:275`, `:294-297`, `:409-420`; `tests/test_practice_streams.py:825-835`, whose list leaves out a path that is not in the repository (`:833`).

**Q6. What must a landing proof run?** `CLAUDE.md:425` (every test file that imports or names a changed path, plus `docs/PROOF_CORE_LIST.md`). Named and not run on this package by l080a: `tests/test_loop_wiring.py`, `tests/test_loop_entry_replay.py`, `tests/test_why_report_flags.py`, `tests/test_watcher_b109_loopback.py`, the `tests/test_walk_forward_gate_*` and `tests/test_b183_*` files, `tests/test_b189_attack_s529a.py`.
