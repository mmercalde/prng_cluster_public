# X-M1-ITEM41 R1 - Alpha review request to Gemini: item 41, the test of WATCHER's Step 3 and Step 5 commands for Step 2 off and on (M1 item 41; row B203)

Drafted by one Team Alpha agent (Claude, task s778a), 2026-12-24, on main `d563a51`. It wrote none of the code under review. Codex built the package (cx-ll41, then fix rounds to cx-lm41, round 2 of 2); a Claude agent attacked the last round (l076a: BREAK 0, GAP 2, NIT 3). Gemini reviews it in Beta's place, under the yes quoted under "Request". **The package is one new test file, `tests/test_item41_watcher_step2_argv.py` (225 lines), and changes no other line.**

## Prior record

**Searches run**, 2026-12-24, on main `d563a51064f0a79ba02ec68036d72ff247b42652`. Scope "the record set" below means `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`.

- S1 `/bin/grep -rlE --exclude=LEDGER.md 'B203|Step 2 off versus on|item 41|item 29' <the record set>`: 8 files, the same count as the builder's and the attacker's searches: `docs/TODO_CONSOLIDATED.md`; `docs/exchange/to_beta/X-ITEM7-PLAN_R1_ALPHA_REVIEW_REQUEST_plan.md`; `docs/exchange/to_beta/X-B35-PIN-DEFAULT_R1_ALPHA_REVIEW_REQUEST_step2_pin_by_default.md`; the B161 R1 and R2 requests and Beta's R1 and R2 reviews (`X-B161-SEALED-WRITE-BACK`); `docs/exchange/sync/4_ALPHA_NOTE_SEQUENCE_20261129.md`. Not read beyond the lines the READY and the attack cite.
- S2 `/bin/grep -rlE 'ITEM41|item41|test_item41|lm41|l076a' <the record set> docs/drafts`: nothing. **No request, review or record of item 41 is on main.**
- S3 `ls docs/exchange/to_gemini docs/exchange/from_gemini` and `/bin/grep -nE 'ITEM41|item 41' docs/exchange/GEMINI_LEDGER.md docs/TODO_CONSOLIDATED.md`: five Gemini threads on main (B123-D3, B179, B39, M1-ITEM19, M1-ITEM25); none for item 41; no ledger line.
- S4 `/bin/grep -n 'B203' docs/TODO_CONSOLIDATED.md`: row B203 at `:504` (read in full) and the "Brought current" line `:23` (read around the match: "new rows B203 and B204 (the M1 path)"). Item 7's row, `:219`: "First acceptance case: Step 2 off versus on" (read its first 400 characters).
- S5 `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:100` (row 41) and `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` (the review route). Read as lines.
- S6 the commits since the package's base: `for c in $(git rev-list 496fa25..d563a51); do git diff-tree --no-commit-id --name-only -r $c -- tests/test_item41_watcher_step2_argv.py agents/watcher_agent.py agents/walk_forward_gate_apply.py agents/watcher_loop.py agent_manifests/full_scoring.json agent_manifests/reinforcement.json run_step3_full_scoring.sh generate_step3_scoring_jobs.py meta_prediction_optimizer_anti_overfit.py; done`: none of the four commits (`36c0a3b`, `1965846`, `cb4346f`, `d563a51`) touches any of them.
- The builder's and the attacker's prior records are in the records folder (`READY_lm41.md` and `ATTACK_l076a.md`, first sections).

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:504` (row B203) | The M1 path: the walk-forward gate's first acceptance case, Step 2 off versus on, by which Steps 3 and 5 read Step 2's pinned settings; OPEN, not built |
| `docs/TODO_CONSOLIDATED.md:219` (item 7's row) | The standing walk-forward gate; first acceptance case Step 2 off versus on |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:100` | Row 41, word for word: "Existing historical gate checks the pin and read-back. Reuse item 29's test; verify coverage of WATCHER's actual Step 2 dispatch. Retain any narrowly necessary missing assertion, not a new independent gate." |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` | The review route (Codex-built code: Claude attack, Gemini review) |
| `agents/walk_forward_gate_apply.py:519-531` (`step_params_for`) | The gate's per-step settings: Step 3 `step2_apply` and `config`, Step 5 `step2_apply` and `step2_config` |
| `CLAUDE.md` section 1 rule 3 | WATCHER may start a run by itself within its registered switches; agents never do |

**Labels**

| Item | Label |
|---|---|
| Step 2 off versus on as the first acceptance case | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:219`, `:504`) |
| Row 41's scope ("not a new independent gate") | ALREADY RECORDED (strategy `:100`) |
| The earlier attack's findings (l052a) and their state | ALREADY RECORDED (`ATTACK_l076a.md`, section 1) |
| GAP-5 of l052a: nothing past the command line is checked | ALREADY RECORDED (`READY_lm41.md`, "Limits"; `ATTACK_l076a.md`, section 1) |
| l076a's GAP-1, GAP-2, NIT-1 to NIT-3 | ALREADY RECORDED (`ATTACK_l076a.md`, "Findings"); NEW to the master list |
| The test file | NEW |
| Anything that changes a ruling | none found |

**Not searched:** VM101 beyond this worktree, the Kamrui, SER8, the rigs, the private repository, project files outside the repository, `logs/` (the owner's ruling file; the yes below is quoted from item 25 part b's request, not read by the drafting agent), the earlier attack `ATTACK_l052a.md` and the ll41 package (not in this copy), the builder's proof folder (`/tmp/lm41-proof`), the attacker's probes and logs (`out/…`), the six exchange files of S1 beyond the lines cited, and the M1 table the strategy refers to.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items, items 25 and 52 (2026-12-23 10:31 AM). **Item 41 is not one of them. The advisor, not the owner, named item 41 for this route** (the lead's brief for this request, s778a). No yes of the owner that names item 41 is quoted here.
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- **Review class:** BEFORE COMMIT, as the lead routes it. The file is a test of WATCHER's launch command for Steps 3 and 5 on the route of the walk-forward gate's first acceptance case; it changes no production line. Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit

- **Base: `d563a51064f0a79ba02ec68036d72ff247b42652`** (main, the exchange records of X-M1-ITEM25 R1 and X-M1-ITEM19 R1). This review copy is a clone of main's head when the lead builds it, with `package_lm41.diff` applied and nothing committed. The build script refuses any other base and checks the sha256 of every file below.
- The package was built on `496fa25` (`READY_lm41.md`, "Base"); the attack (l076a) ran on `36c0a3b`. No commit from `496fa25` to `d563a51` touches the test file, WATCHER, the gate's apply module, the loop, the two manifests, the Step 3 launcher, the job generator or the Step 5 program (S6).
- Measured by s778a on `d563a51` in a `git archive` tree after `git init`, with `git apply --check -v --whitespace=error-all`: the package applies (one hunk, `@@ -0,0 +1,225 @@`, a new file); the file then has 225 lines, 9,236 bytes and sha256 `3822ec89de72109f69e9e0f0df5d5faa43dad08b69a9964f4e22ccd9b9e727c3`, the READY's value. The tree was removed.
- **No test has been run on this base**, by anyone. See "Proof".

### Files in the copy

| File | Lines | sha256 in this copy |
|---|---|---|
| `tests/test_item41_watcher_step2_argv.py` (new) | 225 | `3822ec89de72109f69e9e0f0df5d5faa43dad08b69a9964f4e22ccd9b9e727c3` |

Records, in `docs/drafts/item41_gemini_r1_20261224/`:

| File | What it is | sha256 |
|---|---|---|
| `package_lm41.diff` | The package, the diff under review (9,682 bytes, one new file). Read this first | `7d6b8df8cbb2f76b9037d253c287d23241885dec904894c1a52bd3128b658757` |
| `READY_lm41.md` | The builder's report (Codex, cx-lm41, fix round 2 of 2) | `5191f966070fcffbcbb1aef5c63abe7c8db40a4b9e6b0f38f76cfbbaafaf18f8` |
| `ATTACK_l076a.md` | The last attack (Claude agent l076a) | `afdc60b3ae1dfe1158b1073042b580af8bd990c8f577ccb9f410598aab58d905` |

The round's delta (`delta_since_ll41.diff`, against the earlier package) is not in this copy; it restores the gate driver to main's bytes and moves the check into the test (`READY_lm41.md`, "Brief points" 1 and 2). Please reach your own answers from the code first; the attack report is one reader's opinion.

## What the test does

All lines are those of the test file in this copy.

- `_watcher_child_argv` (`:24-36`) calls the real `WatcherAgent.run_step` with `subprocess.Popen` replaced by a function that raises with the command (`:28-31`), so no child starts; it returns that command.
- `check_watcher_step2_argv` (`:39-94`) builds a bare `WatcherAgent` (`:41-48`, three methods stubbed), takes the per-step settings from the gate's own `step_params_for` with `materialize_settings` stubbed to a made-up path (`:54-59`), adds the Step 5 binding by hand when on (`:60-62`), patches out the dataset keys and the freshness check (`:64-65`), and compares each command with values written in the test: the program names (`:68`) and the expected options (`:74-81`), counting the separate and the `--flag=value` forms (`:82-92`).
- The fixture (`:97-108`) moves into pytest's temporary folder, copies the two shipped manifests there, and makes the dataset preflight fail the test if reached.
- `test_main_off` and `test_main_on` (`:111-119`) are the two cases that check WATCHER; the other four tests (`:122-225`) check the checker (`ATTACK_l076a.md`, section 10).

## Stated limits

1. **GAP-1.** The test calls WATCHER's `run_step` without the loop's hook (`:33`), while every gate cycle passes one (`agents/watcher_loop.py:1800`, `run_step(step, sp, _loop=hook)`; also `:1703`). A fault that shows only on that route is not seen (the attack's N8). The attack found no difference today with a stand-in hook; the applied-values recorder a gate cycle carries was not probed.
2. **GAP-2.** Some of the test's own lines are held by no test: going back to WATCHER's own table for the program names (Q5) or to the gate's own values for the expected settings (Q9, Q10), or to hand-written settings (Q11), turns nothing red; nor does removing the clause for a joined copy beside a separate one (`:90`, Q6). The lines are right today.
3. **Nothing past the command line is checked** (l052a GAP-5): the Step 3 shell's options and forwarding (`run_step3_full_scoring.sh:357`, `:377`, `:441`), the job generator's config read (`generate_step3_scoring_jobs.py:375`) and Step 5's parsing (`meta_prediction_optimizer_anti_overfit.py:4953`). Writing the config file and the Step 3 completion hook that hands over the binding are stubbed or added by hand (`:55`, `:62`).
4. **NIT-1.** The READY's base is `496fa25`, not the attack's `36c0a3b` nor this request's `d563a51`; no file the test reads or loads changed between them (S6). The READY cites row B203 as `docs/TODO_CONSOLIDATED.md:498`; it is `:504` at `d563a51`.
5. **NIT-2.** A temporary folder with `"; "` in its name makes 6 of the 14 tests fail, because the test splits its message there (`:174`).
6. **NIT-3.** Writing Step 3's manifest default as `"off"` instead of `null` (`agent_manifests/full_scoring.json:128`) turns `test_main_off` red, though the meaning is the same.

Row B203 stays OPEN after this package lands: the first real case has not run. Row B203 also names B202's `tests/test_b35_step2_pin_default.py::test_keep_other_manifests_have_no_bool_flag_args_and_apply_off` (`:433`) as a test that turns red when the row is done; this package does not touch it.

## Proof

Nobody has run a test on the base `d563a51`. All numbers are CPU only, one test file at a time, on made-up files.

| Run | Who, on which base | Result |
|---|---|---|
| `tests/test_item41_watcher_step2_argv.py` | builder, `496fa25`; l076a, `36c0a3b` | 14 passed, both |
| `test_walk_forward_gate_apply.py` | l076a, `36c0a3b`, with and without the package | 77 passed, 1 skipped, both |
| `test_walk_forward_gate_e2e.py` without its real case | l076a, `36c0a3b`, with and without | 9 passed, both (one red on both without a `data/` folder, passes with an empty one) |
| Planted faults in WATCHER, the manifests and the gate | builder 14 (W1-W7, M1-M7); l076a 21 earlier + 18 own | 14 of 14; 16 of 21 (L1-L3, J1, S1 past the command line not caught); 14 of 18 (N8 GAP-1, N9, N10, N15 not caught) |
| Planted faults in the test's own lines | builder 17 (P1-P17); l076a 18 (Q1-Q18) | 17 of 17; 11 of 18 (GAP-2 and Q8, Q14) |

Not run by anyone: anything on `d563a51`; the landing proof on `docs/PROOF_CORE_LIST.md`; a full gate case (by the brief); `test_walk_forward_gate_loop_hook.py` (the attack read `:261-263`, did not run it).

## Scope

In scope: whether the test checks WATCHER's real Step 3 and Step 5 commands against values WATCHER did not write; whether it can be green while a step gets the wrong setting on the route it covers; GAP-1 and GAP-2 as fix-or-limit questions; whether running it can write, start or read anything outside its temporary folder; whether a smaller test does the job. All of it can be answered by reading.

Out of scope: the gate's design and its apply switch (`configs/walk_forward_gate.json`, off on main); the Step 3 shell, the job generator and Step 5 past the command line (limit 3); rows B202 and B204; the sieve, the pipeline steps and any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. This test checks which settings WATCHER hands to Steps 3 and 5. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Does the test compare WATCHER's command with something WATCHER did not write itself?** Read `tests/test_item41_watcher_step2_argv.py:54-62`, `:68`, `:74-81`, against `agents/walk_forward_gate_apply.py:519-531` and `agents/watcher_agent.py:504-512` (`STEP_SCRIPTS`). Which expected values come from the test, which from the gate, which from WATCHER?

**Q2. Can the test be green while Step 3 or Step 5 gets the wrong setting on the route it covers?** Read `:82-92` (the option count, the joined form, `separate_only`), `:64-65` and `:97-108`, with `agent_manifests/full_scoring.json:119`, `:128` and `agent_manifests/reinforcement.json:205-207`. The route covered is `run_step` without the loop's hook, up to the command passed to `Popen` (`agents/watcher_agent.py:3806`).

**Q3. GAP-1 and GAP-2: fix before landing, or limit?** GAP-1: `:33` against `agents/watcher_loop.py:1703` and `:1800`. GAP-2: `:68`, `:74-81`, `:90`. Out of scope: the design of a fix.

**Q4. Can the test write, start or read anything outside its temporary folder?** Read `:28-31`, `:41-48`, `:64-65`, `:97-108`, and what `agents/watcher_agent.py` `run_step` (`:2515`) and `_run_step_streaming` (`:3772`) do before `Popen` at `:3806`. The manifests are read from the repository (`:106-107`) and copied.

**Q5. Is a smaller test enough?** The attack's section 10 says `:24-119` do the job and `:122-225` test the checker. Should the package keep all six tests, or fewer?
