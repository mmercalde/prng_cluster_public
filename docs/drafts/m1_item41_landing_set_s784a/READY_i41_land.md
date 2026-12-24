## Prior record

**Searches run** (task s784a, 2026-12-24, worktree HEAD `4128f4f`):

- S1 `/bin/grep -rlE --exclude=LEDGER.md 'B203|Step 2 off versus on|item 41|item 29' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` was the request's S1 on `d563a51` (8 files). Between `d563a51` and `4128f4f` only `docs/TODO_CONSOLIDATED.md` changed among the record set and the code the test reads (`git diff --name-only d563a51 HEAD -- <those paths>`), so S1 was not run again; row B203 was found again with `/bin/grep -n '^| B203 ' docs/TODO_CONSOLIDATED.md` (`:506`, read in full).
- S2 `ls docs/exchange/to_gemini docs/exchange/from_gemini docs/drafts | grep -iE 'item41|ITEM41'` on `4128f4f`: nothing. **No request, review, ledger line or record of item 41 is on main.** `docs/exchange/GEMINI_LEDGER.md` ends with the X-M1-ITEM19 line (10 lines).
- S3 the documents Gemini's finding 1 names, each opened at its line on `4128f4f` (table below).
- S4 `scripts/owner_land.py:20-35`, `:80-95`, `:525-550` and `scripts/gate12_parity_gate.py:174-185`: which paths the script refuses.
- S5 the inputs given (`~/s784a_inputs`, 13 files, `sha256sum -c --quiet SHA256SUMS_lead` exit 0): READY_lm41, ATTACK_l076a, the package, the Gemini request, review and ledger line, the to-do row text and s778a's REBASE sheet and build script; item 19's landing set as the form.

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:506` (row B203) | The M1 path: the gate's first acceptance case, Step 2 off versus on; OPEN, not built |
| `docs/TODO_CONSOLIDATED.md:221` (item 7's row) | The standing walk-forward gate; first acceptance case Step 2 off versus on |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:100` (row 41) | "Reuse item 29's test; verify coverage of WATCHER's actual Step 2 dispatch. Retain any narrowly necessary missing assertion, not a new independent gate." |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` | The review route: Codex-built code gets a Claude attack and a Gemini review |
| `READY_lm41.md`, `ATTACK_l076a.md` (records folder) | The builder's report, fix round 2 of 2; the last attack, BREAK 0, GAP 2, NIT 3 |
| `docs/exchange/from_gemini/X-M1-ITEM41_R1_GEMINI_REVIEW.md` (in this set, not on main yet) | Q1, Q4 NO OBJECTION; Q3, Q5 SUGGESTION; Q2 OBJECTION, THEORETICAL; five findings |

**Documents Gemini's finding 1 says the request did not name, each opened by s784a on `4128f4f`**

| Gemini's cite | Opened at | What it holds |
|---|---|---|
| `docs/TODO_CONSOLIDATED.md:503` (row B202) | `:505` (the row moved by 2 lines with U4's top line) | B202: WATCHER runs Step 2 with its pin; `step2_apply` stays off everywhere and turns on through the gate's first case (row B203); the owner's six answers of 2026-12-22 3:12 PM |
| `docs/TODO_CONSOLIDATED.md:196` (item 4's row) | `:198` | Item 4: Step 2 settings reach Steps 3 and 5 (`--step2-apply`, default off); v1 LANDED `4135951`, 4b `e29271d`, 4c |
| `docs/exchange/to_beta/X-ITEM4-STEP2_R1_ALPHA_REVIEW_REQUEST_code.md:14,29-37` | same lines | The item 4 scope ruling (seven scorer settings behind `step2_apply`, default off); the files under review: the Step 3 shell, the job generator, Step 5, `utils/step2_config.py` |
| `docs/exchange/to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:53-59` | same lines | The start of its "Documents that decide" table of owner rulings |
| `docs/drafts/item7_v1/READY_ITEM7_U3_20261201.md:54-60,157-164` | `:52` (D3), `:147-148` (O1, O2) | D3: Step 3 takes the Step 2 config as `config`, Step 5 as `step2_config`. O1: `agents/watcher_applied_types.py` types `step2_apply` as bool. O2: Step 3 has no `step2_config` parameter. **Gemini's two ranges hold other text** (`:54-60` is D5-D8, `:157-164` is "What was built") |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:87` (row 29) | `:88` | Row 29: "Existing gate case: configuration and acceptance run, not another implementation. Schedule under existing prerequisites and owner authorization." Row 41 (`:100`) says "Reuse item 29's test". **Cite off by one** (`:87` is row 26) |
| `docs/exchange/GEMINI_RELAY_PROTOCOL.md:20-23,81-83` | same lines | §2 rule 1, "Michael says yes to this use. Gemini is never run on a session's own initiative."; the denied-actions rule |
| `CLAUDE.md:455-464` | `:471` ("Gemini reviews") | Gemini only through the relay, never without Michael's yes for that item. **Gemini's range holds the base-sha and every-core rules, not this section; `CLAUDE.md` did not change between `d563a51` and `4128f4f`** |

**Labels**

| Item | Label |
|---|---|
| Step 2 off versus on as the first acceptance case; B203 stays OPEN | ALREADY RECORDED (rows B203, item 7) |
| GAP-1, GAP-2, GAP-5, NIT-1 to NIT-3 | ALREADY RECORDED (`ATTACK_l076a.md` "Findings"; request "Stated limits"); written into row B203 by `todo_edit.diff` |
| No owner yes naming item 41 is quoted; the advisor named it for this route | ALREADY RECORDED (request "Request" (b)); Gemini's finding 1 repeats it against the relay protocol and `CLAUDE.md` |
| Gemini's findings 2 to 5 (test limits) | NEW (to the repository); written into row B203 |
| Gemini's finding 1 documents | ALREADY RECORDED each in its own file; NEW to this item's prior record (table above) |
| Gemini's off line cites (finding 1 for `item7_v1` READY, strategy `:87`, `CLAUDE.md`; findings 2 and 3 by one or two lines, and WATCHER and loop lines) | NEW, records only |
| Gemini's Q5 | NEW, not taken |
| Anything that changes a ruling | none |

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner's ruling file; the yes is quoted from the request, not read here), project files outside the repository, the earlier attack l052a and the ll41 package, the builder's proof folder `/tmp/lm41-proof`, l076a's probes, the relay's own test file (its opening was refused; see `PROOF_LIST_i41.md` line 25), and the B161 and B35 exchange files of S1 beyond their names.

## What lands

**Base: `4128f4ff68dca2a3605b6c1185b99bd9288fb284`** (main, U4). Proof and scratch folders: none left (s784a's tree and scratch under `/var/tmp/s784a_t` are removed at the end of the job).

**M1 item 41, one test file** (row B203): `tests/test_item41_watcher_step2_argv.py` calls WATCHER's real `run_step` for Step 3 and Step 5, stops at `Popen` before any child starts, and compares the command with program names, option names and values written in the test, with Step 2 bare off, gate off and gate on. The gate's settings come from its own `step_params_for`. No production line changes. No switch, no option, no setting.

| Changed file | sha256 after the package |
|---|---|
| `tests/test_item41_watcher_step2_argv.py` (new, 225 lines, 9,236 bytes) | `3822ec89de72109f69e9e0f0df5d5faa43dad08b69a9964f4e22ccd9b9e727c3` |

`package_i41_land.diff` is lm41's `package_lm41.diff` byte for byte (sha256 `7d6b8df8…b658757`, 9,682 bytes). On a `git archive 4128f4f` tree after `git init`, `git apply --check -v --whitespace=error-all` passes: one hunk, a new file, no moved context. The file then hashes as above, the value in READY_lm41, in the Gemini request and in the attack. So the bytes built, attacked and read are the bytes that land.

## Who built, attacked and read

- **Built:** Codex, cx-ll41, then fix rounds to cx-lm41 (round 2 of 2), base `496fa25`.
- **Attacked:** Claude agents l052a (first package) and l076a (lm41, on `36c0a3b`): BREAK 0, GAP 2, NIT 3.
- **Read:** Gemini in Beta's place, X-M1-ITEM41 R1, 2026-12-24 12:04 PM, on `d563a51` plus the package: Q1, Q4 NO OBJECTION; Q3, Q5 SUGGESTION; Q2 OBJECTION, THEORETICAL. It is not binding and holds nothing. Owner approval quoted in the request: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"; it named items 25 and 52; **the advisor, not the owner, named item 41** (request, "Request" (b)).
- **Nobody has run a test on `4128f4f`** nor on `d563a51`. The landing proof (`PROOF_LIST_i41.md`) is the first run on this base.

## Stated limits

1. **GAP-1.** The test calls `run_step` without the loop's hook (`tests/test_item41_watcher_step2_argv.py:33`), while every gate cycle passes one (`agents/watcher_loop.py:1800`), so a fault only on that route is not seen.
2. **GAP-2.** Some of the test's own lines are held by no test: going back to WATCHER's table or the gate's values for the expected values, or dropping the joined-beside-separate clause at `:90`, turns nothing red; the lines are right today.
3. **Nothing past the command line is checked:** the Step 3 shell's options and forwarding, the job generator's config read and Step 5's parsing.
4. **Stubbed hand-overs:** writing the config file (`materialize_settings`, `:55`) and the Step 3 binding hand-over (`:62`) are stubbed or added by hand.
5. **NIT-1.** READY_lm41's base is `496fa25` and it cites row B203 as `:498`; the row is at `:506` on `4128f4f`; no file the test reads changed between them.
6. **NIT-2.** A temporary folder with `"; "` in its name makes 6 of the 14 tests fail, because the test splits its message there (`:174`).
7. **NIT-3.** Writing Step 3's manifest default as `"off"` instead of `null` turns `test_main_off` red, though the meaning is the same.
8. **Gemini 2.** For Step 3 with Step 2 off, the check accepts `--flag=value` tokens, which the Step 3 shell ignores.
9. **Gemini 3.** The interpreter before the program name (`bash` or `python3`) is not compared.
10. **Gemini 4.** The freshness check is stubbed instead of forcing the steps, so a skip on an unforced call is not seen.
11. **Gemini 5.** Step 3 is not checked for an absent `--step3-binding`, nor Step 5 for an absent `--config`.
12. **No first real case.** Step 2 off versus on through the gate has not run, and B202's `tests/test_b35_step2_pin_default.py:433` test is not updated; row B203 stays OPEN.

## Gemini's findings 2 to 5, read at their lines

Each was read in a `git archive 4128f4f` tree with the package applied (the test file is the same bytes Gemini read; none of the code it cites changed between `d563a51` and `4128f4f`).

| Finding | Gemini's line | Does the line say what Gemini says? | Today's code |
|---|---|---|---|
| 2, Step 3 off accepts `--flag=value` | test `:85` | **Yes, at `:87`** (`separate_only = step == 3 and mode == "on"`; `:85` builds `joined`, `:88-89` merge it when not separate-only). The shell's parse loop sends any `--flag=value` to `*) echo "Note: Ignoring unknown option"` (`run_step3_full_scoring.sh:380-383`) and keeps its defaults `CONFIG_FILE="optimal_scorer_config.json"`, `STEP2_APPLY="off"` (`:310`, `:315`) | Nothing of it is wrong on today's code: WATCHER builds separate tokens (`agents/watcher_agent.py:3135`, `cmd.extend([f"--{cli_key}", str(value)])`, named style). And a joined token passes only with the expected off value, which equals the shell's own default, so Step 3 would get the same settings unless those defaults change |
| 3, `argv[0]` unchecked | test `:71` | **Yes, at `:72`** (`if argv[1:2] != [programs[step]]`; `:71` is `argv = commands[step]`) | Nothing of it is wrong on today's code: the interpreter is chosen by the script's suffix (`agents/watcher_agent.py:3054-3057`; Gemini cites `:3085-3088`) |
| 4, freshness stubbed, no `force_steps` | test `:41-44`, `:65` | **Yes**: the config is `:42-45` and holds no `force_steps`; `:65` patches `check_output_freshness` to "stale". Unforced, `run_step` skips a step whose outputs look fresh, without looking at the Step 2 settings (`agents/watcher_agent.py:2638-2675`, `:1411-1432`) | Nothing of it is wrong on today's code on the gate's route: the loop adds its steps to `force_steps` before it runs them (`agents/watcher_loop.py:1746`; Gemini cites `:1744`) |
| 5, cross-step flags unchecked | test `:74-81` | **Yes**: `expected` names `--step2-apply`, `--step2-config` and one of `--step3-binding` (Step 5) or `--config` (Step 3), never the other | Nothing of it is wrong on today's code: `full_scoring.json`'s `default_params` has no `step3_binding` and `reinforcement.json`'s has no `config`, and `run_step` drops any key the manifest does not declare (`agents/watcher_agent.py:2629-2635`) |

**4 of 4 true at their lines** (findings 2 and 3 one and two lines off; the text is there). None is a fault of today's code; each lets the test stay green only if WATCHER's command builder, its callers or the manifests change. They are not taken in this landing: the package is at round 2 of 2 and its lines are not changed (`CLAUDE.md` proof routine item 4). They are stated as limits 8 to 11 and in row B203.

**Gemini's finding 1** (documents the request did not name): those documents are added to this READY's prior record above, each opened at its line. Three of Gemini's cites are off; recorded there, records only.

**Gemini's Q5** (lines `:122-225` could be dropped, keeping `:24-119`): not taken; the package lands as built, and those lines are what catch most of the builder's planted faults P1-P17 (`ATTACK_l076a.md` section 10).

## Landing order and what to check first

Landings named to come first: item 49, item 25, item 7, round A, item 24, item 19, item 45. Before this one lands, on the main of that moment (`M`):

1. **Code lines.** `git diff --stat 4128f4f M -- tests/test_item41_watcher_step2_argv.py agents/watcher_agent.py agents/walk_forward_gate_apply.py agents/watcher_loop.py agent_manifests/full_scoring.json agent_manifests/reinforcement.json run_step3_full_scoring.sh generate_step3_scoring_jobs.py meta_prediction_optimizer_anti_overfit.py tests/test_b35_step2_pin_default.py` empty means no line the test reads or the limits cite moved. If `agents/watcher_agent.py` or a manifest changed (item 43 changes WATCHER), the test's result on `M` is unknown until it runs, and line 1 of the proof list must be compared with 14 passed. Then on a fresh `git archive M` tree after `git init`: `git apply --check -v package_i41_land.diff` must pass (it fails only if the path is taken), and the file must hash `3822ec89…b9e727c3`.
2. **The to-do.** `git apply --check todo_edit.diff` fails once any earlier landing rewrites the "at this commit" line at the top (each landing does; item 19's set does it, and changes row B176). Then redo by hand: the earlier landing's "at this commit" becomes "at `<its sha>`", fill its landing hash in its row, and add this set's top line and the B203 cell unchanged. `git diff 4128f4f M -- docs/TODO_CONSOLIDATED.md | grep -E '^[-+]\| B203 '` empty means row B203 itself is untouched; if B230's "DONE this commit" was already filled, drop that hunk.
3. **The Gemini ledger.** `exchange/gemini_ledger_i41.diff` applies while the X-M1-ITEM19 line is the last (checked on `4128f4f`). **If item 7's exchange commit lands first**, its X-M1-ITEM7 line goes at the end of `docs/exchange/GEMINI_LEDGER.md` and this diff fails on context. Then add the X-M1-ITEM41 line, byte for byte the `+` line of `exchange/gemini_ledger_i41.diff`, as the new last line, after item 7's; the file's sha256 then differs from the one in `landing_paths.txt` and is recorded at landing. `git diff 4128f4f M -- docs/exchange/GEMINI_LEDGER.md` empty means nothing moved.

## READY

The test file is ready to land on `4128f4f` after the targeted proof in `PROOF_LIST_i41.md` (not run here). The exchange commit E (the X-M1-ITEM41 request, review, ledger line and the three records) goes first, documents only; then the landing commit A. Paths and order: `landing_paths.txt`. Base: `4128f4ff68dca2a3605b6c1185b99bd9288fb284`. Proof and scratch folders: none.

Nothing here measures hit rate.
