# X-B35-PIN-DEFAULT R1: Alpha review request. CODE review before commit (row B35, part B8/P1: WATCHER runs Step 2 with its pin by default)

## Prior record

**Thread check.** X-B35-PIN-DEFAULT is a new thread. `docs/exchange/LEDGER.md` and `docs/exchange/DEFERRED.md` have no line with
`B35` or `PIN-DEFAULT` (read again at `aafa0c0`). Two files under `docs/exchange/` name row B35, both for its other hash items:
`to_beta/X-B94-COMPARE_R3_ALPHA_REPLY_step5_failed_family_package.md` (`:17`, `:37`, `:165`) and
`from_beta/X-B94-COMPARE_R3_BETA_REVIEW.md` (`:40`, `:69`). No request puts this change to Beta.

**Searches run** (2026-12-23, at `eb11b1b` and again at `aafa0c0`, same counts; line numbers are at `aafa0c0`), as
`git grep -niE 'step2_config_pin|STEP2_PIN|step2_pin_not_routed|bool_flag_args|watcher_step2_pin|B8/P1|pin by default' -- <scope>`:

| Scope | Matching lines |
|---|---|
| `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/` | 0 each |
| `docs/TODO_CONSOLIDATED.md` | 1: row B35 (`:302`) |
| `docs/TFM_HASH_POLICY_TRACKER.md` | 1: `:112`, "Owner: yes to pin by default" |
| `docs/drafts/` | 13, among them `hash_policy_v1/TODO_AND_POLICY_WORDING_V2_20261202.patch:82` and `item6_v1/AUDIT_UNLANDED_WORKTREES_20261204.md:96`, `:195` |

**Found outside that search:** `docs/CHAPTER_3_ALIGNMENT_AUDIT.md` §9.5 (`:828-846`), the Chapter 13 door that runs Step 2 (limit 14). The search words
above do not find it.

**Owner rulings** (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, git-ignored; cited as RF:<line>, from the lead's extract):
- RF:4596 (2026-12-22 2:06 PM): the re-check comes first; "the build is Claude's and goes to Beta, since it is WATCHER code."
- RF:4679-4686 (3:12 PM block, point 2): the six points. Quoted one by one in "The six ruled points".
  Approved by the owner: RF:4672, owner in the lead's chat, 2026-12-22 3:21 PM: "Approved: act on ADVISOR_TO_LEAD, 3:12 PM and 3:24 PM blocks."
- RF:4840 (5:21 PM): "B35: G1 yes, add the line. N1 keep the misspelling refusal."
- RF:4863 (5:27 PM): "B35 explicit off: change of ruling. Keep the refusal, option (a). Do not build the off arm. The fix round carries
  G1 only." This replaced the owner's 5:21 PM approval of an off arm (the 4:56 PM block, RF:4848-4857). No off arm is in the package.
- RF:4931 (5:58 PM block, point 1): the s566a test groups that compare argv against `ffdec6d`: "ship them as they are."
  Approved by the owner: RF:4940, owner in the lead's chat, 2026-12-22 5:58 PM: "Approved: act on ADVISOR_TO_LEAD, 5:58 PM block." Point 1 was in the block at that approval; the 6:03 PM re-approval (RF:4946) covers the later changes to points 3 and 6.
- RF:4970 (6:30 PM block, point 2; approved, RF:4965): "a tests-only round before Beta, not a stated limit"; "F2 (13 tests need a
  full clone, exit 128 in a shallow clone or an archive) is a stated limit in READY, and the landing proof runs them in a full clone."
- 2026-12-02 10:57, Q1 (`OWNER_RULING_file_hash_policy_20261202.txt:18`, as quoted by s554a): pin by default, yes; `step2_apply`
  stays default off.

**Rows** (`docs/TODO_CONSOLIDATED.md` at `aafa0c0`): B35 `:302`, B34 `:301`, item 7 `:187`, B119 `:387`, B161 `:429`. All open or partly done.

| Item | Label |
|---|---|
| The six points as built; G1; N1 kept; an explicit off refused; F1's tests; F2 as a limit | ALREADY RECORDED (rulings above) |
| The manifest field `bool_flag_args`; "the pin must be rewritten by this run" | NEW (builder's mechanism and builder's reading of point 6, stated in `READY_s564a.md`) |
| Main moved under the package: `agents/watcher_applied_types.py` and `utils/step2_config.py` changed in `eb11b1b` | NEW (measured by s603a) |
| After a pair failure, and once the halt is cleared, the next unforced WATCHER run can skip Step 2 as fresh (limit 7) | NEW as a statement (read by s603a, not run); reuse of old output is ALREADY RECORDED (point 2, H2) |

CHANGES A RULING: none found.

**Not searched:** all other hosts and their archives, the private repository, project files outside the repository, the ruling files
themselves, and the 12-02 plan `PLAN_HASH_CHECKING_B8_C1_C5_20261202.md`, which is not in the repository.

Drafted by s603a, checked by s622a, corrected by s629a and s636a, 2026-12-23. Nothing in this request measures hit rate.

## Request

- **Review class: BEFORE COMMIT.** This is WATCHER code (RF:4596, RF:4686).
- **Base commit for the review:** `aafa0c09e7b9eacc56762ff55225ef9f1540bbb7` (main).
- **Base of the package:** `7e990950e4a9f9ef7ccd8c3ee112d909b0dc1a03`. `git apply --check` of `package_s574a.diff` on `aafa0c0`: rc 0.
- **What moved on main since the package's base** (`git diff --name-only 7e99095 aafa0c0`, against the nine paths): one file,
  `agents/watcher_applied_types.py`. B149 + B150 added two Step 5 lines there (`:129-130` on main); the package adds three Step 2 lines
  at `:114-116`. `utils/step2_config.py`, which the package calls, changed only in `iter_rows` (`:934`). `load_pinned` (`:330`),
  `sha256_file` (`:110`) and `pin_path_for` (`:118`) are not touched. B166 (`aafa0c0`) changed Step 1 files, tests and documents, and none of the
  nine paths. WATCHER imports two names from one of its files, `window_optimizer.py` (`agents/watcher_agent.py:884`); B166 did not touch either.
- **Where the work is:** `/home/michael/tfm_worktrees/b35-beta-r1-20261223` on VM101, HEAD `aafa0c09e7b9eacc56762ff55225ef9f1540bbb7` (main), no remote, with the
  final package applied and not committed.
  **Records, read-only:** `docs/drafts/b35_beta_r1_20261223/` in that clone. Record paths below are relative to it.
- **Boundary:** write nothing in that clone or in main except your review file. Run anything under `/tmp`. All fixtures are synthetic. Do not
  open a real dataset, pointer or draw file. Thirteen tests need a clone with full history (F2).

| File | Lines added / removed | sha256 on `aafa0c0` | sha256 with the package |
|---|---|---|---|
| `agent_manifests/scorer_meta.json` | 9 / 1 | `bf75bb02dc506d9e52681c59f41cec2664b9b9afaec8101f98107e8d07ebacab` | `c7ec23a03a9448be76d537b1917a67ed3fef1bc2dec1aade679b75410d43ef5e` |
| `agents/watcher_agent.py` | 26 / 0 | `b4694b6d2f1851e85dd1db2db44822f9b188316c9945ce93fc26076309040fe0` | `fa4e92573137b0e2174efe738562457cca27b9a2e9f2bc1a245dfdd52e2edcbf` |
| `agents/watcher_step2_pin.py` | new, 78 | none | `256d39ca4f4cec1bb390359398c22a01cfc7799f5adca4b7c296e837525aa099` |
| `agents/watcher_applied_record.py` | 8 / 0 | `468ab04b3c0ad9130821570207089022fad0f9cd25a785b15233970e0e09f899` | `847e062f2114c8a3e405e65669a2d5e7cde45149f0db6574a68768c2aef7b5fe` |
| `agents/watcher_applied_types.py` | 3 / 0 | `1add95c559d4c44ed6b817c9736c9540eaf132368c728ad8cae84e507ec4ca7f` | `cd4939475ee380a3d1de98e499b12807214a73407babf8ea61f8f391c6e88517` |
| `run_scorer_meta_optimizer.sh` | 18 / 0 | `514ddfb447d0488aba18feb11eb4ab9b8f05e6c67e41dd39d83056e0d6b3d241` | `f4dacc8204a9b705d4ab7969031bab48561ef850829cb6bae1397a4ed172e30d` |
| `tests/test_why_report_flags.py` | 56 / 3 | `e02bb9ee27fc809bdcba663a663dc3a97d9e4c1528951d2d1189d08dee45b517` | `d279eec124914fdcb6021178f1d0846a3f196660591a3d237231da459e0ba27f` |
| `tests/test_b35_step2_pin_default.py` | new, 468 | none | `79da2f31816679dc125f8a1a9eee56a06aac4d30d9ff89d27ae6abda64a52fb4` |
| `tests/test_b35_attack_s566a.py` | new, 333 | none | `ecd0a3324b5e363e268862f802410a0dfe8b8842e803c25733068fffb8a11e37` |

s636a computed both hash columns, the last one from the files after applying the package on `aafa0c0`. All hashes are the same as on `eb11b1b`, where s622a computed the last column.

## What the package does

WATCHER's Step 2 command at the defaults becomes `bash run_scorer_meta_optimizer.sh 100 --step2-config-mode pin`. Today it is
`bash run_scorer_meta_optimizer.sh 100`, and the launcher's own default is `off`. In `pin` mode the launcher also writes
`optimal_scorer_config.pin.json`. The flag and the writer were already on main. `step2_apply` stays off, so Steps 3 and 5 do not use the
Step 2 settings.

All line numbers are after `package_s574a.diff`.

- **`agent_manifests/scorer_meta.json`:** default `"step2_config_pin": true` (`:127`). New field `bool_flag_args` with the two tokens, and
  a note (`:144-150`).
- **`agents/watcher_agent.py`:** three hunks, 26 added lines, none removed.
  - `:3045-3047`: a `bool_flag_args` key whose value is exactly `True` adds its tokens to the command.
  - `:3139-3154`: before dispatch, Step 2 is refused unless the command carries the pin. If the check raises or its module does not
    import, Step 2 is refused too (`:3145-3147`). The old pin's sha256 is taken here.
  - `:3180-3186`: after exit 0, the step fails if the new config and its pin do not match.
- **`agents/watcher_step2_pin.py`** (new): `argv_carries_pin` (`:34-47`), `snapshot` (`:58-61`), `pair_error` (`:64-78`). It uses
  `load_pinned` and `sha256_file` from `utils/step2_config.py` and has no hash routine of its own.
- **`agents/watcher_applied_record.py`:** the refusal's name in `BLOCK_REASONS` (`:92`). The applied-values record resolves a
  `bool_flag_args` key against the built command (`:598-604`).
- **`agents/watcher_applied_types.py`:** the setting's type, a strict bool (`:114-116`).
- **`run_scorer_meta_optimizer.sh`:** a missing value, two modes that disagree, and a misspelt mode flag exit 2 (`:41-44`, `:61-77`).
- **`tests/test_why_report_flags.py`:** the 26 WATCHER lines are registered word for word (`B35_PLUS`, `_b35_undo`, `:550-595`), with
  their use in `test_argv_builders_unchanged`. The anchor `BASE_REV` (`:45`) did not move.
- **`tests/test_b35_step2_pin_default.py`** (new) and **`tests/test_b35_attack_s566a.py`** (new): the package's tests and the shipped attack tests.

**Landing.** The owner lands `agents/watcher_agent.py` and `agent_manifests/scorer_meta.json` by hand (`scripts/owner_land.py:86-87`). The other
files go through the script. `agents/watcher_step2_pin.py` lands with or before `agents/watcher_agent.py`. If WATCHER lands without the module or
without the manifest, Step 2 is refused. If the manifest lands without WATCHER's hunks, Step 2 runs off as today.

**Rounds.** The re-check was by Codex (cx-b35), checked by s554a. Every other agent was a Claude agent. Build: s564a. Attack: s566a. Fix round 1: s569a, G1 only.
Attack: s571a. Fix round 2: s574a, tests only. Neither attack agent wrote the package. s622a, which wrote none of it, checked round 2 and reports that it holds.
Round 2's change is one file, `tests/test_b35_step2_pin_default.py:180-210` (`r2_only.diff`). All eight other files have the same hunks in
`package_s569a.diff`, which s571a attacked, and in `package_s574a.diff` (compared by s603a).

## The six ruled points

Tests are in `tests/test_b35_step2_pin_default.py` unless named. Points 3, 4 and 6 are the ones the owner's ruling calls WATCHER code (RF:4686).

| Ruled (RF:4680-4685) | Where | Tests that pin it |
|---|---|---|
| 1. "A now, with C plus Step 6 `scored` as the route." The pin lands; apply turns on through the walk-forward gate's first case | manifest `:127`, `:144-150`; `agents/watcher_agent.py:3045-3047`. Nothing turns apply on | `test_p1_*` (5 cases); `test_keep_other_manifests_have_no_bool_flag_args_and_apply_off`; `test_keep_step3_argv_as_base`; s566a file: `test_a1_other_steps_argv_byte_identical[3..6]`, `test_a1_step2_argv_differs_only_by_pin_tokens` |
| 2. "Leave reuse of an old Step 2 output to the H2 answer of 12-02." | Nothing built | `test_p2_step2_freshness_unchanged` (5), `test_p2_fresh_output_still_skips_without_a_pin` |
| 3. "Strict yes/no value; a usage error on conflicting flags." | `agents/watcher_agent.py:3046` (`is True`); `run_scorer_meta_optimizer.sh:61-77` | `test_p3_shell_usage_errors` (13), `test_p3_shell_accepts` (7); `test_p4_refused_before_dispatch[str_true, str_false, int_one, manifest_str]` |
| 4. "Refuse when the pin flag is missing from the built command." | `agents/watcher_agent.py:3139-3154`; `agents/watcher_step2_pin.py:34-47` | `test_p4_refused_before_dispatch` (9), `test_p4_argv_check` (7), `test_failclosed_check_raises` (2), `test_failclosed_module_missing`; s566a file: `test_a4_*` |
| 5. "Record the setting's type now; register it with B34." | `agents/watcher_applied_types.py:114-116`; no ParameterSpec added | `test_p5_type_recorded_strict_bool_and_no_registry_spec`, `test_p5_applied_record_sees_the_route` (3); `tests/test_watcher_applied_record.py::test_registry_covers_manifest_defaults` |
| 6. "WATCHER checks that the new config and pin match, this one file only." | `agents/watcher_agent.py:3180-3186`; `agents/watcher_step2_pin.py:58-78` | `test_p6_*` (9 cases); s566a file: `test_a6_*` |

The refusal's `blocked_by` is `step2_pin_not_routed`. Its error starts `STEP2_PIN_NOT_ROUTED`. A pair failure's error starts `STEP2_PIN_PAIR_UNCHECKED`.

## Findings of the two attacks

s566a reported no BREAK. s571a reported G1 HOLDS, one test gap (F1) and two more findings.

| Finding | Status |
|---|---|
| s566a G1: the refusal was recorded as `blocked:other` | **Fixed**, round 1: `agents/watcher_applied_record.py:92`. `test_r1_block_reason_recorded_by_name` (19 cases); s566a file: `test_gap_a4_applied_record_names_the_refusal_like_step1` |
| s566a G2: B119 and B35 edit the same hunk of `tests/test_why_report_flags.py` | **Open, landing order.** Whichever lands second refits one hunk |
| s566a N1: the misspelling refusal goes past the words of point 3 | **Kept** by the owner (RF:4840) |
| s566a N2: `--Step2-Config-Mode`, `-step2-config-mode` and bare `--step2` are still dropped silently, as before | **Limit 10** |
| s566a N3: a very large old pin is hashed in full before dispatch (time only) | **Limit 10** |
| s566a N4: the refusal text does not name an explicit `false` as the cause | **Limit 10** |
| s566a L1: Step 1's argv was not driven through `run_step` (reasoning only) | **Limit 11** |
| s566a L2: a concurrent Step 2's matching pair is accepted; the pin is not tied to this run's study | **Limit 6** |
| s566a L3: `tests/test_step1_search_record_stage1.py` INCOMPLETE on the Kamrui | **Limit 3** |
| s571a F1: no shipped test reached the fail-closed branch; the mutant `R_check_raises_means_ok` survived | **Fixed**, round 2, tests only: `test_failclosed_check_raises[argv_carries_pin, snapshot]`, `test_failclosed_module_missing`. Checked by s622a, see "Rounds" |
| s571a F2: 13 shipped tests are pinned to commit `ffdec6d` | **Limit 1** (RF:4970) |
| s571a F3: sentences in the READYs wrong or stale | **Fixed** in `READY_B35.md`, "Corrected sentences" (documents only) |

## What waits on what

- **The walk-forward gate's first case that turns `step2_apply` on** (proposed row B203). Today `apply` is `"off"` in `configs/walk_forward_gate.json`,
  whose allowlist holds `step2_apply` and `step2_config`. The Step 3 and Step 5 manifests hold `step2_apply: null`
  (`agent_manifests/full_scoring.json:128`, `agent_manifests/reinforcement.json:199`). It comes after B35.
- **Step 6 reading `scored` on WATCHER's route** (proposed row B204). Today `survivor_source` is null (`agent_manifests/prediction.json:189`) and
  the default is `intersection` (`prediction_generator.py:209`).
- **B161's sealed write-back.** The owner's words: "on WATCHER's default route (Step 2 off) nothing is written back until B35's pin default lands"
  (RF:4573), and "B161's sealed write-back waits on both" of the two items above (RF:4686). So B35 alone does not start it.
- **B34** registers the setting (point 5).
- **B35 waits on** this review, the landing proof and the owner's hand landing. It also shares one test hunk with B119 (G2).

Rows B203 and B204 are the reports' numbers (`todo_rows_B35.txt`). **The master list at `aafa0c0` has no row B202, B203 or B204.** Another package
(B137) also proposes B202, so the numbers may change.

## Stated limits

1. **F2.** 13 tests read commit `ffdec6d` from git: six in `tests/test_b35_attack_s566a.py`, seven in `tests/test_b35_step2_pin_default.py`. In a shallow
   clone or an archive they fail with exit 128; they do not skip. The landing proof runs them in a full clone. A later package that changes a Step 2 to 6
   argv on purpose must update them.
2. **`tests/test_step2_launcher_c1.py` is INCOMPLETE off VM101.** It needs `/home/michael/skipsw_run_thr3030` (`:73`). It is not counted as a pass. It runs on VM101 in
   the landing proof, and so do the c1 and c2 gates of `tests/test_item4_step2_reach.py`.
3. `tests/test_step1_search_record_stage1.py` is INCOMPLETE on the Kamrui: 41 of its 46 checks fail there with and without the package, because the host has no dataset
   pointer (s566a, on `ffdec6d`). Its Step 2 case is among them. B166 has since added 23 lines to that file's test harness; it has not been run again with the package.
4. **B119.** This request claims no result for B119 against the two argv test groups. The owner's 5:58 PM ruling has B119's proof run them (RF:4931).
   s571a's report says the tests passed with a B119 draft on `7e99095`, leaving out B119's change to `tests/test_why_report_flags.py`. The records hold no log of that run,
   so nothing here rests on it. Nothing has been measured on `eb11b1b` or `aafa0c0`.
5. B203 and B204 will turn `test_keep_other_manifests_have_no_bool_flag_args_and_apply_off` red on purpose and must update it. It asserts the gate's `apply` off and three
   manifests byte-identical to `ffdec6d`.
6. The pair check does not compare the pin's survivor NPZ with the current file. A concurrent Step 2's matching pair is accepted.
7. After a pair failure, a config the run wrote stays on disk. WATCHER stops with a halt file. Freshness compares file times only
   (`agents/watcher_agent.py:1377-1408`), so if that config is newer than Step 2's three inputs, the next unforced WATCHER run after the halt is cleared skips Step 2 as fresh and
   reports success (`:2668-2675`). WATCHER's own alert suggests such a restart (`:2289-2290`). By reading; no test drives the two runs in a row, but
   `test_p2_fresh_output_still_skips_without_a_pin` shows the skip itself. Reuse is left to H2 (point 2).
8. "The launcher declares the flag" is a text search for `--step2-config-mode)` in the script. A comment with that text would pass.
9. A refusal with every value at its default writes no applied-values row, as for Step 1. Rows already written as `blocked:other` keep that name.
10. N2, N3 and N4 of s566a stand as in the table above.
11. Step 1's argv was not driven through `run_step`. Its manifest is `named` style, so it does not reach the new route.
12. An explicit `step2_config_pin: false` through WATCHER is refused (RF:4863). s566a traced the result: a halt file, an alert and exit 1.
13. A loop workspace cloned before the landing has the old manifest. Its Step 2 is refused.
14. `chapter_13_triggers.py --execute` (`:734`, `:750`) runs Step 2 outside WATCHER with no pin. This was already recorded (`docs/CHAPTER_3_ALIGNMENT_AUDIT.md` §9.5, `:828-846`, names
    the Step 2 script and says a person must start it). Its default steps are 3, 5 and 6 (`chapter_13_triggers.py:989`), so Step 2 runs there only if asked for.
15. `agents/step_runner/command_builder.py` does not know `bool_flag_args`. The reports found nothing that runs Step 2 through it.
16. The setting is not a registered switch until B34.
17. Gate 22 is red on the three new files while they are untracked.
18. No suite has run on `aafa0c0` plus the package. On `eb11b1b` plus the package only `tests/test_b35_step2_pin_default.py` has run (s622a). Everything ran on CPU with synthetic fixtures. No real Step 2 run was made.
19. The four `test_f9_*` tests have not run on the final package. They passed on the round 0 package (s564a, s566a). The landing proof
    runs them.
20. Three test comments are out of date and are left alone so that the reviewed bytes stay the same: `tests/test_b35_step2_pin_default.py:137` ("the owner decides";
    he ruled at 5:27 PM), and `tests/test_b35_attack_s566a.py:3-6` and `:160` (old run path; "expected red", now green).

## Evidence

Counts are as the reports give them. s603a ran no suite.

| What | Result | Source |
|---|---|---|
| `tests/test_b35_step2_pin_default.py`, `7e99095` + final package | 87 passed | s574a, `worktree_pin_default.txt` |
| same file, `eb11b1b` + final package | 87 passed | s622a, `suite_pin_default_eb11b1b.txt` |
| `tests/test_b35_attack_s566a.py`, `7e99095` + final package | 28 passed | s574a, `worktree_s566a.txt` |
| Mutant `R_check_raises_means_ok` (`agents/watcher_agent.py:3147`), final tests | 3 failed, 84 passed; restored: 87 passed | s574a, `red_mutant_wholefile.txt`, `green_restored_wholefile.txt` |
| Round 0 tests without the package (`ffdec6d`) | 41 failed, 24 passed; with it 65 passed | s564a |

s571a, on `7e99095` + `package_s569a.diff` (`suites_new_summary.txt`). The non-test files are the same as in the final package:

| Suite | Result |
|---|---|
| `tests/test_watcher_applied_record.py` | 44 passed |
| `tests/test_why_report_flags.py` | 32 passed |
| `tests/test_watcher_b143_b144.py` | 61 passed |
| `tests/test_step2_b17_results_tree.py -k "not f9"` | 12 passed, 4 deselected |
| `tests/test_registry_repair.py`; `tests/test_registry_diaglevel.py` | 5 passed; 3 passed |
| `tests/test_walk_forward_gate_apply.py` | 78 passed |
| `tests/test_item4_step2_reach.py --skip-c1c2` | 77 of 78, rc 1: `G1.step5_off_log_identical`, the same red without the package |
| `tests/test_b183_ledger_header.py`; `tests/test_b183_reader_survey.py` | 18 passed; 11 passed, 3 xfailed |

- **Mutants, each set on its own round's tree:** s564a 13 of 13 killed. s566a 5 of 5. s569a 1 of 1. s571a 16 of 17; the survivor is the one in the
  table above, which the round 2 tests now kill.
- **Argv:** Steps 3, 4, 5 and 6 give byte-identical commands with and without the package. s566a set two things the same way on both sides: the
  dataset-authority key list was emptied, and Step 5's two binding values that hold the dispatch time were masked.
- **Launcher callers:** s566a ran 19 argument sets of real callers through the old and new parsers. All 19 parse the same.
- **Landing proof:** `PROOF_LIST_B35.md` has 88 entries, made on `7e99095`. Not run. It must be brought up to `aafa0c0`. Three test files there name a
  changed path and are not on the list: `tests/test_b150_nn_nan_fill.py` and `tests/test_b150_r2c_s481a.py` (`agents/watcher_applied_types.py`), and B166's
  `tests/test_step1_b123_d4_s409a_lock.py` (`agents/watcher_agent.py`). Two B166 helper files also import WATCHER: `tests/b123_d4_lock_probe.py` and `tests/attack_s418a/s418a_writes.py`.

## Records and hashes

All 49 input files passed the lead's sum list, and each folder passed its own `SHA256SUMS`. s603a computed these again:

| Record | sha256 |
|---|---|
| `fix2/package_s574a.diff` (**read this one**) | `a920d1fea216663027287327d83d258158086e85a5c46e717f4ad0bcb53e32c6` |
| `fix2/r2_only.diff` | `cf550623fd09e47346117bb2acafe3d54b7c225ab9daa1f0b89a8647741fdf2e` |
| `fix2/READY_B35.md` | `7405e16a08c63e262b6af84dff7ba459d7df428a37ba26dfae0d8d14332afd4d` |
| `fix2/PROOF_LIST_B35.md` | `0074c95778f18087eb38fe4b5aede811e45f379534287fe408248599d06eb925` |
| `fix2/todo_rows_B35.txt` | `e6d7b2e830e2449ea5ef349e2cdd0d13bfc34369d7a7252103313a11264bfda1` |
| `fix2/red_mutant_failclosed.txt` | `b8283e8e000669824f3a87b88ece8365e873fdcbc8a3b8ef3121e088670844df` |
| `fix2/red_mutant_wholefile.txt` | `d03e52d9af525302c98f42f0400d8a24b883b3e14ccf8ce43ae08ced1ed7827a` |
| `fix2/green_restored_failclosed.txt` | `c3a28819f053c64056f74485f037a1a0649af78e337766ea4e7d95d4110a336c` |
| `fix2/green_restored_wholefile.txt` | `09b80a19cddebad7337002c24d20d01d9346b6db2e17c24be05148ec065c39c6` |
| `fix2/worktree_pin_default.txt` | `414906f453c75cab2a55beebcfdb7be591faac1f0b32e41740a1468940006466` |
| `fix2/worktree_s566a.txt` | `91fda0ea9293989fd5a4b7427cbb2df198d7cec67460eba07e3456127889b16e` |
| `attack2/ATTACK_s571a.md` | `e85b5745f781aa864510b95137095bafcd3cf13f479e23a182a4eadd85c0406a` |
| `attack2/test_s571a_attack.py` | `8425ac04cc22149c7039419abd320751a87d2c041716d7e5049cb6e73fff0307` |
| `attack2/mutants_s571a.py` | `cb505b3e7cf501ded231f64a0dc222397914ee23c7f232f809d5d30c520d6441` |
| `attack2/mutants_result_json.txt` | `a076c503b82ee14e248f159583af2e123e34e935cee07bb1b0d674e87b386e48` |
| `attack2/mutants_stdout.txt` | `142db9354a0c88f3bc4ac1c442f014604fa09de79b1bed5f997fc363f4deeecb` |
| `attack2/own_tests_new.txt` | `b599aba3c26ead42a1e4f26f61575b7de33ad134f5ee0b95a38ee74f9ef5a81e` |
| `attack2/own_tests_on_survivor_mutant.txt` | `f471ee5612e1b376890f384a9a231f67afa013dc15f178e9387d6e7a06dc700e` |
| `attack2/suites_new_summary.txt` | `9f25f92a823f1b412237c63cf320ef338469cd3a24fb7c12f8b4fc30bb422d34` |
| `attack2/item4_base_summary.txt` | `694a6b1b5fbc789c75ae524b087414ac616ebb3ecb9d518037869336126b8413` |
| `attack2/run1.sh` | `86192df303320db7c8d375f1e51816ef00d1dce61c5c97dd2530009006d0901a` |
| `attack2/suites.sh` | `50d3282fc67ffab03c5e80165b5554cfcb718a15a71783c88fb61c36cae363c9` |
| `fix1/package_s569a.diff` | `80c294f4b34249ffb17122fdae182c50af2dfc772d3b1b38087b59cefba7281e` |
| `fix1/r1_only.diff` | `8a38dc0520ace61702ca7bd2781a77f9654333bf78fa6abc746765696b5617e2` |
| `fix1/READY_s569a.md` | `8de15719d69b7ed72183393dbb9541bc3b1c286e161104ef319d65a1616155bf` |
| `fix1/todo_rows.txt` | `b759f211e8abf138597793c4a57928ad4099d5d0a71cb5598e0cc2b92eeec4cb` |
| `attack1/ATTACK_s566a.md` | `3dac5cc485b4928ad613c6d3b662d696dd9bc418c95cdb7625c2434f66b44fe5` |
| `attack1/test_s566a_attack.py` | `055e167189f820eb68275a226a31ca853290d0aa75188e713955a2a88b902108` |
| `attack1/mutants_s566a.py` | `cea920bcc71d061728d8d2bac73a474abc9616a4c4a11d779e659c02d32a6d53` |
| `attack1/mutants_s566a_result.log` | `3925c6140f7ab2c770806d31b0819e9b60311a4a27525a53c30dbe1e1b2a7446` |
| `attack1/parser_cut_s566a.sh` | `d54adfebee0b7cd683551904760162738cacefb7581a34c7f10803133dd20740` |
| `build/package_s564a.diff` | `c70bd9490067630109fc5d3b7119baef8ed6a8e5fb814830e2329a04d9bd4cc3` |
| `build/READY_s564a.md` | `705875bcaa1fea0a6790b6f033facb2ec6a7d2a42b513dba30ecb93a34522f9b` |
| `build/todo_rows.txt` | `a8e3fcd280edc41efdac44689f1212edb9de5a0c7d98e17414919c0e787caa92` |
| `mapcheck/CHECK_b35_b8p1.md` | `9e861df3be2a113b345945cce3591f6cb861700a543f2e1c64de945f1f9aacba` |
| `mapcheck/OWNER_POINTS_checked.md` | `a07b1276f9041b239af0bdd7eaf78a9e8e85c564266a7053316a5d52e810ed9c` |
| `map/RECHECK_b35_b8p1.md` | `e6bf2ed634608c1bb21eb120f4a9876acffd854f61e3b9f5c5ae22054868c1cf` |
| `map/BRIEF_b35_b8p1.md` | `93433f41c1d8937a7e4c0b30a4052cb621a2bfe56b1d2847704b3a597631f6de` |
| `map/OWNER_POINTS.md` | `303862cec3d640fb5618346f459c28930a0933a7dcf2695b38dab4ce1d46a01b` |
| `map/ROW_b35_b8p1.txt` | `dbfc78cdf24004ff3acb1ffa2ad93b7381c67ef9cab59ff41ae1a6ab45788454` |
| `map/B35_B8P1.patch` | `de1e8d4166be1b958d4a7d65a865813754fd8ea1b027877d265ba192e70a550b` |
| `s622a/VERDICT_s622a.md` (added after the draft, not one of the 49) | `3bfba02812ac1afc9bd6f0af880de309ee1a20fb897cf8b7919deca16e813c9e` |
| `s622a/suite_pin_default_eb11b1b.txt` (added after the draft, not one of the 49) | `ed596b825c1c930e6caeba88bffcb1ab2a07bfba583086dbe768b66fc46b0f53` |

`READY_B35.md` replaces `READY_s564a.md` and `READY_s569a.md`. Where this request and `READY_B35.md` differ, this request is right: READY's hashes for
`agents/watcher_applied_types.py` are from before `eb11b1b`; its B119 result has no log in the records; its limit 12 is true of the final package only
(round 0 ran f9, c2 and, incomplete, c1 and stage1); its "17 of 17 mutants" adds two rounds.

## Questions

Allowed answers per question: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. The refusal (point 4).** `agents/watcher_agent.py:3139-3154`, `agents/watcher_step2_pin.py:34-47`. Is there a path by which WATCHER dispatches Step 2 without
`--step2-config-mode pin`? Is there a normal Step 2 command that this check refuses by mistake?

**Q2. The launcher check.** Is the text search for `--step2-config-mode)` (`agents/watcher_step2_pin.py:47`) enough evidence that the launcher takes the flag?

**Q3. The pair check (point 6).** `agents/watcher_step2_pin.py:58-78`, `agents/watcher_agent.py:3180-3186`. A pair passes if `load_pinned` accepts it with
`compare_current_space=False` and the pin's sha256 differs from the one before dispatch. Can a launcher run that exits 0 without writing its own pair still pass, apart from the
concurrent run of limit 6? Can a good run fail?

**Q4. After a pair failure (limit 7).** The config stays on disk. After the halt is cleared, the next unforced WATCHER run can skip Step 2 as fresh. With `step2_apply` off, does any reader on
WATCHER's route then give a wrong result?

**Q5. The route (points 1 and 3).** `agents/watcher_agent.py:3045-3047`, `agent_manifests/scorer_meta.json:127`, `:144-150`. Does the new field change the command of any step other
than Step 2? Is there a caller value other than exactly `True` that adds the tokens?

**Q6. The launcher's parser (point 3).** `run_scorer_meta_optimizer.sh:60-77`. Is there a caller in the repository that passes an argument the new patterns refuse?
Keeping the misspelling refusal is ruled and is not asked.

**Q7. The record (G1, point 5).** `agents/watcher_applied_record.py:92`, `:598-604`; `agents/watcher_applied_types.py:114-116`. Does any reader of the record treat the new name, or the new
dispositions of a `bool_flag_args` key, wrongly?

**Q8. The fail-closed tests.** `tests/test_b35_step2_pin_default.py:180-210`. Do the three cases reach the `except` at `agents/watcher_agent.py:3145-3147`, and do
they fail for that reason when it is broken?

**Q9. Main moved.** B149 + B150 changed `agents/watcher_applied_types.py` and `iter_rows` in `utils/step2_config.py` after the package was built, and B166 changed Step 1. Does any
of these changes affect anything in this package?

## Not asked

The owner's rulings: the six points, N1 kept, an explicit off refused, F2 as a stated limit and its tests shipped as they are. Rows B203, B204, B161 and B34 are not built here.
Nothing here measures hit rate. Beta's review is independent and not binding; the owner decides.
