# X-M1-ITEM17 R1: Alpha review request. CODE review before commit: the release question, and the loop names no unreleased version

## Prior record

**Searches run** (s779a, 2026-12-24, in a worktree at `d563a51`). `/bin/grep -rlE -- "<term>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` includes the requests). Counts are files.

| Term | Files | Opened for this request |
|---|---|---|
| `M1 item 17\|M1-ITEM17\|ITEM17` | 0 | |
| `release_status` | 0 | |
| `l058a\|l068a\|l072a\|l077a\|l079a` | 0 | |
| `_reconcile_release_record` | 0 | |
| `DATASET_UNREADABLE` | 0 | |
| `B140` | 6 | row B140 of `docs/TODO_CONSOLIDATED.md` |
| `pending_root` | 2 | row B222; `docs/exchange/from_beta/X-M1-ITEM5_R1_BETA_REVIEW.md` (found, line not reopened) |
| `name_for_output\|staged_label` | 6 | row B201 |
| `EXEC CMD` | 7 | the matching line of each: Chapters 6, 7 and 12 records, `docs/LEADS.md:389-395`, two older requests. None is about a version name |
| `watcher_loop` | 50 | none beyond the rows above |

Also: no file name under `docs/exchange/` holds `ITEM17`, so this is a new thread. `git log 231006a..d563a51 --` the five files of the package: no commit. The same range on `scripts/stage_release.py`: one, `36c0a3b` (item 6's first part, row B226).

**What already records the subject.** Rows are named; their line numbers move with every landing that edits the to-do list (lines at `d563a51` in brackets).

| Where | What |
|---|---|
| `docs/TODO_CONSOLIDATED.md` row B140 (`:441`) | The two refusals of `agents/watcher_loop.py` name a version, its sha256 and its path; "it must land before the loop's real mode" (owner, 2026-12-11 09:52, quoted there) |
| row B222 (`:517`) | M1 item 5 landed `check_released`. Its stated limit: a closed `bootstrap`, `pending_root`, `root` or `withdrawn` line stops every read; "the brief of M1 items 16 and 17 closes it before the first caller" |
| row B201 (`:502`) | The label function `utils/staged_label.py` (`name_for_output`), which this package calls |
| row B226 (`:525`) | M1 item 6, first part, landed `36c0a3b`: the read-only status in `scripts/stage_release.py`; real writes stay refused |
| row C25 (`:557`) | REV9 is not on main; its sha256 |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:65` | "Advance real-mode integration (16/17)" |
| REV9 (not in the repository; see Files), §5.2 rules 2 and 2b (`:1180-1189`), `:1251-1252`, §5.8.1 (`:2056`), §9.4 (`:2569`, root lines `:2602-2624`) | The design this package follows. s779a did not reread REV9; these places are the records' |

**Labels.**

| Item | Label |
|---|---|
| The two refusals print the label while the version is unreleased | ALREADY RECORDED (B140; REV9 §5.8.1) |
| The record reader no longer stops every read on the four line kinds | ALREADY RECORDED (B222's limit); this package closes it |
| `release_status` | ALREADY RECORDED (the builder's brief, "Interface 1"); NEW to you |
| The field names chosen here (READY Table 1) | NEW (READY_l077a:106-122) |
| A `bootstrap` line copied by main's repair step is read as the plain line | ALREADY RECORDED (the advisor, 2026-12-24 11:03 AM, quoted in l077a's order: a repaired `bootstrap` line must stop no read); NEW to you |
| The new refusal `DATASET_UNREADABLE`; digests looked for from 5 digits on | NEW (READY_l077a:26-27) |
| READY limits 1 to 17 | 1 ALREADY RECORDED (item 5's); 2 to 17 NEW to you |
| Attack findings G1 to G8, N1 to N5 (l068a) and D1 to D8 (l079a) | NEW to you; the lead's positions below |
| Anything that changes a ruling | none |

**Not searched:** the owner's ruling files under `logs/`, the hosts, SER8 archives, the private repository, project files not in the repository, `docs/drafts/` as a whole, the briefs of l058a, l072a and l077a, and the attacks' `out/` and `probes/` folders (none among s779a's inputs). REV9 was not opened by s779a.

## Request

- **Review class: BEFORE COMMIT.** The package changes what the loop prints and adds the release question that item 16 will build on; the loop is on the launch path of runs that count once real mode exists.
- **Base commit:** `4128f4ff68dca2a3605b6c1185b99bd9288fb284`, main when this was written (2026-12-24). Every "the base" below means this commit.
- **Built on `231006a`** by l058a, fixed on `36c0a3b` by l072a and on `1965846` by l077a. None of the five files changed from `231006a` to the base. s779a: `git apply --check` passes on a whole `git archive` tree of `d563a51`, and the five files the package makes are byte-equal to READY_l077a:34-40. The clone script checks the five "before" digests again on whatever base it is given.
- **Review clone:** `~/tfm_worktrees/i17-beta-r1-s779a-20261224` on VM101, made by `mk_i17_beta_r1.sh --base <the base>`. HEAD is the base, no remote, the package applied and not committed.
- **Records in that clone:** `docs/drafts/m1_item17_beta_r1_20261224/`, with `i17/` (package, the delta of the last piece, READY), `attack/` (both attacks and READY_l072a) and `governing/` (REV9). Every record path below starts there.
- **Boundary:** write nothing except your review file. Run anything under a temporary directory. Synthetic data only.
- **Who did what:** built by l058a. One fix round, in two pieces: l072a, and l077a, whose piece is the advisor's ruling of 2026-12-24 11:03 AM: a repaired `bootstrap` line must stop no read. Attacked by l068a (on the build) and l079a (on the fix round), jobs that wrote none of it. This request is by s779a, which ran no test and no program of the repository.

Nothing here measures hit rate. It keeps unreleased draws from being named in what the loop prints.

## What it is

**`utils/dataset_release.py`.** A new function `release_status(sha256, *, root)` answers `released`, `not_released` or `unknown`, with a reason: `CURRENT_POINTER`, `RELEASE_RECORD` (released); `WITHDRAWN`, `PENDING_ROOT`, `NOT_RELEASED` (not released); `POINTER_UNREADABLE`, `RELEASE_RECORD_UNREADABLE`, `BAD_ARGUMENT` (unknown). It opens only `daily3_current.json` and `predictions/release_record.jsonl` under `root`, never a version file (`:578-598`). The record reader reads the four line kinds instead of stopping on them (`:445-562`); a `bootstrap` line with `phase: released`, the copy main's repair step makes, is read as the plain line (`:544-552`). `check_released` and `release_status` decide through one function, `_status_in_record` (`:565-575`, called at `:598` and `:758`). An odd path object gives `BAD_ARGUMENT` (`:213-219`).

**`agents/watcher_loop.py`.** Outside replay, the two refusals of B140 (`SNAPSHOT_CHANGED` `:1367`, `STREAM_OUTSIDE_WORKSPACE` `:1644`) show the label `staged-<time stamp>Z` unless the version is released. A new refusal `DATASET_UNREADABLE` (`:1646-1655`) replaces the bare error of `load_rows` outside replay. Every printed line passes one last check, `shown_text` (`:583-604`), which turns any version name not found released into its label and any run of 5 or more hex digits shared with a withheld digest into `VERSION_NAME_WITHHELD` (`:527-534`). A replay workspace returns before any of this (`:549`, `:567`, `:574`, `:588`, `:612`, `:1649`) and asks nothing about release.

**What is not built.** No program writes the four line kinds yet (`utils/dataset_release.py:21-23`); their form is set by the reader (READY Table 1), and the writer must follow it. No caller of `release_status` outside the loop. **The loop still refuses every mode but replay** (`agents/watcher_loop.py:285-286`); item 16 changes that.

**Owner and advisor rulings, as the records quote them:** row B140, owner 2026-12-11 09:52: "REV9 note 1: agreed, including loop_snapshot. The watcher_loop message change is its own small package; it must land before the loop's real mode, no sooner needed." The advisor, 2026-12-24 11:03 AM, as quoted in l077a's order: a repaired `bootstrap` line must stop no read. No ruling settles the field-name choices of Table 1 ("chosen here").

## Files

Hashes and line counts after the package, on the base (s779a, `git apply` in a `git archive` tree). They equal READY_l077a:34-40.

| File | +/- | Lines | sha256 before | sha256 after |
|---|---|---|---|---|
| `agents/watcher_loop.py` | 133/6 | 2338 | `47984dd5a59d8248ebb767e346f692a324967d5dc22901f3f115fda00dc9cb3f` | `e11f06139e47cb3db40f80e99addbb60bc7c2516c0e9a1144ecb3d6c551959c1` |
| `utils/dataset_release.py` | 156/31 | 796 | `0bdba7f79c7f71c4ebbed56cd8295013e401efd388b2fe0fc21e855208668152` | `cf8c536b554308657e4288141be623280d0f49faf48437ee54857d5fa8f42922` |
| `tests/test_dataset_release.py` | 151/0 | 1721 | `889f6f6032558c29d8f9aa539dbdf99a62ee93683d465056566d8ef30aeb8d06` | `9e5bea50d37d6bcf3087f632393cec72f12b004d921091d58e4f44b459cd943a` |
| `tests/test_release_status.py` (new) | 253/0 | 253 | new | `30d79176837c129986da20092ce5c4a40484ef6ffc2856ec5c0edf8b8d3f28e2` |
| `tests/test_b140_loop_staged_name.py` (new) | 710/0 | 710 | new | `6bd892dd269f6cd70db139f6155267b3facd7a6cc3099bb122db16c88c8bf1ea` |

| Record | sha256 |
|---|---|
| `i17/package_l077a.diff` (what you review) | `eaf3e2682b5625265ed3e1891aba2a1719ad4e379b06e953eaa49d8ebc9c8d69` |
| `i17/delta_since_l072a.diff` (the last piece alone) | `97d112b88cbe8d2383c75c367f5596a23a0340fbda2fdde78701a89bcb3f9b86` |
| `i17/READY_l077a.md` | `b3d2e2bd249a813c55bcb34d54fcc8640b1e7486f27a39b8d853cbc881aeddc6` |
| `i17/SHA256SUMS` | `d972b282f3d3bcad8dce83860e533dcb42b070919657967166a634d65c7000bb` |
| `attack/ATTACK_l068a.md` | `6ef95de5f9ebe8be4578e9ece3738c8a3e45711efe76553f250f5da3cc6b4ff8` |
| `attack/ATTACK_l079a.md` | `4ef674483d165a69f5408e439aefd09f80d114203200b48a3212c95c9389fda9` |
| `attack/READY_l072a.md` | `abed2bfc60a32b57d38e276a96616c6ec3e7105fb7b8573fb5589828ac0afa95` |
| `attack/SHA256SUMS` | `8952ef5d2b4a25c2356a796b46cb1eec0ad0a49af92c935bb4b71f6550e6006a` |
| `governing/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV9.md` (REV9; not on main; the hash row C25 names) | `d249f7ed897e326c630fb77f87d9a0b549b611bc498350b82ae8a4bdf775a39a` |

The attacks' `out/` and `probes/` folders are not among the records. Where a finding below names `out/...`, that is the attacker's evidence as it names it.

**Where to look:** in `utils/dataset_release.py`, the module's limits `:21-29`, the record reader `:445-562` (the repaired `bootstrap` line `:544-552`), the decision `:565-575`, `release_status` `:578-598`, `check_released` `:659`, its use of the decision `:757-769` and the role step `:771`. In `agents/watcher_loop.py`, the message helpers `:521-623`, `self.out` `:1266`, `CHILD_UNKNOWN` `:785-806`, the two B140 refusals `:1367`, `:1644`, `DATASET_UNREADABLE` `:1646-1655`, the one `print` `:2337`, the mode refusal `:285-286`. READY Table 2 (READY_l077a:124-156) lists all 65 message sites, 15 that can carry a version and 50 that cannot.

## The attacks

### l068a, on the build (on `496fa25`)

- **Result line,** `attack/ATTACK_l068a.md:4`: "Result: **BREAK 0, GAP 8, NIT 5.** No memory stop. I wrote none of the package and changed none of it. Nothing here measures hit rate."
- **Each finding and what happened to it** (READY_l077a:45-55; checked again by l079a, `attack/ATTACK_l079a.md:36-53`):

| # | Finding, in short | What happened |
|---|---|---|
| G1 | Main's repair step turns a good `bootstrap` line into one that stops every read | fixed for `bootstrap` (l077a, `utils/dataset_release.py:544-552`); the other kinds stated as limit 17, which D1 widens |
| G2 | 9 of 24 planted faults not caught | fixed: eight new tests and one sharper check; 9 of 9 caught (l072a, confirmed by l079a) |
| G3 | Short, upper-case or glued digests of a noted version pass | fixed from 5 digits on, in capitals and glued (`agents/watcher_loop.py:527-534`, `:583-604`); the rest stated, limits 4 and 5 |
| G4 | The size counts as the name and is not looked for | stated, limit 6 |
| G5 | The error of `load_rows` and WATCHER's `EXEC CMD` log name the path | `load_rows` fixed (`DATASET_UNREADABLE`, `:1646-1655`); `EXEC CMD` stated, limit 2 |
| G6 | "Rule 2b names no exception" is not what the design says | fixed: module text `utils/dataset_release.py:27-29` and limit 7 quote REV9 1251-1252 |
| G7 | The two marked tests fail the file once item 5's callers change | stated, limit 3 |
| G8 | The site test counts sites, not what each prints | stated, limit 10 |
| N1 | An odd path object's error gets through | fixed (`utils/dataset_release.py:217-219`) |
| N2 | Released then withdrawn in one process keeps its name | stated, limit 11 |
| N3 | The query says "released" for an older version while the current file is missing | stated, limit 8 |
| N4 | `STREAM_OUTSIDE_WORKSPACE` no longer shows the folder | stated, limit 12 |
| N5 | A misspelt `kind` beside `phase: released` reads as a release | stated, limit 13 |

### l079a, on the fix round (on `d563a51`)

- **Result line,** `attack/ATTACK_l079a.md:4`: "Result: **BREAK 0, GAP 4, NIT 4.** Ready for Beta: **yes**, with the four gaps named to Beta. No memory stop. I wrote none of the package and changed none of it. Nothing here measures hit rate."
- **Its findings** (`attack/ATTACK_l079a.md:25-34`):
  - **D1 (GAP).** If a `root` line is written after the `releasing` line and the step crashes after the pointer moves, main's repair copies that `root` line and every later read stops; limit 17 does not name this order, and Table 1's "`intent` ... before completion" can lead a writer to it.
  - **D2 (GAP).** Limits 1 and 2 are not the whole list for real mode: WATCHER prints and logs every line of a step it runs, so a Step 6 error with the version file's path gets out, and an owner notice keeps the version's name and digest in its record.
  - **D3 (GAP).** READY says one 5-letter hex part is left in the loop's fixed words; `readback` holds two more, so a digest holding `eadba` or `adbac` damages the shown stop reason (the cycle record keeps the right word).
  - **D4 (GAP).** 4 of its 26 new planted faults are not caught: digits after a time stamp and a dash skipped, only `OSError` and `ValueError` caught, an `intent` line with a bad `placement` let through, look-alikes of `sha256` and `schema` let through.
  - **D5 (NIT).** A noted digest written as base64, as a decimal number or backwards passes; no code was found that writes one so.
  - **D6 (NIT).** A version noted while unreleased and released later in the same process stays hidden until noted again; this errs towards hiding.
  - **D7 (NIT).** Gate decision ids of 24 hex digits share 5 digits with a withheld digest about once in 1,100 and would be shown damaged.
  - **D8 (NIT).** READY's argument that a root becomes current only behind a `releasing` line leaves out the `--release --backlog` branch; that branch writes "same", so the conclusion holds.
- **Its own limits** (`attack/ATTACK_l079a.md:110`, `:176-177`): not checked were the 32-line measurement behind "Why 5 digits", READY's own planted faults and its memory figures; the longer suite list of l068a was not run; its first repair probe hit its time limit and was split.
- **Line places, read again by s779a on the base:** `agents/watcher_agent.py:3872` (`print(line)`) as the attack says; the error lines are logged again at `:3202-3203` (the attack writes `:3204`, the `return` after them); Step 6 reads the version file at `prediction_generator.py:2010` (`_read_json_hashed` on the history argument; `:1387` is the function); `pool_contract.py:544-545` as the attack says.

## Test results

No test was rerun for this request. What the records say, one file at a time in `git archive` trees:

**The package's new tests** (l077a on `1965846`, READY_l077a:203-215; counts confirmed by l079a on the base, `attack/ATTACK_l079a.md:109`):

| Test file | Main | Package |
|---|---|---|
| `tests/test_b140_loop_staged_name.py` (28 tests) | 21 of 28 red | 26 green, 2 marked as expected to fail (`:517`, `:534`) |
| `tests/test_release_status.py` | 13 of 13 red | 13 green |
| `tests/test_dataset_release.py`, class `TestRecordKinds` (`:1570`) | 6 of 6 red | 6 green |
| together | 40 red | 45 green, 2 marked |
| `tests/test_dataset_release.py` whole | 40 pass (main's file) | 46 pass |

**Other suites:**

| Suite | Main | Package | By |
|---|---|---|---|
| `tests/test_stage_release_u3.py` | 41 pass | 41 pass | l077a; l079a |
| `tests/test_stage_release_k3.py` (script) | 13 of 13 gates; control KX0 fails | the same | l077a; l079a. KX0 compares with `2eb65de` and fails on both |
| `tests/test_watcher_loop_lane_a.py` (script) | 30 pass | 30 pass | l072a; l079a (G21 run alone) |
| `tests/test_dataset_histories.py` | 60 pass | 60 pass | l072a; l079a |
| `tests/test_walk_forward_gate_loop_hook.py` | 17 pass | 17 pass | l072a (fresh folder); l079a |
| `tests/test_walk_forward_gate_apply.py`, `test_walk_forward_gate_blind.py` (13 cases), one case of `test_step3_history_guard.py`, `test_b179_no_final_before_target.py`, `test_attack_s519a.py` | same result as the package | same result as main (`test_walk_forward_gate_apply.py` 77 pass, 1 skipped; the two scripts exit 0) | l068a, on the build (`attack/ATTACK_l068a.md:177`); `agents/watcher_loop.py` has changed since |

- **Planted faults:** l072a 33 of 33 (READY_l077a:241-259); l077a 10 of 10 (READY_l077a:188-201); l079a 22 of 26 new and 9 of 9 old (D4).
- **Replay by run:** `replay_equal.py`, `probe_replay.py` and l079a's `probe_replay_own.py` (24 calls, 340 files): byte for byte equal on both trees after their replacement of changing tokens; the release module is not loaded (`attack/ATTACK_l079a.md:84-89`). The scripts are not among the records.
- **Not run in any step** (READY_l077a:239; `attack/ATTACK_l079a.md:176`): `test_loop_entry_replay.py`, `test_b136_step5_all_families_failed.py`, `test_b183_ledger_header.py`, `test_watcher_b109_loopback.py`, `attack2_item7/test_io_apply.py`, `test_discovery_boundary.py`, `test_grading_link.py`, `test_ll6_inference_bundle.py`; on the fix round also the rest of the blind and Step 3 suites, `test_why_report_flags.py` and `test_proof_select.py`. These are for the landing proof.

## Stated limits

READY_l077a:261-279 lists 17. As they would stand at landing, with the lead's positions below worked in, they are in the lead's draft `READY_i17_limits.md` (old and new for every changed sentence). In short: 1 and 2 (with D2) must close before real mode; 3 the two marks; 4 to 6 and 14 what the last check does not see (5 with D5 and D7); 7 rule 2b binds the grader and release roles; 8 the query trusts the pointer's digest; 9 the publication root; 10 the site test counts sites; 11 noted state kept within a process (with D6); 12 the folder not shown; 13 a misspelt `kind`; 15 withdrawn beats the pointer; 16 only `load_rows` caught in `pin`; 17 the copied `root`, `pending_root` and `withdrawn` lines (with D1 and D8); 18, new, the four faults no test catches (D4). Say if any is wrong.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. Released when it is not.** Can `release_status` (`utils/dataset_release.py:578-598`, deciding at `:565-575` from the reader `:445-562`, including the repaired `bootstrap` line `:544-552`) answer `released` for a version that is not released under REV9 §5.2 rule 2 (`governing/...REV9.md:1180-1189`)? Can any text of the package (`release_status`'s reasons, `agents/watcher_loop.py:521-623`) name an unreleased version?

**Q2. One answer.** Apart from limit 8, do `release_status` (`utils/dataset_release.py:598`) and `check_released` (`:757-769`) always agree on whether a digest is released, for every pointer and record either can read?

**Q3. The message sites.** Does any of the 65 message sites of `agents/watcher_loop.py` (READY Table 2, READY_l077a:124-156), or any of the 50 the table says "cannot carry one", print a name, digest or path of an unreleased version outside replay, beyond limits 4 to 6?

**Q4. Field names and the writer.** Are the names chosen here (READY Table 1, READY_l077a:106-122: `kind`; `phase` = `intent` on a `root` line; no `phase` on `pending_root` and `withdrawn`; on `bootstrap` none, or the `released` the repair step adds; `record_count`) consistent with REV9 (`governing/...REV9.md:1182-1189`, `:2604-2623`) and with the writer as it stands on main, `scripts/stage_release.py` (item 6's first part landed, `36c0a3b`): `_reconcile_release_record` `:710-722`, which copies the last line of the current version and adds `phase="released"` at `:720`; the release lines built from `base = {...}` at `:763`, `phase="releasing"` at `:775`, `phase="released"` at `:781`. It writes none of the four kinds.

**Q5. Rule 2b and the two roles (limit 7).** A pending root or withdrawn digest is refused to the grader and release roles too (`utils/dataset_release.py:757-762`, before the role step at `:771`; module text `:27-29`, quoting REV9 `:1251-1252`). Is that reading right? l068a names one point the design leaves open (`attack/ATTACK_l068a.md:86-89`): after the backlog branch a root is released "otherwise as `--release`" (REV9 `:2437`), which needs a grade, and the grader is bound by rule 2b.

**Q6. Replay.** Is replay unchanged: every replay text, file and exit code as before, and nothing asked about release (`agents/watcher_loop.py:549`, `:567`, `:574`, `:588`, `:612`, `:1649`; `tests/test_b140_loop_staged_name.py:299`)?

**Q7. The tests.** Do the tests compare what they say they compare? In particular `tests/test_b140_loop_staged_name.py:650-661` (`test_7_every_site_is_listed`, `test_7_a_new_site_is_noticed`), the two marked tests `:517`, `:534`, `:378` (`test_a_noted_digest_is_hidden_in_every_form`), `:469` (`test_the_version_file_cannot_be_read_after_the_freeze`), `tests/test_release_status.py:77-253`, and `tests/test_dataset_release.py:1570` (`TestRecordKinds`) with `:1590` (`test_a_bootstrap_line_copied_by_the_repair_step_stops_no_read`).

**Q8. The open findings.** For each: fix before landing, or a stated limit? The lead's positions, each open to your objection:
- **D1:** a stated limit here. The builder of item 6's next package gets it in its brief (that step takes only `releasing` lines without a `kind`, which closes it), and limit 17 is widened by one sentence naming the crash after a `root` line written behind the `releasing` line (`scripts/stage_release.py:710-722`).
- **D2:** the two further ways out (`agents/watcher_agent.py:3872`, `:3202-3203`, with `prediction_generator.py:2010`; `pool_contract.py:544-545`) join limits 1 and 2 on item 16's brief as things to close before the real mode. Whether an owner notice's record may keep the real value (REV9 5.8.1 rule 4 speaks of the cycle folder) is asked here too.
- **D3:** READY's sentence on fixed words is corrected; the code is not changed (`agents/watcher_loop.py:2002`, `:2018`).
- **D4:** stated, as a new limit 18 naming the four faults.
- **D5, D6, D7:** stated, in limits 5 and 11. **D8:** READY's argument is corrected to name the backlog branch; the conclusion is unchanged.
- **G4, G7, G8, N2 to N5** (l068a, stated as limits 6, 3, 10, 11, 8, 12, 13): do you accept each as a limit?

## Not asked

Item 16 (real mode), item 6's next package, the writer of the four line kinds, item 5's callers (limits 1 to 3). Your review is independent and not binding; the owner decides.
