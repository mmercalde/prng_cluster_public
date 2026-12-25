# X-M1-ITEM6 R1: Alpha review request. CODE review before commit: the real stage and the real release, off until the owner's own final go

## Prior record

**Searches run** (s806a, 2026-12-24, in a worktree at `8b4c015`). `/bin/grep -rlE -- "<term>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` includes the requests). Counts are files.

| Term | Files | Opened for this request |
|---|---|---|
| `M1 item 6\|M1-ITEM6\|X-M1-ITEM6` | 3 | row B226 of `docs/TODO_CONSOLIDATED.md`; the other two (the item 17 request to Beta, the item 45 request to Gemini) name item 6 in passing, not read beyond the hit |
| `STAGE_AT_WORK` | 0 | |
| `_own_part\|_settle_real_paths` | 0 | |
| `real_stream\.json` | 0 | |
| `RealStager` | 0 | |
| `STREAM_ISOLATION` | 0 | |
| `REAL_DISABLED` | 0 | |
| `stage_code` | 0 | |
| `l088a\|l091a\|l094a\|l100a\|l103a` | 0 | |

Also: no file name under `docs/exchange/` holds `M1-ITEM6`, so this is a new thread. The four `X-ITEM6*` files there (`X-ITEM6_R1`, `X-ITEM6-PLAN_R1` to `R3`, 2026-11-30 to 12-01) are the earlier item 6 of the loop plan, not M1 item 6; their answers on this subject are in "Earlier Beta answers" below. In `docs/exchange/from_beta/` (`/bin/grep -rlF -- <term>`): `--stage` 2 files, `--release` 0, `stage_release` 18, `releasing` 11, `isolation` 45 (most are worktree or test isolation; only those about the stream are named below).

**What already records the subject.** Rows are named; their line numbers move with every landing that edits the to-do list (line at `8b4c015` in brackets).

| Where | What |
|---|---|
| `docs/TODO_CONSOLIDATED.md` row B226 (`:535`) | M1 item 6, first part, landed `36c0a3b`: the read-only status; "Real `--stage` and `--release` stay refused". Its stated limits include "a version file with a second hard link is refused" and "a draw left out by mistake looks like a cancelled one" |
| row B222 (`:527`) | `check_released` (M1 item 5), the reader this package's record lines must suit |
| row B139 (named by READY_l100a:106, :187) | backup and image rules before the first real stage |
| row B201 (named in the code, `scripts/stage_release.py:934`) | the staged label and `LABEL_IN_USE` |
| row B206 (READY limit 2) | an open `OFFICIAL_DISAGREE` notice |
| item 17's package (`base/`), not landed | lands before this one; see "The base" |

**Labels.**

| Item | Label |
|---|---|
| The real stage (`RealStager`) and the real release, off while `configs/real_stream.json` is absent | ALREADY RECORDED (M1 item 6; row B226 says they stay refused until this part); NEW to you |
| B1 (a kill between link and unlink) and its clear-up under the stage lock | ALREADY RECORDED (`att/ATTACK_l094a.md:25-32`; row B226's second hard link); the fix is NEW |
| `STAGE_AT_WORK`, exit 3 | NEW (READY_l100a:20) |
| The config read again under each lock | NEW (READY_l100a:19) |
| `stage_code` in the scraper's run report | NEW |
| G2, G4, G5, G6, N1 to N5 | ALREADY RECORDED (`att/ATTACK_l094a.md:37-51`); stated, not built |
| G4 for the status | ALREADY RECORDED (row B226) |
| Anything that changes a ruling | none |

**Not searched:** the owner's ruling files under `logs/`, the hosts, SER8 archives, the private repository, project files not in the repository, `docs/drafts/` as a whole, the briefs of l088a, l091a and l100a, READY l091a, and the attack's `out/` and probe folders (none among s806a's inputs). REV9 was not opened by s806a.

## Request

- **Review class: BEFORE COMMIT.** The package adds the only door through which a real draw is staged and released; that is the launch path of runs that count once the config exists.
- **Base commit:** `cbe9799d3a51be7a298faf45ee37637747223e10`. Every "the base" below means this commit. It holds item 45 (`8b4c015`) and item 17's package, which lands first.
- **Built on `ebb6f68` plus item 17** by l088a and l091a, fixed by l100a (one round). None of the nine files changed from `ebb6f68` to `8b4c015`. s806a: on a `git archive` tree of `8b4c015` with item 17's `base/package_i17_s801a.diff` applied (tree 1), `git apply --check -v` and `patch --dry-run` pass every hunk with **no offset and no fuzz**. On `8b4c015` alone the package does not apply (`tests/test_dataset_release.py:1601`): it needs item 17 first. The clone script checks the nine "before" digests again on whatever base it is given.
- **Review clone:** `~/tfm_worktrees/i6-beta-r1-s806a-20261224` on VM101, made by `mk_i6_beta_r1.sh --base <the base>` (`git clone --shared`). HEAD is the base, no remote, the package applied and not committed. While item 17 is not on the base, the script applies item 17's package first, also not committed: then `git status` shows both. The package's own changes are `i6/package_l100a.diff`.
- **Records in that clone:** `docs/drafts/m1_item6_beta_r1_20261224/`, with `i6/` (package, the delta of the fix round, READY), `attack/` (the attack on the build, and the delta attack), `base/` (item 17's package, only while it has not landed) and `governing/` (REV9). Every record path below starts there.
- **Boundary:** write nothing except your review file. Run anything under a temporary directory. Synthetic data only.
- **Who did what:** built by l088a and l091a (Claude agents). One fix round, l100a. Attacked by l094a on the build, and by l103a on the fix round; neither wrote any of it. This request is by s806a, which ran no test and no program of the repository.

Nothing here measures hit rate. It moves a real draw from the scraper to a released version, and nothing more.

## What it is

Line places are in tree 1 with the package.

**`scripts/stage_release.py`.**
- **The switch.** `load_real_binding` (`:219-252`) reads `configs/real_stream.json`: absent, `REAL_DISABLED` (`:227-228`); anything else wrong, `REAL_BINDING_INVALID` (`:249-250`). The command line refuses `--real` with no config before it loads a project module (`:122-127`). Fields: `schema`, `root`, `stream_id`, `lineage`, `delay_config`, `primary_arm` (`:229`); the root digest comes from the committed reservation (`:234-235`, `:243`).
- **The stage.** `RealStager.stage` (`:852-878`) is called in process by the scraper only; `--real --stage` on the command line stays `REAL_WRITES_DISABLED` (`:69-70`, `:564-565`). Under the stage lock (`:900`) it reads the config again (`:901`), clears a `.part` name a killed stage left (`:902`, `_settle_real_paths` `:482-488`, `_own_part` `:382-395`), checks the bounds (`_append_bounds` `:520-541`), repairs the released version's record (`:919`, `_reconcile_release_record` `:1118-1133`, which copies only lines without a `kind`, `:1127-1128`), takes over a file a crash left (`_left_by_a_crash` `:949-963`), writes the version file (`_write_new_file` `:642-654`) and the candidate pointer, and reads the candidate back (`:944-945`).
- **The release.** `do_release` (`:1249`) with `_RealRelease` (`:1136`). `admit` (`:1144-1155`) answers `NOT READY: STAGE_AT_WORK` (exit 3) if a stage holds the lock now (`:1148-1149`, `_stage_at_work` `:491-503`). Under the stage lock: config again (`:1259`), clear-up (`:1260`); under the grade lock, config once more (`:1284`). The first release needs `--backlog` and the owner's approval file of exactly this candidate and stage report (`authorise` `:1188-1209`, `_approved` `:1211-1222`); a `bootstrap` line is written once before it (`:1224-1233`).
- **The status.** `_real_status` (`:562-589`) answers `STAGE_AT_WORK` (exit 3) whenever a `.part` second name stands; it takes no lock (`:573-575`).
- **What is printed.** In real mode stdout and stderr pass `_LastCheck` (`:254`): a version name becomes its staged label until released; a noted digest and its first 12 digits too. An unexpected error is one fixed code (`:1375-1376`, `:874-878`).

**`daily3_scraper.py`.** `real_stager` (`:756-768`) gives the real stage only when the config is there and fits, and asks before any request; `main` calls it only for `--stage` (`:782-783`). The stage's word goes into the run report as `stage_code` (`:687-690`, `:643`), capital letters and `_` only, at most 40.

**`utils/owner_notice.py`.** The notice lock waits at most 30 seconds (`LOCK_WAIT_S`, `:1521`, `:1540`), then `NOTICE_WRITE_FAILED` (`:1645`). **`utils/scraper_guards.py`.** `look_held` (`:482`): the same image look for a caller that holds the stage lock already; the scraper hands it to the stage (`daily3_scraper.py:683`), which looks at `:935-936`.

**It is off.** `configs/real_stream.json` does not exist on the base and is not in the package. Without it every real write is refused with `REAL_DISABLED` before a stream file is opened, and the scraper gets no real stager (`daily3_scraper.py:761-762`). With the config absent, the package still differs from main in three behaviours and in text (READY_l100a:76-77; Q6).

**What is still missing before a real draw can be staged and released** (READY_l100a:177-188):

| Missing | Where |
|---|---|
| `configs/real_stream.json`, and the delay file it names | the owner, by hand, at the final go |
| A transport for the scraper | `daily3_scraper.py`, `main`; the owner's own yes |
| Page addresses, limits and the look interval (`null` now) | `configs/scraper_6p2.json` |
| Item 18's first-seal answer (`--backlog` does not end, limit 1) | `scripts/stage_release.py:1206-1209` |
| Item 24's wait, refitted on this | `scripts/stage_release.py:1044` |
| The loop's real mode (item 16); it must read exit 3 as "ask again" | `agents/watcher_loop.py` |
| Backup and image rules before the first real stage | row B139 |
| The first real release | the owner's own yes (item 13) |

## Files

Hashes and line counts on tree 1 (`8b4c015` plus `base/package_i17_s801a.diff`), before and after `git apply` of the package (s806a).

| File | +/- | Lines after | sha256 before | sha256 after |
|---|---|---|---|---|
| `daily3_scraper.py` | 39/7 | 800 | `c85721ce4a08fa8f0a06b7b1feaeba6de76d09cf32a2b9d92f4032a8f4005692` | `d618ab7d07e28cf92f3f55530ef49a532a242eedb2858535ab1dea6a0c431e75` |
| `scripts/stage_release.py` | 637/62 | 1405 | `bd5c1ace77086ef4f76739ffec43eebd66e8e66b6ff0151458ff016235252f1c` | `5f13111d32bd356d1f0635b95661c55624b6d0fe9002b7e477e4a6a6167f96b9` |
| `tests/scraper_u4_mutants.py` | 7/7 | 633 | `be3a9b55c99f54661e2d211f9fd13bdeb69384f705bf3796f424c6b4e56b2d8f` | `5bd5d54a4aae71460ead746cda8f0ceb847597867705f30e20f2578b8cc72677` |
| `tests/test_dataset_release.py` | 4/2 | 1723 | `9e5bea50d37d6bcf3087f632393cec72f12b004d921091d58e4f44b459cd943a` (item 17's) | `ea9a4f4e306743f50328c48da63cd13ce542d5dd5d123d3ae623f7e2e52f1de4` |
| `tests/test_owner_notice_b209.py` | 19/1 | 503 | `43bc3a26f92e7c4d9d918c552a5b78f4f287982a6e9550af29835d2052a2c4b9` | `c76e43454e905649e24ab06f383cad60aad0dd671ad7a2d33ea5cc65403f906f` |
| `tests/test_scraper_u4.py` | 323/0 | 2667 | `7fb8ca6dcf5739e35afbd3bd073eafae1abff431448a03f71d81fb76484aec97` | `e564fd0609a58e316c636b631f41b013ad18c99383a9177424ce525b81500df9` |
| `tests/test_stage_release_u3.py` | 1158/0 | 1528 | `02b24cf69c08bcb485fe5df300fa012d5e5802e3c28839da66c3660c5191331a` | `29e688126d971d8592b4223171c5ad05265d890cc65acf55d2ee1225315b1993` |
| `utils/owner_notice.py` | 17/5 | 1789 | `ee6e33e219f4c6c30a10bd6e007ab21d32b105f61e4ea9a008ea245ac5c56985` | `c05034e87e0956e5191c8e60b59e7296d0f19b21d5ac2f2190ddd143298dc707` |
| `utils/scraper_guards.py` | 10/3 | 599 | `8510826a32f9760081e54626db9b8a53cf7e28527b64cc0e68700a42e62a02af` | `6daf356e6f1f87f265175aa326bd1c9f4a57b8b151cbddab0459ac72d213dbc7` |

Eight "before" digests equal `8b4c015`'s. The ninth, `tests/test_dataset_release.py`, is item 17's result (main's is `889f6f60…`); the package's `index` line (`115748d1f`) is that blob.

| Record | sha256 |
|---|---|
| `i6/package_l100a.diff` (what you review) | `4132d598fb1fe544457c55425306197e5f047d5ca5678d598b4947766af9fd3a` |
| `i6/delta_since_l091a.diff` (the fix round alone) | `9b335c93f63eb3ac2f6fca4561a79a1afa49859530891f94fa2be03b7835b30e` |
| `i6/READY_l100a.md` | `226dda3a3585bf82894927bcf1cf194dceeee5a59ee83a3e750f532f9efd926c` |
| `i6/SHA256SUMS` | `37c9f820b5dcc910dfb0a9a004bced53f202a412d6d21d316e7f2ba405526d95` |
| `attack/ATTACK_l094a.md` | `4de13bb8fcb03d47bec763f19b3f520c83daa8eb01fee19fd98f4c98b9fb56d5` |
| `attack/ATTACK_l103a.md` | `5389aaa059987b4f329cb4aea42cb2c7bbb4c32baf875d2bac7b8df6a92ec8d4` |
| `attack/SHA256SUMS` | `ef72ef45dce099c9a23b4eeaa1a0aaf343e90114dcff163f55e70f563de3a53c` |
| `base/package_i17_s801a.diff` (item 17, only while it has not landed) | `1fca1630f28d2a8dd3b3fadcfa60ce56039d6c5b4f1a9fcd907168c5a43fed1c` |
| `base/SHA256SUMS` | `3ee21f7a9f19fe17009dc40928a28734294ceab5caf0483d90791742167e0d36` |
| `governing/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV9.md` (REV9; not on main; the hash row C25 names) | `d249f7ed897e326c630fb77f87d9a0b549b611bc498350b82ae8a4bdf775a39a` |

READY_l100a:3 names item 17 as `package_i17_s796a.diff` (`dd291424…c7ded`). s806a had `package_i17_s801a.diff`; the package applies on it with no offset, and on the one file both change its `index` line names s801a's result.

**Where item 17 meets this package.** Item 17 changes `agents/watcher_loop.py`, which this package does not touch; its list of printing places (`tests/test_b140_loop_staged_name.py`) names only that file, so no site of this package is in it. Its label code (`shown_text`, `VERSION_NAME_WITHHELD`) is not called here; this package has its own last check, `_LastCheck` (`scripts/stage_release.py:254`), which hides whole names, noted digests and their first 12 digits (limit 6), where item 17's hides from 5 hex digits on. Both reach `utils/staged_label.py` (`name_for_output`; this package at `scripts/stage_release.py:585-587`, `daily3_scraper.py:705`, `utils/owner_notice.py:1728-1730`), which neither changes. They meet in two places: `tests/test_dataset_release.py:1590-1608` (item 17's `test_a_bootstrap_line_copied_by_the_repair_step_stops_no_read`): main's repair step no longer makes that copy, so the test now writes it by hand (`:1604-1607`); and `_reconcile_release_record` (`scripts/stage_release.py:1124-1128`), which copies no line with a `kind`, the form item 17's request (Q8, D1) and your answer to it name.

## The attacks

### l094a, on the build (on `ebb6f68`)

- **Result line,** `attack/ATTACK_l094a.md:21`: "**Not ready for Beta: one BREAK.** Everything else asked for by the requirement held: no lost or doubled release in 360 races, no name or value outside the root, practice equal in 260 of 260 runs."
- **Fixed in l100a** (READY_l100a:29-39): B1 (`:382`, `:482`), G1 (`:575`, `:1149`), G3 (`:506`, `:901`, `:1259`, `:1284`), G7 (13 of 13 caught), G8 (`daily3_scraper.py:643`, `:690`). Attacked again by l103a: B1, G1, G3 and G8 hold, with the rests named below.
- **Still open, one line each** (READY_l100a:97-107):

| # | Finding, in short | What happened |
|---|---|---|
| G2 | A damaged only `released` line, with the next version staged, stops the stream (`RELEASE_NOT_AUTHORISED`, or `REAL_STATUS_INVALID` with an approval) | stated; "about 2 lines at `:1193`" would close it but is a decision (Q3); limit 10 corrected |
| G4 | A left-out day and a day in the future pass the bounds (`:520`) and are released; the right day is then refused for good | stated; two ways to close it asked (Q1) |
| G5 | A lost or changed stage report keeps its candidate from ever leaving | stated; not closable in a few lines here (the scraper stops at a waiting candidate); withdrawal not built, limit 3 |
| G6 | The approval shows that a file fits, not who wrote it | stated; two ways to close it asked (Q2) |
| N1 | More cases differ while off than "five" | stated truly: 46 in text, three behaviours (Q6) |
| N2 | The delay file is first read at the release; `{}` lets a stage through | stated |
| N3 | The config may be a link, or a file anyone may write | stated |
| N4 | The image look is only as good as the mark; nothing on main makes it yet (row B139) | stated |
| N5 | A version file changed between check and pointer move shuts every command | stated |

### l103a, on the fix round

- **Result line,** `attack/ATTACK_l103a.md`, "Result": "**BREAK 0, GAP 6, NIT 3. The old break is closed.** Three READY sentences are not true as worded (G1, G2, G5)". 1,588 double kills, 125 kills and 180 second kills through the scraper command, 6,680 runs with the config changed at a line: nothing shut, lost or released twice.
- **READY_l100a is corrected here, not in the record** (the lead, 2026-12-24; no line of the package changes). Read these in place of READY's words:
  1. *(G1)* Status says `STAGE_AT_WORK`, exit 3, as long as a left-over second name stands, and it looks at that before it reads the pointers (`scripts/stage_release.py:574`). If a pointer or the released version file is damaged as well, `--release` says `REFUSED`, exit 2, nothing clears up, and status goes on saying "wait". So exit 3 is not always harmless.
  2. *(G2)* Limit 15 holds for a version that no pointer names. On the **released** version a `.part` name of our form that a person or a copying program made is not removed: release and stage answer `STREAM_ISOLATION`, status says "wait", until a person deletes it. No kill made this state.
  3. *(G5)* If the stage report is lost or changed, no program lets the candidate go; a person must put the same bytes back, or move `daily3_candidate.json` away while nothing runs, after which the next scraper run stages the draws again with a new report, and a first release needs a new approval file.
  4. *(N2)* If the config goes only while the release waits for the grade lock, the left-over name is already cleared up.
- **Still open, one line each:**

| # | Finding, in short | What happened |
|---|---|---|
| G1, G2 | "wait" can hide damage; a made-up second name on the released version | stated above; the first is asked (Q5) |
| G3 | 12 of its 25 new planted faults are caught by no test (M2, M4, M5, M6, M8, M12, M13, M16, M17, M21, M22, M24) | stated; the code is right in each by its runs or by reading. Heaviest: M16 (clear-up before the config is read again), M22 (a word with a name behind it), M13 (a changed reservation under the lock) |
| G4 | A look is refused (exit 2) if a whole release and the next whole stage fall between two reads of it: once in 8,640 looks at a stream that staged without pause; the code before this round does the same | stated; real stages lie hours apart |
| G5 | The lost stage report | stated above; asked (Q7 a) |
| G6 | At the place kept for item 18 (`:1206`) only the stage lock is held; the grader takes grade lock, then ledger lock (`pool_contract.py:1804`, `:1904`) | nothing is built there; asked (Q7 b) |
| N1 | Two releases that look at the same left-over in the same instant can answer "wait" to each other | stated; passes by itself |
| N3 | `stage_code` is missing when the stage says `STAGED` and the candidate is not found, or when the stage raises | stated |

## Earlier Beta answers on this subject

| Review | Answer | This package |
|---|---|---|
| `X-ITEM6_R1_BETA_REVIEW.md:73-77` (Finding 3, LIVE) | reconcile the released pointer's record under the stage lock before the next stage replaces the candidate | follows: the stage calls `_reconcile_release_record` under the lock before it writes (`scripts/stage_release.py:919`; its docstring cites it, `:1124`) |
| `X-M1-ITEM17_R1_BETA_REVIEW.md:89` (Q8, D1 and D8) | "Keep the proposed kindless releasing-line selection with item 6"; root intent before the ordinary `releasing` line, backlog included | follows the first (`:1127-1128`); a root is not built (READY limit 3), so the order of root lines is not reached |
| `X-M1-ITEM17_R1_BETA_REVIEW.md:90` (Q8, D2) | "The notice record may retain both fields" in `predictions/`; display must hide them | follows: READY limit 5 (inside the root); real-mode notices pass `clean_notice` (`:1292-1293`) |
| `X-M1-ITEM17_R1_BETA_REVIEW.md:101` (additional finding 2) | "Reuse the isolation principle at S:212–222 when connecting real mode" | follows in this file: `_isolated_file` (`:363-373`) on every stream file (`_check_stream_files` `:398-411`) and a root with no link (`load_real_binding` `:238-239`). Item 17's reader is not changed here |
| `X-6P2-SCRAPER_R2_BETA_REVIEW.md:83` | `releasing`, pointer, `released`; an intent before the move grants no reader permission; a person-made root bound to exact digests | follows for the ordinary release (`do_release` `:1249` onwards); the root is not built (limit 3) |
| `X-6P2-SCRAPER_R2_BETA_REVIEW.md:105` | backlog closure serialized with the first real receipt | departs, as stated: `--backlog` does not end (limit 1; `:1206-1209`) until item 18 |
| `X-6P2-SCRAPER_R3_BETA_REVIEW.md:99` | the root transaction's crash order | not reached (no root) |
| `X-DESIGN-1219_R1_BETA_REVIEW.md:34`, `:38` | the single-candidate invariant through recovery; "an orphan version file alone cannot prove the pointer was installed" | follows: a waiting candidate refuses a new stage (`CANDIDATE_NOT_RELEASED`, `:917`); a left file is only taken over as the new candidate's file, with equal bytes and a fitting time (`:949-963`) |
| `X-M1-ITEM5_R1_BETA_REVIEW.md:53`, `:58` | how the reader treats `released`/`releasing` lines ahead of the pointer | `utils/dataset_release.py` is not changed here; the writer still writes kindless lines in that order |

## Test results

No test was rerun for this request. What READY_l100a:48-70 says, one test process at a time in scratch trees (highest memory 201 MB):

| File | Result |
|---|---|
| new tests | 54 (51 stage and release, 3 scraper); 32 red on l091a's code, all 54 green now |
| `test_stage_release_u3.py`, `test_scraper_u4.py` | 176, 161 pass |
| `test_owner_notice.py`, `_b209`, `_attack_s572a`, `_attack_s581a` | 23; 12; 17 pass, 1 skipped, 1 expected failure; 19 pass, 2 expected failures |
| `test_dataset_release.py`, `test_release_status.py`, `test_b140_loop_staged_name.py`, `test_dataset_histories.py` | 46, 13, 34, 60 pass |
| `test_stage_release_k3.py` | 13 of 13; its control needs git history |
| `test_seal_damaged_b133.py` | 54 of 56 (SD13, SD15 need git history) |
| `test_practice_streams.py` | 31 of 33, on the base too |
| planted faults | the attack's 13 of 13; l100a's own 22 of 22; `scraper_u4_mutants.py` 173 of 173 |
| kills | the attack's probe again, 950 kills: never shut; 27 "stuck", all G4. A second kill during the clear-up: 54 kills, 0 stuck |
| practice and off | 260 practice runs with crashes equal; 76 calls with the config absent, files equal, 46 differ in text only |

**Not run** (READY_l100a:69): `test_attack_s4*`, `s5*`, `test_lost_receipt_b193`, `test_b179…`, `test_walk_forward_gate_core.py`, `test_discovery_boundary.py`, `test_grading_link.py`, `test_ll6_inference_bundle.py`. These are for the landing proof.

## Stated limits

READY_l100a:159-175 lists 15. In short: 1 `--backlog` does not end until item 18; 2 `OFFICIAL_DISAGREE` not looked for (row B206); 3 no root, new lineage or withdrawal; 4 how a root's bytes are read; 5 a grader's notice holds the name and digest, inside the root; 6 the last check knows names, noted digests and their first 12 digits; 7 a left file with other bytes, and a cut `.part` file, stay; 8 an "image running" stage may have written the repair line; 9 the two locks wait without end; 10 "first release" means no readable `released` line (G2); 11 the real tree was not looked at; 12 and 13 the config between its reads; 14 faults of the stream's files show only at the stage; 15 a person-made `.part` name of our form on a sound file is removed. Say if any is wrong.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. G4, the bounds.** `_append_bounds` (`scripts/stage_release.py:520-541`) asks that new draws come after the released date and end on an evening; it does not ask for a missing day or a day in the future. READY_l100a:110 names two ways: no draw date after the date of `known_utc` (READY says about 2 lines; about 5 in all, because `_append_bounds` is not given `known_utc` by its three callers, `ATTACK_l103a.md` point 7), and every skipped slot in the stage report's `never_drawn` list (about 10 lines). Is the scraper's own decision enough, or should the bounds refuse either?

**Q2. G6, the approval.** `_approved` (`:1211-1222`) checks the file's sha256 and its three fields. A link, a file outside the repository and a file anyone may write are accepted. READY_l100a:111: refusing links and others-writable files costs about 5 lines, and any process of the owner's account still passes; asking that the file is committed costs about 10 lines and a call to git. Is a fitting approval enough?

**Q3. G2, a damaged `released` line.** `self.first` (`:1193`) is true when no `released` line without a `kind` can be read. If the only one is damaged and the next version is staged, a graded release is `RELEASE_NOT_AUTHORISED` (`:1196-1198`) and an approved one `REAL_STATUS_INVALID` (`:1199-1201`). READY_l100a:99 says about 2 lines would make it the first release only while the current version is the reserved one, and that this would let a graded release pass with no readable `released` line. Which should hold?

**Q4. A kill, and the clear-up under the lock.** READY's crash table (READY_l100a:79-95) says what each kill leaves. `_settle_real_paths` (`:482-488`) removes every name `_own_part` (`:382-395`) found: `.<version file>.<number>.part`, same folder, same file, exactly two names; only under the stage lock (`:902`, `:1260`). Can that `os.unlink` (`:488`) ever take away a file that is not ours: a name replaced between the `samestat` at `:391` and the unlink by a process that does not take the stage lock, or a `.part` of a live process (any number matches, `:388`; limit 15)? Is anything left by a kill not in the table, for instance the candidate pointer's own `.part` of `_replace_file` (`:657-666`)?

**Q5. `STAGE_AT_WORK`, exit 3.** The status (`:573-575`) takes no lock and answers it whenever the second name stands, so after a kill it says it until a stage or release clears up; the release tries the lock once without waiting (`:1148-1149`, `_stage_at_work` `:491-503`). READY_l100a:41 asks item 16 to read exit 3 as "ask again". Is that right for a reader that only asks the status again, which never clears it? And may the status say "wait" without having looked at the pointers (l103a G1)? Note that the loop reads a step's exit 3 as an abstention only with abstain records (`agents/watcher_loop.py:2065`).

**Q6. While the config is absent.** READY_l100a:76-77: files equal in all 76 calls; 46 differ in text only, with the same exit code (new options whole or shortened, for practice too; `--o` now ambiguous; `--help` and usage text); three behaviours change on purpose: the released version read again after the fetch, the notice lock gives up after 30 seconds (`utils/owner_notice.py:1521`, `:1540`), and practice's repair no longer copies a line with a `kind` (`scripts/stage_release.py:1127-1128`). Does anything else differ from main while `configs/real_stream.json` is absent, and does any of the three change what the grader or a practice stream does?

**Q7.** Two points of l103a. **(a)** A lost or changed stage report: is a step by hand (correction 3 above; `STAGE_REPORT_MISMATCH` at the release, `CANDIDATE_NOT_RELEASED` at the next scraper run, `:917`) enough while the stream is off, or must a program do it before the first real stage? **(b)** The answer of item 18 will be asked at `:1206`, under the stage lock alone. Must it stand after `:1284` instead, where the grade lock is held, so that the order is the grader's (grade lock, then ledger lock), with the ledger lock kept until the `releasing` line is on disk?

## Not asked

Item 16 (the loop's real mode), item 18 (the end of `--backlog`), item 24's wait, the root, a new lineage and the withdrawal of a candidate, the transport. Your review is independent and not binding; the owner decides.
